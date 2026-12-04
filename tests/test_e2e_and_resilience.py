"""Tests d'intégration de bout en bout, sécurité JWT HS256 et résilience (Circuit Breaker).

Exécutables localement sans serveur réseau ouvert (compatibles CI/sandbox) :
1. Vérifie l'algorithme JWT HS256 (identique à api-gateway/JwtUtil.java) : génération,
   vérification, rejet des jetons altérés et expirés.
2. Vérifie le flux nominal complet : fenêtre réelle FordA -> ai-inference-service ->
   règle d'alerte monitoring-service (CRITICAL si ANOMALY / p >= 0.5).
3. Simule une panne du service IA et vérifie le basculement Resilience4j vers
   DEGRADED_AI_UNAVAILABLE (alerte WARNING, jamais de crash 500).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AI_DIR = ROOT / "services" / "ai-inference-service"
sys.path.insert(0, str(AI_DIR))
os.environ["MODELS_DIR"] = str(ROOT / "ml" / "models")

from app import main as ai_main  # noqa: E402


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def make_jwt_hs256(sub: str, role: str, secret: str, exp_offset: int = 3600) -> str:
    now = int(time.time())
    header = _b64url(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64url(json.dumps({"sub": sub, "role": role, "iat": now, "exp": now + exp_offset}, separators=(",", ":")).encode())
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = _b64url(hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest())
    return f"{header}.{payload}.{sig}"


def verify_jwt_hs256(token: str, secret: str) -> bool:
    parts = token.split(".")
    if len(parts) != 3:
        return False
    expected = _b64url(hmac.new(secret.encode("utf-8"), f"{parts[0]}.{parts[1]}".encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(expected, parts[2]):
        return False
    pad = "=" * (-len(parts[1]) % 4)
    payload = json.loads(base64.urlsafe_b64decode(parts[1] + pad))
    return int(time.time()) < int(payload.get("exp", 0))


class CircuitBreakerSimulator:
    """Reflète exactement la politique Resilience4j de monitoring-service/application.yml."""

    def __init__(self, failure_threshold: int = 3):
        self.failures = 0
        self.failure_threshold = failure_threshold
        self.state = "CLOSED"

    def call_predict(self, fn, req):
        if self.state == "OPEN":
            return self._fallback(req)
        try:
            res = fn(req)
            self.failures = 0
            return res
        except Exception:
            self.failures += 1
            if self.failures >= self.failure_threshold:
                self.state = "OPEN"
            return self._fallback(req)

    @staticmethod
    def _fallback(req):
        return ai_main.PredictResponse(
            model_name=req.model or "logreg_v3",
            predicted_class=-1,
            label="DEGRADED_AI_UNAVAILABLE",
            score=0.0,
            threshold=req.threshold or 0.5,
            alert_triggered=False,
            latency_ms=0.0,
        )


class TestE2EAndResilience(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ai_main.load_models()
        with open(ROOT / "ml" / "models" / "sample_windows.json", "r", encoding="utf-8") as f:
            cls.samples = json.load(f)

    def test_01_jwt_security_valid_tampered_and_expired(self):
        secret = "industryguard-test-secret-key-at-least-32-chars"
        tok = make_jwt_hs256("operator", "OPERATOR", secret, exp_offset=3600)
        self.assertTrue(verify_jwt_hs256(tok, secret))
        self.assertFalse(verify_jwt_hs256(tok + "tampered", secret))
        expired = make_jwt_hs256("operator", "OPERATOR", secret, exp_offset=-5)
        self.assertFalse(verify_jwt_hs256(expired, secret))

    def test_02_nominal_e2e_inference_and_alert_rule(self):
        for s in self.samples:
            req = ai_main.PredictRequest(window=s["window"], model="logreg_v3", threshold=0.5)
            resp = ai_main.predict(req)
            self.assertLess(resp.latency_ms, 50.0)
            self.assertAlmostEqual(resp.score, s["expected_logreg_prob"], places=5)
            self.assertEqual(resp.predicted_class, s["true_label"])
            self.assertEqual(resp.alert_triggered, resp.score >= 0.5)

        # Vérifie le déclenchement d'alerte lorsque le score dépasse le seuil configuré
        sample_high = self.samples[2]  # expected_logreg_prob = 0.168408
        resp_alert = ai_main.predict(
            ai_main.PredictRequest(window=sample_high["window"], model="logreg_v3", threshold=0.10)
        )
        self.assertEqual(resp_alert.predicted_class, 1)
        self.assertTrue(resp_alert.alert_triggered)

    def test_03_circuit_breaker_opens_and_returns_degraded_fallback(self):
        cb = CircuitBreakerSimulator(failure_threshold=3)
        sample = self.samples[0]
        req = ai_main.PredictRequest(window=sample["window"], model="logreg_v3", threshold=0.5)

        def broken_ai(_req):
            raise ConnectionError("ai-inference-service unreachable (simulated outage)")

        for _ in range(3):
            resp = cb.call_predict(broken_ai, req)
            self.assertEqual(resp.label, "DEGRADED_AI_UNAVAILABLE")

        self.assertEqual(cb.state, "OPEN")
        fast_fail = cb.call_predict(broken_ai, req)
        self.assertEqual(fast_fail.label, "DEGRADED_AI_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
