"""Tests unitaires et de contrat pour ai-inference-service (FastAPI)."""
from __future__ import annotations
import json
import sys
import time
import unittest
from pathlib import Path

SVC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SVC_DIR))

from fastapi import HTTPException
from pydantic import ValidationError
from app.main import PredictRequest, health, load_models, model_info, predict

MODELS_DIR = SVC_DIR.parent.parent / "ml" / "models"


class TestAiInferenceService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_models()
        cls.samples = json.loads((MODELS_DIR / "sample_windows.json").read_text(encoding="utf-8"))

    def test_01_health_and_model_info(self):
        h = health()
        self.assertEqual(h["status"], "UP")
        self.assertTrue(h["models_loaded"]["logreg_v3"])
        self.assertTrue(h["models_loaded"]["cnn1d"])
        info = model_info()
        self.assertEqual(info["input_length"], 500)
        self.assertIn("logreg_v3", info["models"])

    def test_02_predict_logreg_v3_parity_on_real_forda_samples(self):
        for s in self.samples:
            resp = predict(PredictRequest(window=s["window"], model="logreg_v3"))
            self.assertEqual(resp.model_name, "logreg_v3")
            self.assertAlmostEqual(resp.score, s["expected_logreg_prob"], places=5)
            self.assertGreaterEqual(resp.latency_ms, 0.0)

    def test_03_predict_cnn1d_torchscript_works(self):
        s = self.samples[0]
        resp = predict(PredictRequest(window=s["window"], model="cnn1d"))
        self.assertEqual(resp.model_name, "cnn1d")
        self.assertIn(resp.predicted_class, (0, 1))
        self.assertTrue(0.0 <= resp.score <= 1.0)

    def test_04_invalid_length_rejected_by_schema(self):
        with self.assertRaises(ValidationError):
            PredictRequest(window=[0.1] * 100)

    def test_05_nan_values_rejected_with_422(self):
        bad = list(self.samples[0]["window"])
        bad[10] = float("nan")
        with self.assertRaises(HTTPException) as ctx:
            predict(PredictRequest(window=bad))
        self.assertEqual(ctx.exception.status_code, 422)

    def test_06_load_benchmark_50_requests_under_sla(self):
        req = PredictRequest(window=self.samples[0]["window"], model="logreg_v3")
        latencies = []
        for _ in range(50):
            t0 = time.perf_counter()
            predict(req)
            latencies.append((time.perf_counter() - t0) * 1000.0)
        latencies.sort()
        p50 = latencies[25]
        p95 = latencies[47]
        print(f"  [FastAPI Load Test 50 reqs] LogReg[v3] p50={p50:.2f}ms p95={p95:.2f}ms")
        self.assertLess(p95, 50.0)


if __name__ == "__main__":
    unittest.main()

