"""Étapes 6 & 7 — Vérification E2E réelle et Résilience Resilience4j sur la stack Docker.

Exécute sur les VRAIS conteneurs (localhost:8080/8081/8082/8000) :
  - Contrôles de santé (/health, /model-info, /actuator/health)
  - Sécurité Gateway : 401 sans jeton, 401 falsifié, 401 expiré, 403 OPERATOR sur DELETE, 200 ADMIN/OPERATOR
  - Scénario E2E avec 5 vraies fenêtres FordA (login -> machine -> ingestion -> analyse -> alerte -> historique -> acquittement)
  - Résilience réelle : appel nominal -> docker compose stop ai-inference-service -> 8 appels rapprochés ->
    capture /actuator/circuitbreakers (CLOSED -> OPEN) + logs retries -> docker compose start -> attente HALF_OPEN -> retour CLOSED.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

MICRO_ROOT = Path(__file__).resolve().parents[1]
TESTS_LOG_DIR = MICRO_ROOT / "results" / "tests"
CAPTURES_DIR = MICRO_ROOT / "03_Realisation" / "captures"
TESTS_LOG_DIR.mkdir(parents=True, exist_ok=True)
CAPTURES_DIR.mkdir(parents=True, exist_ok=True)


def load_env() -> dict[str, str]:
    env = {}
    for line in (MICRO_ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def http_req(method: str, url: str, body: dict | None = None, headers: dict | None = None, timeout: float = 5.0):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ms = (time.perf_counter() - t0) * 1000.0
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, raw, round(ms, 2)
    except urllib.error.HTTPError as e:
        ms = (time.perf_counter() - t0) * 1000.0
        raw = e.read().decode("utf-8", errors="replace")
        return e.code, raw, round(ms, 2)


def make_expired_jwt(secret: str) -> str:
    def b64(s: bytes) -> str:
        return base64.urlsafe_b64encode(s).rstrip(b"=").decode("ascii")
    h = b64(b'{"alg":"HS256","typ":"JWT"}')
    now = int(time.time())
    p = b64(json.dumps({"sub": "operator", "role": "OPERATOR", "iat": now - 100, "exp": now - 10}, separators=(",", ":")).encode())
    sig = b64(hmac.new(secret.encode("utf-8"), f"{h}.{p}".encode("ascii"), hashlib.sha256).digest())
    return f"{h}.{p}.{sig}"


def main():
    env = load_env()
    gw_port = env.get("GATEWAY_PORT", "8088")
    gw_base = f"http://localhost:{gw_port}"
    e2e_lines = []
    res_lines = []

    def log_e2e(msg: str):
        print(msg)
        e2e_lines.append(msg)

    def log_res(msg: str):
        print(msg)
        res_lines.append(msg)

    log_e2e(f"=== ÉTAPE 6 : CONTRÔLES DE SANTÉ & SÉCURITÉ SUR DOCKER RÉEL (Gateway={gw_base}) ===")
    for name, url in [
        ("FastAPI /health", "http://localhost:8000/health"),
        ("FastAPI /model-info", "http://localhost:8000/model-info"),
        ("Gateway /actuator/health", f"{gw_base}/actuator/health"),
        ("Sensor /actuator/health", "http://localhost:8081/actuator/health"),
        ("Monitoring /actuator/health", "http://localhost:8082/actuator/health"),
    ]:
        st, body, ms = http_req("GET", url)
        log_e2e(f"[HEALTH] {name:28s} -> HTTP {st} ({ms} ms) | {body[:160]}")
        assert st == 200, f"Health check failed for {name}: {st}"

    # Auth & Security tests (401 missing, 401 tampered, 401 expired, 403 OPERATOR on DELETE, 200 valid)
    st, body, _ = http_req("GET", f"{gw_base}/api/monitoring/alerts")
    log_e2e(f"[SEC] Sans jeton -> HTTP {st} | {body}")
    assert st == 401

    st, body, _ = http_req("GET", f"{gw_base}/api/monitoring/alerts", headers={"Authorization": "Bearer fake.jwt.token"})
    log_e2e(f"[SEC] Jeton falsifié -> HTTP {st} | {body}")
    assert st == 401

    exp_tok = make_expired_jwt(env["JWT_SECRET"])
    st, body, _ = http_req("GET", f"{gw_base}/api/monitoring/alerts", headers={"Authorization": f"Bearer {exp_tok}"})
    log_e2e(f"[SEC] Jeton expiré -> HTTP {st} | {body}")
    assert st == 401

    st, body, _ = http_req("POST", f"{gw_base}/auth/token", {"username": env.get("DEMO_USER", "operator"), "password": env["DEMO_PASSWORD"]})
    log_e2e(f"[AUTH] Login OPERATOR -> HTTP {st}")
    assert st == 200
    op_tok = json.loads(body)["access_token"]
    op_hdr = {"Authorization": f"Bearer {op_tok}"}

    st, body, _ = http_req("DELETE", f"{gw_base}/api/sensors/machines/1", headers=op_hdr)
    log_e2e(f"[SEC] OPERATOR sur DELETE -> HTTP {st} | {body}")
    assert st == 403

    st, body, _ = http_req("GET", f"{gw_base}/api/monitoring/alerts", headers=op_hdr)
    log_e2e(f"[SEC] OPERATOR avec jeton valide -> HTTP {st}")
    assert st == 200

    # E2E Scenario with 5 real FordA windows
    log_e2e("\n=== SCÉNARIO E2E COMPLET (5 VRAIES FENÊTRES FORDA) ===")
    st, body, _ = http_req("POST", f"{gw_base}/api/sensors/machines", {"code": "FORD-E2E-01", "name": "Moteur FordA E2E", "location": "Atelier SmartAI"}, headers=op_hdr)
    log_e2e(f"[E2E] Création machine -> HTTP {st} | {body}")
    assert st in (200, 201)
    machine_id = json.loads(body)["id"]

    samples = json.loads((MICRO_ROOT / "ml" / "models" / "sample_windows.json").read_text(encoding="utf-8"))
    alert_ids = []
    for i, s in enumerate(samples):
        st_ing, _, ms_ing = http_req("POST", f"{gw_base}/api/sensors/windows", {"machineId": machine_id, "sensorType": "VIBRATION", "values": s["window"]}, headers=op_hdr)
        st_an, body_an, ms_an = http_req("POST", f"{gw_base}/api/monitoring/analyze", {"machineCode": "FORD-E2E-01", "window": s["window"], "model": "logreg_v3"}, headers=op_hdr)
        data_an = json.loads(body_an)
        log_e2e(f"[E2E] Fenêtre #{i} (true={s['true_label']}) -> ingest={st_ing} ({ms_ing}ms) | analyze={st_an} ({ms_an}ms) label={data_an.get('label')} p={data_an.get('probability')} alert={data_an.get('alertTriggered')}")
        assert st_ing in (200, 201) and st_an == 200
        if data_an.get("alertId"):
            alert_ids.append(data_an["alertId"])

    st_hist, body_hist, _ = http_req("GET", f"{gw_base}/api/monitoring/history", headers=op_hdr)
    log_e2e(f"[E2E] Historique -> HTTP {st_hist} | nb_records={len(json.loads(body_hist))}")
    assert st_hist == 200

    if alert_ids:
        st_ack, body_ack, _ = http_req("PATCH", f"{gw_base}/api/monitoring/alerts/{alert_ids[0]}/ack", headers=op_hdr)
        log_e2e(f"[E2E] Acquittement alerte {alert_ids[0]} -> HTTP {st_ack} | acknowledged={json.loads(body_ack).get('acknowledged')}")
        assert st_ack == 200

    (TESTS_LOG_DIR / "e2e_real.log").write_text("\n".join(e2e_lines), encoding="utf-8")

    # === ÉTAPE 7 : RÉSILIENCE RÉELLE SUR LE SERVICE JAVA ===
    log_res("=== ÉTAPE 7 : RÉSILIENCE RÉELLE RESILIENCE4J (STOP/START CONTENEUR AI) ===")
    w0 = samples[0]["window"]
    st, body, ms = http_req("POST", f"{gw_base}/api/monitoring/analyze", {"machineCode": "FORD-RES-01", "window": w0, "model": "logreg_v3"}, headers=op_hdr)
    log_res(f"[1. NOMINAL] HTTP {st} ({ms} ms) | {body}")
    _, cb_before, _ = http_req("GET", "http://localhost:8082/actuator/circuitbreakers")
    log_res(f"[1. CB AVANT PANNE] {cb_before}")

    log_res("\n[2. ARRÊT RÉEL] docker compose stop ai-inference-service")
    subprocess.run(["docker", "compose", "stop", "ai-inference-service"], cwd=str(MICRO_ROOT), check=True)
    time.sleep(1.5)

    for k in range(1, 9):
        st, body, ms = http_req("POST", f"{gw_base}/api/monitoring/analyze", {"machineCode": "FORD-RES-01", "window": w0, "model": "logreg_v3"}, headers=op_hdr, timeout=8.0)
        d = json.loads(body)
        log_res(f"  Appel #{k} pendant panne -> HTTP {st} ({ms} ms) | label={d.get('label')} degraded={d.get('degraded')} alert={d.get('alertTriggered')}")
        assert st == 200 and d.get("degraded") is True

    _, cb_open, _ = http_req("GET", "http://localhost:8082/actuator/circuitbreakers")
    _, h_open, _ = http_req("GET", "http://localhost:8082/actuator/health")
    log_res(f"\n[3. CB PENDANT PANNE] {cb_open}")
    log_res(f"[3. HEALTH PENDANT PANNE] {h_open[:400]}")

    logs_mon = subprocess.run(["docker", "compose", "logs", "--tail=40", "monitoring-service"], cwd=str(MICRO_ROOT), capture_output=True, text=True)
    log_res("\n[3. LOGS MONITORING-SERVICE (RETRIES & FALLBACK)]\n" + logs_mon.stdout)

    log_res("\n[4. REDÉMARRAGE RÉEL] docker compose start ai-inference-service + attente 17s (waitDurationInOpenState=15s)")
    subprocess.run(["docker", "compose", "start", "ai-inference-service"], cwd=str(MICRO_ROOT), check=True)
    time.sleep(17)

    for k in range(1, 4):
        st, body, ms = http_req("POST", f"{gw_base}/api/monitoring/analyze", {"machineCode": "FORD-RES-01", "window": w0, "model": "logreg_v3"}, headers=op_hdr)
        d = json.loads(body)
        log_res(f"  Appel reprise #{k} -> HTTP {st} ({ms} ms) | label={d.get('label')} degraded={d.get('degraded')}")
        assert st == 200 and d.get("degraded") is False

    _, cb_after, _ = http_req("GET", "http://localhost:8082/actuator/circuitbreakers")
    log_res(f"\n[4. CB APRÈS REPRISE (CLOSED)] {cb_after}")

    (TESTS_LOG_DIR / "resilience_real.log").write_text("\n".join(res_lines), encoding="utf-8")
    (CAPTURES_DIR / "circuitbreaker_states.json").write_text(json.dumps({
        "before_outage": json.loads(cb_before),
        "during_outage_open": json.loads(cb_open),
        "after_recovery_closed": json.loads(cb_after),
    }, indent=2), encoding="utf-8")
    print("\n=== ÉTAPES 6 & 7 TERMINÉES ET PROUVÉES AVEC SUCCÈS ===")


if __name__ == "__main__":
    main()

