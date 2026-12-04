# Rapport de Réalisation — SAI-5 IndustryGuard Smart

**Équipe :** SmartAI — EMSI Marrakech  
**Répertoire monorepo :** `D:\PROJET DL\microservices\`  
**Date de mise à jour (post-audit) :** 2026-12-04

---

## 1. Architecture réalisée

L'application applique les principes du cours Microservices (Pr Mohamed LACHGAR) : **un service = une responsabilité**, **une base par service**, **aucun accès croisé aux tables**, **HTTP/REST synchrone** sans broker artificiel (ADR-06).

| Service | Stack | Port | Base dédiée | Endpoints principaux |
|---|---|---:|---|---|
| `api-gateway` | Spring Boot 3.4 / Spring Cloud Gateway | 8080 | — | `POST /auth/token`, routage `/api/sensors/**`, `/api/monitoring/**`, `/api/ai/**`, `/actuator/health` |
| `sensor-service` | Spring Boot 3.4 / Spring Data JPA | 8081 | `sensor_db` (PostgreSQL) | `POST/GET /api/sensors/machines`, `POST/GET /api/sensors/windows` |
| `monitoring-service` | Spring Boot 3.4 / RestClient / **Resilience4j** | 8082 | `monitoring_db` (PostgreSQL) | `POST /api/monitoring/analyze`, `GET /api/monitoring/alerts`, `PATCH /api/monitoring/alerts/{id}/ack`, `GET /api/monitoring/history` |
| `ai-inference-service` | Python 3.11 / FastAPI / scikit-learn / PyTorch | 8000 | — (artefacts RO) | `GET /health`, `GET /model-info`, `POST /predict` |
| `frontend` | HTML5 / JS / CSS / Nginx | 3000 | — | Tableau de bord opérateur (JWT, analyse 500 pts, alertes) |

---

## 2. Sécurité, Résilience et Observabilité

- **Sécurité Gateway (durcie lors de l'audit) :**
  - Authentification minimale par utilisateurs de démonstration hachés en **BCrypt** (`OPERATOR` et `ADMIN`), identifiants et `JWT_SECRET` fournis exclusivement via `.env` (aucun secret en dur dans le code ni `docker-compose.yml`, vérifié par `results/tests/secret_scan.log`).
  - Longueur minimale `JWT_SECRET >= 32` octets vérifiée au démarrage dans `JwtUtil.java` (lève `IllegalArgumentException` sinon).
  - Contrôle **RBAC** dans `JwtAuthFilter.java` : absence/invalidité/expiration de jeton → **`401 Unauthorized`** ; rôle `OPERATOR` sur `DELETE` ou `/api/admin/**` → **`403 Forbidden`** ; rôle `ADMIN` → autorisé.
  - *Note de sécurité :* mode démonstration académique ; en production, déléguer l'identité à un IdP externe (Keycloak / OAuth2).
- **Résilience (`monitoring-service`) :** `AiInferenceClient.java` annote `predict()` avec `@Retry(name="aiInference")` (2 tentatives, 200 ms) et `@CircuitBreaker(name="aiInference", fallbackMethod="fallbackPredict")` (fenêtre 5 appels, seuil 50 %, attente 15 s) + timeout HTTP 2 000 ms, basculant vers `DEGRADED_AI_UNAVAILABLE` + alerte `WARNING`.
- **Observabilité :** Actuator (`/actuator/health`, `/actuator/metrics`, `/actuator/circuitbreakers`), `/health` et `/model-info` FastAPI, healthchecks Docker Compose.

---

## 3. Résultats des tests réellement exécutés dans cette session

Tous les journaux bruts complets sont archivés dans `results/tests/`.

| Suite de tests | Commande exécutée | Statut réel | Fichier preuve |
|---|---|---|---|
| **ML & Anti-fuite** (`ml/tests/test_ml_pipeline.py`) | `python -m unittest discover -s ml/tests -v` | **7/7 PASS** (5.997 s) — parité `0.00e+00`, zéro chevauchement train/val/test, scaler train-only | `results/tests/ml_tests.log` |
| **FastAPI Inférence** (`services/ai-inference-service/tests/test_api.py`) | `python -m unittest discover -s services/ai-inference-service/tests -v` | **6/6 PASS** (0.786 s) — parité `< 1e-5` sur FordA réels, 422 NaN/longueur | `results/tests/fastapi_tests.log` |
| **Benchmark latence unifié + Diag RNN** (`ml/benchmark_audit.py`) | `python ml/benchmark_audit.py` | **Exécuté** — `CNN1D` TorchScript `p50=0.64 ms`, `LogReg[v3]` `p50=1.29 ms`, `TCN` `p50=2.64 ms` | `results/tests/benchmark_audit.log` |
| **Notebook exécutable** (`ml/notebooks/01_comparaison.ipynb`) | `python -m nbconvert --to notebook --execute ...` | **Exécuté** (`FAST_MODE=1`, 1 seed, 6 époques) → `01_comparaison_executed.ipynb` | `results/tests/notebook_exec.log` |
| **E2E, JWT & Simulation CircuitBreaker** (`tests/test_e2e_and_resilience.py`) | `python -m unittest discover -s tests -v` | **3/3 PASS** (0.764 s) | `results/tests/e2e_resilience_tests.log` |
| **Stack Docker Compose (6 conteneurs live)** | `docker compose up --build -d` + `docker compose ps` | **6/6 conteneurs UP** (`postgres`, `ai-inference`, `sensor`, `monitoring` *healthy*, `api-gateway` `:8088`, `frontend` `:3008`) | `results/tests/docker_ps.log` |
| **E2E HTTP réel & Sécurité 401/403 via Gateway** | `python tests/run_docker_e2e_resilience.py` | **PASS** : 401 (absent/falsifié/expiré), 403 (`OPERATOR` sur `DELETE`), 200/201 (login, machine, 5 fenêtres FordA, historique) | `results/tests/e2e_real.log` |
| **Résilience Resilience4j RÉELLE (stop/start conteneur AI)** | `docker compose stop/start ai-inference-service` | **PASS** : `CLOSED -> OPEN` (appels #1–3 timeout 2 s → fallback `DEGRADED_AI_UNAVAILABLE` ; #4–8 `CallNotPermittedException` fail-fast) → reprise `CLOSED` (39–44 ms) | `results/tests/resilience_real.log`, `03_Realisation/captures/circuitbreaker_states.json` |
| **Latence HTTP Docker réelle (200 POST)** | `POST http://localhost:8000/predict` (`logreg_v3`) | **`p50 = 15.28 ms`, `p95 = 26.70 ms`** (< SLA 50 ms) | `results/latency.csv` |
| **Maven `sensor-service`** | `mvn -B -U clean test` + `package` | **2/2 JUnit PASS + JAR construit** (`sensor-service-1.0.0.jar`) | `results/tests/mvn_sensor-service.log` |
| **Maven `monitoring-service`** | `mvn -B -U clean test` + `package` | **3/3 JUnit PASS** (dont Resilience4j `CLOSED -> OPEN`) **+ JAR construit** | `results/tests/mvn_monitoring-service.log` |
| **Maven `api-gateway`** | `mvn -B -U clean test` + `package` | **5/5 JUnit PASS** (BCrypt, `JWT_SECRET>=32`, 401/403 RBAC) **+ JAR construit** | `results/tests/mvn_api-gateway.log` |
| **Scan des secrets** | `Select-String` sur code & configs | **0 secret en dur** dans le code/configs | `results/tests/secret_scan.log` |

---

## 4. Limites et ce qui n'est PAS démontré (Règles R1 & R5)

1. **Entraînement et latence GPU CUDA non exécutés :** bien que le GPU **NVIDIA GeForce RTX 3060 Laptop (6 144 MiB, driver 617.48, CUDA 13.4)** soit présent (`results/tests/gpu_check.log`), l'environnement Python dispose de `torch 2.15.0+cpu` et le téléchargement du wheel `torch+cu126` (2.60 Go) depuis `download-r2.pytorch.org` a expiré (`ReadTimeoutError`). Le script complet `ml/gpu_full_pipeline.py` est prêt à être lancé sur une connexion plus rapide (voir `docs/environment.md`).
2. **Conteneur Docker `ai-inference-service` en mode `LogReg[v3]` (PyPI uniquement) :** pour contourner le timeout du CDN `download-r2.pytorch.org` lors du `docker build`, l'image Docker n'embarque pas PyTorch (`cnn1d`/`tcn` sont testés localement en Python 3.11 ; `logreg_v3` tourne en production Docker).
3. **Ports hôtes adaptés :** les ports `8080` et `3000` étant déjà occupés sur le poste hôte Windows, `docker-compose.yml` expose `api-gateway` sur `${GATEWAY_PORT:-8088}:8080` et `frontend` sur `${FRONTEND_PORT:-3008}:80`.
4. **Sécurité de niveau démonstration :** authentification BCrypt + RBAC (`OPERATOR`/`ADMIN`) alimentée par `.env`, sans IdP externe (Keycloak/OAuth2) ni révocation de jetons.
