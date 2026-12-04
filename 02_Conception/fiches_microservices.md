# Fiches Descriptives des Microservices & Matrice des Communications (Sprint 1 — T1.1 à T1.14)

> Tous les composants, ports, entités et endpoints ci-dessous sont extraits directement du code source réel dans `services/` et `docker-compose.yml`.

---

## 1. Fiches individuelles des 4 microservices

### 1.1 `api-gateway`
- **Responsabilité :** Point d'entrée unique (reverse proxy), routage dynamique vers les services métier/IA, gestion CORS, authentification **JWT HS256** (`POST /auth/token`, BCrypt) et contrôle d'accès par rôle **RBAC** (`OPERATOR` / `ADMIN`, codes `401` / `403`).
- **Technologies :** Java 21, Spring Boot 3.4.2, Spring Cloud Gateway 2024.0.0, `spring-security-crypto` (BCrypt), Spring Boot Actuator.
- **Port interne / hôte Docker :** `8080` (mappé sur `${GATEWAY_PORT:-8088}:8080`).
- **Base de données :** Aucune (stateless).
- **Composants réels :** `ApiGatewayApplication`, `AuthController`, `JwtAuthFilter` (`GlobalFilter`), `JwtUtil` (RFC 7519 HS256, `secret >= 32` octets).

### 1.2 `sensor-service`
- **Responsabilité :** Référentiel des machines industrielles et ingestion/historisation des fenêtres vibratoires brutes de `500` échantillons.
- **Technologies :** Java 21, Spring Boot 3.4.2, Spring Web, Spring Data JPA, Bean Validation, PostgreSQL Driver, Actuator.
- **Port :** `8081`.
- **Base de données dédiée :** `sensor_db` (PostgreSQL 16, tables `machines`, `sensor_windows`).
- **Composants réels :** `SensorController`, `SensorService`, `MachineRepository`, `SensorWindowRepository`, entités `Machine` et `SensorWindow`, DTO `SensorDtos` (`CreateMachineRequest`, `IngestWindowRequest`).

### 1.3 `monitoring-service`
- **Responsabilité :** Orchestration de l'analyse IA (appel HTTP synchrone vers `ai-inference-service`), protection par **Resilience4j** (`@Retry` + `@CircuitBreaker` + timeout 2 s + fallback `DEGRADED_AI_UNAVAILABLE`), génération et acquittement des alertes (`CRITICAL` / `WARNING`), historique des inférences.
- **Technologies :** Java 21, Spring Boot 3.4.2, Spring Web (`RestClient`), Spring Data JPA, Resilience4j 2.2.0 (`resilience4j-spring-boot3`), Spring AOP, PostgreSQL Driver, Actuator.
- **Port :** `8082`.
- **Base de données dédiée :** `monitoring_db` (PostgreSQL 16, tables `inference_records`, `alerts`).
- **Composants réels :** `MonitoringController`, `MonitoringService`, `AiInferenceClient`, `InferenceRecordRepository`, `AlertRepository`, entités `InferenceRecord` et `Alert`, DTO `MonitoringDtos`.

### 1.4 `ai-inference-service`
- **Responsabilité :** Prétraitement des séries temporelles (`z_normalize`, extraction des 28 descripteurs `v3` FFT/temps) et inférence temps réel (`LogReg[v3]` par défaut, `CNN 1D` et `TCN` TorchScript en option).
- **Technologies :** Python 3.11, FastAPI 0.162.7, Uvicorn 0.54.0, Pydantic 2.14.4, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, joblib 1.6.0 (+ PyTorch optionnel).
- **Port :** `8000`.
- **Stockage :** Artefacts modèles en lecture seule montés dans `/models` (`logreg_v3.joblib`, `feature_design.json`, `model_meta.json`, `cnn1d_scripted.pt`, `tcn_scripted.pt`).

---

## 2. Matrice des communications interservices (100 % HTTP/REST synchrone)

| Émetteur | Récepteur | Protocole | Méthode & Endpoint | Données échangées | Résilience / Sécurité |
|---|---|---|---|---|---|
| `frontend` / Client | `api-gateway` | HTTP/REST | `POST /auth/token` | `{username, password}` → `{access_token, role}` | Public, BCrypt |
| `frontend` / Client | `api-gateway` | HTTP/REST | `/api/sensors/**`, `/api/monitoring/**`, `/api/ai/**` | JSON + `Authorization: Bearer <jwt>` | JWT HS256 (`401`), RBAC (`403`) |
| `api-gateway` | `sensor-service` | HTTP/REST | `/api/sensors/**` → `http://sensor-service:8081` | JSON + `X-Authenticated-User/Role` | Réseau interne Docker |
| `api-gateway` | `monitoring-service` | HTTP/REST | `/api/monitoring/**` → `http://monitoring-service:8082` | JSON + `X-Authenticated-User/Role` | Réseau interne Docker |
| `api-gateway` | `ai-inference-service` | HTTP/REST | `/api/ai/**` → `http://ai-inference-service:8000` (`StripPrefix=2`) | JSON | Réseau interne Docker |
| `monitoring-service` | `ai-inference-service` | HTTP/REST | `POST http://ai-inference-service:8000/predict` | `{window[500], model, threshold}` → `{predicted_class, label, score, alert_triggered, latency_ms}` | **Resilience4j** : Timeout 2 s, Retry ×2 (200 ms), CircuitBreaker (5 appels, 50 %, 15 s), fallback `DEGRADED_AI_UNAVAILABLE` |

*Communication asynchrone :* **Aucune** (justifié dans `02_Conception/catalogue_evenements.md` et `docs/DECISIONS.md` ADR-06).
