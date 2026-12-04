# Catalogue Complet des API REST (Sprint 2 — T2.x)

> Tous les endpoints, DTO et codes HTTP ci-dessous correspondent exactement au code source dans `services/`.
> En déploiement Docker local, la passerelle écoute sur `http://localhost:8088` (`${GATEWAY_PORT:-8088}:8080`).

---

## 1. `api-gateway` (`:8080` interne / `:8088` hôte)

| Méthode | Endpoint | Accès | Requête (JSON) | Réponse / Codes HTTP |
|---|---|---|---|---|
| `POST` | `/auth/token` | Public | `{"username":"operator","password":"..."}` | `200 OK` `{access_token, token_type:"Bearer", role}` · `401 Unauthorized` |
| `GET` | `/actuator/health` | Public | — | `200 OK` `{"status":"UP"}` |
| `*` | `/api/**` | Bearer JWT | Header `Authorization: Bearer <jwt>` | `401` si jeton absent/falsifié/expiré · `403` si `OPERATOR` tente `DELETE` ou `/api/admin/**` |

---

## 2. `sensor-service` (`:8081`, via `/api/sensors/**`)

| Méthode | Endpoint | Contrôleur | DTO Requête | Réponse / Codes HTTP |
|---|---|---|---|---|
| `POST` | `/api/sensors/machines` | `SensorController.createMachine` | `CreateMachineRequest(code, name, location)` (`@NotBlank`) | `201 Created` `Machine` · `400 Bad Request` |
| `GET` | `/api/sensors/machines` | `SensorController.listMachines` | — | `200 OK` `List<Machine>` |
| `POST` | `/api/sensors/windows` | `SensorController.ingestWindow` | `IngestWindowRequest(machineId, sensorType, values[500])` (`@Size(min=500,max=500)`) | `201 Created` `SensorWindow` · `400 Bad Request` |
| `GET` | `/api/sensors/windows/{machineId}` | `SensorController.recentWindows` | Path `machineId: Long` | `200 OK` `List<SensorWindow>` (20 dernières) |
| `GET` | `/actuator/health` | Actuator | — | `200 OK` `{"status":"UP"}` |

---

## 3. `monitoring-service` (`:8082`, via `/api/monitoring/**`)

| Méthode | Endpoint | Contrôleur | DTO Requête | Réponse / Codes HTTP |
|---|---|---|---|---|
| `POST` | `/api/monitoring/analyze` | `MonitoringController.analyze` | `AnalyzeRequest(machineCode, window[500], model?)` | `200 OK` `AnalyzeResponse(recordId, machineCode, modelUsed, label, probability, latencyMs, degraded, alertTriggered, alertId)` · `400 Bad Request` |
| `GET` | `/api/monitoring/alerts` | `MonitoringController.listAlerts` | Query `?activeOnly=false\|true` | `200 OK` `List<Alert>` |
| `PATCH` | `/api/monitoring/alerts/{id}/ack` | `MonitoringController.acknowledgeAlert` | Path `id: UUID` | `200 OK` `Alert` (`acknowledged=true`) · `404 Not Found` |
| `GET` | `/api/monitoring/history` | `MonitoringController.history` | — | `200 OK` `List<InferenceRecord>` (50 dernières) |
| `GET` | `/actuator/health` | Actuator | — | `200 OK` (inclut `components.circuitBreakers.details.aiInference`) |
| `GET` | `/actuator/circuitbreakers` | Actuator | — | `200 OK` état `CLOSED` / `OPEN` / `HALF_OPEN` de `aiInference` |

---

## 4. `ai-inference-service` (`:8000`, via `/api/ai/**`)

| Méthode | Endpoint | Schéma Pydantic | Réponse / Codes HTTP |
|---|---|---|---|
| `GET` | `/health` | — | `200 OK` `{"status":"UP","device":"cpu","models_loaded":{...},"default_model":"logreg_v3"}` |
| `GET` | `/model-info` | — | `200 OK` contenu de `ml/models/model_meta.json` |
| `POST` | `/predict` | `PredictRequest(window: list[float] len=500, model?: "logreg_v3"\|"cnn1d"\|"tcn", threshold?: 0..1)` | `200 OK` `PredictResponse(model_name, predicted_class, label, score, threshold, alert_triggered, latency_ms)` · `422` (NaN/longueur) · `503` (modèle non chargé) |
