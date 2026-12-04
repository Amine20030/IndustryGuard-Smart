# Catalogue des Événements Asynchrones (Sprint 2 — Justification d'absence de broker)

## 1. Inventaire des événements asynchrones
**Aucun événement asynchrone ni broker de messages (Kafka / RabbitMQ) n'est utilisé dans IndustryGuard Smart.**

| Producteur | Consommateur | Nom d'événement | Statut |
|---|---|---|---|
| *Néant* | *Néant* | *Aucun* | Communication **100 % synchrone HTTP/REST** |

## 2. Justification architecturale (conforme au cours Microservices & ADR-06)
Conformément au principe du cours (*« ne pas ajouter de complexité sans justification »*) et à l'adaptation SmartAI :
1. **Latence compatible temps réel en synchrone :** l'inférence FastAPI mesurée sur Docker est de **`15.3 ms` p50 / `26.7 ms` p95** (`results/latency.csv`), très inférieure au SLA de `50 ms` et au timeout Resilience4j de `2 000 ms`. L'opérateur attend une réponse immédiate sur le tableau de bord (`POST /api/monitoring/analyze` → verdict + alerte).
2. **Périmètre maîtrisé :** la plateforme comporte 4 microservices sans traitement par lots distribué ni fan-out multi-consommateurs.
3. **Résilience assurée sans file de messages :** la tolérance aux pannes du service IA est déjà garantie et prouvée en conditions réelles par **Resilience4j** (`@Retry` + `@CircuitBreaker` + fallback `DEGRADED_AI_UNAVAILABLE` + alerte `WARNING` en base `monitoring_db`, preuve dans `results/tests/resilience_real.log`).

## 3. Quand un broker deviendrait justifié (évolution future)
L'ajout d'un broker (ex. Kafka) ne se justifierait que lors du passage à l'échelle industrielle (centaines de capteurs en streaming continu > 1 000 fenêtres/s, découplage de l'ingestion et de l'entraînement continu, ou multiples consommateurs d'alertes : SMS, GMAO, SCADA).
