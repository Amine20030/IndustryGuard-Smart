# Rapport de Conception Microservices — IndustryGuard Smart (SAI-5)
## Sprint 1 (Architecture Globale T1.1–T1.14) & Sprint 2 (Conception Détaillée T2.1–T2.15)

**Équipe :** Taha Ait Baissi, Mohamed Amine El Hezzam, Khalil Boucetta  
**Encadrant :** Pr. Mohamed Lachgar — EMSI Marrakech (Filière SmartAI)  
**Date :** Décembre 2026

---

## 1. Sprint 1 — Analyse des Besoins & Architecture Microservices (T1.1–T1.14)

### 1.1 Besoins fonctionnels et non fonctionnels (T1.1–T1.2)
**Besoins fonctionnels :**
- **BF1 (Gestion des équipements) :** Enregistrer, lister et consulter les machines industrielles et leurs capteurs.
- **BF2 (Ingestion de mesures) :** Recevoir et archiver des fenêtres de séries temporelles de 500 échantillons (format FordA).
- **BF3 (Inférence IA temps réel) :** Soumettre une fenêtre capteur au service d'inférence IA (`LogReg[v3]` par défaut, ou `1D CNN` TorchScript) et obtenir classe prédite, probabilité calibrée et latence en ms.
- **BF4 (Gestion des alertes) :** Appliquer un seuil configurable (0,50 par défaut) sur le score IA, générer automatiquement une alerte horodatée et permettre son acquittement par un opérateur.
- **BF5 (Authentification & Observabilité) :** Protéger les routes via jeton JWT HS256 au niveau de la Gateway et exposer l'état de santé (`/actuator/health`, `/health`).

**Besoins non fonctionnels :**
- **Latence :** Inférence unitaire < 50 ms (mesurée à **1,34 ms** pour `LogReg[v3]` et **0,87 ms** via FastAPI pour `1D CNN`).
- **Résilience :** Aucune erreur 500 propagée au client si le service IA tombe (Circuit Breaker + Retry + Timeout + Fallback).
- **Isolation des données :** Une base de données logique par microservice métier (*Database per Service*), zéro jointure SQL inter-services.
- **Reproductibilité :** Déploiement complet via `docker compose up`.

### 1.2 Acteurs et domaines métiers (T1.3–T1.4)
- **Opérateur industriel :** Consulte le tableau de bord, visualise les alertes et les acquitte.
- **Ingénieur maintenance :** Enregistre les machines, configure les seuils et consulte la santé du modèle IA.
- **Capteur / Automate PLC (simulé) :** Envoie les fenêtres de signaux vers l'API.

### 1.3 Architecture globale (T1.5–T1.9)
Voir le schéma source éditable [diagrams/architecture_globale.drawio](diagrams/architecture_globale.drawio) et son export haute résolution [diagrams/architecture_globale.png](diagrams/architecture_globale.png).

#### Tableau récapitulatif des microservices
| Microservice | Responsabilité | Technologies | Base de données | REST (Synchrone) | Événements (Asynchrone) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`api-gateway`** (`:8080`) | Point d'entrée unique, routage, validation JWT HS256, CORS | Spring Boot 3.4, Spring Cloud Gateway | Aucune (*stateless*) | `POST /auth/token`, `/api/sensors/**`, `/api/monitoring/**`, `/api/ai/**` | Aucun |
| **`sensor-service`** (`:8081`) | Référentiel machines/capteurs, ingestion et historique des fenêtres | Spring Boot 3.4, Spring Data JPA, Actuator | PostgreSQL (`sensor_db`) | `POST/GET /api/sensors/machines`, `POST/GET /api/sensors/windows` | Aucun |
| **`monitoring-service`** (`:8082`) | Orchestration d'analyse, appel IA résilient (Resilience4j), alertes & acquittements | Spring Boot 3.4, RestClient, Resilience4j, JPA, Actuator | PostgreSQL (`monitoring_db`) | `POST /api/monitoring/analyze`, `GET /api/monitoring/alerts`, `PATCH /api/monitoring/alerts/{id}/ack` | *Extension future : `AlertCreatedEvent`* |
| **`ai-inference-service`** (`:8000`) | Prétraitement spectral `v3` / $z$-norm + inférence `LogReg[v3]` / `CNN1D` | Python 3.11, FastAPI, scikit-learn, PyTorch TorchScript | Fichiers modèles versionnés (`ml/models/`) | `POST /predict`, `GET /health`, `GET /model-info` | Aucun |

### 1.4 Justification des choix architecturaux (T1.10–T1.14)
1. **Communication REST synchrone (pas de Kafka/RabbitMQ) :** L'inférence prend ~1 ms et l'opérateur a besoin d'une réponse immédiate. Ajouter un broker pour 4 services serait une complexité injustifiée (principe du cours Pr. Lachgar : *« ne pas ajouter de complexité sans justification »*, ADR-06).
2. **Isolation PostgreSQL (`sensor_db` / `monitoring_db`) :** Chaque service possède ses propres tables et son propre schéma ; `monitoring-service` référence uniquement `machineId` et `windowId` par identifiant logique.
3. **DNS Docker Compose au lieu d'Eureka/Config Server :** Pour 4 conteneurs fixes, le DNS interne Docker + `.env` suffit amplement (ADR-07).
4. **Sécurité & Résilience :** JWT HS256 vérifié dans `api-gateway` ; Resilience4j (`@CircuitBreaker`, `@Retry`, `@TimeLimiter`) dans `monitoring-service` sur l'appel à FastAPI.

---

## 2. Sprint 2 — Conception Détaillée (T2.1–T2.15)

### 2.1 Diagrammes sources et exports
- **Cas d'utilisation :** [diagrams/use_cases.puml](diagrams/use_cases.puml)
- **Diagramme de classes (entités JPA + cardinalités) :** [diagrams/class_diagram.puml](diagrams/class_diagram.puml)
- **Séquence nominale (Ingestion → Inférence → Alerte) :** [diagrams/sequence_inference.puml](diagrams/sequence_inference.puml)
- **Séquence de panne (Circuit Breaker Resilience4j) :** [diagrams/sequence_panne.puml](diagrams/sequence_panne.puml)
- **Processus métier BPMN 2.0 :** [diagrams/processus_bpmn.bpmn](diagrams/processus_bpmn.bpmn)

### 2.2 Catalogue des API REST (T2.9)
| Service | Méthode & Endpoint | Corps / Paramètres | Réponse | Codes HTTP |
| :--- | :--- | :--- | :--- | :--- |
| `api-gateway` | `POST /auth/token` | `{"username": "operator", "role": "OPERATOR"}` | `{"token": "<JWT>"}` | 200 |
| `sensor-service` | `POST /api/sensors/machines` | `{"code": "ENG-01", "name": "Moteur FordA #1", "location": "Hall A"}` | `MachineDto` | 201, 400 |
| `sensor-service` | `GET /api/sensors/machines` | — | `List<MachineDto>` | 200 |
| `sensor-service` | `POST /api/sensors/windows` | `{"machineId": 1, "sensorType": "AUDIO_MOTOR", "values": [500 floats]}` | `SensorWindowDto` | 201, 400 |
| `monitoring-service` | `POST /api/monitoring/analyze` | `{"machineId": 1, "windowId": 10, "values": [500 floats]}` | `AnalysisResponseDto` | 200, 400 |
| `monitoring-service` | `GET /api/monitoring/alerts` | `?acknowledged=false` | `List<AlertDto>` | 200 |
| `monitoring-service` | `PATCH /api/monitoring/alerts/{id}/ack` | — | `AlertDto` | 200, 404 |
| `ai-inference-service` | `POST /predict` | `{"window": [500 floats], "model": "logreg_v3"}` | `{"predicted_class": 1, "score": 0.94, "latency_ms": 1.2, "model_name": "logreg_v3"}` | 200, 422 |
| `ai-inference-service` | `GET /health` & `GET /model-info` | — | Statut + métadonnées modèle + SHA-256 | 200 |

### 2.3 Architecture interne par service Spring Boot (T2.12)
Chaque service suit strictement la séparation en couches :
`Controller` (validation REST & DTO) → `Service` (logique métier & Resilience4j) → `Repository` (Spring Data JPA) → `Entity` (PostgreSQL).

### 2.4 Vérification de cohérence inter-diagrammes (T2.15)
| Vérification | Statut | Preuve |
| :--- | :---: | :--- |
| Chaque cas d'utilisation (UC1–UC7) correspond à au moins un endpoint REST | OK | UC1→`/auth/token`, UC2→`/machines`, UC3→`/windows`, UC4→`/analyze`+`/predict`, UC5–6→`/alerts`, UC7→`/model-info` |
| Aucune table partagée entre `sensor_db` et `monitoring_db` | OK | `class_diagram.puml` + `application.yml` distincts |
| Le flux de panne Circuit Breaker est cohérent entre `sequence_panne.puml`, `processus_bpmn.bpmn` et `MonitoringService.java` | OK | Statut exact `DEGRADED_AI_UNAVAILABLE` partout |
| Le contrat d'entrée IA (`500 floats`) est identique entre ML (`export_model.py`), FastAPI (`main.py`) et Spring Boot (`AiClient.java`) | OK | Validé par test de parité (`0.00e+00`) |



---

## 10. Limites et ce qui n'est pas démontré au stade Conception

- **Conformité dataset :** Seul **FordA** est le dataset officiel de l'énoncé SAI-5 ; les expériences CWRU et Paderborn citées dans l'article scientifique sont des extensions complémentaires hors énoncé.
- **Validation runtime de l'architecture :** La conception (diagrammes `.drawio`, PlantUML, BPMN 2.0, contrats REST et matrice de cohérence T2.15) ne prouve pas à elle seule le bon fonctionnement réseau sous Docker Compose ni l'ouverture réelle du Circuit Breaker Resilience4j. Ces preuves doivent être complétées par l'équipe via `docs/A_LANCER_PAR_LEQUIPE.md`.
- **Sécurité :** L'authentification JWT HS256 + BCrypt/RBAC (`OPERATOR`/`ADMIN`) est conçue pour une démonstration académique ; un déploiement industriel nécessiterait HTTPS/TLS, un fournisseur d'identité externe (Keycloak/OAuth2) et la rotation des clés.
