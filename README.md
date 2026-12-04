# IndustryGuard Smart — SAI-5 (EMSI Marrakech, SmartAI)

> **État :** Livrables Sprint 1/2, article scientifique, rapports et résultats **PRÉLIMINAIRES (exécution CPU)**. Les résultats finaux **GPU (RTX 3060)** seront ajoutés dans un commit ultérieur.

> **Surveillance industrielle par séries temporelles (dataset officiel FordA — CNN 1D vs TCN)** : benchmark rigoureux sans fuite de 12 familles de modèles (5 seeds 42–46) + architecture microservices prête pour Docker (Spring Boot 3.4, FastAPI, Resilience4j, JWT HS256 + BCrypt/RBAC, PostgreSQL).

---

## 1. Prérequis & Démarrage rapide

**Prérequis :** Python 3.11+, Java 21+, Maven 3.9+, Docker Desktop (Compose v2+).

```bash
# 1. Cloner le dépôt et copier la configuration d'environnement (ne jamais commiter .env)
git clone https://github.com/Amine20030/IndustryGuard-Smart.git
cd IndustryGuard-Smart
cp .env.example .env
# Éditer .env : définir JWT_SECRET (>= 32 caractères), DEMO_PASSWORD, ADMIN_PASSWORD, POSTGRES_PASSWORD

# 2. (Optionnel, pour réentraîner / tester le ML) Télécharger le dataset officiel FordA
python scripts/download_data.py

# 3. (Optionnel, déjà exportés dans ml/models/ < 1 Mo) Régénérer les modèles de production
python ml/export_model.py

# 4. Compiler les 3 microservices Java (sans tests ou avec tests JUnit)
cd services/sensor-service && mvn -B clean test && mvn -B -DskipTests package && cd ../..
cd services/monitoring-service && mvn -B clean test && mvn -B -DskipTests package && cd ../..
cd services/api-gateway && mvn -B clean test && mvn -B -DskipTests package && cd ../..

# 5. Lancer la plateforme complète (6 conteneurs Docker)
docker compose up --build -d
docker compose ps
```

Accès locaux après `docker compose up` :
- **Frontend Tableau de bord** : `http://localhost:3008` (`${FRONTEND_PORT:-3008}:80`)
- **API Gateway (point d'entrée unique, JWT HS256 + RBAC)** : `http://localhost:8088` (`${GATEWAY_PORT:-8088}:8080`)
- **Documentation OpenAPI FastAPI (service IA)** : `http://localhost:8000/docs`
- **Actuator Health / CircuitBreakers** : `http://localhost:8081/actuator/health`, `http://localhost:8082/actuator/circuitbreakers`

### Lancer les tests automatisés
```bash
python -m unittest discover -s ml/tests -v
python -m unittest discover -s services/ai-inference-service/tests -v
python -m unittest discover -s tests -v
# E2E & Résilience live sur Docker (après docker compose up -d) :
python tests/run_docker_e2e_resilience.py
```

---

## 2. Comparaison centrale de l'énoncé : **CNN 1D vs TCN** (FordA officiel, résultats préliminaires CPU)

Tous les chiffres proviennent de [results/tableau_comparatif.csv](results/tableau_comparatif.csv), [results/ablations_cnn_tcn.csv](results/ablations_cnn_tcn.csv), [results/robustness_forda_extended.csv](results/robustness_forda_extended.csv) et [results/latency.csv](results/latency.csv).

| Critère | **CNN 1D** (référence) | **TCN** (architecture imposée) | **LogReg[v3]** (production défaut) |
|---|---:|---:|---:|
| **FordA Test Macro-F1 (Round-4, n=5)** | `0.9366 ± 0.0019` | **`0.9398 ± 0.0021`** | **`0.9401 ± 0.0000`** |
| **TCN `mean-pool` (ablation, n=3)** | `0.9055 ± 0.0018` | **`0.9502 ± 0.0076`** | — |
| **Paramètres / Champ réceptif (RF)** | `91 457` / `31` pts | **`27 553`** / **`3 061` pts** | `29` / Global (FFT) |
| **Robustesse bruit `σ=0.1` / masquage `10%`** | `0.9024` / `0.9308` | **`0.9235` / `0.9420`** | `0.4354` / `0.3262` |
| **Latence CPU B=1 `preproc+model` (p50/p95)** | **`0.79 / 0.90 ms`** | `1.56 / 1.93 ms` | `1.30 / 1.50 ms` |
| **Latence HTTP Docker B=1 (200 POST)** | — | — | **`15.28 / 26.70 ms`** |

> **Expériences complémentaires hors énoncé** (article scientifique uniquement, voir [docs/TRACABILITE_RESULTATS.md](docs/TRACABILITE_RESULTATS.md)) : CWRU 0.007" (`LogReg[v3] 0.9974`, `CNN1D 0.9964`, `TCN 0.8025`) et Paderborn hors-distribution par roulement (`ROCKET 0.2146`, `TCN 0.1145`, `CNN1D 0.0891`, `LogReg[v3] 0.0567`).

---

## 3. Architecture Microservices

| Service | Port interne (hôte) | Techno | Base dédiée | Rôle |
|---|---:|---|---|---|
| `api-gateway` | `8080` (`8088`) | Spring Cloud Gateway | — | Routage unique, CORS, **JWT HS256**, **BCrypt** + **RBAC (`401`/`403`)** |
| `sensor-service` | `8081` (`8081`) | Spring Boot 3.4 + JPA | `sensor_db` | Parc machines et ingestion des fenêtres 500 pts |
| `monitoring-service` | `8082` (`8082`) | Spring Boot 3.4 + Resilience4j | `monitoring_db` | Orchestration IA, **Circuit Breaker / Retry / Fallback `DEGRADED_AI_UNAVAILABLE`**, alertes |
| `ai-inference-service` | `8000` (`8000`) | Python 3.11 + FastAPI | — (artefacts RO) | Inférence temps réel (`LogReg[v3]`, `CNN 1D`, `TCN`) |
| `frontend` | `80` (`3008`) | HTML/JS/CSS + Nginx | — | Interface opérateur |

---

## 4. Arborescence des livrables (Google Drive & GitHub)

- [01_Article/](01_Article/) : Article scientifique compilé (`IndustryGuard_Article.pdf`, 17 pages) + sources LaTeX et figures.
- [02_Conception/](02_Conception/) : `rapport_conception.md/.pdf`, `fiches_microservices.md`, `catalogue_api_rest.md`, `catalogue_evenements.md`, diagrammes globaux et par microservice (`diagrams/`).
- [03_Realisation/](03_Realisation/) : `rapport_etape1.md/.pdf`, `rapport_realisation.md/.pdf`, `LIEN_GITHUB.md`, `captures/`.
- [services/](services/), [frontend/](frontend/), [ml/](ml/), [results/](results/), [tests/](tests/), [docs/](docs/), [JOURNAL.md](JOURNAL.md).
