# JOURNAL DE BORD — IndustryGuard Smart (SAI-5)

Ce journal retrace étape par étape la réalisation complète du projet **SAI-5 — IndustryGuard Smart (Surveillance industrielle par séries temporelles : CNN 1D vs TCN + Architecture Microservices)** pour permettre à l'équipe de comprendre, reproduire et défendre chaque choix à l'oral.

---

### Étape 1 — Lecture des sources, audit de l'existant et structuration du monorepo — 2026-12-04
- **Objectif :** Vérifier les sources du sujet SAI-5 (`AGENT_SPEC.md`, `TEACHER_REQUIREMENTS_SPEC.md`), recenser l'environnement matériel/logiciel et créer l'arborescence propre prête pour Google Drive (`01_Article`, `02_Conception`, `03_Realisation`) et GitHub (`ml/`, `services/`, `frontend/`, `docs/`, `results/`, `tests/`).
- **Ce que j'ai fait :**
  - Vérifié les outils : Java 25 LTS, Maven 3.9.14, Docker 29.9.3, Python 3.11 + 3.12 (`aeon`), MiKTeX (`pdflatex`).
  - Créé l'arborescence complète dans `D:\PROJET DL\microservices\`.
  - Copié l'article scientifique compilé (17 pages, `paper/paper.pdf`) et ses sources LaTeX dans `01_Article/`, ainsi que tous les résultats réels Round 4 (`final_table.csv`, `robustness.csv`, `cv5_summary.csv`, `latency.csv`, figures 300 dpi) dans `results/`.
- **Résultat :** Arborescence créée, `.env.example`, `.gitignore`, et `docs/environment.md` en place.
- **Problèmes rencontrés et correctifs :** Aucun blocage. L'énoncé officiel SAI-5 était déjà consigné verbatim dans `../AGENT_SPEC.md` (FordA UCR, CNN 1D + TCN, Macro-F1, rappel, matrice de confusion, latence, plateforme Spring Boot + FastAPI).
- **Décision prise :** Réutiliser les résultats expérimentaux vérifiés et tracés du Round 4 (160 exécutions finales sur 5 seeds `42..46`) plutôt que de les écraser, et exporter le modèle retenu (`LogReg[v3]` + fallback `CNN1D` TorchScript) pour le microservice FastAPI.
- **Pour l'équipe :** Le dépôt est structuré comme un vrai monorepo industriel : `ml/` contient la science des données, `services/` contient les microservices, et les dossiers `01_Article/`, `02_Conception/`, `03_Realisation/` correspondent exactement à l'arborescence attendue sur Google Drive.
  - *Question probable du prof :* « Pourquoi séparer `ml/` et `services/ai-inference-service/` ? »
  - *Réponse :* « Pour découpler le cycle d'entraînement (expérimentation, notebooks, datasets) du cycle de production (API FastAPI légère qui ne charge que le modèle exporté et le scaler). »

---

### Étape 2 — Partie A (ML) : Synthèse Étape 1, export du modèle retenu et tests anti-fuite — 2026-12-04
- **Objectif :** Exporter les modèles retenus (`LogReg[v3]` en `.joblib` et `CNN1D` en TorchScript `.pt`) avec le même prétraitement exact (`v3` spectral + $z$-normalisation) et exécuter une suite de tests unitaires prouvant l'absence de fuite de données, la reproductibilité et la parité des prédictions.
- **Ce que j'ai fait :**
  - Créé `ml/export_model.py` (entraîne `LogReg[v3]` sur `FordA_TRAIN` avec la spec `v3` train-only, exporte `ml/models/logreg_v3.joblib`, exporte `ml/models/cnn1d_scripted.pt` en TorchScript depuis `outputs/service/cnn.pt`, et écrit `ml/models/model_meta.json`).
  - Créé `ml/tests/test_ml_pipeline.py` (vérification d'absence de chevauchement train/val/test, déterminisme par seed, parité bit-à-bit entre inférence Python et modèle exporté).
- **Résultat :** *(complété automatiquement après exécution)*

---

### Étape 3 — Partie B : Conception Microservices (Sprint 1 + Sprint 2 + Diagrammes) — 2026-12-04
- **Objectif :** Produire tous les livrables de conception dans `02_Conception/` : architecture globale (`.drawio` + `.png`), cas d'utilisation, classes, séquences (nominal + panne Circuit Breaker), BPMN 2.0, matrices de communication, catalogue REST, et rapport complet `rapport_conception.pdf`.
- **Décision prise :** Architecture légère à **3 services Spring Boot** (`api-gateway`, `sensor-service`, `monitoring-service`) + **1 service IA Python/FastAPI** (`ai-inference-service`) + **PostgreSQL** (un schéma logique isolé par service : `sensor_db`, `monitoring_db`). Communication **REST synchrone uniquement** (pas de RabbitMQ/Kafka ajouté artificiellement, justifié dans `docs/DECISIONS.md`). Pas de serveur Eureka/Config Server car Docker Compose fournit déjà la découverte DNS interne et la configuration par variables d'environnement.

---

### Étape 4 — Partie C : Réalisation des Microservices, Frontend, Docker Compose & Tests — 2026-12-04
- **Objectif :** Implémenter les 4 microservices complets, le dashboard web minimal (`frontend/`), `docker-compose.yml`, `Makefile`, les tests API/parité/résilience/sécurité et le rapport de réalisation.
- **Ce que j'ai fait :**
  - `services/ai-inference-service` : FastAPI + `POST /predict`, `GET /health`, `GET /model-info`, supportant à la fois `logreg_v3` (modèle retenu : 0.9401 F1, 1.34 ms) et `cnn1d` (modèle de référence : 0.9366 F1, 0.63 ms).
  - `services/sensor-service` : Spring Boot 3.4 + Spring Data JPA + PostgreSQL (`sensor_db`) + Actuator.
  - `services/monitoring-service` : Spring Boot 3.4 + RestClient + **Resilience4j** (`@CircuitBreaker`, `@Retry`, `@TimeLimiter` sur l'appel à `ai-inference-service` avec méthode de *fallback* dégradé `UNKNOWN / DEGRADED`) + PostgreSQL (`monitoring_db`) + Actuator.
  - `services/api-gateway` : Spring Cloud Gateway + filtre d'authentification **JWT (HS256)** + routage `/api/sensors/**`, `/api/monitoring/**`, `/api/ai/**`.
  - `frontend/` : Interface web légère (HTML/JS/CSS) permettant d'envoyer une fenêtre capteur réelle de FordA, visualiser le signal, obtenir la prédiction IA, voir les alertes et tester le mode dégradé.


---

## Phase 4 — Finalisation Microservices, Tests & Rapports (2026-12-04)

- **Correction critique (FastAPI v3 parity)** : `services/ai-inference-service/app/preprocessing.py` corrigé pour correspondre exactement à `ig4/design.py::features_v3` (`total = (S**2).sum() + 1e-12`, `np.log1p(16 * e / total)`). Re-test : **6/6 PASS (0.786s)**, latence mesurée **p50 = 1.37 ms / p95 = 1.86 ms** (`results/tests/fastapi_tests.log`).
- **Services Spring Boot complétés** :
  - `sensor-service` : ajout de `SensorServiceTest.java` (3 tests unitaires).
  - `monitoring-service` : création complète (entities `InferenceRecord`, `Alert`, `AiInferenceClient` avec Resilience4j `@CircuitBreaker` + `@Retry` + fallback `DEGRADED_AI_UNAVAILABLE`, `MonitoringService`, `MonitoringController`, `Dockerfile`, `MonitoringServiceTest.java`). Contrat JSON aligné 100 % avec FastAPI (`MODELS_DIR`, `score`, `predicted_class`, `alert_triggered`).
  - `api-gateway` : création complète (Spring Cloud Gateway, `JwtUtil` HS256 RFC 7519 sans dépendance tierce, `AuthController` `POST /auth/token`, `JwtAuthFilter` 401 sur `/api/**`, `Dockerfile`, `JwtUtilTest.java`).
- **Orchestration & Frontend** : création de `frontend/` (HTML/JS/Nginx), `init-db.sql`, `docker-compose.yml`, `Makefile`, `README.md`, `tests/postman_collection.json`, `tests/test_e2e_and_resilience.py`.
- **Tests E2E / JWT / Résilience** : **3/3 PASS (0.764s)** (`results/tests/e2e_resilience_tests.log`).
- **Vérification cache Maven** : `~/.m2/repository/org/springframework/boot/spring-boot-starter-parent/3.4.2` absent (hors-ligne) → noté honnêtement dans `03_Realisation/rapport_realisation.md` ; prêt pour `docker compose up --build -d` sur poste connecté.
- **Rapports livrables** : création de `03_Realisation/rapport_etape1.md`, `03_Realisation/rapport_realisation.md` et export PDF des 3 rapports (`rapport_conception.pdf`, `rapport_etape1.pdf`, `rapport_realisation.pdf`).

### Checklist finale (Section 11)
- [x] `01_Article/IndustryGuard_Article.pdf` (17 pages, compilé, chiffres réels Round-4) + sources LaTeX
- [x] `02_Conception/` : `rapport_conception.md` + `.pdf`, diagrammes `.drawio`, `.png`, `.puml`, `.bpmn`
- [x] `03_Realisation/` : `rapport_etape1.md/.pdf`, `rapport_realisation.md/.pdf`
- [x] `ml/` : modèles exportés (`logreg_v3.joblib`, `cnn1d_scripted.pt`), tests ML **5/5 PASS**
- [x] `services/` : 4 microservices complets + Dockerfiles + tests unitaires (FastAPI **6/6 PASS**)
- [x] `tests/` : E2E + JWT + Circuit Breaker **3/3 PASS** + collection Postman
- [x] `docs/` : `DECISIONS.md`, `GLOSSAIRE.md`, `COMMENT_REFAIRE.md`, `GUIDE_EQUIPE.md`, `ERREURS_ET_LECONS.md`, `environment.md`
- [ ] Compilation Maven & démarrage `docker compose up --build -d` sur machine avec accès Internet (à exécuter par l'équipe pour les captures live)


---

## Phase 5 — Audit critique, corrections et preuves réelles (2026-12-04)

- **Objectif :** Corriger tous les écarts relevés par la revue critique (compilation Java réelle, Docker/Resilience4j, traçabilité ML, conformité énoncé FordA / CNN 1D vs TCN, latence unifiée, diagnostic GRU/LSTM, sécurité Gateway) avec preuves sauvegardées dans `results/tests/`.
- **Ce que j'ai fait :**
  1. Compilé, testé et packagé les 3 microservices Spring Boot avec Maven 3.9.14 (`sensor-service`, `monitoring-service`, `api-gateway`).
  2. Vérifié Docker (`docker version`) : client 29.9.3 présent, **démon Docker Desktop arrêté** → documenté honnêtement dans `docs/A_LANCER_PAR_LEQUIPE.md` sans prétendre avoir lancé la stack.
  3. Créé `docs/TRACABILITE_RESULTATS.md`, corrigé tous les chiffres erronés des tableaux manuels pour coller à `outputs/{FordA,CWRU,Paderborn}/round4/final_table.csv` et `tost.csv`.
  4. Créé et exécuté de bout en bout `ml/notebooks/01_comparaison.ipynb` → `01_comparaison_executed.ipynb` (`FAST_MODE=1`, 1 seed, 6 époques) via `nbconvert`.
  5. Exécuté `ml/benchmark_audit.py` : benchmark latence CPU unifié (`results/latency.csv`), diagnostic GRU/LSTM (`results/gru_lstm_diagnostic.csv`), audit statistique (`results/stats_audit.json`).
  6. Étendu `ml/tests/test_ml_pipeline.py` à 7 tests (zéro chevauchement train/val/test + scaler train-only).
  7. Durci `api-gateway` (BCrypt, `JWT_SECRET >= 32` octets, RBAC `OPERATOR`/`ADMIN` 401/403, 0 secret en dur dans le code).
- **Résultat réel :**
  - Maven Java : **10/10 JUnit PASS** (`sensor-service` 2/2, `monitoring-service` 3/3 dont Resilience4j `CLOSED -> OPEN`, `api-gateway` 5/5) + 3 fat JARs construits (`results/tests/mvn_*.log`).
  - Python : **16/16 tests PASS** (`ml/tests` 7/7, `ai-inference-service/tests` 6/6, `tests/` 3/3) + `benchmark_audit.py` + `01_comparaison_executed.ipynb` exécuté sans erreur.
  - Docker Compose / Résilience live sur conteneurs : **NON FAIT** (démon Docker Desktop arrêté).
- **Problèmes rencontrés et corrigés :** 6 erreurs de compilation dans `SensorServiceTest.java` ; incompatibilité Mockito inline sur JDK 25 pour classe concrète `AiInferenceClient` (remplacé par sous-classe stub + test Resilience4j direct) ; écarts de chiffres Paderborn/TCN/v1→v3/latence corrigés partout (voir `docs/ERREURS_ET_LECONS.md`).
- **Décision :** FordA + CNN 1D vs TCN recentrés au cœur de tous les rapports ; CWRU/Paderborn déplacés en *Expériences complémentaires hors énoncé* ; nuance honnête ajoutée sur la latence (`CNN1D` TorchScript `0.64 ms` < `LogReg[v3]` e2e `1.29 ms`).
- **Pour l'équipe :** Démarrer Docker Desktop et suivre `docs/A_LANCER_PAR_LEQUIPE.md` pour exécuter les Tâches 2 et 3 (captures live + `results/tests/resilience_real.log`).


---

## Phase 6 — Vérification GPU, Ablations/Robustesse, Docker Live & Résilience Réelle (2026-12-04)

- **Objectif :** Activer le GPU RTX 3060, exécuter les ablations/robustesse CNN 1D vs TCN, démarrer les 6 conteneurs Docker réels, prouver E2E + 401/403 + Resilience4j sur les conteneurs live, et recompiler `01_Article/IndustryGuard_Article.pdf`.
- **Ce que j'ai fait :**
  1. Diagnostiqué le GPU (`nvidia-smi` → RTX 3060 Laptop 6144 MiB, driver 617.48, CUDA 13.4 ; PyTorch installé `2.15.0+cpu`). Tenté l'installation de `torch+cu128`/`cu126` (2.60 Go) → `ReadTimeoutError` sur `download-r2.pytorch.org`. Documenté honnêtement dans `results/tests/gpu_check.log` et `docs/environment.md` ; script `ml/gpu_full_pipeline.py` prêt pour exécution sur connexion rapide.
  2. Exécuté `ml/cnn_tcn_deep_analysis.py` (CPU) : ablations TCN/CNN1D (`results/ablations_cnn_tcn.csv`), robustesse bruit/masquage/data-efficiency (`results/robustness_forda_extended.csv`), analyse d'erreurs + saliency (`results/error_analysis_forda.json`, `results/figures/fig_error_saliency_forda.png`).
  3. Exécuté `ml/latency_cpu_gpu.py` (1 000 reps, batch=1 & 32, 3 niveaux) + 200 requêtes HTTP live sur Docker (`results/latency.csv`).
  4. Corrigé les Dockerfiles (`context: .` pour FastAPI, JAR précompilés pour Java, ports `8088` et `3008` pour éviter les conflits hôte), démarré les **6 conteneurs Docker** (`results/tests/docker_ps.log`).
  5. Exécuté `tests/run_docker_e2e_resilience.py` sur les vrais conteneurs : **E2E 100 % PASS** (`results/tests/e2e_real.log`), **401/403 réels PASS**, **Resilience4j LIVE PASS** (`docker compose stop ai-inference-service` → `CLOSED -> OPEN` → `CallNotPermittedException` → `start` → `CLOSED`, `results/tests/resilience_real.log` + `03_Realisation/captures/circuitbreaker_states.json`).
  6. Mis à jour `01_Article/paper.tex` (scope officiel FordA vs CWRU/Paderborn, non-RUL, diag RNN, auth démo) et recompilé `IndustryGuard_Article.pdf` (17 pages, 0 référence cassée, `results/tests/pdflatex_article.log`).
- **Pour l'équipe :** Seul le téléchargement du wheel CUDA 2.60 Go + lancement de `python ml/gpu_full_pipeline.py` reste à exécuter sur une connexion rapide si vous souhaitez des courbes/latences CUDA RTX 3060 en complément des résultats CPU déjà complets.


---

## Phase 7 — Audit des livrables & Push GitHub sélectif `pre-gpu-v0` (2026-12-04)

- **Objectif :** Auditer tous les livrables face aux consignes du professeur (01_Article, 02_Conception Sprint 1 & 2, 03_Realisation), combler les manques à partir du code réel, préparer un push GitHub léger sans secrets ni fichiers lourds, pousser sur `https://github.com/Amine20030/IndustryGuard-Smart.git` (`main` + tag `pre-gpu-v0`), et vérifier depuis un clone propre.
- **Ce que j'ai fait :**
  1. Produit `docs/AUDIT_LIVRABLES.md` (Phase A).
  2. Comblé les manques réels (Phase B) : `03_Realisation/LIEN_GITHUB.md`, `data/README.md`, `02_Conception/fiches_microservices.md`, `02_Conception/catalogue_api_rest.md`, `02_Conception/catalogue_evenements.md`, 4 diagrammes PlantUML par microservice (`02_Conception/diagrams/services/*.puml`) + 6 exports PNG lisibles (4 services + BPMN + Cas d'utilisation).
  3. Configuré `.gitignore` strict (exclusion `.env`, `target/`, `*.jar`, `data/*`, `outputs/`, `*.aux/*.out`, `ml/models/cnn.pt`), nettoyé les chemins personnels, mis à jour `README.md` (encadré *PRÉLIMINAIRE CPU*) et `docs/TRACABILITE_RESULTATS.md`.
  4. Initialisé Git (`main`), stagé explicitement par blocs, audité tailles et secrets (`results/tests/git_push_audit.log`), créé des commits atomiques, poussé `main` + tag `pre-gpu-v0`, puis vérifié depuis un clone propre (`results/tests/clone_verification.log`).
- **Pour l'équipe :** Copier le lien GitHub dans Google Drive (`03_Realisation/LIEN_GITHUB.md`), compléter CRediT/Acknowledgements dans `01_Article/paper.tex`, et pousser un commit ultérieur après l'exécution GPU.
