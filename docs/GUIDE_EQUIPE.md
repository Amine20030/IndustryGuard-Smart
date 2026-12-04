# Guide de l'Équipe & Préparation à la Soutenance (`GUIDE_EQUIPE.md`)

Répartition recommandée pour l'équipe de 3 étudiants (**Taha Ait Baissi**, **Mohamed Amine El Hezzam**, **Khalil Boucetta**) — EMSI Marrakech, filière SmartAI.

---

## Membre A — Données, Machine Learning & Comparaison d'Algorithmes
- **Périmètre :** Étape 1 (FordA, CWRU, Paderborn), extraction spectrale `v3`, comparaison des 12 familles de modèles, tests statistiques TOST, calibration, robustesse au bruit, export des modèles.
- **Fichiers clés à lire en premier :**
  - `results/tableau_comparatif.md`
  - `03_Realisation/rapport_etape1.md`
  - `ml/export_model.py` et `ml/tests/test_ml_pipeline.py`
  - `../notebooks/01_forda_round4.ipynb` et `02_cwru_round4.ipynb`
- **Questions d'oral probables :**
  1. *Comment garantissez-vous qu'il n'y a aucune fuite de données ?* → Split fixé une fois avant fenêtrage, `StandardScaler` dans une `Pipeline`, design `v3` appris uniquement sur `TRAIN`, test scoré une seule fois.
  2. *Pourquoi LogReg v3 bat-il LogReg v1 de +24,6 points ?* → `v1` écrasait les 250 bins FFT en 8 bandes larges alors que 97 % de l'information FordA vit dans les bins 1–64 ; `v3` alloue 16 bandes selon la masse d'effet $\eta^2$ sur le train.
  3. *Quelle est la formule du champ récepteur du TCN ?* → $R = 1 + 2(k-1)(2^n - 1)$.

## Membre B — Microservices Spring Boot, FastAPI, Résilience & Docker
- **Périmètre :** Architecture backend (`api-gateway`, `sensor-service`, `monitoring-service`, `ai-inference-service`), sécurité JWT, Resilience4j (Circuit Breaker, Retry, Timeout), PostgreSQL (Database per Service), Docker Compose, tests E2E.
- **Fichiers clés à lire en premier :**
  - `docker-compose.yml`
  - `services/ai-inference-service/app/main.py`
  - `services/monitoring-service/src/main/java/com/industryguard/monitoring/service/MonitoringService.java`
  - `services/api-gateway/src/main/java/com/industryguard/gateway/security/JwtAuthFilter.java`
- **Questions d'oral probables :**
  1. *Pourquoi ne pas avoir mis Kafka ou RabbitMQ ?* → Latence d'inférence < 1,5 ms et besoin de réponse synchrone immédiate ; ajouter un broker serait de la sur-ingénierie (ADR-06).
  2. *Que se passe-t-il si FastAPI tombe en panne ?* → `monitoring-service` détecte l'échec via Resilience4j, tente un retry, ouvre le Circuit Breaker et bascule sur un *fallback* qui enregistre la mesure en statut `DEGRADED_AI_UNAVAILABLE`.
  3. *Comment assurez-vous l'isolation des bases de données ?* → Deux bases distinctes (`sensor_db` et `monitoring_db`), aucun partage de tables ni de clés étrangères SQL entre services.

## Membre C — Conception UML/BPMN, Article Scientifique & Documentation
- **Périmètre :** Sprint 1 (T1.1–T1.14), Sprint 2 (T2.1–T2.15), diagrammes (Architecture Draw.io, UML PlantUML, BPMN 2.0), article scientifique IEEE/Elsevier (`01_Article/`), rapports de conception et réalisation, cohérence globale.
- **Fichiers clés à lire en premier :**
  - `02_Conception/rapport_conception.md` et `02_Conception/diagrams/`
  - `01_Article/IndustryGuard_Article.pdf`
  - `docs/DECISIONS.md` et `JOURNAL.md`
- **Questions d'oral probables :**
  1. *Comment lire votre schéma d'architecture ?* → Flèches continues = appels REST synchrones (avec méthode HTTP et endpoint) ; flèches pointillées = extension asynchrone future documentée.
  2. *Pourquoi Paderborn échoue-t-il sous le hasard (< 0,33) ?* → Découpage strict par roulement physique avec seulement 4 roulements par classe : l'identité mécanique du roulement domine la signature du défaut.
  3. *Comment vérifiez-vous la cohérence entre diagrammes (T2.15) ?* → Matrice de traçabilité (Cas d'utilisation ↔ API REST ↔ Entités JPA ↔ Séquences ↔ BPMN) dans `02_Conception/rapport_conception.md`.

