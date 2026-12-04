# Lien du Dépôt GitHub — SAI-5 IndustryGuard Smart

- **Dépôt officiel :** https://github.com/Amine20030/IndustryGuard-Smart.git
- **Branche principale :** `main`
- **Tag pré-GPU (résultats CPU vérifiés + microservices complets) :** `pre-gpu-v0`

## Contenu versionné (push sélectif léger)
- `01_Article/` : article scientifique compilé (`IndustryGuard_Article.pdf`) + sources LaTeX et figures.
- `02_Conception/` : rapport de conception Sprint 1 & 2, fiches microservices, catalogues API/événements, diagrammes globaux et par microservice (sources éditables + exports PNG).
- `03_Realisation/` : rapports Étape 1 et Réalisation (Markdown + PDF), captures/preuves d'exécution, `LIEN_GITHUB.md`.
- `services/` : code source des 4 microservices (`api-gateway`, `sensor-service`, `monitoring-service`, `ai-inference-service`), Dockerfiles et tests unitaires (sans `target/` ni `.jar`).
- `frontend/` : tableau de bord opérateur HTML/JS/CSS + Nginx Dockerfile.
- `ml/` : scripts d'export, d'audit, pipeline GPU prêt, notebook exécutable et modèles légers exportés (`< 1 Mo` total).
- `results/` : CSV de résultats, figures PNG et journaux de tests (`results/tests/*.log`).
- `docs/` : documentation pédagogique complète et audit des livrables.
