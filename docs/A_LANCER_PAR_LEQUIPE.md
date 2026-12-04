# Commandes à exécuter par l'équipe (Vérifications dépendant du démon Docker)

Ce document recense **exclusivement** ce qui n'a pas pu être exécuté dans cette session (démon Docker Desktop arrêté : `failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine`), avec les commandes exactes à lancer sur le poste de l'équipe et les sorties attendues.

---

## 1. Préparation de `.env` (Tâche 2 — obligatoire, ne jamais commiter `.env`)

```powershell
cd "D:\PROJET DL\microservices"
Copy-Item .env.example .env
# Ouvrir .env et remplacer les valeurs CHANGE_ME_* par des secrets locaux :
#   JWT_SECRET (minimum 32 caractères aléatoires)
#   DEMO_PASSWORD (mot de passe opérateur)
#   ADMIN_PASSWORD (mot de passe administrateur)
#   POSTGRES_PASSWORD (mot de passe PostgreSQL)
```

---

## 2. Démarrage de la stack Docker complète (Tâche 2)

1. Démarrer **Docker Desktop** et attendre l'état *Engine running*.
2. Lancer la stack complète :
```powershell
docker compose up --build -d
docker compose ps | Tee-Object -FilePath "results/tests/docker_ps.log"
```
**Résultat attendu :** 6 conteneurs `Up (healthy)` (`ig-postgres`, `ig-ai-inference`, `ig-sensor-service`, `ig-monitoring-service`, `ig-api-gateway`, `ig-frontend`).

3. Contrôles de santé et sécurité (401 sans jeton, 200 avec jeton, 403 si `OPERATOR` sur `DELETE`) :
```powershell
# Santé publique
curl.exe -s http://localhost:8000/health
curl.exe -s http://localhost:8000/model-info
curl.exe -s http://localhost:8080/actuator/health
curl.exe -s http://localhost:8081/actuator/health
curl.exe -s http://localhost:8082/actuator/health

# Refus 401 sans jeton
curl.exe -i http://localhost:8080/api/monitoring/alerts

# Authentification JWT (remplacer par votre DEMO_PASSWORD de .env)
$tok = (curl.exe -s -X POST http://localhost:8080/auth/token -H "Content-Type: application/json" -d '{"username":"operator","password":"<DEMO_PASSWORD>"}' | ConvertFrom-Json).access_token

# Appel autorisé (200)
curl.exe -i -H "Authorization: Bearer $tok" http://localhost:8080/api/monitoring/alerts

# Refus 401 jeton falsifié
curl.exe -i -H "Authorization: Bearer invalid.jwt.token" http://localhost:8080/api/monitoring/alerts

# Refus 403 rôle insuffisant (OPERATOR sur DELETE)
curl.exe -i -X DELETE -H "Authorization: Bearer $tok" http://localhost:8080/api/sensors/machines/1
```

---

## 3. Preuve réelle de résilience Resilience4j sur `monitoring-service` Java (Tâche 3)

> **Important (Règle R1) :** le test Python `tests/test_e2e_and_resilience.py` simule uniquement la machine à états du Circuit Breaker. Pour prouver Resilience4j sur le **vrai service Java**, exécutez ce scénario et sauvegardez la sortie dans `results/tests/resilience_real.log` + captures dans `03_Realisation/captures/` :

```powershell
# 1. Appel nominal (status OK) — utiliser une fenêtre réelle de ml/models/sample_windows.json
#    ou importer tests/postman_collection.json dans Postman.

# 2. Couper le service IA
docker compose stop ai-inference-service

# 3. Envoyer 6 appels rapprochés à POST http://localhost:8080/api/monitoring/analyze
#    Observer : label = "DEGRADED_AI_UNAVAILABLE", alerte WARNING créée, timeout <= 2s

# 4. Vérifier l'état du Circuit Breaker Resilience4j (CLOSED -> OPEN)
curl.exe -s http://localhost:8082/actuator/circuitbreakers | Tee-Object -FilePath "results/tests/resilience_real.log"
docker compose logs --tail=60 monitoring-service | Tee-Object -Append -FilePath "results/tests/resilience_real.log"

# 5. Redémarrer le service IA, attendre 15 s (waitDurationInOpenState) et refaire un appel
docker compose start ai-inference-service
Start-Sleep -Seconds 16
curl.exe -s http://localhost:8082/actuator/circuitbreakers | Tee-Object -Append -FilePath "results/tests/resilience_real.log"
```

---

## 4. Exécution complète du notebook (version complète 5 seeds / 25 époques)

Le notebook `ml/notebooks/01_comparaison.ipynb` a été exécuté et sauvegardé en mode rapide (`FAST_MODE=1`, 1 seed, 6 époques) dans `ml/notebooks/01_comparaison_executed.ipynb`. Pour lancer la version longue :

```powershell
$env:FAST_MODE="0"
jupyter nbconvert --to notebook --execute ml/notebooks/01_comparaison.ipynb --output 01_comparaison_full_executed.ipynb --ExecutePreprocessor.timeout=3600
```
Ou pour rejouer le benchmark Round-4 complet (18 modèles × 5 seeds, ~2–3 h sur CPU) :
```powershell
cd "D:\PROJET DL"
python -m ig4.runner --dataset FordA --stage all
```

