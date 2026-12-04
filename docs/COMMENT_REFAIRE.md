# Comment tout refaire depuis un ordinateur vierge (`COMMENT_REFAIRE.md`)

Ce guide permet à n'importe quel membre de l'équipe de réinstaller, tester et démontrer le projet **IndustryGuard Smart (SAI-5)** en quelques minutes.

## 1. Prérequis à installer
- **Python 3.11** (avec `pip`)
- **Java 21+** (vérifié avec Oracle JDK 25) et **Apache Maven 3.9+**
- **Docker Desktop** (avec Docker Compose v2)
- **Git**

## 2. Préparer les variables d'environnement
Depuis `D:\PROJET DL\microservices\` :
```powershell
Copy-Item .env.example .env
```

## 3. Exporter les modèles ML et lancer les tests ML (Partie A)
```powershell
# Exporter LogReg[v3] (.joblib) + CNN1D (TorchScript .pt) avec vérification de parité
python ml/export_model.py

# Lancer les tests unitaires ML (anti-fuite, reproductibilité, parité)
python -m unittest discover -s ml/tests -v
```

## 4. Tester le microservice IA FastAPI en local
```powershell
# Lancer les tests API (schémas, validation 422, prédiction réelle, latence)
python -m unittest discover -s services/ai-inference-service/tests -v

# Démarrer le serveur FastAPI en local (port 8000)
cd services/ai-inference-service
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
# Documentation Swagger disponible sur : http://localhost:8000/docs
```

## 5. Compiler et tester les microservices Spring Boot
```powershell
# Compiler sensor-service, monitoring-service et api-gateway
mvn -f services/sensor-service/pom.xml test
mvn -f services/monitoring-service/pom.xml test
mvn -f services/api-gateway/pom.xml test
```

## 6. Démarrer toute la plateforme avec Docker Compose
```powershell
docker compose up --build -d
docker compose ps
```
Accès aux interfaces :
- **Frontend Dashboard :** `http://localhost:3000`
- **API Gateway :** `http://localhost:8080`
- **Swagger FastAPI (IA) :** `http://localhost:8000/docs`
- **Actuator Health :** `http://localhost:8081/actuator/health`, `http://localhost:8082/actuator/health`

## 7. Démontrer le scénario de panne (Circuit Breaker)
```powershell
# 1. Arrêter volontairement le service IA
docker compose stop ai-inference-service

# 2. Envoyer une fenêtre capteur via la Gateway (avec jeton JWT)
# -> monitoring-service déclenche Resilience4j (Retry + CircuitBreaker) et retourne status = DEGRADED_AI_UNAVAILABLE au lieu d'une erreur 500.

# 3. Redémarrer le service IA
docker compose start ai-inference-service
```

