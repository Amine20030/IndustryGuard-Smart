# Registre des Décisions d'Architecture et de ML (`DECISIONS.md`)

Chaque décision importante du projet **IndustryGuard Smart (SAI-5)** est consignée ici au format ADR (*Architecture Decision Record*).

---

### ADR-01 — Choix des datasets et contrôle de fuite de données
- **Décision :** Utiliser **FordA** (dataset officiel de l'énoncé SAI-5, split officiel 3 601 train / 1 320 test) comme benchmark principal, complété par **CWRU** (split par enregistrement avant fenêtrage, diamètre `0.007 in` en test) et **Paderborn** (split strict par code de roulement physique).
- **Alternatives écartées :** Split aléatoire par fenêtre sur CWRU/Paderborn (introduit une fuite de données massive entre fenêtres voisines issues du même enregistrement, gonflant artificiellement la précision à ~99,9 %).
- **Conséquence :** Résultats 100 % honnêtes ; Paderborn révèle une limite méthodologique importante (confusion entre identité du roulement et classe de défaut quand on n'a que 4 roulements par classe).

### ADR-02 — Représentation spectrale automatique `v3` (*train-only*) vs `v2`
- **Décision :** Remplacer le descripteur manuel `v2` (92 features, conçu après lecture des résultats Round 1) par un algorithme automatique **`v3`** (28 features) qui calcule le rapport de corrélation $\eta^2$ par bin FFT uniquement sur le jeu d'entraînement et crée 16 bandes d'égale masse d'effet.
- **Justification :** Élimine tout biais de sélection sur le jeu de test de FordA.

### ADR-03 — Modèle retenu pour le déploiement (`LogReg[v3]` principal + `1D CNN` secondaire)
- **Décision :** Retenir **`LogReg[v3]`** comme modèle par défaut dans `ai-inference-service` (Macro-F1 FordA `0.9401`, CWRU `0.9974`, entraînement `0.02 s`, latence `1.34 ms` FFT comprise, calibration native ECE `0.011`) tout en conservant le **`1D CNN`** (`0.9366` FordA, `0.9964` CWRU, `0.63 ms` in-process, `0.87 ms` FastAPI) commutable via variable d'environnement `AI_MODEL_NAME`.
- **Justification :** Les tests d'équivalence TOST montrent que `LogReg[v3]`, `1D CNN` et `TCN` sont équivalents dans une marge $\delta = 0.02$ sur FordA, tandis que `InceptionTime` (`0.9518`) et `TCN` (`0.9398`) coûtent ~480 s d'entraînement par seed. Le choix à deux modes permet de répondre aux deux cas industriels (vitesse/interprétabilité vs signal brut).

### ADR-04 — Découpage en 3 services Spring Boot + 1 service FastAPI
- **Décision :** `api-gateway` (port 8080), `sensor-service` (port 8081), `monitoring-service` (port 8082), `ai-inference-service` (port 8000).
- **Alternative écartée :** Ajouter un `auth-service`, un `notification-service` et un `report-service` dédiés.
- **Justification :** Principe du cours (Pr. Lachgar) : *« Ne pas ajouter de complexité sans justification »*. Pour une équipe de 3 étudiants, 2 services métier + 1 gateway + 1 service IA respectent parfaitement la séparation des responsabilités (*un service = un rôle*) tout en restant maintenables et testables.

### ADR-05 — Base de données par service (Isolation logique PostgreSQL)
- **Décision :** Une instance PostgreSQL dans Docker Compose hébergeant deux bases/schémas strictement séparés : `sensor_db` (accessible uniquement par `sensor-service`) et `monitoring_db` (accessible uniquement par `monitoring-service`).
- **Justification :** Respecte la règle *Database per Service* (aucune jointure SQL inter-services, aucun accès direct aux tables d'un autre service) sans multiplier inutilement la RAM consommée par 2 conteneurs Postgres sur un PC portable.

### ADR-06 — Communication REST synchrone (Absence volontaire de Kafka / RabbitMQ)
- **Décision :** Communication 100 % **HTTP/REST synchrone** entre Gateway, `sensor-service`, `monitoring-service` et `ai-inference-service`.
- **Alternative écartée :** Broker de messages (Kafka / RabbitMQ).
- **Justification :** Le débit mesuré de notre service FastAPI est inférieur à **1 ms (p50)** par fenêtre (soit > 1 000 requêtes/seconde sur un seul cœur CPU) et l'opérateur attend une réponse immédiate (statut machine + alerte éventuelle) lors de l'analyse d'une fenêtre capteur. Un broker ajouterait une complexité opérationnelle (Zookeeper/KRaft, gestion des offsets, cohérence éventuelle) non justifiée à cette échelle. En cas de passage à des milliers de capteurs temps réel, un topic Kafka `sensor.windows.raw` pourrait être introduit devant `monitoring-service` (tracé en pointillés comme extension future).

### ADR-07 — Absence volontaire d'Eureka et de Spring Cloud Config Server
- **Décision :** Utiliser la résolution DNS native de **Docker Compose** (`http://sensor-service:8081`, `http://ai-inference-service:8000`) et des variables d'environnement (`.env`).
- **Justification :** Avec 4 services fixes sur une seule machine/cluster Docker, Eureka et Config Server ajoutent ~800 Mo de RAM et un délai de démarrage sans bénéfice concret par rapport au DNS interne Docker. La résilience est assurée directement par **Resilience4j** (Circuit Breaker, Retry, Timeout) dans `monitoring-service`.



---

### ADR-08 — Conformité stricte à l'énoncé SAI-5 : FordA principal, CWRU/Paderborn hors énoncé
- **Contexte :** L'énoncé officiel SAI-5 (`AGENT_SPEC.md` §1.2) impose **FordA** comme unique dataset officiel et marque CWRU comme *« à vérifier — ne pas utiliser »*.
- **Décision :** Tous les tableaux principaux (README, `rapport_etape1.md`, `ml/notebooks/01_comparaison.ipynb`) portent exclusivement sur **FordA** avec une section centrale dédiée **CNN 1D vs TCN**. Les résultats CWRU et Paderborn (tracés dans `outputs/*/round4/final_table.csv`) sont explicitement relégués en section *« Expériences complémentaires hors énoncé »*.

### ADR-09 — Durcissement sécurité de `api-gateway` (BCrypt + RBAC 401/403 + secret >= 32 octets)
- **Contexte :** L'audit a relevé des mots de passe par défaut en dur et l'absence de contrôle de rôle (`403`).
- **Décision :** Suppression de tout secret par défaut dans `application.yml` et `docker-compose.yml`, vérification obligatoire `JWT_SECRET >= 32 octets` au démarrage (`JwtUtil`), hachage **BCrypt** (`spring-security-crypto`) pour `OPERATOR` et `ADMIN`, et filtre RBAC (`401` si jeton absent/invalide/expiré, `403` si `OPERATOR` tente `DELETE` ou `/api/admin/**`). Mode clairement étiqueté « démonstration académique ».
