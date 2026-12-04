# Glossaire Technique — IndustryGuard Smart (SAI-5)

Ce glossaire explique simplement tous les termes de Machine Learning et d'Architecture Microservices utilisés dans le projet.

## Machine Learning & Séries Temporelles
- **Série temporelle (*Time Series*) :** Suite de mesures numériques prises à intervalles réguliers (ex. : 500 échantillons de bruit moteur sur FordA, 1 024 échantillons de vibration à 12 kHz sur CWRU).
- **Fenêtrage glissant (*Sliding Window*) :** Découpage d'un long signal continu en segments de taille fixe $L$ (ex. 1 024 points) pour alimenter un classifieur. Doit toujours être fait **après** le split train/test.
- **Fuite de données (*Data Leakage*) :** Situation où de l'information du jeu de test contamine l'entraînement ou le réglage (ex. : normaliser avant le split, ou mettre des fenêtres voisines d'un même enregistrement à la fois dans train et test).
- **FFT (Transformée de Fourier Rapide) :** Opération mathématique qui transforme un signal temporel (amplitude en fonction du temps) en spectre fréquentiel (énergie en fonction de la fréquence).
- **CNN 1D (Réseau de Neurones Convolutif 1D) :** Réseau qui fait glisser des filtres locaux (noyaux de taille $k$) le long du temps pour détecter des motifs locaux (chocs, oscillations).
- **TCN (*Temporal Convolutional Network*) :** Architecture convolutive avancée utilisant des **convolutions causales** (la sortie à l'instant $t$ ne dépend que du passé $\le t$) et **dilatées** (les filtres sautent des pas de temps $d = 2^\ell$ pour voir très loin dans le passé sans exploser le nombre de paramètres).
- **Champ récepteur (*Receptive Field*, $R$) :** Nombre total d'échantillons passés qu'un neurone de sortie peut « voir ». Pour notre TCN à 2 convolutions par bloc : $R = 1 + 2(k-1)(2^n - 1)$.
- **Macro-F1 :** Moyenne arithmétique du score F1 calculé séparément pour chaque classe. Contrairement à l'Accuracy, elle donne le même poids aux classes minoritaires (crucial pour les défauts industriels rares).
- **ROC-AUC :** Aire sous la courbe ROC (mesure la capacité du modèle à classer les positifs au-dessus des négatifs quel que soit le seuil, entre 0,5 = hasard et 1,0 = parfait).
- **Calibration (ECE — *Expected Calibration Error*) :** Mesure si la probabilité annoncée par le modèle correspond à sa vraie fréquence de réussite (ex. : quand il prédit 90 % de confiance, a-t-il raison 90 % du temps ?). Le *Temperature Scaling* ajuste cette confiance sur la validation sans changer les prédictions.
- **Test TOST (*Two One-Sided Tests*) :** Test statistique d'équivalence qui vérifie si l'écart de performance entre deux modèles reste contenu dans une petite marge pré-définie $[-\delta, +\delta]$ (ex. $\delta = 0{,}01$ ou $0{,}02$).
- **TorchScript :** Format d'export PyTorch permettant de sérialiser un réseau entraîné (graphe + poids) pour une inférence rapide et indépendante du code d'entraînement.

## Architecture Microservices & Production
- **Microservice :** Application autonome responsable d'un seul domaine métier (*Single Responsibility*), déployable indépendamment et possédant sa propre base de données.
- **API Gateway (Spring Cloud Gateway) :** Point d'entrée unique pour les clients (frontend, Postman). Elle gère le routage vers les bons services et la sécurité transversale (vérification des jetons JWT).
- **JWT (*JSON Web Token*) :** Jeton cryptographique signé (HS256) envoyé dans l'en-tête HTTP `Authorization: Bearer <token>` pour authentifier chaque requête sans stocker de session serveur (*stateless*).
- **Circuit Breaker (Resilience4j) :** Mécanisme de protection qui « ouvre le circuit » lorsqu'un service distant (ex. `ai-inference-service`) tombe en panne, évitant de bloquer tous les threads et renvoyant immédiatement une réponse de secours (*fallback*).
- **Timeout & Retry (Resilience4j) :** Un *timeout* limite le temps maximal d'attente d'un appel réseau (ex. 2 s) ; un *retry* relance automatiquement un appel en cas d'erreur transitoire (ex. 2 essais avant d'activer le *fallback*).
- **Spring Boot Actuator :** Module d'observabilité exposant les endpoints `/actuator/health` (santé) et `/actuator/metrics` (métriques JVM/HTTP/Resilience4j).
- **DTO (*Data Transfer Object*) :** Objet Java dédié au transport des données dans les requêtes/réponses REST, évitant d'exposer directement les entités JPA de la base de données.

