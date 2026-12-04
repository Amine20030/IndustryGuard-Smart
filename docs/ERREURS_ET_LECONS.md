# Journal des Erreurs Rencontrées et Leçons Apprises (`ERREURS_ET_LECONS.md`)

Ce document rassemble les vrais bugs et obstacles rencontrés durant le projet, comment ils ont été diagnostiqués et ce qu'ils nous ont appris.

1. **Features `v1` trop grossières sur FordA (Round 1)**
   - *Symptôme :* `LogReg` à `0.689` et `RF` à `0.762` face au `TCN` (`0.936`), donnant l'illusion que le Deep Learning dominait largement.
   - *Cause :* 8 bandes FFT uniformes sur 250 bins écrasaient la zone discriminante (bins 1–64) dans 1 à 2 features.
   - *Leçon :* Toujours inspecter la distribution spectrale **sur le train** avant de conclure sur la faiblesse d'une baseline classique.

2. **Biais de sélection du descripteur `v2` (Round 2 → Round 4)**
   - *Symptôme :* `v2` (92 features) a été conçu après avoir vu les résultats test du Round 1.
   - *Correctif :* Divulgation explicite de la contamination de `v2` dans l'article et création de **`v3`** (100 % automatique, appris sur le train seul).

3. **Doublon caché dans CWRU (`98.mat` = `99.mat`)**
   - *Symptôme :* Risque de fuite silencieuse entre train et validation sur les roulements sains de CWRU.
   - *Cause :* Vérification SHA-256 des signaux bruts montrant que `98.mat` et `99.mat` contiennent exactement les mêmes données.
   - *Correctif :* Exclusion de `99.mat` et vérification systématique par hash.

4. **LSTM/GRU bloqués au hasard avec `lr = 1e-3`**
   - *Symptôme :* F1 bloqué à `~0.34` (prédiction constante d'une seule classe) sur FordA.
   - *Correctif :* Ajout de `lr = [1e-2, 3e-2]` dans la grille récurrente, permettant à `GRU` de monter jusqu'à `0.909` sur certains seeds.

5. **Artefact de latence Random Forest (`n_jobs = -1`)**
   - *Symptôme :* Latence unitaire RF mesurée à `64 ms` contre `0.13 ms` en batch.
   - *Cause :* Coût de démarrage du pool de threads `joblib` à chaque appel unitaire.
   - *Correctif :* Fixation de `n_jobs = 1` en inférence unitaire.

6. **Validation saturée sur CWRU (`1.000` pour tous les modèles)**
   - *Symptôme :* Impossible de départager les hyperparamètres sur la validation CWRU car elle partage les mêmes diamètres de défaut que le train.
   - *Leçon :* Documenter honnêtement cette limite plutôt que de prétendre que le tuning CWRU a été discriminant.



---

## Audit & Vérification critique (2026-12-04) — Erreurs détectées et corrigées

### Erreur 5 — Écarts de chiffres entre `outputs/*/round4/final_table.csv` et les tableaux rédigés manuellement
- **Symptôme :** Une version antérieure de `README.md` et `03_Realisation/rapport_etape1.md` rapportait des valeurs erronées/obsolètes (`TCN = 0.9227` au lieu de `0.9398`, `CNN1D = 0.9355` au lieu de `0.9366`, `LogReg[v1] = 0.7658` au lieu de `0.6939`, `GRU = 0.5798` au lieu de `0.8215`, et des scores Paderborn `0.65–0.72` non tracés alors que le vrai `outputs/Paderborn/round4/final_table.csv` est entre `0.055` et `0.215`).
- **Cause :** Recopie manuelle au lieu de lecture directe des fichiers CSV générés.
- **Correction :** Tous les documents ont été réalignés mot pour mot sur `outputs/{FordA,CWRU,Paderborn}/round4/final_table.csv` et tracés ligne par ligne dans `docs/TRACABILITE_RESULTATS.md`.

### Erreur 6 — Comparaison injuste de latences et affirmation « 100× moins de calcul » imprécise
- **Symptôme :** Comparaison d'une latence API complète (`LogReg[v3]` FastAPI) avec des latences modèle seul ; affirmation « 100× moins de calcul » sans préciser entraînement vs inférence.
- **Correction :** Benchmark unifié exécuté dans `ml/benchmark_audit.py` → `results/latency.csv` (même CPU, mêmes 50 fenêtres FordA, batch=1, `model_only` vs `end_to_end_preproc+model` vs `fastapi_in_process_full`). Résultat réel : `LogReg[v3]` est **6 765× plus rapide à entraîner que CNN1D** et **27 348× que TCN**, mais en inférence unitaire **CNN1D TorchScript (`0.64 ms` p50) est plus rapide que `LogReg[v3]` avec extraction `v3` (`1.29 ms` p50)** car `scipy.stats.skew`/`kurtosis` + FFT consomment ~1.0 ms.

### Erreur 7 — Effondrement de `LSTM` (`0.5775`) en Round-4 mal attribué à l'architecture
- **Symptôme :** `LSTM` obtenait `0.5775 ± 0.1200` et `GRU` `0.8215 ± 0.1410` sur FordA.
- **Cause diagnostiquée (`ml/benchmark_audit.py` → `results/gru_lstm_diagnostic.csv`) :** La décimation `×5` (aliasing haute fréquence), le pooling uniquement sur le dernier pas `h[:, -1]` et le `lr = 0.03` empêchaient la convergence.
- **Correction prouvée :** Avec `BiGRU + mean-pooling + décimation ×2 + lr=3e-3 + grad_clip=1.0`, le Macro-F1 test monte à **`0.9333`** (`AUC = 0.9790`) ; avec `ConvStem (stride=4) + BiLSTM + mean-pooling`, `LSTM` passe de `0.5775` à **`0.8548`** (`+27.7` pts).

### Erreur 8 — Erreur de compilation dans `SensorServiceTest.java` (détectée par `mvn test`)
- **Symptôme :** `mvn clean test` a échoué avec 6 erreurs de compilation sur `SensorServiceTest.java` (constructeur `CreateMachineRequest` à 4 arguments au lieu de 3, `String` au lieu de `Long machineId`).
- **Correction :** `SensorServiceTest.java` réécrit pour correspondre aux DTO réels (`SensorDtos.java`) et vérifié par `mvn clean test` + `mvn package`.

### Erreur 9 — Mots de passe de démonstration par défaut dans `application.yml` et `docker-compose.yml`
- **Symptôme :** Le scan de secrets (`results/tests/secret_scan.log`) a relevé des valeurs par défaut (`industryguard2026`, `ig_pass_dev`, `change_me_to_a_long...`).
- **Correction :** Suppression de toutes les valeurs par défaut en dur, ajout de la validation stricte `JWT_SECRET >= 32 octets`, hachage **BCrypt** dans `AuthController`, et contrôle **RBAC (`OPERATOR` / `ADMIN`, `403 Forbidden`)** dans `JwtAuthFilter`.
