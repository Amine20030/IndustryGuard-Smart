# Traçabilité complète des résultats ML (Règle R2)

Ce document recense l'origine exacte de **chaque chiffre** présenté dans `README.md`, `03_Realisation/rapport_etape1.md` et `01_Article/IndustryGuard_Article.pdf`.

---

## 1. Résultats principaux — Dataset officiel de l'énoncé : **FordA** (UCR, 3 601 train / 1 320 test)

| Source / Statut | Détail |
|---|---|
| **Script d'origine** | `ig4/runner.py --dataset FordA --stage all` (Round 4, 5 seeds `42..46`), agrégé par `ig4/analyze.py FordA` et `rebuild_finals.py FordA`. |
| **Fichiers bruts tracés** | Sorties brutes Round-4 (`outputs/FordA/round4/*`, **non versionnées sur GitHub car volumineuses** ; régénérables via `ig4/runner.py`), avec **copies légères versionnées** dans `results/tableau_comparatif.csv`, `results/cv5_forda.csv`, `results/robustness_forda.csv`, `results/ablations_cnn_tcn.csv`, `results/robustness_forda_extended.csv`, `results/latency.csv`, `results/stats_audit.json`, `results/error_analysis_forda.json`. |
| **Exécuté dans cette session ?** | Les 90 runs complets Round-4 (18 modèles × 5 seeds) ont été exécutés antérieurement dans `D:\PROJET DL\` et **copiés sans modification** dans `results/`. Dans cette session, nous avons : (1) re-exporté et vérifié `LogReg[v3]` et `CNN1D` via `ml/export_model.py`, (2) remesuré toutes les latences via `ml/benchmark_audit.py` → `results/latency.csv`, (3) diagnostiqué GRU/LSTM via `ml/benchmark_audit.py` → `results/gru_lstm_diagnostic.csv`, (4) exécuté un notebook autonome complet `ml/notebooks/01_comparaison.ipynb` sur les mêmes partitions FordA. |

### Lignes exactes (FordA, `results/tableau_comparatif.csv`)

| Modèle | Macro-F1 (mean ± sd, n=5) | ROC-AUC | Temps train moyen (s) | Fichier brut |
|---|---:|---:|---:|---|
| Inception1D | 0.9518 ± 0.0025 | 0.9904 | 479.04 | `outputs/FordA/round4/final_table.csv` |
| MiniRocket | 0.9484 ± 0.0027 | 0.9482 | — (bridge `.venv312`) | `outputs/FordA/round4/final_table.csv` |
| **LogReg[v3]** | **0.9401 ± 0.0000** | **0.9829** | **0.018** | `outputs/FordA/round4/final_table.csv` |
| **TCN** | **0.9398 ± 0.0021** | **0.9851** | **482.81** | `outputs/FordA/round4/final_table.csv` |
| SVM[v3] | 0.9394 ± 0.0000 | 0.9848 | 0.42 | `outputs/FordA/round4/final_table.csv` |
| XGBoost[v3] | 0.9394 ± 0.0000 | 0.9822 | 0.36 | `outputs/FordA/round4/final_table.csv` |
| RF[v3] | 0.9380 ± 0.0015 | 0.9787 | 1.57 | `outputs/FordA/round4/final_table.csv` |
| ROCKET | 0.9379 ± 0.0044 | 0.9378 | — (bridge `.venv312`) | `outputs/FordA/round4/final_table.csv` |
| MLP[v3] | 0.9378 ± 0.0022 | 0.9814 | 0.26 | `outputs/FordA/round4/final_table.csv` |
| **CNN1D** | **0.9366 ± 0.0019** | **0.9829** | **119.42** | `outputs/FordA/round4/final_table.csv` |
| ResNet1D | 0.9196 ± 0.0042 | 0.9779 | 492.10 | `outputs/FordA/round4/final_table.csv` |
| GRU (bonus, décimé ×5) | 0.8215 ± 0.1410 | 0.8892 | 55.03 | `outputs/FordA/round4/final_table.csv` |
| XGBoost[v1] | 0.7659 ± 0.0000 | 0.8614 | 1.01 | `outputs/FordA/round4/final_table.csv` |
| RF[v1] | 0.7607 ± 0.0041 | 0.8601 | 1.10 | `outputs/FordA/round4/final_table.csv` |
| SVM[v1] | 0.7454 ± 0.0004 | 0.8342 | 1.19 | `outputs/FordA/round4/final_table.csv` |
| MLP[v1] | 0.7269 ± 0.0171 | 0.8144 | 0.26 | `outputs/FordA/round4/final_table.csv` |
| LogReg[v1] | 0.6939 ± 0.0000 | 0.7815 | 0.040 | `outputs/FordA/round4/final_table.csv` |
| LSTM (bonus, décimé ×5) | 0.5775 ± 0.1200 | 0.6319 | 23.68 | `outputs/FordA/round4/final_table.csv` |

---

## 2. Expériences complémentaires (hors énoncé officiel SAI-5)

> Conformément à l'énoncé SAI-5 (`AGENT_SPEC.md` §1.2 : seul **FordA** est le dataset officiel du sujet ; CWRU est marqué *« à vérifier — ne pas utiliser »*), **CWRU** et **Paderborn** sont classés **hors résultats principaux**, uniquement comme expériences de généralisation dans l'article scientifique.

- **CWRU (0.007", 4 classes)** : `D:\PROJET DL\outputs\CWRU\round4\final_table.csv` (copié antérieurement, non rejoué dans cette session) :
  - `LogReg[v3]` : `0.9974 ± 0.0000`, `CNN1D` : `0.9964 ± 0.0059`, `XGBoost[v3]` : `0.9958 ± 0.0000`, `MiniRocket` : `0.9863 ± 0.0130`, `RF[v3]` : `0.9795 ± 0.0123`, `ROCKET` : `0.8321 ± 0.1564`, `TCN` : `0.8025 ± 0.1183`.
- **Paderborn (split par roulement, 3 classes, régime hors-distribution sévère)** : `D:\PROJET DL\outputs\Paderborn\round4\final_table.csv` (copié antérieurement, non rejoué dans cette session) :
  - `ROCKET` : `0.2146 ± 0.0129`, `MiniRocket` : `0.1674 ± 0.0083`, `TCN` : `0.1145 ± 0.0039`, `CNN1D` : `0.0891 ± 0.0961`, `RF[v3]` : `0.0581 ± 0.0018`, `LogReg[v3]` : `0.0567 ± 0.0000`, `XGBoost[v3]` : `0.0547 ± 0.0000`.
  - *Note critique d'audit* : une version antérieure de `README.md` et `rapport_etape1.md` avait rapporté par erreur des chiffres Paderborn autour de `0.65–0.72` non tracés ; ils ont été corrigés et documentés dans `docs/ERREURS_ET_LECONS.md`.

---

## 3. Tests statistiques, latences et diagnostics (rejoués dans cette session)

| Artefact | Script exécuté dans cette session | Journal complet |
|---|---|---|
| `results/latency.csv` | `ml/benchmark_audit.py` (CPU, 50 fenêtres FordA, batch=1, warm-up 10) | `results/tests/benchmark_audit.log` |
| `results/gru_lstm_diagnostic.csv` | `ml/benchmark_audit.py` (2 corrections GRU/LSTM sur FordA) | `results/tests/benchmark_audit.log` |
| `results/stats_audit.json` | `ml/benchmark_audit.py` (TOST, gain v1→v3, ratios calcul, RF/params CNN1D vs TCN) | `results/tests/benchmark_audit.log` |
| `ml/notebooks/01_comparaison_executed.ipynb` | `jupyter nbconvert --to notebook --execute ml/notebooks/01_comparaison.ipynb` | `results/tests/notebook_exec.log` |

