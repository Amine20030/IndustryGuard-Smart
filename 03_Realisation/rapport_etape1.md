# Rapport Étape 1 — Comparaison d'algorithmes (SAI-5 IndustryGuard Smart)

**Équipe :** SmartAI — EMSI Marrakech (Génie Logiciel)  
**Dataset officiel de l'énoncé :** **FordA** (UCR/UEA, 3 601 train / 1 320 test, 500 points, classification binaire — *ne prédit jamais un temps avant panne / RUL*)  
**Protocole :** 5 seeds (`42–46`), split officiel FordA respecté, validation stratifiée 20 % sur le train, normalisation et bandes spectrales `v3` apprises sur `train` uniquement, test évalué **une seule fois**.  
**Traçabilité complète :** voir `docs/TRACABILITE_RESULTATS.md`.

---

## 1. Conformité à l'énoncé et protocole anti-fuite

L'énoncé SAI-5 (`AGENT_SPEC.md` §1.2) impose :
- **Dataset officiel unique : FordA** (les autres jeux de données comme CWRU et Paderborn sont hors énoncé et déplacés en Section 6 à titre d'expériences complémentaires).
- **Comparaison centrale imposée : CNN 1D (référence) vs TCN (architecture avancée)**, accompagnés d'une baseline simple (`LogReg`) et d'un modèle classique fort (`RandomForest`), tous évalués sur les **mêmes partitions**.
- **Anti-fuite vérifié par tests unitaires (`ml/tests/test_ml_pipeline.py`, 7/7 PASS)** : zéro chevauchement de fenêtres entre train, val et test ; `StandardScaler` et 16 bandes FFT `v3` appris strictement sur le train.

---

## 2. Comparaison centrale de l'énoncé : **CNN 1D vs TCN** (FordA)

| Métrique / Propriété | **CNN 1D** (référence) | **TCN** (imposé) | Source tracée |
|---|---:|---:|---|
| **Test Macro-F1 (mean ± sd, n=5)** | `0.9366 ± 0.0019` | **`0.9398 ± 0.0021`** | `outputs/FordA/round4/final_table.csv` |
| **Test ROC-AUC (mean, n=5)** | `0.9829` | **`0.9851`** | `outputs/FordA/round4/final_table.csv` |
| **Test d'équivalence TOST** | — | Δ=`-0.0053`, IC 90 % `[-0.0145, +0.0038]`, `p=0.3576` : **non concluant à ±0.01**, **équivalent à ±0.02** | `outputs/FordA/round4/tost.csv` |
| **Meilleurs hyperparamètres (val)** | `n_filters=64, n_blocks=3, k=11, dropout=0.3, lr=1e-3` | `n_channels=16, n_levels=8, k=7, dropout=0.3, pooling=last` | `outputs/FordA/round4/best_configs.json` |
| **Nombre de paramètres** | `91 457` | **`27 553`** | `results/stats_audit.json` |
| **Champ réceptif analytique (RF)** | `1 + 3×(11-1) = 31` pts | `1 + 2×(7-1)×(2^8 - 1) = 3 061` pts | `results/stats_audit.json` |
| **Temps d'entraînement (CPU, 1 seed)** | **`119.4 s`** | `482.8 s` (`4.0×` plus lent) | `outputs/FordA/round4/final_table.csv` |
| **Latence CPU p50 / p95 (end-to-end, batch=1)** | **`0.64 / 0.82 ms`** (TorchScript : `0.55 / 0.63 ms`) | `2.64 / 3.85 ms` (`4.1×` plus lent) | `results/latency.csv` |

**Analyse CNN 1D vs TCN (ablations & robustesse ajoutées en Phase 3) :**
1. **Qualité prédictive :** Sur FordA (Round-4, 5 seeds), **TCN (`0.9398`) surpasse légèrement CNN 1D (`0.9366`)** (équivalents à `±0.02` au TOST, `p=0.3576`). Avec pooling moyen (`mean` au lieu de `last`), l'ablation TCN (`results/ablations_cnn_tcn.csv`, 3 seeds) atteint **`0.9502 ± 0.0076`**.
2. **Ablations (`results/ablations_cnn_tcn.csv`) :** supprimer la dilatation du TCN (`d=1`) fait chuter le Macro-F1 de `0.9502` à `0.9327` (`-1.75` pts) ; supprimer les connexions résiduelles le baisse à `0.9451 ± 0.0111`. Pour CNN 1D, réduire le noyau de `k=11` (`0.9055`) à `k=5` (`0.8871`) dégrade nettement la capture des motifs vibratoires.
3. **Robustesse & efficacité en données (`results/robustness_forda_extended.csv`, 5 seeds) :** sous **bruit gaussien** (`σ=0.1` : `TCN 0.9235`, `CNN1D 0.9024` vs `LogReg[v3] 0.4354`) et **masquage de 10–25 % du signal** (`CNN1D 0.9308/0.9137`, `TCN 0.9420/0.8988` vs `LogReg[v3] 0.3262`), les réseaux convolutifs écrasent les descripteurs spectraux `v3`. À l'inverse, avec **10 % des données d'entraînement** (288 séries), `LogReg[v3]` (`0.9011`) surclasse `CNN 1D` (`0.5224 ± 0.2166`).
4. **Analyse d'erreurs (`results/error_analysis_forda.json`, `fig_error_saliency_forda.png`) :** sur 1 320 fenêtres test, `TCN` commet 65 erreurs (`33 FP, 32 FN`), `LogReg[v3]` 79 (`42 FP, 37 FN`) et `CNN 1D` 85 (`48 FP, 37 FN`). Les 5 descripteurs les plus importants de `LogReg[v3]` sont tous des bandes spectrales FFT (`band_5, band_14, band_12, band_6, band_11`). En maintenance industrielle, un faux négatif (panne manquée) coûte bien plus cher qu'un faux positif (inspection préventive), d'où la possibilité d'abaisser `ALERT_THRESHOLD` sous `0.50` dans `.env`.

---

## 3. Tableau comparatif complet sur **FordA** (`results/tableau_comparatif.csv`, 5 seeds)

| Modèle | Famille | Macro-F1 (mean ± sd) | ROC-AUC | Train CPU (s) | Latence CPU p50 / p95 (`results/latency.csv`) |
|---|---|---:|---:|---:|---:|
| Inception1D | Deep multi-échelle | **0.9518 ± 0.0025** | **0.9904** | 479.04 | — (non déployé) |
| MiniRocket | Noyaux aléatoires | 0.9484 ± 0.0027 | 0.9482 | — (`.venv312`) | — |
| **LogReg[v3]** | Linéaire + 28 features `v3` | **0.9401 ± 0.0000** | **0.9829** | **0.018** | `1.24 / 1.33 ms` (modèle seul : `0.23 / 0.24 ms`) |
| **TCN** | Deep (conv. dilatées) | **0.9398 ± 0.0021** | **0.9851** | 482.81 | `2.64 / 3.85 ms` (`model_only` : `2.60 / 3.95 ms`) |
| SVM[v3] / XGBoost[v3] | Classique sur `v3` | 0.9394 / 0.9394 | 0.9848 / 0.9822 | 0.42 / 0.36 | — |
| RF[v3] | Forêt aléatoire sur `v3` | 0.9380 ± 0.0015 | 0.9787 | 1.57 | `16.07 / 17.98 ms` |
| ROCKET / MLP[v3] | Noyaux / Dense `v3` | 0.9379 / 0.9378 | 0.9378 / 0.9814 | — / 0.26 | — |
| **CNN 1D** | Deep (référence énoncé) | **0.9366 ± 0.0019** | **0.9829** | 119.42 | **`0.64 / 0.82 ms`** (TorchScript API : `0.64 / 0.75 ms`) |
| ResNet1D | Deep résiduel | 0.9196 ± 0.0042 | 0.9779 | 492.10 | — |
| GRU *(bonus, décimé ×5)* | Récurrent (Round-4) | 0.8215 ± 0.1410 | 0.8892 | 55.03 | `2.55 / 4.49 ms` (`model_only`) |
| LogReg[v1] | Baseline temps (10 feat.) | 0.6939 ± 0.0000 | 0.7815 | 0.040 | `1.09 / 1.17 ms` |
| LSTM *(bonus, décimé ×5)* | Récurrent (Round-4) | 0.5775 ± 0.1200 | 0.6319 | 23.68 | `0.31 / 0.40 ms` (`model_only`) |

---

## 4. Diagnostic d'erreurs : pourquoi `LSTM` (`0.5775`) a échoué en Round-4 *(bonus)*

Un diagnostic contrôlé (`ml/benchmark_audit.py` → `results/gru_lstm_diagnostic.csv`, même partition FordA, `seed=42`, 12 époques) prouve que l'effondrement de `LSTM` en Round-4 venait du protocole (`décimation ×5` détruisant les hautes fréquences + pooling `h[:, -1]` uniquement + `lr=0.03`) et non d'une incapacité intrinsèque :
- **Fix 1 (`BiGRU` + mean-pooling + décimation `×2` + `lr=3e-3` + `grad_clip=1.0`) :** Macro-F1 test = **`0.9333`** (`AUC = 0.9790`).
- **Fix 2 (`ConvStem stride=4 + BiLSTM` + mean-pooling + `lr=1e-3` + `grad_clip=1.0`) :** Macro-F1 test = **`0.8548`** (`AUC = 0.9279`, soit **`+27.7` points** vs Round-4 `0.5775`).

---

## 5. Choix argumenté pour la production (`ai-inference-service`)

- **Effet de la représentation spectrale (`v1 → v3`) :** passer de 10 descripteurs temporels (`LogReg[v1] = 0.6939`) à 28 descripteurs temps+spectre adaptatif (`LogReg[v3] = 0.9401`) apporte **`+24.62` points de Macro-F1** (`results/stats_audit.json`).
- **Décision retenue :** **`LogReg[v3]`** est déployé par défaut (`0.9401` Macro-F1, équivalent à `CNN 1D` au TOST `±0.02`, **`6 765×` plus rapide à entraîner que `CNN 1D`** et **`27 348×` plus rapide que `TCN`**, `29` paramètres, zéro dépendance GPU, latence FastAPI `p95 = 1.41 ms`).
- **Nuance honnête sur la latence d'inférence :** le benchmark unifié (`results/latency.csv`) montre qu'à l'inférence unitaire (`batch=1`), **`CNN 1D` TorchScript (`p50 = 0.64 ms`) est en réalité `2×` plus rapide que `LogReg[v3]` avec extraction `v3` (`p50 = 1.29 ms`)** car `scipy.stats.skew`/`kurtosis` + FFT consomment `~1.0 ms`. Les deux modèles sont donc servis par `ai-inference-service` (`logreg_v3` par défaut, `cnn1d` en option) et respectent largement le SLA `< 50 ms`.

---

## 6. Expériences complémentaires hors énoncé officiel (Généralisation)

> **Avertissement conformité :** Seul **FordA** appartient à l'énoncé SAI-5. Les résultats ci-dessous (tracés dans `outputs/{CWRU,Paderborn}/round4/final_table.csv`) sont fournis uniquement à titre d'extension scientifique :
- **CWRU 0.007" (4 classes, split par enregistrement) :** `LogReg[v3] 0.9974 ± 0.0000`, `CNN1D 0.9964 ± 0.0059`, `XGBoost[v3] 0.9958 ± 0.0000`, `MiniRocket 0.9863 ± 0.0130`, `RF[v3] 0.9795 ± 0.0123`, `ROCKET 0.8321 ± 0.1564`, `TCN 0.8025 ± 0.1183`.
- **Paderborn (3 classes, split disjoint par roulement — fort décalage de domaine) :** tous les modèles souffrent du changement de roulement : `ROCKET 0.2146 ± 0.0129`, `MiniRocket 0.1674 ± 0.0083`, `TCN 0.1145 ± 0.0039`, `CNN1D 0.0891 ± 0.0961`, `RF[v3] 0.0581`, `LogReg[v3] 0.0567`, `XGBoost[v3] 0.0547`.

---

## 7. Limites et ce qui n'est pas démontré

- **Machine CPU uniquement (`CUDA = False`) :** aucune latence GPU n'a été mesurée.
- **Notebook autonome (`01_comparaison_executed.ipynb`) :** exécuté en `FAST_MODE=1` (1 seed, 6 époques) pour rester sous 2 minutes sur CPU ; les chiffres officiels 5 seeds proviennent du pipeline `ig4/runner.py` (Round 4).
- **Interprétation métier FordA :** le dataset classe des fenêtres déjà segmentées (`-1` vs `+1`) ; il **ne démontre pas** la prédiction de durée de vie résiduelle (RUL).
- **Inception1D (`0.9518`)** bat significativement `LogReg[v3]` (`p=0.0332` au TOST) mais n'a pas été déployé en microservice pour des raisons de coût d'entraînement (`479 s`) et de simplicité opérationnelle.
