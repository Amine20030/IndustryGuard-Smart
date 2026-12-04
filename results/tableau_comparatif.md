# Tableau Comparatif Final — IndustryGuard Smart (SAI-5, Round 4)

Tous les chiffres proviennent directement des fichiers CSV de `outputs/*/round4/` (moyenne ± écart-type sur **5 seeds : 42, 43, 44, 45, 46**).

| Rang (FordA) | Modèle | Représentation | FordA Macro-F1 | FordA AUC | Train (s) | CWRU `0.007` Macro-F1 | Paderborn Macro-F1 |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **InceptionTime** (single net) | Série brute | **0.9518 ± 0.0025** | **0.9904** | 479.0 | — | — |
| 2 | **MiniRocket** (`aeon`) | Série brute | **0.9484 ± 0.0027** | 0.9482 | ~5.0 | **0.9863 ± 0.0130** | 0.1674 ± 0.0083 |
| 3 | **LogReg (v3)** *(retenu)* | v3 (28 feats) | **0.9401 ± 0.0000** | 0.9829 | **0.02** | **0.9974 ± 0.0000** | 0.0567 ± 0.0000 |
| 4 | **TCN** (16 ch, $n=8, k=7$) | Série brute | **0.9398 ± 0.0021** | 0.9851 | 482.8 | 0.8025 ± 0.1183 | 0.1145 ± 0.0039 |
| 5 | **SVM (v3)** | v3 (28 feats) | 0.9394 ± 0.0000 | 0.9848 | 0.42 | — | — |
| 6 | **XGBoost (v3)** | v3 (28 feats) | 0.9394 ± 0.0000 | 0.9822 | 0.36 | **0.9958 ± 0.0000** | 0.0547 ± 0.0000 |
| 7 | **Random Forest (v3)** | v3 (28 feats) | 0.9380 ± 0.0015 | 0.9787 | 1.57 | 0.9795 ± 0.0123 | 0.0581 ± 0.0018 |
| 8 | **ROCKET** (`aeon`) | Série brute | 0.9379 ± 0.0044 | 0.9378 | ~5.0 | 0.8321 ± 0.1564 | **0.2146 ± 0.0129** |
| 9 | **MLP (v3)** | v3 (28 feats) | 0.9378 ± 0.0022 | 0.9814 | 0.26 | — | — |
| 10 | **1D CNN** ($k=11$, 3 blocs) | Série brute | 0.9366 ± 0.0019 | 0.9829 | 119.4 | **0.9964 ± 0.0059** | 0.0891 ± 0.0961 |
| 11 | **ResNet1D** | Série brute | 0.9196 ± 0.0042 | 0.9779 | 492.1 | — | — |
| 12 | **GRU** (décimé $\times 5$) | Série brute | 0.8215 ± 0.1410 | 0.8892 | 55.0 | — | — |
| 13 | **XGBoost (v1)** | v1 (20 feats) | 0.7659 ± 0.0000 | 0.8614 | 1.01 | — | — |
| 14 | **Random Forest (v1)** | v1 (20 feats) | 0.7607 ± 0.0041 | 0.8601 | 1.10 | — | — |
| 15 | **SVM (v1)** | v1 (20 feats) | 0.7454 ± 0.0004 | 0.8342 | 1.19 | — | — |
| 16 | **MLP (v1)** | v1 (20 feats) | 0.7269 ± 0.0171 | 0.8144 | 0.26 | — | — |
| 17 | **LogReg (v1)** | v1 (20 feats) | 0.6939 ± 0.0000 | 0.7815 | 0.04 | — | — |
| 18 | **LSTM** (décimé $\times 5$) | Série brute | 0.5775 ± 0.1200 | 0.6319 | 23.7 | — | — |

### Algorithme retenu pour la suite (`ai-inference-service`)
**`LogReg (v3)`** comme modèle principal (0.9401 FordA, 0.9974 CWRU, 0.02 s d'entraînement, 1.34 ms d'inférence FFT incluse, déjà calibré ECE = 0.011), complété par **`1D CNN` (TorchScript)** (0.9366 FordA, 0.9964 CWRU, 0.63 ms in-process / 0.87 ms FastAPI) commutable par variable d'environnement `AI_MODEL_NAME`.

