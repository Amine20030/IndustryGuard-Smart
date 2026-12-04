# Jeux de données — SAI-5 IndustryGuard Smart

> Conformément à la règle de légèreté du dépôt Git, les fichiers de données bruts (`.tsv`, `.mat`, `.zip`) sont exclus par `.gitignore` et ne sont pas versionnés.

## Dataset officiel de l'énoncé : **FordA** (UCR / UEA)
- **Source officielle :** https://www.timeseriesclassification.com/description.php?Dataset=FordA
- **Miroir utilisé par le script :**
  - `FordA_TRAIN.tsv` : `https://raw.githubusercontent.com/hfawaz/cd-diagram/master/FordA/FordA_TRAIN.tsv` (`3 601` séries × `500` points, ~19 Mo)
  - `FordA_TEST.tsv` : `https://raw.githubusercontent.com/hfawaz/cd-diagram/master/FordA/FordA_TEST.tsv` (`1 320` séries × `500` points, ~7 Mo)
- **Licence / Usage :** Archive publique académique UCR/UEA Time Series Classification (usage recherche et enseignement).
- **Tâche :** Classification binaire de fenêtres vibratoires moteur (`-1` → classe 0, `+1` → classe 1). *Ne prédit pas de temps restant avant panne (RUL).*

## Téléchargement automatique
Depuis la racine du dépôt :
```bash
python scripts/download_data.py
```
Le script vérifie automatiquement les dimensions officielles `(3601, 501)` et `(1320, 501)` avant tout entraînement.
