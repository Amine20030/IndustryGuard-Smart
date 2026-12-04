"""Génère le notebook exécutable ml/notebooks/01_comparaison.ipynb."""
from __future__ import annotations
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "01_comparaison.ipynb"


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(code: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True)}


cells = [
    md_cell(
        "# SAI-5 IndustryGuard Smart — Comparaison d'algorithmes (FordA officiel)\n\n"
        "> **Mode d'exécution :** contrôlé par `FAST_MODE` (défaut `True` = 1 seed, 6 époques pour exécution rapide CI/CPU ; "
        "pour la reproduction complète 5 seeds Round-4, voir `python -m ig4.runner --dataset FordA --stage all`).\n\n"
        "**Conformité énoncé SAI-5 :**\n"
        "- Dataset officiel unique : **FordA** (`3 601` train / `1 320` test, `500` points).\n"
        "- Modèles comparés sur les **mêmes partitions** : Baseline (`LogReg[v1]`, `LogReg[v3]`), Classique fort (`RandomForest[v3]`), "
        "Référence Deep (`CNN 1D`) et Architecture avancée imposée (`TCN`).\n"
        "- Zéro fuite : split stratifié 80/20 fixé une fois (`seed=42`), bandes spectrales `v3` et `StandardScaler` appris uniquement sur `train`, "
        "hyperparamètres choisis sur `val`, `test` évalué **une seule fois**."
    ),
    code_cell(
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "import torch\n"
        "import torch.nn as nn\n"
        "from sklearn.model_selection import StratifiedShuffleSplit\n"
        "from sklearn.pipeline import Pipeline\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.ensemble import RandomForestClassifier\n"
        "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve\n\n"
        "FAST_MODE = os.environ.get('FAST_MODE', '1') == '1'\n"
        "SEED = 42\n"
        "np.random.seed(SEED)\n"
        "torch.manual_seed(SEED)\n"
        "torch.set_num_threads(4)\n"
        "DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n\n"
        "MICRO_ROOT = Path.cwd().resolve()\n"
        "if (MICRO_ROOT / 'scripts').exists():\n"
        "    pass\n"
        "elif (MICRO_ROOT.parent.parent / 'scripts').exists():\n"
        "    MICRO_ROOT = MICRO_ROOT.parent.parent\n"
        "sys.path.insert(0, str(MICRO_ROOT))\n"
        "sys.path.insert(0, str(MICRO_ROOT.parent))\n"
        "from scripts.download_data import load_forda\n"
        "import ig_core\n"
        "from ig4 import design\n\n"
        "print(f'FAST_MODE={FAST_MODE} | DEVICE={DEVICE} | MICRO_ROOT={MICRO_ROOT}')"
    ),
    md_cell("## 1. Chargement, EDA et Split fixé (sans fuite)"),
    code_cell(
        "X_train_full, y_train_full, X_test, y_test = load_forda()\n"
        "print(f'Train officiel : {X_train_full.shape}, classe +1 = {y_train_full.mean():.3f}')\n"
        "print(f'Test  officiel : {X_test.shape}, classe +1 = {y_test.mean():.3f}')\n"
        "print(f'NaN train={np.isnan(X_train_full).sum()}, test={np.isnan(X_test).sum()}')\n\n"
        "sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)\n"
        "tr_idx, va_idx = next(sss.split(X_train_full, y_train_full))\n"
        "assert set(tr_idx).isdisjoint(set(va_idx))\n"
        "X_tr, y_tr = X_train_full[tr_idx], y_train_full[tr_idx]\n"
        "X_va, y_va = X_train_full[va_idx], y_train_full[va_idx]\n"
        "np.savez(MICRO_ROOT / 'results' / 'notebook_split_indices.npz', tr=tr_idx, va=va_idx)\n"
        "print(f'Partitions fixées : train={len(tr_idx)}, val={len(va_idx)}, test={len(X_test)}')"
    ),
    md_cell("## 2. Descripteurs `v1` (temporels) et `v3` (bandes spectrales apprises sur `train` uniquement)"),
    code_cell(
        "spec_v3 = design.design_v3(X_tr, y_tr, n_bands=16)\n"
        "Ftr_v1 = np.column_stack(design.time_block(X_tr)).astype(np.float32)\n"
        "Fva_v1 = np.column_stack(design.time_block(X_va)).astype(np.float32)\n"
        "Fte_v1 = np.column_stack(design.time_block(X_test)).astype(np.float32)\n\n"
        "Ftr_v3 = design.features_v3(X_tr, spec_v3, envelope=False)\n"
        "Fva_v3 = design.features_v3(X_va, spec_v3, envelope=False)\n"
        "Fte_v3 = design.features_v3(X_test, spec_v3, envelope=False)\n"
        "print(f'v1 shape={Ftr_v1.shape} | v3 shape={Ftr_v3.shape} (16 bandes FFT apprises sur X_tr)')"
    ),
    md_cell("## 3. Tuning sur Validation & Entraînement : Modèles Classiques (`LogReg[v1]`, `LogReg[v3]`, `RandomForest[v3]`)"),
    code_cell(
        "results = []\n"
        "roc_data = {}\n"
        "cm_data = {}\n\n"
        "def eval_once_on_test(name, probs_te, train_s, infer_ms_per_sample, val_f1, best_hp):\n"
        "    preds = (probs_te >= 0.5).astype(int)\n"
        "    row = {\n"
        "        'model': name,\n"
        "        'mode': 'fast_1seed' if FAST_MODE else 'full',\n"
        "        'best_hp': str(best_hp),\n"
        "        'val_macro_f1': round(float(val_f1), 4),\n"
        "        'test_accuracy': round(float(accuracy_score(y_test, preds)), 4),\n"
        "        'test_precision': round(float(precision_score(y_test, preds, average='macro')), 4),\n"
        "        'test_recall': round(float(recall_score(y_test, preds, average='macro')), 4),\n"
        "        'test_macro_f1': round(float(f1_score(y_test, preds, average='macro')), 4),\n"
        "        'test_auc': round(float(roc_auc_score(y_test, probs_te)), 4),\n"
        "        'train_s': round(float(train_s), 3),\n"
        "        'infer_ms_sample': round(float(infer_ms_per_sample), 4),\n"
        "    }\n"
        "    results.append(row)\n"
        "    roc_data[name] = roc_curve(y_test, probs_te)\n"
        "    cm_data[name] = confusion_matrix(y_test, preds)\n"
        "    print(f\"{name:18s} | val_F1={row['val_macro_f1']:.4f} | test_F1={row['test_macro_f1']:.4f} | AUC={row['test_auc']:.4f} | train={row['train_s']}s\")\n\n"
        "# LogReg[v1] & LogReg[v3]\n"
        "for label, Ftr, Fva, Fte in [('LogReg[v1]', Ftr_v1, Fva_v1, Fte_v1), ('LogReg[v3]', Ftr_v3, Fva_v3, Fte_v3)]:\n"
        "    best_c, best_vf1 = None, -1.0\n"
        "    for C in [0.1, 1.0, 10.0]:\n"
        "        pipe = Pipeline([('sc', StandardScaler()), ('clf', LogisticRegression(C=C, max_iter=500))])\n"
        "        pipe.fit(Ftr, y_tr)\n"
        "        vf1 = f1_score(y_va, pipe.predict(Fva), average='macro')\n"
        "        if vf1 > best_vf1:\n"
        "            best_vf1, best_c = vf1, C\n"
        "    t0 = time.perf_counter()\n"
        "    pipe = Pipeline([('sc', StandardScaler()), ('clf', LogisticRegression(C=best_c, max_iter=500))]).fit(Ftr, y_tr)\n"
        "    train_s = time.perf_counter() - t0\n"
        "    t1 = time.perf_counter()\n"
        "    probs = pipe.predict_proba(Fte)[:, 1]\n"
        "    inf_ms = (time.perf_counter() - t1) * 1000.0 / len(Fte)\n"
        "    eval_once_on_test(label, probs, train_s, inf_ms, best_vf1, {'C': best_c})\n\n"
        "# RandomForest[v3]\n"
        "best_hp, best_vf1 = None, -1.0\n"
        "for n_est, msl in [(100, 1), (200, 1), (200, 2)]:\n"
        "    rf = RandomForestClassifier(n_estimators=n_est, min_samples_leaf=msl, random_state=SEED, n_jobs=1).fit(Ftr_v3, y_tr)\n"
        "    vf1 = f1_score(y_va, rf.predict(Fva_v3), average='macro')\n"
        "    if vf1 > best_vf1:\n"
        "        best_vf1, best_hp = vf1, {'n_estimators': n_est, 'min_samples_leaf': msl}\n"
        "t0 = time.perf_counter()\n"
        "rf = RandomForestClassifier(**best_hp, random_state=SEED, n_jobs=1).fit(Ftr_v3, y_tr)\n"
        "train_s = time.perf_counter() - t0\n"
        "t1 = time.perf_counter()\n"
        "probs = rf.predict_proba(Fte_v3)[:, 1]\n"
        "inf_ms = (time.perf_counter() - t1) * 1000.0 / len(Fte_v3)\n"
        "eval_once_on_test('RandomForest[v3]', probs, train_s, inf_ms, best_vf1, best_hp)"
    ),
    md_cell("## 4. Comparaison centrale de l'énoncé : **CNN 1D vs TCN** (tuning validation + courbes d'apprentissage)"),
    code_cell(
        "def train_torch_model(model, lr=1e-3, epochs=6):\n"
        "    model = model.to(DEVICE)\n"
        "    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr[:, None, :]), torch.from_numpy(y_tr.astype(np.float32)))\n"
        "    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)\n"
        "    va_x = torch.from_numpy(X_va[:, None, :]).to(DEVICE)\n"
        "    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)\n"
        "    loss_fn = nn.BCEWithLogitsLoss()\n"
        "    hist = {'train_loss': [], 'val_f1': []}\n"
        "    best_vf1, best_state = -1.0, None\n"
        "    t0 = time.perf_counter()\n"
        "    for ep in range(epochs):\n"
        "        model.train()\n"
        "        losses = []\n"
        "        for bx, by in dl:\n"
        "            bx, by = bx.to(DEVICE), by.to(DEVICE)\n"
        "            opt.zero_grad()\n"
        "            loss = loss_fn(model(bx), by)\n"
        "            loss.backward()\n"
        "            opt.step()\n"
        "            losses.append(loss.item())\n"
        "        model.eval()\n"
        "        with torch.no_grad():\n"
        "            vp = torch.sigmoid(model(va_x)).cpu().numpy()\n"
        "            vf1 = f1_score(y_va, (vp >= 0.5).astype(int), average='macro')\n"
        "        hist['train_loss'].append(float(np.mean(losses)))\n"
        "        hist['val_f1'].append(float(vf1))\n"
        "        if vf1 > best_vf1:\n"
        "            best_vf1 = vf1\n"
        "            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}\n"
        "    train_s = time.perf_counter() - t0\n"
        "    model.load_state_dict(best_state)\n"
        "    return model, best_vf1, train_s, hist\n\n"
        "n_ep_tune = 4 if FAST_MODE else 15\n"
        "n_ep_final = 6 if FAST_MODE else 25\n"
        "histories = {}\n\n"
        "# CNN 1D (tuning dropout)\n"
        "best_d, best_vf1 = 0.2, -1.0\n"
        "for d in [0.1, 0.3]:\n"
        "    torch.manual_seed(SEED)\n"
        "    _, vf1, _, _ = train_torch_model(ig_core.CNN1D(n_filters=32, n_blocks=3, kernel_size=11, dropout=d, n_classes=1), lr=1e-3, epochs=n_ep_tune)\n"
        "    if vf1 > best_vf1:\n"
        "        best_vf1, best_d = vf1, d\n"
        "torch.manual_seed(SEED)\n"
        "cnn, cnn_vf1, cnn_ts, histories['CNN1D'] = train_torch_model(ig_core.CNN1D(n_filters=32, n_blocks=3, kernel_size=11, dropout=best_d, n_classes=1), lr=1e-3, epochs=n_ep_final)\n"
        "cnn.eval()\n"
        "with torch.no_grad():\n"
        "    t1 = time.perf_counter()\n"
        "    probs = torch.sigmoid(cnn(torch.from_numpy(X_test[:, None, :]).to(DEVICE))).cpu().numpy()\n"
        "    inf_ms = (time.perf_counter() - t1) * 1000.0 / len(X_test)\n"
        "eval_once_on_test('CNN1D', probs, cnn_ts, inf_ms, cnn_vf1, {'dropout': best_d, 'epochs': n_ep_final})\n\n"
        "# TCN (tuning dropout)\n"
        "best_d, best_vf1 = 0.2, -1.0\n"
        "for d in [0.1, 0.3]:\n"
        "    torch.manual_seed(SEED)\n"
        "    _, vf1, _, _ = train_torch_model(ig_core.TCN(n_channels=16, n_levels=6, kernel_size=7, dropout=d, pooling='last', n_classes=1), lr=2e-3, epochs=n_ep_tune)\n"
        "    if vf1 > best_vf1:\n"
        "        best_vf1, best_d = vf1, d\n"
        "torch.manual_seed(SEED)\n"
        "tcn, tcn_vf1, tcn_ts, histories['TCN'] = train_torch_model(ig_core.TCN(n_channels=16, n_levels=6, kernel_size=7, dropout=best_d, pooling='last', n_classes=1), lr=2e-3, epochs=n_ep_final)\n"
        "tcn.eval()\n"
        "with torch.no_grad():\n"
        "    t1 = time.perf_counter()\n"
        "    probs = torch.sigmoid(tcn(torch.from_numpy(X_test[:, None, :]).to(DEVICE))).cpu().numpy()\n"
        "    inf_ms = (time.perf_counter() - t1) * 1000.0 / len(X_test)\n"
        "eval_once_on_test('TCN', probs, tcn_ts, inf_ms, tcn_vf1, {'dropout': best_d, 'epochs': n_ep_final})"
    ),
    md_cell("## 5. Tableau récapitulatif, Courbes d'apprentissage et Courbes ROC"),
    code_cell(
        "df_res = pd.DataFrame(results)\n"
        "out_csv = MICRO_ROOT / 'results' / ('notebook_fast_results.csv' if FAST_MODE else 'notebook_full_results.csv')\n"
        "df_res.to_csv(out_csv, index=False)\n"
        "print(df_res.to_string(index=False))\n\n"
        "fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))\n"
        "for name, h in histories.items():\n"
        "    axes[0].plot(range(1, len(h['val_f1']) + 1), h['val_f1'], marker='o', label=f'{name} val Macro-F1')\n"
        "axes[0].set_title('Courbes de validation (CNN 1D vs TCN)'); axes[0].set_xlabel('Époque'); axes[0].set_ylabel('Macro-F1'); axes[0].legend(); axes[0].grid(True, alpha=0.3)\n\n"
        "for name, (fpr, tpr, _) in roc_data.items():\n"
        "    axes[1].plot(fpr, tpr, label=name)\n"
        "axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.4)\n"
        "axes[1].set_title('Courbes ROC — FordA Test'); axes[1].set_xlabel('FPR'); axes[1].set_ylabel('TPR'); axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)\n"
        "plt.tight_layout()\n"
        "fig_path = MICRO_ROOT / 'results' / 'figures' / 'notebook_comparison.png'\n"
        "plt.savefig(fig_path, dpi=150)\n"
        "print(f'Sauvegardé : {out_csv} et {fig_path}')"
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Notebook écrit : {OUT}")

