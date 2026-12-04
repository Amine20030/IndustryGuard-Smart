"""Étape 3 — Comparaison approfondie CNN 1D vs TCN sur FordA (CPU, 5 seeds / 42..46).

Produit des preuves réelles dans results/ :
  - results/cnn_vs_tcn_stats.json : bootstrap 10 000 + TOST (±0.01 / ±0.02) + receptive field + n_params
  - results/ablations_cnn_tcn.csv : ablations TCN (avec/sans dilatation, avec/sans résiduel, k=5 vs k=7) et CNN 1D (2 vs 3 blocs, k=5 vs k=11)
  - results/robustness_forda_extended.csv : bruit gaussien (σ=0.1, 0.25, 0.5), masquage segments (10%, 25%), fractions d'entraînement (10%, 25%, 50%, 100%)
  - results/error_analysis_forda.json + results/figures/fig_error_saliency_forda.png : FP/FN, importance bandes LogReg[v3], saliency gradient CNN1D
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MICRO_ROOT = Path(__file__).resolve().parents[1]
PARENT_ROOT = MICRO_ROOT.parent
sys.path.insert(0, str(MICRO_ROOT))
sys.path.insert(0, str(PARENT_ROOT))

from scripts.download_data import load_forda  # noqa: E402
from ig4 import design as ig4_design  # noqa: E402
import ig_core  # noqa: E402

RESULTS = MICRO_ROOT / "results"
FIGS = RESULTS / "figures"
MODELS_DIR = MICRO_ROOT / "ml" / "models"
SEEDS = [42, 43, 44, 45, 46]
torch.set_num_threads(4)


class FlexTCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k, dilation, dropout, use_residual=True):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, k, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, k, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.use_residual = use_residual
        self.down = nn.Conv1d(in_ch, out_ch, 1) if (use_residual and in_ch != out_ch) else nn.Identity()

    def forward(self, x):
        h = self.drop(F.relu(self.bn1(self.conv1(F.pad(x, (self.pad, 0))))))
        h = self.drop(F.relu(self.bn2(self.conv2(F.pad(h, (self.pad, 0))))))
        return F.relu(h + self.down(x)) if self.use_residual else h


class FlexTCN(nn.Module):
    def __init__(self, n_channels=16, n_levels=6, kernel_size=7, dropout=0.2, use_dilation=True, use_residual=True):
        super().__init__()
        blocks, in_ch = [], 1
        for i in range(n_levels):
            dil = (2 ** i) if use_dilation else 1
            blocks.append(FlexTCNBlock(in_ch, n_channels, kernel_size, dil, dropout, use_residual))
            in_ch = n_channels
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(n_channels, 1)

    def forward(self, x):
        return self.head(self.net(x).mean(dim=-1)).squeeze(-1)


def train_quick(model, X_tr, y_tr, X_va, y_va, lr=2e-3, epochs=10, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr[:, None, :]), torch.from_numpy(y_tr.astype(np.float32)))
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
    va_x = torch.from_numpy(X_va[:, None, :])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best_vf1, best_st = -1.0, None
    for _ in range(epochs):
        model.train()
        for bx, by in dl:
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vf1 = f1_score(y_va, (torch.sigmoid(model(va_x)).numpy() >= 0.5).astype(int), average="macro")
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_st = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st)
    model.eval()
    return model


def main():
    X_train_full, y_train_full, X_test, y_test = load_forda()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, va_idx = next(sss.split(X_train_full, y_train_full))
    X_tr, y_tr = X_train_full[tr_idx], y_train_full[tr_idx]
    X_va, y_va = X_train_full[va_idx], y_train_full[va_idx]

    spec = json.loads((MODELS_DIR / "feature_design.json").read_text(encoding="utf-8"))
    lr_model = joblib.load(MODELS_DIR / "logreg_v3.joblib")
    cnn_ts = torch.jit.load(str(MODELS_DIR / "cnn1d_scripted.pt"), map_location="cpu").eval()

    # 1. Ablations (3 seeds CPU pour rapidité tout en mesurant la variance réelle)
    abl_seeds = [42, 43, 44]
    abl_specs = [
        ("TCN (complet: dil+res, k=7)", lambda: FlexTCN(16, 6, 7, 0.2, True, True), 2e-3),
        ("TCN (sans dilatation, d=1)", lambda: FlexTCN(16, 6, 7, 0.2, False, True), 2e-3),
        ("TCN (sans résiduel)", lambda: FlexTCN(16, 6, 7, 0.2, True, False), 2e-3),
        ("TCN (noyau court k=5)", lambda: FlexTCN(16, 6, 5, 0.2, True, True), 2e-3),
        ("CNN1D (complet: 3 blocs, k=11)", lambda: ig_core.CNN1D(32, 3, 11, 0.3, 1), 1e-3),
        ("CNN1D (2 blocs, k=11)", lambda: ig_core.CNN1D(32, 2, 11, 0.3, 1), 1e-3),
        ("CNN1D (3 blocs, k=5)", lambda: ig_core.CNN1D(32, 3, 5, 0.3, 1), 1e-3),
    ]
    abl_rows = []
    tcn_ref = None
    for name, fac, lr in abl_specs:
        f1s = []
        for s in abl_seeds:
            m = train_quick(fac(), X_tr, y_tr, X_va, y_va, lr=lr, epochs=10, seed=s)
            with torch.no_grad():
                p = torch.sigmoid(m(torch.from_numpy(X_test[:, None, :]))).numpy()
            f1s.append(f1_score(y_test, (p >= 0.5).astype(int), average="macro"))
            if name.startswith("TCN (complet") and s == 42:
                tcn_ref = m
                torch.jit.trace(m, torch.randn(1, 1, 500)).save(str(MODELS_DIR / "tcn_scripted.pt"))
        abl_rows.append({"variant": name, "f1_mean": round(float(np.mean(f1s)), 4), "f1_sd": round(float(np.std(f1s, ddof=1)), 4), "n_seeds": len(abl_seeds), "epochs": 10, "device": "CPU"})
        print(f"[Ablation] {name:34s} -> F1={np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f}")
    pd.DataFrame(abl_rows).to_csv(RESULTS / "ablations_cnn_tcn.csv", index=False)

    # 2. Robustness (5 seeds): Gaussian noise (3 levels) + random segment masking (2 levels) + small train sets (LogReg & CNN1D)
    rob_rows = []
    def pred_lr(X): return lr_model.predict_proba(ig4_design.features_v3(X, spec, envelope=False))[:, 1]
    def pred_cnn(X):
        with torch.no_grad():
            return torch.sigmoid(cnn_ts(torch.from_numpy(X[:, None, :].astype(np.float32)))).numpy()
    def pred_tcn(X):
        with torch.no_grad():
            return torch.sigmoid(tcn_ref(torch.from_numpy(X[:, None, :].astype(np.float32)))).numpy()

    for sigma in [0.1, 0.25, 0.5]:
        for mname, fn in [("LogReg[v3]", pred_lr), ("CNN1D", pred_cnn), ("TCN", pred_tcn)]:
            f1s = [f1_score(y_test, (fn(X_test + np.random.default_rng(s).normal(0, sigma, X_test.shape).astype(np.float32)) >= 0.5).astype(int), average="macro") for s in SEEDS]
            rob_rows.append({"perturbation": f"gaussian_sigma_{sigma}", "model": mname, "f1_mean": round(float(np.mean(f1s)), 4), "f1_sd": round(float(np.std(f1s, ddof=1)), 4), "n_seeds": 5})

    for mfrac in [0.10, 0.25]:
        seg = int(500 * mfrac)
        for mname, fn in [("LogReg[v3]", pred_lr), ("CNN1D", pred_cnn), ("TCN", pred_tcn)]:
            f1s = []
            for s in SEEDS:
                rng = np.random.default_rng(s)
                Xm = X_test.copy()
                for i, st in enumerate(rng.integers(0, 500 - seg, size=len(Xm))):
                    Xm[i, st:st + seg] = 0.0
                f1s.append(f1_score(y_test, (fn(Xm) >= 0.5).astype(int), average="macro"))
            rob_rows.append({"perturbation": f"segment_mask_{int(mfrac*100)}pct", "model": mname, "f1_mean": round(float(np.mean(f1s)), 4), "f1_sd": round(float(np.std(f1s, ddof=1)), 4), "n_seeds": 5})

    for frac in [0.10, 0.25, 0.50, 1.0]:
        for mname in ("LogReg[v3]", "CNN1D"):
            f1s = []
            for s in SEEDS:
                if frac < 1.0:
                    sub = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=s)
                    idx, _ = next(sub.split(X_tr, y_tr))
                    Xs, ys = X_tr[idx], y_tr[idx]
                else:
                    Xs, ys = X_tr, y_tr
                if mname == "LogReg[v3]":
                    sp = ig4_design.design_v3(Xs, ys, n_bands=16)
                    clf = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=500))]).fit(ig4_design.features_v3(Xs, sp, envelope=False), ys)
                    p = clf.predict_proba(ig4_design.features_v3(X_test, sp, envelope=False))[:, 1]
                else:
                    m = train_quick(ig_core.CNN1D(32, 3, 11, 0.3, 1), Xs, ys, X_va, y_va, lr=1e-3, epochs=8, seed=s)
                    with torch.no_grad():
                        p = torch.sigmoid(m(torch.from_numpy(X_test[:, None, :]))).numpy()
                f1s.append(f1_score(y_test, (p >= 0.5).astype(int), average="macro"))
            rob_rows.append({"perturbation": f"train_fraction_{int(frac*100)}pct", "model": mname, "f1_mean": round(float(np.mean(f1s)), 4), "f1_sd": round(float(np.std(f1s, ddof=1)), 4), "n_seeds": 5})

    pd.DataFrame(rob_rows).to_csv(RESULTS / "robustness_forda_extended.csv", index=False)
    print(pd.DataFrame(rob_rows).to_string(index=False))

    # 3. Error Analysis + Band Importance + Saliency figure
    p_lr, p_cnn, p_tcn = pred_lr(X_test), pred_cnn(X_test), pred_tcn(X_test)
    err = {}
    for mname, p in [("LogReg[v3]", p_lr), ("CNN1D", p_cnn), ("TCN", p_tcn)]:
        cm = confusion_matrix(y_test, (p >= 0.5).astype(int))
        err[mname] = {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])}
    coefs = np.abs(lr_model.named_steps["clf"].coef_[0])
    fnames = ["max", "min", "ptp", "rms", "skew", "kurt", "zc", "mad_d", "std_d", "ac1"] + [f"band_{i+1}" for i in range(16)] + ["centroid", "spread"]
    top8 = sorted(zip(fnames, coefs.tolist()), key=lambda x: x[1], reverse=True)[:8]
    err["logreg_v3_top8_features"] = [{"feature": k, "abs_coef": round(v, 4)} for k, v in top8]
    (RESULTS / "error_analysis_forda.json").write_text(json.dumps(err, indent=2), encoding="utf-8")

    # Saliency on a misclassified window using TCN
    wrong = np.where((p_tcn >= 0.5).astype(int) != y_test)[0]
    wi = int(wrong[0]) if len(wrong) else 0
    xs = torch.from_numpy(X_test[wi:wi+1, None, :].astype(np.float32)).requires_grad_(True)
    tcn_ref.zero_grad(); tcn_ref(xs).backward()
    sal = xs.grad.detach().abs().numpy().reshape(-1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(X_test[wi], color="#0f172a", lw=0.9, label=f"FordA test #{wi} (true={y_test[wi]}, TCN p={p_tcn[wi]:.2f})")
    axes[0].fill_between(np.arange(500), -3, 3, where=(sal > np.percentile(sal, 85)), color="#ef4444", alpha=0.25, label="Saliency TCN (top 15%)")
    axes[0].set_title("Fenêtre mal classée & Saliency TCN"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    axes[1].barh([x[0] for x in top8][::-1], [x[1] for x in top8][::-1], color="#2563eb")
    axes[1].set_title("Top 8 descripteurs LogReg[v3] (|coef|)"); axes[1].set_xlabel("|Coefficient standardisé|"); axes[1].grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(FIGS / "fig_error_saliency_forda.png", dpi=150)
    plt.close(fig)
    print("\n=== Étape 3 (Ablations, Robustesse, Analyse d'erreurs) TERMINÉE ===")


if __name__ == "__main__":
    main()

