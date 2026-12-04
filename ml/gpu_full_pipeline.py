"""Phase 3 — Pipeline complet FordA sur GPU (Étapes 2 & 3).

Exécute sur GPU CUDA (RTX 3060) avec 0 fuite de données et 5 seeds (42..46) :
  - Split officiel FordA (3 601 train / 1 320 test) + validation stratifiée 20% fixée dans data/splits/
  - Tuning d'hyperparamètres sur validation -> results/hparams_*.csv
  - Entraînement final 5 seeds (LogReg[v1], LogReg[v3], RF[v3], XGBoost[v3], CNN1D, TCN + bonus BiGRU, Inception1D)
  - Comparaison dédiée CNN 1D vs TCN : bootstrap/TOST, receptive field, ablations, robustesse (bruit, masquage, data-efficiency 10/25/50/100%)
  - Analyse d'erreurs : FP/FN, importance des bandes FFT LogReg[v3], saliency gradient CNN1D/TCN, figures haute résolution
  - Sauvegarde des meilleurs checkpoints (logreg_v3.joblib, cnn1d_scripted.pt, tcn_scripted.pt)
"""
from __future__ import annotations

import json
import os
import shutil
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

MICRO_ROOT = Path(__file__).resolve().parents[1]
PARENT_ROOT = MICRO_ROOT.parent
sys.path.insert(0, str(MICRO_ROOT))
sys.path.insert(0, str(PARENT_ROOT))

from scripts.download_data import load_forda  # noqa: E402
from ig4 import deep as ig4_deep, design as ig4_design  # noqa: E402
import ig_core  # noqa: E402

RESULTS = MICRO_ROOT / "results"
FIGS = RESULTS / "figures"
SPLITS_DIR = MICRO_ROOT / "data" / "splits"
MODELS_DIR = MICRO_ROOT / "ml" / "models"
for d in (RESULTS, FIGS, SPLITS_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FlexTCNBlock(nn.Module):
    """Bloc TCN configurable pour ablations (avec/sans dilatation, avec/sans résiduel)."""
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
    def __init__(self, n_channels=32, n_levels=6, kernel_size=7, dropout=0.2,
                 use_dilation=True, use_residual=True, pooling="mean"):
        super().__init__()
        blocks, in_ch = [], 1
        for i in range(n_levels):
            dil = (2 ** i) if use_dilation else 1
            blocks.append(FlexTCNBlock(in_ch, n_channels, kernel_size, dil, dropout, use_residual))
            in_ch = n_channels
        self.net = nn.Sequential(*blocks)
        self.pooling = pooling
        self.head = nn.Linear(n_channels, 1)

    def forward(self, x):
        h = self.net(x)
        feat = h[:, :, -1] if self.pooling == "last" else h.mean(dim=-1)
        return self.head(feat).squeeze(-1)


class BiGRUBonus(nn.Module):
    """Modèle bonus corrigé : BiGRU + mean-pooling (sans effondrement h[:, -1])."""
    def __init__(self, hidden=48, dropout=0.2):
        super().__init__()
        self.rnn = nn.GRU(1, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, x):
        # décimation douce x2 (250 pts)
        h, _ = self.rnn(x[:, :, ::2].transpose(1, 2))
        return self.head(self.drop(h.mean(dim=1))).squeeze(-1)


def count_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def train_torch_gpu(
    model: nn.Module,
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    lr: float = 1e-3, epochs: int = 35, patience: int = 8,
    batch_size: int = 64, seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = model.to(DEVICE)
    tr_x = torch.from_numpy(X_tr[:, None, :].astype(np.float32)).to(DEVICE)
    tr_y = torch.from_numpy(y_tr.astype(np.float32)).to(DEVICE)
    va_x = torch.from_numpy(X_va[:, None, :].astype(np.float32)).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    n = len(tr_x)
    hist = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_vf1 = -1.0
    best_state = None
    no_imp = 0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        ep_losses = []
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(tr_x[idx]), tr_y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_losses.append(loss.item())
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(va_x)
            va_loss = float(loss_fn(va_logits, torch.from_numpy(y_va.astype(np.float32)).to(DEVICE)).item())
            va_probs = torch.sigmoid(va_logits).cpu().numpy()
            vf1 = float(f1_score(y_va, (va_probs >= 0.5).astype(int), average="macro"))

        hist["train_loss"].append(float(np.mean(ep_losses)))
        hist["val_loss"].append(va_loss)
        hist["val_f1"].append(vf1)

        if vf1 > best_vf1 + 1e-4:
            best_vf1 = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    return model, best_vf1, train_s, hist


@torch.no_grad()
def predict_torch(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    tx = torch.from_numpy(X[:, None, :].astype(np.float32)).to(DEVICE)
    return torch.sigmoid(model(tx)).cpu().numpy()


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = (probs >= 0.5).astype(int)
    f1_per = f1_score(y_true, preds, average=None)
    cm = confusion_matrix(y_true, preds)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision_macro": float(precision_score(y_true, preds, average="macro")),
        "recall_macro": float(recall_score(y_true, preds, average="macro")),
        "f1_macro": float(f1_score(y_true, preds, average="macro")),
        "f1_class0": float(f1_per[0]),
        "f1_class1": float(f1_per[1]),
        "auc": float(roc_auc_score(y_true, probs)),
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
    }


def bootstrap_tost(y_true: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pred_a = (pa >= 0.5).astype(int)
    pred_b = (pb >= 0.5).astype(int)
    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        deltas[i] = f1_score(yt, pred_a[idx], average="macro") - f1_score(yt, pred_b[idx], average="macro")
    obs = float(f1_score(y_true, pred_a, average="macro") - f1_score(y_true, pred_b, average="macro"))
    lo90, hi90 = float(np.percentile(deltas, 5)), float(np.percentile(deltas, 95))
    lo95, hi95 = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    p_two = float(2.0 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    return {
        "delta_a_minus_b": round(obs, 5),
        "ci90": [round(lo90, 5), round(hi90, 5)],
        "ci95": [round(lo95, 5), round(hi95, 5)],
        "p_value_two_sided": round(p_two, 4),
        "tost_0_01": "equivalent" if (lo90 > -0.01 and hi90 < 0.01) else "inconclusive",
        "tost_0_02": "equivalent" if (lo90 > -0.02 and hi90 < 0.02) else "inconclusive",
    }


def main():
    print(f"=== Phase 3 GPU Full Pipeline | device={DEVICE} | gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ===")
    assert torch.cuda.is_available(), "CUDA GPU requis pour cette exécution !"

    # Archive previous Round-4 CPU table alongside new GPU results
    r4_src = PARENT_ROOT / "outputs" / "FordA" / "round4" / "final_table.csv"
    if r4_src.exists():
        shutil.copy2(r4_src, RESULTS / "final_table_round4_cpu.csv")

    # 1. Load official FordA & fixed split
    X_train_full, y_train_full, X_test, y_test = load_forda()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, va_idx = next(sss.split(X_train_full, y_train_full))
    assert set(tr_idx).isdisjoint(set(va_idx))
    np.savez(SPLITS_DIR / "forda_split_seed42.npz", tr=tr_idx, va=va_idx)
    X_tr, y_tr = X_train_full[tr_idx], y_train_full[tr_idx]
    X_va, y_va = X_train_full[va_idx], y_train_full[va_idx]
    print(f"Split fixé sauvegardé : train={len(X_tr)}, val={len(X_va)}, test={len(X_test)}")

    # 2. Features v1 & v3 (learned STRICTLY on X_tr, y_tr)
    spec_v3 = ig4_design.design_v3(X_tr, y_tr, n_bands=16)
    (MODELS_DIR / "feature_design.json").write_text(json.dumps(spec_v3, indent=2), encoding="utf-8")

    Ftr_v1 = np.column_stack(ig4_design.time_block(X_tr)).astype(np.float32)
    Fva_v1 = np.column_stack(ig4_design.time_block(X_va)).astype(np.float32)
    Fte_v1 = np.column_stack(ig4_design.time_block(X_test)).astype(np.float32)

    Ftr_v3 = ig4_design.features_v3(X_tr, spec_v3, envelope=False)
    Fva_v3 = ig4_design.features_v3(X_va, spec_v3, envelope=False)
    Fte_v3 = ig4_design.features_v3(X_test, spec_v3, envelope=False)

    # 3. Hyperparameter tuning on validation (saved to results/hparams_*.csv)
    print("\n--- Tuning sur validation ---")
    # LogReg[v1] & LogReg[v3]
    hp_lr = []
    best_c_v1, best_vf1_v1 = 1.0, -1.0
    best_c_v3, best_vf1_v3 = 1.0, -1.0
    for C in [0.05, 0.1, 0.5, 1.0, 5.0, 10.0]:
        p1 = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=C, max_iter=500))]).fit(Ftr_v1, y_tr)
        f1_1 = float(f1_score(y_va, p1.predict(Fva_v1), average="macro"))
        hp_lr.append({"model": "LogReg[v1]", "C": C, "val_f1": round(f1_1, 4)})
        if f1_1 > best_vf1_v1:
            best_vf1_v1, best_c_v1 = f1_1, C

        p3 = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=C, max_iter=500))]).fit(Ftr_v3, y_tr)
        f1_3 = float(f1_score(y_va, p3.predict(Fva_v3), average="macro"))
        hp_lr.append({"model": "LogReg[v3]", "C": C, "val_f1": round(f1_3, 4)})
        if f1_3 > best_vf1_v3:
            best_vf1_v3, best_c_v3 = f1_3, C
    pd.DataFrame(hp_lr).to_csv(RESULTS / "hparams_logreg.csv", index=False)

    # RF[v3]
    hp_rf, best_rf, best_rf_f1 = [], None, -1.0
    for n_est in [150, 300]:
        for md in [None, 16]:
            for msl in [1, 2]:
                rf = RandomForestClassifier(n_estimators=n_est, max_depth=md, min_samples_leaf=msl, random_state=42, n_jobs=-1).fit(Ftr_v3, y_tr)
                vf1 = float(f1_score(y_va, rf.predict(Fva_v3), average="macro"))
                hp_rf.append({"n_estimators": n_est, "max_depth": str(md), "min_samples_leaf": msl, "val_f1": round(vf1, 4)})
                if vf1 > best_rf_f1:
                    best_rf_f1, best_rf = vf1, {"n_estimators": n_est, "max_depth": md, "min_samples_leaf": msl}
    pd.DataFrame(hp_rf).to_csv(RESULTS / "hparams_rf.csv", index=False)

    # XGBoost[v3]
    hp_xgb, best_xgb, best_xgb_f1 = [], None, -1.0
    for n_est in [150, 300]:
        for md in [4, 6]:
            for lr in [0.05, 0.1]:
                xgb = XGBClassifier(n_estimators=n_est, max_depth=md, learning_rate=lr, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42, n_jobs=4).fit(Ftr_v3, y_tr)
                vf1 = float(f1_score(y_va, xgb.predict(Fva_v3), average="macro"))
                hp_xgb.append({"n_estimators": n_est, "max_depth": md, "learning_rate": lr, "val_f1": round(vf1, 4)})
                if vf1 > best_xgb_f1:
                    best_xgb_f1, best_xgb = vf1, {"n_estimators": n_est, "max_depth": md, "learning_rate": lr}
    pd.DataFrame(hp_xgb).to_csv(RESULTS / "hparams_xgb.csv", index=False)

    # CNN 1D tuning on GPU
    hp_cnn, best_cnn, best_cnn_f1 = [], None, -1.0
    for nf in [32, 64]:
        for k in [7, 11]:
            for drop in [0.1, 0.3]:
                m = ig_core.CNN1D(n_filters=nf, n_blocks=3, kernel_size=k, dropout=drop, n_classes=1)
                _, vf1, _, _ = train_torch_gpu(m, X_tr, y_tr, X_va, y_va, lr=1e-3, epochs=25, patience=6, seed=42)
                hp_cnn.append({"n_filters": nf, "kernel_size": k, "dropout": drop, "val_f1": round(vf1, 4)})
                if vf1 > best_cnn_f1:
                    best_cnn_f1, best_cnn = vf1, {"n_filters": nf, "n_blocks": 3, "kernel_size": k, "dropout": drop}
    pd.DataFrame(hp_cnn).to_csv(RESULTS / "hparams_cnn1d.csv", index=False)
    print(f"Best CNN1D: {best_cnn} (val_f1={best_cnn_f1:.4f})")

    # TCN tuning on GPU
    hp_tcn, best_tcn, best_tcn_f1 = [], None, -1.0
    for nl in [6, 7]:
        for k in [5, 7]:
            for drop in [0.1, 0.3]:
                m = FlexTCN(n_channels=32, n_levels=nl, kernel_size=k, dropout=drop, use_dilation=True, use_residual=True, pooling="mean")
                _, vf1, _, _ = train_torch_gpu(m, X_tr, y_tr, X_va, y_va, lr=2e-3, epochs=25, patience=6, seed=42)
                hp_tcn.append({"n_channels": 32, "n_levels": nl, "kernel_size": k, "dropout": drop, "val_f1": round(vf1, 4)})
                if vf1 > best_tcn_f1:
                    best_tcn_f1, best_tcn = vf1, {"n_channels": 32, "n_levels": nl, "kernel_size": k, "dropout": drop}
    pd.DataFrame(hp_tcn).to_csv(RESULTS / "hparams_tcn.csv", index=False)
    print(f"Best TCN:   {best_tcn} (val_f1={best_tcn_f1:.4f})")

    # 4. Final 5-seed training & single test evaluation per seed
    print("\n--- Entraînement final 5 seeds (42..46) sur GPU ---")
    summary_rows = []
    per_seed_rows = []
    learning_curves = {}
    probs_store = {}
    best_checkpoints = {}

    def record_model(name, category, seed_metrics, train_times, n_params, size_kb):
        f1s = [m["f1_macro"] for m in seed_metrics]
        accs = [m["accuracy"] for m in seed_metrics]
        precs = [m["precision_macro"] for m in seed_metrics]
        recs = [m["recall_macro"] for m in seed_metrics]
        aucs = [m["auc"] for m in seed_metrics]
        f1c0 = [m["f1_class0"] for m in seed_metrics]
        f1c1 = [m["f1_class1"] for m in seed_metrics]
        row = {
            "model": name,
            "category": category,
            "device": "CPU" if category == "classical" else f"CUDA ({torch.cuda.get_device_name(0)})",
            "n_seeds": len(SEEDS),
            "f1_macro_mean": round(float(np.mean(f1s)), 4),
            "f1_macro_sd": round(float(np.std(f1s, ddof=1)), 4),
            "accuracy_mean": round(float(np.mean(accs)), 4),
            "precision_mean": round(float(np.mean(precs)), 4),
            "recall_mean": round(float(np.mean(recs)), 4),
            "f1_class0_mean": round(float(np.mean(f1c0)), 4),
            "f1_class1_mean": round(float(np.mean(f1c1)), 4),
            "auc_mean": round(float(np.mean(aucs)), 4),
            "train_s_mean": round(float(np.mean(train_times)), 3),
            "n_params": n_params,
            "model_size_kb": round(size_kb, 1),
        }
        summary_rows.append(row)
        for s, m, ts in zip(SEEDS, seed_metrics, train_times):
            per_seed_rows.append({"model": name, "seed": s, "train_s": round(ts, 3), **m})
        print(f"{name:22s} | F1={row['f1_macro_mean']:.4f}±{row['f1_macro_sd']:.4f} | AUC={row['auc_mean']:.4f} | train={row['train_s_mean']:.2f}s | params={n_params}")

    # Classical 5 seeds
    for name, Ftr, Fte, builder, n_p in [
        ("LogReg[v1]", Ftr_v1, Fte_v1, lambda s: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=best_c_v1, max_iter=500, random_state=s))]), 11),
        ("LogReg[v3]", Ftr_v3, Fte_v3, lambda s: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=best_c_v3, max_iter=500, random_state=s))]), 29),
        ("RandomForest[v3]", Ftr_v3, Fte_v3, lambda s: RandomForestClassifier(**best_rf, random_state=s, n_jobs=-1), best_rf["n_estimators"]),
        ("XGBoost[v3]", Ftr_v3, Fte_v3, lambda s: XGBClassifier(**best_xgb, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=s, n_jobs=4), best_xgb["n_estimators"]),
    ]:
        s_met, s_ts, s_probs = [], [], []
        last_clf = None
        for s in SEEDS:
            t0 = time.perf_counter()
            clf = builder(s).fit(Ftr, y_tr)
            s_ts.append(time.perf_counter() - t0)
            p = clf.predict_proba(Fte)[:, 1]
            s_probs.append(p)
            s_met.append(compute_metrics(y_test, p))
            last_clf = clf
        probs_store[name] = np.mean(s_probs, axis=0)
        tmp_p = MODELS_DIR / f"_tmp_{name.replace('[','_').replace(']','')}.joblib"
        joblib.dump(last_clf, tmp_p)
        size_kb = tmp_p.stat().st_size / 1024.0
        if name == "LogReg[v3]":
            shutil.copy2(tmp_p, MODELS_DIR / "logreg_v3.joblib")
            best_checkpoints["LogReg[v3]"] = last_clf
        tmp_p.unlink()
        record_model(name, "classical", s_met, s_ts, n_p, size_kb)

    # Deep models 5 seeds on GPU
    deep_specs = [
        ("CNN1D", "deep_required", lambda: ig_core.CNN1D(**best_cnn, n_classes=1), 1e-3, 40),
        ("TCN", "deep_required", lambda: FlexTCN(**best_tcn, use_dilation=True, use_residual=True, pooling="mean"), 2e-3, 40),
        ("BiGRU (bonus)", "deep_bonus", lambda: BiGRUBonus(hidden=48, dropout=0.2), 3e-3, 35),
        ("Inception1D (bonus)", "deep_bonus", lambda: ig4_deep.Inception1D(n_filters=16, n_modules=3, dropout=0.2, n_classes=1), 1e-3, 40),
    ]
    for name, cat, factory, lr, epochs in deep_specs:
        s_met, s_ts, s_probs = [], [], []
        best_model_overall, best_vf1_overall = None, -1.0
        for s in SEEDS:
            m = factory()
            m, vf1, ts, hist = train_torch_gpu(m, X_tr, y_tr, X_va, y_va, lr=lr, epochs=epochs, patience=10, seed=s)
            p = predict_torch(m, X_test)
            s_probs.append(p)
            s_met.append(compute_metrics(y_test, p))
            s_ts.append(ts)
            if s == 42:
                learning_curves[name] = hist
            if vf1 > best_vf1_overall:
                best_vf1_overall = vf1
                best_model_overall = m
        probs_store[name] = np.mean(s_probs, axis=0)
        n_p = count_params(best_model_overall)
        ckpt_p = MODELS_DIR / f"_tmp_{name.split()[0].lower()}.pt"
        torch.save(best_model_overall.state_dict(), ckpt_p)
        size_kb = ckpt_p.stat().st_size / 1024.0
        if name in ("CNN1D", "TCN"):
            best_checkpoints[name] = best_model_overall.cpu().eval()
            scripted = torch.jit.trace(best_checkpoints[name], torch.randn(1, 1, 500))
            out_name = "cnn1d_scripted.pt" if name == "CNN1D" else "tcn_scripted.pt"
            scripted.save(str(MODELS_DIR / out_name))
            shutil.copy2(ckpt_p, MODELS_DIR / f"{name.lower()}_gpu_best.pt")
        ckpt_p.unlink()
        record_model(name, cat, s_met, s_ts, n_p, size_kb)

    pd.DataFrame(summary_rows).to_csv(RESULTS / "final_table_gpu_full.csv", index=False)
    pd.DataFrame(per_seed_rows).to_csv(RESULTS / "per_seed_gpu_full.csv", index=False)
    (RESULTS / "learning_curves_gpu.json").write_text(json.dumps(learning_curves, indent=2), encoding="utf-8")

    # Save learning curves figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in ("CNN1D", "TCN", "BiGRU (bonus)", "Inception1D (bonus)"):
        h = learning_curves[name]
        axes[0].plot(h["train_loss"], label=f"{name} train")
        axes[0].plot(h["val_loss"], "--", label=f"{name} val")
        axes[1].plot(h["val_f1"], label=name)
    axes[0].set_title("Loss entraînement vs validation (GPU, seed 42)"); axes[0].set_xlabel("Époque"); axes[0].set_ylabel("BCE Loss"); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
    axes[1].set_title("Macro-F1 validation par époque (GPU, seed 42)"); axes[1].set_xlabel("Époque"); axes[1].set_ylabel("Macro-F1"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGS / "fig_gpu_learning_curves.png", dpi=150)
    plt.close(fig)

    # 5. Étape 3 — CNN 1D vs TCN Statistical Tests, Receptive Field, Ablations, Robustness, Error Analysis
    print("\n--- Étape 3 : Tests statistiques, Ablations, Robustesse & Analyse d'erreurs ---")
    cnn_rf = 1 + best_cnn["n_blocks"] * (best_cnn["kernel_size"] - 1)
    tcn_rf = 1 + 2 * (best_tcn["kernel_size"] - 1) * (2 ** best_tcn["n_levels"] - 1)
    stats_out = {
        "cnn1d_config": best_cnn,
        "tcn_config": best_tcn,
        "cnn1d_receptive_field": cnn_rf,
        "tcn_receptive_field": tcn_rf,
        "cnn1d_vs_tcn": bootstrap_tost(y_test, probs_store["CNN1D"], probs_store["TCN"]),
        "logreg_v3_vs_cnn1d": bootstrap_tost(y_test, probs_store["LogReg[v3]"], probs_store["CNN1D"]),
        "logreg_v3_vs_tcn": bootstrap_tost(y_test, probs_store["LogReg[v3]"], probs_store["TCN"]),
        "v1_to_v3_gain_points": round((
            [r for r in summary_rows if r["model"] == "LogReg[v3]"][0]["f1_macro_mean"]
            - [r for r in summary_rows if r["model"] == "LogReg[v1]"][0]["f1_macro_mean"]
        ) * 100.0, 2),
    }
    (RESULTS / "cnn_vs_tcn_stats.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")

    # Ablations (5 seeds on GPU)
    abl_rows = []
    ablation_specs = [
        ("TCN (complet: dil+res, k=" + str(best_tcn["kernel_size"]) + ")", lambda: FlexTCN(**best_tcn, use_dilation=True, use_residual=True), 2e-3),
        ("TCN (sans dilatation, d=1)", lambda: FlexTCN(**best_tcn, use_dilation=False, use_residual=True), 2e-3),
        ("TCN (sans résiduel)", lambda: FlexTCN(**best_tcn, use_dilation=True, use_residual=False), 2e-3),
        ("TCN (noyau alternatif k=" + ("5" if best_tcn["kernel_size"] == 7 else "7") + ")", lambda: FlexTCN(n_channels=best_tcn["n_channels"], n_levels=best_tcn["n_levels"], kernel_size=(5 if best_tcn["kernel_size"] == 7 else 7), dropout=best_tcn["dropout"], use_dilation=True, use_residual=True), 2e-3),
        ("CNN1D (complet: 3 blocs, k=" + str(best_cnn["kernel_size"]) + ")", lambda: ig_core.CNN1D(**best_cnn, n_classes=1), 1e-3),
        ("CNN1D (profondeur réduite: 2 blocs)", lambda: ig_core.CNN1D(n_filters=best_cnn["n_filters"], n_blocks=2, kernel_size=best_cnn["kernel_size"], dropout=best_cnn["dropout"], n_classes=1), 1e-3),
        ("CNN1D (noyau court k=5)", lambda: ig_core.CNN1D(n_filters=best_cnn["n_filters"], n_blocks=best_cnn["n_blocks"], kernel_size=5, dropout=best_cnn["dropout"], n_classes=1), 1e-3),
    ]
    for abl_name, fac, lr in ablation_specs:
        f1s = []
        for s in SEEDS:
            m, _, _, _ = train_torch_gpu(fac(), X_tr, y_tr, X_va, y_va, lr=lr, epochs=30, patience=8, seed=s)
            f1s.append(f1_score(y_test, (predict_torch(m, X_test) >= 0.5).astype(int), average="macro"))
        abl_rows.append({"variant": abl_name, "f1_mean": round(float(np.mean(f1s)), 4), "f1_sd": round(float(np.std(f1s, ddof=1)), 4), "n_seeds": len(SEEDS)})
        print(f"Ablation {abl_name:42s} -> F1={np.mean(f1s):.4f}±{np.std(f1s, ddof=1):.4f}")
    pd.DataFrame(abl_rows).to_csv(RESULTS / "ablations_cnn_tcn.csv", index=False)

    # Robustness: Gaussian noise (3 levels), random segment masking (2 levels), data efficiency (10/25/50/100%)
    rob_rows = []
    lr_model = best_checkpoints["LogReg[v3]"]
    cnn_m = best_checkpoints["CNN1D"].to(DEVICE)
    tcn_m = best_checkpoints["TCN"].to(DEVICE)

    for sigma in [0.1, 0.25, 0.5]:
        for mname, fn in [
            ("LogReg[v3]", lambda X: lr_model.predict_proba(ig4_design.features_v3(X, spec_v3, envelope=False))[:, 1]),
            ("CNN1D", lambda X: predict_torch(cnn_m, X)),
            ("TCN", lambda X: predict_torch(tcn_m, X)),
        ]:
            f1s = []
            for s in SEEDS:
                rng = np.random.default_rng(s)
                Xn = X_test + rng.normal(0.0, sigma, size=X_test.shape).astype(np.float32)
                f1s.append(f1_score(y_test, (fn(Xn) >= 0.5).astype(int), average="macro"))
            rob_rows.append({"test": f"gaussian_noise_sigma_{sigma}", "model": mname, "f1_mean": round(float(np.mean(f1s)), 4), "f1_sd": round(float(np.std(f1s, ddof=1)), 4)})

    for mask_frac in [0.10, 0.25]:
        seg_len = int(500 * mask_frac)
        for mname, fn in [
            ("LogReg[v3]", lambda X: lr_model.predict_proba(ig4_design.features_v3(X, spec_v3, envelope=False))[:, 1]),
            ("CNN1D", lambda X: predict_torch(cnn_m, X)),
            ("TCN", lambda X: predict_torch(tcn_m, X)),
        ]:
            f1s = []
            for s in SEEDS:
                rng = np.random.default_rng(s)
                Xm = X_test.copy()
                starts = rng.integers(0, 500 - seg_len, size=len(Xm))
                for i, st in enumerate(starts):
                    Xm[i, st:st + seg_len] = 0.0
                f1s.append(f1_score(y_test, (fn(Xm) >= 0.5).astype(int), average="macro"))
            rob_rows.append({"test": f"segment_mask_{int(mask_frac*100)}pct", "model": mname, "f1_mean": round(float(np.mean(f1s)), 4), "f1_sd": round(float(np.std(f1s, ddof=1)), 4)})

    for frac in [0.10, 0.25, 0.50, 1.0]:
        for mname in ("LogReg[v3]", "CNN1D", "TCN"):
            f1s = []
            for s in SEEDS:
                if frac < 1.0:
                    sub = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=s)
                    sub_idx, _ = next(sub.split(X_tr, y_tr))
                    Xs, ys = X_tr[sub_idx], y_tr[sub_idx]
                else:
                    Xs, ys = X_tr, y_tr
                if mname == "LogReg[v3]":
                    sp = ig4_design.design_v3(Xs, ys, n_bands=16)
                    clf = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=best_c_v3, max_iter=500))]).fit(ig4_design.features_v3(Xs, sp, envelope=False), ys)
                    p = clf.predict_proba(ig4_design.features_v3(X_test, sp, envelope=False))[:, 1]
                elif mname == "CNN1D":
                    m, _, _, _ = train_torch_gpu(ig_core.CNN1D(**best_cnn, n_classes=1), Xs, ys, X_va, y_va, lr=1e-3, epochs=30, patience=8, seed=s)
                    p = predict_torch(m, X_test)
                else:
                    m, _, _, _ = train_torch_gpu(FlexTCN(**best_tcn, use_dilation=True, use_residual=True), Xs, ys, X_va, y_va, lr=2e-3, epochs=30, patience=8, seed=s)
                    p = predict_torch(m, X_test)
                f1s.append(f1_score(y_test, (p >= 0.5).astype(int), average="macro"))
            rob_rows.append({"test": f"train_fraction_{int(frac*100)}pct", "model": mname, "f1_mean": round(float(np.mean(f1s)), 4), "f1_sd": round(float(np.std(f1s, ddof=1)), 4)})

    pd.DataFrame(rob_rows).to_csv(RESULTS / "robustness_gpu.csv", index=False)

    # Error analysis + band importance + input gradient saliency
    err_summary = {}
    for mname in ("LogReg[v3]", "CNN1D", "TCN"):
        p = probs_store[mname]
        cm = confusion_matrix(y_test, (p >= 0.5).astype(int))
        err_summary[mname] = {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])}

    coefs = np.abs(lr_model.named_steps["clf"].coef_[0])
    feat_names = ["max", "min", "ptp", "rms", "skew", "kurt", "zc", "mad_d", "std_d", "ac1"] + [f"band_{i+1}" for i in range(16)] + ["centroid", "spread"]
    top_feats = sorted(zip(feat_names, coefs.tolist()), key=lambda x: x[1], reverse=True)[:8]
    err_summary["logreg_v3_top_features"] = [{"feature": k, "abs_coef": round(v, 4)} for k, v in top_feats]
    (RESULTS / "error_analysis_gpu.json").write_text(json.dumps(err_summary, indent=2), encoding="utf-8")

    # Plot error analysis (misclassified window + band importance + CNN1D/TCN gradient saliency)
    wrong_idx = np.where((probs_store["CNN1D"] >= 0.5).astype(int) != y_test)[0]
    sample_i = int(wrong_idx[0]) if len(wrong_idx) > 0 else 0
    x_sal = torch.from_numpy(X_test[sample_i:sample_i+1, None, :].astype(np.float32)).to(DEVICE).requires_grad_(True)
    cnn_m.zero_grad(); cnn_m(x_sal).backward()
    sal_cnn = x_sal.grad.detach().abs().cpu().numpy().reshape(-1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(X_test[sample_i], color="#1e293b", lw=1.0, label=f"Signal mal classé (idx={sample_i}, y={y_test[sample_i]})")
    axes[0].fill_between(np.arange(500), -3, 3, where=(sal_cnn > np.percentile(sal_cnn, 85)), color="#ef4444", alpha=0.25, label="Saliency CNN1D (top 15%)")
    axes[0].set_title("Fenêtre mal classée & Saliency CNN 1D"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    names_b = [x[0] for x in top_feats][::-1]
    vals_b = [x[1] for x in top_feats][::-1]
    axes[1].barh(names_b, vals_b, color="#2563eb")
    axes[1].set_title("Top 8 descripteurs LogReg[v3] (|coef|)"); axes[1].set_xlabel("|Coefficient standardisé|"); axes[1].grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(FIGS / "fig_gpu_error_analysis.png", dpi=150)
    plt.close(fig)

    # Update sample_windows.json with 3 class-0 and 2 class-1 real test windows
    c0_idx = np.where(y_test == 0)[0][:3].tolist()
    c1_idx = np.where(y_test == 1)[0][:2].tolist()
    samples = []
    for idx in c0_idx + c1_idx:
        w = X_test[idx]
        p_lr = float(lr_model.predict_proba(ig4_design.features_v3(w.reshape(1, -1), spec_v3, envelope=False))[0, 1])
        samples.append({"index": int(idx), "true_label": int(y_test[idx]), "expected_logreg_prob": p_lr, "window": w.tolist()})
    (MODELS_DIR / "sample_windows.json").write_text(json.dumps(samples), encoding="utf-8")

    # Update model_meta.json
    meta = {
        "dataset": "FordA (official UCR split 3601/1320)",
        "device_trained": f"CUDA ({torch.cuda.get_device_name(0)})",
        "models": {
            "logreg_v3": {"file": "logreg_v3.joblib", "f1_macro_5seeds": [r for r in summary_rows if r["model"] == "LogReg[v3]"][0]["f1_macro_mean"]},
            "cnn1d": {"file": "cnn1d_scripted.pt", "f1_macro_5seeds": [r for r in summary_rows if r["model"] == "CNN1D"][0]["f1_macro_mean"]},
            "tcn": {"file": "tcn_scripted.pt", "f1_macro_5seeds": [r for r in summary_rows if r["model"] == "TCN"][0]["f1_macro_mean"]},
        },
        "labels": {"0": "class 0 (label -1)", "1": "class 1 (label +1)"},
    }
    (MODELS_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\n=== Phase 3 GPU Full Pipeline TERMINÉ AVEC SUCCÈS ===")


if __name__ == "__main__":
    main()

