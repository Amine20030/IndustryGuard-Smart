"""Audit complet d'équité et de validité des mesures (Tâche 6).

Produit 3 artefacts traçables dans results/ :
1. results/latency.csv : benchmark unifié sur la MÊME machine (CPU), MÊMES 50 fenêtres
   FordA test, 10 warmups + 50 mesures, batch=1, en distinguant explicitement :
   - model_only_ms (inférence seule)
   - end_to_end_ms (prétraitement + inférence)
   - fastapi_in_process_ms (validation Pydantic + prétraitement + inférence)
2. results/gru_lstm_diagnostic.csv : diagnostic contrôlé des RNN (GRU / LSTM) sur
   la même partition FordA (splits_final.npz), testant 2 corrections raisonnables
   face au réglage Round-4 (décimation x5 + last-step pooling).
3. results/stats_audit.json : vérification chiffrée de toutes les affirmations
   statistiques (TOST, gain v1->v3, ratios temps d'entraînement/inférence,
   receptive field et nombre de paramètres CNN1D vs TCN).
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MICRO_ROOT = Path(__file__).resolve().parents[1]
PARENT_ROOT = MICRO_ROOT.parent
sys.path.insert(0, str(PARENT_ROOT))
sys.path.insert(0, str(MICRO_ROOT / "services" / "ai-inference-service"))
os.environ["MODELS_DIR"] = str(MICRO_ROOT / "ml" / "models")

import ig_core  # noqa: E402
import ig_data  # noqa: E402
from ig4 import deep as ig4_deep, design as ig4_design  # noqa: E402
from app import main as ai_main  # noqa: E402
from app.preprocessing import extract_v3_features, z_normalize  # noqa: E402


def _pct(times_ms: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95)), float(arr.mean())


def _time_fn(fn, windows, n_warm: int = 10) -> tuple[float, float, float]:
    for i in range(n_warm):
        fn(windows[i % len(windows)])
    times = []
    for w in windows:
        t0 = time.perf_counter()
        fn(w)
        times.append((time.perf_counter() - t0) * 1000.0)
    return _pct(times)


def run_unified_latency(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, spec: dict):
    torch.set_num_threads(4)
    windows = X_test[:50].astype(np.float32)

    # Load production artifacts
    logreg_v3 = joblib.load(MICRO_ROOT / "ml" / "models" / "logreg_v3.joblib")
    cnn_scripted = torch.jit.load(str(MICRO_ROOT / "ml" / "models" / "cnn1d_scripted.pt"), map_location="cpu")
    cnn_scripted.eval()
    ai_main.load_models()

    # Fit lightweight classical models on FordA train (same split) for apples-to-apples timing
    F_tr_v1 = np.column_stack(ig4_design.time_block(X_train)).astype(np.float32)
    F_tr_v3 = ig4_design.features_v3(X_train, spec)
    logreg_v1 = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=10.0, max_iter=500))]).fit(F_tr_v1, y_train)
    rf_v3 = RandomForestClassifier(n_estimators=300, min_samples_leaf=1, random_state=42, n_jobs=1).fit(F_tr_v3, y_train)

    # Instantiate exact Round-4 best_configs architectures for CNN1D, TCN, GRU, LSTM
    best_cfg = json.loads((PARENT_ROOT / "outputs" / "FordA" / "round4" / "best_configs.json").read_text(encoding="utf-8"))
    cnn_cfg = best_cfg["CNN1D"][0]
    tcn_cfg = best_cfg["TCN"][0]
    gru_cfg = best_cfg["GRU"][0]
    lstm_cfg = best_cfg["LSTM"][0]

    cnn_pt = ig_core.CNN1D(
        n_filters=cnn_cfg["n_filters"], n_blocks=cnn_cfg["n_blocks"],
        kernel_size=cnn_cfg["kernel_size"], dropout=cnn_cfg["dropout"], n_classes=1
    ).eval()
    tcn_pt = ig_core.TCN(
        n_channels=tcn_cfg["n_channels"], n_levels=tcn_cfg["n_levels"],
        kernel_size=tcn_cfg["kernel_size"], dropout=tcn_cfg["dropout"],
        pooling=tcn_cfg["pooling"], n_classes=1
    ).eval()
    gru_pt = ig4_deep.GRU1D(hidden=gru_cfg["hidden"], layers=gru_cfg["layers"], dropout=gru_cfg["dropout"]).eval()
    lstm_pt = ig4_deep.LSTM1D(hidden=lstm_cfg["hidden"], layers=lstm_cfg["layers"], dropout=lstm_cfg["dropout"]).eval()

    def n_params_torch(m): return int(sum(p.numel() for p in m.parameters()))

    rows = []
    precomp_v1 = [np.column_stack(ig4_design.time_block(w.reshape(1, -1))).astype(np.float32) for w in windows]
    precomp_v3 = [extract_v3_features(w, spec) for w in windows]
    precomp_t = [torch.from_numpy(z_normalize(w).astype(np.float32)[:, None, :]) for w in windows]
    precomp_t_d5 = [t[:, :, ::5] for t in precomp_t]

    def add_row(model, scope, p50, p95, mean, n_params):
        rows.append({
            "model": model,
            "scope": scope,
            "device": "CPU (CUDA=False)",
            "batch": 1,
            "n_windows": len(windows),
            "p50_ms": round(p50, 4),
            "p95_ms": round(p95, 4),
            "mean_ms": round(mean, 4),
            "n_params": n_params,
        })

    # 1. LogReg[v1]
    add_row("LogReg[v1]", "model_only", *_time_fn(lambda x: logreg_v1.predict_proba(x), precomp_v1), 11)
    add_row("LogReg[v1]", "end_to_end_preproc+model", *_time_fn(lambda w: logreg_v1.predict_proba(np.column_stack(ig4_design.time_block(w.reshape(1, -1))).astype(np.float32)), windows), 11)

    # 2. LogReg[v3]
    add_row("LogReg[v3]", "model_only", *_time_fn(lambda x: logreg_v3.predict_proba(x), precomp_v3), 29)
    add_row("LogReg[v3]", "end_to_end_preproc+model", *_time_fn(lambda w: logreg_v3.predict_proba(extract_v3_features(w, spec)), windows), 29)
    add_row("LogReg[v3]", "fastapi_in_process_full", *_time_fn(lambda w: ai_main.predict(ai_main.PredictRequest(window=w.tolist(), model="logreg_v3")), windows), 29)

    # 3. RF[v3]
    add_row("RF[v3]", "model_only", *_time_fn(lambda x: rf_v3.predict_proba(x), precomp_v3), 300)
    add_row("RF[v3]", "end_to_end_preproc+model", *_time_fn(lambda w: rf_v3.predict_proba(extract_v3_features(w, spec)), windows), 300)

    # 4. CNN1D (PyTorch eager + TorchScript + FastAPI)
    with torch.no_grad():
        add_row("CNN1D (PyTorch)", "model_only", *_time_fn(lambda t: cnn_pt(t), precomp_t), n_params_torch(cnn_pt))
        add_row("CNN1D (PyTorch)", "end_to_end_preproc+model", *_time_fn(lambda w: cnn_pt(torch.from_numpy(z_normalize(w).astype(np.float32)[:, None, :])), windows), n_params_torch(cnn_pt))
        add_row("CNN1D (TorchScript)", "model_only", *_time_fn(lambda t: cnn_scripted(t), precomp_t), n_params_torch(cnn_pt))
        add_row("CNN1D (TorchScript)", "fastapi_in_process_full", *_time_fn(lambda w: ai_main.predict(ai_main.PredictRequest(window=w.tolist(), model="cnn1d")), windows), n_params_torch(cnn_pt))

        # 5. TCN
        add_row("TCN", "model_only", *_time_fn(lambda t: tcn_pt(t), precomp_t), n_params_torch(tcn_pt))
        add_row("TCN", "end_to_end_preproc+model", *_time_fn(lambda w: tcn_pt(torch.from_numpy(z_normalize(w).astype(np.float32)[:, None, :])), windows), n_params_torch(tcn_pt))

        # 6. GRU & LSTM (decim x5 as in Round-4)
        add_row("GRU (decim x5)", "model_only", *_time_fn(lambda t: gru_pt(t), precomp_t_d5), n_params_torch(gru_pt))
        add_row("LSTM (decim x5)", "model_only", *_time_fn(lambda t: lstm_pt(t), precomp_t_d5), n_params_torch(lstm_pt))

    df = pd.DataFrame(rows)
    df.to_csv(MICRO_ROOT / "results" / "latency.csv", index=False)
    return df, n_params_torch(cnn_pt), n_params_torch(tcn_pt), cnn_cfg, tcn_cfg


class ImprovedRNN(nn.Module):
    """Correction diagnostique : Conv1D stem (stride=4, anti-aliasing) + BiRNN + mean-pooling."""
    def __init__(self, cell: str = "GRU", hidden: int = 64, use_stem: bool = True):
        super().__init__()
        self.use_stem = use_stem
        if use_stem:
            self.stem = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=7, stride=4, padding=3),
                nn.BatchNorm1d(32),
                nn.ReLU(),
            )
            in_dim = 32
        else:
            self.stem = nn.Identity()
            in_dim = 1
        rnn_cls = nn.GRU if cell == "GRU" else nn.LSTM
        self.rnn = rnn_cls(in_dim, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, x):
        h = self.stem(x)  # [B, C, L']
        out, _ = self.rnn(h.transpose(1, 2))
        pooled = out.mean(dim=1)  # mean pooling au lieu de h[:, -1]
        return self.head(pooled).squeeze(-1)


def train_eval_diag(model: nn.Module, Xtr, ytr, Xva, yva, Xte, yte, lr=3e-3, epochs=12, decim=1, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_x = torch.from_numpy(Xtr[:, None, ::decim].astype(np.float32))
    tr_y = torch.from_numpy(ytr.astype(np.float32))
    va_x = torch.from_numpy(Xva[:, None, ::decim].astype(np.float32))
    te_x = torch.from_numpy(Xte[:, None, ::decim].astype(np.float32))

    ds = torch.utils.data.TensorDataset(tr_x, tr_y)
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    best_va_f1 = -1.0
    best_state = None
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for bx, by in dl:
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            va_p = torch.sigmoid(model(va_x)).numpy()
            va_f1 = f1_score(yva, (va_p >= 0.5).astype(int), average="macro")
            if va_f1 > best_va_f1:
                best_va_f1 = va_f1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    train_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_p = torch.sigmoid(model(te_x)).numpy()
    te_f1 = f1_score(yte, (te_p >= 0.5).astype(int), average="macro")
    te_auc = roc_auc_score(yte, te_p)
    return float(best_va_f1), float(te_f1), float(te_auc), round(train_s, 2)


def run_rnn_diagnostic(X_tr, y_tr, X_va, y_va, X_te, y_te):
    results = []
    # Fix 1: BiGRU / BiLSTM + mean pooling + grad_clip + lr=3e-3, decim=2 (250 pts)
    for cell in ("GRU", "LSTM"):
        m1 = ImprovedRNN(cell=cell, hidden=48, use_stem=False)
        va_f1, te_f1, te_auc, ts = train_eval_diag(m1, X_tr, y_tr, X_va, y_va, X_te, y_te, lr=3e-3, epochs=12, decim=2, seed=42)
        results.append({
            "model": f"Bi{cell} (Fix 1: mean-pool, decim x2, lr=3e-3, clip=1.0)",
            "val_macro_f1": round(va_f1, 4),
            "test_macro_f1": round(te_f1, 4),
            "test_auc": round(te_auc, 4),
            "train_s": ts,
            "seed": 42,
            "status": "bonus_diagnostic",
        })
        # Fix 2: Conv1D stem (stride=4) + BiRNN + mean pooling + lr=1e-3
        m2 = ImprovedRNN(cell=cell, hidden=48, use_stem=True)
        va_f1, te_f1, te_auc, ts = train_eval_diag(m2, X_tr, y_tr, X_va, y_va, X_te, y_te, lr=1e-3, epochs=12, decim=1, seed=42)
        results.append({
            "model": f"ConvStem+Bi{cell} (Fix 2: conv stride=4, mean-pool, lr=1e-3)",
            "val_macro_f1": round(va_f1, 4),
            "test_macro_f1": round(te_f1, 4),
            "test_auc": round(te_auc, 4),
            "train_s": ts,
            "seed": 42,
            "status": "bonus_diagnostic",
        })
    df = pd.DataFrame(results)
    df.to_csv(MICRO_ROOT / "results" / "gru_lstm_diagnostic.csv", index=False)
    return df


def main():
    d = ig_data.load_forda()
    X_tr, y_tr, X_va, y_va, X_test, y_test = d["Xtr"], d["ytr"], d["Xva"], d["yva"], d["Xte"], d["yte"]
    spec = json.loads((MICRO_ROOT / "ml" / "models" / "feature_design.json").read_text(encoding="utf-8"))

    print("=== 1. Unified Latency Benchmark (CPU, batch=1, 50 FordA windows) ===")
    lat_df, cnn_params, tcn_params, cnn_cfg, tcn_cfg = run_unified_latency(X_tr, y_tr, X_test, spec)
    print(lat_df.to_string(index=False))

    print("\n=== 2. GRU/LSTM Diagnostic (same FordA split, seed=42) ===")
    rnn_df = run_rnn_diagnostic(X_tr, y_tr, X_va, y_va, X_test, y_test)
    print(rnn_df.to_string(index=False))

    # 3. Statistical & structural audit
    forda_ft = pd.read_csv(PARENT_ROOT / "outputs" / "FordA" / "round4" / "final_table.csv").set_index("model")
    tost_df = pd.read_csv(PARENT_ROOT / "outputs" / "FordA" / "round4" / "tost.csv")

    cnn_rf = 1 + cnn_cfg["n_blocks"] * (cnn_cfg["kernel_size"] - 1)
    tcn_rf = 1 + 2 * (tcn_cfg["kernel_size"] - 1) * (2 ** tcn_cfg["n_levels"] - 1)

    v1_f1 = float(forda_ft.loc["LogReg[v1]", "f1_mean"])
    v3_f1 = float(forda_ft.loc["LogReg[v3]", "f1_mean"])
    lr_train_s = float(forda_ft.loc["LogReg[v3]", "train_s"])
    cnn_train_s = float(forda_ft.loc["CNN1D", "train_s"])
    tcn_train_s = float(forda_ft.loc["TCN", "train_s"])

    lat_idx = lat_df.set_index(["model", "scope"])
    lr_e2e_p50 = float(lat_idx.loc[("LogReg[v3]", "end_to_end_preproc+model"), "p50_ms"])
    cnn_e2e_p50 = float(lat_idx.loc[("CNN1D (PyTorch)", "end_to_end_preproc+model"), "p50_ms"])
    tcn_e2e_p50 = float(lat_idx.loc[("TCN", "end_to_end_preproc+model"), "p50_ms"])

    audit = {
        "machine": platform.processor(),
        "cuda_available": torch.cuda.is_available(),
        "v1_to_v3_gain_macro_f1_points": round((v3_f1 - v1_f1) * 100.0, 2),
        "logreg_v1_f1": round(v1_f1, 4),
        "logreg_v3_f1": round(v3_f1, 4),
        "cnn1d_vs_tcn": {
            "cnn1d_f1": round(float(forda_ft.loc["CNN1D", "f1_mean"]), 4),
            "cnn1d_sd": round(float(forda_ft.loc["CNN1D", "f1_sd"]), 4),
            "tcn_f1": round(float(forda_ft.loc["TCN", "f1_mean"]), 4),
            "tcn_sd": round(float(forda_ft.loc["TCN", "f1_sd"]), 4),
            "cnn1d_params": cnn_params,
            "tcn_params": tcn_params,
            "cnn1d_receptive_field": cnn_rf,
            "tcn_receptive_field": tcn_rf,
            "cnn1d_train_s": round(cnn_train_s, 2),
            "tcn_train_s": round(tcn_train_s, 2),
        },
        "compute_ratios": {
            "train_time_cnn_over_logreg_v3": round(cnn_train_s / lr_train_s, 1),
            "train_time_tcn_over_logreg_v3": round(tcn_train_s / lr_train_s, 1),
            "infer_p50_tcn_over_logreg_v3_e2e": round(tcn_e2e_p50 / lr_e2e_p50, 2),
            "infer_p50_cnn_over_logreg_v3_e2e": round(cnn_e2e_p50 / lr_e2e_p50, 2),
        },
        "tost_forda": tost_df.to_dict(orient="records"),
    }
    (MICRO_ROOT / "results" / "stats_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("\n=== 3. Stats & Structural Audit ===")
    print(json.dumps({k: v for k, v in audit.items() if k != "tost_forda"}, indent=2))


if __name__ == "__main__":
    main()
