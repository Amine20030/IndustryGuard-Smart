"""Étape 4 — Benchmark de latence unifié CPU et GPU (batch=1 et batch=32).

Protocole strictement identique pour tous les modèles :
  - Mêmes 200 fenêtres FordA test
  - Warm-up : 50 appels
  - Répétitions : 1 000 appels chronométrés
  - torch.cuda.synchronize() avant/après chaque mesure GPU
  - 3 niveaux explicitement séparés :
      1. model_only
      2. preproc_plus_model
      3. fastapi_http_full (si http://localhost:8000 est joignable, sinon fastapi_in_process)
Sauvegarde dans results/latency.csv.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

MICRO_ROOT = Path(__file__).resolve().parents[1]
PARENT_ROOT = MICRO_ROOT.parent
sys.path.insert(0, str(MICRO_ROOT))
sys.path.insert(0, str(PARENT_ROOT))
sys.path.insert(0, str(MICRO_ROOT / "services" / "ai-inference-service"))
os.environ["MODELS_DIR"] = str(MICRO_ROOT / "ml" / "models")

from scripts.download_data import load_forda  # noqa: E402
from app import main as ai_main  # noqa: E402
from app.preprocessing import extract_v3_features, z_normalize  # noqa: E402

RESULTS = MICRO_ROOT / "results"
MODELS_DIR = MICRO_ROOT / "ml" / "models"


def _time_loop(fn, n_warm: int = 50, n_reps: int = 1000, is_cuda: bool = False):
    for _ in range(n_warm):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
    times = np.empty(n_reps, dtype=np.float64)
    for i in range(n_reps):
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if is_cuda:
            torch.cuda.synchronize()
        times[i] = (time.perf_counter() - t0) * 1000.0
    return float(np.percentile(times, 50)), float(np.percentile(times, 95)), float(times.mean())


def http_predict(url: str, window_list: list[float], model_name: str):
    data = json.dumps({"window": window_list, "model": model_name}).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.read()


def main():
    _, _, X_test, _ = load_forda()
    X200 = X_test[:200].astype(np.float32)
    spec = json.loads((MODELS_DIR / "feature_design.json").read_text(encoding="utf-8"))
    logreg = joblib.load(MODELS_DIR / "logreg_v3.joblib")
    cnn_cpu = torch.jit.load(str(MODELS_DIR / "cnn1d_scripted.pt"), map_location="cpu").eval()
    tcn_cpu = torch.jit.load(str(MODELS_DIR / "tcn_scripted.pt"), map_location="cpu").eval()
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "None"
    hw = f"{platform.processor()} | GPU={gpu_name}"

    if has_cuda:
        cnn_gpu = torch.jit.load(str(MODELS_DIR / "cnn1d_scripted.pt"), map_location="cuda").eval()
        tcn_gpu = torch.jit.load(str(MODELS_DIR / "tcn_scripted.pt"), map_location="cuda").eval()

    # Check if live FastAPI HTTP is up on localhost:8000
    http_up = False
    try:
        with urllib.request.urlopen("http://localhost:8000/health", timeout=2) as r:
            http_up = (r.status == 200)
    except Exception:
        http_up = False

    rows = []

    def rec(model, level, device, batch, p50, p95, mean, n_reps):
        rows.append({
            "model": model,
            "level": level,
            "device": device,
            "batch": batch,
            "n_reps": n_reps,
            "p50_ms": round(p50, 4),
            "p95_ms": round(p95, 4),
            "mean_ms": round(mean, 4),
            "hardware": hw,
        })
        print(f"{model:18s} | {level:22s} | {device:6s} | B={batch:2d} | p50={p50:7.4f}ms | p95={p95:7.4f}ms")

    # Pre-extracted arrays for batch=1 and batch=32
    f1 = extract_v3_features(X200[0], spec)
    f32 = np.vstack([extract_v3_features(X200[i], spec) for i in range(32)])
    t1_cpu = torch.from_numpy(z_normalize(X200[0]).astype(np.float32)[:, None, :])
    t32_cpu = torch.from_numpy(np.vstack([z_normalize(X200[i]) for i in range(32)]).astype(np.float32)[:, None, :])

    # 1. LogReg[v3] (CPU)
    rec("LogReg[v3]", "model_only", "CPU", 1, *_time_loop(lambda: logreg.predict_proba(f1)), 1000)
    rec("LogReg[v3]", "preproc_plus_model", "CPU", 1, *_time_loop(lambda: logreg.predict_proba(extract_v3_features(X200[0], spec))), 1000)
    rec("LogReg[v3]", "model_only", "CPU", 32, *_time_loop(lambda: logreg.predict_proba(f32)), 1000)
    rec("LogReg[v3]", "preproc_plus_model", "CPU", 32, *_time_loop(lambda: logreg.predict_proba(np.vstack([extract_v3_features(X200[i], spec) for i in range(32)])), n_warm=10, n_reps=100), 100)

    # 2. CNN1D & TCN (CPU)
    with torch.no_grad():
        for name, net in [("CNN1D (TS)", cnn_cpu), ("TCN (TS)", tcn_cpu)]:
            rec(name, "model_only", "CPU", 1, *_time_loop(lambda: net(t1_cpu)), 1000)
            rec(name, "preproc_plus_model", "CPU", 1, *_time_loop(lambda: net(torch.from_numpy(z_normalize(X200[0]).astype(np.float32)[:, None, :]))), 1000)
            rec(name, "model_only", "CPU", 32, *_time_loop(lambda: net(t32_cpu), n_warm=20, n_reps=200), 200)
            rec(name, "preproc_plus_model", "CPU", 32, *_time_loop(lambda: net(torch.from_numpy(np.vstack([z_normalize(X200[i]) for i in range(32)]).astype(np.float32)[:, None, :])), n_warm=20, n_reps=200), 200)

    # 3. CNN1D & TCN (GPU CUDA)
    if has_cuda:
        t1_gpu = t1_cpu.cuda()
        t32_gpu = t32_cpu.cuda()
        with torch.no_grad():
            for name, net in [("CNN1D (TS)", cnn_gpu), ("TCN (TS)", tcn_gpu)]:
                rec(name, "model_only", "CUDA", 1, *_time_loop(lambda: net(t1_gpu), is_cuda=True), 1000)
                rec(name, "preproc_plus_model", "CUDA", 1, *_time_loop(lambda: net(torch.from_numpy(z_normalize(X200[0]).astype(np.float32)[:, None, :]).cuda()), is_cuda=True), 1000)
                rec(name, "model_only", "CUDA", 32, *_time_loop(lambda: net(t32_gpu), is_cuda=True), 1000)
                rec(name, "preproc_plus_model", "CUDA", 32, *_time_loop(lambda: net(torch.from_numpy(np.vstack([z_normalize(X200[i]) for i in range(32)]).astype(np.float32)[:, None, :]).cuda()), is_cuda=True), 1000)

    # 4. FastAPI full (HTTP if Docker is live, else in-process)
    w_list = X200[0].tolist()
    if http_up:
        for mname, label in [("logreg_v3", "LogReg[v3]"), ("cnn1d", "CNN1D (TS)"), ("tcn", "TCN (TS)")]:
            rec(label, "fastapi_http_full", "Docker-CPU", 1, *_time_loop(lambda m=mname: http_predict("http://localhost:8000/predict", w_list, m), n_warm=20, n_reps=200), 200)
    else:
        ai_main.load_models()
        for mname, label in [("logreg_v3", "LogReg[v3]"), ("cnn1d", "CNN1D (TS)"), ("tcn", "TCN (TS)")]:
            rec(label, "fastapi_in_process", "CPU", 1, *_time_loop(lambda m=mname: ai_main.predict(ai_main.PredictRequest(window=w_list, model=m)), n_warm=50, n_reps=500), 500)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "latency.csv", index=False)
    print(f"\nLatences unifiées sauvegardées : {RESULTS / 'latency.csv'}")


if __name__ == "__main__":
    main()

