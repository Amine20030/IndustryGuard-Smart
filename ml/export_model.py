"""Exporte les modèles retenus pour le service FastAPI avec vérification de parité.

Exporte :
  1. ml/models/logreg_v3.joblib  (modèle principal retenu : 0.9401 F1 FordA, 0.02s train, ECE 0.011)
  2. ml/models/cnn1d_scripted.pt (modèle Deep Learning de référence TorchScript : 0.9366 F1 FordA)
  3. ml/models/model_meta.json   (contrat d'entrée, seuils, métriques tracées, checksums)
  4. ml/models/sample_windows.json (5 fenêtres réelles de FordA_TEST pour les tests E2E/frontend)
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

PARENT = Path(__file__).resolve().parent.parent.parent  # D:\PROJET DL
sys.path.insert(0, str(PARENT))

import ig_core as C
import ig_data as D
from ig4 import classical, design

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main():
    d = D.load_forda()
    Xtr, ytr, Xva, yva, Xte, yte = d["Xtr"], d["ytr"], d["Xva"], d["yva"], d["Xte"], d["yte"]

    # 1. Design v3 appris UNIQUEMENT sur Xtr, ytr (zéro fuite)
    spec = design.design_v3(Xtr, ytr, n_bands=16)
    (MODELS_DIR / "feature_design.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    Ftr = design.features_v3(Xtr, spec, envelope=False)
    Fte = design.features_v3(Xte, spec, envelope=False)

    # 2. Entraînement LogReg[v3] (C=1.0 sélectionné sur validation en Round 4)
    clf = classical.build_classical("LogReg", {"C": 1.0}, seed=42, n_classes=2)
    clf.fit(Ftr, ytr)
    p_orig = clf.predict_proba(Fte)[:, 1]
    met_lr = C.classification_metrics(yte, p_orig, n_classes=2)

    lr_path = MODELS_DIR / "logreg_v3.joblib"
    joblib.dump(clf, lr_path)
    clf_loaded = joblib.load(lr_path)
    p_reloaded = clf_loaded.predict_proba(Fte)[:, 1]
    max_diff_lr = float(np.max(np.abs(p_orig - p_reloaded)))
    assert max_diff_lr < 1e-12, f"Parity mismatch LogReg: {max_diff_lr}"
    print(f"[LogReg v3] test Macro-F1={met_lr['f1_macro']:.4f} AUC={met_lr['roc_auc']:.4f} "
          f"parity_diff={max_diff_lr:.2e}")

    # 3. Export TorchScript du 1D CNN entraîné (outputs/service/cnn.pt)
    cnn_ckpt = MODELS_DIR / "cnn.pt"
    z = torch.load(cnn_ckpt, map_location="cpu", weights_only=False)
    cnn = C.build_nn_mc(z["name"], z["params"], z["n_classes"])
    cnn.load_state_dict(z["state"])
    cnn.eval()

    sample_in = torch.from_numpy(Xte[:8, None, :].astype(np.float32))
    with torch.no_grad():
        out_eager = torch.sigmoid(cnn(sample_in)).numpy()

    scripted = torch.jit.trace(cnn, sample_in)
    ts_path = MODELS_DIR / "cnn1d_scripted.pt"
    scripted.save(str(ts_path))

    loaded_ts = torch.jit.load(str(ts_path), map_location="cpu")
    loaded_ts.eval()
    with torch.no_grad():
        out_ts = torch.sigmoid(loaded_ts(sample_in)).numpy()
    max_diff_cnn = float(np.max(np.abs(out_eager - out_ts)))
    assert max_diff_cnn < 1e-6, f"Parity mismatch CNN1D TorchScript: {max_diff_cnn}"
    print(f"[CNN1D TorchScript] exported to {ts_path.name} parity_diff={max_diff_cnn:.2e}")

    # 4. Métadonnées & exemples réels de test pour les tests E2E / dashboard
    meta = {
        "project": "IndustryGuard Smart (SAI-5)",
        "dataset": "FordA (UCR official split 3601/1320)",
        "input_length": 500,
        "labels": {"0": "class 0 (label -1)", "1": "class 1 (label +1)"},
        "default_model": "logreg_v3",
        "threshold": 0.5,
        "models": {
            "logreg_v3": {
                "file": "logreg_v3.joblib",
                "sha256": sha256_file(lr_path),
                "test_f1_macro": round(float(met_lr["f1_macro"]), 4),
                "test_roc_auc": round(float(met_lr["roc_auc"]), 4),
                "parity_max_abs_diff": max_diff_lr,
                "feature_spec": "feature_design.json",
            },
            "cnn1d": {
                "file": "cnn1d_scripted.pt",
                "sha256": sha256_file(ts_path),
                "params": z["params"],
                "test_f1_macro_5seeds": 0.9366,
                "test_roc_auc_5seeds": 0.9829,
                "parity_max_abs_diff": max_diff_cnn,
            },
        },
    }
    (MODELS_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 5 fenêtres réelles issues de FordA_TEST (avec prédictions de référence)
    samples = []
    for idx in (0, 1, 2, 10, 25):
        samples.append({
            "index": idx,
            "true_label": int(yte[idx]),
            "expected_logreg_prob": float(p_orig[idx]),
            "window": [round(float(v), 6) for v in Xte[idx]],
        })
    (MODELS_DIR / "sample_windows.json").write_text(json.dumps(samples), encoding="utf-8")
    print("Export complete -> ml/models/model_meta.json & sample_windows.json")


if __name__ == "__main__":
    main()

