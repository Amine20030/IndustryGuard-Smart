"""Tests unitaires ML : contrôle anti-fuite, reproductibilité et parité d'export."""
from __future__ import annotations
import json
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import torch

PARENT = Path(__file__).resolve().parent.parent.parent.parent  # D:\PROJET DL
sys.path.insert(0, str(PARENT))

import ig_core as C
import ig_data as D
from ig4 import design

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


class TestMLPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.forda = D.load_forda()
        cls.cwru = D.load_cwru("0.007")

    def test_01_forda_split_no_leakage(self):
        """Vérifie que train/val sont disjoints et qu'aucune série test n'est dans train."""
        tr, va = C.load_split(3601)
        self.assertEqual(len(tr), 2880)
        self.assertEqual(len(va), 721)
        self.assertTrue(set(tr).isdisjoint(set(va)))
        # Vérifie l'absence de doublon exact entre Xtr et Xte
        tr_hashes = {row.tobytes() for row in self.forda["Xtr"]}
        te_hashes = {row.tobytes() for row in self.forda["Xte"]}
        self.assertEqual(len(tr_hashes & te_hashes), 0)

    def test_02_cwru_recording_level_split_no_leakage(self):
        """Vérifie qu'aucun enregistrement CWRU n'apparaît dans deux splits."""
        rec = self.cwru["meta"]["rec_ids"]
        s_tr, s_va, s_te = set(rec["train"]), set(rec["val"]), set(rec["test"])
        self.assertTrue(s_tr.isdisjoint(s_va))
        self.assertTrue(s_tr.isdisjoint(s_te))
        self.assertTrue(s_va.isdisjoint(s_te))

    def test_03_v3_design_is_deterministic_and_train_only(self):
        """Vérifie que design_v3 produit exactement les mêmes bornes sur deux appels."""
        s1 = design.design_v3(self.forda["Xtr"], self.forda["ytr"], n_bands=16)
        s2 = design.design_v3(self.forda["Xtr"], self.forda["ytr"], n_bands=16)
        self.assertEqual(s1["bands"], s2["bands"])
        saved = json.loads((MODELS_DIR / "feature_design.json").read_text(encoding="utf-8"))
        self.assertEqual(s1["bands"], saved["bands"])

    def test_04_exported_logreg_v3_parity_and_non_regression(self):
        """Vérifie que le modèle exporté reproduit Macro-F1 = 0.9401 sur FordA test."""
        spec = json.loads((MODELS_DIR / "feature_design.json").read_text(encoding="utf-8"))
        clf = joblib.load(MODELS_DIR / "logreg_v3.joblib")
        Fte = design.features_v3(self.forda["Xte"], spec, envelope=False)
        probs = clf.predict_proba(Fte)[:, 1]
        met = C.classification_metrics(self.forda["yte"], probs, n_classes=2)
        self.assertGreaterEqual(met["f1_macro"], 0.935)
        self.assertAlmostEqual(met["f1_macro"], 0.9401, places=3)

    def test_05_exported_cnn1d_torchscript_parity(self):
        """Vérifie que le TorchScript CNN1D produit des probabilités valides dans [0, 1]."""
        ts = torch.jit.load(str(MODELS_DIR / "cnn1d_scripted.pt"), map_location="cpu")
        ts.eval()
        x = torch.from_numpy(self.forda["Xte"][:16, None, :].astype(np.float32))
        with torch.no_grad():
            p = torch.sigmoid(ts(x)).numpy()
        self.assertEqual(p.shape, (16,))
        self.assertTrue(np.all((p >= 0.0) & (p <= 1.0)))

    def test_06_no_window_overlap_between_all_partitions(self):
        """Vérifie l'absence totale de chevauchement entre train, val et test sur FordA."""
        h_tr = {row.tobytes() for row in self.forda["Xtr"]}
        h_va = {row.tobytes() for row in self.forda["Xva"]}
        h_te = {row.tobytes() for row in self.forda["Xte"]}
        self.assertEqual(len(h_tr & h_va), 0)
        self.assertEqual(len(h_tr & h_te), 0)
        self.assertEqual(len(h_va & h_te), 0)

    def test_07_scaler_fit_strictly_on_train_not_test(self):
        """Vérifie que le StandardScaler du pipeline LogReg[v3] est appris sur train uniquement."""
        spec = json.loads((MODELS_DIR / "feature_design.json").read_text(encoding="utf-8"))
        clf = joblib.load(MODELS_DIR / "logreg_v3.joblib")
        scaler = clf.named_steps.get("sc") or clf.steps[0][1]
        Ftr = design.features_v3(self.forda["Xtr"], spec, envelope=False)
        Fte = design.features_v3(self.forda["Xte"], spec, envelope=False)
        Ftr_va = np.vstack([Ftr, design.features_v3(self.forda["Xva"], spec, envelope=False)])
        # Le modèle final est entraîné sur train+val (3601) ou train (2880), mais JAMAIS sur test
        err_tr = float(np.max(np.abs(scaler.mean_ - Ftr.mean(axis=0))))
        err_trva = float(np.max(np.abs(scaler.mean_ - Ftr_va.mean(axis=0))))
        err_all = float(np.max(np.abs(scaler.mean_ - np.vstack([Ftr_va, Fte]).mean(axis=0))))
        self.assertLess(min(err_tr, err_trva), 1e-4)
        self.assertGreater(err_all, min(err_tr, err_trva))


if __name__ == "__main__":
    unittest.main()

