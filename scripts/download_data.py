"""Télécharge ou charge le jeu de données officiel FordA (UCR/UEA, énoncé SAI-5).

Vérifie les dimensions officielles : 3 601 séries train / 1 320 séries test, 500 points.
"""
from __future__ import annotations
from pathlib import Path
import urllib.request
import numpy as np

URLS = {
    "FordA_TRAIN.tsv": "https://raw.githubusercontent.com/hfawaz/cd-diagram/master/FordA/FordA_TRAIN.tsv",
    "FordA_TEST.tsv": "https://raw.githubusercontent.com/hfawaz/cd-diagram/master/FordA/FordA_TEST.tsv",
}

MICRO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DATA = MICRO_ROOT / "data"
PARENT_DATA = MICRO_ROOT.parent / "data"


def ensure_forda() -> tuple[Path, Path]:
    LOCAL_DATA.mkdir(parents=True, exist_ok=True)
    paths = []
    for fname, url in URLS.items():
        local_p = LOCAL_DATA / fname
        parent_p = PARENT_DATA / fname
        parent_sub = PARENT_DATA / "FordA" / fname
        if local_p.exists():
            paths.append(local_p)
        elif parent_p.exists():
            paths.append(parent_p)
        elif parent_sub.exists():
            paths.append(parent_sub)
        else:
            print(f"Téléchargement {fname} depuis {url}...")
            urllib.request.urlretrieve(url, local_p)
            paths.append(local_p)
    return paths[0], paths[1]


def load_forda():
    tr_p, te_p = ensure_forda()
    tr = np.loadtxt(tr_p)
    te = np.loadtxt(te_p)
    assert tr.shape == (3601, 501), f"Shape train inattendue: {tr.shape}"
    assert te.shape == (1320, 501), f"Shape test inattendue: {te.shape}"
    X_train, y_train = tr[:, 1:].astype(np.float32), (tr[:, 0] == 1).astype(int)
    X_test, y_test = te[:, 1:].astype(np.float32), (te[:, 0] == 1).astype(int)
    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = load_forda()
    print(f"FordA chargé avec succès : train={Xtr.shape} (pos={ytr.mean():.3f}), test={Xte.shape} (pos={yte.mean():.3f})")

