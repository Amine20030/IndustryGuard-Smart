"""Prétraitement identique à l'entraînement (v3 spectral + z-normalisation).

Garantit une parité bit-à-bit entre ml/export_model.py et l'API FastAPI.
"""
from __future__ import annotations
import numpy as np
from scipy.stats import skew, kurtosis


def z_normalize(window: np.ndarray) -> np.ndarray:
    x = np.asarray(window, dtype=np.float64).reshape(1, -1)
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-8)


def extract_v3_features(window: np.ndarray, spec: dict) -> np.ndarray:
    """Calcule les 28 descripteurs v3 (10 temps + 16 bandes FFT + centroïde + spread)."""
    X = np.asarray(window, dtype=np.float64).reshape(1, -1)
    d = np.diff(X, axis=1)
    xc = X - X.mean(axis=1, keepdims=True)
    ac1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / ((xc ** 2).sum(axis=1) + 1e-12)
    zc = (np.diff(np.signbit(X).astype(np.int8), axis=1) != 0).sum(axis=1)
    time_feats = [
        X.max(axis=1), X.min(axis=1), X.max(axis=1) - X.min(axis=1),
        np.sqrt((X ** 2).mean(axis=1)), skew(X, axis=1), kurtosis(X, axis=1),
        zc, np.abs(d).mean(axis=1), d.std(axis=1), ac1,
    ]
    S = np.abs(np.fft.rfft(X, axis=1))
    total = (S ** 2).sum(axis=1, keepdims=True) + 1e-12
    cols = []
    for lo, hi in spec["bands"]:
        e = (S[:, lo:hi] ** 2).sum(axis=1, keepdims=True)
        cols.append(np.log1p(16 * e / total))
    B = np.concatenate(cols, axis=1)
    freqs = np.arange(S.shape[1])
    tot = S.sum(axis=1) + 1e-12
    cen = (S * freqs).sum(axis=1) / tot
    spr = np.sqrt((S * (freqs[None, :] - cen[:, None]) ** 2).sum(axis=1) / tot)
    return np.column_stack(time_feats + [B, cen, spr]).astype(np.float32)
