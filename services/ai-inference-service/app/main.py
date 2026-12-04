"""Microservice d'inférence IA — IndustryGuard Smart (SAI-5).

Endpoints :
  - GET  /health      : état de santé du service, device actif (CPU par défaut, AI_DEVICE=cuda en option) et modèles chargés
  - GET  /model-info  : métadonnées, métriques et checksums
  - POST /predict     : inférence sur une fenêtre de 500 points (logreg_v3, cnn1d ou tcn TorchScript)
"""
from __future__ import annotations
import json
import os
import time
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
try:
    import torch
except ImportError:  # pragma: no cover
    torch = None
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.preprocessing import extract_v3_features, z_normalize

APP_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(APP_DIR.parent.parent / "ml" / "models")))
DEFAULT_MODEL = os.environ.get("AI_MODEL_NAME", "logreg_v3")
DEFAULT_THRESHOLD = float(os.environ.get("AI_DECISION_THRESHOLD", "0.50"))
REQ_DEVICE = os.environ.get("AI_DEVICE", "cpu").lower()
ACTIVE_DEVICE = (
    torch.device("cuda" if (REQ_DEVICE == "cuda" and torch.cuda.is_available()) else "cpu")
    if torch is not None else "cpu"
)

app = FastAPI(
    title="IndustryGuard Smart — AI Inference Service",
    description="Inférence temps réel sur séries temporelles industrielles (LogReg[v3], 1D CNN & TCN TorchScript).",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE: dict = {
    "loaded": False,
    "logreg": None,
    "cnn1d": None,
    "tcn": None,
    "spec": None,
    "meta": {},
    "device": str(ACTIVE_DEVICE),
}


class PredictRequest(BaseModel):
    window: list[float] = Field(..., min_length=500, max_length=500, description="Fenêtre capteur de 500 échantillons")
    model: Optional[Literal["logreg_v3", "cnn1d", "tcn"]] = Field(default=None, description="Modèle à utiliser (défaut: logreg_v3)")
    threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Seuil de décision")


class PredictResponse(BaseModel):
    model_name: str
    predicted_class: int
    label: str
    score: float
    threshold: float
    alert_triggered: bool
    latency_ms: float


def load_models(force_reload: bool = False) -> None:
    global ACTIVE_DEVICE
    if STATE["loaded"] and not force_reload:
        return
    req_dev = os.environ.get("AI_DEVICE", "cpu").lower()
    ACTIVE_DEVICE = (
        torch.device("cuda" if (req_dev == "cuda" and torch.cuda.is_available()) else "cpu")
        if torch is not None else "cpu"
    )
    STATE["device"] = str(ACTIVE_DEVICE)

    spec_path = MODELS_DIR / "feature_design.json"
    lr_path = MODELS_DIR / "logreg_v3.joblib"
    cnn_path = MODELS_DIR / "cnn1d_scripted.pt"
    tcn_path = MODELS_DIR / "tcn_scripted.pt"
    meta_path = MODELS_DIR / "model_meta.json"

    if not spec_path.exists() or not lr_path.exists():
        raise FileNotFoundError(f"Modèles introuvables dans {MODELS_DIR}.")

    STATE["spec"] = json.loads(spec_path.read_text(encoding="utf-8"))
    STATE["logreg"] = joblib.load(lr_path)
    if torch is not None and cnn_path.exists():
        cnn = torch.jit.load(str(cnn_path), map_location=ACTIVE_DEVICE)
        cnn.eval()
        STATE["cnn1d"] = cnn
    if torch is not None and tcn_path.exists():
        tcn = torch.jit.load(str(tcn_path), map_location=ACTIVE_DEVICE)
        tcn.eval()
        STATE["tcn"] = tcn
    if meta_path.exists():
        STATE["meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
    STATE["loaded"] = True


@app.on_event("startup")
def _on_startup() -> None:
    load_models()


@app.get("/health")
def health() -> dict:
    load_models()
    return {
        "status": "UP",
        "device": STATE["device"],
        "models_loaded": {
            "logreg_v3": STATE["logreg"] is not None,
            "cnn1d": STATE["cnn1d"] is not None,
            "tcn": STATE["tcn"] is not None,
        },
        "default_model": DEFAULT_MODEL,
    }


@app.get("/model-info")
def model_info() -> dict:
    load_models()
    return STATE["meta"]


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    load_models()
    model_name = req.model or DEFAULT_MODEL
    thr = DEFAULT_THRESHOLD if req.threshold is None else req.threshold
    arr = np.asarray(req.window, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise HTTPException(status_code=422, detail="La fenêtre contient des valeurs NaN ou infinies.")

    t0 = time.perf_counter()
    if model_name == "logreg_v3":
        feats = extract_v3_features(arr, STATE["spec"])
        prob1 = float(STATE["logreg"].predict_proba(feats)[0, 1])
    elif model_name in ("cnn1d", "tcn"):
        net = STATE[model_name]
        if net is None:
            raise HTTPException(status_code=503, detail=f"Modèle {model_name} non chargé.")
        xn = z_normalize(arr).astype(np.float32)
        tensor = torch.from_numpy(xn[:, None, :]).to(ACTIVE_DEVICE)
        with torch.no_grad():
            if ACTIVE_DEVICE.type == "cuda":
                torch.cuda.synchronize()
            prob1 = float(torch.sigmoid(net(tensor)).reshape(-1)[0].item())
            if ACTIVE_DEVICE.type == "cuda":
                torch.cuda.synchronize()
    else:
        raise HTTPException(status_code=400, detail=f"Modèle inconnu: {model_name}")

    latency_ms = (time.perf_counter() - t0) * 1000.0
    pred_cls = 1 if prob1 >= thr else 0
    labels = STATE["meta"].get("labels", {"0": "class 0 (label -1)", "1": "class 1 (label +1)"})
    return PredictResponse(
        model_name=model_name,
        predicted_class=pred_cls,
        label=labels.get(str(pred_cls), str(pred_cls)),
        score=round(prob1, 6),
        threshold=thr,
        alert_triggered=(pred_cls == 1),
        latency_ms=round(latency_ms, 3),
    )
