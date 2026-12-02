"""API REST con FastAPI para servir el modelo de alerta temprana de ludopatía."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.features import EARLY_FEATURE_COLUMNS, compute_single_user_early_features
from src.schemas import (
    EarlyBettingInput,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    RawBetsInput,
)

MODEL_PATH = Path(os.getenv("RISK_MODEL_PATH", "models/risk_model.joblib"))
METADATA_PATH = Path(os.getenv("RISK_METADATA_PATH", "models/model_metadata.json"))

app_state: dict[str, Any] = {"bundle": None, "metadata": None}


def load_artifacts() -> None:
    """Carga el modelo serializado y sus metadatos en memoria."""
    if MODEL_PATH.exists():
        app_state["bundle"] = joblib.load(MODEL_PATH)
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            app_state["metadata"] = json.load(f)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifacts()
    yield
    app_state.clear()


app = FastAPI(
    title="API de Alerta Temprana de Riesgo en Apuestas Deportivas",
    description=(
        "Servicio predictivo del Grupo 10 (Programa Energía Digital - Fundación YPF) "
        "para detectar perfiles de alto riesgo financiero a partir de las primeras apuestas."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _ensure_model_loaded() -> dict[str, Any]:
    bundle = app_state.get("bundle")
    if bundle is None:
        load_artifacts()
        bundle = app_state.get("bundle")
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo no disponible. Ejecute primero 'python -m src.train' o ludopatiaML.ipynb.",
        )
    return bundle


def _predict_from_feature_dict(
    features: dict[str, float],
    user_id: str | int | None = None,
) -> PredictionResponse:
    bundle = _ensure_model_loaded()
    model = bundle["model"]
    feature_cols = bundle.get("feature_columns", EARLY_FEATURE_COLUMNS)

    row = pd.DataFrame([{col: float(features[col]) for col in feature_cols}])
    prob = float(model.predict_proba(row)[0][1])

    if prob >= 0.70:
        risk_level = "ALTO"
        action = (
            "Sugerir pausa preventiva, configuración de límites de depósito y acceso "
            "directo a líneas de orientación en juego responsable."
        )
    elif prob >= 0.40:
        risk_level = "MEDIO"
        action = (
            "Enviar recordatorio informativo sobre control de presupuesto y ofrecer "
            "herramientas de autolimitación."
        )
    else:
        risk_level = "BAJO"
        action = "Comportamiento dentro de parámetros habituales; mantener seguimiento pasivo."

    return PredictionResponse(
        user_id=user_id,
        risk_probability=round(prob, 4),
        is_high_risk=prob >= 0.50,
        risk_level=risk_level,
        recommended_action=action,
        computed_features={k: round(float(v), 4) for k, v in features.items()},
    )


@app.get("/", summary="Bienvenida")
def root() -> dict[str, str]:
    return {
        "service": "API de Alerta Temprana de Ludopatía - Grupo 10",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, summary="Estado de salud del servicio")
def health() -> HealthResponse:
    bundle = app_state.get("bundle")
    if bundle is None and MODEL_PATH.exists():
        load_artifacts()
        bundle = app_state.get("bundle")
    return HealthResponse(status="ok", model_loaded=bundle is not None)


@app.get("/model-info", response_model=ModelInfoResponse, summary="Metadatos del modelo")
def model_info() -> ModelInfoResponse:
    _ensure_model_loaded()
    metadata = app_state.get("metadata")
    if metadata is None:
        raise HTTPException(status_code=404, detail="Metadatos del modelo no encontrados.")
    return ModelInfoResponse(**metadata)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predecir riesgo desde métricas agregadas tempranas",
)
def predict(payload: EarlyBettingInput) -> PredictionResponse:
    features = payload.model_dump()
    return _predict_from_feature_dict(features)


@app.post(
    "/predict/from-bets",
    response_model=PredictionResponse,
    summary="Predecir riesgo directamente desde apuestas crudas",
)
def predict_from_bets(payload: RawBetsInput) -> PredictionResponse:
    raw_bets = [b.model_dump() for b in payload.bets]
    features = compute_single_user_early_features(raw_bets)
    return _predict_from_feature_dict(features, user_id=payload.user_id)
