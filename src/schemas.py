"""Esquemas Pydantic de entrada y salida para la API FastAPI."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class EarlyBettingInput(BaseModel):
    """Métricas agregadas de las primeras apuestas de un usuario."""

    early_total_stake: float = Field(..., ge=0, description="Suma de montos apostados en las primeras apuestas.")
    early_mean_stake: float = Field(..., ge=0, description="Monto promedio apostado.")
    early_max_stake: float = Field(..., ge=0, description="Monto máximo apostado.")
    early_std_stake: float = Field(0.0, ge=0, description="Desvío estándar del monto apostado.")
    early_mean_odds: float = Field(..., ge=1.0, description="Cuota promedio de las apuestas.")
    early_win_rate: float = Field(..., ge=0.0, le=1.0, description="Tasa de acierto (entre 0 y 1).")
    early_pct_multiple: float = Field(..., ge=0.0, le=1.0, description="Proporción de apuestas múltiples (0 a 1).")
    early_total_ggr: float = Field(..., description="GGR acumulado (stake - gain). Positivo indica pérdida neta del usuario.")
    early_n_sports: int = Field(..., ge=1, description="Cantidad de deportes distintos apostados.")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "early_total_stake": 1150.0,
                "early_mean_stake": 230.0,
                "early_max_stake": 350.0,
                "early_std_stake": 85.4,
                "early_mean_odds": 4.9,
                "early_win_rate": 0.2,
                "early_pct_multiple": 0.6,
                "early_total_ggr": 780.0,
                "early_n_sports": 3,
            }
        }
    )


class RawBet(BaseModel):
    """Registro individual de una apuesta para cálculo automático de features."""

    stake: float = Field(..., gt=0, description="Monto apostado.")
    odds: float = Field(..., ge=1.0, description="Cuota de la apuesta.")
    bet_type: Literal["single", "multiple"] = Field(..., description="Tipo de apuesta: single o multiple.")
    sport: str = Field(..., min_length=1, description="Deporte elegido.")
    is_win: bool = Field(..., description="Indica si la apuesta fue ganadora.")
    gain: Optional[float] = Field(None, ge=0, description="Ganancia bruta obtenida (opcional).")
    GGR: Optional[float] = Field(None, description="Gross Gaming Revenue = stake - gain (opcional).")


class RawBetsInput(BaseModel):
    """Lista de apuestas iniciales de un usuario para inferencia end-to-end."""

    user_id: Optional[str | int] = Field(None, description="Identificador opcional del usuario.")
    bets: list[RawBet] = Field(..., min_length=1, max_length=50, description="Primeras apuestas del usuario.")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "user_id": "user_demo_01",
                "bets": [
                    {"stake": 220.0, "odds": 3.5, "bet_type": "multiple", "sport": "Football", "is_win": False},
                    {"stake": 260.0, "odds": 5.2, "bet_type": "multiple", "sport": "Tennis", "is_win": False},
                    {"stake": 310.0, "odds": 2.4, "bet_type": "single", "sport": "Football", "is_win": True},
                    {"stake": 280.0, "odds": 4.8, "bet_type": "multiple", "sport": "Basketball", "is_win": False},
                    {"stake": 340.0, "odds": 6.1, "bet_type": "multiple", "sport": "Football", "is_win": False},
                ],
            }
        }
    )


class PredictionResponse(BaseModel):
    """Resultado de la evaluación de riesgo temprano."""

    user_id: Optional[str | int] = None
    risk_probability: float = Field(..., ge=0.0, le=1.0)
    is_high_risk: bool
    risk_level: Literal["BAJO", "MEDIO", "ALTO"]
    recommended_action: str
    computed_features: dict[str, float]


class HealthResponse(BaseModel):
    """Estado de salud del servicio."""

    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    """Metadatos técnicos del modelo en producción."""

    model_name: str
    n_early_bets: int
    features: list[str]
    best_params: dict[str, int]
    cv_roc_auc: float
    test_accuracy: float
    test_f1: float
    test_roc_auc: float
    test_pr_auc: float
