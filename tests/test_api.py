"""Tests de integración para la API FastAPI de alerta temprana."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.main import app


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/model-info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["n_early_bets"] == 5
    assert body["test_roc_auc"] > 0.85
    assert len(body["features"]) == 9


def test_predict_high_risk_vs_low_risk() -> None:
    high_risk_payload = {
        "early_total_stake": 1600.0,
        "early_mean_stake": 320.0,
        "early_max_stake": 450.0,
        "early_std_stake": 90.0,
        "early_mean_odds": 5.2,
        "early_win_rate": 0.2,
        "early_pct_multiple": 0.8,
        "early_total_ggr": 1100.0,
        "early_n_sports": 3,
    }
    low_risk_payload = {
        "early_total_stake": 45.0,
        "early_mean_stake": 9.0,
        "early_max_stake": 15.0,
        "early_std_stake": 3.5,
        "early_mean_odds": 2.1,
        "early_win_rate": 0.6,
        "early_pct_multiple": 0.0,
        "early_total_ggr": -10.0,
        "early_n_sports": 1,
    }

    with TestClient(app) as client:
        r_high = client.post("/predict", json=high_risk_payload)
        r_low = client.post("/predict", json=low_risk_payload)

    assert r_high.status_code == 200
    assert r_low.status_code == 200
    high_prob = r_high.json()["risk_probability"]
    low_prob = r_low.json()["risk_probability"]
    assert high_prob > low_prob
    assert r_high.json()["risk_level"] == "ALTO"
    assert r_low.json()["risk_level"] == "BAJO"


def test_predict_from_bets_endpoint() -> None:
    payload = {
        "user_id": "test_user_123",
        "bets": [
            {"stake": 250.0, "odds": 4.2, "bet_type": "multiple", "sport": "Football", "is_win": False},
            {"stake": 280.0, "odds": 3.8, "bet_type": "multiple", "sport": "Tennis", "is_win": False},
            {"stake": 300.0, "odds": 5.1, "bet_type": "multiple", "sport": "Football", "is_win": False},
            {"stake": 220.0, "odds": 2.9, "bet_type": "single", "sport": "Basketball", "is_win": True},
            {"stake": 310.0, "odds": 4.5, "bet_type": "multiple", "sport": "Football", "is_win": False},
        ],
    }
    with TestClient(app) as client:
        resp = client.post("/predict/from-bets", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["user_id"] == "test_user_123"
    assert 0.0 <= body["risk_probability"] <= 1.0
    assert body["risk_level"] in {"BAJO", "MEDIO", "ALTO"}
    assert body["computed_features"]["early_total_stake"] == 1360.0
