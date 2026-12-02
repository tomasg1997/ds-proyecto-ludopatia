"""Tests unitarios para las funciones de feature engineering compartido."""

from __future__ import annotations

import pandas as pd
import pytest

from src.features import (
    EARLY_FEATURE_COLUMNS,
    compute_early_features_from_df,
    compute_single_user_early_features,
    compute_user_summary,
)


def test_compute_single_user_early_features_matches_dataframe_logic() -> None:
    bets = [
        {"bet_id": "bet_00001", "user_id": 99, "stake": 100.0, "odds": 2.0, "bet_type": "single", "sport": "Football", "is_win": True, "gain": 200.0, "GGR": -100.0},
        {"bet_id": "bet_00002", "user_id": 99, "stake": 150.0, "odds": 3.0, "bet_type": "multiple", "sport": "Tennis", "is_win": False, "gain": 0.0, "GGR": 150.0},
        {"bet_id": "bet_00003", "user_id": 99, "stake": 200.0, "odds": 4.0, "bet_type": "multiple", "sport": "Football", "is_win": False, "gain": 0.0, "GGR": 200.0},
    ]
    df = pd.DataFrame(bets)
    df_feats = compute_early_features_from_df(df, n_early_bets=5).iloc[0].to_dict()
    single_feats = compute_single_user_early_features(bets)

    for col in EARLY_FEATURE_COLUMNS:
        assert single_feats[col] == pytest.approx(df_feats[col], rel=1e-6)


def test_compute_single_user_early_features_computes_optional_ggr() -> None:
    bets = [
        {"stake": 100.0, "odds": 2.5, "bet_type": "single", "sport": "Football", "is_win": True},
        {"stake": 50.0, "odds": 3.0, "bet_type": "multiple", "sport": "Tennis", "is_win": False},
    ]
    feats = compute_single_user_early_features(bets)
    # Apuesta 1: gain=250 -> GGR=-150; Apuesta 2: gain=0 -> GGR=50 => total_ggr = -100
    assert feats["early_total_stake"] == pytest.approx(150.0)
    assert feats["early_total_ggr"] == pytest.approx(-100.0)
    assert feats["early_n_sports"] == pytest.approx(2.0)


def test_compute_user_summary_single_bet_std_zero() -> None:
    df = pd.DataFrame(
        [{"bet_id": "bet_1", "user_id": 7, "stake": 40.0, "odds": 2.0, "bet_type": "single", "sport": "Football", "is_win": False, "gain": 0.0, "GGR": 40.0}]
    )
    summary = compute_user_summary(df)
    assert summary.loc[0, "std_stake"] == pytest.approx(0.0)
    assert summary.loc[0, "loss_ratio"] == pytest.approx(1.0)
