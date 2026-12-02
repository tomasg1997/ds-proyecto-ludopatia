"""Feature engineering compartido entre entrenamiento, evaluación e inferencia."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

EARLY_FEATURE_COLUMNS: list[str] = [
    "early_total_stake",
    "early_mean_stake",
    "early_max_stake",
    "early_std_stake",
    "early_mean_odds",
    "early_win_rate",
    "early_pct_multiple",
    "early_total_ggr",
    "early_n_sports",
]

CLUSTER_FEATURE_COLUMNS: list[str] = [
    "log_total_stake",
    "loss_ratio",
]


def sort_bets_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena apuestas por usuario y número secuencial de bet_id cuando está disponible."""
    ordered = df.copy()
    if "bet_id" in ordered.columns:
        bet_num = (
            ordered["bet_id"]
            .astype(str)
            .str.extract(r"(\d+)", expand=False)
            .astype(float)
        )
        ordered["_bet_order"] = bet_num
        ordered = ordered.sort_values(["user_id", "_bet_order"], kind="mergesort")
        ordered = ordered.drop(columns=["_bet_order"])
    return ordered


def compute_user_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega métricas conductuales y financieras completas por user_id."""
    user_df = (
        df.groupby("user_id", as_index=False)
        .agg(
            n_bets=("stake", "count"),
            total_stake=("stake", "sum"),
            mean_stake=("stake", "mean"),
            max_stake=("stake", "max"),
            std_stake=("stake", "std"),
            mean_odds=("odds", "mean"),
            win_rate=("is_win", "mean"),
            pct_multiple=("bet_type", lambda s: (s == "multiple").mean()),
            total_ggr=("GGR", "sum"),
            n_sports=("sport", "nunique"),
        )
        .fillna({"std_stake": 0.0})
    )
    user_df["log_total_stake"] = np.log1p(user_df["total_stake"])
    user_df["loss_ratio"] = np.where(
        user_df["total_stake"] > 0,
        user_df["total_ggr"] / user_df["total_stake"],
        0.0,
    )
    return user_df


def compute_early_features_from_df(
    df: pd.DataFrame, n_early_bets: int = 5
) -> pd.DataFrame:
    """Calcula variables de alerta temprana usando solo las primeras N apuestas por usuario."""
    ordered = sort_bets_chronologically(df)
    early_slice = ordered.groupby("user_id", sort=False).head(n_early_bets)
    early_df = (
        early_slice.groupby("user_id", as_index=False)
        .agg(
            early_total_stake=("stake", "sum"),
            early_mean_stake=("stake", "mean"),
            early_max_stake=("stake", "max"),
            early_std_stake=("stake", "std"),
            early_mean_odds=("odds", "mean"),
            early_win_rate=("is_win", "mean"),
            early_pct_multiple=("bet_type", lambda s: (s == "multiple").mean()),
            early_total_ggr=("GGR", "sum"),
            early_n_sports=("sport", "nunique"),
        )
        .fillna({"early_std_stake": 0.0})
    )
    return early_df[["user_id", *EARLY_FEATURE_COLUMNS]]


def compute_single_user_early_features(
    bets: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Calcula las variables tempranas para un usuario a partir de una lista de apuestas."""
    if not bets:
        raise ValueError("Se requiere al menos una apuesta para calcular features.")

    stakes = np.array([float(b["stake"]) for b in bets], dtype=float)
    odds = np.array([float(b["odds"]) for b in bets], dtype=float)
    wins = np.array([bool(b["is_win"]) for b in bets], dtype=float)
    multiples = np.array(
        [1.0 if str(b["bet_type"]).lower() == "multiple" else 0.0 for b in bets],
        dtype=float,
    )
    sports = {str(b["sport"]).strip().lower() for b in bets}

    ggr_values = []
    for b, stake_val, odds_val, win_val in zip(bets, stakes, odds, wins):
        if b.get("GGR") is not None:
            ggr_values.append(float(b["GGR"]))
        else:
            gain_val = (
                float(b["gain"])
                if b.get("gain") is not None
                else (stake_val * odds_val if win_val > 0 else 0.0)
            )
            ggr_values.append(stake_val - gain_val)

    std_stake = float(np.std(stakes, ddof=1)) if len(stakes) > 1 else 0.0

    return {
        "early_total_stake": float(np.sum(stakes)),
        "early_mean_stake": float(np.mean(stakes)),
        "early_max_stake": float(np.max(stakes)),
        "early_std_stake": std_stake,
        "early_mean_odds": float(np.mean(odds)),
        "early_win_rate": float(np.mean(wins)),
        "early_pct_multiple": float(np.mean(multiples)),
        "early_total_ggr": float(np.sum(ggr_values)),
        "early_n_sports": float(len(sports)),
    }
