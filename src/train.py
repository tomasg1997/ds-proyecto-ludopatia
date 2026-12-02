"""Script reproducible de entrenamiento y exportación del modelo de riesgo."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from src.features import (
    CLUSTER_FEATURE_COLUMNS,
    EARLY_FEATURE_COLUMNS,
    compute_early_features_from_df,
    compute_user_summary,
)


def train_and_export(
    data_path: str | Path = "bets_final.csv",
    model_path: str | Path = "models/risk_model.joblib",
    metadata_path: str | Path = "models/model_metadata.json",
    n_early_bets: int = 5,
) -> dict:
    """Entrena el pipeline de segmentación + alerta temprana y guarda los artefactos."""
    df = pd.read_csv(data_path)
    user_df = compute_user_summary(df)

    # 1. Segmentación no supervisada (K-Means k=3)
    X_cluster = StandardScaler().fit_transform(user_df[CLUSTER_FEATURE_COLUMNS])
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    user_df["cluster_id"] = kmeans.fit_predict(X_cluster)

    cluster_stats = user_df.groupby("cluster_id")[["total_ggr"]].mean()
    high_risk_cluster = int(cluster_stats["total_ggr"].idxmax())
    winner_cluster = int(cluster_stats["total_ggr"].idxmin())
    recreational_cluster = [
        c for c in cluster_stats.index if c not in (high_risk_cluster, winner_cluster)
    ][0]
    cluster_names = {
        recreational_cluster: "0 - Recreativo / Bajo Monto",
        winner_cluster: "1 - Ganador Neto / Balance Positivo",
        high_risk_cluster: "2 - Alto Volumen y Pérdida (Alto Riesgo)",
    }
    user_df["is_high_risk"] = (user_df["cluster_id"] == high_risk_cluster).astype(int)

    # 2. Features tempranas sin data leakage + split estricto
    early_df = compute_early_features_from_df(df, n_early_bets=n_early_bets)
    ml_df = early_df.merge(
        user_df[["user_id", "is_high_risk"]], on="user_id", how="inner"
    )
    X = ml_df[EARLY_FEATURE_COLUMNS]
    y = ml_df["is_high_risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    param_grid = {
        "n_estimators": [150, 250],
        "max_depth": [6, 8, 10],
        "min_samples_leaf": [5, 10, 20],
    }
    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model": best_model,
        "feature_columns": EARLY_FEATURE_COLUMNS,
        "high_risk_cluster_id": high_risk_cluster,
        "cluster_names": cluster_names,
    }
    joblib.dump(bundle, model_path)

    metadata = {
        "model_name": "RandomForestClassifier (GridSearchCV)",
        "best_params": grid.best_params_,
        "n_early_bets": n_early_bets,
        "features": EARLY_FEATURE_COLUMNS,
        "cv_roc_auc": round(float(grid.best_score_), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return metadata


if __name__ == "__main__":
    summary = train_and_export()
    print("Entrenamiento finalizado:", json.dumps(summary, indent=2, ensure_ascii=False))
