"""Pipeline de treinamento do modelo XGBoost para predição de resultados."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
import xgboost as xgb


FEATURE_COLUMNS: list[str] = [
    "elo_diff",
    "goals_scored_diff_5",
    "goals_conceded_diff_5",
    "goals_scored_diff_10",
    "goals_conceded_diff_10",
    "form_diff_5",
    "form_diff_10",
    "h2h_win_rate_diff",
    "neutral",
    "tournament_importance",
]

TARGET_COLUMN: str = "target"


@dataclass
class TrainingConfig:
    """Configuração do pipeline de treinamento."""

    test_size: float = 0.2
    n_classes: int = 3
    random_state: int = 42
    n_cv_splits: int = 5
    n_iter: int = 50
    model_output_path: Path = field(default_factory=lambda: Path("models/xgb_model.json"))


def temporal_train_test_split(
    df: pd.DataFrame,
    test_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split temporal: treino com dados mais antigos, teste com mais recentes.

    NÃO faz shuffle — respeita a ordem cronológica.

    Args:
        df: DataFrame ordenado por data.
        test_size: Fração dos dados mais recentes para teste.

    Returns:
        Tupla (train_df, test_df).
    """
    df_sorted = df.sort_values("date").reset_index(drop=True)
    split_idx = int(len(df_sorted) * (1 - test_size))
    return df_sorted.iloc[:split_idx].copy(), df_sorted.iloc[split_idx:].copy()


def build_param_grid() -> dict:
    """Retorna espaço de hiperparâmetros para busca."""
    return {
        "max_depth": [3, 5, 7, 9],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "n_estimators": [100, 200, 500],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
        "gamma": [0, 0.1, 0.3],
    }


def _prepare_data(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrai features e target do DataFrame, removendo NaN."""
    clean = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    x = clean[FEATURE_COLUMNS].values.astype(np.float64)
    y = clean[TARGET_COLUMN].values.astype(int)
    return x, y


def train_model(
    features_df: pd.DataFrame,
    config: TrainingConfig | None = None,
) -> tuple[xgb.XGBClassifier, dict]:
    """Pipeline completo de treinamento com hypertuning temporal.

    Args:
        features_df: DataFrame com features e target.
        config: Configuração de treinamento.

    Returns:
        Tupla (modelo treinado, dicionário de métricas de avaliação).
    """
    config = config or TrainingConfig()

    # Split temporal
    train_df, test_df = temporal_train_test_split(features_df, config.test_size)
    x_train, y_train = _prepare_data(train_df)
    x_test, y_test = _prepare_data(test_df)

    # Modelo base
    base_model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=config.n_classes,
        eval_metric="mlogloss",
        random_state=config.random_state,
        use_label_encoder=False,
    )

    # Cross-validation temporal
    cv = TimeSeriesSplit(n_splits=config.n_cv_splits)

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=build_param_grid(),
        n_iter=config.n_iter,
        cv=cv,
        scoring="neg_log_loss",
        random_state=config.random_state,
        n_jobs=-1,
        verbose=0,
    )

    search.fit(x_train, y_train)
    best_model: xgb.XGBClassifier = search.best_estimator_

    # Avaliação no conjunto de teste
    y_pred = best_model.predict(x_test)
    y_proba = best_model.predict_proba(x_test)

    from sklearn.metrics import accuracy_score, f1_score, log_loss

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
        "log_loss": float(log_loss(y_test, y_proba)),
        "best_params": search.best_params_,
        "best_cv_score": float(search.best_score_),
        "train_size": len(x_train),
        "test_size": len(x_test),
    }

    return best_model, metrics


def save_model(model: xgb.XGBClassifier, path: Path) -> None:
    """Salva modelo em formato JSON nativo do XGBoost."""
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path))


def load_model(path: Path) -> xgb.XGBClassifier:
    """Carrega modelo salvo."""
    model = xgb.XGBClassifier()
    model.load_model(str(path))
    return model
