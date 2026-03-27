"""Métricas de avaliação, calibração e comparação com baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
import xgboost as xgb


def classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """Gera relatório de classificação completo.

    Args:
        y_true: Labels verdadeiros.
        y_pred: Labels preditos.

    Returns:
        Dict com accuracy, F1 (macro/weighted) e confusion matrix.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def log_loss_score(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> float:
    """Calcula log-loss multi-classe.

    Args:
        y_true: Labels verdadeiros.
        y_proba: Probabilidades preditas (shape: n_samples x n_classes).

    Returns:
        Valor do log-loss.
    """
    return float(log_loss(y_true, y_proba))


def calibration_analysis(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Analisa calibração das probabilidades preditas.

    Para cada bin de probabilidade, compara a frequência predita
    com a frequência real de acertos.

    Args:
        y_true: Labels verdadeiros.
        y_proba: Probabilidades preditas.
        n_bins: Número de bins.

    Returns:
        DataFrame com colunas: bin_center, predicted_prob, actual_prob, count.
    """
    # Usa a probabilidade da classe predita
    predicted_class = np.argmax(y_proba, axis=1)
    predicted_prob = np.array([
        y_proba[i, predicted_class[i]] for i in range(len(y_true))
    ])
    correct = (predicted_class == y_true).astype(float)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    records: list[dict] = []

    for i in range(n_bins):
        mask = (predicted_prob >= bin_edges[i]) & (predicted_prob < bin_edges[i + 1])
        if mask.sum() == 0:
            continue

        records.append({
            "bin_center": (bin_edges[i] + bin_edges[i + 1]) / 2,
            "predicted_prob": float(predicted_prob[mask].mean()),
            "actual_prob": float(correct[mask].mean()),
            "count": int(mask.sum()),
        })

    return pd.DataFrame(records)


def feature_importance_plot(
    model: xgb.XGBClassifier,
    feature_names: list[str],
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Gera ranking de importância de features.

    Args:
        model: Modelo XGBoost treinado.
        feature_names: Nomes das features.
        output_path: Se fornecido, salva gráfico em arquivo.

    Returns:
        DataFrame com feature importances ordenadas.
    """
    importances = model.feature_importances_
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    if output_path is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(
            importance_df["feature"][::-1],
            importance_df["importance"][::-1],
        )
        ax.set_xlabel("Importance")
        ax.set_title("Feature Importance — XGBoost")
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
        plt.close(fig)

    return importance_df


def baseline_comparison(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> dict:
    """Compara log-loss do modelo contra baselines.

    Baselines:
    1. Always home win: proba = [0, 0, 1]
    2. Uniform: proba = [1/3, 1/3, 1/3]
    3. Class frequency: proba proporcional à frequência de cada classe.

    Args:
        y_true: Labels verdadeiros.
        y_proba: Probabilidades do modelo.

    Returns:
        Dict com log-loss do modelo e de cada baseline.
    """
    n = len(y_true)
    n_classes = y_proba.shape[1] if y_proba.ndim > 1 else 3

    # Modelo
    model_ll = float(log_loss(y_true, y_proba))

    # Baseline 1: sempre home_win (classe 2)
    always_home = np.zeros((n, n_classes))
    always_home[:, 2] = 1.0
    # Clip para evitar log(0)
    always_home = np.clip(always_home, 1e-15, 1 - 1e-15)
    always_home_ll = float(log_loss(y_true, always_home))

    # Baseline 2: uniforme
    uniform = np.full((n, n_classes), 1.0 / n_classes)
    uniform_ll = float(log_loss(y_true, uniform))

    # Baseline 3: frequência de classes
    class_freq = np.zeros(n_classes)
    for c in range(n_classes):
        class_freq[c] = (y_true == c).sum() / n
    freq_proba = np.tile(class_freq, (n, 1))
    freq_ll = float(log_loss(y_true, freq_proba))

    return {
        "model_log_loss": model_ll,
        "always_home_log_loss": always_home_ll,
        "uniform_log_loss": uniform_ll,
        "class_frequency_log_loss": freq_ll,
        "model_vs_uniform_improvement": (uniform_ll - model_ll) / uniform_ll * 100,
        "model_vs_frequency_improvement": (freq_ll - model_ll) / freq_ll * 100,
    }
