"""Pipeline completo: ingestão → features → treino → avaliação."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.data_loader import load_results
from src.evaluation.metrics import (
    baseline_comparison,
    classification_report,
    feature_importance_plot,
    log_loss_score,
)
from src.features.elo_rating import EloRatingSystem
from src.features.feature_builder import FeatureBuilder
from src.models.trainer import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TrainingConfig,
    save_model,
    temporal_train_test_split,
    train_model,
)


def run_pipeline(
    data_dir: Path = Path("data/raw"),
    model_output: Path = Path("models/xgb_model.json"),
    results_filename: str = "results.csv",
) -> dict:
    """Executa pipeline completo de treinamento e avaliação.

    Args:
        data_dir: Diretório com os CSVs de dados.
        model_output: Caminho para salvar o modelo treinado.
        results_filename: Nome do arquivo CSV de resultados internacionais.

    Returns:
        Dict com modelo, métricas e configuração.
    """
    print("=" * 60)
    print("ML Copa — Pipeline de Predição")
    print("=" * 60)

    # 1. Carregar dados
    results_path = data_dir / results_filename
    print(f"\n[1/6] Carregando dados de {results_path}...")
    df = load_results(results_path)
    print(f"      {len(df)} partidas carregadas ({df['date'].min()} a {df['date'].max()})")

    # 2. Processar Elo ratings
    print("\n[2/6] Calculando Elo ratings...")
    elo = EloRatingSystem()
    df_with_elo = elo.process_matches(df)
    n_teams = len(elo.ratings)
    print(f"      {n_teams} seleções com ratings calculados")

    # Top 10 ratings
    top_teams = sorted(elo.ratings.items(), key=lambda x: x[1], reverse=True)[:10]
    print("      Top 10 Elo ratings:")
    for team, rating in top_teams:
        print(f"        {team}: {rating:.1f}")

    # 3. Construir features
    print("\n[3/6] Construindo matriz de features...")
    builder = FeatureBuilder(elo)
    features_df = builder.build_features(df_with_elo)

    # Remove linhas com NaN (times sem histórico mínimo)
    features_clean = features_df.dropna(subset=FEATURE_COLUMNS)
    dropped = len(features_df) - len(features_clean)
    print(f"      {len(features_clean)} amostras válidas ({dropped} descartadas por histórico insuficiente)")

    # 4. Treinar modelo
    print("\n[4/6] Treinando modelo XGBoost...")
    config = TrainingConfig(model_output_path=model_output)
    model, metrics = train_model(features_clean, config)
    print(f"      Accuracy:    {metrics['accuracy']:.4f}")
    print(f"      F1 (macro):  {metrics['f1_macro']:.4f}")
    print(f"      F1 (weighted): {metrics['f1_weighted']:.4f}")
    print(f"      Log-loss:    {metrics['log_loss']:.4f}")
    print(f"      Best params: {metrics['best_params']}")

    # 5. Avaliação detalhada
    print("\n[5/6] Avaliação detalhada...")

    # Split para re-avaliar
    _, test_df = temporal_train_test_split(features_clean, config.test_size)
    test_clean = test_df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    x_test = test_clean[FEATURE_COLUMNS].values.astype(np.float64)
    y_test = test_clean[TARGET_COLUMN].values.astype(int)

    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)

    report = classification_report(y_test, y_pred)
    print(f"      Confusion matrix: {report['confusion_matrix']}")

    baselines = baseline_comparison(y_test, y_proba)
    print(f"      Log-loss (modelo):    {baselines['model_log_loss']:.4f}")
    print(f"      Log-loss (uniforme):  {baselines['uniform_log_loss']:.4f}")
    print(f"      Log-loss (frequência):{baselines['class_frequency_log_loss']:.4f}")
    print(f"      Melhoria vs uniforme: {baselines['model_vs_uniform_improvement']:.1f}%")
    print(f"      Melhoria vs frequência: {baselines['model_vs_frequency_improvement']:.1f}%")

    # Feature importance
    importance_path = model_output.parent / "feature_importance.png"
    importance_df = feature_importance_plot(model, FEATURE_COLUMNS, importance_path)
    print("\n      Feature importances:")
    for _, row in importance_df.iterrows():
        print(f"        {row['feature']}: {row['importance']:.4f}")

    # 6. Salvar modelo
    print(f"\n[6/6] Salvando modelo em {model_output}...")
    save_model(model, model_output)
    print("      Modelo salvo com sucesso!")

    print("\n" + "=" * 60)
    print("Pipeline concluído!")
    print("=" * 60)

    return {
        "model": model,
        "metrics": metrics,
        "elo_system": elo,
        "feature_builder": builder,
        "features_df": features_clean,
    }


if __name__ == "__main__":
    run_pipeline()
