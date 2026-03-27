---
name: data-science
description: |
  Pipeline de Data Science para predição esportiva com XGBoost. Use ao limpar dados,
  criar features, treinar modelos ou avaliar métricas. Inclui CRISP-DM, feature engineering
  com janelas deslizantes e hypertuning temporal.
---

# Data Science — ML Copa Pipeline

## Checklist CRISP-DM

Siga esta ordem estrita em qualquer tarefa de modelagem:

1. **Inspeção** — `df.info()`, `df.describe()`, `df.head()`. NUNCA carregue CSVs inteiros no contexto.
2. **Limpeza** — `validate_results()` de `src/data/data_loader.py`. Drop NaN em scores, enforce tipos.
3. **Feature Engineering** — Use `FeatureBuilder` de `src/features/feature_builder.py`. Todas as features são DELTAS (home - away).
4. **Treino** — `train_model()` de `src/models/trainer.py`. Sempre TimeSeriesSplit, nunca random shuffle.
5. **Avaliação** — `classification_report()`, `log_loss_score()`, `baseline_comparison()` de `src/evaluation/metrics.py`.

## Padrões de Feature Engineering Esportiva

### Features obrigatórias (deltas pré-match)
- `elo_diff`: Diferencial de Elo (feature mais preditiva)
- `goals_scored_diff_N`: Média de gols marcados em janela deslizante
- `goals_conceded_diff_N`: Média de gols sofridos em janela deslizante
- `form_diff_N`: Pontos por jogo na janela
- `h2h_win_rate_diff`: Taxa de vitória no confronto direto
- `neutral`: Flag de campo neutro
- `tournament_importance`: Peso do torneio (friendly=0.2, WC=1.0)

### Regras anti-data-leakage
- Features para partida na data D usam APENAS dados de antes de D
- Split temporal: treino com dados mais antigos, teste com mais recentes
- Cross-validation com `TimeSeriesSplit`, NUNCA `KFold` com shuffle

## Template de Treinamento XGBoost

```python
from src.models.trainer import train_model, TrainingConfig, save_model

config = TrainingConfig(
    test_size=0.2,
    n_cv_splits=5,
    n_iter=50,  # iterações do RandomizedSearchCV
)
model, metrics = train_model(features_df, config)
save_model(model, Path("models/xgb_model.json"))
```

## Métricas de Referência

| Métrica | Baseline (uniforme) | Alvo mínimo | Estado da arte |
|---------|---------------------|-------------|----------------|
| Accuracy | 33% | 50% | ~69% |
| F1 macro | 33% | 45% | ~60% |
| Log-loss | 1.099 | < 1.0 | ~0.85 |

## Modelos Probabilísticos Complementares

Para modelos baseados em distribuição de gols, use `penaltyblog`:
- **Dixon-Coles**: Poisson com parâmetro de dependência para empates
- **Bivariate Poisson**: Correlação entre gols das equipes
- Implementação em `src/models/poisson_model.py`

## Referências Internas

- Loader: `src/data/data_loader.py`
- Elo: `src/features/elo_rating.py`
- Features: `src/features/feature_builder.py`
- Treino: `src/models/trainer.py`
- Avaliação: `src/evaluation/metrics.py`
- Pipeline: `src/pipeline.py`
