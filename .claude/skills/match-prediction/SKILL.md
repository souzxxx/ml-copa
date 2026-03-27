---
name: match-prediction
description: |
  Prediz resultados de partidas e simula torneios da Copa do Mundo com Monte Carlo.
  Use ao prever jogos, simular grupos, mata-mata, ou calcular probabilidades de campeão.
---

# Match Prediction — Predição e Simulação de Torneios

## Predição de Partida Individual

```python
from src.models.predictor import MatchPredictor
from src.models.trainer import load_model
from src.features.elo_rating import EloRatingSystem
from src.features.feature_builder import FeatureBuilder

model = load_model(Path("models/xgb_model.json"))
predictor = MatchPredictor(model, elo_system, feature_builder)

result = predictor.predict_match(
    home_team="Brazil",
    away_team="Argentina",
    tournament="FIFA World Cup",
    neutral=True,
)
# result.home_win_prob, result.draw_prob, result.away_win_prob
# result.predicted_outcome → "home_win" | "draw" | "away_win"
```

## Simulação de Copa do Mundo (Monte Carlo)

```python
from src.models.predictor import TournamentSimulator

simulator = TournamentSimulator(predictor)

# Definir grupos
groups = {
    "A": ["Qatar", "Ecuador", "Senegal", "Netherlands"],
    "B": ["England", "Iran", "USA", "Wales"],
    "C": ["Argentina", "Saudi Arabia", "Mexico", "Poland"],
    "D": ["France", "Australia", "Denmark", "Tunisia"],
    "E": ["Spain", "Costa Rica", "Germany", "Japan"],
    "F": ["Belgium", "Canada", "Morocco", "Croatia"],
    "G": ["Brazil", "Serbia", "Switzerland", "Cameroon"],
    "H": ["Portugal", "Ghana", "Uruguay", "South Korea"],
}

# Rodar N simulações
results_df = simulator.monte_carlo(groups, n_simulations=10_000)
print(results_df[["team", "win_pct", "qualification_pct"]].head(10))
```

## Formato de Saída

### Predição individual (`MatchPrediction`)
| Campo | Tipo | Descrição |
|-------|------|-----------|
| `home_team` | str | Seleção mandante |
| `away_team` | str | Seleção visitante |
| `home_win_prob` | float | Probabilidade de vitória do mandante |
| `draw_prob` | float | Probabilidade de empate |
| `away_win_prob` | float | Probabilidade de vitória do visitante |
| `predicted_outcome` | str | Resultado mais provável |

### Monte Carlo (`DataFrame`)
| Coluna | Descrição |
|--------|-----------|
| `team` | Nome da seleção |
| `win_count` | Vezes que venceu o torneio |
| `win_pct` | % de simulações como campeã |
| `qualification_count` | Vezes que passou da fase de grupos |
| `qualification_pct` | % de classificação |

## Regras de Simulação

- **Fase de grupos**: Round-robin, resultado amostrado das probabilidades (não argmax)
- **Mata-mata**: Empate vai a pênaltis com viés proporcional à força relativa
- **Campo neutro**: Todas as partidas da Copa são `neutral=True`
- **Predição não atualiza estado**: `predict_match` é read-only

## Referências

- Predictor: `src/models/predictor.py`
- Trainer/Loader: `src/models/trainer.py`
- Elo: `src/features/elo_rating.py`
- Features: `src/features/feature_builder.py`
