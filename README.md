# ML Copa

Sistema de predição de resultados da Copa do Mundo FIFA utilizando Machine Learning.

## Sobre

Projeto de ciência de dados que combina dados históricos de +50.000 partidas internacionais com algoritmos de ensemble (XGBoost) para prever resultados de jogos da Copa do Mundo. Utiliza ratings Elo adaptativos, modelos probabilísticos (Poisson/Dixon-Coles) e features comparativas pré-match para gerar probabilidades calibradas.

## Tech Stack

| Componente | Tecnologia |
|------------|------------|
| Linguagem | Python 3.11+ |
| Processamento | Pandas, NumPy |
| Classificador | XGBoost |
| Pipeline ML | Scikit-Learn |
| Probabilístico | penaltyblog |
| Visualização | Matplotlib, Seaborn |
| Telemetria | Sportmonks API |

## Estrutura do Projeto

```
ml-copa/
├── CLAUDE.md              # Configuração do agente IA
├── requirements.txt       # Dependências Python
├── data/
│   ├── raw/               # Datasets originais (Kaggle, StatsBomb)
│   └── processed/         # Dados pós-pipeline
├── src/
│   ├── data/              # Ingestão e limpeza de dados
│   ├── features/          # Elo rating, feature engineering
│   ├── models/            # Treino XGBoost e inferência
│   └── evaluation/        # Métricas e validação
├── tests/                 # Testes unitários (pytest)
├── notebooks/             # Exploração e prototipagem
└── docs/                  # Documentação técnica
```

## Setup

```bash
# Clonar o repositório
git clone https://github.com/souzxx/ml-copa.git
cd ml-copa

# Criar ambiente virtual
python -m venv .venv
source .venv/bin/activate  # Linux/macOS

# Instalar dependências
pip install -r requirements.txt
```

## Fontes de Dados

- [International Football Results (1872-2024)](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017) — +50k partidas
- [FIFA Men's World Ranking](https://www.kaggle.com/datasets/cashncarry/fifaworldranking) — Rankings mensais desde 1992
- [FIFA World Cup Matches (1930-2022)](https://www.kaggle.com/datasets/abecklas/fifa-world-cup) — ~900 partidas isoladas
- [StatsBomb Open Data](https://github.com/statsbomb/open-data) — Telemetria tática (xG, passes, pressão)

## Testes

```bash
pytest tests/
```

## Metodologia

O projeto segue o framework **CRISP-DM**:

1. **Coleta**: Ingestão de CSVs históricos e APIs de telemetria
2. **Feature Engineering**: Construção de deltas pré-match (Elo diff, form recente, janelas deslizantes)
3. **Modelagem**: XGBoost com hiperparametrização via GridSearchCV
4. **Avaliação**: Acurácia, F1-score, log-loss e calibração de probabilidades

## Roadmap

- [ ] Pipeline de ingestão e limpeza de dados históricos
- [ ] Sistema de Elo rating adaptativo para seleções
- [ ] Feature engineering com janelas deslizantes
- [ ] Treino e validação do modelo XGBoost
- [ ] Simulação estocástica de torneios completos
- [ ] Integração com API Sportmonks para dados ao vivo
- [ ] API de serving com FastAPI
