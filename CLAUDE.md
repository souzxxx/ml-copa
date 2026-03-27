# ML Copa — Predição de Resultados da Copa do Mundo FIFA

## Identidade

Projeto de Data Science e MLOps para previsão estocástica de resultados em torneios de seleções nacionais e Copa do Mundo FIFA.

## Tech Stack

- **Linguagem**: Python 3.11+
- **Processamento**: Pandas, NumPy
- **Modelagem**: XGBoost (classificador principal), Scikit-Learn (pipeline e hypertuning)
- **Probabilístico**: penaltyblog (Poisson, Dixon-Coles, Bivariate Poisson)
- **Visualização**: Matplotlib, Seaborn
- **API/Serving**: FastAPI, Requests
- **Telemetria**: Sportmonks API (ou via MCP servers)

## Workflow — CRISP-DM Estrito

1. **Coleta e Inspeção** → Ingestão de CSVs históricos e APIs
2. **Feature Engineering** → Deltas pré-match (Elo diff, janelas deslizantes, form)
3. **Modelagem** → XGBoost com GridSearchCV / RandomizedSearchCV
4. **Avaliação** → Acurácia, F1-score, log-loss, calibração de probabilidades

## Regras Comportamentais

- NUNCA carregue CSVs inteiros no contexto. Use `.head()`, `.info()`, `.describe()` e iteradores em chunks antes de qualquer análise
- NUNCA importe pacotes sem verificar se estão no `requirements.txt`
- NÃO crie variáveis globais mutáveis — use funções puras e classes
- NÃO faça commits sem rodar `pytest tests/` antes
- Use Progressive Disclosure: inspecione parcialmente datasets grandes antes de processá-los
- Em tarefas complexas, use `/plan` antes de executar

## Tipagem e Estilo

- Type hints obrigatórios em todas as funções e métodos
- Docstrings apenas em funções públicas da API
- Nomes de variáveis descritivos em inglês (código) — documentação em português

## Arquitetura de Features

Foco em **deltas comparativos pré-match**:

- Diferencial de Rating Elo entre as duas seleções
- Taxa de gols marcados/sofridos em janelas deslizantes (últimos 5 e 10 jogos)
- Form recente (pontos nos últimos N jogos)
- Flag de campo neutro / vantagem de casa
- Importância do jogo (amistoso vs. eliminatórias vs. Copa)
- Valor de mercado agregado do elenco (quando disponível)

## Estrutura do Projeto

```
data/raw/          — Fontes originais (CSVs do Kaggle, StatsBomb)
data/processed/    — Tabelas operacionais pós-pipeline
src/data/          — Ingestão e limpeza
src/features/      — Elo, feature engineering
src/models/        — Treino e inferência
src/evaluation/    — Métricas e validação
tests/             — Testes unitários (pytest)
docs/              — Documentação técnica
notebooks/         — Exploração e prototipagem
```

## Roteamento

- Integração com APIs esportivas: `@docs/arquitetura-api.md`

## Dados

- **Histórico**: Kaggle "International football results from 1872 to 2024" (+50k partidas)
- **Rankings**: Kaggle "FIFA Men's World Ranking"
- **Copa do Mundo**: Kaggle "FIFA World Cup Matches (1930-2022)"
- **Telemetria tática**: StatsBomb Open Data (quando necessário)
- **Tempo real**: Sportmonks API

## Banco de Dados

Chaves compostas obrigatórias para jogadores: `(player_id, team_id, season, competition)` — evita fragmentação de IDs entre clubes/seleções.

## Git

- Commits semânticos: `feat:`, `fix:`, `refactor:`, `docs:`, `test:`
- Branch por feature: `feature/elo-rating`, `feature/data-pipeline`
