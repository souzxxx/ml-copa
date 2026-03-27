"""Fixtures compartilhados para todos os testes do projeto ml-copa."""

import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_results_df() -> pd.DataFrame:
    """DataFrame sintético simulando o CSV de resultados internacionais."""
    return pd.DataFrame({
        "date": pd.to_datetime([
            "2022-11-20", "2022-11-21", "2022-11-22",
            "2022-11-23", "2022-11-24", "2022-11-25",
            "2022-11-26", "2022-11-27", "2022-11-28",
            "2022-11-29", "2022-11-30", "2022-12-01",
            "2022-12-02", "2022-12-03", "2022-12-04",
        ]),
        "home_team": [
            "Brazil", "Argentina", "Germany", "France", "Brazil",
            "Argentina", "Germany", "France", "Brazil", "Argentina",
            "Germany", "France", "Brazil", "Argentina", "Germany",
        ],
        "away_team": [
            "Argentina", "Germany", "France", "Brazil", "Germany",
            "France", "Brazil", "Argentina", "France", "Brazil",
            "Argentina", "Germany", "Argentina", "France", "Brazil",
        ],
        "home_score": [2, 1, 0, 3, 1, 2, 1, 0, 2, 1, 3, 1, 0, 2, 1],
        "away_score": [1, 1, 2, 0, 0, 1, 1, 0, 0, 2, 1, 1, 1, 0, 3],
        "tournament": [
            "FIFA World Cup", "Friendly", "UEFA Nations League",
            "FIFA World Cup", "Friendly", "FIFA World Cup",
            "Friendly", "FIFA World Cup Qualifier",
            "FIFA World Cup", "Friendly",
            "UEFA Nations League", "FIFA World Cup",
            "Friendly", "FIFA World Cup", "FIFA World Cup Qualifier",
        ],
        "city": ["Doha"] * 15,
        "country": ["Qatar"] * 15,
        "neutral": [True, False, False, True, False,
                    True, False, False, True, False,
                    False, True, False, True, False],
    })


@pytest.fixture
def sample_rankings_df() -> pd.DataFrame:
    """DataFrame sintético simulando o CSV de rankings FIFA."""
    return pd.DataFrame({
        "rank_date": pd.to_datetime([
            "2022-10-06", "2022-10-06", "2022-10-06", "2022-10-06",
        ]),
        "country_full": ["Brazil", "Argentina", "France", "Germany"],
        "rank": [1, 2, 3, 4],
        "total_points": [1841, 1773, 1759, 1650],
    })


@pytest.fixture
def minimal_results_df() -> pd.DataFrame:
    """DataFrame mínimo para testes rápidos (5 partidas)."""
    return pd.DataFrame({
        "date": pd.to_datetime([
            "2020-01-01", "2020-02-01", "2020-03-01",
            "2020-04-01", "2020-05-01",
        ]),
        "home_team": ["Brazil", "Argentina", "Brazil", "Germany", "France"],
        "away_team": ["Argentina", "Brazil", "Germany", "France", "Brazil"],
        "home_score": [2, 0, 1, 3, 1],
        "away_score": [1, 0, 0, 1, 1],
        "tournament": [
            "Friendly", "Friendly", "FIFA World Cup",
            "FIFA World Cup", "Friendly",
        ],
        "city": ["São Paulo", "Buenos Aires", "Doha", "Doha", "Paris"],
        "country": ["Brazil", "Argentina", "Qatar", "Qatar", "France"],
        "neutral": [False, False, True, True, False],
    })
