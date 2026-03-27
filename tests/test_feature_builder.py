"""Testes para o módulo de engenharia de features."""

import pytest
import numpy as np
import pandas as pd

from src.features.elo_rating import EloConfig, EloRatingSystem
from src.features.feature_builder import FeatureBuilder, FeatureConfig


@pytest.fixture
def elo_with_matches() -> tuple[EloRatingSystem, pd.DataFrame]:
    """EloRatingSystem já processado com partidas do minimal_results."""
    matches = pd.DataFrame({
        "date": pd.to_datetime([
            "2020-01-01", "2020-02-01", "2020-03-01",
            "2020-04-01", "2020-05-01", "2020-06-01",
            "2020-07-01", "2020-08-01", "2020-09-01",
            "2020-10-01", "2020-11-01", "2020-12-01",
        ]),
        "home_team": [
            "Brazil", "Argentina", "Brazil", "Germany",
            "France", "Brazil", "Argentina", "Germany",
            "France", "Brazil", "Argentina", "France",
        ],
        "away_team": [
            "Argentina", "Brazil", "Germany", "France",
            "Brazil", "Argentina", "Germany", "France",
            "Argentina", "France", "Brazil", "Germany",
        ],
        "home_score": [2, 0, 1, 3, 1, 2, 1, 0, 2, 1, 3, 1],
        "away_score": [1, 0, 0, 1, 1, 1, 0, 2, 0, 1, 1, 0],
        "tournament": [
            "Friendly", "Friendly", "FIFA World Cup", "FIFA World Cup",
            "Friendly", "Friendly", "FIFA World Cup", "FIFA World Cup",
            "Friendly", "Friendly", "FIFA World Cup", "FIFA World Cup",
        ],
        "city": ["Doha"] * 12,
        "country": ["Qatar"] * 12,
        "neutral": [True] * 12,
    })
    elo = EloRatingSystem()
    processed = elo.process_matches(matches)
    return elo, processed


class TestNoDataLeakage:
    """Teste de prioridade MÁXIMA: features não podem usar dados futuros."""

    def test_first_match_has_no_history(self, elo_with_matches: tuple) -> None:
        """A primeira partida não pode ter estatísticas de janela deslizante."""
        elo, processed = elo_with_matches
        builder = FeatureBuilder(elo, FeatureConfig(windows=[5], min_matches=1))
        features = builder.build_features(processed)

        first_row = features.iloc[0]
        # Na primeira partida, nenhum time tem histórico → NaN
        assert np.isnan(first_row["goals_scored_diff_5"])
        assert np.isnan(first_row["form_diff_5"])

    def test_features_only_use_past_data(self, elo_with_matches: tuple) -> None:
        """Features da partida N não devem ser afetadas pela partida N+1."""
        elo, processed = elo_with_matches
        builder1 = FeatureBuilder(elo, FeatureConfig(windows=[5], min_matches=1))

        # Computa features com todas as partidas
        features_full = builder1.build_features(processed)

        # Computa features apenas com as primeiras 6 partidas
        elo2 = EloRatingSystem()
        processed_partial = elo2.process_matches(processed.iloc[:6].copy())
        builder2 = FeatureBuilder(elo2, FeatureConfig(windows=[5], min_matches=1))
        features_partial = builder2.build_features(processed_partial)

        # As features das primeiras 6 linhas devem ser idênticas
        feature_cols = [c for c in features_full.columns
                        if c not in ("date", "home_team", "away_team", "target")]
        for col in feature_cols:
            for i in range(6):
                val_full = features_full.iloc[i][col]
                val_partial = features_partial.iloc[i][col]
                if np.isnan(val_full) and np.isnan(val_partial):
                    continue
                assert val_full == pytest.approx(val_partial, abs=1e-6), (
                    f"Leakage detectado em coluna '{col}', linha {i}: "
                    f"full={val_full}, partial={val_partial}"
                )


class TestDeltaFeatures:
    def test_elo_diff_is_delta(self, elo_with_matches: tuple) -> None:
        """elo_diff deve ser home_elo - away_elo."""
        elo, processed = elo_with_matches
        builder = FeatureBuilder(elo, FeatureConfig(min_matches=1))
        features = builder.build_features(processed)

        # Primeira partida: ambos começam com 1500
        assert features.iloc[0]["elo_diff"] == pytest.approx(0.0, abs=1e-6)

    def test_features_have_expected_columns(self, elo_with_matches: tuple) -> None:
        elo, processed = elo_with_matches
        builder = FeatureBuilder(elo, FeatureConfig(windows=[5, 10], min_matches=1))
        features = builder.build_features(processed)

        expected_cols = {
            "elo_diff", "goals_scored_diff_5", "goals_conceded_diff_5",
            "goals_scored_diff_10", "goals_conceded_diff_10",
            "form_diff_5", "form_diff_10", "h2h_win_rate_diff",
            "neutral", "tournament_importance", "target",
            "date", "home_team", "away_team",
        }
        assert expected_cols.issubset(set(features.columns))


class TestTarget:
    def test_target_encoding(self, elo_with_matches: tuple) -> None:
        """target: 0=away_win, 1=draw, 2=home_win."""
        elo, processed = elo_with_matches
        builder = FeatureBuilder(elo, FeatureConfig(min_matches=1))
        features = builder.build_features(processed)

        # Primeira partida: Brazil 2-1 Argentina → home_win → target=2
        assert features.iloc[0]["target"] == 2

        # Segunda partida: Argentina 0-0 Brazil → draw → target=1
        assert features.iloc[1]["target"] == 1


class TestSlidingWindow:
    def test_window_respects_size(self, elo_with_matches: tuple) -> None:
        """Stats devem ser calculadas apenas nos últimos N jogos."""
        elo, processed = elo_with_matches
        builder = FeatureBuilder(elo, FeatureConfig(windows=[3], min_matches=1))
        features = builder.build_features(processed)

        # Após 12 partidas, features devem estar preenchidas
        last_row = features.iloc[-1]
        assert not np.isnan(last_row["goals_scored_diff_3"])


class TestTournamentImportance:
    def test_world_cup_highest(self, elo_with_matches: tuple) -> None:
        elo, processed = elo_with_matches
        builder = FeatureBuilder(elo, FeatureConfig(min_matches=1))
        features = builder.build_features(processed)

        # Partida 3 (index 2) é FIFA World Cup → importance = 1.0
        wc_row = features[features["tournament_importance"] == 1.0]
        assert len(wc_row) > 0

    def test_friendly_lowest(self, elo_with_matches: tuple) -> None:
        elo, processed = elo_with_matches
        builder = FeatureBuilder(elo, FeatureConfig(min_matches=1))
        features = builder.build_features(processed)

        friendly_row = features[features["tournament_importance"] == 0.2]
        assert len(friendly_row) > 0


class TestMinimumHistory:
    def test_insufficient_history_produces_nan(self) -> None:
        """Seleções sem min_matches devem ter features NaN."""
        matches = pd.DataFrame({
            "date": pd.to_datetime(["2020-01-01"]),
            "home_team": ["NewTeam1"],
            "away_team": ["NewTeam2"],
            "home_score": [1],
            "away_score": [0],
            "tournament": ["Friendly"],
            "city": ["Test"],
            "country": ["Test"],
            "neutral": [True],
        })
        elo = EloRatingSystem()
        processed = elo.process_matches(matches)
        builder = FeatureBuilder(elo, FeatureConfig(min_matches=5))
        features = builder.build_features(processed)

        assert np.isnan(features.iloc[0]["goals_scored_diff_5"])
