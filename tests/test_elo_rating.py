"""Testes para o sistema de Rating Elo adaptativo."""

import pytest
import pandas as pd

from src.features.elo_rating import EloConfig, EloRatingSystem


@pytest.fixture
def elo_system() -> EloRatingSystem:
    return EloRatingSystem()


@pytest.fixture
def custom_elo() -> EloRatingSystem:
    config = EloConfig(initial_rating=1500.0, home_advantage=100.0)
    return EloRatingSystem(config)


class TestEloRatingSystem:
    def test_initial_rating(self, elo_system: EloRatingSystem) -> None:
        assert elo_system.get_rating("Brazil") == 1500.0
        assert elo_system.get_rating("UnknownTeam") == 1500.0

    def test_expected_score_equal_ratings(self, elo_system: EloRatingSystem) -> None:
        score = elo_system.expected_score(1500.0, 1500.0)
        assert score == pytest.approx(0.5, abs=1e-6)

    def test_expected_score_higher_rating_favored(self, elo_system: EloRatingSystem) -> None:
        score = elo_system.expected_score(1700.0, 1500.0)
        assert score > 0.5

    def test_expected_score_lower_rating_unfavored(self, elo_system: EloRatingSystem) -> None:
        score = elo_system.expected_score(1300.0, 1500.0)
        assert score < 0.5

    def test_expected_scores_sum_to_one(self, elo_system: EloRatingSystem) -> None:
        score_a = elo_system.expected_score(1600.0, 1400.0)
        score_b = elo_system.expected_score(1400.0, 1600.0)
        assert score_a + score_b == pytest.approx(1.0, abs=1e-6)

    def test_update_home_win(self, elo_system: EloRatingSystem) -> None:
        record = elo_system.update(
            home_team="Brazil", away_team="Argentina",
            home_score=2, away_score=0,
            tournament="Friendly", neutral=False,
            date=pd.Timestamp("2022-01-01"),
        )
        assert elo_system.get_rating("Brazil") > 1500.0
        assert elo_system.get_rating("Argentina") < 1500.0
        assert record["home_elo_pre"] == 1500.0
        assert record["away_elo_pre"] == 1500.0

    def test_update_draw(self, elo_system: EloRatingSystem) -> None:
        """Em campo neutro, empate entre times iguais não muda ratings."""
        elo_system.update(
            home_team="Brazil", away_team="Argentina",
            home_score=1, away_score=1,
            tournament="Friendly", neutral=True,
            date=pd.Timestamp("2022-01-01"),
        )
        assert elo_system.get_rating("Brazil") == pytest.approx(1500.0, abs=1e-6)
        assert elo_system.get_rating("Argentina") == pytest.approx(1500.0, abs=1e-6)

    def test_update_away_win(self, elo_system: EloRatingSystem) -> None:
        elo_system.update(
            home_team="Brazil", away_team="Argentina",
            home_score=0, away_score=3,
            tournament="Friendly", neutral=True,
            date=pd.Timestamp("2022-01-01"),
        )
        assert elo_system.get_rating("Brazil") < 1500.0
        assert elo_system.get_rating("Argentina") > 1500.0

    def test_zero_sum(self, elo_system: EloRatingSystem) -> None:
        """Variação de ratings é zero-sum."""
        elo_system.update(
            home_team="Brazil", away_team="Argentina",
            home_score=3, away_score=1,
            tournament="Friendly", neutral=True,
            date=pd.Timestamp("2022-01-01"),
        )
        delta_home = elo_system.get_rating("Brazil") - 1500.0
        delta_away = elo_system.get_rating("Argentina") - 1500.0
        assert delta_home + delta_away == pytest.approx(0.0, abs=1e-6)


class TestKFactorClassification:
    def test_friendly(self, elo_system: EloRatingSystem) -> None:
        assert elo_system.classify_tournament("Friendly") == 20.0

    def test_world_cup(self, elo_system: EloRatingSystem) -> None:
        assert elo_system.classify_tournament("FIFA World Cup") == 50.0

    def test_qualifier(self, elo_system: EloRatingSystem) -> None:
        assert elo_system.classify_tournament("FIFA World Cup Qualifier") == 30.0

    def test_continental(self, elo_system: EloRatingSystem) -> None:
        assert elo_system.classify_tournament("UEFA Nations League") == 40.0

    def test_copa_america(self, elo_system: EloRatingSystem) -> None:
        assert elo_system.classify_tournament("Copa América") == 40.0

    def test_world_cup_higher_k(self, elo_system: EloRatingSystem) -> None:
        """World Cup deve ter K-factor maior que resultados em jogos do tipo Friendly."""
        k_wc = elo_system.classify_tournament("FIFA World Cup")
        k_friendly = elo_system.classify_tournament("Friendly")
        assert k_wc > k_friendly


class TestHomeAdvantage:
    def test_home_advantage_boosts_expected(self, elo_system: EloRatingSystem) -> None:
        """Com home advantage, time da casa tem expected score maior."""
        # Em casa (non-neutral)
        elo_system.update(
            home_team="TeamA", away_team="TeamB",
            home_score=1, away_score=1,
            tournament="Friendly", neutral=False,
            date=pd.Timestamp("2022-01-01"),
        )
        # TeamA (casa) perde rating porque empate com home advantage = underperform
        assert elo_system.get_rating("TeamA") < 1500.0

    def test_neutral_disables_home_advantage(self, elo_system: EloRatingSystem) -> None:
        """Campo neutro: empate entre iguais mantém ratings iguais."""
        elo_system.update(
            home_team="TeamA", away_team="TeamB",
            home_score=1, away_score=1,
            tournament="Friendly", neutral=True,
            date=pd.Timestamp("2022-01-01"),
        )
        assert elo_system.get_rating("TeamA") == pytest.approx(1500.0, abs=1e-6)
        assert elo_system.get_rating("TeamB") == pytest.approx(1500.0, abs=1e-6)


class TestProcessMatches:
    def test_returns_elo_columns(self, elo_system: EloRatingSystem,
                                  minimal_results_df: pd.DataFrame) -> None:
        result = elo_system.process_matches(minimal_results_df)
        assert "home_elo_pre" in result.columns
        assert "away_elo_pre" in result.columns

    def test_preserves_row_count(self, elo_system: EloRatingSystem,
                                  minimal_results_df: pd.DataFrame) -> None:
        result = elo_system.process_matches(minimal_results_df)
        assert len(result) == len(minimal_results_df)

    def test_chronological_order(self, elo_system: EloRatingSystem,
                                  minimal_results_df: pd.DataFrame) -> None:
        result = elo_system.process_matches(minimal_results_df)
        dates = result["date"].tolist()
        assert dates == sorted(dates)

    def test_ratings_evolve(self, elo_system: EloRatingSystem,
                             minimal_results_df: pd.DataFrame) -> None:
        """Após processar partidas, ratings devem diferir do inicial."""
        elo_system.process_matches(minimal_results_df)
        teams = set(minimal_results_df["home_team"]) | set(minimal_results_df["away_team"])
        changed = any(
            elo_system.get_rating(t) != 1500.0 for t in teams
        )
        assert changed

    def test_history_populated(self, elo_system: EloRatingSystem,
                                minimal_results_df: pd.DataFrame) -> None:
        elo_system.process_matches(minimal_results_df)
        assert len(elo_system.history) == len(minimal_results_df)
