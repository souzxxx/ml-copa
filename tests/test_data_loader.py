"""Testes para o módulo de ingestão e validação de dados."""

import pytest
import pandas as pd
import numpy as np

from src.data.data_loader import (
    EXPECTED_COLUMNS_RESULTS,
    TEAM_NAME_MAPPING,
    normalize_team_names,
    validate_results,
)


class TestValidateResults:
    def test_happy_path(self, sample_results_df: pd.DataFrame) -> None:
        result = validate_results(sample_results_df)
        assert len(result) == len(sample_results_df)
        assert set(EXPECTED_COLUMNS_RESULTS).issubset(result.columns)

    def test_missing_column_raises(self, sample_results_df: pd.DataFrame) -> None:
        df = sample_results_df.drop(columns=["home_score"])
        with pytest.raises(ValueError, match="Colunas obrigatórias ausentes"):
            validate_results(df)

    def test_drops_nan_scores(self, sample_results_df: pd.DataFrame) -> None:
        df = sample_results_df.copy()
        df.loc[0, "home_score"] = np.nan
        df.loc[2, "away_score"] = np.nan
        result = validate_results(df)
        assert len(result) == len(sample_results_df) - 2

    def test_enforces_date_type(self, sample_results_df: pd.DataFrame) -> None:
        df = sample_results_df.copy()
        df["date"] = df["date"].astype(str)
        result = validate_results(df)
        assert pd.api.types.is_datetime64_any_dtype(result["date"])

    def test_enforces_neutral_bool(self, sample_results_df: pd.DataFrame) -> None:
        result = validate_results(sample_results_df)
        assert result["neutral"].dtype == bool

    def test_drops_negative_scores(self, sample_results_df: pd.DataFrame) -> None:
        df = sample_results_df.copy()
        df.loc[0, "home_score"] = -1
        result = validate_results(df)
        assert len(result) == len(sample_results_df) - 1

    def test_enforces_int_scores(self, sample_results_df: pd.DataFrame) -> None:
        result = validate_results(sample_results_df)
        assert result["home_score"].dtype in (int, np.int64)
        assert result["away_score"].dtype in (int, np.int64)


class TestNormalizeTeamNames:
    def test_maps_known_variations(self) -> None:
        df = pd.DataFrame({
            "team": ["Korea Republic", "IR Iran", "Brazil"],
        })
        result = normalize_team_names(df, columns=["team"])
        assert result["team"].tolist() == ["South Korea", "Iran", "Brazil"]

    def test_preserves_unknown_names(self) -> None:
        df = pd.DataFrame({"team": ["Brazil", "Argentina"]})
        result = normalize_team_names(df, columns=["team"])
        assert result["team"].tolist() == ["Brazil", "Argentina"]

    def test_handles_multiple_columns(self) -> None:
        df = pd.DataFrame({
            "home_team": ["Korea Republic", "Brazil"],
            "away_team": ["IR Iran", "Argentina"],
        })
        result = normalize_team_names(df, columns=["home_team", "away_team"])
        assert result["home_team"].tolist() == ["South Korea", "Brazil"]
        assert result["away_team"].tolist() == ["Iran", "Argentina"]

    def test_ignores_missing_column(self) -> None:
        df = pd.DataFrame({"team": ["Brazil"]})
        result = normalize_team_names(df, columns=["nonexistent"])
        assert result["team"].tolist() == ["Brazil"]

    def test_does_not_mutate_original(self) -> None:
        df = pd.DataFrame({"team": ["Korea Republic"]})
        normalize_team_names(df, columns=["team"])
        assert df["team"].iloc[0] == "Korea Republic"
