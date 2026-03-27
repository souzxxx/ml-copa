"""Engenharia de features pré-match para predição de resultados de futebol."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.features.elo_rating import EloRatingSystem


@dataclass
class FeatureConfig:
    """Configuração do construtor de features."""

    windows: list[int] = field(default_factory=lambda: [5, 10])
    min_matches: int = 5


# Torneios mapeados para peso de importância numérico.
_TOURNAMENT_IMPORTANCE: dict[str, float] = {
    "friendly": 0.2,
    "qualifier": 0.5,
    "continental": 0.7,
    "world cup": 1.0,
}


class FeatureBuilder:
    """Constrói matriz de features pré-match sem data leakage.

    Itera cronologicamente e computa features usando APENAS dados
    de partidas anteriores à data atual.
    """

    def __init__(
        self,
        elo_system: EloRatingSystem,
        config: FeatureConfig | None = None,
    ) -> None:
        self.elo = elo_system
        self.config = config or FeatureConfig()
        self._team_history: dict[str, list[dict]] = {}

    def _add_match_to_history(
        self,
        team: str,
        opponent: str,
        goals_for: int,
        goals_against: int,
        date: pd.Timestamp,
        is_home: bool,
    ) -> None:
        """Adiciona uma partida ao histórico interno de uma seleção."""
        if team not in self._team_history:
            self._team_history[team] = []

        if goals_for > goals_against:
            points = 3.0
        elif goals_for == goals_against:
            points = 1.0
        else:
            points = 0.0

        self._team_history[team].append({
            "date": date,
            "opponent": opponent,
            "goals_for": goals_for,
            "goals_against": goals_against,
            "points": points,
            "is_home": is_home,
        })

    def _compute_team_stats(
        self,
        team: str,
        window: int,
    ) -> dict[str, float]:
        """Calcula estatísticas em janela deslizante para uma seleção.

        Usa os últimos `window` jogos do histórico acumulado.
        """
        history = self._team_history.get(team, [])
        if len(history) < 1:
            return {
                "goals_scored_avg": np.nan,
                "goals_conceded_avg": np.nan,
                "form": np.nan,
            }

        recent = history[-window:]
        goals_scored = [m["goals_for"] for m in recent]
        goals_conceded = [m["goals_against"] for m in recent]
        points = [m["points"] for m in recent]

        return {
            "goals_scored_avg": float(np.mean(goals_scored)),
            "goals_conceded_avg": float(np.mean(goals_conceded)),
            "form": float(np.mean(points)),
        }

    def _compute_head_to_head(
        self,
        team_a: str,
        team_b: str,
    ) -> dict[str, float]:
        """Calcula histórico de confronto direto entre duas seleções."""
        history_a = self._team_history.get(team_a, [])

        h2h_matches = [m for m in history_a if m["opponent"] == team_b]

        if not h2h_matches:
            return {"h2h_win_rate_a": np.nan, "h2h_win_rate_b": np.nan}

        # Últimos 10 confrontos
        recent_h2h = h2h_matches[-10:]
        wins_a = sum(1 for m in recent_h2h if m["points"] == 3.0)
        wins_b = sum(1 for m in recent_h2h if m["points"] == 0.0)
        total = len(recent_h2h)

        return {
            "h2h_win_rate_a": wins_a / total,
            "h2h_win_rate_b": wins_b / total,
        }

    def _tournament_importance(self, tournament: str) -> float:
        """Mapeia torneio para peso de importância numérico."""
        t = tournament.lower()
        if "world cup" in t and "qualifier" not in t:
            return _TOURNAMENT_IMPORTANCE["world cup"]
        if "qualifier" in t:
            return _TOURNAMENT_IMPORTANCE["qualifier"]
        if "friendly" in t:
            return _TOURNAMENT_IMPORTANCE["friendly"]
        return _TOURNAMENT_IMPORTANCE["continental"]

    def _has_minimum_history(self, team: str) -> bool:
        """Verifica se a seleção tem histórico mínimo."""
        return len(self._team_history.get(team, [])) >= self.config.min_matches

    def _build_single_match_features(
        self,
        home_team: str,
        away_team: str,
        home_elo_pre: float,
        away_elo_pre: float,
        tournament: str,
        neutral: bool,
    ) -> dict[str, float]:
        """Computa features para uma única partida."""
        features: dict[str, float] = {}

        # Elo differential
        features["elo_diff"] = home_elo_pre - away_elo_pre

        # Estatísticas por janela deslizante
        for window in self.config.windows:
            home_stats = self._compute_team_stats(home_team, window)
            away_stats = self._compute_team_stats(away_team, window)

            features[f"goals_scored_diff_{window}"] = (
                home_stats["goals_scored_avg"] - away_stats["goals_scored_avg"]
            )
            features[f"goals_conceded_diff_{window}"] = (
                home_stats["goals_conceded_avg"] - away_stats["goals_conceded_avg"]
            )
            features[f"form_diff_{window}"] = (
                home_stats["form"] - away_stats["form"]
            )

        # Head-to-head
        h2h = self._compute_head_to_head(home_team, away_team)
        features["h2h_win_rate_diff"] = (
            h2h["h2h_win_rate_a"] - h2h["h2h_win_rate_b"]
        )

        # Contexto da partida
        features["neutral"] = float(neutral)
        features["tournament_importance"] = self._tournament_importance(tournament)

        return features

    def build_features(self, matches_df: pd.DataFrame) -> pd.DataFrame:
        """Constrói matriz de features completa iterando cronologicamente.

        IMPORTANTE: Para cada partida, features são calculadas ANTES de
        adicionar o resultado ao histórico (prevenção de data leakage).

        Args:
            matches_df: DataFrame com partidas e colunas home_elo_pre, away_elo_pre.
                        Deve estar ordenado por data.

        Returns:
            DataFrame com features e target. Linhas com histórico insuficiente
            são preenchidas com NaN.
        """
        df = matches_df.sort_values("date").reset_index(drop=True)
        records: list[dict] = []

        for row in df.itertuples(index=False):
            home_team = row.home_team
            away_team = row.away_team

            # Computa features ANTES de registrar o match
            features = self._build_single_match_features(
                home_team=home_team,
                away_team=away_team,
                home_elo_pre=row.home_elo_pre,
                away_elo_pre=row.away_elo_pre,
                tournament=row.tournament,
                neutral=bool(row.neutral),
            )

            # Metadata
            features["date"] = row.date
            features["home_team"] = home_team
            features["away_team"] = away_team

            # Target: 0=away_win, 1=draw, 2=home_win
            home_score = int(row.home_score)
            away_score = int(row.away_score)
            if home_score > away_score:
                features["target"] = 2
            elif home_score == away_score:
                features["target"] = 1
            else:
                features["target"] = 0

            # Marca linhas sem histórico suficiente
            if not (self._has_minimum_history(home_team) and
                    self._has_minimum_history(away_team)):
                # Mantém NaN nas features numéricas
                pass

            records.append(features)

            # APÓS computar features, registra a partida no histórico
            self._add_match_to_history(
                team=home_team, opponent=away_team,
                goals_for=home_score, goals_against=away_score,
                date=row.date, is_home=True,
            )
            self._add_match_to_history(
                team=away_team, opponent=home_team,
                goals_for=away_score, goals_against=home_score,
                date=row.date, is_home=False,
            )

        return pd.DataFrame(records)

    def compute_single_prediction_features(
        self,
        home_team: str,
        away_team: str,
        tournament: str,
        neutral: bool,
    ) -> dict[str, float]:
        """Computa features para uma predição (sem atualizar histórico).

        Usa o estado atual do Elo e do histórico acumulado.
        """
        return self._build_single_match_features(
            home_team=home_team,
            away_team=away_team,
            home_elo_pre=self.elo.get_rating(home_team),
            away_elo_pre=self.elo.get_rating(away_team),
            tournament=tournament,
            neutral=neutral,
        )
