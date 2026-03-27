"""Sistema de Rating Elo adaptativo para seleções nacionais de futebol."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class EloConfig:
    """Configuração do sistema Elo."""

    initial_rating: float = 1500.0
    k_friendly: float = 20.0
    k_qualifier: float = 30.0
    k_continental: float = 40.0
    k_world_cup: float = 50.0
    home_advantage: float = 100.0


class EloRatingSystem:
    """Sistema de Elo adaptativo com K-factor variável e home advantage."""

    def __init__(self, config: EloConfig | None = None) -> None:
        self.config = config or EloConfig()
        self.ratings: dict[str, float] = {}
        self.history: list[dict] = []

    def get_rating(self, team: str) -> float:
        """Retorna o rating atual de uma seleção (default: initial_rating)."""
        return self.ratings.get(team, self.config.initial_rating)

    def expected_score(self, rating_a: float, rating_b: float) -> float:
        """Calcula o score esperado de A contra B.

        Fórmula Elo padrão: 1 / (1 + 10^((rb - ra) / 400))
        """
        return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))

    def classify_tournament(self, tournament: str) -> float:
        """Mapeia tipo de torneio para K-factor."""
        t = tournament.lower()
        if "world cup" in t and "qualifier" not in t:
            return self.config.k_world_cup
        if "qualifier" in t:
            return self.config.k_qualifier
        if "friendly" in t:
            return self.config.k_friendly
        # Continental cups e outros
        return self.config.k_continental

    def _match_result(self, home_score: int, away_score: int) -> tuple[float, float]:
        """Converte placar em resultado Elo (win=1.0, draw=0.5, loss=0.0)."""
        if home_score > away_score:
            return 1.0, 0.0
        if home_score < away_score:
            return 0.0, 1.0
        return 0.5, 0.5

    def update(
        self,
        home_team: str,
        away_team: str,
        home_score: int,
        away_score: int,
        tournament: str,
        neutral: bool,
        date: pd.Timestamp,
    ) -> dict:
        """Processa uma partida e atualiza os ratings.

        Returns:
            Dict com ratings pré e pós partida.
        """
        home_elo_pre = self.get_rating(home_team)
        away_elo_pre = self.get_rating(away_team)

        # Aplica home advantage (exceto em campo neutro)
        home_elo_adj = home_elo_pre if neutral else home_elo_pre + self.config.home_advantage
        away_elo_adj = away_elo_pre

        # Expected scores com ajuste de home advantage
        home_expected = self.expected_score(home_elo_adj, away_elo_adj)
        away_expected = 1.0 - home_expected

        # Resultado real
        home_actual, away_actual = self._match_result(home_score, away_score)

        # K-factor baseado no tipo de torneio
        k = self.classify_tournament(tournament)

        # Atualiza ratings (sem home advantage no delta)
        home_elo_post = home_elo_pre + k * (home_actual - home_expected)
        away_elo_post = away_elo_pre + k * (away_actual - away_expected)

        self.ratings[home_team] = home_elo_post
        self.ratings[away_team] = away_elo_post

        record = {
            "date": date,
            "home_team": home_team,
            "away_team": away_team,
            "home_elo_pre": home_elo_pre,
            "away_elo_pre": away_elo_pre,
            "home_elo_post": home_elo_post,
            "away_elo_post": away_elo_post,
            "k_factor": k,
        }
        self.history.append(record)
        return record

    def process_matches(self, df: pd.DataFrame) -> pd.DataFrame:
        """Processa todas as partidas cronologicamente.

        Args:
            df: DataFrame com colunas: date, home_team, away_team,
                home_score, away_score, tournament, neutral.

        Returns:
            DataFrame com colunas adicionais: home_elo_pre, away_elo_pre.
        """
        df_sorted = df.sort_values("date").reset_index(drop=True)

        home_elo_pre: list[float] = []
        away_elo_pre: list[float] = []

        for row in df_sorted.itertuples(index=False):
            record = self.update(
                home_team=row.home_team,
                away_team=row.away_team,
                home_score=int(row.home_score),
                away_score=int(row.away_score),
                tournament=row.tournament,
                neutral=bool(row.neutral),
                date=row.date,
            )
            home_elo_pre.append(record["home_elo_pre"])
            away_elo_pre.append(record["away_elo_pre"])

        df_sorted["home_elo_pre"] = home_elo_pre
        df_sorted["away_elo_pre"] = away_elo_pre

        return df_sorted

    def get_ratings_at_date(self, date: pd.Timestamp) -> dict[str, float]:
        """Retorna snapshot de ratings imediatamente antes de uma data.

        Recalcula ratings processando apenas partidas anteriores à data.
        """
        snapshot: dict[str, float] = {}
        for record in self.history:
            if record["date"] >= date:
                break
            snapshot[record["home_team"]] = record["home_elo_post"]
            snapshot[record["away_team"]] = record["away_elo_post"]
        return snapshot
