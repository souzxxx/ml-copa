"""Predição de partidas e simulação de torneios com Monte Carlo."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import xgboost as xgb

from src.features.elo_rating import EloRatingSystem
from src.features.feature_builder import FeatureBuilder
from src.models.trainer import FEATURE_COLUMNS


@dataclass
class MatchPrediction:
    """Resultado de uma predição de partida."""

    home_team: str
    away_team: str
    home_win_prob: float
    draw_prob: float
    away_win_prob: float
    predicted_outcome: str  # "home_win", "draw", "away_win"


class MatchPredictor:
    """Preditor de partidas individuais usando modelo treinado."""

    def __init__(
        self,
        model: xgb.XGBClassifier,
        elo_system: EloRatingSystem,
        feature_builder: FeatureBuilder,
    ) -> None:
        self.model = model
        self.elo = elo_system
        self.feature_builder = feature_builder

    def predict_match(
        self,
        home_team: str,
        away_team: str,
        tournament: str = "FIFA World Cup",
        neutral: bool = True,
    ) -> MatchPrediction:
        """Prediz resultado de uma partida sem atualizar estado.

        Args:
            home_team: Nome da seleção mandante.
            away_team: Nome da seleção visitante.
            tournament: Tipo de torneio.
            neutral: Se o jogo é em campo neutro.

        Returns:
            MatchPrediction com probabilidades de cada resultado.
        """
        features = self.feature_builder.compute_single_prediction_features(
            home_team=home_team,
            away_team=away_team,
            tournament=tournament,
            neutral=neutral,
        )

        # Monta feature vector na ordem correta
        feature_vector = np.array(
            [[features.get(col, 0.0) for col in FEATURE_COLUMNS]],
            dtype=np.float64,
        )

        # Substitui NaN por 0 para predição
        feature_vector = np.nan_to_num(feature_vector, nan=0.0)

        proba = self.model.predict_proba(feature_vector)[0]
        # proba: [away_win_prob, draw_prob, home_win_prob] (classes 0, 1, 2)

        outcome_map = {0: "away_win", 1: "draw", 2: "home_win"}
        predicted_class = int(np.argmax(proba))

        return MatchPrediction(
            home_team=home_team,
            away_team=away_team,
            away_win_prob=float(proba[0]),
            draw_prob=float(proba[1]),
            home_win_prob=float(proba[2]),
            predicted_outcome=outcome_map[predicted_class],
        )


class TournamentSimulator:
    """Simulador de torneios com grupo + mata-mata e Monte Carlo."""

    def __init__(
        self,
        predictor: MatchPredictor,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.predictor = predictor
        self.rng = rng or np.random.default_rng()

    def _sample_match_result(
        self,
        prediction: MatchPrediction,
    ) -> tuple[str, int, int]:
        """Amostra resultado de uma partida baseado nas probabilidades.

        Returns:
            Tupla (outcome, home_goals_approx, away_goals_approx).
        """
        outcome = self.rng.choice(
            ["away_win", "draw", "home_win"],
            p=[prediction.away_win_prob, prediction.draw_prob, prediction.home_win_prob],
        )

        # Gols aproximados para goal difference
        if outcome == "home_win":
            return outcome, self.rng.integers(1, 4), 0
        elif outcome == "away_win":
            return outcome, 0, self.rng.integers(1, 4)
        else:
            goals = self.rng.integers(0, 3)
            return outcome, goals, goals

    def simulate_group_stage(
        self,
        groups: dict[str, list[str]],
    ) -> dict[str, pd.DataFrame]:
        """Simula fase de grupos (round-robin dentro de cada grupo).

        Args:
            groups: Dict mapeando nome do grupo para lista de 4 seleções.

        Returns:
            Dict com standings por grupo (DataFrame ordenado por pontos e saldo).
        """
        standings: dict[str, pd.DataFrame] = {}

        for group_name, teams in groups.items():
            records: dict[str, dict] = {
                team: {"team": team, "points": 0, "gf": 0, "ga": 0, "gd": 0}
                for team in teams
            }

            # Round-robin: todas as combinações de 2
            for home, away in combinations(teams, 2):
                prediction = self.predictor.predict_match(
                    home_team=home, away_team=away,
                    tournament="FIFA World Cup", neutral=True,
                )
                outcome, hg, ag = self._sample_match_result(prediction)

                records[home]["gf"] += hg
                records[home]["ga"] += ag
                records[away]["gf"] += ag
                records[away]["ga"] += hg

                if outcome == "home_win":
                    records[home]["points"] += 3
                elif outcome == "away_win":
                    records[away]["points"] += 3
                else:
                    records[home]["points"] += 1
                    records[away]["points"] += 1

            # Calcula saldo de gols e ordena
            for team_record in records.values():
                team_record["gd"] = team_record["gf"] - team_record["ga"]

            group_df = pd.DataFrame(records.values())
            group_df = group_df.sort_values(
                ["points", "gd", "gf"],
                ascending=[False, False, False],
            ).reset_index(drop=True)
            standings[group_name] = group_df

        return standings

    def _simulate_knockout_match(
        self,
        team_a: str,
        team_b: str,
    ) -> str:
        """Simula um jogo eliminatório. Empate vai a pênaltis (50/50)."""
        prediction = self.predictor.predict_match(
            home_team=team_a, away_team=team_b,
            tournament="FIFA World Cup", neutral=True,
        )
        outcome, _, _ = self._sample_match_result(prediction)

        if outcome == "home_win":
            return team_a
        elif outcome == "away_win":
            return team_b
        else:
            # Pênaltis: usa probabilidades relativas de vitória
            p_a = prediction.home_win_prob / (prediction.home_win_prob + prediction.away_win_prob)
            return team_a if self.rng.random() < p_a else team_b

    def simulate_knockout(
        self,
        bracket: list[tuple[str, str]],
    ) -> str:
        """Simula fase eliminatória completa.

        Args:
            bracket: Lista de confrontos na primeira rodada.

        Returns:
            Nome da seleção campeã.
        """
        current_round = list(bracket)

        while len(current_round) > 1:
            next_round: list[tuple[str, str]] = []
            winners: list[str] = []

            for match in current_round:
                winner = self._simulate_knockout_match(match[0], match[1])
                winners.append(winner)

            # Emparelha vencedores para próxima rodada
            for i in range(0, len(winners), 2):
                if i + 1 < len(winners):
                    next_round.append((winners[i], winners[i + 1]))
                else:
                    # Número ímpar: bye
                    next_round.append((winners[i], winners[i]))

            current_round = next_round

        # Final
        return self._simulate_knockout_match(
            current_round[0][0], current_round[0][1],
        )

    def simulate_full_tournament(
        self,
        groups: dict[str, list[str]],
    ) -> dict[str, str | list]:
        """Simula torneio completo: grupos + mata-mata.

        Returns:
            Dict com resultados: champion, finalist, semifinalists, etc.
        """
        # Fase de grupos
        standings = self.simulate_group_stage(groups)

        # Top 2 de cada grupo avançam
        qualified: list[str] = []
        for group_df in standings.values():
            qualified.extend(group_df["team"].iloc[:2].tolist())

        # Monta bracket das oitavas (1o grupo A vs 2o grupo B, etc.)
        group_names = sorted(standings.keys())
        bracket: list[tuple[str, str]] = []

        for i in range(0, len(group_names), 2):
            if i + 1 < len(group_names):
                g1 = standings[group_names[i]]
                g2 = standings[group_names[i + 1]]
                bracket.append((g1["team"].iloc[0], g2["team"].iloc[1]))
                bracket.append((g2["team"].iloc[0], g1["team"].iloc[1]))

        # Simula mata-mata
        champion = self.simulate_knockout(bracket)

        return {
            "champion": champion,
            "group_standings": standings,
            "qualified": qualified,
        }

    def monte_carlo(
        self,
        groups: dict[str, list[str]],
        n_simulations: int = 10_000,
    ) -> pd.DataFrame:
        """Executa N simulações completas do torneio via Monte Carlo.

        Args:
            groups: Dict com grupos e suas seleções.
            n_simulations: Número de simulações.

        Returns:
            DataFrame com probabilidades por seleção:
            team, win_count, win_pct, qualification_count, qualification_pct.
        """
        all_teams = set()
        for team_list in groups.values():
            all_teams.update(team_list)

        win_counts: dict[str, int] = {team: 0 for team in all_teams}
        qual_counts: dict[str, int] = {team: 0 for team in all_teams}

        for _ in range(n_simulations):
            result = self.simulate_full_tournament(groups)

            champion = result["champion"]
            win_counts[champion] = win_counts.get(champion, 0) + 1

            for team in result["qualified"]:
                qual_counts[team] = qual_counts.get(team, 0) + 1

        records = []
        for team in sorted(all_teams):
            records.append({
                "team": team,
                "win_count": win_counts[team],
                "win_pct": win_counts[team] / n_simulations * 100,
                "qualification_count": qual_counts[team],
                "qualification_pct": qual_counts[team] / n_simulations * 100,
            })

        return (
            pd.DataFrame(records)
            .sort_values("win_pct", ascending=False)
            .reset_index(drop=True)
        )
