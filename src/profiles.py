
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed"

INITIAL_ELO = 1500.0

SURFACES = ["Hard", "Clay", "Grass"]

HISTORY_MAPPING = {
    "won": "win_rate_last_10",
    "player_aces": "avg_aces_last_10",
    "player_double_faults": "avg_df_last_10",
    "player_games_won": "avg_games_last_10",
    "player_sets_won": "avg_sets_last_10",
    "minutes": "avg_minutes_last_10",
    "serve_win_rate": "avg_serve_win_last_10",
    "first_serve_rate": "avg_first_serve_last_10",
    "ace_rate": "avg_ace_rate_last_10",
    "double_fault_rate": "avg_df_rate_last_10"
}


def elo_probability(rating_a, rating_b):
    return 1 / (
        1 + 10 ** ((rating_b - rating_a) / 400)
    )


class PlayerProfiles:

    def __init__(
        self,
        circuit,
        config,
        elo_parameters,
        as_of=None
    ):

        self.circuit = circuit
        self.config = config

        self.history_window = config["history_window"]
        self.surface_window = config["surface_window"]
        self.min_periods = config["min_periods"]
        self.gap_days = config["gap_days"]

        self.k = int(elo_parameters["k"])

        self.general_weight = float(
            elo_parameters["general_weight"]
        )

        self.surface_weight = float(
            elo_parameters["surface_weight"]
        )

        # Cargar historial individual
        players = pd.read_csv(
            DATA_PATH / "player_matches.csv",
            parse_dates=["tourney_date"],
            low_memory=False
        )

        players = players.loc[
            players["circuit"] == circuit
        ].copy()

        # Cargar partidos originales
        matches = pd.read_csv(
            DATA_PATH / "matches_clean.csv",
            parse_dates=["tourney_date"],
            low_memory=False
        )

        matches = matches.loc[
            matches["circuit"] == circuit
        ].copy()

        self.data_date = players["tourney_date"].max()

        # Fecha de referencia de la prediccion
        if as_of is None:
            self.as_of = (
                self.data_date
                + pd.Timedelta(days=self.gap_days)
            )
        else:
            self.as_of = pd.Timestamp(as_of)

        self.cutoff = (
            self.as_of
            - pd.Timedelta(days=self.gap_days)
        )

        # Mantener resultados elegibles
        self.players = players.loc[
            players["tourney_date"] <= self.cutoff
        ].sort_values([
            "tourney_date",
            "tourney_id",
            "match_num"
        ]).copy()

        self.matches = matches.loc[
            matches["tourney_date"] <= self.cutoff
        ].sort_values([
            "tourney_date",
            "tourney_id",
            "match_num"
        ]).copy()

        # Agrupar historial por jugador
        self.histories = {
            int(player_id): group.copy()

            for player_id, group in
            self.players.groupby("player_id")
        }

        self.general_ratings = defaultdict(
            lambda: INITIAL_ELO
        )

        self.surface_ratings = defaultdict(
            lambda: INITIAL_ELO
        )

        self._calculate_ratings()


    def _calculate_ratings(self):

        for match in self.matches.itertuples(index=False):

            w = int(match.winner_id)
            l = int(match.loser_id)

            surface = match.surface

            # Elo general
            expected = elo_probability(
                self.general_ratings[w],
                self.general_ratings[l]
            )

            change = self.k * (1 - expected)

            self.general_ratings[w] += change
            self.general_ratings[l] -= change

            # Elo por superficie
            w_key = (w, surface)
            l_key = (l, surface)

            expected_surface = elo_probability(
                self.surface_ratings[w_key],
                self.surface_ratings[l_key]
            )

            surface_change = (
                self.k * (1 - expected_surface)
            )

            self.surface_ratings[w_key] += (
                surface_change
            )

            self.surface_ratings[l_key] -= (
                surface_change
            )


    def available_players(
        self,
        active_days=365,
        min_matches=10
    ):

        records = []

        for player_id, history in self.histories.items():

            latest = history.iloc[-1]

            days_inactive = (
                self.as_of
                - latest["tourney_date"]
            ).days

            if len(history) < min_matches:
                continue

            if days_inactive > active_days:
                continue

            records.append({
                "player_id": player_id,
                "player_name": latest["player_name"],
                "rank": latest["player_rank"],
                "elo": self.general_ratings[player_id],
                "historical_matches": len(history),
                "last_tournament": latest["tourney_date"]
            })

        columns = [
            "player_id",
            "player_name",
            "rank",
            "elo",
            "historical_matches",
            "last_tournament"
        ]

        return pd.DataFrame(
            records,
            columns=columns
        ).sort_values(
            ["rank", "elo"],
            ascending=[True, False],
            na_position="last"
        ).reset_index(drop=True)


    def _safe_mean(self, series):

        valid = series.dropna()

        if len(valid) < self.min_periods:
            return np.nan

        return float(valid.mean())


    def get_profile(self, player_id, surface):

        player_id = int(player_id)

        if surface not in SURFACES:
            raise ValueError("Superficie no compatible")

        if player_id not in self.histories:
            raise ValueError(
                f"Jugador sin historial: {player_id}"
            )

        history = self.histories[player_id]

        latest = history.iloc[-1]

        recent = history.tail(
            self.history_window
        )

        surface_history = history.loc[
            history["surface"] == surface
        ]

        recent_surface = surface_history.tail(
            self.surface_window
        )

        profile = {
            "player_id": player_id,
            "player_name": latest["player_name"],
            "player_rank": latest["player_rank"],
            "player_rank_points":
                latest["player_rank_points"],
            "player_age": latest["player_age"],
            "player_height": latest["player_height"],
            "player_hand": latest["player_hand"],

            "historical_matches": len(history),

            "surface_matches": len(surface_history),

            "surface_win_rate": self._safe_mean(
                recent_surface["won"]
            ),

            "elo": self.general_ratings[player_id],

            "surface_elo": self.surface_ratings[
                (player_id, surface)
            ],

            "last_tournament":
                latest["tourney_date"],

            "surface": surface,

            "data_date": self.data_date,

            "as_of": self.as_of
        }

        # Estadisticas de los ultimos 10 partidos
        for source, destination in HISTORY_MAPPING.items():

            profile[destination] = self._safe_mean(
                recent[source]
            )

        return profile
