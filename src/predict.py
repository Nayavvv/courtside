
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .profiles import PlayerProfiles
from .features import build_match_features


ROOT = Path(__file__).resolve().parents[1]
MODELS_PATH = ROOT / "models"

INDIVIDUAL_TARGETS = [
    "player_aces",
    "player_double_faults",
    "player_games_won"
]

MATCH_TARGETS = [
    "total_games",
    "minutes"
]


class CourtsidePredictor:

    def __init__(self, circuit, as_of=None):

        circuit = circuit.upper()

        if circuit not in ["ATP", "WTA"]:
            raise ValueError("Circuito no compatible")

        self.circuit = circuit

        path = (
            MODELS_PATH
            / f"courtside_v2_{circuit.lower()}.joblib"
        )

        self.bundle = joblib.load(path)

        self.profiles = PlayerProfiles(
            circuit=circuit,
            config=self.bundle["feature_config"],
            elo_parameters=self.bundle["elo_parameters"],
            as_of=as_of
        )

    def available_players(self):

        return self.profiles.available_players()

    def available_formats(self):

        return sorted(self.bundle["set_models"].keys())

    @staticmethod
    def _symmetric_probability(model, X_a, X_b):

        raw_a = model.predict_proba(X_a)[:, 1]
        raw_b = model.predict_proba(X_b)[:, 1]

        return np.clip(
            (raw_a + 1 - raw_b) / 2,
            0, 1
        )

    def predict_winner(self, X_a, X_b):

        winner = self.bundle["winner"]

        features = winner["features"]

        X_a = X_a[features]
        X_b = X_b[features]

        p_logistic = self._symmetric_probability(
            winner["logistic_model"],
            X_a,
            X_b
        )

        p_boosting = self._symmetric_probability(
            winner["boosting_model"],
            X_a,
            X_b
        )

        p_a = (
            winner["logistic_weight"] * p_logistic
            + winner["boosting_weight"] * p_boosting
        )

        p_a = float(p_a[0])

        return {
            "player_a": p_a,
            "player_b": 1 - p_a
        }

    def predict_intervals(self, target, X):

        models = self.bundle["quantile_models"][target]

        X = X[self.bundle["original_features"]]

        raw = np.column_stack([
            models[q].predict(X)
            for q in self.bundle["quantiles"]
        ])

        ordered = np.maximum(
            np.sort(raw, axis=1),
            0
        )

        result = {
            "lower_90": int(np.floor(ordered[0, 0])),
            "lower_70": int(np.floor(ordered[0, 1])),
            "median": int(np.rint(ordered[0, 2])),
            "upper_70": int(np.ceil(ordered[0, 3])),
            "upper_90": int(np.ceil(ordered[0, 4]))
        }

        for level in [70, 90]:

            correction = self.bundle[
                "calibration"
            ][target][level]

            result[f"lower_{level}"] = int(
                max(
                    0,
                    np.floor(
                        result[f"lower_{level}"]
                        - correction
                    )
                )
            )

            result[f"upper_{level}"] = int(
                np.ceil(
                    result[f"upper_{level}"]
                    + correction
                )
            )

        # Garantizar intervalos anidados
        result["lower_90"] = min(
            result["lower_90"],
            result["lower_70"]
        )

        result["upper_90"] = max(
            result["upper_90"],
            result["upper_70"]
        )

        return result

    def predict_scores(
        self,
        best_of,
        X_a,
        X_b,
        winner_probabilities
    ):

        model = self.bundle["set_models"][int(best_of)]

        features = self.bundle["original_features"]

        conditional_a = model.predict_proba(
            X_a[features]
        )[0]

        conditional_b = model.predict_proba(
            X_b[features]
        )[0]

        p_a = winner_probabilities["player_a"]
        p_b = winner_probabilities["player_b"]

        required_sets = int(best_of) // 2 + 1

        probabilities = {}

        for j, lost_sets in enumerate(model.classes_):

            lost_sets = int(lost_sets)

            probabilities[
                f"{required_sets}-{lost_sets}"
            ] = float(p_a * conditional_a[j])

            probabilities[
                f"{lost_sets}-{required_sets}"
            ] = float(p_b * conditional_b[j])

        assert np.isclose(
            sum(probabilities.values()), 1
        )

        return probabilities

    @staticmethod
    def total_sets_distribution(scores):

        totals = {}

        for score, probability in scores.items():

            a, b = map(int, score.split("-"))

            total = a + b

            totals[total] = (
                totals.get(total, 0)
                + probability
            )

        return dict(sorted(totals.items()))

    @staticmethod
    def player_sets_distribution(scores):

        player_a = {}
        player_b = {}

        for score, probability in scores.items():

            a, b = map(int, score.split("-"))

            player_a[a] = (
                player_a.get(a, 0)
                + probability
            )

            player_b[b] = (
                player_b.get(b, 0)
                + probability
            )

        return {
            "player_a": dict(sorted(player_a.items())),
            "player_b": dict(sorted(player_b.items()))
        }

    def predict(
        self,
        player_a_id,
        player_b_id,
        surface,
        best_of
    ):

        player_a_id = int(player_a_id)
        player_b_id = int(player_b_id)
        best_of = int(best_of)

        X_a, X_b = build_match_features(
            profiles=self.profiles,
            player_a_id=player_a_id,
            player_b_id=player_b_id,
            surface=surface,
            best_of=best_of,
            bundle=self.bundle
        )

        profile_a = self.profiles.get_profile(
            player_a_id,
            surface
        )

        profile_b = self.profiles.get_profile(
            player_b_id,
            surface
        )

        winner = self.predict_winner(X_a, X_b)

        scores = self.predict_scores(
            best_of,
            X_a,
            X_b,
            winner
        )

        individual_statistics = {
            "player_a": {},
            "player_b": {}
        }

        for target in INDIVIDIDUAL_TARGETS if False else INDIVIDUAL_TARGETS:

            individual_statistics["player_a"][target] = (
                self.predict_intervals(target, X_a)
            )

            individual_statistics["player_b"][target] = (
                self.predict_intervals(target, X_b)
            )

        # Perspectiva canonica para objetivos globales
        X_match = (
            X_a if player_a_id < player_b_id
            else X_b
        )

        match_statistics = {}

        for target in MATCH_TARGETS:

            match_statistics[target] = (
                self.predict_intervals(target, X_match)
            )

        return {
            "version": self.bundle["version"],
            "circuit": self.circuit,
            "surface": surface,
            "best_of": best_of,

            "player_a": profile_a,
            "player_b": profile_b,

            "winner_probabilities": winner,
            "score_probabilities": scores,

            "total_sets_probabilities":
                self.total_sets_distribution(scores),

            "player_sets_probabilities":
                self.player_sets_distribution(scores),

            "individual_statistics":
                individual_statistics,

            "match_statistics":
                match_statistics,

            "data_date":
                self.profiles.data_date,

            "as_of":
                self.profiles.as_of
        }
