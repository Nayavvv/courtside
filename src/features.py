
import numpy as np
import pandas as pd

from .profiles import elo_probability, HISTORY_MAPPING


STATIC_MAPPING = {
    "rank": "player_rank",
    "rank_points": "player_rank_points",
    "age": "player_age",
    "height": "player_height",
    "hand": "player_hand"
}

HISTORY_FEATURES = list(
    HISTORY_MAPPING.values()
) + [
    "historical_matches",
    "surface_win_rate",
    "surface_matches"
]


def build_feature_row(
    player,
    opponent,
    surface,
    best_of,
    bundle
):

    if player["player_id"] == opponent["player_id"]:
        raise ValueError(
            "Los jugadores deben ser diferentes"
        )

    if surface not in ["Hard", "Clay", "Grass"]:
        raise ValueError("Superficie no compatible")

    if best_of not in bundle["set_models"]:
        raise ValueError("Formato no compatible")

    if (
        player["surface"] != surface
        or opponent["surface"] != surface
    ):
        raise ValueError(
            "Los perfiles deben corresponder "
            "a la superficie seleccionada"
        )

    row = {
        "surface": surface,
        "best_of": int(best_of)
    }

    # Caracteristicas individuales
    for short_name, profile_key in STATIC_MAPPING.items():

        row[f"player_{short_name}"] = (
            player[profile_key]
        )

        row[f"opponent_{short_name}"] = (
            opponent[profile_key]
        )

    # Historial de ambos participantes
    for feature in HISTORY_FEATURES:

        row[feature] = player[feature]

        row[f"opponent_{feature}"] = (
            opponent[feature]
        )

    # Diferencias entre jugadores
    row["rank_advantage"] = (
        opponent["player_rank"]
        - player["player_rank"]
    )

    row["rank_points_diff"] = (
        player["player_rank_points"]
        - opponent["player_rank_points"]
    )

    row["age_diff"] = (
        player["player_age"]
        - opponent["player_age"]
    )

    row["height_diff"] = (
        player["player_height"]
        - opponent["player_height"]
    )

    row["win_rate_diff"] = (
        player["win_rate_last_10"]
        - opponent["win_rate_last_10"]
    )

    row["aces_diff"] = (
        player["avg_aces_last_10"]
        - opponent["avg_aces_last_10"]
    )

    row["df_diff"] = (
        player["avg_df_last_10"]
        - opponent["avg_df_last_10"]
    )

    row["serve_win_diff"] = (
        player["avg_serve_win_last_10"]
        - opponent["avg_serve_win_last_10"]
    )

    row["surface_win_diff"] = (
        player["surface_win_rate"]
        - opponent["surface_win_rate"]
    )

    # Ratings Elo
    row["elo"] = player["elo"]
    row["opponent_elo"] = opponent["elo"]

    row["surface_elo"] = player["surface_elo"]

    row["opponent_surface_elo"] = (
        opponent["surface_elo"]
    )

    row["elo_diff"] = (
        row["elo"]
        - row["opponent_elo"]
    )

    row["surface_elo_diff"] = (
        row["surface_elo"]
        - row["opponent_surface_elo"]
    )

    row["elo_probability"] = elo_probability(
        row["elo_diff"], 0
    )

    row["surface_elo_probability"] = (
        elo_probability(
            row["surface_elo_diff"], 0
        )
    )

    # Elo combinado
    params = bundle["elo_parameters"]

    row["combined_elo_diff"] = (
        params["general_weight"]
        * row["elo_diff"]
        + params["surface_weight"]
        * row["surface_elo_diff"]
    )

    row["combined_elo_probability"] = (
        elo_probability(
            row["combined_elo_diff"], 0
        )
    )

    # Verificar el contrato de inferencia
    expected = bundle["winner_features"]

    missing = set(expected) - set(row)

    if missing:
        raise ValueError(
            f"Caracteristicas faltantes: {missing}"
        )

    result = pd.DataFrame(
        [row],
        columns=expected
    )

    return result


def build_match_features(
    profiles,
    player_a_id,
    player_b_id,
    surface,
    best_of,
    bundle
):

    if int(player_a_id) == int(player_b_id):
        raise ValueError(
            "Selecciona dos jugadores diferentes"
        )

    if profiles.circuit != bundle["circuit"]:
        raise ValueError(
            "El circuito de los perfiles no "
            "coincide con el modelo"
        )

    profile_a = profiles.get_profile(
        player_a_id, surface
    )

    profile_b = profiles.get_profile(
        player_b_id, surface
    )

    X_a = build_feature_row(
        profile_a,
        profile_b,
        surface,
        best_of,
        bundle
    )

    X_b = build_feature_row(
        profile_b,
        profile_a,
        surface,
        best_of,
        bundle
    )

    return X_a, X_b
