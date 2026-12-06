
from pathlib import Path
import base64
import html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.predict import CourtsidePredictor


# =====================================================
# 01. CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
PLAYERS_PATH = ASSETS / "players"
REPORTS = ROOT / "reports"

ACCENT = "#C8F56B"
PLAYER_A = "#91ADBD"
PLAYER_B = "#C8F56B"
BACKGROUND = "#101814"
PANEL = "#1C2922"
MUTED = "#A5B6A8"
TEXT = "#F1F4F0"

st.set_page_config(
    page_title="COURTSIDE | Tennis Analytics",
    page_icon="🎾",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 02. RESOURCES
# =====================================================

def load_styles():

    path = ASSETS / "styles.css"

    if path.exists():

        st.markdown(
            f"<style>{path.read_text()}</style>",
            unsafe_allow_html=True
        )


@st.cache_resource(show_spinner=False)
def load_engine(circuit):

    return CourtsidePredictor(circuit)


def load_image_catalog():

    path = PLAYERS_PATH / "player_images.json"

    if path.exists():

        try:

            return json.loads(
                path.read_text(encoding="utf-8")
            )

        except json.JSONDecodeError:

            return {}

    return {}


def image_to_base64(path):

    return base64.b64encode(
        path.read_bytes()
    ).decode("utf-8")


def player_image(circuit, player_id):

    path = (
        PLAYERS_PATH
        / circuit
        / f"{player_id}.jpg"
    )

    if path.exists():

        return (
            "data:image/jpeg;base64,"
            + image_to_base64(path)
        )

    placeholder = PLAYERS_PATH / "placeholder.svg"

    if placeholder.exists() and placeholder.stat().st_size:

        return (
            "data:image/svg+xml;base64,"
            + image_to_base64(placeholder)
        )

    svg = """
    <svg xmlns="http://www.w3.org/2000/svg"
         viewBox="0 0 480 600">
        <rect width="480" height="600"
              fill="#17241D"/>
        <circle cx="240" cy="190" r="85"
                fill="#40564A"/>
        <path d="M65 510 C65 275 415 275 415 510Z"
              fill="#40564A"/>
    </svg>
    """

    encoded = base64.b64encode(
        svg.encode()
    ).decode()

    return "data:image/svg+xml;base64," + encoded


def format_value(value, decimals=1):

    if pd.isna(value):

        return "N/A"

    return f"{value:,.{decimals}f}"


def section_label(text):

    st.markdown(
        f'<div class="section-label">{html.escape(text)}</div>',
        unsafe_allow_html=True
    )


load_styles()


# =====================================================
# 03. COMPONENTS
# =====================================================


def render_player_card(
    profile,
    probability,
    circuit,
    favorite=False
):

    name = html.escape(
        str(profile["player_name"])
    )

    rank = format_value(
        profile["player_rank"], 0
    )

    elo = format_value(
        profile["elo"], 0
    )

    age = format_value(
        profile["player_age"], 1
    )

    height = format_value(
        profile["player_height"], 0
    )

    image = player_image(
        circuit,
        profile["player_id"]
    )

    color = (
        ACCENT if favorite else "#91ADBD"
    )

    st.html(
        f"""
        <div class="player-card">

            <img class="player-photo"
                 src="{image}"
                 alt="{name}">

            <div class="player-information">

                <div class="player-meta">
                    {circuit} · LAST RANK #{rank}
                </div>

                <div class="player-name">
                    {name}
                </div>

                <div class="win-probability"
                     style="color:{color}">
                    {probability:.1%}
                </div>

                <div class="metric-caption">
                    WIN PROBABILITY
                </div>

                <div class="player-details">
                    ELO {elo} · AGE {age}
                    · {height} CM
                </div>

            </div>

        </div>
        """
    )

def render_probability_bar(p_a, p_b):

    color_a = ACCENT if p_a > p_b else "#91ADBD"
    color_b = ACCENT if p_b > p_a else "#91ADBD"

    st.html(
        f"""
        <div class="probability-bar">

            <div style="
                width:{100*p_a}%;
                background:{color_a}">
            </div>

            <div style="
                width:{100*p_b}%;
                background:{color_b}">
            </div>

        </div>
        """
    )


def render_metric_card(label, value, caption):

    st.html(f"""
        <div class="metric-card">

            <div class="metric-label">
                {html.escape(str(label))}
            </div>

            <div class="metric-value">
                {html.escape(str(value))}
            </div>

            <div class="metric-caption">
                {html.escape(str(caption))}
            </div>

        </div>
        """)


def style_chart(fig, height=320):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font=dict(
            color=TEXT,
            family="Arial, sans-serif",
            size=12
        ),
        height=height,
        margin=dict(
            l=20,
            r=20,
            t=25,
            b=20
        ),
        legend=dict(
            orientation="h",
            y=1.13,
            x=0
        )
    )

    fig.update_xaxes(
        gridcolor="#29392F",
        zerolinecolor="#35453B"
    )

    fig.update_yaxes(
        gridcolor="#29392F",
        zerolinecolor="#35453B"
    )

    return fig


# =====================================================
# 04. PERFORMANCE CHARTS
# =====================================================

def performance_chart(profile_a, profile_b):

    features = {
        "Win rate · Last 10": "win_rate_last_10",
        "Surface win rate · Last 20": "surface_win_rate",
        "Service points won": "avg_serve_win_last_10",
        "First serve in": "avg_first_serve_last_10"
    }

    labels = list(features.keys())

    values_a = [
        profile_a[key] * 100
        for key in features.values()
    ]

    values_b = [
        profile_b[key] * 100
        for key in features.values()
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name=profile_a["player_name"],
            y=labels,
            x=values_a,
            orientation="h",
            marker_color=PLAYER_A,
            text=[
                f"{v:.1f}%"
                if np.isfinite(v) else ""
                for v in values_a
            ],
            textposition="auto",
            hovertemplate="%{x:.1f}%<extra></extra>"
        )
    )

    fig.add_trace(
        go.Bar(
            name=profile_b["player_name"],
            y=labels,
            x=values_b,
            orientation="h",
            marker_color=PLAYER_B,
            text=[
                f"{v:.1f}%"
                if np.isfinite(v) else ""
                for v in values_b
            ],
            textposition="auto",
            hovertemplate="%{x:.1f}%<extra></extra>"
        )
    )

    fig.update_layout(
        barmode="group",
        bargap=0.30
    )

    fig.update_xaxes(
        range=[0, 105],
        ticksuffix="%"
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    return style_chart(fig, height=340)



def score_chart(result):

    scores = result["score_probabilities"]

    labels = sorted(
        scores,
        key=lambda x: tuple(
            map(int, x.split("-"))
        ),
        reverse=True
    )

    values = [
        scores[label] * 100
        for label in labels
    ]

    colors = []

    for score in labels:

        a, b = map(int, score.split("-"))

        colors.append(
            PLAYER_A if a > b else PLAYER_B
        )

    name_a = result["player_a"]["player_name"]
    name_b = result["player_b"]["player_name"]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker=dict(
                color=colors,
                line=dict(width=0)
            ),
            text=[
                f"{v:.1f}%"
                for v in values
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "Score %{y}<br>"
                "Probability %{x:.2f}%"
                "<extra></extra>"
            )
        )
    )

    fig = style_chart(
        fig,
        height=250 if len(labels) == 4 else 310
    )

    fig.update_layout(
        bargap=0.40,
        margin=dict(
            l=15,
            r=45,
            t=15,
            b=45
        )
    )

    fig.update_xaxes(
        range=[0, max(values) * 1.30],
        ticksuffix="%",
        showgrid=True
    )

    fig.update_yaxes(
        autorange="reversed",
        type="category",
        showgrid=False,
        title=None
    )

    fig.update_xaxes(
        title=f"Score: {name_a} – {name_b}"
    )

    return fig



def total_sets_chart(result):

    distribution = result[
        "total_sets_probabilities"
    ]

    fig = go.Figure(
        go.Bar(
            x=[
                f"{n} sets"
                for n in distribution
            ],
            y=[
                p * 100
                for p in distribution.values()
            ],
            marker_color=ACCENT,
            text=[
                f"{p:.1%}"
                for p in distribution.values()
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y:.2f}%<extra></extra>"
        )
    )

    fig.update_yaxes(
        ticksuffix="%",
        range=[
            0,
            max(distribution.values()) * 125
        ]
    )

    return style_chart(fig, height=300)


# =====================================================
# 05. PREDICTIVE INTERVALS
# =====================================================

def interval_text(statistic, level):

    lower = statistic[f"lower_{level}"]
    upper = statistic[f"upper_{level}"]

    return f"{lower} – {upper}"

def render_compact_statistics(result, level):

    stats = result["individual_statistics"]

    name_a = html.escape(
        result["player_a"]["player_name"]
    )

    name_b = html.escape(
        result["player_b"]["player_name"]
    )

    targets = {
        "player_aces": "Aces",
        "player_double_faults": "Double faults",
        "player_games_won": "Games won"
    }

    rows = ""

    for target, label in targets.items():

        a = stats["player_a"][target]
        b = stats["player_b"][target]

        rows += f"""
        <div class="comparison-row">

            <div class="comparison-value"
                 style="color:{PLAYER_A}">
                {interval_text(a, level)}
                <small>Median {a['median']}</small>
            </div>

            <div class="comparison-label">
                {label}
            </div>

            <div class="comparison-value"
                 style="color:{PLAYER_B}">
                {interval_text(b, level)}
                <small>Median {b['median']}</small>
            </div>

        </div>
        """

    st.html(
        f"""
        <div class="comparison-panel">

            <div class="comparison-header">

                <span style="color:{PLAYER_A}">
                    {name_a}
                </span>

                <span style="color:{PLAYER_B}">
                    {name_b}
                </span>

            </div>

            {rows}

            <div class="comparison-footer">
                {level}% nominal predictive intervals
            </div>

        </div>
        """
    )


def render_individual_statistics(result, level):

    labels = {
        "player_aces": "Aces",
        "player_double_faults": "Double faults",
        "player_games_won": "Games won"
    }

    statistics = result["individual_statistics"]

    name_a = result["player_a"]["player_name"]
    name_b = result["player_b"]["player_name"]

    rows = []

    for target, label in labels.items():

        a = statistics["player_a"][target]
        b = statistics["player_b"][target]

        rows.append({
            "Statistic": label,
            f"{name_a} — Median": a["median"],
            f"{name_a} — Interval": interval_text(a, level),
            f"{name_b} — Median": b["median"],
            f"{name_b} — Interval": interval_text(b, level)
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True
    )


def interval_chart(result, target, level):

    statistics = result[
        "individual_statistics"
    ]

    fig = go.Figure()

    for player, color in [
        ("player_a", PLAYER_A),
        ("player_b", PLAYER_B)
    ]:

        stat = statistics[player][target]

        median = stat["median"]
        lower = stat[f"lower_{level}"]
        upper = stat[f"upper_{level}"]

        name = result[player]["player_name"]

        fig.add_trace(
            go.Scatter(
                x=[median],
                y=[name],
                mode="markers",
                marker=dict(
                    size=14,
                    color=color
                ),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=[upper - median],
                    arrayminus=[median - lower],
                    thickness=6,
                    width=8,
                    color=color
                ),
                customdata=[[lower, upper]],
                hovertemplate=(
                    "Median: %{x}<br>"
                    "Interval: %{customdata[0]}"
                    " – %{customdata[1]}"
                    "<extra></extra>"
                ),
                showlegend=False
            )
        )

    fig = style_chart(fig, height=145)

    fig.update_xaxes(
        rangemode="tozero",
        dtick=1
    )

    fig.update_yaxes(
        autorange="reversed",
        showgrid=False
    )

    fig.update_layout(
        margin=dict(
            l=15,
            r=20,
            t=5,
            b=25
        )
    )

    return fig


# =====================================================
# 06. SIDEBAR — MATCH SETUP
# =====================================================

with st.sidebar:

    st.html("""
        <div style="
            color:#C8F56B;
            font-size:26px;
            font-weight:900;
            letter-spacing:-1px">
            COURTSIDE.
        </div>
        """)

    st.caption("TENNIS PREDICTIVE ANALYTICS")

    st.divider()

    section_label("01 / Match setup")

    circuit = st.radio(
        "Circuit",
        ["ATP", "WTA"],
        horizontal=True
    )

    with st.spinner("Loading player profiles..."):

        engine = load_engine(circuit)

    available = engine.available_players()

    names = dict(
        zip(
            available["player_id"],
            available["player_name"]
        )
    )

    player_ids = [
        int(value)
        for value in available["player_id"]
    ]

    player_a_id = st.selectbox(
        "Player A",
        options=player_ids,
        format_func=lambda pid: names[pid],
        key=f"player_a_{circuit}"
    )

    opponent_ids = [
        pid for pid in player_ids
        if pid != player_a_id
    ]

    player_b_id = st.selectbox(
        "Player B",
        options=opponent_ids,
        format_func=lambda pid: names[pid],
        key=f"player_b_{circuit}"
    )

    surface = st.selectbox(
        "Court surface",
        ["Hard", "Clay", "Grass"]
    )

    best_of = st.radio(
        "Match format",
        engine.available_formats(),
        format_func=lambda n: f"Best of {n}",
        horizontal=True,
        key=f"format_{circuit}"
    )

    generate = st.button(
        "ANALYZE MATCH",
        use_container_width=True
    )

    st.divider()

    section_label("02 / Uncertainty")

    coverage = st.radio(
        "Predictive interval",
        [70, 90],
        format_func=lambda n: f"{n}% coverage",
        horizontal=True
    )

    st.divider()

    section_label("03 / Data snapshot")

    st.caption(
        "Historical tournament starts through "
        + engine.profiles.data_date.strftime(
            "%d %B %Y"
        )
    )

    st.caption(
        "Profile reference date: "
        + engine.profiles.as_of.strftime(
            "%d %B %Y"
        )
    )

    st.caption(
        f"{len(available)} eligible players"
    )

    st.caption(
        "Model version 2.0 · Not live data"
    )


# =====================================================
# 07. PREDICTION STATE
# =====================================================

if "prediction" not in st.session_state:

    st.session_state.prediction = None

if generate or st.session_state.prediction is None:

    with st.spinner("Analyzing match..."):

        st.session_state.prediction = engine.predict(
            player_a_id=player_a_id,
            player_b_id=player_b_id,
            surface=surface,
            best_of=best_of
        )

result = st.session_state.prediction

profile_a = result["player_a"]
profile_b = result["player_b"]

p_a = result["winner_probabilities"]["player_a"]
p_b = result["winner_probabilities"]["player_b"]

PLAYER_A = ACCENT if p_a > p_b else "#91ADBD"
PLAYER_B = ACCENT if p_b > p_a else "#91ADBD"

current_selection = (
    circuit,
    player_a_id,
    player_b_id,
    surface,
    best_of
)

displayed_selection = (
    result["circuit"],
    profile_a["player_id"],
    profile_b["player_id"],
    result["surface"],
    result["best_of"]
)


# =====================================================
# 08. MAIN HEADER
# =====================================================

st.html("""
    <div class="brand">COURTSIDE.</div>

    <div class="brand-subtitle">
        TENNIS / PREDICTIVE ANALYTICS
    </div>
    """)

st.caption(
    f"{result['circuit']} Singles · "
    f"{result['surface']} court · "
    f"Best of {result['best_of']}"
)

if current_selection != displayed_selection:

    st.info(
        "Match settings have changed. "
        "Select ANALYZE MATCH to update the results."
    )


# =====================================================
# 09. NAVIGATION
# =====================================================

overview, performance, predictions, methodology = st.tabs([
    "Match overview",
    "Player comparison",
    "Predictive statistics",
    "Model & methodology"
])


# =====================================================
# 10. MATCH OVERVIEW
# =====================================================

with overview:

    section_label("01 / Head to head")

    left, right = st.columns(2)

    with left:

        render_player_card(
            profile_a,
            p_a,
            result["circuit"],
            favorite=p_a > p_b
        )

    with right:

        render_player_card(
            profile_b,
            p_b,
            result["circuit"],
            favorite=p_b > p_a
        )

    render_probability_bar(p_a, p_b)

    st.caption(
        "Estimated probabilities, not guaranteed outcomes."
    )

    section_label("02 / Match insights")

    total_games = result[
        "match_statistics"
    ]["total_games"]

    duration = result[
        "match_statistics"
    ]["minutes"]

    likely_sets = max(
        result["total_sets_probabilities"],
        key=result["total_sets_probabilities"].get
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        render_metric_card(
            "Total games",
            interval_text(total_games, coverage),
            f"{coverage}% interval · "
            f"Median {total_games['median']}"
        )

    with c2:

        render_metric_card(
            "Duration / minutes",
            interval_text(duration, coverage),
            f"{coverage}% interval · "
            f"Median {duration['median']} min"
        )

    with c3:

        render_metric_card(
            "Most likely total sets",
            likely_sets,
            f"Probability "
            f"{result['total_sets_probabilities'][likely_sets]:.1%}"
        )

    score_col, stats_col = st.columns(2)

    with score_col:

        section_label("03 / Score probabilities")

        st.plotly_chart(
            score_chart(result),
            use_container_width=True,
            key="overview_scores",
            config={"displayModeBar": False}
        )

    with stats_col:

        section_label("04 / Player predictions")

        render_compact_statistics(
            result,
            coverage
        )

    st.caption(
        "Scoreline probabilities are less reliable "
        "than overall winner probabilities, "
        "particularly for best-of-five matches."
    )


# =====================================================
# 11. PLAYER COMPARISON
# =====================================================

with performance:

    section_label("01 / Recent performance")

    st.plotly_chart(
        performance_chart(
            profile_a,
            profile_b
        ),
        use_container_width=True,
        key="performance_chart"
    )

    section_label("02 / Player profiles")

    profile_features = {
        "Last recorded rank": "player_rank",
        "Ranking points": "player_rank_points",
        "General Elo": "elo",
        "Surface Elo": "surface_elo",
        "Age": "player_age",
        "Height (cm)": "player_height",
        "Average aces": "avg_aces_last_10",
        "Average double faults": "avg_df_last_10",
        "Average games won": "avg_games_last_10",
        "Average sets won": "avg_sets_last_10",
        "Historical matches": "historical_matches",
        "Matches on surface": "surface_matches"
    }

    comparison_rows = []

    integer_features = {
        "player_rank",
        "player_rank_points",
        "elo",
        "surface_elo",
        "player_height",
        "historical_matches",
        "surface_matches"
    }

    for label, key in profile_features.items():

        decimals = 0 if key in integer_features else 1

        comparison_rows.append({
            "Statistic": label,
            profile_a["player_name"]:
                format_value(profile_a[key], decimals),
            profile_b["player_name"]:
                format_value(profile_b[key], decimals)
        })

    st.dataframe(
        pd.DataFrame(comparison_rows),
        hide_index=True,
        use_container_width=True,
        height=460
    )

    st.caption(
        "Recent form uses the last 10 eligible matches. "
        "Surface win rate uses the last 20 eligible "
        "matches on the selected surface."
    )

    st.caption(
        "Missing statistics are displayed as N/A."
    )


# =====================================================
# 12. PREDICTIVE STATISTICS
# =====================================================

with predictions:

    section_label(
        f"01 / {coverage}% predictive intervals"
    )

    st.caption(
        f"Player A: {profile_a['player_name']}  |  "
        f"Player B: {profile_b['player_name']}"
    )

    render_individual_statistics(
        result,
        coverage
    )

    st.caption(
        "The central marker represents the predicted median. "
        "The endpoints indicate the lower and upper bounds "
        f"of the {coverage}% nominal predictive interval. "
        "Coverage is evaluated across historical matches, "
        "not guaranteed for each individual prediction."
    )


    targets = {
        "Aces": "player_aces",
        "Double faults": "player_double_faults",
        "Games won": "player_games_won"
    }

    for label, target in targets.items():

        st.markdown(f"**{label}**")

        st.plotly_chart(
            interval_chart(
                result,
                target,
                coverage
            ),
            use_container_width=True,
            key=f"interval_{target}"
        )

    section_label("02 / Match-level statistics")

    c1, c2 = st.columns(2)

    with c1:

        render_metric_card(
            "Total games",
            interval_text(total_games, coverage),
            f"Median: {total_games['median']}"
        )

    with c2:

        render_metric_card(
            "Duration / minutes",
            interval_text(duration, coverage),
            f"Median: {duration['median']} min"
        )

    section_label("03 / Total sets distribution")

    st.plotly_chart(
        total_sets_chart(result),
        use_container_width=True,
        key="total_sets_chart"
    )

    section_label("04 / Individual sets distribution")

    sets_distribution = result[
        "player_sets_probabilities"
    ]

    set_values = sorted(
        set(sets_distribution["player_a"])
        | set(sets_distribution["player_b"])
    )

    sets_rows = []

    for n in set_values:

        sets_rows.append({
            "Sets won": n,
            profile_a["player_name"]: (
                f"{sets_distribution['player_a'].get(n, 0):.1%}"
            ),
            profile_b["player_name"]: (
                f"{sets_distribution['player_b'].get(n, 0):.1%}"
            )
        })

    st.dataframe(
        pd.DataFrame(sets_rows),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Intervals are marginal predictive intervals. "
        "Separate statistics do not represent a single "
        "jointly simulated match."
    )


# =====================================================
# 13. METHODOLOGY
# =====================================================

with methodology:

    section_label("01 / About COURTSIDE")

    st.html("""
        COURTSIDE is a pre-match probabilistic
        prediction system for professional singles tennis.

        It combines historical player performance,
        rankings, court surface and Elo ratings
        to estimate match outcomes and statistics.

        The application supports ATP and WTA
        through independently trained models.
        """
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Historical matches", "59,404")
    c2.metric("Model components", "57")
    c3.metric("Winner features", "57")

    section_label("02 / Model architecture")

    st.markdown(
        """
        **Winner prediction**

        Logistic regression and histogram-based
        gradient boosting ensemble.

        **Predictive intervals**

        Gradient boosting quantile regression
        at five quantiles: 0.05, 0.15, 0.50,
        0.85 and 0.95.

        **Scoreline prediction**

        Conditional classification of sets lost
        by the winner, combined with estimated
        winner probabilities.
        """
    )

    section_label("03 / Temporal evaluation")

    st.dataframe(
        pd.DataFrame([
            {
                "Period": "2015–2016",
                "Purpose": "Historical warm-up"
            },
            {
                "Period": "2017–2023",
                "Purpose": "Model training"
            },
            {
                "Period": "2024",
                "Purpose": "Validation and calibration"
            },
            {
                "Period": "2025",
                "Purpose": "Independent temporal test"
            },
            {
                "Period": "2026 (partial)",
                "Purpose": "Historical profile update"
            }
        ]),
        hide_index=True,
        use_container_width=True
    )


    winner_report = REPORTS / "final_winner_test.csv"

    if winner_report.exists():

        section_label("04 / Independent test performance")

        winner_results = pd.read_csv(winner_report)

        v2_results = winner_results.loc[
            winner_results["model"] == "COURTSIDE V2"
        ]

        st.caption(
            "Independent temporal test · 2025 · "
            f"{v2_results['matches'].sum():,} evaluated matches"
        )

        col_atp, col_wta = st.columns(2)

        for circuit_name, column in [
            ("ATP", col_atp),
            ("WTA", col_wta)
        ]:

            row = v2_results.loc[
                v2_results["circuit"] == circuit_name
            ].iloc[0]

            with column:

                render_metric_card(
                    f"{circuit_name} accuracy",
                    f"{row['accuracy']:.2%}",
                    f"ROC-AUC: {row['roc_auc']:.4f}"
                )

        col_coverage, col_interval = st.columns(2)

        with col_coverage:

            render_metric_card(
                "Interval coverage",
                "19 / 20",
                "Target-circuit-coverage evaluations "
                "meeting nominal coverage"
            )

        with col_interval:

            render_metric_card(
                "Interval score",
                "20 / 20",
                "Evaluations outperforming "
                "the historical baseline"
            )

        st.caption(
            "Winner accuracy and ROC-AUC are calculated "
            "on the independent 2025 test set. "
            "Interval evaluation includes five targets, "
            "two circuits and two nominal coverage levels."
        )

        section_label("Winner model comparison")

        metric = st.radio(
            "Evaluation metric",
            [
                "accuracy",
                "roc_auc",
                "log_loss",
                "brier_score"
            ],
            index=1,
            horizontal=True,
            format_func=lambda value: {
                "accuracy": "Accuracy",
                "roc_auc": "ROC-AUC",
                "log_loss": "Log loss",
                "brier_score": "Brier score"
            }[value],
            key="evaluation_metric"
        )

        model_order = [
            "COURTSIDE V2",
            "COURTSIDE V1",
            "Elo optimized",
            "Log ranking logistic",
            "Ranking logistic",
            "Random"
        ]

        fig = go.Figure()

        for circuit_name, color in [
            ("ATP", ACCENT),
            ("WTA", "#91ADBD")
        ]:

            subset = winner_results.loc[
                winner_results["circuit"] == circuit_name
            ].set_index("model")

            subset = subset.reindex(model_order)

            values = subset[metric].to_numpy()

            labels = [
                f"{v:.4f}"
                if np.isfinite(v) else ""
                for v in values
            ]

            fig.add_trace(
                go.Bar(
                    y=model_order,
                    x=values,
                    name=circuit_name,
                    orientation="h",
                    marker_color=color,
                    text=labels,
                    textposition="auto",
                    hovertemplate=(
                        "%{y}<br>"
                        "Value: %{x:.4f}"
                        "<extra></extra>"
                    )
                )
            )

        fig = style_chart(fig, height=380)

        fig.update_layout(
            barmode="group",
            bargap=0.25
        )

        fig.update_yaxes(
            autorange="reversed",
            showgrid=False
        )

        fig.update_xaxes(
            range=[0, 1],
            title=None
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="evaluation_comparison",
            config={"displayModeBar": False}
        )

        if metric in ["accuracy", "roc_auc"]:

            st.caption(
                "Higher values indicate better performance."
            )

        else:

            st.caption(
                "Lower values indicate better performance."
            )

        with st.expander("Detailed winner evaluation"):

            st.dataframe(
                winner_results.round(4),
                hide_index=True,
                use_container_width=True,
                height=460
            )


    interval_report = REPORTS / "final_quantile_test.csv"

    if interval_report.exists():

        with st.expander(
            "Predictive interval evaluation"
        ):

            st.dataframe(
                pd.read_csv(interval_report).round(4),
                hide_index=True,
                use_container_width=True
            )

    score_report = REPORTS / "final_score_test.csv"

    if score_report.exists():

        with st.expander(
            "Scoreline model evaluation"
        ):

            st.dataframe(
                pd.read_csv(score_report).round(4),
                hide_index=True,
                use_container_width=True
            )

    section_label("05 / Limitations")

    st.markdown(
        """
        - Predictions are probabilistic, not guarantees.
        - Historical records do not contain live
          information on injuries or current conditions.
        - Rankings are the last available recorded values.
        - Tournament start dates approximate event timing.
        - A 21-day historical gap reduces the risk
          of temporal information leakage.
        - Predictive interval coverage is empirical
          and does not guarantee individual coverage.
        - Best-of-five scoreline predictions did not
          outperform the strongest historical baseline
          in the independent test.
        - ATP duration intervals at 90% nominal coverage achieved
          89.41% empirical coverage in the independent test.
        - Model improvements over strong ranking and Elo baselines
          are measurable but modest.
        """
    )

    section_label("06 / Data and sources")

    st.markdown(
        """
        Historical tennis data:
        [Tennis Sackmann Archive](
        https://github.com/Aneeshers/tennis-sackmann-archive).

        Historical dataset license:
        CC BY-NC-SA 4.0.

        Player images:
        Wikidata and Wikimedia Commons.

        Developed as an academic artificial
        intelligence project.
        """
    )


# =====================================================
# 14. IMAGE ATTRIBUTION
# =====================================================

with st.expander("Photography credits"):

    catalog = load_image_catalog()

    for profile in [profile_a, profile_b]:

        key = (
            f"{result['circuit']}_"
            f"{profile['player_id']}"
        )

        metadata = catalog.get(key)

        st.markdown(
            f"**{profile['player_name']}**"
        )

        if not metadata:

            st.caption(
                "Generic placeholder or photograph unavailable."
            )

            continue

        st.write(
            "Author:",
            metadata.get("author") or "See source"
        )

        st.write(
            "License:",
            metadata.get("license", "")
        )

        if metadata.get("attribution"):

            st.write(
                "Attribution:",
                metadata["attribution"]
            )

        if metadata.get("source"):

            st.markdown(
                f"[Original photograph]"
                f"({metadata['source']})"
            )

        if metadata.get("license_url"):

            st.markdown(
                f"[License terms]"
                f"({metadata['license_url']})"
            )

        st.caption(
            metadata.get("modified", "")
        )


# =====================================================
# 15. FOOTER
# =====================================================

st.divider()

st.caption(
    "COURTSIDE V2.0 · Tennis Predictive Analytics"
    " · Academic AI Project"
)

st.caption(
    "Historical tournament starts through "
    + result["data_date"].strftime("%d %B %Y")
)