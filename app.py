"""
MLB Roster Dashboard
====================
An interactive Streamlit app that uses pybaseball to fetch real-time roster
data and FanGraphs statistics (including Statcast-derived metrics such as
exit velocity, Barrel%, and Hard-Hit% where available), allowing users to
explore team rosters, build a 9-player starting lineup, and visualise player
performance with Plotly.
"""

import warnings
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pybaseball
import streamlit as st

warnings.filterwarnings("ignore")

# ── Silence pybaseball progress bars in Streamlit ────────────────────────────
pybaseball.cache.enable()

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MLB Roster Dashboard",
    page_icon="⚾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────
CURRENT_YEAR = datetime.now().year

# FanGraphs team abbreviations used by pybaseball
MLB_TEAMS: dict[str, str] = {
    "Arizona Diamondbacks": "ARI",
    "Atlanta Braves": "ATL",
    "Baltimore Orioles": "BAL",
    "Boston Red Sox": "BOS",
    "Chicago Cubs": "CHC",
    "Chicago White Sox": "CWS",
    "Cincinnati Reds": "CIN",
    "Cleveland Guardians": "CLE",
    "Colorado Rockies": "COL",
    "Detroit Tigers": "DET",
    "Houston Astros": "HOU",
    "Kansas City Royals": "KCR",
    "Los Angeles Angels": "LAA",
    "Los Angeles Dodgers": "LAD",
    "Miami Marlins": "MIA",
    "Milwaukee Brewers": "MIL",
    "Minnesota Twins": "MIN",
    "New York Mets": "NYM",
    "New York Yankees": "NYY",
    "Oakland Athletics": "OAK",
    "Philadelphia Phillies": "PHI",
    "Pittsburgh Pirates": "PIT",
    # The Athletics relocated to Sacramento for 2025+; FanGraphs uses "ATH"
    "Sacramento Athletics": "ATH",
    "San Diego Padres": "SDP",
    "San Francisco Giants": "SFG",
    "Seattle Mariners": "SEA",
    "St. Louis Cardinals": "STL",
    "Tampa Bay Rays": "TBR",
    "Texas Rangers": "TEX",
    "Toronto Blue Jays": "TOR",
    "Washington Nationals": "WSN",
}

BATTING_DISPLAY_COLS = [
    "Name", "Team", "G", "PA", "AB", "H", "2B", "3B", "HR",
    "R", "RBI", "BB", "SO", "SB", "AVG", "OBP", "SLG", "OPS",
    "BB%", "K%", "BABIP", "wOBA", "wRC+", "WAR",
]

PITCHING_DISPLAY_COLS = [
    "Name", "Team", "W", "L", "ERA", "G", "GS", "SV", "HLD",
    "IP", "H", "BB", "SO", "HR", "K/9", "BB/9", "FIP", "xFIP", "WAR",
]

LINEUP_POSITIONS = [
    "1st (Lead-off)", "2nd", "3rd", "4th (Cleanup)",
    "5th", "6th", "7th", "8th", "9th",
]

RADAR_METRICS = ["AVG", "OBP", "SLG", "wOBA", "BB%", "K%"]

TEAM_COLORS: dict[str, str] = {
    "ARI": "#A71930", "ATL": "#CE1141", "BAL": "#DF4601", "BOS": "#BD3039",
    "CHC": "#0E3386", "CWS": "#27251F", "CIN": "#C6011F", "CLE": "#00385D",
    "COL": "#333366", "DET": "#0C2340", "HOU": "#002D62", "KCR": "#004687",
    "LAA": "#BA0021", "LAD": "#005A9C", "MIA": "#00A3E0", "MIL": "#FFC52F",
    "MIN": "#002B5C", "NYM": "#002D72", "NYY": "#003087", "OAK": "#003831",
    "ATH": "#003831", "PHI": "#E81828", "PIT": "#FDB827", "SDP": "#2F241D",
    "SFG": "#FD5A1E", "SEA": "#0C2C56", "STL": "#C41E3A", "TBR": "#092C5C",
    "TEX": "#003278", "TOR": "#134A8E", "WSN": "#AB0003",
}


# ── Cached data loaders ───────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def load_batting_stats(season: int) -> pd.DataFrame:
    """Fetch FanGraphs batting stats for all qualified batters via pybaseball."""
    try:
        df = pybaseball.batting_stats(season, season, qual=0)
        return df
    except Exception as exc:
        st.error(f"Could not load batting stats: {exc}")
        return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def load_pitching_stats(season: int) -> pd.DataFrame:
    """Fetch FanGraphs pitching stats for all pitchers via pybaseball."""
    try:
        df = pybaseball.pitching_stats(season, season, qual=0)
        return df
    except Exception as exc:
        st.error(f"Could not load pitching stats: {exc}")
        return pd.DataFrame()


# ── Helper utilities ──────────────────────────────────────────────────────────

def safe_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Return only the columns that actually exist in *df*."""
    return [c for c in cols if c in df.columns]


def filter_team(df: pd.DataFrame, team_abbr: str) -> pd.DataFrame:
    """Filter a FanGraphs DataFrame to a single team abbreviation."""
    if df.empty or "Team" not in df.columns:
        return df
    return df[df["Team"] == team_abbr].copy()


def format_pct(series: pd.Series) -> pd.Series:
    """Convert a fraction column (0–1) to a rounded percentage string."""
    return (series * 100).round(1).astype(str) + "%"


def team_color(abbr: str) -> str:
    return TEAM_COLORS.get(abbr, "#1f77b4")


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar() -> tuple[int, str, str, int]:
    """Render sidebar controls; return (season, team_name, team_abbr, min_pa)."""
    st.sidebar.image(
        "https://www.mlbstatic.com/team-logos/league-on-dark/1.svg",
        width=80,
    )
    st.sidebar.title("⚾ MLB Dashboard")
    st.sidebar.markdown("---")

    season = st.sidebar.selectbox(
        "Season",
        options=list(range(CURRENT_YEAR, 2014, -1)),
        index=0,
    )

    team_name = st.sidebar.selectbox(
        "Team",
        options=sorted(MLB_TEAMS.keys()),
        index=sorted(MLB_TEAMS.keys()).index("New York Yankees"),
    )
    team_abbr = MLB_TEAMS[team_name]

    min_pa = st.sidebar.slider(
        "Min Plate Appearances",
        min_value=0,
        max_value=600,
        value=0,
        step=10,
        help="Filter batters by minimum plate appearances.",
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Data sourced via [pybaseball](https://github.com/jldbc/pybaseball) "
        "from FanGraphs & Baseball Savant."
    )
    return season, team_name, team_abbr, min_pa


# ── Tab 1: Roster Stats ───────────────────────────────────────────────────────

def render_roster_tab(
    batting: pd.DataFrame,
    pitching: pd.DataFrame,
    team_abbr: str,
    team_name: str,
    min_pa: int,
) -> None:
    st.subheader(f"🗒️ {team_name} — Roster Stats")

    bat_tab, pit_tab = st.tabs(["🏏 Batters", "⚾ Pitchers"])

    # ── Batters ──────────────────────────────────────────────────────────────
    with bat_tab:
        team_bat = filter_team(batting, team_abbr)
        if team_bat.empty:
            st.warning("No batting data available for this team / season.")
            return

        if "PA" in team_bat.columns:
            team_bat = team_bat[team_bat["PA"] >= min_pa]

        cols = safe_cols(team_bat, BATTING_DISPLAY_COLS)
        display_bat = team_bat[cols].sort_values("OPS", ascending=False) if "OPS" in cols else team_bat[cols]

        # Format percentage columns for readability
        for pct_col in ("BB%", "K%"):
            if pct_col in display_bat.columns and display_bat[pct_col].dtype == float:
                if display_bat[pct_col].dropna().max() <= 1.0:
                    display_bat = display_bat.copy()
                    display_bat[pct_col] = format_pct(display_bat[pct_col])

        st.dataframe(
            display_bat.reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(f"Showing {len(display_bat)} batters  ·  Min PA: {min_pa}")

    # ── Pitchers ─────────────────────────────────────────────────────────────
    with pit_tab:
        team_pit = filter_team(pitching, team_abbr)
        if team_pit.empty:
            st.warning("No pitching data available for this team / season.")
            return

        cols = safe_cols(team_pit, PITCHING_DISPLAY_COLS)
        display_pit = (
            team_pit[cols].sort_values("ERA", ascending=True)
            if "ERA" in cols
            else team_pit[cols]
        )

        st.dataframe(
            display_pit.reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(f"Showing {len(display_pit)} pitchers")


# ── Tab 2: Lineup Builder ─────────────────────────────────────────────────────

def render_lineup_tab(
    batting: pd.DataFrame,
    team_abbr: str,
    team_name: str,
    min_pa: int,
) -> None:
    st.subheader(f"📋 Lineup Builder — {team_name}")
    st.markdown(
        "Select **9 players** from the team roster to build your starting lineup. "
        "Players are listed in batting order."
    )

    team_bat = filter_team(batting, team_abbr)
    if team_bat.empty:
        st.warning("No batting data available for this team / season.")
        return

    if "PA" in team_bat.columns:
        team_bat = team_bat[team_bat["PA"] >= min_pa]

    if "Name" not in team_bat.columns:
        st.warning("Player name data is unavailable.")
        return

    player_names: list[str] = sorted(team_bat["Name"].dropna().unique().tolist())

    if len(player_names) < 9:
        st.info(
            f"Only {len(player_names)} players meet the current PA filter. "
            "Lower the Min PA slider to see more options."
        )

    selected: list[str] = st.multiselect(
        "Choose up to 9 starters",
        options=player_names,
        max_selections=9,
        placeholder="Start typing a player name…",
    )

    if not selected:
        st.info("👆 Select players above to build your lineup.")
        return

    # ── Lineup card ──────────────────────────────────────────────────────────
    lineup_data = team_bat[team_bat["Name"].isin(selected)].set_index("Name")

    rows = []
    for i, name in enumerate(selected):
        pos_label = LINEUP_POSITIONS[i] if i < len(LINEUP_POSITIONS) else f"#{i+1}"
        row: dict = {"Pos": pos_label, "Player": name}
        for col in ("PA", "AVG", "OBP", "SLG", "OPS", "HR", "RBI", "wOBA", "wRC+", "WAR"):
            if col in lineup_data.columns and name in lineup_data.index:
                row[col] = lineup_data.loc[name, col]
        rows.append(row)

    lineup_df = pd.DataFrame(rows)
    st.dataframe(lineup_df, use_container_width=True, hide_index=True)

    # ── Lineup summary metrics ────────────────────────────────────────────────
    st.markdown("### Lineup Summary")
    numeric_summary_cols = [c for c in ("AVG", "OBP", "SLG", "OPS", "wOBA", "wRC+", "WAR") if c in lineup_df.columns]

    if numeric_summary_cols:
        summary_cols = st.columns(len(numeric_summary_cols))
        for col_widget, metric in zip(summary_cols, numeric_summary_cols):
            vals = pd.to_numeric(lineup_df[metric], errors="coerce").dropna()
            if vals.empty:
                continue
            avg_val = vals.mean()
            total_val = vals.sum()
            if metric in ("WAR", "wRC+"):
                col_widget.metric(f"Total {metric}", f"{total_val:.1f}")
            else:
                col_widget.metric(f"Avg {metric}", f"{avg_val:.3f}")

    # ── Bar chart: OPS by batting order ──────────────────────────────────────
    if "OPS" in lineup_df.columns:
        st.markdown("### Lineup OPS by Batting Order")
        fig = px.bar(
            lineup_df,
            x="Player",
            y="OPS",
            color="OPS",
            color_continuous_scale="RdYlGn",
            text="OPS",
            labels={"OPS": "OPS"},
            title="OPS — Batting Order",
        )
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig.update_layout(
            xaxis_title="Batting Order",
            coloraxis_showscale=False,
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Radar chart for lineup players ───────────────────────────────────────
    available_radar = safe_cols(lineup_df, RADAR_METRICS)
    if len(available_radar) >= 3 and len(selected) >= 2:
        st.markdown("### Lineup Radar — Key Metrics")
        _render_radar(lineup_df, available_radar, selected)


def _render_radar(df: pd.DataFrame, metrics: list[str], players: list[str]) -> None:
    """Draw a radar / spider chart comparing lineup players."""
    fig = go.Figure()

    # Normalise each metric to 0–1 across all players in the lineup
    norm = df.copy()
    for m in metrics:
        col = pd.to_numeric(norm[m], errors="coerce")
        lo, hi = col.min(), col.max()
        if hi > lo:
            # For K%, lower is better — invert the normalisation
            if m == "K%":
                norm[m] = 1 - (col - lo) / (hi - lo)
            else:
                norm[m] = (col - lo) / (hi - lo)
        else:
            norm[m] = 0.5

    theta = metrics + [metrics[0]]  # close the polygon

    for player in players:
        row = norm[norm["Player"] == player]
        if row.empty:
            continue
        values = [float(row[m].iloc[0]) for m in metrics] + [float(row[metrics[0]].iloc[0])]
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=theta,
            fill="toself",
            name=player,
            opacity=0.6,
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        height=500,
        title="Normalised Metric Comparison (higher = better for all axes)",
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Tab 3: Performance Visualizations ────────────────────────────────────────

def render_viz_tab(
    batting: pd.DataFrame,
    pitching: pd.DataFrame,
    team_abbr: str,
    season: int,
) -> None:
    st.subheader("📊 Performance Visualizations")

    color = team_color(team_abbr)

    viz_tabs = st.tabs([
        "🏆 OPS Leaderboard",
        "📈 wOBA vs wRC+",
        "🎯 K% vs BB%",
        "💣 HR vs RBI",
        "⚾ Pitcher FIP",
    ])

    team_bat = filter_team(batting, team_abbr)
    team_pit = filter_team(pitching, team_abbr)

    # ── 1. OPS Leaderboard ───────────────────────────────────────────────────
    with viz_tabs[0]:
        if team_bat.empty or "OPS" not in team_bat.columns:
            st.warning("OPS data unavailable.")
        else:
            df_ops = team_bat.dropna(subset=["OPS"]).sort_values("OPS", ascending=True).tail(20)
            fig = px.bar(
                df_ops,
                x="OPS",
                y="Name",
                orientation="h",
                color="OPS",
                color_continuous_scale="Blues",
                text="OPS",
                title=f"Top 20 Players by OPS — {season}",
                labels={"OPS": "OPS", "Name": ""},
            )
            fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig.update_layout(coloraxis_showscale=False, height=560)
            st.plotly_chart(fig, use_container_width=True)

    # ── 2. wOBA vs wRC+ ──────────────────────────────────────────────────────
    with viz_tabs[1]:
        needed = {"wOBA", "wRC+", "Name"}
        if team_bat.empty or not needed.issubset(team_bat.columns):
            st.warning("wOBA / wRC+ data unavailable.")
        else:
            df_w = team_bat.dropna(subset=["wOBA", "wRC+"])
            if df_w.empty:
                st.warning("No data after dropping NaN values.")
            else:
                size_col = "PA" if "PA" in df_w.columns else None
                fig = px.scatter(
                    df_w,
                    x="wOBA",
                    y="wRC+",
                    text="Name",
                    size=size_col,
                    color_discrete_sequence=[color],
                    title=f"wOBA vs wRC+ — {season}",
                    hover_data=safe_cols(df_w, ["Name", "PA", "HR", "OPS"]),
                )
                fig.update_traces(textposition="top center", marker_opacity=0.75)
                fig.update_layout(height=520)
                st.plotly_chart(fig, use_container_width=True)

    # ── 3. K% vs BB% ─────────────────────────────────────────────────────────
    with viz_tabs[2]:
        needed = {"K%", "BB%", "Name"}
        if team_bat.empty or not needed.issubset(team_bat.columns):
            st.warning("K% / BB% data unavailable.")
        else:
            df_kb = team_bat.dropna(subset=["K%", "BB%"])
            if df_kb.empty:
                st.warning("No data after dropping NaN values.")
            else:
                # Normalise to percentages if stored as fractions
                for pct_c in ("K%", "BB%"):
                    if df_kb[pct_c].dropna().max() <= 1.0:
                        df_kb = df_kb.copy()
                        df_kb[pct_c] = df_kb[pct_c] * 100

                size_col = "PA" if "PA" in df_kb.columns else None
                fig = px.scatter(
                    df_kb,
                    x="K%",
                    y="BB%",
                    text="Name",
                    size=size_col,
                    color_discrete_sequence=[color],
                    title=f"Strikeout% vs Walk% — {season}",
                    labels={"K%": "Strikeout %", "BB%": "Walk %"},
                    hover_data=safe_cols(df_kb, ["Name", "PA", "wOBA", "OPS"]),
                )
                fig.update_traces(textposition="top center", marker_opacity=0.75)
                fig.update_layout(height=520)
                st.plotly_chart(fig, use_container_width=True)

    # ── 4. HR vs RBI ─────────────────────────────────────────────────────────
    with viz_tabs[3]:
        needed = {"HR", "RBI", "Name"}
        if team_bat.empty or not needed.issubset(team_bat.columns):
            st.warning("HR / RBI data unavailable.")
        else:
            df_hr = team_bat.dropna(subset=["HR", "RBI"])
            if df_hr.empty:
                st.warning("No data after dropping NaN values.")
            else:
                size_col = "PA" if "PA" in df_hr.columns else None
                fig = px.scatter(
                    df_hr,
                    x="HR",
                    y="RBI",
                    text="Name",
                    size=size_col,
                    color_discrete_sequence=[color],
                    title=f"Home Runs vs RBI — {season}",
                    hover_data=safe_cols(df_hr, ["Name", "PA", "SLG", "OPS"]),
                )
                fig.update_traces(textposition="top center", marker_opacity=0.75)
                fig.update_layout(height=520)
                st.plotly_chart(fig, use_container_width=True)

    # ── 5. Pitcher FIP leaderboard ────────────────────────────────────────────
    with viz_tabs[4]:
        if team_pit.empty or "FIP" not in team_pit.columns:
            st.warning("FIP data unavailable.")
        else:
            df_fip = team_pit.dropna(subset=["FIP"]).sort_values("FIP", ascending=False)
            if df_fip.empty:
                st.warning("No FIP data available.")
            else:
                fig = px.bar(
                    df_fip,
                    x="FIP",
                    y="Name",
                    orientation="h",
                    color="FIP",
                    color_continuous_scale="RdYlGn_r",
                    text="FIP",
                    title=f"Pitcher FIP (lower is better) — {season}",
                    labels={"FIP": "FIP", "Name": ""},
                    hover_data=safe_cols(df_fip, ["ERA", "xFIP", "IP", "SO", "WAR"]),
                )
                fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
                fig.update_layout(coloraxis_showscale=False, height=500)
                st.plotly_chart(fig, use_container_width=True)


# ── Main app entry point ──────────────────────────────────────────────────────

def main() -> None:
    # Sidebar controls
    season, team_name, team_abbr, min_pa = render_sidebar()

    # Header
    st.title("⚾ MLB Roster Dashboard")
    st.markdown(
        f"**Season:** {season}  |  **Team:** {team_name} `({team_abbr})`  |  "
        f"**Min PA filter:** {min_pa}"
    )
    st.markdown("---")

    # Load data with a spinner (cached after first load)
    with st.spinner(f"Loading {season} stats from FanGraphs via pybaseball…"):
        batting = load_batting_stats(season)
        pitching = load_pitching_stats(season)

    if batting.empty and pitching.empty:
        st.error(
            "⚠️ Could not load any data. "
            "This may be due to a network issue or the season not having started yet."
        )
        return

    # Top-level tabs
    tab_roster, tab_lineup, tab_viz = st.tabs([
        "🗒️ Roster Stats",
        "📋 Lineup Builder",
        "📊 Visualizations",
    ])

    with tab_roster:
        render_roster_tab(batting, pitching, team_abbr, team_name, min_pa)

    with tab_lineup:
        render_lineup_tab(batting, team_abbr, team_name, min_pa)

    with tab_viz:
        render_viz_tab(batting, pitching, team_abbr, season)


if __name__ == "__main__":
    main()
