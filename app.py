import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="IPL Analytics 2008–2020", page_icon="🏏", layout="wide")
st.title("🏏 IPL Analytics Dashboard (2008–2020)")
st.caption("Data source: Kaggle IPL Complete Dataset (2008–2020). Upload your CSVs or place matches.csv & deliveries.csv in the same folder.")

# -----------------------
# Data loading + caching
# -----------------------
@st.cache_data(show_spinner=False)
def load_csv(path: str):
    return pd.read_csv(path)

def normalize_team_names(series: pd.Series) -> pd.Series:
    # Unify team names across seasons (common aliases—extend if needed)
    mapping = {
        "Delhi Daredevils": "Delhi Capitals",
        "Kings XI Punjab": "Punjab Kings",
        "Rising Pune Supergiants": "Rising Pune Supergiant"
    }
    return series.replace(mapping)

with st.sidebar:
    st.header("Data")
    m_file = st.file_uploader("Upload matches.csv", type=["csv"])
    d_file = st.file_uploader("Upload deliveries.csv", type=["csv"])
    use_defaults = st.toggle("Use local files if uploads are empty", value=True)

if m_file is not None and d_file is not None:
    matches = pd.read_csv(m_file)
    deliveries = pd.read_csv(d_file)
elif use_defaults:
    matches = load_csv("matches.csv")
    deliveries = load_csv("deliveries.csv")
else:
    st.error("Please upload both files or enable local file option.")
    st.stop()

# Basic cleanup / normalization
for col in ["team1", "team2", "winner", "toss_winner"]:
    if col in matches.columns:
        matches[col] = normalize_team_names(matches[col].astype(str))
if "batting_team" in deliveries.columns:
    deliveries["batting_team"] = normalize_team_names(deliveries["batting_team"].astype(str))
if "bowling_team" in deliveries.columns:
    deliveries["bowling_team"] = normalize_team_names(deliveries["bowling_team"].astype(str))

# Some datasets name columns slightly differently; ensure presence
# (Kaggle files typically have these columns—but guard lightly)
if "season" not in matches.columns:
    # fallback: infer from 'date' if needed
    if "date" in matches.columns:
        matches["season"] = pd.to_datetime(matches["date"]).dt.year
    else:
        st.warning("`season` column missing; some charts may not render.")
        matches["season"] = np.nan

# Sidebar filters
with st.sidebar:
    st.header("Filters")
    all_seasons = sorted(matches["season"].dropna().unique().tolist())
    season_sel = st.multiselect("Season(s)", all_seasons, default=all_seasons)
    teams_all = sorted(
        set(matches["team1"].dropna()).union(set(matches["team2"].dropna()))
    )
    team_filter = st.selectbox("Focus Team (optional)", ["All"] + teams_all, index=0)

# Apply filters
mview = matches.copy()
if season_sel:
    mview = mview[mview["season"].isin(season_sel)]

if team_filter != "All":
    mview = mview[(mview["team1"] == team_filter) | (mview["team2"] == team_filter)]
dview = deliveries.copy()
if season_sel:
    if "match_id" in deliveries.columns and "id" in matches.columns:
        # Some IPL datasets use 'id' for match id in matches, and deliveries has 'match_id'
        valid_ids = matches[matches["season"].isin(season_sel)]["id"].unique()
        dview = dview[dview["match_id"].isin(valid_ids)]
    elif "season" in deliveries.columns:
        dview = dview[dview["season"].isin(season_sel)]

# -----------------------
# KPI Overview
# -----------------------
col1, col2, col3, col4 = st.columns(4)
n_matches = len(mview)
n_seasons = mview["season"].nunique()
n_teams = len(set(mview["team1"]).union(set(mview["team2"])))
n_venues = mview["venue"].nunique() if "venue" in mview.columns else np.nan

col1.metric("Matches", n_matches)
col2.metric("Seasons", n_seasons)
col3.metric("Teams", n_teams)
col4.metric("Venues", n_venues if not pd.isna(n_venues) else 0)

st.divider()

# -----------------------
# Tabs
# -----------------------
tab_overview, tab_teams, tab_players, tab_overs, tab_toss, tab_venues, tab_h2h = st.tabs(
    ["Overview", "Teams", "Players", "Overs", "Toss & Result", "Venues", "Head-to-Head"]
)

# -----------------------
# Overview
# -----------------------
with tab_overview:
    left, right = st.columns([1.2, 1])
    with left:
        # Matches per season
        season_counts = (
            mview.groupby("season")["id"].count()
            if "id" in mview.columns
            else mview.groupby("season").size()
        ).reset_index(name="matches")
        if not season_counts.empty:
            fig = px.line(season_counts, x="season", y="matches", markers=True,
                          title="Matches per Season")
            st.plotly_chart(fig, use_container_width=True)
    with right:
        # Toss decision distribution
        if "toss_decision" in mview.columns:
            toss_dist = mview["toss_decision"].value_counts().reset_index()
            toss_dist.columns = ["decision", "count"]
            fig = px.pie(toss_dist, names="decision", values="count", title="Toss Decision")
            st.plotly_chart(fig, use_container_width=True)

    # Highest win by runs (top 10)
    if "win_by_runs" in mview.columns:
        top_runs = mview.sort_values("win_by_runs", ascending=False).head(10)
        if not top_runs.empty:
            fig = px.bar(
                top_runs,
                x="win_by_runs", 
                y=top_runs.apply(lambda r: f'{r.get("winner","")} vs {r.get("team1","")} / {r.get("team2","")}', axis=1),
                orientation="h",
                title="Top 10 Win Margins (Runs)"
            )
            st.plotly_chart(fig, use_container_width=True)

# -----------------------
# Teams
# -----------------------
with tab_teams:
    # Total wins by team
    if "winner" in mview.columns:
        wins = mview["winner"].value_counts().reset_index()
        wins.columns = ["team", "wins"]
        fig = px.bar(wins, x="team", y="wins", title="Total Wins by Team")
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)

    # Toss winner that also won match
    if {"toss_winner", "winner"}.issubset(mview.columns):
        mview["toss_win_match_win"] = mview["toss_winner"] == mview["winner"]
        summary = mview["toss_win_match_win"].value_counts().reset_index()
        summary.columns = ["toss_win_equals_match_win", "count"]
        summary["label"] = summary["toss_win_equals_match_win"].map({True: "Yes", False: "No"})
        fig = px.pie(summary, names="label", values="count", title="Does Winning Toss Help?")
        st.plotly_chart(fig, use_container_width=True)

# -----------------------
# Players (from deliveries)
# -----------------------
with tab_players:
    if not dview.empty and {"batsman_runs", "batsman"}.issubset(dview.columns):
        top_runs = (
            dview.groupby("batsman")["batsman_runs"].sum()
            .sort_values(ascending=False).head(15).reset_index()
        )
        fig = px.bar(top_runs, x="batsman_runs", y="batsman",
                     orientation="h", title="Top Run Scorers (Total)")
        st.plotly_chart(fig, use_container_width=True)

    # Wickets (dismissal_kind not null) – exclude run-out credited to fielders sometimes
    if not dview.empty and {"dismissal_kind", "bowler"}.issubset(dview.columns):
        wk = dview[dview["dismissal_kind"].notna()]
        top_wkts = (
            wk.groupby("bowler")["dismissal_kind"].count()
            .sort_values(ascending=False).head(15).reset_index()
        )
        top_wkts.columns = ["bowler", "wickets"]
        fig = px.bar(top_wkts, x="wickets", y="bowler",
                     orientation="h", title="Top Wicket Takers (Dismissals)")
        st.plotly_chart(fig, use_container_width=True)

    # Strike rate leaders (min balls faced)
    if not dview.empty and {"batsman_runs", "batsman", "wide_runs"}.issubset(dview.columns):
        balls_faced = dview[dview["wide_runs"] == 0].groupby("batsman")["ball"].count()
        runs_scored = dview.groupby("batsman")["batsman_runs"].sum()
        stats = pd.DataFrame({
            "balls": balls_faced,
            "runs": runs_scored
        }).dropna()
        stats["strike_rate"] = stats["runs"] / stats["balls"] * 100
        min_balls = st.slider("Min Balls Faced (Strike Rate Table)", 200, 2000, 400, 50)
        sr_tbl = stats[stats["balls"] >= min_balls].sort_values("strike_rate", ascending=False).head(20)
        st.dataframe(sr_tbl.reset_index().rename(columns={"index": "batsman"}), use_container_width=True)

# -----------------------
# Overs: Powerplay / Middle / Death
# -----------------------
with tab_overs:
    if not dview.empty and "over" in dview.columns:
        def over_type(o):
            if o <= 6: return "Powerplay (1-6)"
            if o >= 16: return "Death (16-20)"
            return "Middle (7-15)"
        over_map = dview["over"].apply(over_type)
        avg_runs = dview.assign(over_type=over_map).groupby("over_type")["total_runs"].mean().reset_index()
        fig = px.bar(avg_runs, x="over_type", y="total_runs",
                     title="Average Runs per Over Type")
        st.plotly_chart(fig, use_container_width=True)

        # Run rate by over number
        rr_by_over = dview.groupby("over")["total_runs"].mean().reset_index()
        fig = px.line(rr_by_over, x="over", y="total_runs", markers=True, title="Average Runs per Over (All Matches)")
        st.plotly_chart(fig, use_container_width=True)

# -----------------------
# Toss & Result
# -----------------------
with tab_toss:
    if {"toss_decision", "winner", "toss_winner"}.issubset(mview.columns):
        # Win rate when choosing bat/field
        df = mview.copy()
        df["won_after_toss"] = df["toss_winner"] == df["winner"]
        win_rate = (
            df.groupby("toss_decision")["won_after_toss"]
            .mean().reset_index().rename(columns={"won_after_toss": "win_rate"})
        )
        win_rate["win_rate"] = (win_rate["win_rate"] * 100).round(1)
        fig = px.bar(win_rate, x="toss_decision", y="win_rate",
                     title="Win % when choosing Bat vs Field after Toss")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(win_rate)

# -----------------------
# Venues
# -----------------------
with tab_venues:
    if "venue" in mview.columns:
        top_venues = mview["venue"].value_counts().head(20).reset_index()
        top_venues.columns = ["venue", "matches"]
        fig = px.bar(top_venues, x="matches", y="venue", orientation="h",
                     title="Top Venues by Matches Hosted")
        st.plotly_chart(fig, use_container_width=True)

        if "winner" in mview.columns:
            st.subheader("Venue Bias (Wins per Venue-Top Team)")
            venue_team = mview.groupby(["venue", "winner"]).size().reset_index(name="wins")
            # For each venue, show the team with most wins there
            idx = venue_team.groupby("venue")["wins"].idxmax()
            top_by_venue = venue_team.loc[idx].sort_values("wins", ascending=False)
            st.dataframe(top_by_venue.reset_index(drop=True), use_container_width=True)

# -----------------------
# Head-to-Head
# -----------------------
with tab_h2h:
    if "winner" in mview.columns:
        teams_list = sorted(teams_all)
        c1, c2 = st.columns(2)
        with c1:
            t1 = st.selectbox("Team A", teams_list, index=0, key="h2h_t1")
        with c2:
            t2 = st.selectbox("Team B", [t for t in teams_list if t != t1], index=0, key="h2h_t2")

        subset = matches[
            ((matches["team1"] == t1) & (matches["team2"] == t2)) |
            ((matches["team1"] == t2) & (matches["team2"] == t1))
        ]
        subset = subset[subset["season"].isin(season_sel)] if season_sel else subset

        if not subset.empty:
            w_a = (subset["winner"] == t1).sum()
            w_b = (subset["winner"] == t2).sum()
            st.subheader(f"H2H: {t1} {w_a} – {w_b} {t2}")
            # Timeline of winners
            if "date" in subset.columns:
                try:
                    df_plot = subset.copy()
                    df_plot["date"] = pd.to_datetime(df_plot["date"])
                    fig = px.scatter(df_plot.sort_values("date"), x="date", y="winner",
                                     color="winner", title="H2H Winners Over Time",
                                     hover_data=["venue"])
                    st.plotly_chart(fig, use_container_width=True)
                except Exception:
                    pass
            st.dataframe(subset[["season", "date", "venue", "team1", "team2", "winner"]], use_container_width=True)
        else:
            st.info("No H2H matches for the selected filters.")

st.caption("Tip: If charts look off, ensure you’re using the original Kaggle files: matches.csv & deliveries.csv.")
