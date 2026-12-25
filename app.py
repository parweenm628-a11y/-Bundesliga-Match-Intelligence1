import math
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# ------------------------------------------------------------
# Bundesliga Match Intelligence
# Data provider: OpenLigaDB (no PostgreSQL or DATABASE_URL needed)
# ------------------------------------------------------------

st.set_page_config(
    page_title="Bundesliga Match Intelligence",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "https://api.openligadb.de"
LEAGUE = "bl1"
REQUEST_TIMEOUT = 25


# ----------------------------- Styling -----------------------------
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
      .main-title {font-size:2.15rem; font-weight:800; margin-bottom:.15rem;}
      .subtitle {color: #9aa4b2; margin-bottom:1.25rem;}
      div[data-testid="stMetric"] {
        background: rgba(128,128,128,.08);
        border: 1px solid rgba(128,128,128,.18);
        padding: 14px 16px; border-radius: 12px;
      }
      .small-note {font-size:.85rem; color:#9aa4b2;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------- API helpers -----------------------------
def api_get(path: str):
    """Fetch JSON from OpenLigaDB and return useful error messages."""
    url = f"{API_BASE}{path}"
    try:
        response = requests.get(
            url,
            headers={"User-Agent": "Bundesliga-Match-Intelligence/1.0"},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        payload = response.json()
        if payload is None:
            return []
        return payload
    except requests.exceptions.Timeout:
        raise RuntimeError("OpenLigaDB did not respond before the timeout. Please retry.")
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        raise RuntimeError(
            f"OpenLigaDB returned HTTP {status}. Check the selected season or try again later."
        )
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Could not reach OpenLigaDB: {exc}")
    except ValueError:
        raise RuntimeError("OpenLigaDB returned a response that was not valid JSON.")


@st.cache_data(ttl=900, show_spinner=False)
def load_matches(season: int) -> pd.DataFrame:
    raw = api_get(f"/getmatchdata/{LEAGUE}/{season}")
    if not isinstance(raw, list):
        raise RuntimeError("The match endpoint did not return a list of matches.")

    rows = []
    for m in raw:
        m = m or {}
        t1 = m.get("team1") or {}
        t2 = m.get("team2") or {}
        group = m.get("group") or {}

        results = m.get("matchResults") or []
        # OpenLigaDB commonly uses resultTypeID=2 for the final result.
        final_candidates = [
            r for r in results
            if r and (r.get("resultTypeID") == 2 or "end" in str(r.get("resultName", "")).lower())
        ]
        if not final_candidates:
            final_candidates = results
        final_result = None
        if final_candidates:
            final_result = sorted(
                final_candidates,
                key=lambda x: x.get("resultOrderID") or 0
            )[-1]

        home_goals = final_result.get("pointsTeam1") if final_result else None
        away_goals = final_result.get("pointsTeam2") if final_result else None

        try:
            match_date = pd.to_datetime(m.get("matchDateTime"), errors="coerce")
        except Exception:
            match_date = pd.NaT

        rows.append({
            "match_id": m.get("matchID"),
            "date": match_date,
            "matchday": group.get("groupOrderID"),
            "round": group.get("groupName"),
            "home_team": t1.get("teamName", "Unknown"),
            "away_team": t2.get("teamName", "Unknown"),
            "home_score": home_goals,
            "away_score": away_goals,
            "finished": bool(m.get("matchIsFinished")),
            "venue": (m.get("location") or {}).get("locationStadium"),
            "city": (m.get("location") or {}).get("locationCity"),
            "goals": m.get("goals") or [],
            "raw_results": results,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.sort_values(["date", "match_id"], na_position="last").reset_index(drop=True)


@st.cache_data(ttl=900, show_spinner=False)
def load_table(season: int) -> pd.DataFrame:
    raw = api_get(f"/getbltable/{LEAGUE}/{season}")
    if not isinstance(raw, list):
        return pd.DataFrame()
    rows = []
    for item in raw:
        item = item or {}
        rows.append({
            "team": item.get("teamName", "Unknown"),
            "played": item.get("matches"),
            "won": item.get("won"),
            "drawn": item.get("draw"),
            "lost": item.get("lost"),
            "goals_for": item.get("goals"),
            "goals_against": item.get("opponentGoals"),
            "goal_difference": item.get("goalDiff"),
            "points": item.get("points"),
            "logo": item.get("teamIconURL"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        for col in ["played", "won", "drawn", "lost", "goals_for",
                    "goals_against", "goal_difference", "points"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.sort_values(
            ["points", "goal_difference", "goals_for"],
            ascending=[False, False, False],
            na_position="last",
        ).reset_index(drop=True)
        df.insert(0, "position", range(1, len(df) + 1))
    return df


def derive_table(matches: pd.DataFrame) -> pd.DataFrame:
    """Fallback standings calculated only from completed matches with scores."""
    finished = matches.dropna(subset=["home_score", "away_score"]).copy()
    teams = sorted(set(finished["home_team"]) | set(finished["away_team"]))
    stats = {
        t: {"played": 0, "won": 0, "drawn": 0, "lost": 0,
            "goals_for": 0, "goals_against": 0, "points": 0}
        for t in teams
    }
    for _, r in finished.iterrows():
        h, a = r["home_team"], r["away_team"]
        hs, aws = int(r["home_score"]), int(r["away_score"])
        for team, gf, ga in [(h, hs, aws), (a, aws, hs)]:
            stats[team]["played"] += 1
            stats[team]["goals_for"] += gf
            stats[team]["goals_against"] += ga
        if hs > aws:
            stats[h]["won"] += 1; stats[h]["points"] += 3
            stats[a]["lost"] += 1
        elif hs < aws:
            stats[a]["won"] += 1; stats[a]["points"] += 3
            stats[h]["lost"] += 1
        else:
            stats[h]["drawn"] += 1; stats[a]["drawn"] += 1
            stats[h]["points"] += 1; stats[a]["points"] += 1
    rows = []
    for team, s in stats.items():
        rows.append({"team": team, **s, "goal_difference": s["goals_for"] - s["goals_against"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(
        ["points", "goal_difference", "goals_for"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    df.insert(0, "position", range(1, len(df) + 1))
    return df


def completed_matches(matches: pd.DataFrame) -> pd.DataFrame:
    return matches.dropna(subset=["home_score", "away_score"]).copy()


def make_team_results(matches: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in completed_matches(matches).iterrows():
        hs, aws = int(r.home_score), int(r.away_score)
        rows.append({"team": r.home_team, "opponent": r.away_team,
                     "venue": "Home", "goals_for": hs, "goals_against": aws,
                     "result": "W" if hs > aws else ("D" if hs == aws else "L"),
                     "date": r.date})
        rows.append({"team": r.away_team, "opponent": r.home_team,
                     "venue": "Away", "goals_for": aws, "goals_against": hs,
                     "result": "W" if aws > hs else ("D" if aws == hs else "L"),
                     "date": r.date})
    return pd.DataFrame(rows)


# ----------------------------- Sidebar -----------------------------
st.sidebar.title("⚽ Match Intelligence")
st.sidebar.caption("Bundesliga analytics workspace")
st.sidebar.markdown("### Navigation")
page = st.sidebar.radio(
    "Choose a page",
    [
        "Overview",
        "Time Machine Table",
        "Team Profile",
        "Match Predictor",
        "Title Race",
        "Home Advantage Lab",
        "Model Report Card",
        "Data Health",
        "Match Explorer",
    ],
    label_visibility="collapsed",
)
season = st.sidebar.selectbox(
    "Bundesliga season (start year)",
    list(range(2026, 2014, -1)),
    index=list(range(2026, 2014, -1)).index(2024),
    help="For example, 2024 means the 2024/25 Bundesliga season.",
)
st.sidebar.caption("Data source: OpenLigaDB · PostgreSQL is not used")
if st.sidebar.button("Refresh API data", use_container_width=True):
    load_matches.clear()
    load_table.clear()
    st.rerun()


# ----------------------------- Load data -----------------------------
st.markdown('<div class="main-title">⚽ Bundesliga Match Intelligence</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="subtitle">Season {season}/{str(season + 1)[-2:]} · Match analytics powered by OpenLigaDB</div>',
    unsafe_allow_html=True,
)

try:
    with st.spinner("Loading Bundesliga data from OpenLigaDB..."):
        matches = load_matches(int(season))
        table = load_table(int(season))
    if matches.empty:
        st.warning("The API returned no matches for this season.")
        st.stop()
    if table.empty:
        table = derive_table(matches)
        st.info("Official table data was unavailable; standings below are calculated from completed match results.")
except RuntimeError as exc:
    st.error(str(exc))
    st.info(
        "This app now connects directly to OpenLigaDB. It does not require DATABASE_URL, "
        "a .env file, PostgreSQL, or database credentials. Check your internet connection and retry."
    )
    st.stop()

done = completed_matches(matches)
pending = matches[matches["home_score"].isna() | matches["away_score"].isna()]
team_results = make_team_results(matches)
teams = sorted(set(matches["home_team"]) | set(matches["away_team"]))


# ----------------------------- Pages -----------------------------
if page == "Overview":
    st.subheader("Season overview")
    total = len(matches)
    played = len(done)
    goals = int(done["home_score"].sum() + done["away_score"].sum()) if played else 0
    avg_goals = goals / played if played else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Scheduled matches", f"{total:,}")
    c2.metric("Completed matches", f"{played:,}")
    c3.metric("Goals scored", f"{goals:,}")
    c4.metric("Goals per match", f"{avg_goals:.2f}")

    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("#### League table")
        display_cols = [c for c in ["position", "team", "played", "won", "drawn",
                                    "lost", "goals_for", "goals_against",
                                    "goal_difference", "points"] if c in table.columns]
        st.dataframe(table[display_cols], use_container_width=True, hide_index=True)
    with right:
        st.markdown("#### Goals by matchday")
        if not done.empty and done["matchday"].notna().any():
            by_day = done.assign(total_goals=done.home_score + done.away_score)
            by_day = by_day.groupby("matchday", as_index=False)["total_goals"].sum()
            fig = px.bar(by_day, x="matchday", y="total_goals",
                         labels={"matchday": "Matchday", "total_goals": "Goals"},
                         title="Total goals per matchday")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Goal-by-matchday chart will appear when completed matchday data is available.")

    st.markdown("#### Latest completed matches")
    latest = done.sort_values("date", ascending=False).head(8).copy()
    if not latest.empty:
        latest["score"] = latest.apply(
            lambda r: f"{int(r.home_score)} – {int(r.away_score)}", axis=1
        )
        st.dataframe(latest[["date", "home_team", "score", "away_team", "round"]],
                     use_container_width=True, hide_index=True)


elif page == "Time Machine Table":
    st.subheader("Time Machine Table")
    st.caption("Review completed results in chronological order and filter by matchday or team.")
    matchdays = sorted(matches["matchday"].dropna().unique().tolist())
    selected_days = st.multiselect("Matchday", matchdays, default=[])
    selected_team = st.selectbox("Team filter", ["All teams"] + teams)
    view = matches.copy()
    if selected_days:
        view = view[view["matchday"].isin(selected_days)]
    if selected_team != "All teams":
        view = view[(view.home_team == selected_team) | (view.away_team == selected_team)]
    view["score"] = view.apply(
        lambda r: f"{int(r.home_score)} – {int(r.away_score)}"
        if pd.notna(r.home_score) and pd.notna(r.away_score) else "Not played",
        axis=1,
    )
    st.dataframe(view[["date", "matchday", "home_team", "score", "away_team", "finished"]],
                 use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered matches as CSV",
        view.drop(columns=["goals", "raw_results"], errors="ignore").to_csv(index=False).encode("utf-8"),
        file_name=f"bundesliga_{season}_matches.csv",
        mime="text/csv",
    )


elif page == "Team Profile":
    st.subheader("Team Profile")
    team = st.selectbox("Select a team", teams)
    team_games = team_results[team_results.team == team].sort_values("date") if not team_results.empty else pd.DataFrame()
    if team_games.empty:
        st.info("No completed matches are available for this team yet.")
    else:
        wins = int((team_games.result == "W").sum())
        draws = int((team_games.result == "D").sum())
        losses = int((team_games.result == "L").sum())
        scored = int(team_games.goals_for.sum())
        conceded = int(team_games.goals_against.sum())
        a, b, c, d, e = st.columns(5)
        a.metric("Played", len(team_games))
        b.metric("Wins", wins)
        c.metric("Draws", draws)
        d.metric("Losses", losses)
        e.metric("Goal difference", f"{scored - conceded:+d}")
        fig = px.line(team_games, x="date", y=["goals_for", "goals_against"],
                      markers=True, title=f"{team}: goals scored vs conceded",
                      labels={"value": "Goals", "date": "Date", "variable": "Measure"})
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("#### Match history")
        hist = team_games.copy()
        hist["score"] = hist.apply(lambda r: f"{r.goals_for} – {r.goals_against}", axis=1)
        st.dataframe(hist[["date", "venue", "opponent", "score", "result"]],
                     use_container_width=True, hide_index=True)


elif page == "Match Predictor":
    st.subheader("Match Predictor")
    st.warning("Exploratory estimate only — not betting advice and not a guaranteed result.")
    col1, col2 = st.columns(2)
    with col1:
        home = st.selectbox("Home team", teams, index=0)
    with col2:
        away_options = [t for t in teams if t != home]
        away = st.selectbox("Away team", away_options, index=0 if away_options else None)

    if home == away or not away_options:
        st.info("Choose two different teams.")
    else:
        if not team_results.empty:
            hdata = team_results[team_results.team == home]
            adata = team_results[team_results.team == away]
            league_home_avg = done.home_score.mean() if not done.empty else 1.4
            league_away_avg = done.away_score.mean() if not done.empty else 1.1
            home_attack = hdata[hdata.venue == "Home"].goals_for.mean()
            home_defence = hdata[hdata.venue == "Home"].goals_against.mean()
            away_attack = adata[adata.venue == "Away"].goals_for.mean()
            away_defence = adata[adata.venue == "Away"].goals_against.mean()
            home_attack = home_attack if pd.notna(home_attack) else league_home_avg
            home_defence = home_defence if pd.notna(home_defence) else league_away_avg
            away_attack = away_attack if pd.notna(away_attack) else league_away_avg
            away_defence = away_defence if pd.notna(away_defence) else league_home_avg
            exp_home = max(0.15, (home_attack / max(league_home_avg, .1)) *
                           (away_defence / max(league_home_avg, .1)) * league_home_avg)
            exp_away = max(0.15, (away_attack / max(league_away_avg, .1)) *
                           (home_defence / max(league_away_avg, .1)) * league_away_avg)

            def poisson_prob(lam, goals):
                return math.exp(-lam) * (lam ** goals) / math.factorial(goals)

            max_goals = 7
            matrix = [[poisson_prob(exp_home, i) * poisson_prob(exp_away, j)
                       for j in range(max_goals + 1)] for i in range(max_goals + 1)]
            p_home = sum(matrix[i][j] for i in range(max_goals + 1)
                         for j in range(max_goals + 1) if i > j)
            p_draw = sum(matrix[i][j] for i in range(max_goals + 1)
                         for j in range(max_goals + 1) if i == j)
            p_away = sum(matrix[i][j] for i in range(max_goals + 1)
                         for j in range(max_goals + 1) if i < j)
            x, y, z = st.columns(3)
            x.metric("Home win estimate", f"{p_home:.1%}")
            y.metric("Draw estimate", f"{p_draw:.1%}")
            z.metric("Away win estimate", f"{p_away:.1%}")
            st.write(f"Estimated goals: **{home} {exp_home:.2f} – {exp_away:.2f} {away}**")
            prob_df = pd.DataFrame({
                "Outcome": [f"{home} win", "Draw", f"{away} win"],
                "Estimated probability": [p_home, p_draw, p_away],
            })
            fig = px.bar(prob_df, x="Outcome", y="Estimated probability",
                         range_y=[0, 1], title="Model outcome estimates")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Method: simple independent Poisson model using season-to-date home/away scoring and conceding averages. Probabilities are approximate.")
        else:
            st.info("The predictor needs completed match results.")


elif page == "Title Race":
    st.subheader("Title Race")
    if table.empty:
        st.info("No standings are available for this season.")
    else:
        top_n = min(6, len(table))
        top = table.head(top_n).copy()
        fig = px.bar(top.sort_values("points"), x="points", y="team",
                     orientation="h", text="points",
                     title=f"Top {top_n} teams by points",
                     labels={"points": "Points", "team": "Team"})
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("#### Points and goal difference")
        fig2 = px.scatter(table, x="goal_difference", y="points", text="team",
                          size="goals_for" if "goals_for" in table else None,
                          title="League position landscape")
        fig2.update_traces(textposition="top center")
        st.plotly_chart(fig2, use_container_width=True)
        st.dataframe(table.drop(columns=["logo"], errors="ignore"),
                     use_container_width=True, hide_index=True)


elif page == "Home Advantage Lab":
    st.subheader("Home Advantage Lab")
    if done.empty:
        st.info("No completed match results are available yet.")
    else:
        home_wins = int((done.home_score > done.away_score).sum())
        draws_count = int((done.home_score == done.away_score).sum())
        away_wins = int((done.home_score < done.away_score).sum())
        total = len(done)
        c1, c2, c3 = st.columns(3)
        c1.metric("Home wins", f"{home_wins} ({home_wins/total:.1%})")
        c2.metric("Draws", f"{draws_count} ({draws_count/total:.1%})")
        c3.metric("Away wins", f"{away_wins} ({away_wins/total:.1%})")
        comparison = pd.DataFrame({
            "Venue": ["Home", "Away"],
            "Average goals": [done.home_score.mean(), done.away_score.mean()],
        })
        fig = px.bar(comparison, x="Venue", y="Average goals",
                     title="Average goals by venue", text_auto=".2f")
        st.plotly_chart(fig, use_container_width=True)
        outcome = pd.DataFrame({
            "Outcome": ["Home win", "Draw", "Away win"],
            "Matches": [home_wins, draws_count, away_wins],
        })
        fig2 = px.pie(outcome, names="Outcome", values="Matches",
                      title="Match outcomes")
        st.plotly_chart(fig2, use_container_width=True)


elif page == "Model Report Card":
    st.subheader("Model Report Card")
    st.markdown(
        """
        This page documents the simple match-estimation approach used in the Match Predictor.
        It is a baseline model, not a trained professional forecasting system.
        """
    )
    if done.empty:
        st.info("Model diagnostics will be available after completed matches are returned.")
    else:
        st.metric("Completed matches available", len(done))
        st.metric("Observed average total goals",
                  f"{(done.home_score + done.away_score).mean():.2f}")
        st.markdown("#### Model assumptions")
        st.write(
            "- Home and away goals are represented by separate Poisson distributions.\n"
            "- Expected goals use season-to-date home/away attack and defence averages.\n"
            "- The model does not include injuries, line-ups, transfers, weather, or bookmaker odds.\n"
            "- Small samples early in a season can make estimates unstable."
        )
        st.markdown("#### Data coverage")
        st.write(f"Season matches received: **{len(matches)}**")
        st.write(f"Matches with score data: **{len(done)}**")
        st.write(f"Matches without complete score data: **{len(pending)}**")


elif page == "Data Health":
    st.subheader("Data Health")
    total_rows = len(matches)
    health = pd.DataFrame({
        "Field": ["match_id", "date", "home_team", "away_team",
                  "home_score", "away_score", "matchday"],
        "Missing values": [
            int(matches[c].isna().sum()) for c in
            ["match_id", "date", "home_team", "away_team",
             "home_score", "away_score", "matchday"]
        ],
    })
    health["Missing %"] = (health["Missing values"] / max(total_rows, 1) * 100).round(1)
    a, b, c = st.columns(3)
    a.metric("Rows received", total_rows)
    b.metric("Completed scores", len(done))
    c.metric("Missing/incomplete scores", len(pending))
    st.dataframe(health, use_container_width=True, hide_index=True)
    st.markdown("#### Duplicate match IDs")
    duplicate_count = int(matches.match_id.duplicated().sum()) if "match_id" in matches else 0
    st.write(f"Duplicate IDs: **{duplicate_count}**")
    st.markdown("#### Data preview")
    st.dataframe(matches.drop(columns=["goals", "raw_results"], errors="ignore").head(30),
                 use_container_width=True, hide_index=True)


elif page == "Match Explorer":
    st.subheader("Match Explorer")
    match_ids = matches.match_id.dropna().tolist()
    if not match_ids:
        st.info("No match IDs were returned by the API.")
    else:
        chosen_id = st.selectbox("Choose a match ID", match_ids)
        selected = matches[matches.match_id == chosen_id].iloc[0]
        st.markdown(f"### {selected.home_team} vs {selected.away_team}")
        st.caption(f"{selected.date} · {selected.round or 'Matchday not specified'}")
        if pd.notna(selected.home_score) and pd.notna(selected.away_score):
            st.markdown(
                f"<div style='font-size:2.5rem;font-weight:800;text-align:center;'>"
                f"{int(selected.home_score)} &nbsp; – &nbsp; {int(selected.away_score)}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("This match does not have a complete result yet.")
        if selected.venue or selected.city:
            st.write(f"**Venue:** {selected.venue or 'Not provided'} · {selected.city or ''}")
        goals = selected.goals or []
        if goals:
            goal_rows = []
            for g in goals:
                goal_rows.append({
                    "Team": g.get("goalGetterName") or g.get("teamName") or "",
                    "Scorer": g.get("goalGetterName", "Not provided"),
                    "Minute": g.get("matchMinute"),
                    "Score": f"{g.get('scoreTeam1', '')} – {g.get('scoreTeam2', '')}",
                })
            st.markdown("#### Goals")
            st.dataframe(pd.DataFrame(goal_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No goal-event details were supplied for this match.")
        with st.expander("Raw API result details"):
            st.json(selected.raw_results)


st.markdown("---")
st.markdown(
    '<div class="small-note">Source: OpenLigaDB community football data. '
    'This app reads data from the API at runtime and does not connect to PostgreSQL.</div>',
    unsafe_allow_html=True,
)
