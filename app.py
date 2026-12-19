"""Streamlit board.  Run with:  streamlit run app.py"""
from __future__ import annotations

import importlib.util
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from nba_board import data, db, demo, model, odds, pipeline
from nba_board.views import board_frame, fmt_line, ml_frame, pct

TOP_N = 6


def today_et():
    """Slate date in US Eastern time (the server clock is UTC)."""
    return datetime.now(ZoneInfo("America/New_York")).date()


st.set_page_config(page_title="NBA Prop Board", layout="wide")


@st.cache_data(ttl=3600, show_spinner=False)
def cached_logs(name: str):
    return data.fetch_player_logs(name)


# ---------- sidebar: mode + inputs ----------

has_nba_api = importlib.util.find_spec("nba_api") is not None
st.sidebar.title("NBA Prop Board")
mode = st.sidebar.radio(
    "Data mode", ["Live", "Demo (synthetic)"], index=0 if has_nba_api else 1,
    help="Demo uses made-up players and a separate database.",
)
demo_mode = mode.startswith("Demo")
if not demo_mode and not has_nba_api:
    st.sidebar.error("nba_api is not installed (pip install nba_api). Switch to Demo or install it.")
    st.stop()

conn = db.connect("nba_demo.db" if demo_mode else "nba_board.db")
game_day = st.sidebar.date_input("Slate date", value=today_et())
max_players = st.sidebar.number_input("Max players to analyze", 10, 120, 40, step=10,
                                      help="Most-traded Kalshi players first. Fewer = faster.")
include_flagged = st.sidebar.checkbox("Allow low-sample props on the board", value=False)
if demo_mode:
    st.sidebar.warning("Demo mode: synthetic data, saved to nba_demo.db only.")

ss = st.session_state
for key, default in [("kalshi_props", []), ("kalshi_ml", []), ("csv_lines", []), ("eval", None),
                     ("ml_eval", None), ("errors", [])]:
    ss.setdefault(key, default)

if not demo_mode:
    st.sidebar.subheader("Lines")
    st.sidebar.caption("Kalshi lines load automatically. Add PrizePicks, CSV or manual lines to include more.")
    pp_text = st.sidebar.text_area(
        "PrizePicks lines (one per line)", height=140,
        placeholder="Jalen Brunson, Points, 27.5\nNikola Jokic Rebs+Asts 20.5",
        help="Player, stat, line. Then tap Refresh picks.")
    pp_breakeven = st.sidebar.number_input(
        "PrizePicks break-even per pick (%)", 50.0, 70.0, 57.7, step=0.1,
        help="Used as the 'market price' for edge. 57.7% is about a 2-pick 3x entry; "
             "check your own entry's payout.")
    up = st.sidebar.file_uploader("Sportsbook lines CSV", type="csv",
                                  help="Columns: player, stat, line, over_odds, under_odds (American)")
    if up is not None:
        try:
            ss.csv_lines = odds.parse_csv_lines(up)
        except Exception as e:
            st.sidebar.error(f"CSV problem: {e}")
    st.sidebar.download_button("CSV template", odds.CSV_TEMPLATE, "lines_template.csv")

st.title("NBA Prop Board")
st.caption("Probabilities come from the model; a recommendation is only the side the model rates "
           "higher. Edge compares the model to the market price when one is available.")

manual_df = pd.DataFrame(columns=["player", "stat", "line", "over_odds", "under_odds"])
minutes_df = pd.DataFrame({"player": pd.Series(dtype=str), "expected_minutes": pd.Series(dtype=float)})
if not demo_mode:
    with st.expander("Manual lines and minutes overrides"):
        manual_df = st.data_editor(
            manual_df, num_rows="dynamic", key="manual",
            column_config={"stat": st.column_config.SelectboxColumn(options=model.ALL_STATS)},
        )
        st.caption("Optional: expected minutes (e.g. after injury news) rescale a player's projection.")
        minutes_df = st.data_editor(minutes_df, num_rows="dynamic", key="minutes")


def manual_lines() -> list[odds.PropLine]:
    out = []
    for r in manual_df.dropna(subset=["player", "stat", "line"]).itertuples(index=False):
        def px(v):
            return None if pd.isna(v) else odds.american_to_prob(float(v))
        out.append(odds.PropLine(str(r.player).strip(), str(r.stat).upper(), float(r.line),
                                 px(r.over_odds), px(r.under_odds), "manual"))
    return out


# ---------- run the model ----------

ss.setdefault("ran_mode", None)
ss.setdefault("notes", [])
refresh = st.button("Refresh picks", type="primary")
if refresh or ss.ran_mode != mode:          # runs automatically on first visit / mode change
    ss.ran_mode = mode
    ss.errors, ss.notes = [], []
    ss.eval = ss.ml_eval = None
    slate = game_day.isoformat()
    bar = None
    if demo_mode:
        lines = demo.demo_lines()
        games, nets = demo.demo_moneylines()
        logs_for = demo.demo_logs
    else:
        with st.spinner("Reading Kalshi markets…"):
            kprops, kgames, ss.notes = odds.fetch_kalshi_all()
        available = sorted({l.game_date for l in kprops if l.game_date} | {g.game_date for g in kgames})
        pp_lines, pp_skipped = odds.parse_pasted_lines(pp_text, pp_breakeven / 100)
        if pp_lines:
            ss.notes.append(f"PrizePicks: {len(pp_lines)} pasted lines")
        ss.notes += [f"Skipped \"{t}\": {why}" for t, why in pp_skipped]
        lines = pipeline.select_slate(kprops + ss.csv_lines + manual_lines() + pp_lines, slate, int(max_players))
        games = [g for g in kgames if g.game_date == slate]
        if (kprops or kgames) and not lines and not games:
            ss.notes.append(f"No Kalshi markets for {slate}. Dates available: {', '.join(available[:6])}. "
                            "Change the slate date in the sidebar.")
        nets = {}
        players = sorted({l.player for l in lines})
        progress = {"n": 0}
        bar = st.progress(0.0, text="Loading player game logs…") if players else None

        def logs_for(name: str):
            try:
                return cached_logs(name)
            except Exception as e:
                ss.errors.append(f"{name}: {type(e).__name__}: {e}")
                return None
            finally:
                progress["n"] += 1
                if bar is not None:
                    bar.progress(min(progress["n"] / len(players), 1.0),
                                 text=f"Game logs {progress['n']}/{len(players)}: {name}")

        if games:
            try:
                nets = data.fetch_team_net_ratings()
            except Exception as e:
                ss.errors.append(f"team ratings: {type(e).__name__}: {e}")

    overrides = {}
    for r in minutes_df.dropna().itertuples(index=False):
        overrides[str(r.player).strip()] = float(r.expected_minutes)

    if lines or games:
        ss.eval = pipeline.evaluate_lines(lines, logs_for, overrides) if lines else None
        ss.ml_eval = pipeline.evaluate_moneylines(games, nets) if games and nets else None
        if lines and ss.errors and ss.eval is not None and ss.eval["excluded"].all():
            ss.notes.append("Could not load game logs for any player. NBA.com may be blocking this host.")
    if bar is not None:
        bar.empty()

if ss.notes:
    with st.expander("What was loaded", expanded=ss.eval is None):
        for n in ss.notes:
            st.write("• " + n)
for e in ss.errors[:5]:
    st.warning(e)
if len(ss.errors) > 5:
    st.warning(f"…and {len(ss.errors) - 5} more game-log errors.")

# ---------- tabs ----------

tab_board, tab_all, tab_ml, tab_settle, tab_hist = st.tabs(
    ["Board", "All projections", "Moneylines", "Settle picks", "History"]
)
ev, ml = ss.eval, ss.ml_eval
top = pipeline.top_props(ev, TOP_N, include_flagged) if ev is not None else None

with tab_board:
    if top is None:
        st.info("No picks yet. Check \"What was loaded\" above, or tap **Refresh picks**.")
    elif top.empty:
        st.info("No props qualified (not enough game history, or everything was excluded). "
                "See the 'All projections' tab for reasons.")
    else:
        st.subheader(f"Top {len(top)} props by model probability")
        st.dataframe(board_frame(top), hide_index=True)
    if ml is not None and not ml.empty:
        st.subheader("Moneylines")
        st.dataframe(ml_frame(ml), hide_index=True)
        st.caption("Moneyline model is deliberately simple (recent point differential + home court). "
                   "Only picks with ≥3 pts of edge are marked recommended.")
    can_save = (top is not None and not top.empty) or (ml is not None and not ml.empty)
    if can_save and st.button("Save this board to history"):
        saved = skipped = 0
        if top is not None:
            for _, r in top.iterrows():
                ok = db.record_pick(conn, pipeline.prop_to_pick(r, game_day.isoformat()))
                saved, skipped = saved + ok, skipped + (not ok)
        if ml is not None and not ml.empty:
            for _, r in ml[ml.recommended].iterrows():
                ok = db.record_pick(conn, pipeline.ml_to_pick(r))
                saved, skipped = saved + ok, skipped + (not ok)
        st.success(f"Saved {saved} picks ({skipped} already on record).")

with tab_all:
    if ev is None:
        st.info("No projections yet. Tap **Refresh picks**.")
    else:
        ok = ev[~ev.excluded]
        if not ok.empty:
            st.dataframe(board_frame(ok.sort_values("p_win", ascending=False)), hide_index=True)
        bad = ev[ev.excluded]
        if not bad.empty:
            st.subheader("Excluded")
            st.dataframe(bad[["player", "stat", "line", "reason", "source"]], hide_index=True)

with tab_ml:
    if ml is None or ml.empty:
        st.info("No moneyline markets loaded (Kalshi fetch needed, plus team ratings from nba_api).")
    else:
        st.dataframe(ml_frame(ml), hide_index=True)

with tab_settle:
    pend = db.pending(conn)
    if not pend:
        st.info("Nothing pending.")
    for r in pend:
        c = st.columns([5, 2, 2, 1, 1, 1])
        label = (f"**{r['player']}** {r['stat']} {r['side']} {fmt_line(r['line'])}"
                 if r["kind"] == "prop" else f"**{r['player']}** moneyline")
        c[0].markdown(f"{label}  \n{r['game_date']} · model {pct(r['model_prob'])}")
        actual = c[1].number_input("Actual", value=None, step=1.0, key=f"act{r['id']}",
                                   label_visibility="collapsed", placeholder="actual stat") \
            if r["kind"] == "prop" else None
        if r["kind"] == "prop" and c[2].button("Settle from actual", key=f"auto{r['id']}"):
            if actual is None:
                st.warning("Enter the actual stat first.")
            else:
                db.settle(conn, r["id"], db.decide_result(r["side"], r["line"], actual), actual)
                st.rerun()
        for col, res in zip(c[3:], ["win", "loss", "push"]):
            if col.button(res.capitalize(), key=f"{res}{r['id']}"):
                db.settle(conn, r["id"], res, actual)
                st.rerun()

with tab_hist:
    perf = db.performance(conn)
    for label in ("all", "prop", "moneyline"):
        p = perf[label]
        st.markdown(f"**{label.capitalize()}**")
        m = st.columns(5)
        m[0].metric("Wins", p["wins"])
        m[1].metric("Losses", p["losses"])
        m[2].metric("Pushes", p["pushes"])
        m[3].metric("Pending", p["pending"])
        m[4].metric("Win rate", pct(p["win_rate"]) or "—", help="Wins ÷ (wins + losses); pushes excluded")
    hist = pd.DataFrame([dict(r) for r in db.history(conn)])
    if hist.empty:
        st.info("No picks recorded yet.")
    else:
        st.dataframe(hist, hide_index=True)
        st.download_button("Download history CSV", hist.to_csv(index=False), "nba_history.csv")
