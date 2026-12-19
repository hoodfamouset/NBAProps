import numpy as np
import pandas as pd
import pytest
from scipy import stats

from nba_board import data, db, demo, model, odds, pipeline, views


def make_logs(n=40, pts=20.0, sd=5.0, mins=32.0, seed=0, **extra):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "GAME_DATE": pd.date_range(end="2026-12-18", periods=n)[::-1],
        "SEASON": "2026-27",
        "MIN": np.full(n, mins),
        "PTS": rng.normal(pts, sd, n).round().clip(0),
        "REB": rng.poisson(5, n), "AST": rng.poisson(4, n), "FG3M": rng.poisson(2, n),
        "STL": rng.poisson(1, n), "BLK": rng.poisson(0.5, n), "TOV": rng.poisson(2, n),
    })
    for k, v in extra.items():
        df[k] = v
    return df


# ---------- weighting ----------

def test_weights_sum_to_one():
    assert sum(model.WEIGHTS.values()) == pytest.approx(1.0)


def test_constant_series_projects_constant():
    mu, _ = model.weighted_projection([10.0] * 40)
    assert mu == pytest.approx(10.0)


def test_weighted_projection_matches_hand_calc():
    # 40 games, most recent first: 5x20, 5x10, 10x0, 10x0, 10x5 -> check each window
    v = [20] * 5 + [10] * 5 + [0] * 10 + [0] * 10 + [5] * 10
    mu, parts = model.weighted_projection(v)
    assert parts["last5"] == 20 and parts["g6_10"] == 10 and parts["rest"] == 5
    median = np.median(v)
    expected = 0.30 * 20 + 0.18 * 10 + 0.16 * 0 + 0.10 * 0 + 0.14 * 5 + 0.12 * median
    assert mu == pytest.approx(expected)


def test_missing_window_is_ineligible_not_redistributed():
    with pytest.raises(model.MissingWindowError) as e:
        model.weighted_projection([10.0] * 7)
    assert e.value.missing == ["g11_20", "g21_30", "rest"]
    p = model.project(make_logs(n=25), "X", "PTS")      # no games beyond the last 30
    assert p.excluded and "rest" in p.reason
    assert not model.project(make_logs(n=31), "X", "PTS").excluded


# ---------- distributions & probabilities ----------

@pytest.mark.parametrize("stat", ["PTS", "PRA", "REB", "AST", "FG3M", "STL", "BLK", "TOV"])
@pytest.mark.parametrize("line", [0.5, 1.0, 4.5, 5.0, 12.5, 20.0])
def test_probabilities_sum_to_one(stat, line):
    p = model.project(make_logs(), "X", stat)
    pr = model.prop_probabilities(p, line)
    assert sum(pr.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(v >= -1e-12 for v in pr.values())


def test_half_line_has_no_push_integer_line_does():
    p = model.project(make_logs(), "X", "PTS")
    assert model.prop_probabilities(p, 19.5)["push"] == 0.0
    assert model.prop_probabilities(p, 20.0)["push"] > 0.0


def test_distribution_selection():
    logs = make_logs()
    assert model.project(logs, "X", "PTS").dist == "normal"
    assert model.project(logs, "X", "PRA").dist == "normal"
    # Low-variance rebounds (alternating 4/6, var ~1 < mean 5) -> Poisson fallback
    low = make_logs()
    low["REB"] = np.tile([4, 6], 20)
    pl = model.project(low, "X", "REB")
    assert pl.dist == "poisson" and pl.var == pl.mu
    # Heavily overdispersed assists -> negative binomial
    rng = np.random.default_rng(1)
    logs2 = make_logs()
    logs2["AST"] = np.where(rng.random(40) < 0.5, 1, 12)
    p = model.project(logs2, "X", "AST")
    assert p.dist == "negbin" and p.var > model.POISSON_VAR_RATIO * p.mu


def test_poisson_probabilities_match_scipy():
    p = model.Projection("X", "REB", mu=4.0, var=4.0, dist="poisson", n_games=30)
    pr = model.prop_probabilities(p, 4.0)
    assert pr["push"] == pytest.approx(stats.poisson.pmf(4, 4.0))
    assert pr["over"] == pytest.approx(1 - stats.poisson.cdf(4, 4.0))


def test_negbin_recovers_mean_and_variance():
    mu, var = 6.0, 14.0
    n = mu**2 / (var - mu)
    p = n / (n + mu)
    assert stats.nbinom.mean(n, p) == pytest.approx(mu)
    assert stats.nbinom.var(n, p) == pytest.approx(var)
    proj = model.Projection("X", "AST", mu=mu, var=var, dist="negbin", n_games=30)
    # P(X<=k) from our cdf must equal scipy's for the same parameters
    assert model.cdf(proj, 5) == pytest.approx(stats.nbinom.cdf(5, n, p))


def test_normal_continuity_correction():
    p = model.Projection("X", "PTS", mu=20.0, var=25.0, dist="normal", n_games=30)
    # Line exactly at the mean: over ~= under (symmetric), push is one integer's mass
    pr = model.prop_probabilities(p, 20.0)
    assert pr["over"] == pytest.approx(pr["under"])
    assert pr["push"] == pytest.approx(stats.norm.pdf(0, scale=5) , rel=0.02)


def test_projection_direction():
    p = model.project(make_logs(pts=25), "X", "PTS")
    pr = model.prop_probabilities(p, 20.5)
    assert pr["over"] > 0.8 > pr["under"]


# ---------- sample size / minutes ----------

def test_low_sample_excluded_and_flagged():
    assert model.project(make_logs(n=5), "X", "PTS").excluded
    thin = model.project(make_logs(n=33), "X", "PTS")     # only 3 games beyond last 30
    assert not thin.excluded and any("thin history" in f for f in thin.flags)
    assert model.project(make_logs(n=40), "X", "PTS").flags == []


def test_minutes_adjustment_scales_mean_only_and_clips():
    logs = make_logs(mins=30.0)
    base = model.project(logs, "X", "PTS")
    up = model.project(logs, "X", "PTS", expected_minutes=36.0)
    assert up.mu == pytest.approx(base.mu * 1.2)
    assert up.var == pytest.approx(base.var)              # variance is not rescaled
    assert model.project(logs, "X", "PTS", expected_minutes=300.0).minutes_ratio == 1.35
    assert model.project(logs, "X", "PTS", expected_minutes=1.0).minutes_ratio == 0.65


def test_season_median_uses_latest_season_only():
    logs = make_logs(n=40)
    logs.loc[20:, "SEASON"] = "2025-26"
    logs.loc[20:, "PTS"] = 100.0  # last season: huge numbers
    p = model.project(logs, "X", "PTS")
    assert p.components["season_median"] < 50  # not contaminated by 2025-26


def test_unsupported_stat_excluded():
    assert model.project(make_logs(), "X", "XYZ").excluded


# ---------- moneyline ----------

def test_moneyline_prob():
    assert model.moneyline_home_prob(0, 0) > 0.5            # home court
    assert model.moneyline_home_prob(8, -4) > 0.85
    assert 0 < model.moneyline_home_prob(-20, 20) < 0.1


# ---------- database ----------

def test_db_roundtrip_and_performance():
    conn = db.connect(":memory:")
    pick = dict(game_date="2026-12-19", kind="prop", player="A", stat="PTS", side="over",
                line=20.5, model_prob=0.7, source="manual")
    assert db.record_pick(conn, pick) is True
    assert db.record_pick(conn, pick) is False           # no duplicates
    db.record_pick(conn, {**pick, "player": "B", "line": 10.0})
    db.record_pick(conn, {**pick, "player": "C"})
    rows = {r["player"]: r["id"] for r in db.history(conn)}
    db.settle(conn, rows["A"], "win", 24)
    db.settle(conn, rows["B"], "push", 10)
    perf = db.performance(conn)["all"]
    assert (perf["wins"], perf["losses"], perf["pushes"], perf["pending"]) == (1, 0, 1, 1)
    assert perf["win_rate"] == 1.0
    db.settle(conn, rows["C"], "loss", 18)
    assert db.performance(conn)["all"]["win_rate"] == 0.5   # pushes excluded
    with pytest.raises(ValueError):
        db.settle(conn, rows["C"], "maybe")


def test_decide_result():
    assert db.decide_result("over", 20.5, 21) == "win"
    assert db.decide_result("over", 20.5, 20) == "loss"
    assert db.decide_result("under", 20.5, 20) == "win"
    assert db.decide_result("over", 20, 20) == "push"
    assert db.decide_result("under", 20, 20) == "push"


# ---------- odds parsing ----------

def test_american_to_prob():
    assert odds.american_to_prob(-110) == pytest.approx(110 / 210)
    assert odds.american_to_prob(150) == pytest.approx(0.4)


def test_kalshi_helpers():
    assert odds.parse_event_ticker("KXNBAGAME-26APR18ATLNYK") == ("2026-04-18", "ATL", "NYK")
    assert odds.parse_event_ticker("garbage") is None
    assert odds._dollars({"yes_ask_dollars": "0.6200"}, "yes_ask") == 0.62
    assert odds._dollars({"yes_ask": 62}, "yes_ask") == 0.62
    assert odds._dollars({}, "yes_ask") is None
    m = {"yes_sub_title": "Jalen Brunson: 30+", "yes_ask_dollars": "0.41",
         "no_ask_dollars": "0.61", "close_time": "2026-12-20T03:00:00Z"}
    pl = odds.parse_player_market(m, "PTS")
    assert (pl.player, pl.line, pl.over_price, pl.under_price) == ("Jalen Brunson", 29.5, 0.41, 0.61)
    assert odds.parse_player_market({"yes_sub_title": "Will it rain"}, "PTS") is None


def test_csv_parsing():
    csv = "player,stat,line,over_odds,under_odds\nA B,pts,22.5,-115,-105\nC D,REB,8.5,,\n"
    lines = odds.parse_csv_lines(csv)
    assert lines[0].stat == "PTS" and lines[0].over_price == pytest.approx(115 / 215)
    assert lines[1].over_price is None
    with pytest.raises(ValueError):
        odds.parse_csv_lines("player,line\nA,1\n")


# ---------- pipeline ----------

def test_pipeline_end_to_end_with_demo_data():
    lines = demo.demo_lines()
    df = pipeline.evaluate_lines(lines, demo.demo_logs)
    assert len(df) == len(lines)
    nobody = df[df.player == "Nobody Real"].iloc[0]
    assert nobody.excluded and "no game log" in nobody.reason
    top = pipeline.top_props(df, 6)
    assert len(top) <= 6 and top.p_win.is_monotonic_decreasing
    assert not top.duplicated(subset=["player", "stat"]).any()
    assert (top.p_win >= 0.5).all()                       # we always pick the better side


def test_top_props_excludes_flagged_unless_asked():
    short = make_logs(n=33, pts=30)
    df = pipeline.evaluate_lines([odds.PropLine("S", "PTS", 15.5)], lambda p: short)
    assert df.iloc[0]["flags"] and pipeline.top_props(df).empty
    assert len(pipeline.top_props(df, include_flagged=True)) == 1


def test_minutes_override_flows_through_pipeline():
    logs = make_logs(mins=30)
    line = [odds.PropLine("P", "PTS", 20.5)]
    base = pipeline.evaluate_lines(line, lambda p: logs).iloc[0]
    boosted = pipeline.evaluate_lines(line, lambda p: logs, {"P": 36.0}).iloc[0]
    assert boosted.mu > base.mu


def test_edge_uses_price_of_chosen_side():
    logs = make_logs(pts=30)  # strongly over a 20.5 line
    ln = [odds.PropLine("P", "PTS", 20.5, over_price=0.80, under_price=0.25)]
    r = pipeline.evaluate_lines(ln, lambda p: logs).iloc[0]
    assert r.side == "over" and r.edge == pytest.approx(r.p_win - 0.80)


def test_moneyline_recommendation():
    games, nets = demo.demo_moneylines()
    df = pipeline.evaluate_moneylines(games, nets)
    g1 = df[df.home == "BBB"].iloc[0]
    assert g1.pick in ("AAA", "BBB") and 0.5 <= g1.model_prob <= 1
    assert isinstance(bool(g1.recommended), bool)
    # unknown teams are skipped, not guessed
    assert pipeline.evaluate_moneylines(games, {}).empty


# ---------- views ----------

def test_board_frame_flags_column_holds_text_not_pandas_attribute():
    short = make_logs(n=33, pts=30)
    df = pipeline.evaluate_lines([odds.PropLine("S", "PTS", 15.5, 0.5, 0.5)], lambda p: short)
    top = pipeline.top_props(df, include_flagged=True)
    out = views.board_frame(top)
    assert out["Flags"].iloc[0].startswith("thin history")
    assert out["Pick"].iloc[0] == "Over 15.5" and out["Games"].iloc[0] == 33
    assert out["Win %"].iloc[0].endswith("%")


def test_ml_frame_renders():
    games, nets = demo.demo_moneylines()
    out = views.ml_frame(pipeline.evaluate_moneylines(games, nets))
    assert list(out["Game"]) == ["AAA @ BBB", "CCC @ DDD"]
    assert set(out["Recommended"]) <= {"✅ yes", "lean only"}


# ---------- slate selection & Kalshi aggregate ----------

class _Resp:
    def __init__(self, payload, fail=False):
        self.payload, self.fail = payload, fail

    def raise_for_status(self):
        if self.fail:
            import requests
            raise requests.HTTPError("boom")

    def json(self):
        return self.payload


class _FakeSession:
    """Serves canned Kalshi markets per series ticker."""
    def __init__(self, by_series, failing=()):
        self.by_series, self.failing = by_series, set(failing)

    def get(self, url, params=None, timeout=None):
        series = params["series_ticker"]
        return _Resp({"markets": self.by_series.get(series, []), "cursor": ""}, series in self.failing)


def _pts(name, n, price, volume, event="KXNBAPTS-26DEC19NYKBOS"):
    return {"event_ticker": event, "yes_sub_title": f"{name}: {n}+", "yes_ask_dollars": price,
            "no_ask_dollars": f"{1 - float(price):.2f}", "volume": volume}


def test_player_market_date_and_volume_from_event_ticker():
    pl = odds.parse_player_market(_pts("A B", 20, "0.50", 120), "PTS")
    assert pl.game_date == "2026-12-19" and pl.volume == 120 and pl.line == 19.5


def test_team_alias_normalised():
    assert odds.parse_event_ticker("KXNBAGAME-26DEC19PHOBRK") == ("2026-12-19", "PHX", "BKN")


def test_fetch_kalshi_all_aggregates_and_reports_failures():
    sess = _FakeSession({
        "KXNBAPTS": [_pts("A B", 20, "0.50", 10), _pts("A B", 25, "0.30", 5),
                     {"yes_sub_title": "garbage"}],
        "KXNBAGAME": [
            {"event_ticker": "KXNBAGAME-26DEC19NYKBOS", "ticker": "KXNBAGAME-26DEC19NYKBOS-NYK", "yes_ask_dollars": "0.40"},
            {"event_ticker": "KXNBAGAME-26DEC19NYKBOS", "ticker": "KXNBAGAME-26DEC19NYKBOS-BOS", "yes_ask_dollars": "0.62"},
        ],
    }, failing={"KXNBAREB"})
    props, games, notes = odds.fetch_kalshi_all(sess)
    assert len(props) == 2 and len(games) == 1
    assert (games[0].away, games[0].home, games[0].away_price, games[0].home_price) == ("NYK", "BOS", 0.40, 0.62)
    text = " | ".join(notes)
    assert "PTS props: 2 lines (3 markets)" in text and "REB props unavailable" in text


def test_select_slate_filters_date_and_caps_players_but_keeps_manual():
    mk = lambda p, d, v, src="kalshi": odds.PropLine(p, "PTS", 10.5, source=src, game_date=d, volume=v)
    lines = [mk("Hot", "2026-12-19", 500), mk("Hot", "2026-12-19", 100), mk("Mid", "2026-12-19", 50),
             mk("Cold", "2026-12-19", 1), mk("Tomorrow", "2026-12-20", 900),
             mk("Mine", "2026-12-19", 0, "manual"), mk("Undated", "", 0, "csv")]
    out = {l.player for l in pipeline.select_slate(lines, "2026-12-19", max_players=2)}
    assert out == {"Hot", "Mid", "Mine", "Undated"}


# ---------- pasted PrizePicks lines & name matching ----------

def test_parse_pasted_lines_formats_and_skips():
    txt = ("Jalen Brunson, Points, 27.5\nNikola Jokic Rebs+Asts 20.5\nAnthony Edwards | 3-PT Made | 3.5\n"
           "Karl-Anthony Towns  Pts+Rebs+Asts  41.5 less\nLuka Doncic Fantasy Score 55.5\ngarbage\n\n")
    lines, skipped = odds.parse_pasted_lines(txt, 0.577)
    got = [(l.player, l.stat, l.line) for l in lines]
    assert got == [("Jalen Brunson", "PTS", 27.5), ("Nikola Jokic", "RA", 20.5),
                   ("Anthony Edwards", "FG3M", 3.5), ("Karl-Anthony Towns", "PRA", 41.5)]
    assert all(l.source == "prizepicks" and l.over_price == l.under_price == 0.577 for l in lines)
    assert [s[0] for s in skipped] == ["Luka Doncic Fantasy Score 55.5", "garbage"]
    assert odds.parse_pasted_lines("", 0.5) == ([], [])


def test_match_player_ignores_accents_and_prefers_active():
    roster = [{"id": 1, "full_name": "Nikola Jokić", "is_active": True},
              {"id": 2, "full_name": "Nikola Jokic", "is_active": False},
              {"id": 3, "full_name": "Karl-Anthony Towns", "is_active": True}]
    assert data.match_player("nikola jokic", roster)["id"] == 1
    assert data.match_player("Karl Anthony Towns", roster)["id"] == 3
    assert data.match_player("Nobody Here", roster) is None
