"""Turns lines into evaluated props, a top-N board, and moneyline recommendations.

model.py answers "what do we expect?"; this module answers "what would we pick?".
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from . import model
from .odds import MoneylineMarket, PropLine

ML_MIN_EDGE = 0.03  # moneyline is "recommended" only if model beats the market by 3+ pts


def select_slate(lines: list[PropLine], slate_date: str, max_players: int = 40) -> list[PropLine]:
    """Lines for one slate date (undated lines are kept), limited to the
    `max_players` most-traded Kalshi players so game-log loading stays fast.
    Manual / CSV lines are never dropped."""
    dated = [l for l in lines if not l.game_date or l.game_date == slate_date]
    volume: dict[str, float] = {}
    for l in dated:
        if l.source == "kalshi":
            volume[l.player] = volume.get(l.player, 0.0) + l.volume
    keep = set(sorted(volume, key=volume.get, reverse=True)[:max_players])
    return [l for l in dated if l.source != "kalshi" or l.player in keep]


def evaluate_lines(
    lines: list[PropLine],
    logs_for: Callable[[str], pd.DataFrame | None],
    expected_minutes: dict[str, float] | None = None,
) -> pd.DataFrame:
    """One row per line, with the better side chosen by model probability.

    Lines that can't be projected stay in the output with excluded=True and a
    reason, so nothing silently disappears.
    """
    expected_minutes = expected_minutes or {}
    cache: dict[str, pd.DataFrame | None] = {}
    rows = []
    for ln in lines:
        base = {
            "player": ln.player, "stat": ln.stat, "line": ln.line,
            "source": ln.source, "game_date": ln.game_date,
        }
        if ln.player not in cache:
            cache[ln.player] = logs_for(ln.player)
        logs = cache[ln.player]
        if logs is None or logs.empty:
            rows.append({**base, "excluded": True, "reason": "no game log found"})
            continue
        try:
            proj = model.project(logs, ln.player, ln.stat, expected_minutes.get(ln.player))
        except KeyError as e:
            rows.append({**base, "excluded": True, "reason": f"missing column {e}"})
            continue
        if proj.excluded:
            rows.append({**base, "excluded": True, "reason": proj.reason})
            continue

        pr = model.prop_probabilities(proj, ln.line)
        side = "over" if pr["over"] >= pr["under"] else "under"
        price = ln.over_price if side == "over" else ln.under_price
        p_win = pr[side]
        rows.append({
            **base, "excluded": False, "reason": "",
            "side": side, "p_win": p_win, "p_push": pr["push"],
            "p_over": pr["over"], "p_under": pr["under"],
            "mu": proj.mu, "sd": proj.sd, "dist": proj.dist, "n_games": proj.n_games,
            "exp_minutes": proj.exp_minutes,
            "flags": "; ".join(proj.flags),
            "market_price": price,
            "edge": (p_win - price) if price is not None else None,
        })
    return pd.DataFrame(rows)


def top_props(df: pd.DataFrame, n: int = 6, include_flagged: bool = False) -> pd.DataFrame:
    """The n highest-probability props. One entry per (player, stat) — if a
    player has several lines for a stat, the highest-probability one is used."""
    if df.empty or "p_win" not in df:
        return df.iloc[0:0]
    ok = df[~df["excluded"]].copy()
    if not include_flagged:
        ok = ok[ok["flags"] == ""]
    ok = ok.sort_values("p_win", ascending=False)
    ok = ok.drop_duplicates(subset=["player", "stat"], keep="first")
    return ok.head(n).reset_index(drop=True)


def evaluate_moneylines(
    games: list[MoneylineMarket], net_ratings: dict[str, float]
) -> pd.DataFrame:
    rows = []
    for g in games:
        if g.home not in net_ratings or g.away not in net_ratings:
            continue
        p_home = model.moneyline_home_prob(net_ratings[g.home], net_ratings[g.away])
        options = [(g.home, p_home, g.home_price), (g.away, 1 - p_home, g.away_price)]
        scored = [(t, p, px, (p - px) if px is not None else None) for t, p, px in options]
        if all(s[3] is not None for s in scored):
            team, p, px, edge = max(scored, key=lambda s: s[3])
        else:
            team, p, px, edge = max(scored, key=lambda s: s[1])
        rows.append({
            "game_date": g.game_date, "away": g.away, "home": g.home,
            "pick": team, "model_prob": p, "market_price": px, "edge": edge,
            "recommended": edge is not None and edge >= ML_MIN_EDGE,
            "source": g.source,
        })
    return pd.DataFrame(rows)


# ---- converters to DB rows ----

def prop_to_pick(row: pd.Series, game_date: str) -> dict:
    return {
        "game_date": row.get("game_date") or game_date, "kind": "prop",
        "player": row["player"], "stat": row["stat"], "side": row["side"],
        "line": float(row["line"]), "model_prob": float(row["p_win"]),
        "push_prob": float(row["p_push"]), "mu": float(row["mu"]), "sd": float(row["sd"]),
        "dist": row["dist"], "n_games": int(row["n_games"]), "flags": row["flags"],
        "market_price": None if pd.isna(row["market_price"]) else float(row["market_price"]),
        "edge": None if pd.isna(row["edge"]) else float(row["edge"]),
        "source": row["source"],
    }


def ml_to_pick(row: pd.Series) -> dict:
    return {
        "game_date": row["game_date"], "kind": "moneyline", "player": row["pick"],
        "stat": "ML", "side": "win", "line": 0.0, "model_prob": float(row["model_prob"]),
        "market_price": None if pd.isna(row["market_price"]) else float(row["market_price"]),
        "edge": None if pd.isna(row["edge"]) else float(row["edge"]),
        "source": row["source"],
    }
