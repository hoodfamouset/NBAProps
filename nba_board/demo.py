"""SYNTHETIC data for trying the app offline. Not real players' stats.

Demo mode writes to a separate database so fake picks never mix into the real
record.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from .odds import MoneylineMarket, PropLine

# name -> (minutes, pts, reb, ast, fg3m, stl, blk, tov) per-game means
_PROFILES = {
    "Demo Guard": (34, 24, 4, 7, 3.0, 1.2, 0.3, 3.0),
    "Demo Wing": (33, 19, 6, 3, 2.2, 1.0, 0.6, 1.8),
    "Demo Big": (30, 14, 11, 2, 0.3, 0.7, 1.6, 1.9),
    "Demo Sixth": (22, 11, 3, 2, 1.4, 0.6, 0.2, 1.1),
}


def demo_logs(player: str, n: int = 45, seed: int | None = None) -> pd.DataFrame | None:
    prof = _PROFILES.get(player)
    if prof is None:
        return None
    rng = np.random.default_rng(seed if seed is not None else zlib.crc32(player.encode()) % 10_000)
    mins, pts, reb, ast, fg3, stl, blk, tov = prof
    m = np.clip(rng.normal(mins, 3.5, n), 8, 42)
    scale = m / mins
    def counts(mean):
        return rng.poisson(mean * scale * rng.gamma(40, 1 / 40, n))  # gamma mix -> overdispersed
    df = pd.DataFrame({
        "GAME_DATE": pd.date_range(end="2026-12-18", periods=n)[::-1],
        "SEASON": "2026-27",
        "MIN": m.round(),
        "PTS": np.clip(rng.normal(pts * scale, 6.5), 0, None).round(),
        "REB": counts(reb), "AST": counts(ast), "FG3M": counts(fg3),
        "STL": counts(stl), "BLK": counts(blk), "TOV": counts(tov),
    })
    return df


def demo_lines() -> list[PropLine]:
    return [
        PropLine("Demo Guard", "PTS", 22.5, 0.52, 0.50, "demo"),
        PropLine("Demo Guard", "AST", 6.5, 0.50, 0.52, "demo"),
        PropLine("Demo Guard", "PRA", 34.5, 0.52, 0.50, "demo"),
        PropLine("Demo Wing", "PTS", 21.5, 0.52, 0.50, "demo"),
        PropLine("Demo Wing", "FG3M", 2.5, 0.50, 0.52, "demo"),
        PropLine("Demo Big", "REB", 10.5, 0.52, 0.50, "demo"),
        PropLine("Demo Big", "BLK", 1.5, 0.50, 0.52, "demo"),
        PropLine("Demo Sixth", "PTS", 12.5, 0.52, 0.50, "demo"),
        PropLine("Demo Sixth", "TOV", 1.0, 0.45, 0.45, "demo"),
        PropLine("Nobody Real", "PTS", 15.5, None, None, "demo"),  # shows the "no game log" path
    ]


def demo_moneylines() -> tuple[list[MoneylineMarket], dict[str, float]]:
    games = [
        MoneylineMarket("AAA", "BBB", "2026-12-19", 0.38, 0.64, "demo"),
        MoneylineMarket("CCC", "DDD", "2026-12-19", 0.48, 0.54, "demo"),
    ]
    nets = {"AAA": -2.0, "BBB": 5.5, "CCC": 3.0, "DDD": 3.5}
    return games, nets
