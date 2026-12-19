"""Display formatting for the board (kept free of Streamlit so it can be tested).

Note: use df["flags"], never df.flags — pandas defines a `flags` attribute.
"""
from __future__ import annotations

import pandas as pd


def pct(x) -> str:
    return "" if x is None or pd.isna(x) else f"{x:.1%}"


def fmt_line(x) -> str:
    return f"{x:g}"


def board_frame(top: pd.DataFrame) -> pd.DataFrame:
    """Recommendation columns first, then the model projection behind them."""
    return pd.DataFrame({
        "Pick": [f"{s.capitalize()} {fmt_line(l)}" for s, l in zip(top["side"], top["line"])],
        "Player": top["player"],
        "Stat": top["stat"],
        "Win %": top["p_win"].map(pct),
        "Push %": top["p_push"].map(pct),
        "Market": top["market_price"].map(pct),
        "Edge": top["edge"].map(pct),
        "Proj (μ)": top["mu"].round(1),
        "σ": top["sd"].round(1),
        "Dist": top["dist"],
        "Games": top["n_games"].astype(int),
        "Min": top["exp_minutes"].round(0),
        "Source": top["source"],
        "Flags": top["flags"],
    })


def ml_frame(ml: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Game": [f"{a} @ {h}" for a, h in zip(ml["away"], ml["home"])],
        "Date": ml["game_date"],
        "Pick": ml["pick"],
        "Model win %": ml["model_prob"].map(pct),
        "Market": ml["market_price"].map(pct),
        "Edge": ml["edge"].map(pct),
        "Recommended": ml["recommended"].map({True: "✅ yes", False: "lean only"}),
    })
