"""Core statistical model. Pure functions, no I/O.

Projection (what we expect) is kept separate from recommendation (what we
would bet); recommendations live in pipeline.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

# --- Locked weighting scheme (windows are by game index, most recent first) ---
WEIGHTS = {
    "last5": 0.30,
    "g6_10": 0.18,
    "g11_20": 0.16,
    "g21_30": 0.10,
    "rest": 0.14,           # games 31+ (all remaining history supplied)
    "season_median": 0.12,  # median of the current season's games
}
WINDOWS = [
    ("last5", 0, 5),
    ("g6_10", 5, 10),
    ("g11_20", 10, 20),
    ("g21_30", 20, 30),
    ("rest", 30, None),
]

# --- Distribution families ---
NORMAL_STATS = {"PTS", "PRA", "PR", "PA", "RA"}
COUNT_STATS = {"REB", "AST", "FG3M", "STL", "BLK", "TOV"}  # NegBin, Poisson fallback
COMBOS = {
    "PRA": ("PTS", "REB", "AST"),
    "PR": ("PTS", "REB"),
    "PA": ("PTS", "AST"),
    "RA": ("REB", "AST"),
}
ALL_STATS = sorted(NORMAL_STATS | COUNT_STATS)

# --- Tunables ---
THIN_REMAINING = 5        # fewer than this many games in the "rest" window -> flagged
POISSON_VAR_RATIO = 1.02  # NegBin only when var > ratio * mean, else Poisson
VAR_WINDOW = 20           # games used for the variance estimate
MINUTES_RATIO_CLIP = (0.65, 1.35)
MIN_SD = 0.5


@dataclass
class Projection:
    player: str
    stat: str
    mu: float = float("nan")
    var: float = float("nan")
    dist: str = ""             # "normal" | "negbin" | "poisson"
    n_games: int = 0
    exp_minutes: float | None = None
    minutes_ratio: float = 1.0
    components: dict = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    excluded: bool = False
    reason: str = ""

    @property
    def sd(self) -> float:
        return math.sqrt(self.var)


class MissingWindowError(ValueError):
    """Raised when a weighting window has no games. Weights are NOT redistributed."""

    def __init__(self, missing: list[str]):
        super().__init__(f"no games in window(s): {', '.join(missing)}")
        self.missing = missing


def weighted_projection(values, season_values=None) -> tuple[float, dict]:
    """Weighted blend of window means and the season median.

    `values` is most-recent-first. MISSING-DATA RULE: every one of the six
    components must be computable; if any window is empty the projection is
    ineligible (MissingWindowError) and weights are never redistributed.
    """
    v = np.asarray(values, dtype=float)
    parts: dict[str, float] = {}
    missing: list[str] = []
    for name, a, b in WINDOWS:
        seg = v[a:b]
        if len(seg):
            parts[name] = float(seg.mean())
        else:
            missing.append(name)
    sv = np.asarray(season_values if season_values is not None else v, dtype=float)
    if len(sv):
        parts["season_median"] = float(np.median(sv))
    else:
        missing.append("season_median")
    if missing:
        raise MissingWindowError(missing)
    return sum(parts[k] * WEIGHTS[k] for k in parts), parts


def estimate_variance(values, window: int = VAR_WINDOW) -> float | None:
    """Sample variance of the last `window` games; inflated by (1 + 3/n) only
    when fewer than `window` games are available."""
    v = np.asarray(values[:window], dtype=float)
    n = len(v)
    if n < 2:
        return None
    var = float(v.var(ddof=1))
    return var * (1 + 3.0 / n) if n < window else var


def stat_series(df: pd.DataFrame, stat: str) -> pd.Series:
    if stat in COMBOS:
        return sum(df[c] for c in COMBOS[stat])
    return df[stat]


def project(
    logs: pd.DataFrame,
    player: str,
    stat: str,
    expected_minutes: float | None = None,
) -> Projection:
    """Build a projection from a game log (needs GAME_DATE, MIN, stat columns;
    an optional `SEASON` column limits the season median to the latest season)."""
    if stat not in NORMAL_STATS | COUNT_STATS:
        return Projection(player, stat, excluded=True, reason=f"unsupported stat {stat}")

    df = logs.dropna(subset=["MIN"]).copy()
    df = df[df["MIN"] > 0].sort_values("GAME_DATE", ascending=False).reset_index(drop=True)
    n = len(df)
    p = Projection(player, stat, n_games=n)
    if n == 0:
        p.excluded, p.reason = True, "ineligible: no games"
        return p

    vals = stat_series(df, stat).to_numpy(float)
    mins = df["MIN"].to_numpy(float)
    if "SEASON" in df.columns:
        in_season = (df["SEASON"] == df["SEASON"].iloc[0]).to_numpy()
    else:
        in_season = np.ones(n, dtype=bool)

    try:
        mu, parts = weighted_projection(vals, vals[in_season])
        mu_min, _ = weighted_projection(mins, mins[in_season])
    except MissingWindowError as e:
        p.excluded, p.reason = True, f"ineligible ({n} games): {e}"
        return p
    if n - 30 < THIN_REMAINING:
        p.flags.append(f"thin history ({n - 30} games beyond the last 30)")

    var = estimate_variance(vals)

    # Minutes adjustment on the mean only: adjusted = weighted * ratio.
    ratio = 1.0
    if expected_minutes is not None and mu_min > 0:
        ratio = float(np.clip(expected_minutes / mu_min, *MINUTES_RATIO_CLIP))
        mu *= ratio
        p.exp_minutes = float(expected_minutes)
    else:
        p.exp_minutes = float(mu_min)

    mu = max(mu, 0.01)
    var = max(var, MIN_SD**2)

    if stat in NORMAL_STATS:
        dist = "normal"
    elif var > POISSON_VAR_RATIO * mu:
        dist = "negbin"
    else:
        dist, var = "poisson", mu  # Poisson: variance equals the mean

    p.mu, p.var, p.dist, p.minutes_ratio, p.components = mu, var, dist, ratio, parts
    return p


def cdf(p: Projection, k: int) -> float:
    """P(X <= k) for integer k. Normal uses a continuity correction because
    the stats are integer-valued."""
    if k < 0:
        return 0.0
    if p.dist == "normal":
        return float(stats.norm.cdf((k + 0.5 - p.mu) / p.sd))
    if p.dist == "poisson":
        return float(stats.poisson.cdf(k, p.mu))
    r = p.mu**2 / (p.var - p.mu)
    prob = r / (r + p.mu)
    return float(stats.nbinom.cdf(k, r, prob))


def prop_probabilities(p: Projection, line: float) -> dict[str, float]:
    """Over / Under / Push probabilities for a line. Integer lines can push."""
    if abs(line - round(line)) < 1e-9:
        k = int(round(line))
        under = cdf(p, k - 1)
        push = cdf(p, k) - under
        over = 1.0 - cdf(p, k)
    else:
        k = math.floor(line)
        under, push, over = cdf(p, k), 0.0, 1.0 - cdf(p, k)
    return {"over": over, "under": under, "push": push}


# --- Simple team model for moneylines ---
HOME_COURT_PTS = 2.5
GAME_MARGIN_SD = 12.0


def moneyline_home_prob(net_home: float, net_away: float) -> float:
    """P(home wins) from average point differentials (a deliberately simple model)."""
    margin = net_home - net_away + HOME_COURT_PTS
    return float(stats.norm.cdf(margin / GAME_MARGIN_SD))
