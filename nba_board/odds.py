"""Free market-price sources: Kalshi public market data + manual/CSV lines.

Prices are normalised to the implied probability of each side (0-1). Nothing
here calls a paid API.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

import pandas as pd
import requests

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
GAME_SERIES = "KXNBAGAME"
# Series known to exist: KXNBAGAME, KXNBAPTS. The others are best guesses at
# Kalshi's naming; a series that returns nothing is simply skipped.
PLAYER_SERIES = {
    "KXNBAPTS": "PTS",
    "KXNBAREB": "REB",
    "KXNBAAST": "AST",
    "KXNBA3PT": "FG3M",
}


@dataclass
class PropLine:
    player: str
    stat: str
    line: float
    over_price: float | None = None   # implied prob of Over (cost to buy it)
    under_price: float | None = None
    source: str = "manual"
    game_date: str = ""
    volume: float = 0.0               # Kalshi contracts traded; used to pick liquid players


@dataclass
class MoneylineMarket:
    away: str                      # NBA tricode
    home: str
    game_date: str
    away_price: float | None = None  # implied prob of the away team winning
    home_price: float | None = None
    source: str = "kalshi"


# Kalshi sometimes uses non-NBA tricodes; map them to the ones nba_api uses.
TEAM_ALIAS = {"PHO": "PHX", "BRK": "BKN", "CHO": "CHA", "NOR": "NOP", "GS": "GSW", "SA": "SAS", "NY": "NYK"}


# ---------- price helpers ----------

def american_to_prob(odds: float) -> float:
    return 100 / (odds + 100) if odds > 0 else -odds / (-odds + 100)


def _dollars(m: dict, key: str) -> float | None:
    """Read a Kalshi price as 0-1 dollars, from `<key>_dollars` or cents `<key>`."""
    v = m.get(f"{key}_dollars")
    if v not in (None, ""):
        return float(v)
    v = m.get(key)
    if v in (None, "", 0):
        return None
    return float(v) / 100.0


# ---------- Kalshi ----------

def _get_markets(series: str, session: requests.Session, max_pages: int = 5) -> list[dict]:
    out, cursor = [], ""
    for _ in range(max_pages):
        params = {"series_ticker": series, "status": "open", "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        r = session.get(f"{KALSHI_BASE}/markets", params=params, timeout=20)
        r.raise_for_status()
        data = r.json()
        out += data.get("markets", [])
        cursor = data.get("cursor") or ""
        if not cursor:
            break
    return out


_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


def parse_event_ticker(event_ticker: str) -> tuple[str, str, str] | None:
    """'KXNBAGAME-26APR18ATLNYK' -> ('2026-04-18', 'ATL', 'NYK').

    ASSUMPTION: Kalshi lists the away team first (AWAY HOME). Verify this
    against a live market before trusting home-court adjustments.
    """
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})([A-Z]{3})([A-Z]{3})$", event_ticker)
    if not m or m.group(2) not in _MONTHS:
        return None
    yy, mon, dd, away, home = m.groups()
    return (f"20{yy}-{_MONTHS[mon]:02d}-{dd}", TEAM_ALIAS.get(away, away), TEAM_ALIAS.get(home, home))


def fetch_kalshi_moneylines(session: requests.Session | None = None) -> list[MoneylineMarket]:
    session = session or requests.Session()
    games: dict[str, MoneylineMarket] = {}
    for m in _get_markets(GAME_SERIES, session):
        parsed = parse_event_ticker(m.get("event_ticker", ""))
        if not parsed:
            continue
        date, away, home = parsed
        team = m.get("ticker", "").rsplit("-", 1)[-1]
        team = TEAM_ALIAS.get(team, team)
        price = _dollars(m, "yes_ask")
        g = games.setdefault(m["event_ticker"], MoneylineMarket(away, home, date))
        if team == away:
            g.away_price = price
        elif team == home:
            g.home_price = price
    return list(games.values())


_PLAYER_RE = re.compile(r"^(?P<name>[^:]+?):\s*(?P<n>\d+(?:\.\d+)?)\+?")


def parse_player_market(m: dict, stat: str) -> PropLine | None:
    """Kalshi player markets are 'at least N' contracts: Yes == Over (N - 0.5).

    Parses 'Player Name: 25+' style sub-titles; falls back to floor_strike.
    The title format is inferred, not confirmed against live data, so rows
    that don't parse are skipped rather than guessed.
    """
    text = m.get("yes_sub_title") or m.get("subtitle") or ""
    hit = _PLAYER_RE.match(text)
    if not hit:
        return None
    name = hit.group("name").strip()
    n = float(hit.group("n"))
    fs = m.get("floor_strike")
    if "+" not in text and fs is not None:
        n = float(fs) + 0.5 if float(fs) % 1 == 0.5 else float(fs)
    line = n - 0.5
    yes, no = _dollars(m, "yes_ask"), _dollars(m, "no_ask")
    parsed = parse_event_ticker(m.get("event_ticker", ""))
    date = parsed[0] if parsed else (m.get("expected_expiration_time") or m.get("close_time") or "")[:10]
    return PropLine(name, stat, line, over_price=yes, under_price=no,
                    source="kalshi", game_date=date, volume=float(m.get("volume") or 0))


def fetch_kalshi_props(session: requests.Session | None = None) -> list[PropLine]:
    session = session or requests.Session()
    lines: list[PropLine] = []
    for series, stat in PLAYER_SERIES.items():
        try:
            markets = _get_markets(series, session)
        except requests.RequestException:
            continue  # missing/unreachable series: skip, don't fail the board
        lines += [pl for m in markets if (pl := parse_player_market(m, stat))]
    return lines


def fetch_kalshi_all(session: requests.Session | None = None):
    """Everything Kalshi offers that we use, plus human-readable notes on what
    was (or wasn't) found, so an empty board always comes with a reason."""
    session = session or requests.Session()
    notes: list[str] = []
    props: list[PropLine] = []
    try:
        games = fetch_kalshi_moneylines(session)
        notes.append(f"Game winners: {len(games)} games found")
    except (requests.RequestException, ValueError) as e:
        games = []
        notes.append(f"Game winners unavailable ({type(e).__name__})")
    for series, stat in PLAYER_SERIES.items():
        try:
            markets = _get_markets(series, session)
        except (requests.RequestException, ValueError) as e:
            notes.append(f"{stat} props unavailable ({type(e).__name__})")
            continue
        parsed = [pl for m in markets if (pl := parse_player_market(m, stat))]
        notes.append(f"{stat} props: {len(parsed)} lines ({len(markets)} markets)")
        props += parsed
    return props, games, notes


# ---------- pasted lines (PrizePicks etc.) ----------

def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9+]", "", text.lower())


_STAT_ALIASES = {
    "PTS": ["points", "pts"],
    "REB": ["rebounds", "rebs", "reb"],
    "AST": ["assists", "asts", "ast"],
    "FG3M": ["3ptmade", "3pointersmade", "3pointmade", "3pm", "threes", "3ptmd", "threepointersmade"],
    "STL": ["steals", "stl"],
    "BLK": ["blocks", "blks", "blk", "blockedshots"],
    "TOV": ["turnovers", "tov", "to"],
    "PRA": ["pts+rebs+asts", "points+rebounds+assists", "pra"],
    "PR": ["pts+rebs", "points+rebounds", "pr"],
    "PA": ["pts+asts", "points+assists", "pa"],
    "RA": ["rebs+asts", "rebounds+assists", "ra"],
}
STAT_LOOKUP = {k: stat for stat, keys in _STAT_ALIASES.items() for k in keys}


def parse_pasted_lines(text: str, price: float | None = None, source: str = "prizepicks"):
    """Parse one prop per line, e.g. 'Jalen Brunson, Points, 27.5' or
    'Jalen Brunson Pts+Rebs+Asts 41.5'. Returns (lines, skipped) where skipped
    is a list of (line, reason) for anything unsupported (e.g. Fantasy Score).

    `price` is the implied probability assigned to both sides (PrizePicks has
    no per-side odds; pass its per-pick break-even)."""
    lines: list[PropLine] = []
    skipped: list[tuple[str, str]] = []
    for raw in (text or "").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:more|less|over|under|higher|lower)?\s*$", raw, re.I)
        if not m:
            skipped.append((raw, "no line number found"))
            continue
        line = float(m.group(1))
        head = raw[:m.start()].strip(" ,|\t-–:")
        name, stat = None, None
        parts = [p.strip() for p in re.split(r"[,|\t]", head) if p.strip()]
        if len(parts) >= 2:
            name, stat_text = parts[0], " ".join(parts[1:])
            stat = STAT_LOOKUP.get(_key(stat_text))
        else:
            words = head.split()
            for k in range(min(5, len(words) - 1), 0, -1):  # longest stat phrase first
                cand = STAT_LOOKUP.get(_key(" ".join(words[-k:])))
                if cand:
                    name, stat = " ".join(words[:-k]), cand
                    break
        if not name or not stat:
            skipped.append((raw, "stat not recognised or not supported (e.g. Fantasy Score)"))
        else:
            lines.append(PropLine(name, stat, line, price, price, source))
    return lines, skipped


# ---------- manual / CSV ----------

CSV_TEMPLATE = "player,stat,line,over_odds,under_odds,source,game_date\n"


def parse_csv_lines(text_or_file) -> list[PropLine]:
    """Columns: player, stat, line (required); over_odds, under_odds (American,
    optional); source, game_date (optional)."""
    raw = text_or_file.read() if hasattr(text_or_file, "read") else text_or_file
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    df = pd.read_csv(io.StringIO(raw))
    df.columns = [c.strip().lower() for c in df.columns]
    missing = {"player", "stat", "line"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    out = []
    for r in df.itertuples(index=False):
        d = r._asdict()
        def px(k):
            v = d.get(k)
            return None if v is None or pd.isna(v) else american_to_prob(float(v))
        out.append(PropLine(
            str(d["player"]).strip(), str(d["stat"]).strip().upper(), float(d["line"]),
            px("over_odds"), px("under_odds"),
            str(d.get("source") or "csv"), str(d.get("game_date") or ""),
        ))
    return out
