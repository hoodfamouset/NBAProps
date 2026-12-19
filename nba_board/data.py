"""Game-log access via nba_api (free), with a small on-disk cache.

nba_api is imported lazily so the model/tests work without it installed.
NBA.com sometimes blocks cloud IPs; running locally is the reliable path.
"""
from __future__ import annotations

import time
import unicodedata
from datetime import date
from pathlib import Path

import pandas as pd

CACHE_DIR = Path(".cache")
REQUEST_PAUSE = 0.7  # seconds between stats.nba.com calls, to be polite
LOG_COLS = ["GAME_DATE", "SEASON", "MIN", "PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV"]


def current_season(today: date | None = None) -> str:
    today = today or date.today()
    start = today.year if today.month >= 10 else today.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def previous_season(season: str) -> str:
    start = int(season[:4]) - 1
    return f"{start}-{str(start + 1)[-2:]}"


def _cache_path(kind: str, key: str) -> Path:
    CACHE_DIR.mkdir(exist_ok=True)
    return CACHE_DIR / f"{kind}_{key}_{date.today().isoformat()}.csv"  # refreshed daily


def _norm_name(name: str) -> str:
    """Lowercase, accent-free, punctuation-free ('Nikola Jokić' == 'nikola jokic')."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(s.lower().replace(".", "").replace("'", "").replace("-", " ").split())


def match_player(name: str, players: list[dict]) -> dict | None:
    """Best match from nba_api's static player list; prefers active players."""
    target = _norm_name(name)
    hits = [p for p in players if _norm_name(p["full_name"]) == target]
    if not hits:
        return None
    return sorted(hits, key=lambda p: not p.get("is_active", False))[0]


def fetch_player_logs(player_name: str, seasons: list[str] | None = None) -> pd.DataFrame | None:
    """Regular-season game logs for the current + previous season, any order."""
    from nba_api.stats.endpoints import playergamelog
    from nba_api.stats.static import players

    match = match_player(player_name, players.get_players())
    if match is None:
        return None
    pid = match["id"]
    seasons = seasons or [current_season(), previous_season(current_season())]
    frames = []
    for season in seasons:
        cache = _cache_path("log", f"{pid}_{season}")
        if cache.exists():
            df = pd.read_csv(cache, parse_dates=["GAME_DATE"])
        else:
            time.sleep(REQUEST_PAUSE)
            df = playergamelog.PlayerGameLog(
                player_id=pid, season=season, season_type_all_star="Regular Season", timeout=30
            ).get_data_frames()[0]
            if df.empty:
                continue
            df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], format="%b %d, %Y")
            df["SEASON"] = season
            df = df[LOG_COLS]
            df.to_csv(cache, index=False)
        frames.append(df)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True).sort_values("GAME_DATE", ascending=False)


def fetch_team_net_ratings(season: str | None = None, recent: int = 15) -> dict[str, float]:
    """Average point differential per team: 50% season, 50% last `recent` games."""
    from nba_api.stats.endpoints import leaguegamelog

    season = season or current_season()
    cache = _cache_path("teams", season)
    if cache.exists():
        df = pd.read_csv(cache, parse_dates=["GAME_DATE"])
    else:
        time.sleep(REQUEST_PAUSE)
        df = leaguegamelog.LeagueGameLog(
            season=season, player_or_team_abbreviation="T",
            season_type_all_star="Regular Season", timeout=30,
        ).get_data_frames()[0][["TEAM_ABBREVIATION", "GAME_DATE", "PLUS_MINUS"]]
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
        df.to_csv(cache, index=False)
    out = {}
    for team, g in df.sort_values("GAME_DATE", ascending=False).groupby("TEAM_ABBREVIATION"):
        out[team] = 0.5 * g["PLUS_MINUS"].mean() + 0.5 * g["PLUS_MINUS"].head(recent).mean()
    return out
