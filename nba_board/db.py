"""SQLite history of recommendations and results.

Recommendations are append-only (INSERT OR IGNORE on a natural key); only the
result / actual / settled_at columns are ever updated.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS picks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    game_date TEXT NOT NULL,
    kind TEXT NOT NULL,              -- 'prop' | 'moneyline'
    player TEXT NOT NULL,            -- player name, or team for moneylines
    stat TEXT NOT NULL,              -- e.g. 'PTS', or 'ML'
    side TEXT NOT NULL,              -- 'over' | 'under' | 'win'
    line REAL NOT NULL DEFAULT 0,
    model_prob REAL NOT NULL,
    push_prob REAL NOT NULL DEFAULT 0,
    mu REAL, sd REAL, dist TEXT, n_games INTEGER,
    flags TEXT DEFAULT '',
    market_price REAL,               -- implied prob of the side we picked, if known
    edge REAL,                       -- model_prob - market_price
    source TEXT DEFAULT '',
    result TEXT,                     -- NULL (pending) | 'win' | 'loss' | 'push'
    actual REAL,
    settled_at TEXT,
    UNIQUE (game_date, kind, player, stat, side, line, source)
);
"""


def connect(path: str = "nba_board.db") -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def record_pick(conn: sqlite3.Connection, pick: dict) -> bool:
    """Insert a recommendation. Returns False if it was already recorded."""
    row = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "line": 0.0, "push_prob": 0.0, "flags": "", "source": "",
        "mu": None, "sd": None, "dist": None, "n_games": None,
        "market_price": None, "edge": None,
        **pick,
    }
    cols = ", ".join(row)
    marks = ", ".join(f":{c}" for c in row)
    cur = conn.execute(f"INSERT OR IGNORE INTO picks ({cols}) VALUES ({marks})", row)
    conn.commit()
    return cur.rowcount == 1


def decide_result(side: str, line: float, actual: float) -> str:
    """Win/loss/push for a prop given the actual stat."""
    if actual == line:
        return "push"
    went_over = actual > line
    return "win" if (side == "over") == went_over else "loss"


def settle(conn: sqlite3.Connection, pick_id: int, result: str, actual: float | None = None) -> None:
    if result not in ("win", "loss", "push"):
        raise ValueError(f"bad result {result!r}")
    conn.execute(
        "UPDATE picks SET result=?, actual=?, settled_at=? WHERE id=?",
        (result, actual, datetime.now(timezone.utc).isoformat(timespec="seconds"), pick_id),
    )
    conn.commit()


def pending(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM picks WHERE result IS NULL ORDER BY game_date, id"
    ).fetchall()


def history(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM picks ORDER BY game_date DESC, id DESC").fetchall()


def performance(conn: sqlite3.Connection) -> dict:
    """Wins / losses / pushes / pending and win rate (pushes excluded), overall and by kind."""
    out = {}
    for label, where in (("all", ""), ("prop", "WHERE kind='prop'"), ("moneyline", "WHERE kind='moneyline'")):
        r = conn.execute(
            f"""SELECT
                COALESCE(SUM(result='win'),0) AS wins,
                COALESCE(SUM(result='loss'),0) AS losses,
                COALESCE(SUM(result='push'),0) AS pushes,
                COALESCE(SUM(result IS NULL),0) AS pending
            FROM picks {where}"""
        ).fetchone()
        decided = r["wins"] + r["losses"]
        out[label] = {
            "wins": r["wins"], "losses": r["losses"], "pushes": r["pushes"],
            "pending": r["pending"],
            "win_rate": (r["wins"] / decided) if decided else None,
        }
    return out
