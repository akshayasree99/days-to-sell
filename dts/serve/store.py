"""Decision and outcome log: SQLite in WAL mode, safe for several workers and containers on one volume.

Each write opens its own connection, uses ``BEGIN IMMEDIATE`` and a busy
timeout, and is idempotent: a decision is keyed by its deterministic
``decision_id`` (``INSERT OR IGNORE``), so a retried request never doubles a
row; the first outcome reported for a decision is kept. ``export_jsonl``
writes the same rows as JSON lines for the platform's event pipeline.
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCHEMA = {
    "decisions": ("decision_id TEXT PRIMARY KEY, vehicle_id TEXT NOT NULL, dealer_id TEXT, as_of TEXT NOT NULL, "
                  "cycle_id TEXT, bundle_version TEXT, decision TEXT NOT NULL, tasks TEXT, risk_tier TEXT, "
                  "p_no_sale_30d REAL, logged_utc TEXT NOT NULL"),
    "outcomes": "decision_id TEXT PRIMARY KEY, vehicle_id TEXT NOT NULL, outcome TEXT NOT NULL, date TEXT NOT NULL, "
                "logged_utc TEXT NOT NULL",
}
COLUMNS = {name: [c.strip().split()[0] for c in ddl.split(",")] for name, ddl in SCHEMA.items()}


class DecisionStore:
    def __init__(self, directory: Path, filename: str = "dts_log.sqlite3"):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / filename
        con = self._connect()
        try:
            # Switching to WAL needs an exclusive lock and SQLite may return SQLITE_BUSY at
            # once (without the busy handler) when several workers open a new file together.
            # The mode is persistent, so retry until any one worker has set it.
            for attempt in range(200):
                try:
                    if con.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal":
                        break
                except sqlite3.OperationalError as e:
                    if "locked" not in str(e) and "busy" not in str(e):
                        raise
                time.sleep(0.05 + 0.002 * attempt)
            else:
                raise sqlite3.OperationalError(f"could not enable WAL on {self.path}")
            con.execute("BEGIN IMMEDIATE")           # waits on busy_timeout, unlike the pragma
            for name, ddl in SCHEMA.items():
                con.execute(f"CREATE TABLE IF NOT EXISTS {name} ({ddl})")
            con.execute("CREATE INDEX IF NOT EXISTS decisions_as_of ON decisions(as_of)")
            con.execute("COMMIT")
        except BaseException:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        con.execute("PRAGMA busy_timeout=30000")
        con.execute("PRAGMA synchronous=FULL")
        return con

    def append(self, name: str, rows: list[dict]) -> int:
        """Insert rows; returns how many were new. Raises sqlite3.Error (the API maps it to 503)."""
        if name not in SCHEMA:
            raise ValueError(name)
        if not rows:
            return 0
        cols = COLUMNS[name]
        now = datetime.now(timezone.utc).isoformat()
        values = [tuple(now if c == "logged_utc" else r.get(c) for c in cols) for r in rows]
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            before = con.total_changes
            con.executemany(f"INSERT OR IGNORE INTO {name} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", values)
            con.execute("COMMIT")
            return con.total_changes - before
        except BaseException:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    def read(self, name: str) -> pd.DataFrame:
        if name not in SCHEMA:
            raise ValueError(name)
        con = self._connect()
        try:
            return pd.read_sql_query(f"SELECT * FROM {name}", con)
        finally:
            con.close()

    def export_jsonl(self, name: str, path: Path) -> int:
        df = self.read(name)
        with open(path, "w", encoding="utf-8") as f:
            for r in df.to_dict("records"):
                f.write(json.dumps(r, separators=(",", ":"), default=str) + "\n")
        return len(df)


def read_logs(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decisions and outcomes from the SQLite store, or from legacy v2.0 JSONL files."""
    directory = Path(directory)
    db = directory / "dts_log.sqlite3"
    if db.exists():
        s = DecisionStore(directory)
        return s.read("decisions"), s.read("outcomes")
    out = []
    for name in ("decisions", "outcomes"):
        p = directory / f"{name}.jsonl"
        out.append(pd.read_json(p, lines=True, dtype=False) if p.exists() else pd.DataFrame())
    return out[0], out[1]
