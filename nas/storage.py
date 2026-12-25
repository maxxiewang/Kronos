"""Persist the worker heartbeat, calibration and paper rounds across restarts."""
import json
import os
import sqlite3
from pathlib import Path

DB_PATH = Path(os.environ.get("KRONOS_DB", "/state/kronos.sqlite3"))


class Store:
    def __init__(self, path=DB_PATH):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=15)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS status (key TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS gates (asset TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS rounds (
                slug TEXT PRIMARY KEY, asset TEXT NOT NULL, start INTEGER NOT NULL,
                end INTEGER NOT NULL, done INTEGER NOT NULL, payload TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS rounds_end ON rounds(done, end);
            CREATE INDEX IF NOT EXISTS rounds_asset ON rounds(asset, start);
        """)

    def status(self, key, value):
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO status VALUES (?,?)", (key, json.dumps(value, allow_nan=False)))

    def gate(self, asset):
        row = self.connection.execute("SELECT payload FROM gates WHERE asset=?", (asset,)).fetchone()
        return json.loads(row["payload"]) if row else None

    def save_gate(self, asset, value):
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO gates VALUES (?,?)", (asset,json.dumps(value,allow_nan=False)))

    def round(self, slug, strategy=None):
        key = f"{strategy}:{slug}" if strategy else slug
        row = self.connection.execute("SELECT payload FROM rounds WHERE slug=?", (key,)).fetchone()
        return json.loads(row["payload"]) if row else None

    def save_round(self, row):
        key = f"{row['strategy']}:{row['slug']}" if row.get('strategy') else row['slug']
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO rounds VALUES (?,?,?,?,?,?)",
                (key,row["asset"],row["start"],row["end"],int(row.get("done",False)),
                 json.dumps(row,allow_nan=False)))

    def open_rounds(self, strategies=None):
        query="SELECT payload FROM rounds WHERE done=0"
        if strategies:
            placeholders=','.join('?' for _ in strategies)
            query+=f""" AND json_extract(payload,'$.strategy') IN ({placeholders})
                       AND json_extract(payload,'$.slug') LIKE 'predict.fun:%'"""
        return [json.loads(row["payload"]) for row in self.connection.execute(
            query+" ORDER BY end",tuple(strategies or ()))]
