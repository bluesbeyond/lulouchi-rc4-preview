"""SQLite-backed telemetry. Each update is committed independently of the web UI."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time


def readonly_connection(path):
    path = Path(path).resolve()
    uri = path.as_uri() + "?mode=ro"
    # Checkpointed archives can be opened on read-only media without creating WAL sidecars.
    if not path.with_name(path.name + "-wal").exists():
        uri += "&immutable=1"
    return sqlite3.connect(uri, uri=True, timeout=2)


class MetricsLog:
    def __init__(self, path, *, read_only=False):
        self.path = Path(path)
        self.read_only = read_only
        if read_only:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS records (id INTEGER PRIMARY KEY, stream TEXT NOT NULL, at REAL NOT NULL, payload TEXT NOT NULL)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS by_stream ON records(stream,id)")

    def connect(self):
        if self.read_only:
            return readonly_connection(self.path)
        return sqlite3.connect(self.path, timeout=10)

    def append(self, stream, data):
        encoded = json.dumps(data, allow_nan=False, separators=(",", ":"))
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO records(stream,at,payload) VALUES(?,?,?)", (stream, time.time(), encoded)
            )

    def latest(self, stream, limit=180):
        if self.read_only and not self.path.is_file():
            return []
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT payload FROM records WHERE stream=? ORDER BY id DESC LIMIT ?", (stream, limit)
            ).fetchall()
        return [json.loads(r[0]) for r in reversed(rows)]
