"""SQLite owns constraints across rows. Import never overwrites existing data."""

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from .domain import VERSION, Dataset, Decision, Video, parse_decision
from .opportunities import Opportunity
from .visual import Situation, View


def decode_view(row):
    row["times"] = tuple(row["times"])
    if row.get("situation"):
        row["situation"] = Situation(**row["situation"])
    return View(**row)


class SQLite:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA foreign_keys=ON")
        if self.db.execute("PRAGMA user_version").fetchone()[0] not in (0, VERSION):
            self.db.close()
            raise ValueError("Unsupported database version")
        self.db.executescript(f"""
            CREATE TABLE IF NOT EXISTS videos(
                id TEXT PRIMARY KEY, path TEXT UNIQUE, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS decisions(
                id TEXT PRIMARY KEY, video_id TEXT NOT NULL REFERENCES videos(id),
                body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS views(
                video_id TEXT NOT NULL REFERENCES videos(id),
                stamp TEXT NOT NULL, ms INTEGER NOT NULL, body TEXT NOT NULL,
                PRIMARY KEY(video_id,ms));
            CREATE TABLE IF NOT EXISTS event_index(
                video_id TEXT PRIMARY KEY REFERENCES videos(id),
                stamp TEXT NOT NULL, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS side_calibrations(
                video_id TEXT PRIMARY KEY REFERENCES videos(id),
                stamp TEXT NOT NULL, body TEXT NOT NULL);
            PRAGMA user_version={VERSION};
        """)

    def close(self):
        self.db.close()

    def snapshot(self) -> Dataset:
        videos = self.db.execute("SELECT body FROM videos ORDER BY id")
        decisions = self.db.execute("SELECT body FROM decisions ORDER BY id")
        return Dataset(
            tuple(Video(**json.loads(row[0])) for row in videos),
            tuple(parse_decision(json.loads(row[0])) for row in decisions),
        )

    def insert(self, videos: tuple[Video, ...], decisions: tuple[Decision, ...]):
        with self.db:
            self.db.executemany(
                "INSERT INTO videos VALUES(?,?,?)",
                [(v.id, v.path, json.dumps(asdict(v))) for v in videos],
            )
            self.db.executemany(
                "INSERT INTO decisions VALUES(?,?,?)",
                [(d.id, d.video_id, json.dumps(asdict(d))) for d in decisions],
            )

    def update(self, decision: Decision):
        with self.db:
            cursor = self.db.execute(
                "UPDATE decisions SET body=? WHERE id=? AND video_id=?",
                (json.dumps(asdict(decision)), decision.id, decision.video_id),
            )
            if not cursor.rowcount:
                raise ValueError("Missing decision or changed source")

    def store_views(self, video: Video, stamp: str, rows: list[tuple[int, View]]):
        with self.db:
            self.db.execute(
                "UPDATE videos SET body=? WHERE id=?", (json.dumps(asdict(video)), video.id)
            )
            self.db.execute("DELETE FROM views WHERE video_id=?", (video.id,))
            self.db.executemany(
                "INSERT INTO views VALUES(?,?,?,?)",
                ((video.id, stamp, at, json.dumps(asdict(view))) for at, view in rows),
            )

    def views(self, key: str, stamp: str):
        for at, body in self.db.execute(
            "SELECT ms,body FROM views WHERE video_id=? AND stamp=?", (key, stamp)
        ):
            yield at, decode_view(json.loads(body))

    def store_sides(self, key, stamp, profile):
        with self.db:
            self.db.execute(
                "INSERT INTO side_calibrations VALUES(?,?,?) ON CONFLICT(video_id) "
                "DO UPDATE SET stamp=excluded.stamp,body=excluded.body",
                (key, stamp, json.dumps(profile)),
            )

    def sides(self, key, stamp):
        row = self.db.execute(
            "SELECT body FROM side_calibrations WHERE video_id=? AND stamp=?", (key, stamp)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def store_events(self, key, stamp, rows):
        body = json.dumps([(asdict(e), asdict(v) if v else None) for e, v in rows])
        with self.db:
            self.db.execute(
                "INSERT INTO event_index VALUES(?,?,?) ON CONFLICT(video_id) DO UPDATE SET "
                "stamp=excluded.stamp,body=excluded.body",
                (key, stamp, body),
            )

    def events(self, key, stamp):
        row = self.db.execute(
            "SELECT body FROM event_index WHERE video_id=? AND stamp=?", (key, stamp)
        ).fetchone()
        if row is None:
            return None
        return [
            (Opportunity(**event), decode_view(view) if view else None)
            for event, view in json.loads(row[0])
        ]
