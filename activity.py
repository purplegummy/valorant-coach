"""Small local projections for the tournament review UI. Notes stay out of training."""

import json
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def read(path):
    return json.loads(path.read_bytes()) if path.exists() else {}


def activity():
    jobs = read(ROOT / "fixtures/tournaments.json")
    playlist = read(ROOT / "fixtures/santiago-queue.json")
    titles = {r["id"]: r["title"] for r in playlist}
    scheduled = [r["id"] for r in playlist if r.get("source")]
    staging = read(DATA / "staging.json")
    downloads = read(DATA / "downloads.json")
    queue = downloads.get("items", {})
    active = {Path(j["path"]).stem: j for j in jobs}
    videos = []
    for key in dict.fromkeys([*scheduled, *queue, *active]):
        job = active.get(key, {})
        path = ROOT / job.get("path", f"data/pro/{key}.mp4")
        row = dict(queue.get(key, {}))
        if path.is_file():
            row.update(
                status="Downloaded" if job else staging.get(key, "Waiting for map checks"),
                size=path.stat().st_size,
            )
        elif not row:
            row["status"] = "Waiting for video"
        videos.append(
            dict(id=key, source=job.get("id"), title=titles.get(key) or job["tournament"], **row)
        )
    return dict(
        videos=videos,
        updated=downloads.get("updated"),
        free=shutil.disk_usage(DATA).free,
        expansion=read(DATA / "real.sqlite.expanded/progress.json"),
    )


def notes(entry=None, database=DATA / "review-notes.sqlite"):
    with closing(sqlite3.connect(database)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY, vod TEXT, context TEXT, body TEXT, created TEXT)""")
        if entry is not None:
            if not isinstance(entry, dict):
                raise ValueError
            fields = [entry.get(k) for k in ("vod", "context", "body")]
            for field, limit in zip(fields, (32, 180, 2000), strict=True):
                if not isinstance(field, str) or not field.strip() or len(field) > limit:
                    raise ValueError
            if entry["vod"] not in {v["id"] for v in activity()["videos"]}:
                raise ValueError
            db.execute(
                "INSERT INTO notes(vod, context, body, created) VALUES (?,?,?,?)",
                (*fields, datetime.now(UTC).isoformat()),
            )
        return [dict(row) for row in db.execute("SELECT * FROM notes ORDER BY id DESC")]
