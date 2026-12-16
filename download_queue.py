"""Fetch a bounded batch from the approved tournament playlist. No chat loop."""

import argparse
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from valorant_coach.pipeline import atomic, load

DATA = Path("data")
OUT = DATA / "pro"
LIMIT = 9 * 1024**3
RESERVE = 35 * 1024**3


def download(count):
    sys.path.insert(0, str(DATA / "tools/yt"))
    from yt_dlp import YoutubeDL

    OUT.mkdir(parents=True, exist_ok=True)
    pending = [
        r["id"]
        for r in load(Path("fixtures/santiago-queue.json"))
        if r.get("source") and not (OUT / (r["id"] + ".mp4")).exists()
    ][:count]
    states = {key: {"status": "Queued"} for key in pending}

    def update(key, status, **info):
        states[key] = dict(status=status, **info)
        atomic(DATA / "downloads.json", dict(items=states, updated=datetime.now(UTC).isoformat()))

    last = 0.0

    def progress(event):
        nonlocal last
        now = time.monotonic()
        if now - last < 2:
            return
        last = now
        size = event.get("downloaded_bytes", 0)
        if size > LIMIT or shutil.disk_usage(OUT).free < RESERVE:
            raise RuntimeError("Storage limit")
        update(
            current,
            "Downloading",
            size=size,
            total=event.get("total_bytes") or event.get("total_bytes_estimate"),
            speed=event.get("speed"),
            eta=event.get("eta"),
        )

    for current in pending:
        if shutil.disk_usage(OUT).free < RESERVE + LIMIT:
            update(current, "Paused for storage")
            break
        update(current, "Connecting")
        opts = dict(
            format="bestvideo[ext=mp4][vcodec^=avc1][height=720]/best[ext=mp4][height=720]",
            cachedir=False,
            noplaylist=True,
            max_filesize=LIMIT,
            overwrites=False,
            js_runtimes={"node": {}},
            progress_hooks=[progress],
            noprogress=True,
            outtmpl=str(OUT / "%(id)s.%(ext)s"),
        )
        try:
            with YoutubeDL(opts) as dl:
                dl.download(["https://www.youtube.com/watch?v=" + current])
            update(
                current,
                "Downloaded" if (OUT / (current + ".mp4")).is_file() else "Skipped · check size",
            )
        except Exception as exc:
            print(current, exc, flush=True)
            update(current, "Interrupted · check log")


if __name__ == "__main__":
    from watch_training import writer

    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, choices=range(1, 11), default=3)
    with writer(DATA / "downloads"):
        download(parser.parse_args().count)
