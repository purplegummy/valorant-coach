"""Bounded local rolling video for a user-selected YouTube broadcast."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

CACHE = Path("data/roundview-live")


def resolve(video_id):
    sys.path.insert(0, str(Path("data/tools/yt")))
    from yt_dlp import YoutubeDL

    with YoutubeDL(
        dict(
            quiet=True, no_warnings=True, noplaylist=True, cachedir=False, js_runtimes={"node": {}}
        )
    ) as downloader:
        info = downloader.extract_info(
            "https://www.youtube.com/watch?v=" + video_id, download=False
        )
    if info.get("live_status") != "is_live":
        return None
    streams = [s for s in info["formats"] if s["protocol"].startswith("m3u8")]
    video = max(
        (s for s in streams if s.get("height") == 720 and s.get("vcodec", "").startswith("avc1")),
        key=lambda s: s.get("fps") or 0,
    )
    audio = next((s for s in reversed(streams) if s.get("vcodec") == "none"), None)
    return info["title"], video["url"], audio["url"] if audio else None


def publish(state):
    temp = CACHE / "capture.tmp"
    temp.write_text(json.dumps(state), encoding="utf-8")
    for _ in range(10):
        try:
            temp.replace(CACHE / "capture.json")
            return
        except PermissionError:
            time.sleep(0.05)
    raise OSError("Could not update capture status")


def run(video_id):
    CACHE.mkdir(parents=True, exist_ok=True)
    state = {"id": video_id, "status": "Connecting", "title": "Live broadcast"}
    publish(state)
    deadline = time.time() + 6 * 3600
    while time.time() < deadline and shutil.disk_usage(CACHE).free > 2 * 1024**3:
        try:
            media = resolve(video_id)
        except Exception as err:
            print(type(err).__name__, flush=True)
            state["status"] = "Connection unavailable · retrying"
            publish(state)
            time.sleep(15)
            continue
        if not media:
            state["status"] = "Broadcast offline"
            break
        title, video, audio = media
        generation = str(time.time_ns())
        directory = CACHE / generation
        directory.mkdir()
        args = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
        for url in [video] + ([audio] if audio else []):
            args += ["-rw_timeout", "15000000", "-live_start_index", "-3", "-i", url]
        args += ["-map", "0:v:0"]
        if audio:
            args += ["-map", "1:a:0", "-bsf:a", "aac_adtstoasc"]
        args += [
            "-c",
            "copy",
            "-f",
            "hls",
            "-hls_time",
            "2",
            "-hls_list_size",
            "40",
            "-hls_segment_type",
            "fmp4",
            "-hls_flags",
            "delete_segments+temp_file+independent_segments",
            "-hls_segment_filename",
            "s%d.m4s",
            "live.m3u8",
        ]
        state.update(title=title, generation=generation, audio=bool(audio), status="Buffering")
        publish(state)
        proc = subprocess.Popen(args, cwd=directory, stderr=subprocess.DEVNULL)
        try:
            started = time.time()
            while proc.poll() is None:
                time.sleep(2)
                now = time.time()
                index = directory / "live.m3u8"
                last = index.stat().st_mtime if index.exists() else started
                if now - last > 45 or now > deadline or shutil.disk_usage(CACHE).free < 2 * 1024**3:
                    break
                if index.exists() and state["status"] != "Live":
                    state["status"] = "Live"
                    publish(state)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)
        state["status"] = "Reconnecting"
        publish(state)
        # Remove only this process's own obsolete fragments after a disconnect.
        for f in directory.iterdir():
            if re.fullmatch(r"(s\d+\.m4s|init\.mp4|live\.m3u8)(\.tmp)?", f.name):
                try:
                    f.unlink()
                except OSError:
                    pass
        time.sleep(5)
    if state["status"] != "Broadcast offline":
        state["status"] = "Capture stopped"
    publish(state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "video_id",
        type=lambda s: s if re.fullmatch(r"[\w-]{11}", s) else parser.error("Invalid ID"),
    )
    run(parser.parse_args().video_id)
