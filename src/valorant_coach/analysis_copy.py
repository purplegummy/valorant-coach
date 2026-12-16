"""Build a compact 1 Hz HUD scan copy. Action windows still use the full source."""

import shutil
import subprocess
from pathlib import Path

from .video import LocalMedia


def prepare_copy(job):
    source, duration = LocalMedia().probe(job["path"])
    target = Path(job["copy"])
    if target.is_file():
        if target.stat().st_mtime_ns < Path(source).stat().st_mtime_ns:
            raise ValueError("Analysis copy predates source. Choose a new copy path.")
        return
    if shutil.disk_usage(target.parent).free < 12 * 1024**3:
        raise ValueError("Low disk space for scan copy")
    if target.suffix.lower() != ".mp4":
        raise ValueError("Use an MP4 analysis copy")
    pending = target.with_suffix(".partial.mp4")
    # Rounding frame timestamps upwards picks the last frame at/before each tick.
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-threads",
        "8",
        "-skip_frame",
        "noref",
        "-i",
        source,
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        "fps=1:round=up",
        "-frames:v",
        str(round(duration / 1000)),
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-g",
        "5",
        "-bf",
        "0",
        str(pending),
    ]
    result = subprocess.run(args, timeout=max(300, duration // 1000))
    if result.returncode or abs(LocalMedia().probe(str(pending))[1] - duration) > 500:
        raise ValueError("Incomplete HUD analysis copy")
    pending.replace(target)
