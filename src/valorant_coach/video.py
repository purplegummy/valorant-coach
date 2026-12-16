"""Local media adapter. No source URLs are passed to decoders."""

import math
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def local_mp4(path: str | None) -> Path:
    if not path:
        raise ValueError("No media attached to this synthetic record")
    if path.startswith(("//", "\\\\")) or "://" in path:
        raise ValueError("A local MP4 path is required")
    source = Path(path).resolve(strict=True)
    if not source.is_file() or source.suffix.lower() != ".mp4":
        raise ValueError("Select a local .mp4 file")
    with source.open("rb") as stream:
        if stream.read(12)[4:8] != b"ftyp":
            raise ValueError("Invalid MP4 header")
    return source


@contextmanager
def capture(path: str | None):
    cap = cv2.VideoCapture(str(local_mp4(path)), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError("Cannot decode MP4")
        yield cap
    finally:
        cap.release()


def run_tool(name: str, *args: str) -> str:
    exe = shutil.which(name)
    if not exe:
        raise ValueError(f"{name} unavailable. Install FFmpeg and add it to PATH.")
    try:
        result = subprocess.run(
            [exe, "-v", "error", *args],
            capture_output=True,
            timeout=120,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired as e:
        raise ValueError(f"{name} timed out. Try a shorter window.") from e
    if result.returncode:
        raise ValueError(f"{name} failed: {result.stderr[:500]}")
    return result.stdout.strip()


class LocalMedia:
    def probe(self, path: str) -> tuple[str, int]:
        source = str(local_mp4(path))
        with capture(source) as cap:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.read()[0] or not math.isfinite(fps) or fps <= 0:
                raise ValueError("Unreadable video or invalid FPS")
            seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        if shutil.which("ffprobe"):
            duration = run_tool(
                "ffprobe",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=duration",
                "-of",
                "csv=p=0",
                source,
            )
            if duration and duration != "N/A":
                seconds = float(duration)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Invalid duration")
        return source, round(seconds * 1000)

    def frame(self, path: str | None, at: int) -> tuple[int, bytes]:
        with capture(path) as cap:
            # Use the preceding frame on a constant-rate timeline.
            index = int(at * cap.get(cv2.CAP_PROP_FPS) / 1000)
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Could not decode frame")
            timestamp = round(cap.get(cv2.CAP_PROP_POS_MSEC))
            ok, png = cv2.imencode(".png", frame)
            if not ok:
                raise ValueError("Could not encode frame")
            return timestamp, png.tobytes()

    def clip(self, path: str | None, start: int, end: int) -> bytes:
        with TemporaryDirectory() as folder:
            output = Path(folder) / "clip.mp4"
            self.write_clip(path, start, end, output)
            return output.read_bytes()

    def write_clip(self, path: str | None, start: int, end: int, output: Path):
        """Encode to a fresh path. Validate a decoded frame before publication."""
        source = local_mp4(path)
        if output.exists():
            raise FileExistsError(str(output))
        run_tool(
            "ffmpeg",
            "-nostdin",
            "-ss",
            str(start / 1000),
            "-i",
            str(source),
            "-t",
            str((end - start) / 1000),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(output),
        )
        with capture(str(output)) as cap:
            if not cap.read()[0]:
                raise ValueError("No frames in clip. Widen the window.")


def synthetic_mp4(path: Path, index: int):
    """Moving geometric test card. Its motion is unrelated to fixture labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(str(path))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (480, 270))
    try:
        if not writer.isOpened():
            raise ValueError("MP4 encoder unavailable")
        rng = np.random.default_rng(index)
        card = rng.integers(20, 95, size=(270, 480, 3), dtype=np.uint8)
        for n in range(60):
            frame = np.roll(card, n, axis=1)
            cv2.rectangle(frame, (n * 6, 120), (n * 6 + 60, 180), (20, 200, 220), -1)
            cv2.putText(
                frame,
                f"SYNTHETIC {index}   {n * 50} ms",
                (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()
