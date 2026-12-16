"""Record only a selected VALORANT window locally, with no audio."""

import ctypes
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path("data/tools/wgc").resolve()))
from windows_capture import WindowsCapture  # noqa: E402


def record(hwnd):
    title = ctypes.create_unicode_buffer(256)
    ctypes.windll.user32.GetWindowTextW(hwnd, title, len(title))
    if title.value.strip() != "VALORANT":
        raise ValueError("Expected the Valorant game window")
    folder = Path("data/ranked")
    folder.mkdir(exist_ok=True)
    target = folder / time.strftime("ranked-%Y%m%d-%H%M%S.mkv")
    stop = target.with_suffix(".stop")
    print(target, flush=True)
    cv2.setNumThreads(1)
    closed = threading.Event()
    latest = None
    capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False)

    @capture.event
    def on_frame_arrived(frame, control):
        nonlocal latest
        latest = cv2.resize(frame.frame_buffer, (1280, 720))

    @capture.event
    def on_closed():
        closed.set()

    handle = capture.start_free_threaded()
    fps = 24
    try:
        start = time.monotonic()
        while latest is None and time.monotonic() - start < 300 and not closed.is_set():
            time.sleep(0.05)
        if latest is None:
            raise RuntimeError("No frames from Valorant")
        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgra",
            "-s",
            "1280x720",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p3",
            "-b:v",
            "3500k",
            "-maxrate",
            "5M",
            "-bufsize",
            "7M",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "48",
            "-cluster_time_limit",
            "2000",
            str(target),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            start = time.monotonic()
            for i in range(80 * 60 * fps):
                if closed.is_set():
                    break
                if i % fps == 0 and (stop.exists() or shutil.disk_usage(folder).free < 5 * 1024**3):
                    break
                frame = latest
                encoder.stdin.write(memoryview(frame))
                if i % (fps * 10) == 0:
                    print(i // fps, frame.shape, round(frame[:, :, :3].mean(), 2), flush=True)
                time.sleep(max(0, start + (i + 1) / fps - time.monotonic()))
    finally:
        if not closed.is_set():
            handle.stop()


if __name__ == "__main__":
    record(int(sys.argv[1]))
