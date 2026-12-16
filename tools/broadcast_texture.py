"""Offline observer-overlay audit. Outputs review crops, never training features."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def candidates(frame):
    """Return unlabeled screen patches above possible nameplates on a 720p frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (43, 85, 95), (77, 255, 255))
    stats = cv2.connectedComponentsWithStats(green)[2]
    for x, y, w, h, _area in stats[1:]:
        # These broadcast-specific bounds trade away short or missing nameplates.
        if not (26 <= w <= 56 and h <= 6 and 160 < x < 1100 and 160 < y < 595):
            continue
        mid, radius = x + w // 2, int(0.23 * w)
        patch = frame[y - int(w * 1.15) : y - 4, mid - radius : mid + radius]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        detail = np.abs(cv2.Laplacian(gray, cv2.CV_32F)).mean()
        yield (int(mid), int(y)), round(float(detail), 2), patch


def audit(path, times, output):
    capture = cv2.VideoCapture(path)
    previews = []
    try:
        for ms in times:
            capture.set(cv2.CAP_PROP_POS_MSEC, ms)
            ok, frame = capture.read()
            if not ok or abs(capture.get(cv2.CAP_PROP_POS_MSEC) - ms) > 50:
                raise ValueError(f"Could not seek to {ms} ms")
            frame = cv2.resize(frame, (1280, 720))
            readings = []
            for (x, y), detail, patch in candidates(frame):
                readings.append(dict(screen_center_x=x, screen_base_y=y, detail=detail))
                if output:
                    card = np.zeros((200, 200, 3), dtype=np.uint8)
                    card[:150, :130] = cv2.resize(
                        frame[y - 125 : y + 25, x - 65 : x + 65], (130, 150)
                    )
                    card[:150, 135:] = cv2.resize(patch, (65, 150))
                    for line, text in enumerate((f"{ms} ms", f"x {x}   detail {detail}")):
                        cv2.putText(card, text, (5, 170 + 21 * line), 0, 0.46, (255, 255, 255), 1)
                    previews.append(card)
            print(json.dumps(dict(ms=ms, candidates=readings)))
    finally:
        capture.release()
    if output and previews:
        cols = min(5, len(previews))
        previews.extend(np.zeros_like(previews[0]) for _ in range(-len(previews) % cols))
        sheet = np.vstack(
            [np.hstack(previews[i : i + cols]) for i in range(0, len(previews), cols)]
        )
        if not cv2.imwrite(str(output), sheet):
            raise OSError("Could not write sheet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = json.loads(Path("fixtures/tournaments.json").read_text(encoding="utf-8-sig"))
    sources = {j["id"]: j["path"] for j in jobs}
    parser.add_argument("source", choices=sources)
    parser.add_argument("times", nargs="+", type=int, help="Broadcast timestamps in ms")
    parser.add_argument("--sheet", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    audit(sources[args.source], args.times, args.sheet)
