"""Audit red marker candidates in the prepared, reviewed personal POV queue only."""

import json
from pathlib import Path

import cv2
import numpy as np

from valorant_coach.minimap import crop
from valorant_coach.video import capture

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/roundview-personal"
OUTPUT = ROOT / "data/pov-sightings"
STEP_MS = 200
RADIUS = np.hypot(*np.mgrid[-7:8, -7:8])
Point = tuple[int, int]


def candidates(image: np.ndarray) -> tuple[list[Point], list[Point]]:
    """Propose components, then reject bright symbols and red-centered crosses."""
    blue, green, red = cv2.split(image.astype(np.int16))
    color = red - np.maximum(blue, green)
    mask = (color > 30) & (red >= 95) & (np.abs(blue - green) < 65)
    neutral = (np.ptp(image, axis=2) < 26) & (green >= 80) & (green < 160)
    raw, filtered = [], []
    stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2]
    for left, top, width, height, area in stats[1:].tolist():
        if not (40 <= area <= 155 and 7 <= width <= 16 and 7 <= height <= 16):
            continue
        x, y = left + width // 2, top + height // 2
        if (x - 152) ** 2 + (y - 141) ** 2 > 136**2 or not 13 <= y < len(image) - 13:
            continue
        if neutral[y - 13 : y + 14, x - 13 : x + 14].mean() < 0.2:
            continue
        raw.append((x, y))
        patch = color[y - 7 : y + 8, x - 7 : x + 8]
        center = patch[RADIUS < 2]
        ring = patch[(RADIUS > 2) & (RADIUS < 5)]
        bright = image[y - 1 : y + 2, x - 1 : x + 2].mean() > 165
        if not bright and center.max() <= 85 and center.mean() <= 1.53 * ring.mean():
            filtered.append((x, y))
    return raw, filtered


def near(point: Point, previous: list[Point], limit: int) -> bool:
    x, y = point
    return any((x - u) ** 2 + (y - v) ** 2 <= limit**2 for u, v in previous)


def review(item: dict) -> dict:
    source = item["source"]
    start = item["start_ms"]
    path = QUEUE / Path(item["src"]).name
    if not path.name.startswith("pov-") or path.is_symlink():
        raise ValueError("Expected a local personal review excerpt")
    rows = []
    due = 0
    previous, older, baseline = [], [], []
    with capture(str(path)) as cap:
        while cap.grab():
            elapsed = round(cap.get(cv2.CAP_PROP_POS_MSEC))
            if elapsed < due:
                continue
            due += STEP_MS
            ok, frame = cap.retrieve()
            if not ok or abs(frame.shape[1] / frame.shape[0] - 16 / 9) > 0.04:
                raise ValueError("Need an uncropped 16:9 player clip")
            ms = start + elapsed
            if ms >= item["end_ms"]:
                break
            if rows and not 0 < ms - rows[-1]["ms"] <= STEP_MS + 60:
                previous, older, baseline = [], [], []
            image = crop(frame)
            raw, points = candidates(image)
            sustained = [p for p in points if near(p, previous, 9) and near(p, older, 15)]
            loose = [p for p in raw if near(p, baseline, 9)]
            rows.append(dict(ms=ms, loose_xy=loose or None, candidate_xy=sustained or None))
            older, previous, baseline = previous, points, raw
            if sustained:
                for p in sustained:
                    cv2.circle(image, p, 11, (0, 255, 255), 1)
                cv2.imwrite(str(OUTPUT / f"{source}-{ms}.png"), image)
    return dict(source=source, start_ms=start, end_ms=item["end_ms"], rows=rows)


def main():
    cv2.setNumThreads(1)
    queue = json.loads((QUEUE / "playlist.json").read_bytes())
    if queue["report"].get("player_pov") is not True:
        raise ValueError("Never use an observer feed for this audit")
    OUTPUT.mkdir(exist_ok=True)
    reviewed = json.loads((ROOT / "fixtures/pov-review.json").read_bytes())
    approved = {(s["video"], s["start_ms"], s["end_ms"]) for s in reviewed}
    clips = []
    for item in queue["items"]:
        key = (item["source"], item["start_ms"], item["end_ms"])
        if key not in approved or not item["points"]:
            print("Skipped", key)
            continue
        clip = review(item)
        clips.append(clip)
        print(
            key,
            len(clip["rows"]),
            "samples",
            sum(bool(r["loose_xy"]) for r in clip["rows"]),
            "loose",
            [r["ms"] for r in clip["rows"] if r["candidate_xy"]],
            "sustained",
        )
    payload = dict(origin="heuristic", units="minimap crop pixels", step_ms=STEP_MS, clips=clips)
    (OUTPUT / "candidates.json").write_text(json.dumps(payload), encoding="utf-8")


if __name__ == "__main__":
    main()
