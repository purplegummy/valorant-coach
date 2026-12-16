"""Compare an observer minimap with its source frame. Never writes model data."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from valorant_coach.minimap import crop
from valorant_coach.pipeline import load
from valorant_coach.video import capture


def panel(frame, source, timestamp):
    minimap = crop(frame)
    context = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    h, w = minimap.shape[:2]
    result = np.zeros((360, w + 640, 3), dtype=np.uint8)
    result[:h, :w] = minimap
    result[:, w:] = context
    cv2.putText(
        result,
        f"{source}  {timestamp} ms",
        (8, 331),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return result


def main():
    jobs = {j["id"]: j for j in load(Path("fixtures/tournaments.json"))}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=jobs)
    parser.add_argument("ms", nargs="+", type=int)
    args = parser.parse_args()
    if len(args.ms) > 12 or min(args.ms) < 0:
        parser.error("Use up to twelve nonnegative source timestamps in milliseconds.")
    cv2.setNumThreads(1)
    rows = []
    with capture(jobs[args.source]["path"]) as cap:
        for requested in args.ms:
            if not cap.set(cv2.CAP_PROP_POS_MSEC, requested):
                parser.error(f"Seek failed at {requested} ms")
            ok, frame = cap.read()
            if not ok:
                parser.error(f"No frame at {requested} ms")
            actual = round(cap.get(cv2.CAP_PROP_POS_MSEC))
            if abs(actual - requested) > 50:
                parser.error(f"Seek to {requested} ms returned {actual} ms")
            rows.append(panel(frame, args.source, actual))
    target = Path("data/minimap-audit") / f"{args.source}-{args.ms[0]}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), np.vstack(rows)):
        raise OSError(f"Could not save {target}")
    print(target)


if __name__ == "__main__":
    main()
