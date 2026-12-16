"""Read standard HUD glyphs and segmented charge bars from normalized, masked images."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class NumberBox:
    family: str
    center: tuple[int, int]
    width: int
    height: int
    pitch: int
    max_digits: int


FIELDS = {
    "clock": NumberBox("clock", (640, 31), 48, 17, 12, 3),
    "left": NumberBox("score", (549, 33), 26, 13, 10, 2),
    "right": NumberBox("score", (732, 33), 26, 13, 10, 2),
    "health": NumberBox("health", (410, 684), 56, 22, 16, 3),
    "armor": NumberBox("armor", (370, 684), 18, 9, 6, 2),
}


@dataclass(frozen=True)
class ChargeBar:
    name: str
    centers: tuple[int, ...]
    y: int = 696


PROFILES = {
    "omen": (
        ChargeBar("Shrouded Step", (515, 538)),
        ChargeBar("Paranoia", (602,)),
        ChargeBar("Dark Cover", (666, 690)),
        ChargeBar("From the Shadows", (753,)),
    )
}


def glyphs(frame, box, count):
    """Sample fixed-width glyph cells. Keep narrow ones distinct from wide digits."""
    cx, cy = box.center
    y = cy - box.height // 2
    patch = frame[y : y + box.height, cx - box.width // 2 : cx + box.width // 2]
    pixels = patch.min(2).astype(np.float32)
    if count < 1 or count > box.max_digits:
        return []
    if box.family == "clock":
        centers = (9, 26, 38)
        if count != 3 or not all(pixels[start : start + 4, 15:20].max() > 175 for start in (4, 13)):
            return []
    else:
        start = (box.width - count * box.pitch) // 2
        centers = range(start + box.pitch // 2, start + count * box.pitch, box.pitch)
        if (
            np.count_nonzero(np.hstack([pixels[:, :start], pixels[:, box.width - start :]]) > 205)
            > box.height * 0.4
        ):
            return []
    result = []
    for x in centers:
        cell = pixels[:, x - box.pitch // 2 : x + box.pitch // 2]
        lo, hi = np.percentile(cell, [30, 95])
        if hi < 145 or hi - lo < 32:
            return []
        result.append(np.clip((cell - lo) / (hi - lo), 0, 1))
    return result


def calibrate(frame, labels, templates):
    for name, digits in labels.items():
        if (
            name not in FIELDS
            or not isinstance(digits, str)
            or not digits.isascii()
            or not digits.isdigit()
        ):
            raise ValueError("Expected a HUD field and a string of digits")
        box = FIELDS[name]
        parts = glyphs(frame, box, len(digits))
        if len(parts) != len(digits):
            raise ValueError(f"Cannot isolate {name} digits for calibration")
        bank = templates.setdefault(box.family, [])
        for digit, img in zip(digits, parts, strict=True):
            bank.append([digit, img.round(3).tolist()])


def number(frame, box, templates):
    guesses = []
    for count in range(1, box.max_digits + 1):
        parts = glyphs(frame, box, count)
        if not parts:
            continue
        digits = ""
        for img in parts:
            distances = {}
            for digit, example in templates.get(box.family, []):
                error = float(np.mean(np.abs(img - example)))
                distances[digit] = min(error, distances.get(digit, 1))
            best = sorted(distances, key=distances.get)
            if (
                len(best) < 2
                or distances[best[0]] > 0.145
                or distances[best[1]] - distances[best[0]] < 0.025
            ):
                break
            digits += best[0]
        else:
            guesses.append(digits)
    if len(guesses) != 1:
        return None
    digits = guesses[0]
    if box.family == "clock":
        if len(digits) != 3 or int(digits[1]) > 5:
            return None
        return 60 * int(digits[0]) + int(digits[1:])
    if len(digits) > 1 and digits.startswith("0"):
        return None
    return int(digits)


def charges(frame, bar, hue=None):
    states = []
    y = bar.y
    center = round(sum(bar.centers) / len(bar.centers))
    # All standard slots have a small white HUD tick below the bar.
    if frame[y + 6 : y + 9, center - 2 : center + 3].min(2).max() < 180:
        return None
    for x in bar.centers:
        patch = frame[y - 2 : y + 3, x - 5 : x + 5].astype(np.int16)
        b, g, r = cv2.split(patch)
        filled = (g > 210) & (b > 130) & (g - r > 78) & (g - b > 25)
        if hue is not None:
            h, s, v = cv2.split(cv2.cvtColor(patch.astype(np.uint8), cv2.COLOR_BGR2HSV))
            filled = (
                (np.abs((h.astype(np.int16) - hue + 90) % 180 - 90) < 18) & (s > 70) & (v > 155)
            )
            g = patch.max(2)
        contrast = float(g.mean() - frame[y + 6 : y + 9, x - 5 : x + 5].max(2).mean())
        if filled.mean() > 0.68 and contrast > 18:
            states.append(True)
        elif (
            filled.mean() < 0.1
            and g.mean() > 105
            and contrast > 18
            and np.ptp(patch.mean((0, 1))) < 65
        ):
            states.append(False)
        else:
            return None
    if states != sorted(states, reverse=True):
        return None
    return sum(states)


def resources(frames, phase, agent, templates):
    """Require support from an earlier sample for each visible field independently."""

    def stable(read, ticking=False):
        value = read(frames[-1])
        if value is not None:
            for frame in reversed(frames[:-1]):
                previous = read(frame)
                if previous == value or (ticking and previous == value + 1):
                    return value
        return None

    def field(name, limit):
        value = stable(lambda f: number(f, FIELDS[name], templates), name == "clock")
        return value if value is not None and value <= limit else None

    left, right = field("left", 99), field("right", 99)
    return {
        "clock_seconds": field("clock", 100) if phase == "clock" else None,
        "score": [left, right] if None not in (left, right) else None,
        "health": field("health", 100),
        "armor": field("armor", 50),
        "charges": {
            bar.name: stable(lambda f, slot=bar: charges(f, slot))
            for bar in PROFILES.get((agent or "").casefold(), ())
        },
    }
