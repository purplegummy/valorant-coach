"""Optional source-specific POV gate. Templates never leave local memory."""

from dataclasses import dataclass

import cv2
import numpy as np

# Provisional 16:9 regions in normalized 1280x720 screen space.
ICONS = ((508, 652, 545, 686), (584, 652, 621, 686), (660, 652, 695, 686))
SWITCH = (108, 569, 182, 583)
BUY = (551, 111, 729, 157)


def screen(frame):
    if abs(frame.shape[1] / frame.shape[0] - 16 / 9) > 0.04:
        raise ValueError("POV calibration needs uncropped 16:9 footage")
    return cv2.cvtColor(cv2.resize(frame, (1280, 720)), cv2.COLOR_BGR2GRAY)


@dataclass(frozen=True)
class Cue:
    box: tuple[int, int, int, int]
    patch: np.ndarray

    @classmethod
    def from_frame(cls, gray, box):
        x, y, r, b = box
        patch = gray[y:b, x:r].copy()
        if patch.std() < 6:
            raise ValueError("Blank HUD reference. Check sample timestamps.")
        return cls(box, patch)

    def match(self, gray):
        x, y, r, b = self.box
        region = gray[y - 4 : b + 4, x - 4 : r + 4]
        return float(cv2.matchTemplate(region, self.patch, cv2.TM_CCOEFF_NORMED).max())


class Hud:
    def __init__(self, own, spectator, buy):
        gray = screen(own)
        self.icons = [Cue.from_frame(gray, box) for box in ICONS]
        self.switch = Cue.from_frame(screen(spectator), SWITCH)
        self.buy = Cue.from_frame(screen(buy), BUY)

    def frame_mode(self, frame):
        gray = screen(frame)
        if self.switch.match(gray) >= 0.55:
            return "spectator"
        if self.buy.match(gray) >= 0.65:
            return "buy_phase"
        return "playing" if sum(icon.match(gray) >= 0.5 for icon in self.icons) >= 2 else "unknown"

    def classify(self, frames):
        confirmed = 0
        for frame in frames:
            mode = self.frame_mode(frame)
            if mode in ("spectator", "buy_phase"):
                return mode
            confirmed += mode == "playing"
        return "playing" if confirmed >= 2 else "unknown"


def calibrate(cap, timestamps):
    frames = []
    for at in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, at)
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Cannot decode HUD reference")
        frames.append(frame)
    return Hud(*frames)
