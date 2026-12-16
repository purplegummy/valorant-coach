"""Conservative, team-only defuse evidence from the public tournament overlay."""

import cv2
import numpy as np

from .action_evidence import Evidence


def _def_letters():
    """Stroke layout for the small DEF label in the English 720p broadcast."""
    ink = np.zeros((11, 28), dtype=np.uint8)
    ink[:, :2] = ink[:, 6:8] = 1
    ink[[0, 1, 9, 10], :8] = 1
    for x in (11, 20):
        ink[:, x : x + 2] = 1
        ink[[0, 1, 5, 6], x : x + 7] = 1
    ink[9:, 11:18] = 1
    return ink


_DEF = _def_letters()


def _defense_banner(frame):
    # Detect the winning side separately. ATK and DEF share the same headline.
    label = (frame[219:238, 580:618].min(axis=2) > 160).astype(np.uint8)
    if cv2.matchTemplate(label, _DEF, cv2.TM_CCOEFF_NORMED).max() < 0.68:
        return False
    title = (frame[160:202, 514:766].min(axis=2) > 160).astype(np.uint8)
    boxes = sorted(
        (x, width)
        for x, y, width, height, _ in cv2.connectedComponentsWithStats(title)[2][1:]
        if 24 <= height <= 32 and 3 <= y <= 11
    )
    # Eight glyphs of ROUND WIN, with the word gap and a wide W.
    expected = ((9, 24), (37, 24), (67, 22), (95, 23), (124, 23), (161, 35), (199, 17), (220, 22))
    return len(boxes) == len(expected) and all(
        abs(x - start) <= 4 and abs(width - size) <= 4
        for (x, width), (start, size) in zip(boxes, expected, strict=True)
    )


class DefuseDetector:
    """Call at public HUD ticks, including frames where the observer plate disappears."""

    def __init__(self, evidence: Evidence):
        self.evidence = evidence
        self.last_ms = None
        self._reset()

    def _reset(self):
        self.map_name = None
        self.progress_ms = None
        self.full_ms = None
        self.banner_ms = None

    def read(self, frame, ms, name, current_phase):
        if (
            self.last_ms is None
            or not 0 < ms - self.last_ms <= 500
            or (name and self.map_name and name != self.map_name)
            or (self.full_ms is not None and ms - self.full_ms > 3000)
        ):
            self._reset()
        self.last_ms = ms
        if self.full_ms is None:
            # The clock can replace the planted icon just before the last bar
            # frame. Permit that only immediately after observed defuse progress.
            continuing = self.progress_ms is not None and ms - self.progress_ms <= 500
            planted = current_phase == "planted" and name is not None
            if not planted and not continuing:
                self._reset()
                return None
            kind, full, _ = self.evidence._progress(frame, None, "planted")
            if kind != "defuse":
                self._reset()
            elif continuing and full:
                self.full_ms = ms
            elif planted:
                self.map_name = name
                self.progress_ms = ms
            else:
                self._reset()
            return None
        if not _defense_banner(frame):
            self.banner_ms = None
            return None
        if self.banner_ms is None:
            self.banner_ms = ms
            return None
        result = dict(
            ms=ms,
            previous_ms=self.progress_ms,
            player=None,
            type="defuse",
            evidence=dict(
                confirmed_banner=True,
                winner="defense",
                full_bar_ms=self.full_ms,
                first_banner_ms=self.banner_ms,
                personal_full_progress=False,
            ),
            origin="heuristic",
            map_name=self.map_name,
            segment=None,
            scope="team",
        )
        self._reset()
        return result
