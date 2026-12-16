"""Single-frame broadcast evidence. A displayed row may predate the current camera."""

from dataclasses import dataclass

import cv2
import numpy as np

from .broadcast import cut, gray, near


@dataclass(frozen=True)
class EvidenceLayout:
    """Reference coordinates at 1280x720. Feed strips use horizontal bounds only."""

    rows: tuple = (64, 90, 116, 142)
    height: int = 23
    killer: tuple = (924, 1070)
    victim: tuple = (1223, 1269)
    killer_color: tuple = (1100, 1145)
    victim_color: tuple = (1199, 1224)
    bar: tuple = (555, 124, 725, 134)
    banner: tuple = (555, 97, 725, 114)
    fill_hue: int = 30
    suffix_width: int = 72
    name_scale: float = 1.41

    def __post_init__(self):
        if self.height < 17 or any(y < 0 or y + self.height > 720 for y in self.rows):
            raise ValueError("Invalid feed rows")
        for a, b in (self.killer, self.victim, self.killer_color, self.victim_color):
            if not 0 <= a < b <= 1280:
                raise ValueError("Invalid feed column")
        if any(b - a < 29 for a, b in (self.killer, self.victim)):
            raise ValueError("Feed portrait window too small")
        for x, y, r, b in (self.bar, self.banner):
            if not (0 <= x < r <= 1280 and 0 <= y < b <= 720):
                raise ValueError("Invalid progress box")
        if (
            self.bar[2] - self.bar[0] < 10
            or self.banner[3] - self.banner[1] < 15
            or not 0.5 <= self.name_scale <= 3
        ):
            raise ValueError("Invalid progress geometry")


def _team(patch, hues):
    h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    votes = [float((near(h, c) & (s > 45) & (v > 100)).mean()) for c in hues]
    if max(votes) < 0.36 or max(votes) < 1.5 * min(votes):
        return None
    return int(np.argmax(votes))


def _ink(patch):
    # Remove the underlying live scene while preserving thin bright text.
    return cv2.morphologyEx(patch.min(2), cv2.MORPH_TOPHAT, np.ones((5, 5), np.uint8))


def _same_name(plate, banner, layout):
    """Compare all of the HUD name with the centered banner prefix, ignoring its verb."""
    ink = _ink(plate)
    cols = np.flatnonzero((ink > 65).sum(axis=0) >= 2)
    if len(cols) < 13 or cols[0] > 4 or cols[-1] >= ink.shape[1] - 1 or ink.shape[0] < 6:
        return False
    name = ink[2:-2, : cols[-1] + 1]
    for offset in (-0.06, -0.02, 0.02, 0.06):
        width = round(name.shape[1] * (layout.name_scale + offset))
        start = round((banner.shape[1] - width - layout.suffix_width) / 2)
        if start < 0 or start + width + 3 > banner.shape[1]:
            continue
        target = banner[:, max(0, start - 2) : start + width + 3]
        ref = cv2.resize(name, (width, 15))
        if cv2.matchTemplate(target, ref, cv2.TM_CCOEFF_NORMED).max() >= 0.70:
            return True
    return False


class Evidence:
    def __init__(self, profile, config):
        self.hud = profile.layout
        try:
            self.layout = EvidenceLayout(**config.get("evidence", {}))
        except TypeError as error:
            raise ValueError("Invalid action evidence configuration") from error
        # Feed portraits are smaller and more tightly cropped than the observed agent.
        self.bank = {
            agent: [
                cv2.resize(p, (size, size))[y : y + 17, 3:-3]
                for p in portraits
                for size in (29, 32, 35)
                for y in (4, 8, 11)
            ]
            for agent, portraits in profile.portraits.items()
            if portraits
        }
        self.bank = {
            agent: [t for t in templates if t.std() >= 6] for agent, templates in self.bank.items()
        }

    def _portrait(self, patch):
        scores = sorted(
            (
                (
                    max(cv2.matchTemplate(patch, t, cv2.TM_CCOEFF_NORMED).max() for t in templates),
                    agent,
                )
                for agent, templates in self.bank.items()
                if templates
            ),
            reverse=True,
        )
        if not scores or scores[0][0] < self.hud.portrait_cutoff:
            return None
        if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.05:
            return None
        return scores[0][1]

    def _feed(self, frame):
        layout = self.layout
        for y in layout.rows:
            strip = frame[y : y + layout.height]
            a = _team(strip[:, slice(*layout.killer_color)], self.hud.hues)
            b = _team(strip[:, slice(*layout.victim_color)], self.hud.hues)
            if a is None or b is None or a == b:
                continue
            victim = self._portrait(gray(strip[:, slice(*layout.victim)][:, ::-1]))
            if victim:
                killer = self._portrait(gray(strip[:, slice(*layout.killer)]))
                if killer:
                    yield f"{self.hud.sides[a]} {killer}", f"{self.hud.sides[b]} {victim}"

    def _progress(self, frame, team, phase):
        layout = self.layout
        missing = (None, False, False)
        if phase not in ("clock", "planted"):
            return missing
        bar = cut(frame, layout.bar)
        h, s, v = cv2.split(cv2.cvtColor(bar, cv2.COLOR_BGR2HSV))
        filled = (near(h, layout.fill_hue) & (s > 22) & (s < 120) & (v > 200)).mean(axis=0) >= 0.7
        visible = np.flatnonzero(filled)
        if len(visible) < 8 or visible[0] > 3 or filled[: visible[-1] + 1].mean() < 0.85:
            return missing
        banner = _ink(cut(frame, layout.banner))
        if np.count_nonzero((banner > 22).sum(axis=0) >= 2) < 35:
            return missing
        # In this layout the defuse bar has a dark left edge. After round end the
        # old defuse banner can persist with a new clock. Don't read that as a plant.
        if phase == "clock" and v[:, 0].mean() < 200:
            return missing
        kind, side = ("plant", "attack") if phase == "clock" else ("defuse", "defense")
        personal = (
            team in (0, 1)
            and self.hud.sides[team] == side
            and _same_name(cut(frame, self.hud.name), banner, layout)
        )
        return kind, bool(filled.mean() >= 0.96), personal

    def read(self, frame, team, phase):
        progress, full, personal = self._progress(frame, team, phase)
        return dict(feed=tuple(self._feed(frame)), progress=progress, full=full, personal=personal)
