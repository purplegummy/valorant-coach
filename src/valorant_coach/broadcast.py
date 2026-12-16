"""Offline first-person observer HUD adapter. All examples are local calibration data."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .minimap import MapReference, crop, fit, walls
from .positions import MAP, consistent, density, peaks
from .resources import PROFILES, charges, resources
from .video import capture


@dataclass(frozen=True)
class Layout:
    portrait: tuple = (318, 634, 353, 669)
    name: tuple = (356, 644, 423, 660)
    header: tuple = (612, 6, 648, 17)
    health_rows: tuple = (394, 464, 535, 606, 676)
    health_spans: tuple = ((50, 217), (1063, 1230))
    hues: tuple = (0, 85)
    teams: tuple = ("red", "teal")
    sides: tuple = ("attack", "defense")
    clock_box: tuple = (615, 18, 666, 44)
    score_boxes: tuple = ((526, 6, 574, 37), (706, 6, 754, 37))
    live_cutoff: float = 0.65
    portrait_cutoff: float = 0.73
    ambiguity: float = 0.065
    check_name: bool = True

    def __post_init__(self):
        for box in [self.portrait, self.name, self.header, self.clock_box, *self.score_boxes]:
            if (
                len(box) != 4
                or not all(type(n) is int for n in box)
                or not (0 <= box[0] < box[2] <= 1280 and 0 <= box[1] < box[3] <= 720)
            ):
                raise ValueError("Invalid broadcast HUD box")
        if (
            not len(self.teams) == len(self.hues) == len(self.sides) == 2
            or len(self.health_spans) != 2
        ):
            raise ValueError("Expected two team profiles")


def cut(image, box):
    x, y, r, b = box
    return image[y:b, x:r]


def corr(a, b):
    if a.shape != b.shape or a.std() < 6 or b.std() < 6:
        return 0.0
    return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])


def gray(a):
    return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)


def near(hue, center):
    return np.abs((hue.astype(np.int16) - center + 90) % 180 - 90) < 18


def team_index(chip, layout):
    h, s, v = cv2.split(cv2.cvtColor(chip, cv2.COLOR_BGR2HSV))
    mask = np.zeros(h.shape, bool)
    mask[-11:, :10] = True
    mask[:3, :] = mask[:, -2:] = True
    mask &= (s > 42) & (v > 115)
    votes = [int(np.count_nonzero(mask & near(h, c))) for c in layout.hues]
    if max(votes) < 30 or max(votes) < 1.4 * min(votes):
        return None
    return int(np.argmax(votes))


def roster(frame, layout):
    # Infer which column is friendly anew, including after a side swap.
    counts = [0, 0]
    seen = []
    for column, (x, r) in enumerate(layout.health_spans):
        rows = []
        for y in layout.health_rows:
            # A health bar grows inward from the portrait. A colored patch in
            # the transparent background of an eliminated player is insufficient.
            strip = frame[y - 6 : y + 7, x:r]
            h, s, v = cv2.split(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV))
            active = (s > 75) & (v > 140)
            strengths = []
            for hue in layout.hues:
                mask = active & near(h, hue)
                if column:
                    mask = mask[:, ::-1]
                band = mask[4:9]
                strength = 0
                if mask[[0, 1, 11, 12], :5].sum() < 6:
                    if band[:, :5].sum() >= 6:
                        strength = int(band.sum(axis=1).max())
                    # A 1 HP bar may span just two pixels. Check the health
                    # numeral area for supporting ink, rejecting bright flashes.
                    if strength < 4 and band[:, :3].sum() >= 3:
                        left = x if column else r - 27
                        ink = frame[y - 20 : y - 8, left : left + 29].min(axis=2)
                        if 9 <= (ink > 175).sum() < 130:
                            strength = 4
                strengths.append(strength)
            rows.append(strengths)
        votes = np.sum(rows, axis=0)
        team = int(np.argmax(votes))
        if team in seen or max(votes) < 35 or max(votes) < 3 * min(votes):
            return None, None
        seen.append(team)
        counts[team] = sum(row[team] >= 4 for row in rows)
    return counts, seen


def roster_counts(frame, layout):
    return roster(frame, layout)[0]


def phase(frame, layout):
    timer = cut(frame, layout.clock_box).astype(np.int16)
    b, g, r = cv2.split(timer)
    red = (r > 150) & (r - g > 70) & (r - b > 55)
    if red.mean() > 0.17 and red[:, :8].mean() < 0.21 and red[:, -8:].mean() < 0.21:
        return "planted"
    bright = timer.min(2) > 165
    if 0.075 < bright.mean() < 0.62 and all(
        section.mean() > 0.035 for section in np.array_split(bright, 3, axis=1)
    ):
        return "clock"
    return None


def symbols(patch):
    """Isolate bright vertical components, ignoring punctuation and label text."""
    mask = (patch.min(2) > 170).astype(np.uint8)
    boxes = sorted(
        (x, y, w, h)
        for x, y, w, h, _ in cv2.connectedComponentsWithStats(mask)[2][1:].tolist()
        if h >= 0.52 * len(patch)
    )
    return [
        (
            w / h,
            cv2.resize(
                mask[y : y + h, x : x + w].astype(np.float32),
                (12, 20),
                interpolation=cv2.INTER_AREA,
            ),
        )
        for x, y, w, h in boxes
    ]


def calibrate_panel(frames, layout, rows):
    bank = {"score": [], "timer": []}
    for t, clock, left, right in rows:
        for key, label, box in zip(
            ("timer", "score", "score"),
            (clock, left, right),
            (layout.clock_box, *layout.score_boxes),
            strict=True,
        ):
            if label is None:
                continue
            cells = symbols(cut(frames[t], box))
            if (
                not isinstance(label, str)
                or not label.isascii()
                or not label.isdigit()
                or len(label) != len(cells)
            ):
                raise ValueError(f"Check {key} calibration at {t}")
            for d, (ratio, img) in zip(label, cells, strict=True):
                bank[key].append([int(d), ratio, img.tolist()])
    return bank


def read_panel(patch, bank):
    digits = []
    for ratio, img in symbols(patch):
        errors = {}
        for d, r, ref in bank:
            err = float(np.mean(np.abs(ref - img))) + abs(r - ratio)
            errors[d] = min(errors.get(d, 2.0), err)
        order = sorted(errors, key=errors.get)
        if len(order) < 2 or errors[order[0]] > 0.145 or errors[order[1]] - errors[order[0]] < 0.03:
            return None
        digits.append(order[0])
    return digits


def panel_values(frames, layout, bank, phase):
    def read(key, box):
        values = [read_panel(cut(f, box), bank[key]) for f in frames]
        return values[-1] if values[-1] in values[:-1] else None

    scores = [read("score", b) for b in layout.score_boxes]
    score = None
    if all(ds and len(ds) <= 2 for ds in scores):
        score = [sum(d * 10**i for i, d in enumerate(reversed(ds))) for ds in scores]
    clock = None
    if phase == "clock":
        ds = read("timer", layout.clock_box)
        if ds and len(ds) == 3 and ds[1] < 6:
            total = ds[0] * 60 + ds[1] * 10 + ds[2]
            if total <= 100:
                clock = total
    return score, clock


def marker(image, templates):
    """Match the observed agent AND a white observer halo. Opposite teams can share an agent."""
    if not templates:
        return None
    rim = density((image.min(2) > 165) & (np.ptp(image, axis=2) < 70), 4.9, 6.7)[4:-4, 4:-4]
    similarity = np.maximum.reduce(
        [cv2.matchTemplate(image, t, cv2.TM_CCOEFF_NORMED) for t in templates]
    )
    score = similarity + 0.65 * rim
    score[(rim < 0.18) | (similarity < 0.58)] = 0
    choices = peaks(score, 0.79, 2)
    if not choices:
        return None
    x, y = choices[0]
    if len(choices) > 1 and score[y, x] - score[choices[1][1], choices[1][0]] < 0.08:
        return None
    return x + 4, y + 4


def allies(image, hue, own):
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    color = near(h, hue) & (s > 65) & (v > 120)
    ring = density(color, 4, 7)
    core = density((image.min(2) < 80) & (s > 40), 0, 4)
    rank = ring + 0.35 * core - 0.5 * density(color, 0, 3)
    rank[(ring < 0.14) | (core < 0.20)] = 0
    return [
        (x, y) for x, y in peaks(rank, 0.28, 8) if not own or np.hypot(x - own[0], y - own[1]) > 11
    ]


def wall_match(image, maps):
    edges = cv2.dilate(walls(image), np.ones((5, 5), np.uint8))
    scores = sorted(
        ((float((edges[m > 0] > 0).mean()), name) for name, m in maps.items()), reverse=True
    )
    if not scores or scores[0][0] < 0.58 or len(scores) > 1 and scores[0][0] - scores[1][0] < 0.12:
        return None
    return scores[0][1]


class Broadcast:
    def __init__(self, layout, header, portraits, markers, maps, refs, templates):
        self.layout = layout
        self.header = header
        self.portraits = portraits
        self.markers = markers
        self.maps = maps
        self.refs = refs
        self.templates = templates
        self.panel = {}
        self.alignments = {name: fit(refs[name].edges, edges) for name, edges in maps.items()}

    def identify(self, frame, *, require_abilities=True):
        layout = self.layout
        x, y, r, b = layout.header
        patch = gray(frame[max(0, y - 3) : b + 3, max(0, x - 6) : r + 6])
        if cv2.matchTemplate(patch, self.header, cv2.TM_CCOEFF_NORMED).max() < layout.live_cutoff:
            return None, "missing_broadcast_header"
        chip = cut(frame, layout.portrait)
        team = team_index(chip, layout)
        if team is None:
            return None, "unknown_team"
        # Compare the portrait interior in grayscale to tolerate tinted team panels.
        p = gray(chip)[2:-2, 3:-3]
        ranks = sorted(
            ((max(corr(p, ref) for ref in refs), agent) for agent, refs in self.portraits.items()),
            reverse=True,
        )
        if (
            not ranks
            or ranks[0][0] < layout.portrait_cutoff
            or len(ranks) > 1
            and ranks[0][0] - ranks[1][0] < layout.ambiguity
        ):
            return None, "unknown_portrait"
        if phase(frame, layout) is None:
            return None, "no_round_hud"
        if require_abilities and not any(
            frame[702:705, x - 2 : x + 3].min(2).max() > 180 for x in (527, 602, 678, 753)
        ):
            return None, "no_ability_hud"
        return (ranks[0][1], team), "observer"

    def read(self, frames):
        if len(frames) != 3:
            return None, "insufficient"
        ids = [self.identify(f) for f in frames]
        if any(i is None for i, _ in ids):
            return None, next(reason for i, reason in ids if i is None)
        layout = self.layout
        identity = ids[-1][0]
        names = [gray(cut(f, layout.name)) for f in frames]
        if (
            any(i != identity for i, _ in ids)
            or layout.check_name
            and any(corr(n, names[-1]) < 0.75 for n in names)
        ):
            return None, "camera_switch"
        agent, team = identity
        images = [crop(f) for f in frames]
        name = wall_match(images[-1], self.maps)
        if not name or wall_match(images[0], self.maps) != name:
            return None, "unknown_map"
        own = [marker(im, self.markers.get(agent)) for im in images]
        me = own[-1]
        if me and not consistent([me], [p for p in own[:-1] if p]):
            me = None
        points = [allies(im, layout.hues[team], pt) for im, pt in zip(images, own, strict=True)]
        mates = consistent(points[-1], points[0] + points[1])
        counts = [roster_counts(f, layout) for f in frames]
        counts = counts[-1] if counts.count(counts[-1]) >= 2 else None
        friendly = counts[team] - 1 if counts and counts[team] else None
        if friendly is not None:
            mates = mates[:friendly]
        phases = [phase(f, layout) for f in frames]
        current = phases[-1] if phases.count(phases[-1]) > 1 else None
        hud = resources(frames, None, agent, self.templates)
        for slot in PROFILES.get(agent.casefold(), ()):
            values = [charges(f, slot, layout.hues[team]) for f in frames]
            hud["charges"][slot.name] = values[-1] if values.count(values[-1]) >= 2 else None
        hud["score"] = None
        if self.panel:
            hud["score"], hud["clock_seconds"] = panel_values(frames, layout, self.panel, current)
        info = dict(
            agent=agent,
            map=name,
            team_color=layout.teams[team],
            side=layout.sides[team],
            teammates_alive=friendly,
            enemies_alive=counts[1 - team] if counts else None,
            allies_including_pov=counts[team] if counts else None,
            own_xy=me,
            teammate_xy=mates,
            unresolved_teammates=friendly - len(mates) if friendly is not None else None,
            phase=current,
            resources=hud,
            replay=True,
            enemy_map_candidates_xy=None,
            outline_candidates=None,
            repeated_outline=None,
            possible_groups=None,
            nearby_pairs=None,
            map_box_xyxy=MAP,
            map_obstructed=False,
        )
        alignment = self.alignments[name]
        info["normalized"] = (
            self.refs[name].project(info, images[-1], alignment) if me and alignment else None
        )
        if info["normalized"]:
            info["normalized"]["facing_deg"] = None
        return info, "observer"

    @classmethod
    def load(cls, path, vision):
        data = json.loads(path.read_text(encoding="utf-8"))

        def arrays(key):
            return {
                name: [np.array(p, np.uint8) for p in items] for name, items in data[key].items()
            }

        maps = {name: np.array(edges, np.uint8) for name, edges in data["maps"].items()}
        refs = {name: vision.reference_for(name) for name in maps}
        if not all(refs.values()):
            raise ValueError("Missing map reference for broadcast")
        result = cls(
            Layout(**data["layout"]),
            np.array(data["header"], np.uint8),
            arrays("portraits"),
            arrays("markers"),
            maps,
            refs,
            vision.digits(),
        )
        result.panel = {
            k: [(d, r, np.array(im, np.float32)) for d, r, im in rows]
            for k, rows in data.get("panel", {}).items()
        }
        return result


def build(video, examples, vision, path: Path):
    """Capture source-local positive examples once. Timestamps never classify later views."""
    if not video.observer or path.exists():
        raise ValueError("Need a new tournament observer source")
    try:
        layout = Layout(**examples.get("layout", {}))
        times = {examples["header_ms"], *(row[0] for row in examples["agents"])}
        times.update(row[0] for row in examples.get("digits", []))
        times.update(t for group in examples["maps"].values() for t in group)
        if (
            not examples["agents"]
            or not examples["maps"]
            or len(times) > 100
            or any(type(t) is not int or t < 0 or t >= video.duration_ms for t in times)
        ):
            raise ValueError("Invalid broadcast samples")
    except (TypeError, KeyError, IndexError, AttributeError) as e:
        raise ValueError("Invalid broadcast configuration") from e
    frames = {}
    with capture(video.path) as cap:
        for at in sorted(times):
            cap.set(cv2.CAP_PROP_POS_MSEC, at)
            ok, f = cap.read()
            if not ok or abs(f.shape[1] / f.shape[0] - 16 / 9) > 0.04:
                raise ValueError(f"Cannot read 16:9 sample at {at}")
            frames[at] = cv2.resize(f, (1280, 720))
    header = gray(cut(frames[examples["header_ms"]], layout.header))
    portraits, markers, maps = {}, {}, {}
    for at, name, xy in examples["agents"]:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Need a named agent")
        chip = gray(cut(frames[at], layout.portrait))[2:-2, 3:-3]
        if chip.std() < 10:
            raise ValueError(f"Unclear portrait at {at}")
        portraits.setdefault(name, []).append(chip.tolist())
        if xy:
            x, y = xy
            if (
                type(x) is not int
                or type(y) is not int
                or not 4 <= x < MAP[2] - 4
                or not MAP[1] + 4 <= y < MAP[3] - 4
            ):
                raise ValueError("Expected marker center in 1280x720 frame")
            markers.setdefault(name, []).append(frames[at][y - 4 : y + 5, x - 4 : x + 5].tolist())
    for name, group in examples["maps"].items():
        if not name.isalnum() or len(set(group)) < 3:
            raise ValueError("Use three or more map samples")
        images = [crop(frames[t]) for t in group]
        edges = walls(np.median(np.stack(images), axis=0).astype(np.uint8))
        if np.count_nonzero(edges) < 1000:
            raise ValueError(f"Unclear {name} map")
        ref = vision.reference_for(name)
        if ref is None:
            ref = MapReference(name.casefold(), edges)
            ref.write(vision.reference_path(name.casefold()), video.id, group)
        if not fit(ref.edges, edges):
            raise ValueError(f"Cannot align {name} calibration")
        maps[name] = edges.tolist()
    panel = calibrate_panel(frames, layout, examples.get("digits", []))
    with path.open("x", encoding="utf-8") as out:
        json.dump(
            dict(
                examples=examples,
                panel=panel,
                layout=examples.get("layout", {}),
                header=header.tolist(),
                portraits=portraits,
                markers=markers,
                maps=maps,
            ),
            out,
        )
    return dict(agents=list(portraits), maps=list(maps))
