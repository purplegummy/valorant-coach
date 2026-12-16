"""Tournament clip adapter. Sample the current POV using only current and earlier frames."""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

import cv2
import numpy as np

from .ability_layout import CELL_OFFSETS, SLOT_CENTERS, cells
from .action_evidence import Evidence
from .broadcast import (
    corr,
    cut,
    gray,
    marker,
    near,
    panel_values,
    phase,
    roster_counts,
    wall_match,
)
from .clip_events import Snapshot, discontinuity
from .domain import Video
from .minimap import HEIGHT, WIDTH, crop
from .positions import consistent, density, peaks
from .resources import FIELDS, PROFILES, ChargeBar, NumberBox, charges, glyphs, number
from .video import capture

RATES = {"ammo": 15, "hud": 10, "map": 5, "evidence": 5, "panel": 1}


def _ammo_box(n):
    # Same glyphs as HP, right aligned instead of centered.
    return NumberBox("health", (885 - 8 * n, 684), 16 * n + 4, 22, 16, n)


@lru_cache(maxsize=8)
def _extra_digits(path, revision, examples):
    """Load visually confirmed digits once per source revision and label set."""
    from .resources import calibrate

    samples = {}
    with capture(path) as cap:
        for ms, labels in examples:
            cap.set(cv2.CAP_PROP_POS_MSEC, ms)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Unreadable digit calibration at {ms} in {path}")
            calibrate(cv2.resize(frame, (1280, 720)), dict(labels), samples)
    return samples


def _templates(video, profile, config):
    """Explicit local glyph transcriptions. Never apply another source's timestamps."""
    bank = {
        k: [(d, np.asarray(a, np.float32)) for d, a in rows]
        for k, rows in profile.templates.items()
    }
    for source, revision in config.get("digit_versions", {}).items():
        examples = tuple(
            (ms, tuple(labels.items()))
            for key, ms, labels in config["extra_digits"]
            if key == source
        )
        extra = _extra_digits(config["digit_media"][source], revision, examples)
        for family, rows in extra.items():
            bank.setdefault(family, []).extend((d, np.asarray(a, np.float32)) for d, a in rows)
    labels = config.get("ammo", {}).get(video.id, [])
    if labels:
        with capture(video.path) as cap:
            for ms, label in labels:
                if (
                    type(ms) is not int
                    or not 0 <= ms < video.duration_ms
                    or not isinstance(label, str)
                    or not 1 <= len(label) <= 2
                    or not label.isascii()
                    or not label.isdigit()
                ):
                    raise ValueError("Invalid ammo calibration")
                cap.set(cv2.CAP_PROP_POS_MSEC, ms)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Unreadable calibration at {ms}")
                n = len(label)
                parts = glyphs(cv2.resize(frame, (1280, 720)), _ammo_box(n), n)
                if len(parts) != n:
                    raise ValueError(f"Check ammo calibration at {ms}")
                bank.setdefault("health", []).extend(zip(label, parts, strict=True))
    return bank


def _ammo(frame, templates):
    # Reject a partial tens digit rather than interpreting just the ones column.
    ink = (frame[673:695, 853:869].min(2) > 155).any(axis=1).sum()
    if 3 < ink < 17:
        return None
    n = 2 if ink >= 17 else 1
    value = number(frame, _ammo_box(n), templates)
    if value is None or len(str(value)) != n:
        return None
    return value


def ability_bars(config, source):
    """Standard 720p slot centers. Nonstandard gauges remain unmeasured."""
    result = {}

    for agent, specs in config.get("abilities", {}).items():
        slots = []
        for center, spec in zip(SLOT_CENTERS, specs, strict=True):
            name = spec["name"]
            count = cells(config, source, agent, spec)
            samples = tuple(center + x for x in CELL_OFFSETS.get(count, ()))
            slots.append(ChargeBar(name, samples))
        result[agent.casefold()] = slots
    return result or PROFILES


def read_slots(frame, agent, hue, profiles):
    counts, indicators = {}, {}
    for center, slot in zip(SLOT_CENTERS, profiles.get(agent.casefold(), ()), strict=False):
        if slot.centers:
            counts[slot.name] = charges(frame, slot, hue)
        else:
            # Energy, toggle or shared pools cannot be read as spendable charges.
            counts[slot.name] = None
            indicators[slot.name] = charges(frame, ChargeBar(slot.name, (center,)), hue)
    return dict(charges=counts, indicators=indicators)


def _hud(frame, agent, hue, templates, profiles):
    def bounded(name, maximum):
        value = number(frame, FIELDS[name], templates)
        return value if value is not None and value <= maximum else None

    return dict(
        health=bounded("health", 100),
        armor=bounded("armor", 50),
        **read_slots(frame, agent, hue, profiles),
    )


def _wall_distance(edges):
    # Suppress disconnected fragments of the scene behind the transparent map.
    closed = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    large = stats[:, cv2.CC_STAT_AREA] >= 0.02 * stats[1:, cv2.CC_STAT_AREA].sum()
    walls = (edges > 0) & large[labels]
    return cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2, 5)


def _normalize(chips):
    """Center each color channel, then normalize by the full patch energy."""
    values = chips.astype(np.float32)
    values -= values.mean(axis=(1, 2), keepdims=True)
    rows = values.reshape(len(chips), -1)
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-6)


def _candidate_scores(image, locations, portraits):
    """TM_CCOEFF_NORMED on selected 9x9 windows. Portraits are already zero-mean."""
    pixels = image.astype(np.float32)
    variance = cv2.blur(pixels * pixels, (9, 9)) - cv2.blur(pixels, (9, 9)) ** 2
    energy = 81 * variance[4:-4, 4:-4][locations].sum(axis=1)
    windows = np.lib.stride_tricks.sliding_window_view(image, (9, 9), axis=(0, 1))
    chips = windows[locations].transpose(0, 2, 3, 1).reshape(len(energy), -1)
    dots = chips.astype(np.float32) @ portraits.T
    return dots.max(axis=1) / np.sqrt(np.maximum(energy, 1.0))


def _teammates(image, profile, team, own, portraits):
    """Require both portrait texture and a team-coloured rim, even in busy scenery."""
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    colored = (s > 45) & (v > 95)
    rings = [density(colored & near(h, hue), 4, 7) for hue in profile.layout.hues]
    valid = (rings[team] > 0.19) & (rings[team] > 1.5 * rings[1 - team])
    lum = gray(image).astype(np.float32)
    variance = cv2.blur(lum * lum, (9, 9)) - cv2.blur(lum, (9, 9)) ** 2
    valid &= (variance >= 30**2) & (density((image.min(2) < 100) & (s > 35), 0, 4) >= 0.15)
    locations = np.nonzero(valid[4:-4, 4:-4])
    if portraits is None or not locations[0].size:
        return []
    scores = np.zeros_like(lum[4:-4, 4:-4])
    scores[locations] = _candidate_scores(image, locations, portraits)
    return [
        (x + 4, y + 4)
        for x, y in peaks(scores, 0.78, 12)
        if np.hypot(x + 4 - own[0], y + 4 - own[1]) > 11
    ]


def _positions(frame, before, profile, identity, name, distance, portraits):
    """Project only the POV and supported same-side markers. Never return observer x-ray."""
    agent, team = identity
    layout = profile.layout
    images = [crop(f) for f in (before, frame)]
    counts = roster_counts(frame, layout)
    if counts != roster_counts(before, layout) or not counts or not counts[team]:
        counts = None
    friendly = counts[team] - 1 if counts else None
    result = dict(
        xy=None,
        teammate_xy=None,
        teammates_alive=friendly,
        enemies_alive=counts[1 - team] if counts else None,
    )
    alignment = profile.alignments.get(name)
    if not alignment or distance is None:
        return result
    own = [marker(im, profile.markers.get(agent)) for im in images]
    if not all(own) or not consistent([own[1]], [own[0]]):
        return result

    def project(pt):
        point = alignment.point(pt)
        if point:
            x, y = round(point[0] * WIDTH), round(point[1] * HEIGHT)
            if 0 <= x < WIDTH and 0 <= y < HEIGHT and distance[y, x] <= 14:
                return point
        return None

    result["xy"] = project(own[1])
    if result["xy"] is not None:
        earlier, current = [
            _teammates(im, profile, team, me, portraits) for im, me in zip(images, own, strict=True)
        ]
        mates = tuple(p for pt in consistent(current, earlier) if (p := project(pt)))
        # Excess detections are ambiguous. Don't silently choose among them.
        if friendly == 0:
            result["teammate_xy"] = ()
        elif mates and (friendly is None or len(mates) <= friendly):
            result["teammate_xy"] = mates
    return result


def _frames(video, start_ms, end_ms):
    """Decode once, returning actual timestamps at the union of requested cadences."""
    with capture(video.path) as cap:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_ms)
        previous = -1
        while cap.grab():
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)
            if not isfinite(timestamp):
                raise ValueError("Missing capture timestamp")
            ms = round(timestamp)
            if ms >= end_ms:
                return
            elapsed = ms - start_ms
            if elapsed < 0:
                continue
            due = {k for k, hz in RATES.items() if elapsed * hz // 1000 > previous * hz // 1000}
            if not due:
                continue
            previous = elapsed
            ok, frame = cap.retrieve()
            if not ok or abs(frame.shape[1] / frame.shape[0] - 16 / 9) > 0.04:
                raise ValueError("Expected readable 16:9 tournament footage")
            yield ms, cv2.resize(frame, (1280, 720)), due


@dataclass(frozen=True)
class PreparedReader:
    video_id: str
    templates: dict
    evidence: Evidence
    distances: dict
    portraits: np.ndarray | None


def prepare_reader(video, profile, config):
    """Reuse local calibration across windows. No mutable tracking state is retained."""
    chips = [p for rows in profile.markers.values() for p in rows]
    return PreparedReader(
        video.id,
        _templates(video, profile, config),
        Evidence(profile, config),
        {name: _wall_distance(ref.edges) for name, ref in profile.refs.items() if ref is not None},
        _normalize(np.stack(chips)) if chips else None,
    )


def read_actions(
    video: Video,
    profile,
    start_ms: int,
    end_ms: int,
    config: dict,
    *,
    prepared: PreparedReader | None = None,
    public_reads: list | None = None,
    team_events: list | None = None,
) -> Iterator[Snapshot | None]:
    """Emit supported snapshots and explicit observation gaps over [start_ms,end_ms)."""
    if (
        not video.observer
        or not video.eligible_reference()
        or not 0 <= start_ms < end_ms <= video.duration_ms
    ):
        raise ValueError("Need a tournament observer source and a valid time range")
    prepared = prepared or prepare_reader(video, profile, config)
    if prepared.video_id != video.id:
        raise ValueError("Prepared reader is for a different video")
    templates = prepared.templates
    evidence = prepared.evidence
    layout = profile.layout
    previous = None
    segment = 0
    last = None
    anchor = None
    profiles = ability_bars(config, video.id)
    from .defuse import DefuseDetector

    detector = DefuseDetector(evidence) if team_events is not None else None
    for ms, frame, due in _frames(video, start_ms, end_ms):
        identity, reason = profile.identify(frame)
        current_phase = phase(frame, layout)
        read_feed = public_reads is not None and "evidence" in due
        header = reason != "missing_broadcast_header"
        name = wall_match(crop(frame), profile.maps) if identity or read_feed and header else None
        if detector and "evidence" in due:
            confirmed = detector.read(frame, ms, name, current_phase)
            if confirmed:
                team_events.append(confirmed)
        if read_feed:
            if not name or not current_phase:
                public_reads.append(None)
            else:
                plate_id = identity
                if reason == "no_ability_hud":
                    plate_id = profile.identify(frame, require_abilities=False)[0]
                actor = None
                if (
                    anchor
                    and plate_id == anchor[0]
                    and name == anchor[1]
                    and ms - anchor[2] <= 500
                    and (
                        not layout.check_name
                        or corr(gray(cut(frame, layout.name)), anchor[3]) >= 0.75
                    )
                ):
                    actor = f"{layout.sides[plate_id[1]]} {plate_id[0]}"
                public_reads.append(
                    dict(
                        ms=ms,
                        map=name,
                        phase=current_phase,
                        score=last.score
                        if last and last.map_name == name and ms - last.ms < 300
                        else None,
                        actor=actor,
                        live=identity is not None,
                        segment=segment,
                        feed=tuple(evidence._feed(frame)),
                    )
                )
        if (
            identity is None
            and reason != "no_ability_hud"
            or identity
            and anchor
            and identity != anchor[0]
        ):
            anchor = None
        if not identity or not name or not current_phase:
            previous = last = None
            yield None
            continue
        agent, team = identity
        plate = gray(cut(frame, layout.name))
        same = (
            previous is not None
            and identity == previous[0]
            and name == previous[1]
            and (0 < ms - previous[2] <= 250)
            and (not layout.check_name or corr(plate, previous[3]) >= 0.75)
        )
        before = previous[-1] if same else None
        previous = (identity, name, ms, plate, frame)
        if not same:
            last = None
            yield None
            continue
        if last is None:
            segment += 1
            values = {}
            sampled = {}
            due = set(RATES)
        elif current_phase != last.phase:
            due.update(("panel", "evidence"))

        if "map" in due:
            values.update(
                _positions(
                    frame,
                    before,
                    profile,
                    identity,
                    name,
                    prepared.distances.get(name),
                    prepared.portraits,
                )
            )
        if "ammo" in due:
            values["ammo"] = _ammo(frame, templates)
        if "hud" in due:
            values.update(_hud(frame, agent, layout.hues[team], templates, profiles))
        if "panel" in due:
            values["score"], values["clock"] = (
                panel_values((before, frame), layout, profile.panel, current_phase)
                if profile.panel
                else (None, None)
            )
        if "evidence" in due:
            observed = evidence.read(frame, team, current_phase)
            side = {"plant": "attack", "defuse": "defense"}.get(observed["progress"])
            if not observed["personal"] or layout.sides[team] != side:
                observed.update(progress=None, personal=False, full=False)
            values.update(observed)
        sampled.update(dict.fromkeys(due, ms))
        row = Snapshot(
            ms=ms,
            actor=f"{layout.sides[team]} {agent}",
            map_name=name,
            phase=current_phase,
            segment=segment,
            sampled_ms=sampled.copy(),
            **values,
        )
        if last and discontinuity(last, row):
            last = previous = None
            yield None
            continue
        last = row
        anchor = previous
        yield row
