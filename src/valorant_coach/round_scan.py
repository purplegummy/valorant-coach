"""Offline sampling of team state for round-outcome experiments."""

import cv2

from .broadcast import cut, gray, phase, read_panel, roster, wall_match
from .minimap import crop
from .probability import Sample
from .video import capture


def sample(frame, ms, profile):
    layout = profile.layout
    x, y, r, b = layout.header
    patch = gray(frame[max(0, y - 3) : b + 3, max(0, x - 6) : r + 6])
    if cv2.matchTemplate(patch, profile.header, cv2.TM_CCOEFF_NORMED).max() < layout.live_cutoff:
        return None
    scores = [read_panel(cut(frame, box), profile.panel["score"]) for box in layout.score_boxes]
    if not all(ds and len(ds) <= 2 for ds in scores):
        return None
    score = tuple(sum(d * 10**i for i, d in enumerate(reversed(ds))) for ds in scores)
    name = wall_match(crop(frame), profile.maps)
    if not name:
        return None
    current = phase(frame, layout)
    clock = None
    if current == "clock":
        ds = read_panel(cut(frame, layout.clock_box), profile.panel["timer"])
        if ds and len(ds) == 3 and ds[1] < 6:
            total = ds[0] * 60 + ds[1] * 10 + ds[2]
            if total <= 100:
                clock = total
    counts, order = roster(frame, layout)
    if counts and layout.sides.count("attack") == 1:
        attacker = layout.sides.index("attack")
        return Sample(
            ms,
            name,
            score,
            current,
            clock,
            order.index(attacker),
            counts[attacker],
            counts[1 - attacker],
            profile.identify(frame)[0] is not None,
        )
    return Sample(ms, name, score, current, clock)


def scan(video, profile, copy=None, *, interval_ms=None):
    start, stop = (0, video.duration_ms) if interval_ms is None else interval_ms
    if (
        type(start) is not int
        or type(stop) is not int
        or not 0 <= start < stop <= video.duration_ms
    ):
        raise ValueError("Invalid source interval")
    if not profile.panel or not profile.panel["score"]:
        raise ValueError("Need broadcast score digit examples")
    with capture(copy or video.path) as cap:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if (
            fps <= 0
            or abs(cap.get(cv2.CAP_PROP_FRAME_COUNT) * 1000 / fps - video.duration_ms) > 500
        ):
            raise ValueError("Analysis copy must cover the same source timeline")
        if start:
            cap.set(cv2.CAP_PROP_POS_MSEC, start)
        due = start
        while cap.grab():
            ms = round(cap.get(cv2.CAP_PROP_POS_MSEC))
            if ms >= stop:
                break
            if ms < due:
                continue
            due = ms // 1000 * 1000 + 1000
            ok, f = cap.retrieve()
            if not ok or abs(f.shape[1] / f.shape[0] - 16 / 9) > 0.04:
                raise ValueError("Cannot decode a 16:9 broadcast")
            row = sample(cv2.resize(f, (1280, 720)), ms, profile)
            if row:
                yield row
        if due < stop - 1500:
            raise ValueError("Incomplete broadcast scan")


def with_maps(profile, video, examples):
    """Add wall examples for another production that shares the same scoreboard layout."""
    if not examples:
        return profile
    from copy import copy

    import numpy as np

    from .minimap import walls

    result = copy(profile)
    result.maps = dict(profile.maps)
    with capture(video.path) as cap:
        for name, times in examples.items():
            if not name.isalnum() or not isinstance(times, list) or not 3 <= len(set(times)) <= 15:
                raise ValueError("Expected 3–15 distinct reference times per map")
            images = []
            for ms in times:
                if type(ms) is not int or not 0 <= ms < video.duration_ms:
                    raise ValueError("Invalid reference time")
                cap.set(cv2.CAP_PROP_POS_MSEC, ms)
                ok, f = cap.read()
                if not ok:
                    raise ValueError("Missing map example")
                images.append(crop(cv2.resize(f, (1280, 720))))
            edges = walls(np.median(np.stack(images), axis=0).astype(np.uint8))
            if np.count_nonzero(edges) < 1000 or any(
                wall_match(im, {name: edges}) != name for im in images
            ):
                raise ValueError(f"Cannot corroborate {name} map landmarks")
            result.maps[name] = edges
    return result
