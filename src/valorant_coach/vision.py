"""OpenCV adapter for short, pre-action visual signatures."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .broadcast import Broadcast, build
from .domain import Video
from .hud import calibrate
from .minimap import MapReference, crop
from .positions import extract_positions, hud_frames, phase, render_positions, roster, scoreboard
from .resources import calibrate as calibrate_numbers
from .resources import resources
from .tracking import Reading
from .video import capture, local_mp4
from .visual import Situation, View

WIDTH, HEIGHT = 320, 180
ROWS, COLS = 6, 8


def fingerprint(video: Video) -> str:
    stat = local_mp4(video.path).stat()
    return f"view-v2:{stat.st_size}:{stat.st_mtime_ns}:{video.facecam}:{video.hud_ms}"


def allowed_pixels(facecam):
    mask = np.full((HEIGHT, WIDTH), 255, np.uint8)
    # Approximate common HUD positions. Leave player overlays configurable.
    mask[:30] = mask[150:] = 0
    mask[:90, :80] = 0
    mask[120:, 200:] = 0
    if facecam:
        left, top, right, bottom = facecam
        mask[
            int(top * 1.8) : int(np.ceil(bottom * 1.8)), int(left * 3.2) : int(np.ceil(right * 3.2))
        ] = 0
    return mask


def motion(first, second, mask):
    safe = cv2.erode(mask, np.ones((17, 17), np.uint8))
    p = cv2.goodFeaturesToTrack(first, 150, 0.01, 6, mask=safe)
    if p is None or len(p) < 10:
        return None
    nxt, status, error = cv2.calcOpticalFlowPyrLK(first, second, p, None)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(second, first, nxt, None)
    xy = np.rint(nxt[:, 0]).astype(int)
    x, y = xy[:, 0], xy[:, 1]
    valid = (status[:, 0] == 1) & (reverse[:, 0] == 1) & (error[:, 0] < 25)
    valid &= np.linalg.norm((p - back)[:, 0], axis=1) < 1.5
    valid &= (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
    valid &= safe[y.clip(0, HEIGHT - 1), x.clip(0, WIDTH - 1)] > 0
    delta = (nxt - p)[valid, 0]
    if len(delta) < max(10, len(p) * 0.35):
        return None
    median = np.median(delta, axis=0)
    if np.median(np.linalg.norm(delta - median, axis=1)) > 4:
        return None
    return tuple(round(float(z), 2) for z in median)


def tiles(pixels):
    return (
        pixels.reshape(ROWS, 30, COLS, 40, -1)
        .transpose(0, 2, 1, 3, 4)
        .reshape(ROWS * COLS, 1200, -1)
    )


def describe(frames, times, facecam=None) -> View | None:
    if len(frames) != 3 or not times[0] < times[1] < times[2]:
        return None
    mask = allowed_pixels(facecam)
    keep = np.flatnonzero(tiles(mask).min(axis=(1, 2)) > 0)
    if len(keep) < 12:
        return None
    grays = []
    colors = []
    edges = []
    for frame in frames:
        image = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        image[mask == 0] = 0
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if gray[mask > 0].std() < 5:
            return None
        if grays and cv2.mean(cv2.absdiff(gray, grays[-1]), mask=mask)[0] > 55:
            return None
        grays.append(gray)
        colors.append(tiles(image)[keep].mean(axis=1))
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        magnitude, angle = cv2.cartToPolar(dx, dy)
        magnitude[cv2.erode(mask, np.ones((3, 3), np.uint8)) == 0] = 0
        bins = np.floor(angle * 8 / np.pi).astype(int) % 8
        hist = np.stack(
            [tiles(magnitude * (bins == i))[keep].mean(axis=1)[:, 0] for i in range(8)], axis=1
        )
        edges.append(np.sqrt(hist))
    if np.max(edges) < 1:
        return None
    flow = [motion(grays[i], grays[i + 1], mask) for i in range(2)]
    return View(
        tuple(times),
        keep.tolist(),
        np.mean(colors, axis=0).round(2).tolist(),
        np.mean(edges, axis=0).round(3).tolist(),
        flow,
    )


def samples(video: Video, moments: list[int]):
    with capture(video.path) as cap:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid frame rate")
        hud = calibrate(cap, video.hud_ms) if video.hud_ms else None
        for at in moments:
            if at < 500:
                yield at, [], [], "insufficient"
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((at - 500) * fps / 1000))
            frames, times = [], []
            for _ in range(int(fps) + 3):
                if not cap.grab():
                    break
                timestamp = round(cap.get(cv2.CAP_PROP_POS_MSEC))
                if timestamp >= at:
                    break
                if timestamp < at - 500 + len(frames) * 200:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    break
                frames.append(frame)
                times.append(timestamp)
                if len(frames) == 3:
                    break
            mode = hud.classify(frames) if hud else "unchecked"
            yield at, frames, times, mode


def read_positions(video, frames, reference):
    info = extract_positions(frames, video.facecam, video.replay)
    info["normalized"] = None
    if video.map and (video.agent or "").casefold() == "omen":
        if reference:
            info["normalized"] = reference.normalize(info, frames[-1])
        if info["normalized"] is None:
            info["alignment_issue"] = (
                "No reference" if reference is None else "Insufficient wall alignment"
            )
    return info


def extract(
    video: Video, moments: list[int], reference: MapReference | None = None
) -> Iterator[tuple[int, View | None, str]]:
    for at, frames, times, mode in samples(video, moments):
        if mode not in ("playing", "unchecked"):
            yield at, None, mode
            continue
        if reference and any(scoreboard(frame) for frame in frames):
            yield at, None, "scoreboard"
            continue
        view = describe(frames, times, video.facecam)
        if (
            view
            and reference
            and all(abs(f.shape[1] / f.shape[0] - 16 / 9) <= 0.04 for f in frames)
        ):
            info = read_positions(video, frames, reference)
            projected = info["normalized"] or {}
            view = replace(
                view,
                situation=Situation(
                    reference.key,
                    projected.get("own_xy"),
                    projected.get("teammate_xy") or [],
                    info["teammates_alive"],
                    info["enemies_alive"],
                    projected.get("enemy_map_candidates_xy"),
                    info["repeated_outline"],
                    info["phase"],
                ),
            )
        yield at, view, mode if view else "insufficient"


def observe(video: Video, at: int, reference: MapReference | None = None, templates=None):
    _, frames, times, mode = next(samples(video, [at]))
    result = {
        "source": video.id,
        "moment_ms": at,
        "sample_ms": times,
        "pov": mode,
        "method": "heuristic",
        "positions": None,
    }
    if reference and any(scoreboard(frame) for frame in frames):
        result["reason"] = "Scoreboard obscures the scene"
        result["pov"] = "scoreboard"
        return result, None
    if len(frames) != 3 or mode not in ("playing", "unchecked"):
        result["reason"] = "Not enough frames or not a playing view"
        return result, None
    if video.agent and video.agent.casefold() != "omen":
        result["reason"] = "Position reader calibrated for Omen only"
        return result, None
    if any(abs(f.shape[1] / f.shape[0] - 16 / 9) > 0.04 for f in frames):
        result["reason"] = "Position reader requires 16:9"
        return result, None
    info = result["positions"] = read_positions(video, frames, reference)
    if not video.replay:
        info["resources"] = resources(
            hud_frames(frames, video.facecam), info["phase"], video.agent, templates or {}
        )
    return result, render_positions(frames[-1], info)


def local_features(video: Video, at: int):
    """Last pre-action frame, with overlays excluded. Never sample at or after at."""
    with capture(video.path) as cap:
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int((at - 100) * fps / 1000)))
        ok, frame = cap.read()
        timestamp = round(cap.get(cv2.CAP_PROP_POS_MSEC))
        if not ok or not at - 500 <= timestamp < at:
            return None
    image = cv2.resize(
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (640, 360), interpolation=cv2.INTER_AREA
    )
    mask = cv2.resize(allowed_pixels(video.facecam), (640, 360), interpolation=cv2.INTER_NEAREST)
    image[mask == 0] = 0
    safe = cv2.erode(mask, np.ones((17, 17), np.uint8))
    points, descriptors = cv2.SIFT_create(800, contrastThreshold=0.02).detectAndCompute(image, safe)
    if descriptors is None or len(points) < 6:
        return None
    return np.float32([p.pt for p in points]), descriptors, timestamp


def geometry(first, second) -> dict:
    """Require distinct, spread-out correspondences under one 2D transform."""
    if first is None or second is None:
        return {"status": "insufficient features"}
    a, x, ta = first
    b, y, tb = second
    pairs = cv2.BFMatcher().knnMatch(x, y, k=2)
    good = [m for m, n in pairs if m.distance < 0.78 * n.distance]
    evidence = {"status": "unverified", "pairs": len(good), "frames_ms": [ta, tb], "inliers": 0}
    if len(good) < 3:
        return evidence
    src = a[[m.queryIdx for m in good]]
    dst = b[[m.trainIdx for m in good]]
    transform, mask = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=5)
    if transform is None:
        return evidence
    aligned = mask.ravel() > 0
    unique = np.unique(np.round(dst[aligned]), axis=0)
    count = len(unique)
    evidence["inliers"] = count
    scale = np.linalg.norm(transform[:, 0])
    spread = np.linalg.norm(np.ptp(unique, axis=0)) if count else 0
    if count >= 6 and count >= 0.25 * len(good) and spread >= 60 and 0.5 <= scale <= 2:
        evidence["status"] = "aligned features"
    return evidence


def verify(query, at, neighbors):
    if not neighbors:
        return []
    reference = (
        local_features(query, at)
        if not query.observer and any(not n.source.observer for n in neighbors)
        else None
    )
    return [
        {"status": "observer HUD only"}
        if query.observer or n.source.observer
        else geometry(reference, local_features(n.source, n.at_ms))
        for n in neighbors
    ]


def timeline(video: Video) -> Iterator[Reading]:
    """Decode once at a target cadence of 4 Hz. Keep the actual video timestamps."""
    with capture(video.path) as cap:
        hud = calibrate(cap, video.hud_ms) if video.hud_ms else None
        if hud:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        due = 0
        previous = None
        while cap.grab():
            ms = round(cap.get(cv2.CAP_PROP_POS_MSEC))
            if ms < due:
                continue
            due = (ms // 250 + 1) * 250
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("Frame decode failed during HUD scan")
            if abs(frame.shape[1] / frame.shape[0] - 16 / 9) > 0.04:
                raise ValueError("Event detection requires uncropped 16:9 footage")
            frame = cv2.resize(frame, (1280, 720))
            if video.facecam:
                left, t, r, b = video.facecam
                frame[
                    int(t * 7.2) : int(np.ceil(b * 7.2)), int(left * 12.8) : int(np.ceil(r * 12.8))
                ] = 0
            mode = hud.frame_mode(frame) if hud else "unchecked"
            if mode in ("playing", "unchecked") and scoreboard(frame):
                mode = "scoreboard"
            small = cv2.resize(frame[100:570, 300:1100], (64, 36), interpolation=cv2.INTER_AREA)
            cut = previous is not None and cv2.absdiff(small, previous).mean() > 55
            previous = small
            allies, enemies = roster(frame)
            yield Reading(
                ms, allies - 1 if allies else None, enemies, phase(frame), mode, bool(cut)
            )


class Vision:
    timeline = staticmethod(timeline)

    def __init__(self, db: Path | None = None):
        self.db = db
        self._broadcasts = {}

    def reference_path(self, name):
        if self.db and name and name.isalnum():
            return self.db.with_name(f"{self.db.name}.{name}.json")
        return None

    def reference_for(self, map_name):
        name = (map_name or "").strip().casefold()
        path = self.reference_path(name)
        if path and path.is_file():
            return MapReference.read(name, path)
        return None

    def calibrate_map(self, video: Video, moments: list[int]):
        name = video.map.strip().casefold()
        path = self.reference_path(name)
        if path is None or path.exists():
            raise ValueError("Need an alphanumeric map name and a database without that reference")
        maps = []
        timestamps = []
        for at, frames, times, _ in samples(video, moments):
            if len(frames) != 3:
                raise ValueError(f"Missing frames for {at} ms")
            maps.append(crop(frames[-1]))
            timestamps.append(times[-1])
        ref = MapReference.build(name, maps)
        ref.write(path, video.id, timestamps)
        return ref.key

    def broadcast_path(self, video):
        if not self.db or not video.observer:
            raise ValueError("Need a registered observer recording")
        key = hashlib.sha256(video.id.encode()).hexdigest()[:16]
        return self.db.with_name(self.db.name + "." + key + ".broadcast-v2.json")

    def calibrate_broadcast(self, video, examples):
        return build(video, examples, self, self.broadcast_path(video))

    def broadcast(self, video, base_only=False):
        path = self.broadcast_path(video)
        if not path.is_file():
            raise ValueError("Run calibrate-broadcast before observer indexing")
        extra = self.db.with_name(self.db.name + ".lineups.json")
        overlay = not base_only and extra.exists()
        key = (path, path.stat().st_mtime_ns, extra.stat().st_mtime_ns if overlay else None)
        if key not in self._broadcasts:
            profile = Broadcast.load(path, self)
            if overlay:
                from .lineups import attach

                profile = attach(profile, json.loads(extra.read_text(encoding="utf-8")))
            self._broadcasts[key] = profile
        return self._broadcasts[key]

    def digits_path(self):
        return self.db.with_name(self.db.name + ".hud-digits.json") if self.db else None

    def calibrate_digits(self, examples):
        path = self.digits_path()
        if not path or not examples:
            raise ValueError("Need a database and HUD examples")
        bank = {}
        sources = []
        for video, ms, labels in examples:
            _, frames, times, mode = next(samples(video, [ms]))
            if len(frames) != 3 or mode not in ("playing", "unchecked") or video.replay:
                raise ValueError(f"Need a playing HUD at {video.id} {ms}")
            try:
                calibrate_numbers(hud_frames(frames[-1:], video.facecam)[0], labels, bank)
            except ValueError as e:
                raise ValueError(f"{video.id} {ms}: {e}") from e
            sources.append([video.id, times[-1], labels])
        with path.open("x", encoding="utf-8") as file:
            json.dump({"version": 1, "sources": sources, "templates": bank}, file)
        return {k: sorted({d for d, _ in values}) for k, values in bank.items()}

    def digits(self):
        path = self.digits_path()
        if not path or not path.is_file():
            return {}
        body = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(body, dict)
            or body.get("version") != 1
            or not isinstance(body.get("templates"), dict)
        ):
            raise ValueError("Invalid HUD calibration")
        return body["templates"]

    def observe(self, video: Video, at: int):
        if video.observer:
            _, frames, times, _ = next(samples(video, [at]))
            info, reason = self.broadcast(video).read(
                hud_frames(frames, video.facecam) if frames else []
            )
            report = dict(
                source=video.id,
                moment_ms=at,
                sample_ms=times,
                pov=reason,
                method="heuristic",
                positions=info,
            )
            if info is None:
                report["reason"] = reason
            return report, render_positions(frames[-1], info) if info else None
        return observe(video, at, self.reference_for(video.map), self.digits())

    verify = staticmethod(verify)

    def scoring_reference(self, video: Video):
        if (video.agent or "").casefold() == "omen":
            return self.reference_for(video.map)
        return None

    def fingerprint(self, video: Video):
        if video.observer:
            profile = self.broadcast(video)
            keys = sorted(r.key for r in profile.refs.values())
            digits = self.digits_path()
            extra = self.db.with_name(self.db.name + ".lineups.json")
            stamp = hashlib.sha256(
                self.broadcast_path(video).read_bytes()
                + (extra.read_bytes() if extra.exists() else b"")
                + (digits.read_bytes() if digits and digits.is_file() else b"")
            ).hexdigest()
            return f"broadcast-v2:{fingerprint(video)}:{stamp}:{keys}"
        ref = self.scoring_reference(video)
        base = fingerprint(video)
        return f"{base}:hud-v2:{ref.key}:{video.replay}" if ref else base

    def proxy_views(self, video, moments, path):
        return observer_views(video, moments, self.broadcast(video), path)

    def extract(self, video: Video, moments: list[int]):
        if video.observer:
            return observer_views(video, moments, self.broadcast(video))
        return extract(video, moments, self.scoring_reference(video))


def proxy_samples(video, moments, path):
    """Decode a timeline-preserving 5 fps working copy once. Keep original cutoffs."""
    with capture(path) as cap:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if (
            abs(fps - 5) > 0.001
            or abs(cap.get(cv2.CAP_PROP_FRAME_COUNT) * 200 - video.duration_ms) > 220
        ):
            raise ValueError("Need a matching full-duration 5 fps analysis copy")
        ms = -1
        for at in moments:
            frames, times = [], []
            while ms < at - 100:
                if not cap.grab():
                    break
                ms = round(cap.get(cv2.CAP_PROP_POS_MSEC))
                if ms >= at:
                    break
                if ms >= at - 500:
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError("Analysis copy decode failed")
                    times.append(ms)
                    frames.append(frame)
            yield at, frames, times, "observer"


def observer_views(video, moments, profile, proxy=None):
    rows = proxy_samples(video, moments, proxy) if proxy else samples(video, moments)
    for at, frames, times, _ in rows:
        info, reason = profile.read(hud_frames(frames, video.facecam) if frames else [])
        if not info:
            yield at, None, reason
            continue
        projected = info["normalized"]
        if not projected or not projected["own_xy"]:
            yield at, None, "unresolved_own"
            continue
        state = Situation(
            projected["reference"],
            projected["own_xy"],
            projected["teammate_xy"] or [],
            info["teammates_alive"],
            info["enemies_alive"],
            None,
            None,
            info["phase"],
            info["agent"],
            info["map"],
            info["side"],
            info["team_color"],
            info["resources"],
        )
        yield at, View(tuple(times), [], [], [], [], state), reason
