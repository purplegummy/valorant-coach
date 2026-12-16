"""Register a visible minimap to a locally measured, fixed reference."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .positions import MAP

WIDTH, HEIGHT = MAP[2] - MAP[0], MAP[3] - MAP[1]
CENTER = (WIDTH / 2, HEIGHT / 2)


def crop(frame):
    x, y, r, b = MAP
    return cv2.resize(frame, (1280, 720))[y:b, x:r]


def walls(image):
    """Keep structure near the neutral gray corridors, suppressing the surrounding scene."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    floor = ((np.ptp(image, axis=2) < 23) & (gray >= 90) & (gray <= 145)).astype(np.uint8)
    floor = cv2.morphologyEx(floor, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    edges = cv2.Canny(gray, 50, 110)
    edges[cv2.dilate(floor, np.ones((7, 7), np.uint8)) == 0] = 0
    return edges


def orientation(edges):
    """Estimate rotation modulo 90 degrees from long parallel and perpendicular walls."""
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 13, minLineLength=13, maxLineGap=3)
    if lines is None or len(lines) < 8:
        return None
    dx, dy = (lines[:, 0, 2:] - lines[:, 0, :2]).T
    angles = np.arctan2(dy, dx)
    weights = np.hypot(dx, dy)
    resultant = np.average(np.exp(4j * angles), weights=weights)
    if abs(resultant) < 0.55:
        return None
    angle = np.angle(resultant) / 4
    residual = np.angle(np.exp(4j * (angles - angle))) / 4
    keep = np.abs(residual) < np.radians(4)
    if keep.sum() < 6:
        return None
    return float(np.degrees(angle + np.average(residual[keep], weights=weights[keep])))


@dataclass(frozen=True)
class Alignment:
    matrix: np.ndarray  # observed crop -> common coordinate frame
    wall_support: float
    angle: float

    def point(self, xy):
        if xy is None:
            return None
        x, y = self.matrix @ (*xy, 1)
        if 0 <= x < WIDTH and 0 <= y < HEIGHT:
            return (round(float(x / WIDTH), 5), round(float(y / HEIGHT), 5))
        return None


def facing(image, marker, matrix):
    """Estimate the white field-of-view wedge near a detected POV portrait."""
    if marker is None:
        return None
    y, x = np.indices(image.shape[:2])
    dx, dy = x - marker[0], y - marker[1]
    radius = np.hypot(dx, dy)
    sector = (
        (image.min(axis=2) > 162) & (np.ptp(image, axis=2) < 39) & (radius >= 8) & (radius <= 21)
    )
    if not 65 <= sector.sum() <= 480:
        return None
    vectors = np.stack([dx[sector], dy[sector]]) / radius[sector]
    direction = vectors.mean(axis=1)
    if np.linalg.norm(direction) < 0.45:
        return None
    u, v = matrix[:, :2] @ direction
    return round(float(np.degrees(np.arctan2(v, u))) % 360, 1) % 360


def soft(edges):
    return cv2.GaussianBlur(edges.astype(np.float32) / 255, (9, 9), 1.65)


def fit(reference, observed):
    angle = orientation(observed)
    if angle is None:
        return None
    ref = soft(reference)
    sample = soft(observed)
    # Rotate the sample into each possible wall orientation. Search scale and translation.
    best = []
    factor = 3
    size = 160
    origin = (size / 2, size / 2)
    templates = []
    for scale in np.arange(0.70, 1.46, 0.05):
        tpl = cv2.resize(
            ref, None, fx=scale / factor, fy=scale / factor, interpolation=cv2.INTER_AREA
        )
        templates.append(tpl)
    for rotation in (angle, angle + 90, angle + 180, angle + 270):
        rotate = cv2.getRotationMatrix2D(CENTER, rotation, 1 / factor)
        rotate[:, 2] += np.array(origin) - CENTER
        rotated = cv2.warpAffine(sample, rotate, (size, size))
        scores = []
        for tpl in templates:
            h, w = tpl.shape
            response = cv2.matchTemplate(rotated, tpl, cv2.TM_CCORR_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(response)
            scores.append((score, x, y, w, h))
        score, x, y, w, h = max(scores)
        best.append((score, rotation, x, y, w, h, rotate))
    best.sort(key=lambda item: -item[0])
    score, rotation, x, y, w, h, rotate = best[0]
    if score < 0.5 or score - best[1][0] < 0.055:
        return None
    rotate[:, 2] -= (x - 0.5, y - 0.5)
    matrix = np.diag([WIDTH / w, HEIGHT / h]) @ rotate
    # Refine a few pixels of scale, location and angular error. Constrain the final
    # transform to a uniform scale and rotation so marker distances are preserved.
    initial = cv2.invertAffineTransform(matrix).astype(np.float32)
    try:
        _, warp = cv2.findTransformECC(
            ref,
            sample,
            initial,
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.0001),
        )
    except cv2.error:
        return None
    a, b = warp[:, :2].T
    if abs(np.dot(a, b)) > 0.035 or abs(np.linalg.norm(a) - np.linalg.norm(b)) > 0.03:
        return None
    u = (a[0] + b[1]) / 2
    v = (a[1] - b[0]) / 2
    linear = np.array([[u, -v], [v, u]])
    if not 0.65 < np.hypot(u, v) < 1.5:
        return None
    warp[:, 2] += (warp[:, :2] - linear) @ CENTER
    warp[:, :2] = linear
    mapped = cv2.warpAffine(
        observed, warp, (WIDTH, HEIGHT), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
    )
    support = np.mean(cv2.dilate(mapped, np.ones((5, 5), np.uint8))[reference > 0] > 0)
    if support < 0.52:
        return None
    return Alignment(
        cv2.invertAffineTransform(warp), float(support), float(np.degrees(np.arctan2(v, u)) % 360)
    )


@dataclass(frozen=True)
class MapReference:
    name: str
    edges: np.ndarray

    @property
    def key(self):
        return f"{self.name}-v1-" + hashlib.sha256(self.edges.tobytes()).hexdigest()[:16]

    @classmethod
    def build(cls, name, images):
        if len(images) < 3:
            raise ValueError("Pick at least three clear minimaps in one fixed orientation")
        ref = walls(np.median(np.stack(images), axis=0).astype(np.uint8))
        if np.count_nonzero(ref) < 1000 or orientation(ref) is None:
            raise ValueError("Too few stable walls to calibrate")
        for image in images:
            match = fit(ref, walls(image))
            if (
                match is None
                or np.linalg.norm(match.matrix - np.eye(2, 3)) > 4
                or abs(match.matrix[0, 0] - 1) > 0.03
            ):
                raise ValueError("Reference frames must show the same stationary, complete minimap")
        return cls(name, ref)

    def write(self, path: Path, source: str, times: list[int]):
        body = {
            "version": 1,
            "id": self.key,
            "source": source,
            "samples_ms": times,
            "walls": np.flatnonzero(self.edges).tolist(),
        }
        with path.open("x", encoding="utf-8") as output:
            json.dump(body, output)

    @classmethod
    def read(cls, name: str, path: Path):
        with path.open(encoding="utf-8") as file:
            body = json.load(file)
        if not isinstance(body, dict) or body.get("version") != 1:
            raise ValueError("Unsupported calibration")
        edges = np.zeros((HEIGHT, WIDTH), np.uint8)
        indices = body.get("walls")
        if (
            not isinstance(indices, list)
            or not indices
            or any(type(i) is not int or not 0 <= i < edges.size for i in indices)
        ):
            raise ValueError("Invalid reference points")
        edges.flat[indices] = 255
        ref = cls(name, edges)
        if body.get("id") != ref.key:
            raise ValueError("Damaged reference")
        return ref

    def normalize(self, info, frame):
        if info["map_obstructed"]:
            return None
        image = crop(frame)
        alignment = fit(self.edges, walls(image))
        if alignment is None:
            return None

        return self.project(info, image, alignment)

    def project(self, info, image, alignment):
        def points(key):
            if info[key] is None:
                return None
            return [p for pt in info[key] if (p := alignment.point(pt)) is not None]

        return {
            "reference": self.key,
            "crop_to_reference": alignment.matrix.astype(float).round(6).tolist(),
            "wall_support": round(alignment.wall_support, 4),
            "rotation_deg": round(alignment.angle, 2) % 360,
            "own_xy": alignment.point(info["own_xy"]),
            "facing_deg": facing(image, info["own_xy"], alignment.matrix),
            "teammate_xy": points("teammate_xy"),
            "enemy_map_candidates_xy": points("enemy_map_candidates_xy"),
            "group_centers_xy": [
                alignment.point(g["center_xy"]) for g in info["possible_groups"] or []
            ],
        }

    def preview(self, normalized):
        if normalized["reference"] != self.key:
            raise ValueError("Different reference frame")
        base = np.full((HEIGHT, WIDTH, 3), (32, 24, 17), np.uint8)
        base[self.edges > 0] = (159, 149, 140)
        image = cv2.resize(base, (WIDTH * 2, HEIGHT * 2))
        for key, color in [
            ("teammate_xy", (235, 250, 0)),
            ("enemy_map_candidates_xy", (0, 70, 255)),
            ("own_xy", (255, 80, 240)),
        ]:
            points = normalized[key]
            if not points:
                continue
            for x, y in [points] if key == "own_xy" else points:
                point = (round(x * WIDTH * 2), round(y * HEIGHT * 2))
                cv2.circle(image, point, 11, (25, 20, 17), -1, cv2.LINE_AA)
                cv2.circle(image, point, 8, color, -1, cv2.LINE_AA)
        if normalized["own_xy"] and normalized.get("facing_deg") is not None:
            theta = np.radians(normalized["facing_deg"])
            start = np.rint(np.array(normalized["own_xy"]) * [WIDTH * 2, HEIGHT * 2]).astype(int)
            end = start + np.rint(42 * np.array([np.cos(theta), np.sin(theta)])).astype(int)
            cv2.arrowedLine(
                image, tuple(start), tuple(end), (255, 80, 240), 3, cv2.LINE_AA, tipLength=0.3
            )
        return cv2.imencode(".png", image)[1].tobytes()
