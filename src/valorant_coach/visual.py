"""Visual neighbours are a separate experiment from state retrieval."""

from collections import Counter
from dataclasses import dataclass
from itertools import permutations
from math import dist, exp, hypot

import numpy as np

from .domain import Video
from .opportunities import Opportunity


@dataclass(frozen=True)
class Situation:
    """Pre-action HUD observations. Coordinates only share meaning within a reference."""

    reference: str
    own: tuple[float, float] | None
    teammates: list[tuple[float, float]]
    teammates_alive: int | None
    enemies_alive: int | None
    enemy_markers: list[tuple[float, float]] | None
    repeated_outline: bool | None
    phase: str | None = None
    agent: str | None = None
    map: str | None = None
    side: str | None = None
    team_color: str | None = None
    resources: dict | None = None


@dataclass(frozen=True)
class View:
    times: tuple[int, ...]
    tiles: list[int]
    colors: list[list[float]]
    edges: list[list[float]]
    flow: list[tuple[float, float] | None]
    situation: Situation | None = None


@dataclass(frozen=True)
class VisualScore:
    score: float
    layout: float | None
    color: float | None
    movement: float | None
    shared_tiles: int
    scene: float | None
    components: dict[str, float | None]
    contributions: dict[str, float]
    coverage: float


@dataclass(frozen=True)
class Neighbor:
    source: Video
    at_ms: int
    times: tuple[int, ...]
    similarity: VisualScore
    decision_ids: tuple[str, ...] = ()
    event: Opportunity | None = None

    @property
    def window(self):
        if self.event:
            ms = self.event.event_ms
            return max(0, ms - 2000), min(self.source.duration_ms, ms + 2000)
        return max(0, self.at_ms - 1000), min(self.source.duration_ms, self.at_ms + 1500)


# Provisional weights, scales in fractions of the aligned map crop.
WEIGHTS = {
    "scene": 43,
    "recent": 10,
    "phase": 10,
    "own": 32,
    "team": 10,
    "teammates_alive": 6,
    "enemies_alive": 6,
    "enemy_markers": 2,
    "outline": 1,
}


def formation(a, b):
    """Optimal one-to-one pairing, with no duplicated or invented markers."""
    if not a or not b or max(len(a), len(b)) > 5:
        return None
    if len(a) > len(b):
        a, b = b, a
    pairs = [[exp(-dist(p, q) / 0.16) for q in b] for p in a]
    return max(
        sum(row[i] for row, i in zip(pairs, order, strict=True))
        for order in permutations(range(len(b)), len(a))
    ) / len(b)


def compare_situation(a: Situation, b: Situation) -> dict[str, float | None]:
    """Only the query sets eligible weights. Missing candidate evidence adds no points."""
    fields = {}
    if a.own is not None:
        fields["own"] = exp(-dist(a.own, b.own) / 0.10) if b.own is not None else None
    if 0 < len(a.teammates) <= 4:
        fields["team"] = formation(a.teammates, b.teammates) if len(b.teammates) <= 4 else None
    for key in ("teammates_alive", "enemies_alive"):
        first, second = getattr(a, key), getattr(b, key)
        if first is not None:
            fields[key] = max(0, 1 - abs(first - second) / 4) if second is not None else None
    if a.phase:
        fields["phase"] = float(a.phase == b.phase) if b.phase else None
    if a.enemy_markers:
        fields["enemy_markers"] = formation(a.enemy_markers, b.enemy_markers)
    if a.repeated_outline:
        fields["outline"] = 1.0 if b.repeated_outline else None
    return fields


def visual_score(
    a: View,
    b: View,
    *,
    scene_only: bool = False,
    history: tuple[list[str], list[str]] | None = None,
    weights: dict[str, int] | None = None,
) -> VisualScore | None:
    if not a.tiles or not b.tiles:
        if (
            scene_only
            or not a.situation
            or not b.situation
            or a.situation.reference != b.situation.reference
            or not a.situation.own
            or not b.situation.own
        ):
            return None
        fields = compare_situation(a.situation, b.situation)
        for name in ("enemy_markers", "outline"):
            fields.pop(name, None)
        weights = weights or WEIGHTS
        total = sum(weights[k] for k in fields)
        points = {k: weights[k] * v / total for k, v in fields.items() if v is not None}
        return VisualScore(
            sum(points.values()),
            None,
            None,
            None,
            0,
            None,
            fields,
            points,
            sum(weights[k] for k in points) / total,
        )
    # Tile IDs are aligned in screen space even with different overlay masks.
    _, ia, ib = np.intersect1d(a.tiles, b.tiles, return_indices=True)
    if len(ia) < 12:
        return None
    x, y = np.array(a.edges)[ia], np.array(b.edges)[ib]
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    if norm < 1e-6:
        return None
    layout = min(1.0, float(np.sum(x * y) / norm))
    distance = np.mean(np.abs(np.array(a.colors)[ia] - np.array(b.colors)[ib]))
    color = exp(-float(distance) / 32)
    movement = None
    score = 0.65 * layout + 0.35 * color
    if all(f is not None for f in a.flow + b.flow) and len(a.flow) == len(b.flow) == 2:
        distances = [hypot(u[0] - v[0], u[1] - v[1]) for u, v in zip(a.flow, b.flow, strict=True)]
        movement = exp(-sum(distances) / 16)
        score = 0.8 * score + 0.2 * movement
    fields = {"scene": score}
    if not scene_only and a.situation:
        if not b.situation or a.situation.reference != b.situation.reference:
            return None
        fields.update(compare_situation(a.situation, b.situation))
    if not scene_only and history and history[0]:
        query, candidate = map(Counter, history)
        fields["recent"] = (
            (query & candidate).total() / (query | candidate).total() if candidate else None
        )
    weights = weights or WEIGHTS
    total = sum(weights[k] for k in fields)
    points = {k: weights[k] * value / total for k, value in fields.items() if value is not None}
    coverage = sum(weights[k] for k in points) / total
    return VisualScore(
        sum(points.values()), layout, color, movement, len(ia), score, fields, points, coverage
    )


def rank_views(matches: list[Neighbor]) -> list[Neighbor]:
    top = []
    for m in sorted(matches, key=lambda item: (-item.similarity.score, item.source.id, item.at_ms)):
        if any(m.source.id == p.source.id and abs(m.at_ms - p.at_ms) < 3000 for p in top):
            continue
        top.append(m)
        if len(top) == 5:
            break
    return top
