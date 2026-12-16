"""Conservative comparisons of periodic views, independent of event type."""

from dataclasses import dataclass
from math import dist

from .opportunities import HISTORY_MS, Opportunity
from .visual import WEIGHTS, Neighbor, Situation, View, formation, visual_score

LOCATION_WEIGHTS = {**WEIGHTS, "own": 50, "scene": 25, "phase": 20}


@dataclass(frozen=True)
class Criteria:
    max_distance: float = 0.05
    min_score: float = 0.72
    min_scene: float = 0.68
    min_formation: float = 0.35
    max_turn: float = 45
    min_inliers: int = 8
    spacing_ms: int = 5000
    max_clock_gap: int = 20
    max_health_gap: int = 40
    max_option_changes: int = 1


def angle_gap(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def side(profile, rotation):
    """Only for sources with a fixed map that flips at a side change."""
    if rotation is not None:
        for label in ("attack", "defense"):
            if angle_gap(profile[label]["rotation_deg"], rotation) <= 5:
                return label
    return None


def recent(events: list[Opportunity], at: int) -> list[str]:
    return [e.kind for e in events if at - HISTORY_MS <= e.event_ms and e.confirmed_ms < at]


def close_state(a: Situation | None, b: Situation | None, rules: Criteria) -> bool:
    if not a or not b or a.reference != b.reference or not a.own or not b.own:
        return False
    if not a.phase or a.phase != b.phase or dist(a.own, b.own) > rules.max_distance:
        return False
    return all(
        x is not None and y is not None and abs(x - y) <= 1
        for x, y in ((a.teammates_alive, b.teammates_alive), (a.enemies_alive, b.enemies_alive))
    )


def context_gaps(a: Situation, b: Situation, rules: Criteria) -> list[str]:
    """Reasons to keep a nearby scene out of the default comparison queue."""
    gaps = []
    if (a.teammates_alive, a.enemies_alive) != (b.teammates_alive, b.enemies_alive):
        gaps.append("Different numbers alive")
    if a.teammates_alive or b.teammates_alive:
        team = formation(a.teammates, b.teammates)
        if team is None:
            gaps.append("Missing teammate positions")
        elif team < rules.min_formation:
            gaps.append("Different teammate positions")
    if (
        a.enemy_markers is not None
        and b.enemy_markers is not None
        and bool(a.enemy_markers) != bool(b.enemy_markers)
    ) or (
        a.repeated_outline is not None
        and b.repeated_outline is not None
        and a.repeated_outline != b.repeated_outline
    ):
        gaps.append("Different possible enemy cues")
    return gaps


def resource_gaps(a: dict, b: dict, rules: Criteria) -> list[str]:
    """Only flag corroborated differences. Unknown readings cannot establish a mismatch."""
    gaps = []
    for field, limit, reason in (
        ("clock_seconds", rules.max_clock_gap, "Different time remaining"),
        ("health", rules.max_health_gap, "Different health"),
    ):
        x, y = a.get(field), b.get(field)
        if x is not None and y is not None and abs(x - y) > limit:
            gaps.append(reason)
    left, right = a.get("charges", {}), b.get("charges", {})
    changed = [
        name
        for name, x in left.items()
        if x is not None and right.get(name) is not None and bool(x) != bool(right[name])
    ]
    if len(changed) > rules.max_option_changes:
        gaps.append("Different abilities available")
    return gaps


def shortlist(query: View, history, pool, rules: Criteria) -> list[Neighbor]:
    matches = []
    for video, ms, candidate, prior in pool:
        if not close_state(query.situation, candidate.situation, rules):
            continue
        score = visual_score(query, candidate, history=(history, prior), weights=LOCATION_WEIGHTS)
        if (
            score
            and score.score >= rules.min_score
            and (score.scene is None or score.scene >= rules.min_scene)
        ):
            matches.append(Neighbor(video, ms, candidate.times, score))
    return sorted(matches, key=lambda n: (-n.similarity.score, n.source.id, n.at_ms))


def perspective(profile, observation):
    position = (observation.get("positions") or {}).get("normalized") or {}
    label = side(profile, position.get("rotation_deg"))
    if not label or position.get("facing_deg") is None:
        return None
    return label, position["facing_deg"]


def separated(at, match, chosen, rules):
    for pair in chosen:
        if abs(at - pair["query_ms"]) < rules.spacing_ms:
            return False
        if (
            match.source.id == pair["source"]
            and abs(match.at_ms - pair["at_ms"]) < rules.spacing_ms
        ):
            return False
    return True
