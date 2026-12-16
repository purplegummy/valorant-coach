"""Exact filters and a coverage-adjusted weighted score over pre-action fields."""

from collections import Counter
from dataclasses import dataclass

from .domain import Action, Category, Dataset, Decision, State, Video

WEIGHTS = {
    "agent": 1,
    "weapon_class": 1,
    "allies_alive": 2,
    "enemies_alive": 2,
    "round_time_s": 1,
    "spike_status": 2,
    "visible_threat": 2,
    "cover_context": 2,
}
TOTAL = sum(WEIGHTS.values())
SCALES = {"allies_alive": 4, "enemies_alive": 4, "round_time_s": 60}


@dataclass(frozen=True)
class Score:
    score: float
    coverage: float
    contributions: dict[str, float | None]


@dataclass(frozen=True)
class Match:
    decision: Decision
    source: Video
    similarity: Score


@dataclass(frozen=True)
class Report:
    query_id: str
    synthetic: bool
    matches: list[Match]
    counts: dict[str, int]
    denominator: int
    unknown_count: int
    unreviewed_count: int
    limitation: str = "Unvalidated descriptive similarity. Scores are not probabilities or advice."


def same_zone(a: State, b: State) -> bool:
    return all(
        getattr(a, k) is not None and getattr(a, k) == getattr(b, k)
        for k in ("map", "side", "zone")
    )


def compare(a: State, b: State) -> Score | None:
    if not same_zone(a, b):
        return None
    observed = 0
    points = 0.0
    contributions = {}
    for k, w in WEIGHTS.items():
        x, y = getattr(a, k), getattr(b, k)
        if x is None or y is None:
            contributions[k] = None
            continue
        similarity = max(0, 1 - abs(x - y) / SCALES[k]) if k in SCALES else float(x == y)
        observed += w
        points += w * similarity
        contributions[k] = w * similarity / TOTAL
    coverage = observed / TOTAL
    if coverage < 0.5:
        return None
    # Weighted mean times coverage simplifies to points / total.
    return Score(points / TOTAL, coverage, contributions)


def eligible(query: Decision, candidate: Decision, source: Video, synthetic: bool) -> bool:
    if candidate.id == query.id or not source.eligible_reference(synthetic):
        return False
    return (
        candidate.video_id != query.video_id
        or candidate.end_ms <= query.start_ms
        or candidate.start_ms >= query.end_ms
    )


def retrieve(data: Dataset, query: Decision) -> Report:
    videos = {v.id: v for v in data.videos}
    synthetic = videos[query.video_id].category == Category.SYNTHETIC
    matches = []
    for d in data.decisions:
        source = videos[d.video_id]
        if eligible(query, d, source, synthetic) and (score := compare(query.state, d.state)):
            matches.append(Match(d, source, score))
    top = sorted(matches, key=lambda m: (-m.similarity.score, m.decision.id))[:5]
    labels = [m.decision for m in top]
    counts = Counter(d.action for d in labels if d.reviewed and d.action != Action.UNKNOWN)
    return Report(
        query.id,
        synthetic,
        top,
        dict(counts),
        counts.total(),
        sum(d.action == Action.UNKNOWN for d in labels),
        sum(not d.reviewed for d in labels),
    )
