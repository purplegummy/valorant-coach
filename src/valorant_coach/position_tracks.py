"""Short, causal extrapolations of friendly markers in normalized map coordinates."""

from dataclasses import dataclass
from itertools import combinations
from math import dist
from statistics import mean

from .clip_events import Point, discontinuity

HORIZON_MS = 600
MAX_TICK_MS = 350
MAX_SPEED = 0.12  # normalized map units per second
JITTER = 0.007


@dataclass(frozen=True)
class _Track:
    ms: int
    xy: Point
    velocity: Point | None = None

    def accepts(self, ms, xy):
        dt = (ms - self.ms) / 1000
        return 0 < dt <= HORIZON_MS / 1000 and dist(self.xy, xy) <= JITTER + MAX_SPEED * dt

    def update(self, ms, xy):
        dt = (ms - self.ms) / 1000
        if not 100 <= ms - self.ms <= MAX_TICK_MS or dist(self.xy, xy) > MAX_SPEED * dt:
            return _Track(ms, xy)
        return _Track(ms, xy, ((xy[0] - self.xy[0]) / dt, (xy[1] - self.xy[1]) / dt))

    def predict(self, ms):
        if not self.velocity or not 0 < ms - self.ms <= HORIZON_MS:
            return None
        dt = (ms - self.ms) / 1000
        x, y = (a + b * dt for a, b in zip(self.xy, self.velocity, strict=True))
        if 0 <= x <= 1 and 0 <= y <= 1:
            return round(x, 5), round(y, 5)
        return None


def _associate(tracks, row):
    """Only a unique two-way match carries velocity. Never break a tie by input order."""
    points = row.teammate_xy or ()
    alive = row.teammates_alive
    if not alive or len(points) > alive:
        return []
    matches = [[i for i, t in enumerate(tracks) if t.accepts(row.ms, p)] for p in points]
    links = [i for candidates in matches for i in candidates]
    updated = []
    for point, candidates in zip(points, matches, strict=True):
        if len(candidates) == 1 and links.count(candidates[0]) == 1:
            updated.append(tracks[candidates[0]].update(row.ms, point))
        else:
            updated.append(_Track(row.ms, point))
    missing = [t for i, t in enumerate(tracks) if i not in links and t.predict(row.ms)]
    # More candidates than living slots implies an unresolved identity.
    return updated + missing if len(updated) + len(missing) <= alive else updated


def _estimate(row, own, mates):
    observed = list(row.teammate_xy or ())
    predicted = own.predict(row.ms) if own and row.xy is None else None
    if predicted and any(dist(predicted, p) < JITTER for p in observed):
        predicted = None
    me = row.xy or predicted
    known = observed + ([me] if me else [])
    proposed = [
        (p, row.ms - t.ms) for t in mates if (p := t.predict(row.ms)) and t.xy not in observed
    ]
    # An observed marker plus a coincident prediction is not evidence of two players.
    missing = [
        (p, age)
        for i, (p, age) in enumerate(proposed)
        if not any(dist(p, q) < JITTER for q in known)
        and not any(i != j and dist(p, q) < JITTER for j, (q, _) in enumerate(proposed))
    ]
    alive = row.teammates_alive
    located = len(observed) + len(missing)
    tracking = dict(
        own_xy=predicted,
        own_age_ms=row.ms - own.ms if predicted else None,
        teammate_xy=[p for p, _ in missing],
        teammate_age_ms=[age for _, age in missing],
        observed_teammates=len(observed),
        estimated_teammates=len(missing),
        unlocated_teammates=alive - located if alive is not None and alive >= located else None,
    )
    return tracking


def position_tracks(rows):
    """Yield one estimate block per observation. Predicted points never become measurements."""
    prev = None
    for row in rows:
        if row is None:
            prev = None
            continue
        if (
            prev is None
            or row.actor != prev.actor
            or row.segment != prev.segment
            or row.ms - prev.ms > MAX_TICK_MS
            or discontinuity(prev, row)
            or row.teammates_alive != prev.teammates_alive
        ):
            own = last_tick = None
            mates = []
        if last_tick is not None and row.ms - last_tick > MAX_TICK_MS:
            own = None
            mates = []
        if not row.sampled_ms or row.sampled_ms.get("map") == row.ms:
            last_tick = row.ms
            if row.xy is not None:
                if own and not own.accepts(row.ms, row.xy):
                    mates = []
                own = own.update(row.ms, row.xy) if own else _Track(row.ms, row.xy)
            mates = _associate(mates, row)
        yield _estimate(row, own, mates)
        prev = row


def estimated_distances(row, tracking, summary):
    """Fallback geometry only when the observed summary is unavailable."""
    nearest = spread = None
    if tracking["own_xy"] or tracking["teammate_xy"]:
        own = row.xy or tracking["own_xy"]
        mates = list(row.teammate_xy or ()) + tracking["teammate_xy"]
        points = mates + ([own] if own else [])
        if own and mates and summary["nearest_teammate_distance"] is None:
            nearest = min(dist(own, p) for p in mates)
        if len(points) > 1 and summary["team_spread"] is None:
            spread = mean(dist(a, b) for a, b in combinations(points, 2))
    return dict(estimated_nearest_teammate_distance=nearest, estimated_team_spread=spread)
