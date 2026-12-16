"""Retrospective clip events. These never supply future evidence to retrieval."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from math import dist

Point = tuple[float, float]


@dataclass(frozen=True)
class Snapshot:
    ms: int
    actor: str
    map_name: str
    phase: str | None
    health: int | None = None
    armor: int | None = None
    charges: dict[str, int | None] = field(default_factory=dict)
    xy: Point | None = None
    score: list[int] | None = None
    clock: int | None = None
    feed: tuple[tuple[str, str], ...] = ()
    defused: bool = False
    segment: int = 0
    teammate_xy: tuple[Point, ...] | None = None
    teammates_alive: int | None = None
    enemies_alive: int | None = None
    ammo: int | None = None
    progress: str | None = None
    full: bool = False
    personal: bool = False
    sampled_ms: dict[str, int] = field(default_factory=dict)
    indicators: dict[str, int | None] = field(default_factory=dict)


def inside(point, vertices):
    x, y = point
    result = False
    for (a, b), (c, d) in zip(vertices, vertices[1:] + vertices[:1], strict=True):
        if (b > y) != (d > y) and x < (c - a) * (y - b) / (d - b) + a:
            result = not result
    return result


def zone(point, regions):
    if point is None:
        return None
    found = [k for k, polygon in regions.items() if inside(point, polygon)]
    return found[0] if len(found) == 1 else "" if not found else None


def discontinuity(a, b):
    if a is None or not 0 < b.ms - a.ms <= 1000 or a.map_name != b.map_name:
        return True
    if a.score and b.score and a.score != b.score:
        return True
    if a.phase == "planted" and b.phase == "clock":
        return True
    return a.clock is not None and b.clock is not None and a.clock - b.clock not in (0, 1)


# Provisional thresholds in milliseconds and normalized map coordinates.
MAX_SAMPLE_GAP = 500
MAX_MAP_STEP = 0.10
SHOT_WINDOW = 500
QUIET_MS = 1200
MIN_MOVEMENT = 0.025


def _runs(rows):
    run = []
    for row in rows:
        if not row or not row.actor or not row.map_name:
            if run:
                yield run
                run = []
            continue
        if run and (
            row.actor != run[-1].actor
            or row.segment != run[-1].segment
            or discontinuity(run[-1], row)
        ):
            yield run
            run = []
        run.append(row)
    if run:
        yield run


def _samples(run, key):
    """Held values between sensor ticks never count as corroboration."""
    batch = []
    for row in run:
        if row.sampled_ms and row.sampled_ms.get(key) != row.ms:
            continue
        if batch and row.ms - batch[-1].ms > MAX_SAMPLE_GAP:
            yield batch
            batch = []
        batch.append(row)
    if batch:
        yield batch


def _event(now, before, kind, evidence, *, team=False):
    return dict(
        ms=now.ms,
        previous_ms=before.ms,
        player=None if team else now.actor,
        type=kind,
        evidence=evidence,
        origin="heuristic",
        map_name=now.map_name,
        segment=now.segment,
        scope="team" if team else "player",
    )


def _hud(rows):
    for i in range(3, len(rows)):
        a, b, c, d = rows[i - 3 : i + 1]
        for slot, n in d.charges.items():
            if n is None:
                continue
            if a.charges.get(slot) == b.charges.get(slot) == n + 1 and c.charges.get(slot) == n:
                yield _event(d, b, "ability_use", {"slot": slot, "charges": [n + 1, n]})
        for slot, value in d.indicators.items():
            if (
                value == 0
                and c.indicators.get(slot) == 0
                and a.indicators.get(slot) == b.indicators.get(slot) == 1
            ):
                yield _event(d, b, "ability_indicator_off", {"slot": slot, "indicator": [1, 0]})
        losses = {}
        for key in ("health", "armor"):
            old, new = getattr(b, key), getattr(c, key)
            if old is not None and new is not None and old > new:
                if getattr(a, key) == old and getattr(d, key) == new:
                    losses[key] = [old, new]
        if losses:
            yield _event(d, b, "damage_taken", losses)


def actor_side(actor: str) -> str | None:
    side, sep, agent = actor.partition(" ")
    return side if sep and agent and side in ("attack", "defense") else None


def _feed(rows, trade_ms):
    # Pairs on screen as coverage starts may predate the observed POV.
    seen = set(rows[0].feed)
    recent = {}
    for i in range(2, len(rows)):
        before, first, now = rows[i - 2 : i + 1]
        for pair in now.feed:
            if pair in seen or pair not in first.feed:
                continue
            seen.add(pair)
            killer, victim = pair
            sides = {actor_side(killer), actor_side(victim)}
            if sides != {"attack", "defense"}:
                continue
            if now.actor == killer:
                yield _event(now, before, "kill", {"victim": victim, "first_seen_ms": first.ms})
                if victim in recent:
                    fallen, at = recent[victim]
                    if 0 < first.ms - at <= trade_ms:
                        yield _event(
                            now,
                            before,
                            "trade",
                            {
                                "teammate": fallen,
                                "previous_kill_ms": at,
                                "first_seen_ms": first.ms,
                            },
                        )
            elif now.actor == victim:
                yield _event(now, before, "death", {"killer": killer, "first_seen_ms": first.ms})
            elif actor_side(victim) == actor_side(now.actor):
                recent[killer] = (victim, first.ms)


def _personal_progress(row):
    if row.personal:
        if row.progress == "plant" and row.phase == "clock" and actor_side(row.actor) == "attack":
            return "plant"
        if (
            row.progress == "defuse"
            and row.phase == "planted"
            and actor_side(row.actor) == "defense"
        ):
            return "defuse"
    return None


def _objective(rows):
    # A full progress bar alone cannot confirm a completion.
    progress = [_personal_progress(row) for row in rows]
    for i in range(1, len(rows)):
        prev, now = rows[i - 1], rows[i]
        kind = progress[i]
        if kind and kind == progress[i - 1] and (i == 1 or progress[i - 2] != kind):
            yield _event(now, prev, kind + "_attempt", {"personal_progress": True})
        if (
            i >= 3
            and rows[i - 3].phase == rows[i - 2].phase == "clock"
            and prev.phase == now.phase == "planted"
        ):
            before = rows[i - 2]
            linked = before.full and progress[i - 3] == progress[i - 2] == "plant"
            yield _event(
                now,
                before,
                "plant",
                {
                    "phase": ["clock", "planted"],
                    "personal_full_progress": linked,
                },
                team=not linked,
            )
        if (
            i >= 2
            and now.defused
            and not prev.defused
            and rows[i - 2].phase == prev.phase == "planted"
        ):
            linked = prev.full and progress[i - 2] == progress[i - 1] == "defuse"
            yield _event(
                now,
                prev,
                "defuse",
                {
                    "confirmed_banner": True,
                    "personal_full_progress": linked,
                },
                team=not linked,
            )


def _zones(rows, polygons):
    stable = prior = last = before = None
    for now in rows:
        name = zone(now.xy, polygons)
        if name is None or (prior is not None and dist(prior.xy, now.xy) > MAX_MAP_STEP):
            stable = last = before = None
        if name is not None and name == last:
            if stable is not None and stable != name:
                if stable:
                    yield _event(now, before, "zone_exit", {"zone": stable})
                if name:
                    yield _event(now, before, "zone_entry", {"zone": name})
            stable = name
        if stable is not None and name == stable:
            before = now
        last = name
        prior = now if name is not None else None


def _position(row):
    stamp = row.sampled_ms.get("map") if row.sampled_ms else row.ms
    if stamp is not None and 0 <= row.ms - stamp <= MAX_SAMPLE_GAP:
        return row.xy
    return None


def _fights(rows):
    """A burst is a review cue. Neither contact nor a visible enemy follows from firing."""
    first = last = None
    origin = None
    active = False
    for prev, now in zip(rows, rows[1:], strict=False):
        if prev.ammo is None or now.ammo is None or now.ammo > prev.ammo:
            first = last = None
            active = False
            continue
        if now.ammo < prev.ammo:
            if not active:
                if last is not None and now.ms - last.ms <= SHOT_WINDOW:
                    yield _event(
                        now,
                        first,
                        "fight_candidate",
                        {
                            "ammo": [first.ammo, last.ammo, now.ammo],
                            "enemy_visible": None,
                        },
                    )
                    active = True
                else:
                    first = prev
            last = now
            origin = _position(now)
        elif active:
            if (
                _position(now) is None
                or _position(prev) is None
                or dist(prev.xy, now.xy) > MAX_MAP_STEP
            ):
                origin = None
            if now.ms - last.ms < QUIET_MS:
                continue
            if origin is not None:
                moved = dist(origin, now.xy)
                if MIN_MOVEMENT <= moved <= MAX_MAP_STEP:
                    yield _event(
                        now,
                        last,
                        "possible_disengagement",
                        {
                            "quiet_ms": now.ms - last.ms,
                            "displacement": moved,
                        },
                    )
            active = False
            first = last = None


def events(rows: Iterable[Snapshot | None], regions=None, trade_ms: int = 5000) -> list[dict]:
    """Emit at corroboration time. Global spike transitions are separate team events."""
    result = []
    for run in _runs(rows):
        for batch in _samples(run, "hud"):
            result.extend(_hud(batch))
        for batch in _samples(run, "evidence"):
            result.extend(_feed(batch, trade_ms))
            result.extend(_objective(batch))
        for batch in _samples(run, "ammo"):
            result.extend(_fights(batch))
        polygons = (regions or {}).get(run[0].map_name)
        if polygons:
            for batch in _samples(run, "map"):
                result.extend(_zones(batch, polygons))
    return sorted(result, key=lambda item: item["ms"])
