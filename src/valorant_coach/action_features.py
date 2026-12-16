"""Point-in-time summaries of an observed player. No round labels or predictions."""

from collections import defaultdict, deque
from collections.abc import Iterable
from itertools import combinations
from math import dist
from statistics import mean

from .clip_events import MAX_MAP_STEP, MAX_SAMPLE_GAP, Snapshot, actor_side, discontinuity
from .public_feed import FEED_MS, PUBLIC_GAP_MS, public_ticks

MOVEMENT_MS = 1000


def _fresh(row, key):
    return not row.sampled_ms or row.sampled_ms.get(key) == row.ms


def _formation(row):
    allies = row.teammates_alive if row else None
    enemies = row.enemies_alive if row else None
    points = row.teammate_xy if row else None
    own = row.xy if row else None
    if points is not None and allies is not None and len(points) > allies:
        points = None
    visible = len(points) if points is not None else None
    known = list(points or ())
    if own is not None:
        known.append(own)
    return dict(
        alive_advantage=1 + allies - enemies
        if allies is not None and enemies is not None
        else None,
        visible_teammates=visible,
        unresolved_teammates=allies - visible
        if allies is not None and visible is not None
        else None,
        nearest_teammate_distance=min(dist(own, p) for p in points)
        if own is not None and points
        else None,
        team_spread=mean(dist(a, b) for a, b in combinations(known, 2)) if len(known) > 1 else None,
    )


def _map_features(row, history):
    if history and row.ms - history[-1].ms > MAX_SAMPLE_GAP:
        history.clear()
    if _fresh(row, "map"):
        if row.xy is None or (
            history and (history[-1].xy is None or dist(history[-1].xy, row.xy) > MAX_MAP_STEP)
        ):
            history.clear()
        history.append(row)
        while row.ms - history[0].ms > MOVEMENT_MS:
            history.popleft()
    # Between ticks keep the last real observation, including the actual window length.
    result = _formation(history[-1] if history else None)
    result["displacement"] = dist(history[0].xy, history[-1].xy) if len(history) > 1 else None
    result["movement_ms"] = history[-1].ms - history[0].ms if len(history) > 1 else None
    return result


class _FeedWindow:
    """Count public feed losses only at the second independent sighting of each new pair."""

    def __init__(self):
        self.previous = None
        self.start_ms = None
        self.seen = set()
        self.losses = deque()

    def read(self, row):
        if self.previous and row.ms - self.previous.ms > MAX_SAMPLE_GAP:
            self.previous = self.start_ms = None
            self.losses.clear()
        if _fresh(row, "evidence"):
            if self.previous is None:
                self.seen.update(row.feed)
                self.start_ms = row.ms
            else:
                for pair in row.feed:
                    if pair in self.seen or pair not in self.previous.feed:
                        continue
                    self.seen.add(pair)
                    killer, victim = map(actor_side, pair)
                    if {killer, victim} == {"attack", "defense"}:
                        self.losses.append((row.ms, victim))
            self.previous = row
        window = min(FEED_MS, self.previous.ms - self.start_ms) if self.previous else None
        return _loss_summary(row.ms, window, self.losses)


def _loss_summary(ms, window, losses):
    while losses and ms - losses[0][0] > FEED_MS:
        losses.popleft()
    return dict(
        feed_window_ms=window,
        attack_losses_5s=sum(side == "attack" for _, side in losses) if window else None,
        defense_losses_5s=sum(side == "defense" for _, side in losses) if window else None,
        since_death_ms=ms - losses[-1][0] if losses else None,
    )


class _PublicWindow:
    """Advance only through already confirmed eliminations, irrespective of camera."""

    def __init__(self, readings, actions):
        self.ticks = iter(public_ticks(readings))
        self.pending = next(self.ticks, None)
        self.previous = None
        self.losses = deque()
        self.victims = defaultdict(set)
        for action in actions:
            if action["type"] in ("kill", "death", "public_elimination"):
                self.victims[action["map_name"], action["ms"]].add(action["evidence"]["victim"])

    def read(self, row):
        while self.pending and self.pending[0]["ms"] <= row.ms:
            tick, start = self.pending
            ms = tick["ms"]
            if ms == start:
                self.losses.clear()
            for victim in self.victims.get((tick["map"], ms), ()):
                self.losses.append((ms, actor_side(victim)))
            self.previous = self.pending
            self.pending = next(self.ticks, None)
        if self.previous:
            tick, start = self.previous
            if (
                tick["map"] == row.map_name
                and 0 <= row.ms - tick["ms"] <= PUBLIC_GAP_MS
                and (
                    not tick.get("score")
                    or not row.score
                    or tuple(tick["score"]) == tuple(row.score)
                )
                and not (tick.get("phase") == "planted" and row.phase == "clock")
            ):
                return _loss_summary(row.ms, min(FEED_MS, tick["ms"] - start), self.losses)
        return _loss_summary(row.ms, None, deque())


def derive_features(
    rows: Iterable[Snapshot | None], actions: Iterable[dict], public_reads=None
) -> list[dict]:
    """Use absolute confirmation times. Return one record per non-gap observation."""
    actions = list(actions)
    shared = _PublicWindow(public_reads, actions) if public_reads is not None else None
    uses = {
        (a["ms"], a["player"], a["segment"], a["map_name"])
        for a in actions
        if a["type"] == "ability_use"
    }
    damage = {
        (a["ms"], a["player"], a["segment"], a["map_name"]): a["previous_ms"]
        for a in actions
        if a["type"] == "damage_taken" and a.get("scope") == "player"
    }
    results = []
    previous = None
    for row in rows:
        if row is None:
            previous = None
            continue
        if (
            previous is None
            or row.actor != previous.actor
            or row.segment != previous.segment
            or not row.actor
            or not row.map_name
            or discontinuity(previous, row)
        ):
            start = row.ms
            history = deque()
            feed = shared or _FeedWindow()
            last_damage = hud = last_use = covered_since = None
        if _fresh(row, "hud"):
            if hud is None or row.ms - hud.ms > MAX_SAMPLE_GAP:
                covered_since = None
            hud = row
        slots = hud.charges if hud and row.ms - hud.ms <= MAX_SAMPLE_GAP else {}
        known = [n for n in slots.values() if n is not None]
        if not slots or len(known) != len(slots):
            covered_since = None
        elif covered_since is None:
            covered_since = row.ms
        if (row.ms, row.actor, row.segment, row.map_name) in uses:
            last_use = row.ms
        recent_use = (
            1
            if last_use is not None and row.ms - last_use <= FEED_MS
            else 0
            if covered_since is not None and row.ms - covered_since >= FEED_MS
            else None
        )
        before = damage.get((row.ms, row.actor, row.segment, row.map_name))
        if before is not None and start <= before < row.ms:
            last_damage = row.ms
        results.append(
            dict(
                ms=row.ms,
                **_map_features(row, history),
                **feed.read(row),
                recent_ability_use=recent_use,
                ready_abilities=sum(n > 0 for n in known) if known else None,
                unknown_abilities=len(slots) - len(known) if slots else None,
                since_damage_ms=row.ms - last_damage if last_damage is not None else None,
            )
        )
        previous = row
    return results
