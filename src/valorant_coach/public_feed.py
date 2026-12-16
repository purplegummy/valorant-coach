"""Confirm public eliminations independently from player-presence tracking."""

from collections import deque

from .clip_events import actor_side

PUBLIC_GAP_MS = 350
FEED_MS = 5000


def public_ticks(readings):
    """Yield each tick and the start time of its uninterrupted public coverage."""
    previous = score = phase = None
    for row in readings:
        if not row:
            previous = None
            continue
        now = row["ms"]
        current = tuple(row["score"]) if row.get("score") is not None else None
        if (
            not previous
            or previous["map"] != row["map"]
            or not 0 < now - previous["ms"] <= PUBLIC_GAP_MS
            or (score is not None and current is not None and score != current)
            or (phase == "planted" and row.get("phase") == "clock")
        ):
            start = now
            score = phase = None
        score = current if current is not None else score
        phase = row.get("phase") or phase
        yield row, start
        previous = row


def _possible_trade(kill, recent):
    """A fresh POV kill can follow a teammate loss under a different camera."""
    player = kill["player"]
    victim = kill["evidence"]["victim"]
    first = kill["previous_ms"]
    matches = [
        (at, fallen)
        for at, killer, fallen in recent
        if killer == victim
        and actor_side(fallen) == actor_side(player)
        and fallen != player
        and 0 < first - at <= FEED_MS
    ]
    if not matches:
        return None
    latest = max(at for at, _ in matches)
    names = sorted({fallen for at, fallen in matches if at == latest})
    evidence = dict(previous_kill_ms=latest, first_seen_ms=first)
    if len(names) == 1:
        evidence["teammate"] = names[0]
    else:
        evidence.update(teammate=None, possible_teammates=names)
    return dict(kill, type="trade", evidence=evidence)


def merge_eliminations(actions, readings):
    """Require two public sightings. Use only the first sighting's POV for credit."""
    merged = [e for e in actions if e["type"] not in ("death", "kill", "trade")]
    recent = deque()
    for row, start in public_ticks(readings):
        now = row["ms"]
        pairs = [tuple(pair) for pair in row["feed"]]
        if now == start:
            # The feed may already be showing kills from before coverage.
            seen = set(pairs)
            recent.clear()
            prev = row
            continue
        first = prev["ms"]
        while recent and first - recent[0][0] > FEED_MS:
            recent.popleft()
        for killer, victim in pairs:
            pair = (killer, victim)
            if pair in seen or not any(tuple(p) == pair for p in prev["feed"]):
                continue
            if {actor_side(killer), actor_side(victim)} != {"attack", "defense"}:
                continue
            seen.add(pair)
            actor = prev["actor"]
            # A dying player's HUD can disappear before the second confirmation.
            if actor == victim:
                kind = "death"
            elif actor == killer and prev["live"]:
                kind = "kill"
            else:
                kind = "public_elimination"
                actor = None
            event = dict(
                type=kind,
                ms=now,
                previous_ms=first,
                evidence=dict(killer=killer, victim=victim, first_seen_ms=first),
                player=actor,
                scope="player" if actor else "team",
                map_name=row["map"],
                segment=prev["segment"] if actor else None,
                origin="heuristic",
            )
            merged.append(event)
            if kind == "kill" and (trade := _possible_trade(event, recent)):
                merged.append(trade)
            recent.append((first, killer, victim))
        prev = row
    return sorted(merged, key=lambda e: e["ms"])
