"""Offline candidate triggers. Confirmation never extends the scored video window."""

from collections.abc import Iterable
from dataclasses import dataclass

from .tracking import Reading, segments

KINDS = ("teammate_death", "enemy_death", "spike_planted")
HISTORY_MS = 5000


@dataclass(frozen=True)
class Opportunity:
    kind: str
    event_ms: int
    confirmed_ms: int
    previous_ms: int
    before: int | str
    after: int | str
    context_start_ms: int
    recent: list[str]
    pov: str
    origin: str = "heuristic"


def detect(readings: Iterable[Reading]) -> list[Opportunity]:
    events = []
    for run in segments(readings):
        recent = []
        for i in range(2, len(run) - 1):
            first, prior, current, following = run[i - 2 : i + 2]
            if current.ms - run[0].ms < 450:
                continue
            for field, kind in enumerate(KINDS):
                old, new = prior.values()[field], current.values()[field]
                if old is None or new is None or old == new:
                    continue
                if first.values()[field] != old or following.values()[field] != new:
                    continue
                if kind == "spike_planted":
                    if (old, new) != ("clock", "planted"):
                        continue
                elif old - new != 1 or prior.enemies is None or current.enemies is None:
                    continue
                start = max(run[0].ms, current.ms - HISTORY_MS)
                recent = [e for e in recent if e.event_ms >= start]
                event = Opportunity(
                    kind,
                    current.ms,
                    following.ms,
                    prior.ms,
                    old,
                    new,
                    start,
                    [e.kind for e in recent if e.confirmed_ms <= prior.ms],
                    current.mode,
                )
                events.append(event)
                recent.append(event)
    return events
