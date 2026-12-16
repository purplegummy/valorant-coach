"""Deterministic toy records, independent of any actual match or player."""

from dataclasses import replace

from .domain import (
    Action,
    Category,
    Cover,
    Dataset,
    Decision,
    Origin,
    Side,
    Spike,
    State,
    Video,
    Weapon,
)


def demo() -> Dataset:
    state = State(
        "Ascent",
        Side.ATTACK,
        "A Main",
        "Demo agent",
        Weapon.RIFLE,
        5,
        4,
        70,
        Spike.CARRIED,
        False,
        Cover.EDGE,
    )
    videos = []
    decisions = []
    for i, action in enumerate(
        (
            Action.UNKNOWN,
            Action.HOLD,
            Action.JIGGLE,
            Action.WIDE,
            Action.HOLD,
            Action.UNKNOWN,
            Action.OTHER,
        )
    ):
        key = f"synthetic-{i}"
        videos.append(
            Video(
                key,
                None,
                f"Mock {i}",
                Category.SYNTHETIC,
                state.map,
                state.agent,
                3000,
                "Generated synthetic example, no gameplay",
            )
        )
        decisions.append(
            Decision(
                "query" if not i else f"example-{i}",
                key,
                200,
                1000,
                2600,
                replace(state, round_time_s=70 - i * 5),
                action,
                Origin.SYNTHETIC,
                reviewed=i != 0,
                evidence_ms=(1000, 1500),
            )
        )
    return Dataset(tuple(videos), tuple(decisions))
