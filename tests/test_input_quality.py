"""Synthetic traces exercise the public observation to numeric feature boundary."""

from dataclasses import replace

import pytest

from valorant_coach.action_log import describe
from valorant_coach.clip_events import Snapshot
from valorant_coach.round_dataset import inputs

BASE = Snapshot(
    0,
    "attack Omen",
    "Example",
    "clock",
    clock=80,
    teammates_alive=2,
    enemies_alive=5,
    xy=(0.1, 0.1),
)
AREAS = {"Example": {"A": [(0, 0), (0.2, 0), (0.2, 0.2), (0, 0.2)]}}
CONFIG = {"sites": ["A"], "utility": {"Omen": {"smoke": ["Smoke"], "blind": ["Blind"]}}}


def example(*rows):
    report = describe(rows, AREAS, CONFIG)
    return inputs(report["observations"][-1], report["features"][-1])


def test_absent_map_id_and_no_implicit_empty_areas():
    data = describe([BASE], AREAS, CONFIG)
    obs = data["observations"][0]
    assert obs["map"] == "Example"
    fields = inputs(obs, data["features"][0])
    assert not any(k.startswith("map_") for k in fields)
    assert fields["unresolved_teammates"] == 2
    assert fields["located_A"] == fields["occupied_friendly_areas"] == 1
    outside = replace(BASE, xy=(0.8, 0.8), teammate_xy=((0.7, 0.7),))
    partial = example(outside)
    assert partial["unresolved_teammates"] == 1
    assert partial["located_A"] is partial["occupied_friendly_areas"] is None
    complete = example(replace(outside, teammates_alive=1))
    assert complete["unresolved_teammates"] == 0
    assert complete["located_A"] == complete["occupied_friendly_areas"] == 0
    missing = example(replace(outside, xy=None, teammates_alive=1))
    assert missing["located_A"] is missing["occupied_friendly_areas"] is None


def test_no_invented_ready_count_when_a_single_slot_is_unreadable():
    mixed = example(replace(BASE, charges={"Smoke": 2, "Blind": None}))
    assert mixed["ready_abilities"] is mixed["utility_blind"] is None
    assert mixed["utility_smoke"] == 2
    assert example(replace(BASE, charges={"Smoke": 2, "Blind": 0}))["ready_abilities"] == 1
    assert example(replace(BASE, charges={"Smoke": 0, "Blind": 0}))["ready_abilities"] == 0
    assert example(BASE)["ready_abilities"] is None


def test_five_seconds_required_for_a_zero_feed_balance():
    short = [replace(BASE, ms=t) for t in range(0, 5000, 200)]
    assert example(*short)["recent_advantage"] is None
    assert example(*short, replace(BASE, ms=5000))["recent_advantage"] == 0
    assert example(*short, replace(BASE, ms=5000, segment=2))["recent_advantage"] is None
    kill = replace(BASE, ms=200, feed=(("defense Viper", "attack Raze"),))
    assert example(BASE, kill)["since_death_ms"] is None
    rows = [BASE, kill, replace(kill, ms=400)]
    assert example(*rows)["since_death_ms"] == 0
    assert example(*rows)["recent_advantage"] == -1
    assert example(*(replace(r, actor="defense Omen") for r in rows))["recent_advantage"] == 1


def test_displacement_requires_at_least_700ms_of_continuous_locations():
    mid = replace(BASE, ms=350, xy=(0.135, 0.1))
    final = replace(BASE, ms=700, xy=(0.17, 0.1))
    assert example(BASE, mid, replace(final, ms=699))["displacement_per_s"] is None
    assert example(BASE, mid, final)["displacement_per_s"] == pytest.approx(0.1)
    assert example(BASE, replace(mid, xy=None), final)["displacement_per_s"] is None
    assert example(BASE, mid, replace(final, segment=2))["displacement_per_s"] is None
    assert example(BASE, mid, replace(final, xy=BASE.xy))["displacement_per_s"] == 0
