"""Synthetic traces of switching broadcast POVs, no media or model dependencies."""

from dataclasses import replace

import pytest

from valorant_coach.clip_events import Snapshot, events

POV = "attack Omen"
MATE = "attack Viper"
FOE = "defense Omen"
BASE = Snapshot(0, POV, "Example", "clock")
REGIONS = {
    "Example": {
        "west": [(0, 0), (0.5, 0), (0.5, 1), (0, 1)],
        "east": [(0.5, 0), (1, 0), (1, 1), (0.5, 1)],
    },
}


def ticks(*rows, step=200):
    return [replace(row, ms=i * step) if row else None for i, row in enumerate(rows)]


def kinds(rows, **kwargs):
    return [e["type"] for e in events(rows, **kwargs)]


def test_personal_hud_changes_keep_evidence_and_ignore_gain():
    old = replace(BASE, health=100, armor=50, charges={"Smoke": 2, "Slow": None})
    new = replace(old, health=80, armor=10, charges={"Smoke": 1, "Slow": 0})
    ability, damage = events(ticks(old, old, new, new, old, old))
    assert ability == {
        "ms": 600,
        "previous_ms": 200,
        "player": POV,
        "type": "ability_use",
        "evidence": {"slot": "Smoke", "charges": [2, 1]},
        "origin": "heuristic",
        "map_name": "Example",
        "segment": 0,
        "scope": "player",
    }
    assert damage["type"] == "damage_taken"
    assert damage["evidence"] == {"health": [100, 80], "armor": [50, 10]}
    assert not events(ticks(old, old, new, old, old))
    assert not events(ticks(old, old, BASE, new, new))


@pytest.mark.parametrize(
    "change",
    [
        {"actor": FOE},
        {"segment": 1},
        {"map_name": "Different"},
        {"score": [2, 1]},
        {"clock": 93},
        {"phase": "clock"},
    ],
)
def test_no_hud_inference_across_switch_or_round_reset(change):
    old = replace(BASE, phase="planted", score=[1, 1], clock=15, health=100)
    new = replace(old, health=30, **change)
    assert not events(ticks(old, old, new, new))


def test_held_samples_do_not_count_twice_and_missing_evidence_resets():
    old = replace(BASE, health=100)
    new = replace(BASE, health=40, feed=((POV, FOE),))
    rows = ticks(old, old, new, new, new, step=100)
    stamps = [0, 100, 200, 200, 300]
    rows = [
        replace(r, sampled_ms={"hud": t, "evidence": t}) for r, t in zip(rows, stamps, strict=True)
    ]
    assert not events(rows)
    rows[-1] = replace(rows[-1], sampled_ms={"hud": 400, "evidence": 400})
    assert kinds(rows) == ["damage_taken", "kill"]
    assert not events(ticks(old, old, new, None, new, new))
    assert not events(ticks(old, old, new, new, step=501))
    assert not events(ticks(old, old, new, new, step=1100))


def test_trade_is_pov_specific_and_timed_from_first_seen_feed():
    lost = replace(BASE, feed=((FOE, MATE),))
    kill = replace(BASE, feed=((POV, FOE), (FOE, MATE)))
    rows = ticks(BASE, lost, lost, kill, kill, kill, BASE, kill, kill)
    assert kinds(rows, trade_ms=400) == ["kill", "trade"]
    assert kinds(rows, trade_ms=399) == ["kill"]
    assert events(rows)[1]["evidence"]["teammate"] == MATE
    assert kinds(ticks(lost, lost, BASE, kill, kill)) == ["kill"]
    assert kinds(ticks(BASE, lost, BASE, kill, kill)) == ["kill"]
    assert kinds(ticks(BASE, lost, lost, None, BASE, kill, kill)) == ["kill"]
    assert not events(ticks(BASE, lost, lost, replace(kill, segment=2), replace(kill, segment=2)))


def test_feed_requires_two_reads_and_a_new_opposing_pair():
    dead = replace(BASE, feed=((FOE, POV),))
    assert kinds(ticks(BASE, dead, dead)) == ["death"]
    assert not events(ticks(dead, dead, dead))
    assert not events(ticks(BASE, dead, BASE))
    other = replace(BASE, feed=((POV, MATE), (FOE, MATE)))
    assert not events(ticks(BASE, other, other))
    assert not events(ticks(BASE, replace(BASE, enemies_alive=4), replace(BASE, enemies_alive=3)))


def test_personal_plant_requires_matching_actor_phase_and_corroboration():
    plant = replace(BASE, progress="plant", personal=True)
    full = replace(plant, full=True)
    planted = replace(BASE, phase="planted")
    assert kinds(ticks(plant, full)) == ["plant_attempt"]
    rows = ticks(plant, full, planted, planted)
    assert kinds(rows) == ["plant_attempt", "plant"]
    assert all(e["scope"] == "player" and e["player"] == POV for e in events(rows))
    assert events(ticks(plant, plant, planted, planted))[-1]["scope"] == "team"
    assert not events(ticks(plant, BASE, planted, BASE))
    for change in ({"personal": False}, {"actor": FOE}):
        result = events([replace(r, **change) for r in rows])
        assert len(result) == 1 and result[0]["type"] == "plant"
        assert result[0]["scope"] == "team" and result[0]["player"] is None


def test_defuse_requires_public_confirmation_beyond_progress():
    attempt = replace(BASE, actor=FOE, phase="planted", progress="defuse", personal=True)
    full = replace(attempt, full=True)
    done = replace(full, defused=True, personal=False, progress=None)
    assert kinds(ticks(attempt, full, full)) == ["defuse_attempt"]
    assert kinds(ticks(attempt, full, done, done)) == ["defuse_attempt", "defuse"]
    assert events(ticks(attempt, full, done))[-1]["scope"] == "player"
    hidden = replace(full, personal=False)
    assert not events(ticks(hidden, hidden))
    assert events(ticks(hidden, hidden, done))[0]["scope"] == "team"


def test_zone_hysteresis_and_unknown_positions():
    west = replace(BASE, xy=(0.48, 0.5))
    east = replace(BASE, xy=(0.52, 0.5))
    rows = ticks(west, west, east, west, east, east)
    assert kinds(rows, regions=REGIONS) == ["zone_exit", "zone_entry"]
    assert events(rows, REGIONS)[0]["previous_ms"] == 600
    assert not events(rows, {"Other": REGIONS["Example"]})
    assert not events(ticks(west, west, BASE, east, east), REGIONS)
    assert not events(ticks(west, west, replace(east, xy=(0.8, 0.5)), east, east), REGIONS)
    assert not events(
        rows, {"Example": {**REGIONS["Example"], "overlap": REGIONS["Example"]["east"]}}
    )


def test_shooting_is_only_a_candidate_quiet_movement_needs_continuity():
    a, b, c = [replace(BASE, ammo=n, xy=(0.5, 0.5)) for n in (25, 24, 23)]
    moved = replace(c, xy=(0.53, 0.5))
    rows = ticks(a, b, c, c, c, c, moved, moved, moved)
    assert kinds(rows) == ["fight_candidate", "possible_disengagement"]
    assert events(rows)[0]["evidence"]["enemy_visible"] is None
    assert kinds(rows[:-1]) == ["fight_candidate"]
    assert kinds(ticks(a, b, c, *[c] * 6)) == ["fight_candidate"]
    assert kinds(ticks(a, b, c, c, BASE, c, moved, moved, moved)) == ["fight_candidate"]
    assert not events(ticks(a, b, b, b, c))
    assert not events(ticks(a, b, replace(c, actor=FOE)))
    assert not events(ticks(a, b, None, c))


def test_possible_disengagement_abstains_on_missing_jump_or_stale_locations():
    a, b, c = [replace(BASE, ammo=n, xy=(0.5, 0.5)) for n in (25, 24, 23)]
    moved = replace(c, xy=(0.53, 0.5))
    for xy in (None, (0.7, 0.5)):
        rows = ticks(a, b, c, c, replace(c, xy=xy), c, moved, moved, moved)
        assert kinds(rows) == ["fight_candidate"]
    stale = ticks(a, b, c, c, c, c, moved, moved, moved)
    assert kinds([replace(r, sampled_ms={"map": 0, "ammo": r.ms}) for r in stale]) == [
        "fight_candidate"
    ]


def test_same_agent_on_opposite_teams_does_not_link_across_a_switch():
    lost = replace(BASE, feed=((FOE, MATE),))
    kill = replace(BASE, feed=((POV, FOE),))
    rows = ticks(BASE, lost, lost, replace(BASE, actor=FOE), BASE, kill, kill)
    assert kinds(rows) == ["kill"]
    assert events(rows)[0]["evidence"]["victim"] == FOE


def test_held_evidence_does_not_confirm_progress_or_zone_changes():
    rows = ticks(
        replace(BASE, xy=(0.48, 0.5)),
        replace(BASE, xy=(0.48, 0.5)),
        replace(BASE, xy=(0.52, 0.5), progress="plant", personal=True),
        replace(BASE, xy=(0.52, 0.5), progress="plant", personal=True),
    )
    assert kinds(rows, regions=REGIONS) == ["plant_attempt", "zone_exit", "zone_entry"]
    held = replace(rows[-1], sampled_ms={"map": 400, "evidence": 400})
    assert not events([*rows[:-1], held], REGIONS)
