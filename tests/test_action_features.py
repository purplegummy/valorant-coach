"""Synthetic point-in-time snapshots, independent of VODs and model artifacts."""

from dataclasses import replace

import pytest

from valorant_coach.action_features import derive_features
from valorant_coach.clip_events import Snapshot, events

ROW = Snapshot(0, "attack Omen", "Lotus", "clock")
FEED = ("defense Fade", "attack Chamber")


def row(ms, **fields):
    return replace(ROW, ms=ms, **fields)


def test_known_partial_team_and_utility():
    state = row(
        90,
        xy=(0, 0),
        teammate_xy=((0.3, 0), (0, 0.4)),
        teammates_alive=3,
        enemies_alive=5,
        charges={"first": 2, "second": 0, "third": None},
    )
    f = derive_features([state], [])[0]
    assert f["alive_advantage"] == -1
    assert (f["visible_teammates"], f["unresolved_teammates"]) == (2, 1)
    assert f["nearest_teammate_distance"] == pytest.approx(0.3)
    assert f["team_spread"] == pytest.approx(0.4)
    assert (f["ready_abilities"], f["unknown_abilities"]) == (1, 1)


def test_missing_unknown_and_zero_are_distinct():
    missing, empty, unreadable, conflict = derive_features(
        [
            row(0),
            row(50, teammate_xy=(), teammates_alive=0, enemies_alive=1, charges={"A": 0}),
            row(100, charges={"B": None}),
            row(150, teammate_xy=((0.1, 0.1),), teammates_alive=0),
        ],
        [],
    )
    assert all(
        value is None for key, value in missing.items() if key not in ("ms", "feed_window_ms")
    )
    assert (
        empty["visible_teammates"] == empty["unresolved_teammates"] == empty["alive_advantage"] == 0
    )
    assert empty["nearest_teammate_distance"] is empty["team_spread"] is None
    assert empty["ready_abilities"] == empty["unknown_abilities"] == 0
    assert unreadable["ready_abilities"] is None and unreadable["unknown_abilities"] == 1
    assert conflict["visible_teammates"] is conflict["unresolved_teammates"] is None


def test_movement_uses_fresh_samples_including_exactly_one_second():
    rows = [row(t, xy=(t / 10000, 0), sampled_ms={"map": t}) for t in range(0, 1201, 200)]
    rows.insert(2, row(250, xy=(0.9, 0.9), sampled_ms={"map": 200}))
    features = derive_features(rows, [])
    assert features[2]["movement_ms"] == 200
    assert features[2]["displacement"] == pytest.approx(0.02)
    for f in features[-2:]:
        assert f["movement_ms"] == 1000 and f["displacement"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    "change",
    [
        {"segment": 1},
        {"actor": "attack Raze"},
        {"map_name": "Split"},
        {"score": [2, 3]},
        {"clock": 90},
        {"xy": None},
        {"xy": (0.9, 0.9)},
        {"sampled_ms": {"map": 900}},
    ],
)
def test_broken_or_unreliable_track_never_implies_movement(change):
    first = row(0, xy=(0.1, 0.1), score=[2, 2], clock=80)
    last = replace(first, ms=200, **change)
    assert derive_features([first, last], [])[1]["movement_ms"] is None


def test_first_feed_is_baseline_second_read_confirms_new_player_deaths():
    seen = ("attack Omen", "defense Fade")
    other = ("attack Yoru", "defense Viper")
    pairs = (seen, FEED, other, other, ("attack Omen", "attack Raze"), ("bad", "defense Omen"))
    records = derive_features(
        [
            row(0, feed=(seen,)),
            row(200, feed=pairs),
            row(260, feed=pairs, sampled_ms={"evidence": 200}),
            row(400, feed=pairs),
            row(600),
            row(800, feed=pairs),
            row(1000, feed=pairs),
        ],
        [],
    )
    assert records[0]["attack_losses_5s"] is None
    assert records[2]["attack_losses_5s"] == records[2]["defense_losses_5s"] == 0
    assert records[2]["since_death_ms"] is None
    assert records[3]["since_death_ms"] == 0
    assert records[-1]["attack_losses_5s"] == records[-1]["defense_losses_5s"] == 1
    assert records[-1]["since_death_ms"] == 600


def test_feed_confirmation_window_boundary_gap_and_camera_switch():
    rows = [row(t, feed=(FEED,) if t else ()) for t in range(0, 5601, 200)]
    rows.extend([row(6200, feed=(FEED,)), row(6400, actor="defense Fade", feed=(FEED,))])
    records = derive_features(rows, [])
    assert records[-4]["feed_window_ms"] == records[-4]["since_death_ms"] == 5000
    assert records[-4]["attack_losses_5s"] == 1
    assert records[-3]["attack_losses_5s"] == 0 and records[-3]["since_death_ms"] is None
    for f in records[-2:]:
        assert f["attack_losses_5s"] is None


def test_no_future_events_and_personal_damage_resets():
    rows = [
        row(i * 100, health=h, xy=(0.01 * i, 0), feed=(FEED,) if i else ())
        for i, h in enumerate([100, 100, 80, 80, 80])
    ]
    actions = events(rows)
    result = derive_features(rows, actions)
    assert [r["since_damage_ms"] for r in result] == [None, None, None, 0, 100]
    for end in range(1, len(rows)):
        assert derive_features(rows[:end], events(rows[:end])) == result[:end]
        assert derive_features(rows[:end], actions) == result[:end]
    for boundary in [
        [None, row(500)],
        [row(500, actor="defense Omen")],
        [row(500, segment=1)],
        [row(500, map_name="Haven")],
        [row(1600)],
    ]:
        last = derive_features(rows + boundary, actions)[-1]
        assert last["since_damage_ms"] is last["since_death_ms"] is last["movement_ms"] is None
    wrong = [dict(a, player="defense Omen") for a in actions]
    assert derive_features(rows, wrong)[-1]["since_damage_ms"] is None


def test_stale_sensor_values_are_unknown():
    rows = [
        row(0, xy=(0, 0), teammates_alive=2, enemies_alive=1, charges={"S": 1}),
        row(501, sampled_ms={"map": 0, "hud": 0, "evidence": 0}),
    ]
    last = derive_features(rows, [])[-1]
    assert last["ready_abilities"] is last["alive_advantage"] is last["feed_window_ms"] is None
