"""Synthetic player visibility checks through the label boundary."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from valorant_coach.action_log import areas, describe
from valorant_coach.clip_events import Snapshot
from valorant_coach.probability import Round, State
from valorant_coach.round_dataset import examples

ZONE = {"A": [[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]]}
CONFIG = {"sites": ["A"], "utility": {"Omen": {"smoke": ["Smoke"]}}}


def snap(**kwargs):
    row = Snapshot(
        1000,
        "attack Omen",
        "Map",
        "clock",
        health=92,
        xy=(0.1, 0.1),
        teammate_xy=((0.2, 0.1), (0.6, 0.6)),
        teammates_alive=4,
        enemies_alive=4,
        score=[1, 2],
        charges={"Smoke": None},
        clock=30,
        sampled_ms={"map": 1000, "hud": 1000},
    )
    return replace(row, **kwargs)


def audit(rows):
    return describe(rows, {"Map": ZONE}, CONFIG)


def test_invisible_banner_and_unknown_utility():
    report = audit(
        [
            snap(progress="defuse", personal=True, full=True),
            None,
            snap(progress="plant", personal=False),
        ]
    )
    for obs in report["observations"]:
        assert obs["personal_interaction"] is None
        assert not {"full", "enemy_xy", "defused", "won"} & obs.keys()
    assert report["features"][0]["utility"] == {"smoke": None}
    assert audit([snap(charges={"Smoke": 0})])["features"][0]["utility"] == {"smoke": 0}


def test_permutation_and_lower_bounds():
    r = snap()
    a, b = [audit([s])["features"][0] for s in (r, replace(r, teammate_xy=r.teammate_xy[::-1]))]
    assert a == b
    assert a["located_friendly_counts"] == {"A": 2}
    assert a["located_friendlies"] == 3 and a["unresolved_teammates"] == 2
    assert a["median_nearest_friendly"] == pytest.approx(0.1)
    assert a["pov_nearest_site"] > 0
    missing = audit([snap(xy=None, teammate_xy=None)])["features"][0]
    assert missing["located_friendly_counts"] is None and missing["pov_nearest_site"] is None


def test_geometry_calibration_must_match():
    refs = {"Map": SimpleNamespace(key="v1")}
    assert areas({"v2": ZONE}, refs) == {}
    assert areas({"v1": ZONE}, refs) == {"Map": ZONE}
    with pytest.raises(ValueError):
        areas({"v1": {"A": [[0, 0], [1, 2]]}}, refs)


def test_only_confirmed_observations_and_labels_after_inputs():
    index = dict(round_id="S-Map-4", source="S")
    result = Round("S", "Map", 4, (1, 2), (2, 2), 2600, True, (State(1000, 5, 4, "clock", 30),))

    def get(row, label=result):
        return list(examples(index, audit([row]), label))

    original = get(snap())[0]
    flipped = get(snap(), replace(result, attack_won=False, after=(1, 3)))[0]
    assert original["won"] and not flipped["won"]
    assert original["features"] == flipped["features"]
    assert (
        not {"ms", "own_xy", "teammate_xy", "source", "score", "won"} & original["features"].keys()
    )
    assert not get(snap(score=[2, 2]))
    assert not get(snap(enemies_alive=2))
    assert not get(snap(), replace(result, outcome_ms=1000))
    assert not get(snap(), replace(result, states=(State(1100, 5, 4, "clock", 30),)))
    assert not get(snap(clock=None))
    assert not get(snap(sampled_ms={"map": 800}))
    assert not get(snap(actor="defense Omen", teammates_alive=3, enemies_alive=5))[0]["won"]


def test_review_roster_requires_independent_reads_and_resets():
    from actions_review import timeline

    r = snap()

    def tick(ms, segment):
        return replace(r, ms=ms, segment=segment, sampled_ms={"map": ms, "hud": ms})

    rows = [r, tick(1200, 0), tick(1300, 1), tick(1500, 1)]
    points = timeline(audit(rows), [1, 2])
    assert [p["ms"] for p in points] == [1200, 1500]
    assert points[0]["until"] == 1300
    assert not timeline(audit(rows), [1, 3])
    assert not timeline(audit([r, tick(1900, 0)]), [1, 2])


def test_watch_extracts_before_fitting_only_ready_sources(monkeypatch):
    from pathlib import Path

    from valorant_coach import action_batch, pipeline, round_dataset

    jobs = [dict(id="one"), dict(id="two")]
    calls = []

    def fake_ingest(*args, ready, watch):
        assert watch
        for values in (
            ["added 2 rounds", "waiting for download"],
            ["cached 2 rounds", "scanning"],
            ["cached 2 rounds", "added 1 rounds"],
        ):
            status = {"sources": dict(zip(["one", "two"], values, strict=True))}
            ready(jobs, status)
        ready(jobs, status)
        return status

    monkeypatch.setattr(pipeline, "ingest", fake_ingest)
    monkeypatch.setattr(round_dataset, "load", lambda path: {})
    monkeypatch.setattr(
        action_batch, "collect", lambda db, subset, *a: calls.append(["collect", subset])
    )
    monkeypatch.setattr(
        round_dataset,
        "build_examples",
        lambda db, subset, *a: [dict(source=s["id"], round_id=1, features={}) for s in subset],
    )

    def fit(db, rows):
        calls.append(["fit", len(rows)])
        return dict(brier={})

    monkeypatch.setattr(round_dataset, "fit_model", fit)
    round_dataset.watch(Path("fake"), None, None, None, None, None)
    assert calls == [["collect", jobs[:1]], ["collect", jobs[1:]], ["fit", 2]]
