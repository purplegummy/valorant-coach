"""Synthetic score clocks and independent source ingestion checks."""

from dataclasses import replace

import pytest

from valorant_coach.pipeline import load, predict, refresh
from valorant_coach.probability import (
    Sample,
    State,
    counts,
    estimate,
    evaluate_rounds,
    label_rounds,
)


def stream(score=(0, 0), following=(0, 1), attack=1, name="A"):
    return [
        Sample(t * 1000, name, score, "clock", 90 - t, attack, 5, 4, True) for t in range(8)
    ] + [Sample(t * 1000, name, following) for t in (10, 11)]


def test_holdout_and_one_vote_per_round():
    a = label_rounds("a", stream())
    b = label_rounds("b", stream(attack=0))
    assert a[0].attack_won and not b[0].attack_won
    assert len(a[0].states) == 7
    assert counts(a) == {"clock/+1": [1, 1]}
    assert estimate(counts(a), a[0].states[0])["attack_win"] == 0.6
    assert estimate(counts(a), State(0, 2, 2, "planted", None))["attack_win"] is None
    assert evaluate_rounds(a)["folds"] == []
    results = evaluate_rounds(a + b)
    assert results["unit"] == "broadcast"
    assert all(f["brier"] == pytest.approx(0.36) for f in results["folds"])
    assert evaluate_rounds(a + label_rounds("a", stream(name="B")))["unit"] == "source_map"


def test_abstain_on_bad_outcomes_or_hud():
    for new in ((0, 0), (1, 1), (2, 0)):
        assert not label_rounds("a", stream(following=new))
    rows = stream()
    assert not label_rounds("a", rows[:-1])
    assert not label_rounds("a", [replace(r, pov=False) for r in rows])
    assert not label_rounds("a", [replace(r, clock=10) for r in rows])
    assert not label_rounds("a", [replace(r, map_name="B") if r.ms >= 10000 else r for r in rows])
    assert not label_rounds("a", [replace(r, attack_column=0) if r.ms < 3000 else r for r in rows])
    assert not label_rounds(
        "a", [replace(r, ms=r.ms + 100000) if r.ms >= 10000 else r for r in rows]
    )
    rows[2] = replace(rows[2], attackers=1)
    assert not any(r.attackers == 1 for r in label_rounds("a", rows)[0].states)


def test_download_arrival_cache_restart_and_invalidations(tmp_path):
    jobs = [
        dict(
            id=name,
            tournament="synthetic",
            url="test/" + name,
            path=str(tmp_path / (name + ".mp4")),
            profile="example",
        )
        for name in ("a", "b")
    ]
    (tmp_path / "a.mp4").touch()
    (tmp_path / "b.mp4.part").touch()
    called = []

    def extract(job):
        called.append(job["id"])
        return stream()

    def run():
        return refresh(jobs, tmp_path, lambda j: 1, extract)

    assert run()["rounds"] == 1 and called == ["a"]
    assert predict(tmp_path, 5, 4, "clock")["rounds"] == 1
    (tmp_path / "b.mp4.part").rename(tmp_path / "b.mp4")
    assert run()["rounds"] == 2 and called == ["a", "b"]
    assert run()["rounds"] == 2 and called == ["a", "b"]
    (tmp_path / "a.mp4").write_bytes(b"changed")
    assert run()["rounds"] == 2 and called == ["a", "b", "a"]
    assert load(tmp_path / "model.json")["rounds"] == 2
    with pytest.raises(ValueError):
        refresh(jobs + jobs, tmp_path, lambda j: 1, extract)
    with pytest.raises(ValueError):
        predict(tmp_path, 7, 2, "clock")
    assert refresh(jobs, tmp_path, lambda j: 2, lambda j: [])["rounds"] == 0
