"""Synthetic checks of the read-only holdout report."""

import json
from pathlib import Path

import pytest

import evaluate_pov


def traces():
    # A later camera shows the losing team of the same round.
    examples, saved = [], []
    for source, rid, ms, side, won, p in [
        ("A", "1", 100, 1, True, 0.2),
        ("A", "1", 200, 0, False, 1.0),
        ("A", "2", 100, 0, False, 0.3),
        ("B", "1", 100, 1, True, 0.0),
    ]:
        base = dict(
            source=source,
            round_id=rid,
            ms=ms,
            segment=ms // 100,
            features={"attacking": side, "armor": None},
        )
        examples.append(dict(base, won=won))
        saved.append(dict(base, attacking=side, basic=p, logistic=0.5, xgboost=float(won)))
    return examples, saved


def test_equal_round_brier_and_calibration_with_overlapping_rounds():
    examples, saved = traces()
    report = evaluate_pov.evaluate(examples, saved[::-1])
    overall = report["overall"]
    assert (overall["rounds"], overall["observations"]) == (3, 4)
    basic = overall["models"]["basic"]
    assert basic["brier"] == pytest.approx(((0.8**2 + 1) / 2 + 0.3**2 + 1) / 3)
    assert overall["models"]["logistic"]["brier"] == 0.25
    assert overall["models"]["xgboost"]["brier"] == 0
    assert report["by_source"]["B"]["models"]["basic"]["brier"] == 1
    assert report["by_source"]["A"]["rounds"] == 2
    bins = basic["calibration"]
    assert [b["rounds"] for b in bins] == [1, 2, 0, 0, 1]
    assert bins[1]["predicted"] == pytest.approx((0.2 / 2 + 0.3) / 1.5)
    assert bins[1]["observed"] == pytest.approx(1 / 3)
    assert bins[2]["predicted"] is bins[2]["observed"] is None
    assert bins[-1]["predicted"] == 1 and bins[-1]["observed"] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"source": "other"},
        {"round_id": "other"},
        {"ms": 99},
        {"segment": 9},
        {"attacking": 0},
        {"features": {"attacking": 1}},
        {"features": {"attacking": 1, "armor": 0}},
        {"basic": None},
        {"xgboost": 1.1},
        {"logistic": float("nan")},
    ],
)
def test_reject_changed_identities_inputs_and_invalid_probabilities(change):
    examples, saved = traces()
    saved[0].update(change)
    with pytest.raises(ValueError):
        evaluate_pov.evaluate(examples, saved)


def test_reject_missing_duplicate_and_contradictory_records():
    examples, saved = traces()
    for rows in (saved[:-1], saved + [saved[0]]):
        with pytest.raises(ValueError):
            evaluate_pov.evaluate(examples, rows)
    examples[1]["won"] = True
    with pytest.raises(ValueError, match="outcome"):
        evaluate_pov.evaluate(examples, saved)


def test_default_read_only_cli(monkeypatch, capsys):
    examples, saved = traces()
    reads = []

    def load(path):
        reads.append(path)
        return saved if path.name == "predictions.json" else {}

    def build(db, manifest, config, regions):
        assert db == Path("data/real.sqlite")
        assert manifest == Path("fixtures/tournaments.json")
        return examples

    monkeypatch.setattr(evaluate_pov, "load", load)
    monkeypatch.setattr(evaluate_pov, "build_examples", build)
    evaluate_pov.main([])
    assert reads[-1] == Path("data/real.sqlite.pov/predictions.json")
    assert json.loads(capsys.readouterr().out)["overall"]["rounds"] == 3
