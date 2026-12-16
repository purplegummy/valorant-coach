"""Synthetic POV traces test evaluation boundaries, never gameplay effectiveness."""

import json
from math import exp
from statistics import mean

import pytest

from valorant_coach.round_dataset import fit_model
from valorant_coach.round_model import RoundModel, predict_holdout, train


def example(source, number, won, **features):
    return {
        "source": source,
        "round_id": str(number),
        "won": won,
        "features": {"attacking": 1.0, **features},
    }


def fixture():
    # Interleave both broadcasts, reusing local round numbers.
    return [
        example(
            source,
            i,
            i % 2 == 0,
            alive_advantage=1 if i % 2 == 0 else -1,
            nearest=0.4 if i % 3 else None,
        )
        for i in range(16)
        for source in ("a", "b")
    ]


def test_holdout_preserves_input_order_and_uses_only_training_broadcast():
    pytest.importorskip("xgboost")
    rows = fixture()
    model, report, predictions = train(rows)
    assert report["model"] == "logistic"
    assert report["sources"] == ["a", "b"] and report["rounds"] == 32
    assert report["features"] == list(model.names)
    assert report["brier"]["constant"] == 0.25
    assert [fold["held_out"] for fold in report["folds"]] == ["a", "b"]
    for fold in report["folds"]:
        assert fold["rounds"] == fold["train_rounds"] == 16
    assert all((p > 0.5) == r["won"] for r, p in zip(rows, predictions, strict=True))
    assert len(report["xgb_predictions"]) == len(rows)
    json.dumps(report, allow_nan=False)
    # Flip all A labels and add an extreme A-only predictor on other A frames.
    # Neither can affect either A predictor at the unchanged first feature vector.
    for i, row in enumerate(rows):
        if row["source"] == "a":
            row["won"] = not row["won"]
            if i:
                row["features"].update(alive_advantage=100, source_specific=99)
    _, other, pred2 = train(rows)
    assert pred2[0] == predictions[0]
    assert other["xgb_predictions"][0] == report["xgb_predictions"][0]
    assert other["attributions"][0] == report["attributions"][0]


def test_log_odds_terms_recover_each_held_out_probability():
    pytest.importorskip("xgboost")
    rows = fixture()
    for row in rows:
        row["features"]["armor"] = None if row["won"] else 0
    _, report, predictions = train(rows)
    for model, probs in (("logistic", predictions), ("xgboost", report["xgb_predictions"])):
        for attr, prob in zip(report["attributions"], probs, strict=True):
            terms = attr[model]
            assert set(terms) == set(report["features"]) | {"bias"}
            assert 1 / (1 + exp(-sum(terms.values()))) == pytest.approx(prob, abs=1e-6)
    assert report["attributions"][0]["logistic"]["armor"] > 0


def test_round_weights_and_side_changes():
    pytest.importorskip("xgboost")
    rows = [
        example("a", 1, True, spread=0.0),
        example("a", 1, False, attacking=0.0, spread=0.6),
        example("a", 2, False, spread=0.3),
        example("b", 1, False, spread=0.6),
    ]
    model, report, predictions = train(rows)
    assert report["rounds"] == 3
    assert model.center[model.names.index("spread")] == pytest.approx(0.4)
    for key, values in (("logistic", predictions), ("xgboost", report["xgb_predictions"])):
        errors = [(r["won"] - p) ** 2 for r, p in zip(rows, values, strict=True)]
        assert report["brier"][key] == pytest.approx(mean([mean(errors[:2]), *errors[2:]]))
        assert report["folds"][0]["brier"][key] == pytest.approx(
            mean([mean(errors[:2]), errors[2]])
        )
    _, _, repeated = train(rows + rows[:2] * 3)
    assert repeated[:4] == pytest.approx(predictions)


def test_missing_indicators_and_json_round_trip(tmp_path):
    pytest.importorskip("xgboost")
    rows = [
        example(source, i, i % 2 == 0, armor=0 if i % 2 == 0 else None, unobserved=None)
        for i in range(10)
        for source in ("a", "b")
    ]
    model, _, _ = train(rows)
    assert "unobserved" not in model.names
    features = [{"attacking": 1, "armor": 0}, {"attacking": 1, "armor": None}, {"attacking": 1}]
    path = tmp_path / "model.json"
    model.save(path)
    loaded = RoundModel.load(path)
    known, missing, absent = loaded.predict(features)
    assert known > missing == absent
    assert loaded.predict(features) == model.predict(features)
    assert loaded.predict([]) == []
    params = json.loads(path.read_text(encoding="utf-8"))
    params["scale"][0] = 0
    path.write_text(json.dumps(params), encoding="utf-8")
    with pytest.raises(ValueError, match="parameters"):
        RoundModel.load(path)


@pytest.mark.parametrize("name", ["source", "round_id", "ms", "timestamp_ms", "won", "outcome"])
def test_rejects_metadata_inside_features(name):
    rows = fixture()
    rows[0]["features"][name] = 1
    with pytest.raises(ValueError, match="Exclude"):
        train(rows)


def test_rejects_invalid_targets_and_insufficient_data():
    rows = fixture()
    with pytest.raises(ValueError, match="two broadcasts"):
        train(rows[::2])
    with pytest.raises(ValueError, match="Conflicting"):
        train(rows + [example("a", 0, True, attacking=0)])
    with pytest.raises(ValueError, match="finite"):
        train(rows + [example("a", 17, True, health=float("nan"))])
    with pytest.raises(ValueError, match="boolean"):
        train(rows + [example("a", 17, 1)])


def test_replay_matches_saved_holdout_and_is_prefix_invariant(tmp_path):
    pytest.importorskip("xgboost")
    rows = fixture()
    for i, row in enumerate(rows):
        row.update(ms=i * 1000, segment=1)
        row["features"].update(planted=int(i % 3 == 0), health=100 if i % 4 == 0 else None)
    fit_model(tmp_path / "fixture", rows)
    path = tmp_path / "fixture.pov" / "predictions.json"
    saved = [r for r in json.loads(path.read_text(encoding="utf-8")) if r["source"] == "a"]
    queries = [r["features"] for r in saved]
    replay = predict_holdout(rows, "a", queries)
    for row, original in zip(replay, saved, strict=True):
        assert set(row) == {"logistic", "xgboost", "basic", "terms"}
        assert row == {key: original[key] for key in row}
        assert set(row["terms"]["basic"]) == {"bias", "attacking", "planted", "alive_advantage"}
    for length in (1, 7):
        assert predict_holdout(rows, "a", queries[:length]) == replay[:length]
    # A change solely in other game-state evidence cannot affect the basic model.
    altered = dict(queries[0], health=None, nearest=0.9)
    other = predict_holdout(rows, "a", [altered])[0]
    assert other["basic"] == replay[0]["basic"]
    assert other["terms"]["basic"] == replay[0]["terms"]["basic"]
    # Neither labels nor feature coverage on the omitted broadcast enter fitting.
    for row in rows:
        if row["source"] == "a":
            row["won"] = not row["won"]
            row["features"]["held_only"] = 15
    assert predict_holdout(rows, "a", queries) == replay


def test_replay_rejects_unknown_broadcast_and_labels_in_queries():
    rows = fixture()
    assert predict_holdout(rows, "a", []) == []
    with pytest.raises(ValueError, match="Unknown held-out"):
        predict_holdout(rows, "typo", [{"attacking": 1}])
    with pytest.raises(ValueError, match="Exclude"):
        predict_holdout(rows, "a", [{"attacking": 1, "won": False}])
