"""Describe saved holdout predictions without fitting models or editing the dataset."""

import argparse
import json
from collections import Counter
from pathlib import Path

from valorant_coach.pipeline import load, load_hud
from valorant_coach.round_dataset import build_examples

MODELS = ("basic", "logistic", "xgboost")
BINS = 5


def _index(rows):
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected observation records")
        key = tuple(row.get(k) for k in ("source", "round_id", "ms", "segment"))
        if not all(isinstance(s, str) and s for s in key[:2]) or not all(
            type(n) is int and n >= 0 for n in key[2:]
        ):
            raise ValueError("Expected source, round ID, timestamp and camera segment")
        if key in result:
            raise ValueError(f"Duplicate observation {key}")
        result[key] = row
    return result


def _summary(rows):
    # Keep each observation's original share of its round even when binning.
    counts = Counter(key for key, _, _ in rows)
    models = {}
    for model in MODELS:
        errors = 0.0
        buckets = [[] for _ in range(BINS)]
        for key, won, prediction in rows:
            p = prediction.get(model)
            if type(p) not in (int, float) or not 0 <= p <= 1:
                raise ValueError(f"Invalid {model} probability in {key}")
            weight = 1 / counts[key]
            errors += weight * (p - won) ** 2
            buckets[min(int(p * BINS), BINS - 1)].append((key, weight, p, won))
        calibration = []
        for i, bucket in enumerate(buckets):
            mass = sum(w for _, w, _, _ in bucket)
            calibration.append(
                dict(
                    low=i / BINS,
                    high=(i + 1) / BINS,
                    rounds=len({r[0] for r in bucket}),
                    observations=len(bucket),
                    predicted=sum(w * p for _, w, p, _ in bucket) / mass if mass else None,
                    observed=sum(w * y for _, w, _, y in bucket) / mass if mass else None,
                )
            )
        models[model] = dict(brier=errors / len(counts), calibration=calibration)
    return dict(rounds=len(counts), observations=len(rows), models=models)


def evaluate(examples, predictions):
    """Score each POV's own team. Match by observation identity, never array order."""
    actual, saved = _index(examples), _index(predictions)
    if not actual or actual.keys() != saved.keys():
        raise ValueError("Saved predictions and current observations do not match")
    rows = []
    winners = {}
    for key, example in actual.items():
        prediction = saved[key]
        features = example.get("features")
        if (
            not isinstance(features, dict)
            or features != prediction.get("features")
            or features.get("attacking") not in (0, 1)
            or prediction.get("attacking") != features["attacking"]
        ):
            raise ValueError(f"Stale input fields for {key}")
        won = example.get("won")
        attack_won = won == bool(features["attacking"])
        if type(won) is not bool or winners.setdefault(key[:2], attack_won) != attack_won:
            raise ValueError(f"Inconsistent outcome for {key}")
        rows.append((key[:2], won, prediction))
    sources = sorted({key[0] for key in actual})
    if len(sources) < 2:
        raise ValueError("Need at least two broadcasts for source holdout")
    # Reweight within each subset so a round contributes at most one vote per slice.
    conditions = {
        "five_v_five": lambda f: f.get("total_alive") == 10,
        "uneven": lambda f: bool(f.get("alive_advantage")),
        "preplant": lambda f: f.get("planted") == 0,
        "planted": lambda f: f.get("planted") == 1,
    }
    slices = {}
    for label, condition in conditions.items():
        subset = [row for row in rows if condition(row[2]["features"])]
        if subset:
            summary = _summary(subset)
            slices[label] = dict(
                rounds=summary["rounds"],
                brier={k: v["brier"] for k, v in summary["models"].items()},
            )
    return dict(
        by_state=slices,
        note=(
            "Descriptive held-out POV-team results. Each round has weight one, split across "
            "its observations. Bins include the lower bound and only the last includes 1. "
            "A round can appear in multiple bins. Sparse bins and these broadcasts alone "
            "cannot establish calibration on new footage."
        ),
        overall=_summary(rows),
        by_source={s: _summary([row for row in rows if row[0][0] == s]) for s in sources},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/real.sqlite"))
    parser.add_argument("--manifest", type=Path, default=Path("fixtures/tournaments.json"))
    parser.add_argument("--config", type=Path, default=Path("fixtures/action-hud.json"))
    parser.add_argument("--areas", type=Path, default=Path("fixtures/areas.json"))
    args = parser.parse_args(argv)
    try:
        expanded = args.db.with_name(args.db.name + ".expanded")
        if (expanded / "current.json").exists():
            import hashlib

            from valorant_coach.round_model import predict_saved

            key = load(expanded / "current.json")["dataset_digest"]
            checkpoint = expanded / "checkpoints" / key
            rows = load(expanded / "observations.json")
            if hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() != key:
                raise ValueError("Next extraction in progress. Recheck after publication.")
            predictions = []
            for source in load(checkpoint / "report.json")["sources"]:
                held = [r for r in rows if r["source"] == source]
                values = predict_saved(checkpoint / source, [r["features"] for r in held])
                for row, value in zip(held, values, strict=True):
                    value.pop("terms")
                    predictions.append(dict(row, attacking=row["features"]["attacking"], **value))
            print(json.dumps(evaluate(rows, predictions), indent=2, allow_nan=False))
            return
        directory = args.db.with_name(args.db.name + ".pov")
        report = load(directory / "report.json")
        by_id = {j["id"]: j for j in load(args.manifest)}
        jobs = [by_id[key] for key in report["sources"]]
        selected = set(report["training_round_ids"])
        rows = build_examples(args.db, jobs, load_hud(args.config), load(args.areas))
        examples = [r for r in rows if r["round_id"] in selected]
        path = directory / "predictions.json"
        print(json.dumps(evaluate(examples, load(path)), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
