"""Continue the published full XGBoost model and its broadcast-excluded review copies."""

import hashlib
import json
import shutil

from actions_review import _publish, prepare_actions
from evaluate_pov import evaluate
from expand_rounds import DEST, bin_key, expand
from valorant_coach.pipeline import atomic, load
from valorant_coach.round_dataset import summarize
from valorant_coach.round_model import continue_trees, predict_saved, restore_holdout
from watch_training import BUNDLE, DB, POV, ROUNDS


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def expanded_rows(jobs, notify):
    """Use the existing pass if current. Resuming reuses validated per-round video caches."""
    base = load(POV / "training-examples.json")
    progress = load(DEST / "progress.json")
    if (
        digest(base) != progress["base_digest"]
        or digest(base) != load(POV / "report.json")["dataset_digest"]
    ):
        raise ValueError("Baseline changed. Recheck the source data before continuing.")
    from valorant_coach.probability import Sample, label_rounds

    required = {}
    for j in jobs:
        k = j["id"]
        cache = load(ROUNDS / (k + ".samples.json"))
        for r in label_rounds(k, [Sample(**s) for s in cache["samples"]]):
            required[f"{k}-{r.map_name}-{r.number}"] = cache["stamp"]
    completed = load(DEST / "rounds.json") if (DEST / "rounds.json").exists() else {}
    if progress["status"] != "complete" or set(completed) != set(required):
        expand(jobs, 4, None, notify=notify)
        progress = load(DEST / "progress.json")
        completed = load(DEST / "rounds.json")
    if progress["status"] != "complete" or set(completed) != set(required):
        raise ValueError("Incomplete round expansion")
    rows = load(DEST / "observations.json")
    index = {bin_key(r): r for r in rows}
    if (
        len(rows) != progress["total_rows"]
        or len(index) != len(rows)
        or any(index.get(bin_key(r)) != r for r in base)
    ):
        raise ValueError("Original observations or unique time bins failed validation")
    if {r["source"] for r in rows} != {j["id"] for j in jobs}:
        raise ValueError("Need usable expanded observations for every broadcast")
    return base, rows


def advance(parent, target, rows, steps):
    """Keep the two comparison models fixed. Only the full booster grows."""
    target.mkdir(parents=True, exist_ok=True)
    for name in ("model.json", "basic-xgboost.json"):
        shutil.copyfile(parent / name, target / name)
    if not steps:
        shutil.copyfile(parent / "xgboost.json", target / "xgboost.json")
        return None
    return continue_trees(rows, parent / "xgboost.json", target / "xgboost.json", steps)


def build_checkpoint(parent, target, base, rows):
    previous = load(parent / "report.json")
    old = set(previous["sources"])
    sources = sorted({r["source"] for r in rows})
    if not old <= set(sources):
        raise ValueError("Refusing to remove broadcasts from a continuation")
    first = not previous.get("continued")
    steps = 5 if first else 1
    tree = advance(parent, target, rows, steps)
    predictions = []
    folds = []
    for key in sources:
        training = [r for r in rows if r["source"] != key]
        test = [r for r in rows if r["source"] == key]
        if key not in old:
            # The earlier production model has never seen this recording.
            origin = parent
        else:
            origin = parent / key
            if first:
                origin = target / "initial" / key
                restore_holdout([r for r in base if r["source"] != key], origin)
        advance(origin, target / key, training, steps if key in old else 0)
        values = predict_saved(target / key, [r["features"] for r in test])
        for row, value in zip(test, values, strict=True):
            value.pop("terms")
            predictions.append(
                dict(
                    source=key,
                    round_id=row["round_id"],
                    segment=row["segment"],
                    ms=row["ms"],
                    attacking=row["features"]["attacking"],
                    features=row["features"],
                    **value,
                )
            )
        folds.append(
            dict(
                held_out=key,
                train_rounds=len({r["round_id"] for r in training}),
                rounds=len({r["round_id"] for r in test}),
                examples=len(test),
            )
        )
    evaluation = evaluate(rows, predictions)
    for fold in folds:
        split = evaluation["by_source"][fold["held_out"]]
        fold["brier"] = {k: v["brier"] for k, v in split["models"].items()}
    scores = {k: v["brier"] for k, v in evaluation["overall"]["models"].items()}
    ids = sorted({r["round_id"] for r in rows})
    report = dict(
        model="xgboost",
        continued=True,
        reader=previous["reader"],
        rounds=len(ids),
        examples=len(rows),
        sources=sources,
        folds=folds,
        training_round_ids=ids,
        brier=dict(xgboost=scores["xgboost"], logistic=scores["logistic"], constant=0.25),
        basic_brier=dict(xgboost=scores["basic"]),
        by_state=evaluation["by_state"],
        coverage=summarize(rows)["coverage"],
        dataset_digest=digest(rows),
        parent_digest=previous["dataset_digest"],
        **tree,
    )
    atomic(target / "evaluation.json", evaluation)
    atomic(target / "report.json", report)
    return report


def refresh_personal(target, report):
    path = DB.parent / "roundview-personal" / "playlist.json"
    if not path.exists():
        return
    queue = load(path)
    if queue["report"].get("dataset_digest") == report["dataset_digest"]:
        return
    if any(item["source"] in report["sources"] for item in queue["items"]):
        raise ValueError("Personal clip cannot be training footage")
    points = [p for item in queue["items"] for p in item["points"]]
    scores = predict_saved(target, [p["features"] for p in points])
    for p, score in zip(points, scores, strict=True):
        p.update(score)
    # Avoid mutating the previous queue captured by _publish.
    _publish(path, queue["items"], dict(report, player_pov=True))


def current():
    pointer = DEST / "current.json"
    if not pointer.is_file():
        return POV
    return DEST / "checkpoints" / load(pointer)["dataset_digest"]


def publish(monitor, jobs, config):
    """Caller holds the watcher and expansion locks."""
    parent = current()
    previous = load(parent / "report.json")
    ids = {j["id"] for j in jobs}
    if not set(previous["sources"]) <= ids:
        return
    stamps = {k: load(ROUNDS / (k + ".samples.json"))["stamp"] for k in ids}
    if any(stamps.get(k) != v for k, v in previous.get("source_stamps", {}).items()):
        raise ValueError("An already trained source changed. Check the source before continuing.")
    if previous.get("continued") and ids == set(previous["sources"]):
        monitor.latest = previous
        return

    def show(s):
        monitor.emit(f"Full rounds {s['processed']}/{s['queued']} · {s['total_rows']} observations")

    base, rows = expanded_rows(jobs, show)
    version = digest(rows)
    target = DEST / "checkpoints" / version
    if version == previous["dataset_digest"]:
        return
    if (target / "report.json").exists():
        report = load(target / "report.json")
        if report["parent_digest"] != previous["dataset_digest"]:
            raise ValueError("Mismatched parent checkpoint")
    else:
        monitor.emit(f"Continuing XGBoost · {len(rows)} observations")
        report = build_checkpoint(parent, target, base, rows)
    report["source_stamps"] = stamps
    atomic(target / "report.json", report)
    monitor.emit("Updating player clips")
    if not prepare_actions(DB, BUNDLE, jobs, config=config, examples=rows, checkpoint=target):
        raise ValueError("Could not publish expanded review")
    refresh_personal(target, report)
    atomic(DEST / "current.json", dict(dataset_digest=version))
    monitor.latest = report
    monitor.emit("Updated tournament and personal clips")
