"""Render event excerpts using models fit without the entire replay broadcast."""

import hashlib
import json
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from valorant_coach.action_batch import READER_VERSION, restore, review_windows
from valorant_coach.action_log import areas, describe
from valorant_coach.pipeline import atomic, load, load_hud, validate_jobs
from valorant_coach.round_dataset import build_examples, inputs
from valorant_coach.round_model import predict_holdout
from valorant_coach.service import Coach
from valorant_coach.storage import SQLite
from valorant_coach.video import LocalMedia
from valorant_coach.vision import Vision


def timeline(data, score):
    """Require two new map samples before accepting a roster. Clear at any switch."""
    previous = None
    points = []
    for obs, summary in zip(data["observations"], data["features"], strict=True):
        ms = obs["ms"]
        if points and points[-1]["segment"] != obs["segment"]:
            points[-1]["until"] = min(points[-1]["until"], ms)
        if obs["sampled_ms"].get("map") != ms:
            continue
        x = inputs(obs, summary)
        if obs.get("roster_evidence") and points:
            points[-1]["until"] = min(ms, points[-1]["until"])
        if not x or (score is not None and obs["score_columns"] != score):
            previous = None
            continue
        identity = (
            obs["segment"],
            tuple(obs["score_columns"] or ()),
            obs["side"],
            obs["agent"],
            obs["phase"],
            x["alive_advantage"],
            x["total_alive"],
        )
        if previous and identity == previous[0] and 0 < ms - previous[1] <= 400:
            points.append(
                dict(
                    ms=ms,
                    segment=obs["segment"],
                    agent=obs["agent"],
                    side=obs["side"],
                    attacking=x["attacking"],
                    observation=obs,
                    features=x,
                    until=ms + 320,
                )
            )
        previous = (identity, ms)
    return points


def gap_reasons(observations, points, start, end):
    """Explain the actual scoring gate at each unsupported interval."""
    ticks = [o for o in observations if o["sampled_ms"].get("map") == o["ms"]]
    boundaries = {start, end}
    for o in ticks:
        boundaries.update((o["ms"], min(end, o["ms"] + 320)))
    for p in points:
        boundaries.update((p["ms"], p["until"]))
    times = sorted(boundaries)
    gaps = []
    for t, until in zip(times, times[1:], strict=False):
        if any(p["ms"] <= t < p["until"] for p in points):
            continue
        obs = next((o for o in reversed(ticks) if o["ms"] <= t < o["ms"] + 320), None)
        if not obs:
            reason = "Waiting for a clear player view and scoreboard."
        elif obs["enemies_alive"] == 0 and obs["phase"] == "planted":
            reason = "The last attacker is down. The model cannot time the defuse yet."
        elif obs["teammates_alive"] is None or obs["enemies_alive"] is None:
            reason = "Cannot confirm how many players are alive."
        elif obs["phase"] == "clock" and obs["clock_seconds"] is None:
            reason = "Round clock unreadable."
        elif obs["phase"] == "clock" and not 15 <= obs["clock_seconds"] <= 100:
            reason = "Clock outside the model’s 15–100 second training range."
        else:
            reason = "Waiting for a second matching player, side and roster reading."
        if gaps and gaps[-1]["until"] == t and gaps[-1]["reason"] == reason:
            gaps[-1]["until"] = until
        else:
            gaps.append(dict(ms=t, until=until, reason=reason))
    return gaps


def _training_rows(folder, report, examples):
    """Check that the review and the metrics use the same saved observations."""
    selected = set(report["training_round_ids"])
    rows = [r for r in examples if r["round_id"] in selected]
    saved = load(folder / "predictions.json")

    def observations(records):
        return {(r["source"], r["round_id"], r["segment"], r["ms"]): r["features"] for r in records}

    current = observations(rows)
    if (
        report.get("reader") != READER_VERSION
        or not len(rows) == len(current) == len(saved) == report["examples"]
        or {r["round_id"] for r in rows} != selected
        or current != observations(saved)
    ):
        raise ValueError(
            "Training observations changed. Run train-rounds before rebuilding review clips."
        )
    return rows


def _publish(path, items, report):
    """Keep distinct versions of matching clips, even at the same round count."""

    def revision(samples, metrics):
        payload = json.dumps([samples, metrics], sort_keys=True, allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    report = dict(report, revision=revision(items, report))
    history = []
    if path.exists():
        prior = load(path)
        previous = [dict(items=prior["items"], report=prior["report"]), *prior.get("history", [])]
        seen = {report["revision"]}
        selected = set(report["training_round_ids"])

        # A new HUD fingerprint changes filenames even for identical source intervals.
        def interval(item):
            return item["source"], item["start_ms"], item["end_ms"]

        clips = {interval(i): i["src"] for i in items}
        for entry in previous:
            old = entry["report"]
            if not all(interval(i) in clips for i in entry["items"]):
                continue
            changed = any(i["src"] != clips[interval(i)] for i in entry["items"])
            for i in entry["items"]:
                i["src"] = clips[interval(i)]
            old_ids = set(old.get("training_round_ids", []))
            if not old_ids or not set(old.get("sources", [])) <= set(report["sources"]):
                continue
            if "revision" not in old:
                old["revision"] = revision(entry["items"], old)
            if old["revision"] in seen:
                continue
            seen.add(old["revision"])
            old["old_hud"] = (
                changed
                or old.get("old_hud", False)
                or old.get("reader") != report["reader"]
                or (old_ids == selected and old.get("features") != report.get("features"))
            )
            history.append(entry)
            if len(history) == 6:
                break
    atomic(path, dict(items=items, report=report, history=history))


def _describe_window(saved, spec, regions, config):
    name = spec["map"]
    refs = {name: SimpleNamespace(key=saved["reference"])}
    rows = [
        restore(r) if r and r["map_name"] == name and r["score"] == saved["score"] else None
        for r in saved["rows"]
    ]
    return describe(rows, areas(regions, refs), config, saved["public"], saved.get("team_events"))


def _example_window(db, source, examples, regions, config):
    """Choose a readable action for display only, without consulting outcomes or predictions."""
    folder = db.with_name(db.name + ".actions")
    ids = {r["round_id"] for r in examples if r["source"] == source}
    best = None
    for rid in sorted(ids):
        log = load(folder / (rid + ".json"))
        index = log["index"]
        spec = dict(
            video=source,
            map=index["map"],
            round=index["number"],
            start_ms=index["start_ms"],
            end_ms=index["end_ms"],
        )
        saved = dict(log, **index)
        data = _describe_window(saved, spec, regions, config)
        points = timeline(data, index["score"])
        if not points or not data["events"]:
            continue
        actions = [
            e
            for e in data["events"]
            if e["type"] in ("kill", "death", "ability_use", "plant", "defuse")
            and points[0]["ms"] < e["ms"] < points[-1]["until"]
        ]
        rank = (bool(actions), len(points), len(actions))
        if best is None or rank > best[0]:
            best = (rank, spec, saved)
    return best[1:] if best else None


def prepare_actions(
    db, bundle, manifest, *, config=None, regions=None, examples=None, checkpoint=None
):
    """Publish configured clips. Every ready broadcast contributes to the training pool."""
    fixtures = Path(__file__).resolve().parent / "fixtures"
    jobs = manifest if isinstance(manifest, list) else load(manifest)
    validate_jobs(jobs)
    folder = checkpoint or db.with_name(db.name + ".pov")
    report = load(folder / "report.json")
    jobs = [job for job in jobs if job["id"] in report["sources"]]
    by_id = {j["id"]: j for j in jobs if Path(j["path"]).is_file()}
    windows = [spec for spec in load(fixtures / "action-review.json") if spec["video"] in by_id]
    if config is None:
        config = load_hud(fixtures / "action-hud.json")
    if regions is None:
        regions = load(fixtures / "areas.json")
    if checkpoint is None:
        if examples is None:
            examples = build_examples(db, jobs, config, regions)
        examples = _training_rows(folder, report, examples)
    else:
        if (
            not examples
            or hashlib.sha256(json.dumps(examples, sort_keys=True).encode()).hexdigest()
            != report["dataset_digest"]
        ):
            raise ValueError("Continuation checkpoint and observations differ")
    sources = list(dict.fromkeys(spec["video"] for spec in windows))
    replays = [by_id[key] for key in sources]
    with closing(SQLite(db)) as store:
        vision = Vision(db)
        if replays:
            review_windows(db, replays, config, Coach(store, LocalMedia(), vision), vision, windows)
    automatic = {}
    for key in sorted(by_id.keys() - set(sources)):
        sample = _example_window(db, key, examples, regions, config)
        if sample:
            spec, automatic[key] = sample
            windows.append(spec)
            sources.append(key)
    bundle.mkdir(parents=True, exist_ok=True)
    items = []
    for spec in windows:
        key = spec["video"]
        job = by_id[key]
        start, end = spec["start_ms"], spec["end_ms"]
        prefix = f"{key}-{start}-{end}"
        saved = automatic.get(key) or load(
            db.with_name(db.name + ".actions") / "review" / (prefix + ".json")
        )
        source = load(db.with_name(db.name + ".rounds") / (key + ".samples.json"))
        if (
            saved["stamp"] != source["stamp"]
            or job["url"] != source["job"]["url"]
            or job["path"] != source["job"]["path"]
        ):
            raise ValueError("Mismatched source for the review window")
        data = _describe_window(saved, spec, regions, config)
        points = timeline(data, saved["score"])
        if not data["events"] or not points:
            print(f"No supported action and prediction pair in {prefix}", flush=True)
            continue
        for point in points:
            point["until"] = min(end, point["until"])
        filename = f"{prefix}-{saved['stamp'][:10]}.mp4"
        target = bundle / filename
        if not target.exists():
            from uuid import uuid4

            pending = target.with_suffix(f".{uuid4().hex}.partial.mp4")
            LocalMedia().write_clip(job["path"], start, end, pending)
            pending.replace(target)
        print(f"{prefix}  {len(data['events'])} events and {len(points)} observations")
        items.append(
            dict(
                map=spec["map"],
                number=spec["round"],
                source=key,
                start_ms=start,
                end_ms=end,
                points=points,
                gaps=gap_reasons(data["observations"], points, start, end),
                partial=[
                    o
                    for o in data["observations"]
                    if o["sampled_ms"].get("map") == o["ms"]
                    and not any(p["ms"] <= o["ms"] < p["until"] for p in points)
                ],
                ability_layout=saved.get("ability_layout"),
                unscored=[
                    o
                    for o in data["observations"]
                    if o.get("roster_evidence") and o["sampled_ms"].get("map") == o["ms"]
                ],
                events=data["events"],
                src="/media/" + filename,
                tournament=job["tournament"],
            )
        )
    if not items:
        print("No supported review clips yet. Keeping the current playlist.", flush=True)
        return False
    # Each replay broadcast is excluded once, regardless of how many clips it supplies.
    for key in sources:
        points = [p for item in items if item["source"] == key for p in item["points"]]
        if points:
            queries = [p["features"] for p in points]
            if checkpoint:
                from valorant_coach.round_model import predict_saved

                predicted = predict_saved(checkpoint / key, queries)
            else:
                predicted = predict_holdout(examples, key, queries)
            for point, values in zip(points, predicted, strict=True):
                point.update(values)
    _publish(bundle / "playlist.json", items, report)
    return True
