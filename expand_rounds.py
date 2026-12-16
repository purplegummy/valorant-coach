"""Resume dense tournament extraction without changing the live dataset or fitting models."""

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import UTC, datetime
from itertools import zip_longest
from pathlib import Path

from valorant_coach.action_batch import _source, extract_window, restore
from valorant_coach.action_features import FEED_MS
from valorant_coach.action_log import areas, describe
from valorant_coach.pipeline import atomic, load, load_hud, validate_jobs
from valorant_coach.round_dataset import examples
from valorant_coach.service import Coach
from valorant_coach.storage import SQLite
from valorant_coach.video import LocalMedia
from valorant_coach.vision import Vision
from watch_training import AREAS, CONFIG, DB, POV, ROUNDS, signature, writer

DEST = DB.with_name(DB.name + ".expanded")


def bin_key(row):
    return row["source"], row["round_id"], row["ms"] // 500


def new_rows(original, candidates):
    """Preserve the original sample in each occupied half-second, even across camera cuts."""
    occupied = {bin_key(row) for row in original}
    for row in candidates:
        key = bin_key(row)
        if key not in occupied:
            occupied.add(key)
            yield row


def process(task, config, regions, folder):
    outcome, video, profile, _, _ = task
    rid = f"{video.id}-{outcome.map_name}-{outcome.number}"
    if shutil.disk_usage(folder).free < 12 * 1024**3:
        raise ValueError("Insufficient space. Resume after freeing storage.")
    extract_window(task, config, folder, full_round=True)
    saved = load(folder / (rid + ".json"))
    data = describe(
        map(restore, saved["rows"]),
        areas(regions, profile.refs),
        config,
        saved["public"],
        saved["team_events"],
    )
    rows = list(examples(saved["index"], data, outcome))
    casts = [e for e in data["events"] if e["type"] == "ability_use" and e.get("scope") == "player"]
    # Preserve the specific ability and timing outside the frozen numerical feature schema.
    by_time = {o["ms"]: o for o in data["observations"]}
    for row in rows:
        obs = by_time[row["ms"]]
        actor = f"{obs['side']} {obs['agent']}"
        row["agent"] = obs["agent"]
        row["recent_casts"] = [
            dict(slot=e["evidence"]["slot"], age_ms=row["ms"] - e["ms"])
            for e in casts
            if e["segment"] == row["segment"]
            and e["player"] == actor
            and 0 <= row["ms"] - e["ms"] <= FEED_MS
        ]
    return rid, rows, casts


def expand(manifest, workers, limit, *, notify=None):
    jobs = load(manifest) if isinstance(manifest, Path) else manifest
    validate_jobs(jobs)
    report = load(POV / "report.json")
    original = load(POV / "training-examples.json")
    digest = hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
    if report.get("dataset_digest") != digest or len({bin_key(r) for r in original}) != len(
        original
    ):
        raise ValueError("Need a consistent published training snapshot")
    if not set(report["sources"]) <= {j["id"] for j in jobs}:
        raise ValueError("Missing a checkpoint source")
    sources = {j["id"]: signature(j) for j in jobs}
    if None in sources.values():
        raise ValueError("A recording is incomplete")
    config = load_hud(CONFIG)
    regions = load(AREAS)
    folder = DEST / "actions"
    folder.mkdir(exist_ok=True, parents=True)
    base = defaultdict(list)
    for row in original:
        base[row["round_id"]].append(row)
    additions = []
    completed = {}
    cast_counts = Counter()

    def checkpoint(status):
        summary = dict(
            status=status,
            base_digest=digest,
            original_rows=len(original),
            new_rows=len(additions),
            total_rows=len(original) + len(additions),
            processed=len(completed),
            queued=total,
            by_ability=dict(cast_counts),
            updated=datetime.now(UTC).isoformat(),
        )
        print(status, len(completed), total, len(additions), sum(cast_counts.values()), flush=True)
        if status in ("complete", "paused") or (completed and len(completed) % 5 == 0):
            rows = sorted(original + additions, key=bin_key)
            atomic(DEST / "observations.json", rows)
            atomic(DEST / "rounds.json", completed)
        atomic(DEST / "progress.json", summary)
        if notify:
            notify(summary)

    with closing(SQLite(DB)) as repo:
        vision = Vision(DB)
        coach = Coach(repo, LocalMedia(), vision)
        groups = []
        for job in jobs:
            print("Preparing", job["id"], flush=True)
            groups.append(_source(job, ROUNDS, coach, vision, config))
    tasks = [t for batch in zip_longest(*groups) for t in batch if t is not None]
    total = len(tasks)
    checkpoint("extracting")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(process, t, config, regions, folder): t[0] for t in tasks[:limit]}
        try:
            for future in as_completed(pending):
                outcome = pending[future]
                rid, rows, casts = future.result()
                if any(
                    (bool(r["features"]["attacking"]) == r["won"]) != outcome.attack_won
                    for r in base[rid]
                ):
                    raise ValueError("Outcome mismatch")
                extra = list(new_rows(base[rid], rows))
                additions.extend(extra)
                cast_counts.update(e["evidence"]["slot"] for e in casts)
                completed[rid] = dict(
                    start_ms=outcome.first_live_ms,
                    end_ms=outcome.outcome_ms,
                    added=len(extra),
                    casts=casts,
                )
                checkpoint("extracting")
        except BaseException:
            for future in pending:
                future.cancel()
            checkpoint("paused")
            raise
    if (
        sources != {j["id"]: signature(j) for j in jobs}
        or load(POV / "report.json").get("dataset_digest") != digest
    ):
        checkpoint("source changed")
        raise ValueError("Inputs changed before completion. Resume with the current checkpoint.")
    checkpoint("complete" if len(completed) == total else "paused")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("fixtures/tournaments.json"))
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Positive limit required")
    with writer(DEST):
        expand(args.manifest, args.workers, args.limit)
