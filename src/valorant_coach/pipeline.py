"""Incremental local ingestion. One reader and one atomic snapshot per completed source."""

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

from .probability import Sample, counts, estimate, evaluate_rounds, label_rounds
from .round_scan import scan, with_maps

VERSION = "round-hud-2"


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    # Windows readers can briefly hold the previous snapshot open during a poll.
    # Retry the rename only. Keep the last good file visible throughout.
    for delay in (0.025, 0.05, 0.1, 0.2, 0.4, 0.8):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(delay)
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_hud(path):
    """Resolve adjacent profile data before fingerprinting the reader configuration."""
    config = load(path)
    if "digit_calibration" in config:
        config["extra_digits"] = load(path.with_name(config["digit_calibration"]))
        config["digit_versions"] = {
            name: media.stat().st_mtime_ns
            for name, source in config["digit_media"].items()
            if (media := Path(source)).is_file()
        }
    if "ability_profiles" in config:
        profiles = load(path.with_name(config["ability_profiles"]))
        groups = {}
        for agent, slots in profiles.items():
            if len(slots) != 4 or len({s["name"] for s in slots}) != 4:
                raise ValueError(f"Need four distinct ability slots for {agent}")
            kinds = {}
            for slot in slots:
                kinds.setdefault(slot["type"], []).append(slot["name"])
            groups[agent] = kinds
        config.update(abilities=profiles, utility=groups)
    return config


def validate_jobs(jobs):
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Need a list of tournament jobs")
    ids, files, urls = set(), set(), set()
    for job in jobs:
        if not isinstance(job, dict) or not all(
            isinstance(job.get(k), str) and job[k].strip()
            for k in ("id", "tournament", "path", "profile", "url")
        ):
            raise ValueError("Each job needs id, tournament, path, profile and url")
        key = job["id"]
        path = Path(job["path"]).resolve()
        if (
            not key.isalnum()
            or path.suffix.lower() != ".mp4"
            or key.casefold() in ids
            or path in files
            or job["url"] in urls
        ):
            raise ValueError("Use distinct alphanumeric IDs, MP4 paths and source URLs")
        ids.add(key.casefold())
        files.add(path)
        urls.add(job["url"])


def report(rounds):
    return {
        "method": "empirical attack win frequencies with Beta(2,2) smoothing",
        "rounds": len(rounds),
        "states": sum(len(r.states) for r in rounds),
        "counts": counts(rounds),
        "evaluation": evaluate_rounds(rounds),
    }


def source_stamp(job, profile):
    stat = Path(job["path"]).stat()
    if job.get("rosters"):
        from .lineups import source_lineups

        profile = [profile, source_lineups(job, {})]
    description = [
        VERSION,
        stat.st_size,
        stat.st_mtime_ns,
        profile,
        {k: v for k, v in job.items() if k != "copy"},
    ]
    return hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()


def refresh(jobs, folder, profile_key, extract, progress=lambda item: None):
    validate_jobs(jobs)
    folder.mkdir(parents=True, exist_ok=True)
    rounds = []
    status = {}
    ready = []
    for job in jobs:
        key = job["id"]
        path = Path(job["path"])
        cache = folder / (key + ".samples.json")
        if not path.is_file() or Path(str(path) + ".part").exists():
            status[key] = "waiting for download"
            continue
        try:
            stamp = source_stamp(job, profile_key(job))
            data = load(cache) if cache.exists() else None
            if data and data["stamp"] == stamp:
                rows = [Sample(**r) for r in data["samples"]]
                source = label_rounds(key, rows)
                rounds.extend(source)
                status[key] = f"cached {len(source)} rounds"
            elif (
                job.get("copy") and not job.get("prepare_copy") and not Path(job["copy"]).is_file()
            ):
                status[key] = "waiting for analysis copy"
            else:
                ready.append((job, stamp, cache))
                status[key] = "queued"
        except (OSError, ValueError, KeyError) as e:
            status[key] = f"error: {e}"

    def publish():
        snapshot = dict(report(rounds), sources=status.copy())
        atomic(folder / "model.json", snapshot)
        return snapshot

    current = publish()
    for job, stamp, cache in ready:
        key = job["id"]
        status[key] = "scanning"
        progress(publish())
        try:
            rows = list(extract(job))
            if source_stamp(job, profile_key(job)) != stamp:
                raise ValueError("Source changed during scan")
            source = label_rounds(key, rows)
            if not source:
                raise ValueError("No usable rounds. Check the HUD profile, map and score examples.")
            atomic(cache, {"stamp": stamp, "job": job, "samples": [asdict(r) for r in rows]})
            rounds.extend(source)
            status[key] = f"added {len(source)} rounds"
        except (OSError, ValueError, KeyError) as e:
            status[key] = f"error: {e}"
        current = publish()
        progress(current)
    return current


def ingest(coach, vision, jobs_file, folder, watch=False, progress=lambda item: None, ready=None):
    def profile_key(job):
        profile = coach.video(job["profile"])
        if not profile.observer or not profile.eligible_reference():
            raise ValueError("Expected a named tournament broadcast profile")
        return vision.fingerprint(profile)

    def extract(job):
        from .domain import Category, Video

        if job.get("prepare_copy"):
            from .analysis_copy import prepare_copy

            prepare_copy(job)
        path, duration = coach.adapter().probe(job["path"])
        video = Video(
            job["id"],
            path,
            job["id"],
            Category.EXPERT,
            None,
            None,
            duration,
            "Tournament manifest",
            job["url"],
            tournament=job["tournament"],
            observer=True,
        )
        from .lineups import source_profile

        profile = source_profile(job, vision.broadcast(coach.video(job["profile"])), vision)
        return scan(
            video,
            with_maps(profile, video, job.get("maps", {})),
            job.get("copy"),
            interval_ms=job.get("interval_ms"),
        )

    while True:
        jobs = load(jobs_file) if not isinstance(jobs_file, list) else jobs_file

        def update(snapshot, jobs=jobs):
            progress(snapshot)
            if ready:
                ready(jobs, snapshot)

        data = refresh(jobs, folder, profile_key, extract, update)
        if ready:
            ready(jobs, data)
        if not watch or not any(value.startswith("waiting") for value in data["sources"].values()):
            return data
        time.sleep(5)


def predict(folder, attackers, defenders, phase):
    from .probability import State

    if not 1 <= attackers <= 5 or not 1 <= defenders <= 5 or phase not in ("clock", "planted"):
        raise ValueError("Need 1–5 players per team and a valid phase")
    model = load(folder / "model.json")
    return estimate(model["counts"], State(0, attackers, defenders, phase, None))
