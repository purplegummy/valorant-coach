"""Find map anchors in finalized broadcasts using previously checked event layouts."""

import argparse
import json
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import cv2

from valorant_coach.lineups import roster_agents, source_profile
from valorant_coach.pipeline import atomic, load, load_hud, validate_jobs
from valorant_coach.round_scan import sample, with_maps
from valorant_coach.service import Coach
from valorant_coach.storage import SQLite
from valorant_coach.video import LocalMedia, capture
from valorant_coach.vision import Vision
from watch_training import CONFIG, DB, signature, writer

MANIFEST = Path("fixtures/tournaments.json")
ROSTERS = Path("fixtures/santiago-batch.json")
STATUS = Path("data/staging.json")


def reference(profile, jobs, expected):
    pending = set(expected)
    for job in reversed(jobs):
        examples = {k: v for k, v in job.get("maps", {}).items() if k in pending}
        if not examples:
            continue
        path, duration = LocalMedia().probe(job["path"])
        video = SimpleNamespace(path=path, duration_ms=duration)
        profile = with_maps(profile, video, examples)
        pending.difference_update(examples)
    if pending:
        raise ValueError(f"Missing checked map examples for {sorted(pending)}")
    return profile


def anchors(path, profile, expected):
    path, duration = LocalMedia().probe(path)
    found = {k: [] for k in expected}
    with capture(path) as cap:
        for ms in range(30000, duration, 60000):
            cap.set(cv2.CAP_PROP_POS_MSEC, ms)
            ok, frame = cap.read()
            if not ok:
                continue
            row = sample(cv2.resize(frame, (1280, 720)), ms, profile)
            if row and row.pov and row.map_name in found and row.clock is not None:
                found[row.map_name].append(ms)
    result = {}
    for name, times in found.items():
        if len(times) < 5 or times[-1] - times[0] < 300000:
            raise ValueError(f"Insufficient live landmarks for {name}")
        result[name] = [times[round(i * (len(times) - 1) / 4)] for i in range(5)]
    with_maps(profile, SimpleNamespace(path=path, duration_ms=duration), result)
    return result


def register(job, maps):
    original = MANIFEST.read_text(encoding="utf-8")
    jobs = json.loads(original)
    if any(j["id"] == job["id"] for j in jobs):
        return
    entry = dict(job, maps=maps)
    validate_jobs([*jobs, entry])
    updated = (
        original.rstrip()[:-1].rstrip() + ",\n  " + json.dumps(entry, ensure_ascii=False) + "\n]\n"
    )
    if json.loads(updated) != [*jobs, entry]:
        raise ValueError("Manifest check failed")
    tmp = MANIFEST.with_suffix(".staged")
    tmp.write_text(updated, encoding="utf-8")
    if MANIFEST.read_text(encoding="utf-8") != original:
        raise ValueError("Manifest changed")
    tmp.replace(MANIFEST)


def main(watch):
    cv2.setNumThreads(1)
    roster = load(ROSTERS)
    jobs = load(MANIFEST)
    existing = {j["id"] for j in jobs}
    pending = {}
    for row in load(Path("fixtures/santiago-queue.json")):
        key = row.get("source")
        if not key or key in existing:
            continue
        video = row["id"]
        pending[video] = dict(
            id=key,
            path=f"data/pro/{video}.mp4",
            profile="prxg2",
            tournament="Masters Santiago · " + row["title"],
            rosters=str(ROSTERS.as_posix()),
            url=f"https://www.youtube.com/watch?v={video}",
            copy=f"data/{key}-analysis.mp4",
            prepare_copy=True,
        )
    if not pending:
        return
    config = load_hud(CONFIG)
    vision = Vision(DB)
    with closing(SQLite(DB)) as repo:
        coach = Coach(repo, LocalMedia(), vision)
        profile = vision.broadcast(coach.video("prxg2"))
        checked = [j for j in jobs if j["id"] not in roster]
        base = reference(profile, checked, {m for r in roster.values() for m in r})
        for job in pending.values():
            source_profile(job, base, vision)
            names = roster_agents(roster[job["id"]])
            if names - config["abilities"].keys():
                raise ValueError("Missing ability profile")
        print("Verified reference maps, portraits and ability profiles", flush=True)
    state = {}
    deadline = time.monotonic() + 12 * 3600
    while pending and time.monotonic() < deadline:
        for video, job in list(pending.items()):
            before = signature(job)
            if not before:
                continue
            state[video] = "Checking live HUD and map landmarks"
            atomic(STATUS, state)
            try:
                maps = anchors(job["path"], base, roster[job["id"]])
                if before != signature(job):
                    raise ValueError("Source changed")
                register(job, maps)
                state[video] = "Registered for extraction"
            except (ValueError, KeyError, OSError, cv2.error) as exc:
                print(video, exc, flush=True)
                state[video] = "Needs map or HUD review"
            atomic(STATUS, state)
            del pending[video]
        if not watch or not pending:
            break
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    with writer(Path("data/staging")):
        main(parser.parse_args().watch)
