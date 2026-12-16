"""Keep local training and the player synchronized with finalized tournament MP4s."""

import argparse
import hashlib
import json
import os
import time
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from actions_review import prepare_actions
from evaluate_pov import evaluate
from valorant_coach.action_batch import collect
from valorant_coach.pipeline import atomic, ingest, load, load_hud, validate_jobs
from valorant_coach.round_dataset import build_examples, fit_model, require_complete, summarize
from valorant_coach.service import Coach
from valorant_coach.storage import SQLite
from valorant_coach.video import LocalMedia
from valorant_coach.vision import Vision

DB = Path("data/real.sqlite")
BUNDLE = Path("data/roundview-player")
POV = DB.with_name(DB.name + ".pov")
ROUNDS = DB.with_name(DB.name + ".rounds")
CONFIG = Path("fixtures/action-hud.json")
AREAS = Path("fixtures/areas.json")


@contextmanager
def writer(directory=POV):
    """Lock automatically expires when the watcher exits, even after a crash."""
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "watch.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def signature(job):
    p = Path(job["path"])
    if not p.is_file() or Path(str(p) + ".part").exists():
        return None
    meta = p.stat()
    return (meta.st_size, meta.st_mtime_ns)


class Monitor:
    def __init__(self, coach, vision):
        self.coach = coach
        self.vision = vision
        self.states = {}
        self.completed = {}
        self.failures = {}
        self.previous = None
        self.latest = load(POV / "report.json") if (POV / "report.json").exists() else {}
        BUNDLE.mkdir(exist_ok=True, parents=True)

    def emit(self, stage, error=None):
        status = dict(
            stage=stage,
            sources=self.states.copy(),
            rounds=self.latest.get("rounds", 0),
            error=error,
        )
        if status != self.previous:
            self.previous = status
            print(json.dumps(status), flush=True)
            atomic(BUNDLE / "progress.json", dict(status, updated=datetime.now(UTC).isoformat()))

    def add(self, job, ready, config):
        key = job["id"]
        self.states[key] = "Reading scoreboard"
        self.emit("Scanning rounds")
        status = ingest(self.coach, self.vision, [*ready, job], ROUNDS)
        state = status["sources"][key]
        if not state.startswith(("cached ", "added ")):
            raise ValueError(state)

        def show(done, total):
            if done == total or done == 1 or done % 4 == 0:
                self.states[key] = f"{done}/{total} windows"
                self.emit("Extracting player observations")

        self.states[key] = state
        if job.get("rosters"):
            from valorant_coach.lineups import source_lineups
            from valorant_coach.probability import Sample, label_rounds

            samples = load(ROUNDS / (key + ".samples.json"))["samples"]
            maps = {r.map_name for r in label_rounds(key, [Sample(**s) for s in samples])}
            if maps != set(source_lineups(job, {})):
                raise ValueError(f"Check map coverage for {key}. Found {sorted(maps)}")
        self.emit("Extracting player observations")
        # A matching completed extraction already passed the reader's digit and roster gates.
        # Recheck its rows and slot coverage against the current round labels below.
        from valorant_coach.action_batch import current_windows

        if not current_windows(DB, job, config):
            collect(DB, [job], config, self.coach, self.vision, workers=4, progress=show)
        audit = {}
        observations = build_examples(DB, [job], config, load(AREAS), audit=audit)
        if audit["unread_slots"]:
            from valorant_coach.action_batch import supplemental_slots

            self.states[key] = "Verifying rare HUD slots"
            self.emit("Checking extraction coverage")
            audit["outside_training"] = supplemental_slots(
                DB, job, self.coach, self.vision, config, audit["unread_slots"]
            )
            audit["unread_slots"] = sorted(
                set(audit["unread_slots"]) - audit["outside_training"].keys()
            )
        atomic(POV / f"{key}-coverage.json", dict(audit=audit, usable=summarize(observations)))
        if audit["unread_slots"]:
            raise ValueError("No reads for " + ", ".join(audit["unread_slots"]))
        require_complete(audit)
        if not observations:
            raise ValueError("No supported POV observations")
        self.states[key] = f"{summarize(observations)['rounds'][key]} usable rounds"

    def publish(self, jobs, config):
        if (DB.with_name(DB.name + ".expanded") / "progress.json").is_file():
            from continue_training import publish

            publish(self, jobs, config)
            return
        if len(jobs) < 2 or not set(self.latest.get("sources", [])) <= {j["id"] for j in jobs}:
            return
        if (
            set(self.latest.get("sources", [])) == {j["id"] for j in jobs}
            and len(self.states) > len(jobs)
            and self.latest.get("digit_coverage") is None
        ):
            return
        jobs = sorted(jobs, key=lambda j: j["id"])
        regions = load(AREAS)
        audit = {}
        rows = build_examples(DB, jobs, config, regions, audit=audit)
        audit["outside_training"] = {
            j["id"]: load(POV / f"{j['id']}-coverage.json")["audit"].get("outside_training", {})
            for j in jobs
        }
        verified = {k for slots in audit["outside_training"].values() for k in slots}
        audit["unread_slots"] = sorted(set(audit["unread_slots"]) - verified)
        require_complete(audit)
        digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        if self.latest.get("dataset_digest") != digest:
            self.emit(f"Training on {sum(summarize(rows)['rounds'].values())} rounds")
            atomic(POV / "training-examples.json", rows)
            self.latest = fit_model(DB, rows)
            self.latest["dataset_digest"] = digest
            self.latest["digit_coverage"] = ["timer", "score", "health", "armor"]
            atomic(POV / "report.json", self.latest)
            atomic(POV / f"report-{digest[:16]}.json", self.latest)
            print(json.dumps(self.latest["brier"]), flush=True)
        atomic(POV / "coverage.json", dict(audit=audit, usable=summarize(rows)))
        evaluation = evaluate(rows, load(POV / "predictions.json"))
        atomic(POV / "evaluation.json", evaluation)
        self.latest["by_state"] = evaluation["by_state"]
        atomic(POV / "report.json", self.latest)
        playlist = BUNDLE / "playlist.json"
        if not playlist.exists() or load(playlist)["report"].get("dataset_digest") != digest:
            self.emit("Publishing checkpoint")
            if not prepare_actions(DB, BUNDLE, jobs, config=config, regions=regions, examples=rows):
                raise ValueError("No usable replay clip for publishing")
        self.emit("Checkpoint ready")

    def poll(self, manifest, once):
        jobs = load(manifest)
        validate_jobs(jobs)
        config = load_hud(CONFIG)
        now = {job["id"]: signature(job) for job in jobs}
        stable = now if once else getattr(self, "seen", {})
        self.seen = now
        self.states = {j["id"]: self.states.get(j["id"], "Queued") for j in jobs}
        valid = []
        for j in jobs:
            k = j["id"]
            if now[k] is None or stable.get(k) != now[k]:
                self.states[k] = "Waiting for finalized video"
                self.completed.pop(k, None)
                continue
            if j.get("prepare_copy") and not Path(j["copy"]).exists():
                partial = Path(j["copy"]).with_suffix(".partial.mp4")
                if partial.exists() and time.time() - partial.stat().st_mtime < 1800:
                    self.states[k] = "Preparing analysis copy"
                    continue
            sig = (
                now[k],
                self.vision.fingerprint(self.coach.video(j["profile"])),
                json.dumps(j, sort_keys=True),
                CONFIG.stat().st_mtime_ns,
                AREAS.stat().st_mtime_ns,
                CONFIG.with_name(config["ability_profiles"]).stat().st_mtime_ns,
                json.dumps(config.get("extra_digits")),
                json.dumps(config.get("digit_versions")),
                Path(j["rosters"]).stat().st_mtime_ns if j.get("rosters") else None,
            )
            valid.append((j, sig))
        ready = [j for j, s in valid if self.completed.get(j["id"]) == s]
        for job, sig in valid:
            key = job["id"]
            if self.completed.get(key) == sig:
                continue
            failed = self.failures.get(key)
            if failed and failed[0] == sig and time.monotonic() < failed[1]:
                continue
            try:
                self.add(job, ready, config)
                if signature(job) != sig[0]:
                    raise ValueError("Source changed during extraction")
                self.publish([*ready, job], config)
            except Exception as exc:
                self.states[key] = "Blocked: " + str(exc)
                self.failures[key] = (sig, time.monotonic() + 300)
                self.emit("Source held for review", str(exc))
                if once:
                    raise
                continue
            self.completed[key] = sig
            self.failures.pop(key, None)
            ready.append(job)
        blocked = [
            f"{key} {state}" for key, state in self.states.items() if state.startswith("Blocked")
        ]
        if blocked:
            self.emit("Source held for review", " · ".join(blocked))
        else:
            self.emit("Watching for broadcasts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("fixtures/tournaments.json"))
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    with writer(), closing(SQLite(DB)) as repo:
        vision = Vision(DB)
        monitor = Monitor(Coach(repo, LocalMedia(), vision), vision)
        while True:
            try:
                expanded = DB.with_name(DB.name + ".expanded")
                if (expanded / "progress.json").is_file():
                    # A separate backfill can be producing the initial full rounds.
                    # Display its progress and wait until it releases the data lock.
                    from contextlib import ExitStack

                    with ExitStack() as locks:
                        try:
                            locks.enter_context(writer(expanded))
                        except (BlockingIOError, PermissionError):
                            state = load(expanded / "progress.json")
                            monitor.emit(
                                f"Full rounds {state['processed']}/{state['queued']} · {state['total_rows']} observations"
                            )
                        else:
                            monitor.poll(args.manifest, args.once)
                else:
                    monitor.poll(args.manifest, args.once)
            except (OSError, ValueError, KeyError) as exc:
                monitor.emit("Waiting for valid manifest", str(exc))
                if args.once:
                    raise
            if args.once:
                return
            time.sleep(12)


if __name__ == "__main__":
    main()
