"""Continuous local playback of personal recordings with saved tournament estimates."""

import argparse
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2

import review
from actions_review import timeline
from valorant_coach.action_log import describe
from valorant_coach.action_reader import _hud, ability_bars
from valorant_coach.clip_events import Snapshot, discontinuity
from valorant_coach.hud import Hud
from valorant_coach.pipeline import atomic, load, load_hud
from valorant_coach.positions import phase, roster, scoreboard
from valorant_coach.resources import FIELDS, number
from valorant_coach.round_model import predict_saved
from valorant_coach.video import capture
from valorant_coach.vision import Vision

SAMPLE_MS = 200
DB = Path("data/real.sqlite")


def reference(path, ms):
    with capture(path) as cap:
        cap.set(cv2.CAP_PROP_POS_MSEC, ms)
        ok, image = cap.read()
        if not ok:
            raise ValueError("Missing HUD reference")
        return image


def scan(spec, hud, config, digits):
    """Find rounds on a full recording, or process a clip already in progress."""
    agent = spec["agent"]
    bars = ability_bars(config, spec["id"])
    rows, modes, chapters = [], [], []
    previous = candidate = current = None
    segment = due = 0
    full = "half" in spec
    with capture(spec["path"]) as cap:
        while cap.grab():
            ms = round(cap.get(cv2.CAP_PROP_POS_MSEC))
            if ms < due:
                continue
            due = (1 + ms // SAMPLE_MS) * SAMPLE_MS
            ok, frame = cap.retrieve()
            if not ok or abs(frame.shape[1] / frame.shape[0] - 16 / 9) > 0.04:
                raise ValueError("Expected readable 16:9 video")
            frame = cv2.resize(frame, (1280, 720))
            mode = hud.frame_mode(frame)
            stage = phase(frame)
            if mode == "playing" and scoreboard(frame):
                mode = "scoreboard"
            if mode == "playing":
                left, right, clock = (
                    number(frame, FIELDS[key], digits) for key in ("left", "right", "clock")
                )
                score = None if None in (left, right) else [left, right]
                # A bright sky can hide the white timer strip. The separate
                # digit recognizer also checks the clock's colon and pitch.
                if not stage and clock is not None and 15 <= clock <= 100:
                    stage = "clock"
                if not stage:
                    mode = "unclear"
                # A buy clock also reads as a timer. Require two high live-clock
                # reads to begin a round on continuous, uncut footage.
                if full:
                    if score and stage == "clock" and clock and 90 <= clock <= 100:
                        if candidate == score and (
                            current is None or sum(score) == sum(current) + 1
                        ):
                            current = score
                            chapters.append(dict(ms=ms, score=score))
                        candidate = score
                    else:
                        candidate = None
                    if current is None or (score and current != score):
                        mode = "between"
                else:
                    current = spec["score"]
                    if score and score != current:
                        mode = "between"
            else:
                candidate = None
            if not modes or modes[-1]["mode"] != mode:
                modes.append(dict(ms=ms, mode=mode))
            if mode != "playing":
                rows.append(None)
                previous = None
                continue
            side = spec["side"]
            if full and sum(current) >= spec["half"]:
                side = "defense" if side == "attack" else "attack"
            friends, foes = roster(frame)
            row = Snapshot(
                ms,
                f"{side} {agent}",
                spec["map"],
                stage,
                score=current,
                clock=clock if stage == "clock" else None,
                teammates_alive=friends - 1 if friends else None,
                enemies_alive=foes,
                sampled_ms=dict(hud=ms, map=ms, panel=ms),
                **_hud(frame, agent, None, digits, bars),
            )
            if discontinuity(previous, row):
                segment += 1
            row = replace(row, segment=segment)
            rows.append(row)
            previous = row
    return rows, modes, chapters


def analyze(spec, hud, config, digits, folder):
    rows, modes, chapters = scan(spec, hud, config, digits)
    data = describe(rows, {}, config)
    points = timeline(data, None)
    estimates = predict_saved(folder, [p["features"] for p in points])
    probs = {p["ms"]: v["xgboost"] for p, v in zip(points, estimates, strict=True)}
    samples = []
    for o in data["observations"]:
        ms = o["ms"]
        samples.append(
            dict(
                ms=ms,
                until=ms + SAMPLE_MS,
                prob=probs.get(ms),
                side=o["side"],
                score=o["score_columns"],
                clock=o["clock_seconds"],
                phase=o["phase"],
                health=o["health"],
                armor=o["armor"],
                friends=None if o["teammates_alive"] is None else o["teammates_alive"] + 1,
                foes=o["enemies_alive"],
                slots=o["availability"],
            )
        )
    transitions = {m["ms"] for m in modes}
    transitions.update(o["ms"] for o in samples)
    ordered = sorted(transitions)
    next_tick = dict(zip(ordered, ordered[1:], strict=False))
    for sample in samples:
        ms = sample["ms"]
        sample["until"] = min(ms + SAMPLE_MS + 45, next_tick.get(ms, ms + SAMPLE_MS))
    return dict(
        title=spec["title"],
        agent=spec["agent"],
        src="/" + spec["id"] + ".mp4",
        modes=modes,
        chapters=chapters,
        samples=samples,
        events=data["events"],
    )


def prepare(root, manifest):
    cv2.setNumThreads(1)
    config = load_hud(Path("fixtures/action-hud.json"))
    digits = Vision(DB).digits()
    expanded = DB.with_name(DB.name + ".expanded")
    digest = load(expanded / "current.json")["dataset_digest"]
    folder = expanded / "checkpoints" / digest
    report = load(folder / "report.json")
    refs = [reference(manifest["items"][0]["path"], t) for t in manifest["switch_buy_ms"]]
    items = []
    for spec in manifest["items"]:
        hud = Hud(reference(spec["path"], spec["own_ms"]), *refs)
        item = analyze(spec, hud, config, digits, folder)
        items.append(item)
        print(
            spec["id"],
            len(item["samples"]),
            sum(p["prob"] is not None for p in item["samples"]),
            len(item["events"]),
            item["chapters"],
            flush=True,
        )
        atomic(
            root / "sessions.json", dict(rounds=report["rounds"], checkpoint=digest, items=items)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--port", type=int, default=8775)
    args = parser.parse_args()
    root = args.manifest.parent
    manifest = load(args.manifest)
    if args.prepare:
        prepare(root, manifest)
    else:
        import re

        review.FILES = {
            "/": Path("frontend/session.html"),
            "/session.js": Path("frontend/session.js"),
            "/live.css": Path("frontend/live/live.css"),
            "/sessions.json": root / "sessions.json",
        }
        for spec in manifest["items"]:
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", spec["id"]):
                raise ValueError("Unsafe session ID")
            name = spec["id"] + ".mp4"
            review.FILES["/" + name] = root / name
        with ThreadingHTTPServer(("127.0.0.1", args.port), review.ReviewHandler) as server:
            server.serve_forever()
