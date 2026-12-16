"""Apply the saved tournament models to reviewed, single-round local POV intervals."""

import hashlib
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import cv2

from actions_review import gap_reasons, timeline
from valorant_coach.action_log import describe
from valorant_coach.action_reader import ability_bars, read_slots
from valorant_coach.clip_events import Snapshot, discontinuity
from valorant_coach.hud import calibrate
from valorant_coach.pipeline import atomic, load, load_hud
from valorant_coach.positions import phase, roster, scoreboard
from valorant_coach.resources import FIELDS, number
from valorant_coach.round_model import predict_saved
from valorant_coach.service import Coach
from valorant_coach.storage import SQLite
from valorant_coach.video import LocalMedia, capture
from valorant_coach.vision import Vision


def player_samples(video, spec, config, templates):
    """Read the standard player HUD only. The manifest supplies visually checked POV intervals."""
    side, score = spec["side"], spec["score"]
    start, end = spec["start_ms"], spec["end_ms"]
    if (
        video.observer
        or not video.agent
        or not video.map
        or side not in ("attack", "defense")
        or not 0 <= start < end <= video.duration_ms
        or len(score) != 2
    ):
        raise ValueError("Expected a reviewed single-round player clip")
    bars = ability_bars(config, video.id)
    previous = None
    segment = 0
    with capture(video.path) as cap:
        hud = calibrate(cap, video.hud_ms) if video.hud_ms else None
        cap.set(cv2.CAP_PROP_POS_MSEC, start)
        due = start
        while cap.grab():
            ms = round(cap.get(cv2.CAP_PROP_POS_MSEC))
            if ms >= end:
                break
            if ms < due:
                continue
            due = start + (1 + (ms - start) // 100) * 100
            ok, frame = cap.retrieve()
            if not ok or abs(frame.shape[1] / frame.shape[0] - 16 / 9) > 0.04:
                raise ValueError("Expected a readable 16:9 recording")
            frame = cv2.resize(frame, (1280, 720))
            state = phase(frame)
            if scoreboard(frame) or (hud and hud.frame_mode(frame) != "playing"):
                previous = None
                yield None
                continue
            allies, opponents = roster(frame)
            values = {
                key: number(frame, FIELDS[key], templates)
                for key in ("health", "armor", "clock", "left", "right")
            }
            if (
                all(values[k] is not None for k in ("left", "right"))
                and [values["left"], values["right"]] != score
            ):
                previous = None
                yield None
                continue
            row = Snapshot(
                ms,
                f"{side} {video.agent}",
                video.map,
                state,
                score=score,
                clock=values["clock"] if state == "clock" else None,
                health=values["health"] if (values["health"] or 0) <= 100 else None,
                armor=values["armor"] if (values["armor"] or 0) <= 50 else None,
                teammates_alive=allies - 1 if allies else None,
                enemies_alive=opponents,
                sampled_ms=dict(hud=ms, map=ms, panel=ms),
                **read_slots(frame, video.agent, None, bars),
            )
            if discontinuity(previous, row) or ms - previous.ms > 250:
                segment += 1
            row = replace(row, segment=segment)
            yield row
            previous = row


def prepare_pov(db, bundle, manifest):
    root = Path(__file__).resolve().parent
    config = load_hud(root / "fixtures/action-hud.json")
    directory = db.with_name(db.name + ".pov")
    pointer = db.with_name(db.name + ".expanded") / "current.json"
    if pointer.is_file():
        directory = pointer.parent / "checkpoints" / load(pointer)["dataset_digest"]
    report = load(directory / "report.json")
    bundle.mkdir(exist_ok=True, parents=True)
    items = []
    with closing(SQLite(db)) as repo:
        vision = Vision(db)
        coach = Coach(repo, LocalMedia(), vision)
        for spec in load(manifest):
            video = coach.video(spec["video"])
            start, end = spec["start_ms"], spec["end_ms"]
            if video.id in report["sources"]:
                raise ValueError("Use held-out playback for training footage")
            rows = player_samples(video, spec, config, vision.digits())
            data = describe(rows, {}, config)
            points = [] if video.replay else timeline(data, spec["score"])
            # At 10 Hz a new HUD reading supersedes the last prediction, even if
            # its roster or clock is temporarily unreadable.
            ticks = [o["ms"] for o in data["observations"]]
            next_tick = dict(zip(ticks, ticks[1:] + [end], strict=False))
            for p in points:
                p["until"] = min(next_tick[p["ms"]], p["ms"] + 150, p["until"])
            gaps = (
                gap_reasons(data["observations"], points, start, end)
                if not video.replay
                else [dict(ms=start, until=end, reason="Replay overlay · ability review only.")]
            )
            stamp = hashlib.sha256(vision.fingerprint(video).encode()).hexdigest()[:12]
            target = bundle / f"pov-{video.id}-{start}-{end}-{stamp}.mp4"
            if not target.exists():
                pending = target.with_suffix(f".{uuid4().hex}.partial.mp4")
                LocalMedia().write_clip(video.path, start, end, pending)
                pending.replace(target)
            print(
                video.id,
                start,
                len(points),
                [(e["ms"], e["type"], e["evidence"].get("slot")) for e in data["events"]],
                flush=True,
            )
            items.append(
                dict(
                    source=video.id,
                    map=video.map,
                    number=sum(spec["score"]) + 1,
                    tournament=Path(video.path).stem
                    + (" · Replay" if video.replay else " · Player POV"),
                    start_ms=start,
                    end_ms=end,
                    points=points,
                    events=data["events"],
                    gaps=gaps,
                    partial=[
                        o
                        for o in data["observations"]
                        if not any(p["ms"] <= o["ms"] < p["until"] for p in points)
                    ],
                    src="/media/" + target.name,
                    reviewed_context=spec,
                    replay=video.replay,
                )
            )
    points = [p for i in items for p in i["points"]]
    predictions = predict_saved(directory, [p["features"] for p in points])
    for point, prediction in zip(points, predictions, strict=True):
        point.update(prediction)
    if report != load(directory / "report.json"):
        raise ValueError("Checkpoint changed during export. Prepare again.")
    report["player_pov"] = True
    report["revision"] = uuid4().hex
    atomic(bundle / "playlist.json", dict(items=items, report=report))
