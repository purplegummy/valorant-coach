"""Local CLI. JSON on stdout, validation errors on stderr."""

import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path

from .demo import demo
from .domain import Category, Dataset
from .service import Coach
from .storage import SQLite
from .video import LocalMedia, synthetic_mp4
from .vision import Vision


def save(path: Path, body: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(body + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="coach")
    parser.add_argument("--db", type=Path, default=Path("data/coach.sqlite"))
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("demo")
    generate.add_argument("file", type=Path)
    generate.add_argument("--media-dir", type=Path)
    register = commands.add_parser("register")
    for arg in ("id", "path", "player", "provenance"):
        register.add_argument(arg)
    register.add_argument("--category", choices=list(Category), required=True)
    register.add_argument("--map", default="Ascent")
    register.add_argument("--agent")
    register.add_argument("--url")
    register.add_argument(
        "--tournament",
        help="Confirmed professional tournament name. Defaults to switching observer coverage.",
    )
    register.add_argument(
        "--player-pov",
        action="store_true",
        help="Tournament recording locked to a normal player HUD",
    )
    frame = commands.add_parser("frame")
    frame.add_argument("video")
    frame.add_argument("ms", type=int)
    frame.add_argument("folder", type=Path)
    clip = commands.add_parser("clip")
    clip.add_argument("id")
    clip.add_argument("file", type=Path)
    for name in ("import", "export"):
        commands.add_parser(name).add_argument("file", type=Path)
    commands.add_parser("query").add_argument("id")
    index = commands.add_parser(
        "index", help="Index regular samples and saved moments for visual search"
    )
    index.add_argument("video")
    index.add_argument("--replay", action=argparse.BooleanOptionalAction, default=None)
    index.add_argument("--step-ms", type=int, default=3000)
    index.add_argument("--analysis-copy", help="Full-length 5 fps proxy of this observer source")
    hud = index.add_mutually_exclusive_group()
    hud.add_argument("--hud-ms", type=int, nargs=3, metavar=("OWN", "SPECTATOR", "BUY"))
    hud.add_argument("--clear-hud", action="store_true")
    mask = index.add_mutually_exclusive_group()
    mask.add_argument("--facecam", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    mask.add_argument("--clear-facecam", action="store_true")
    broadcast = commands.add_parser(
        "calibrate-broadcast", help="Build local observer layout and agent references"
    )
    broadcast.add_argument("video")
    broadcast.add_argument("examples", type=Path)
    digits = commands.add_parser(
        "calibrate-digits", help="Build local HUD digit references from labeled samples"
    )
    digits.add_argument("examples", type=Path)
    reference = commands.add_parser(
        "calibrate-map", help="Create a local reference from stationary full minimaps"
    )
    reference.add_argument("video")
    reference.add_argument("moments", nargs="+", type=int)
    observe = commands.add_parser(
        "positions", help="Read HUD and minimap evidence before a source moment"
    )
    observe.add_argument("video")
    observe.add_argument("ms", type=int)
    observe.add_argument("--preview", type=Path)
    sides = commands.add_parser(
        "calibrate-sides", help="Fixed minimap attack and defense reference times"
    )
    sides.add_argument("video")
    sides.add_argument("attack_ms", type=int)
    sides.add_argument("defense_ms", type=int)
    for name in ("scan", "events", "continuous"):
        commands.add_parser(name).add_argument("video")
    opportunity = commands.add_parser("opportunity", help="Compare an exact event from events")
    opportunity.add_argument("video")
    opportunity.add_argument("ms", type=int)
    visual = commands.add_parser("visual", help="Find five similar views using pre-action pixels")
    visual.add_argument("video")
    visual.add_argument("ms", type=int)
    visual.add_argument("--same-video", action="store_true")
    visual.add_argument("--scene-only", action="store_true", help="Compare without HUD evidence")
    evaluate = commands.add_parser(
        "evaluate", help="Held-out state retrieval vs same-zone baseline"
    )
    evaluate.add_argument("--hold-out", nargs="+", required=True)
    evaluate.add_argument("--judgments", type=Path)
    actions = commands.add_parser(
        "actions", help="Extract player-visible observations and events without fitting a model"
    )
    actions.add_argument("video")
    actions.add_argument("start_ms", type=int)
    actions.add_argument("end_ms", type=int)
    actions.add_argument("--config", type=Path)
    actions.add_argument("--areas", type=Path)
    actions.add_argument("--output", type=Path)
    roster = commands.add_parser("calibrate-roster")
    roster.add_argument("--manifest", type=Path, default=Path("fixtures/tournaments.json"))
    roster.add_argument("--lineups", type=Path, default=Path("fixtures/rosters.json"))
    roster.add_argument("--portraits", type=Path, default=Path("fixtures/observer-portraits.json"))
    for stage in ("extract-rounds", "check-features", "train-rounds"):
        command = commands.add_parser(stage)
        command.add_argument(
            "manifest", type=Path, nargs="?", default=Path("fixtures/tournaments.json")
        )
        command.add_argument("--config", type=Path, default=Path("fixtures/action-hud.json"))
        if stage == "extract-rounds":
            command.add_argument("--limit", type=int)
            command.add_argument("--workers", default=1, type=int)
        else:
            command.add_argument("--areas", type=Path, default=Path("fixtures/areas.json"))
        if stage == "train-rounds":
            options = command.add_mutually_exclusive_group()
            options.add_argument("--max-rounds", type=int, help="Publish a balanced checkpoint")
            options.add_argument(
                "--watch",
                action="store_true",
                help="Extract and refit as each listed tournament becomes available",
            )
    wins = commands.add_parser(
        "wins", help="Update a local round-win baseline from completed tournament files"
    )
    wins.add_argument("manifest", type=Path)
    wins.add_argument(
        "--watch", action="store_true", help="Poll pending jobs until all listed files arrive"
    )
    odds = commands.add_parser("odds", help="Read the current round-win baseline")
    odds.add_argument("attackers", type=int)
    odds.add_argument("defenders", type=int)
    odds.add_argument("phase", choices=["clock", "planted"])
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            data = demo()
            if args.media_dir:
                videos = []
                for i, v in enumerate(data.videos):
                    path = args.media_dir / f"{v.id}.mp4"
                    synthetic_mp4(path, i)
                    videos.append(replace(v, path=str(path.resolve())))
                data = Dataset(tuple(videos), data.decisions)
            save(args.file, data.dumps())
            return
        with closing(SQLite(args.db)) as store:
            vision = Vision(args.db)
            coach = Coach(store, LocalMedia(), vision)
            if args.command == "calibrate-roster":
                from .lineups import calibrate
                from .pipeline import load, validate_jobs

                jobs = load(args.manifest)
                validate_jobs(jobs)
                print(
                    json.dumps(
                        calibrate(
                            args.db, vision, coach, jobs, load(args.portraits), load(args.lineups)
                        )
                    )
                )
            elif args.command == "extract-rounds":
                from .action_batch import collect
                from .pipeline import load_hud

                print(
                    collect(
                        args.db,
                        args.manifest,
                        load_hud(args.config),
                        coach,
                        vision,
                        args.limit,
                        args.workers,
                    )
                )
            elif args.command == "train-rounds" and args.watch:
                from .round_dataset import watch

                watch(args.db, args.manifest, args.config, args.areas, coach, vision)
            elif args.command in ("check-features", "train-rounds"):
                from .pipeline import load, load_hud
                from .round_dataset import (
                    build_examples,
                    checkpoint,
                    fit_model,
                    require_complete,
                    summarize,
                )

                audit = {}
                rows = build_examples(
                    args.db, args.manifest, load_hud(args.config), load(args.areas), audit=audit
                )
                print(json.dumps(audit, indent=2), flush=True)
                if args.command == "train-rounds":
                    require_complete(audit)
                rows = checkpoint(rows, getattr(args, "max_rounds", None))
                print(json.dumps(summarize(rows), indent=2), flush=True)
                if args.command == "train-rounds":
                    try:
                        print(json.dumps(fit_model(args.db, rows), indent=2))
                    except ModuleNotFoundError as e:
                        raise ValueError(
                            "Install the training extra with pip install -e .[training]"
                        ) from e
            elif args.command == "actions":
                from .action_log import extract_actions
                from .pipeline import load_hud

                def config(path):
                    return json.loads(path.read_text(encoding="utf-8-sig")) if path else {}

                if args.output and args.output.exists():
                    raise ValueError("Select a new action log path")
                log = extract_actions(
                    coach,
                    vision,
                    args.video,
                    args.start_ms,
                    args.end_ms,
                    load_hud(args.config) if args.config else {},
                    config(args.areas),
                )
                if args.output:
                    save(args.output, json.dumps(log, allow_nan=False))
                    print(
                        json.dumps(
                            {
                                "output": str(args.output),
                                "observations": len(log["observations"]),
                                "events": len(log["events"]),
                            }
                        )
                    )
                else:
                    print(json.dumps(log, allow_nan=False))
            elif args.command in ("wins", "odds"):
                from .pipeline import ingest, predict

                folder = args.db.with_name(args.db.name + ".rounds")
                if args.command == "wins":
                    result = ingest(
                        coach,
                        vision,
                        args.manifest,
                        folder,
                        args.watch,
                        lambda info: print(json.dumps(info["sources"]), flush=True),
                    )
                else:
                    result = predict(folder, args.attackers, args.defenders, args.phase)
                print(json.dumps(result, indent=2))
            elif args.command == "calibrate-broadcast":
                print(
                    json.dumps(
                        vision.calibrate_broadcast(
                            coach.video(args.video),
                            json.loads(args.examples.read_text(encoding="utf-8-sig")),
                        )
                    )
                )
            elif args.command == "calibrate-digits":
                print(
                    json.dumps(
                        coach.calibrate_digits(
                            json.loads(args.examples.read_text(encoding="utf-8-sig"))
                        )
                    )
                )
            elif args.command == "calibrate-map":
                print(coach.calibrate_map(args.video, args.moments))
            elif args.command == "calibrate-sides":
                print(
                    json.dumps(coach.calibrate_sides(args.video, args.attack_ms, args.defense_ms))
                )
            elif args.command == "continuous":
                print(json.dumps(coach.continuous(args.video), indent=2))
            elif args.command == "scan":
                print(json.dumps(coach.scan(args.video), indent=2))
            elif args.command == "events":
                print(json.dumps(coach.events(args.video), indent=2))
            elif args.command == "index":
                mask = () if args.clear_facecam else args.facecam
                print(
                    json.dumps(
                        coach.index(
                            args.video,
                            args.step_ms,
                            mask,
                            () if args.clear_hud else args.hud_ms,
                            args.replay,
                            args.analysis_copy,
                        )
                    )
                )
            elif args.command == "positions":
                report, png = coach.observe(args.video, args.ms)
                if args.preview and png:
                    args.preview.parent.mkdir(parents=True, exist_ok=True)
                    with args.preview.open("xb") as output:
                        output.write(png)
                print(json.dumps(report, indent=2))
            elif args.command == "opportunity":
                print(json.dumps(coach.opportunity(args.video, args.ms), indent=2))
            elif args.command == "visual":
                print(
                    json.dumps(
                        coach.visual(
                            args.video,
                            args.ms,
                            same_video=args.same_video,
                            scene_only=args.scene_only,
                        ),
                        indent=2,
                    )
                )
            elif args.command == "evaluate":
                judgments = (
                    json.loads(args.judgments.read_text(encoding="utf-8-sig"))
                    if args.judgments
                    else None
                )
                print(json.dumps(coach.evaluate(set(args.hold_out), judgments), indent=2))
            elif args.command == "register":
                video = coach.register(
                    args.id,
                    args.path,
                    args.player,
                    args.category,
                    args.map,
                    args.agent,
                    args.provenance,
                    args.url,
                    args.tournament,
                    bool(args.tournament and not args.player_pov),
                )
                print(json.dumps(asdict(video)))
            elif args.command == "frame":
                at, png = coach.frame(args.video, args.ms)
                args.folder.mkdir(parents=True, exist_ok=True)
                path = args.folder / f"frame-{at}ms.png"
                with path.open("xb") as f:
                    f.write(png)
                print(path)
            elif args.command == "clip":
                d = coach.decision(args.id)
                content = coach.clip(d.video_id, d.start_ms, d.end_ms)
                args.file.parent.mkdir(parents=True, exist_ok=True)
                with args.file.open("xb") as f:
                    f.write(content)
            elif args.command == "import":
                data = Dataset.loads(args.file.read_text(encoding="utf-8-sig"))
                coach.load(data)
                print(f"Imported {len(data.videos)} videos and {len(data.decisions)} decisions.")
            elif args.command == "export":
                save(args.file, coach.export().dumps())
            elif args.command == "query":
                print(json.dumps(asdict(coach.query(args.id)), indent=2))
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
