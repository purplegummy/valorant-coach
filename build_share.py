"""Build the static Roundview app from an explicit pair of published tournaments."""

import base64
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from valorant_coach.ability_layout import CELL_OFFSETS, SLOT_CENTERS, cells
from valorant_coach.pipeline import load, load_hud
from valorant_coach.resources import FIELDS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SITE = ROOT / "frontend/portable"
DEST = DATA / "share"
EXAMPLES = (("nsprx", "Split", 1), ("santiago6", "Abyss", 10))


def snapshot():
    queue = load(DATA / "roundview-player/playlist.json")
    report = queue["report"]
    expanded = DATA / "real.sqlite.expanded"
    current = load(expanded / "current.json")["dataset_digest"]
    if current != report["dataset_digest"] or report.get("player_pov"):
        raise ValueError("Wait for the current tournament checkpoint to finish publishing")
    model = load(expanded / "checkpoints" / current / "xgboost.json")["learner"]
    if (
        model["objective"]["name"] != "binary:logistic"
        or float(model["learner_model_param"]["base_score"].strip("[]")) != 0.5
    ):
        raise ValueError("Expected a binary model with zero initial margin")
    trees = model["gradient_booster"]["model"]["trees"]
    if any(any(t["split_type"]) for t in trees):
        raise ValueError("Unexpected categorical split")
    config = load_hud(ROOT / "fixtures/action-hud.json")
    agents = {}
    for agent, specs in config["abilities"].items():
        slots = []
        for center, spec in zip(SLOT_CENTERS, specs, strict=True):
            offsets = CELL_OFFSETS.get(cells(config, "unknown", agent, spec), ())
            slots.append(
                dict(name=spec["name"], kind=spec["type"], xs=[center + x for x in offsets])
            )
        agents[agent] = slots
    digits = load(DATA / "real.sqlite.hud-digits.json")["templates"]
    fields = {
        k: [b.family, *b.center, b.width, b.height, b.pitch, b.max_digits]
        for k, b in FIELDS.items()
    }
    compact = dict(
        rounds=report["rounds"],
        brier=report["brier"]["xgboost"],
        names=model["feature_names"],
        agents=agents,
        fields=fields,
        digits=digits,
        trees=[
            [
                [s, c, left, r, d]
                for s, c, left, r, d in zip(
                    t["split_indices"],
                    t["split_conditions"],
                    t["left_children"],
                    t["right_children"],
                    t["default_left"],
                    strict=True,
                )
            ]
            for t in trees
        ],
    )
    return compact, queue["items"]


def media(src):
    path = DATA / "roundview-player" / Path(src).name
    if not path.is_file() or path.is_symlink() or path.suffix != ".mp4":
        raise ValueError("Expected a local tournament excerpt")
    cache = DEST / "cache"
    cache.mkdir(exist_ok=True, parents=True)
    target = cache / path.name
    if not target.exists() or target.stat().st_mtime_ns < path.stat().st_mtime_ns:
        tmp = target.with_suffix(".tmp.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-map_metadata",
                "-1",
                "-an",
                "-vf",
                "scale=1280:720,fps=24",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "25",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "3",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(target)
    return base64.b64encode(target.read_bytes()).decode("ascii")


def example(item):
    start = item["start_ms"]
    points = []
    for p in item["points"]:
        o = p["observation"]
        points.append(
            dict(
                ms=p["ms"] - start,
                until=p["until"] - start,
                agent=p["agent"],
                side=p["side"],
                prob=p["xgboost"],
                friends=o["teammates_alive"] + 1,
                foes=o["enemies_alive"],
                health=o["health"],
                armor=o["armor"],
                phase=o["phase"],
                clock=o["clock_seconds"],
                slots=o["availability"],
            )
        )
    events = []
    for e in item["events"]:
        ev = e["evidence"]
        label = {
            "kill": "Eliminated " + str(ev.get("victim")),
            "death": "Died to " + str(ev.get("killer")),
            "public_elimination": str(ev.get("killer")) + " eliminated " + str(ev.get("victim")),
            "trade": "Possible trade",
            "damage_taken": "Damage taken",
            "ability_use": str(ev.get("slot")) + " · likely use",
        }.get(e["type"])
        if label:
            events.append(dict(ms=e["ms"] - start, label=label, actor=e["player"] or "Public feed"))
    return dict(
        title=f"{item['map']} · Round {item['number']}",
        subtitle=item["tournament"],
        video=media(item["src"]),
        points=points,
        events=events,
    )


def build():
    payload, items = snapshot()
    payload["examples"] = []
    for key in EXAMPLES:
        item = next(i for i in items if (i["source"], i["map"], i["number"]) == key)
        payload["examples"].append(example(item))
    html = (SITE / "index.html").read_text(encoding="utf-8")
    for filename in ("style.css", "reader.js", "app.js"):
        html = html.replace("/*" + filename + "*/", (SITE / filename).read_text(encoding="utf-8"))
    html = html.replace(
        "/*payload*/",
        json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
    )
    target = DEST / "Roundview.html"
    target.write_text(html, encoding="utf-8")
    with ZipFile(target.with_suffix(".zip"), "w", compression=ZIP_STORED) as archive:
        archive.write(target, target.name)
    print(target, target.stat().st_size, payload["rounds"], "rounds")


if __name__ == "__main__":
    if "--prepare-media" in sys.argv:
        for i in snapshot()[1]:
            if (i["source"], i["map"], i["number"]) in EXAMPLES:
                print(i["map"], len(media(i["src"])))
    else:
        build()
