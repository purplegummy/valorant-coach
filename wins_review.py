"""Prepare small synchronized tournament excerpts, excluding the test game from estimation."""

import json
from dataclasses import asdict
from itertools import groupby

from valorant_coach.probability import Sample, counts, estimate, label_rounds
from valorant_coach.video import LocalMedia


def select_window(r, span=30000):
    best = None
    for start in r.states:
        points = [s for s in r.states if 0 <= s.ms - start.ms < span]
        if len(points) < 8:
            continue
        quality = len({s.key for s in points}) * 6 + len(points)
        if best is None or quality > best[0]:
            best = (quality, points)
    return best


def prepare_wins(db, bundle, manifest):
    folder = db.with_name(db.name + ".rounds")
    jobs = json.loads(manifest.read_text(encoding="utf-8-sig"))
    model = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    sources = {}
    rounds = []
    for job in jobs:
        key = job["id"]
        if not model["sources"].get(key, "").startswith(("added ", "cached ")):
            continue
        cache = json.loads((folder / f"{key}.samples.json").read_text(encoding="utf-8"))
        if cache["job"]["url"] != job["url"]:
            raise ValueError("Round cache does not match manifest")
        sources[key] = cache["job"]
        rounds += label_rounds(key, [Sample(**row) for row in cache["samples"]])
    items = []
    bundle.mkdir(exist_ok=True, parents=True)
    for (key, name), group in groupby(rounds, key=lambda r: (r.source, r.map_name)):
        training = [
            r for r in rounds if r.source != key or len(sources) == 1 and r.map_name != name
        ]
        if not training:
            continue
        table = counts(training)
        choices = [(window[0], r, window[1]) for r in group if (window := select_window(r))]
        if not choices:
            continue
        _, r, states = max(choices, key=lambda item: item[0])
        start = states[0].ms
        end = states[-1].ms + 1000
        filename = f"round-{len(items)}.mp4"
        job = sources[key]
        print(f"Preparing {name} round {r.number}", flush=True)
        (bundle / filename).write_bytes(LocalMedia().clip(job["path"], start, end))
        points = [
            {**asdict(s), **estimate(table, s), "time": (s.ms - start) / 1000} for s in states
        ]
        items.append(
            dict(
                map=name,
                number=r.number,
                src="/media/" + filename,
                tournament=job["tournament"],
                source=key,
                start=start,
                points=points,
                training=len(training),
                holdout="broadcast" if len(sources) > 1 else "map",
                score=r.before,
            )
        )
    if not items:
        raise ValueError("Need usable rounds from at least two maps or broadcasts")
    (bundle / "playlist.json").write_text(
        json.dumps({"items": items, "rounds": len(rounds)}), encoding="utf-8"
    )
    print(f"{len(items)} excerpts from {len(rounds)} rounds")
