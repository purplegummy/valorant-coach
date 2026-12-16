"""Revisit confirmed round intervals on the original timeline and persist POV samples."""

import hashlib
from dataclasses import asdict, replace
from itertools import zip_longest

from .ability_layout import fingerprint, layout_name
from .action_reader import prepare_reader, read_actions
from .clip_events import Snapshot
from .lineups import source_lineups, source_profile
from .minimap import MapReference, fit
from .pipeline import atomic, load, source_stamp, validate_jobs
from .probability import Sample, label_rounds
from .round_scan import with_maps
from .video import LocalMedia

READER_VERSION = "player-hud-5"


def window(r):
    # A reproducible point in the round, independent of which side won or who was on camera.
    seed = hashlib.sha256(f"{r.source}/{r.map_name}/{r.number}".encode()).digest()
    anchor = r.states[int.from_bytes(seed[:4], "big") % len(r.states)].ms
    return max(0, anchor - 4000), min(anchor + 4000, r.outcome_ms - 1000)


def current_windows(db, job, config):
    """Fast path after ingestion validated the source stamp. No media seeks."""
    key = job["id"]
    cache = load(db.with_name(db.name + ".rounds") / (key + ".samples.json"))
    rounds = label_rounds(key, [Sample(**row) for row in cache["samples"]])
    wanted = fingerprint(config, key)
    for r in rounds:
        rid = f"{key}-{r.map_name}-{r.number}"
        path = db.with_name(db.name + ".actions") / (rid + ".json")
        if not path.is_file():
            return False
        i = load(path).get("index", {})
        if (
            i.get("version") != READER_VERSION
            or i.get("stamp") != cache["stamp"]
            or i.get("config") != wanted
            or i.get("score") != list(r.before)
            or (i.get("start_ms"), i.get("end_ms")) != window(r)
        ):
            return False
    return bool(rounds)


def _source(job, folder, coach, vision, config):
    profile_video = coach.video(job["profile"])
    cached = load(folder / (job["id"] + ".samples.json"))
    if (
        not profile_video.observer
        or not profile_video.eligible_reference()
        or cached["stamp"] != source_stamp(job, vision.fingerprint(profile_video))
    ):
        raise ValueError("Round source or calibration changed")
    path, duration = LocalMedia().probe(job["path"])
    video = replace(
        profile_video,
        id=job["id"],
        path=path,
        duration_ms=duration,
        source_url=job["url"],
        tournament=job["tournament"],
    )
    profile = with_maps(
        source_profile(job, vision.broadcast(profile_video), vision), video, job.get("maps", {})
    )
    if job.get("maps"):
        profile.refs = dict(profile.refs)
        profile.alignments = dict(profile.alignments)
        for name in job["maps"]:
            edges = profile.maps[name]
            ref = profile.refs.get(name) or MapReference(name.casefold(), edges)
            profile.refs[name] = ref
            profile.alignments[name] = fit(ref.edges, edges)
    reader = prepare_reader(video, profile, config)
    if config.get("digit_calibration"):
        for field, templates in (
            ("score", profile.panel),
            ("timer", profile.panel),
            ("health", reader.templates),
            ("armor", reader.templates),
        ):
            missing = set("0123456789") - {str(r[0]) for r in templates.get(field, [])}
            if missing:
                raise ValueError(f"Incomplete {field} calibration. Missing {sorted(missing)}")
    rounds = label_rounds(video.id, [Sample(**row) for row in cached["samples"]])
    from .lineups import require_coverage

    roster_file = vision.db.with_name(vision.db.name + ".lineups.json")
    if not roster_file.exists():
        raise ValueError("Calibrate tournament rosters before extracting player states")
    lineups = source_lineups(job, load(roster_file)["lineups"])
    require_coverage(profile, lineups, {r.map_name for r in rounds})
    from .lineups import roster_agents

    missing = roster_agents(lineups) - config.get("abilities", {}).keys()
    if missing:
        raise ValueError("Missing ability profiles for " + ", ".join(sorted(missing)))
    # Interleave maps rather than starting with an entire series on one map.
    rounds.sort(key=lambda r: (r.number, r.map_name))
    return [(r, video, profile, reader, cached["stamp"]) for r in rounds]


def extract_window(task, config, target, *, full_round=False):
    r, video, profile, reader, stamp = task
    if full_round:
        if r.first_live_ms is None or not 0 <= r.first_live_ms < r.outcome_ms <= video.duration_ms:
            raise ValueError("Missing live round boundaries")
        start, end = r.first_live_ms, r.outcome_ms
    else:
        start, end = window(r)
    key = f"{video.id}-{r.map_name}-{r.number}"
    path = target / (key + ".json")
    index = dict(
        version=READER_VERSION,
        source=video.id,
        map=r.map_name,
        number=r.number,
        score=list(r.before),
        start_ms=start,
        end_ms=end,
        round_id=key,
        stamp=stamp,
        reference=profile.refs[r.map_name].key,
        config=fingerprint(config, video.id),
        ability_layout=layout_name(config, video.id),
    )
    if path.exists() and load(path).get("index") == index:
        return key + " cached"
    public = []
    team_events = []
    rows = [
        asdict(s) if s else None
        for s in read_actions(
            video,
            profile,
            start,
            end,
            config,
            prepared=reader,
            public_reads=public,
            team_events=team_events,
        )
    ]
    atomic(path, dict(index=index, rows=rows, public=public, team_events=team_events))
    return f"{key}  {sum(bool(s) for s in rows)} POV observations"


def collect(db, manifest, config, coach, vision, limit=None, workers=1, progress=None):
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial

    jobs = load(manifest) if not isinstance(manifest, list) else manifest
    validate_jobs(jobs)
    folder = db.with_name(db.name + ".rounds")
    target = db.with_name(db.name + ".actions")
    target.mkdir(exist_ok=True, parents=True)
    if not 1 <= workers <= 4 or limit is not None and limit < 1:
        raise ValueError("Use 1 to 4 reader threads and a positive limit")
    groups = [_source(job, folder, coach, vision, config) for job in jobs]
    tasks = [v for batch in zip_longest(*groups) for v in batch if v is not None][:limit]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        messages = pool.map(partial(extract_window, config=config, target=target), tasks)
        for i, message in enumerate(messages, 1):
            if progress:
                progress(i, len(tasks))
            elif "cached" not in message:
                print(message, flush=True)
    return len(tasks)


def restore(row):
    if row is None:
        return None
    return Snapshot(**dict(row, feed=tuple(tuple(pair) for pair in row["feed"])))


def review_windows(db, manifest, config, coach, vision, windows):
    """Longer inspection clips never become additional votes for a round."""
    folder = db.with_name(db.name + ".rounds")
    target = db.with_name(db.name + ".actions") / "review"
    target.mkdir(parents=True, exist_ok=True)
    jobs = load(manifest) if not isinstance(manifest, list) else manifest
    validate_jobs(jobs)
    for job in jobs:
        source = None
        for spec in windows:
            if job["id"] != spec["video"]:
                continue
            start, end = spec["start_ms"], spec["end_ms"]
            path = target / f"{job['id']}-{start}-{end}.json"
            config_key = fingerprint(config, job["id"])
            if path.exists():
                cached = load(path)
                if (
                    cached.get("version") == READER_VERSION
                    and cached.get("config") == config_key
                    and cached["stamp"] == load(folder / (job["id"] + ".samples.json"))["stamp"]
                ):
                    continue
            if source is None:
                source = _source(job, folder, coach, vision, config)
            outcome, video, profile, reader, stamp = next(
                val
                for val in source
                if val[0].number == spec["round"] and val[0].map_name == spec["map"]
            )
            print(f"Reading {path.name}", flush=True)
            public = []
            team_events = []
            rows = [
                asdict(s) if s else None
                for s in read_actions(
                    video,
                    profile,
                    start,
                    end,
                    config,
                    prepared=reader,
                    public_reads=public,
                    team_events=team_events,
                )
            ]
            atomic(
                path,
                dict(
                    stamp=stamp,
                    version=READER_VERSION,
                    public=public,
                    team_events=team_events,
                    config=config_key,
                    ability_layout=layout_name(config, job["id"]),
                    score=outcome.before,
                    reference=profile.refs[spec["map"]].key,
                    rows=rows,
                ),
            )


def supplemental_slots(db, job, coach, vision, config, missing):
    """Check rarely spectated HUDs outside the training windows. Never add model rows."""
    import cv2

    from .action_reader import ability_bars, read_slots
    from .lineups import roster_agents
    from .video import capture

    key = job["id"]
    book = source_lineups(job, load(db.with_name(db.name + ".lineups.json"))["lineups"])
    needed = {s.split(" / ", 1)[0] for s in missing}
    maps = {name for name in book if roster_agents({name: book[name]}) & needed}
    cached = load(db.with_name(db.name + ".rounds") / (key + ".samples.json"))
    times = {s["ms"] for s in cached["samples"] if s["pov"] and s["map_name"] in maps}
    if not times:
        return {}
    profile = source_profile(job, vision.broadcast(coach.video(job["profile"])), vision)
    bars = ability_bars(config, key)
    found = {}
    previous = None
    with capture(job.get("copy") or job["path"]) as cap:
        cap.set(cv2.CAP_PROP_POS_MSEC, min(times))
        stop = max(times)
        while cap.grab():
            ms = round(cap.get(cv2.CAP_PROP_POS_MSEC))
            if ms > stop:
                break
            if ms not in times:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            frame = cv2.resize(frame, (1280, 720))
            identity, _ = profile.identify(frame)
            if not identity or identity[0] not in needed:
                previous = None
                continue
            agent, team = identity
            slots = read_slots(frame, agent, profile.layout.hues[team], bars)
            values = slots["charges"] | slots["indicators"]
            if previous and previous[0] == identity and 0 < ms - previous[1] <= 1200:
                for slot, value in values.items():
                    name = f"{agent} / {slot}"
                    if name in missing and value is not None and previous[2].get(slot) == value:
                        found.setdefault(name, [previous[1], ms])
                if len(found) == len(missing):
                    break
            previous = identity, ms, values
    return found
