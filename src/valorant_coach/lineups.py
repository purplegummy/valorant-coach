"""Local reference chips plus a fail-closed audit of each broadcast lineup."""

import json
from copy import copy
from pathlib import Path

import cv2
import numpy as np

from .broadcast import cut, gray
from .video import capture


def source_lineups(job, defaults):
    source = job["id"]
    book = (
        json.loads(Path(job["rosters"]).read_text(encoding="utf-8-sig"))
        if job.get("rosters")
        else defaults
    )
    if not book.get(source):
        raise ValueError(f"Missing lineup metadata for {source}")
    return book[source]


def source_profile(job, profile, vision):
    """Additional series use isolated portrait additions. Never mutate the base profile."""
    if not job.get("rosters"):
        return profile
    from .agent_catalog import apply_catalog

    roster = source_lineups(job, {})
    missing = roster_agents(roster) - profile.portraits.keys()
    result = copy(profile)
    if missing:
        catalog = apply_catalog(profile, vision.db.parent / "agent-catalog.json")
        result.portraits = dict(profile.portraits)
        for name in missing:
            if name in catalog.portraits:
                result.portraits[name] = catalog.portraits[name]
    require_coverage(result, roster)
    return result


def roster_agents(lineups):
    agents = set()
    for name, teams in lineups.items():
        for side in ("attack", "defense"):
            names = teams.get(side, [])
            if (
                not isinstance(names, list)
                or len(names) != 5
                or not all(isinstance(n, str) and n.strip() for n in names)
                or len(set(names)) != 5
            ):
                raise ValueError(f"Need five distinct agents on {name} {side}")
            agents.update(names)
    if not agents:
        raise ValueError("No lineup information")
    return agents


def require_coverage(profile, lineups, expected_maps=None):
    missing = roster_agents(lineups) - {
        agent for agent, images in profile.portraits.items() if images
    }
    if missing:
        raise ValueError("Missing portraits: " + ", ".join(sorted(missing)))
    if expected_maps is not None and set(expected_maps) - lineups.keys():
        raise ValueError("Missing map lineup")
    return sorted(roster_agents(lineups))


def attach(profile, data):
    result = copy(profile)
    for key in ("portraits", "markers"):
        refs = {k: list(v) for k, v in getattr(profile, key).items()}
        for agent, images in data[key].items():
            refs.setdefault(agent, []).extend(np.asarray(im, np.uint8) for im in images)
        setattr(result, key, refs)
    return result


def calibrate(db, vision, coach, jobs, examples, rosters):
    """Sample labels at calibration times only. Recognition uses visual matching."""
    payload = dict(portraits={}, markers={}, lineups=rosters, examples=examples)
    for job in jobs:
        if job.get("rosters"):
            continue
        source = job["id"]
        profile = vision.broadcast(coach.video(job["profile"]), base_only=True)
        with capture(job["path"]) as cap:
            for ms, agent, xy in examples.get(source, []):
                if type(ms) is not int or ms < 0 or agent not in roster_agents(rosters[source]):
                    raise ValueError(f"Invalid reference in {source}")
                cap.set(cv2.CAP_PROP_POS_MSEC, ms)
                ok, f = cap.read()
                if not ok:
                    raise ValueError(f"Unreadable portrait at {ms}")
                f = cv2.resize(f, (1280, 720))
                chip = gray(cut(f, profile.layout.portrait))[2:-2, 3:-3]
                if chip.std() < 10:
                    raise ValueError(f"Unclear portrait at {ms}")
                payload["portraits"].setdefault(agent, []).append(chip.tolist())
                if xy:
                    x, y = xy
                    if not 4 <= x < 298 or not 30 <= y < 303:
                        raise ValueError("Marker outside minimap")
                    payload["markers"].setdefault(agent, []).append(
                        f[y - 4 : y + 5, x - 4 : x + 5].tolist()
                    )
    # Only add catalog icons needed by a declared lineup. Avoid unrelated
    # lookalikes displacing a calibrated HUD chip in a known tournament.
    from .agent_catalog import apply_catalog

    report = {}
    for job in jobs:
        if job.get("rosters"):
            continue
        key = job["id"]
        base = vision.broadcast(coach.video(job["profile"]), base_only=True)
        updated = attach(base, payload)
        required = roster_agents(rosters[key])
        missing = required - updated.portraits.keys()
        if missing:
            updated = apply_catalog(updated, db.parent / "agent-catalog.json")
            for agent in sorted(missing & updated.portraits.keys()):
                payload["portraits"][agent] = [
                    picture.tolist() for picture in updated.portraits[agent]
                ]
                payload.setdefault("catalog_agents", []).append(agent)
        names = require_coverage(updated, rosters[key])
        report[key] = dict(
            agents=names, missing_markers=sorted(set(names) - updated.markers.keys())
        )
    dest = db.with_name(db.name + ".lineups.json")
    pending = dest.with_suffix(".partial")
    pending.write_text(json.dumps(payload), encoding="utf-8")
    pending.replace(dest)
    return report
