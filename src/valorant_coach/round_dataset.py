"""Join visual measurements to a later outcome only after constructing model inputs."""

import json
from collections import Counter
from types import SimpleNamespace

from .ability_layout import fingerprint
from .action_batch import READER_VERSION, restore
from .action_log import areas, describe
from .pipeline import atomic, load, validate_jobs
from .probability import Sample, label_rounds


def inputs(obs, summary):
    """Use confirmed player and public HUD evidence up through this instant."""
    from .action_features import FEED_MS

    if obs["side"] not in ("attack", "defense"):
        return None
    attack = obs["side"] == "attack"
    planted = obs["phase"] == "planted"
    friends = obs["teammates_alive"]
    enemies = obs["enemies_alive"]
    if friends is None or enemies is None or not (0 <= friends <= 4 and 1 <= enemies <= 5):
        return None
    if not planted and (
        obs["phase"] != "clock"
        or obs["clock_seconds"] is None
        or not 15 <= obs["clock_seconds"] <= 100
    ):
        return None
    # No usable marker means every living teammate remains unlocated. A
    # positive count is a lower bound, but zero requires full coverage.
    visible = summary["visible_teammates"]
    unresolved = friends - (visible if visible is not None and 0 <= visible <= friends else 0)
    complete = unresolved == 0 and obs["own_xy"] is not None
    elapsed = summary["movement_ms"]
    distance = summary["displacement"]
    # Skip short tracks immediately after a camera switch or a missing marker.
    rate = distance * 1000 / elapsed if distance is not None and (elapsed or 0) >= 700 else None
    values = dict(
        attacking=int(attack),
        planted=int(planted),
        alive_advantage=1 + friends - enemies,
        total_alive=1 + friends + enemies,
        clock_seconds=None if planted else obs["clock_seconds"],
        health=obs["health"],
        armor=obs["armor"],
        recent_ability_use=summary.get("recent_ability_use"),
        displacement_per_s=rate,
        ready_abilities=summary.get(
            "confirmed_ready",
            summary["ready_abilities"] if summary["unknown_abilities"] == 0 else None,
        ),
    )
    for key in (
        "nearest_teammate_distance",
        "team_spread",
        "max_nearest_friendly",
        "pov_nearest_site",
        "since_death_ms",
        "since_damage_ms",
    ):
        values[key] = summary[key]
    for key in ("estimated_nearest_teammate_distance", "estimated_team_spread"):
        values[key] = summary.get(key)
    losses = (summary["attack_losses_5s"], summary["defense_losses_5s"])
    # A short feed window can establish a confirmed loss, never a quiet five seconds.
    recent = None
    if None not in losses and (
        losses[0] != losses[1] or (summary["feed_window_ms"] or 0) >= FEED_MS
    ):
        recent = (losses[1] - losses[0]) * (1 if attack else -1)
    values["recent_advantage"] = recent
    occupied = summary["occupied_friendly_areas"]
    values["occupied_friendly_areas"] = occupied if occupied or complete else None
    for name, n in (summary["located_friendly_counts"] or {}).items():
        values[f"located_{name}"] = n if n or complete else None
    for key, n in (summary["utility"] or {}).items():
        values[f"utility_{key}"] = int(n > 0) if n is not None else None
    return values


def examples(index, data, outcome):
    """Retain confirmed public states only. At most one observation per 500 ms."""
    slots = set()
    last_counts = None
    for obs, summary in zip(data["observations"], data["features"], strict=True):
        t = obs["ms"]
        if (
            t != summary["ms"]
            or t >= outcome.outcome_ms
            or obs["map"] != outcome.map_name
            or tuple(obs["score_columns"] or ()) != tuple(outcome.before)
            or obs["sampled_ms"].get("map") != t
        ):
            continue
        x = inputs(obs, summary)
        if not x:
            continue
        attacking = bool(x["attacking"])
        counts = (1 + obs["teammates_alive"], obs["enemies_alive"])
        if not attacking:
            counts = counts[::-1]
        # Suppress apparent roster rebounds. Public HUD reads may be occluded.
        if last_counts and any(a > b for a, b in zip(counts, last_counts, strict=True)):
            continue
        if not any(
            0 <= t - s.ms < 1200
            and s.phase == obs["phase"]
            and counts == (s.attackers, s.defenders)
            for s in outcome.states
        ):
            continue
        last_counts = counts
        if t // 500 in slots:
            continue
        slots.add(t // 500)
        yield dict(
            round_id=index["round_id"],
            source=index["source"],
            ms=t,
            segment=obs["segment"],
            features=x,
            won=attacking == outcome.attack_won,
        )


def build_examples(db, manifest, config, regions, *, audit=None):
    jobs = load(manifest) if not isinstance(manifest, list) else manifest
    validate_jobs(jobs)
    folder = db.with_name(db.name + ".rounds")
    target = db.with_name(db.name + ".actions")
    result = []
    if audit is not None:
        audit.update(
            reader=READER_VERSION,
            expected_windows=0,
            complete_windows=0,
            missing=[],
            events=Counter(),
            observed={},
            catalog_slots=sum(len(specs) for specs in config.get("abilities", {}).values()),
        )
        from .lineups import roster_agents, source_lineups

        rosters = load(db.with_name(db.name + ".lineups.json"))["lineups"]
        required = set()
    for job in jobs:
        key = job["id"]
        if audit is not None:
            required.update(roster_agents(source_lineups(job, rosters)))
        cache = load(folder / (key + ".samples.json"))
        if cache["job"]["url"] != job["url"]:
            raise ValueError("Round source mismatch")
        for outcome in label_rounds(key, [Sample(**row) for row in cache["samples"]]):
            rid = f"{key}-{outcome.map_name}-{outcome.number}"
            path = target / (rid + ".json")
            if audit is not None:
                audit["expected_windows"] += 1
            if not path.exists():
                if audit is not None:
                    audit["missing"].append(rid)
                continue
            saved = load(path)
            index = saved["index"]
            if index.get("version") != READER_VERSION or index["stamp"] != cache["stamp"]:
                if audit is not None:
                    audit["missing"].append(rid)
                # Extraction replaces a previous generation one round at a time.
                continue
            if (
                index["round_id"] != rid
                or index["source"] != key
                or index["config"] != fingerprint(config, key)
            ):
                raise ValueError("Mismatched action log")
            refs = {outcome.map_name: SimpleNamespace(key=index["reference"])}
            data = describe(
                map(restore, saved["rows"]),
                areas(regions, refs),
                config,
                saved["public"],
                saved.get("team_events"),
            )
            if audit is not None:
                audit["complete_windows"] += 1
                audit["events"].update(e["type"] for e in data["events"])
                for o in data["observations"]:
                    if o["sampled_ms"].get("hud") != o["ms"]:
                        continue
                    fields = audit["observed"].setdefault(o["agent"], Counter())
                    for name, value in (o["charges"] | o["indicators"]).items():
                        if value is not None:
                            fields[name] += 1
            result.extend(examples(index, data, outcome))
    if audit is not None:
        audit["required_agents"] = sorted(required)
        audit["unread_slots"] = [
            f"{a} / {s['name']}"
            for a in sorted(required)
            for s in config["abilities"].get(a, [])
            if not audit["observed"].get(a, {}).get(s["name"])
        ]
        audit["missing_profiles"] = sorted(required - config["abilities"].keys())
    return result


def require_complete(audit):
    if audit["missing"] or audit["missing_profiles"] or audit["unread_slots"]:
        raise ValueError("Incomplete extraction. Inspect check-features before training.")


def summarize(rows):
    return dict(
        rounds=dict(Counter(k for k, r in {(s["source"], s["round_id"]) for s in rows})),
        observations=len(rows),
        coverage=dict(Counter(k for r in rows for k, v in r["features"].items() if v is not None)),
    )


def checkpoint(rows, limit):
    """Alternate broadcasts in extraction order without consulting outcomes."""
    from itertools import zip_longest

    if limit is None:
        return rows
    groups = {}
    for row in rows:
        groups.setdefault(row["source"], set()).add(row["round_id"])
    if len(groups) < 2 or limit < len(groups) or limit > sum(map(len, groups.values())):
        raise ValueError("Need enough completed rounds across at least two broadcasts")

    def order(rid):
        prefix, number = rid.rsplit("-", 1)
        return int(number), prefix

    batches = [sorted(groups[k], key=order) for k in sorted(groups)]
    selected = set([r for batch in zip_longest(*batches) for r in batch if r][:limit])
    return [row for row in rows if row["round_id"] in selected]


def fit_model(db, rows):
    from .round_model import save_trees, train

    model, report, probs = train(rows)
    report["reader"] = READER_VERSION
    report["training_round_ids"] = sorted({r["round_id"] for r in rows})
    comparison = report.pop("xgb_predictions")
    terms = report.pop("attributions")
    simple = ("attacking", "alive_advantage", "planted")
    basic_rows = [dict(r, features={k: r["features"][k] for k in simple}) for r in rows]
    _, baseline, _ = train(basic_rows)
    for i, attribution in enumerate(terms):
        attribution["basic"] = baseline["attributions"][i]["xgboost"]
    report["basic_brier"] = baseline["brier"]
    report["coverage"] = summarize(rows)["coverage"]
    directory = db.with_name(db.name + ".pov")
    directory.mkdir(exist_ok=True, parents=True)
    model.save(directory / "model.json")
    save_trees(rows, directory / "xgboost.json")
    save_trees(basic_rows, directory / "basic-xgboost.json")
    held = [
        dict(
            source=r["source"],
            round_id=r["round_id"],
            ms=r["ms"],
            segment=r["segment"],
            attacking=r["features"]["attacking"],
            logistic=p,
            terms=contribution,
            xgboost=q,
            basic=basic,
            features=r["features"],
        )
        for r, p, q, basic, contribution in zip(
            rows, probs, comparison, baseline["xgb_predictions"], terms, strict=True
        )
    ]
    atomic(directory / "predictions.json", held)
    atomic(directory / "report.json", report)
    return report


def watch(db, manifest, config_file, regions_file, coach, vision):
    """Update the local comparison once per completed set. No parallel writers."""
    from .action_batch import collect
    from .pipeline import ingest, load_hud

    config = load_hud(config_file)
    regions = load(regions_file)
    completed = set()

    def ready(jobs, status):
        current = [j for j in jobs if status["sources"][j["id"]].startswith(("added ", "cached "))]
        new = {j["id"] for j in current} - completed
        if not new:
            return
        collect(db, [j for j in current if j["id"] in new], config, coach, vision)
        completed.update(new)
        audit = {}
        rows = build_examples(db, current, config, regions, audit=audit)
        require_complete(audit)
        summary = summarize(rows)
        print(json.dumps(summary), flush=True)
        if len(summary["rounds"]) >= 2:
            print("Training on completed sources", flush=True)
            print(json.dumps(fit_model(db, rows)["brier"]), flush=True)
        else:
            print("Waiting for another usable broadcast", flush=True)

    status = ingest(
        coach, vision, manifest, db.with_name(db.name + ".rounds"), watch=True, ready=ready
    )
    errors = [v for v in status["sources"].values() if v.startswith("error")]
    if errors:
        raise ValueError(" | ".join(errors))
