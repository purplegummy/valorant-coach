"""Build local observer excerpts without importing the outcome or estimation pipeline."""

from dataclasses import replace

from .action_features import derive_features
from .clip_events import actor_side, events
from .domain import integer
from .position_features import summarize_positions, utility_by_type
from .position_tracks import estimated_distances, position_tracks


def visible(row):
    """Suppress non-personal interaction banners even if a reader returns one."""
    if row is None:
        return None
    allowed = {"plant": ("attack", "clock"), "defuse": ("defense", "planted")}
    if not row.personal or allowed.get(row.progress) != (row.actor.split()[0], row.phase):
        return replace(row, progress=None, full=False, personal=False)
    return row


def observation(row):
    # Explicit projection. An extra field in a broadcast adapter must never automatically
    # become part of a player's information set.
    side, agent = row.actor.split(" ", 1)
    return dict(
        ms=row.ms,
        segment=row.segment,
        map=row.map_name,
        agent=agent,
        side=side,
        phase=row.phase,
        clock_seconds=row.clock,
        score_columns=row.score,
        health=row.health,
        armor=row.armor,
        charges=row.charges,
        indicators=row.indicators,
        ammo=row.ammo,
        own_xy=row.xy,
        teammate_xy=row.teammate_xy,
        teammates_alive=row.teammates_alive,
        enemies_alive=row.enemies_alive,
        personal_interaction=row.progress,
        public_feed=row.feed,
        sampled_ms=row.sampled_ms,
    )


def areas(spec, refs):
    """A polygon in a different team's calibration can put the player on the opposite site."""
    if not isinstance(spec, dict):
        raise ValueError("Expected map areas by reference key")
    result = {}
    for name, ref in refs.items():
        polygons = spec.get(ref.key, {})
        if not isinstance(polygons, dict):
            raise ValueError("Expected area names and polygons")
        for label, points in polygons.items():
            if (
                not label.strip()
                or not isinstance(points, list)
                or len(points) < 3
                or any(
                    not isinstance(p, list)
                    or len(p) != 2
                    or any(type(n) not in (float, int) or not 0 <= n <= 1 for n in p)
                    for p in points
                )
            ):
                raise ValueError("Expected named polygons with normalized coordinates")
        if polygons:
            result[name] = polygons
    return result


def _last_attacker(rows, actions):
    """Resolve a missing roster after a corroborated last-attacker kill, never before it."""
    indices = {r.ms: i for i, r in enumerate(rows) if r}
    losses = [a for a in actions if a["type"] in ("kill", "death", "public_elimination")]
    resolved = set()
    for index, action in enumerate(losses):
        ms = action["ms"]
        if action["type"] != "kill" or ms not in indices:
            continue
        i = indices[ms]
        now = rows[i]
        onset = action["evidence"]["first_seen_ms"]
        if (
            actor_side(now.actor) != "defense"
            or actor_side(action["evidence"]["victim"]) != "attack"
            or action["player"] != now.actor
            or action["segment"] != now.segment
            or action["map_name"] != now.map_name
            or not now.score
            or now.phase != "planted"
            or not 0 < ms - onset < 500
        ):
            continue
        # Two independent, recent map readings before the first feed display.
        # A held value between map ticks cannot count twice.
        support = []
        for j in range(i - 1, -1, -1):
            r = rows[j]
            if (
                not r
                or r.segment != now.segment
                or r.actor != now.actor
                or r.phase != now.phase
                or r.score != now.score
                or r.map_name != now.map_name
                or onset - r.ms > 750
                or rows[j + 1].ms - r.ms >= 500
            ):
                break
            if r.ms >= onset or (r.sampled_ms and r.sampled_ms.get("map") != r.ms):
                continue
            if r.enemies_alive != 1 or r.teammates_alive is None:
                break
            support.append(r)
            if len(support) == 2:
                break
        if len(support) != 2 or support[0].teammates_alive != support[1].teammates_alive:
            continue
        if index and losses[index - 1]["ms"] >= support[1].ms:
            continue
        allies = support[0].teammates_alive
        next_loss = losses[index + 1]["ms"] if index + 1 < len(losses) else None
        last = ms
        for j in range(i, len(rows)):
            r = rows[j]
            if not r or r.segment != now.segment:
                break
            if (
                r.ms - ms > 5000
                or r.ms - last >= 500
                or (next_loss is not None and r.ms >= next_loss)
                or r.actor != now.actor
                or r.map_name != now.map_name
                or r.phase != now.phase
                or r.score != now.score
                or r.teammates_alive not in (None, allies)
                or r.enemies_alive not in (None, 0)
                or r.defused
            ):
                break
            last = r.ms
            if r.teammates_alive is None and r.enemies_alive is None:
                rows[j] = replace(r, teammates_alive=allies, enemies_alive=0)
                resolved.add(r.ms)
    return resolved


def confirmed_slots(rows):
    """Require two real HUD ticks to use a slot's visible state as a model input."""
    prior = None
    steady = {}
    for row in rows:
        if not row:
            prior = None
            steady = {}
            continue
        if not row.sampled_ms or row.sampled_ms.get("hud") == row.ms:
            valid = (
                prior
                and prior.actor == row.actor
                and prior.segment == row.segment
                and prior.map_name == row.map_name
                and prior.score == row.score
                and 0 < row.ms - prior.ms <= 300
            )
            steady = {
                k: v if valid and prior.charges.get(k) == v else None
                for k, v in row.charges.items()
            }
            prior = row
        yield (
            steady
            if prior
            and prior.actor == row.actor
            and prior.segment == row.segment
            and row.ms - prior.ms <= 300
            else {}
        )


def describe(rows, zones, config, public_reads=None, team_events=None):
    rows = [visible(r) for r in rows]
    actions = events(rows, zones)
    if public_reads is not None:
        from .public_feed import merge_eliminations

        public_reads = list(public_reads)
        actions = merge_eliminations(actions, public_reads)
    resolved = _last_attacker(rows, actions)
    summaries = derive_features(rows, actions, public_reads)
    if team_events:
        actions = sorted(actions + team_events, key=lambda e: e["ms"])
    observations = []
    for r, summary, tracking, slots in zip(
        (r for r in rows if r), summaries, position_tracks(rows), confirmed_slots(rows), strict=True
    ):
        summary.update(summarize_positions(r, zones.get(r.map_name, {}), config.get("sites", [])))
        summary["utility"] = utility_by_type(replace(r, charges=slots), config.get("utility", {}))
        summary["confirmed_ready"] = (
            sum(v > 0 for v in slots.values()) if slots and None not in slots.values() else None
        )
        obs = observation(r)
        obs["availability"] = {k: bool(v) if v is not None else None for k, v in slots.items()}
        obs["tracking"] = tracking
        summary.update(estimated_distances(r, tracking, summary))
        if r.ms in resolved:
            obs["roster_evidence"] = "last_attacker_kill"
            summary["alive_advantage"] = 1 + r.teammates_alive
        observations.append(obs)
    return dict(areas=zones, observations=observations, features=summaries, events=actions)


def extract_actions(coach, vision, source, start, end, config, regions):
    video = coach.video(source)
    if not video.observer or not video.eligible_reference():
        raise ValueError("Select a registered tournament observer recording")
    integer(start, 0, video.duration_ms - 1, "start_ms")
    integer(end, start + 1, video.duration_ms, "end_ms")
    if not isinstance(config, dict):
        raise ValueError("Expected a HUD configuration object")
    profile = vision.broadcast(video)
    zones = areas(regions, profile.refs)
    from .action_reader import read_actions

    public = []
    team_events = []
    rows = read_actions(
        video, profile, start, end, config, public_reads=public, team_events=team_events
    )
    return dict(
        source=source,
        tournament=video.tournament,
        url=video.source_url,
        start_ms=start,
        end_ms=end,
        origin="heuristic",
        references={k: v.key for k, v in profile.refs.items()},
        **describe(rows, zones, config, public, team_events),
    )
