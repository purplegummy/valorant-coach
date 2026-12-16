"""Run locally with streamlit run app.py."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import streamlit as st

from valorant_coach.domain import Action, Category, Cover, Decision, Side, Spike, State, Weapon
from valorant_coach.service import Coach
from valorant_coach.storage import SQLite
from valorant_coach.video import LocalMedia
from valorant_coach.vision import Vision

ERRORS = (ValueError, OSError, sqlite3.Error)


def registration(coach):
    with st.sidebar.expander("Register local MP4"):
        with st.form("register"):
            path = st.text_input("Local MP4 path")
            player = st.text_input("Player")
            category = st.selectbox(
                "Category", [Category.USER, Category.EXPERT, Category.SYNTHETIC]
            )
            map_name = st.text_input("Map", "Ascent")
            agent = st.text_input("Agent")
            provenance = st.text_input("Provenance / permission")
            url = st.text_input("Source URL (optional)")
            event = st.text_input("Confirmed tournament name (expert references only)")
            locked = st.checkbox(
                "Tournament footage is a fixed player POV without observer overlays"
            )
            if st.form_submit_button("Register"):
                try:
                    coach.register(
                        uuid4().hex,
                        path.strip(),
                        player.strip(),
                        category,
                        map_name.strip() or None,
                        agent.strip() or None,
                        provenance.strip(),
                        url.strip() or None,
                        event.strip() or None,
                        bool(event.strip() and not locked),
                    )
                    st.success("Registered")
                except ERRORS as e:
                    st.error(str(e))


def play(coach, v, start, end, key):
    if v.path and st.button("Play window", key=key):
        try:
            st.video(coach.clip(v.id, start, end))
        except ERRORS as e:
            st.warning(str(e))


def annotate(coach, v, d):
    state = d.state if d else State(map=v.map, agent=v.agent)
    key = f"{v.id}/{d.id if d else 'new'}"
    a, b, c = st.columns(3)
    start = a.number_input("Start (ms)", 0, value=d.start_ms if d else 0, key=key + "start")
    at = b.number_input(
        "Decision (ms)",
        0,
        value=d.decision_ms if d else min(1000, v.duration_ms - 1),
        key=key + "at",
    )
    end = c.number_input(
        "End (ms)", 0, value=d.end_ms if d else min(3000, v.duration_ms), key=key + "end"
    )
    if v.path:
        if st.button("Inspect pre-action frame"):
            try:
                timestamp, png = coach.frame(v.id, max(0, at - 1))
                if timestamp >= at:
                    st.warning("No earlier frame. Move the decision time forward.")
                else:
                    st.image(png, caption=f"{timestamp} ms")
            except ERRORS as e:
                st.warning(str(e))
        play(coach, v, start, end, "preview")
    else:
        st.caption("Metadata-only synthetic example")
    st.subheader("Pre-action state")
    st.caption("Use only what was known before the decision. Leave unknowns blank.")

    def choice(label, options, value):
        items = [None, *options]
        return st.selectbox(
            label,
            items,
            index=items.index(value),
            key=key + label,
            format_func=lambda x: "Unknown" if x is None else str(x),
        )

    with st.form("annotation" + key):
        left, right = st.columns(2)
        with left:
            map_name = st.text_input("State map", state.map or "", disabled=bool(v.map))
            side = choice("Side", Side, state.side)
            zone = st.text_input("Zone", state.zone or "")
            agent = st.text_input("State agent", state.agent or "", disabled=bool(v.agent))
            weapon = choice("Weapon class", Weapon, state.weapon_class)
            cover = choice("Cover context", Cover, state.cover_context)
        with right:
            allies = st.number_input("Allies alive including POV", 0, 5, value=state.allies_alive)
            enemies = st.number_input("Enemies alive", 0, 5, value=state.enemies_alive)
            clock = st.number_input("Round seconds left", 0, 100, value=state.round_time_s)
            spike = choice("Spike status", Spike, state.spike_status)
            threat = choice("Visible threat", [True, False], state.visible_threat)
            rnd = st.number_input("Round", min_value=1, value=d.round if d else None, step=1)
        st.subheader("Observed action (optional)")
        st.caption("Leave unknown to retrieve matches without an action label.")
        action = st.selectbox(
            "Action", list(Action), index=list(Action).index(d.action if d else Action.UNKNOWN)
        )
        evidence = st.text_input(
            "Evidence (comma-separated ms)", ", ".join(map(str, d.evidence_ms)) if d else ""
        )
        outcome = st.text_input("Outcome (excluded from scoring)", (d.outcome or "") if d else "")
        notes = st.text_input("Notes / ambiguity", (d.notes or "") if d else "")
        reviewed = st.checkbox("Reviewed", value=d.reviewed if d else False)
        if st.form_submit_button("Save annotation", type="primary"):
            try:
                state = State(
                    map_name.strip() or None,
                    side,
                    zone.strip() or None,
                    agent.strip() or None,
                    weapon,
                    allies,
                    enemies,
                    clock,
                    spike,
                    threat,
                    cover,
                )
                entry = Decision(
                    d.id if d else uuid4().hex,
                    v.id,
                    start,
                    at,
                    end,
                    state,
                    action,
                    reviewed=reviewed,
                    round=rnd,
                    outcome=outcome.strip() or None,
                    evidence_ms=tuple(int(i) for i in evidence.split(",") if i.strip()),
                    notes=notes.strip() or None,
                )
                coach.annotate(entry, edit=bool(d))
                st.session_state.saved = entry.id
                st.rerun()
            except ERRORS as e:
                st.error(str(e))


def display(value):
    return "Unknown" if value is None else str(value)


def review(coach, query):
    report = coach.query(query.id)
    st.header("Comparable decisions")
    st.caption(report.limitation)
    if not report.matches:
        st.info("No matches. Check map, side, zone and shared fields (at least 50% weight).")
        return
    st.text(
        f"{len(report.matches)} matches · {report.denominator} reviewed known · "
        f"{report.unknown_count} unknown · {report.unreviewed_count} unreviewed"
    )
    st.json(report.counts)
    for rank, m in enumerate(report.matches, 1):
        d, v, score = m.decision, m.source, m.similarity
        with st.container(border=True):
            st.subheader(
                f"{rank}. {d.action} · {score.score:.1%} similarity · {score.coverage:.1%} coverage"
            )
            st.text(
                f"{v.category} · {v.player} · {v.id} · {d.id}\n"
                f"{d.start_ms}–{d.end_ms} ms · decision {d.decision_ms} ms · "
                f"{d.label_origin} · {'reviewed' if d.reviewed else 'unreviewed'}"
            )
            st.text("\n".join(x for x in [v.path, v.source_url, v.provenance] if x))
            play(coach, v, d.start_ms, d.end_ms, "play" + d.id)
            with st.expander("State and score contributions"):
                st.caption(
                    "Same map, side and zone. Points sum to the similarity percentage before rounding."
                )
                st.table(
                    [
                        {
                            "Field": name.replace("_", " "),
                            "Query": display(getattr(query.state, name)),
                            "Match": display(getattr(d.state, name)),
                            "Points": "Missing" if points is None else f"{100 * points:.2f}",
                        }
                        for name, points in score.contributions.items()
                    ]
                )
                st.text(f"Evidence (ms) {list(d.evidence_ms)}")


def index_panel(coach, v):
    with st.expander("Index this video and configure HUD"):
        st.caption(
            "Only named tournament sources enter the reference library. Indexing a long VOD can take several minutes."
        )
        step = st.number_input("Spacing (ms)", 500, 60000, 1000, 500)
        mask = st.text_input(
            "Facecam left, top, right, bottom (%)",
            ", ".join(map(str, v.facecam or ())),
            key="mask" + v.id,
        )
        hud = st.text_input(
            "HUD references in ms (own icons, switch player, buy phase)",
            ", ".join(map(str, v.hud_ms or ())),
            key="hud" + v.id,
        )
        st.caption("Optional for standard 16:9 recordings. Blank references disable POV filtering.")
        replay = st.checkbox("Replay with extra information", value=v.replay, key="replay" + v.id)
        if st.button("Build visual index"):
            try:
                with st.spinner("Sampling local video…"):
                    result = coach.index(
                        v.id,
                        step,
                        [int(x) for x in mask.split(",") if x.strip()],
                        [int(x) for x in hud.split(",") if x.strip()],
                        replay,
                    )
                st.session_state.pop("visual_result", None)
                for k in list(st.session_state):
                    if k.startswith("positions-") and k.endswith("-data"):
                        del st.session_state[k]
                st.json(result)
            except ERRORS as e:
                st.error(str(e))


def position_panel(coach, vid, at, key):
    if st.button("Read positions", key=key):
        try:
            with st.spinner("Reading HUD and minimap…"):
                report, png = coach.observe(vid, at)
                st.session_state[key + "-data"] = (vid, at, report, png)
        except ERRORS as e:
            st.warning(str(e))
    saved = st.session_state.get(key + "-data")
    if not saved or saved[:2] != (vid, at):
        return
    _, _, report, png = saved
    info = report["positions"]
    st.caption(f"Visual estimates · POV {report['pov']} · sampled at {report['sample_ms']} ms")
    if not info:
        st.info(report["reason"])
        return
    a, b, c = st.columns(3)
    if info.get("agent"):
        st.caption(
            " · ".join(
                str(info.get(k) or "Unknown") for k in ("map", "agent", "side", "team_color")
            )
        )
    if info.get("resources"):
        with st.expander("Visible HUD readings"):
            st.json(info["resources"])
    a.metric("Teammates alive", display(info["teammates_alive"]))
    b.metric("Unresolved positions", display(info["unresolved_teammates"]))
    c.metric("Enemies alive", display(info["enemies_alive"]))
    if info.get("phase"):
        st.caption(
            "Round HUD · " + ("Spike planted" if info["phase"] == "planted" else "Timer visible")
        )
    if info["nearby_pairs"]:
        st.info("Nearby teammate markers may overlap. Missing positions remain unknown.")
    if info["map_obstructed"]:
        st.info("Overlay obscures the minimap. Map positions unavailable.")
    elif not info["own_xy"]:
        st.caption("POV marker unresolved.")
    if info["replay"]:
        st.caption("Replay mode hides enemy estimates from the map and scene.")
    st.image(
        png,
        caption="Pink · POV    Cyan · teammate    White · possible group    Red · enemy map candidate    Orange · possible on-screen enemy",
    )
    st.caption(
        "Empty detections do not establish absence. A map marker alone cannot confirm visibility."
    )
    if info.get("normalized"):
        st.image(
            vision.reference_for(info.get("map") or coach.video(vid).map).preview(
                info["normalized"]
            ),
            width=340,
            caption="Map reference · normalized positions",
        )
        st.caption(
            "Coordinates range from 0 to 1. Compare only observations with the same reference ID."
        )
    elif info.get("alignment_issue"):
        st.caption(info["alignment_issue"])
    with st.expander("Pixel coordinates and evidence"):
        st.caption(
            "Marker x,y values start at the upper-left of the map crop. Screen boxes use x,y,width,height in a 1280×720 frame."
        )
        st.json(report)


def observed_context(report):
    info = report["positions"]
    if not info:
        return report.get("reason", "Unknown")
    positions = info["teammate_xy"]
    markers = len(positions) if positions is not None else "unknown"
    return (
        f"Teammates alive {display(info['teammates_alive'])} · markers {markers} · "
        f"enemies alive {display(info['enemies_alive'])}"
    )


def event_label(event):
    ms = event["event_ms"]
    name = event["kind"].replace("_", " ").capitalize()
    return f"{ms // 60000}:{ms // 1000 % 60:02d}.{ms % 1000:03d} · {name} · {event['before']} → {event['after']}"


def opportunity_search(coach, v):
    st.subheader("Decision opportunities")
    st.caption(
        "Estimated HUD changes at 4 samples per second. The score uses only earlier footage."
    )
    if not v.hud_ms:
        st.warning("POV unchecked. Spectator footage or edits can produce false events.")
    if st.button("Scan this recording"):
        st.session_state.pop("event_result", None)
        with st.spinner("Scanning HUD and preparing event views…"):
            st.json(coach.scan(v.id))
    try:
        events = coach.events(v.id)
    except ValueError as error:
        st.info(str(error))
        return
    if not events:
        st.info("No stable changes detected.")
        return
    usable = [e for e in events if e["searchable"]]
    st.caption(f"{len(usable)} searchable of {len(events)} detected · {v.id}")
    with st.expander("All detections and evidence"):
        st.dataframe([dict(e, before=str(e["before"]), after=str(e["after"])) for e in events])
    if not usable:
        return
    kind = st.selectbox(
        "Trigger",
        list(dict.fromkeys(e["kind"] for e in usable)),
        format_func=lambda k: k.replace("_", " ").capitalize(),
    )
    selected = st.selectbox(
        "Event", [e for e in usable if e["kind"] == kind], format_func=event_label
    )
    at = selected["event_ms"]
    st.caption(
        f"Last unchanged at {selected['previous_ms']} ms · confirmed at {selected['confirmed_ms']} ms"
    )
    play(coach, v, max(0, at - 2000), min(v.duration_ms, at + 2000), "event-preview")
    position_panel(coach, v.id, selected["previous_ms"], "event-positions")
    if st.button("Find matching events", type="primary"):
        with st.spinner("Comparing earlier views from the same trigger…"):
            st.session_state.event_result = (v.id, at, coach.opportunity(v.id, at))
    saved = st.session_state.get("event_result")
    if saved and saved[:2] == (v.id, at):
        show_matches(coach, v, saved[2])


def visual_search(coach, v, d):
    st.subheader("Find similar views")
    st.caption(
        "Uses the half second before your moment. No action label required. Index each source once."
    )
    if v.category == Category.SYNTHETIC:
        st.info("Synthetic test footage")
    index_panel(coach, v)
    if v.duration_ms <= 500:
        st.warning("Need more than half a second of video.")
        return
    at = st.number_input(
        "Moment (ms)",
        500,
        v.duration_ms - 1,
        max(500, d.decision_ms) if d else min(15000, v.duration_ms - 1),
        step=100,
        key="moment" + v.id + (d.id if d else ""),
    )
    st.caption(f"Source time {at // 60000}:{at // 1000 % 60:02d}.{at % 1000:03d}")
    same = st.checkbox("Search only within this recording")
    play(coach, v, max(0, at - 1000), min(at + 1500, v.duration_ms), "user-preview")
    position_panel(coach, v.id, at, "positions-query")
    scene_only = st.checkbox("Compare scene only (ignore minimap and HUD)")
    request = (v.id, at, same, scene_only)
    if st.button("Find similar views", type="primary"):
        st.session_state.pop("visual_result", None)
        try:
            with st.spinner("Comparing views…"):
                result = coach.visual(v.id, at, same_video=same, scene_only=scene_only)
                st.session_state.visual_result = (request, result)
        except ERRORS as e:
            st.error(str(e))
    saved = st.session_state.get("visual_result")
    if not saved or saved[0] != request:
        return
    show_matches(coach, v, saved[1])


def show_matches(coach, v, result):
    st.text(f"{result['compared']} windows compared · query POV {result['heuristic_mode']}")
    st.caption(result["limitation"])
    for vid, reason in result["skipped"]:
        st.text(f"{vid} · {reason}")
    if not result["matches"]:
        st.info(
            "No matching triggers. Scan an expert recording with the same map and agent."
            if result.get("event")
            else "No comparable indexed views. Check the source index, agent and map."
        )
        return
    try:
        query_ts, preview = coach.frame(v.id, result["sample_ms"][-1])
        for rank, match in enumerate(result["matches"], 1):
            source = match["source"]
            detail = match["geometry"]
            score = match["similarity"]
            pov = "likely playing" if source["hud_ms"] else "unchecked"
            st.subheader(f"{rank}. Visual score {score['score']:.3f}")
            if len(score["components"]) > 1:
                st.caption(
                    "Similarity points · "
                    + " · ".join(
                        f"{name.replace('_', ' ')} {score['contributions'][name] * 100:.1f}"
                        if value is not None
                        else f"{name.replace('_', ' ')} unknown"
                        for name, value in score["components"].items()
                    )
                )
            else:
                st.caption("Scene only")
            if match.get("event"):
                st.write(event_label(match["event"]))
            st.text(
                f"{source['player']} · {source['id']} · view cutoff {match['at_ms']} ms · POV {pov}"
            )
            st.text(source["path"])
            st.caption(
                f"Scene check · {detail['status']} · {detail.get('inliers', 0)} aligned points. This cannot confirm the zone."
            )
            a, b = st.columns(2)
            a.image(preview, caption=f"Query · {query_ts} ms")
            match_ts, png = coach.frame(source["id"], match["times"][-1])
            b.image(png, caption=f"Match · {match_ts} ms")
            a.caption(observed_context(result["observation"]))
            b.caption(observed_context(match["observation"]))
            play(coach, coach.video(source["id"]), *match["window"], "view" + str(rank))
            position_panel(coach, source["id"], match["at_ms"], "positions-" + str(rank))
            with st.expander("Visual evidence"):
                st.json(match)
    except ERRORS as e:
        st.warning(str(e))


def continuous_search(coach, v):
    st.subheader("Close matches")
    st.caption(
        "Compare indexed moments across the whole clip. Recent events supply context. Weak pairs are skipped."
    )
    with st.expander("Prepare a recording"):
        st.write(
            "Build the visual index first. Use a fixed minimap that flips when sides change. Pick a clear playing moment from each side."
        )
        attack = st.number_input("Known attack moment (ms)", min_value=500, key="attack-" + v.id)
        defense = st.number_input("Known defense moment (ms)", min_value=500, key="defense-" + v.id)
        if st.button("Calibrate sides"):
            st.json(coach.calibrate_sides(v.id, attack, defense))
            st.session_state.pop("close_matches", None)
    if st.button("Compare whole clip", type="primary"):
        st.session_state.pop("close_matches", None)
        with st.spinner("Checking map positions, facing and scene alignment…"):
            st.session_state.close_matches = coach.continuous(v.id)
    report = st.session_state.get("close_matches")
    if not report or report["query"] != v.id:
        return
    st.write(
        f"{len(report['pairs'])} pairs · {report['query_windows']} query windows · {report['expert_windows']} expert windows · query POV {report['query_pov']}"
    )
    for key, reason in report["skipped"]:
        st.caption(f"{key} · {reason}")
    visible = report["pairs"]
    if not visible:
        st.info("No close matches passed all checks.")
    if report["location_only"] and st.checkbox("Inspect location-only matches"):
        visible = visible + report["location_only"]
    for i, pair in enumerate(visible):
        if pair["context_gaps"]:
            st.warning("Location only · " + " · ".join(pair["context_gaps"]))
        st.subheader(
            f"{i + 1}. {pair['side'].capitalize()} · {pair['similarity']['score']:.1%} similarity"
        )
        for col, key, at, angle in zip(
            st.columns(2),
            [v.id, pair["source"]],
            [pair["query_ms"], pair["at_ms"]],
            pair["facing_deg"],
            strict=True,
        ):
            with col:
                st.image(
                    coach.frame(key, at - 100)[1],
                    caption=f"{key} · {at} ms · "
                    + (f"estimated {angle:.0f}°" if angle is not None else "facing unknown"),
                )
                play(
                    coach,
                    coach.video(key),
                    max(0, at - 2000),
                    min(coach.video(key).duration_ms, at + 2000),
                    f"pair-{i}-{key}",
                )
        with st.expander("Match evidence"):
            st.json(pair)


def page(coach):
    st.title("POV decision review")
    st.warning(
        "Experimental retrieval. No gameplay accuracy established. Replay outlines and overlays can affect matches."
    )
    registration(coach)
    data = coach.export()
    if not data.videos:
        st.info("Register a permitted MP4 in the sidebar or import the demo with the CLI.")
        return
    videos = {v.id: v for v in sorted(data.videos, key=lambda v: v.category != Category.USER)}
    vid = st.sidebar.selectbox(
        "Video",
        list(videos),
        format_func=lambda k: f"{videos[k].category} · {videos[k].player} · {k}",
    )
    v = videos[vid]
    st.text(
        f"{v.player} · {v.map or 'Unknown map'} · {v.agent or 'Unknown agent'} · {v.duration_ms} ms\n{v.path or v.provenance}"
    )
    choices = {d.id: d for d in data.decisions if d.video_id == vid}
    if "saved" in st.session_state:
        st.session_state["selection" + vid] = st.session_state.pop("saved")
        st.success("Annotation saved")
    selected = st.sidebar.selectbox(
        "Decision",
        [*choices, None],
        key="selection" + vid,
        format_func=lambda k: f"{choices[k].decision_ms} ms · {k}" if k else "New annotation",
    )
    d = choices.get(selected)
    if v.path:
        mode = st.sidebar.radio(
            "Search mode",
            ["Visual search", "Close matches", "Decision opportunities", "Annotated state"],
        )
        if mode in ("Decision opportunities", "Close matches"):
            try:
                if mode == "Close matches":
                    continuous_search(coach, v)
                else:
                    opportunity_search(coach, v)
            except ERRORS as error:
                st.error(str(error))
            return
        if mode == "Visual search":
            visual_search(coach, v, d)
            return
    annotate(coach, v, d)
    if d:
        st.caption("Matches use the last saved state.")
        review(coach, d)


st.set_page_config(page_title="POV decision review", layout="centered")
db = Path(os.environ.get("COACH_DB", "data/coach.sqlite"))
with closing(SQLite(db)) as repo:
    vision = Vision(db)
    page(Coach(repo, LocalMedia(), vision))
