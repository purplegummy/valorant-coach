"""Application use cases shared by CLI and Streamlit."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, replace
from typing import Protocol

from .continuous import (
    Criteria,
    angle_gap,
    context_gaps,
    perspective,
    recent,
    resource_gaps,
    separated,
    shortlist,
)
from .domain import Category, Dataset, Decision, Origin, Video, integer, validate_window
from .evaluation import evaluate
from .opportunities import Opportunity, detect
from .similarity import Report, retrieve
from .tracking import Reading
from .visual import Neighbor, View, rank_views, visual_score


def same_camera_context(query, view):
    s = view.situation
    return bool(
        s
        and query.map
        and query.agent
        and (s.map or "").casefold() == query.map.casefold()
        and (s.agent or "").casefold() == query.agent.casefold()
    )


class Repository(Protocol):
    def store_sides(self, key: str, stamp: str, profile: dict) -> None: ...
    def sides(self, key: str, stamp: str) -> dict | None: ...
    def events(self, key: str, stamp: str) -> list[tuple[Opportunity, View | None]] | None: ...
    def store_events(
        self, key: str, stamp: str, rows: list[tuple[Opportunity, View | None]]
    ) -> None: ...
    def store_views(self, video: Video, stamp: str, rows: list[tuple[int, View]]) -> None: ...
    def views(self, key: str, stamp: str) -> Iterator[tuple[int, View]]: ...
    def snapshot(self) -> Dataset: ...
    def insert(self, videos: tuple[Video, ...], decisions: tuple[Decision, ...]) -> None: ...
    def update(self, decision: Decision) -> None: ...


class Media(Protocol):
    def probe(self, path: str) -> tuple[str, int]: ...
    def frame(self, path: str | None, at: int) -> tuple[int, bytes]: ...
    def clip(self, path: str | None, start: int, end: int) -> bytes: ...


class VisionAdapter(Protocol):
    def proxy_views(
        self, video: Video, moments: list[int], path: str
    ) -> Iterator[tuple[int, View | None, str]]: ...
    def timeline(self, video: Video) -> Iterator[Reading]: ...
    def calibrate_digits(self, examples: list[tuple[Video, int, dict]]) -> dict: ...
    def calibrate_map(self, video: Video, moments: list[int]) -> str: ...
    def observe(self, video: Video, at: int) -> tuple[dict, bytes | None]: ...
    def verify(self, query: Video, at: int, neighbors: list[Neighbor]) -> list[dict]: ...
    def fingerprint(self, video: Video) -> str: ...
    def extract(
        self, video: Video, moments: list[int]
    ) -> Iterator[tuple[int, View | None, str]]: ...


class Coach:
    def __init__(
        self, repo: Repository, media: Media | None = None, vision: VisionAdapter | None = None
    ):
        self.vision = vision
        self.media = media
        self.repo = repo

    def adapter(self) -> Media:
        if not self.media:
            raise ValueError("Media adapter required")
        return self.media

    def register(
        self,
        key: str,
        path: str,
        player: str,
        category: Category,
        map_name: str | None,
        agent: str | None,
        provenance: str,
        url: str | None = None,
        tournament: str | None = None,
        observer: bool = False,
    ):
        source, duration = self.adapter().probe(path)
        v = Video(
            key,
            source,
            player,
            category,
            None if observer else map_name,
            None if observer else agent,
            duration,
            provenance,
            url,
            tournament=tournament,
            observer=observer,
        )
        self.repo.insert((v,), ())
        return v

    def frame(self, key: str, at: int):
        v = self.video(key)
        integer(at, 0, v.duration_ms - 1, "frame timestamp")
        return self.adapter().frame(v.path, at)

    def clip(self, key: str, start: int, end: int):
        v = self.video(key)
        validate_window(start, start, end, v.duration_ms)
        return self.adapter().clip(v.path, start, end)

    def load(self, dataset: Dataset):
        self.repo.insert(dataset.videos, dataset.decisions)

    def export(self) -> Dataset:
        return self.repo.snapshot()

    def decision(self, key: str) -> Decision:
        for d in self.export().decisions:
            if d.id == key:
                return d
        raise ValueError(f"Unknown decision: {key}")

    def query(self, key: str) -> Report:
        return retrieve(self.export(), self.decision(key))

    def video(self, key: str) -> Video:
        for v in self.export().videos:
            if v.id == key:
                return v
        raise ValueError(f"Unknown video: {key}")

    def annotate(self, d: Decision, *, edit: bool = False):
        d.check_source(self.video(d.video_id))
        if not edit:
            self.repo.insert((), (d,))
            return
        old = self.decision(d.id)
        if old.prediction and (old.decision_ms, old.end_ms) != (d.decision_ms, d.end_ms):
            raise ValueError("Save a new window to keep the original prediction aligned")
        self.repo.update(replace(d, label_origin=Origin.MANUAL, prediction=old.prediction))

    def evaluate(self, held_out: set[str], judgments=None):
        return evaluate(self.export(), held_out, judgments)

    def index(
        self,
        key: str,
        step_ms: int = 3000,
        facecam=None,
        hud_ms=None,
        replay: bool | None = None,
        analysis_copy: str | None = None,
    ) -> dict:
        if self.vision is None:
            raise ValueError("Vision adapter required")
        integer(step_ms, 500, 60000, "step_ms")
        video = self.video(key)
        if replay is not None:
            video = replace(video, replay=replay)
        if facecam is not None:
            video = replace(video, facecam=facecam or None)
        if hud_ms is not None:
            video = replace(video, hud_ms=hud_ms or None)
        stamp = self.vision.fingerprint(video)
        if analysis_copy and (not video.observer or step_ms % 200):
            raise ValueError(
                "Analysis copies require an observer VOD and spacing divisible by 200 ms"
            )
        moments = set(
            range(
                min(1100 if video.observer else 1000, video.duration_ms - 1),
                video.duration_ms,
                step_ms,
            )
        )
        moments.update(d.decision_ms for d in self.export().decisions if d.video_id == key)
        rows = []
        reasons = Counter()
        stream = (
            self.vision.proxy_views(video, sorted(moments), analysis_copy)
            if analysis_copy
            else self.vision.extract(video, sorted(moments))
        )
        for at, view, reason in stream:
            reasons[reason] += 1
            if view:
                rows.append((at, view))
        if not rows:
            raise ValueError("No usable views. Check video, overlay and pre-action duration.")
        if stamp != self.vision.fingerprint(video):
            raise ValueError("Source changed while indexing")
        self.repo.store_views(video, stamp, rows)
        return {
            "video_id": key,
            "indexed": len(rows),
            "skipped": len(moments) - len(rows),
            "heuristic_modes": dict(reasons),
        }

    def event_stamp(self, v: Video):
        if not self.vision:
            raise ValueError("Vision adapter required")
        return f"events-v1:{self.vision.fingerprint(v)}:{v.map}:{v.agent}:{v.replay}"

    def scan(self, key: str):
        """Keep trigger discovery independent of periodic view sampling."""
        video = self.video(key)
        if (video.agent or "").casefold() != "omen" or not video.map:
            raise ValueError("Event search currently needs a known map and an Omen POV")
        stamp = self.event_stamp(video)
        readings = list(self.vision.timeline(video))
        if not readings or readings[-1].ms < video.duration_ms - 1000:
            raise ValueError("Incomplete HUD scan. Check the recording.")
        events = detect(readings)
        # End the scored input at the last unchanged HUD observation.
        moments = [e.previous_ms for e in events if e.previous_ms - e.context_start_ms >= 500]
        views = {ms: view for ms, view, _ in self.vision.extract(video, moments)} if moments else {}
        rows = [(e, views.get(e.previous_ms)) for e in events]
        if stamp != self.event_stamp(video):
            raise ValueError("Source changed during HUD scan")
        self.repo.store_events(key, stamp, rows)
        return {
            "video_id": key,
            "samples": len(readings),
            "pov": "calibrated" if video.hud_ms else "unchecked",
            "detected": dict(Counter(e.kind for e in events)),
            "searchable": dict(Counter(e.kind for e, v in rows if v is not None)),
        }

    def event_rows(self, video):
        rows = self.repo.events(video.id, self.event_stamp(video))
        if rows is None:
            raise ValueError(f"Events missing or stale. Run scan for {video.id}.")
        return rows

    def events(self, key):
        return [
            dict(asdict(e), video_id=key, searchable=v is not None)
            for e, v in self.event_rows(self.video(key))
        ]

    def calibrate_digits(self, rows):
        if not isinstance(rows, list) or not 1 <= len(rows) <= 100:
            raise ValueError("Supply 1–100 HUD samples")
        examples = []
        for row in rows:
            if (
                not isinstance(row, list)
                or len(row) != 3
                or not isinstance(row[0], str)
                or not isinstance(row[2], dict)
                or not row[2]
            ):
                raise ValueError("Expected [video ID, milliseconds, HUD labels]")
            key, ms, labels = row
            video = self.video(key)
            integer(ms, 500, video.duration_ms - 1, "HUD sample")
            examples.append((video, ms, labels))
        return self.vision.calibrate_digits(examples)

    def calibrate_sides(self, key, attack_ms, defense_ms):
        video = self.video(key)
        stamp = self.event_stamp(video)
        profile = {}
        for label, ms in (("attack", attack_ms), ("defense", defense_ms)):
            report, _ = self.observe(key, ms)
            normalized = (report["positions"] or {}).get("normalized")
            if not normalized:
                raise ValueError(f"Need an aligned playing minimap for {label}")
            profile[label] = {"ms": ms, "rotation_deg": normalized["rotation_deg"]}
        if angle_gap(profile["attack"]["rotation_deg"], profile["defense"]["rotation_deg"]) < 175:
            raise ValueError("Use a fixed minimap with opposite orientations for each side")
        self.repo.store_sides(key, stamp, profile)
        return profile

    def _continuous_source(self, v):
        stamp = self.event_stamp(v)
        profile = self.repo.sides(v.id, stamp)
        if not profile and not v.observer:
            raise ValueError(f"Missing or stale side calibration for {v.id}. Run calibrate-sides.")
        rows = list(self.repo.views(v.id, self.vision.fingerprint(v)))
        if not rows:
            raise ValueError(f"Missing or stale periodic index for {v.id}. Run index.")
        events = [e for e, _ in self.repo.events(v.id, stamp) or []]
        return profile, [(v, ms, view, recent(events, ms)) for ms, view in rows]

    def continuous(self, key: str, rules: Criteria | None = None):
        rules = rules or Criteria()
        query = self.video(key)
        if not query.map or not query.agent:
            raise ValueError("A known map and agent are required")
        profile, queries = self._continuous_source(query)
        profiles = {}
        pool = []
        skipped = []
        category = Category.SYNTHETIC if query.category == Category.SYNTHETIC else Category.EXPERT
        for v in self.export().videos:
            if (
                not v.eligible_reference(category == Category.SYNTHETIC)
                or v.id == key
                or not v.observer
                and (v.map != query.map or v.agent != query.agent)
                or v.path == query.path
                or query.source_url
                and query.source_url == v.source_url
            ):
                continue
            try:
                profiles[v.id], rows = self._continuous_source(v)
                pool.extend(
                    row for row in rows if not v.observer or same_camera_context(query, row[2])
                )
            except (OSError, ValueError) as error:
                skipped.append([v.id, str(error)])
        pending = []
        states = {(v.id, at): view.situation for v, at, view, _ in pool}
        for _, ms, view, history in queries:
            for n in shortlist(view, history, pool, rules):
                gaps = context_gaps(view.situation, states[n.source.id, n.at_ms], rules)
                pending.append((ms, n, gaps))
        pending.sort(
            key=lambda x: (bool(x[2]), -x[1].similarity.score, x[0], x[1].source.id, x[1].at_ms)
        )
        cache = {}

        def read(v, at):
            if (v.id, at) not in cache:
                observation, _ = self.vision.observe(v, at)
                cache[v.id, at] = (
                    (observation.get("positions") or {}).get("resources", {}),
                    perspective(profile if v.id == key else profiles[v.id], observation),
                )
            return cache[v.id, at]

        screened = []
        for ms, n, gaps in pending:
            query_hud, left = read(query, ms)
            if not left:
                continue
            if n.source.observer:
                state = states[n.source.id, n.at_ms]
                if state.side == left[0]:
                    screened.append(
                        (
                            ms,
                            n,
                            gaps + ["Observer HUD only · facing and enemy visibility unknown"],
                            left,
                            (state.side, None),
                        )
                    )
                continue
            match_hud, right = read(n.source, n.at_ms)
            if not right or left[0] != right[0] or angle_gap(left[1], right[1]) > rules.max_turn:
                continue
            gaps = gaps + resource_gaps(query_hud, match_hud, rules)
            screened.append((ms, n, gaps, left, right))
        pairs = []
        for ms, n, gaps, left, right in sorted(
            screened, key=lambda row: (bool(row[2]), -row[1].similarity.score)
        ):
            if not separated(ms, n, pairs, rules):
                continue
            check = self.vision.verify(query, ms, [n])[0]
            if not n.source.observer and (
                check["status"] != "aligned features" or check.get("inliers", 0) < rules.min_inliers
            ):
                continue
            pairs.append(
                dict(
                    query_ms=ms,
                    context_gaps=gaps,
                    source=n.source.id,
                    at_ms=n.at_ms,
                    similarity=asdict(n.similarity),
                    geometry=check,
                    side=left[0],
                    facing_deg=[left[1], right[1]],
                )
            )
        return dict(
            query=key,
            query_windows=len(queries),
            expert_windows=len(pool),
            shortlisted=len(pending),
            criteria=asdict(rules),
            skipped=skipped,
            pairs=[pair for pair in pairs if not pair["context_gaps"]],
            location_only=[pair for pair in pairs if pair["context_gaps"]],
            query_pov="calibrated" if query.hud_ms else "unchecked",
            experimental=True,
            synthetic=category == Category.SYNTHETIC,
        )

    def calibrate_map(self, key: str, moments: list[int]):
        if self.vision is None:
            raise ValueError("Vision adapter required")
        video = self.video(key)
        if not video.map:
            raise ValueError("Choose a recording with known map")
        if len(set(moments)) < 3 or len(moments) > 15:
            raise ValueError("Supply 3–15 distinct timestamps")
        for at in moments:
            integer(at, 500, video.duration_ms - 1, "calibration moment")
        return self.vision.calibrate_map(video, sorted(set(moments)))

    def observe(self, key: str, at: int) -> tuple[dict, bytes | None]:
        if self.vision is None:
            raise ValueError("Vision adapter required")
        video = self.video(key)
        integer(at, 500, video.duration_ms - 1, "moment (ms)")
        return self.vision.observe(video, at)

    def visual(
        self, key: str, at: int, *, same_video: bool = False, scene_only: bool = False
    ) -> dict:
        if self.vision is None:
            raise ValueError("Vision adapter required")
        query = self.video(key)
        integer(at, 500, query.duration_ms - 1, "moment (ms)")
        _, view, mode = next(self.vision.extract(query, [at]))
        if view is None:
            raise ValueError(f"POV check: {mode}. Choose a clear playing moment away from cuts.")
        data = self.export()
        synthetic = query.category == Category.SYNTHETIC
        matches = []
        skipped = []
        blocked = [(max(0, at - 1000), at + 1500)]
        bookmarks = {}
        for d in data.decisions:
            bookmarks.setdefault((d.video_id, d.decision_ms), []).append(d.id)
            if d.video_id == key and d.decision_ms == at:
                blocked.append((d.start_ms, d.end_ms))
        for v in data.videos:
            if same_video:
                if v.id != key:
                    continue
            elif v.id == key or not v.eligible_reference(synthetic):
                continue
            if query.map and v.map and v.map != query.map:
                skipped.append([v.id, f"Map differs ({v.map} vs {query.map})"])
                continue
            if query.agent and v.agent and v.agent != query.agent:
                skipped.append([v.id, f"Agent differs ({v.agent} vs {query.agent})"])
                continue
            try:
                stamp = self.vision.fingerprint(v)
            except (OSError, ValueError) as error:
                skipped.append([v.id, str(error)])
                continue
            found = False
            for ms, candidate in self.repo.views(v.id, stamp):
                found = True
                if v.id == key and any(
                    ms - 1000 < end and start < ms + 1500 for start, end in blocked
                ):
                    continue
                if v.observer and not same_camera_context(query, candidate):
                    continue
                score = visual_score(view, candidate, scene_only=scene_only)
                if score:
                    matches.append(
                        Neighbor(
                            v, ms, candidate.times, score, tuple(bookmarks.get((v.id, ms), []))
                        )
                    )
            if not found:
                skipped.append([v.id, "Index missing or stale. Run index."])
        return self._report(query, at, view, mode, matches, skipped)

    def opportunity(self, key: str, event_ms: int, *, limit: int = 5) -> dict:
        """Search only other sources with the same detected trigger and known map/agent."""
        integer(limit, 1, 5, "result limit")
        query = self.video(key)
        selected = next(
            ((e, view) for e, view in self.event_rows(query) if e.event_ms == event_ms), None
        )
        if not selected:
            raise ValueError("Choose an event timestamp from the scan")
        trigger, view = selected
        if view is None:
            raise ValueError("Event detected but no usable pre-event view")
        matches, skipped = [], []
        category = Category.SYNTHETIC if query.category == Category.SYNTHETIC else Category.EXPERT
        for v in self.export().videos:
            if (
                v.id == key
                or not v.eligible_reference(category == Category.SYNTHETIC)
                or not query.map
                or not query.agent
            ):
                continue
            if query.map != v.map or query.agent != v.agent:
                continue
            if v.path == query.path or (query.source_url and query.source_url == v.source_url):
                continue
            try:
                rows = self.event_rows(v)
            except (OSError, ValueError) as error:
                skipped.append([v.id, str(error)])
                continue
            for event, candidate in rows:
                if event.kind != trigger.kind or candidate is None:
                    continue
                score = visual_score(view, candidate, history=(trigger.recent, event.recent))
                if score:
                    matches.append(
                        Neighbor(v, event.previous_ms, candidate.times, score, event=event)
                    )
        report = self._report(
            query, trigger.previous_ms, view, trigger.pov, matches, skipped, limit
        )
        report["event"] = asdict(trigger)
        report["limitation"] = (
            "Heuristic HUD transitions. Ranked on earlier frames only. A matching trigger does not establish the same choice."
        )
        return report

    def _report(self, query, at, view, mode, matches, skipped, limit=5):
        top = rank_views(matches)[:limit]
        checks = self.vision.verify(query, at, top)
        results = [
            dict(
                asdict(m),
                window=m.window,
                geometry=g,
                observation=self.vision.observe(m.source, m.at_ms)[0],
            )
            for m, g in zip(top, checks, strict=True)
        ]
        return {
            "experimental": True,
            "synthetic": query.category == Category.SYNTHETIC,
            "query": query.id,
            "moment_ms": at,
            "sample_ms": view.times,
            "flow_px": view.flow,
            "heuristic_mode": mode,
            "observation": self.vision.observe(query, at)[0],
            "compared": len(matches),
            "skipped": skipped,
            "matches": results,
            "limitation": "Heuristic scene and available HUD evidence only. Side, zone, intent and tactical equivalence are unverified.",
        }
