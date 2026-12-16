"""Controlled HUD transitions, not labeled gameplay."""

from contextlib import closing
from dataclasses import replace

import pytest

from valorant_coach.demo import demo
from valorant_coach.domain import Category
from valorant_coach.opportunities import detect
from valorant_coach.service import Coach
from valorant_coach.storage import SQLite
from valorant_coach.tracking import Reading
from valorant_coach.visual import View, visual_score


def timeline():
    return [
        Reading(i * 250, 4 - int(i >= 4), 5 - int(i >= 8), "clock" if i < 12 else "planted")
        for i in range(17)
    ]


def test_three_triggers_and_past_only():
    a, b, c = detect(timeline())
    assert [a.kind, b.kind, c.kind] == ["teammate_death", "enemy_death", "spike_planted"]
    assert (a.previous_ms, a.event_ms, a.confirmed_ms, a.before, a.after) == (750, 1000, 1250, 4, 3)
    assert (b.before, b.after) == (5, 4)
    assert (c.before, c.after) == ("clock", "planted")
    assert a.recent == [] and b.recent == [a.kind] and c.recent == [a.kind, b.kind]
    assert not detect(timeline()[:5])
    assert detect(timeline()[:6]) == [a]
    with pytest.raises(ValueError):
        detect(list(reversed(timeline())))


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "spectator"},
        {"mode": "unknown"},
        {"mode": "buy_phase"},
        {"mode": "scoreboard"},
        {"teammates": None},
        {"cut": True},
        {"teammates": 2},
        {"teammates": 4},
        {"enemies": 4},
    ],
)
def test_discontinuities_and_uncertain_counts(change):
    rows = timeline()[:6]
    rows[4] = replace(rows[4], **change)
    assert not detect(rows)


def test_no_reset_or_flicker_or_gap_event():
    for seq in [[4, 4, 3, 4, 4], [1, 1, 2, 2, 2], [4, 4, None, 3, 3], [4, 4, 2, 2]]:
        assert not detect([Reading(i * 250, n, 4, "clock") for i, n in enumerate(seq)])
    rows = timeline()
    assert not detect(rows[:3] + rows[4:6])
    assert not detect([replace(r, phase="planted") for r in rows[:4]])
    assert not detect(
        [replace(r, phase="clock" if i > 1 else "planted") for i, r in enumerate(rows[:4])]
    )
    late = [Reading(i * 250, 3, 5 - int(i >= 26), "clock") for i in range(6, 30)]
    assert detect(rows[:6] + late)[-1].recent == []


class Camera:
    stamp = "one"

    def fingerprint(self, v):
        return self.stamp

    def timeline(self, v):
        return iter(timeline())

    def extract(self, v, moments):
        for ms in moments:
            yield (
                ms,
                View(
                    (ms - 500, ms - 300, ms - 100),
                    list(range(12)),
                    [[22] * 3] * 12,
                    [[1] * 8] * 12,
                    [None, None],
                ),
                "playing",
            )

    def verify(self, q, at, neighbors):
        return [{} for n in neighbors]

    def observe(self, v, at):
        return {"moment_ms": at}, None


def test_event_retrieval_cache_and_separation(tmp_path):
    camera = Camera()
    with closing(SQLite(tmp_path / "tests.sqlite")) as store:
        coach = Coach(store, vision=camera)
        sources = tuple(
            replace(
                demo().videos[0],
                id=key,
                path=key + ".mp4",
                category=cat,
                tournament="Test event" if cat == Category.EXPERT else None,
                map="Lotus" if key != "other" else "Split",
                agent="Omen",
                duration_ms=4250,
            )
            for key, cat in [
                ("user", Category.USER),
                ("pro", Category.EXPERT),
                ("fake", Category.SYNTHETIC),
                ("other", Category.EXPERT),
            ]
        )
        store.insert(sources, ())
        with pytest.raises(ValueError, match="scan"):
            coach.events("user")
        for v in sources:
            report = coach.scan(v.id)
            assert sum(report["searchable"].values()) == 3
        assert not coach.visual("user", 1000)["matches"]
        assert sum(coach.scan("pro")["detected"].values()) == 3
        for row in coach.events("user"):
            report = coach.opportunity("user", row["event_ms"])
            assert report["compared"] == 1
            [match] = report["matches"]
            assert match["source"]["id"] == "pro"
            assert match["event"]["kind"] == row["kind"]
            assert max(match["times"]) < match["event"]["previous_ms"] < match["event"]["event_ms"]
            assert max(report["sample_ms"]) < row["previous_ms"]
            assert match["similarity"]["score"] == pytest.approx(1)
        with pytest.raises(ValueError, match="timestamp"):
            coach.opportunity("user", 1450)
        store.store_events("pro", coach.event_stamp(sources[1]), [])
        assert not coach.opportunity("user", 1000)["matches"]
        camera.stamp = "changed"
        with pytest.raises(ValueError, match="stale"):
            coach.events("user")


def test_history_compares_multiplicity_and_omits_unknowns():
    _, v, _ = next(Camera().extract(None, [1000]))
    keys = ["enemy_death"] * 2
    assert visual_score(v, v, history=(keys, keys[:1])).components["recent"] == 0.5
    assert visual_score(v, v, history=(keys, [])).components["recent"] is None
    assert "recent" not in visual_score(v, v, history=([], [])).components


def test_synthetic_hud_video_to_events(tmp_path):
    import cv2
    import numpy as np

    from valorant_coach.video import LocalMedia
    from valorant_coach.vision import Vision

    movie = tmp_path / "hud.mp4"
    writer = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*"mp4v"), 20, (1280, 720))
    assert writer.isOpened()
    rng = np.random.default_rng(21)
    base = np.full((720, 1280, 3), 80, np.uint8)
    base[120:600, 100:1120] = rng.integers(0, 255, (480, 1020, 3), dtype=np.uint8)
    portrait = rng.integers(0, 255, (23, 22, 3), dtype=np.uint8)
    try:
        for i in range(80):
            frame = base.copy()
            for x in (
                [486, 442, 398, 354, 794, 838, 882, 926]
                + ([310] if i < 20 else [])
                + ([970] if i < 40 else [])
            ):
                frame[14:37, x - 11 : x + 11] = portrait
            if i < 60:
                for x in [625, 634, 644, 654]:
                    frame[23:40, x : x + 3] = 250
            else:
                cv2.fillConvexPoly(
                    frame, np.int32([[617, 14], [663, 14], [640, 58]]), (20, 20, 215)
                )
            writer.write(frame)
    finally:
        writer.release()
    db = tmp_path / "events.sqlite"
    with closing(SQLite(db)) as store:
        coach = Coach(store, LocalMedia(), Vision(db))
        coach.register(
            "mock", str(movie), "Mock", Category.SYNTHETIC, "Sample", "Omen", "synthetic test"
        )
        assert coach.scan("mock")["samples"] == 16
        assert [(r["event_ms"], r["kind"], r["searchable"]) for r in coach.events("mock")] == [
            (1000, "teammate_death", True),
            (2000, "enemy_death", True),
            (3000, "spike_planted", True),
        ]
