"""Synthetic HUD adapter checks. No tournament media needed."""

from contextlib import nullcontext
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from valorant_coach import action_reader as reader
from valorant_coach.broadcast import Layout
from valorant_coach.domain import Category, Video


def source(name="fixture"):
    return Video(
        name,
        "local.mp4",
        "observer",
        Category.EXPERT,
        None,
        None,
        3000,
        "Synthetic HUD test",
        tournament="Synthetic",
        observer=True,
    )


def camera():
    return SimpleNamespace(
        layout=Layout(),
        refs={},
        alignments={},
        panel={},
        templates={},
        maps={},
        portraits={},
        markers={},
        identify=lambda frame: (
            None if frame[0, 0, 0] == 2 else ("Omen", int(frame[0, 0, 0])),
            "test",
        ),
    )


def test_sampling_and_real_timestamps(monkeypatch):
    frame = np.zeros((90, 160, 3), np.uint8)

    class Capture:
        def set(self, prop, value):
            self.ms = value - 10

        def get(self, prop):
            return self.ms

        def grab(self):
            self.ms += 10
            return True

        def retrieve(self):
            return True, frame

    monkeypatch.setattr(reader, "capture", lambda path: nullcontext(Capture()))
    rows = list(reader._frames(source(), 300, 1300))
    assert len(rows) == 20
    assert {key: sum(key in due for _, _, due in rows) for key in reader.RATES} == reader.RATES
    assert [ms for ms, _, due in rows if "map" in due] == [300, 500, 700, 900, 1100]
    assert all(300 <= ms < 1300 for ms, _, _ in rows)


def test_candidate_equivalence_and_wall_clutter():
    rng = np.random.default_rng(14)
    im = rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)
    chips = np.stack([im[4:13, 18:27], im[25:34, 22:31]])
    expected = np.maximum.reduce([cv2.matchTemplate(im, p, cv2.TM_CCOEFF_NORMED) for p in chips])
    where = np.nonzero(np.ones_like(expected))
    scores = reader._candidate_scores(im, where, reader._normalize(chips))
    assert np.allclose(scores, expected[where], atol=1e-4)
    edges = np.zeros((100, 100), np.uint8)
    edges[15:70, 15:70] = 255
    edges[90, 90] = 255
    distance = reader._wall_distance(edges)
    assert distance[15, 15] == 0 and distance[90, 90] > 14


def test_held_samples_reset_at_camera_switch_and_hide_other_progress(monkeypatch):
    video = source()
    profile = camera()
    rng = np.random.default_rng(55)
    name = rng.integers(0, 255, (16, 67, 1), dtype=np.uint8)

    def frames(*args):
        for i, team in enumerate((0, 0, 0, 1, 1, 2, 0, 0, 0, 0)):
            frame = np.zeros((720, 1280, 3), np.uint8)
            frame[0, 0, 0] = team
            frame[644:660, 356:423] = name if i < 8 else 255 - name
            yield i * 60, frame, {"ammo"}

    monkeypatch.setattr(reader, "_frames", frames)
    monkeypatch.setattr(reader, "wall_match", lambda image, maps: "Map")
    monkeypatch.setattr(reader, "phase", lambda frame, layout: "clock")
    monkeypatch.setattr(reader, "roster_counts", lambda frame, layout: [3, 5])
    monkeypatch.setattr(reader, "_hud", lambda frame, agent, hue, t: dict(health=99 - hue))
    monkeypatch.setattr(
        reader.Evidence,
        "read",
        lambda self, frame, team, phase: dict(progress="plant", full=True, personal=True, feed=()),
    )
    prepared = reader.prepare_reader(video, profile, {"ammo": {"other": [[1, "1"]]}})
    rows = list(reader.read_actions(video, profile, 0, 600, {}, prepared=prepared))
    assert [r.segment if r else None for r in rows] == [None, 1, 1, None, 2, None, None, 3, None, 4]
    assert rows[1].actor == "attack Omen" and rows[1].teammates_alive == 2
    assert rows[1].progress == "plant" and rows[1].personal and rows[1].full
    assert rows[1].sampled_ms["ammo"] == 60
    assert rows[2].sampled_ms["ammo"] == 120 and rows[2].sampled_ms["hud"] == 60
    assert rows[4].actor == "defense Omen" and rows[4].teammates_alive == 4
    assert rows[4].enemies_alive == 3 and rows[4].xy is None and rows[4].teammate_xy is None
    assert rows[4].progress is None and not rows[4].personal and not rows[4].full
    assert rows[4].health == 14 and rows[4].sampled_ms["hud"] == 240
    with pytest.raises(ValueError, match="different video"):
        list(reader.read_actions(source("other"), profile, 0, 600, {}, prepared=prepared))
    with pytest.raises(ValueError, match="time range"):
        list(reader.read_actions(video, profile, 500, 500, {}))


def test_ammo_only_when_complete():
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[673:695, 855:860] = 255
    frame[673:695, 873:879] = 255
    frame[673:677, 873:883] = 255
    examples = reader.glyphs(frame, reader._ammo_box(2), 2)
    templates = {"health": list(zip("12", examples, strict=True))}
    assert reader._ammo(frame, templates) == 12
    frame[673:685, 855:860] = 0
    assert reader._ammo(frame, templates) is None
    frame[673:695, 855:860] = 0
    assert reader._ammo(frame, templates) == 2
    assert reader._ammo(frame, {}) is None


def test_identical_portraits_follow_current_team_and_exclude_self():
    rng = np.random.default_rng(8)
    chip = rng.integers(0, 255, (9, 9, 3), np.uint8)
    image = np.zeros((80, 80, 3), np.uint8)
    for x, bgr in [(20, (0, 0, 255)), (60, (255, 255, 0))]:
        cv2.circle(image, (x, 40), 6, bgr, 2)
        image[36:45, x - 4 : x + 5] = chip
    bank = reader._normalize(chip[None])
    profile = camera()
    assert reader._teammates(image, profile, 0, (10, 5), bank) == [(20, 40)]
    assert reader._teammates(image, profile, 1, (10, 5), bank) == [(60, 40)]
    assert reader._teammates(image, profile, 0, (20, 40), bank) == []
