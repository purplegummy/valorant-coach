"""Synthetic wall geometry, independent of game footage."""

import cv2
import numpy as np
import pytest

from valorant_coach.minimap import CENTER, HEIGHT, WIDTH, MapReference, fit, walls
from valorant_coach.vision import Vision


def synthetic_map():
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    for left, top, right, bottom in [
        (50, 62, 114, 103),
        (135, 51, 168, 118),
        (190, 81, 249, 106),
        (80, 124, 125, 192),
        (150, 147, 209, 175),
        (218, 120, 239, 214),
        (60, 207, 171, 224),
        (31, 119, 54, 143),
    ]:
        cv2.rectangle(image, (left, top), (right, bottom), (118, 118, 118), -1)
        cv2.rectangle(image, (left, top), (right, bottom), (205, 205, 205), 1)
    return image


@pytest.mark.parametrize("angle,scale", [(0, 1), (180, 0.90), (27, 0.84), (-58, 1.06)])
def test_projection(angle, scale):
    image = synthetic_map()
    warp = cv2.getRotationMatrix2D(CENTER, angle, scale)
    warp[:, 2] += (8, -7)
    other = cv2.warpAffine(image, warp, (WIDTH, HEIGHT))
    alignment = fit(walls(image), walls(other))
    assert alignment is not None
    for point in [(90, 90), (155, 140), (193, 172)]:
        xy = alignment.point(warp @ (*point, 1))
        assert np.array(xy) * [WIDTH, HEIGHT] == pytest.approx(point, abs=2)
    assert alignment.point(None) is None
    assert alignment.point((-800, -700)) is None


def test_reference_integrity_and_projection(tmp_path):
    image = synthetic_map()
    ref = MapReference.build("sample", [image] * 3)
    vision = Vision(tmp_path / "demo.sqlite")
    path = vision.reference_path("sample")
    ref.write(path, "demo", [1100, 2100, 3300])
    assert vision.reference_for("Sample").key == ref.key
    assert vision.reference_for("another") is None
    assert vision.reference_for("../sample") is None
    with pytest.raises(ValueError):
        MapReference.read("other", path)
    with pytest.raises(FileExistsError):
        ref.write(path, "other", [])
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[26:307, :302] = image
    info = dict(
        map_obstructed=False,
        own_xy=(112, 105),
        teammate_xy=[(105, 117)],
        possible_groups=[],
        enemy_map_candidates_xy=None,
    )
    mapped = ref.normalize(info, frame)
    assert mapped["own_xy"] == pytest.approx((112 / WIDTH, 105 / HEIGHT), abs=0.005)
    assert mapped["teammate_xy"][0] == pytest.approx((105 / WIDTH, 117 / HEIGHT), abs=0.005)
    assert mapped["enemy_map_candidates_xy"] is None
    assert ref.preview(mapped).startswith(b"\x89PNG")
    assert ref.normalize(dict(info, map_obstructed=True), frame) is None


def test_reject_blank_and_ambiguous():
    blank = np.zeros_like(synthetic_map())
    with pytest.raises(ValueError):
        MapReference.build("test", [blank] * 3)
    symmetric = blank.copy()
    for padding in [40, 70, 100]:
        cv2.rectangle(
            symmetric, (padding, padding), (WIDTH - padding, HEIGHT - padding), (115, 115, 115), 10
        )
    assert fit(walls(symmetric), walls(symmetric)) is None
    assert fit(walls(synthetic_map()), walls(blank)) is None


def test_index_extracts_only_pre_action_hud(tmp_path, monkeypatch):
    from dataclasses import replace

    from valorant_coach import vision
    from valorant_coach.demo import demo

    v = replace(demo().videos[0], agent="Omen", map="Sample", path=str(tmp_path / "demo.mp4"))
    image = synthetic_map()
    adapter = Vision(tmp_path / "review.sqlite")
    ref = MapReference.build("sample", [image] * 3)
    ref.write(adapter.reference_path("sample"), "demo", [1500, 2500, 3500])
    f = np.random.default_rng(29).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    f[26:307, :302] = image
    cv2.circle(f, (92, 110), 7, (235, 235, 235), -1)
    cv2.circle(f, (92, 110), 5, (116, 28, 25), -1)
    board = f.copy()
    board[226:339, 390:890] = (80, 110, 30)
    board[380:493, 390:890] = (30, 30, 90)
    board[[226, 493], 390:890] = 255

    def samples(video, moments):
        yield 1000, [f] * 3, [500, 700, 900], "playing"
        yield 2000, [board] * 3, [1500, 1700, 1900], "playing"
        yield 3000, [f] * 3, [2500, 2700, 2900], "spectator"

    monkeypatch.setattr(vision, "samples", samples)
    good, blocked, spectator = adapter.extract(v, [1000, 2000, 3000])
    assert good[1].times == (500, 700, 900)
    assert good[1].situation.reference == ref.key
    assert good[1].situation.own == pytest.approx((92 / WIDTH, 84 / HEIGHT), abs=0.01)
    assert blocked == (2000, None, "scoreboard")
    assert spectator == (3000, None, "spectator")
