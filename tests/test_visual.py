from contextlib import closing
from dataclasses import replace

import cv2
import numpy as np
import pytest

from valorant_coach.demo import demo
from valorant_coach.domain import Category, Dataset, Origin
from valorant_coach.evaluation import evaluate
from valorant_coach.hud import BUY, ICONS, SWITCH, Hud
from valorant_coach.service import Coach
from valorant_coach.storage import SQLite
from valorant_coach.video import LocalMedia, synthetic_mp4
from valorant_coach.vision import Vision, describe
from valorant_coach.visual import visual_score

TIMES = (500, 700, 900)


def texture():
    noise = np.random.default_rng(31).integers(20, 180, (180, 320, 3), dtype=np.uint8)
    return cv2.GaussianBlur(noise, (3, 3), 0)


def test_visual_motion_and_masks():
    a = texture()
    sequence = [np.roll(a, shift, axis=1) for shift in (0, 4, 8)]
    view = describe(sequence, TIMES, (0, 43, 24, 71))
    assert view.flow[0] == pytest.approx((4, 0), abs=0.2)
    for frame in sequence:
        frame[80:123, :74] = 255
    masked = describe(sequence, TIMES, (0, 43, 24, 71))
    assert masked == view
    still = describe([a] * 3, TIMES)
    assert still.flow[0] == pytest.approx((0, 0), abs=0.2)
    reverse = describe([a, sequence[1], a], TIMES, (0, 43, 24, 71))
    assert reverse.flow[1][0] < -3
    assert visual_score(view, view).score == pytest.approx(1)
    assert visual_score(view, reverse).score < 1
    assert visual_score(view, replace(view, flow=[None, None])).movement is None
    assert describe([a, 255 - a, a], TIMES) is None
    assert describe([], ()) is None
    assert describe([np.zeros_like(a)] * 3, TIMES) is None


def test_hud_evidence():
    rng = np.random.default_rng(2)

    def sample(boxes):
        image = np.zeros((720, 1280, 3), np.uint8)
        for x, y, r, b in boxes:
            image[y:b, x:r] = rng.integers(0, 255, (b - y, r - x, 3))
        return image

    own, switch, buy = sample(ICONS), sample([SWITCH]), sample([BUY])
    gate = Hud(own, switch, buy)
    assert gate.classify([own] * 3) == "playing"
    assert gate.classify([own, switch, own]) == "spectator"
    assert gate.classify([own, buy, own]) == "buy_phase"
    assert gate.classify([own]) == "unknown"
    with pytest.raises(ValueError):
        Hud(own, switch, np.zeros_like(buy))


def test_index_search_and_staleness(tmp_path):
    with closing(SQLite(tmp_path / "db")) as repo:
        coach = Coach(repo, LocalMedia(), Vision())
        for key, category in (
            ("me", Category.USER),
            ("pro", Category.EXPERT),
            ("synthetic", Category.SYNTHETIC),
            ("other", Category.EXPERT),
        ):
            path = tmp_path / (key + ".mp4")
            synthetic_mp4(path, 0)
            coach.register(
                key,
                str(path),
                "Test card",
                category,
                "Ascent" if key == "other" else "Split",
                "Omen",
                "synthetic test only",
                tournament="Test event" if category == Category.EXPERT else None,
            )
            result = coach.index(key, 1000)
            assert result["indexed"] == 2
        report = coach.visual("me", 1000)
        assert report["compared"] == 2
        match = report["matches"][0]
        assert match["source"]["id"] == "pro" and match["at_ms"] == 1000
        assert match["times"] == TIMES
        assert report["sample_ms"] == TIMES
        assert not coach.visual("me", 1000, same_video=True)["matches"]
        assert not coach.visual("synthetic", 1000)["matches"]
        (tmp_path / "pro.mp4").rename(tmp_path / "gone.mp4")
        assert coach.visual("me", 1000)["skipped"]
        with pytest.raises(ValueError):
            coach.index("me", facecam=(20, 30, 10, 5))


def test_retrieval_evaluation():
    data = demo()
    with pytest.raises(ValueError):
        evaluate(data, {"synthetic-0"})
    videos = tuple(
        replace(v, category=Category.EXPERT, path=f"{v.id}.mp4", tournament="Test event")
        for v in data.videos
    )
    decisions = tuple(replace(d, label_origin=Origin.MANUAL) for d in data.decisions)
    held = {videos[0].id}
    split = Dataset(videos, decisions)
    pairs = evaluate(split, held)
    assert len(pairs["query"]) == 5
    with pytest.raises(ValueError):
        evaluate(split, held, pairs)
    pairs["query"] = dict.fromkeys(pairs["query"], True)
    assert evaluate(split, held, pairs)["weighted"]["relevance@5"] == 1
    shared = tuple(replace(v, source_url="https://example.invalid/same") for v in videos)
    with pytest.raises(ValueError):
        evaluate(Dataset(shared, decisions), held)


def test_geometry_checks_spread():
    from valorant_coach.vision import geometry

    xy = np.float32([(i * 20, (i % 3) * 32) for i in range(10)])
    vectors = np.eye(10, dtype=np.float32)
    a = (xy, vectors, 200)
    result = geometry(a, (xy + 10, vectors, 800))
    assert result["status"] == "aligned features" and result["inliers"] == 10
    assert geometry(a, None)["status"] == "insufficient features"
    assert geometry((xy / 10, vectors, 200), (xy / 10, vectors, 800))["status"] == "unverified"
