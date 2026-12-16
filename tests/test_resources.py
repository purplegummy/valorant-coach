"""Generated digit cells and colored charge indicators, no game footage required."""

from contextlib import closing
from dataclasses import replace

import cv2
import numpy as np
import pytest

from valorant_coach.continuous import Criteria, resource_gaps
from valorant_coach.demo import demo
from valorant_coach.positions import hud_frames
from valorant_coach.resources import FIELDS, PROFILES, calibrate, resources
from valorant_coach.service import Coach
from valorant_coach.storage import SQLite
from valorant_coach.vision import Vision


def picture(labels, levels=()):
    f = np.zeros((720, 1280, 3), np.uint8)
    for name, text in labels.items():
        box = FIELDS[name]
        x, y = box.center
        y -= box.height // 2
        start = x - len(text) * box.pitch // 2
        cells = [start + i * box.pitch for i in range(len(text))]
        if name == "clock":
            cells = [x - 21, x - 4, x + 8]
            f[y + 5 : y + 7, x - 8 : x - 6] = f[y + 13 : y + 15, x - 8 : x - 6] = 255
        for digit, left in zip(text, cells, strict=True):
            # Deterministic, distinct artificial symbols.
            a = np.random.default_rng(int(digit)).random((box.height, box.pitch - 2))
            f[y : y + box.height, left + 1 : left + box.pitch - 1] = ((a > 0.5) * 255)[:, :, None]
    for bar, n in zip(PROFILES["omen"], levels, strict=False):
        for i, x in enumerate(bar.centers):
            f[694:699, x - 5 : x + 5] = (180, 250, 100) if i < n else (150, 150, 150)
        f[703, round(sum(bar.centers) / len(bar.centers))] = 255
    return f


LABELS = {"clock": "123", "left": "1", "right": "2", "health": "81", "armor": "25"}


def test_read_generated_hud_and_require_confirmation():
    f = picture(LABELS, [2, 1, 1, 0])
    bank = {}
    calibrate(f, LABELS, bank)
    result = resources([f, f, f], "clock", "OMEN", bank)
    assert result["score"] == [1, 2] and result["clock_seconds"] == 83
    assert result["health"] == 81 and result["armor"] == 25
    assert list(result["charges"].values()) == [2, 1, 1, 0]
    assert resources([f, f], "planted", "other", bank)["clock_seconds"] is None
    empty = picture({})
    assert resources([f, f, empty], "clock", "Other", bank) == dict(
        clock_seconds=None, score=None, health=None, armor=None, charges={}
    )
    new = picture({"clock": "122", "health": "18"}, [1])
    r = resources([f, f, new], "clock", "Omen", bank)
    assert r["clock_seconds"] == 82 and r["health"] is None
    assert r["charges"]["Shrouded Step"] is None
    assert resources([new, new, f], "clock", "Omen", bank)["clock_seconds"] is None
    assert resources([f, f], "clock", "Omen", {})["score"] is None
    with pytest.raises(ValueError):
        calibrate(f, {"health": "1234"}, {})
    with pytest.raises(ValueError):
        calibrate(f, {"clock": "1:23"}, {})


def test_mask_and_scaling_and_incomplete_charge_bars():
    f = picture({}, [1, 1, 0, 1])
    resized = cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_NEAREST)
    r = resources(hud_frames([resized] * 3), None, "Omen", {})
    assert r["charges"]["Shrouded Step"] == 1
    r = resources(hud_frames([f] * 3, (30, 90, 70, 100)), None, "Omen", {})
    assert all(n is None for n in r["charges"].values())
    f[694:699, 510:520] = 150
    f[694:699, 533:543] = (180, 250, 100)
    assert resources([f, f], None, "Omen", {})["charges"]["Shrouded Step"] is None


def test_resource_differences_and_boundaries():
    a = dict(clock_seconds=96, health=100, charges={"a": 2, "b": 0, "c": None})
    b = dict(clock_seconds=76, health=60, charges={"a": 1, "b": 1, "c": 0})
    assert resource_gaps(a, b, Criteria()) == []
    assert resource_gaps(a, {}, Criteria()) == []
    b.update(clock_seconds=75, health=59, charges={"a": 0, "b": 1})
    assert len(resource_gaps(a, b, Criteria())) == 3


def test_digit_calibration_sidecar_and_observe(tmp_path, monkeypatch):
    f = picture(LABELS, [1, 0, 0, 1])

    def samples(v, moments):
        yield moments[0], [f] * 3, [500, 700, 900], "playing"

    monkeypatch.setattr("valorant_coach.vision.samples", samples)
    db = tmp_path / "a.sqlite"
    with closing(SQLite(db)) as repo:
        v = replace(demo().videos[0], agent="Omen")
        repo.insert((v,), ())
        coach = Coach(repo, vision=Vision(db))
        with pytest.raises(ValueError):
            coach.calibrate_digits([[v.id, 1000, []]])
        rows = [[v.id, 1000, LABELS]]
        assert coach.calibrate_digits(rows)["health"] == ["1", "8"]
        with pytest.raises(FileExistsError):
            coach.calibrate_digits(rows)
        report, _ = Vision(db).observe(v, 1000)
        assert report["positions"]["resources"]["health"] == 81
        assert "resources" not in Vision(db).observe(replace(v, replay=True), 1000)[0]["positions"]
