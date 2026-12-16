import shutil
from contextlib import closing
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from valorant_coach.demo import demo
from valorant_coach.domain import Category
from valorant_coach.service import Coach
from valorant_coach.storage import SQLite
from valorant_coach.video import LocalMedia, synthetic_mp4


def test_missing_corrupt(tmp_path):
    media = LocalMedia()
    bad = tmp_path / "bad.mp4"
    with pytest.raises(FileNotFoundError):
        media.probe(str(bad))
    bad.write_bytes(b"not a movie")
    with pytest.raises(ValueError):
        media.probe(str(bad))
    with pytest.raises(ValueError):
        media.probe("https://example.invalid/test.mp4")


def test_generated_media(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.mp4"
    synthetic_mp4(path, 0)
    with closing(SQLite(tmp_path / "db")) as repo:
        coach = Coach(repo, LocalMedia())
        v = coach.register("v", str(path), "toy", Category.SYNTHETIC, "Ascent", None, "test")
        assert v.duration_ms == 3000
        at, png = coach.frame("v", 1049)
        assert at == 1000 and png.startswith(b"\x89PNG")
        with pytest.raises(ValueError):
            coach.clip("v", 0, 3001)
        if shutil.which("ffmpeg"):
            out = tmp_path / "out.mp4"
            out.write_bytes(coach.clip("v", 500, 1500))
            assert LocalMedia().probe(str(out))[1] == 1000
        monkeypatch.setattr(shutil, "which", lambda _: None)
        with pytest.raises(ValueError, match="ffmpeg unavailable"):
            coach.clip("v", 0, 500)
        assert LocalMedia().probe(str(path))[1] == 3000


def test_app(tmp_path, monkeypatch):
    path = tmp_path / "db"
    monkeypatch.setenv("COACH_DB", str(path))
    with closing(SQLite(path)) as repo:
        Coach(repo).load(demo())
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py", default_timeout=20
    ).run()
    assert not app.exception
    assert any("5 matches" in t.value for t in app.text)
    app.number_input[2].set_value(1000)
    next(b for b in app.button if b.label == "Save annotation").click().run()
    assert app.error
    app.number_input[2].set_value(2500)
    next(b for b in app.button if b.label == "Save annotation").click().run()
    assert not app.exception and app.success
    with closing(SQLite(path)) as repo:
        assert Coach(repo).decision("query").end_ms == 2500


def test_visual_ui(tmp_path, monkeypatch):
    from valorant_coach.vision import Vision

    path = tmp_path / "review.db"
    monkeypatch.setenv("COACH_DB", str(path))
    with closing(SQLite(path)) as repo:
        coach = Coach(repo, LocalMedia(), Vision())
        for key in ("me", "indexed"):
            movie = tmp_path / f"{key}.mp4"
            synthetic_mp4(movie, 3)
            coach.register(
                key,
                str(movie),
                key,
                Category.USER if key == "me" else Category.EXPERT,
                "Lotus",
                "Demo",
                "synthetic test only",
                tournament="Test event" if key == "indexed" else None,
            )
        coach.index("indexed")
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py", default_timeout=30
    ).run()
    next(n for n in app.number_input if n.label == "Moment (ms)").set_value(1000)
    next(b for b in app.button if b.label == "Find similar views").click().run()
    assert not app.exception and not app.error
    assert any("1 windows compared" in t.value for t in app.text)
    assert any("Scene check" in c.value for c in app.caption)
    app.button(key="positions-query").click().run()
    assert not app.exception and not app.error
    assert any("Omen only" in item.value for item in app.info)
