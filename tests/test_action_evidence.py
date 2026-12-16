"""Synthetic broadcast strips. No VOD, model or database required."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from valorant_coach.action_evidence import Evidence
from valorant_coach.broadcast import Layout


def profile():
    rng = np.random.default_rng(17)
    return SimpleNamespace(
        layout=Layout(),
        portraits={k: [rng.integers(0, 256, (31, 29), dtype=np.uint8)] for k in ("One", "Two")},
    )


def blank():
    return np.zeros((720, 1280, 3), np.uint8)


RED = (25, 30, 230)
TEAL = (210, 245, 55)


def draw_row(frame, hud, y, killer, victim, left=RED, right=TEAL):
    strip = frame[y : y + 23]
    strip[:, 1100:1145] = left
    strip[:, 1199:1224] = right
    for name, x in ((killer, 970), (victim, 1234)):
        patch = cv2.resize(hud.portraits[name][0], (32, 32))[8:25, 3:-3]
        if x == 1234:
            patch = patch[:, ::-1]
        strip[2:19, x : x + 26] = patch[:, :, None]


def test_feed_uses_each_rows_teams_even_with_mirrored_agents():
    hud = profile()
    frame = blank()
    draw_row(frame, hud, 64, "One", "One")
    draw_row(frame, hud, 90, "Two", "One", TEAL, RED)
    e = Evidence(hud, {})
    for team in [0, 1]:
        assert e.read(frame, team, "clock")["feed"] == (
            ("attack One", "defense One"),
            ("defense Two", "attack One"),
        )
    hud.layout = Layout(sides=("defense", "attack"))
    assert Evidence(hud, {"evidence": {"rows": [90]}}).read(frame, 1, "clock")["feed"] == (
        ("attack Two", "defense One"),
    )


def test_feed_rejects_same_color_ambiguous_and_missing_portraits():
    hud = profile()
    frame = blank()
    draw_row(frame, hud, 64, "One", "Two", RED, RED)
    assert not Evidence(hud, {}).read(frame, 0, None)["feed"]
    draw_row(frame, hud, 64, "One", "Two")
    hud.portraits["Three"] = hud.portraits["One"]
    assert not Evidence(hud, {}).read(frame, 0, None)["feed"]
    hud.portraits.pop("Three")
    frame[:, 1224:] = 0
    assert not Evidence(hud, {}).read(frame, 0, None)["feed"]
    hud.portraits = {"One": [np.zeros((31, 29), np.uint8)]}
    assert not Evidence(hud, {}).read(frame, 0, None)["feed"]


def progress_frame():
    frame = blank()
    frame[124:134, 555:725] = (180, 235, 235)
    rng = np.random.default_rng(3)
    text = rng.integers(0, 2, (12, 50), dtype=np.uint8) * 255
    frame[646:658, 356:406] = text[:, :, None]
    banner = frame[97:114, 555:725]
    banner[1:16, 14:86] = cv2.resize(text, (72, 15))[:, :, None]
    cv2.putText(banner, "ACTION", (91, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1)
    return frame


@pytest.mark.parametrize(
    ("phase", "kind", "team"), [("clock", "plant", 0), ("planted", "defuse", 1)]
)
def test_progress_needs_matching_side_and_visible_name_for_attribution(phase, kind, team):
    e = Evidence(profile(), {})
    frame = progress_frame()
    assert e.read(frame, team, phase) == dict(feed=(), progress=kind, full=True, personal=True)
    frame[:, 660:725] = 0
    other = e.read(frame, 1 - team, phase)
    assert other["progress"] == kind and not other["full"] and not other["personal"]
    frame[644:660, 356:423] = 0
    assert not e.read(frame, team, phase)["personal"]


def test_progress_abstains_with_unknown_phase_stale_bar_or_missing_text():
    e = Evidence(profile(), {})
    frame = progress_frame()
    assert e.read(frame, 0, None)["progress"] is None
    frame[124:134, 555] = 0
    assert e.read(frame, 0, "clock")["progress"] is None
    frame[97:114] = 0
    assert e.read(frame, 1, "planted")["progress"] is None
    assert e.read(blank(), 0, "clock") == dict(feed=(), progress=None, full=False, personal=False)


@pytest.mark.parametrize(
    "options", [{"rows": [-1]}, {"killer": [10, 11]}, {"bar": [0, 0, 2, 8]}, {"bad": 0}]
)
def test_bad_layout(options):
    with pytest.raises(ValueError):
        Evidence(profile(), {"evidence": options})
