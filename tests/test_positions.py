"""Controlled HUD shapes only. No real footage or rank labels."""

import cv2
import numpy as np

from valorant_coach.positions import extract_positions, phase, render_positions, roster, scoreboard


def sample():
    rng = np.random.default_rng(7)
    f = np.full((720, 1280, 3), 112, np.uint8)
    for x in (486, 442, 398, 354, 310, 794, 838, 882):
        f[14:37, x - 11 : x + 11] = rng.integers(0, 255, (23, 22, 3), dtype=np.uint8)
    for x, y in [(110, 170), (130, 170), (205, 220)]:
        cv2.circle(f, (x, y), 7, (240, 250, 15), -1)
        cv2.circle(f, (x, y), 4, (30, 30, 30), -1)
    cv2.circle(f, (70, 162), 7, (235, 235, 235), -1)
    cv2.circle(f, (70, 162), 5, (116, 28, 25), -1)
    cv2.circle(f, (160, 130), 7, (45, 50, 210), -1)
    cv2.circle(f, (160, 130), 4, (30, 30, 30), -1)
    cv2.rectangle(f, (620, 310), (631, 336), (0, 250, 250), 2)
    return f


def test_overlapping_and_visible():
    f = sample()
    result = extract_positions([f] * 3)
    assert result["teammates_alive"] == 4 and result["enemies_alive"] == 3
    assert result["own_xy"] == (70, 136)
    assert len(result["teammate_xy"]) == 3
    assert result["unresolved_teammates"] == 1
    assert len(result["possible_groups"]) == 1
    assert result["enemy_map_candidates_xy"]
    assert result["outline_candidates"][0]["color"] == "yellow"
    assert result["repeated_outline"] is True
    assert render_positions(f, result).startswith(b"\x89PNG")


def test_blocked_and_replay():
    f = sample()
    blocked = extract_positions([f] * 3, (0, 0, 26, 32))
    assert blocked["map_obstructed"] and blocked["own_xy"] is None
    assert blocked["teammate_xy"] is None
    replay = extract_positions([f] * 3, replay=True)
    assert replay["enemy_map_candidates_xy"] is replay["outline_candidates"] is None
    assert replay["own_xy"]
    assert replay["repeated_outline"] is None


def test_no_invented_players():
    f = sample()
    blank = np.zeros_like(f)
    result = extract_positions([blank, blank, f])
    assert result["teammates_alive"] is None and result["own_xy"] is None
    assert result["teammate_xy"] == []
    f[14:37, 430:454] = 0
    assert roster(f)[0] is None


def test_scoreboard_needs_both_rows_and_rules():
    image = sample()
    assert not scoreboard(image)
    image[226:339, 390:890] = (80, 110, 30)
    image[380:493, 390:890] = (30, 30, 90)
    assert not scoreboard(image)
    image[[226, 493], 390:890] = 255
    assert scoreboard(image)


def test_clock_and_spike_need_repeat_evidence():
    clock = sample()
    assert phase(clock) is None
    for x in [625, 634, 644, 654]:
        clock[23:40, x : x + 3] = 240
    planted = sample()
    cv2.fillConvexPoly(planted, np.int32([[617, 14], [663, 14], [640, 58]]), (20, 20, 215))
    assert phase(clock) == "clock"
    assert phase(planted) == "planted"
    assert extract_positions([clock, clock, planted])["phase"] is None
    assert extract_positions([clock, planted, planted])["phase"] == "planted"
