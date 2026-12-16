"""Generated observer HUDs. No local broadcast needed."""

import numpy as np

from valorant_coach.broadcast import Layout, roster, roster_counts

RED = (83, 48, 240)
TEAL = (210, 240, 30)
LAYOUT = Layout()


def panel():
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[393:396, 50:116] = RED
    frame[393:396, 1190:1230] = TEAL
    frame[463:466, 1180:1230] = TEAL
    return frame


def test_sides_follow_bar_colors():
    frame = panel()
    assert roster(frame, LAYOUT) == ([1, 2], [0, 1])
    assert roster(frame[:, ::-1], LAYOUT) == ([1, 2], [1, 0])


def test_rejects_background_and_floating_color():
    frame = panel()
    frame[460:469, 86:217] = RED
    frame[525:545, 50:216] = RED
    frame[604:608, 1063:1190] = TEAL
    frame[667:686, 1080:1230] = TEAL
    assert roster_counts(frame, LAYOUT) == [1, 2]


def test_tiny_bar_needs_health_text():
    frame = panel()
    frame[534:537, 50:52] = RED
    frame[534:537, 1228:1230] = TEAL
    assert roster_counts(frame, LAYOUT) == [1, 2]
    frame[516:525, 201:204] = 255
    frame[516:525, 1069:1072] = 255
    assert roster_counts(frame, LAYOUT) == [2, 3]
    frame[515:527, 190:219] = 255
    assert roster_counts(frame, LAYOUT) == [1, 3]


def test_ambiguous_or_missing_side_abstains():
    frame = panel()
    frame[393:396, 50:116] = TEAL
    assert roster(frame, LAYOUT) == (None, None)
    frame[:, :250] = 0
    assert roster_counts(frame, LAYOUT) is None
