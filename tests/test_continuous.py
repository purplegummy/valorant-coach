"""Controlled geometry, abstention and calibration tests."""

from contextlib import closing
from dataclasses import replace

import cv2
import numpy as np
import pytest

from valorant_coach.continuous import Criteria, angle_gap, close_state, recent, shortlist, side
from valorant_coach.demo import demo
from valorant_coach.domain import Category
from valorant_coach.minimap import facing
from valorant_coach.opportunities import Opportunity
from valorant_coach.service import Coach
from valorant_coach.storage import SQLite
from valorant_coach.visual import Situation, View

STATE = Situation("example", (0.5, 0.5), [(0.55, 0.55)], 3, 4, [], False, "clock")
VIEW = View((500, 700, 900), list(range(12)), [[40] * 3] * 12, [[1] * 8] * 12, [None, None], STATE)


def test_direction_and_disagreement():
    image = np.zeros((80, 80, 3), np.uint8)
    matrix = np.eye(2, 3)
    assert facing(image, (40, 40), matrix) is None
    cv2.fillConvexPoly(image, np.int32([[40, 40], [65, 25], [65, 55]]), (200, 200, 200))
    assert angle_gap(facing(image, (40, 40), matrix), 0) < 1
    assert facing(image, (40, 40), -matrix) == pytest.approx(180, abs=1)
    assert facing(image, None, matrix) is None
    image[:] = 255
    assert facing(image, (40, 40), matrix) is None
    profile = {"attack": {"rotation_deg": 359}, "defense": {"rotation_deg": 179}}
    assert side(profile, 2) == "attack"
    assert side(profile, 180) == "defense"
    assert side(profile, 90) is None
    assert side(profile, None) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"reference": "new"},
        {"own": None},
        {"own": (0.56, 0.5)},
        {"phase": None},
        {"phase": "planted"},
        {"enemies_alive": None},
        {"enemies_alive": 2},
        {"teammates_alive": 1},
        {"teammates_alive": None},
    ],
)
def test_refuse_incompatible_views(changes):
    assert not close_state(STATE, replace(STATE, **changes), Criteria())
    assert not close_state(None, STATE, Criteria())


def test_location_has_priority_and_events_are_optional():
    source = demo().videos[0]
    near = replace(VIEW, colors=[[52] * 3] * 12)
    far = replace(VIEW, situation=replace(STATE, own=(0.54, 0.5)))
    pool = [(source, 1000, far, ["enemy_death"]), (source, 2000, near, [])]
    result = shortlist(VIEW, [], pool, Criteria())
    assert [m.at_ms for m in result] == [2000, 1000]
    assert result[0].similarity.contributions["own"] > result[0].similarity.contributions["scene"]
    assert shortlist(VIEW, ["spike_planted"], pool, Criteria())
    assert not shortlist(VIEW, [], pool, Criteria(min_score=0.99))
    e = Opportunity("enemy_death", 1000, 1250, 750, 4, 3, 0, [], "unchecked")
    assert recent([e], 1250) == []
    assert recent([e], 1251) == ["enemy_death"]
    assert recent([e], 6001) == []


class Camera:
    heading = 0
    flip = False
    support = 9

    def fingerprint(self, v):
        return "synthetic"

    def observe(self, v, at):
        reverse = at == 8000 or (v.id == "pro" and self.flip)
        return {
            "positions": {
                "normalized": {
                    "rotation_deg": 180 if reverse else 0,
                    "facing_deg": self.heading if v.id == "pro" else 0,
                }
            }
        }, None

    def verify(self, query, at, neighbors):
        return [{"status": "aligned features", "inliers": self.support}]


def test_continuous_search_and_abstention(tmp_path):
    with closing(SQLite(tmp_path / "cache.sqlite")) as repo:
        camera = Camera()
        coach = Coach(repo, vision=camera)
        vs = tuple(
            replace(
                demo().videos[0],
                id=key,
                path=key + ".mp4",
                category=cat,
                tournament="Test event" if cat == Category.EXPERT else None,
                map="Lotus",
                agent="Omen",
                duration_ms=9000,
            )
            for key, cat in [
                ("player", Category.USER),
                ("pro", Category.EXPERT),
                ("test", Category.SYNTHETIC),
            ]
        )
        repo.insert(vs, ())
        with pytest.raises(ValueError, match="calibration"):
            coach.continuous("player")
        with pytest.raises(ValueError, match="opposite"):
            coach.calibrate_sides("player", 1000, 2000)
        for v in vs:
            coach.calibrate_sides(v.id, 1000, 8000)
            repo.store_views(
                v, "synthetic", [(1000, VIEW), (2000, replace(VIEW, times=(1500, 1700, 1900)))]
            )
        report = coach.continuous("player")
        assert report["expert_windows"] == 2 and report["shortlisted"] == 4
        [pair] = report["pairs"]
        assert pair["query_ms"] == pair["at_ms"] == 1000
        assert pair["source"] == "pro" and pair["side"] == "attack"
        for heading in (None, 46):
            camera.heading = heading
            assert not coach.continuous("player")["pairs"]
        camera.heading = 0
        camera.flip = True
        assert not coach.continuous("player")["pairs"]
        camera.flip = False
        camera.support = 7
        assert not coach.continuous("player")["pairs"]
        repo.store_sides("pro", "invalid", {})
        assert coach.continuous("player")["skipped"]


def test_location_only_when_situation_differs():
    from valorant_coach.continuous import context_gaps

    assert not context_gaps(STATE, STATE, Criteria())
    for diff in (
        {"teammates_alive": 4},
        {"enemies_alive": 5},
        {"teammates": []},
        {"teammates": [(0.1, 0.1)]},
        {"repeated_outline": True},
        {"enemy_markers": [(0.41, 0.55)]},
    ):
        b = replace(STATE, **diff)
        assert close_state(STATE, b, Criteria())
        assert context_gaps(STATE, b, Criteria())
    alone = replace(STATE, teammates=[], teammates_alive=0)
    assert not context_gaps(alone, alone, Criteria())
