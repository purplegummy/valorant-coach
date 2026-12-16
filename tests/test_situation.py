"""Synthetic pre-action observations. No gameplay accuracy assertions."""

from contextlib import closing
from dataclasses import replace

import pytest

from valorant_coach.demo import demo
from valorant_coach.storage import SQLite
from valorant_coach.visual import Situation, View, formation, visual_score


def scene():
    return View(
        (500, 700, 900),
        list(range(12)),
        [[85] * 3] * 12,
        [[1] * 8] * 12,
        [None, None],
        Situation("sample-v1", (0.2, 0.3), [(0.2, 0.4), (0.1, 0.3)], 2, 4, [], False),
    )


def test_position_overrides_deceptively_similar_view():
    q = scene()
    near = replace(q, colors=[[105] * 3] * 12)
    far = replace(q, situation=replace(q.situation, own=(0.9, 0.7)))
    assert (
        visual_score(q, near, scene_only=True).score < visual_score(q, far, scene_only=True).score
    )
    assert visual_score(q, near).score > visual_score(q, far).score
    assert visual_score(q, q).score == pytest.approx(1)
    assert visual_score(q, replace(q, situation=replace(q.situation, reference="other"))) is None
    assert visual_score(q, replace(q, situation=None)) is None
    assert visual_score(replace(q, situation=None), far).score == pytest.approx(1)


def test_teammates_cannot_match_one_marker_twice():
    points = [(0.8, 0.4), (0.2, 0.5)]
    assert formation(points, points[::-1]) == pytest.approx(1)
    assert formation(points, points[:1]) == pytest.approx(0.5)
    assert formation(points, [points[0], points[0]]) < 0.6
    assert formation(points, []) is None
    assert formation(points, points * 4) is None


def test_unknowns_counts_and_candidate_evidence():
    q = scene()
    no_marker = replace(q.situation, own=None, teammates=[], teammates_alive=0, enemies_alive=None)
    score = visual_score(q, replace(q, situation=no_marker))
    assert score.components["teammates_alive"] == 0.5
    assert score.components["enemies_alive"] is score.components["own"] is None
    assert score.coverage < 1 and score.score < score.coverage
    assert sum(score.contributions.values()) == pytest.approx(score.score)
    assert "enemy_markers" not in score.components and "outline" not in score.components
    threat = replace(
        q, situation=replace(q.situation, enemy_markers=[(0.25, 0.22)], repeated_outline=True)
    )
    assert visual_score(threat, threat).score == pytest.approx(1)
    assert visual_score(threat, q).score == pytest.approx(0.97)
    assert visual_score(threat, q).components["outline"] is None


def test_cached_pre_action_evidence(tmp_path):
    q = scene()
    v = demo().videos[0]
    with closing(SQLite(tmp_path / "cache.sqlite")) as repo:
        repo.insert((v,), ())
        repo.store_views(v, "sample-v1", [(1000, q)])
        [(at, loaded)] = repo.views(v.id, "sample-v1")
        assert max(loaded.times) < at
        assert visual_score(q, loaded).score == pytest.approx(1)
        assert not list(repo.views(v.id, "sample-v2"))


def test_phase_agreement_and_missing_evidence():
    q = scene()
    planted = replace(q, situation=replace(q.situation, phase="planted"))
    clock = replace(q, situation=replace(q.situation, phase="clock"))
    assert visual_score(planted, clock).components["phase"] == 0
    assert visual_score(planted, q).components["phase"] is None
    assert visual_score(planted, planted).score > visual_score(planted, clock).score
    assert visual_score(planted, clock, scene_only=True).score == pytest.approx(1)
