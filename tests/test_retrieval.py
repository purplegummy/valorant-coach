import json
from dataclasses import replace

import pytest

from valorant_coach.cli import main
from valorant_coach.demo import demo
from valorant_coach.domain import Action, Category, Dataset, Origin, Side, State
from valorant_coach.similarity import compare, retrieve

DATA = demo()
Q = DATA.decisions[0]
S = Q.state


def test_contributions():
    assert compare(S, S).score == 1
    score = compare(
        S,
        replace(
            S, allies_alive=3, enemies_alive=0, round_time_s=40, visible_threat=True, agent=None
        ),
    )
    assert score.coverage == 12 / 13
    assert score.contributions["agent"] is None
    assert score.contributions["allies_alive"] == 1 / 13
    assert score.contributions["round_time_s"] == 0.5 / 13
    assert score.contributions["visible_threat"] == 0
    assert score.score == pytest.approx(sum(v or 0 for v in score.contributions.values()))
    assert compare(S, replace(S, round_time_s=0)).contributions["round_time_s"] == 0


def test_coverage():
    sparse = State(S.map, S.side, S.zone, allies_alive=5, enemies_alive=4, visible_threat=False)
    assert compare(S, sparse) is None
    assert compare(S, replace(sparse, agent=S.agent)).score == 7 / 13


@pytest.mark.parametrize(
    "fields",
    [
        {"map": None},
        {"side": None},
        {"zone": None},
        {"map": "other"},
        {"side": Side.DEFENSE},
        {"zone": "B"},
    ],
)
def test_filters(fields):
    assert compare(S, replace(S, **fields)) is None
    if None in fields.values():
        assert compare(replace(S, **fields), replace(S, **fields)) is None


def test_ranking_and_labels():
    report = retrieve(DATA, Q)
    assert len(report.matches) == 5 and report.denominator == 4 and report.unknown_count == 1
    assert report.counts[Action.HOLD] == 2
    a = replace(DATA.decisions[2], id="a", state=S, reviewed=False)
    b = replace(a, id="b", outcome="lost", action=Action.OTHER)
    result = retrieve(Dataset(DATA.videos, (b, a, Q)), Q)
    assert [m.decision.id for m in result.matches] == ["a", "b"]
    assert result.matches[0].similarity == result.matches[1].similarity
    assert result.denominator == 0 and result.unreviewed_count == 2


def test_leakage():
    overlap = replace(Q, id="overlap")
    adjacent = replace(
        Q, id="adjacent", start_ms=2600, decision_ms=2600, end_ms=3000, evidence_ms=()
    )
    assert not retrieve(Dataset(DATA.videos, (Q, overlap)), Q).matches
    assert retrieve(Dataset(DATA.videos, (Q, adjacent)), Q).matches[0].decision == adjacent
    videos = tuple(
        replace(
            DATA.videos[i],
            path=f"{i}.mp4",
            category=cat,
            tournament="Test event" if cat == Category.EXPERT else None,
        )
        for i, cat in enumerate((Category.USER, Category.EXPERT, Category.USER))
    )
    decisions = tuple(replace(d, label_origin=Origin.MANUAL) for d in DATA.decisions[:3])
    mixed = Dataset(videos + DATA.videos[3:4], decisions + DATA.decisions[3:4])
    result = retrieve(mixed, decisions[0])
    assert [m.source for m in result.matches] == [videos[1]]
    assert not retrieve(mixed, DATA.decisions[3]).matches


def test_cli(tmp_path, capsys):
    args = ["--db", str(tmp_path / "db")]
    fixture = str(tmp_path / "fixture.json")
    main(["demo", fixture])
    main([*args, "import", fixture])
    capsys.readouterr()
    main([*args, "query", "query"])
    report = json.loads(capsys.readouterr().out)
    assert report["synthetic"]
    assert report["matches"][0]["source"]["id"] == "synthetic-1"
    assert report["matches"][0]["decision"]["decision_ms"] == 1000
    path = tmp_path / "out.json"
    main([*args, "export", str(path)])
    assert len(Dataset.loads(path.read_text()).decisions) == 7


def test_no_action_information_needed():
    unlabelled = Dataset(
        DATA.videos,
        tuple(
            replace(d, action=Action.UNKNOWN, reviewed=False, outcome=None) for d in DATA.decisions
        ),
    )

    def ranking(data):
        return [(m.decision.id, m.similarity) for m in retrieve(data, data.decisions[0]).matches]

    assert ranking(unlabelled) == ranking(DATA)
    report = retrieve(unlabelled, unlabelled.decisions[0])
    assert report.denominator == 0 and report.unknown_count == 5 and not report.counts
