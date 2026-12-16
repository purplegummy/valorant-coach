import sqlite3
from dataclasses import replace

import pytest

from valorant_coach.demo import demo
from valorant_coach.domain import Action, Dataset, Origin, Prediction, State
from valorant_coach.service import Coach
from valorant_coach.storage import SQLite


@pytest.mark.parametrize(
    "fields",
    [
        {"start_ms": -1},
        {"start_ms": 1001},
        {"decision_ms": 2600},
        {"end_ms": 3001},
        {"round": 0},
        {"reviewed": 1},
        {"action": "oops"},
        {"evidence_ms": (2600,)},
        {"decision_ms": 1000.0},
        {"label_origin": "heuristic", "reviewed": True},
    ],
)
def test_invalid_decision(fields):
    data = demo()
    with pytest.raises(ValueError):
        replace(data.decisions[0], **fields).check_source(data.videos[0])


@pytest.mark.parametrize(
    "fields",
    [
        {"allies_alive": 6},
        {"enemies_alive": -1},
        {"round_time_s": 101},
        {"visible_threat": 0},
        {"side": "any"},
        {"allies_alive": True},
    ],
)
def test_invalid_state(fields):
    with pytest.raises(ValueError):
        State(**fields)


def test_json():
    data = demo()
    assert Dataset.loads(data.dumps()) == data
    d = replace(data.decisions[0], state=State(), start_ms=1000, end_ms=3000)
    unknown = Dataset(data.videos, (d,))
    assert Dataset.loads(unknown.dumps()) == unknown
    with pytest.raises(ValueError):
        Dataset.loads('{"schema_version": 2}')
    with pytest.raises(ValueError):
        Dataset.loads(data.dumps().replace('"side":', '"outcome":'))


def test_store(tmp_path):
    path = tmp_path / "coach.db"
    store = SQLite(path)
    coach = Coach(store)
    v = demo().videos[0]
    d = replace(demo().decisions[0], prediction=Prediction(Action.HOLD, "test", (1000,)))
    with pytest.raises(sqlite3.IntegrityError):
        store.insert((), (d,))
    coach.load(Dataset((v,), (d,)))
    with pytest.raises(sqlite3.IntegrityError):
        coach.load(Dataset((demo().videos[1], v), ()))
    assert coach.export().videos == (v,)
    with pytest.raises(sqlite3.IntegrityError):
        coach.annotate(d)
    coach.annotate(replace(d, action=Action.OTHER, reviewed=True, prediction=None), edit=True)
    store.close()
    reopened = SQLite(path)
    assert Coach(reopened).decision(d.id) == replace(
        d, action=Action.OTHER, reviewed=True, label_origin=Origin.MANUAL
    )
    reopened.close()
