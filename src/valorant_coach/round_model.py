"""Round-weighted POV-team probability models with whole-broadcast evaluation."""

import json
from collections import Counter
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np

BASIC_FEATURES = ("attacking", "alive_advantage", "planted")

# Absolute video timestamps, identifiers and results are never game-state inputs.
_RESERVED = {
    "bias",
    "source",
    "source_id",
    "video_id",
    "round",
    "round_id",
    "round_number",
    "ms",
    "time",
    "time_ms",
    "timestamp",
    "timestamp_ms",
    "at_ms",
    "frame",
    "label",
    "target",
    "outcome",
    "outcome_ms",
    "won",
    "winner",
    "attack_won",
}


def _validate_features(fields):
    if not isinstance(fields, dict) or not fields:
        raise ValueError("Expected game-state features")
    for key, value in fields.items():
        if not isinstance(key, str) or not key.strip() or key.strip().casefold() in _RESERVED:
            raise ValueError("Exclude identifiers, absolute timestamps and labels from features")
        if value is not None and (type(value) not in (float, int, bool) or not isfinite(value)):
            raise ValueError("Features must be finite numbers or null")
    if fields.get("attacking") not in (None, 0, 1):
        raise ValueError("Expected binary attacking flag")


def _validate(rows):
    winners = {}
    for row in rows:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip() for k in ("source", "round_id")
        ):
            raise ValueError("Expected a broadcast source and a round ID")
        fields = row.get("features")
        if type(row.get("won")) is not bool:
            raise ValueError("Expected POV-team won boolean")
        _validate_features(fields)
        # A POV change to the other team flips 'won' within the same round.
        attack = fields.get("attacking")
        if attack is not None:
            key = (row["source"], row["round_id"])
            attack_won = bool(attack) == row["won"]
            if winners.setdefault(key, attack_won) != attack_won:
                raise ValueError("Conflicting round outcomes for the same broadcast and round")
    if len({row["source"] for row in rows}) < 2:
        raise ValueError("Need at least two broadcasts for held-out evaluation")


def _weights(rows):
    keys = [(r["source"], r["round_id"]) for r in rows]
    counts = Counter(keys)
    return np.array([1 / counts[k] for k in keys])


def _matrix(names, features):
    return np.array([[row.get(name) for name in names] for row in features], dtype=float)


def _design(x, center, scale):
    missing = np.isnan(x)
    z = np.where(missing, 0.0, (x - center) / scale)
    return np.column_stack((np.ones(len(x)), z, missing))


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


@dataclass(frozen=True)
class RoundModel:
    """A JSON-serializable logistic model. Inference needs only NumPy."""

    names: tuple[str, ...]
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    def predict(self, features: list[dict]) -> list[float]:
        if not features:
            return []
        x = _matrix(self.names, features)
        return _sigmoid(self._terms(x).sum(axis=1)).tolist()

    def _terms(self, x):
        # Match TreeSHAP's order with one column per feature and bias last.
        terms = _design(x, self.center, self.scale) * self.coefficients
        values, missing = np.hsplit(terms[:, 1:], 2)
        return np.column_stack((values + missing, terms[:, 0]))

    def save(self, path):
        data = dict(
            version=1,
            names=self.names,
            center=self.center.tolist(),
            scale=self.scale.tolist(),
            coefficients=self.coefficients.tolist(),
        )
        Path(path).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("Unsupported round model version")
        names = data.get("names")
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(n, str) for n in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("Invalid round model feature names")
        n = len(names)
        arrays = [
            np.asarray(data.get(key), dtype=float) for key in ("center", "scale", "coefficients")
        ]
        if any(
            a.shape != (size,) or not np.isfinite(a).all()
            for a, size in zip(arrays, (n, n, 2 * n + 1), strict=True)
        ) or np.any(arrays[1] <= 0):
            raise ValueError("Invalid round model parameters")
        return cls(tuple(names), *arrays)


def _logistic(names, x, y, weights):
    # Only observed training values contribute to location and scale.
    present = ~np.isnan(x)
    mass = weights @ present
    center = (weights @ np.where(present, x, 0)) / mass
    scale = np.sqrt((weights @ np.where(present, (x - center) ** 2, 0)) / mass)
    scale[scale < 1e-8] = 1.0
    design = _design(x, center, scale)
    # Keep the v1 file layout but do not learn coefficients for missing HUD reads.
    design[:, 1 + len(names) :] = 0
    # One unit of weight per round. A weaker intercept penalty keeps a one-class
    # training fold finite. Penalize standardized values.
    coef = np.zeros(design.shape[1])
    penalty = np.full(len(coef), 4.0)
    penalty[0] = 1.0
    for _ in range(30):
        prob = _sigmoid(design @ coef)
        grad = design.T @ (weights * (prob - y)) + penalty * coef
        hessian = (design.T * (weights * prob * (1 - prob))) @ design + np.diag(penalty)
        step = np.linalg.solve(hessian, grad)
        coef -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return RoundModel(names, center, scale, coef)


def _training_data(rows):
    # Sparse signals can identify a single round. Count support only inside the fit.
    observed = {}
    for row in rows:
        for key, value in row["features"].items():
            if value is not None:
                observed.setdefault(key, set()).add((row["source"], row["round_id"]))
    minimum = min(5, len({(r["source"], r["round_id"]) for r in rows}))

    def supported(key, seen):
        if key in BASIC_FEATURES:
            return True
        if len(seen) < minimum:
            return False
        if key.startswith("utility_") or key == "recent_ability_use":
            # Both values must have independent round support in this training fold.
            return all(
                len({(r["source"], r["round_id"]) for r in rows if r["features"].get(key) == value})
                >= minimum
                for value in (0, 1)
            )
        return True

    names = tuple(sorted(k for k, seen in observed.items() if supported(k, seen)))
    if not names:
        raise ValueError("No observed game-state features in training split")
    x = _matrix(names, (r["features"] for r in rows))
    y = np.array([r["won"] for r in rows], dtype=float)
    return names, x, y, _weights(rows)


def _tree(x, y, weights, *, base=None, rounds=20):
    import xgboost as xgb

    # Fixed shallow comparison. XGBoost handles missing values directly.
    return xgb.train(
        dict(
            objective="binary:logistic",
            base_score=0.5,
            tree_method="hist",
            max_depth=2,
            eta=0.1,
            reg_lambda=2.0,
            seed=0,
            nthread=1,
        ),
        xgb.DMatrix(
            x,
            label=y,
            weight=weights,
            nthread=1,
            feature_names=base.feature_names if base is not None else None,
        ),
        num_boost_round=rounds,
        xgb_model=base,
    )


def continue_trees(rows, source, output, rounds=5):
    """Append trees to a separate candidate with exactly the checkpoint's input columns."""
    import xgboost as xgb

    _validate(rows)
    if rounds < 1 or Path(source).resolve() == Path(output).resolve():
        raise ValueError("Need positive boosting rounds and a separate output")
    base = xgb.Booster(params={"nthread": 1})
    base.load_model(source)
    names = base.feature_names
    if not names or not set(names) <= {key for row in rows for key in row["features"]}:
        raise ValueError("Missing original feature columns")
    before = base.get_dump(dump_format="json")
    values = _matrix(names, (row["features"] for row in rows))
    labels = np.array([row["won"] for row in rows], dtype=float)
    model = _tree(values, labels, _weights(rows), base=base, rounds=rounds)
    pending = Path(output).with_suffix(".partial.json")
    model.save_model(pending)
    check = xgb.Booster(params={"nthread": 1})
    check.load_model(pending)
    after = check.get_dump(dump_format="json")
    if (
        before != after[: len(before)]
        or len(after) != len(before) + rounds
        or check.feature_names != names
    ):
        raise ValueError("Existing trees or feature order changed during continuation")
    pending.replace(output)
    return dict(initial_trees=len(before), total_trees=len(after), features=names)


def save_trees(rows, path):
    """Save a production-format candidate separately from held-out scores."""
    names, x, y, w = _training_data(rows)
    booster = _tree(x, y, w)
    booster.feature_names = list(names)
    booster.save_model(path)


def restore_holdout(rows, directory):
    """Reconstruct the original comparison fold once from its frozen training partition."""
    directory.mkdir(parents=True, exist_ok=True)
    _logistic(*_training_data(rows)).save(directory / "model.json")
    save_trees(rows, directory / "xgboost.json")
    save_trees(
        [dict(r, features={k: r["features"][k] for k in BASIC_FEATURES}) for r in rows],
        directory / "basic-xgboost.json",
    )


def _boosted(x, y, weights, test):
    import xgboost as xgb

    tree = _tree(x, y, weights)
    matrix = xgb.DMatrix(test, nthread=1)
    return tree.predict(matrix), tree.predict(matrix, pred_contribs=True)


def predict_saved(directory, queries):
    """Score external observations using only the fitted, named model columns."""
    import xgboost as xgb

    if not queries:
        return []
    for fields in queries:
        _validate_features(fields)
    results = [{"terms": {}} for _ in queries]
    linear = RoundModel.load(directory / "model.json")
    terms = linear._terms(_matrix(linear.names, queries))
    _record(results, "logistic", linear.names, _sigmoid(terms.sum(axis=1)), terms)
    for key, file in (("basic", "basic-xgboost.json"), ("xgboost", "xgboost.json")):
        tree = xgb.Booster(params={"nthread": 1})
        tree.load_model(directory / file)
        names = tree.feature_names
        matrix = xgb.DMatrix(_matrix(names, queries), feature_names=names, nthread=1)
        _record(results, key, names, tree.predict(matrix), tree.predict(matrix, pred_contribs=True))
    return results


def _record(results, key, fields, probabilities, terms):
    for row, p, values in zip(results, probabilities, terms.tolist(), strict=True):
        row[key] = float(p)
        row["terms"][key] = dict(zip((*fields, "bias"), values, strict=True))


def _fold(training, queries, *, basic=False):
    """Predictions and additive log-odds terms from the same fold."""
    names, x, y, w = _training_data(training)
    test = _matrix(names, queries)
    results = [{"terms": {}} for _ in queries]

    terms = _logistic(names, x, y, w)._terms(test)
    _record(results, "logistic", names, _sigmoid(terms.sum(axis=1)), terms)
    _record(results, "xgboost", names, *_boosted(x, y, w, test))
    if basic:
        # Preserve the feature ordering of an independent three-column fit.
        cols = [i for i, name in enumerate(names) if name in BASIC_FEATURES]
        if not cols:
            raise ValueError("No observed basic game-state features in training split")
        fields = [names[i] for i in cols]
        _record(results, "basic", fields, *_boosted(x[:, cols], y, w, test[:, cols]))
    return results


def predict_holdout(examples, source, queries):
    """Score unlabeled replay observations without using their broadcast to fit."""
    rows = list(examples)
    _validate(rows)
    training = [r for r in rows if r["source"] != source]
    if len(training) == len(rows):
        raise ValueError("Unknown held-out broadcast")
    queries = list(queries)
    for fields in queries:
        _validate_features(fields)
    return _fold(training, queries, basic=True) if queries else []


def train(examples):
    """Preselect logistic for inference. Both reported scores are strictly out of fold."""
    rows = list(examples)
    _validate(rows)
    sources = sorted({row["source"] for row in rows})
    labels = np.array([r["won"] for r in rows], dtype=float)
    weights = _weights(rows)
    predictions = {key: np.empty(len(rows)) for key in ("logistic", "xgboost")}
    attributions = [{} for _ in rows]

    def brier(index):
        return {
            key: float(np.average((p[index] - labels[index]) ** 2, weights=weights[index]))
            for key, p in predictions.items()
        } | {"constant": 0.25}

    folds = []
    for source in sources:
        train_rows = [r for r in rows if r["source"] != source]
        idx = [i for i, r in enumerate(rows) if r["source"] == source]
        test = [rows[i]["features"] for i in idx]
        for i, result in zip(idx, _fold(train_rows, test), strict=True):
            for key in predictions:
                predictions[key][i] = result[key]
            attributions[i] = result["terms"]
        folds.append(
            dict(
                held_out=source,
                train_rounds=round(weights.sum() - weights[idx].sum()),
                rounds=round(weights[idx].sum()),
                examples=len(idx),
                brier=brier(idx),
            )
        )

    model = _logistic(*_training_data(rows))
    report = dict(
        model="logistic",
        sources=sources,
        rounds=round(weights.sum()),
        examples=len(rows),
        features=list(model.names),
        folds=folds,
        brier=brier(slice(None)),
        xgb_predictions=predictions["xgboost"].tolist(),
        attributions=attributions,
    )
    return model, report, predictions["logistic"].tolist()
