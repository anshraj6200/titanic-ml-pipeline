"""Export a fitted pipeline to plain JSON so the browser can run it.

The JSON holds the feature lookup tables, the scaler, the one-hot categories and
the model itself (coefficients or decision trees). ``web/js/model.js`` reads it.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from .pipeline import CATEGORIES


def _floats(values):
    return [float(v) for v in values]  # repr round-trips exactly in JSON


def _tree(tree, leaf_value) -> dict:
    t = tree.tree_
    leaves = t.children_left == -1
    return {
        "f": [int(f) if not leaf else -1 for f, leaf in zip(t.feature, leaves)],
        "t": [float(x) if not leaf else 0.0 for x, leaf in zip(t.threshold, leaves)],
        "l": t.children_left.tolist(),
        "r": t.children_right.tolist(),
        "v": [float(leaf_value(t.value[i])) if leaves[i] else 0.0 for i in range(t.node_count)],
    }


def _model(model) -> dict:
    if isinstance(model, LogisticRegression):
        return {"type": "logistic", "coef": _floats(model.coef_[0]),
                "intercept": float(model.intercept_[0])}
    if isinstance(model, RandomForestClassifier):
        positive = list(model.classes_).index(1)
        return {"type": "forest", "trees": [
            _tree(est, lambda v: v[0][positive] / v[0].sum()) for est in model.estimators_
        ]}
    if isinstance(model, GradientBoostingClassifier):
        prior = float(model.init_.class_prior_[1])
        return {"type": "gbm", "init": float(np.log(prior / (1 - prior))),
                "learning_rate": float(model.learning_rate),
                "trees": [_tree(est, lambda v: v[0][0]) for est in model.estimators_[:, 0]]}
    raise TypeError(f"Cannot export {type(model).__name__} to the browser")


def export_pipeline(pipe: Pipeline, name: str) -> dict:
    feats = pipe.named_steps["features"]
    scaler = pipe.named_steps["prep"].named_transformers_["num"]
    return {
        "name": name,
        "age_by_title": feats.age_by_title_,
        "fare_by_class": {str(k): v for k, v in feats.fare_by_class_.items()},
        "numeric": NUMERIC_FEATURES,
        "mean": _floats(scaler.mean_),
        "scale": _floats(scaler.scale_),
        "categorical": CATEGORICAL_FEATURES,
        "categories": CATEGORIES,
        "model": _model(pipe.named_steps["model"]),
    }
