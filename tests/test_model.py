import json

from titanic.config import METRICS_PATH
from titanic.predict import predict_proba


def test_metrics_are_sane():
    m = json.loads(METRICS_PATH.read_text())
    assert m["holdout"]["accuracy"] > 0.75
    assert m["holdout"]["roc_auc"] > 0.80
    assert {r["model"] for r in m["comparison"]} >= {"Logistic Regression", "Random Forest"}


def test_known_patterns():
    rich_woman, poor_man = predict_proba([
        {"Pclass": 1, "Sex": "female", "Age": 30, "SibSp": 0, "Parch": 0, "Fare": 80,
         "Cabin": "B5", "Embarked": "C"},
        {"Pclass": 3, "Sex": "male", "Age": 30, "SibSp": 0, "Parch": 0, "Fare": 7.9,
         "Embarked": "S"},
    ])
    assert rich_woman > 0.8
    assert poor_man < 0.2


def test_probabilities_in_range():
    ps = predict_proba([{"Pclass": c, "Sex": s} for c in (1, 2, 3) for s in ("male", "female")])
    assert all(0 <= p <= 1 for p in ps)
