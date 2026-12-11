import numpy as np
import pandas as pd

from titanic.data import load_raw
from titanic.features import (NUMERIC_FEATURES, TitanicFeatures, deck_of, extract_title,
                              infer_title)


def test_extract_title():
    assert extract_title("Braund, Mr. Owen Harris") == "Mr"
    assert extract_title("Rothes, the Countess. of (Lucy Noel Martha Dyer-Edwards)") == "Rare"
    assert extract_title("Smith, Mlle. Anne") == "Miss"
    assert extract_title("no title here") is None
    assert extract_title(None) is None


def test_infer_title():
    assert infer_title("male", 8, 0) == "Master"
    assert infer_title("male", np.nan, 0) == "Mr"
    assert infer_title("female", 30, 1) == "Mrs"
    assert infer_title("female", 15, 1) == "Miss"


def test_deck():
    assert deck_of("C85") == "C"
    assert deck_of("T") == "U"
    assert deck_of(np.nan) == "U"


def test_transform_has_no_missing_values():
    df = load_raw()
    out = TitanicFeatures().fit(df).transform(df)
    assert len(out) == len(df)
    assert not out.isna().any().any()
    assert set(NUMERIC_FEATURES) <= set(out.columns)


def test_missing_age_uses_title_median():
    df = load_raw()
    tf = TitanicFeatures().fit(df)
    row = pd.DataFrame([{"Pclass": 3, "Name": "Doe, Master. John", "Sex": "male",
                         "Age": None, "SibSp": 1, "Parch": 1, "Fare": None,
                         "Cabin": None, "Embarked": None}])
    out = tf.transform(row).iloc[0]
    assert out["Age"] == tf.age_by_title_["Master"] < 13
    assert np.isclose(out["LogFare"], np.log1p(tf.fare_by_class_[3]))
    assert out["Embarked"] == "S" and out["Deck"] == "U" and out["FamilySize"] == 3
