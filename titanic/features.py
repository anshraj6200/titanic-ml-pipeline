"""Feature engineering for the Titanic survival model.

Every rule here is mirrored by ``web/js/model.js`` so the browser predictor and
the Python model give the same answer. ``tests/test_web_parity.py`` checks that.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TITLE_MAP = {
    "Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs", "Lady": "Rare", "Countess": "Rare",
    "the Countess": "Rare", "Dona": "Rare", "Don": "Rare", "Sir": "Rare",
    "Jonkheer": "Rare", "Capt": "Rare", "Col": "Rare", "Major": "Rare",
    "Dr": "Rare", "Rev": "Rare",
}
TITLES = ["Master", "Miss", "Mr", "Mrs", "Rare"]
DECKS = ["A", "B", "C", "D", "E", "F", "G", "U"]

NUMERIC_FEATURES = ["Pclass", "Age", "LogFare", "SibSp", "Parch", "FamilySize",
                    "IsAlone", "HasCabin"]
CATEGORICAL_FEATURES = ["Sex", "Title", "Embarked", "Deck"]
RAW_COLUMNS = ["Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin",
               "Embarked"]

_TITLE_RE = re.compile(r",\s*([^.]+)\.")


def _blank(value) -> bool:
    return value is None or (isinstance(value, float) and np.isnan(value)) or value == ""


def extract_title(name) -> str | None:
    """'Braund, Mr. Owen Harris' -> 'Mr'; unknown honorifics -> 'Rare'."""
    if _blank(name):
        return None
    match = _TITLE_RE.search(str(name))
    if not match:
        return None
    return TITLE_MAP.get(match.group(1).strip(), "Rare")


def infer_title(sex, age, sibsp) -> str:
    """Best guess at a title when no name is given (used by the API and web form)."""
    young = not _blank(age) and float(age) < 13
    if sex == "male":
        return "Master" if young else "Mr"
    if young or (not _blank(age) and float(age) < 18):
        return "Miss"
    return "Mrs" if (not _blank(sibsp) and int(sibsp) > 0) else "Miss"


def deck_of(cabin) -> str:
    if _blank(cabin):
        return "U"
    letter = str(cabin).strip()[:1].upper()
    return letter if letter in DECKS else "U"


class TitanicFeatures(BaseEstimator, TransformerMixin):
    """Turns raw passenger rows into model features.

    Learns two lookup tables at fit time: the median age per title (to fill
    missing ages) and the median fare per class (to fill missing fares).
    """

    def fit(self, X: pd.DataFrame, y=None):
        df = self._base(X)
        overall_age = float(df["Age"].median())
        self.age_by_title_ = {
            t: float(df.loc[df["Title"] == t, "Age"].median())
            if df.loc[df["Title"] == t, "Age"].notna().any() else overall_age
            for t in TITLES
        }
        overall_fare = float(df["Fare"].median())
        self.fare_by_class_ = {
            int(c): float(df.loc[df["Pclass"] == c, "Fare"].median())
            if df.loc[df["Pclass"] == c, "Fare"].notna().any() else overall_fare
            for c in (1, 2, 3)
        }
        return self

    @staticmethod
    def _base(X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X).copy()
        for col in RAW_COLUMNS + ["Title"]:
            if col not in df:
                df[col] = np.nan
        df["Pclass"] = pd.to_numeric(df["Pclass"]).astype(int)
        df["Sex"] = df["Sex"].astype(str).str.lower()
        for col in ("Age", "Fare", "SibSp", "Parch"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df[["SibSp", "Parch"]] = df[["SibSp", "Parch"]].fillna(0)
        titles = []
        for given, name, sex, age, sibsp in zip(df["Title"], df["Name"], df["Sex"],
                                                df["Age"], df["SibSp"]):
            title = given if (not _blank(given) and given in TITLES) else extract_title(name)
            titles.append(title or infer_title(sex, age, sibsp))
        df["Title"] = titles
        return df

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._base(X)
        age = df["Age"].copy()
        missing_age = age.isna()
        age[missing_age] = df.loc[missing_age, "Title"].map(self.age_by_title_)
        fare = df["Fare"].copy()
        missing_fare = fare.isna()
        fare[missing_fare] = df.loc[missing_fare, "Pclass"].map(self.fare_by_class_)

        family = df["SibSp"] + df["Parch"] + 1
        embarked = df["Embarked"].where(df["Embarked"].isin(["C", "Q", "S"]), "S")
        return pd.DataFrame({
            "Pclass": df["Pclass"].astype(float),
            "Age": age.astype(float),
            "LogFare": np.log1p(fare.astype(float)),
            "SibSp": df["SibSp"].astype(float),
            "Parch": df["Parch"].astype(float),
            "FamilySize": family.astype(float),
            "IsAlone": (family == 1).astype(float),
            "HasCabin": df["Cabin"].map(lambda c: 0.0 if _blank(c) else 1.0),
            "Sex": df["Sex"],
            "Title": df["Title"],
            "Embarked": embarked,
            "Deck": df["Cabin"].map(deck_of),
        }, index=df.index)
