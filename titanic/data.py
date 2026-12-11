"""Loading and validating the raw passenger list."""
import pandas as pd

from .config import DATA_PATH

EXPECTED = ["PassengerId", "Survived", "Pclass", "Name", "Sex", "Age", "SibSp",
            "Parch", "Ticket", "Fare", "Cabin", "Embarked"]


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(EXPECTED) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    if not df["Survived"].isin([0, 1]).all():
        raise ValueError("Survived must be 0 or 1")
    if not df["Pclass"].isin([1, 2, 3]).all():
        raise ValueError("Pclass must be 1, 2 or 3")
    if df["PassengerId"].duplicated().any():
        raise ValueError("PassengerId must be unique")
    return df


def split_xy(df: pd.DataFrame):
    return df.drop(columns=["Survived"]), df["Survived"].astype(int)
