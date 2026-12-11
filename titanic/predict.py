"""Load the saved model and score passengers."""
from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd

from .config import MODEL_PATH
from .features import RAW_COLUMNS


@lru_cache(maxsize=1)
def load_model(path=MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m titanic.train` first")
    return joblib.load(path)


def predict_proba(passengers: list[dict] | pd.DataFrame) -> list[float]:
    df = pd.DataFrame(passengers)
    for col in RAW_COLUMNS + ["Title"]:
        if col not in df:
            df[col] = None
    return load_model().predict_proba(df)[:, 1].tolist()
