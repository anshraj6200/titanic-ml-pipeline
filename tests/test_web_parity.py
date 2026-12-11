"""The browser model (web/js/model.js) must match scikit-learn."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from titanic.config import ROOT
from titanic.data import load_raw
from titanic.features import RAW_COLUMNS
from titanic.predict import predict_proba

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def test_js_matches_python(tmp_path: Path):
    df = load_raw()[RAW_COLUMNS]
    extra = [{"Pclass": 2, "Sex": "female", "Title": "Mrs", "Age": None, "Fare": None},
             {"Pclass": 3, "Sex": "male", "Age": 5, "SibSp": 3, "Parch": 2, "Cabin": "G6"}]
    rows = json.loads(df.to_json(orient="records")) + extra
    path = tmp_path / "rows.json"
    path.write_text(json.dumps(rows))
    out = subprocess.run(["node", str(ROOT / "tests" / "web_predict.js"), str(path)],
                         capture_output=True, text=True, check=True)
    js = np.array(json.loads(out.stdout))
    py = np.array(predict_proba(rows))
    assert np.abs(js - py).max() < 1e-9
