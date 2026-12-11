import pytest

from titanic.config import MODEL_PATH


@pytest.fixture(scope="session", autouse=True)
def trained_model():
    """Train once if no model is saved yet (e.g. on a fresh CI checkout)."""
    if not MODEL_PATH.exists():
        from titanic import train
        train.main()
