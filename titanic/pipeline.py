"""The full preprocessing + model pipeline and the candidate models."""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from .config import RANDOM_STATE
from .features import CATEGORICAL_FEATURES, DECKS, NUMERIC_FEATURES, TITLES, TitanicFeatures

CATEGORIES = {
    "Sex": ["female", "male"],
    "Title": TITLES,
    "Embarked": ["C", "Q", "S"],
    "Deck": DECKS,
}


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(categories=[CATEGORIES[c] for c in CATEGORICAL_FEATURES],
                              handle_unknown="ignore", sparse_output=False),
         CATEGORICAL_FEATURES),
    ])


def make_pipeline(model) -> Pipeline:
    return Pipeline([
        ("features", TitanicFeatures()),
        ("prep", preprocessor()),
        ("model", model),
    ])


def candidates() -> dict:
    """Models compared by cross-validation, with a small tuning grid each."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000),
            {"model__alpha": [0.3, 1.0, 3.0, 10.0]},
        ),
        "K-Nearest Neighbours": (
            KNeighborsClassifier(),
            {"model__n_neighbors": [5, 9, 15], "model__weights": ["uniform", "distance"]},
        ),
        "Support Vector Machine": (
            CalibratedClassifierCV(SVC(random_state=RANDOM_STATE), ensemble=False),
            {"model__estimator__C": [0.5, 1.0, 3.0],
             "model__estimator__gamma": ["scale", 0.05]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
            {"model__max_depth": [5, 7, None], "model__min_samples_leaf": [1, 3]},
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {"model__n_estimators": [100, 200], "model__max_depth": [2, 3],
             "model__learning_rate": [0.05, 0.1]},
        ),
    }


# Models whose fitted form can be exported to JSON and run in the browser.
WEB_EXPORTABLE = {"Logistic Regression", "Random Forest", "Gradient Boosting"}
