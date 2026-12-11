"""Train, tune and compare models; save the winner and its reports.

    python -m titanic.train
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from . import __version__
from .config import (METRICS_PATH, MODEL_DIR, MODEL_PATH, RANDOM_STATE, TEST_SIZE,
                     WEB_DATA_DIR)
from .data import load_raw, split_xy
from .export import export_pipeline
from .features import RAW_COLUMNS
from .pipeline import WEB_EXPORTABLE, candidates, make_pipeline


IMPORTANCE_LABELS = {"Name": "Name (title)", "Cabin": "Cabin (deck)", "SibSp": "Siblings/spouses",
                     "Parch": "Parents/children", "Pclass": "Class"}


def _scores(y_true, proba) -> dict:
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def _round(obj, digits=4):
    if isinstance(obj, dict):
        return {k: _round(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, digits) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), digits)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main() -> dict:
    df = load_raw()
    X, y = split_xy(df)
    X = X[RAW_COLUMNS]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results, fitted = [], {}
    for name, (model, grid) in candidates().items():
        start = time.perf_counter()
        search = GridSearchCV(make_pipeline(model), grid, cv=cv, scoring="accuracy",
                              n_jobs=-1)
        search.fit(X_train, y_train)
        best = search.best_index_
        proba = search.best_estimator_.predict_proba(X_test)[:, 1]
        fitted[name] = (search, proba)
        results.append({
            "model": name,
            "cv_accuracy": search.cv_results_["mean_test_score"][best],
            "cv_std": search.cv_results_["std_test_score"][best],
            "best_params": {k.replace("model__estimator__", "").replace("model__", ""): v for k, v in search.best_params_.items()},
            "test": _scores(y_test, proba),
            "seconds": time.perf_counter() - start,
            "web_exportable": name in WEB_EXPORTABLE,
        })
        print(f"{name:<24} CV acc {results[-1]['cv_accuracy']:.3f} "
              f"+/- {results[-1]['cv_std']:.3f}   test acc {results[-1]['test']['accuracy']:.3f}"
              f"   AUC {results[-1]['test']['roc_auc']:.3f}")

    results.sort(key=lambda r: r["cv_accuracy"], reverse=True)
    # Serve the best model the browser can also run, so the API and the live site agree.
    chosen = next(r for r in results if r["web_exportable"])
    search, proba = fitted[chosen["model"]]
    print(f"\nSelected: {chosen['model']} (best web-exportable model by CV accuracy)")

    fpr, tpr, _ = roc_curve(y_test, proba)
    keep = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 60)).astype(int))
    tn, fp, fn, tp = confusion_matrix(y_test, (proba >= 0.5).astype(int)).ravel()

    holdout_pipe = search.best_estimator_
    imp = permutation_importance(holdout_pipe, X_test, y_test, scoring="accuracy",
                                 n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1)
    importance = sorted(
        ({"feature": IMPORTANCE_LABELS.get(c, c), "mean": m, "std": s}
         for c, m, s in zip(RAW_COLUMNS, imp.importances_mean, imp.importances_std)),
        key=lambda d: d["mean"], reverse=True)

    # Final model: same settings, refit on every labelled passenger.
    final = make_pipeline(candidates()[chosen["model"]][0])
    final.set_params(**search.best_params_)
    final.fit(X, y)

    metrics = _round({
        "version": __version__,
        "selected_model": chosen["model"],
        "selection_rule": "highest 5-fold CV accuracy among browser-exportable models",
        "n_train": len(X_train), "n_test": len(X_test), "n_total": len(X),
        "comparison": results,
        "holdout": {
            **chosen["test"],
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "roc_curve": {"fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist()},
        },
        "permutation_importance": importance,
    })

    MODEL_DIR.mkdir(exist_ok=True)
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    (WEB_DATA_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (WEB_DATA_DIR / "model.json").write_text(
        json.dumps(export_pipeline(final, chosen["model"]), separators=(",", ":")))
    print(f"Saved {MODEL_PATH.name}, metrics.json and web/data/model.json")
    return metrics


if __name__ == "__main__":
    main()
