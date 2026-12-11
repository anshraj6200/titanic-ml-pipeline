"""Exploratory statistics for the dashboard and static figures for the README.

    python -m titanic.eda
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import FIGURES_DIR, METRICS_PATH, WEB_DATA_DIR  # noqa: E402
from .data import load_raw  # noqa: E402
from .features import deck_of, extract_title  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
AGE_BANDS = [(0, 12, "0-12"), (13, 17, "13-17"), (18, 29, "18-29"), (30, 44, "30-44"),
             (45, 59, "45-59"), (60, 120, "60+")]


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Title"] = df["Name"].map(extract_title)
    df["Deck"] = df["Cabin"].map(deck_of)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["Family"] = df["FamilySize"].map(
        lambda n: "Alone" if n == 1 else ("2-4" if n <= 4 else "5+")).astype(str)
    df["AgeBand"] = pd.cut(df["Age"], [-1] + [hi for _, hi, _ in AGE_BANDS],
                           labels=[lbl for *_, lbl in AGE_BANDS])
    df["FareBand"] = pd.qcut(df["Fare"], 4, labels=["Lowest 25%", "Lower-mid", "Upper-mid",
                                                    "Highest 25%"])
    df["ClassName"] = df["Pclass"].map({1: "1st", 2: "2nd", 3: "3rd"})
    df["SexName"] = df["Sex"].str.capitalize()
    df["Port"] = df["Embarked"].map({"C": "Cherbourg", "Q": "Queenstown", "S": "Southampton"})
    return df


def rate_table(df, col, order=None) -> list[dict]:
    g = df.groupby(col, observed=True)["Survived"].agg(["mean", "count", "sum"])
    if order:
        g = g.reindex([o for o in order if o in g.index])
    return [{"group": str(k), "rate": round(float(r["mean"]), 4), "n": int(r["count"]),
             "survived": int(r["sum"])} for k, r in g.iterrows()]


def build_stats(df: pd.DataFrame) -> dict:
    df = enrich(df)
    hist_bins = list(range(0, 85, 5))
    ages = df.dropna(subset=["Age"])
    survived_hist, _ = np.histogram(ages.loc[ages.Survived == 1, "Age"], bins=hist_bins)
    died_hist, _ = np.histogram(ages.loc[ages.Survived == 0, "Age"], bins=hist_bins)
    heat = df.pivot_table(index="SexName", columns="ClassName", values="Survived",
                          aggfunc=["mean", "count"])
    return {
        "overview": {
            "passengers": len(df),
            "survived": int(df.Survived.sum()),
            "survival_rate": round(float(df.Survived.mean()), 4),
            "median_age": float(df.Age.median()),
            "median_fare": round(float(df.Fare.median()), 2),
            "missing": {c: int(n) for c, n in df[["Age", "Cabin", "Embarked"]].isna().sum().items()},
        },
        "by": {
            "Sex": rate_table(df, "SexName", ["Female", "Male"]),
            "Class": rate_table(df, "ClassName", ["1st", "2nd", "3rd"]),
            "Title": rate_table(df, "Title", ["Mrs", "Miss", "Master", "Rare", "Mr"]),
            "Age band": rate_table(df, "AgeBand", [lbl for *_, lbl in AGE_BANDS]),
            "Family size": rate_table(df, "Family", ["Alone", "2-4", "5+"]),
            "Fare quartile": rate_table(df, "FareBand", ["Lowest 25%", "Lower-mid",
                                                         "Upper-mid", "Highest 25%"]),
            "Port": rate_table(df, "Port", ["Cherbourg", "Queenstown", "Southampton"]),
            "Deck": rate_table(df, "Deck", list("ABCDEFG") + ["U"]),
        },
        "sex_class": [
            {"sex": s, "class": c, "rate": round(float(heat["mean"].loc[s, c]), 4),
             "n": int(heat["count"].loc[s, c])}
            for s in ["Female", "Male"] for c in ["1st", "2nd", "3rd"]
        ],
        "age_hist": {"edges": hist_bins, "survived": survived_hist.tolist(),
                     "died": died_hist.tolist()},
    }


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)


def _rate_bars(ax, rows, title):
    labels = [r["group"] for r in rows]
    rates = [r["rate"] * 100 for r in rows]
    bars = ax.bar(labels, rates, color=BLUE, width=0.6)
    ax.bar_label(bars, labels=[f"{v:.0f}%" for v in rates], color=INK, padding=3)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Survival rate (%)", color=MUTED)
    _style(ax, title)


def make_figures(stats: dict, metrics: dict | None) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 110})

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, key in zip(axes, ["Sex", "Class", "Title"]):
        _rate_bars(ax, stats["by"][key], f"Survival rate by {key.lower()}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "survival_by_group.png")
    plt.close(fig)

    h = stats["age_hist"]
    centers = np.array(h["edges"][:-1]) + 2.5
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(centers - 1.1, h["survived"], width=2.2, color=BLUE, label="Survived")
    ax.bar(centers + 1.1, h["died"], width=2.2, color=ORANGE, label="Did not survive")
    ax.set_xlabel("Age (years)", color=MUTED)
    ax.set_ylabel("Passengers", color=MUTED)
    ax.legend(frameon=False)
    _style(ax, "Age distribution by outcome (passengers with a known age)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "age_distribution.png")
    plt.close(fig)

    grid = np.array([[c["rate"] for c in stats["sex_class"] if c["sex"] == s]
                     for s in ["Female", "Male"]])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(grid):
        ax.text(j, i, f"{v:.0%}", ha="center", va="center",
                color="white" if v > 0.6 else INK, fontsize=12)
    ax.set_xticks(range(3), ["1st", "2nd", "3rd"])
    ax.set_yticks(range(2), ["Female", "Male"])
    ax.set_title("Survival rate by sex and class", loc="left", fontsize=13, pad=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sex_class_heatmap.png")
    plt.close(fig)

    if not metrics:
        return
    comp = sorted(metrics["comparison"], key=lambda r: r["cv_accuracy"])
    fig, ax = plt.subplots(figsize=(9, 4))
    y = np.arange(len(comp))
    ax.barh(y, [r["cv_accuracy"] * 100 for r in comp],
            xerr=[r["cv_std"] * 100 for r in comp], color=BLUE, height=0.55,
            error_kw={"ecolor": MUTED, "capsize": 3})
    ax.set_yticks(y, [r["model"] for r in comp])
    ax.set_xlim(70, 90)
    ax.set_xlabel("5-fold cross-validated accuracy (%) with one standard deviation",
                  color=MUTED)
    _style(ax, "Model comparison")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png")
    plt.close(fig)

    imp = metrics["permutation_importance"][::-1]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh([d["feature"] for d in imp], [d["mean"] * 100 for d in imp],
            xerr=[d["std"] * 100 for d in imp], color=BLUE, height=0.55,
            error_kw={"ecolor": MUTED, "capsize": 3})
    ax.set_xlabel("Accuracy lost when the column is shuffled (percentage points)",
                  color=MUTED)
    _style(ax, f"What the model relies on ({metrics['selected_model']})")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png")
    plt.close(fig)

    roc = metrics["holdout"]["roc_curve"]
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1)
    ax.plot(roc["fpr"], roc["tpr"], color=BLUE, linewidth=2,
            label=f"AUC = {metrics['holdout']['roc_auc']:.3f}")
    ax.set_xlabel("False positive rate", color=MUTED)
    ax.set_ylabel("True positive rate", color=MUTED)
    ax.legend(frameon=False, loc="lower right")
    _style(ax, "ROC curve (hold-out set)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curve.png")
    plt.close(fig)


def main() -> dict:
    stats = build_stats(load_raw())
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (WEB_DATA_DIR / "eda.json").write_text(json.dumps(stats, indent=2))
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None
    make_figures(stats, metrics)
    print(f"Wrote web/data/eda.json and figures in {FIGURES_DIR}")
    return stats


if __name__ == "__main__":
    main()
