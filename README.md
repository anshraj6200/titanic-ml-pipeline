# Titanic Survival Analytics

**Exploratory data analysis → feature engineering → model comparison → REST API → live dashboard**

[![CI](https://github.com/anshraj6200/EDA-on-Titanic-Dataset/actions/workflows/ci.yml/badge.svg)](https://github.com/anshraj6200/EDA-on-Titanic-Dataset/actions/workflows/ci.yml)

**Live dashboard:** https://anshraj6200.github.io/EDA-on-Titanic-Dataset/

This project began as an exploratory analysis of the Titanic passenger list and has grown into a complete machine-learning project:

- **Interactive dashboard** (GitHub Pages): explore survival by sex, class, title, age, family size, fare, port and deck; try a survival predictor; inspect how the model was chosen.
- **ML pipeline** (`titanic/`): validated data loading, a scikit-learn feature-engineering transformer, five tuned models compared by cross-validation, permutation importance.
- **REST API** (`api/`): FastAPI service with single and batch prediction, Docker image and one-click Render config.
- **The model runs in the browser.** The trained model is exported to JSON and executed by plain JavaScript; a test checks it matches scikit-learn to within 10⁻⁹ on every passenger.
- **Tests and CI**: pytest suite; GitHub Actions retrains, tests and redeploys the site on every push.

---

## Contents

1. [Key findings](#key-findings)
2. [Model results](#model-results)
3. [Project structure](#project-structure)
4. [Run it locally](#run-it-locally)
5. [REST API](#rest-api)
6. [Deployment](#deployment)
7. [Methodology](#methodology)

---

## Key findings

![Survival rate by sex, class and title](reports/figures/survival_by_group.png)

| Finding | Evidence |
|---|---|
| **Sex mattered most** | 74% of women survived against 19% of men |
| **Class came next** | 63% survived in 1st class, 47% in 2nd, 24% in 3rd |
| **Sex and class compound** | 97% of 1st-class women survived; 14% of 3rd-class men |
| **Children were prioritised, but only boys stand out by title** | "Master" (boys) 57% vs "Mr" 16% |
| **Small families did best** | 58% in groups of 2–4, 30% travelling alone, 16% in families of 5+ |
| **Fare tracks survival** | from 20% in the cheapest quartile to 58% in the most expensive |
| **Missing data is informative** | 77% of passengers have no cabin recorded; they survived at 30% vs 67% for those with one |

<p>
  <img src="reports/figures/sex_class_heatmap.png" width="45%" alt="Survival rate heatmap by sex and class">
  <img src="reports/figures/age_distribution.png" width="53%" alt="Age distribution by outcome">
</p>

## Model results

80/20 stratified split. Each model was tuned with a grid search inside 5-fold stratified cross-validation on the 80%; the 20% hold-out was used once, for the final numbers.

| Model | CV accuracy | Hold-out accuracy | ROC AUC | F1 |
|---|---|---|---|---|
| Support Vector Machine | 82.9% ± 2.2 | 83.8% | 0.853 | 0.779 |
| **Random Forest (served)** | **82.7% ± 2.4** | **81.0%** | **0.843** | **0.742** |
| Gradient Boosting | 82.4% ± 1.2 | 79.9% | 0.850 | 0.731 |
| Logistic Regression | 82.3% ± 3.5 | 84.9% | 0.869 | 0.800 |
| K-Nearest Neighbours | 81.0% ± 1.8 | 79.9% | 0.823 | 0.731 |

The models are within about two points of each other, which is within one standard deviation of the cross-validation scores: on 891 passengers, the features matter far more than the algorithm. The served model is the best by CV accuracy among those that can be exported to the browser (logistic regression, random forest, gradient boosting), so the API and the live site give identical answers. The SVM scored 0.2 points higher in CV but cannot run in plain JavaScript.

<p>
  <img src="reports/figures/model_comparison.png" width="55%" alt="Model comparison">
  <img src="reports/figures/roc_curve.png" width="35%" alt="ROC curve">
</p>

![Permutation importance](reports/figures/feature_importance.png)

Sex, the title extracted from the name and the number of siblings/spouses carry most of the signal. Class shows near-zero importance only because fare, cabin and title already carry the same information: shuffling one of them alone barely hurts.

*Numbers above are from the run committed in `models/metrics.json`; retraining with a different library version can move them slightly.*

## Project structure

```
├── data/titanic.csv             # Kaggle training set, 891 passengers
├── titanic/                     # Python package
│   ├── data.py                  # load + validate the CSV
│   ├── features.py              # TitanicFeatures transformer (title, family, deck, imputation)
│   ├── pipeline.py              # preprocessing + the five candidate models and grids
│   ├── train.py                 # tune, compare, evaluate, save model and metrics
│   ├── export.py                # fitted pipeline -> JSON for the browser
│   ├── predict.py               # load model, score passengers
│   └── eda.py                   # statistics for the dashboard + README figures
├── api/main.py                  # FastAPI service
├── web/                         # static dashboard (deployed to GitHub Pages)
│   ├── js/model.js              # JavaScript mirror of the pipeline
│   ├── js/app.js                # charts and predictor
│   └── data/                    # eda.json, metrics.json, model.json (generated)
├── tests/                       # pytest suite, including JS/Python parity
├── notebooks/01_eda_original.ipynb
├── reports/                     # figures and the original EDA report (PDF)
├── models/metrics.json          # results of the last training run
├── Dockerfile, render.yaml      # API deployment
└── .github/workflows/ci.yml     # train, test, deploy
```

## Run it locally

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m titanic.train              # tune and compare models (about 30 s)
python -m titanic.eda                # dashboard statistics and figures
pytest -q                            # 13 tests; the parity test needs Node.js

python -m http.server 8080 --directory web   # dashboard at http://localhost:8080
uvicorn api.main:app --reload                # API at http://localhost:8000/docs
```

`make all`, `make api` and `make site` do the same if you have `make`.

## REST API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Model loaded and version |
| GET | `/metrics` | Model comparison and hold-out metrics |
| POST | `/predict` | One passenger → survival probability |
| POST | `/predict/batch` | Up to 1000 passengers |

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"pclass": 1, "sex": "female", "age": 29, "fare": 211.3, "cabin": "B5", "embarked": "S"}'
# {"survival_probability": 0.9628, "survived": true}
```

Fields: `pclass` (1–3), `sex`, and optionally `age`, `sibsp`, `parch`, `fare`, `embarked` (C/Q/S), `cabin`, `name` ("Surname, Title. Given") or `title` (Mr/Mrs/Miss/Master/Rare). Missing values are imputed exactly as in training.

## Deployment

- **Dashboard**: every push to `main` runs CI, which retrains, tests and publishes `web/` to the `gh-pages` branch, served by GitHub Pages.
- **API**: `docker build -t titanic-api . && docker run -p 8000:8000 titanic-api`. To host it, create a Render web service from this repository; `render.yaml` configures it (free tier).

## Methodology

1. **Validation**: required columns, labels in {0, 1}, class in {1, 2, 3}, unique IDs.
2. **Feature engineering**: title from the name (rare honorifics grouped), family size and travelling alone, cabin deck and has-cabin, log fare, port.
3. **Imputation inside the pipeline**: missing age → median age for the passenger's title; missing fare → median for their class. Learned on the training fold only, so cross-validation has no leakage.
4. **Encoding**: standard scaling for numeric features; one-hot with fixed category lists, so unseen values are ignored safely.
5. **Model selection**: stratified 5-fold CV with grid search per model; final hold-out evaluation; the selected configuration is then refit on all 891 passengers for serving.
6. **Explainability**: permutation importance on raw input columns, measured on the hold-out set.
7. **Browser parity**: random-forest trees are exported node by node; the JavaScript reproduces scikit-learn's float32 threshold comparison, and `tests/test_web_parity.py` checks every passenger.

### Limitations

- 891 passengers is small; differences of a point or two between models are noise.
- The data describes 1912 evacuation practice; the predictor is a teaching tool, not a statement about anyone's worth or odds today.
- The Kaggle test set has no labels, so it is not used here.

---

*Original EDA (July 2025): `notebooks/01_eda_original.ipynb` and `reports/EDA-report-original.pdf`.*
