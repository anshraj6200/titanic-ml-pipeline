"""REST API for the Titanic survival model.

    uvicorn api.main:app --reload
"""
from __future__ import annotations

import json
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from titanic import __version__
from titanic.config import METRICS_PATH
from titanic.predict import load_model, predict_proba

app = FastAPI(
    title="Titanic Survival API",
    version=__version__,
    description="Predicts the chance a Titanic passenger survived, from the model "
                "trained in this repository.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                   allow_headers=["*"])


class Passenger(BaseModel):
    pclass: Literal[1, 2, 3] = Field(description="Ticket class")
    sex: Literal["male", "female"]
    age: float | None = Field(None, ge=0, le=100, description="Years; blank is imputed")
    sibsp: int = Field(0, ge=0, le=10, description="Siblings / spouses aboard")
    parch: int = Field(0, ge=0, le=10, description="Parents / children aboard")
    fare: float | None = Field(None, ge=0, le=600, description="Ticket fare in 1912 pounds")
    embarked: Literal["C", "Q", "S"] = Field("S", description="Cherbourg, Queenstown, Southampton")
    cabin: str | None = Field(None, max_length=20, description="Cabin number, e.g. C85")
    name: str | None = Field(None, max_length=120, description="'Surname, Title. Given'")
    title: Literal["Mr", "Mrs", "Miss", "Master", "Rare"] | None = None

    model_config = {"json_schema_extra": {"examples": [{
        "pclass": 1, "sex": "female", "age": 29, "sibsp": 0, "parch": 0,
        "fare": 211.3, "embarked": "S", "cabin": "B5", "title": "Miss"}]}}

    def row(self) -> dict:
        return {"Pclass": self.pclass, "Sex": self.sex, "Age": self.age,
                "SibSp": self.sibsp, "Parch": self.parch, "Fare": self.fare,
                "Embarked": self.embarked, "Cabin": self.cabin, "Name": self.name,
                "Title": self.title}


class Prediction(BaseModel):
    survival_probability: float
    survived: bool


@app.get("/health")
def health() -> dict:
    try:
        load_model()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"status": "ok", "version": __version__}


@app.get("/metrics")
def metrics() -> dict:
    if not METRICS_PATH.exists():
        raise HTTPException(503, "Model has not been trained")
    return json.loads(METRICS_PATH.read_text())


@app.post("/predict", response_model=Prediction)
def predict(passenger: Passenger) -> Prediction:
    p = predict_proba([passenger.row()])[0]
    return Prediction(survival_probability=round(p, 4), survived=p >= 0.5)


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(passengers: list[Passenger]) -> list[Prediction]:
    if not 1 <= len(passengers) <= 1000:
        raise HTTPException(422, "Send between 1 and 1000 passengers")
    return [Prediction(survival_probability=round(p, 4), survived=p >= 0.5)
            for p in predict_proba([x.row() for x in passengers])]
