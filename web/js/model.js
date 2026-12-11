/*
 * Runs the exported Titanic model (web/data/model.json) in the browser or Node.
 * Mirrors titanic/features.py exactly; tests/test_web_parity.py checks that the
 * probabilities match scikit-learn's.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.TitanicModel = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const TITLE_MAP = {
    Mr: "Mr", Mrs: "Mrs", Miss: "Miss", Master: "Master", Mlle: "Miss", Ms: "Miss",
    Mme: "Mrs", Lady: "Rare", Countess: "Rare", "the Countess": "Rare", Dona: "Rare",
    Don: "Rare", Sir: "Rare", Jonkheer: "Rare", Capt: "Rare", Col: "Rare",
    Major: "Rare", Dr: "Rare", Rev: "Rare",
  };
  const TITLES = ["Master", "Miss", "Mr", "Mrs", "Rare"];
  const DECKS = ["A", "B", "C", "D", "E", "F", "G", "U"];

  const blank = (v) => v === null || v === undefined || v === "" ||
    (typeof v === "number" && Number.isNaN(v));
  const num = (v) => (blank(v) ? null : Number(v));

  function extractTitle(name) {
    if (blank(name)) return null;
    const m = /,\s*([^.]+)\./.exec(String(name));
    if (!m) return null;
    return TITLE_MAP[m[1].trim()] || "Rare";
  }

  function inferTitle(sex, age, sibsp) {
    const young = age !== null && age < 13;
    if (sex === "male") return young ? "Master" : "Mr";
    if (young || (age !== null && age < 18)) return "Miss";
    return sibsp !== null && sibsp > 0 ? "Mrs" : "Miss";
  }

  function deckOf(cabin) {
    if (blank(cabin)) return "U";
    const letter = String(cabin).trim().slice(0, 1).toUpperCase();
    return DECKS.includes(letter) ? letter : "U";
  }

  /** Raw passenger -> engineered features (same names as the Python transformer). */
  function features(p, m) {
    const pclass = Number(p.Pclass);
    const sex = String(p.Sex).toLowerCase();
    const rawAge = num(p.Age);
    const sibsp = num(p.SibSp) ?? 0;
    const parch = num(p.Parch) ?? 0;
    const title = (!blank(p.Title) && TITLES.includes(p.Title))
      ? p.Title
      : (extractTitle(p.Name) || inferTitle(sex, rawAge, sibsp));
    const age = rawAge ?? m.age_by_title[title];
    const fare = num(p.Fare) ?? m.fare_by_class[String(pclass)];
    const family = sibsp + parch + 1;
    return {
      Pclass: pclass, Age: age, LogFare: Math.log1p(fare), SibSp: sibsp, Parch: parch,
      FamilySize: family, IsAlone: family === 1 ? 1 : 0, HasCabin: blank(p.Cabin) ? 0 : 1,
      Sex: sex, Title: title,
      Embarked: ["C", "Q", "S"].includes(p.Embarked) ? p.Embarked : "S",
      Deck: deckOf(p.Cabin),
    };
  }

  function vector(f, m) {
    const x = m.numeric.map((name, i) => (f[name] - m.mean[i]) / m.scale[i]);
    for (const col of m.categorical) {
      for (const cat of m.categories[col]) x.push(f[col] === cat ? 1 : 0);
    }
    return x;
  }

  // scikit-learn trees compare float32 inputs, so round to float32 first.
  function leaf(tree, x) {
    let node = 0;
    while (tree.l[node] !== -1) {
      node = Math.fround(x[tree.f[node]]) <= tree.t[node] ? tree.l[node] : tree.r[node];
    }
    return tree.v[node];
  }

  const sigmoid = (z) => 1 / (1 + Math.exp(-z));

  /** Probability of survival for one raw passenger object. */
  function predict(p, m) {
    const x = vector(features(p, m), m);
    const model = m.model;
    if (model.type === "logistic") {
      return sigmoid(x.reduce((s, v, i) => s + v * model.coef[i], model.intercept));
    }
    if (model.type === "forest") {
      return model.trees.reduce((s, t) => s + leaf(t, x), 0) / model.trees.length;
    }
    if (model.type === "gbm") {
      return sigmoid(model.trees.reduce((s, t) => s + model.learning_rate * leaf(t, x), model.init));
    }
    throw new Error("Unknown model type " + model.type);
  }

  return { predict, features, extractTitle, inferTitle, deckOf, TITLES, DECKS };
});
