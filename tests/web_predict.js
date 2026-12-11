// Reads passengers (JSON array) from argv[2], prints probabilities as JSON.
const fs = require("fs");
const path = require("path");
const TitanicModel = require(path.join(__dirname, "..", "web", "js", "model.js"));
const model = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "web", "data", "model.json"), "utf8"));
const rows = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
process.stdout.write(JSON.stringify(rows.map((r) => TitanicModel.predict(r, model))));
