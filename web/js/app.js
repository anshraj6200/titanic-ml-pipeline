/* Dashboard: loads the exported statistics, metrics and model, and draws the page. */
(function () {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const pct = (v, d = 0) => (v * 100).toFixed(d) + "%";
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const NS = "http://www.w3.org/2000/svg";

  function svg(width, height, label) {
    const el = document.createElementNS(NS, "svg");
    el.setAttribute("viewBox", `0 0 ${width} ${height}`);
    el.setAttribute("role", "img");
    el.setAttribute("aria-label", label);
    return el;
  }
  function add(parent, tag, attrs, text) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
    if (text !== undefined) el.textContent = text;
    parent.appendChild(el);
    return el;
  }
  // A bar with 4px rounded corners at the data end only, anchored to the baseline.
  function vbar(x, y, w, h) {
    const r = Math.min(4, w / 2, h);
    return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
  }
  function hbar(x, y, w, h) {
    const r = Math.min(4, h / 2, Math.abs(w));
    if (w <= 0) return `M${x},${y}H${x}V${y + h}H${x}Z`;
    return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`;
  }

  // ---------- tooltip ----------
  const tip = $("#tooltip");
  function showTip(evt, html) {
    tip.innerHTML = html;
    tip.hidden = false;
    const pad = 14;
    let x = evt.clientX + pad, y = evt.clientY + pad;
    const r = tip.getBoundingClientRect();
    if (x + r.width > window.innerWidth - 8) x = evt.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 8) y = evt.clientY - r.height - pad;
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  }
  const hideTip = () => { tip.hidden = true; };
  function hover(el, html, group) {
    el.addEventListener("mousemove", (e) => { showTip(e, html); group && group.classList.add("hover"); });
    el.addEventListener("mouseleave", () => { hideTip(); group && group.classList.remove("hover"); });
  }

  // ---------- charts ----------
  function rateChart(container, rows, overall, label) {
    const W = 680, H = 300, m = { t: 24, r: 16, b: 46, l: 40 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const el = svg(W, H, `${label}: survival rate by group`);
    const y = (v) => m.t + ih * (1 - v);
    for (const t of [0, 0.25, 0.5, 0.75, 1]) {
      add(el, "line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), class: "gridline" });
      add(el, "text", { x: m.l - 8, y: y(t) + 4, "text-anchor": "end" }, pct(t));
    }
    const step = iw / rows.length;
    const bw = Math.min(64, step * 0.62);
    rows.forEach((r, i) => {
      const cx = m.l + step * (i + 0.5);
      const g = add(el, "g");
      add(g, "path", { d: vbar(cx - bw / 2, y(r.rate), bw, ih * r.rate), class: "bar" });
      add(g, "text", { x: cx, y: y(r.rate) - 6, "text-anchor": "middle", class: "value-label" }, pct(r.rate));
      add(g, "text", { x: cx, y: H - m.b + 18, "text-anchor": "middle" }, r.group);
      add(g, "text", { x: cx, y: H - m.b + 34, "text-anchor": "middle", style: "font-size:11px" }, `n=${r.n}`);
      const hit = add(g, "rect", { x: cx - step / 2, y: m.t, width: step, height: ih, class: "hit" });
      hover(hit, `<strong>${esc(r.group)}</strong><br>${pct(r.rate, 1)} survived<br>${r.survived} of ${r.n} passengers`, g);
    });
    add(el, "line", { x1: m.l, x2: W - m.r, y1: y(0), y2: y(0), class: "axis" });
    add(el, "line", { x1: m.l, x2: W - m.r, y1: y(overall), y2: y(overall), class: "ref" });
    add(el, "text", { x: W - m.r, y: y(overall) - 6, "text-anchor": "end", class: "ref-label" }, `All passengers ${pct(overall)}`);
    container.replaceChildren(el);
  }

  function rateTable(rows) {
    return `<table><thead><tr><th>Group</th><th>Passengers</th><th>Survived</th><th>Rate</th></tr></thead><tbody>${
      rows.map((r) => `<tr><td>${esc(r.group)}</td><td>${r.n}</td><td>${r.survived}</td><td>${pct(r.rate, 1)}</td></tr>`).join("")
    }</tbody></table>`;
  }

  function heatmap(container, cells) {
    const css = getComputedStyle(document.documentElement);
    const ramp = [0, 1, 2, 3, 4].map((i) => css.getPropertyValue(`--seq-${i}`).trim());
    const dark = matchMedia("(prefers-color-scheme: dark)").matches;
    const W = 420, H = 200, m = { t: 26, l: 70 };
    const cw = (W - m.l) / 3, ch = (H - m.t) / 2, gap = 2;
    const el = svg(W, H, "Survival rate by sex and class");
    ["1st", "2nd", "3rd"].forEach((c, j) => add(el, "text", { x: m.l + cw * (j + 0.5), y: 16, "text-anchor": "middle" }, c + " class"));
    ["Female", "Male"].forEach((s, i) => {
      add(el, "text", { x: m.l - 10, y: m.t + ch * (i + 0.5) + 4, "text-anchor": "end" }, s);
      ["1st", "2nd", "3rd"].forEach((c, j) => {
        const cell = cells.find((d) => d.sex === s && d.class === c);
        const k = Math.min(4, Math.floor(cell.rate * 5));
        const strong = dark ? k <= 2 : k >= 3;
        const g = add(el, "g");
        const rect = add(g, "rect", { x: m.l + cw * j + gap / 2, y: m.t + ch * i + gap / 2, width: cw - gap, height: ch - gap, rx: 6, fill: ramp[k] });
        add(g, "text", { x: m.l + cw * (j + 0.5), y: m.t + ch * (i + 0.5) + 5, "text-anchor": "middle", class: "cell-label",
          style: `fill:${strong ? (dark ? "#efefef" : "#ffffff") : (dark ? "#191919" : "#191919")}` }, pct(cell.rate));
        hover(rect, `<strong>${s}, ${c} class</strong><br>${pct(cell.rate, 1)} survived<br>${cell.n} passengers`);
      });
    });
    container.replaceChildren(el);
  }

  function ageChart(container, h) {
    const W = 520, H = 240, m = { t: 12, r: 8, b: 32, l: 36 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const max = Math.max(...h.survived, ...h.died);
    const top = Math.ceil(max / 20) * 20;
    const el = svg(W, H, "Age distribution of survivors and non-survivors");
    const y = (v) => m.t + ih * (1 - v / top);
    for (let t = 0; t <= top; t += 20) {
      add(el, "line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), class: "gridline" });
      add(el, "text", { x: m.l - 6, y: y(t) + 4, "text-anchor": "end" }, t);
    }
    const n = h.survived.length, step = iw / n, bw = Math.max(3, (step - 4) / 2 - 1);
    for (let i = 0; i < n; i++) {
      const x0 = m.l + step * i + 2;
      const g = add(el, "g");
      add(g, "path", { d: vbar(x0, y(h.survived[i]), bw, ih - (y(h.survived[i]) - m.t)), class: "bar" });
      add(g, "path", { d: vbar(x0 + bw + 2, y(h.died[i]), bw, ih - (y(h.died[i]) - m.t)), class: "bar2" });
      if (i % 2 === 0) add(el, "text", { x: m.l + step * i, y: H - 12, "text-anchor": "middle" }, h.edges[i]);
      const hit = add(g, "rect", { x: m.l + step * i, y: m.t, width: step, height: ih, class: "hit" });
      const tot = h.survived[i] + h.died[i];
      hover(hit, `<strong>Age ${h.edges[i]}–${h.edges[i + 1] - 1}</strong><br>Survived: ${h.survived[i]}<br>Did not survive: ${h.died[i]}${tot ? `<br>${pct(h.survived[i] / tot)} survived` : ""}`, g);
    }
    add(el, "line", { x1: m.l, x2: W - m.r, y1: y(0), y2: y(0), class: "axis" });
    container.replaceChildren(el);
  }

  function rocChart(container, roc, auc) {
    const W = 320, H = 300, m = { t: 10, r: 10, b: 36, l: 40 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const x = (v) => m.l + iw * v, y = (v) => m.t + ih * (1 - v);
    const el = svg(W, H, `ROC curve, area under curve ${auc.toFixed(3)}`);
    for (const t of [0, 0.5, 1]) {
      add(el, "line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), class: "gridline" });
      add(el, "text", { x: m.l - 6, y: y(t) + 4, "text-anchor": "end" }, t);
      add(el, "text", { x: x(t), y: H - 18, "text-anchor": "middle" }, t);
    }
    add(el, "text", { x: m.l + iw / 2, y: H - 2, "text-anchor": "middle" }, "False positive rate");
    add(el, "line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), class: "diag" });
    add(el, "path", { d: roc.fpr.map((f, i) => `${i ? "L" : "M"}${x(f)},${y(roc.tpr[i])}`).join(""), class: "line" });
    add(el, "text", { x: x(0.55), y: y(0.2), class: "value-label" }, `AUC ${auc.toFixed(3)}`);
    const dot = add(el, "circle", { r: 5, class: "bar", visibility: "hidden", stroke: "var(--surface-1)", "stroke-width": 2 });
    const hit = add(el, "rect", { x: m.l, y: m.t, width: iw, height: ih, class: "hit" });
    hit.addEventListener("mousemove", (e) => {
      const b = el.getBoundingClientRect();
      const fx = ((e.clientX - b.left) / b.width * W - m.l) / iw;
      let best = 0;
      roc.fpr.forEach((f, i) => { if (Math.abs(f - fx) < Math.abs(roc.fpr[best] - fx)) best = i; });
      dot.setAttribute("cx", x(roc.fpr[best])); dot.setAttribute("cy", y(roc.tpr[best])); dot.setAttribute("visibility", "visible");
      showTip(e, `Catches ${pct(roc.tpr[best])} of survivors<br>at ${pct(roc.fpr[best])} false alarms`);
    });
    hit.addEventListener("mouseleave", () => { dot.setAttribute("visibility", "hidden"); hideTip(); });
    container.replaceChildren(el);
  }

  function importanceChart(container, rows) {
    const W = 340, rowH = 28, m = { t: 4, r: 40, l: 128 };
    const H = m.t + rowH * rows.length + 8;
    const max = Math.max(...rows.map((r) => r.mean), 0.01);
    const iw = W - m.l - m.r;
    const el = svg(W, H, "Permutation importance by input column");
    const zero = m.l;
    rows.forEach((r, i) => {
      const yy = m.t + rowH * i;
      const w = Math.max(0, r.mean) / max * iw;
      const g = add(el, "g");
      add(g, "text", { x: m.l - 8, y: yy + rowH / 2 + 4, "text-anchor": "end" }, r.feature);
      add(g, "path", { d: hbar(zero, yy + 6, w, rowH - 12), class: "bar" });
      add(g, "text", { x: zero + w + 6, y: yy + rowH / 2 + 4 }, (r.mean * 100).toFixed(1));
      const hit = add(g, "rect", { x: 0, y: yy, width: W, height: rowH, class: "hit" });
      hover(hit, `<strong>${esc(r.feature)}</strong><br>${(r.mean * 100).toFixed(2)} ± ${(r.std * 100).toFixed(2)} points of accuracy`, g);
    });
    add(el, "line", { x1: zero, x2: zero, y1: m.t, y2: H - 8, class: "axis" });
    container.replaceChildren(el);
  }

  // ---------- page sections ----------
  function tiles(eda, metrics) {
    const o = eda.overview;
    const items = [
      ["Passengers analysed", o.passengers.toLocaleString(), "Kaggle training set"],
      ["Survived", pct(o.survival_rate), `${o.survived} of ${o.passengers}`],
      ["Model accuracy", pct(metrics.holdout.accuracy, 1), `${metrics.selected_model}, hold-out set`],
      ["ROC AUC", metrics.holdout.roc_auc.toFixed(3), "1.0 is perfect, 0.5 is guessing"],
    ];
    $("#tiles").innerHTML = items.map(([l, v, s]) =>
      `<div class="tile"><div class="label">${l}</div><div class="value">${v}</div><div class="sub">${esc(s)}</div></div>`).join("");
  }

  function explore(eda) {
    const dims = Object.keys(eda.by);
    const host = $("#dims");
    let current = dims[0];
    const render = () => {
      const rows = eda.by[current];
      host.querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", b.dataset.dim === current));
      $("#rate-title").textContent = `Survival rate by ${current.toLowerCase()}`;
      rateChart($("#rate-chart"), rows, eda.overview.survival_rate, current);
      $("#rate-table").innerHTML = rateTable(rows);
      const best = rows.reduce((a, b) => (b.rate > a.rate ? b : a));
      const worst = rows.reduce((a, b) => (b.rate < a.rate ? b : a));
      $("#rate-note").textContent = `Highest: ${best.group} (${pct(best.rate)} of ${best.n}). Lowest: ${worst.group} (${pct(worst.rate)} of ${worst.n}).` +
        (current === "Deck" ? " U means no cabin was recorded, mostly 3rd-class passengers." : "") +
        (current === "Age band" ? ` Excludes ${eda.overview.missing.Age} passengers with no recorded age.` : "");
    };
    host.innerHTML = dims.map((d) => `<button role="tab" data-dim="${esc(d)}">${esc(d)}</button>`).join("");
    host.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { current = b.dataset.dim; render(); } });
    const toggle = $("#rate-table-toggle");
    toggle.addEventListener("click", () => {
      const show = toggle.getAttribute("aria-pressed") !== "true";
      toggle.setAttribute("aria-pressed", show);
      toggle.textContent = show ? "Show chart" : "Show table";
      $("#rate-table").hidden = !show;
      $("#rate-chart").hidden = show;
    });
    render();
    heatmap($("#heatmap"), eda.sex_class);
    ageChart($("#age-chart"), eda.age_hist);
    $("#age-note").textContent = `5-year bins. ${eda.overview.missing.Age} passengers have no recorded age and are not shown. Children under 10 are the only ages where survivors outnumber the rest.`;

    const by = (k, g) => eda.by[k].find((r) => r.group === g);
    const f = by("Sex", "Female"), mm = by("Sex", "Male");
    const c1 = by("Class", "1st"), c3 = by("Class", "3rd");
    const fem3 = eda.sex_class.find((d) => d.sex === "Female" && d.class === "3rd");
    const fem1 = eda.sex_class.find((d) => d.sex === "Female" && d.class === "1st");
    const man2 = eda.sex_class.find((d) => d.sex === "Male" && d.class === "2nd");
    const master = by("Title", "Master"), mr = by("Title", "Mr");
    const alone = by("Family size", "Alone"), mid = by("Family size", "2-4"), big = by("Family size", "5+");
    const fq = eda.by["Fare quartile"];
    $("#insights").innerHTML = [
      `<strong>Sex mattered most.</strong> ${pct(f.rate)} of women survived against ${pct(mm.rate)} of men: “women and children first” was largely followed.`,
      `<strong>Class came next.</strong> ${pct(c1.rate)} of 1st-class passengers survived, ${pct(c3.rate)} in 3rd. Almost every 1st-class woman lived (${pct(fem1.rate)}); in 3rd class it was a coin toss (${pct(fem3.rate)}).`,
      `<strong>Boys were saved, men were not.</strong> Passengers titled “Master” (boys) survived at ${pct(master.rate)}; adult men (“Mr”) at ${pct(mr.rate)}. Only ${pct(man2.rate)} of 2nd-class men survived.`,
      `<strong>Small families did best.</strong> ${pct(mid.rate)} of people travelling in groups of 2–4 survived, versus ${pct(alone.rate)} alone and ${pct(big.rate)} in families of 5 or more.`,
      `<strong>Money bought safety.</strong> Survival rises with every fare quartile, from ${pct(fq[0].rate)} to ${pct(fq[3].rate)}, because fare tracks class and cabin location.`,
    ].map((t) => `<li>${t}</li>`).join("");
  }

  function modelSection(metrics) {
    const h = metrics.holdout;
    $("#model-lede").textContent = `${metrics.n_total} labelled passengers were split 80/20 (stratified). Five model families were tuned and compared by cross-validation on the 80%. ` +
      `The served model is ${metrics.selected_model}, the best of the models that can be exported to run in the browser; on the untouched 20% it scored ${pct(h.accuracy, 1)} accuracy and ${h.roc_auc.toFixed(3)} ROC AUC.`;
    const rows = metrics.comparison.map((r) => {
      const sel = r.model === metrics.selected_model;
      return `<tr class="${sel ? "selected" : ""}"><td>${esc(r.model)}${sel ? '<span class="pill">served</span>' : ""}</td>` +
        `<td>${pct(r.cv_accuracy, 1)} ± ${(r.cv_std * 100).toFixed(1)}</td><td>${pct(r.test.accuracy, 1)}</td>` +
        `<td>${r.test.roc_auc.toFixed(3)}</td><td>${r.test.f1.toFixed(3)}</td><td>${pct(r.test.precision, 1)}</td><td>${pct(r.test.recall, 1)}</td></tr>`;
    }).join("");
    $("#comparison").innerHTML = `<table><thead><tr><th>Model</th><th>CV accuracy</th><th>Hold-out accuracy</th><th>ROC AUC</th><th>F1</th><th>Precision</th><th>Recall</th></tr></thead><tbody>${rows}</tbody></table>`;
    rocChart($("#roc"), h.roc_curve, h.roc_auc);
    $("#roc-note").textContent = "Each point trades survivors caught against false alarms as the decision threshold moves. The dashed diagonal is random guessing.";
    const c = h.confusion_matrix;
    const cell = (v, lbl, good) => `<div class="cell" style="background:${good ? "var(--seq-1)" : "var(--grid)"};color:${good ? "var(--on-seq-1)" : "var(--text-primary)"}"><strong>${v}</strong>${lbl}</div>`;
    $("#confusion").innerHTML = `<div class="confusion">
      <div></div><div class="hdr">Predicted: died</div><div class="hdr">Predicted: survived</div>
      <div class="rowhdr">Actually died</div>${cell(c.tn, "correct", true)}${cell(c.fp, "false alarm", false)}
      <div class="rowhdr">Actually survived</div>${cell(c.fn, "missed", false)}${cell(c.tp, "correct", true)}</div>`;
    importanceChart($("#importance"), metrics.permutation_importance);
    $("#version").textContent = `model v${metrics.version}`;
  }

  function predictor(model, eda) {
    const form = $("#predict-form");
    const presets = {
      "first-woman": { Pclass: 1, Sex: "female", Title: "", Age: 35, SibSp: 1, Parch: 0, Fare: 90, Embarked: "C", Cabin: "C" },
      "third-man": { Pclass: 3, Sex: "male", Title: "", Age: 25, SibSp: 0, Parch: 0, Fare: 8, Embarked: "S", Cabin: "" },
      boy: { Pclass: 2, Sex: "male", Title: "Master", Age: 6, SibSp: 1, Parch: 1, Fare: 26, Embarked: "S", Cabin: "" },
      "big-family": { Pclass: 3, Sex: "female", Title: "Mrs", Age: 40, SibSp: 1, Parch: 5, Fare: 31, Embarked: "S", Cabin: "" },
    };
    const base = eda.overview.survival_rate;
    $("#meter-base").style.left = pct(base, 2);
    $("#base-label").textContent = `average ${pct(base)}`;
    $("#model-name").textContent = `Model: ${model.name}, running in your browser.`;

    function update() {
      const d = Object.fromEntries(new FormData(form));
      const p = {
        Pclass: Number(d.Pclass), Sex: d.Sex, Title: d.Title || null,
        Age: d.Age === "" ? null : Number(d.Age), SibSp: Number(d.SibSp || 0), Parch: Number(d.Parch || 0),
        Fare: d.Fare === "" ? null : Number(d.Fare), Embarked: d.Embarked, Cabin: d.Cabin || null,
      };
      const prob = TitanicModel.predict(p, model);
      $("#prob").textContent = pct(prob);
      $("#meter-fill").style.width = pct(prob, 2);
      const ratio = prob / base;
      const verdict = prob >= 0.8 ? "Very likely to survive."
        : prob >= 0.5 ? "More likely than not to survive."
          : prob > 0.2 ? "More likely than not to die." : "Very unlikely to survive.";
      const vsAverage = ratio >= 1.05 ? `${ratio.toFixed(1)}× the average passenger's chance.`
        : ratio > 0.95 ? "About the average passenger's chance."
          : `Below the average passenger's chance of ${pct(base)}.`;
      $("#verdict").textContent = `${verdict} ${vsAverage}`;
      const cls = ["1st", "2nd", "3rd"][p.Pclass - 1];
      const sx = p.Sex === "female" ? "Female" : "Male";
      const peer = eda.sex_class.find((c) => c.sex === sx && c.class === cls);
      $("#similar").textContent = `In the data, ${pct(peer.rate)} of ${peer.n} ${sx.toLowerCase()} ${cls}-class passengers survived.`;
    }
    form.addEventListener("input", update);
    form.addEventListener("submit", (e) => e.preventDefault());
    form.querySelector(".presets").addEventListener("click", (e) => {
      const key = e.target.dataset && e.target.dataset.preset;
      if (!key) return;
      for (const [k, v] of Object.entries(presets[key])) form.elements[k].value = v;
      update();
    });
    form.elements.Sex.addEventListener("change", () => {
      const t = form.elements.Title.value;
      const male = form.elements.Sex.value === "male";
      if ((male && (t === "Mrs" || t === "Miss")) || (!male && (t === "Mr" || t === "Master"))) form.elements.Title.value = "";
      update();
    });
    update();
  }

  async function main() {
    try {
      const [eda, metrics, model] = await Promise.all(
        ["data/eda.json", "data/metrics.json", "data/model.json"].map((u) => fetch(u).then((r) => {
          if (!r.ok) throw new Error(`${u}: ${r.status}`);
          return r.json();
        })));
      tiles(eda, metrics);
      explore(eda);
      predictor(model, eda);
      modelSection(metrics);
    } catch (err) {
      $("#tiles").innerHTML = `<div class="tile">Could not load data (${esc(err.message)}). Serve this folder over HTTP, e.g. <code>python -m http.server</code>.</div>`;
      console.error(err);
    }
  }
  main();
})();
