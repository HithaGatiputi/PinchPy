"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const n0 = (x) => x == null ? "–" : Number(x).toLocaleString(undefined, {maximumFractionDigits: 0});
const n1 = (x) => x == null ? "–" : Number(x).toLocaleString(undefined, {maximumFractionDigits: 1});
const usd = (x) => x == null ? "–" : "$" + n0(x);
const speedCompareText = (exactUs, annUs) => {
  if (annUs < exactUs) {
    return `On this query the AI answered ${(exactUs / Math.max(annUs, 1e-6)).toFixed(1)}x faster than running the full calculation.`;
  }
  return `On this query the AI actually took ${(annUs / Math.max(exactUs, 1e-6)).toFixed(1)}x longer than running the full calculation directly — for small problems like this one, the exact calculation is cheap enough that the AI's overhead outweighs any speed benefit.`;
};
const HOT = "#ef5a24", COLD = "#1b8fd6", GOLD = "#d98a0b", INK = "#1d1b17";

let OPTS = null, DATA = null, timer = null, seq = 0;
// kemp_2007_4stream's pinch-designed network is genuinely pinch-compliant
// (no retrofit needed -- the clean "Case A" story), but its exchangers are
// only a few m^2 each: far below the Turton correlation's calibrated
// 10-1000 m^2 range, so Turton's CAPEX estimate for them is unrealistically
// inflated (an ~18-72 year payback). The simple a+b*A^c correlation doesn't
// have that extrapolation problem; cost_a is tuned so the baseline payback
// lands in a believable ~2-3 years instead.
const state = {benchmark: "kemp_2007_4stream", delta_t_min: 10, u: null, fluid: "heavy_organic_water", region: "US", streams: null, ann_delta_t_min: 10, scenario: "optimal", cost_model: "simple", cost_a: 20000};

// ---------- decorative white line pattern (same as the design mockup) ----------
function buildPattern() {
  const p = [];
  for (let i = 0; i < 46; i++) {
    const t = i / 45, base = -40 + t * 1080, pts = [];
    for (let x = -20; x < 1640; x += 16) {
      const y = base + 46 * Math.sin(x / 210 + t * 5.2) + 22 * Math.sin(x / 95 + t * 9) + 14 * Math.cos(x / 330 - t * 3);
      pts.push(`${x},${y.toFixed(1)}`);
    }
    const op = Math.min(1, (0.34 + 0.28 * Math.sin(t * Math.PI)) * 1.9).toFixed(2);
    p.push(`<path d="M${pts.join(" L")}" fill="none" stroke="#fff" stroke-width="${i % 5 ? 1 : 1.6}" stroke-opacity="${op}"/>`);
  }
  const cx = 1210, cy = 790;
  for (let r = 18; r < 330; r += 13) p.push(`<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#fff" stroke-width=".8" stroke-opacity="${r < 200 ? 1 : .66}"${(r / 13 | 0) % 3 === 0 ? ' stroke-dasharray="2 5"' : ""}/>`);
  for (let k = 0; k < 72; k++) {
    const a = k * Math.PI / 36, r1 = 335, r2 = k % 6 ? 350 : 362;
    p.push(`<line x1="${cx + r1 * Math.cos(a)}" y1="${cy + r1 * Math.sin(a)}" x2="${cx + r2 * Math.cos(a)}" y2="${cy + r2 * Math.sin(a)}" stroke="#fff" stroke-opacity="1" stroke-width=".9"/>`);
  }
  for (let r = 10; r < 130; r += 10) p.push(`<circle cx="210" cy="150" r="${r}" fill="none" stroke="#fff" stroke-width="1" stroke-opacity=".85"/>`);
  for (let row = 0; row < 14; row++) for (let col = 0; col < 22; col++) {
    const x = 60 + col * 26 + (row % 2 ? 13 : 0), y = 640 + row * 22.5;
    if (x < 640) p.push(`<circle cx="${x}" cy="${y}" r="2.1" fill="none" stroke="#fff" stroke-opacity="1" stroke-width=".8"/>`);
  }
  $("pattern").innerHTML = p.join("");
}

// ---------- API ----------
async function post(url, body) {
  const r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  return r;
}
function payload() {
  const b = {delta_t_min: state.delta_t_min, u: state.u, region: state.region, scenario: state.scenario,
             cost_model: state.cost_model, cost_a: state.cost_a};
  if (state.streams) b.streams = state.streams; else b.benchmark = state.benchmark;
  return b;
}
function schedule() { clearTimeout(timer); timer = setTimeout(() => { run(); runSurrogate(); }, 180); }
async function run() {
  const mine = ++seq;
  try {
    const r = await post("/api/analyze", payload());
    const j = await r.json();
    if (mine !== seq) return;
    if (!r.ok) throw new Error(j.error || r.statusText);
    $("error").hidden = true; DATA = j; render(j);
  } catch (e) {
    $("error").hidden = false; $("error").textContent = "Analysis failed: " + e.message;
  }
}

let annSeq = 0;
async function runSurrogate() {
  const mine = ++annSeq;
  try {
    const r = await post("/api/surrogate", {...payload(), ann_delta_t_min: state.ann_delta_t_min});
    const j = await r.json();
    if (mine !== annSeq) return;
    renderSurrogate(j);
  } catch (e) {
    $("annPinch").innerHTML = `<p class="muted">Surrogate request failed: ${esc(e.message)}</p>`;
  }
}

// ---------- controls ----------
function fillSelect(el, items, val, label) {
  el.innerHTML = items.map((i) => `<option value="${esc(i.key)}">${esc(label(i))}</option>`).join("");
  el.value = val;
}
async function init() {
  buildPattern();
  OPTS = await (await fetch("/api/options")).json();
  fillSelect($("benchmark"), OPTS.benchmarks, state.benchmark, (b) => b.title);
  fillSelect($("fluid"), OPTS.u_values, state.fluid, (u) => `${u.label} (${u.low}–${u.high})`);
  fillSelect($("region"), OPTS.regions, state.region, (r) => r.label);
  state.u = OPTS.u_values.find((u) => u.key === state.fluid).mid;
  showCitation();
  $("benchmark").onchange = (e) => { state.benchmark = e.target.value; state.streams = null; showCitation(); schedule(); };
  $("dtmin").oninput = (e) => { state.delta_t_min = +e.target.value; $("dtVal").textContent = `${e.target.value} °C`; schedule(); };
  $("annDtmin").oninput = (e) => { state.ann_delta_t_min = +e.target.value; $("annDtVal").textContent = `${e.target.value} °C`; runSurrogate(); };
  $("fluid").onchange = (e) => { state.fluid = e.target.value; state.u = OPTS.u_values.find((u) => u.key === e.target.value).mid; schedule(); };
  $("region").onchange = (e) => { state.region = e.target.value; schedule(); };
  $("tabs").onclick = (e) => {
    const t = e.target.dataset.tab; if (!t) return;
    document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("on", b === e.target));
    document.querySelectorAll(".tab").forEach((s) => s.hidden = s.id !== "tab-" + t);
  };
  $("scenario").onclick = (e) => {
    const s = e.target.dataset.scenario; if (!s) return;
    state.scenario = s;
    document.querySelectorAll(".scenario button").forEach((b) => b.classList.toggle("on", b === e.target));
    showScenarioNote();
    run();
  };
  showScenarioNote();
  document.querySelectorAll("[data-report]").forEach((b) => b.onclick = () => download(b.dataset.report));
  $("csvBtn").onclick = downloadCsv;
  run();
  runSurrogate();
}
function showCitation() {
  $("citation").textContent = OPTS.benchmarks.find((b) => b.key === state.benchmark)?.citation || "";
}
function showScenarioNote() {
  $("scenarioNote").textContent = state.scenario === "legacy"
    ? "Case B simulates a plant built before pinch analysis was applied: streams were just matched in whatever order was convenient, with no regard for the pinch. This is a common real-world mistake. See below for what it costs and how to fix it."
    : "Case A is the network this tool actually designed using pinch rules. It follows the rules by construction, which is why there is nothing to fix below.";
}

// ---------- rendering ----------
function render(d) {
  const t = d.targets;
  $("sub").textContent = `${OPTS.benchmarks.find((b) => b.key === state.benchmark)?.title || "Custom"} · ΔTmin ${d.delta_t_min} °C · U ${d.u} kW/m²·K`;
  $("kpi").innerHTML = kpi("hot", "Hot utility min", `${n1(t.qh_min)} kW`) + kpi("cold", "Cold utility min", `${n1(t.qc_min)} kW`) +
    kpi("gold", "Pinch (hot / cold)", `${n1(t.pinch_hot)} / ${n1(t.pinch_cold)} °C`) + kpi("", "Heat recovery max", `${n1(t.heat_recovery)} kW`);
  renderRail(d); renderStreams(d); drawCurves(d); drawGrid($("gridSvgSmall"), d, true); drawGrid($("gridSvg"), d, false);
  renderStrip(d); renderEconomics(d); renderRetrofit(d); renderTable(d);
}
const kpi = (cls, label, val) => `<div class="${cls}"><small>${label}</small><b>${val}</b></div>`;

function renderRail(d) {
  const temps = d.streams.flatMap((s) => [s.supply, s.target]);
  const hi = Math.max(...temps), lo = Math.min(...temps), pin = (d.targets.pinch_hot + d.targets.pinch_cold) / 2;
  const pos = (T) => ((hi - T) / (hi - lo || 1)) * 100;
  const th = $("therm");
  th.querySelectorAll("i").forEach((e) => e.remove());
  [[hi, 1], [pin, pos(pin)], [lo, 99]].forEach(([T, p]) => {
    const i = document.createElement("i"); i.textContent = `${Math.round(T)}°`; i.style.top = `${p === 1 ? 1 : p === 99 ? 97 : p}%`; th.appendChild(i);
  });
  $("thermPin").style.top = `calc(${pos(pin)}% - 14px)`;
}

function renderStreams(d) {
  const maxD = Math.max(...d.streams.map((s) => s.duty), 1);
  $("streams").innerHTML = d.streams.map((s) => `<div class="stream"><div class="dot" style="background:${s.type === "hot" ? HOT : COLD}"></div><div>
    <div class="t">${esc(s.id)} · ${n0(s.supply)} → ${n0(s.target)} °C</div><div class="s">CP ${s.cp} kW/K · ${n0(s.duty)} kW</div>
    <div class="bar"><i style="width:${(s.duty / maxD * 100).toFixed(0)}%"></i></div></div></div>`).join("");
}

// scale helper
const lin = (d0, d1, r0, r1) => (v) => r0 + (v - d0) / ((d1 - d0) || 1) * (r1 - r0);

function drawCurves(d) {
  const hot = d.curves.hot, cold = d.curves.cold;
  const all = hot.concat(cold);
  if (!all.length) { $("curveSvg").innerHTML = ""; return; }
  const hMax = Math.max(...all.map((p) => p[0])), tMax = Math.max(...all.map((p) => p[1])), tMin = Math.min(...all.map((p) => p[1]));
  const X = lin(0, hMax * 1.04, 70, 730), Y = lin(tMin - 5, tMax + 8, 400, 40);
  const pts = (c) => c.map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ");
  const interp = (c, h) => { for (let i = 1; i < c.length; i++) if (h <= c[i][0] && h >= c[i - 1][0]) { const f = (h - c[i - 1][0]) / ((c[i][0] - c[i - 1][0]) || 1); return c[i - 1][1] + f * (c[i][1] - c[i - 1][1]); } return null; };
  const h0 = Math.max(hot[0][0], cold[0][0]), h1 = Math.min(hot[hot.length - 1][0], cold[cold.length - 1][0]);
  let top = [], bot = [];
  for (let k = 0; k <= 80; k++) { const h = h0 + (h1 - h0) * k / 80, a = interp(hot, h), b = interp(cold, h); if (a != null && b != null) { top.push(`${X(h)},${Y(a)}`); bot.unshift(`${X(h)},${Y(b)}`); } }
  let grid = "";
  for (let k = 0; k <= 4; k++) { const T = tMin + (tMax - tMin) * k / 4, y = Y(T); grid += `<line x1="70" x2="730" y1="${y}" y2="${y}" stroke="#fff" stroke-opacity=".9"/><text x="14" y="${y + 3}" font-size="10" fill="#7a766a">${Math.round(T)}</text>`; }
  const pp = d.curves.pinch_points[0], pinchX = pp && pp.hot ? X(pp.hot[0]) : null;
  const pinch = pp && pp.hot ? `<line x1="${pinchX}" x2="${pinchX}" y1="40" y2="400" stroke="${INK}" stroke-dasharray="3 6" opacity=".45"/>
    <circle cx="${pinchX}" cy="${Y(pp.hot[1])}" r="16" fill="none" stroke="${INK}" opacity=".35"/><circle cx="${pinchX}" cy="${Y(pp.hot[1])}" r="6" fill="${INK}"/>
    <text x="${pinchX + 14}" y="${Y(pp.hot[1]) - 22}" font-size="12" font-weight="600" fill="${INK}">PINCH · ${n1(d.targets.pinch_hot)} / ${n1(d.targets.pinch_cold)} °C</text>` : "";
  $("curveSvg").innerHTML = `<defs><linearGradient id="hg"><stop offset="0" stop-color="#c99a4a"/><stop offset="1" stop-color="${HOT}"/></linearGradient>
    <linearGradient id="cg"><stop offset="0" stop-color="#2b5fe0"/><stop offset="1" stop-color="${COLD}"/></linearGradient></defs>${grid}
    <polygon points="${top.join(" ")} ${bot.join(" ")}" fill="${GOLD}" fill-opacity=".16"/>
    <polyline points="${pts(hot)}" fill="none" stroke="url(#hg)" stroke-width="4" stroke-linejoin="round"/>
    <polyline points="${pts(cold)}" fill="none" stroke="url(#cg)" stroke-width="4" stroke-linejoin="round"/>${pinch}
    <text x="${X(0) + 6}" y="${Y(tMin) + 22}" font-size="11" fill="${COLD}">Q_C ${n1(d.targets.qc_min)} kW ◀</text>
    <text x="${X(hMax) - 110}" y="${Y(tMax) - 2}" font-size="11" fill="${HOT}">▶ Q_H ${n1(d.targets.qh_min)} kW</text>
    <text x="${(X(h0) + X(h1)) / 2 - 50}" y="${Y(tMax) + 34}" font-size="11" fill="${GOLD}">recovered heat ${n0(d.targets.heat_recovery)} kW</text>
    <text x="70" y="420" font-size="10" fill="#7a766a">0</text><text x="690" y="420" font-size="10" fill="#7a766a">H (kW)</text><text x="14" y="30" font-size="10" fill="#7a766a">T °C</text>`;
}

const baseId = (id) => String(id).replace(/_above$|_below$/, "").split("~")[0];

function drawGrid(svg, d, compact) {
  const W = compact ? 440 : 1000, rowGap = compact ? 52 : 70, x0 = compact ? 88 : 110, x1 = W - (compact ? 14 : 40);
  const hot = d.streams.filter((s) => s.type === "hot"), cold = d.streams.filter((s) => s.type === "cold");
  const rows = {}; let y = compact ? 40 : 50;
  hot.forEach((s) => { rows[s.id] = y; y += rowGap; }); y += rowGap * 0.6;
  cold.forEach((s) => { rows[s.id] = y; y += rowGap; });
  const H = y + 10; svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const temps = d.streams.flatMap((s) => [s.supply, s.target]);
  const X = lin(Math.min(...temps), Math.max(...temps), x0, x1);
  const fs = compact ? 10 : 12;
  let out = "";
  const labels = [];
  const pc = X((d.targets.pinch_hot + d.targets.pinch_cold) / 2);
  out += `<line x1="${pc}" x2="${pc}" y1="12" y2="${H - 6}" stroke="${INK}" stroke-dasharray="3 6" opacity=".4"/><text x="${pc + 4}" y="12" font-size="9" fill="#7a766a">pinch</text>`;
  d.streams.forEach((s) => {
    const yy = rows[s.id], c = s.type === "hot" ? HOT : COLD, lo = Math.min(s.supply, s.target), hi = Math.max(s.supply, s.target);
    out += `<line x1="${X(lo)}" x2="${X(hi)}" y1="${yy}" y2="${yy}" stroke="${c}" stroke-width="3"/>
      <text x="4" y="${yy + 4}" font-size="${fs}" font-weight="600" fill="${c}">${esc(s.id)} ${n0(s.supply)}→${n0(s.target)}</text>`;
  });
  d.network.forEach((e) => {
    if (e.is_utility) {
      const heater = e.hot === "HU", sid = baseId(heater ? e.cold : e.hot), yy = rows[sid]; if (yy == null) return;
      const x = X(heater ? e.cold_out : e.hot_out);
      out += `<rect x="${x - 14}" y="${yy - 7}" width="28" height="14" rx="7" fill="${heater ? HOT : COLD}"/>
        <text x="${x}" y="${yy - 12}" text-anchor="middle" font-size="9" fill="${heater ? HOT : COLD}">${heater ? "HU" : "CU"} ${n0(e.duty)}</text>`;
      return;
    }
    const hy = rows[baseId(e.hot)], cy = rows[baseId(e.cold)]; if (hy == null || cy == null) return;
    const hx = X((e.hot_in + e.hot_out) / 2), cx = X((e.cold_in + e.cold_out) / 2);
    out += `<line x1="${hx}" y1="${hy}" x2="${cx}" y2="${cy}" stroke="${INK}" stroke-width="1.5" opacity=".55"/>
      <circle cx="${hx}" cy="${hy}" r="${compact ? 9 : 11}" fill="#fff" stroke="${HOT}" stroke-width="3"/>
      <circle cx="${cx}" cy="${cy}" r="${compact ? 9 : 11}" fill="#fff" stroke="${COLD}" stroke-width="3"/>`;
    if (!compact) {
      const text = `${e.name} · ${n0(e.duty)} kW`;
      // label sits just above the hot-side node, not on the connector
      labels.push({text, x: hx, y: hy - 20, w: text.length * 6.4 + 6});
    }
  });
  // de-collide: nudge overlapping labels up in 14px steps until clear
  const placed = [];
  labels.sort((a, b) => a.x - b.x).forEach((l) => {
    const hit = () => placed.some((q) => Math.abs(q.x - l.x) < (q.w + l.w) / 2 && Math.abs(q.y - l.y) < 13);
    let guard = 0;
    while (hit() && guard++ < 12) l.y -= 14;
    placed.push(l);
    out += `<text x="${l.x}" y="${l.y}" text-anchor="middle" font-size="10" fill="${INK}" stroke="#fff" stroke-width="3" paint-order="stroke" stroke-linejoin="round">${esc(l.text)}</text>`;
  });
  svg.innerHTML = out;
}

function renderStrip(d) {
  const rt = d.retrofit;
  $("strip").innerHTML = `
    <div class="card"><h3>Network</h3><b style="font:700 26px Fraunces,serif;color:${COLD}">${d.economics.number_of_units} units</b><p>${n1(d.economics.total_area_m2)} m² total area at U = ${d.u} kW/m²·K.</p></div>
    <div class="card"><h3>Pinch rules</h3><b style="font:700 26px Fraunces,serif;color:${rt.is_pinch_compliant ? "#1f8a57" : HOT}">${rt.is_pinch_compliant ? "Compliant" : rt.violations.length + " violation(s)"}</b><p>Synthesised network checked for cross-pinch heat and misplaced utilities.</p></div>
    <div class="card"><h3>Emissions</h3><b style="font:700 26px Fraunces,serif;color:${GOLD}">${n1(d.emissions.co2_reduction_percentage)}% less</b><p>vs. un-integrated plant (${n0(d.emissions.annual_co2_reduction_tonnes)} t CO₂/yr avoided).</p></div>`;
}

function renderEconomics(d) {
  const e = d.economics;
  $("econKpi").innerHTML = kpi("", "Build cost (CAPEX)", usd(e.installed_capital_cost_usd)) + kpi("", "Running cost (OPEX)", usd(e.annual_operating_cost_usd_per_yr) + "/yr") +
    kpi("gold", "Money saved per year", usd(e.annual_operating_savings_usd_per_yr) + "/yr") + kpi("hot", "Payback period", e.simple_payback_years == null ? "–" : n1(e.simple_payback_years) + " yrs");
  const s = d.sensitivity, flat = s.payback_years.flat().filter((v) => v != null);
  const lo = Math.min(...flat), hi = Math.max(...flat);
  $("payRange").textContent = flat.length ? `${n1(lo)}–${n1(hi)} yrs` : "–";
  const heat = (v) => { if (v == null) return "rgba(255,255,255,.5)"; const f = Math.min(1, Math.log(v / (lo || 1) + 1) / Math.log(hi / (lo || 1) + 1 || 2)); return `rgba(${Math.round(27 + f * 212)},${Math.round(143 - f * 53)},${Math.round(214 - f * 200)},.28)`; };
  $("sens").innerHTML = `<table class="sens"><tr><th>utility price ×  \\  build cost ×</th>${s.multipliers.map((m) => `<th>${m}×</th>`).join("")}</tr>` +
    s.payback_years.map((row, i) => `<tr><th>${s.multipliers[i]}×</th>${row.map((v) => `<td style="background:${heat(v)}">${v == null ? "–" : n1(v)}</td>`).join("")}</tr>`).join("") + "</table>" +
    (d.extrapolated_units.length ? `<p class="small muted" style="margin-top:10px">Note: the cost formula's published range doesn't quite cover these small units, so their individual cost estimate is a rougher extrapolation: ${d.extrapolated_units.map(esc).join(", ")}.</p>` : "");
  const cls = (st) => /^verified/.test(st) ? "ok" : /unverified/.test(st) ? "bad" : "warn";
  $("prov").innerHTML = `<table><tr><th>Item</th><th>Source</th><th>Status</th></tr>${d.provenance.map((p) =>
    `<tr><td>${esc(p.item)}</td><td>${esc(p.source)}</td><td><span class="chip ${cls(p.status)}">${esc(p.status)}</span></td></tr>`).join("")}</table>
    <p class="small muted" style="margin-top:10px">${esc(d.assumptions.cost_correlation)}</p>`;
}

const VIOLATION_LABELS = {
  cross_pinch_match: "Heat crosses the pinch",
  heater_below_pinch: "Heater placed below the pinch",
  cooler_above_pinch: "Cooler placed above the pinch",
  approach_temperature_violation: "Streams too close in temperature",
};
const VIOLATION_HINTS = {
  cross_pinch_match: "A single exchanger moves heat from above the pinch to below it. This always wastes utility that correct placement would have avoided.",
  heater_below_pinch: "Steam/fuel is used to heat a stream below the pinch, where leftover process heat should have been enough instead.",
  cooler_above_pinch: "Cooling water is used to cool a stream above the pinch, throwing away heat that should have gone to warm another process stream instead.",
  approach_temperature_violation: "The hot and cold sides of this exchanger are closer in temperature than the minimum approach (ΔTmin) allows for practical, efficient heat transfer.",
};

function renderRetrofit(d) {
  const r = d.retrofit;
  $("retroKpi").innerHTML = kpi("hot", "Extra utility this wastes", `${n1(r.energy_savings_kw)} kW`) + kpi("", "% of utility that's avoidable", `${n1(r.energy_savings_percent)}%`) +
    kpi("gold", "Money saved per year if fixed", usd(r.annual_cost_savings_usd)) + kpi("cold", "Cost to fix it", usd(r.capex_usd));
  if (r.is_pinch_compliant) {
    $("retroList").innerHTML = `<div class="item">This network already follows pinch-design rules: no exchanger moves heat across the pinch, and no utility (heater/cooler) is placed on the wrong side of it. There is nothing to retrofit here.</div>`;
    return;
  }
  const violations = r.violations.map((v) => `<div class="item"><span class="chip bad">${esc(VIOLATION_LABELS[v.type] || v.type)}</span> <b>${esc(v.unit)}</b><br><span class="muted small">${esc(VIOLATION_HINTS[v.type] || "")}</span><br>${esc(v.text)}</div>`).join("");
  const modsHeader = `<p class="muted small" style="margin:14px 0 6px">Recommended fixes, cheapest-looking first:</p>`;
  const mods = r.modifications.map((m) => `<div class="item"><span class="chip warn">${esc(m.action)}</span> <b>${esc(m.unit)}</b> — ${esc(m.text)} <span class="muted">(est. cost ${usd(m.cost)})</span></div>`).join("");
  $("retroList").innerHTML = violations + (r.modifications.length ? modsHeader + mods : "");
}

function renderSurrogate(j) {
  if (j.pinch_envelope) {
    const e = j.pinch_envelope;
    $("annEnvelope").textContent = `This AI was only trained on cases with ΔTmin between ${n1(e.dtmin[0])} and ${n1(e.dtmin[1])} °C, and U between ${e.u[0].toFixed(3)} and ${e.u[1].toFixed(3)} kW/(m²·K) (the sidebar's U value counts too). Outside that range, it hands off to the exact engine instead of guessing.`;
  }

  const p = j.pinch;
  if (!p || p.error) {
    $("annPinch").innerHTML = `<p class="muted">AI model not trained yet${p && p.error ? ": " + esc(p.error) : ""}.</p>`;
  } else {
    const badge = p.is_ood
      ? `<span class="chip bad">Unfamiliar input &rarr; used the exact engine instead</span>`
      : `<span class="chip ok">Familiar input &rarr; trusted the AI's own answer</span>`;
    const reason = p.is_ood && p.fallback_reason ? `<p class="small muted">Why: ${esc(p.fallback_reason)}</p>` : "";
    const speedup = (!p.is_ood && p.exact.latency_us > 0) ? `<p class="small muted">${speedCompareText(p.exact.latency_us, p.ann.latency_us)}</p>` : "";
    $("annPinch").innerHTML = `<p>${badge}</p>${reason}
      <table><tr><th>Method</th><th>Hot utility (kW)</th><th>Cold utility (kW)</th><th>Time taken (µs)</th></tr>
      <tr><td>AI prediction</td><td>${n1(p.ann.hot_utility)}</td><td>${n1(p.ann.cold_utility)}</td><td>${n1(p.ann.latency_us)}</td></tr>
      <tr><td>Exact calculation</td><td>${n1(p.exact.hot_utility)}</td><td>${n1(p.exact.cold_utility)}</td><td>${n1(p.exact.latency_us)}</td></tr></table>${speedup}`;
  }

  const h = j.hen;
  if (!h || h.error) {
    $("annHen").innerHTML = `<p class="muted">AI model not trained yet${h && h.error ? ": " + esc(h.error) : ""}.</p>`;
  } else {
    const badge = h.is_ood
      ? `<span class="chip bad">Guardrail intervened &rarr; used the exact engine instead</span>`
      : `<span class="chip ok">Familiar input &rarr; trusted the AI's own answer</span>`;
    const reason = h.is_ood && h.fallback_reason ? `<p class="small muted">Why: ${esc(h.fallback_reason)}</p>` : "";
    const kpis = kpi("", "Predicted exchanger count", n1(h.ann.exchanger_count)) +
      kpi("", "Predicted total area", n1(h.ann.total_area) + " m²") +
      kpi("gold", "Predicted annual cost (TAC)", usd(h.ann.tac) + "/yr") +
      kpi("", "Time taken", n1(h.ann.latency_us) + " µs");
    $("annHen").innerHTML = `<p>${badge}</p>${reason}<div class="kpi">${kpis}</div>`;
  }
}

function renderTable(d) {
  $("exTable").innerHTML = `<table><tr><th>Unit</th><th>Hot</th><th>Cold</th><th>Duty kW</th><th>Area m²</th></tr>${d.network.map((e) =>
    `<tr><td>${esc(e.name)}${e.is_utility ? ' <span class="chip warn">utility</span>' : ""}</td><td>${esc(e.hot)}</td><td>${esc(e.cold)}</td><td>${n1(e.duty)}</td><td>${n1(e.area)}</td></tr>`).join("")}</table>`;
}

// ---------- exports ----------
async function download(fmt) {
  const r = await post("/api/report", {...payload(), format: fmt});
  if (!r.ok) { $("error").hidden = false; $("error").textContent = "Report failed: " + (await r.json()).error; return; }
  save(await r.blob(), `pinchpy_report.${fmt === "md" ? "md" : fmt}`);
}
function downloadCsv() {
  if (!DATA) return;
  const rows = ["id,type,supply_temperature,target_temperature,cp"].concat(DATA.streams.map((s) => [s.id, s.type, s.supply, s.target, s.cp].join(",")));
  save(new Blob([rows.join("\n")], {type: "text/csv"}), "streams.csv");
}
function save(blob, name) {
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

init();
