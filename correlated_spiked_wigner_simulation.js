#!/usr/bin/env node
"use strict";

// Self-contained finite-sample simulation for the correlated spiked Wigner model.
// No external packages are needed.

const fs = require("fs");
const path = require("path");

function parseArgs() {
  const args = {
    n: 220,
    ell: 24,
    probes: 12,
    trials: 120,
    rho: 0.99,
    grid: "0.65,0.70,0.75,0.80,0.85,0.90,0.95",
    seed: 20260603,
    outdir: path.join(__dirname, "simulation_results")
  };
  for (let i = 2; i < process.argv.length; i++) {
    const [k, v] = process.argv[i].split("=");
    if (!k.startsWith("--")) continue;
    const key = k.slice(2);
    if (!(key in args)) continue;
    args[key] = ["grid", "outdir"].includes(key) ? v : Number(v);
  }
  args.grid = String(args.grid).split(",").map(Number);
  return args;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function rand() {
    a += 0x6D2B79F5;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeNormal(rand) {
  let spare = null;
  return function normal() {
    if (spare !== null) {
      const z = spare;
      spare = null;
      return z;
    }
    let u = 0, v = 0;
    while (u <= Number.MIN_VALUE) u = rand();
    v = rand();
    const r = Math.sqrt(-2 * Math.log(u));
    const theta = 2 * Math.PI * v;
    spare = r * Math.sin(theta);
    return r * Math.cos(theta);
  };
}

function zeros(n) {
  return new Float64Array(n * n);
}

function matVec(A, x, out, n) {
  for (let i = 0; i < n; i++) {
    let s = 0;
    const row = i * n;
    for (let j = 0; j < n; j++) s += A[row + j] * x[j];
    out[i] = s;
  }
}

function dot(x, y) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * y[i];
  return s;
}

function norm(x) {
  return Math.sqrt(dot(x, x));
}

function quantile(values, q) {
  const a = [...values].sort((x, y) => x - y);
  const idx = Math.min(a.length - 1, Math.max(0, Math.ceil(q * a.length) - 1));
  return a[idx];
}

function auc(nullScores, altScores) {
  let wins = 0;
  for (const a of altScores) {
    for (const b of nullScores) {
      if (a > b) wins += 1;
      else if (a === b) wins += 0.5;
    }
  }
  return wins / (nullScores.length * altScores.length);
}

function sampleCorrelatedRademacher(n, rho, rand) {
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  const sameProb = (1 + rho) / 2;
  for (let i = 0; i < n; i++) {
    x[i] = rand() < 0.5 ? -1 : 1;
    y[i] = rand() < sameProb ? x[i] : -x[i];
  }
  return [x, y];
}

function sampleWignerPair(n, lambda, mu, rho, planted, rand, normal) {
  const X = zeros(n);
  const Y = zeros(n);
  let x = null, y = null;
  if (planted) [x, y] = sampleCorrelatedRademacher(n, rho, rand);
  const scaleX = planted ? lambda / Math.sqrt(n) : 0;
  const scaleY = planted ? mu / Math.sqrt(n) : 0;
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      const sd = i === j ? Math.SQRT2 : 1;
      const wx = sd * normal();
      const wy = sd * normal();
      const sx = planted ? scaleX * x[i] * x[j] : 0;
      const sy = planted ? scaleY * y[i] * y[j] : 0;
      X[i * n + j] = X[j * n + i] = wx + sx;
      Y[i * n + j] = Y[j * n + i] = wy + sy;
    }
  }
  // The decorated-cycle statistic counts graph edges, so self-loops are omitted.
  for (let i = 0; i < n; i++) {
    X[i * n + i] = 0;
    Y[i * n + i] = 0;
  }
  return [X, Y];
}

function blockMatVec(X, Y, vec, out, tmp0, tmp1, n, lambda, mu, rho) {
  // State 0 means the current edge uses X; state 1 means it uses Y.
  // B_{state a -> state b} has transition weight 1 if a=b and rho otherwise.
  for (let i = 0; i < n; i++) {
    tmp0[i] = vec[i] + rho * vec[n + i];
    tmp1[i] = rho * vec[i] + vec[n + i];
  }
  matVec(X, tmp0, out, n);
  matVec(Y, tmp1, out.subarray(n, 2 * n), n);
  for (let i = 0; i < n; i++) {
    out[i] *= lambda;
    out[n + i] *= mu;
  }
}

function decoratedTraceScore(X, Y, n, lambda, mu, rho, ell, probes, rand) {
  const m = 2 * n;
  const z = new Float64Array(m);
  let v = new Float64Array(m);
  let out = new Float64Array(m);
  const tmp0 = new Float64Array(n);
  const tmp1 = new Float64Array(n);
  let total = 0;
  for (let r = 0; r < probes; r++) {
    for (let i = 0; i < m; i++) z[i] = rand() < 0.5 ? -1 : 1;
    v.set(z);
    for (let k = 0; k < ell; k++) {
      blockMatVec(X, Y, v, out, tmp0, tmp1, n, lambda, mu, rho);
      const swap = v;
      v = out;
      out = swap;
    }
    total += dot(z, v);
  }
  return total / probes / Math.pow(n, ell / 2);
}

function largestEigenScaled(A, n, rand, iters = 35) {
  // Power iteration on A + shift I, then subtract the shift.  This targets the
  // largest algebraic eigenvalue rather than the eigenvalue of largest magnitude.
  const shift = 3 * Math.sqrt(n);
  let v = new Float64Array(n);
  let out = new Float64Array(n);
  for (let i = 0; i < n; i++) v[i] = rand() < 0.5 ? -1 : 1;
  let nv = norm(v);
  for (let i = 0; i < n; i++) v[i] /= nv;
  for (let t = 0; t < iters; t++) {
    matVec(A, v, out, n);
    for (let i = 0; i < n; i++) out[i] += shift * v[i];
    nv = norm(out) || 1;
    for (let i = 0; i < n; i++) v[i] = out[i] / nv;
  }
  matVec(A, v, out, n);
  for (let i = 0; i < n; i++) out[i] += shift * v[i];
  return (dot(v, out) - shift) / Math.sqrt(n);
}

function spectralScore(X, Y, n, rand) {
  return Math.max(largestEigenScaled(X, n, rand), largestEigenScaled(Y, n, rand));
}

function blockMatVecTranspose(X, Y, vec, out, tmp0, tmp1, n, lambda, mu, rho) {
  matVec(X, vec.subarray(0, n), tmp0, n);
  matVec(Y, vec.subarray(n, 2 * n), tmp1, n);
  for (let i = 0; i < n; i++) {
    out[i] = lambda * tmp0[i] + mu * rho * tmp1[i];
    out[n + i] = lambda * rho * tmp0[i] + mu * tmp1[i];
  }
}

function liftedSpectralScore(X, Y, n, lambda, mu, rho, rand, iters = 30) {
  // Operator norm of the two-state weighted lift B/sqrt(n).  This is a finite-n
  // walk-based proxy for the decorated-cycle statistic: powers of B enumerate
  // decorated walks with the same edge and transition weights.
  const m = 2 * n;
  let v = new Float64Array(m);
  let tmp = new Float64Array(m);
  let out = new Float64Array(m);
  const tmp0 = new Float64Array(n);
  const tmp1 = new Float64Array(n);
  for (let i = 0; i < m; i++) v[i] = rand() < 0.5 ? -1 : 1;
  let nv = norm(v);
  for (let i = 0; i < m; i++) v[i] /= nv;
  for (let t = 0; t < iters; t++) {
    blockMatVec(X, Y, v, tmp, tmp0, tmp1, n, lambda, mu, rho);
    blockMatVecTranspose(X, Y, tmp, out, tmp0, tmp1, n, lambda, mu, rho);
    nv = norm(out) || 1;
    for (let i = 0; i < m; i++) v[i] = out[i] / nv;
  }
  blockMatVec(X, Y, v, tmp, tmp0, tmp1, n, lambda, mu, rho);
  return norm(tmp) / Math.sqrt(n);
}

function crossScore(X, Y, n, rand, iters = 25) {
  // Power iteration for ||XY/n||_op, a simple PLS-like cross-covariance score.
  let v = new Float64Array(n);
  let t1 = new Float64Array(n);
  let t2 = new Float64Array(n);
  let t3 = new Float64Array(n);
  let out = new Float64Array(n);
  for (let i = 0; i < n; i++) v[i] = rand() < 0.5 ? -1 : 1;
  let nv = norm(v);
  for (let i = 0; i < n; i++) v[i] /= nv;
  for (let t = 0; t < iters; t++) {
    matVec(Y, v, t1, n);
    matVec(X, t1, t2, n);
    matVec(X, t2, t3, n);
    matVec(Y, t3, out, n);
    nv = norm(out) || 1;
    for (let i = 0; i < n; i++) v[i] = out[i] / nv;
  }
  matVec(Y, v, t1, n);
  matVec(X, t1, t2, n);
  return norm(t2) / n;
}

function aPlus(lambda, mu, rho) {
  const l2 = lambda * lambda;
  const m2 = mu * mu;
  return 0.5 * (l2 + m2 + Math.sqrt((l2 - m2) ** 2 + 4 * l2 * m2 * rho ** 4));
}

function summarize(nullScores, altScores) {
  const threshold = quantile(nullScores, 0.95);
  const power = altScores.filter((x) => x > threshold).length / altScores.length;
  return {
    null_mean: mean(nullScores),
    null_sd: sd(nullScores),
    alt_mean: mean(altScores),
    alt_sd: sd(altScores),
    threshold,
    power,
    auc: auc(nullScores, altScores)
  };
}

function mean(x) {
  return x.reduce((a, b) => a + b, 0) / x.length;
}

function sd(x) {
  const m = mean(x);
  return Math.sqrt(x.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, x.length - 1));
}

function runOne(lambda, args, rand, normal) {
  const methods = ["decorated_cycle", "lifted_spectral_walk", "single_matrix_spectral", "cross_covariance"];
  const nullScores = Object.fromEntries(methods.map((m) => [m, []]));
  const altScores = Object.fromEntries(methods.map((m) => [m, []]));
  for (let planted of [false, true]) {
    for (let t = 0; t < args.trials; t++) {
      const [X, Y] = sampleWignerPair(args.n, lambda, lambda, args.rho, planted, rand, normal);
      const bucket = planted ? altScores : nullScores;
      bucket.decorated_cycle.push(
        decoratedTraceScore(X, Y, args.n, lambda, lambda, args.rho, args.ell, args.probes, rand)
      );
      bucket.lifted_spectral_walk.push(liftedSpectralScore(X, Y, args.n, lambda, lambda, args.rho, rand));
      bucket.single_matrix_spectral.push(spectralScore(X, Y, args.n, rand));
      bucket.cross_covariance.push(crossScore(X, Y, args.n, rand));
    }
  }
  const out = {};
  for (const m of methods) out[m] = summarize(nullScores[m], altScores[m]);
  return out;
}

function makeCsv(rows) {
  const cols = [
    "n", "ell", "probes", "trials", "rho", "lambda", "A_plus",
    "method", "null_mean", "null_sd", "alt_mean", "alt_sd", "threshold_95_null",
    "power_at_5pct_size", "auc"
  ];
  const lines = [cols.join(",")];
  for (const r of rows) {
    lines.push(cols.map((c) => r[c]).join(","));
  }
  return lines.join("\n") + "\n";
}

function makeSvg(rows, args) {
  const methods = [
    ["lifted_spectral_walk", "#1f77b4", "Lifted walk"],
    ["decorated_cycle", "#9467bd", "Trace cycle"],
    ["single_matrix_spectral", "#d62728", "Single-matrix spectral"],
    ["cross_covariance", "#2ca02c", "Cross-covariance"]
  ];
  const width = 760, height = 500;
  const ml = 70, mr = 25, mt = 35, mb = 70;
  const xs = args.grid;
  const xmin = Math.min(...xs), xmax = Math.max(...xs);
  const x = (v) => ml + (v - xmin) / (xmax - xmin) * (width - ml - mr);
  const y = (v) => mt + (1 - v) * (height - mt - mb);
  const threshold = 1 / Math.sqrt(1 + args.rho ** 2);
  const rowFor = (method, lambda) => rows.find((r) => r.method === method && Number(r.lambda) === lambda);
  const polylines = methods.map(([method, color]) => {
    const pts = xs.map((g) => `${x(g).toFixed(1)},${y(Number(rowFor(method, g).power_at_5pct_size)).toFixed(1)}`).join(" ");
    return `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="3"/>` +
      xs.map((g) => `<circle cx="${x(g).toFixed(1)}" cy="${y(Number(rowFor(method, g).power_at_5pct_size)).toFixed(1)}" r="4" fill="${color}"/>`).join("");
  }).join("\n");
  const xTicks = xs.map((g) => `<line x1="${x(g)}" y1="${height - mb}" x2="${x(g)}" y2="${height - mb + 5}" stroke="#333"/><text x="${x(g)}" y="${height - mb + 24}" text-anchor="middle" font-size="13">${g.toFixed(2)}</text>`).join("");
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((v) => `<line x1="${ml - 5}" y1="${y(v)}" x2="${ml}" y2="${y(v)}" stroke="#333"/><text x="${ml - 10}" y="${y(v) + 4}" text-anchor="end" font-size="13">${v.toFixed(2)}</text><line x1="${ml}" y1="${y(v)}" x2="${width - mr}" y2="${y(v)}" stroke="#eee"/>`).join("");
  const legend = methods.map(([_, color, label], i) => {
    const yy = mt + 22 + i * 24;
    return `<line x1="${width - 245}" y1="${yy}" x2="${width - 215}" y2="${yy}" stroke="${color}" stroke-width="3"/><text x="${width - 205}" y="${yy + 4}" font-size="14">${label}</text>`;
  }).join("");
  const thresholdLine = threshold >= xmin && threshold <= xmax
    ? `<line x1="${x(threshold)}" y1="${mt}" x2="${x(threshold)}" y2="${height - mb}" stroke="#555" stroke-dasharray="5,5"/><text x="${x(threshold) + 6}" y="${mt + 14}" font-size="13">A_+=1</text>`
    : "";
  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <rect width="100%" height="100%" fill="white"/>
  <text x="${width / 2}" y="22" text-anchor="middle" font-size="17" font-family="Arial">Correlated spiked Wigner detection, rho=${args.rho}, n=${args.n}, ell=${args.ell}</text>
  <line x1="${ml}" y1="${height - mb}" x2="${width - mr}" y2="${height - mb}" stroke="#333"/>
  <line x1="${ml}" y1="${mt}" x2="${ml}" y2="${height - mb}" stroke="#333"/>
  ${yTicks}
  ${xTicks}
  ${thresholdLine}
  ${polylines}
  ${legend}
  <text x="${width / 2}" y="${height - 20}" text-anchor="middle" font-size="15" font-family="Arial">lambda = mu</text>
  <text x="20" y="${height / 2}" text-anchor="middle" font-size="15" font-family="Arial" transform="rotate(-90 20 ${height / 2})">empirical power at 5% null size</text>
</svg>`;
}

function main() {
  const args = parseArgs();
  fs.mkdirSync(args.outdir, { recursive: true });
  const rand = mulberry32(args.seed);
  const normal = makeNormal(rand);
  const rows = [];
  console.log(`Running n=${args.n}, ell=${args.ell}, probes=${args.probes}, trials=${args.trials}, rho=${args.rho}`);
  for (const lambda of args.grid) {
    const res = runOne(lambda, args, rand, normal);
    for (const [method, s] of Object.entries(res)) {
      rows.push({
        n: args.n,
        ell: args.ell,
        probes: args.probes,
        trials: args.trials,
        rho: args.rho,
        lambda,
        A_plus: aPlus(lambda, lambda, args.rho),
        method,
        null_mean: s.null_mean,
        null_sd: s.null_sd,
        alt_mean: s.alt_mean,
        alt_sd: s.alt_sd,
        threshold_95_null: s.threshold,
        power_at_5pct_size: s.power,
        auc: s.auc
      });
    }
    const d = res.decorated_cycle;
    const lw = res.lifted_spectral_walk;
    const sp = res.single_matrix_spectral;
    const cr = res.cross_covariance;
    console.log(
      `lambda=${lambda.toFixed(2)} A+=${aPlus(lambda, lambda, args.rho).toFixed(3)} ` +
      `power cycle=${d.power.toFixed(2)} lifted=${lw.power.toFixed(2)} spectral=${sp.power.toFixed(2)} cross=${cr.power.toFixed(2)}`
    );
  }
  fs.writeFileSync(path.join(args.outdir, "wigner_detection_results.csv"), makeCsv(rows));
  fs.writeFileSync(path.join(args.outdir, "wigner_detection_power.svg"), makeSvg(rows, args));
  fs.writeFileSync(path.join(args.outdir, "run_configuration.json"), JSON.stringify(args, null, 2));
  console.log(`Wrote results to ${args.outdir}`);
}

main();
