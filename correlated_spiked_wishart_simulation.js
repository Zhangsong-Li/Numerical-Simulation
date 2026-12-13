#!/usr/bin/env node
"use strict";

// Self-contained finite-sample simulation for the correlated spiked Wishart model.
// No external packages are needed.

const fs = require("fs");
const path = require("path");

function parseArgs() {
  const args = {
    n: 120,
    epsilon: 0.25,
    ell: 18,
    probes: 10,
    trials: 100,
    rho: 0.99,
    grid: "0.30,0.35,0.40,0.45,0.50,0.55,0.60",
    seed: 20260604,
    outdir: path.join(__dirname, "wishart_simulation_results")
  };
  for (let i = 2; i < process.argv.length; i++) {
    const [k, v] = process.argv[i].split("=");
    if (!k.startsWith("--")) continue;
    const key = k.slice(2);
    if (!(key in args)) continue;
    args[key] = ["grid", "outdir"].includes(key) ? v : Number(v);
  }
  args.grid = String(args.grid).split(",").map(Number);
  args.N = Math.round(args.n / args.epsilon);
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

function dot(x, y) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * y[i];
  return s;
}

function norm(x) {
  return Math.sqrt(dot(x, x));
}

function matVec(A, x, out, n) {
  for (let i = 0; i < n; i++) {
    let s = 0;
    const row = i * n;
    for (let j = 0; j < n; j++) s += A[row + j] * x[j];
    out[i] = s;
  }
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

function mean(x) {
  return x.reduce((a, b) => a + b, 0) / x.length;
}

function sd(x) {
  const m = mean(x);
  return Math.sqrt(x.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, x.length - 1));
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

function sampleWishartPair(n, N, lambda, mu, rho, planted, rand, normal) {
  const X = new Float64Array(n * N);
  const Y = new Float64Array(n * N);
  let x = null, y = null;
  let u = null, v = null;
  if (planted) {
    [x, y] = sampleCorrelatedRademacher(n, rho, rand);
    u = new Float64Array(N);
    v = new Float64Array(N);
    for (let j = 0; j < N; j++) {
      u[j] = normal();
      v[j] = normal();
    }
  }
  const sx = planted ? Math.sqrt(lambda / n) : 0;
  const sy = planted ? Math.sqrt(mu / n) : 0;
  for (let i = 0; i < n; i++) {
    const row = i * N;
    for (let j = 0; j < N; j++) {
      X[row + j] = normal() + (planted ? sx * x[i] * u[j] : 0);
      Y[row + j] = normal() + (planted ? sy * y[i] * v[j] : 0);
    }
  }
  return [X, Y];
}

function gramOffdiag(A, n, N) {
  const G = new Float64Array(n * n);
  const scale = 1 / Math.sqrt(N);
  for (let i = 0; i < n; i++) {
    const rowI = i * N;
    for (let j = i + 1; j < n; j++) {
      const rowJ = j * N;
      let s = 0;
      for (let k = 0; k < N; k++) s += A[rowI + k] * A[rowJ + k];
      G[i * n + j] = G[j * n + i] = s * scale;
    }
  }
  return G;
}

function sampleCovariance(A, n, N) {
  const C = new Float64Array(n * n);
  const scale = 1 / N;
  for (let i = 0; i < n; i++) {
    const rowI = i * N;
    for (let j = i; j < n; j++) {
      const rowJ = j * N;
      let s = 0;
      for (let k = 0; k < N; k++) s += A[rowI + k] * A[rowJ + k];
      C[i * n + j] = C[j * n + i] = s * scale;
    }
  }
  return C;
}

function crossCovariance(X, Y, n, N) {
  const C = new Float64Array(n * n);
  const scale = 1 / N;
  for (let i = 0; i < n; i++) {
    const rowX = i * N;
    for (let j = 0; j < n; j++) {
      const rowY = j * N;
      let s = 0;
      for (let k = 0; k < N; k++) s += X[rowX + k] * Y[rowY + k];
      C[i * n + j] = s * scale;
    }
  }
  return C;
}

function blockMatVec(GX, GY, vec, out, tmp0, tmp1, n, lambda, mu, rho) {
  // State 0 means the collapsed bipartite step uses X; state 1 means it uses Y.
  for (let i = 0; i < n; i++) {
    tmp0[i] = vec[i] + rho * vec[n + i];
    tmp1[i] = rho * vec[i] + vec[n + i];
  }
  matVec(GX, tmp0, out, n);
  matVec(GY, tmp1, out.subarray(n, 2 * n), n);
  for (let i = 0; i < n; i++) {
    out[i] *= lambda;
    out[n + i] *= mu;
  }
}

function blockMatVecTranspose(GX, GY, vec, out, tmp0, tmp1, n, lambda, mu, rho) {
  matVec(GX, vec.subarray(0, n), tmp0, n);
  matVec(GY, vec.subarray(n, 2 * n), tmp1, n);
  for (let i = 0; i < n; i++) {
    out[i] = lambda * tmp0[i] + mu * rho * tmp1[i];
    out[n + i] = lambda * rho * tmp0[i] + mu * tmp1[i];
  }
}

function decoratedWishartTraceScore(GX, GY, n, lambda, mu, rho, ell, probes, rand) {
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
      blockMatVec(GX, GY, v, out, tmp0, tmp1, n, lambda, mu, rho);
      const swap = v;
      v = out;
      out = swap;
    }
    total += dot(z, v);
  }
  return total / probes / Math.pow(n, ell / 2);
}

function liftedWishartScore(GX, GY, n, lambda, mu, rho, rand, iters = 28) {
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
    blockMatVec(GX, GY, v, tmp, tmp0, tmp1, n, lambda, mu, rho);
    blockMatVecTranspose(GX, GY, tmp, out, tmp0, tmp1, n, lambda, mu, rho);
    nv = norm(out) || 1;
    for (let i = 0; i < m; i++) v[i] = out[i] / nv;
  }
  blockMatVec(GX, GY, v, tmp, tmp0, tmp1, n, lambda, mu, rho);
  return norm(tmp) / Math.sqrt(n);
}

function largestEigenPSD(A, n, rand, iters = 35) {
  let v = new Float64Array(n);
  let out = new Float64Array(n);
  for (let i = 0; i < n; i++) v[i] = rand() < 0.5 ? -1 : 1;
  let nv = norm(v);
  for (let i = 0; i < n; i++) v[i] /= nv;
  for (let t = 0; t < iters; t++) {
    matVec(A, v, out, n);
    nv = norm(out) || 1;
    for (let i = 0; i < n; i++) v[i] = out[i] / nv;
  }
  matVec(A, v, out, n);
  return dot(v, out);
}

function opNormRectangularViaSquare(C, n, rand, iters = 30) {
  let v = new Float64Array(n);
  let tmp = new Float64Array(n);
  let out = new Float64Array(n);
  for (let i = 0; i < n; i++) v[i] = rand() < 0.5 ? -1 : 1;
  let nv = norm(v);
  for (let i = 0; i < n; i++) v[i] /= nv;
  for (let t = 0; t < iters; t++) {
    matVec(C, v, tmp, n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < n; j++) s += C[j * n + i] * tmp[j];
      out[i] = s;
    }
    nv = norm(out) || 1;
    for (let i = 0; i < n; i++) v[i] = out[i] / nv;
  }
  matVec(C, v, tmp, n);
  return norm(tmp);
}

function wishartPcaScore(CX, CY, n, rand) {
  return Math.max(largestEigenPSD(CX, n, rand), largestEigenPSD(CY, n, rand));
}

function aPlus(lambda, mu, rho) {
  const l2 = lambda * lambda;
  const m2 = mu * mu;
  return 0.5 * (l2 + m2 + Math.sqrt((l2 - m2) ** 2 + 4 * l2 * m2 * rho ** 4));
}

function summarize(nullScores, altScores) {
  const threshold = quantile(nullScores, 0.95);
  return {
    null_mean: mean(nullScores),
    null_sd: sd(nullScores),
    alt_mean: mean(altScores),
    alt_sd: sd(altScores),
    threshold,
    power: altScores.filter((x) => x > threshold).length / altScores.length,
    auc: auc(nullScores, altScores)
  };
}

function runOne(lambda, args, rand, normal) {
  const methods = ["decorated_bipartite_cycle", "lifted_bipartite_walk", "single_matrix_pca", "cross_covariance"];
  const nullScores = Object.fromEntries(methods.map((m) => [m, []]));
  const altScores = Object.fromEntries(methods.map((m) => [m, []]));
  for (const planted of [false, true]) {
    for (let t = 0; t < args.trials; t++) {
      const [X, Y] = sampleWishartPair(args.n, args.N, lambda, lambda, args.rho, planted, rand, normal);
      const GX = gramOffdiag(X, args.n, args.N);
      const GY = gramOffdiag(Y, args.n, args.N);
      const CX = sampleCovariance(X, args.n, args.N);
      const CY = sampleCovariance(Y, args.n, args.N);
      const CXY = crossCovariance(X, Y, args.n, args.N);
      const bucket = planted ? altScores : nullScores;
      bucket.decorated_bipartite_cycle.push(
        decoratedWishartTraceScore(GX, GY, args.n, lambda, lambda, args.rho, args.ell, args.probes, rand)
      );
      bucket.lifted_bipartite_walk.push(liftedWishartScore(GX, GY, args.n, lambda, lambda, args.rho, rand));
      bucket.single_matrix_pca.push(wishartPcaScore(CX, CY, args.n, rand));
      bucket.cross_covariance.push(opNormRectangularViaSquare(CXY, args.n, rand));
    }
  }
  const out = {};
  for (const m of methods) out[m] = summarize(nullScores[m], altScores[m]);
  return out;
}

function makeCsv(rows) {
  const cols = [
    "n", "N", "epsilon", "ell", "probes", "trials", "rho", "lambda", "A_plus", "A_plus_over_epsilon",
    "method", "null_mean", "null_sd", "alt_mean", "alt_sd", "threshold_95_null",
    "power_at_5pct_size", "auc"
  ];
  return cols.join(",") + "\n" + rows.map((r) => cols.map((c) => r[c]).join(",")).join("\n") + "\n";
}

function makeSvg(rows, args) {
  const methods = [
    ["decorated_bipartite_cycle", "#1f77b4", "Decorated bipartite cycle"],
    ["lifted_bipartite_walk", "#9467bd", "Lifted bipartite walk"],
    ["single_matrix_pca", "#d62728", "Single-matrix PCA"],
    ["cross_covariance", "#2ca02c", "Cross-covariance"]
  ];
  const width = 940, height = 510;
  const ml = 75, mr = 260, mt = 35, mb = 72;
  const xs = args.grid;
  const xmin = Math.min(...xs), xmax = Math.max(...xs);
  const x = (v) => ml + (v - xmin) / (xmax - xmin) * (width - ml - mr);
  const y = (v) => mt + (1 - v) * (height - mt - mb);
  const threshold = Math.sqrt(args.epsilon / (1 + args.rho ** 2));
  const rowFor = (method, lambda) => rows.find((r) => r.method === method && Number(r.lambda) === lambda);
  const polylines = methods.map(([method, color]) => {
    const pts = xs.map((g) => `${x(g).toFixed(1)},${y(Number(rowFor(method, g).power_at_5pct_size)).toFixed(1)}`).join(" ");
    return `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="3"/>` +
      xs.map((g) => `<circle cx="${x(g).toFixed(1)}" cy="${y(Number(rowFor(method, g).power_at_5pct_size)).toFixed(1)}" r="4" fill="${color}"/>`).join("");
  }).join("\n");
  const xTicks = xs.map((g) => `<line x1="${x(g)}" y1="${height - mb}" x2="${x(g)}" y2="${height - mb + 5}" stroke="#333"/><text x="${x(g)}" y="${height - mb + 24}" text-anchor="middle" font-size="13">${g.toFixed(2)}</text>`).join("");
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((v) => `<line x1="${ml - 5}" y1="${y(v)}" x2="${ml}" y2="${y(v)}" stroke="#333"/><text x="${ml - 10}" y="${y(v) + 4}" text-anchor="end" font-size="13">${v.toFixed(2)}</text><line x1="${ml}" y1="${y(v)}" x2="${width - mr}" y2="${y(v)}" stroke="#eee"/>`).join("");
  const legendX = width - mr + 32;
  const legendY = mt + 54;
  const legend = `<rect x="${legendX - 18}" y="${legendY - 30}" width="220" height="118" rx="4" fill="white" stroke="#ddd"/>` +
    methods.map(([_, color, label], i) => {
      const yy = legendY + i * 25;
      return `<line x1="${legendX}" y1="${yy}" x2="${legendX + 30}" y2="${yy}" stroke="${color}" stroke-width="3"/><text x="${legendX + 40}" y="${yy + 4}" font-size="14">${label}</text>`;
    }).join("");
  const thresholdLine = threshold >= xmin && threshold <= xmax
    ? `<line x1="${x(threshold)}" y1="${mt}" x2="${x(threshold)}" y2="${height - mb}" stroke="#555" stroke-dasharray="5,5"/><text x="${x(threshold) + 6}" y="${mt + 14}" font-size="13">A_+=epsilon</text>`
    : "";
  const bbp = Math.sqrt(args.epsilon);
  const bbpLine = bbp >= xmin && bbp <= xmax
    ? `<line x1="${x(bbp)}" y1="${mt}" x2="${x(bbp)}" y2="${height - mb}" stroke="#999" stroke-dasharray="2,4"/><text x="${x(bbp) + 6}" y="${mt + 32}" font-size="13">single-matrix BBP</text>`
    : "";
  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <rect width="100%" height="100%" fill="white"/>
  <text x="${width / 2}" y="22" text-anchor="middle" font-size="17" font-family="Arial">Correlated spiked Wishart detection, epsilon=${args.epsilon}, rho=${args.rho}, n=${args.n}</text>
  <line x1="${ml}" y1="${height - mb}" x2="${width - mr}" y2="${height - mb}" stroke="#333"/>
  <line x1="${ml}" y1="${mt}" x2="${ml}" y2="${height - mb}" stroke="#333"/>
  ${yTicks}
  ${xTicks}
  ${thresholdLine}
  ${bbpLine}
  ${polylines}
  ${legend}
  <text x="${ml + (width - ml - mr) / 2}" y="${height - 20}" text-anchor="middle" font-size="15" font-family="Arial">lambda = mu</text>
  <text x="20" y="${height / 2}" text-anchor="middle" font-size="15" font-family="Arial" transform="rotate(-90 20 ${height / 2})">empirical power at 5% null size</text>
</svg>`;
}

function main() {
  const args = parseArgs();
  fs.mkdirSync(args.outdir, { recursive: true });
  const rand = mulberry32(args.seed);
  const normal = makeNormal(rand);
  const rows = [];
  console.log(`Running n=${args.n}, N=${args.N}, epsilon=${args.epsilon}, ell=${args.ell}, probes=${args.probes}, trials=${args.trials}, rho=${args.rho}`);
  for (const lambda of args.grid) {
    const res = runOne(lambda, args, rand, normal);
    for (const [method, s] of Object.entries(res)) {
      const ap = aPlus(lambda, lambda, args.rho);
      rows.push({
        n: args.n,
        N: args.N,
        epsilon: args.epsilon,
        ell: args.ell,
        probes: args.probes,
        trials: args.trials,
        rho: args.rho,
        lambda,
        A_plus: ap,
        A_plus_over_epsilon: ap / args.epsilon,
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
    const c = res.decorated_bipartite_cycle;
    const lw = res.lifted_bipartite_walk;
    const pca = res.single_matrix_pca;
    const cc = res.cross_covariance;
    console.log(
      `lambda=${lambda.toFixed(2)} A+/eps=${(aPlus(lambda, lambda, args.rho) / args.epsilon).toFixed(3)} ` +
      `power cycle=${c.power.toFixed(2)} lifted=${lw.power.toFixed(2)} pca=${pca.power.toFixed(2)} cross=${cc.power.toFixed(2)}`
    );
  }
  fs.writeFileSync(path.join(args.outdir, "wishart_detection_results.csv"), makeCsv(rows));
  fs.writeFileSync(path.join(args.outdir, "wishart_detection_power.svg"), makeSvg(rows, args));
  fs.writeFileSync(path.join(args.outdir, "run_configuration.json"), JSON.stringify(args, null, 2));
  console.log(`Wrote results to ${args.outdir}`);
}

main();
