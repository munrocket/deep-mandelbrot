/**
 * Reference-point search and auto iteration budget for deep-zoom Mandelbrot.
 *
 * searchOriginNewtonRaphson: nucleus of a nearby hyperbolic component via Newton–Raphson.
 * autoIterations: Distance Estimation Hybrid
 *   (scale soft floor + DE probe grid + local doubling until escapes stop).
 *   Scale-only formulas cannot pick an ideal maxiter.
 */
import {
  BD0, add, sub, mul, div, bd, rounding, digitsForScale, cmp, toNumber,
} from './bd.js';
import { itersForScale } from './reference.js';

/** Neighbors (4-connected) for local DE filament checks. */
const DE_NEIGHBORS = [[1, 0], [-1, 0], [0, 1], [0, -1]];

/**
 * Sample a probe grid with exterior distance estimates.
 * @param {{ x, y, hx, hy, phi?: number }} aim
 * @param {number} maxIters
 * @returns {{
 *   size: number,
 *   escaped: Uint8Array,
 *   iters: Int32Array,
 *   dist: Float64Array,
 *   nMin: number,
 *   nMax: number,
 *   nMaxExceptCenter: number,
 *   pixelSpacing: number,
 *   useFloat: boolean,
 * }}
 */
function probeDEGrid(aim, maxIters, opts = {}) {
  const n = opts.grid != null ? opts.grid : 8;
  const phi = aim.phi || 0;
  const cos = Math.cos(phi);
  const sin = Math.sin(phi);
  const win = {
    x: bd(aim.x),
    y: bd(aim.y),
    hx: bd(aim.hx),
    hy: bd(aim.hy),
  };
  const dig = digitsForScale(win.hx);
  const r = rounding(dig);
  const hxN = Math.abs(toNumber(win.hx));
  const useFloat = Number.isFinite(hxN) && hxN > 1e-12;
  const cx0 = toNumber(win.x);
  const cy0 = toNumber(win.y);
  const hx = toNumber(win.hx);
  const hy = toNumber(win.hy);
  const size = n + 1;
  const mid = (size / 2) | 0;
  const count = size * size;
  const escaped = new Uint8Array(count);
  const iters = new Int32Array(count);
  const dist = new Float64Array(count);
  // Probe spacing ≈ half-width / (grid/2) = 2 hx / n
  const pixelSpacing = (Number.isFinite(hx) && n > 0) ? (2 * Math.abs(hx) / n) : 0;

  let nMin = -1;
  let nMax = -1;
  let nMaxExceptCenter = -1;

  for (let j = 0; j < size; j++) {
    const fy = 1 - 2 * j / n;
    for (let i = 0; i < size; i++) {
      const fx = 2 * i / n - 1;
      const sample = samplePoint(win, fx, fy, cos, sin, r, useFloat, cx0, cy0, hx, hy);
      const p = useFloat
        ? probeDE_F(sample.cx, sample.cy, maxIters)
        : probeDE_BD(sample.Cx, sample.Cy, maxIters, r);
      const idx = j * size + i;
      escaped[idx] = p.escaped ? 1 : 0;
      iters[idx] = p.n;
      dist[idx] = p.dist;
      if (nMin < 0 || p.n < nMin) nMin = p.n;
      if (nMax < 0 || p.n > nMax) nMax = p.n;
      const nearCenter = Math.abs(i - mid) <= 1 && Math.abs(j - mid) <= 1;
      if (!nearCenter && (nMaxExceptCenter < 0 || p.n > nMaxExceptCenter)) {
        nMaxExceptCenter = p.n;
      }
    }
  }

  if (nMin < 0) nMin = 0;
  if (nMax < 0) nMax = 0;
  if (nMaxExceptCenter < 0) nMaxExceptCenter = nMax;
  return {
    size, escaped, iters, dist, nMin, nMax, nMaxExceptCenter, pixelSpacing, useFloat,
  };
}

/**
 * Indices of unescaped probes that border a very-close exterior (filament tile).
 * True deep interior next to a smooth boundary is filtered out later: we only
 * keep doubling when a higher budget makes such a candidate escape.
 */
function filamentCandidates(grid, distThresh) {
  const { size, escaped, dist } = grid;
  /** @type {number[]} */
  const out = [];
  for (let j = 0; j < size; j++) {
    for (let i = 0; i < size; i++) {
      const idx = j * size + i;
      if (escaped[idx]) continue;
      for (const [di, dj] of DE_NEIGHBORS) {
        const ni = i + di;
        const nj = j + dj;
        if (ni < 0 || nj < 0 || ni >= size || nj >= size) continue;
        const nidx = nj * size + ni;
        if (escaped[nidx] && dist[nidx] < distThresh) {
          out.push(idx);
          break;
        }
      }
    }
  }
  return out;
}

/**
 * Distance Estimation Hybrid iteration budget (primary maxiter chooser).
 * Soft scale floor + DE probe grid; for tiles where an unescaped probe borders
 * a thin filament (small exterior DE), double max_iter locally and re-probe.
 * Stop when candidates stay unescaped (true interior) or the cap is hit.
 * Matches Munafo dwell / Heiland-Allen “double until no more pixels escape”.
 *
 * Does not ratchet on a previous multiplied budget — seed is scale floor only
 * (optional unscaled seedIters / peakHint). Caller applies a user ×1.3^k mult.
 *
 * @param {{ x, y, hx, hy, phi?: number }} aim
 * @param {number} [_prevIters] unused (kept for call-site compatibility)
 * @param {{
 *   maxIters?: number,
 *   minIters?: number,
 *   grid?: number,
 *   maxDoubles?: number,
 *   deFrac?: number,
 *   pixels?: number,
 *   seedIters?: number,
 *   peakHint?: number,
 * }} [opts]
 */
export function autoIterations(aim, _prevIters = 2048, opts = {}) {
  const cap = opts.maxIters != null ? opts.maxIters : 10000000;
  const minIters = opts.minIters != null ? opts.minIters : 2048;
  const pixels = opts.pixels != null ? opts.pixels : undefined;
  const scaleFloor = itersForScale(aim.hx, { minIters, maxIters: cap, pixels });
  const seed = opts.seedIters != null ? (opts.seedIters | 0) : 0;
  let n = Math.max(minIters, scaleFloor, seed);
  const hxN = Math.abs(toNumber(bd(aim.hx)));
  // Deep zoom: skip float Mandelbrot probes (would force BigDecimal DE).
  // Scale floor + optional scout/escaped peak headroom (no permanent ratchet).
  if (!(hxN > 1e-12)) {
    const peak = opts.peakHint != null ? Number(opts.peakHint) : 0;
    if (peak > 0 && Number.isFinite(peak)) {
      n = Math.max(n, (peak * 1.25) | 0);
    }
    return Math.max(minIters, Math.min(cap, n | 0));
  }

  const maxDoubles = opts.maxDoubles != null ? opts.maxDoubles : 8;
  // DE below this fraction of probe spacing ⇒ filament through the tile.
  const deFrac = opts.deFrac != null ? opts.deFrac : 0.5;

  let budget = Math.min(cap, n | 0);
  let grid = probeDEGrid(aim, budget, opts);
  if (!grid.useFloat || !(grid.pixelSpacing > 0)) {
    return Math.max(minIters, Math.min(cap, budget));
  }

  // All probes "interior": may be under-iterated detail. Probe-double until
  // something escapes; if nothing ever does, keep the scale-floor budget.
  if (grid.nMax >= budget && grid.escaped.every((e) => !e)) {
    const floor = budget;
    for (let pass = 0; pass < maxDoubles; pass++) {
      const next = Math.min(cap, budget * 2);
      if (next <= budget) break;
      const grid2 = probeDEGrid(aim, next, opts);
      budget = next;
      grid = grid2;
      n = next;
      if (grid2.escaped.some((e) => e)) break;
    }
    if (!grid.escaped.some((e) => e)) {
      return Math.max(minIters, Math.min(cap, floor));
    }
  }

  // Honor escaped-probe peak (with light headroom).
  const escapedMax = escapedPeak(grid);
  if (escapedMax > 0) {
    const withHeadroom = Math.min(cap, (escapedMax * 1.25) | 0);
    if (withHeadroom > budget) {
      n = Math.max(n, withHeadroom);
      budget = Math.min(cap, n | 0);
      grid = probeDEGrid(aim, budget, opts);
    }
  }

  for (let pass = 0; pass < maxDoubles; pass++) {
    const thresh = grid.pixelSpacing * deFrac;
    const cands = filamentCandidates(grid, thresh);
    if (cands.length === 0) break;

    const next = Math.min(cap, budget * 2);
    if (next <= budget) break;

    const grid2 = probeDEGrid(aim, next, opts);
    let progressed = false;
    for (const idx of cands) {
      if (grid2.escaped[idx]) {
        progressed = true;
        break;
      }
    }
    // Higher budget did not liberate any filament candidate → true interior.
    if (!progressed) break;

    budget = next;
    grid = grid2;
    n = next;
  }

  return Math.max(minIters, Math.min(cap, n | 0));
}

/** Max iteration among escaped probes (0 if none escaped). */
function escapedPeak(grid) {
  let peak = 0;
  for (let i = 0; i < grid.iters.length; i++) {
    if (grid.escaped[i] && grid.iters[i] > peak) peak = grid.iters[i];
  }
  return peak;
}

/** Same clip↔complex map as the compute shader / overlay. */
function viewToComplex(win, fx, fy, cos, sin, r) {
  const zx = mul(win.hx, bd(fx), r);
  const zy = mul(win.hy, bd(fy), r);
  return {
    x: add(win.x, sub(mul(zx, bd(cos), r), mul(zy, bd(sin), r), r), r),
    y: add(win.y, add(mul(zx, bd(sin), r), mul(zy, bd(cos), r), r), r),
  };
}

function samplePoint(win, fx, fy, cos, sin, r, useFloat, cx0, cy0, hx, hy) {
  if (useFloat) {
    const zx = hx * fx;
    const zy = hy * fy;
    return {
      cx: cx0 + zx * cos - zy * sin,
      cy: cy0 + zx * sin + zy * cos,
      Cx: null,
      Cy: null,
    };
  }
  const p = viewToComplex(win, fx, fy, cos, sin, r);
  return { cx: 0, cy: 0, Cx: p.x, Cy: p.y };
}

/**
 * Float Mandelbrot probe with running derivative for exterior DE:
 *   z ← z²+c,  dz ← 2 z dz + 1  (dz₀ = 0)
 *   d ≈ |z| ln|z| / |dz|  when escaped
 */
function probeDE_F(cx, cy, maxIters) {
  let zx = 0;
  let zy = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < maxIters; i++) {
    const xx = zx * zx;
    const yy = zy * zy;
    const r2 = xx + yy;
    if (r2 > 256) {
      const absZ = Math.sqrt(r2);
      const absDz = Math.hypot(dx, dy);
      const dist = absDz > 0 ? (absZ * Math.log(absZ)) / absDz : Infinity;
      return { n: i, escaped: true, dist };
    }
    // dz ← 2 z dz + 1
    const ndx = 2 * (zx * dx - zy * dy) + 1;
    const ndy = 2 * (zx * dy + zy * dx);
    zy = 2 * zx * zy + cy;
    zx = xx - yy + cx;
    dx = ndx;
    dy = ndy;
  }
  return { n: maxIters, escaped: false, dist: 0 };
}

/** BigDecimal probe with DE (used only if float probes are unavailable). */
function probeDE_BD(Cx, Cy, maxIters, r) {
  let zx = BD0;
  let zy = BD0;
  let dx = BD0;
  let dy = BD0;
  const er2 = bd(256);
  const two = bd(2);
  const one = bd(1);
  for (let i = 0; i < maxIters; i++) {
    const xx = mul(zx, zx, r);
    const yy = mul(zy, zy, r);
    const r2 = add(xx, yy, r);
    if (cmp(r2, er2) >= 0) {
      const absZ = Math.sqrt(Math.max(toNumber(r2), 0));
      const absDz = Math.hypot(toNumber(dx), toNumber(dy));
      const dist = absDz > 0 && absZ > 0 ? (absZ * Math.log(absZ)) / absDz : Infinity;
      return { n: i, escaped: true, dist };
    }
    // dz ← 2 z dz + 1
    const ndx = add(mul(two, sub(mul(zx, dx, r), mul(zy, dy, r), r), r), one, r);
    const ndy = mul(two, add(mul(zx, dy, r), mul(zy, dx, r), r), r);
    const xy2 = mul(mul(zx, zy, r), two, r);
    zx = add(sub(xx, yy, r), Cx, r);
    zy = add(xy2, Cy, r);
    dx = ndx;
    dy = ndy;
  }
  return { n: maxIters, escaped: false, dist: 0 };
}

/**
 * Periods where the critical orbit comes closest to 0.
 * Prefer the earliest local minima near the global minimum (fundamental period).
 */
function periodsFromRadii(r2s, nDone, best, bestN) {
  const thresh = best * 16 + 1e-30;
  const found = [];
  for (let n = 1; n <= nDone; n++) {
    const r2 = r2s[n];
    if (!Number.isFinite(r2)) continue;
    const prev = n > 1 ? r2s[n - 1] : Infinity;
    const next = n < nDone ? r2s[n + 1] : Infinity;
    if (r2 <= prev && r2 <= next && r2 <= thresh) {
      found.push(n);
      if (found.length >= 3) break;
    }
  }
  if (bestN >= 1 && !found.includes(bestN)) found.push(bestN);
  if (found.length === 0) found.push(Math.max(1, bestN | 0));
  return found.slice(0, 3);
}

function estimatePeriodF(cx, cy, maxIters) {
  let zx = 0;
  let zy = 0;
  const r2s = new Float64Array(maxIters + 1);
  let best = Infinity;
  let bestN = 1;
  let nDone = 0;
  for (let n = 1; n <= maxIters; n++) {
    const xx = zx * zx;
    const yy = zy * zy;
    zy = 2 * zx * zy + cy;
    zx = xx - yy + cx;
    const r2 = zx * zx + zy * zy;
    r2s[n] = r2;
    nDone = n;
    if (r2 < best) {
      best = r2;
      bestN = n;
    }
    if (!(r2 <= 256) || !Number.isFinite(r2)) break;
  }
  return {
    periods: periodsFromRadii(r2s, nDone, best, bestN),
    iters: nDone,
    escaped: nDone < maxIters || !(r2s[nDone] <= 256),
  };
}

function dwellF(cx, cy, maxIters) {
  let zx = 0;
  let zy = 0;
  for (let n = 1; n <= maxIters; n++) {
    const xx = zx * zx;
    const yy = zy * zy;
    zy = 2 * zx * zy + cy;
    zx = xx - yy + cx;
    const r2 = zx * zx + zy * zy;
    if (!(r2 <= 256) || !Number.isFinite(r2)) return n;
  }
  return maxIters;
}

/**
 * Newton–Raphson on f_c^p(0) = 0.
 * z ← z² + c, dz/dc ← 2 z dz/dc + 1, then c ← c − z_p / z_p′.
 */
function newtonNucleusF(cx, cy, period, maxSteps, stepTol) {
  let x = cx;
  let y = cy;
  for (let s = 0; s < maxSteps; s++) {
    let zx = 0;
    let zy = 0;
    let dx = 0;
    let dy = 0;
    let diverged = false;
    for (let i = 0; i < period; i++) {
      const ndx = 2 * (zx * dx - zy * dy) + 1;
      const ndy = 2 * (zx * dy + zy * dx);
      const nzx = zx * zx - zy * zy + x;
      const nzy = 2 * zx * zy + y;
      zx = nzx;
      zy = nzy;
      dx = ndx;
      dy = ndy;
      const mag = zx * zx + zy * zy;
      if (!Number.isFinite(mag) || mag > 1e12) {
        diverged = true;
        break;
      }
    }
    if (diverged) return null;
    const denom = dx * dx + dy * dy;
    if (!(denom > 0) || !Number.isFinite(denom)) return null;
    const sx = (zx * dx + zy * dy) / denom;
    const sy = (zy * dx - zx * dy) / denom;
    const step = Math.hypot(sx, sy);
    if (!Number.isFinite(step) || step > 64) return null;
    x -= sx;
    y -= sy;
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    if (step <= stepTol) break;
  }

  let zx = 0;
  let zy = 0;
  for (let i = 0; i < period; i++) {
    const nzx = zx * zx - zy * zy + x;
    zy = 2 * zx * zy + y;
    zx = nzx;
  }
  const residual = Math.hypot(zx, zy);
  if (!(residual < 1e-3)) return null;
  return { x, y, period, residual };
}

function estimatePeriodBD(Cx, Cy, maxIters, r) {
  let zx = BD0;
  let zy = BD0;
  const two = bd(2);
  const r2s = new Float64Array(maxIters + 1);
  let best = Infinity;
  let bestN = 1;
  let nDone = 0;
  for (let n = 1; n <= maxIters; n++) {
    const xx = mul(zx, zx, r);
    const yy = mul(zy, zy, r);
    const xy2 = mul(mul(zx, zy, r), two, r);
    zx = add(sub(xx, yy, r), Cx, r);
    zy = add(xy2, Cy, r);
    const fx = toNumber(zx);
    const fy = toNumber(zy);
    const r2 = fx * fx + fy * fy;
    r2s[n] = r2;
    nDone = n;
    if (r2 < best) {
      best = r2;
      bestN = n;
    }
    if (!(r2 <= 256) || !Number.isFinite(r2)) break;
  }
  return {
    periods: periodsFromRadii(r2s, nDone, best, bestN),
    iters: nDone,
    escaped: nDone < maxIters || !(r2s[nDone] <= 256),
  };
}

function dwellBD(Cx, Cy, maxIters, r) {
  let zx = BD0;
  let zy = BD0;
  const two = bd(2);
  for (let n = 1; n <= maxIters; n++) {
    const xx = mul(zx, zx, r);
    const yy = mul(zy, zy, r);
    const xy2 = mul(mul(zx, zy, r), two, r);
    zx = add(sub(xx, yy, r), Cx, r);
    zy = add(xy2, Cy, r);
    const fx = toNumber(zx);
    const fy = toNumber(zy);
    const r2 = fx * fx + fy * fy;
    if (!(r2 <= 256) || !Number.isFinite(r2)) return n;
  }
  return maxIters;
}

function orbitResidualBD(x, y, period, r) {
  let zx = BD0;
  let zy = BD0;
  const two = bd(2);
  for (let i = 0; i < period; i++) {
    const xx = mul(zx, zx, r);
    const yy = mul(zy, zy, r);
    const xy2 = mul(mul(zx, zy, r), two, r);
    zx = add(sub(xx, yy, r), x, r);
    zy = add(xy2, y, r);
  }
  return Math.hypot(toNumber(zx), toNumber(zy));
}

function newtonNucleusBD(Cx, Cy, period, r, maxSteps, stepTol) {
  let x = bd(Cx);
  let y = bd(Cy);
  const two = bd(2);
  const one = bd(1);
  for (let s = 0; s < maxSteps; s++) {
    let zx = BD0;
    let zy = BD0;
    let dx = BD0;
    let dy = BD0;
    let diverged = false;
    for (let i = 0; i < period; i++) {
      const ndx = add(mul(two, sub(mul(zx, dx, r), mul(zy, dy, r), r), r), one, r);
      const ndy = mul(two, add(mul(zx, dy, r), mul(zy, dx, r), r), r);
      const xx = mul(zx, zx, r);
      const yy = mul(zy, zy, r);
      const xy2 = mul(mul(zx, zy, r), two, r);
      zx = add(sub(xx, yy, r), x, r);
      zy = add(xy2, y, r);
      dx = ndx;
      dy = ndy;
      const mag = toNumber(add(mul(zx, zx, r), mul(zy, zy, r), r));
      if (!Number.isFinite(mag) || mag > 1e12) {
        diverged = true;
        break;
      }
    }
    if (diverged) return null;
    const denom = add(mul(dx, dx, r), mul(dy, dy, r), r);
    if (cmp(denom, BD0) === 0) return null;
    const sx = div(add(mul(zx, dx, r), mul(zy, dy, r), r), denom, r);
    const sy = div(sub(mul(zy, dx, r), mul(zx, dy, r), r), denom, r);
    const step = Math.hypot(toNumber(sx), toNumber(sy));
    if (!Number.isFinite(step) || step > 64) return null;
    x = sub(x, sx, r);
    y = sub(y, sy, r);
    if (step <= stepTol) break;
  }
  const residual = orbitResidualBD(x, y, period, r);
  if (!(residual < 1e-3)) return null;
  return { x, y, period, residual };
}

function viewUnitOffset(aim, x, y, r) {
  const hx = bd(aim.hx);
  const hy = bd(aim.hy != null ? aim.hy : aim.hx);
  const dx = toNumber(div(sub(bd(x), bd(aim.x), r), hx, r));
  const dy = toNumber(div(sub(bd(y), bd(aim.y), r), hy, r));
  if (!Number.isFinite(dx) || !Number.isFinite(dy)) return Infinity;
  const phi = aim.phi || 0;
  const cos = Math.cos(phi);
  const sin = Math.sin(phi);
  const fx = dx * cos + dy * sin;
  const fy = -dx * sin + dy * cos;
  return Math.hypot(fx, fy);
}

function pickNucleus(candidates, aim, r) {
  if (!candidates.length) return null;
  let bestInside = null;
  let bestNear = null;
  let bestAny = null;
  for (const c of candidates) {
    const d = viewUnitOffset(aim, c.x, c.y, r);
    const item = { ...c, dist: d };
    if (!bestAny || d < bestAny.dist || (d === bestAny.dist && c.residual < bestAny.residual)) {
      bestAny = item;
    }
    if (d <= 1.35 && (!bestInside || d < bestInside.dist)) bestInside = item;
    if (d <= 8 && (!bestNear || d < bestNear.dist)) bestNear = item;
  }
  // Prefer a nucleus in or near the view; otherwise keep the closest converged one.
  return bestInside || bestNear || bestAny;
}

function sampleViewPoint(aim, fx, fy, useFloat, r) {
  const phi = aim.phi || 0;
  const cos = Math.cos(phi);
  const sin = Math.sin(phi);
  if (useFloat) {
    const cx0 = toNumber(bd(aim.x));
    const cy0 = toNumber(bd(aim.y));
    const hx = toNumber(bd(aim.hx));
    const hy = toNumber(bd(aim.hy != null ? aim.hy : aim.hx));
    const zx = hx * fx;
    const zy = hy * fy;
    return {
      cx: cx0 + zx * cos - zy * sin,
      cy: cy0 + zx * sin + zy * cos,
    };
  }
  const win = {
    x: bd(aim.x),
    y: bd(aim.y),
    hx: bd(aim.hx),
    hy: bd(aim.hy != null ? aim.hy : aim.hx),
  };
  const p = viewToComplex(win, fx, fy, cos, sin, r);
  return { Cx: p.x, Cy: p.y };
}

/**
 * Find a reference point by Newton–Raphson on a nearby Mandelbrot nucleus.
 * Seeds are ranked by dwell, then each candidate period is refined until
 * the critical orbit returns to 0.
 *
 * @param {{ x, y, hx, hy, phi?: number }} aim
 * @param {{ maxIters?: number, digits?: number }} [opts]
 * @returns {{ x: any, y: any, method: string, peakIters: number, probes: {x:any,y:any}[] }}
 */
export function searchOriginNewtonRaphson(aim, opts = {}) {
  const maxIters = Math.max(32, (opts.maxIters != null ? opts.maxIters : 2048) | 0);
  const digits = opts.digits != null ? opts.digits : digitsForScale(aim.hx);
  const hxN = Math.abs(toNumber(bd(aim.hx)));
  const useFloat = Number.isFinite(hxN) && hxN > 1e-10;
  const workDigits = Math.max(16, (digits | 0) + 8);
  const r = rounding(workDigits);
  const probes = [];
  const found = [];

  if (useFloat) {
    const grid = 5;
    const rankCap = Math.min(maxIters, 4096);
    const periodCap = Math.min(maxIters, 50000);
    const seeds = [];
    for (let j = 0; j < grid; j++) {
      const fy = 1 - 2 * j / (grid - 1);
      for (let i = 0; i < grid; i++) {
        const fx = 2 * i / (grid - 1) - 1;
        const p = sampleViewPoint(aim, fx, fy, true, r);
        probes.push({ x: bd(p.cx), y: bd(p.cy) });
        seeds.push({
          cx: p.cx,
          cy: p.cy,
          dwell: dwellF(p.cx, p.cy, rankCap),
          center: i === ((grid / 2) | 0) && j === ((grid / 2) | 0),
        });
      }
    }
    seeds.sort((a, b) => (b.dwell - a.dwell) || (b.center - a.center));
    const stepTol = Math.max(1e-14, hxN * 1e-8);
    const tried = Math.min(4, seeds.length);
    for (let s = 0; s < tried; s++) {
      const seed = seeds[s];
      const est = estimatePeriodF(seed.cx, seed.cy, periodCap);
      for (const period of est.periods) {
        if (!(period >= 1)) continue;
        const nuc = newtonNucleusF(seed.cx, seed.cy, period, 32, stepTol);
        if (nuc) found.push({ x: bd(nuc.x), y: bd(nuc.y), period: nuc.period, residual: nuc.residual });
      }
      if (found.length >= 3) break;
    }
  } else {
    const grid = 3;
    const rankCap = Math.min(maxIters, 2048);
    const periodCap = Math.min(maxIters, 20000);
    const seeds = [];
    for (let j = 0; j < grid; j++) {
      const fy = 1 - 2 * j / (grid - 1);
      for (let i = 0; i < grid; i++) {
        const fx = 2 * i / (grid - 1) - 1;
        const p = sampleViewPoint(aim, fx, fy, false, r);
        probes.push({ x: p.Cx, y: p.Cy });
        seeds.push({
          Cx: p.Cx,
          Cy: p.Cy,
          dwell: dwellBD(p.Cx, p.Cy, rankCap, r),
          center: i === 1 && j === 1,
        });
      }
    }
    seeds.sort((a, b) => (b.dwell - a.dwell) || (b.center - a.center));
    const stepTol = Number.isFinite(hxN) ? Math.max(0, hxN * 1e-6) : 0;
    const tried = Math.min(3, seeds.length);
    for (let s = 0; s < tried; s++) {
      const seed = seeds[s];
      const est = estimatePeriodBD(seed.Cx, seed.Cy, periodCap, r);
      for (const period of est.periods) {
        if (!(period >= 1)) continue;
        const nuc = newtonNucleusBD(seed.Cx, seed.Cy, period, r, 16, stepTol);
        if (nuc) found.push({ x: nuc.x, y: nuc.y, period: nuc.period, residual: nuc.residual });
      }
      if (found.length >= 2) break;
    }
  }

  const picked = pickNucleus(found, aim, r);
  if (picked) {
    return {
      x: picked.x,
      y: picked.y,
      method: 'newton',
      peakIters: picked.period | 0,
      probes,
    };
  }
  return {
    x: bd(aim.x),
    y: bd(aim.y),
    method: 'newton',
    peakIters: 0,
    probes,
  };
}
