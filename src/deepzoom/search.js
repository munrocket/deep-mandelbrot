/**
 * Reference-point search and auto iteration budget for deep-zoom Mandelbrot.
 *
 * searchOriginNewtonRaphson: nucleus of a nearby hyperbolic component via Newton–Raphson.
 * autoIterations: Distance Estimation Hybrid
 *   (scale soft floor + DE probe grid + local doubling until escapes stop).
 *   Scale-only formulas cannot pick an ideal maxiter.
 *
 * All orbit and derivative calculations use jampary's `Real(spec)` + `csqrAdd(spec)`
 * across every precision tier (`'f64'`, `'f64x2'`, `'f64x3'`, `'f64x4'`, `'fixed'`).
 */
import { Real, clone } from 'jampary';
import { csqrAdd } from 'jampary/mandel';
import { realFrom, cameraSpec, digitsForScale, toNumber } from './scale.js';
import { itersForScale } from './reference.js';

/**
 * Preallocated z²/w²/zw carriers for jampary's `csqrAdd(spec)` kernel.
 * Every orbit state gets its own so kernels never share scratch.
 */
function makeOrbit(spec, cx, cy) {
  const step = csqrAdd(spec);
  const zx = Real(spec);
  const zy = Real(spec);
  const xx = Real(spec);
  const yy = Real(spec);
  const xy = Real(spec);
  zx.from(0);
  zy.from(0);
  xx.from(0);
  yy.from(0);
  xy.from(0);
  return { step, zx, zy, xx, yy, xy, cx, cy };
}

/** Neighbors (4-connected) for local DE filament checks. */
const DE_NEIGHBORS = [[1, 0], [-1, 0], [0, 1], [0, -1]];

/** Shared scratch for `'f64'` DE probe updates (single-threaded CPU probing). */
const _deStepF64 = csqrAdd('f64');
const _deT0 = Real('f64');
const _deT1 = Real('f64');
const _deNdx = Real('f64');
const _deNdy = Real('f64');

/** One jampary `'f64'` grid per autoIterations call. Deep views bypass probing entirely. */
function createDEGrid(aim, n) {
  const spec = 'f64';
  const phi = aim.phi || 0;
  const cos = Math.cos(phi);
  const sin = Math.sin(phi);
  const win = alignWin(aim, spec);
  const size = n + 1;
  const probes = [];
  for (let j = 0; j < size; j++) {
    const fy = 1 - 2 * j / n;
    for (let i = 0; i < size; i++) {
      const fx = 2 * i / n - 1;
      const c = viewToComplex(win, fx, fy, cos, sin);
      probes.push({
        cx: c.x,
        cy: c.y,
        zx: Real.from(0, spec),
        zy: Real.from(0, spec),
        xx: Real.from(0, spec),
        yy: Real.from(0, spec),
        xy: Real.from(0, spec),
        dx: Real.from(0, spec),
        dy: Real.from(0, spec),
        ox: Real.from(0, spec),
        oy: Real.from(0, spec),
        brentPow: 1,
        brentLam: 0,
        iter: 0,
        escaped: false,
        interior: false,
        dist: 0,
      });
    }
  }
  return { size, probes, pixelSpacing: 2 * Math.abs(toNumber(aim.hx)) / n, budget: 0, peak: 0 };
}

// Unfinished probes keep z, dz/dc, and iter count so increasing the budget
// never replays an orbit or changes its DE.
function advanceDEGrid(grid, maxIters) {
  for (const probe of grid.probes) {
    if (probe.escaped || probe.interior || probe.iter >= maxIters) continue;
    const escapedAt = advanceProbe(probe, probe.iter, maxIters);
    if (escapedAt > grid.peak) grid.peak = escapedAt;
  }
  grid.budget = maxIters;
}

/** Advance only a subset of probe indices (used for filament-candidate doubling). */
function advanceDEProbes(grid, indices, maxIters) {
  for (let k = 0; k < indices.length; k++) {
    const probe = grid.probes[indices[k]];
    if (probe.escaped || probe.interior || probe.iter >= maxIters) continue;
    const escapedAt = advanceProbe(probe, probe.iter, maxIters);
    if (escapedAt > grid.peak) grid.peak = escapedAt;
  }
  grid.budget = maxIters;
}

/**
 * Indices of unescaped probes that border a very-close exterior (filament tile).
 * True deep interior next to a smooth boundary is filtered out later: we only
 * keep doubling when a higher budget makes such a candidate escape.
 */
function filamentCandidates(grid, distThresh) {
  const { size, probes } = grid;
  /** @type {number[]} */
  const out = [];
  for (let j = 0; j < size; j++) {
    for (let i = 0; i < size; i++) {
      const idx = j * size + i;
      if (probes[idx].escaped) continue;
      for (const [di, dj] of DE_NEIGHBORS) {
        const ni = i + di;
        const nj = j + dj;
        if (ni < 0 || nj < 0 || ni >= size || nj >= size) continue;
        const neighbor = probes[nj * size + ni];
        if (neighbor.escaped && neighbor.dist < distThresh) {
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
  const cap = opts.maxIters != null ? opts.maxIters : Infinity;
  const minIters = opts.minIters != null ? opts.minIters : 2048;
  const pixels = opts.pixels != null ? opts.pixels : undefined;
  const scaleFloor = itersForScale(aim.hx, { minIters, maxIters: cap, pixels });
  const seed = opts.seedIters != null ? Math.floor(opts.seedIters) : 0;
  let n = Math.max(minIters, scaleFloor, seed);
  const hxN = Math.abs(toNumber(aim.hx));
  // Deep zoom: skip f64 Mandelbrot probes (would require multi-limb Real DE).
  // Scale floor + optional scout/escaped peak headroom (no permanent ratchet).
  if (!(hxN > 1e-12)) {
    const peak = opts.peakHint != null ? Number(opts.peakHint) : 0;
    if (peak > 0 && Number.isFinite(peak)) {
      n = Math.max(n, Math.floor(peak * 1.25));
    }
    return Math.max(minIters, Math.min(cap, Math.floor(n)));
  }

  const maxDoubles = opts.maxDoubles != null ? opts.maxDoubles : 8;
  // DE below this fraction of probe spacing ⇒ filament through the tile.
  const deFrac = opts.deFrac != null ? opts.deFrac : 0.5;

  let budget = Math.min(cap, Math.floor(n));
  const divisions = opts.grid ?? 8;
  if (!Number.isFinite(hxN) || !Number.isInteger(divisions) || divisions <= 0) {
    return Math.max(minIters, Math.min(cap, budget));
  }
  const grid = createDEGrid(aim, divisions);
  advanceDEGrid(grid, budget);

  // All probes "interior": may be under-iterated detail. Probe-double until
  // something escapes; if nothing ever does, keep the scale-floor budget.
  if (!grid.peak) {
    const floor = budget;
    for (let pass = 0; pass < maxDoubles; pass++) {
      const next = Math.min(cap, budget * 2);
      if (next <= budget) break;
      advanceDEGrid(grid, next);
      budget = next;
      if (grid.peak) break;
    }
    if (!grid.peak) {
      return Math.max(minIters, Math.min(cap, floor));
    }
  }

  // Honor escaped-probe peak (with light headroom).
  const withHeadroom = Math.min(cap, Math.floor(grid.peak * 1.25));
  if (withHeadroom > budget) {
    budget = withHeadroom;
    advanceDEGrid(grid, budget);
  }

  for (let pass = 0; pass < maxDoubles; pass++) {
    const thresh = grid.pixelSpacing * deFrac;
    const cands = filamentCandidates(grid, thresh);
    if (cands.length === 0) break;

    const next = Math.min(cap, budget * 2);
    if (next <= budget) break;

    advanceDEProbes(grid, cands, next);
    // Only commit the higher budget if a filament candidate escaped.
    if (!cands.some((idx) => grid.probes[idx].escaped)) break;

    budget = next;
  }

  return Math.max(minIters, budget);
}

function alignWin(aim, spec) {
  return {
    x: typeof spec === 'string' ? Real.from(aim.x, spec) : realFrom(aim.x, spec),
    y: typeof spec === 'string' ? Real.from(aim.y, spec) : realFrom(aim.y, spec),
    hx: typeof spec === 'string' ? Real.from(aim.hx, spec) : realFrom(aim.hx, spec),
    hy: typeof spec === 'string'
      ? Real.from(aim.hy != null ? aim.hy : aim.hx, spec)
      : realFrom(aim.hy != null ? aim.hy : aim.hx, spec),
  };
}

/** Same clip↔complex map as the compute shader / overlay. */
function viewToComplex(win, fx, fy, cos, sin) {
  const zx = clone(win.hx).mulNumber(fx);
  const zy = clone(win.hy).mulNumber(fy);
  return {
    x: clone(win.x).add(clone(zx).mulNumber(cos).sub(clone(zy).mulNumber(sin))),
    y: clone(win.y).add(clone(zx).mulNumber(sin).add(clone(zy).mulNumber(cos))),
  };
}

/**
 * Mandelbrot DE probe using jampary `'f64'` `Real` + `csqrAdd('f64')` with
 * running derivative for exterior DE and Brent cycle detection:
 *   z ← z²+c,  dz ← 2 z dz + 1  (dz₀ = 0)
 *   d ≈ |z| ln|z| / |dz|  when escaped
 */
function advanceProbe(probe, start, maxIters) {
  if (probe.escaped || probe.interior) return 0;
  const { cx, cy, zx, zy, xx, yy, xy, dx, dy, ox, oy } = probe;
  let { brentPow, brentLam } = probe;
  for (let i = start; i < maxIters; i++) {
    const r2 = xx.toNumber() + yy.toNumber();
    if (r2 > 256) {
      const absZ = Math.sqrt(r2);
      const absDz = Math.hypot(dx.toNumber(), dy.toNumber());
      probe.dist = absDz > 0 ? (absZ * Math.log(absZ)) / absDz : Infinity;
      probe.escaped = true;
      probe.iter = i;
      return i;
    }
    // dz ← 2 z dz + 1
    Real.mul(zx, dx, _deT0);
    Real.mul(zy, dy, _deT1);
    _deNdx.copy(_deT0).sub(_deT1).mulNumber(2).addNumber(1);
    Real.mul(zx, dy, _deT0);
    Real.mul(zy, dx, _deT1);
    _deNdy.copy(_deT0).add(_deT1).mulNumber(2);
    dx.copy(_deNdx);
    dy.copy(_deNdy);
    _deStepF64(zx, zy, xx, yy, xy, cx, cy);

    // Brent cycle detection catches attracting interior orbits quickly.
    if (
      brentLam > 0
      && Math.abs(zx.toNumber() - ox.toNumber()) < 1e-14
      && Math.abs(zy.toNumber() - oy.toNumber()) < 1e-14
    ) {
      probe.interior = true;
      probe.iter = i + 1;
      return 0;
    }
    brentLam++;
    if (brentLam === brentPow) {
      ox.copy(zx);
      oy.copy(zy);
      brentPow <<= 1;
      brentLam = 0;
    }
  }
  probe.brentPow = brentPow;
  probe.brentLam = brentLam;
  probe.iter = maxIters;
  return 0;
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

function estimatePeriodReal(Cx, Cy, maxIters, spec) {
  const cx = Real.from(Cx, spec);
  const cy = Real.from(Cy, spec);
  const o = makeOrbit(spec, cx, cy);
  const r2s = new Float64Array(maxIters + 1);
  let best = Infinity;
  let bestN = 1;
  let nDone = 0;
  for (let n = 1; n <= maxIters; n++) {
    o.step(o.zx, o.zy, o.xx, o.yy, o.xy, cx, cy);
    const fx = o.zx.toNumber();
    const fy = o.zy.toNumber();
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

function dwellReal(Cx, Cy, maxIters, spec) {
  const cx = Real.from(Cx, spec);
  const cy = Real.from(Cy, spec);
  const o = makeOrbit(spec, cx, cy);
  for (let n = 1; n <= maxIters; n++) {
    o.step(o.zx, o.zy, o.xx, o.yy, o.xy, cx, cy);
    const fx = o.zx.toNumber();
    const fy = o.zy.toNumber();
    const r2 = fx * fx + fy * fy;
    if (!(r2 <= 256) || !Number.isFinite(r2)) return n;
  }
  return maxIters;
}

function orbitResidualReal(x, y, period, spec) {
  const cx = Real.from(x, spec);
  const cy = Real.from(y, spec);
  const o = makeOrbit(spec, cx, cy);
  for (let i = 0; i < period; i++) {
    o.step(o.zx, o.zy, o.xx, o.yy, o.xy, cx, cy);
  }
  return Math.hypot(o.zx.toNumber(), o.zy.toNumber());
}

/**
 * Newton–Raphson on f_c^p(0) = 0 with jampary `Real(spec)` + `csqrAdd(spec)`.
 * z ← z² + c, dz/dc ← 2 z dz/dc + 1, then c ← c − z_p / z_p′.
 */
function newtonNucleusReal(Cx, Cy, period, spec, maxSteps, stepTol) {
  const x = Real.from(Cx, spec);
  const y = Real.from(Cy, spec);
  const zx = Real(spec);
  const zy = Real(spec);
  const dx = Real(spec);
  const dy = Real(spec);
  const ndx = Real(spec);
  const ndy = Real(spec);
  const t0 = Real(spec);
  const t1 = Real(spec);
  const sx = Real(spec);
  const sy = Real(spec);
  const denom = Real(spec);
  const step = csqrAdd(spec);
  const xx = Real(spec);
  const yy = Real(spec);
  const xy = Real(spec);
  for (let s = 0; s < maxSteps; s++) {
    zx.from(0);
    zy.from(0);
    dx.from(0);
    dy.from(0);
    // Squares restart with z = 0 (the kernel carries them between steps).
    xx.from(0);
    yy.from(0);
    xy.from(0);
    let diverged = false;
    for (let i = 0; i < period; i++) {
      Real.mul(zx, dx, t0);
      Real.mul(zy, dy, t1);
      ndx.copy(t0).sub(t1).mulNumber(2).addNumber(1);
      Real.mul(zx, dy, t0);
      Real.mul(zy, dx, t1);
      ndy.copy(t0).add(t1).mulNumber(2);
      step(zx, zy, xx, yy, xy, x, y);
      dx.copy(ndx);
      dy.copy(ndy);
      const mag = zx.toNumber() * zx.toNumber() + zy.toNumber() * zy.toNumber();
      if (!Number.isFinite(mag) || mag > 1e12) {
        diverged = true;
        break;
      }
    }
    if (diverged) return null;
    denom.copy(dx).sqr();
    t0.copy(dy).sqr();
    denom.add(t0);
    if (denom.isZero()) return null;
    sx.copy(zx).mul(dx);
    t0.copy(zy).mul(dy);
    sx.add(t0).div(denom);
    sy.copy(zy).mul(dx);
    t0.copy(zx).mul(dy);
    sy.sub(t0).div(denom);
    const stepLen = Math.hypot(sx.toNumber(), sy.toNumber());
    if (!Number.isFinite(stepLen) || stepLen > 64) return null;
    x.sub(sx);
    y.sub(sy);
    if (stepLen <= stepTol) break;
  }
  const residual = orbitResidualReal(x, y, period, spec);
  if (!(residual < 1e-3)) return null;
  return { x, y, period, residual };
}

function viewUnitOffset(aim, x, y, spec) {
  const hx = realFrom(aim.hx, spec);
  const hy = realFrom(aim.hy != null ? aim.hy : aim.hx, spec);
  const dx = toNumber(clone(realFrom(x, spec)).sub(realFrom(aim.x, spec)).div(hx));
  const dy = toNumber(clone(realFrom(y, spec)).sub(realFrom(aim.y, spec)).div(hy));
  if (!Number.isFinite(dx) || !Number.isFinite(dy)) return Infinity;
  const phi = aim.phi || 0;
  const cos = Math.cos(phi);
  const sin = Math.sin(phi);
  const fx = dx * cos + dy * sin;
  const fy = -dx * sin + dy * cos;
  return Math.hypot(fx, fy);
}

function pickNucleus(candidates, aim, spec) {
  if (!candidates.length) return null;
  let bestInside = null;
  let bestNear = null;
  let bestAny = null;
  for (const c of candidates) {
    const d = viewUnitOffset(aim, c.x, c.y, spec);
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
  const hxN = Math.abs(toNumber(aim.hx));
  const shallow = Number.isFinite(hxN) && hxN > 1e-10;
  const camSpec = cameraSpec(aim.hx, Math.max(16, (digits | 0) + 8));
  const workSpec = shallow ? 'f64' : camSpec;
  const phi = aim.phi || 0;
  const cos = Math.cos(phi);
  const sin = Math.sin(phi);
  const win = alignWin(aim, workSpec);
  const probes = [];
  const found = [];

  const grid = shallow ? 5 : 3;
  const rankCap = Math.min(maxIters, shallow ? 4096 : 2048);
  const periodCap = Math.min(maxIters, shallow ? 50000 : 20000);
  const shouldAbort = opts.shouldAbort;
  const seeds = [];
  for (let j = 0; j < grid; j++) {
    for (let i = 0; i < grid; i++) {
      if (shouldAbort && shouldAbort()) return null;
      const fy = 1 - 2 * j / (grid - 1);
      const fx = 2 * i / (grid - 1) - 1;
      const p = viewToComplex(win, fx, fy, cos, sin);
      probes.push({ x: realFrom(p.x, camSpec), y: realFrom(p.y, camSpec) });
      seeds.push({
        Cx: p.x,
        Cy: p.y,
        dwell: dwellReal(p.x, p.y, rankCap, workSpec),
        center: i === ((grid / 2) | 0) && j === ((grid / 2) | 0),
      });
    }
  }
  seeds.sort((a, b) => (b.dwell - a.dwell) || (b.center - a.center));
  const stepTol = shallow
    ? Math.max(1e-14, hxN * 1e-8)
    : (Number.isFinite(hxN) ? Math.max(0, hxN * 1e-6) : 0);
  const maxSteps = shallow ? 32 : 16;
  const maxFound = shallow ? 3 : 2;
  const tried = Math.min(shallow ? 4 : 3, seeds.length);
  for (let s = 0; s < tried; s++) {
    if (shouldAbort && shouldAbort()) return null;
    const seed = seeds[s];
    const est = estimatePeriodReal(seed.Cx, seed.Cy, periodCap, workSpec);
    for (const period of est.periods) {
      if (shouldAbort && shouldAbort()) return null;
      if (!(period >= 1)) continue;
      const nuc = newtonNucleusReal(seed.Cx, seed.Cy, period, workSpec, maxSteps, stepTol);
      if (nuc) {
        found.push({
          x: realFrom(nuc.x, camSpec),
          y: realFrom(nuc.y, camSpec),
          period: nuc.period,
          residual: nuc.residual,
        });
      }
    }
    if (found.length >= maxFound) break;
  }

  const picked = pickNucleus(found, aim, camSpec);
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
    x: realFrom(aim.x, camSpec),
    y: realFrom(aim.y, camSpec),
    method: 'newton',
    peakIters: 0,
    probes,
  };
}
