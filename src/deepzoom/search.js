/**
 * Reference-point search for deep-zoom Mandelbrot.
 *
 * searchOriginNewtonRaphson: nucleus of a nearby hyperbolic component via Newton–Raphson.
 *
 * All orbit and derivative calculations use jampary's `Real(spec)` + `csqrAdd(spec)`
 * across every precision tier (`'f64'`, `'f64x2'`, `'f64x3'`, `'f64x4'`, `'fixed'`).
 */
import { Real, clone } from 'jampary';
import { csqrAdd } from 'jampary/mandel';
import { realFrom, cameraSpec, digitsForScale, toNumber } from './scale.js';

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
