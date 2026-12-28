/**
 * Autopilot targeting: coarse escape-time grid, score the set boundary,
 * return a complex point to steer the dive toward.
 *
 * Uses jampary `Real(spec)` + `csqrAdd(spec)` across all scales (`'f64'` at
 * shallow scales, wide `Real` at deep scales).
 */
import { Real, clone } from 'jampary';
import { csqrAdd } from 'jampary/mandel';
import {
  realFrom, cameraSpec, digitsForScale, negLog10Abs, toNumber,
} from './scale.js';

/**
 * Preallocated z²/w²/zw carriers for jampary's `csqrAdd(spec)` kernel.
 * Every orbit gets its own so kernels never share scratch.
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

/** −log10 zoom increase required before picking a new target. */
export const AUTOPILOT_LOG_STEP = 0.7;

const GRID = 11;
const COVERAGE = 0.52;
const FLOAT_HX_MIN = 1e-13;
const SAMPLE_ITER_MAX = 2400;

/**
 * Iteration budget for the probe grid. Kept below typical render iters so the
 * shallow-dwell cut (`iter * 0.22`) still leaves boundary candidates at home zoom.
 *
 * @param {number} [_currentIters] unused; kept for call-site compatibility
 * @param {*} [hx] view half-width (number or jampary Real)
 */
export function sampleItersForAutopilot(_currentIters, hx) {
  const lg = hx != null ? negLog10Abs(hx) : null;
  const depth = lg != null && Number.isFinite(lg) ? Math.max(0, lg) : 0;
  // Base 320 at home scale; +100 per decade of zoom; hard cap SAMPLE_ITER_MAX.
  return Math.min(SAMPLE_ITER_MAX, Math.max(320, Math.round(320 + depth * 100)));
}

function escapeReal(Cx, Cy, maxIters, spec) {
  const cx = Real.from(Cx, spec);
  const cy = Real.from(Cy, spec);
  const o = makeOrbit(spec, cx, cy);
  for (let i = 0; i < maxIters; i++) {
    const fx = o.zx.toNumber();
    const fy = o.zy.toNumber();
    if (fx * fx + fy * fy >= 256) return i;
    o.step(o.zx, o.zy, o.xx, o.yy, o.xy, cx, cy);
  }
  return maxIters;
}

/**
 * Grid cell → view-normalized (fx, fy) in [-coverage, coverage]
 * (±1 = view edge, same as probe / shader clip space).
 */
function gridFxFy(x, y, cols, rows, coverage) {
  const fx = (2 * x / (cols - 1) - 1) * coverage;
  const fy = (1 - 2 * y / (rows - 1)) * coverage;
  return { fx, fy };
}

function mapFxFy(win, fx, fy, cos, sin) {
  const zx = clone(win.hx).mulNumber(fx);
  const zy = clone(win.hy).mulNumber(fy);
  return {
    x: clone(win.x).add(clone(zx).mulNumber(cos).sub(clone(zy).mulNumber(sin))),
    y: clone(win.y).add(clone(zx).mulNumber(sin).add(clone(zy).mulNumber(cos))),
  };
}

function sampleAt(fx, fy, maxIters, win, cos, sin, workSpec) {
  const c = mapFxFy(win, fx, fy, cos, sin);
  return escapeReal(c.x, c.y, maxIters, workSpec);
}

/**
 * Pick a high-detail Mandelbrot boundary point inside the current view.
 *
 * @param {{ x, y, hx, hy, phi?: number }} aim
 * @param {{ maxIter?: number, cols?: number, rows?: number, coverage?: number }} [opts]
 * @returns {{ x, y, score: number } | null}
 */
export function acquireAutopilotTarget(aim, opts = {}) {
  const cols = opts.cols != null ? opts.cols : GRID;
  const rows = opts.rows != null ? opts.rows : GRID;
  const coverage = opts.coverage != null ? opts.coverage : COVERAGE;
  const iter = opts.maxIter != null
    ? opts.maxIter
    : sampleItersForAutopilot(1000, aim.hx);

  const phi = aim.phi || 0;
  const cos = Math.cos(phi);
  const sin = Math.sin(phi);
  const dig = Math.max(2, digitsForScale(aim.hx) | 0);
  const camSpec = cameraSpec(aim.hx, dig);
  const hxN = Math.abs(toNumber(aim.hx));
  const workSpec = Number.isFinite(hxN) && hxN > FLOAT_HX_MIN ? 'f64' : camSpec;
  const win = {
    x: typeof workSpec === 'string' ? Real.from(aim.x, workSpec) : realFrom(aim.x, workSpec),
    y: typeof workSpec === 'string' ? Real.from(aim.y, workSpec) : realFrom(aim.y, workSpec),
    hx: typeof workSpec === 'string' ? Real.from(aim.hx, workSpec) : realFrom(aim.hx, workSpec),
    hy: typeof workSpec === 'string'
      ? Real.from(aim.hy != null ? aim.hy : aim.hx, workSpec)
      : realFrom(aim.hy != null ? aim.hy : aim.hx, workSpec),
  };

  const shouldAbort = opts.shouldAbort;
  const values = new Float64Array(cols * rows);
  for (let y = 0; y < rows; y++) {
    if (shouldAbort && shouldAbort()) return null;
    for (let x = 0; x < cols; x++) {
      const { fx, fy } = gridFxFy(x, y, cols, rows, coverage);
      values[y * cols + x] = sampleAt(fx, fy, iter, win, cos, sin, workSpec);
    }
  }

  let best = null;
  for (let y = 1; y < rows - 1; y++) {
    for (let x = 1; x < cols - 1; x++) {
      const v = values[y * cols + x];
      // Prefer deep boundary: reject quick escapes so we dive into high-dwell filaments.
      if (v >= iter * 0.997 || v < Math.max(40, iter * 0.22)) continue;

      let localMin = Infinity;
      let localMax = -Infinity;
      let inside = 0;
      let escaped = 0;
      for (let oy = -1; oy <= 1; oy++) {
        for (let ox = -1; ox <= 1; ox++) {
          const q = values[(y + oy) * cols + x + ox];
          localMin = Math.min(localMin, q);
          localMax = Math.max(localMax, q);
          if (q >= iter * 0.997) inside += 1;
          else escaped += 1;
        }
      }

      const gradient = Math.min(1, (localMax - localMin) / Math.max(20, iter * 0.4));
      const dwell = Math.min(1, v / (iter * 0.82));
      const mixed = inside > 0 && escaped > 0 ? 1 : 0;
      const dx = (x / (cols - 1) - 0.5) * 2;
      const dy = (y / (rows - 1) - 0.5) * 2;
      const centerBias = 1 - Math.min(1, Math.hypot(dx, dy)) * 0.06;
      const score = (mixed * 0.9 + gradient * 0.45 + dwell * 2.1) * centerBias;

      if (!best || score > best.score) {
        const { fx, fy } = gridFxFy(x, y, cols, rows, coverage);
        best = { score, fx, fy, v, x, y };
      }
    }
  }

  if (!best) return null;

  // Local refine: sample around the winning cell for a sharper aim point.
  const cellFx = (2 / (cols - 1)) * coverage;
  const cellFy = (2 / (rows - 1)) * coverage;
  let refined = best;
  let refScore = best.v / iter;
  for (let ry = -2; ry <= 2; ry++) {
    for (let rx = -2; rx <= 2; rx++) {
      const fx = best.fx + rx * cellFx * 0.18;
      const fy = best.fy + ry * cellFy * 0.18;
      const v = sampleAt(fx, fy, iter, win, cos, sin, workSpec);
      if (v >= iter * 0.997 || v < iter * 0.24) continue;
      // Stronger dwell preference when refining aim inside the winning cell.
      const score = v / iter * 1.35 - 0.008 * Math.hypot(rx, ry);
      if (score > refScore) {
        refScore = score;
        refined = { ...best, fx, fy, v };
      }
    }
  }

  const camWin = {
    x: realFrom(aim.x, camSpec),
    y: realFrom(aim.y, camSpec),
    hx: realFrom(aim.hx, camSpec),
    hy: realFrom(aim.hy != null ? aim.hy : aim.hx, camSpec),
  };
  const point = mapFxFy(camWin, refined.fx, refined.fy, cos, sin);
  return { x: point.x, y: point.y, score: best.score };
}
