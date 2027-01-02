/**
 * High-precision Mandelbrot reference orbit (jampary Real → float storage).
 *
 * orbit[0] = Z_1 = C (not Z_0 = 0).
 *   Z_0 = 0,  Z_{m+1} = Z_m^2 + C
 *
 * GPU packing is double-single vec4 per sample: (x_hi, y_hi, x_lo, y_lo).
 * All precision tiers ('f64', 'f64x2', 'f64x3', 'f64x4', 'fixed') are dispatched
 * natively by jampary's `Real(spec)` and `csqrAdd(spec)`.
 */
import { Real, clone } from 'jampary';
import { csqrAdd, mandelOrbit, mandelNewtonEval } from 'jampary/mandel';
import {
  digitsForScale, negLog10Abs, toNumber, realFrom,
} from './scale.js';

function C(x, y = 0) {
  return { x: realFrom(x), y: realFrom(y) };
}

/**
 * Threshold below which orbit samples Z_m are packed in f32e tiny-Z format
 * inside orbit[i].zw (just above f32's 2^-126 normal floor, avoiding FTZ flush).
 */
const TINY_Z_EXP = -124;
const TINY_Z_ABS = 2 ** TINY_Z_EXP;
const TINY_Z_PREFILTER = 2 ** (TINY_Z_EXP + 1); // 2× guard for f64 rounding near threshold
// |zx|,|zy| < TINY_Z_PREFILTER => zx² + zy² < 2 * TINY_Z_PREFILTER² = 2^-245 (normal in f64).
const TINY_Z_PREFILTER_SQ = 2 * TINY_Z_PREFILTER * TINY_Z_PREFILTER;
const TINY_Z_MAX_NEG_EXP = 16383; // 14-bit unsigned magnitude → down to 2^-16383
const POST_BAILOUT = 10;

const _fxX = { m: 0, e: 0 };
const _fxY = { m: 0, e: 0 };

/**
 * Encode a tiny non-zero complex sample (mx, my) * 2^e (with e <= -1, |mx|,|my| < 1)
 * as two guaranteed-normal f32 bit patterns (u0, u1):
 *   u0: [sign_x:1][64 + ((-e) & 127):8][|mx|_23:23]
 *   u1: [sign_y:1][64 + (((-e) >> 7) & 127):8][|my|_23:23]
 * Exponent bytes stay in [64, 191] so stored f32s are never 0, subnormal, Inf, or NaN.
 */
function encodeTinyZWords(negX, qx, negY, qy, e) {
  let ee = e;
  let rx = qx;
  let ry = qy;
  if (rx >= 0x800000 || ry >= 0x800000) {
    ee += 1;
    rx >>>= 1;
    ry >>>= 1;
  }
  const negE = Math.max(1, Math.min(TINY_Z_MAX_NEG_EXP, -ee));
  const exp0 = 64 + (negE & 127);
  const exp1 = 64 + ((negE >>> 7) & 127);
  const u0 = (((negX ? 1 : 0) << 31) | (exp0 << 23) | (rx & 0x7fffff)) >>> 0;
  const u1 = (((negY ? 1 : 0) << 31) | (exp1 << 23) | (ry & 0x7fffff)) >>> 0;
  return [u0, u1];
}

/** Fallback tiny-Z encoder from f64 when ref.tinyZ is absent. */
function encodeTinyZFloat(zx, zy) {
  const ax = Math.abs(zx);
  const ay = Math.abs(zy);
  const m = ax > ay ? ax : ay;
  if (!(m > 0 && m < TINY_Z_ABS)) return null;
  const e = Math.floor(Math.log2(m)) + 1; // m ∈ [2^(e-1), 2^e)
  const scale = 2 ** (23 - e);
  const qx = Math.round(ax * scale);
  const qy = Math.round(ay * scale);
  return encodeTinyZWords(zx < 0, qx, zy < 0, qy, e);
}

/**
 * Tiny-Z encoder directly from jampary `Real.frexp` (handles sub-f64 down to 2^-16383
 * across every jampary backend tier without raw BigInt access).
 */
function encodeTinyZReal(zx, zy) {
  zx.frexp(_fxX);
  zy.frexp(_fxY);
  const ax = Math.abs(_fxX.m);
  const ay = Math.abs(_fxY.m);
  if (ax === 0 && ay === 0) return null;
  let e;
  if (ax === 0) e = _fxY.e;
  else if (ay === 0) e = _fxX.e;
  else e = _fxX.e > _fxY.e ? _fxX.e : _fxY.e;
  if (e > TINY_Z_EXP) return null;
  const dx = _fxX.e - e;
  const dy = _fxY.e - e;
  const qx = ax === 0 || dx < -30 ? 0 : Math.round(ax * (2 ** (23 + dx)));
  const qy = ay === 0 || dy < -30 ? 0 : Math.round(ay * (2 ** (23 + dy)));
  return encodeTinyZWords(_fxX.m < 0, qx, _fxY.m < 0, qy, e);
}

function orbitReal(v, spec) {
  return Real.from(v, spec);
}

/**
 * jampary's `csqrAdd(spec)` returns a kernel that carries z², w² and z·w
 * between calls, so each state keeps its own preallocated squares.
 */
function makeStepper(spec) {
  const step = csqrAdd(spec);
  const xx = Real(spec);
  const yy = Real(spec);
  const xy = Real(spec);
  function seed(zx, zy) {
    Real.mul(zx, zx, xx);
    Real.mul(zy, zy, yy);
    Real.mul(zx, zy, xy);
  }
  function advance(zx, zy, cx, cy) {
    const xh = zx.toNumber();
    const yh = zy.toNumber();
    if (xh > 1e100 || xh < -1e100 || yh > 1e100 || yh < -1e100) {
      zx.from(xh * xh - yh * yh + cx.toNumber());
      zy.from(2 * xh * yh + cy.toNumber());
      seed(zx, zy);
      return;
    }
    step(zx, zy, xx, yy, xy, cx, cy);
  }
  return { step, xx, yy, xy, seed, advance };
}

/**
 * Full-orbit escape lognu with jampary `Real` + `csqrAdd(spec)` (no stored orbit).
 * Bailout |Z|² ≥ 256 and lognu = log(nu+1)·5, matching the CPU oracle / shader.
 *
 * @param {*} Cx
 * @param {*} Cy
 * @param {number} maxIters
 * @param {number} digits
 * @param {(n: number, limit: number) => void} [onProgress] called every 256 steps
 * @returns {{ escaped: boolean, n: number, lognu: number, capped: boolean }}
 */
export function mandelbrotLognu(Cx, Cy, maxIters, digits, onProgress) {
  const spec = Math.max(2, digits | 0);
  const cx = orbitReal(Cx, spec);
  const cy = orbitReal(Cy, spec);
  const zx = Real.from(0, spec);
  const zy = Real.from(0, spec);
  const step = makeStepper(spec);
  step.seed(zx, zy);
  const rawStep = step.step;
  const { xx, yy, xy } = step;

  const limit = maxIters | 0;
  for (let n = 0; n < limit; n++) {
    if (onProgress && (n & 255) === 0) onProgress(n, limit);
    const zxh = zx.toNumber();
    const zyh = zy.toNumber();
    let zzN = zxh * zxh + zyh * zyh;
    if (zzN >= 256) {
      if (!(zzN === zzN) || !Number.isFinite(zzN)) zzN = 256 * 4;
      zzN = Math.min(zzN, 1e30);
      const nu = n - Math.log2(Math.log2(Math.max(zzN, 1.0001))) + 4;
      const lognu = Math.log(nu + 1) * 5;
      return { escaped: true, n, lognu, capped: false };
    }
    rawStep(zx, zy, xx, yy, xy, cx, cy);
  }
  return { escaped: false, n: limit, lognu: 0, capped: true };
}

/** Orbit state restarting from z = 0 at the same c (squares start cleared). */
function freshState(spec, cx, cy) {
  const zx = Real.from(0, spec);
  const zy = Real.from(0, spec);
  const step = makeStepper(spec);
  step.seed(zx, zy);
  return { spec, cx, cy, zx, zy, step };
}

function initOrbitState(Cx, Cy, digits) {
  const spec = Math.max(2, digits | 0);
  const cx = orbitReal(Cx, spec);
  const cy = orbitReal(Cy, spec);
  const zx = clone(cx);
  const zy = clone(cy);
  const step = makeStepper(spec);
  step.seed(zx, zy);
  return {
    spec, cx, cy, zx, zy, step,
    attracting: false, attractingPeriod: 0,
  };
}

function cloneState(prev) {
  const { spec, cx, cy } = prev;
  const zx = clone(prev.zx);
  const zy = clone(prev.zy);
  const step = makeStepper(spec);
  step.seed(zx, zy);
  return {
    spec, cx, cy, zx, zy, step,
    attracting: !!prev.attracting,
    attractingPeriod: prev.attractingPeriod || 0,
  };
}

/**
 * Fatou multiplier verification for a candidate cycle period p ending at index `endIdx`:
 * an orbit is attracting (true interior) iff |∏_{k=0}^{p-1} 2·Z_{endIdx-p+k}| < 1.
 * Repelling/Misiurewicz orbits have |λ| > 1 and are never falsely marked interior.
 */
function verifyAttractingCycle(Zxa, Zya, endIdx, p) {
  if (!(p >= 1) || endIdx - p < 0 || p > 16384) return false;
  let logMul = 0;
  for (let k = endIdx - p + 1; k <= endIdx; k++) {
    const r2 = Zxa[k] * Zxa[k] + Zya[k] * Zya[k];
    if (!(r2 > 0)) return true; // superattracting critical cycle (|λ| = 0)
    logMul += 0.5 * Math.log(4 * r2);
    if (logMul > 32) return false;
  }
  return logMul < -1e-4;
}

/**
 * Post-loop attracting-cycle check for shallow views (`spec <= 26`).
 *
 * Kept out of the hot orbit loop (zero per-iteration cost) and restricted to
 * shallow depths where f64 separation `< 1e-13` cannot falsely collide with
 * an ancestor deep minibrot (at deep zoom, true interiors are already detected
 * by exact full-precision `findPeriodicNucleus`).
 */
function detectShallowAttractingCycle(Zxa, Zya, M, spec) {
  if (spec > 26 || M < 64) return 0;
  const end = M - 1;
  const ex = Zxa[end];
  const ey = Zya[end];
  if (ex * ex + ey * ey >= 4) return 0;
  const maxP = Math.min(4096, end >> 1);
  for (let p = 1; p <= maxP; p++) {
    const px = Zxa[end - p];
    const py = Zya[end - p];
    if (Math.abs(ex - px) < 1e-13 && Math.abs(ey - py) < 1e-13) {
      if (
        end >= 2 * p
        && Math.abs(px - Zxa[end - 2 * p]) < 1e-10
        && Math.abs(py - Zya[end - 2 * p]) < 1e-10
        && verifyAttractingCycle(Zxa, Zya, end, p)
      ) {
        return p;
      }
    }
  }
  return 0;
}

function runPostBailout(st, Zxa, Zya, start, nMax, tinyZ, shouldAbort) {
  const { cx, cy, zx, zy, step } = st;
  let M = start;
  if (start >= nMax) return { M, tinyZ, aborted: false };
  for (let i = start; i < nMax; i++) {
    if (shouldAbort && (i & 4095) === 0 && shouldAbort()) {
      return { M, tinyZ, aborted: true };
    }
    const zxh = zx.toNumber();
    const zyh = zy.toNumber();
    Zxa[i] = zxh;
    Zya[i] = zyh;
    const z2 = zxh * zxh + zyh * zyh;
    if (z2 < TINY_Z_PREFILTER_SQ && !(zx.isZero() && zy.isZero())) {
      const words = encodeTinyZReal(zx, zy);
      if (words) {
        if (!tinyZ) tinyZ = new Map();
        tinyZ.set(i, words);
      }
    }
    M = i + 1;
    if (i + 1 >= nMax || !(z2 < 1e100)) break;
    step.advance(zx, zy, cx, cy);
  }
  return { M, tinyZ, aborted: false };
}

function runOrbit(st, Zxa, Zya, start, maxIters, escapeR2, tinyZ, shouldAbort) {
  const { spec, cx, cy, zx, zy, step } = st;
  const res = mandelOrbit({
    cx,
    cy,
    zx,
    zy,
    Zxa,
    Zya,
    start,
    maxIters,
    escapeR2,
    tinyR2: TINY_Z_PREFILTER_SQ,
    onTiny: (i, ozx, ozy) => {
      const words = encodeTinyZReal(ozx, ozy);
      if (words) {
        if (!tinyZ) tinyZ = new Map();
        tinyZ.set(i, words);
      }
    },
    shouldAbort,
    xx: step.xx,
    yy: step.yy,
    xy: step.xy,
    spec,
  });

  let M = res.M;
  const escaped = res.escaped;
  let aborted = res.aborted;
  if (!aborted && escaped) {
    const tailMax = Math.min(maxIters, M + POST_BAILOUT);
    const tail = runPostBailout(st, Zxa, Zya, M, tailMax, tinyZ, shouldAbort);
    M = tail.M;
    tinyZ = tail.tinyZ;
    aborted = tail.aborted;
  }

  let attracting = !!st.attracting;
  let attractingPeriod = st.attractingPeriod || 0;
  if (!aborted && !escaped && !attracting) {
    const p = detectShallowAttractingCycle(Zxa, Zya, M, spec);
    if (p > 0) {
      attracting = true;
      attractingPeriod = p;
    }
  }
  st.attracting = attracting;
  st.attractingPeriod = attractingPeriod;
  return { M, tinyZ, state: st, escaped, attracting, attractingPeriod, aborted };
}

function stepTolForSpec(spec, viewR) {
  if (spec <= 26) return 1e-31;
  if (spec <= 41) return Math.max(1e-45, viewR * 1e-10);
  if (spec <= 56) return Math.max(1e-60, viewR * 1e-10);
  return Math.max(1e-300, viewR * 1e-12);
}

function initNewton(seedOrigin, viewAim, digits, viewR) {
  const workDigits = digits > 56 ? digits + 10 : digits;
  const spec = Math.max(2, workDigits | 0);
  return {
    spec,
    cx: orbitReal(seedOrigin.x, spec),
    cy: orbitReal(seedOrigin.y, spec),
    ox: orbitReal(viewAim.x, spec),
    oy: orbitReal(viewAim.y, spec),
    stepTol: stepTolForSpec(spec, viewR),
  };
}

function newtonEval(ctx, p, out, shouldAbort) {
  return mandelNewtonEval(ctx.cx, ctx.cy, p, out, shouldAbort);
}

function newtonStep(ctx, sx, sy) {
  ctx.cx.subNumber(sx);
  ctx.cy.subNumber(sy);
}

function newtonDist(ctx) {
  return Math.hypot(
    clone(ctx.cx).sub(ctx.ox).toNumber(),
    clone(ctx.cy).sub(ctx.oy).toNumber(),
  );
}

function buildPeriodicOrbit(ctx, p, residLimit, shouldAbort) {
  const { spec, cx, cy } = ctx;
  const Zxa = new Float64Array(p);
  const Zya = new Float64Array(p);
  let tinyZ = null;
  const zx = clone(cx);
  const zy = clone(cy);
  const step = makeStepper(spec);
  step.seed(zx, zy);
  const rawStep = step.step;
  const { xx, yy, xy } = step;

  for (let i = 0; i < p; i++) {
    if (shouldAbort && (i & 4095) === 0 && shouldAbort()) return null;
    const zxh = zx.toNumber();
    const zyh = zy.toNumber();
    if (i === p - 1) {
      if (!(Math.hypot(zxh, zyh) <= residLimit)) return null;
      Zxa[i] = 0; Zya[i] = 0;
      break;
    }
    Zxa[i] = zxh; Zya[i] = zyh;
    if (
      zxh > -TINY_Z_PREFILTER && zxh < TINY_Z_PREFILTER
      && zyh > -TINY_Z_PREFILTER && zyh < TINY_Z_PREFILTER
      && !(zx.isZero() && zy.isZero())
    ) {
      const words = encodeTinyZReal(zx, zy);
      if (words) {
        if (!tinyZ) tinyZ = new Map();
        tinyZ.set(i, words);
      }
    }
    if (!(zxh * zxh + zyh * zyh < 256)) return null;
    rawStep(zx, zy, xx, yy, xy, cx, cy);
  }

  return {
    Zxa,
    Zya,
    tinyZ,
    xBd: clone(cx),
    yBd: clone(cy),
    state: freshState(spec, cx, cy),
  };
}

function finalizeOrbit(
  Zxa, Zya, M, maxIters, cVal, digits, tinyZ, state,
  aborted = false, escaped = false, attracting = false, attractingPeriod = 0,
) {
  const shrink = M * 2 < maxIters && maxIters > 32768;
  return {
    Zx: shrink ? Zxa.slice(0, M) : Zxa.subarray(0, M),
    Zy: shrink ? Zya.slice(0, M) : Zya.subarray(0, M),
    M,
    C: cVal,
    digits,
    tinyZ,
    escaped: !!escaped,
    attracting: !!attracting,
    attractingPeriod: attractingPeriod | 0,
    _state: state,
    aborted,
  };
}

/**
 * @param {*} Cx
 * @param {*} Cy
 * @param {number} maxIters
 * @param {{ escapeR2?: number, digits?: number, scale?: any, shouldAbort?: () => boolean }} [opts]
 */
export function computeReference(Cx, Cy, maxIters, opts = {}) {
  const escapeR2 = opts.escapeR2 ?? 65536; // |Z| > 256
  const digits = opts.digits ?? digitsForScale(opts.scale ?? 1);
  const st = initOrbitState(Cx, Cy, digits);
  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  const res = runOrbit(st, Zxa, Zya, 0, maxIters, escapeR2, null, opts.shouldAbort);
  return finalizeOrbit(
    Zxa, Zya, res.M, maxIters, C(Cx, Cy), digits, res.tinyZ,
    { ...res.state, escapeR2, budget: maxIters },
    !!res.aborted, !!res.escaped, !!res.attracting, res.attractingPeriod | 0,
  );
}

/**
 * Continue a reference that hit its previous iteration cap (same C/digits).
 * No-op when the orbit is already long enough, periodic, or escaped early.
 *
 * @param {ReturnType<typeof computeReference>} ref
 * @param {number} maxIters
 * @param {{ escapeR2?: number, shouldAbort?: () => boolean }} [opts]
 */
export function extendReference(ref, maxIters, opts = {}) {
  if (!ref || ref.periodic || !(maxIters > ref.M) || !ref._state) return ref;
  // Escaped early relative to the budget that produced this orbit — nothing to add.
  if (ref.escaped || ref.M < (ref._state.budget | 0)) return ref;
  const escapeR2 = opts.escapeR2 ?? ref._state.escapeR2;
  const st = cloneState(ref._state);
  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  Zxa.set(ref.Zx);
  Zya.set(ref.Zy);
  const tinyZ = ref.tinyZ ? new Map(ref.tinyZ) : null;
  const res = runOrbit(st, Zxa, Zya, ref.M, maxIters, escapeR2, tinyZ, opts.shouldAbort);
  return finalizeOrbit(
    Zxa, Zya, res.M, maxIters, ref.C, ref.digits, res.tinyZ,
    { ...res.state, escapeR2, budget: maxIters },
    !!res.aborted, !!res.escaped, !!res.attracting, res.attractingPeriod | 0,
  );
}

/**
 * Hybrid Scout Step 2: Detect candidate minibrot periods P along an orbit by
 * recording every iteration index n = i + 1 where |z_n| < min_{k < n} |z_k|
 * (the sequence of atom-domain running-minimum returns toward the critical point 0).
 *
 * Returns candidates ordered from deepest (smallest |z_P|) to shallowest,
 * keeping only close returns (|z_P|² < 1e-6) with 2 ≤ P ≤ maxIters / 2.
 *
 * @param {{ Zx: Float64Array, Zy: Float64Array, M: number }} ref
 * @param {number} maxIters
 * @returns {Array<{ period: number, z2: number }>}
 */
export function detectRunningMinPeriods(ref, maxIters) {
  if (!ref || !ref.Zx || ref.M < 4) return [];
  const scanEnd = Math.min(ref.M, maxIters >> 1);
  if (scanEnd < 2) return [];
  const Zx = ref.Zx;
  const Zy = ref.Zy;
  // Seed running min with |Z_1|² = |C|² so n = 1 is never misclassified as a return.
  let minZ2 = Zx[0] * Zx[0] + Zy[0] * Zy[0];
  if (!(minZ2 > 0)) minZ2 = Infinity;
  const records = [];
  for (let i = 1; i < scanEnd; i++) {
    const z2 = Zx[i] * Zx[i] + Zy[i] * Zy[i];
    if (z2 < minZ2) {
      minZ2 = z2;
      if (z2 < 1e-6) {
        records.push({ period: i + 1, z2 });
      }
    }
  }
  // Deepest (smallest |z_P|²) returns are at the end; reverse so strongest comes first.
  records.reverse();
  return records;
}

const _newtonOut = new Float64Array(5);

function refinePeriodicNucleus(seedOrigin, viewAim, p, digits, viewR, shouldAbort) {
  const ctx = initNewton(seedOrigin, viewAim, digits, viewR);
  const maxDist = viewR * 2.5;
  const residLimit = Math.min(1e-22, viewR * 1e-4);

  let converged = false;
  for (let step = 0; step < 6; step++) {
    if (!newtonEval(ctx, p, _newtonOut, shouldAbort)) return null;
    const zxh = _newtonOut[0], zyh = _newtonOut[1];
    const dzx = _newtonOut[2], dzy = _newtonOut[3], dzExp = _newtonOut[4];
    if (Math.hypot(zxh, zyh) <= residLimit) {
      converged = true;
      break;
    }
    const denom = dzx * dzx + dzy * dzy;
    if (!(denom > 0) || !Number.isFinite(denom)) return null;
    const scaleDz = dzExp === 0 ? 1 : Math.pow(2, -dzExp);
    const sx = ((zxh * dzx + zyh * dzy) / denom) * scaleDz;
    const sy = ((zyh * dzx - zxh * dzy) / denom) * scaleDz;
    const stepLen = Math.hypot(sx, sy);
    if (!Number.isFinite(stepLen) || stepLen > maxDist) return null;
    newtonStep(ctx, sx, sy);

    if (newtonDist(ctx) > maxDist) return null;
    if (stepLen <= ctx.stepTol) {
      converged = true;
      break;
    }
  }
  if (!converged) return null;
  if (!(newtonDist(ctx) <= viewR * 1.5)) return null;

  const orb = buildPeriodicOrbit(ctx, p, residLimit, shouldAbort);
  if (!orb) return null;

  return {
    origin: { x: orb.xBd, y: orb.yBd },
    period: p,
    ref: {
      Zx: orb.Zxa,
      Zy: orb.Zya,
      M: p,
      C: C(orb.xBd, orb.yBd),
      digits,
      tinyZ: orb.tinyZ,
      periodic: true,
      _state: { ...orb.state, escapeR2: 65536, budget: p },
    },
  };
}

/**
 * Hybrid Scout Step 3: Refine a candidate period-P minibrot nucleus from an
 * unescaped orbit via Newton–Raphson on f_c^P(0) = 0.
 *
 * Scans running-minimum periods via `detectRunningMinPeriods`. If a harmonic
 * 2P/3P barely beat the fundamental period P (within 16× of global min |Z|²),
 * prioritizes the earliest such fundamental period first so the orbit truncates
 * to the smallest exact period P.
 *
 * When |Z_P(C_nuc)| converges to 0 within working precision and C_nuc lies within
 * 1.5× view radius, truncating at M = P lets Zhuoran rebasing wrap m = P → 0
 * with zero error and cuts CPU/skip-table/VRAM by maxIters / P. If Newton diverges
 * (scout landed in chaos / filament), returns null so the caller falls back to
 * the raw scout coordinate.
 *
 * @returns {null | { origin: { x, y }, period: number, ref: object }}
 */
export function findPeriodicNucleus(seedOrigin, viewAim, ref, digits, maxIters, _opts = {}) {
  if (!ref || ref.periodic || !ref.Zx || ref.M < 32 || maxIters < 16384) return null;
  const budget = ref._state ? ref._state.budget : ref.M;
  if (ref.M < (budget | 0)) return null; // seed escaped early

  const hxN = Math.abs(toNumber(viewAim.hx));
  const hyN = Math.abs(toNumber(viewAim.hy != null ? viewAim.hy : viewAim.hx));
  if (!(hxN > 0) || !Number.isFinite(hxN)) return null;
  const viewR = Math.hypot(hxN, Number.isFinite(hyN) && hyN > 0 ? hyN : hxN);

  const records = detectRunningMinPeriods(ref, maxIters);
  if (records.length === 0) return null;
  const bestZ2 = records[0].z2;
  if (!(bestZ2 < 1e-8)) return null; // no close return (|Z| < 1e-4)

  // Build up to 3 candidate periods: earliest fundamental return within 16× of
  // global min |Z|² first (avoids locking onto a 2P harmonic), then deepest records.
  const candidates = [];
  const thresh = bestZ2 * 16;
  for (let i = records.length - 1; i >= 0; i--) {
    if (records[i].z2 <= thresh) {
      candidates.push(records[i].period);
      break;
    }
  }
  for (let i = 0; i < records.length && candidates.length < 3; i++) {
    const p = records[i].period;
    if (!candidates.includes(p)) candidates.push(p);
  }

  const shouldAbort = _opts && _opts.shouldAbort;
  if (digits > 160) return null;
  for (let i = 0; i < candidates.length; i++) {
    if (shouldAbort && shouldAbort()) return null;
    const p = candidates[i];
    if (p < 2 || p * 2 > maxIters) continue;
    const found = refinePeriodicNucleus(seedOrigin, viewAim, p, digits, viewR, shouldAbort);
    if (found) return found;
  }
  return null;
}

/**
 * Pack orbit for GPU upload:
 *   - `ds === false && !hasTinyZ`: `vec2f` (8 B/step): `(x_hi, y_hi)`
 *   - `ds === true || hasTinyZ`:   `vec4f` (16 B/step): `(x_hi, y_hi, x_lo, y_lo)`
 * orbit[0] = Z_1 = C.
 *
 * Tiny non-zero samples (0 < max(|Zx|,|Zy|) < 2^-124, which would flush to 0
 * in f32 below 2^-126) are encoded with hi = (0, 0) and lo = normal-f32-safe
 * packed (mx23, my23, exp14), decoded to cf32e in the shader's slow path.
 */
export function packOrbitArray(ref, opts = {}) {
  const { Zx, Zy, M, tinyZ } = ref;
  const allowTinyZ = opts.tinyz !== false;
  const wantDs = opts.ds === true;
  const hasTinyMap = !!(tinyZ && tinyZ.size > 0);

  // Use lean 8 B/step vec2f packing when double-single is disabled and no tiny-Z samples exist.
  let canUseVec2 = !wantDs && (!allowTinyZ || (ref._state && !hasTinyMap));
  if (!wantDs && !canUseVec2 && !ref._state) {
    let foundTiny = false;
    for (let i = 0; i < M; i++) {
      const zx = Zx[i];
      const zy = Zy[i];
      if (zx > -TINY_Z_ABS && zx < TINY_Z_ABS && zy > -TINY_Z_ABS && zy < TINY_Z_ABS && (zx !== 0 || zy !== 0)) {
        foundTiny = true;
        break;
      }
    }
    if (!foundTiny) canUseVec2 = true;
  }

  if (canUseVec2) {
    const out = new Float32Array(M * 2);
    for (let i = 0, o = 0; i < M; i++, o += 2) {
      out[o] = Math.fround(Zx[i]);
      out[o + 1] = Math.fround(Zy[i]);
    }
    out.hasTinyZ = false;
    out.orbitDs = false;
    return out;
  }

  const out = new Float32Array(M * 4);
  let hasTinyZ = false;

  // When runOrbit already scanned the orbit (ref._state present) and found no
  // tiny-Z samples, skip per-sample tiny-Z checks completely.
  if (!allowTinyZ || (ref._state && !hasTinyMap)) {
    for (let i = 0, o = 0; i < M; i++, o += 4) {
      const zx = Zx[i];
      const zy = Zy[i];
      const xh = Math.fround(zx);
      const yh = Math.fround(zy);
      out[o] = xh;
      out[o + 1] = yh;
      out[o + 2] = Math.fround(zx - xh);
      out[o + 3] = Math.fround(zy - yh);
    }
    out.hasTinyZ = false;
    out.orbitDs = true;
    return out;
  }

  const u32 = new Uint32Array(out.buffer);
  for (let i = 0, o = 0; i < M; i++, o += 4) {
    const zx = Zx[i];
    const zy = Zy[i];
    if (zx > -TINY_Z_ABS && zx < TINY_Z_ABS && zy > -TINY_Z_ABS && zy < TINY_Z_ABS) {
      const tiny = hasTinyMap ? tinyZ.get(i) : null;
      if (tiny) {
        out[o] = 0;
        out[o + 1] = 0;
        u32[o + 2] = tiny[0];
        u32[o + 3] = tiny[1];
        hasTinyZ = true;
        continue;
      }
      if (zx !== 0 || zy !== 0) {
        const words = encodeTinyZFloat(zx, zy);
        if (words) {
          out[o] = 0;
          out[o + 1] = 0;
          u32[o + 2] = words[0];
          u32[o + 3] = words[1];
          hasTinyZ = true;
          continue;
        }
      }
    }
    const xh = Math.fround(zx);
    const yh = Math.fround(zy);
    out[o] = xh;
    out[o + 1] = yh;
    out[o + 2] = Math.fround(zx - xh);
    out[o + 3] = Math.fround(zy - yh);
  }
  out.hasTinyZ = hasTinyZ;
  out.orbitDs = true;
  return out;
}

/**
 * Soft max-iter floor from our half-width `hx` (BD-safe). Primary chooser is
 * autoIterations (DE hybrid / Munafo dwell); this is only a floor.
 *
 * Soft (pixel-aware, community ^1.25 shape):
 *   minIters + 1750 · max(0, −log10(ΔC) − L0)^1.25
 *   ΔC = 2|hx|/P, L0 = log10(P/4) so |hx|≈2 (home) stays near minIters;
 *   1750 ≈ (55000−2048)/(−log10(2·1e-15/1024) − log10(256))^1.25
 *   → hx~1e-15, P=1024 ≈ 55k (same deep anchor as before).
 * Antenna lower bound (Heiland-Allen iters): N > log₄(48/ΔC) with our pixel size
 *   ΔC = 2|hx|/P (not their Zoom). See README: Heiland-Allen iters, Munafo dwell.
 *
 * @param {*} hx half-view width (our scale)
 * @param {{ minIters?: number, maxIters?: number, pixels?: number }} [opts]
 */
export function itersForScale(hx, opts = {}) {
  const minIters = opts.minIters ?? 2048;
  const maxIters = opts.maxIters ?? Infinity;
  const P = Math.max(1, opts.pixels != null ? Number(opts.pixels) : 1024);
  const lg = negLog10Abs(hx);
  if (lg == null) return minIters;
  // −log10(ΔC) = −log10(2|hx|/P) = −log10|hx| + log10(P/2)
  const negLog10Dc = lg + Math.log10(P / 2);
  const L0 = Math.log10(P / 4);
  const deep = Math.max(0, negLog10Dc - L0);
  const soft = Math.ceil(minIters + 1750 * (deep ** 1.25));
  // log4(48/ΔC) = (log10(48) − log10(ΔC)) / log10(4)
  const antenna = Math.ceil((Math.log10(48) + negLog10Dc) / Math.log10(4));
  const n = Math.max(minIters, soft, antenna);
  return Math.max(minIters, Math.min(maxIters, n));
}
