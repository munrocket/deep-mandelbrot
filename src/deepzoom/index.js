/**
 * Deep zoom Mandelbrot: jampary Real reference → WebGPU storage buffer,
 * perturbation + Linear BLA (24 B) + Quadratic BQA (32 B).
 * Series approximation is intentionally omitted.
 */
export {
  realFrom, cameraSpec, frexp, deltaDivScale,
  digitsForScale, toNumber, negLog10Abs,
} from './scale.js';
export { searchOriginNewtonRaphson, autoIterations } from './search.js';
export {
  originFromScoutPixel,
  shouldUpgradeOrigin,
  pendingWinnerStillDeep,
  originInView,
} from './scout.js';

import { clone } from 'jampary';
import {
  realFrom, cameraSpec, digitsForScale, toNumber, frexp,
} from './scale.js';
import {
  computeReference,
  extendReference,
  packOrbitArray,
  findPeriodicNucleus,
  detectRunningMinPeriods,
} from './reference.js';
import { buildBLA, buildBQA, packBLABuffer, skipBufferAlgo } from './perturbation.js';
import { EXTENDED_SCALE_THRESHOLD, F32E_DEPTH_THRESHOLD } from './shaders.wgsl.js';

export {
  computeReference,
  extendReference,
  findPeriodicNucleus,
  detectRunningMinPeriods,
  buildBLA,
  buildBQA,
  packBLABuffer,
  skipBufferAlgo,
};

/** Cache key for reusable reference orbit + skip table (view offsets recomputed separately). */
export function preparedCacheKey(origin, digits) {
  // Use BD strings — bare toNumber(origin) collapses distinct ultra-deep centers.
  // maxIters is not part of the key: higher budgets extend the cached orbit.
  return `${realFrom(origin.x).toString()}|${realFrom(origin.y).toString()}|${digits | 0}`;
}

/**
 * Skip-table validity ε — f32 mantissa: 2^-24.
 * (No depth ladder; number-type ε, not zoom-dependent.)
 */
export function blaEpsForScale(_hx) {
  return Math.pow(2, -24);
}

/**
 * Skip-table minLevel: omit level 0 (1-step skips); for huge orbits (`M > 512k`),
 * raise minLevel progressively so table RAM/VRAM stays well below WebGPU limits
 * and CPU skips packing millions of tiny 2/4/8-step entries.
 */
export function blaMinLevelForScale(_hx, M = 0) {
  if (M > 8000000) return 4; // l >= 16 (~8× smaller: 35.7M → ~143 MB BQA)
  if (M > 2000000) return 3; // l >= 8  (~4× smaller)
  if (M > 512000)   return 2; // l >= 4  (~2× smaller)
  return 1;
}

/**
 * Automatic tiered shader algo thresholds (used whenever URL omits `algo=`):
 *   - scale <= 1e-120 (or sub-f64) → 'BLA' (24 B linear; Q saturates & |δ| stays in f32 underflow)
 *   - scale <= 1e-90 & imax < 2M   → 'BLA' (linear wins total CPU+GPU wall time)
 *   - scale <= 1e-20 OR (imax >= 150k & scale <= 1e-12) → 'BQA' (32 B quadratic)
 *   - otherwise → 'PT' (pure perturbation, no skip table overhead)
 */
export const AUTO_BQA_SCALE = 1e-20;
export const AUTO_BQA_HIGH_ITER_SCALE = 1e-12;
export const AUTO_BQA_HIGH_ITER_MIN = 150000;
export const AUTO_BLA_SCALE = 1e-90;
export const AUTO_BLA_FORCE_SCALE = 1e-120;
export const AUTO_BLA_HIGH_ITER_MAX = 2000000;

/**
 * Auto tiny-Z once the larger half-extent hits the tiny-Z depth gate (1e-151).
 * l8 (1e-180) and l9 (1e-220) pack |Z| < 2^-124 automatically, while shallower
 * views stay on lean plain shaders unless tinyz is forced on.
 */
export const TINYZ_AUTO_SCALE = F32E_DEPTH_THRESHOLD;

function halfExtent(v) {
  const n = Math.abs(typeof v === 'number' ? v : toNumber(v));
  return Number.isFinite(n) ? n : 0;
}

/** Larger of |hx| and |hy| (the scale the extended / tiny-Z gates use). */
export function viewHalfExtent(hx, hy = hx) {
  return Math.max(halfExtent(hx), halfExtent(hy), 1e-300);
}

/** True when zoom alone should turn tiny-Z on. Auto algo does not write the URL. */
export function shouldAutoTinyZ(hx, hy = hx) {
  return viewHalfExtent(hx, hy) <= TINYZ_AUTO_SCALE;
}

/**
 * Pack the tiny-Z orbit encoding. Only in extended scale (the plain f32
 * shader would misread the packed words).
 * `forced`: `true` pins on, `false` pins off, `null`/`undefined` follows auto.
 */
export function wantTinyZPack(hx, hy = hx, forced = null) {
  const s = viewHalfExtent(hx, hy);
  if (!(s > 0) || s >= EXTENDED_SCALE_THRESHOLD) return false;
  if (forced === false) return false;
  if (forced === true) return true;
  return s <= TINYZ_AUTO_SCALE;
}

/**
 * Tiered automatic shader selection when URL does not explicitly pin `algo=`.
 * @param hx view half-width (number or jampary Real)
 * @param {number} [imax=0] active iteration budget
 * @returns {'PT' | 'BLA' | 'BQA'}
 */
export function autoAlgoForView(hx, imax = 0) {
  const x = typeof hx === 'number' ? null : realFrom(hx);
  const s = Math.abs(typeof hx === 'number' ? hx : toNumber(x));
  if (Number.isFinite(s) && s > 0) {
    if (s <= AUTO_BLA_FORCE_SCALE) return 'BLA';
    if (s <= AUTO_BLA_SCALE && imax < AUTO_BLA_HIGH_ITER_MAX) return 'BLA';
    if (s <= AUTO_BQA_SCALE) return 'BQA';
    if (imax >= AUTO_BQA_HIGH_ITER_MIN && s <= AUTO_BQA_HIGH_ITER_SCALE) return 'BQA';
    return 'PT';
  }
  // Nonzero half-extent that flushed to 0 in f64 (~1e-324) is ultra-deep → linear BLA.
  return (x && !x.isZero()) ? 'BLA' : 'PT';
}

/** Backwards-compatible predicate: true whenever auto algo uses a skip table (BLA or BQA). */
export function shouldAutoBla(hx, imax = 0) {
  return autoAlgoForView(hx, imax) !== 'PT';
}

/** Normalize requested shader algo from opts (`algo` takes precedence over legacy `useBla`). */
function resolveRequestedAlgo(opts, maxIters) {
  let m = null;
  if (typeof opts.algo === 'string') {
    const u = opts.algo.toUpperCase();
    if (u === 'PT' || u === 'BLA' || u === 'BQA') m = u;
  }
  if (!m) {
    m = opts.useBla === true ? 'BQA' : 'PT';
  }
  return maxIters >= 4096 ? m : 'PT';
}

/** True when a nonzero half-extent flushed to 0 in f64 (~1e-324). */
function scaleBelowF64(xBd, n) {
  return !xBd.isZero() && !(n !== 0 && Number.isFinite(n));
}

function absReal(x) {
  return x.sign() >= 0 ? x : clone(x).abs();
}

/**
 * σ = max(|hx|,|hy|) as frexp, size/center already divided by σ (O(1) f64).
 * Numeric hx/hy stay 0 so viewHalfExtent's 1e-300 floor still selects f32e + tiny-Z.
 */
function viewFromAimSubF64(aim, origin, digits, hxBd, hyBd) {
  const spec = cameraSpec(hxBd, digits);
  const axh = absReal(realFrom(hxBd, spec));
  const ayh = absReal(realFrom(hyBd, spec));
  const sigmaBd = axh.cmp(ayh) >= 0 ? axh : ayh;
  const size = [
    toNumber(clone(realFrom(hxBd, spec)).div(sigmaBd)),
    toNumber(clone(realFrom(hyBd, spec)).div(sigmaBd)),
  ];
  let center = [0, 0];
  const ax = realFrom(aim.x, spec);
  const ay = realFrom(aim.y, spec);
  const sameRef = origin && (
    (origin.x === ax && origin.y === ay)
    || (ax.toString() === realFrom(origin.x, spec).toString() && ay.toString() === realFrom(origin.y, spec).toString())
  );
  if (origin && !sameRef) {
    const dx = clone(ax).sub(realFrom(origin.x, spec));
    const dy = clone(ay).sub(realFrom(origin.y, spec));
    center = [
      toNumber(dx.div(sigmaBd)),
      toNumber(dy.div(sigmaBd)),
    ];
  }
  return {
    offsetX: 0,
    offsetY: 0,
    hx: 0,
    hy: 0,
    sigma: frexp(sigmaBd),
    size,
    center,
  };
}

function viewFromAim(aim, origin, digits) {
  const spec = cameraSpec(aim.hx, digits);
  const hxBd = realFrom(aim.hx, spec);
  const hyBd = realFrom(aim.hy, spec);
  const hx = toNumber(hxBd);
  const hy = toNumber(hyBd);
  if (scaleBelowF64(hxBd, hx) || scaleBelowF64(hyBd, hy)) {
    return viewFromAimSubF64(aim, origin, digits, hxBd, hyBd);
  }
  // Exact view-center origin (export / default): skip offset math.
  if (origin && aim && origin.x === aim.x && origin.y === aim.y) {
    return { offsetX: 0, offsetY: 0, hx, hy };
  }
  const ax = realFrom(aim.x, spec);
  const ay = realFrom(aim.y, spec);
  if (origin && ax.toString() === realFrom(origin.x, spec).toString()
    && ay.toString() === realFrom(origin.y, spec).toString()) {
    return { offsetX: 0, offsetY: 0, hx, hy };
  }
  const dx = clone(ax).sub(realFrom(origin.x, spec));
  const dy = clone(ay).sub(realFrom(origin.y, spec));
  // Prefer offsets in units of hx/hy (O(1)), then scale — keeps f64 when
  // absolute coords ≫ view size (ultra-deep pans).
  const oxUnits = toNumber(dx.div(hxBd));
  const oyUnits = toNumber(dy.div(hyBd));
  return {
    offsetX: oxUnits * hx,
    offsetY: oyUnits * hy,
    hx,
    hy,
  };
}

function viewCAbs(view) {
  return Math.hypot(view.offsetX, view.offsetY) + Math.hypot(view.hx, view.hy);
}

/**
 * Prepare everything needed to draw a deep-zoom view.
 *
 * Pass `opts.algo` (`'PT' | 'BLA' | 'BQA'`) to select the skip-table builder:
 *   - `'PT'`  → `bla = null, blaBuffer = null`
 *   - `'BLA'` → `buildBLA` (24 B/entry linear table, header tag 1)
 *   - `'BQA'` → `buildBQA` (32 B/entry quadratic table, header tag 2)
 *
 * Pass `opts.cache` (object with `.entry` / `.key`) to reuse orbit+skip table when
 * origin+digits match; only view offsets are refreshed. Higher maxIters extends
 * the cached orbit; algo switches reuse the cached orbit and rebuild only the table.
 *
 * @param {{ x, y, hx, hy }} aim
 * @param {number} maxIters  reference + GPU iteration budget
 */
export function prepareView(aim, maxIters, opts = {}) {
  const scale = realFrom(aim.hx);
  const digits = opts.digits != null ? opts.digits : digitsForScale(scale);
  const wantAlgo = resolveRequestedAlgo(opts, maxIters);

  let origin;
  const precomputedRef = opts.precomputedRef || null;
  const cache = opts.cache || null;
  const rawOriginKey = opts.origin ? preparedCacheKey(opts.origin, digits) : null;
  const keepPeriodicOrigin = !!(
    opts.origin && (
      (precomputedRef && precomputedRef.periodic)
      || (cache && cache.entry && cache.entry.ref && cache.entry.ref.periodic && cache.key === rawOriginKey)
    )
  );
  if (opts.origin) {
    origin = { x: realFrom(opts.origin.x), y: realFrom(opts.origin.y) };
  } else {
    origin = { x: realFrom(aim.x), y: realFrom(aim.y) };
  }

  const key = keepPeriodicOrigin ? rawOriginKey : preparedCacheKey(origin, digits);
  const cacheMatch = !!(cache && cache.key === key && cache.entry);
  const cachedRef = cacheMatch ? cache.entry.ref : null;
  const needExtend = !!(cachedRef && !cachedRef.periodic && maxIters > cachedRef.M
    && cachedRef.M >= (cache.entry.maxIters | 0));
  const viewDigits = keepPeriodicOrigin ? Math.max(digits + 10, 34) : digits;
  const viewEarly = cacheMatch
    ? viewFromAim(aim, cache.entry.origin, viewDigits)
    : null;
  const cAbsEarly = viewEarly
    ? (opts.blaCAbs != null ? opts.blaCAbs : viewCAbs(viewEarly))
    : null;
  const wantTinyZEarly = viewEarly
    ? wantTinyZPack(viewEarly.hx, viewEarly.hy, opts.tinyz)
    : false;
  const tinyZModeOk = !(cachedRef && cachedRef.tinyZ && cachedRef.tinyZ.size > 0
    && wantTinyZEarly !== !!(cache.entry.orbit && cache.entry.orbit.hasTinyZ));
  if (viewEarly && cAbsEarly != null && !needExtend && tinyZModeOk && !precomputedRef) {
    const baked = cache.entry.blaCAbs ?? 0;
    const cAbsOk = !(cAbsEarly > baked * 1.25);
    const cachedAlgo = cache.entry.algo || (cache.entry.bla ? (cache.entry.bla.algo || 'BQA') : 'PT');
    // Honor PT↔BLA↔BQA algo switches even on orbit cache hits.
    if (cAbsOk && wantAlgo === cachedAlgo) {
      return {
        ...cache.entry,
        algo: wantAlgo,
        view: viewEarly,
        digits,
        maxIters,
        cacheHit: true,
        refMs: 0,
        blaMs: 0,
      };
    }
    if (cAbsOk && wantAlgo === 'PT' && cachedAlgo !== 'PT') {
      return {
        ...cache.entry,
        algo: 'PT',
        bla: null,
        blaBuffer: null,
        view: viewEarly,
        digits,
        maxIters,
        cacheHit: true,
        refMs: 0,
        blaMs: 0,
      };
    }
    // Same origin/orbit, but rebuild skip table for a different algo or larger cAbs below.
  }

  const shouldAbort = opts.shouldAbort;
  const t0 = performance.now();
  let ref;
  let orbit;
  let refMs;
  let finalKey = key;
  let finalViewDigits = viewDigits;
  let finalViewEarly = viewEarly;
  const cacheHitRef = !!(cachedRef && !needExtend && !precomputedRef);
  if (cacheHitRef) {
    // Orbit still valid; only skip table needs rebuild for new algo / tighter |c| bound.
    ref = cachedRef;
    orbit = cache.entry.orbit;
    refMs = 0;
  } else if (precomputedRef) {
    // Reuse a scout-traced probe orbit (extend if it survived to probeCap < maxIters).
    if (!precomputedRef.periodic && maxIters > precomputedRef.M && precomputedRef.M >= (opts.precomputedBudget || precomputedRef.M)) {
      ref = extendReference(precomputedRef, maxIters, { escapeR2: opts.escapeR2, shouldAbort });
      refMs = performance.now() - t0;
    } else {
      ref = precomputedRef;
      refMs = 0;
    }
  } else if (needExtend) {
    ref = extendReference(cachedRef, maxIters, { escapeR2: opts.escapeR2, shouldAbort });
    refMs = performance.now() - t0;
  } else {
    const nucleusBudget = opts.tryNucleusIters != null ? opts.tryNucleusIters : maxIters;
    const probeCap = Math.min(maxIters, 65536);
    const shouldProbeNucleus = nucleusBudget >= 65536 && digits <= 160 && probeCap >= 16384;
    if (shouldProbeNucleus) {
      const probe = computeReference(origin.x, origin.y, probeCap, {
        digits,
        scale,
        escapeR2: opts.escapeR2,
        shouldAbort,
      });
      if (probe.aborted) return null;
      let nuc = null;
      if (probe.M >= probeCap) {
        nuc = findPeriodicNucleus(origin, aim, probe, digits, nucleusBudget, { shouldAbort });
      }
      if (shouldAbort && shouldAbort()) return null;
      if (nuc) {
        origin = nuc.origin;
        ref = nuc.ref;
        finalKey = preparedCacheKey(origin, digits);
        finalViewDigits = Math.max(digits + 10, 34);
        finalViewEarly = null;
      } else if (probe.M >= probeCap && maxIters > probeCap) {
        ref = extendReference(probe, maxIters, { escapeR2: opts.escapeR2, shouldAbort });
      } else {
        ref = probe;
      }
    } else {
      ref = computeReference(origin.x, origin.y, maxIters, {
        digits,
        scale,
        escapeR2: opts.escapeR2,
        shouldAbort,
      });
    }
    refMs = performance.now() - t0;
  }
  if ((ref && ref.aborted) || (shouldAbort && shouldAbort())) return null;
  const t1 = performance.now();

  const view = finalViewEarly || viewFromAim(aim, origin, finalViewDigits);
  const cAbs = opts.blaCAbs != null ? opts.blaCAbs : viewCAbs(view);
  const blaEps = opts.blaEps != null ? opts.blaEps : blaEpsForScale(view.hx);

  // Build skip table before packing the orbit so Z[] stays cache-hot.
  const blaMinLevel = opts.blaMinLevel != null
    ? opts.blaMinLevel
    : blaMinLevelForScale(view.hx, ref.M);
  let bla = null;
  if (wantAlgo === 'BQA') {
    bla = buildBQA(ref, { eps: blaEps, cAbs, minLevel: blaMinLevel, shouldAbort });
    if (!bla) return null;
  } else if (wantAlgo === 'BLA') {
    bla = buildBLA(ref, { eps: blaEps, cAbs, minLevel: blaMinLevel, shouldAbort });
    if (!bla) return null;
  }
  const blaBuffer = bla ? packBLABuffer(bla) : null;
  const t2 = performance.now();

  const wantTinyZ = wantTinyZPack(view.hx, view.hy, opts.tinyz);
  const needRepack = cacheHitRef
    && !!(ref.tinyZ && ref.tinyZ.size > 0)
    && (wantTinyZ !== !!(orbit && orbit.hasTinyZ));
  if (!cacheHitRef || needRepack) {
    orbit = packOrbitArray(ref, { tinyz: wantTinyZ });
  }

  const entry = {
    algo: wantAlgo,
    origin,
    ref,
    bla,
    orbit,
    blaBuffer,
    blaCAbs: cAbs,
    blaEps,
    view,
    digits,
    maxIters,
    cacheHit: false,
    refMs,
    blaMs: t2 - t1,
  };

  if (cache) {
    cache.key = finalKey;
    cache.entry = entry;
  }

  return entry;
}
