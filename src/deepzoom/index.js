/**
 * Deep zoom Mandelbrot: jampary Real reference → WebGPU storage buffer,
 * perturbation + GPU-built Linear BLA (24 B) + Quadratic BQA (32 B).
 * Series approximation is intentionally omitted.
 */
export {
  realFrom, cameraSpec, frexp, deltaDivScale,
  digitsForScale, toNumber, negLog10Abs,
} from './scale.js';
export { searchOriginNewtonRaphson } from './search.js';
import {
  DEFAULT_VISUAL_EPS,
  MAX_AUTO_ITERS,
  MAX_REFINE_HOPS,
  antennaLowerBound,
  initialProbeBudget,
  extractCoarseEscape,
  analyzeCoarseEscape,
} from './autoIters.js';
export {
  DEFAULT_VISUAL_EPS,
  MAX_AUTO_ITERS,
  MAX_REFINE_HOPS,
  antennaLowerBound,
  initialProbeBudget,
  extractCoarseEscape,
  analyzeCoarseEscape,
};
export {
  originFromScoutPixel,
  shouldUpgradeOrigin,
  pendingWinnerStillDeep,
  originInView,
} from './scout.js';

import { clone } from 'jampary';
import {
  realFrom, cameraSpec, digitsForScale, toNumber, frexp, negLog10Abs,
} from './scale.js';
import {
  computeReference,
  extendReference,
  packOrbitArray,
  findPeriodicNucleus,
  detectRunningMinPeriods,
} from './reference.js';
import {
  planSkipTable,
  skipBufferAlgo,
  skipTableEntryCount,
  skipTableBytes,
  orbitBufferBytes,
} from './perturbation.js';
import {
  EXTENDED_SCALE_THRESHOLD,
  F32E_DEPTH_THRESHOLD,
} from './shaders.wgsl.js';

export {
  computeReference,
  extendReference,
  findPeriodicNucleus,
  detectRunningMinPeriods,
  planSkipTable,
  skipBufferAlgo,
  skipTableEntryCount,
  skipTableBytes,
  orbitBufferBytes,
};

/** Cache key for reusable reference orbit + skip table (view offsets recomputed separately). */
export function preparedCacheKey(origin, digits) {
  // Use BD strings — bare toNumber(origin) collapses distinct ultra-deep centers.
  // maxIters is not part of the key: higher budgets extend the cached orbit.
  return `${realFrom(origin.x).toString()}|${realFrom(origin.y).toString()}|${digits | 0}`;
}

/** Skip-table validity ε — f32 mantissa: 2^-24. */
export function blaEpsForScale(_hx) {
  return Math.pow(2, -24);
}

/**
 * Skip-table minLevel: omit level 0 (1-step skips); for huge orbits (`M > 512k`),
 * raise minLevel progressively so table VRAM stays well below WebGPU limits.
 */
export function blaMinLevelForScale(_hx, M = 0) {
  if (M > 8000000) return 4; // l >= 16 (~8× smaller)
  if (M > 2000000) return 3; // l >= 8  (~4× smaller)
  if (M > 512000)   return 2; // l >= 4  (~2× smaller)
  return 1;
}

const AUTO_MIN_SKIP_ITERS = 4096;
const F32_UNDERFLOW_BITS = 126;
const BQA_BANDWIDTH_RATIO = 32 / 24;
const AUTO_BQA_MIN_BITS = 32;
const AUTO_BQA_BASE_BITS = 40;
const AUTO_BQA_HIGH_ITER_MIN = 50000;
const AUTO_BQA_MAX_BYTES = 256 * 1024 * 1024;
const LOG2_10 = Math.LOG2E * Math.LN10;

export const AUTO_BQA_SCALE = Math.pow(2, -AUTO_BQA_BASE_BITS); // ~9.09e-13

/** Zoom depth in bits: b = −log2(|hx|). Exact past 1e-1000 via jampary Real. */
export function zoomDepthBits(hx) {
  if (typeof hx === 'number') {
    const a = Math.abs(hx);
    return Number.isFinite(a) && a > 0 ? -Math.log2(a) : 0;
  }
  const lg = negLog10Abs(hx);
  return lg != null && Number.isFinite(lg) ? lg * LOG2_10 : 0;
}

/**
 * True when a BQA table (32 B/entry) fits comfortably within GPU storage & VRAM
 * headroom for orbit length `M` and tree `minLevel`.
 */
export function bqaFitsGpuMemory(M, minLevel, maxStorageBytes = 0, bqaByteCap = 0) {
  const n = Math.floor(Number(M) || 0);
  if (n < 1) return true;
  const bqaBytes = skipTableBytes(n, 'BQA', minLevel);
  if (bqaByteCap > 0 && bqaBytes > bqaByteCap) return false;
  if (maxStorageBytes > 0) {
    if (bqaBytes > maxStorageBytes) return false;
    const orbitBytes = orbitBufferBytes(n);
    const constrained = maxStorageBytes <= 256 * 1024 * 1024;
    if (bqaBytes > maxStorageBytes * (constrained ? 0.5 : 0.75)) return false;
    if (orbitBytes + bqaBytes > maxStorageBytes * (constrained ? 1.1 : 1.25)) return false;
    return true;
  }
  return bqaBytes <= AUTO_BQA_MAX_BYTES;
}

/**
 * Estimate combined CPU + GPU working-set memory in bytes for orbit length `M`,
 * shader `algo`, and tree `minLevel` (GPU vec4f orbit + GPU skip table + CPU f64 + vec4f transfer).
 */
export function estimateTotalBytes(M, algo, minLevel = 1) {
  const n = Math.max(0, Math.floor(Number(M) || 0));
  if (n < 1) return 0;
  return orbitBufferBytes(n) + skipTableBytes(n, algo, minLevel) + 32 * n;
}

/**
 * Raise `minLevel` (if needed) so a skip table for `algo` fits inside `maxStorageBytes`
 * and combined `maxTotalBytes`. Returns `-1` if even the root level cannot fit.
 */
export function minLevelForMemoryBudget(
  M,
  algo,
  baseMinLevel,
  maxStorageBytes,
  maxTotalBytes = 0,
  maxMinLevel = null,
) {
  if ((!(maxStorageBytes > 0) && !(maxTotalBytes > 0)) || algo === 'PT') return baseMinLevel;
  const n = Math.floor(Number(M) || 0);
  if (n < 1) return baseMinLevel;
  const L = (31 - Math.clz32(Math.max(n - 1, 1))) + 1;
  const capLv = maxMinLevel != null ? Math.max(baseMinLevel | 0, Math.min(maxMinLevel | 0, L)) : L;
  for (let ml = Math.max(0, Math.min(baseMinLevel | 0, capLv)); ml <= capLv; ml++) {
    const skipOk = !(maxStorageBytes > 0) || skipTableBytes(n, algo, ml) <= maxStorageBytes;
    const totalOk = !(maxTotalBytes > 0) || estimateTotalBytes(n, algo, ml) <= maxTotalBytes;
    if (skipOk && totalOk) return ml;
  }
  return -1;
}

/**
 * Binary-search the largest iteration count `M` in `[minIters, maxCap]` that fits
 * within `budget` (`maxSingleBytes` / `maxStorageBytes`, `maxTotalBytes`, `bqaByteCap`).
 */
export function maxItersForMemoryBudget(algo, hx, budget = {}) {
  const a = typeof algo === 'string' ? algo.toUpperCase() : 'PT';
  const minIters = Math.max(256, Math.floor(Number(budget.minIters) || 2048));
  const maxCap = Math.max(minIters, Math.floor(Number(budget.maxIters) || MAX_AUTO_ITERS));
  const maxSingleBytes = Math.max(0, Number(budget.maxSingleBytes ?? budget.maxStorageBytes) || 0);
  const maxTotalBytes = Math.max(0, Number(budget.maxTotalBytes) || 0);
  const bqaByteCap = Math.max(0, Number(budget.bqaByteCap) || 0);
  if (!(maxSingleBytes > 0) && !(maxTotalBytes > 0) && !(bqaByteCap > 0)) {
    return maxCap;
  }

  const fitsAt = (M, allowHighMinLevel = false) => {
    if (maxSingleBytes > 0 && orbitBufferBytes(M) > maxSingleBytes) return false;
    if (a === 'PT') {
      return !(maxTotalBytes > 0 && estimateTotalBytes(M, 'PT', 0) > maxTotalBytes);
    }
    const baseMin = budget.blaMinLevel != null ? budget.blaMinLevel : blaMinLevelForScale(hx, M);
    const capLv = allowHighMinLevel ? null : Math.max(baseMin, Math.min(6, baseMin + 2));
    const ml = minLevelForMemoryBudget(M, a, baseMin, maxSingleBytes, maxTotalBytes, capLv);
    if (ml < 0) return false;
    if (a === 'BQA' && !bqaFitsGpuMemory(M, ml, maxSingleBytes, bqaByteCap)) return false;
    return !(maxTotalBytes > 0 && estimateTotalBytes(M, a, ml) > maxTotalBytes);
  };

  if (fitsAt(maxCap, false)) return maxCap;
  const allowHigh = !fitsAt(minIters, false);
  if (allowHigh && !fitsAt(minIters, true)) return minIters;
  let lo = minIters;
  let hi = maxCap;
  while (lo < hi) {
    const mid = Math.floor((lo + hi + 1) / 2);
    if (fitsAt(mid, allowHigh)) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

const MIB = 1024 * 1024;
const GIB = 1024 * MIB;

/**
 * Resolve unified CPU+GPU memory limits from device signals (`storageLimit`,
 * `navigator.deviceMemory`, and compact/mobile viewport).
 */
export function resolveMemoryBudget({
  compact = false,
  deviceMemoryGb = 0,
  storageLimit = 0,
  exportLognu = false,
  breakSafeLimits = false,
  learnedMaxBytes = 0,
  savedMaxBytes = 0,
  gpuBqaByteCap = 0,
  minIters = 2048,
  maxIters = MAX_AUTO_ITERS,
} = {}) {
  const hardLimit = Math.max(0, Math.floor(Number(storageLimit) || 0));
  const bqaByteCap = Math.max(0, Math.floor(Number(gpuBqaByteCap) || 0));
  if (breakSafeLimits) {
    return { maxStorageBytes: hardLimit, maxSingleBytes: hardLimit, maxTotalBytes: 0, bqaByteCap, minIters, maxIters };
  }

  const devMem = Number(deviceMemoryGb) > 0 ? Number(deviceMemoryGb) : 0;
  let maxTotalBytes = 0;
  if (!exportLognu) {
    if (compact) {
      if (devMem > 0) {
        maxTotalBytes = Math.max(256 * MIB, Math.min(1024 * MIB, Math.floor(devMem * GIB * 0.12)));
        if (hardLimit > 0) maxTotalBytes = Math.min(maxTotalBytes, Math.max(128 * MIB, hardLimit * 2));
      } else if (hardLimit >= 1024 * MIB) {
        maxTotalBytes = 1024 * MIB;
      } else if (hardLimit >= 512 * MIB) {
        maxTotalBytes = 512 * MIB;
      } else if (hardLimit >= 256 * MIB || hardLimit === 0) {
        maxTotalBytes = 256 * MIB;
      } else {
        maxTotalBytes = Math.max(128 * MIB, Math.floor(hardLimit * 1.5));
      }
      const saved = Math.max(0, Math.floor(Number(savedMaxBytes) || 0));
      if (saved > 0) {
        maxTotalBytes = Math.max(128 * MIB, saved);
      }
    } else if (devMem > 0) {
      maxTotalBytes = Math.floor(devMem * GIB * 0.25);
    }
  }

  let maxSingleBytes = hardLimit;
  if (!exportLognu && compact && maxTotalBytes > 0) {
    const singleCap = Math.floor(maxTotalBytes * 0.75);
    maxSingleBytes = maxSingleBytes > 0 ? Math.min(maxSingleBytes, singleCap) : singleCap;
  }

  const learned = Math.max(0, Math.floor(Number(learnedMaxBytes) || 0));
  if (learned > 0) {
    maxTotalBytes = maxTotalBytes > 0 ? Math.min(maxTotalBytes, learned) : learned;
    maxSingleBytes = maxSingleBytes > 0 ? Math.min(maxSingleBytes, learned) : learned;
  }

  return { maxStorageBytes: maxSingleBytes, maxSingleBytes, maxTotalBytes, bqaByteCap, minIters, maxIters };
}

/**
 * Resolve an iteration + shader plan that fits within `budget`:
 *   BQA -> BLA (with minLevel raised up to L) -> reduced iterations keeping BLA.
 * Never switches BLA or BQA to PT.
 */
export function fitMemoryBudget({
  desiredIters,
  algo = 'BQA',
  algoPinned = false,
  hx,
  budget = {},
}) {
  const minIters = Math.max(256, Math.floor(Number(budget.minIters) || 2048));
  const M = Math.max(minIters, Math.floor(Number(desiredIters) || minIters));
  const wantAlgo = typeof algo === 'string' ? algo.toUpperCase() : 'PT';
  const maxSingleBytes = Math.max(0, Number(budget.maxSingleBytes ?? budget.maxStorageBytes) || 0);
  const maxTotalBytes = Math.max(0, Number(budget.maxTotalBytes) || 0);
  const bqaByteCap = Math.max(0, Number(budget.bqaByteCap) || 0);

  const checkAt = (iters, a, allowRaiseMinLevel = true) => {
    const singleOk = !(maxSingleBytes > 0 && orbitBufferBytes(iters) > maxSingleBytes);
    if (a === 'PT') {
      const totalBytes = estimateTotalBytes(iters, 'PT', 0);
      return { fits: singleOk && !(maxTotalBytes > 0 && totalBytes > maxTotalBytes), minLevel: 0, totalBytes };
    }
    const baseMin = budget.blaMinLevel != null ? budget.blaMinLevel : blaMinLevelForScale(hx, iters);
    const L = (31 - Math.clz32(Math.max(iters - 1, 1))) + 1;
    let effMl = baseMin;
    let fitsSkip = true;
    if (allowRaiseMinLevel) {
      const ml = minLevelForMemoryBudget(iters, a, baseMin, maxSingleBytes, maxTotalBytes);
      fitsSkip = ml >= 0;
      effMl = ml >= 0 ? ml : L;
    } else if (maxSingleBytes > 0 && skipTableBytes(iters, a, baseMin) > maxSingleBytes) {
      fitsSkip = false;
    }
    const bqaOk = a !== 'BQA' || bqaFitsGpuMemory(iters, effMl, maxSingleBytes, bqaByteCap);
    const totalBytes = estimateTotalBytes(iters, a, effMl);
    return {
      fits: singleOk && fitsSkip && bqaOk && !(maxTotalBytes > 0 && totalBytes > maxTotalBytes),
      minLevel: effMl,
      totalBytes,
    };
  };

  const first = checkAt(M, wantAlgo, !(wantAlgo === 'BQA' && !algoPinned));
  if (first.fits) {
    return { fits: true, algo: wantAlgo, iters: M, minLevel: first.minLevel, requestedBytes: first.totalBytes, fittedBytes: first.totalBytes };
  }

  let effectiveAlgo = wantAlgo;
  if (effectiveAlgo === 'BQA' && !algoPinned) {
    effectiveAlgo = 'BLA';
    const blaCheck = checkAt(M, 'BLA', true);
    if (blaCheck.fits) {
      return { fits: true, algo: 'BLA', iters: M, minLevel: blaCheck.minLevel, requestedBytes: first.totalBytes, fittedBytes: blaCheck.totalBytes };
    }
  }

  const degradedIters = maxItersForMemoryBudget(effectiveAlgo, hx, budget);
  const fitted = checkAt(degradedIters, effectiveAlgo, true);
  return { fits: false, algo: effectiveAlgo, iters: degradedIters, minLevel: fitted.minLevel, requestedBytes: first.totalBytes, fittedBytes: fitted.totalBytes };
}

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
  return viewHalfExtent(hx, hy) <= F32E_DEPTH_THRESHOLD;
}

/**
 * Pack the tiny-Z orbit encoding across the extended (`f32e`) range unless forced off.
 * `packOrbitArray` only marks `orbit.hasTinyZ = true` when a sample actually has |Z_m| < 2^-124,
 * so orbits without tiny-Z samples stay on the lean non-tinyZ shader with zero overhead.
 */
export function wantTinyZPack(hx, hy = hx, forced = null) {
  const s = viewHalfExtent(hx, hy);
  if (!(s > 0) || s >= EXTENDED_SCALE_THRESHOLD) return false;
  return forced !== false;
}

/**
 * Automatic shader selection (`PT` | `BLA` | `BQA`) when URL does not pin `algo=`:
 *   1. Shallow / low-budget views stay on native PT (`N < 4096` or low depth).
 *   2. Deep views prefer BQA (quadratic skip) while high-depth / low-density views switch to BLA.
 *   3. Whenever BQA exceeds device storage/VRAM headroom, downgrade BQA → BLA proactively.
 */
export function autoAlgoForView(hx, imax = 0, opts = {}) {
  const N = Math.max(0, imax | 0);
  if (N > 0 && N < AUTO_MIN_SKIP_ITERS) return 'PT';

  const b = zoomDepthBits(hx);
  if (!(b > 0)) return 'PT';

  const iterDepthBonus = N > AUTO_BQA_HIGH_ITER_MIN
    ? 3.5 * Math.log2(N / AUTO_BQA_HIGH_ITER_MIN)
    : 0;
  if (b < AUTO_BQA_MIN_BITS || (b + iterDepthBonus) < AUTO_BQA_BASE_BITS) {
    return 'PT';
  }

  const deepSkipRatio = Math.max(0, Math.log2(Math.max(1, b / F32_UNDERFLOW_BITS)));
  const iterDensity = N > 0 ? N / b : 1000;
  const rebaseBoost = 1 + 0.20 * Math.max(0, Math.log2(Math.max(1, iterDensity / 1000)));
  if (1 + 0.85 * rebaseBoost / (1 + 0.35 * deepSkipRatio) < BQA_BANDWIDTH_RATIO) {
    return 'BLA';
  }

  const M = opts.orbitLen > 0 ? opts.orbitLen : N;
  if (M > 0) {
    const ml = opts.minLevel != null ? opts.minLevel : blaMinLevelForScale(hx, M);
    if (!bqaFitsGpuMemory(M, ml, opts.maxStorageBytes || 0, opts.bqaByteCap || 0)) {
      return 'BLA';
    }
  }
  return 'BQA';
}

function resolveRequestedAlgo(opts, maxIters) {
  let m = null;
  if (typeof opts.algo === 'string') {
    const u = opts.algo.toUpperCase();
    if (u === 'PT' || u === 'BLA' || u === 'BQA') m = u;
  }
  if (!m) {
    m = opts.useBla === true ? 'BQA' : 'PT';
  }
  return maxIters >= AUTO_MIN_SKIP_ITERS ? m : 'PT';
}

/** Apply exact-M GPU+CPU memory fitting to the requested algo and minLevel (never switching BLA->PT). */
function fitSkipPlanForMemory(algo, hx, M, opts) {
  let effectiveAlgo = algo;
  let minLevel = opts.blaMinLevel != null ? opts.blaMinLevel : blaMinLevelForScale(hx, M);
  const maxStorageBytes = opts.maxSingleBytes || opts.maxStorageBytes || 0;
  const maxTotalBytes = opts.maxTotalBytes || 0;
  const bqaByteCap = opts.bqaByteCap || 0;

  if (effectiveAlgo === 'BQA' && !opts.algoPinned) {
    const bqaOverTotal = maxTotalBytes > 0 && estimateTotalBytes(M, 'BQA', minLevel) > maxTotalBytes;
    if (!bqaFitsGpuMemory(M, minLevel, maxStorageBytes, bqaByteCap) || bqaOverTotal) {
      effectiveAlgo = 'BLA';
    }
  }
  if (effectiveAlgo !== 'PT' && (maxStorageBytes > 0 || maxTotalBytes > 0)) {
    const fitted = minLevelForMemoryBudget(M, effectiveAlgo, minLevel, maxStorageBytes, maxTotalBytes);
    if (fitted < 0) {
      const n = Math.max(1, Math.floor(Number(M) || 0));
      minLevel = (31 - Math.clz32(Math.max(n - 1, 1))) + 1;
    } else {
      minLevel = fitted;
    }
  }
  return { algo: effectiveAlgo, minLevel };
}

function scaleBelowF64(xBd, n) {
  return !xBd.isZero() && !(n !== 0 && Number.isFinite(n));
}

function absReal(x) {
  return x.sign() >= 0 ? x : clone(x).abs();
}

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
    center = [toNumber(dx.div(sigmaBd)), toNumber(dy.div(sigmaBd))];
  }
  return { offsetX: 0, offsetY: 0, hx: 0, hy: 0, sigma: frexp(sigmaBd), size, center };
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
  const oxUnits = toNumber(dx.div(hxBd));
  const oyUnits = toNumber(dy.div(hyBd));
  return { offsetX: oxUnits * hx, offsetY: oyUnits * hy, hx, hy };
}

function viewCAbs(view) {
  return Math.hypot(view.offsetX, view.offsetY) + Math.hypot(view.hx, view.hy);
}

/**
 * Prepare everything needed to draw a deep-zoom view:
 *   - Reference orbit (reusing/extending cached orbit when origin+digits match)
 *   - GPU skip-table plan (`planSkipTable`, $O(L)$ metadata; built on GPU in `skipbuild.wgsl.js`)
 *   - Packed `vec4f` double-single orbit buffer (with optional tiny-Z encoding)
 */
export function prepareView(aim, maxIters, opts = {}) {
  const scale = realFrom(aim.hx);
  const digits = opts.digits != null ? opts.digits : digitsForScale(scale);
  const wantAlgo = resolveRequestedAlgo(opts, maxIters);

  const precomputedRef = opts.precomputedRef || null;
  const cache = opts.cache || null;
  const rawOriginKey = opts.origin ? preparedCacheKey(opts.origin, digits) : null;
  const keepPeriodicOrigin = !!(
    opts.origin && (
      (precomputedRef && precomputedRef.periodic)
      || (cache && cache.entry && cache.entry.ref && cache.entry.ref.periodic && cache.key === rawOriginKey)
    )
  );
  let origin = opts.origin
    ? { x: realFrom(opts.origin.x), y: realFrom(opts.origin.y) }
    : { x: realFrom(aim.x), y: realFrom(aim.y) };

  const key = keepPeriodicOrigin ? rawOriginKey : preparedCacheKey(origin, digits);
  const cacheMatch = !!(cache && cache.key === key && cache.entry);
  const cachedRef = cacheMatch ? cache.entry.ref : null;
  const needExtend = !!(cachedRef && !cachedRef.periodic && maxIters > cachedRef.M
    && cachedRef.M >= (cache.entry.maxIters | 0));
  const viewDigits = keepPeriodicOrigin ? Math.max(digits + 10, 34) : digits;
  const viewEarly = cacheMatch ? viewFromAim(aim, cache.entry.origin, viewDigits) : null;
  const cAbsEarly = viewEarly ? (opts.blaCAbs != null ? opts.blaCAbs : viewCAbs(viewEarly)) : null;
  const wantTinyZEarly = viewEarly ? wantTinyZPack(viewEarly.hx, viewEarly.hy, opts.tinyz) : false;
  const cachedHasTiny = !!(cache && cache.entry && cache.entry.orbit && cache.entry.orbit.hasTinyZ);
  const tinyZModeOk = !(cachedRef && cachedRef.tinyZ && cachedRef.tinyZ.size > 0 && wantTinyZEarly !== cachedHasTiny);

  if (viewEarly && cAbsEarly != null && !needExtend && tinyZModeOk && !precomputedRef) {
    const baked = cache.entry.blaCAbs ?? 0;
    const cAbsOk = !(cAbsEarly > baked * 1.25);
    const cachedAlgo = cache.entry.algo || 'PT';
    const fittedEarly = cachedRef
      ? fitSkipPlanForMemory(wantAlgo, viewEarly.hx, cachedRef.M, opts).algo
      : wantAlgo;
    if (cAbsOk && fittedEarly === cachedAlgo) {
      return { ...cache.entry, algo: fittedEarly, view: viewEarly, digits, maxIters, cacheHit: true, refMs: 0, blaMs: 0 };
    }
    if (cAbsOk && fittedEarly === 'PT' && cachedAlgo !== 'PT') {
      return { ...cache.entry, algo: 'PT', blaBuffer: null, blaPlan: null, view: viewEarly, digits, maxIters, cacheHit: true, refMs: 0, blaMs: 0 };
    }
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
    ref = cachedRef;
    orbit = cache.entry.orbit;
    refMs = 0;
  } else if (precomputedRef) {
    if (!precomputedRef.periodic && maxIters > precomputedRef.M && precomputedRef.M >= (opts.precomputedBudget || precomputedRef.M)) {
      ref = extendReference(precomputedRef, maxIters, { escapeR2: opts.escapeR2, shouldAbort });
      refMs = performance.now() - t0;
    } else {
      ref = precomputedRef;
      refMs = 0;
    }
  } else if (needExtend) {
    const nucleusBudget = opts.tryNucleusIters != null ? opts.tryNucleusIters : maxIters;
    const probeCap = Math.min(maxIters, 65536);
    const shouldProbeNucleus = !cachedRef._nucleusTried && nucleusBudget >= 65536 && digits <= 160 && probeCap >= 16384;
    if (shouldProbeNucleus) {
      const probe = cachedRef.M < probeCap
        ? extendReference(cachedRef, probeCap, { escapeR2: opts.escapeR2, shouldAbort })
        : cachedRef;
      if (probe && !probe.aborted && !(shouldAbort && shouldAbort())) {
        probe._nucleusTried = true;
        const nuc = (!probe.escaped && probe.M >= probeCap)
          ? findPeriodicNucleus(origin, aim, probe, digits, nucleusBudget, { shouldAbort })
          : null;
        if (shouldAbort && shouldAbort()) return null;
        if (nuc) {
          origin = nuc.origin;
          ref = nuc.ref;
          finalKey = preparedCacheKey(origin, digits);
          finalViewDigits = Math.max(digits + 10, 34);
          finalViewEarly = null;
        } else if (probe.M >= probeCap && maxIters > probeCap) {
          ref = extendReference(probe, maxIters, { escapeR2: opts.escapeR2, shouldAbort });
          if (ref) ref._nucleusTried = true;
        } else {
          ref = probe;
        }
      } else {
        ref = probe;
      }
    } else {
      ref = extendReference(cachedRef, maxIters, { escapeR2: opts.escapeR2, shouldAbort });
      if (ref && cachedRef._nucleusTried) ref._nucleusTried = true;
    }
    refMs = performance.now() - t0;
  } else {
    const nucleusBudget = opts.tryNucleusIters != null ? opts.tryNucleusIters : maxIters;
    const probeCap = Math.min(maxIters, 65536);
    const shouldProbeNucleus = nucleusBudget >= 65536 && digits <= 160 && probeCap >= 16384;
    if (shouldProbeNucleus) {
      const probe = computeReference(origin.x, origin.y, probeCap, { digits, scale, escapeR2: opts.escapeR2, shouldAbort });
      if (probe.aborted) return null;
      const nuc = probe.M >= probeCap
        ? findPeriodicNucleus(origin, aim, probe, digits, nucleusBudget, { shouldAbort })
        : null;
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
      ref = computeReference(origin.x, origin.y, maxIters, { digits, scale, escapeR2: opts.escapeR2, shouldAbort });
    }
    refMs = performance.now() - t0;
  }

  if ((ref && ref.aborted) || (shouldAbort && shouldAbort())) return null;
  const t1 = performance.now();

  const view = finalViewEarly || viewFromAim(aim, origin, finalViewDigits);
  const cAbs = opts.blaCAbs != null ? opts.blaCAbs : viewCAbs(view);
  const blaEps = opts.blaEps != null ? opts.blaEps : blaEpsForScale(view.hx);
  const skipPlan = fitSkipPlanForMemory(wantAlgo, view.hx, ref.M, opts);
  const finalAlgo = skipPlan.algo;
  const blaPlan = (finalAlgo === 'BQA' || finalAlgo === 'BLA')
    ? planSkipTable(ref.M, finalAlgo, { eps: blaEps, cAbs, minLevel: skipPlan.minLevel })
    : null;
  const t2 = performance.now();

  const wantTinyZ = wantTinyZPack(view.hx, view.hy, opts.tinyz);
  const needRepack = cacheHitRef
    && !!(ref.tinyZ && ref.tinyZ.size > 0)
    && (wantTinyZ !== !!(orbit && orbit.hasTinyZ));
  if (!cacheHitRef || needRepack) {
    orbit = packOrbitArray(ref, { tinyz: wantTinyZ });
  }

  const entry = {
    algo: finalAlgo,
    origin,
    ref,
    orbit,
    blaBuffer: null,
    blaPlan,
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
