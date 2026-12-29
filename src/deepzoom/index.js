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
  DEFAULT_VISUAL_EPS,
  MAX_AUTO_ITERS,
  MAX_REFINE_HOPS,
  antennaLowerBound,
  initialProbeBudget,
  extractCoarseEscape,
  analyzeCoarseEscape,
} from './autoIters.js';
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
  buildBLA,
  buildBQA,
  packBLABuffer,
  skipBufferAlgo,
  skipTableEntryCount,
  skipTableBytes,
  orbitBufferBytes,
} from './perturbation.js';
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
 * IEEE-754 f32 precision and bandwidth constants governing automatic algo selection:
 *   - F32_MANTISSA_BITS   = 24   (ε = 2^-24: linear BLA truncation precision)
 *   - BQA_RADIUS_GAIN_BITS = 12  (√ε / ε = 2^12: quadratic BQA radius advantage)
 *   - F32_UNDERFLOW_BITS  = 126  (2^-126: f32 normal floor where GPU skips Q·δ²)
 *   - BQA_BANDWIDTH_RATIO = 4/3  (32 B / 24 B exact SoA entry size ratio vs BLA)
 *   - AUTO_BQA_MIN_BITS   = 32   (~2.3e-10: minimum depth with 8+ bits past R_BQA(l_min) ≈ 2^-24)
 *   - AUTO_BQA_BASE_BITS  = 40   (~9.1e-13: depth where BQA beats f32 PT at any budget)
 */
export const AUTO_MIN_SKIP_ITERS = 4096;
export const F32_MANTISSA_BITS = 24;
export const BQA_RADIUS_GAIN_BITS = 12;
export const F32_UNDERFLOW_BITS = 126;
export const BQA_BANDWIDTH_RATIO = 32 / 24;
export const AUTO_BQA_MIN_BITS = 32;
export const AUTO_BQA_BASE_BITS = 40;
export const AUTO_BQA_SCALE = Math.pow(2, -AUTO_BQA_BASE_BITS); // ~9.09e-13
export const AUTO_BQA_HIGH_ITER_SCALE = Math.pow(2, -AUTO_BQA_MIN_BITS); // ~2.33e-10
export const AUTO_BQA_HIGH_ITER_MIN = 50000;
export const AUTO_BLA_SCALE = Math.pow(2, -(F32_UNDERFLOW_BITS * 2)); // ~1.38e-76 (qActive <= 50%)
export const AUTO_BLA_FORCE_SCALE = F32E_DEPTH_THRESHOLD; // 1e-151 (tiny-Z gate)
export const AUTO_BLA_HIGH_ITER_MAX = 2000000;
/** Default BQA table ceiling (256 MiB) when device storageLimit is not supplied. */
export const AUTO_BQA_MAX_BYTES = 256 * 1024 * 1024;

const LOG2_10 = Math.LOG2E * Math.LN10;
const TINYZ_DEPTH_BITS = -Math.log2(F32E_DEPTH_THRESHOLD); // ~501.6 bits

/**
 * Auto tiny-Z once the larger half-extent hits the tiny-Z depth gate (1e-151).
 * l8 (1e-180) and l9 (1e-220) pack |Z| < 2^-124 automatically, while shallower
 * views stay on lean plain shaders unless tinyz is forced on.
 */
export const TINYZ_AUTO_SCALE = F32E_DEPTH_THRESHOLD;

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
 * headroom for orbit length `M` and tree `minLevel`. When false, BLA (24 B/entry)
 * is preferred to avoid WebGPU storage-limit failures and VRAM pressure.
 */
export function bqaFitsGpuMemory(M, minLevel, maxStorageBytes = 0, bqaByteCap = 0) {
  const n = Math.floor(Number(M) || 0);
  if (n < 1) return true;
  const bqaBytes = skipTableBytes(n, 'BQA', minLevel);
  if (bqaByteCap > 0 && bqaBytes > bqaByteCap) return false;
  if (maxStorageBytes > 0) {
    // Hard WebGPU single-buffer limit (maxStorageBufferBindingSize / maxBufferSize).
    if (bqaBytes > maxStorageBytes) return false;
    const orbitBytes = orbitBufferBytes(n);
    // Constrained GPUs (<= 256 MiB limit, e.g. mobile / default WebGPU tier) need
    // stricter VRAM headroom because orbit + skip table + G-buffers share memory.
    const constrained = maxStorageBytes <= 256 * 1024 * 1024;
    const singleRatio = constrained ? 0.5 : 0.75;
    const combinedRatio = constrained ? 1.1 : 1.25;
    if (bqaBytes > maxStorageBytes * singleRatio) return false;
    if (orbitBytes + bqaBytes > maxStorageBytes * combinedRatio) return false;
    return true;
  }
  return bqaBytes <= AUTO_BQA_MAX_BYTES;
}

/**
 * Raise `minLevel` (if needed) so a skip table for `algo` fits inside `maxStorageBytes`.
 * Returns `-1` if even the root level cannot fit.
 */
export function minLevelForMemoryBudget(M, algo, baseMinLevel, maxStorageBytes) {
  if (!(maxStorageBytes > 0) || algo === 'PT') return baseMinLevel;
  const n = Math.floor(Number(M) || 0);
  if (n < 1) return baseMinLevel;
  const L = (31 - Math.clz32(Math.max(n - 1, 1))) + 1;
  let ml = Math.max(0, Math.min(baseMinLevel | 0, L));
  while (ml <= L && skipTableBytes(n, algo, ml) > maxStorageBytes) {
    ml++;
  }
  return ml <= L ? ml : -1;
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
  return viewHalfExtent(hx, hy) <= TINYZ_AUTO_SCALE;
}

/**
 * Pack the tiny-Z orbit encoding. Only in extended scale (the plain f32
 * shader would misread the packed words).
 * `forced`: `true` pins on, `false` pins off, `null`/`undefined` follows auto.
 *
 * Allowed across the entire extended (`f32e`) range: `packOrbitArray` only sets
 * `orbit.hasTinyZ = true` when `ref.tinyZ` actually contains a |Z_m| < 2^-124 sample,
 * so orbits without tiny-Z samples stay on the lean non-tinyZ shader with zero overhead,
 * while deep minibrots past ~1e-76 (where |Z_P| ~ √s falls below f32's 2^-126 normal
 * floor) never flush Z_P to zero and teleport onto the reference origin.
 */
export function wantTinyZPack(hx, hy = hx, forced = null) {
  const s = viewHalfExtent(hx, hy);
  if (!(s > 0) || s >= EXTENDED_SCALE_THRESHOLD) return false;
  if (forced === false) return false;
  return true;
}

/**
 * Analytical Three-Regime Cost Model for automatic shader selection when URL does not pin `algo=`.
 *
 * Balances three regimes derived from IEEE-754 f32 perturbation arithmetic and bandwidth:
 *   1. PT vs Skip Table: BQA's quadratic validity radius R_BQA ≈ 2^-12 / |A_l| needs
 *      depth b >= 32 bits (and effective depth b + 3.5·log2(N/50k) >= 40) to amortize
 *      probe overhead over native f32 PT; budgets < 4096 always stay on PT.
 *   2. BQA vs BLA: BQA adds +12 bits of radius (R_BQA / R_BLA = 2^12) at 4/3 the
 *      memory/bandwidth (32 B vs 24 B) while Q·δ² is disabled below f32 underflow
 *      (2^-126, leaving active fraction q = min(1, 126/b)). Once depth pushes
 *      expected BQA advantage below 4/3 (b ≳ 252, ~1e-76) or hits tiny-Z (b >= 502),
 *      BLA wins both GPU throughput and VRAM.
 *   3. GPU Memory Fit: Whenever BQA exceeds device storage/VRAM headroom, downgrade
 *      BQA → BLA proactively (25% smaller table, faster CPU build).
 *
 * @param hx view half-width (number, string, or jampary Real)
 * @param {number} [imax=0] active iteration budget (0 = not yet known)
 * @param {{ maxStorageBytes?: number, bqaByteCap?: number, orbitLen?: number, minLevel?: number }} [opts]
 * @returns {'PT' | 'BLA' | 'BQA'}
 */
export function autoAlgoForView(hx, imax = 0, opts = {}) {
  const N = Math.max(0, imax | 0);
  if (N > 0 && N < AUTO_MIN_SKIP_ITERS) return 'PT';

  const b = zoomDepthBits(hx);
  if (!(b > 0)) return 'PT';

  // 1. PT vs Skip-table gate (effective quadratic skip headroom).
  const iterDepthBonus = N > AUTO_BQA_HIGH_ITER_MIN
    ? 3.5 * Math.log2(N / AUTO_BQA_HIGH_ITER_MIN)
    : 0;
  if (b < AUTO_BQA_MIN_BITS || (b + iterDepthBonus) < AUTO_BQA_BASE_BITS) {
    return 'PT';
  }

  // 2. BQA vs BLA cost model.
  // In tiny-Z (<= 1e-151), >75% of depth is in f32 underflow and extra BQA payload
  // registers reduce GPU occupancy — linear BLA wins decisively.
  if (b >= TINYZ_DEPTH_BITS) return 'BLA';

  const qActive = Math.min(1, F32_UNDERFLOW_BITS / b);
  const radGain = BQA_RADIUS_GAIN_BITS / Math.max(12, b - F32_MANTISSA_BITS);
  const iterDensity = N > 0 ? N / b : 1000;
  const rebaseBoost = 1 + 0.15 * Math.max(0, Math.log2(Math.max(1, iterDensity / 2000)));
  const bqaAdvantage = 1 + 6.0 * qActive * radGain * rebaseBoost;
  if (bqaAdvantage < BQA_BANDWIDTH_RATIO) {
    return 'BLA';
  }

  // 3. GPU memory fit gate: fall back to BLA (24 B/entry) when BQA (32 B/entry)
  // exceeds WebGPU storage or VRAM headroom.
  const M = opts.orbitLen > 0 ? opts.orbitLen : N;
  if (M > 0) {
    const ml = opts.minLevel != null ? opts.minLevel : blaMinLevelForScale(hx, M);
    if (!bqaFitsGpuMemory(M, ml, opts.maxStorageBytes || 0, opts.bqaByteCap || 0)) {
      return 'BLA';
    }
  }
  return 'BQA';
}

/** Backwards-compatible predicate: true whenever auto algo uses a skip table (BLA or BQA). */
export function shouldAutoBla(hx, imax = 0, opts = {}) {
  return autoAlgoForView(hx, imax, opts) !== 'PT';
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
  return maxIters >= AUTO_MIN_SKIP_ITERS ? m : 'PT';
}

/** Apply exact-M GPU memory fitting to the requested algo and minLevel. */
function fitSkipPlanForMemory(algo, hx, M, opts) {
  let effectiveAlgo = algo;
  let minLevel = opts.blaMinLevel != null
    ? opts.blaMinLevel
    : blaMinLevelForScale(hx, M);
  const maxStorageBytes = opts.maxStorageBytes || 0;
  const bqaByteCap = opts.bqaByteCap || 0;

  if (effectiveAlgo === 'BQA' && !opts.algoPinned) {
    if (!bqaFitsGpuMemory(M, minLevel, maxStorageBytes, bqaByteCap)) {
      effectiveAlgo = 'BLA';
    }
  }
  if (effectiveAlgo !== 'PT' && maxStorageBytes > 0) {
    const fitted = minLevelForMemoryBudget(M, effectiveAlgo, minLevel, maxStorageBytes);
    if (fitted < 0) {
      effectiveAlgo = 'PT';
    } else {
      minLevel = fitted;
    }
  }
  return { algo: effectiveAlgo, minLevel };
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
    const fittedEarly = cachedRef
      ? fitSkipPlanForMemory(wantAlgo, viewEarly.hx, cachedRef.M, opts).algo
      : wantAlgo;
    // Honor PT↔BLA↔BQA algo switches even on orbit cache hits.
    if (cAbsOk && fittedEarly === cachedAlgo) {
      return {
        ...cache.entry,
        algo: fittedEarly,
        view: viewEarly,
        digits,
        maxIters,
        cacheHit: true,
        refMs: 0,
        blaMs: 0,
      };
    }
    if (cAbsOk && fittedEarly === 'PT' && cachedAlgo !== 'PT') {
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
    const nucleusBudget = opts.tryNucleusIters != null ? opts.tryNucleusIters : maxIters;
    const probeCap = Math.min(maxIters, 65536);
    const shouldProbeNucleus = !cachedRef._nucleusTried
      && nucleusBudget >= 65536
      && digits <= 160
      && probeCap >= 16384;
    if (shouldProbeNucleus) {
      const probe = cachedRef.M < probeCap
        ? extendReference(cachedRef, probeCap, { escapeR2: opts.escapeR2, shouldAbort })
        : cachedRef;
      if (probe && !probe.aborted && !(shouldAbort && shouldAbort())) {
        probe._nucleusTried = true;
        let nuc = null;
        if (!probe.escaped && probe.M >= probeCap) {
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
  // Re-check GPU memory fit against the exact orbit length ref.M (which may be
  // much smaller than maxIters when a periodic nucleus or early escape occurs,
  // or require BQA → BLA downgrade / minLevel raise on tight GPU storage limits).
  const skipPlan = fitSkipPlanForMemory(wantAlgo, view.hx, ref.M, opts);
  const finalAlgo = skipPlan.algo;
  const blaMinLevel = skipPlan.minLevel;
  let bla = null;
  if (finalAlgo === 'BQA') {
    bla = buildBQA(ref, { eps: blaEps, cAbs, minLevel: blaMinLevel, shouldAbort });
    if (!bla) return null;
  } else if (finalAlgo === 'BLA') {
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
    algo: finalAlgo,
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
