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
  buildBLA,
  buildBQA,
  packBLABuffer,
  planSkipTable,
  skipBufferAlgo,
  skipTableEntryCount,
  skipTableBytes,
  orbitBufferBytes,
} from './perturbation.js';
import {
  EXTENDED_SCALE_THRESHOLD,
  F32E_DEPTH_THRESHOLD,
  ORBIT_DS_THRESHOLD,
} from './shaders.wgsl.js';

export {
  computeReference,
  extendReference,
  findPeriodicNucleus,
  detectRunningMinPeriods,
  buildBLA,
  buildBQA,
  packBLABuffer,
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
export function bqaFitsGpuMemory(M, minLevel, maxStorageBytes = 0, bqaByteCap = 0, orbitDs = true) {
  const n = Math.floor(Number(M) || 0);
  if (n < 1) return true;
  const bqaBytes = skipTableBytes(n, 'BQA', minLevel);
  if (bqaByteCap > 0 && bqaBytes > bqaByteCap) return false;
  if (maxStorageBytes > 0) {
    // Hard WebGPU single-buffer limit (maxStorageBufferBindingSize / maxBufferSize).
    if (bqaBytes > maxStorageBytes) return false;
    const orbitBytes = orbitBufferBytes(n, orbitDs);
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
 * Estimate combined CPU + GPU working-set memory in bytes for orbit length `M`,
 * shader `algo`, and tree `minLevel` (orbit GPU buffer + skip table + CPU Float64
 * reference + packed Float32 transfer array).
 */
export function estimateTotalBytes(M, algo, minLevel = 1, orbitDs = true) {
  const n = Math.max(0, Math.floor(Number(M) || 0));
  if (n < 1) return 0;
  const gpuOrbit = orbitBufferBytes(n, orbitDs);
  const gpuSkip = skipTableBytes(n, algo, minLevel);
  const cpuOrbit = (16 + (orbitDs ? 16 : 8)) * n;
  return gpuOrbit + gpuSkip + cpuOrbit;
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
  orbitDs = true,
  maxMinLevel = null,
) {
  if ((!(maxStorageBytes > 0) && !(maxTotalBytes > 0)) || algo === 'PT') return baseMinLevel;
  const n = Math.floor(Number(M) || 0);
  if (n < 1) return baseMinLevel;
  const L = (31 - Math.clz32(Math.max(n - 1, 1))) + 1;
  const capLv = maxMinLevel != null ? Math.max(baseMinLevel | 0, Math.min(maxMinLevel | 0, L)) : L;
  let ml = Math.max(0, Math.min(baseMinLevel | 0, capLv));
  while (ml <= capLv) {
    const skipOk = !(maxStorageBytes > 0) || skipTableBytes(n, algo, ml) <= maxStorageBytes;
    const totalOk = !(maxTotalBytes > 0) || estimateTotalBytes(n, algo, ml, orbitDs) <= maxTotalBytes;
    if (skipOk && totalOk) return ml;
    ml++;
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
  const orbitDs = budget.orbitDs != null ? !!budget.orbitDs : wantOrbitDs(hx);
  if (!(maxSingleBytes > 0) && !(maxTotalBytes > 0) && !(bqaByteCap > 0)) {
    return maxCap;
  }

  const fitsAt = (M, allowHighMinLevel = false) => {
    const orb = orbitBufferBytes(M, orbitDs);
    if (maxSingleBytes > 0 && orb > maxSingleBytes) return false;
    if (a === 'PT') {
      return !(maxTotalBytes > 0 && estimateTotalBytes(M, 'PT', 0, orbitDs) > maxTotalBytes);
    }
    const baseMin = budget.blaMinLevel != null ? budget.blaMinLevel : blaMinLevelForScale(hx, M);
    // Keep a fast skip table (avoid raising minLevel all the way to L) unless minIters requires it.
    const capLv = allowHighMinLevel ? null : Math.max(baseMin, Math.min(6, baseMin + 2));
    const ml = minLevelForMemoryBudget(M, a, baseMin, maxSingleBytes, maxTotalBytes, orbitDs, capLv);
    if (ml < 0) return false;
    if (a === 'BQA' && !bqaFitsGpuMemory(M, ml, maxSingleBytes, bqaByteCap, orbitDs)) {
      return false;
    }
    return !(maxTotalBytes > 0 && estimateTotalBytes(M, a, ml, orbitDs) > maxTotalBytes);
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
export const MOBILE_BUDGET_TINY_BYTES = 128 * MIB;
export const MOBILE_BUDGET_MIN_BYTES = 256 * MIB;
export const MOBILE_BUDGET_MID_BYTES = 512 * MIB;
export const MOBILE_BUDGET_MAX_BYTES = 1024 * MIB;

/**
 * Resolve unified CPU+GPU memory limits from device signals (`storageLimit`,
 * `navigator.deviceMemory`, and compact/mobile viewport).
 *
 * Mobile Balanced tiers (256-1024 MiB):
 *   - When `deviceMemoryGb > 0` (Android/Chromium): clamp `deviceMemory * 12%` to [256, 1024] MiB.
 *   - When `deviceMemoryGb == 0` (iOS/WebKit): infer device class from WebGPU `storageLimit`
 *     (>=1 GiB -> 1024 MiB, >=512 MiB -> 512 MiB, >=256 MiB or unknown -> 256 MiB).
 */
export function resolveMemoryBudget({
  compact = false,
  deviceMemoryGb = 0,
  storageLimit = 0,
  exportLognu = false,
  breakSafeLimits = false,
  learnedMaxBytes = 0,
  gpuBqaByteCap = 0,
  orbitDs = true,
  minIters = 2048,
  maxIters = MAX_AUTO_ITERS,
} = {}) {
  const hardLimit = Math.max(0, Math.floor(Number(storageLimit) || 0));
  const bqaByteCap = Math.max(0, Math.floor(Number(gpuBqaByteCap) || 0));
  if (breakSafeLimits) {
    return {
      maxStorageBytes: hardLimit,
      maxSingleBytes: hardLimit,
      maxTotalBytes: 0,
      bqaByteCap,
      orbitDs: !!orbitDs,
      minIters,
      maxIters,
    };
  }

  const devMem = Number(deviceMemoryGb) > 0 ? Number(deviceMemoryGb) : 0;
  let maxTotalBytes = 0;
  if (!exportLognu) {
    if (compact) {
      if (devMem > 0) {
        const raw = Math.floor(devMem * GIB * 0.12);
        maxTotalBytes = Math.max(MOBILE_BUDGET_MIN_BYTES, Math.min(MOBILE_BUDGET_MAX_BYTES, raw));
        if (hardLimit > 0) {
          maxTotalBytes = Math.min(maxTotalBytes, Math.max(MOBILE_BUDGET_TINY_BYTES, hardLimit * 2));
        }
      } else if (hardLimit >= 1024 * MIB) {
        maxTotalBytes = MOBILE_BUDGET_MAX_BYTES;
      } else if (hardLimit >= 512 * MIB) {
        maxTotalBytes = MOBILE_BUDGET_MID_BYTES;
      } else if (hardLimit >= 256 * MIB || hardLimit === 0) {
        maxTotalBytes = MOBILE_BUDGET_MIN_BYTES;
      } else {
        maxTotalBytes = Math.max(MOBILE_BUDGET_TINY_BYTES, Math.floor(hardLimit * 1.5));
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

  return {
    maxStorageBytes: maxSingleBytes,
    maxSingleBytes,
    maxTotalBytes,
    bqaByteCap,
    orbitDs: !!orbitDs,
    minIters,
    maxIters,
  };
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
  const orbitDs = budget.orbitDs != null ? !!budget.orbitDs : wantOrbitDs(hx);

  const checkAt = (iters, a, allowRaiseMinLevel = true) => {
    const orb = orbitBufferBytes(iters, orbitDs);
    const singleOk = !(maxSingleBytes > 0 && orb > maxSingleBytes);
    if (a === 'PT') {
      const totalBytes = estimateTotalBytes(iters, 'PT', 0, orbitDs);
      return {
        fits: singleOk && !(maxTotalBytes > 0 && totalBytes > maxTotalBytes),
        minLevel: 0,
        totalBytes,
      };
    }
    const baseMin = budget.blaMinLevel != null ? budget.blaMinLevel : blaMinLevelForScale(hx, iters);
    const L = (31 - Math.clz32(Math.max(iters - 1, 1))) + 1;
    let effMl = baseMin;
    let fitsSkip = true;
    if (allowRaiseMinLevel) {
      const ml = minLevelForMemoryBudget(iters, a, baseMin, maxSingleBytes, maxTotalBytes, orbitDs);
      fitsSkip = ml >= 0;
      effMl = ml >= 0 ? ml : L;
    } else if (maxSingleBytes > 0 && skipTableBytes(iters, a, baseMin) > maxSingleBytes) {
      fitsSkip = false;
    }
    const bqaOk = a !== 'BQA' || bqaFitsGpuMemory(iters, effMl, maxSingleBytes, bqaByteCap, orbitDs);
    const totalBytes = estimateTotalBytes(iters, a, effMl, orbitDs);
    const totalOk = !(maxTotalBytes > 0 && totalBytes > maxTotalBytes);
    return {
      fits: singleOk && fitsSkip && bqaOk && totalOk,
      minLevel: effMl,
      totalBytes,
    };
  };

  // When algo is not pinned, prefer BQA -> BLA before raising minLevel on BQA.
  const first = checkAt(M, wantAlgo, !(wantAlgo === 'BQA' && !algoPinned));
  if (first.fits) {
    return {
      fits: true,
      algo: wantAlgo,
      iters: M,
      minLevel: first.minLevel,
      requestedBytes: first.totalBytes,
      fittedBytes: first.totalBytes,
    };
  }

  let effectiveAlgo = wantAlgo;
  if (effectiveAlgo === 'BQA' && !algoPinned) {
    effectiveAlgo = 'BLA';
    const blaCheck = checkAt(M, 'BLA', true);
    if (blaCheck.fits) {
      return {
        fits: true,
        algo: 'BLA',
        iters: M,
        minLevel: blaCheck.minLevel,
        requestedBytes: first.totalBytes,
        fittedBytes: blaCheck.totalBytes,
      };
    }
  }

  // Keep BLA/BQA (never fall back to PT); reduce iterations to fit memory budget.
  const degradedIters = maxItersForMemoryBudget(effectiveAlgo, hx, budget);
  const fitted = checkAt(degradedIters, effectiveAlgo, true);
  return {
    fits: false,
    algo: effectiveAlgo,
    iters: degradedIters,
    minLevel: fitted.minLevel,
    requestedBytes: first.totalBytes,
    fittedBytes: fitted.totalBytes,
  };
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
 * Enable double-single (`vec4f`, 16 B/step) orbit packing for `scale < ORBIT_DS_THRESHOLD`
 * (`1e-40`) unless explicitly overridden (`forced = true|false`).
 * Shallower views stay on lean `vec2f` (8 B/step) orbits (half VRAM & orbit bandwidth).
 * Note: `packOrbitArray` still upgrades to `vec4f` automatically if `hasTinyZ` is true.
 */
export function wantOrbitDs(hx, hy = hx, forced = null) {
  if (forced === true) return true;
  if (forced === false) return false;
  const s = viewHalfExtent(hx, hy);
  return s > 0 && s < ORBIT_DS_THRESHOLD;
}

/**
 * Analytical Three-Regime Cost Model for automatic shader selection when URL does not pin `algo=`.
 *
 * Balances three regimes derived from IEEE-754 f32 perturbation arithmetic and boundary-layer skipping:
 *   1. PT vs Skip Table: BQA's quadratic validity radius R_BQA ≈ 2^-12 / |A_l| needs
 *      depth b >= 32 bits (and effective depth b + 3.5·log2(N/50k) >= 40) to amortize
 *      probe overhead over native f32 PT; budgets < 4096 always stay on PT.
 *   2. BQA vs BLA: Even at ultra-deep zooms (including tiny-Z), skipping happens in
 *      the shallow boundary layer (|w| ~ R_BQA) while the deep core runs after a rebase,
 *      so BQA's quadratic advantage decays only logarithmically with depth rather than
 *      1/b². High-iteration / high-density views (`l3-e21`..`l5-e693`) stay on BQA;
 *      ultra-deep low-density views (`l5-e1000` with low N/b) switch to BLA.
 *   3. GPU Memory Fit: Whenever BQA exceeds device storage/VRAM headroom, downgrade
 *      BQA → BLA proactively (25% smaller table, faster CPU build).
 *
 * @param hx view half-width (number, string, or jampary Real)
 * @param {number} [imax=0] active iteration budget (0 = not yet known)
 * @param {{ maxStorageBytes?: number, bqaByteCap?: number, orbitLen?: number, minLevel?: number, orbitDs?: boolean }} [opts]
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

  // 2. BQA vs BLA boundary-layer cost model.
  const deepSkipRatio = Math.max(0, Math.log2(Math.max(1, b / F32_UNDERFLOW_BITS)));
  const iterDensity = N > 0 ? N / b : 1000;
  const rebaseBoost = 1 + 0.20 * Math.max(0, Math.log2(Math.max(1, iterDensity / 1000)));
  const bqaAdvantage = 1 + 0.85 * rebaseBoost / (1 + 0.35 * deepSkipRatio);
  if (bqaAdvantage < BQA_BANDWIDTH_RATIO) {
    return 'BLA';
  }

  // 3. GPU memory fit gate: fall back to BLA (24 B/entry) when BQA (32 B/entry)
  // exceeds WebGPU storage or VRAM headroom.
  const M = opts.orbitLen > 0 ? opts.orbitLen : N;
  if (M > 0) {
    const ml = opts.minLevel != null ? opts.minLevel : blaMinLevelForScale(hx, M);
    const orbitDs = opts.orbitDs != null ? !!opts.orbitDs : wantOrbitDs(hx);
    if (!bqaFitsGpuMemory(M, ml, opts.maxStorageBytes || 0, opts.bqaByteCap || 0, orbitDs)) {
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

/** Apply exact-M GPU+CPU memory fitting to the requested algo and minLevel (never switching BLA->PT). */
function fitSkipPlanForMemory(algo, hx, M, opts) {
  let effectiveAlgo = algo;
  let minLevel = opts.blaMinLevel != null
    ? opts.blaMinLevel
    : blaMinLevelForScale(hx, M);
  const maxStorageBytes = opts.maxSingleBytes || opts.maxStorageBytes || 0;
  const maxTotalBytes = opts.maxTotalBytes || 0;
  const bqaByteCap = opts.bqaByteCap || 0;
  const orbitDs = opts.orbitDs != null ? !!opts.orbitDs : wantOrbitDs(hx);

  if (effectiveAlgo === 'BQA' && !opts.algoPinned) {
    const bqaOverTotal = maxTotalBytes > 0 && estimateTotalBytes(M, 'BQA', minLevel, orbitDs) > maxTotalBytes;
    if (!bqaFitsGpuMemory(M, minLevel, maxStorageBytes, bqaByteCap, orbitDs) || bqaOverTotal) {
      effectiveAlgo = 'BLA';
    }
  }
  if (effectiveAlgo !== 'PT' && (maxStorageBytes > 0 || maxTotalBytes > 0)) {
    const fitted = minLevelForMemoryBudget(M, effectiveAlgo, minLevel, maxStorageBytes, maxTotalBytes, orbitDs);
    if (fitted < 0) {
      const n = Math.max(1, Math.floor(Number(M) || 0));
      minLevel = (31 - Math.clz32(Math.max(n - 1, 1))) + 1;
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
  const wantDsEarly = viewEarly
    ? wantOrbitDs(viewEarly.hx, viewEarly.hy, opts.orbitDs)
    : false;
  const cachedHasTiny = !!(cache && cache.entry && cache.entry.orbit && cache.entry.orbit.hasTinyZ);
  const cachedOrbitDs = !!(cache && cache.entry && cache.entry.orbit && cache.entry.orbit.orbitDs);
  const effectiveWantDsEarly = wantDsEarly || (wantTinyZEarly && !!(cachedRef && cachedRef.tinyZ && cachedRef.tinyZ.size > 0));
  const tinyZModeOk = !(cachedRef && cachedRef.tinyZ && cachedRef.tinyZ.size > 0
    && wantTinyZEarly !== cachedHasTiny);
  const orbitDsModeOk = !cacheMatch || (effectiveWantDsEarly === cachedOrbitDs);
  const wantGpuSkip = !!opts.gpuSkipTable;
  const gpuSkipModeOk = !cacheMatch || (wantGpuSkip === !!cache.entry.gpuSkipTable);
  if (viewEarly && cAbsEarly != null && !needExtend && tinyZModeOk && orbitDsModeOk && gpuSkipModeOk && !precomputedRef) {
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
        blaPlan: null,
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
  let blaBuffer = null;
  let blaPlan = null;
  if (finalAlgo === 'BQA' || finalAlgo === 'BLA') {
    if (wantGpuSkip) {
      blaPlan = planSkipTable(ref.M, finalAlgo, { eps: blaEps, cAbs, minLevel: blaMinLevel });
    } else if (finalAlgo === 'BQA') {
      bla = buildBQA(ref, { eps: blaEps, cAbs, minLevel: blaMinLevel, shouldAbort });
      if (!bla) return null;
      blaBuffer = packBLABuffer(bla);
    } else {
      bla = buildBLA(ref, { eps: blaEps, cAbs, minLevel: blaMinLevel, shouldAbort });
      if (!bla) return null;
      blaBuffer = packBLABuffer(bla);
    }
  }
  const t2 = performance.now();

  const wantTinyZ = wantTinyZPack(view.hx, view.hy, opts.tinyz);
  const wantDs = wantOrbitDs(view.hx, view.hy, opts.orbitDs);
  const effectiveWantDs = wantDs || (wantTinyZ && !!(ref.tinyZ && ref.tinyZ.size > 0));
  const needRepack = cacheHitRef && (
    (!!(ref.tinyZ && ref.tinyZ.size > 0) && (wantTinyZ !== !!(orbit && orbit.hasTinyZ)))
    || (effectiveWantDs !== !!(orbit && orbit.orbitDs))
  );
  if (!cacheHitRef || needRepack) {
    orbit = packOrbitArray(ref, { tinyz: wantTinyZ, ds: wantDs });
  }

  const entry = {
    algo: finalAlgo,
    origin,
    ref,
    bla,
    orbit,
    blaBuffer,
    blaPlan,
    gpuSkipTable: wantGpuSkip,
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
