/**
 * Deep zoom Mandelbrot: BigDecimal reference → WebGPU storage buffer,
 * perturbation + BLA (GPU). Series approximation is intentionally omitted.
 */
export {
  bd, rounding, digitsForScale, toNumber, negLog10Abs,
  add, sub, mul, div, trimToDigits, bdFrexp, bdDeltaDivScale,
} from './bd.js';
export { searchOriginNewtonRaphson, autoIterations } from './search.js';
export {
  originFromScoutPixel,
  shouldUpgradeOrigin,
  pendingWinnerStillDeep,
} from './scout.js';

import { bd, sub, div, rounding, digitsForScale, toNumber, trimToDigits, bdFrexp, cmp } from './bd.js';
import { computeReference, extendReference, packOrbitArray, itersForScale } from './reference.js';
import { buildBLA, packBLABuffer } from './bla.js';
import { EXTENDED_SCALE_THRESHOLD, F32EI_DEPTH_THRESHOLD } from './shaders.wgsl.js';

/** Cache key for reusable reference orbit + BLA (view offsets recomputed separately). */
export function preparedCacheKey(origin, digits) {
  // Use BD strings — bare toNumber(origin) collapses distinct ultra-deep centers.
  // maxIters is not part of the key: higher budgets extend the cached orbit.
  return `${bd(origin.x).toString()}|${bd(origin.y).toString()}|${digits | 0}`;
}

/**
 * BLA validity ε — f32 mantissa: 2^-24.
 * (No depth ladder; number-type ε, not zoom-dependent.)
 */
export function blaEpsForScale(_hx) {
  return Math.pow(2, -24);
}

/** BLA minLevel: skip level 0 (1-step skips); verified 0% mask / 0 MAE via test:bla-eps. */
export function blaMinLevelForScale(_hx) {
  return 1;
}

/**
 * Auto-BLA when view |c| is small enough for skips to amortize O(M) table build.
 * Single-step R ≈ ε|A| − |c|/|A|; shallow |c| kills radii.
 * Depth gate (~L≥20), not iter budget — matches Very Plotter scale auto-BLA.
 * See README: Thompson BLA, Very Plotter.
 */
export const AUTO_BLA_SCALE = 1e-20;

/**
 * Auto tiny-Z once the larger half-extent hits the f32ei depth gate (1e-151).
 * Matches f32ei activation so f32eh never needs tiny-Z variants; l8 (1e-180)
 * and l9 (1e-220) pack |Z| < 2^-124 automatically, while shallower views stay
 * on lean plain shaders unless the URL has tinyz.
 */
export const TINYZ_AUTO_SCALE = F32EI_DEPTH_THRESHOLD;

function halfExtent(v) {
  const n = Math.abs(typeof v === 'number' ? v : toNumber(bd(v)));
  return Number.isFinite(n) ? n : 0;
}

/** Larger of |hx| and |hy| (the scale the extended / tiny-Z gates use). */
export function viewHalfExtent(hx, hy = hx) {
  return Math.max(halfExtent(hx), halfExtent(hy), 1e-300);
}

/** True when zoom alone should turn tiny-Z on and write it into the URL. */
export function shouldAutoTinyZ(hx, hy = hx) {
  return viewHalfExtent(hx, hy) <= TINYZ_AUTO_SCALE;
}

/**
 * Pack the tiny-Z orbit encoding. Only in extended scale (the plain f32
 * shader would misread the packed words). `forced` is the URL flag.
 */
export function wantTinyZPack(hx, hy = hx, forced = false) {
  const s = viewHalfExtent(hx, hy);
  if (!(s > 0) || s >= EXTENDED_SCALE_THRESHOLD) return false;
  return !!forced || s <= TINYZ_AUTO_SCALE;
}

/** @param hx view half-width (number or BigDecimal) */
export function shouldAutoBla(hx) {
  const x = typeof hx === 'number' ? null : bd(hx);
  const s = Math.abs(typeof hx === 'number' ? hx : toNumber(x));
  if (Number.isFinite(s) && s > 0) return s <= AUTO_BLA_SCALE;
  // Nonzero half-extent that flushed to 0 in f64 is deeper than 1e-20.
  return !!(x && x.bigint !== 0n);
}

/** True when a nonzero half-extent flushed to 0 in f64 (~1e-324). */
function scaleBelowF64(xBd, n) {
  return xBd.bigint !== 0n && !(n !== 0 && Number.isFinite(n));
}

function absBd(x) {
  if (x.bigint >= 0n) return x;
  return { bigint: -x.bigint, divex: x.divex, sig: x.sig };
}

/**
 * σ = max(|hx|,|hy|) as frexp, size/center already divided by σ (O(1) f64).
 * Numeric hx/hy stay 0 so viewHalfExtent's 1e-300 floor still selects f32ei + tiny-Z.
 */
function viewFromAimSubF64(aim, origin, digits, hxBd, hyBd) {
  const r = rounding(digits);
  const axh = absBd(hxBd);
  const ayh = absBd(hyBd);
  const sigmaBd = cmp(axh, ayh) >= 0 ? axh : ayh;
  const size = [
    toNumber(div(hxBd, sigmaBd, r)),
    toNumber(div(hyBd, sigmaBd, r)),
  ];
  let center = [0, 0];
  const ax = bd(aim.x);
  const ay = bd(aim.y);
  const sameRef = origin && (
    (origin.x === ax && origin.y === ay)
    || (ax.toString() === origin.x.toString() && ay.toString() === origin.y.toString())
  );
  if (origin && !sameRef) {
    const dx = sub(ax, origin.x, r);
    const dy = sub(ay, origin.y, r);
    center = [
      toNumber(div(dx, sigmaBd, r)),
      toNumber(div(dy, sigmaBd, r)),
    ];
  }
  return {
    offsetX: 0,
    offsetY: 0,
    hx: 0,
    hy: 0,
    sigma: bdFrexp(sigmaBd),
    size,
    center,
  };
}

function viewFromAim(aim, origin, digits) {
  const hxBd = bd(aim.hx);
  const hyBd = bd(aim.hy);
  const hx = toNumber(hxBd);
  const hy = toNumber(hyBd);
  if (scaleBelowF64(hxBd, hx) || scaleBelowF64(hyBd, hy)) {
    return viewFromAimSubF64(aim, origin, digits, hxBd, hyBd);
  }
  // Exact view-center origin (export / default): skip BD offset math.
  if (origin && aim && origin.x === bd(aim.x) && origin.y === bd(aim.y)) {
    return { offsetX: 0, offsetY: 0, hx, hy };
  }
  const ax = bd(aim.x);
  const ay = bd(aim.y);
  if (origin && ax.toString() === origin.x.toString() && ay.toString() === origin.y.toString()) {
    return { offsetX: 0, offsetY: 0, hx, hy };
  }
  const r = rounding(digits);
  const dx = sub(ax, origin.x, r);
  const dy = sub(ay, origin.y, r);
  // Prefer offsets in units of hx/hy (O(1)), then scale — keeps f64 when
  // absolute coords ≫ view size (ultra-deep pans).
  const oxUnits = toNumber(div(dx, hxBd, r));
  const oyUnits = toNumber(div(dy, hyBd, r));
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
 * Main reference defaults to view center (not peak-blob search).
 *
 * Pass `opts.cache` (object with `.entry` / `.key`) to reuse orbit+BLA when
 * origin+digits match; only view offsets are refreshed. Higher maxIters
 * extends the cached orbit. BLA is rebuilt if view |c| grows beyond the
 * cAbs used to build the cached table.
 *
 * @param {{ x, y, hx, hy }} aim
 * @param {number} maxIters  reference + GPU iteration budget
 */
export function prepareView(aim, maxIters, opts = {}) {
  const scale = bd(aim.hx);
  const digits = opts.digits != null ? opts.digits : digitsForScale(scale);

  let origin;
  if (opts.origin) {
    origin = { x: trimToDigits(opts.origin.x, digits), y: trimToDigits(opts.origin.y, digits) };
  } else {
    origin = { x: trimToDigits(aim.x, digits), y: trimToDigits(aim.y, digits) };
  }

  const key = preparedCacheKey(origin, digits);
  const cache = opts.cache || null;
  const cacheMatch = !!(cache && cache.key === key && cache.entry);
  const cachedRef = cacheMatch ? cache.entry.ref : null;
  const needExtend = !!(cachedRef && maxIters > cachedRef.M
    && cachedRef.M >= (cache.entry.maxIters | 0));
  const viewEarly = cacheMatch
    ? viewFromAim(aim, cache.entry.origin, digits)
    : null;
  const cAbsEarly = viewEarly
    ? (opts.blaCAbs != null ? opts.blaCAbs : viewCAbs(viewEarly))
    : null;
  // Reuse orbit+BLA only when |c| bound has not grown past the baked cAbs
  // and the cached orbit is already long enough (no extend needed).
  const wantTinyZEarly = viewEarly
    ? wantTinyZPack(viewEarly.hx, viewEarly.hy, opts.tinyz === true)
    : false;
  const tinyZModeOk = !(cachedRef && cachedRef.tinyZ && cachedRef.tinyZ.size > 0
    && wantTinyZEarly !== !!(cache.entry.orbit && cache.entry.orbit.hasTinyZ));
  if (viewEarly && cAbsEarly != null && !needExtend && tinyZModeOk) {
    const baked = cache.entry.blaCAbs ?? 0;
    const cAbsOk = !(cAbsEarly > baked * 1.25);
    const wantBla = opts.useBla === true && maxIters >= 4096;
    const cachedBla = !!(cache.entry.blaBuffer && cache.entry.bla);
    // Honor PT↔BLA toggles even on orbit cache hits.
    if (cAbsOk && wantBla === cachedBla) {
      return {
        ...cache.entry,
        view: viewEarly,
        digits,
        maxIters,
        cacheHit: true,
        refMs: 0,
        blaMs: 0,
      };
    }
    if (cAbsOk && !wantBla && cachedBla) {
      return {
        ...cache.entry,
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
    // Same origin/orbit, but rebuild BLA with a larger cAbs / first-time BLA below.
  }

  const t0 = performance.now();
  let ref;
  let orbit;
  let refMs;
  const cacheHitRef = !!(cachedRef && !needExtend);
  if (cacheHitRef) {
    // Orbit still valid; only BLA radii need a tighter |c| bound.
    ref = cachedRef;
    orbit = cache.entry.orbit;
    refMs = 0;
  } else if (needExtend) {
    ref = extendReference(cachedRef, maxIters, { escapeR2: opts.escapeR2 });
    refMs = performance.now() - t0;
  } else {
    ref = computeReference(origin.x, origin.y, maxIters, {
      digits,
      scale,
      escapeR2: opts.escapeR2,
    });
    refMs = performance.now() - t0;
  }
  const t1 = performance.now();

  const view = viewEarly || viewFromAim(aim, origin, digits);
  const cAbs = opts.blaCAbs != null ? opts.blaCAbs : viewCAbs(view);
  const blaEps = opts.blaEps != null ? opts.blaEps : blaEpsForScale(view.hx);

  // BLA is opt-in (PT default). ε / minLevel: 2^-24, level 0.
  // Build BLA before packing the orbit so Z[] stays cache-hot.
  const useBla = opts.useBla === true && maxIters >= 4096;
  const blaMinLevel = opts.blaMinLevel != null
    ? opts.blaMinLevel
    : blaMinLevelForScale(view.hx);
  const bla = useBla
    ? buildBLA(ref, {
        eps: blaEps,
        cAbs,
        minLevel: blaMinLevel,
      })
    : null;
  const blaBuffer = bla ? packBLABuffer(bla) : null;
  const t2 = performance.now();

  const wantTinyZ = wantTinyZPack(view.hx, view.hy, opts.tinyz === true);
  const needRepack = cacheHitRef
    && !!(ref.tinyZ && ref.tinyZ.size > 0)
    && (wantTinyZ !== !!(orbit && orbit.hasTinyZ));
  if (!cacheHitRef || needRepack) {
    orbit = packOrbitArray(ref, { tinyz: wantTinyZ });
  }

  const entry = {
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
    cache.key = key;
    cache.entry = entry;
  }

  return entry;
}
