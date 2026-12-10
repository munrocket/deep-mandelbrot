/**
 * Deep zoom Mandelbrot: BigDecimal reference → WebGPU storage buffer,
 * perturbation + BLA (GPU). Series approximation is intentionally omitted.
 */
export { BigDecimal, bd, rounding, digitsForScale, toNumber, C, add, sub, mul, div } from './bd.js';
export { computeReference, packOrbitArray, packOrbitTexture, itersForScale } from './reference.js';
export { buildBLA, lookupBLA, packBLABuffer } from './bla.js';
export { perturbPixel, renderPerturb } from './perturbation.js';
export {
  searchOrigin,
  searchOriginFromPrevImage,
  autoIterations,
  probeIterStats,
  probeDEGrid,
} from './search.js';
export {
  originFromScoutPixel,
  shouldUpgradeOrigin,
  pendingWinnerStillDeep,
  originInView,
} from './scout.js';
export { serializeAim, parseAim, readAimFromLocation, writeAimToLocation } from './urlAim.js';

import { bd, sub, div, rounding, digitsForScale, toNumber } from './bd.js';
import { searchOrigin } from './search.js';
import { computeReference, packOrbitTexture, itersForScale } from './reference.js';
import { buildBLA, packBLABuffer } from './bla.js';

/** Cache key for reusable reference orbit + BLA (view offsets recomputed separately). */
export function preparedCacheKey(origin, maxIters, digits) {
  // Use BD strings — bare toNumber(origin) collapses distinct ultra-deep centers.
  return `${bd(origin.x).toString()}|${bd(origin.y).toString()}|${maxIters | 0}|${digits | 0}`;
}

/**
 * BLA validity ε — community / Fraktaler-3 / f32 mantissa: 2^-24.
 * (No depth ladder; number-type ε, not zoom-dependent.)
 */
export function blaEpsForScale(_hx) {
  return Math.pow(2, -24);
}

/** BLA minLevel: pack from level 0 (1-step) like Fraktaler table construction. */
export function blaMinLevelForScale(_hx) {
  return 0;
}

function viewFromAim(aim, origin, digits) {
  const hxBd = bd(aim.hx);
  const hyBd = bd(aim.hy);
  const hx = toNumber(hxBd);
  const hy = toNumber(hyBd);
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
 * origin+imax+digits match; only view offsets are refreshed. BLA is rebuilt
 * if view |c| grows beyond the cAbs used to build the cached table.
 *
 * @param {{ x, y, hx, hy }} aim
 * @param {number} maxIters  reference + GPU iteration budget
 */
export function prepareView(aim, maxIters, opts = {}) {
  const scale = bd(aim.hx);
  const digits = opts.digits != null ? opts.digits : digitsForScale(scale);
  const search = opts.search || {};
  const searchIters = search.maxIters != null
    ? search.maxIters
    : Math.min(maxIters, Math.max(256, (maxIters / 4) | 0));

  // Main ref = view center. Probe search only if explicitly requested.
  let origin;
  let searchInfo = { method: 'center', peakIters: 0 };
  if (opts.origin) {
    origin = { x: bd(opts.origin.x), y: bd(opts.origin.y) };
  } else if (opts.searchOrigin === true) {
    const found = searchOrigin(aim, searchIters, {
      digits,
      repeats: search.repeats != null ? search.repeats : 8,
      grid: search.grid != null ? search.grid : 15,
      shrink: search.shrink != null ? search.shrink : 3,
    });
    origin = { x: found.x, y: found.y };
    searchInfo = { method: found.method, peakIters: found.peakIters };
  } else {
    origin = { x: bd(aim.x), y: bd(aim.y) };
  }

  const key = preparedCacheKey(origin, maxIters, digits);
  const cache = opts.cache || null;
  const viewEarly = (cache && cache.key === key && cache.entry)
    ? viewFromAim(aim, cache.entry.origin, digits)
    : null;
  const cAbsEarly = viewEarly
    ? (opts.blaCAbs != null ? opts.blaCAbs : viewCAbs(viewEarly))
    : null;
  // Reuse orbit+BLA only when |c| bound has not grown past the baked cAbs.
  if (viewEarly && cAbsEarly != null) {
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
        search: searchInfo,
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
        search: searchInfo,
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
  const cacheHitRef = !!(cache && cache.key === key && cache.entry && cache.entry.ref);
  if (cacheHitRef) {
    // Orbit still valid; only BLA radii need a tighter |c| bound.
    ref = cache.entry.ref;
    orbit = cache.entry.orbit;
    refMs = 0;
  } else {
    ref = computeReference(origin.x, origin.y, maxIters, {
      digits,
      scale,
      escapeR2: opts.escapeR2,
      // GPU recomputes dZ/dc; skip BD derivatives unless explicitly requested.
      derivatives: opts.derivatives === true,
    });
    refMs = performance.now() - t0;
  }
  const t1 = performance.now();

  const view = viewEarly || viewFromAim(aim, origin, digits);
  const cAbs = opts.blaCAbs != null ? opts.blaCAbs : viewCAbs(view);
  const blaEps = opts.blaEps != null ? opts.blaEps : blaEpsForScale(view.hx);

  // BLA is opt-in (PT default). ε / minLevel follow Fraktaler-3 (2^-24, level 0).
  // Build BLA before packing the orbit texture so Z[] stays cache-hot.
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

  if (!cacheHitRef) {
    orbit = packOrbitTexture(ref);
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
    search: searchInfo,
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

export { itersForScale as suggestIters };
