/**
 * Deep zoom Mandelbrot: BigDecimal reference → WebGPU storage buffer,
 * perturbation + BLA (GPU). Series approximation is intentionally omitted.
 */
export { BigDecimal, bd, rounding, digitsForScale, toNumber, C, add, sub, mul, div } from './bd.js';
export { computeReference, packOrbitTexture, itersForScale } from './reference.js';
export { buildBLA, lookupBLA, packBLABuffer } from './bla.js';
export { perturbPixel, renderPerturb } from './perturbation.js';
export {
  searchOrigin,
  searchOriginFromPrevImage,
  autoIterations,
  probeIterStats,
  probeDEGrid,
} from './search.js';
export { serializeAim, parseAim, readAimFromLocation, writeAimToLocation } from './urlAim.js';

import { bd, sub, rounding, digitsForScale, toNumber } from './bd.js';
import { searchOrigin } from './search.js';
import { computeReference, packOrbitTexture, itersForScale } from './reference.js';
import { buildBLA, packBLABuffer } from './bla.js';

/** Cache key for reusable reference orbit + BLA (view offsets recomputed separately). */
export function preparedCacheKey(origin, maxIters, digits) {
  return `${toNumber(bd(origin.x))}|${toNumber(bd(origin.y))}|${maxIters | 0}|${digits | 0}`;
}

/**
 * BLA validity ε. Shallow/medium zooms use 1e-6 (fast). Past the f32 scale
 * cliff, tighter 2^-24 radii keep minibrot edges from going jagged.
 */
export function blaEpsForScale(hx) {
  const s = Math.abs(typeof hx === 'number' ? hx : Number(hx));
  // Deeper than f32 normals: ultra-tight ε; mid-deep: 2^-24; else fast 1e-6.
  if (s > 0 && s < 1.18e-38) return Math.pow(2, -32);
  return 1e-6;
}

function viewFromAim(aim, origin, digits) {
  const r = rounding(digits);
  return {
    offsetX: toNumber(sub(bd(aim.x), origin.x, r)),
    offsetY: toNumber(sub(bd(aim.y), origin.y, r)),
    hx: toNumber(bd(aim.hx)),
    hy: toNumber(bd(aim.hy)),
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
  if (cache && cache.key === key && cache.entry && cache.entry.ref) {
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
    orbit = packOrbitTexture(ref);
    refMs = performance.now() - t0;
  }
  const t1 = performance.now();

  const view = viewEarly || viewFromAim(aim, origin, digits);
  const cAbs = opts.blaCAbs != null ? opts.blaCAbs : viewCAbs(view);
  const blaEps = opts.blaEps != null ? opts.blaEps : blaEpsForScale(view.hx);

  // BLA is opt-in (PT default). minLevel=2 (≥4-step) normally; past f32 scale
  // use minLevel=4 (≥16-step) so short noisy skips do not jagged minibrot edges.
  const useBla = opts.useBla === true && maxIters >= 4096;
  const deepExt = view.hx > 0 && view.hx < 1.18e-38;
  const bla = useBla
    ? buildBLA(ref, {
        eps: blaEps,
        cAbs,
        minLevel: opts.blaMinLevel != null ? opts.blaMinLevel : (deepExt ? 4 : 2),
      })
    : null;
  const blaBuffer = bla ? packBLABuffer(bla) : null;
  const t2 = performance.now();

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
