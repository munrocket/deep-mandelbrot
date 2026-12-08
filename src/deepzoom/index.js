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

function viewFromAim(aim, origin, digits) {
  const r = rounding(digits);
  return {
    offsetX: toNumber(sub(bd(aim.x), origin.x, r)),
    offsetY: toNumber(sub(bd(aim.y), origin.y, r)),
    hx: toNumber(bd(aim.hx)),
    hy: toNumber(bd(aim.hy)),
  };
}

/**
 * Prepare everything needed to draw a deep-zoom view.
 * Main reference defaults to view center (not peak-blob search).
 *
 * Pass `opts.cache` (object with `.entry` / `.key`) to reuse orbit+BLA when
 * origin+imax+digits match; only view offsets are refreshed.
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
  if (cache && cache.key === key && cache.entry) {
    const view = viewFromAim(aim, cache.entry.origin, digits);
    return {
      ...cache.entry,
      view,
      digits,
      maxIters,
      search: searchInfo,
      cacheHit: true,
      refMs: 0,
      blaMs: 0,
    };
  }

  const t0 = performance.now();
  const ref = computeReference(origin.x, origin.y, maxIters, {
    digits,
    scale,
    escapeR2: opts.escapeR2,
    // GPU recomputes dZ/dc; skip BD derivatives unless explicitly requested.
    derivatives: opts.derivatives === true,
  });
  const orbit = packOrbitTexture(ref);
  const t1 = performance.now();

  const view = viewFromAim(aim, origin, digits);
  const cAbs = opts.blaCAbs != null
    ? opts.blaCAbs
    : Math.hypot(view.offsetX, view.offsetY) + Math.hypot(view.hx, view.hy);

  // BLA on by default; minLevel 0 so 1-/2-step skips can fire after rebase.
  const useBla = opts.useBla !== false;
  const bla = useBla
    ? buildBLA(ref, {
        eps: opts.blaEps != null ? opts.blaEps : 1e-5,
        cAbs,
        minLevel: opts.blaMinLevel != null ? opts.blaMinLevel : 0,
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
    view,
    digits,
    maxIters,
    search: searchInfo,
    cacheHit: false,
    refMs: t1 - t0,
    blaMs: t2 - t1,
  };

  if (cache) {
    cache.key = key;
    cache.entry = entry;
  }

  return entry;
}

export { itersForScale as suggestIters };
