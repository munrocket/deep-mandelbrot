/**
 * Deep zoom Mandelbrot: BigDecimal reference → WebGPU storage buffer,
 * perturbation (+ optional CPU BLA for experiments).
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

/**
 * Prepare everything needed to draw a deep-zoom view.
 * Main reference defaults to view center (not peak-blob search).
 * @param {{ x, y, hx, hy }} aim
 * @param {number} maxIters  reference + GPU iteration budget
 */
export function prepareView(aim, maxIters, opts = {}) {
  const scale = bd(aim.hx);
  const digits = opts.digits != null ? opts.digits : digitsForScale(scale);
  const r = rounding(digits);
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

  const ref = computeReference(origin.x, origin.y, maxIters, {
    digits,
    scale,
    escapeR2: opts.escapeR2,
  });

  const offsetX = toNumber(sub(bd(aim.x), origin.x, r));
  const offsetY = toNumber(sub(bd(aim.y), origin.y, r));
  const hx = toNumber(bd(aim.hx));
  const hy = toNumber(bd(aim.hy));
  const cAbs = opts.blaCAbs != null
    ? opts.blaCAbs
    : Math.hypot(offsetX, offsetY) + Math.hypot(hx, hy);

  // GPU path uses perturbation only; BLA kept optional for CPU experiments.
  const bla = opts.useBla
    ? buildBLA(ref, {
        eps: opts.blaEps != null ? opts.blaEps : 1e-5,
        cAbs,
      })
    : null;

  return {
    origin,
    ref,
    bla,
    orbit: packOrbitTexture(ref),
    blaBuffer: bla ? packBLABuffer(bla) : null,
    view: { offsetX, offsetY, hx, hy },
    digits,
    maxIters,
    search: searchInfo,
  };
}

export { itersForScale as suggestIters };
