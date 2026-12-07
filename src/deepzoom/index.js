/**
 * Deep zoom Mandelbrot: high-precision reference (BigDecimal),
 * perturbation, rebasing, and bivariate linear approximation (BLA).
 */
export { BigDecimal, bd, rounding, digitsForScale, toNumber, C, add, sub, mul, div } from './bd.js';
export { computeReference, packOrbitTexture } from './reference.js';
export { buildBLA, lookupBLA } from './bla.js';
export { perturbPixel, renderPerturb } from './perturbation.js';
export { searchOrigin } from './search.js';

import { bd, sub, rounding, digitsForScale, toNumber } from './bd.js';
import { searchOrigin } from './search.js';
import { computeReference, packOrbitTexture } from './reference.js';
import { buildBLA } from './bla.js';

/**
 * Prepare everything needed to draw a deep-zoom view.
 * Reference point from KF2-inspired search (highest-iter + blob center),
 * not merely the picture center.
 */
export function prepareView(aim, maxIters, opts = {}) {
  const scale = bd(aim.hx);
  const digits = opts.digits != null ? opts.digits : digitsForScale(scale);
  const r = rounding(digits);
  const search = opts.search || {};

  const origin = opts.origin || searchOrigin(aim, maxIters, {
    digits: digits,
    repeats: search.repeats,
    grid: search.grid,
    shrink: search.shrink,
  });

  const ref = computeReference(origin.x, origin.y, maxIters, {
    digits: digits,
    scale: scale,
    escapeR2: opts.escapeR2,
  });
  const bla = opts.useBla === false ? null : buildBLA(ref, {
    eps: opts.blaEps != null ? opts.blaEps : 1e-6,
    cAbs: opts.blaCAbs != null ? opts.blaCAbs : 0,
  });

  const offsetX = toNumber(sub(bd(aim.x), origin.x, r));
  const offsetY = toNumber(sub(bd(aim.y), origin.y, r));
  const hx = toNumber(bd(aim.hx));
  const hy = toNumber(bd(aim.hy));

  return {
    origin: origin,
    ref: ref,
    bla: bla,
    orbit: packOrbitTexture(ref),
    view: { offsetX: offsetX, offsetY: offsetY, hx: hx, hy: hy },
    digits: digits,
  };
}
