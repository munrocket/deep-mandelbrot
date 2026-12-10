/**
 * GPU scout helpers: map a scout pixel index back to a high-precision c.
 *
 * Matches the compute shader clip mapping:
 *   ax = 2*(x+0.5)/width - 1
 *   ay = 1 - 2*(y+0.5)/height
 *   zmap = size * (ax, ay)
 *   delta = center + rot(zmap)
 * with center/size in absolute complex units (view.offsetX/Y, view.hx/hy)
 * relative to the seed reference origin.
 */
import { add, bd, rounding, sub, toNumber } from './bd.js';

/**
 * @param {number} pixelIndex linear index y*width + x
 * @param {number} width
 * @param {number} height
 * @param {{ x, y }} seedOrigin BigDecimal reference used for the scout orbit
 * @param {{ offsetX: number, offsetY: number, hx: number, hy: number }} view
 * @param {number} [phi] rotation radians
 * @param {number} [digits]
 * @returns {{ x, y, px: number, py: number, method: string, peakIters: number }}
 */
export function originFromScoutPixel(
  pixelIndex,
  width,
  height,
  seedOrigin,
  view,
  phi = 0,
  digits = 40,
  peakIters = 0,
) {
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  const idx = Math.max(0, Math.min(w * h - 1, pixelIndex | 0));
  const px = idx % w;
  const py = (idx / w) | 0;

  const ax = 2 * (px + 0.5) / w - 1;
  const ay = 1 - 2 * (py + 0.5) / h;
  const zx = view.hx * ax;
  const zy = view.hy * ay;
  const cos = Math.cos(phi || 0);
  const sin = Math.sin(phi || 0);
  // Shader: zmap.x * rotor.y - zmap.y * rotor.x , dot(zmap, rotor)
  // with rotor = (sin φ, cos φ)
  const dx = view.offsetX + (zx * cos - zy * sin);
  const dy = view.offsetY + (zx * sin + zy * cos);

  const r = rounding(digits);
  return {
    x: add(bd(seedOrigin.x), bd(dx), r),
    y: add(bd(seedOrigin.y), bd(dy), r),
    px,
    py,
    method: 'scout',
    peakIters: peakIters | 0,
  };
}

/**
 * Whether the scout winner is worth upgrading the seed origin.
 * Upgrade when the winner survived meaningfully longer than a shallow escape,
 * or hit the iteration ceiling (interior / deep filament).
 */
export function shouldUpgradeOrigin(winner, imax, opts = {}) {
  if (!winner || !(winner.maxIter > 0)) return false;
  const minIters = opts.minIters != null ? opts.minIters : 64;
  if (winner.maxIter < minIters) return false;
  // Interior / near-max: always take it.
  if (winner.maxIter >= (imax | 0) - 1) return true;
  // Exterior: upgrade if clearly deep relative to budget.
  const ratio = opts.ratio != null ? opts.ratio : 0.25;
  return winner.maxIter >= Math.max(minIters, ((imax | 0) * ratio) | 0);
}

/**
 * True when a pending temporal winner still looks useful for the new aim.
 * Requires the point to lie inside the new viewport and survive enough iters.
 */
export function pendingWinnerStillDeep(pending, imax, aim, opts = {}) {
  if (!pending || pending.maxIter == null || !pending.origin || !aim) return false;
  const ratio = opts.ratio != null ? opts.ratio : 0.5;
  if (pending.maxIter < Math.max(64, ((imax | 0) * ratio) | 0)) return false;
  return originInView(pending.origin, aim, opts.margin);
}

/** Rough f64 test: origin inside aim rectangle (with margin on half-width). */
export function originInView(origin, aim, margin = 1.05) {
  const m = margin != null ? margin : 1.05;
  const hx = Math.abs(toNumber(bd(aim.hx))) * m;
  const hy = Math.abs(toNumber(bd(aim.hy))) * m;
  if (!(hx > 0) || !(hy > 0) || !Number.isFinite(hx) || !Number.isFinite(hy)) {
    return false;
  }
  const dig = 20;
  const r = rounding(dig);
  const dx = Math.abs(toNumber(sub(bd(origin.x), bd(aim.x), r)));
  const dy = Math.abs(toNumber(sub(bd(origin.y), bd(aim.y), r)));
  return Number.isFinite(dx) && Number.isFinite(dy) && dx <= hx && dy <= hy;
}
