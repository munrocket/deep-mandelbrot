/**
 * BigDecimal helpers for deep zoom (bigdecimal.js).
 * Floating-point style: round to significant digits with half-even.
 */
import { Big, BigDecimal, MC, RoundingMode } from 'bigdecimal.js';

export { BigDecimal };

export function rounding(digits) {
  return MC(Math.max(2, digits | 0), RoundingMode.HALF_EVEN);
}

/**
 * Digits for half-view size hx: ceil(-log10(hx)) + 8
 * Extra guard helps long orbits near minibrots (scale 1e-14 → 22 digits).
 */
export function digitsForScale(hx) {
  const s = Math.abs(Number(hx.toString ? hx.toString() : hx));
  if (!(s > 0) || !Number.isFinite(s)) return 64;
  return Math.max(2, Math.ceil(-Math.log10(s)) + 8);
}

export const BD0 = Big(0);
export const BD1 = Big(1);
export const BD2 = Big(2);

export function bd(v) {
  if (v instanceof BigDecimal) return v;
  return Big(v);
}

export function add(a, b, r) {
  return a.add(b, r);
}

export function sub(a, b, r) {
  return a.subtract(b, r);
}

export function mul(a, b, r) {
  return a.multiply(b, r);
}

export function div(a, b, r) {
  return a.divideWithMathContext(b, r);
}

export function cmp(a, b) {
  return a.compareTo(b);
}

export function toNumber(a) {
  try {
    const n = a.numberValue();
    return Number.isFinite(n) ? n : (cmp(a, BD0) < 0 ? -Infinity : Infinity);
  } catch {
    return cmp(a, BD0) < 0 ? -Infinity : Infinity;
  }
}

/** Complex number with BigDecimal components. */
export function C(x, y = BD0) {
  return { x: bd(x), y: bd(y) };
}
