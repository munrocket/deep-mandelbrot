/**
 * BigDecimal helpers for deep zoom (Yaffle/BigDecimal).
 * Floating-point style: round to significant digits with half-even.
 */
import { BigDecimal } from '@yaffle/bigdecimal';

export { BigDecimal };

export function rounding(digits) {
  return { maximumSignificantDigits: Math.max(2, digits | 0), roundingMode: 'half-even' };
}

/**
 * Digits for half-view size hx: ceil(-log10(hx)) + 4
 * e.g. scale 1e-14 → 18 digits.
 */
export function digitsForScale(hx) {
  const s = Math.abs(Number(hx.toString ? hx.toString() : hx));
  if (!(s > 0) || !Number.isFinite(s)) return 64;
  return Math.max(2, Math.ceil(-Math.log10(s)) + 4);
}

export const BD0 = BigDecimal(0);
export const BD1 = BigDecimal(1);
export const BD2 = BigDecimal(2);

export function bd(v) {
  if (v instanceof BigDecimal) return v;
  // Yaffle BigDecimal only accepts non-integer Numbers as strings (base 10).
  if (typeof v === 'number' && !Number.isInteger(v)) return BigDecimal(String(v));
  return BigDecimal(v);
}

export function add(a, b, r) {
  return BigDecimal.add(a, b, r);
}

export function sub(a, b, r) {
  return BigDecimal.subtract(a, b, r);
}

export function mul(a, b, r) {
  return BigDecimal.multiply(a, b, r);
}

export function div(a, b, r) {
  return BigDecimal.divide(a, b, r);
}

export function neg(a) {
  return BigDecimal.unaryMinus(a);
}

export function cmp(a, b) {
  return BigDecimal.cmp(a, b);
}

export function abs(a) {
  return cmp(a, BD0) < 0 ? neg(a) : a;
}

export function toNumber(a) {
  const n = Number(a.toString());
  return Number.isFinite(n) ? n : (cmp(a, BD0) < 0 ? -Infinity : Infinity);
}

/** Complex number with BigDecimal components. */
export function C(x, y = BD0) {
  return { x: bd(x), y: bd(y) };
}

export function cadd(a, b, r) {
  return { x: add(a.x, b.x, r), y: add(a.y, b.y, r) };
}

export function csub(a, b, r) {
  return { x: sub(a.x, b.x, r), y: sub(a.y, b.y, r) };
}

export function cmul(a, b, r) {
  // (ax*bx - ay*by, ax*by + ay*bx)
  return {
    x: sub(mul(a.x, b.x, r), mul(a.y, b.y, r), r),
    y: add(mul(a.x, b.y, r), mul(a.y, b.x, r), r),
  };
}

export function csqr(a, r) {
  // (x^2 - y^2, 2xy)
  return {
    x: sub(mul(a.x, a.x, r), mul(a.y, a.y, r), r),
    y: mul(mul(a.x, a.y, r), BD2, r),
  };
}

export function cnorm2(a, r) {
  return add(mul(a.x, a.x, r), mul(a.y, a.y, r), r);
}

export function cabsApprox(a) {
  const x = Math.abs(toNumber(a.x));
  const y = Math.abs(toNumber(a.y));
  return Math.hypot(x, y);
}
