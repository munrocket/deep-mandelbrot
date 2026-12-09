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

export function neg(a) {
  return a.negate();
}

export function cmp(a, b) {
  return a.compareTo(b);
}

export function abs(a) {
  return a.abs();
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
