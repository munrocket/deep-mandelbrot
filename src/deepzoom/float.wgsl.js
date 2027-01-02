/**
 * Shared extended-exponent complex arithmetic (`cf32e`) for Mandelbrot slow paths.
 *
 * The fast path (~99.9% of iterations) runs purely in native `f32` + `i32`
 * power-of-2 running scale `s = 2^s_exp` (`ScaleState`).
 * Only the ~0.1% slow path (near critical points, rebases, or bailout) uses
 * `cf32e { v: vec2f, e: i32 }` with normalized mantissa `max(|v.x|, |v.y|) ∈ [0.5, 1)`.
 */

export const CF32E_WGSL = /* wgsl */ `
struct cf32e {
  v: vec2f,
  e: i32,
};

fn cf_norm(v: vec2f, e: i32) -> cf32e {
  let m = max(abs(v.x), abs(v.y));
  if (!(m > 0.0)) {
    return cf32e(vec2f(0.0), 0);
  }
  let r = frexp(m);
  return cf32e(ldexp(v, vec2i(-r.exp)), e + r.exp);
}

fn cf_to_f32(a: cf32e) -> vec2f {
  if (a.e < -126 || (a.v.x == 0.0 && a.v.y == 0.0)) {
    return vec2f(0.0);
  }
  if (a.e > 127) {
    return a.v * 3.4e38;
  }
  return ldexp(a.v, vec2i(a.e));
}

// diff <= 125 keeps both components at full 24-bit precision up to 2^125 aspect ratio.
fn cf_add(a: cf32e, b: cf32e) -> cf32e {
  let az = a.v.x == 0.0 && a.v.y == 0.0;
  let bz = b.v.x == 0.0 && b.v.y == 0.0;
  if (az) {
    return b;
  }
  if (bz) {
    return a;
  }
  let diff = a.e - b.e;
  if (diff > 125) {
    return a;
  }
  if (diff < -125) {
    return b;
  }
  if (diff >= 0) {
    return cf_norm(a.v + ldexp(b.v, vec2i(-diff)), a.e);
  }
  return cf_norm(ldexp(a.v, vec2i(diff)) + b.v, b.e);
}

fn cf_cmul(a: cf32e, b: cf32e) -> cf32e {
  let p = vec2f(a.v.x * b.v.x - a.v.y * b.v.y, a.v.x * b.v.y + a.v.y * b.v.x);
  return cf_norm(p, a.e + b.e);
}

fn cf_csqr(a: cf32e) -> cf32e {
  let p = vec2f(a.v.x * a.v.x - a.v.y * a.v.y, 2.0 * a.v.x * a.v.y);
  return cf_norm(p, a.e * 2);
}

// Exact |a|² < |b|² across the full i32 exponent range (inputs normalized).
fn cf_mag2_lt(a: cf32e, b: cf32e) -> bool {
  let ma2 = dot(a.v, a.v);
  let mb2 = dot(b.v, b.v);
  if (ma2 == 0.0) {
    return mb2 > 0.0;
  }
  if (mb2 == 0.0) {
    return false;
  }
  let de = a.e - b.e;
  if (de <= -2) {
    return true;
  }
  if (de >= 2) {
    return false;
  }
  return ma2 * ldexp(1.0, de * 2) < mb2;
}

// True when |a|² > BAILOUT_R2 (65536.0 = 2^16).
fn cf_mag2_gt_bailout(a: cf32e) -> bool {
  if ((a.v.x == 0.0 && a.v.y == 0.0) || a.e <= 7) {
    return false;
  }
  if (a.e >= 10) {
    return true;
  }
  return dot(a.v, a.v) * ldexp(1.0, a.e * 2) > BAILOUT_R2;
}

fn cf_mag2_to_f32(a: cf32e) -> f32 {
  if ((a.v.x == 0.0 && a.v.y == 0.0) || a.e < -63) {
    return 0.0;
  }
  if (a.e > 63) {
    return 1e38;
  }
  return dot(a.v, a.v) * ldexp(1.0, a.e * 2);
}
`;

/**
 * Assemble the WGSL slow-path arithmetic block for a shader variant.
 * Both `f32` and `f32e` share `cf32e` slow-path arithmetic with zero scalar `frexp` duplication.
 */
export function buildFloatWgsl(_opts = {}) {
  return CF32E_WGSL;
}
