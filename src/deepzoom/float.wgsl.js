/**
 * Unified WGSL float arithmetic backends for Mandelbrot compute shaders.
 *
 * Both backends expose the exact same WGSL interface via `alias float = ...`:
 *   - `f32`   (`ARITH_F32`):   native IEEE f32 (`scale >= EXTENDED_SCALE_THRESHOLD`)
 *   - `f32e` (`ARITH_F32E`): f32 mantissa + i32 base-2 exponent (`scale < 5e-18` or `tiny-Z`)
 *
 * Optional `MAKE_FLOAT_*` helpers construct `float` from `(mantissa, base-2 exp)`
 * when `tiny-Z` orbit decoding is enabled.
 */

// ============================================================================
// f32 — native IEEE f32 (`alias float = f32`)
// ============================================================================

export const ARITH_F32 = /* wgsl */ `
alias float = f32;

fn add(a: float, b: float) -> float { return a + b; }
fn sub(a: float, b: float) -> float { return a - b; }
fn mul(a: float, b: float) -> float { return a * b; }
fn div(a: float, b: float) -> float { return a / b; }
fn mul_f(a: float, b: f32) -> float { return a * b; }
fn scale_pow2(a: float, k: i32) -> float { return ldexp(a, k); }
fn from_f32(x: f32) -> float { return x; }
fn to_f32(a: float) -> f32 { return a; }
fn s_max(a: float, b: float) -> float { return max(a, b); }
fn s_lt(a: float, b: float) -> bool { return a < b; }
fn s_mag2(x: float, y: float) -> float { return x * x + y * y; }
fn s_sqrt(a: float) -> float { return sqrt(max(a, 0.0)); }
fn s_underflows_f32(s: float) -> bool { return s == 0.0; }
fn s_near_f32_max(s: float) -> bool { return s > 3.4e10; }
fn s_sq_below_fast_gate(s: float) -> bool { return s < 8.881784e-16; }
fn s_is_zero(a: float) -> bool { return a == 0.0; }
// Squaring-underflow predicate: |a| < 2^-63 means a*a flushes to 0 under FTZ, so a
// zero mag2 cannot distinguish a true zero from a subnormal component.
fn s_is_zero2(a: float) -> bool {
  return abs(a) < 1.0842022e-19;
}
fn scale_m2(s: float) -> f32 { return s * s; }
fn scale_e2(s: float) -> i32 { return 0; }

fn delta_r2_key(s: float, w_mag2: f32) -> u32 {
  if (!(w_mag2 > 0.0) || !(s > 0.0)) {
    return 0u;
  }
  if (s >= 1.0842022e-19) {
    let p = (s * s) * w_mag2;
    if (p >= 1.1754944e-38 && p < 1e38) {
      let bits = bitcast<u32>(p) + 2u;
      return (bits >> 7u) + 0x7f810000u; // (32768 - 127) << 16
    }
  }
  if (w_mag2 > 1e35) {
    return 0xffffffffu;
  }
  let r = frexp(s);
  var wm = w_mag2;
  var e_adj = r.exp * 2 + 32641;
  if (wm < 1e-34) {
    wm *= 1.8446744e19;
    e_adj -= 64;
  }
  let q = (r.fract * r.fract) * wm;
  let bits = bitcast<u32>(q) + 2u;
  let eb = i32(bits >> 23u) + e_adj;
  if (eb <= 0) {
    return 0u;
  }
  if (eb >= 65535) {
    return 0xffffffffu;
  }
  return (u32(eb) << 16u) | ((bits >> 7u) & 0xffffu);
}

fn delta_r2_key_cached(s: float, w_mag2: f32, s_m2: f32, s_e2: i32) -> u32 {
  return delta_r2_key(s, w_mag2);
}

fn load_sigma() -> float {
  return max(u.pixel_scale, 1e-45);
}
`;

export const MAKE_FLOAT_F32 = /* wgsl */ `
fn make_float(m: f32, e: i32) -> float { return ldexp(m, e); }
`;

// ============================================================================
// f32e — f32 mantissa + i32 base-2 exponent (unlimited depth, no f16)
// ============================================================================

export const ARITH_F32E = /* wgsl */ `
struct f32e {
  m: f32,
  e: i32,
}
alias float = f32e;

fn from_f32(x: f32) -> float {
  if (x == 0.0) {
    return float(0.0, 0);
  }
  let r = frexp(x);
  return float(r.fract, r.exp);
}

fn to_f32(a: float) -> f32 {
  if (a.e < -126) {
    return 0.0;
  }
  if (a.e > 127) {
    return sign(a.m) * 3.4e38;
  }
  return ldexp(a.m, a.e);
}

fn fnorm(a: float) -> float {
  if (a.m == 0.0) {
    return float(0.0, 0);
  }
  let r = frexp(a.m);
  return float(r.fract, a.e + r.exp);
}

fn add(a: float, b: float) -> float {
  if (a.m == 0.0) {
    return b;
  }
  if (b.m == 0.0) {
    return a;
  }
  let diff = a.e - b.e;
  if (diff > 24) {
    return a;
  }
  if (diff < -24) {
    return b;
  }
  if (diff >= 0) {
    let sum = a.m + ldexp(b.m, -diff);
    return fnorm(float(sum, a.e));
  } else {
    let sum = ldexp(a.m, diff) + b.m;
    return fnorm(float(sum, b.e));
  }
}

fn sub(a: float, b: float) -> float {
  return add(a, float(-b.m, b.e));
}

fn mul(a: float, b: float) -> float {
  let m = a.m * b.m;
  if (m == 0.0) {
    return float(0.0, 0);
  }
  let small = abs(m) < 0.5;
  return float(select(m, m * 2.0, small), a.e + b.e - select(0, 1, small));
}

fn div(a: float, b: float) -> float {
  if (a.m == 0.0 || b.m == 0.0) {
    return float(0.0, 0);
  }
  let m = a.m / b.m;
  let big = abs(m) >= 1.0;
  return float(select(m, m * 0.5, big), a.e - b.e + select(0, 1, big));
}

fn mul_f(a: float, b: f32) -> float {
  return fnorm(float(a.m * b, a.e));
}

fn scale_pow2(a: float, k: i32) -> float {
  if (a.m == 0.0) {
    return a;
  }
  return float(a.m, a.e + k);
}

// Scales are ≥ 0 — compare exponent then mantissa.
fn s_max(a: float, b: float) -> float {
  if (a.m == 0.0) { return b; }
  if (b.m == 0.0) { return a; }
  let prefer_a = select(a.m > b.m, a.e > b.e, a.e != b.e);
  if (prefer_a) { return a; }
  return b;
}

fn s_mag2(x: float, y: float) -> float {
  return add(mul(x, x), mul(y, y));
}

/** sqrt(m·2^e) with e made even so the mantissa sqrt stays finite. */
fn s_sqrt(a: float) -> float {
  if (a.m <= 0.0) {
    return float(0.0, 0);
  }
  var e = a.e;
  var m = a.m;
  let odd = (e & 1) != 0;
  m = select(m, m * 0.5, odd);
  e = select(e, e + 1, odd);
  let sm = sqrt(m);
  let ov = sm >= 1.0;
  return float(select(sm, sm * 0.5, ov), (e >> 1u) + select(0, 1, ov));
}

fn scale_m2(s: float) -> f32 { return s.m * s.m; }
fn scale_e2(s: float) -> i32 { return s.e * 2 + 32641; }

/** Monotonic u32 key for |δ|² = s²·w_mag2 (branchless, conservatively rounded up by +2 ulp). */
fn delta_r2_key(s: float, w_mag2: f32) -> u32 {
  return delta_r2_key_cached(s, w_mag2, s.m * s.m, s.e * 2 + 32641);
}

fn delta_r2_key_cached(s: float, w_mag2: f32, s_m2: f32, s_e2: i32) -> u32 {
  let tiny = w_mag2 < 1e-34;
  let wm = select(w_mag2, w_mag2 * 1.8446744e19, tiny);
  let p = s_m2 * wm;
  let bits = bitcast<u32>(p) + 2u;
  let eb = i32(bits >> 23u) + s_e2 + select(0, -64, tiny);
  let normal = (u32(eb) << 16u) | ((bits >> 7u) & 0xffffu);
  let clamped = select(select(normal, 0xffffffffu, eb >= 65535), 0u, eb <= 0);
  return select(clamped, 0u, !(w_mag2 > 0.0) || s.m == 0.0);
}

/** True when to_f32 would flush (e < -126). */
fn s_underflows_f32(s: float) -> bool {
  return s.m != 0.0 && s.e < -126;
}

/** True when s * |w| (|w| ≤ 2^20) could risk f32 |z|² overflow. */
fn s_near_f32_max(s: float) -> bool {
  return s.m != 0.0 && s.e > 35;
}

/** True when s² could underflow f32 normal floor (e < -62 → (2^-62)² = 2^-124 > 2^-126). */
fn s_sq_below_fast_gate(s: float) -> bool {
  return s.m == 0.0 || s.e < -62;
}

fn s_is_zero(a: float) -> bool {
  return a.m == 0.0;
}

fn s_is_zero2(a: float) -> bool {
  return a.m == 0.0;
}

/** Non-negative float a < b across full extended range. */
fn s_lt(a: float, b: float) -> bool {
  let az = a.m == 0.0;
  let bz = b.m == 0.0;
  let cmp = select(a.m < b.m, a.e < b.e, a.e != b.e);
  return select(select(false, cmp, !bz), !bz, az);
}

fn load_sigma() -> float {
  // UBO keeps exp as f32 for alignment; narrow to i32 on load.
  return fnorm(float(u.pixel_scale, i32(u.pixel_scale_exp)));
}
`;

export const MAKE_FLOAT_F32E = /* wgsl */ `
fn make_float(m: f32, e: i32) -> float {
  if (m == 0.0) {
    return float(0.0, 0);
  }
  let r = frexp(m);
  return float(r.fract, e + r.exp);
}
`;

// ============================================================================
// Selector helper
// ============================================================================

/**
 * Assemble the WGSL float arithmetic block for a shader variant.
 * @param {{ ext?: boolean, tinyz?: boolean }} opts
 */
export function buildFloatWgsl(opts = {}) {
  if (!opts.ext) return opts.tinyz ? ARITH_F32 + MAKE_FLOAT_F32 : ARITH_F32;
  return opts.tinyz ? ARITH_F32E + MAKE_FLOAT_F32E : ARITH_F32E;
}
