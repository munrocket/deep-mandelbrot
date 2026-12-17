/**
 * f32ei: f32 mantissa + i32 base-2 exponent (no bitcast).
 * Used when shader-f16 is unavailable, and for deep extended σ
 * (scale ≤ F32EI_DEPTH_THRESHOLD = 1e-151). Same math as f32eh.
 * Shaders use `f32e` via `alias f32e = f32ei`.
 */

export const ARITH_F32EI = /* wgsl */ `
struct f32ei {
  m: f32,
  e: i32,
}
alias f32e = f32ei;

fn to_f32e(x: f32) -> f32e {
  if (x == 0.0) {
    return f32e(0.0, 0);
  }
  let r = frexp(x);
  return f32e(r.fract, r.exp);
}

fn to_f32(a: f32e) -> f32 {
  if (a.e < -126) {
    return 0.0;
  }
  if (a.e > 127) {
    return sign(a.m) * 3.4e38;
  }
  return ldexp(a.m, a.e);
}

fn fnorm(a: f32e) -> f32e {
  if (a.m == 0.0) {
    return f32e(0.0, 0);
  }
  let r = frexp(a.m);
  return f32e(r.fract, a.e + r.exp);
}

fn add(a: f32e, b: f32e) -> f32e {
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
    return fnorm(f32e(sum, a.e));
  } else {
    let sum = ldexp(a.m, diff) + b.m;
    return fnorm(f32e(sum, b.e));
  }
}

fn sub(a: f32e, b: f32e) -> f32e {
  return add(a, f32e(-b.m, b.e));
}

fn mul(a: f32e, b: f32e) -> f32e {
  let m = a.m * b.m;
  if (m == 0.0) {
    return f32e(0.0, 0);
  }
  let small = abs(m) < 0.5;
  return f32e(select(m, m * 2.0, small), a.e + b.e - select(0, 1, small));
}

fn div(a: f32e, b: f32e) -> f32e {
  if (a.m == 0.0 || b.m == 0.0) {
    return f32e(0.0, 0);
  }
  let m = a.m / b.m;
  let big = abs(m) >= 1.0;
  return f32e(select(m, m * 0.5, big), a.e - b.e + select(0, 1, big));
}

fn mul_f(a: f32e, b: f32) -> f32e {
  return fnorm(f32e(a.m * b, a.e));
}

fn scale_pow2(a: f32e, k: i32) -> f32e {
  if (a.m == 0.0) {
    return a;
  }
  return f32e(a.m, a.e + k);
}

fn from_f32(x: f32) -> f32e {
  return to_f32e(x);
}

// Scales are ≥ 0 — compare exponent then mantissa.
fn smax(a: f32e, b: f32e) -> f32e {
  if (a.m == 0.0) { return b; }
  if (b.m == 0.0) { return a; }
  let prefer_a = select(a.m > b.m, a.e > b.e, a.e != b.e);
  if (prefer_a) { return a; }
  return b;
}

fn mag2_e(x: f32e, y: f32e) -> f32e {
  return add(mul(x, x), mul(y, y));
}

/** sqrt(m·2^e) with e made even so the mantissa sqrt stays finite. */
fn sqrt_e(a: f32e) -> f32e {
  if (a.m <= 0.0) {
    return f32e(0.0, 0);
  }
  var e = a.e;
  var m = a.m;
  let odd = (e & 1) != 0;
  m = select(m, m * 0.5, odd);
  e = select(e, e + 1, odd);
  let sm = sqrt(m);
  let ov = sm >= 1.0;
  return f32e(select(sm, sm * 0.5, ov), (e / 2) + select(0, 1, ov));
}

/** True when to_f32 would flush (e < -126). */
fn soft_underflow(s: f32e) -> bool {
  return s.m != 0.0 && s.e < -126;
}

/** True when s * |w| (|w| ≤ 2^20) could risk f32 zz overflow. */
fn s_hi_exp(s: f32e) -> bool {
  return s.m != 0.0 && s.e > 35;
}

/** True when s^2 could underflow f32 normal floor (e < -50). */
fn s_sq_tiny(s: f32e) -> bool {
  return s.m == 0.0 || s.e < -50;
}

fn s_is_zero(a: f32e) -> bool {
  return a.m == 0.0;
}

/** SCALAR a < SCALAR b (full f32e range). */
fn soft_lt_s(a: f32e, b: f32e) -> bool {
  let az = a.m == 0.0;
  let bz = b.m == 0.0;
  let cmp = select(a.m < b.m, a.e < b.e, a.e != b.e);
  return select(select(false, cmp, !bz), !bz, az);
}

/** Compare normalized non-negative W2 against pre-split (r2_m, r2_e). */
fn bla_lt_r2(w2_s: f32e, _r2: f32, r2_m: f32, r2_e: i32) -> bool {
  if (!(r2_m > 0.0)) {
    return false;
  }
  if (w2_s.m == 0.0) {
    return true;
  }
  return select(w2_s.m < r2_m, w2_s.e < r2_e, w2_s.e != r2_e);
}

fn load_sigma() -> f32e {
  // UBO keeps exp as f32 for alignment; narrow to i32 on load.
  return fnorm(f32e(u.pixel_scale, i32(u.pixel_scale_exp)));
}
`;

/**
 * @returns {string} WGSL f32ei arithmetic (i32 exp, no f16)
 */
export function buildArithF32ei() {
  return ARITH_F32EI;
}
