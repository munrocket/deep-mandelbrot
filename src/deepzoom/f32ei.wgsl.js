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
  return fnorm(f32e(a.m * b.m, a.e + b.e));
}

fn div(a: f32e, b: f32e) -> f32e {
  return fnorm(f32e(a.m / b.m, a.e - b.e));
}

fn mul_f(a: f32e, b: f32) -> f32e {
  return fnorm(f32e(a.m * b, a.e));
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
  if (a.m == 0.0) {
    return f32e(0.0, 0);
  }
  var e = a.e;
  var m = a.m;
  let odd = (e & 1) != 0;
  m = select(m, m * 0.5, odd);
  e = select(e, e + 1, odd);
  return fnorm(f32e(sqrt(m), e / 2));
}

/** True when to_f32 would flush (e < -126). */
fn soft_underflow(s: f32e) -> bool {
  return s.m != 0.0 && s.e < -126;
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
