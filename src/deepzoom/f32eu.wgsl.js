/**
 * f32eu: f32 mantissa + u32 base-2 exponent (i32 bits via bitcast).
 * Used when shader-f16 is unavailable. Public ops mirror f32 helpers.
 * Shaders use `f32e` via `alias f32e = f32eu`.
 */

export const ARITH_F32EU = /* wgsl */ `
struct f32eu {
  m: f32,
  e: u32,
}
alias f32e = f32eu;

fn e_i(e: u32) -> i32 {
  return bitcast<i32>(e);
}

fn e_u(e: i32) -> u32 {
  return bitcast<u32>(e);
}

fn to_f32e(x: f32) -> f32e {
  if (x == 0.0) {
    return f32e(0.0, 0u);
  }
  let r = frexp(x);
  return f32e(r.fract, e_u(r.exp));
}

fn to_f32(a: f32e) -> f32 {
  let e = e_i(a.e);
  if (e < -126) {
    return 0.0;
  }
  if (e > 127) {
    return sign(a.m) * 3.4e38;
  }
  return ldexp(a.m, e);
}

fn fnorm(a: f32e) -> f32e {
  if (a.m == 0.0) {
    return f32e(0.0, 0u);
  }
  let r = frexp(a.m);
  return f32e(r.fract, e_u(e_i(a.e) + r.exp));
}

fn add(a: f32e, b: f32e) -> f32e {
  if (a.m == 0.0) {
    return b;
  }
  if (b.m == 0.0) {
    return a;
  }
  let diff = e_i(a.e) - e_i(b.e);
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
  return fnorm(f32e(a.m * b.m, e_u(e_i(a.e) + e_i(b.e))));
}

fn div(a: f32e, b: f32e) -> f32e {
  return fnorm(f32e(a.m / b.m, e_u(e_i(a.e) - e_i(b.e))));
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
  let prefer_a = select(a.m > b.m, e_i(a.e) > e_i(b.e), a.e != b.e);
  if (prefer_a) { return a; }
  return b;
}

fn mag2_e(x: f32e, y: f32e) -> f32e {
  return add(mul(x, x), mul(y, y));
}

/** sqrt(m·2^e) with e made even so the mantissa sqrt stays finite. */
fn sqrt_e(a: f32e) -> f32e {
  if (a.m == 0.0) {
    return f32e(0.0, 0u);
  }
  var e = e_i(a.e);
  var m = a.m;
  let odd = (e & 1) != 0;
  m = select(m, m * 0.5, odd);
  e = select(e, e + 1, odd);
  return fnorm(f32e(sqrt(m), e_u(e / 2)));
}

/** True when to_f32 would flush (e < -126). */
fn soft_underflow(s: f32e) -> bool {
  return s.m != 0.0 && e_i(s.e) < -126;
}

fn s_is_zero(a: f32e) -> bool {
  return a.m == 0.0;
}

/** SCALAR a < SCALAR b (full f32e range). */
fn soft_lt_s(a: f32e, b: f32e) -> bool {
  let az = a.m == 0.0;
  let bz = b.m == 0.0;
  let cmp = select(a.m < b.m, e_i(a.e) < e_i(b.e), a.e != b.e);
  return select(select(false, cmp, !bz), !bz, az);
}

fn load_sigma() -> f32e {
  // UBO keeps exp as f32 for alignment; store signed bits as u32.
  return fnorm(f32e(u.pixel_scale, e_u(i32(u.pixel_scale_exp))));
}
`;

/**
 * @returns {string} WGSL f32eu arithmetic (no f16 required)
 */
export function buildArithF32eu() {
  return ARITH_F32EU;
}
