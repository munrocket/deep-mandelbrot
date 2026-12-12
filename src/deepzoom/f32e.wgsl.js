/**
 * f32e: float mantissa + int base-2 exponent (no full integer mantissa).
 * Public ops mirror f32 helpers: add / sub / mul / div / mul_f.
 */
export const ARITH_F32E = /* wgsl */ `
struct f32e {
  m: f32,
  e: i32,
}

fn to_f32e(x: f32) -> f32e {
  if (x == 0.0) {
    return f32e(0.0, 0);
  }
  let r = frexp(x);
  return f32e(r.fract, r.exp);
}

fn to_f32(a: f32e) -> f32 {
  if (a.m == 0.0) {
    return 0.0;
  }
  // f32 normals ~[-126,127]; subnormals down to ~-149. Do not flush at -128 —
  // scales like 1e-43 are subnormal and must survive for BLA radius / rebase.
  if (a.e > 127) {
    return select(-3.4e38, 3.4e38, a.m > 0.0);
  }
  if (a.e < -149) {
    return 0.0;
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

fn add(a_in: f32e, b_in: f32e) -> f32e {
  var a = a_in;
  var b = b_in;
  if (a.m == 0.0) {
    return b;
  }
  if (b.m == 0.0) {
    return a;
  }
  if (a.e < b.e) {
    let t = a;
    a = b;
    b = t;
  }
  let diff = a.e - b.e;
  if (diff > 24) {
    return a;
  }
  let bm = ldexp(b.m, -diff);
  return fnorm(f32e(a.m + bm, a.e));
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
  let odd = (a.e & 1) != 0;
  let m = select(a.m, a.m * 0.5, odd);
  let e = select(a.e, a.e + 1, odd);
  return fnorm(f32e(sqrt(m), e / 2));
}

/** True when s is below f32 subnormal range (e < -149). */
fn soft_underflow(s: f32e) -> bool {
  return s.m != 0.0 && s.e < -149;
}

fn s_is_zero(a: f32e) -> bool {
  return a.m == 0.0;
}

/** SCALAR a < SCALAR b (full f32e range). */
fn soft_lt_s(a: f32e, b: f32e) -> bool {
  let az = a.m == 0.0;
  let bz = b.m == 0.0;
  let cmp = select(a.m < b.m, a.e < b.e, a.e != b.e);
  // az → !bz; bz → false; else cmp. (select cannot return f32e structs.)
  return select(select(false, cmp, !bz), !bz, az);
}

fn load_sigma() -> f32e {
  return fnorm(f32e(u.pixel_scale, u.pixel_scale_exp));
}
`;
