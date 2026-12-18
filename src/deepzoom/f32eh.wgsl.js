/**
 * f32eh: f32 mantissa + f16 base-2 exponent (requires enable f16).
 * Used for mid-deep extended σ while scale > F32EI_DEPTH_THRESHOLD (1e-151).
 * Deeper zooms use f32ei (i32 exp). Public ops mirror f32 helpers.
 * Shaders use `float` via `alias float = f32eh`.
 */

export const ARITH_F32EH = /* wgsl */ `
struct f32eh {
  m: f32,
  e: f16,
}
alias float = f32eh;

fn from_f32(x: f32) -> float {
  if (x == 0.0) {
    return float(0.0, 0.0h);
  }
  let r = frexp(x);
  return float(r.fract, f16(r.exp));
}

fn to_f32(a: float) -> f32 {
  if (a.e < -126.0h) {
    return 0.0;
  }
  if (a.e > 127.0h) {
    return sign(a.m) * 3.4e38;
  }
  return ldexp(a.m, i32(a.e));
}

fn fnorm(a: float) -> float {
  if (a.m == 0.0) {
    return float(0.0, 0.0h);
  }
  let r = frexp(a.m);
  return float(r.fract, a.e + f16(r.exp));
}

fn add(a: float, b: float) -> float {
  if (a.m == 0.0) {
    return b;
  }
  if (b.m == 0.0) {
    return a;
  }
  let diff = a.e - b.e;
  if (diff > 24.0h) {
    return a;
  }
  if (diff < -24.0h) {
    return b;
  }
  if (diff >= 0.0h) {
    let sum = a.m + ldexp(b.m, -i32(diff));
    return fnorm(float(sum, a.e));
  } else {
    let sum = ldexp(a.m, i32(diff)) + b.m;
    return fnorm(float(sum, b.e));
  }
}

fn sub(a: float, b: float) -> float {
  return add(a, float(-b.m, b.e));
}

fn mul(a: float, b: float) -> float {
  let m = a.m * b.m;
  if (m == 0.0) {
    return float(0.0, 0.0h);
  }
  let small = abs(m) < 0.5;
  return float(select(m, m * 2.0, small), a.e + b.e - select(0.0h, 1.0h, small));
}

fn div(a: float, b: float) -> float {
  if (a.m == 0.0 || b.m == 0.0) {
    return float(0.0, 0.0h);
  }
  let m = a.m / b.m;
  let big = abs(m) >= 1.0;
  return float(select(m, m * 0.5, big), a.e - b.e + select(0.0h, 1.0h, big));
}

fn mul_f(a: float, b: f32) -> float {
  return fnorm(float(a.m * b, a.e));
}

fn scale_pow2(a: float, k: i32) -> float {
  if (a.m == 0.0) {
    return a;
  }
  return float(a.m, a.e + f16(k));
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
    return float(0.0, 0.0h);
  }
  let odd = (i32(a.e) & 1) != 0;
  let m = select(a.m, a.m * 0.5, odd);
  let e = select(a.e, a.e + 1.0h, odd);
  let sm = sqrt(m);
  let ov = sm >= 1.0;
  return float(select(sm, sm * 0.5, ov), e * 0.5h + select(0.0h, 1.0h, ov));
}

/** Monotonic u32 key for |δ|² = s²·w_mag2 (branchless, conservatively rounded up by +2 ulp). */
fn delta_r2_key(s: float, w_mag2: f32) -> u32 {
  let tiny = w_mag2 < 1e-34;
  let wm = select(w_mag2, w_mag2 * 1.8446744e19, tiny);
  let p = (s.m * s.m) * wm;
  let bits = bitcast<u32>(p) + 2u;
  let eb = i32(bits >> 23u) + i32(s.e) * 2 + select(32641, 32577, tiny);
  let normal = (u32(eb) << 16u) | ((bits >> 7u) & 0xffffu);
  let clamped = select(select(normal, 0xffffffffu, eb >= 65535), 0u, eb <= 0);
  return select(clamped, 0u, !(w_mag2 > 0.0) || s.m == 0.0);
}

/** True when to_f32 would flush (e < -126). */
fn s_underflows_f32(s: float) -> bool {
  return s.m != 0.0 && s.e < -126.0h;
}

/** True when s * |w| (|w| ≤ 2^20) could risk f32 |z|² overflow. */
fn s_near_f32_max(s: float) -> bool {
  return s.m != 0.0 && s.e > 35.0h;
}

/** True when s² could underflow f32 normal floor (e < -50). */
fn s_sq_below_fast_gate(s: float) -> bool {
  return s.m == 0.0 || s.e < -50.0h;
}

fn s_is_zero(a: float) -> bool {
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
  // UBO keeps exp as f32 for alignment; narrow on load.
  return fnorm(float(u.pixel_scale, f16(u.pixel_scale_exp)));
}
`;

/** Construct f32eh from (mantissa, base-2 exponent) for tiny-Z decoding. */
export const MAKE_FLOAT_F32EH = /* wgsl */ `
fn make_float(m: f32, e: i32) -> float {
  if (m == 0.0) {
    return float(0.0, 0.0h);
  }
  let r = frexp(m);
  return float(r.fract, f16(e + r.exp));
}
`;

/**
 * @returns {string} WGSL f32eh arithmetic (requires enable f16)
 */
export function buildArithF32eh() {
  return ARITH_F32EH;
}
