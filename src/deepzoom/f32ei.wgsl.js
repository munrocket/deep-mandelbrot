/**
 * floatexp → WGSL (f32 mantissa). Reference port of Very Plotter floatexp.js v0.10.0.
 * https://philthompson.me/very-plotter/floatexp.js
 *
 * Representation: value ≈ v · 10^e  (decimal exponent).
 * Production shaders use base-2 f32eh / f32eu instead — see audit notes in
 * those files / this module’s compare table in git history / PR notes.
 *
 * f32 adaptations vs JS Number floatexp:
 *   - mantissa f32; exponent i32
 *   - add/sub discard when |Δe| > 38  (10^38 ≈ f32 max; was 307 for f64)
 *   - eq ε 1e-6  (was 1e-15); ln ε 1e-7  (was 1e-20)
 *   - InfNum / string constructors omitted → from_f32
 *   - floatexp ln shadowed kthTerm — fixed; sub underflow returns −b — fixed
 */

export const ARITH_F32EI = /* wgsl */ `
struct floatexp {
  v: f32,
  e: i32,
}

const FE_LOG2_10: f32 = 3.321928094887362;
const FE_LN10: f32 = 2.302585092994046;
const FE_ADD_THRESH: i32 = 38;
const FE_EQ_EPS: f32 = 1e-6;

fn fe_pow10(exp: i32) -> f32 {
  return exp2(f32(exp) * FE_LOG2_10);
}

fn fnorm(a: f32ei) -> f32ei {
  if (a.v == 0.0) {
    return f32ei(0.0, 0);
  }
  let r = frexp(a.v);
  let pwr = i32(floor(log(abs(r.fract)) / FE_LN10 + f32(r.exp) / FE_LOG2_10));
  return f32ei(r.fract * exp2(f32(r.exp) - f32(pwr) * FE_LOG2_10), a.e + pwr);
}

fn from_f32(n: f32) -> f32ei {
  return fnorm(f32ei(n, 0));
}

fn mul(a: f32ei, b: f32ei) -> f32ei {
  return fnorm(f32ei(a.v * b.v, a.e + b.e));
}

fn div(a: f32ei, b: f32ei) -> f32ei {
  return fnorm(f32ei(a.v / b.v, a.e - b.e));
}

fn add(a: f32ei, b: f32ei) -> f32ei {
  if (b.v == 0.0) {
    return a;
  }
  if (a.v == 0.0) {
    return b;
  }
  if (a.e > b.e) {
    let e_diff = a.e - b.e;
    if (e_diff > FE_ADD_THRESH) {
      return a;
    }
    return fnorm(f32ei(a.v + b.v / fe_pow10(e_diff), a.e));
  } else {
    let e_diff = b.e - a.e;
    if (e_diff > FE_ADD_THRESH) {
      return b;
    }
    return fnorm(f32ei(b.v + a.v / fe_pow10(e_diff), b.e));
  }
}

fn sub(a: f32ei, b: f32ei) -> f32ei {
  add(a, f32ei(-b.v, b.e));
}

fn fe_eq(a: f32ei, b: f32ei) -> bool {
  if (abs(a.v) < FE_EQ_EPS && abs(b.v) < FE_EQ_EPS) {
    return true;
  }
  if (a.e != b.e) {
    return false;
  }
  return abs(a.v - b.v) < FE_EQ_EPS;
}

fn fe_gt(a: f32ei, b: f32ei) -> bool {
  if (abs(a.v - b.v) < FE_EQ_EPS) {
    return a.e > b.e;
  }
  if (a.v < 0.0) {
    if (b.v >= 0.0) {
      return false;
    }
  } else if (a.v > 0.0) {
    if (b.v <= 0.0) {
      return true;
    }
  } else {
    return b.v < 0.0;
  }
  if (a.e > b.e) {
    return true;
  }
  if (a.e < b.e) {
    return false;
  }
  return a.v > b.v;
}

fn fe_ge(a: f32ei, b: f32ei) -> bool {
  return fe_eq(a, b) || fe_gt(a, b);
}

fn fe_lt(a: f32ei, b: f32ei) -> bool {
  if (abs(a.v - b.v) < FE_EQ_EPS) {
    return a.e < b.e;
  }
  if (a.v < 0.0) {
    if (b.v >= 0.0) {
      return true;
    }
  } else if (a.v > 0.0) {
    if (b.v <= 0.0) {
      return false;
    }
  } else {
    return b.v > 0.0;
  }
  if (a.e > b.e) {
    return false;
  }
  if (a.e < b.e) {
    return true;
  }
  return a.v < b.v;
}

fn fe_le(a: f32ei, b: f32ei) -> bool {
  return fe_eq(a, b) || fe_lt(a, b);
}

const FE_SQRT10: f32 = 3.1622776601683795;

fn fe_sqrt(a: f32ei) -> f32ei {
  if (a.v == 0.0) {
    return a;
  }
  // >> arithmetic → ⌊e/2⌋ for odd negative (WGSL i32 / truncates toward 0)
  if ((a.e & 1) == 0) {
    return fnorm(f32ei(sqrt(a.v), a.e >> 1));
  }
  return fnorm(f32ei(sqrt(a.v) * FE_SQRT10, a.e >> 1));
}

const FE_LN10_FE: f32ei = f32ei(2.302585092994046, 0);
const FE_LN_EPSILON: f32ei = f32ei(1.0, -7);
const FE_ONE: f32ei = f32ei(1.0, 0);
const FE_KLIMIT: f32ei = f32ei(1.0, 3);

fn fe_ln(a: f32ei) -> f32ei {
  var aligned = fnorm(a);
  aligned.v = aligned.v / 10.0;
  aligned.e = aligned.e + 1;

  let a_minus_one = sub(from_f32(aligned.v), FE_ONE);
  var a_minus_one_power = FE_ONE;
  var kth_term = FE_ONE;
  var ln = f32ei(0.0, 0);
  var do_add = false;
  var k = FE_ONE;

  loop {
    if (!(fe_gt(kth_term, FE_LN_EPSILON) && fe_lt(k, FE_KLIMIT))) {
      break;
    }
    do_add = !do_add;
    a_minus_one_power = mul(a_minus_one_power, a_minus_one);
    kth_term = div(a_minus_one_power, k);
    if (do_add) {
      ln = add(ln, kth_term);
    } else {
      ln = sub(ln, kth_term);
    }
    k = add(k, FE_ONE);
  }

  return add(ln, mul(from_f32(f32(aligned.e)), FE_LN10_FE));
}
`;

/** @returns {string} WGSL f32ei (decimal, f32 mantissa) — reference only */
export function buildArithFloatexpF32() {
  return ARITH_F32EI;
}
