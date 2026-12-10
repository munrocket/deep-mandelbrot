/**
 * WGSL: Mandelbrot deep zoom via perturbation theory + BLA skips.
 *
 * Deltas use a running scale s: W = s·w, c = σ·ĉ.
 * Renormalize when |w| grows so deep zooms can escape before f32 overflow.
 * BLA A,B are scale-invariant; radius uses |W| = s|w|.
 *
 * Two compute variants share one body (SCALAR → f32 | f32e):
 *   COMPUTE_SHADER      — f32 scales (zoom ≥ ~1e-18)
 *   COMPUTE_SHADER_EXT  — f32e mantissa+exp (mid-deep and deeper)
 *
 * Compute writes rgba32float G-buffer: (lognu, N.x, N.y, mask).
 * Present samples that buffer and colors with lognu+time (+ HDRI in lolipop).
 */

/** Below ~1e-18, f32 cannot add σ·ĉ into O(1) w terms after renorm — use f32e. */
export const EXTENDED_SCALE_THRESHOLD = 1e-18;

const COMPUTE_HEAD = /* wgsl */ `
struct ComputeUniforms {
  rotor: vec2f,
  center: vec2f,       // offset / σ
  size: vec2f,         // (hx,hy) / σ
  imax: u32,
  orbit_len: u32,
  square_radius: f32,
  width: u32,
  height: u32,
  bla_enabled: u32,
  pixel_scale: f32,    // σ as f32, or f32e mantissa
  pixel_scale_exp: i32,// 0 in f32 mode; base-2 exp in f32e mode
  track_winner: u32,   // 1 → contribute to winner atomic reduction
  _pad2: f32,
};

// Scout / feedback: race-free packed winner (8 bytes).
// packed = (iter << WIN_ITER_SHIFT) | (pixel_index & WIN_INDEX_MASK)
// so a single atomicMax cannot pair a high iter with a stale index.
struct Winner {
  packed: atomic<u32>,
  _pad: u32,
};

const WIN_ITER_SHIFT: u32 = 14u;       // 18-bit iter → max 262143
const WIN_INDEX_MASK: u32 = 0x3FFFu;   // 14-bit index → max 16383 (128²)

@group(0) @binding(0) var<uniform> u: ComputeUniforms;
// Double-single orbit: xy = hi, zw = lo (Z ≈ hi + lo, ~48 bits in 2 Z w).
@group(0) @binding(1) var<storage, read> orbit: array<vec4f>;
@group(0) @binding(2) var gbuffer: texture_storage_2d<rgba32float, write>;
// BLA buffer: u32 L, M, minLevel, entryCount; u32 offsets[64]; f32 entries[N*8]
@group(0) @binding(3) var<storage, read> bla_raw: array<u32>;
@group(0) @binding(4) var<storage, read_write> winner: Winner;

const BLA_HEADER_U32: u32 = 68u; // 4 + 64
// Cap BLA applications (between unlimited and strict 1024) for deep high-iter views.
const BLA_MAX_STEPS: u32 = 1024u; // Fraktaler-3 default

fn orbit_ds(i: u32) -> vec4f {
  let j = min(i, u.orbit_len - 1u);
  return orbit[j];
}

fn cmul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// (hi + lo) * w with separate products so lo is not lost in f32(hi+lo).
fn cmul_ds(hi: vec2f, lo: vec2f, w: vec2f) -> vec2f {
  return cmul(hi, w) + cmul(lo, w);
}

fn bla_f32(word: u32) -> f32 {
  return bitcast<f32>(bla_raw[word]);
}

struct BlaHit {
  ax: f32,
  ay: f32,
  bx: f32,
  by: f32,
  l: u32,
  ok: u32,
};

`;

/** BLA helpers after ARITH so radius can use SCALAR (f32 or f32e). */
const BLA_FUNCS = /* wgsl */ `
// |s · w| < R. R==0 must reject (packed merges keep l>0 with R=0).
fn bla_w_ok(s: SCALAR, w_hat: vec2f, r2: f32) -> bool {
  let R = sqrt(max(r2, 0.0));
  if (!(R > 0.0)) {
    return false;
  }
  let prod: SCALAR = mul_f(s, length(w_hat));
  return soft_lt_r(prod, R);
}

fn lookup_bla(m: u32, w_hat: vec2f, s: SCALAR) -> BlaHit {
  var hit: BlaHit;
  hit.ok = 0u;
  hit.l = 0u;
  if (u.bla_enabled == 0u) {
    return hit;
  }
  let L = bla_raw[0];
  let M = bla_raw[1];
  let min_level = bla_raw[2];
  if (M == 0u || m == 0u || m >= M) {
    return hit;
  }

  var level = i32(min(L, countTrailingZeros(m)));
  let min_l = i32(min_level);
  loop {
    if (level < min_l) {
      break;
    }
    let lv = u32(level);
    let idx = m >> lv;
    let off = bla_raw[4u + lv];
    let base = BLA_HEADER_U32 + (off + idx) * 8u;
    let r2 = bla_f32(base + 4u);
    let l = bla_raw[base + 5u];
    if (l > 0u && bla_w_ok(s, w_hat, r2)) {
      hit.ax = bla_f32(base);
      hit.ay = bla_f32(base + 1u);
      hit.bx = bla_f32(base + 2u);
      hit.by = bla_f32(base + 3u);
      hit.l = l;
      hit.ok = 1u;
      return hit;
    }
    level = level - 1;
  }
  return hit;
}

fn bla_band_ok(s: SCALAR, wlen: f32) -> bool {
  // Early-out above any packed R; ε=2^-24 → R ≪ 1e-2.
  return bla_w_ok(s, vec2f(wlen, 0.0), 1.0e-4); // R=1e-2 → r2=1e-4
}
`;

/** f32 scale helpers — same roles as f32e add/sub/mul, identity conversions. */
const ARITH_F32 = /* wgsl */ `
fn add(a: f32, b: f32) -> f32 { return a + b; }
fn sub(a: f32, b: f32) -> f32 { return a - b; }
fn mul(a: f32, b: f32) -> f32 { return a * b; }
fn div(a: f32, b: f32) -> f32 { return a / b; }
fn mul_f(a: f32, b: f32) -> f32 { return a * b; }
fn from_f32(x: f32) -> f32 { return x; }
fn to_f32(a: f32) -> f32 { return a; }
fn smax(a: f32, b: f32) -> f32 { return max(a, b); }
fn sgt(a: f32, thr: f32) -> bool { return a > thr; }
fn soft_lt_r(prod: f32, R: f32) -> bool { return prod < R; }
fn soft_lt_s(a: f32, b: f32) -> bool { return a < b; }
fn mag2_e(x: f32, y: f32) -> f32 { return x * x + y * y; }
fn sqrt_e(a: f32) -> f32 { return sqrt(max(a, 0.0)); }
fn soft_underflow(s: f32) -> bool { return s == 0.0; }
fn s_is_zero(a: f32) -> bool { return a == 0.0; }

fn load_sigma() -> f32 {
  return max(u.pixel_scale, 1e-45);
}
`;

/**
 * f32e: float mantissa + int base-2 exponent (no full integer mantissa).
 * Public ops mirror f32 helpers: add / sub / mul / div / mul_f.
 */
const ARITH_F32E = /* wgsl */ `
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

fn sgt(a: f32e, thr: f32) -> bool {
  let t = to_f32e(thr);
  if (a.m == 0.0) {
    return false;
  }
  if (a.e != t.e) {
    return a.e > t.e;
  }
  return a.m > t.m;
}

// Scales are ≥ 0 — compare exponent then mantissa.
fn smax(a: f32e, b: f32e) -> f32e {
  if (a.m == 0.0) {
    return b;
  }
  if (b.m == 0.0) {
    return a;
  }
  if (a.e != b.e) {
    if (a.e > b.e) {
      return a;
    }
    return b;
  }
  if (a.m > b.m) {
    return a;
  }
  return b;
}

fn load_sigma() -> f32e {
  return fnorm(f32e(u.pixel_scale, u.pixel_scale_exp));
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
  if ((e & 1) != 0) {
    m = m * 0.5;
    e = e + 1;
  }
  return fnorm(f32e(sqrt(m), e / 2));
}

/** True when s is below f32 subnormal range (e < -149). */
fn soft_underflow(s: f32e) -> bool {
  return s.m != 0.0 && s.e < -149;
}

fn s_is_zero(a: f32e) -> bool {
  return a.m == 0.0;
}

// prod < R with full f32e range (σ below f32 true-min still compares).
fn soft_lt_r(prod: f32e, R: f32) -> bool {
  if (!(R > 0.0)) {
    return false;
  }
  if (prod.m == 0.0) {
    return true;
  }
  let t = to_f32e(R);
  if (prod.e != t.e) {
    return prod.e < t.e;
  }
  return prod.m < t.m;
}

/** SCALAR a < SCALAR b (full f32e range). */
fn soft_lt_s(a: f32e, b: f32e) -> bool {
  if (a.m == 0.0) {
    return b.m != 0.0;
  }
  if (b.m == 0.0) {
    return false;
  }
  if (a.e != b.e) {
    return a.e < b.e;
  }
  return a.m < b.m;
}
`;

/**
 * Shared perturbation kernel. SCALAR is replaced with f32 or f32e.
 * Running scale s / σ use SCALAR; delta w is f32; orbit Z is double-single.
 */
const COMPUTE_BODY = /* wgsl */ `
var<workgroup> wg_best_iter: atomic<u32>;
var<workgroup> wg_best_idx: atomic<u32>;

@compute @workgroup_size(8, 8)
fn cs_main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) lid: u32,
) {
  // Winner path: all lanes must reach barriers — never early-return before reduction.
  // track_winner is uniform, so this barrier stays in uniform control flow.
  if (u.track_winner != 0u) {
    if (lid == 0u) {
      atomicStore(&wg_best_iter, 0u);
      atomicStore(&wg_best_idx, 0u);
    }
    workgroupBarrier();
  }

  var n = 0.0;
  var rebase_count = 0u;
  let in_bounds = gid.x < u.width && gid.y < u.height;

  if (in_bounds) {
  let sigma: SCALAR = load_sigma();

  // Match previous fullscreen-triangle mapping: row 0 → clip y ≈ +1
  // center/size are already /σ, so pixel_delta is ĉ = c/σ.
  let ax = 2.0 * (f32(gid.x) + 0.5) / f32(u.width) - 1.0;
  let ay = 1.0 - 2.0 * (f32(gid.y) + 0.5) / f32(u.height);
  let zmap = u.size * vec2f(ax, ay);
  let pixel_delta = u.center + vec2f(
    zmap.x * u.rotor.y - zmap.y * u.rotor.x,
    dot(zmap, u.rotor),
  );

  // Running scale: W = s · w, c = σ · pixel_delta.
  // Renormalize when |w| grows so |W| can reach bailout before f32 overflow.
  var s: SCALAR = sigma;
  var uu = pixel_delta.x;
  var vv = pixel_delta.y;
  var zz = 0.0;
  var m = 0u;
  let steps = u.imax;
  var ops = 0u;
  var bla_steps = 0u;
  var z_esc = vec2f(0.0, 0.0);
  let esc_r = sqrt(max(u.square_radius, 16.0));

  loop {
    if (n >= f32(steps) || ops >= steps) {
      break;
    }
    ops = ops + 1u;

    // Keep |w| moderate so s can grow into the escape-representable range.
    var wl = length(vec2f(uu, vv));
    if (wl > 1e6) {
      let inv = 1e-6;
      uu = uu * inv;
      vv = vv * inv;
      s = mul(s, from_f32(1e6)); // s *= 1e6
      wl = wl * inv;
    }

    let Od = orbit_ds(m);
    var Zhi = vec2f(Od.x, Od.y);
    var Zlo = vec2f(Od.z, Od.w);
    var Z = Zhi + Zlo;
    let W = vec2f(uu, vv);
    let s_f = to_f32(s);
    let soft = soft_underflow(s);
    // SCALAR |W| components (survive when to_f32(s) flushes).
    let Wx: SCALAR = mul_f(s, uu);
    let Wy: SCALAR = mul_f(s, vv);
    let W2: SCALAR = mag2_e(Wx, Wy);
    let Wabs_s: SCALAR = sqrt_e(W2);
    let Wabs = to_f32(Wabs_s); // may be 0 when s is sub-f32

    // Prefer |Z+W|² when representable (needed for smooth iter). Only fall back
    // to |W| when s·w overflows — never a constant zz (that bands the palette).
    // Add lo then s·w so tiny corrections are not lost against Zhi.
    let sw = vec2f(to_f32(Wx), to_f32(Wy));
    var z_full = Zhi + (Zlo + sw);
    // Soft Z+W in SCALAR (for rebase / tiny-|Z| step when f32 flushes).
    let zx_s: SCALAR = add(add(from_f32(Zhi.x), from_f32(Zlo.x)), Wx);
    let zy_s: SCALAR = add(add(from_f32(Zhi.y), from_f32(Zlo.y)), Wy);
    let z2_soft: SCALAR = mag2_e(zx_s, zy_s);
    zz = dot(z_full, z_full);
    // If f32 z_full collapsed but SCALAR |Z+W| is live, use a finite stand-in.
    if (!(zz == zz) || (zz == 0.0 && !s_is_zero(z2_soft))) {
      let zf = to_f32(z2_soft);
      if (zf > 0.0) {
        zz = zf;
      }
    }
    z_esc = z_full;

    if (wl > 1e30 || (Wabs > esc_r && (!(zz == zz) || zz > 1e30))) {
      zz = max(Wabs * Wabs, u.square_radius * 4.0);
      z_esc = W;
      break;
    }

    // Glitch: |Z+W|² < 2 |W|²  ⟺  |Z|² + 2 Re(Z·W) < |W|²
    // Evaluate in SCALAR so sf2==0 (s subnormal) still rebases.
    var resume_at_z1 = false;
    let z2 = dot(Z, Z);
    let reZW: SCALAR = add(mul_f(Wx, Z.x), mul_f(Wy, Z.y));
    let lhs: SCALAR = add(from_f32(z2), mul_f(reZW, 2.0));
    var want_rebase = m + 1u >= u.orbit_len;
    want_rebase = want_rebase || soft_lt_s(lhs, W2);
    // Conservative Pauldelbrot: |Z+W|² < G |Z|² with G=1e-2 (tiny Z only).
    if (z2 > 0.0 && z2 < 1.0e-8) {
      want_rebase = want_rebase || soft_lt_s(z2_soft, from_f32(z2 * 1.0e-2));
    }
    if (want_rebase) {
      rebase_count = rebase_count + 1u;
      let zl_s: SCALAR = sqrt_e(z2_soft);
      let zl = to_f32(zl_s);
      // Black-diamond guard: soft |Z+W|==0 but w live and s subnormal → keep w.
      if (s_is_zero(zl_s) && wl > 0.0 && (s_f == 0.0 || soft)) {
        Zhi = vec2f(0.0);
        Zlo = vec2f(0.0);
        Z = vec2f(0.0);
        resume_at_z1 = true;
      } else if (s_is_zero(zl_s)) {
        s = sigma;
        uu = 0.0;
        vv = 0.0;
        Zhi = vec2f(0.0);
        Zlo = vec2f(0.0);
        Z = vec2f(0.0);
        resume_at_z1 = true;
      } else {
        // SCALAR divide for s/w — do not force Z=0 critical traps via f32-only zl.
        s = smax(zl_s, sigma);
        uu = to_f32(div(zx_s, s));
        vv = to_f32(div(zy_s, s));
        Zhi = vec2f(0.0);
        Zlo = vec2f(0.0);
        Z = vec2f(0.0);
        resume_at_z1 = true;
      }
    }

    if (zz > u.square_radius) {
      break;
    }

    // BLA: W ← A W + B c  ⇒  w ← A w + B (σ/s) ĉ. Radius |W|=s|w| < R.
    // Skip BLA while s is below f32 range — |s·w| always passes the radius
    // test and wrongly accepts every skip (flat / glitched frames).
    // Add B·(σ/s)ĉ in SCALAR so mid-deep δc is not flushed by f32 add.
    let ratio: SCALAR = div(sigma, s);
    if (!soft && !resume_at_z1 && m > 0u && bla_steps < BLA_MAX_STEPS && z2 > 1.0e-8) {
      let Wcur = vec2f(uu, vv);
      if (bla_band_ok(s, length(Wcur))) {
        let b = lookup_bla(m, Wcur, s);
        if (b.ok != 0u) {
          let A = vec2f(b.ax, b.ay);
          let B = vec2f(b.bx, b.by);
          let cx: SCALAR = mul_f(ratio, pixel_delta.x);
          let cy: SCALAR = mul_f(ratio, pixel_delta.y);
          let bcx: SCALAR = sub(mul_f(cx, B.x), mul_f(cy, B.y));
          let bcy: SCALAR = add(mul_f(cx, B.y), mul_f(cy, B.x));
          let aw = cmul(A, Wcur);
          let nx: SCALAR = add(from_f32(aw.x), bcx);
          let ny: SCALAR = add(from_f32(aw.y), bcy);
          let nzx = to_f32(nx);
          let nzy = to_f32(ny);
          if (nzx == nzx && nzy == nzy && abs(nzx) < 1e30 && abs(nzy) < 1e30) {
            uu = nzx;
            vv = nzy;
            n += f32(b.l);
            m += b.l;
            bla_steps = bla_steps + 1u;
            continue;
          }
        }
      }
    }

    // Tiny-|Z| / post-rebase: one full soft PT step in SCALAR, then rescale.
    // Gate carefully — z2 < 1e-6 regresses to solid frames.
    let tiny_z = resume_at_z1 || z2 < 1.0e-16;
    if (tiny_z) {
      let cx: SCALAR = mul_f(sigma, pixel_delta.x);
      let cy: SCALAR = mul_f(sigma, pixel_delta.y);
      // After rebase, perturbation holds full Z+W and local Z is 0 → square zx_s.
      // Otherwise W' = 2 Z W + W² + σ ĉ with live Z.
      var Ux: SCALAR = Wx;
      var Uy: SCALAR = Wy;
      var Zw_x: SCALAR = sub(mul_f(Wx, Z.x), mul_f(Wy, Z.y));
      var Zw_y: SCALAR = add(mul_f(Wx, Z.y), mul_f(Wy, Z.x));
      if (resume_at_z1) {
        Ux = zx_s;
        Uy = zy_s;
        // Black-diamond: zx_s≈0 but w live — keep s·w.
        if (s_is_zero(zx_s) && s_is_zero(zy_s) && wl > 0.0) {
          Ux = Wx;
          Uy = Wy;
        }
        Zw_x = from_f32(0.0);
        Zw_y = from_f32(0.0);
      }
      let U2x: SCALAR = sub(mul(Ux, Ux), mul(Uy, Uy));
      let U2y: SCALAR = mul_f(mul(Ux, Uy), 2.0);
      let nx: SCALAR = add(add(mul_f(Zw_x, 2.0), U2x), cx);
      let ny: SCALAR = add(add(mul_f(Zw_y, 2.0), U2y), cy);
      let n2: SCALAR = mag2_e(nx, ny);
      let nm: SCALAR = sqrt_e(n2);
      if (s_is_zero(nm)) {
        zz = max(Wabs * Wabs, u.square_radius * 4.0);
        z_esc = vec2f(uu, vv);
        break;
      }
      s = smax(nm, sigma);
      uu = to_f32(div(nx, s));
      vv = to_f32(div(ny, s));
      n += 1.0;
      // orbit[0] = Z_1 = C — resume there after rebase.
      if (resume_at_z1) {
        m = 0u;
      } else {
        m += 1u;
      }
      continue;
    }

    // Fast path: w ← 2 Z w + s w² + (σ/s) ĉ  (Z·w via double-single).
    // Accumulate (σ/s)ĉ in SCALAR before to_f32 — bare f32 add flushes mid-deep δc.
    let Wcur = vec2f(uu, vv);
    let zw = cmul_ds(Zhi, Zlo, Wcur);
    let ww = cmul(Wcur, Wcur);
    let sw2x: SCALAR = mul_f(s, ww.x);
    let sw2y: SCALAR = mul_f(s, ww.y);
    let cx: SCALAR = mul_f(ratio, pixel_delta.x);
    let cy: SCALAR = mul_f(ratio, pixel_delta.y);
    let nux: SCALAR = add(add(from_f32(2.0 * zw.x), sw2x), cx);
    let nuy: SCALAR = add(add(from_f32(2.0 * zw.y), sw2y), cy);
    let nuu = to_f32(nux);
    let nvv = to_f32(nuy);
    if (nuu != nuu || nvv != nvv) {
      zz = max(Wabs * Wabs, u.square_radius * 4.0);
      z_esc = Wcur;
      break;
    }
    uu = nuu;
    vv = nvv;

    n += 1.0;
    m += 1u;
  }

  let coord = vec2i(i32(gid.x), i32(gid.y));
  // Deep zoom can leave zz=Inf; that makes log/log → NaN and kills smooth bands.
  // Cap only overflow — keep real |z|² when finite so the fractional iter stays smooth.
  zz = min(zz, 1e30);
  if (zz != zz) {
    zz = u.square_radius * 4.0;
  }
  if (n >= f32(steps) - 0.5 && zz <= u.square_radius) {
    textureStore(gbuffer, coord, vec4f(0.0, 0.0, 0.0, 0.0));
  } else {
    let nu = n - log2(log2(max(zz, 1.0001))) + 4.0;
    let lognu = log(nu + 1.0) * 5.0;

    // Deferred normal: radial exterior direction at escape (skips per-step D).
    var N = z_esc;
    let Nm = length(N);
    if (Nm > 1e-20) {
      N = N / Nm;
    } else {
      N = vec2f(0.0, 0.0);
    }

    textureStore(gbuffer, coord, vec4f(lognu, N.x, N.y, 1.0));
  }
  } // in_bounds

  // Workgroup max → one race-free atomicMax into the packed global winner.
  // Among equal iters, prefer *fewer* rebases (stable interior) over glitchy edges.
  if (u.track_winner != 0u) {
    var my_iter = 0u;
    var my_key = 0u;
    if (in_bounds) {
      my_iter = min(u32(n), 0x3FFFFu); // fits WIN_ITER_SHIFT packing
      let idx = gid.y * u.width + gid.x;
      let rb = min(rebase_count, 255u);
      my_key = ((255u - rb) << 24u) | (idx & 0x00FFFFFFu);
    }
    atomicMax(&wg_best_iter, my_iter);
    workgroupBarrier();
    let best_iter = atomicLoad(&wg_best_iter);
    if (my_iter == best_iter && best_iter > 0u) {
      atomicMax(&wg_best_idx, my_key);
    }
    workgroupBarrier();
    if (lid == 0u) {
      let w_iter = atomicLoad(&wg_best_iter);
      let w_idx = atomicLoad(&wg_best_idx) & WIN_INDEX_MASK;
      if (w_iter > 0u) {
        let packed = (w_iter << WIN_ITER_SHIFT) | w_idx;
        atomicMax(&winner.packed, packed);
      }
    }
  }
}
`;

function buildComputeShader(arith) {
  const scalar = arith === ARITH_F32E ? 'f32e' : 'f32';
  const bla = BLA_FUNCS.replaceAll('SCALAR', scalar);
  return COMPUTE_HEAD + arith + bla + COMPUTE_BODY.replaceAll('SCALAR', scalar);
}

export const COMPUTE_SHADER = buildComputeShader(ARITH_F32);
export const COMPUTE_SHADER_EXT = buildComputeShader(ARITH_F32E);

export const PRESENT_SHADER = /* wgsl */ `
const PI: f32 = 3.141592653589793;

struct PresentUniforms {
  time: f32,
  color_mode: u32,
  _pad0: f32,
  _pad1: f32,
};

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@group(0) @binding(0) var<uniform> u: PresentUniforms;
@group(0) @binding(1) var gbuffer_tex: texture_2d<f32>;
@group(0) @binding(2) var env_map: texture_2d<f32>;
@group(0) @binding(3) var env_samp: sampler;

@vertex
fn vs_quad(@builtin(vertex_index) vi: u32) -> VSOut {
  var p = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f( 3.0, -1.0),
    vec2f(-1.0,  3.0),
  );
  let a = p[vi];
  var out: VSOut;
  out.pos = vec4f(a, 0.0, 1.0);
  // Clip y=+1 → uv.y=0 (texture top)
  out.uv = vec2f(a.x * 0.5 + 0.5, 0.5 - a.y * 0.5);
  return out;
}

fn sample_env(dir: vec3f) -> vec3f {
  let d = normalize(dir);
  let uv = vec2f(
    0.5 + atan2(d.x, d.z) / (2.0 * PI),
    0.5 - asin(clamp(d.y, -1.0, 1.0)) / PI,
  );
  return textureSampleLevel(env_map, env_samp, uv, 0.0).rgb;
}

fn pcg1f(n: u32) -> u32 {
  var h = n * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  return (h >> 22u) ^ h;
}

fn rand11(f: f32) -> f32 {
  return f32(pcg1f(bitcast<u32>(f))) / f32(0xffffffffu);
}

fn rainbow(t: f32) -> vec3f {
  return vec3f(0.55, 0.4, 0.3)
    + vec3f(0.60, 0.61, 0.45)
    * cos(6.28318 * (vec3f(0.8, 0.75, 0.8) * t + vec3f(0.285, 0.54, 0.88)));
}

fn lolipop(x: f32) -> vec3f {
  let bands = 2.0;
  let bu = fract(x * bands);
  let bv = floor(x * bands) / bands;
  let col = rainbow(rand11(bv) + 0.2 * bu);
  return mix(vec3f(1.0), col, 1. - smoothstep(.0, .03, bu) + smoothstep(.07, .1, bu));
}

@fragment
fn fs_present(in: VSOut) -> @location(0) vec4f {
  // rgba32float is unfilterable — use textureLoad, not textureSample*
  let dims = vec2f(textureDimensions(gbuffer_tex));
  let px = vec2i(min(in.uv * dims, dims - 1.0));
  let g = textureLoad(gbuffer_tex, px, 0);
  if (g.a < 0.5) {
    return vec4f(0.0, 0.0, 0.0, 1.0);
  }

  let lognu = g.r + u.time;

  if (u.color_mode == 0u) {
    let palette = 0.5 + 0.5 * cos(3.0 + lognu + vec3f(0.0, 0.6, 1.0));
    return vec4f(palette, 1.0);
  }

  let albedo = lolipop(lognu);
  let N = normalize(vec3f(g.g, g.b, 1.0));
  let V = normalize(vec3f(0.0, 0.1, 1.0));
  let NdotV = max(dot(N, V), 1e-4);
  let R = reflect(-V, N);

  // Glossy plastic / candy: dielectric F0, diffuse albedo + env specular
  let metallic = 0.0;
  let roughness = 0.2;
  let F0 = mix(vec3f(0.04), albedo, metallic);
  // Lagarde roughness-aware Schlick for image-based lighting
  let F = F0 + (max(vec3f(1.0 - roughness), F0) - F0) * pow(1.0 - NdotV, 5.0);
  let kd = (vec3f(1.0) - F) * (1.0 - metallic);

  let irradiance = sample_env(N);   // cheap diffuse irradiance
  let radiance = sample_env(R);     // glossy specular lobe (mirror approx)
  let color = kd * albedo * irradiance + F * radiance;
  return vec4f(color, 1.0);
}
`;
