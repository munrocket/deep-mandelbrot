import { buildArithF32eh, MAKE_FLOAT_F32EH } from './f32eh.wgsl.js';
import { buildArithF32ei, MAKE_FLOAT_F32EI } from './f32ei.wgsl.js';
import {
  TINYZ_CLEAR_Z,
  TINYZ_LOAD,
  TINYZ_ZFULL,
  TINYZ_ZW,
} from './tinyz.wgsl.js';
import {
  resolveColoring,
  formatStoreHelpers,
  presentFor,
  DEFAULT_COLORING,
} from './color.wgsl.js';
import {
  PROGRESSIVE_SNIPPETS,
  SCOUT_SNIPPETS,
  applyWinnerSnippets,
} from './scouts.wgsl.js';

/**
 * WGSL compute + present shaders for deep-zoom Mandelbrot perturbation.
 *
 * Recurrence (Zhuoran / mathr):
 *   Reference orbit: Z_0 = 0, Z_{m+1} = Z_m² + C  (stored as double-single Z_hi + Z_lo)
 *   Pixel offset:    Δc = σ · dc                  (unit-scaled pixel coordinate dc)
 *   Perturbation:    δ  = s · w                   (running scale s, f32 mantissa w)
 *   Full orbit:      z  = Z_m + δ
 *   Step:            δ_{n+1} = 2·Z_m·δ_n + δ_n² + Δc
 *
 * Compute backends share one body via native WGSL `alias float = ...`:
 *   f32   — scale ≥ EXTENDED_SCALE_THRESHOLD (5e-18): `alias float = f32`
 *   f32eh — 1e-151 < scale < 5e-18 (with shader-f16): `alias float = f32eh`
 *   f32ei — scale ≤ 1e-151 (or no f16 / tiny-Z orbit): `alias float = f32ei`
 *
 * Progressive compute omits scout winner atomics/barriers (see scouts.wgsl.js).
 * Coloring hooks come from color.wgsl.js — only the active mode is compiled.
 */

/**
 * Extended-scale threshold (matches GPU f32 normal floor √(2^-126) ≈ 1.08e-19
 * with ~50× headroom so s² never underflows in BLA radius or rebase guards).
 */
export const EXTENDED_SCALE_THRESHOLD = 5e-18;

/**
 * At/below this σ, switch from f32eh (f16 exp) to f32ei (i32 exp) and auto-enable
 * tiny-Z packing. Soft PT intermediates stress f16 exp near 4·log2(σ) ≈ -2008;
 * switching at 1e-151 keeps headroom below the ±2048 f16 exact-integer cliff.
 */
export const F32EI_DEPTH_THRESHOLD = 1e-151;

/** Must match `@workgroup_size` in COMPUTE_SHADER / COMPUTE_SHADER_EXT. */
export const WORKGROUP_X = 8;
export const WORKGROUP_Y = 8;

const COMPUTE_PRELUDE = /* wgsl */ `
fn gstore(v: vec4f) -> vec4f {
  return v;
}

`;

const COMPUTE_HEAD = /* wgsl */ `
// flags: bit0 reuse_prev | bit1 skip_interior | bit2 reuse_escaped
// BLA on/off is bla_raw M (emptyBla → M=0); no uniform bit.
struct ComputeUniforms {
  rotor: vec2f,
  center: vec2f,       // offset / σ
  size: vec2f,         // (hx,hy) / σ
  imax: u32,
  orbit_len: u32,
  square_radius: f32,
  flags: u32,
  width: u32,          // pass width
  height: u32,         // pass height
  pixel_scale: f32,    // σ as f32, or f32e mantissa
  pixel_scale_exp: f32,// 0 in f32 mode; base-2 exp (narrowed to f16/i32 in f32e)
  stride: u32,         // screen pixels per pass texel (16/4/1); scout uses 1
  canvas_w: u32,       // real canvas width (clip ±1 spans this, not padded tex)
  canvas_h: u32,       // real canvas height
  origin_x: u32,       // tiled dispatch: add to gid.x (pass-local texel)
  origin_y: u32,       // tiled dispatch: add to gid.y
  _pad0: u32,          // UBO size → 80
};

// Bind groups by update frequency (lower = changes more often):
//   0 — per dispatch: uniforms + write target
//   1 — per progressive stage / frame: sampled inputs (+ scout winner)
//   2 — per reference view: orbit (+ BLA when compiled in)
@group(0) @binding(0) var<uniform> u: ComputeUniforms;
@group(0) @binding(1) var gbuffer: texture_storage_2d<rgba16float, write>;

// Previous coarser pass (or 1×1 dummy). Sampled when reuse_prev != 0.
@group(1) @binding(0) var prev_tex: texture_2d<f32>;
// Prior full-res frame. Sampled when reuse_escaped != 0 (iters bump).
@group(1) @binding(1) var last_frame: texture_2d<f32>;
__WINNER_BIND__

// Double-single orbit: xy = Z_hi, zw = Z_lo (Z ≈ Z_hi + Z_lo, ~48 bits in 2·Z·w).
@group(2) @binding(0) var<storage, read> orbit: array<vec4f>;
__BLA_BIND__

fn cmul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// (Z_hi + Z_lo) * w with separate products so Z_lo is not lost in f32(Z_hi + Z_lo).
fn cmul_ds(hi: vec2f, lo: vec2f, w: vec2f) -> vec2f {
  return cmul(hi, w) + cmul(lo, w);
}

// Eight coarse neighbors around (px, py). Center is not sampled.
const COARSE_PERIMETER: array<vec2i, 8> = array<vec2i, 8>(
  vec2i(-1, -1), vec2i(0, -1), vec2i(1, -1),
  vec2i(-1,  0),               vec2i(1,  0),
  vec2i(-1,  1), vec2i(0,  1), vec2i(1,  1),
);

// True when all 8 perimeter taps are in-bounds, on-canvas, and interior (g < 0.5).
fn coarse_perimeter_interior(px: i32, py: i32, prev_stride: u32, cw: u32, ch: u32) -> bool {
  let dims = vec2i(textureDimensions(prev_tex, 0));
  for (var i = 0u; i < 8u; i++) {
    let nx = px + COARSE_PERIMETER[i].x;
    let ny = py + COARSE_PERIMETER[i].y;
    if (nx < 0 || ny < 0 || nx >= dims.x || ny >= dims.y) {
      return false;
    }
    let nsx = f32(u32(nx) * prev_stride) + 0.5;
    let nsy = f32(u32(ny) * prev_stride) + 0.5;
    if (nsx > f32(cw) || nsy > f32(ch)) {
      return false;
    }
    let t = textureLoad(prev_tex, vec2i(nx, ny), 0);
    if (!(t.g < 0.5)) {
      return false;
    }
  }
  return true;
}
`;

const BLA_BIND = /* wgsl */ `
// Packed-AoS BLA buffer (24 B/entry, single cache line per hit):
//   Header (68 u32): [L, M, minLevel, entryCount, offsets[0..63]]
//   Entry  (6 u32):  [Ax_f32, Ay_f32, Bx_f32, By_f32, l_u32, r2_key_u32]
@group(2) @binding(1) var<storage, read> bla_raw: array<u32>;

const BLA_HEADER_U32: u32 = 68u; // 4 + 64

struct BlaHit {
  ax: f32,
  ay: f32,
  bx: f32,
  by: f32,
  l: u32,
  ok: u32,
};
`;

/** BLA lookup (monotonic u32 delta_key < r2_key across f32/f32eh/f32ei). */
const BLA_FUNCS = /* wgsl */ `
fn lookup_bla(m: u32, delta_key: u32, rem: u32, L: u32, M: u32, min_l: i32) -> BlaHit {
  var hit: BlaHit;
  hit.ok = 0u;
  hit.l = 0u;
  if (m >= M) {
    return hit;
  }

  var level = i32(min(L, countTrailingZeros(m)));
  loop {
    if (level < min_l) {
      break;
    }
    let lv = u32(level);
    let idx = bla_raw[4u + lv] + (m >> lv);
    let base = BLA_HEADER_U32 + idx * 6u;
    let l = bla_raw[base + 4u];
    if (l > 0u && l <= rem && delta_key < bla_raw[base + 5u]) {
      hit.ax = bitcast<f32>(bla_raw[base]);
      hit.ay = bitcast<f32>(bla_raw[base + 1u]);
      hit.bx = bitcast<f32>(bla_raw[base + 2u]);
      hit.by = bitcast<f32>(bla_raw[base + 3u]);
      hit.l = l;
      hit.ok = 1u;
      return hit;
    }
    level = level - 1;
  }
  return hit;
}
`;

const BLA_INIT = /* wgsl */ `
  let bla_L = bla_raw[0];
  let bla_M = bla_raw[1];
  let bla_min_l = i32(bla_raw[2]);
  let bla_align_mask = (1u << u32(bla_min_l)) - 1u;
`;

const BLA_TRY = /* wgsl */ `
        // BLA: skip l steps via δ <- A·δ + B·Δc when |δ|² < R² (alignment-gated)
        if (bla_M > 0u && m > 0u && (m & bla_align_mask) == 0u) {
          let dkey = delta_r2_key(st.s, w_mag2);
          let b = lookup_bla(m, dkey, max_iters - n, bla_L, bla_M, bla_min_l);
          if (b.ok != 0u) {
            let A = vec2f(b.ax, b.ay);
            let B = vec2f(b.bx, b.by);
            let aw = cmul(A, w);
            var w_next: vec2f;
            if (st.sigma_over_s != 0.0) {
              w_next = aw + cmul(B, dc) * st.sigma_over_s;
            } else {
              // Rare: σ/s underflowed f32 (s > 2^126 * σ); compute in extended float.
              let ratio_s: float = div(sigma, st.s);
              let dcr: float = mul_f(ratio_s, dc.x);
              let dci: float = mul_f(ratio_s, dc.y);
              let bc_re: float = sub(mul_f(dcr, B.x), mul_f(dci, B.y));
              let bc_im: float = add(mul_f(dcr, B.y), mul_f(dci, B.x));
              w_next = vec2f(
                to_f32(add(from_f32(aw.x), bc_re)),
                to_f32(add(from_f32(aw.y), bc_im)),
              );
            }
            if (w_next.x == w_next.x && w_next.y == w_next.y
              && abs(w_next.x) < 1e30 && abs(w_next.y) < 1e30) {
              w = w_next;
              n += b.l;
              m += b.l;
              __COLOR_ON_BLA__
              continue;
            }
          }
        }
`;

/** f32 arithmetic backend — `alias float = f32`, identity conversions. */
const ARITH_F32 = /* wgsl */ `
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

fn delta_r2_key(s: float, w_mag2: f32) -> u32 {
  if (!(w_mag2 > 0.0) || !(s > 0.0)) {
    return 0u;
  }
  let p = (s * s) * w_mag2;
  if (p >= 1.1754944e-38 && p < 1e38) {
    let bits = bitcast<u32>(p) + 2u;
    return (bits >> 7u) + 0x7f810000u; // (32768 - 127) << 16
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

fn load_sigma() -> float {
  return max(u.pixel_scale, 1e-45);
}
`;

/** Construct f32 `float` from (mantissa, base-2 exponent) for tiny-Z decoding. */
export const MAKE_FLOAT_F32 = /* wgsl */ `
fn make_float(m: f32, e: i32) -> float { return ldexp(m, e); }
`;

/** Compact ScaleState (minimal register footprint for high GPU occupancy). */
const SCALE_HELPERS = /* wgsl */ `
struct ScaleState {
  s: float,
  f32_val: f32,
  underflow: bool,
  sigma_over_s: f32,
};

fn init_scale(sigma: float) -> ScaleState {
  return ScaleState(sigma, to_f32(sigma), s_underflows_f32(sigma), 1.0);
}

fn make_scale(s: float, sigma: float) -> ScaleState {
  return ScaleState(s, to_f32(s), s_underflows_f32(s), to_f32(div(sigma, s)));
}
`;

/**
 * Shared perturbation kernel. Uses native WGSL `alias float = f32 | f32eh | f32ei`.
 * Running scale s and pixel scale σ use `float`; mantissa w is f32; orbit Z is double-single.
 */
const COMPUTE_BODY = /* wgsl */ `
__WINNER_WG__
@compute @workgroup_size(8, 8)
fn cs_main(
__WINNER_CS_PARAMS__
) {
__WINNER_INIT__
  var n: u32 = 0u;
__WINNER_STATE__
  // Tiled submits: gid is local to the strip; origin_* shifts into pass space.
  let gx = gid.x + u.origin_x;
  let gy = gid.y + u.origin_y;
  let in_bounds = gx < u.width && gy < u.height;
  var did_reuse = false;

  if (in_bounds) {
  let coord = vec2i(i32(gx), i32(gy));
  // Screen pixel for pass_SxS texel (i,j) is (i*S, j*S). Clip ±1 spans the
  // canvas (not padded tex) so the aim center stays at the canvas center.
  // Scout uses stride=1 with canvas_w=width (scout grid = full view).
  let stride = max(u.stride, 1u);
  let cw = max(u.canvas_w, 1u);
  let ch = max(u.canvas_h, 1u);

  // Progressive reuse: 1/16 coarser copy, iters-refine copy, 8-tap solid-guess
  if ((u.flags & 1u) != 0u && (gx & 3u) == 0u && (gy & 3u) == 0u) {
    let prev = textureLoad(prev_tex, vec2i(i32(gx >> 2u), i32(gy >> 2u)), 0);
    __TEX_STORE_COPY__
    did_reuse = true;
  }

  // Iters-only refine: exterior (g≥0.5 exit) is invariant when only imax grows.
  if (!did_reuse && (u.flags & 4u) != 0u) {
    let lx = i32(gx * stride);
    let ly = i32(gy * stride);
    let lf_dims = vec2i(textureDimensions(last_frame, 0));
    if (lx >= 0 && ly >= 0 && lx < lf_dims.x && ly < lf_dims.y) {
      let prev = textureLoad(last_frame, vec2i(lx, ly), 0);
      if (prev.g >= 0.5) {
        __TEX_STORE_COPY__
        did_reuse = true;
      }
    }
  }

  if (!did_reuse) {
  let sx = f32(gx * stride) + 0.5;
  let sy = f32(gy * stride) + 0.5;
  // Padding past the canvas: leave empty so present never samples junk.
  if (sx > f32(cw) || sy > f32(ch)) {
    __TEX_STORE_EMPTY__
  } else {
  // Solid-guess: if the 8 coarse perimeter taps are interior, skip PT/BLA.
  // OOB / past-canvas neighbors count as not-interior (padding exit=0).
  var did_skip = false;
  if ((u.flags & 3u) == 3u) { // reuse_prev | skip_interior
    let prev_stride = stride * 4u;
    if (coarse_perimeter_interior(i32(gx >> 2u), i32(gy >> 2u), prev_stride, cw, ch)) {
      __TEX_STORE_EMPTY__
      did_skip = true;
      did_reuse = true;
    }
  }
  if (!did_skip) {
  // Pixel offset: Δc = σ · dc (rotated complex coordinate)
  let sigma: float = load_sigma();
  let ax = 2.0 * sx / f32(cw) - 1.0;
  let ay = 1.0 - 2.0 * sy / f32(ch);
  let zmap = u.size * vec2f(ax, ay);
  let dc = u.center + vec2f(
    zmap.x * u.rotor.y - zmap.y * u.rotor.x,
    dot(zmap, u.rotor),
  );

  // Perturbation state: δ = s · w, Δc = σ · dc, z = Z_m + δ
  var st = init_scale(sigma);
  var w = dc;
  var z_mag2 = 0.0;
  var m = 0u;
  let max_iters = u.imax;
  let orbit_last = u.orbit_len - 1u;
  var z_esc = vec2f(0.0, 0.0);
  // Bailout as R² — compare |δ|² without sqrt.
  let bailout_r2 = max(u.square_radius, 16.0);
__BLA_INIT__
  __COLOR_STATE__

  // Perturbation loop: δ_{n+1} = 2·Z_m·δ_n + δ_n^2 + Δc
  loop {
    if (n >= max_iters) {
      break;
    }

    // Renormalize: absorb |w| > 2^20 or |w| < 2^-20 into scale s (single fast-path guard)
    var w_mag2 = dot(w, w);
    if (!(w_mag2 <= 1.0995116e12 && w_mag2 >= 9.094947e-13)) {
      if (w_mag2 > 1.0995116e12) {
        let wm = max(abs(w.x), abs(w.y));
        if (!(wm == wm) || wm > 1e38) {
          z_mag2 = max(to_f32(mul_f(mul(st.s, st.s), w_mag2)), u.square_radius * 4.0);
          z_esc = w;
          break;
        }
        let k = frexp(wm).exp;
        w = w * ldexp(1.0, -k);
        st = make_scale(scale_pow2(st.s, k), sigma);
        w_mag2 = dot(w, w);
      } else if (!(w_mag2 == w_mag2)) {
        z_mag2 = u.square_radius * 4.0;
        z_esc = w;
        break;
      } else if (w.x != 0.0 || w.y != 0.0) {
        let wm = max(abs(w.x), abs(w.y));
        let k = frexp(wm).exp;
        let s_try: float = scale_pow2(st.s, k);
        if (!s_lt(s_try, sigma)) {
          w = w * ldexp(1.0, -k);
          st = make_scale(s_try, sigma);
          w_mag2 = dot(w, w);
        }
      }
    }

    // Reference orbit: Z_m = Z_hi + Z_lo
    let ref_ds = orbit[min(m, orbit_last)];
    var Z_hi = ref_ds.xy;
    var Z_lo = ref_ds.zw;
    let Z_mag2 = dot(Z_hi, Z_hi);

    // Fast path (f32): bailout check, no-rebase guard, BLA skip, PT step
    // Covers ~99.9% of iterations in both normal and deep extended modes.
    if (Z_mag2 > 1.0e-16 && m < orbit_last && !s_near_f32_max(st.s)) {
      var z = Z_hi + Z_lo;
      if (!st.underflow) {
        z = Z_hi + (Z_lo + st.f32_val * w);
      }
      z_mag2 = dot(z, z);
      if (z_mag2 > u.square_radius) {
        z_esc = z;
        break;
      }
      var fast_no_rebase = z_mag2 > 1.0e-16 && z_mag2 < 1.0e30;
      var delta_mag2_f = 0.0;
      if (!st.underflow && !s_sq_below_fast_gate(st.s)) {
        delta_mag2_f = (st.f32_val * st.f32_val) * w_mag2;
        fast_no_rebase = z_mag2 > 1.0e-20 && z_mag2 < 1.0e30 && z_mag2 >= delta_mag2_f;
      }
      if (fast_no_rebase) {
__BLA_TRY__
        // PT step (f32): w <- 2·Z·w + s·w² + (σ/s)·dc (skip s·w² when s underflows f32)
        let zw = cmul_ds(Z_hi, Z_lo, w);
        var w_next = 2.0 * zw + st.sigma_over_s * dc;
        if (!st.underflow) {
          let ww = vec2f(w.x * w.x - w.y * w.y, 2.0 * w.x * w.y);
          w_next += st.f32_val * ww;
        }
        if (w_next.x != w_next.x || w_next.y != w_next.y) {
          z_mag2 = max(delta_mag2_f, u.square_radius * 4.0);
          z_esc = w;
          break;
        }
        if (w_next.x == 0.0 && w_next.y == 0.0 && st.underflow && st.sigma_over_s == 0.0) {
          st = init_scale(sigma);
          w = dc;
        } else {
          w = w_next;
        }
        __COLOR_ON_STEP__
        n += 1u;
        m += 1u;
        continue;
      }
    }

    // Slow path (float): exact extended-range evaluation
__TINYZ_LOAD__
    let delta_re: float = mul_f(st.s, w.x);
    let delta_im: float = mul_f(st.s, w.y);
    let delta_mag2: float = s_mag2(delta_re, delta_im);

    let sw = vec2f(to_f32(delta_re), to_f32(delta_im));
__TINYZ_ZFULL__
    let z_mag2_s: float = s_mag2(z_re, z_im);
    z_mag2 = dot(z, z);
    let zf = to_f32(z_mag2_s);
    let z_mag2_bad = !(z_mag2 == z_mag2) || (z_mag2 == 0.0 && !s_is_zero(z_mag2_s));
    z_mag2 = select(z_mag2, zf, z_mag2_bad && zf > 0.0);
    z_esc = z;

    if (s_lt(from_f32(bailout_r2), delta_mag2) && (!(z_mag2 == z_mag2) || z_mag2 > 1e30)) {
      z_mag2 = max(to_f32(delta_mag2), u.square_radius * 4.0);
      z_esc = w;
      break;
    }

    // Rebasing (Zhuoran): |Z_m + δ|² < |δ|² or orbit end -> δ <- Z_m + δ, m <- 0
    // Also rebase when reference Z is exact 0 so the step restarts at Z_1.
    // Black-diamond keep_w avoids zeroing a live w.
    var resume_at_z1 = false;
    let z_zero = Z_hi.x == 0.0 && Z_hi.y == 0.0 && Z_lo.x == 0.0 && Z_lo.y == 0.0;
    let want_rebase = (m + 1u >= u.orbit_len) || s_lt(z_mag2_s, delta_mag2) || (z_zero && w_live);
    if (want_rebase) {
__WINNER_ON_REBASE__
      let z_norm: float = s_sqrt(z_mag2_s);
      let z_norm_zero = s_is_zero(z_norm);
      let keep_w = z_norm_zero && w_live && (st.f32_val == 0.0 || st.underflow);
      var next_s: float = st.s;
      if (z_norm_zero && !keep_w) {
        next_s = sigma;
        w = vec2f(0.0);
      } else if (!z_norm_zero) {
        next_s = s_max(z_norm, sigma);
        w = vec2f(to_f32(div(z_re, next_s)), to_f32(div(z_im, next_s)));
      }
      st = make_scale(next_s, sigma);
      Z_hi = vec2f(0.0);
      Z_lo = vec2f(0.0);
__TINYZ_CLEAR_Z__
      resume_at_z1 = true;
    }

    // Escape check (float): catch bailout when f32 z flushed to 0
    if (z_mag2 > u.square_radius || s_lt(from_f32(u.square_radius), z_mag2_s)) {
      if (!(z_mag2 > u.square_radius)) {
        let zf2 = to_f32(z_mag2_s);
        z_mag2 = select(u.square_radius * 4.0, zf2, zf2 == zf2 && zf2 > 0.0);
      }
      break;
    }

    // PT step (float): full extended-range step near critical points / post-rebase
    let need_exact_step = resume_at_z1 || st.underflow || Z_mag2 < 1.0e-16;
    if (need_exact_step) {
      let dc_re: float = mul_f(sigma, dc.x);
      let dc_im: float = mul_f(sigma, dc.y);
      let bd = resume_at_z1 && s_is_zero(z_re) && s_is_zero(z_im) && w_live;
      let use_z = resume_at_z1 && !bd;
      var U_re: float = delta_re;
      var U_im: float = delta_im;
      if (use_z) {
        U_re = z_re;
        U_im = z_im;
      }
      var Zw_re: float = from_f32(0.0);
      var Zw_im: float = from_f32(0.0);
      if (!resume_at_z1) {
__TINYZ_ZW__
      }
      let U2_re: float = sub(mul(U_re, U_re), mul(U_im, U_im));
      let U2_im: float = mul_f(mul(U_re, U_im), 2.0);
      let next_re: float = add(add(mul_f(Zw_re, 2.0), U2_re), dc_re);
      let next_im: float = add(add(mul_f(Zw_im, 2.0), U2_im), dc_im);
      let next_norm: float = s_sqrt(s_mag2(next_re, next_im));
      if (s_is_zero(next_norm)) {
        if (st.underflow) {
          st = init_scale(sigma);
          w = dc;
          n += 1u;
          m = select(m + 1u, 0u, resume_at_z1);
          continue;
        }
        z_mag2 = max(to_f32(delta_mag2), u.square_radius * 4.0);
        z_esc = w;
        break;
      }
      st = make_scale(s_max(next_norm, sigma), sigma);
      let w_next = vec2f(to_f32(div(next_re, st.s)), to_f32(div(next_im, st.s)));
      if (w_next.x == w_next.x && w_next.y == w_next.y) {
        w = w_next;
      }
      __COLOR_ON_STEP__
      n += 1u;
      m = select(m + 1u, 0u, resume_at_z1);
      continue;
    }

    // PT step (high-scale fallback): s > 2^35 without rebase
    let ratio: float = div(sigma, st.s);
    let zw = cmul_ds(Z_hi, Z_lo, w);
    let ww = cmul(w, w);
    let sw2_re: float = mul_f(st.s, ww.x);
    let sw2_im: float = mul_f(st.s, ww.y);
    let dc_re: float = mul_f(ratio, dc.x);
    let dc_im: float = mul_f(ratio, dc.y);
    let w_next = vec2f(
      to_f32(add(add(from_f32(2.0 * zw.x), sw2_re), dc_re)),
      to_f32(add(add(from_f32(2.0 * zw.y), sw2_im), dc_im)),
    );
    if (w_next.x != w_next.x || w_next.y != w_next.y) {
      z_mag2 = max(to_f32(delta_mag2), u.square_radius * 4.0);
      z_esc = w;
      break;
    }
    w = w_next;

    __COLOR_ON_STEP__
    n += 1u;
    m += 1u;
  }

  // Coloring & smooth escape: nu = n - log2(log2(|z|²)) + 4
  // Deep zoom can leave z_mag2=Inf; cap only overflow so finite fractional bands stay smooth.
  z_mag2 = min(z_mag2, 1e30);
  z_mag2 = select(u.square_radius * 4.0, z_mag2, z_mag2 == z_mag2);
  let nu = f32(n) - log2(log2(max(z_mag2, 1.0001))) + 4.0;
  let lognu = log(nu + 1.0) * 5.0;
  __COLOR_WRITE__
  } // !did_skip
  } // in canvas
  } // !did_reuse
  } // in_bounds

__WINNER_TAIL__
}
`;

/** Default reference Z: double-single Z_hi + Z_lo, no packed tiny-Z decode. */
const PLAIN_LOAD = /* wgsl */ `
    let w_live = w_mag2 > 0.0;
    var Z = Z_hi + Z_lo;
`;

const PLAIN_ZFULL = /* wgsl */ `
    var z = Z_hi + (Z_lo + sw);
    let z_re: float = add(add(from_f32(Z_hi.x), from_f32(Z_lo.x)), delta_re);
    let z_im: float = add(add(from_f32(Z_hi.y), from_f32(Z_lo.y)), delta_im);
`;

const PLAIN_CLEAR_Z = /* wgsl */ `
      Z = vec2f(0.0);
`;

const PLAIN_ZW = /* wgsl */ `
        Zw_re = sub(mul_f(delta_re, Z.x), mul_f(delta_im, Z.y));
        Zw_im = add(mul_f(delta_re, Z.y), mul_f(delta_im, Z.x));
`;

function assembleComputeBody(color, { bla = true, tinyz = false } = {}) {
  const stores = formatStoreHelpers(color.format);
  return COMPUTE_BODY
    .replaceAll('__TINYZ_LOAD__', tinyz ? TINYZ_LOAD : PLAIN_LOAD)
    .replaceAll('__TINYZ_ZFULL__', tinyz ? TINYZ_ZFULL : PLAIN_ZFULL)
    .replaceAll('__TINYZ_CLEAR_Z__', tinyz ? TINYZ_CLEAR_Z : PLAIN_CLEAR_Z)
    .replaceAll('__TINYZ_ZW__', tinyz ? TINYZ_ZW : PLAIN_ZW)
    .replaceAll('__BLA_INIT__', bla ? BLA_INIT : '')
    .replaceAll('__BLA_TRY__', bla ? BLA_TRY : '')
    .replaceAll('__COLOR_STATE__', color.stateInit || '')
    .replaceAll('__COLOR_ON_BLA__', color.onBla || '')
    .replaceAll('__COLOR_ON_STEP__', color.onStep || '')
    .replaceAll('__COLOR_WRITE__', color.writeResult || '')
    .replaceAll('__TEX_STORE_EMPTY__', stores.storeEmpty)
    .replaceAll('__TEX_STORE_COPY__', stores.storeCopy);
}

function buildComputeShader(arith, color, { ext = false, f16 = false, scout = false, bla = true, tinyz = false } = {}) {
  const enable = ext && f16 ? 'enable f16;\n' : '';
  const head = COMPUTE_HEAD.replaceAll('__BLA_BIND__', bla ? BLA_BIND : '');
  const blaFuncs = bla ? BLA_FUNCS : '';
  const body = assembleComputeBody(color, { bla, tinyz });
  const raw = enable + COMPUTE_PRELUDE + head + arith + SCALE_HELPERS + blaFuncs + body;
  return applyWinnerSnippets(raw, scout ? SCOUT_SNIPPETS : PROGRESSIVE_SNIPPETS);
}

/** One content quad per texture; VS forward-maps baked → display aim. */
const PRESENT_SHELL = /* wgsl */ `
struct PresentUniforms {
  time: f32,
  discard_empty: u32,
  content_scale: vec2f,       // canvas / padded-tex
  // CPU-baked clip = M·a + off (O(1); never upload absolute hx ~1e-38).
  map_mat: vec4f,             // (m00, m10, m01, m11)
  map_off: vec2f,
  _pad: vec2f,
};

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) tex_uv: vec2f, // padded-tex UV for content
  @location(1) win: vec2f,    // display clip xy ≈ [-1,1] (window / environment)
};

@group(0) @binding(0) var<uniform> u: PresentUniforms;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var tex_samp: sampler;

__COLORIZE__

/** Baked content clip a → display clip (CPU affine; identity when baked == display). */
fn forward_clip(a: vec2f) -> vec2f {
  return vec2f(
    u.map_mat.x * a.x + u.map_mat.z * a.y + u.map_off.x,
    u.map_mat.y * a.x + u.map_mat.w * a.y + u.map_off.y,
  );
}

@vertex
fn vs_quad(@builtin(vertex_index) vi: u32) -> VSOut {
  // Two triangles → content quad in baked UV [0,1]² (y down).
  var corners = array<vec2f, 6>(
    vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0),
    vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0),
  );
  let uv = corners[vi];
  let a = vec2f(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y);
  let clip = forward_clip(a);
  var out: VSOut;
  out.pos = vec4f(clip, 0.0, 1.0);
  out.tex_uv = uv * u.content_scale;
  out.win = clip;
  return out;
}

@fragment
fn fs_present(in: VSOut) -> @location(0) vec4f {
  // Content lives in [0, content_scale); padded texels past the canvas are 0.
  // Linear filter at the right/bottom content edge otherwise bleeds those zeros
  // → dark fringe on the prev_screen inset during zoom-out (looks like z-fight).
  let dims = vec2f(textureDimensions(tex));
  let half = 0.5 / dims;
  let uv = clamp(in.tex_uv, half, max(half, u.content_scale - half));
  let g = textureSampleLevel(tex, tex_samp, uv, 0.0);
  if (u.discard_empty != 0u && g.g < 0.5) {
    discard;
  }
  return colorize(g, in.win);
}
`;

function arithFor(opts) {
  const base = !opts.ext
    ? ARITH_F32
    : (opts.f16 ? buildArithF32eh() : buildArithF32ei());
  if (!opts.tinyz) return base;
  if (!opts.ext) return base + MAKE_FLOAT_F32;
  if (opts.f16) return base + MAKE_FLOAT_F32EH;
  return base + MAKE_FLOAT_F32EI;
}

/**
 * Build only the present shader for one coloring mode (used for lazy pipeline init).
 * @param {string} [coloringId]
 */
export function buildPresentShader(coloringId = DEFAULT_COLORING) {
  const color = resolveColoring(coloringId);
  return {
    id: color.id,
    format: color.format,
    n: color.n,
    bytesPerPixel: 8,
    present: PRESENT_SHELL.replace('__COLORIZE__', presentFor(color)),
  };
}

/**
 * Build a single compute WGSL variant on demand (avoids assembling unused variants).
 * @param {string} [coloringId]
 * @param {{ ext?: boolean, f16?: boolean, scout?: boolean, bla?: boolean, tinyz?: boolean }} [opts]
 */
export function buildComputeVariant(
  coloringId = DEFAULT_COLORING,
  { ext = false, f16 = false, scout = false, bla = true, tinyz = false } = {},
) {
  const color = resolveColoring(coloringId);
  const opts = { ext: !!ext, f16: !!(ext && f16), scout: !!scout, bla: !!bla, tinyz: !!(ext && tinyz) };
  return buildComputeShader(arithFor(opts), color, opts);
}

/**
 * Build compute (f32 + f32e) and present WGSL for one coloring mode.
 * Extended always includes f32ei; with f16 also builds f32eh for mid-deep σ.
 * `tinyz` splices tinyz.wgsl.js (packed |Z| < 2^-124). Off by default.
 * @param {string} [coloringId]
 * @param {{ f16?: boolean, tinyz?: boolean }} [opts]
 */
export function buildShaders(coloringId = DEFAULT_COLORING, { f16 = false, tinyz = false } = {}) {
  const pres = buildPresentShader(coloringId);
  const mk = (opts) => buildComputeVariant(coloringId, { ...opts, tinyz });
  return {
    id: pres.id,
    format: pres.format,
    n: pres.n,
    bytesPerPixel: 8,
    f16: !!f16,
    compute: mk({ ext: false, bla: true }),
    computeExt: mk({ ext: true, f16: false, bla: true }),
    computeExtF16: f16 ? mk({ ext: true, f16: true, bla: true }) : null,
    // PT-only variants omit BLA lookups/bindings to minimize register pressure.
    computePt: mk({ ext: false, bla: false }),
    computePtExt: mk({ ext: true, f16: false, bla: false }),
    computePtExtF16: f16 ? mk({ ext: true, f16: true, bla: false }) : null,
    // Scout pipelines include winner atomics (absent from progressive WGSL).
    computeScout: mk({ ext: false, scout: true, bla: true }),
    computeScoutExt: mk({ ext: true, f16: false, scout: true, bla: true }),
    computeScoutExtF16: f16 ? mk({ ext: true, f16: true, scout: true, bla: true }) : null,
    computeScoutPt: mk({ ext: false, scout: true, bla: false }),
    computeScoutPtExt: mk({ ext: true, f16: false, scout: true, bla: false }),
    computeScoutPtExtF16: f16 ? mk({ ext: true, f16: true, scout: true, bla: false }) : null,
    present: pres.present,
  };
}

/**
 * Lazily built f32ei + tiny-Z compute shaders (used automatically at scale ≤ 1e-151
 * or when ?tinyz forces tiny-Z packing). Only f32ei variants are needed.
 */
export function buildTinyZExtShaders(coloringId = DEFAULT_COLORING) {
  const color = resolveColoring(coloringId);
  const mk = (opts) => buildComputeVariant(coloringId, { ...opts, ext: true, f16: false, tinyz: true });
  return {
    id: color.id,
    computeExt: mk({ bla: true }),
    computePtExt: mk({ bla: false }),
    computeScoutExt: mk({ scout: true, bla: true }),
    computeScoutPtExt: mk({ scout: true, bla: false }),
  };
}
