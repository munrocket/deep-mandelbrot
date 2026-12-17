import { buildArithF32eh } from './f32eh.wgsl.js';
import { buildArithF32ei } from './f32ei.wgsl.js';
import {
  resolveColoring,
  formatStoreHelpers,
  presentFor,
  DEFAULT_COLORING,
} from './color.wgsl.js';
import {
  applyWinnerSnippets,
  PROGRESSIVE_SNIPPETS,
  SCOUT_SNIPPETS,
} from './scouts.wgsl.js';

/**
 * WGSL: Mandelbrot deep zoom via perturbation theory + BLA skips.
 *
 * Deltas use a running scale s: W = s·w, c = σ·ĉ.
 * Renormalize when |w| grows so deep zooms can escape before f32 overflow.
 * BLA A,B are scale-invariant; radius uses |W| = s|w|.
 *
 * Two compute variants share one body (SCALAR → f32 | f32e):
 *   COMPUTE_SHADER      — f32 scales (σ ≥ ~1e-18)
 *   COMPUTE_SHADER_EXT  — f32e mantissa+exp (deeper; needed once s² underflows)
 *
 * Coloring is assembled from color.wgsl.js (only the active mode is compiled).
 * G-buffer: rgba16float (data0, exit, data1?, data2?); exit is always .g.
 *
 * Progressive 16→4→1: one full-grid dispatch per stride; every 4th texel
 * copies from the coarser pass (1/16 reuse), others recalculate.
 * With skip_interior, a 3×3 eroded coarse mask fills safe interiors without PT.
 * With reuse_escaped, exteriors copy from last_frame (iters-only refine).
 * Present: one or two content quads; VS forward-maps baked → display aim.
 */

/**
 * Below this σ, use f32e (mantissa+exp) for scales / BLA radius.
 * f32 s² underflows near ~1e-19, which makes every BLA skip look valid
 * (vacuous BLA accepts / black-diamond PT).
 * Gate at 5e-18 (not 1e-18): views with |hx|≳1e-18 still use max(hx,hy) as σ
 * and need headroom before s² approaches the f32 normal floor (~1e-38).
 */
export const EXTENDED_SCALE_THRESHOLD = 5e-18;

/**
 * At/below this σ, prefer f32ei (i32 exp) over f32eh (f16 exp) even when
 * shader-f16 is available. Soft PT intermediates stress f16 exp earlier than
 * the ±2048 exact-int cliff; switch at 1e-151 for headroom.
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
  pixel_scale_exp: f32,// 0 in f32 mode; base-2 exp (narrowed to f16/u32 in f32e)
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

// Double-single orbit: xy = hi, zw = lo (Z ≈ hi + lo, ~48 bits in 2 Z w).
@group(2) @binding(0) var<storage, read> orbit: array<vec4f>;
__BLA_BIND__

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
`;

const BLA_BIND = /* wgsl */ `
// BLA buffer: u32 L, M, minLevel, entryCount; u32 offsets[64]; f32 entries[N*8]
// Entry layout (8 words): Ax, Ay, Bx, By, r2_f32, l_u32, r2_m_f32, r2_e_i32
@group(2) @binding(1) var<storage, read> bla_raw: array<u32>;

const BLA_HEADER_U32: u32 = 68u; // 4 + 64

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
fn lookup_bla(m: u32, w2_s: SCALAR, rem: u32, L: u32, M: u32, min_l: i32) -> BlaHit {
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
    let idx = m >> lv;
    let off = bla_raw[4u + lv];
    let base = BLA_HEADER_U32 + (off + idx) * 8u;
    let l = bla_raw[base + 5u];
    if (l > 0u && l <= rem) {
      let r2 = bla_f32(base + 4u);
      let r2_m = bla_f32(base + 6u);
      let r2_e = bitcast<i32>(bla_raw[base + 7u]);
      if (bla_lt_r2(w2_s, r2, r2_m, r2_e)) {
        hit.ax = bla_f32(base);
        hit.ay = bla_f32(base + 1u);
        hit.bx = bla_f32(base + 2u);
        hit.by = bla_f32(base + 3u);
        hit.l = l;
        hit.ok = 1u;
        return hit;
      }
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
`;

const BLA_TRY = /* wgsl */ `
      if (bla_M > 0u && m > 0u && z2 > 1.0e-8 && i32(countTrailingZeros(m)) >= bla_min_l) {
        let rem = steps - n;
        let s2: SCALAR = mul(s, s);
        let w2_s: SCALAR = mul_f(s2, w2f);
        // Early-out above any packed R (ε=2^-24 → R ≪ 1e-2 → r2=1e-4 = 0.8192 * 2^-13).
        if (bla_lt_r2(w2_s, 1.0e-4, 0.8192, -13)) {
          let b = lookup_bla(m, w2_s, rem, bla_L, bla_M, bla_min_l);
          if (b.ok != 0u) {
            let A = vec2f(b.ax, b.ay);
            let B = vec2f(b.bx, b.by);
            let aw = cmul(A, W);
            var nzx: f32;
            var nzy: f32;
            if (ratio_f != 0.0) {
              let bc = cmul(B, pixel_delta * ratio_f);
              nzx = aw.x + bc.x;
              nzy = aw.y + bc.y;
            } else {
              let ratio_s: SCALAR = div(sigma, s);
              let cx: SCALAR = mul_f(ratio_s, pixel_delta.x);
              let cy: SCALAR = mul_f(ratio_s, pixel_delta.y);
              let bcx: SCALAR = sub(mul_f(cx, B.x), mul_f(cy, B.y));
              let bcy: SCALAR = add(mul_f(cx, B.y), mul_f(cy, B.x));
              nzx = to_f32(add(from_f32(aw.x), bcx));
              nzy = to_f32(add(from_f32(aw.y), bcy));
            }
            if (nzx == nzx && nzy == nzy && abs(nzx) < 1e30 && abs(nzy) < 1e30) {
              uu = nzx;
              vv = nzy;
              n += b.l;
              m += b.l;
              __COLOR_ON_BLA__
              continue;
            }
          }
        }
      }
`;

/** f32 scale helpers — same roles as f32e add/sub/mul, identity conversions. */
const ARITH_F32 = /* wgsl */ `
fn add(a: f32, b: f32) -> f32 { return a + b; }
fn sub(a: f32, b: f32) -> f32 { return a - b; }
fn mul(a: f32, b: f32) -> f32 { return a * b; }
fn div(a: f32, b: f32) -> f32 { return a / b; }
fn mul_f(a: f32, b: f32) -> f32 { return a * b; }
fn scale_pow2(a: f32, k: i32) -> f32 { return ldexp(a, k); }
fn from_f32(x: f32) -> f32 { return x; }
fn to_f32(a: f32) -> f32 { return a; }
fn smax(a: f32, b: f32) -> f32 { return max(a, b); }
fn soft_lt_s(a: f32, b: f32) -> bool { return a < b; }
fn mag2_e(x: f32, y: f32) -> f32 { return x * x + y * y; }
fn sqrt_e(a: f32) -> f32 { return sqrt(max(a, 0.0)); }
fn soft_underflow(s: f32) -> bool { return s == 0.0; }
fn s_hi_exp(s: f32) -> bool { return s > 3.4e10; }
fn s_sq_tiny(s: f32) -> bool { return s < 8.881784e-16; }
fn s_is_zero(a: f32) -> bool { return a == 0.0; }
fn bla_lt_r2(w2_s: f32, r2: f32, _r2_m: f32, _r2_e: i32) -> bool {
  return r2 > 0.0 && w2_s < r2;
}

fn load_sigma() -> f32 {
  return max(u.pixel_scale, 1e-45);
}
`;

/**
 * Shared perturbation kernel. SCALAR is replaced with f32 or f32e.
 * Running scale s / σ use SCALAR; delta w is f32; orbit Z is double-single.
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

  // 4× finer than prev: pass texel (4i,4j) == prev (i,j) → 1/16 copy.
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
  // Solid-guess: if 3×3 coarse neighborhood is interior, skip PT/BLA.
  // OOB / past-canvas neighbors count as not-interior (padding exit=0).
  var did_skip = false;
  if ((u.flags & 3u) == 3u) { // reuse_prev | skip_interior
    let px = i32(gx >> 2u);
    let py = i32(gy >> 2u);
    let dims = vec2i(textureDimensions(prev_tex, 0));
    let prev_stride = stride * 4u;
    var all_in = true;
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let nx = px + dx;
        let ny = py + dy;
        if (nx < 0 || ny < 0 || nx >= dims.x || ny >= dims.y) {
          all_in = false;
        } else {
          let nsx = f32(u32(nx) * prev_stride) + 0.5;
          let nsy = f32(u32(ny) * prev_stride) + 0.5;
          if (nsx > f32(cw) || nsy > f32(ch)) {
            all_in = false;
          } else {
            let t = textureLoad(prev_tex, vec2i(nx, ny), 0);
            all_in = all_in && (t.g < 0.5);
          }
        }
      }
    }
    if (all_in) {
      __TEX_STORE_EMPTY__
      did_skip = true;
      did_reuse = true;
    }
  }
  if (!did_skip) {
  let sigma: SCALAR = load_sigma();
  let ax = 2.0 * sx / f32(cw) - 1.0;
  let ay = 1.0 - 2.0 * sy / f32(ch);
  let zmap = u.size * vec2f(ax, ay);
  let pixel_delta = u.center + vec2f(
    zmap.x * u.rotor.y - zmap.y * u.rotor.x,
    dot(zmap, u.rotor),
  );

  // Running scale: W = s · w, c = σ · pixel_delta.
  // Cache f32 s_f, soft, ratio_f = to_f32(σ/s) — only recompute when s changes.
  var s: SCALAR = sigma;
  var s_f: f32 = to_f32(s);
  var soft: bool = soft_underflow(s);
  var ratio_f: f32 = 1.0;
  var uu = pixel_delta.x;
  var vv = pixel_delta.y;
  var zz = 0.0;
  var m = 0u;
  let steps = u.imax;
  let orbit_last = u.orbit_len - 1u;
  var z_esc = vec2f(0.0, 0.0);
  // Bailout as R² — compare |W|² without sqrt.
  let esc2 = max(u.square_radius, 16.0);
__BLA_INIT__
  __COLOR_STATE__

  loop {
    if (n >= steps) {
      break;
    }

    var w2f = uu * uu + vv * vv;
    // Lazy exact power-of-2 renorm when |w| > 2^20 (1,048,576) or |w| < 2^-20.
    // Runs before overflow break so large finite |w| (e.g. after a big BLA jump
    // where uu^2 overflows f32 while s*|w| is tiny) is absorbed into s.
    if (w2f > 1.0995116e12) {
      let wm = max(abs(uu), abs(vv));
      if (!(wm == wm) || wm > 1e38) {
        zz = max(to_f32(mul_f(mul(s, s), w2f)), u.square_radius * 4.0);
        z_esc = vec2f(uu, vv);
        break;
      }
      let rf = frexp(wm);
      let k = rf.exp;
      let inv = ldexp(1.0, -k);
      uu = uu * inv;
      vv = vv * inv;
      s = scale_pow2(s, k);
      s_f = to_f32(s);
      soft = soft_underflow(s);
      ratio_f = to_f32(div(sigma, s));
      w2f = uu * uu + vv * vv;
    } else if (!(w2f == w2f)) {
      zz = u.square_radius * 4.0;
      z_esc = vec2f(uu, vv);
      break;
    } else if (w2f < 9.094947e-13 && (uu != 0.0 || vv != 0.0)) {
      let wm = max(abs(uu), abs(vv));
      let rf = frexp(wm);
      let k = rf.exp;
      let s_try: SCALAR = scale_pow2(s, k);
      if (!soft_lt_s(s_try, sigma)) {
        let inv = ldexp(1.0, -k);
        uu = uu * inv;
        vv = vv * inv;
        s = s_try;
        s_f = to_f32(s);
        soft = soft_underflow(s);
        ratio_f = to_f32(div(sigma, s));
        w2f = uu * uu + vv * vv;
      }
    }

    let Od = orbit_ds(m);
    var Zhi = vec2f(Od.x, Od.y);
    var Zlo = vec2f(Od.z, Od.w);
    let W = vec2f(uu, vv);
    let z2 = dot(Zhi, Zhi);

    // Pure-f32 fast path (covers ~99.9% of iterations in both normal and deep soft modes).
    // When soft, s_f == 0 so sw == 0, z_full == Zhi + Zlo, and s_f * ww == 0 (< 2^-86).
    if (z2 > 1.0e-16 && m < orbit_last && !s_hi_exp(s)) {
      let sw = s_f * W;
      let z_full = Zhi + (Zlo + sw);
      zz = dot(z_full, z_full);
      if (zz > u.square_radius) {
        z_esc = z_full;
        break;
      }
      let s_tiny = s_sq_tiny(s);
      let w2_full = (s_f * s_f) * w2f;
      let fast_no_rebase = select(
        zz > 1.0e-20 && zz < 1.0e30 && zz >= w2_full,
        zz > 1.0e-16 && zz < 1.0e30,
        s_tiny,
      );
      if (fast_no_rebase) {
__BLA_TRY__
        let zw = cmul_ds(Zhi, Zlo, W);
        let ww = cmul(W, W);
        let nuu = 2.0 * zw.x + s_f * ww.x + ratio_f * pixel_delta.x;
        let nvv = 2.0 * zw.y + s_f * ww.y + ratio_f * pixel_delta.y;
        if (nuu != nuu || nvv != nvv) {
          zz = max(w2_full, u.square_radius * 4.0);
          z_esc = W;
          break;
        }
        if (nuu == 0.0 && nvv == 0.0 && soft && ratio_f == 0.0) {
          s = sigma;
          s_f = to_f32(s);
          soft = soft_underflow(s);
          ratio_f = 1.0;
          uu = pixel_delta.x;
          vv = pixel_delta.y;
        } else {
          uu = nuu;
          vv = nvv;
        }
        __COLOR_ON_STEP__
        n += 1u;
        m += 1u;
        continue;
      }
    }

    // Slow/exact SCALAR fallback: rebase, orbit end, tiny |Z|, high s, or near-zero cancellation.
    let w_live = w2f > 0.0;
    var Z = Zhi + Zlo;
    let Wx: SCALAR = mul_f(s, uu);
    let Wy: SCALAR = mul_f(s, vv);
    let W2: SCALAR = mag2_e(Wx, Wy);

    let sw = vec2f(to_f32(Wx), to_f32(Wy));
    var z_full = Zhi + (Zlo + sw);
    let zx_s: SCALAR = add(add(from_f32(Zhi.x), from_f32(Zlo.x)), Wx);
    let zy_s: SCALAR = add(add(from_f32(Zhi.y), from_f32(Zlo.y)), Wy);
    let z2_soft: SCALAR = mag2_e(zx_s, zy_s);
    zz = dot(z_full, z_full);
    let zf = to_f32(z2_soft);
    let zz_bad = !(zz == zz) || (zz == 0.0 && !s_is_zero(z2_soft));
    zz = select(zz, zf, zz_bad && zf > 0.0);
    z_esc = z_full;

    if (soft_lt_s(from_f32(esc2), W2) && (!(zz == zz) || zz > 1e30)) {
      zz = max(to_f32(W2), u.square_radius * 4.0);
      z_esc = W;
      break;
    }

    // Zhuoran/mathr rebase: |Z+W|² ≤ |W|² (SCALAR so soft s still rebases; also rebase
    // when Z flushed to 0 in f32 so |Z+W|==|W| resets m=0 instead of stepping past Z≈0).
    // Black-diamond keep_w avoids zeroing a live w.
    var resume_at_z1 = false;
    let z_zero = Zhi.x == 0.0 && Zhi.y == 0.0 && Zlo.x == 0.0 && Zlo.y == 0.0;
    let want_rebase = (m + 1u >= u.orbit_len) || soft_lt_s(z2_soft, W2) || (z_zero && w_live);
    if (want_rebase) {
__WINNER_ON_REBASE__
      let zl_s: SCALAR = sqrt_e(z2_soft);
      let zl_zero = s_is_zero(zl_s);
      let keep_w = zl_zero && w_live && (s_f == 0.0 || soft);
      if (zl_zero && !keep_w) {
        s = sigma;
        uu = 0.0;
        vv = 0.0;
      } else if (!zl_zero) {
        s = smax(zl_s, sigma);
        uu = to_f32(div(zx_s, s));
        vv = to_f32(div(zy_s, s));
      }
      s_f = to_f32(s);
      soft = soft_underflow(s);
      ratio_f = to_f32(div(sigma, s));
      Zhi = vec2f(0.0);
      Zlo = vec2f(0.0);
      Z = vec2f(0.0);
      resume_at_z1 = true;
    }

    // f32 zz can miss escape while s is soft (to_f32(W) flushed); trust SCALAR |Z+W|.
    if (zz > u.square_radius || soft_lt_s(from_f32(u.square_radius), z2_soft)) {
      if (!(zz > u.square_radius)) {
        let zf2 = to_f32(z2_soft);
        zz = select(u.square_radius * 4.0, zf2, zf2 == zf2 && zf2 > 0.0);
      }
      break;
    }

    // Tiny-|Z| / post-rebase / soft-s: full SCALAR PT step, then rescale.
    let tiny_z = resume_at_z1 || soft || z2 < 1.0e-16;
    if (tiny_z) {
      let cx: SCALAR = mul_f(sigma, pixel_delta.x);
      let cy: SCALAR = mul_f(sigma, pixel_delta.y);
      let bd = resume_at_z1 && s_is_zero(zx_s) && s_is_zero(zy_s) && w_live;
      let use_zx = resume_at_z1 && !bd;
      var Ux: SCALAR = Wx;
      var Uy: SCALAR = Wy;
      if (use_zx) {
        Ux = zx_s;
        Uy = zy_s;
      }
      var Zw_x: SCALAR = from_f32(0.0);
      var Zw_y: SCALAR = from_f32(0.0);
      if (!resume_at_z1) {
        Zw_x = sub(mul_f(Wx, Z.x), mul_f(Wy, Z.y));
        Zw_y = add(mul_f(Wx, Z.y), mul_f(Wy, Z.x));
      }
      let U2x: SCALAR = sub(mul(Ux, Ux), mul(Uy, Uy));
      let U2y: SCALAR = mul_f(mul(Ux, Uy), 2.0);
      let nx: SCALAR = add(add(mul_f(Zw_x, 2.0), U2x), cx);
      let ny: SCALAR = add(add(mul_f(Zw_y, 2.0), U2y), cy);
      let n2: SCALAR = mag2_e(nx, ny);
      let nm: SCALAR = sqrt_e(n2);
      if (s_is_zero(nm)) {
        if (soft) {
          s = sigma;
          s_f = to_f32(s);
          soft = soft_underflow(s);
          ratio_f = 1.0;
          uu = pixel_delta.x;
          vv = pixel_delta.y;
          n += 1u;
          m = select(m + 1u, 0u, resume_at_z1);
          continue;
        }
        zz = max(to_f32(W2), u.square_radius * 4.0);
        z_esc = vec2f(uu, vv);
        break;
      }
      s = smax(nm, sigma);
      s_f = to_f32(s);
      soft = soft_underflow(s);
      ratio_f = to_f32(div(sigma, s));
      let wu_f = to_f32(div(nx, s));
      let wv_f = to_f32(div(ny, s));
      if (wu_f == wu_f && wv_f == wv_f) {
        uu = wu_f;
        vv = wv_f;
      }
      __COLOR_ON_STEP__
      n += 1u;
      m = select(m + 1u, 0u, resume_at_z1);
      continue;
    }

    // Fallback SCALAR step (e.g. s_hi_exp or tiny zz without rebase).
    let ratio: SCALAR = div(sigma, s);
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
      zz = max(to_f32(W2), u.square_radius * 4.0);
      z_esc = Wcur;
      break;
    }
    uu = nuu;
    vv = nvv;

    __COLOR_ON_STEP__
    n += 1u;
    m += 1u;
  }

  // Deep zoom can leave zz=Inf; that makes log/log → NaN and kills smooth bands.
  // Cap only overflow — keep real |z|² when finite so the fractional iter stays smooth.
  zz = min(zz, 1e30);
  zz = select(u.square_radius * 4.0, zz, zz == zz);
  let nu = f32(n) - log2(log2(max(zz, 1.0001))) + 4.0;
  let lognu = log(nu + 1.0) * 5.0;
  // Mode-specific gbuffer write (was: deferred normal from z_esc).
  __COLOR_WRITE__
  } // !did_skip
  } // in canvas
  } // !did_reuse
  } // in_bounds

__WINNER_TAIL__
}
`;

function assembleComputeBody(color, { bla = true } = {}) {
  const stores = formatStoreHelpers(color.format);
  return COMPUTE_BODY
    .replaceAll('__BLA_INIT__', bla ? BLA_INIT : '')
    .replaceAll('__BLA_TRY__', bla ? BLA_TRY : '')
    .replaceAll('__COLOR_STATE__', color.stateInit || '')
    .replaceAll('__COLOR_ON_BLA__', color.onBla || '')
    .replaceAll('__COLOR_ON_STEP__', color.onStep || '')
    .replaceAll('__COLOR_WRITE__', color.writeResult || '')
    .replaceAll('__TEX_STORE_EMPTY__', stores.storeEmpty)
    .replaceAll('__TEX_STORE_COPY__', stores.storeCopy);
}

function buildComputeShader(arith, color, { ext = false, f16 = false, scout = false, bla = true } = {}) {
  const scalar = ext ? 'f32e' : 'f32';
  const enable = ext && f16 ? 'enable f16;\n' : '';
  const head = COMPUTE_HEAD.replaceAll('__BLA_BIND__', bla ? BLA_BIND : '');
  const blaFuncs = bla ? BLA_FUNCS.replaceAll('SCALAR', scalar) : '';
  const body = assembleComputeBody(color, { bla }).replaceAll('SCALAR', scalar);
  const raw = enable + COMPUTE_PRELUDE + head + arith + blaFuncs + body;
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

/**
 * Build compute (f32 + f32e) and present WGSL for one coloring mode.
 * Extended always includes f32ei; with f16 also builds f32eh for mid-deep σ.
 * @param {string} [coloringId]
 * @param {{ f16?: boolean }} [opts]
 */
export function buildShaders(coloringId = DEFAULT_COLORING, { f16 = false } = {}) {
  const color = resolveColoring(coloringId);
  const mk = (opts) => buildComputeShader(
    opts.ext ? (opts.f16 ? buildArithF32eh() : buildArithF32ei()) : ARITH_F32,
    color,
    opts,
  );
  return {
    id: color.id,
    format: color.format,
    n: color.n,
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
    present: PRESENT_SHELL.replace('__COLORIZE__', presentFor(color)),
  };
}

const _default = buildShaders(DEFAULT_COLORING, { f16: true });
export const COMPUTE_SHADER = _default.compute;
export const COMPUTE_SHADER_EXT = _default.computeExt;
export const PRESENT_SHADER = _default.present;
