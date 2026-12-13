import { ARITH_F32E } from './f32e.wgsl.js';
import {
  resolveColoring,
  formatStoreHelpers,
  presentFor,
  DEFAULT_COLORING,
} from './color.wgsl.js';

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

/** Must match `@workgroup_size` in COMPUTE_SHADER / COMPUTE_SHADER_EXT. */
export const WORKGROUP_X = 8;
export const WORKGROUP_Y = 8;

/**
 * When shader-f16 is available: enable it and round gbuffer payloads through
 * f16 (matches rgba16float storage). textureStore still takes vec4f on current
 * Tint — vec4h store overloads are not accepted for rgba16float yet.
 */
const COMPUTE_F16_PRELUDE = /* wgsl */ `enable f16;

fn gstore(v: vec4f) -> vec4f {
  return vec4f(vec4h(v));
}

`;

const COMPUTE_F32_PRELUDE = /* wgsl */ `
fn gstore(v: vec4f) -> vec4f {
  return v;
}

`;

const COMPUTE_HEAD = /* wgsl */ `
struct ComputeUniforms {
  rotor: vec2f,
  center: vec2f,       // offset / σ
  size: vec2f,         // (hx,hy) / σ
  imax: u32,
  orbit_len: u32,
  square_radius: f32,
  width: u32,          // pass width
  height: u32,         // pass height
  bla_enabled: u32,
  pixel_scale: f32,    // σ as f32, or f32e mantissa
  pixel_scale_exp: i32,// 0 in f32 mode; base-2 exp in f32e mode
  track_winner: u32,   // 1 → contribute to winner atomic reduction
  stride: u32,         // screen pixels per pass texel (8/4/2/1); scout uses 1
  canvas_w: u32,       // real canvas width (clip ±1 spans this, not padded tex)
  canvas_h: u32,       // real canvas height
  reuse_prev: u32,     // 1 → every-4th texel copies from prev_tex (1/16)
  skip_interior: u32,  // 1 → 3×3 eroded coarse mask skips safe interiors
  reuse_escaped: u32,  // 1 → copy exterior from last_frame (iters-only refine)
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

// Scout / feedback: race-free packed winner (8 bytes).
// packed = (iter << WIN_ITER_SHIFT) | (pixel_index & WIN_INDEX_MASK)
// so a single atomicMax cannot pair a high iter with a stale index.
struct Winner {
  packed: atomic<u32>,
  _pad: u32,
};

const WIN_ITER_SHIFT: u32 = 16u;       // 16-bit iter → max 65535 (scout cap)
const WIN_INDEX_MASK: u32 = 0xFFFFu;   // 16-bit index → max 65535

@group(0) @binding(0) var<uniform> u: ComputeUniforms;
// Double-single orbit: xy = hi, zw = lo (Z ≈ hi + lo, ~48 bits in 2 Z w).
@group(0) @binding(1) var<storage, read> orbit: array<vec4f>;
@group(0) @binding(2) var gbuffer: texture_storage_2d<rgba16float, write>;
// BLA buffer: u32 L, M, minLevel, entryCount; u32 offsets[64]; f32 entries[N*8]
@group(0) @binding(3) var<storage, read> bla_raw: array<u32>;
@group(0) @binding(4) var<storage, read_write> winner: Winner;
// Previous coarser pass (or 1×1 dummy). Sampled when reuse_prev != 0.
@group(0) @binding(5) var prev_tex: texture_2d<f32>;
// Prior full-res frame. Sampled when reuse_escaped != 0 (iters bump).
@group(0) @binding(6) var last_frame: texture_2d<f32>;

const BLA_HEADER_U32: u32 = 68u; // 4 + 64
// Cap BLA applications (between unlimited and strict 1024) for deep high-iter views.
const BLA_MAX_STEPS: u32 = 1024u;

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
// |s·w| < R  ⟺  s²|w|² < R² (no sqrt). r2==0 must reject.
// Vacuous accept: if even |w|=1e6 cannot fail the radius test (deep soft s),
// every skip looks valid — reject (same failure mode as f32 s² flush).
// Caller passes s2 = s·s (computed once per attempt).
fn bla_w_ok_s2(s2: SCALAR, w2: f32, r2: f32) -> bool {
  if (!(r2 > 0.0) || s_is_zero(s2)) {
    return false;
  }
  // |w| is renorm-capped near 1e6 → |w|² ≤ 1e12.
  let max_lhs: SCALAR = mul_f(s2, 1e12);
  if (!soft_lt_s(from_f32(r2), max_lhs)) {
    return false;
  }
  let lhs: SCALAR = mul_f(s2, w2);
  return soft_lt_s(lhs, from_f32(r2));
}

fn lookup_bla(m: u32, w_hat: vec2f, s2: SCALAR) -> BlaHit {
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

  let w2 = dot(w_hat, w_hat);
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
    // Load r2,l first — A/B only on accept.
    let r2 = bla_f32(base + 4u);
    let l = bla_raw[base + 5u];
    if (l > 0u && bla_w_ok_s2(s2, w2, r2)) {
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
  let gy = gid.y;
  let in_bounds = gid.x < u.width && gy < u.height;
  var did_reuse = false;

  if (in_bounds) {
  let coord = vec2i(i32(gid.x), i32(gy));
  // Screen pixel for pass_SxS texel (i,j) is (i*S, j*S). Clip ±1 spans the
  // canvas (not padded tex) so the aim center stays at the canvas center.
  // Scout uses stride=1 with canvas_w=width (scout grid = full view).
  let stride = max(u.stride, 1u);
  let cw = max(u.canvas_w, 1u);
  let ch = max(u.canvas_h, 1u);

  // 4× finer than prev: pass texel (4i,4j) == prev (i,j) → 1/16 copy.
  if (u.reuse_prev != 0u && (gid.x & 3u) == 0u && (gy & 3u) == 0u) {
    let prev = textureLoad(prev_tex, vec2i(i32(gid.x >> 2u), i32(gy >> 2u)), 0);
    __TEX_STORE_COPY__
    did_reuse = true;
  }

  // Iters-only refine: exterior (g≥0.5 exit) is invariant when only imax grows.
  if (!did_reuse && u.reuse_escaped != 0u) {
    let lx = i32(gid.x * stride);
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
  let sx = f32(gid.x * stride) + 0.5;
  let sy = f32(gy * stride) + 0.5;
  // Padding past the canvas: leave empty so present never samples junk.
  if (sx > f32(cw) || sy > f32(ch)) {
    __TEX_STORE_EMPTY__
  } else {
  // Solid-guess: if 3×3 coarse neighborhood is interior, skip PT/BLA.
  // OOB / past-canvas neighbors count as not-interior (padding exit=0).
  var did_skip = false;
  if (u.reuse_prev != 0u && u.skip_interior != 0u) {
    let px = i32(gid.x >> 2u);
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
  // Bailout as R² — compare |W|² without sqrt.
  let esc2 = max(u.square_radius, 16.0);
  __COLOR_STATE__

  loop {
    if (n >= f32(steps) || ops >= steps) {
      break;
    }
    ops = ops + 1u;

    // Keep |w| moderate so s can grow into the escape-representable range.
    // Soft s (e ≲ -149, σ ≲ 1e-45): normal 1e6 renorm leaves |W|=s|w| ≪ bailout
    // for many iterations, so exterior pixels never escape → solid black L5+.
    // Absorb |w| into s more aggressively until s leaves soft.
    let w2f = uu * uu + vv * vv;
    let soft_pre = soft_underflow(s);
    let big_w = select(w2f > 1e12, w2f > 1.0, soft_pre); // |w|>1e6 normally; |w|>1 when soft
    // Non-soft renorm: grow=1e6 → inv=1e-6 (mul). Soft still needs sqrt + div.
    let grow = select(1e6, max(sqrt(w2f), 1.0), soft_pre && big_w);
    let inv = select(1.0, 1.0 / grow, big_w);
    uu = uu * inv;
    vv = vv * inv;
    s = mul(s, from_f32(select(1.0, grow, big_w)));
    // |w| after renorm as w² — avoid per-iter sqrt (former wl = sqrt(w2f)*inv).
    let w2_hat = w2f * inv * inv;
    let w_live = w2f > 0.0;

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
    let zf = to_f32(z2_soft);
    let zz_bad = !(zz == zz) || (zz == 0.0 && !s_is_zero(z2_soft));
    zz = select(zz, zf, zz_bad && zf > 0.0);
    z_esc = z_full;

    // |W| > esc_r  ⟺  |W|² > esc2 (and zz already overflowed / NaN).
    // Former wl>1e30 ⇒ w²>1e60 (not an f32 literal); use NaN/near-max w².
    if (!(w2_hat == w2_hat) || w2_hat > 1e37 || (soft_lt_s(from_f32(esc2), W2) && (!(zz == zz) || zz > 1e30))) {
      zz = max(to_f32(W2), u.square_radius * 4.0);
      z_esc = W;
      break;
    }

    // Glitch: |Z+W|² < 2 |W|²  ⟺  |Z|² + 2 Re(Z·W) < |W|²
    // Evaluate in SCALAR so sf2==0 (s subnormal) still rebases.
    // Skip glitch/tiny-Z rebase while soft — |W|≪|Z| makes tests noisy and
    // can zero w (solid black at σ ≲ 1e-45). Orbit-end rebase still allowed.
    var resume_at_z1 = false;
    let z2 = dot(Z, Z);
    let reZW: SCALAR = add(mul_f(Wx, Z.x), mul_f(Wy, Z.y));
    let lhs: SCALAR = add(from_f32(z2), mul_f(reZW, 2.0));
    // Conservative Pauldelbrot: |Z+W|² < G |Z|² with G=1e-2 (tiny Z only).
    let want_rebase = (m + 1u >= u.orbit_len)
      || (!soft && soft_lt_s(lhs, W2))
      || (!soft && z2 > 0.0 && z2 < 1.0e-8 && soft_lt_s(z2_soft, from_f32(z2 * 1.0e-2)));
    if (want_rebase) {
      rebase_count = rebase_count + 1u;
      let zl_s: SCALAR = sqrt_e(z2_soft);
      // Black-diamond guard: soft |Z+W|==0 but w live and s subnormal → keep w.
      let zl_zero = s_is_zero(zl_s);
      let keep_w = zl_zero && w_live && (s_f == 0.0 || soft);
      if (zl_zero && !keep_w) {
        s = sigma;
        uu = 0.0;
        vv = 0.0;
      } else if (!zl_zero) {
        // SCALAR divide for s/w — do not force Z=0 critical traps via f32-only zl.
        s = smax(zl_s, sigma);
        uu = to_f32(div(zx_s, s));
        vv = to_f32(div(zy_s, s));
      }
      Zhi = vec2f(0.0);
      Zlo = vec2f(0.0);
      Z = vec2f(0.0);
      resume_at_z1 = true;
    }

    // f32 zz can miss escape while s is soft (to_f32(W) flushed); trust SCALAR |Z+W|.
    if (zz > u.square_radius || soft_lt_s(from_f32(u.square_radius), z2_soft)) {
      if (!(zz > u.square_radius)) {
        let zf = to_f32(z2_soft);
        zz = select(u.square_radius * 4.0, zf, zf == zf && zf > 0.0);
      }
      break;
    }

    // BLA: W ← A W + B c  ⇒  w ← A w + B (σ/s) ĉ. Radius |W|=s|w| < R.
    // Skip BLA while s is below f32 range — |s·w| always passes the radius
    // test and wrongly accepts every skip (flat / glitched frames).
    // Add B·(σ/s)ĉ in SCALAR so mid-deep δc is not flushed by f32 add.
    let ratio: SCALAR = div(sigma, s);
    if (!soft && !resume_at_z1 && m > 0u && bla_steps < BLA_MAX_STEPS && z2 > 1.0e-8) {
      let Wcur = vec2f(uu, vv);
      let s2: SCALAR = mul(s, s);
      let w2b = dot(Wcur, Wcur);
      // Early-out above any packed R; ε=2^-24 → R ≪ 1e-2 → r2=1e-4.
      if (bla_w_ok_s2(s2, w2b, 1.0e-4)) {
        let b = lookup_bla(m, Wcur, s2);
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
            __COLOR_ON_BLA__
            continue;
          }
        }
      }
    }

    // Tiny-|Z| / post-rebase / soft-s: full SCALAR PT step, then rescale.
    // While soft, prefer SCALAR: fast-path to_f32 drops δc against O(1) 2Z·w.
    // Gate z2 carefully — z2 < 1e-6 regresses to solid frames.
    let tiny_z = resume_at_z1 || soft || z2 < 1.0e-16;
    if (tiny_z) {
      let cx: SCALAR = mul_f(sigma, pixel_delta.x);
      let cy: SCALAR = mul_f(sigma, pixel_delta.y);
      // After rebase, perturbation holds full Z+W and local Z is 0 → square zx_s.
      // Otherwise W' = 2 Z W + W² + σ ĉ with live Z.
      // Black-diamond: zx_s≈0 but w live — keep s·w.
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
      // Soft |W'|==0 is underflow, not bailout — reseed δc and keep iterating.
      if (s_is_zero(nm)) {
        if (soft) {
          s = sigma;
          uu = pixel_delta.x;
          vv = pixel_delta.y;
          n += 1.0;
          m = select(m + 1u, 0u, resume_at_z1);
          continue;
        }
        zz = max(to_f32(W2), u.square_radius * 4.0);
        z_esc = vec2f(uu, vv);
        break;
      }
      s = smax(nm, sigma);
      let wu_f = to_f32(div(nx, s));
      let wv_f = to_f32(div(ny, s));
      // Overflow while soft: leave w for the aggressive renorm at loop head.
      if (wu_f == wu_f && wv_f == wv_f) {
        uu = wu_f;
        vv = wv_f;
      }
      __COLOR_ON_STEP__
      n += 1.0;
      // orbit[0] = Z_1 = C — resume there after rebase.
      m = select(m + 1u, 0u, resume_at_z1);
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
      zz = max(to_f32(W2), u.square_radius * 4.0);
      z_esc = Wcur;
      break;
    }
    uu = nuu;
    vv = nvv;

    __COLOR_ON_STEP__
    n += 1.0;
    m += 1u;
  }

  // Deep zoom can leave zz=Inf; that makes log/log → NaN and kills smooth bands.
  // Cap only overflow — keep real |z|² when finite so the fractional iter stays smooth.
  zz = min(zz, 1e30);
  zz = select(u.square_radius * 4.0, zz, zz == zz);
  let nu = n - log2(log2(max(zz, 1.0001))) + 4.0;
  let lognu = log(nu + 1.0) * 5.0;
  // Mode-specific gbuffer write (was: deferred normal from z_esc).
  __COLOR_WRITE__
  } // !did_skip
  } // in canvas
  } // !did_reuse
  } // in_bounds

  // Workgroup max → one race-free atomicMax into the packed global winner.
  // Among equal iters, prefer *fewer* rebases (stable interior) over glitchy edges.
  if (u.track_winner != 0u) {
    var my_iter = 0u;
    var my_key = 0u;
    if (in_bounds && !did_reuse) {
      my_iter = min(u32(n), 0xFFFFu); // fits WIN_ITER_SHIFT packing
      let idx = gy * u.width + gid.x;
      let rb = min(rebase_count, 255u);
      my_key = ((255u - rb) << 16u) | (idx & WIN_INDEX_MASK);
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

function coloringHooks(color, useF16) {
  if (useF16 && color.f16) {
    return { ...color, ...color.f16 };
  }
  return color;
}

function assembleComputeBody(color, useF16 = false) {
  const hooks = coloringHooks(color, useF16);
  const stores = formatStoreHelpers(hooks.format);
  return COMPUTE_BODY
    .replaceAll('__COLOR_STATE__', hooks.stateInit || '')
    .replaceAll('__COLOR_ON_BLA__', hooks.onBla || '')
    .replaceAll('__COLOR_ON_STEP__', hooks.onStep || '')
    .replaceAll('__COLOR_WRITE__', hooks.writeResult || '')
    .replaceAll('__TEX_STORE_EMPTY__', stores.storeEmpty)
    .replaceAll('__TEX_STORE_COPY__', stores.storeCopy);
}

function buildComputeShader(arith, color, useF16 = false) {
  const scalar = arith === ARITH_F32E ? 'f32e' : 'f32';
  const bla = BLA_FUNCS.replaceAll('SCALAR', scalar);
  const body = assembleComputeBody(color, useF16).replaceAll('SCALAR', scalar);
  const prelude = useF16 ? COMPUTE_F16_PRELUDE : COMPUTE_F32_PRELUDE;
  return prelude + COMPUTE_HEAD + arith + bla + body;
}

/** Present gets `enable f16` when the device supports it (display-only vec3h). */
const PRESENT_F16_PRELUDE = /* wgsl */ `enable f16;

`;

/** One content quad per texture; VS forward-maps baked → display aim. */
const PRESENT_SHELL = /* wgsl */ `
struct PresentUniforms {
  time: f32,
  _pad_mode: u32,             // was color_mode; coloring is compiled in
  discard_empty: u32,
  _pad0: u32,
  content_scale: vec2f,       // canvas / padded-tex
  _pad1: vec2f,
  // CPU-baked clip = M·a + off (O(1); never upload absolute hx ~1e-38).
  map_mat: vec4f,             // (m00, m10, m01, m11)
  map_off: vec2f,
  _pad2: vec2f,
};

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) tex_uv: vec2f, // padded-tex UV for content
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
  var out: VSOut;
  out.pos = vec4f(forward_clip(a), 0.0, 1.0);
  out.tex_uv = uv * u.content_scale;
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
  return colorize(g);
}
`;

/**
 * Build compute (f32 + f32e) and present WGSL for one coloring mode.
 * @param {string} [coloringId]
 * @param {{ f16?: boolean }} [opts]
 *   f16 → compute: `enable f16` + gstore via vec4h; present: `enable f16` + vec3h palette
 */
export function buildShaders(coloringId = DEFAULT_COLORING, opts = {}) {
  const color = resolveColoring(coloringId);
  const useF16 = !!opts.f16;
  const presentBody = PRESENT_SHELL.replace('__COLORIZE__', presentFor(color, useF16));
  return {
    id: color.id,
    format: color.format,
    n: color.n,
    bytesPerPixel: 8,
    f16: useF16,
    compute: buildComputeShader(ARITH_F32, color, useF16),
    computeExt: buildComputeShader(ARITH_F32E, color, useF16),
    present: useF16 ? PRESENT_F16_PRELUDE + presentBody : presentBody,
  };
}

const _default = buildShaders(DEFAULT_COLORING);
export const COMPUTE_SHADER = _default.compute;
export const COMPUTE_SHADER_EXT = _default.computeExt;
export const PRESENT_SHADER = _default.present;
