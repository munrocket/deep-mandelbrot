import { buildFloatWgsl } from './float.wgsl.js';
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
 * Three dedicated compute shader algo (compiled lazily on demand):
 *   PT  — pure perturbation theory; omits @group(2) @binding(1) skip table & lookup code
 *         completely for minimal register pressure and highest occupancy.
 *   BLA — linear Bivariate Linear Approximation (SoA: 8 B probe + 16 B payload):
 *         δ_{n+l} = A·δ + B·Δc with zero Q registers/instructions (ideal for ultra-deep f32e).
 *   BQA — quadratic Bivariate Approximation (SoA: 8 B probe + 24 B payload):
 *         δ_{n+l} = A·δ + B·Δc + Q·δ² for 1000–2300× wider skip radii on mid-deep / minibrots.
 *
 * Unified Zhuoran rebasing invariant (identical across PT, BLA, and BQA):
 *   - Checked at the top of the iteration loop (every step in PT, and after every jump or
 *     fallback PT step in BLA and BQA).
 *   - Trigger: ‖Z_m + δ‖ < ‖δ‖ (or orbit end m + 1 >= orbit_len, or Z_m == 0).
 *   - Action:  δ ← Z_m + δ, reset to math m = 0 (Z_0 = 0).
 *   - Post-rebase step: immediately execute 1 exact PT step at math m = 0 (δ ← δ² + Δc,
 *     n += 1) to advance to math m = 1 (shader index 0, where orbit[0] = Z_1 = C).
 *     Never take a BLA/BQA jump across a rebase; on the next loop iteration at math m = 1
 *     rebasing is re-checked and BLA/BQA resumes cleanly.
 *
 * Compute backends share one body via native WGSL `alias float = ...`:
 *   f32   — scale ≥ EXTENDED_SCALE_THRESHOLD (5e-18): `alias float = f32`
 *   f32e — scale < 5e-18 (or tiny-Z orbit): `alias float = f32e`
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
 * At/below this σ, auto-enable tiny-Z packing for near-zero reference orbits
 * (`|Z| < 2^-124`). Extended `f32e` itself starts at EXTENDED_SCALE_THRESHOLD.
 */
export const F32E_DEPTH_THRESHOLD = 1e-151;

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
  pixel_scale_exp: f32,// 0 in f32 mode; base-2 exp (narrowed to i32 in f32e)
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
//   2 — per reference view: orbit (+ bla_table in BLA or bqa_table in BQA; omitted in PT)
@group(0) @binding(0) var<uniform> u: ComputeUniforms;
@group(0) @binding(1) var gbuffer: texture_storage_2d<__GBUFFER_FORMAT__, write>;

// Previous coarser pass (or 1×1 dummy). Sampled when reuse_prev != 0.
@group(1) @binding(0) var prev_tex: texture_2d<f32>;
// Prior full-res frame. Sampled when reuse_escaped != 0 (iters bump).
@group(1) @binding(1) var last_frame: texture_2d<f32>;
__WINNER_BIND__

// Double-single orbit: xy = Z_hi, zw = Z_lo (Z ≈ Z_hi + Z_lo, ~48 bits in 2·Z·w).
@group(2) @binding(0) var<storage, read> orbit: array<vec4f>;
__SKIP_BIND__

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

// ─── Linear BLA skip table (SoA probes + payload, zero Q registers) ──────────

const BLA_BIND = /* wgsl */ `
// Packed-SoA Linear BLA buffer:
//   Header (68 u32): [L, M, minLevel, entryCount, offsets[0..60], algo=1, max_r2_f32, max_r2_key]
//   Probe  (2 u32):  [l_u32, r2_key_u32]
//   Payload (4 u32): [Ax_f32, Ay_f32, Bx_f32, By_f32]
@group(2) @binding(1) var<storage, read> bla_table: array<u32>;

const SKIP_HEADER_U32: u32 = 68u; // 4 + 64

struct BlaHit {
  ax: f32,
  ay: f32,
  bx: f32,
  by: f32,
  l: u32,
  ok: u32,
};
`;

/** Linear BLA lookup (monotonic u32 delta_key < r2_key across f32/f32e). */
const BLA_FUNCS = /* wgsl */ `
fn lookup_bla(m: u32, delta_key: u32, rem: u32, L: u32, M: u32, min_l: i32) -> BlaHit {
  var hit: BlaHit;
  hit.ok = 0u;
  hit.l = 0u;
  if (m >= M) {
    return hit;
  }

  var level = i32(min(min(L, countTrailingZeros(m)), firstLeadingBit(max(rem, 1u))));
  loop {
    if (level < min_l) {
      break;
    }
    let lv = u32(level);
    let idx = bla_table[4u + lv] + (m >> lv);
    let probe = SKIP_HEADER_U32 + idx * 2u;
    let l = bla_table[probe];
    if (l > 0u && l <= rem && delta_key < bla_table[probe + 1u]) {
      let base = SKIP_HEADER_U32 + bla_table[3] * 2u + idx * 4u;
      hit.ax = bitcast<f32>(bla_table[base]);
      hit.ay = bitcast<f32>(bla_table[base + 1u]);
      hit.bx = bitcast<f32>(bla_table[base + 2u]);
      hit.by = bitcast<f32>(bla_table[base + 3u]);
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
  let skip_L = bla_table[0];
  let skip_M = bla_table[1];
  let skip_min_l = i32(bla_table[2]);
  let skip_align_mask = (1u << u32(skip_min_l)) - 1u;
  let skip_max_r2_f32 = bitcast<f32>(bla_table[66]);
  let skip_max_r2_key = bla_table[67];
`;

const BLA_TRY = /* wgsl */ `
        // Linear BLA: skip l steps via δ <- A·δ + B·Δc when |δ|² < R² (no Q term).
        // Rebase is re-checked at the top of the next loop iteration after every jump.
        if (skip_M > 0u && (m & skip_align_mask) == 0u
          && !(delta_mag2_f >= skip_max_r2_f32 && delta_mag2_f > 0.0)) {
          var dkey: u32;
          if (delta_mag2_f >= 1.1754944e-38 && delta_mag2_f < 1e38) {
            dkey = ((bitcast<u32>(delta_mag2_f) + 3u) >> 7u) + 0x7f810000u;
          } else {
            dkey = delta_r2_key(st.s, w_mag2);
          }
          if (dkey < skip_max_r2_key) {
          let b = lookup_bla(m, dkey, max_iters - n, skip_L, skip_M, skip_min_l);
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
              __COLOR_ON_BLA__
              w = w_next;
              n += b.l;
              m += b.l;
              continue;
            }
          }
          }
        }
`;

// ─── Quadratic BQA skip table (SoA probes + payload) ────────────────────────

const BQA_BIND = /* wgsl */ `
// Packed-SoA Quadratic BQA buffer:
//   Header (68 u32): [L, M, minLevel, entryCount, offsets[0..60], algo=2, max_r2_f32, max_r2_key]
//   Probe  (2 u32):  [l_u32, r2_key_u32]
//   Payload (6 u32): [Ax_f32, Ay_f32, Bx_f32, By_f32, Qx_f32, Qy_f32]
@group(2) @binding(1) var<storage, read> bqa_table: array<u32>;

const SKIP_HEADER_U32: u32 = 68u; // 4 + 64

struct BqaHit {
  ax: f32,
  ay: f32,
  bx: f32,
  by: f32,
  qx: f32,
  qy: f32,
  l: u32,
  ok: u32,
};
`;

/** Quadratic BQA lookup (monotonic u32 delta_key < r2_key across f32/f32e). */
const BQA_FUNCS = /* wgsl */ `
fn lookup_bqa(m: u32, delta_key: u32, rem: u32, L: u32, M: u32, min_l: i32) -> BqaHit {
  var hit: BqaHit;
  hit.ok = 0u;
  hit.l = 0u;
  if (m >= M) {
    return hit;
  }

  var level = i32(min(min(L, countTrailingZeros(m)), firstLeadingBit(max(rem, 1u))));
  loop {
    if (level < min_l) {
      break;
    }
    let lv = u32(level);
    let idx = bqa_table[4u + lv] + (m >> lv);
    let probe = SKIP_HEADER_U32 + idx * 2u;
    let l = bqa_table[probe];
    if (l > 0u && l <= rem && delta_key < bqa_table[probe + 1u]) {
      let base = SKIP_HEADER_U32 + bqa_table[3] * 2u + idx * 6u;
      hit.ax = bitcast<f32>(bqa_table[base]);
      hit.ay = bitcast<f32>(bqa_table[base + 1u]);
      hit.bx = bitcast<f32>(bqa_table[base + 2u]);
      hit.by = bitcast<f32>(bqa_table[base + 3u]);
      hit.qx = bitcast<f32>(bqa_table[base + 4u]);
      hit.qy = bitcast<f32>(bqa_table[base + 5u]);
      hit.l = l;
      hit.ok = 1u;
      return hit;
    }
    level = level - 1;
  }
  return hit;
}
`;

const BQA_INIT = /* wgsl */ `
  let skip_L = bqa_table[0];
  let skip_M = bqa_table[1];
  let skip_min_l = i32(bqa_table[2]);
  let skip_align_mask = (1u << u32(skip_min_l)) - 1u;
  let skip_max_r2_f32 = bitcast<f32>(bqa_table[66]);
  let skip_max_r2_key = bqa_table[67];
`;

const BQA_TRY = /* wgsl */ `
        // Quadratic BQA: skip l steps via δ <- A·δ + Q·δ² + B·Δc when |δ|² < R².
        // Rebase is re-checked at the top of the next loop iteration after every jump.
        if (skip_M > 0u && (m & skip_align_mask) == 0u
          && !(delta_mag2_f >= skip_max_r2_f32 && delta_mag2_f > 0.0)) {
          var dkey: u32;
          if (delta_mag2_f >= 1.1754944e-38 && delta_mag2_f < 1e38) {
            dkey = ((bitcast<u32>(delta_mag2_f) + 3u) >> 7u) + 0x7f810000u;
          } else {
            dkey = delta_r2_key(st.s, w_mag2);
          }
          if (dkey < skip_max_r2_key) {
          let b = lookup_bqa(m, dkey, max_iters - n, skip_L, skip_M, skip_min_l);
          if (b.ok != 0u) {
            let A = vec2f(b.ax, b.ay);
            let B = vec2f(b.bx, b.by);
            var aw = cmul(A, w);
            if (!st.underflow) {
              let ww = vec2f(w.x * w.x - w.y * w.y, 2.0 * w.x * w.y);
              aw += cmul(vec2f(b.qx, b.qy), ww) * st.f32_val;
            }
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
              __COLOR_ON_BQA__
              w = w_next;
              n += b.l;
              m += b.l;
              continue;
            }
          }
          }
        }
`;

/** Compact ScaleState (caches derived f32 values across iterations between renorms). */
const SCALE_HELPERS = /* wgsl */ `
struct ScaleState {
  s: float,
  f32_val: f32,
  s_sq: f32,
  underflow: bool,
  sigma_over_s: f32,
  dc_scaled: vec2f,
};

fn init_scale(sigma: float, dc: vec2f) -> ScaleState {
  let fv = to_f32(sigma);
  let uf = s_underflows_f32(sigma);
  let sq = select(fv * fv, 0.0, uf || s_sq_below_fast_gate(sigma));
  return ScaleState(sigma, fv, sq, uf, 1.0, dc);
}

fn make_scale(s: float, sigma: float, dc: vec2f) -> ScaleState {
  let fv = to_f32(s);
  let uf = s_underflows_f32(s);
  let sq = select(fv * fv, 0.0, uf || s_sq_below_fast_gate(s));
  let sos = to_f32(div(sigma, s));
  return ScaleState(s, fv, sq, uf, sos, sos * dc);
}
`;

/**
 * Shared perturbation kernel. Uses native WGSL `alias float = f32 | f32e`.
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
  var st = init_scale(sigma, dc);
  var w = dc;
  var z_mag2 = 0.0;
  var m = 0u;
  let max_iters = u.imax;
  let orbit_last = u.orbit_len - 1u;
  var z_esc = vec2f(0.0, 0.0);
  // Bailout as R² — compare |δ|² without sqrt.
  let bailout_r2 = max(u.square_radius, 16.0);
__SKIP_INIT__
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
        st = make_scale(scale_pow2(st.s, k), sigma, dc);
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
          st = make_scale(s_try, sigma, dc);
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
    if (Z_mag2 > 1.0e-16 && m < orbit_last && st.f32_val <= 3.4e10) {
      let z = Z_hi + (Z_lo + st.f32_val * w);
      z_mag2 = dot(z, z);
      if (z_mag2 > u.square_radius) {
        z_esc = z;
        break;
      }
      var fast_no_rebase = z_mag2 > 1.0e-16 && z_mag2 < 1.0e30;
      var delta_mag2_f = 0.0;
      if (st.s_sq > 0.0) {
        delta_mag2_f = st.s_sq * w_mag2;
        fast_no_rebase = z_mag2 > 1.0e-20 && z_mag2 < 1.0e30 && z_mag2 >= delta_mag2_f;
      }
      if (fast_no_rebase) {
__SKIP_TRY__
        // PT step (f32): w <- 2·Z·w + s·w² + (σ/s)·dc (skip s·w² when s underflows f32)
        let zw = cmul_ds(Z_hi, Z_lo, w);
        var w_next = 2.0 * zw + st.dc_scaled;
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
          st = init_scale(sigma, dc);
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
    let z_is_zero = s_is_zero2(z_re) && s_is_zero2(z_im);
    z_mag2 = dot(z, z);
    let zf = to_f32(z_mag2_s);
    let z_mag2_bad = !(z_mag2 == z_mag2) || (z_mag2 == 0.0 && !z_is_zero);
    z_mag2 = select(z_mag2, zf, z_mag2_bad && zf > 0.0);
    z_esc = z;

    if (s_lt(from_f32(bailout_r2), delta_mag2) && (!(z_mag2 == z_mag2) || z_mag2 > 1e30)) {
      let df = to_f32(delta_mag2);
      z_mag2 = select(u.square_radius * 4.0, max(df, u.square_radius * 4.0), df == df);
      z_esc = w;
      break;
    }

    // Unified Zhuoran rebasing (shared identically across PT, BLA, and BQA):
    //   Trigger: ‖Z_m + δ‖ < ‖δ‖, orbit end (m + 1 >= orbit_len), or Z_m == 0.
    //   Action:  δ ← Z_m + δ, reset to math m = 0 (Z_0 = 0), set resume_at_z1 = true.
    //   Next:    immediately execute 1 exact PT step at math m = 0 (δ ← δ² + Δc, n += 1)
    //            and land at shader m = 0 (math m = 1, orbit[0] = Z_1 = C). Never jump
    //            across a rebase; on the next loop iteration at math m = 1, rebasing is
    //            re-checked and BLA/BQA resumes cleanly.
    var resume_at_z1 = false;
    let z_zero = Z_hi.x == 0.0 && Z_hi.y == 0.0 && Z_lo.x == 0.0 && Z_lo.y == 0.0;
    let want_rebase = (m + 1u >= u.orbit_len) || s_lt(z_mag2_s, delta_mag2) || (z_zero && w_live);
    if (want_rebase) {
__WINNER_ON_REBASE__
      let keep_w = z_is_zero && w_live && (st.f32_val == 0.0 || st.underflow);
      var next_s: float = st.s;
      if (z_is_zero && !keep_w) {
        next_s = sigma;
        w = vec2f(0.0);
      } else if (!z_is_zero) {
        let z_norm: float = s_sqrt(z_mag2_s);
        next_s = s_max(z_norm, sigma);
        w = vec2f(to_f32(div(z_re, next_s)), to_f32(div(z_im, next_s)));
      }
      st = make_scale(next_s, sigma, dc);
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
      let bd = resume_at_z1 && z_is_zero && w_live;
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
      if (s_is_zero2(next_re) && s_is_zero2(next_im)) {
        st = init_scale(sigma, dc);
        w = select(vec2f(0.0), dc, st.underflow);
        __COLOR_ON_STEP__
        n += 1u;
        m = select(m + 1u, 0u, resume_at_z1);
        continue;
      }
      let next_norm: float = s_sqrt(s_mag2(next_re, next_im));
      st = make_scale(s_max(next_norm, sigma), sigma, dc);
      let w_next = vec2f(to_f32(div(next_re, st.s)), to_f32(div(next_im, st.s)));
      if (!(w_next.x == w_next.x && w_next.y == w_next.y)) {
        let df = to_f32(delta_mag2);
        z_mag2 = select(u.square_radius * 4.0, max(df, u.square_radius * 4.0), df == df);
        z_esc = w;
        break;
      }
      w = w_next;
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
      let df = to_f32(delta_mag2);
      z_mag2 = select(u.square_radius * 4.0, max(df, u.square_radius * 4.0), df == df);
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

function normalizeShaderAlgo(opts = {}) {
  if (opts.algo === 'PT' || opts.algo === 'BLA' || opts.algo === 'BQA') return opts.algo;
  if (typeof opts.algo === 'string') {
    const u = opts.algo.toUpperCase();
    if (u === 'PT' || u === 'BLA' || u === 'BQA') return u;
  }
  // Backwards-compatible fallback for callers passing boolean { bla }.
  if (opts.bla === false) return 'PT';
  return 'BQA';
}

function assembleComputeBody(color, { algo = 'BQA', tinyz = false } = {}) {
  const stores = formatStoreHelpers(color.format);
  const skipInit = algo === 'BQA' ? BQA_INIT : (algo === 'BLA' ? BLA_INIT : '');
  const skipTry = algo === 'BQA' ? BQA_TRY : (algo === 'BLA' ? BLA_TRY : '');
  return COMPUTE_BODY
    .replaceAll('__TINYZ_LOAD__', tinyz ? TINYZ_LOAD : PLAIN_LOAD)
    .replaceAll('__TINYZ_ZFULL__', tinyz ? TINYZ_ZFULL : PLAIN_ZFULL)
    .replaceAll('__TINYZ_CLEAR_Z__', tinyz ? TINYZ_CLEAR_Z : PLAIN_CLEAR_Z)
    .replaceAll('__TINYZ_ZW__', tinyz ? TINYZ_ZW : PLAIN_ZW)
    .replaceAll('__SKIP_INIT__', skipInit)
    .replaceAll('__SKIP_TRY__', skipTry)
    .replaceAll('__COLOR_STATE__', color.stateInit || '')
    .replaceAll('__COLOR_ON_BLA__', color.onBla || '')
    .replaceAll('__COLOR_ON_BQA__', color.onBqa || color.onBla || '')
    .replaceAll('__COLOR_ON_STEP__', color.onStep || '')
    .replaceAll('__COLOR_WRITE__', color.writeResult || '')
    .replaceAll('__TEX_STORE_EMPTY__', stores.storeEmpty)
    .replaceAll('__TEX_STORE_COPY__', stores.storeCopy);
}

function resolveStorageFormat(requested, color) {
  if (requested === 'rg16float' || requested === 'rgba16float') return requested;
  return color && color.format === 'rg16float' ? 'rgba16float' : 'rgba16float';
}

function buildComputeShader(
  arith,
  color,
  { scout = false, algo = 'BQA', tinyz = false, format = 'rgba16float' } = {},
) {
  const skipBind = algo === 'BQA' ? BQA_BIND : (algo === 'BLA' ? BLA_BIND : '');
  const skipFuncs = algo === 'BQA' ? BQA_FUNCS : (algo === 'BLA' ? BLA_FUNCS : '');
  const gfmt = format === 'rg16float' ? 'rg16float' : 'rgba16float';
  const head = COMPUTE_HEAD
    .replaceAll('__SKIP_BIND__', skipBind)
    .replaceAll('__GBUFFER_FORMAT__', gfmt);
  const body = assembleComputeBody(color, { algo, tinyz });
  const raw = COMPUTE_PRELUDE + head + arith + SCALE_HELPERS + skipFuncs + body;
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

/** Display clip → baked content clip (inverse of forward_clip). */
fn inverse_clip(clip: vec2f) -> vec2f {
  let dx = clip.x - u.map_off.x;
  let dy = clip.y - u.map_off.y;
  let m00 = u.map_mat.x;
  let m10 = u.map_mat.y;
  let m01 = u.map_mat.z;
  let m11 = u.map_mat.w;
  let det = m00 * m11 - m01 * m10;
  let inv = 1.0 / det;
  return vec2f(
    (m11 * dx - m01 * dy) * inv,
    (-m10 * dx + m00 * dy) * inv,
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

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> VSOut {
  // Fullscreen underlay: inverse-map display clip → baked UV, then FS clamps.
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0),
  );
  let clip = corners[vi];
  let a = inverse_clip(clip);
  let uv = vec2f(0.5 * (a.x + 1.0), 0.5 * (1.0 - a.y));
  var out: VSOut;
  out.pos = vec4f(clip, 0.0, 1.0);
  out.tex_uv = uv * u.content_scale;
  out.win = clip;
  return out;
}

@fragment
fn fs_present(in: VSOut) -> @location(0) vec4f {
  // Content lives in [0, content_scale); padded texels past the canvas are 0.
  // Clamp keeps the underlay on the edge texel when zoom-out / pan maps outside
  // the baked view, and stops the right/bottom edge from bleeding padded zeros.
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
  return buildFloatWgsl(opts);
}

/**
 * Build only the present shader for one coloring mode (used for lazy pipeline init).
 * @param {string} [coloringId]
 * @param {{ format?: 'rg16float' | 'rgba16float' }} [opts]
 */
export function buildPresentShader(coloringId = DEFAULT_COLORING, opts = {}) {
  const color = resolveColoring(coloringId);
  const format = resolveStorageFormat(opts.format, color);
  return {
    id: color.id,
    format,
    preferredFormat: color.format,
    n: color.n,
    tile: !!color.tile,
    bytesPerPixel: format === 'rg16float' ? 4 : 8,
    present: PRESENT_SHELL.replace('__COLORIZE__', presentFor(color)),
  };
}

/**
 * Build a single compute WGSL variant on demand (avoids assembling unused variants).
 * @param {string} [coloringId]
 * @param {{ ext?: boolean, scout?: boolean, algo?: 'PT'|'BLA'|'BQA', bla?: boolean, tinyz?: boolean, format?: 'rg16float'|'rgba16float' }} [opts]
 */
export function buildComputeVariant(
  coloringId = DEFAULT_COLORING,
  optsIn = {},
) {
  const color = resolveColoring(coloringId);
  const ext = !!optsIn.ext;
  const algo = normalizeShaderAlgo(optsIn);
  const format = resolveStorageFormat(optsIn.format, color);
  const opts = {
    ext,
    scout: !!optsIn.scout,
    algo,
    tinyz: !!(ext && optsIn.tinyz),
    format,
  };
  return buildComputeShader(arithFor(opts), color, opts);
}

/**
 * Build compute (f32 + f32e) and present WGSL for one coloring mode across PT, BLA, and BQA.
 * `tinyz` splices tinyz.wgsl.js (packed |Z| < 2^-124). Off by default.
 * @param {string} [coloringId]
 * @param {{ tinyz?: boolean, format?: 'rg16float' | 'rgba16float' }} [opts]
 */
export function buildShaders(coloringId = DEFAULT_COLORING, { tinyz = false, format } = {}) {
  const pres = buildPresentShader(coloringId, { format });
  const mk = (opts) => buildComputeVariant(coloringId, { ...opts, tinyz, format: pres.format });
  return {
    id: pres.id,
    format: pres.format,
    preferredFormat: pres.preferredFormat,
    n: pres.n,
    tile: pres.tile,
    bytesPerPixel: pres.bytesPerPixel,
    // BQA (32 B/entry quadratic skip)
    compute: mk({ ext: false, algo: 'BQA' }),
    computeExt: mk({ ext: true, algo: 'BQA' }),
    // BLA (24 B/entry linear skip)
    computeBla: mk({ ext: false, algo: 'BLA' }),
    computeBlaExt: mk({ ext: true, algo: 'BLA' }),
    // PT-only variants omit skip lookups/bindings completely.
    computePt: mk({ ext: false, algo: 'PT' }),
    computePtExt: mk({ ext: true, algo: 'PT' }),
    // Scout pipelines include winner atomics (absent from progressive WGSL).
    computeScout: mk({ ext: false, scout: true, algo: 'BQA' }),
    computeScoutExt: mk({ ext: true, scout: true, algo: 'BQA' }),
    computeScoutBla: mk({ ext: false, scout: true, algo: 'BLA' }),
    computeScoutBlaExt: mk({ ext: true, scout: true, algo: 'BLA' }),
    computeScoutPt: mk({ ext: false, scout: true, algo: 'PT' }),
    computeScoutPtExt: mk({ ext: true, scout: true, algo: 'PT' }),
    present: pres.present,
  };
}

/**
 * Lazily built f32e + tiny-Z compute shaders (used automatically at scale ≤ 1e-151
 * or when tinyz=1 forces tiny-Z packing).
 */
export function buildTinyZExtShaders(coloringId = DEFAULT_COLORING) {
  const color = resolveColoring(coloringId);
  const mk = (opts) => buildComputeVariant(coloringId, { ...opts, ext: true, tinyz: true });
  return {
    id: color.id,
    computeExt: mk({ algo: 'BQA' }),
    computeBlaExt: mk({ algo: 'BLA' }),
    computePtExt: mk({ algo: 'PT' }),
    computeScoutExt: mk({ scout: true, algo: 'BQA' }),
    computeScoutBlaExt: mk({ scout: true, algo: 'BLA' }),
    computeScoutPtExt: mk({ scout: true, algo: 'PT' }),
  };
}
