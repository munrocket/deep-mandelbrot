import { buildFloatWgsl } from './float.wgsl.js';
import {
  TINYZ_CLEAR_Z,
  TINYZ_LOAD,
  TINYZ_ZFULL,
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
 *   Reference orbit: Z_0 = 0, Z_{m+1} = Z_m² + C  (vec2f when !orbitDs, vec4f Z_hi+Z_lo when orbitDs)
 *   Pixel offset:    Δc = 2^sigma_exp · dc        (sigma.m folded into dc on CPU)
 *   Perturbation:    δ  = 2^s_exp · w             (pure power-of-2 running scale, f32 mantissa w)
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
 * Compute backends share the unified power-of-2 ScaleState fast path and cf32e slow path:
 *   f32   — scale ≥ EXTENDED_SCALE_THRESHOLD (1e-30): omits underflow checks & tinyZ
 *   f32e  — scale < 1e-30 (or tiny-Z orbit): enables s_exp < -126 underflow skips & tinyZ
 *
 * Progressive compute omits scout winner atomics/barriers (see scouts.wgsl.js).
 * Coloring hooks come from color.wgsl.js — only the active mode is compiled.
 */

/**
 * Extended-scale threshold (~2^-100, keeping >26 bits above the f32 normal floor 2^-126).
 * Slow-path operations normalize into cf32e so U² and |z|² never underflow down to 1e-30.
 */
export const EXTENDED_SCALE_THRESHOLD = 1e-30;

/**
 * Double-single orbit packing threshold (`vec2f` 8 B/step above vs `vec4f` 16 B/step below).
 * Tiny-Z orbits also use `vec4f`.
 */
export const ORBIT_DS_THRESHOLD = 1e-40;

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
// flags: bit0 reuse_prev | bit1 skip_interior | bit2 reuse_escaped | bits3..5 stride_shift
// BLA on/off is bla_raw M (emptyBla → M=0); no uniform bit.
const FLAG_REUSE_PREV: u32 = 1u;
const FLAG_SKIP_INTERIOR: u32 = 2u;
const FLAG_REUSE_ESCAPED: u32 = 4u;
const STRIDE_SHIFT_BITS: u32 = 3u;
const BAILOUT_R2: f32 = 65536.0;

struct ComputeUniforms {
  dc_center: vec2f,    // scaled dc at the viewport center (sigma.m folded in)
  dc_dx: vec2f,        // Δdc per +1 screen pixel in x (sigma.m folded in)
  dc_dy: vec2f,        // Δdc per +1 screen pixel in y (sigma.m folded in)
  imax: u32,
  orbit_len: u32,
  flags: u32,
  sigma_m: f32,        // 1.0 (mantissa folded into dc_center/dc_dx/dc_dy)
  sigma_exp: i32,      // base-2 exp of σ = 2^sigma_exp
  canvas_wh: u32,      // real canvas dims: cw | (ch << 16)
  tile_origin_xy: u32, // tiled dispatch offset: ox | (oy << 16)
  _pad0: u32,          // UBO size → 56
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

__ORBIT_DECL__
__SKIP_BIND__

fn cmul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// (Z_hi + Z_lo) * w with separate products so Z_lo is not lost in f32(Z_hi + Z_lo).
fn cmul_ds(hi: vec2f, lo: vec2f, w: vec2f) -> vec2f {
  return cmul(hi, w) + cmul(lo, w);
}

// Full 3x3 coarse neighborhood around (px, py), including center.
// True when all 9 taps are in-bounds, on-canvas, and interior (g < 0.5).
fn coarse_perimeter_interior(px: i32, py: i32, prev_stride: u32, cw: u32, ch: u32) -> bool {
  let dims = vec2i(textureDimensions(prev_tex, 0));
  for (var dy = -1; dy <= 1; dy++) {
    let ny = py + dy;
    if (ny < 0 || ny >= dims.y || u32(ny) * prev_stride >= ch) {
      return false;
    }
    for (var dx = -1; dx <= 1; dx++) {
      let nx = px + dx;
      if (nx < 0 || nx >= dims.x || u32(nx) * prev_stride >= cw) {
        return false;
      }
      let t = textureLoad(prev_tex, vec2i(nx, ny), 0);
      if (!(t.g < 0.5)) {
        return false;
      }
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

/** Linear BLA lookup (binary search when level - min_l >= 4; monotonic u32 delta_key < r2_key). */
const BLA_FUNCS = /* wgsl */ `
fn lookup_bla(
  m: u32,
  delta_key: u32,
  rem: u32,
  L: u32,
  M: u32,
  min_l: i32,
  payload_base: u32,
) -> BlaHit {
  var hit: BlaHit;
  hit.ok = 0u;
  hit.l = 0u;
  if (m >= M) {
    return hit;
  }

  let hi0 = i32(min(min(L, countTrailingZeros(m)), firstLeadingBit(max(rem, 1u))));
  if (hi0 < min_l) {
    return hit;
  }

  var hit_idx = 0u;
  var hit_l = 0u;

  if (hi0 - min_l >= 4) {
    let idx_hi = bla_table[4u + u32(hi0)] + (m >> u32(hi0));
    let probe_hi = SKIP_HEADER_U32 + idx_hi * 2u;
    let l_hi = bla_table[probe_hi];
    if (l_hi > 0u && delta_key < bla_table[probe_hi + 1u]) {
      hit_idx = idx_hi;
      hit_l = l_hi;
    } else {
      let idx_lo = bla_table[4u + u32(min_l)] + (m >> u32(min_l));
      let probe_lo = SKIP_HEADER_U32 + idx_lo * 2u;
      let l_lo = bla_table[probe_lo];
      if (l_lo == 0u || delta_key >= bla_table[probe_lo + 1u]) {
        return hit;
      }
      var lo = min_l;
      var hi = hi0;
      hit_idx = idx_lo;
      hit_l = l_lo;
      loop {
        if (lo + 1 >= hi) {
          break;
        }
        let mid = (lo + hi) >> 1u;
        let idx_m = bla_table[4u + u32(mid)] + (m >> u32(mid));
        let probe_m = SKIP_HEADER_U32 + idx_m * 2u;
        let l_m = bla_table[probe_m];
        if (l_m > 0u && delta_key < bla_table[probe_m + 1u]) {
          lo = mid;
          hit_idx = idx_m;
          hit_l = l_m;
        } else {
          hi = mid;
        }
      }
    }
  } else {
    var lv = hi0;
    loop {
      if (lv < min_l) {
        return hit;
      }
      let ulv = u32(lv);
      let idx = bla_table[4u + ulv] + (m >> ulv);
      let probe = SKIP_HEADER_U32 + idx * 2u;
      let l = bla_table[probe];
      if (l > 0u && delta_key < bla_table[probe + 1u]) {
        hit_idx = idx;
        hit_l = l;
        break;
      }
      lv = lv - 1;
    }
  }

  let base = payload_base + hit_idx * 4u;
  hit.ax = bitcast<f32>(bla_table[base]);
  hit.ay = bitcast<f32>(bla_table[base + 1u]);
  hit.bx = bitcast<f32>(bla_table[base + 2u]);
  hit.by = bitcast<f32>(bla_table[base + 3u]);
  hit.l = hit_l;
  hit.ok = 1u;
  return hit;
}
`;

const BLA_INIT = /* wgsl */ `
  let skip_L = bla_table[0];
  let skip_M = bla_table[1];
  let skip_min_l = i32(bla_table[2]);
  let skip_payload_base = SKIP_HEADER_U32 + bla_table[3] * 2u;
  let skip_align_mask = (1u << u32(skip_min_l)) - 1u;
  let skip_max_r2_key = bla_table[67];
`;

const BLA_TRY = /* wgsl */ `
        // Linear BLA: skip l steps via δ <- A·δ + B·Δc when |δ|² < R² (no Q term).
        // Rebase is re-checked at the top of the next loop iteration after every jump.
        if (skip_M > 0u && (m & skip_align_mask) == 0u) {
          let dkey = delta_r2_key_pow2(w_mag2, st.key_off, st.s_exp);
          if (dkey < skip_max_r2_key) {
          let b = lookup_bla(m, dkey, max_iters - n, skip_L, skip_M, skip_min_l, skip_payload_base);
          if (b.ok != 0u) {
            let A = vec2f(b.ax, b.ay);
            let B = vec2f(b.bx, b.by);
            let aw = cmul(A, w);
            var w_next: vec2f;
            if (st.sigma_over_s != 0.0) {
              w_next = aw + cmul(B, dc) * st.sigma_over_s;
            } else {
              // Rare: σ/s underflowed f32 (s > 2^126 · σ); split exponent shift keeps f32 normal.
              let d_exp = u.sigma_exp - st.s_exp;
              if (d_exp >= -190) {
                let half_e = d_exp >> 1u;
                w_next = aw + ldexp(ldexp(cmul(B, dc), vec2i(half_e)), vec2i(d_exp - half_e));
              } else {
                w_next = aw;
              }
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

/** Quadratic BQA lookup (binary search when level - min_l >= 4; monotonic u32 delta_key < r2_key). */
const BQA_FUNCS = /* wgsl */ `
fn lookup_bqa(
  m: u32,
  delta_key: u32,
  rem: u32,
  L: u32,
  M: u32,
  min_l: i32,
  payload_base: u32,
) -> BqaHit {
  var hit: BqaHit;
  hit.ok = 0u;
  hit.l = 0u;
  if (m >= M) {
    return hit;
  }

  let hi0 = i32(min(min(L, countTrailingZeros(m)), firstLeadingBit(max(rem, 1u))));
  if (hi0 < min_l) {
    return hit;
  }

  var hit_idx = 0u;
  var hit_l = 0u;

  if (hi0 - min_l >= 4) {
    let idx_hi = bqa_table[4u + u32(hi0)] + (m >> u32(hi0));
    let probe_hi = SKIP_HEADER_U32 + idx_hi * 2u;
    let l_hi = bqa_table[probe_hi];
    if (l_hi > 0u && delta_key < bqa_table[probe_hi + 1u]) {
      hit_idx = idx_hi;
      hit_l = l_hi;
    } else {
      let idx_lo = bqa_table[4u + u32(min_l)] + (m >> u32(min_l));
      let probe_lo = SKIP_HEADER_U32 + idx_lo * 2u;
      let l_lo = bqa_table[probe_lo];
      if (l_lo == 0u || delta_key >= bqa_table[probe_lo + 1u]) {
        return hit;
      }
      var lo = min_l;
      var hi = hi0;
      hit_idx = idx_lo;
      hit_l = l_lo;
      loop {
        if (lo + 1 >= hi) {
          break;
        }
        let mid = (lo + hi) >> 1u;
        let idx_m = bqa_table[4u + u32(mid)] + (m >> u32(mid));
        let probe_m = SKIP_HEADER_U32 + idx_m * 2u;
        let l_m = bqa_table[probe_m];
        if (l_m > 0u && delta_key < bqa_table[probe_m + 1u]) {
          lo = mid;
          hit_idx = idx_m;
          hit_l = l_m;
        } else {
          hi = mid;
        }
      }
    }
  } else {
    var lv = hi0;
    loop {
      if (lv < min_l) {
        return hit;
      }
      let ulv = u32(lv);
      let idx = bqa_table[4u + ulv] + (m >> ulv);
      let probe = SKIP_HEADER_U32 + idx * 2u;
      let l = bqa_table[probe];
      if (l > 0u && delta_key < bqa_table[probe + 1u]) {
        hit_idx = idx;
        hit_l = l;
        break;
      }
      lv = lv - 1;
    }
  }

  let base = payload_base + hit_idx * 6u;
  hit.ax = bitcast<f32>(bqa_table[base]);
  hit.ay = bitcast<f32>(bqa_table[base + 1u]);
  hit.bx = bitcast<f32>(bqa_table[base + 2u]);
  hit.by = bitcast<f32>(bqa_table[base + 3u]);
  hit.qx = bitcast<f32>(bqa_table[base + 4u]);
  hit.qy = bitcast<f32>(bqa_table[base + 5u]);
  hit.l = hit_l;
  hit.ok = 1u;
  return hit;
}
`;

const BQA_INIT = /* wgsl */ `
  let skip_L = bqa_table[0];
  let skip_M = bqa_table[1];
  let skip_min_l = i32(bqa_table[2]);
  let skip_payload_base = SKIP_HEADER_U32 + bqa_table[3] * 2u;
  let skip_align_mask = (1u << u32(skip_min_l)) - 1u;
  let skip_max_r2_key = bqa_table[67];
`;

const BQA_TRY = /* wgsl */ `
        // Quadratic BQA: skip l steps via δ <- A·δ + Q·δ² + B·Δc when |δ|² < R².
        // Rebase is re-checked at the top of the next loop iteration after every jump.
        if (skip_M > 0u && (m & skip_align_mask) == 0u) {
          let dkey = delta_r2_key_pow2(w_mag2, st.key_off, st.s_exp);
          if (dkey < skip_max_r2_key) {
          let b = lookup_bqa(m, dkey, max_iters - n, skip_L, skip_M, skip_min_l, skip_payload_base);
          if (b.ok != 0u) {
            let A = vec2f(b.ax, b.ay);
            let B = vec2f(b.bx, b.by);
            var aw = cmul(A, w);
__BQA_Q_TERM__
            var w_next: vec2f;
            if (st.sigma_over_s != 0.0) {
              w_next = aw + cmul(B, dc) * st.sigma_over_s;
            } else {
              // Rare: σ/s underflowed f32 (s > 2^126 · σ); split exponent shift keeps f32 normal.
              let d_exp = u.sigma_exp - st.s_exp;
              if (d_exp >= -190) {
                let half_e = d_exp >> 1u;
                w_next = aw + ldexp(ldexp(cmul(B, dc), vec2i(half_e)), vec2i(d_exp - half_e));
              } else {
                w_next = aw;
              }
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

/** Compact power-of-2 ScaleState: s = 2^s_exp (zero divisions, zero f32e scalar ops). */
const SCALE_HELPERS = /* wgsl */ `
struct ScaleState {
  s_exp: i32,
  f32_val: f32,
  sigma_over_s: f32,
  dc_scaled: vec2f,
  key_off: u32,
};

fn pow2_f32(e: i32) -> f32 {
  let bits = u32(clamp(e, -126, 127) + 127) << 23u;
  return select(0.0, bitcast<f32>(bits), e >= -126);
}

fn scale_key_off(s_exp: i32) -> u32 {
  let ok = s_exp >= -16320 && s_exp <= 16300;
  return select(0u, u32(s_exp * 2 + 32641) << 16u, ok);
}

fn init_scale(sigma_exp: i32, dc: vec2f) -> ScaleState {
  return ScaleState(
    sigma_exp,
    pow2_f32(sigma_exp),
    1.0,
    dc,
    scale_key_off(sigma_exp),
  );
}

fn make_scale(s_exp: i32, sigma_exp: i32, dc: vec2f) -> ScaleState {
  let sos = pow2_f32(sigma_exp - s_exp);
  return ScaleState(
    s_exp,
    pow2_f32(s_exp),
    sos,
    sos * dc,
    scale_key_off(s_exp),
  );
}

// Branchless 3-op fast path encoding |δ|² = 2^(2·s_exp) · w_mag2 into encodeR2Key order.
fn delta_r2_key_pow2(w_mag2: f32, key_off: u32, s_exp: i32) -> u32 {
  if (!(w_mag2 > 0.0)) {
    return 0u;
  }
  if (w_mag2 >= 1.1754944e-38 && w_mag2 < 1e35 && key_off != 0u) {
    return ((bitcast<u32>(w_mag2) + 2u) >> 7u) + key_off;
  }
  if (w_mag2 >= 1e35) {
    return 0xffffffffu;
  }
  var wm = w_mag2;
  var e_adj = s_exp * 2 + 32641;
  if (wm < 1.1754944e-38) {
    wm *= 1.8446744e19;
    e_adj -= 64;
  }
  let bits = bitcast<u32>(wm) + 2u;
  let eb = i32(bits >> 23u) + e_adj;
  if (eb <= 0) {
    return 0u;
  }
  if (eb >= 65535) {
    return 0xffffffffu;
  }
  return (u32(eb) << 16u) | ((bits >> 7u) & 0xffffu);
}
`;

/**
 * Shared perturbation kernel.
 * Running scale s = 2^s_exp (i32) and pixel scale σ = 2^sigma_exp (i32);
 * mantissa w is f32; slow path uses cf32e; orbit is vec2f (!orbitDs) or vec4f (orbitDs).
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
  // Tiled submits: gid is local to the strip; tile_origin_xy shifts into pass space.
  let cw = max(u.canvas_wh & 0xFFFFu, 1u);
  let ch = max(u.canvas_wh >> 16u, 1u);
  let stride_shift = (u.flags >> STRIDE_SHIFT_BITS) & 7u;
  let gx = gid.x + (u.tile_origin_xy & 0xFFFFu);
  let gy = gid.y + (u.tile_origin_xy >> 16u);
  var in_bounds: bool;
  if (stride_shift == 0u) {
    // Full-res pass: the write texture is exactly the canvas.
    in_bounds = gx < cw && gy < ch;
  } else {
    let dims = textureDimensions(gbuffer);
    in_bounds = gx < dims.x && gy < dims.y;
  }
  var did_reuse = false;

  if (in_bounds) {
  let coord = vec2i(i32(gx), i32(gy));
  let screen_x = gx << stride_shift;
  let screen_y = gy << stride_shift;

  // Progressive reuse: 1/16 coarser copy, iters-refine copy, 8-tap solid-guess
  if ((u.flags & FLAG_REUSE_PREV) != 0u && (gx & 3u) == 0u && (gy & 3u) == 0u) {
    let prev = textureLoad(prev_tex, vec2i(i32(gx >> 2u), i32(gy >> 2u)), 0);
    __TEX_STORE_COPY__
    did_reuse = true;
  }

  // Iters-only refine: exterior (g≥0.5 exit) is invariant when only imax grows.
  if (!did_reuse && (u.flags & FLAG_REUSE_ESCAPED) != 0u) {
    let lx = i32(screen_x);
    let ly = i32(screen_y);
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
  // Padding past the canvas: leave empty so present never samples junk.
  if (screen_x >= cw || screen_y >= ch) {
    __TEX_STORE_EMPTY__
  } else {
  // Solid-guess: if the 8 coarse perimeter taps are interior, skip PT/BLA.
  // OOB / past-canvas neighbors count as not-interior (padding exit=0).
  var did_skip = false;
  if ((u.flags & (FLAG_REUSE_PREV | FLAG_SKIP_INTERIOR)) == (FLAG_REUSE_PREV | FLAG_SKIP_INTERIOR)) {
    let prev_stride = 1u << (stride_shift + 2u);
    if (coarse_perimeter_interior(i32(gx >> 2u), i32(gy >> 2u), prev_stride, cw, ch)) {
      __TEX_STORE_EMPTY__
      did_skip = true;
      did_reuse = true;
    }
  }
  if (!did_skip) {
  // Pixel offset: Δc = 2^sigma_exp · dc (sigma.m pre-folded on CPU)
  let cx = f32(screen_x) + (0.5 - 0.5 * f32(cw));
  let cy = f32(screen_y) + (0.5 - 0.5 * f32(ch));
  let dc = u.dc_center + cx * u.dc_dx + cy * u.dc_dy;

  // Perturbation state: δ = 2^s_exp · w, Δc = 2^sigma_exp · dc, z = Z_m + δ
  var st = init_scale(u.sigma_exp, dc);
  var w = dc;
  var z_mag2 = 0.0;
  var m = 0u;
  let max_iters = u.imax;
  let orbit_last = u.orbit_len - 1u;
  var z_esc = vec2f(0.0, 0.0);
__SKIP_INIT__
  __COLOR_STATE__

  // Perturbation loop: δ_{n+1} = 2·Z_m·δ_n + δ_n^2 + Δc
  loop {
    if (n >= max_iters) {
      break;
    }

    // Renormalize: absorb |w| > 2^20 or |w| < 2^-20 into scale s_exp
    var w_mag2 = dot(w, w);
    if (!(w_mag2 <= 1.0995116e12 && w_mag2 >= 9.094947e-13)) {
      if (w_mag2 > 1.0995116e12) {
        let wm = max(abs(w.x), abs(w.y));
        if (!(wm == wm) || wm > 1e38) {
          let dm2 = cf_mag2_to_f32(cf_norm(w, st.s_exp));
          z_mag2 = max(dm2, BAILOUT_R2 * 4.0);
          z_esc = w;
          break;
        }
        let k = frexp(wm).exp;
        w = ldexp(w, vec2i(-k));
        st = make_scale(st.s_exp + k, u.sigma_exp, dc);
        w_mag2 = dot(w, w);
      } else if (!(w_mag2 == w_mag2)) {
        z_mag2 = BAILOUT_R2 * 4.0;
        z_esc = w;
        break;
      } else if (w.x != 0.0 || w.y != 0.0) {
        let wm = max(abs(w.x), abs(w.y));
        let k = frexp(wm).exp;
        let s_try = st.s_exp + k;
        if (s_try >= u.sigma_exp) {
          w = ldexp(w, vec2i(-k));
          st = make_scale(s_try, u.sigma_exp, dc);
          w_mag2 = dot(w, w);
        }
      }
    }

    // Reference orbit: Z_m
__ORBIT_READ__
    let Z_mag2 = dot(Z_hi, Z_hi);

    // Fast path (f32): bailout check, no-rebase guard, skip, PT step
    // Covers ~99.9% of iterations in both normal and deep extended modes.
    if (Z_mag2 > 1.0e-16 && m < orbit_last && st.s_exp <= 35) {
      let sw_fast = st.f32_val * w;
      let z = __Z_PLUS_SW__;
      z_mag2 = dot(z, z);
      if (z_mag2 > BAILOUT_R2) {
        z_esc = z;
        break;
      }
      var fast_no_rebase = z_mag2 > 1.0e-16 && z_mag2 < 1.0e30;
      var delta_mag2_f = 0.0;
      if (st.s_exp >= -62) {
        delta_mag2_f = dot(sw_fast, sw_fast);
        fast_no_rebase = z_mag2 > 1.0e-20 && z_mag2 < 1.0e30 && z_mag2 >= delta_mag2_f;
      }
      if (fast_no_rebase) {
__SKIP_TRY__
        // PT step (f32): w <- 2·Z·w + s·w² + (σ/s)·dc (skip s·w² when s underflows f32)
        let zw = __CMUL_Z_W__;
        var w_next = 2.0 * zw + st.dc_scaled;
__FAST_PT_W2__
        if (w_next.x != w_next.x || w_next.y != w_next.y) {
          z_mag2 = max(delta_mag2_f, BAILOUT_R2 * 4.0);
          z_esc = w;
          break;
        }
        if (w_next.x == 0.0 && w_next.y == 0.0 && st.f32_val == 0.0 && st.sigma_over_s == 0.0) {
          st = init_scale(u.sigma_exp, dc);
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

    // Slow path (cf32e): exact shared-exponent complex evaluation
__TINYZ_LOAD__
    let delta = cf_norm(w, st.s_exp);
    let sw = cf_to_f32(delta);
__TINYZ_ZFULL__
    let z_is_zero = z_c.v.x == 0.0 && z_c.v.y == 0.0;
    z_mag2 = dot(z, z);
    let zf = cf_mag2_to_f32(z_c);
    let z_mag2_bad = !(z_mag2 == z_mag2) || (z_mag2 == 0.0 && !z_is_zero);
    z_mag2 = select(z_mag2, zf, z_mag2_bad && zf > 0.0);
    z_esc = select(z, z_c.v, !(z.x == z.x && z.y == z.y) || (z.x == 0.0 && z.y == 0.0 && !z_is_zero));

    if (cf_mag2_gt_bailout(delta) && (!(z_mag2 == z_mag2) || z_mag2 > 1e30)) {
      let df = cf_mag2_to_f32(delta);
      z_mag2 = select(BAILOUT_R2 * 4.0, max(df, BAILOUT_R2 * 4.0), df == df);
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
    let z_zero = __Z_ZERO__;
    let want_rebase = (m + 1u >= u.orbit_len) || cf_mag2_lt(z_c, delta) || (z_zero && w_live);
    if (want_rebase) {
__WINNER_ON_REBASE__
      var next_s_exp = u.sigma_exp;
      if (z_is_zero) {
        w = vec2f(0.0);
      } else {
        next_s_exp = max(z_c.e, u.sigma_exp);
        let d = z_c.e - next_s_exp;
        w = select(vec2f(0.0), ldexp(z_c.v, vec2i(max(d, -126))), d >= -126);
      }
      st = make_scale(next_s_exp, u.sigma_exp, dc);
      Z_hi = vec2f(0.0);
__CLEAR_Z_LO__
__TINYZ_CLEAR_Z__
      resume_at_z1 = true;
    }

    // Escape check (cf32e): catch bailout when f32 z flushed to 0
    if (z_mag2 > BAILOUT_R2 || cf_mag2_gt_bailout(z_c)) {
      if (!(z_mag2 > BAILOUT_R2)) {
        let zf2 = cf_mag2_to_f32(z_c);
        z_mag2 = select(BAILOUT_R2 * 4.0, zf2, zf2 == zf2 && zf2 > 0.0);
      }
      break;
    }

    // PT step (cf32e): full extended-range step near critical points / post-rebase
    let need_exact_step = resume_at_z1 || st.f32_val == 0.0 || Z_mag2 < 1.0e-16;
    if (need_exact_step) {
      let dc_c = cf_norm(dc, u.sigma_exp);
      var U_c = delta;
      if (resume_at_z1) {
        U_c = z_c;
      }
      var Zw_c = cf32e(vec2f(0.0), 0);
      if (!resume_at_z1) {
        Zw_c = cf_cmul(delta, Z_c);
      }
      let two_Zw = cf32e(Zw_c.v, select(Zw_c.e + 1, 0, Zw_c.v.x == 0.0 && Zw_c.v.y == 0.0));
      let U2_c = cf_csqr(U_c);
      let next_c = cf_add(cf_add(two_Zw, U2_c), dc_c);
      if (next_c.v.x == 0.0 && next_c.v.y == 0.0) {
        st = init_scale(u.sigma_exp, dc);
        w = select(vec2f(0.0), dc, st.f32_val == 0.0);
        __COLOR_ON_STEP__
        n += 1u;
        m = select(m + 1u, 0u, resume_at_z1);
        continue;
      }
      let next_s_exp = max(next_c.e, u.sigma_exp);
      st = make_scale(next_s_exp, u.sigma_exp, dc);
      let d_next = next_c.e - next_s_exp;
      let w_next = select(vec2f(0.0), ldexp(next_c.v, vec2i(max(d_next, -126))), d_next >= -126);
      if (!(w_next.x == w_next.x && w_next.y == w_next.y)) {
        let df = cf_mag2_to_f32(delta);
        z_mag2 = select(BAILOUT_R2 * 4.0, max(df, BAILOUT_R2 * 4.0), df == df);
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
    let zw = __CMUL_Z_W__;
    let ww = cmul(w, w);
    let sw2_c = cf_norm(ww, st.s_exp);
    let dc_rel_c = cf_norm(dc, u.sigma_exp - st.s_exp);
    let w_next = cf_to_f32(cf_add(cf_add(cf_norm(2.0 * zw, 0), sw2_c), dc_rel_c));
    if (w_next.x != w_next.x || w_next.y != w_next.y) {
      let df = cf_mag2_to_f32(delta);
      z_mag2 = select(BAILOUT_R2 * 4.0, max(df, BAILOUT_R2 * 4.0), df == df);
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
  z_mag2 = select(BAILOUT_R2 * 4.0, z_mag2, z_mag2 == z_mag2);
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

// ─── Unscaled native f32 helpers & compute body (ext = false) ────────────────

const F32_HELPERS = /* wgsl */ `
struct F32Scale {
  f32_val: f32,
};

// Monotonic u32 key for |delta|² in encodeR2Key order, handling |delta| down to ~2^-126.
fn delta_r2_key_f32(w: vec2f, d_mag2: f32) -> u32 {
  if (d_mag2 >= 1.1754944e-38) {
    if (d_mag2 >= 1e35) {
      return 0xffffffffu;
    }
    return ((bitcast<u32>(d_mag2) + 2u) >> 7u) + 0x7f810000u;
  }
  if (w.x == 0.0 && w.y == 0.0) {
    return 0u;
  }
  let ws = w * 1.8446744e19; // * 2^64
  let dm2 = dot(ws, ws);
  if (!(dm2 >= 1.1754944e-38)) {
    return 0u;
  }
  return ((bitcast<u32>(dm2) + 2u) >> 7u) + 0x7f010000u; // (32768 - 127 - 128) << 16
}
`;

const BLA_TRY_F32 = /* wgsl */ `
    if (skip_M > 0u && (m & skip_align_mask) == 0u) {
      let dkey = delta_r2_key_f32(w, d_mag2);
      if (dkey < skip_max_r2_key) {
        let b = lookup_bla(m, dkey, max_iters - n, skip_L, skip_M, skip_min_l, skip_payload_base);
        if (b.ok != 0u) {
          let A = vec2f(b.ax, b.ay);
          let B = vec2f(b.bx, b.by);
          let w_next = cmul(A, w) + cmul(B, dc);
          if (!(w_next.x == w_next.x && w_next.y == w_next.y)) {
            z_mag2 = max(d_mag2, BAILOUT_R2 * 4.0);
            z_esc = w;
            break;
          }
          __COLOR_ON_BLA__
          w = w_next;
          n += b.l;
          m += b.l;
          continue;
        }
      }
    }
`;

const BQA_TRY_F32 = /* wgsl */ `
    if (skip_M > 0u && (m & skip_align_mask) == 0u) {
      let dkey = delta_r2_key_f32(w, d_mag2);
      if (dkey < skip_max_r2_key) {
        let b = lookup_bqa(m, dkey, max_iters - n, skip_L, skip_M, skip_min_l, skip_payload_base);
        if (b.ok != 0u) {
          let A = vec2f(b.ax, b.ay);
          let B = vec2f(b.bx, b.by);
          let Q = vec2f(b.qx, b.qy);
          // (Q·w)·w avoids w² underflow when |w| < 2^-63 and |Q| is large
          let w_next = cmul(A, w) + cmul(cmul(Q, w), w) + cmul(B, dc);
          if (!(w_next.x == w_next.x && w_next.y == w_next.y)) {
            z_mag2 = max(d_mag2, BAILOUT_R2 * 4.0);
            z_esc = w;
            break;
          }
          __COLOR_ON_BQA__
          w = w_next;
          n += b.l;
          m += b.l;
          continue;
        }
      }
    }
`;

/**
 * Lean unscaled native f32 perturbation kernel (scale >= EXTENDED_SCALE_THRESHOLD, !tinyz).
 * No ScaleState, no per-step renormalization, no cf32e slow path -> minimal VGPR footprint.
 */
const COMPUTE_F32_BODY = /* wgsl */ `
__WINNER_WG__
@compute @workgroup_size(8, 8)
fn cs_main(
__WINNER_CS_PARAMS__
) {
__WINNER_INIT__
  var n: u32 = 0u;
__WINNER_STATE__
  let cw = max(u.canvas_wh & 0xFFFFu, 1u);
  let ch = max(u.canvas_wh >> 16u, 1u);
  let stride_shift = (u.flags >> STRIDE_SHIFT_BITS) & 7u;
  let gx = gid.x + (u.tile_origin_xy & 0xFFFFu);
  let gy = gid.y + (u.tile_origin_xy >> 16u);
  var in_bounds: bool;
  if (stride_shift == 0u) {
    in_bounds = gx < cw && gy < ch;
  } else {
    let dims = textureDimensions(gbuffer);
    in_bounds = gx < dims.x && gy < dims.y;
  }
  var did_reuse = false;

  if (in_bounds) {
  let coord = vec2i(i32(gx), i32(gy));
  let screen_x = gx << stride_shift;
  let screen_y = gy << stride_shift;

  if ((u.flags & FLAG_REUSE_PREV) != 0u && (gx & 3u) == 0u && (gy & 3u) == 0u) {
    let prev = textureLoad(prev_tex, vec2i(i32(gx >> 2u), i32(gy >> 2u)), 0);
    __TEX_STORE_COPY__
    did_reuse = true;
  }

  if (!did_reuse && (u.flags & FLAG_REUSE_ESCAPED) != 0u) {
    let lx = i32(screen_x);
    let ly = i32(screen_y);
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
  if (screen_x >= cw || screen_y >= ch) {
    __TEX_STORE_EMPTY__
  } else {
  var did_skip = false;
  if ((u.flags & (FLAG_REUSE_PREV | FLAG_SKIP_INTERIOR)) == (FLAG_REUSE_PREV | FLAG_SKIP_INTERIOR)) {
    let prev_stride = 1u << (stride_shift + 2u);
    if (coarse_perimeter_interior(i32(gx >> 2u), i32(gy >> 2u), prev_stride, cw, ch)) {
      __TEX_STORE_EMPTY__
      did_skip = true;
      did_reuse = true;
    }
  }
  if (!did_skip) {
  let cx = f32(screen_x) + (0.5 - 0.5 * f32(cw));
  let cy = f32(screen_y) + (0.5 - 0.5 * f32(ch));
  let dc = ldexp(u.dc_center + cx * u.dc_dx + cy * u.dc_dy, vec2i(u.sigma_exp));

  let st = F32Scale(1.0);
  var w = dc;
  var z_mag2 = 0.0;
  var m = 0u;
  let max_iters = u.imax;
  let orbit_last = u.orbit_len - 1u;
  var z_esc = vec2f(0.0, 0.0);
__SKIP_INIT__
  __COLOR_STATE__

  loop {
    if (n >= max_iters) {
      break;
    }

__ORBIT_READ__
    let z = __Z_PLUS_W__;
    z_mag2 = dot(z, z);
    if (z_mag2 > BAILOUT_R2 || !(z_mag2 == z_mag2)) {
      z_esc = z;
      break;
    }

    let d_mag2 = dot(w, w);
    var want_rebase = (m >= orbit_last) || (z_mag2 < d_mag2) || (__Z_ZERO__ && (w.x != 0.0 || w.y != 0.0));
    if (!want_rebase && d_mag2 == 0.0 && z_mag2 == 0.0 && (w.x != 0.0 || w.y != 0.0)) {
      let zs = z * 1.8446744e19;
      let ws = w * 1.8446744e19;
      want_rebase = dot(zs, zs) < dot(ws, ws);
    }

    if (want_rebase) {
__WINNER_ON_REBASE__
      let ww = vec2f(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y);
      w = ww + dc;
      if (!(w.x == w.x && w.y == w.y)) {
        z_mag2 = BAILOUT_R2 * 4.0;
        z_esc = z;
        break;
      }
      __COLOR_ON_STEP__
      n += 1u;
      m = 0u;
      continue;
    }

__SKIP_TRY__

    let zw = __CMUL_Z_W__;
    let ww = vec2f(w.x * w.x - w.y * w.y, 2.0 * w.x * w.y);
    let w_next = 2.0 * zw + ww + dc;
    if (!(w_next.x == w_next.x && w_next.y == w_next.y)) {
      z_mag2 = max(d_mag2, BAILOUT_R2 * 4.0);
      z_esc = w;
      break;
    }
    w = w_next;
    __COLOR_ON_STEP__
    n += 1u;
    m += 1u;
  }

  z_mag2 = min(z_mag2, 1e30);
  z_mag2 = select(BAILOUT_R2 * 4.0, z_mag2, z_mag2 == z_mag2);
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

// ─── Orbit layout snippets (vec4f double-single vs vec2f single-f32) ───────────

const ORBIT_DECL_DS = /* wgsl */ `// Double-single orbit: xy = Z_hi, zw = Z_lo (Z ≈ Z_hi + Z_lo, ~48 bits in 2·Z·w).
@group(2) @binding(0) var<storage, read> orbit: array<vec4f>;`;

const ORBIT_DECL_F32 = /* wgsl */ `// Single-precision orbit: Z_hi only (8 B/step).
@group(2) @binding(0) var<storage, read> orbit: array<vec2f>;`;

const ORBIT_READ_DS = /* wgsl */ `    let ref_ds = orbit[min(m, orbit_last)];
    var Z_hi = ref_ds.xy;
    var Z_lo = ref_ds.zw;`;

const ORBIT_READ_F32 = /* wgsl */ `    var Z_hi = orbit[min(m, orbit_last)];`;

/** Default reference Z: double-single Z_hi + Z_lo, no packed tiny-Z decode. */
const PLAIN_LOAD_DS = /* wgsl */ `
    let w_live = w_mag2 > 0.0;
    let Z_c = cf_add(cf_norm(Z_hi, 0), cf_norm(Z_lo, 0));
`;

const PLAIN_LOAD_F32 = /* wgsl */ `
    let w_live = w_mag2 > 0.0;
    let Z_c = cf_norm(Z_hi, 0);
`;

const PLAIN_ZFULL_DS = /* wgsl */ `
    var z = Z_hi + (Z_lo + sw);
    let z_c = cf_add(Z_c, delta);
`;

const PLAIN_ZFULL_F32 = /* wgsl */ `
    var z = Z_hi + sw;
    let z_c = cf_add(Z_c, delta);
`;

const PLAIN_CLEAR_Z = '';

const BQA_Q_TERM_EXT = /* wgsl */ `            if (st.f32_val != 0.0) {
              let ww = vec2f(w.x * w.x - w.y * w.y, 2.0 * w.x * w.y);
              aw += cmul(vec2f(b.qx, b.qy), ww) * st.f32_val;
            }`;

const BQA_Q_TERM_F32 = /* wgsl */ `            {
              let ww = vec2f(w.x * w.x - w.y * w.y, 2.0 * w.x * w.y);
              aw += cmul(vec2f(b.qx, b.qy), ww) * st.f32_val;
            }`;

const FAST_PT_W2_EXT = /* wgsl */ `        if (st.f32_val != 0.0) {
          let ww = vec2f(w.x * w.x - w.y * w.y, 2.0 * w.x * w.y);
          w_next += st.f32_val * ww;
        }`;

const FAST_PT_W2_F32 = /* wgsl */ `        {
          let ww = vec2f(w.x * w.x - w.y * w.y, 2.0 * w.x * w.y);
          w_next += st.f32_val * ww;
        }`;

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

function assembleComputeBody(color, { ext = false, algo = 'BQA', tinyz = false, orbitDs = true } = {}) {
  const stores = formatStoreHelpers(color.format);
  const ds = !!(orbitDs || tinyz);
  const skipInit = algo === 'BQA' ? BQA_INIT : (algo === 'BLA' ? BLA_INIT : '');
  if (!ext) {
    const skipTryF32 = algo === 'BQA' ? BQA_TRY_F32 : (algo === 'BLA' ? BLA_TRY_F32 : '');
    return COMPUTE_F32_BODY
      .replaceAll('__ORBIT_READ__', ds ? ORBIT_READ_DS : ORBIT_READ_F32)
      .replaceAll('__Z_PLUS_W__', ds ? 'Z_hi + (Z_lo + w)' : 'Z_hi + w')
      .replaceAll('__CMUL_Z_W__', ds ? 'cmul_ds(Z_hi, Z_lo, w)' : 'cmul(Z_hi, w)')
      .replaceAll('__Z_ZERO__', ds ? 'Z_hi.x == 0.0 && Z_hi.y == 0.0 && Z_lo.x == 0.0 && Z_lo.y == 0.0' : 'Z_hi.x == 0.0 && Z_hi.y == 0.0')
      .replaceAll('__SKIP_INIT__', skipInit)
      .replaceAll('__SKIP_TRY__', skipTryF32)
      .replaceAll('__COLOR_STATE__', color.stateInit || '')
      .replaceAll('__COLOR_ON_BLA__', color.onBla || '')
      .replaceAll('__COLOR_ON_BQA__', color.onBqa || color.onBla || '')
      .replaceAll('__COLOR_ON_STEP__', color.onStep || '')
      .replaceAll('__COLOR_WRITE__', color.writeResult || '')
      .replaceAll('__TEX_STORE_EMPTY__', stores.storeEmpty)
      .replaceAll('__TEX_STORE_COPY__', stores.storeCopy);
  }
  const skipTry = (algo === 'BQA' ? BQA_TRY : (algo === 'BLA' ? BLA_TRY : ''))
    .replaceAll('__BQA_Q_TERM__', BQA_Q_TERM_EXT);
  return COMPUTE_BODY
    .replaceAll('__ORBIT_READ__', ds ? ORBIT_READ_DS : ORBIT_READ_F32)
    .replaceAll('__Z_PLUS_SW__', ds ? 'Z_hi + (Z_lo + sw_fast)' : 'Z_hi + sw_fast')
    .replaceAll('__CMUL_Z_W__', ds ? 'cmul_ds(Z_hi, Z_lo, w)' : 'cmul(Z_hi, w)')
    .replaceAll('__Z_ZERO__', ds ? 'Z_hi.x == 0.0 && Z_hi.y == 0.0 && Z_lo.x == 0.0 && Z_lo.y == 0.0' : 'Z_hi.x == 0.0 && Z_hi.y == 0.0')
    .replaceAll('__CLEAR_Z_LO__', ds ? '      Z_lo = vec2f(0.0);' : '')
    .replaceAll('__FAST_PT_W2__', FAST_PT_W2_EXT)
    .replaceAll('__TINYZ_LOAD__', tinyz ? TINYZ_LOAD : (ds ? PLAIN_LOAD_DS : PLAIN_LOAD_F32))
    .replaceAll('__TINYZ_ZFULL__', tinyz ? TINYZ_ZFULL : (ds ? PLAIN_ZFULL_DS : PLAIN_ZFULL_F32))
    .replaceAll('__TINYZ_CLEAR_Z__', tinyz ? TINYZ_CLEAR_Z : PLAIN_CLEAR_Z)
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
  { ext = false, scout = false, algo = 'BQA', tinyz = false, orbitDs = true, format = 'rgba16float' } = {},
) {
  const ds = !!(orbitDs || tinyz);
  const skipBind = algo === 'BQA' ? BQA_BIND : (algo === 'BLA' ? BLA_BIND : '');
  const skipFuncs = algo === 'BQA' ? BQA_FUNCS : (algo === 'BLA' ? BLA_FUNCS : '');
  const gfmt = format === 'rg16float' ? 'rg16float' : 'rgba16float';
  const head = COMPUTE_HEAD
    .replaceAll('__ORBIT_DECL__', ds ? ORBIT_DECL_DS : ORBIT_DECL_F32)
    .replaceAll('__SKIP_BIND__', skipBind)
    .replaceAll('__GBUFFER_FORMAT__', gfmt);
  const body = assembleComputeBody(color, { ext, algo, tinyz, orbitDs: ds });
  const helpers = ext ? (arith + SCALE_HELPERS) : F32_HELPERS;
  const raw = COMPUTE_PRELUDE + head + helpers + skipFuncs + body;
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
 * @param {{ ext?: boolean, scout?: boolean, algo?: 'PT'|'BLA'|'BQA', bla?: boolean, tinyz?: boolean, orbitDs?: boolean, format?: 'rg16float'|'rgba16float' }} [opts]
 */
export function buildComputeVariant(
  coloringId = DEFAULT_COLORING,
  optsIn = {},
) {
  const color = resolveColoring(coloringId);
  const ext = !!optsIn.ext;
  const tinyz = !!(ext && optsIn.tinyz);
  const orbitDs = tinyz || optsIn.orbitDs !== false;
  const algo = normalizeShaderAlgo(optsIn);
  const format = resolveStorageFormat(optsIn.format, color);
  const opts = {
    ext,
    scout: !!optsIn.scout,
    algo,
    tinyz,
    orbitDs,
    format,
  };
  return buildComputeShader(arithFor(opts), color, opts);
}

/**
 * Build compute (f32 + f32e) and present WGSL for one coloring mode across PT, BLA, and BQA.
 * `tinyz` splices tinyz.wgsl.js (packed |Z| < 2^-124). Off by default.
 * @param {string} [coloringId]
 * @param {{ tinyz?: boolean, orbitDs?: boolean, format?: 'rg16float' | 'rgba16float' }} [opts]
 */
export function buildShaders(coloringId = DEFAULT_COLORING, { tinyz = false, orbitDs = true, format } = {}) {
  const pres = buildPresentShader(coloringId, { format });
  const mk = (opts) => buildComputeVariant(coloringId, { ...opts, tinyz, orbitDs, format: pres.format });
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
  const mk = (opts) => buildComputeVariant(coloringId, { ...opts, ext: true, tinyz: true, orbitDs: true });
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
