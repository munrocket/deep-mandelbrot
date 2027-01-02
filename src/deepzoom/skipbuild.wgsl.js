/**
 * WebGPU compute shaders for building BLA (24 B/entry) and BQA (32 B/entry)
 * power-of-2 skip tables directly on GPU from the uploaded `orbit` buffer.
 *
 * Output layout in `bla_table: array<u32>` matches CPU `perturbation.js` bit-for-bit:
 *   Header  (68 u32):           [L, M, minLevel, entryCount, offsets[0..60], algo, 0, max_r2_key]
 *   Probes  (entryCount × 2u):  [l_u32, r2_key_u32]
 *   Payload (entryCount × P):   BLA P=4 [Ax, Ay, Bx, By] | BQA P=6 [Ax, Ay, Bx, By, Qx, Qy]
 *
 * Architecture:
 *   1. `cs_build_tiles` (@workgroup_size(128), TILE_SIZE = 256 leaves/workgroup):
 *      Reads `orbit` once, fuses Level 0→1 in registers, reduces Levels 2..8 in
 *      workgroup shared memory (< 7.5 KiB), writes packed entries directly to
 *      `bla_table`, and emits block roots to `root_scratch` (when L > 8).
 *   2. `cs_merge_roots` (@workgroup_size(64)):
 *      Merges `ceil(M / 256)` block roots across Levels 9..L (ping-pong inside
 *      `root_scratch`) and writes packed entries to `bla_table`.
 *
 * Positive validity radii (`R`, `rLin`) and `cAbs` use normalized `(m: f32, e: i32)`
 * extended-exponent scalars (`fe`), supporting scales down to 1e-1000+ without f32
 * underflow and encoding `r2_key` identically to CPU `encodeR2Key`.
 */

const SKIP_BUILD_COMMON = /* wgsl */ `
const SKIP_HEADER_U32: u32 = 68u;
const TILE_SHIFT: u32 = 8u;
const TILE_SIZE: u32 = 256u;
const TILE_HALF: u32 = 128u;
const OCT_K: f32 = 0.4142135623730951;
const BLA_MAX_AB: f32 = 1.0e18;
const BQA_MAX_Q: f32 = 1.0e14;
const INV_1_125: f32 = 0.8888888888888888;

struct BuildParams {
  M: u32,
  L: u32,
  min_level: u32,
  entry_count: u32,
  eps: f32,
  c_abs_m: f32,
  c_abs_e: i32,
  use_c_abs: u32,
  // Stage 1 / Stage 2 dispatch parameters
  level: u32,
  src_width: u32,
  dst_width: u32,
  src_base: u32,
  dst_base: u32,
  pack_base: u32,
  prune_single: u32,
  wg_stride: u32,
};

struct fe {
  m: f32,
  e: i32,
};

fn fe_zero() -> fe {
  return fe(0.0, 0);
}

fn fe_from_f32(x: f32) -> fe {
  if (!(x > 0.0)) {
    return fe(0.0, 0);
  }
  let r = frexp(x);
  return fe(r.fract, r.exp);
}

fn fe_mul_f32(a: fe, b: f32) -> fe {
  if (!(a.m > 0.0) || !(b > 0.0)) {
    return fe(0.0, 0);
  }
  let rb = frexp(b);
  let r = frexp(a.m * rb.fract);
  return fe(r.fract, a.e + rb.exp + r.exp);
}

fn fe_div_f32(a: fe, b: f32) -> fe {
  if (!(a.m > 0.0) || !(b > 0.0)) {
    return fe(0.0, 0);
  }
  let rb = frexp(b);
  let r = frexp(a.m / rb.fract);
  return fe(r.fract, a.e - rb.exp + r.exp);
}

fn fe_sub_pos(a: fe, b: fe) -> fe {
  if (!(a.m > 0.0)) {
    return fe(0.0, 0);
  }
  if (!(b.m > 0.0)) {
    return a;
  }
  let diff = a.e - b.e;
  if (diff > 30) {
    return a;
  }
  if (diff < -1) {
    return fe(0.0, 0);
  }
  var d: f32;
  if (diff >= 0) {
    d = a.m - ldexp(b.m, -diff);
    if (!(d > 0.0)) {
      return fe(0.0, 0);
    }
    let r = frexp(d);
    return fe(r.fract, a.e + r.exp);
  }
  d = ldexp(a.m, diff) - b.m;
  if (!(d > 0.0)) {
    return fe(0.0, 0);
  }
  let r = frexp(d);
  return fe(r.fract, b.e + r.exp);
}

fn fe_lt(a: fe, b: fe) -> bool {
  if (!(a.m > 0.0)) {
    return b.m > 0.0;
  }
  if (!(b.m > 0.0)) {
    return false;
  }
  if (a.e != b.e) {
    return a.e < b.e;
  }
  return a.m < b.m;
}

fn fe_min(a: fe, b: fe) -> fe {
  if (fe_lt(a, b)) {
    return a;
  }
  return b;
}

fn fe_sqrt_ratio(num: f32, den: f32) -> fe {
  if (!(num > 0.0) || !(den > 0.0)) {
    return fe(0.0, 0);
  }
  let rn = frexp(num);
  let rd = frexp(den);
  let de = rn.exp - rd.exp;
  let odd = (de & 1) != 0;
  let q = (rn.fract / rd.fract) * select(1.0, 2.0, odd);
  let s = sqrt(q);
  let rs = frexp(s);
  let half_e = (de - select(0, 1, odd)) >> 1u;
  return fe(rs.fract, half_e + rs.exp);
}

// Conservative round-down monotonic u32 key for r², matching CPU encodeR2Key.
fn encode_r2_key_fe(r: fe) -> u32 {
  if (!(r.m > 0.0)) {
    return 0u;
  }
  let m2 = r.m * r.m;
  let raw_bits = bitcast<u32>(m2);
  let bits = raw_bits - 1u;
  let e_m2 = i32(bits >> 23u) - 127;
  let eb = r.e * 2 + e_m2 + 32768;
  if (eb <= 0) {
    return 0u;
  }
  if (eb >= 65535) {
    return 0xfffffffeu;
  }
  let mant16 = (bits >> 7u) & 0xffffu;
  return (u32(eb) << 16u) | mant16;
}

fn oct_norm(x: f32, y: f32) -> f32 {
  let ax = abs(x);
  let ay = abs(y);
  return select(ay + OCT_K * ax, ax + OCT_K * ay, ax > ay);
}

fn hypot_safe(x: f32, y: f32) -> f32 {
  let ax = abs(x);
  let ay = abs(y);
  let hi = max(ax, ay);
  if (!(hi > 1.0e-30)) {
    return 0.0;
  }
  if (hi > 1.0e-18 && hi < 1.0e18) {
    return sqrt(x * x + y * y);
  }
  let lo = min(ax, ay) / hi;
  return hi * sqrt(1.0 + lo * lo);
}

@group(0) @binding(0) var<uniform> u: BuildParams;
__ORBIT_DECL__
@group(0) @binding(2) var<storage, read_write> bla_table: array<u32>;
@group(0) @binding(3) var<storage, read_write> root_scratch: array<Node>;
@group(0) @binding(4) var<storage, read_write> max_key_buf: atomic<u32>;
`;

const BLA_NODE_AND_OPS = /* wgsl */ `
struct Node {
  ax: f32,
  ay: f32,
  bx: f32,
  by: f32,
  r_m: f32,
  r_e: i32,
  a_abs: f32,
  b_abs: f32,
  l: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

fn empty_node() -> Node {
  return Node(0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0u, 0u, 0u, 0u);
}

fn make_leaf(gi: u32) -> Node {
  if (gi >= u.M) {
    return empty_node();
  }
  let z = __ORBIT_LOAD__;
  let ax = 2.0 * z.x;
  let ay = 2.0 * z.y;
  let a_abs = hypot_safe(ax, ay);
  if (!(a_abs > 1.0e-30)) {
    return empty_node();
  }
  var r = fe_from_f32(u.eps * a_abs);
  if (u.use_c_abs != 0u) {
    let c_abs = fe(u.c_abs_m, u.c_abs_e);
    r = fe_sub_pos(r, fe_div_f32(c_abs, a_abs));
  }
  if (!(r.m > 0.0)) {
    return empty_node();
  }
  return Node(ax, ay, 1.0, 0.0, r.m, r.e, a_abs, 1.0, 1u, 0u, 0u, 0u);
}

fn merge_nodes(x: Node, y: Node, can_merge: bool, prune_single: bool) -> Node {
  if (x.l == 0u) {
    return empty_node();
  }
  if (can_merge && y.l != 0u) {
    let ax = y.ax * x.ax - y.ay * x.ay;
    let ay = y.ax * x.ay + y.ay * x.ax;
    let bx = y.ax * x.bx - y.ay * x.by + y.bx;
    let by = y.ax * x.by + y.ay * x.bx + y.by;
    if (abs(ax) <= BLA_MAX_AB && abs(ay) <= BLA_MAX_AB && abs(bx) <= BLA_MAX_AB && abs(by) <= BLA_MAX_AB) {
      var r = fe(x.r_m, x.r_e);
      if (x.a_abs > 0.0) {
        var ry = fe(y.r_m, y.r_e);
        if (u.use_c_abs != 0u) {
          let xbc = fe_mul_f32(fe(u.c_abs_m, u.c_abs_e), x.b_abs);
          ry = fe_sub_pos(ry, xbc);
        }
        let r_from_y = fe_div_f32(ry, x.a_abs);
        r = fe_min(r, r_from_y);
      }
      if (r.m > 0.0) {
        let a_abs = x.a_abs * y.a_abs;
        let b_abs = select(0.0, oct_norm(bx, by), u.use_c_abs != 0u);
        return Node(ax, ay, bx, by, r.m, r.e, a_abs, b_abs, x.l + y.l, 0u, 0u, 0u);
      }
    }
  }
  if (prune_single && x.l <= 1u) {
    return empty_node();
  }
  return x;
}

fn pack_node(idx: u32, node: Node, payload_base: u32) -> u32 {
  let po = SKIP_HEADER_U32 + idx * 2u;
  if (node.l == 0u) {
    bla_table[po] = 0u;
    bla_table[po + 1u] = 0u;
    return 0u;
  }
  let key = encode_r2_key_fe(fe(node.r_m, node.r_e));
  if (key == 0u) {
    bla_table[po] = 0u;
    bla_table[po + 1u] = 0u;
    return 0u;
  }
  bla_table[po] = node.l;
  bla_table[po + 1u] = key;
  let fo = payload_base + idx * 4u;
  bla_table[fo] = bitcast<u32>(node.ax);
  bla_table[fo + 1u] = bitcast<u32>(node.ay);
  bla_table[fo + 2u] = bitcast<u32>(node.bx);
  bla_table[fo + 3u] = bitcast<u32>(node.by);
  return key;
}
`;

const BQA_NODE_AND_OPS = /* wgsl */ `
struct Node {
  ax: f32,
  ay: f32,
  bx: f32,
  by: f32,
  qx: f32,
  qy: f32,
  r_m: f32,
  r_e: i32,
  rlin_m: f32,
  rlin_e: i32,
  a_abs: f32,
  b_abs: f32,
  q_abs: f32,
  l: u32,
  _p0: u32,
  _p1: u32,
};

fn empty_node() -> Node {
  return Node(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0, 0.0, 0.0, 0.0, 0u, 0u, 0u);
}

fn make_leaf(gi: u32) -> Node {
  if (gi >= u.M) {
    return empty_node();
  }
  let z = __ORBIT_LOAD__;
  let ax = 2.0 * z.x;
  let ay = 2.0 * z.y;
  let a_abs = hypot_safe(ax, ay);
  if (!(a_abs > 1.0e-30)) {
    return empty_node();
  }
  var r_val = fe_from_f32(0.125 * a_abs);
  var r_lin = fe_from_f32(u.eps * a_abs);
  if (u.use_c_abs != 0u) {
    let c_div_a = fe_div_f32(fe(u.c_abs_m, u.c_abs_e), a_abs);
    r_val = fe_sub_pos(r_val, c_div_a);
    r_lin = fe_sub_pos(r_lin, c_div_a);
  }
  if (!(r_val.m > 0.0)) {
    return empty_node();
  }
  return Node(ax, ay, 1.0, 0.0, 1.0, 0.0, r_val.m, r_val.e, r_lin.m, r_lin.e, a_abs, 1.0, 1.0, 1u, 0u, 0u);
}

fn merge_nodes(x: Node, y: Node, can_merge: bool, prune_single: bool) -> Node {
  if (x.l == 0u) {
    return empty_node();
  }
  if (can_merge && y.l != 0u) {
    let ax = y.ax * x.ax - y.ay * x.ay;
    let ay = y.ax * x.ay + y.ay * x.ax;
    let bx = y.ax * x.bx - y.ay * x.by + y.bx;
    let by = y.ax * x.by + y.ay * x.bx + y.by;
    if (abs(ax) <= BLA_MAX_AB && abs(ay) <= BLA_MAX_AB && abs(bx) <= BLA_MAX_AB && abs(by) <= BLA_MAX_AB) {
      let a_abs = x.a_abs * y.a_abs;
      var b_abs = 0.0;
      var b_abs_lo = 0.0;
      if (u.use_c_abs != 0u) {
        let abx = abs(bx);
        let aby = abs(by);
        if (abx > aby) {
          b_abs = abx + OCT_K * aby;
          b_abs_lo = abx;
        } else {
          b_abs = aby + OCT_K * abx;
          b_abs_lo = aby;
        }
      }
      let c_abs = fe(u.c_abs_m, u.c_abs_e);
      var xbc = fe_zero();
      if (u.use_c_abs != 0u) {
        xbc = fe_mul_f32(c_abs, x.b_abs);
      }

      // Exact running linear-BLA validity radius (guarantees R_BQA >= R_BLA at every level).
      var r_lin = fe(x.rlin_m, x.rlin_e);
      if (r_lin.m > 0.0) {
        let y_rlin = fe(y.rlin_m, y.rlin_e);
        if (!(y_rlin.m > 0.0)) {
          r_lin = fe_zero();
        } else if (x.a_abs > 0.0) {
          let rl_y = fe_div_f32(fe_sub_pos(y_rlin, xbc), x.a_abs);
          r_lin = fe_min(r_lin, rl_y);
        }
      }

      let ax2x = x.ax * x.ax - x.ay * x.ay;
      let ax2y = 2.0 * x.ax * x.ay;
      var qx = y.ax * x.qx - y.ay * x.qy + (y.qx * ax2x - y.qy * ax2y);
      var qy = y.ax * x.qy + y.ay * x.qx + (y.qx * ax2y + y.qy * ax2x);

      var quad_cross_ok = true;
      if (u.use_c_abs != 0u) {
        let t1 = fe_mul_f32(fe_mul_f32(c_abs, 2.0 * y.q_abs), x.b_abs);
        let rhs1 = fe_from_f32(u.eps * y.a_abs);
        let t2 = fe_mul_f32(fe_mul_f32(fe_mul_f32(c_abs, y.q_abs), x.b_abs), x.b_abs);
        let rhs2 = fe_from_f32(u.eps * b_abs_lo);
        quad_cross_ok = !fe_lt(rhs1, t1) && !fe_lt(rhs2, t2);
      }
      let quad_ok = abs(qx) <= BQA_MAX_Q && abs(qy) <= BQA_MAX_Q && quad_cross_ok;
      var q_abs = 0.0;
      var r = fe_zero();

      if (quad_ok) {
        r = fe(x.r_m, x.r_e);
        if (x.q_abs > 0.0) {
          let r_sub = fe_div_f32(fe_from_f32(0.125 * x.a_abs), x.q_abs);
          r = fe_min(r, r_sub);
        }
        if (x.a_abs > 0.0) {
          let ry = fe(y.r_m, y.r_e);
          let r_from_y = fe_mul_f32(fe_div_f32(fe_sub_pos(ry, xbc), x.a_abs), INV_1_125);
          r = fe_min(r, r_from_y);
        }
        if (y.q_abs > 0.0 && x.q_abs > 0.0) {
          let r_cubic = fe_sqrt_ratio(u.eps * y.a_abs, 2.0 * y.q_abs * x.q_abs);
          r = fe_min(r, r_cubic);
        }
        q_abs = oct_norm(qx, qy);
        if (q_abs > 0.0 && (fe_lt(r, fe(0.5, -99)) || q_abs > 1.0e24 * a_abs)) {
          let r_cap = fe_div_f32(fe_from_f32(u.eps * a_abs), q_abs);
          r = fe_min(r, r_cap);
        }
        if (fe_lt(r, r_lin)) {
          qx = 0.0;
          qy = 0.0;
          q_abs = 0.0;
          r = r_lin;
        }
      } else {
        qx = 0.0;
        qy = 0.0;
        q_abs = 0.0;
        var lin_cross_ok = true;
        if (u.use_c_abs != 0u) {
          let t1 = fe_mul_f32(fe_mul_f32(c_abs, y.q_abs), x.b_abs);
          let rhs1 = fe_from_f32(u.eps * y.a_abs);
          lin_cross_ok = !fe_lt(rhs1, t1);
        }
        if (lin_cross_ok) {
          r = fe(x.r_m, x.r_e);
          if (x.q_abs > 0.0) {
            r = fe_min(r, fe_div_f32(fe_from_f32(u.eps * x.a_abs), x.q_abs));
          }
          if (x.a_abs > 0.0) {
            let ry = fe(y.r_m, y.r_e);
            r = fe_min(r, fe_div_f32(fe_sub_pos(ry, xbc), x.a_abs));
            if (y.q_abs > 0.0) {
              r = fe_min(r, fe_div_f32(fe_div_f32(fe_from_f32(u.eps * y.a_abs), x.a_abs), y.q_abs));
            }
          }
        }
        if (fe_lt(r, r_lin)) {
          r = r_lin;
        }
      }

      if (r.m > 0.0) {
        return Node(ax, ay, bx, by, qx, qy, r.m, r.e, r_lin.m, r_lin.e, a_abs, b_abs, q_abs, x.l + y.l, 0u, 0u);
      }
    }
  }
  if (prune_single && x.l <= 1u) {
    return empty_node();
  }
  return x;
}

fn pack_node(idx: u32, node: Node, payload_base: u32) -> u32 {
  let po = SKIP_HEADER_U32 + idx * 2u;
  if (node.l == 0u) {
    bla_table[po] = 0u;
    bla_table[po + 1u] = 0u;
    return 0u;
  }
  let key = encode_r2_key_fe(fe(node.r_m, node.r_e));
  if (key == 0u) {
    bla_table[po] = 0u;
    bla_table[po + 1u] = 0u;
    return 0u;
  }
  bla_table[po] = node.l;
  bla_table[po + 1u] = key;
  let fo = payload_base + idx * 6u;
  bla_table[fo] = bitcast<u32>(node.ax);
  bla_table[fo + 1u] = bitcast<u32>(node.ay);
  bla_table[fo + 2u] = bitcast<u32>(node.bx);
  bla_table[fo + 3u] = bitcast<u32>(node.by);
  bla_table[fo + 4u] = bitcast<u32>(node.qx);
  bla_table[fo + 5u] = bitcast<u32>(node.qy);
  return key;
}
`;

const SKIP_BUILD_KERNELS = /* wgsl */ `
var<workgroup> wg_nodes: array<Node, 128>;
var<workgroup> wg_max_key: atomic<u32>;

@compute @workgroup_size(128)
fn cs_build_tiles(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_index) tid: u32,
) {
  let blk = wid.y * u.wg_stride + wid.x;
  let num_blocks = (u.M + TILE_SIZE - 1u) >> TILE_SHIFT;
  if (blk >= num_blocks) {
    return;
  }
  if (tid == 0u) {
    atomicStore(&wg_max_key, 0u);
  }

  let start = blk * TILE_SIZE;
  let rem_m = u.M - start;
  let blk_m = min(rem_m, TILE_SIZE);
  let payload_base = SKIP_HEADER_U32 + u.entry_count * 2u;
  let prune = u.prune_single != 0u;
  var local_max = 0u;

  // Fused Level 0 -> Level 1
  let i0 = tid * 2u;
  let i1 = i0 + 1u;
  let w1 = (blk_m + 1u) >> 1u;

  var n1 = empty_node();
  if (tid < w1) {
    let x0 = make_leaf(start + i0);
    var y0 = empty_node();
    let has_y0 = i1 < blk_m;
    if (has_y0) {
      y0 = make_leaf(start + i1);
    }
    if (u.min_level == 0u) {
      let base0 = bla_table[4u];
      let k0 = pack_node(base0 + start + i0, x0, payload_base);
      local_max = max(local_max, k0);
      if (has_y0) {
        let k1 = pack_node(base0 + start + i1, y0, payload_base);
        local_max = max(local_max, k1);
      }
    }
    let can_m1 = (x0.l == 1u) && has_y0 && (i1 + 1u < rem_m);
    n1 = merge_nodes(x0, y0, can_m1, prune);
    if (u.min_level <= 1u) {
      let base1 = bla_table[5u] + blk * TILE_HALF;
      let k = pack_node(base1 + tid, n1, payload_base);
      local_max = max(local_max, k);
    }
  }
  wg_nodes[tid] = n1;

  let tile_l = min(u.L, TILE_SHIFT);
  var w = w1;
  for (var lv = 2u; lv <= tile_l; lv++) {
    workgroupBarrier();
    let dst_w = (w + 1u) >> 1u;
    let shift = lv - 1u;
    let span = 1u << shift;
    var merged = empty_node();
    if (tid < dst_w) {
      let mx = tid * 2u;
      let my = mx + 1u;
      let x = wg_nodes[mx];
      var y = empty_node();
      let has_y = my < w;
      if (has_y) {
        y = wg_nodes[my];
      }
      let can_m = (x.l == span) && has_y && ((my << shift) + 1u < rem_m);
      merged = merge_nodes(x, y, can_m, prune);
      if (lv >= u.min_level) {
        let base_idx = bla_table[4u + lv] + blk * (TILE_SIZE >> lv);
        let k = pack_node(base_idx + tid, merged, payload_base);
        local_max = max(local_max, k);
      }
    }
    workgroupBarrier();
    if (tid < dst_w) {
      wg_nodes[tid] = merged;
    }
    w = dst_w;
  }

  workgroupBarrier();
  if (tid == 0u && u.L > TILE_SHIFT) {
    root_scratch[blk] = wg_nodes[0];
  }
  if (local_max > 0u) {
    atomicMax(&wg_max_key, local_max);
  }
  workgroupBarrier();
  if (tid == 0u) {
    let bm = atomicLoad(&wg_max_key);
    if (bm > 0u) {
      let bound = select(bm + 1u, 0xffffffffu, bm == 0xffffffffu);
      atomicMax(&max_key_buf, bound);
    }
  }
}

@compute @workgroup_size(64)
fn cs_merge_roots(@builtin(global_invocation_id) gid: vec3u) {
  let dst = gid.x;
  if (dst >= u.dst_width) {
    return;
  }
  let mx = dst * 2u;
  let my = mx + 1u;
  let shift = u.level - 1u;
  let span = 1u << shift;
  let x = root_scratch[u.src_base + mx];
  var y = empty_node();
  let has_y = my < u.src_width;
  if (has_y) {
    y = root_scratch[u.src_base + my];
  }
  let can_m = (x.l == span) && has_y && (my * span + 1u < u.M);
  let merged = merge_nodes(x, y, can_m, u.prune_single != 0u);
  root_scratch[u.dst_base + dst] = merged;

  if (u.level >= u.min_level) {
    let payload_base = SKIP_HEADER_U32 + u.entry_count * 2u;
    let k = pack_node(u.pack_base + dst, merged, payload_base);
    if (k > 0u) {
      let bound = select(k + 1u, 0xffffffffu, k == 0xffffffffu);
      atomicMax(&max_key_buf, bound);
    }
  }
}
`;

export const SKIP_BUILD_TILE_SHIFT = 8;
export const SKIP_BUILD_TILE_SIZE = 256;
export const SKIP_BUILD_BLA_NODE_BYTES = 48; // 12 × 4 B
export const SKIP_BUILD_BQA_NODE_BYTES = 64; // 16 × 4 B

/**
 * Build WGSL module for GPU BLA or BQA skip-table construction.
 * @param {'BLA'|'BQA'} algo
 * @param {{ orbitDs?: boolean }} [opts]
 */
export function buildSkipBuildWgsl(algo, { orbitDs = true } = {}) {
  const isBqa = algo === 'BQA';
  const orbitDecl = orbitDs
    ? '@group(0) @binding(1) var<storage, read> orbit: array<vec4f>;'
    : '@group(0) @binding(1) var<storage, read> orbit: array<vec2f>;';
  const orbitLoad = orbitDs ? 'orbit[gi].xy' : 'orbit[gi]';
  const body = (SKIP_BUILD_COMMON + (isBqa ? BQA_NODE_AND_OPS : BLA_NODE_AND_OPS) + SKIP_BUILD_KERNELS)
    .replaceAll('__ORBIT_DECL__', orbitDecl)
    .replaceAll('__ORBIT_LOAD__', orbitLoad);
  return body;
}
