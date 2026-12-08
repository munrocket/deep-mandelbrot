/**
 * WGSL: Mandelbrot deep zoom via perturbation theory.
 *
 * WebGPU has no f64, so the orbit is packed as dual-f32 (hi, lo) per component
 * and products keep hi/lo separate (naive hi+lo in f32 would discard lo when |Z| ~ 1).
 *
 * Orbit layout:
 *   orbit[0] = Z_1 = C, orbit[1] = Z_2, …  (Z_0 = 0 is implicit)
 * Packing: (Zx_hi, Zx_lo, Zy_hi, Zy_lo)
 *
 * Rebase when |Z+δ| < |δ| or ref exhausted:
 *   δ ← Z+δ, then one step with Z=0, then resume at orbit[0]=Z_1.
 *
 * Coloring: IQ smooth iteration ν, then logarithmic wave mapping
 */

export const SHADER = /* wgsl */ `
struct Uniforms {
  rotor: vec2f,
  center: vec2f,
  size: vec2f,
  imax: u32,
  orbit_len: u32,
  square_radius: f32,
  _pad: f32,
};

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) delta: vec2f,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> orbit: array<vec4f>;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VSOut {
  var p = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f( 3.0, -1.0),
    vec2f(-1.0,  3.0),
  );
  let a = p[vi];
  let z = u.size * a;
  let delta = u.center + vec2f(
    z.x * u.rotor.y - z.y * u.rotor.x,
    dot(z, u.rotor),
  );
  var out: VSOut;
  out.pos = vec4f(a, 0.0, 1.0);
  out.delta = delta;
  return out;
}

fn orbit_dual(i: u32) -> vec4f {
  return orbit[min(i, u.orbit_len - 1u)];
}

// |Z+δ|² with Z = Zh+Zl kept split so δ is not lost against |Z|~1
fn abs2_Z_plus_delta(Zh: vec2f, Zl: vec2f, d: vec2f) -> f32 {
  return dot(Zh, Zh) + 2.0 * dot(Zh, Zl) + dot(Zl, Zl)
    + 2.0 * dot(Zh, d) + 2.0 * dot(Zl, d) + dot(d, d);
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4f {
  var uu = in.delta.x;
  var vv = in.delta.y;
  var zz = 0.0;
  var n = 0.0;
  var m = 0u;
  // Iterate up to imax; rebase can rewind m, so do not cap by orbit_len
  let steps = u.imax;

  for (var i = 0u; i < steps; i++) {
    let dual = orbit_dual(m);
    var Zh = dual.xz;
    var Zl = dual.yw;
    let d = vec2f(uu, vv);
    zz = abs2_Z_plus_delta(Zh, Zl, d);
    let d2 = dot(d, d);

    // Rebase then step with Z_0 = 0; next load resumes at Z_1
    var resume_at_z1 = false;
    if (zz < d2 || m + 1u >= u.orbit_len) {
      uu = (Zh.x + uu) + Zl.x;
      vv = (Zh.y + vv) + Zl.y;
      Zh = vec2f(0.0);
      Zl = vec2f(0.0);
      resume_at_z1 = true;
    }

    if (zz > u.square_radius) {
      break;
    }

    // δ ← δ² + 2(Zh+Zl)δ + c  — keep Zh/Zl products separate
    let zr = uu * uu - vv * vv
      + 2.0 * (uu * Zh.x - vv * Zh.y)
      + 2.0 * (uu * Zl.x - vv * Zl.y);
    let zi = 2.0 * uu * vv
      + 2.0 * (vv * Zh.x + uu * Zh.y)
      + 2.0 * (vv * Zl.x + uu * Zl.y);
    uu = zr + in.delta.x;
    vv = zi + in.delta.y;

    n += 1.0;
    if (resume_at_z1) {
      m = 0u;
    } else {
      m += 1u;
    }
  }

  if (n >= f32(steps) - 0.5 && zz <= u.square_radius) {
    return vec4f(0.0, 0.0, 0.0, 1.0);
  }

  let nu = n - log2(log2(max(zz, 1.0001))) + 4.0;
  let s = 5.0;
  let t = log(nu + 1.0) * s;
  let color = 0.5 + 0.5 * cos(3.0 + t + vec3f(0.0, 0.6, 1.0));
  return vec4f(color, 1.0);
}
`;
