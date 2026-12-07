/**
 * WGSL: Mandelbrot deep zoom via perturbation theory.
 * High-precision reference orbit in a storage buffer; per-pixel low-precision deltas.
 *
 *   z <- z^2 + 2 Z z + c
 * packing: orbit[i] = (Zx, Zy, dZx, dZy) with orbit[0] = Z_1 = C
 *
 * Coloring: IQ smooth iteration ν, then logarithmic wave mapping for deep zooms
 *   ν = n - log2(log2(|z|^2)) + 4
 *   t = ln(ν + 1) · s
 *   col = 0.5 + 0.5*cos(3 + t + vec3(0, 0.6, 1))
 */

export const SHADER = /* wgsl */ `
struct Uniforms {
  rotator: vec2f,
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
    z.x * u.rotator.y - z.y * u.rotator.x,
    dot(z, u.rotator),
  );
  var out: VSOut;
  out.pos = vec4f(a, 0.0, 1.0);
  out.delta = delta;
  return out;
}

fn orbit_at(i: u32) -> vec4f {
  return orbit[min(i, u.orbit_len - 1u)];
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4f {
  var uu = in.delta.x;
  var vv = in.delta.y;
  var zz = 0.0;
  var n = 0.0;
  var temp = 0.0;
  let steps = min(u.imax, u.orbit_len);

  for (var i = 0u; i < steps; i++) {
    let values = orbit_at(i);
    let O = values.xy;
    let z = O + vec2f(uu, vv);
    zz = dot(z, z);

    // z <- z^2 + 2 O z + c
    temp = uu * uu - vv * vv + 2.0 * (uu * O.x - vv * O.y);
    vv = uu * vv + uu * vv + 2.0 * (vv * O.x + uu * O.y);
    uu = temp;
    uu += in.delta.x;
    vv += in.delta.y;

    n += 1.0;
    if (zz > u.square_radius) {
      break;
    }
  }

  if (n >= f32(steps) - 0.5 && zz <= u.square_radius) {
    return vec4f(0.0, 0.0, 0.0, 1.0);
  }

  // IQ continuous iteration, then log-wave map so bands keep screen-space width
  let nu = n - log2(log2(max(zz, 1.0001))) + 4.0;
  let s = 5.0; // frequency scale (≈3…8)
  let t = log(nu + 1.0) * s;
  let color = 0.5 + 0.5 * cos(3.0 + t + vec3f(0.0, 0.6, 1.0));
  return vec4f(color, 1.0);
}
`;
