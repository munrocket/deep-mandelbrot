/** WGSL: perturbation Mandelbrot with reference orbit in a storage buffer. */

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
  // Fullscreen triangle covering clip space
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

fn unpack_orbit(i: u32) -> vec4f {
  let idx = min(i, u.orbit_len - 1u);
  return orbit[idx];
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4f {
  var uu = in.delta.x;
  var vv = in.delta.y;
  var zz = 0.0;
  var time = 0.0;
  var temp = 0.0;
  var du = 0.0;
  var dv = 0.0;
  var stripe = 0.0;
  var s1 = 0.0;
  var s2 = 0.0;
  var s3 = 0.0;
  let logLogRR = log2(log2(u.square_radius));
  let imax_f = f32(u.imax);

  for (var i = 0u; i < u.imax; i++) {
    let values = unpack_orbit(i);
    let O = values.xy;
    let dO = values.zw;
    let z = O + vec2f(uu, vv);
    zz = dot(z, z);

    temp = 2.0 * (dO.x * uu - dO.y * vv + z.x * du - z.y * dv);
    dv = 2.0 * (dO.x * vv + dO.y * uu + z.x * dv + z.y * du);
    du = temp;

    temp = uu * uu - vv * vv + 2.0 * (uu * O.x - vv * O.y);
    vv = uu * vv + uu * vv + 2.0 * (vv * O.x + uu * O.y);
    uu = temp;
    uu += in.delta.x;
    vv += in.delta.y;

    stripe += z.x * z.y / zz * step(0.0, time);
    s3 = s2;
    s2 = s1;
    s1 = stripe;

    time += 1.0;
    if (zz > u.square_radius) {
      break;
    }
  }

  time += clamp(1.0 + logLogRR - log2(log2(zz)), 0.0, 1.0);
  let d = fract(time);
  let d2 = d * d;
  let d3 = d * d2;
  stripe = 0.5 * (stripe * (d3 - d2) + s1 * (d + 4.0 * d2 - 3.0 * d3)
    + s2 * (2.0 - 5.0 * d2 + 3.0 * d3) + s3 * (-d + 2.0 * d2 - d3));

  var color = vec3f(0.7 + 2.5 * (stripe / clamp(time, 0.0, 200.0))
    * (1.0 - 0.6 * step(imax_f, 1.0 + time)));
  color = 0.5 + 0.5 * sin(color + vec3f(4.0, 4.6, 5.2) + 50.0 * time / imax_f);
  return vec4f(color, 1.0);
}
`;
