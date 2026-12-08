/**
 * WGSL: Mandelbrot deep zoom via perturbation theory.
 *
 * Compute writes rgba32float G-buffer: (t, N.x, N.y, mask).
 * Present samples that buffer and colors with t+time (+ HDRI in lolipop).
 */

export const COMPUTE_SHADER = /* wgsl */ `
struct ComputeUniforms {
  rotor: vec2f,
  center: vec2f,
  size: vec2f,
  imax: u32,
  orbit_len: u32,
  square_radius: f32,
  width: u32,
  height: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> u: ComputeUniforms;
@group(0) @binding(1) var<storage, read> orbit: array<vec4f>;
@group(0) @binding(2) var gbuffer: texture_storage_2d<rgba32float, write>;

// orbit[i] = (x, y, dx, dy); normals use D below (dx/dy kept for DEM/debug)
fn orbit_at(i: u32) -> vec4f {
  let j = min(i, u.orbit_len - 1u);
  return orbit[j];
}

fn cmul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Robust complex division (Smith): a / b
fn cdiv(a: vec2f, b: vec2f) -> vec2f {
  let br = b.x;
  let bi = b.y;
  if (abs(br) >= abs(bi)) {
    let r = bi / br;
    let den = br + r * bi;
    return vec2f((a.x + a.y * r) / den, (a.y - a.x * r) / den);
  } else {
    let r = br / bi;
    let den = bi + r * br;
    return vec2f((a.x * r + a.y) / den, (a.y * r - a.x) / den);
  }
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u.width || gid.y >= u.height) {
    return;
  }

  // Match previous fullscreen-triangle mapping: row 0 → clip y ≈ +1
  let ax = 2.0 * (f32(gid.x) + 0.5) / f32(u.width) - 1.0;
  let ay = 1.0 - 2.0 * (f32(gid.y) + 0.5) / f32(u.height);
  let zmap = u.size * vec2f(ax, ay);
  let pixel_delta = u.center + vec2f(
    zmap.x * u.rotor.y - zmap.y * u.rotor.x,
    dot(zmap, u.rotor),
  );

  // W = (uu,vv) perturbation delta
  var uu = pixel_delta.x;
  var vv = pixel_delta.y;
  var zz = 0.0;
  var n = 0.0;
  var m = 0u;
  let steps = u.imax;

  // Full dZ/dc (Cheritat needs direction only)
  var D = vec2f(1.0, 0.0);
  var z_esc = vec2f(0.0, 0.0);
  var D_esc = vec2f(1.0, 0.0);

  for (var i = 0u; i < steps; i++) {
    var Z = orbit_at(m).xy;
    let W = vec2f(uu, vv);

    let z_full = Z + W;
    zz = dot(z_full, z_full);
    let w2 = dot(W, W);
    z_esc = z_full;
    D_esc = D;

    var resume_at_z1 = false;
    if (zz < w2 || m + 1u >= u.orbit_len) {
      // Rebase: W ← Z+W; D is continuous (unchanged)
      uu = z_full.x;
      vv = z_full.y;
      Z = vec2f(0.0);
      resume_at_z1 = true;
    }

    if (zz > u.square_radius) {
      break;
    }

    // D ← 2·(Z+W)·D + 1
    let Wcur = vec2f(uu, vv);
    D = 2.0 * cmul(Z + Wcur, D) + vec2f(1.0, 0.0);
    let d2 = dot(D, D);
    if (d2 > 1e20) {
      D = D * 1e-10;
    }

    // W ← W² + 2 Z W + δc
    let zw = cmul(Z, Wcur);
    let ww = cmul(Wcur, Wcur);
    uu = ww.x + 2.0 * zw.x + pixel_delta.x;
    vv = ww.y + 2.0 * zw.y + pixel_delta.y;

    n += 1.0;
    if (resume_at_z1) {
      m = 0u;
    } else {
      m += 1u;
    }
  }

  let coord = vec2i(i32(gid.x), i32(gid.y));
  if (n >= f32(steps) - 0.5 && zz <= u.square_radius) {
    textureStore(gbuffer, coord, vec4f(0.0, 0.0, 0.0, 0.0));
    return;
  }

  let nu = n - log2(log2(max(zz, 1.0001))) + 4.0;
  let t = log(nu + 1.0) * 5.0;

  // Cheritat: N = Z / D (direction only)
  var N = cdiv(z_esc, D_esc);
  let Nm = length(N);
  if (Nm > 1e-20) {
    N = N / Nm;
  } else {
    N = vec2f(0.0, 0.0);
  }

  textureStore(gbuffer, coord, vec4f(t, N.x, N.y, 1.0));
}
`;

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

  let t = g.r + u.time;

  if (u.color_mode == 0u) {
    let palette = 0.5 + 0.5 * cos(3.0 + t + vec3f(0.0, 0.6, 1.0));
    return vec4f(palette, 1.0);
  }

  let albedo = lolipop(t);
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
