/**
 * WGSL: Mandelbrot deep zoom via perturbation theory + BLA skips.
 *
 * Deltas use a running scale s: W = s·w, c = σ·ĉ.
 * Renormalize when |w| grows so deep zooms can escape before f32 overflow.
 * BLA A,B are scale-invariant; radius uses |W| = s|w|.
 *
 * Two compute variants share one body (SCALAR → f32 | f32e):
 *   COMPUTE_SHADER      — f32 scales (zoom ≥ ~1.18e-38)
 *   COMPUTE_SHADER_EXT  — f32e mantissa+exp (deeper zoom)
 *
 * Compute writes rgba32float G-buffer: (t, N.x, N.y, mask).
 * Present samples that buffer and colors with t+time (+ HDRI in lolipop).
 */

/** FLT_MIN — below this, σ cannot be a normal f32; use COMPUTE_SHADER_EXT. */
export const EXTENDED_SCALE_THRESHOLD = 1.18e-38;

const COMPUTE_HEAD = /* wgsl */ `
struct ComputeUniforms {
  rotor: vec2f,
  center: vec2f,       // offset / σ
  size: vec2f,         // (hx,hy) / σ
  imax: u32,
  orbit_len: u32,
  square_radius: f32,
  width: u32,
  height: u32,
  bla_enabled: u32,
  pixel_scale: f32,    // σ as f32, or f32e mantissa
  pixel_scale_exp: i32,// 0 in f32 mode; base-2 exp in f32e mode
  _pad1: f32,
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> u: ComputeUniforms;
@group(0) @binding(1) var<storage, read> orbit: array<vec2f>;
@group(0) @binding(2) var gbuffer: texture_storage_2d<rgba32float, write>;
// BLA buffer: u32 L, M, minLevel, entryCount; u32 offsets[64]; f32 entries[N*8]
@group(0) @binding(3) var<storage, read> bla_raw: array<u32>;

const BLA_HEADER_U32: u32 = 68u; // 4 + 64
// Cap BLA applications (between unlimited and strict 1024) for deep high-iter views.
const BLA_MAX_STEPS: u32 = 8192u;

fn orbit_at(i: u32) -> vec2f {
  let j = min(i, u.orbit_len - 1u);
  return orbit[j];
}

fn cmul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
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

// |s · w| < R; s_f is to_f32(s) (0 when σ is sub-f32 → treat as tiny).
fn bla_radius_ok(w_hat: vec2f, r2: f32, s_f: f32) -> bool {
  let R = sqrt(max(r2, 0.0));
  return length(w_hat) * s_f < R;
}

fn lookup_bla(m: u32, w_hat: vec2f, s_f: f32) -> BlaHit {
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

  // m is aligned to 2^k for all k ≤ ctz(m); start there instead of scanning L..0.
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
    let r2 = bla_f32(base + 4u);
    let l = bla_raw[base + 5u]; // packed as raw u32
    if (l > 0u && bla_radius_ok(w_hat, r2, s_f)) {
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
fn sgt(a: f32, thr: f32) -> bool { return a > thr; }

fn load_sigma() -> f32 {
  return max(u.pixel_scale, 1e-45);
}
`;

/**
 * f32e: float mantissa + int base-2 exponent (no full integer mantissa).
 * Public ops mirror f32 helpers: add / sub / mul / div / mul_f.
 */
const ARITH_F32E = /* wgsl */ `
struct f32e {
  m: f32,
  e: i32,
}

fn to_f32e(x: f32) -> f32e {
  if (x == 0.0) {
    return f32e(0.0, 0);
  }
  let r = frexp(x);
  return f32e(r.fract, r.exp);
}

fn to_f32(a: f32e) -> f32 {
  if (a.m == 0.0) {
    return 0.0;
  }
  if (a.e > 128) {
    return select(-1e38, 1e38, a.m > 0.0);
  }
  if (a.e < -128) {
    return 0.0;
  }
  return ldexp(a.m, a.e);
}

fn fnorm(a: f32e) -> f32e {
  if (a.m == 0.0) {
    return f32e(0.0, 0);
  }
  let r = frexp(a.m);
  return f32e(r.fract, a.e + r.exp);
}

fn add(a_in: f32e, b_in: f32e) -> f32e {
  var a = a_in;
  var b = b_in;
  if (a.m == 0.0) {
    return b;
  }
  if (b.m == 0.0) {
    return a;
  }
  if (a.e < b.e) {
    let t = a;
    a = b;
    b = t;
  }
  let diff = a.e - b.e;
  if (diff > 24) {
    return a;
  }
  let bm = ldexp(b.m, -diff);
  return fnorm(f32e(a.m + bm, a.e));
}

fn sub(a: f32e, b: f32e) -> f32e {
  return add(a, f32e(-b.m, b.e));
}

fn mul(a: f32e, b: f32e) -> f32e {
  return fnorm(f32e(a.m * b.m, a.e + b.e));
}

fn div(a: f32e, b: f32e) -> f32e {
  return fnorm(f32e(a.m / b.m, a.e - b.e));
}

fn mul_f(a: f32e, b: f32) -> f32e {
  return fnorm(f32e(a.m * b, a.e));
}

fn from_f32(x: f32) -> f32e {
  return to_f32e(x);
}

fn sgt(a: f32e, thr: f32) -> bool {
  let t = to_f32e(thr);
  if (a.m == 0.0) {
    return false;
  }
  if (a.e != t.e) {
    return a.e > t.e;
  }
  return a.m > t.m;
}

// Scales are ≥ 0 — compare exponent then mantissa.
fn smax(a: f32e, b: f32e) -> f32e {
  if (a.m == 0.0) {
    return b;
  }
  if (b.m == 0.0) {
    return a;
  }
  if (a.e != b.e) {
    if (a.e > b.e) {
      return a;
    }
    return b;
  }
  if (a.m > b.m) {
    return a;
  }
  return b;
}

fn load_sigma() -> f32e {
  return fnorm(f32e(u.pixel_scale, u.pixel_scale_exp));
}
`;

/**
 * Shared perturbation kernel. SCALAR is replaced with f32 or f32e.
 * Running scale s / σ use SCALAR; orbit Z and delta w stay f32.
 */
const COMPUTE_BODY = /* wgsl */ `
@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u.width || gid.y >= u.height) {
    return;
  }

  let sigma: SCALAR = load_sigma();

  // Match previous fullscreen-triangle mapping: row 0 → clip y ≈ +1
  // center/size are already /σ, so pixel_delta is ĉ = c/σ.
  let ax = 2.0 * (f32(gid.x) + 0.5) / f32(u.width) - 1.0;
  let ay = 1.0 - 2.0 * (f32(gid.y) + 0.5) / f32(u.height);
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
  var n = 0.0;
  var m = 0u;
  let steps = u.imax;
  var ops = 0u;
  var bla_steps = 0u;
  var z_esc = vec2f(0.0, 0.0);
  let esc_r = sqrt(max(u.square_radius, 16.0));

  loop {
    if (n >= f32(steps) || ops >= steps) {
      break;
    }
    ops = ops + 1u;

    // Keep |w| moderate so s can grow into the escape-representable range.
    var wl = length(vec2f(uu, vv));
    if (wl > 1e6) {
      let inv = 1e-6;
      uu = uu * inv;
      vv = vv * inv;
      s = mul(s, from_f32(1e6)); // s *= 1e6
      wl = wl * inv;
    }

    var Z = orbit_at(m);
    let W = vec2f(uu, vv);
    let s_f = to_f32(s);
    let Wabs = wl * s_f; // |W| = s|w| (0 if s is sub-f32)

    // Prefer |Z+W|² when representable (needed for smooth iter). Only fall back
    // to |W| when s·w overflows — never a constant zz (that bands the palette).
    let z_full = Z + vec2f(to_f32(mul_f(s, uu)), to_f32(mul_f(s, vv)));
    zz = dot(z_full, z_full);
    z_esc = z_full;
    if (wl > 1e30 || (Wabs > esc_r && (!(zz == zz) || zz > 1e30))) {
      zz = Wabs * Wabs;
      z_esc = W;
      break;
    }

    // |Z+W|² < |W|²  ⟺  |Z|² + 2 s Re(conj(Z)w) < 0
    var resume_at_z1 = false;
    if (dot(Z, Z) + 2.0 * s_f * dot(Z, W) < 0.0 || m + 1u >= u.orbit_len) {
      // W ← z_full. Pick s so w = W/s stays O(1); never force /σ when |z_full| ≫ σ
      // (orbit-end rebase is O(1) and would overflow ŵ = z_full/σ at deep zoom).
      // Divide in SCALAR space so sub-f32 s does not Inf/NaN via 1/to_f32(s).
      let zl = length(z_full);
      if (zl == 0.0) {
        s = sigma;
        uu = 0.0;
        vv = 0.0;
      } else {
        s = smax(from_f32(zl), sigma);
        uu = to_f32(div(from_f32(z_full.x), s));
        vv = to_f32(div(from_f32(z_full.y), s));
      }
      Z = vec2f(0.0);
      resume_at_z1 = true;
    }

    if (zz > u.square_radius) {
      break;
    }

    // BLA: W ← A W + B c  ⇒  w ← A w + B (σ/s) ĉ. Radius |W|=s|w| < R.
    let ratio: SCALAR = div(sigma, s); // 1 at start; shrinks as s grows
    let ratio_f = to_f32(ratio);
    if (!resume_at_z1 && m > 0u && bla_steps < BLA_MAX_STEPS) {
      let Wcur = vec2f(uu, vv);
      // Early-out above any packed R; ε=1e-6 → R ≪ 1e-2.
      if (length(Wcur) * s_f < 1.0e-2) {
        let b = lookup_bla(m, Wcur, s_f);
        if (b.ok != 0u) {
          let A = vec2f(b.ax, b.ay);
          let B = vec2f(b.bx, b.by);
          let c_term = ratio_f * pixel_delta;
          let nz = cmul(A, Wcur) + cmul(B, c_term);
          // Reject Inf/NaN skips (f32 A/B blow up on long merges).
          if (nz.x == nz.x && nz.y == nz.y && abs(nz.x) < 1e30 && abs(nz.y) < 1e30) {
            uu = nz.x;
            vv = nz.y;
            n += f32(b.l);
            m += b.l;
            bla_steps = bla_steps + 1u;
            continue;
          }
        }
      }
    }

    // w ← 2 Z w + s w² + (σ/s) ĉ
    let Wcur = vec2f(uu, vv);
    let zw = cmul(Z, Wcur);
    let ww = cmul(Wcur, Wcur);
    let c_term = ratio_f * pixel_delta;
    let nuu = to_f32(mul_f(s, ww.x)) + 2.0 * zw.x + c_term.x;
    let nvv = to_f32(mul_f(s, ww.y)) + 2.0 * zw.y + c_term.y;
    if (nuu != nuu || nvv != nvv) {
      zz = max(Wabs * Wabs, u.square_radius * 4.0);
      z_esc = Wcur;
      break;
    }
    uu = nuu;
    vv = nvv;

    n += 1.0;
    if (resume_at_z1) {
      m = 0u;
    } else {
      m += 1u;
    }
  }

  let coord = vec2i(i32(gid.x), i32(gid.y));
  // Deep zoom can leave zz=Inf; that makes log/log → NaN and kills smooth bands.
  // Cap only overflow — keep real |z|² when finite so the fractional iter stays smooth.
  zz = min(zz, 1e30);
  if (zz != zz) {
    zz = u.square_radius * 4.0;
  }
  if (n >= f32(steps) - 0.5 && zz <= u.square_radius) {
    textureStore(gbuffer, coord, vec4f(0.0, 0.0, 0.0, 0.0));
    return;
  }

  let nu = n - log2(log2(max(zz, 1.0001))) + 4.0;
  let t = log(nu + 1.0) * 5.0;

  // Deferred normal: radial exterior direction at escape (skips per-step D).
  var N = z_esc;
  let Nm = length(N);
  if (Nm > 1e-20) {
    N = N / Nm;
  } else {
    N = vec2f(0.0, 0.0);
  }

  textureStore(gbuffer, coord, vec4f(t, N.x, N.y, 1.0));
}
`;

function buildComputeShader(arith) {
  const scalar = arith === ARITH_F32E ? 'f32e' : 'f32';
  return COMPUTE_HEAD + arith + COMPUTE_BODY.replaceAll('SCALAR', scalar);
}

export const COMPUTE_SHADER = buildComputeShader(ARITH_F32);
export const COMPUTE_SHADER_EXT = buildComputeShader(ARITH_F32E);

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
