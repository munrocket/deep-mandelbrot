/**
 * Per-mode Mandelbrot coloring for dynamic WGSL assembly.
 *
 * Storage gbuffer is always rgba16float (WebGPU rejects rg16float for STORAGE write).
 * Layout: (data0, exit, data1?, data2?) — exit is always .g.
 *
 * Only the selected mode's compute hooks + present colorize are compiled in.
 */

export const DEFAULT_COLORING = 'smooth';

/** @type {readonly string[]} */
export const COLORING_IDS = Object.freeze([
  'smooth',
  'chromo',
  'lollipop',
  'grid',
  'stripe',
  'distance',
]);

/**
 * @param {string} id
 * @returns {typeof COLORING[keyof typeof COLORING] & { id: string }}
 */
export function resolveColoring(id) {
  const mapped = id === 'angle' ? 'grid'
    : (id === 'plastic' || id === 'lolipop' ? 'lollipop' : id);
  const key = COLORING_IDS.includes(mapped) ? mapped : DEFAULT_COLORING;
  return { id: key, ...COLORING[key] };
}

const COMMON = /* wgsl */ `
fn srgb_to_linear(c: vec3f) -> vec3f {
  let lo = c / 12.92;
  let hi = pow((c + 0.055) / 1.055, vec3f(2.4));
  return select(hi, lo, c <= vec3f(0.04045));
}
fn linear_to_srgb(c: vec3f) -> vec3f {
  let clamped = clamp(c, vec3f(0.0), vec3f(1.0));
  let low = clamped * 12.92;
  let high = 1.055 * pow(clamped, vec3f(1.0 / 2.4)) - 0.055;
  return select(high, low, clamped <= vec3f(0.0031308));
}
const TAU = 6.28318530718;
const PI = 3.14159265359;
fn fmod(x: f32, y: f32) -> f32 {
  return x - y * floor(x / y);
}
fn palette_cos(x: f32) -> vec3f {
  return 0.5 + 0.5 * cos(3.0 + x + vec3f(0.0, 0.6, 1.0));
}
fn hsv_to_rgb(h: f32, s: f32, v: f32) -> vec3f {
  let k = vec3f(1.0, 2.0 / 3.0, 1.0 / 3.0);
  let p = abs(fract(vec3f(h) + k) * 6.0 - 3.0);
  return v * mix(vec3f(1.0), clamp(p - 1.0, vec3f(0.0), vec3f(1.0)), s);
}
`;

/** @type {Record<string, {
 *   n: number,
 *   format: 'rgba16float',
 *   stateInit: string,
 *   onBla: string,
 *   onStep: string,
 *   writeResult: string,
 *   present: string,
 * }>} */

export const COLORING = {
  smooth: {
    n: 1,
    format: 'rgba16float',
    stateInit: '',
    onBla: '',
    onStep: '',
    writeResult: /* wgsl */ `
  let interior = n >= max_iters && z_mag2 <= u.square_radius;
  let exit = select(1.0, 0.0, interior);
  textureStore(gbuffer, coord, gstore(vec4f(select(lognu, 0.0, interior), exit, 0.0, 0.0)));
`,
    present: COMMON + /* wgsl */ `
  fn colorize(g: vec4f, _win: vec2f) -> vec4f {
    let live = g.g >= 0.5;
    let rgb = palette_cos(g.r + fmod(u.time, TAU));
    return vec4f(select(vec3f(0.0), rgb, live), 1.0);
  }
  `,
  },

  // Chromostereopsis deep-zoom smooth phase: reduces n mod 64 before f32 and
  // stores (cos, sin) in .ba so rgba16float keeps full smooth resolution at
  // 10^5–10^7 iters with zero bilinear wrap seams during progressive zoom/pan.
  chromo: {
    n: 2,
    format: 'rgba16float',
    stateInit: '',
    onBla: '',
    onStep: '',
    writeResult: /* wgsl */ `
  let interior = n >= max_iters && z_mag2 <= u.square_radius;
  let exit = select(1.0, 0.0, interior);
  let nu_mod = f32(n & 63u) - log2(log2(max(z_mag2, 1.0001))) + 4.0;
  let angle = fract(nu_mod / 64.0) * 6.28318530718;
  textureStore(gbuffer, coord, gstore(vec4f(
    select(lognu, 0.0, interior),
    exit,
    select(cos(angle), 0.0, interior),
    select(sin(angle), 0.0, interior),
  )));
`,
    present: COMMON + /* wgsl */ `
  // Chromostereopsis: pure red, green, blue, pitch black. One cycle per 64 iterations.
  fn palette_64(t: f32) -> vec3f {
    let u = fract(t) * 4.0;
    let i = floor(u);
    let f = u - i;
    let c0 = vec3f(1.0, 0.0, 0.0);
    let c1 = vec3f(0.0, 1.0, 0.0);
    let c2 = vec3f(0.0, 0.0, 1.0);
    let c3 = vec3f(0.0, 0.0, 0.0);
    var c = mix(c0, c1, f);
    if (i >= 1.0 && i < 2.0) { c = mix(c1, c2, f); }
    else if (i >= 2.0 && i < 3.0) { c = mix(c2, c3, f); }
    else if (i >= 3.0) { c = mix(c3, c0, f); }
    return c;
  }
  fn colorize(g: vec4f, _win: vec2f) -> vec4f {
    let live = g.g >= 0.5;
    let phase = fract(atan2(g.a, g.b) / TAU);
    let rgb = palette_64(phase + fmod(u.time, TAU) / TAU);
    return vec4f(select(vec3f(0.0), rgb, live), 1.0);
  }
  `,
  },

  // Prior lolipop albedo + Phong normals (gcollombet/mandelbrot_rust_wgpu).
  lollipop: {
    n: 2,
    format: 'rgba16float',
    stateInit: /* wgsl */ `
  var dz_dc = vec2f(1.0, 0.0);
`,
    // Linear BLA derivative update (no Q fields in BlaHit).
    onBla: /* wgsl */ `
          {
            dz_dc = cmul(vec2f(b.ax, b.ay), dz_dc);
            let d2 = dot(dz_dc, dz_dc);
            dz_dc = select(dz_dc, dz_dc * inverseSqrt(max(d2, 1e-30)) * 1e6, d2 > 1e20);
          }
`,
    // Quadratic BQA derivative update: d/dδ (A·δ + Q·δ²) = A + 2·Q·δ.
    onBqa: /* wgsl */ `
          {
            var Ad = vec2f(b.ax, b.ay);
            if (!st.underflow) {
              Ad += 2.0 * cmul(vec2f(b.qx, b.qy), w) * st.f32_val;
            }
            dz_dc = cmul(Ad, dz_dc);
            let d2 = dot(dz_dc, dz_dc);
            dz_dc = select(dz_dc, dz_dc * inverseSqrt(max(d2, 1e-30)) * 1e6, d2 > 1e20);
          }
`,
    onStep: /* wgsl */ `
    {
      dz_dc = 2.0 * cmul(z, dz_dc);
      // Keep dz_dc finite across deep orbits (direction matters more than scale).
      let d2 = dot(dz_dc, dz_dc);
      dz_dc = select(dz_dc, dz_dc * inverseSqrt(max(d2, 1e-30)) * 1e6, d2 > 1e20);
    }
`,
    writeResult: /* wgsl */ `
  let interior = n >= max_iters && z_mag2 <= u.square_radius;
  let exit = select(1.0, 0.0, interior);
  let zden = max(dot(z_esc, z_esc), 1e-30);
  var nd = vec2f(dot(dz_dc, z_esc), dz_dc.y * z_esc.x - dz_dc.x * z_esc.y) / zden;
  let ndlen = length(nd);
  nd = select(nd, nd * (1e4 / max(ndlen, 1e-30)), ndlen > 1e4);
  nd = select(nd, vec2f(0.0), !(nd.x == nd.x && nd.y == nd.y));
  textureStore(gbuffer, coord, gstore(vec4f(
    select(lognu, 0.0, interior),
    exit,
    select(nd.x, 0.0, interior),
    select(nd.y, 0.0, interior),
  )));
`,
    present: COMMON + /* wgsl */ `
fn pcg1f(n: u32) -> u32 {
  var h = n * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  return (h >> 22u) ^ h;
}

fn rand11(f: f32) -> f32 {
  return f32(pcg1f(bitcast<u32>(f))) / f32(0xffffffffu);
}

fn rainbow(t: f32) -> vec3f {
  return vec3f(0.50, 0.48, 0.52)
    + vec3f(0.50, 0.48, 0.42)
    * cos(6.28318 * (vec3f(1.05, 0.95, 0.75) * t + vec3f(0.82, 0.55, 0.55)));
}

fn lolipop_albedo(x: f32) -> vec3f {
  let bands = 2.0;
  let bu = fract(x * bands);
  let bv = floor(x * bands) / bands;
  let col = rainbow(rand11(bv) + 0.2 * bu);
  return mix(vec3f(0.92, 1.0, 1.0), col, 1. - smoothstep(-.04, -.01, bu) + smoothstep(.07, .1, bu));
}

// Window / clip as a cheap environment field.
fn window_env_srgb(p: vec2f) -> vec3f {
  let dx = p.x / 5.0;
  let dy = p.y / 5.0;
  return vec3f(
    0.5 + 0.5 * cos(1.4 + sin(dx) - 0.5),
    0.5 + 0.5 * sin(-3.14 + sin(dy - dx)),
    0.5 + 0.5 * cos(-3.14 + cos(dx * 3.14) - 0.5),
  );
}

// Blackle Mori soft diffuse: tiny half-Lambert blend.
fn soft_phong_diff(N: vec3f, L: vec3f) -> f32 {
  let shade = dot(L, N);
  return mix(max(shade, 0.0), shade * 0.5 + 0.5, 0.1);
}

fn colorize(g: vec4f, win: vec2f) -> vec4f {
  let live = g.g >= 0.5;
  let albedo = srgb_to_linear(lolipop_albedo(g.r + 0.3*u.time));
  let env = srgb_to_linear(window_env_srgb(win));

  let N = normalize(vec3f(g.b, g.a, 1.0));
  let V = vec3f(0.0, 0.0, 1.0);
  let L = normalize(vec3f(cos(u.time * 0.5), sin(u.time * 0.5), 1.5));
  let H = normalize(L + V);
  let R = reflect(-V, N);
  let env_spec = srgb_to_linear(window_env_srgb(R.xy * 5.0));

  let diff = soft_phong_diff(N, L);
  let ndoth = max(dot(N, H), 0.0);
  let ambient = 0.18 * env * albedo;
  let diffuse = 0.82 * albedo * min(diff * 2.5, 1.0);
  let specular = 0.35 * env_spec * pow(ndoth, 32.0);
  let rgb = linear_to_srgb(ambient + diffuse + specular);
  return vec4f(select(vec3f(0.0), rgb, live), 1.0);
}
`,
  },

  grid: {
    n: 2,
    format: 'rgba16float',
    stateInit: '',
    onBla: '',
    onStep: '',
    writeResult: /* wgsl */ `
  let interior = n >= max_iters && z_mag2 <= u.square_radius;
  let exit = select(1.0, 0.0, interior);
  let zmod = sqrt(max(z_mag2, 1e-30));
  let er = sqrt(max(u.square_radius, 1e-30));
  let final_z_abs = log(zmod) / log(er) - 1.0;
  let cet = f32(n) - log2(max(final_z_abs + 1.0, 1e-30));
  let final_z_arg = fract(atan2(z_esc.y, z_esc.x) / 6.28318530718);
  let in_grid = final_z_abs > 0.05 && final_z_abs < 0.95
    && final_z_arg > 0.05 && final_z_arg < 0.95;
  let grid = select(0.0, 1.0, in_grid);
  textureStore(gbuffer, coord, gstore(vec4f(
    select(cet, 0.0, interior),
    exit,
    select(grid, 0.0, interior),
    0.0,
  )));
`,
    present: COMMON + /* wgsl */ `
fn colorize(g: vec4f, _win: vec2f) -> vec4f {
  let live = g.g >= 0.5;
  let hue = g.r / 64.0;
  let sat = g.b * 0.7;
  let rgb = hsv_to_rgb(hue, sat, 1.0);
  return vec4f(select(vec3f(0.0), rgb, live), 1.0);
}
`,
  },

  stripe: {
    n: 1,
    format: 'rgba16float',
    stateInit: /* wgsl */ `
  var stripe_sum = 0.0;
  var stripe_count = 0.0;
`,
    onBla: '',
    onStep: /* wgsl */ `
    {
      let ta = atan2(z.y, z.x);
      stripe_sum += 0.5 + 0.5 * sin(5.0 * ta);
      stripe_count += 1.0;
    }
`,
    writeResult: /* wgsl */ `
  let interior = n >= max_iters && z_mag2 <= u.square_radius;
  let exit = select(1.0, 0.0, interior);
  let stripe = select(0.0, stripe_sum / max(stripe_count, 1.0), stripe_count > 0.5);
  textureStore(gbuffer, coord, gstore(vec4f(select(stripe, 0.0, interior), exit, 0.0, 0.0)));
`,
    present: COMMON + /* wgsl */ `
fn colorize(g: vec4f, _win: vec2f) -> vec4f {
  let live = g.g >= 0.5;
  let rgb = palette_cos(g.r * TAU + fmod(u.time, TAU));
  return vec4f(select(vec3f(0.0), rgb, live), 1.0);
}
`,
  },

  distance: {
    n: 1,
    format: 'rgba16float',
    stateInit: /* wgsl */ `
  var dz_dc = vec2f(0.0, 0.0);
`,
    // Linear BLA derivative update: dz_{n+l}/dc ≈ A·dz_n/dc + B.
    onBla: /* wgsl */ `
          {
            let Ad = vec2f(b.ax, b.ay);
            let Bd = vec2f(b.bx, b.by);
            dz_dc = cmul(Ad, dz_dc) + Bd;
          }
`,
    // Quadratic BQA derivative update: dz_{n+l}/dc ≈ (A + 2·Q·δ)·dz_n/dc + B.
    onBqa: /* wgsl */ `
          {
            var Ad = vec2f(b.ax, b.ay);
            if (!st.underflow) {
              Ad += 2.0 * cmul(vec2f(b.qx, b.qy), w) * st.f32_val;
            }
            let Bd = vec2f(b.bx, b.by);
            dz_dc = cmul(Ad, dz_dc) + Bd;
          }
`,
    onStep: /* wgsl */ `
    {
      dz_dc = 2.0 * cmul(z, dz_dc) + vec2f(1.0, 0.0);
    }
`,
    writeResult: /* wgsl */ `
  let interior = n >= max_iters && z_mag2 <= u.square_radius;
  let exit = select(1.0, 0.0, interior);
  let zmod = sqrt(max(z_mag2, 1e-30));
  let dzm = max(length(dz_dc), 1e-30);
  let dist = zmod * log(zmod) / dzm;
  let logd = log(max(dist, 1e-45));
  textureStore(gbuffer, coord, gstore(vec4f(select(logd, 0.0, interior), exit, 0.0, 0.0)));
`,
    present: COMMON + /* wgsl */ `
fn colorize(g: vec4f, _win: vec2f) -> vec4f {
  let live = g.g >= 0.5;
  let rgb = palette_cos(g.r * 0.35 - fmod(u.time, TAU));
  return vec4f(select(vec3f(0.0), rgb, live), 1.0);
}
`,
  },
};

export function presentFor(color) {
  return color.present;
}

export function formatStoreHelpers(_format) {
  return {
    storeEmpty: 'textureStore(gbuffer, coord, gstore(vec4f(0.0)));',
    storeCopy: 'textureStore(gbuffer, coord, gstore(prev));',
  };
}
