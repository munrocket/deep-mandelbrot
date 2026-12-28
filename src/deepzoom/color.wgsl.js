/**
 * Per-mode Mandelbrot coloring for dynamic WGSL assembly.
 *
 * Preferred storage gbuffer format is per-mode:
 *   - `rg16float` (4 B/px) for 2-channel modes (`smooth`, `stripe`, `distance`)
 *     when the WebGPU device supports `texture-formats-tier1`; falls back to
 *     `rgba16float` automatically otherwise.
 *   - `rgba16float` (8 B/px) for 3–4 channel modes (`lollipop`, `grid`, `tiling`).
 * Layout: (data0, exit, data1?, data2?) — exit is always .g.
 *
 * Only the selected mode's compute hooks + present colorize are compiled in.
 * A mode that samples a texture (`tiling`) declares `tile: true` and declares its
 * own `@group(0) @binding(3/4)` `tile_tex` / `tile_samp` inside `present`; the
 * renderer then adds those entries to the present bind group layout.
 */

export const DEFAULT_COLORING = 'smooth';

/** @type {readonly string[]} */
export const COLORING_IDS = Object.freeze([
  'smooth',
  'lollipop',
  'grid',
  'stripe',
  'distance',
  'tiling',
]);

/**
 * @param {string} id
 * @returns {typeof COLORING[keyof typeof COLORING] & { id: string }}
 */
export function resolveColoring(id) {
  const mapped = id === 'angle' ? 'grid'
    : (id === 'plastic' || id === 'lolipop' ? 'lollipop'
      : (id === 'tile' ? 'tiling' : id));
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
`;

/** @type {Record<string, {
 *   n: number,
 *   format: 'rg16float' | 'rgba16float',
 *   tile?: boolean,
 *   stateInit: string,
 *   onBla: string,
 *   onStep: string,
 *   writeResult: string,
 *   present: string,
 * }>} */

export const COLORING = {
  smooth: {
    n: 1,
    format: 'rg16float',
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
    n: 3,
    format: 'rgba16float',
    stateInit: '',
    onBla: '',
    onStep: '',
    writeResult: /* wgsl */ `
  let interior = n >= max_iters && z_mag2 <= u.square_radius;
  let exit = select(1.0, 0.0, interior);
  let zz = max(z_mag2, 1.0001);
  let er2 = max(u.square_radius, 16.0);
  let v_pot = clamp(log2(zz) / log2(er2) - 1.0, 0.0, 1.0);
  let u_ang = atan2(z_esc.y, z_esc.x) / 6.28318530718;
  textureStore(gbuffer, coord, gstore(vec4f(
    select(lognu, 0.0, interior),
    exit,
    select(v_pot, 0.0, interior),
    select(u_ang, 0.0, interior),
  )));
`,
    // Base ramp identical to `smooth`; analytic box-filtered Bottcher grid lines
    // with mod-1 wrapped derivatives so the [-0.5, 0.5] atan2 branch cut has no
    // derivative seam and small cells fade cleanly instead of moire-aliasing.
    present: COMMON + /* wgsl */ `
fn colorize(g: vec4f, _win: vec2f) -> vec4f {
  let live = g.g >= 0.5;
  let uv = vec2f(g.b, g.a);
  let ddx = fract(dpdx(uv) + 0.5) - 0.5;
  let ddy = fract(dpdy(uv) + 0.5) - 0.5;
  let fw_raw = vec2f(length(vec2f(ddx.x, ddy.x)), length(vec2f(ddx.y, ddy.y)));
  let f_max = max(fw_raw.x, fw_raw.y);
  let near_interior = fwidth(g.g) > 0.01;
  let w = select(max(fw_raw, vec2f(max(f_max * 0.5, 1e-4))), vec2f(0.6), near_interior);
  let hw = 0.05;
  let d = abs(fract(uv + 0.5) - 0.5);
  let lo = max(d - 0.5 * w, vec2f(-hw));
  let hi = min(d + 0.5 * w, vec2f(hw));
  let cov = max(hi - lo, vec2f(0.0)) / max(w, vec2f(1e-4));
  let line = mix(cov, vec2f(2.0 * hw), smoothstep(vec2f(0.25), vec2f(0.55), w));
  let gmask = line.x + line.y - line.x * line.y;
  let base = palette_cos(g.r + fmod(u.time, TAU));
  let bit = mix(1.0, 0.45, gmask);
  let rgb = base * bit;
  return vec4f(select(vec3f(0.0), rgb, live), 1.0);
}
`,
  },

  stripe: {
    n: 1,
    format: 'rg16float',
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
    format: 'rg16float',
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

  /**
   * Exterior tesselation (image tiling), as in the original `d829056` renderer:
   *   u = arg(z_esc) / 2π ∈ [-0.5, 0.5] — external angle, continuous except at ±0.5
   *   v = log2(|z_esc|²) / log2(R²) − 1 ∈ [0, 1]
   * Both depend only on the escape value, so the pattern is identical at every
   * zoom depth and survives BLA/BQA skips (which only alter how fast z escapes).
   *
   * Stored raw in [-0.5, 0.5] so the present shader shifts the angle into [0, 1]
   * via `+ 0.5` (aligning the image seam strictly with the ±0.5 atan2 branch cut
   * rather than splitting at u = 0) and supplies mod-1 wrapped gradients to
   * `textureSampleGrad`.
   */
  tiling: {
    n: 3,
    format: 'rgba16float',
    tile: true,
    stateInit: '',
    onBla: '',
    onStep: '',
    writeResult: /* wgsl */ `
  let interior = n >= max_iters && z_mag2 <= u.square_radius;
  let exit = select(1.0, 0.0, interior);
  // |z|² at escape and the bailout radius² (matches the compute bailout gate).
  let zz = max(z_mag2, 1.0001);
  let er2 = max(u.square_radius, 16.0);
  let u_ang = atan2(z_esc.y, z_esc.x) / 6.28318530718;
  let v_pot = clamp(log2(zz) / log2(er2) - 1.0, 0.0, 1.0);
  textureStore(gbuffer, coord, gstore(vec4f(
    select(u_ang, 0.0, interior),
    exit,
    select(v_pot, 0.0, interior),
    select(lognu, 0.0, interior),
  )));
`,
    present: COMMON + /* wgsl */ `
// Tiling source image: rgba8unorm, mipmapped, mirror-repeat in both axes.
@group(0) @binding(3) var tile_tex: texture_2d<f32>;
@group(0) @binding(4) var tile_samp: sampler;

fn colorize(g: vec4f, _win: vec2f) -> vec4f {
  let live = g.g >= 0.5;
  // Angle is stored in [-0.5, 0.5]; shift by +0.5 into [0, 1] (and flip V for
  // WebGPU top-down rows) so the single discontinuity stays at the ±0.5 atan2
  // branch cut instead of creating a second seam at u = 0 via fract().
  let uv = vec2f(clamp(g.r + 0.5, 0.0, 1.0), g.b);
  // Wrap screen-space derivatives mod 1 so atan2 (±0.5) and escape-shell (0↔1)
  // jumps never spike the mip level into visible seams along tile boundaries.
  let raw_dx = fract(dpdx(uv) + 0.5) - 0.5;
  let raw_dy = fract(dpdy(uv) + 0.5) - 0.5;
  let near_interior = fwidth(g.g) > 0.01;
  let ddx = select(raw_dx, vec2f(0.0), near_interior);
  let ddy = select(raw_dy, vec2f(0.0), near_interior);
  let rgb = textureSampleGrad(tile_tex, tile_samp, uv, ddx, ddy).rgb;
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
