/**
 * Per-mode Mandelbrot coloring for dynamic WGSL assembly.
 *
 * Storage gbuffer format is uniformly `rgba16float` (8 B/px).
 * Layout: (data0, exit, data1, data2) — exit is always .g.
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
 *   tile?: boolean,
 *   helpers?: string,
 *   stateInit: string,
 *   onBla: string,
 *   onBqa?: string,
 *   onStep: string,
 *   writeResult: string,
 *   present: string,
 * }>} */

const CATMULL_ROM_F32 = /* wgsl */ `
fn catmull_rom_f32(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
  let t2 = t * t;
  let t3 = t2 * t;
  return 0.5 * (
    (2.0 * p1) +
    (-p0 + p2) * t +
    (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 +
    (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
  );
}
`;

export const COLORING = {
  smooth: {
    n: 1,
    stateInit: '',
    onBla: '',
    onStep: '',
    writeResult: /* wgsl */ `
  let interior = n >= max_iters && z_mag2 <= BAILOUT_R2;
  let exit = select(1.0, 0.0, interior);
  textureStore(gbuffer, coord, vec4f(select(lognu, 0.0, interior), exit, 0.0, 0.0));
`,
    present: COMMON + /* wgsl */ `
  fn colorize(g: vec4f, _win: vec2f) -> vec4f {
    let live = g.g >= 0.5;
    let rgb = palette_cos(g.r + fmod(u.time, TAU));
    return vec4f(select(vec3f(0.0), rgb, live), 1.0);
  }
  `,
  },

  // Prior lolipop albedo + Phong normals (gcollombet/mandelbrot_rust_wgpu),
  // linearly interpolated across fractional escape to remove iteration seams.
  lollipop: {
    n: 2,
    stateInit: /* wgsl */ `
  var dz_dc = vec2f(1.0, 0.0);
  var prev_z = vec2f(0.0, 0.0);
  var prev_dz = vec2f(0.0, 0.0);
  var has_prev = false;
`,
    // Linear BLA derivative update (no Q fields in BlaHit).
    onBla: /* wgsl */ `
          {
            dz_dc = cmul(vec2f(b.ax, b.ay), dz_dc);
            let d2 = dot(dz_dc, dz_dc);
            dz_dc = select(dz_dc, dz_dc * inverseSqrt(max(d2, 1e-30)) * 1e6, d2 > 1e20);
            has_prev = false;
          }
`,
    // Quadratic BQA derivative update: d/dδ (A·δ + Q·δ²) = A + 2·Q·δ.
    onBqa: /* wgsl */ `
          {
            var Ad = vec2f(b.ax, b.ay);
            if (st.f32_val != 0.0) {
              Ad += 2.0 * cmul(vec2f(b.qx, b.qy), w) * st.f32_val;
            }
            dz_dc = cmul(Ad, dz_dc);
            let d2 = dot(dz_dc, dz_dc);
            dz_dc = select(dz_dc, dz_dc * inverseSqrt(max(d2, 1e-30)) * 1e6, d2 > 1e20);
            has_prev = false;
          }
`,
    onStep: /* wgsl */ `
    {
      prev_z = z;
      prev_dz = dz_dc;
      has_prev = true;
      dz_dc = 2.0 * cmul(z, dz_dc);
      // Keep dz_dc finite across deep orbits (direction matters more than scale).
      let d2 = dot(dz_dc, dz_dc);
      if (d2 > 1e20) {
        let sc = inverseSqrt(d2) * 1e6;
        dz_dc *= sc;
        prev_dz *= sc;
      }
    }
`,
    writeResult: /* wgsl */ `
  let interior = n >= max_iters && z_mag2 <= BAILOUT_R2;
  let exit = select(1.0, 0.0, interior);
  var nd = vec2f(0.0, 0.0);
  if (!interior) {
    let zden = max(dot(z_esc, z_esc), 1e-30);
    var nd_esc = vec2f(dot(dz_dc, z_esc), dz_dc.y * z_esc.x - dz_dc.x * z_esc.y) / zden;
    let ndlen = length(nd_esc);
    nd_esc = select(nd_esc, nd_esc * (1e4 / max(ndlen, 1e-30)), ndlen > 1e4);
    nd_esc = select(nd_esc, vec2f(0.0), !(nd_esc.x == nd_esc.x && nd_esc.y == nd_esc.y));

    var nd_prev = 0.5 * nd_esc;
    if (has_prev) {
      let pden = max(dot(prev_z, prev_z), 1e-30);
      let np = vec2f(dot(prev_dz, prev_z), prev_dz.y * prev_z.x - prev_dz.x * prev_z.y) / pden;
      let nplen = length(np);
      var np_c = select(np, np * (1e4 / max(nplen, 1e-30)), nplen > 1e4);
      np_c = select(np_c, nd_prev, !(np_c.x == np_c.x && np_c.y == np_c.y));
      nd_prev = np_c;
    }
    let d = clamp(5.0 - log2(log2(max(z_mag2, 1.0001))), 0.0, 1.0);
    nd = mix(nd_prev, nd_esc, d);
  }
  textureStore(gbuffer, coord, vec4f(
    select(lognu, 0.0, interior),
    exit,
    select(nd.x, 0.0, interior),
    select(nd.y, 0.0, interior),
  ));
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
    stateInit: '',
    onBla: '',
    onStep: '',
    writeResult: /* wgsl */ `
  let interior = n >= max_iters && z_mag2 <= BAILOUT_R2;
  let exit = select(1.0, 0.0, interior);
  let zz = max(z_mag2, 1.0001);
  let v_pot = clamp(log2(zz) / log2(BAILOUT_R2) - 1.0, 0.0, 1.0);
  let u_ang = atan2(z_esc.y, z_esc.x) / 6.28318530718;
  textureStore(gbuffer, coord, vec4f(
    select(lognu, 0.0, interior),
    exit,
    select(v_pot, 0.0, interior),
    select(u_ang, 0.0, interior),
  ));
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
    helpers: CATMULL_ROM_F32,
    stateInit: /* wgsl */ `
  var stripe_sum = 0.0;
  var stripe_count = 0.0;
  var stripe_p1 = 0.0;
  var stripe_p2 = 0.0;
`,
    onBla: '',
    onStep: /* wgsl */ `
    if (z.x != 0.0 || z.y != 0.0) {
      let ta = atan2(z.y, z.x);
      let t = 0.5 + 0.5 * sin(5.0 * ta);
      stripe_sum += t;
      stripe_count += 1.0;
      stripe_p2 = stripe_p1;
      stripe_p1 = t;
    }
`,
    writeResult: /* wgsl */ `
  let interior = n >= max_iters && z_mag2 <= BAILOUT_R2;
  let exit = select(1.0, 0.0, interior);
  var stripe = 0.0;
  if (!interior) {
    let has_esc = z_esc.x != 0.0 || z_esc.y != 0.0;
    let t_esc = select(0.0, 0.5 + 0.5 * sin(5.0 * atan2(z_esc.y, z_esc.x)), has_esc);
    let c = stripe_count + select(0.0, 1.0, has_esc);
    if (c > 0.5) {
      let s_n = stripe_sum + t_esc;
      let a3 = s_n / c;
      let a2 = select(a3, stripe_sum / max(c - 1.0, 1.0), c > 1.5);
      let a1 = select(a2, (stripe_sum - stripe_p1) / max(c - 2.0, 1.0), c > 2.5);
      let a0 = select(a1, (stripe_sum - stripe_p1 - stripe_p2) / max(c - 3.0, 1.0), c > 3.5);
      let d = clamp(5.0 - log2(log2(max(z_mag2, 1.0001))), 0.0, 1.0);
      stripe = clamp(catmull_rom_f32(a0, a1, a2, a3, d), 0.0, 1.0);
    }
  }
  textureStore(gbuffer, coord, vec4f(select(stripe, 0.0, interior), exit, 0.0, 0.0));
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
            if (st.f32_val != 0.0) {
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
  let interior = n >= max_iters && z_mag2 <= BAILOUT_R2;
  let exit = select(1.0, 0.0, interior);
  let zmod = sqrt(max(z_mag2, 1e-30));
  let dzm = max(length(dz_dc), 1e-30);
  let dist = zmod * log(zmod) / dzm;
  let logd = log(max(dist, 1e-45));
  textureStore(gbuffer, coord, vec4f(select(logd, 0.0, interior), exit, 0.0, 0.0));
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
    tile: true,
    stateInit: '',
    onBla: '',
    onStep: '',
    writeResult: /* wgsl */ `
  let interior = n >= max_iters && z_mag2 <= BAILOUT_R2;
  let exit = select(1.0, 0.0, interior);
  // |z|² at escape and the bailout radius² (matches the compute bailout gate).
  let zz = max(z_mag2, 1.0001);
  let u_ang = atan2(z_esc.y, z_esc.x) / 6.28318530718;
  let v_pot = clamp(log2(zz) / log2(BAILOUT_R2) - 1.0, 0.0, 1.0);
  textureStore(gbuffer, coord, vec4f(
    select(u_ang, 0.0, interior),
    exit,
    select(v_pot, 0.0, interior),
    select(lognu, 0.0, interior),
  ));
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
