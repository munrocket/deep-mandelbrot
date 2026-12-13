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
  'lolipop',
  'angle',
  'stripe',
  'distance',
]);

/**
 * @param {string} id
 * @returns {typeof COLORING[keyof typeof COLORING] & { id: string }}
 */
export function resolveColoring(id) {
  const key = COLORING_IDS.includes(id) ? id : DEFAULT_COLORING;
  return { id: key, ...COLORING[key] };
}

const SRGB = /* wgsl */ `
fn srgb_to_linear(c: vec3f) -> vec3f {
  let lo = c / 12.92;
  let hi = pow((c + 0.055) / 1.055, vec3f(2.4));
  return select(hi, lo, c <= vec3f(0.04045));
}
`;

const MOD = /* wgsl */ `
const tau = 6.28318530718;
// Builtin mod exists in newer Tint; keep a local name to avoid redefinition.
fn fmod(x: f32, y: f32) -> f32 {
  return x - y * floor(x / y);
}
`;

const PALETTE = /* wgsl */ `
fn palette_cos(x: f32) -> vec3f {
  return 0.5 + 0.5 * cos(3.0 + x + vec3f(0.0, 0.6, 1.0));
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
const COLORIZE_SMOOTH = /* wgsl */ `
fn colorize(g: vec4f) -> vec4f {
  let live = g.g >= 0.5;
  let rgb = palette_cos(g.r + fmod(u.time, tau));
  return vec4f(select(vec3f(0.0), rgb, live), 1.0);
}
`;

const COLORIZE_ANGLE = /* wgsl */ `
fn colorize(g: vec4f) -> vec4f {
  let live = g.g >= 0.5;
  let base = palette_cos(g.r + fmod(u.time, tau));
  let bit = select(0.55, 1.0, g.b >= 0.0);
  let rgb = base * bit;
  return vec4f(select(vec3f(0.0), rgb, live), 1.0);
}
`;

const COLORIZE_STRIPE = /* wgsl */ `
fn colorize(g: vec4f) -> vec4f {
  let live = g.g >= 0.5;
  let rgb = palette_cos(g.r * tau + fmod(u.time, tau));
  return vec4f(select(vec3f(0.0), rgb, live), 1.0);
}
`;

const COLORIZE_DISTANCE = /* wgsl */ `
fn colorize(g: vec4f) -> vec4f {
  let live = g.g >= 0.5;
  let rgb = palette_cos(g.r * 0.35 - fmod(u.time, tau));
  return vec4f(select(vec3f(0.0), rgb, live), 1.0);
}
`;

const LOLIPOP_PRESENT = /* wgsl */ `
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
  return mix(vec3f(0.92, 0.97, 1.0), col, 1. - smoothstep(.0, .03, bu) + smoothstep(.07, .1, bu));
}

fn colorize(g: vec4f) -> vec4f {
  let live = g.g >= 0.5;
  let rgb = lolipop_albedo(g.r + fmod(u.time, tau));
  return vec4f(select(vec3f(0.0), rgb, live), 1.0);
}
`;

export const COLORING = {
  smooth: {
    n: 1,
    format: 'rgba16float',
    stateInit: '',
    onBla: '',
    onStep: '',
    writeResult: /* wgsl */ `
  let interior = n >= f32(steps) - 0.5 && zz <= u.square_radius;
  let exit = select(1.0, 0.0, interior);
  textureStore(gbuffer, coord, gstore(vec4f(select(lognu, 0.0, interior), exit, 0.0, 0.0)));
`,
    present: SRGB + MOD + PALETTE + COLORIZE_SMOOTH,
  },

  lolipop: {
    n: 1,
    format: 'rgba16float',
    stateInit: '',
    onBla: '',
    onStep: '',
    writeResult: /* wgsl */ `
  let interior = n >= f32(steps) - 0.5 && zz <= u.square_radius;
  let exit = select(1.0, 0.0, interior);
  textureStore(gbuffer, coord, gstore(vec4f(select(lognu, 0.0, interior), exit, 0.0, 0.0)));
`,
    present: SRGB + MOD + LOLIPOP_PRESENT,
  },

  angle: {
    n: 2,
    format: 'rgba16float',
    stateInit: '',
    onBla: '',
    onStep: '',
    writeResult: /* wgsl */ `
  let interior = n >= f32(steps) - 0.5 && zz <= u.square_radius;
  let exit = select(1.0, 0.0, interior);
  let Nm = length(z_esc);
  let ang = select(0.0, atan2(z_esc.y, z_esc.x) / 3.14159265359, Nm > 1e-20);
  textureStore(gbuffer, coord, gstore(vec4f(
    select(lognu, 0.0, interior),
    exit,
    select(ang, 0.0, interior),
    0.0,
  )));
`,
    present: SRGB + MOD + PALETTE + COLORIZE_ANGLE,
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
      let ta = atan2(z_full.y, z_full.x);
      stripe_sum += 0.5 + 0.5 * sin(5.0 * ta);
      stripe_count += 1.0;
    }
`,
    writeResult: /* wgsl */ `
  let interior = n >= f32(steps) - 0.5 && zz <= u.square_radius;
  let exit = select(1.0, 0.0, interior);
  let stripe = select(0.0, stripe_sum / max(stripe_count, 1.0), stripe_count > 0.5);
  textureStore(gbuffer, coord, gstore(vec4f(select(stripe, 0.0, interior), exit, 0.0, 0.0)));
`,
    present: SRGB + MOD + PALETTE + COLORIZE_STRIPE,
  },

  distance: {
    n: 1,
    format: 'rgba16float',
    stateInit: /* wgsl */ `
  var dz = vec2f(0.0, 0.0);
`,
    onBla: /* wgsl */ `
          {
            let Ad = vec2f(b.ax, b.ay);
            let Bd = vec2f(b.bx, b.by);
            dz = cmul(Ad, dz) + Bd;
          }
`,
    onStep: /* wgsl */ `
    {
      dz = 2.0 * cmul(z_full, dz) + vec2f(1.0, 0.0);
    }
`,
    writeResult: /* wgsl */ `
  let interior = n >= f32(steps) - 0.5 && zz <= u.square_radius;
  let exit = select(1.0, 0.0, interior);
  let zmod = sqrt(max(zz, 1e-30));
  let dzm = max(length(dz), 1e-30);
  let dist = zmod * log(zmod) / dzm;
  let logd = log(max(dist, 1e-45));
  textureStore(gbuffer, coord, gstore(vec4f(select(logd, 0.0, interior), exit, 0.0, 0.0)));
`,
    present: SRGB + MOD + PALETTE + COLORIZE_DISTANCE,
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
