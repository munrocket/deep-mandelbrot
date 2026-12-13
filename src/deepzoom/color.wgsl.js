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

/** Display-only sRGB→linear in half (needs `enable f16` in present). */
const SRGB_F16 = /* wgsl */ `
fn srgb_to_linear(c: vec3f) -> vec3f {
  let ch = vec3h(c);
  let lo = ch / 12.92h;
  let hi = pow((ch + vec3h(0.055)) / 1.055h, vec3h(2.4));
  return vec3f(select(hi, lo, ch <= vec3h(0.04045)));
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

const PALETTE_F16 = /* wgsl */ `
fn palette_cos(x: f32) -> vec3f {
  let t = f16(x);
  let rgb = 0.5h + 0.5h * cos(3.0h + t + vec3h(0.0, 0.6, 1.0));
  return vec3f(rgb);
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
 *   presentF16?: string,
 *   f16?: { stateInit?: string, onBla?: string, onStep?: string, writeResult?: string },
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
  return vec3f(0.55, 0.4, 0.3)
    + vec3f(0.60, 0.61, 0.45)
    * cos(6.28318 * (vec3f(0.8, 0.75, 0.8) * t + vec3f(0.285, 0.54, 0.88)));
}

fn lolipop_albedo(x: f32) -> vec3f {
  let bands = 2.0;
  let bu = fract(x * bands);
  let bv = floor(x * bands) / bands;
  let col = rainbow(rand11(bv) + 0.2 * bu);
  return mix(vec3f(1.0), col, 1. - smoothstep(.0, .03, bu) + smoothstep(.07, .1, bu));
}

fn colorize(g: vec4f) -> vec4f {
  let live = g.g >= 0.5;
  let rgb = lolipop_albedo(g.r + fmod(u.time, tau));
  return vec4f(select(vec3f(0.0), rgb, live), 1.0);
}
`;

const LOLIPOP_PRESENT_F16 = /* wgsl */ `
fn pcg1f(n: u32) -> u32 {
  var h = n * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  return (h >> 22u) ^ h;
}

fn rand11(f: f32) -> f32 {
  return f32(pcg1f(bitcast<u32>(f))) / f32(0xffffffffu);
}

fn rainbow(t: f32) -> vec3f {
  let th = f16(t);
  let rgb = vec3h(0.55, 0.4, 0.3)
    + vec3h(0.60, 0.61, 0.45)
    * cos(6.28318h * (vec3h(0.8, 0.75, 0.8) * th + vec3h(0.285, 0.54, 0.88)));
  return vec3f(rgb);
}

fn lolipop_albedo(x: f32) -> vec3f {
  let bands = 2.0h;
  let xh = f16(x);
  let bu = fract(xh * bands);
  let bv = floor(xh * bands) / bands;
  let col = vec3h(rainbow(f32(bv) + 0.2 * f32(bu)));
  let w = 1.0h - smoothstep(0.0h, 0.03h, bu) + smoothstep(0.07h, 0.1h, bu);
  return vec3f(mix(vec3h(1.0), col, w));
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
    presentF16: SRGB_F16 + MOD + PALETTE_F16 + COLORIZE_SMOOTH,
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
    presentF16: SRGB_F16 + MOD + LOLIPOP_PRESENT_F16,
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
    presentF16: SRGB_F16 + MOD + PALETTE_F16 + COLORIZE_ANGLE,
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
    // shader-f16: accumulate SAC in half (display-only; skips BLA steps same as f32).
    f16: {
      stateInit: /* wgsl */ `
  var stripe_sum: f16 = 0h;
  var stripe_count: f16 = 0h;
`,
      onStep: /* wgsl */ `
    {
      let ta = atan2(z_full.y, z_full.x);
      stripe_sum += f16(0.5 + 0.5 * sin(5.0 * ta));
      stripe_count += 1h;
    }
`,
      writeResult: /* wgsl */ `
  let interior = n >= f32(steps) - 0.5 && zz <= u.square_radius;
  let exit = select(1.0, 0.0, interior);
  let stripe = select(0.0, f32(stripe_sum / max(stripe_count, 1h)), stripe_count > 0.5h);
  textureStore(gbuffer, coord, gstore(vec4f(select(stripe, 0.0, interior), exit, 0.0, 0.0)));
`,
    },
    present: SRGB + MOD + PALETTE + COLORIZE_STRIPE,
    presentF16: SRGB_F16 + MOD + PALETTE_F16 + COLORIZE_STRIPE,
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
    presentF16: SRGB_F16 + MOD + PALETTE_F16 + COLORIZE_DISTANCE,
  },
};

/** Present snippet: f16 palette path when shader-f16 is enabled. */
export function presentFor(color, useF16) {
  if (useF16 && color.presentF16) return color.presentF16;
  return color.present;
}

export function formatStoreHelpers(_format) {
  return {
    storeEmpty: 'textureStore(gbuffer, coord, gstore(vec4f(0.0)));',
    storeCopy: 'textureStore(gbuffer, coord, gstore(prev));',
  };
}
