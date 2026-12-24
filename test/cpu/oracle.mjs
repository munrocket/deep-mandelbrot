/**
 * Mandelbrot oracle for CPU↔GPU tests.
 * Pixel → C in jampary Real. The orbit uses the reference CPU
 * step (same z²+C, no decimal rounding per iteration).
 * Pixel-center sampling + shader-matching lognu + packing-style stretch.
 */
import { clone } from 'jampary';
import {
  realFrom,
  cameraSpec,
  digitsForScale,
} from '../../src/deepzoom/scale.js';
import { mandelbrotLognu } from '../../src/deepzoom/reference.js';
import { EXPORT_W, EXPORT_H, stretchGray } from '../e2e/packing.mjs';

export { EXPORT_W, EXPORT_H, stretchGray };

/** Extra decimal digits on top of digitsForScale (guard K=2) for the CPU orbit. */
const CPU_EXTRA_DIGITS = 8;

function cpuDigits(hx) {
  return digitsForScale(hx) + CPU_EXTRA_DIGITS;
}

/**
 * G-buffer is rgba16float, so the PNG stretch sees this bin.
 * Float16Array is round-ties-to-even; Node 20 has no Float16Array, so the
 * same rounding is done on the f32 bits.
 */
const f16Box = typeof Float16Array === 'function' ? new Float16Array(1) : null;
const f32Box = new Float32Array(1);
const u32Box = new Uint32Array(f32Box.buffer);

function lognuAsF16(x) {
  if (f16Box) {
    f16Box[0] = x;
    return f16Box[0];
  }
  return roundTiesToEvenF16(x);
}

function f16BitsToNumber(bits) {
  const sign = bits & 0x8000 ? -1 : 1;
  const exp = (bits >>> 10) & 0x1f;
  const frac = bits & 0x3ff;
  if (exp === 0) return sign * frac * 2 ** -24;
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return sign * (1 + frac / 1024) * 2 ** (exp - 15);
}

function roundTiesToEvenF16(x) {
  f32Box[0] = x;
  const bits = u32Box[0];
  const sign = (bits >>> 16) & 0x8000;
  const exp = (bits >>> 23) & 0xff;
  const mant = bits & 0x7fffff;
  if (exp === 0xff) return mant === 0 ? (sign ? -Infinity : Infinity) : NaN;
  if (exp === 0) return sign ? -0 : 0;
  const unbiased = exp - 127;
  if (unbiased > 15) return sign ? -Infinity : Infinity;
  if (unbiased < -25) return sign ? -0 : 0;

  if (unbiased < -14) {
    const sig = mant | 0x800000;
    const shift = -unbiased - 1;
    const low = sig & ((1 << shift) - 1);
    const half = 1 << (shift - 1);
    let mag = sig >>> shift;
    if (low > half || (low === half && (mag & 1))) mag += 1;
    if (mag === 0) return sign ? -0 : 0;
    if (mag === 0x400) return f16BitsToNumber(sign | (1 << 10));
    return f16BitsToNumber(sign | mag);
  }

  const low = mant & 0x1fff;
  let frac = mant >>> 13;
  if (low > 0x1000 || (low === 0x1000 && (frac & 1))) frac += 1;
  let e = unbiased + 15;
  if (frac === 0x400) {
    frac = 0;
    e += 1;
  }
  if (e >= 31) return sign ? -Infinity : Infinity;
  return f16BitsToNumber(sign | (e << 10) | frac);
}

/**
 * Round-toward-zero (truncate) f32 → f16.
 * WebGPU / Metal rgba16float textureStore is permitted to use RTZ (Apple Silicon)
 * or RNE (Vulkan/DX12), so valid GPU outputs can land in either adjacent f16 bin.
 */
function truncToZeroF16(x) {
  f32Box[0] = x;
  const bits = u32Box[0];
  const sign = (bits >>> 16) & 0x8000;
  const exp = (bits >>> 23) & 0xff;
  const mant = bits & 0x7fffff;
  if (exp === 0xff) return mant === 0 ? (sign ? -Infinity : Infinity) : NaN;
  if (exp === 0) return sign ? -0 : 0;
  const unbiased = exp - 127;
  if (unbiased > 15) return f16BitsToNumber(sign | 0x7bff);
  if (unbiased < -24) return sign ? -0 : 0;
  if (unbiased < -14) {
    const sig = mant | 0x800000;
    const shift = -unbiased - 1;
    const mag = sig >>> shift;
    return mag === 0 ? (sign ? -0 : 0) : f16BitsToNumber(sign | mag);
  }
  const frac = mant >>> 13;
  const e = unbiased + 15;
  return f16BitsToNumber(sign | (e << 10) | frac);
}

/** Clip coords for pixel center (same map as compute shader). */
export function pixelClip(px, py, width, height) {
  return {
    fx: (2 * (px + 0.5)) / width - 1,
    fy: 1 - (2 * (py + 0.5)) / height,
  };
}

/**
 * Map pixel → complex C with jampary Real.
 * Rotation matches the shader: rotor=(sin φ, cos φ),
 *   δ = (zx·cos − zy·sin, zx·sin + zy·cos).
 * @param {{ x: string|number, y: string|number, hx: string|number, hy?: string|number, scale?: number, phi?: number }} aim
 */
export function pixelToComplex(aim, px, py, width = EXPORT_W, height = EXPORT_H) {
  const hx0 = realFrom(aim.hx != null ? aim.hx : aim.scale);
  const dig = cpuDigits(hx0);
  const spec = cameraSpec(hx0, dig);
  const hx = realFrom(hx0, spec);
  const hy = aim.hy != null ? realFrom(aim.hy, spec) : clone(hx).mulNumber(height / width);
  const { fx, fy } = pixelClip(px, py, width, height);
  const zx = clone(hx).mulNumber(fx);
  const zy = clone(hy).mulNumber(fy);
  const phi = Number(aim.phi) || 0;
  let dx = zx;
  let dy = zy;
  if (phi !== 0) {
    const cos = Math.cos(phi);
    const sin = Math.sin(phi);
    dx = clone(zx).mulNumber(cos).sub(clone(zy).mulNumber(sin));
    dy = clone(zx).mulNumber(sin).add(clone(zy).mulNumber(cos));
  }
  return {
    Cx: clone(realFrom(aim.x, spec)).add(dx),
    Cy: clone(realFrom(aim.y, spec)).add(dy),
    digits: dig,
  };
}

/**
 * Full Mandelbrot at C with shader lognu:
 *   nu    = n - log2(log2(max(zz, 1.0001))) + 4
 *   lognu = log(nu + 1) * 5
 * Iteration is the reference CPU orbit.
 */
export function smoothLognu_BD(Cx, Cy, maxIters, digits, onProgress) {
  const d = typeof digits === 'number' ? digits : 16;
  return mandelbrotLognu(Cx, Cy, maxIters, d, onProgress);
}

function probePixel(aim, px, py, width, height, maxIters, onProgress) {
  const { Cx, Cy, digits } = pixelToComplex(aim, px, py, width, height);
  return smoothLognu_BD(Cx, Cy, maxIters, digits, onProgress);
}

/**
 * Uniform pixel-center sample grid (fair clip map). Deep zooms use a coarser
 * grid so BD cost stays manageable.
 */
export function sampleGridPoints(width = EXPORT_W, height = EXPORT_H, opts = {}) {
  const digits = opts.digits != null ? opts.digits : 16;
  const gridW = opts.gridW != null ? opts.gridW : digits <= 32 ? 8 : 3;
  const gridH = opts.gridH != null ? opts.gridH : digits <= 32 ? 6 : 3;
  const points = [];
  for (let gy = 0; gy < gridH; gy++) {
    for (let gx = 0; gx < gridW; gx++) {
      points.push({
        x: Math.min(width - 1, Math.floor(((gx + 0.5) / gridW) * width)),
        y: Math.min(height - 1, Math.floor(((gy + 0.5) / gridH) * height)),
      });
    }
  }
  return { points, gridW, gridH };
}

/**
 * Sample grid → lognuMin/lognuMax, then predicted gray per probe.
 *
 * @returns {{
 *   predicted: Array<{ x: number, y: number, escaped: boolean, capped: boolean, lognu: number, n: number, gray: number }>,
 *   lognuMin: number, lognuMax: number, exterior: number, maxIters: number, usedGrid: boolean, digits: number,
 *   gridW: number, gridH: number
 * }}
 */
export function estimateStretchAndPredict(aim, points, opts = {}) {
  const width = opts.width || EXPORT_W;
  const height = opts.height || EXPORT_H;
  const maxIters = opts.maxIters;
  const hx = aim.hx != null ? aim.hx : aim.scale;
  const digits = cpuDigits(hx);

  let pts = points;
  let gridW = opts.gridW || 0;
  let gridH = opts.gridH || 0;
  if (!pts || !pts.length) {
    const sampled = sampleGridPoints(width, height, {
      digits,
      gridW: opts.gridW,
      gridH: opts.gridH,
    });
    pts = sampled.points;
    gridW = sampled.gridW;
    gridH = sampled.gridH;
  }

  let lognuMin = Infinity;
  let lognuMax = -Infinity;
  let exterior = 0;

  const predicted = [];
  const onProgress = opts.onProgress;
  for (let i = 0; i < pts.length; i++) {
    const pt = pts[i];
    const t0 = performance.now();
    const res = probePixel(
      aim, pt.x, pt.y, width, height, maxIters,
      onProgress
        ? (n, limit) => onProgress({
          i, total: pts.length, x: pt.x, y: pt.y, n, limit, ms: performance.now() - t0,
        })
        : undefined,
    );
    if (onProgress) {
      onProgress({
        i,
        total: pts.length,
        x: pt.x,
        y: pt.y,
        n: res.n,
        limit: maxIters,
        done: true,
        res,
        ms: performance.now() - t0,
      });
    }
    if (res.escaped) {
      exterior++;
      if (res.lognu < lognuMin) lognuMin = res.lognu;
      if (res.lognu > lognuMax) lognuMax = res.lognu;
    }
    predicted.push({
      x: pt.x,
      y: pt.y,
      escaped: res.escaped,
      capped: res.capped,
      lognu: res.lognu,
      n: res.n,
      gray: 0,
    });
  }

  if (exterior === 0) {
    lognuMin = 0;
    lognuMax = 0;
    for (const p of predicted) {
      p.gray = 0;
      p.grayMin = 0;
      p.grayMax = 0;
    }
  } else {
    // PNG gray uses the full-image stretch. The sample span is much narrower.
    // Hardware rgba16float textureStore may round RNE or RTZ (Metal), so accept
    // either adjacent f16 bin via [grayMin, grayMax].
    const lo = Number.isFinite(opts.stretchMin) ? opts.stretchMin : lognuMin;
    const hi = Number.isFinite(opts.stretchMax) ? opts.stretchMax : lognuMax;
    for (const p of predicted) {
      if (!p.escaped) {
        p.gray = 0;
        p.grayMin = 0;
        p.grayMax = 0;
      } else {
        const gRne = stretchGray(lognuAsF16(p.lognu), lo, hi);
        const gRtz = stretchGray(truncToZeroF16(p.lognu), lo, hi);
        p.gray = gRne;
        p.grayMin = Math.min(gRne, gRtz);
        p.grayMax = Math.max(gRne, gRtz);
      }
    }
  }

  return {
    predicted,
    lognuMin,
    lognuMax,
    exterior,
    maxIters,
    digits,
    gridW,
    gridH,
  };
}

/** Build aim from a fixtures.json entry. */
export function aimFromFixture(fixture, width = EXPORT_W, height = EXPORT_H) {
  const hx = fixture.scale;
  // Keep scale as string when Number would underflow (e.g. 2.667e-1000).
  const hxN = Number(hx);
  const aspect = height / width;
  let hy;
  if (Number.isFinite(hxN) && hxN !== 0) {
    hy = hxN * aspect;
  } else {
    const m = String(hx).trim().match(/^([+-]?\d*\.?\d+)e([+-]?\d+)$/i);
    hy = m ? `${Number(m[1]) * aspect}e${m[2]}` : hx;
  }
  return {
    x: fixture.x,
    y: fixture.y,
    hx,
    hy,
    scale: hx,
    phi: Number(fixture.phi) || 0,
  };
}

/**
 * Pairwise order agreement between BD lognu and PNG gray among exterior samples.
 * @returns {{ agree: number, total: number, ratio: number }}
 */
export function pairwiseOrderAgreement(predicted, pngGrayAt) {
  const ext = [];
  for (const p of predicted) {
    const g = pngGrayAt(p.x, p.y);
    if (p.escaped && g > 0) ext.push({ lognu: p.lognu, g });
  }
  let agree = 0;
  let total = 0;
  for (let i = 0; i < ext.length; i++) {
    for (let j = i + 1; j < ext.length; j++) {
      const dLognu = Math.sign(ext[i].lognu - ext[j].lognu);
      const dg = Math.sign(ext[i].g - ext[j].g);
      if (dLognu === 0 || dg === 0) continue;
      total++;
      if (dLognu === dg) agree++;
    }
  }
  return { agree, total, ratio: total ? agree / total : 1 };
}
