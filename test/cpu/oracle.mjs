/**
 * BigDecimal Mandelbrot oracle for CPU↔GPU tests.
 * Pixel-center sampling + shader-matching lognu + packing-style stretch.
 */
import {
  BD0,
  add,
  sub,
  mul,
  bd,
  rounding,
  digitsForScale,
  cmp,
  toNumber,
} from '../../src/deepzoom/bd.js';
import { EXPORT_W, EXPORT_H, stretchGray } from '../e2e/packing.mjs';

export { EXPORT_W, EXPORT_H, stretchGray };

/** Clip coords for pixel center (same map as compute shader). */
export function pixelClip(px, py, width, height) {
  return {
    fx: (2 * (px + 0.5)) / width - 1,
    fy: 1 - (2 * (py + 0.5)) / height,
  };
}

/**
 * Map pixel → complex C with BigDecimal.
 * Rotation matches the shader: rotor=(sin φ, cos φ),
 *   δ = (zx·cos − zy·sin, zx·sin + zy·cos).
 * @param {{ x: string|number, y: string|number, hx: string|number, hy?: string|number, scale?: number, phi?: number }} aim
 */
export function pixelToComplex(aim, px, py, width = EXPORT_W, height = EXPORT_H) {
  const hx = bd(aim.hx != null ? aim.hx : aim.scale);
  const dig = digitsForScale(hx);
  const r = rounding(dig);
  const hy = aim.hy != null ? bd(aim.hy) : mul(hx, bd(height / width), r);
  const { fx, fy } = pixelClip(px, py, width, height);
  const zx = mul(hx, bd(fx), r);
  const zy = mul(hy, bd(fy), r);
  const phi = Number(aim.phi) || 0;
  let dx = zx;
  let dy = zy;
  if (phi !== 0) {
    const cos = bd(Math.cos(phi));
    const sin = bd(Math.sin(phi));
    dx = sub(mul(zx, cos, r), mul(zy, sin, r), r);
    dy = add(mul(zx, sin, r), mul(zy, cos, r), r);
  }
  return {
    Cx: add(bd(aim.x), dx, r),
    Cy: add(bd(aim.y), dy, r),
    digits: dig,
    rounding: r,
  };
}

/**
 * Full Mandelbrot at C with shader lognu:
 *   nu    = n - log2(log2(max(zz, 1.0001))) + 4
 *   lognu = log(nu + 1) * 5
 */
export function smoothLognu_BD(Cx, Cy, maxIters, r) {
  let zx = BD0;
  let zy = BD0;
  const er2 = bd(256);
  const two = bd(2);

  for (let n = 0; n < maxIters; n++) {
    const xx = mul(zx, zx, r);
    const yy = mul(zy, zy, r);
    const zz = add(xx, yy, r);
    if (cmp(zz, er2) >= 0) {
      let zzN = toNumber(zz);
      if (!(zzN === zzN) || !Number.isFinite(zzN)) zzN = 256 * 4;
      zzN = Math.min(zzN, 1e30);
      const nu = n - Math.log2(Math.log2(Math.max(zzN, 1.0001))) + 4;
      const lognu = Math.log(nu + 1) * 5;
      return { escaped: true, n, lognu, capped: false };
    }
    const xy2 = mul(mul(zx, zy, r), two, r);
    zx = add(sub(xx, yy, r), Cx, r);
    zy = add(xy2, Cy, r);
  }
  return { escaped: false, n: maxIters, lognu: 0, capped: true };
}

function probePixel(aim, px, py, width, height, maxIters) {
  const { Cx, Cy, rounding: r } = pixelToComplex(aim, px, py, width, height);
  return smoothLognu_BD(Cx, Cy, maxIters, r);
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
  const digits = digitsForScale(hx);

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
  for (const pt of pts) {
    const res = probePixel(aim, pt.x, pt.y, width, height, maxIters);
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
    for (const p of predicted) p.gray = 0;
  } else {
    for (const p of predicted) {
      p.gray = p.escaped ? stretchGray(p.lognu, lognuMin, lognuMax) : 0;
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
