/**
 * High-precision Mandelbrot reference orbit (BigDecimal → float storage).
 *
 * orbit[0] = Z_1 = C (not Z_0 = 0).
 *   Z_0 = 0,  Z_{m+1} = Z_m^2 + C
 *
 * GPU packing is double-single vec4 per sample: (x_hi, y_hi, x_lo, y_lo).
 * Optional Dx/Dy (dZ/dC) only when opts.derivatives === true.
 */
import {
  BD0, BD1, BD2, C, csqr, cadd, cmp, add, sub, mul,
  rounding, toNumber, digitsForScale, bd,
} from './bd.js';

/**
 * @param {import('./bd.js').BigDecimal|string|number} Cx
 * @param {import('./bd.js').BigDecimal|string|number} Cy
 * @param {number} maxIters
 * @param {{ escapeR2?: number, digits?: number, scale?: any, derivatives?: boolean }} [opts]
 */
export function computeReference(Cx, Cy, maxIters, opts = {}) {
  const escapeR2 = opts.escapeR2 ?? 65536; // |Z| > 256
  const digits = opts.digits ?? digitsForScale(opts.scale ?? BD1);
  const wantDeriv = opts.derivatives === true;
  const r = rounding(digits);

  const Cref = C(bd(Cx), bd(Cy));
  // Start at Z_1 = C
  let Zx = Cref.x;
  let Zy = Cref.y;
  let dx = wantDeriv ? BD1 : null;
  let dy = wantDeriv ? BD0 : null;

  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  const Dxa = wantDeriv ? new Float64Array(maxIters) : null;
  const Dya = wantDeriv ? new Float64Array(maxIters) : null;

  let M = maxIters;
  let nMax = maxIters;
  const er2 = bd(escapeR2);
  const POST_BAILOUT = 10; // keep a few samples after escape

  for (let i = 0; i < nMax; i++) {
    Zxa[i] = toNumber(Zx);
    Zya[i] = toNumber(Zy);
    if (wantDeriv) {
      Dxa[i] = toNumber(dx);
      Dya[i] = toNumber(dy);
    }
    M = i + 1;

    const n2 = add(mul(Zx, Zx, r), mul(Zy, Zy, r), r);
    if (cmp(n2, er2) >= 0 && nMax === maxIters) {
      nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
    }

    if (i + 1 >= nMax) break;

    if (wantDeriv) {
      // dZ' = 2 Z dZ + 1
      const ndx = add(mul(BD2, sub(mul(Zx, dx, r), mul(Zy, dy, r), r), r), BD1, r);
      const ndy = mul(BD2, add(mul(Zx, dy, r), mul(Zy, dx, r), r), r);
      dx = ndx;
      dy = ndy;
    }

    // Z <- Z^2 + C
    const Z = cadd(csqr({ x: Zx, y: Zy }, r), Cref, r);
    Zx = Z.x;
    Zy = Z.y;
  }

  return {
    Zx: Zxa.subarray(0, M),
    Zy: Zya.subarray(0, M),
    Dx: wantDeriv ? Dxa.subarray(0, M) : null,
    Dy: wantDeriv ? Dya.subarray(0, M) : null,
    M,
    C: Cref,
    digits,
  };
}

/**
 * Pack orbit for GPU upload as double-single (1×vec4 per sample):
 *   orbit[i] = (x_hi, y_hi, x_lo, y_lo)  with Z ≈ hi + lo
 * orbit[0] = Z_1 = C.
 * Keeps ~48 bits through 2 Z w on the GPU (plain f32 hi+lo collapses).
 */
export function packOrbitTexture(ref) {
  const { Zx, Zy, M } = ref;
  const out = new Float32Array(M * 4);
  for (let i = 0; i < M; i++) {
    const o = i * 4;
    const xh = Math.fround(Zx[i]);
    const yh = Math.fround(Zy[i]);
    out[o] = xh;
    out[o + 1] = yh;
    out[o + 2] = Math.fround(Zx[i] - xh);
    out[o + 3] = Math.fround(Zy[i] - yh);
  }
  return out;
}

/**
 * Reference-orbit / max-iter budget from view scale:
 *   mag ≈ 1/hx, L = log10(mag)
 *   iters ≈ minIters + (55000 - minIters) · L / 15
 * so scale ~1e-15 (L=15) → ~55k.
 *
 * Examples (min=2048): 1e0→2k, 1e5→20k, 1e10→37k, 1e15→55k.
 */
export function itersForScale(hx, opts = {}) {
  const minIters = opts.minIters ?? 2048;
  const maxIters = opts.maxIters ?? 10000000;
  const s = Math.abs(typeof hx === 'number' ? hx : toNumber(bd(hx)));
  if (!(s > 0) || !Number.isFinite(s)) return minIters;
  const mag = 1 / Math.max(s, 1e-300);
  const L = Math.log10(Math.max(mag, 1));
  const n = Math.ceil(minIters + (55000 - minIters) * (L / 15));
  return Math.max(minIters, Math.min(maxIters, n));
}
