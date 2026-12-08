/**
 * High-precision Mandelbrot reference orbit (BigDecimal → float storage).
 *
 * orbit[0] = Z_1 = C (not Z_0 = 0), with dZ/dC = 1.
 *   Z_0 = 0,  Z_{m+1} = Z_m^2 + C
 *
 * GPU packing uses dual-f32 (WebGPU has no f64):
 * each Z component is split into (hi, lo) f32 so the shader can recover ~15 digits.
 */
import {
  BD0, BD1, BD2, C, csqr, cadd, cmp, add, sub, mul,
  rounding, toNumber, digitsForScale, bd,
} from './bd.js';

/**
 * @param {import('./bd.js').BigDecimal|string|number} Cx
 * @param {import('./bd.js').BigDecimal|string|number} Cy
 * @param {number} maxIters
 * @param {{ escapeR2?: number, digits?: number, scale?: any }} [opts]
 */
export function computeReference(Cx, Cy, maxIters, opts = {}) {
  const escapeR2 = opts.escapeR2 ?? 65536; // |Z| > 256
  const digits = opts.digits ?? digitsForScale(opts.scale ?? BD1);
  const r = rounding(digits);

  const Cref = C(bd(Cx), bd(Cy));
  // Start at Z_1 = C, dZ/dC = 1  (same as old calcOrbit)
  let Zx = Cref.x;
  let Zy = Cref.y;
  let dx = BD1;
  let dy = BD0;

  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  const Dxa = new Float64Array(maxIters);
  const Dya = new Float64Array(maxIters);

  let M = maxIters;
  let nMax = maxIters;
  const er2 = bd(escapeR2);
  const POST_BAILOUT = 10; // keep a few samples after escape

  for (let i = 0; i < nMax; i++) {
    Zxa[i] = toNumber(Zx);
    Zya[i] = toNumber(Zy);
    Dxa[i] = toNumber(dx);
    Dya[i] = toNumber(dy);
    M = i + 1;

    const n2 = add(mul(Zx, Zx, r), mul(Zy, Zy, r), r);
    if (cmp(n2, er2) >= 0 && nMax === maxIters) {
      nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
    }

    if (i + 1 >= nMax) break;

    // dZ' = 2 Z dZ + 1
    const ndx = add(mul(BD2, sub(mul(Zx, dx, r), mul(Zy, dy, r), r), r), BD1, r);
    const ndy = mul(BD2, add(mul(Zx, dy, r), mul(Zy, dx, r), r), r);
    dx = ndx;
    dy = ndy;

    // Z <- Z^2 + C
    const Z = cadd(csqr({ x: Zx, y: Zy }, r), Cref, r);
    Zx = Z.x;
    Zy = Z.y;
  }

  return {
    Zx: Zxa.subarray(0, M),
    Zy: Zya.subarray(0, M),
    Dx: Dxa.subarray(0, M),
    Dy: Dya.subarray(0, M),
    M,
    C: Cref,
    digits,
  };
}

/** Split an f64 into (hi, lo) f32 parts so hi+lo recovers ~15 digits in dual-float math. */
export function splitDouble(x) {
  const hi = Math.fround(x);
  return [hi, x - hi];
}

/**
 * Pack orbit for GPU upload as dual-f32:
 *   orbit[i] = (Zx_hi, Zx_lo, Zy_hi, Zy_lo), orbit[0] = Z_1 = C
 * Derivatives stay on the CPU (BLA / DE); the fragment shader only needs Z.
 */
export function packOrbitTexture(ref) {
  const { Zx, Zy, M } = ref;
  const out = new Float32Array(M * 4);
  for (let i = 0; i < M; i++) {
    const [xhi, xlo] = splitDouble(Zx[i]);
    const [yhi, ylo] = splitDouble(Zy[i]);
    const o = i * 4;
    out[o] = xhi;
    out[o + 1] = xlo;
    out[o + 2] = yhi;
    out[o + 3] = ylo;
  }
  return out;
}

/**
 * Reference-orbit / max-iter budget from view scale:
 *   iters ≈ minIters · (1 + 1.5 · log10(mag)), mag ≈ 1/hx
 *
 * Examples (min=2048, cap=1e5): 1e0→2k, 1e4→14k, 1e8→26k, 1e12→38k.
 */
export function itersForScale(hx, opts = {}) {
  const minIters = opts.minIters ?? 2048;
  const maxIters = opts.maxIters ?? 10000000;
  const s = Math.abs(typeof hx === 'number' ? hx : toNumber(bd(hx)));
  if (!(s > 0) || !Number.isFinite(s)) return minIters;
  const mag = 1 / Math.max(s, 1e-300);
  const n = Math.ceil(minIters * (1 + 1.5 * Math.log10(Math.max(mag, 1))));
  return Math.max(minIters, Math.min(maxIters, n));
}
