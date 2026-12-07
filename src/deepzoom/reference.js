/**
 * High-precision Mandelbrot reference orbit for the GPU perturbation shader.
 *
 * Packing matches the fragment shader / old calcOrbit:
 * orbit[0] = Z_1 = C (not Z_0 = 0), with dZ/dC = 1.
 *
 *   Z_0 = 0,  Z_{m+1} = Z_m^2 + C
 *   texture stores Z_1, Z_2, … and derivatives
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
  const escapeR2 = opts.escapeR2 ?? 3e5;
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
  const er2 = bd(escapeR2);

  for (let i = 0; i < maxIters; i++) {
    Zxa[i] = toNumber(Zx);
    Zya[i] = toNumber(Zy);
    Dxa[i] = toNumber(dx);
    Dya[i] = toNumber(dy);

    const n2 = add(mul(Zx, Zx, r), mul(Zy, Zy, r), r);
    if (cmp(n2, er2) >= 0) {
      M = i + 1;
      break;
    }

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

/** Pack orbit as RGBA float data [Zx, Zy, Dx, Dy] per iteration (GPU texture). */
export function packOrbitTexture(ref) {
  const { Zx, Zy, Dx, Dy, M } = ref;
  const out = new Float32Array(M * 4);
  for (let i = 0; i < M; i++) {
    const o = i * 4;
    out[o] = Zx[i];
    out[o + 1] = Zy[i];
    out[o + 2] = Dx[i];
    out[o + 3] = Dy[i];
  }
  return out;
}
