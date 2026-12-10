/**
 * Perturbation + rebasing (+ optional BLA) for Mandelbrot pixels.
 *
 *   z_{n+1} = 2 Z_m z_n + z_n^2 + c
 *   rebase when |Z_m + z_n| < |z_n|  →  z := Z+z, m := 0
 */
import { lookupBLA } from './bla.js';

/**
 * Iterate one pixel delta c = {x,y} (float, relative to reference C).
 * @returns {{ n: number, zx: number, zy: number, escaped: boolean }}
 */
export function perturbPixel(ref, c, opts = {}) {
  const maxIters = opts.maxIters ?? ref.M;
  const escapeR2 = opts.escapeR2 ?? 1e10;
  const bla = opts.bla ?? null;
  const maxBlaSteps = opts.maxBlaSteps ?? Infinity;
  const maxPerturb = opts.maxPerturb ?? Infinity;

  let zx = 0;
  let zy = 0;
  let m = 0;
  let n = 0;
  let blaSteps = 0;
  let perturbs = 0;

  const { Zx, Zy, M } = ref;

  while (n < maxIters && perturbs < maxPerturb && blaSteps < maxBlaSteps) {
    // Rebase when |Z+δ| < |δ| or ref exhausted
    const Zmx = m < M ? Zx[m] : 0;
    const Zmy = m < M ? Zy[m] : 0;
    const Zzx = Zmx + zx;
    const Zzy = Zmy + zy;
    const Zz2 = Zzx * Zzx + Zzy * Zzy;
    const z2 = zx * zx + zy * zy;

    let rebased = false;
    let Zrefx = Zmx;
    let Zrefy = Zmy;
    if (Zz2 < z2 || m + 1 >= M) {
      // δ ← Z+δ, then one step with implicit Z_0 = 0; resume at orbit[0]=Z_1
      zx = Zzx;
      zy = Zzy;
      Zrefx = 0;
      Zrefy = 0;
      rebased = true;
    }

    if (Zz2 >= escapeR2) {
      return { n, zx: Zzx, zy: Zzy, escaped: true, blaSteps };
    }

    // Try BLA skip (not across a rebase). ε=2^-24 → r2 ≪ 1e-2.
    let usedBla = false;
    if (bla && m > 0 && !rebased && blaSteps < (opts.maxBlaSteps ?? 1024)) {
      const z2bla = zx * zx + zy * zy;
      if (z2bla < 1e-2) {
        const b = lookupBLA(bla, m, z2bla);
        if (b) {
          // z <- A z + B c
          const nx = b.Ax * zx - b.Ay * zy + b.Bx * c.x - b.By * c.y;
          const ny = b.Ax * zy + b.Ay * zx + b.Bx * c.y + b.By * c.x;
          zx = nx;
          zy = ny;
          n += b.l;
          m += b.l;
          blaSteps++;
          usedBla = true;
        }
      }
    }

    if (usedBla) continue;

    // Full perturbation step: z <- (2Z + z) z + c
    const twZx = 2 * Zrefx + zx;
    const twZy = 2 * Zrefy + zy;
    const nx = twZx * zx - twZy * zy + c.x;
    const ny = twZx * zy + twZy * zx + c.y;
    zx = nx;
    zy = ny;
    n++;
    m = rebased ? 0 : m + 1;
    perturbs++;
  }

  const Zmx = m < M ? Zx[m] : 0;
  const Zmy = m < M ? Zy[m] : 0;
  return { n, zx: Zmx + zx, zy: Zmy + zy, escaped: false, blaSteps };
}

/**
 * Render a float32 iteration-count buffer with perturbation (+BLA).
 * View is centered at (centerX, centerY) with half-widths hx, hy,
 * both expressed as deltas relative to the reference point (already subtracted).
 */
export function renderPerturb(ref, width, height, view, opts = {}) {
  const { offsetX, offsetY, hx, hy } = view;
  const out = opts.out ?? new Float32Array(width * height);
  const bla = opts.bla ?? null;
  const maxIters = opts.maxIters ?? Math.min(ref.M, opts.iterations ?? ref.M);

  for (let j = 0; j < height; j++) {
    const v = ((j + 0.5) / height) * 2 - 1; // -1..1
    for (let i = 0; i < width; i++) {
      const u = ((i + 0.5) / width) * 2 - 1;
      const c = {
        x: offsetX + u * hx,
        y: offsetY + v * hy,
      };
      const r = perturbPixel(ref, c, { ...opts, maxIters, bla });
      out[j * width + i] = r.escaped ? r.n : maxIters;
    }
  }
  return out;
}
