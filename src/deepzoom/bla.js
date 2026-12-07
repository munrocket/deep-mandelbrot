/**
 * Bivariate Linear Approximation (BLA) for Mandelbrot.
 *
 *   z_{n+l} ≈ A z_n + B c   when |z| < R
 *
 * Single step (Mandelbrot Z -> Z^2 + C):
 *   A = 2 Z,  B = 1,  R = ε |A|
 *
 * Merge:
 *   A_z = A_y A_x
 *   B_z = A_y B_x + B_y
 *   R_z = max(0, min(R_x, (R_y - |B_x| |c|) / |A_x|))
 *
 * Table: O(M) entries across log2(M) levels (non-overlapping merge tree).
 */
export function buildBLA(ref, opts = {}) {
  const eps = opts.eps ?? 1e-6;
  const cAbs = opts.cAbs ?? 0; // |c| bound for radius merge; 0 => ignore B term
  const M = ref.M;
  if (M < 2) {
    return { M: 0, L: 0, levels: [] };
  }

  // Level 0: single-step BLAs for each stored ref sample.
  // GPU/old packing starts at Z_1 = C (no Z_0 = 0 entry).
  const L = ilog2(Math.max(M - 1, 1)) + 1;
  const levels = new Array(L + 1);

  levels[0] = new Array(M);
  for (let m = 0; m < M; m++) {
    const Zx = ref.Zx[m];
    const Zy = ref.Zy[m];
    const Ax = 2 * Zx;
    const Ay = 2 * Zy;
    const Aabs = Math.hypot(Ax, Ay);
    const R = eps * Aabs;
    levels[0][m] = {
      Ax, Ay,
      Bx: 1, By: 0,
      r2: R * R,
      l: 1,
    };
  }

  let width = M;
  for (let level = 1; level <= L; level++) {
    const prev = levels[level - 1];
    width = (width + 1) >> 1;
    const cur = new Array(width);
    for (let dst = 0; dst < width; dst++) {
      const mx = dst << 1;
      const my = mx + 1;
      const x = prev[mx];
      if (!x) {
        cur[dst] = null;
        continue;
      }
      if (my < prev.length && prev[my] && (my << (level - 1)) < M) {
        cur[dst] = mergeBLA(prev[my], x, cAbs);
      } else {
        cur[dst] = x;
      }
    }
    levels[level] = cur;
  }

  return { M, L, levels };
}

function mergeBLA(y, x, cAbs) {
  // A_z = A_y * A_x  (complex)
  const Ax = y.Ax * x.Ax - y.Ay * x.Ay;
  const Ay = y.Ax * x.Ay + y.Ay * x.Ax;
  // B_z = A_y * B_x + B_y
  const Bx = y.Ax * x.Bx - y.Ay * x.By + y.Bx;
  const By = y.Ax * x.By + y.Ay * x.Bx + y.By;

  const xA = Math.hypot(x.Ax, x.Ay);
  const xB = Math.hypot(x.Bx, x.By);
  const Rx = Math.sqrt(Math.max(0, x.r2));
  const Ry = Math.sqrt(Math.max(0, y.r2));
  let Rz = Rx;
  if (xA > 0) {
    Rz = Math.min(Rx, Math.max(0, (Ry - xB * cAbs) / xA));
  }
  return {
    Ax, Ay, Bx, By,
    r2: Rz * Rz,
    l: x.l + y.l,
  };
}

/**
 * Largest BLA skip from iteration m with |z|^2 < r2.
 * Returns null if none.
 */
export function lookupBLA(bla, m, z2) {
  if (!bla || m < 0 || m >= bla.M) return null;
  // Walk from highest level that covers m
  for (let level = bla.L; level >= 0; level--) {
    const idx = m >> level;
    const row = bla.levels[level];
    if (!row || idx >= row.length) continue;
    const b = row[idx];
    if (b && b.l > 0 && z2 < b.r2 && (idx << level) === m) {
      return b;
    }
  }
  return null;
}

function ilog2(n) {
  let r = 0;
  while (n >>= 1) r++;
  return r;
}
