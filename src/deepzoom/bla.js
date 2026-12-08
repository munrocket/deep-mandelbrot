/**
 * Bivariate Linear Approximation (BLA) for Mandelbrot.
 *
 *   z_{n+l} ≈ A z_n + B c   when |z|^2 < r2
 *
 * Single step: A = 2 Z, B = 1, R = ε |A|
 * Merge: A_z = A_y A_x, B_z = A_y B_x + B_y,
 *        R_z = max(0, min(R_x, (R_y - |B_x||c|)/|A_x|))
 *
 * Levels below minLevel are built transiently for merging, then dropped
 * from the kept table / GPU pack (Zhuoran cull when minLevel≥2).
 */

export function buildBLA(ref, opts = {}) {
  const eps = opts.eps ?? 1e-5;
  const cAbs = opts.cAbs ?? 0;
  const M = ref.M;
  if (M < 1) {
    return {
      M: 0, L: 0, minLevel: 0, levels: [], offsets: [], entries: null, entryCount: 0,
    };
  }

  const L = ilog2(Math.max(M - 1, 1)) + 1;
  const minLevel = Math.max(0, Math.min(opts.minLevel ?? 0, L));
  const levels = new Array(L + 1);

  // Level 0 — always needed to seed merges; discarded after if minLevel > 0.
  let prev = new Array(M);
  for (let m = 0; m < M; m++) {
    const Zx = ref.Zx[m];
    const Zy = ref.Zy[m];
    const Ax = 2 * Zx;
    const Ay = 2 * Zy;
    const Aabs = Math.hypot(Ax, Ay);
    // Skip near-critical Z≈0 (nonlinear / invalid for BLA)
    if (!(Aabs > 1e-30)) {
      prev[m] = { Ax: 0, Ay: 0, Bx: 0, By: 0, r2: 0, l: 0 };
      continue;
    }
    const R = eps * Aabs;
    prev[m] = {
      Ax, Ay,
      Bx: 1, By: 0,
      r2: R * R,
      l: 1,
    };
  }
  if (minLevel === 0) {
    levels[0] = prev;
  } else {
    levels[0] = null;
  }

  let width = M;
  for (let level = 1; level <= L; level++) {
    width = (width + 1) >> 1;
    const cur = new Array(width);
    for (let dst = 0; dst < width; dst++) {
      const mx = dst << 1;
      const my = mx + 1;
      const x = prev[mx];
      if (!x || !x.l) {
        cur[dst] = { Ax: 0, Ay: 0, Bx: 0, By: 0, r2: 0, l: 0 };
        continue;
      }
      if (my < prev.length && prev[my] && prev[my].l && (my << (level - 1)) < M) {
        cur[dst] = mergeBLA(prev[my], x, cAbs);
      } else {
        cur[dst] = { ...x };
      }
    }
    if (level >= minLevel) {
      levels[level] = cur;
    } else {
      levels[level] = null;
    }
    // Drop previous level once merged if it won't be kept.
    if (level - 1 < minLevel) {
      prev = cur;
    } else {
      prev = cur;
    }
  }

  const packed = packBLA(levels, M, L, { minLevel });
  return { M, L, minLevel, levels, ...packed };
}

function mergeBLA(y, x, cAbs) {
  const Ax = y.Ax * x.Ax - y.Ay * x.Ay;
  const Ay = y.Ax * x.Ay + y.Ay * x.Ax;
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
 * Pack BLA tree for GPU:
 *   entries: Float32Array, 8 words per entry
 *     [ax, ay, bx, by, r2, l_u32, 0, 0]  (l stored as raw u32 bits)
 *   offsets: Uint32Array[L+1] — start index of each level in entries
 *            (levels below minLevel are omitted; their offsets stay 0)
 */
export function packBLA(levels, M, L, opts = {}) {
  const minLevel = Math.max(0, Math.min(opts.minLevel ?? 0, L));
  const offsets = new Uint32Array(L + 1);
  let total = 0;
  for (let level = minLevel; level <= L; level++) {
    offsets[level] = total;
    const row = levels[level];
    total += row ? row.length : 0;
  }
  const entries = new Float32Array(total * 8);
  const entriesU32 = new Uint32Array(entries.buffer);
  for (let level = minLevel; level <= L; level++) {
    const row = levels[level];
    if (!row) continue;
    const base = offsets[level];
    for (let i = 0; i < row.length; i++) {
      const b = row[i] || { Ax: 0, Ay: 0, Bx: 0, By: 0, r2: 0, l: 0 };
      const o = (base + i) * 8;
      entries[o] = b.Ax;
      entries[o + 1] = b.Ay;
      entries[o + 2] = b.Bx;
      entries[o + 3] = b.By;
      entries[o + 4] = b.r2;
      entriesU32[o + 5] = b.l >>> 0;
      entries[o + 6] = 0;
      entries[o + 7] = 0;
    }
  }
  return { offsets, entries, entryCount: total, minLevel };
}

/** Pack offsets+entries into one buffer for a single storage binding.
 *  Layout: u32 L, u32 M, u32 minLevel, u32 entryCount,
 *          u32 offsets[64] (fixed, unused slots 0),
 *          f32 entries[entryCount * 8]
 */
export function packBLABuffer(bla) {
  if (!bla || !bla.M) {
    const empty = new ArrayBuffer(16 + 64 * 4 + 32);
    return new Float32Array(empty);
  }
  const { L, M, offsets, entries } = bla;
  const minLevel = bla.minLevel ?? 0;
  const headerU32 = 4 + 64; // L,M,minLevel,entryCount + 64 offsets
  const bytes = headerU32 * 4 + entries.byteLength;
  const buf = new ArrayBuffer(((bytes + 15) & ~15));
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = L;
  u32[1] = M;
  u32[2] = minLevel;
  u32[3] = entries.length / 8; // entry count
  for (let i = 0; i <= L; i++) {
    u32[4 + i] = offsets[i];
  }
  f32.set(entries, headerU32);
  return f32;
}

export function lookupBLA(bla, m, z2) {
  if (!bla || m < 0 || m >= bla.M) return null;
  const minLevel = bla.minLevel ?? 0;
  for (let level = bla.L; level >= minLevel; level--) {
    if ((m & ((1 << level) - 1)) !== 0) continue;
    const idx = m >> level;
    const row = bla.levels[level];
    if (!row || idx >= row.length) continue;
    const b = row[idx];
    if (b && b.l > 0 && z2 < b.r2) return b;
  }
  return null;
}

function ilog2(n) {
  let r = 0;
  n = n >>> 0;
  while (n >>= 1) r++;
  return r;
}
