/**
 * Bivariate Linear Approximation (BLA) for Mandelbrot.
 *
 *   z_{n+l} ≈ A z_n + B c   when |z|^2 < r2
 *
 * Mandelbrot single step (degree 2: sqr then add):
 *   A = 2 Z,  B = 1,  R = ε |A|   (= 2 ε |Z|)
 * Merge (y ∘ x):
 *   A_z = A_y A_x,  B_z = A_y B_x + B_y
 *   R_z = max(0, min(R_x, (R_y - |B_x| |c|) / |A_x|))
 *
 * Orbit layout is Z_1..Z_M at indices 0..M-1 (no Z_0), so alignment is
 * m ≡ 0 (mod 2^level).
 *
 * Levels below minLevel (default 0) are merged through then dropped from the
 * GPU pack. Default ε = 2^-24 (Fraktaler-3 / f32 mantissa).
 */

/** @typedef {{ Ax: number, Ay: number, Bx: number, By: number, r2: number, l: number }} BlaEntry */

export function buildBLA(ref, opts = {}) {
  const eps = opts.eps ?? Math.pow(2, -24);
  const cAbs = opts.cAbs ?? 0;
  const M = ref.M;
  if (M < 1) {
    return {
      M: 0, L: 0, minLevel: 0, levels: null, offsets: new Uint32Array(0),
      entries: new Float32Array(0), entryCount: 0, entriesU32: new Uint32Array(0),
    };
  }

  // L = ilog2(M - 1) + 1
  const L = ilog2(Math.max(M - 1, 1)) + 1;
  const minLevel = Math.max(0, Math.min(opts.minLevel ?? 0, L));

  const levelWidths = new Uint32Array(L + 1);
  levelWidths[0] = M;
  for (let level = 1; level <= L; level++) {
    levelWidths[level] = (levelWidths[level - 1] + 1) >> 1;
  }
  const offsets = new Uint32Array(L + 1);
  let entryCount = 0;
  for (let level = minLevel; level <= L; level++) {
    offsets[level] = entryCount;
    entryCount += levelWidths[level];
  }
  const entries = new Float32Array(entryCount * 8);
  const entriesU32 = new Uint32Array(entries.buffer);

  // Ping-pong SoA (store R, not r2, to avoid sqrt in merges).
  let pAx = new Float64Array(M);
  let pAy = new Float64Array(M);
  let pBx = new Float64Array(M);
  let pBy = new Float64Array(M);
  let pR = new Float64Array(M);
  let pL = new Uint32Array(M);
  let cAx = new Float64Array(M);
  let cAy = new Float64Array(M);
  let cBx = new Float64Array(M);
  let cBy = new Float64Array(M);
  let cR = new Float64Array(M);
  let cL = new Uint32Array(M);

  // Level 0: A = 2Z, B = 1, R = max(0, ε|A| − |c|/|A|) (Fraktaler-3).
  // Build A from f64 Z (GPU orbit is double-single; packing still stores A as f32).
  // Keep l=1 even when R=0 so merges still compose A/B (lookup ignores r2=0).
  const Zx = ref.Zx;
  const Zy = ref.Zy;
  for (let i = 0; i < M; i++) {
    const ax = 2 * Zx[i];
    const ay = 2 * Zy[i];
    const a2 = ax * ax + ay * ay;
    // Near-critical Z≈0 → invalid.
    if (!(a2 > 1e-60)) continue;
    const Aabs = Math.sqrt(a2);
    pAx[i] = ax;
    pAy[i] = ay;
    pBx[i] = 1;
    pBy[i] = 0;
    pR[i] = Math.max(0, eps * Aabs - cAbs / Aabs);
    pL[i] = 1;
  }

  let w = M;
  if (minLevel === 0) {
    packLevel(entries, entriesU32, offsets[0], pAx, pAy, pBx, pBy, pR, pL, w);
  }

  for (let level = 1; level <= L; level++) {
    const dstW = levelWidths[level];
    cL.fill(0, 0, dstW);

    const shift = level - 1;
    for (let dst = 0; dst < dstW; dst++) {
      const mx = dst << 1;
      const lx = pL[mx];
      if (!lx) continue;

      const my = mx + 1;
      // Pair with next entry when (my << (level-1)) + 1 < M
      if (my < w && pL[my] && (my << shift) + 1 < M) {
        const xAx = pAx[mx], xAy = pAy[mx], xBx = pBx[mx], xBy = pBy[mx], Rx = pR[mx];
        const yAx = pAx[my], yAy = pAy[my], yBx = pBx[my], yBy = pBy[my], Ry = pR[my];

        // A_z = A_y A_x,  B_z = A_y B_x + B_y
        const Ax = yAx * xAx - yAy * xAy;
        const Ay = yAx * xAy + yAy * xAx;
        const Bx = yAx * xBx - yAy * xBy + yBx;
        const By = yAx * xBy + yAy * xBx + yBy;
        if (!Number.isFinite(Ax) || !Number.isFinite(Ay)
          || !Number.isFinite(Bx) || !Number.isFinite(By)) {
          continue;
        }

        // R_z = min(R_x, max(0, (R_y - |B_x| |c|) / |A_x|))
        const xA = Math.sqrt(xAx * xAx + xAy * xAy);
        const xB = Math.sqrt(xBx * xBx + xBy * xBy);
        let Rz = Rx;
        if (xA > 0) {
          const cand = (Ry - xB * cAbs) / xA;
          if (cand < Rz) Rz = cand;
          if (Rz < 0) Rz = 0;
        }

        cAx[dst] = Ax;
        cAy[dst] = Ay;
        cBx[dst] = Bx;
        cBy[dst] = By;
        cR[dst] = Rz;
        cL[dst] = lx + pL[my];
      } else {
        cAx[dst] = pAx[mx];
        cAy[dst] = pAy[mx];
        cBx[dst] = pBx[mx];
        cBy[dst] = pBy[mx];
        cR[dst] = pR[mx];
        cL[dst] = lx;
      }
    }

    if (level >= minLevel) {
      packLevel(entries, entriesU32, offsets[level], cAx, cAy, cBx, cBy, cR, cL, dstW);
    }

    let t;
    t = pAx; pAx = cAx; cAx = t;
    t = pAy; pAy = cAy; cAy = t;
    t = pBx; pBx = cBx; cBx = t;
    t = pBy; pBy = cBy; cBy = t;
    t = pR; pR = cR; cR = t;
    t = pL; pL = cL; cL = t;
    w = dstW;
  }

  return {
    M, L, minLevel, levels: null, offsets, entries, entryCount, entriesU32,
  };
}

function packLevel(entries, entriesU32, baseIdx, Ax, Ay, Bx, By, R, Lskip, width) {
  for (let i = 0; i < width; i++) {
    const l = Lskip[i];
    if (!l) continue;
    const ax = Ax[i];
    const ay = Ay[i];
    const bx = Bx[i];
    const by = By[i];
    const r = R[i];
    // f32 pack: drop overflows / NaNs (long merges at deep zoom).
    if (!Number.isFinite(ax) || !Number.isFinite(ay)
      || !Number.isFinite(bx) || !Number.isFinite(by)
      || !Number.isFinite(r)) {
      continue;
    }
    const o = (baseIdx + i) * 8;
    entries[o] = ax;
    entries[o + 1] = ay;
    entries[o + 2] = bx;
    entries[o + 3] = by;
    entries[o + 4] = r * r;
    entriesU32[o + 5] = l;
  }
}

/**
 * Pack already-built object-array levels (legacy / tests).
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
    }
  }
  return { offsets, entries, entryCount: total, minLevel, entriesU32 };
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
  u32[3] = entries.length / 8;
  for (let i = 0; i <= L; i++) {
    u32[4 + i] = offsets[i];
  }
  f32.set(entries, headerU32);
  return f32;
}

function ctz32(n) {
  n = n >>> 0;
  if (n === 0) return 32;
  let c = 0;
  while ((n & 1) === 0) { n >>>= 1; c++; }
  return c;
}

/**
 * Longest valid BLA starting at orbit index m with |z|^2 = z2.
 */
export function lookupBLA(bla, m, z2) {
  if (!bla || m <= 0 || m >= bla.M) return null;
  const minLevel = bla.minLevel ?? 0;

  if (bla.entries && bla.offsets) {
    const entries = bla.entries;
    const u32 = bla.entriesU32 || new Uint32Array(entries.buffer, entries.byteOffset, entries.length);
    const offsets = bla.offsets;
    // m ≡ 0 (mod 2^k) for k ≤ ctz(m); start at the highest eligible level.
    let level = Math.min(bla.L, ctz32(m));
    for (; level >= minLevel; level--) {
      const idx = m >> level;
      const o = (offsets[level] + idx) * 8;
      if (o + 5 >= entries.length) continue;
      const l = u32[o + 5];
      if (l > 0 && z2 < entries[o + 4]) {
        return {
          Ax: entries[o], Ay: entries[o + 1],
          Bx: entries[o + 2], By: entries[o + 3],
          r2: entries[o + 4], l,
        };
      }
    }
    return null;
  }

  // Legacy object levels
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
