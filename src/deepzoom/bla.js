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
 *   |A_z| = |A_y| |A_x|  (complex multiply — saves a sqrt per merge)
 *
 * Orbit layout is Z_1..Z_M at indices 0..M-1 (no Z_0), so alignment is
 * m ≡ 0 (mod 2^level).
 *
 * Levels below minLevel (default 0) are merged through then dropped from the
 * GPU pack. Default ε = 2^-24 (Fraktaler-3 / f32 mantissa).
 */

/** @typedef {{ Ax: number, Ay: number, Bx: number, By: number, r2: number, l: number }} BlaEntry */

/** Reused ping-pong slab across builds (grows with max M seen). */
let _slab = null;
let _slabM = 0;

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

  // 14×f64 channels: p/c × (Ax,Ay,Bx,By,R,Aabs,Babs) + 2×u32 L-skip
  const channels = 14;
  const need = M * channels * 8 + M * 2 * 4;
  if (!_slab || _slabM < M || _slab.byteLength < need) {
    _slabM = M;
    _slab = new ArrayBuffer(need);
  }
  const cap = _slabM;
  const f64 = new Float64Array(_slab, 0, cap * channels);
  const u32 = new Uint32Array(_slab, cap * channels * 8, cap * 2);
  u32.fill(0, 0, M);
  u32.fill(0, cap, cap + M);

  let pAx = f64.subarray(0, M);
  let pAy = f64.subarray(cap, cap + M);
  let pBx = f64.subarray(cap * 2, cap * 2 + M);
  let pBy = f64.subarray(cap * 3, cap * 3 + M);
  let pR = f64.subarray(cap * 4, cap * 4 + M);
  let pAabs = f64.subarray(cap * 5, cap * 5 + M);
  let pBabs = f64.subarray(cap * 6, cap * 6 + M);
  let cAx = f64.subarray(cap * 7, cap * 7 + M);
  let cAy = f64.subarray(cap * 8, cap * 8 + M);
  let cBx = f64.subarray(cap * 9, cap * 9 + M);
  let cBy = f64.subarray(cap * 10, cap * 10 + M);
  let cR = f64.subarray(cap * 11, cap * 11 + M);
  let cAabs = f64.subarray(cap * 12, cap * 12 + M);
  let cBabs = f64.subarray(cap * 13, cap * 13 + M);
  let pL = u32.subarray(0, M);
  let cL = u32.subarray(cap, cap + M);

  const Zx = ref.Zx;
  const Zy = ref.Zy;
  const pack0 = minLevel === 0;
  const base0 = pack0 ? offsets[0] : 0;
  const useCAbs = cAbs > 0;

  for (let i = 0; i < M; i++) {
    const ax = 2 * Zx[i];
    const ay = 2 * Zy[i];
    const a2 = ax * ax + ay * ay;
    if (!(a2 > 1e-60)) continue;
    const Aabs = Math.sqrt(a2);
    const R = Math.max(0, eps * Aabs - cAbs / Aabs);
    pAx[i] = ax;
    pAy[i] = ay;
    pBx[i] = 1;
    pBy[i] = 0;
    pR[i] = R;
    pAabs[i] = Aabs;
    pBabs[i] = 1;
    pL[i] = 1;
    if (pack0) {
      const o = (base0 + i) * 8;
      entries[o] = ax;
      entries[o + 1] = ay;
      entries[o + 2] = 1;
      entries[o + 3] = 0;
      entries[o + 4] = R * R;
      entriesU32[o + 5] = 1;
    }
  }

  let w = M;

  for (let level = 1; level <= L; level++) {
    const dstW = levelWidths[level];
    cL.fill(0, 0, dstW);

    const shift = level - 1;
    const doPack = level >= minLevel;
    const baseIdx = doPack ? offsets[level] : 0;

    for (let dst = 0; dst < dstW; dst++) {
      const mx = dst << 1;
      const lx = pL[mx];
      if (!lx) continue;

      const my = mx + 1;
      if (my < w && pL[my] !== 0 && (my << shift) + 1 < M) {
        const xAx = pAx[mx], xAy = pAy[mx], xBx = pBx[mx], xBy = pBy[mx], Rx = pR[mx];
        const yAx = pAx[my], yAy = pAy[my], yBx = pBx[my], yBy = pBy[my], Ry = pR[my];
        const xA = pAabs[mx];

        const Ax = yAx * xAx - yAy * xAy;
        const Ay = yAx * xAy + yAy * xAx;
        const Bx = yAx * xBx - yAy * xBy + yBx;
        const By = yAx * xBy + yAy * xBx + yBy;
        if (!(Ax === Ax && Ay === Ay && Bx === Bx && By === By)) continue;
        if (Ax === Infinity || Ax === -Infinity || Ay === Infinity || Ay === -Infinity
          || Bx === Infinity || Bx === -Infinity || By === Infinity || By === -Infinity) {
          continue;
        }

        let Rz = Rx;
        if (xA > 0) {
          const cand = useCAbs ? (Ry - pBabs[mx] * cAbs) / xA : Ry / xA;
          if (cand < Rz) Rz = cand;
          if (Rz < 0) Rz = 0;
        }

        const ly = pL[my];
        const lsum = lx + ly;
        cAx[dst] = Ax;
        cAy[dst] = Ay;
        cBx[dst] = Bx;
        cBy[dst] = By;
        cR[dst] = Rz;
        cAabs[dst] = xA * pAabs[my];
        cBabs[dst] = Math.sqrt(Bx * Bx + By * By);
        cL[dst] = lsum;

        if (doPack) {
          const o = (baseIdx + dst) * 8;
          entries[o] = Ax;
          entries[o + 1] = Ay;
          entries[o + 2] = Bx;
          entries[o + 3] = By;
          entries[o + 4] = Rz * Rz;
          entriesU32[o + 5] = lsum;
        }
      } else {
        const ax = pAx[mx], ay = pAy[mx], bx = pBx[mx], by = pBy[mx], r = pR[mx];
        cAx[dst] = ax;
        cAy[dst] = ay;
        cBx[dst] = bx;
        cBy[dst] = by;
        cR[dst] = r;
        cAabs[dst] = pAabs[mx];
        cBabs[dst] = pBabs[mx];
        cL[dst] = lx;
        if (doPack) {
          const o = (baseIdx + dst) * 8;
          entries[o] = ax;
          entries[o + 1] = ay;
          entries[o + 2] = bx;
          entries[o + 3] = by;
          entries[o + 4] = r * r;
          entriesU32[o + 5] = lx;
        }
      }
    }

    let t;
    t = pAx; pAx = cAx; cAx = t;
    t = pAy; pAy = cAy; cAy = t;
    t = pBx; pBx = cBx; cBx = t;
    t = pBy; pBy = cBy; cBy = t;
    t = pR; pR = cR; cR = t;
    t = pAabs; pAabs = cAabs; cAabs = t;
    t = pBabs; pBabs = cBabs; cBabs = t;
    t = pL; pL = cL; cL = t;
    w = dstW;
  }

  return {
    M, L, minLevel, levels: null, offsets, entries, entryCount, entriesU32,
  };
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
