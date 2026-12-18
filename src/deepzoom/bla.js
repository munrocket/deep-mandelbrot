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
 * Single-allocation Packed-AoS buffer layout (24 bytes/entry, -25% vs 32B AoS):
 *   Header (68 u32): [L, M, minLevel, entryCount, offsets[0..63]]
 *   Entries (6 words/entry, single GPU cache line per hit):
 *     [Ax_f32, Ay_f32, Bx_f32, By_f32, l_u32, r2_key_u32]
 *
 * r2_key_u32 = ((e2 + 32768) << 16) | mant16 encodes r^2 = m * 2^e2 (m in [1, 2))
 * rounded conservatively downward into a monotonic unsigned 32-bit key covering
 * 2^-32767 .. 2^32766 (works identically for f32, f32eh, and f32ei).
 */

/** @typedef {{ Ax: number, Ay: number, Bx: number, By: number, r2: number, l: number }} BlaEntry */

const HEADER_U32 = 4 + 64; // L, M, minLevel, entryCount + 64 level offsets

/** Reused ping-pong slab across builds (grows with max M seen). */
let _slab = null;
let _slabM = 0;

/** Scratch f64 view for exact zero-alloc IEEE-754 decomposition. */
const _f64Buf = new ArrayBuffer(8);
const _f64View = new Float64Array(_f64Buf);
const _u32View = new Uint32Array(_f64Buf);
const _hiIdx = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1 ? 1 : 0;

/** Guard f32 A/B range so A*w + B*ratio*c stays well below f32 overflow (|w| <= 2^20). */
const BLA_MAX_AB = 1e18;

const POW2_41 = 2199023255552;              // 2^41
const INV_POW2_24 = 5.9604644775390625e-8;  // 2^-24
const INV_POW2_25 = 2.98023223876953125e-8; // 2^-25

/**
 * Encode positive finite radius r into monotonic u32 key for r^2, rounded down.
 * Uses only one f64->u32 bit read (no store-to-load roundtrip) and 21-bit mantissa
 * squaring (exact in f64, conservatively rounded down by <= 2^-19).
 * Returns 0 for invalid/underflowed radii.
 */
export function encodeR2Key(r) {
  if (!(r > 0) || !Number.isFinite(r)) return 0;
  _f64View[0] = r;
  let hi = _u32View[_hiIdx];
  let er = ((hi >>> 20) & 0x7ff) - 1023;
  if (er === -1023) {
    _f64View[0] = r * 18014398509481984; // 2^54 for subnormal f64
    hi = _u32View[_hiIdx];
    er = (((hi >>> 20) & 0x7ff) - 1023) - 54;
  }
  const m20 = (hi & 0xfffff) | 0x100000;
  const sq = m20 * m20; // exact in f64, in [2^40, 2^42)
  let e2, mant16;
  if (sq >= POW2_41) {
    e2 = (er << 1) + 1;
    mant16 = ((sq * INV_POW2_25) | 0) & 0xffff;
  } else {
    e2 = er << 1;
    mant16 = ((sq * INV_POW2_24) | 0) & 0xffff;
  }
  const eb = e2 + 32768;
  if (eb <= 0) return 0;
  if (eb >= 65535) return 0xfffffffe;
  return (((eb << 16) | mant16) >>> 0);
}

/**
 * Encode positive finite f64 value x directly into monotonic u32 key (rounded down).
 * Used by CPU lookupBLA to match GPU u32 delta_key < r2_key comparison.
 */
export function encodeValKey(x) {
  if (!(x > 0)) return 0;
  if (!Number.isFinite(x)) return 0xffffffff;
  _f64View[0] = x;
  let hi = _u32View[_hiIdx];
  let e = ((hi >>> 20) & 0x7ff) - 1023;
  if (e === -1023) {
    _f64View[0] = x * 18014398509481984;
    hi = _u32View[_hiIdx];
    e = (((hi >>> 20) & 0x7ff) - 1023) - 54;
  }
  const eb = e + 32768;
  if (eb <= 0) return 0;
  if (eb >= 65535) return 0xffffffff;
  const mant16 = (hi >>> 4) & 0xffff;
  return (((eb << 16) | mant16) >>> 0);
}

/** Decode monotonic r2_key back to radius R = sqrt(r^2) (survives f64 r^2 underflow). */
export function decodeRFromKey(key) {
  key = key >>> 0;
  if (key === 0) return 0;
  const e2 = (key >>> 16) - 32768;
  const m2 = 1.0 + (key & 0xffff) / 65536.0;
  return Math.sqrt(m2) * Math.pow(2, e2 * 0.5);
}

/** Decode monotonic r2_key back to r^2 as f64 (0 if underflows f64). */
export function decodeR2FromKey(key) {
  key = key >>> 0;
  if (key === 0) return 0;
  const e2 = (key >>> 16) - 32768;
  const m2 = 1.0 + (key & 0xffff) / 65536.0;
  return m2 * Math.pow(2, e2);
}

export function buildBLA(ref, opts = {}) {
  const eps = opts.eps ?? Math.pow(2, -24);
  const cAbs = opts.cAbs ?? 0;
  const M = ref.M;
  if (M < 1) {
    const emptyBuf = new ArrayBuffer((HEADER_U32 + 8) * 4);
    return {
      M: 0, L: 0, minLevel: 0, offsets: new Uint32Array(0),
      entryCount: 0,
      entries: new Float32Array(0),
      entriesU32: new Uint32Array(0),
      packed: new Float32Array(emptyBuf),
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

  // Single output allocation: 68-u32 header + 6-word AoS entries [Ax, Ay, Bx, By, l, r2_key].
  const totalWords = HEADER_U32 + entryCount * 6;
  const totalBytes = ((totalWords * 4 + 15) & ~15);
  const outBuf = new ArrayBuffer(totalBytes);
  const outU32 = new Uint32Array(outBuf);
  const outF32 = new Float32Array(outBuf);
  outU32[0] = L;
  outU32[1] = M;
  outU32[2] = minLevel;
  outU32[3] = entryCount;
  for (let i = 0; i <= L; i++) {
    outU32[4 + i] = offsets[i];
  }
  const entries = new Float32Array(outBuf, HEADER_U32 * 4, entryCount * 6);
  const entriesU32 = new Uint32Array(outBuf, HEADER_U32 * 4, entryCount * 6);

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
  const pruneSingle = minLevel >= 1;
  const f64Tmp = _f64View;
  const u32Tmp = _u32View;
  const hiIdx = _hiIdx;

  for (let i = 0; i < M; i++) {
    const ax = 2 * Zx[i];
    const ay = 2 * Zy[i];
    const a2 = ax * ax + ay * ay;
    if (!(a2 > 1e-60)) continue;
    const Aabs = Math.sqrt(a2);
    const R = useCAbs ? eps * Aabs - cAbs / Aabs : eps * Aabs;
    if (!(R > 0)) continue;
    pAx[i] = ax;
    pAy[i] = ay;
    pBx[i] = 1;
    pBy[i] = 0;
    pR[i] = R;
    pAabs[i] = Aabs;
    pBabs[i] = 1;
    pL[i] = 1;
    if (pack0) {
      f64Tmp[0] = R;
      let hi = u32Tmp[hiIdx];
      let er = ((hi >>> 20) & 0x7ff) - 1023;
      if (er === -1023) {
        f64Tmp[0] = R * 18014398509481984;
        hi = u32Tmp[hiIdx];
        er = (((hi >>> 20) & 0x7ff) - 1023) - 54;
      }
      const m20 = (hi & 0xfffff) | 0x100000;
      const sq = m20 * m20;
      const big = sq >= POW2_41;
      const eb = (er << 1) + (big ? 32769 : 32768);
      if (eb > 0) {
        const key = eb >= 65535
          ? 0xfffffffe
          : (((eb << 16) | (((sq * (big ? INV_POW2_25 : INV_POW2_24)) | 0) & 0xffff)) >>> 0);
        const o = (base0 + i) * 6;
        entries[o] = ax;
        entries[o + 1] = ay;
        entries[o + 2] = 1;
        entries[o + 3] = 0;
        entriesU32[o + 4] = 1;
        entriesU32[o + 5] = key;
      }
    }
  }

  let w = M;

  for (let level = 1; level <= L; level++) {
    const dstW = levelWidths[level];
    cL.fill(0, 0, dstW);

    const shift = level - 1;
    const span = 1 << shift;
    const doPack = level >= minLevel;
    const baseIdx = doPack ? offsets[level] : 0;

    for (let dst = 0; dst < dstW; dst++) {
      const mx = dst << 1;
      const lx = pL[mx];
      if (!lx) continue;

      const my = mx + 1;
      let ax, ay, bx, by, r, l;
      // Only compose y ∘ x when x spans the full left half (reaches y's start index).
      if (lx === span && my < w && pL[my] !== 0 && (my << shift) + 1 < M) {
        const xAx = pAx[mx], xAy = pAy[mx], xBx = pBx[mx], xBy = pBy[mx], Rx = pR[mx];
        const yAx = pAx[my], yAy = pAy[my], yBx = pBx[my], yBy = pBy[my], Ry = pR[my];
        const xA = pAabs[mx];

        ax = yAx * xAx - yAy * xAy;
        ay = yAx * xAy + yAy * xAx;
        bx = yAx * xBx - yAy * xBy + yBx;
        by = yAx * xBy + yAy * xBx + yBy;
        if (!(Math.abs(ax) <= BLA_MAX_AB && Math.abs(ay) <= BLA_MAX_AB
          && Math.abs(bx) <= BLA_MAX_AB && Math.abs(by) <= BLA_MAX_AB)) {
          continue;
        }

        r = Rx;
        if (xA > 0) {
          const cand = useCAbs ? (Ry - pBabs[mx] * cAbs) / xA : Ry / xA;
          if (cand < r) r = cand;
        }
        if (!(r > 0)) continue;

        l = lx + pL[my];
        cAx[dst] = ax;
        cAy[dst] = ay;
        cBx[dst] = bx;
        cBy[dst] = by;
        cR[dst] = r;
        cAabs[dst] = xA * pAabs[my];
        if (useCAbs) cBabs[dst] = Math.sqrt(bx * bx + by * by);
        cL[dst] = l;
      } else {
        // Unmerged l <= 1 nodes can never merge at higher levels and skip only 1 step.
        if (pruneSingle && lx <= 1) continue;
        ax = pAx[mx]; ay = pAy[mx]; bx = pBx[mx]; by = pBy[mx]; r = pR[mx]; l = lx;
        cAx[dst] = ax;
        cAy[dst] = ay;
        cBx[dst] = bx;
        cBy[dst] = by;
        cR[dst] = r;
        cAabs[dst] = pAabs[mx];
        if (useCAbs) cBabs[dst] = pBabs[mx];
        cL[dst] = l;
      }

      if (doPack && Number.isFinite(r)) {
        f64Tmp[0] = r;
        let hi = u32Tmp[hiIdx];
        let er = ((hi >>> 20) & 0x7ff) - 1023;
        if (er === -1023) {
          f64Tmp[0] = r * 18014398509481984;
          hi = u32Tmp[hiIdx];
          er = (((hi >>> 20) & 0x7ff) - 1023) - 54;
        }
        const m20 = (hi & 0xfffff) | 0x100000;
        const sq = m20 * m20;
        const big = sq >= POW2_41;
        const eb = (er << 1) + (big ? 32769 : 32768);
        if (eb > 0) {
          const key = eb >= 65535
            ? 0xfffffffe
            : (((eb << 16) | (((sq * (big ? INV_POW2_25 : INV_POW2_24)) | 0) & 0xffff)) >>> 0);
          const o = (baseIdx + dst) * 6;
          entries[o] = ax;
          entries[o + 1] = ay;
          entries[o + 2] = bx;
          entries[o + 3] = by;
          entriesU32[o + 4] = l;
          entriesU32[o + 5] = key;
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
    M, L, minLevel, offsets, entryCount, entries, entriesU32, packed: outF32,
  };
}

/**
 * Return the packed GPU storage buffer for a BLA table (zero-copy — buildBLA
 * packs header + 6-word AoS entries directly into a single ArrayBuffer).
 */
export function packBLABuffer(bla) {
  if (!bla || !bla.M || !bla.packed) {
    const empty = new ArrayBuffer((HEADER_U32 + 8) * 4);
    return new Float32Array(empty);
  }
  return bla.packed;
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
  const entries = bla.entries;
  const entriesU32 = bla.entriesU32;
  if (!entries || !entriesU32 || !bla.offsets) return null;

  const offsets = bla.offsets;
  const entryCount = bla.entryCount;
  const z2Key = encodeValKey(z2);
  let level = Math.min(bla.L, ctz32(m));
  for (; level >= minLevel; level--) {
    const idx = offsets[level] + (m >> level);
    if (idx >= entryCount) continue;
    const o = idx * 6;
    const l = entriesU32[o + 4];
    if (l > 0) {
      const r2Key = entriesU32[o + 5];
      if (z2Key < r2Key) {
        return {
          Ax: entries[o], Ay: entries[o + 1],
          Bx: entries[o + 2], By: entries[o + 3],
          r2: decodeR2FromKey(r2Key), l,
        };
      }
    }
  }
  return null;
}

function ilog2(n) {
  let r = 0;
  n = n >>> 0;
  while (n >>= 1) r++;
  return r;
}
