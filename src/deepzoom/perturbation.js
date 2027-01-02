/**
 * Power-of-2 Bivariate Skip Tables for Mandelbrot Perturbation:
 *   - Linear BLA (`buildBLA`):    δ_{n+l} ≈ A·δ + B·Δc          (SoA: 2-u32 probe + 4-f32 payload = 24 B/entry)
 *   - Quadratic BQA (`buildBQA`): δ_{n+l} ≈ A·δ + B·Δc + Q·δ²   (SoA: 2-u32 probe + 6-f32 payload = 32 B/entry)
 *
 * Orbit layout is Z_1..Z_M at indices 0..M-1 (math index m = 1..M; Z_0 = 0 is implicit
 * and always handled by 1 exact PT step after rebasing). Alignment at level k is
 * `m ≡ 0 (mod 2^k)`.
 *
 * Single zero-copy SoA ArrayBuffer uploaded directly to GPU:
 *   Header  (68 u32):           [L, M, minLevel, entryCount, offsets[0..60], algo, max_r2_f32, max_r2_key]
 *   Probes  (entryCount × 2u):  [l_u32, r2_key_u32]
 *   Payload (entryCount × P):   BLA P=4 [Ax, Ay, Bx, By] | BQA P=6 [Ax, Ay, Bx, By, Qx, Qy]
 *
 * Block-tiled bottom-up build (`TILE_SIZE = 1024`):
 *   - Levels 0..10 run per independent 1024-sample block inside a fixed ~84 KB L1/L2
 *     scratch slab (instead of a 1.5·M multi-GB slab at tens of millions of iterations).
 *   - When `minLevel >= 1`, Level 0→1 is fused directly from `Zx[], Zy[]` (zero Level-0
 *     scratch writes; algebraic simplification for `Bx=1, By=0, Qx=1, Qy=0`).
 *   - Levels 11..L merge only the `ceil(M / 1024)` block roots.
 *
 * r2_key_u32 = ((e2 + 32768) << 16) | mant16 encodes r² = m · 2^e2 (m ∈ [1, 2))
 * conservatively rounded downward into a monotonic unsigned 32-bit integer covering
 * 2^-32767 .. 2^32766 — identical across f32 and f32e GPU arithmetic.
 */

const HEADER_U32 = 4 + 64; // 68 u32 words (272 bytes, 16-byte aligned)

/** Algo tags encoded in header[65] so WebGPU routes each table to its dedicated shader. */
export const SKIP_ALGO_PT = 0;
export const SKIP_ALGO_BLA = 1;
export const SKIP_ALGO_BQA = 2;

/** L1/L2-resident block tile size for bottom-up tree build (2^10 = 1024 leaves). */
const TILE_SHIFT = 10;
const TILE_SIZE = 1 << TILE_SHIFT; // 1024
const TILE_HALF = TILE_SIZE >> 1;  // 512

/** Octagon upper-bound constant sqrt(2) - 1: max(|x|,|y|) + OCT_K*min(|x|,|y|) >= hypot(x,y). */
const OCT_K = 0.4142135623730951;

/** Fixed L1/L2-resident tile scratch slab (reused across all builds; <= 128 KB). */
let _tileSlab = null;
let _tileSlabBytes = 0;

/** Root scratch slab for levels > TILE_SHIFT (only ceil(M / 1024) entries). */
let _rootSlab = null;
let _rootSlabBytes = 0;

/** Scratch f64 view for exact zero-alloc IEEE-754 exponent/mantissa extraction. */
const _f64Buf = new ArrayBuffer(8);
const _f64View = new Float64Array(_f64Buf);
const _u32View = new Uint32Array(_f64Buf);
const _hiIdx = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1 ? 1 : 0;

/** Guard f32 A/B range so A·w + B·(σ/s)·dc stays well below f32 overflow (|w| <= 2^20). */
const BLA_MAX_AB = 1e18;
/** Guard f32 Q range so Q·w² stays well below f32 overflow (|w| <= 2^20 → |w|² <= 1.1e12). */
const BQA_MAX_Q = 1e14;

const POW2_41 = 2199023255552;              // 2^41
const INV_POW2_24 = 5.9604644775390625e-8;  // 2^-24
const INV_POW2_25 = 2.98023223876953125e-8; // 2^-25

function ensureTileSlab(bytes) {
  if (!_tileSlab || _tileSlabBytes < bytes) {
    _tileSlabBytes = bytes;
    _tileSlab = new ArrayBuffer(bytes);
  }
  return _tileSlab;
}

function ensureRootSlab(bytes) {
  if (!_rootSlab || _rootSlabBytes < bytes) {
    _rootSlabBytes = bytes;
    _rootSlab = new ArrayBuffer(bytes);
  }
  return _rootSlab;
}

/**
 * Decode which shader algo ('PT' | 'BLA' | 'BQA') a packed skip buffer targets.
 * Inspects header[1] (M > 0) and header[65] (algo tag).
 */
export function skipBufferAlgo(buf) {
  if (!(buf instanceof Float32Array) || buf.byteLength < HEADER_U32 * 4) return 'PT';
  const hdr = new Uint32Array(buf.buffer, buf.byteOffset, HEADER_U32);
  if (!(hdr[1] > 0)) return 'PT';
  if (hdr[65] === SKIP_ALGO_BQA) return 'BQA';
  if (hdr[65] === SKIP_ALGO_BLA) return 'BLA';
  return 'PT';
}

/**
 * Exact skip-table entry count for orbit length M and minimum tree level `minLevel`.
 * Mirrors the exact level-width reduction in `buildBLA` / `buildBQA`.
 */
export function skipTableEntryCount(M, minLevel = 1) {
  const n = Math.floor(Number(M) || 0);
  if (n < 1) return 0;
  const L = (31 - Math.clz32(Math.max(n - 1, 1))) + 1;
  const ml = Math.max(0, Math.min(minLevel | 0, L));
  let w = n;
  let count = 0;
  for (let lv = 0; lv <= L; lv++) {
    if (lv >= ml) count += w;
    w = (w + 1) >> 1;
  }
  return count;
}

/**
 * Plan skip-table layout & parameters for GPU-side construction without running
 * CPU `buildBLA` / `buildBQA`. Returns null for `'PT'` or `M < 1`.
 */
export function planSkipTable(M, algo, opts = {}) {
  const a = typeof algo === 'string' ? algo.toUpperCase() : '';
  const n = Math.floor(Number(M) || 0);
  if ((a !== 'BLA' && a !== 'BQA') || n < 1) return null;
  const L = (31 - Math.clz32(Math.max(n - 1, 1))) + 1;
  const minLevel = Math.max(0, Math.min(opts.minLevel ?? 0, L));
  const levelWidths = new Uint32Array(L + 1);
  levelWidths[0] = n;
  for (let lv = 1; lv <= L; lv++) {
    levelWidths[lv] = (levelWidths[lv - 1] + 1) >> 1;
  }
  const offsets = new Uint32Array(L + 1);
  let entryCount = 0;
  for (let lv = minLevel; lv <= L; lv++) {
    offsets[lv] = entryCount;
    entryCount += levelWidths[lv];
  }
  const strideWords = a === 'BQA' ? 8 : 6;
  const totalWords = HEADER_U32 + entryCount * strideWords;
  const totalBytes = Math.ceil((totalWords * 4) / 16) * 16;
  const cAbs = opts.cAbs ?? 0;
  let cAbsM = 0;
  let cAbsE = 0;
  if (cAbs > 0 && Number.isFinite(cAbs)) {
    _f64View[0] = cAbs;
    let hi = _u32View[_hiIdx];
    let e = ((hi >>> 20) & 0x7ff) - 1022;
    if (e === -1022) {
      _f64View[0] = cAbs * 18014398509481984;
      hi = _u32View[_hiIdx];
      e = (((hi >>> 20) & 0x7ff) - 1022) - 54;
    }
    const scaled = e >= -1020 && e <= 1020
      ? cAbs * Math.pow(2, -e)
      : (cAbs * Math.pow(2, -(e >> 1))) * Math.pow(2, -(e - (e >> 1)));
    cAbsM = Math.fround(scaled);
    cAbsE = e;
  }
  return {
    algo: a,
    M: n,
    L,
    minLevel,
    levelWidths,
    offsets,
    entryCount,
    totalBytes,
    eps: opts.eps ?? Math.pow(2, -24),
    cAbs,
    cAbsM,
    cAbsE,
  };
}

/**
 * Exact 16-byte-aligned GPU storage buffer size in bytes for a packed skip table.
 *   - 'PT'  → 0 bytes
 *   - 'BLA' → 272 B header + 24 B/entry (2 u32 probe + 4 f32 payload)
 *   - 'BQA' → 272 B header + 32 B/entry (2 u32 probe + 6 f32 payload)
 */
export function skipTableBytes(M, algo, minLevel = 1) {
  const a = typeof algo === 'string' ? algo.toUpperCase() : '';
  if (a !== 'BLA' && a !== 'BQA') return 0;
  const strideWords = a === 'BQA' ? 8 : 6;
  const entries = skipTableEntryCount(M, minLevel);
  const totalWords = HEADER_U32 + entries * strideWords;
  return Math.ceil((totalWords * 4) / 16) * 16;
}

/**
 * Exact 16-byte-aligned GPU storage buffer size in bytes for a reference orbit
 * (`vec4f` = 16 B/step when `ds`, `vec2f` = 8 B/step otherwise).
 */
export function orbitBufferBytes(M, ds = true) {
  const n = Math.max(0, Math.floor(Number(M) || 0));
  const stepBytes = ds ? 16 : 8;
  return Math.max(16, Math.ceil((n * stepBytes) / 16) * 16);
}

/**
 * Encode positive finite radius r into monotonic u32 key for r², rounded down.
 * Uses a single f64→u32 bit read and 21-bit mantissa squaring (exact in f64,
 * conservatively rounded down by ≤ 2^-19). Returns 0 for invalid/underflowed radii.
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
 * Used by CPU `lookupBLA` to match GPU `delta_key < r2_key` comparisons.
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

/** Decode monotonic r2_key back to radius R = sqrt(r²) (survives f64 r² underflow). */
export function decodeRFromKey(key) {
  key = key >>> 0;
  if (key === 0) return 0;
  const e2 = (key >>> 16) - 32768;
  const m2 = 1.0 + (key & 0xffff) / 65536.0;
  return Math.sqrt(m2) * Math.pow(2, e2 * 0.5);
}

/** Decode monotonic r2_key back to r² as f64 (0 if underflows f64). */
export function decodeR2FromKey(key) {
  key = key >>> 0;
  if (key === 0) return 0;
  const e2 = (key >>> 16) - 32768;
  const m2 = 1.0 + (key & 0xffff) / 65536.0;
  return m2 * Math.pow(2, e2);
}

function writeHeaderBounds(outF32, outU32, maxPackedR) {
  // Store global max r² bounds in header[66..67] so GPU skips delta_r2_key + table
  // probe immediately whenever |δ|² >= maxPackedR².
  if (maxPackedR > 0 && Number.isFinite(maxPackedR)) {
    const r2Hi = maxPackedR * maxPackedR * 1.00001;
    outF32[66] = r2Hi < 3.4e38 ? Math.fround(r2Hi) : 3.4e38;
    const mk = encodeR2Key(maxPackedR);
    outU32[67] = mk < 0xffffffff ? (mk + 1) : 0xffffffff;
  } else {
    outF32[66] = 0;
    outU32[67] = 0;
  }
}

// ============================================================================
// Linear BLA (cold helpers: root levels 11..L and minLevel === 0)
// ============================================================================

function finishBLARoots(
  rSlab, numBlocks, M, L, minLevel, levelWidths, offsets,
  cAbs, useCAbs, pruneSingle, probesU32, payload, maxPackedR,
) {
  const rHalf = (numBlocks + 1) >> 1;
  const rPF64 = new Float64Array(rSlab, 0, numBlocks * 7);
  const rCF64 = new Float64Array(rSlab, numBlocks * 7 * 8, rHalf * 7);
  const rU32Off = (numBlocks + rHalf) * 7 * 8;

  let pAx = rPF64.subarray(0, numBlocks);
  let pAy = rPF64.subarray(numBlocks, numBlocks * 2);
  let pBx = rPF64.subarray(numBlocks * 2, numBlocks * 3);
  let pBy = rPF64.subarray(numBlocks * 3, numBlocks * 4);
  let pR = rPF64.subarray(numBlocks * 4, numBlocks * 5);
  let pAabs = rPF64.subarray(numBlocks * 5, numBlocks * 6);
  let pBabs = rPF64.subarray(numBlocks * 6, numBlocks * 7);
  let pL = new Uint32Array(rSlab, rU32Off, numBlocks);

  let cAx = rCF64.subarray(0, rHalf);
  let cAy = rCF64.subarray(rHalf, rHalf * 2);
  let cBx = rCF64.subarray(rHalf * 2, rHalf * 3);
  let cBy = rCF64.subarray(rHalf * 3, rHalf * 4);
  let cR = rCF64.subarray(rHalf * 4, rHalf * 5);
  let cAabs = rCF64.subarray(rHalf * 5, rHalf * 6);
  let cBabs = rCF64.subarray(rHalf * 6, rHalf * 7);
  let cL = new Uint32Array(rSlab, rU32Off + numBlocks * 4, rHalf);
  let w = numBlocks;

  for (let level = TILE_SHIFT + 1; level <= L; level++) {
    const dstW = levelWidths[level];
    cL.fill(0, 0, dstW);
    const span = 1 << (level - 1);
    const doPack = level >= minLevel;
    const baseIdx = doPack ? offsets[level] : 0;

    for (let dst = 0; dst < dstW; dst++) {
      const mx = dst << 1;
      const lx = pL[mx];
      if (!lx) continue;

      const my = mx + 1;
      let ax, ay, bx, by, r, l;
      let merged = false;
      if (lx === span && my < w && pL[my] !== 0 && (my * span) + 1 < M) {
        const xAx = pAx[mx], xAy = pAy[mx], xBx = pBx[mx], xBy = pBy[mx], Rx = pR[mx];
        const yAx = pAx[my], yAy = pAy[my], yBx = pBx[my], yBy = pBy[my], Ry = pR[my];
        const xA = pAabs[mx];

        ax = yAx * xAx - yAy * xAy;
        ay = yAx * xAy + yAy * xAx;
        bx = yAx * xBx - yAy * xBy + yBx;
        by = yAx * xBy + yAy * xBx + yBy;
        if (Math.abs(ax) <= BLA_MAX_AB && Math.abs(ay) <= BLA_MAX_AB
          && Math.abs(bx) <= BLA_MAX_AB && Math.abs(by) <= BLA_MAX_AB) {
          r = Rx;
          if (xA > 0) {
            const rFromY = (useCAbs ? (Ry - pBabs[mx] * cAbs) : Ry) / xA;
            if (rFromY < r) r = rFromY;
          }
          if (r > 0) {
            l = lx + pL[my];
            cAx[dst] = ax; cAy[dst] = ay; cBx[dst] = bx; cBy[dst] = by;
            cR[dst] = r; cAabs[dst] = xA * pAabs[my];
            if (useCAbs) {
              const abx = Math.abs(bx), aby = Math.abs(by);
              cBabs[dst] = abx > aby ? abx + OCT_K * aby : aby + OCT_K * abx;
            }
            cL[dst] = l;
            merged = true;
          }
        }
      }
      if (!merged) {
        if (pruneSingle && lx <= 1) continue;
        ax = pAx[mx]; ay = pAy[mx]; bx = pBx[mx]; by = pBy[mx];
        r = pR[mx]; l = lx;
        cAx[dst] = ax; cAy[dst] = ay; cBx[dst] = bx; cBy[dst] = by;
        cR[dst] = r; cAabs[dst] = pAabs[mx];
        if (useCAbs) cBabs[dst] = pBabs[mx];
        cL[dst] = l;
      }

      if (doPack) {
        const key = encodeR2Key(r);
        if (key !== 0) {
          if (r > maxPackedR) maxPackedR = r;
          const idx = baseIdx + dst;
          const po = idx * 2;
          probesU32[po] = l;
          probesU32[po + 1] = key;
          const fo = idx * 4;
          payload[fo] = ax; payload[fo + 1] = ay;
          payload[fo + 2] = bx; payload[fo + 3] = by;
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
  return maxPackedR;
}

function buildBLAMinLevel0(
  Zx, Zy, M, L, levelWidths, offsets, eps, cAbs, useCAbs, probesU32, payload, shouldAbort,
) {
  const tileL = L < TILE_SHIFT ? L : TILE_SHIFT;
  const numBlocks = (M + TILE_SIZE - 1) >>> TILE_SHIFT;
  const hasRootPass = L > TILE_SHIFT;

  const tileSlab = ensureTileSlab((TILE_SIZE + TILE_HALF) * 7 * 8 + (TILE_SIZE + TILE_HALF) * 4);
  const aF64 = new Float64Array(tileSlab, 0, TILE_SIZE * 7);
  const bF64 = new Float64Array(tileSlab, TILE_SIZE * 7 * 8, TILE_HALF * 7);
  const tU32Off = (TILE_SIZE + TILE_HALF) * 7 * 8;
  const aL = new Uint32Array(tileSlab, tU32Off, TILE_SIZE);
  const bL = new Uint32Array(tileSlab, tU32Off + TILE_SIZE * 4, TILE_HALF);

  const aAx = aF64.subarray(0, TILE_SIZE), aAy = aF64.subarray(TILE_SIZE, TILE_SIZE * 2);
  const aBx = aF64.subarray(TILE_SIZE * 2, TILE_SIZE * 3), aBy = aF64.subarray(TILE_SIZE * 3, TILE_SIZE * 4);
  const aR = aF64.subarray(TILE_SIZE * 4, TILE_SIZE * 5), aAabs = aF64.subarray(TILE_SIZE * 5, TILE_SIZE * 6);
  const aBabs = aF64.subarray(TILE_SIZE * 6, TILE_SIZE * 7);

  const bAx = bF64.subarray(0, TILE_HALF), bAy = bF64.subarray(TILE_HALF, TILE_HALF * 2);
  const bBx = bF64.subarray(TILE_HALF * 2, TILE_HALF * 3), bBy = bF64.subarray(TILE_HALF * 3, TILE_HALF * 4);
  const bR = bF64.subarray(TILE_HALF * 4, TILE_HALF * 5), bAabs = bF64.subarray(TILE_HALF * 5, TILE_HALF * 6);
  const bBabs = bF64.subarray(TILE_HALF * 6, TILE_HALF * 7);

  let rSlab = null, rAx, rAy, rBx, rBy, rR, rAabs, rBabs, rL;
  if (hasRootPass) {
    const rHalf = (numBlocks + 1) >> 1;
    rSlab = ensureRootSlab((numBlocks + rHalf) * 7 * 8 + (numBlocks + rHalf) * 4);
    const rPF64 = new Float64Array(rSlab, 0, numBlocks * 7);
    rL = new Uint32Array(rSlab, (numBlocks + rHalf) * 7 * 8, numBlocks);
    rL.fill(0);
    rAx = rPF64.subarray(0, numBlocks); rAy = rPF64.subarray(numBlocks, numBlocks * 2);
    rBx = rPF64.subarray(numBlocks * 2, numBlocks * 3); rBy = rPF64.subarray(numBlocks * 3, numBlocks * 4);
    rR = rPF64.subarray(numBlocks * 4, numBlocks * 5); rAabs = rPF64.subarray(numBlocks * 5, numBlocks * 6);
    rBabs = rPF64.subarray(numBlocks * 6, numBlocks * 7);
  }

  let maxPackedR = 0;
  const base0 = offsets[0];

  for (let blk = 0; blk < numBlocks; blk++) {
    if (shouldAbort && (blk & 3) === 0 && shouldAbort()) return -1;
    const start = blk * TILE_SIZE;
    const remM = M - start;
    const blkM = remM < TILE_SIZE ? remM : TILE_SIZE;

    let pAx = aAx, pAy = aAy, pBx = aBx, pBy = aBy, pR = aR, pAabs = aAabs, pBabs = aBabs, pL = aL;
    let cAx = bAx, cAy = bAy, cBx = bBx, cBy = bBy, cR = bR, cAabs = bAabs, cBabs = bBabs, cL = bL;

    pL.fill(0, 0, blkM);
    for (let i = 0; i < blkM; i++) {
      const gi = start + i;
      const ax = 2 * Zx[gi], ay = 2 * Zy[gi];
      const a2 = ax * ax + ay * ay;
      if (!(a2 > 1e-60)) continue;
      const Aabs = Math.sqrt(a2);
      const R = useCAbs ? eps * Aabs - cAbs / Aabs : eps * Aabs;
      if (!(R > 0)) continue;
      pAx[i] = ax; pAy[i] = ay; pBx[i] = 1; pBy[i] = 0;
      pR[i] = R; pAabs[i] = Aabs; pBabs[i] = 1; pL[i] = 1;
      const key = encodeR2Key(R);
      if (key !== 0) {
        if (R > maxPackedR) maxPackedR = R;
        const idx = base0 + gi, po = idx * 2, fo = idx * 4;
        probesU32[po] = 1; probesU32[po + 1] = key;
        payload[fo] = ax; payload[fo + 1] = ay; payload[fo + 2] = 1; payload[fo + 3] = 0;
      }
    }

    let w = blkM;
    for (let level = 1; level <= tileL; level++) {
      const dstW = (w + 1) >> 1;
      cL.fill(0, 0, dstW);
      const shift = level - 1, span = 1 << shift;
      const baseIdx = offsets[level] + blk * (TILE_SIZE >> level);
      for (let dst = 0; dst < dstW; dst++) {
        const mx = dst << 1, lx = pL[mx];
        if (!lx) continue;
        const my = mx + 1;
        let ax, ay, bx, by, r, l;
        let merged = false;
        if (lx === span && my < w && pL[my] !== 0 && (my << shift) + 1 < remM) {
          const xAx = pAx[mx], xAy = pAy[mx], xBx = pBx[mx], xBy = pBy[mx], Rx = pR[mx];
          const yAx = pAx[my], yAy = pAy[my], yBx = pBx[my], yBy = pBy[my], Ry = pR[my];
          const xA = pAabs[mx];
          ax = yAx * xAx - yAy * xAy; ay = yAx * xAy + yAy * xAx;
          bx = yAx * xBx - yAy * xBy + yBx; by = yAx * xBy + yAy * xBx + yBy;
          if (Math.abs(ax) <= BLA_MAX_AB && Math.abs(ay) <= BLA_MAX_AB
            && Math.abs(bx) <= BLA_MAX_AB && Math.abs(by) <= BLA_MAX_AB) {
            r = Rx;
            if (xA > 0) {
              const rFromY = (useCAbs ? (Ry - pBabs[mx] * cAbs) : Ry) / xA;
              if (rFromY < r) r = rFromY;
            }
            if (r > 0) {
              l = lx + pL[my];
              cAx[dst] = ax; cAy[dst] = ay; cBx[dst] = bx; cBy[dst] = by;
              cR[dst] = r; cAabs[dst] = xA * pAabs[my];
              if (useCAbs) {
                const abx = Math.abs(bx), aby = Math.abs(by);
                cBabs[dst] = abx > aby ? abx + OCT_K * aby : aby + OCT_K * abx;
              }
              cL[dst] = l;
              merged = true;
            }
          }
        }
        if (!merged) {
          ax = pAx[mx]; ay = pAy[mx]; bx = pBx[mx]; by = pBy[mx]; r = pR[mx]; l = lx;
          cAx[dst] = ax; cAy[dst] = ay; cBx[dst] = bx; cBy[dst] = by;
          cR[dst] = r; cAabs[dst] = pAabs[mx];
          if (useCAbs) cBabs[dst] = pBabs[mx];
          cL[dst] = l;
        }
        const key = encodeR2Key(r);
        if (key !== 0) {
          if (r > maxPackedR) maxPackedR = r;
          const idx = baseIdx + dst, po = idx * 2, fo = idx * 4;
          probesU32[po] = l; probesU32[po + 1] = key;
          payload[fo] = ax; payload[fo + 1] = ay; payload[fo + 2] = bx; payload[fo + 3] = by;
        }
      }
      let t;
      t = pAx; pAx = cAx; cAx = t; t = pAy; pAy = cAy; cAy = t;
      t = pBx; pBx = cBx; cBx = t; t = pBy; pBy = cBy; cBy = t;
      t = pR; pR = cR; cR = t; t = pAabs; pAabs = cAabs; cAabs = t;
      t = pBabs; pBabs = cBabs; cBabs = t; t = pL; pL = cL; cL = t;
      w = dstW;
    }

    if (hasRootPass && pL[0] !== 0) {
      rAx[blk] = pAx[0]; rAy[blk] = pAy[0]; rBx[blk] = pBx[0]; rBy[blk] = pBy[0];
      rR[blk] = pR[0]; rAabs[blk] = pAabs[0];
      if (useCAbs) rBabs[blk] = pBabs[0];
      rL[blk] = pL[0];
    }
  }

  if (hasRootPass) {
    maxPackedR = finishBLARoots(
      rSlab, numBlocks, M, L, 0, levelWidths, offsets,
      cAbs, useCAbs, false, probesU32, payload, maxPackedR,
    );
  }
  return maxPackedR;
}

/**
 * Build a Linear BLA skip table (`δ_{n+l} ≈ A·δ + B·Δc`, SoA: 24 B/entry).
 * Block-tiled (`TILE_SIZE = 1024`) with fused Level 0→1 (when `minLevel >= 1`) and
 * direct zero-copy SoA packing (`[header | probes(l, r2_key) | payload(Ax, Ay, Bx, By)]`).
 */
export function buildBLA(ref, opts = {}) {
  const eps = opts.eps ?? Math.pow(2, -24);
  const cAbs = opts.cAbs ?? 0;
  const M = ref.M;
  if (M < 1) {
    const emptyBuf = new ArrayBuffer((HEADER_U32 + 6) * 4);
    return {
      algo: 'BLA', stride: 6, payloadStride: 4,
      M: 0, L: 0, minLevel: 0, offsets: new Uint32Array(0),
      entryCount: 0,
      probesU32: new Uint32Array(0),
      payload: new Float32Array(0),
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

  // Single direct-SoA output allocation:
  //   Header (68 u32) + Probes (entryCount × 2 u32) + Payload (entryCount × 4 f32)
  const totalWords = HEADER_U32 + entryCount * 6;
  const totalBytes = Math.ceil((totalWords * 4) / 16) * 16;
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
  outU32[65] = SKIP_ALGO_BLA;
  const probesU32 = new Uint32Array(outBuf, HEADER_U32 * 4, entryCount * 2);
  const payload = new Float32Array(outBuf, (HEADER_U32 + entryCount * 2) * 4, entryCount * 4);

  const Zx = ref.Zx;
  const Zy = ref.Zy;
  const useCAbs = cAbs > 0;
  const shouldAbort = opts.shouldAbort;

  if (minLevel === 0) {
    const maxPackedR = buildBLAMinLevel0(
      Zx, Zy, M, L, levelWidths, offsets, eps, cAbs, useCAbs, probesU32, payload, shouldAbort,
    );
    if (maxPackedR < 0) return null;
    writeHeaderBounds(outF32, outU32, maxPackedR);
    return {
      algo: 'BLA', stride: 6, payloadStride: 4,
      M, L, minLevel, offsets, entryCount, probesU32, payload, packed: outF32,
    };
  }

  // Fixed 60 KB L1/L2-resident tile scratch slab (two 512-entry banks).
  const tileSlab = ensureTileSlab(TILE_SIZE * 7 * 8 + TILE_SIZE * 4);
  const aF64 = new Float64Array(tileSlab, 0, TILE_HALF * 7);
  const bF64 = new Float64Array(tileSlab, TILE_HALF * 7 * 8, TILE_HALF * 7);
  const tU32Off = TILE_SIZE * 7 * 8;
  const aL = new Uint32Array(tileSlab, tU32Off, TILE_HALF);
  const bL = new Uint32Array(tileSlab, tU32Off + TILE_HALF * 4, TILE_HALF);

  const aAx = aF64.subarray(0, TILE_HALF), aAy = aF64.subarray(TILE_HALF, TILE_HALF * 2);
  const aBx = aF64.subarray(TILE_HALF * 2, TILE_HALF * 3), aBy = aF64.subarray(TILE_HALF * 3, TILE_HALF * 4);
  const aR = aF64.subarray(TILE_HALF * 4, TILE_HALF * 5), aAabs = aF64.subarray(TILE_HALF * 5, TILE_HALF * 6);
  const aBabs = aF64.subarray(TILE_HALF * 6, TILE_HALF * 7);

  const bAx = bF64.subarray(0, TILE_HALF), bAy = bF64.subarray(TILE_HALF, TILE_HALF * 2);
  const bBx = bF64.subarray(TILE_HALF * 2, TILE_HALF * 3), bBy = bF64.subarray(TILE_HALF * 3, TILE_HALF * 4);
  const bR = bF64.subarray(TILE_HALF * 4, TILE_HALF * 5), bAabs = bF64.subarray(TILE_HALF * 5, TILE_HALF * 6);
  const bBabs = bF64.subarray(TILE_HALF * 6, TILE_HALF * 7);

  const tileL = L < TILE_SHIFT ? L : TILE_SHIFT;
  const numBlocks = (M + TILE_SIZE - 1) >>> TILE_SHIFT;
  const hasRootPass = L > TILE_SHIFT;

  let rSlab = null, rAx, rAy, rBx, rBy, rR, rAabs, rBabs, rL;
  if (hasRootPass) {
    const rHalf = (numBlocks + 1) >> 1;
    rSlab = ensureRootSlab((numBlocks + rHalf) * 7 * 8 + (numBlocks + rHalf) * 4);
    const rPF64 = new Float64Array(rSlab, 0, numBlocks * 7);
    rL = new Uint32Array(rSlab, (numBlocks + rHalf) * 7 * 8, numBlocks);
    rL.fill(0);
    rAx = rPF64.subarray(0, numBlocks); rAy = rPF64.subarray(numBlocks, numBlocks * 2);
    rBx = rPF64.subarray(numBlocks * 2, numBlocks * 3); rBy = rPF64.subarray(numBlocks * 3, numBlocks * 4);
    rR = rPF64.subarray(numBlocks * 4, numBlocks * 5); rAabs = rPF64.subarray(numBlocks * 5, numBlocks * 6);
    rBabs = rPF64.subarray(numBlocks * 6, numBlocks * 7);
  }

  let maxPackedR = 0;
  const doPack1 = minLevel <= 1;

  for (let blk = 0; blk < numBlocks; blk++) {
    if (shouldAbort && (blk & 3) === 0 && shouldAbort()) return null;
    const start = blk * TILE_SIZE;
    const remM = M - start;
    const blkM = remM < TILE_SIZE ? remM : TILE_SIZE;

    let pAx = aAx, pAy = aAy, pBx = aBx, pBy = aBy, pR = aR, pAabs = aAabs, pBabs = aBabs, pL = aL;
    let cAx = bAx, cAy = bAy, cBx = bBx, cBy = bBy, cR = bR, cAabs = bAabs, cBabs = bBabs, cL = bL;

    // Fused Level 0 -> Level 1 directly from Zx, Zy (zero Level-0 scratch writes).
    let w = (blkM + 1) >> 1;
    pL.fill(0, 0, w);
    const mergePairs = Math.min(blkM >> 1, Math.max(0, remM - 1) >> 1);
    const base1 = doPack1 ? (offsets[1] + blk * TILE_HALF) : 0;

    for (let dst = 0; dst < mergePairs; dst++) {
      const i0 = start + (dst << 1);
      const xAx = 2 * Zx[i0], xAy = 2 * Zy[i0];
      const xa2 = xAx * xAx + xAy * xAy;
      if (!(xa2 > 1e-60)) continue;
      const xA = Math.sqrt(xa2);
      const Rx = useCAbs ? eps * xA - cAbs / xA : eps * xA;
      if (!(Rx > 0)) continue;

      const i1 = i0 + 1;
      const yAx = 2 * Zx[i1], yAy = 2 * Zy[i1];
      const ya2 = yAx * yAx + yAy * yAy;
      if (!(ya2 > 1e-60)) continue;
      const yA = Math.sqrt(ya2);
      const Ry = useCAbs ? eps * yA - cAbs / yA : eps * yA;
      if (!(Ry > 0)) continue;

      const ax = yAx * xAx - yAy * xAy;
      const ay = yAx * xAy + yAy * xAx;
      const bx = yAx + 1;
      const by = yAy;
      if (!(Math.abs(ax) <= BLA_MAX_AB && Math.abs(ay) <= BLA_MAX_AB
        && Math.abs(bx) <= BLA_MAX_AB && Math.abs(by) <= BLA_MAX_AB)) continue;

      let r = Rx;
      const rFromY = (useCAbs ? (Ry - cAbs) : Ry) / xA;
      if (rFromY < r) r = rFromY;
      if (!(r > 0)) continue;

      pAx[dst] = ax; pAy[dst] = ay; pBx[dst] = bx; pBy[dst] = by;
      pR[dst] = r; pAabs[dst] = xA * yA;
      if (useCAbs) {
        const abx = Math.abs(bx), aby = Math.abs(by);
        pBabs[dst] = abx > aby ? abx + OCT_K * aby : aby + OCT_K * abx;
      }
      pL[dst] = 2;

      if (doPack1) {
        const key = encodeR2Key(r);
        if (key !== 0) {
          if (r > maxPackedR) maxPackedR = r;
          const idx = base1 + dst, po = idx * 2, fo = idx * 4;
          probesU32[po] = 2; probesU32[po + 1] = key;
          payload[fo] = ax; payload[fo + 1] = ay; payload[fo + 2] = bx; payload[fo + 3] = by;
        }
      }
    }

    // Tile levels 2..tileL (L1/L2 cache-resident).
    for (let level = 2; level <= tileL; level++) {
      const dstW = (w + 1) >> 1;
      cL.fill(0, 0, dstW);
      const shift = level - 1, span = 1 << shift;
      const doPack = level >= minLevel;
      const baseIdx = doPack ? (offsets[level] + blk * (TILE_SIZE >> level)) : 0;

      for (let dst = 0; dst < dstW; dst++) {
        const mx = dst << 1, lx = pL[mx];
        if (!lx) continue;

        const my = mx + 1;
        let ax, ay, bx, by, r, l;
        let merged = false;
        if (lx === span && my < w && pL[my] !== 0 && (my << shift) + 1 < remM) {
          const xAx = pAx[mx], xAy = pAy[mx], xBx = pBx[mx], xBy = pBy[mx], Rx = pR[mx];
          const yAx = pAx[my], yAy = pAy[my], yBx = pBx[my], yBy = pBy[my], Ry = pR[my];
          const xA = pAabs[mx];

          ax = yAx * xAx - yAy * xAy;
          ay = yAx * xAy + yAy * xAx;
          bx = yAx * xBx - yAy * xBy + yBx;
          by = yAx * xBy + yAy * xBx + yBy;
          if (Math.abs(ax) <= BLA_MAX_AB && Math.abs(ay) <= BLA_MAX_AB
            && Math.abs(bx) <= BLA_MAX_AB && Math.abs(by) <= BLA_MAX_AB) {
            r = Rx;
            if (xA > 0) {
              const rFromY = (useCAbs ? (Ry - pBabs[mx] * cAbs) : Ry) / xA;
              if (rFromY < r) r = rFromY;
            }
            if (r > 0) {
              l = lx + pL[my];
              cAx[dst] = ax; cAy[dst] = ay; cBx[dst] = bx; cBy[dst] = by;
              cR[dst] = r; cAabs[dst] = xA * pAabs[my];
              if (useCAbs) {
                const abx = Math.abs(bx), aby = Math.abs(by);
                cBabs[dst] = abx > aby ? abx + OCT_K * aby : aby + OCT_K * abx;
              }
              cL[dst] = l;
              merged = true;
            }
          }
        }
        if (!merged) {
          if (lx <= 1) continue;
          ax = pAx[mx]; ay = pAy[mx]; bx = pBx[mx]; by = pBy[mx];
          r = pR[mx]; l = lx;
          cAx[dst] = ax; cAy[dst] = ay; cBx[dst] = bx; cBy[dst] = by;
          cR[dst] = r; cAabs[dst] = pAabs[mx];
          if (useCAbs) cBabs[dst] = pBabs[mx];
          cL[dst] = l;
        }

        if (doPack) {
          const key = encodeR2Key(r);
          if (key !== 0) {
            if (r > maxPackedR) maxPackedR = r;
            const idx = baseIdx + dst, po = idx * 2, fo = idx * 4;
            probesU32[po] = l; probesU32[po + 1] = key;
            payload[fo] = ax; payload[fo + 1] = ay; payload[fo + 2] = bx; payload[fo + 3] = by;
          }
        }
      }

      let t;
      t = pAx; pAx = cAx; cAx = t; t = pAy; pAy = cAy; cAy = t;
      t = pBx; pBx = cBx; cBx = t; t = pBy; pBy = cBy; cBy = t;
      t = pR; pR = cR; cR = t; t = pAabs; pAabs = cAabs; cAabs = t;
      t = pBabs; pBabs = cBabs; cBabs = t; t = pL; pL = cL; cL = t;
      w = dstW;
    }

    if (hasRootPass && pL[0] !== 0) {
      rAx[blk] = pAx[0]; rAy[blk] = pAy[0]; rBx[blk] = pBx[0]; rBy[blk] = pBy[0];
      rR[blk] = pR[0]; rAabs[blk] = pAabs[0];
      if (useCAbs) rBabs[blk] = pBabs[0];
      rL[blk] = pL[0];
    }
  }

  if (hasRootPass) {
    maxPackedR = finishBLARoots(
      rSlab, numBlocks, M, L, minLevel, levelWidths, offsets,
      cAbs, useCAbs, true, probesU32, payload, maxPackedR,
    );
  }

  writeHeaderBounds(outF32, outU32, maxPackedR);
  return {
    algo: 'BLA', stride: 6, payloadStride: 4,
    M, L, minLevel, offsets, entryCount, probesU32, payload, packed: outF32,
  };
}

const INV_1_125 = 8 / 9;

// ============================================================================
// Quadratic BQA (cold helpers: root levels 11..L and minLevel === 0)
// ============================================================================

function finishBQARoots(
  rSlab, numBlocks, M, L, minLevel, levelWidths, offsets,
  eps, cAbs, useCAbs, pruneSingle, probesU32, payload, maxPackedR,
) {
  const rHalf = (numBlocks + 1) >> 1;
  const rPF64 = new Float64Array(rSlab, 0, numBlocks * 11);
  const rCF64 = new Float64Array(rSlab, numBlocks * 11 * 8, rHalf * 11);
  const rU32Off = (numBlocks + rHalf) * 11 * 8;

  let pAx = rPF64.subarray(0, numBlocks), pAy = rPF64.subarray(numBlocks, numBlocks * 2);
  let pBx = rPF64.subarray(numBlocks * 2, numBlocks * 3), pBy = rPF64.subarray(numBlocks * 3, numBlocks * 4);
  let pQx = rPF64.subarray(numBlocks * 4, numBlocks * 5), pQy = rPF64.subarray(numBlocks * 5, numBlocks * 6);
  let pR = rPF64.subarray(numBlocks * 6, numBlocks * 7), pAabs = rPF64.subarray(numBlocks * 7, numBlocks * 8);
  let pBabs = rPF64.subarray(numBlocks * 8, numBlocks * 9), pQabs = rPF64.subarray(numBlocks * 9, numBlocks * 10);
  let pRlin = rPF64.subarray(numBlocks * 10, numBlocks * 11);
  let pL = new Uint32Array(rSlab, rU32Off, numBlocks);

  let cAx = rCF64.subarray(0, rHalf), cAy = rCF64.subarray(rHalf, rHalf * 2);
  let cBx = rCF64.subarray(rHalf * 2, rHalf * 3), cBy = rCF64.subarray(rHalf * 3, rHalf * 4);
  let cQx = rCF64.subarray(rHalf * 4, rHalf * 5), cQy = rCF64.subarray(rHalf * 5, rHalf * 6);
  let cR = rCF64.subarray(rHalf * 6, rHalf * 7), cAabs = rCF64.subarray(rHalf * 7, rHalf * 8);
  let cBabs = rCF64.subarray(rHalf * 8, rHalf * 9), cQabs = rCF64.subarray(rHalf * 9, rHalf * 10);
  let cRlin = rCF64.subarray(rHalf * 10, rHalf * 11);
  let cL = new Uint32Array(rSlab, rU32Off + numBlocks * 4, rHalf);
  let w = numBlocks;

  for (let level = TILE_SHIFT + 1; level <= L; level++) {
    const dstW = levelWidths[level];
    cL.fill(0, 0, dstW);
    const span = 1 << (level - 1);
    const doPack = level >= minLevel;
    const baseIdx = doPack ? offsets[level] : 0;

    for (let dst = 0; dst < dstW; dst++) {
      const mx = dst << 1, lx = pL[mx];
      if (!lx) continue;

      const my = mx + 1;
      let ax, ay, bx, by, qx, qy, r, l;
      let merged = false;
      if (lx === span && my < w && pL[my] !== 0 && (my * span) + 1 < M) {
        const xAx = pAx[mx], xAy = pAy[mx], xBx = pBx[mx], xBy = pBy[mx], Rx = pR[mx];
        const yAx = pAx[my], yAy = pAy[my], yBx = pBx[my], yBy = pBy[my], Ry = pR[my];
        const xA = pAabs[mx], yA = pAabs[my], xB = pBabs[mx];
        const xQx = pQx[mx], xQy = pQy[mx], yQx = pQx[my], yQy = pQy[my];
        const xQ = pQabs[mx], yQ = pQabs[my];

        ax = yAx * xAx - yAy * xAy; ay = yAx * xAy + yAy * xAx;
        bx = yAx * xBx - yAy * xBy + yBx; by = yAx * xBy + yAy * xBx + yBy;
        if (Math.abs(ax) <= BLA_MAX_AB && Math.abs(ay) <= BLA_MAX_AB
          && Math.abs(bx) <= BLA_MAX_AB && Math.abs(by) <= BLA_MAX_AB) {
          const Aabs = xA * yA;
          let Babs = 0, BabsLo = 0;
          if (useCAbs) {
            const abx = Math.abs(bx), aby = Math.abs(by);
            if (abx > aby) { Babs = abx + OCT_K * aby; BabsLo = abx; }
            else { Babs = aby + OCT_K * abx; BabsLo = aby; }
          }

          const invXA = xA > 0 ? 1 / xA : 0;

          // Exact running linear-BLA validity radius (guarantees R_BQA >= R_BLA at every level).
          let rLin = pRlin[mx];
          if (rLin > 0) {
            const yRlin = pRlin[my];
            if (yRlin <= 0) rLin = 0;
            else if (invXA > 0) {
              const xBc = useCAbs && cAbs > 1e-30 * xA ? xB * cAbs : 0;
              const rlY = (yRlin - xBc) * invXA;
              if (rlY < rLin) rLin = rlY;
            }
            if (!(rLin > 0)) rLin = 0;
          }

          const ax2x = xAx * xAx - xAy * xAy;
          const ax2y = 2 * xAx * xAy;
          qx = yAx * xQx - yAy * xQy + (yQx * ax2x - yQy * ax2y);
          qy = yAx * xQy + yAy * xQx + (yQx * ax2y + yQy * ax2x);

          const quadCrossOk = !useCAbs || (2 * yQ * xB * cAbs <= eps * yA && yQ * xB * xB * cAbs <= eps * BabsLo);
          const quadOk = Math.abs(qx) <= BQA_MAX_Q && Math.abs(qy) <= BQA_MAX_Q && quadCrossOk;
          let Qabs;

          if (quadOk) {
            r = Rx;
            if (xQ > 0) { const rSub = 0.125 * xA / xQ; if (rSub < r) r = rSub; }
            if (invXA > 0) {
              const xBc = useCAbs && cAbs > 1e-30 * xA ? xB * cAbs : 0;
              const rFromY = (Ry - xBc) * invXA * INV_1_125;
              if (rFromY < r) r = rFromY;
            }
            if (yQ > 0 && xQ > 0) { const num = eps * yA, den = 2 * yQ * xQ; if (num < den * r * r) r = Math.sqrt(num / den); }
            const aqx = Math.abs(qx), aqy = Math.abs(qy);
            Qabs = aqx > aqy ? aqx + OCT_K * aqy : aqy + OCT_K * aqx;
            if (Qabs > 0 && (r < 1e-30 || Qabs > 1e24 * Aabs)) {
              const rCap = eps * Aabs / Qabs;
              if (rCap < r) r = rCap;
            }
            if (rLin > r) { qx = 0; qy = 0; Qabs = 0; r = rLin; }
          } else {
            qx = 0; qy = 0; Qabs = 0;
            if (!useCAbs || yQ * xB * cAbs <= eps * yA) {
              r = Rx;
              if (xQ > 0) { const rX = eps * xA / xQ; if (rX < r) r = rX; }
              if (invXA > 0) {
                const xBc = useCAbs && cAbs > 1e-30 * xA ? xB * cAbs : 0;
                const rFromY = (Ry - xBc) * invXA;
                if (rFromY < r) r = rFromY;
                if (yQ > 0) { const rY = (eps * yA * invXA) / yQ; if (rY < r) r = rY; }
              }
            } else {
              r = 0;
            }
            if (rLin > r) r = rLin;
          }
          if (r > 0) {
            l = lx + pL[my];
            cAx[dst] = ax; cAy[dst] = ay; cBx[dst] = bx; cBy[dst] = by;
            cQx[dst] = qx; cQy[dst] = qy; cR[dst] = r; cAabs[dst] = Aabs;
            if (useCAbs) cBabs[dst] = Babs;
            cQabs[dst] = Qabs; cRlin[dst] = rLin; cL[dst] = l;
            merged = true;
          }
        }
      }
      if (!merged) {
        if (pruneSingle && lx <= 1) continue;
        ax = pAx[mx]; ay = pAy[mx]; bx = pBx[mx]; by = pBy[mx];
        qx = pQx[mx]; qy = pQy[mx]; r = pR[mx]; l = lx;
        cAx[dst] = ax; cAy[dst] = ay; cBx[dst] = bx; cBy[dst] = by;
        cQx[dst] = qx; cQy[dst] = qy; cR[dst] = r; cAabs[dst] = pAabs[mx];
        if (useCAbs) cBabs[dst] = pBabs[mx];
        cQabs[dst] = pQabs[mx]; cRlin[dst] = pRlin[mx]; cL[dst] = l;
      }

      if (doPack) {
        const key = encodeR2Key(r);
        if (key !== 0) {
          if (r > maxPackedR) maxPackedR = r;
          const idx = baseIdx + dst, po = idx * 2, fo = idx * 6;
          probesU32[po] = l; probesU32[po + 1] = key;
          payload[fo] = ax; payload[fo + 1] = ay;
          payload[fo + 2] = bx; payload[fo + 3] = by;
          payload[fo + 4] = qx; payload[fo + 5] = qy;
        }
      }
    }

    let t;
    t = pAx; pAx = cAx; cAx = t; t = pAy; pAy = cAy; cAy = t;
    t = pBx; pBx = cBx; cBx = t; t = pBy; pBy = cBy; cBy = t;
    t = pQx; pQx = cQx; cQx = t; t = pQy; pQy = cQy; cQy = t;
    t = pR; pR = cR; cR = t; t = pAabs; pAabs = cAabs; cAabs = t;
    t = pBabs; pBabs = cBabs; cBabs = t; t = pQabs; pQabs = cQabs; cQabs = t;
    t = pRlin; pRlin = cRlin; cRlin = t; t = pL; pL = cL; cL = t;
    w = dstW;
  }
  return maxPackedR;
}

function buildBQAMinLevel0(
  Zx, Zy, M, L, levelWidths, offsets, eps, cAbs, useCAbs, probesU32, payload, shouldAbort,
) {
  const tileL = L < TILE_SHIFT ? L : TILE_SHIFT;
  const numBlocks = (M + TILE_SIZE - 1) >>> TILE_SHIFT;
  const hasRootPass = L > TILE_SHIFT;

  const tileSlab = ensureTileSlab((TILE_SIZE + TILE_HALF) * 11 * 8 + (TILE_SIZE + TILE_HALF) * 4);
  const aF64 = new Float64Array(tileSlab, 0, TILE_SIZE * 11);
  const bF64 = new Float64Array(tileSlab, TILE_SIZE * 11 * 8, TILE_HALF * 11);
  const tU32Off = (TILE_SIZE + TILE_HALF) * 11 * 8;
  const aL = new Uint32Array(tileSlab, tU32Off, TILE_SIZE);
  const bL = new Uint32Array(tileSlab, tU32Off + TILE_SIZE * 4, TILE_HALF);

  const aAx = aF64.subarray(0, TILE_SIZE), aAy = aF64.subarray(TILE_SIZE, TILE_SIZE * 2);
  const aBx = aF64.subarray(TILE_SIZE * 2, TILE_SIZE * 3), aBy = aF64.subarray(TILE_SIZE * 3, TILE_SIZE * 4);
  const aQx = aF64.subarray(TILE_SIZE * 4, TILE_SIZE * 5), aQy = aF64.subarray(TILE_SIZE * 5, TILE_SIZE * 6);
  const aR = aF64.subarray(TILE_SIZE * 6, TILE_SIZE * 7), aAabs = aF64.subarray(TILE_SIZE * 7, TILE_SIZE * 8);
  const aBabs = aF64.subarray(TILE_SIZE * 8, TILE_SIZE * 9), aQabs = aF64.subarray(TILE_SIZE * 9, TILE_SIZE * 10);
  const aRlin = aF64.subarray(TILE_SIZE * 10, TILE_SIZE * 11);

  const bAx = bF64.subarray(0, TILE_HALF), bAy = bF64.subarray(TILE_HALF, TILE_HALF * 2);
  const bBx = bF64.subarray(TILE_HALF * 2, TILE_HALF * 3), bBy = bF64.subarray(TILE_HALF * 3, TILE_HALF * 4);
  const bQx = bF64.subarray(TILE_HALF * 4, TILE_HALF * 5), bQy = bF64.subarray(TILE_HALF * 5, TILE_HALF * 6);
  const bR = bF64.subarray(TILE_HALF * 6, TILE_HALF * 7), bAabs = bF64.subarray(TILE_HALF * 7, TILE_HALF * 8);
  const bBabs = bF64.subarray(TILE_HALF * 8, TILE_HALF * 9), bQabs = bF64.subarray(TILE_HALF * 9, TILE_HALF * 10);
  const bRlin = bF64.subarray(TILE_HALF * 10, TILE_HALF * 11);

  let rSlab = null, rAx, rAy, rBx, rBy, rQx, rQy, rR, rAabs, rBabs, rQabs, rRlin, rL;
  if (hasRootPass) {
    const rHalf = (numBlocks + 1) >> 1;
    rSlab = ensureRootSlab((numBlocks + rHalf) * 11 * 8 + (numBlocks + rHalf) * 4);
    const rPF64 = new Float64Array(rSlab, 0, numBlocks * 11);
    rL = new Uint32Array(rSlab, (numBlocks + rHalf) * 11 * 8, numBlocks);
    rL.fill(0);
    rAx = rPF64.subarray(0, numBlocks); rAy = rPF64.subarray(numBlocks, numBlocks * 2);
    rBx = rPF64.subarray(numBlocks * 2, numBlocks * 3); rBy = rPF64.subarray(numBlocks * 3, numBlocks * 4);
    rQx = rPF64.subarray(numBlocks * 4, numBlocks * 5); rQy = rPF64.subarray(numBlocks * 5, numBlocks * 6);
    rR = rPF64.subarray(numBlocks * 6, numBlocks * 7); rAabs = rPF64.subarray(numBlocks * 7, numBlocks * 8);
    rBabs = rPF64.subarray(numBlocks * 8, numBlocks * 9); rQabs = rPF64.subarray(numBlocks * 9, numBlocks * 10);
    rRlin = rPF64.subarray(numBlocks * 10, numBlocks * 11);
  }

  let maxPackedR = 0;
  const base0 = offsets[0];

  for (let blk = 0; blk < numBlocks; blk++) {
    if (shouldAbort && (blk & 3) === 0 && shouldAbort()) return -1;
    const start = blk * TILE_SIZE;
    const remM = M - start;
    const blkM = remM < TILE_SIZE ? remM : TILE_SIZE;

    let pAx = aAx, pAy = aAy, pBx = aBx, pBy = aBy, pQx = aQx, pQy = aQy;
    let pR = aR, pAabs = aAabs, pBabs = aBabs, pQabs = aQabs, pRlin = aRlin, pL = aL;
    let cAx = bAx, cAy = bAy, cBx = bBx, cBy = bBy, cQx = bQx, cQy = bQy;
    let cR = bR, cAabs = bAabs, cBabs = bBabs, cQabs = bQabs, cRlin = bRlin, cL = bL;

    pL.fill(0, 0, blkM);
    for (let i = 0; i < blkM; i++) {
      const gi = start + i;
      const ax = 2 * Zx[gi], ay = 2 * Zy[gi];
      const a2 = ax * ax + ay * ay;
      if (!(a2 > 1e-60)) continue;
      const Aabs = Math.sqrt(a2);
      const R = useCAbs ? 0.125 * Aabs - cAbs / Aabs : 0.125 * Aabs;
      if (!(R > 0)) continue;
      const Rlin = useCAbs ? Math.max(0, eps * Aabs - cAbs / Aabs) : eps * Aabs;
      pAx[i] = ax; pAy[i] = ay; pBx[i] = 1; pBy[i] = 0; pQx[i] = 1; pQy[i] = 0;
      pR[i] = R; pAabs[i] = Aabs; pBabs[i] = 1; pQabs[i] = 1; pRlin[i] = Rlin; pL[i] = 1;
      const key = encodeR2Key(R);
      if (key !== 0) {
        if (R > maxPackedR) maxPackedR = R;
        const idx = base0 + gi, po = idx * 2, fo = idx * 6;
        probesU32[po] = 1; probesU32[po + 1] = key;
        payload[fo] = ax; payload[fo + 1] = ay; payload[fo + 2] = 1; payload[fo + 3] = 0;
        payload[fo + 4] = 1; payload[fo + 5] = 0;
      }
    }

    let w = blkM;
    for (let level = 1; level <= tileL; level++) {
      const dstW = (w + 1) >> 1;
      cL.fill(0, 0, dstW);
      const shift = level - 1, span = 1 << shift;
      const baseIdx = offsets[level] + blk * (TILE_SIZE >> level);
      for (let dst = 0; dst < dstW; dst++) {
        const mx = dst << 1, lx = pL[mx];
        if (!lx) continue;
        const my = mx + 1;
        let ax, ay, bx, by, qx, qy, r, l;
        let merged = false;
        if (lx === span && my < w && pL[my] !== 0 && (my << shift) + 1 < remM) {
          const xAx = pAx[mx], xAy = pAy[mx], xBx = pBx[mx], xBy = pBy[mx], Rx = pR[mx];
          const yAx = pAx[my], yAy = pAy[my], yBx = pBx[my], yBy = pBy[my], Ry = pR[my];
          const xA = pAabs[mx], yA = pAabs[my], xB = pBabs[mx];
          const xQx = pQx[mx], xQy = pQy[mx], yQx = pQx[my], yQy = pQy[my];
          const xQ = pQabs[mx], yQ = pQabs[my];

          ax = yAx * xAx - yAy * xAy; ay = yAx * xAy + yAy * xAx;
          bx = yAx * xBx - yAy * xBy + yBx; by = yAx * xBy + yAy * xBx + yBy;
          if (Math.abs(ax) <= BLA_MAX_AB && Math.abs(ay) <= BLA_MAX_AB
            && Math.abs(bx) <= BLA_MAX_AB && Math.abs(by) <= BLA_MAX_AB) {
            const Aabs = xA * yA;
            let Babs = 0, BabsLo = 0;
            if (useCAbs) {
              const abx = Math.abs(bx), aby = Math.abs(by);
              if (abx > aby) { Babs = abx + OCT_K * aby; BabsLo = abx; }
              else { Babs = aby + OCT_K * abx; BabsLo = aby; }
            }

            const invXA = xA > 0 ? 1 / xA : 0;

            let rLin = pRlin[mx];
            if (rLin > 0) {
              const yRlin = pRlin[my];
              if (yRlin <= 0) rLin = 0;
              else if (invXA > 0) {
                const xBc = useCAbs && cAbs > 1e-30 * xA ? xB * cAbs : 0;
                const rlY = (yRlin - xBc) * invXA;
                if (rlY < rLin) rLin = rlY;
              }
              if (!(rLin > 0)) rLin = 0;
            }

            const ax2x = xAx * xAx - xAy * xAy;
            const ax2y = 2 * xAx * xAy;
            qx = yAx * xQx - yAy * xQy + (yQx * ax2x - yQy * ax2y);
            qy = yAx * xQy + yAy * xQx + (yQx * ax2y + yQy * ax2x);

            const quadCrossOk = !useCAbs || (2 * yQ * xB * cAbs <= eps * yA && yQ * xB * xB * cAbs <= eps * BabsLo);
            const quadOk = Math.abs(qx) <= BQA_MAX_Q && Math.abs(qy) <= BQA_MAX_Q && quadCrossOk;
            let Qabs;

            if (quadOk) {
              r = Rx;
              if (xQ > 0) { const rSub = 0.125 * xA / xQ; if (rSub < r) r = rSub; }
              if (invXA > 0) {
                const xBc = useCAbs && cAbs > 1e-30 * xA ? xB * cAbs : 0;
                const rFromY = (Ry - xBc) * invXA * INV_1_125;
                if (rFromY < r) r = rFromY;
              }
              if (yQ > 0 && xQ > 0) { const num = eps * yA, den = 2 * yQ * xQ; if (num < den * r * r) r = Math.sqrt(num / den); }
              const aqx = Math.abs(qx), aqy = Math.abs(qy);
              Qabs = aqx > aqy ? aqx + OCT_K * aqy : aqy + OCT_K * aqx;
              if (Qabs > 0 && (r < 1e-30 || Qabs > 1e24 * Aabs)) {
                const rCap = eps * Aabs / Qabs;
                if (rCap < r) r = rCap;
              }
              if (rLin > r) { qx = 0; qy = 0; Qabs = 0; r = rLin; }
            } else {
              qx = 0; qy = 0; Qabs = 0;
              if (!useCAbs || yQ * xB * cAbs <= eps * yA) {
                r = Rx;
                if (xQ > 0) { const rX = eps * xA / xQ; if (rX < r) r = rX; }
                if (invXA > 0) {
                  const xBc = useCAbs && cAbs > 1e-30 * xA ? xB * cAbs : 0;
                  const rFromY = (Ry - xBc) * invXA;
                  if (rFromY < r) r = rFromY;
                  if (yQ > 0) { const rY = (eps * yA * invXA) / yQ; if (rY < r) r = rY; }
                }
              } else {
                r = 0;
              }
              if (rLin > r) r = rLin;
            }
            if (r > 0) {
              l = lx + pL[my];
              cAx[dst] = ax; cAy[dst] = ay; cBx[dst] = bx; cBy[dst] = by;
              cQx[dst] = qx; cQy[dst] = qy; cR[dst] = r; cAabs[dst] = Aabs;
              if (useCAbs) cBabs[dst] = Babs;
              cQabs[dst] = Qabs; cRlin[dst] = rLin; cL[dst] = l;
              merged = true;
            }
          }
        }
        if (!merged) {
          ax = pAx[mx]; ay = pAy[mx]; bx = pBx[mx]; by = pBy[mx];
          qx = pQx[mx]; qy = pQy[mx]; r = pR[mx]; l = lx;
          cAx[dst] = ax; cAy[dst] = ay; cBx[dst] = bx; cBy[dst] = by;
          cQx[dst] = qx; cQy[dst] = qy; cR[dst] = r; cAabs[dst] = pAabs[mx];
          if (useCAbs) cBabs[dst] = pBabs[mx];
          cQabs[dst] = pQabs[mx]; cRlin[dst] = pRlin[mx]; cL[dst] = l;
        }
        const key = encodeR2Key(r);
        if (key !== 0) {
          if (r > maxPackedR) maxPackedR = r;
          const idx = baseIdx + dst, po = idx * 2, fo = idx * 6;
          probesU32[po] = l; probesU32[po + 1] = key;
          payload[fo] = ax; payload[fo + 1] = ay;
          payload[fo + 2] = bx; payload[fo + 3] = by;
          payload[fo + 4] = qx; payload[fo + 5] = qy;
        }
      }
      let t;
      t = pAx; pAx = cAx; cAx = t; t = pAy; pAy = cAy; cAy = t;
      t = pBx; pBx = cBx; cBx = t; t = pBy; pBy = cBy; cBy = t;
      t = pQx; pQx = cQx; cQx = t; t = pQy; pQy = cQy; cQy = t;
      t = pR; pR = cR; cR = t; t = pAabs; pAabs = cAabs; cAabs = t;
      t = pBabs; pBabs = cBabs; cBabs = t; t = pQabs; pQabs = cQabs; cQabs = t;
      t = pRlin; pRlin = cRlin; cRlin = t; t = pL; pL = cL; cL = t;
      w = dstW;
    }

    if (hasRootPass && pL[0] !== 0) {
      rAx[blk] = pAx[0]; rAy[blk] = pAy[0]; rBx[blk] = pBx[0]; rBy[blk] = pBy[0];
      rQx[blk] = pQx[0]; rQy[blk] = pQy[0]; rR[blk] = pR[0]; rAabs[blk] = pAabs[0];
      if (useCAbs) rBabs[blk] = pBabs[0];
      rQabs[blk] = pQabs[0]; rRlin[blk] = pRlin[0]; rL[blk] = pL[0];
    }
  }

  if (hasRootPass) {
    maxPackedR = finishBQARoots(
      rSlab, numBlocks, M, L, 0, levelWidths, offsets,
      eps, cAbs, useCAbs, false, probesU32, payload, maxPackedR,
    );
  }
  return maxPackedR;
}

/**
 * Build a Quadratic BQA skip table (`δ_{n+l} ≈ A·δ + B·Δc + Q·δ²`, SoA: 32 B/entry).
 * Widens validity radii by ~1000–2300× over linear BLA at `ε = 2^-24`, dramatically
 * accelerating mid-deep views and high-iteration minibrots.
 *
 * Block-tiled (`TILE_SIZE = 1024`) with fused Level 0→1 (when `minLevel >= 1`),
 * sqrt-free conservative octagon norm bounds + guarded cubic radius, and direct
 * zero-copy SoA packing (`[header | probes(l, r2_key) | payload(Ax, Ay, Bx, By, Qx, Qy)]`).
 */
export function buildBQA(ref, opts = {}) {
  const eps = opts.eps ?? Math.pow(2, -24);
  const cAbs = opts.cAbs ?? 0;
  const M = ref.M;
  if (M < 1) {
    const emptyBuf = new ArrayBuffer((HEADER_U32 + 8) * 4);
    return {
      algo: 'BQA', stride: 8, payloadStride: 6,
      M: 0, L: 0, minLevel: 0, offsets: new Uint32Array(0),
      entryCount: 0,
      probesU32: new Uint32Array(0),
      payload: new Float32Array(0),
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

  // Single direct-SoA output allocation:
  //   Header (68 u32) + Probes (entryCount × 2 u32) + Payload (entryCount × 6 f32)
  const totalWords = HEADER_U32 + entryCount * 8;
  const totalBytes = Math.ceil((totalWords * 4) / 16) * 16;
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
  outU32[65] = SKIP_ALGO_BQA;
  const probesU32 = new Uint32Array(outBuf, HEADER_U32 * 4, entryCount * 2);
  const payload = new Float32Array(outBuf, (HEADER_U32 + entryCount * 2) * 4, entryCount * 6);

  const Zx = ref.Zx;
  const Zy = ref.Zy;
  const useCAbs = cAbs > 0;
  const shouldAbort = opts.shouldAbort;

  if (minLevel === 0) {
    const maxPackedR = buildBQAMinLevel0(
      Zx, Zy, M, L, levelWidths, offsets, eps, cAbs, useCAbs, probesU32, payload, shouldAbort,
    );
    if (maxPackedR < 0) return null;
    writeHeaderBounds(outF32, outU32, maxPackedR);
    return {
      algo: 'BQA', stride: 8, payloadStride: 6,
      M, L, minLevel, offsets, entryCount, probesU32, payload, packed: outF32,
    };
  }

  // Fixed 92 KB L1/L2-resident tile scratch slab (two 512-entry banks).
  const tileSlab = ensureTileSlab(TILE_SIZE * 11 * 8 + TILE_SIZE * 4);
  const aF64 = new Float64Array(tileSlab, 0, TILE_HALF * 11);
  const bF64 = new Float64Array(tileSlab, TILE_HALF * 11 * 8, TILE_HALF * 11);
  const tU32Off = TILE_SIZE * 11 * 8;
  const aL = new Uint32Array(tileSlab, tU32Off, TILE_HALF);
  const bL = new Uint32Array(tileSlab, tU32Off + TILE_HALF * 4, TILE_HALF);

  const aAx = aF64.subarray(0, TILE_HALF), aAy = aF64.subarray(TILE_HALF, TILE_HALF * 2);
  const aBx = aF64.subarray(TILE_HALF * 2, TILE_HALF * 3), aBy = aF64.subarray(TILE_HALF * 3, TILE_HALF * 4);
  const aQx = aF64.subarray(TILE_HALF * 4, TILE_HALF * 5), aQy = aF64.subarray(TILE_HALF * 5, TILE_HALF * 6);
  const aR = aF64.subarray(TILE_HALF * 6, TILE_HALF * 7), aAabs = aF64.subarray(TILE_HALF * 7, TILE_HALF * 8);
  const aBabs = aF64.subarray(TILE_HALF * 8, TILE_HALF * 9), aQabs = aF64.subarray(TILE_HALF * 9, TILE_HALF * 10);
  const aRlin = aF64.subarray(TILE_HALF * 10, TILE_HALF * 11);

  const bAx = bF64.subarray(0, TILE_HALF), bAy = bF64.subarray(TILE_HALF, TILE_HALF * 2);
  const bBx = bF64.subarray(TILE_HALF * 2, TILE_HALF * 3), bBy = bF64.subarray(TILE_HALF * 3, TILE_HALF * 4);
  const bQx = bF64.subarray(TILE_HALF * 4, TILE_HALF * 5), bQy = bF64.subarray(TILE_HALF * 5, TILE_HALF * 6);
  const bR = bF64.subarray(TILE_HALF * 6, TILE_HALF * 7), bAabs = bF64.subarray(TILE_HALF * 7, TILE_HALF * 8);
  const bBabs = bF64.subarray(TILE_HALF * 8, TILE_HALF * 9), bQabs = bF64.subarray(TILE_HALF * 9, TILE_HALF * 10);
  const bRlin = bF64.subarray(TILE_HALF * 10, TILE_HALF * 11);

  const tileL = L < TILE_SHIFT ? L : TILE_SHIFT;
  const numBlocks = (M + TILE_SIZE - 1) >>> TILE_SHIFT;
  const hasRootPass = L > TILE_SHIFT;

  let rSlab = null, rAx, rAy, rBx, rBy, rQx, rQy, rR, rAabs, rBabs, rQabs, rRlin, rL;
  if (hasRootPass) {
    const rHalf = (numBlocks + 1) >> 1;
    rSlab = ensureRootSlab((numBlocks + rHalf) * 11 * 8 + (numBlocks + rHalf) * 4);
    const rPF64 = new Float64Array(rSlab, 0, numBlocks * 11);
    rL = new Uint32Array(rSlab, (numBlocks + rHalf) * 11 * 8, numBlocks);
    rL.fill(0);
    rAx = rPF64.subarray(0, numBlocks); rAy = rPF64.subarray(numBlocks, numBlocks * 2);
    rBx = rPF64.subarray(numBlocks * 2, numBlocks * 3); rBy = rPF64.subarray(numBlocks * 3, numBlocks * 4);
    rQx = rPF64.subarray(numBlocks * 4, numBlocks * 5); rQy = rPF64.subarray(numBlocks * 5, numBlocks * 6);
    rR = rPF64.subarray(numBlocks * 6, numBlocks * 7); rAabs = rPF64.subarray(numBlocks * 7, numBlocks * 8);
    rBabs = rPF64.subarray(numBlocks * 8, numBlocks * 9); rQabs = rPF64.subarray(numBlocks * 9, numBlocks * 10);
    rRlin = rPF64.subarray(numBlocks * 10, numBlocks * 11);
  }

  let maxPackedR = 0;
  const doPack1 = minLevel <= 1;

  for (let blk = 0; blk < numBlocks; blk++) {
    if (shouldAbort && (blk & 3) === 0 && shouldAbort()) return null;
    const start = blk * TILE_SIZE;
    const remM = M - start;
    const blkM = remM < TILE_SIZE ? remM : TILE_SIZE;

    let pAx = aAx, pAy = aAy, pBx = aBx, pBy = aBy, pQx = aQx, pQy = aQy;
    let pR = aR, pAabs = aAabs, pBabs = aBabs, pQabs = aQabs, pRlin = aRlin, pL = aL;
    let cAx = bAx, cAy = bAy, cBx = bBx, cBy = bBy, cQx = bQx, cQy = bQy;
    let cR = bR, cAabs = bAabs, cBabs = bBabs, cQabs = bQabs, cRlin = bRlin, cL = bL;

    // Fused Level 0 -> Level 1 directly from Zx, Zy (zero Level-0 scratch writes;
    // exploits Bx=1, By=0, Qx=1, Qy=0, Babs=1, Qabs=1 on both leaves).
    let w = (blkM + 1) >> 1;
    pL.fill(0, 0, w);
    const mergePairs = Math.min(blkM >> 1, Math.max(0, remM - 1) >> 1);
    const base1 = doPack1 ? (offsets[1] + blk * TILE_HALF) : 0;

    for (let dst = 0; dst < mergePairs; dst++) {
      const i0 = start + (dst << 1);
      const xAx = 2 * Zx[i0], xAy = 2 * Zy[i0];
      const xa2 = xAx * xAx + xAy * xAy;
      if (!(xa2 > 1e-60)) continue;
      const xA = Math.sqrt(xa2);
      const invXA = 1 / xA;
      const cInvXA = useCAbs && cAbs > 1e-30 * xA ? cAbs * invXA : 0;
      const Rx = 0.125 * xA - cInvXA;
      if (!(Rx > 0)) continue;

      const i1 = i0 + 1;
      const yAx = 2 * Zx[i1], yAy = 2 * Zy[i1];
      const ya2 = yAx * yAx + yAy * yAy;
      if (!(ya2 > 1e-60)) continue;
      const yA = Math.sqrt(ya2);
      const invYA = 1 / yA;
      const cInvYA = useCAbs && cAbs > 1e-30 * yA ? cAbs * invYA : 0;
      const Ry = 0.125 * yA - cInvYA;
      if (!(Ry > 0)) continue;

      const ax = yAx * xAx - yAy * xAy;
      const ay = yAx * xAy + yAy * xAx;
      const bx = yAx + 1;
      const by = yAy;
      if (!(Math.abs(ax) <= BLA_MAX_AB && Math.abs(ay) <= BLA_MAX_AB
        && Math.abs(bx) <= BLA_MAX_AB && Math.abs(by) <= BLA_MAX_AB)) continue;

      const Aabs = xA * yA;
      let Babs = 0, BabsLo = 0;
      if (useCAbs) {
        const abx = Math.abs(bx), aby = Math.abs(by);
        if (abx > aby) { Babs = abx + OCT_K * aby; BabsLo = abx; }
        else { Babs = aby + OCT_K * abx; BabsLo = aby; }
      }

      // Exact running linear-BLA validity radius for Level 0 -> Level 1.
      let rLin = eps * xA - cInvXA;
      if (rLin > 0) {
        const yRlin = eps * yA - cInvYA;
        if (yRlin <= 0) rLin = 0;
        else {
          const rlY = (useCAbs && cAbs > 1e-30 * xA ? (yRlin - cAbs) : yRlin) * invXA;
          if (rlY < rLin) rLin = rlY;
        }
        if (!(rLin > 0)) rLin = 0;
      } else {
        rLin = 0;
      }

      // Q_z = A_y · 1 + 1 · A_x²
      let qx = yAx + (xAx * xAx - xAy * xAy);
      let qy = yAy + 2 * xAx * xAy;

      const quadCrossOk = !useCAbs || (2 * cAbs <= eps * yA && cAbs <= eps * BabsLo);
      const quadOk = Math.abs(qx) <= BQA_MAX_Q && Math.abs(qy) <= BQA_MAX_Q && quadCrossOk;
      let r, Qabs;

      if (quadOk) {
        r = Rx;
        const rFromY = (useCAbs && cAbs > 1e-30 * xA ? (Ry - cAbs) : Ry) * invXA * INV_1_125;
        if (rFromY < r) r = rFromY;
        const cubNum = 0.5 * eps * yA;
        if (cubNum < r * r) r = Math.sqrt(cubNum);
        const aqx = Math.abs(qx), aqy = Math.abs(qy);
        Qabs = aqx > aqy ? aqx + OCT_K * aqy : aqy + OCT_K * aqx;
        if (Qabs > 0 && (r < 1e-30 || Qabs > 1e24 * Aabs)) {
          const rCap = eps * Aabs / Qabs;
          if (rCap < r) r = rCap;
        }
        if (rLin > r) { qx = 0; qy = 0; Qabs = 0; r = rLin; }
      } else {
        qx = 0; qy = 0; Qabs = 0;
        if (!useCAbs || cAbs <= eps * yA) {
          r = eps * xA;
          if (Rx < r) r = Rx;
          const rFromY = (useCAbs && cAbs > 1e-30 * xA ? (Ry - cAbs) : Ry) * invXA;
          if (rFromY < r) r = rFromY;
          const rY = eps * yA * invXA;
          if (rY < r) r = rY;
        } else {
          r = 0;
        }
        if (rLin > r) r = rLin;
      }

      if (!(r > 0)) continue;

      pAx[dst] = ax; pAy[dst] = ay; pBx[dst] = bx; pBy[dst] = by;
      pQx[dst] = qx; pQy[dst] = qy; pR[dst] = r; pAabs[dst] = Aabs;
      if (useCAbs) pBabs[dst] = Babs;
      pQabs[dst] = Qabs; pRlin[dst] = rLin; pL[dst] = 2;

      if (doPack1) {
        const key = encodeR2Key(r);
        if (key !== 0) {
          if (r > maxPackedR) maxPackedR = r;
          const idx = base1 + dst, po = idx * 2, fo = idx * 6;
          probesU32[po] = 2; probesU32[po + 1] = key;
          payload[fo] = ax; payload[fo + 1] = ay;
          payload[fo + 2] = bx; payload[fo + 3] = by;
          payload[fo + 4] = qx; payload[fo + 5] = qy;
        }
      }
    }

    // Tile levels 2..tileL (L1/L2 cache-resident).
    for (let level = 2; level <= tileL; level++) {
      const dstW = (w + 1) >> 1;
      cL.fill(0, 0, dstW);
      const shift = level - 1, span = 1 << shift;
      const doPack = level >= minLevel;
      const baseIdx = doPack ? (offsets[level] + blk * (TILE_SIZE >> level)) : 0;

      for (let dst = 0; dst < dstW; dst++) {
        const mx = dst << 1, lx = pL[mx];
        if (!lx) continue;

        const my = mx + 1;
        let ax, ay, bx, by, qx, qy, r, l;
        let merged = false;
        if (lx === span && my < w && pL[my] !== 0 && (my << shift) + 1 < remM) {
          const xAx = pAx[mx], xAy = pAy[mx], xBx = pBx[mx], xBy = pBy[mx], Rx = pR[mx];
          const yAx = pAx[my], yAy = pAy[my], yBx = pBx[my], yBy = pBy[my], Ry = pR[my];
          const xA = pAabs[mx], yA = pAabs[my], xB = pBabs[mx];
          const xQx = pQx[mx], xQy = pQy[mx], yQx = pQx[my], yQy = pQy[my];
          const xQ = pQabs[mx], yQ = pQabs[my];

          ax = yAx * xAx - yAy * xAy; ay = yAx * xAy + yAy * xAx;
          bx = yAx * xBx - yAy * xBy + yBx; by = yAx * xBy + yAy * xBx + yBy;
          if (Math.abs(ax) <= BLA_MAX_AB && Math.abs(ay) <= BLA_MAX_AB
            && Math.abs(bx) <= BLA_MAX_AB && Math.abs(by) <= BLA_MAX_AB) {
            const Aabs = xA * yA;
            let Babs = 0, BabsLo = 0;
            if (useCAbs) {
              const abx = Math.abs(bx), aby = Math.abs(by);
              if (abx > aby) { Babs = abx + OCT_K * aby; BabsLo = abx; }
              else { Babs = aby + OCT_K * abx; BabsLo = aby; }
            }

            const invXA = xA > 0 ? 1 / xA : 0;

            let rLin = pRlin[mx];
            if (rLin > 0) {
              const yRlin = pRlin[my];
              if (yRlin <= 0) rLin = 0;
              else if (invXA > 0) {
                const xBc = useCAbs && cAbs > 1e-30 * xA ? xB * cAbs : 0;
                const rlY = (yRlin - xBc) * invXA;
                if (rlY < rLin) rLin = rlY;
              }
              if (!(rLin > 0)) rLin = 0;
            }

            const ax2x = xAx * xAx - xAy * xAy;
            const ax2y = 2 * xAx * xAy;
            qx = yAx * xQx - yAy * xQy + (yQx * ax2x - yQy * ax2y);
            qy = yAx * xQy + yAy * xQx + (yQx * ax2y + yQy * ax2x);

            const quadCrossOk = !useCAbs || (2 * yQ * xB * cAbs <= eps * yA && yQ * xB * xB * cAbs <= eps * BabsLo);
            const quadOk = Math.abs(qx) <= BQA_MAX_Q && Math.abs(qy) <= BQA_MAX_Q && quadCrossOk;
            let Qabs;

            if (quadOk) {
              r = Rx;
              if (xQ > 0) { const rSub = 0.125 * xA / xQ; if (rSub < r) r = rSub; }
              if (invXA > 0) {
                const xBc = useCAbs && cAbs > 1e-30 * xA ? xB * cAbs : 0;
                const rFromY = (Ry - xBc) * invXA * INV_1_125;
                if (rFromY < r) r = rFromY;
              }
              if (yQ > 0 && xQ > 0) { const num = eps * yA, den = 2 * yQ * xQ; if (num < den * r * r) r = Math.sqrt(num / den); }
              const aqx = Math.abs(qx), aqy = Math.abs(qy);
              Qabs = aqx > aqy ? aqx + OCT_K * aqy : aqy + OCT_K * aqx;
              if (Qabs > 0 && (r < 1e-30 || Qabs > 1e24 * Aabs)) {
                const rCap = eps * Aabs / Qabs;
                if (rCap < r) r = rCap;
              }
              if (rLin > r) { qx = 0; qy = 0; Qabs = 0; r = rLin; }
            } else {
              qx = 0; qy = 0; Qabs = 0;
              if (!useCAbs || yQ * xB * cAbs <= eps * yA) {
                r = Rx;
                if (xQ > 0) { const rX = eps * xA / xQ; if (rX < r) r = rX; }
                if (invXA > 0) {
                  const xBc = useCAbs && cAbs > 1e-30 * xA ? xB * cAbs : 0;
                  const rFromY = (Ry - xBc) * invXA;
                  if (rFromY < r) r = rFromY;
                  if (yQ > 0) { const rY = (eps * yA * invXA) / yQ; if (rY < r) r = rY; }
                }
              } else {
                r = 0;
              }
              if (rLin > r) r = rLin;
            }

            if (r > 0) {
              l = lx + pL[my];
              cAx[dst] = ax; cAy[dst] = ay; cBx[dst] = bx; cBy[dst] = by;
              cQx[dst] = qx; cQy[dst] = qy; cR[dst] = r; cAabs[dst] = Aabs;
              if (useCAbs) cBabs[dst] = Babs;
              cQabs[dst] = Qabs; cRlin[dst] = rLin; cL[dst] = l;
              merged = true;
            }
          }
        }
        if (!merged) {
          if (lx <= 1) continue;
          ax = pAx[mx]; ay = pAy[mx]; bx = pBx[mx]; by = pBy[mx];
          qx = pQx[mx]; qy = pQy[mx]; r = pR[mx]; l = lx;
          cAx[dst] = ax; cAy[dst] = ay; cBx[dst] = bx; cBy[dst] = by;
          cQx[dst] = qx; cQy[dst] = qy; cR[dst] = r; cAabs[dst] = pAabs[mx];
          if (useCAbs) cBabs[dst] = pBabs[mx];
          cQabs[dst] = pQabs[mx]; cRlin[dst] = pRlin[mx]; cL[dst] = l;
        }

        if (doPack) {
          const key = encodeR2Key(r);
          if (key !== 0) {
            if (r > maxPackedR) maxPackedR = r;
            const idx = baseIdx + dst, po = idx * 2, fo = idx * 6;
            probesU32[po] = l; probesU32[po + 1] = key;
            payload[fo] = ax; payload[fo + 1] = ay;
            payload[fo + 2] = bx; payload[fo + 3] = by;
            payload[fo + 4] = qx; payload[fo + 5] = qy;
          }
        }
      }

      let t;
      t = pAx; pAx = cAx; cAx = t; t = pAy; pAy = cAy; cAy = t;
      t = pBx; pBx = cBx; cBx = t; t = pBy; pBy = cBy; cBy = t;
      t = pQx; pQx = cQx; cQx = t; t = pQy; pQy = cQy; cQy = t;
      t = pR; pR = cR; cR = t; t = pAabs; pAabs = cAabs; cAabs = t;
      t = pBabs; pBabs = cBabs; cBabs = t; t = pQabs; pQabs = cQabs; cQabs = t;
      t = pRlin; pRlin = cRlin; cRlin = t; t = pL; pL = cL; cL = t;
      w = dstW;
    }

    if (hasRootPass && pL[0] !== 0) {
      rAx[blk] = pAx[0]; rAy[blk] = pAy[0]; rBx[blk] = pBx[0]; rBy[blk] = pBy[0];
      rQx[blk] = pQx[0]; rQy[blk] = pQy[0]; rR[blk] = pR[0]; rAabs[blk] = pAabs[0];
      if (useCAbs) rBabs[blk] = pBabs[0];
      rQabs[blk] = pQabs[0]; rRlin[blk] = pRlin[0]; rL[blk] = pL[0];
    }
  }

  if (hasRootPass) {
    maxPackedR = finishBQARoots(
      rSlab, numBlocks, M, L, minLevel, levelWidths, offsets,
      eps, cAbs, useCAbs, true, probesU32, payload, maxPackedR,
    );
  }

  writeHeaderBounds(outF32, outU32, maxPackedR);
  return {
    algo: 'BQA', stride: 8, payloadStride: 6,
    M, L, minLevel, offsets, entryCount, probesU32, payload, packed: outF32,
  };
}

/**
 * Return the packed SoA GPU storage buffer for a BLA or BQA table (zero-copy).
 */
export function packBLABuffer(table) {
  if (!table || !table.M || !table.packed) {
    const empty = new ArrayBuffer((HEADER_U32 + 8) * 4);
    return new Float32Array(empty);
  }
  return table.packed;
}

function ctz32(n) {
  n = n >>> 0;
  if (n === 0) return 32;
  let c = 0;
  while ((n & 1) === 0) { n >>>= 1; c++; }
  return c;
}

/**
 * Longest valid BLA or BQA skip starting at orbit index m with |z|² = z2.
 * Supports both linear (payloadStride 4, Qx = Qy = 0) and quadratic (payloadStride 6) tables.
 */
export function lookupBLA(table, m, z2) {
  if (!table || m < 0 || m >= table.M) return null;
  const minLevel = table.minLevel ?? 0;
  const probesU32 = table.probesU32;
  const payload = table.payload;
  if (!probesU32 || !payload || !table.offsets) return null;

  const isQuad = (table.payloadStride || (table.algo === 'BLA' ? 4 : 6)) === 6;
  const pStride = isQuad ? 6 : 4;
  const offsets = table.offsets;
  const entryCount = table.entryCount;
  const z2Key = encodeValKey(z2);
  let level = Math.min(table.L, ctz32(m));
  for (; level >= minLevel; level--) {
    const idx = offsets[level] + (m >> level);
    if (idx >= entryCount) continue;
    const po = idx * 2;
    const l = probesU32[po];
    if (l > 0) {
      const r2Key = probesU32[po + 1];
      if (z2Key < r2Key) {
        const fo = idx * pStride;
        return {
          Ax: payload[fo], Ay: payload[fo + 1],
          Bx: payload[fo + 2], By: payload[fo + 3],
          Qx: isQuad ? payload[fo + 4] : 0,
          Qy: isQuad ? payload[fo + 5] : 0,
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

// ============================================================================
// CPU Perturbation Iterator (PT + optional BLA / BQA + Zhuoran rebasing)
// ============================================================================

/**
 * CPU Perturbation + unified Zhuoran rebasing (+ optional linear BLA or quadratic BQA).
 *
 *   z_{n+1} = 2·Z_m·z_n + z_n² + c
 *   Rebase (checked at top of every iteration, after every jump or PT step):
 *     |Z_m + δ|² < |δ|² (or orbit exhausted m + 1 >= M)
 *       → δ ← Z_m + δ, reset to math m = 0 (Z_0 = 0),
 *       → execute 1 exact PT step at math m = 0 (δ ← δ² + c, n += 1) to reach math m = 1 (orbit[0] = Z_1).
 */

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
    // Zhuoran/mathr rebase (literature): |Z+δ|² < |δ|², or ref exhausted.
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
    if (bla && !rebased && blaSteps < (opts.maxBlaSteps ?? 1024)) {
      const z2bla = zx * zx + zy * zy;
      if (z2bla < 1e-2) {
        const b = lookupBLA(bla, m, z2bla);
        if (b) {
          // z <- A z + Q z^2 + B c
          const zzre = zx * zx - zy * zy;
          const zzim = 2 * zx * zy;
          const nx = b.Ax * zx - b.Ay * zy + b.Qx * zzre - b.Qy * zzim + b.Bx * c.x - b.By * c.y;
          const ny = b.Ax * zy + b.Ay * zx + b.Qx * zzim + b.Qy * zzre + b.Bx * c.y + b.By * c.x;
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
