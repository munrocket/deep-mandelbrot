/**
 * Power-of-2 Bivariate Skip Tables for Mandelbrot Perturbation:
 *   - Linear BLA (`buildBLA`):    δ_{n+l} ≈ A·δ + B·Δc          (6 words / 24 B per entry)
 *   - Quadratic BQA (`buildBQA`): δ_{n+l} ≈ A·δ + B·Δc + Q·δ²   (8 words / 32 B per entry)
 *
 * Orbit layout is Z_1..Z_M at indices 0..M-1 (math index m = 1..M; Z_0 = 0 is implicit
 * and always handled by 1 exact PT step after rebasing). Alignment at level k is
 * `m ≡ 0 (mod 2^k)`.
 *
 * Shared 68-u32 header layout (single zero-copy ArrayBuffer uploaded directly to GPU):
 *   header[0]      = L (max tree level)
 *   header[1]      = M (orbit length)
 *   header[2]      = minLevel (typically 1; level-0 1-step skips omitted)
 *   header[3]      = entryCount
 *   header[4..64]  = offsets[0..L] (L <= 24)
 *   header[65]     = algo tag: 0 = PT (none), 1 = BLA (6-word), 2 = BQA (8-word)
 *   header[66]     = maxPackedR² as f32 (fast GPU early-out before dkey)
 *   header[67]     = maxPackedR² as monotonic u32 r2_key (exact GPU early-out)
 *
 * r2_key_u32 = ((e2 + 32768) << 16) | mant16 encodes r² = m · 2^e2 (m ∈ [1, 2))
 * conservatively rounded downward into a monotonic unsigned 32-bit integer covering
 * 2^-32767 .. 2^32766 — identical across f32, f32eh, and f32ei GPU arithmetic.
 */

const HEADER_U32 = 4 + 64; // 68 u32 words (272 bytes, 16-byte aligned)

/** Algo tags encoded in header[65] so WebGPU routes each table to its dedicated shader. */
export const SKIP_ALGO_PT = 0;
export const SKIP_ALGO_BLA = 1;
export const SKIP_ALGO_BQA = 2;

/** Reused ping-pong scratch slab across builds (grows with max needed bytes). */
let _slab = null;
let _slabBytes = 0;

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

function ensureSlab(bytes) {
  if (!_slab || _slabBytes < bytes) {
    _slabBytes = bytes;
    _slab = new ArrayBuffer(bytes);
  }
  return _slab;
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

/**
 * Build a Linear BLA skip table (`δ_{n+l} ≈ A·δ + B·Δc`, 6 words / 24 B per entry).
 * Leanest choice for ultra-deep scales (`<= 1e-150`) where quadratic `Q` terms
 * saturate `f32` at upper tree levels.
 */
export function buildBLA(ref, opts = {}) {
  const eps = opts.eps ?? Math.pow(2, -24);
  const cAbs = opts.cAbs ?? 0;
  const M = ref.M;
  if (M < 1) {
    const emptyBuf = new ArrayBuffer((HEADER_U32 + 6) * 4);
    return {
      algo: 'BLA', stride: 6,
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

  // Single output allocation: 68-u32 header + 6-word (24 B) linear AoS entries.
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
  outU32[65] = SKIP_ALGO_BLA;
  const entries = new Float32Array(outBuf, HEADER_U32 * 4, entryCount * 6);
  const entriesU32 = new Uint32Array(outBuf, HEADER_U32 * 4, entryCount * 6);

  // 7×f64 channels (Ax, Ay, Bx, By, R, Aabs, Babs) + u32 L-skip.
  // c only needs ceil(M/2) slots; after level-1 swap p shrinks to ceil(M/2).
  const halfM = (M + 1) >> 1;
  const channels = 7;
  const need = (M + halfM) * channels * 8 + (M + halfM) * 4;
  const slab = ensureSlab(need);
  const pF64Off = 0;
  const cF64Off = M * channels * 8;
  const u32Off = cF64Off + halfM * channels * 8;
  const pF64 = new Float64Array(slab, pF64Off, M * channels);
  const cF64 = new Float64Array(slab, cF64Off, halfM * channels);
  const pLAll = new Uint32Array(slab, u32Off, M);
  const cLAll = new Uint32Array(slab, u32Off + M * 4, halfM);
  pLAll.fill(0);

  let pAx = pF64.subarray(0, M);
  let pAy = pF64.subarray(M, M * 2);
  let pBx = pF64.subarray(M * 2, M * 3);
  let pBy = pF64.subarray(M * 3, M * 4);
  let pR = pF64.subarray(M * 4, M * 5);
  let pAabs = pF64.subarray(M * 5, M * 6);
  let pBabs = pF64.subarray(M * 6, M * 7);

  let cAx = cF64.subarray(0, halfM);
  let cAy = cF64.subarray(halfM, halfM * 2);
  let cBx = cF64.subarray(halfM * 2, halfM * 3);
  let cBy = cF64.subarray(halfM * 3, halfM * 4);
  let cR = cF64.subarray(halfM * 4, halfM * 5);
  let cAabs = cF64.subarray(halfM * 5, halfM * 6);
  let cBabs = cF64.subarray(halfM * 6, halfM * 7);

  let pL = pLAll;
  let cL = cLAll;

  const Zx = ref.Zx;
  const Zy = ref.Zy;
  const pack0 = minLevel === 0;
  const base0 = pack0 ? offsets[0] : 0;
  const useCAbs = cAbs > 0;
  const pruneSingle = minLevel >= 1;
  const f64Tmp = _f64View;
  const u32Tmp = _u32View;
  const hiIdx = _hiIdx;
  let maxPackedR = 0;

  // Level 0: linear 1-step δ_{n+1} ≈ 2Z·δ + Δc, valid when |δ²| < ε·|2Z·δ| → |δ| < ε·|A|.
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
        if (R > maxPackedR) maxPackedR = R;
        const o = (base0 + i) * 6;
        entries[o] = ax;
        entries[o + 1] = ay;
        entries[o + 2] = 1;
        entries[o + 3] = 0;
        entriesU32[o + 4] = 1;
        entriesU32[o + 5] = eb >= 65535
          ? -2
          : ((eb << 16) | (((sq * (big ? INV_POW2_25 : INV_POW2_24)) | 0) & 0xffff));
      }
    }
  }

  let w = M;
  // Composition y ∘ x:
  //   A_z = A_y · A_x,  B_z = A_y · B_x + B_y
  //   R_z = max(0, min(R_x, (R_y - |B_x|·|c|) / |A_x|))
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
      // Compose y ∘ x only when x spans the full left half (reaches y's start index).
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
          const rFromY = (useCAbs ? (Ry - pBabs[mx] * cAbs) : Ry) / xA;
          if (rFromY < r) r = rFromY;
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
        // Unmerged l <= 1 nodes can never merge higher and skip only 1 step.
        if (pruneSingle && lx <= 1) continue;
        ax = pAx[mx]; ay = pAy[mx]; bx = pBx[mx]; by = pBy[mx];
        r = pR[mx]; l = lx;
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
          if (r > maxPackedR) maxPackedR = r;
          const o = (baseIdx + dst) * 6;
          entries[o] = ax;
          entries[o + 1] = ay;
          entries[o + 2] = bx;
          entries[o + 3] = by;
          entriesU32[o + 4] = l;
          // Signed 32-bit store avoids V8 >>> 0 HeapNumber boxing.
          entriesU32[o + 5] = eb >= 65535
            ? -2
            : ((eb << 16) | (((sq * (big ? INV_POW2_25 : INV_POW2_24)) | 0) & 0xffff));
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

  writeHeaderBounds(outF32, outU32, maxPackedR);
  return {
    algo: 'BLA', stride: 6,
    M, L, minLevel, offsets, entryCount, entries, entriesU32, packed: outF32,
  };
}

/**
 * Build a Quadratic BQA skip table (`δ_{n+l} ≈ A·δ + B·Δc + Q·δ²`, 8 words / 32 B per entry).
 * Widens validity radii by ~1000–2300× over linear BLA at `ε = 2^-24`, dramatically
 * accelerating mid-deep views and high-iteration minibrots.
 *
 * Composition y ∘ x:
 *   A_z = A_y · A_x
 *   B_z = A_y · B_x + B_y
 *   Q_z = A_y · Q_x + Q_y · A_x²
 *
 * Validity radius R_z enforces:
 *   1. |Q_x · δ²| ≤ 0.125 · |A_x · δ|            (keeps |δ_mid| ≤ 1.125 · |A_x| · |δ|)
 *   2. |δ_mid| + |B_x|·|c| ≤ R_y                 (input to y stays inside R_y)
 *   3. Cubic truncation |2 · Q_y · A_x · Q_x · δ³| ≤ ε · |A_y · A_x · δ|
 *   4. Smooth fallback to linear (Q_z = 0) if |Q_z| exceeds BQA_MAX_Q on ultra-deep skips.
 */
export function buildBQA(ref, opts = {}) {
  const eps = opts.eps ?? Math.pow(2, -24);
  const cAbs = opts.cAbs ?? 0;
  const M = ref.M;
  if (M < 1) {
    const emptyBuf = new ArrayBuffer((HEADER_U32 + 8) * 4);
    return {
      algo: 'BQA', stride: 8,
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

  // Single output allocation: 68-u32 header + 8-word (32 B) AoS entries (1 GPU cache line).
  const totalWords = HEADER_U32 + entryCount * 8;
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
  outU32[65] = SKIP_ALGO_BQA;
  const entries = new Float32Array(outBuf, HEADER_U32 * 4, entryCount * 8);
  const entriesU32 = new Uint32Array(outBuf, HEADER_U32 * 4, entryCount * 8);

  // 10×f64 channels (Ax, Ay, Bx, By, Qx, Qy, R, Aabs, Babs, Qabs) + u32 L-skip.
  const halfM = (M + 1) >> 1;
  const channels = 10;
  const need = (M + halfM) * channels * 8 + (M + halfM) * 4;
  const slab = ensureSlab(need);
  const pF64Off = 0;
  const cF64Off = M * channels * 8;
  const u32Off = cF64Off + halfM * channels * 8;
  const pF64 = new Float64Array(slab, pF64Off, M * channels);
  const cF64 = new Float64Array(slab, cF64Off, halfM * channels);
  const pLAll = new Uint32Array(slab, u32Off, M);
  const cLAll = new Uint32Array(slab, u32Off + M * 4, halfM);
  pLAll.fill(0);

  let pAx = pF64.subarray(0, M);
  let pAy = pF64.subarray(M, M * 2);
  let pBx = pF64.subarray(M * 2, M * 3);
  let pBy = pF64.subarray(M * 3, M * 4);
  let pQx = pF64.subarray(M * 4, M * 5);
  let pQy = pF64.subarray(M * 5, M * 6);
  let pR = pF64.subarray(M * 6, M * 7);
  let pAabs = pF64.subarray(M * 7, M * 8);
  let pBabs = pF64.subarray(M * 8, M * 9);
  let pQabs = pF64.subarray(M * 9, M * 10);

  let cAx = cF64.subarray(0, halfM);
  let cAy = cF64.subarray(halfM, halfM * 2);
  let cBx = cF64.subarray(halfM * 2, halfM * 3);
  let cBy = cF64.subarray(halfM * 3, halfM * 4);
  let cQx = cF64.subarray(halfM * 4, halfM * 5);
  let cQy = cF64.subarray(halfM * 5, halfM * 6);
  let cR = cF64.subarray(halfM * 6, halfM * 7);
  let cAabs = cF64.subarray(halfM * 7, halfM * 8);
  let cBabs = cF64.subarray(halfM * 8, halfM * 9);
  let cQabs = cF64.subarray(halfM * 9, halfM * 10);

  let pL = pLAll;
  let cL = cLAll;

  const Zx = ref.Zx;
  const Zy = ref.Zy;
  const pack0 = minLevel === 0;
  const base0 = pack0 ? offsets[0] : 0;
  const useCAbs = cAbs > 0;
  const pruneSingle = minLevel >= 1;
  const f64Tmp = _f64View;
  const u32Tmp = _u32View;
  const hiIdx = _hiIdx;
  let maxPackedR = 0;

  // Level 0: exact 1-step quadratic δ_{n+1} = 2Z·δ + 1·Δc + 1·δ².
  // No rebase inside step requires |δ| < 0.25·|Z| = 0.125·|A|.
  for (let i = 0; i < M; i++) {
    const ax = 2 * Zx[i];
    const ay = 2 * Zy[i];
    const a2 = ax * ax + ay * ay;
    if (!(a2 > 1e-60)) continue;
    const Aabs = Math.sqrt(a2);
    const R = useCAbs ? 0.125 * Aabs - cAbs / Aabs : 0.125 * Aabs;
    if (!(R > 0)) continue;
    pAx[i] = ax;
    pAy[i] = ay;
    pBx[i] = 1;
    pBy[i] = 0;
    pQx[i] = 1;
    pQy[i] = 0;
    pR[i] = R;
    pAabs[i] = Aabs;
    pBabs[i] = 1;
    pQabs[i] = 1;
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
        if (R > maxPackedR) maxPackedR = R;
        const o = (base0 + i) * 8;
        entries[o] = ax;
        entries[o + 1] = ay;
        entries[o + 2] = 1;
        entries[o + 3] = 0;
        entries[o + 4] = 1;
        entries[o + 5] = 0;
        entriesU32[o + 6] = 1;
        entriesU32[o + 7] = eb >= 65535
          ? -2
          : ((eb << 16) | (((sq * (big ? INV_POW2_25 : INV_POW2_24)) | 0) & 0xffff));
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
      let ax, ay, bx, by, qx, qy, r, l;
      // Compose y ∘ x only when x spans the full left half (reaches y's start index).
      if (lx === span && my < w && pL[my] !== 0 && (my << shift) + 1 < M) {
        const xAx = pAx[mx], xAy = pAy[mx], xBx = pBx[mx], xBy = pBy[mx], Rx = pR[mx];
        const yAx = pAx[my], yAy = pAy[my], yBx = pBx[my], yBy = pBy[my], Ry = pR[my];
        const xA = pAabs[mx], yA = pAabs[my], xB = pBabs[mx];
        const xQx = pQx[mx], xQy = pQy[mx], yQx = pQx[my], yQy = pQy[my];
        const xQ = pQabs[mx], yQ = pQabs[my];

        ax = yAx * xAx - yAy * xAy;
        ay = yAx * xAy + yAy * xAx;
        bx = yAx * xBx - yAy * xBy + yBx;
        by = yAx * xBy + yAy * xBx + yBy;
        if (!(Math.abs(ax) <= BLA_MAX_AB && Math.abs(ay) <= BLA_MAX_AB
          && Math.abs(bx) <= BLA_MAX_AB && Math.abs(by) <= BLA_MAX_AB)) {
          continue;
        }

        const Aabs = xA * yA;
        const Babs = useCAbs ? Math.sqrt(bx * bx + by * by) : 0;

        // Quadratic term: Q_z = A_y · Q_x + Q_y · A_x²
        const ax2x = xAx * xAx - xAy * xAy;
        const ax2y = 2 * xAx * xAy;
        qx = yAx * xQx - yAy * xQy + (yQx * ax2x - yQy * ax2y);
        qy = yAx * xQy + yAy * xQx + (yQx * ax2y + yQy * ax2x);

        const quadCrossOk = !useCAbs || (2 * yQ * xB * cAbs <= eps * yA && yQ * xB * xB * cAbs <= eps * Babs);
        const quadOk = Math.abs(qx) <= BQA_MAX_Q && Math.abs(qy) <= BQA_MAX_Q && quadCrossOk;
        let Qabs;

        if (quadOk) {
          r = Rx;
          if (xQ > 0) {
            const rSub = 0.125 * xA / xQ;
            if (rSub < r) r = rSub;
          }
          if (xA > 0) {
            const rFromY = (useCAbs ? (Ry - xB * cAbs) : Ry) / (1.125 * xA);
            if (rFromY < r) r = rFromY;
          }
          if (yQ > 0 && xQ > 0) {
            const rCub = Math.sqrt((eps * yA) / (2 * yQ * xQ));
            if (rCub < r) r = rCub;
          }
          Qabs = Math.sqrt(qx * qx + qy * qy);
          // Guarantee Q·δ² < ε·|A·δ| when s underflows f32 (|δ| < 1.24e-32, Q term skipped on GPU).
          if (Qabs > 0 && (r < 1e-30 || Qabs > 1e24 * Aabs)) {
            const rLin = eps * Aabs / Qabs;
            if (rLin < r) r = rLin;
          }
        } else {
          // Smooth linear fallback (Q = 0) when |Q| > 1e14 at huge skips on ultra-deep zooms.
          qx = 0;
          qy = 0;
          Qabs = 0;
          if (!useCAbs || yQ * xB * cAbs <= eps * yA) {
            r = Rx;
            if (xQ > 0) {
              const rX = eps * xA / xQ;
              if (rX < r) r = rX;
            }
            if (xA > 0) {
              const rFromY = (useCAbs ? (Ry - xB * cAbs) : Ry) / xA;
              if (rFromY < r) r = rFromY;
              if (yQ > 0) {
                const rY = eps * yA / (yQ * xA);
                if (rY < r) r = rY;
              }
            }
          } else {
            r = 0;
          }
        }

        if (!(r > 0)) continue;

        l = lx + pL[my];
        cAx[dst] = ax;
        cAy[dst] = ay;
        cBx[dst] = bx;
        cBy[dst] = by;
        cQx[dst] = qx;
        cQy[dst] = qy;
        cR[dst] = r;
        cAabs[dst] = Aabs;
        if (useCAbs) cBabs[dst] = Babs;
        cQabs[dst] = Qabs;
        cL[dst] = l;
      } else {
        if (pruneSingle && lx <= 1) continue;
        ax = pAx[mx]; ay = pAy[mx]; bx = pBx[mx]; by = pBy[mx];
        qx = pQx[mx]; qy = pQy[mx]; r = pR[mx]; l = lx;
        cAx[dst] = ax;
        cAy[dst] = ay;
        cBx[dst] = bx;
        cBy[dst] = by;
        cQx[dst] = qx;
        cQy[dst] = qy;
        cR[dst] = r;
        cAabs[dst] = pAabs[mx];
        if (useCAbs) cBabs[dst] = pBabs[mx];
        cQabs[dst] = pQabs[mx];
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
          if (r > maxPackedR) maxPackedR = r;
          const o = (baseIdx + dst) * 8;
          entries[o] = ax;
          entries[o + 1] = ay;
          entries[o + 2] = bx;
          entries[o + 3] = by;
          entries[o + 4] = qx;
          entries[o + 5] = qy;
          entriesU32[o + 6] = l;
          entriesU32[o + 7] = eb >= 65535
            ? -2
            : ((eb << 16) | (((sq * (big ? INV_POW2_25 : INV_POW2_24)) | 0) & 0xffff));
        }
      }
    }

    let t;
    t = pAx; pAx = cAx; cAx = t;
    t = pAy; pAy = cAy; cAy = t;
    t = pBx; pBx = cBx; cBx = t;
    t = pBy; pBy = cBy; cBy = t;
    t = pQx; pQx = cQx; cQx = t;
    t = pQy; pQy = cQy; cQy = t;
    t = pR; pR = cR; cR = t;
    t = pAabs; pAabs = cAabs; cAabs = t;
    t = pBabs; pBabs = cBabs; cBabs = t;
    t = pQabs; pQabs = cQabs; cQabs = t;
    t = pL; pL = cL; cL = t;
    w = dstW;
  }

  writeHeaderBounds(outF32, outU32, maxPackedR);
  return {
    algo: 'BQA', stride: 8,
    M, L, minLevel, offsets, entryCount, entries, entriesU32, packed: outF32,
  };
}

/**
 * Return the packed GPU storage buffer for a BLA or BQA table (zero-copy).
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
 * Supports both linear (stride 6, Qx = Qy = 0) and quadratic (stride 8) tables.
 */
export function lookupBLA(table, m, z2) {
  if (!table || m < 0 || m >= table.M) return null;
  const minLevel = table.minLevel ?? 0;
  const entries = table.entries;
  const entriesU32 = table.entriesU32;
  if (!entries || !entriesU32 || !table.offsets) return null;

  const stride = table.stride || (table.algo === 'BLA' ? 6 : 8);
  const isQuad = stride === 8;
  const offsets = table.offsets;
  const entryCount = table.entryCount;
  const z2Key = encodeValKey(z2);
  let level = Math.min(table.L, ctz32(m));
  for (; level >= minLevel; level--) {
    const idx = offsets[level] + (m >> level);
    if (idx >= entryCount) continue;
    const o = idx * stride;
    const l = entriesU32[o + (isQuad ? 6 : 4)];
    if (l > 0) {
      const r2Key = entriesU32[o + (isQuad ? 7 : 5)];
      if (z2Key < r2Key) {
        return {
          Ax: entries[o], Ay: entries[o + 1],
          Bx: entries[o + 2], By: entries[o + 3],
          Qx: isQuad ? entries[o + 4] : 0,
          Qy: isQuad ? entries[o + 5] : 0,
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
