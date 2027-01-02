/**
 * Power-of-2 Bivariate Skip Table layout & GPU planning for Mandelbrot Perturbation:
 *   - Linear BLA:    δ_{n+l} ≈ A·δ + B·Δc          (SoA: 2-u32 probe + 4-f32 payload = 24 B/entry)
 *   - Quadratic BQA: δ_{n+l} ≈ A·δ + B·Δc + Q·δ²   (SoA: 2-u32 probe + 6-f32 payload = 32 B/entry)
 *
 * Skip tables are constructed directly on the GPU (`skipbuild.wgsl.js`) from the
 * uploaded `vec4f` reference orbit buffer.
 *
 * Binary GPU buffer layout:
 *   Header  (68 u32):           [L, M, minLevel, entryCount, offsets[0..60], algo, max_r2_f32, max_r2_key]
 *   Probes  (entryCount × 2u):  [l_u32, r2_key_u32]
 *   Payload (entryCount × P):   BLA P=4 [Ax, Ay, Bx, By] | BQA P=6 [Ax, Ay, Bx, By, Qx, Qy]
 */

const HEADER_U32 = 4 + 64; // 68 u32 words (272 bytes, 16-byte aligned)

/** Algo tags encoded in header[65] so WebGPU routes each table to its dedicated shader. */
export const SKIP_ALGO_PT = 0;
export const SKIP_ALGO_BLA = 1;
export const SKIP_ALGO_BQA = 2;

/** Scratch f64 view for exact zero-alloc IEEE-754 exponent extraction. */
const _f64Buf = new ArrayBuffer(8);
const _f64View = new Float64Array(_f64Buf);
const _u32View = new Uint32Array(_f64Buf);
const _hiIdx = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1 ? 1 : 0;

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
 * Plan skip-table layout & parameters for GPU-side construction (`skipbuild.wgsl.js`).
 * Returns null for `'PT'` or `M < 1`.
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
 * Exact 16-byte-aligned GPU storage buffer size in bytes for a `vec4f` (16 B/step) reference orbit.
 */
export function orbitBufferBytes(M) {
  const n = Math.max(0, Math.floor(Number(M) || 0));
  return Math.max(16, n * 16);
}
