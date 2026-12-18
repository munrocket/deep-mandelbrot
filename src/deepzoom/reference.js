/**
 * High-precision Mandelbrot reference orbit (BigDecimal / BigInt → float storage).
 *
 * orbit[0] = Z_1 = C (not Z_0 = 0).
 *   Z_0 = 0,  Z_{m+1} = Z_m^2 + C
 *
 * GPU packing is double-single vec4 per sample: (x_hi, y_hi, x_lo, y_lo).
 *
 * Uses limb-aligned (64-bit multiple) binary fixed-point BigInt with the
 * 2-multiplication recurrence:
 *   Zx_next = ((Zx - Zy) * (Zx + Zy)) >> B + Cx
 *   Zy_next = 2 * ((Zx * Zy) >> B) + Cy
 * Extra guard bits (+32, rounded up to 64-bit limb) let plain arithmetic >> B
 * replace per-step round-half-even masking/negation with zero accuracy loss.
 */
import {
  BD1, C, digitsForScale, bd, negLog10Abs,
} from './bd.js';

const LOG2_10 = Math.log2(10); // ≈ 3.321928

/** 10^n as BigInt (n ≥ 0). */
function pow10(n) {
  return 10n ** BigInt(n);
}

/**
 * Limb-aligned working bit count (multiple of 64, ≥ 64) with ≥ 16 guard bits.
 * Multiple-of-64 shifts in V8 BigInt copy whole 64-bit limbs without intra-limb shifting.
 */
export function fixedBitsForDigits(digits) {
  const dig = Math.max(2, digits | 0);
  const raw = Math.ceil(dig * LOG2_10) + 16;
  return (raw + 63) & ~63;
}

/**
 * Convert BigDecimal (or numeric/string) directly to binary fixed-point:
 *   round(v * 2^bits)  (round-half-even).
 * Avoids binary → decimal → binary round-tripping when v is already a BigDecimal.
 */
export function toBinFixed(v, digits, bits) {
  const x = bd(v);
  if (typeof x.bigint === 'bigint' && typeof x.divex === 'number') {
    if (x.bigint === 0n) return 0n;
    const delta = bits - x.divex;
    if (delta === 0) return x.bigint;
    if (delta > 0) return x.bigint << BigInt(delta);
    const sh = BigInt(-delta);
    const neg = x.bigint < 0n;
    const mag = neg ? -x.bigint : x.bigint;
    let q = mag >> sh;
    const half = 1n << (sh - 1n);
    const r = mag & ((1n << sh) - 1n);
    if (r > half || (r === half && (q & 1n) !== 0n)) q += 1n;
    return neg ? -q : q;
  }
  return decToBinFixed(decStringToFixed(x.toString(), digits), digits, bits);
}

function decStringToFixed(str, digits) {
  str = String(str).trim().replace(/^\+/, '');
  let sign = 1n;
  if (str.startsWith('-')) {
    sign = -1n;
    str = str.slice(1);
  }
  let exp = 0;
  const em = str.match(/e([+-]?\d+)$/i);
  if (em) {
    exp = parseInt(em[1], 10);
    str = str.slice(0, em.index);
  }
  const parts = str.split('.');
  const ip = parts[0] || '0';
  let fp = parts[1] || '';
  let mant = BigInt(ip + fp || '0');
  let e = exp - fp.length;
  const pow = e + digits;
  if (pow >= 0) mant *= pow10(pow);
  else {
    const div = pow10(-pow);
    const q = mant / div;
    const r = mant % div;
    if (r * 2n > div) mant = q + 1n;
    else if (r * 2n < div) mant = q;
    else mant = (q & 1n) === 0n ? q : q + 1n;
  }
  return sign * mant;
}

/** Decimal fixed → binary fixed: round(k / 10^digits · 2^bits). */
function decToBinFixed(k, digits, bits) {
  const base = pow10(digits);
  const p = k << BigInt(bits);
  let q = p / base;
  const r = p % base;
  if (r < 0n) {
    const half = base >> 1n;
    if (r <= -half) q -= 1n;
    else if (r === -half && (q & 1n) !== 0n) q -= 1n;
  } else {
    const half = base >> 1n;
    if (r > half) q += 1n;
    else if (r === half && (q & 1n) !== 0n) q += 1n;
  }
  return q;
}

/** Bit length of a positive bigint. */
function bitLength(n) {
  let bits = 0;
  let x = n;
  while (x > 0xffffffffn) {
    x >>= 32n;
    bits += 32;
  }
  bits += 32 - Math.clz32(Number(x));
  return bits;
}

/**
 * Threshold below which orbit samples Z_m are packed in f32e tiny-Z format
 * inside orbit[i].zw (just above f32's 2^-126 normal floor, avoiding FTZ flush).
 */
const TINY_Z_EXP = -124;
const TINY_Z_ABS = 2 ** TINY_Z_EXP;
const TINY_Z_PREFILTER = 2 ** (TINY_Z_EXP + 1); // 2× guard for f64 rounding near threshold
const TINY_Z_MAX_NEG_EXP = 16383; // 14-bit unsigned magnitude → down to 2^-16383

/**
 * Encode a tiny non-zero complex sample (mx, my) * 2^e (with e <= -1, |mx|,|my| < 1)
 * as two guaranteed-normal f32 bit patterns (u0, u1):
 *   u0: [sign_x:1][64 + ((-e) & 127):8][|mx|_23:23]
 *   u1: [sign_y:1][64 + (((-e) >> 7) & 127):8][|my|_23:23]
 * Exponent bytes stay in [64, 191] so stored f32s are never 0, subnormal, Inf, or NaN.
 */
function encodeTinyZWords(negX, qx, negY, qy, e) {
  let ee = e;
  let rx = qx;
  let ry = qy;
  if (rx >= 0x800000 || ry >= 0x800000) {
    ee += 1;
    rx >>>= 1;
    ry >>>= 1;
  }
  const negE = Math.max(1, Math.min(TINY_Z_MAX_NEG_EXP, -ee));
  const exp0 = 64 + (negE & 127);
  const exp1 = 64 + ((negE >>> 7) & 127);
  const u0 = (((negX ? 1 : 0) << 31) | (exp0 << 23) | (rx & 0x7fffff)) >>> 0;
  const u1 = (((negY ? 1 : 0) << 31) | (exp1 << 23) | (ry & 0x7fffff)) >>> 0;
  return [u0, u1];
}

/** Extract tiny-Z words directly from BigInt fixed-point (scaled by 2^bits). */
function encodeTinyZBigInt(Zx, Zy, bits) {
  const negX = Zx < 0n;
  const negY = Zy < 0n;
  const ax = negX ? -Zx : Zx;
  const ay = negY ? -Zy : Zy;
  const blX = ax !== 0n ? bitLength(ax) : 0;
  const blY = ay !== 0n ? bitLength(ay) : 0;
  const bl = blX > blY ? blX : blY;
  if (bl === 0) return null;
  const e = bl - bits;
  if (e > TINY_Z_EXP) return null;
  const shift = bl - 23;
  let qx;
  let qy;
  if (shift > 0) {
    const sh = BigInt(shift);
    const round = 1n << BigInt(shift - 1);
    qx = Number((ax + round) >> sh);
    qy = Number((ay + round) >> sh);
  } else {
    const sh = BigInt(-shift);
    qx = Number(ax << sh);
    qy = Number(ay << sh);
  }
  return encodeTinyZWords(negX, qx, negY, qy, e);
}

/** Fallback tiny-Z encoder from f64 when ref.tinyZ is absent. */
function encodeTinyZFloat(zx, zy) {
  const ax = Math.abs(zx);
  const ay = Math.abs(zy);
  const m = ax > ay ? ax : ay;
  if (!(m > 0 && m < TINY_Z_ABS)) return null;
  const e = Math.floor(Math.log2(m)) + 1; // m ∈ [2^(e-1), 2^e)
  const scale = 2 ** (23 - e);
  const qx = Math.round(ax * scale);
  const qy = Math.round(ay * scale);
  return encodeTinyZWords(zx < 0, qx, zy < 0, qy, e);
}

const SCALE64 = 2 ** -64;
const FULL_F64_MIN_TOP = 4503599627370496; // 2^52

/**
 * Binary fixed → f64. `bits` is a multiple of 64 (≥ 64) and `drop64 = BigInt(bits - 64)`.
 * Fast path: single whole-limb right-shift with zero negation/comparison allocations
 * whenever |Z| ≥ 2^-12 (top ≥ 2^52) or bits === 64. Falls back to bitLength for tiny |Z|.
 */
export function binToNumber(k, bits, drop64) {
  if (k === 0n) return 0;
  if (drop64 === 0n) return Number(k) * SCALE64;
  const top = Number(k >> drop64);
  if (top >= FULL_F64_MIN_TOP || top <= -FULL_F64_MIN_TOP) {
    return top * SCALE64;
  }
  const neg = k < 0n;
  const mag = neg ? -k : k;
  const bl = bitLength(mag);
  const drop = bl > 53 ? bl - 53 : 0;
  const sig = drop > 0 ? mag >> BigInt(drop) : mag;
  const v = Number(sig) * (2 ** (drop - bits));
  return neg ? -v : v;
}

/**
 * Full-orbit escape lognu with the reference fixed-point step (no stored orbit).
 * Bailout |Z|² ≥ 256 and lognu = log(nu+1)·5, matching the CPU oracle / shader.
 *
 * @param {import('./bd.js').BigDecimal|string|number} Cx
 * @param {import('./bd.js').BigDecimal|string|number} Cy
 * @param {number} maxIters
 * @param {number} digits
 * @param {(n: number, limit: number) => void} [onProgress] called every 256 steps
 * @returns {{ escaped: boolean, n: number, lognu: number, capped: boolean }}
 */
export function mandelbrotLognu(Cx, Cy, maxIters, digits, onProgress) {
  const dig = Math.max(2, digits | 0);
  const bits = fixedBitsForDigits(dig);
  const B = BigInt(bits);
  const drop64 = BigInt(bits - 64);

  const Cx0 = toBinFixed(Cx, dig, bits);
  const Cy0 = toBinFixed(Cy, dig, bits);
  let Zx = 0n;
  let Zy = 0n;

  const limit = maxIters | 0;
  for (let n = 0; n < limit; n++) {
    if (onProgress && (n & 255) === 0) onProgress(n, limit);
    const zx = binToNumber(Zx, bits, drop64);
    const zy = binToNumber(Zy, bits, drop64);
    let zzN = zx * zx + zy * zy;
    if (zzN >= 256) {
      if (!(zzN === zzN) || !Number.isFinite(zzN)) zzN = 256 * 4;
      zzN = Math.min(zzN, 1e30);
      const nu = n - Math.log2(Math.log2(Math.max(zzN, 1.0001))) + 4;
      const lognu = Math.log(nu + 1) * 5;
      return { escaped: true, n, lognu, capped: false };
    }
    const nx = (((Zx - Zy) * (Zx + Zy)) >> B) + Cx0;
    const xy = (Zx * Zy) >> B;
    Zy = xy + xy + Cy0;
    Zx = nx;
  }
  return { escaped: false, n: limit, lognu: 0, capped: true };
}

/**
 * @param {import('./bd.js').BigDecimal|string|number} Cx
 * @param {import('./bd.js').BigDecimal|string|number} Cy
 * @param {number} maxIters
 * @param {{ escapeR2?: number, digits?: number, scale?: any }} [opts]
 */
export function computeReference(Cx, Cy, maxIters, opts = {}) {
  const escapeR2 = opts.escapeR2 ?? 65536; // |Z| > 256
  const digits = opts.digits ?? digitsForScale(opts.scale ?? BD1);
  return computeReferenceFixed(Cx, Cy, maxIters, digits, escapeR2);
}

/**
 * Continue a reference that hit its previous iteration cap (same C/digits).
 * No-op when the orbit is already long enough or the reference escaped early.
 *
 * @param {ReturnType<typeof computeReferenceFixed>} ref
 * @param {number} maxIters
 * @param {{ escapeR2?: number }} [opts]
 */
export function extendReference(ref, maxIters, opts = {}) {
  if (!ref || !ref._fp || !(maxIters > ref.M)) return ref;
  // Escaped early relative to the budget that produced this orbit — nothing to add.
  if (ref.M < (ref._fp.budget | 0)) return ref;
  return extendReferenceFixed(ref, maxIters, opts.escapeR2 ?? ref._fp.escapeR2);
}

/** Fast limb-aligned binary fixed-point BigInt orbit (2 muls/step, no derivatives). */
function computeReferenceFixed(Cx, Cy, maxIters, digits, escapeR2) {
  const bits = fixedBitsForDigits(digits);
  const B = BigInt(bits);
  const drop64 = BigInt(bits - 64);
  const checkTiny = bits > -TINY_Z_EXP;

  const Cx0 = toBinFixed(Cx, digits, bits);
  const Cy0 = toBinFixed(Cy, digits, bits);
  let Zx = Cx0;
  let Zy = Cy0;

  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  let tinyZ = null;

  let M = maxIters;
  let nMax = maxIters;
  const POST_BAILOUT = 10;

  for (let i = 0; i < nMax; i++) {
    const zx = binToNumber(Zx, bits, drop64);
    const zy = binToNumber(Zy, bits, drop64);
    Zxa[i] = zx;
    Zya[i] = zy;
    if (
      checkTiny
      && zx > -TINY_Z_PREFILTER && zx < TINY_Z_PREFILTER
      && zy > -TINY_Z_PREFILTER && zy < TINY_Z_PREFILTER
      && (Zx !== 0n || Zy !== 0n)
    ) {
      const words = encodeTinyZBigInt(Zx, Zy, bits);
      if (words) {
        if (!tinyZ) tinyZ = new Map();
        tinyZ.set(i, words);
      }
    }
    M = i + 1;

    if (nMax === maxIters && zx * zx + zy * zy >= escapeR2) {
      nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
    }
    if (i + 1 >= nMax) break;

    const nx = (((Zx - Zy) * (Zx + Zy)) >> B) + Cx0;
    const xy = (Zx * Zy) >> B;
    Zy = xy + xy + Cy0;
    Zx = nx;
  }

  const shrink = M * 2 < maxIters && maxIters > 32768;
  return {
    Zx: shrink ? Zxa.slice(0, M) : Zxa.subarray(0, M),
    Zy: shrink ? Zya.slice(0, M) : Zya.subarray(0, M),
    M,
    C: C(bd(Cx), bd(Cy)),
    digits,
    tinyZ,
    // Continuation state for extendReference (same C / digits / bits).
    _fp: {
      bits,
      Cx0,
      Cy0,
      Zx,
      Zy,
      escapeR2,
      budget: maxIters,
    },
  };
}

/** Append samples onto a cap-hit reference from its saved fixed-point state. */
function extendReferenceFixed(ref, maxIters, escapeR2) {
  const { bits, Cx0, Cy0 } = ref._fp;
  let Zx = ref._fp.Zx;
  let Zy = ref._fp.Zy;
  const B = BigInt(bits);
  const drop64 = BigInt(bits - 64);
  const checkTiny = bits > -TINY_Z_EXP;
  const POST_BAILOUT = 10;

  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  Zxa.set(ref.Zx);
  Zya.set(ref.Zy);
  let tinyZ = ref.tinyZ ? new Map(ref.tinyZ) : null;

  let M = ref.M;
  let nMax = maxIters;
  // Advance once past the last stored sample, then continue the usual loop.
  {
    const nx = (((Zx - Zy) * (Zx + Zy)) >> B) + Cx0;
    const xy = (Zx * Zy) >> B;
    Zy = xy + xy + Cy0;
    Zx = nx;
  }

  for (let i = M; i < nMax; i++) {
    const zx = binToNumber(Zx, bits, drop64);
    const zy = binToNumber(Zy, bits, drop64);
    Zxa[i] = zx;
    Zya[i] = zy;
    if (
      checkTiny
      && zx > -TINY_Z_PREFILTER && zx < TINY_Z_PREFILTER
      && zy > -TINY_Z_PREFILTER && zy < TINY_Z_PREFILTER
      && (Zx !== 0n || Zy !== 0n)
    ) {
      const words = encodeTinyZBigInt(Zx, Zy, bits);
      if (words) {
        if (!tinyZ) tinyZ = new Map();
        tinyZ.set(i, words);
      }
    }
    M = i + 1;

    if (nMax === maxIters && zx * zx + zy * zy >= escapeR2) {
      nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
    }
    if (i + 1 >= nMax) break;

    const nx = (((Zx - Zy) * (Zx + Zy)) >> B) + Cx0;
    const xy = (Zx * Zy) >> B;
    Zy = xy + xy + Cy0;
    Zx = nx;
  }

  const shrink = M * 2 < maxIters && maxIters > 32768;
  return {
    Zx: shrink ? Zxa.slice(0, M) : Zxa.subarray(0, M),
    Zy: shrink ? Zya.slice(0, M) : Zya.subarray(0, M),
    M,
    C: ref.C,
    digits: ref.digits,
    tinyZ,
    _fp: {
      bits,
      Cx0,
      Cy0,
      Zx,
      Zy,
      escapeR2,
      budget: maxIters,
    },
  };
}

/**
 * Pack orbit for GPU upload as double-single (1×vec4 per sample):
 *   orbit[i] = (x_hi, y_hi, x_lo, y_lo)  with Z ≈ hi + lo
 * orbit[0] = Z_1 = C.
 * Keeps ~48 bits through 2 Z w on the GPU (plain f32 hi+lo collapses).
 *
 * Tiny non-zero samples (0 < max(|Zx|,|Zy|) < 2^-124, which would flush to 0
 * in f32 below 2^-126) are encoded with hi = (0, 0) and lo = normal-f32-safe
 * packed (mx23, my23, exp14), decoded to f32e in the shader's slow path.
 */
export function packOrbitArray(ref, opts = {}) {
  const { Zx, Zy, M, tinyZ } = ref;
  const allowTinyZ = opts.tinyz !== false;
  const out = new Float32Array(M * 4);
  let hasTinyZ = false;

  if (!allowTinyZ) {
    for (let i = 0, o = 0; i < M; i++, o += 4) {
      const zx = Zx[i];
      const zy = Zy[i];
      const xh = Math.fround(zx);
      const yh = Math.fround(zy);
      out[o] = xh;
      out[o + 1] = yh;
      out[o + 2] = Math.fround(zx - xh);
      out[o + 3] = Math.fround(zy - yh);
    }
    out.hasTinyZ = false;
    return out;
  }

  const u32 = new Uint32Array(out.buffer);
  const hasTinyMap = !!(tinyZ && tinyZ.size > 0);
  for (let i = 0, o = 0; i < M; i++, o += 4) {
    const zx = Zx[i];
    const zy = Zy[i];
    if (zx > -TINY_Z_ABS && zx < TINY_Z_ABS && zy > -TINY_Z_ABS && zy < TINY_Z_ABS) {
      const tiny = hasTinyMap ? tinyZ.get(i) : null;
      if (tiny) {
        out[o] = 0;
        out[o + 1] = 0;
        u32[o + 2] = tiny[0];
        u32[o + 3] = tiny[1];
        hasTinyZ = true;
        continue;
      }
      if (zx !== 0 || zy !== 0) {
        const words = encodeTinyZFloat(zx, zy);
        if (words) {
          out[o] = 0;
          out[o + 1] = 0;
          u32[o + 2] = words[0];
          u32[o + 3] = words[1];
          hasTinyZ = true;
          continue;
        }
      }
    }
    const xh = Math.fround(zx);
    const yh = Math.fround(zy);
    out[o] = xh;
    out[o + 1] = yh;
    out[o + 2] = Math.fround(zx - xh);
    out[o + 3] = Math.fround(zy - yh);
  }
  out.hasTinyZ = hasTinyZ;
  return out;
}

/**
 * Soft max-iter floor from our half-width `hx` (BD-safe). Primary chooser is
 * autoIterations (DE hybrid / Munafo dwell); this is only a floor.
 *
 * Soft (pixel-aware, community ^1.25 shape):
 *   minIters + 1750 · max(0, −log10(ΔC) − L0)^1.25
 *   ΔC = 2|hx|/P, L0 = log10(P/4) so |hx|≈2 (home) stays near minIters;
 *   1750 ≈ (55000−2048)/(−log10(2·1e-15/1024) − log10(256))^1.25
 *   → hx~1e-15, P=1024 ≈ 55k (same deep anchor as before).
 * Antenna lower bound (Heiland-Allen iters): N > log₄(48/ΔC) with our pixel size
 *   ΔC = 2|hx|/P (not their Zoom). See README: Heiland-Allen iters, Munafo dwell.
 *
 * @param {*} hx half-view width (our scale)
 * @param {{ minIters?: number, maxIters?: number, pixels?: number }} [opts]
 */
export function itersForScale(hx, opts = {}) {
  const minIters = opts.minIters ?? 2048;
  const maxIters = opts.maxIters ?? 10000000;
  const P = Math.max(1, opts.pixels != null ? Number(opts.pixels) : 1024);
  const lg = negLog10Abs(hx);
  if (lg == null) return minIters;
  // −log10(ΔC) = −log10(2|hx|/P) = −log10|hx| + log10(P/2)
  const negLog10Dc = lg + Math.log10(P / 2);
  const L0 = Math.log10(P / 4);
  const deep = Math.max(0, negLog10Dc - L0);
  const soft = Math.ceil(minIters + 1750 * (deep ** 1.25));
  // log4(48/ΔC) = (log10(48) − log10(ΔC)) / log10(4)
  const antenna = Math.ceil((Math.log10(48) + negLog10Dc) / Math.log10(4));
  const n = Math.max(minIters, soft, antenna);
  return Math.max(minIters, Math.min(maxIters, n));
}
