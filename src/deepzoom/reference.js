/**
 * High-precision Mandelbrot reference orbit (BigDecimal / BigInt → float storage).
 *
 * orbit[0] = Z_1 = C (not Z_0 = 0).
 *   Z_0 = 0,  Z_{m+1} = Z_m^2 + C
 *
 * GPU packing is double-single vec4 per sample: (x_hi, y_hi, x_lo, y_lo).
 *
 * Uses binary fixed-point BigInt (≈ digits·log2(10) bits, half-even)
 * — much faster for long orbits (L3/L4) without changing iteration count or BLA ε.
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
 * Convert BigDecimal (or numeric) to decimal fixed-point bigint: value ≈ k / 10^digits.
 * Binary values use bigint · 2^(-divex); falls back to plain string parse.
 */
function toDecFixed(v, digits) {
  const x = bd(v);
  try {
    if (typeof x.bigint === 'bigint') {
      const scale = pow10(digits);
      let num = x.bigint * scale;
      if (x.divex < 0) return num << BigInt(-x.divex);
      if (x.divex === 0) return num;
      const den = 1n << BigInt(x.divex);
      let q = num / den;
      let r = num % den;
      if (r === 0n) return q;
      const neg = num < 0n;
      const ad = neg ? -r : r;
      const half = den / 2n;
      if (ad > half) return neg ? q - 1n : q + 1n;
      if (ad < half) return q;
      return (q & 1n) === 0n ? q : (neg ? q - 1n : q + 1n);
    }
  } catch {
    /* fall through */
  }
  return decStringToFixed(x.toString(), digits);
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
    const half = div / 2n;
    if (r * 2n > div) mant = q + 1n;
    else if (r * 2n < div) mant = q;
    else mant = (q & 1n) === 0n ? q : q + 1n;
  }
  return sign * mant;
}

/** Decimal fixed → binary fixed: round(k / 10^digits · 2^bits). */
function decToBinFixed(k, digits, bits) {
  const ONE = 1n << BigInt(bits);
  const base = pow10(digits);
  const p = k * ONE;
  let q = p / base;
  let r = p % base;
  if (r < 0n) {
    const half = base / 2n;
    if (r <= -half) q -= 1n;
    else if (r === -half && (q & 1n) !== 0n) q -= 1n;
  } else {
    const half = base / 2n;
    if (r > half) q += 1n;
    else if (r === half && (q & 1n) !== 0n) q += 1n;
  }
  return q;
}

/** (a·b) >> bits with round-half-even (magnitude-symmetric). */
function mulBin(a, b, bits, half, mask) {
  const p = a * b;
  const neg = p < 0n;
  const ap = neg ? -p : p;
  let q = ap >> bits;
  const r = ap & mask;
  if (r > half) q += 1n;
  else if (r === half && (q & 1n) !== 0n) q += 1n;
  return neg ? -q : q;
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
 * Binary fixed → f64. Keep ~53 significant bits (magnitude-adaptive) so
 * tiny components (e.g. Cy ~ 1e-26 at deep zoom) are not truncated to 0.
 * Fast path when |k| ≥ 2^(bits-40) (|Z| ≳ 2^-40): fixed shift, no bitLength.
 */
function binToNumber(k, bits, fastDrop, fastScale, fastMin) {
  if (k === 0n) return 0;
  const neg = k < 0n;
  const mag = neg ? -k : k;
  if (mag >= fastMin) {
    const v = Number(fastDrop === 0n ? mag : mag >> fastDrop) * fastScale;
    return neg ? -v : v;
  }
  const bl = bitLength(mag);
  const drop = bl > 53 ? bl - 53 : 0;
  const sig = drop > 0 ? mag >> BigInt(drop) : mag;
  const v = Number(sig) * 2 ** (drop - bits);
  return neg ? -v : v;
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

/** Fast binary fixed-point BigInt orbit (no derivatives). */
function computeReferenceFixed(Cx, Cy, maxIters, digits, escapeR2) {
  // Same significant precision as decimal digits, plus a few guard bits.
  const bits = Math.ceil(digits * LOG2_10) + 8;
  const B = BigInt(bits);
  const half = 1n << (B - 1n);
  const mask = (1n << B) - 1n;
  // Fast |Z|≳2^-40 path: fixed right-shift (skips bitLength).
  const fastDrop = bits > 53 ? BigInt(bits - 53) : 0n;
  const fastScale = bits > 53 ? 2 ** -53 : 2 ** -bits;
  const fastMin = 1n << BigInt(Math.max(0, bits - 40));

  const Cx0 = decToBinFixed(toDecFixed(Cx, digits), digits, bits);
  const Cy0 = decToBinFixed(toDecFixed(Cy, digits), digits, bits);
  let Zx = Cx0;
  let Zy = Cy0;

  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);

  let M = maxIters;
  let nMax = maxIters;
  const POST_BAILOUT = 10;

  for (let i = 0; i < nMax; i++) {
    const zx = binToNumber(Zx, bits, fastDrop, fastScale, fastMin);
    const zy = binToNumber(Zy, bits, fastDrop, fastScale, fastMin);
    Zxa[i] = zx;
    Zya[i] = zy;
    M = i + 1;

    if (nMax === maxIters && zx * zx + zy * zy >= escapeR2) {
      nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
    }
    if (i + 1 >= nMax) break;

    const xx = mulBin(Zx, Zx, B, half, mask);
    const yy = mulBin(Zy, Zy, B, half, mask);
    const xy = mulBin(Zx, Zy, B, half, mask);
    Zx = xx - yy + Cx0;
    Zy = xy + xy + Cy0;
  }

  return {
    Zx: Zxa.subarray(0, M),
    Zy: Zya.subarray(0, M),
    M,
    C: C(bd(Cx), bd(Cy)),
    digits,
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
  const half = 1n << (B - 1n);
  const mask = (1n << B) - 1n;
  const fastDrop = bits > 53 ? BigInt(bits - 53) : 0n;
  const fastScale = bits > 53 ? 2 ** -53 : 2 ** -bits;
  const fastMin = 1n << BigInt(Math.max(0, bits - 40));
  const POST_BAILOUT = 10;

  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  Zxa.set(ref.Zx);
  Zya.set(ref.Zy);

  let M = ref.M;
  let nMax = maxIters;
  // Advance once past the last stored sample, then continue the usual loop.
  {
    const xx = mulBin(Zx, Zx, B, half, mask);
    const yy = mulBin(Zy, Zy, B, half, mask);
    const xy = mulBin(Zx, Zy, B, half, mask);
    Zx = xx - yy + Cx0;
    Zy = xy + xy + Cy0;
  }

  for (let i = M; i < nMax; i++) {
    const zx = binToNumber(Zx, bits, fastDrop, fastScale, fastMin);
    const zy = binToNumber(Zy, bits, fastDrop, fastScale, fastMin);
    Zxa[i] = zx;
    Zya[i] = zy;
    M = i + 1;

    if (nMax === maxIters && zx * zx + zy * zy >= escapeR2) {
      nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
    }
    if (i + 1 >= nMax) break;

    const xx = mulBin(Zx, Zx, B, half, mask);
    const yy = mulBin(Zy, Zy, B, half, mask);
    const xy = mulBin(Zx, Zy, B, half, mask);
    Zx = xx - yy + Cx0;
    Zy = xy + xy + Cy0;
  }

  return {
    Zx: Zxa.subarray(0, M),
    Zy: Zya.subarray(0, M),
    M,
    C: ref.C,
    digits: ref.digits,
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
 */
export function packOrbitArray(ref) {
  const { Zx, Zy, M } = ref;
  const out = new Float32Array(M * 4);
  for (let i = 0; i < M; i++) {
    const o = i * 4;
    const xh = Math.fround(Zx[i]);
    const yh = Math.fround(Zy[i]);
    out[o] = xh;
    out[o + 1] = yh;
    out[o + 2] = Math.fround(Zx[i] - xh);
    out[o + 3] = Math.fround(Zy[i] - yh);
  }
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
