/**
 * High-precision Mandelbrot reference orbit (BigDecimal / BigInt → float storage).
 *
 * orbit[0] = Z_1 = C (not Z_0 = 0).
 *   Z_0 = 0,  Z_{m+1} = Z_m^2 + C
 *
 * GPU packing is double-single vec4 per sample: (x_hi, y_hi, x_lo, y_lo).
 * Optional Dx/Dy (dZ/dC) only when opts.derivatives === true.
 *
 * Default path uses binary fixed-point BigInt (≈ digits·log2(10) bits, half-even)
 * — much faster for long orbits (L3/L4) without changing iteration count or BLA ε.
 */
import {
  BD0, BD1, BD2, C, add, sub, mul,
  rounding, toNumber, digitsForScale, bd,
} from './bd.js';

const LOG2_10 = Math.log2(10); // ≈ 3.321928

/** 10^n as BigInt (n ≥ 0). */
function pow10(n) {
  return 10n ** BigInt(n);
}

/**
 * Convert BigDecimal (or numeric) to decimal fixed-point bigint: value ≈ k / 10^digits.
 * Uses unscaledValue/scale when available; falls back to plain string parse.
 */
function toDecFixed(v, digits) {
  const x = bd(v);
  try {
    const u = x.unscaledValue();
    const s = x.scale();
    const mant = typeof u === 'bigint' ? u : BigInt(u.toString());
    const shift = digits - (s | 0);
    if (shift === 0) return mant;
    if (shift > 0) return mant * pow10(shift);
    const div = pow10(-shift);
    const q = mant / div;
    const r = mant % div;
    const ad = r < 0n ? -r : r;
    const half = div / 2n;
    if (ad > half) return r < 0n ? q - 1n : q + 1n;
    if (ad < half) return q;
    return (q & 1n) === 0n ? q : (r < 0n ? q - 1n : q + 1n);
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
 * @param {{ escapeR2?: number, digits?: number, scale?: any, derivatives?: boolean }} [opts]
 */
export function computeReference(Cx, Cy, maxIters, opts = {}) {
  const escapeR2 = opts.escapeR2 ?? 65536; // |Z| > 256
  const digits = opts.digits ?? digitsForScale(opts.scale ?? BD1);
  const wantDeriv = opts.derivatives === true;

  if (!wantDeriv) {
    return computeReferenceFixed(Cx, Cy, maxIters, digits, escapeR2);
  }
  return computeReferenceBD(Cx, Cy, maxIters, digits, escapeR2, true);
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
    Dx: null,
    Dy: null,
    M,
    C: C(bd(Cx), bd(Cy)),
    digits,
  };
}

/** BigDecimal orbit (derivatives or fallback). */
function computeReferenceBD(Cx, Cy, maxIters, digits, escapeR2, wantDeriv) {
  const r = rounding(digits);
  const Cref = C(bd(Cx), bd(Cy));
  const Cx0 = Cref.x;
  const Cy0 = Cref.y;
  let Zx = Cx0;
  let Zy = Cy0;
  let dx = wantDeriv ? BD1 : null;
  let dy = wantDeriv ? BD0 : null;

  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  const Dxa = wantDeriv ? new Float64Array(maxIters) : null;
  const Dya = wantDeriv ? new Float64Array(maxIters) : null;

  let M = maxIters;
  let nMax = maxIters;
  const POST_BAILOUT = 10;

  for (let i = 0; i < nMax; i++) {
    const zx = toNumber(Zx);
    const zy = toNumber(Zy);
    Zxa[i] = zx;
    Zya[i] = zy;
    if (wantDeriv) {
      Dxa[i] = toNumber(dx);
      Dya[i] = toNumber(dy);
    }
    M = i + 1;

    if (nMax === maxIters && zx * zx + zy * zy >= escapeR2) {
      nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
    }
    if (i + 1 >= nMax) break;

    if (wantDeriv) {
      const ndx = add(mul(BD2, sub(mul(Zx, dx, r), mul(Zy, dy, r), r), r), BD1, r);
      const ndy = mul(BD2, add(mul(Zx, dy, r), mul(Zy, dx, r), r), r);
      dx = ndx;
      dy = ndy;
    }

    const xx = Zx.multiply(Zx, r);
    const yy = Zy.multiply(Zy, r);
    const xy = Zx.multiply(Zy, r);
    const twoxy = xy.add(xy, r);
    Zx = xx.subtract(yy, r).add(Cx0, r);
    Zy = twoxy.add(Cy0, r);
  }

  return {
    Zx: Zxa.subarray(0, M),
    Zy: Zya.subarray(0, M),
    Dx: wantDeriv ? Dxa.subarray(0, M) : null,
    Dy: wantDeriv ? Dya.subarray(0, M) : null,
    M,
    C: Cref,
    digits,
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

/** @deprecated alias — prefer packOrbitArray */
export const packOrbitTexture = packOrbitArray;

/**
 * Reference-orbit / max-iter budget from view scale:
 *   mag ≈ 1/hx, L = log10(mag)
 *   iters ≈ minIters + (55000 - minIters) · L / 15
 * so scale ~1e-15 (L=15) → ~55k.
 *
 * Examples (min=2048): 1e0→2k, 1e5→20k, 1e10→37k, 1e15→55k.
 */
export function itersForScale(hx, opts = {}) {
  const minIters = opts.minIters ?? 2048;
  const maxIters = opts.maxIters ?? 10000000;
  const s = Math.abs(typeof hx === 'number' ? hx : toNumber(bd(hx)));
  if (!(s > 0) || !Number.isFinite(s)) return minIters;
  const mag = 1 / Math.max(s, 1e-300);
  const L = Math.log10(Math.max(mag, 1));
  const n = Math.ceil(minIters + (55000 - minIters) * (L / 15));
  return Math.max(minIters, Math.min(maxIters, n));
}
