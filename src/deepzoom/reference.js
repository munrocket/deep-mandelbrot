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
  Double, Triple, Quad, FixedPoint, DD_MAX_DIGITS, TD_MAX_DIGITS, QD_MAX_DIGITS, backendTierFor,
  ONE, C, digitsForScale, bd, negLog10Abs, toNumber,
} from './float.js';

export { DD_MAX_DIGITS, TD_MAX_DIGITS, QD_MAX_DIGITS };

/** Convert FixedPoint / number / string into an exact 106-bit double.js Double. */
function bdToDouble(v) {
  if (typeof v === 'number') return Double.fromNumber(v);
  return Double.fromFixedPoint(bd(v));
}

/** Convert a 106-bit double.js Double back into an exact FixedPoint without string round-trips. */
function doubleToBd(d) {
  return FixedPoint.fromDouble(d);
}

/** Convert FixedPoint / number / string into an exact 159-bit double.js Triple. */
function bdToTriple(v) {
  if (typeof v === 'number') return Triple.fromNumber(v);
  return Triple.fromFixedPoint(bd(v));
}

/** Convert a 159-bit double.js Triple back into an exact FixedPoint without string round-trips. */
function tripleToBd(t) {
  return FixedPoint.fromTriple(t);
}

/** Convert FixedPoint / number / string into an exact 212-bit double.js Quad. */
function bdToQuad(v) {
  if (typeof v === 'number') return Quad.fromNumber(v);
  return Quad.fromFixedPoint(bd(v));
}

/** Convert a 212-bit double.js Quad back into an exact FixedPoint without string round-trips. */
function quadToBd(q) {
  return FixedPoint.fromQuad(q);
}

/**
 * One Mandelbrot step z <- z^2 + c in-place via fused zero-allocation Double.csqrAdd.
 * Uses 2 Veltkamp splits instead of 4 and zero intermediate object allocations.
 */
function ddMandelStep(zx, zy, cx, cy) {
  const xh = zx.hi, yh = zy.hi;
  // Past |z| > 1e100 the orbit has already escaped (bailout is |z| > 256); avoid
  // Dekker Veltkamp splitter overflow (2^27 * 1e300 = Infinity).
  if (xh > 1e100 || xh < -1e100 || yh > 1e100 || yh < -1e100) {
    zx.set(xh * xh - yh * yh + cx.hi, 0);
    zy.set(2 * xh * yh + cy.hi, 0);
    return;
  }
  Double.csqrAdd(zx, zy, cx, cy);
}

/**
 * One Mandelbrot step z <- z^2 + c in-place via fused zero-allocation 159-bit Triple.csqrAdd.
 */
function tdMandelStep(zx, zy, cx, cy) {
  const x0 = zx.x0, y0 = zy.x0;
  if (x0 > 1e100 || x0 < -1e100 || y0 > 1e100 || y0 < -1e100) {
    zx.set(x0 * x0 - y0 * y0 + cx.x0, 0, 0);
    zy.set(2 * x0 * y0 + cy.x0, 0, 0);
    return;
  }
  Triple.csqrAdd(zx, zy, cx, cy);
}

/**
 * One Mandelbrot step z <- z^2 + c in-place via fused zero-allocation 212-bit Quad.csqrAdd.
 */
function qdMandelStep(zx, zy, cx, cy) {
  const x0 = zx.x0, y0 = zy.x0;
  if (x0 > 1e100 || x0 < -1e100 || y0 > 1e100 || y0 < -1e100) {
    zx.set(x0 * x0 - y0 * y0 + cx.x0, 0, 0, 0);
    zy.set(2 * x0 * y0 + cy.x0, 0, 0, 0);
    return;
  }
  Quad.csqrAdd(zx, zy, cx, cy);
}

/**
 * Limb-aligned working bit count (multiple of 64, ≥ 64) with ≥ 16 guard bits.
 * Multiple-of-64 shifts in V8 BigInt copy whole 64-bit limbs without intra-limb shifting.
 */
export function fixedBitsForDigits(digits) {
  return FixedPoint.bitsForDigits(digits, true);
}

/**
 * Convert FixedPoint (or numeric/string) directly to binary fixed-point:
 *   round(v * 2^bits)  (round-half-even).
 */
export function toBinFixed(v, _digits, bits) {
  return bd(v).toBigIntFixed(bits);
}

/** Bit length of a positive bigint. */
const bitLength = FixedPoint.bitLength;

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

/**
 * Binary fixed → f64. Delegates to `FixedPoint.binToNumber` (single whole-limb
 * right-shift fast path when `|Z| >= 2^-12`, exact `bitLength` fallback for tiny `|Z|`).
 */
export const binToNumber = FixedPoint.binToNumber;

/**
 * Full-orbit escape lognu with the reference fixed-point step (no stored orbit).
 * Bailout |Z|² ≥ 256 and lognu = log(nu+1)·5, matching the CPU oracle / shader.
 *
 * @param {import('./float.js').FixedPoint|import('./float.js').Double|string|number} Cx
 * @param {import('./float.js').FixedPoint|import('./float.js').Double|string|number} Cy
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
 * @param {import('./float.js').FixedPoint|import('./float.js').Quad|import('./float.js').Triple|import('./float.js').Double|string|number} Cx
 * @param {import('./float.js').FixedPoint|import('./float.js').Quad|import('./float.js').Triple|import('./float.js').Double|string|number} Cy
 * @param {number} maxIters
 * @param {{ escapeR2?: number, digits?: number, scale?: any, floatMode?: 'auto'|'double'|'triple'|'quad'|'fixed' }} [opts]
 */
export function computeReference(Cx, Cy, maxIters, opts = {}) {
  const escapeR2 = opts.escapeR2 ?? 65536; // |Z| > 256
  const digits = opts.digits ?? digitsForScale(opts.scale ?? ONE);
  const tier = backendTierFor(digits, opts.floatMode);
  if (tier === 'double') {
    return computeReferenceDD(Cx, Cy, maxIters, digits, escapeR2);
  }
  if (tier === 'triple') {
    return computeReferenceTD(Cx, Cy, maxIters, digits, escapeR2);
  }
  if (tier === 'quad') {
    return computeReferenceQD(Cx, Cy, maxIters, digits, escapeR2);
  }
  return computeReferenceFixed(Cx, Cy, maxIters, digits, escapeR2);
}

/**
 * Continue a reference that hit its previous iteration cap (same C/digits).
 * No-op when the orbit is already long enough, periodic, or escaped early.
 *
 * @param {ReturnType<typeof computeReference>} ref
 * @param {number} maxIters
 * @param {{ escapeR2?: number }} [opts]
 */
export function extendReference(ref, maxIters, opts = {}) {
  if (!ref || ref.periodic || !(maxIters > ref.M)) return ref;
  if (ref._dd) {
    if (ref.M < (ref._dd.budget | 0)) return ref;
    return extendReferenceDD(ref, maxIters, opts.escapeR2 ?? ref._dd.escapeR2);
  }
  if (ref._td) {
    if (ref.M < (ref._td.budget | 0)) return ref;
    return extendReferenceTD(ref, maxIters, opts.escapeR2 ?? ref._td.escapeR2);
  }
  if (ref._qd) {
    if (ref.M < (ref._qd.budget | 0)) return ref;
    return extendReferenceQD(ref, maxIters, opts.escapeR2 ?? ref._qd.escapeR2);
  }
  if (!ref._fp) return ref;
  // Escaped early relative to the budget that produced this orbit — nothing to add.
  if (ref.M < (ref._fp.budget | 0)) return ref;
  return extendReferenceFixed(ref, maxIters, opts.escapeR2 ?? ref._fp.escapeR2);
}

/**
 * Zero-allocation 106-bit double-double reference orbit via double.js (digits ≤ 26).
 */
function computeReferenceDD(Cx, Cy, maxIters, digits, escapeR2) {
  const cx = bdToDouble(Cx);
  const cy = bdToDouble(Cy);
  const zx = Double.clone(cx);
  const zy = Double.clone(cy);

  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  let tinyZ = null;
  let M = maxIters;
  let nMax = maxIters;
  const POST_BAILOUT = 10;

  for (let i = 0; i < nMax; i++) {
    const zxh = zx.hi, zyh = zy.hi;
    Zxa[i] = zxh;
    Zya[i] = zyh;
    if (
      zxh > -TINY_Z_PREFILTER && zxh < TINY_Z_PREFILTER
      && zyh > -TINY_Z_PREFILTER && zyh < TINY_Z_PREFILTER
      && (zxh !== 0 || zx.lo !== 0 || zyh !== 0 || zy.lo !== 0)
    ) {
      const words = encodeTinyZFloat(zx.toNumber(), zy.toNumber());
      if (words) {
        if (!tinyZ) tinyZ = new Map();
        tinyZ.set(i, words);
      }
    }
    M = i + 1;

    if (nMax === maxIters && zxh * zxh + zyh * zyh >= escapeR2) {
      nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
    }
    if (i + 1 >= nMax) break;
    ddMandelStep(zx, zy, cx, cy);
  }

  const shrink = M * 2 < maxIters && maxIters > 32768;
  return {
    Zx: shrink ? Zxa.slice(0, M) : Zxa.subarray(0, M),
    Zy: shrink ? Zya.slice(0, M) : Zya.subarray(0, M),
    M,
    C: C(bd(Cx), bd(Cy)),
    digits,
    tinyZ,
    _dd: { cx, cy, zx, zy, escapeR2, budget: maxIters },
  };
}

/** Append samples onto a cap-hit double-double reference from its saved state. */
function extendReferenceDD(ref, maxIters, escapeR2) {
  const { cx, cy } = ref._dd;
  const zx = Double.clone(ref._dd.zx);
  const zy = Double.clone(ref._dd.zy);
  const POST_BAILOUT = 10;

  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  Zxa.set(ref.Zx);
  Zya.set(ref.Zy);
  let tinyZ = ref.tinyZ ? new Map(ref.tinyZ) : null;

  let M = ref.M;
  let nMax = maxIters;

  // Advance one step past the last stored sample
  ddMandelStep(zx, zy, cx, cy);

  for (let i = M; i < nMax; i++) {
    const zxh = zx.hi, zyh = zy.hi;
    Zxa[i] = zxh;
    Zya[i] = zyh;
    if (
      zxh > -TINY_Z_PREFILTER && zxh < TINY_Z_PREFILTER
      && zyh > -TINY_Z_PREFILTER && zyh < TINY_Z_PREFILTER
      && (zxh !== 0 || zx.lo !== 0 || zyh !== 0 || zy.lo !== 0)
    ) {
      const words = encodeTinyZFloat(zx.toNumber(), zy.toNumber());
      if (words) {
        if (!tinyZ) tinyZ = new Map();
        tinyZ.set(i, words);
      }
    }
    M = i + 1;

    if (nMax === maxIters && zxh * zxh + zyh * zyh >= escapeR2) {
      nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
    }
    if (i + 1 >= nMax) break;
    ddMandelStep(zx, zy, cx, cy);
  }

  const shrink = M * 2 < maxIters && maxIters > 32768;
  return {
    Zx: shrink ? Zxa.slice(0, M) : Zxa.subarray(0, M),
    Zy: shrink ? Zya.slice(0, M) : Zya.subarray(0, M),
    M,
    C: ref.C,
    digits: ref.digits,
    tinyZ,
    _dd: { cx, cy, zx, zy, escapeR2, budget: maxIters },
  };
}

/**
 * Zero-allocation 159-bit triple-double reference orbit via double.js (26 < digits ≤ 41).
 */
function computeReferenceTD(Cx, Cy, maxIters, digits, escapeR2) {
  const cx = bdToTriple(Cx);
  const cy = bdToTriple(Cy);
  const zx = Triple.clone(cx);
  const zy = Triple.clone(cy);

  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  let tinyZ = null;
  let M = maxIters;
  let nMax = maxIters;
  const POST_BAILOUT = 10;

  for (let i = 0; i < nMax; i++) {
    const zxh = zx.x0, zyh = zy.x0;
    Zxa[i] = zxh;
    Zya[i] = zyh;
    if (
      zxh > -TINY_Z_PREFILTER && zxh < TINY_Z_PREFILTER
      && zyh > -TINY_Z_PREFILTER && zyh < TINY_Z_PREFILTER
      && (zxh !== 0 || zx.x1 !== 0 || zyh !== 0 || zy.x1 !== 0)
    ) {
      const words = encodeTinyZFloat(zxh, zyh);
      if (words) {
        if (!tinyZ) tinyZ = new Map();
        tinyZ.set(i, words);
      }
    }
    M = i + 1;

    if (nMax === maxIters && zxh * zxh + zyh * zyh >= escapeR2) {
      nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
    }
    if (i + 1 >= nMax) break;
    tdMandelStep(zx, zy, cx, cy);
  }

  const shrink = M * 2 < maxIters && maxIters > 32768;
  return {
    Zx: shrink ? Zxa.slice(0, M) : Zxa.subarray(0, M),
    Zy: shrink ? Zya.slice(0, M) : Zya.subarray(0, M),
    M,
    C: C(bd(Cx), bd(Cy)),
    digits,
    tinyZ,
    _td: { cx, cy, zx, zy, escapeR2, budget: maxIters },
  };
}

/** Append samples onto a cap-hit triple-double reference from its saved state. */
function extendReferenceTD(ref, maxIters, escapeR2) {
  const { cx, cy } = ref._td;
  const zx = Triple.clone(ref._td.zx);
  const zy = Triple.clone(ref._td.zy);
  const POST_BAILOUT = 10;

  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  Zxa.set(ref.Zx);
  Zya.set(ref.Zy);
  let tinyZ = ref.tinyZ ? new Map(ref.tinyZ) : null;

  let M = ref.M;
  let nMax = maxIters;

  tdMandelStep(zx, zy, cx, cy);

  for (let i = M; i < nMax; i++) {
    const zxh = zx.x0, zyh = zy.x0;
    Zxa[i] = zxh;
    Zya[i] = zyh;
    if (
      zxh > -TINY_Z_PREFILTER && zxh < TINY_Z_PREFILTER
      && zyh > -TINY_Z_PREFILTER && zyh < TINY_Z_PREFILTER
      && (zxh !== 0 || zx.x1 !== 0 || zyh !== 0 || zy.x1 !== 0)
    ) {
      const words = encodeTinyZFloat(zxh, zyh);
      if (words) {
        if (!tinyZ) tinyZ = new Map();
        tinyZ.set(i, words);
      }
    }
    M = i + 1;

    if (nMax === maxIters && zxh * zxh + zyh * zyh >= escapeR2) {
      nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
    }
    if (i + 1 >= nMax) break;
    tdMandelStep(zx, zy, cx, cy);
  }

  const shrink = M * 2 < maxIters && maxIters > 32768;
  return {
    Zx: shrink ? Zxa.slice(0, M) : Zxa.subarray(0, M),
    Zy: shrink ? Zya.slice(0, M) : Zya.subarray(0, M),
    M,
    C: ref.C,
    digits: ref.digits,
    tinyZ,
    _td: { cx, cy, zx, zy, escapeR2, budget: maxIters },
  };
}

/**
 * Zero-allocation 212-bit quad-double reference orbit via double.js (41 < digits ≤ 56).
 */
function computeReferenceQD(Cx, Cy, maxIters, digits, escapeR2) {
  const cx = bdToQuad(Cx);
  const cy = bdToQuad(Cy);
  const zx = Quad.clone(cx);
  const zy = Quad.clone(cy);

  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  let tinyZ = null;
  let M = maxIters;
  let nMax = maxIters;
  const POST_BAILOUT = 10;

  for (let i = 0; i < nMax; i++) {
    const zxh = zx.x0, zyh = zy.x0;
    Zxa[i] = zxh;
    Zya[i] = zyh;
    if (
      zxh > -TINY_Z_PREFILTER && zxh < TINY_Z_PREFILTER
      && zyh > -TINY_Z_PREFILTER && zyh < TINY_Z_PREFILTER
      && (zxh !== 0 || zx.x1 !== 0 || zyh !== 0 || zy.x1 !== 0)
    ) {
      const words = encodeTinyZFloat(zxh, zyh);
      if (words) {
        if (!tinyZ) tinyZ = new Map();
        tinyZ.set(i, words);
      }
    }
    M = i + 1;

    if (nMax === maxIters && zxh * zxh + zyh * zyh >= escapeR2) {
      nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
    }
    if (i + 1 >= nMax) break;
    qdMandelStep(zx, zy, cx, cy);
  }

  const shrink = M * 2 < maxIters && maxIters > 32768;
  return {
    Zx: shrink ? Zxa.slice(0, M) : Zxa.subarray(0, M),
    Zy: shrink ? Zya.slice(0, M) : Zya.subarray(0, M),
    M,
    C: C(bd(Cx), bd(Cy)),
    digits,
    tinyZ,
    _qd: { cx, cy, zx, zy, escapeR2, budget: maxIters },
  };
}

/** Append samples onto a cap-hit quad-double reference from its saved state. */
function extendReferenceQD(ref, maxIters, escapeR2) {
  const { cx, cy } = ref._qd;
  const zx = Quad.clone(ref._qd.zx);
  const zy = Quad.clone(ref._qd.zy);
  const POST_BAILOUT = 10;

  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  Zxa.set(ref.Zx);
  Zya.set(ref.Zy);
  let tinyZ = ref.tinyZ ? new Map(ref.tinyZ) : null;

  let M = ref.M;
  let nMax = maxIters;

  qdMandelStep(zx, zy, cx, cy);

  for (let i = M; i < nMax; i++) {
    const zxh = zx.x0, zyh = zy.x0;
    Zxa[i] = zxh;
    Zya[i] = zyh;
    if (
      zxh > -TINY_Z_PREFILTER && zxh < TINY_Z_PREFILTER
      && zyh > -TINY_Z_PREFILTER && zyh < TINY_Z_PREFILTER
      && (zxh !== 0 || zx.x1 !== 0 || zyh !== 0 || zy.x1 !== 0)
    ) {
      const words = encodeTinyZFloat(zxh, zyh);
      if (words) {
        if (!tinyZ) tinyZ = new Map();
        tinyZ.set(i, words);
      }
    }
    M = i + 1;

    if (nMax === maxIters && zxh * zxh + zyh * zyh >= escapeR2) {
      nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
    }
    if (i + 1 >= nMax) break;
    qdMandelStep(zx, zy, cx, cy);
  }

  const shrink = M * 2 < maxIters && maxIters > 32768;
  return {
    Zx: shrink ? Zxa.slice(0, M) : Zxa.subarray(0, M),
    Zy: shrink ? Zya.slice(0, M) : Zya.subarray(0, M),
    M,
    C: ref.C,
    digits: ref.digits,
    tinyZ,
    _qd: { cx, cy, zx, zy, escapeR2, budget: maxIters },
  };
}

/**
 * Hybrid Scout Step 2: Detect candidate minibrot periods P along an orbit by
 * recording every iteration index n = i + 1 where |z_n| < min_{k < n} |z_k|
 * (the sequence of atom-domain running-minimum returns toward the critical point 0).
 *
 * Returns candidates ordered from deepest (smallest |z_P|) to shallowest,
 * keeping only close returns (|z_P|² < 1e-6) with 2 ≤ P ≤ maxIters / 2.
 *
 * @param {{ Zx: Float64Array, Zy: Float64Array, M: number }} ref
 * @param {number} maxIters
 * @returns {Array<{ period: number, z2: number }>}
 */
export function detectRunningMinPeriods(ref, maxIters) {
  if (!ref || !ref.Zx || ref.M < 4) return [];
  const scanEnd = Math.min(ref.M, maxIters >> 1);
  if (scanEnd < 2) return [];
  const Zx = ref.Zx;
  const Zy = ref.Zy;
  // Seed running min with |Z_1|² = |C|² so n = 1 is never misclassified as a return.
  let minZ2 = Zx[0] * Zx[0] + Zy[0] * Zy[0];
  if (!(minZ2 > 0)) minZ2 = Infinity;
  const records = [];
  for (let i = 1; i < scanEnd; i++) {
    const z2 = Zx[i] * Zx[i] + Zy[i] * Zy[i];
    if (z2 < minZ2) {
      minZ2 = z2;
      if (z2 < 1e-6) {
        records.push({ period: i + 1, z2 });
      }
    }
  }
  // Deepest (smallest |z_P|²) returns are at the end; reverse so strongest comes first.
  records.reverse();
  return records;
}

/**
 * Hybrid Scout Step 3: Refine a candidate period-P minibrot nucleus from an
 * unescaped orbit via Newton–Raphson on f_c^P(0) = 0.
 *
 * Scans running-minimum periods via `detectRunningMinPeriods`. If a harmonic
 * 2P/3P barely beat the fundamental period P (within 16× of global min |Z|²),
 * prioritizes the earliest such fundamental period first so the orbit truncates
 * to the smallest exact period P.
 *
 * When |Z_P(C_nuc)| converges to 0 within working precision and C_nuc lies within
 * 1.5× view radius, truncating at M = P lets Zhuoran rebasing wrap m = P → 0
 * with zero error and cuts CPU/skip-table/VRAM by maxIters / P. If Newton diverges
 * (scout landed in chaos / filament), returns null so the caller falls back to
 * the raw scout coordinate.
 *
 * @returns {null | { origin: { x, y }, period: number, ref: object }}
 */
export function findPeriodicNucleus(seedOrigin, viewAim, ref, digits, maxIters, opts = {}) {
  if (!ref || ref.periodic || !ref.Zx || ref.M < 32 || maxIters < 16384) return null;
  const budget = ref._dd ? ref._dd.budget
    : (ref._td ? ref._td.budget
      : (ref._qd ? ref._qd.budget
        : (ref._fp ? ref._fp.budget : ref.M)));
  if (ref.M < (budget | 0)) return null; // seed escaped early

  const hxN = Math.abs(toNumber(bd(viewAim.hx)));
  const hyN = Math.abs(toNumber(bd(viewAim.hy != null ? viewAim.hy : viewAim.hx)));
  if (!(hxN > 0) || !Number.isFinite(hxN)) return null;
  const viewR = Math.hypot(hxN, Number.isFinite(hyN) && hyN > 0 ? hyN : hxN);

  const records = detectRunningMinPeriods(ref, maxIters);
  if (records.length === 0) return null;
  const bestZ2 = records[0].z2;
  if (!(bestZ2 < 1e-8)) return null; // no close return (|Z| < 1e-4)

  // Build up to 3 candidate periods: earliest fundamental return within 16× of
  // global min |Z|² first (avoids locking onto a 2P harmonic), then deepest records.
  const candidates = [];
  const thresh = bestZ2 * 16;
  for (let i = records.length - 1; i >= 0; i--) {
    if (records[i].z2 <= thresh) {
      candidates.push(records[i].period);
      break;
    }
  }
  for (let i = 0; i < records.length && candidates.length < 3; i++) {
    const p = records[i].period;
    if (!candidates.includes(p)) candidates.push(p);
  }

  const tier = backendTierFor(digits, opts.floatMode);
  for (let i = 0; i < candidates.length; i++) {
    const p = candidates[i];
    if (p < 2 || p * 2 > maxIters) continue;
    let found = null;
    if (tier === 'double') {
      found = refinePeriodicNucleusDD(seedOrigin, viewAim, p, digits, viewR);
    } else if (tier === 'triple') {
      found = refinePeriodicNucleusTD(seedOrigin, viewAim, p, digits, viewR);
    } else if (tier === 'quad') {
      found = refinePeriodicNucleusQD(seedOrigin, viewAim, p, digits, viewR);
    } else if (digits <= 160) {
      found = refinePeriodicNucleusFixed(seedOrigin, viewAim, p, digits, viewR);
    }
    if (found) return found;
  }
  return null;
}

/**
 * Standalone hot DD Newton step via double.js so V8 compiles it on step 0.
 */
function ddNewtonEval(cx, cy, p, out) {
  const zx = new Double(0), zy = new Double(0);
  let dzx = 0, dzy = 0, dzExp = 0;
  for (let i = 0; i < p; i++) {
    const zxh = zx.hi, zyh = zy.hi;
    // dz <- 2 z dz + 1 (scaled by 2^-dzExp)
    const add1 = dzExp === 0 ? 1 : (dzExp < 1000 ? Math.pow(2, -dzExp) : 0);
    const ndzx = 2 * (zxh * dzx - zyh * dzy) + add1;
    const ndzy = 2 * (zxh * dzy + zyh * dzx);
    dzx = ndzx;
    dzy = ndzy;
    if (dzx > 1e100 || dzx < -1e100 || dzy > 1e100 || dzy < -1e100) {
      dzx *= 4.9090934652977266e-91; // 2^-300
      dzy *= 4.9090934652977266e-91;
      dzExp += 300;
    }
    ddMandelStep(zx, zy, cx, cy);
    if (!(zx.hi * zx.hi + zy.hi * zy.hi < 256)) return false;
  }
  out[0] = zx.hi; out[1] = zy.hi; out[2] = dzx; out[3] = dzy; out[4] = dzExp;
  return true;
}

const _newtonOut = new Float64Array(5);

function refinePeriodicNucleusDD(seedOrigin, viewAim, p, digits, viewR) {
  const cx = bdToDouble(seedOrigin.x);
  const cy = bdToDouble(seedOrigin.y);
  const ox = bdToDouble(viewAim.x);
  const oy = bdToDouble(viewAim.y);
  const maxDist = viewR * 2.5;
  const residLimit = Math.min(1e-22, viewR * 1e-4);

  let converged = false;
  for (let step = 0; step < 6; step++) {
    if (!ddNewtonEval(cx, cy, p, _newtonOut)) return null;
    const zxh = _newtonOut[0], zyh = _newtonOut[1];
    const dzx = _newtonOut[2], dzy = _newtonOut[3], dzExp = _newtonOut[4];
    const zAbs = Math.hypot(zxh, zyh);
    if (zAbs <= residLimit) {
      converged = true;
      break;
    }
    const denom = dzx * dzx + dzy * dzy;
    if (!(denom > 0) || !Number.isFinite(denom)) return null;
    const scaleDz = dzExp === 0 ? 1 : Math.pow(2, -dzExp);
    const sx = ((zxh * dzx + zyh * dzy) / denom) * scaleDz;
    const sy = ((zyh * dzx - zxh * dzy) / denom) * scaleDz;
    const stepLen = Math.hypot(sx, sy);
    if (!Number.isFinite(stepLen) || stepLen > maxDist) return null;
    Double.sub1(cx, sx);
    Double.sub1(cy, sy);

    const dx = (cx.hi - ox.hi) + (cx.lo - ox.lo);
    const dy = (cy.hi - oy.hi) + (cy.lo - oy.lo);
    if (Math.hypot(dx, dy) > maxDist) return null;
    if (stepLen <= 1e-31) {
      converged = true;
      break;
    }
  }
  if (!converged) return null;
  const distView = Math.hypot((cx.hi - ox.hi) + (cx.lo - ox.lo), (cy.hi - oy.hi) + (cy.lo - oy.lo));
  if (!(distView <= viewR * 1.5)) return null;

  // Build exact periodic orbit Z_1..Z_p (verify final residual <= residLimit)
  const Zxa = new Float64Array(p);
  const Zya = new Float64Array(p);
  let tinyZ = null;
  const zx = Double.clone(cx);
  const zy = Double.clone(cy);
  for (let i = 0; i < p; i++) {
    const zxh = zx.hi, zyh = zy.hi;
    Zxa[i] = zxh;
    Zya[i] = zyh;
    if (i === p - 1) {
      if (!(Math.hypot(zxh, zyh) <= residLimit)) return null;
      Zxa[i] = 0;
      Zya[i] = 0;
      break;
    }
    if (
      zxh > -TINY_Z_PREFILTER && zxh < TINY_Z_PREFILTER
      && zyh > -TINY_Z_PREFILTER && zyh < TINY_Z_PREFILTER
      && (zxh !== 0 || zx.lo !== 0 || zyh !== 0 || zy.lo !== 0)
    ) {
      const words = encodeTinyZFloat(zx.toNumber(), zy.toNumber());
      if (words) {
        if (!tinyZ) tinyZ = new Map();
        tinyZ.set(i, words);
      }
    }
    if (!(zxh * zxh + zyh * zyh < 256)) return null;
    ddMandelStep(zx, zy, cx, cy);
  }

  const xBd = doubleToBd(cx);
  const yBd = doubleToBd(cy);
  return {
    origin: { x: xBd, y: yBd },
    period: p,
    ref: {
      Zx: Zxa,
      Zy: Zya,
      M: p,
      C: C(xBd, yBd),
      digits,
      tinyZ,
      periodic: true,
      _dd: { cx, cy, zx: new Double(0), zy: new Double(0), escapeR2: 65536, budget: p },
    },
  };
}

/**
 * Standalone hot 159-bit TD Newton step via double.js so V8 compiles it on step 0.
 */
function tdNewtonEval(cx, cy, p, out) {
  const zx = new Triple(0), zy = new Triple(0);
  let dzx = 0, dzy = 0, dzExp = 0;
  for (let i = 0; i < p; i++) {
    const zxh = zx.x0, zyh = zy.x0;
    const add1 = dzExp === 0 ? 1 : (dzExp < 1000 ? Math.pow(2, -dzExp) : 0);
    const ndzx = 2 * (zxh * dzx - zyh * dzy) + add1;
    const ndzy = 2 * (zxh * dzy + zyh * dzx);
    dzx = ndzx;
    dzy = ndzy;
    if (dzx > 1e100 || dzx < -1e100 || dzy > 1e100 || dzy < -1e100) {
      dzx *= 4.9090934652977266e-91; // 2^-300
      dzy *= 4.9090934652977266e-91;
      dzExp += 300;
    }
    tdMandelStep(zx, zy, cx, cy);
    if (!(zx.x0 * zx.x0 + zy.x0 * zy.x0 < 256)) return false;
  }
  out[0] = zx.x0; out[1] = zy.x0; out[2] = dzx; out[3] = dzy; out[4] = dzExp;
  return true;
}

function refinePeriodicNucleusTD(seedOrigin, viewAim, p, digits, viewR) {
  const cx = bdToTriple(seedOrigin.x);
  const cy = bdToTriple(seedOrigin.y);
  const ox = bdToTriple(viewAim.x);
  const oy = bdToTriple(viewAim.y);
  const maxDist = viewR * 2.5;
  const residLimit = Math.min(1e-22, viewR * 1e-4);
  const diffTmp = new Triple();

  let converged = false;
  for (let step = 0; step < 6; step++) {
    if (!tdNewtonEval(cx, cy, p, _newtonOut)) return null;
    const zxh = _newtonOut[0], zyh = _newtonOut[1];
    const dzx = _newtonOut[2], dzy = _newtonOut[3], dzExp = _newtonOut[4];
    const zAbs = Math.hypot(zxh, zyh);
    if (zAbs <= residLimit) {
      converged = true;
      break;
    }
    const denom = dzx * dzx + dzy * dzy;
    if (!(denom > 0) || !Number.isFinite(denom)) return null;
    const scaleDz = dzExp === 0 ? 1 : Math.pow(2, -dzExp);
    const sx = ((zxh * dzx + zyh * dzy) / denom) * scaleDz;
    const sy = ((zyh * dzx - zxh * dzy) / denom) * scaleDz;
    const stepLen = Math.hypot(sx, sy);
    if (!Number.isFinite(stepLen) || stepLen > maxDist) return null;
    Triple.sub1(cx, sx);
    Triple.sub1(cy, sy);

    const dx = Triple.sub(cx, ox, diffTmp).x0;
    const dy = Triple.sub(cy, oy, diffTmp).x0;
    if (Math.hypot(dx, dy) > maxDist) return null;
    if (stepLen <= Math.max(1e-45, viewR * 1e-10)) {
      converged = true;
      break;
    }
  }
  if (!converged) return null;
  const distView = Math.hypot(
    Triple.sub(cx, ox, diffTmp).x0,
    Triple.sub(cy, oy, diffTmp).x0,
  );
  if (!(distView <= viewR * 1.5)) return null;

  const Zxa = new Float64Array(p);
  const Zya = new Float64Array(p);
  let tinyZ = null;
  const zx = Triple.clone(cx);
  const zy = Triple.clone(cy);
  for (let i = 0; i < p; i++) {
    const zxh = zx.x0, zyh = zy.x0;
    Zxa[i] = zxh;
    Zya[i] = zyh;
    if (i === p - 1) {
      if (!(Math.hypot(zxh, zyh) <= residLimit)) return null;
      Zxa[i] = 0;
      Zya[i] = 0;
      break;
    }
    if (
      zxh > -TINY_Z_PREFILTER && zxh < TINY_Z_PREFILTER
      && zyh > -TINY_Z_PREFILTER && zyh < TINY_Z_PREFILTER
      && (zxh !== 0 || zx.x1 !== 0 || zyh !== 0 || zy.x1 !== 0)
    ) {
      const words = encodeTinyZFloat(zxh, zyh);
      if (words) {
        if (!tinyZ) tinyZ = new Map();
        tinyZ.set(i, words);
      }
    }
    if (!(zxh * zxh + zyh * zyh < 256)) return null;
    tdMandelStep(zx, zy, cx, cy);
  }

  const xBd = tripleToBd(cx);
  const yBd = tripleToBd(cy);
  return {
    origin: { x: xBd, y: yBd },
    period: p,
    ref: {
      Zx: Zxa,
      Zy: Zya,
      M: p,
      C: C(xBd, yBd),
      digits,
      tinyZ,
      periodic: true,
      _td: { cx, cy, zx: new Triple(0), zy: new Triple(0), escapeR2: 65536, budget: p },
    },
  };
}

/**
 * Standalone hot 212-bit QD Newton step via double.js so V8 compiles it on step 0.
 */
function qdNewtonEval(cx, cy, p, out) {
  const zx = new Quad(0), zy = new Quad(0);
  let dzx = 0, dzy = 0, dzExp = 0;
  for (let i = 0; i < p; i++) {
    const zxh = zx.x0, zyh = zy.x0;
    const add1 = dzExp === 0 ? 1 : (dzExp < 1000 ? Math.pow(2, -dzExp) : 0);
    const ndzx = 2 * (zxh * dzx - zyh * dzy) + add1;
    const ndzy = 2 * (zxh * dzy + zyh * dzx);
    dzx = ndzx;
    dzy = ndzy;
    if (dzx > 1e100 || dzx < -1e100 || dzy > 1e100 || dzy < -1e100) {
      dzx *= 4.9090934652977266e-91; // 2^-300
      dzy *= 4.9090934652977266e-91;
      dzExp += 300;
    }
    qdMandelStep(zx, zy, cx, cy);
    if (!(zx.x0 * zx.x0 + zy.x0 * zy.x0 < 256)) return false;
  }
  out[0] = zx.x0; out[1] = zy.x0; out[2] = dzx; out[3] = dzy; out[4] = dzExp;
  return true;
}

function refinePeriodicNucleusQD(seedOrigin, viewAim, p, digits, viewR) {
  const cx = bdToQuad(seedOrigin.x);
  const cy = bdToQuad(seedOrigin.y);
  const ox = bdToQuad(viewAim.x);
  const oy = bdToQuad(viewAim.y);
  const maxDist = viewR * 2.5;
  const residLimit = Math.min(1e-22, viewR * 1e-4);
  const diffTmp = new Quad();

  let converged = false;
  for (let step = 0; step < 6; step++) {
    if (!qdNewtonEval(cx, cy, p, _newtonOut)) return null;
    const zxh = _newtonOut[0], zyh = _newtonOut[1];
    const dzx = _newtonOut[2], dzy = _newtonOut[3], dzExp = _newtonOut[4];
    const zAbs = Math.hypot(zxh, zyh);
    if (zAbs <= residLimit) {
      converged = true;
      break;
    }
    const denom = dzx * dzx + dzy * dzy;
    if (!(denom > 0) || !Number.isFinite(denom)) return null;
    const scaleDz = dzExp === 0 ? 1 : Math.pow(2, -dzExp);
    const sx = ((zxh * dzx + zyh * dzy) / denom) * scaleDz;
    const sy = ((zyh * dzx - zxh * dzy) / denom) * scaleDz;
    const stepLen = Math.hypot(sx, sy);
    if (!Number.isFinite(stepLen) || stepLen > maxDist) return null;
    Quad.sub1(cx, sx);
    Quad.sub1(cy, sy);

    const dx = Quad.sub(cx, ox, diffTmp).x0;
    const dy = Quad.sub(cy, oy, diffTmp).x0;
    if (Math.hypot(dx, dy) > maxDist) return null;
    if (stepLen <= Math.max(1e-60, viewR * 1e-10)) {
      converged = true;
      break;
    }
  }
  if (!converged) return null;
  const distView = Math.hypot(
    Quad.sub(cx, ox, diffTmp).x0,
    Quad.sub(cy, oy, diffTmp).x0,
  );
  if (!(distView <= viewR * 1.5)) return null;

  const Zxa = new Float64Array(p);
  const Zya = new Float64Array(p);
  let tinyZ = null;
  const zx = Quad.clone(cx);
  const zy = Quad.clone(cy);
  for (let i = 0; i < p; i++) {
    const zxh = zx.x0, zyh = zy.x0;
    Zxa[i] = zxh;
    Zya[i] = zyh;
    if (i === p - 1) {
      if (!(Math.hypot(zxh, zyh) <= residLimit)) return null;
      Zxa[i] = 0;
      Zya[i] = 0;
      break;
    }
    if (
      zxh > -TINY_Z_PREFILTER && zxh < TINY_Z_PREFILTER
      && zyh > -TINY_Z_PREFILTER && zyh < TINY_Z_PREFILTER
      && (zxh !== 0 || zx.x1 !== 0 || zyh !== 0 || zy.x1 !== 0)
    ) {
      const words = encodeTinyZFloat(zxh, zyh);
      if (words) {
        if (!tinyZ) tinyZ = new Map();
        tinyZ.set(i, words);
      }
    }
    if (!(zxh * zxh + zyh * zyh < 256)) return null;
    qdMandelStep(zx, zy, cx, cy);
  }

  const xBd = quadToBd(cx);
  const yBd = quadToBd(cy);
  return {
    origin: { x: xBd, y: yBd },
    period: p,
    ref: {
      Zx: Zxa,
      Zy: Zya,
      M: p,
      C: C(xBd, yBd),
      digits,
      tinyZ,
      periodic: true,
      _qd: { cx, cy, zx: new Quad(0), zy: new Quad(0), escapeR2: 65536, budget: p },
    },
  };
}

function refinePeriodicNucleusFixed(seedOrigin, viewAim, p, digits, viewR) {
  const workDigits = digits + 10;
  const bits = fixedBitsForDigits(workDigits);
  const B = FixedPoint.shiftFor(bits);
  const drop64 = FixedPoint.drop64For(bits);
  const checkTiny = bits > -TINY_Z_EXP;
  let Cx = toBinFixed(seedOrigin.x, workDigits, bits);
  let Cy = toBinFixed(seedOrigin.y, workDigits, bits);
  const Ox = toBinFixed(viewAim.x, workDigits, bits);
  const Oy = toBinFixed(viewAim.y, workDigits, bits);
  const maxDist = viewR * 2.5;
  const residLimit = Math.min(1e-22, viewR * 1e-4);

  let converged = false;
  for (let step = 0; step < 6; step++) {
    let Zx = 0n, Zy = 0n;
    let dzx = 0, dzy = 0, dzExp = 0;
    let diverged = false;
    for (let i = 0; i < p; i++) {
      const zx = binToNumber(Zx, bits, drop64);
      const zy = binToNumber(Zy, bits, drop64);
      const add1 = dzExp === 0 ? 1 : (dzExp < 1000 ? Math.pow(2, -dzExp) : 0);
      const ndzx = 2 * (zx * dzx - zy * dzy) + add1;
      const ndzy = 2 * (zx * dzy + zy * dzx);
      dzx = ndzx; dzy = ndzy;
      if (dzx > 1e100 || dzx < -1e100 || dzy > 1e100 || dzy < -1e100) {
        dzx *= 4.9090934652977266e-91;
        dzy *= 4.9090934652977266e-91;
        dzExp += 300;
      }
      const nx = (((Zx - Zy) * (Zx + Zy)) >> B) + Cx;
      const xy = (Zx * Zy) >> B;
      Zy = xy + xy + Cy;
      Zx = nx;
      const fx = binToNumber(Zx, bits, drop64);
      const fy = binToNumber(Zy, bits, drop64);
      if (!(fx * fx + fy * fy < 256)) {
        diverged = true;
        break;
      }
    }
    if (diverged) return null;
    const zpx = binToNumber(Zx, bits, drop64);
    const zpy = binToNumber(Zy, bits, drop64);
    if (Math.hypot(zpx, zpy) <= residLimit) {
      converged = true;
      break;
    }
    const denom = dzx * dzx + dzy * dzy;
    if (!(denom > 0) || !Number.isFinite(denom)) return null;
    const scaleDz = dzExp === 0 ? 1 : Math.pow(2, -dzExp);
    const sx = ((zpx * dzx + zpy * dzy) / denom) * scaleDz;
    const sy = ((zpy * dzx - zpx * dzy) / denom) * scaleDz;
    const stepLen = Math.hypot(sx, sy);
    if (!Number.isFinite(stepLen) || stepLen > maxDist) return null;
    Cx -= FixedPoint.fromNumber(sx, bits).bn;
    Cy -= FixedPoint.fromNumber(sy, bits).bn;
    const dx = binToNumber(Cx - Ox, bits, drop64);
    const dy = binToNumber(Cy - Oy, bits, drop64);
    if (Math.hypot(dx, dy) > maxDist) return null;
    if (stepLen <= Math.max(1e-300, viewR * 1e-12)) {
      converged = true;
      break;
    }
  }
  if (!converged) return null;
  const distView = Math.hypot(binToNumber(Cx - Ox, bits, drop64), binToNumber(Cy - Oy, bits, drop64));
  if (!(distView <= viewR * 1.5)) return null;

  const Zxa = new Float64Array(p);
  const Zya = new Float64Array(p);
  let tinyZ = null;
  let Zx = Cx, Zy = Cy;
  for (let i = 0; i < p; i++) {
    const zx = binToNumber(Zx, bits, drop64);
    const zy = binToNumber(Zy, bits, drop64);
    if (i === p - 1) {
      if (!(Math.hypot(zx, zy) <= residLimit)) return null;
      Zxa[i] = 0;
      Zya[i] = 0;
      break;
    }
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
    if (!(zx * zx + zy * zy < 256)) return null;
    const nx = (((Zx - Zy) * (Zx + Zy)) >> B) + Cx;
    const xy = (Zx * Zy) >> B;
    Zy = xy + xy + Cy;
    Zx = nx;
  }

  const xBd = FixedPoint.roundToDigits(FixedPoint.fromBigIntFixed(Cx, bits), workDigits);
  const yBd = FixedPoint.roundToDigits(FixedPoint.fromBigIntFixed(Cy, bits), workDigits);
  return {
    origin: { x: xBd, y: yBd },
    period: p,
    ref: {
      Zx: Zxa,
      Zy: Zya,
      M: p,
      C: C(xBd, yBd),
      digits,
      tinyZ,
      periodic: true,
      _fp: { bits, Cx0: Cx, Cy0: Cy, Zx: 0n, Zy: 0n, escapeR2: 65536, budget: p },
    },
  };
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
  const maxIters = opts.maxIters ?? Infinity;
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
