/**
 * High-precision Mandelbrot reference orbit (jampary Real → float storage).
 *
 * orbit[0] = Z_1 = C (not Z_0 = 0).
 *   Z_0 = 0,  Z_{m+1} = Z_m^2 + C
 *
 * GPU packing is double-single vec4 per sample: (x_hi, y_hi, x_lo, y_lo).
 */
import { Real, csqrAdd, clone, tierOf } from 'jampary';
import {
  digitsForScale, negLog10Abs, toNumber, bitsForDigits, isReal, realFrom,
} from './scale.js';

function C(x, y = 0) {
  return { x: realFrom(x), y: realFrom(y) };
}

/**
 * Limb-aligned working bit count (multiple of 64, ≥ 64) with ≥ 16 guard bits.
 * Multiple-of-64 shifts in V8 BigInt copy whole 64-bit limbs without intra-limb shifting.
 */
export function fixedBitsForDigits(digits) {
  return bitsForDigits(digits, true);
}

/**
 * Convert a Real (or numeric/string) to a scaled integer:
 *   round(v * 2^bits)  (round-half-even).
 */
export function toBinFixed(v, _digits, bits) {
  const x = isReal(v) ? v : realFrom(v);
  return x.toBigIntFixed(bits);
}

/** Bit length of a non-negative bigint. */
function bitLength(mag) {
  if (mag === 0n) return 0;
  let v = mag;
  let bits = 0;
  while (v > 0xffffffffn) {
    v >>= 32n;
    bits += 32;
  }
  let x = Number(v);
  while (x > 0) {
    x >>>= 1;
    bits += 1;
  }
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
const POST_BAILOUT = 10;
const INV_2_64 = 2 ** -64;
const TWO_52 = 2 ** 52;
const TWO_54 = 2 ** 54;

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

/** Extract tiny-Z words directly from a scaled BigInt (value * 2^bits). */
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

function encodeTinyZReal(zx, zy) {
  const nx = zx.toNumber();
  const ny = zy.toNumber();
  if ((nx !== 0 || ny !== 0) || (zx.isZero() && zy.isZero())) {
    return encodeTinyZFloat(nx, ny);
  }
  if (typeof zx.bits === 'number' && typeof zx.bn === 'bigint') {
    return encodeTinyZBigInt(zx.bn, zy.bn, zx.bits);
  }
  return encodeTinyZFloat(nx, ny);
}

/**
 * Binary fixed → f64. Fast top-limb path when `|Z| >= 2^-12`, with a
 * bit-length fallback for tiny `|Z|`.
 */
export function binToNumber(bn, bits, drop64) {
  if (bn === 0n) return 0;
  if (bits >= 0 && bits <= 1022) {
    const v = Number(bn);
    if (Number.isFinite(v)) return v * (2 ** -bits);
  }
  if (bits >= 64) {
    const d = drop64 !== undefined ? drop64 : BigInt(bits - 64);
    const top = Number(bn >> d);
    const absTop = top < 0 ? -top : top;
    if (absTop >= TWO_52 && Number.isFinite(absTop)) {
      return top * INV_2_64;
    }
    if (bits > 1022 && absTop < TWO_52) {
      const mid = Number(bn >> BigInt(bits - 960));
      const absMid = mid < 0 ? -mid : mid;
      if (absMid >= TWO_52 && Number.isFinite(absMid)) {
        return mid * (2 ** -960);
      }
    }
  }
  const neg = bn < 0n;
  const mag = neg ? -bn : bn;
  const bl = bitLength(mag);
  const shift = bl - 54;
  let m;
  if (shift > 0) m = Number(mag >> BigInt(shift)) / TWO_54;
  else if (shift < 0) m = Number(mag) / (2 ** bl);
  else m = Number(mag) / TWO_54;
  let e = bl - bits;
  if (m >= 1) {
    m *= 0.5;
    e += 1;
  }
  const out = m * (2 ** e);
  return neg ? -out : out;
}

/**
 * Full-orbit escape lognu with the reference CPU step (no stored orbit).
 * Bailout |Z|² ≥ 256 and lognu = log(nu+1)·5, matching the CPU oracle / shader.
 *
 * @param {*} Cx
 * @param {*} Cy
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

function orbitReal(v, spec) {
  return Real.from(v, spec);
}

/** Convert scaled integer `bn / 2^bits` into a camera Real. */
function realFromBinFixed(bn, bits, digits) {
  const spec = Math.max(64, digits | 0);
  if (bn === 0n) return Real.from(0, spec);
  const neg = bn < 0n;
  const mag = neg ? -bn : bn;
  const shift = BigInt(bits);
  const intPart = mag >> shift;
  let frac = mag - (intPart << shift);
  let s = intPart.toString();
  if (frac !== 0n) {
    s += '.';
    const places = spec + 8;
    for (let i = 0; i < places; i++) {
      frac *= 10n;
      const d = frac >> shift;
      s += d.toString();
      frac -= d << shift;
      if (frac === 0n) break;
    }
  }
  return Real.from((neg ? '-' : '') + s, spec);
}

/**
 * jampary's `csqrAdd(spec)` returns a kernel that carries z², w² and z·w
 * between calls, so each state keeps its own preallocated squares.
 */
function makeStepper(spec) {
  const step = csqrAdd(spec);
  const xx = Real(spec);
  const yy = Real(spec);
  const xy = Real(spec);
  function seed(zx, zy) {
    Real.mul(zx, zx, xx);
    Real.mul(zy, zy, yy);
    Real.mul(zx, zy, xy);
  }
  function advance(zx, zy, cx, cy) {
    const xh = zx.toNumber();
    const yh = zy.toNumber();
    if (xh > 1e100 || xh < -1e100 || yh > 1e100 || yh < -1e100) {
      zx.from(xh * xh - yh * yh + cx.toNumber());
      zy.from(2 * xh * yh + cy.toNumber());
      seed(zx, zy);
      return;
    }
    step(zx, zy, xx, yy, xy, cx, cy);
  }
  return { seed, advance };
}

/** Orbit state restarting from z = 0 at the same c (squares start cleared). */
function freshState(spec, cx, cy) {
  const zx = Real.from(0, spec);
  const zy = Real.from(0, spec);
  const step = makeStepper(spec);
  step.seed(zx, zy);
  return { spec, cx, cy, zx, zy, step };
}

const realBackend = {
  init(Cx, Cy, digits) {
    const spec = Math.max(2, digits | 0);
    const cx = orbitReal(Cx, spec);
    const cy = orbitReal(Cy, spec);
    const zx = clone(cx);
    const zy = clone(cy);
    const step = makeStepper(spec);
    step.seed(zx, zy);
    return { spec, cx, cy, zx, zy, step };
  },
  cloneAndStep(prev) {
    const { spec, cx, cy } = prev;
    const zx = clone(prev.zx);
    const zy = clone(prev.zy);
    const step = makeStepper(spec);
    step.seed(zx, zy);
    step.advance(zx, zy, cx, cy);
    return { spec, cx, cy, zx, zy, step };
  },
  runOrbit(st, Zxa, Zya, start, maxIters, escapeR2, tinyZ) {
    const { cx, cy, zx, zy, step } = st;
    let M = start;
    let nMax = maxIters;

    for (let i = start; i < nMax; i++) {
      const zxh = zx.toNumber();
      const zyh = zy.toNumber();
      Zxa[i] = zxh;
      Zya[i] = zyh;
      if (
        zxh > -TINY_Z_PREFILTER && zxh < TINY_Z_PREFILTER
        && zyh > -TINY_Z_PREFILTER && zyh < TINY_Z_PREFILTER
        && !(zx.isZero() && zy.isZero())
      ) {
        const words = encodeTinyZReal(zx, zy);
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
      step.advance(zx, zy, cx, cy);
    }
    return { M, tinyZ, state: st };
  },
  initNewton(seedOrigin, viewAim, digits, viewR) {
    const spec = Math.max(2, digits | 0);
    return {
      spec,
      cx: orbitReal(seedOrigin.x, spec),
      cy: orbitReal(seedOrigin.y, spec),
      ox: orbitReal(viewAim.x, spec),
      oy: orbitReal(viewAim.y, spec),
      stepTol: spec <= 26 ? 1e-31 : Math.max(spec <= 41 ? 1e-45 : 1e-60, viewR * 1e-10),
    };
  },
  newtonEval(ctx, p, out) {
    const { spec, cx, cy } = ctx;
    const zx = Real.from(0, spec);
    const zy = Real.from(0, spec);
    const step = makeStepper(spec);
    step.seed(zx, zy);
    let dzx = 0, dzy = 0, dzExp = 0;
    for (let i = 0; i < p; i++) {
      const zxh = zx.toNumber();
      const zyh = zy.toNumber();
      const add1 = dzExp === 0 ? 1 : (dzExp < 1000 ? Math.pow(2, -dzExp) : 0);
      const ndzx = 2 * (zxh * dzx - zyh * dzy) + add1;
      const ndzy = 2 * (zxh * dzy + zyh * dzx);
      dzx = ndzx; dzy = ndzy;
      if (dzx > 1e100 || dzx < -1e100 || dzy > 1e100 || dzy < -1e100) {
        dzx *= 4.9090934652977266e-91; // 2^-300
        dzy *= 4.9090934652977266e-91;
        dzExp += 300;
      }
      step.advance(zx, zy, cx, cy);
      if (!(zx.toNumber() * zx.toNumber() + zy.toNumber() * zy.toNumber() < 256)) return false;
    }
    out[0] = zx.toNumber();
    out[1] = zy.toNumber();
    out[2] = dzx; out[3] = dzy; out[4] = dzExp;
    return true;
  },
  newtonStep(ctx, sx, sy) {
    ctx.cx.subNumber(sx);
    ctx.cy.subNumber(sy);
  },
  newtonDist(ctx) {
    return Math.hypot(
      clone(ctx.cx).sub(ctx.ox).toNumber(),
      clone(ctx.cy).sub(ctx.oy).toNumber(),
    );
  },
  buildPeriodicOrbit(ctx, p, residLimit) {
    const { spec, cx, cy } = ctx;
    const Zxa = new Float64Array(p);
    const Zya = new Float64Array(p);
    let tinyZ = null;
    const zx = clone(cx);
    const zy = clone(cy);
    const step = makeStepper(spec);
    step.seed(zx, zy);

    for (let i = 0; i < p; i++) {
      const zxh = zx.toNumber();
      const zyh = zy.toNumber();
      if (i === p - 1) {
        if (!(Math.hypot(zxh, zyh) <= residLimit)) return null;
        Zxa[i] = 0; Zya[i] = 0;
        break;
      }
      Zxa[i] = zxh; Zya[i] = zyh;
      if (
        zxh > -TINY_Z_PREFILTER && zxh < TINY_Z_PREFILTER
        && zyh > -TINY_Z_PREFILTER && zyh < TINY_Z_PREFILTER
        && !(zx.isZero() && zy.isZero())
      ) {
        const words = encodeTinyZReal(zx, zy);
        if (words) {
          if (!tinyZ) tinyZ = new Map();
          tinyZ.set(i, words);
        }
      }
      if (!(zxh * zxh + zyh * zyh < 256)) return null;
      step.advance(zx, zy, cx, cy);
    }

    return {
      Zxa,
      Zya,
      tinyZ,
      xBd: clone(cx),
      yBd: clone(cy),
      state: freshState(spec, cx, cy),
    };
  },
};

/** Wide Real orbit for high digit budgets (2 muls/step). */
const fixedBackend = {
  init(Cx, Cy, digits) {
    const bits = fixedBitsForDigits(digits);
    const Cx0 = toBinFixed(Cx, digits, bits);
    const Cy0 = toBinFixed(Cy, digits, bits);
    return { bits, Cx0, Cy0, Zx: Cx0, Zy: Cy0 };
  },
  cloneAndStep(prev) {
    const { bits, Cx0, Cy0 } = prev;
    const B = BigInt(bits);
    let { Zx, Zy } = prev;
    const nx = (((Zx - Zy) * (Zx + Zy)) >> B) + Cx0;
    const xy = (Zx * Zy) >> B;
    Zy = xy + xy + Cy0;
    Zx = nx;
    return { bits, Cx0, Cy0, Zx, Zy };
  },
  runOrbit(st, Zxa, Zya, start, maxIters, escapeR2, tinyZ) {
    const { bits, Cx0, Cy0 } = st;
    const B = BigInt(bits);
    const drop64 = BigInt(bits - 64);
    const checkTiny = bits > -TINY_Z_EXP;
    let { Zx, Zy } = st;
    let M = start;
    let nMax = maxIters;

    for (let i = start; i < nMax; i++) {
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
    st.Zx = Zx;
    st.Zy = Zy;
    return { M, tinyZ, state: st };
  },
  initNewton(seedOrigin, viewAim, digits, viewR) {
    const workDigits = digits + 10;
    const bits = fixedBitsForDigits(workDigits);
    return {
      workDigits,
      bits,
      B: BigInt(bits),
      drop64: BigInt(bits - 64),
      checkTiny: bits > -TINY_Z_EXP,
      Cx: toBinFixed(seedOrigin.x, workDigits, bits),
      Cy: toBinFixed(seedOrigin.y, workDigits, bits),
      Ox: toBinFixed(viewAim.x, workDigits, bits),
      Oy: toBinFixed(viewAim.y, workDigits, bits),
      stepTol: Math.max(1e-300, viewR * 1e-12),
    };
  },
  newtonEval(ctx, p, out) {
    const { bits, B, drop64, Cx, Cy } = ctx;
    let Zx = 0n, Zy = 0n;
    let dzx = 0, dzy = 0, dzExp = 0;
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
      if (!(fx * fx + fy * fy < 256)) return false;
    }
    out[0] = binToNumber(Zx, bits, drop64);
    out[1] = binToNumber(Zy, bits, drop64);
    out[2] = dzx; out[3] = dzy; out[4] = dzExp;
    return true;
  },
  newtonStep(ctx, sx, sy) {
    ctx.Cx -= toBinFixed(sx, ctx.workDigits, ctx.bits);
    ctx.Cy -= toBinFixed(sy, ctx.workDigits, ctx.bits);
  },
  newtonDist(ctx) {
    const { bits, drop64 } = ctx;
    return Math.hypot(
      binToNumber(ctx.Cx - ctx.Ox, bits, drop64),
      binToNumber(ctx.Cy - ctx.Oy, bits, drop64),
    );
  },
  buildPeriodicOrbit(ctx, p, residLimit) {
    const { workDigits, bits, B, drop64, checkTiny, Cx, Cy } = ctx;
    const Zxa = new Float64Array(p);
    const Zya = new Float64Array(p);
    let tinyZ = null;
    let Zx = Cx, Zy = Cy;
    for (let i = 0; i < p; i++) {
      const zx = binToNumber(Zx, bits, drop64);
      const zy = binToNumber(Zy, bits, drop64);
      if (i === p - 1) {
        if (!(Math.hypot(zx, zy) <= residLimit)) return null;
        Zxa[i] = 0; Zya[i] = 0;
        break;
      }
      Zxa[i] = zx; Zya[i] = zy;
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
    return {
      Zxa,
      Zya,
      tinyZ,
      xBd: realFromBinFixed(Cx, bits, workDigits),
      yBd: realFromBinFixed(Cy, bits, workDigits),
      state: { bits, Cx0: Cx, Cy0: Cy, Zx: 0n, Zy: 0n },
    };
  },
};

function backendForDigits(digits) {
  return digits > 56 ? fixedBackend : realBackend;
}

function finalizeOrbit(Zxa, Zya, M, maxIters, cVal, digits, tinyZ, state) {
  const shrink = M * 2 < maxIters && maxIters > 32768;
  return {
    Zx: shrink ? Zxa.slice(0, M) : Zxa.subarray(0, M),
    Zy: shrink ? Zya.slice(0, M) : Zya.subarray(0, M),
    M,
    C: cVal,
    digits,
    tinyZ,
    _state: state,
  };
}

/**
 * @param {*} Cx
 * @param {*} Cy
 * @param {number} maxIters
 * @param {{ escapeR2?: number, digits?: number, scale?: any }} [opts]
 */
export function computeReference(Cx, Cy, maxIters, opts = {}) {
  const escapeR2 = opts.escapeR2 ?? 65536; // |Z| > 256
  const digits = opts.digits ?? digitsForScale(opts.scale ?? 1);
  const backend = backendForDigits(digits);
  const st = backend.init(Cx, Cy, digits);
  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  const res = backend.runOrbit(st, Zxa, Zya, 0, maxIters, escapeR2, null);
  return finalizeOrbit(Zxa, Zya, res.M, maxIters, C(Cx, Cy), digits, res.tinyZ, {
    wide: digits > 56, ...res.state, escapeR2, budget: maxIters,
  });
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
  if (!ref || ref.periodic || !(maxIters > ref.M) || !ref._state) return ref;
  // Escaped early relative to the budget that produced this orbit — nothing to add.
  if (ref.M < (ref._state.budget | 0)) return ref;
  const escapeR2 = opts.escapeR2 ?? ref._state.escapeR2;
  const backend = backendForDigits(ref.digits);
  const st = backend.cloneAndStep(ref._state);
  const Zxa = new Float64Array(maxIters);
  const Zya = new Float64Array(maxIters);
  Zxa.set(ref.Zx);
  Zya.set(ref.Zy);
  const tinyZ = ref.tinyZ ? new Map(ref.tinyZ) : null;
  const res = backend.runOrbit(st, Zxa, Zya, ref.M, maxIters, escapeR2, tinyZ);
  return finalizeOrbit(Zxa, Zya, res.M, maxIters, ref.C, ref.digits, res.tinyZ, {
    wide: ref.digits > 56, ...res.state, escapeR2, budget: maxIters,
  });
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

const _newtonOut = new Float64Array(5);

function refinePeriodicNucleus(seedOrigin, viewAim, p, digits, viewR) {
  const backend = backendForDigits(digits);
  const ctx = backend.initNewton(seedOrigin, viewAim, digits, viewR);
  const maxDist = viewR * 2.5;
  const residLimit = Math.min(1e-22, viewR * 1e-4);

  let converged = false;
  for (let step = 0; step < 6; step++) {
    if (!backend.newtonEval(ctx, p, _newtonOut)) return null;
    const zxh = _newtonOut[0], zyh = _newtonOut[1];
    const dzx = _newtonOut[2], dzy = _newtonOut[3], dzExp = _newtonOut[4];
    if (Math.hypot(zxh, zyh) <= residLimit) {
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
    backend.newtonStep(ctx, sx, sy);

    if (backend.newtonDist(ctx) > maxDist) return null;
    if (stepLen <= ctx.stepTol) {
      converged = true;
      break;
    }
  }
  if (!converged) return null;
  if (!(backend.newtonDist(ctx) <= viewR * 1.5)) return null;

  const orb = backend.buildPeriodicOrbit(ctx, p, residLimit);
  if (!orb) return null;

  return {
    origin: { x: orb.xBd, y: orb.yBd },
    period: p,
    ref: {
      Zx: orb.Zxa,
      Zy: orb.Zya,
      M: p,
      C: C(orb.xBd, orb.yBd),
      digits,
      tinyZ: orb.tinyZ,
      periodic: true,
      _state: { wide: digits > 56, ...orb.state, escapeR2: 65536, budget: p },
    },
  };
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
export function findPeriodicNucleus(seedOrigin, viewAim, ref, digits, maxIters, _opts = {}) {
  if (!ref || ref.periodic || !ref.Zx || ref.M < 32 || maxIters < 16384) return null;
  const budget = ref._state ? ref._state.budget : ref.M;
  if (ref.M < (budget | 0)) return null; // seed escaped early

  const hxN = Math.abs(toNumber(viewAim.hx));
  const hyN = Math.abs(toNumber(viewAim.hy != null ? viewAim.hy : viewAim.hx));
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

  if (digits > 160) return null;
  for (let i = 0; i < candidates.length; i++) {
    const p = candidates[i];
    if (p < 2 || p * 2 > maxIters) continue;
    const found = refinePeriodicNucleus(seedOrigin, viewAim, p, digits, viewR);
    if (found) return found;
  }
  return null;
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
