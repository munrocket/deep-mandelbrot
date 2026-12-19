/**
 * double.js — Zero-allocation IEEE-754 multi-double arithmetic library:
 *   - `Double` (106-bit, 2 × f64, ~31.9 decimal digits, safe orbit <= 26d)
 *   - `Triple` (159-bit, 3 × f64, ~47.8 decimal digits, safe orbit <= 41d)
 *   - `Quad`   (212-bit, 4 × f64, ~63.8 decimal digits, safe orbit <= 56d)
 *
 * Every static arithmetic op, factory, EFT, `frexp`, `toParts`, and instance
 * wrapper supports zero-allocation execution via an optional `out` target
 * (static ops default `out = X` for in-place mutation; instance ops allocate
 * only when `out` is omitted). All constants (`Zero`, `One`, `Two`, `Pi`, `E`,
 * `Log2`) are frozen singletons with zero allocation on access.
 *
 * References:
 *   [1] Joldes, Muller, Popescu — Tight and rigorous error bounds for basic
 *       building blocks of double-word arithmetic (ACM TOMS 2017).
 *   [2] Shewchuk — Adaptive Precision Floating-Point Arithmetic and Fast
 *       Robust Geometric Predicates (Discrete & Computational Geometry 1997).
 *   [3] Dekker — A Floating-Point Technique for Extending the Available
 *       Precision (Numerische Mathematik 1971).
 *   [4] Hida, Li, Bailey — Algorithms for Quad-Double Precision Floating Point
 *       Arithmetic (ARITH-15, 2001).
 *   [5] Lauter — Basic Building Blocks for a Triple-Double Intermediate Format
 *       (INRIA RR-5702, 2005).
 */

type float = number;
type int = number;

/** Shape of a binary fixed-point value (`value = bn * 2^-bits`, e.g. `FixedPoint`). */
export interface FixedPointLike {
  bn: bigint;
  bits: number;
}

/** Veltkamp splitter for IEEE-754 binary64: 2^27 + 1 = 134217729. */
const SPLITTER: float = 134217729.0;
const LOG2_HI: float = 0.6931471805599453;
const LOG2_LO: float = 2.319046813846299e-17;
const LOG10_2: float = Math.LOG10E * Math.LN2;

/** Scratch views for exact IEEE-754 binary64 bit extraction during BigInt conversions. */
const _f64Buf = new ArrayBuffer(8);
const _f64View = new Float64Array(_f64Buf);
const _u32View = new Uint32Array(_f64Buf);
const _isLittleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
const _hiWordIdx = _isLittleEndian ? 1 : 0;
const _loWordIdx = 1 - _hiWordIdx;

/** Zero-alloc scratch for internal `log10Abs()` calls. */
const _frexpTmp = { m: 0.0, e: 0 };

const _hexLeadBits: Record<string, int> = {
  '0': 0, '1': 1, '2': 2, '3': 2, '4': 3, '5': 3, '6': 3, '7': 3,
  '8': 4, '9': 4, a: 4, b: 4, c: 4, d: 4, e: 4, f: 4,
};

function bigIntBitLength(mag: bigint): int {
  if (mag === 0n) return 0;
  const hex = mag.toString(16);
  return ((hex.length - 1) << 2) + _hexLeadBits[hex[0]];
}

function bigIntFixedToF64(value: bigint, fracBits: int): float {
  if (value === 0n) return 0.0;
  const neg = value < 0n;
  const mag = neg ? -value : value;
  const bl = bigIntBitLength(mag);
  const drop = bl > 53 ? bl - 53 : 0;
  const sig = drop > 0 ? mag >> BigInt(drop) : mag;
  const exp = drop - fracBits;
  let scaled: float;
  if (exp >= -1000 && exp <= 1000) {
    scaled = Number(sig) * Math.pow(2, exp);
  } else {
    const half = exp >> 1;
    scaled = Number(sig) * Math.pow(2, half) * Math.pow(2, exp - half);
  }
  return neg ? -scaled : scaled;
}

/** Zero-alloc scratch outputs for `f64ToBigIntParts`. */
let _f64Mant: bigint = 0n;
let _f64Divex: int = 0;

function f64ToBigIntParts(v: float): boolean {
  if (!Number.isFinite(v) || v === 0.0) return false;
  _f64View[0] = v;
  const hi32 = _u32View[_hiWordIdx];
  const lo32 = _u32View[_loWordIdx];
  const expBits = (hi32 >>> 20) & 0x7ff;
  const sign = (hi32 >>> 31) ? -1n : 1n;
  if (expBits === 0) {
    _f64Mant = sign * ((BigInt(hi32 & 0xfffff) << 32n) | BigInt(lo32));
    _f64Divex = 1074;
    return true;
  }
  const exp = expBits - 1023;
  _f64Mant = sign * ((BigInt((hi32 & 0xfffff) | 0x100000) << 32n) | BigInt(lo32));
  _f64Divex = 52 - exp;
  return true;
}

function frexpScalar(v: float, out?: { m: float; e: int }): { m: float; e: int } {
  const dst = out !== undefined ? out : { m: 0.0, e: 0 };
  if (v === 0.0 || !Number.isFinite(v)) {
    dst.m = 0.0;
    dst.e = 0;
    return dst;
  }
  const neg = v < 0.0;
  const a = neg ? -v : v;
  let e = Math.floor(Math.log2(a)) + 1;
  let m = a * Math.pow(2.0, -e);
  if (m >= 1.0) { m *= 0.5; e += 1; }
  else if (m < 0.5) { m *= 2.0; e -= 1; }
  dst.m = neg ? -m : m;
  dst.e = e;
  return dst;
}

function log10AbsScalar(v: float): float {
  const a = Math.abs(v);
  if (!(a > 0.0)) return -Infinity;
  frexpScalar(a, _frexpTmp);
  return (Math.log2(_frexpTmp.m) + _frexpTmp.e) * LOG10_2;
}

function negLog10AbsScalar(v: float): float | null {
  const lg = -log10AbsScalar(v);
  if (!Number.isFinite(lg)) return null;
  const nearest = Math.round(lg);
  return Math.abs(lg - nearest) < 1e-9 ? nearest : lg;
}

/** Shared exact round-half-even decimal/scientific formatter for Double, Triple, and Quad. */
function formatExactBigInt(bn: bigint, bits: int, d: int, forceScientific: boolean): string {
  if (bn === 0n) return '0';
  const neg = bn < 0n;
  const mag = neg ? -bn : bn;
  const bl = bigIntBitLength(mag);
  let exp10 = Math.floor((bl - 1 - bits) * LOG10_2);
  const pow10 = (n: int): bigint => 10n ** BigInt(n);
  const hiBound = pow10(d);
  const loBound = pow10(d - 1);

  const shiftHalfEven = (k: bigint, sh: int): bigint => {
    if (sh <= 0) return sh === 0 ? k : (k << BigInt(-sh));
    const s = BigInt(sh);
    const q = k >> s;
    const half = 1n << BigInt(sh - 1);
    const rem = k & ((1n << s) - 1n);
    return (rem > half || (rem === half && (q & 1n) === 1n)) ? q + 1n : q;
  };
  const divHalfEven = (num: bigint, den: bigint): bigint => {
    const q = num / den;
    const rem = num - q * den;
    const twice = rem << 1n;
    return (twice > den || (twice === den && (q & 1n) === 1n)) ? q + 1n : q;
  };
  const computeScaled = (e10: int): bigint => {
    const p = d - 1 - e10;
    if (p >= 0) return shiftHalfEven(mag * pow10(p), bits);
    return divHalfEven(mag, pow10(-p) << BigInt(bits));
  };

  let scaled = computeScaled(exp10);
  if (scaled >= hiBound) {
    exp10 += 1;
    scaled = computeScaled(exp10);
    if (scaled >= hiBound) { exp10 += 1; scaled = loBound; }
  } else if (scaled < loBound) {
    exp10 -= 1;
    scaled = computeScaled(exp10);
    if (scaled >= hiBound) { exp10 += 1; scaled = loBound; }
  }

  const trimmed = scaled.toString().replace(/0+$/, '') || '0';
  const sign = neg ? '-' : '';
  if (forceScientific || exp10 < -300 || exp10 >= 300) {
    const mant = trimmed.length > 1 ? `${trimmed[0]}.${trimmed.slice(1)}` : trimmed;
    return `${sign}${mant}e${exp10}`;
  }
  const dotPos = exp10 + 1;
  if (dotPos <= 0) return `${sign}0.${'0'.repeat(-dotPos)}${trimmed}`;
  if (dotPos >= trimmed.length) return `${sign}${trimmed}${'0'.repeat(dotPos - trimmed.length)}`;
  return `${sign}${trimmed.slice(0, dotPos)}.${trimmed.slice(dotPos)}`;
}

/** Convert 2..4 f64 limbs to exact scaled BigInt `(bn, bits)` for formatting. */
function limbsToExactBigInt(x0: float, x1: float, x2: float, x3: float): { bn: bigint; bits: int } {
  const m0 = f64ToBigIntParts(x0) ? _f64Mant : 0n, d0 = _f64Divex;
  const m1 = f64ToBigIntParts(x1) ? _f64Mant : 0n, d1 = _f64Divex;
  const m2 = f64ToBigIntParts(x2) ? _f64Mant : 0n, d2 = _f64Divex;
  const m3 = f64ToBigIntParts(x3) ? _f64Mant : 0n, d3 = _f64Divex;
  let bits = m0 !== 0n ? d0 : 0;
  if (m1 !== 0n && d1 > bits) bits = d1;
  if (m2 !== 0n && d2 > bits) bits = d2;
  if (m3 !== 0n && d3 > bits) bits = d3;
  if (bits < 0) bits = 0;
  let bn = 0n;
  if (m0 !== 0n) bn += bits > d0 ? (m0 << BigInt(bits - d0)) : m0;
  if (m1 !== 0n) bn += bits > d1 ? (m1 << BigInt(bits - d1)) : m1;
  if (m2 !== 0n) bn += bits > d2 ? (m2 << BigInt(bits - d2)) : m2;
  if (m3 !== 0n) bn += bits > d3 ? (m3 << BigInt(bits - d3)) : m3;
  return { bn, bits };
}

/** Parse decimal/scientific string to exact scaled BigInt `(bn, bits)` with >= `precDigits` decimal digits. */
function parseDecimalToBigIntFixed(str: string, precDigits: int): { kind: int; sign: int; bn: bigint; bits: int } {
  const s = str.trim();
  const m = /^([+-]?)(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:[eE]([+-]?\d+))?$/.exec(s);
  if (!m) {
    if (s.includes('Infinity')) return { kind: 2, sign: s[0] === '-' ? -1 : 1, bn: 0n, bits: 0 };
    return { kind: 3, sign: 1, bn: 0n, bits: 0 };
  }
  const neg = m[1] === '-';
  const sign = neg ? -1 : 1;
  const intPart = m[2] || '';
  const fracPart = m[3] || m[4] || '';
  const exp10 = m[5] ? parseInt(m[5], 10) : 0;
  const rawDigits = (intPart + fracPart).replace(/^0+/, '');
  if (!rawDigits) return { kind: 1, sign, bn: 0n, bits: 0 };

  const decExp = exp10 - fracPart.length;
  const mag10 = decExp + rawDigits.length - 1;
  if (mag10 < -308) return { kind: 1, sign, bn: 0n, bits: 0 };
  if (mag10 > 308) return { kind: 2, sign, bn: 0n, bits: 0 };

  const bits = Math.max(64, Math.ceil((precDigits - mag10) * 3.321928094887362) + 16);
  const decInt = BigInt(rawDigits);
  let mag: bigint;
  if (decExp >= 0) {
    mag = (decInt * (10n ** BigInt(decExp))) << BigInt(bits);
  } else {
    const den = 10n ** BigInt(-decExp);
    const num = decInt << BigInt(bits);
    const q = num / den;
    const rem = num - q * den;
    const twice = rem << 1n;
    mag = (twice > den || (twice === den && (q & 1n) === 1n)) ? q + 1n : q;
  }
  return { kind: 0, sign, bn: neg ? -mag : mag, bits };
}

/* Standalone Error-Free Transformations (pass `out` for zero allocations) */

/** Knuth / Moller TwoSum (Algorithm 2 from [1]): exact a + b = hi + lo. */
export function twoSum(a: float, b: float, out?: { hi: float; lo: float }): { hi: float; lo: float } {
  const s = a + b;
  const b1 = s - a;
  const lo = (b - b1) + (a - (s - b1));
  if (out !== undefined) {
    out.hi = s;
    out.lo = lo;
    return out;
  }
  return { hi: s, lo };
}

/** Dekker TwoProd (Algorithm 4.7 from [2]): exact a * b = hi + lo. */
export function twoProd(a: float, b: float, out?: { hi: float; lo: float }): { hi: float; lo: float } {
  let t = SPLITTER * a;
  const ah = t + (a - t), al = a - ah;
  t = SPLITTER * b;
  const bh = t + (b - t), bl = b - bh;
  t = a * b;
  const lo = ((ah * bh - t) + ah * bl + al * bh) + al * bl;
  if (out !== undefined) {
    out.hi = t;
    out.lo = lo;
    return out;
  }
  return { hi: t, lo };
}

/** Specialized Dekker OneSqr: exact a * a = hi + lo (1 split instead of 2). */
export function oneSqr(a: float, out?: { hi: float; lo: float }): { hi: float; lo: float } {
  let t = SPLITTER * a;
  const ah = t + (a - t), al = a - ah;
  t = a * a;
  const hl = al * ah;
  const lo = ((ah * ah - t) + hl + hl) + al * al;
  if (out !== undefined) {
    out.hi = t;
    out.lo = lo;
    return out;
  }
  return { hi: t, lo };
}

/** Padé [16/16] coefficients for exp(x) on [-ln(2)/2, ln(2)/2]. */
const EXP_PADE_COEF: readonly float[] = [
  1, 272, 36720, 3255840, 211629600, 10666131840, 430200650880, 14135164243200,
  381649434566400, 8481098545920000, 154355993535744030, 2273242813890047700,
  26521166162050560000, 236650405753681870000, 1.5213240369879552e+21,
  6.288139352883548e+21, 1.2576278705767096e+22,
];

// ============================================================================
// Double — Zero-allocation 106-bit IEEE-754 double-double (2 × f64, ~31.9 digits)
// ============================================================================

export class Double {
  /** Safe decimal digit budget for Mandelbrot reference orbits (leaves >= 20 guard bits). */
  static get MAX_ORBIT_DIGITS(): int { return 26; }
  /** Full decimal precision (~106 bits * log10(2)). */
  static get DIGITS(): int { return 31; }

  hi: float;
  lo: float;

  /** Monomorphic constructor: `new Double(hi = 0, lo = 0)`. */
  constructor(hi: float = 0.0, lo: float = 0.0) {
    this.hi = hi;
    this.lo = lo;
  }

  /* In-place mutators (zero-allocation helpers) */

  set(hi: float, lo: float = 0.0): this {
    this.hi = hi;
    this.lo = lo;
    return this;
  }

  copy(X: Double): this {
    this.hi = X.hi;
    this.lo = X.lo;
    return this;
  }

  /* Static factories & conversions in (pass `out` for zero allocations) */

  static clone(X: Double, out?: Double): Double {
    return out !== undefined ? out.set(X.hi, X.lo) : new Double(X.hi, X.lo);
  }

  static fromNumber(x: float, out?: Double): Double {
    return out !== undefined ? out.set(x, 0.0) : new Double(x, 0.0);
  }

  static fromParts(hi: float, lo: float, out?: Double): Double {
    const s = hi + lo;
    const e = lo - (s - hi);
    return out !== undefined ? out.set(s, e) : new Double(s, e);
  }

  static fromSum(a: float, b: float, out?: Double): Double {
    const s = a + b;
    const b1 = s - a;
    const e = (b - b1) + (a - (s - b1));
    return out !== undefined ? out.set(s, e) : new Double(s, e);
  }

  static fromMul(a: float, b: float, out?: Double): Double {
    let t = SPLITTER * a;
    const ah = t + (a - t), al = a - ah;
    t = SPLITTER * b;
    const bh = t + (b - t), bl = b - bh;
    t = a * b;
    const e = ((ah * bh - t) + ah * bl + al * bh) + al * bl;
    return out !== undefined ? out.set(t, e) : new Double(t, e);
  }

  static fromSqr(a: float, out?: Double): Double {
    let t = SPLITTER * a;
    const ah = t + (a - t), al = a - ah;
    t = a * a;
    const hl = al * ah;
    const e = ((ah * ah - t) + hl + hl) + al * al;
    return out !== undefined ? out.set(t, e) : new Double(t, e);
  }

  /** Exact binary conversion from fixed-point BigInt (`bn * 2^-bits`) to 106-bit Double. */
  static fromBigIntFixed(bn: bigint, bits: int, out?: Double): Double {
    const dst = out !== undefined ? out : new Double(0.0, 0.0);
    if (bn === 0n) return dst.set(0.0, 0.0);
    const hi = bigIntFixedToF64(bn, bits);
    if (!Number.isFinite(hi) || hi === 0.0) return dst.set(hi, 0.0);
    if (!f64ToBigIntParts(hi)) return dst.set(hi, 0.0);
    const hiMant = _f64Mant;
    const hiDivex = _f64Divex;
    const maxDivex = bits > hiDivex ? bits : hiDivex;
    const vScaled = maxDivex > bits ? (bn << BigInt(maxDivex - bits)) : bn;
    const hiScaled = maxDivex > hiDivex ? (hiMant << BigInt(maxDivex - hiDivex)) : hiMant;
    const diff = vScaled - hiScaled;
    const lo = diff === 0n ? 0.0 : bigIntFixedToF64(diff, maxDivex);
    const s = hi + lo;
    return dst.set(s, lo - (s - hi));
  }

  /** Direct conversion from `FixedPoint` (`{ bn, bits }`), `Double`, `Triple`, `Quad`, `number`, or `string`. */
  static fromFixedPoint(v: any, out?: Double): Double {
    if (v instanceof Double) return Double.clone(v, out);
    if (typeof v === 'number') return Double.fromNumber(v, out);
    if (typeof v === 'string') return Double.fromString(v, out);
    if (v && typeof v.x0 === 'number' && typeof v.x1 === 'number') return Double.fromParts(v.x0, v.x1, out);
    return Double.fromBigIntFixed(v.bn, v.bits, out);
  }

  /** Coerce `Double | Triple | Quad | FixedPointLike | number | bigint | string` into a `Double`. */
  static from(v: any, out?: Double): Double {
    if (v instanceof Double) return out !== undefined ? out.copy(v) : v;
    if (typeof v === 'number') return Double.fromNumber(v, out);
    if (typeof v === 'bigint') return Double.fromBigIntFixed(v, 0, out);
    if (typeof v === 'string') return Double.fromString(v, out);
    if (v && typeof v.bn === 'bigint' && typeof v.bits === 'number') {
      return Double.fromBigIntFixed(v.bn, v.bits, out);
    }
    if (v && typeof v.x0 === 'number' && typeof v.x1 === 'number') {
      return Double.fromParts(v.x0, v.x1, out);
    }
    return Double.fromString(String(v), out);
  }

  /** Parse decimal / scientific string into a 106-bit Double (up to ~31.9 digits). */
  static fromString(s: string, out?: Double): Double {
    const dst = out !== undefined ? out : new Double(0.0, 0.0);
    s = s.trim();
    const first = s[0];
    const isPositive = first !== '-';
    if (first === '+' || first === '-') s = s.slice(1);
    if (s.includes('Infinity')) {
      const inf = isPositive ? Infinity : -Infinity;
      return dst.set(inf, inf);
    }
    const rex = /^(\d*\.?\d+)(?:[eE]([-+]?\d+))?/.exec(s);
    if (!rex) return dst.set(NaN, NaN);

    const digits = rex[1].replace('.', '');
    const exp = rex[2] !== undefined ? parseInt(rex[2], 10) : 0;
    let dotId = rex[0].indexOf('.');
    if (dotId === -1) dotId = digits.length;
    if (exp + dotId - 1 < -308) return dst.set(isPositive ? 0.0 : -0.0, 0.0);
    if (exp + dotId - 1 > 308) {
      const inf = isPositive ? Infinity : -Infinity;
      return dst.set(inf, inf);
    }

    dst.set(0.0, 0.0);
    for (let i = 0; i < digits.length; i += 15) {
      const nextDigs = digits.slice(i, i + 15);
      _strTmp.set(10.0, 0.0);
      Double.powN(_strTmp, exp + dotId - i - nextDigs.length);
      Double.add(dst, Double.mul1(_strTmp, parseInt(nextDigs, 10)));
    }
    return isPositive ? dst : Double.neg(dst);
  }

  /* Conversions out & deep-zoom utilities */

  toNumber(): float {
    return this.hi + this.lo;
  }

  toParts(out?: float[]): float[] {
    if (out !== undefined) {
      out[0] = this.hi;
      out[1] = this.lo;
      return out;
    }
    return [this.hi, this.lo];
  }

  /** Convert this 106-bit Double to binary fixed-point BigInt (`round(this * 2^bits)`). */
  toBigIntFixed(bits: int): bigint {
    let acc = 0n;
    if (f64ToBigIntParts(this.hi)) {
      const delta = bits - _f64Divex;
      acc += delta === 0 ? _f64Mant : (delta > 0 ? (_f64Mant << BigInt(delta)) : (_f64Mant >> BigInt(-delta)));
    }
    if (f64ToBigIntParts(this.lo)) {
      const delta = bits - _f64Divex;
      acc += delta === 0 ? _f64Mant : (delta > 0 ? (_f64Mant << BigInt(delta)) : (_f64Mant >> BigInt(-delta)));
    }
    return acc;
  }

  /** Split `this = m * 2^e` with `|m| in [0.5, 1)` (pass `out` for zero allocation). */
  frexp(out?: { m: float; e: int }): { m: float; e: int } {
    return frexpScalar(this.hi + this.lo, out);
  }

  /** Base-10 logarithm of `|this|` (zero allocation, returns `-Infinity` for 0). */
  log10Abs(): float {
    return log10AbsScalar(this.hi + this.lo);
  }

  /** `-log10(|this|)` snapped to nearest integer when within `1e-9` (zero allocation, null if zero). */
  negLog10Abs(): float | null {
    return negLog10AbsScalar(this.hi + this.lo);
  }

  /** Exact `(a - b) / (scaleM * 2^scaleE)` as f64 without catastrophic cancellation (zero allocation). */
  static deltaDivScale(a: Double, b: Double, scaleM: float, scaleE: int): float {
    const dh = a.hi - b.hi;
    const d = dh + (a.lo - b.lo);
    if (d === 0.0) return 0.0;
    return (d / scaleM) * Math.pow(2, -scaleE);
  }

  /** Exact round-half-even decimal/scientific formatter matching `FixedPoint`. */
  privateFormat(digits: int | undefined, forceScientific: boolean): string {
    if (Number.isNaN(this.hi)) return 'NaN';
    if (!Number.isFinite(this.hi)) return this.hi > 0 ? 'Infinity' : '-Infinity';
    if (this.hi === 0.0 && this.lo === 0.0) return '0';
    const { bn, bits } = limbsToExactBigInt(this.hi, this.lo, 0.0, 0.0);
    const d = digits !== undefined ? Math.max(1, Math.min(34, digits | 0)) : (this.lo === 0.0 ? 16 : 31);
    return formatExactBigInt(bn, bits, d, forceScientific);
  }

  toScientific(digits?: int): string {
    return this.privateFormat(digits, true);
  }

  toExponential(precision?: int): string {
    return this.privateFormat(precision !== undefined ? precision + 1 : undefined, true);
  }

  toString(digits?: int): string {
    return this.privateFormat(digits, false);
  }

  /* Significant-digit rounded ops (exact mirror of FixedPoint protocol) */

  static roundToDigits(X: Double, _digits?: int, out?: Double): Double {
    return Double.clone(X, out);
  }

  static trimToDigits(X: Double, digits: int, out?: Double): Double {
    if (X.hi === 0.0 && X.lo === 0.0) return out !== undefined ? out.set(0.0, 0.0) : new Double(0.0, 0.0);
    return Double.fromString(X.toString(Math.max(2, Math.min(31, digits | 0))), out);
  }

  static addRounded(a: Double, b: Double, _digits?: int, out?: Double): Double {
    return Double.add(a, b, out !== undefined ? out : new Double());
  }

  static subRounded(a: Double, b: Double, _digits?: int, out?: Double): Double {
    return Double.sub(a, b, out !== undefined ? out : new Double());
  }

  static mulRounded(a: Double, b: Double, _digits?: int, out?: Double): Double {
    return Double.mul(a, b, out !== undefined ? out : new Double());
  }

  static divRounded(a: Double, b: Double, _digits?: int, out?: Double): Double {
    return Double.div(a, b, out !== undefined ? out : new Double());
  }

  /* Zero-allocation static arithmetic (`out` defaults to `X` for in-place mutation) */

  /** AccurateDWPlusDW (Algorithm 6 from [1]): out <- X + Y. */
  static add(X: Double, Y: Double, out: Double = X): Double {
    const xh = X.hi, xl = X.lo, yh = Y.hi, yl = Y.lo;
    const sh = xh + yh;
    const sb = sh - xh;
    const sl = (yh - sb) + (xh - (sh - sb));
    const eh = xl + yl;
    const eb = eh - xl;
    const el = (yl - eb) + (xl - (eh - eb));
    let c = sl + eh;
    const vh = sh + c;
    const vl = c - (vh - sh);
    c = vl + el;
    const rh = vh + c;
    out.hi = rh;
    out.lo = c - (rh - vh);
    return out;
  }

  /** AccurateDWPlusDW with negated Y: out <- X - Y. */
  static sub(X: Double, Y: Double, out: Double = X): Double {
    const xh = X.hi, xl = X.lo, yh = -Y.hi, yl = -Y.lo;
    const sh = xh + yh;
    const sb = sh - xh;
    const sl = (yh - sb) + (xh - (sh - sb));
    const eh = xl + yl;
    const eb = eh - xl;
    const el = (yl - eb) + (xl - (eh - eb));
    let c = sl + eh;
    const vh = sh + c;
    const vl = c - (vh - sh);
    c = vl + el;
    const rh = vh + c;
    out.hi = rh;
    out.lo = c - (rh - vh);
    return out;
  }

  /** SloppyDWPlusDW (Algorithm 5 from [1], 11 FLOPs, rel err <= 3*u^2): out <- X + Y. */
  static fastAdd(X: Double, Y: Double, out: Double = X): Double {
    const xh = X.hi, yh = Y.hi;
    const sh = xh + yh;
    const sb = sh - xh;
    const sl = ((yh - sb) + (xh - (sh - sb))) + (X.lo + Y.lo);
    const rh = sh + sl;
    out.hi = rh;
    out.lo = sl - (rh - sh);
    return out;
  }

  /** SloppyDWPlusDW with negated Y: out <- X - Y. */
  static fastSub(X: Double, Y: Double, out: Double = X): Double {
    const xh = X.hi, nyh = -Y.hi;
    const sh = xh + nyh;
    const sb = sh - xh;
    const sl = ((nyh - sb) + (xh - (sh - sb))) + (X.lo - Y.lo);
    const rh = sh + sl;
    out.hi = rh;
    out.lo = sl - (rh - sh);
    return out;
  }

  /** DWTimesDW1 (Algorithm 10 from [1]): out <- X * Y. */
  static mul(X: Double, Y: Double, out: Double = X): Double {
    const xh = X.hi, xl = X.lo, yh = Y.hi, yl = Y.lo;
    let t = SPLITTER * xh;
    const ah = t + (xh - t), al = xh - ah;
    t = SPLITTER * yh;
    const bh = t + (yh - t), bl = yh - bh;
    const ph = xh * yh;
    const pl = (((ah * bh - ph) + ah * bl + al * bh) + al * bl) + (xh * yl + xl * yh);
    const rh = ph + pl;
    out.hi = rh;
    out.lo = pl - (rh - ph);
    return out;
  }

  /** Dekker division (div2 from [3]): out <- X / Y. */
  static div(X: Double, Y: Double, out: Double = X): Double {
    const xh = X.hi, xl = X.lo, yh = Y.hi, yl = Y.lo;
    const s = xh / yh;
    let t = SPLITTER * s;
    const ah = t + (s - t), al = s - ah;
    t = SPLITTER * yh;
    const bh = t + (yh - t), bl = yh - bh;
    const th = s * yh;
    const tl = ((ah * bh - th) + ah * bl + al * bh) + al * bl;
    const e = ((((xh - th) - tl) + xl) - s * yl) / yh;
    const rh = s + e;
    out.hi = rh;
    out.lo = e - (rh - s);
    return out;
  }

  /** DWPlusFP (Algorithm 4 from [1]): out <- X + f. */
  static add1(X: Double, f: float, out: Double = X): Double {
    const xh = X.hi;
    const sh = xh + f;
    const sb = sh - xh;
    const sl = ((f - sb) + (xh - (sh - sb))) + X.lo;
    const rh = sh + sl;
    out.hi = rh;
    out.lo = sl - (rh - sh);
    return out;
  }

  /** DWPlusFP with negated f: out <- X - f. */
  static sub1(X: Double, f: float, out: Double = X): Double {
    const xh = X.hi, nf = -f;
    const sh = xh + nf;
    const sb = sh - xh;
    const sl = ((nf - sb) + (xh - (sh - sb))) + X.lo;
    const rh = sh + sl;
    out.hi = rh;
    out.lo = sl - (rh - sh);
    return out;
  }

  /** DWTimesFP1 (Algorithm 7 from [1]): out <- X * f. */
  static mul1(X: Double, f: float, out: Double = X): Double {
    const xh = X.hi;
    let t = SPLITTER * xh;
    const ah = t + (xh - t), al = xh - ah;
    t = SPLITTER * f;
    const bh = t + (f - t), bl = f - bh;
    const ch = xh * f;
    const cLo = ((ah * bh - ch) + ah * bl + al * bh) + al * bl;
    let cl = X.lo * f;
    const th = ch + cl;
    const tl = cl - (th - ch);
    cl = tl + cLo;
    const rh = th + cl;
    out.hi = rh;
    out.lo = cl - (rh - th);
    return out;
  }

  /** DWDivFP1 (Algorithm 13 from [1]): out <- X / f. */
  static div1(X: Double, f: float, out: Double = X): Double {
    const xh = X.hi, xl = X.lo;
    const th = xh / f;
    let t = SPLITTER * th;
    const ah = t + (th - t), al = th - ah;
    t = SPLITTER * f;
    const bh = t + (f - t), bl = f - bh;
    const ph = th * f;
    const pl = ((ah * bh - ph) + ah * bl + al * bh) + al * bl;
    const dh = xh - ph;
    const db = dh - xh;
    const dl = (-ph - db) + (xh - (dh - db));
    const tl = (dh + (dl + (xl - pl))) / f;
    const rh = th + tl;
    out.hi = rh;
    out.lo = tl - (rh - th);
    return out;
  }

  /** Unary ops (`out` defaults to `X`, zero allocations). */
  static abs(X: Double, out: Double = X): Double {
    if (X.hi < 0.0) { out.hi = -X.hi; out.lo = -X.lo; }
    else if (out !== X) { out.hi = X.hi; out.lo = X.lo; }
    return out;
  }

  static neg(X: Double, out: Double = X): Double {
    out.hi = -X.hi;
    out.lo = -X.lo;
    return out;
  }

  static inv(X: Double, out: Double = X): Double {
    const xh = X.hi;
    const s = 1.0 / xh;
    Double.mul1(X, s, _invTmp);
    const zl = (1.0 - _invTmp.hi - _invTmp.lo) / xh;
    const rh = s + zl;
    out.hi = rh;
    out.lo = zl - (rh - s);
    return out;
  }

  /** Specialized square out <- X^2 (1 Veltkamp split, zero allocations). */
  static sqr(X: Double, out: Double = X): Double {
    const xh = X.hi;
    const t = SPLITTER * xh;
    const ah = t + (xh - t), al = xh - ah;
    const ph = xh * xh;
    const hl = al * ah;
    const c = xh * X.lo;
    const pl = (((ah * ah - ph) + hl + hl) + al * al) + (c + c);
    const rh = ph + pl;
    out.hi = rh;
    out.lo = pl - (rh - ph);
    return out;
  }

  static sqrt(X: Double, out: Double = X): Double {
    const xh = X.hi, xl = X.lo;
    if (xh === 0.0 && xl === 0.0) return out.set(0.0, 0.0);
    const s = Math.sqrt(xh);
    const t = SPLITTER * s;
    const ah = t + (s - t), al = s - ah;
    const th = s * s;
    const hl = al * ah;
    const tl = ((ah * ah - th) + hl + hl) + al * al;
    const e = (xh - th - tl + xl) * 0.5 / s;
    const rh = s + e;
    out.hi = rh;
    out.lo = e - (rh - s);
    return out;
  }

  /** Exact multiplication by 2^n (no 32-bit shift overflow for |n| >= 31). */
  static mulPow2(X: Double, n: int, out: Double = X): Double {
    if (n === 0) return out === X ? out : out.copy(X);
    if (n >= -1000 && n <= 1000) {
      const c = Math.pow(2, n);
      out.hi = X.hi * c;
      out.lo = X.lo * c;
    } else {
      const half = n >> 1;
      const c1 = Math.pow(2, half);
      const c2 = Math.pow(2, n - half);
      out.hi = X.hi * c1 * c2;
      out.lo = X.lo * c1 * c2;
    }
    return out;
  }

  /** Binary exponentiation out <- X^n in O(log |n|) multiplications (zero allocations). */
  static powN(X: Double, n: int, out: Double = X): Double {
    if (n === 0) return out.set(1.0, 0.0);
    if (n === 1) return out === X ? out : out.copy(X);
    const isPositive = n > 0;
    let e = isPositive ? n : -n;
    _powBase.copy(X);
    _powAcc.set(1.0, 0.0);
    while (e > 0) {
      if ((e & 1) !== 0) Double.mul(_powAcc, _powBase);
      e = Math.floor(e / 2);
      if (e > 0) Double.sqr(_powBase);
    }
    out.hi = _powAcc.hi;
    out.lo = _powAcc.lo;
    return isPositive ? out : Double.inv(out);
  }

  /**
   * Fused zero-allocation 106-bit complex Mandelbrot step:
   *   (zx + i*zy) <- (zx + i*zy)^2 + (cx + i*cy)
   * Splits zx.hi and zy.hi once each (2 Veltkamp splits instead of 4) and keeps
   * all intermediate EFT values in scalar registers.
   */
  static csqrAdd(zx: Double, zy: Double, cx: Double, cy: Double): void {
    const xh = zx.hi, xl = zx.lo, yh = zy.hi, yl = zy.lo;
    let t = SPLITTER * xh;
    const axh = t + (xh - t), axl = xh - axh;
    t = SPLITTER * yh;
    const ayh = t + (yh - t), ayl = yh - ayh;

    const x2h = xh * xh;
    const xhl = axl * axh;
    const x2l = (((axh * axh - x2h) + xhl + xhl) + axl * axl) + 2.0 * xh * xl;
    const xxh = x2h + x2l, xxl = x2l - (xxh - x2h);

    const y2h = yh * yh;
    const yhl = ayl * ayh;
    const y2l = (((ayh * ayh - y2h) + yhl + yhl) + ayl * ayl) + 2.0 * yh * yl;
    const yyh = y2h + y2l, yyl = y2l - (yyh - y2h);

    const xyh0 = xh * yh;
    const xyl0 = (((axh * ayh - xyh0) + axh * ayl + axl * ayh) + axl * ayl) + (xh * yl + xl * yh);
    const xyth = xyh0 + xyl0;
    const xyh = xyth * 2.0, xyl = (xyl0 - (xyth - xyh0)) * 2.0;

    let sh = xxh - yyh, sb = sh - xxh;
    let sl = ((-yyh - sb) + (xxh - (sh - sb))) + (xxl - yyl);
    let nxh = sh + sl, nxl = sl - (nxh - sh);
    sh = nxh + cx.hi; sb = sh - nxh;
    sl = ((cx.hi - sb) + (nxh - (sh - sb))) + (nxl + cx.lo);
    nxh = sh + sl; nxl = sl - (nxh - sh);

    sh = xyh + cy.hi; sb = sh - xyh;
    sl = ((cy.hi - sb) + (xyh - (sh - sb))) + (xyl + cy.lo);
    const nyh = sh + sl, nyl = sl - (nyh - sh);

    zx.hi = nxh; zx.lo = nxl;
    zy.hi = nyh; zy.lo = nyl;
  }

  /* Elementary functions (`out` defaults to `X`, zero allocations via scratch regs) */

  static exp(X: Double, out: Double = X): Double {
    if (X.hi === 0.0 && X.lo === 0.0) return out.set(1.0, 0.0);
    if (X.hi === 1.0 && X.lo === 0.0) return out.set(2.718281828459045, 1.4456468917292502e-16);
    const n = Math.floor(X.hi / LOG2_HI + 0.5);
    _expTmp.set(LOG2_HI, LOG2_LO);
    Double.sub(X, Double.mul1(_expTmp, n), _expArg);
    _expU.set(1.0, 0.0);
    _expV.set(1.0, 0.0);
    for (let i = 0; i < EXP_PADE_COEF.length; i++) {
      Double.add1(Double.mul(_expU, _expArg), EXP_PADE_COEF[i]);
    }
    for (let i = 0; i < EXP_PADE_COEF.length; i++) {
      Double.add1(Double.mul(_expV, _expArg), EXP_PADE_COEF[i] * ((i & 1) ? -1 : 1));
    }
    Double.div(_expU, _expV);
    Double.mulPow2(_expU, n, out);
    return out;
  }

  static ln(X: Double, out: Double = X): Double {
    if (X.hi < 0.0 || (X.hi === 0.0 && X.lo <= 0.0)) return out.set(-Infinity, -Infinity);
    if (X.hi === 1.0 && X.lo === 0.0) return out.set(0.0, 0.0);
    const z0 = Math.log(X.hi);
    _lnZ.set(z0, 0.0);
    _lnE.set(-z0, 0.0);
    Double.exp(_lnE);
    Double.mul(X, _lnE, out);
    Double.add(out, _lnZ);
    Double.sub1(out, 1.0);
    return out;
  }

  static sinh(X: Double, out: Double = X): Double {
    Double.exp(X, out);
    Double.inv(out, _hypTmp);
    return Double.mulPow2(Double.sub(out, _hypTmp), -1);
  }

  static cosh(X: Double, out: Double = X): Double {
    Double.exp(X, out);
    Double.inv(out, _hypTmp);
    return Double.mulPow2(Double.add(out, _hypTmp), -1);
  }

  static pow(base: Double, exp: Double, out: Double = base): Double {
    Double.ln(base, out);
    Double.mul(out, exp);
    return Double.exp(out);
  }

  /* Comparisons (identical signature on Double, Triple, Quad, FixedPoint) */

  static isZero(X: Double): boolean { return X.hi === 0.0 && X.lo === 0.0; }
  static cmp(X: Double, Y: Double): int {
    if (X.hi !== Y.hi) return X.hi < Y.hi ? -1 : 1;
    if (X.lo !== Y.lo) return X.lo < Y.lo ? -1 : 1;
    return 0;
  }
  static eq(X: Double, Y: Double): boolean { return X.hi === Y.hi && X.lo === Y.lo; }
  static ne(X: Double, Y: Double): boolean { return X.hi !== Y.hi || X.lo !== Y.lo; }
  static gt(X: Double, Y: Double): boolean { return X.hi > Y.hi || (X.hi === Y.hi && X.lo > Y.lo); }
  static lt(X: Double, Y: Double): boolean { return X.hi < Y.hi || (X.hi === Y.hi && X.lo < Y.lo); }
  static ge(X: Double, Y: Double): boolean { return X.hi > Y.hi || (X.hi === Y.hi && X.lo >= Y.lo); }
  static le(X: Double, Y: Double): boolean { return X.hi < Y.hi || (X.hi === Y.hi && X.lo <= Y.lo); }

  /* Frozen zero-allocation singleton constants */

  static get Zero(): Double { return _D_ZERO; }
  static get One(): Double { return _D_ONE; }
  static get Two(): Double { return _D_TWO; }
  static get Pi(): Double { return _D_PI; }
  static get E(): Double { return _D_E; }
  static get Log2(): Double { return _D_LOG2; }

  /* Instance wrappers (non-mutating by default; pass `out` for zero allocations) */

  isZero(): boolean { return this.hi === 0.0 && this.lo === 0.0; }
  add(other: Double | float, out?: Double): Double {
    const dst = out !== undefined ? out : new Double();
    return other instanceof Double ? Double.add(this, other, dst) : Double.add1(this, other, dst);
  }
  sub(other: Double | float, out?: Double): Double {
    const dst = out !== undefined ? out : new Double();
    return other instanceof Double ? Double.sub(this, other, dst) : Double.sub1(this, other, dst);
  }
  mul(other: Double | float, out?: Double): Double {
    const dst = out !== undefined ? out : new Double();
    return other instanceof Double ? Double.mul(this, other, dst) : Double.mul1(this, other, dst);
  }
  div(other: Double | float, out?: Double): Double {
    const dst = out !== undefined ? out : new Double();
    return other instanceof Double ? Double.div(this, other, dst) : Double.div1(this, other, dst);
  }
  cmp(other: Double | float): int {
    return other instanceof Double
      ? Double.cmp(this, other)
      : (this.hi !== other ? (this.hi < other ? -1 : 1) : (this.lo !== 0.0 ? (this.lo < 0.0 ? -1 : 1) : 0));
  }
  eq(other: Double | float): boolean { return this.cmp(other) === 0; }
  ne(other: Double | float): boolean { return this.cmp(other) !== 0; }
  gt(other: Double | float): boolean { return this.cmp(other) > 0; }
  lt(other: Double | float): boolean { return this.cmp(other) < 0; }
  ge(other: Double | float): boolean { return this.cmp(other) >= 0; }
  le(other: Double | float): boolean { return this.cmp(other) <= 0; }
  abs(out?: Double): Double { return Double.abs(this, out !== undefined ? out : new Double()); }
  neg(out?: Double): Double { return Double.neg(this, out !== undefined ? out : new Double()); }
  inv(out?: Double): Double { return Double.inv(this, out !== undefined ? out : new Double()); }
  sqr(out?: Double): Double { return Double.sqr(this, out !== undefined ? out : new Double()); }
  sqrt(out?: Double): Double { return Double.sqrt(this, out !== undefined ? out : new Double()); }
  mulPow2(n: int, out?: Double): Double { return Double.mulPow2(this, n, out !== undefined ? out : new Double()); }
  powN(n: int, out?: Double): Double { return Double.powN(this, n, out !== undefined ? out : new Double()); }
  exp(out?: Double): Double { return Double.exp(this, out !== undefined ? out : new Double()); }
  ln(out?: Double): Double { return Double.ln(this, out !== undefined ? out : new Double()); }
  sinh(out?: Double): Double { return Double.sinh(this, out !== undefined ? out : new Double()); }
  cosh(out?: Double): Double { return Double.cosh(this, out !== undefined ? out : new Double()); }
  pow(exp: Double, out?: Double): Double { return Double.pow(this, exp, out !== undefined ? out : new Double()); }
}

/** Frozen zero-allocation singleton Double constants. */
const _D_ZERO = Object.freeze(new Double(0.0, 0.0));
const _D_ONE = Object.freeze(new Double(1.0, 0.0));
const _D_TWO = Object.freeze(new Double(2.0, 0.0));
const _D_PI = Object.freeze(new Double(3.141592653589793, 1.2246467991473532e-16));
const _D_E = Object.freeze(new Double(2.718281828459045, 1.4456468917292502e-16));
const _D_LOG2 = Object.freeze(new Double(LOG2_HI, LOG2_LO));

/** Preallocated scratch Doubles for zero-alloc elementary ops & string parsing. */
const _invTmp = new Double();
const _expU = new Double();
const _expV = new Double();
const _expTmp = new Double();
const _expArg = new Double();
const _lnZ = new Double();
const _lnE = new Double();
const _hypTmp = new Double();
const _powBase = new Double();
const _powAcc = new Double();
const _strTmp = new Double();

// ============================================================================
// Triple — Zero-allocation 159-bit IEEE-754 triple-double (3 × f64, ~47.8 digits)
// ============================================================================

/** Branchless 4 -> 3 QuickTwoSum renormalization (Lauter / Hida–Li–Bailey). */
function tdRenorm4(c0: float, c1: float, c2: float, c3: float, out: Triple): Triple {
  const s = c2 + c3, e3 = c3 - (s - c2);
  const t = c1 + s,  e2 = s  - (t - c1);
  const b0 = c0 + t, e1 = t  - (b0 - c0);
  const r0 = b0 + e1, d1 = e1 - (r0 - b0);
  const r1 = d1 + e2, d2 = e2 - (r1 - d1);
  out.x0 = r0;
  out.x1 = r1;
  out.x2 = d2 + e3;
  return out;
}

/** Branchless 159-bit Triple addition (~155+ bits exact). */
function tdAdd(a0: float, a1: float, a2: float, b0: float, b1: float, b2: float, out: Triple): Triple {
  let s0 = a0 + b0, v = s0 - a0, t0 = (b0 - v) + (a0 - (s0 - v));
  let s1 = a1 + b1; v = s1 - a1; const t1 = (b1 - v) + (a1 - (s1 - v));
  const s2 = a2 + b2; v = s2 - a2; const t2 = (b2 - v) + (a2 - (s2 - v));

  let r = s1 + t0; v = r - s1; t0 = (t0 - v) + (s1 - (r - v)); s1 = r;

  r = s2 + t0; v = r - s2; const u1 = (t0 - v) + (s2 - (r - v));
  const r2 = r + t1; v = r2 - r; const u2 = (t1 - v) + (r - (r2 - v));
  return tdRenorm4(s0, s1, r2, u1 + u2 + t2, out);
}

/** Branchless 159-bit Triple multiplication (3 TwoProds + 3 muls, 4 splits). */
function tdMul(a0: float, a1: float, a2: float, b0: float, b1: float, b2: float, out: Triple): Triple {
  let t: float;
  t = SPLITTER * a0; const a0h = t + (a0 - t), a0l = a0 - a0h;
  t = SPLITTER * a1; const a1h = t + (a1 - t), a1l = a1 - a1h;
  t = SPLITTER * b0; const b0h = t + (b0 - t), b0l = b0 - b0h;
  t = SPLITTER * b1; const b1h = t + (b1 - t), b1l = b1 - b1h;

  const p0 = a0 * b0, q0 = ((a0h * b0h - p0) + a0h * b0l + a0l * b0h) + a0l * b0l;
  const p1 = a0 * b1, q1 = ((a0h * b1h - p1) + a0h * b1l + a0l * b1h) + a0l * b1l;
  const p2 = a1 * b0, q2 = ((a1h * b0h - p2) + a1h * b0l + a1l * b0h) + a1l * b0l;

  let r = p1 + p2, v = r - p1; const u1 = (p2 - v) + (p1 - (r - v));
  const s1 = r + q0; v = s1 - r; const u2 = (q0 - v) + (r - (s1 - v));
  const mtail = q1 + q2 + (a0 * b2 + a1 * b1 + a2 * b0);
  r = u1 + u2; v = r - u1; let e2 = (u2 - v) + (u1 - (r - v));
  const s2 = r + mtail; v = s2 - r; e2 += (mtail - v) + (r - (s2 - v));
  return tdRenorm4(p0, s1, s2, e2, out);
}

/** Branchless 159-bit Triple squaring (2 TwoProds + 2 muls, 2 splits). */
function tdSqr(a0: float, a1: float, a2: float, out: Triple): Triple {
  let t: float;
  t = SPLITTER * a0; const a0h = t + (a0 - t), a0l = a0 - a0h;
  t = SPLITTER * a1; const a1h = t + (a1 - t), a1l = a1 - a1h;

  const p0 = a0 * a0, hl0 = a0h * a0l, q0 = ((a0h * a0h - p0) + hl0 + hl0) + a0l * a0l;
  const a02 = 2.0 * a0, a02h = 2.0 * a0h, a02l = 2.0 * a0l;
  const p1 = a02 * a1, q1 = ((a02h * a1h - p1) + a02h * a1l + a02l * a1h) + a02l * a1l;

  const s1 = p1 + q0; let v = s1 - p1; const e1 = (q0 - v) + (p1 - (s1 - v));
  const r = e1 + q1; v = r - e1; let e2 = (q1 - v) + (e1 - (r - v));
  const t2 = a02 * a2 + a1 * a1;
  const s2 = r + t2; v = s2 - r; e2 += (t2 - v) + (r - (s2 - v));
  return tdRenorm4(p0, s1, s2, e2, out);
}

/** Exact Triple * scalar f64 (2 TwoProds + 1 mul). */
function tdMul1(a0: float, a1: float, a2: float, b: float, out: Triple): Triple {
  let t: float;
  t = SPLITTER * b;  const bh = t + (b - t), bl = b - bh;
  t = SPLITTER * a0; const a0h = t + (a0 - t), a0l = a0 - a0h;
  t = SPLITTER * a1; const a1h = t + (a1 - t), a1l = a1 - a1h;

  const p0 = a0 * b, q0 = ((a0h * bh - p0) + a0h * bl + a0l * bh) + a0l * bl;
  const p1 = a1 * b, q1 = ((a1h * bh - p1) + a1h * bl + a1l * bh) + a1l * bl;
  const p2 = a2 * b;

  const s1 = p1 + q0; let v = s1 - p1; const e1 = (q0 - v) + (p1 - (s1 - v));
  const r = p2 + q1; v = r - p2; let e2 = (q1 - v) + (p2 - (r - v));
  const s2 = r + e1; v = s2 - r; e2 += (e1 - v) + (r - (s2 - v));
  return tdRenorm4(p0, s1, s2, e2, out);
}

export class Triple {
  /** Safe decimal digit budget for Mandelbrot reference orbits (159 bits ~ 47.8 digits, >= 22 guard bits). */
  static get MAX_ORBIT_DIGITS(): int { return 41; }
  /** Full decimal precision (~159 bits * log10(2)). */
  static get DIGITS(): int { return 47; }

  x0: float;
  x1: float;
  x2: float;

  /** Monomorphic constructor: `new Triple(x0 = 0, x1 = 0, x2 = 0)`. */
  constructor(x0: float = 0.0, x1: float = 0.0, x2: float = 0.0) {
    this.x0 = x0;
    this.x1 = x1;
    this.x2 = x2;
  }

  /* In-place mutators */

  set(x0: float, x1: float = 0.0, x2: float = 0.0): this {
    this.x0 = x0;
    this.x1 = x1;
    this.x2 = x2;
    return this;
  }

  copy(X: Triple): this {
    this.x0 = X.x0;
    this.x1 = X.x1;
    this.x2 = X.x2;
    return this;
  }

  /* Frozen zero-allocation singleton constants */

  static get Zero(): Triple { return _T_ZERO; }
  static get One(): Triple { return _T_ONE; }
  static get Two(): Triple { return _T_TWO; }
  static get Pi(): Triple { return _T_PI; }
  static get E(): Triple { return _T_E; }
  static get Log2(): Triple { return _T_LOG2; }

  /* Static factories & conversions in (pass `out` for zero allocations) */

  static clone(X: Triple, out?: Triple): Triple {
    return out !== undefined ? out.set(X.x0, X.x1, X.x2) : new Triple(X.x0, X.x1, X.x2);
  }

  static fromNumber(x: float, out?: Triple): Triple {
    return out !== undefined ? out.set(x, 0.0, 0.0) : new Triple(x, 0.0, 0.0);
  }

  static fromDouble(d: Double, out?: Triple): Triple {
    return out !== undefined ? out.set(d.hi, d.lo, 0.0) : new Triple(d.hi, d.lo, 0.0);
  }

  static fromParts(x0: float, x1: float = 0.0, x2: float = 0.0, out?: Triple): Triple {
    return tdRenorm4(x0, x1, x2, 0.0, out !== undefined ? out : new Triple());
  }

  /** Exact binary conversion from fixed-point BigInt (`bn * 2^-bits`) to 159-bit Triple. */
  static fromBigIntFixed(bn: bigint, bits: int, out?: Triple): Triple {
    const dst = out !== undefined ? out : new Triple();
    if (bn === 0n) return dst.set(0.0, 0.0, 0.0);
    let rem = bn;
    let curBits = bits;
    const extractLimb = (): float => {
      if (rem === 0n) return 0.0;
      const limb = bigIntFixedToF64(rem, curBits);
      if (limb === 0.0 || !Number.isFinite(limb)) return limb;
      if (f64ToBigIntParts(limb)) {
        const md = curBits > _f64Divex ? curBits : _f64Divex;
        const rScaled = md > curBits ? (rem << BigInt(md - curBits)) : rem;
        const lScaled = md > _f64Divex ? (_f64Mant << BigInt(md - _f64Divex)) : _f64Mant;
        rem = rScaled - lScaled;
        curBits = md;
      }
      return limb;
    };
    const x0 = extractLimb();
    if (!Number.isFinite(x0) || x0 === 0.0) return dst.set(x0, 0.0, 0.0);
    const x1 = extractLimb();
    const x2 = rem === 0n ? 0.0 : bigIntFixedToF64(rem, curBits);
    return tdRenorm4(x0, x1, x2, 0.0, dst);
  }

  static fromFixedPoint(v: any, out?: Triple): Triple {
    if (v instanceof Triple) return Triple.clone(v, out);
    if (v instanceof Double) return Triple.fromDouble(v, out);
    if (typeof v === 'number') return Triple.fromNumber(v, out);
    if (typeof v === 'string') return Triple.fromString(v, out);
    if (v && typeof v.x0 === 'number' && typeof v.x1 === 'number' && typeof v.x2 === 'number') {
      return Triple.fromParts(v.x0, v.x1, v.x2, out);
    }
    return Triple.fromBigIntFixed(v.bn, v.bits, out);
  }

  /** Parse decimal / scientific string into exact 159-bit Triple (up to ~47.8 digits). */
  static fromString(str: string, out?: Triple): Triple {
    const dst = out !== undefined ? out : new Triple();
    const parsed = parseDecimalToBigIntFixed(str, 58);
    if (parsed.kind === 1) return dst.set(parsed.sign < 0 ? -0.0 : 0.0, 0.0, 0.0);
    if (parsed.kind === 2) return dst.set(parsed.sign < 0 ? -Infinity : Infinity, 0.0, 0.0);
    if (parsed.kind === 3) return dst.set(NaN, NaN, NaN);
    return Triple.fromBigIntFixed(parsed.bn, parsed.bits, dst);
  }

  /** Coerce `Triple | Quad | Double | FixedPointLike | number | bigint | string` into a `Triple`. */
  static from(v: any, out?: Triple): Triple {
    if (v instanceof Triple) return out !== undefined ? out.copy(v) : v;
    if (v instanceof Double) return Triple.fromDouble(v, out);
    if (typeof v === 'number') return Triple.fromNumber(v, out);
    if (typeof v === 'bigint') return Triple.fromBigIntFixed(v, 0, out);
    if (typeof v === 'string') return Triple.fromString(v, out);
    if (v && typeof v.bn === 'bigint' && typeof v.bits === 'number') {
      return Triple.fromBigIntFixed(v.bn, v.bits, out);
    }
    if (v && typeof v.x0 === 'number' && typeof v.x1 === 'number' && typeof v.x2 === 'number') {
      return Triple.fromParts(v.x0, v.x1, v.x2, out);
    }
    if (v && typeof v.hi === 'number' && typeof v.lo === 'number') {
      return Triple.fromParts(v.hi, v.lo, 0.0, out);
    }
    return Triple.fromString(String(v), out);
  }

  /* Conversions out & deep-zoom utilities */

  toNumber(): float {
    return this.x0;
  }

  toParts(out?: float[]): float[] {
    if (out !== undefined) {
      out[0] = this.x0; out[1] = this.x1; out[2] = this.x2;
      return out;
    }
    return [this.x0, this.x1, this.x2];
  }

  /** Convert this 159-bit Triple to binary fixed-point BigInt (`round(this * 2^bits)`). */
  toBigIntFixed(bits: int): bigint {
    const addLimb = (val: float): bigint => {
      if (val === 0.0 || !f64ToBigIntParts(val)) return 0n;
      const delta = bits - _f64Divex;
      return delta === 0 ? _f64Mant : (delta > 0 ? (_f64Mant << BigInt(delta)) : (_f64Mant >> BigInt(-delta)));
    };
    return addLimb(this.x0) + addLimb(this.x1) + addLimb(this.x2);
  }

  frexp(out?: { m: float; e: int }): { m: float; e: int } {
    return frexpScalar(this.x0, out);
  }

  log10Abs(): float {
    return log10AbsScalar(this.x0);
  }

  negLog10Abs(): float | null {
    return negLog10AbsScalar(this.x0);
  }

  static deltaDivScale(a: Triple, b: Triple, scaleM: float, scaleE: int): float {
    tdAdd(a.x0, a.x1, a.x2, -b.x0, -b.x1, -b.x2, _tt1);
    const d = _tt1.x0;
    if (d === 0.0) return 0.0;
    return (d / scaleM) * Math.pow(2, -scaleE);
  }

  privateFormat(digits: int | undefined, forceScientific: boolean): string {
    if (Number.isNaN(this.x0)) return 'NaN';
    if (!Number.isFinite(this.x0)) return this.x0 > 0 ? 'Infinity' : '-Infinity';
    if (this.x0 === 0.0 && this.x1 === 0.0 && this.x2 === 0.0) return '0';
    const { bn, bits } = limbsToExactBigInt(this.x0, this.x1, this.x2, 0.0);
    const d = digits !== undefined
      ? Math.max(1, Math.min(48, digits | 0))
      : (this.x1 === 0.0 && this.x2 === 0.0 ? 16 : 47);
    return formatExactBigInt(bn, bits, d, forceScientific);
  }

  toScientific(digits?: int): string { return this.privateFormat(digits, true); }
  toExponential(precision?: int): string { return this.privateFormat(precision !== undefined ? precision + 1 : undefined, true); }
  toString(digits?: int): string { return this.privateFormat(digits, false); }

  /* Significant-digit rounded ops */

  static roundToDigits(X: Triple, _digits?: int, out?: Triple): Triple { return Triple.clone(X, out); }
  static trimToDigits(X: Triple, digits: int, out?: Triple): Triple {
    if (X.x0 === 0.0 && X.x1 === 0.0 && X.x2 === 0.0) return out !== undefined ? out.set(0.0, 0.0, 0.0) : new Triple();
    return Triple.fromString(X.toString(Math.max(2, Math.min(47, digits | 0))), out);
  }
  static addRounded(a: Triple, b: Triple, _digits?: int, out?: Triple): Triple { return Triple.add(a, b, out !== undefined ? out : new Triple()); }
  static subRounded(a: Triple, b: Triple, _digits?: int, out?: Triple): Triple { return Triple.sub(a, b, out !== undefined ? out : new Triple()); }
  static mulRounded(a: Triple, b: Triple, _digits?: int, out?: Triple): Triple { return Triple.mul(a, b, out !== undefined ? out : new Triple()); }
  static divRounded(a: Triple, b: Triple, _digits?: int, out?: Triple): Triple { return Triple.div(a, b, out !== undefined ? out : new Triple()); }

  /* Zero-allocation static arithmetic (`out` defaults to `X`) */

  static isZero(X: Triple): boolean {
    return X.x0 === 0.0 && X.x1 === 0.0 && X.x2 === 0.0;
  }

  static abs(X: Triple, out: Triple = X): Triple {
    if (X.x0 < 0.0) { out.x0 = -X.x0; out.x1 = -X.x1; out.x2 = -X.x2; }
    else if (out !== X) { out.copy(X); }
    return out;
  }

  static neg(X: Triple, out: Triple = X): Triple {
    out.x0 = -X.x0; out.x1 = -X.x1; out.x2 = -X.x2;
    return out;
  }

  static add(X: Triple, Y: Triple, out: Triple = X): Triple {
    return tdAdd(X.x0, X.x1, X.x2, Y.x0, Y.x1, Y.x2, out);
  }

  static sub(X: Triple, Y: Triple, out: Triple = X): Triple {
    return tdAdd(X.x0, X.x1, X.x2, -Y.x0, -Y.x1, -Y.x2, out);
  }

  static mul(X: Triple, Y: Triple, out: Triple = X): Triple {
    return tdMul(X.x0, X.x1, X.x2, Y.x0, Y.x1, Y.x2, out);
  }

  static div(X: Triple, Y: Triple, out: Triple = X): Triple {
    const b0 = Y.x0, b1 = Y.x1, b2 = Y.x2;
    const q0 = X.x0 / b0;
    tdMul1(b0, b1, b2, q0, _tt1);
    tdAdd(X.x0, X.x1, X.x2, -_tt1.x0, -_tt1.x1, -_tt1.x2, _tt2);

    const q1 = _tt2.x0 / b0;
    tdMul1(b0, b1, b2, q1, _tt1);
    tdAdd(_tt2.x0, _tt2.x1, _tt2.x2, -_tt1.x0, -_tt1.x1, -_tt1.x2, _tt2);

    const q2 = _tt2.x0 / b0;
    tdMul1(b0, b1, b2, q2, _tt1);
    tdAdd(_tt2.x0, _tt2.x1, _tt2.x2, -_tt1.x0, -_tt1.x1, -_tt1.x2, _tt2);

    const q3 = _tt2.x0 / b0;
    return tdRenorm4(q0, q1, q2, q3, out);
  }

  static add1(X: Triple, f: float, out: Triple = X): Triple {
    return tdAdd(X.x0, X.x1, X.x2, f, 0.0, 0.0, out);
  }

  static sub1(X: Triple, f: float, out: Triple = X): Triple {
    return tdAdd(X.x0, X.x1, X.x2, -f, 0.0, 0.0, out);
  }

  static mul1(X: Triple, f: float, out: Triple = X): Triple {
    return tdMul1(X.x0, X.x1, X.x2, f, out);
  }

  static div1(X: Triple, f: float, out: Triple = X): Triple {
    _tt3.set(f, 0.0, 0.0);
    return Triple.div(X, _tt3, out);
  }

  static sqr(X: Triple, out: Triple = X): Triple {
    return tdSqr(X.x0, X.x1, X.x2, out);
  }

  static inv(X: Triple, out: Triple = X): Triple {
    _tt3.copy(X);
    _tt4.set(1.0, 0.0, 0.0);
    return Triple.div(_tt4, _tt3, out);
  }

  /** 159-bit square root via float64 seed + 2 Newton refinements (53 -> 106 -> 159 bits). */
  static sqrt(X: Triple, out: Triple = X): Triple {
    if (X.x0 === 0.0) return out.set(0.0, 0.0, 0.0);
    if (X.x0 < 0.0) return out.set(NaN, NaN, NaN);
    _tSqrtA.copy(X);
    out.set(Math.sqrt(X.x0), 0.0, 0.0);
    for (let i = 0; i < 2; i++) {
      Triple.div(_tSqrtA, out, _tSqrtT);
      Triple.add(out, _tSqrtT);
      out.x0 *= 0.5; out.x1 *= 0.5; out.x2 *= 0.5;
    }
    return out;
  }

  static mulPow2(X: Triple, n: int, out: Triple = X): Triple {
    const scale = Math.pow(2.0, n);
    out.x0 = X.x0 * scale; out.x1 = X.x1 * scale; out.x2 = X.x2 * scale;
    return out;
  }

  static powN(X: Triple, n: int, out: Triple = X): Triple {
    if (n === 0) return out.set(1.0, 0.0, 0.0);
    if (n === 1) return out === X ? out : out.copy(X);
    if (n === 2) return Triple.sqr(X, out);
    let negExp = false;
    let e = n;
    if (e < 0) { negExp = true; e = -e; }
    _tPowBase.copy(X);
    _tPowAcc.set(1.0, 0.0, 0.0);
    while (e > 0) {
      if (e & 1) Triple.mul(_tPowAcc, _tPowBase);
      e >>>= 1;
      if (e > 0) Triple.sqr(_tPowBase);
    }
    out.copy(_tPowAcc);
    return negExp ? Triple.inv(out) : out;
  }

  /**
   * Fused zero-allocation register-only 159-bit Mandelbrot step:
   *   (zx + i*zy) <- (zx + i*zy)^2 + (cx + i*cy)
   * Pre-splits (x0, x1, y0, y1) once (4 splits total, 7 EFT products, 0 scratch object traffic).
   */
  static csqrAdd(zx: Triple, zy: Triple, cx: Triple, cy: Triple): void {
    const x0 = zx.x0, x1 = zx.x1, x2 = zx.x2;
    const y0 = zy.x0, y1 = zy.x1, y2 = zy.x2;
    let t: float, v: float, r: float, r2: float, s: float, b0: float, d1: float, d2: float, e1: float, e2: float, e3: float;

    t = SPLITTER * x0; const x0h = t + (x0 - t), x0l = x0 - x0h;
    t = SPLITTER * x1; const x1h = t + (x1 - t), x1l = x1 - x1h;
    t = SPLITTER * y0; const y0h = t + (y0 - t), y0l = y0 - y0h;
    t = SPLITTER * y1; const y1h = t + (y1 - t), y1l = y1 - y1h;

    // x^2 -> (xx0, xx1, xx2)
    const xp0 = x0 * x0, xhl = x0h * x0l, xq0 = ((x0h * x0h - xp0) + xhl + xhl) + x0l * x0l;
    const x02 = 2.0 * x0, x02h = 2.0 * x0h, x02l = 2.0 * x0l;
    const xp1 = x02 * x1, xq1 = ((x02h * x1h - xp1) + x02h * x1l + x02l * x1h) + x02l * x1l;
    const xs1 = xp1 + xq0; v = xs1 - xp1; const xe1 = (xq0 - v) + (xp1 - (xs1 - v));
    const xs2 = xe1 + xq1 + x02 * x2 + x1 * x1;
    s = xs1 + xs2; e2 = xs2 - (s - xs1);
    const xx0 = xp0 + s; e1 = s - (xx0 - xp0);
    const xx1 = e1 + e2, xx2 = e2 - (xx1 - e1);

    // y^2 -> (yy0, yy1, yy2)
    const yp0 = y0 * y0, yhl = y0h * y0l, yq0 = ((y0h * y0h - yp0) + yhl + yhl) + y0l * y0l;
    const y02 = 2.0 * y0, y02h = 2.0 * y0h, y02l = 2.0 * y0l;
    const yp1 = y02 * y1, yq1 = ((y02h * y1h - yp1) + y02h * y1l + y02l * y1h) + y02l * y1l;
    const ys1 = yp1 + yq0; v = ys1 - yp1; const ye1 = (yq0 - v) + (yp1 - (ys1 - v));
    const ys2 = ye1 + yq1 + y02 * y2 + y1 * y1;
    s = ys1 + ys2; e2 = ys2 - (s - ys1);
    const yy0 = yp0 + s; e1 = s - (yy0 - yp0);
    const yy1 = e1 + e2, yy2 = e2 - (yy1 - e1);

    // 2*x*y -> (xy0, xy1, xy2)
    const mp0 = x0 * y0, mq0 = ((x0h * y0h - mp0) + x0h * y0l + x0l * y0h) + x0l * y0l;
    const mp1 = x0 * y1, mq1 = ((x0h * y1h - mp1) + x0h * y1l + x0l * y1h) + x0l * y1l;
    const mp2 = x1 * y0, mq2 = ((x1h * y0h - mp2) + x1h * y0l + x1l * y0h) + x1l * y0l;
    r = mp1 + mp2; v = r - mp1; const mu1 = (mp2 - v) + (mp1 - (r - v));
    const ms1 = r + mq0; v = ms1 - r; const mu2 = (mq0 - v) + (r - (ms1 - v));
    const ms2 = mu1 + mu2 + mq1 + mq2 + (x0 * y2 + x1 * y1 + x2 * y0);
    s = ms1 + ms2; e2 = ms2 - (s - ms1);
    const m0 = mp0 + s; e1 = s - (m0 - mp0);
    const m1 = e1 + e2, m2 = e2 - (m1 - e1);
    const xy0 = 2.0 * m0, xy1 = 2.0 * m1, xy2 = 2.0 * m2;

    // dx = xx - yy
    let s0 = xx0 - yy0; v = s0 - xx0; let t0 = (-yy0 - v) + (xx0 - (s0 - v));
    let s1 = xx1 - yy1; v = s1 - xx1; let t1 = (-yy1 - v) + (xx1 - (s1 - v));
    let s2 = xx2 - yy2; v = s2 - xx2; let t2 = (-yy2 - v) + (xx2 - (s2 - v));
    r = s1 + t0; v = r - s1; t0 = (t0 - v) + (s1 - (r - v)); s1 = r;
    r = s2 + t0; v = r - s2; let u1 = (t0 - v) + (s2 - (r - v));
    r2 = r + t1; v = r2 - r; let u2 = (t1 - v) + (r - (r2 - v));
    let c3 = u1 + u2 + t2;
    s = r2 + c3; e3 = c3 - (s - r2);
    t = s1 + s; e2 = s - (t - s1);
    b0 = s0 + t; e1 = t - (b0 - s0);
    const dx0 = b0 + e1; d1 = e1 - (dx0 - b0);
    const dx1 = d1 + e2; d2 = e2 - (dx1 - d1);
    const dx2 = d2 + e3;

    // zx = dx + cx
    s0 = dx0 + cx.x0; v = s0 - dx0; t0 = (cx.x0 - v) + (dx0 - (s0 - v));
    s1 = dx1 + cx.x1; v = s1 - dx1; t1 = (cx.x1 - v) + (dx1 - (s1 - v));
    s2 = dx2 + cx.x2; v = s2 - dx2; t2 = (cx.x2 - v) + (dx2 - (s2 - v));
    r = s1 + t0; v = r - s1; t0 = (t0 - v) + (s1 - (r - v)); s1 = r;
    r = s2 + t0; v = r - s2; u1 = (t0 - v) + (s2 - (r - v));
    r2 = r + t1; v = r2 - r; u2 = (t1 - v) + (r - (r2 - v));
    c3 = u1 + u2 + t2;
    s = r2 + c3; e3 = c3 - (s - r2);
    t = s1 + s; e2 = s - (t - s1);
    b0 = s0 + t; e1 = t - (b0 - s0);
    zx.x0 = b0 + e1; d1 = e1 - (zx.x0 - b0);
    zx.x1 = d1 + e2; d2 = e2 - (zx.x1 - d1);
    zx.x2 = d2 + e3;

    // zy = xy + cy
    s0 = xy0 + cy.x0; v = s0 - xy0; t0 = (cy.x0 - v) + (xy0 - (s0 - v));
    s1 = xy1 + cy.x1; v = s1 - xy1; t1 = (cy.x1 - v) + (xy1 - (s1 - v));
    s2 = xy2 + cy.x2; v = s2 - xy2; t2 = (cy.x2 - v) + (xy2 - (s2 - v));
    r = s1 + t0; v = r - s1; t0 = (t0 - v) + (s1 - (r - v)); s1 = r;
    r = s2 + t0; v = r - s2; u1 = (t0 - v) + (s2 - (r - v));
    r2 = r + t1; v = r2 - r; u2 = (t1 - v) + (r - (r2 - v));
    c3 = u1 + u2 + t2;
    s = r2 + c3; e3 = c3 - (s - r2);
    t = s1 + s; e2 = s - (t - s1);
    b0 = s0 + t; e1 = t - (b0 - s0);
    zy.x0 = b0 + e1; d1 = e1 - (zy.x0 - b0);
    zy.x1 = d1 + e2; d2 = e2 - (zy.x1 - d1);
    zy.x2 = d2 + e3;
  }

  /* Static comparisons */

  static cmp(X: Triple, Y: Triple): int {
    if (X.x0 !== Y.x0) return X.x0 < Y.x0 ? -1 : 1;
    if (X.x1 !== Y.x1) return X.x1 < Y.x1 ? -1 : 1;
    return X.x2 < Y.x2 ? -1 : (X.x2 > Y.x2 ? 1 : 0);
  }
  static eq(X: Triple, Y: Triple): boolean { return X.x0 === Y.x0 && X.x1 === Y.x1 && X.x2 === Y.x2; }
  static ne(X: Triple, Y: Triple): boolean { return !Triple.eq(X, Y); }
  static gt(X: Triple, Y: Triple): boolean { return Triple.cmp(X, Y) > 0; }
  static lt(X: Triple, Y: Triple): boolean { return Triple.cmp(X, Y) < 0; }
  static ge(X: Triple, Y: Triple): boolean { return Triple.cmp(X, Y) >= 0; }
  static le(X: Triple, Y: Triple): boolean { return Triple.cmp(X, Y) <= 0; }

  /* Instance wrappers (non-mutating by default; pass `out` for zero allocations) */

  isZero(): boolean { return Triple.isZero(this); }
  add(y: Triple | float, out?: Triple): Triple {
    const dst = out !== undefined ? out : new Triple();
    return y instanceof Triple ? Triple.add(this, y, dst) : Triple.add1(this, y, dst);
  }
  sub(y: Triple | float, out?: Triple): Triple {
    const dst = out !== undefined ? out : new Triple();
    return y instanceof Triple ? Triple.sub(this, y, dst) : Triple.sub1(this, y, dst);
  }
  mul(y: Triple | float, out?: Triple): Triple {
    const dst = out !== undefined ? out : new Triple();
    return y instanceof Triple ? Triple.mul(this, y, dst) : Triple.mul1(this, y, dst);
  }
  div(y: Triple | float, out?: Triple): Triple {
    const dst = out !== undefined ? out : new Triple();
    return y instanceof Triple ? Triple.div(this, y, dst) : Triple.div1(this, y, dst);
  }
  abs(out?: Triple): Triple { return Triple.abs(this, out !== undefined ? out : new Triple()); }
  neg(out?: Triple): Triple { return Triple.neg(this, out !== undefined ? out : new Triple()); }
  inv(out?: Triple): Triple { return Triple.inv(this, out !== undefined ? out : new Triple()); }
  sqr(out?: Triple): Triple { return Triple.sqr(this, out !== undefined ? out : new Triple()); }
  sqrt(out?: Triple): Triple { return Triple.sqrt(this, out !== undefined ? out : new Triple()); }
  mulPow2(n: int, out?: Triple): Triple { return Triple.mulPow2(this, n, out !== undefined ? out : new Triple()); }
  powN(n: int, out?: Triple): Triple { return Triple.powN(this, n, out !== undefined ? out : new Triple()); }
  cmp(y: Triple): int { return Triple.cmp(this, y); }
  eq(y: Triple): boolean { return Triple.eq(this, y); }
  ne(y: Triple): boolean { return Triple.ne(this, y); }
  gt(y: Triple): boolean { return Triple.gt(this, y); }
  lt(y: Triple): boolean { return Triple.lt(this, y); }
  ge(y: Triple): boolean { return Triple.ge(this, y); }
  le(y: Triple): boolean { return Triple.le(this, y); }
}

const _T_ZERO = Object.freeze(new Triple(0.0, 0.0, 0.0));
const _T_ONE = Object.freeze(new Triple(1.0, 0.0, 0.0));
const _T_TWO = Object.freeze(new Triple(2.0, 0.0, 0.0));
const _T_PI = Object.freeze(new Triple(3.141592653589793, 1.2246467991473532e-16, -2.9947698097183397e-33));
const _T_E = Object.freeze(new Triple(2.718281828459045, 1.4456468917292502e-16, -2.1277171080381768e-33));
const _T_LOG2 = Object.freeze(new Triple(LOG2_HI, LOG2_LO, 5.707708438416212e-34));

const _tt1 = new Triple();
const _tt2 = new Triple();
const _tt3 = new Triple();
const _tt4 = new Triple();
const _tSqrtA = new Triple();
const _tSqrtT = new Triple();
const _tPowBase = new Triple();
const _tPowAcc = new Triple();

// ============================================================================
// Quad — Zero-allocation 212-bit IEEE-754 quad-double (4 × f64, ~63.8 digits)
// ============================================================================

/** Branchless 5 -> 4 QuickTwoSum renormalization (Hida–Li–Bailey). */
function qdRenorm5(c0: float, c1: float, c2: float, c3: float, c4: float, out: Quad): Quad {
  const s = c3 + c4, e4 = c4 - (s - c3);
  const t = c2 + s,  e3 = s  - (t - c2);
  const u = c1 + t,  e2 = t  - (u - c1);
  const b0 = c0 + u, e1 = u  - (b0 - c0);
  const r0 = b0 + e1, d1 = e1 - (r0 - b0);
  const r1 = d1 + e2, d2 = e2 - (r1 - d1);
  const r2 = d2 + e3, d3 = e3 - (r2 - d2);
  out.x0 = r0;
  out.x1 = r1;
  out.x2 = r2;
  out.x3 = d3 + e4;
  return out;
}

/** Hida–Li–Bailey sloppy_add (~210+ bits exact, zero branches). */
function qdAdd(a0: float, a1: float, a2: float, a3: float, b0: float, b1: float, b2: float, b3: float, out: Quad): Quad {
  let s0 = a0 + b0, v = s0 - a0, t0 = (b0 - v) + (a0 - (s0 - v));
  let s1 = a1 + b1; v = s1 - a1; let t1 = (b1 - v) + (a1 - (s1 - v));
  let s2 = a2 + b2; v = s2 - a2; let t2 = (b2 - v) + (a2 - (s2 - v));
  let s3 = a3 + b3; v = s3 - a3; const t3 = (b3 - v) + (a3 - (s3 - v));

  let r = s1 + t0; v = r - s1; t0 = (t0 - v) + (s1 - (r - v)); s1 = r;

  r = s2 + t0; v = r - s2; let u1 = (t0 - v) + (s2 - (r - v));
  let r2 = r + t1; v = r2 - r; let u2 = (t1 - v) + (r - (r2 - v));
  s2 = r2;
  r = u1 + u2; v = r - u1; t1 = (u2 - v) + (u1 - (r - v)); t0 = r;

  r = s3 + t0; v = r - s3; u1 = (t0 - v) + (s3 - (r - v));
  r2 = r + t2; v = r2 - r; u2 = (t2 - v) + (r - (r2 - v));
  s3 = r2;
  t0 = u1 + u2 + t1 + t3;

  return qdRenorm5(s0, s1, s2, s3, t0, out);
}

/** Hida–Li–Bailey sloppy_mul (~210+ bits exact, 6 TwoProds + 4 muls, zero branches). */
function qdMul(a0: float, a1: float, a2: float, a3: float, b0: float, b1: float, b2: float, b3: float, out: Quad): Quad {
  let t: float;
  t = SPLITTER * a0; const a0h = t + (a0 - t), a0l = a0 - a0h;
  t = SPLITTER * a1; const a1h = t + (a1 - t), a1l = a1 - a1h;
  t = SPLITTER * a2; const a2h = t + (a2 - t), a2l = a2 - a2h;
  t = SPLITTER * b0; const b0h = t + (b0 - t), b0l = b0 - b0h;
  t = SPLITTER * b1; const b1h = t + (b1 - t), b1l = b1 - b1h;
  t = SPLITTER * b2; const b2h = t + (b2 - t), b2l = b2 - b2h;

  const p0 = a0 * b0; let q0 = ((a0h * b0h - p0) + a0h * b0l + a0l * b0h) + a0l * b0l;
  let p1 = a0 * b1; let q1 = ((a0h * b1h - p1) + a0h * b1l + a0l * b1h) + a0l * b1l;
  let p2 = a1 * b0; let q2 = ((a1h * b0h - p2) + a1h * b0l + a1l * b0h) + a1l * b0l;
  let p3 = a0 * b2; const q3 = ((a0h * b2h - p3) + a0h * b2l + a0l * b2h) + a0l * b2l;
  let p4 = a1 * b1; const q4 = ((a1h * b1h - p4) + a1h * b1l + a1l * b1h) + a1l * b1l;
  let p5 = a2 * b0; const q5 = ((a2h * b0h - p5) + a2h * b0l + a2l * b0h) + a2l * b0l;

  let r = p1 + p2, v = r - p1, u1 = (p2 - v) + (p1 - (r - v));
  let r2 = r + q0; v = r2 - r; let u2 = (q0 - v) + (r - (r2 - v));
  p1 = r2;
  r = u1 + u2; v = r - u1; q0 = (u2 - v) + (u1 - (r - v)); p2 = r;

  r = p3 + p4; v = r - p3; u1 = (p4 - v) + (p3 - (r - v));
  r2 = r + p5; v = r2 - r; u2 = (p5 - v) + (r - (r2 - v));
  p5 = r2;
  r = u1 + u2; v = r - u1; p4 = (u2 - v) + (u1 - (r - v)); p3 = r;

  r = p2 + p5; v = r - p2; u1 = (p5 - v) + (p2 - (r - v));
  r2 = r + q1; v = r2 - r; u2 = (q1 - v) + (r - (r2 - v));
  p2 = r2;
  r = u1 + u2; v = r - u1; q1 = (u2 - v) + (u1 - (r - v)); p5 = r;

  r = p2 + q2; v = r - p2; q2 = (q2 - v) + (p2 - (r - v)); p2 = r;

  let s3 = p3 + p5; v = s3 - p3; let e3 = (p5 - v) + (p3 - (s3 - v));
  r = s3 + q0; v = r - s3; e3 += (q0 - v) + (s3 - (r - v)); s3 = r;
  r = s3 + q2; v = r - s3; e3 += (q2 - v) + (s3 - (r - v)); s3 = r;
  const tail = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + q1 + q3 + q4 + q5 + p4 + e3;

  return qdRenorm5(p0, p1, p2, s3, tail, out);
}

/** Hida–Li–Bailey sqr (only 4 EFTs + 2 plain muls, zero branches). */
function qdSqr(a0: float, a1: float, a2: float, a3: float, out: Quad): Quad {
  let t: float;
  t = SPLITTER * a0; const a0h = t + (a0 - t), a0l = a0 - a0h;
  t = SPLITTER * a1; const a1h = t + (a1 - t), a1l = a1 - a1h;
  t = SPLITTER * a2; const a2h = t + (a2 - t), a2l = a2 - a2h;

  const p0 = a0 * a0, hl0 = a0h * a0l; let q0 = ((a0h * a0h - p0) + hl0 + hl0) + a0l * a0l;
  const a02 = 2.0 * a0, a02h = 2.0 * a0h, a02l = 2.0 * a0l;
  let p1 = a02 * a1, q1 = ((a02h * a1h - p1) + a02h * a1l + a02l * a1h) + a02l * a1l;
  let p2 = a02 * a2, q2 = ((a02h * a2h - p2) + a02h * a2l + a02l * a2h) + a02l * a2l;
  let p3 = a1 * a1; const hl1 = a1h * a1l; const q3 = ((a1h * a1h - p3) + hl1 + hl1) + a1l * a1l;

  let r = p1 + q0, v = r - p1; q0 = (q0 - v) + (p1 - (r - v)); p1 = r;

  r = p2 + p3; v = r - p2; const u1 = (p3 - v) + (p2 - (r - v));
  const r2 = r + q0; v = r2 - r; const u2 = (q0 - v) + (r - (r2 - v));
  p2 = r2;
  r = u1 + u2; v = r - u1; q0 = (u2 - v) + (u1 - (r - v)); p3 = r;

  r = p2 + q1; v = r - p2; q1 = (q1 - v) + (p2 - (r - v)); p2 = r;

  const s3 = p3 + q1; v = s3 - p3; const e3 = (q1 - v) + (p3 - (s3 - v));
  const tail = 2.0 * (a0 * a3 + a1 * a2) + q0 + q2 + q3 + e3;
  return qdRenorm5(p0, p1, p2, s3, tail, out);
}

/** Exact Quad * scalar f64 (3 TwoProds + 1 mul). */
function qdMul1(a0: float, a1: float, a2: float, a3: float, b: float, out: Quad): Quad {
  let t: float;
  t = SPLITTER * b;  const bh = t + (b - t), bl = b - bh;
  t = SPLITTER * a0; const a0h = t + (a0 - t), a0l = a0 - a0h;
  t = SPLITTER * a1; const a1h = t + (a1 - t), a1l = a1 - a1h;
  t = SPLITTER * a2; const a2h = t + (a2 - t), a2l = a2 - a2h;

  const p0 = a0 * b, q0 = ((a0h * bh - p0) + a0h * bl + a0l * bh) + a0l * bl;
  let p1 = a1 * b, q1 = ((a1h * bh - p1) + a1h * bl + a1l * bh) + a1l * bl;
  let p2 = a2 * b, q2 = ((a2h * bh - p2) + a2h * bl + a2l * bh) + a2l * bl;
  const p3 = a3 * b;

  let s1 = p1 + q0, v = s1 - p1, e1 = (q0 - v) + (p1 - (s1 - v));
  let s2 = p2 + q1; v = s2 - p2; let e2 = (q1 - v) + (p2 - (s2 - v));
  let r = s2 + e1; v = r - s2; e1 = (e1 - v) + (s2 - (r - v)); s2 = r;
  const s3 = p3 + q2 + e1 + e2;
  return qdRenorm5(p0, s1, s2, s3, 0.0, out);
}

export class Quad {
  /** Safe decimal digit budget for Mandelbrot reference orbits (212 bits ~ 63.8 digits, >= 24 guard bits). */
  static get MAX_ORBIT_DIGITS(): int { return 56; }
  /** Full decimal precision (~212 bits * log10(2)). */
  static get DIGITS(): int { return 63; }

  x0: float;
  x1: float;
  x2: float;
  x3: float;

  /** Monomorphic constructor: `new Quad(x0 = 0, x1 = 0, x2 = 0, x3 = 0)`. */
  constructor(x0: float = 0.0, x1: float = 0.0, x2: float = 0.0, x3: float = 0.0) {
    this.x0 = x0;
    this.x1 = x1;
    this.x2 = x2;
    this.x3 = x3;
  }

  /* In-place mutators */

  set(x0: float, x1: float = 0.0, x2: float = 0.0, x3: float = 0.0): this {
    this.x0 = x0;
    this.x1 = x1;
    this.x2 = x2;
    this.x3 = x3;
    return this;
  }

  copy(X: Quad): this {
    this.x0 = X.x0;
    this.x1 = X.x1;
    this.x2 = X.x2;
    this.x3 = X.x3;
    return this;
  }

  /* Frozen zero-allocation singleton constants */

  static get Zero(): Quad { return _Q_ZERO; }
  static get One(): Quad { return _Q_ONE; }
  static get Two(): Quad { return _Q_TWO; }
  static get Pi(): Quad { return _Q_PI; }
  static get E(): Quad { return _Q_E; }
  static get Log2(): Quad { return _Q_LOG2; }

  /* Static factories & conversions in (pass `out` for zero allocations) */

  static clone(X: Quad, out?: Quad): Quad {
    return out !== undefined ? out.set(X.x0, X.x1, X.x2, X.x3) : new Quad(X.x0, X.x1, X.x2, X.x3);
  }

  static fromNumber(x: float, out?: Quad): Quad {
    return out !== undefined ? out.set(x, 0.0, 0.0, 0.0) : new Quad(x, 0.0, 0.0, 0.0);
  }

  static fromDouble(d: Double, out?: Quad): Quad {
    return out !== undefined ? out.set(d.hi, d.lo, 0.0, 0.0) : new Quad(d.hi, d.lo, 0.0, 0.0);
  }

  static fromTriple(t: Triple, out?: Quad): Quad {
    return out !== undefined ? out.set(t.x0, t.x1, t.x2, 0.0) : new Quad(t.x0, t.x1, t.x2, 0.0);
  }

  static fromParts(x0: float, x1: float = 0.0, x2: float = 0.0, x3: float = 0.0, out?: Quad): Quad {
    return qdRenorm5(x0, x1, x2, x3, 0.0, out !== undefined ? out : new Quad());
  }

  /** Exact binary conversion from fixed-point BigInt (`bn * 2^-bits`) to 212-bit Quad. */
  static fromBigIntFixed(bn: bigint, bits: int, out?: Quad): Quad {
    const dst = out !== undefined ? out : new Quad();
    if (bn === 0n) return dst.set(0.0, 0.0, 0.0, 0.0);
    let rem = bn;
    let curBits = bits;
    const extractLimb = (): float => {
      if (rem === 0n) return 0.0;
      const limb = bigIntFixedToF64(rem, curBits);
      if (limb === 0.0 || !Number.isFinite(limb)) return limb;
      if (f64ToBigIntParts(limb)) {
        const md = curBits > _f64Divex ? curBits : _f64Divex;
        const rScaled = md > curBits ? (rem << BigInt(md - curBits)) : rem;
        const lScaled = md > _f64Divex ? (_f64Mant << BigInt(md - _f64Divex)) : _f64Mant;
        rem = rScaled - lScaled;
        curBits = md;
      }
      return limb;
    };
    const x0 = extractLimb();
    if (!Number.isFinite(x0) || x0 === 0.0) return dst.set(x0, 0.0, 0.0, 0.0);
    const x1 = extractLimb();
    const x2 = extractLimb();
    const x3 = rem === 0n ? 0.0 : bigIntFixedToF64(rem, curBits);
    return qdRenorm5(x0, x1, x2, x3, 0.0, dst);
  }

  static fromFixedPoint(v: any, out?: Quad): Quad {
    if (v instanceof Quad) return Quad.clone(v, out);
    if (v instanceof Triple) return Quad.fromTriple(v, out);
    if (v instanceof Double) return Quad.fromDouble(v, out);
    if (typeof v === 'number') return Quad.fromNumber(v, out);
    if (typeof v === 'string') return Quad.fromString(v, out);
    return Quad.fromBigIntFixed(v.bn, v.bits, out);
  }

  /** Parse decimal / scientific string into exact 212-bit Quad (up to ~63.8 digits). */
  static fromString(str: string, out?: Quad): Quad {
    const dst = out !== undefined ? out : new Quad();
    const parsed = parseDecimalToBigIntFixed(str, 74);
    if (parsed.kind === 1) return dst.set(parsed.sign < 0 ? -0.0 : 0.0, 0.0, 0.0, 0.0);
    if (parsed.kind === 2) return dst.set(parsed.sign < 0 ? -Infinity : Infinity, 0.0, 0.0, 0.0);
    if (parsed.kind === 3) return dst.set(NaN, NaN, NaN, NaN);
    return Quad.fromBigIntFixed(parsed.bn, parsed.bits, dst);
  }

  /** Coerce `Quad | Triple | Double | FixedPointLike | number | bigint | string` into a `Quad`. */
  static from(v: any, out?: Quad): Quad {
    if (v instanceof Quad) return out !== undefined ? out.copy(v) : v;
    if (v instanceof Triple) return Quad.fromTriple(v, out);
    if (v instanceof Double) return Quad.fromDouble(v, out);
    if (typeof v === 'number') return Quad.fromNumber(v, out);
    if (typeof v === 'bigint') return Quad.fromBigIntFixed(v, 0, out);
    if (typeof v === 'string') return Quad.fromString(v, out);
    if (v && typeof v.bn === 'bigint' && typeof v.bits === 'number') {
      return Quad.fromBigIntFixed(v.bn, v.bits, out);
    }
    if (v && typeof v.hi === 'number' && typeof v.lo === 'number') {
      return Quad.fromParts(v.hi, v.lo, 0.0, 0.0, out);
    }
    if (v && typeof v.x0 === 'number' && typeof v.x1 === 'number') {
      return Quad.fromParts(v.x0, v.x1, v.x2 || 0.0, v.x3 || 0.0, out);
    }
    return Quad.fromString(String(v), out);
  }

  /* Conversions out & deep-zoom utilities */

  toNumber(): float {
    return this.x0;
  }

  toParts(out?: float[]): float[] {
    if (out !== undefined) {
      out[0] = this.x0; out[1] = this.x1; out[2] = this.x2; out[3] = this.x3;
      return out;
    }
    return [this.x0, this.x1, this.x2, this.x3];
  }

  /** Convert this 212-bit Quad to binary fixed-point BigInt (`round(this * 2^bits)`). */
  toBigIntFixed(bits: int): bigint {
    const addLimb = (val: float): bigint => {
      if (val === 0.0 || !f64ToBigIntParts(val)) return 0n;
      const delta = bits - _f64Divex;
      return delta === 0 ? _f64Mant : (delta > 0 ? (_f64Mant << BigInt(delta)) : (_f64Mant >> BigInt(-delta)));
    };
    return addLimb(this.x0) + addLimb(this.x1) + addLimb(this.x2) + addLimb(this.x3);
  }

  frexp(out?: { m: float; e: int }): { m: float; e: int } {
    return frexpScalar(this.x0, out);
  }

  log10Abs(): float {
    return log10AbsScalar(this.x0);
  }

  negLog10Abs(): float | null {
    return negLog10AbsScalar(this.x0);
  }

  static deltaDivScale(a: Quad, b: Quad, scaleM: float, scaleE: int): float {
    qdAdd(a.x0, a.x1, a.x2, a.x3, -b.x0, -b.x1, -b.x2, -b.x3, _qt1);
    const d = _qt1.x0;
    if (d === 0.0) return 0.0;
    return (d / scaleM) * Math.pow(2, -scaleE);
  }

  privateFormat(digits: int | undefined, forceScientific: boolean): string {
    if (Number.isNaN(this.x0)) return 'NaN';
    if (!Number.isFinite(this.x0)) return this.x0 > 0 ? 'Infinity' : '-Infinity';
    if (this.x0 === 0.0 && this.x1 === 0.0 && this.x2 === 0.0 && this.x3 === 0.0) return '0';
    const { bn, bits } = limbsToExactBigInt(this.x0, this.x1, this.x2, this.x3);
    const d = digits !== undefined
      ? Math.max(1, Math.min(64, digits | 0))
      : (this.x1 === 0.0 && this.x2 === 0.0 && this.x3 === 0.0 ? 16 : 63);
    return formatExactBigInt(bn, bits, d, forceScientific);
  }

  toScientific(digits?: int): string { return this.privateFormat(digits, true); }
  toExponential(precision?: int): string { return this.privateFormat(precision !== undefined ? precision + 1 : undefined, true); }
  toString(digits?: int): string { return this.privateFormat(digits, false); }

  /* Significant-digit rounded ops */

  static roundToDigits(X: Quad, _digits?: int, out?: Quad): Quad { return Quad.clone(X, out); }
  static trimToDigits(X: Quad, digits: int, out?: Quad): Quad {
    if (X.x0 === 0.0 && X.x1 === 0.0 && X.x2 === 0.0 && X.x3 === 0.0) return out !== undefined ? out.set(0.0, 0.0, 0.0, 0.0) : new Quad();
    return Quad.fromString(X.toString(Math.max(2, Math.min(63, digits | 0))), out);
  }
  static addRounded(a: Quad, b: Quad, _digits?: int, out?: Quad): Quad { return Quad.add(a, b, out !== undefined ? out : new Quad()); }
  static subRounded(a: Quad, b: Quad, _digits?: int, out?: Quad): Quad { return Quad.sub(a, b, out !== undefined ? out : new Quad()); }
  static mulRounded(a: Quad, b: Quad, _digits?: int, out?: Quad): Quad { return Quad.mul(a, b, out !== undefined ? out : new Quad()); }
  static divRounded(a: Quad, b: Quad, _digits?: int, out?: Quad): Quad { return Quad.div(a, b, out !== undefined ? out : new Quad()); }

  /* Zero-allocation static arithmetic (`out` defaults to `X`) */

  static isZero(X: Quad): boolean {
    return X.x0 === 0.0 && X.x1 === 0.0 && X.x2 === 0.0 && X.x3 === 0.0;
  }

  static abs(X: Quad, out: Quad = X): Quad {
    if (X.x0 < 0.0) { out.x0 = -X.x0; out.x1 = -X.x1; out.x2 = -X.x2; out.x3 = -X.x3; }
    else if (out !== X) { out.copy(X); }
    return out;
  }

  static neg(X: Quad, out: Quad = X): Quad {
    out.x0 = -X.x0; out.x1 = -X.x1; out.x2 = -X.x2; out.x3 = -X.x3;
    return out;
  }

  static add(X: Quad, Y: Quad, out: Quad = X): Quad {
    return qdAdd(X.x0, X.x1, X.x2, X.x3, Y.x0, Y.x1, Y.x2, Y.x3, out);
  }

  static sub(X: Quad, Y: Quad, out: Quad = X): Quad {
    return qdAdd(X.x0, X.x1, X.x2, X.x3, -Y.x0, -Y.x1, -Y.x2, -Y.x3, out);
  }

  static mul(X: Quad, Y: Quad, out: Quad = X): Quad {
    return qdMul(X.x0, X.x1, X.x2, X.x3, Y.x0, Y.x1, Y.x2, Y.x3, out);
  }

  static div(X: Quad, Y: Quad, out: Quad = X): Quad {
    const b0 = Y.x0, b1 = Y.x1, b2 = Y.x2, b3 = Y.x3;
    const q0 = X.x0 / b0;
    qdMul1(b0, b1, b2, b3, q0, _qt1);
    qdAdd(X.x0, X.x1, X.x2, X.x3, -_qt1.x0, -_qt1.x1, -_qt1.x2, -_qt1.x3, _qt2);

    const q1 = _qt2.x0 / b0;
    qdMul1(b0, b1, b2, b3, q1, _qt1);
    qdAdd(_qt2.x0, _qt2.x1, _qt2.x2, _qt2.x3, -_qt1.x0, -_qt1.x1, -_qt1.x2, -_qt1.x3, _qt2);

    const q2 = _qt2.x0 / b0;
    qdMul1(b0, b1, b2, b3, q2, _qt1);
    qdAdd(_qt2.x0, _qt2.x1, _qt2.x2, _qt2.x3, -_qt1.x0, -_qt1.x1, -_qt1.x2, -_qt1.x3, _qt2);

    const q3 = _qt2.x0 / b0;
    qdMul1(b0, b1, b2, b3, q3, _qt1);
    qdAdd(_qt2.x0, _qt2.x1, _qt2.x2, _qt2.x3, -_qt1.x0, -_qt1.x1, -_qt1.x2, -_qt1.x3, _qt2);

    const q4 = _qt2.x0 / b0;
    return qdRenorm5(q0, q1, q2, q3, q4, out);
  }

  static add1(X: Quad, f: float, out: Quad = X): Quad {
    return qdAdd(X.x0, X.x1, X.x2, X.x3, f, 0.0, 0.0, 0.0, out);
  }

  static sub1(X: Quad, f: float, out: Quad = X): Quad {
    return qdAdd(X.x0, X.x1, X.x2, X.x3, -f, 0.0, 0.0, 0.0, out);
  }

  static mul1(X: Quad, f: float, out: Quad = X): Quad {
    return qdMul1(X.x0, X.x1, X.x2, X.x3, f, out);
  }

  static div1(X: Quad, f: float, out: Quad = X): Quad {
    _qt3.set(f, 0.0, 0.0, 0.0);
    return Quad.div(X, _qt3, out);
  }

  static sqr(X: Quad, out: Quad = X): Quad {
    return qdSqr(X.x0, X.x1, X.x2, X.x3, out);
  }

  static inv(X: Quad, out: Quad = X): Quad {
    _qt3.copy(X);
    _qt4.set(1.0, 0.0, 0.0, 0.0);
    return Quad.div(_qt4, _qt3, out);
  }

  /** 212-bit square root via float64 seed + 3 Newton refinements (53 -> 106 -> 212 bits). */
  static sqrt(X: Quad, out: Quad = X): Quad {
    if (X.x0 === 0.0) return out.set(0.0, 0.0, 0.0, 0.0);
    if (X.x0 < 0.0) return out.set(NaN, NaN, NaN, NaN);
    _qSqrtA.copy(X);
    out.set(Math.sqrt(X.x0), 0.0, 0.0, 0.0);
    for (let i = 0; i < 3; i++) {
      Quad.div(_qSqrtA, out, _qSqrtT);
      Quad.add(out, _qSqrtT);
      out.x0 *= 0.5; out.x1 *= 0.5; out.x2 *= 0.5; out.x3 *= 0.5;
    }
    return out;
  }

  static mulPow2(X: Quad, n: int, out: Quad = X): Quad {
    const scale = Math.pow(2.0, n);
    out.x0 = X.x0 * scale; out.x1 = X.x1 * scale; out.x2 = X.x2 * scale; out.x3 = X.x3 * scale;
    return out;
  }

  static powN(X: Quad, n: int, out: Quad = X): Quad {
    if (n === 0) return out.set(1.0, 0.0, 0.0, 0.0);
    if (n === 1) return out === X ? out : out.copy(X);
    if (n === 2) return Quad.sqr(X, out);
    let negExp = false;
    let e = n;
    if (e < 0) { negExp = true; e = -e; }
    _qPowBase.copy(X);
    _qPowAcc.set(1.0, 0.0, 0.0, 0.0);
    while (e > 0) {
      if (e & 1) Quad.mul(_qPowAcc, _qPowBase);
      e >>>= 1;
      if (e > 0) Quad.sqr(_qPowBase);
    }
    out.copy(_qPowAcc);
    return negExp ? Quad.inv(out) : out;
  }

  /**
   * Fused zero-allocation 212-bit Mandelbrot step `(zx, zy) = (zx + i*zy)^2 + (cx + i*cy)`.
   * Branchless Hida–Li–Bailey `sqr` + `mul` + `add` (14 EFTs total, 0 heap allocations).
   */
  static csqrAdd(zx: Quad, zy: Quad, cx: Quad, cy: Quad): void {
    const x0 = zx.x0, x1 = zx.x1, x2 = zx.x2, x3 = zx.x3;
    const y0 = zy.x0, y1 = zy.x1, y2 = zy.x2, y3 = zy.x3;
    qdSqr(x0, x1, x2, x3, _qt1);
    qdSqr(y0, y1, y2, y3, _qt2);
    qdMul(x0, x1, x2, x3, y0, y1, y2, y3, _qt3);
    qdAdd(_qt1.x0, _qt1.x1, _qt1.x2, _qt1.x3, -_qt2.x0, -_qt2.x1, -_qt2.x2, -_qt2.x3, _qt1);
    qdAdd(_qt1.x0, _qt1.x1, _qt1.x2, _qt1.x3, cx.x0, cx.x1, cx.x2, cx.x3, zx);
    qdAdd(2.0 * _qt3.x0, 2.0 * _qt3.x1, 2.0 * _qt3.x2, 2.0 * _qt3.x3, cy.x0, cy.x1, cy.x2, cy.x3, zy);
  }

  /* Static comparisons */

  static cmp(X: Quad, Y: Quad): int {
    if (X.x0 !== Y.x0) return X.x0 < Y.x0 ? -1 : 1;
    if (X.x1 !== Y.x1) return X.x1 < Y.x1 ? -1 : 1;
    if (X.x2 !== Y.x2) return X.x2 < Y.x2 ? -1 : 1;
    return X.x3 < Y.x3 ? -1 : (X.x3 > Y.x3 ? 1 : 0);
  }
  static eq(X: Quad, Y: Quad): boolean { return X.x0 === Y.x0 && X.x1 === Y.x1 && X.x2 === Y.x2 && X.x3 === Y.x3; }
  static ne(X: Quad, Y: Quad): boolean { return !Quad.eq(X, Y); }
  static gt(X: Quad, Y: Quad): boolean { return Quad.cmp(X, Y) > 0; }
  static lt(X: Quad, Y: Quad): boolean { return Quad.cmp(X, Y) < 0; }
  static ge(X: Quad, Y: Quad): boolean { return Quad.cmp(X, Y) >= 0; }
  static le(X: Quad, Y: Quad): boolean { return Quad.cmp(X, Y) <= 0; }

  /* Instance wrappers (non-mutating by default; pass `out` for zero allocations) */

  isZero(): boolean { return Quad.isZero(this); }
  add(y: Quad | float, out?: Quad): Quad {
    const dst = out !== undefined ? out : new Quad();
    return y instanceof Quad ? Quad.add(this, y, dst) : Quad.add1(this, y, dst);
  }
  sub(y: Quad | float, out?: Quad): Quad {
    const dst = out !== undefined ? out : new Quad();
    return y instanceof Quad ? Quad.sub(this, y, dst) : Quad.sub1(this, y, dst);
  }
  mul(y: Quad | float, out?: Quad): Quad {
    const dst = out !== undefined ? out : new Quad();
    return y instanceof Quad ? Quad.mul(this, y, dst) : Quad.mul1(this, y, dst);
  }
  div(y: Quad | float, out?: Quad): Quad {
    const dst = out !== undefined ? out : new Quad();
    return y instanceof Quad ? Quad.div(this, y, dst) : Quad.div1(this, y, dst);
  }
  abs(out?: Quad): Quad { return Quad.abs(this, out !== undefined ? out : new Quad()); }
  neg(out?: Quad): Quad { return Quad.neg(this, out !== undefined ? out : new Quad()); }
  inv(out?: Quad): Quad { return Quad.inv(this, out !== undefined ? out : new Quad()); }
  sqr(out?: Quad): Quad { return Quad.sqr(this, out !== undefined ? out : new Quad()); }
  sqrt(out?: Quad): Quad { return Quad.sqrt(this, out !== undefined ? out : new Quad()); }
  mulPow2(n: int, out?: Quad): Quad { return Quad.mulPow2(this, n, out !== undefined ? out : new Quad()); }
  powN(n: int, out?: Quad): Quad { return Quad.powN(this, n, out !== undefined ? out : new Quad()); }
  cmp(y: Quad): int { return Quad.cmp(this, y); }
  eq(y: Quad): boolean { return Quad.eq(this, y); }
  ne(y: Quad): boolean { return Quad.ne(this, y); }
  gt(y: Quad): boolean { return Quad.gt(this, y); }
  lt(y: Quad): boolean { return Quad.lt(this, y); }
  ge(y: Quad): boolean { return Quad.ge(this, y); }
  le(y: Quad): boolean { return Quad.le(this, y); }
}

const _Q_ZERO = Object.freeze(new Quad(0.0, 0.0, 0.0, 0.0));
const _Q_ONE = Object.freeze(new Quad(1.0, 0.0, 0.0, 0.0));
const _Q_TWO = Object.freeze(new Quad(2.0, 0.0, 0.0, 0.0));
const _Q_PI = Object.freeze(new Quad(3.141592653589793, 1.2246467991473532e-16, -2.9947698097183397e-33, 1.1124542208633655e-49));
const _Q_E = Object.freeze(new Quad(2.718281828459045, 1.4456468917292502e-16, -2.1277171080381768e-33, 1.5156301598412191e-49));
const _Q_LOG2 = Object.freeze(new Quad(LOG2_HI, LOG2_LO, 5.707708438416212e-34, -3.5824322106018114e-50));

const _qt1 = new Quad();
const _qt2 = new Quad();
const _qt3 = new Quad();
const _qt4 = new Quad();
const _qSqrtA = new Quad();
const _qSqrtT = new Quad();
const _qPowBase = new Quad();
const _qPowAcc = new Quad();

export default Double;
