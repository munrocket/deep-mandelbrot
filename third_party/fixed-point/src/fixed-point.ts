/**
 * fixed-point — Fast binary limb-aligned BigInt fixed-point arithmetic library.
 *
 * Represents real values as `bn * 2^-bits` using native V8 BigInt (exact 64-bit
 * limb alignment for zero intra-limb shifting on `>> B`).
 *
 * Shares an identical API with `double.js`:
 *   - Static methods mutate their first argument `X` in place and return `X`
 *     (zero object allocation in hot loops).
 *   - Instance methods are non-mutating and return a new `FixedPoint`.
 *   - Deep-zoom utilities (`frexp`, `log10Abs`, `negLog10Abs`, `deltaDivScale`,
 *     `bitsForDigits`, `binToNumber`, `csqrAdd`, significant-digit rounding) are
 *     built directly in.
 */

type float = number;
type int = number;

export interface DoubleLike {
  hi: float;
  lo: float;
}

export interface FrexpParts {
  m: float;
  e: int;
}

const LOG2_10: float = Math.LOG2E * Math.LN10; // 3.321928094887362
const LOG10_2: float = Math.LOG10E * Math.LN2; // 0.3010299956639812
const GUARD_BITS: int = 16;
const DEFAULT_BITS: int = 64;
const INV_2_64: float = 2 ** -64;
const TWO_52: float = 2 ** 52;
const TWO_53: float = 2 ** 53;
const TWO_54: float = 2 ** 54;
const TWO_32: float = 4294967296;

// Reusable IEEE-754 bit-extraction buffer (zero per-call allocation).
const _f64Buf = new Float64Array(1);
const _u32Buf = new Uint32Array(_f64Buf.buffer);

// Leading-bit length table for hex digits '0'..'f'.
const HEX_LEAD = new Uint8Array(103);
HEX_LEAD[49] = 1; // '1'
HEX_LEAD[50] = 2; HEX_LEAD[51] = 2; // '2'..'3'
HEX_LEAD[52] = 3; HEX_LEAD[53] = 3; HEX_LEAD[54] = 3; HEX_LEAD[55] = 3; // '4'..'7'
HEX_LEAD[56] = 4; HEX_LEAD[57] = 4; // '8'..'9'
HEX_LEAD[97] = 4; HEX_LEAD[98] = 4; HEX_LEAD[99] = 4; // 'a'..'c'
HEX_LEAD[100] = 4; HEX_LEAD[101] = 4; HEX_LEAD[102] = 4; // 'd'..'f'

// Fast array + Map caches for BigInt shifts and powers of two (zero alloc in hot loops).
const _shiftArr: bigint[] = new Array(4096);
const _shiftMap = new Map<int, bigint>();
const _drop64Arr: bigint[] = new Array(4096);
const _drop64Map = new Map<int, bigint>();
const _pow2Arr: bigint[] = new Array(4096);
const _pow2Map = new Map<int, bigint>();

function shiftBig(n: int): bigint {
  if (n >= 0 && n < 4096) {
    let s = _shiftArr[n];
    if (s === undefined) {
      s = BigInt(n);
      _shiftArr[n] = s;
    }
    return s;
  }
  let s = _shiftMap.get(n);
  if (s === undefined) {
    s = BigInt(n);
    _shiftMap.set(n, s);
  }
  return s;
}

function drop64Big(bits: int): bigint {
  if (bits >= 64 && bits < 4096) {
    let s = _drop64Arr[bits];
    if (s === undefined) {
      s = BigInt(bits - 64);
      _drop64Arr[bits] = s;
    }
    return s;
  }
  let s = _drop64Map.get(bits);
  if (s === undefined) {
    s = BigInt(bits - 64);
    _drop64Map.set(bits, s);
  }
  return s;
}

function pow2Big(n: int): bigint {
  if (n <= 0) return 1n;
  if (n < 4096) {
    let p = _pow2Arr[n];
    if (p === undefined) {
      p = 1n << shiftBig(n);
      _pow2Arr[n] = p;
    }
    return p;
  }
  let p = _pow2Map.get(n);
  if (p === undefined) {
    p = 1n << shiftBig(n);
    if (_pow2Map.size < 512) _pow2Map.set(n, p);
  }
  return p;
}

// Memoized powers of 10n (populated on demand via binary exponentiation).
const _pow10Cache = new Map<int, bigint>([
  [0, 1n],
  [1, 10n],
  [2, 100n],
  [4, 10000n],
  [8, 100000000n],
  [16, 10000000000000000n],
]);

function pow10(n: int): bigint {
  if (n <= 0) return 1n;
  let v = _pow10Cache.get(n);
  if (v !== undefined) return v;
  const half = pow10(n >>> 1);
  v = (n & 1) ? half * half * 10n : half * half;
  if (_pow10Cache.size < 256) _pow10Cache.set(n, v);
  return v;
}

/** Exact bit length of a non-negative BigInt (`0n -> 0`, `1n -> 1`, `2n -> 2`). */
export function bitLength(mag: bigint): int {
  if (mag === 0n) return 0;
  if (mag < 0n) mag = -mag;
  const hex = mag.toString(16);
  return ((hex.length - 1) << 2) + HEX_LEAD[hex.charCodeAt(0)];
}

/** Scale `m * 2^exp` into IEEE-754 float64 without intermediate underflow/overflow. */
function ldexp(m: float, exp: int): float {
  if (m === 0 || exp === 0) return m;
  if (exp > 1023) {
    if (exp > 2098) return m > 0 ? Infinity : -Infinity;
    const h = exp >> 1;
    return m * (2 ** h) * (2 ** (exp - h));
  }
  if (exp < -1022) {
    if (exp < -2098) return 0;
    const h = exp >> 1;
    return m * (2 ** h) * (2 ** (exp - h));
  }
  return m * (2 ** exp);
}

/**
 * Signed right-shift by `shift > 0` bits with round-half-to-even.
 */
export function shiftRightRoundHalfEven(k: bigint, shift: int): bigint {
  if (shift <= 0) return shift === 0 ? k : k << shiftBig(-shift);
  if (k === 0n) return 0n;
  const neg = k < 0n;
  const mag = neg ? -k : k;
  const s1 = shiftBig(shift - 1);
  const q2 = mag >> s1;
  let r = q2 >> 1n;
  if ((q2 & 1n) === 1n) {
    if ((q2 & 2n) === 2n || (q2 << s1) !== mag) r += 1n;
  }
  return neg ? -r : r;
}

/**
 * Signed integer division `num / den` (`den > 0n`) with round-half-to-even.
 */
export function divRoundHalfEven(num: bigint, den: bigint): bigint {
  if (num === 0n) return 0n;
  if (den < 0n) {
    num = -num;
    den = -den;
  }
  const neg = num < 0n;
  const mag = neg ? -num : num;
  const q = mag / den;
  const rem = mag - q * den;
  const twice = rem << 1n;
  let r = q;
  if (twice > den || (twice === den && (q & 1n) === 1n)) r = q + 1n;
  return neg ? -r : r;
}

/**
 * Exact integer square root `floor(sqrt(n))` for `n >= 0n`, seeded from float64
 * for ~53 bits of initial accuracy (converges in <= 6 Newton steps even at 3500 bits).
 */
function isqrt(n: bigint): bigint {
  if (n <= 0n) return 0n;
  if (n < 4n) return 1n;
  const bl = bitLength(n);
  let x: bigint;
  if (bl <= 53) {
    x = BigInt(Math.floor(Math.sqrt(Number(n))));
  } else {
    // Take top ~52 bits, ensure even shift so sqrt(top * 2^(2k)) = sqrt(top) * 2^k.
    const rawShift = bl - 52;
    const shift = (rawShift & 1) ? rawShift - 1 : rawShift;
    const top = Number(n >> shiftBig(shift));
    const s = Math.floor(Math.sqrt(top));
    x = BigInt(s) << shiftBig(shift >>> 1);
    if (x === 0n) x = 1n;
  }
  // Newton refinement: x_{k+1} = floor((x_k + floor(n / x_k)) / 2).
  let prev = 0n;
  while (true) {
    const y = (x + n / x) >> 1n;
    if (y === x || y === prev) return x < y ? x : y;
    prev = x;
    x = y;
  }
}

/**
 * Exact IEEE-754 float64 -> fixed-point `BigInt` (`roundHalfEven(x * 2^bits)`).
 * Zero decimal string round-trips; handles subnormals and full float64 range.
 */
function f64ToFixedBigInt(x: float, bits: int): bigint {
  if (x === 0 || !Number.isFinite(x)) return 0n;
  _f64Buf[0] = x;
  const lo = _u32Buf[0];
  const hi = _u32Buf[1];
  const neg = (hi >>> 31) !== 0;
  const expBits = (hi >>> 20) & 0x7ff;
  const mantHi = hi & 0xfffff;
  let mant: bigint;
  let exp: int;
  if (expBits === 0) {
    // Subnormal: value = mant * 2^-1074
    mant = (BigInt(mantHi) << 32n) | BigInt(lo);
    exp = -1074;
  } else {
    // Normal: value = (2^52 + mant) * 2^(expBits - 1075)
    mant = (BigInt(mantHi | 0x100000) << 32n) | BigInt(lo);
    exp = expBits - 1075;
  }
  const shift = exp + bits;
  const mag = shift >= 0
    ? mant << shiftBig(shift)
    : shiftRightRoundHalfEven(mant, -shift);
  return neg ? -mag : mag;
}

/** Minimum 64-bit aligned fractional bits needed to represent finite float64 `x` exactly. */
function minBitsForFloat64(x: float): int {
  if (x === 0 || !Number.isFinite(x)) return DEFAULT_BITS;
  _f64Buf[0] = x;
  const expBits = (_u32Buf[1] >>> 20) & 0x7ff;
  const exp = expBits === 0 ? -1074 : expBits - 1075;
  if (exp >= -DEFAULT_BITS) return DEFAULT_BITS;
  return ((-exp) + 63) & ~63;
}

/**
 * Fast conversion of signed binary fixed-point `bn * 2^-bits` to IEEE-754 float64.
 * Fast path uses a single 64-bit-aligned right shift `bn >> (bits - 64)` when
 * `|top| >= 2^52` (nearly all Mandelbrot orbit samples with `|Z| >= 2^-12`).
 */
export function binToNumber(bn: bigint, bits: int, drop64?: bigint): float {
  if (bn === 0n) return 0;
  if (bits >= 64) {
    const d = drop64 !== undefined ? drop64 : drop64Big(bits);
    const top = Number(bn >> d);
    const absTop = top < 0 ? -top : top;
    if (absTop >= TWO_52 && Number.isFinite(absTop)) {
      return top * INV_2_64;
    }
  }
  const neg = bn < 0n;
  const mag = neg ? -bn : bn;
  const bl = bitLength(mag);
  const shift = bl - 54;
  let mant: float;
  if (shift > 0) {
    mant = Number(mag >> shiftBig(shift));
  } else if (shift < 0) {
    mant = Number(mag) * (2 ** -shift);
  } else {
    mant = Number(mag);
  }
  const v = ldexp(mant, shift - bits);
  return neg ? -v : v;
}

/**
 * Significant-bit mantissa budget for `digits` decimal significant digits
 * (with 16 guard bits so rounding artifacts vanish).
 */
function mantissaBitsForDigits(digits: int): int {
  const d = Math.max(2, digits | 0);
  return Math.ceil(d * LOG2_10) + GUARD_BITS;
}

/**
 * Fast mantissa-bounded constructor for rounded camera/view arithmetic.
 * Avoids `bitLength()` / `.toString(16)` on the 99% common path via cached `pow2Big`
 * bounds while always preserving at least `mantissaBitsForDigits(d)` bits (16+ guard bits).
 */
function makeRounded(bn: bigint, bits: int, digits: int): FixedPoint {
  const d = Math.max(2, digits | 0);
  if (bn === 0n) return new FixedPoint(0n, DEFAULT_BITS, d);
  const targetBits = mantissaBitsForDigits(d);
  const mag = bn < 0n ? -bn : bn;
  // Fast path 1: already within targetBits + 16 slack -> zero bitLength, zero shift!
  if (mag < pow2Big(targetBits + 16)) {
    return new FixedPoint(bn, bits, d);
  }
  // Fast path 2: normal-range product (|val| >= 2^-8) with excess fractional bits -> single shift!
  const dropFast = bits - targetBits - 8;
  if (dropFast > 0 && mag >= pow2Big(bits - 8)) {
    return new FixedPoint(bn >> shiftBig(dropFast), targetBits + 8, d);
  }
  // General path (ultra-deep |val| < 2^-8 or huge |val|): exact bitLength trim.
  const bl = bitLength(mag);
  if (bl > targetBits && bits > 0) {
    const drop = Math.min(bl - targetBits, bits);
    return new FixedPoint(bn >> shiftBig(drop), bits - drop, d);
  }
  return new FixedPoint(bn, bits, d);
}

/**
 * Align `X` in place to at most `mantissaBitsForDigits(digits)` significant bits.
 */
function roundMantissaInPlace(X: FixedPoint, digits: int): FixedPoint {
  const r = makeRounded(X.bn, X.bits, digits);
  X.bn = r.bn;
  X.bits = r.bits;
  X.sig = r.sig;
  return X;
}

/** Format `bn * 2^-bits` to decimal or scientific string with `sig` significant digits. */
function formatFixed(bn: bigint, bits: int, sig: int, forceScientific: boolean): string {
  if (bn === 0n) return '0';
  const neg = bn < 0n;
  const mag = neg ? -bn : bn;
  const bl = bitLength(mag);
  const d = Math.max(1, sig | 0);

  let exp10 = Math.floor((bl - 1 - bits) * LOG10_2);
  const hiBound = pow10(d);
  const loBound = pow10(d - 1);

  const computeScaled = (e10: int): bigint => {
    const p = d - 1 - e10;
    if (p >= 0) {
      return shiftRightRoundHalfEven(mag * pow10(p), bits);
    }
    return divRoundHalfEven(mag, pow10(-p) << shiftBig(bits));
  };

  let scaled = computeScaled(exp10);
  if (scaled >= hiBound) {
    exp10 += 1;
    scaled = computeScaled(exp10);
    if (scaled >= hiBound) {
      exp10 += 1;
      scaled = loBound;
    }
  } else if (scaled < loBound) {
    exp10 -= 1;
    scaled = computeScaled(exp10);
    if (scaled >= hiBound) {
      exp10 += 1;
      scaled = loBound;
    }
  }

  const trimmed = scaled.toString().replace(/0+$/, '') || '0';
  const sign = neg ? '-' : '';

  if (forceScientific || exp10 < -300 || exp10 >= 300) {
    const mant = trimmed.length > 1 ? `${trimmed[0]}.${trimmed.slice(1)}` : trimmed;
    return `${sign}${mant}e${exp10}`;
  }

  const dotPos = exp10 + 1;
  if (dotPos <= 0) {
    return `${sign}0.${'0'.repeat(-dotPos)}${trimmed}`;
  }
  if (dotPos >= trimmed.length) {
    return `${sign}${trimmed}${'0'.repeat(dotPos - trimmed.length)}`;
  }
  return `${sign}${trimmed.slice(0, dotPos)}.${trimmed.slice(dotPos)}`;
}

// ============================================================================
// FixedPoint class — identical API to Double
// ============================================================================

export class FixedPoint {
  bn: bigint;
  bits: int;
  sig: int;

  /** Monomorphic constructor: `value = bn * 2^-bits`. */
  constructor(bn: bigint = 0n, bits: int = DEFAULT_BITS, sig: int = 0) {
    this.bn = bn;
    this.bits = bits;
    this.sig = sig;
  }

  /** Mutate this FixedPoint in place (zero allocation). */
  set(bn: bigint, bits: int = this.bits, sig: int = 0): FixedPoint {
    this.bn = bn;
    this.bits = bits;
    this.sig = sig;
    return this;
  }

  /** Copy value from another FixedPoint in place (zero allocation). */
  copy(X: FixedPoint): FixedPoint {
    this.bn = X.bn;
    this.bits = X.bits;
    this.sig = X.sig;
    return this;
  }

  /** Rescale this FixedPoint in place to `targetBits` fractional bits (round-half-even when shrinking). */
  rescale(targetBits: int): FixedPoint {
    const diff = targetBits - this.bits;
    if (diff > 0) {
      this.bn = this.bn << shiftBig(diff);
      this.bits = targetBits;
    } else if (diff < 0) {
      this.bn = shiftRightRoundHalfEven(this.bn, -diff);
      this.bits = targetBits;
    }
    return this;
  }

  // ---- Static precision & limb helpers ------------------------------------

  static get LOG2_10(): float { return LOG2_10; }
  static get LOG10_2(): float { return LOG10_2; }
  static get GUARD_BITS(): int { return GUARD_BITS; }
  static get DEFAULT_BITS(): int { return DEFAULT_BITS; }

  /** Fractional bits for `digits` decimal digits (`align64=true` aligns to 64-bit V8 BigInt limbs). */
  static bitsForDigits(digits: int, align64: boolean = true): int {
    const raw = Math.ceil(Math.max(2, digits | 0) * LOG2_10) + GUARD_BITS;
    return align64 ? (raw + 63) & ~63 : raw;
  }

  /** Approximate reliable decimal digits for `bits` fractional bits (excluding guard bits). */
  static digitsForBits(bits: int): int {
    return Math.max(1, Math.floor(Math.max(1, bits - GUARD_BITS) * LOG10_2));
  }

  /** Cached `BigInt(bits)` shift exponent (zero allocation in hot loops). */
  static shiftFor(bits: int): bigint {
    return shiftBig(bits);
  }

  /** Cached `BigInt(bits - 64)` shift exponent for fast 64-bit top-limb conversion. */
  static drop64For(bits: int): bigint {
    return drop64Big(bits);
  }

  /** Exact bit length of `|mag|`. */
  static bitLength(mag: bigint): int {
    return bitLength(mag);
  }

  /** Fast signed fixed-point `bn * 2^-bits` -> IEEE-754 float64. */
  static binToNumber(bn: bigint, bits: int, drop64?: bigint): float {
    return binToNumber(bn, bits, drop64);
  }

  /** Signed right-shift with round-half-to-even. */
  static shiftRightRoundHalfEven(k: bigint, shift: int): bigint {
    return shiftRightRoundHalfEven(k, shift);
  }

  /** Signed BigInt division with round-half-to-even. */
  static divRoundHalfEven(num: bigint, den: bigint): bigint {
    return divRoundHalfEven(num, den);
  }

  // ---- Static factories ---------------------------------------------------

  static clone(X: FixedPoint): FixedPoint {
    return new FixedPoint(X.bn, X.bits, X.sig);
  }

  /** Exact IEEE-754 float64 -> FixedPoint (no decimal string round-trip). */
  static fromNumber(x: float, bits?: int): FixedPoint {
    if (x === 0 || !Number.isFinite(x)) {
      return new FixedPoint(0n, bits !== undefined ? bits : DEFAULT_BITS, 0);
    }
    const b = bits !== undefined ? bits : minBitsForFloat64(x);
    const sig = bits !== undefined ? 0 : 16;
    return new FixedPoint(f64ToFixedBigInt(x, b), b, sig);
  }

  /** Exact integer `BigInt` -> FixedPoint (`n * 2^bits`). */
  static fromBigInt(n: bigint, bits: int = DEFAULT_BITS): FixedPoint {
    return new FixedPoint(n << shiftBig(bits), bits, 0);
  }

  /** Wrap raw scaled fixed-point `bn * 2^-bits`. */
  static fromBigIntFixed(bn: bigint, bits: int, sig: int = 0): FixedPoint {
    return new FixedPoint(bn, bits, sig);
  }

  /** Exact 106-bit conversion from a `Double` (`{ hi, lo }`) without string round-trips. */
  static fromDouble(d: DoubleLike, bits?: int): FixedPoint {
    let b: int;
    if (bits !== undefined) {
      b = bits;
    } else {
      const bHi = minBitsForFloat64(d.hi);
      const bLo = d.lo !== 0 ? minBitsForFloat64(d.lo) : DEFAULT_BITS;
      b = Math.max(128, bHi, bLo);
    }
    const bn = f64ToFixedBigInt(d.hi, b) + f64ToFixedBigInt(d.lo, b);
    return new FixedPoint(bn, b, 0);
  }

  /**
   * Parse decimal or scientific string (`-0.7436...`, `2.667e-1000`, `.5`, etc.)
   * into exact round-half-even binary fixed-point. Auto-selects `bits` when
   * omitted so ultra-deep values like `2.667e-1000` never underflow.
   */
  static fromString(str: string, bits?: int): FixedPoint {
    const s = str.trim();
    const m = /^([+-]?)(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:[eE]([+-]?\d+))?$/.exec(s);
    if (!m) {
      throw new Error(`FixedPoint.fromString: invalid number "${str}"`);
    }
    const neg = m[1] === '-';
    const intPart = m[2] || '';
    const fracPart = m[3] || m[4] || '';
    const exp10 = m[5] ? parseInt(m[5], 10) : 0;

    const rawDigits = (intPart + fracPart).replace(/^0+/, '');
    if (!rawDigits) {
      return new FixedPoint(0n, bits !== undefined ? bits : DEFAULT_BITS, 0);
    }

    const inputSig = rawDigits.length;
    const decExp = exp10 - fracPart.length;
    const mag10 = decExp + inputSig - 1; // floor(log10(|val|))

    let b: int;
    if (bits !== undefined) {
      b = bits;
    } else {
      const minSig = Math.max(inputSig, 18);
      const need = Math.ceil((minSig - mag10) * LOG2_10) + GUARD_BITS;
      b = need <= DEFAULT_BITS ? DEFAULT_BITS : (need + 63) & ~63;
    }

    const decInt = BigInt(rawDigits);
    let mag: bigint;
    if (decExp >= 0) {
      mag = (decInt * pow10(decExp)) << shiftBig(b);
    } else {
      mag = divRoundHalfEven(decInt << shiftBig(b), pow10(-decExp));
    }

    return new FixedPoint(neg ? -mag : mag, b, bits !== undefined ? 0 : inputSig);
  }

  /** Exact 159-bit conversion from a `Triple` (`{ x0, x1, x2 }`) without string round-trips. */
  static fromTriple(t: any, bits?: int): FixedPoint {
    let b: int;
    if (bits !== undefined) {
      b = bits;
    } else {
      b = Math.max(
        192,
        minBitsForFloat64(t.x0),
        t.x1 !== 0 ? minBitsForFloat64(t.x1) : DEFAULT_BITS,
        t.x2 !== 0 ? minBitsForFloat64(t.x2) : DEFAULT_BITS,
      );
    }
    const bn = f64ToFixedBigInt(t.x0, b)
      + f64ToFixedBigInt(t.x1, b)
      + f64ToFixedBigInt(t.x2, b);
    return new FixedPoint(bn, b, 0);
  }

  /** Exact 212-bit conversion from a `Quad` (`{ x0, x1, x2, x3 }`) without string round-trips. */
  static fromQuad(q: any, bits?: int): FixedPoint {
    let b: int;
    if (bits !== undefined) {
      b = bits;
    } else {
      b = Math.max(
        256,
        minBitsForFloat64(q.x0),
        q.x1 !== 0 ? minBitsForFloat64(q.x1) : DEFAULT_BITS,
        q.x2 !== 0 ? minBitsForFloat64(q.x2) : DEFAULT_BITS,
        q.x3 !== 0 ? minBitsForFloat64(q.x3) : DEFAULT_BITS,
      );
    }
    const bn = f64ToFixedBigInt(q.x0, b)
      + f64ToFixedBigInt(q.x1, b)
      + f64ToFixedBigInt(q.x2, b)
      + f64ToFixedBigInt(q.x3, b);
    return new FixedPoint(bn, b, 0);
  }

  /** Coerce `FixedPoint | DoubleLike | TripleLike | QuadLike | number | bigint | string` into a `FixedPoint`. */
  static from(v: any, bits?: int): FixedPoint {
    if (v instanceof FixedPoint) {
      if (bits === undefined || v.bits === bits) return v;
      return FixedPoint.clone(v).rescale(bits);
    }
    if (typeof v === 'number') return FixedPoint.fromNumber(v, bits);
    if (typeof v === 'bigint') return FixedPoint.fromBigInt(v, bits !== undefined ? bits : DEFAULT_BITS);
    if (typeof v === 'string') return FixedPoint.fromString(v, bits);
    if (v && typeof v.hi === 'number' && typeof v.lo === 'number') {
      return FixedPoint.fromDouble(v, bits);
    }
    if (v && typeof v.x0 === 'number' && typeof v.x1 === 'number' && typeof v.x2 === 'number') {
      return typeof v.x3 === 'number' ? FixedPoint.fromQuad(v, bits) : FixedPoint.fromTriple(v, bits);
    }
    return FixedPoint.fromString(String(v), bits);
  }

  // ---- Constants ----------------------------------------------------------

  static get Zero(): FixedPoint { return new FixedPoint(0n, DEFAULT_BITS, 0); }
  static get One(): FixedPoint { return new FixedPoint(1n << 64n, DEFAULT_BITS, 1); }
  static get Two(): FixedPoint { return new FixedPoint(2n << 64n, DEFAULT_BITS, 1); }

  // ---- Conversions & deep-zoom utilities ----------------------------------

  /** Fast IEEE-754 float64 value. */
  toNumber(): float {
    return binToNumber(this.bn, this.bits);
  }

  /** Rescaled signed fixed-point `BigInt` (`roundHalfEven(this * 2^targetBits)`). */
  toBigIntFixed(targetBits: int): bigint {
    const diff = targetBits - this.bits;
    if (diff === 0) return this.bn;
    if (diff > 0) return this.bn << shiftBig(diff);
    return shiftRightRoundHalfEven(this.bn, -diff);
  }

  /** Exact 106-bit `{ hi, lo }` pair (compatible with `Double.fromParts` / `Double.fromFixedPoint`). */
  toDouble(): DoubleLike {
    const hi = binToNumber(this.bn, this.bits);
    if (hi === 0 || !Number.isFinite(hi)) return { hi, lo: 0 };
    const hiBn = f64ToFixedBigInt(hi, this.bits);
    const rem = this.bn - hiBn;
    const lo = binToNumber(rem, this.bits);
    return { hi, lo };
  }

  /**
   * Binary floating decomposition `{ m, e }` with `|m| in [0.5, 1)` and
   * `this ~= m * 2^e`. Works down to `1e-10000+` where float64 flushes to 0.
   */
  frexp(): FrexpParts {
    if (this.bn === 0n) return { m: 0, e: 0 };
    const neg = this.bn < 0n;
    const mag = neg ? -this.bn : this.bn;
    const bl = bitLength(mag);
    const shift = bl - 54;
    let m: float;
    if (shift > 0) {
      m = Number(mag >> shiftBig(shift)) / TWO_54;
    } else if (shift < 0) {
      m = Number(mag) / (2 ** bl);
    } else {
      m = Number(mag) / TWO_54;
    }
    let e = bl - this.bits;
    if (m >= 1) {
      m *= 0.5;
      e += 1;
    }
    return { m: neg ? -m : m, e };
  }

  /** `log10(|this|)` in O(1) via `frexp()` (works at arbitrary depth). */
  log10Abs(): float {
    if (this.bn === 0n) return -Infinity;
    const { m, e } = this.frexp();
    return (Math.log2(Math.abs(m)) + e) * LOG10_2;
  }

  /** `-log10(|this|)` snapped to nearest integer within `1e-9` (null if zero). */
  negLog10Abs(): float | null {
    if (this.bn === 0n) return null;
    const v = -this.log10Abs();
    const nearest = Math.round(v);
    return Math.abs(v - nearest) < 1e-9 ? nearest : v;
  }

  /** Format as decimal string (switches to scientific outside `10^-300..10^300`). */
  toString(digits?: int): string {
    if (this.bn === 0n) return '0';
    const sig = digits !== undefined
      ? digits
      : (this.sig > 0 ? this.sig : FixedPoint.digitsForBits(this.bits));
    return formatFixed(this.bn, this.bits, sig, false);
  }

  /** Format in scientific notation with `digits` significant digits. */
  toScientific(digits?: int): string {
    if (this.bn === 0n) return '0';
    const sig = digits !== undefined
      ? digits
      : (this.sig > 0 ? this.sig : FixedPoint.digitsForBits(this.bits));
    return formatFixed(this.bn, this.bits, sig, true);
  }

  /**
   * Exact `(a - b) / (scaleM * 2^scaleE)` as float64 without intermediate
   * underflow even when `|a - b| ~ 1e-1000`.
   */
  static deltaDivScale(a: FixedPoint, b: FixedPoint, scaleM: float, scaleE: int): float {
    let diffBn: bigint;
    let diffBits: int;
    if (a.bits === b.bits) {
      diffBn = a.bn - b.bn;
      diffBits = a.bits;
    } else if (a.bits > b.bits) {
      diffBn = a.bn - (b.bn << shiftBig(a.bits - b.bits));
      diffBits = a.bits;
    } else {
      diffBn = (a.bn << shiftBig(b.bits - a.bits)) - b.bn;
      diffBits = b.bits;
    }
    if (diffBn === 0n) return 0;
    const neg = diffBn < 0n;
    const mag = neg ? -diffBn : diffBn;
    const bl = bitLength(mag);
    const shift = bl - 54;
    let dm: float;
    if (shift > 0) {
      dm = Number(mag >> shiftBig(shift)) / TWO_54;
    } else if (shift < 0) {
      dm = Number(mag) / (2 ** bl);
    } else {
      dm = Number(mag) / TWO_54;
    }
    let de = bl - diffBits;
    if (dm >= 1) {
      dm *= 0.5;
      de += 1;
    }
    const q = (neg ? -dm : dm) / scaleM;
    return ldexp(q, de - scaleE);
  }

  // ---- Static in-place arithmetic (mutates X, returns X, zero alloc) ------

  static isZero(X: FixedPoint): boolean {
    return X.bn === 0n;
  }

  static abs(X: FixedPoint): FixedPoint {
    if (X.bn < 0n) X.bn = -X.bn;
    return X;
  }

  static neg(X: FixedPoint): FixedPoint {
    X.bn = -X.bn;
    return X;
  }

  static add(X: FixedPoint, Y: FixedPoint): FixedPoint {
    if (X.bits === Y.bits) {
      X.bn += Y.bn;
    } else if (X.bits > Y.bits) {
      X.bn += Y.bn << shiftBig(X.bits - Y.bits);
    } else {
      X.bn = (X.bn << shiftBig(Y.bits - X.bits)) + Y.bn;
      X.bits = Y.bits;
    }
    X.sig = 0;
    return X;
  }

  static sub(X: FixedPoint, Y: FixedPoint): FixedPoint {
    if (X.bits === Y.bits) {
      X.bn -= Y.bn;
    } else if (X.bits > Y.bits) {
      X.bn -= Y.bn << shiftBig(X.bits - Y.bits);
    } else {
      X.bn = (X.bn << shiftBig(Y.bits - X.bits)) - Y.bn;
      X.bits = Y.bits;
    }
    X.sig = 0;
    return X;
  }

  static mul(X: FixedPoint, Y: FixedPoint): FixedPoint {
    X.bn = (X.bn * Y.bn) >> shiftBig(Y.bits);
    X.sig = 0;
    return X;
  }

  static div(X: FixedPoint, Y: FixedPoint): FixedPoint {
    if (Y.bn === 0n) throw new RangeError('FixedPoint.div: division by zero');
    X.bn = divRoundHalfEven(X.bn << shiftBig(Y.bits), Y.bn);
    X.sig = 0;
    return X;
  }

  static add1(X: FixedPoint, f: float): FixedPoint {
    if (f !== 0) X.bn += f64ToFixedBigInt(f, X.bits);
    X.sig = 0;
    return X;
  }

  static sub1(X: FixedPoint, f: float): FixedPoint {
    if (f !== 0) X.bn -= f64ToFixedBigInt(f, X.bits);
    X.sig = 0;
    return X;
  }

  static mul1(X: FixedPoint, f: float): FixedPoint {
    if (f === 0 || X.bn === 0n) {
      X.bn = 0n;
    } else if (f === 1) {
      // no-op
    } else if (f === -1) {
      X.bn = -X.bn;
    } else if (f === 2) {
      X.bn <<= 1n;
    } else if (f === 0.5) {
      X.bn >>= 1n;
    } else {
      _f64Buf[0] = f;
      const lo = _u32Buf[0];
      const hi = _u32Buf[1];
      const neg = (hi >>> 31) !== 0;
      const expBits = (hi >>> 20) & 0x7ff;
      const mantHi = hi & 0xfffff;
      const mant = expBits === 0
        ? (BigInt(mantHi) << 32n) | BigInt(lo)
        : (BigInt(mantHi | 0x100000) << 32n) | BigInt(lo);
      const exp = expBits === 0 ? -1074 : expBits - 1075;
      const prod = X.bn * (neg ? -mant : mant);
      X.bn = exp >= 0 ? prod << shiftBig(exp) : prod >> shiftBig(-exp);
    }
    X.sig = 0;
    return X;
  }

  static div1(X: FixedPoint, f: float): FixedPoint {
    if (f === 0) throw new RangeError('FixedPoint.div1: division by zero');
    if (X.bn === 0n || f === 1) {
      X.sig = 0;
      return X;
    }
    if (f === -1) {
      X.bn = -X.bn;
      X.sig = 0;
      return X;
    }
    if (f === 2) {
      X.bn >>= 1n;
      X.sig = 0;
      return X;
    }
    const yBits = minBitsForFloat64(f);
    const yBn = f64ToFixedBigInt(f, yBits);
    X.bn = divRoundHalfEven(X.bn << shiftBig(yBits), yBn);
    X.sig = 0;
    return X;
  }

  static sqr(X: FixedPoint): FixedPoint {
    X.bn = (X.bn * X.bn) >> shiftBig(X.bits);
    X.sig = 0;
    return X;
  }

  static inv(X: FixedPoint): FixedPoint {
    if (X.bn === 0n) throw new RangeError('FixedPoint.inv: division by zero');
    X.bn = divRoundHalfEven(1n << shiftBig(X.bits << 1), X.bn);
    X.sig = 0;
    return X;
  }

  static sqrt(X: FixedPoint): FixedPoint {
    if (X.bn < 0n) throw new RangeError('FixedPoint.sqrt: negative input');
    X.bn = X.bn === 0n ? 0n : isqrt(X.bn << shiftBig(X.bits));
    X.sig = 0;
    return X;
  }

  /** Exact power-of-two scaling `X *= 2^n` (zero rounding error for `n >= 0`). */
  static mulPow2(X: FixedPoint, n: int): FixedPoint {
    if (n > 0) X.bn <<= shiftBig(n);
    else if (n < 0) X.bn = shiftRightRoundHalfEven(X.bn, -n);
    X.sig = 0;
    return X;
  }

  /** Binary exponentiation `X^n` for integer `n`. */
  static powN(X: FixedPoint, n: int): FixedPoint {
    const b = X.bits;
    const s = shiftBig(b);
    if (n === 0) {
      X.bn = 1n << s;
      X.sig = 0;
      return X;
    }
    if (n === 1) {
      X.sig = 0;
      return X;
    }
    if (n === 2) return FixedPoint.sqr(X);
    let negExp = false;
    let e = n;
    if (e < 0) {
      negExp = true;
      e = -e;
    }
    let acc = 1n << s;
    let base = X.bn;
    while (e > 0) {
      if (e & 1) acc = (acc * base) >> s;
      e >>>= 1;
      if (e > 0) base = (base * base) >> s;
    }
    X.bn = acc;
    X.sig = 0;
    return negExp ? FixedPoint.inv(X) : X;
  }

  /**
   * Fused Mandelbrot step `(zx, zy) = (zx + i*zy)^2 + (cx + i*cy)` in place.
   * Uses the 2-multiplication Karatsuba identity:
   *   `zx^2 - zy^2 = (zx - zy) * (zx + zy)`
   *   `2 * zx * zy = ((zx * zy) >> B) << 1`
   * Assumes `zx`, `zy`, `cx`, `cy` share `zx.bits` (hot orbit path).
   */
  static csqrAdd(zx: FixedPoint, zy: FixedPoint, cx: FixedPoint, cy: FixedPoint): void {
    const s = shiftBig(zx.bits);
    const rx = zx.bn;
    const ry = zy.bn;
    const nx = (((rx - ry) * (rx + ry)) >> s) + cx.bn;
    const xy = (rx * ry) >> s;
    zx.bn = nx;
    zy.bn = xy + xy + cy.bn;
  }

  // ---- Floating-style significant-digit ops (camera / view / URL math) ----

  /** Round `X` to `digits` significant decimal digits (fast binary mantissa trim). */
  static roundToDigits(X: FixedPoint, digits: int): FixedPoint {
    return makeRounded(X.bn, X.bits, digits);
  }

  /** Exact decimal significant-digit rounding (canonical for cache keys & URLs). */
  static trimToDigits(X: FixedPoint, digits: int): FixedPoint {
    const d = Math.max(2, digits | 0);
    if (X.bn === 0n) return new FixedPoint(0n, DEFAULT_BITS, d);
    return FixedPoint.fromString(formatFixed(X.bn, X.bits, d, false));
  }

  static addRounded(a: FixedPoint, b: FixedPoint, digits: int): FixedPoint {
    let bn: bigint;
    let bits: int;
    if (a.bits === b.bits) {
      bn = a.bn + b.bn;
      bits = a.bits;
    } else if (a.bits > b.bits) {
      bn = a.bn + (b.bn << shiftBig(a.bits - b.bits));
      bits = a.bits;
    } else {
      bn = (a.bn << shiftBig(b.bits - a.bits)) + b.bn;
      bits = b.bits;
    }
    return makeRounded(bn, bits, digits);
  }

  static subRounded(a: FixedPoint, b: FixedPoint, digits: int): FixedPoint {
    let bn: bigint;
    let bits: int;
    if (a.bits === b.bits) {
      bn = a.bn - b.bn;
      bits = a.bits;
    } else if (a.bits > b.bits) {
      bn = a.bn - (b.bn << shiftBig(a.bits - b.bits));
      bits = a.bits;
    } else {
      bn = (a.bn << shiftBig(b.bits - a.bits)) - b.bn;
      bits = b.bits;
    }
    return makeRounded(bn, bits, digits);
  }

  static mulRounded(a: FixedPoint, b: FixedPoint, digits: int): FixedPoint {
    const d = Math.max(2, digits | 0);
    if (a.bn === 0n || b.bn === 0n) return new FixedPoint(0n, DEFAULT_BITS, d);
    return makeRounded(a.bn * b.bn, a.bits + b.bits, d);
  }

  static divRounded(a: FixedPoint, b: FixedPoint, digits: int): FixedPoint {
    const d = Math.max(2, digits | 0);
    if (b.bn === 0n) throw new RangeError('FixedPoint.divRounded: division by zero');
    if (a.bn === 0n) return new FixedPoint(0n, DEFAULT_BITS, d);
    const targetBits = mantissaBitsForDigits(d);
    const aBl = bitLength(a.bn);
    const bBl = bitLength(b.bn);
    // Result value ~ 2^((aBl - a.bits) - (bBl - b.bits)); choose outBits so
    // quotient has at least `targetBits` significant bits.
    const resExp = (aBl - a.bits) - (bBl - b.bits);
    const outBits = Math.max(DEFAULT_BITS, targetBits - resExp + 4);
    const shift = outBits + b.bits - a.bits;
    let q: bigint;
    if (shift >= 0) {
      q = divRoundHalfEven(a.bn << shiftBig(shift), b.bn);
    } else {
      q = divRoundHalfEven(a.bn, b.bn << shiftBig(-shift));
    }
    return roundMantissaInPlace(new FixedPoint(q, outBits, d), d);
  }

  // ---- Static comparisons (exact mirror of Double) ------------------------

  static cmp(X: FixedPoint, Y: FixedPoint): int {
    if (X.bits === Y.bits) {
      return X.bn < Y.bn ? -1 : X.bn > Y.bn ? 1 : 0;
    }
    if (X.bits > Y.bits) {
      const yb = Y.bn << shiftBig(X.bits - Y.bits);
      return X.bn < yb ? -1 : X.bn > yb ? 1 : 0;
    }
    const xb = X.bn << shiftBig(Y.bits - X.bits);
    return xb < Y.bn ? -1 : xb > Y.bn ? 1 : 0;
  }

  static eq(X: FixedPoint, Y: FixedPoint): boolean { return FixedPoint.cmp(X, Y) === 0; }
  static ne(X: FixedPoint, Y: FixedPoint): boolean { return FixedPoint.cmp(X, Y) !== 0; }
  static gt(X: FixedPoint, Y: FixedPoint): boolean { return FixedPoint.cmp(X, Y) > 0; }
  static lt(X: FixedPoint, Y: FixedPoint): boolean { return FixedPoint.cmp(X, Y) < 0; }
  static ge(X: FixedPoint, Y: FixedPoint): boolean { return FixedPoint.cmp(X, Y) >= 0; }
  static le(X: FixedPoint, Y: FixedPoint): boolean { return FixedPoint.cmp(X, Y) <= 0; }

  // ---- Instance methods (non-mutating wrappers matching Double) -----------

  isZero(): boolean { return this.bn === 0n; }
  add(y: FixedPoint): FixedPoint { return FixedPoint.add(FixedPoint.clone(this), y); }
  sub(y: FixedPoint): FixedPoint { return FixedPoint.sub(FixedPoint.clone(this), y); }
  mul(y: FixedPoint): FixedPoint { return FixedPoint.mul(FixedPoint.clone(this), y); }
  div(y: FixedPoint): FixedPoint { return FixedPoint.div(FixedPoint.clone(this), y); }
  abs(): FixedPoint { return FixedPoint.abs(FixedPoint.clone(this)); }
  neg(): FixedPoint { return FixedPoint.neg(FixedPoint.clone(this)); }
  inv(): FixedPoint { return FixedPoint.inv(FixedPoint.clone(this)); }
  sqr(): FixedPoint { return FixedPoint.sqr(FixedPoint.clone(this)); }
  sqrt(): FixedPoint { return FixedPoint.sqrt(FixedPoint.clone(this)); }
  mulPow2(n: int): FixedPoint { return FixedPoint.mulPow2(FixedPoint.clone(this), n); }
  powN(n: int): FixedPoint { return FixedPoint.powN(FixedPoint.clone(this), n); }

  cmp(y: FixedPoint): int { return FixedPoint.cmp(this, y); }
  eq(y: FixedPoint): boolean { return FixedPoint.eq(this, y); }
  ne(y: FixedPoint): boolean { return FixedPoint.ne(this, y); }
  gt(y: FixedPoint): boolean { return FixedPoint.gt(this, y); }
  lt(y: FixedPoint): boolean { return FixedPoint.lt(this, y); }
  ge(y: FixedPoint): boolean { return FixedPoint.ge(this, y); }
  le(y: FixedPoint): boolean { return FixedPoint.le(this, y); }
}

export default FixedPoint;
