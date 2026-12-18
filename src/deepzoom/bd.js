/**
 * BigDecimal helpers for deep zoom (@naviary/bigdecimal).
 * Floating-point style: round to significant digits with half-even.
 */
import {
  subtract,
  multiplyFloating,
  divideFloating,
  compare,
  fromNumber,
  fromBigInt,
  setPrecision,
  toExactString,
  log10,
  abs,
} from '@naviary/bigdecimal';

const LOG2_10 = Math.log2(10);

function isBD(v) {
  return v != null && typeof v === 'object' && typeof v.bigint === 'bigint' && typeof v.divex === 'number';
}

function wrap(raw, sig) {
  const o = { bigint: raw.bigint, divex: raw.divex };
  if (sig != null) o.sig = sig;
  o.toString = function toString() {
    return formatBD(this);
  };
  return o;
}

function withDivex(x, divex) {
  const c = { bigint: x.bigint, divex: x.divex };
  if (c.divex !== divex) setPrecision(c, divex);
  return c;
}

function mantissaBits(digits) {
  return Math.ceil(Math.max(2, digits | 0) * LOG2_10) + 16;
}

const HEX_LEAD_BITS = {
  '0': 0, '1': 1, '2': 2, '3': 2, '4': 3, '5': 3, '6': 3, '7': 3,
  '8': 4, '9': 4, a: 4, b: 4, c: 4, d: 4, e: 4, f: 4,
};

function bitLengthBigInt(mag) {
  if (mag === 0n) return 0;
  const hex = mag.toString(16);
  return ((hex.length - 1) << 2) + HEX_LEAD_BITS[hex[0]];
}

function shiftRightRoundHalfEven(k, shift) {
  if (shift <= 0) return k;
  const neg = k < 0n;
  const mag = neg ? -k : k;
  const s = BigInt(shift);
  let q = mag >> s;
  const halfBit = 1n << (s - 1n);
  const rem = mag & ((1n << s) - 1n);
  if (rem > halfBit || (rem === halfBit && (q & 1n) === 1n)) {
    q += 1n;
  }
  return neg ? -q : q;
}

/**
 * Round a binary fixed-point BigDecimal (k * 2^-divex) to `digits` significant
 * decimal digits in binary (~mantissaBits(digits) bits) without decimal string
 * round-trips. Keeps exact binary precision for arithmetic while formatBD()
 * still formats to `sig` decimal digits on demand.
 */
function roundBinary(k, divex, digits) {
  const sig = Math.max(2, digits | 0);
  const keepBits = mantissaBits(sig);
  if (k === 0n) return wrap({ bigint: 0n, divex: Math.min(divex, keepBits) }, sig);
  const mag = k < 0n ? -k : k;
  const bl = bitLengthBigInt(mag);
  if (bl > keepBits && divex > 0) {
    const shift = Math.min(bl - keepBits, divex);
    k = shiftRightRoundHalfEven(k, shift);
    divex -= shift;
  }
  return wrap({ bigint: k, divex }, sig);
}

function pow10(n) {
  return 10n ** BigInt(n);
}

function divRoundHalfEven(num, den) {
  if (den < 0n) {
    num = -num;
    den = -den;
  }
  let q = num / den;
  let r = num % den;
  if (r === 0n) return q;
  const neg = num < 0n;
  const ar = neg ? -r : r;
  const twice = ar * 2n;
  if (twice > den) return neg ? q - 1n : q + 1n;
  if (twice < den) return q;
  if ((q & 1n) === 0n) return q;
  return neg ? q - 1n : q + 1n;
}

function significantDigitsOf(str) {
  let s = String(str).trim().replace(/^[+-]/, '');
  s = s.replace(/[eE][+-]?\d+$/, '');
  s = s.replace('.', '').replace(/^0+/, '');
  return Math.max(1, s.length || 1);
}

function fromDecimalString(input, bits) {
  let str = String(input).trim();
  if (!str) throw new Error(`Invalid decimal: ${input}`);
  let sign = 1n;
  if (str[0] === '+') str = str.slice(1);
  else if (str[0] === '-') {
    sign = -1n;
    str = str.slice(1);
  }
  let exp = 0;
  const em = str.match(/[eE]([+-]?\d+)$/);
  if (em) {
    exp = parseInt(em[1], 10);
    str = str.slice(0, em.index);
  }
  if (!/^\d*\.?\d+$/.test(str) && !/^\d+\.$/.test(str) && !/^\d+$/.test(str)) {
    throw new Error(`Invalid decimal: ${input}`);
  }
  if (str === '.' || str === '') throw new Error(`Invalid decimal: ${input}`);
  const parts = str.split('.');
  if (parts.length > 2) throw new Error(`Invalid decimal: ${input}`);
  const ip = parts[0] || '0';
  const fp = parts[1] || '';
  if (!/^\d*$/.test(ip) || !/^\d*$/.test(fp)) throw new Error(`Invalid decimal: ${input}`);
  const digits = (ip + fp).replace(/^0+/, '') || '0';
  const mant = BigInt(digits);
  const e10 = exp - fp.length;
  const needed = bitsForDecimal(significantDigitsOf(input), e10, digits.length);
  const useBits = bits != null ? Math.max(bits, needed) : needed;
  let scaled;
  if (mant === 0n) {
    scaled = 0n;
  } else if (e10 >= 0) {
    scaled = (mant * pow10(e10)) << BigInt(useBits);
  } else {
    scaled = divRoundHalfEven(mant << BigInt(useBits), pow10(-e10));
  }
  return wrap({ bigint: sign * scaled, divex: useBits }, significantDigitsOf(input));
}

function bitsForDecimal(sigDigits, e10, mantDigits = sigDigits) {
  const digits = Math.max(1, sigDigits | 0, mantDigits | 0);
  // Keep working precision at the supplied digits plus a modest guard so
  // later significant-digit rounding stays stable, plus bits for tiny magnitudes.
  const keep = digits + 16;
  const sigBits = Math.ceil(keep * LOG2_10) + 16;
  const log10mag = (mantDigits > 0 ? mantDigits - 1 : 0) + e10;
  const fracForMag = log10mag < 0 ? Math.ceil(-log10mag * LOG2_10) : 0;
  return Math.max(64, sigBits + fracForMag);
}

function fromJsNumber(n) {
  if (typeof n !== 'number' || !Number.isFinite(n)) {
    throw new Error(`Invalid number: ${n}`);
  }
  const a = Math.abs(n);
  const magPlaces = a > 0 ? Math.max(0, Math.ceil(-Math.log10(a))) : 0;
  const bits = Math.max(96, Math.ceil((magPlaces + 24) * LOG2_10) + 32);
  const raw = fromNumber(n, bits);
  const sig = n === 0 ? 1 : Math.max(1, significantDigitsOf(String(n)));
  return wrap(raw, sig);
}

/**
 * Round a plain decimal string to `digits` significant digits, half-even.
 * @returns {string}
 */
function roundSigString(raw, digits) {
  const sig = Math.max(1, digits | 0);
  let s = String(raw).trim();
  let neg = false;
  if (s[0] === '-') {
    neg = true;
    s = s.slice(1);
  } else if (s[0] === '+') {
    s = s.slice(1);
  }
  if (/[eE]/.test(s)) {
    // Exact strings from the library are plain decimals; scientific input is normalized first.
    s = fromDecimalString((neg ? '-' : '') + s).toString();
    if (s[0] === '-') {
      neg = true;
      s = s.slice(1);
    } else {
      neg = false;
    }
  }
  const dot = s.indexOf('.');
  const ip = (dot < 0 ? s : s.slice(0, dot)).replace(/^0+/, '') || '0';
  const fp = dot < 0 ? '' : s.slice(dot + 1);
  const point = (dot < 0 ? s : s.slice(0, dot)).length;
  const all = (dot < 0 ? s : s.slice(0, dot) + fp) || '0';
  const lead = all.search(/[1-9]/);
  if (lead < 0) return '0';
  let exp = point - lead - 1;
  let body = all.slice(lead);
  if (body.length < sig) body = body.padEnd(sig, '0');
  let keep = body.slice(0, sig);
  const rest = body.slice(sig);
  if (rest.length) {
    const next = rest[0];
    const tail = rest.slice(1);
    const tailNonZero = /[1-9]/.test(tail);
    let roundUp = false;
    if (next > '5' || (next === '5' && tailNonZero)) roundUp = true;
    else if (next === '5' && !tailNonZero) {
      const last = keep.charCodeAt(keep.length - 1) - 48;
      roundUp = (last & 1) === 1;
    } else if (next > '5') roundUp = true;
    if (roundUp) {
      const arr = keep.split('');
      let i = arr.length - 1;
      while (i >= 0) {
        if (arr[i] !== '9') {
          arr[i] = String(Number(arr[i]) + 1);
          break;
        }
        arr[i] = '0';
        i--;
      }
      keep = arr.join('');
      if (i < 0) {
        keep = '1' + keep.slice(0, sig - 1);
        exp += 1;
      }
    }
  }
  keep = keep.replace(/0+$/, '') || '0';
  if (keep === '0') return '0';
  let out;
  if (exp >= 0) {
    const intDigits = exp + 1;
    if (keep.length <= intDigits) out = keep.padEnd(intDigits, '0');
    else out = `${keep.slice(0, intDigits)}.${keep.slice(intDigits)}`;
  } else {
    out = `0.${'0'.repeat(-exp - 1)}${keep}`;
  }
  if (out.includes('.')) out = out.replace(/\.?0+$/, '');
  if (out === '' || out === '-0') return '0';
  return neg ? `-${out}` : out;
}

function formatPlaces(x, places) {
  const exact = toExactString(x);
  if (places <= 0) return roundSigString(exact, Math.max(1, significantDigitsOf(exact)));
  // Round to a fixed number of decimal places, then trim.
  let s = exact;
  let neg = false;
  if (s[0] === '-') {
    neg = true;
    s = s.slice(1);
  }
  const dot = s.indexOf('.');
  const ip = dot < 0 ? s : s.slice(0, dot);
  let fp = dot < 0 ? '' : s.slice(dot + 1);
  if (fp.length <= places) {
    let out = places > 0 && fp.length ? `${ip}.${fp}`.replace(/\.?0+$/, '') : ip;
    if (out.includes('.')) out = out.replace(/0+$/, '').replace(/\.$/, '');
    return (neg && out !== '0' ? '-' : '') + (out || '0');
  }
  const head = fp.slice(0, places);
  const rest = fp.slice(places);
  let digits = (ip + head).split('');
  const next = rest[0] || '0';
  const tailNonZero = /[1-9]/.test(rest.slice(1));
  let roundUp = next > '5' || (next === '5' && tailNonZero);
  if (next === '5' && !tailNonZero) {
    const last = digits[digits.length - 1];
    roundUp = ((last.charCodeAt(0) - 48) & 1) === 1;
  }
  if (roundUp) {
    let i = digits.length - 1;
    while (i >= 0) {
      if (digits[i] !== '9') {
        digits[i] = String(Number(digits[i]) + 1);
        break;
      }
      digits[i] = '0';
      i--;
    }
    if (i < 0) digits.unshift('1');
  }
  const joined = digits.join('');
  const fracLen = places;
  const intPart = joined.length > fracLen ? joined.slice(0, joined.length - fracLen) : '0';
  let fracPart = joined.length > fracLen ? joined.slice(joined.length - fracLen) : joined.padStart(fracLen, '0');
  fracPart = fracPart.replace(/0+$/, '');
  const intNorm = intPart.replace(/^0+/, '') || '0';
  let out = fracPart ? `${intNorm}.${fracPart}` : intNorm;
  return (neg && out !== '0' ? '-' : '') + out;
}

function formatBD(x) {
  if (x.bigint === 0n) return '0';
  const exact = toExactString(x);
  if (x.sig != null) return roundSigString(exact, x.sig);
  const places = Math.max(0, Math.floor(x.divex * Math.log10(2)));
  return formatPlaces(x, places);
}

function roundSignificant(x, digits) {
  const sig = Math.max(2, digits | 0);
  if (x.bigint === 0n) return wrap({ bigint: 0n, divex: x.divex }, sig);
  const rounded = roundSigString(toExactString(x), sig);
  const parsed = fromDecimalString(rounded, mantissaBits(sig));
  parsed.sig = sig;
  return parsed;
}

/** Round a coordinate to the working significant-digit budget and drop excess bits. */
export function trimToDigits(v, digits) {
  return roundSignificant(bd(v), digits);
}

function digitsOf(r) {
  if (r && typeof r === 'object' && r.digits != null) return r.digits;
  if (typeof r === 'number') return r;
  return 16;
}

export function rounding(digits) {
  const d = Math.max(2, digits | 0);
  return { digits: d, bits: mantissaBits(d) };
}

/**
 * −log10(|hx|) for scale heuristics (BD-safe). Returns null if hx is zero / non-finite.
 */
export function negLog10Abs(hx) {
  const x = bd(hx);
  const s = Math.abs(bdToNumberSafe(x));
  let lg;
  if (s > 0 && Number.isFinite(s)) lg = -Math.log10(s);
  else {
    if (x.bigint === 0n) return null;
    const ax = x.bigint < 0n ? abs(x) : x;
    const raw = log10(ax);
    if (!Number.isFinite(raw)) return null;
    lg = -raw;
  }
  const nearest = Math.round(lg);
  return Math.abs(lg - nearest) < 1e-9 ? nearest : lg;
}

/**
 * Digits for the reference orbit from our view half-width `hx` (URL `scale`).
 *
 * View width in ℂ is 2|hx|; with canvas width P pixels, one pixel is
 *   ΔC = 2|hx| / P
 * (same as vertical spacing when hy = hx/aspect). Need enough decimals to
 * resolve ΔC, plus guard K=2:
 *   digits = ceil(−log10(ΔC)) + 2
 *
 * Equivalent to Heiland-Allen precision ≈ log₂(Zoom·Height)+K after substituting
 * their Zoom = 1/(2·hy) so Zoom·Height = P/(2|hx|) = 1/ΔC — not the same
 * as our `scale`/`hx`. See README.
 *
 * @param {*} hx half-view width (our scale)
 * @param {{ pixels?: number }} [opts] canvas width P; default 1024
 */
export function digitsForScale(hx, opts = {}) {
  const P = Math.max(1, opts.pixels != null ? Number(opts.pixels) : 1024);
  const lg = negLog10Abs(hx);
  if (lg == null) return 64;
  // −log10(ΔC) = −log10(2|hx|/P) = −log10|hx| + log10(P/2)
  const need = lg + Math.log10(P / 2) + 2;
  return Math.max(2, Math.ceil(need - 1e-12));
}

export const BD0 = fromDecimalString('0');
export const BD1 = fromDecimalString('1');
export const BD2 = fromDecimalString('2');

export function bd(v) {
  if (isBD(v)) return v;
  if (typeof v === 'bigint') return wrap(fromBigInt(v, 80), significantDigitsOf(v.toString()));
  if (typeof v === 'number') return fromJsNumber(v);
  if (typeof v === 'string') return fromDecimalString(v);
  if (v != null && typeof v.toString === 'function') return fromDecimalString(v.toString());
  throw new Error(`Cannot convert to BigDecimal: ${v}`);
}

export function add(a, b, r) {
  const d = digitsOf(r);
  let ai = a.bigint;
  let bi = b.bigint;
  let divex = a.divex;
  if (b.divex > divex) {
    ai <<= BigInt(b.divex - divex);
    divex = b.divex;
  } else if (divex > b.divex) {
    bi <<= BigInt(divex - b.divex);
  }
  return roundBinary(ai + bi, divex, d);
}

export function sub(a, b, r) {
  const d = digitsOf(r);
  let ai = a.bigint;
  let bi = b.bigint;
  let divex = a.divex;
  if (b.divex > divex) {
    ai <<= BigInt(b.divex - divex);
    divex = b.divex;
  } else if (divex > b.divex) {
    bi <<= BigInt(divex - b.divex);
  }
  return roundBinary(ai - bi, divex, d);
}

export function mul(a, b, r) {
  const d = digitsOf(r);
  if (a.bigint === 0n || b.bigint === 0n) return wrap({ bigint: 0n, divex: a.divex }, Math.max(2, d | 0));
  const bits = mantissaBits(d);
  const aa = withDivex(a, Math.max(a.divex, bits));
  const bb = withDivex(b, Math.max(b.divex, bits));
  const prod = multiplyFloating(aa, bb, bits);
  return roundBinary(prod.bigint, prod.divex, d);
}

export function div(a, b, r) {
  const d = digitsOf(r);
  if (b.bigint === 0n) throw new Error('Division by zero');
  if (a.bigint === 0n) return wrap({ bigint: 0n, divex: a.divex }, Math.max(2, d | 0));
  const bits = mantissaBits(d);
  const aa = withDivex(a, Math.max(a.divex, bits));
  const bb = withDivex(b, Math.max(b.divex, bits));
  const quot = divideFloating(aa, bb, bits);
  return roundBinary(quot.bigint, quot.divex, d);
}

export function cmp(a, b) {
  return compare(a, b);
}

function bdToNumberSafe(x) {
  if (x.bigint === 0n) return 0;
  const neg = x.bigint < 0n;
  const mag = neg ? -x.bigint : x.bigint;
  const bl = bitLengthBigInt(mag);
  const drop = bl > 53 ? bl - 53 : 0;
  const sig = drop ? mag >> BigInt(drop) : mag;
  const exp2 = drop - x.divex;
  let n = Number(sig) * 2 ** exp2;
  if (!Number.isFinite(n)) {
    // 2 ** exp2 overflows outside the f64 exponent range; scale in two steps.
    n = Number(sig) * 2 ** Math.max(-1074, Math.min(1023, exp2));
    const rest = exp2 - Math.max(-1074, Math.min(1023, exp2));
    if (rest) n *= 2 ** rest;
  }
  if (Number.isFinite(n)) return neg ? -n : n;
  if (n === 0 || Math.abs(n) < Number.MIN_VALUE) return neg ? -0 : 0;
  return neg ? -Infinity : Infinity;
}

export function toNumber(a) {
  const x = isBD(a) ? a : bd(a);
  const n = bdToNumberSafe(x);
  if (Number.isFinite(n)) return n;
  return compare(x, BD0) < 0 ? -Infinity : Infinity;
}

/**
 * x = m · 2^e with m ∈ [0.5, 1) (or negative). Same split as IEEE frexp.
 * Works below the f64 range, where toNumber flushes to 0. Zero → { m: 0, e: 0 }.
 */
export function bdFrexp(v) {
  const x = isBD(v) ? v : bd(v);
  if (x.bigint === 0n) return { m: 0, e: 0 };
  const neg = x.bigint < 0n;
  const mag = neg ? -x.bigint : x.bigint;
  const bl = bitLengthBigInt(mag);
  const keep = Math.min(53, bl);
  const drop = bl - keep;
  const sig = drop > 0 ? mag >> BigInt(drop) : mag;
  let m = Number(sig) * 2 ** -keep;
  let e = bl - x.divex;
  if (m >= 1) {
    m *= 0.5;
    e += 1;
  } else if (m !== 0 && m < 0.5) {
    m *= 2;
    e -= 1;
  }
  return { m: neg ? -m : m, e };
}

/**
 * Exact (a − b) / (scaleM · 2^scaleE) as f64 without intermediate f64 underflow.
 * Works down to arbitrarily deep scales (e.g. 1e-1000) with one BigInt subtract.
 */
export function bdDeltaDivScale(a, b, scaleM, scaleE) {
  const ax = isBD(a) ? a : bd(a);
  const bx = isBD(b) ? b : bd(b);
  if (ax === bx) return 0;
  let ai = ax.bigint;
  let bi = bx.bigint;
  let divex = ax.divex;
  if (bx.divex > divex) {
    ai <<= BigInt(bx.divex - divex);
    divex = bx.divex;
  } else if (divex > bx.divex) {
    bi <<= BigInt(divex - bx.divex);
  }
  const diff = ai - bi;
  if (diff === 0n) return 0;
  const neg = diff < 0n;
  const mag = neg ? -diff : diff;
  const bl = bitLengthBigInt(mag);
  const keep = Math.min(53, bl);
  const drop = bl - keep;
  const sig = drop > 0 ? mag >> BigInt(drop) : mag;
  const dm = Number(sig) * 2 ** -keep;
  const de = bl - divex - scaleE;
  if (de > 1020) return neg ? -Infinity : Infinity;
  if (de < -1070) return 0;
  const val = (dm / scaleM) * 2 ** de;
  return neg ? -val : val;
}

/** Complex number with BigDecimal components. */
export function C(x, y = BD0) {
  return { x: bd(x), y: bd(y) };
}
