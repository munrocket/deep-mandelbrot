/**
 * Scale / precision helpers for jampary `Real` camera values.
 *
 * Arithmetic lives on `Real` itself. This module only sizes specs so
 * ultra-deep scales (past f64, e.g. 1e-80) keep every bit, and exposes
 * `frexp` / `deltaDivScale` / `digitsForScale` for view math.
 */
import { Real, sub, backendTierFor, tierOf } from 'jampary';

export const CAMERA_DIGITS = 64;
const LOG2_10 = Math.LOG2E * Math.LN10;
const GUARD_BITS = 16;

export function isReal(v) {
  return v != null && typeof v === 'object'
    && typeof v.toNumber === 'function'
    && typeof v.frexp === 'function'
    && typeof v.cmp === 'function';
}

export function bitsForDigits(digits, align64 = true) {
  const raw = Math.ceil(Math.max(2, digits | 0) * LOG2_10) + GUARD_BITS;
  return align64 ? (raw + 63) & ~63 : raw;
}

function significantDigitsOfString(s) {
  const t = String(s).trim();
  const m = t.match(/^[+-]?(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:[eE][+-]?\d+)?$/);
  if (!m) return CAMERA_DIGITS;
  const raw = `${m[1] || ''}${m[2] || m[3] || ''}`.replace(/^0+/, '');
  return Math.max(2, raw.length || 1);
}

function digitsForMagnitude(x) {
  if (!(x !== 0 && Number.isFinite(x))) return CAMERA_DIGITS;
  return Math.max(CAMERA_DIGITS, Math.ceil(Math.abs(Math.log10(Math.abs(x)))) + 16);
}

function digitsNeededForScaleString(s) {
  const sig = significantDigitsOfString(s);
  const expMatch = String(s).trim().match(/[eE]([+-]?\d+)$/);
  const exp = expMatch ? Math.abs(Number(expMatch[1])) : 0;
  const n = Number(s);
  return Math.max(CAMERA_DIGITS, sig + exp, digitsForMagnitude(n));
}

function cameraDigitsFor(v) {
  if (typeof v === 'string') return digitsNeededForScaleString(v);
  if (typeof v === 'number') return digitsForMagnitude(v);
  return CAMERA_DIGITS;
}

export function digitsOfReal(v) {
  if (!isReal(v)) return cameraDigitsFor(v);
  if (typeof v.bits === 'number') {
    return Math.max(2, Math.floor(Math.max(1, v.bits - GUARD_BITS) / LOG2_10));
  }
  const tier = tierOf(v);
  if (tier === 'f64') return 15;
  if (tier === 'f64x2') return 26;
  if (tier === 'f64x3') return 41;
  if (tier === 'f64x4') return 56;
  return CAMERA_DIGITS;
}

function matchesSpec(v, spec) {
  if (!isReal(v)) return false;
  const want = typeof spec === 'number' ? backendTierFor(spec) : spec;
  if (tierOf(v) !== want) return false;
  if (want === 'fixed' && typeof spec === 'number') {
    return v.bits === bitsForDigits(spec, true);
  }
  return true;
}

/**
 * Digit spec wide enough for camera math at view half-width `hx`.
 * Floor is 64 so home-scale URLs stay on a wide Real; deep zooms follow
 * `digitsForScale` and the bits already stored on `hx`.
 */
export function cameraSpec(hx, digits) {
  let d = CAMERA_DIGITS;
  if (digits != null) d = Math.max(d, digits | 0);
  if (hx != null) {
    const x = isReal(hx) ? hx : realFrom(hx);
    d = Math.max(d, digitsOfReal(x), digitsForScale(x));
  }
  return d;
}

/**
 * Parse or convert `v` onto a Real. With no spec, tiny scale strings such as
 * `1e-80` pick enough bits that the value does not flush to zero.
 */
export function realFrom(v, spec) {
  if (spec == null) {
    if (isReal(v)) return v;
    if (typeof v === 'number' && !Number.isFinite(v)) {
      throw new Error(`Invalid number: ${v}`);
    }
    return Real.from(v, cameraDigitsFor(v));
  }
  const s = Math.max(2, spec | 0);
  if (matchesSpec(v, s)) return v;
  if (typeof v === 'number' && !Number.isFinite(v)) {
    throw new Error(`Invalid number: ${v}`);
  }
  return Real.from(isReal(v) ? v : v, s);
}

/**
 * (a − b) / (scaleM · 2^scaleE) as f64, without dividing in f64 (safe past underflow).
 */
export function deltaDivScale(a, b, scaleM, scaleE) {
  const xa = isReal(a) ? a : realFrom(a);
  const xb = isReal(b) ? b : realFrom(b);
  const spec = Math.max(digitsOfReal(xa), digitsOfReal(xb), CAMERA_DIGITS);
  const d = sub(realFrom(xa, spec), realFrom(xb, spec));
  if (d.isZero()) return 0;
  const f = d.frexp({ m: 0, e: 0 });
  const de = f.e - scaleE;
  if (de > 1020) return f.m < 0 ? -Infinity : Infinity;
  if (de < -1070) return 0;
  return (f.m / scaleM) * Math.pow(2, de);
}

/** −log10(|hx|) for scale heuristics (arbitrary-depth safe). Returns null if zero. */
export function negLog10Abs(hx) {
  const x = isReal(hx) ? hx : realFrom(hx);
  return x.negLog10Abs();
}

/**
 * Digits for the reference orbit from view half-width `hx` (URL `scale`).
 * View width is 2|hx|; pixel spacing ΔC = 2|hx|/P; guard K = 2.
 */
export function digitsForScale(hx, opts = {}) {
  const P = Math.max(1, opts.pixels != null ? Number(opts.pixels) : 1024);
  const lg = negLog10Abs(hx);
  if (lg == null) return 64;
  const need = lg + Math.log10(P / 2) + 2;
  return Math.max(2, Math.ceil(need - 1e-12));
}

export function toNumber(a) {
  if (typeof a === 'number') return a;
  if (isReal(a)) return a.toNumber();
  return realFrom(a).toNumber();
}

/** x = m · 2^e with m ∈ [0.5, 1) (works below f64 range). Zero → { m: 0, e: 0 }. */
export function frexp(v, out) {
  const x = isReal(v) ? v : realFrom(v);
  return x.frexp(out || { m: 0, e: 0 });
}
