/**
 * Lossless serialization for jampary `Real` values and camera aims/origins
 * across Web Worker `postMessage` (structured clone preserves BigInt + numbers).
 */
import { Real, tierOf } from 'jampary';
import { isReal, realFrom, digitsOfReal } from './scale.js';

export function serializeReal(v) {
  if (v == null || typeof v === 'number' || typeof v === 'string') return v;
  if (!isReal(v)) return String(v);
  const tier = tierOf(v);
  if (tier === 'f64') return { __r: 1, x: v.x };
  if (tier === 'f64x2') return { __r: 2, hi: v.hi, lo: v.lo };
  if (tier === 'f64x3') return { __r: 3, x0: v.x0, x1: v.x1, x2: v.x2 };
  if (tier === 'f64x4') return { __r: 4, x0: v.x0, x1: v.x1, x2: v.x2, x3: v.x3 };
  if (tier === 'fixed' && typeof v.bn === 'bigint' && typeof v.bits === 'number') {
    return { __r: 5, bn: v.bn, bits: v.bits, sig: v.sig || 0, d: digitsOfReal(v) };
  }
  return {
    __r: 0,
    s: typeof v.toScientific === 'function' ? v.toScientific() : v.toString(),
    d: digitsOfReal(v),
  };
}

export function deserializeReal(v) {
  if (v == null || typeof v === 'number' || typeof v === 'string') return realFrom(v);
  if (isReal(v)) return v;
  if (typeof v !== 'object' || v.__r === undefined) return realFrom(v);
  if (v.__r === 1) {
    const r = Real('f64');
    r.x = v.x;
    return r;
  }
  if (v.__r === 2) {
    const r = Real('f64x2');
    r.hi = v.hi;
    r.lo = v.lo;
    return r;
  }
  if (v.__r === 3) {
    const r = Real('f64x3');
    r.x0 = v.x0;
    r.x1 = v.x1;
    r.x2 = v.x2;
    return r;
  }
  if (v.__r === 4) {
    const r = Real('f64x4');
    r.x0 = v.x0;
    r.x1 = v.x1;
    r.x2 = v.x2;
    r.x3 = v.x3;
    return r;
  }
  if (v.__r === 5) {
    const r = Real('fixed');
    if (typeof r.bn === 'bigint') {
      if (typeof r.set === 'function') {
        r.set(v.bn, v.bits, v.sig);
      } else {
        r.bn = v.bn;
        r.bits = v.bits;
        r.sh = BigInt(v.bits);
        r.sig = v.sig;
      }
      return r;
    }
  }
  return realFrom(v.s, v.d);
}

export function serializePoint(pt) {
  if (!pt) return null;
  return {
    x: serializeReal(pt.x),
    y: serializeReal(pt.y),
  };
}

export function deserializePoint(pt) {
  if (!pt) return null;
  return {
    x: deserializeReal(pt.x),
    y: deserializeReal(pt.y),
  };
}

export function serializeAim(aim) {
  if (!aim) return null;
  return {
    x: serializeReal(aim.x),
    y: serializeReal(aim.y),
    hx: serializeReal(aim.hx),
    hy: serializeReal(aim.hy != null ? aim.hy : aim.hx),
    phi: aim.phi || 0,
  };
}

export function deserializeAim(aim) {
  if (!aim) return null;
  return {
    x: deserializeReal(aim.x),
    y: deserializeReal(aim.y),
    hx: deserializeReal(aim.hx),
    hy: deserializeReal(aim.hy != null ? aim.hy : aim.hx),
    phi: aim.phi || 0,
  };
}
