/**
 * Unified CPU high-precision float module (mirror of GPU `float.wgsl.js`).
 *
 * Unifies a 4-tier CPU precision ladder behind one API with zero-branch ES
 * live-binding dispatch switched only when `setFloatMode(mode)` runs:
 *   - `'auto'`   (default):
 *       - `digits <= 26` → `Double`     (106-bit IEEE double-double, 2 × f64)
 *       - `digits <= 41` → `Triple`     (159-bit IEEE triple-double, 3 × f64)
 *       - `digits <= 56` → `Quad`       (212-bit IEEE quad-double,   4 × f64)
 *       - `digits >  56` → `FixedPoint` (64-bit limb-aligned binary `BigInt`)
 *   - `'double'`: force 106-bit `Double` across orbits, Newton, loops, and view math.
 *   - `'triple'`: force 159-bit `Triple` across orbits, Newton, loops, and view math.
 *   - `'quad'`:   force 212-bit `Quad` across orbits, Newton, loops, and view math.
 *   - `'fixed'`:  force binary `FixedPoint` across orbits, Newton, loops, and view math.
 *
 * Exports:
 *   - Rounded camera/view ops: `float`/`bd`, `add`, `sub`, `mul`, `div`, `cmp`,
 *     `trimToDigits`, `frexp`, `deltaDivScale`, `negLog10Abs`, `digitsForScale`.
 *   - Zero-alloc in-place hot-loop ops: `csqrAdd`, `addInPlace`, `subInPlace`,
 *     `mulInPlace`, `sqrInPlace`, `clone`.
 *   - `createFloat(mode, digits?)`: isolated pre-bound handle (supports `'auto'`
 *     with `digits` to pick `Double` vs `Triple` vs `Quad` vs `FixedPoint`).
 */
import { Double, Triple, Quad } from 'double.js';
import { FixedPoint } from 'fixed-point';

export { Double, Triple, Quad, FixedPoint };

/** Max decimal digits where 106-bit Double is selected in `'auto'` mode. */
export const DD_MAX_DIGITS = Double.MAX_ORBIT_DIGITS;

/** Max decimal digits where 159-bit Triple is selected in `'auto'` mode. */
export const TD_MAX_DIGITS = Triple.MAX_ORBIT_DIGITS;

/** Max decimal digits where 212-bit Quad is selected in `'auto'` mode. */
export const QD_MAX_DIGITS = Quad.MAX_ORBIT_DIGITS;

// ---- Fast monomorphic FixedPoint ops (zero mode checks) -------------------

function fpFrom(v) {
  if (v instanceof FixedPoint) return v;
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) throw new Error(`Invalid number: ${v}`);
    return FixedPoint.fromNumber(v);
  }
  return FixedPoint.from(v);
}

function fpAdd(a, b, r) {
  return FixedPoint.addRounded(
    a instanceof FixedPoint ? a : fpFrom(a),
    b instanceof FixedPoint ? b : fpFrom(b),
    r === undefined ? 16 : (typeof r === 'number' ? r : r.digits),
  );
}

function fpSub(a, b, r) {
  return FixedPoint.subRounded(
    a instanceof FixedPoint ? a : fpFrom(a),
    b instanceof FixedPoint ? b : fpFrom(b),
    r === undefined ? 16 : (typeof r === 'number' ? r : r.digits),
  );
}

function fpMul(a, b, r) {
  return FixedPoint.mulRounded(
    a instanceof FixedPoint ? a : fpFrom(a),
    b instanceof FixedPoint ? b : fpFrom(b),
    r === undefined ? 16 : (typeof r === 'number' ? r : r.digits),
  );
}

function fpDiv(a, b, r) {
  return FixedPoint.divRounded(
    a instanceof FixedPoint ? a : fpFrom(a),
    b instanceof FixedPoint ? b : fpFrom(b),
    r === undefined ? 16 : (typeof r === 'number' ? r : r.digits),
  );
}

function fpCmp(a, b) {
  return FixedPoint.cmp(
    a instanceof FixedPoint ? a : fpFrom(a),
    b instanceof FixedPoint ? b : fpFrom(b),
  );
}

function fpTrim(v, digits) {
  return FixedPoint.trimToDigits(v instanceof FixedPoint ? v : fpFrom(v), digits);
}

function fpDeltaDivScale(a, b, scaleM, scaleE) {
  return FixedPoint.deltaDivScale(
    a instanceof FixedPoint ? a : fpFrom(a),
    b instanceof FixedPoint ? b : fpFrom(b),
    scaleM,
    scaleE,
  );
}

// ---- Fast monomorphic Double ops (106-bit, zero mode checks) --------------

function ddFrom(v) {
  if (v instanceof Double) return v;
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) throw new Error(`Invalid number: ${v}`);
    return new Double(v, 0.0);
  }
  return Double.from(v);
}

function ddAdd(a, b) {
  return Double.add(a instanceof Double ? a : ddFrom(a), b instanceof Double ? b : ddFrom(b), new Double());
}

function ddSub(a, b) {
  return Double.sub(a instanceof Double ? a : ddFrom(a), b instanceof Double ? b : ddFrom(b), new Double());
}

function ddMul(a, b) {
  return Double.mul(a instanceof Double ? a : ddFrom(a), b instanceof Double ? b : ddFrom(b), new Double());
}

function ddDiv(a, b) {
  return Double.div(a instanceof Double ? a : ddFrom(a), b instanceof Double ? b : ddFrom(b), new Double());
}

function ddCmp(a, b) {
  return Double.cmp(a instanceof Double ? a : ddFrom(a), b instanceof Double ? b : ddFrom(b));
}

function ddTrim(v, digits) {
  return Double.trimToDigits(v instanceof Double ? v : ddFrom(v), digits);
}

function ddDeltaDivScale(a, b, scaleM, scaleE) {
  return Double.deltaDivScale(a instanceof Double ? a : ddFrom(a), b instanceof Double ? b : ddFrom(b), scaleM, scaleE);
}

// ---- Fast monomorphic Triple ops (159-bit, zero mode checks) --------------

function tdFrom(v) {
  if (v instanceof Triple) return v;
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) throw new Error(`Invalid number: ${v}`);
    return new Triple(v, 0.0, 0.0);
  }
  return Triple.from(v);
}

function tdAddOp(a, b) {
  return Triple.add(a instanceof Triple ? a : tdFrom(a), b instanceof Triple ? b : tdFrom(b), new Triple());
}

function tdSubOp(a, b) {
  return Triple.sub(a instanceof Triple ? a : tdFrom(a), b instanceof Triple ? b : tdFrom(b), new Triple());
}

function tdMulOp(a, b) {
  return Triple.mul(a instanceof Triple ? a : tdFrom(a), b instanceof Triple ? b : tdFrom(b), new Triple());
}

function tdDivOp(a, b) {
  return Triple.div(a instanceof Triple ? a : tdFrom(a), b instanceof Triple ? b : tdFrom(b), new Triple());
}

function tdCmpOp(a, b) {
  return Triple.cmp(a instanceof Triple ? a : tdFrom(a), b instanceof Triple ? b : tdFrom(b));
}

function tdTrim(v, digits) {
  return Triple.trimToDigits(v instanceof Triple ? v : tdFrom(v), digits);
}

function tdDeltaDivScale(a, b, scaleM, scaleE) {
  return Triple.deltaDivScale(a instanceof Triple ? a : tdFrom(a), b instanceof Triple ? b : tdFrom(b), scaleM, scaleE);
}

// ---- Fast monomorphic Quad ops (212-bit, zero mode checks) ----------------

function qdFrom(v) {
  if (v instanceof Quad) return v;
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) throw new Error(`Invalid number: ${v}`);
    return new Quad(v, 0.0, 0.0, 0.0);
  }
  return Quad.from(v);
}

function qdAddOp(a, b) {
  return Quad.add(a instanceof Quad ? a : qdFrom(a), b instanceof Quad ? b : qdFrom(b), new Quad());
}

function qdSubOp(a, b) {
  return Quad.sub(a instanceof Quad ? a : qdFrom(a), b instanceof Quad ? b : qdFrom(b), new Quad());
}

function qdMulOp(a, b) {
  return Quad.mul(a instanceof Quad ? a : qdFrom(a), b instanceof Quad ? b : qdFrom(b), new Quad());
}

function qdDivOp(a, b) {
  return Quad.div(a instanceof Quad ? a : qdFrom(a), b instanceof Quad ? b : qdFrom(b), new Quad());
}

function qdCmpOp(a, b) {
  return Quad.cmp(a instanceof Quad ? a : qdFrom(a), b instanceof Quad ? b : qdFrom(b));
}

function qdTrim(v, digits) {
  return Quad.trimToDigits(v instanceof Quad ? v : qdFrom(v), digits);
}

function qdDeltaDivScale(a, b, scaleM, scaleE) {
  return Quad.deltaDivScale(a instanceof Quad ? a : qdFrom(a), b instanceof Quad ? b : qdFrom(b), scaleM, scaleE);
}

// ---- Mode state & swappable zero-branch live-binding exports --------------

let _mode = 'auto';

export let ZERO = FixedPoint.Zero;
export let ONE = FixedPoint.One;

export let float = fpFrom;
export let bd = fpFrom;
export let add = fpAdd;
export let sub = fpSub;
export let mul = fpMul;
export let div = fpDiv;
export let cmp = fpCmp;
export let trimToDigits = fpTrim;
export let deltaDivScale = fpDeltaDivScale;
export let bdDeltaDivScale = fpDeltaDivScale;

/** Direct zero-alloc in-place hot-loop bindings (swapped with `setFloatMode`). */
export let csqrAdd = FixedPoint.csqrAdd;
export let addInPlace = FixedPoint.add;
export let subInPlace = FixedPoint.sub;
export let mulInPlace = FixedPoint.mul;
export let sqrInPlace = FixedPoint.sqr;
export let clone = FixedPoint.clone;

function normalizeMode(mode) {
  return (
    mode === 'double' || mode === 'triple' || mode === 'quad'
    || mode === 'fixed' || mode === 'auto'
  ) ? mode : _mode;
}

/** Active default CPU float mode (`'auto' | 'double' | 'triple' | 'quad' | 'fixed'`). */
export function getFloatMode() {
  return _mode;
}

/** Switch global CPU float mode (`'auto' | 'double' | 'triple' | 'quad' | 'fixed'`) with zero-branch dispatch. */
export function setFloatMode(mode) {
  if (mode !== 'auto' && mode !== 'double' && mode !== 'triple' && mode !== 'quad' && mode !== 'fixed') {
    throw new Error(`Invalid float mode: ${mode} (expected 'auto' | 'double' | 'triple' | 'quad' | 'fixed')`);
  }
  _mode = mode;
  if (mode === 'double') {
    ZERO = Double.Zero; ONE = Double.One;
    float = ddFrom; bd = ddFrom;
    add = ddAdd; sub = ddSub; mul = ddMul; div = ddDiv; cmp = ddCmp;
    trimToDigits = ddTrim;
    deltaDivScale = ddDeltaDivScale; bdDeltaDivScale = ddDeltaDivScale;
    csqrAdd = Double.csqrAdd;
    addInPlace = Double.add; subInPlace = Double.sub;
    mulInPlace = Double.mul; sqrInPlace = Double.sqr;
    clone = Double.clone;
  } else if (mode === 'triple') {
    ZERO = Triple.Zero; ONE = Triple.One;
    float = tdFrom; bd = tdFrom;
    add = tdAddOp; sub = tdSubOp; mul = tdMulOp; div = tdDivOp; cmp = tdCmpOp;
    trimToDigits = tdTrim;
    deltaDivScale = tdDeltaDivScale; bdDeltaDivScale = tdDeltaDivScale;
    csqrAdd = Triple.csqrAdd;
    addInPlace = Triple.add; subInPlace = Triple.sub;
    mulInPlace = Triple.mul; sqrInPlace = Triple.sqr;
    clone = Triple.clone;
  } else if (mode === 'quad') {
    ZERO = Quad.Zero; ONE = Quad.One;
    float = qdFrom; bd = qdFrom;
    add = qdAddOp; sub = qdSubOp; mul = qdMulOp; div = qdDivOp; cmp = qdCmpOp;
    trimToDigits = qdTrim;
    deltaDivScale = qdDeltaDivScale; bdDeltaDivScale = qdDeltaDivScale;
    csqrAdd = Quad.csqrAdd;
    addInPlace = Quad.add; subInPlace = Quad.sub;
    mulInPlace = Quad.mul; sqrInPlace = Quad.sqr;
    clone = Quad.clone;
  } else {
    ZERO = FixedPoint.Zero; ONE = FixedPoint.One;
    float = fpFrom; bd = fpFrom;
    add = fpAdd; sub = fpSub; mul = fpMul; div = fpDiv; cmp = fpCmp;
    trimToDigits = fpTrim;
    deltaDivScale = fpDeltaDivScale; bdDeltaDivScale = fpDeltaDivScale;
    csqrAdd = FixedPoint.csqrAdd;
    addInPlace = FixedPoint.add; subInPlace = FixedPoint.sub;
    mulInPlace = FixedPoint.mul; sqrInPlace = FixedPoint.sqr;
    clone = FixedPoint.clone;
  }
  return _mode;
}

/**
 * Resolve the CPU precision tier (`'double' | 'triple' | 'quad' | 'fixed'`) for `digits` and `mode`.
 * In `'auto'`: `<= 26` → `'double'` (106b), `<= 41` → `'triple'` (159b), `<= 56` → `'quad'` (212b), `> 56` → `'fixed'`.
 */
export function backendTierFor(digits, mode) {
  const m = normalizeMode(mode);
  if (m === 'double' || m === 'triple' || m === 'quad' || m === 'fixed') return m;
  if (digits <= DD_MAX_DIGITS) return 'double';
  if (digits <= TD_MAX_DIGITS) return 'triple';
  if (digits <= QD_MAX_DIGITS) return 'quad';
  return 'fixed';
}

/** True when an orbit / Newton / loop at `digits` should use 106-bit `Double`. */
export function useDoubleFor(digits, mode) {
  return backendTierFor(digits, mode) === 'double';
}

/** True when an orbit / Newton / loop at `digits` should use 159-bit `Triple`. */
export function useTripleFor(digits, mode) {
  return backendTierFor(digits, mode) === 'triple';
}

/** True when an orbit / Newton / loop at `digits` should use 212-bit `Quad`. */
export function useQuadFor(digits, mode) {
  return backendTierFor(digits, mode) === 'quad';
}

/** Return the active scalar class (`Double`, `Triple`, `Quad`, or `FixedPoint`) for `mode`. */
export function backendFor(mode) {
  const m = normalizeMode(mode);
  if (m === 'double') return Double;
  if (m === 'triple') return Triple;
  if (m === 'quad') return Quad;
  return FixedPoint;
}

/**
 * Create an isolated pre-bound float handle (`'auto' | 'double' | 'triple' | 'quad' | 'fixed'`)
 * with direct zero-alloc hot-loop methods (`csqrAdd`, `scalar`, `zero`, `*InPlace`).
 * When `mode === 'auto'` and `digits` is given, picks `Double` (`<= 26`), `Triple`
 * (`<= 41`), `Quad` (`<= 56`), or 64-bit limb-aligned `FixedPoint` (`> 56`).
 */
export function createFloat(mode = 'auto', digits) {
  const tier = digits !== undefined
    ? backendTierFor(digits, mode)
    : (normalizeMode(mode) === 'auto' ? 'fixed' : normalizeMode(mode));
  if (tier === 'double') {
    return {
      mode: 'double',
      Backend: Double,
      bits: 106,
      ZERO: Double.Zero, ONE: Double.One,
      zero: () => new Double(0.0, 0.0),
      scalar: (v) => Double.clone(ddFrom(v)),
      float: ddFrom, add: ddAdd, sub: ddSub, mul: ddMul, div: ddDiv, cmp: ddCmp,
      csqrAdd: Double.csqrAdd,
      addInPlace: Double.add, subInPlace: Double.sub,
      mulInPlace: Double.mul, sqrInPlace: Double.sqr,
      clone: Double.clone,
      trimToDigits: ddTrim, deltaDivScale: ddDeltaDivScale,
      frexp, toNumber, rounding, negLog10Abs, digitsForScale,
    };
  }
  if (tier === 'triple') {
    return {
      mode: 'triple',
      Backend: Triple,
      bits: 159,
      ZERO: Triple.Zero, ONE: Triple.One,
      zero: () => new Triple(0.0, 0.0, 0.0),
      scalar: (v) => Triple.clone(tdFrom(v)),
      float: tdFrom, add: tdAddOp, sub: tdSubOp, mul: tdMulOp, div: tdDivOp, cmp: tdCmpOp,
      csqrAdd: Triple.csqrAdd,
      addInPlace: Triple.add, subInPlace: Triple.sub,
      mulInPlace: Triple.mul, sqrInPlace: Triple.sqr,
      clone: Triple.clone,
      trimToDigits: tdTrim, deltaDivScale: tdDeltaDivScale,
      frexp, toNumber, rounding, negLog10Abs, digitsForScale,
    };
  }
  if (tier === 'quad') {
    return {
      mode: 'quad',
      Backend: Quad,
      bits: 212,
      ZERO: Quad.Zero, ONE: Quad.One,
      zero: () => new Quad(0.0, 0.0, 0.0, 0.0),
      scalar: (v) => Quad.clone(qdFrom(v)),
      float: qdFrom, add: qdAddOp, sub: qdSubOp, mul: qdMulOp, div: qdDivOp, cmp: qdCmpOp,
      csqrAdd: Quad.csqrAdd,
      addInPlace: Quad.add, subInPlace: Quad.sub,
      mulInPlace: Quad.mul, sqrInPlace: Quad.sqr,
      clone: Quad.clone,
      trimToDigits: qdTrim, deltaDivScale: qdDeltaDivScale,
      frexp, toNumber, rounding, negLog10Abs, digitsForScale,
    };
  }
  const bits = digits !== undefined ? FixedPoint.bitsForDigits(digits, true) : FixedPoint.DEFAULT_BITS;
  return {
    mode: 'fixed',
    Backend: FixedPoint,
    bits,
    ZERO: FixedPoint.Zero, ONE: FixedPoint.One,
    zero: () => new FixedPoint(0n, bits),
    scalar: (v) => FixedPoint.from(v, bits),
    float: fpFrom, add: fpAdd, sub: fpSub, mul: fpMul, div: fpDiv, cmp: fpCmp,
    csqrAdd: FixedPoint.csqrAdd,
    addInPlace: FixedPoint.add, subInPlace: FixedPoint.sub,
    mulInPlace: FixedPoint.mul, sqrInPlace: FixedPoint.sqr,
    clone: FixedPoint.clone,
    trimToDigits: fpTrim, deltaDivScale: fpDeltaDivScale,
    frexp, toNumber, rounding, negLog10Abs, digitsForScale,
  };
}

export function rounding(digits) {
  const d = Math.max(2, digits | 0);
  return { digits: d, bits: FixedPoint.bitsForDigits(d, false) };
}

/** −log10(|hx|) for scale heuristics (arbitrary-depth safe). Returns null if zero. */
export function negLog10Abs(hx) {
  return float(hx).negLog10Abs();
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
  if (a instanceof Double || a instanceof Triple || a instanceof Quad || a instanceof FixedPoint) return a.toNumber();
  return float(a).toNumber();
}

/** x = m · 2^e with m ∈ [0.5, 1) (works below f64 range). Zero → { m: 0, e: 0 }. */
export function frexp(v, out) {
  if (v instanceof Double || v instanceof Triple || v instanceof Quad) return v.frexp(out);
  if (v instanceof FixedPoint) return v.frexp();
  return float(v).frexp(out);
}

export const bdFrexp = frexp;

/** Complex number with high-precision components. */
export function C(x, y = ZERO) {
  return { x: float(x), y: float(y) };
}
