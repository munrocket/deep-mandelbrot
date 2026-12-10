/**
 * Persist view aim + coloring + iters + mode in the URL hash:
 *   #x=…&y=…&scale=…&phi=…&c=lolipop&iters=…&mode=bla
 * scale is half-width. Aspect (hy) is fixed on draw.
 * Default view (-0.75, 0, scale=3, smooth, PT, no iters override) → empty hash.
 */
import { bd, BD0, add, rounding, digitsForScale } from './bd.js';

const DEFAULT_COLORING = 'smooth';
const DEFAULT_MODE = 'PT';
const DEFAULT_X = '-0.75';
const DEFAULT_Y = '0';
const DEFAULT_S = '3';

function normalizeColoring(v) {
  return v === 'lolipop' ? 'lolipop' : DEFAULT_COLORING;
}

function normalizeMode(v) {
  const s = String(v || '').toUpperCase();
  return s === 'BLA' ? 'BLA' : DEFAULT_MODE;
}

/** x/y at the active significant-digit budget. */
export function formatXY(v, digits) {
  return add(bd(v), BD0, rounding(digits)).toString();
}

/** scale / phi: at most 3 digits after the decimal (incl. scientific mantissa). */
export function formatScalePhi(v) {
  const raw = v != null && v.toString ? v.toString() : String(v);
  const n = Number(raw);
  // Number underflows to 0 below ~1e-324 — keep BD scientific form instead of "0".
  if (Number.isFinite(n) && n !== 0) {
    const a = Math.abs(n);
    if (a < 1e-2 || a >= 1e4) {
      return n.toExponential(3).replace(/e\+/i, 'e');
    }
    return String(+n.toFixed(3));
  }
  const m = String(raw).trim().match(/^([+-]?\d+(?:\.\d+)?)[eE]([+-]?\d+)$/i);
  if (m) {
    const mant = Number(m[1]);
    const exp = m[2].replace(/^\+/, '');
    if (Number.isFinite(mant) && mant !== 0) {
      return `${mant.toExponential(3).split('e')[0]}e${exp}`;
    }
  }
  return String(raw);
}

function parseIters(raw) {
  if (raw == null || raw === '') return null;
  const n = Number(raw);
  if (!Number.isFinite(n) || n < 1) return null;
  return Math.min(10000000, Math.max(1, Math.floor(n)));
}

/**
 * @param aim
 * @param {{ coloring?: string, digits?: number, iters?: number|null, mode?: string }} [opts]
 * @returns {string} query without `#`; empty string for the default home view
 */
export function serializeAim(aim, { coloring = DEFAULT_COLORING, digits, iters = null, mode = DEFAULT_MODE } = {}) {
  const dig = Math.max(2, digits != null ? (digits | 0) : digitsForScale(aim.hx));
  const xs = formatXY(aim.x, dig);
  const ys = formatXY(aim.y, dig);
  const ss = formatScalePhi(aim.hx);
  const phi = Number(aim.phi) || 0;
  const c = normalizeColoring(coloring);
  const m = normalizeMode(mode);
  const i = iters != null && Number.isFinite(iters) ? Math.floor(iters) : null;

  // Home view with default/absent iters → no hash.
  const isDefaultHome =
    xs === DEFAULT_X
    && ys === DEFAULT_Y
    && ss === DEFAULT_S
    && phi === 0
    && c === DEFAULT_COLORING
    && m === DEFAULT_MODE
    && (i == null || i === 2048);

  if (isDefaultHome) return '';

  const p = new URLSearchParams();
  p.set('x', xs);
  p.set('y', ys);
  p.set('scale', ss);
  if (phi !== 0) p.set('phi', formatScalePhi(phi));
  if (c !== DEFAULT_COLORING) p.set('c', c);
  if (i != null) p.set('iters', String(i));
  if (m !== DEFAULT_MODE) p.set('mode', 'bla');
  return p.toString();
}

/** @returns {null | { x, y, hx, hy, phi: number, coloring: string, iters: number|null, mode: string }} */
export function parseAim(hash) {
  const raw = String(hash || '').replace(/^#/, '');
  if (!raw) return null;
  let p;
  try {
    p = new URLSearchParams(raw);
  } catch {
    return null;
  }
  const xs = p.get('x');
  const ys = p.get('y');
  const ss = p.get('scale');
  if (xs == null || ys == null || ss == null) return null;
  try {
    const hx = bd(ss);
    const phi = p.has('phi') ? Number(p.get('phi')) : 0;
    if (!Number.isFinite(phi)) return null;
    return {
      x: bd(xs),
      y: bd(ys),
      hx,
      hy: hx,
      phi,
      coloring: normalizeColoring(p.get('c')),
      iters: parseIters(p.get('iters')),
      mode: normalizeMode(p.get('mode')),
    };
  } catch {
    return null;
  }
}

export function readAimFromLocation() {
  return parseAim(typeof location !== 'undefined' ? location.hash : '');
}

export function writeAimToLocation(aim, opts) {
  if (typeof history === 'undefined' || typeof location === 'undefined') return;
  const q = serializeAim(aim, opts);
  if (!q) {
    if (location.hash) {
      const path = `${location.pathname}${location.search}` || '/';
      history.replaceState(null, '', path);
    }
    return;
  }
  const next = '#' + q;
  if (location.hash === next) return;
  history.replaceState(null, '', next);
}
