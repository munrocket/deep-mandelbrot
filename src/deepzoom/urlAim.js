/**
 * Persist view aim + coloring in the URL hash:
 *   #x=…&y=…&s=…&phi=…&c=lolipop
 * s is half-width scale. Aspect (hy) is fixed on draw.
 * c is omitted for default "smooth".
 *
 * x/y use current BigDecimal digit budget; scale/phi keep ≤3 digits after the dot.
 */
import { bd, BD0, add, rounding, digitsForScale } from './bd.js';

const DEFAULT_COLORING = 'smooth';

function normalizeColoring(v) {
  return v === 'lolipop' ? 'lolipop' : DEFAULT_COLORING;
}

/** x/y at the active significant-digit budget. */
function formatXY(v, digits) {
  return add(bd(v), BD0, rounding(digits)).toString();
}

/** scale / phi: at most 3 digits after the decimal (incl. scientific mantissa). */
function formatScalePhi(v) {
  const n = Number(v != null && v.toString ? v.toString() : v);
  if (!Number.isFinite(n)) return String(v);
  const a = Math.abs(n);
  if (a !== 0 && (a < 1e-2 || a >= 1e4)) {
    return n.toExponential(3).replace(/e\+/i, 'e');
  }
  return String(+n.toFixed(3));
}

export function serializeAim(aim, { coloring = DEFAULT_COLORING, digits } = {}) {
  const dig = Math.max(2, digits != null ? (digits | 0) : digitsForScale(aim.hx));
  const p = new URLSearchParams();
  p.set('x', formatXY(aim.x, dig));
  p.set('y', formatXY(aim.y, dig));
  p.set('s', formatScalePhi(aim.hx));
  const phi = Number(aim.phi) || 0;
  if (phi !== 0) p.set('phi', formatScalePhi(phi));
  const c = normalizeColoring(coloring);
  if (c !== DEFAULT_COLORING) p.set('c', c);
  return p.toString();
}

/** @returns {null | { x, y, hx, hy, phi: number, coloring: string }} */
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
  const ss = p.get('s');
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
  const next = '#' + serializeAim(aim, opts);
  if (location.hash === next) return;
  history.replaceState(null, '', next);
}
