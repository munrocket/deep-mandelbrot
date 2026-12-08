/**
 * Persist view aim in the URL hash:
 *   #x=…&y=…&s=…&phi=…
 * s is half-width scale. Aspect (hy) is fixed on draw.
 */
import { bd } from './bd.js';

export function serializeAim(aim) {
  const p = new URLSearchParams();
  p.set('x', aim.x.toString());
  p.set('y', aim.y.toString());
  p.set('s', aim.hx.toString());
  const phi = Number(aim.phi) || 0;
  if (phi !== 0) p.set('phi', String(phi));
  return p.toString();
}

/** @returns {null | { x, y, hx, hy, phi: number }} */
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
    return { x: bd(xs), y: bd(ys), hx, hy: hx, phi };
  } catch {
    return null;
  }
}

export function readAimFromLocation() {
  return parseAim(typeof location !== 'undefined' ? location.hash : '');
}

export function writeAimToLocation(aim) {
  if (typeof history === 'undefined' || typeof location === 'undefined') return;
  const next = '#' + serializeAim(aim);
  if (location.hash === next) return;
  history.replaceState(null, '', next);
}
