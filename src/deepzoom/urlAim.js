/**
 * Persist view aim + coloring + iters + mode in the URL hash:
 *   #x=…&y=…&scale=…&phi=…&c=stripe&iters=…&mode=bla&tinyz=1
 * scale is half-width. Aspect (hy) is fixed on draw.
 * Default view (-0.75, 0, min(hx,hy)=2, smooth, PT, no tinyz) → empty hash.
 * Half-extents use min: hx = 2·max(1,aspect) so the set fits any aspect.
 * Interactive auto-BLA is scale-based (|hx| ≤ 1e-20); hash mode= pins the choice.
 * tinyz is off unless the URL has it (forced) or the view is deep enough that
 * the app writes hash tinyz=1 last. A legacy ?tinyz is read once, then moved
 * into that hash param.
 */
import { bd, BD0, add, rounding, digitsForScale, toNumber } from './bd.js';
import { DEFAULT_COLORING, resolveColoring } from './color.wgsl.js';

const DEFAULT_MODE = 'PT';
const DEFAULT_X = '-0.75';
const DEFAULT_Y = '0';
/** min(hx, hy) on cold start / reset — whole Mandelbrot visible. */
export const DEFAULT_SCALE_MIN = 2;

/**
 * Half-width so min(hx, hy)=DEFAULT_SCALE_MIN with hy=hx/aspect.
 * Wide: hx grows with aspect; tall: hx stays at SCALE_MIN.
 */
export function defaultHomeHx(aspect = 1) {
  const a = aspect > 0 && Number.isFinite(aspect) ? aspect : 1;
  return DEFAULT_SCALE_MIN * Math.max(1, a);
}

function normalizeColoring(v) {
  return resolveColoring(v).id;
}

function normalizeMode(v) {
  const s = String(v || '').toUpperCase();
  return s === 'BLA' ? 'BLA' : DEFAULT_MODE;
}

/** True when the hash explicitly sets mode= (vs absent → auto by scale). */
export function hashHasMode(hash) {
  const raw = String(hash || '').replace(/^#/, '');
  if (!raw) return false;
  try {
    return new URLSearchParams(raw).has('mode');
  } catch {
    return false;
  }
}

/** True when the hash explicitly sets tinyz (presence forces the tiny-Z path). */
export function hashHasTinyZ(hash) {
  const raw = String(hash || '').replace(/^#/, '');
  if (!raw) return false;
  try {
    return new URLSearchParams(raw).has('tinyz');
  } catch {
    return false;
  }
}

/** Compact scientific form that keeps the rounded significant digits. */
function formatScientific(plain) {
  let s = String(plain);
  let neg = false;
  if (s[0] === '-') {
    neg = true;
    s = s.slice(1);
  } else if (s[0] === '+') {
    s = s.slice(1);
  }
  if (s === '0' || s === '') return '0';
  const parts = s.split('.');
  const ip = parts[0] || '0';
  const fp = parts[1] || '';
  let exp;
  let mantDigits;
  const ipSig = ip.replace(/^0+/, '');
  if (ipSig) {
    exp = ipSig.length - 1;
    mantDigits = (ipSig + fp).replace(/0+$/, '') || '0';
  } else {
    const lead = fp.search(/[1-9]/);
    if (lead < 0) return '0';
    exp = -(lead + 1);
    mantDigits = fp.slice(lead).replace(/0+$/, '') || '0';
  }
  const mant = mantDigits.length > 1
    ? `${mantDigits[0]}.${mantDigits.slice(1)}`
    : mantDigits;
  return `${neg ? '-' : ''}${mant}e${exp}`;
}

/** x/y at the active significant-digit budget. */
export function formatXY(v, digits) {
  const rounded = add(bd(v), BD0, rounding(digits));
  const plain = rounded.toString();
  const n = toNumber(rounded);
  // Small ordinates (this view's Y ~ 3e-22) otherwise print a long run of leading zeros.
  if (n !== 0 && Number.isFinite(n) && Math.abs(n) < 1e-4) {
    return formatScientific(plain);
  }
  return plain;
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
 * @param {{ coloring?: string, digits?: number, iters?: number|null, mode?: string, tinyz?: boolean, aspect?: number, push?: boolean }} [opts]
 * @returns {string} query without `#`; empty string for the default home view
 */
export function serializeAim(aim, {
  coloring = DEFAULT_COLORING,
  digits,
  iters = null,
  mode = DEFAULT_MODE,
  tinyz = false,
  aspect,
} = {}) {
  const dig = Math.max(2, digits != null ? (digits | 0) : digitsForScale(aim.hx));
  const xs = formatXY(aim.x, dig);
  const ys = formatXY(aim.y, dig);
  const ss = formatScalePhi(aim.hx);
  const phi = Number(aim.phi) || 0;
  const c = normalizeColoring(coloring);
  const m = normalizeMode(mode);
  const i = iters != null && Number.isFinite(iters) ? Math.floor(iters) : null;

  const asp = aspect > 0 && Number.isFinite(aspect)
    ? aspect
    : (typeof window !== 'undefined'
      ? window.innerWidth / Math.max(1, window.innerHeight)
      : 1);
  const homeScale = formatScalePhi(defaultHomeHx(asp));

  // Home view with default/absent iters → no hash.
  const isDefaultHome =
    xs === DEFAULT_X
    && ys === DEFAULT_Y
    && (ss === homeScale || ss === formatScalePhi(DEFAULT_SCALE_MIN))
    && phi === 0
    && c === DEFAULT_COLORING
    && m === DEFAULT_MODE
    && (i == null || i === 2048);

  if (isDefaultHome && !tinyz) return '';

  const p = new URLSearchParams();
  p.set('x', xs);
  p.set('y', ys);
  p.set('scale', ss);
  if (phi !== 0) p.set('phi', formatScalePhi(phi));
  if (c !== DEFAULT_COLORING) p.set('c', c);
  if (i != null) p.set('iters', String(i));
  if (m !== DEFAULT_MODE) p.set('mode', 'bla');
  if (tinyz) p.set('tinyz', '1');
  return p.toString();
}

/** @returns {null | { x, y, hx, hy, phi: number, coloring: string, iters: number|null, mode: string, tinyz: boolean }} */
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
      tinyz: p.has('tinyz'),
    };
  } catch {
    return null;
  }
}

export function readAimFromLocation() {
  return parseAim(typeof location !== 'undefined' ? location.hash : '');
}

/**
 * Drop a pasted `/https://mandelbrot.js.org` (or `//https://…`) prefix and a
 * bare leading `//`, so history saves `/#x=…` rather than the proxy path.
 */
function cleanPathname(pathname) {
  let path = String(pathname || '/');
  let decoded = path;
  try { decoded = decodeURIComponent(path); } catch { /* keep path */ }
  const re = /\/+https?:\/\/(?:www\.)?mandelbrot\.js\.org\/?(.*)$/i;
  const m = decoded.match(re) || path.match(re);
  if (m) {
    path = m[1] || '';
    const hi = path.indexOf('#');
    if (hi >= 0) path = path.slice(0, hi);
    const qi = path.indexOf('?');
    if (qi >= 0) path = path.slice(0, qi);
  }
  path = path.replace(/^\/{2,}/, '/');
  if (!path || path[0] !== '/') path = `/${path}`;
  return path;
}

function locationWithoutQueryTinyZ(hash) {
  const params = new URLSearchParams(location.search);
  params.delete('tinyz');
  const search = params.toString();
  const q = search ? `?${search}` : '';
  return `${cleanPathname(location.pathname)}${q}${hash || ''}`;
}

/**
 * @param aim
 * @param {{ coloring?: string, digits?: number, iters?: number|null, mode?: string, tinyz?: boolean, push?: boolean }} [opts]
 *   push: true → history.pushState (Back/Forward between zooms);
 *         false/omit → replaceState (live pan/wheel without spamming history).
 *   tinyz: true writes hash tinyz=1 last and drops a legacy ?tinyz.
 */
export function writeAimToLocation(aim, opts = {}) {
  if (typeof history === 'undefined' || typeof location === 'undefined') return;
  const push = !!opts.push;
  const q = serializeAim(aim, opts);
  const apply = (url) => {
    if (push) history.pushState(null, '', url);
    else history.replaceState(null, '', url);
  };
  const url = locationWithoutQueryTinyZ(q ? '#' + q : '');
  const here = `${location.pathname}${location.search}${location.hash}`;
  if (here === url) return;
  // Absolute, so a dirty path like /https://mandelbrot.js.org/ cannot keep the prefix.
  apply(`${location.origin}${url}`);
}
