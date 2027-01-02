/**
 * Persist view aim + coloring + iters + optional forced algo in the URL hash:
 *   #x=…&y=…&scale=…&phi=…&c=stripe&iters=…&algo=bqa&tinyz=1&fgpu=f32e
 * scale is half-width. Aspect (hy) is fixed on draw.
 * Default view (-0.75, 0, min(hx,hy)=2, smooth, auto algo, no tinyz) → empty hash.
 * Half-extents use min: hx = 2·max(1,aspect) so the set fits any aspect.
 *
 * Algo routing:
 *   - By default (auto algo), `algo=` is OMITTED from the URL hash and chosen
 *     automatically by `autoAlgoForView(hx, imax)` (`PT`, `BQA`, or `BLA`).
 *   - When `#algo=pt`, `#algo=bla`, or `#algo=bqa` is explicitly present in the
 *     URL hash, that exact shader is pinned and preserved in the URL.
 *
 * tinyz routing:
 *   - By default, `tinyz=` is OMITTED and the renderer turns tiny-Z on
 *     automatically past the tiny-Z depth gate.
 *   - `#tinyz=1` forces tiny-Z on; `#tinyz=0` forces it off. Both stay in the URL.
 *   - A legacy `?tinyz` / `?tinyz=0` is read once, then moved into the hash.
 *
 * fgpu routing:
 *   - By default, `fgpu=` is OMITTED and the renderer picks f32 / f32e
 *     from zoom depth.
 *   - `#fgpu=f32` or `#fgpu=f32e` pins that GPU float tier and stays in the URL.
 */
import { realFrom, cameraSpec, digitsForScale, toNumber } from './scale.js';
import { DEFAULT_COLORING, resolveColoring } from './color.wgsl.js';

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

/** Normalize an algo string to `'PT' | 'BLA' | 'BQA'`, or `null` when absent. */
export function normalizeAlgo(v) {
  if (v == null || v === '') return null;
  const s = String(v).trim().toUpperCase();
  if (s === 'BQA') return 'BQA';
  if (s === 'BLA') return 'BLA';
  if (s === 'PT') return 'PT';
  return 'PT';
}

/** True when the hash explicitly sets algo= (vs absent → automatic tiered algo). */
export function hashHasAlgo(hash) {
  const raw = String(hash || '').replace(/^#/, '');
  if (!raw) return false;
  try {
    return new URLSearchParams(raw).has('algo');
  } catch {
    return false;
  }
}

/**
 * Parse an explicit tinyz flag.
 * Absent → `null` (auto). `1` / empty / true → on. `0` / false → off.
 * @returns {boolean|null}
 */
export function parseTinyZFlag(raw) {
  if (raw == null) return null;
  const s = String(raw).trim().toLowerCase();
  if (s === '0' || s === 'false' || s === 'no' || s === 'off') return false;
  return true;
}

/** Explicit tinyz override from a hash or query string, or `null` when omitted. */
export function tinyZOverrideFromParams(params) {
  if (!params || typeof params.has !== 'function' || !params.has('tinyz')) return null;
  return parseTinyZFlag(params.get('tinyz'));
}

/** True when the hash explicitly sets tinyz= (on or off). */
export function hashHasTinyZ(hash) {
  return hashTinyZOverride(hash) != null;
}

/** @returns {boolean|null} */
export function hashTinyZOverride(hash) {
  const raw = String(hash || '').replace(/^#/, '');
  if (!raw) return null;
  try {
    return tinyZOverrideFromParams(new URLSearchParams(raw));
  } catch {
    return null;
  }
}

/** Hash override, else legacy `?tinyz`. @returns {boolean|null} */
export function readTinyZOverride(hash, search) {
  const fromHash = hashTinyZOverride(hash);
  if (fromHash != null) return fromHash;
  try {
    return tinyZOverrideFromParams(new URLSearchParams(String(search || '').replace(/^\?/, '')));
  } catch {
    return null;
  }
}

/** Normalize a GPU float pin to `'f32' | 'f32e'`, or `null` when absent/invalid. */
export function normalizeFgpu(v) {
  if (v == null || v === '') return null;
  const s = String(v).trim().toLowerCase();
  if (s === 'f32' || s === 'f32e') return s;
  return null;
}

/** Explicit fgpu override from a hash, or `null` when omitted / invalid. */
export function hashFgpuOverride(hash) {
  const raw = String(hash || '').replace(/^#/, '');
  if (!raw) return null;
  try {
    const p = new URLSearchParams(raw);
    return p.has('fgpu') ? normalizeFgpu(p.get('fgpu')) : null;
  } catch {
    return null;
  }
}

/** Explicit orbitds override (`orbitds=0|1`) from a hash, or `null` when omitted. */
export function hashOrbitDsOverride(hash) {
  const raw = String(hash || '').replace(/^#/, '');
  if (!raw) return null;
  try {
    const p = new URLSearchParams(raw);
    return p.has('orbitds') ? parseTinyZFlag(p.get('orbitds')) : null;
  } catch {
    return null;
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
  const x = realFrom(v);
  const plain = digits != null ? x.toString(digits) : x.toString();
  const n = toNumber(x);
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
  return Math.max(1, Math.floor(n));
}

/**
 * Serialize view state to hash params (without leading `#`).
 * `algo` is ONLY emitted when explicitly passed (pinned via URL `#algo=pt|bla|bqa`);
 * passing `algo: null` / omitting `algo` keeps the URL clean for automatic algo.
 *
 * @param aim
 * @param {{ coloring?: string, digits?: number, iters?: number|null, algo?: string|null, tinyz?: boolean|null, fgpu?: string|null, aspect?: number, push?: boolean }} [opts]
 * @returns {string} query without `#`; empty string for the default home view
 */
export function serializeAim(aim, {
  coloring = DEFAULT_COLORING,
  digits,
  iters = null,
  algo = null,
  tinyz = null,
  fgpu = null,
  orbitds = null,
  aspect,
} = {}) {
  const dig = Math.max(2, digits != null ? (digits | 0) : digitsForScale(aim.hx));
  const xs = formatXY(aim.x, dig);
  const ys = formatXY(aim.y, dig);
  const ss = formatScalePhi(aim.hx);
  const phi = Number(aim.phi) || 0;
  const c = normalizeColoring(coloring);
  const m = normalizeAlgo(algo); // null unless explicitly pinned
  const g = normalizeFgpu(fgpu); // null unless explicitly pinned
  const i = iters != null && Number.isFinite(iters) ? Math.floor(iters) : null;

  const asp = aspect > 0 && Number.isFinite(aspect)
    ? aspect
    : (typeof window !== 'undefined'
      ? window.innerWidth / Math.max(1, window.innerHeight)
      : 1);
  const homeScale = formatScalePhi(defaultHomeHx(asp));

  // Home view with default/absent iters & unpinned algo → no hash.
  const isDefaultHome =
    xs === DEFAULT_X
    && ys === DEFAULT_Y
    && (ss === homeScale || ss === formatScalePhi(DEFAULT_SCALE_MIN))
    && phi === 0
    && c === DEFAULT_COLORING
    && m == null
    && (i == null || i === 2048);

  if (isDefaultHome && tinyz == null && g == null && orbitds == null) return '';

  const p = new URLSearchParams();
  p.set('x', xs);
  p.set('y', ys);
  p.set('scale', ss);
  if (phi !== 0) p.set('phi', formatScalePhi(phi));
  if (c !== DEFAULT_COLORING) p.set('c', c);
  if (i != null) p.set('iters', String(i));
  // Only serialize algo= when explicitly pinned; auto algo leaves URL clean.
  if (m != null) p.set('algo', m.toLowerCase());
  // Only serialize tinyz= when explicitly pinned; auto tiny-Z leaves URL clean.
  if (tinyz === true) p.set('tinyz', '1');
  else if (tinyz === false) p.set('tinyz', '0');
  // Only serialize fgpu= when explicitly pinned; auto GPU float leaves URL clean.
  if (g != null) p.set('fgpu', g);
  // Only serialize orbitds= when explicitly pinned; auto leaves URL clean.
  if (orbitds === true) p.set('orbitds', '1');
  else if (orbitds === false) p.set('orbitds', '0');
  return p.toString();
}

/** @returns {null | { x, y, hx, hy, phi: number, coloring: string, iters: number|null, algo: 'PT'|'BLA'|'BQA'|null, tinyz: boolean|null, fgpu: 'f32'|'f32e'|null, orbitds: boolean|null }} */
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
    const hx = realFrom(ss);
    const spec = cameraSpec(hx);
    const phi = p.has('phi') ? Number(p.get('phi')) : 0;
    if (!Number.isFinite(phi)) return null;
    return {
      x: realFrom(xs, spec),
      y: realFrom(ys, spec),
      hx: realFrom(hx, spec),
      hy: realFrom(hx, spec),
      phi,
      coloring: normalizeColoring(p.get('c')),
      iters: parseIters(p.get('iters')),
      algo: p.has('algo') ? normalizeAlgo(p.get('algo')) : null,
      tinyz: tinyZOverrideFromParams(p),
      fgpu: p.has('fgpu') ? normalizeFgpu(p.get('fgpu')) : null,
      orbitds: p.has('orbitds') ? parseTinyZFlag(p.get('orbitds')) : null,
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
 * @param {{ coloring?: string, digits?: number, iters?: number|null, algo?: string|null, tinyz?: boolean|null, fgpu?: string|null, push?: boolean }} [opts]
 *   push: true → history.pushState (Back/Forward between zooms);
 *         false/omit → replaceState (live pan/wheel without spamming history).
 *   tinyz: true/false writes hash tinyz=1/0; null/omit leaves auto tiny-Z out of the URL.
 *   fgpu: 'f32'|'f32e' pins the GPU float tier; null/omit leaves auto out of the URL.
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
