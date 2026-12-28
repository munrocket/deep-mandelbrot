/**
 * Rename fixtures to the renderer layer their scale actually uses, keep
 * tiny-Z from the live renderer gates, and rebuild each `url` from x, y,
 * scale, phi, iters, and any algo already recorded in the URL, add URL, or golden PNG.
 * Algo is not chosen here: make-screenshots writes the live render choice into the URL.
 * The JSON `"algo"` field is omitted. Fixtures are sorted by id on rewrite and on `--add`.
 *
 * Layers follow the live gates. Ids are `lN-eN`, plus `-mbrot` when the
 * golden has a large interior region:
 *   L1  f32                  scale >= EXTENDED_SCALE_THRESHOLD
 *   L2  extended             EXTENDED > scale > AUTO_BQA_SCALE
 *   L3  extended skip-table  1e-38 <= scale <= AUTO_BQA_SCALE
 *   L4  soft σ from iter 0   F32E < scale < 1e-38
 *   L5  f32e + tiny-Z       shouldAutoTinyZ (scale <= F32E, and f64 underflow)
 *
 * Usage:
 *   npm run fix-fixtures
 *   npm run fix-fixtures -- --add='https://localhost:8443/#x=…&y=…&scale=…'
 *   npm run fix-fixtures -- --add='#x=…&y=…&scale=…' --name='My POI'
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import {
  AUTO_BQA_SCALE,
  shouldAutoTinyZ,
} from '../src/deepzoom/index.js';
import {
  EXTENDED_SCALE_THRESHOLD,
  F32E_DEPTH_THRESHOLD,
} from '../src/deepzoom/shaders.wgsl.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, '..');
const FIXTURES_PATH = path.join(__dirname, 'fixtures.json');
const TIMINGS_PATH = path.join(__dirname, 'timings.json');
const SHOTS = path.join(__dirname, 'screenshots');
/** `--add=URL` or `--add URL`. Rejoin hash params if the shell split on `&`. */
function readAddArg() {
  const eq = process.argv.find((a) => a.startsWith('--add='));
  let raw = eq ? eq.slice('--add='.length) : null;
  let start = -1;
  if (raw == null) {
    start = process.argv.indexOf('--add');
    if (start < 0) return null;
    raw = process.argv[start + 1] && !process.argv[start + 1].startsWith('--')
      ? process.argv[start + 1]
      : '';
  } else {
    start = process.argv.indexOf(eq);
  }
  const parts = [String(raw || '')];
  for (let i = start + (eq ? 1 : 2); i < process.argv.length; i++) {
    const a = process.argv[i];
    if (a.startsWith('--')) break;
    if (!a.includes('=')) break;
    parts.push(a);
  }
  return parts.join('&');
}

function readNameArg() {
  const eq = process.argv.find((a) => a.startsWith('--name='));
  if (eq) return eq.slice('--name='.length).trim() || null;
  const i = process.argv.indexOf('--name');
  if (i >= 0 && process.argv[i + 1] && !process.argv[i + 1].startsWith('--')) {
    return String(process.argv[i + 1]).trim() || null;
  }
  return null;
}

/** Hash query from a full view URL, `#x=…`, or bare `x=…&scale=…`. */
function hashFromAdd(raw) {
  let s = String(raw || '').trim();
  if ((s.startsWith("'") && s.endsWith("'")) || (s.startsWith('"') && s.endsWith('"'))) {
    s = s.slice(1, -1).trim();
  }
  if (!s) throw new Error('--add needs a view URL or hash with x, y, and scale');
  const hashAt = s.indexOf('#');
  if (hashAt >= 0) return s.slice(hashAt + 1);
  if (/(?:^|[?&])x=/.test(s) && /(?:^|[?&])scale=/.test(s)) {
    return s.replace(/^[^?]*\?/, '');
  }
  try {
    const u = new URL(s.includes('://') ? s : `https://${s}`);
    if (u.hash) return u.hash.replace(/^#/, '');
  } catch {
    /* fall through */
  }
  throw new Error(`cannot parse --add URL: ${raw}`);
}

function parseIters(raw) {
  if (raw == null || raw === '') return null;
  const n = Number(raw);
  if (!Number.isFinite(n) || n < 1) return null;
  return Math.max(1, Math.floor(n));
}

/** `'PT' | 'BLA' | 'BQA'`, or `null` when absent / unknown. */
function normalizeAlgo(v) {
  if (v == null || v === '') return null;
  const s = String(v).trim().toUpperCase();
  if (s === 'BQA' || s === 'BLA' || s === 'PT') return s;
  return null;
}

function algoFromUrl(url) {
  const hash = String(url || '').split('#')[1] || '';
  if (!hash) return null;
  try {
    const p = new URLSearchParams(hash);
    return p.has('algo') ? normalizeAlgo(p.get('algo')) : null;
  } catch {
    return null;
  }
}

/** Unique golden `<id>-BQA|BLA|PT.png`, if exactly one exists. */
function algoFromGolden(id) {
  if (!id) return null;
  const found = [];
  for (const algo of ['BQA', 'BLA', 'PT']) {
    if (fs.existsSync(path.join(SHOTS, `${id}-${algo}.png`))) found.push(algo);
  }
  return found.length === 1 ? found[0] : null;
}

/** Algo from URL, leftover JSON field, add stub, or a unique golden PNG. */
function knownAlgo(f) {
  return algoFromUrl(f?.url)
    || normalizeAlgo(f?.algo)
    || algoFromGolden(f?.id);
}

function scaleField(raw) {
  const text = String(raw).trim();
  const n = Number(text);
  if (n > 0 && Number.isFinite(n)) return n;
  return text;
}

function sameCoord(a, b) {
  return String(a).trim() === String(b).trim();
}

function sameScale(a, b) {
  const as = String(a).trim();
  const bs = String(b).trim();
  if (as === bs) return true;
  const an = Number(as);
  const bn = Number(bs);
  return an > 0 && bn > 0 && Number.isFinite(an) && Number.isFinite(bn) && an === bn;
}

/** Build a fixture stub from a copied explorer URL / hash. */
function fixtureFromAdd(raw, name) {
  const p = new URLSearchParams(hashFromAdd(raw));
  const x = p.get('x');
  const y = p.get('y');
  const scale = p.get('scale');
  if (x == null || y == null || scale == null || x === '' || y === '' || scale === '') {
    throw new Error('--add URL must include x, y, and scale');
  }
  const stub = {
    name: name || `POI @ ${formatScale(scale)}`,
    x: String(x),
    y: String(y),
    scale: scaleField(scale),
  };
  const phi = p.has('phi') ? Number(p.get('phi')) : 0;
  if (Number.isFinite(phi) && phi !== 0) stub.phi = phi;
  const iters = parseIters(p.get('iters'));
  if (iters != null) stub.iters = iters;
  const algo = p.has('algo') ? normalizeAlgo(p.get('algo')) : null;
  if (algo) stub.algo = algo;
  return stub;
}

function findDuplicate(fixtures, stub) {
  return fixtures.find((f) => (
    sameCoord(f.x, stub.x) && sameCoord(f.y, stub.y) && sameScale(f.scale, stub.scale)
  )) || null;
}

const SOFT_SIGMA = 1e-38;
const FRAME_PIXELS = 160 * 120;
/** Interior share that marks a minibrot / filled-set view. */
const MBROT_INTERIOR = 0.05;

function scaleNumber(scale) {
  const n = Number(scale);
  if (n > 0 && Number.isFinite(n)) return n;
  return 0;
}

/** Live renderer layer / tiny-Z for a fixture scale. Algo is recorded later. */
export function renderChoices(scale) {
  const hx = scale;
  const s = scaleNumber(scale);
  const tinyz = shouldAutoTinyZ(hx, hx);
  const extended = tinyz || !(s >= EXTENDED_SCALE_THRESHOLD);
  let layer = 1;
  if (tinyz || !(s > 0) || s <= F32E_DEPTH_THRESHOLD) layer = 5;
  else if (s < SOFT_SIGMA) layer = 4;
  else if (extended && s <= AUTO_BQA_SCALE) layer = 3;
  else if (extended) layer = 2;
  return {
    layer,
    tinyz,
    extended,
  };
}

/** Renderer layer for a fixture scale. */
export function layerForScale(scale) {
  return renderChoices(scale).layer;
}

function scaleExponent(scale) {
  const text = String(scale).trim();
  const m = /e([+-]?\d+)$/i.exec(text);
  if (m) return `e${Math.abs(Number(m[1]))}`;
  const n = Number(scale);
  if (n > 0 && Number.isFinite(n)) {
    const sci = /e([+-]?\d+)$/i.exec(n.toExponential());
    if (sci) return `e${Math.abs(Number(sci[1]))}`;
  }
  return 'deep';
}

function formatScale(scale) {
  const raw = String(scale).trim();
  const n = Number(raw);
  if (Number.isFinite(n) && n !== 0) {
    const a = Math.abs(n);
    if (a < 1e-2 || a >= 1e4) return n.toExponential(3).replace(/e\+/i, 'e');
    return String(+n.toFixed(3));
  }
  const m = /^([+-]?\d+(?:\.\d+)?)[eE]([+-]?\d+)$/.exec(raw);
  if (m) {
    const mant = Number(m[1]);
    const exp = m[2].replace(/^\+/, '');
    if (Number.isFinite(mant) && mant !== 0) {
      return `${mant.toExponential(3).split('e')[0]}e${exp}`;
    }
  }
  return raw;
}

function fixtureUrl(f, algo) {
  const hash = new URLSearchParams();
  hash.set('x', String(f.x));
  hash.set('y', String(f.y));
  hash.set('scale', formatScale(f.scale));
  const phi = Number(f.phi);
  if (Number.isFinite(phi) && phi !== 0) hash.set('phi', formatScale(phi));
  if (f.iters != null) hash.set('iters', String(f.iters | 0));
  // Keep algo= in the URL when a screenshot, add URL, or golden already recorded it.
  if (algo) hash.set('algo', String(algo).toLowerCase());
  return `https://localhost:8443/#${hash.toString()}`;
}

/** Ids are `lN-eN`. Keep an existing `-eN` suffix; otherwise use the scale exponent. */
function layerExponent(f) {
  const fromId = /(?:^|-)e(\d+)(?:-mbrot)?$/i.exec(String(f.id || ''));
  if (fromId) return `e${fromId[1]}`;
  return scaleExponent(f.scale);
}

function exteriorCount(timingRow) {
  if (!timingRow || typeof timingRow !== 'object') return null;
  for (const algo of ['BQA', 'BLA', 'PT']) {
    if (timingRow[algo]?.error) continue;
    const n = Number(timingRow[algo]?.exterior);
    if (Number.isFinite(n)) return n;
  }
  const n = Number(timingRow.exterior);
  return Number.isFinite(n) ? n : null;
}

function wantsMbrot(f, timings) {
  if (f.expectedBlack) return true;
  if (/(?:^|-)mbrot$/i.test(String(f.id || '')) || /minibrot/i.test(String(f.name || ''))) return true;
  const exterior = exteriorCount(timings?.[f.id]);
  if (exterior == null) return false;
  const interior = Math.max(0, FRAME_PIXELS - exterior);
  return interior / FRAME_PIXELS >= MBROT_INTERIOR;
}

function assignIds(fixtures, timings) {
  const planned = fixtures.map((f) => {
    const choices = renderChoices(f.scale);
    const mbrot = wantsMbrot(f, timings);
    const base = `l${choices.layer}-${layerExponent(f)}${mbrot ? '-mbrot' : ''}`;
    return { f, layer: choices.layer, choices, base, mbrot };
  });
  const used = new Set();
  for (const row of planned) {
    let id = row.base;
    let n = 2;
    while (used.has(id)) {
      id = `${row.base}-${n}`;
      n += 1;
    }
    used.add(id);
    row.id = id;
  }
  planned.sort((a, b) => String(a.id).localeCompare(String(b.id), undefined, {
    numeric: true,
    sensitivity: 'base',
  }));
  return planned;
}

function renameFile(from, to) {
  if (from === to || !fs.existsSync(from)) return false;
  if (fs.existsSync(to)) throw new Error(`refusing to overwrite ${to}`);
  fs.renameSync(from, to);
  return true;
}

function main() {
  const ladder = JSON.parse(fs.readFileSync(FIXTURES_PATH, 'utf8'));
  const fixtures = Array.isArray(ladder) ? ladder : ladder.fixtures;
  if (!Array.isArray(fixtures)) throw new Error('fixtures.json has no fixtures array');

  const addRaw = readAddArg();
  if (addRaw != null) {
    const stub = fixtureFromAdd(addRaw, readNameArg());
    const dup = findDuplicate(fixtures, stub);
    if (dup) {
      throw new Error(`POI already in fixtures as ${dup.id}`);
    }
    fixtures.push(stub);
    console.log(`add ${stub.name}  scale=${stub.scale}`);
  }

  const timings = fs.existsSync(TIMINGS_PATH)
    ? JSON.parse(fs.readFileSync(TIMINGS_PATH, 'utf8'))
    : {};
  const planned = assignIds(fixtures, timings);
  const renames = [];

  for (const row of planned) {
    const oldId = row.f.id;
    const algo = knownAlgo(row.f) || algoFromGolden(row.id);
    const next = {
      ...row.f,
      id: row.id,
      url: fixtureUrl(row.f, algo),
    };
    delete next.algo;
    if (row.choices.tinyz) next.tinyz = true;
    else delete next.tinyz;
    // Keep field order stable: id, name, url, then the rest. Algo lives in the URL only.
    const ordered = { id: next.id, name: next.name, url: next.url };
    for (const [k, v] of Object.entries(next)) {
      if (k === 'id' || k === 'name' || k === 'url' || k === 'algo') continue;
      ordered[k] = v;
    }
    row.next = ordered;
    if (oldId && oldId !== row.id) renames.push([oldId, row.id]);
    const tiny = row.choices.tinyz ? ' tinyz' : '';
    const from = oldId || '(new)';
    const algoLabel = algo || 'auto';
    console.log(`${from} → ${row.id}  L${row.layer} ${algoLabel}${tiny}  scale=${row.f.scale}`);
  }

  const out = Array.isArray(ladder) ? planned.map((r) => r.next) : { ...ladder, fixtures: planned.map((r) => r.next) };
  fs.writeFileSync(FIXTURES_PATH, JSON.stringify(out, null, 2) + '\n');

  for (const [oldId, newId] of renames) {
    for (const algo of ['BQA', 'BLA', 'PT']) {
      const from = path.join(SHOTS, `${oldId}-${algo}.png`);
      const to = path.join(SHOTS, `${newId}-${algo}.png`);
      if (renameFile(from, to)) console.log(`  png ${path.basename(from)} → ${path.basename(to)}`);
    }
  }

  if (fs.existsSync(TIMINGS_PATH)) {
    const next = {};
    if (timings._meta) next._meta = timings._meta;
    const map = new Map(planned.map((r) => [r.f.id, r.id]));
    // Keep timings key order aligned with fixtures.json, then leftovers.
    for (const row of planned) {
      const oldId = row.f.id;
      const src = (oldId && timings[oldId]) || timings[row.id];
      if (src) next[row.id] = src;
    }
    for (const [id, row] of Object.entries(timings)) {
      if (id === '_meta') continue;
      const nid = map.get(id) || id;
      if (next[nid] == null) next[nid] = row;
    }
    fs.writeFileSync(TIMINGS_PATH, JSON.stringify(next, null, 2) + '\n');
    const keyCount = Object.keys(next).filter((k) => k !== '_meta').length;
    console.log(`timings keys: ${keyCount}`);
  }

  console.log(`updated ${path.relative(ROOT, FIXTURES_PATH)}`);
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  try {
    main();
  } catch (err) {
    console.error(err && err.message ? err.message : err);
    process.exit(1);
  }
}
