/**
 * Rename fixtures to the renderer layer their scale actually uses, choose
 * PT/BLA and tiny-Z from the live renderer gates, and rebuild each `url`
 * from x, y, scale, phi, iters, and those choices.
 *
 * Layers follow the live gates. Ids are `lN-eN`, plus `-mbrot` when the
 * golden has a large interior region:
 *   L1  f32                  scale >= EXTENDED_SCALE_THRESHOLD
 *   L2  extended, PT         EXTENDED > scale > AUTO_BLA_SCALE
 *   L3  extended + BLA       1e-38 <= scale <= AUTO_BLA_SCALE
 *   L4  soft σ from iter 0   F32EI < scale < 1e-38
 *   L5  f32ei + tiny-Z       shouldAutoTinyZ (scale <= F32EI, and f64 underflow)
 *
 * Usage:
 *   npm run fixtures-fix
 *   npm run fixtures-fix -- --dry-run
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import {
  AUTO_BLA_SCALE,
  shouldAutoBla,
  shouldAutoTinyZ,
} from '../src/deepzoom/index.js';
import {
  EXTENDED_SCALE_THRESHOLD,
  F32EI_DEPTH_THRESHOLD,
} from '../src/deepzoom/shaders.wgsl.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, '..');
const FIXTURES_PATH = path.join(__dirname, 'fixtures.json');
const TIMINGS_PATH = path.join(__dirname, 'timings.json');
const SHOTS = path.join(__dirname, 'screenshots');
const DRY = process.argv.includes('--dry-run');

const SOFT_SIGMA = 1e-38;
const FRAME_PIXELS = 160 * 120;
/** Interior share that marks a minibrot / filled-set view. */
const MBROT_INTERIOR = 0.05;

function scaleNumber(scale) {
  const n = Number(scale);
  if (n > 0 && Number.isFinite(n)) return n;
  return 0;
}

/** Live renderer choices for a fixture scale. */
export function renderChoices(scale) {
  const hx = scale;
  const s = scaleNumber(scale);
  const bla = shouldAutoBla(hx);
  const tinyz = shouldAutoTinyZ(hx, hx);
  const extended = tinyz || !(s >= EXTENDED_SCALE_THRESHOLD);
  let layer = 1;
  if (tinyz || !(s > 0) || s <= F32EI_DEPTH_THRESHOLD) layer = 5;
  else if (s < SOFT_SIGMA) layer = 4;
  else if (bla || s <= AUTO_BLA_SCALE) layer = 3;
  else if (extended) layer = 2;
  return {
    layer,
    mode: bla ? 'BLA' : 'PT',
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

function fixtureUrl(f, choices) {
  const hash = new URLSearchParams();
  hash.set('x', String(f.x));
  hash.set('y', String(f.y));
  hash.set('scale', formatScale(f.scale));
  const phi = Number(f.phi);
  if (Number.isFinite(phi) && phi !== 0) hash.set('phi', formatScale(phi));
  if (f.iters != null) hash.set('iters', String(f.iters | 0));
  // Same serialization as the app: mode=bla only when BLA, tinyz=1 when tiny-Z.
  if (choices.mode === 'BLA') hash.set('mode', 'bla');
  if (choices.tinyz) hash.set('tinyz', '1');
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
  for (const mode of ['BLA', 'PT']) {
    const n = Number(timingRow[mode]?.exterior);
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
    if (used.has(row.base)) {
      throw new Error(`duplicate fixture id ${row.base}`);
    }
    used.add(row.base);
    row.id = row.base;
  }
  return planned;
}

function renameFile(from, to) {
  if (from === to || !fs.existsSync(from)) return false;
  if (fs.existsSync(to)) throw new Error(`refusing to overwrite ${to}`);
  if (!DRY) fs.renameSync(from, to);
  return true;
}

function main() {
  const ladder = JSON.parse(fs.readFileSync(FIXTURES_PATH, 'utf8'));
  const fixtures = Array.isArray(ladder) ? ladder : ladder.fixtures;
  if (!Array.isArray(fixtures)) throw new Error('fixtures.json has no fixtures array');

  const timings = fs.existsSync(TIMINGS_PATH)
    ? JSON.parse(fs.readFileSync(TIMINGS_PATH, 'utf8'))
    : {};
  const planned = assignIds(fixtures, timings);
  const renames = [];

  for (const row of planned) {
    const oldId = row.f.id;
    const next = {
      ...row.f,
      id: row.id,
      url: fixtureUrl(row.f, row.choices),
      mode: row.choices.mode,
    };
    if (row.choices.tinyz) next.tinyz = true;
    else delete next.tinyz;
    // Keep field order stable: id, name, url, mode, then the rest.
    const ordered = { id: next.id, name: next.name, url: next.url, mode: next.mode };
    for (const [k, v] of Object.entries(next)) {
      if (k === 'id' || k === 'name' || k === 'url' || k === 'mode') continue;
      ordered[k] = v;
    }
    row.next = ordered;
    if (oldId !== row.id) renames.push([oldId, row.id]);
    const tiny = row.choices.tinyz ? ' tinyz' : '';
    console.log(`${oldId} → ${row.id}  L${row.layer} ${row.choices.mode}${tiny}  scale=${row.f.scale}`);
  }

  if (!DRY) {
    const out = Array.isArray(ladder) ? planned.map((r) => r.next) : { ...ladder, fixtures: planned.map((r) => r.next) };
    fs.writeFileSync(FIXTURES_PATH, JSON.stringify(out, null, 2) + '\n');
  }

  for (const [oldId, newId] of renames) {
    for (const mode of ['BLA', 'PT']) {
      const from = path.join(SHOTS, `${oldId}-${mode}.png`);
      const to = path.join(SHOTS, `${newId}-${mode}.png`);
      if (renameFile(from, to)) console.log(`  png ${path.basename(from)} → ${path.basename(to)}`);
    }
  }

  if (fs.existsSync(TIMINGS_PATH)) {
    const next = {};
    const map = new Map(planned.map((r) => [r.f.id, r.id]));
    for (const [id, row] of Object.entries(timings)) {
      next[map.get(id) || id] = row;
    }
    if (!DRY) fs.writeFileSync(TIMINGS_PATH, JSON.stringify(next, null, 2) + '\n');
    console.log(`timings keys: ${Object.keys(next).length}`);
  }

  console.log(DRY ? 'dry run — no files written' : `updated ${path.relative(ROOT, FIXTURES_PATH)}`);
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) main();
