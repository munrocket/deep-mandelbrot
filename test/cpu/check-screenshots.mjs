/**
 * CPU-check golden G-buffer screenshots: 10×10 grid, GPU PNG vs CPU BD.
 *
 * For each fixture, loads the preferable-algo PNG (`<id>-BQA.png`, `<id>-BLA.png`, or `<id>-PT.png`), probes a fixed 10×10 pixel-center
 * grid, runs the BigDecimal lognu oracle (same points for stretch), and
 * compares gray within ±tol using the PNG's full-image lognu range.
 * If that misses but interior/exterior agrees, pairwise lognu order still passes.
 *
 * Usage:
 *   npm run test:cpu
 *
 * Options:
 *   --dir=test/screenshots
 *   --tol=16
 *   --grid=10
 *   --max-iters=N
 *   --only=l1-spine,l2-bla
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { decodePngGray, sampleGray } from '../e2e/packing.mjs';
import { arg, filterFixtures, onlyIds, preferredAlgo } from '../args.mjs';
import {
  EXPORT_W,
  EXPORT_H,
  aimFromFixture,
  estimateStretchAndPredict,
  pairwiseOrderAgreement,
  sampleGridPoints,
} from './oracle.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, '../..');
const FIXTURES = JSON.parse(
  fs.readFileSync(path.join(ROOT, 'test/fixtures.json'), 'utf8'),
).fixtures;

const DIR = path.resolve(ROOT, arg('dir', 'test/screenshots'));
const TOL = Number(arg('tol', 16));
const ORDER_MIN = 0.8;
const GRID = Math.max(2, Number(arg('grid', 10)) || 10);
const MAX_ITERS_ARG = arg('max-iters', null);
const ONLY = onlyIds(arg('only', ''));

function loadTimings() {
  const p = path.join(ROOT, 'test/timings.json');
  if (!fs.existsSync(p)) return {};
  try {
    const data = JSON.parse(fs.readFileSync(p, 'utf8'));
    return data && typeof data === 'object' ? data : {};
  } catch {
    return {};
  }
}

const TIMINGS = loadTimings();

/** Full-image lognu range the PNG was stretched with. */
function pngStretch(id, algo) {
  const row = TIMINGS[id];
  const e = row && row[algo];
  if (!e || !(Number(e.lognuMax) > Number(e.lognuMin))) return null;
  return { min: Number(e.lognuMin), max: Number(e.lognuMax) };
}

let liveLen = 0;

function fmtDur(ms) {
  const s = ms / 1000;
  if (s < 60) return `${s.toFixed(1)}s`;
  const m = Math.floor(s / 60);
  return `${m}m${String(Math.floor(s % 60)).padStart(2, '0')}s`;
}

function clearLive() {
  if (!liveLen || !process.stdout.isTTY) {
    liveLen = 0;
    return;
  }
  process.stdout.write(`\r${' '.repeat(liveLen)}\r`);
  liveLen = 0;
}

function live(text) {
  if (!process.stdout.isTTY) return;
  const pad = text.length < liveLen ? ' '.repeat(liveLen - text.length) : '';
  process.stdout.write(`\r${text}${pad}`);
  liveLen = text.length;
}

function logLine(text) {
  clearLive();
  console.log(text);
}

let lastLiveAt = 0;

function failureSummary(errors) {
  let gpuExt = 0;
  let bdExt = 0;
  let bdInt = 0;
  let gray = 0;
  let grayExample = '';
  const other = [];
  for (const e of errors) {
    if (e.includes('but BD interior')) gpuExt++;
    else if (e.includes('but GPU interior')) bdExt++;
    else if (e.includes('BD interior but GPU')) bdInt++;
    else if (e.includes('±')) {
      gray++;
      if (!grayExample) grayExample = e;
    } else other.push(e);
  }
  const parts = [];
  if (gpuExt) parts.push(`${gpuExt} GPU exterior, BD interior`);
  if (bdExt) parts.push(`${bdExt} BD exterior, GPU interior`);
  if (bdInt) parts.push(`${bdInt} BD interior, GPU exterior`);
  if (gray) parts.push(`${gray} gray mismatch${grayExample ? `: ${grayExample}` : ''}`);
  parts.push(...other);
  return parts.join('; ');
}

/** One live line while a fixture runs. Finished points are not logged. */
function makeProgress(id, startedAt) {
  return (ev) => {
    if (ev.done) return;
    const gap = process.stdout.isTTY ? 250 : 5000;
    const elapsed = Date.now() - startedAt;
    if (elapsed < gap) return;
    const now = Date.now();
    if (now - lastLiveAt < gap) return;
    lastLiveAt = now;
    const line =
      `  ${id}  point ${ev.i + 1}/${ev.total}  iter ${ev.n}/${ev.limit}  ${fmtDur(elapsed)}`;
    if (process.stdout.isTTY) live(line);
    else logLine(line);
  };
}

function printFixture(r) {
  const head = `${r.ok ? 'ok  ' : 'FAIL'} ${r.id}  ${fmtDur(r.ms)}` +
    `${r.meta ? `  ${r.meta}` : ''}`;
  if (r.ok) {
    logLine(`  ${head}`);
    return;
  }
  const why = failureSummary(r.errors);
  logLine(`  ${head}${why ? `  — ${why}` : ''}`);
}

function checkFixture(fixture) {
  const id = fixture.id;
  const algo = preferredAlgo(fixture);
  const file = `${id}-${algo}.png`;
  const full = path.join(DIR, file);
  const errors = [];
  if (!fs.existsSync(full)) {
    return { id, ok: false, errors: [`missing ${path.relative(ROOT, full)}`], points: 0 };
  }

  let img;
  try {
    img = decodePngGray(fs.readFileSync(full));
  } catch (err) {
    return { id, ok: false, errors: [`decode failed: ${err.message}`], points: 0 };
  }

  if (img.width !== EXPORT_W || img.height !== EXPORT_H) {
    errors.push(`size ${img.width}×${img.height}, expected ${EXPORT_W}×${EXPORT_H}`);
  }

  const maxIters =
    MAX_ITERS_ARG != null
      ? Math.min(fixture.iters, Number(MAX_ITERS_ARG) || 0)
      : fixture.iters;
  const aim = aimFromFixture(fixture, EXPORT_W, EXPORT_H);
  const { points } = sampleGridPoints(EXPORT_W, EXPORT_H, {
    gridW: GRID,
    gridH: GRID,
  });
  const stretch = pngStretch(id, algo);
  if (!stretch && !fixture.expectedBlack) {
    return {
      id,
      ok: false,
      errors: [`no lognu range for ${id} in timings.json`],
      points: 0,
    };
  }
  const oracle = estimateStretchAndPredict(aim, points, {
    width: EXPORT_W,
    height: EXPORT_H,
    maxIters,
    stretchMin: stretch && stretch.min,
    stretchMax: stretch && stretch.max,
    onProgress: makeProgress(id, Date.now()),
  });

  if (fixture.expectedBlack) {
    for (const pred of oracle.predicted) {
      const got = sampleGray(img.gray, img.width, pred.x, pred.y);
      if (got !== 0) {
        errors.push(`(${pred.x},${pred.y}) GPU gray ${got}, expect 0 (expectedBlack)`);
      }
      if (pred.escaped) {
        errors.push(
          `(${pred.x},${pred.y}) BD exterior (lognu=${pred.lognu.toFixed(3)}) but expectedBlack`,
        );
      }
    }
    return {
      id,
      ok: errors.length === 0,
      errors,
      points: oracle.predicted.length,
      meta: `expectedBlack grid=${GRID}×${GRID}`,
    };
  }

  const grayErrors = [];
  let maskOk = true;

  for (const pred of oracle.predicted) {
    const got = sampleGray(img.gray, img.width, pred.x, pred.y);

    if (pred.capped && !pred.escaped && got > 0) {
      errors.push(
        `(${pred.x},${pred.y}) GPU gray ${got} but BD interior within ${maxIters} iters`,
      );
      maskOk = false;
      continue;
    }
    if (pred.escaped && got === 0) {
      errors.push(
        `(${pred.x},${pred.y}) BD exterior (lognu=${pred.lognu.toFixed(3)}) but GPU interior 0`,
      );
      maskOk = false;
      continue;
    }
    if (!pred.escaped && got > 0) {
      errors.push(`(${pred.x},${pred.y}) BD interior but GPU gray ${got}`);
      maskOk = false;
      continue;
    }
    const loG = pred.grayMin != null ? pred.grayMin : pred.gray;
    const hiG = pred.grayMax != null ? pred.grayMax : pred.gray;
    if (got < loG - TOL || got > hiG + TOL) {
      const expStr = loG === hiG ? `${loG}±${TOL}` : `[${loG},${hiG}]±${TOL}`;
      grayErrors.push(
        `(${pred.x},${pred.y}) GPU ${got}, BD ${expStr}` +
          (pred.escaped ? ` (lognu=${pred.lognu.toFixed(4)})` : ' (interior)'),
      );
    }
  }

  if (grayErrors.length && maskOk) {
    const order = pairwiseOrderAgreement(oracle.predicted, (x, y) =>
      sampleGray(img.gray, img.width, x, y),
    );
    if (!(order.total >= 3 && order.ratio + 1e-9 >= ORDER_MIN)) {
      errors.push(...grayErrors);
    }
  } else if (grayErrors.length) {
    errors.push(...grayErrors);
  }

  if (oracle.exterior === 0) {
    errors.push(`no BD exterior on ${GRID}×${GRID} grid within ${maxIters} iters`);
  }

  const span =
    oracle.exterior > 0 ? (oracle.lognuMax - oracle.lognuMin).toFixed(4) : 'n/a';
  return {
    id,
    ok: errors.length === 0,
    errors,
    points: oracle.predicted.length,
    meta:
      `iters=${maxIters} dig=${oracle.digits} grid=${GRID}×${GRID}` +
      ` exterior=${oracle.exterior}/${oracle.predicted.length}` +
      ` lognuSpan=${span}`,
  };
}

function main() {
  const fixtures = filterFixtures(FIXTURES, ONLY);
  if (ONLY && !fixtures.length) {
    console.error(`No fixtures match --only=${ONLY.join(',')} (id or band like l1)`);
    process.exit(1);
  }

  console.log(
    `CPU↔GPU on ${fixtures.length} fixture(s) in ${path.relative(ROOT, DIR)}`,
  );
  const cap =
    MAX_ITERS_ARG != null ? `max-iters=${MAX_ITERS_ARG}` : 'max-iters=fixture';
  console.log(`tol=±${TOL}  grid=${GRID}×${GRID}  ${cap}`);

  const results = [];
  let failed = 0;
  for (const fixture of fixtures) {
    const t0 = Date.now();
    const r = checkFixture(fixture);
    r.ms = Date.now() - t0;
    results.push(r);
    if (!r.ok) failed++;
    printFixture(r);
  }
  clearLive();

  console.log(failed ? `\n${failed}/${results.length} failed` : `\nAll ${results.length} ok`);
  process.exit(failed ? 1 : 0);
}

main();
