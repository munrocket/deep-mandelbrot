/**
 * Compare every captured algo against a reference algo, using goldens on disk.
 *
 * With `--algo=all` goldens there are up to three frames per fixture
 * (`<id>-BQA.png`, `<id>-BLA.png`, `<id>-PT.png`). This gate checks that the
 * skip-table algos agree with the reference (PT by default) on mask and
 * exterior grey, and prints the gpu speedup from timings.json.
 *
 * Golden-only: no browser, no recapture. Run `npm run make-screenshots --
 * --algo=all` first to produce the frames.
 *
 * Usage:
 *   npm run test:algos
 *   npm run test:algos -- --only=l4-e39,l3-e28
 *   npm run test:algos -- --only=l1              # band shorthand
 *
 * Options:
 *   --dir=test/screenshots   goldens to read (never written)
 *   --ref=PT                 reference algo (PT | BQA | BLA)
 *   --algos=BQA,BLA,PT       candidates to compare (default: all found)
 *   --tol=16                 exterior MAE limit
 *   --mask-max=0.02          interior/exterior disagreement limit
 *   --no-speed               skip the gpu speedup report
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { decodePngGray } from './packing.mjs';
import { arg, filterFixtures, onlyIds } from '../args.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, '../..');

const ladder = JSON.parse(fs.readFileSync(path.join(ROOT, 'test/fixtures.json'), 'utf8'));
const FIXTURES = Array.isArray(ladder) ? ladder : ladder.fixtures;

const DIR = path.resolve(ROOT, arg('dir', 'test/screenshots'));
const REF = String(arg('ref', 'PT')).toUpperCase();
const TOL = Number(arg('tol', 16));
const MASK_MAX = Number(arg('mask-max', 0.02));
const SHOW_SPEED = !arg('no-speed', false);
const ONLY = onlyIds(arg('only', ''));
const ALGO_ORDER = ['BQA', 'BLA', 'PT'];

if (!ALGO_ORDER.includes(REF)) {
  console.error(`Invalid --ref=${REF} (use BQA, BLA, or PT)`);
  process.exit(1);
}

const CANDIDATES = arg('algos', null)
  ? String(arg('algos')).split(',').map((s) => s.trim().toUpperCase())
      .filter((a) => ALGO_ORDER.includes(a))
  : ALGO_ORDER;
if (!CANDIDATES.length) {
  console.error(`Invalid --algos=${arg('algos')} (use any of ${ALGO_ORDER.join(',')})`);
  process.exit(1);
}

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

/** Algos that actually have a golden on disk for this fixture. */
function availableAlgos(id) {
  return ALGO_ORDER.filter((a) => fs.existsSync(path.join(DIR, `${id}-${a}.png`)));
}

function gpuMs(id, algo) {
  const e = TIMINGS[id] && TIMINGS[id][algo];
  const v = e && Number(e.gpu);
  return Number.isFinite(v) && v > 0 ? v : null;
}

function fmtMs(v) {
  if (v == null) return '—';
  return v >= 1000 ? `${(v / 1000).toFixed(2)}s` : `${Math.round(v)}ms`;
}

/** Mask / exterior-grey metrics for a pair of grayscale frames. */
function compareGray(refImg, candImg) {
  if (refImg.width !== candImg.width || refImg.height !== candImg.height) {
    return {
      ok: false,
      errors: [`size ${candImg.width}×${candImg.height} vs ref ${refImg.width}×${refImg.height}`],
    };
  }

  const n = refImg.gray.length;
  let maskDisagree = 0;
  let extN = 0;
  let absSum = 0;
  let maxAbs = 0;

  for (let i = 0; i < n; i++) {
    const a = refImg.gray[i];
    const b = candImg.gray[i];
    const aIn = a === 0;
    const bIn = b === 0;
    if (aIn !== bIn) maskDisagree++;
    if (!aIn && !bIn) {
      const d = Math.abs(a - b);
      absSum += d;
      if (d > maxAbs) maxAbs = d;
      extN++;
    }
  }

  const maskFrac = n ? maskDisagree / n : 0;
  const mae = extN ? absSum / extN : 0;
  const errors = [];

  if (maskFrac > MASK_MAX) {
    errors.push(
      `mask disagree ${(maskFrac * 100).toFixed(2)}% (${maskDisagree}/${n}) > ${(MASK_MAX * 100).toFixed(1)}%`,
    );
  }
  if (extN === 0 && maskDisagree === 0) {
    errors.push('both frames all-interior (not a useful exterior comparison)');
  }
  if (mae > TOL) {
    errors.push(`exterior MAE ${mae.toFixed(2)} > tol ${TOL} (maxΔ=${maxAbs})`);
  }

  return {
    ok: errors.length === 0,
    errors,
    maskFrac,
    mae,
    maxAbs,
    extN,
  };
}

function pad(s, w) {
  const str = String(s);
  return str.length >= w ? str : str + ' '.repeat(w - str.length);
}

function main() {
  const fixtures = filterFixtures(FIXTURES, ONLY);
  if (ONLY && !fixtures.length) {
    console.error(`No fixtures match --only=${ONLY.join(',')} (id or band like l1)`);
    process.exit(1);
  }

  console.log(`Algo agreement in ${path.relative(ROOT, DIR)}`);
  console.log(`ref=${REF}  tol=${TOL}  mask-max=${MASK_MAX}${SHOW_SPEED ? '' : '  (speed off)'}`);

  const rows = [];
  let failed = 0;
  let missing = 0;

  for (const f of fixtures) {
    const id = f.id;
    const have = availableAlgos(id);
    const others = CANDIDATES.filter((a) => a !== REF);

    if (!have.length) {
      missing++;
      rows.push({ id, missing: true, line: `  ${pad(id, 18)}  no goldens (run make-screenshots --algo=all)` });
      continue;
    }

    const refAlgo = have.includes(REF) ? REF : have[0];
    const refNote = refAlgo === REF ? '' : `  ref→${refAlgo} (no ${REF} golden)`;

    let refImg;
    try {
      refImg = decodePngGray(fs.readFileSync(path.join(DIR, `${id}-${refAlgo}.png`)));
    } catch (err) {
      failed++;
      rows.push({ id, line: `  FAIL ${pad(id, 18)}  decode ${refAlgo}: ${err.message}` });
      continue;
    }

    const parts = [];
    const failures = [];
    let compared = 0;

    for (const algo of others) {
      if (algo === refAlgo) continue;
      if (!have.includes(algo)) {
        parts.push(`${algo} —`);
        continue;
      }
      let candImg;
      try {
        candImg = decodePngGray(fs.readFileSync(path.join(DIR, `${id}-${algo}.png`)));
      } catch (err) {
        failures.push(`${algo}: decode ${err.message}`);
        parts.push(`${algo} decode-fail`);
        continue;
      }

      compared++;
      const r = compareGray(refImg, candImg);
      const speed = gpuMs(id, refAlgo) != null && gpuMs(id, algo) != null
        ? gpuMs(id, refAlgo) / gpuMs(id, algo)
        : null;
      const speedStr = SHOW_SPEED && speed != null ? ` ${speed.toFixed(2)}x` : '';

      if (r.ok) {
        parts.push(
          `${algo} ok mask=${(r.maskFrac * 100).toFixed(2)}% MAE=${r.mae.toFixed(2)}${speedStr}`,
        );
      } else {
        for (const e of r.errors) failures.push(`${algo}: ${e}`);
        parts.push(
          `${algo} FAIL mask=${(r.maskFrac * 100).toFixed(2)}% MAE=${r.mae.toFixed(2)}${speedStr}`,
        );
      }
    }

    if (failures.length) failed++;
    if (!compared) {
      rows.push({
        id,
        solo: true,
        line: `  ${pad(id, 18)}  single golden (${refAlgo}) — nothing to compare`,
      });
      continue;
    }
    const status = failures.length ? 'FAIL' : 'ok  ';
    const head = `  ${status} ${pad(id, 18)}`;
    rows.push({ id, line: `${head}  ${parts.join('  ·  ')}${refNote}`, failures });
  }

  for (const r of rows) {
    console.log(r.line);
    for (const e of r.failures || []) console.log(`       ${e}`);
  }

  const compared = rows.filter((r) => !r.missing && !r.solo).length;
  const solo = rows.filter((r) => r.solo).length;
  console.log('');
  if (missing) console.log(`${missing} fixture(s) had no goldens`);
  if (solo) console.log(`${solo} fixture(s) had only one golden — capture with --algo=all to compare`);
  if (!compared) {
    console.error('Nothing compared. Capture goldens first: npm run make-screenshots -- --algo=all');
    process.exit(1);
  }
  console.log(failed ? `${failed}/${compared} failed` : `All ${compared} ok`);
  process.exit(failed ? 1 : 0);
}

main();
