/**
 * CPU-check golden G-buffer screenshots: 10×10 grid, GPU PNG vs CPU BD.
 *
 * For each fixture, loads `<id>-BLA.png`, probes a fixed 10×10 pixel-center
 * grid, runs the BigDecimal lognu oracle (same points for stretch), and
 * compares gray. Absolute gray (±tol) preferred; if it drifts but masks agree,
 * pairwise BD-lognu vs PNG-gray order can still pass.
 *
 * Usage:
 *   npm run test:cpu
 *
 * Options:
 *   --dir=test/e2e/screenshots
 *   --tol=16
 *   --grid=10
 *   --max-iters=N
 *   --only=l1-spine,l2-bla
 *   --order-min=0.8
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { decodePngGray, sampleGray } from '../e2e/packing.mjs';
import {
  EXPORT_W,
  EXPORT_H,
  aimFromFixture,
  estimateStretchAndPredict,
  sampleGridPoints,
  pairwiseOrderAgreement,
} from './oracle.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, '../..');
const FIXTURES = JSON.parse(
  fs.readFileSync(path.join(ROOT, 'test/e2e/fixtures.json'), 'utf8'),
).fixtures;

function arg(name, fallback = null) {
  const pref = `--${name}=`;
  const hit = process.argv.find((a) => a.startsWith(pref));
  if (hit) return hit.slice(pref.length);
  if (process.argv.includes(`--${name}`)) return true;
  return fallback;
}

const DIR = path.resolve(ROOT, arg('dir', 'test/e2e/screenshots'));
const TOL = Number(arg('tol', 16));
const GRID = Math.max(2, Number(arg('grid', 10)) || 10);
const MAX_ITERS_ARG = arg('max-iters', null);
const ORDER_MIN = Number(arg('order-min', 0.8));
const ONLY = arg('only', '')
  ? String(arg('only')).split(',').map((s) => s.trim()).filter(Boolean)
  : null;

function checkFixture(fixture) {
  const id = fixture.id;
  const file = `${id}-BLA.png`;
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
  const oracle = estimateStretchAndPredict(aim, points, {
    width: EXPORT_W,
    height: EXPORT_H,
    maxIters,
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
    if (Math.abs(got - pred.gray) > TOL) {
      grayErrors.push(
        `(${pred.x},${pred.y}) GPU ${got}, BD ${pred.gray}±${TOL}` +
          (pred.escaped ? ` (lognu=${pred.lognu.toFixed(4)})` : ' (interior)'),
      );
    }
  }

  let how = 'gray';
  if (grayErrors.length && maskOk) {
    const order = pairwiseOrderAgreement(oracle.predicted, (x, y) =>
      sampleGray(img.gray, img.width, x, y),
    );
    if (order.total >= 3 && order.ratio + 1e-9 >= ORDER_MIN) {
      how = `order ${(order.ratio * 100).toFixed(0)}% (gray drift)`;
    } else {
      errors.push(...grayErrors);
      if (order.total >= 3) {
        errors.push(
          `pairwise BD-lognu/PNG-gray order ${order.agree}/${order.total} ` +
            `(${(order.ratio * 100).toFixed(0)}%) < ${(ORDER_MIN * 100).toFixed(0)}%`,
        );
      }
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
      ` lognuSpan=${span} via=${how}`,
  };
}

function main() {
  let fixtures = FIXTURES;
  if (ONLY) {
    fixtures = FIXTURES.filter((f) => ONLY.includes(f.id));
    if (!fixtures.length) {
      console.error(`No fixtures match --only=${ONLY.join(',')}`);
      process.exit(1);
    }
  }

  console.log(
    `CPU↔GPU on ${fixtures.length} fixture(s) in ${path.relative(ROOT, DIR)}`,
  );
  const cap =
    MAX_ITERS_ARG != null ? `max-iters=${MAX_ITERS_ARG}` : 'max-iters=fixture';
  console.log(`tol=±${TOL}  grid=${GRID}×${GRID}  ${cap}  order-min=${ORDER_MIN}`);

  const results = [];
  for (const fixture of fixtures) {
    const t0 = Date.now();
    process.stdout.write(`  …  ${fixture.id}\r`);
    const r = checkFixture(fixture);
    r.ms = Date.now() - t0;
    results.push(r);
  }

  let failed = 0;
  for (const r of results) {
    if (r.ok) {
      console.log(`  ok  ${r.id}  (${r.points} pts, ${r.ms}ms${r.meta ? `, ${r.meta}` : ''})`);
    } else {
      failed++;
      console.log(`  FAIL ${r.id}  (${r.ms}ms${r.meta ? `, ${r.meta}` : ''})`);
      for (const e of r.errors) console.log(`       ${e}`);
    }
  }

  console.log(failed ? `\n${failed}/${results.length} failed` : `\nAll ${results.length} ok`);
  process.exit(failed ? 1 : 0);
}

main();
