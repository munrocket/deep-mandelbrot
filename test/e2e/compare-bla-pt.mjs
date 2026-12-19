/**
 * Primary per-band gate: compare BLA vs PT G-buffer goldens.
 *
 * Options:
 *   --tol=16
 *   --mask-max=0.02
 *   --only=l1-spine,l2-spine
 *   --speed-min=1.5
 *
 * BLA and PT captures write to test/.tmp/bla. That folder is removed at
 * start, on finish, and on Ctrl-C. Goldens in test/screenshots stay unchanged.
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { spawnSync } from 'child_process';
import { decodePngGray } from './packing.mjs';
import { arg, bandFromId, filterFixtures, onlyIds } from '../args.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, '../..');
const FIXTURES = JSON.parse(
  fs.readFileSync(path.join(ROOT, 'test/fixtures.json'), 'utf8'),
).fixtures;

const TOL = Number(arg('tol', 16));
const MASK_MAX = Number(arg('mask-max', 0.02));
const SPEED_MIN = Number(arg('speed-min', 1.5));
const SKIP_ALGO = String(arg('skip-algo', 'BQA')).toUpperCase() === 'BLA' ? 'BLA' : 'BQA';
const ONLY = onlyIds(arg('only', ''));
const TMP_DIR = path.join(ROOT, 'test/.tmp/bla');

function removeTmp() {
  try { fs.rmSync(TMP_DIR, { recursive: true, force: true }); } catch { /* ignore */ }
}

function installTmpCleanup() {
  const stop = (signal) => {
    removeTmp();
    process.exit(signal === 'SIGINT' ? 130 : 143);
  };
  process.on('SIGINT', () => stop('SIGINT'));
  process.on('SIGTERM', () => stop('SIGTERM'));
  process.on('exit', removeTmp);
}

let timingsCache = null;
function readTiming(id, algo) {
  if (!timingsCache) {
    const p = path.join(ROOT, 'test/timings.json');
    if (!fs.existsSync(p)) {
      timingsCache = {};
    } else {
      try {
        timingsCache = JSON.parse(fs.readFileSync(p, 'utf8')) || {};
      } catch {
        timingsCache = {};
      }
    }
  }
  const entry = timingsCache[id] && timingsCache[id][algo];
  if (!entry) return null;
  return { cpuMs: entry.cpu ?? entry.prep, gpuMs: entry.gpu };
}

function comparePair(fixture) {
  const id = fixture.id;
  const blaPath = path.join(TMP_DIR, `${id}-${SKIP_ALGO}.png`);
  const ptPath = path.join(TMP_DIR, `${id}-PT.png`);
  const errors = [];

  if (!fs.existsSync(blaPath)) errors.push(`missing ${path.relative(ROOT, blaPath)}`);
  if (!fs.existsSync(ptPath)) errors.push(`missing ${path.relative(ROOT, ptPath)}`);
  if (errors.length) {
    return { id, ok: false, errors, skip: false };
  }

  let bla;
  let pt;
  try {
    bla = decodePngGray(fs.readFileSync(blaPath));
    pt = decodePngGray(fs.readFileSync(ptPath));
  } catch (err) {
    return { id, ok: false, errors: [`decode failed: ${err.message}`], skip: false };
  }

  if (bla.width !== pt.width || bla.height !== pt.height) {
    errors.push(`size mismatch BLA ${bla.width}×${bla.height} vs PT ${pt.width}×${pt.height}`);
  }

  const n = Math.min(bla.gray.length, pt.gray.length);
  let maskDisagree = 0;
  let extN = 0;
  let absSum = 0;
  let maxAbs = 0;

  for (let i = 0; i < n; i++) {
    const a = bla.gray[i];
    const b = pt.gray[i];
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

  if (maskFrac > MASK_MAX) {
    errors.push(
      `mask disagree ${(maskFrac * 100).toFixed(2)}% (${maskDisagree}/${n}) > ${(MASK_MAX * 100).toFixed(1)}%`,
    );
  }
  if (extN === 0 && maskDisagree === 0) {
    errors.push('both frames all-interior (unexpected for non-expectedBlack)');
  }
  if (mae > TOL) {
    errors.push(`exterior MAE ${mae.toFixed(2)} > tol ${TOL} (maxΔ=${maxAbs})`);
  }

  const tBla = readTiming(id, SKIP_ALGO) || readTiming(id, 'BLA');
  const tPt = readTiming(id, 'PT');
  let speedNote = '';
  if (tBla && tPt && tBla.gpuMs > 0 && tPt.gpuMs > 0) {
    const ratio = tPt.gpuMs / tBla.gpuMs;
    speedNote = `gpu PT/${SKIP_ALGO}=${ratio.toFixed(2)}x (${SKIP_ALGO} ${tBla.gpuMs}ms, PT ${tPt.gpuMs}ms)`;
    const band = bandFromId(fixture);
    const bandNum = /^L(\d+)/i.test(band) ? Number(RegExp.$1) : 0;
    // Soft-s from the first iter (σ ≲ 2^-126 ≈ 1e-38) disables BLA skips — BLA≈PT expected.
    const scale = Number(fixture.scale);
    const softFromStart =
      Number.isFinite(scale) && scale > 0 && scale < 1e-38;
    if (bandNum >= 3 && !softFromStart && ratio + 1e-9 < SPEED_MIN) {
      errors.push(
        `BLA not faster enough: PT/BLA gpu ${ratio.toFixed(2)}x < ${SPEED_MIN} at ${band || 'L3+'}`,
      );
    } else if (softFromStart && ratio + 1e-9 < SPEED_MIN) {
      speedNote += ' (soft σ — BLA speed gate skipped)';
    }
  }

  return {
    id,
    ok: errors.length === 0,
    errors,
    skip: false,
    meta: `mask=${(maskFrac * 100).toFixed(2)}% MAE=${mae.toFixed(2)} maxΔ=${maxAbs}`
      + (speedNote ? ` ${speedNote}` : ''),
  };
}

/** Capture skip-algo (BQA or BLA) and PT into the temp dir. Goldens are left alone. */
function capturePairs(fixtures) {
  for (const f of fixtures) {
    if (f.expectedBlack) continue;
    for (const algo of [SKIP_ALGO, 'PT']) {
      const file = path.join(TMP_DIR, `${f.id}-${algo}.png`);
      console.log(`  capture ${f.id} [${algo}]`);
      const r = spawnSync(process.execPath, [
        '--experimental-detect-module',
        path.join('test/e2e/make-screenshots.mjs'),
        `--only=${f.id}`,
        `--algo=${algo}`,
        `--out=${TMP_DIR}`,
        '--skip-timings',
      ], { cwd: ROOT, stdio: 'inherit', env: process.env });
      if (r.error) throw r.error;
      if ((r.status ?? 1) !== 0 || !fs.existsSync(file)) {
        console.error(`  capture failed for ${f.id} [${algo}]`);
        process.exit(r.status || 1);
      }
    }
  }
}

function main() {
  let fixtures = ONLY
    ? filterFixtures(FIXTURES, ONLY)
    : FIXTURES.filter((f) => !f.expectedBlack);
  if (ONLY && !fixtures.length) {
    console.error(`No fixtures match --only=${ONLY.join(',')} (id or band like l1)`);
    process.exit(1);
  }

  installTmpCleanup();
  removeTmp();
  fs.mkdirSync(TMP_DIR, { recursive: true });
  console.log(`BLA↔PT capture to ${path.relative(ROOT, TMP_DIR)} (screenshots unchanged)`);
  capturePairs(fixtures);

  console.log(`BLA↔PT compare in ${path.relative(ROOT, TMP_DIR)}`);
  console.log(`tol=${TOL}  mask-max=${MASK_MAX}  speed-min=${SPEED_MIN}`);

  const results = [];
  for (const f of fixtures) {
    if (f.expectedBlack) {
      results.push({ id: f.id, ok: true, skip: true, errors: [], meta: 'expectedBlack skip' });
      continue;
    }
    results.push(comparePair(f));
  }

  let failed = 0;
  for (const r of results) {
    if (r.skip) {
      console.log(`  skip ${r.id}  (${r.meta})`);
      continue;
    }
    if (r.ok) {
      console.log(`  ok  ${r.id}  ${r.meta || ''}`);
    } else {
      failed++;
      console.log(`  FAIL ${r.id}  ${r.meta || ''}`);
      for (const e of r.errors) console.log(`       ${e}`);
    }
  }

  console.log(failed ? `\n${failed}/${results.filter((r) => !r.skip).length} failed` : `\nAll ok`);
  removeTmp();
  process.exit(failed ? 1 : 0);
}

main();
