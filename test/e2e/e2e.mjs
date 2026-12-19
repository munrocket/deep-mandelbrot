/**
 * End-to-end: recapture the app's own render into a temp dir and compare to
 * the golden. Mask disagree limit is 1%. Does not rewrite screenshots and
 * does not run BLA↔PT (`npm run test:bla`).
 *
 * Usage:
 *   npm run test:e2e
 *   npm run test:e2e -- --only=l4-spine-interior
 *   npm run test:e2e -- --only=l1
 *
 * Requires HTTPS server (npm start) with a built bundle.
 *
 * Options:
 *   --only=l1-spine,l4-spine-interior   (exact ids)
 *   --only=l1                  (band shorthand)
 *   --dir=test/screenshots  (goldens; never written)
 *   --tol=16
 *   --mask-max=0.01
 *   --strict            mask=0 and every exterior pixel |Δ| ≤ tol
 *
 * Recapture writes to test/.tmp/e2e. That folder is removed at start, on
 * finish, and on Ctrl-C.
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { spawnSync } from 'child_process';
import { decodePngGray } from './packing.mjs';
import { arg, filterFixtures, onlyIds } from '../args.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, '../..');
const FIXTURES = JSON.parse(
  fs.readFileSync(path.join(ROOT, 'test/fixtures.json'), 'utf8'),
).fixtures;

const DIR = path.resolve(ROOT, arg('dir', 'test/screenshots'));
const STRICT = !!arg('strict', false);
const TOL = Number(arg('tol', 16));
const MASK_ARG = arg('mask-max', null);
const MASK_MAX = Number(MASK_ARG != null ? MASK_ARG : (STRICT ? 0 : 0.01));
const ONLY = onlyIds(arg('only', ''));
const TMP_DIR = path.join(ROOT, 'test/.tmp/e2e');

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

function capturedPng(dir, id) {
  const candidates = [`${id}-BQA.png`, `${id}-BLA.png`, `${id}-PT.png`];
  const found = candidates.filter((f) => fs.existsSync(path.join(dir, f)));
  return found.length === 1 ? found[0] : null;
}

function goldenPng(dir, id, preferredName) {
  if (preferredName && fs.existsSync(path.join(dir, preferredName))) return preferredName;
  for (const name of [`${id}-BQA.png`, `${id}-BLA.png`, `${id}-PT.png`]) {
    if (fs.existsSync(path.join(dir, name))) return name;
  }
  return null;
}

function algoFromFilename(name) {
  if (!name) return '?';
  if (name.includes('-BQA.')) return 'BQA';
  if (name.includes('-BLA.')) return 'BLA';
  return 'PT';
}

function compareGray(oldImg, newImg) {
  if (oldImg.width !== newImg.width || oldImg.height !== newImg.height) {
    return {
      ok: false,
      errors: [`size ${newImg.width}×${newImg.height} vs old ${oldImg.width}×${oldImg.height}`],
    };
  }
  const n = oldImg.gray.length;
  let maskDisagree = 0;
  let extN = 0;
  let absSum = 0;
  let maxAbs = 0;
  let overTol = 0;
  for (let i = 0; i < n; i++) {
    const a = oldImg.gray[i];
    const b = newImg.gray[i];
    const aIn = a === 0;
    const bIn = b === 0;
    if (aIn !== bIn) maskDisagree++;
    if (!aIn && !bIn) {
      const d = Math.abs(a - b);
      absSum += d;
      if (d > maxAbs) maxAbs = d;
      if (d > TOL) overTol++;
      extN++;
    }
  }
  const maskFrac = n ? maskDisagree / n : 0;
  const mae = extN ? absSum / extN : 0;
  const errors = [];
  if (maskFrac > MASK_MAX) {
    errors.push(`mask disagree ${(maskFrac * 100).toFixed(2)}% > ${(MASK_MAX * 100).toFixed(1)}%`);
  }
  if (STRICT) {
    if (maxAbs > TOL) {
      errors.push(`exterior maxΔ ${maxAbs} > tol ${TOL} (${overTol} px, strict)`);
    }
  } else if (mae > TOL) {
    errors.push(`exterior MAE ${mae.toFixed(2)} > tol ${TOL} (maxΔ=${maxAbs})`);
  }
  return {
    ok: errors.length === 0,
    errors,
    meta: `mask=${(maskFrac * 100).toFixed(2)}% MAE=${mae.toFixed(2)} maxΔ=${maxAbs}`,
  };
}

function regressionVsPrev(fixtures, newDir) {
  console.log(`\nRegression (new vs golden) in ${path.relative(ROOT, DIR)}`);
  console.log(
    `tol=${TOL}  mask-max=${MASK_MAX}`
      + (STRICT ? '  strict (per-pixel |Δ| ≤ tol)' : ''),
  );
  let failed = 0;

  for (const f of fixtures) {
      const name = capturedPng(newDir, f.id);
      const label = name ? `${f.id}[${algoFromFilename(name)}]` : f.id;

      if (!name) {
        failed++;
        console.log(`  FAIL ${label}  missing new capture`);
        continue;
      }
      const goldenName = goldenPng(DIR, f.id, name);
      const oldPath = goldenName ? path.join(DIR, goldenName) : path.join(DIR, name);
      const newPath = path.join(newDir, name);
      if (!goldenName || !fs.existsSync(oldPath)) {
        failed++;
        console.log(`  FAIL ${label}  no golden (run make-screenshots)`);
        continue;
      }

      let oldImg;
      let newImg;
      try {
        oldImg = decodePngGray(fs.readFileSync(oldPath));
        newImg = decodePngGray(fs.readFileSync(newPath));
      } catch (err) {
        failed++;
        console.log(`  FAIL ${label}  decode: ${err.message}`);
        continue;
      }

      const r = compareGray(oldImg, newImg);
      if (r.ok) {
        console.log(`  ok  ${label}  ${r.meta}`);
      } else {
        failed++;
        console.log(`  FAIL ${label}  ${r.meta}`);
        for (const e of r.errors) console.log(`       ${e}`);
      }
  }

  return failed;
}

function runNode(script, extraArgs = []) {
  const args = ['--experimental-detect-module', script, ...extraArgs];
  const r = spawnSync(process.execPath, args, {
    cwd: ROOT,
    stdio: 'inherit',
    env: process.env,
  });
  if (r.error) throw r.error;
  return r.status ?? 1;
}

function forwardArgs() {
  return process.argv.slice(2).filter((a) => {
    if (a === '--strict' || a.startsWith('--strict=')) return false;
    if (a.startsWith('--out=') || a.startsWith('--algo=')) return false;
    if (a === '--timings' || a === '--skip-timings') return false;
    return true;
  });
}

function main() {
  const fixtures = filterFixtures(FIXTURES, ONLY);
  if (ONLY && !fixtures.length) {
    console.error(`No fixtures match --only=${ONLY.join(',')} (id or band like l1)`);
    process.exit(1);
  }

  installTmpCleanup();
  removeTmp();
  fs.mkdirSync(TMP_DIR, { recursive: true });
  console.log(`E2E: capture app render to ${path.relative(ROOT, TMP_DIR)} (screenshots unchanged, mask 1%)`);
  const capStatus = runNode(
    path.join('test/e2e/make-screenshots.mjs'),
    [...forwardArgs(), `--out=${TMP_DIR}`, '--skip-timings'],
  );
  if (capStatus !== 0) {
    removeTmp();
    process.exit(capStatus);
  }

  const failed = regressionVsPrev(fixtures, TMP_DIR);
  removeTmp();

  if (failed) {
    console.error(`\nE2E failed (${failed})`);
    process.exit(1);
  }
  console.log('\nE2E ok');
  process.exit(0);
}

main();
