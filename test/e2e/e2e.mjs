/**
 * End-to-end: snapshot current goldens → recapture → compare new vs old.
 * (`npm run test:e2e` passes --skip-bla-pt; use `npm run test:bla` for BLA↔PT.)
 *
 * Usage:
 *   npm run test:e2e
 *   npm run test:e2e -- --only=l4-spine
 *
 * Requires HTTPS server (npm start) with a built bundle.
 *
 * Options (forwarded to capture / compares):
 *   --only=l1-spine,l4-spine
 *   --dir=test/e2e/screenshots
 *   --tol=16
 *   --mask-max=0.02
 *   --skip-regression   only BLA↔PT (no old-vs-new)
 *   --skip-bla-pt       only old-vs-new regression (default via npm script)
 */
import fs from 'fs';
import os from 'os';
import path from 'path';
import { fileURLToPath } from 'url';
import { spawnSync } from 'child_process';
import { decodePngGray } from './packing.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, '../..');
const FIXTURES = JSON.parse(
  fs.readFileSync(path.join(__dirname, 'fixtures.json'), 'utf8'),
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
const MASK_MAX = Number(arg('mask-max', 0.02));
const ONLY = arg('only', '')
  ? String(arg('only')).split(',').map((s) => s.trim()).filter(Boolean)
  : null;
const SKIP_REGRESSION = !!arg('skip-regression', false);
const SKIP_BLA_PT = !!arg('skip-bla-pt', false);

function modesFor(fixture) {
  return fixture.expectedBlack ? ['BLA'] : ['BLA', 'PT'];
}

function listCapturePngs(fixtures) {
  const files = [];
  for (const f of fixtures) {
    for (const mode of modesFor(f)) {
      files.push(`${f.id}-${mode}.png`);
    }
  }
  return files;
}

function snapshotGoldens(files) {
  const prev = fs.mkdtempSync(path.join(os.tmpdir(), 'dm-e2e-prev-'));
  let n = 0;
  for (const name of files) {
    const src = path.join(DIR, name);
    if (!fs.existsSync(src)) continue;
    fs.copyFileSync(src, path.join(prev, name));
    n++;
  }
  return { prevDir: prev, count: n };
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
      extN++;
    }
  }
  const maskFrac = n ? maskDisagree / n : 0;
  const mae = extN ? absSum / extN : 0;
  const errors = [];
  if (maskFrac > MASK_MAX) {
    errors.push(`mask disagree ${(maskFrac * 100).toFixed(2)}% > ${(MASK_MAX * 100).toFixed(1)}%`);
  }
  if (mae > TOL) {
    errors.push(`exterior MAE ${mae.toFixed(2)} > tol ${TOL} (maxΔ=${maxAbs})`);
  }
  return {
    ok: errors.length === 0,
    errors,
    meta: `mask=${(maskFrac * 100).toFixed(2)}% MAE=${mae.toFixed(2)} maxΔ=${maxAbs}`,
  };
}

function regressionVsPrev(fixtures, prevDir) {
  console.log(`\nRegression (new vs previous) in ${path.relative(ROOT, DIR)}`);
  console.log(`tol=${TOL}  mask-max=${MASK_MAX}`);
  let failed = 0;
  let compared = 0;
  let missingOld = 0;

  for (const f of fixtures) {
    for (const mode of modesFor(f)) {
      const name = `${f.id}-${mode}.png`;
      const oldPath = path.join(prevDir, name);
      const newPath = path.join(DIR, name);
      const label = `${f.id}[${mode}]`;

      if (!fs.existsSync(newPath)) {
        failed++;
        console.log(`  FAIL ${label}  missing new capture`);
        continue;
      }
      if (!fs.existsSync(oldPath)) {
        missingOld++;
        console.log(`  skip ${label}  (no previous golden)`);
        continue;
      }

      compared++;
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
  }

  if (!compared && missingOld) {
    console.log('  (no previous goldens — capture stored as new baseline)');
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
  // Pass through flags that capture / bla-pt understand.
  return process.argv.slice(2).filter((a) => {
    if (a === '--skip-regression' || a === '--skip-bla-pt') return false;
    return true;
  });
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

  fs.mkdirSync(DIR, { recursive: true });
  const files = listCapturePngs(fixtures);
  const { prevDir, count } = snapshotGoldens(files);
  console.log(`E2E: snapshotted ${count} previous PNG(s) → ${prevDir}`);

  console.log('\n1) Capture screenshots');
  const capStatus = runNode(
    path.join('test/e2e/make-screenshots.mjs'),
    forwardArgs(),
  );
  if (capStatus !== 0) {
    // Restore any PNGs we already overwrote before aborting.
    let restored = 0;
    for (const name of files) {
      const bak = path.join(prevDir, name);
      if (!fs.existsSync(bak)) continue;
      fs.copyFileSync(bak, path.join(DIR, name));
      restored++;
    }
    console.error(
      `\nCapture failed — restored ${restored} previous golden(s) from snapshot.`,
    );
    try {
      fs.rmSync(prevDir, { recursive: true, force: true });
    } catch { /* ignore */ }
    process.exit(capStatus);
  }

  let failed = 0;

  if (!SKIP_REGRESSION) {
    failed += regressionVsPrev(fixtures, prevDir);
  }

  if (!SKIP_BLA_PT) {
    console.log('\n2) BLA↔PT gate');
    const ptStatus = runNode(
      path.join('test/e2e/compare-bla-pt.mjs'),
      forwardArgs(),
    );
    if (ptStatus !== 0) failed++;
  }

  try {
    fs.rmSync(prevDir, { recursive: true, force: true });
  } catch {
    /* ignore */
  }

  if (failed) {
    console.error(`\nE2E failed (${failed} check group(s))`);
    process.exit(1);
  }
  console.log('\nE2E ok');
  process.exit(0);
}

main();
