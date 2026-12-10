/**
 * Primary per-band gate: compare BLA vs PT G-buffer goldens.
 *
 * Usage:
 *   npm run test:bla-pt
 *
 * Options:
 *   --dir=test/e2e/screenshots
 *   --tol=16              max exterior mean abs gray delta
 *   --mask-max=0.02       max interior/exterior mask disagreement fraction
 *   --only=l1-spine,l2-spine
 *   --speed-min=1.5       require PT gpuMs / BLA gpuMs ≥ this for L3+ when both timings exist
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { decodePngGray } from './packing.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, '../..');
const GLITCH_FIXTURES = JSON.parse(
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
const SPEED_MIN = Number(arg('speed-min', 1.5));
const ONLY = arg('only', '')
  ? String(arg('only')).split(',').map((s) => s.trim()).filter(Boolean)
  : null;

let timingsCache = null;
function readTiming(id, mode) {
  if (!timingsCache) {
    const p = path.join(DIR, 'timings.json');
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
  const entry = timingsCache[id] && timingsCache[id][mode];
  if (!entry) return null;
  return { cpuMs: entry.cpu, gpuMs: entry.gpu };
}

function comparePair(fixture) {
  const id = fixture.id;
  const blaPath = path.join(DIR, `${id}-BLA.png`);
  const ptPath = path.join(DIR, `${id}-PT.png`);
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

  const tBla = readTiming(id, 'BLA');
  const tPt = readTiming(id, 'PT');
  let speedNote = '';
  if (tBla && tPt && tBla.gpuMs > 0 && tPt.gpuMs > 0) {
    const ratio = tPt.gpuMs / tBla.gpuMs;
    speedNote = `gpu PT/BLA=${ratio.toFixed(2)}x (BLA ${tBla.gpuMs}ms, PT ${tPt.gpuMs}ms)`;
    // BLA overhead only pays off on deeper bands (L1/L2 often PT-faster on GPU).
    const band = String(fixture.band || '');
    const bandNum = /^L(\d+)/i.test(band) ? Number(RegExp.$1) : 0;
    if (bandNum >= 3 && ratio + 1e-9 < SPEED_MIN) {
      errors.push(
        `BLA not faster enough: PT/BLA gpu ${ratio.toFixed(2)}x < ${SPEED_MIN} at ${band || 'L3+'}`,
      );
    }
  }

  return {
    id,
    ok: errors.length === 0,
    errors,
    skip: false,
    meta: `mask=${(maskFrac * 100).toFixed(2)}% MAE=${mae.toFixed(2)} maxΔ=${maxAbs}` +
      (speedNote ? ` ${speedNote}` : ''),
  };
}

function main() {
  let fixtures = GLITCH_FIXTURES.filter((f) => !f.expectedBlack);
  if (ONLY) {
    fixtures = GLITCH_FIXTURES.filter((f) => ONLY.includes(f.id));
    if (!fixtures.length) {
      console.error(`No fixtures match --only=${ONLY.join(',')}`);
      process.exit(1);
    }
  }

  console.log(`BLA↔PT compare in ${path.relative(ROOT, DIR)}`);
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
  process.exit(failed ? 1 : 0);
}

main();
