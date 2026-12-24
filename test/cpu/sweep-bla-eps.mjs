/**
 * Prove-before-tighten: sweep BLA ε / minLevel on a fixture.
 *
 * Builds one BD reference, then for each (eps, minLevel) candidate reports:
 *   - packed R stats (skip opportunity / table limits)
 *   - small-grid CPU PT↔BLA mask disagree + exterior gray MAE
 *
 * Usage:
 *   npm run test:bla-eps -- --only=l2-spine,l3-bla
 *
 * Options:
 *   --only=l2-spine,l3-bla
 *   --eps=1e-5,1e-6,5.96e-8,2.33e-10
 *   --grid=4
 *   --max-iters=N
 *   --tol=16
 *   --mask-max=0.02
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { computeReference } from '../../src/deepzoom/reference.js';
import { buildBLA, buildBQA, decodeRFromKey, perturbPixel } from '../../src/deepzoom/perturbation.js';
import {
  blaEpsForScale,
  blaMinLevelForScale,
} from '../../src/deepzoom/index.js';
import { digitsForScale, realFrom } from '../../src/deepzoom/scale.js';
import {
  EXPORT_W,
  EXPORT_H,
  aimFromFixture,
  pixelClip,
  stretchGray,
  sampleGridPoints,
} from './oracle.mjs';
import { arg, filterFixtures, onlyIds } from '../args.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, '../..');
const FIXTURES = JSON.parse(
  fs.readFileSync(path.join(ROOT, 'test/fixtures.json'), 'utf8'),
).fixtures;

const DEFAULT_EPS = [1e-5, 1e-6, Math.pow(2, -24), Math.pow(2, -32)];
const BAND_R = 1e-2; // GPU bla_band_ok → R ≈ 0.01
const ESCAPE_R2 = 65536;
const MAX_BLA_STEPS = 1024;

function parseNumList(raw, fallback) {
  if (raw == null || raw === '') return fallback;
  return String(raw)
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean)
    .map((s) => Number(s))
    .filter((n) => Number.isFinite(n) && n > 0);
}

const ONLY = onlyIds(arg('only', ''));
const ALGO = String(arg('algo', 'BQA')).toUpperCase() === 'BLA' ? 'BLA' : 'BQA';
const EPS_LIST = parseNumList(arg('eps', null), DEFAULT_EPS);
const GRID = Math.max(2, Number(arg('grid', 4)) || 4);
const MAX_ITERS_ARG = arg('max-iters', null);
const TOL = Number(arg('tol', 16));
const MASK_MAX = Number(arg('mask-max', 0.02));

function fmtEps(eps) {
  if (!(eps > 0) || !Number.isFinite(eps)) return String(eps);
  const n24 = Math.pow(2, -24);
  const n32 = Math.pow(2, -32);
  if (Math.abs(eps - n24) / n24 < 1e-9) return '2^-24';
  if (Math.abs(eps - n32) / n32 < 1e-9) return '2^-32';
  if (Math.abs(eps - 1e-5) / 1e-5 < 1e-9) return '1e-5';
  if (Math.abs(eps - 1e-6) / 1e-6 < 1e-9) return '1e-6';
  return eps.toExponential(3);
}

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const i = Math.min(sorted.length - 1, Math.max(0, Math.ceil(p * sorted.length) - 1));
  return sorted[i];
}

function packedRadii(bla) {
  const Rs = [];
  if (!bla || !bla.entryCount) return Rs;
  if (bla.probesU32) {
    const u32 = bla.probesU32;
    for (let i = 0; i < bla.entryCount; i++) {
      const o = i * 2;
      const l = u32[o];
      if (!(l > 0)) continue;
      const r = decodeRFromKey(u32[o + 1]);
      if (!(r > 0) || !Number.isFinite(r)) continue;
      Rs.push(r);
    }
    Rs.sort((a, b) => a - b);
    return Rs;
  }
  if (!bla.entriesU32) return Rs;
  const u32 = bla.entriesU32;
  const stride = bla.stride || (bla.algo === 'BLA' ? 6 : 8);
  const lOff = stride === 8 ? 6 : 4;
  const rOff = stride === 8 ? 7 : 5;
  for (let i = 0; i < bla.entryCount; i++) {
    const o = i * stride;
    const l = u32[o + lOff];
    if (!(l > 0)) continue;
    const r = decodeRFromKey(u32[o + rOff]);
    if (!(r > 0) || !Number.isFinite(r)) continue;
    Rs.push(r);
  }
  Rs.sort((a, b) => a - b);
  return Rs;
}

function tableStats(bla) {
  const Rs = packedRadii(bla);
  const underBand = Rs.filter((r) => r < BAND_R).length;
  return {
    entryCount: bla?.entryCount ?? 0,
    withR: Rs.length,
    fracR: bla?.entryCount ? Rs.length / bla.entryCount : 0,
    medianR: percentile(Rs, 0.5),
    p90R: percentile(Rs, 0.9),
    maxR: Rs.length ? Rs[Rs.length - 1] : 0,
    underBand,
    fracUnderBand: Rs.length ? underBand / Rs.length : 0,
  };
}

/** Pixel delta c relative to reference at view center (shader clip + optional φ). */
function pixelDelta(aim, px, py, width, height) {
  const hx = Number(aim.hx != null ? aim.hx : aim.scale);
  const hy = aim.hy != null ? Number(aim.hy) : hx * (height / width);
  const { fx, fy } = pixelClip(px, py, width, height);
  let dx = fx * hx;
  let dy = fy * hy;
  const phi = Number(aim.phi) || 0;
  if (phi !== 0) {
    const c = Math.cos(phi);
    const s = Math.sin(phi);
    const rx = dx * c - dy * s;
    const ry = dx * s + dy * c;
    dx = rx;
    dy = ry;
  }
  return { x: dx, y: dy };
}

function smoothLognu(res, maxIters) {
  if (!res.escaped) return { escaped: false, lognu: 0, n: res.n ?? maxIters };
  const zz = res.zx * res.zx + res.zy * res.zy;
  let zzN = Number.isFinite(zz) ? zz : 256 * 4;
  zzN = Math.min(Math.max(zzN, 1.0001), 1e30);
  const nu = res.n - Math.log2(Math.log2(zzN)) + 4;
  return { escaped: true, lognu: Math.log(nu + 1) * 5, n: res.n };
}

function compareGrid(ref, aim, bla, points, maxIters) {
  const width = EXPORT_W;
  const height = EXPORT_H;
  const ptSamples = [];
  const blaSamples = [];
  let blaStepsSum = 0;

  for (const pt of points) {
    const c = pixelDelta(aim, pt.x, pt.y, width, height);
    const ptRes = perturbPixel(ref, c, {
      maxIters,
      escapeR2: ESCAPE_R2,
      bla: null,
    });
    const blaRes = perturbPixel(ref, c, {
      maxIters,
      escapeR2: ESCAPE_R2,
      bla,
      maxBlaSteps: MAX_BLA_STEPS,
    });
    blaStepsSum += blaRes.blaSteps || 0;
    ptSamples.push(smoothLognu(ptRes, maxIters));
    blaSamples.push(smoothLognu(blaRes, maxIters));
  }

  let lognuMin = Infinity;
  let lognuMax = -Infinity;
  for (const s of [...ptSamples, ...blaSamples]) {
    if (s.escaped) {
      if (s.lognu < lognuMin) lognuMin = s.lognu;
      if (s.lognu > lognuMax) lognuMax = s.lognu;
    }
  }
  if (!(lognuMax > lognuMin)) {
    lognuMin = 0;
    lognuMax = 0;
  }

  let maskDisagree = 0;
  let extN = 0;
  let absSum = 0;
  for (let i = 0; i < points.length; i++) {
    const a = ptSamples[i];
    const b = blaSamples[i];
    if (a.escaped !== b.escaped) maskDisagree++;
    if (a.escaped && b.escaped) {
      const ga = stretchGray(a.lognu, lognuMin, lognuMax);
      const gb = stretchGray(b.lognu, lognuMin, lognuMax);
      absSum += Math.abs(ga - gb);
      extN++;
    }
  }

  const n = points.length;
  return {
    maskFrac: n ? maskDisagree / n : 0,
    maskDisagree,
    mae: extN ? absSum / extN : 0,
    extN,
    avgBlaSteps: n ? blaStepsSum / n : 0,
    ok: (n ? maskDisagree / n : 0) <= MASK_MAX && (extN ? absSum / extN : 0) <= TOL,
  };
}

function minLevelsFor(base) {
  const set = new Set([
    Math.max(0, base - 1),
    base,
    base + 1,
  ]);
  return [...set].sort((a, b) => a - b);
}

function viewCAbsFromAim(aim, width, height) {
  const hx = Number(aim.hx != null ? aim.hx : aim.scale);
  const hy = aim.hy != null ? Number(aim.hy) : hx * (height / width);
  // Origin = center → offset 0; bound is corner of view.
  return Math.hypot(hx, hy);
}

function sweepFixture(fixture) {
  const id = fixture.id;
  const aim = aimFromFixture(fixture);
  const hx = Number(aim.hx);
  const ladderEps = blaEpsForScale(hx);
  const ladderMin = blaMinLevelForScale(hx);
  const maxIters =
    MAX_ITERS_ARG != null
      ? Math.min(fixture.iters, Number(MAX_ITERS_ARG) || 0)
      : fixture.iters;
  const digits = digitsForScale(realFrom(hx));
  const cAbs = viewCAbsFromAim(aim, EXPORT_W, EXPORT_H);
  const { points, gridW, gridH } = sampleGridPoints(EXPORT_W, EXPORT_H, {
    digits,
    gridW: GRID,
    gridH: GRID,
  });

  console.log(`\n→ ${id}  scale=${hx}  iters=${maxIters}  digits=${digits}`);
  console.log(
    `  ladder: eps=${fmtEps(ladderEps)}  minLevel=${ladderMin}  cAbs=${cAbs.toExponential(3)}`,
  );
  console.log(`  grid: ${gridW}×${gridH} (${points.length} pts)  tol=${TOL}  mask-max=${MASK_MAX}`);

  const t0 = performance.now();
  const ref = computeReference(aim.x, aim.y, maxIters, {
    digits,
    scale: realFrom(hx),
    escapeR2: ESCAPE_R2,
  });
  const refMs = performance.now() - t0;
  console.log(`  ref: M=${ref.M}  ${refMs.toFixed(0)}ms`);

  const rows = [];
  for (const eps of EPS_LIST) {
    for (const minLevel of minLevelsFor(ladderMin)) {
      const t1 = performance.now();
      const bla = ALGO === 'BLA'
        ? buildBLA(ref, { eps, cAbs, minLevel })
        : buildBQA(ref, { eps, cAbs, minLevel });
      const buildMs = performance.now() - t1;
      const stats = tableStats(bla);
      const t2 = performance.now();
      const cmp = compareGrid(ref, aim, bla, points, maxIters);
      const gridMs = performance.now() - t2;
      const current =
        Math.abs(eps - ladderEps) / ladderEps < 1e-9 && minLevel === ladderMin;
      rows.push({
        eps,
        minLevel,
        current,
        buildMs,
        gridMs,
        stats,
        cmp,
      });
    }
  }

  // Prefer current ladder row first in summary, else by eps then minLevel.
  rows.sort((a, b) => {
    if (a.current !== b.current) return a.current ? -1 : 1;
    if (a.eps !== b.eps) return a.eps - b.eps;
    return a.minLevel - b.minLevel;
  });

  console.log(
    '  eps        minL  R>0%   medR      p90R      maxR      <1e-2  mask%   MAE    blaSteps  ok',
  );
  for (const row of rows) {
    const s = row.stats;
    const c = row.cmp;
    const mark = row.current ? '*' : ' ';
    console.log(
      `  ${mark}${fmtEps(row.eps).padEnd(9)} ${String(row.minLevel).padStart(4)}  `
        + `${(100 * s.fracR).toFixed(1).padStart(5)}%  `
        + `${s.medianR.toExponential(2).padStart(8)}  `
        + `${s.p90R.toExponential(2).padStart(8)}  `
        + `${s.maxR.toExponential(2).padStart(8)}  `
        + `${String(s.underBand).padStart(5)}  `
        + `${(100 * c.maskFrac).toFixed(2).padStart(5)}%  `
        + `${c.mae.toFixed(2).padStart(5)}  `
        + `${c.avgBlaSteps.toFixed(1).padStart(8)}  `
        + `${c.ok ? 'ok' : 'FAIL'}`,
    );
  }

  const current = rows.find((r) => r.current);
  const looserOk = rows.filter(
    (r) => r.eps > ladderEps * 1.01 && r.minLevel <= ladderMin && r.cmp.ok,
  );
  let verdict = 'inconclusive';
  if (current && current.cmp.ok && looserOk.length) {
    verdict = `keep ladder — looser ε still OK (${looserOk.map((r) => fmtEps(r.eps)).join(', ')}); tightening not justified`;
  } else if (current && current.cmp.ok && !looserOk.length) {
    const looseFail = rows.filter((r) => r.eps > ladderEps * 1.01 && r.minLevel === ladderMin && !r.cmp.ok);
    if (looseFail.length) {
      verdict = `mid/strict ε justified — looser fails (${looseFail.map((r) => fmtEps(r.eps)).join(', ')}) while ladder ok`;
    } else {
      verdict = 'keep ladder — current ok (no looser candidate at this minLevel failed)';
    }
  } else if (current && !current.cmp.ok) {
    const tighterOk = rows.filter((r) => r.eps < ladderEps * 0.99 && r.cmp.ok);
    verdict = tighterOk.length
      ? `ladder fails grid — tighter candidates pass (${tighterOk.map((r) => `${fmtEps(r.eps)}/L${r.minLevel}`).join(', ')})`
      : 'ladder fails grid — no candidate passed (likely shared PT path, not ε)';
  }

  console.log(`  verdict: ${verdict}`);
  return { id, ok: !!(current && current.cmp.ok), verdict, rows };
}

function main() {
  const list = ONLY
    ? filterFixtures(FIXTURES, ONLY)
    : FIXTURES.filter((f) => !f.expectedBlack);

  if (!list.length) {
    console.error('No fixtures to sweep. Check --only= (id or band like l1)');
    process.exit(1);
  }

  console.log(
    `BLA ε sweep  fixtures=${list.map((f) => f.id).join(',')}  `
      + `eps=${EPS_LIST.map(fmtEps).join(',')}  grid=${GRID}`,
  );

  const results = [];
  for (const f of list) {
    results.push(sweepFixture(f));
  }

  const failed = results.filter((r) => !r.ok).length;
  console.log(failed ? `\n${failed}/${results.length} ladder rows failed grid` : `\nAll ladder rows ok on grid`);
  process.exit(failed ? 1 : 0);
}

main();
