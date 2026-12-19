/**
 * Capture fixture G-buffer `lognu` goldens via Playwright + WebGPU.
 *
 * Usage:
 *   npm run build                   # terminal 1
 *   npm run make-screenshots        # terminal 2
 *
 * Options:
 *   --base=https://localhost:8443
 *   --out=test/screenshots
 *   --only=l1-spine,l4-spine-interior   (exact ids)
 *   --only=l1                  (band shorthand → all L1 fixtures)
 *   --algo=BLA,PT          (default: render the raw fixture URL; fills JSON "algo"; leaves url unchanged)
 *   --timings               compare cpu/gpu averages to timings.json; do not write PNGs
 *   --skip-timings          write PNGs but leave timings.json unchanged
 *   --browser=chrome|safari (default: chrome; safari uses system Safari + safaridriver)
 *   --headed
 *   --timeout-ms=N          (override all fixture waits; else L1–L3 3m, L4+ 15m)
 */
import fs from 'fs';
import https from 'https';
import path from 'path';
import { createRequire } from 'module';
import { fileURLToPath } from 'url';
import { chromium } from 'playwright';
import { gbufferLognuToGray8, gray8ToPngBuffer, grayStats } from './packing.mjs';
import { startSafariDriver, openSafariSession } from './safariDriver.mjs';
import { arg, bandFromId, filterFixtures, onlyIds } from '../args.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, '../..');
const require = createRequire(import.meta.url);
const { appChunkFromSource, appChunkName, syncPreload } = require('../../scripts/sync-preload.js');

/** Format scale like the app URL serializer (3 significant fraction digits). */
function formatScale(v) {
  const s = String(v).trim();
  // Deep scales (e.g. 2.667e-1000) underflow Number() to 0 — keep the string.
  const expMatch = /^([+-]?\d*\.?\d+)e([+-]?\d+)$/i.exec(s);
  if (expMatch) {
    const exp = Number(expMatch[2]);
    if (Number.isFinite(exp) && exp <= -300) {
      const mant = Number(expMatch[1]);
      if (!Number.isFinite(mant)) return s;
      return `${mant.toFixed(3).replace(/\.?0+$/, '')}e${exp}`.replace(/e\+/i, 'e');
    }
  }
  const n = Number(v);
  if (!Number.isFinite(n) || n === 0 && /e-/i.test(s)) return s;
  const a = Math.abs(n);
  if (a !== 0 && (a < 1e-2 || a >= 1e4)) {
    return n.toExponential(3).replace(/e\+/i, 'e');
  }
  return String(+n.toFixed(3));
}

function hashFromFixture(f) {
  const raw = String(f?.url || '');
  const hashAt = raw.indexOf('#');
  if (hashAt >= 0 && raw.slice(hashAt + 1)) return raw.slice(hashAt + 1);
  const hash = new URLSearchParams();
  hash.set('x', String(f.x));
  hash.set('y', String(f.y));
  hash.set('scale', formatScale(f.scale));
  const phi = Number(f.phi);
  if (Number.isFinite(phi) && phi !== 0) hash.set('phi', formatScale(phi));
  if (f.iters != null) hash.set('iters', String(f.iters | 0));
  return hash.toString();
}

/** `?export=lognu` plus the raw fixture URL hash. `--algo` is the only capture-time pin. */
function captureUrl(base, f, algo) {
  const root = String(base || '').replace(/\/$/, '');
  const q = new URLSearchParams();
  q.set('export', 'lognu');
  q.set('_', String(Date.now()));
  let hash = hashFromFixture(f);
  if (algo) {
    const p = new URLSearchParams(hash);
    const up = String(algo).toUpperCase();
    p.set('algo', up === 'PT' ? 'pt' : (up === 'BLA' ? 'bla' : 'bqa'));
    hash = p.toString();
  }
  return `${root}/?${q.toString()}#${hash}`;
}

const BASE = arg('base', process.env.FIXTURE_BASE || 'https://localhost:8443');
const OUT_DIR = path.resolve(ROOT, arg('out', 'test/screenshots'));
const TIMINGS_PATH = path.join(ROOT, 'test/timings.json');
const FIXTURES_PATH = path.join(ROOT, 'test/fixtures.json');
const DEFAULT_OUT_DIR = path.resolve(ROOT, 'test/screenshots');
const ONLY = onlyIds(arg('only', '') || '');
const TIMINGS = !!arg('timings', false);
const SKIP_TIMINGS = !!arg('skip-timings', false);
const ALGOS_ARG = arg('algo', null);
const HEADED = Boolean(arg('headed', false));
const BROWSER_RAW = String(arg('browser', process.env.FIXTURE_BROWSER || 'chrome')).toLowerCase();
const BROWSER = BROWSER_RAW === 'safari' || BROWSER_RAW === 'webkit' ? 'safari' : 'chrome';
if (BROWSER_RAW !== 'chrome' && BROWSER !== 'safari') {
  console.error(`Invalid --browser=${BROWSER_RAW} (use chrome or safari)`);
  process.exit(1);
}
/** Safety caps — ready signal is footer `.hud` showing `PT: 12ms cpu + 34ms gpu` or `PT.h: …` (or `20.2s`). */
const TIMEOUT_OVERRIDE_MS = arg('timeout-ms', null);
const TIMEOUT_DEFAULT_MS = 180_000; // L1–L3
const TIMEOUT_DEEP_MS = 900_000;    // L4+ soft / high-iter (retries + Metal TDR recovery)

function timeoutForFixture(f) {
  if (TIMEOUT_OVERRIDE_MS != null) {
    return Math.max(1, Number(TIMEOUT_OVERRIDE_MS) || TIMEOUT_DEFAULT_MS);
  }
  if (f.timeoutMs != null) {
    return Math.max(1, Number(f.timeoutMs) || TIMEOUT_DEFAULT_MS);
  }
  const n = Number(/^L(\d+)$/i.exec(bandFromId(f))?.[1]);
  if (Number.isFinite(n) && n >= 4) return TIMEOUT_DEEP_MS;
  return TIMEOUT_DEFAULT_MS;
}

const ladder = JSON.parse(
  fs.readFileSync(path.join(ROOT, 'test/fixtures.json'), 'utf8'),
);
const allFixtures = Array.isArray(ladder) ? ladder : (ladder.fixtures || []);
const fixtures = filterFixtures(allFixtures, ONLY);

if (!fixtures.length) {
  console.error(
    `No fixtures to capture. Check --only=${(ONLY || []).join(',') || '…'} (id or band like l1)`,
  );
  process.exit(1);
}

const byId = new Map(allFixtures.map((f) => [f.id, f]));

fs.mkdirSync(OUT_DIR, { recursive: true });

function parseAlgos(raw) {
  return String(raw || '')
    .split(',')
    .map((s) => s.trim().toUpperCase())
    .filter((m) => m === 'BQA' || m === 'BLA' || m === 'PT');
}

function algosForFixture(f) {
  if (ALGOS_ARG) {
    const ms = parseAlgos(ALGOS_ARG);
    if (!ms.length) {
      console.error(`Invalid --algo=${ALGOS_ARG} (use BQA,BLA,PT)`);
      process.exit(1);
    }
    return ms;
  }
  return [null];
}

function isDeviceLostMessage(text) {
  return /\[Device\] is lost|GPU device lost|DeviceLost|device lost/i.test(String(text || ''));
}

function attachPageLogging(page, state = {}) {
  page.on('console', (msg) => {
    if (msg.type() !== 'error') return;
    const text = msg.text();
    // Dev livereload is HTTP-only; HTTPS pages log SSL noise that is not a capture failure.
    if (text.includes('ERR_SSL_PROTOCOL_ERROR') && text.includes('35729')) return;
    if (text === 'Failed to load resource: net::ERR_SSL_PROTOCOL_ERROR') return;
    if (isDeviceLostMessage(text)) state.deviceLost = text;
    console.error('  console:', text);
  });
  page.on('pageerror', (err) => {
    const msg = err && err.message ? err.message : String(err);
    if (isDeviceLostMessage(msg)) state.deviceLost = msg;
    console.error('  pageerror:', msg);
  });
}

async function launchChrome() {
  try {
    return await chromium.launch({
      channel: 'chrome',
      headless: !HEADED,
      ignoreDefaultArgs: ['--enable-automation'],
      args: [
        '--ignore-certificate-errors',
        '--enable-unsafe-webgpu',
        '--enable-features=Vulkan,UseSkiaRenderer',
      ],
    });
  } catch {
    return chromium.launch({
      headless: !HEADED,
      args: [
        '--ignore-certificate-errors',
        '--enable-unsafe-webgpu',
        '--enable-features=Vulkan,UseSkiaRenderer',
      ],
    });
  }
}

/** Playwright page → capture session. */
function chromeSession(page, state = {}) {
  return {
    async goto(url) {
      await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 120000 });
    },
    async captureStatus() {
      if (state.deviceLost) {
        return { lost: true, reason: state.deviceLost, ready: false, hud: '' };
      }
      return page.evaluate(() => {
        if (window.__gpuDeviceLost) {
          return {
            lost: true,
            reason: (window.__gpuDeviceLost && window.__gpuDeviceLost.reason) || 'GPU device lost',
            ready: false,
            hud: '',
          };
        }
        const hudEl = document.querySelector('footer.statusbar .hud');
        const hud = hudEl ? hudEl.textContent.trim() : '';
        // Desktop HUD is `BQA: 12ms cpu + 34ms gpu`, or with float suffix `PT.h:` / `BLA.i:`.
        const hudReady = /^(?:BQA|BLA|PT)(?:\.[hi])?:\s*\d+(?:\.\d+)?(?:ms|s)(?:\s+scout\s*\+\s*\d+(?:\.\d+)?(?:ms|s))?\s+cpu\s*\+\s*\d+(?:\.\d+)?(?:ms|s)\s+gpu$/.test(hud);
        const cap = window.__gbufferCapture;
        return {
          lost: false,
          ready: !!(hudReady && cap && cap.rgba && cap.width > 0 && cap.height > 0),
          hud,
        };
      });
    },
    async waitForCapture(timeoutMs) {
      const t0 = Date.now();
      while (Date.now() - t0 < timeoutMs) {
        const status = await this.captureStatus();
        if (status.lost) throw new Error(`GPU device lost: ${status.reason || 'GPU device lost'}`);
        if (status.ready) return;
        await new Promise((r) => setTimeout(r, 200));
      }
      throw new Error(`waitForCapture: Timeout ${timeoutMs}ms exceeded.`);
    },
    async readCapture() {
      const lost = await page.evaluate(() => window.__gpuDeviceLost || null);
      if (lost || state.deviceLost) {
        const reason =
          (lost && lost.reason) || state.deviceLost || 'GPU device lost';
        throw new Error(`GPU device lost: ${reason}`);
      }
      return page.evaluate(() => {
        const c = window.__gbufferCapture;
        if (!(c && c.rgba && c.width > 0 && c.height > 0)) {
          throw new Error('footer timing ready but window.__gbufferCapture missing');
        }
        return {
          rgba: Array.from(c.rgba),
          width: c.width,
          height: c.height,
          maxIters: c.maxIters,
          algo: c.algo,
          cpuMs: c.cpuMs,
          gpuMs: c.gpuMs,
          gpuTimerMs: c.gpuTimer,
          refMs: c.refMs | 0,
          blaMs: c.blaMs | 0,
          cacheHit: !!c.cacheHit,
        };
      });
    },
  };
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

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

/** One live line while the footer is still working. Ready/fail lines stay. */
async function waitWithProgress(session, id, algo, timeoutMs) {
  const t0 = Date.now();
  let lastAt = 0;
  let lastHud = null;
  while (Date.now() - t0 < timeoutMs) {
    let status;
    try {
      status = await session.captureStatus();
    } catch {
      status = { lost: false, ready: false, hud: 'loading' };
    }
    if (status.lost) {
      clearLive();
      throw new Error(`GPU device lost: ${status.reason || 'GPU device lost'}`);
    }
    if (status.ready) {
      clearLive();
      return;
    }
    const now = Date.now();
    const hud = status.hud || '…';
    const gap = process.stdout.isTTY ? 250 : 5000;
    const elapsed = now - t0;
    const hudChanged = hud !== lastHud;
    if (hudChanged || (now - lastAt >= gap && elapsed >= gap)) {
      lastAt = now;
      lastHud = hud;
      const line = `  ${id} [${algo}]  ${fmtDur(elapsed)}  ${hud}`;
      if (process.stdout.isTTY) live(line);
      else console.log(line);
    }
    await sleep(200);
  }
  clearLive();
  throw new Error(`waitForCapture: Timeout ${timeoutMs}ms exceeded.`);
}

async function captureOne(session, fixture, algo) {
  const id = fixture.id;
  const url = captureUrl(BASE, fixture, algo);
  console.log(`\n→ ${id}${algo ? ` [${algo}]` : ''}`);

  const t0 = Date.now();
  const timeoutMs = timeoutForFixture(fixture);
  await session.goto(url);
  await waitWithProgress(session, id, algo, timeoutMs);
  const raw = await session.readCapture();

  const rgba = new Float32Array(raw.rgba);
  const { gray, lognuMin, lognuMax, exterior } = gbufferLognuToGray8(rgba, raw.width, raw.height);
  const stats = grayStats(gray);
  const detected = String(raw.algo || algo || '').toUpperCase();
  if (detected !== 'BQA' && detected !== 'BLA' && detected !== 'PT') {
    throw new Error(`capture algo not detected (got ${raw.algo || algo || 'empty'})`);
  }
  const algoTag = detected;
  const filename = `${id}-${algoTag}.png`;
  const outPath = path.join(OUT_DIR, filename);

  const expectedBlack = Boolean(byId.get(id)?.expectedBlack);
  const lognuSpan =
    exterior > 0 && Number.isFinite(lognuMin) && Number.isFinite(lognuMax)
      ? lognuMax - lognuMin
      : 0;
  const flatUnique = stats.unique <= 1 && exterior > 0;
  const flatSpan = exterior > 0 && !(lognuSpan > 1e-12);
  const flat = flatUnique || flatSpan;
  const black = exterior === 0;
  const cpuMs = raw.cpuMs | 0;
  const gpuMs = raw.gpuMs | 0;
  const refMs = raw.refMs | 0;
  const blaMs = raw.blaMs | 0;
  const gpuTimerMs = Number.isFinite(Number(raw.gpuTimerMs))
    ? Math.round(Number(raw.gpuTimerMs) * 1000) / 1000
    : null;
  const timing = `${cpuMs}ms + ${gpuMs}ms`;
  const timerStr = gpuTimerMs == null ? 'gpuTimer n/a' : `gpuTimer ${gpuTimerMs}ms`;
  const breakdown = `ref ${refMs}ms bla ${blaMs}ms`;
  const wall = ((Date.now() - t0) / 1000).toFixed(1);
  const spanStr = exterior > 0 ? lognuSpan.toExponential(3) : 'n/a';
  const meta =
    `${raw.width}×${raw.height}  unique=${stats.unique} exterior=${exterior} ` +
    `lognu=[${Number(lognuMin).toExponential(3)},${Number(lognuMax).toExponential(3)}] ` +
    `span=${spanStr}  zeroFrac=${Number(stats.zeroFrac).toFixed(3)}  ` +
    `${timing}  ${timerStr}  (${breakdown})  (${wall}s wall)`;

  // Never overwrite goldens with an unexpected black dump (device-loss / soft-fail).
  if (black && !expectedBlack) {
    console.warn(`  skip write (unexpected black): ${filename}  ${meta}`);
    return {
      id,
      scale: fixture.scale,
      filename,
      width: raw.width,
      height: raw.height,
      maxIters: raw.maxIters,
      algo: algoTag,
      lognuMin,
      lognuMax,
      lognuSpan,
      exterior,
      stats,
      timing,
      outPath,
      flat,
      black,
      expectedBlack,
      cpuMs,
      gpuMs,
      gpuTimerMs,
      error: 'unexpected black screen (not written)',
    };
  }

  // Flat exterior (unique≤1 or lognu span≤1e-12) is not a useful golden — do not write.
  if (flat) {
    console.warn(`  skip write (flat exterior): ${filename}  ${meta}`);
    return {
      id,
      scale: fixture.scale,
      filename,
      width: raw.width,
      height: raw.height,
      maxIters: raw.maxIters,
      algo: algoTag,
      lognuMin,
      lognuMax,
      lognuSpan,
      exterior,
      stats,
      timing,
      outPath,
      flat: true,
      black,
      expectedBlack,
      cpuMs,
      gpuMs,
      gpuTimerMs,
      refMs,
      blaMs,
      error: flatSpan
        ? `flat lognu span=${spanStr} (≤1e-12)`
        : 'flat exterior (unique≤1)',
    };
  }

  if (TIMINGS) {
    console.log(`  timing ${filename}  ${meta}`);
  } else {
    fs.writeFileSync(outPath, gray8ToPngBuffer(gray, raw.width, raw.height));
    console.log(`  wrote ${path.relative(ROOT, outPath)}  ${meta}`);
  }

  if (black && expectedBlack) {
    console.log('  note: expected all-interior soft-step marker');
  }

  return {
    id,
    scale: fixture.scale,
    filename,
    width: raw.width,
    height: raw.height,
    maxIters: raw.maxIters,
    algo: algoTag,
    lognuMin,
    lognuMax,
    lognuSpan,
    exterior,
    stats,
    timing,
    outPath,
    flat: false,
    black,
    expectedBlack,
    cpuMs,
    gpuMs,
    gpuTimerMs,
    refMs,
    blaMs,
  };
}

/** Fixture-list order, then any leftover ids. */
function sortTimings(timings) {
  const order = new Map(allFixtures.map((f, i) => [f.id, i]));
  const sorted = {};
  const ids = Object.keys(timings).sort((a, b) => {
    const ia = order.has(a) ? order.get(a) : Number.POSITIVE_INFINITY;
    const ib = order.has(b) ? order.get(b) : Number.POSITIVE_INFINITY;
    if (ia !== ib) return ia - ib;
    return a < b ? -1 : a > b ? 1 : 0;
  });
  for (const id of ids) sorted[id] = timings[id];
  return sorted;
}

function loadTimings() {
  if (!fs.existsSync(TIMINGS_PATH)) return {};
  try {
    const data = JSON.parse(fs.readFileSync(TIMINGS_PATH, 'utf8'));
    return data && typeof data === 'object' ? data : {};
  } catch {
    return {};
  }
}

/** Fixture scale as stored (number, or string when it underflows). */
function timingScale(id, fallback) {
  const f = byId.get(id);
  if (f && f.scale != null) return f.scale;
  return fallback;
}

function mean(xs) {
  if (!xs.length) return null;
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

function pctChange(oldV, newV) {
  if (!(oldV > 0) || !Number.isFinite(newV)) return null;
  return ((newV - oldV) / oldV) * 100;
}

function fmtPct(p) {
  if (p == null || !Number.isFinite(p)) return 'n/a';
  const sign = p > 0 ? '+' : '';
  return `${sign}${p.toFixed(1)}%`;
}

function fmtDeltaMs(d) {
  if (d == null || !Number.isFinite(d)) return 'n/a';
  const sign = d > 0 ? '+' : '';
  const abs = Math.abs(d);
  const digits = abs !== 0 && abs < 20 ? 3 : 0;
  return `${sign}${d.toFixed(digits)}ms`;
}

/** Mean of per-screenshot (new − old) and of per-screenshot percent change. */
function avgIncrease(pairs) {
  const deltas = [];
  const pcts = [];
  for (const p of pairs) {
    if (!Number.isFinite(p.old) || !Number.isFinite(p.neu)) continue;
    deltas.push(p.neu - p.old);
    const pc = pctChange(p.old, p.neu);
    if (pc != null) pcts.push(pc);
  }
  return { n: deltas.length, delta: mean(deltas), pct: mean(pcts) };
}

function printIncrease(label, pairs) {
  const inc = avgIncrease(pairs);
  if (!inc.n) {
    console.log(`  average increase ${label}  no paired samples`);
    return;
  }
  console.log(
    `  average increase ${label}  n=${inc.n}  ${fmtDeltaMs(inc.delta)} (${fmtPct(inc.pct)})`,
  );
}

/**
 * Compare this capture to timings.json. Paired samples only.
 * Increases are the mean of per-screenshot deltas across every algo.
 */
function reportTimingDelta(results) {
  const prev = loadTimings();
  const cpuPairs = [];
  const gpuPairs = [];
  const timerPairs = [];
  console.log(`\nTimings vs ${path.relative(ROOT, TIMINGS_PATH)} (screenshots unchanged)`);
  for (const r of results) {
    const up = String(r.algo || '').toUpperCase();
    const algo = up === 'PT' ? 'PT' : (up === 'BQA' ? 'BQA' : 'BLA');
    if (r.cpuMs == null || r.gpuMs == null) {
      console.log(`  skip ${r.id} [${r.algo || algo}]  ${r.error || 'no timing'}`);
      continue;
    }
    const old = (prev[r.id] && prev[r.id][algo]) || (algo === 'BQA' && prev[r.id] && prev[r.id].BLA);
    const note = r.flat ? ' flat' : (r.error ? ` ${r.error}` : '');
    if (!old || !(old.gpu > 0)) {
      console.log(`  ${r.id} [${algo}]  cpu ${r.cpuMs}ms  gpu ${r.gpuMs}ms  (no baseline)${note}`);
      continue;
    }
    const cpuP = pctChange(old.cpu, r.cpuMs);
    const gpuP = pctChange(old.gpu, r.gpuMs);
    const newTimer = Number.isFinite(r.gpuTimerMs) ? r.gpuTimerMs : null;
    const oldTimer = Number.isFinite(Number(old.gpuTimer)) ? Number(old.gpuTimer) : null;
    let timerStr = 'gpuTimer n/a';
    if (oldTimer != null && newTimer != null) {
      timerPairs.push({ old: oldTimer, neu: newTimer });
      timerStr = `gpuTimer ${oldTimer}→${newTimer}ms (${fmtPct(pctChange(oldTimer, newTimer))})`;
    } else if (newTimer != null) {
      timerStr = `gpuTimer ${newTimer}ms (no baseline)`;
    }
    console.log(
      `  ${r.id} [${algo}]  cpu ${old.cpu}→${r.cpuMs}ms (${fmtPct(cpuP)})  gpu ${old.gpu}→${r.gpuMs}ms (${fmtPct(gpuP)})  ${timerStr}${note}`,
    );
    cpuPairs.push({ old: Number(old.cpu) || 0, neu: r.cpuMs });
    gpuPairs.push({ old: Number(old.gpu) || 0, neu: r.gpuMs });
  }
  console.log('');
  printIncrease('cpu', cpuPairs);
  printIncrease('gpu', gpuPairs);
  printIncrease('gpuTimer', timerPairs);
}

/** Merge captures into timings.json (includes failed flats for diagnosis). */
function writeTimings(results) {
  const timings = loadTimings();
  for (const r of results) {
    const { scale: _oldScale, ...rest } = timings[r.id] || {};
    const scale = timingScale(r.id, r.scale);
    const next = scale != null ? { scale, ...rest } : { ...rest };
    const entry = {
      cpu: r.cpuMs | 0,
      gpu: r.gpuMs | 0,
      // Wall-clock of every progressive pass is `gpu`. `gpuTimer` is the
      // timestamp-query duration of the last (stride-1) pass; null when off.
      gpuTimer: Number.isFinite(r.gpuTimerMs)
        ? Math.round(r.gpuTimerMs * 1000) / 1000
        : null,
      ref: r.refMs | 0,
      bla: r.blaMs | 0,
      lognuMin: r.lognuMin,
      lognuMax: r.lognuMax,
      lognuSpan: r.lognuSpan,
      unique: r.stats?.unique,
      exterior: r.exterior,
    };
    if (r.error) entry.error = r.error;
    if (r.flat) entry.flat = true;
    next[r.algo] = entry;
    timings[r.id] = next;
  }
  for (const f of allFixtures) {
    const cur = timings[f.id];
    if (!cur || f.scale == null || cur.scale === f.scale) continue;
    const { scale: _old, ...rest } = cur;
    timings[f.id] = { scale: f.scale, ...rest };
  }
  const sorted = sortTimings(timings);
  fs.writeFileSync(TIMINGS_PATH, JSON.stringify(sorted, null, 2) + '\n');
  console.log(`  timings: ${path.relative(ROOT, TIMINGS_PATH)}`);
}

/** Fill JSON "algo" from the live render of each raw fixture URL. Leave `url` unchanged. */
function writeFixtureAlgos(results) {
  if (TIMINGS || ALGOS_ARG) return;
  if (OUT_DIR !== DEFAULT_OUT_DIR) return;
  const detected = new Map();
  for (const r of results) {
    if (r.error || r.flat) continue;
    const algo = String(r.algo || '').toUpperCase();
    if (algo !== 'BQA' && algo !== 'BLA' && algo !== 'PT') continue;
    detected.set(r.id, algo);
  }
  if (!detected.size) return;

  const ladderNow = JSON.parse(fs.readFileSync(FIXTURES_PATH, 'utf8'));
  const list = Array.isArray(ladderNow) ? ladderNow : ladderNow.fixtures;
  if (!Array.isArray(list)) return;
  let changed = 0;
  const nextList = list.map((f) => {
    const algo = detected.get(f.id);
    if (!algo) return f;
    if (f.algo === algo) return f;
    changed += 1;
    const ordered = { id: f.id, name: f.name, url: f.url, algo };
    for (const [k, v] of Object.entries(f)) {
      if (k === 'id' || k === 'name' || k === 'url' || k === 'algo') continue;
      ordered[k] = v;
    }
    return ordered;
  });
  if (!changed) return;
  const out = Array.isArray(ladderNow) ? nextList : { ...ladderNow, fixtures: nextList };
  fs.writeFileSync(FIXTURES_PATH, JSON.stringify(out, null, 2) + '\n');
  console.log(`  fixtures algo: ${changed} updated in ${path.relative(ROOT, FIXTURES_PATH)}`);
}

async function runChrome(jobs) {
  const results = [];
  let index = 0;
  let recoveries = 0;
  const maxRecoveries = 2;

  while (index < jobs.length) {
    const browser = await launchChrome();
    const context = await browser.newContext({
      ignoreHTTPSErrors: true,
      viewport: { width: 960, height: 720 },
    });
    const page = await context.newPage();
    const state = {};
    attachPageLogging(page, state);
    const session = chromeSession(page, state);
    let restart = false;

    try {
      const gpuOk = await page.evaluate(() => !!navigator.gpu).catch(() => false);
      if (!gpuOk) {
        await page.goto(BASE + '/', { waitUntil: 'domcontentloaded', timeout: 60000 }).catch(() => {});
      }
      const gpu = await page.evaluate(() => !!navigator.gpu);
      if (!gpu) {
        console.error('navigator.gpu is missing — install Chrome and use a GPU-capable session.');
        process.exit(1);
      }

      while (index < jobs.length) {
        const job = jobs[index];
        const fixture = byId.get(job.id);
        state.deviceLost = null;
        try {
          results.push(await captureOne(session, fixture, job.algo));
          index++;
        } catch (err) {
          const msg = String(err.message || err);
          console.error(`  FAIL ${job.id}[${job.algo}]:`, msg);
          if ((isDeviceLostMessage(msg) || state.deviceLost) && recoveries < maxRecoveries) {
            recoveries++;
            console.error(
              `  GPU device lost — relaunching browser (retry ${recoveries}/${maxRecoveries})…`,
            );
            restart = true;
            break;
          }
          results.push({ id: job.id, algo: job.algo, error: msg });
          index++;
          if (isDeviceLostMessage(msg) || state.deviceLost) {
            console.error('  aborting: GPU device lost — no retries left');
            index = jobs.length;
            break;
          }
        }
      }
    } finally {
      await context.close().catch(() => {});
      await browser.close().catch(() => {});
    }

    if (!restart) break;
  }

  return results;
}

async function runSafari(jobs) {
  let driver;
  try {
    driver = await startSafariDriver();
  } catch (err) {
    console.error(String(err.message || err));
    console.error('Safari setup: `safaridriver --enable`, then Develop → Allow Remote Automation.');
    process.exit(1);
  }

  const results = [];
  let session;
  try {
    try {
      session = await openSafariSession(driver);
    } catch (err) {
      const msg = String(err.message || err);
      console.error(msg);
      if (/Allow remote automation/i.test(msg)) {
        console.error('Enable: Safari → Settings → Advanced → show features for web developers,');
        console.error('then Develop → Allow Remote Automation (or run `safaridriver --enable`).');
      }
      process.exit(1);
    }

    await session.goto(BASE + '/');
    const gpu = await session.evaluate(() => !!navigator.gpu);
    if (!gpu) {
      console.error('navigator.gpu is missing in Safari — need Safari 26+ with WebGPU on this Mac.');
      process.exit(1);
    }

    for (const job of jobs) {
      const fixture = byId.get(job.id);
      try {
        results.push(await captureOne(session, fixture, job.algo));
      } catch (err) {
        const msg = String(err.message || err);
        console.error(`  FAIL ${job.id}[${job.algo}]:`, msg);
        results.push({ id: job.id, algo: job.algo, error: msg });
        if (isDeviceLostMessage(msg)) {
          console.error('  aborting: GPU device lost — closing Safari session (no black dump)');
          break;
        }
      }
    }
  } finally {
    if (session) await session.close().catch(() => {});
    if (driver) await driver.stop().catch(() => {});
  }
  return results;
}

function fetchText(url) {
  return new Promise((resolve, reject) => {
    const req = https.get(url, { rejectUnauthorized: false }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => {
        resolve({ status: res.statusCode || 0, body: Buffer.concat(chunks).toString('utf8') });
      });
    });
    req.on('error', reject);
  });
}

/** Refuse to capture unless the server is serving this checkout's bundle.js chunk. */
async function assertServedBuild() {
  const buildDir = path.join(ROOT, 'public/build');
  const indexPath = path.join(ROOT, 'public/index.html');
  let local;
  try {
    local = syncPreload(indexPath, buildDir);
  } catch (err) {
    console.error(String(err.message || err));
    process.exit(1);
  }
  const root = String(BASE || '').replace(/\/$/, '');
  let served;
  try {
    served = await fetchText(`${root}/build/bundle.js`);
  } catch (err) {
    console.error(`Cannot reach ${root}/build/bundle.js (${err.message}). Start the dev server in this checkout.`);
    process.exit(1);
  }
  if (served.status !== 200) {
    console.error(`Server ${root}/build/bundle.js returned HTTP ${served.status}.`);
    process.exit(1);
  }
  const servedChunk = appChunkFromSource(served.body);
  if (servedChunk !== local || servedChunk !== appChunkName(buildDir)) {
    console.error(
      `Server is running ${servedChunk || 'an unknown chunk'}; this checkout built ${local}.`,
    );
    process.exit(1);
  }
  console.log(`Build: ${local}`);
}

async function main() {
  await assertServedBuild();

  const jobs = [];
  for (const f of fixtures) {
    for (const algo of algosForFixture(f)) {
      jobs.push({ id: f.id, algo });
    }
  }

  console.log(`Capturing ${jobs.length} dump(s) from ${BASE} (${fixtures.length} fixture(s))`);
  console.log(`Browser: ${BROWSER}`);
  if (TIMINGS) console.log('Timings only — screenshots and timings.json unchanged');
  else console.log(`Output: ${OUT_DIR}`);

  const results = BROWSER === 'safari' ? await runSafari(jobs) : await runChrome(jobs);

  if (TIMINGS) reportTimingDelta(results);
  else if (!SKIP_TIMINGS) writeTimings(results);
  if (!TIMINGS) writeFixtureAlgos(results);

  const failed = results.filter((r) => r.error && !r.flat);
  const flat = results.filter((r) => r.flat);
  const blackUnexpected = results.filter((r) => !r.error && r.black && !r.expectedBlack);
  const blackExpected = results.filter((r) => !r.error && r.black && r.expectedBlack);

  console.log('\nDone.');
  console.log(`  ok: ${results.length - failed.length}/${results.length}`);
  if (flat.length) {
    console.log(`  flat: ${flat.map((r) => `${r.id}/${r.algo}`).join(', ')}`);
  }
  if (blackExpected.length) {
    console.log(`  black (expected): ${blackExpected.map((r) => `${r.id}/${r.algo}`).join(', ')}`);
  }
  if (blackUnexpected.length) {
    console.log(
      `  black (unexpected): ${blackUnexpected.map((r) => `${r.id}/${r.algo}`).join(', ')}`,
    );
  }
  if (failed.length) {
    console.log(`  failed: ${failed.map((r) => `${r.id}/${r.algo}`).join(', ')}`);
  }

  // Timing mode reports the delta; a flat frame still has a measured time.
  // Screenshot mode: flat dumps and hard failures are bad goldens.
  // Always exit explicitly — Safari's safaridriver child can keep the event loop alive.
  const hard = results.filter((r) => r.cpuMs == null || r.gpuMs == null);
  if (TIMINGS) process.exit(hard.length ? 1 : 0);
  process.exit(failed.length || flat.length || blackUnexpected.length ? 1 : 0);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
