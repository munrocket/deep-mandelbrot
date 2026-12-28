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
 *   --algo=all             capture every algo (BQA, BLA, PT) per fixture
 *   --algo=BQA,PT          capture only those (default: render the raw fixture URL; fills JSON "algo"; leaves url unchanged)
 *   --timings               compare cpu/gpu averages to timings.json; do not write PNGs
 *   --dump=path             write this capture's cpu/gpu/gpuTimestamp JSON (timings mode)
 *   --skip-timings          write PNGs but leave timings.json unchanged
 *   --browser=chrome|safari (default: chrome; safari uses system Safari + safaridriver)
 *   --headed
 *   --timeout-ms=N          (override all fixture waits; else L1–L3 3m, L4+ 15m)
 *
 * Chrome capture uses --enable-webgpu-developer-features (GPU timestamps) and
 * cross-origin isolation (5µs performance.now()).
 */
import { execFileSync } from 'child_process';
import fs from 'fs';
import https from 'https';
import os from 'os';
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
const DUMP_PATH = arg('dump', null);
const SKIP_TIMINGS = !!arg('skip-timings', false);
const ALGOS_ARG = arg('algo', null);
const HEADED = Boolean(arg('headed', false));
const BROWSER_RAW = String(arg('browser', process.env.FIXTURE_BROWSER || 'chrome')).toLowerCase();
const BROWSER = BROWSER_RAW === 'safari' || BROWSER_RAW === 'webkit' ? 'safari' : 'chrome';
if (BROWSER_RAW !== 'chrome' && BROWSER !== 'safari') {
  console.error(`Invalid --browser=${BROWSER_RAW} (use chrome or safari)`);
  process.exit(1);
}
/** Safety caps — ready signal is footer `.hud` showing `PT: 12ms cpu + 34ms gpu` or `PTe: …` (or `20.2s`). */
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

/** Capture order: quadratic first (cheapest at depth), then linear, then pure PT. */
const ALGO_ORDER = ['BQA', 'BLA', 'PT'];

function parseAlgos(raw) {
  return String(raw || '')
    .split(',')
    .map((s) => s.trim().toUpperCase())
    .filter((m) => ALGO_ORDER.includes(m));
}

/**
 * Which algos to capture per fixture.
 *   --algo=all        every algo the fixture can meaningfully render
 *   --algo=BQA,PT     exactly those (deduped, canonical order)
 *   (default)         one capture of the raw fixture URL → JSON "algo"
 *
 * `null` means "let the app's auto dispatcher decide".
 */
function algosForFixture(f) {
  if (!ALGOS_ARG) return [null];

  if (String(ALGOS_ARG).toLowerCase() === 'all') return everyAlgoFor(f);

  const ms = parseAlgos(ALGOS_ARG);
  if (!ms.length) {
    console.error(`Invalid --algo=${ALGOS_ARG} (use all, or any of ${ALGO_ORDER.join(',')})`);
    process.exit(1);
  }
  return ALGO_ORDER.filter((a) => ms.includes(a));
}

/**
 * Algos worth capturing for one fixture.
 *
 * Extended-scale views (σ below EXTENDED_SCALE_THRESHOLD ≈ 5e-18) run f32e
 * shaders; BQA keeps a valid Q there but the quadratic term drops out once
 * s < 2^-126, so BQA ≡ BLA. That is still a faithful capture of what the app
 * shows, so all three stay available. Only all-interior markers collapse to a
 * single frame, since every algo renders the same black screen.
 */
function everyAlgoFor(f) {
  if (f.expectedBlack) {
    const pinned = String(f.algo || '').toUpperCase();
    return ALGO_ORDER.includes(pinned) ? [pinned] : ['PT'];
  }
  return ALGO_ORDER.slice();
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
    if (/Invalid ShaderModule|GPUPipelineError/i.test(text)) state.shaderError = text;
    console.error('  console:', text);
  });
  page.on('pageerror', (err) => {
    const msg = err && err.message ? err.message : String(err);
    if (isDeviceLostMessage(msg)) state.deviceLost = msg;
    console.error('  pageerror:', msg);
  });
}

/** Capture/timing Chrome: WebGPU + developer features (unquantized timestamp queries). */
const CHROME_ARGS = [
  '--ignore-certificate-errors',
  '--enable-unsafe-webgpu',
  '--enable-webgpu-developer-features',
  '--enable-features=Vulkan,UseSkiaRenderer',
];

/**
 * Chrome clamps performance.now() to 100µs unless the document is cross-origin
 * isolated. Capture injects COOP/COEP so JS cpu/gpu timers keep 5µs resolution.
 */
async function enablePreciseJsTimers(context) {
  await context.route('**/*', async (route) => {
    try {
      const response = await route.fetch();
      const headers = { ...response.headers() };
      delete headers['content-encoding'];
      delete headers['content-length'];
      headers['cross-origin-opener-policy'] = 'same-origin';
      headers['cross-origin-embedder-policy'] = 'credentialless';
      await route.fulfill({ response, headers });
    } catch {
      await route.continue().catch(() => {});
    }
  });
}

/**
 * When x86_64 Node runs under Rosetta 2 on Apple Silicon, Playwright's default
 * `channel: 'chrome'` inherits the x86_64 slice of universal Google Chrome,
 * triggering a ~150x Rosetta 2 V8 JIT slowdown in freshly spawned Web Workers.
 * Launch Chrome's native arm64 slice via a tiny `arch -arm64` wrapper instead.
 */
function nativeArm64ChromeWrapper() {
  if (process.platform !== 'darwin' || process.arch !== 'x64') return null;
  const chromeBin = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
  if (!fs.existsSync(chromeBin)) return null;
  try {
    const translated = execFileSync('sysctl', ['-n', 'sysctl.proc_translated'], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
    if (translated !== '1') return null;
    const wrapper = path.join(os.tmpdir(), 'deep-mandelbrot-chrome-arm64.sh');
    const script = `#!/bin/sh\nexec arch -arm64 "${chromeBin}" "$@"\n`;
    if (!fs.existsSync(wrapper) || fs.readFileSync(wrapper, 'utf8') !== script) {
      fs.writeFileSync(wrapper, script, { mode: 0o755 });
    }
    return wrapper;
  } catch {
    return null;
  }
}

async function launchChrome() {
  const arm64Wrapper = nativeArm64ChromeWrapper();
  if (arm64Wrapper) {
    try {
      return await chromium.launch({
        executablePath: arm64Wrapper,
        headless: !HEADED,
        ignoreDefaultArgs: ['--enable-automation'],
        args: CHROME_ARGS,
      });
    } catch {
      // Fall through to standard channel launch.
    }
  }
  try {
    return await chromium.launch({
      channel: 'chrome',
      headless: !HEADED,
      ignoreDefaultArgs: ['--enable-automation'],
      args: CHROME_ARGS,
    });
  } catch {
    return chromium.launch({
      headless: !HEADED,
      args: CHROME_ARGS,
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
        // Desktop HUD is `BQA: 12ms cpu + 34ms gpu`, or with float suffix `PTe:` / `BLAe:`.
        const hudReady = /^(?:BQA|BLA|PT)e?:\s*\d+(?:\.\d+)?(?:ms|s)(?:\s+scout\s*\+\s*\d+(?:\.\d+)?(?:ms|s))?\s+cpu\s*\+\s*\d+(?:\.\d+)?(?:ms|s)\s+gpu$/.test(hud);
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
        if (state.shaderError) throw new Error(state.shaderError);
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
          gpuTimestampMs: c.gpuTimestamp,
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
  const gpuTimestampMs = Number.isFinite(Number(raw.gpuTimestampMs))
    ? Math.round(Number(raw.gpuTimestampMs) * 1000) / 1000
    : null;
  const timing = `${cpuMs}ms + ${gpuMs}ms`;
  const timerStr = gpuTimestampMs == null ? 'gpuTimestamp n/a' : `gpuTimestamp ${gpuTimestampMs}ms`;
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
      gpuTimestampMs,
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
      gpuTimestampMs,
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
    gpuTimestampMs,
    refMs,
    blaMs,
  };
}

/** Fixture-list order, then any leftover ids (keeping _meta first). */
function sortTimings(timings) {
  const order = new Map(allFixtures.map((f, i) => [f.id, i]));
  const sorted = {};
  if (timings._meta) sorted._meta = timings._meta;
  const ids = Object.keys(timings)
    .filter((id) => id !== '_meta')
    .sort((a, b) => {
      const ia = order.has(a) ? order.get(a) : Number.POSITIVE_INFINITY;
      const ib = order.has(b) ? order.get(b) : Number.POSITIVE_INFINITY;
      if (ia !== ib) return ia - ib;
      return a < b ? -1 : a > b ? 1 : 0;
    });
  for (const id of ids) sorted[id] = timings[id];
  return sorted;
}

function gitMeta() {
  let commit = null;
  try {
    commit = execFileSync('git', ['rev-parse', '--short', 'HEAD'], {
      cwd: ROOT,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim() || null;
  } catch {
    commit = null;
  }

  let uncommittedFiles = null;
  try {
    const out = execFileSync('git', ['status', '--porcelain', '-uall'], {
      cwd: ROOT,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    });
    const timingsRel = path.relative(ROOT, TIMINGS_PATH).split(path.sep).join('/');
    const files = out
      .split(/\r?\n/)
      .filter(Boolean)
      .map((line) => {
        const p = line.slice(3).trim().replace(/^"(.*)"$/, '$1');
        const arrow = p.indexOf(' -> ');
        return arrow >= 0 ? p.slice(arrow + 4).replace(/^"(.*)"$/, '$1') : p;
      })
      .filter((p) => p !== timingsRel);
    uncommittedFiles = files.length;
  } catch {
    uncommittedFiles = null;
  }

  return { commit, uncommittedFiles };
}

function formatMetaNote(meta) {
  if (!meta) return '';
  const parts = [];
  if (meta.commit) parts.push(`commit ${meta.commit}`);
  if (meta.uncommittedFiles != null) {
    parts.push(`${meta.uncommittedFiles} uncommitted file${meta.uncommittedFiles === 1 ? '' : 's'}`);
  }
  return parts.length ? ` (${parts.join(', ')})` : '';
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

/**
 * Mean of per-screenshot (new − old) and of per-screenshot percent change.
 *
 * The two means answer different questions — a win is capped at −100% while a
 * regression is unbounded, so a single huge speedup can leave the percent mean
 * positive even when the ms mean is negative. To keep the printed summary
 * readable, the percent is given the sign of the ms delta: decreased → −P%,
 * increased → +P%.
 */
function avgIncrease(pairs) {
  const deltas = [];
  const pcts = [];
  for (const p of pairs) {
    if (!Number.isFinite(p.old) || !Number.isFinite(p.neu)) continue;
    deltas.push(p.neu - p.old);
    const pc = pctChange(p.old, p.neu);
    if (pc != null) pcts.push(pc);
  }
  const delta = mean(deltas);
  const rawPct = mean(pcts);
  let pct = rawPct;
  if (delta != null && rawPct != null && delta !== 0) {
    pct = Math.abs(rawPct) * Math.sign(delta);
  }
  return { n: deltas.length, delta, pct };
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

function timingAlgo(r) {
  const up = String(r.algo || '').toUpperCase();
  return ALGO_ORDER.includes(up) ? up : 'PT';
}

function baselineTiming(prev, id, algo) {
  return (prev[id] && prev[id][algo]) || (algo === 'BQA' && prev[id] && prev[id].BLA) || null;
}

/** Pair this capture with timings.json. Increases are per-screenshot deltas. */
function collectTimingPairs(results, prev = loadTimings()) {
  const cpuPairs = [];
  const gpuPairs = [];
  const timerPairs = [];
  for (const r of results) {
    if (r.cpuMs == null || r.gpuMs == null) continue;
    const algo = timingAlgo(r);
    const old = baselineTiming(prev, r.id, algo);
    if (!old || !(old.gpu > 0)) continue;
    cpuPairs.push({ old: Number(old.cpu) || 0, neu: r.cpuMs });
    gpuPairs.push({ old: Number(old.gpu) || 0, neu: r.gpuMs });
    const newTimer = Number.isFinite(r.gpuTimestampMs) ? r.gpuTimestampMs : null;
    const oldTimer = Number.isFinite(Number(old.gpuTimestamp)) ? Number(old.gpuTimestamp) : null;
    if (oldTimer != null && newTimer != null) {
      timerPairs.push({ old: oldTimer, neu: newTimer });
    }
  }
  return { cpuPairs, gpuPairs, timerPairs };
}

function printAverageIncreases(results, prev = loadTimings()) {
  const { cpuPairs, gpuPairs, timerPairs } = collectTimingPairs(results, prev);
  printIncrease('cpu', cpuPairs);
  printIncrease('gpu', gpuPairs);
  printIncrease('gpuTimestamp', timerPairs);
}

/**
 * Compare this capture to timings.json. Paired samples only.
 * Increases are the mean of per-screenshot deltas across every algo.
 */
function reportTimingDelta(results) {
  const prev = loadTimings();
  console.log(`\nTimings vs ${path.relative(ROOT, TIMINGS_PATH)} (screenshots unchanged)`);
  for (const r of results) {
    const algo = timingAlgo(r);
    if (r.cpuMs == null || r.gpuMs == null) {
      console.log(`  skip ${r.id} [${r.algo || algo}]  ${r.error || 'no timing'}`);
      continue;
    }
    const old = baselineTiming(prev, r.id, algo);
    const note = r.flat ? ' flat' : (r.error ? ` ${r.error}` : '');
    if (!old || !(old.gpu > 0)) {
      console.log(`  ${r.id} [${algo}]  cpu ${r.cpuMs}ms  gpu ${r.gpuMs}ms  (no baseline)${note}`);
      continue;
    }
    const cpuP = pctChange(old.cpu, r.cpuMs);
    const gpuP = pctChange(old.gpu, r.gpuMs);
    const newTimer = Number.isFinite(r.gpuTimestampMs) ? r.gpuTimestampMs : null;
    const oldTimer = Number.isFinite(Number(old.gpuTimestamp)) ? Number(old.gpuTimestamp) : null;
    let timerStr = 'gpuTimestamp n/a';
    if (oldTimer != null && newTimer != null) {
      timerStr = `gpuTimestamp ${oldTimer}→${newTimer}ms (${fmtPct(pctChange(oldTimer, newTimer))})`;
    } else if (newTimer != null) {
      timerStr = `gpuTimestamp ${newTimer}ms (no baseline)`;
    }
    console.log(
      `  ${r.id} [${algo}]  cpu ${old.cpu}→${r.cpuMs}ms (${fmtPct(cpuP)})  gpu ${old.gpu}→${r.gpuMs}ms (${fmtPct(gpuP)})  ${timerStr}${note}`,
    );
  }
  console.log('');
  printAverageIncreases(results, prev);
}

/** Write one capture's cpu/gpu/gpuTimestamp rows without touching timings.json. */
function writeTimingDump(results, dumpPath) {
  const meta = gitMeta();
  const out = { _meta: meta };
  for (const r of results) {
    const algo = String(r.algo || '').toUpperCase() || 'AUTO';
    const row = {
      cpu: r.cpuMs | 0,
      gpu: r.gpuMs | 0,
      gpuTimestamp: Number.isFinite(r.gpuTimestampMs)
        ? Math.round(r.gpuTimestampMs * 1000) / 1000
        : null,
      error: r.error || null,
      flat: !!r.flat,
    };
    if (!out[r.id]) out[r.id] = { scale: r.scale };
    out[r.id][algo] = row;
  }
  const abs = path.resolve(ROOT, dumpPath);
  fs.writeFileSync(abs, JSON.stringify(out, null, 2) + '\n');
  console.log(`  dump: ${path.relative(ROOT, abs)}${formatMetaNote(meta)}`);
}

/** Merge captures into timings.json (includes failed flats for diagnosis). */
function writeTimings(results) {
  const timings = loadTimings();
  const meta = gitMeta();
  timings._meta = meta;
  for (const r of results) {
    const { scale: _oldScale, ...rest } = timings[r.id] || {};
    const scale = timingScale(r.id, r.scale);
    const next = scale != null ? { scale, ...rest } : { ...rest };
    const entry = {
      cpu: r.cpuMs | 0,
      gpu: r.gpuMs | 0,
      // Wall-clock of every progressive pass is `gpu`. `gpuTimestamp` is the
      // timestamp-query duration of the last (stride-1) pass; null when off.
      gpuTimestamp: Number.isFinite(r.gpuTimestampMs)
        ? Math.round(r.gpuTimestampMs * 1000) / 1000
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
  console.log(`  timings: ${path.relative(ROOT, TIMINGS_PATH)}${formatMetaNote(meta)}`);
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
    await enablePreciseJsTimers(context);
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
  const prevTimings = TIMINGS || SKIP_TIMINGS ? null : loadTimings();

  if (TIMINGS) reportTimingDelta(results);
  else if (!SKIP_TIMINGS) writeTimings(results);
  if (DUMP_PATH) writeTimingDump(results, DUMP_PATH);
  if (!TIMINGS) writeFixtureAlgos(results);

  const failed = results.filter((r) => r.error && !r.flat);
  const flat = results.filter((r) => r.flat);
  const blackUnexpected = results.filter((r) => !r.error && r.black && !r.expectedBlack);
  const blackExpected = results.filter((r) => !r.error && r.black && r.expectedBlack);

  console.log('\nDone.');
  console.log(`  ok: ${results.length - failed.length}/${results.length}`);
  if (!TIMINGS) printAverageIncreases(results, prevTimings || loadTimings());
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
