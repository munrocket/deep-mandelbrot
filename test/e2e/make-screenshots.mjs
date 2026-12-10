/**
 * Capture fixture G-buffer `lognu` goldens via Playwright + WebGPU.
 *
 * Usage:
 *   npm run build                   # terminal 1
 *   npm run make-screenshots        # terminal 2
 *
 * Options:
 *   --base=https://localhost:8443
 *   --out=test/e2e/screenshots
 *   --only=l1-spine,l4-spine
 *   --modes=BLA,PT          (default: both for normal fixtures; BLA-only if expectedBlack)
 *   --browser=chrome|safari (default: chrome; safari uses system Safari + safaridriver)
 *   --headed
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { chromium } from 'playwright';
import { gbufferLognuToGray8, gray8ToPngBuffer, grayStats } from './packing.mjs';
import { startSafariDriver, openSafariSession } from './safariDriver.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, '../..');

function arg(name, fallback = null) {
  const pref = `--${name}=`;
  const hit = process.argv.find((a) => a.startsWith(pref));
  if (hit) return hit.slice(pref.length);
  if (process.argv.includes(`--${name}`)) return true;
  return fallback;
}

/** Format scale like the app URL serializer (3 significant fraction digits). */
function formatScale(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  const a = Math.abs(n);
  if (a !== 0 && (a < 1e-2 || a >= 1e4)) {
    return n.toExponential(3).replace(/e\+/i, 'e');
  }
  return String(+n.toFixed(3));
}

/** `?export=lognu#x=&y=&scale=&iters=&mode=` — no in-app fixture table. */
function captureUrl(base, f, mode) {
  const root = String(base || '').replace(/\/$/, '');
  const q = new URLSearchParams();
  q.set('export', 'lognu');
  q.set('_', String(Date.now()));
  const hash = new URLSearchParams();
  hash.set('x', String(f.x));
  hash.set('y', String(f.y));
  hash.set('scale', formatScale(f.scale));
  if (f.iters != null) hash.set('iters', String(f.iters | 0));
  hash.set('mode', String(mode).toUpperCase() === 'PT' ? 'pt' : 'bla');
  return `${root}/?${q.toString()}#${hash.toString()}`;
}

const BASE = arg('base', process.env.FIXTURE_BASE || 'https://localhost:8443');
const OUT_DIR = path.resolve(ROOT, arg('out', 'test/e2e/screenshots'));
const ONLY = (arg('only', '') || '')
  .split(',')
  .map((s) => s.trim())
  .filter(Boolean);
const MODES_ARG = arg('modes', null);
const HEADED = Boolean(arg('headed', false));
const BROWSER_RAW = String(arg('browser', process.env.FIXTURE_BROWSER || 'chrome')).toLowerCase();
const BROWSER = BROWSER_RAW === 'safari' || BROWSER_RAW === 'webkit' ? 'safari' : 'chrome';
if (BROWSER_RAW !== 'chrome' && BROWSER !== 'safari') {
  console.error(`Invalid --browser=${BROWSER_RAW} (use chrome or safari)`);
  process.exit(1);
}
/** Safety cap only — ready signal is footer `.hud` showing `Nms + Mms`. */
const EXPORT_TIMEOUT_MS = 60_000;

const ladder = JSON.parse(
  fs.readFileSync(path.join(ROOT, 'test/e2e/fixtures.json'), 'utf8'),
);
const allFixtures = Array.isArray(ladder) ? ladder : (ladder.fixtures || []);
const fixtures = ONLY.length
  ? allFixtures.filter((f) => ONLY.includes(f.id))
  : allFixtures;

if (!fixtures.length) {
  console.error('No fixtures to capture. Check --only=… against fixtures.json');
  process.exit(1);
}

const byId = new Map(allFixtures.map((f) => [f.id, f]));

fs.mkdirSync(OUT_DIR, { recursive: true });

function parseModes(raw) {
  return String(raw || '')
    .split(',')
    .map((s) => s.trim().toUpperCase())
    .filter((m) => m === 'BLA' || m === 'PT');
}

function modesForFixture(f) {
  if (MODES_ARG) {
    const ms = parseModes(MODES_ARG);
    if (!ms.length) {
      console.error(`Invalid --modes=${MODES_ARG} (use BLA,PT)`);
      process.exit(1);
    }
    return ms;
  }
  if (f.expectedBlack) return ['BLA'];
  return ['BLA', 'PT'];
}

function attachPageLogging(page) {
  page.on('console', (msg) => {
    if (msg.type() !== 'error') return;
    const text = msg.text();
    // Dev livereload is HTTP-only; HTTPS pages log SSL noise that is not a capture failure.
    if (text.includes('ERR_SSL_PROTOCOL_ERROR') && text.includes('35729')) return;
    if (text === 'Failed to load resource: net::ERR_SSL_PROTOCOL_ERROR') return;
    console.error('  console:', text);
  });
  page.on('pageerror', (err) => console.error('  pageerror:', err.message));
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
function chromeSession(page) {
  return {
    async goto(url) {
      await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 120000 });
    },
    async waitForCapture(timeoutMs) {
      await page.waitForFunction(
        () => {
          const hud = document.querySelector('footer.statusbar .hud');
          const ready = hud && /^\d+ms\s*\+\s*\d+ms$/.test(hud.textContent.trim());
          const cap = window.__gbufferCapture;
          return ready && cap && cap.rgba && cap.width > 0 && cap.height > 0;
        },
        null,
        { timeout: timeoutMs },
      );
    },
    async readCapture() {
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
          mode: c.mode,
          cpuMs: c.cpuMs,
          gpuMs: c.gpuMs,
        };
      });
    },
  };
}

async function captureOne(session, fixture, mode) {
  const id = fixture.id;
  const url = captureUrl(BASE, fixture, mode);
  console.log(`\n→ ${id} [${mode}]`);
  console.log(`  ${url}`);

  const t0 = Date.now();
  await session.goto(url);
  await session.waitForCapture(EXPORT_TIMEOUT_MS);
  const raw = await session.readCapture();

  const rgba = new Float32Array(raw.rgba);
  const { gray, lognuMin, lognuMax, exterior } = gbufferLognuToGray8(rgba, raw.width, raw.height);
  const stats = grayStats(gray);
  const modeTag = String(mode || raw.mode).toUpperCase() === 'BLA' ? 'BLA' : 'PT';
  const filename = `${id}-${modeTag}.png`;
  const outPath = path.join(OUT_DIR, filename);
  fs.writeFileSync(outPath, gray8ToPngBuffer(gray, raw.width, raw.height));

  const cpuMs = raw.cpuMs | 0;
  const gpuMs = raw.gpuMs | 0;
  const timing = `${cpuMs}ms + ${gpuMs}ms`;
  const wall = ((Date.now() - t0) / 1000).toFixed(1);
  console.log(
    `  wrote ${path.relative(ROOT, outPath)}  ${raw.width}×${raw.height}  ` +
      `unique=${stats.unique} exterior=${exterior} zeroFrac=${Number(stats.zeroFrac).toFixed(3)}  ` +
      `${timing}  (${wall}s wall)`,
  );

  const expectedBlack = Boolean(byId.get(id)?.expectedBlack);
  const flat = stats.unique <= 1 && exterior > 0;
  const black = exterior === 0;

  if (flat) {
    console.warn('  warn: flat exterior (unique≤1) — not a useful golden');
  }
  if (black && expectedBlack) {
    console.log('  note: expected all-interior soft-step marker');
  } else if (black) {
    console.warn('  warn: all-interior / black — soft-step limit or bad POI');
  }

  return {
    id,
    filename,
    width: raw.width,
    height: raw.height,
    maxIters: raw.maxIters,
    mode: modeTag,
    lognuMin,
    lognuMax,
    exterior,
    stats,
    timing,
    outPath,
    flat,
    black,
    expectedBlack,
    cpuMs,
    gpuMs,
  };
}

function loadTimings() {
  const p = path.join(OUT_DIR, 'timings.json');
  if (!fs.existsSync(p)) return {};
  try {
    const data = JSON.parse(fs.readFileSync(p, 'utf8'));
    return data && typeof data === 'object' ? data : {};
  } catch {
    return {};
  }
}

/** Merge successful captures into screenshots/timings.json: { id: { MODE: { cpu, gpu } } }. */
function writeTimings(results) {
  const timings = loadTimings();
  for (const r of results) {
    if (r.error) continue;
    if (!timings[r.id]) timings[r.id] = {};
    timings[r.id][r.mode] = { cpu: r.cpuMs | 0, gpu: r.gpuMs | 0 };
  }
  const outPath = path.join(OUT_DIR, 'timings.json');
  fs.writeFileSync(outPath, JSON.stringify(timings, null, 2) + '\n');
  console.log(`  timings: ${path.relative(ROOT, outPath)}`);
}

async function runChrome(jobs) {
  const browser = await launchChrome();
  const context = await browser.newContext({
    ignoreHTTPSErrors: true,
    viewport: { width: 960, height: 720 },
  });
  const probe = await context.newPage();
  attachPageLogging(probe);
  try {
    const gpuOk = await probe.evaluate(() => !!navigator.gpu).catch(() => false);
    if (!gpuOk) {
      await probe.goto(BASE + '/', { waitUntil: 'domcontentloaded', timeout: 60000 }).catch(() => {});
    }
    const gpu = await probe.evaluate(() => !!navigator.gpu);
    if (!gpu) {
      console.error('navigator.gpu is missing — install Chrome and use a GPU-capable session.');
      process.exit(1);
    }
  } finally {
    await context.close();
  }

  const results = [];
  for (const job of jobs) {
    const fixture = byId.get(job.id);
    const ctx = await browser.newContext({
      ignoreHTTPSErrors: true,
      viewport: { width: 960, height: 720 },
    });
    const page = await ctx.newPage();
    attachPageLogging(page);
    try {
      results.push(await captureOne(chromeSession(page), fixture, job.mode));
    } catch (err) {
      console.error(`  FAIL ${job.id}[${job.mode}]:`, err.message || err);
      results.push({ id: job.id, mode: job.mode, error: String(err.message || err) });
    } finally {
      await ctx.close();
    }
  }
  await browser.close();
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
  try {
    let probe;
    try {
      probe = await openSafariSession(driver);
    } catch (err) {
      const msg = String(err.message || err);
      console.error(msg);
      if (/Allow remote automation/i.test(msg)) {
        console.error('Enable: Safari → Settings → Advanced → show features for web developers,');
        console.error('then Develop → Allow Remote Automation (or run `safaridriver --enable`).');
      }
      process.exit(1);
    }
    try {
      await probe.goto(BASE + '/');
      const gpu = await probe.evaluate(() => !!navigator.gpu);
      if (!gpu) {
        console.error('navigator.gpu is missing in Safari — need Safari 26+ with WebGPU on this Mac.');
        process.exit(1);
      }
    } finally {
      await probe.close();
    }

    for (const job of jobs) {
      const fixture = byId.get(job.id);
      const session = await openSafariSession(driver);
      try {
        results.push(await captureOne(session, fixture, job.mode));
      } catch (err) {
        console.error(`  FAIL ${job.id}[${job.mode}]:`, err.message || err);
        results.push({ id: job.id, mode: job.mode, error: String(err.message || err) });
      } finally {
        await session.close();
      }
    }
  } finally {
    await driver.stop();
  }
  return results;
}

async function main() {
  const jobs = [];
  for (const f of fixtures) {
    for (const mode of modesForFixture(f)) {
      jobs.push({ id: f.id, mode });
    }
  }

  console.log(`Capturing ${jobs.length} dump(s) from ${BASE} (${fixtures.length} fixture(s))`);
  console.log(`Browser: ${BROWSER}`);
  console.log(`Output: ${OUT_DIR}`);

  const results = BROWSER === 'safari' ? await runSafari(jobs) : await runChrome(jobs);

  writeTimings(results);

  const failed = results.filter((r) => r.error);
  const flat = results.filter((r) => !r.error && r.flat);
  const blackUnexpected = results.filter((r) => !r.error && r.black && !r.expectedBlack);
  const blackExpected = results.filter((r) => !r.error && r.black && r.expectedBlack);

  console.log('\nDone.');
  console.log(`  ok: ${results.length - failed.length}/${results.length}`);
  if (flat.length) {
    console.log(`  flat: ${flat.map((r) => `${r.id}/${r.mode}`).join(', ')}`);
  }
  if (blackExpected.length) {
    console.log(`  black (expected): ${blackExpected.map((r) => `${r.id}/${r.mode}`).join(', ')}`);
  }
  if (blackUnexpected.length) {
    console.log(
      `  black (unexpected): ${blackUnexpected.map((r) => `${r.id}/${r.mode}`).join(', ')}`,
    );
  }
  if (failed.length) {
    console.log(`  failed: ${failed.map((r) => `${r.id}/${r.mode}`).join(', ')}`);
  }

  // Flat dumps and hard failures are bad goldens; expected soft-step blacks are OK.
  if (failed.length || flat.length || blackUnexpected.length) {
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
