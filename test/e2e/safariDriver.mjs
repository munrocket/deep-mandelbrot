/**
 * Minimal W3C WebDriver client for system Safari via `safaridriver`.
 * Playwright cannot drive real Safari; WebKit builds often lack WebGPU.
 *
 * Once per machine:
 *   safaridriver --enable
 *   Safari → Develop → Allow Remote Automation
 */
import { spawn } from 'child_process';
import net from 'net';

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function waitForPort(port, timeoutMs = 15000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    const ok = await new Promise((resolve) => {
      const s = net.connect({ host: '127.0.0.1', port }, () => {
        s.end();
        resolve(true);
      });
      s.on('error', () => resolve(false));
    });
    if (ok) return;
    await sleep(100);
  }
  throw new Error(`safaridriver did not listen on ${port} within ${timeoutMs}ms`);
}

async function freePort() {
  return new Promise((resolve, reject) => {
    const s = net.createServer();
    s.unref();
    s.on('error', reject);
    s.listen(0, '127.0.0.1', () => {
      const { port } = s.address();
      s.close((err) => (err ? reject(err) : resolve(port)));
    });
  });
}

async function wd(base, method, path, body) {
  const res = await fetch(`${base}${path}`, {
    method,
    headers: body != null ? { 'content-type': 'application/json' } : undefined,
    body: body != null ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.value?.error) {
    const err = data.value || data;
    const msg = err.message || err.error || res.statusText || `HTTP ${res.status}`;
    throw new Error(`WebDriver ${method} ${path}: ${msg}`);
  }
  return data.value;
}

export async function startSafariDriver() {
  const port = await freePort();
  const child = spawn('safaridriver', ['--port', String(port)], {
    stdio: 'ignore',
    detached: false,
  });
  let exited = null;
  child.on('exit', (code, signal) => {
    exited = { code, signal };
  });
  try {
    await waitForPort(port);
  } catch (err) {
    child.kill('SIGTERM');
    if (exited) {
      throw new Error(
        `safaridriver exited before ready (code=${exited.code}). ` +
          'Run `safaridriver --enable` and enable Develop → Allow Remote Automation.',
      );
    }
    throw err;
  }
  const base = `http://127.0.0.1:${port}`;

  async function waitExit(ms) {
    if (exited) return true;
    return Promise.race([
      new Promise((resolve) => {
        child.once('exit', () => resolve(true));
      }),
      sleep(ms).then(() => false),
    ]);
  }

  return {
    base,
    async stop() {
      if (exited) return;
      try {
        child.kill('SIGTERM');
      } catch {
        /* ignore */
      }
      if (!(await waitExit(2000))) {
        try {
          child.kill('SIGKILL');
        } catch {
          /* ignore */
        }
        await waitExit(1000);
      }
      // Don't keep the event loop alive if safaridriver is still wedged.
      try {
        child.unref();
      } catch {
        /* ignore */
      }
    },
  };
}

export async function openSafariSession(driver, opts = {}) {
  const viewport = opts.viewport || { width: 960, height: 720 };
  const session = await wd(driver.base, 'POST', '/session', {
    capabilities: {
      alwaysMatch: {
        browserName: 'safari',
        acceptInsecureCerts: true,
      },
    },
  });
  const id = session.sessionId || session;
  const sid = typeof id === 'string' ? id : id.sessionId;
  if (!sid) throw new Error('Safari WebDriver session missing sessionId');

  const root = `/session/${sid}`;

  // Best-effort window size (Safari may ignore in some versions).
  try {
    await wd(driver.base, 'POST', `${root}/window/rect`, {
      width: viewport.width,
      height: viewport.height,
    });
  } catch {
    /* ignore */
  }

  return {
    async goto(url, { timeout = 120000 } = {}) {
      // WebDriver navigate has no timeout param; race a timer.
      await Promise.race([
        wd(driver.base, 'POST', `${root}/url`, { url }),
        sleep(timeout).then(() => {
          throw new Error(`Safari navigate timeout ${timeout}ms`);
        }),
      ]);
    },

    async evaluate(scriptBody) {
      const script =
        typeof scriptBody === 'function'
          ? `return (${scriptBody.toString()})()`
          : `return (function(){ ${scriptBody} })()`;
      return wd(driver.base, 'POST', `${root}/execute/sync`, { script, args: [] });
    },

    async captureStatus() {
      return this.evaluate(() => {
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
        const hudReady = /^(?:BQA|BLA|PT)(?:\.[hi])?:\s*\d+(?:\.\d+)?(?:ms|s)(?:\s+scout\s*\+\s*\d+(?:\.\d+)?(?:ms|s))?\s+cpu\s*\+\s*\d+(?:\.\d+)?(?:ms|s)\s+gpu$/.test(hud);
        const cap = window.__gbufferCapture;
        return {
          lost: false,
          ready: !!(hudReady && cap && cap.rgba && cap.width > 0 && cap.height > 0),
          hud,
        };
      });
    },

    /** Poll until footer timing + window.__gbufferCapture are ready. */
    async waitForCapture(timeoutMs) {
      const t0 = Date.now();
      while (Date.now() - t0 < timeoutMs) {
        const state = await this.captureStatus();
        if (state && state.lost) {
          throw new Error(`GPU device lost: ${state.reason || 'GPU device lost'}`);
        }
        if (state && state.ready) return;
        await sleep(200);
      }
      throw new Error(`Safari waitForCapture: Timeout ${timeoutMs}ms exceeded.`);
    },

    async readCapture() {
      return this.evaluate(() => {
        if (window.__gpuDeviceLost) {
          throw new Error(
            `GPU device lost: ${(window.__gpuDeviceLost && window.__gpuDeviceLost.reason) || 'GPU device lost'}`,
          );
        }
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

    async close() {
      // Safari DELETE /session can hang; bound it so the harness exits.
      try {
        await Promise.race([
          wd(driver.base, 'DELETE', root),
          sleep(5000).then(() => {
            throw new Error('Safari session delete timeout');
          }),
        ]);
      } catch {
        /* ignore */
      }
    },
  };
}
