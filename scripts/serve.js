/**
 * HTTPS static server for public/ so WebGPU works on LAN devices
 * (secure context; plain http://LAN-IP is not enough).
 *
 * Prefers mkcert (trusted locally). Falls back to openssl self-signed.
 */
const fs = require('fs');
const https = require('https');
const path = require('path');
const sirv = require('sirv');
const { ensureCerts, localIPv4s, KEY_PATH, CERT_PATH } = require('./certs');

const ROOT = path.join(__dirname, '..');
const PUBLIC = path.join(ROOT, 'public');
const PREFERRED_PORT = Number(process.env.PORT) || 8443;
const HOST = '0.0.0.0';

function printReady(port, trusted) {
  const ips = localIPv4s();
  console.log('');
  console.log('  HTTPS ready (required for WebGPU on phones)');
  if (port !== PREFERRED_PORT) {
    console.log(`  Port ${PREFERRED_PORT} is taken; using ${port} instead`);
  }
  console.log(`  - Local:   https://localhost:${port}`);
  for (const ip of ips) {
    console.log(`  - Network: https://${ip}:${port}`);
  }
  console.log('');
  if (trusted) {
    console.log('  Using mkcert (trusted on this Mac). Restart browser if padlock missing.');
    console.log('  Phone: install the mkcert root CA once, then reopen the URL.');
  } else {
    console.log('  Self-signed cert — browser will warn until you accept it.');
    console.log('  Tip: brew install mkcert && mkcert -install');
  }
  console.log('');
}

function listen(server, port) {
  return new Promise((resolve, reject) => {
    const onError = (err) => {
      server.off('listening', onListening);
      reject(err);
    };
    const onListening = () => {
      server.off('error', onError);
      resolve(server.address().port);
    };
    server.once('error', onError);
    server.once('listening', onListening);
    server.listen(port, HOST);
  });
}

const { trusted } = ensureCerts();

/** Self-killing SW: replaces any stuck local SW, clears caches, then unregisters. */
const KILL_SW = `/* local-dev kill switch */
self.addEventListener('install', (e) => e.waitUntil(self.skipWaiting()));
self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.map((k) => caches.delete(k))))
      .then(() => self.registration.unregister())
      .then(() => self.clients.matchAll({ type: 'window' }))
      .then((clients) => clients.forEach((c) => { try { c.navigate(c.url); } catch (err) {} }))
  );
});
// Never return null to respondWith (Safari logs fetchEvent errors).
self.addEventListener('fetch', (e) => {
  e.respondWith(fetch(e.request).catch(() => new Response('', { status: 503 })));
});
`;

const assets = sirv(PUBLIC, { dev: true });
const server = https.createServer(
  {
    key: fs.readFileSync(KEY_PATH),
    cert: fs.readFileSync(CERT_PATH),
  },
  (req, res) => {
    // Local :8443 testing — never let the browser or an old SW keep a stale shell.
    res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0');
    res.setHeader('Pragma', 'no-cache');
    res.setHeader('Expires', '0');

    const urlPath = (req.url || '/').split('?')[0];
    if (urlPath === '/sw.js') {
      res.statusCode = 200;
      res.setHeader('Content-Type', 'application/javascript; charset=utf-8');
      res.setHeader('Service-Worker-Allowed', '/');
      res.end(KILL_SW);
      return;
    }

    assets(req, res, () => {
      res.statusCode = 404;
      res.end('Not found');
    });
  }
);

(async () => {
  let port;
  try {
    port = await listen(server, PREFERRED_PORT);
  } catch (err) {
    if (err.code !== 'EADDRINUSE' || process.env.PORT) throw err;
    port = await listen(server, 0);
  }
  printReady(port, trusted);
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
