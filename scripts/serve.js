/**
 * HTTPS static server for public/ so WebGPU works on LAN devices
 * (secure context; plain http://LAN-IP is not enough).
 *
 * Prefers mkcert (trusted locally). Falls back to openssl self-signed.
 */
const fs = require('fs');
const https = require('https');
const os = require('os');
const path = require('path');
const { execFileSync, execSync } = require('child_process');
const sirv = require('sirv');

const ROOT = path.join(__dirname, '..');
const PUBLIC = path.join(ROOT, 'public');
const CERT_DIR = path.join(ROOT, '.certs');
const KEY_PATH = path.join(CERT_DIR, 'key.pem');
const CERT_PATH = path.join(CERT_DIR, 'cert.pem');
const HOSTS_PATH = path.join(CERT_DIR, 'hosts.txt');
const PREFERRED_PORT = Number(process.env.PORT) || 8443;
const HOST = '0.0.0.0';

function localIPv4s() {
  const ips = [];
  for (const nets of Object.values(os.networkInterfaces())) {
    for (const net of nets || []) {
      const family = net.family;
      if ((family === 'IPv4' || family === 4) && !net.internal) {
        ips.push(net.address);
      }
    }
  }
  return ips;
}

function certHosts() {
  return ['localhost', '127.0.0.1', '::1', ...localIPv4s()];
}

function which(cmd) {
  try {
    return execSync(`command -v ${cmd}`, { encoding: 'utf8' }).trim();
  } catch {
    return null;
  }
}

function ensureCerts() {
  const hosts = certHosts();
  const hostsKey = hosts.join('\n');
  const fresh =
    fs.existsSync(KEY_PATH) &&
    fs.existsSync(CERT_PATH) &&
    fs.existsSync(HOSTS_PATH) &&
    fs.readFileSync(HOSTS_PATH, 'utf8') === hostsKey;

  if (fresh) return { trusted: fs.existsSync(path.join(CERT_DIR, 'mkcert')) };

  fs.mkdirSync(CERT_DIR, { recursive: true });

  const mkcert = which('mkcert');
  if (mkcert) {
    try {
      execFileSync(
        mkcert,
        ['-key-file', KEY_PATH, '-cert-file', CERT_PATH, ...hosts],
        { stdio: 'ignore' }
      );
      fs.writeFileSync(path.join(CERT_DIR, 'mkcert'), '1');
      fs.writeFileSync(HOSTS_PATH, hostsKey);
      console.log(`Created mkcert TLS cert for: ${hosts.join(', ')}`);
      return { trusted: true };
    } catch (err) {
      console.warn('mkcert failed, falling back to openssl:', err.message || err);
    }
  }

  const altNames = [
    'DNS:localhost',
    'IP:127.0.0.1',
    ...localIPv4s().map((ip) => `IP:${ip}`),
  ].join(',');

  const confPath = path.join(CERT_DIR, 'openssl.cnf');
  fs.writeFileSync(
    confPath,
    [
      '[req]',
      'distinguished_name = req_distinguished_name',
      'x509_extensions = v3_req',
      'prompt = no',
      '[req_distinguished_name]',
      'CN = localhost',
      '[v3_req]',
      'keyUsage = digitalSignature, keyEncipherment',
      'extendedKeyUsage = serverAuth',
      `subjectAltName = ${altNames}`,
      '',
    ].join('\n')
  );

  execFileSync(
    'openssl',
    [
      'req',
      '-x509',
      '-newkey',
      'rsa:2048',
      '-nodes',
      '-keyout',
      KEY_PATH,
      '-out',
      CERT_PATH,
      '-days',
      '825',
      '-config',
      confPath,
    ],
    { stdio: 'ignore' }
  );
  fs.rmSync(path.join(CERT_DIR, 'mkcert'), { force: true });
  fs.writeFileSync(HOSTS_PATH, hostsKey);
  console.log(`Created self-signed cert in .certs/ (SANs: ${altNames})`);
  return { trusted: false };
}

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
