/**
 * HTTPS static server for public/ so WebGPU works on LAN devices
 * (secure context; plain http://LAN-IP is not enough).
 *
 * Prefers mkcert (trusted locally). Falls back to openssl self-signed.
 */
const fs = require('fs');
const https = require('https');
const path = require('path');
const zlib = require('zlib');
const { ensureCerts, localIPv4s, KEY_PATH, CERT_PATH } = require('./certs');

const ROOT = path.join(__dirname, '..');
const PUBLIC = path.join(ROOT, 'public');
const PREFERRED_PORT = Number(process.env.PORT) || 8443;
const HOST = '0.0.0.0';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.ico': 'image/x-icon',
  '.webp': 'image/webp',
  '.txt': 'text/plain; charset=utf-8',
  '.map': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.wasm': 'application/wasm',
};

const GZIP_EXT = new Set([
  '.html', '.htm', '.js', '.css', '.json', '.svg', '.txt', '.xml', '.map',
  '.webmanifest', '.wasm',
]);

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

/**
 * localhost:1234//https://mandelbrot.js.org/#x… → /#x…
 * The hash is not on the request; browsers keep it across this redirect.
 */
function cleanRequestPath(reqUrl) {
  const raw = String(reqUrl || '/');
  const q = raw.indexOf('?');
  const pathPart = q >= 0 ? raw.slice(0, q) : raw;
  const search = q >= 0 ? raw.slice(q) : '';
  let decoded = pathPart;
  try { decoded = decodeURIComponent(pathPart); } catch { /* keep pathPart */ }
  const re = /\/+https?:\/\/(?:www\.)?mandelbrot\.js\.org\/?(.*)$/i;
  const m = decoded.match(re);
  let next = null;
  if (m) {
    let rest = (m[1] || '').replace(/^\/{2,}/, '/');
    if (!rest || rest[0] !== '/') rest = `/${rest}`;
    next = rest + search;
  } else if (/^\/{2,}/.test(decoded)) {
    next = `/${decoded.replace(/^\/+/, '')}${search}`;
  }
  if (!next || next === raw || !next.startsWith('/') || next.startsWith('//')) return null;
  return next;
}

function safePublicPath(urlPath) {
  const decoded = decodeURIComponent(urlPath.split('?')[0]);
  const rel = decoded === '/' ? '/index.html' : decoded;
  const resolved = path.normalize(path.join(PUBLIC, rel));
  if (!resolved.startsWith(PUBLIC + path.sep) && resolved !== PUBLIC) return null;
  return resolved;
}

function send(req, res, status, body, contentType, gzipableExt, extraHeaders) {
  res.statusCode = status;
  if (contentType) res.setHeader('Content-Type', contentType);
  // Always revalidate locally; avoid no-store (blocks Chrome bfcache).
  res.setHeader('Cache-Control', 'no-cache, must-revalidate, max-age=0');
  res.setHeader('Pragma', 'no-cache');
  res.setHeader('Expires', '0');
  if (extraHeaders) {
    for (const [k, v] of Object.entries(extraHeaders)) res.setHeader(k, v);
  }

  const accept = req.headers['accept-encoding'] || '';
  const canGzip =
    Buffer.isBuffer(body) &&
    body.length >= 256 &&
    gzipableExt &&
    GZIP_EXT.has(gzipableExt) &&
    /\bgzip\b/.test(accept);

  if (!canGzip) {
    res.setHeader('Content-Length', Buffer.byteLength(body));
    res.end(body);
    return;
  }

  zlib.gzip(body, (err, gz) => {
    if (err || !gz || gz.length >= body.length) {
      res.setHeader('Content-Length', body.length);
      res.end(body);
      return;
    }
    res.setHeader('Content-Encoding', 'gzip');
    res.setHeader('Vary', 'Accept-Encoding');
    res.setHeader('Content-Length', gz.length);
    res.end(gz);
  });
}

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

/** Serve the preload for the chunk on disk, even if index.html still names an older hash. */
function withLivePreload(data) {
  let chunk;
  try {
    chunk = require('./sync-preload.js').appChunkName(path.join(PUBLIC, 'build'));
  } catch {
    return data;
  }
  const html = data.toString('utf8');
  const re = /(<link id="dm-preload" rel="modulepreload" href=")[^"]+(")/;
  if (!re.test(html)) return data;
  return Buffer.from(html.replace(re, `$1/build/${chunk}$2`));
}

const { trusted } = ensureCerts();

const server = https.createServer(
  {
    key: fs.readFileSync(KEY_PATH),
    cert: fs.readFileSync(CERT_PATH),
  },
  (req, res) => {
    const reqUrl = req.url || '/';
    const cleaned = cleanRequestPath(reqUrl);
    if (cleaned) {
      res.statusCode = 302;
      res.setHeader('Location', cleaned);
      res.setHeader('Cache-Control', 'no-store');
      res.end();
      return;
    }

    const urlPath = reqUrl.split('?')[0];

    if (urlPath === '/sw.js') {
      send(
        req,
        res,
        200,
        Buffer.from(KILL_SW, 'utf8'),
        'application/javascript; charset=utf-8',
        '.js',
        { 'Service-Worker-Allowed': '/' }
      );
      return;
    }

    const filePath = safePublicPath(urlPath);
    if (!filePath) {
      send(req, res, 404, Buffer.from('Not found'), 'text/plain; charset=utf-8', '.txt');
      return;
    }

    fs.stat(filePath, (statErr, st) => {
      if (statErr || !st.isFile()) {
        send(req, res, 404, Buffer.from('Not found'), 'text/plain; charset=utf-8', '.txt');
        return;
      }
      fs.readFile(filePath, (readErr, data) => {
        if (readErr) {
          send(req, res, 404, Buffer.from('Not found'), 'text/plain; charset=utf-8', '.txt');
          return;
        }
        const ext = path.extname(filePath).toLowerCase();
        const body = filePath.endsWith(`${path.sep}index.html`) ? withLivePreload(data) : data;
        send(req, res, 200, body, MIME[ext] || 'application/octet-stream', ext);
      });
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
