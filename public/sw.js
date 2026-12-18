/* Smart PWA SW:
 *   - Content-hashed ES chunks (/build/*-<hash>.js): cache-first (immutable)
 *   - Static icons & manifest (/images/, /manifest.json): stale-while-revalidate
 *   - HTML & entry /build/bundle.js: network-first with cache fallback
 * CACHE is stamped to a unique id on production `npm run build` / deploy. */

const CACHE = 'deepmandel-60e5684-mxt6bo71';

const HASHED_CHUNK_RE = /^\/build\/.+-[a-zA-Z0-9_-]{6,}\.js$/;

self.addEventListener('install', (e) => {
  e.waitUntil(self.skipWaiting());
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener('message', (e) => {
  if (e.data === 'skipWaiting') self.skipWaiting();
});

function offlineFallback(request) {
  return caches.match(request).then((cached) => {
    if (cached) return cached;
    if (request.mode === 'navigate') {
      return caches.match('/').then((home) => {
        if (home) return home;
        return caches.match('/index.html').then((index) => {
          // Safari throws if respondWith gets null/undefined — always return a Response.
          return (
            index ||
            new Response('Offline', {
              status: 503,
              statusText: 'Service Unavailable',
              headers: { 'Content-Type': 'text/plain; charset=utf-8' },
            })
          );
        });
      });
    }
    return new Response('', {
      status: 503,
      statusText: 'Service Unavailable',
    });
  });
}

function putInCache(request, res) {
  if (res && res.ok) {
    const copy = res.clone();
    caches.open(CACHE).then((c) => c.put(request, copy)).catch(() => {});
  }
}

self.addEventListener('fetch', (e) => {
  const { request } = e;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  // Content-hashed ES chunks are immutable: serve cache-first.
  if (HASHED_CHUNK_RE.test(url.pathname)) {
    e.respondWith(
      caches.match(request).then((cached) => {
        if (cached) return cached;
        return fetch(request)
          .then((res) => {
            putInCache(request, res);
            return res || offlineFallback(request);
          })
          .catch(() => offlineFallback(request));
      })
    );
    return;
  }

  // Static icons & manifest: stale-while-revalidate.
  if (url.pathname.startsWith('/images/') || url.pathname === '/manifest.json') {
    e.respondWith(
      caches.match(request).then((cached) => {
        const net = fetch(request)
          .then((res) => {
            putInCache(request, res);
            return res;
          })
          .catch(() => cached || offlineFallback(request));
        return cached || net;
      })
    );
    return;
  }

  // HTML, entry /build/bundle.js, and everything else: network-first.
  e.respondWith(
    fetch(request)
      .then((res) => {
        putInCache(request, res);
        // Opaque/error responses are still Responses — never return null.
        return res || offlineFallback(request);
      })
      .catch(() => offlineFallback(request))
  );
});
