/* Minimal network-first SW: fresh assets online, cache fallback offline.
 * CACHE is stamped to a unique id on production `npm run build` / deploy. */

const CACHE = 'deepmandel-68f8794-mxldoxvz';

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

self.addEventListener('fetch', (e) => {
  const { request } = e;
  if (request.method !== 'GET') return;
  if (new URL(request.url).origin !== self.location.origin) return;

  e.respondWith(
    fetch(request)
      .then((res) => {
        if (res && res.ok) {
          const copy = res.clone();
          caches.open(CACHE).then((c) => c.put(request, copy)).catch(() => {});
        }
        // Opaque/error responses are still Responses — never return null.
        return res || offlineFallback(request);
      })
      .catch(() => offlineFallback(request))
  );
});
