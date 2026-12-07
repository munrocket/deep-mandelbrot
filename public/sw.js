/* Stale-while-revalidate service worker for the Svelte app (served from /public). */

const CACHE_NAME = 'deepmandel-0.1.0';

const CACHED_URLS = [
  '/',
  '/index.html',
  '/manifest.json',
  '/build/bundle.js',
  '/build/bundle.css',
  '/images/icons/android-chrome-192x192.png',
  '/images/icons/android-chrome-512x512.png',
  '/images/icons/favicon.ico',
  'https://cdnjs.cloudflare.com/ajax/libs/bulma/0.7.2/css/bulma.min.css',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then((cache) => cache.addAll(CACHED_URLS))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((names) =>
        Promise.all(names.filter((n) => n !== CACHE_NAME).map((n) => caches.delete(n)))
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET') return;

  const networkPromise = fetch(request)
    .then((response) => {
      if (response && response.ok) {
        const copy = response.clone();
        caches.open(CACHE_NAME).then((cache) => cache.put(request, copy));
      }
      return response;
    })
    .catch(() => undefined);

  event.respondWith(
    caches.match(request).then((cached) => {
      if (cached) {
        // SWR: return cache now; network updates cache in parallel
        networkPromise.catch(() => {});
        return cached;
      }
      return networkPromise.then((response) => {
        if (response) return response;
        // Navigations: fall back to app shell
        if (request.mode === 'navigate') {
          return caches.match('/index.html');
        }
        throw new Error(`No response for ${request.url}`);
      });
    })
  );
});
