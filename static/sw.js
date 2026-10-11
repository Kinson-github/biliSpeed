/* BiliSpeed service worker.
 *
 * - Pages, /static and the manifest: network-first, cached copy when offline
 *   (network-first so a code update shows up on the next load, not the one after).
 * - Pinned CDN libraries: cache-first (their URLs are versioned).
 * - History / saved summaries / transcripts: network-first with cache fallback,
 *   so past summaries stay readable offline.
 * - Everything else (summarize, chat, jobs, POST/DELETE): straight to the network.
 */
const VERSION = 'v1';
const SHELL_CACHE = `bilispeed-shell-${VERSION}`;
const DATA_CACHE = `bilispeed-data-${VERSION}`;

const SHELL = [
  '/',
  '/notes',
  '/manifest.webmanifest',
  '/static/icons/icon-192.png',
  '/static/icons/favicon.png',
  'https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js',
  'https://cdn.jsdelivr.net/npm/dompurify@3.1.6/dist/purify.min.js',
  'https://cdn.jsdelivr.net/npm/quill@1.3.7/dist/quill.min.js',
  'https://cdn.jsdelivr.net/npm/quill@1.3.7/dist/quill.snow.css',
];

const CACHED_API = [/^\/api\/history$/, /^\/api\/session\/[\w-]+$/, /^\/api\/transcript\/[\w-]+$/];

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(SHELL_CACHE);
    // One unreachable CDN must not block installation
    await Promise.allSettled(SHELL.map((url) => cache.add(url)));
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const keep = new Set([SHELL_CACHE, DATA_CACHE]);
    for (const key of await caches.keys()) {
      if (key.startsWith('bilispeed-') && !keep.has(key)) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

async function networkFirst(request, cacheName, fallbackUrl) {
  const cache = await caches.open(cacheName);
  try {
    const response = await fetch(request);
    if (response.ok) cache.put(request, response.clone());
    return response;
  } catch (err) {
    const cached = await cache.match(request, { ignoreSearch: request.mode === 'navigate' })
      || (fallbackUrl && await cache.match(fallbackUrl));
    if (cached) return cached;
    throw err;
  }
}

async function cacheFirst(request) {
  const cache = await caches.open(SHELL_CACHE);
  const cached = await cache.match(request);
  if (cached) return cached;
  const response = await fetch(request);
  if (response.ok || response.type === 'opaque') cache.put(request, response.clone());
  return response;
}

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);

  if (url.origin !== self.location.origin) {
    if (url.hostname === 'cdn.jsdelivr.net') event.respondWith(cacheFirst(request));
    return;   // embedded players etc. are left alone
  }

  if (request.mode === 'navigate') {
    const fallback = url.pathname.startsWith('/notes') ? '/notes' : '/';
    event.respondWith(networkFirst(request, SHELL_CACHE, fallback));
    return;
  }
  if (url.pathname.startsWith('/static/') || url.pathname === '/manifest.webmanifest') {
    event.respondWith(networkFirst(request, SHELL_CACHE));
    return;
  }
  if (CACHED_API.some((re) => re.test(url.pathname))) {
    event.respondWith(networkFirst(request, DATA_CACHE));
  }
});
