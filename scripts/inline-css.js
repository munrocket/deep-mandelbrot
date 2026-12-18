/**
 * Production only: inline purged Bulma + bundle.css into index.html so the
 * explorer has no render-blocking stylesheet requests (Lighthouse).
 * Dev keeps <link> tags. Deploy restores index.html via git checkout (see package.json).
 */
const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const INDEX = path.join(ROOT, 'public/index.html');
const BULMA = path.join(ROOT, 'public/build/bulma.css');
const BUNDLE = path.join(ROOT, 'public/build/bundle.css');

const LINK_RE =
  /<link rel="stylesheet" href="\/build\/bulma\.css">\s*<link rel="stylesheet" href="\/build\/bundle\.css">/;
const INLINE_RE = /<style id="dm-critical">[\s\S]*?<\/style>/;
const PRELOAD_RE = /\s*<link id="dm-preload" rel="modulepreload" href="[^"]+">/;
const ENTRY_RE = /<script type="module" src="\/build\/bundle\.js"><\/script>/;

function findAppChunk() {
  const dir = path.join(ROOT, 'public/build');
  const files = fs.readdirSync(dir);
  return files.find((f) => /^app-[a-zA-Z0-9_-]+\.js$/.test(f)) || null;
}

function main() {
  if (!fs.existsSync(BULMA) || !fs.existsSync(BUNDLE)) {
    throw new Error('inline-css: run npm run css && rollup first');
  }
  const html = fs.readFileSync(INDEX, 'utf8');
  const css = fs.readFileSync(BULMA, 'utf8') + fs.readFileSync(BUNDLE, 'utf8');
  const tag = `<style id="dm-critical">${css}</style>`;
  let next;
  if (LINK_RE.test(html)) {
    next = html.replace(LINK_RE, tag);
  } else if (INLINE_RE.test(html)) {
    next = html.replace(INLINE_RE, tag);
  } else {
    throw new Error('inline-css: stylesheet links or dm-critical style not found in public/index.html');
  }
  // Preload Rollup's hashed shared app chunk so ES-module cold start has zero waterfall.
  next = next.replace(PRELOAD_RE, '');
  const appChunk = findAppChunk();
  if (appChunk && ENTRY_RE.test(next)) {
    next = next.replace(
      ENTRY_RE,
      `<link id="dm-preload" rel="modulepreload" href="/build/${appChunk}">\n    <script type="module" src="/build/bundle.js"></script>`
    );
  }
  fs.writeFileSync(INDEX, next);
  console.log(`inline-css: inlined ${(Buffer.byteLength(css) / 1024).toFixed(1)} KiB into index.html` + (appChunk ? ` (+ modulepreload ${appChunk})` : ''));
}

main();
