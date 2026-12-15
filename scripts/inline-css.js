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

function main() {
  if (!fs.existsSync(BULMA) || !fs.existsSync(BUNDLE)) {
    throw new Error('inline-css: run npm run css && rollup first');
  }
  const html = fs.readFileSync(INDEX, 'utf8');
  if (!LINK_RE.test(html)) {
    if (html.includes('<style id="dm-critical">')) {
      console.log('inline-css: already inlined');
      return;
    }
    throw new Error('inline-css: stylesheet links not found in public/index.html');
  }
  const css = fs.readFileSync(BULMA, 'utf8') + fs.readFileSync(BUNDLE, 'utf8');
  const next = html.replace(
    LINK_RE,
    `<style id="dm-critical">${css}</style>`
  );
  fs.writeFileSync(INDEX, next);
  console.log(`inline-css: inlined ${(Buffer.byteLength(css) / 1024).toFixed(1)} KiB into index.html`);
}

main();
