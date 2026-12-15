/**
 * Self-host Bulma and drop unused selectors (navbar + color helpers only).
 */
const fs = require('fs');
const path = require('path');
const { PurgeCSS } = require('purgecss');
const CleanCSS = require('clean-css');

const ROOT = path.join(__dirname, '..');
const SRC = path.join(ROOT, 'node_modules/bulma/css/bulma.css');
const OUT_DIR = path.join(ROOT, 'public/build');
const OUT = path.join(OUT_DIR, 'bulma.css');

/** Only tokens from class="…" — not HTML tag names. */
function classAttrExtractor(content) {
  const out = new Set();
  const re = /(?:class|className)\s*=\s*(["'`])([^"'`]*?)\1/g;
  let m;
  while ((m = re.exec(content))) {
    for (const token of m[2].split(/\s+/)) {
      if (token) out.add(token);
    }
  }
  return [...out];
}

async function main() {
  if (!fs.existsSync(SRC)) {
    throw new Error('bulma not installed — run npm install');
  }

  const [{ css }] = await new PurgeCSS().purge({
    content: [
      path.join(ROOT, 'public/index.html'),
      path.join(ROOT, 'src/**/*.svelte'),
    ],
    css: [SRC],
    defaultExtractor: classAttrExtractor,
    // App uses these names with local <style>; do not keep Bulma's components.
    blocklist: ['card', 'icon', 'title', 'panel', 'navbar', 'navbar-brand'],
    fontFace: true,
    keyframes: true,
    variables: true,
  });

  const minified = new CleanCSS({ level: 2 }).minify(css);
  if (minified.errors && minified.errors.length) {
    throw new Error(minified.errors.join('\n'));
  }

  fs.mkdirSync(OUT_DIR, { recursive: true });
  fs.writeFileSync(OUT, minified.styles);

  const before = fs.statSync(SRC).size;
  const after = Buffer.byteLength(minified.styles);
  const pct = ((1 - after / before) * 100).toFixed(1);
  console.log(
    `bulma.css: ${(before / 1024).toFixed(1)} KiB → ${(after / 1024).toFixed(1)} KiB (−${pct}%)`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
