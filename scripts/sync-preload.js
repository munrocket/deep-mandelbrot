/**
 * Point index.html's modulepreload at the app chunk bundle.js actually imports.
 * Never guess from leftover app-*.js files in public/build.
 */
const fs = require('fs');
const path = require('path');

// Dev: `import './app-….js'`. Production terser: `import"./app-….js"`.
const IMPORT_RE = /import\s*['"]\.\/(app-[a-zA-Z0-9_-]+\.js)['"]/;

function appChunkFromSource(src) {
  const m = IMPORT_RE.exec(src);
  return m ? m[1] : null;
}

function appChunkName(buildDir) {
  const entry = path.join(buildDir, 'bundle.js');
  if (!fs.existsSync(entry)) {
    throw new Error(`sync-preload: missing ${entry}`);
  }
  const src = fs.readFileSync(entry, 'utf8');
  const chunk = appChunkFromSource(src);
  if (!chunk) throw new Error('sync-preload: bundle.js does not import an app-*.js chunk');
  const file = path.join(buildDir, chunk);
  if (!fs.existsSync(file)) {
    throw new Error(`sync-preload: bundle.js imports ${chunk}, which is not in the build`);
  }
  return chunk;
}

/** Rewrite the preload href when it differs. Returns the live chunk name. */
function syncPreload(indexPath, buildDir) {
  const chunk = appChunkName(buildDir);
  if (!fs.existsSync(indexPath)) return chunk;
  const html = fs.readFileSync(indexPath, 'utf8');
  const re = /(<link id="dm-preload" rel="modulepreload" href=")[^"]+(")/;
  if (!re.test(html)) return chunk;
  const next = html.replace(re, `$1/build/${chunk}$2`);
  if (next !== html) fs.writeFileSync(indexPath, next);
  return chunk;
}

module.exports = { appChunkFromSource, appChunkName, syncPreload };
