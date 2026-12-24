#!/usr/bin/env node
/**
 * Compile docs/bqa-paper.tex → docs/bqa-paper.pdf.
 *
 * Picks whichever LaTeX toolchain is installed, in order of preference:
 *   latexmk  →  pdflatex  →  xelatex  →  lualatex  →  tectonic
 *
 * Usage:
 *   npm run paper          # one-shot build
 *   npm run paper:watch    # rebuild on .tex change
 */
'use strict';

const { spawnSync } = require('child_process');
const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const DOCS = path.join(ROOT, 'docs');
const SRC_NAME = 'bqa-paper.tex';
const SRC = path.join(DOCS, SRC_NAME);
const PDF = path.join(DOCS, 'bqa-paper.pdf');

/** Toolchains in preference order; `build` receives the job name (no extension). */
const ENGINES = [
  {
    bin: 'latexmk',
    build: (bin, job) => [bin, ['-pdf', '-interaction=nonstopmode', '-halt-on-error', '-file-line-error', job]],
    // latexmk resolves cross-references / reruns by itself.
    passes: 1,
  },
  {
    bin: 'pdflatex',
    build: (bin, job) => [bin, ['-interaction=nonstopmode', '-halt-on-error', '-file-line-error', job]],
    passes: 3, // \ref / \cite / \pageref convergence
  },
  {
    bin: 'xelatex',
    build: (bin, job) => [bin, ['-interaction=nonstopmode', '-halt-on-error', '-file-line-error', job]],
    passes: 3,
  },
  {
    bin: 'lualatex',
    build: (bin, job) => [bin, ['-interaction=nonstopmode', '-halt-on-error', '-file-line-error', job]],
    passes: 3,
  },
  {
    bin: 'tectonic',
    build: (bin, job) => [bin, ['--keep-logs', `${job}.tex`]],
    passes: 1, // tectonic runs its own rerun loop
  },
];

const AUX_EXT = ['.aux', '.log', '.out', '.toc', '.fls', '.fdb_latexmk', '.synctex.gz', '.xdv'];

function which(bin) {
  const r = spawnSync('sh', ['-c', `command -v ${bin}`], { encoding: 'utf8' });
  return r.status === 0 ? r.stdout.trim() : null;
}

function pickEngine() {
  for (const engine of ENGINES) {
    const bin = which(engine.bin);
    if (bin) return { ...engine, bin };
  }
  return null;
}

function cleanAux() {
  const base = path.join(DOCS, 'bqa-paper');
  for (const ext of AUX_EXT) {
    fs.rmSync(base + ext, { force: true });
  }
}

function installHint() {
  return [
    'No LaTeX engine found. Install one of:',
    '',
    '  MacTeX (full, ~5 GB)         brew install --cask mactex-no-gui',
    '  BasicTeX + what this needs   brew install --cask basictex',
    '                               sudo tlmgr update --self',
    '                               sudo tlmgr install latexmk algorithms algorithmicx microtype booktabs mathtools',
    '  Tectonic (tiny, on demand)   brew install tectonic',
    '',
    'Then re-run: npm run paper',
  ].join('\n');
}

function build(engine, { quiet = false } = {}) {
  const job = 'bqa-paper';
  const started = Date.now();

  for (let pass = 1; pass <= engine.passes; pass++) {
    const [cmd, args] = engine.build(engine.bin, job);
    const r = spawnSync(cmd, args, {
      cwd: DOCS,
      encoding: 'utf8',
      stdio: quiet && pass > 1 ? 'pipe' : 'inherit',
    });
    if (r.error) throw r.error;
    if (r.status !== 0) {
      const err = new Error(
        `${path.basename(cmd)} failed on pass ${pass} (exit ${r.status}). ` +
          `See docs/${SRC_NAME} and docs/${job}.log.`
      );
      err.status = r.status;
      throw err;
    }
  }

  if (!fs.existsSync(PDF)) {
    throw new Error(`Build reported success but ${path.relative(ROOT, PDF)} is missing.`);
  }

  const kb = (fs.statSync(PDF).size / 1024).toFixed(1);
  const secs = ((Date.now() - started) / 1000).toFixed(1);
  console.log(`${engine.bin}: docs/${job}.pdf (${kb} KiB, ${secs}s)`);

  // Keep docs/ tidy: drop .aux/.log/.out unless the caller wants the log.
  if (!process.env.LATEX_KEEP_AUX) cleanAux();
}

function watch(engine) {
  console.log(`Watching docs/*.tex with ${engine.bin}. Ctrl-C to stop.`);
  let timer = null;
  fs.watch(DOCS, (event, filename) => {
    if (!filename || !filename.endsWith('.tex')) return;
    clearTimeout(timer);
    timer = setTimeout(() => {
      try {
        build(engine, { quiet: true });
      } catch (err) {
        console.error(err.message || err);
      }
    }, 250);
  });
}

function main() {
  if (!fs.existsSync(SRC)) {
    throw new Error(`Missing source: ${path.relative(ROOT, SRC)}`);
  }

  const engine = pickEngine();
  if (!engine) {
    console.error(installHint());
    process.exit(1);
  }

  build(engine);

  if (process.argv.includes('--watch')) {
    watch(engine);
  }
}

try {
  main();
} catch (err) {
  console.error(err.message || err);
  process.exit(err.status || 1);
}
