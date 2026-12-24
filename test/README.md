# Glitch ladder fixtures

Progressive Mandelbrot deep-zoom POIs (L1 ~1e-15 → L11 ~1e-1000).

## Files

- `fixtures.json` — POI ladder (Playwright + CPU BD)
- `fix-fixtures.mjs` — rewrite fixture ids and sort; `--add=` inserts one POI from a view URL with `--name=`
- `cpu/` — CPU oracle vs BLA goldens (`npm run test:cpu`)
- `e2e/packing.mjs` — G-buffer stretch + grayscale PNG encode/decode
- `e2e/compare-bla-pt.mjs` — primary per-band BLA vs PT gate
- `e2e/e2e.mjs` — recapture preferable algo to a temp dir and compare to goldens (`npm run test:e2e`; does not write PNGs)
- `e2e/compare-bla-pt.mjs` — BLA vs PT gate (`npm run test:bla`)
- `e2e/compare-algos.mjs` — every golden algo vs a reference algo, golden-only (`npm run test:algos`)
- `e2e/make-screenshots.mjs` — Playwright capture of the raw fixture URL → goldens; fills JSON `"algo"` from the live render; leaves `url` unchanged
- `screenshots/<id>-BQA.png` / `<id>-BLA.png` / `<id>-PT.png` — regenerated goldens (160×120)
- `timings.json` — cpu/gpu ms per fixture/algo from capture

## Capture G-buffer `lognu` (console)

Add one POI from a copied explorer URL (quote the hash so `&` stays intact):

```bash
npm run fix-fixtures -- --add='https://localhost:8443/#x=…&y=…&scale=…&iters=…'
npm run fix-fixtures -- --add='#x=…&y=…&scale=…' --name='My POI'
```

```bash
npm run build && npm start   # terminal 1 — https://localhost:8443
npm run test:e2e -- --only=l4-spine-interior  # preferable algo vs golden; PNGs untouched
npm run test:e2e -- --strict                  # mask=0, every exterior pixel |Δ| ≤ tol
npm run test:bla -- --only=l2-spine           # BLA↔PT on existing goldens
npm run test:timings                          # cpu/gpu/gpuTimestamp vs timings.json; PNGs untouched
npm run make-screenshots -- --only=l4-spine-interior  # write the preferable-algo golden
npm run make-screenshots -- --only=l1   # all L1 fixtures (band shorthand)
npm run make-screenshots -- --algo=all  # every algo per fixture: BQA + BLA + PT
npm run make-screenshots -- --algo=all --only=l4-e39  # one fixture, all three frames
```

Opens `?export=lognu` plus the raw fixture URL hash (forces **160×120**). The app exposes raw `window.__gbufferCapture`; `make-screenshots` contrast-stretches exterior `[lognuMin, lognuMax] → [1, 255]` (interior = 0), writes PNGs under `screenshots/` as `<id>-BQA.png` / `<id>-BLA.png` / `<id>-PT.png`, and fills JSON `"algo"` from that live render. The fixture `url` is left unchanged. `--algo=BQA|BLA|PT` pins a capture explicitly.

`--algo=all` writes one golden per algorithm, in the order BQA → BLA → PT. Each capture pins `algo=` in the URL, so all three frames come from the same camera and iteration budget and are directly comparable pixel-for-pixel. `expectedBlack` fixtures collapse to a single frame (all three algos render the same all-interior screen). Because `--algo` is set, `fixtures.json` `"algo"` is left untouched.

Verify the resulting matrix with:

```bash
npm run test:algos                    # every golden algo vs PT
npm run test:algos -- --ref=BQA       # or vs the quadratic reference
npm run test:algos -- --only=l4-e39   # one fixture
npm run test:algos -- --algos=BQA,PT --no-speed
```

It reads goldens only (no browser), reports mask disagreement and exterior MAE per algo, and prints the gpu speedup vs the reference from `timings.json`.


## Verification loop (per band)

Primary gate is **BLA↔PT** (fast GPU-vs-GPU). Secondary is the **CPU oracle** (absolute check; slow at L3–L4 full iters).

```bash
npm run build && npm start   # terminal 1 — https://localhost:8443

# Live render algo only (auto PT / BQA / BLA)
npm run make-screenshots -- --only=l2-spine
# or all:
npm run make-screenshots

# BLA↔PT on the goldens already on disk
npm run test:bla -- --only=l2-spine

# Secondary: CPU oracle vs BLA goldens
npm run test:cpu -- --only=l2-spine
npm run test:cpu -- --only=l4-spine-interior --max-iters=8000
```

Decision tree:

1. Both ugly → soft rebase / soft step / view offsets / `EXTENDED_SCALE_THRESHOLD`; confirm with `test:cpu`. **Do not touch ε.**
2. BLA ugly, PT OK → ε / `minLevel` / BLA gates may be in play. `blaEpsForScale` is a fixed `2^-24` (no depth ladder) and `blaMinLevelForScale` keys off `M`, not scale — check `timings.json` for skip opportunity before assuming ε is wrong.
   - Default: ε=`2^-24`, minLevel=`0`, `BLA_MAX_STEPS=1024`. Do not reintroduce a depth ladder without proof.
3. Pass both → next deeper fixture on the same spine, then one alternate spine.

Pass criteria:

- No flat exterior / solid wrong field
- BLA↔PT mask disagree ≤ 2%, exterior MAE ≤ 16
- `--strict` (old vs new only): mask disagree = 0 and every exterior pixel |Δ| ≤ tol (default 16). BLA↔PT stays on the mean-error gate.
- BLA GPU ≪ PT on L3+ bands (`timings.json`; L1/L2 often PT-faster)
- CPU: GPU gray matches BD on 10×10 grid; `expectedBlack` stays all-interior

## CPU test (jampary oracle)

```bash
npm run test:cpu
```

Loads each `<id>-BLA.png` golden and compares a fixed **10×10** pixel-center
grid to a CPU jampary `lognu` oracle. Default `--tol=16`, `--grid=10`.
Gray is compared within ±tol using the PNG's full-image lognu range. If gray
misses but interior/exterior agrees, pairwise lognu order ≥ 0.8 still passes.
`expectedBlack` fixtures assert PNG zeros + BD interior. Options: `--only=`,
`--dir=`, `--tol=`, `--grid=`, `--max-iters=`.

## Install browsers

```bash
npm i
npx playwright install chrome   # once (default capture browser)
```

Chrome capture (`make-screenshots`, `test:timings`, `test:e2e`, `test:bla`) launches with `--enable-unsafe-webgpu` and `--enable-webgpu-developer-features` so GPU timestamp queries keep full precision. The capture context also serves COOP/COEP so `performance.now()` keeps 5µs resolution.

Safari (system Safari via `safaridriver`, for WebGPU cross-check):

```bash
safaridriver --enable           # once; may prompt for password
# Safari → Develop → Allow Remote Automation
```

## Regenerate all goldens

Needs a WebGPU-capable browser and the HTTPS app server:

```bash
npm run build                   # after update
npm run make-screenshots        # Chrome (default)
npm run make-screenshots -- --browser=safari
```

Options:

```bash
npm run make-screenshots -- --only=l1-spine,l4-spine-interior
npm run make-screenshots -- --only=l1          # band shorthand (all L1)
npm run make-screenshots -- --algo=BLA
npm run make-screenshots -- --algo=all         # BQA + BLA + PT per fixture
npm run make-screenshots -- --browser=safari
npm run make-screenshots -- --headed           # To AI: always use headless
```