# Glitch ladder fixtures

Progressive Mandelbrot deep-zoom POIs (L1 easy → L6 ~1e-150).

## Files

- `e2e/fixtures.json` — POI ladder (Playwright + CPU BD)
- `cpu/` — BigDecimal oracle vs BLA goldens (`npm run test:cpu`)
- `e2e/packing.mjs` — G-buffer stretch + grayscale PNG encode/decode
- `e2e/compare-bla-pt.mjs` — primary per-band BLA vs PT gate
- `e2e/make-screenshots.mjs` — Playwright capture → goldens
- `e2e/screenshots/<id>-BLA.png` / `<id>-PT.png` — regenerated goldens (160×120)
- `e2e/screenshots/timings.json` — cpu/gpu ms per fixture/mode from capture

## Capture G-buffer `lognu` (console)

```bash
npm run build && npm start   # terminal 1 — https://localhost:8443
npm run make-screenshots -- --only=l4-spine
```

Opens `?export=lognu#…&mode=bla|pt` (forces **160×120**, locks hash mode so AUTO_BLA does not promote PT). The app exposes raw `window.__gbufferCapture`; `make-screenshots` contrast-stretches exterior `[lognuMin, lognuMax] → [1, 255]` (interior = 0) and writes PNGs under `e2e/screenshots/`.


## Verification loop (per band)

Primary gate is **BLA↔PT** (fast GPU-vs-GPU). Secondary is **CPU BD** (absolute oracle; slow at L3–L4 full iters).

```bash
npm run build && npm start   # terminal 1 — https://localhost:8443

# Dual capture (BLA + PT; expectedBlack → BLA only)
npm run make-screenshots -- --only=l2-spine
# or all:
npm run make-screenshots

# Primary: edges / masks / timing
npm run test:bla-pt -- --only=l2-spine

# Secondary: BigDecimal oracle vs BLA goldens
npm run test:cpu -- --only=l2-spine
npm run test:cpu -- --only=l3-spine --max-iters=8000
```

Decision tree:

1. BLA ugly, PT OK → tune ε / minLevel / BLA gates.
2. Both ugly → soft rebase / soft step / view BD offsets; confirm with `test:cpu`.
3. Pass both → next deeper fixture on the same spine, then one alternate spine.

Pass criteria:

- No flat exterior / solid wrong field
- BLA↔PT mask disagree ≤ 2%, exterior MAE ≤ 16
- BLA GPU ≪ PT on L3+ bands (`timings.json`; L1/L2 often PT-faster)
- CPU: GPU gray matches BD on 10×10 grid; `expectedBlack` stays all-interior

## CPU test (BigDecimal oracle)

```bash
npm run test:cpu
```

Loads each `<id>-BLA.png` golden and compares a fixed **10×10** pixel-center
grid to a CPU BigDecimal `lognu` oracle. Default `--tol=16`, `--grid=10`.
Absolute gray preferred; pairwise BD-lognu vs PNG-gray order (≥`--order-min=0.8`)
can still pass on gray drift when masks agree. `expectedBlack` fixtures assert
PNG zeros + BD interior. Options: `--only=`, `--dir=`, `--tol=`, `--grid=`,
`--max-iters=`, `--order-min=`.

## Install browsers

```bash
npm i
npx playwright install chrome   # once (default capture browser)
```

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
npm run make-screenshots -- --only=l1-spine,l4-spine
npm run make-screenshots -- --modes=BLA
npm run make-screenshots -- --browser=safari
npm run make-screenshots -- --headed
```
