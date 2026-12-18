# Glitch ladder fixtures

Progressive Mandelbrot deep-zoom POIs (L1 ~1e-15 → L11 ~1e-1000).

## Files

- `fixtures.json` — POI ladder (Playwright + CPU BD)
- `fixtures-fix.mjs` — rewrite fixture ids, mode, tiny-Z, and URLs from the live renderer
- `cpu/` — BigDecimal oracle vs BLA goldens (`npm run test:cpu`)
- `e2e/packing.mjs` — G-buffer stretch + grayscale PNG encode/decode
- `e2e/compare-bla-pt.mjs` — primary per-band BLA vs PT gate
- `e2e/e2e.mjs` — recapture preferable mode to a temp dir and compare to goldens (`npm run test:e2e`; does not write PNGs)
- `e2e/compare-bla-pt.mjs` — BLA vs PT gate (`npm run test:bla`)
- `e2e/make-screenshots.mjs` — Playwright capture of the preferable mode → goldens
- `screenshots/<id>-BLA.png` / `<id>-PT.png` — regenerated goldens (160×120)
- `timings.json` — cpu/gpu ms per fixture/mode from capture

## Capture G-buffer `lognu` (console)

```bash
npm run build && npm start   # terminal 1 — https://localhost:8443
npm run test:e2e -- --only=l4-spine-interior  # preferable mode vs golden; PNGs untouched
npm run test:e2e -- --strict                  # mask=0, every exterior pixel |Δ| ≤ tol
npm run test:bla -- --only=l2-spine           # BLA↔PT on existing goldens
npm run test:timings                          # cpu/gpu/gpuTimer vs timings.json; PNGs untouched
npm run make-screenshots -- --only=l4-spine-interior  # write the preferable-mode golden
npm run make-screenshots -- --only=l1   # all L1 fixtures (band shorthand)
```

Opens `?export=lognu#…&mode=bla|pt` (forces **160×120**, locks hash mode so interactive auto-BLA by \(|h_x|\le10^{-20}\) does not override). The app exposes raw `window.__gbufferCapture`; `make-screenshots` contrast-stretches exterior `[lognuMin, lognuMax] → [1, 255]` (interior = 0) and writes PNGs under `screenshots/`.


## Verification loop (per band)

Primary gate is **BLA↔PT** (fast GPU-vs-GPU). Secondary is **CPU BD** (absolute oracle; slow at L3–L4 full iters).

```bash
npm run build && npm start   # terminal 1 — https://localhost:8443

# Preferable mode only (BLA when |scale| ≤ 1e-20, else PT)
npm run make-screenshots -- --only=l2-spine
# or all:
npm run make-screenshots

# BLA↔PT on the goldens already on disk
npm run test:bla -- --only=l2-spine

# Secondary: BigDecimal oracle vs BLA goldens
npm run test:cpu -- --only=l2-spine
npm run test:cpu -- --only=l4-spine-interior --max-iters=8000
```

Decision tree:

1. Both ugly → soft rebase / soft step / view BD offsets / `EXTENDED_SCALE_THRESHOLD`; confirm with `test:cpu`. **Do not touch ε.**
2. BLA ugly, PT OK → ε / `minLevel` / BLA gates may be in play. **Prove before tighten:**
   - Sweep candidates: `npm run test:bla-eps -- --only=<id>` (defaults `{1e-5,1e-6,2^-24,2^-32}` × current `minLevel` ±1).
   - Tighten only when **two signals** agree: looser ε fails CPU PT↔BLA (mask/MAE) while tighter passes, **and** the printed R / skip-opportunity cost is acceptable.
   - Default: ε=`2^-24`, minLevel=`0`, `BLA_MAX_STEPS=1024`. Do not reintroduce a depth ladder without sweep proof.
3. Pass both → next deeper fixture on the same spine, then one alternate spine.

Pass criteria:

- No flat exterior / solid wrong field
- BLA↔PT mask disagree ≤ 2%, exterior MAE ≤ 16
- `--strict` (old vs new only): mask disagree = 0 and every exterior pixel |Δ| ≤ tol (default 16). BLA↔PT stays on the mean-error gate.
- BLA GPU ≪ PT on L3+ bands (`timings.json`; L1/L2 often PT-faster)
- CPU: GPU gray matches BD on 10×10 grid; `expectedBlack` stays all-interior

## BLA ε sweep (prove before tighten)

```bash
npm run test:bla-eps -- --only=l2-spine,l3-bla
```

Builds one BD reference per fixture, then for each `(eps, minLevel)` candidate
reports packed-`R` stats (skip opportunity) and a small-grid CPU PT↔BLA mask/MAE.
Options: `--only=`, `--eps=1e-5,1e-6,5.96e-8`, `--grid=4`, `--max-iters=N`,
`--tol=16`, `--mask-max=0.02`. Defaults cover `{1e-5,1e-6,2^-24,2^-32}` ×
community `minLevel` ±1 (ladder default is `0`).

## CPU test (BigDecimal oracle)

```bash
npm run test:cpu
```

Loads each `<id>-BLA.png` golden and compares a fixed **10×10** pixel-center
grid to a CPU BigDecimal `lognu` oracle. Default `--tol=16`, `--grid=10`.
Gray is compared within ±tol using the PNG's full-image lognu range. If gray
misses but interior/exterior agrees, pairwise lognu order ≥ 0.8 still passes.
`expectedBlack` fixtures assert PNG zeros + BD interior. Options: `--only=`,
`--dir=`, `--tol=`, `--grid=`, `--max-iters=`.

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
npm run make-screenshots -- --only=l1-spine,l4-spine-interior
npm run make-screenshots -- --only=l1          # band shorthand (all L1)
npm run make-screenshots -- --modes=BLA
npm run make-screenshots -- --browser=safari
npm run make-screenshots -- --headed
```
