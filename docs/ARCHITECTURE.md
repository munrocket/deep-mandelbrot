# DeepMandelbrot Architecture

DeepMandelbrot combines arbitrary-precision CPU reference orbits with three specialized WebGPU compute shaders (**PT**, **BLA**, and **BQA**) and extended-exponent GPU arithmetic to explore the Mandelbrot set interactively past \(10^{-1000}\).

---

## 1. CPU Arithmetic (jampary)

Camera math, URL coordinates, view offsets, digit budgets, reference orbits, and Newton nucleus refinement all use [jampary](https://github.com/munrocket/jampary) `Real` values directly. Hot loops pick one spec, preallocate `Real` objects, and step with `csqrAdd` / mutating methods. `src/deepzoom/scale.js` only sizes specs and exposes `frexp` / `negLog10Abs` / `deltaDivScale` / `digitsForScale`. Precision follows the view digit budget and stays accurate past \(10^{-1000}\).

- **Double-single GPU orbit packing**: Each reference point \(Z_m\) is uploaded as `vec4f(Z_hi.x, Z_hi.y, Z_lo.x, Z_lo.y)` (~48 bits of mantissa accuracy for `2·Z·δ`). At ultra-deep scales (`scale <= 1e-151`, or `tinyz=1` in the URL), near-zero reference points (`|Z_m| < 2^-124`) are packed with explicit base-2 exponents (`tiny-Z` encoding, `src/deepzoom/tinyz.wgsl.js`).

---

## 2. GPU Extended-Exponent Float Tiers

All compute shaders share a single WGSL body parameterized by `alias float = ...` from `src/deepzoom/float.wgsl.js` (`buildFloatWgsl`):

| GPU Float Tier | Representation | Active Scale Gate | Notes |
| :--- | :--- | :--- | :--- |
| **`f32`** | Native IEEE `f32` (`ARITH_F32`) | `scale >= 5e-18` (`EXTENDED_SCALE_THRESHOLD`) | Fastest path; zero exponent overhead |
| **`f32e`** | `f32` mantissa + `i32` base-2 exponent (`ARITH_F32E`) | `scale < 5e-18`, sub-`f64`, or `tiny-Z` | Handles scales past \(10^{-1000}\) and tiny-Z orbits |

URL `#fgpu=f32` or `#fgpu=f32e` pins that tier. Omitting `fgpu=` keeps the auto gates above.

Every pixel maintains its perturbation as \(\delta = s \cdot w\) where `s: float` is the running scale and `w: vec2f` is an `f32` mantissa renormalized whenever \(|w| \notin [2^{-20}, 2^{20}]\).

---

## 3. Three Dedicated Compute Shaders (`PT`, `BLA`, `BQA`)

Each algo compiles lazily into its own `GPUComputePipeline` (`src/deepzoom/shaders.wgsl.js`, `src/deepzoom/webgpu.js`):

| Algo | Skip Recurrence | Skip Table Entry Layout | Header Tag (`u32[65]`) | `@group(2) @binding(1)` | Tile Work Factor |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **`PT`** | Pure step: \(\delta_{n+1} = 2 Z_m \delta_n + \delta_n^2 + \Delta c\) | None | `0` (`SKIP_ALGO_PT`) | **Omitted** (orbit only) | `1×` |
| **`BLA`** | Linear skip: \(\delta_{n+l} = A \delta + B \Delta c\) | **6 words (24 B)**: `[Ax, Ay, Bx, By, l, r2_key]` | `1` (`SKIP_ALGO_BLA`) | `bla_table` (`lookup_bla`) | `16×` |
| **`BQA`** | Quadratic skip: \(\delta_{n+l} = A \delta + B \Delta c + Q \delta^2\) | **8 words (32 B / 1 cache line)**: `[Ax, Ay, Bx, By, Qx, Qy, l, r2_key]` | `2` (`SKIP_ALGO_BQA`) | `bqa_table` (`lookup_bqa`) | `64×` |

### Buffer Layout (`src/deepzoom/perturbation.js`)
Both `buildBLA` and `buildBQA` emit a single zero-copy `ArrayBuffer`:
- **Header (68 `u32`, 272 bytes, 16-byte aligned)**:
  - `[0]` `L` (max binary tree level)
  - `[1]` `M` (orbit length)
  - `[2]` `minLevel` (default `1`, omitting 1-step skips)
  - `[3]` `entryCount`
  - `[4..64]` `offsets[0..L]`
  - `[65]` algo tag (`1` = linear BLA, `2` = quadratic BQA)
  - `[66]` `maxPackedR²` as `f32` (fast early-out)
  - `[67]` `maxPackedR²` as monotonic `r2_key` `u32` (exact early-out across `f32`/`f32e`)
- **Monotonic `r2_key`**: `((e2 + 32768) << 16) | mant16` encodes \(r^2 = m \cdot 2^{e_2}\) rounded conservatively downward into an unsigned 32-bit integer covering \(2^{-32767} \dots 2^{32766}\). GPU tests `delta_key < r2_key` with one unsigned integer comparison.

### Validity Radii
- **Linear BLA (`buildBLA`)**:
  - Level 0: \(A = 2 Z_i\), \(B = 1\), \(R = \varepsilon |A| - |c| / |A|\) (\(\varepsilon = 2^{-24}\)).
  - Merge \(y \circ x\): \(A_z = A_y A_x\), \(B_z = A_y B_x + B_y\), \(R_z = \max\bigl(0, \min(R_x, (R_y - |B_x||c|) / |A_x|)\bigr)\).
- **Quadratic BQA (`buildBQA`)**:
  - Level 0: \(A = 2 Z_i\), \(B = 1\), \(Q = 1\), \(R = 0.125 |A| - |c| / |A|\) (exact 1-step quadratic, ~\(2^{21}\times\) wider base radius).
  - Merge \(y \circ x\): \(A_z = A_y A_x\), \(B_z = A_y B_x + B_y\), \(Q_z = A_y Q_x + Q_y A_x^2\).
  - Enforces \(|Q_x \delta^2| \le 0.125 |A_x \delta|\), child validity \(|\delta_{\text{mid}}| + |B_x||c| \le R_y\), and cubic truncation \(|2 Q_y A_x Q_x \delta^3| \le \varepsilon |A_y A_x \delta|\). Carries the exact running linear-BLA radius \(R_{\text{lin}}\) alongside \(R\) so whenever \(|Q_z| > 10^{14}\) or \(R_{\text{lin}} > R\), the entry falls back cleanly to linear (`Q = 0`, \(R = R_{\text{lin}}\)), guaranteeing \(R_{\text{BQA}} \ge R_{\text{BLA}}\) at every level; failed merges pass through the valid left child so upper tree levels stay populated.

---

## 4. Automatic Scientific Algo Selection & GPU Memory Guard

Implemented in `autoAlgoForView(hx, imax, opts)` (`src/deepzoom/index.js`), `prepareView`, and `src/Viewer.svelte`:

```
URL hash has explicit `algo=`?
  ├─ YES (#algo=pt | #algo=bla | #algo=bqa) → pin exact algo and preserve `algo=` in URL
  └─ NO  (default auto algo; `algo=` is OMITTED from URL)
        ├─ imax < 4096 (when known) OR b < 32 OR b + 3.5·log2(max(1, imax/50k)) < 40
        │    → PT  (zoom depth b = -log2(scale) too shallow to amortize BQA lookup overhead)
        ├─ tiny-Z (scale <= 1e-151, b >= 502)
        │    → BLA (>75% in f32 underflow + tiny-Z register pressure → BLA wins 1.3–2.8× & 25% less VRAM)
        ├─ 1 + 6·qActive(b)·radGain(b)·rebaseBoost(imax, b) < 4/3   [qActive = min(1, 126/b), radGain = 12/(b-24)]
        │    → BLA (quadratic radius gain drops below BQA's 32 B / 24 B = 4/3 bandwidth ratio; crosses ~1e-76)
        ├─ !bqaFitsGpuMemory(M, minLevel, renderer.storageLimit)
        │    → BLA (BQA exceeds WebGPU storage/VRAM headroom → proactive 25% memory reduction; runtime OOM fallback also downgrades BQA → BLA)
        └─ otherwise
             → BQA (32 B quadratic; +12-bit validity radius beats PT and BLA from ~1e-12 to ~1e-75)
```

---

## 5. Unified Zhuoran Rebasing Rules (`PT`, `BLA`, and `BQA`)

All three shaders share the exact same glitch-free Zhuoran rebasing invariant:

1. **Cadence**: Checked at the top of the iteration loop — on **every** step in `PT`, and **after every jump or fallback PT step** in `BLA` and `BQA`.
2. **Trigger**: \(\|Z_m + \delta\| < \|\delta\|\), or orbit exhaustion (`m + 1 >= orbit_len`), or \(Z_m = 0\).
3. **Rebase action**: Set \(\delta \leftarrow Z_m + \delta\) (rescaling `s = max(|z|, σ)` and `w = z / s`) and reset to mathematical index \(m = 0\) (\(Z_0 = 0\)).
4. **Post-rebase step (1 exact PT step at math \(m = 0\))**: Immediately execute **1 exact extended-range PT step** at \(m = 0\) (\(\delta \leftarrow \delta^2 + \Delta c\), \(n \leftarrow n + 1\)) to land at mathematical \(m = 1\) (shader index `0`, where `orbit[0] = Z_1 = C`).
5. **No jump across rebase**: `BLA` and `BQA` never skip across a rebase. On the next loop iteration at math \(m = 1\), rebasing is re-checked and `BLA`/`BQA` resumes cleanly from `orbit[0]`.

---

## 6. Optimal Hybrid Scout & Periodic Nucleus Workflow

Interactive reference selection (`pickOriginViaScout` in `src/Viewer.svelte`, `detectRunningMinPeriods` and `findPeriodicNucleus` in `src/deepzoom/reference.js`):

1. **Coarse GPU Scout**: Seed from the previous frame's reference (or viewport center on cold start / zoom-in) and dispatch a coarse GPU scout pass (`stride = 16`, winner atomics in `src/deepzoom/scouts.wgsl.js`) to locate the pixel with the highest iteration count / deepest orbit.
2. **Running-Minimum (Atom-Domain) Period Detection**: Trace a probe orbit (`<= 65536` steps) at the winning scout coordinate and record every step \(P = i + 1\) where \(|Z_i| < \min_{k < i} |Z_k|\) (`detectRunningMinPeriods`).
3. **Newton–Raphson Nucleus Refinement / Raw Scout Fallback**:
   - Run Newton–Raphson on \(f_c^P(0) = 0\) (`refinePeriodicNucleus`) across the strongest candidate periods, using jampary `Real` arithmetic at the view digit budget. Period is limited only by \(P \le \lfloor maxIters / 2 \rfloor\). Nucleus search is skipped past 160 digits.
   - **Converges in view** (`|Z_P| < min(1e-22, viewR * 1e-4)`): lock in the periodic nucleus (`M = P`, `periodic = true`, exact `Z_P = 0` wrap — eliminating multi-million-step orbit computation and enabling instant full-period BQA/BLA skips).
   - **Diverges (chaos / filament)**: fall back directly to the raw winning scout coordinate and pass its already-computed probe orbit to `prepareView` (`extendReference`), incurring zero wasted CPU orbit steps.

Export mode (`?export=lognu`) disables GPU scouting for deterministic fixture captures and probes the viewport center directly.

---

## 7. jampary

CPU arithmetic comes from the [`jampary`](https://github.com/munrocket/jampary) package. Application code talks to `Real`:

- Construct with `Real.from(value, digits)` and reuse objects in hot loops (`csqrAdd`, mutating instance methods).
- Scale helpers in `src/deepzoom/scale.js` keep URL strings, pan/zoom, and `frexp` / `negLog10Abs` / `deltaDivScale` working past \(10^{-1000}\).
- See the jampary docs for mutation rules, precision, and the `Real` API.
