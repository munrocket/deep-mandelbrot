# DeepMandelbrot Architecture

DeepMandelbrot combines arbitrary-precision CPU reference orbits with three specialized WebGPU compute shaders (**PT**, **BLA**, and **BQA**) and extended-exponent GPU arithmetic to explore the Mandelbrot set interactively past \(10^{-1000}\).

---

## 1. Precision Tiers (CPU Reference Orbits & Camera Math)

| Role | Precision Tier | Implementation | Active Range |
| :--- | :--- | :--- | :--- |
| Camera, URL, view offsets, digit budgets | **Unified CPU float (`float.js`)** | `src/deepzoom/float.js` unifying `double.js` (`Double`, `Triple`, `Quad`) + `fixed-point` (`mode: 'auto' \| 'double' \| 'triple' \| 'quad' \| 'fixed'`) | All depths (`< 1 ms` per view) |
| Fast CPU reference orbits & Newton nucleus refinement | **106-bit IEEE double-double** | Zero-alloc `Double` (`third_party/double.js/src/double.ts`) via `float.js` | `digits <= 26` (or forced `mode: 'double'`) |
| Mid-range CPU reference orbits & Newton nucleus refinement | **159-bit IEEE triple-double** | Zero-alloc branchless `Triple` (`third_party/double.js/src/double.ts`) via `float.js` | `26 < digits <= 41` (or forced `mode: 'triple'`) |
| Deep CPU reference orbits & Newton nucleus refinement | **212-bit IEEE quad-double** | Zero-alloc branchless `Quad` (`third_party/double.js/src/double.ts`) via `float.js` | `41 < digits <= 56` (or forced `mode: 'quad'`) |
| Ultra-deep CPU reference orbits & Newton nucleus refinement | **Limb-aligned binary fixed-point `BigInt`** | `fixed-point` (`third_party/fixed-point/src/fixed-point.ts`) via `float.js` + `reference.js` | `digits > 56` (or forced `mode: 'fixed'`) |

### Why 106-bit `Double` + 159-bit `Triple` + 212-bit `Quad` + Fixed-Point `BigInt`?
- **`digits <= 26`**: Two IEEE-754 `f64` floats `(hi, lo)` provide ~106 bits (~31.9 decimal digits) of precision. Inlining Veltkamp/Dekker/Knuth error-free transformations (EFTs) into zero-allocation `Double` ops computes 65,536 orbit iterations in ~2.5 ms in V8 without heap pressure.
- **`26 < digits <= 41`**: Three IEEE-754 `f64` floats `(x0, x1, x2)` provide ~159 bits (~47.8 decimal digits) via a fused 4-split, register-only `Triple.csqrAdd` (~5.5 ms / 65k steps — **3.4–3.8× faster** than raw `BigInt` `computeReferenceFixed`, with zero GC).
- **`41 < digits <= 56`**: Four IEEE-754 `f64` floats `(x0, x1, x2, x3)` provide ~212 bits (~63.8 decimal digits) via `Quad.csqrAdd`, faster than raw `BigInt` `computeReferenceFixed` with zero GC.
- **`digits > 56`**: Binary fixed-point `BigInt` stores `Z` scaled by `2^F` (where `F` is rounded up to a 64-bit limb multiple), avoiding decimal base-10 rounding on every Mandelbrot squaring step and scaling to arbitrary depth past \(10^{-1000}\).
- **Double-single GPU orbit packing**: Each reference point \(Z_m\) is uploaded as `vec4f(Z_hi.x, Z_hi.y, Z_lo.x, Z_lo.y)` (~48 bits of mantissa accuracy for `2·Z·δ`). At ultra-deep scales (`scale <= 1e-151`, or `tinyz=1` in the URL), near-zero reference points (`|Z_m| < 2^-124`) are packed with explicit base-2 exponents (`tiny-Z` encoding, `src/deepzoom/tinyz.wgsl.js`).

---

## 2. GPU Extended-Exponent Float Tiers

All compute shaders share a single WGSL body parameterized by `alias float = ...` from `src/deepzoom/float.wgsl.js` (`buildFloatWgsl`):

| GPU Float Tier | Representation | Active Scale Gate | Notes |
| :--- | :--- | :--- | :--- |
| **`f32`** | Native IEEE `f32` (`ARITH_F32`) | `scale >= 5e-18` (`EXTENDED_SCALE_THRESHOLD`) | Fastest path; zero exponent overhead |
| **`f32eh`** | `f32` mantissa + `f16` base-2 exponent (`ARITH_F32EH`) | `1e-151 < scale < 5e-18` (when `shader-f16` is supported) | Keeps exponent exact well below `f16` integer cliff (±2048) |
| **`f32ei`** | `f32` mantissa + `i32` base-2 exponent (`ARITH_F32EI`) | `scale <= 1e-151` (`F32EI_DEPTH_THRESHOLD`), sub-`f64`, no `f16`, or `tiny-Z` | Handles scales past \(10^{-1000}\) and tiny-Z orbits |

URL `#fgpu=f32`, `#fgpu=f32eh`, or `#fgpu=f32ei` pins that tier. Omitting `fgpu=` keeps the auto gates above.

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
  - `[67]` `maxPackedR²` as monotonic `r2_key` `u32` (exact early-out across `f32`/`f32eh`/`f32ei`)
- **Monotonic `r2_key`**: `((e2 + 32768) << 16) | mant16` encodes \(r^2 = m \cdot 2^{e_2}\) rounded conservatively downward into an unsigned 32-bit integer covering \(2^{-32767} \dots 2^{32766}\). GPU tests `delta_key < r2_key` with one unsigned integer comparison.

### Validity Radii
- **Linear BLA (`buildBLA`)**:
  - Level 0: \(A = 2 Z_i\), \(B = 1\), \(R = \varepsilon |A| - |c| / |A|\) (\(\varepsilon = 2^{-24}\)).
  - Merge \(y \circ x\): \(A_z = A_y A_x\), \(B_z = A_y B_x + B_y\), \(R_z = \max\bigl(0, \min(R_x, (R_y - |B_x||c|) / |A_x|)\bigr)\).
- **Quadratic BQA (`buildBQA`)**:
  - Level 0: \(A = 2 Z_i\), \(B = 1\), \(Q = 1\), \(R = 0.125 |A| - |c| / |A|\) (exact 1-step quadratic, ~\(2^{21}\times\) wider base radius).
  - Merge \(y \circ x\): \(A_z = A_y A_x\), \(B_z = A_y B_x + B_y\), \(Q_z = A_y Q_x + Q_y A_x^2\).
  - Enforces \(|Q_x \delta^2| \le 0.125 |A_x \delta|\), child validity \(|\delta_{\text{mid}}| + |B_x||c| \le R_y\), and cubic truncation \(|2 Q_y A_x Q_x \delta^3| \le \varepsilon |A_y A_x \delta|\). Falls back cleanly to linear (`Q = 0`) if \(|Q_z| > 10^{14}\).

---

## 4. Automatic Tiered Algo Selection & URL Forcing

Implemented in `autoAlgoForView(hx, imax)` (`src/deepzoom/index.js`) and `src/deepzoom/urlAim.js`:

```
URL hash has explicit `algo=`?
  ├─ YES (#algo=pt | #algo=bla | #algo=bqa) → pin exact algo and preserve `algo=` in URL
  └─ NO  (default auto algo; `algo=` is OMITTED from URL)
        ├─ scale <= 1e-151 (or sub-f64)                      → BLA (24 B linear; Q saturates at ultra-deep skips)
        ├─ scale <= 1e-20  OR  (imax >= 100k & scale <= 1e-10) → BQA (32 B quadratic; 1000–2300× wider radii)
        └─ otherwise                                         → PT  (zero skip-table overhead)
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
   - Run Newton–Raphson on \(f_c^P(0) = 0\) (`refinePeriodicNucleusDD` via `Double` for `digits <= 26`; `refinePeriodicNucleusTD` via `Triple` for `26 < digits <= 41`; `refinePeriodicNucleusQD` via `Quad` for `41 < digits <= 56`; `refinePeriodicNucleusFixed` for `56 < digits <= 160`) across the strongest candidate periods. Period is limited only by \(P \le \lfloor maxIters / 2 \rfloor\).
   - **Converges in view** (`|Z_P| < min(1e-22, viewR * 1e-4)`): lock in the periodic nucleus (`M = P`, `periodic = true`, exact `Z_P = 0` wrap — eliminating multi-million-step orbit computation and enabling instant full-period BQA/BLA skips).
   - **Diverges (chaos / filament)**: fall back directly to the raw winning scout coordinate and pass its already-computed probe orbit to `prepareView` (`extendReference`), incurring zero wasted CPU orbit steps.

Export mode (`?export=lognu`) disables GPU scouting for deterministic fixture captures and probes the viewport center directly.

---

## 7. Unified `double.js` & `fixed-point` Stack (`third_party/`)

All three CPU float classes — `Double` (106-bit) and `Triple` (159-bit) in `third_party/double.js/src/double.ts`, and `FixedPoint` in `third_party/fixed-point/src/fixed-point.ts` — expose an identical modern API with zero backwards-compatibility bloat:

- **Zero-allocation static ops** (`out` defaults to `X` for in-place mutation, or pass a separate `out` for 3-address zero-alloc execution; all factories, EFTs, `frexp`, `toParts`, and instance methods also accept optional `out`, and constants are frozen singletons):
  `add`, `sub`, `mul`, `div`, `add1`, `sub1`, `mul1`, `div1`, `abs`, `neg`, `inv`, `sqr`, `sqrt`, `mulPow2`, `powN`, `csqrAdd(zx, zy, cx, cy)` (2-split Dekker in `Double`, 4-split register-only in `Triple`, 2-mul Karatsuba in `FixedPoint`), plus comparisons (`isZero`, `cmp`, `eq`, `ne`, `gt`, `lt`, `ge`, `le`).
- **Non-mutating instance wrappers** with identical method names (`add`, `sub`, `mul`, `div`, `abs`, `neg`, `inv`, `sqr`, `sqrt`, `mulPow2`, `powN`, comparisons; pass `out` for zero allocations).
- **Direct binary interop & deep-zoom utilities**:
  - `Double.fromFixedPoint(fp)`, `Triple.fromFixedPoint(fp)`, `FixedPoint.fromDouble(d)`, and `FixedPoint.fromTriple(t)` convert exact 106/159-bit values directly via IEEE-754 bit extraction with zero decimal string round-trips.
  - `frexp()`, `log10Abs()`, `negLog10Abs()`, `deltaDivScale(a, b, scaleM, scaleE)` work cleanly past \(10^{-1000}\).
  - `FixedPoint` provides 64-bit limb-aligned `bitsForDigits`, memoized `shiftFor` / `drop64For`, fast top-limb `binToNumber`, direct round-half-even `toString` / `toScientific` formatting, and significant-digit camera helpers (`roundToDigits`, `trimToDigits`, `addRounded`, `subRounded`, `mulRounded`, `divRounded`).
