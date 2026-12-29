# DeepMandelbrot [![WebGPU](https://img.shields.io/badge/Rendering-WebGPU-E5A344?style=flat-square)](https://www.w3.org/TR/webgpu/) [![Live demo](https://img.shields.io/badge/Demo-mandelbrot.js.org-249B83?style=flat-square)](https://mandelbrot.js.org/)

**Deep-zoom Mandelbrot explorer diving past 10⁻⁵⁰⁰ with WebGPU shaders, fast perturbation acceleration, and arbitrary-precision CPU orbits.**

[Live demo](https://mandelbrot.js.org/) · [Source](https://github.com/munrocket/deep-mandelbrot)

<!-- ![DeepMandelbrot WebGPU Mandelbrot deep zoom explorer](public/images/icons/og-image.jpg) -->

## Features

- **Deep zoom to 10⁻⁵⁰⁰ and beyond** — extended-exponent WebGPU shaders (`f32`, `f32e` + `tiny-Z`) paired with fast arbitrary-precision CPU reference orbits
- **Three dedicated WebGPU compute shaders (`PT`, `BLA`, `BQA`)** — automatic tiered selection (`PT` shallow, 32 B quadratic `BQA` mid-deep / high-iter, 24 B linear `BLA` ultra-deep) with unified Zhuoran rebasing and optional URL `#algo=pt|bla|bqa` override
- **Hybrid GPU scout + periodic nucleus detection** — coarse GPU scout finds the deepest pixel, running-minimum period detection + Newton refinement locks exact `Z_P = 0` minibrot nuclei (with zero-waste fallback to the raw scout orbit)
- **[jampary](https://github.com/munrocket/jampary) CPU arithmetic** — one `Real` API for camera math and arbitrary-precision reference orbits, including scales past \(10^{-1000}\)
- **Shareable views** — URL hashes encode centre, scale, iterations, and optional forced algo / GPU float (`#algo=pt|bla|bqa`, `#fgpu=f32|f32e`; auto keeps URLs clean)
- **Interactive controls** — pan/zoom, iteration and digit budgets, colouring modes (smooth, lollipop, grid, distance, stripe)
- **Installable PWA** — runs locally in a WebGPU-capable browser

## How it works

At shallow scales the explorer runs pure perturbation (`PT`). At deeper scales or high iteration counts it:

1. Finds the deepest reference point via **coarse GPU scouting**, detects running-minimum periods, and refines exact **periodic nuclei** via Newton–Raphson (falling back to the raw scout orbit on filaments)
2. Computes the reference orbit on the CPU with **jampary** `Real` arithmetic at the view’s digit budget
3. Renders the frame on the GPU using the dedicated **BQA** (32 B quadratic skip) or **BLA** (24 B linear skip) shader with unified **Zhuoran rebasing** (1 exact PT step at `m = 0` → `m = 1` after every rebase)

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full technical reference (CPU `Real` math, GPU float tiers, skip-table buffer layouts, rebasing invariants, and the hybrid scout workflow).

## Develop & deploy

```bash
npm run dev      # local HTTPS + live reload
npm run build    # rollup → public/build
npm run start    # HTTPS static server (https://localhost:8443)
npm run deploy   # make-screenshots if timings.json is not in HEAD, then build + gh-pages
npm run deploy:commit -- HEAD          # deploy exact commit, leave this folder as-is
npm run deploy:commit -- 7aa3274       # deploy that revision from a temp worktree
```

## Paper

The BQA technical report lives in `docs/bqa-paper.tex` and compiles to `docs/bqa-paper.pdf`:

```bash
npm run paper        # one-shot build
npm run paper:watch  # rebuild on .tex change
```

The build script auto-detects `latexmk`, `pdflatex`, `xelatex`, `lualatex`, or `tectonic`. If none is installed it prints install instructions and exits non-zero. Auxiliary files are cleaned up after a successful build; set `LATEX_KEEP_AUX=1` to keep them.

## CI/AI harness

```bash
npm run make-screenshots # capture goldens
npm run make-screenshots -- --algo=all  # BQA + BLA + PT goldens per fixture
npm run test:e2e         # regression test and BLA↔PT compare
npm run test:algos       # compare every golden algo against PT
npm run test:bla         # BLA↔PT compare only (no recapture)
npm run test:cpu         # compare goldens to CPU BD oracle
```

Needs a browser with [WebGPU](https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API) support. Fixture capture and golden checks: [`test/README.md`](test/README.md).

## Roadmap

- [x] WebGPU rendering
- [x] Perturbation theory (PT), bivariate linear approximation (BLA)
- [x] Scouts with periodic nucleus detection
- [x] Progressive renderer and interior optimization
- [x] Own arbitrary precision library ([Jampary](https://github.com/munrocket/jampary))
- [x] Own reduced bivariate quadratic approximation ([BQA](https://github.com/munrocket/deep-mandelbrot/blob/main/docs/bqa-paper.pdf))
- [x] Coarse escape-tail iteration tuner
- [x] Hitchhiker's guide
- [ ] Better coloring
- [ ] Update og images

## References

Short names in parentheses are what the code comments cite.

1. **Dawson** — Bruce Dawson. *Faster Fractals Through Algebra*. https://randomascii.wordpress.com/2011/08/13/faster-fractals-through-algebra/
2. **Martin** — K.I. Martin. *Superfractalthing math.* http://www.superfractalthing.co.nf/sft_maths.pdf
3. **Thompson BLA** — Phil Thompson. *Faster Mandelbrot Set Rendering with BLA: Bivariate Linear Approximation.* https://philthompson.me/2023/Faster-Mandelbrot-Set-Rendering-with-BLA-Bivariate-Linear-Approximation.html
4. **Heiland-Allen Mandelbrot** — Claude Heiland-Allen. *The Mandelbrot Set* (algorithms hub). https://mathr.co.uk/web/mandelbrot.html
5. **Very Plotter** — Phil Thompson. *Very Plotter* (browser Mandelbrot; scale-based auto-BLA). https://philthompson.me/very-plotter/
6. **Heiland-Allen DE** — Claude Heiland-Allen. *Adaptive super-sampling using distance estimate.* http://mathr.co.uk/blog/2014-11-22_adaptive_supersampling_using_distance_estimate.html
7. **Heiland-Allen iters** — Claude Heiland-Allen. *Iteration count vs distance estimate* (antenna lower bound). https://mathr.co.uk/web/m-iteration-count-vs-distance-estimate.html
8. **Heiland-Allen precision** — Claude Heiland-Allen. *Reliable Mandelbrot* (precision vs zoom). https://mathr.co.uk/web/m-reliable.html
9. **Mu-Ency** — Robert P. Munafo. *Exploring the Mandelbrot Set*. https://mrob.com/pub/muency/exploring.html
10. **Cheritat** — Arnaud Chéritat. *Mandelbrot set.* https://www.math.univ-toulouse.fr/~cheritat/wiki-draw/index.php/Mandelbrot_set
11. **Härkönen** — Jussi Härkönen. *On Smooth Fractal Coloring Techniques.* https://tralomine.gay/mandel/on_fractal_coloring_techniques(lo-res).pdf
12. **Barrallo–Jones** — Javier Barrallo, Damien Jones. *Coloring algorithms for dynamical systems in the complex plane.* http://math.unipa.it/~grim/Jbarrallo.PDF
