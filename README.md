# DeepMandelbrot [![WebGPU](https://img.shields.io/badge/Rendering-WebGPU-E5A344?style=flat-square)](https://www.w3.org/TR/webgpu/) [![Live demo](https://img.shields.io/badge/Demo-mandelbrot.js.org-249B83?style=flat-square)](https://mandelbrot.js.org/)

**Deep-zoom Mandelbrot explorer that goes past WebGPU float exponent limits (~10⁻³⁸) and uses a fast arbitrary-precision library on the CPU for reference orbits.**

[Live demo](https://mandelbrot.js.org/) · [Source](https://github.com/munrocket/deep-mandelbrot)

<!-- ![DeepMandelbrot WebGPU Mandelbrot deep zoom explorer](public/images/icons/og-image.jpg) -->

## Features

- **Deep zoom past WebGPU float exponent limits (~10⁻³⁸)** — fast arbitrary-precision library on the CPU for reference orbits
- **WebGPU compute** — WGSL shaders for perturbation rendering (PT) with optional **BLA** skips (auto when half-width ≤ 10⁻²⁰)
- **Shareable views** — URL hashes encode centre, scale, iterations, and mode
- **Interactive controls** — pan/zoom, iteration and digit budgets, smooth / lolipop colouring
- **Installable PWA** — runs locally in a WebGPU-capable browser

## How it works

At shallow scales the explorer behaves like a normal Mandelbrot viewer. At deeper scales it:

1. Builds a high-precision **reference orbit** for one centre point (BigDecimal on the CPU)
2. Renders the rest of the frame as **perturbation deltas** on the GPU
3. Optionally uses **bivariate linear approximation (BLA)** to skip long stretches of the iteration when the view is deep enough (\(|h_x| \le 10^{-20}\); not merely a high iter budget)

That is the same family of techniques used by modern deep-zoom fractal software, adapted for the browser and WebGPU.

## Develop & deploy

```bash
npm run dev      # local HTTPS + live reload
npm run build    # rollup → public/build
npm run start    # HTTPS static server (https://localhost:8443)
npm run deploy   # build + gh-pages
npm run deploy:commit -- HEAD          # deploy exact commit, leave this folder as-is
npm run deploy:commit -- 7aa3274       # deploy that revision from a temp worktree
npm run deploy:commit -- HEAD --dry-run
```

## CI/AI harness

```bash
npm run make-screenshots # capture goldens
npm run test:e2e         # regression test and BLA↔PT compare
npm run test:bla         # BLA↔PT compare only (no recapture)
npm run test:cpu         # compare goldens to CPU BD oracle
```

Needs a browser with [WebGPU](https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API) support. Fixture capture and golden checks: [`test/README.md`](test/README.md).

## Roadmap

- [x] BigDecimal reference orbit
- [x] WebGPU rendering
- [x] Optimizing
- [x] Auto iter count

- [ ] New coloring

## References

1. Bruce Dawson. *Faster Fractals Through Algebra*. [[url](https://randomascii.wordpress.com/2011/08/13/faster-fractals-through-algebra/)]
2. K.I. Martin. *Superfractalthing math.* [[pdf](http://www.superfractalthing.co.nf/sft_maths.pdf)]
3. Phil Thompson *BLA guide* [[url](https://philthompson.me/2023/Faster-Mandelbrot-Set-Rendering-with-BLA-Bivariate-Linear-Approximation.html)]
4. Claude Heiland-Allen. *Adaptive super-sampling using distance estimate.* [[url](http://mathr.co.uk/blog/2014-11-22_adaptive_supersampling_using_distance_estimate.html)]
5. Arnaud Cheritat. *Mandelbrot set* [[url](https://www.math.univ-toulouse.fr/~cheritat/wiki-draw/index.php/Mandelbrot_set)]
6. Jussi Harkonen. *On Smooth Fractal Coloring Techniques*. [[pdf](https://www.scribd.com/document/91355075/On-Fractal-Coloring-res)]
7. Javier Barrallo, Damien Jones. *Coloring algorithms for dynamical systems in the complex plane*. [[pdf](http://math.unipa.it/~grim/Jbarrallo.PDF)]
