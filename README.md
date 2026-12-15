# DeepMandelbrot [![WebGPU](https://img.shields.io/badge/Rendering-WebGPU-E5A344?style=flat-square)](https://www.w3.org/TR/webgpu/) [![Live demo](https://img.shields.io/badge/Demo-mandelbrot.js.org-249B83?style=flat-square)](https://mandelbrot.js.org/)

**Deep-zoom Mandelbrot explorer that goes past WebGPU float exponent limits (~10⁻³⁸) and uses a fast arbitrary-precision library on the CPU for reference orbits.**

[Live demo](https://mandelbrot.js.org/) · [Source](https://github.com/munrocket/deep-mandelbrot)

<!-- ![DeepMandelbrot WebGPU Mandelbrot deep zoom explorer](public/images/icons/og-image.jpg) -->

## Features

- **Deep zoom past WebGPU float exponent limits (~10⁻³⁸)** — fast arbitrary-precision library on the CPU for reference orbits
- **WebGPU compute** — WGSL shaders for perturbation rendering (PT) with optional **BLA** skips (auto when half-width ≤ 10⁻²⁰)
- **Shareable views** — URL hashes encode centre, scale, iterations, and mode
- **Interactive controls** — pan/zoom, iteration and digit budgets, colouring modes (smooth, distance, grid, stripe)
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

- [x] BigDecimal library
- [x] WebGPU rendering
- [x] Auto iter count and precision
- [x] Perturbation theory, bivariate linear approximation
- [x] Atomic search and interior optimization
- [x] Progressive renderer and transitions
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
11. **Härkönen** — Jussi Härkönen. *On Smooth Fractal Coloring Techniques.* https://www.scribd.com/document/91355075/On-Fractal-Coloring-res
12. **Barrallo–Jones** — Javier Barrallo, Damien Jones. *Coloring algorithms for dynamical systems in the complex plane.* http://math.unipa.it/~grim/Jbarrallo.PDF
