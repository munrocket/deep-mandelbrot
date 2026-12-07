# DeepMandelbrot

Deep mandelbrot explorer. Site: https://deep-mandelbrot.js.org/

### 2do

- [x] Deep zoom with BigDecimal reference orbit
- [x] WebGPU rendering
- [ ] High pression perturbation
- [ ] Rebasing + BLA

### Develop

```bash
npm install
npm run build
npm start
```

Watch mode: `npm run dev`

`public/` is the site root (HTML, SW, icons, `CNAME`). Rollup writes `public/build/bundle.js` + `bundle.css` from Svelte (gitignored). Deploy: `npm run deploy`.

Dev/start serve **HTTPS** on port `8443` so WebGPU works on phones over LAN.

On this Mac, install a temporary trusted CA once:

```bash
brew install mkcert nss
mkcert -install
```

Then restart `npm run dev` and open `https://localhost:8443` (padlock should be OK). Certs live in `.certs/` and regenerate when your LAN IP changes.

**Phone:** still needs the mkcert root CA installed once (`mkcert -CAROOT` → copy `rootCA.pem` to the device and trust it), or tap through the warning — HTTPS alone is enough for WebGPU after you proceed.

### References

1. Bruce Dawson. *Faster Fractals Through Algebra*. [[url](https://randomascii.wordpress.com/2011/08/13/faster-fractals-through-algebra/)]
2. Jussi Harkonen. *On Smooth Fractal Coloring Techniques*. [[pdf](http://jussiharkonen.com/files/on_fractal_coloring_techniques(lo-res).pdf)]
3. Javier Barrallo, Damien Jones. *Coloring algorithms for dynamical systems in the complex plane*. [[pdf](http://math.unipa.it/~grim/Jbarrallo.PDF)]
4. K.I. Martin. *Superfractalthing math.* [[pdf](http://www.superfractalthing.co.nf/sft_maths.pdf)]
5. Robert Munafo. *Speed Improvements* [[url](https://mrob.com/pub/muency/speedimprovements.html)]
6. Claude Heiland-Allen. *Adaptive super-sampling using distance estimate.* [[url](http://mathr.co.uk/blog/2014-11-22_adaptive_supersampling_using_distance_estimate.html)]
7. Arnaud Cheritat. *Mandelbrot set* [[url](https://www.math.univ-toulouse.fr/~cheritat/wiki-draw/index.php/Mandelbrot_set)]
8. Heinz-Otto Peitgen, Dietmar Saupe, Benoit Mandelbrot etc. *The Science of Fractal Images.* Appendix D.

[//]: # "*Numerical Methods for Finding Periodic Orbits* [[url](http://www.scholarpedia.org/article/Periodic_orbit#Numerical_Methods_for_Finding_Periodic_Orbits)]"
[//]: # "*Practical interior distance rendering* http://mathr.co.uk/blog/2014-11-02_practical_interior_distance_rendering.html"
[//]: # "https://mathr.co.uk/mandelbrot/book-draft-2017-11-10.pdf"
[//]: # "http://roy.red/fractal-droste-images-.html#fractal-droste-images"
[//]: # "http://ibiblio.org/e-notes/MSet/ru/cont_r.htm"
[//]: # " Posible coloring: gaussian integer distance
          Intresting modifications:
            drop: z -> z^2 + 1/c
            eye: z -> z^3 + 1/c
            circle: z -> z^2 + 1/c - 1
            stripe: z -> z^2 + 1/(conj(c) - 0.5) - 3/4
            mandelpinski: julia z -> z^4 - 0.1/z^4"
