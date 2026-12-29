/**
 * Coarse escape-tail iteration tuner for minimal maxIters.
 *
 * Instead of blind scale-only power laws (which overshoot by 500× on fast deep
 * filaments and undershoot by 100× on deep minibrots) or f64-only CPU probe grids
 * (which die past 1e-12), this module computes the minimal iteration budget N*
 * for visual convergence at ANY depth (10^0 → 10^-1000) directly from the
 * stride-16 GPU coarse pass (`~4,000–8,000` perturbation+BQA/BLA samples):
 *
 *   1. Physical lower-bound seed (`initialProbeBudget`):
 *      Uses only the Heiland–Allen antenna lower bound log4(48 / ΔC) so cold
 *      starts never waste millions of CPU iterations on fast deep exteriors.
 *
 *   2. Interior-invariant escape-density differentiation:
 *      Since survival S(t) = I_∞ + S_ext(t), differentiating via upper density
 *      bins f(t) = -S'(t) cancels the unknown true interior fraction I_∞ identically.
 *
 *   3. Exact regime solver (`analyzeCoarseEscape`):
 *      - Pure exterior (0% black): shrinks N* to ν_max + sub-grid Lipschitz margin.
 *      - Converged interior (quiet top bin & cool 2D boundary fringe): shrinks N*
 *        to the exact empirical upper-tail quantile losing <= ε_vis pixels.
 *      - Decaying tail (W2 < W1): fits exponential (Misiurewicz / smooth hyperbolic)
 *        and Pareto power-law (parabolic cusp) survival tails in closed form to jump
 *        directly to N* where remaining false-black mass <= ε_vis.
 *      - Rising wave (W2 >= W1): jumps decisively until the escape wave peaks.
 *      - Pure interior (100% black + Fatou attracting multiplier |λ| < 1): stops
 *        immediately at minimal budget without fruitless doubling.
 */
import { negLog10Abs } from './scale.js';

/** Target false-black exterior pixel fraction (0.5% visual tolerance). */
export const DEFAULT_VISUAL_EPS = 0.005;
/** Hard safety ceiling for automatic refinement (user +/URL iters= can still exceed). */
export const MAX_AUTO_ITERS = 128000000;
/** Maximum coarse-pass calibration hops per frame. */
export const MAX_REFINE_HOPS = 8;

const LOG10_4 = Math.log10(4);
const LOG10_48 = Math.log10(48);

/**
 * Heiland–Allen antenna physical lower bound: ceil(log4(48 / ΔC)) where ΔC = 2|hx|/P.
 * True mathematical lower bound for resolving boundary detail at pixel spacing ΔC.
 */
export function antennaLowerBound(hx, pixels = 1024) {
  const lg = negLog10Abs(hx);
  if (lg == null || !Number.isFinite(lg)) return 64;
  const P = Math.max(1, Number(pixels) || 1024);
  const negLog10Dc = lg + Math.log10(P / 2);
  return Math.max(64, Math.ceil((LOG10_48 + negLog10Dc) / LOG10_4));
}

/**
 * Fast O(1) initial probe budget before the stride-16 GPU pass calibrates exact N*.
 *
 * - Warm start (zooming/panning from a previously converged `seedIters`): anchors near
 *   `seedIters` (or 0.75× on zoom-out) so the coarse escape-tail iteration tuner converges in 0–1 hops.
 * - Cold start (no `seedIters`): uses a lightweight multiple of the physical antenna
 *   lower bound (2k–32k), letting Phase 1 (reference escape/periodicity) + Phase 2
 *   (coarse escape-tail iteration tuner) determine the true minimal N* without ever
 *   blindly burning millions of iterations on a 16k-iter deep view.
 */
export function initialProbeBudget(hx, opts = {}) {
  const minIters = Math.max(256, (opts.minIters != null ? opts.minIters : 2048) | 0);
  const maxIters = opts.maxIters != null ? opts.maxIters : MAX_AUTO_ITERS;
  const pixels = opts.pixels != null ? opts.pixels : 1024;
  const antenna = antennaLowerBound(hx, pixels);

  const seed = opts.seedIters > 0 ? Math.floor(opts.seedIters) : 0;
  const peak = opts.peakHint > 0 && Number.isFinite(opts.peakHint) ? Math.floor(opts.peakHint) : 0;

  let n;
  if (seed > 0) {
    const scaleFactor = opts.zoomOut ? 0.75 : 1.0;
    n = Math.max(minIters, antenna * 4, Math.round(seed * scaleFactor));
  } else {
    // Cold start: fast probe cap (4096 at shallow/mid depth, up to 32768 at e1000).
    n = Math.max(minIters, Math.min(32768, Math.max(4096, antenna * 16)));
  }
  if (peak > 0) {
    n = Math.max(n, Math.ceil(peak * 1.2));
  }
  const effectiveMax = Math.max(maxIters, seed);
  return Math.max(minIters, Math.min(effectiveMax, Math.floor(n)));
}

/**
 * Extract per-pixel escape mask and continuous dwell ν from a `readCoarse16()` capture.
 * Uses `exit >= 0.5` (channel .g) as the authoritative escaped flag so f16 quantization
 * near N never misclassifies an escaped pixel as interior.
 */
export function extractCoarseEscape(coarse, currentN) {
  const width = Math.max(0, coarse.width | 0);
  const height = Math.max(0, coarse.height | 0);
  const K = width * height;
  const data = coarse.data;
  const coloring = coarse.coloring || 'smooth';

  // smooth, lollipop, grid store lognu in .r (ch 0); tiling stores lognu in .a (ch 3).
  const lognuCh = coloring === 'tiling'
    ? 3
    : (coloring === 'smooth' || coloring === 'lollipop' || coloring === 'grid' ? 0 : -1);
  const isDistance = coloring === 'distance';

  const escaped = new Uint8Array(K);
  const nu = lognuCh >= 0 ? new Float64Array(K) : null;
  const logd = isDistance ? new Float32Array(K) : null;

  for (let i = 0; i < K; i++) {
    const o = i * 4;
    const ex = data[o + 1] >= 0.5;
    if (!ex) continue;
    escaped[i] = 1;
    if (nu) {
      const ln = data[o + lognuCh];
      if (Number.isFinite(ln) && ln > 0) {
        const val = Math.exp(ln * 0.2) - 1;
        nu[i] = Number.isFinite(val) && val > 0 ? Math.min(currentN, val) : 1;
      } else {
        nu[i] = 1;
      }
    } else if (logd) {
      logd[i] = data[o];
    }
  }

  return { width, height, K, escaped, nu, logd, hasLognu: lognuCh >= 0, isDistance };
}

/**
 * Find the best unescaped coarse pixel to re-center the reference orbit on when
 * growing past an escaped reference: picks an unescaped pixel with the highest count
 * of unescaped 8-neighbors (preferring the interior core of the largest black blob).
 */
function pickDeepestBlackPixel(escaped, w, h) {
  let bestIdx = -1;
  let bestScore = -1;
  const cx = (w - 1) * 0.5;
  const cy = (h - 1) * 0.5;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const idx = row + x;
      if (escaped[idx]) continue;
      let blackNb = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= h) continue;
        const nrow = ny * w;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = x + dx;
          if (nx >= 0 && nx < w && !escaped[nrow + nx]) blackNb++;
        }
      }
      // Break ties toward viewport center for tighter perturbation deltas.
      const dist2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
      const score = blackNb * 10000 - dist2;
      if (score > bestScore) {
        bestScore = score;
        bestIdx = idx;
      }
    }
  }
  return bestIdx;
}

/**
 * Analyze the stride-16 coarse G-buffer and compute the minimal visually converged N*.
 *
 * @param {{ width: number, height: number, data: Float32Array, coloring?: string }} coarse
 * @param {number} currentN iteration cutoff used for this coarse pass
 * @param {{
 *   epsVis?: number,
 *   minIters?: number,
 *   maxIters?: number,
 *   refMeta?: { M?: number, periodic?: boolean, escaped?: boolean, attracting?: boolean, attractingPeriod?: number } | null,
 *   hop?: number,
 * }} [opts]
 * @returns {{
 *   status: 'ok' | 'shrink' | 'grow' | 'all-black-interior',
 *   targetN: number,
 *   estFalseFrac: number,
 *   rimPileup: number,
 *   unescapedFrac: number,
 *   bestBlackIdx: number,
 *   mode: string,
 * }}
 */
export function analyzeCoarseEscape(coarse, currentN, opts = {}) {
  const N = Math.max(1, Math.floor(Number(currentN) || 0));
  const epsVis = opts.epsVis != null ? opts.epsVis : DEFAULT_VISUAL_EPS;
  const minIters = Math.max(256, (opts.minIters != null ? opts.minIters : 2048) | 0);
  const maxIters = opts.maxIters != null ? opts.maxIters : MAX_AUTO_ITERS;
  const refMeta = opts.refMeta || null;
  const hop = opts.hop | 0;

  const { width: w, height: h, K, escaped, nu, logd, hasLognu, isDistance } =
    extractCoarseEscape(coarse, N);
  if (K === 0) {
    return {
      status: 'ok',
      targetN: Math.max(minIters, N),
      estFalseFrac: 0,
      rimPileup: 0,
      unescapedFrac: 0,
      bestBlackIdx: -1,
      mode: 'empty',
    };
  }

  let escapedCount = 0;
  for (let i = 0; i < K; i++) {
    if (escaped[i]) escapedCount++;
  }
  const unescapedCount = K - escapedCount;
  const unescapedFrac = unescapedCount / K;
  const bestBlackIdx = unescapedCount > 0 ? pickDeepestBlackPixel(escaped, w, h) : -1;

  // ── REGIME B: 100% black (zero coarse pixels escaped) ─────────────────────
  if (escapedCount === 0) {
    // Fatou multiplier / periodic nucleus lock → proven true interior!
    if (refMeta && (refMeta.attracting || refMeta.periodic)) {
      const p = Math.max(1, (refMeta.attractingPeriod || refMeta.M || 1) | 0);
      const interiorDone = N >= Math.max(minIters, p * 64)
        || (hop >= 2 && N >= Math.max(minIters, p * 16));
      if (interiorDone) {
        const cleanN = Math.max(minIters, Math.min(N, p * 16));
        return {
          status: 'all-black-interior',
          targetN: cleanN,
          estFalseFrac: 0,
          rimPileup: 0,
          unescapedFrac: 1,
          bestBlackIdx,
          mode: 'pure-interior',
        };
      }
    }
    if (N >= maxIters || hop >= MAX_REFINE_HOPS) {
      return {
        status: 'ok',
        targetN: Math.min(maxIters, Math.max(minIters, N)),
        estFalseFrac: 1,
        rimPileup: 1,
        unescapedFrac: 1,
        bestBlackIdx,
        mode: 'all-black-cap',
      };
    }
    // Jump 8× on the first all-black probe (4k→32k still runs table-free PT)
    // and 12× thereafter so ultra-deep views reach the escape wave in 3–4 hops.
    const jump = hop === 0 ? 8 : 12;
    return {
      status: 'grow',
      targetN: Math.min(maxIters, Math.ceil(N * jump)),
      estFalseFrac: 1,
      rimPileup: 1,
      unescapedFrac: 1,
      bestBlackIdx,
      mode: 'all-black',
    };
  }

  // ── Fallback for non-lognu colorings (distance / stripe) ──────────────────
  if (!hasLognu) {
    if (unescapedCount === 0) {
      return {
        status: 'ok',
        targetN: Math.max(minIters, N),
        estFalseFrac: 0,
        rimPileup: 0,
        unescapedFrac: 0,
        bestBlackIdx: -1,
        mode: 'exit-only-ext',
      };
    }
    if (isDistance && logd && N < maxIters && hop < MAX_REFINE_HOPS) {
      // GPU DE filament check: escaped pixels touching black with d < 0.6 px.
      let rimTotal = 0;
      let rimClose = 0;
      for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = 0; x < w; x++) {
          const idx = row + x;
          if (!escaped[idx]) continue;
          const touchesBlack =
            (x + 1 < w && !escaped[idx + 1])
            || (x > 0 && !escaped[idx - 1])
            || (y + 1 < h && !escaped[idx + w])
            || (y > 0 && !escaped[idx - w]);
          if (touchesBlack) {
            rimTotal++;
            if (logd[idx] < -0.5) rimClose++;
          }
        }
      }
      const closeFrac = rimTotal > 0 ? rimClose / rimTotal : 0;
      if (closeFrac > 0.45 && unescapedFrac > epsVis * 2) {
        return {
          status: 'grow',
          targetN: Math.min(maxIters, Math.ceil(N * 2)),
          estFalseFrac: unescapedFrac * closeFrac,
          rimPileup: closeFrac,
          unescapedFrac,
          bestBlackIdx,
          mode: 'de-rim',
        };
      }
    }
    return {
      status: 'ok',
      targetN: Math.max(minIters, N),
      estFalseFrac: 0,
      rimPileup: 0,
      unescapedFrac,
      bestBlackIdx,
      mode: 'exit-only-ok',
    };
  }

  // ── Full coarse escape-tail iteration tuner analysis ─
  const escapedVals = new Float64Array(escapedCount);
  let k = 0;
  let maxGrad = 0;
  let rimTotal = 0;
  let rimHot = 0;
  const hotThresh = N * 0.85;

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const idx = row + x;
      if (!escaped[idx]) continue;
      const v = nu[idx];
      escapedVals[k++] = v;

      let touchesBlack = false;
      if (x + 1 < w) {
        if (escaped[idx + 1]) {
          const d = Math.abs(v - nu[idx + 1]);
          if (d > maxGrad) maxGrad = d;
        } else {
          touchesBlack = true;
        }
      }
      if (x > 0 && !escaped[idx - 1]) touchesBlack = true;
      if (y + 1 < h) {
        if (escaped[idx + w]) {
          const d = Math.abs(v - nu[idx + w]);
          if (d > maxGrad) maxGrad = d;
        } else {
          touchesBlack = true;
        }
      }
      if (y > 0 && !escaped[idx - w]) touchesBlack = true;
      if (touchesBlack) {
        rimTotal++;
        if (v >= hotThresh) rimHot++;
      }
    }
  }

  escapedVals.sort();
  const m = escapedCount;
  const nuMed = escapedVals[(m * 0.5) | 0];
  const nu95 = escapedVals[Math.min(m - 1, Math.floor(m * 0.95))];
  const nuMax = escapedVals[m - 1];
  const rimPileup = rimTotal > 0 ? rimHot / rimTotal : 0;

  // ── REGIME A: Pure exterior (0% black) → shrink to exact minimal N* ───────
  if (unescapedCount === 0) {
    const spread = Math.max(nuMax - nu95, maxGrad * 0.45);
    const minimalN = Math.max(
      minIters,
      Math.ceil(Math.max(nuMax * 1.07, nuMax + 1.15 * spread)),
    );
    const targetN = Math.min(maxIters, minimalN);
    return {
      status: targetN < N * 0.94 ? 'shrink' : 'ok',
      targetN: targetN < N * 0.94 ? targetN : Math.min(N, targetN),
      estFalseFrac: 0,
      rimPileup: 0,
      unescapedFrac: 0,
      bestBlackIdx: -1,
      mode: 'compact-ext',
    };
  }

  // ── REGIME C: Mixed view (exterior + black) ───────────────────────────────
  // Differentiate survival via 3 consecutive equal-width upper bins on [N-3Δ, N].
  // True interior I_∞ cancels identically because interior pixels never escape.
  const activeSpan = Math.max(N - nuMed, N * 0.30);
  const delta = Math.max(1, Math.min(N * 0.25, activeSpan / 3));
  const b0 = N - 3 * delta;
  const b1 = N - 2 * delta;
  const b2 = N - delta;
  let c0 = 0;
  let c1 = 0;
  let c2 = 0;
  for (let i = m - 1; i >= 0; i--) {
    const v = escapedVals[i];
    if (v <= b0) break;
    if (v > b2) c2++;
    else if (v > b1) c1++;
    else c0++;
  }
  const W0 = c0 / K;
  const W1 = c1 / K;
  const W2 = c2 / K;

  // Sub-case C1: Quiet cutoff + cool boundary rim → converged true interior!
  if (W2 <= epsVis * 0.45 && rimPileup < 0.25) {
    const drop = Math.max(0, Math.floor(K * epsVis * 0.5));
    const qVal = escapedVals[Math.max(0, m - 1 - drop)];
    const minimalN = Math.max(minIters, Math.ceil(qVal * 1.06));
    const targetN = Math.min(maxIters, minimalN);
    return {
      status: targetN < N * 0.94 ? 'shrink' : 'ok',
      targetN: targetN < N * 0.94 ? targetN : N,
      estFalseFrac: W2 * 0.5,
      rimPileup,
      unescapedFrac,
      bestBlackIdx,
      mode: 'converged-int',
    };
  }

  // Stop growing if cap or hop limit reached.
  if (N >= maxIters || hop >= MAX_REFINE_HOPS) {
    return {
      status: 'ok',
      targetN: Math.min(maxIters, Math.max(minIters, N)),
      estFalseFrac: Math.min(unescapedFrac, W2 * 2),
      rimPileup,
      unescapedFrac,
      bestBlackIdx,
      mode: 'cap-stop',
    };
  }

  // Sub-case C2: Dual Linear + Logarithmic Tail-Extinction Fit (W2 < W1).
  // Arithmetic bins (W1, W2) are exact for exponential tails f(t) = A·exp(-αt);
  // geometric bins (G1, G2) on [N/β², N/β], [N/β, N] are exact for Pareto power-law
  // tails f(t) = A·t^(-γ-1) (parabolic cusps / minibrot rims). Both have the exact
  // interior-invariant geometric-series remainder B2² / (B1 - B2)!
  if (W2 < W1 && W2 > 0) {
    const r = W2 / W1;
    // Exponential tail: f(t) = A·exp(-α·t)
    const epsExp = W2 * (r / Math.max(1e-6, 1 - r));
    const alpha = Math.log(1 / r) / delta;
    const nExp = epsExp > epsVis ? N + Math.log(epsExp / epsVis) / alpha : N;

    let estFalse = epsExp;
    let target = nExp;
    let mode = 'exp-tail';

    // Exact shift-invariant geometric-bin Pareto fit in excess dwell u = t - t0.
    // Every deep zoom shares a deterministic renormalization transit floor t0 ≈ ν_med;
    // the self-similar fractal tail obeys S_ext(t0 + u) ∝ u^(-γ) in excess dwell u.
    // On geometric excess bins [U/β², U/β] and [U/β, U], G2/G1 = β^(-γ) identically
    // and the exact remaining tail above N is G2² / (G1 - G2).
    const BETA = 1.6;
    const t0 = nuMed;
    const U = N - t0;
    if (U > 64) {
      const gLo1 = t0 + U / (BETA * BETA);
      const gLo2 = t0 + U / BETA;
      let gc1 = 0;
      let gc2 = 0;
      for (let i = m - 1; i >= 0; i--) {
        const v = escapedVals[i];
        if (v <= gLo1) break;
        if (v > gLo2) gc2++;
        else gc1++;
      }
      if (gc2 >= 3 && gc1 > gc2) {
        const G1 = gc1 / K;
        const G2 = gc2 / K;
        const rGeo = G2 / G1; // = β^(-γ)
        // Mandelbrot exterior tails satisfy γ >= 1 (parabolic cusps ~1, smooth ~2);
        // clamping γ >= 1.0 keeps cusps exact while preventing noisy 4× explosions.
        const gamma = Math.max(1.0, Math.min(5.0, Math.log(1 / rGeo) / Math.log(BETA)));
        const epsPow = G2 * (rGeo / Math.max(1e-6, 1 - rGeo));
        // Only adopt Pareto when the shifted tail actually decelerates vs exponential
        // (i.e. Pareto remainder exceeds exponential remainder and γ < 4).
        if (epsPow > estFalse * 1.15 && gamma < 4.0) {
          estFalse = epsPow;
          if (epsPow > epsVis) {
            target = t0 + U * Math.pow(epsPow / epsVis, 1 / gamma);
            mode = `power-tail(g=${gamma.toFixed(1)})`;
          }
        }
      }
    }

    if (estFalse <= epsVis && rimPileup < 0.65) {
      return {
        status: 'ok',
        targetN: Math.max(minIters, N),
        estFalseFrac: estFalse,
        rimPileup,
        unescapedFrac,
        bestBlackIdx,
        mode: `${mode}-ok`,
      };
    }

    // Cool boundary rim (rimPileup < 0.25) means we are already near N*; cap jump
    // at 1.8× so we never overshoot 4× into multi-million-iter allocations.
    // Hot boundary cliff (rimPileup >= 0.85) with estFalse > epsVis steps at least 1.55×
    // instead of creeping 1.18× per hop when the tail estimator is conservative.
    const maxTailJump = rimPileup < 0.25 ? 1.8 : 2.5;
    const minTailStep = estFalse > epsVis
      ? (rimPileup >= 0.85 ? 1.55 : (rimPileup >= 0.65 ? 1.35 : 1.18))
      : 1.18;
    const clamped = Math.min(
      maxIters,
      Math.max(minIters, Math.ceil(Math.max(N * minTailStep, Math.min(N * maxTailJump, target)))),
    );
    return {
      status: 'grow',
      targetN: clamped,
      estFalseFrac: estFalse,
      rimPileup,
      unescapedFrac,
      bestBlackIdx,
      mode,
    };
  }

  // Sub-case C3: Localized hot filament rim with empty top bin (small cusp).
  if (W2 === 0 && rimPileup >= 0.25) {
    return {
      status: 'grow',
      targetN: Math.min(maxIters, Math.ceil(N * 1.4)),
      estFalseFrac: Math.min(unescapedFrac, epsVis * 1.5),
      rimPileup,
      unescapedFrac,
      bestBlackIdx,
      mode: 'hot-rim',
    };
  }

  // Sub-case C4: Rising or flat escape wave (W2 >= W1) → still in main exterior bulk!
  const jump = unescapedFrac > 0.7 ? 4.0 : (unescapedFrac > 0.35 ? 3.0 : (unescapedFrac > 0.15 ? 2.2 : 1.6));
  return {
    status: 'grow',
    targetN: Math.min(maxIters, Math.ceil(N * jump)),
    estFalseFrac: Math.min(unescapedFrac, Math.max(W2 * 3, epsVis * 2)),
    rimPileup,
    unescapedFrac,
    bestBlackIdx,
    mode: 'rising-wave',
  };
}
