/**
 * Reference-point search and auto iteration budget for deep-zoom Mandelbrot.
 *
 * searchOrigin: probe grid → peak-iteration blob center (optional path).
 * autoIterations: scale floor + probe min/max raise (start ~2k).
 */
import {
  BD0, add, sub, mul, bd, rounding, digitsForScale, cmp, toNumber, C,
} from './bd.js';
import { itersForScale } from './reference.js';

/**
 * Sample a probe grid; return min/max iteration counts (and max excluding center).
 * @param {{ x, y, hx, hy, phi?: number }} aim
 * @param {number} maxIters
 */
export function probeIterStats(aim, maxIters, opts = {}) {
  const n = opts.grid != null ? opts.grid : 8;
  const phi = aim.phi || 0;
  const cos = Math.cos(phi);
  const sin = Math.sin(phi);
  const win = {
    x: bd(aim.x),
    y: bd(aim.y),
    hx: bd(aim.hx),
    hy: bd(aim.hy),
  };
  const dig = digitsForScale(win.hx);
  const r = rounding(dig);
  const hxN = Math.abs(toNumber(win.hx));
  const useFloat = Number.isFinite(hxN) && hxN > 1e-12;
  const cx0 = toNumber(win.x);
  const cy0 = toNumber(win.y);
  const hx = toNumber(win.hx);
  const hy = toNumber(win.hy);
  const size = n + 1;
  const mid = (size / 2) | 0;

  let nMin = -1;
  let nMax = -1;
  let nMaxExceptCenter = -1;

  for (let j = 0; j < size; j++) {
    const fy = 2 * j / n - 1;
    for (let i = 0; i < size; i++) {
      const fx = 2 * i / n - 1;
      const sample = samplePoint(win, fx, fy, cos, sin, r, useFloat, cx0, cy0, hx, hy);
      const it = useFloat
        ? probeItersF(sample.cx, sample.cy, maxIters)
        : probeItersBD(sample.Cx, sample.Cy, maxIters, r);
      if (nMin < 0 || it < nMin) nMin = it;
      if (nMax < 0 || it > nMax) nMax = it;
      const nearCenter = Math.abs(i - mid) <= 1 && Math.abs(j - mid) <= 1;
      if (!nearCenter && (nMaxExceptCenter < 0 || it > nMaxExceptCenter)) {
        nMaxExceptCenter = it;
      }
    }
  }

  if (nMin < 0) nMin = 0;
  if (nMax < 0) nMax = 0;
  if (nMaxExceptCenter < 0) nMaxExceptCenter = nMax;
  return { nMin, nMax, nMaxExceptCenter };
}

/**
 * Adjust iteration budget from previous value + probe stats + scale floor.
 * @param {{ x, y, hx, hy, phi?: number }} aim
 * @param {number} prevIters
 */
export function autoIterations(aim, prevIters = 2048, opts = {}) {
  const cap = opts.maxIters != null ? opts.maxIters : 10000000;
  const minIters = opts.minIters != null ? opts.minIters : 2048;
  const scaleFloor = itersForScale(aim.hx, { minIters, maxIters: cap });
  let n = Math.max(minIters, scaleFloor, prevIters | 0);
  const probeBudget = Math.min(cap, Math.max(n, opts.probeMax != null ? opts.probeMax : n));
  const { nMin, nMax } = probeIterStats(aim, probeBudget, opts);

  if (n < nMax) n = nMax;
  if (n < nMin + nMin + 4000) n = nMin + nMin + 6000;
  return Math.max(minIters, Math.min(cap, n | 0));
}

/**
 * @param {{ x, y, hx, hy, phi?: number }} aim
 * @param {number} maxIters  probe iteration budget
 * @returns {{ x: any, y: any, method: string, peakIters: number }}
 */
export function searchOrigin(aim, maxIters, opts = {}) {
  const repeats = opts.repeats != null ? opts.repeats : 8;
  const n = opts.grid != null ? opts.grid : 15; // n×n cells → (n+1)² samples
  const shrink = opts.shrink != null ? opts.shrink : 3;
  const phi = aim.phi || 0;
  const cos = Math.cos(phi);
  const sin = Math.sin(phi);

  // Start at image center
  let win = {
    x: bd(aim.x),
    y: bd(aim.y),
    hx: bd(aim.hx),
    hy: bd(aim.hy),
  };
  let best = C(win.x, win.y);
  let peakIters = 0;
  let method = 'center';

  for (let pass = 0; pass < repeats; pass++) {
    const dig = digitsForScale(win.hx);
    const r = rounding(dig);
    const hxN = Math.abs(toNumber(win.hx));
    // Float Mandelbrot probes are unreliable past ~1e-12.
    const useFloat = Number.isFinite(hxN) && hxN > 1e-12;

    const cx0 = toNumber(win.x);
    const cy0 = toNumber(win.y);
    const hx = toNumber(win.hx);
    const hy = toNumber(win.hy);
    const size = n + 1;
    const iters = new Int32Array(size * size);

    // Sample probe grid
    let maxFound = 0;
    let hi = 0;
    let hj = 0;
    for (let j = 0; j < size; j++) {
      const fy = 2 * j / n - 1; // j=0 top, matches canvas / getPos
      for (let i = 0; i < size; i++) {
        const fx = 2 * i / n - 1;
        const sample = samplePoint(win, fx, fy, cos, sin, r, useFloat, cx0, cy0, hx, hy);
        const it = useFloat
          ? probeItersF(sample.cx, sample.cy, maxIters)
          : probeItersBD(sample.Cx, sample.Cy, maxIters, r);
        iters[j * size + i] = it;
        if (it > maxFound) {
          maxFound = it;
          hi = i;
          hj = j;
        }
      }
    }
    peakIters = maxFound;
    if (maxFound <= 0) break;

    // Peak-iteration cells → connected blob → geometric center
    const threshold = maxFound;
    const mask = new Uint8Array(size * size);
    for (let t = 0; t < mask.length; t++) {
      mask[t] = iters[t] >= threshold ? 1 : 0;
    }

    const seed = blobGeometricCenter(mask, size, hi, hj);
    best = viewToComplexBD(win, 2 * seed.i / n - 1, 2 * seed.j / n - 1, cos, sin, r);
    method = maxFound >= maxIters ? 'interior-blob' : 'peak-blob';

    // Refine search window around the candidate (multi-pass ≈ higher res).
    win = {
      x: best.x,
      y: best.y,
      hx: mul(win.hx, bd(1 / shrink), r),
      hy: mul(win.hy, bd(1 / shrink), r),
    };
  }

  return { x: best.x, y: best.y, method, peakIters };
}

/**
 * Largest connected component of the mask, then the cell that maximizes
 * the minimum run-length to the blob edge in 8 directions.
 */
function blobGeometricCenter(mask, size, fallbackI, fallbackJ) {
  const N = size * size;
  const label = new Int32Array(N);
  label.fill(-1);

  let bestLabel = -1;
  let bestCount = 0;
  let next = 0;
  const stack = [];

  // 4-connected flood fill
  for (let s = 0; s < N; s++) {
    if (!mask[s] || label[s] >= 0) continue;
    const id = next++;
    let count = 0;
    stack.length = 0;
    stack.push(s);
    label[s] = id;
    while (stack.length) {
      const t = stack.pop();
      count++;
      const i = t % size;
      const j = (t / size) | 0;
      push4(i - 1, j);
      push4(i + 1, j);
      push4(i, j - 1);
      push4(i, j + 1);
    }
    if (count > bestCount) {
      bestCount = count;
      bestLabel = id;
    }

    function push4(i, j) {
      if (i < 0 || j < 0 || i >= size || j >= size) return;
      const u = j * size + i;
      if (mask[u] && label[u] < 0) {
        label[u] = id;
        stack.push(u);
      }
    }
  }

  if (bestLabel < 0) {
    return { i: fallbackI, j: fallbackJ };
  }

  // Maximize minimum distance to blob edge in 8 directions.
  let bestI = fallbackI;
  let bestJ = fallbackJ;
  let bestScore = -1;
  for (let j = 0; j < size; j++) {
    for (let i = 0; i < size; i++) {
      if (label[j * size + i] !== bestLabel) continue;
      const score = minSpoke8(label, size, i, j, bestLabel);
      if (score > bestScore) {
        bestScore = score;
        bestI = i;
        bestJ = j;
      }
    }
  }
  return { i: bestI, j: bestJ };
}

function minSpoke8(label, size, i, j, id) {
  const dirs = [
    [-1, 0], [1, 0], [0, -1], [0, 1],
    [-1, -1], [1, 1], [-1, 1], [1, -1],
  ];
  let tm = size * size;
  for (let d = 0; d < 8; d++) {
    let to = 0;
    let x = i;
    let y = j;
    const di = dirs[d][0];
    const dj = dirs[d][1];
    while (true) {
      x += di;
      y += dj;
      if (x < 0 || y < 0 || x >= size || y >= size) break;
      if (label[y * size + x] !== id) break;
      to++;
    }
    if (to < tm) tm = to;
  }
  return tm;
}

function samplePoint(win, fx, fy, cos, sin, r, useFloat, cx0, cy0, hx, hy) {
  if (useFloat) {
    const dx = hx * fx;
    const dy = hy * fy;
    return {
      cx: cx0 + dx * cos + dy * sin,
      cy: cy0 + dx * sin - dy * cos,
      Cx: null,
      Cy: null,
    };
  }
  const p = viewToComplexBD(win, fx, fy, cos, sin, r);
  return { cx: 0, cy: 0, Cx: p.x, Cy: p.y };
}

function viewToComplexBD(win, fx, fy, cos, sin, r) {
  const dx = mul(win.hx, bd(fx), r);
  const dy = mul(win.hy, bd(fy), r);
  return {
    x: add(win.x, add(mul(dx, bd(cos), r), mul(dy, bd(sin), r), r), r),
    y: add(win.y, sub(mul(dx, bd(sin), r), mul(dy, bd(cos), r), r), r),
  };
}

function probeItersF(cx, cy, maxIters) {
  let zx = 0;
  let zy = 0;
  for (let i = 0; i < maxIters; i++) {
    const xx = zx * zx;
    const yy = zy * zy;
    if (xx + yy > 256) return i;
    zy = 2 * zx * zy + cy;
    zx = xx - yy + cx;
  }
  return maxIters;
}

function probeItersBD(Cx, Cy, maxIters, r) {
  let zx = BD0;
  let zy = BD0;
  const er2 = bd(256);
  const two = bd(2);
  for (let i = 0; i < maxIters; i++) {
    const xx = mul(zx, zx, r);
    const yy = mul(zy, zy, r);
    if (cmp(add(xx, yy, r), er2) >= 0) return i;
    const xy2 = mul(mul(zx, zy, r), two, r);
    zx = add(sub(xx, yy, r), Cx, r);
    zy = add(xy2, Cy, r);
  }
  return maxIters;
}
