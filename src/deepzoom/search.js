/**
 * Reference-point search inspired by Kalles Fraktaler 2:
 * - "Find highest iteration" (primary seed)
 * - "Find center of glitch" / Original method geometry on the high-iter region:
 *   largest connected component, then point maximizing min radius to the edge
 *
 * Samples the current view (with rotation), then logarithmically refines.
 */
import {
  BD0, add, sub, mul, bd, rounding, digitsForScale, cmp, toNumber, C,
} from './bd.js';

/**
 * @param {{ x, y, hx, hy, phi?: number }} aim
 * @param {number} maxIters
 * @returns {{ x: any, y: any }}
 */
export function searchOrigin(aim, maxIters, opts = {}) {
  const repeats = opts.repeats != null ? opts.repeats : 10;
  const n = opts.grid != null ? opts.grid : 11; // n×n cells → (n+1)² samples
  const shrink = opts.shrink != null ? opts.shrink : n / 3;
  const phi = aim.phi || 0;
  const cos = Math.cos(phi);
  const sin = Math.sin(phi);

  const scale = Math.abs(toNumber(aim.hx));
  const useFloat = Number.isFinite(scale) && scale > 1e-14;

  let win = {
    x: bd(aim.x),
    y: bd(aim.y),
    hx: bd(aim.hx),
    hy: bd(aim.hy),
  };

  let best = C(win.x, win.y);

  for (let k = 0; k < repeats; k++) {
    const dig = digitsForScale(win.hx);
    const r = rounding(dig);
    const cx0 = toNumber(win.x);
    const cy0 = toNumber(win.y);
    const hx = toNumber(win.hx);
    const hy = toNumber(win.hy);

    // Iteration counts on (n+1)² grid in view-normalized coords fx,fy ∈ [-1,1]
    const size = n + 1;
    const iters = new Int32Array(size * size);
    let maxFound = -1;

    for (let j = 0; j < size; j++) {
      const fy = 2 * j / n - 1;
      for (let i = 0; i < size; i++) {
        const fx = 2 * i / n - 1;
        const { cx, cy } = viewToComplex(win, fx, fy, cos, sin, r, useFloat, cx0, cy0, hx, hy);
        const it = useFloat
          ? probeItersF(cx, cy, maxIters)
          : probeItersBD(cx, cy, maxIters, r);
        iters[j * size + i] = it;
        if (it > maxFound) maxFound = it;
      }
    }

    // Prefer points that reach maxIters; else the highest count found.
    const threshold = maxFound >= maxIters ? maxIters : maxFound;
    if (threshold < 0) break;

    // Mark candidate cells (high-iter / "interior-like")
    const mask = new Uint8Array(size * size);
    for (let t = 0; t < mask.length; t++) {
      mask[t] = iters[t] >= threshold ? 1 : 0;
    }

    // KF2 Original: largest connected component, then geometric center of blob
    const seed = centerOfLargestBlob(mask, size);
    const fx = 2 * seed.i / n - 1;
    const fy = 2 * seed.j / n - 1;
    best = viewToComplexBD(win, fx, fy, cos, sin, r);

    // Early out if we landed on a non-escaping point
    if (threshold >= maxIters) {
      return best;
    }

    // Logarithmically shrink window around best (same idea as old searchOrigin)
    win = {
      x: best.x,
      y: best.y,
      hx: divSafe(win.hx, shrink, r),
      hy: divSafe(win.hy, shrink, r),
    };
  }

  return best;
}

/** Map view-normalized (fx,fy) → complex. fy=+1 is bottom (matches getPos). */
function viewToComplex(win, fx, fy, cos, sin, r, useFloat, cx0, cy0, hx, hy) {
  if (useFloat) {
    const dx = hx * fx;
    const dy = hy * fy;
    return {
      cx: cx0 + dx * cos + dy * sin,
      cy: cy0 + dx * sin - dy * cos,
    };
  }
  const p = viewToComplexBD(win, fx, fy, cos, sin, r);
  return { cx: p.x, cy: p.y };
}

function viewToComplexBD(win, fx, fy, cos, sin, r) {
  const dx = mul(win.hx, bd(fx), r);
  const dy = mul(win.hy, bd(fy), r);
  return {
    x: add(win.x, add(mul(dx, bd(cos), r), mul(dy, bd(sin), r), r), r),
    y: add(win.y, sub(mul(dx, bd(sin), r), mul(dy, bd(cos), r), r), r),
  };
}

function divSafe(a, s, r) {
  return mul(a, bd(1 / s), r);
}

/** Float64 Mandelbrot escape-time probe. */
function probeItersF(cx, cy, maxIters) {
  let zx = 0;
  let zy = 0;
  for (let i = 0; i < maxIters; i++) {
    const xx = zx * zx;
    const yy = zy * zy;
    if (xx + yy > 256) return i;
    const xy2 = 2 * zx * zy;
    zx = xx - yy + cx;
    zy = xy2 + cy;
  }
  return maxIters;
}

/** BigDecimal Mandelbrot escape-time probe (deep zoom). */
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

/**
 * KF2-style blob center on a binary mask:
 * 1) largest 4-connected component
 * 2) among its cells, maximize the minimum run-length to the edge in 8 directions
 */
function centerOfLargestBlob(mask, size) {
  const N = size * size;
  const label = new Int32Array(N);
  label.fill(-1);
  let bestLabel = -1;
  let bestCount = 0;
  let next = 0;
  const stack = [];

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
      // 4-connected
      if (i > 0) push(t - 1);
      if (i + 1 < size) push(t + 1);
      if (j > 0) push(t - size);
      if (j + 1 < size) push(t + size);
    }
    if (count > bestCount) {
      bestCount = count;
      bestLabel = id;
    }

    function push(u) {
      if (mask[u] && label[u] < 0) {
        label[u] = id;
        stack.push(u);
      }
    }
  }

  if (bestLabel < 0) {
    // fallback: center of grid
    const m = (size / 2) | 0;
    return { i: m, j: m };
  }

  // Geometric center: max of min distance to blob edge in 8 directions
  let bestI = (size / 2) | 0;
  let bestJ = bestI;
  let bestScore = -1;
  for (let j = 0; j < size; j++) {
    for (let i = 0; i < size; i++) {
      const t = j * size + i;
      if (label[t] !== bestLabel) continue;
      const score = minSpoke(label, size, i, j, bestLabel);
      if (score > bestScore) {
        bestScore = score;
        bestI = i;
        bestJ = j;
      }
    }
  }
  return { i: bestI, j: bestJ };
}

function minSpoke(label, size, i, j, id) {
  const dirs = [
    [-1, 0], [1, 0], [0, -1], [0, 1],
    [-1, -1], [1, 1], [-1, 1], [1, -1],
  ];
  let tm = size * size;
  for (let d = 0; d < 8; d++) {
    const di = dirs[d][0];
    const dj = dirs[d][1];
    let to = 0;
    let x = i;
    let y = j;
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
