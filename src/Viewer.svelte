<script>
  import { onMount } from 'svelte';
  import {
    bd, prepareView, add, sub, mul, div, rounding, digitsForScale, toNumber,
    autoIterations, searchOriginFromPrevImage,
  } from './deepzoom/index.js';
  import { createRenderer } from './deepzoom/webgpu.js';
  import { readAimFromLocation, writeAimToLocation, parseAim } from './deepzoom/urlAim.js';

  const MAX_ITERS = 10000000;
  const MIN_DIGITS = 2; // allow very low precision for testing
  const MAX_DIGITS = 256;
  const DEFAULT_AIM = () => ({
    x: bd('-0.75'),
    y: bd('0'),
    hx: bd('3'),
    hy: bd('3'),
    phi: 0,
  });

  export let showLoc = 'center (-0.75, 0) scale 3';
  export let onReset = () => {};
  export let showIters = 2048;
  export let showDigits = 20;
  export let showMode = 'PT';
  export let showTiming = '…';
  export let coloring = 'smooth';
  export let onBumpIters = (_dir) => {};
  export let onBumpDigits = (_dir) => {};
  export let onColoringChange = () => {};

  let gpuCanvas;
  let controlCanvas;
  let scheduleDraw = () => {};
  let persistUrl = () => {};

  let aim = readAimFromLocation() || DEFAULT_AIM();
  coloring = aim.coloring || coloring || 'smooth';

  /** x/y at the active digit budget (BigDecimal significant digits). */
  function fmtCenter(v, digits = showDigits) {
    const dig = Math.max(2, digits | 0);
    try {
      return add(bd(v), bd(0), rounding(dig)).toString();
    } catch {
      return String(v);
    }
  }

  /** Scale / phi: at most 3 digits after the decimal (incl. scientific). */
  function fmtScalePhi(v) {
    const n = toNumber(v);
    if (!Number.isFinite(n)) return String(v);
    const a = Math.abs(n);
    if (a !== 0 && (a < 1e-2 || a >= 1e4)) {
      return n.toExponential(3).replace(/e\+/i, 'e');
    }
    return String(+n.toFixed(3));
  }

  function syncLocLabels(a = aim) {
    const dig = Math.max(2, showDigits | 0);
    showLoc = `center (${fmtCenter(a.x, dig)}, ${fmtCenter(a.y, dig)}) scale ${fmtScalePhi(a.hx)}`;
  }
  syncLocLabels(aim);

  onMount(() => {
    let renderer = null;
    let redrawTimer = null;
    let resizeRequestId = 0;
    let dead = false;
    let prevIters = 2048;
    let itersOverride = null; // null → auto; else floor for budget
    let digitBoost = 0; // offset vs digitsForScale (can be negative)
    const DIGIT_STEP = 4;
    let writingUrl = false;
    let presentRaf = 0;

    let mouseDownPos = null;
    let newAim = {};
    let isDrawingAim = false;
    let wheelAccum = 0;
    let wheelTimer = null;
    let prevPhi = null;
    let prevCos = 1;
    let prevSin = 0;

    // Reference-point cache + previous G-buffer for image probes.
    let cachedOrigin = null;
    let cachedAimKey = null;
    let prevGbuffer = null;
    let prevGbufferAim = null;
    /** @type {{x:any,y:any}[]} probe sites from last image search */
    let searchProbes = [];

    const control = controlCanvas;
    const ctx = control.getContext('2d');

    function syncControlSize() {
      control.width = control.clientWidth;
      control.height = control.clientHeight;
      ctx.clearRect(0, 0, control.width, control.height);
    }

    function clearOverlay() {
      ctx.clearRect(0, 0, control.width, control.height);
    }

    /** Complex → control-canvas CSS px using the compute-shader rotor mapping. */
    function complexToScreen(pt, dig = currentDigits()) {
      const r = rounding(dig);
      const hxN = Math.abs(toNumber(aim.hx));
      const hyN = Math.abs(toNumber(aim.hy));
      if (!(hxN > 0) || !(hyN > 0)) return null;
      const dCx = toNumber(sub(bd(pt.x), bd(aim.x), r));
      const dCy = toNumber(sub(bd(pt.y), bd(aim.y), r));
      if (!Number.isFinite(dCx) || !Number.isFinite(dCy)) return null;
      trig();
      const zmapX = dCx * prevCos + dCy * prevSin;
      const zmapY = -dCx * prevSin + dCy * prevCos;
      const ax = zmapX / hxN;
      const ay = zmapY / hyN;
      return {
        px: (ax + 1) * 0.5 * control.width,
        py: (1 - ay) * 0.5 * control.height,
      };
    }

    /** All probe sites as red dots; final reference as a big red circle. */
    function drawRefOverlay(probes = searchProbes, origin = cachedOrigin) {
      const dig = currentDigits();
      ctx.save();
      ctx.fillStyle = '#ff0000';
      ctx.strokeStyle = '#ff0000';

      if (probes && probes.length) {
        for (const p of probes) {
          const s = complexToScreen(p, dig);
          if (!s || !Number.isFinite(s.px) || !Number.isFinite(s.py)) continue;
          ctx.beginPath();
          ctx.arc(s.px, s.py, 2.25, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      if (origin) {
        const ref = complexToScreen(origin, dig);
        if (ref && Number.isFinite(ref.px) && Number.isFinite(ref.py)) {
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.arc(ref.px, ref.py, 100, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    function trig() {
      if (prevPhi !== aim.phi) {
        prevPhi = aim.phi;
        prevCos = Math.cos(aim.phi);
        prevSin = Math.sin(aim.phi);
      }
    }

    function currentDigits(hx = aim.hx) {
      const auto = digitsForScale(hx);
      return Math.max(MIN_DIGITS, Math.min(MAX_DIGITS, auto + digitBoost));
    }

    function getPos(e) {
      trig();
      const dig = currentDigits();
      const r = rounding(dig);
      const dx = mul(aim.hx, bd(2 * e.offsetX / control.width - 1), r);
      const dy = mul(aim.hy, bd(2 * e.offsetY / control.height - 1), r);
      return {
        x: add(aim.x, add(mul(dx, bd(prevCos), r), mul(dy, bd(prevSin), r), r), r),
        y: add(aim.y, sub(mul(dx, bd(prevSin), r), mul(dy, bd(prevCos), r), r), r),
        px: e.offsetX,
        py: e.offsetY,
      };
    }

    const DRAW_DEBOUNCE_MS = 80;
    const WHEEL_DEBOUNCE_MS = 350;

    scheduleDraw = () => {
      if (!renderer) return;
      clearTimeout(redrawTimer);
      redrawTimer = setTimeout(() => {
        draw().catch((err) => {
          console.error(err);
          showTiming = String(err.message || err);
        });
      }, DRAW_DEBOUNCE_MS);
    };

    function aimKey(a) {
      return `${a.x}|${a.y}|${a.hx}|${a.phi || 0}`;
    }

    function clearRefCache() {
      cachedOrigin = null;
      cachedAimKey = null;
      prevGbuffer = null;
      prevGbufferAim = null;
      searchProbes = [];
    }

    function snapshotAim(a) {
      return {
        x: bd(a.x),
        y: bd(a.y),
        hx: bd(a.hx),
        hy: bd(a.hy),
        phi: a.phi || 0,
      };
    }

    /** 10×10 probes into previous G-buffer (interior 2×2, else max-t) — no Mandelbrot. */
    function searchFromPrevImage() {
      if (!prevGbuffer || !prevGbufferAim) {
        return { origin: { x: aim.x, y: aim.y }, method: 'center', probes: [] };
      }
      const found = searchOriginFromPrevImage(prevGbufferAim, prevGbuffer, aim, {
        probes: 10,
        repeats: 4,
        shrink: 3,
      });
      if (!found) {
        return { origin: { x: aim.x, y: aim.y }, method: 'center', probes: [] };
      }
      return {
        origin: { x: found.x, y: found.y },
        method: found.method,
        probes: found.probes || [],
      };
    }

    function pickOrigin() {
      const key = aimKey(aim);
      if (cachedOrigin && cachedAimKey === key) {
        return { origin: cachedOrigin, method: 'cached', probes: searchProbes };
      }
      return searchFromPrevImage();
    }

    async function storeGbuffer(forAim) {
      const buf = await renderer.readGbuffer();
      if (!buf) return null;
      prevGbuffer = buf;
      prevGbufferAim = snapshotAim(forAim);
      return buf;
    }

    async function renderWithOrigin(origin, imax, dig) {
      const tCpu0 = performance.now();
      const prepared = prepareView(aim, imax, { digits: dig, origin });
      const tCpu1 = performance.now();
      renderer.recompute({
        rotor: [Math.sin(aim.phi), Math.cos(aim.phi)],
        center: [prepared.view.offsetX, prepared.view.offsetY],
        size: [prepared.view.hx, prepared.view.hy],
        imax,
        orbit: prepared.orbit,
        squareRadius: 65536.0,
      });
      await renderer.device.queue.onSubmittedWorkDone();
      const tGpu1 = performance.now();
      return {
        prepared,
        cpuMs: tCpu1 - tCpu0,
        gpuMs: tGpu1 - tCpu1,
      };
    }

    async function draw() {
      if (!renderer || dead) return;
      syncControlSize();
      const { width, height } = renderer.configure();
      const ratio = width / Math.max(1, height);
      const dig = currentDigits();
      // URL `s` is horizontal half-width (hx). Always derive hy from it —
      // never rewrite hx from hy, or reloads multiply scale by aspect.
      aim.hy = div(aim.hx, bd(ratio), rounding(dig));

      const key = aimKey(aim);
      const sameView = cachedOrigin && cachedAimKey === key;

      // Same screen position: keep iteration budget (and reference); only
      // re-probe when the view actually moves.
      const tProbe0 = performance.now();
      let imax = prevIters;
      if (!sameView) {
        imax = autoIterations(aim, prevIters, { maxIters: MAX_ITERS, minIters: 2048, grid: 8 });
      }
      if (itersOverride != null) imax = Math.max(imax, itersOverride);
      imax = Math.min(MAX_ITERS, imax);
      prevIters = imax;
      showIters = imax;
      showDigits = dig;

      const originInfo = sameView
        ? { origin: cachedOrigin, method: 'cached', probes: searchProbes }
        : pickOrigin();
      if (!sameView) {
        searchProbes = originInfo.probes || [];
      }
      const probeMs = performance.now() - tProbe0;

      let cpuMs = probeMs;
      let gpuMs = 0;
      const pass = await renderWithOrigin(originInfo.origin, imax, dig);
      cpuMs += pass.cpuMs;
      gpuMs += pass.gpuMs;
      const prepared = pass.prepared;

      // Keep G-buffer for the next pan/zoom image-probe search.
      if (!sameView) {
        await storeGbuffer(aim);
      }

      cachedOrigin = { x: bd(prepared.origin.x), y: bd(prepared.origin.y) };
      cachedAimKey = key;
      syncLocLabels(aim);
      showMode = 'PT';
      showTiming = `${cpuMs | 0}ms+${gpuMs | 0}ms`;
      clearOverlay();
      drawRefOverlay(searchProbes, cachedOrigin);
      persistUrl();
    }

    function presentLoop(_now) {
      if (dead) return;
      presentRaf = requestAnimationFrame(presentLoop);
      if (!renderer) return;
      renderer.present({
        // time=0 keeps coloring stable for visual comparison / verification
        time: 0,
        colorMode: coloring === 'lolipop' ? 1 : 0,
      });
    }

    function simpleZoom(pos, factor) {
      const dig = currentDigits(mul(aim.hx, bd(Math.min(factor, 1 / factor))));
      const r = rounding(dig);
      aim.x = pos.x;
      aim.y = pos.y;
      aim.hx = mul(aim.hx, bd(factor), r);
      aim.hy = mul(aim.hy, bd(factor), r);
      scheduleDraw();
    }

    function wheelZoom(pos) {
      const factor = Math.pow(2, -wheelAccum / 200);
      const dig = currentDigits(mul(aim.hx, bd(Math.min(factor, 1 / factor))));
      const r = rounding(dig);
      pos = {
        x: add(pos.x, mul(sub(aim.x, pos.x, r), bd(factor), r), r),
        y: add(pos.y, mul(sub(aim.y, pos.y, r), bd(factor), r), r),
        px: pos.px,
        py: pos.py,
      };
      wheelAccum = 0;
      simpleZoom(pos, factor);
    }

    function aimZoom(pos, proposed) {
      if (!proposed.hx) {
        simpleZoom(pos, 1 / 8);
      } else if (
        Math.abs(mouseDownPos.px - pos.px) + Math.abs(mouseDownPos.py - pos.py) < 10
      ) {
        simpleZoom(mouseDownPos, 1 / 8);
      } else {
        aim = {
          x: proposed.x,
          y: proposed.y,
          hx: proposed.hx,
          hy: proposed.hy,
          phi: proposed.phi,
        };
        scheduleDraw();
      }
    }

    function onMouseDown(e) {
      mouseDownPos = getPos(e);
      if (e.button === 0) {
        isDrawingAim = true;
        newAim = {};
      }
    }

    function onMouseUp(e) {
      const pos = getPos(e);
      if (e.button === 0 && isDrawingAim) {
        isDrawingAim = false;
        aimZoom(pos, newAim);
      } else if (e.button === 2) {
        simpleZoom(pos, 8);
      }
    }

    function onWindowMouseUp(e) {
      if (isDrawingAim && e.target !== control) {
        isDrawingAim = false;
        clearOverlay();
        if (mouseDownPos) aimZoom(mouseDownPos, newAim);
      }
    }

    function onMouseMove(e) {
      if (!isDrawingAim || !mouseDownPos) return;

      clearOverlay();
      const dpos = mouseDownPos;
      const mx = e.offsetX - dpos.px;
      const my = e.offsetY - dpos.py;
      const ww = control.width;
      const wh = control.height;
      const ratio = Math.sqrt((mx * mx + my * my) * 4 / ww / ww);
      const dig = currentDigits();
      const r = rounding(dig);
      const hx = mul(aim.hx, bd(ratio), r);
      const hy = mul(aim.hy, bd(ratio), r);
      const alpha = -Math.atan2(my, mx);
      const px = (ww / 2) * ratio;
      const py = (wh / 2) * ratio;

      ctx.save();
      ctx.beginPath();
      ctx.translate(dpos.px, dpos.py);
      ctx.rotate(-alpha);
      ctx.rect(-px, -py, 2 * px, 2 * py);
      ctx.moveTo(0, 0);
      ctx.lineTo(px, 0);
      ctx.fillRect(-px - 1, -py - 1, 2, 2);
      ctx.fillRect(-px - 1, py - 1, 2, 2);
      ctx.fillRect(px - 1, py - 1, 2, 2);
      ctx.fillRect(px - 1, -py - 1, 2, 2);
      ctx.strokeStyle = '#000000';
      ctx.fillStyle = '#000000';
      ctx.stroke();
      ctx.restore();

      newAim = {
        x: dpos.x,
        y: dpos.y,
        hx,
        hy,
        phi: aim.phi + alpha,
      };
    }

    function onWheel(e) {
      e.preventDefault();
      // Keep accumulating deltas while scrolling; only recompute the
      // reference orbit after the wheel has been idle for a bit.
      wheelAccum += e.deltaY;
      const pos = getPos(e);
      clearTimeout(wheelTimer);
      showTiming = 'zoom…';
      wheelTimer = setTimeout(() => wheelZoom(pos), WHEEL_DEBOUNCE_MS);
    }

    function onContextMenu(e) {
      e.preventDefault();
    }

    function onResize() {
      resizeRequestId += 1;
      const crid = resizeRequestId;
      setTimeout(() => {
        if (crid === resizeRequestId) simpleZoom(aim, 1);
      }, 500);
    }

    persistUrl = () => {
      writingUrl = true;
      writeAimToLocation(aim, { coloring, digits: currentDigits() });
      writingUrl = false;
    };

    onReset = () => {
      aim = DEFAULT_AIM();
      coloring = 'smooth';
      prevIters = 2048;
      itersOverride = null;
      digitBoost = 0;
      showIters = 2048;
      showDigits = digitsForScale(aim.hx);
      clearRefCache();
      syncLocLabels(aim);
      persistUrl();
      scheduleDraw();
    };

    function onHashChange() {
      if (writingUrl || dead) return;
      const next = parseAim(location.hash);
      if (!next) return;
      aim = next;
      coloring = next.coloring || 'smooth';
      prevPhi = null;
      cachedOrigin = null;
      cachedAimKey = null;
      searchProbes = [];
      // Keep prevGbuffer so the new URL can still probe the last image.
      syncLocLabels(aim);
      scheduleDraw();
    }

    onBumpIters = (dir) => {
      const base = itersOverride != null ? itersOverride : prevIters;
      if (dir > 0) {
        itersOverride = Math.min(MAX_ITERS, Math.max(base + 2000, Math.ceil(base * 1.5)));
      } else {
        itersOverride = Math.max(2048, Math.floor(base / 1.5));
      }
      prevIters = itersOverride;
      showIters = itersOverride;
      scheduleDraw();
    };

    onBumpDigits = (dir) => {
      const auto = digitsForScale(aim.hx);
      if (dir > 0) {
        digitBoost = Math.min(MAX_DIGITS - auto, digitBoost + DIGIT_STEP);
      } else {
        digitBoost = Math.max(MIN_DIGITS - auto, digitBoost - DIGIT_STEP);
      }
      showDigits = currentDigits();
      scheduleDraw();
    };

    onColoringChange = () => {
      persistUrl();
    };

    control.addEventListener('mousedown', onMouseDown);
    control.addEventListener('mouseup', onMouseUp);
    control.addEventListener('mousemove', onMouseMove);
    control.addEventListener('wheel', onWheel, { passive: false });
    control.addEventListener('contextmenu', onContextMenu);
    window.addEventListener('mouseup', onWindowMouseUp);
    window.addEventListener('resize', onResize);
    window.addEventListener('hashchange', onHashChange);

    (async () => {
      try {
        renderer = await createRenderer(gpuCanvas);
        if (dead) {
          renderer.destroy();
          return;
        }
        presentRaf = requestAnimationFrame(presentLoop);
        scheduleDraw();
      } catch (err) {
        console.error(err);
        showTiming = String(err.message || err);
      }
    })();

    return () => {
      dead = true;
      cancelAnimationFrame(presentRaf);
      control.removeEventListener('mousedown', onMouseDown);
      control.removeEventListener('mouseup', onMouseUp);
      control.removeEventListener('mousemove', onMouseMove);
      control.removeEventListener('wheel', onWheel);
      control.removeEventListener('contextmenu', onContextMenu);
      window.removeEventListener('mouseup', onWindowMouseUp);
      window.removeEventListener('resize', onResize);
      window.removeEventListener('hashchange', onHashChange);
      clearTimeout(redrawTimer);
      clearTimeout(wheelTimer);
      if (renderer) renderer.destroy();
    };
  });
</script>

<div class="viewer">
  <div class="stage">
    <canvas bind:this={gpuCanvas} id="gpumandel"></canvas>
    <canvas bind:this={controlCanvas} id="glcontrol"></canvas>
  </div>
</div>

<style>
  .viewer {
    flex: 1;
    display: flex;
    flex-direction: column;
    background: #0a0a0a;
    min-height: 0;
  }

  .stage {
    flex: 1;
    position: relative;
    min-height: 0;
  }

  canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
  }

  #glcontrol {
    cursor: crosshair;
    z-index: 1;
  }
</style>
