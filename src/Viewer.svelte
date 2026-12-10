<script>
  import { onMount } from 'svelte';
  import {
    bd, prepareView, add, sub, mul, div, rounding, digitsForScale, toNumber,
    autoIterations, searchOriginFromPrevImage, searchOriginNewtonRaphson,
    originFromScoutPixel, shouldUpgradeOrigin, pendingWinnerStillDeep,
  } from './deepzoom/index.js';
  import { createRenderer } from './deepzoom/webgpu.js';
  import { readAimFromLocation, writeAimToLocation, parseAim, formatXY, formatScalePhi } from './deepzoom/urlAim.js';

  const MAX_ITERS = 10000000;
  /** Auto-switch PT → BLA when iteration budget exceeds this. */
  const AUTO_BLA_ITERS = 60000;
  const MIN_DIGITS = 2; // allow very low precision for testing
  const MAX_DIGITS = 256;
  /** Fixed compute size for `?export=lognu` console capture. */
  const EXPORT_W = 160;
  const EXPORT_H = 120;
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
  /** Reference search: scouts, then previous image, then Newton–Raphson. */
  export let searchMethod = 'scouts';
  export let onBumpIters = (_dir) => {};
  export let onBumpDigits = (_dir) => {};
  export let onColoringChange = () => {};
  export let onModeChange = () => {};
  export let onSearchChange = () => {};

  let gpuCanvas;
  let controlCanvas;
  let scheduleDraw = () => {};
  let persistUrl = () => {};

  // Console capture: ?export=lognu forces 160×120 and locks hash #mode (skip AUTO_BLA).
  const searchParams = typeof location !== 'undefined'
    ? new URLSearchParams(location.search)
    : null;
  const exportLognu = !!(searchParams && searchParams.get('export') === 'lognu');
  const lockMode = exportLognu;
  // Default scouts. ?search=image|newton|scouts selects a method.
  // ?scout=0 keeps the old opt-out and starts from previous image.
  // Export/fixtures stay on the deterministic image/center path.
  const searchParam = searchParams && searchParams.get('search');
  if (searchParam === 'image' || searchParam === 'newton' || searchParam === 'scouts') {
    searchMethod = searchParam;
  } else if (searchParam === 'newtone') {
    searchMethod = 'newton';
  }
  if (searchParams && searchParams.get('scout') === '0') searchMethod = 'image';
  if (exportLognu) searchMethod = 'image';

  const loadedAim = readAimFromLocation();
  let aim = loadedAim || DEFAULT_AIM();
  coloring = aim.coloring || coloring || 'smooth';
  const loadedIters = loadedAim && loadedAim.iters != null ? loadedAim.iters : null;
  if (loadedIters != null) showIters = loadedIters;
  // Hash mode=bla, or iters > 60k → BLA; export=lognu keeps hash mode (no AUTO_BLA promote).
  showMode = (loadedAim && loadedAim.mode === 'BLA')
      || (!lockMode && loadedIters != null && loadedIters > AUTO_BLA_ITERS)
    ? 'BLA'
    : 'PT';

  function syncLocLabels(a = aim) {
    const dig = Math.max(2, showDigits | 0);
    showLoc = `center (${formatXY(a.x, dig)}, ${formatXY(a.y, dig)}) scale ${formatScalePhi(a.hx)}`;
  }
  syncLocLabels(aim);

  onMount(() => {
    let renderer = null;
    let redrawTimer = null;
    let resizeRequestId = 0;
    let dead = false;
    let prevIters = loadedIters != null ? loadedIters : 2048;
    let itersOverride = loadedIters; // null → auto; else floor for budget
    let digitBoost = 0; // offset vs digitsForScale (can be negative)
    const DIGIT_STEP = 4;
    let writingUrl = false;
    let presentRaf = 0;

    let mouseDownPos = null;
    let newAim = {};
    let isDrawingAim = false;
    let wheelTimer = null;
    let prevPhi = null;
    let prevCos = 1;
    let prevSin = 0;

    // Reference-point cache + previous G-buffer for image probes (fallback).
    let cachedOrigin = null;
    let cachedAimKey = null;
    let prevGbuffer = null;
    let prevGbufferAim = null;
    /** Last GPU-scout winner for temporal reuse on the next aim change. */
    let pendingWinner = null;
    /** Reuse orbit+BLA across pans when origin/imax/digits match. */
    const preparedCache = { key: null, entry: null };
    /** @type {{x:any,y:any}[]} probe sites from last image search */
    let searchProbes = [];
    let drawGen = 0;
    /** Previous committed |hx| for zoom-in detection (NaN until first draw). */
    let prevHx = NaN;
    /** Scale ratio below this ⇒ zoom-in: seed scout from view center (match reload). */
    const ZOOM_IN_RATIO = 0.85;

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

    function runDraw() {
      return draw().catch((err) => {
        console.error(err);
        showTiming = String(err.message || err);
      });
    }

    // Single full-res pass after debounce (no low-res preview).
    scheduleDraw = () => {
      if (!renderer) return;
      clearTimeout(redrawTimer);
      redrawTimer = setTimeout(() => runDraw(), DRAW_DEBOUNCE_MS);
    };

    function aimKey(a) {
      return `${a.x}|${a.y}|${a.hx}|${a.phi || 0}`;
    }

    function clearRefCache() {
      cachedOrigin = null;
      cachedAimKey = null;
      prevGbuffer = null;
      prevGbufferAim = null;
      pendingWinner = null;
      preparedCache.key = null;
      preparedCache.entry = null;
      searchProbes = [];
      prevHx = NaN;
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

    /** 10×10 probes into previous G-buffer (interior 2×2, else max-lognu) — no Mandelbrot. */
    function searchFromPrevImage(viewAim = aim) {
      if (!prevGbuffer || !prevGbufferAim) return null;
      const found = searchOriginFromPrevImage(prevGbufferAim, prevGbuffer, viewAim, {
        probes: 10,
        repeats: 4,
        shrink: 3,
      });
      if (!found) return null;
      return {
        origin: { x: found.x, y: found.y },
        method: found.method,
        probes: found.probes || [],
      };
    }

    function searchFromNewton(viewAim = aim, imax = prevIters, dig = currentDigits()) {
      const found = searchOriginNewtonRaphson(viewAim, { maxIters: imax, digits: dig });
      return {
        origin: { x: found.x, y: found.y },
        method: found.method || 'newton',
        probes: found.probes || [],
        peakIters: found.peakIters || 0,
      };
    }

    /** Previous image when available, otherwise Newton–Raphson. */
    function searchFromImageOrNewton(viewAim = aim, imax = prevIters, dig = currentDigits()) {
      return searchFromPrevImage(viewAim) || searchFromNewton(viewAim, imax, dig);
    }

    function pickOrigin(viewAim = aim) {
      const key = aimKey(viewAim);
      if (cachedOrigin && cachedAimKey === key) {
        return { origin: cachedOrigin, method: 'cached', probes: searchProbes };
      }
      const img = searchFromPrevImage(viewAim);
      if (img) return img;
      return { origin: { x: viewAim.x, y: viewAim.y }, method: 'center', probes: [] };
    }

    /**
     * Seed → GPU scout → optional origin upgrade.
     * Export/fixtures skip this and keep pickOrigin() for determinism.
     * Zoom-in seeds from view center (reload quality); pan keeps temporal/cached seed.
     * @param viewAim aim snapshot for this pass (live `aim` may move during awaits)
     */
    async function pickOriginViaScout(imax, dig, viewAim = aim) {
      // Match webgpu scout ceiling (packed 18-bit iter + interactive budget).
      const scoutImax = Math.min(imax | 0, 65535);
      const hxNow = Math.abs(toNumber(bd(viewAim.hx)));
      const zoomIn = Number.isFinite(prevHx) && prevHx > 0 && Number.isFinite(hxNow)
        && hxNow > 0 && (hxNow / prevHx) < ZOOM_IN_RATIO;
      const centerOrigin = { x: bd(viewAim.x), y: bd(viewAim.y) };

      // Temporal reuse: previous scout winner still deep → use directly (not on zoom-in).
      if (
        !zoomIn
        && pendingWinner
        && pendingWinner.origin
        && pendingWinnerStillDeep(pendingWinner, scoutImax, viewAim)
        && pendingWinner.maxIter >= scoutImax - 1
      ) {
        return {
          origin: pendingWinner.origin,
          method: 'scout-temporal',
          probes: [],
          scoutMs: 0,
        };
      }

      let seedOrigin;
      if (zoomIn) {
        seedOrigin = centerOrigin;
      } else if (pendingWinner && pendingWinner.origin && pendingWinnerStillDeep(pendingWinner, scoutImax, viewAim)) {
        seedOrigin = pendingWinner.origin;
      } else if (cachedOrigin) {
        seedOrigin = cachedOrigin;
      } else {
        const seed = searchFromPrevImage(viewAim);
        seedOrigin = seed ? seed.origin : centerOrigin;
      }

      // Orbit only needs scoutImax for the low-res pass (full-res re-prepares later).
      const seedPrepared = prepareForOrigin(seedOrigin, scoutImax, dig, viewAim);
      const rotor = [Math.sin(viewAim.phi || 0), Math.cos(viewAim.phi || 0)];
      const t0 = performance.now();
      renderer.scout({
        rotor,
        center: [seedPrepared.view.offsetX, seedPrepared.view.offsetY],
        size: [seedPrepared.view.hx, seedPrepared.view.hy],
        imax: scoutImax,
        orbit: seedPrepared.orbit,
        blaBuffer: seedPrepared.blaBuffer,
        squareRadius: 65536.0,
      });
      await renderer.device.queue.onSubmittedWorkDone();
      const winner = await renderer.readWinner();
      const scoutMs = performance.now() - t0;

      if (!winner || !(winner.maxIter > 0)) {
        const fb = searchFromImageOrNewton(viewAim, imax, dig);
        return { origin: fb.origin, method: fb.method || 'newton', probes: fb.probes || [], scoutMs };
      }

      const found = originFromScoutPixel(
        winner.pixelIndex,
        winner.width,
        winner.height,
        seedPrepared.origin,
        seedPrepared.view,
        viewAim.phi || 0,
        dig,
        winner.maxIter,
      );

      pendingWinner = {
        origin: { x: bd(found.x), y: bd(found.y) },
        maxIter: winner.maxIter,
        pixelIndex: winner.pixelIndex,
      };

      // Keep seed (center on zoom-in) when upgrade is unsafe or gated out.
      const keepSeed = () => ({
        origin: zoomIn ? centerOrigin : seedPrepared.origin,
        method: zoomIn ? 'center' : 'scout-seed',
        probes: [{ x: found.x, y: found.y }],
        scoutMs,
        peakIters: winner.maxIter,
      });

      // Gate against scoutImax (not full-frame imax) so ceiling hits still upgrade.
      // When the full frame needs more iters than the scout budget, a ceiling hit
      // is ambiguous (many exterior pixels may not have escaped yet) — keep seed.
      const hitScoutCeil = winner.maxIter >= scoutImax - 1;
      if (imax > scoutImax && hitScoutCeil) {
        return { ...keepSeed(), method: 'scout-seed-cap' };
      }
      if (shouldUpgradeOrigin(winner, scoutImax)) {
        return {
          origin: pendingWinner.origin,
          method: 'scout',
          probes: [{ x: found.x, y: found.y }],
          scoutMs,
          peakIters: winner.maxIter,
        };
      }

      return keepSeed();
    }

    function markDeviceLost(reason) {
      const msg = String(reason || 'GPU device lost');
      try {
        window.__gpuDeviceLost = { reason: msg };
      } catch { /* ignore */ }
      console.error('GPU device lost:', msg);
    }

    async function storeGbuffer(forAim) {
      const buf = await renderer.readGbuffer();
      if (!buf) return null;
      prevGbuffer = buf;
      prevGbufferAim = snapshotAim(forAim);
      return buf;
    }

    function prepareForOrigin(origin, imax, dig, viewAim = aim) {
      return prepareView(viewAim, imax, {
        digits: dig,
        origin,
        cache: preparedCache,
        useBla: showMode === 'BLA',
      });
    }

    async function gpuRecompute(prepared, imax, viewAim = aim) {
      const tGpu0 = performance.now();
      renderer.recompute({
        rotor: [Math.sin(viewAim.phi || 0), Math.cos(viewAim.phi || 0)],
        center: [prepared.view.offsetX, prepared.view.offsetY],
        size: [prepared.view.hx, prepared.view.hy],
        imax,
        orbit: prepared.orbit,
        blaBuffer: prepared.blaBuffer,
        squareRadius: 65536.0,
      });
      await renderer.device.queue.onSubmittedWorkDone();
      return performance.now() - tGpu0;
    }

    async function draw() {
      if (!renderer || dead) return;
      const gen = ++drawGen;
      syncControlSize();
      if (exportLognu) {
        renderer.setForceSize({ width: EXPORT_W, height: EXPORT_H });
      }
      const { width, height } = renderer.configureDisplay();
      const ratio = width / Math.max(1, height);
      // Snapshot aim for this pass — wheel can mutate live aim during long BLA prep.
      const dig = currentDigits();
      const rDig = rounding(dig);
      aim.hy = div(aim.hx, bd(ratio), rDig);
      const snap = snapshotAim(aim);
      snap.hy = div(snap.hx, bd(ratio), rDig);

      const key = aimKey(snap);
      const sameView = cachedOrigin && cachedAimKey === key;

      // CPU: search + orbit + BLA pack. GPU: upload + compute + wait.
      const tCpu0 = performance.now();
      const itersBefore = prevIters;
      let imax = prevIters;
      if (!sameView) {
        imax = autoIterations(snap, prevIters, { maxIters: MAX_ITERS, minIters: 2048, grid: 8 });
      }
      // Interactive: hash iters is a floor. Export (`?export=lognu`): use the
      // hash value exactly so fixtures are reproducible and L5/L6 stay at 8192
      // instead of auto-inflating into Metal stalls.
      if (itersOverride != null) {
        imax = exportLognu ? itersOverride : Math.max(imax, itersOverride);
      }
      imax = Math.min(MAX_ITERS, imax);
      // Crossing 60k upward (zoom auto-iters / first load) → BLA; skipped when export locks mode.
      if (!lockMode && itersBefore <= AUTO_BLA_ITERS && imax > AUTO_BLA_ITERS && showMode !== 'BLA') {
        showMode = 'BLA';
        preparedCache.key = null;
        preparedCache.entry = null;
      }
      prevIters = imax;
      showIters = imax;
      showDigits = dig;

      let originInfo;
      let scoutMs = 0;
      if (sameView) {
        originInfo = { origin: cachedOrigin, method: 'cached', probes: searchProbes };
      } else if (exportLognu) {
        // Fixtures keep prev-image, then view center, so goldens stay deterministic.
        originInfo = pickOrigin(snap);
      } else if (searchMethod === 'newton') {
        originInfo = searchFromNewton(snap, imax, dig);
      } else if (searchMethod === 'image') {
        originInfo = searchFromImageOrNewton(snap, imax, dig);
      } else {
        try {
          originInfo = await pickOriginViaScout(imax, dig, snap);
          scoutMs = originInfo.scoutMs || 0;
        } catch (scoutErr) {
          console.warn('GPU scout failed, falling back:', scoutErr);
          originInfo = searchFromImageOrNewton(snap, imax, dig);
        }
      }
      if (!sameView) {
        searchProbes = originInfo.probes || [];
      }

      if (dead || gen !== drawGen) return;

      let gpuMs = 0;
      try {
        // Full-res prep against the snap (not live aim — wheel may have moved).
        const preparedSnap = prepareForOrigin(originInfo.origin, imax, dig, snap);
        // Scout GPU time is reported separately — exclude it from cpuMs.
        const cpuMs = Math.max(0, ((performance.now() - tCpu0) - scoutMs) | 0);
        gpuMs = await gpuRecompute(preparedSnap, imax, snap);
        if (dead || gen !== drawGen) {
          // Zoom moved on: keep chrome in sync and schedule the latest aim.
          commitAimChrome();
          scheduleDraw();
          return;
        }

        cachedOrigin = { x: bd(preparedSnap.origin.x), y: bd(preparedSnap.origin.y) };
        const liveKey = aimKey(aim);
        if (liveKey === key) {
          cachedAimKey = key;
        } else {
          cachedAimKey = null;
          scheduleDraw();
        }
        const hxCommitted = Math.abs(toNumber(bd(snap.hx)));
        if (Number.isFinite(hxCommitted) && hxCommitted > 0) prevHx = hxCommitted;
        syncLocLabels(aim);
        clearOverlay();

        if (!sameView || exportLognu) {
          const buf = await storeGbuffer(snap);
          if (dead || gen !== drawGen) {
            commitAimChrome();
            scheduleDraw();
            return;
          }
          if (exportLognu && buf) {
            // Raw capture for console tests (PNG/stats live under test/e2e).
            window.__gbufferCapture = {
              rgba: buf.data,
              width: buf.width,
              height: buf.height,
              maxIters: imax,
              mode: showMode,
              cpuMs,
              gpuMs: gpuMs | 0,
              refMs: preparedSnap.refMs | 0,
              blaMs: preparedSnap.blaMs | 0,
              cacheHit: !!preparedSnap.cacheHit,
            };
          }
        }
        // Spend order: optional scout → CPU BD prep → full-res GPU (no method tags).
        const s = scoutMs | 0;
        const g = gpuMs | 0;
        showTiming = s > 0
          ? `${s}ms scout + ${cpuMs}ms cpu + ${g}ms gpu`
          : `${cpuMs}ms cpu + ${g}ms gpu`;
        persistUrl();
      } catch (err) {
        const msg = String(err && err.message ? err.message : err);
        if (/is lost|DeviceLost|device lost/i.test(msg) || (renderer && renderer.lost)) {
          markDeviceLost(renderer && renderer.lostReason ? renderer.lostReason : msg);
          return;
        }
        console.error(err);
      }
    }

    function presentLoop(now) {
      if (dead) return;
      presentRaf = requestAnimationFrame(presentLoop);
      if (!renderer) return;
      renderer.present({
        time: now * 0.001,
        colorMode: coloring === 'lolipop' ? 1 : 0,
      });
    }

    /** Push scale/center to header+URL immediately (deep BLA draws can take seconds). */
    function commitAimChrome() {
      showDigits = currentDigits();
      syncLocLabels(aim);
      persistUrl();
      // Stale cache key would make the next draw look like sameView incorrectly.
      cachedAimKey = null;
    }

    function applyZoomToward(pos, factor) {
      const dig = currentDigits(mul(aim.hx, bd(Math.min(factor, 1 / factor))));
      const r = rounding(dig);
      aim.x = add(pos.x, mul(sub(aim.x, pos.x, r), bd(factor), r), r);
      aim.y = add(pos.y, mul(sub(aim.y, pos.y, r), bd(factor), r), r);
      aim.hx = mul(aim.hx, bd(factor), r);
      aim.hy = mul(aim.hy, bd(factor), r);
      commitAimChrome();
    }

    function simpleZoom(pos, factor) {
      // Click zoom: center on point then scale.
      const dig = currentDigits(mul(aim.hx, bd(Math.min(factor, 1 / factor))));
      const r = rounding(dig);
      aim.x = pos.x;
      aim.y = pos.y;
      aim.hx = mul(aim.hx, bd(factor), r);
      aim.hy = mul(aim.hy, bd(factor), r);
      commitAimChrome();
      scheduleDraw();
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
        commitAimChrome();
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
      // Apply zoom live; full-res recompute after wheel idle.
      const pos = getPos(e);
      const factor = Math.pow(2, -e.deltaY / 200);
      applyZoomToward(pos, factor);
      clearTimeout(wheelTimer);
      clearTimeout(redrawTimer);
      wheelTimer = setTimeout(() => runDraw(), WHEEL_DEBOUNCE_MS);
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
      writeAimToLocation(aim, {
        coloring,
        digits: currentDigits(),
        iters: prevIters,
        mode: showMode,
      });
      writingUrl = false;
    };

    onReset = () => {
      aim = DEFAULT_AIM();
      coloring = 'smooth';
      showMode = 'PT';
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
      if (!next) {
        // Empty / invalid hash → home defaults
        if (!location.hash || location.hash === '#') {
          aim = DEFAULT_AIM();
          coloring = 'smooth';
          showMode = 'PT';
          prevIters = 2048;
          itersOverride = null;
          showIters = 2048;
          digitBoost = 0;
          showDigits = digitsForScale(aim.hx);
          prevPhi = null;
          clearRefCache();
          syncLocLabels(aim);
          scheduleDraw();
        }
        return;
      }
      aim = next;
      coloring = next.coloring || 'smooth';
      if (next.iters != null) {
        itersOverride = next.iters;
        prevIters = next.iters;
        showIters = next.iters;
      } else {
        itersOverride = null;
      }
      showMode = next.mode === 'BLA'
          || (!lockMode && next.iters != null && next.iters > AUTO_BLA_ITERS)
        ? 'BLA'
        : 'PT';
      prevPhi = null;
      cachedOrigin = null;
      cachedAimKey = null;
      preparedCache.key = null;
      preparedCache.entry = null;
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
      // Crossing 60k upward via +/- → BLA; skipped when export locks mode.
      if (!lockMode && base <= AUTO_BLA_ITERS && itersOverride > AUTO_BLA_ITERS && showMode !== 'BLA') {
        showMode = 'BLA';
        preparedCache.key = null;
        preparedCache.entry = null;
      }
      prevIters = itersOverride;
      showIters = itersOverride;
      persistUrl();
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

    onModeChange = () => {
      preparedCache.key = null;
      preparedCache.entry = null;
      persistUrl();
      scheduleDraw();
    };

    onSearchChange = () => {
      pendingWinner = null;
      cachedOrigin = null;
      cachedAimKey = null;
      preparedCache.key = null;
      preparedCache.entry = null;
      if (exportLognu) searchMethod = 'image';
      scheduleDraw();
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
        renderer.device.lost.then((info) => {
          if (dead) return;
          markDeviceLost((info && info.message) || 'GPU device lost');
        });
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
      try { delete window.__gbufferCapture; } catch { /* ignore */ }
      try { delete window.__gpuDeviceLost; } catch { /* ignore */ }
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
