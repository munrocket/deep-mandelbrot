<script>
  import { onMount } from 'svelte';
  import { clone } from 'jampary';
  import {
    digitsForScale, toNumber, negLog10Abs,
    originFromScoutPixel, shouldUpgradeOrigin, pendingWinnerStillDeep, originInView,
    autoAlgoForView, wantTinyZPack, viewHalfExtent,
    initialProbeBudget, analyzeCoarseEscape, MAX_AUTO_ITERS, MAX_REFINE_HOPS,
    blaMinLevelForScale, minLevelForMemoryBudget, estimateTotalBytes, maxItersForMemoryBudget, fitMemoryBudget,
    resolveMemoryBudget,
  } from './deepzoom/index.js';
  import { orbitBufferBytes } from './deepzoom/perturbation.js';
  import { AUTOPILOT_LOG_STEP, sampleItersForAutopilot } from './deepzoom/autopilot.js';
  import {
    createCpuWorkerClient, WorkerAbortError, isWorkerAbortError, isCpuMemoryError,
  } from './deepzoom/cpuWorkerClient.js';
  import { realFrom, cameraSpec, frexp, deltaDivScale } from './deepzoom/scale.js';
  import {
    createRenderer,
    gpuFloatSuffix,
    gpuErrorText,
    isGpuLostError,
    isGpuStorageError,
    PRESENT_MODE_STATIC,
    PRESENT_MODE_TRANSITION,
  } from './deepzoom/webgpu.js';
  import {
    readAimFromLocation, writeAimToLocation, parseAim, formatXY, formatScalePhi,
    hashHasAlgo, readTinyZOverride, hashFgpuOverride, defaultHomeHx, DEFAULT_SCALE_MIN,
  } from './deepzoom/urlAim.js';

  const MIN_DIGITS = 2; // allow very low precision for testing
  const MAX_DIGITS = 1100;
  /** Fixed compute size for `?export=lognu` console capture. */
  const EXPORT_W = 160;
  const EXPORT_H = 120;

  /** Guess CSS aspect before the control canvas exists (cold start). */
  function guessAspect() {
    if (typeof window === 'undefined') return 1;
    const w = window.innerWidth || 1;
    // Header + footer ~4rem; keep the set framed in the stage.
    const h = Math.max(1, (window.innerHeight || 1) - 64);
    return w / h;
  }

  /**
   * Cold-start / reset aim: min(hx, hy) = 2 so the Mandelbrot fits
   * very wide and very tall screens (hx = 2·max(1, aspect)).
   */
  const DEFAULT_AIM = (aspect = guessAspect()) => {
    const a = aspect > 0 && Number.isFinite(aspect) ? aspect : 1;
    const hx = defaultHomeHx(a);
    const hxR = realFrom(hx);
    const spec = cameraSpec(hxR);
    return {
      x: realFrom('-0.75', spec),
      y: realFrom('0', spec),
      hx: realFrom(hxR, spec),
      hy: realFrom(hx / a, spec),
      phi: 0,
    };
  };

  export let showLoc = `center (-0.75, 0) scale ${DEFAULT_SCALE_MIN}`;
  export let onReset = () => {};
  export let showIters = 2048;
  export let showAlgo = 'PT';
  /** Footer float suffix: `''` f32, `'e'` f32e. */
  export let showFloat = '';
  export let showTiming = '…';
  export let coloring = 'smooth';
  export let onBumpIters = (_dir) => {};
  export let onColoringChange = () => {};
  /** Bound from App/Header — Autopilot on/off. */
  export let autopilotActive = false;
  export let onToggleAutopilot = () => {};

  let gpuCanvas;
  let controlCanvas;
  let scheduleDraw = () => {};
  let persistUrl = () => {};
  /** Phone / iPad zoom-out control (assigned in onMount). */
  let onMobileZoomOut = () => {};
  /** GPU watchdog loss & graceful degradation overlay (assigned handlers in onMount). */
  let gpuLostOpen = false;
  let gpuLostTitle = 'GPU device lost';
  let gpuLostBody =
    'Rendering was interrupted — common on phones when zooming before a frame finishes.';
  let gpuLostMessage = '';
  let gpuRetrying = false;
  let gpuDegradeLabel = '';
  let gpuIterDegradeLabel = '';
  let gpuOverrideLabel = '';
  let gpuDismissLabel = '';
  let canCancelDegrade = false;
  let onRetryGpu = () => {};
  let onDegradeGpu = () => {};
  let onDegradeItersGpu = () => {};
  let onOverrideLimits = () => {};
  let onCancelDegrade = () => {};
  let onDismissGpuLost = () => {};

  // Console capture: ?export=lognu forces 160×120.
  // Hash algo= pins PT/BLA/BQA. Without algo=, use the same auto choice as interactive.
  const searchParams = typeof location !== 'undefined'
    ? new URLSearchParams(location.search)
    : null;
  const exportLognu = !!(searchParams && searchParams.get('export') === 'lognu');
  const hashPinsAlgo = typeof location !== 'undefined' && hashHasAlgo(location.hash);
  const lockAlgo = exportLognu && hashPinsAlgo;

  const loadedAim = readAimFromLocation();
  let aim = loadedAim || DEFAULT_AIM();
  coloring = exportLognu ? 'smooth' : (aim.coloring || coloring || 'smooth');
  const loadedIters = loadedAim && loadedAim.iters != null ? loadedAim.iters : null;
  if (loadedIters != null) showIters = loadedIters;
  // Hash algo= pins PT|BLA|BQA; otherwise automatic tiered selection (algo= omitted from URL).
  let algoPinned = !lockAlgo && hashPinsAlgo;
  if (lockAlgo || algoPinned) {
    showAlgo = (loadedAim && loadedAim.algo) || 'PT';
  } else {
    showAlgo = autoAlgoForView(aim.hx, showIters);
  }

  /** Hash/query tinyz=1|0 pins the path; omitted → auto by zoom, URL stays clean. */
  function urlTinyZOverride() {
    if (typeof location === 'undefined') return null;
    return readTinyZOverride(location.hash, location.search);
  }
  function resolveTinyZ(hx, hy, force = tinyzForce) {
    // Plain f32 cannot read tiny-Z packed orbit words.
    if (fgpuForce === 'f32') return false;
    if (force === true) return true;
    if (force === false) return false;
    return wantTinyZPack(hx, hy, null);
  }
  // tinyzForce is null unless the URL pins tinyz=1 or tinyz=0.
  let tinyzForce = urlTinyZOverride();
  /** Hash fgpu=f32|f32e pins the GPU float tier; omitted → auto by zoom. */
  function urlFgpuOverride() {
    if (typeof location === 'undefined') return null;
    return hashFgpuOverride(location.hash);
  }
  // fgpuForce is null unless the URL pins fgpu=f32|f32e.
  let fgpuForce = urlFgpuOverride();
  let useTinyZ = resolveTinyZ(aim.hx, aim.hy, tinyzForce);

  function scaleFlushedToZero(v) {
    const x = realFrom(v);
    const n = Math.abs(toNumber(x));
    return !x.isZero() && !(n !== 0 && Number.isFinite(n));
  }

  /** Cached aspect updated by ResizeObserver / onResize (avoids DOM reflow in syncLocLabels). */
  let cachedStageAspect = 0;

  /** Label scale = shorter half-extent: hy on wide screens, hx on tall. */
  function displayScale(a = aim) {
    const hxN = Math.abs(toNumber(a.hx));
    if (!(hxN > 0) || !Number.isFinite(hxN)) return DEFAULT_SCALE_MIN;
    let aspect = cachedStageAspect > 0 ? cachedStageAspect : guessAspect();
    if (!(cachedStageAspect > 0) && typeof document !== 'undefined') {
      const el = document.getElementById('glcontrol');
      if (el && el.clientWidth > 0 && el.clientHeight > 0) {
        aspect = el.clientWidth / el.clientHeight;
      }
    }
    const hyN = hxN / Math.max(aspect, 1e-9);
    // wide (aspect>1): hy < hx → show hy; tall: hx < hy → show hx
    return Math.min(hxN, hyN);
  }

  let lastLocSyncMs = 0;
  let locSyncDirty = false;
  function syncLocLabels(a = aim, force = true) {
    const now = typeof performance !== 'undefined' ? performance.now() : 0;
    if (!force && now - lastLocSyncMs < 66) {
      locSyncDirty = true;
      return;
    }
    lastLocSyncMs = now;
    locSyncDirty = false;
    const dig = Math.max(2, digitsForScale(a.hx) | 0);
    showLoc = `center (${formatXY(a.x, dig)}, ${formatXY(a.y, dig)}) scale ${formatScalePhi(displayScale(a))}`;
  }
  syncLocLabels(aim);

  onMount(() => {
    let renderer = null;
    // Runtime cap learned if WebGPU/CPU rejects an allocation despite reported limits.
    let gpuBqaByteCap = 0;
    let learnedMaxBytes = 0;
    const MEM_GUESS_KEY = 'deepmandel_mem_guess_v1';
    const MIN_DEGRADE_ITERS = 65536;
    function readSavedMemoryGuess() {
      try {
        const raw = typeof localStorage !== 'undefined' ? localStorage.getItem(MEM_GUESS_KEY) : null;
        const n = Number(raw);
        return Number.isFinite(n) && n >= 128 * 1024 * 1024 ? Math.floor(n) : 0;
      } catch {
        return 0;
      }
    }
    function writeSavedMemoryGuess(bytes) {
      try {
        if (typeof localStorage === 'undefined') return;
        const n = Math.floor(Number(bytes) || 0);
        if (n >= 128 * 1024 * 1024) localStorage.setItem(MEM_GUESS_KEY, String(n));
        else localStorage.removeItem(MEM_GUESS_KEY);
      } catch { /* ignore */ }
    }
    let savedMaxBytes = readSavedMemoryGuess();
    // User opted into breaking soft phone/RAM limits via the degradation modal.
    let breakSafeLimits = false;

    function memoryBudget() {
      const storageLimit = renderer ? (renderer.storageLimit || 0) : 0;
      const compact = isCompactTimingUi();
      const deviceMemoryGb = (typeof navigator !== 'undefined' && Number(navigator.deviceMemory) > 0)
        ? Number(navigator.deviceMemory)
        : 0;
      return resolveMemoryBudget({
        compact,
        deviceMemoryGb,
        storageLimit,
        exportLognu,
        breakSafeLimits,
        learnedMaxBytes,
        savedMaxBytes,
        gpuBqaByteCap,
        minIters: MIN_ITERS,
        maxIters: MAX_AUTO_ITERS,
      });
    }

    function algoBudgetOpts() {
      return memoryBudget();
    }
    /** Tiling source image for the `tiling` coloring (loaded once, re-uploaded per device). */
    const TILE_IMAGE_URL = 'images/doge.jpg';
    /** @type {Promise<ImageBitmap|null>|null} */
    let tileImagePromise = null;
    let tileImageUploaded = false;

    /** Keep the footer float suffix in sync with the pipeline the next frame will use. */
    function refreshShowFloat(hx, hy = hx) {
      const subF64 = scaleFlushedToZero(hx) || scaleFlushedToZero(hy);
      const scale = subF64 ? 0 : viewHalfExtent(hx, hy);
      showFloat = gpuFloatSuffix({
        scale,
        subF64,
        fgpu: fgpuForce,
      });
    }
    refreshShowFloat(aim.hx, aim.hy);
    let redrawTimer = null;
    let resizeRequestId = 0;
    let dead = false;
    const ITER_STEP = 1.3;
    const MIN_ITERS = 2048;
    let prevIters = loadedIters != null ? loadedIters : MIN_ITERS;
    /** Last unscaled autoIterations result (before itersMult). */
    let prevAuto = loadedIters != null ? loadedIters : MIN_ITERS;
    /** Auto budget from the last finished frame; zoom-in seeds from this. */
    let committedAuto = prevAuto;
    /** User magnification of the auto heuristic: imax ≈ round(auto · itersMult). Default 1. */
    const ITERS_MULT_DEFAULT = 1;
    let itersMult = ITERS_MULT_DEFAULT;
    /** Hash `iters=` restore: use exact count once; set itersMult = exact/auto. */
    let pendingHashIters = exportLognu ? null : loadedIters;
    /** Export fixtures: exact hash iters (no auto / mult). */
    let exportItersExact = exportLognu && loadedIters != null ? loadedIters : null;
    let writingUrl = false;
    let presentRaf = 0;

    let mouseDownPos = null;
    let newAim = {};
    let isDrawingAim = false;
    let wheelTimer = null;
    let prevPhi = null;
    let prevCos = 1;
    let prevSin = 0;

    // Reference-point cache (scout / Newton).
    let cachedOrigin = null;
    let cachedAimKey = null;
    /** Last GPU-scout winner for temporal reuse on the next aim change. */
    let pendingWinner = null;
    /** Dedicated Web Workers for all heavy CPU calculations (ref, BLA/BQA, Newton, DE, autopilot). */
    const cpuWorker = createCpuWorkerClient({ maxBufferCache: isCompactTimingUi() ? 1 : 2 });
    /** @type {{x:any,y:any}[]} probe sites from last origin search */
    let searchProbes = [];
    let drawGen = 0;
    /** True while a single draw() worker is running (incl. draining after cancel). */
    let drawInFlight = false;
    /** Idempotent shutdown after GPU watchdog kill. */
    let deviceLostMarked = false;
    /** True while computePassAsync is between submit and fence (skip present on mobile). */
    let computeTileInFlight = false;
    /** Last time aim stopped changing (for settle-before-full-res on mobile). */
    let aimStableSince = performance.now();
    /** Latest-wins: another draw needed after the current worker exits. */
    let needsDraw = false;
    /** aimKey of the last fully completed progressive frame (empty until first finish). */
    let lastDrawnKey = '';
    /** Previous committed |hx| for zoom-in detection (NaN until first draw). */
    let prevHx = NaN;
    /** Exact -log10(|hx|) of the last committed/calibrated view (never underflows below 1e-308). */
    let prevLog10Hx = NaN;
    /** Scale ratio below this ⇒ zoom-in: seed scout from view center (match reload). */
    const ZOOM_IN_RATIO = 0.85;

    const control = controlCanvas;
    const ctx = control.getContext('2d');

    function syncControlSize() {
      const { w, h } = viewPixelSize();
      const bw = Math.max(1, Math.round(w));
      const bh = Math.max(1, Math.round(h));
      if (control.width !== bw || control.height !== bh) {
        control.width = bw;
        control.height = bh;
      }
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

    /**
     * Layout box for pointer mapping — same client box the GPU canvas paints into.
     * Cached via ResizeObserver so rAF / wheel / pan never trigger DOM reflows.
     */
    let cachedBoxW = 0;
    let cachedBoxH = 0;
    let boxDirty = true;
    const stageResizeObserver = typeof ResizeObserver === 'function'
      ? new ResizeObserver((entries) => {
        const entry = entries && entries[0];
        if (entry && entry.contentRect && entry.contentRect.width > 0 && entry.contentRect.height > 0) {
          cachedBoxW = entry.contentRect.width;
          cachedBoxH = entry.contentRect.height;
          cachedStageAspect = cachedBoxW / cachedBoxH;
          boxDirty = false;
        } else {
          boxDirty = true;
        }
      })
      : null;
    if (stageResizeObserver && gpuCanvas) {
      stageResizeObserver.observe(gpuCanvas);
    }

    function invalidateViewSize() {
      boxDirty = true;
    }

    function viewPixelSize() {
      if (boxDirty || cachedBoxW <= 0 || cachedBoxH <= 0) {
        const el = (gpuCanvas && gpuCanvas.clientWidth > 0) ? gpuCanvas : control;
        cachedBoxW = Math.max(1, el.clientWidth || 1);
        cachedBoxH = Math.max(1, el.clientHeight || 1);
        cachedStageAspect = cachedBoxW / cachedBoxH;
        boxDirty = false;
      }
      let aspect = cachedBoxW / cachedBoxH;
      if (gpuCanvas && gpuCanvas.width > 0 && gpuCanvas.height > 0) {
        aspect = gpuCanvas.width / Math.max(1, gpuCanvas.height);
      }
      return { w: cachedBoxW, h: cachedBoxH, aspect };
    }

    /** Canvas CSS-pixel width P for ΔC = 2|hx|/P (our half-width hx). */
    function digitPixels() {
      return Math.max(1, Math.round(viewPixelSize().w));
    }

    function autoDigitsFor(hx) {
      return digitsForScale(hx, { pixels: digitPixels() });
    }

    function currentDigits(hx = aim.hx) {
      return Math.max(MIN_DIGITS, Math.min(MAX_DIGITS, autoDigitsFor(hx)));
    }

    const ZOOM_LOG10_EPS = -Math.log10(ZOOM_IN_RATIO);

    function zoomInFromPrev(snap) {
      const lgNow = negLog10Abs(snap.hx);
      if (Number.isFinite(prevLog10Hx) && lgNow != null && Number.isFinite(lgNow)) {
        return (lgNow - prevLog10Hx) > ZOOM_LOG10_EPS;
      }
      const hxNow = Math.abs(toNumber(snap.hx));
      return Number.isFinite(prevHx) && prevHx > 0 && Number.isFinite(hxNow)
        && hxNow > 0 && (hxNow / prevHx) < ZOOM_IN_RATIO;
    }

    function zoomOutFromPrev(snap) {
      const lgNow = negLog10Abs(snap.hx);
      if (Number.isFinite(prevLog10Hx) && lgNow != null && Number.isFinite(lgNow)) {
        return (prevLog10Hx - lgNow) > ZOOM_LOG10_EPS;
      }
      const hxNow = Math.abs(toNumber(snap.hx));
      return Number.isFinite(prevHx) && prevHx > 0 && Number.isFinite(hxNow)
        && hxNow > 0 && (hxNow / prevHx) > (1 / ZOOM_IN_RATIO);
    }

    function finalizeBudget(autoBase, sameView) {
      let imax;
      let hashItersThisDraw = null;
      if (exportItersExact != null) {
        imax = exportItersExact;
      } else if (pendingHashIters != null) {
        imax = Math.floor(pendingHashIters);
        hashItersThisDraw = imax;
      } else {
        imax = Math.round(autoBase * itersMult);
      }
      imax = Math.max(MIN_ITERS, Math.floor(imax) || 0);
      return { autoBase, imax, hashItersThisDraw, sameView };
    }

    function maxAutoItersLimit(algo = showAlgo, hx = aim.hx) {
      const budget = memoryBudget();
      if (!(budget.maxSingleBytes > 0) && !(budget.maxTotalBytes > 0)) {
        return MAX_AUTO_ITERS;
      }
      const targetAlgo = (!lockAlgo && !algoPinned && algo === 'BQA') ? 'BLA' : algo;
      return maxItersForMemoryBudget(targetAlgo, hx, budget);
    }

    /**
     * Fast O(1) initial probe budget before the coarse escape-tail iteration tuner calibrates
     * exact minimal N* from the stride-16 GPU coarse pass.
     */
    function seedBudgetForView(snap, peakHint) {
      const hasPrev = Number.isFinite(prevLog10Hx) || (Number.isFinite(prevHx) && prevHx > 0);
      const zoomOut = hasPrev && zoomOutFromPrev(snap);
      const prior = Math.max(committedAuto || 0, zoomOut ? 0 : (prevAuto || 0));
      const seedIters = (hasPrev && prior > 0) ? prior : 0;
      return initialProbeBudget(snap.hx, {
        minIters: MIN_ITERS,
        maxIters: maxAutoItersLimit(showAlgo, snap.hx),
        pixels: digitPixels(),
        seedIters,
        zoomOut,
        peakHint,
      });
    }

    /** Iteration budget for a view: O(1) coarse escape-tail iteration tuner probe seed × user mult, or hash/export pin. */
    function computeBudget(snap, { reuseSameView = false } = {}) {
      const key = aimKey(snap);
      const sameView = !!(reuseSameView && cachedOrigin && cachedAimKey === key);
      let autoBase = prevAuto;
      if (!sameView && exportItersExact == null) {
        const peakHint = pendingWinner && pendingWinner.maxIter > 0
          ? pendingWinner.maxIter
          : 0;
        autoBase = seedBudgetForView(snap, peakHint);
      }
      return finalizeBudget(autoBase, sameView);
    }

    function applyPreviewBudget(snap, autoBase) {
      const { imax } = finalizeBudget(autoBase, false);
      if (pendingHashIters == null) prevAuto = autoBase;
      prevIters = imax;
      showIters = imax;
      if (!lockAlgo && !algoPinned) {
        const nextAlgo = autoAlgoForView(snap.hx, imax, algoBudgetOpts());
        if (nextAlgo !== showAlgo) showAlgo = nextAlgo;
      }
      refreshShowFloat(snap.hx, snap.hy);
    }

    /**
     * Show the initial probe budget immediately on aim change; the coarse escape-tail
     * iteration tuner then updates showIters to the exact minimal N* right after stride-16 lands.
     */
    function previewBudget() {
      if (exportLognu) return;
      const ratio = viewAspect();
      const snap = snapshotAim(aim);
      snap.hy = clone(realFrom(snap.hx, cameraSpec(snap.hx, currentDigits(snap.hx)))).divNumber(ratio);
      const peakHint = pendingWinner && pendingWinner.maxIter > 0 ? pendingWinner.maxIter : 0;
      applyPreviewBudget(snap, seedBudgetForView(snap, peakHint));
    }

    /**
     * Half-extents matching compute + present: hy = hx / aspect.
     * Never use raw aim.hy (URL often sets hy=hx) — that only feels right near center.
     */
    function aimHalfExtents() {
      const { w, h, aspect } = viewPixelSize();
      const dig = currentDigits();
      const spec = cameraSpec(aim.hx, dig);
      const hx = realFrom(aim.hx, spec);
      const hy = clone(hx).divNumber(aspect);
      aim.hx = hx;
      aim.hy = hy;
      return { w, h, aspect, hx, hy, dig, spec };
    }

    /**
     * clientXY → canvas CSS pixels in clientWidth/Height space.
     * Must NOT use raw (client - rect) with clientWidth: under browser zoom /
     * subpixel layout, rect.size ≠ clientSize and Y systematically drifts.
     */
    function clientToCanvas(clientX, clientY) {
      const el = (gpuCanvas && gpuCanvas.clientWidth > 0) ? gpuCanvas : control;
      const rect = el.getBoundingClientRect();
      const { w, h } = viewPixelSize();
      const rw = rect.width > 0 ? rect.width : w;
      const rh = rect.height > 0 ? rect.height : h;
      return {
        offsetX: ((clientX - rect.left) / rw) * w,
        offsetY: ((clientY - rect.top) / rh) * h,
      };
    }

    function eventOffsets(e) {
      return clientToCanvas(
        e.clientX != null ? e.clientX : 0,
        e.clientY != null ? e.clientY : 0,
      );
    }

    /**
     * Screen CSS pixel → complex plane. Matches shaders.wgsl.js / scout.js:
     *   ax = 2*x/w - 1
     *   ay = 1 - 2*y/h          (Y-up clip; top of screen → +ay)
     *   Δ = R_φ · (hx·ax, hy·ay)
     *   R_φ via rotor (sin φ, cos φ): (zx cos − zy sin, zx sin + zy cos)
     */
    function getPosFromXY(offsetX, offsetY) {
      trig();
      const { w, h, hx, hy, spec } = aimHalfExtents();
      const ax = 2 * offsetX / w - 1;
      const ay = 1 - 2 * offsetY / h;
      const zx = clone(hx).mulNumber(ax);
      const zy = clone(hy).mulNumber(ay);
      return {
        x: clone(realFrom(aim.x, spec)).add(clone(zx).mulNumber(prevCos).sub(clone(zy).mulNumber(prevSin))),
        y: clone(realFrom(aim.y, spec)).add(clone(zx).mulNumber(prevSin).add(clone(zy).mulNumber(prevCos))),
        px: offsetX,
        py: offsetY,
      };
    }

    function getPos(e) {
      const { offsetX, offsetY } = eventOffsets(e);
      return getPosFromXY(offsetX, offsetY);
    }

    const WHEEL_DEBOUNCE_MS = 120;
    /** Left/right click (and mobile tap / − button) zoom step: 4× in, ¼× out. */
    const CLICK_ZOOM_IN = 1 / 4;
    const CLICK_ZOOM_OUT = 4;
    /** Pinch zoom gain: PC trackpad + mobile two-finger (rotation stays 1:1). */
    const PINCH_ZOOM_GAIN = 1;

    /** Autopilot: continuous dive + boundary retarget. */
    const AUTOPILOT_SPEED = 1.8;
    const AUTOPILOT_STEER = 6.0;
    /** Dive with interactive warp, then settle a progressive frame. */
    const AUTOPILOT_DIVE_MS = 500;
    const AUTOPILOT_MIN_HX = 1e-40;
    let autopilotOn = false;
    let autopilotTarget = null;
    let lastAutopilotLogZoom = -Infinity;
    let autopilotRaf = 0;
    let autopilotLast = 0;
    let autopilotDiveStarted = 0;
    let autopilotSettling = false;
    let autopilotAcquireBusy = false;

    function stopAutopilot() {
      const wasOn = autopilotOn;
      autopilotOn = false;
      autopilotActive = false;
      autopilotSettling = false;
      autopilotAcquireBusy = false;
      autopilotTarget = null;
      if (autopilotRaf) {
        cancelAnimationFrame(autopilotRaf);
        autopilotRaf = 0;
      }
      if (wasOn && interactiveWarp) {
        endInteractiveWarp({ push: true });
      }
    }

    function interruptAutopilot() {
      if (autopilotOn || autopilotActive) stopAutopilot();
    }

    function maybeAcquireAutopilotTarget(force = false) {
      if (!autopilotOn || autopilotAcquireBusy) return;
      const logZ = negLog10Abs(aim.hx);
      if (logZ == null || !Number.isFinite(logZ)) return;
      const step = AUTOPILOT_LOG_STEP;
      if (!force && logZ - lastAutopilotLogZoom < step) return;
      autopilotAcquireBusy = true;
      lastAutopilotLogZoom = logZ;
      const maxIter = sampleItersForAutopilot(prevIters || showIters || 1000, aim.hx);
      cpuWorker.acquireAutopilotTarget(
        snapshotAim(aim),
        maxIter,
        { isStale: () => !autopilotOn || dead || deviceLostMarked },
      ).then((found) => {
        if (!autopilotOn || dead || deviceLostMarked) return;
        if (found) {
          autopilotTarget = { x: found.x, y: found.y };
        } else {
          lastAutopilotLogZoom -= step * 0.65;
        }
      }).catch((err) => {
        if (!isWorkerAbortError(err)) {
          lastAutopilotLogZoom -= step * 0.65;
        }
      }).finally(() => {
        autopilotAcquireBusy = false;
      });
    }

    function startAutopilot() {
      if (syncDeviceLost() || dead || deviceLostMarked || !renderer) return;
      autopilotOn = true;
      autopilotActive = true;
      autopilotTarget = { x: realFrom(aim.x), y: realFrom(aim.y) };
      lastAutopilotLogZoom = -Infinity;
      autopilotSettling = false;
      autopilotLast = performance.now();
      autopilotDiveStarted = autopilotLast;
      maybeAcquireAutopilotTarget(true);
      if (!autopilotRaf) autopilotRaf = requestAnimationFrame(autopilotTick);
    }

    onToggleAutopilot = () => {
      if (autopilotOn) stopAutopilot();
      else startAutopilot();
    };

    function autopilotTick(now) {
      if (!autopilotOn || dead || deviceLostMarked) {
        autopilotRaf = 0;
        return;
      }
      autopilotRaf = requestAnimationFrame(autopilotTick);

      if (autopilotSettling) {
        if (drawInFlight || interactiveWarp || needsDraw) return;
        autopilotSettling = false;
        autopilotDiveStarted = now;
        autopilotLast = now;
        maybeAcquireAutopilotTarget(false);
        return;
      }

      const dt = Math.min(0.05, Math.max(0.001, (now - autopilotLast) / 1000));
      autopilotLast = now;

      const dig = currentDigits(aim.hx);
      const spec = cameraSpec(aim.hx, dig);
      const steer = 1 - Math.exp(-AUTOPILOT_STEER * dt);
      if (autopilotTarget) {
        const ax = realFrom(aim.x, spec);
        const ay = realFrom(aim.y, spec);
        aim.x = clone(ax).add(clone(realFrom(autopilotTarget.x, spec)).sub(ax).mulNumber(steer));
        aim.y = clone(ay).add(clone(realFrom(autopilotTarget.y, spec)).sub(ay).mulNumber(steer));
      }

      const factor = Math.exp(-AUTOPILOT_SPEED * dt);
      const hxN = Math.abs(toNumber(aim.hx));
      if (!(hxN > 0) || !Number.isFinite(hxN) || hxN * factor < AUTOPILOT_MIN_HX) {
        stopAutopilot();
        return;
      }
      aim.hx = clone(realFrom(aim.hx, spec)).mulNumber(factor);
      aim.hy = clone(realFrom(aim.hy, spec)).mulNumber(factor);

      displayAim = liveFloatAim();
      commitAimChrome();
      if (!interactiveWarp) startInteractiveWarp();

      maybeAcquireAutopilotTarget(false);

      if (now - autopilotDiveStarted >= AUTOPILOT_DIVE_MS) {
        autopilotSettling = true;
        if (interactiveWarp) endInteractiveWarp({ push: false });
        else scheduleDraw();
      }
    }

    function aimKey(a) {
      return `${a.x}|${a.y}|${a.hx}|${a.phi || 0}`;
    }

    function clearRefCache() {
      cachedOrigin = null;
      cachedAimKey = null;
      pendingWinner = null;
      cpuWorker.clearCache();
      searchProbes = [];
      prevHx = NaN;
      prevLog10Hx = NaN;
    }

    /** GPU center/size. Sub-f64 views are already in units of σ. */
    function computeFrameAim(view) {
      if (view && view.sigma && view.sigma.m) {
        return {
          center: view.center,
          size: view.size,
          sigma: view.sigma,
        };
      }
      return {
        center: [view.offsetX, view.offsetY],
        size: [view.hx, view.hy],
      };
    }

    function snapshotAim(a) {
      return {
        x: realFrom(a.x),
        y: realFrom(a.y),
        hx: realFrom(a.hx),
        hy: realFrom(a.hy),
        phi: a.phi || 0,
      };
    }

    /** Canvas W/H — same aspect draw() uses for hy = hx / ratio. */
    function viewAspect() {
      return viewPixelSize().aspect;
    }

    // Cold start with empty hash: fit min(hx,hy)=2 to the real canvas aspect.
    if (!loadedAim) {
      aim = DEFAULT_AIM(viewAspect());
      syncLocLabels(aim);
    }

    /**
     * Present/transition aim: BD limbs + normalized binary scale (hxM · 2^hxExp2)
     * so forward-map warp works cleanly down to 1e-1000 without f64 underflow.
     * Always hy = hx / aspect so warp matches compute (URL aims often have hy=hx).
     */
    function floatAim(a) {
      const xBd = a.xBd != null ? a.xBd : realFrom(a.x);
      const yBd = a.yBd != null ? a.yBd : realFrom(a.y);
      const hxBd = a.hxBd != null ? a.hxBd : realFrom(a.hx);
      const x = toNumber(xBd);
      const y = toNumber(yBd);
      const hxRaw = toNumber(hxBd);
      const hx = Number.isFinite(hxRaw) && hxRaw !== 0 ? hxRaw : 1;
      const f = frexp(hxBd);
      const hxM = f.m !== 0 ? Math.abs(f.m) : 0.5;
      const hxExp2 = f.m !== 0 ? f.e : 1;
      const aspect = viewAspect();
      return {
        x: Number.isFinite(x) ? x : 0,
        y: Number.isFinite(y) ? y : 0,
        xBd,
        yBd,
        hxBd,
        hxM,
        hxExp2,
        hx,
        hy: hx / aspect,
        aspect,
        phi: a.phi || 0,
      };
    }

    /** Zero-allocation cached floatAim(aim) for idle rAF frames (100% forwardMapCache hit). */
    let cachedLiveAim = null;
    let cachedLiveAimSrc = null;
    let cachedLiveAimX = null;
    let cachedLiveAimY = null;
    let cachedLiveAimHx = null;
    let cachedLiveAimPhi = NaN;
    let cachedLiveAimAspect = NaN;

    function liveFloatAim() {
      const aspect = viewAspect();
      if (
        cachedLiveAim
        && cachedLiveAimSrc === aim
        && cachedLiveAimX === aim.x
        && cachedLiveAimY === aim.y
        && cachedLiveAimHx === aim.hx
        && cachedLiveAimPhi === (aim.phi || 0)
        && cachedLiveAimAspect === aspect
      ) {
        return cachedLiveAim;
      }
      cachedLiveAim = floatAim(aim);
      cachedLiveAimSrc = aim;
      cachedLiveAimX = aim.x;
      cachedLiveAimY = aim.y;
      cachedLiveAimHx = aim.hx;
      cachedLiveAimPhi = aim.phi || 0;
      cachedLiveAimAspect = aspect;
      return cachedLiveAim;
    }

    /** Materialize a mid-transition displayAim (base + offX/offY) into exact BD limbs. */
    function materializeAim(a) {
      if (!a || !a.base) return a;
      const base = a.base;
      const sf = a.scaleFactor || 1;
      const extraDig = sf > 0 && sf < 1 ? Math.ceil(-Math.log10(sf)) : 0;
      const dig = Math.max(16, autoDigitsFor(base.hxBd || base.hx) + extraDig);
      const spec = cameraSpec(base.hxBd || base.hx, dig);
      const hxBase = realFrom(base.hxBd, spec);
      const xBd = clone(realFrom(base.xBd, spec)).add(clone(hxBase).mulNumber(a.offX || 0));
      const yBd = clone(realFrom(base.yBd, spec)).add(clone(hxBase).mulNumber(a.offY || 0));
      const hxBd = clone(hxBase).mulNumber(sf);
      const f = frexp(hxBd);
      const aspect = a.aspect || viewAspect();
      const hxRaw = toNumber(hxBd);
      const hx = Number.isFinite(hxRaw) && hxRaw !== 0 ? hxRaw : 1;
      return {
        x: toNumber(xBd),
        y: toNumber(yBd),
        xBd,
        yBd,
        hxBd,
        hxM: f.m !== 0 ? Math.abs(f.m) : a.hxM,
        hxExp2: f.m !== 0 ? f.e : a.hxExp2,
        hx,
        hy: hx / aspect,
        aspect,
        phi: a.phi || 0,
      };
    }

    /** Float aim baked into prev_screen (full-res transition underlay). */
    let prevScreenAim = null;
    /** Float aim baked into prevCoarse (updated coarse snapshot from an interrupted render). */
    let prevCoarseAim = null;
    /** Float aim baked into current screen texture (updated every finished 1×1). */
    let screenAim = null;
    /** Float aim baked into current coarse texture (stride 16 or 4 before 1×1 finishes). */
    let coarseAim = null;
    /** Eased float aim (display camera for VS forward-map warp). */
    let displayAim = liveFloatAim();
    let transitionFrom = null;
    let transitionTo = null;
    let transitionStart = 0;
    let transitionDuration = 0;
    let transitionActive = false;
    /** Precomputed O(1) transition coefficients (zero Real ops per rAF frame). */
    let transitionLog2Ratio = 0;
    let transitionRatio = 1;
    let transitionRelDx = 0;
    let transitionRelDy = 0;
    let transitionDPhi = 0;
    /** Reusable displayAim object mutated in-place during active ease transitions. */
    const transitionLiveAim = {
      x: 0,
      y: 0,
      xBd: null,
      yBd: null,
      hxBd: null,
      hxM: 0.5,
      hxExp2: 1,
      hx: 1,
      hy: 1,
      aspect: 1,
      phi: 0,
      base: null,
      offX: 0,
      offY: 0,
      scaleFactor: 1,
    };
    let screenReady = false;
    /** Iteration budget of the committed full-res screen (for iters-only refine). */
    let screenImax = 0;
    let firstFrame = true;

    function easeInOutQuad(t) {
      const x = Math.max(0, Math.min(1, t));
      return x < 0.5 ? 2 * x * x : 1 - ((-2 * x + 2) ** 2) / 2;
    }

    /** Copy finished 1×1 screen → prev_screen (full-res only; also used by reuseEscaped). */
    function commitScreenToPrev() {
      if (!renderer || !renderer.hasScreen || !screenAim) return;
      renderer.commitPrevScreen();
      prevScreenAim = screenAim;
      prevCoarseAim = null;
    }

    /**
     * Snapshot the newest rendered texture (1×1 screen, or stride-4/16 coarse if
     * the previous aim hadn't finished 1×1 yet) into the transition underlay.
     */
    function commitBestToPrev() {
      if (!renderer) return;
      if (renderer.hasScreen && screenAim) {
        commitScreenToPrev();
        return;
      }
      if (renderer.bestPassStride > 1 && coarseAim) {
        renderer.commitPrevCoarse(renderer.bestPassStride);
        prevCoarseAim = coarseAim;
      }
    }

    function hasAnyVisualTexture() {
      return !!(renderer && (
        renderer.hasScreen
        || renderer.bestPassStride > 1
        || renderer.hasPrevScreen
        || renderer.hasPrevCoarse
      ));
    }

    function beginAimTransition(nextAim, fromOverride = null) {
      // Preserve any updated screen or coarse pass from an interrupted render first.
      commitBestToPrev();
      const to = floatAim(nextAim);
      if (!hasAnyVisualTexture()) {
        preferProgressive = true;
        transitionActive = false;
        transitionFrom = null;
        transitionTo = null;
        displayAim = to;
        return;
      }
      // Always start from the currently visible camera (displayAim), not a stale baked
      // texture aim — in deep zoom the 150ms ease often finishes long before the new frame
      // renders, so a follow-up zoom in/out must continue smoothly from displayAim.
      const rawFrom = fromOverride
        ? materializeAim(fromOverride)
        : (displayAim
          ? materializeAim(displayAim)
          : (screenAim || coarseAim || prevCoarseAim || prevScreenAim || liveFloatAim()));
      // Drop stale screen/coarse slots once committed to prev so:
      //  1. GPU scout cannot overwrite a live coarse_16 texture on screen,
      //  2. resolvePresentMode() stays in TRANSITION after the 150ms ease until 1×1 lands,
      //  3. updateDisplayAim's commitScreenToPrev() at t=1 cannot stomp prevCoarse with old screen.
      if (renderer && renderer.hasAnyPrev) {
        renderer.beginProgressive();
        screenReady = false;
        screenAim = null;
        coarseAim = null;
      }
      const log2Ratio = Math.log2(to.hxM / rawFrom.hxM) + (to.hxExp2 - rawFrom.hxExp2);
      const ratio = Math.abs(log2Ratio) <= 50 ? Math.pow(2, log2Ratio) : (log2Ratio > 0 ? Infinity : 0);
      const relDx = deltaDivScale(to.xBd, rawFrom.xBd, rawFrom.hxM, rawFrom.hxExp2);
      const relDy = deltaDivScale(to.yBd, rawFrom.yBd, rawFrom.hxM, rawFrom.hxExp2);
      const distNorm = Math.hypot(relDx, relDy);
      // Extreme landmark teleports (>4096× zoom jump or >20 viewports away): snap cleanly
      // instead of flying through 1-pixel solid-color space.
      if (
        !Number.isFinite(log2Ratio)
        || Math.abs(log2Ratio) > 12
        || !Number.isFinite(distNorm)
        || distNorm > 20 * Math.max(1, ratio)
      ) {
        preferProgressive = true;
        transitionActive = false;
        transitionFrom = null;
        transitionTo = null;
        displayAim = to;
        return;
      }
      preferProgressive = false;
      transitionFrom = rawFrom;
      transitionTo = to;
      transitionLog2Ratio = log2Ratio;
      transitionRatio = ratio;
      transitionRelDx = relDx;
      transitionRelDy = relDy;
      transitionDPhi = angleDelta(to.phi || 0, rawFrom.phi || 0);
      transitionStart = performance.now();
      transitionDuration = 150;
      transitionActive = true;
      displayAim = rawFrom;
    }

    /**
     * Smooth interactive ease whenever any visual texture (1×1, coarse, or prev) exists —
     * even if the previous aim hadn't finished rendering yet.
     * @param nextAim
     * @param {{ ease?: boolean }} [opts]
     */
    function presentAfterAimChange(nextAim, opts = {}) {
      const wantEase = opts.ease !== false && hasAnyVisualTexture();
      if (wantEase) {
        beginAimTransition(nextAim);
        return;
      }
      commitBestToPrev();
      preferProgressive = true;
      transitionActive = false;
      transitionFrom = null;
      transitionTo = null;
      if (renderer && renderer.hasAnyPrev) {
        renderer.beginProgressive();
        screenReady = false;
        screenAim = null;
        coarseAim = null;
      }
      displayAim = floatAim(nextAim);
    }

    function updateDisplayAim(now = performance.now()) {
      if (!transitionActive || !transitionFrom || !transitionTo) {
        displayAim = liveFloatAim();
        return;
      }
      const t = transitionDuration > 0
        ? easeInOutQuad((now - transitionStart) / transitionDuration)
        : 1;
      if (t >= 1) {
        displayAim = transitionTo;
        transitionActive = false;
        transitionFrom = null;
        transitionTo = null;
        // Transition done: promote latest finished 1×1 to prev for the next zoom.
        commitScreenToPrev();
        return;
      }
      // Pivot-locked exponential zoom: O(1) pure f64, zero Real allocations per frame.
      const s = Math.pow(2, transitionLog2Ratio * t);
      const u = Math.abs(transitionRatio - 1) > 1e-4
        ? (s - 1) / (transitionRatio - 1)
        : t;
      const log2m = Math.log2(transitionFrom.hxM) + transitionLog2Ratio * t;
      const expShift = Math.floor(log2m) + 1;
      let hxM = Math.pow(2, log2m - expShift);
      let hxExp2 = transitionFrom.hxExp2 + expShift;
      if (hxM >= 1) { hxM *= 0.5; hxExp2 += 1; }
      else if (hxM < 0.5) { hxM *= 2; hxExp2 -= 1; }
      const aspect = viewAspect();
      const hx = hxExp2 > -1020 && hxExp2 < 1020 ? hxM * Math.pow(2, hxExp2) : transitionFrom.hx;
      transitionLiveAim.base = transitionFrom;
      transitionLiveAim.offX = transitionRelDx * u;
      transitionLiveAim.offY = transitionRelDy * u;
      transitionLiveAim.scaleFactor = s;
      transitionLiveAim.x = transitionFrom.x;
      transitionLiveAim.y = transitionFrom.y;
      transitionLiveAim.xBd = transitionFrom.xBd;
      transitionLiveAim.yBd = transitionFrom.yBd;
      transitionLiveAim.hxBd = transitionFrom.hxBd;
      transitionLiveAim.hxM = hxM;
      transitionLiveAim.hxExp2 = hxExp2;
      transitionLiveAim.hx = hx;
      transitionLiveAim.hy = hx / aspect;
      transitionLiveAim.aspect = aspect;
      transitionLiveAim.phi = (transitionFrom.phi || 0) + transitionDPhi * t;
      displayAim = transitionLiveAim;
    }

    function runDraw() {
      return draw().catch((err) => {
        if (isWorkerAbortError(err)) return;
        console.error(err);
        if (isGpuStorageError(err)) {
          markGpuStorageLimit(gpuErrorText(err));
          return;
        }
        if (deviceLostMarked || (renderer && renderer.lost)) {
          markDeviceLost(renderer && renderer.lostReason
            ? renderer.lostReason
            : gpuErrorText(err));
          showTiming = 'GPU lost';
          return;
        }
        showTiming = String(err.message || err);
      });
    }

    /**
     * Single-worker pump: mark latest-wins work; cancel in-flight progressive;
     * start draw only when idle (finally restarts if needsDraw).
     */
    scheduleDraw = () => {
      if (syncDeviceLost()) return;
      if (!renderer || dead || deviceLostMarked) return;
      clearTimeout(redrawTimer);
      needsDraw = true;
      if (drawInFlight) {
        // Cancel storm: reset settle clock so stride 4/1 waits for a quiet window.
        drawGen += 1;
        aimStableSince = performance.now();
        cpuWorker.cancelPrep();
        return;
      }
      needsDraw = false;
      runDraw();
    };

    async function searchFromNewton(viewAim = aim, imax = prevIters, dig = currentDigits(), gen = drawGen) {
      const found = await cpuWorker.searchNewton(viewAim, imax, dig, {
        isStale: () => dead || gen !== drawGen,
      });
      return {
        origin: { x: found.x, y: found.y },
        method: found.method || 'newton',
        probes: found.probes || [],
        peakIters: found.peakIters || 0,
      };
    }

    /** Export/fixtures: view center (deterministic, no scout). */
    function pickOriginCenter(viewAim = aim) {
      const key = aimKey(viewAim);
      if (cachedOrigin && cachedAimKey === key) {
        return { origin: cachedOrigin, method: 'cached', probes: searchProbes };
      }
      return { origin: { x: viewAim.x, y: viewAim.y }, method: 'center', probes: [] };
    }

    /**
     * Optimal Hybrid Scout Workflow:
     *   1. Coarse GPU scout pass seeded from the previous frame's reference (or viewport
     *      center on cold start / zoom-in) to find the winning pixel (deepest orbit).
     *   2. Trace the winning scout coordinate's probe orbit (`<= 65536`) and record
     *      running-minimum (atom-domain) candidate periods `P`.
     *   3. Run Newton–Raphson refinement on `f_c^P(0) = 0`:
     *      - Converges in view → lock periodic nucleus (`M = P`, exact `Z_P = 0` wrap).
     *      - Diverges (chaos / filament) → fall back directly to the raw winning scout
     *        coordinate and reuse its already-computed probe orbit via `extendReference`.
     *
     * Export/fixtures skip this and keep pickOriginCenter() for determinism.
     * @param viewAim aim snapshot for this pass (live `aim` may move during awaits)
     */
    async function pickOriginViaScout(imax, dig, viewAim = aim, gen = drawGen) {
      const isStale = () => dead || gen !== drawGen;
      // Match webgpu scout ceiling (16-bit packed iter).
      const scoutImax = Math.min(imax | 0, 65535);
      const zoomIn = zoomInFromPrev(viewAim);
      const centerOrigin = { x: realFrom(viewAim.x), y: realFrom(viewAim.y) };

      // Temporal reuse: previous scout winner still deep → use directly (not on zoom-in).
      // Cached path still counts as scout time = 0 (no GPU/CPU work).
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
        seedOrigin = centerOrigin;
      }

      // Step 1: Prepare seed orbit inside the CPU worker (without running Newton yet).
      // Fast-path: if the seed is central and already survives to scoutImax,
      // skip the GPU scout pass (no extra scout pipeline compile or GPU readback stall)
      // and avoid building a throwaway 65k BQA/BLA table when imax > scoutImax.
      const t0 = performance.now();
      const seedCentral = seedOrigin === centerOrigin || originInView(seedOrigin, viewAim, 0.5);
      const seedRes = await cpuWorker.scoutSeed({
        seedOrigin,
        viewAim,
        scoutImax,
        imax,
        dig,
        algo: showAlgo,
        tinyz: useTinyZ,
        seedCentral,
      }, { isStale });
      if (isStale()) throw new WorkerAbortError();

      if (seedRes.outcome === 'nucleus-cached') {
        pendingWinner = null;
        return {
          origin: seedRes.origin,
          method: 'scout-nucleus',
          probes: [{ x: seedRes.origin.x, y: seedRes.origin.y }],
          scoutMs: performance.now() - t0,
          peakIters: imax,
          seedPrepared: seedRes.prepared,
        };
      }
      if (seedRes.outcome === 'nucleus') {
        pendingWinner = null;
        return {
          origin: seedRes.origin,
          method: 'scout-nucleus',
          probes: [{ x: seedRes.origin.x, y: seedRes.origin.y }],
          scoutMs: performance.now() - t0,
          peakIters: imax,
          precomputedRefId: seedRes.precomputedRefId,
        };
      }
      if (seedRes.outcome === 'seed-cap') {
        return {
          origin: seedRes.origin,
          method: 'scout-seed-cap',
          probes: [{ x: seedRes.origin.x, y: seedRes.origin.y }],
          scoutMs: performance.now() - t0,
          peakIters: scoutImax,
          precomputedRefId: seedRes.precomputedRefId,
          precomputedBudget: seedRes.precomputedBudget,
        };
      }

      const seedPrepared = seedRes.prepared;
      const seedRefMeta = seedPrepared && seedPrepared.refMeta;
      // If the seed itself is already a cached periodic nucleus, reuse it directly.
      if (seedRefMeta && seedRefMeta.periodic) {
        pendingWinner = null;
        return {
          origin: seedPrepared.origin,
          method: 'scout-nucleus',
          probes: [{ x: seedPrepared.origin.x, y: seedPrepared.origin.y }],
          scoutMs: performance.now() - t0,
          peakIters: imax,
          seedPrepared,
        };
      }
      // If the seed is central and already survived the entire frame budget (imax <= scoutImax),
      // no viewport pixel can beat it — skip GPU scout pipeline compile & readback completely.
      if (seedCentral && seedRefMeta && seedRefMeta.M >= scoutImax) {
        return {
          origin: seedPrepared.origin,
          method: zoomIn ? 'center' : 'scout-seed',
          probes: [{ x: seedPrepared.origin.x, y: seedPrepared.origin.y }],
          scoutMs: performance.now() - t0,
          peakIters: scoutImax,
          seedPrepared,
        };
      }

      const rotor = [Math.sin(viewAim.phi || 0), Math.cos(viewAim.phi || 0)];
      const scoutFrame = {
        rotor,
        ...computeFrameAim(seedPrepared.view),
        imax: scoutImax,
        orbit: seedPrepared.orbit,
        blaBuffer: seedPrepared.blaBuffer,
        blaPlan: seedPrepared.blaPlan,
        fgpu: fgpuForce,
      };
      if (renderer.ensurePipelineForFrame) {
        await renderer.ensurePipelineForFrame(scoutFrame, { scout: true, trackWinner: true });
        if (isStale()) throw new WorkerAbortError();
      }
      renderer.scout(scoutFrame);
      await renderer.device.queue.onSubmittedWorkDone();
      if (renderer && !renderer.lost) renderer.finishPass(0);
      if (isStale()) throw new WorkerAbortError();
      if (deviceLostMarked || (renderer && renderer.lost)) {
        markDeviceLost(renderer && renderer.lostReason ? renderer.lostReason : 'GPU device lost');
        throw new Error(renderer && renderer.lostReason ? renderer.lostReason : 'GPU device lost');
      }
      const winner = await renderer.readWinner();
      if (isStale()) throw new WorkerAbortError();

      if (!winner || !(winner.maxIter > 0)) {
        const fb = await searchFromNewton(viewAim, imax, dig, gen);
        const scoutMs = performance.now() - t0;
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
        origin: { x: realFrom(found.x), y: realFrom(found.y) },
        maxIter: winner.maxIter,
        pixelIndex: winner.pixelIndex,
      };

      // Decide whether the winning scout pixel is strictly better than the seed.
      const hitScoutCeil = winner.maxIter >= scoutImax - 1;
      const seedSurvived = seedRefMeta && seedRefMeta.M >= scoutImax;
      const preferWinner = shouldUpgradeOrigin(winner, scoutImax) || (!seedSurvived && hitScoutCeil);

      // Step 2 & 3: Running-minimum period detection + Newton nucleus lock-in on the
      // deepest surviving candidate (when imax >= 65536 and precision <= 160 digits).
      const wantNucleusSearch = imax >= 65536 && dig <= 160 && (seedSurvived || hitScoutCeil);
      if (wantNucleusSearch) {
        if (!preferWinner && seedSurvived) {
          const nucRes = await cpuWorker.scoutNucleus({
            targetOrigin: seedPrepared.origin,
            viewAim,
            dig,
            imax,
            probeCap: imax,
            reuseSeedRefId: seedRes.seedRefId,
          }, { isStale });
          if (nucRes.found) {
            pendingWinner = null;
            return {
              origin: nucRes.origin,
              method: 'scout-nucleus',
              probes: [{ x: nucRes.origin.x, y: nucRes.origin.y }],
              scoutMs: performance.now() - t0,
              peakIters: imax,
              precomputedRefId: nucRes.precomputedRefId,
            };
          }
        } else {
          // Trace probe orbit at the winning scout coordinate (<= 65536 steps) and test
          // running-minimum periods via Newton; on divergence reuse `probe` directly.
          const probeCap = Math.min(imax, 65536);
          const nucRes = await cpuWorker.scoutNucleus({
            targetOrigin: pendingWinner.origin,
            viewAim,
            dig,
            imax,
            probeCap,
            reuseSeedRefId: 0,
          }, { isStale });
          if (nucRes.found) {
            pendingWinner = null;
            return {
              origin: nucRes.origin,
              method: 'scout-nucleus',
              probes: [{ x: nucRes.origin.x, y: nucRes.origin.y }],
              scoutMs: performance.now() - t0,
              peakIters: imax,
              precomputedRefId: nucRes.precomputedRefId,
            };
          }
          // Newton diverged (chaos/filament) → fall back to raw winning scout coordinate
          // reusing its already-computed probe orbit via extendReference.
          return {
            origin: pendingWinner.origin,
            method: 'scout',
            probes: [{ x: found.x, y: found.y }],
            scoutMs: performance.now() - t0,
            peakIters: winner.maxIter,
            precomputedRefId: nucRes.precomputedRefId,
            precomputedBudget: nucRes.precomputedBudget,
          };
        }
      }

      // Attach seedPrepared so draw can extendReference when full imax > scoutImax (worker cache warmed).
      const keepSeed = () => ({
        origin: seedPrepared.origin,
        method: zoomIn ? 'center' : 'scout-seed',
        probes: [{ x: found.x, y: found.y }],
        scoutMs: performance.now() - t0,
        peakIters: winner.maxIter,
        seedPrepared,
      });

      if (imax > scoutImax && hitScoutCeil && seedSurvived) {
        return { ...keepSeed(), method: 'scout-seed-cap' };
      }
      if (preferWinner) {
        return {
          origin: pendingWinner.origin,
          method: 'scout',
          probes: [{ x: found.x, y: found.y }],
          scoutMs: performance.now() - t0,
          peakIters: winner.maxIter,
        };
      }

      return keepSeed();
    }

    function formatItersCompact(n) {
      const v = Math.max(0, Math.round(Number(n) || 0));
      if (v >= 1000000) return `${(v / 1000000).toFixed(1).replace(/\.0$/, '')}M`;
      if (v >= 1000) return `${Math.round(v / 1000)}k`;
      return String(v);
    }

    function formatMiB(bytes) {
      return `${Math.max(1, Math.round((Number(bytes) || 0) / (1024 * 1024)))} MiB`;
    }

    function tightenLearnedBudget(failedIters, failedAlgo, hx, explicitFailedBytes = 0) {
      if (failedIters <= MIN_DEGRADE_ITERS && !(explicitFailedBytes >= 1024 * 1024)) return;
      if (explicitFailedBytes > 0 && explicitFailedBytes < 1024 * 1024) return;
      const minLv = blaMinLevelForScale(hx, failedIters);
      const est = estimateTotalBytes(failedIters, failedAlgo, minLv);
      const curBudget = memoryBudget().maxTotalBytes || 0;
      const basis = explicitFailedBytes > 0
        ? (est > 0 ? Math.min(est, explicitFailedBytes) : explicitFailedBytes)
        : (curBudget > 0 && est > curBudget ? curBudget : est);
      if (basis > 0) {
        const nextCap = Math.max(16 * 1024 * 1024, Math.floor(basis * 0.65));
        learnedMaxBytes = learnedMaxBytes > 0 ? Math.min(learnedMaxBytes, nextCap) : nextCap;
        if (savedMaxBytes > 0 && nextCap < savedMaxBytes && isCompactTimingUi()) {
          savedMaxBytes = nextCap >= 128 * 1024 * 1024 ? nextCap : 0;
          writeSavedMemoryGuess(savedMaxBytes);
        }
      }
      if (failedAlgo === 'BQA' && explicitFailedBytes >= 1024 * 1024) {
        gpuBqaByteCap = gpuBqaByteCap > 0
          ? Math.min(gpuBqaByteCap, explicitFailedBytes - 1)
          : explicitFailedBytes - 1;
      }
    }

    function computeDegradeProposal(requestedIters, requestedAlgo, hx) {
      const budget = memoryBudget();
      let prop = fitMemoryBudget({
        desiredIters: requestedIters,
        algo: requestedAlgo,
        algoPinned: !!lockAlgo,
        hx,
        budget,
      });
      if (prop.algo === requestedAlgo && prop.iters >= requestedIters && requestedIters > MIN_DEGRADE_ITERS) {
        const reduced = Math.max(MIN_DEGRADE_ITERS, Math.floor(requestedIters * 0.65));
        prop = fitMemoryBudget({
          desiredIters: reduced,
          algo: requestedAlgo === 'BQA' && !lockAlgo ? 'BLA' : requestedAlgo,
          algoPinned: !!lockAlgo,
          hx,
          budget,
        });
      }
      return prop;
    }

    function fitsHardwareLimit(requestedIters, requestedAlgo, hx) {
      const hardLimit = renderer ? (renderer.storageLimit || 0) : 0;
      if (!(hardLimit > 0)) return true;
      if (orbitBufferBytes(requestedIters) > hardLimit) return false;
      if (requestedAlgo === 'PT') return true;
      const baseMin = blaMinLevelForScale(hx, requestedIters);
      return minLevelForMemoryBudget(requestedIters, requestedAlgo, baseMin, hardLimit) >= 0;
    }

    function openDegradationModal({
      proposal,
      requestedAlgo,
      requestedIters,
      reason,
      isLost = false,
      canCancel = false,
      allowBreakLimit = !breakSafeLimits && fitsHardwareLimit(requestedIters, requestedAlgo, aim.hx),
      pinnedHashIters = null,
      requestedMult = itersMult,
      previousIters = prevIters,
      previousAuto = prevAuto,
      previousMult = itersMult,
    }) {
      if (presentRaf) {
        cancelAnimationFrame(presentRaf);
        presentRaf = 0;
      }
      computeTileInFlight = false;
      drawGen += 1;
      needsDraw = false;

      const hasDegrade = proposal && (proposal.algo !== requestedAlgo || proposal.iters < requestedIters);
      const iterBase = proposal ? proposal.iters : requestedIters;
      const halfIters = Math.max(MIN_DEGRADE_ITERS, Math.floor(iterBase * 0.5));
      const iterTargetAlgo = proposal
        ? proposal.algo
        : (requestedAlgo === 'BQA' && !lockAlgo ? 'BLA' : requestedAlgo);
      const iterDegradeProposal = (iterBase > MIN_DEGRADE_ITERS && halfIters < Math.min(requestedIters, iterBase))
        ? fitMemoryBudget({
            desiredIters: halfIters,
            algo: iterTargetAlgo,
            algoPinned: !!(lockAlgo || algoPinned || iterTargetAlgo === 'PT'),
            hx: aim.hx,
            budget: memoryBudget(),
          })
        : null;
      gpuLostTitle = isLost ? 'GPU device lost' : 'Memory limit reached';
      gpuLostBody = reason || (isLost
        ? 'Rendering was interrupted — common on phones when zooming or using high iterations.'
        : 'Requested settings exceed safe device memory.');
      const reqBytes = estimateTotalBytes(
        requestedIters,
        requestedAlgo,
        blaMinLevelForScale(aim.hx, requestedIters),
      );
      gpuLostMessage = proposal
        ? `Requested ${requestedAlgo} · ${formatItersCompact(requestedIters)} (~${formatMiB(reqBytes)})`
          + ` → safe ${proposal.algo} · ${formatItersCompact(proposal.iters)} (~${formatMiB(proposal.fittedBytes)})`
        : '';
      gpuDegradeLabel = hasDegrade
        ? `Degrade to ${proposal.algo} · ${formatItersCompact(proposal.iters)} iters`
        : (isLost ? '' : 'Degrade & Continue');
      gpuIterDegradeLabel = (iterDegradeProposal && iterDegradeProposal.iters < Math.min(requestedIters, iterBase))
        ? `Reduce to ${formatItersCompact(iterDegradeProposal.iters)} iters`
        : '';
      gpuOverrideLabel = allowBreakLimit
        ? `Ignore limit (${formatItersCompact(requestedIters)})`
        : '';
      gpuDismissLabel = isLost ? 'Ignore' : '';
      canCancelDegrade = !!canCancel && !isLost;
      gpuRetrying = false;

      onDegradeGpu = () => {
        if (dead || gpuRetrying) return;
        const target = proposal || computeDegradeProposal(requestedIters, requestedAlgo, aim.hx);
        if (!lockAlgo && target.algo !== requestedAlgo) {
          algoPinned = true;
        }
        showAlgo = target.algo;
        pendingHashIters = pinnedHashIters != null ? target.iters : null;
        itersMult = ITERS_MULT_DEFAULT;
        prevAuto = target.iters;
        committedAuto = target.iters;
        prevIters = target.iters;
        showIters = target.iters;
        lastDrawnKey = '';
        cachedAimKey = null;
        refreshShowFloat(aim.hx, aim.hy);
        persistUrl({ replace: true });
        gpuRetrying = true;
        if (typeof location !== 'undefined' && typeof location.reload === 'function') {
          location.reload();
        }
      };

      onDegradeItersGpu = () => {
        if (dead || gpuRetrying || !iterDegradeProposal) return;
        if (!lockAlgo && iterDegradeProposal.algo !== requestedAlgo) {
          algoPinned = true;
        }
        showAlgo = iterDegradeProposal.algo;
        pendingHashIters = iterDegradeProposal.iters;
        itersMult = ITERS_MULT_DEFAULT;
        prevAuto = iterDegradeProposal.iters;
        committedAuto = iterDegradeProposal.iters;
        prevIters = iterDegradeProposal.iters;
        showIters = iterDegradeProposal.iters;
        lastDrawnKey = '';
        cachedAimKey = null;
        refreshShowFloat(aim.hx, aim.hy);
        persistUrl({ replace: true });
        gpuRetrying = true;
        if (typeof location !== 'undefined' && typeof location.reload === 'function') {
          location.reload();
        }
      };

      onOverrideLimits = () => {
        if (dead || gpuRetrying) return;
        breakSafeLimits = true;
        learnedMaxBytes = 0;
        gpuBqaByteCap = 0;
        showAlgo = requestedAlgo;
        if (pinnedHashIters != null) {
          pendingHashIters = pinnedHashIters;
        }
        itersMult = requestedMult;
        prevIters = requestedIters;
        showIters = requestedIters;
        lastDrawnKey = '';
        cachedAimKey = null;
        refreshShowFloat(aim.hx, aim.hy);
        persistUrl({ replace: true });
        gpuDegradeLabel = '';
        gpuIterDegradeLabel = '';
        gpuOverrideLabel = '';
        gpuDismissLabel = '';
        canCancelDegrade = false;
        if (deviceLostMarked || !renderer || renderer.lost) {
          retryAfterGpuLoss();
          return;
        }
        gpuLostOpen = false;
        gpuLostMessage = '';
        if (!presentRaf) {
          presentRaf = requestAnimationFrame(presentLoop);
        }
        scheduleDraw();
      };

      onCancelDegrade = () => {
        gpuLostOpen = false;
        gpuLostMessage = '';
        gpuDegradeLabel = '';
        gpuIterDegradeLabel = '';
        gpuOverrideLabel = '';
        gpuDismissLabel = '';
        canCancelDegrade = false;
        pendingHashIters = null;
        itersMult = previousMult;
        prevAuto = previousAuto;
        prevIters = previousIters;
        showIters = previousIters;
        syncLocLabels(aim);
        persistUrl({ replace: true });
        if (!deviceLostMarked && renderer && !renderer.lost && !presentRaf) {
          presentRaf = requestAnimationFrame(presentLoop);
        }
      };

      onDismissGpuLost = () => {
        if (dead || gpuRetrying) return;
        gpuLostOpen = false;
        gpuLostMessage = '';
        gpuDegradeLabel = '';
        gpuIterDegradeLabel = '';
        gpuOverrideLabel = '';
        gpuDismissLabel = '';
        canCancelDegrade = false;
      };

      gpuLostOpen = true;
    }

    function stopGpuUi(reason) {
      const msg = String(reason || 'GPU device lost');
      try {
        window.__gpuDeviceLost = { reason: msg };
      } catch { /* ignore */ }
      // Stop rAF immediately — finish() throws every frame after loss and freezes
      // mobile tabs so even reload fails until the tab is discarded.
      // User retries via overlay (recreates GPU only; keeps preparedCache/aim).
      if (presentRaf) {
        cancelAnimationFrame(presentRaf);
        presentRaf = 0;
      }
      computeTileInFlight = false;
      drawGen += 1;
      needsDraw = false;
      gpuDegradeLabel = '';
      gpuIterDegradeLabel = '';
      gpuOverrideLabel = '';
      gpuDismissLabel = 'Ignore';
      canCancelDegrade = false;
      onDismissGpuLost = () => {
        if (dead || gpuRetrying) return;
        gpuLostOpen = false;
        gpuLostMessage = '';
        gpuDismissLabel = '';
      };
      gpuLostMessage = msg;
      gpuLostOpen = true;
      gpuRetrying = false;
      return msg;
    }

    function markDeviceLost(reason) {
      if (deviceLostMarked) return;
      deviceLostMarked = true;
      breakSafeLimits = false;
      tightenLearnedBudget(showIters, showAlgo, aim.hx);
      const prop = computeDegradeProposal(showIters, showAlgo, aim.hx);
      if (prop && (prop.algo !== showAlgo || prop.iters < showIters)) {
        try { window.__gpuDeviceLost = { reason: String(reason || 'GPU device lost') }; } catch { /* ignore */ }
        showTiming = 'GPU lost';
        openDegradationModal({
          proposal: prop,
          requestedAlgo: showAlgo,
          requestedIters: showIters,
          reason: 'Rendering was interrupted — try degrading to lower memory usage or retry.',
          isLost: true,
          canCancel: false,
        });
        return;
      }
      const msg = stopGpuUi(reason || 'GPU device lost');
      console.error('GPU device lost:', msg);
      showTiming = 'GPU lost';
      gpuLostTitle = 'GPU device lost';
      gpuLostBody =
        'Rendering was interrupted — common on phones when zooming before a frame finishes.';
    }

    function markGpuStorageLimit(reason) {
      if (deviceLostMarked) return;
      deviceLostMarked = true;
      const msg = stopGpuUi(String(reason || 'GPU storage is too small for this view').replace(/^GpuStorageLimitError:\s*/, ''));
      console.error('GPU storage limit:', msg);
      showTiming = 'GPU storage';
      gpuLostTitle = 'GPU storage too small';
      gpuLostBody = msg;
    }

    /** present() can set renderer.lost without throwing; surface that in the UI. */
    function syncDeviceLost() {
      if (deviceLostMarked || !renderer || !renderer.lost) return false;
      markDeviceLost(renderer.lostReason || 'GPU device lost');
      return true;
    }

    function watchDeviceLost(gpu) {
      if (!gpu || !gpu.device) return;
      gpu.device.lost.then((info) => {
        if (dead || renderer !== gpu) return;
        markDeviceLost((info && info.message) || gpu.lostReason || 'GPU device lost');
      });
    }

    /**
     * Recreate WebGPU device + pipelines only. Keep aim, cachedOrigin,
     * pendingWinner, preparedCache (orbit/BLA) so retry skips scout/CPU prep.
     */
    async function retryAfterGpuLoss() {
      if (dead || gpuRetrying) return;
      gpuRetrying = true;
      gpuLostMessage = 'Retrying…';
      try {
        if (presentRaf) {
          cancelAnimationFrame(presentRaf);
          presentRaf = 0;
        }
        const old = renderer;
        renderer = null;
        if (old) {
          try { old.destroy(); } catch { /* ignore */ }
        }
        // GPU textures are gone; CPU caches stay.
        screenReady = false;
        screenAim = null;
        coarseAim = null;
        prevScreenAim = null;
        prevCoarseAim = null;
        transitionActive = false;
        transitionFrom = null;
        transitionTo = null;
        preferProgressive = true;
        // Fresh device: the tiling texture must be re-uploaded.
        tileImageUploaded = false;

        renderer = await createRenderer(gpuCanvas, { gpuTimestamps: exportLognu, coloring });
        if (dead) {
          renderer.destroy();
          renderer = null;
          return;
        }
        refreshShowFloat(aim.hx, aim.hy);
        // Allow applyColoring / scheduleDraw (they guard on deviceLostMarked).
        deviceLostMarked = false;
        const ok = await applyColoring(coloring);
        if (dead) {
          renderer.destroy();
          renderer = null;
          return;
        }
        if (!ok || renderer.lost) {
          throw new Error(renderer && renderer.lostReason
            ? renderer.lostReason
            : 'GPU still unavailable');
        }
        watchDeviceLost(renderer);
        gpuLostOpen = false;
        gpuLostMessage = '';
        gpuDegradeLabel = '';
        gpuIterDegradeLabel = '';
        gpuOverrideLabel = '';
        gpuDismissLabel = '';
        canCancelDegrade = false;
        try { delete window.__gpuDeviceLost; } catch { /* ignore */ }
        showTiming = '…';
        presentRaf = requestAnimationFrame(presentLoop);
        // Keep preparedCache / cachedOrigin / aim — draw reuses orbit+BLA.
        scheduleDraw();
      } catch (err) {
        console.error('GPU retry failed:', err);
        gpuDismissLabel = 'Ignore';
        onDismissGpuLost = () => {
          if (dead || gpuRetrying) return;
          gpuLostOpen = false;
          gpuLostMessage = '';
          gpuDismissLabel = '';
        };
        gpuLostOpen = true;
        if (isGpuStorageError(err)) {
          const storageMsg = gpuErrorText(err).replace(/^GpuStorageLimitError:\s*/, '');
          gpuLostTitle = 'GPU storage too small';
          gpuLostBody = storageMsg;
          gpuLostMessage = storageMsg;
          showTiming = 'GPU storage';
        } else {
          gpuLostMessage = 'Still unavailable — try again in a moment';
          showTiming = 'GPU lost';
        }
        deviceLostMarked = true;
        if (renderer) {
          try { renderer.destroy(); } catch { /* ignore */ }
          renderer = null;
        }
      } finally {
        gpuRetrying = false;
      }
    }
    onRetryGpu = () => { retryAfterGpuLoss(); };

    function prepareForOrigin(origin, imax, dig, viewAim = aim, tryNucleusIters = 0, extraOpts = null, gen = drawGen) {
      return cpuWorker.prepare(viewAim, imax, {
        digits: dig,
        origin,
        algo: showAlgo,
        algoPinned: !!(lockAlgo || algoPinned),
        ...algoBudgetOpts(),
        tinyz: useTinyZ,
        tryNucleusIters,
        ...(extraOpts || {}),
      }, { isStale: () => dead || gen !== drawGen });
    }

    /** Coarse pointer / no-hover → compact timing (phones, tablets). */
    function isCompactTimingUi() {
      return typeof matchMedia === 'function'
        && matchMedia('(hover: none), (any-pointer: coarse)').matches;
    }

    /** Format a duration for the footer HUD: `12ms` or `20.2s` when ≥1s. */
    function formatDuration(ms) {
      const v = Math.max(0, +ms || 0);
      if (v >= 1000) return `${(v / 1000).toFixed(1)}s`;
      return `${v | 0}ms`;
    }

    /**
     * Footer shows `MODE:showTiming`.
     * Mobile: `12ms+34ms` → `PT:12ms+34ms`
     * Desktop: `12ms cpu + 34ms gpu` → `PT: 12ms cpu + 34ms gpu`
     * Durations ≥1s use seconds (`20.2s`).
     * @param {number} cpu
     * @param {number|null} gpu null while GPU pass is still running
     */
    function formatTiming(cpu, gpu) {
      const c = formatDuration(cpu);
      if (gpu == null) {
        return isCompactTimingUi() ? c : ` ${c} cpu`;
      }
      const g = formatDuration(gpu);
      return isCompactTimingUi()
        ? `${c}+${g}`
        : ` ${c} cpu + ${g} gpu`;
    }

    /** One present with fresh displayAim + time (keeps coloring alive between GPU waits). */
    function presentOnce(now = performance.now()) {
      if (syncDeviceLost()) return;
      if (!renderer || dead || deviceLostMarked) return;
      // Mobile: skip presents while a compute tile is fenced — less Metal queue pressure.
      if (computeTileInFlight && isCompactTimingUi()) return;
      try {
        updateDisplayAim(now);
        const mode = resolvePresentMode();
        const disp = displayAim || liveFloatAim();
        renderer.present({
          time: now * 0.001,
          presentMode: mode,
          displayAim: disp,
          prevAim: prevScreenAim || transitionFrom || disp,
          prevCoarseAim: prevCoarseAim || transitionFrom || disp,
          screenAim: screenAim || transitionTo || disp,
          coarseAim: coarseAim || transitionTo || disp,
        });
        if (syncDeviceLost()) return;
      } catch (err) {
        const msg = gpuErrorText(err);
        if (isGpuStorageError(err)) {
          markGpuStorageLimit(msg);
          return;
        }
        if (isGpuLostError(err) || (renderer && renderer.lost)) {
          markDeviceLost(renderer && renderer.lostReason ? renderer.lostReason : msg);
          return;
        }
        throw err;
      }
    }

    /** Tiling source image, loaded once per page for the `tiling` coloring. */
    function loadTileImage() {
      if (tileImagePromise) return tileImagePromise;
      tileImagePromise = (async () => {
        try {
          const res = await fetch(TILE_IMAGE_URL, { cache: 'force-cache' });
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const blob = await res.blob();
          return await createImageBitmap(blob, {
            colorSpaceConversion: 'none',
            premultiplyAlpha: 'none',
          });
        } catch (err) {
          console.error('tiling image load failed:', err);
          return null;
        }
      })();
      return tileImagePromise;
    }

    /** Upload the tiling image once the renderer exists (no-op when already set). */
    async function ensureTileImage() {
      if (!renderer || tileImageUploaded) return;
      const bmp = await loadTileImage();
      if (!bmp || !renderer || dead) return;
      try {
        if (renderer.setTileImage(bmp)) tileImageUploaded = true;
      } catch (err) {
        console.error('tiling image upload failed:', err);
      }
    }

    async function applyColoring(nextId) {
      const id = exportLognu ? 'smooth' : (nextId || 'smooth');
      coloring = id;
      if (syncDeviceLost()) return false;
      if (!renderer || dead || deviceLostMarked) return false;
      try {
        const res = await renderer.setColoring(id);
        if (res && res.changed) {
          // setColoring recreates the gbuffer pool — drop stale aim labels.
          screenReady = false;
          screenAim = null;
          coarseAim = null;
          prevScreenAim = null;
          prevCoarseAim = null;
          transitionActive = false;
          transitionFrom = null;
          transitionTo = null;
        }
        if (id === 'tiling') {
          // Tile pixels feed the present pass only; compute is unaffected.
          await ensureTileImage();
        }
        return true;
      } catch (err) {
        const msg = gpuErrorText(err);
        if (isGpuStorageError(err)) {
          markGpuStorageLimit(msg);
          return false;
        }
        if (isGpuLostError(err) || (renderer && renderer.lost)) {
          markDeviceLost(renderer && renderer.lostReason ? renderer.lostReason : msg);
          return false;
        }
        console.error(err);
        showTiming = msg;
        return false;
      }
    }

    function yieldFrame() {
      return new Promise((r) => requestAnimationFrame(r));
    }

    /**
     * Progressive 16→4→1. Returns summed wall-clock ms for all passes.
     * Three submits/fences — cancel can land after 16 or after 4 before full-res.
     * Each finer step reuses 1/16 exact ancestors (4× scale) from the coarser pass.
     * Interior skip uses eroded coarse mask; off for export goldens.
     * reuseEscaped: copy exterior from prev_screen when only imax grew.
     * Export captures store the stride-1 timestamp-query duration on lastStepGpuTimestampMs.
     */
    let lastStepGpuTimestampMs = null;
    async function gpuProgressive(
      prepared,
      imax,
      viewAim,
      gen,
      reuseEscaped = false,
      calOpts = null,
    ) {
      let curPrepared = prepared;
      let curAutoBase = calOpts ? calOpts.autoBase : imax;
      let curImax = imax;
      let extraCpuMs = 0;
      const autoCalibrate = !!(calOpts && calOpts.enabled && renderer.readCoarse16);
      const rotor = [Math.sin(viewAim.phi || 0), Math.cos(viewAim.phi || 0)];
      let frame = {
        rotor,
        ...computeFrameAim(curPrepared.view),
        imax: curImax,
        orbit: curPrepared.orbit,
        blaBuffer: curPrepared.blaBuffer,
        blaPlan: curPrepared.blaPlan,
        fgpu: fgpuForce,
      };
      // Keep last full-res in prev_screen for underlay + exterior reuse.
      if (reuseEscaped) {
        commitScreenToPrev();
      }
      // Drop stale 1×1 / coarse so transition underlay is not covered by the old frame.
      renderer.beginProgressive();
      screenReady = false;
      screenAim = null;
      coarseAim = null;
      const bakedViewAim = floatAim(viewAim);
      let totalPassMs = 0;
      lastStepGpuTimestampMs = null;
      if (renderer.resetGpuTiming) renderer.resetGpuTiming();
      // Fixture capture must match full PT (no solid-guess fill).
      const skipInterior = !exportLognu;
      const stillCurrent = () => {
        if (renderer && renderer.lost) syncDeviceLost();
        return !dead && gen === drawGen && renderer && !renderer.lost && !deviceLostMarked;
      };

      // Pre-compile the exact single compute pipeline needed outside GPU pass timing.
      if (renderer.ensurePipelineForFrame) {
        await renderer.ensurePipelineForFrame(frame, { stride: 16 });
        if (!stillCurrent()) return null;
      }

      // Tiled submits (computePassAsync): cancel can land between strips, and
      // mobile watchdogs no longer see one multi-second deep-zoom CB.
      async function runStride(stride, opts) {
        if (!stillCurrent()) return -1;
        const timeLast = stride === 1 && !!(renderer && renderer.hasTimestamps);
        if (timeLast) {
          if (renderer.resetGpuTiming) renderer.resetGpuTiming();
          if (renderer.setGpuTimestamps) renderer.setGpuTimestamps(true);
        }
        const tPass0 = performance.now();
        let result;
        computeTileInFlight = true;
        try {
          if (renderer.computePassAsync) {
            result = await renderer.computePassAsync(frame, opts, stillCurrent);
          } else {
            renderer.computePass(frame, opts);
            await renderer.device.queue.onSubmittedWorkDone();
            result = { cancelled: false };
          }
        } finally {
          computeTileInFlight = false;
        }
        if (!stillCurrent() || (result && result.cancelled)) {
          if (renderer && !renderer.lost) renderer.finishPass(0);
          if (timeLast && renderer && renderer.setGpuTimestamps) renderer.setGpuTimestamps(false);
          return -1;
        }
        renderer.finishPass(stride);
        const passMs = performance.now() - tPass0;
        totalPassMs += passMs;
        if (timeLast && renderer.readGpuTimingMs) {
          try {
            const tail = await renderer.readGpuTimingMs();
            const total = renderer.getGpuTimingTotalMs
              ? renderer.getGpuTimingTotalMs()
              : tail;
            lastStepGpuTimestampMs = tail >= 0 || total > 0
              ? Math.round(total * 1000) / 1000
              : null;
          } finally {
            if (renderer.setGpuTimestamps) renderer.setGpuTimestamps(false);
          }
        }
        if (stride === 1) {
          screenReady = true;
          screenAim = bakedViewAim;
          coarseAim = null;
        } else {
          coarseAim = bakedViewAim;
        }
        if (deviceLostMarked || (renderer && renderer.lost)) {
          syncDeviceLost();
          return -1;
        }
        // Only yield an animation frame after slower coarse passes so fast
        // frames don't stall 16ms per stride between 16 → 4 → 1.
        if (stride > 1 && passMs >= 8) {
          await yieldFrame();
        }
        return 0;
      }

      if (await runStride(16, {
        stride: 16,
        reusePrev: false,
        skipInterior: false,
        reuseEscaped,
      }) < 0) return null;

      // Coarse escape-tail iteration tuner on coarse_16.
      // Converges to the minimal visually sufficient N* before running stride 4 & 1.
      if (autoCalibrate) {
        let probeN = curImax;
        let resolvedAuto = curAutoBase;
        let usedProbeTable = false;
        const autoMaxIters = maxAutoItersLimit(showAlgo, viewAim.hx);
        for (let hop = 0; hop <= MAX_REFINE_HOPS; hop++) {
          const coarse = await renderer.readCoarse16();
          if (!stillCurrent() || !coarse) return null;
          const res = analyzeCoarseEscape(coarse, probeN, {
            minIters: MIN_ITERS,
            maxIters: autoMaxIters,
            refMeta: curPrepared.refMeta || null,
            hop,
          });
          if (res.status === 'shrink' || res.status === 'all-black-interior') {
            resolvedAuto = res.targetN;
            break;
          }
          if (res.status === 'ok') {
            resolvedAuto = res.targetN > 0 ? res.targetN : probeN;
            break;
          }
          // res.status === 'grow'
          const nextProbe = Math.max(MIN_ITERS, Math.min(autoMaxIters, Math.floor(res.targetN)));
          if (nextProbe <= probeN) {
            resolvedAuto = probeN;
            break;
          }
          probeN = nextProbe;
          resolvedAuto = nextProbe;
          // Persist exceeded budget immediately so a mid-render zoom-in never resets
          // back down to the antenna lower bound.
          if (nextProbe > committedAuto) {
            committedAuto = nextProbe;
            const lgProbe = negLog10Abs(viewAim.hx);
            if (lgProbe != null && Number.isFinite(lgProbe)) prevLog10Hx = lgProbe;
          }
          showIters = Math.max(MIN_ITERS, Math.round(resolvedAuto * itersMult));

          if (!lockAlgo && !algoPinned) {
            const nextAlgo = autoAlgoForView(viewAim.hx, probeN, algoBudgetOpts());
            if (nextAlgo !== showAlgo) showAlgo = nextAlgo;
          }
          if (!exportLognu) {
            const hopFit = fitMemoryBudget({
              desiredIters: probeN,
              algo: showAlgo,
              algoPinned: !!(lockAlgo || algoPinned),
              hx: viewAim.hx,
              budget: memoryBudget(),
            });
            if (!lockAlgo && !algoPinned && hopFit.algo !== showAlgo) {
              showAlgo = hopFit.algo;
            }
            if (!hopFit.fits && hopFit.iters < probeN) {
              probeN = hopFit.iters;
              resolvedAuto = Math.max(MIN_ITERS, Math.floor(probeN / Math.max(1e-6, itersMult)));
              if (committedAuto > resolvedAuto) committedAuto = resolvedAuto;
              showIters = probeN;
            }
          }

          const meta = curPrepared.refMeta || null;
          const isPeriodic = !!(meta && meta.periodic);
          const isEscaped = !!(meta && meta.escaped && !isPeriodic);
          // Re-center onto the deepest interior black blob whenever growing past an
          // already-escaped reference (re-running the same escaped center can't extend M).
          const needReCenter = !!(
            isEscaped
            && probeN > meta.M * 1.15
            && res.bestBlackIdx >= 0
          );
          // On tiny probes (<= 32k), PT runs coarse-16 in a few ms without building a table.
          // Above 32k, use showAlgo directly (avoiding BLA→BQA double builds) and enable
          // periodic nucleus search once probeN >= 65536 so minibrots lock to M = P (~5k–30k)!
          const probeFastOpts = !lockAlgo && !algoPinned && probeN <= 32768
            ? { algo: 'PT', algoPinned: true }
            : null;
          const probeFastAlgo = probeFastOpts ? probeFastOpts.algo : showAlgo;
          const needPrep = needReCenter
            || (!isPeriodic && !isEscaped && (!meta || meta.M < probeN))
            || (!lockAlgo && !algoPinned && curPrepared.algo !== probeFastAlgo);

          if (needPrep) {
            let nextOrigin = curPrepared.origin;
            if (needReCenter) {
              const rec = originFromScoutPixel(
                res.bestBlackIdx,
                coarse.width,
                coarse.height,
                curPrepared.origin,
                curPrepared.view,
                viewAim.phi || 0,
                calOpts.dig,
                probeN,
              );
              nextOrigin = { x: realFrom(rec.x), y: realFrom(rec.y) };
            }
            const tExt0 = performance.now();
            const tryNuc = probeN >= 65536 ? probeN : 0;
            const nextPrep = await prepareForOrigin(
              nextOrigin,
              probeN,
              calOpts.dig,
              viewAim,
              tryNuc,
              probeFastOpts,
              gen,
            );
            if (!stillCurrent() || !nextPrep) return null;
            extraCpuMs += performance.now() - tExt0;
            curPrepared = nextPrep;
            usedProbeTable = !!probeFastOpts;
            if (!probeFastOpts && !lockAlgo && !algoPinned && curPrepared.algo && curPrepared.algo !== showAlgo) {
              showAlgo = curPrepared.algo;
            }
            // Phase 1 escape anchor: if extended reference escaped well below probeN,
            // tighten right to 1.4× ref.M so we never overshoot deep fast exteriors.
            const nm = curPrepared.refMeta;
            if (nm && nm.escaped && !nm.periodic && !needReCenter && nm.M * 1.6 < probeN) {
              probeN = Math.max(MIN_ITERS, Math.ceil(nm.M * 1.4));
              resolvedAuto = probeN;
              showIters = Math.max(MIN_ITERS, Math.round(resolvedAuto * itersMult));
            }
            frame = {
              rotor,
              ...computeFrameAim(curPrepared.view),
              imax: probeN,
              orbit: curPrepared.orbit,
              blaBuffer: curPrepared.blaBuffer,
              blaPlan: curPrepared.blaPlan,
              fgpu: fgpuForce,
            };
            if (renderer.ensurePipelineForFrame) {
              await renderer.ensurePipelineForFrame(frame, { stride: 16 });
              if (!stillCurrent()) return null;
            }
          } else {
            frame = { ...frame, imax: probeN };
          }

          showTiming = formatTiming((calOpts.baseCpuMs || 0) + extraCpuMs, null);
          if (await runStride(16, {
            stride: 16,
            reusePrev: false,
            skipInterior: false,
            reuseEscaped: false,
          }) < 0) return null;
        }

        curAutoBase = Math.max(MIN_ITERS, Math.floor(resolvedAuto));
        curImax = Math.max(MIN_ITERS, Math.round(curAutoBase * itersMult));
        // Commit calibrated budget as soon as stride-16 converges so subsequent zoom-ins
        // start from curAutoBase even if the user zooms before stride-1 finishes.
        committedAuto = curAutoBase;
        prevAuto = curAutoBase;
        const lgCal = negLog10Abs(viewAim.hx);
        if (lgCal != null && Number.isFinite(lgCal)) prevLog10Hx = lgCal;
        const hxCal = Math.abs(toNumber(viewAim.hx));
        if (Number.isFinite(hxCal) && hxCal > 0) prevHx = hxCal;
        if (!lockAlgo && !algoPinned) {
          let finalAlgo = autoAlgoForView(viewAim.hx, curImax, algoBudgetOpts());
          if (!exportLognu) {
            const finalFit = fitMemoryBudget({
              desiredIters: curImax,
              algo: finalAlgo,
              algoPinned: false,
              hx: viewAim.hx,
              budget: memoryBudget(),
            });
            finalAlgo = finalFit.algo;
            if (!finalFit.fits && finalFit.iters < curImax) {
              curImax = finalFit.iters;
              curAutoBase = Math.max(MIN_ITERS, Math.floor(curImax / Math.max(1e-6, itersMult)));
              showIters = curImax;
            }
          }
          if (finalAlgo !== showAlgo) showAlgo = finalAlgo;
        }
        // Build the final BQA/BLA skip table once at exact curImax (reusing the cached
        // reference orbit in 0ms), or extend once if itersMult > 1 pushed past probeN.
        const finalMeta = curPrepared.refMeta || null;
        const needFinalExtend = curImax > probeN
          && finalMeta && !finalMeta.periodic && !finalMeta.escaped && finalMeta.M < curImax;
        const needFinalTable = curPrepared.algo !== showAlgo || usedProbeTable;
        if (needFinalExtend || needFinalTable) {
          const tExt0 = performance.now();
          const nextPrep = await prepareForOrigin(
            curPrepared.origin,
            curImax,
            calOpts.dig,
            viewAim,
            exportLognu ? curImax : 0,
            null,
            gen,
          );
          if (!stillCurrent() || !nextPrep) return null;
          extraCpuMs += performance.now() - tExt0;
          curPrepared = nextPrep;
          if (!lockAlgo && !algoPinned && curPrepared.algo && curPrepared.algo !== showAlgo) {
            showAlgo = curPrepared.algo;
          }
          frame = {
            rotor,
            ...computeFrameAim(curPrepared.view),
            imax: curImax,
            orbit: curPrepared.orbit,
            blaBuffer: curPrepared.blaBuffer,
            blaPlan: curPrepared.blaPlan,
            fgpu: fgpuForce,
          };
          if (renderer.ensurePipelineForFrame) {
            await renderer.ensurePipelineForFrame(frame, { stride: curImax > probeN ? 16 : 4 });
            if (!stillCurrent()) return null;
          }
        } else {
          frame = { ...frame, imax: curImax };
        }
        if (curImax > probeN) {
          if (await runStride(16, {
            stride: 16,
            reusePrev: false,
            skipInterior: false,
            reuseEscaped: false,
          }) < 0) return null;
        }
        showIters = curImax;
      }

      // Mobile tap storms: stay at coarse until aim has been stable ~120ms so
      // we never enqueue stride 4/1 back-to-back while the user keeps zooming.
      const SETTLE_MS = 120;
      if (isCompactTimingUi() && !exportLognu) {
        const wait = SETTLE_MS - (performance.now() - aimStableSince);
        if (wait > 0) {
          await new Promise((r) => setTimeout(r, wait));
          if (!stillCurrent()) return null;
          // Still dirty after settle — bail; finally will restart for latest aim.
          if (needsDraw || gen !== drawGen) return null;
        }
      }

      if (await runStride(4, {
        stride: 4,
        reusePrev: true,
        skipInterior,
        reuseEscaped,
      }) < 0) return null;

      if (isCompactTimingUi() && !exportLognu) {
        const wait = SETTLE_MS - (performance.now() - aimStableSince);
        if (wait > 0) {
          await new Promise((r) => setTimeout(r, wait));
          if (!stillCurrent()) return null;
          if (needsDraw || gen !== drawGen) return null;
        }
      }

      if (await runStride(1, {
        stride: 1,
        reusePrev: true,
        skipInterior,
        reuseEscaped,
      }) < 0) return null;

      return {
        totalPassMs,
        prepared: curPrepared,
        autoBase: curAutoBase,
        imax: curImax,
        extraCpuMs,
      };
    }

    async function draw() {
      if (syncDeviceLost()) return;
      if (!renderer || dead || deviceLostMarked) return;
      const gen = ++drawGen;
      drawInFlight = true;
      try {
      syncControlSize();
      if (exportLognu) {
        renderer.setForceSize({ width: EXPORT_W, height: EXPORT_H });
      }
      // Resize settle: drop the freeze here so the last warped present stays until
      // this pass rebuilds the pool at the new size.
      if (unfreezePoolOnDraw) {
        unfreezePoolOnDraw = false;
        renderer.unfreezeTexturePool();
      }
      const { width, height } = renderer.configureDisplay();
      const ratio = width / Math.max(1, height);
      // Snapshot aim for this pass — wheel can mutate live aim during long BLA prep.
      const dig = currentDigits();
      const spec = cameraSpec(aim.hx, dig);
      aim.hx = realFrom(aim.hx, spec);
      aim.hy = clone(aim.hx).divNumber(ratio);
      const snap = snapshotAim(aim);
      snap.hy = clone(realFrom(snap.hx, spec)).divNumber(ratio);

      const key = aimKey(snap);
      // Export (`?export=lognu`): hash iters exactly so fixtures stay reproducible.
      // Interactive: O(1) probe seed → coarse escape-tail iteration tuner calibrates exact minimal N* on stride-16.
      const budget = computeBudget(snap, { reuseSameView: true });
      if (dead || gen !== drawGen) return;
      let { autoBase, imax } = budget;
      const { hashItersThisDraw, sameView } = budget;
      const autoCalibrate = !sameView && exportItersExact == null && hashItersThisDraw == null;
      // Automatic scientific shader routing (PT / BQA / BLA); skipped when hash algo= pins.
      if (!lockAlgo && !algoPinned) {
        const nextAlgo = autoAlgoForView(snap.hx, imax, algoBudgetOpts());
        if (nextAlgo !== showAlgo) {
          showAlgo = nextAlgo;
        }
      }
      // Auto tiny-Z past 1e-151 without writing the URL. tinyz=1 / tinyz=0 pin it.
      {
        const nextTiny = resolveTinyZ(snap.hx, snap.hy);
        if (nextTiny !== useTinyZ) {
          useTinyZ = nextTiny;
        }
      }
      refreshShowFloat(snap.hx, snap.hy);

      const isPinnedIters = exportItersExact != null || hashItersThisDraw != null || itersMult > 1.001;
      const isPinnedAlgo = !!(lockAlgo || algoPinned);
      if (!exportLognu) {
        const preFit = fitMemoryBudget({
          desiredIters: imax,
          algo: showAlgo,
          algoPinned: isPinnedAlgo,
          hx: snap.hx,
          budget: memoryBudget(),
        });
        if (!preFit.fits) {
          if (!isPinnedIters && (!isPinnedAlgo || preFit.algo === showAlgo)) {
            showAlgo = preFit.algo;
            imax = preFit.iters;
            autoBase = preFit.iters;
            prevAuto = autoBase;
            committedAuto = autoBase;
            showIters = imax;
          } else {
            const prop = computeDegradeProposal(imax, showAlgo, snap.hx);
            openDegradationModal({
              proposal: prop,
              requestedAlgo: showAlgo,
              requestedIters: imax,
              reason: 'Requested iterations or shader exceed safe device memory.',
              isLost: false,
              canCancel: screenReady,
              pinnedHashIters: hashItersThisDraw,
              requestedMult: itersMult,
              previousIters: prevIters,
              previousAuto: prevAuto,
              previousMult: itersMult,
            });
            return;
          }
        } else if (!isPinnedAlgo && preFit.algo !== showAlgo) {
          showAlgo = preFit.algo;
        }
      }

      // Same view + higher imax → skip already-escaped pixels from last frame.
      const refineEscaped = sameView && screenImax > 0 && imax > screenImax && !exportLognu;

      let originInfo = null;
      let cpuMs = 0;
      let gpuMs = 0;
      for (let attempt = 0; attempt < 3; attempt++) {
        // CPU = scout/search → full-res orbit/BLA prepare.
        const tCpu0 = performance.now();
        if (!originInfo) {
          if (sameView) {
            originInfo = { origin: cachedOrigin, method: 'cached', probes: searchProbes };
          } else if (exportLognu) {
            // Fixtures: deterministic view-center origin (no scout).
            originInfo = pickOriginCenter(snap);
          } else {
            try {
              originInfo = await pickOriginViaScout(imax, dig, snap, gen);
            } catch (scoutErr) {
              if (isWorkerAbortError(scoutErr) || dead || gen !== drawGen) return;
              if (isCpuMemoryError(scoutErr)) throw scoutErr;
              console.warn('GPU scout failed, falling back to Newton:', scoutErr);
              originInfo = await searchFromNewton(snap, imax, dig, gen);
            }
          }
          if (!sameView) {
            searchProbes = originInfo.probes || [];
          }
        }

        if (dead || gen !== drawGen) return;

        try {
          // Start orbit/BLA worker preparation immediately in parallel with any active
          // 150ms transition ease (worker runs off the main thread so rAF stays 60fps).
          const prepPromise = prepareForOrigin(
            originInfo.origin,
            imax,
            dig,
            snap,
            exportLognu ? imax : 0,
            attempt === 0 && originInfo.precomputedRefId
              ? {
                  precomputedRefId: originInfo.precomputedRefId,
                  precomputedBudget: originInfo.precomputedBudget,
                }
              : null,
            gen,
          );
          if (transitionActive && !exportLognu) {
            while (transitionActive && !dead && gen === drawGen) {
              await yieldFrame();
            }
            if (dead || gen !== drawGen) return;
          }
          let preparedSnap = await prepPromise;
          if (dead || gen !== drawGen) return;
          if (!lockAlgo && !algoPinned && preparedSnap.algo && preparedSnap.algo !== showAlgo) {
            showAlgo = preparedSnap.algo;
          }
          // Phase 1 escape anchor: if the center reference orbit escaped well below the
          // initial probe budget, tighten probe budget before stride-16 (stride-16 will
          // refine further to exact minimal N* or grow if a corner is deeper).
          if (
            autoCalibrate
            && preparedSnap.refMeta
            && preparedSnap.refMeta.escaped
            && !preparedSnap.refMeta.periodic
            && preparedSnap.refMeta.M * 2 < imax
          ) {
            autoBase = Math.max(MIN_ITERS, Math.ceil(preparedSnap.refMeta.M * 2));
            imax = Math.max(MIN_ITERS, Math.round(autoBase * itersMult));
            showIters = imax;
          }
          cpuMs = sameView ? 0 : (performance.now() - tCpu0);
          // Scout/CPU done — show cpu only until the last progressive lands.
          showTiming = formatTiming(cpuMs, null);
          if (cpuMs >= 8 || transitionActive) {
            presentOnce();
            await yieldFrame();
          }

          const calOpts = { enabled: autoCalibrate, autoBase, dig, baseCpuMs: cpuMs };
          const progRes = await gpuProgressive(preparedSnap, imax, snap, gen, refineEscaped, calOpts);
          // Cancelled by a newer gesture/draw — do not reschedule (that raced pan and
          // inflated iters / broke the second pan).
          if (syncDeviceLost() || !progRes || progRes.totalPassMs < 0 || dead || gen !== drawGen) {
            return;
          }
          gpuMs = progRes.totalPassMs;
          preparedSnap = progRes.prepared;
          autoBase = progRes.autoBase;
          imax = progRes.imax;
          cpuMs += progRes.extraCpuMs || 0;

          screenReady = true;
          screenImax = imax;
          if (!exportLognu && isCompactTimingUi()) {
            const okBytes = estimateTotalBytes(imax, showAlgo, blaMinLevelForScale(snap.hx, imax));
            if (okBytes >= 128 * 1024 * 1024) {
              const deviceMemoryGb = (typeof navigator !== 'undefined' && Number(navigator.deviceMemory) > 0)
                ? Number(navigator.deviceMemory)
                : 0;
              const baselineCap = resolveMemoryBudget({
                compact: true,
                deviceMemoryGb,
                storageLimit: renderer ? (renderer.storageLimit || 0) : 0,
                minIters: MIN_ITERS,
                maxIters: MAX_AUTO_ITERS,
              }).maxTotalBytes || 0;
              if (okBytes > Math.max(savedMaxBytes, baselineCap)) {
                savedMaxBytes = okBytes;
                writeSavedMemoryGuess(savedMaxBytes);
              }
            }
          }
          firstFrame = false;
          // Always remember what aim the new screen texture was baked at.
          screenAim = floatAim(snap);
          coarseAim = null;
          preferProgressive = false;
          // Promote to prev once settled (or immediately on the first full frame so
          // the next pan/zoom/transition has a full-res underlay ready).
          if ((!transitionActive || !renderer.hasPrevScreen) && !interactiveWarp) {
            commitScreenToPrev();
          }

          cachedOrigin = { x: realFrom(preparedSnap.origin.x), y: realFrom(preparedSnap.origin.y) };
          lastDrawnKey = key;
          const liveKey = aimKey(aim);
          if (liveKey === key) {
            cachedAimKey = key;
          } else {
            // Aim moved while we drew — pump finally will start one follow-up.
            cachedAimKey = null;
            needsDraw = true;
          }
          const hxCommitted = Math.abs(toNumber(snap.hx));
          if (Number.isFinite(hxCommitted) && hxCommitted > 0) prevHx = hxCommitted;
          const lgCommitted = negLog10Abs(snap.hx);
          if (lgCommitted != null && Number.isFinite(lgCommitted)) prevLog10Hx = lgCommitted;
          // Finished frame is the committed auto seed for the next move.
          if (hashItersThisDraw != null) {
            prevAuto = hashItersThisDraw;
            committedAuto = hashItersThisDraw;
            itersMult = ITERS_MULT_DEFAULT;
            pendingHashIters = null;
          } else if (!sameView) {
            prevAuto = autoBase;
            committedAuto = autoBase;
          }
          prevIters = imax;
          showIters = imax;
          syncLocLabels(aim);
          clearOverlay();

          if (exportLognu) {
            const buf = await renderer.readGbuffer();
            if (dead || gen !== drawGen) {
              return;
            }
            if (buf) {
              window.__gbufferCapture = {
                rgba: buf.data,
                width: buf.width,
                height: buf.height,
                maxIters: imax,
                algo: showAlgo,
                cpuMs: cpuMs | 0,
                gpuMs: gpuMs | 0,
                gpuTimestamp: lastStepGpuTimestampMs,
                refMs: preparedSnap.refMs | 0,
                blaMs: preparedSnap.blaMs | 0,
                cacheHit: !!preparedSnap.cacheHit,
              };
            }
          }
          // Final: cpu (scout→orbit) + progressive GPU passes.
          showTiming = formatTiming(cpuMs, gpuMs);
          persistUrl({ replace: true });
          break;
        } catch (err) {
          if (isWorkerAbortError(err)) return;
          const storageErr = isGpuStorageError(err);
          const cpuMemErr = isCpuMemoryError(err);
          const gpuLost = isGpuLostError(err) || (renderer && renderer.lost);
          if (storageErr || cpuMemErr || gpuLost) {
            breakSafeLimits = false;
            const reqBytes = (err && err.requiredBytes) || 0;
            tightenLearnedBudget(imax, showAlgo, snap.hx, reqBytes);
            if (renderer && !renderer.lost && renderer.shrinkBuffers) {
              renderer.shrinkBuffers();
            }
            cpuWorker.clearCache();

            const degraded = fitMemoryBudget({
              desiredIters: showAlgo === 'BQA' && !isPinnedAlgo
                ? imax
                : Math.max(MIN_ITERS, Math.floor(imax * 0.65)),
              algo: showAlgo,
              algoPinned: isPinnedAlgo,
              hx: snap.hx,
              budget: memoryBudget(),
            });
            const canAutoRetry = !exportLognu
              && !isPinnedIters
              && !gpuLost
              && (!isPinnedAlgo || degraded.algo === showAlgo)
              && attempt < 2
              && (degraded.algo !== showAlgo || degraded.iters < imax);
            if (canAutoRetry) {
              showAlgo = degraded.algo;
              imax = degraded.iters;
              autoBase = degraded.iters;
              prevAuto = autoBase;
              committedAuto = autoBase;
              showIters = imax;
              continue;
            }
            if (exportLognu) {
              if (storageErr) markGpuStorageLimit(gpuErrorText(err));
              else markDeviceLost(renderer && renderer.lostReason ? renderer.lostReason : gpuErrorText(err));
              return;
            }
            const prop = computeDegradeProposal(imax, showAlgo, snap.hx);
            if (gpuLost) deviceLostMarked = true;
            openDegradationModal({
              proposal: prop,
              requestedAlgo: showAlgo,
              requestedIters: imax,
              reason: storageErr || cpuMemErr
                ? gpuErrorText(err).replace(/^GpuStorageLimitError:\s*/, '')
                : 'Rendering was interrupted — try degrading to lower memory usage or retry.',
              isLost: gpuLost,
              canCancel: !gpuLost && screenReady,
              allowBreakLimit: false,
              previousIters: prevIters,
              previousAuto: prevAuto,
              previousMult: itersMult,
            });
            return;
          }
          console.error(err);
          break;
        }
      }
      } finally {
        drawInFlight = false;
        computeTileInFlight = false;
        syncDeviceLost();
        if (
          !dead
          && !deviceLostMarked
          && !gpuLostOpen
          && renderer
          && !renderer.lost
          && !interactiveWarp
          && (needsDraw || (lastDrawnKey && aimKey(aim) !== lastDrawnKey))
        ) {
          needsDraw = false;
          // Coalesce rapid taps so cancel storms collapse to the latest aim.
          clearTimeout(redrawTimer);
          const delay = isCompactTimingUi() ? 100 : 0;
          if (delay > 0) {
            redrawTimer = setTimeout(() => {
              redrawTimer = null;
              if (
                !dead
                && !deviceLostMarked
                && renderer
                && !renderer.lost
                && !drawInFlight
                && !interactiveWarp
              ) {
                runDraw();
              }
            }, delay);
          } else {
            runDraw();
          }
        }
      }
    }

    function presentLoop(now) {
      if (syncDeviceLost() || dead || deviceLostMarked || !renderer) {
        presentRaf = 0;
        return;
      }
      presentRaf = requestAnimationFrame(presentLoop);
      presentOnce(now);
    }

    /**
     * Sync header (+ optional URL history).
     * @param {{ push?: boolean, replace?: boolean }} [opts]
     *   push → new history entry (Back/Forward between zooms)
     *   replace → update current entry (no spam)
     *   neither → labels only (live pan/wheel; push once when the gesture ends)
     */
    function commitAimChrome(opts = {}) {
      const force = !interactiveWarp || !!opts.push || !!opts.replace;
      syncLocLabels(aim, force);
      previewBudget();
      if (opts.push || opts.replace) persistUrl(opts);
      // Stale cache key would make the next draw look like sameView incorrectly.
      cachedAimKey = null;
    }

    function applyZoomToward(pos, factor) {
      const nextHx = clone(realFrom(aim.hx)).mulNumber(Math.min(factor, 1 / factor));
      const dig = currentDigits(nextHx);
      const spec = cameraSpec(nextHx, dig);
      const px = realFrom(pos.x, spec);
      const py = realFrom(pos.y, spec);
      aim.x = clone(px).add(clone(realFrom(aim.x, spec)).sub(px).mulNumber(factor));
      aim.y = clone(py).add(clone(realFrom(aim.y, spec)).sub(py).mulNumber(factor));
      aim.hx = clone(realFrom(aim.hx, spec)).mulNumber(factor);
      aim.hy = clone(realFrom(aim.hy, spec)).mulNumber(factor);
      commitAimChrome();
    }

    function commitAimAndDraw(nextAim, hist = { push: true }) {
      aim = {
        x: nextAim.x,
        y: nextAim.y,
        hx: nextAim.hx,
        hy: nextAim.hy,
        phi: nextAim.phi || 0,
      };
      presentAfterAimChange(aim, { ease: true });
      commitAimChrome(hist);
      scheduleDraw();
    }

    function simpleZoom(pos, factor) {
      // Click zoom: center on point then scale (used for reset/resize and tap-in).
      const nextHx = clone(realFrom(aim.hx)).mulNumber(Math.min(factor, 1 / factor));
      const dig = currentDigits(nextHx);
      const spec = cameraSpec(nextHx, dig);
      // factor === 1 (resize) updates URL in place; real zooms push history.
      commitAimAndDraw({
        x: pos.x,
        y: pos.y,
        hx: clone(realFrom(aim.hx, spec)).mulNumber(factor),
        hy: clone(realFrom(aim.hy, spec)).mulNumber(factor),
        phi: aim.phi || 0,
      }, factor === 1 ? { replace: true } : { push: true });
    }

    /** Zoom about a screen/complex point — point stays under the cursor (wheel-style). */
    function zoomAbout(pos, factor, hist = { push: true }) {
      if (!pos) return;
      applyZoomToward(pos, factor);
      presentAfterAimChange(aim, { ease: true });
      commitAimChrome(hist);
      scheduleDraw();
    }

    /** Set aim.phi absolutely and keep a complex point glued to a screen pixel. */
    function setPhiAbout(pos, nextPhi) {
      if (!pos || !Number.isFinite(nextPhi)) return;
      aim.phi = nextPhi;
      trig();
      anchorPointAtPixel(pos, pos.px, pos.py);
      displayAim = liveFloatAim();
      commitAimChrome();
    }

    function aimZoom(pos, proposed) {
      const press = mouseDownPos || pos;
      if (!proposed.hx) {
        // Left click: center on press point, then zoom in.
        simpleZoom(press, CLICK_ZOOM_IN);
      } else if (
        Math.abs(press.px - pos.px) + Math.abs(press.py - pos.py) < 10
      ) {
        simpleZoom(press, CLICK_ZOOM_IN);
      } else {
        const oldHx = Math.abs(toNumber(aim.hx)) || 1;
        const newHx = Math.abs(toNumber(proposed.hx)) || oldHx;
        if (newHx >= oldHx) {
          // Left-drag zoom out / rotate: keep the press point fixed on screen.
          applyZoomToward(press, newHx / oldHx);
          aim.phi = proposed.phi || 0;
          anchorPointAtPixel(press, press.px, press.py);
          presentAfterAimChange(aim, { ease: true });
          commitAimChrome({ push: true });
          scheduleDraw();
        } else {
          // Zoom in to the drawn box (center at press).
          commitAimAndDraw({
            x: proposed.x,
            y: proposed.y,
            hx: proposed.hx,
            hy: proposed.hy,
            phi: proposed.phi,
          });
        }
      }
    }

    /**
     * Touch: live prev_screen warp while dragging; after release, progressive
     * only (no underlay) so coarse→fine does not flicker at the old zoom.
     */
    let interactiveWarp = false;
    let preferProgressive = false;
    /** Unfreeze GPU pool on the next draw (resize settle) so present keeps the warp until then. */
    let unfreezePoolOnDraw = false;
    let ignoreMouseUntil = 0;
    let touchMode = null; // null | 'pan' | 'pinch'
    let touchPanLast = null;
    let touchPanOrigin = null;
    let touchMoved = false;
    /**
     * Two-finger pinch baseline (by touch id) at gesture start:
     * mid complex under finger midpoint, hx/hy/phi, finger dist + angle.
     */
    let pinchAnchors = null;
    /**
     * Two-finger tap → zoom out about midpoint when fingers barely move.
     * { mid, midPx, midPy, dist, t, moved }
     */
    let pinchTap = null;
    let pendingPinchZoomOut = null;
    const TAP_MOVE_PX = 12;
    const PINCH_TAP_SCALE = 1.08; // |dist ratio| beyond this ⇒ real pinch
    const TAP_MS = 350;
    const PINCH_TAP_MS = 450;

    function startInteractiveWarp() {
      preferProgressive = false;
      if (!interactiveWarp) {
        // Abort in-flight progressive — otherwise it stomps screen/prev mid-gesture.
        drawGen += 1;
        cpuWorker.cancelPrep();
        clearTimeout(wheelTimer);
        clearTimeout(redrawTimer);
        wheelTimer = null;
        redrawTimer = null;

        // Snapshot latest finished 1×1 OR coarse pass into prev so interrupted renders
        // keep their updated texture visible while panning/wheeling/pinching.
        commitBestToPrev();
        // Drop active screen/coarse slots only when prev holds the underlay to warp.
        if (renderer && renderer.hasAnyPrev) {
          renderer.beginProgressive();
          screenReady = false;
          screenAim = null;
          coarseAim = null;
        }
        interactiveWarp = true;
      }
      transitionActive = false;
      transitionFrom = null;
      transitionTo = null;
      displayAim = liveFloatAim();
    }

    /**
     * @param {{ push?: boolean }} [opts]
     *   push (default true) → history entry for a finished gesture.
     *   Autopilot settle passes push:false to avoid history spam.
     */
    function endInteractiveWarp(opts = {}) {
      interactiveWarp = false;
      preferProgressive = true;
      transitionActive = false;
      transitionFrom = null;
      transitionTo = null;
      displayAim = liveFloatAim();
      // One history entry + flush throttled loc label for the finished gesture.
      commitAimChrome(opts.push === false ? { replace: true } : { push: true });
      clearTimeout(wheelTimer);
      clearTimeout(redrawTimer);
      wheelTimer = null;
      redrawTimer = null;
      // Share the single-worker pump (do not stack on an in-flight click-draw).
      scheduleDraw();
    }

    function resolvePresentMode() {
      if (!renderer) return PRESENT_MODE_STATIC;
      if (!renderer.hasAnyPrev) return PRESENT_MODE_STATIC;
      // Live gesture (pan / pinch / wheel) or active ease transition: warp prev + updated coarse/screen.
      if (interactiveWarp || transitionActive) return PRESENT_MODE_TRANSITION;
      // While progressive is still running (!hasScreen): composite prev under incoming coarse
      // (webgpu.js automatically occlusion-culls prev once incoming coarse covers the viewport).
      if (!renderer.hasScreen) return PRESENT_MODE_TRANSITION;
      return PRESENT_MODE_STATIC;
    }

    function fingerPixel(touch) {
      const { offsetX, offsetY } = clientToCanvas(touch.clientX, touch.clientY);
      return { px: offsetX, py: offsetY };
    }

    /** Capture pinch baseline: midpoint complex + scale/angle at gesture start. */
    function beginPinchAnchors(touches) {
      if (touches.length < 2) {
        pinchAnchors = null;
        pinchTap = null;
        return;
      }
      const t0 = touches[0];
      const t1 = touches[1];
      const p0 = fingerPixel(t0);
      const p1 = fingerPixel(t1);
      const midPx = (p0.px + p1.px) * 0.5;
      const midPy = (p0.py + p1.py) * 0.5;
      const dist = Math.hypot(p1.px - p0.px, p1.py - p0.py) || 1;
      const ang = Math.atan2(p1.py - p0.py, p1.px - p0.px);
      const mid = getPosFromXY(midPx, midPy);
      pinchAnchors = {
        id0: t0.identifier,
        id1: t1.identifier,
        mid: { x: mid.x, y: mid.y },
        hx0: aim.hx,
        hy0: aim.hy,
        phi0: aim.phi || 0,
        dist0: dist,
        ang0: ang,
      };
      pinchTap = {
        mid,
        midPx,
        midPy,
        dist,
        t: performance.now(),
        moved: false,
      };
      pendingPinchZoomOut = null;
    }

    function notePinchMotion(fingers) {
      if (!pinchTap || !fingers) return true;
      const midPx = (fingers.p0.px + fingers.p1.px) * 0.5;
      const midPy = (fingers.p0.py + fingers.p1.py) * 0.5;
      const dist = Math.hypot(
        fingers.p1.px - fingers.p0.px,
        fingers.p1.py - fingers.p0.py,
      ) || 1;
      const midMove = Math.hypot(midPx - pinchTap.midPx, midPy - pinchTap.midPy);
      const scale = dist / pinchTap.dist;
      const scaleRatio = scale > 1 ? scale : (scale > 0 ? 1 / scale : 1);
      if (midMove > TAP_MOVE_PX || scaleRatio > PINCH_TAP_SCALE) {
        pinchTap.moved = true;
      }
      return pinchTap.moved;
    }

    function pinchFingerPixels(touches) {
      if (!pinchAnchors || touches.length < 2) return null;
      let t0 = null;
      let t1 = null;
      for (let i = 0; i < touches.length; i++) {
        const t = touches[i];
        if (t.identifier === pinchAnchors.id0) t0 = t;
        else if (t.identifier === pinchAnchors.id1) t1 = t;
      }
      if (!t0 || !t1) return null;
      return { p0: fingerPixel(t0), p1: fingerPixel(t1) };
    }

    /** Shortest signed angle delta in (−π, π]. */
    function angleDelta(a, b) {
      let d = a - b;
      while (d > Math.PI) d -= 2 * Math.PI;
      while (d < -Math.PI) d += 2 * Math.PI;
      return d;
    }

    /**
     * Mobile pinch: zoom with PINCH_ZOOM_GAIN about finger midpoint,
     * rotation 1:1, midpoint complex glued under current finger midpoint.
     */
    function setAimFromPinch(fingers) {
      const a = pinchAnchors;
      if (!a) return;
      const sx = fingers.p1.px - fingers.p0.px;
      const sy = fingers.p1.py - fingers.p0.py;
      const dist = Math.hypot(sx, sy);
      if (!(dist > 1e-3)) return;

      const raw = a.dist0 / dist;
      const factor = Math.pow(raw, PINCH_ZOOM_GAIN);
      if (!(factor > 0) || !Number.isFinite(factor)) return;

      const nextHx = clone(realFrom(a.hx0)).mulNumber(Math.min(factor, 1 / factor));
      const dig = currentDigits(nextHx);
      const spec = cameraSpec(nextHx, dig);
      aim.hx = clone(realFrom(a.hx0, spec)).mulNumber(factor);
      aim.hy = clone(realFrom(a.hy0, spec)).mulNumber(factor);
      aim.phi = a.phi0 + angleDelta(Math.atan2(sy, sx), a.ang0);
      trig();

      const midPx = (fingers.p0.px + fingers.p1.px) * 0.5;
      const midPy = (fingers.p0.py + fingers.p1.py) * 0.5;
      anchorPointAtPixel(a.mid, midPx, midPy);
    }

    function panByPixels(dpx, dpy) {
      if (!dpx && !dpy) return;
      trig();
      const { w, h, hx, hy, spec } = aimHalfExtents();
      // Clip delta: dax = 2·dpx/w, day = −2·dpy/h (Y-up). Keep point under finger.
      const dax = (2 * dpx) / w;
      const day = (-2 * dpy) / h;
      const zx = clone(hx).mulNumber(dax);
      const zy = clone(hy).mulNumber(day);
      const sx = clone(zx).mulNumber(prevCos).sub(clone(zy).mulNumber(prevSin));
      const sy = clone(zx).mulNumber(prevSin).add(clone(zy).mulNumber(prevCos));
      aim.x = clone(realFrom(aim.x, spec)).sub(sx);
      aim.y = clone(realFrom(aim.y, spec)).sub(sy);
      commitAimChrome();
      startInteractiveWarp();
    }

    /** Keep a complex point glued to a screen pixel (used after pinch rotate). */
    function anchorPointAtPixel(point, offsetX, offsetY) {
      trig();
      const { w, h, hx, hy, spec } = aimHalfExtents();
      const ax = 2 * offsetX / w - 1;
      const ay = 1 - 2 * offsetY / h;
      const zx = clone(hx).mulNumber(ax);
      const zy = clone(hy).mulNumber(ay);
      aim.x = clone(realFrom(point.x, spec)).sub(
        clone(zx).mulNumber(prevCos).sub(clone(zy).mulNumber(prevSin)),
      );
      aim.y = clone(realFrom(point.y, spec)).sub(
        clone(zx).mulNumber(prevSin).add(clone(zy).mulNumber(prevCos)),
      );
    }

    /** Latest mouse position on the canvas — used as the “two-finger midpoint” on PC. */
    let lastMouse = null;
    let isMousePanning = false;
    let mousePanLast = null;
    let mousePanMoved = false;

    function noteMousePos(e) {
      const { offsetX, offsetY } = eventOffsets(e);
      lastMouse = { px: offsetX, py: offsetY };
    }

    /** Complex point under the cursor (fallback: view center). */
    function mousePivot() {
      const { w, h } = viewPixelSize();
      const px = lastMouse ? lastMouse.px : w * 0.5;
      const py = lastMouse ? lastMouse.py : h * 0.5;
      return getPosFromXY(px, py);
    }

    function stopAimWindowTracking() {
      window.removeEventListener('mousemove', onAimDragMove);
      window.removeEventListener('mouseup', onAimDragUp);
    }

    function stopMousePanTracking() {
      window.removeEventListener('mousemove', onMousePanMove);
      window.removeEventListener('mouseup', onMousePanUp);
    }

    function onMouseDown(e) {
      if (performance.now() < ignoreMouseUntil) return;
      interruptAutopilot();
      noteMousePos(e);
      mouseDownPos = getPos(e);

      // Middle button: pan with grab under cursor (mouse = two-finger midpoint).
      if (e.button === 1) {
        e.preventDefault();
        isDrawingAim = false;
        stopAimWindowTracking();
        isMousePanning = true;
        mousePanMoved = false;
        const { offsetX, offsetY } = eventOffsets(e);
        mousePanLast = { px: offsetX, py: offsetY };
        stopMousePanTracking();
        window.addEventListener('mousemove', onMousePanMove);
        window.addEventListener('mouseup', onMousePanUp);
        return;
      }

      if (e.button === 0) {
        isDrawingAim = true;
        newAim = {};
        // Track beyond the canvas — window listeners until mouseup.
        stopAimWindowTracking();
        window.addEventListener('mousemove', onAimDragMove);
        window.addEventListener('mouseup', onAimDragUp);
      }
    }

    function onMousePanMove(e) {
      if (!isMousePanning || !mousePanLast) return;
      noteMousePos(e);
      const { offsetX, offsetY } = eventOffsets(e);
      const dpx = offsetX - mousePanLast.px;
      const dpy = offsetY - mousePanLast.py;
      if (Math.abs(dpx) + Math.abs(dpy) > 0) {
        mousePanMoved = true;
        // Keep the complex point under the cursor glued (same as finger pan).
        panByPixels(dpx, dpy);
        mousePanLast = { px: offsetX, py: offsetY };
      }
    }

    function onMousePanUp(e) {
      if (e.button !== 1 && isMousePanning) {
        // Allow button-agnostic mouseup if capture was lost.
      } else if (e.button !== 1) {
        return;
      }
      isMousePanning = false;
      mousePanLast = null;
      stopMousePanTracking();
      if (mousePanMoved && interactiveWarp) endInteractiveWarp();
      mousePanMoved = false;
    }

    function finishAimDrag(e) {
      if (!isDrawingAim) return;
      isDrawingAim = false;
      stopAimWindowTracking();
      const pos = getPos(e);
      // Shift/Alt+left click = zoom out about the press point.
      if (
        (e.shiftKey || e.altKey) &&
        mouseDownPos &&
        Math.abs(mouseDownPos.px - pos.px) + Math.abs(mouseDownPos.py - pos.py) < 10
      ) {
        zoomAbout(mouseDownPos, CLICK_ZOOM_OUT);
        clearOverlay();
        newAim = {};
        return;
      }
      aimZoom(pos, newAim);
      clearOverlay();
    }

    function onMouseUp(e) {
      if (performance.now() < ignoreMouseUntil) return;
      if (e.button === 0 && isDrawingAim) {
        finishAimDrag(e);
      } else if (e.button === 2) {
        const pos = getPos(e);
        zoomAbout(mouseDownPos || pos, CLICK_ZOOM_OUT);
      }
    }

    function onAimDragUp(e) {
      if (e.button !== 0) return;
      if (performance.now() < ignoreMouseUntil) {
        stopAimWindowTracking();
        isDrawingAim = false;
        return;
      }
      finishAimDrag(e);
    }

    function onAimDragMove(e) {
      if (performance.now() < ignoreMouseUntil) return;
      if (!isDrawingAim || !mouseDownPos) return;
      noteMousePos(e);
      updateAimOverlay(e);
    }

    function onMouseMove(e) {
      noteMousePos(e);
      // Inside-canvas moves while not window-tracking (fallback).
      if (!isDrawingAim || !mouseDownPos) return;
      if (performance.now() < ignoreMouseUntil) return;
      updateAimOverlay(e);
    }

    function updateAimOverlay(e) {
      clearOverlay();
      const dpos = mouseDownPos;
      // clientXY → canvas space; may be outside [0,w]×[0,h] when dragged off-canvas.
      const { offsetX, offsetY } = eventOffsets(e);
      const mx = offsetX - dpos.px;
      const my = offsetY - dpos.py;
      const { w: ww, h: wh, hx: aimHx, hy: aimHy } = aimHalfExtents();
      const ratio = Math.sqrt((mx * mx + my * my) * 4 / ww / ww);
      const hx = clone(aimHx).mulNumber(ratio);
      const hy = clone(aimHy).mulNumber(ratio);
      const alpha = -Math.atan2(my, mx);
      const px = (ww / 2) * ratio;
      const py = (wh / 2) * ratio;

      ctx.save();
      ctx.translate(dpos.px, dpos.py);
      ctx.rotate(-alpha);
      // Black 1px stroke with white 1px border (draw white halo, then black).
      const drawAimPath = () => {
        ctx.beginPath();
        ctx.rect(-px, -py, 2 * px, 2 * py);
      };
      drawAimPath();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 3;
      ctx.stroke();
      drawAimPath();
      ctx.strokeStyle = '#000000';
      ctx.lineWidth = 1;
      ctx.stroke();
      // Center + corner ticks: white border then black.
      const ticks = [
        [0, 0], [-px, -py], [-px, py], [px, py], [px, -py],
      ];
      for (const [cx, cy] of ticks) {
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(cx - 2, cy - 2, 4, 4);
        ctx.fillStyle = '#000000';
        ctx.fillRect(cx - 1, cy - 1, 2, 2);
      }
      ctx.restore();

      newAim = {
        x: dpos.x,
        y: dpos.y,
        hx,
        hy,
        phi: aim.phi + alpha,
      };
    }

    /**
     * Safari GestureEvent trackpad session (MacBook).
     * e.rotation = clockwise degrees since gesturestart.
     * +phi rotates the view clockwise (same as two-finger mobile pinch),
     * so livePhi = gesturePhi0 + rad(e.rotation). Pivot = mouse cursor.
     */
    let gestureActive = false;
    let gestureLastScale = 1;
    let gesturePhi0 = 0; // aim.phi at gesturestart (radians)
    let gesturePivot = null; // frozen complex+pixel pivot under the mouse

    function onWheel(e) {
      e.preventDefault();
      // Safari 15+ also emits wheel during trackpad pinch — gesture path owns that.
      if (gestureActive) return;
      interruptAutopilot();
      noteMousePos(e);
      // Pivot = mouse (as if two fingers met at the cursor). Chrome pinch = wheel only.
      const pos = mousePivot();
      const factor = Math.pow(2, (e.deltaY / 200) * PINCH_ZOOM_GAIN);
      applyZoomToward(pos, factor);
      displayAim = liveFloatAim();
      startInteractiveWarp();
      clearTimeout(wheelTimer);
      clearTimeout(redrawTimer);
      wheelTimer = setTimeout(() => {
        endInteractiveWarp();
      }, WHEEL_DEBOUNCE_MS);
    }

    function onContextMenu(e) {
      e.preventDefault();
    }

    /**
     * Finger / pen contacts for pan+pinch.
     * TouchEvents own real fingers (phones, iPad, tablet, PC touchscreen).
     * PointerEvents own pen, and fingers only when TouchEvent is unavailable.
     */
    const activePointers = new Map(); // id -> { px, py, source: 'touch'|'pen' }
    const supportsTouchEvents = typeof window !== 'undefined' && 'ontouchstart' in window;

    function pointersAsTouches() {
      // activePointers already store canvas CSS px; invent client coords that
      // round-trip through clientToCanvas / fingerPixel.
      const el = (gpuCanvas && gpuCanvas.clientWidth > 0) ? gpuCanvas : control;
      const rect = el.getBoundingClientRect();
      const { w, h } = viewPixelSize();
      const rw = rect.width > 0 ? rect.width : w;
      const rh = rect.height > 0 ? rect.height : h;
      return [...activePointers.entries()].map(([id, p]) => ({
        identifier: id,
        clientX: rect.left + (p.px / w) * rw,
        clientY: rect.top + (p.py / h) * rh,
      }));
    }

    function suppressMouseCompat() {
      // Block iPad/desktop-mode synthetic mouse aim after fingers.
      ignoreMouseUntil = performance.now() + 800;
      isDrawingAim = false;
      clearOverlay();
      stopAimWindowTracking();
    }

    /** Replace touch-sourced contacts from a TouchList; keep pen contacts. */
    function syncTouchesFromList(touchList) {
      const seen = new Set();
      for (let i = 0; i < touchList.length; i++) {
        const t = touchList[i];
        seen.add(t.identifier);
        const { offsetX, offsetY } = clientToCanvas(t.clientX, t.clientY);
        activePointers.set(t.identifier, {
          px: offsetX,
          py: offsetY,
          source: 'touch',
        });
      }
      for (const [id, p] of [...activePointers.entries()]) {
        if (p.source === 'touch' && !seen.has(id)) activePointers.delete(id);
      }
    }

    function syncTouchModeFromPointers() {
      const n = activePointers.size;
      suppressMouseCompat();

      if (n >= 2) {
        touchMode = 'pinch';
        beginPinchAnchors(pointersAsTouches());
        touchPanLast = null;
        return;
      }

      if (n === 1) {
        const p = activePointers.values().next().value;
        touchMode = 'pan';
        pinchAnchors = null;
        pinchTap = null;
        pendingPinchZoomOut = null;
        touchPanLast = { px: p.px, py: p.py };
        touchPanOrigin = {
          px: p.px,
          py: p.py,
          t: performance.now(),
          pos: getPosFromXY(p.px, p.py),
        };
        touchMoved = false;
        return;
      }

      // All contacts up — finish gesture.
      const wasPinchTap =
        pendingPinchZoomOut ||
        (touchMode === 'pinch' &&
          pinchTap &&
          !pinchTap.moved &&
          performance.now() - (pinchTap ? pinchTap.t : 0) < PINCH_TAP_MS);
      const pinchZoomMid = pendingPinchZoomOut
        ? pendingPinchZoomOut.mid
        : (pinchTap && pinchTap.mid);

      const wasTap =
        touchMode === 'pan' &&
        !touchMoved &&
        !pendingPinchZoomOut &&
        touchPanOrigin &&
        performance.now() - touchPanOrigin.t < TAP_MS;

      touchMode = null;
      touchPanLast = null;
      pinchAnchors = null;
      pinchTap = null;
      pendingPinchZoomOut = null;

      if (wasPinchTap && pinchZoomMid) {
        interactiveWarp = false;
        zoomAbout(pinchZoomMid, CLICK_ZOOM_OUT);
        touchPanOrigin = null;
        return;
      }

      if (wasTap) {
        // Same as PC left click: center on tap point, then zoom in.
        simpleZoom(touchPanOrigin.pos, CLICK_ZOOM_IN);
        touchPanOrigin = null;
        return;
      }

      touchPanOrigin = null;
      if (interactiveWarp) endInteractiveWarp();
    }

    function handleFingerLiftToOne() {
      if (
        touchMode === 'pinch' &&
        pinchTap &&
        !pinchTap.moved &&
        performance.now() - pinchTap.t < PINCH_TAP_MS
      ) {
        pendingPinchZoomOut = pinchTap;
        pinchAnchors = null;
        pinchTap = null;
        touchMode = 'pan';
        touchPanLast = null;
        return;
      }
      const p = activePointers.values().next().value;
      touchMode = 'pan';
      touchPanLast = { px: p.px, py: p.py };
      pinchAnchors = null;
      pinchTap = null;
      pendingPinchZoomOut = null;
    }

    /** Shared pan / pinch move for TouchEvent + PointerEvent contacts. */
    function handleContactsMove() {
      suppressMouseCompat();
      if (activePointers.size >= 2) {
        if (touchMode !== 'pinch' || !pinchAnchors) {
          touchMode = 'pinch';
          beginPinchAnchors(pointersAsTouches());
          return;
        }
        const fingers = pinchFingerPixels(pointersAsTouches());
        if (!fingers) {
          beginPinchAnchors(pointersAsTouches());
          return;
        }
        if (!notePinchMotion(fingers)) return;
        setAimFromPinch(fingers);
        commitAimChrome();
        startInteractiveWarp();
        touchMoved = true;
        return;
      }

      if (touchMode === 'pan' && activePointers.size === 1 && touchPanLast) {
        if (pendingPinchZoomOut) return;
        const p = activePointers.values().next().value;
        const dpx = p.px - touchPanLast.px;
        const dpy = p.py - touchPanLast.py;
        if (Math.abs(dpx) + Math.abs(dpy) > 0) {
          if (
            touchPanOrigin &&
            Math.hypot(p.px - touchPanOrigin.px, p.py - touchPanOrigin.py) > TAP_MOVE_PX
          ) {
            touchMoved = true;
          }
          panByPixels(dpx, dpy);
          touchPanLast = { px: p.px, py: p.py };
        }
      }
    }

    function onPointerDown(e) {
      // Real mouse → aim box / middle-pan. Fingers go through TouchEvents when available.
      if (e.pointerType === 'mouse') return;
      if (supportsTouchEvents && e.pointerType === 'touch') return;
      interruptAutopilot();
      e.preventDefault();
      try { control.setPointerCapture(e.pointerId); } catch { /* ignore */ }
      const { offsetX, offsetY } = eventOffsets(e);
      activePointers.set(e.pointerId, {
        px: offsetX,
        py: offsetY,
        source: e.pointerType === 'pen' ? 'pen' : 'touch',
      });
      syncTouchModeFromPointers();
    }

    function onPointerMove(e) {
      if (e.pointerType === 'mouse') return;
      if (supportsTouchEvents && e.pointerType === 'touch') return;
      if (!activePointers.has(e.pointerId)) return;
      e.preventDefault();
      const { offsetX, offsetY } = eventOffsets(e);
      const prev = activePointers.get(e.pointerId);
      activePointers.set(e.pointerId, {
        px: offsetX,
        py: offsetY,
        source: prev && prev.source ? prev.source : 'pen',
      });
      handleContactsMove();
    }

    function onPointerUp(e) {
      if (e.pointerType === 'mouse') return;
      if (supportsTouchEvents && e.pointerType === 'touch') return;
      if (!activePointers.has(e.pointerId)) return;
      e.preventDefault();
      try { control.releasePointerCapture(e.pointerId); } catch { /* ignore */ }
      activePointers.delete(e.pointerId);

      if (activePointers.size === 1) {
        handleFingerLiftToOne();
        return;
      }
      syncTouchModeFromPointers();
    }

    // Primary finger path: phones, iPad/tablet, PC multitouch screens.
    function onTouchStart(e) {
      e.preventDefault();
      interruptAutopilot();
      syncTouchesFromList(e.touches);
      syncTouchModeFromPointers();
    }

    function onTouchMove(e) {
      e.preventDefault();
      syncTouchesFromList(e.touches);
      handleContactsMove();
    }

    function onTouchEnd(e) {
      e.preventDefault();
      syncTouchesFromList(e.touches);
      if (activePointers.size === 1) {
        handleFingerLiftToOne();
        return;
      }
      syncTouchModeFromPointers();
    }

    /** Freeze complex point under the mouse (not gesture.clientXY — often wrong on trackpads). */
    function captureMousePivot() {
      const p = mousePivot();
      return { x: p.x, y: p.y, px: p.px, py: p.py };
    }

    function onGesture(e) {
      // Claim the gesture (required) so Safari does not page-zoom.
      e.preventDefault();
      // Only yield to real finger/pen contacts — not a stale touchMode on MacBook.
      if (activePointers.size > 0) return;

      if (e.type === 'gesturestart') {
        interruptAutopilot();
        gestureActive = true;
        gestureLastScale = 1;
        gesturePhi0 = aim.phi || 0;
        gesturePivot = captureMousePivot();
        startInteractiveWarp();
        return;
      }

      if (e.type === 'gesturechange') {
        if (!gestureActive) {
          gestureActive = true;
          gestureLastScale = 1;
          gesturePhi0 = aim.phi || 0;
          gesturePivot = captureMousePivot();
          startInteractiveWarp();
        }
        const pivot = gesturePivot || captureMousePivot();

        // Pinch zoom (scale is ratio since gesturestart; we apply incrementally).
        if (e.scale > 0 && Number.isFinite(e.scale)) {
          const raw = gestureLastScale / e.scale;
          gestureLastScale = e.scale;
          const factor = Math.pow(raw, PINCH_ZOOM_GAIN);
          if (factor !== 1 && Number.isFinite(factor)) {
            applyZoomToward(pivot, factor);
          }
        }

        // Twist around mouse: +rotation° (clockwise) → +phi (clockwise view).
        if (typeof e.rotation === 'number' && Number.isFinite(e.rotation)) {
          setPhiAbout(pivot, gesturePhi0 + e.rotation * (Math.PI / 180));
        } else {
          displayAim = liveFloatAim();
        }

        startInteractiveWarp();
        clearTimeout(wheelTimer);
        wheelTimer = setTimeout(() => endInteractiveWarp(), WHEEL_DEBOUNCE_MS);
        return;
      }

      if (e.type === 'gestureend') {
        if (gestureActive && typeof e.rotation === 'number' && Number.isFinite(e.rotation)) {
          const pivot = gesturePivot || captureMousePivot();
          setPhiAbout(pivot, gesturePhi0 + e.rotation * (Math.PI / 180));
        }
        gestureActive = false;
        gesturePivot = null;
        if (interactiveWarp && activePointers.size === 0) endInteractiveWarp();
      }
    }

    /**
     * Live window resize: keep the last frame (frozen GPU pool) and warp it
     * like pan/pinch — center stays centered, texture aspect does not stretch.
     * After debounce (release), unfreeze and recompute for the new size.
     */
    function onResize() {
      invalidateViewSize();
      if (renderer) renderer.markLayoutDirty();
      if (!interactiveWarp) {
        startInteractiveWarp();
        if (renderer) renderer.freezeTexturePool();
      }
      // Sync swapchain to the new CSS box while the texture pool stays frozen,
      // then refresh displayAim.hy for the new aspect (baked hy stays on prev).
      if (renderer) renderer.configureDisplay(true);
      displayAim = liveFloatAim();
      syncLocLabels(aim, false);

      resizeRequestId += 1;
      const crid = resizeRequestId;
      setTimeout(() => {
        if (crid !== resizeRequestId) return;
        unfreezePoolOnDraw = true;
        // Empty-hash home: re-fit min(hx,hy)=2 for the new aspect.
        if (isHomeHash()) {
          const prevLiveAim = displayAim || liveFloatAim();
          interactiveWarp = false;
          preferProgressive = true;
          transitionActive = false;
          transitionFrom = null;
          transitionTo = null;
          aim = goHomeAim();
          beginAimTransition(aim, prevLiveAim);
          syncLocLabels(aim, true);
          scheduleDraw();
          return;
        }
        endInteractiveWarp();
      }, 500);
    }

    persistUrl = (opts = {}) => {
      writingUrl = true;
      writeAimToLocation(aim, {
        coloring,
        digits: currentDigits(),
        iters: prevIters,
        // Omit algo= in auto algo; only preserve algo= when explicitly forced in URL.
        algo: (algoPinned || lockAlgo) ? showAlgo : null,
        tinyz: tinyzForce,
        fgpu: fgpuForce,
        push: !!opts.push,
        aspect: viewAspect(),
      });
      writingUrl = false;
    };

    function goHomeAim() {
      return DEFAULT_AIM(viewAspect());
    }

    function isHomeHash() {
      return !location.hash || location.hash === '#';
    }

    onMobileZoomOut = () => {
      interruptAutopilot();
      const { w, h } = viewPixelSize();
      const mid = getPosFromXY(w * 0.5, h * 0.5);
      zoomAbout(mid, CLICK_ZOOM_OUT);
    };

    function cancelActiveInteraction() {
      interactiveWarp = false;
      preferProgressive = false;
      unfreezePoolOnDraw = false;
      if (renderer) renderer.unfreezeTexturePool();
      resizeRequestId += 1;
      touchMode = null;
      touchPanLast = null;
      touchPanOrigin = null;
      pinchAnchors = null;
      pinchTap = null;
      pendingPinchZoomOut = null;
      touchMoved = false;
      activePointers.clear();
      gestureActive = false;
      gesturePivot = null;
      gestureLastScale = 1;
      gesturePhi0 = 0;
      isDrawingAim = false;
      stopAimWindowTracking();
      stopMousePanTracking();
      isMousePanning = false;
      mousePanLast = null;
      clearOverlay();
      clearTimeout(wheelTimer);
      clearTimeout(redrawTimer);
      wheelTimer = null;
      redrawTimer = null;
    }

    onReset = () => {
      // Drop autopilot without endInteractiveWarp — reset clears warp/draw next.
      autopilotOn = false;
      autopilotActive = false;
      autopilotSettling = false;
      autopilotTarget = null;
      if (autopilotRaf) {
        cancelAnimationFrame(autopilotRaf);
        autopilotRaf = 0;
      }
      // Cancel in-flight touch pan/pinch + debounced redraws so reset always wins.
      const prevLiveAim = displayAim || liveFloatAim();
      cancelActiveInteraction();
      drawGen += 1;
      cpuWorker.cancelPrep();
      needsDraw = !!renderer;
      lastDrawnKey = '';

      aim = goHomeAim();
      algoPinned = false;
      showAlgo = 'PT';
      tinyzForce = null;
      fgpuForce = null;
      useTinyZ = false;
      refreshShowFloat(aim.hx, aim.hy);
      prevIters = MIN_ITERS;
      prevAuto = MIN_ITERS;
      committedAuto = MIN_ITERS;
      itersMult = ITERS_MULT_DEFAULT;
      pendingHashIters = null;
      exportItersExact = null;
      showIters = MIN_ITERS;
      clearRefCache();
      screenImax = 0;
      firstFrame = true;
      prevHx = NaN;
      prevLog10Hx = NaN;
      beginAimTransition(aim, prevLiveAim);
      syncLocLabels(aim, true);
      (async () => {
        await applyColoring('smooth');
        if (dead) return;
        persistUrl({ push: true });
        scheduleDraw();
      })();
    };

    function onHashChange() {
      if (writingUrl || dead) {
        return;
      }
      // Guide / Back-Forward jumps: stop autopilot & active gesture cleanly.
      autopilotOn = false;
      autopilotActive = false;
      autopilotSettling = false;
      autopilotTarget = null;
      if (autopilotRaf) {
        cancelAnimationFrame(autopilotRaf);
        autopilotRaf = 0;
      }
      const next = parseAim(location.hash);
      if (!next) {
        // Empty / invalid hash → home defaults
        if (isHomeHash()) {
          const prevLiveAim = displayAim || liveFloatAim();
          cancelActiveInteraction();
          drawGen += 1;
          cpuWorker.cancelPrep();
          needsDraw = !!renderer;
          lastDrawnKey = '';
          aim = goHomeAim();
          algoPinned = false;
          showAlgo = 'PT';
          tinyzForce = urlTinyZOverride();
          fgpuForce = urlFgpuOverride();
          useTinyZ = resolveTinyZ(aim.hx, aim.hy, tinyzForce);
          refreshShowFloat(aim.hx, aim.hy);
          prevIters = MIN_ITERS;
          prevAuto = MIN_ITERS;
          committedAuto = MIN_ITERS;
          itersMult = ITERS_MULT_DEFAULT;
          pendingHashIters = null;
          exportItersExact = null;
          showIters = MIN_ITERS;
          screenImax = 0;
          prevPhi = null;
          clearRefCache();
          beginAimTransition(aim, prevLiveAim);
          syncLocLabels(aim, true);
          (async () => {
            await applyColoring('smooth');
            if (!dead) scheduleDraw();
          })();
        }
        return;
      }
      const prevLiveAim = displayAim || liveFloatAim();
      cancelActiveInteraction();
      drawGen += 1;
      cpuWorker.cancelPrep();
      needsDraw = !!renderer;
      lastDrawnKey = '';
      aim = next;
      const nextColoring = exportLognu ? 'smooth' : (next.coloring || 'smooth');
      if (next.iters != null) {
        prevIters = next.iters;
        showIters = next.iters;
        itersMult = ITERS_MULT_DEFAULT;
        if (exportLognu) {
          exportItersExact = next.iters;
          pendingHashIters = null;
        } else {
          exportItersExact = null;
          pendingHashIters = next.iters;
        }
      } else {
        exportItersExact = null;
        pendingHashIters = null;
        itersMult = ITERS_MULT_DEFAULT;
        previewBudget();
      }
      if (lockAlgo || hashHasAlgo(location.hash)) {
        algoPinned = !lockAlgo;
        showAlgo = next.algo || 'PT';
      } else {
        algoPinned = false;
        showAlgo = autoAlgoForView(next.hx, next.iters || 0, algoBudgetOpts());
      }
      tinyzForce = urlTinyZOverride();
      fgpuForce = urlFgpuOverride();
      useTinyZ = resolveTinyZ(next.hx, next.hy, tinyzForce);
      refreshShowFloat(next.hx, next.hy);
      prevPhi = null;
      cachedOrigin = null;
      cachedAimKey = null;
      cpuWorker.clearCache();
      searchProbes = [];
      beginAimTransition(aim, prevLiveAim);
      syncLocLabels(aim, true);
      (async () => {
        await applyColoring(nextColoring);
        if (!dead) scheduleDraw();
      })();
    }

    onBumpIters = (dir) => {
      pendingHashIters = null;
      const oldMult = itersMult;
      const oldPrev = prevIters;
      const oldAuto = prevAuto;
      if (dir > 0) {
        itersMult = Math.min(Math.pow(ITER_STEP, 40), itersMult * ITER_STEP);
      } else {
        itersMult = Math.max(Math.pow(ITER_STEP, -24), itersMult / ITER_STEP);
      }
      const next = Math.max(MIN_ITERS, Math.round(prevAuto * itersMult));
      if (dir > 0 && !exportLognu) {
        const fit = fitMemoryBudget({
          desiredIters: next,
          algo: showAlgo,
          algoPinned: !!(lockAlgo || algoPinned),
          hx: aim.hx,
          budget: memoryBudget(),
        });
        if (!fit.fits) {
          const prop = computeDegradeProposal(next, showAlgo, aim.hx);
          openDegradationModal({
            proposal: prop,
            requestedAlgo: showAlgo,
            requestedIters: next,
            reason: 'Increasing iterations further exceeds safe device memory.',
            isLost: false,
            canCancel: true,
            previousIters: oldPrev,
            previousAuto: oldAuto,
            previousMult: oldMult,
          });
          return;
        }
      }
      prevIters = next;
      showIters = next;
      persistUrl({ replace: true });
      scheduleDraw();
    };

    onColoringChange = () => {
      (async () => {
        lastDrawnKey = '';
        const ok = await applyColoring(coloring);
        if (!ok || dead) return;
        persistUrl({ replace: true });
        scheduleDraw();
      })();
    };

    control.addEventListener('mousedown', onMouseDown);
    control.addEventListener('mouseup', onMouseUp);
    control.addEventListener('mousemove', onMouseMove);
    control.addEventListener('wheel', onWheel, { passive: false });
    control.addEventListener('contextmenu', onContextMenu);
    // Pointer events: PC touchscreen multitouch + phones (mouse still uses aim-box).
    control.addEventListener('pointerdown', onPointerDown);
    control.addEventListener('pointermove', onPointerMove);
    control.addEventListener('pointerup', onPointerUp);
    control.addEventListener('pointercancel', onPointerUp);
    control.addEventListener('touchstart', onTouchStart, { passive: false });
    control.addEventListener('touchmove', onTouchMove, { passive: false });
    control.addEventListener('touchend', onTouchEnd, { passive: false });
    control.addEventListener('touchcancel', onTouchEnd, { passive: false });
    control.addEventListener('gesturestart', onGesture, { passive: false });
    control.addEventListener('gesturechange', onGesture, { passive: false });
    control.addEventListener('gestureend', onGesture, { passive: false });
    window.addEventListener('resize', onResize);
    window.addEventListener('hashchange', onHashChange);
    window.addEventListener('popstate', onHashChange);

    (async () => {
      try {
        // Overlap tiling texture fetch/decode with WebGPU device + pipeline startup.
        if (!exportLognu && coloring === 'tiling') loadTileImage();
        renderer = await createRenderer(gpuCanvas, {
          gpuTimestamps: exportLognu,
          coloring,
        });
        if (dead) {
          renderer.destroy();
          return;
        }
        refreshShowFloat(aim.hx, aim.hy);
        await applyColoring(coloring);
        if (dead) {
          renderer.destroy();
          return;
        }
        watchDeviceLost(renderer);
        presentRaf = requestAnimationFrame(presentLoop);
        scheduleDraw();
      } catch (err) {
        // Expected in headless / non-WebGPU browsers — surface UI, avoid console.error (LH).
        const msg = String(err && err.message ? err.message : err);
        showTiming = msg;
        gpuLostTitle = 'WebGPU unavailable';
        gpuLostBody =
          'This explorer needs a browser with WebGPU (Chrome, Edge, or Safari 17+).';
        gpuLostMessage = msg;
        gpuLostOpen = true;
      }
    })();

    return () => {
      dead = true;
      autopilotOn = false;
      autopilotActive = false;
      if (autopilotRaf) {
        cancelAnimationFrame(autopilotRaf);
        autopilotRaf = 0;
      }
      cancelAnimationFrame(presentRaf);
      if (stageResizeObserver) stageResizeObserver.disconnect();
      control.removeEventListener('mousedown', onMouseDown);
      control.removeEventListener('mouseup', onMouseUp);
      control.removeEventListener('mousemove', onMouseMove);
      control.removeEventListener('wheel', onWheel);
      control.removeEventListener('contextmenu', onContextMenu);
      control.removeEventListener('pointerdown', onPointerDown);
      control.removeEventListener('pointermove', onPointerMove);
      control.removeEventListener('pointerup', onPointerUp);
      control.removeEventListener('pointercancel', onPointerUp);
      control.removeEventListener('touchstart', onTouchStart);
      control.removeEventListener('touchmove', onTouchMove);
      control.removeEventListener('touchend', onTouchEnd);
      control.removeEventListener('touchcancel', onTouchEnd);
      control.removeEventListener('gesturestart', onGesture);
      control.removeEventListener('gesturechange', onGesture);
      control.removeEventListener('gestureend', onGesture);
      stopAimWindowTracking();
      stopMousePanTracking();
      window.removeEventListener('resize', onResize);
      window.removeEventListener('hashchange', onHashChange);
      window.removeEventListener('popstate', onHashChange);
      clearTimeout(redrawTimer);
      clearTimeout(wheelTimer);
      cpuWorker.dispose();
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
    <button
      type="button"
      class="zoom-out-btn"
      on:click={onMobileZoomOut}
      aria-label="Zoom out"
    ><span class="zoom-out-glyph">−</span></button>
    {#if gpuLostOpen}
      <div class="gpu-lost" role="alertdialog" aria-labelledby="gpu-lost-title" aria-modal="true">
        <div class="gpu-lost-panel">
          <h2 id="gpu-lost-title" class="gpu-lost-title">{gpuLostTitle}</h2>
          <p class="gpu-lost-body">{gpuLostBody}</p>
          {#if gpuLostMessage && gpuLostMessage !== 'GPU device lost' && gpuLostMessage !== gpuLostBody}
            <p class="gpu-lost-detail">{gpuLostMessage}</p>
          {/if}
          <div class="gpu-lost-actions">
            {#if gpuDegradeLabel}
              <button
                type="button"
                class="gpu-lost-retry gpu-lost-degrade"
                disabled={gpuRetrying}
                on:click={onDegradeGpu}
              >{gpuRetrying ? 'Working…' : gpuDegradeLabel}</button>
            {/if}
            {#if gpuIterDegradeLabel}
              <button
                type="button"
                class="gpu-lost-retry gpu-lost-iters"
                disabled={gpuRetrying}
                on:click={onDegradeItersGpu}
              >{gpuRetrying ? 'Working…' : gpuIterDegradeLabel}</button>
            {/if}
            {#if gpuOverrideLabel}
              <button
                type="button"
                class="gpu-lost-retry gpu-lost-override"
                disabled={gpuRetrying}
                on:click={onOverrideLimits}
              >{gpuOverrideLabel}</button>
            {/if}
            {#if gpuDismissLabel}
              <button
                type="button"
                class="gpu-lost-retry"
                disabled={gpuRetrying}
                on:click={onDismissGpuLost}
              >{gpuDismissLabel}</button>
            {/if}
            {#if canCancelDegrade}
              <button
                type="button"
                class="gpu-lost-retry"
                disabled={gpuRetrying}
                on:click={onCancelDegrade}
              >Cancel</button>
            {:else}
              <button
                type="button"
                class="gpu-lost-retry"
                disabled={gpuRetrying}
                on:click={onRetryGpu}
              >{gpuRetrying ? 'Retrying…' : 'Retry'}</button>
            {/if}
          </div>
        </div>
      </div>
    {/if}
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
    touch-action: none;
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
    touch-action: none;
  }

  /* Phone / iPad: overlay at bottom-left of the viewer canvas.
     Hit target is larger than the visible circle. */
  .zoom-out-btn {
    display: none;
    position: absolute;
    left: 0.5rem;
    bottom: 0.5rem;
    z-index: 2;
    align-items: center;
    justify-content: center;
    width: 2.75rem;
    height: 2.75rem;
    margin: 0;
    padding: 0;
    border: none;
    border-radius: 50%;
    background: transparent;
    color: #fff;
    font-size: 1.1rem;
    font-weight: 500;
    line-height: 1;
    cursor: pointer;
    touch-action: manipulation;
    -webkit-tap-highlight-color: transparent;
    user-select: none;
  }

  .zoom-out-btn::before {
    content: '';
    position: absolute;
    inset: 0;
    margin: auto;
    width: 1.75rem;
    height: 1.75rem;
    border: 1px solid #888;
    border-radius: 50%;
    background: #000;
    pointer-events: none;
  }

  .zoom-out-glyph {
    position: relative;
    z-index: 1;
  }

  .zoom-out-btn:active::before {
    background: #1a1a1a;
  }

  /* Hidden for now — keep markup/styles for a possible return. */
  @media (hover: none), (any-pointer: coarse) {
    .zoom-out-btn {
      display: none;
    }
  }

  .gpu-lost {
    position: absolute;
    inset: 0;
    z-index: 5;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 1.25rem;
    background: rgba(0, 0, 0, 0.72);
    touch-action: manipulation;
  }

  .gpu-lost-panel {
    max-width: 22rem;
    width: 100%;
    padding: 1.25rem 1.35rem;
    border: 1px solid #555;
    background: #0a0a0a;
    color: #eee;
    text-align: center;
  }

  .gpu-lost-title {
    margin: 0 0 0.55rem;
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: 0.02em;
  }

  .gpu-lost-body {
    margin: 0 0 0.75rem;
    font-size: 0.9rem;
    line-height: 1.4;
    color: #bbb;
  }

  .gpu-lost-detail {
    margin: 0 0 0.85rem;
    font-size: 0.75rem;
    line-height: 1.35;
    color: #888;
    word-break: break-word;
  }

  .gpu-lost-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    justify-content: center;
  }

  .gpu-lost-retry {
    display: inline-block;
    margin: 0;
    padding: 0.55rem 1.35rem;
    border: 1px solid #888;
    background: #111;
    color: #fff;
    font-size: 0.95rem;
    cursor: pointer;
    touch-action: manipulation;
    -webkit-tap-highlight-color: transparent;
  }

  .gpu-lost-degrade {
    border-color: #6ea8fe;
    background: #122238;
  }

  .gpu-lost-iters {
    border-color: #6ec4a8;
    background: #102620;
  }

  .gpu-lost-override {
    border-color: #d99b26;
    background: #261b08;
  }

  .gpu-lost-retry:active:not(:disabled) {
    background: #1a1a1a;
  }

  .gpu-lost-retry:disabled {
    opacity: 0.55;
    cursor: default;
  }
</style>
