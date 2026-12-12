<script>
  import { onMount } from 'svelte';
  import {
    bd, prepareView, add, sub, mul, div, rounding, digitsForScale, toNumber,
    autoIterations, searchOriginFromPrevImage, searchOriginNewtonRaphson,
    originFromScoutPixel, shouldUpgradeOrigin, pendingWinnerStillDeep,
  } from './deepzoom/index.js';
  import {
    createRenderer,
    PRESENT_MODE_STATIC,
    PRESENT_MODE_TRANSITION,
  } from './deepzoom/webgpu.js';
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

    const WHEEL_DEBOUNCE_MS = 120;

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

    /** Canvas W/H — same aspect draw() uses for hy = hx / ratio. */
    function viewAspect() {
      const w = control.clientWidth || control.width || 1;
      const h = control.clientHeight || control.height || 1;
      return w / Math.max(1, h);
    }

    /**
     * Present/transition aim: f64 x/y for lerp display + BD limbs for Δc upload
     * (forward map must not subtract absolute centers in f32).
     * Always hy = hx / aspect so warp matches compute (URL aims often have hy=hx).
     */
    function floatAim(a) {
      const xBd = a.xBd != null ? a.xBd : bd(a.x);
      const yBd = a.yBd != null ? a.yBd : bd(a.y);
      const x = toNumber(xBd);
      const y = toNumber(yBd);
      const hxRaw = toNumber(a.hx);
      const hx = Number.isFinite(hxRaw) && hxRaw !== 0 ? hxRaw : 1;
      const aspect = viewAspect();
      return {
        x: Number.isFinite(x) ? x : 0,
        y: Number.isFinite(y) ? y : 0,
        xBd,
        yBd,
        hx,
        hy: hx / aspect,
        phi: a.phi || 0,
      };
    }

    /** Float aim baked into prev_screen (transition underlay). */
    let prevScreenAim = null;
    /** Float aim baked into current screen texture (updated every finished 1×1). */
    let screenAim = null;
    /** Eased float aim (display camera for VS forward-map warp). */
    let displayAim = floatAim(aim);
    let transitionFrom = null;
    let transitionTo = null;
    let transitionStart = 0;
    let transitionDuration = 0;
    let transitionActive = false;
    let screenReady = false;
    let firstFrame = true;

    function easeInOutQuad(t) {
      const x = Math.max(0, Math.min(1, t));
      return x < 0.5 ? 2 * x * x : 1 - ((-2 * x + 2) ** 2) / 2;
    }

    /** Map |hx| in [1e-45, 1e-1] → duration [8000, 1000] ms. */
    function transitionDurationMs(hx) {
      const s = Math.abs(typeof hx === 'number' ? hx : toNumber(hx));
      if (!(s > 0) || !Number.isFinite(s)) return 2000;
      const logS = Math.log10(Math.max(1e-45, Math.min(1e-1, s)));
      const t = (logS - (-1)) / (-45 - (-1));
      return 1000 + Math.max(0, Math.min(1, t)) * (8000 - 1000);
    }

    function lerpAim(a, b, t) {
      // Relative to `a` as origin — keeps deep Δc out of absolute f64 cancellation.
      const dig = Math.max(
        16,
        digitsForScale(Math.min(Math.abs(a.hx), Math.abs(b.hx)) || 1e-16),
      );
      const r = rounding(dig);
      const ax = a.xBd != null ? a.xBd : bd(a.x);
      const ay = a.yBd != null ? a.yBd : bd(a.y);
      const dx = sub(b.xBd != null ? b.xBd : bd(b.x), ax, r);
      const dy = sub(b.yBd != null ? b.yBd : bd(b.y), ay, r);
      const xBd = add(ax, mul(dx, bd(t), r), r);
      const yBd = add(ay, mul(dy, bd(t), r), r);
      const hx = a.hx + (b.hx - a.hx) * t;
      return {
        x: toNumber(xBd),
        y: toNumber(yBd),
        xBd,
        yBd,
        hx,
        hy: hx / viewAspect(),
        phi: (a.phi || 0) + ((b.phi || 0) - (a.phi || 0)) * t,
      };
    }

    /** Copy finished screen → prev_screen and keep both aim labels in sync. */
    function commitScreenToPrev() {
      if (!renderer || !renderer.hasScreen || !screenAim) return;
      renderer.commitPrevScreen();
      prevScreenAim = { ...screenAim };
    }

    function beginAimTransition(nextAim) {
      const fromLive = transitionActive && displayAim
        ? displayAim
        : (screenAim || prevScreenAim || floatAim(aim));
      transitionFrom = { ...fromLive };
      transitionTo = floatAim(nextAim);
      transitionStart = performance.now();
      transitionDuration = transitionDurationMs(transitionTo.hx);
      transitionActive = true;
      displayAim = { ...transitionFrom };
      // Snapshot current screen (labeled by screenAim) into prev underlay.
      commitScreenToPrev();
    }

    function updateDisplayAim(now = performance.now()) {
      if (!transitionActive || !transitionFrom || !transitionTo) {
        displayAim = floatAim(aim);
        return;
      }
      const t = transitionDuration > 0
        ? easeInOutQuad((now - transitionStart) / transitionDuration)
        : 1;
      if (t >= 1) {
        displayAim = { ...transitionTo };
        transitionActive = false;
        // Transition done: refresh prev from latest screen so the next zoom warps correctly.
        commitScreenToPrev();
        return;
      }
      displayAim = lerpAim(transitionFrom, transitionTo, t);
    }

    function resolvePresentMode() {
      if (!renderer || !renderer.hasPrevScreen) return PRESENT_MODE_STATIC;
      // Stay on two-quad transition while tweening or until 1×1 has landed.
      if (transitionActive || !renderer.hasScreen) return PRESENT_MODE_TRANSITION;
      return PRESENT_MODE_STATIC;
    }

    function runDraw() {
      return draw().catch((err) => {
        console.error(err);
        showTiming = String(err.message || err);
      });
    }

    // Kick progressive render immediately on committed aim changes.
    scheduleDraw = () => {
      if (!renderer) return;
      clearTimeout(redrawTimer);
      runDraw();
    };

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
      // Match webgpu scout ceiling (16-bit packed iter).
      const scoutImax = Math.min(imax | 0, 65535);
      const hxNow = Math.abs(toNumber(bd(viewAim.hx)));
      const zoomIn = Number.isFinite(prevHx) && prevHx > 0 && Number.isFinite(hxNow)
        && hxNow > 0 && (hxNow / prevHx) < ZOOM_IN_RATIO;
      const centerOrigin = { x: bd(viewAim.x), y: bd(viewAim.y) };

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

      // Scout timer: GPU scout + CPU orbit for the seed (folded into scoutMs).
      const t0 = performance.now();
      const seedPrepared = prepareForOrigin(seedOrigin, scoutImax, dig, viewAim);
      const rotor = [Math.sin(viewAim.phi || 0), Math.cos(viewAim.phi || 0)];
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

      if (!winner || !(winner.maxIter > 0)) {
        const fb = searchFromNewton(viewAim, imax, dig);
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
        origin: { x: bd(found.x), y: bd(found.y) },
        maxIter: winner.maxIter,
        pixelIndex: winner.pixelIndex,
      };

      const keepSeed = () => ({
        origin: zoomIn ? centerOrigin : seedPrepared.origin,
        method: zoomIn ? 'center' : 'scout-seed',
        probes: [{ x: found.x, y: found.y }],
        scoutMs: performance.now() - t0,
        peakIters: winner.maxIter,
      });

      const hitScoutCeil = winner.maxIter >= scoutImax - 1;
      if (imax > scoutImax && hitScoutCeil) {
        return { ...keepSeed(), method: 'scout-seed-cap' };
      }
      if (shouldUpgradeOrigin(winner, scoutImax)) {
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

    /** One present with fresh displayAim + time (keeps coloring alive between GPU waits). */
    function presentOnce(now = performance.now()) {
      if (!renderer || dead) return;
      updateDisplayAim(now);
      const mode = resolvePresentMode();
      const disp = displayAim || floatAim(aim);
      const prevA = mode === PRESENT_MODE_TRANSITION
        ? (prevScreenAim || transitionFrom || disp)
        : disp;
      const nextA = mode === PRESENT_MODE_TRANSITION
        ? (screenAim || transitionTo || disp)
        : disp;
      // Zoom-out: |hx| grows → draw new wide under, old tight over (shrinking inset).
      const zoomOut = mode === PRESENT_MODE_TRANSITION
        && Math.abs(nextA.hx) > Math.abs(prevA.hx);
      renderer.present({
        time: now * 0.001,
        colorMode: coloring === 'lolipop' ? 1 : 0,
        presentMode: mode,
        displayAim: disp,
        prevAim: prevA,
        overlayAim: nextA,
        zoomOut,
      });
    }

    function yieldFrame() {
      return new Promise((r) => requestAnimationFrame(r));
    }

    /**
     * Progressive 16→4→1. Returns summed GPU ms for all three passes.
     * Each finer step reuses 1/16 exact ancestors (4× scale) from the coarser pass.
     * Interior skip uses eroded coarse mask; off for export goldens.
     */
    async function gpuProgressive(prepared, imax, viewAim, gen) {
      const frame = {
        rotor: [Math.sin(viewAim.phi || 0), Math.cos(viewAim.phi || 0)],
        center: [prepared.view.offsetX, prepared.view.offsetY],
        size: [prepared.view.hx, prepared.view.hy],
        imax,
        orbit: prepared.orbit,
        blaBuffer: prepared.blaBuffer,
        squareRadius: 65536.0,
      };
      // Drop stale 1×1 so transition underlay is not covered by the old frame.
      renderer.beginProgressive();
      screenReady = false;
      screenAim = null; // overlay falls back to transitionTo until new 1×1 lands
      const strides = [16, 4, 1];
      let totalPassMs = 0;
      for (let i = 0; i < strides.length; i++) {
        if (dead || gen !== drawGen) return -1;
        const stride = strides[i];
        const tPass0 = performance.now();
        renderer.computePass(frame, {
          stride,
          reusePrev: stride < 16,
          // Fixture capture must match full PT (no solid-guess fill).
          skipInterior: stride < 16 && !exportLognu,
        });
        await renderer.device.queue.onSubmittedWorkDone();
        if (dead || gen !== drawGen) {
          renderer.finishPass(0);
          return -1;
        }
        renderer.finishPass(stride);
        totalPassMs += performance.now() - tPass0;
        if (stride === 1) screenReady = true;
        presentOnce();
        await yieldFrame();
      }
      return totalPassMs;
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

      if (!sameView) {
        // Progressive will refill screen; keep prev_screen for transition underlay.
      }

      let originInfo;
      // Prep = scout/search (GPU+CPU) → full-res orbit/BLA prepare (CPU).
      const tPrep0 = performance.now();
      if (sameView) {
        originInfo = { origin: cachedOrigin, method: 'cached', probes: searchProbes };
      } else if (exportLognu) {
        originInfo = pickOrigin(snap);
      } else if (searchMethod === 'newton') {
        originInfo = searchFromNewton(snap, imax, dig);
      } else if (searchMethod === 'image') {
        originInfo = searchFromImageOrNewton(snap, imax, dig);
      } else {
        try {
          originInfo = await pickOriginViaScout(imax, dig, snap);
        } catch (scoutErr) {
          console.warn('GPU scout failed, falling back to Newton:', scoutErr);
          originInfo = searchFromNewton(snap, imax, dig);
        }
      }
      if (!sameView) {
        searchProbes = originInfo.probes || [];
      }

      if (dead || gen !== drawGen) return;

      let prepMs = 0;
      let gpuMs = 0;
      try {
        // Let transition/time-color paint a couple frames before heavy CPU prepare.
        presentOnce();
        await yieldFrame();
        const preparedSnap = prepareForOrigin(originInfo.origin, imax, dig, snap);
        prepMs = sameView ? 0 : (performance.now() - tPrep0);
        // Scout/prep done — show prep only until the last progressive lands.
        showTiming = `${prepMs | 0}ms prep`;
        presentOnce();
        await yieldFrame();

        gpuMs = await gpuProgressive(preparedSnap, imax, snap, gen);
        if (gpuMs < 0 || dead || gen !== drawGen) {
          commitAimChrome();
          scheduleDraw();
          return;
        }

        screenReady = true;
        firstFrame = false;
        // Always remember what aim the new screen texture was baked at.
        screenAim = floatAim(snap);
        // If the camera has already settled, promote to prev for the next transition.
        if (!transitionActive) {
          commitScreenToPrev();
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
            window.__gbufferCapture = {
              rgba: buf.data,
              width: buf.width,
              height: buf.height,
              maxIters: imax,
              mode: showMode,
              prepMs: prepMs | 0,
              gpuMs: gpuMs | 0,
              refMs: preparedSnap.refMs | 0,
              blaMs: preparedSnap.blaMs | 0,
              cacheHit: !!preparedSnap.cacheHit,
            };
          }
        }
        // Final: prep (scout→orbit) + last progressive pass only.
        showTiming = `${prepMs | 0}ms prep + ${gpuMs | 0}ms gpu`;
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
      presentOnce(now);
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

    function commitAimAndDraw(nextAim) {
      aim = {
        x: nextAim.x,
        y: nextAim.y,
        hx: nextAim.hx,
        hy: nextAim.hy,
        phi: nextAim.phi || 0,
      };
      beginAimTransition(aim);
      commitAimChrome();
      scheduleDraw();
    }

    function simpleZoom(pos, factor) {
      // Click zoom: center on point then scale.
      const dig = currentDigits(mul(aim.hx, bd(Math.min(factor, 1 / factor))));
      const r = rounding(dig);
      commitAimAndDraw({
        x: pos.x,
        y: pos.y,
        hx: mul(aim.hx, bd(factor), r),
        hy: mul(aim.hy, bd(factor), r),
        phi: aim.phi || 0,
      });
    }

    function aimZoom(pos, proposed) {
      if (!proposed.hx) {
        simpleZoom(pos, 1 / 8);
      } else if (
        Math.abs(mouseDownPos.px - pos.px) + Math.abs(mouseDownPos.py - pos.py) < 10
      ) {
        simpleZoom(mouseDownPos, 1 / 8);
      } else {
        commitAimAndDraw({
          x: proposed.x,
          y: proposed.y,
          hx: proposed.hx,
          hy: proposed.hy,
          phi: proposed.phi,
        });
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
      // Apply zoom live; kick progressive after a short idle coalesce.
      const pos = getPos(e);
      const factor = Math.pow(2, e.deltaY / 200);
      applyZoomToward(pos, factor);
      beginAimTransition(aim);
      clearTimeout(wheelTimer);
      clearTimeout(redrawTimer);
      wheelTimer = setTimeout(() => {
        beginAimTransition(aim);
        runDraw();
      }, WHEEL_DEBOUNCE_MS);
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
      screenReady = false;
      prevScreenAim = null;
      screenAim = null;
      firstFrame = true;
      beginAimTransition(aim);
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
          beginAimTransition(aim);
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
      beginAimTransition(aim);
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
