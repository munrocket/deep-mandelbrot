<script>
  import { onMount } from 'svelte';

  export let showIters = 2048;
  export let showAlgo = 'PT';
  export let showFloat = '';
  export let showTiming = '…';
  export let coloring = 'smooth';
  export let onBumpIters = (_dir) => {};
  export let onColoringChange = () => {};

  let hudEl;
  let hudText = '';
  let measureCtx;

  $: algoHud = showFloat ? `${showAlgo}.${showFloat}` : showAlgo;
  $: hudLabel = `${algoHud}:${showTiming}`;

  /** ` 12ms cpu + 34ms gpu` → `12ms+34ms` (already-compact strings stay put). */
  function compactTiming(timing) {
    return String(timing)
      .replace(/\s*cpu\s*\+\s*/i, '+')
      .replace(/\s*cpu\s*$/i, '')
      .replace(/\s*gpu\s*$/i, '')
      .replace(/\s+/g, '')
      .trim();
  }

  function textWidth(text, font) {
    if (typeof document === 'undefined') return 0;
    if (!measureCtx) measureCtx = document.createElement('canvas').getContext('2d');
    measureCtx.font = font;
    return measureCtx.measureText(text).width;
  }

  /**
   * When the status line is narrower than the label, keep the tail:
   * `BLA.i:12ms+34ms` → `…i:12ms+34ms`.
   */
  function fitHudLabel(full) {
    if (!hudEl || typeof getComputedStyle !== 'function') return full;
    const max = hudEl.clientWidth;
    if (max <= 0) return full;
    const cs = getComputedStyle(hudEl);
    const font = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
    if (textWidth(full, font) <= max) return full;
    const compact = `${algoHud}:${compactTiming(showTiming)}`;
    if (textWidth(compact, font) <= max) return compact;
    const ell = '…';
    let lo = 0;
    let hi = compact.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (textWidth(ell + compact.slice(mid), font) <= max) hi = mid;
      else lo = mid + 1;
    }
    return lo >= compact.length ? ell : ell + compact.slice(lo);
  }

  function updateHudText() {
    hudText = fitHudLabel(hudLabel);
  }

  $: hudLabel, hudEl, updateHudText();

  onMount(() => {
    updateHudText();
    if (typeof ResizeObserver !== 'function' || !hudEl) return undefined;
    const ro = new ResizeObserver(() => updateHudText());
    ro.observe(hudEl);
    return () => ro.disconnect();
  });

  /** Phones/tablets: round (21k). Desktop: one decimal (21.4k). */
  function isCompactItersUi() {
    return typeof matchMedia === 'function'
      && matchMedia('(hover: none), (any-pointer: coarse)').matches;
  }

  /** Compact iters for the status bar: 21400 → 21.4k (PC) / 21k (mobile). */
  function formatIters(n) {
    const v = Math.max(0, Math.floor(Number(n) || 0));
    const compact = isCompactItersUi();
    if (v >= 1000000) {
      const m = v / 1000000;
      if (compact) return `${Math.round(m)}M`;
      return `${m.toFixed(1).replace(/\.0$/, '')}M`;
    }
    if (v >= 1000) {
      const k = v / 1000;
      if (compact) return `${Math.round(k)}k`;
      return `${k.toFixed(1).replace(/\.0$/, '')}k`;
    }
    return String(v);
  }
</script>

<!-- Avoid Bulma's .footer (huge padding); keep a flat status bar. -->
<footer class="statusbar">
  <div class="tweak" title="Iteration budget: {showIters}">
    <span class="tweak-label">iters</span>
    <span class="tweak-val">{formatIters(showIters)}</span>
    <button type="button" class="tweak-btn has-background-warning" on:click={() => onBumpIters(-1)} aria-label="Fewer iterations">−</button>
    <button type="button" class="tweak-btn has-background-success has-text-white" on:click={() => onBumpIters(1)} aria-label="More iterations">+</button>
  </div>

  <div class="tweak" title="Coloring algorithm">
    <span class="tweak-label">coloring</span>
    <select
      class="tweak-select"
      bind:value={coloring}
      on:change={() => onColoringChange()}
      aria-label="Coloring algorithm"
    >
      <option value="smooth">smooth</option>
      <option value="lollipop">lollipop</option>
      <option value="grid">grid</option>
      <option value="distance">distance</option>
      <option value="stripe">stripe</option>
      <option value="chromo">chromo</option>
    </select>
  </div>

  <div class="hud" title={hudLabel} bind:this={hudEl}>{hudText}</div>
  <a
    class="github"
    rel="noopener"
    href="https://github.com/munrocket/deep-mandelbrot"
    target="_blank"
    title="GitHub"
    aria-label="GitHub repository"
  >
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" aria-hidden="true">
      <path fill="currentColor" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38
        0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01
        1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95
        0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04
        2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01
        1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path>
    </svg>
  </a>
</footer>

<style>
  .statusbar {
    box-sizing: border-box;
    min-height: 2rem;
    height: auto;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.6rem;
    row-gap: 0.25rem;
    padding: 0.35rem 0.65rem;
    padding-bottom: max(0.35rem, env(safe-area-inset-bottom));
    background: #000;
    color: #c8c8c8;
    z-index: 5;
  }

  .tweak {
    display: inline-flex;
    align-items: center;
    gap: 0.2rem;
    flex-shrink: 0;
    font: 12px/1 ui-monospace, SFMono-Regular, Menlo, monospace;
    color: #c8c8c8;
  }

  .tweak-label {
    color: #888;
  }

  .tweak-val {
    color: #eee;
    padding: 0 0.1rem;
  }

  .tweak-btn {
    position: relative;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.1rem;
    height: 1.1rem;
    padding: 0;
    border: 0;
    border-radius: 999px;
    cursor: pointer;
    line-height: 1;
    font: 12px/1 system-ui, sans-serif;
    flex-shrink: 0;
    touch-action: manipulation;
  }

  /* Invisible pad to ≥24×24px hit target (Lighthouse); visible circle stays 1.1rem. */
  .tweak-btn::before {
    content: '';
    position: absolute;
    inset: -0.25rem;
  }

  .tweak-btn:hover {
    filter: brightness(1.1);
  }

  .tweak-select {
    appearance: none;
    background: #1a1a1a;
    color: #eee;
    border: 1px solid #333;
    border-radius: 3px;
    padding: 0.1rem 0.35rem;
    font: 12px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace;
    cursor: pointer;
    max-width: 9.5rem;
  }

  .tweak-select:hover,
  .tweak-select:focus {
    border-color: #555;
    outline: none;
  }

  .hud {
    flex: 1;
    min-width: 0;
    overflow: hidden;
    white-space: nowrap;
    text-align: right;
    font: 12px/1 ui-monospace, SFMono-Regular, Menlo, monospace;
    pointer-events: none;
  }

  a.github {
    position: relative;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.15rem;
    height: 1.15rem;
    color: #fff;
    flex-shrink: 0;
    line-height: 0;
    touch-action: manipulation;
  }

  a.github::before {
    content: '';
    position: absolute;
    inset: -0.2rem;
  }

  a.github:hover {
    opacity: 0.85;
  }

  a.github svg {
    width: 1.15rem;
    height: 1.15rem;
  }
</style>
