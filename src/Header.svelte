<script>
  export let showLoc = 'center (-0.75, 0) scale 2';
  export let onReset = () => {};
  export let onOpenGuide = () => {};
  export let autopilotActive = false;
  export let onToggleAutopilot = () => {};

  const SITE = 'https://mandelbrot.js.org/';

  // Split so scale stays visible when x/y ellipsis on narrow / deep-zoom strings.
  $: scaleMatch = String(showLoc || '').match(/^(.*?)\s+(scale\s+\S+)\s*$/i);
  $: locXy = scaleMatch ? scaleMatch[1] : showLoc;
  $: locScale = scaleMatch ? scaleMatch[2] : '';

  let lastResetAt = 0;

  function shareTwitter(e) {
    e.preventDefault();
    // Keep fractal coords in the tweet body (intent `url` can drop hash).
    const shareUrl = SITE + (typeof location !== 'undefined' ? location.hash : '');
    const text = `Exploring deep Mandelbrot zooms in the browser with WebGPU\n${shareUrl}`;
    const href = `https://twitter.com/intent/tweet?text=${encodeURIComponent(text)}`;
    window.open(href, '_blank', 'noopener');
  }

  function handleReset(e) {
    e.preventDefault();
    e.stopPropagation();
    // Mobile can synthesize click after pointerup — debounce double-fire.
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (now - lastResetAt < 400) return;
    lastResetAt = now;
    onReset();
  }
</script>

<header>
  <nav class="bar" role="navigation" aria-label="main navigation">
    <div class="row">
      <h1 class="title">
        <a
          class="brand-btn has-background-link has-text-white"
          href="https://twitter.com/intent/tweet"
          on:click={shareTwitter}
          target="_blank"
          rel="noopener"
          title="Share this view on Twitter"
        >
          <span>DeepMandelbrot</span>
          <svg class="share-icon" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" aria-hidden="true">
            <path
              fill="none"
              stroke="currentColor"
              stroke-width="2.75"
              stroke-linecap="round"
              stroke-linejoin="round"
              d="M7 17L17 7M9 7h8v8"
            />
          </svg>
        </a>
      </h1>
      <button
        id="guide"
        class="icon-btn has-background-link has-text-white"
        type="button"
        on:click={onOpenGuide}
        title="Hitchhiker’s Guide"
        aria-label="Open Hitchhiker’s Guide"
      >
        <span class="guide-label" aria-hidden="true">?</span>
      </button>
      <button
        id="autopilot"
        class="icon-btn has-background-link has-text-white"
        class:autopilot-on={autopilotActive}
        type="button"
        on:click={onToggleAutopilot}
        title={autopilotActive ? 'Stop Autopilot (Space)' : 'Autopilot (Space)'}
        aria-label={autopilotActive ? 'Stop Autopilot' : 'Start Autopilot'}
        aria-pressed={autopilotActive}
      >
        {#if autopilotActive}
          <svg class="icon" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" aria-hidden="true">
            <rect x="6" y="5" width="4" height="14" rx="1" fill="currentColor" />
            <rect x="14" y="5" width="4" height="14" rx="1" fill="currentColor" />
          </svg>
        {:else}
          <svg class="icon" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" aria-hidden="true">
            <path fill="currentColor" d="M8 5.14v13.72L19 12 8 5.14z" />
          </svg>
        {/if}
      </button>
      <div class="loc" title={showLoc}>
        <span class="loc-xy">{locXy}</span>
        {#if locScale}<span class="loc-scale">{locScale}</span>{/if}
        {#if autopilotActive}<span class="loc-auto">autopilot</span>{/if}
      </div>
      <button
        id="reload"
        class="icon-btn has-background-link has-text-white"
        type="button"
        on:pointerup={handleReset}
        on:click={handleReset}
        title="Reset view"
        aria-label="Reset view"
      >
        <svg class="icon" xmlns="http://www.w3.org/2000/svg" viewBox="-25 -25 562 562" aria-hidden="true">
          <path fill="currentColor" d="M256.455 8c66.269.119 126.437 26.233 170.859 68.685l35.715-35.715C478.149
          25.851 504 36.559 504 57.941V192c0 13.255-10.745 24-24 24H345.941c-21.382
          0-32.09-25.851-16.971-40.971l41.75-41.75c-30.864-28.899-70.801-44.907-113.23-45.273-92.398-.798-170.283
          73.977-169.484 169.442C88.764 348.009 162.184 424 256 424c41.127 0 79.997-14.678 110.629-41.556 4.743-4.161
          11.906-3.908 16.368.553l39.662 39.662c4.872 4.872 4.631 12.815-.482 17.433C378.202 479.813 319.926 504 256
          504 119.034 504 8.001 392.967 8 256.002 7.999 119.193 119.646 7.755 256.455 8z"></path>
        </svg>
      </button>
    </div>
  </nav>
</header>

<style>
  header {
    position: relative;
    z-index: 5;
    flex-shrink: 0;
  }

  .bar {
    min-height: 2rem;
    height: 2rem;
    background: #0a0a0a;
  }

  .row {
    width: 100%;
    height: 2rem;
    min-height: 2rem;
    display: flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0 0.35rem;
  }

  .title {
    margin: 0;
    padding: 0;
    font-size: 0.95rem;
    font-weight: 700;
    line-height: 1;
    flex-shrink: 0;
  }

  a.brand-btn {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    box-sizing: border-box;
    height: 1.5rem;
    padding: 0 0.45rem 0 0.6rem;
    border-radius: 999px;
    color: #fff !important;
    text-decoration: none;
    cursor: pointer;
    line-height: 1;
    font-family: inherit;
    font-size: 0.85rem;
    font-weight: 700;
  }

  a.brand-btn:hover {
    filter: brightness(1.1);
    color: #fff !important;
  }

  .share-icon {
    width: 0.8rem;
    height: 0.8rem;
    flex-shrink: 0;
  }

  .icon-btn {
    position: relative;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    box-sizing: border-box;
    width: 1.5rem;
    height: 1.5rem;
    margin: 0;
    padding: 0;
    border: 0;
    border-radius: 999px;
    cursor: pointer;
    flex-shrink: 0;
    color: #fff !important;
    text-decoration: none;
    font-family: inherit;
    font-size: 0.85rem;
    line-height: 1;
    appearance: none;
    -webkit-appearance: none;
    touch-action: manipulation;
    -webkit-tap-highlight-color: transparent;
  }

  /* Enlarge tap target without growing the visible chrome. */
  .icon-btn::before {
    content: '';
    position: absolute;
    inset: -0.55rem;
  }

  .icon-btn:hover {
    filter: brightness(1.1);
  }

  .icon-btn .icon {
    width: 0.72rem;
    height: 0.72rem;
    pointer-events: none;
  }

  .guide-label {
    font-size: 0.85rem;
    font-weight: 700;
    line-height: 1;
    pointer-events: none;
  }

  .loc {
    margin-left: auto;
    min-width: 0;
    flex: 1 1 auto;
    max-width: none;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 0.35rem;
    overflow: hidden;
    white-space: nowrap;
    font: 11px/1 ui-monospace, SFMono-Regular, Menlo, monospace;
    color: #c8c8c8;
    text-align: right;
  }

  .loc-xy {
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .loc-scale {
    flex-shrink: 0;
    color: #eee;
  }

  .loc-auto {
    flex-shrink: 0;
    color: #7ec8ff;
  }

  .icon-btn.autopilot-on {
    background: #3273dc !important;
    box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.35);
  }

  @media screen and (max-width: 720px) {
    .row {
      gap: 0.25rem;
      padding: 0 0.25rem;
    }

    .title {
      font-size: 0.85rem;
    }

    a.brand-btn {
      font-size: 0.72rem;
      padding: 0 0.45rem 0 0.5rem;
    }

    .loc {
      font-size: 10px;
    }
  }
</style>
