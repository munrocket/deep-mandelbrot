<script>
  export let showLoc = 'center (-0.75, 0) scale 3';
  export let onReset = () => {};

  const SITE = 'https://mandelbrot.js.org/';

  // Split so scale stays visible when x/y ellipsis on narrow / deep-zoom strings.
  $: scaleMatch = String(showLoc || '').match(/^(.*?)\s+(scale\s+\S+)\s*$/i);
  $: locXy = scaleMatch ? scaleMatch[1] : showLoc;
  $: locScale = scaleMatch ? scaleMatch[2] : '';

  function shareTwitter(e) {
    e.preventDefault();
    // Keep fractal coords in the tweet body (intent `url` can drop hash).
    const shareUrl = SITE + (typeof location !== 'undefined' ? location.hash : '');
    const text = `Exploring deep Mandelbrot zooms in the browser with WebGPU\n${shareUrl}`;
    const href = `https://twitter.com/intent/tweet?text=${encodeURIComponent(text)}`;
    window.open(href, '_blank', 'noopener');
  }
</script>

<header>
  <nav class="navbar is-black bar" role="navigation" aria-label="main navigation">
    <div class="navbar-brand row">
      <h1 class="title">
        <a
          class="brand"
          href="https://twitter.com/intent/tweet"
          on:click={shareTwitter}
          target="_blank"
          rel="noopener"
          title="Share this view on Twitter"
        >DeepMandelbrot</a>
      </h1>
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
      <div class="loc" title={showLoc}>
        <span class="loc-xy">{locXy}</span>
        {#if locScale}<span class="loc-scale">{locScale}</span>{/if}
      </div>
      <button
        id="zoomOut"
        class="icon-btn has-background-link has-text-white"
        type="button"
        on:click={onReset}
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
  .bar {
    min-height: 2rem;
    height: 2rem;
  }

  .row {
    width: 100%;
    height: 2rem;
    min-height: 2rem;
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding: 0 0.6rem;
  }

  .title {
    margin: 0;
    padding: 0;
    font-size: 0.95rem;
    font-weight: 700;
    line-height: 1;
    flex-shrink: 0;
  }

  a.brand {
    color: #fff;
    text-decoration: none;
    cursor: pointer;
  }

  a.brand:hover {
    color: #fff;
    opacity: 0.85;
  }

  .icon-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.1rem;
    height: 1.1rem;
    padding: 0;
    border: 0;
    border-radius: 999px;
    cursor: pointer;
    flex-shrink: 0;
    color: #fff !important;
    text-decoration: none;
  }

  .icon-btn:hover {
    filter: brightness(1.1);
  }

  .icon-btn .icon {
    width: 0.65rem;
    height: 0.65rem;
  }

  #zoomOut {
    width: 1.2rem;
    height: 1.2rem;
  }

  #zoomOut .icon {
    width: 0.75rem;
    height: 0.75rem;
  }

  a.github {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.15rem;
    height: 1.15rem;
    color: #fff;
    flex-shrink: 0;
    line-height: 0;
  }

  a.github:hover {
    opacity: 0.85;
  }

  a.github svg {
    width: 1.15rem;
    height: 1.15rem;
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

  @media screen and (max-width: 720px) {
    .row {
      gap: 0.4rem;
      padding: 0 0.45rem;
    }

    .title {
      font-size: 0.85rem;
    }

    .loc {
      font-size: 10px;
    }
  }
</style>
