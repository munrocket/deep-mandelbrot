<script>
  export let showCenter = 'center (-0.75, 0)';
  export let showScale = 'scale 3';
  export let onReset = () => {};
</script>

<header>
  <nav class="navbar is-black bar" role="navigation" aria-label="main navigation">
    <div class="navbar-brand row">
      <h1 class="title">
        <a
          class="brand"
          href="https://twitter.com/intent/tweet?text={encodeURIComponent('Exploring deep Mandelbrot zooms in the browser with WebGPU — https://deep-mandelbrot.js.org')}"
          target="_blank"
          rel="noopener"
          title="Share on Twitter"
        >DeepMandelbrot</a>
      </h1>
      <button
        id="zoomOut"
        class="update has-background-link has-text-white"
        type="button"
        on:click={onReset}
        title="Reset view"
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
      <div class="loc" title="{showScale} {showCenter}">
        <span>{showScale}</span>
        <span>{showCenter}</span>
      </div>
      <a
        class="github has-background-link has-text-white"
        rel="noopener"
        href="https://github.com/munrocket/deep-mandelbrot"
        target="_blank"
      >github</a>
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
    gap: 0.75rem;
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

  .update {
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
  }

  .update:hover {
    filter: brightness(1.1);
  }

  .update .icon {
    width: 0.65rem;
    height: 0.65rem;
  }

  .loc {
    flex: 1;
    min-width: 0;
    display: flex;
    align-items: center;
    gap: 0.85rem;
    overflow: hidden;
    white-space: nowrap;
    font: 11px/1 ui-monospace, SFMono-Regular, Menlo, monospace;
    color: #c8c8c8;
  }

  .loc span {
    overflow: hidden;
    text-overflow: ellipsis;
  }

  a.github {
    display: inline-flex;
    align-items: center;
    height: 1.3rem;
    padding: 0 0.5em;
    border-radius: 3px;
    color: #fff !important;
    font: 12px/1 ui-monospace, SFMono-Regular, Menlo, monospace;
    flex-shrink: 0;
    margin-left: auto;
  }

  a.github:hover {
    filter: brightness(1.1);
  }

  @media screen and (max-width: 720px) {
    .loc {
      display: none;
    }
  }
</style>
