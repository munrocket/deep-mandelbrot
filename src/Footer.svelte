<script>
  export let showIters = 2048;
  export let showDigits = 20;
  export let showMode = 'PT';
  export let showTiming = '…';
  export let coloring = 'smooth';
  export let searchMethod = 'scouts';
  export let onBumpIters = (_dir) => {};
  export let onBumpDigits = (_dir) => {};
  export let onColoringChange = () => {};
  export let onModeChange = () => {};
  export let onSearchChange = () => {};
</script>

<!-- Avoid Bulma's .footer (huge padding); keep a flat status bar. -->
<footer class="statusbar">
  <div class="tweak" title="Iteration budget">
    <span class="tweak-label">iters</span>
    <span class="tweak-val">{showIters}</span>
    <button type="button" class="tweak-btn has-background-warning" on:click={() => onBumpIters(-1)} aria-label="Fewer iterations">−</button>
    <button type="button" class="tweak-btn has-background-success has-text-white" on:click={() => onBumpIters(1)} aria-label="More iterations">+</button>
  </div>

  <div class="tweak" title="BigDecimal digits">
    <span class="tweak-label">digits</span>
    <span class="tweak-val">{showDigits}</span>
    <button type="button" class="tweak-btn has-background-warning" on:click={() => onBumpDigits(-1)} aria-label="Fewer digits">−</button>
    <button type="button" class="tweak-btn has-background-success has-text-white" on:click={() => onBumpDigits(1)} aria-label="More digits">+</button>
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
      <option value="lolipop">lolipop</option>
    </select>
  </div>

  <div class="tweak" title="Perturbation only (PT) or with BLA skips">
    <span class="tweak-label">mode</span>
    <select
      class="tweak-select"
      bind:value={showMode}
      on:change={() => onModeChange()}
      aria-label="Algorithm mode"
    >
      <option value="PT">PT</option>
      <option value="BLA">BLA</option>
    </select>
  </div>

  <div class="tweak" title="Reference search: scouts, previous image, or Newton–Raphson">
    <span class="tweak-label">search</span>
    <select
      class="tweak-select"
      bind:value={searchMethod}
      on:change={() => onSearchChange()}
      aria-label="Reference search method"
    >
      <option value="scouts">scouts</option>
      <option value="image">image</option>
      <option value="newton">newton</option>
    </select>
  </div>

  <div class="hud">{showTiming}</div>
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
    max-width: 7.5rem;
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
    text-overflow: ellipsis;
    font: 12px/1 ui-monospace, SFMono-Regular, Menlo, monospace;
    pointer-events: none;
    text-align: right;
  }
</style>
