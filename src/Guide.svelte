<script>
  import { onMount, onDestroy } from 'svelte';
  import landmarks from './landmarks.json';
  import { realFrom, cameraSpec } from './deepzoom/scale.js';
  import { serializeAim } from './deepzoom/urlAim.js';

  export let open = false;
  export let onClose = () => {};

  let closeBtn;

  const SECTIONS = [
    { id: 'valleys', title: 'Major Valleys & Cusps' },
    { id: 'filaments', title: 'Filaments & Named Landmarks' },
    {
      id: 'deep',
      title: 'Named Deep Zooms',
      note: 'High-magnification landmarks from RobotMoon and DeepMandelbrot fixtures. Deeper jumps need more iters and may take a few seconds.',
    },
  ];

  $: bySection = SECTIONS.map((s) => ({
    ...s,
    items: landmarks.filter((l) => l.section === s.id),
  }));

  function formatCoord(lm) {
    const y = Number(lm.y);
    const yAbs = Math.abs(y);
    const yStr = yAbs === 0 ? '0' : String(lm.y).replace(/^-/, '');
    const sign = y < 0 ? '−' : '+';
    return `${lm.x} ${sign} ${yStr}i`;
  }

  function formatScale(scale) {
    const n = Number(scale);
    if (!Number.isFinite(n) || n === 0) return String(scale);
    if (n >= 0.01 && n < 1000) return String(n);
    return n.toExponential(2).replace(/e\+/i, 'e');
  }

  function jumpTo(lm) {
    const hx = realFrom(lm.scale);
    const spec = cameraSpec(hx);
    const aim = {
      x: realFrom(lm.x, spec),
      y: realFrom(lm.y, spec),
      hx: realFrom(hx, spec),
      hy: realFrom(hx, spec),
      phi: lm.phi != null ? Number(lm.phi) : 0,
    };
    const q = serializeAim(aim, {
      iters: lm.iters != null ? lm.iters : null,
    });
    if (typeof location !== 'undefined') {
      location.hash = q ? `#${q}` : '';
    }
    onClose();
  }

  function onKeydown(e) {
    if (!open) return;
    if (e.key === 'Escape') {
      e.preventDefault();
      onClose();
    }
  }

  function onBackdrop(e) {
    if (e.target === e.currentTarget) onClose();
  }

  $: if (open && closeBtn) {
    // Defer so the button exists after {#if open}.
    requestAnimationFrame(() => closeBtn && closeBtn.focus());
  }

  onMount(() => {
    window.addEventListener('keydown', onKeydown);
  });

  onDestroy(() => {
    if (typeof window !== 'undefined') {
      window.removeEventListener('keydown', onKeydown);
    }
  });
</script>

{#if open}
  <div
    class="backdrop"
    role="presentation"
    on:click={onBackdrop}
  >
    <div
      class="panel"
      role="dialog"
      aria-modal="true"
      aria-labelledby="guide-title"
      tabindex="-1"
    >
      <header class="panel-head">
        <h2 id="guide-title">Hitchhiker’s Guide to the Mandelbrot Set</h2>
        <button
          type="button"
          class="close-btn"
          bind:this={closeBtn}
          on:click={onClose}
          aria-label="Close guide"
        >
          ×
        </button>
      </header>

      <div class="panel-body">
        <p class="intro">
          Boundary valleys are the narrow, high-iteration cusps pinched between the
          main cardioid and its attached period bulbs, where orbits take a long time
          to escape and wind into dense spirals and filaments. Coordinates follow
          <a href="http://www.mrob.com/pub/muency/valley.html" target="_blank" rel="noopener">Mu-Ency</a>
          and
          <a href="https://robotmoon.com/mandelbrot-set/" target="_blank" rel="noopener">RobotMoon</a>.
          Tap <strong>Go</strong> to jump the explorer to each landmark.
        </p>

        {#each bySection as sec (sec.id)}
          {#if sec.items.length}
            <h3>{sec.title}</h3>
            {#if sec.note}<p class="section-note">{sec.note}</p>{/if}
            <ul class="landmarks">
              {#each sec.items as lm (lm.id)}
                <li class="card">
                  <div class="card-main">
                    <div class="card-title">{lm.name}</div>
                    <div class="card-coord">
                      {formatCoord(lm)}
                      <span class="card-scale">· scale {formatScale(lm.scale)}</span>
                    </div>
                    <p class="card-blurb">{lm.blurb}</p>
                    <div class="card-motif">{lm.motif}</div>
                    {#if lm.source}<div class="card-source">{lm.source}</div>{/if}
                  </div>
                  <button type="button" class="go-btn" on:click={() => jumpTo(lm)}>
                    Go
                  </button>
                </li>
              {/each}
            </ul>
          {/if}
        {/each}

        <h3>Why spiral arms match the bulb</h3>
        <p class="footnote">
          Near a period-<em>n</em> bulb cusp, escaping orbits wind with
          <em>n</em>-fold rotational structure inherited from the bulb’s periodic
          cycle. Enter a period-2 valley and you see two-armed spirals; period-3
          cusps grow three arms; period-4, four — the local dynamics imprint the
          arm count before the orbit finally escapes to infinity.
        </p>
      </div>
    </div>
  </div>
{/if}

<style>
  .backdrop {
    position: fixed;
    inset: 0;
    z-index: 40;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0.75rem;
    background: rgba(0, 0, 0, 0.72);
    touch-action: manipulation;
  }

  .panel {
    width: min(36rem, 100%);
    max-height: min(90dvh, 40rem);
    display: flex;
    flex-direction: column;
    background: #121212;
    border: 1px solid #2a2a2a;
    border-radius: 0.5rem;
    color: #e8e8e8;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.55);
    outline: none;
  }

  .panel-head {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-shrink: 0;
    padding: 0.7rem 0.85rem;
    border-bottom: 1px solid #2a2a2a;
  }

  .panel-head h2 {
    margin: 0;
    flex: 1;
    font-size: 0.95rem;
    font-weight: 700;
    line-height: 1.25;
  }

  .close-btn {
    flex-shrink: 0;
    width: 1.75rem;
    height: 1.75rem;
    padding: 0;
    border: 0;
    border-radius: 999px;
    background: #3273dc;
    color: #fff;
    font-size: 1.25rem;
    line-height: 1;
    cursor: pointer;
  }

  .close-btn:hover,
  .close-btn:focus {
    filter: brightness(1.12);
    outline: none;
  }

  .panel-body {
    overflow: auto;
    padding: 0.75rem 0.85rem 1rem;
    -webkit-overflow-scrolling: touch;
  }

  .intro,
  .footnote {
    margin: 0 0 0.85rem;
    font-size: 0.8rem;
    line-height: 1.45;
    color: #c8c8c8;
  }

  .intro a {
    color: #8eb0e8;
  }

  .footnote {
    margin-top: 0.35rem;
    margin-bottom: 0;
  }

  h3 {
    margin: 0.9rem 0 0.45rem;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #9ab4e8;
  }

  .landmarks {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
  }

  .card {
    display: flex;
    align-items: flex-start;
    gap: 0.55rem;
    padding: 0.55rem 0.6rem;
    background: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-radius: 0.35rem;
  }

  .card-main {
    min-width: 0;
    flex: 1;
  }

  .card-title {
    font-size: 0.85rem;
    font-weight: 700;
    line-height: 1.2;
  }

  .section-note {
    margin: 0 0 0.5rem;
    font-size: 0.72rem;
    line-height: 1.4;
    color: #999;
  }

  .card-coord {
    margin-top: 0.15rem;
    font: 11px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace;
    color: #a8a8a8;
  }

  .card-scale {
    color: #7a9ad4;
  }

  .card-blurb {
    margin: 0.35rem 0 0;
    font-size: 0.75rem;
    line-height: 1.4;
    color: #c8c8c8;
  }

  .card-motif {
    margin-top: 0.3rem;
    font-size: 0.7rem;
    color: #8eb0e8;
    font-style: italic;
  }

  .card-source {
    margin-top: 0.25rem;
    font-size: 0.65rem;
    color: #777;
  }

  .go-btn {
    flex-shrink: 0;
    align-self: center;
    min-width: 2.5rem;
    height: 1.65rem;
    padding: 0 0.65rem;
    border: 0;
    border-radius: 999px;
    background: #3273dc;
    color: #fff;
    font-size: 0.75rem;
    font-weight: 700;
    cursor: pointer;
    touch-action: manipulation;
  }

  .go-btn:hover,
  .go-btn:focus {
    filter: brightness(1.12);
    outline: none;
  }
</style>
