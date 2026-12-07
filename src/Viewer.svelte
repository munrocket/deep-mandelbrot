<script>
  import { onMount } from 'svelte';
  import {
    bd, prepareView, add, sub, mul, div, rounding, digitsForScale, toNumber,
  } from './deepzoom/index.js';
  import { createRenderer } from './deepzoom/webgpu.js';

  const IMAX = 1024;
  const DEFAULT_AIM = () => ({
    x: bd('-0.75'),
    y: bd('0'),
    hx: bd('1.25'),
    hy: bd('1.15'),
    phi: 0,
  });

  let status = 'init…';
  let gpuCanvas;
  let controlCanvas;
  let resetView = () => {};

  let aim = DEFAULT_AIM();

  onMount(() => {
    let renderer = null;
    let redrawTimer = null;
    let resizeRequestId = 0;
    let dead = false;

    let mouseDownPos = null;
    let newAim = {};
    let isDrawingAim = false;
    let wheelAccum = 0;
    let wheelTimer = null;
    let prevPhi = null;
    let prevCos = 1;
    let prevSin = 0;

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

    function getPos(e) {
      trig();
      const dig = digitsForScale(aim.hx);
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

    function scheduleDraw() {
      if (!renderer) return;
      status = 'computing reference…';
      clearTimeout(redrawTimer);
      redrawTimer = setTimeout(() => {
        try {
          draw();
        } catch (err) {
          console.error(err);
          status = String(err.message || err);
        }
      }, 30);
    }

    function draw() {
      if (!renderer || dead) return;
      syncControlSize();
      const { width, height } = renderer.configure();
      const ratio = width / height;
      const dig = digitsForScale(aim.hx);
      const r = rounding(dig);
      if (ratio > 1) {
        aim.hx = mul(aim.hy, bd(ratio), r);
      } else {
        aim.hy = div(aim.hx, bd(ratio), r);
      }

      const t0 = performance.now();
      // KF2-style reference: highest iteration + geometric center of that region
      const prepared = prepareView(aim, IMAX, {
        digits: dig,
        search: { repeats: 8, grid: 9 },
      });
      const t1 = performance.now();

      const imax = Math.max(1, Math.min(IMAX, prepared.ref.M || IMAX));
      renderer.draw({
        rotator: [Math.sin(aim.phi), Math.cos(aim.phi)],
        center: [prepared.view.offsetX, prepared.view.offsetY],
        size: [prepared.view.hx, prepared.view.hy],
        imax,
        orbit: prepared.orbit,
        squareRadius: 1e5,
      });

      const scale = toNumber(aim.hx);
      status = `ref ${prepared.ref.M} iters · ${dig} digits · scale ${scale.toExponential(2)} · ${(t1 - t0) | 0}ms`;
      clearOverlay();
    }

    function simpleZoom(pos, factor) {
      const dig = digitsForScale(mul(aim.hx, bd(Math.min(factor, 1 / factor))));
      const r = rounding(dig);
      aim.x = pos.x;
      aim.y = pos.y;
      aim.hx = mul(aim.hx, bd(factor), r);
      aim.hy = mul(aim.hy, bd(factor), r);
      scheduleDraw();
    }

    function wheelZoom(pos) {
      const factor = Math.pow(2, -wheelAccum / 200);
      const dig = digitsForScale(mul(aim.hx, bd(Math.min(factor, 1 / factor))));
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
      const dig = digitsForScale(aim.hx);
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
      if (wheelAccum === 0) {
        clearTimeout(wheelTimer);
        wheelTimer = setTimeout(() => wheelZoom(getPos(e)), 100);
      }
      wheelAccum += e.deltaY;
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

    resetView = () => {
      aim = DEFAULT_AIM();
      scheduleDraw();
    };

    control.addEventListener('mousedown', onMouseDown);
    control.addEventListener('mouseup', onMouseUp);
    control.addEventListener('mousemove', onMouseMove);
    control.addEventListener('wheel', onWheel, { passive: false });
    control.addEventListener('contextmenu', onContextMenu);
    window.addEventListener('mouseup', onWindowMouseUp);
    window.addEventListener('resize', onResize);

    (async () => {
      try {
        renderer = await createRenderer(gpuCanvas);
        if (dead) {
          renderer.destroy();
          return;
        }
        scheduleDraw();
      } catch (err) {
        console.error(err);
        status = String(err.message || err);
      }
    })();

    return () => {
      dead = true;
      control.removeEventListener('mousedown', onMouseDown);
      control.removeEventListener('mouseup', onMouseUp);
      control.removeEventListener('mousemove', onMouseMove);
      control.removeEventListener('wheel', onWheel);
      control.removeEventListener('contextmenu', onContextMenu);
      window.removeEventListener('mouseup', onWindowMouseUp);
      window.removeEventListener('resize', onResize);
      clearTimeout(redrawTimer);
      clearTimeout(wheelTimer);
      if (renderer) renderer.destroy();
    };
  });
</script>

<div class="viewer">
  <canvas bind:this={gpuCanvas} id="gpumandel"></canvas>
  <canvas bind:this={controlCanvas} id="glcontrol"></canvas>

  <button id="zoomOut" class="button is-black is-rounded" type="button" on:click={resetView} title="Reset view">
    <svg class="icon" xmlns="http://www.w3.org/2000/svg" viewBox="-25 -25 562 562">
      <path fill="#ffffff" d="M256.455 8c66.269.119 126.437 26.233 170.859 68.685l35.715-35.715C478.149
      25.851 504 36.559 504 57.941V192c0 13.255-10.745 24-24 24H345.941c-21.382
      0-32.09-25.851-16.971-40.971l41.75-41.75c-30.864-28.899-70.801-44.907-113.23-45.273-92.398-.798-170.283
      73.977-169.484 169.442C88.764 348.009 162.184 424 256 424c41.127 0 79.997-14.678 110.629-41.556 4.743-4.161
      11.906-3.908 16.368.553l39.662 39.662c4.872 4.872 4.631 12.815-.482 17.433C378.202 479.813 319.926 504 256
      504 119.034 504 8.001 392.967 8 256.002 7.999 119.193 119.646 7.755 256.455 8z"></path>
    </svg>
  </button>

  <div class="hud">{status}</div>
  <p class="hint">drag aim box · click ×8 · right-click ÷8 · wheel zoom</p>
</div>

<style>
  .viewer {
    flex: 1;
    position: relative;
    background: #0a0a0a;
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

  #zoomOut {
    position: absolute;
    bottom: 0.4em;
    left: 0.4em;
    width: 2.3em;
    font-size: 1em;
    z-index: 2;
    padding: 0;
  }

  #zoomOut .icon {
    width: 1.1em;
    height: 1.1em;
  }

  @media screen and (min-width: 1088px) {
    #zoomOut {
      display: none;
    }
  }

  .hud {
    position: absolute;
    left: 3.2em;
    bottom: 0.6em;
    color: #c8c8c8;
    font: 12px/1.3 ui-monospace, SFMono-Regular, Menlo, monospace;
    pointer-events: none;
    text-shadow: 0 1px 2px #000;
    z-index: 2;
  }

  .hint {
    position: absolute;
    right: 0.6em;
    bottom: 0.6em;
    color: #888;
    font: 12px/1.3 system-ui, sans-serif;
    margin: 0;
    pointer-events: none;
    z-index: 2;
  }
</style>
