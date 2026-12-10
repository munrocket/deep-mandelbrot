/**
 * WebGPU renderer: compute G-buffer (lognu, N.x, N.y, mask) + cheap present pass.
 */
import {
  COMPUTE_SHADER,
  COMPUTE_SHADER_EXT,
  EXTENDED_SCALE_THRESHOLD,
  PRESENT_SHADER,
} from './shaders.wgsl.js';

// rotor(8)+center(8)+size(8)+imax/orbit(8)+radius/w/h/bla(16)+pixel_scale+exp+track(16)=64
const COMPUTE_UNIFORM_SIZE = 64;
const PRESENT_UNIFORM_SIZE = 16;
const WINNER_BYTES = 8; // packed atomic + pad
const SCOUT_W = 128;
const SCOUT_H = 128;
/** Scout iter ceiling: fits 18-bit packed winner and keeps the 128² pass snappy. */
const SCOUT_IMAX_CAP = 65535;
const WIN_ITER_SHIFT = 14;
const WIN_INDEX_MASK = 0x3fff;
const ENV_URL = 'images/reflection.jpg';
const WORKGROUP = 8;

/** IEEE-like frexp: x = m · 2^e with m ∈ [0.5, 1) (or negative). */
function frexp64(x) {
  if (x === 0 || !Number.isFinite(x)) return { m: 0, e: 0 };
  let e = Math.floor(Math.log2(Math.abs(x))) + 1;
  let m = x * Math.pow(2, -e);
  if (Math.abs(m) >= 1) {
    m *= 0.5;
    e += 1;
  } else if (m !== 0 && Math.abs(m) < 0.5) {
    m *= 2;
    e -= 1;
  }
  return { m, e };
}

function useExtendedScale(scale) {
  return scale > 0 && scale < EXTENDED_SCALE_THRESHOLD;
}

async function loadEnvTexture(device) {
  const res = await fetch(ENV_URL);
  if (!res.ok) {
    throw new Error(`Failed to load ${ENV_URL}: ${res.status}`);
  }
  const bitmap = await createImageBitmap(await res.blob());
  const texture = device.createTexture({
    size: [bitmap.width, bitmap.height],
    format: 'rgba8unorm',
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.copyExternalImageToTexture(
    { source: bitmap },
    { texture },
    [bitmap.width, bitmap.height],
  );
  bitmap.close();
  return texture;
}

export async function createRenderer(canvas) {
  if (!navigator.gpu) {
    throw new Error('WebGPU is not available in this browser');
  }
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });
  if (!adapter) {
    throw new Error('No WebGPU adapter');
  }

  const device = await adapter.requestDevice();
  let lost = false;
  let lostReason = '';
  device.lost.then((info) => {
    lost = true;
    lostReason = (info && info.message) || 'GPU device lost';
    console.error('WebGPU device lost:', lostReason);
  });
  device.addEventListener('uncapturederror', (e) => {
    console.error('WebGPU error:', e.error);
  });

  const context = canvas.getContext('webgpu');
  if (!context) {
    throw new Error('Failed to get WebGPU canvas context');
  }

  const format = navigator.gpu.getPreferredCanvasFormat();

  device.pushErrorScope('validation');
  const computeModule = device.createShaderModule({ code: COMPUTE_SHADER });
  const computeModuleExt = device.createShaderModule({ code: COMPUTE_SHADER_EXT });
  const presentModule = device.createShaderModule({ code: PRESENT_SHADER });

  const computePipeline = await device.createComputePipelineAsync({
    layout: 'auto',
    compute: { module: computeModule, entryPoint: 'cs_main' },
  });
  const computePipelineExt = await device.createComputePipelineAsync({
    layout: 'auto',
    compute: { module: computeModuleExt, entryPoint: 'cs_main' },
  });

  const presentPipeline = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: { module: presentModule, entryPoint: 'vs_quad' },
    fragment: {
      module: presentModule,
      entryPoint: 'fs_present',
      targets: [{ format }],
    },
    primitive: { topology: 'triangle-list' },
  });
  const pipelineErr = await device.popErrorScope();
  const [computeInfo, computeExtInfo, presentInfo] = await Promise.all([
    computeModule.getCompilationInfo(),
    computeModuleExt.getCompilationInfo(),
    presentModule.getCompilationInfo(),
  ]);
  const shaderMsgs = [
    ...computeInfo.messages,
    ...computeExtInfo.messages,
    ...presentInfo.messages,
  ]
    .filter((m) => m.type !== 'info')
    .map((m) => `${m.type}: ${m.message} @${m.lineNum}:${m.linePos}`)
    .join('\n');
  if (pipelineErr) {
    throw new Error(
      `Invalid ShaderModule / pipeline: ${pipelineErr.message}`
      + (shaderMsgs ? `\n${shaderMsgs}` : ''),
    );
  }
  if (shaderMsgs) {
    console.warn('WGSL compilation messages:\n' + shaderMsgs);
  }

  const computeUniformBuffer = device.createBuffer({
    size: COMPUTE_UNIFORM_SIZE,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const presentUniformBuffer = device.createBuffer({
    size: PRESENT_UNIFORM_SIZE,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  // Staging reused every frame — avoid per-frame ArrayBuffer allocs.
  const computeUniformBytes = new ArrayBuffer(COMPUTE_UNIFORM_SIZE);
  const computeUniformF32 = new Float32Array(computeUniformBytes);
  const computeUniformU32 = new Uint32Array(computeUniformBytes);
  const computeUniformI32 = new Int32Array(computeUniformBytes);
  const presentUniformBytes = new ArrayBuffer(PRESENT_UNIFORM_SIZE);
  const presentUniformF32 = new Float32Array(presentUniformBytes);
  const presentUniformU32 = new Uint32Array(presentUniformBytes);

  const envTexture = await loadEnvTexture(device);
  const envView = envTexture.createView();
  const envSampler = device.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'repeat',
    addressModeV: 'clamp-to-edge',
  });

  let orbitBuffer = null;
  let orbitCapacity = 0;
  let blaBuffer = null;
  let blaCapacity = 0;
  let gbuffer = null;
  let gbufferView = null;
  let gbufferW = 0;
  let gbufferH = 0;
  let gbufferReadBuffer = null;
  let gbufferReadCapacity = 0;
  let scoutGbuffer = null;
  let scoutGbufferView = null;
  let winnerBuffer = null;
  let winnerReadBuffer = null;
  let lastWinnerW = 0;
  let lastWinnerH = 0;
  let configuredW = 0;
  let configuredH = 0;
  let computeBindGroup = null;
  let computeBindGroupExt = null;
  let scoutBindGroup = null;
  let scoutBindGroupExt = null;
  let presentBindGroup = null;
  let hasGbuffer = false;
  /** Last uploaded CPU arrays — skip writeBuffer when identical references. */
  let uploadedOrbit = null;
  let uploadedBla = null;
  /** Canvas pixel size (full DPR). */
  let displayW = 0;
  let displayH = 0;

  // Persistent 8-byte winner atomics + MAP_READ staging.
  winnerBuffer = device.createBuffer({
    size: WINNER_BYTES,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  winnerReadBuffer = device.createBuffer({
    size: WINNER_BYTES,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  scoutGbuffer = device.createTexture({
    size: [SCOUT_W, SCOUT_H],
    format: 'rgba32float',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
  });
  scoutGbufferView = scoutGbuffer.createView();

  // Always-valid empty BLA header so binding 3 is never unbound.
  const emptyBla = new Float32Array(new ArrayBuffer(16 + 64 * 4 + 32));
  /** Optional fixed compute size (e.g. fixture export=lognu → 160×120). */
  let forceSize = null;

  function setForceSize(size) {
    forceSize = size && size.width > 0 && size.height > 0
      ? { width: size.width | 0, height: size.height | 0 }
      : null;
  }

  function configureDisplay() {
    const dpr = window.devicePixelRatio || 1;
    const w = forceSize
      ? Math.max(1, forceSize.width)
      : Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = forceSize
      ? Math.max(1, forceSize.height)
      : Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    // Reconfigure only on size change — calling every present frame
    // recreates the swapchain and pollutes GPU memory.
    if (configuredW !== w || configuredH !== h) {
      context.configure({
        device,
        format,
        alphaMode: 'opaque',
      });
      configuredW = w;
      configuredH = h;
    }
    displayW = w;
    displayH = h;
    return { width: w, height: h };
  }

  function configure() {
    const size = configureDisplay();
    ensureGbuffer(size.width, size.height);
    return size;
  }

  function ensureGbuffer(width, height) {
    if (gbuffer && gbufferW === width && gbufferH === height) return;
    if (gbuffer) gbuffer.destroy();
    gbufferW = width;
    gbufferH = height;
    gbuffer = device.createTexture({
      size: [width, height],
      format: 'rgba32float',
      usage:
        GPUTextureUsage.STORAGE_BINDING |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    });
    gbufferView = gbuffer.createView();
    computeBindGroup = null;
    computeBindGroupExt = null;
    presentBindGroup = null;
    hasGbuffer = false;
  }

  function gbufferBytesPerRow(width) {
    return (width * 16 + 255) & ~255;
  }

  function ensureGbufferReadBuffer(byteLength) {
    const bytes = Math.max(16, (byteLength + 15) & ~15);
    if (gbufferReadBuffer && gbufferReadCapacity >= bytes && gbufferReadCapacity <= bytes * 4) {
      return;
    }
    if (gbufferReadBuffer) gbufferReadBuffer.destroy();
    gbufferReadCapacity = bytes;
    gbufferReadBuffer = device.createBuffer({
      size: gbufferReadCapacity,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }

  function ensureOrbitBuffer(byteLength) {
    const bytes = Math.max(16, (byteLength + 15) & ~15);
    // Keep capacity if it fits; shrink only when >4× oversized to reclaim
    // deep-zoom orbit memory without thrashing on small size changes.
    if (orbitBuffer && orbitCapacity >= bytes && orbitCapacity <= bytes * 4) {
      return;
    }
    if (orbitBuffer) orbitBuffer.destroy();
    let cap = bytes;
    if (orbitCapacity > 0 && bytes > orbitCapacity) {
      cap = Math.max(bytes, Math.min(orbitCapacity * 2, bytes * 2));
      cap = (cap + 15) & ~15;
    }
    orbitCapacity = cap;
    orbitBuffer = device.createBuffer({
      size: orbitCapacity,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    uploadedOrbit = null;
    computeBindGroup = null;
    computeBindGroupExt = null;
    scoutBindGroup = null;
    scoutBindGroupExt = null;
  }

  function ensureBlaBuffer(byteLength) {
    const bytes = Math.max(16, (byteLength + 15) & ~15);
    if (blaBuffer && blaCapacity >= bytes && blaCapacity <= bytes * 4) {
      return;
    }
    if (blaBuffer) blaBuffer.destroy();
    let cap = bytes;
    if (blaCapacity > 0 && bytes > blaCapacity) {
      cap = Math.max(bytes, Math.min(blaCapacity * 2, bytes * 2));
      cap = (cap + 15) & ~15;
    }
    blaCapacity = cap;
    blaBuffer = device.createBuffer({
      size: blaCapacity,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    uploadedBla = null;
    computeBindGroup = null;
    computeBindGroupExt = null;
    scoutBindGroup = null;
    scoutBindGroupExt = null;
  }

  function writeComputeUniforms({
    rotor, center, size, imax, orbitLen, squareRadius, width, height, blaEnabled,
    pixelScale, extended, trackWinner,
  }) {
    const f32 = computeUniformF32;
    const u32 = computeUniformU32;
    const i32 = computeUniformI32;
    f32[0] = rotor[0];
    f32[1] = rotor[1];
    f32[2] = center[0];
    f32[3] = center[1];
    f32[4] = size[0];
    f32[5] = size[1];
    u32[6] = imax >>> 0;
    u32[7] = orbitLen >>> 0;
    f32[8] = squareRadius;
    u32[9] = width >>> 0;
    u32[10] = height >>> 0;
    u32[11] = blaEnabled ? 1 : 0;
    const scale = pixelScale != null ? pixelScale : 1;
    if (extended) {
      const { m, e } = frexp64(scale);
      f32[12] = m;
      i32[13] = e;
    } else {
      f32[12] = scale;
      i32[13] = 0;
    }
    u32[14] = trackWinner ? 1 : 0;
    f32[15] = 0;
    device.queue.writeBuffer(computeUniformBuffer, 0, computeUniformBytes);
  }

  function clearWinnerBuffer() {
    const zeros = new Uint32Array([0, 0]);
    device.queue.writeBuffer(winnerBuffer, 0, zeros);
  }

  function writePresentUniforms({ time, colorMode }) {
    presentUniformF32[0] = time;
    presentUniformU32[1] = colorMode ? 1 : 0;
    presentUniformF32[2] = 0;
    presentUniformF32[3] = 0;
    device.queue.writeBuffer(presentUniformBuffer, 0, presentUniformBytes);
  }

  function computeEntries(gView) {
    return [
      { binding: 0, resource: { buffer: computeUniformBuffer } },
      { binding: 1, resource: { buffer: orbitBuffer } },
      { binding: 2, resource: gView },
      { binding: 3, resource: { buffer: blaBuffer } },
      { binding: 4, resource: { buffer: winnerBuffer } },
    ];
  }

  function getComputeBindGroup(extended) {
    const entries = computeEntries(gbufferView);
    if (extended) {
      if (!computeBindGroupExt) {
        computeBindGroupExt = device.createBindGroup({
          layout: computePipelineExt.getBindGroupLayout(0),
          entries,
        });
      }
      return computeBindGroupExt;
    }
    if (!computeBindGroup) {
      computeBindGroup = device.createBindGroup({
        layout: computePipeline.getBindGroupLayout(0),
        entries,
      });
    }
    return computeBindGroup;
  }

  function getScoutBindGroup(extended) {
    const entries = computeEntries(scoutGbufferView);
    if (extended) {
      if (!scoutBindGroupExt) {
        scoutBindGroupExt = device.createBindGroup({
          layout: computePipelineExt.getBindGroupLayout(0),
          entries,
        });
      }
      return scoutBindGroupExt;
    }
    if (!scoutBindGroup) {
      scoutBindGroup = device.createBindGroup({
        layout: computePipeline.getBindGroupLayout(0),
        entries,
      });
    }
    return scoutBindGroup;
  }

  function getPresentBindGroup() {
    if (!presentBindGroup) {
      device.pushErrorScope('validation');
      presentBindGroup = device.createBindGroup({
        layout: presentPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: presentUniformBuffer } },
          { binding: 1, resource: gbufferView },
          { binding: 2, resource: envView },
          { binding: 3, resource: envSampler },
        ],
      });
      device.popErrorScope().then((err) => {
        if (err) console.error('present bind group:', err.message);
      });
    }
    return presentBindGroup;
  }

  /**
   * Heavy pass: perturbation (+BLA) → G-buffer (lognu, N.x, N.y, mask).
   * @param {{
   *   rotor: [number, number],
   *   center: [number, number],
   *   size: [number, number],
   *   imax: number,
   *   squareRadius?: number,
   *   orbit: Float32Array,
   *   blaBuffer?: Float32Array|null,
   *   pixelScale?: number,
   * }} frame
   */
  function recompute(frame) {
    const display = configureDisplay();
    if (display.width < 1 || display.height < 1) return { width: 0, height: 0 };

    const width = display.width;
    const height = display.height;
    ensureGbuffer(width, height);

    const orbit = frame.orbit instanceof Float32Array
      ? frame.orbit
      : new Float32Array(frame.orbit);
    // Each sample is 4 floats: (x_hi, y_hi, x_lo, y_lo) double-single.
    const M = Math.max(1, (orbit.length / 4) | 0);

    ensureOrbitBuffer(orbit.byteLength);
    if (uploadedOrbit !== orbit) {
      device.queue.writeBuffer(orbitBuffer, 0, orbit.buffer, orbit.byteOffset, orbit.byteLength);
      uploadedOrbit = orbit;
    }

    const bla = frame.blaBuffer instanceof Float32Array && frame.blaBuffer.byteLength > 0
      ? frame.blaBuffer
      : emptyBla;
    const blaEnabled = !!(frame.blaBuffer && frame.blaBuffer.byteLength > 0
      && new Uint32Array(frame.blaBuffer.buffer, frame.blaBuffer.byteOffset, 2)[1] > 0);
    ensureBlaBuffer(bla.byteLength);
    if (uploadedBla !== bla) {
      device.queue.writeBuffer(blaBuffer, 0, bla.buffer, bla.byteOffset, bla.byteLength);
      uploadedBla = bla;
    }

    // Scale deltas into ~O(1) f32 range for deep zooms.
    const hx = frame.size[0];
    const hy = frame.size[1];
    const scale = frame.pixelScale != null
      ? frame.pixelScale
      : Math.max(Math.abs(hx), Math.abs(hy), 1e-300);
    const inv = 1 / scale;
    const extended = useExtendedScale(scale);

    const imax = Math.max(1, frame.imax | 0);
    const centerS = [frame.center[0] * inv, frame.center[1] * inv];
    const sizeS = [hx * inv, hy * inv];
    const squareRadius = frame.squareRadius != null ? frame.squareRadius : 65536;
    writeComputeUniforms({
      rotor: frame.rotor,
      center: centerS,
      size: sizeS,
      imax,
      orbitLen: M,
      squareRadius,
      width,
      height,
      blaEnabled,
      pixelScale: scale,
      extended,
      trackWinner: false,
    });

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(extended ? computePipelineExt : computePipeline);
    pass.setBindGroup(0, getComputeBindGroup(extended));
    pass.dispatchWorkgroups(
      Math.ceil(width / WORKGROUP),
      Math.ceil(height / WORKGROUP),
    );
    pass.end();
    device.queue.submit([encoder.finish()]);
    hasGbuffer = true;

    return {
      width,
      height,
      displayW: display.width,
      displayH: display.height,
      imax,
      orbitLen: M,
    };
  }

  /**
   * Low-res scout pass: same perturbation kernel on a tiny grid with winner atomics.
   * Does not replace the display G-buffer.
   * @param {object} frame same shape as recompute()
   * @param {{ width?: number, height?: number }} [opts]
   */
  function scout(frame, opts = {}) {
    const width = Math.max(1, Math.min(256, (opts.width != null ? opts.width : SCOUT_W) | 0));
    const height = Math.max(1, Math.min(256, (opts.height != null ? opts.height : SCOUT_H) | 0));
    if (width !== SCOUT_W || height !== SCOUT_H) {
      // Only the fixed 128×128 scout texture is allocated; callers should use defaults.
      if (width > SCOUT_W || height > SCOUT_H) {
        throw new Error(`scout size ${width}×${height} exceeds ${SCOUT_W}×${SCOUT_H}`);
      }
    }

    const orbit = frame.orbit instanceof Float32Array
      ? frame.orbit
      : new Float32Array(frame.orbit);
    const M = Math.max(1, (orbit.length / 4) | 0);

    ensureOrbitBuffer(orbit.byteLength);
    if (uploadedOrbit !== orbit) {
      device.queue.writeBuffer(orbitBuffer, 0, orbit.buffer, orbit.byteOffset, orbit.byteLength);
      uploadedOrbit = orbit;
    }

    const bla = frame.blaBuffer instanceof Float32Array && frame.blaBuffer.byteLength > 0
      ? frame.blaBuffer
      : emptyBla;
    const blaEnabled = !!(frame.blaBuffer && frame.blaBuffer.byteLength > 0
      && new Uint32Array(frame.blaBuffer.buffer, frame.blaBuffer.byteOffset, 2)[1] > 0);
    ensureBlaBuffer(bla.byteLength);
    if (uploadedBla !== bla) {
      device.queue.writeBuffer(blaBuffer, 0, bla.buffer, bla.byteOffset, bla.byteLength);
      uploadedBla = bla;
    }

    const hx = frame.size[0];
    const hy = frame.size[1];
    const scale = frame.pixelScale != null
      ? frame.pixelScale
      : Math.max(Math.abs(hx), Math.abs(hy), 1e-300);
    const inv = 1 / scale;
    const extended = useExtendedScale(scale);
    const imax = Math.max(1, Math.min(SCOUT_IMAX_CAP, frame.imax | 0));
    const centerS = [frame.center[0] * inv, frame.center[1] * inv];
    const sizeS = [hx * inv, hy * inv];
    const squareRadius = frame.squareRadius != null ? frame.squareRadius : 65536;

    clearWinnerBuffer();
    writeComputeUniforms({
      rotor: frame.rotor,
      center: centerS,
      size: sizeS,
      imax,
      orbitLen: M,
      squareRadius,
      width,
      height,
      blaEnabled,
      pixelScale: scale,
      extended,
      trackWinner: true,
    });

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(extended ? computePipelineExt : computePipeline);
    pass.setBindGroup(0, getScoutBindGroup(extended));
    pass.dispatchWorkgroups(
      Math.ceil(width / WORKGROUP),
      Math.ceil(height / WORKGROUP),
    );
    pass.end();
    device.queue.submit([encoder.finish()]);

    lastWinnerW = width;
    lastWinnerH = height;
    return { width, height, imax, orbitLen: M };
  }

  /**
   * Read back the packed winner { maxIter, pixelIndex } from the last scout.
   * @returns {Promise<{ maxIter: number, pixelIndex: number, width: number, height: number }|null>}
   */
  async function readWinner() {
    if (lost) throw new Error(lostReason || 'GPU device lost');
    if (lastWinnerW < 1 || lastWinnerH < 1) return null;

    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(winnerBuffer, 0, winnerReadBuffer, 0, WINNER_BYTES);
    device.queue.submit([encoder.finish()]);
    try {
      await winnerReadBuffer.mapAsync(GPUMapMode.READ);
    } catch (err) {
      const msg = String(err && err.message ? err.message : err);
      if (/is lost|DeviceLost|device lost/i.test(msg)) {
        lost = true;
        lostReason = msg;
        throw new Error(msg);
      }
      throw err;
    }

    const u32 = new Uint32Array(winnerReadBuffer.getMappedRange());
    const packed = u32[0] >>> 0;
    const maxIter = packed >>> WIN_ITER_SHIFT;
    const pixelIndex = packed & WIN_INDEX_MASK;
    winnerReadBuffer.unmap();
    return {
      maxIter,
      pixelIndex,
      width: lastWinnerW,
      height: lastWinnerH,
    };
  }

  /**
   * Cheap pass: sample G-buffer, animate with lognu+time, optional HDRI.
   * @param {{ time: number, colorMode?: number }} opts
   */
  function present(opts) {
    const { width, height } = configureDisplay();
    if (width < 1 || height < 1 || !hasGbuffer) return { width, height };

    writePresentUniforms({
      time: opts.time || 0,
      colorMode: opts.colorMode | 0,
    });

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: context.getCurrentTexture().createView(),
        clearValue: { r: 0.04, g: 0.04, b: 0.04, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(presentPipeline);
    pass.setBindGroup(0, getPresentBindGroup());
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);

    return { width, height };
  }

  /**
   * CPU readback of G-buffer (lognu, Nx, Ny, mask) for image-based probe search.
   * @returns {Promise<{ width: number, height: number, data: Float32Array }|null>}
   */
  async function readGbuffer() {
    if (lost) throw new Error(lostReason || 'GPU device lost');
    if (!gbuffer || !hasGbuffer || gbufferW < 1 || gbufferH < 1) return null;
    const width = gbufferW;
    const height = gbufferH;
    const bytesPerRow = gbufferBytesPerRow(width);
    const tightlyPacked = width * 16;
    ensureGbufferReadBuffer(bytesPerRow * height);

    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer(
      { texture: gbuffer },
      { buffer: gbufferReadBuffer, bytesPerRow, rowsPerImage: height },
      { width, height },
    );
    device.queue.submit([encoder.finish()]);
    try {
      await gbufferReadBuffer.mapAsync(GPUMapMode.READ);
    } catch (err) {
      const msg = String(err && err.message ? err.message : err);
      if (/is lost|DeviceLost|device lost/i.test(msg)) {
        lost = true;
        lostReason = msg;
        throw new Error(msg);
      }
      throw err;
    }

    const mapped = new Uint8Array(gbufferReadBuffer.getMappedRange());
    const data = new Float32Array(width * height * 4);
    if (bytesPerRow === tightlyPacked) {
      data.set(new Float32Array(mapped.buffer, mapped.byteOffset, data.length));
    } else {
      const src = mapped;
      const dst = new Uint8Array(data.buffer);
      for (let y = 0; y < height; y++) {
        dst.set(
          src.subarray(y * bytesPerRow, y * bytesPerRow + tightlyPacked),
          y * tightlyPacked,
        );
      }
    }
    gbufferReadBuffer.unmap();
    return { width, height, data };
  }

  function destroy() {
    if (orbitBuffer) orbitBuffer.destroy();
    if (blaBuffer) blaBuffer.destroy();
    if (gbuffer) gbuffer.destroy();
    if (gbufferReadBuffer) gbufferReadBuffer.destroy();
    if (scoutGbuffer) scoutGbuffer.destroy();
    if (winnerBuffer) winnerBuffer.destroy();
    if (winnerReadBuffer) winnerReadBuffer.destroy();
    orbitBuffer = null;
    blaBuffer = null;
    gbuffer = null;
    gbufferView = null;
    gbufferReadBuffer = null;
    scoutGbuffer = null;
    scoutGbufferView = null;
    winnerBuffer = null;
    winnerReadBuffer = null;
    computeBindGroup = null;
    computeBindGroupExt = null;
    scoutBindGroup = null;
    scoutBindGroupExt = null;
    presentBindGroup = null;
    uploadedOrbit = null;
    uploadedBla = null;
    orbitCapacity = 0;
    blaCapacity = 0;
    gbufferReadCapacity = 0;
    configuredW = 0;
    configuredH = 0;
    displayW = 0;
    displayH = 0;
    lastWinnerW = 0;
    lastWinnerH = 0;
    hasGbuffer = false;
    computeUniformBuffer.destroy();
    presentUniformBuffer.destroy();
    envTexture.destroy();
    if (typeof device.destroy === 'function') device.destroy();
  }

  configure();
  return {
    device,
    recompute,
    scout,
    present,
    readGbuffer,
    readWinner,
    configure,
    configureDisplay,
    setForceSize,
    destroy,
    get lost() {
      return lost;
    },
    get lostReason() {
      return lostReason;
    },
    limits: device.limits,
  };
}
