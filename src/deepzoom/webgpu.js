/**
 * WebGPU renderer: progressive rgba16float + one/two content-quad present.
 *
 * Textures (padded divisible by 16):
 *   prev_screen — last committed frame (transition underlay quad)
 *   screen — full-res progressive destination
 *   coarse_4x4 / coarse_16x16 (scout also writes coarse_16)
 *
 * G-buffer: (data0, exit, …) with exit in .g. setColoring() rebuilds WGSL
 * (only the active mode from color.wgsl.js) and recreates the texture pool.
 *
 * Progressive 16→4→1: tiled strip submits (computePassAsync) so mobile
 * watchdogs can fence between strips and cancel mid-pass on rapid taps.
 * reusePrev copies every 4th texel from the coarser pass (1/16).
 * skipInterior: 8 coarse perimeter taps fill safe interiors without PT.
 * reuseEscaped: copy exterior from prev_screen when only imax grew.
 *
 * Transition: bottom layer is a fullscreen inverse-mapped quad with clamp-to-edge
 * so zoom-out / pan fills exposed borders from the previous frame. Overlay
 * layers stay forward-mapped content quads. Zoom-in: prev under, new over.
 * Zoom-out: new under, prev over (old view shrinks as inset).
 */
import {
  buildComputeVariant,
  buildPresentShader,
  EXTENDED_SCALE_THRESHOLD,
  WORKGROUP_X,
  WORKGROUP_Y,
} from './shaders.wgsl.js';
import { DEFAULT_COLORING, resolveColoring } from './color.wgsl.js';
import { skipBufferAlgo, SKIP_ALGO_BLA, SKIP_ALGO_BQA } from './perturbation.js';
import {
  buildSkipBuildWgsl,
  SKIP_BUILD_TILE_SHIFT,
  SKIP_BUILD_TILE_SIZE,
  SKIP_BUILD_BLA_NODE_BYTES,
  SKIP_BUILD_BQA_NODE_BYTES,
} from './skipbuild.wgsl.js';
import { realFrom, frexp, deltaDivScale } from './scale.js';
// Rollup replaces __ENABLE_GPU_TIMESTAMPS__ with true locally, false when GPU_TIMERS=0.
// Requesting timestamp-query changes backend scheduling, so deploys leave it off.
const ENABLE_GPU_TIMESTAMPS =
  typeof __ENABLE_GPU_TIMESTAMPS__ !== 'undefined' && __ENABLE_GPU_TIMESTAMPS__;

// dc_center+dc_dx+dc_dy(24)+imax/orbit/flags(12)+sigma_m/exp/canvas_wh/tile_origin_xy/pad(20)=56;
// flags: bit0 reuse_prev | bit1 skip_interior | bit2 reuse_escaped | bits3..5 stride_shift
const COMPUTE_UNIFORM_SIZE = 56;
const FLAG_REUSE_PREV = 1;
const FLAG_SKIP_INTERIOR = 2;
const FLAG_REUSE_ESCAPED = 4;
const STRIDE_SHIFT_BITS = 3;
/** Slots so 4+1 can share one submit without clobbering uniforms mid-encoder. */
const COMPUTE_UNIFORM_SLOTS = 2;
// time/discard/content_scale(16)+map_mat(16)+map_off/pad(16)=48
const PRESENT_UNIFORM_SIZE = 48;
const WINNER_BYTES = 8;
/** Scout iter ceiling: matches 16-bit packed winner. */
const SCOUT_IMAX_CAP = 65535;
const WIN_ITER_SHIFT = 16;
const WIN_INDEX_MASK = 0xffff;
const FALLBACK_GBUFFER_FORMAT = 'rgba16float';
/** Present: static = one content quad; transition = prev under + screen/coarse over. */
export const PRESENT_MODE_STATIC = 1;
export const PRESENT_MODE_TRANSITION = 2;

/** Pad so tex divides by 4 and 16 (progressive / scout grid). */
function padTex(n) {
  return Math.max(16, Math.ceil(Math.max(1, n) / 16) * 16);
}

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

/** Include DOMException.name — messages alone often omit "InvalidState" / "lost". */
export function gpuErrorText(err) {
  if (err == null) return '';
  if (typeof err === 'string') return err;
  const name = err.name ? String(err.name) : '';
  const message = err.message ? String(err.message) : String(err);
  return name && message.indexOf(name) < 0 ? `${name}: ${message}` : message;
}

export function isGpuLostError(err) {
  return /is lost|DeviceLost|device lost|Unable to finish|InvalidState|OperationError/i
    .test(gpuErrorText(err));
}

export function isGpuStorageError(err) {
  if (err && err.name === 'GpuStorageLimitError') return true;
  return /GpuStorageLimitError|maxStorageBufferBindingSize|GPU storage/i
    .test(gpuErrorText(err));
}

function formatGpuBytes(bytes) {
  const n = Math.max(0, Number(bytes) || 0);
  const mib = n / (1024 * 1024);
  return `${mib.toFixed(2)} MiB (${Math.round(n).toLocaleString('en-US')} bytes)`;
}

function gpuStorageLimitError(kind, needBytes, limitBytes, limitName, extra = '') {
  const err = new Error(
    `${kind} needs ${formatGpuBytes(needBytes)}, but this GPU ${limitName} is ${formatGpuBytes(limitBytes)}${extra}`,
  );
  err.name = 'GpuStorageLimitError';
  return err;
}

/**
 * Resolve GPU float tier. `force` is `'f32'|'f32e'` from URL `fgpu=`,
 * or null/omit for auto.
 * @returns {boolean} extended (`f32e`)
 */
function resolveGpuTier(scale, subF64, force = null, hasTinyZ = false) {
  if (force === 'f32') return false;
  if (force === 'f32e') return true;
  return subF64 || hasTinyZ || useExtendedScale(scale);
}

/**
 * Footer suffix for the active GPU float: `''` (f32) or `'e'` (f32e).
 * Uses the same gates as compute pipeline selection.
 */
export function gpuFloatSuffix({
  scale = 1,
  subF64 = false,
  fgpu = null,
  hasTinyZ = false,
} = {}) {
  const force = fgpu || null;
  return resolveGpuTier(scale, subF64, force, hasTinyZ) ? 'e' : '';
}

export async function createRenderer(canvas, opts = {}) {
  if (!navigator.gpu) {
    throw new Error('WebGPU is not available in this browser');
  }
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });
  if (!adapter) {
    throw new Error('No WebGPU adapter');
  }

  // Timestamp queries are screenshot-only (opts.gpuTimestamps) and compiled out
  // of deploy builds. Requesting the feature changes backend scheduling.
  const wantTimestamps = ENABLE_GPU_TIMESTAMPS && !!opts.gpuTimestamps;
  const requiredFeatures = [];
  if (wantTimestamps && adapter.features.has('timestamp-query')) {
    requiredFeatures.push('timestamp-query');
  }
  // Enable `rg16float` STORAGE_BINDING + RENDER_ATTACHMENT for lean 2-channel
  // coloring modes (`smooth`, `stripe`, `distance` → 4 B/px instead of 8 B/px).
  if (adapter.features.has('texture-formats-tier1')) {
    requiredFeatures.push('texture-formats-tier1');
  }
  // Default device caps are 128 MiB storage / 256 MiB buffer. BQA tables are
  // ~32 B × orbit length, so M ≳ 4.19e6 already exceeds 128 MiB and the
  // compute bind fails (black/white canvas). Request the adapter maxima.
  const requiredLimits = {};
  const adapterLimits = adapter.limits || {};
  if (adapterLimits.maxStorageBufferBindingSize > 0) {
    requiredLimits.maxStorageBufferBindingSize = adapterLimits.maxStorageBufferBindingSize;
  }
  if (adapterLimits.maxBufferSize > 0) {
    requiredLimits.maxBufferSize = adapterLimits.maxBufferSize;
  }
  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits,
  });
  const hasTimestamps = wantTimestamps && device.features.has('timestamp-query');
  const hasRg16Storage = device.features.has('texture-formats-tier1');
  let gpuTimestampsEnabled = false;
  let lost = false;
  let lostReason = '';
  device.lost.then((info) => {
    lost = true;
    lostReason = (info && info.message) || 'GPU device lost';
    console.error('WebGPU device lost:', lostReason);
  });
  device.addEventListener('uncapturederror', (e) => {
    // After loss, Metal/Dawn spam validation failures — ignore them.
    if (lost) return;
    const err = e.error;
    console.error('WebGPU error:', err && err.message ? err.message : err);
  });

  // Optional GPU pass timing (ns). Two stamps per compute pass.
  // 32 covers a 160×120 export even when the last step is split into 8-row strips
  // (ceil(120/8) = 15). resolveQuerySet destination offset must be a multiple of 256.
  const TS_MAX_PASSES = 32;
  const TS_STAMPS_PER_PASS = 2;
  const TS_STAMP_BYTES = 8; // u64 ns
  const TS_PASS_PAYLOAD = TS_STAMPS_PER_PASS * TS_STAMP_BYTES; // 16
  const TS_PASS_STRIDE = 256; // WebGPU resolve alignment
  let timestampQuerySet = null;
  let timestampResolveBuffer = null;
  let timestampReadBuffer = null;
  let tsPassCount = 0;
  let tsAccumNs = 0n;
  if (hasTimestamps) {
    timestampQuerySet = device.createQuerySet({
      type: 'timestamp',
      count: TS_MAX_PASSES * TS_STAMPS_PER_PASS,
    });
    timestampResolveBuffer = device.createBuffer({
      size: TS_MAX_PASSES * TS_PASS_STRIDE,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    timestampReadBuffer = device.createBuffer({
      size: TS_MAX_PASSES * TS_PASS_STRIDE,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }

  function resetGpuTiming() {
    tsAccumNs = 0n;
    tsPassCount = 0;
  }

  /** Resolve pending timestamp queries after onSubmittedWorkDone; returns ms (or -1). */
  async function readGpuTimingMs() {
    if (!hasTimestamps || tsPassCount < 1 || !timestampReadBuffer) return -1;
    const n = tsPassCount;
    tsPassCount = 0;
    await mapRead(timestampReadBuffer);
    const bytes = n * TS_PASS_STRIDE;
    const raw = new BigInt64Array(timestampReadBuffer.getMappedRange(0, bytes));
    let sum = 0n;
    const u64PerStride = TS_PASS_STRIDE / TS_STAMP_BYTES;
    for (let i = 0; i < n; i++) {
      const base = i * u64PerStride;
      const a = raw[base];
      const b = raw[base + 1];
      const d = b - a;
      if (d > 0n) sum += d;
    }
    timestampReadBuffer.unmap();
    tsAccumNs += sum;
    return Number(sum) / 1e6;
  }

  function getGpuTimingTotalMs() {
    return Number(tsAccumNs) / 1e6;
  }

  const context = canvas.getContext('webgpu');
  if (!context) {
    throw new Error('Failed to get WebGPU canvas context');
  }

  const format = navigator.gpu.getPreferredCanvasFormat();
  let colorSpace = 'display-p3';
  try {
    context.configure({ device, format, colorSpace, alphaMode: 'opaque' });
  } catch {
    colorSpace = 'srgb';
  }

  function resolveActiveGbufferFormat(color) {
    return hasRg16Storage && color.format === 'rg16float'
      ? 'rg16float'
      : FALLBACK_GBUFFER_FORMAT;
  }

  const initialColor = resolveColoring(opts.coloring || DEFAULT_COLORING);
  let coloringId = initialColor.id;
  let gbufferFormat = resolveActiveGbufferFormat(initialColor);
  let gbufferBytesPerPixel = gbufferFormat === 'rg16float' ? 4 : 8;
  let presentPipeline = null;
  let presentClampPipeline = null;
  const computePipelines = new Map();
  const computePipelinePromises = new Map();

  function computePipeKey(id, extended, scout, blaAlgo, tinyz, orbitDs = true, fmt = gbufferFormat) {
    const m = blaAlgo === 'BQA' ? 'q' : (blaAlgo === 'BLA' ? 'b' : 't');
    const f = fmt === 'rg16float' ? '2' : '4';
    const ds = (extended && tinyz) || orbitDs ? 'd' : 's';
    return `${id}|${f}|${scout ? 's' : 'p'}|${m}|${extended ? 'i' : '0'}|${extended && tinyz ? 'z' : '0'}|${ds}`;
  }

  async function formatCompilationMsgs(mod) {
    try {
      const info = await mod.getCompilationInfo();
      return info.messages
        .filter((m) => m.type !== 'info')
        .map((m) => `${m.type}: ${m.message} @${m.lineNum}:${m.linePos}`)
        .join('\n');
    } catch {
      return '';
    }
  }

  /**
   * Present bind group layout. `withTile` adds the tiling source image
   * (bindings 3/4) for coloring modes that sample `tile_tex`.
   */
  function presentBindGroupLayout(withTile = false) {
    const entries = [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform' },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'unfilterable-float' },
      },
      {
        binding: 2,
        visibility: GPUShaderStage.FRAGMENT,
        sampler: { type: 'non-filtering' },
      },
    ];
    if (withTile) {
      entries.push(
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float' },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
      );
    }
    return device.createBindGroupLayout({ entries });
  }

  async function compilePresentPipeline(id) {
    const pres = buildPresentShader(id);
    device.pushErrorScope('validation');
    const mod = device.createShaderModule({ code: pres.present });
    const layout = device.createPipelineLayout({
      bindGroupLayouts: [presentBindGroupLayout(!!pres.tile)],
    });
    const pipeDesc = (entryPoint) => ({
      layout,
      vertex: { module: mod, entryPoint },
      fragment: {
        module: mod,
        entryPoint: 'fs_present',
        targets: [{ format }],
      },
      primitive: { topology: 'triangle-list' },
    });
    const pipe = await device.createRenderPipelineAsync(pipeDesc('vs_quad'));
    const clampPipe = await device.createRenderPipelineAsync(pipeDesc('vs_fullscreen'));
    const err = await device.popErrorScope();
    if (err) {
      const msgs = await formatCompilationMsgs(mod);
      throw new Error(
        `Invalid present ShaderModule / pipeline: ${err.message}`
        + (msgs ? `\n${msgs}` : ''),
      );
    }
    return { pipe, clampPipe, tile: !!pres.tile };
  }

  async function ensureComputePipeline(extended, scout, blaAlgo, tinyz = false, orbitDs = true) {
    const id = coloringId;
    const fmt = gbufferFormat;
    const useTz = !!(extended && tinyz);
    const useDs = !!(useTz || orbitDs);
    const key = computePipeKey(id, extended, scout, blaAlgo, useTz, useDs, fmt);
    const existing = computePipelines.get(key);
    if (existing) return existing;
    const inflight = computePipelinePromises.get(key);
    if (inflight) return inflight;

    const promise = (async () => {
      device.pushErrorScope('validation');
      const code = buildComputeVariant(id, {
        ext: extended,
        scout,
        algo: blaAlgo,
        tinyz: useTz,
        orbitDs: useDs,
        format: fmt,
      });
      const mod = device.createShaderModule({ code });
      const pipe = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: mod, entryPoint: 'cs_main' },
      });
      const err = await device.popErrorScope();
      if (err) {
        computePipelinePromises.delete(key);
        const msgs = await formatCompilationMsgs(mod);
        throw new Error(
          `Invalid compute ShaderModule / pipeline (${key}): ${err.message}`
          + (msgs ? `\n${msgs}` : ''),
        );
      }
      if (coloringId === id && gbufferFormat === fmt) {
        computePipelines.set(key, pipe);
      }
      return pipe;
    })();
    computePipelinePromises.set(key, promise);
    return promise;
  }

  function getComputePipelineSync(extended, scout, blaAlgo, tinyz = false, orbitDs = true) {
    const id = coloringId;
    const fmt = gbufferFormat;
    const useTz = !!(extended && tinyz);
    const useDs = !!(useTz || orbitDs);
    const key = computePipeKey(id, extended, scout, blaAlgo, useTz, useDs, fmt);
    let pipe = computePipelines.get(key);
    if (pipe) return pipe;
    const code = buildComputeVariant(id, {
      ext: extended,
      scout,
      algo: blaAlgo,
      tinyz: useTz,
      orbitDs: useDs,
      format: fmt,
    });
    const mod = device.createShaderModule({ code });
    pipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: mod, entryPoint: 'cs_main' },
    });
    computePipelines.set(key, pipe);
    computePipelinePromises.set(key, Promise.resolve(pipe));
    return pipe;
  }

  function frameSkipAlgo(frame) {
    if (frame && frame.blaPlan && (frame.blaPlan.algo === 'BLA' || frame.blaPlan.algo === 'BQA')) {
      return frame.blaPlan.algo;
    }
    return skipBufferAlgo(frame && frame.blaBuffer);
  }

  function classifyFramePipeline(frame, opts = {}) {
    const subF64 = !!(frame && frame.sigma && frame.sigma.m);
    const hx = frame && frame.size ? frame.size[0] : 1;
    const hy = frame && frame.size ? frame.size[1] : 1;
    const scale = subF64
      ? 0
      : (frame && frame.pixelScale != null
        ? frame.pixelScale
        : Math.max(Math.abs(hx), Math.abs(hy), 1e-300));
    const force = frame && frame.fgpu ? frame.fgpu : null;
    const orbitTiny = !!(frame && frame.orbit && frame.orbit.hasTinyZ);
    const hasTinyZ = force !== 'f32' && orbitTiny;
    const extended = resolveGpuTier(scale, subF64, force, hasTinyZ);
    const orbitDs = hasTinyZ || (frame && frame.orbit && frame.orbit.orbitDs != null ? !!frame.orbit.orbitDs : true);
    const blaAlgo = frameSkipAlgo(frame);
    const scout = !!(opts && (opts.scout || opts.trackWinner));
    return { extended, scout, blaAlgo, hasTinyZ, orbitDs };
  }

  // ─── GPU BLA/BQA skip-table builder pipelines & scratch buffers ────────────
  const SKIP_BUILD_UNIFORM_STRIDE = 256;
  const SKIP_BUILD_MAX_SLOTS = 32;
  const skipBuildUniformStaging = new ArrayBuffer(SKIP_BUILD_MAX_SLOTS * SKIP_BUILD_UNIFORM_STRIDE);
  const skipBuildUniformU32 = new Uint32Array(skipBuildUniformStaging);
  const skipBuildUniformF32 = new Float32Array(skipBuildUniformStaging);
  const skipBuildUniformI32 = new Int32Array(skipBuildUniformStaging);
  const skipHeaderU32 = new Uint32Array(68);
  const skipZeroU32 = new Uint32Array([0]);

  const skipBuildBindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 64 } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  const skipBuildPipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [skipBuildBindGroupLayout],
  });
  const skipBuildUniformBuffer = device.createBuffer({
    size: SKIP_BUILD_MAX_SLOTS * SKIP_BUILD_UNIFORM_STRIDE,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const skipMaxKeyBuffer = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  let skipRootScratchBuffer = device.createBuffer({
    size: 256,
    usage: GPUBufferUsage.STORAGE,
  });
  let skipRootScratchCapacity = 256;
  let skipBuildBindGroup = null;
  const skipBuildPipelines = new Map();
  const skipBuildPromises = new Map();

  function ensureSkipRootScratch(byteLength) {
    const bytes = Math.max(256, align16(byteLength));
    if (skipRootScratchBuffer && skipRootScratchCapacity >= bytes) return;
    assertStorageFits('Skip table scratch buffer', bytes);
    const cap = pow2Capacity(bytes, 256);
    if (skipRootScratchBuffer) skipRootScratchBuffer.destroy();
    try {
      skipRootScratchBuffer = device.createBuffer({
        size: cap,
        usage: GPUBufferUsage.STORAGE,
      });
    } catch (err) {
      skipRootScratchBuffer = null;
      skipRootScratchCapacity = 0;
      skipBuildBindGroup = null;
      throw gpuStorageLimitError(
        'Skip table scratch buffer',
        bytes,
        storageLimit() || cap,
        storageLimitInfo().name,
        ` (${gpuErrorText(err)})`,
      );
    }
    skipRootScratchCapacity = cap;
    skipBuildBindGroup = null;
  }

  function skipBuildKey(algo, orbitDs) {
    return `${algo}|${orbitDs ? 'd' : 's'}`;
  }

  async function ensureSkipBuildPipelines(algo, orbitDs = true) {
    const key = skipBuildKey(algo, orbitDs);
    const cached = skipBuildPipelines.get(key);
    if (cached) return cached;
    let p = skipBuildPromises.get(key);
    if (!p) {
      p = (async () => {
        const wgsl = buildSkipBuildWgsl(algo, { orbitDs });
        device.pushErrorScope('validation');
        const mod = device.createShaderModule({ code: wgsl });
        const [tilePipe, rootPipe] = await Promise.all([
          device.createComputePipelineAsync({
            layout: skipBuildPipelineLayout,
            compute: { module: mod, entryPoint: 'cs_build_tiles' },
          }),
          device.createComputePipelineAsync({
            layout: skipBuildPipelineLayout,
            compute: { module: mod, entryPoint: 'cs_merge_roots' },
          }),
        ]);
        const err = await device.popErrorScope();
        if (err) {
          const msgs = await formatCompilationMsgs(mod);
          throw new Error(
            `Invalid skip-build ShaderModule / pipeline (${key}): ${err.message}`
            + (msgs ? `\n${msgs}` : ''),
          );
        }
        const pair = { tilePipe, rootPipe };
        skipBuildPipelines.set(key, pair);
        return pair;
      })().catch((err) => {
        skipBuildPromises.delete(key);
        throw err;
      });
      skipBuildPromises.set(key, p);
    }
    return p;
  }

  function getSkipBuildPipelinesSync(algo, orbitDs = true) {
    const key = skipBuildKey(algo, orbitDs);
    const cached = skipBuildPipelines.get(key);
    if (cached) return cached;
    const wgsl = buildSkipBuildWgsl(algo, { orbitDs });
    const mod = device.createShaderModule({ code: wgsl });
    const pair = {
      tilePipe: device.createComputePipeline({
        layout: skipBuildPipelineLayout,
        compute: { module: mod, entryPoint: 'cs_build_tiles' },
      }),
      rootPipe: device.createComputePipeline({
        layout: skipBuildPipelineLayout,
        compute: { module: mod, entryPoint: 'cs_merge_roots' },
      }),
    };
    skipBuildPipelines.set(key, pair);
    skipBuildPromises.set(key, Promise.resolve(pair));
    return pair;
  }

  function buildSkipTableOnGpu(plan, orbitDs) {
    const { algo, M, L, minLevel, levelWidths, offsets, entryCount, eps, cAbsM, cAbsE } = plan;
    const useCAbs = cAbsM > 0 ? 1 : 0;
    const pruneSingle = minLevel >= 1 ? 1 : 0;
    const numBlocks = (M + SKIP_BUILD_TILE_SIZE - 1) >>> SKIP_BUILD_TILE_SHIFT;
    const nodeBytes = algo === 'BQA' ? SKIP_BUILD_BQA_NODE_BYTES : SKIP_BUILD_BLA_NODE_BYTES;
    const rHalf = (numBlocks + 1) >>> 1;
    ensureSkipRootScratch(L > SKIP_BUILD_TILE_SHIFT ? (numBlocks + rHalf) * nodeBytes : 256);

    // 1. Write 272-byte skip-table header directly to blaBuffer
    skipHeaderU32.fill(0);
    skipHeaderU32[0] = L >>> 0;
    skipHeaderU32[1] = M >>> 0;
    skipHeaderU32[2] = minLevel >>> 0;
    skipHeaderU32[3] = entryCount >>> 0;
    for (let lv = 0; lv <= L; lv++) {
      skipHeaderU32[4 + lv] = offsets[lv] >>> 0;
    }
    skipHeaderU32[65] = algo === 'BQA' ? SKIP_ALGO_BQA : SKIP_ALGO_BLA;
    device.queue.writeBuffer(blaBuffer, 0, skipHeaderU32);
    device.queue.writeBuffer(skipMaxKeyBuffer, 0, skipZeroU32);

    // 2. Pack dynamic-offset uniform slots (slot 0 = tiles, slots 1.. = root levels 9..L)
    const wgX = Math.min(numBlocks, 32768);
    const wgY = Math.ceil(numBlocks / wgX);
    const writeSlot = (slot, level, srcW, dstW, srcBase, dstBase, packBase, wgStride) => {
      const o = (slot * SKIP_BUILD_UNIFORM_STRIDE) >>> 2;
      skipBuildUniformU32[o + 0] = M >>> 0;
      skipBuildUniformU32[o + 1] = L >>> 0;
      skipBuildUniformU32[o + 2] = minLevel >>> 0;
      skipBuildUniformU32[o + 3] = entryCount >>> 0;
      skipBuildUniformF32[o + 4] = eps;
      skipBuildUniformF32[o + 5] = cAbsM;
      skipBuildUniformI32[o + 6] = cAbsE | 0;
      skipBuildUniformU32[o + 7] = useCAbs;
      skipBuildUniformU32[o + 8] = level >>> 0;
      skipBuildUniformU32[o + 9] = srcW >>> 0;
      skipBuildUniformU32[o + 10] = dstW >>> 0;
      skipBuildUniformU32[o + 11] = srcBase >>> 0;
      skipBuildUniformU32[o + 12] = dstBase >>> 0;
      skipBuildUniformU32[o + 13] = packBase >>> 0;
      skipBuildUniformU32[o + 14] = pruneSingle;
      skipBuildUniformU32[o + 15] = wgStride >>> 0;
    };

    writeSlot(0, 0, 0, 0, 0, 0, 0, wgX);
    const rootSteps = [];
    let slot = 1;
    if (L > SKIP_BUILD_TILE_SHIFT) {
      let srcW = numBlocks;
      let srcBase = 0;
      let dstBase = numBlocks;
      for (let lv = SKIP_BUILD_TILE_SHIFT + 1; lv <= L; lv++) {
        const dstW = levelWidths[lv];
        writeSlot(slot, lv, srcW, dstW, srcBase, dstBase, offsets[lv] || 0, 0);
        rootSteps.push({ slot, dstW });
        slot += 1;
        const tmp = srcBase;
        srcBase = dstBase;
        dstBase = tmp;
        srcW = dstW;
      }
    }
    device.queue.writeBuffer(
      skipBuildUniformBuffer,
      0,
      skipBuildUniformStaging,
      0,
      slot * SKIP_BUILD_UNIFORM_STRIDE,
    );

    if (!skipBuildBindGroup) {
      skipBuildBindGroup = device.createBindGroup({
        layout: skipBuildBindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: skipBuildUniformBuffer, offset: 0, size: 64 } },
          { binding: 1, resource: { buffer: orbitBuffer } },
          { binding: 2, resource: { buffer: blaBuffer } },
          { binding: 3, resource: { buffer: skipRootScratchBuffer } },
          { binding: 4, resource: { buffer: skipMaxKeyBuffer } },
        ],
      });
    }

    const { tilePipe, rootPipe } = getSkipBuildPipelinesSync(algo, orbitDs);
    const enc = device.createCommandEncoder();
    let passDesc;
    let tsSlot = -1;
    if (
      gpuTimestampsEnabled
      && hasTimestamps
      && timestampQuerySet
      && tsPassCount < TS_MAX_PASSES
    ) {
      tsSlot = tsPassCount;
      tsPassCount += 1;
      passDesc = {
        timestampWrites: {
          querySet: timestampQuerySet,
          beginningOfPassWriteIndex: tsSlot * TS_STAMPS_PER_PASS,
          endOfPassWriteIndex: tsSlot * TS_STAMPS_PER_PASS + 1,
        },
      };
    }
    const pass = passDesc ? enc.beginComputePass(passDesc) : enc.beginComputePass();
    pass.setPipeline(tilePipe);
    pass.setBindGroup(0, skipBuildBindGroup, [0]);
    pass.dispatchWorkgroups(wgX, wgY, 1);
    if (rootSteps.length > 0) {
      pass.setPipeline(rootPipe);
      for (let i = 0; i < rootSteps.length; i++) {
        const st = rootSteps[i];
        pass.setBindGroup(0, skipBuildBindGroup, [st.slot * SKIP_BUILD_UNIFORM_STRIDE]);
        pass.dispatchWorkgroups(Math.ceil(st.dstW / 64), 1, 1);
      }
    }
    pass.end();

    enc.copyBufferToBuffer(skipMaxKeyBuffer, 0, blaBuffer, 67 * 4, 4);
    if (tsSlot >= 0) {
      const byteOff = tsSlot * TS_PASS_STRIDE;
      enc.resolveQuerySet(
        timestampQuerySet,
        tsSlot * TS_STAMPS_PER_PASS,
        TS_STAMPS_PER_PASS,
        timestampResolveBuffer,
        byteOff,
      );
      enc.copyBufferToBuffer(
        timestampResolveBuffer,
        byteOff,
        timestampReadBuffer,
        byteOff,
        TS_PASS_PAYLOAD,
      );
    }
    device.queue.submit([enc.finish()]);
  }

  /** Pre-compile the exact single compute pipeline needed for a pass (keeps compile out of gpuMs). */
  async function ensurePipelineForFrame(frame, opts = {}) {
    const c = classifyFramePipeline(frame, opts);
    const tasks = [ensureComputePipeline(c.extended, c.scout, c.blaAlgo, c.hasTinyZ, c.orbitDs)];
    if (frame && frame.blaPlan && (c.blaAlgo === 'BLA' || c.blaAlgo === 'BQA')) {
      tasks.push(ensureSkipBuildPipelines(c.blaAlgo, c.orbitDs));
    }
    await Promise.all(tasks);
  }

  async function ensureTinyZ(frame) {
    await ensurePipelineForFrame(frame, { scout: true, trackWinner: true });
  }

  function pipelineForPass(extended, scout, blaAlgo, tinyz = false, orbitDs = true) {
    return getComputePipelineSync(extended, scout, blaAlgo, tinyz, orbitDs);
  }

  // Tiling source image: mipmapped, trilinear + anisotropic, mirrored in both axes.
  // The Bottcher angle/potential coordinates map exactly one image across the
  // band (u ∈ [-0.5, 0.5], v ∈ [0, 1]), so `repeat` would blend the opposite
  // edges together at the seams. `mirror-repeat` reflects anything that spills
  // past [0, 1] back into the image (mirror-clamp-to-edge), so the atan2 branch
  // cut and the escape shell reflect instead of smearing the edge texel.
  const tileSampler = device.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    addressModeU: 'mirror-repeat',
    addressModeV: 'mirror-repeat',
    maxAnisotropy: 4,
  });
  let mipGenPipeline = null;
  let mipGenSampler = null;
  function getMipGenPipeline() {
    if (mipGenPipeline) return mipGenPipeline;
    mipGenSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    const mod = device.createShaderModule({
      code: /* wgsl */ `
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;
struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};
@vertex fn vs_mip(@builtin(vertex_index) vi: u32) -> VSOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var uv = array<vec2f, 3>(vec2f(0.0, 1.0), vec2f(2.0, 1.0), vec2f(0.0, -1.0));
  var out: VSOut;
  out.pos = vec4f(p[vi], 0.0, 1.0);
  out.uv = uv[vi];
  return out;
}
@fragment fn fs_mip(in: VSOut) -> @location(0) vec4f {
  return textureSample(src_tex, src_samp, in.uv);
}
`,
    });
    mipGenPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: mod, entryPoint: 'vs_mip' },
      fragment: {
        module: mod,
        entryPoint: 'fs_mip',
        targets: [{ format: 'rgba8unorm' }],
      },
      primitive: { topology: 'triangle-list' },
    });
    return mipGenPipeline;
  }
  /** 1×1 white placeholder until the first tile image arrives. */
  let tileTexture = device.createTexture({
    size: [1, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture: tileTexture },
    new Uint8Array([255, 255, 255, 255]),
    { bytesPerRow: 4 },
    [1, 1],
  );
  let tileTextureView = tileTexture.createView();
  /** True when the active present pipeline declares the tile bindings (3/4). */
  let presentHasTile = false;

  {
    const present = await compilePresentPipeline(coloringId);
    presentPipeline = present.pipe;
    presentClampPipeline = present.clampPipe;
    presentHasTile = present.tile;
  }

  const computeUniformBuffers = Array.from({ length: COMPUTE_UNIFORM_SLOTS }, () =>
    device.createBuffer({
      size: COMPUTE_UNIFORM_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }));
  // Three present UBO slots so multi-layer transition (prevScreen + prevCoarse + current)
  // can draw up to three quads in one pass without clobbering uniforms mid-encoder.
  const PRESENT_UNIFORM_SLOTS = 3;
  const presentUniformBuffers = Array.from({ length: PRESENT_UNIFORM_SLOTS }, () =>
    device.createBuffer({
      size: PRESENT_UNIFORM_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }));

  const computeUniformBytes = new ArrayBuffer(COMPUTE_UNIFORM_SIZE);
  const computeUniformF32 = new Float32Array(computeUniformBytes);
  const computeUniformU32 = new Uint32Array(computeUniformBytes);
  const computeUniformI32 = new Int32Array(computeUniformBytes);
  const presentUniformBytes = new ArrayBuffer(PRESENT_UNIFORM_SIZE);
  const presentUniformF32 = new Float32Array(presentUniformBytes);
  const presentUniformU32 = new Uint32Array(presentUniformBytes);

  const nearestSampler = device.createSampler({
    magFilter: 'nearest',
    minFilter: 'nearest',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  });

  let orbitBuffer = null;
  let orbitCapacity = 0;
  let blaBuffer = null;
  let blaCapacity = 0;

  let canvasW = 0;
  let canvasH = 0;
  let texW = 0;
  let texH = 0;

  let prevScreen = null;
  let prevScreenView = null;
  /** @type {GPUTexture[]} prevCoarse_4x4, prevCoarse_16x16 (updated coarse snapshot on interrupt) */
  let prevCoarse = [null, null];
  /** @type {GPUTextureView[]} */
  let prevCoarseSampleViews = [null, null];
  let screen = null;
  let screenStoreView = null;
  let screenSampleView = null;
  /** @type {GPUTexture[]} coarse_4x4, coarse_16x16 */
  let coarse = [null, null];
  /** @type {GPUTextureView[]} */
  let coarseStoreViews = [null, null];
  /** @type {GPUTextureView[]} */
  let coarseSampleViews = [null, null];
  let dummyPrev = null;
  let dummyPrevView = null;

  let gbufferReadBuffer = null;
  let gbufferReadCapacity = 0;
  let winnerBuffer = null;
  let winnerReadBuffer = null;
  let lastWinnerW = 0;
  let lastWinnerH = 0;
  let configuredW = 0;
  let configuredH = 0;

  let hasScreen = false;
  let hasPrevScreen = false;
  let hasPrevCoarse = false;
  let prevCoarseStride = 0;
  let bestPassStride = 0;
  let writingStride = 0;
  /** Cached CSS box size — avoids forced layout reflows in rAF present(). */
  let cachedCssW = 0;
  let cachedCssH = 0;
  let layoutDirty = true;
  let canvasResizeObserver = null;
  if (typeof ResizeObserver === 'function' && canvas) {
    canvasResizeObserver = new ResizeObserver((entries) => {
      const entry = entries && entries[0];
      if (entry && entry.contentRect) {
        cachedCssW = entry.contentRect.width;
        cachedCssH = entry.contentRect.height;
        layoutDirty = false;
      } else {
        layoutDirty = true;
      }
    });
    canvasResizeObserver.observe(canvas);
  }
  function markLayoutDirty() {
    layoutDirty = true;
  }
  /** Content size baked into the texture pool (may differ from canvas while frozen). */
  let poolContentW = 0;
  let poolContentH = 0;
  /** During window resize: keep pool; only swapchain size tracks the window. */
  let poolFrozen = false;

  let uploadedOrbit = null;
  let uploadedBla = null;

  /**
   * Cache compute bind groups by update frequency (matches WGSL @group):
   *   0 — uniforms + gbuffer (per dispatch / pass)
   *   1 — prev/last (+ winner scout) (per progressive stage)
   *   2 — orbit + BLA (per reference realloc)
   */
  const computeBgCache0 = new Map();
  const computeBgCache1 = new Map();
  const computeBgCache2 = new Map();
  const presentBindGroupCache = new Map();
  const viewIds = new WeakMap();
  let nextViewId = 1;
  /** Fold screen clear into the next compute encoder (no extra submit). */
  let pendingScreenClear = false;

  function viewCacheId(view) {
    if (!view) return '0';
    let id = viewIds.get(view);
    if (id == null) {
      id = nextViewId++;
      viewIds.set(view, id);
    }
    return String(id);
  }

  function clearBindGroupCaches() {
    computeBgCache0.clear();
    computeBgCache1.clear();
    computeBgCache2.clear();
    presentBindGroupCache.clear();
    skipBuildBindGroup = null;
  }

  /**
   * Switch coloring: recompile WGSL (only that mode), recreate gbuffer pool.
   * @param {string} id
   * @returns {Promise<{ id: string, format: string, changed: boolean }>}
   */
  async function setColoring(id) {
    if (lost) throw new Error(lostReason || 'GPU device lost');
    const next = resolveColoring(id);
    const nextFormat = resolveActiveGbufferFormat(next);
    if (next.id === coloringId && nextFormat === gbufferFormat) {
      return { id: coloringId, format: gbufferFormat, changed: false };
    }
    {
      const present = await compilePresentPipeline(next.id);
      presentPipeline = present.pipe;
      presentClampPipeline = present.clampPipe;
      presentHasTile = present.tile;
    }
    coloringId = next.id;
    gbufferFormat = nextFormat;
    gbufferBytesPerPixel = gbufferFormat === 'rg16float' ? 4 : 8;
    computePipelines.clear();
    computePipelinePromises.clear();
    clearBindGroupCaches();
    const keepW = canvasW || configuredW;
    const keepH = canvasH || configuredH;
    destroyPool();
    poolFrozen = false;
    if (keepW > 0 && keepH > 0) {
      ensureTexturePool(keepW, keepH);
      configure();
    }
    return { id: coloringId, format: gbufferFormat, changed: true };
  }

  /**
   * Replace the tiling source image (used by the `tiling` coloring).
   * Uploads mip 0 via copyExternalImageToTexture, then generates the full mip
   * chain via GPU bilinear downsampling passes so minified tiles stay crisp.
   * @param {ImageBitmap|HTMLImageElement|HTMLCanvasElement|OffscreenCanvas|ImageData} source
   * @returns {boolean} true when the image was uploaded
   */
  function setTileImage(source) {
    if (lost || !source) return false;
    const w = Math.max(1, source.width | 0);
    const h = Math.max(1, source.height | 0);
    const levels = Math.floor(Math.log2(Math.max(w, h))) + 1;
    const next = device.createTexture({
      size: [w, h],
      format: 'rgba8unorm',
      mipLevelCount: levels,
      usage: GPUTextureUsage.TEXTURE_BINDING
        | GPUTextureUsage.COPY_DST
        | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    try {
      // copyExternalImageToTexture writes mip level 0 only; mip 1..N must be
      // generated explicitly or minified tiles sample uninitialized black texels.
      device.queue.copyExternalImageToTexture(
        { source },
        { texture: next, mipLevel: 0 },
        [w, h],
      );
      if (levels > 1) {
        const pipe = getMipGenPipeline();
        const layout = pipe.getBindGroupLayout(0);
        const enc = device.createCommandEncoder();
        for (let mip = 1; mip < levels; mip++) {
          const bg = device.createBindGroup({
            layout,
            entries: [
              {
                binding: 0,
                resource: next.createView({ baseMipLevel: mip - 1, mipLevelCount: 1 }),
              },
              { binding: 1, resource: mipGenSampler },
            ],
          });
          const pass = enc.beginRenderPass({
            colorAttachments: [{
              view: next.createView({ baseMipLevel: mip, mipLevelCount: 1 }),
              loadOp: 'clear',
              storeOp: 'store',
            }],
          });
          pass.setPipeline(pipe);
          pass.setBindGroup(0, bg);
          pass.draw(3);
          pass.end();
        }
        device.queue.submit([enc.finish()]);
      }
    } catch (err) {
      next.destroy();
      throw err;
    }
    const nextView = next.createView();
    if (tileTexture) tileTexture.destroy();
    tileTexture = next;
    tileTextureView = nextView;
    clearBindGroupCaches();
    return true;
  }

  winnerBuffer = device.createBuffer({
    size: WINNER_BYTES,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  winnerReadBuffer = device.createBuffer({
    size: WINNER_BYTES,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });

  dummyPrev = device.createTexture({
    size: [1, 1],
    format: FALLBACK_GBUFFER_FORMAT,
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  dummyPrevView = dummyPrev.createView();
  device.queue.writeTexture(
    { texture: dummyPrev },
    new Uint16Array(4),
    { bytesPerRow: 8 },
    [1, 1],
  );

  const emptyBla = new Float32Array(new ArrayBuffer(16 + 64 * 4 + 32));
  let forceSize = null;

  function setForceSize(size) {
    forceSize = size && size.width > 0 && size.height > 0
      ? { width: size.width | 0, height: size.height | 0 }
      : null;
    layoutDirty = true;
  }

  function destroyPool() {
    clearBindGroupCaches();
    pendingScreenClear = false;
    if (prevScreen) prevScreen.destroy();
    for (const t of prevCoarse) {
      if (t) t.destroy();
    }
    if (screen) screen.destroy();
    for (const t of coarse) {
      if (t) t.destroy();
    }
    prevScreen = null;
    prevScreenView = null;
    prevCoarse = [null, null];
    prevCoarseSampleViews = [null, null];
    screen = null;
    screenStoreView = null;
    screenSampleView = null;
    coarse = [null, null];
    coarseStoreViews = [null, null];
    coarseSampleViews = [null, null];
    hasScreen = false;
    hasPrevScreen = false;
    hasPrevCoarse = false;
    prevCoarseStride = 0;
    bestPassStride = 0;
    writingStride = 0;
    poolContentW = 0;
    poolContentH = 0;
  }

  /** coarse index for stride 4/16; stride 1 uses screen. */
  function coarseIndexForStride(stride) {
    if (stride === 4) return 0;
    if (stride === 16) return 1;
    return -1;
  }

  function createComputeTexture(w, h, extraUsage = 0) {
    return device.createTexture({
      size: [w, h],
      format: gbufferFormat,
      mipLevelCount: 1,
      usage:
        GPUTextureUsage.STORAGE_BINDING |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.COPY_DST |
        extraUsage,
    });
  }

  function ensureTexturePool(width, height) {
    if (poolFrozen) return;
    const tw = padTex(width);
    const th = padTex(height);
    if (
      screen
      && texW === tw
      && texH === th
      && poolContentW === width
      && poolContentH === height
    ) {
      canvasW = width;
      canvasH = height;
      return;
    }
    destroyPool();
    canvasW = width;
    canvasH = height;
    poolContentW = width;
    poolContentH = height;
    texW = tw;
    texH = th;

    prevScreen = device.createTexture({
      size: [texW, texH],
      format: gbufferFormat,
      mipLevelCount: 1,
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.COPY_SRC,
    });
    prevScreenView = prevScreen.createView();

    screen = createComputeTexture(texW, texH, GPUTextureUsage.RENDER_ATTACHMENT);
    screenStoreView = screen.createView({
      format: gbufferFormat,
      dimension: '2d',
      baseMipLevel: 0,
      mipLevelCount: 1,
    });
    screenSampleView = screen.createView();

    // coarse[0]=4×4, coarse[1]=16×16 (also scout destination)
    const sizes = [
      [texW / 4, texH / 4],
      [texW / 16, texH / 16],
    ];
    const sw = sizes[1][0];
    const sh = sizes[1][1];
    if (sw * sh > WIN_INDEX_MASK + 1) {
      throw new Error(`coarse_16 ${sw}×${sh} exceeds winner index capacity`);
    }
    for (let i = 0; i < 2; i++) {
      coarse[i] = createComputeTexture(sizes[i][0], sizes[i][1]);
      coarseStoreViews[i] = coarse[i].createView({
        format: gbufferFormat,
        dimension: '2d',
        baseMipLevel: 0,
        mipLevelCount: 1,
      });
      coarseSampleViews[i] = coarse[i].createView();
      prevCoarse[i] = device.createTexture({
        size: [sizes[i][0], sizes[i][1]],
        format: gbufferFormat,
        mipLevelCount: 1,
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_DST |
          GPUTextureUsage.COPY_SRC,
      });
      prevCoarseSampleViews[i] = prevCoarse[i].createView();
    }
  }

  function configureDisplay(forceReadLayout = false) {
    const dpr = window.devicePixelRatio || 1;
    let w;
    let h;
    if (forceSize) {
      w = Math.max(1, forceSize.width);
      h = Math.max(1, forceSize.height);
    } else {
      if (forceReadLayout || layoutDirty || cachedCssW <= 0 || cachedCssH <= 0) {
        cachedCssW = canvas.clientWidth;
        cachedCssH = canvas.clientHeight;
        layoutDirty = false;
      }
      w = Math.max(1, Math.floor(cachedCssW * dpr));
      h = Math.max(1, Math.floor(cachedCssH * dpr));
    }
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    if (configuredW !== w || configuredH !== h) {
      context.configure({
        device,
        format,
        colorSpace,
        alphaMode: 'opaque',
      });
      configuredW = w;
      configuredH = h;
    }
    if (poolFrozen) {
      // Swapchain follows the window; pool (and baked content) stay put.
      canvasW = w;
      canvasH = h;
    } else {
      ensureTexturePool(w, h);
    }
    return { width: w, height: h, texW, texH };
  }

  function freezeTexturePool() {
    poolFrozen = true;
    layoutDirty = true;
  }

  function unfreezeTexturePool() {
    poolFrozen = false;
    layoutDirty = true;
  }

  function configure() {
    return configureDisplay(true);
  }

  function getTextureSizes() {
    return {
      canvasW,
      canvasH,
      texW,
      texH,
      scoutW: Math.max(1, texW / 16),
      scoutH: Math.max(1, texH / 16),
    };
  }

  function align16(bytes) {
    return Math.ceil(Math.max(0, Number(bytes) || 0) / 16) * 16;
  }

  function align256(bytes) {
    return Math.ceil(Math.max(0, Number(bytes) || 0) / 256) * 256;
  }

  function gbufferBytesPerRow(width) {
    return align256(width * gbufferBytesPerPixel);
  }

  function f16ToF32(h) {
    const sign = h & 0x8000 ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x3ff;
    if (exp === 0) return sign * frac * 5.960464477539063e-8;
    if (exp === 31) return frac ? NaN : sign * Infinity;
    return sign * (1024 + frac) * Math.pow(2, exp - 25);
  }

  function ensureGbufferReadBuffer(byteLength) {
    const bytes = Math.max(16, align16(byteLength));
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

  function nextPow2(n) {
    let v = Math.max(1, n >>> 0);
    if ((v & (v - 1)) === 0) return v;
    v -= 1;
    v |= v >>> 1;
    v |= v >>> 2;
    v |= v >>> 4;
    v |= v >>> 8;
    v |= v >>> 16;
    return (v + 1) >>> 0;
  }

  function storageLimitInfo() {
    const limits = device.limits || {};
    const storage = limits.maxStorageBufferBindingSize || 0;
    const buffer = limits.maxBufferSize || 0;
    if (storage > 0 && buffer > 0 && buffer < storage) {
      return { limit: buffer, name: 'maxBufferSize' };
    }
    if (storage > 0) return { limit: storage, name: 'maxStorageBufferBindingSize' };
    if (buffer > 0) return { limit: buffer, name: 'maxBufferSize' };
    return { limit: 0, name: 'maxStorageBufferBindingSize' };
  }

  function storageLimit() {
    return storageLimitInfo().limit;
  }

  function assertStorageFits(kind, bytes, extra = '') {
    const { limit, name } = storageLimitInfo();
    if (limit > 0 && bytes > limit) {
      throw gpuStorageLimitError(kind, bytes, limit, name, extra);
    }
  }

  const POW2_STEP_CAP = 16 * 1024 * 1024;
  const LARGE_BUF_GRANULARITY = 1024 * 1024;

  function pow2Capacity(bytes, unit) {
    const need = Math.max(unit, Math.ceil(Math.max(0, Number(bytes) || 0) / unit) * unit);
    let cap;
    if (need > POW2_STEP_CAP) {
      // Avoid 2x doubling on large buffers (e.g. 70 MiB -> 128 MiB); round to 1 MiB steps.
      cap = Math.ceil(need / LARGE_BUF_GRANULARITY) * LARGE_BUF_GRANULARITY;
    } else {
      const count = Math.max(1, Math.ceil(need / unit));
      cap = nextPow2(count) * unit;
    }
    const limit = storageLimit();
    if (limit > 0 && cap > limit) {
      cap = Math.min(limit, align16(need));
    }
    return Math.max(need, cap);
  }

  function ensureOrbitBuffer(byteLength, extra = '') {
    const bytes = Math.max(16, align16(byteLength));
    if (orbitBuffer && orbitCapacity >= bytes) return;
    assertStorageFits('Reference orbit buffer', bytes, extra);
    const cap = pow2Capacity(bytes, 16);
    if (orbitBuffer) orbitBuffer.destroy();
    clearBindGroupCaches();
    try {
      orbitBuffer = device.createBuffer({
        size: cap,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    } catch (err) {
      orbitBuffer = null;
      orbitCapacity = 0;
      uploadedOrbit = null;
      throw gpuStorageLimitError(
        'Reference orbit buffer',
        bytes,
        storageLimit() || cap,
        storageLimitInfo().name,
        extra || ` (${gpuErrorText(err)})`,
      );
    }
    orbitCapacity = cap;
    uploadedOrbit = null;
  }

  function ensureBlaBuffer(byteLength, kind = 'Skip table buffer', extra = '') {
    const bytes = Math.max(16, align16(byteLength));
    if (blaBuffer && blaCapacity >= bytes) return;
    assertStorageFits(kind, bytes, extra);
    const cap = pow2Capacity(bytes, 16);
    if (blaBuffer) blaBuffer.destroy();
    clearBindGroupCaches();
    try {
      blaBuffer = device.createBuffer({
        size: cap,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    } catch (err) {
      blaBuffer = null;
      blaCapacity = 0;
      uploadedBla = null;
      throw gpuStorageLimitError(
        kind,
        bytes,
        storageLimit() || cap,
        storageLimitInfo().name,
        extra || ` (${gpuErrorText(err)})`,
      );
    }
    blaCapacity = cap;
    uploadedBla = null;
  }

  function shrinkBuffers() {
    clearBindGroupCaches();
    if (orbitBuffer) {
      orbitBuffer.destroy();
      orbitBuffer = null;
      orbitCapacity = 0;
      uploadedOrbit = null;
    }
    if (blaBuffer) {
      blaBuffer.destroy();
      blaBuffer = null;
      blaCapacity = 0;
      uploadedBla = null;
    }
    if (skipRootScratchBuffer && skipRootScratchCapacity > 65536) {
      skipRootScratchBuffer.destroy();
      skipRootScratchBuffer = device.createBuffer({
        size: 256,
        usage: GPUBufferUsage.STORAGE,
      });
      skipRootScratchCapacity = 256;
      skipBuildBindGroup = null;
    }
  }

  function uploadFrame(frame) {
    // packOrbitArray always returns Float32Array — no defensive copy.
    const orbit = frame.orbit;
    if (!(orbit instanceof Float32Array)) {
      throw new Error('frame.orbit must be Float32Array');
    }
    const orbitDs = orbit.orbitDs !== false;
    const orbitStride = orbitDs ? 4 : 2;
    const orbitLen = Math.max(1, (orbit.length / orbitStride) | 0);
    const orbitExtra = ` for ${orbitLen.toLocaleString('en-US')} orbit steps`;

    ensureOrbitBuffer(orbit.byteLength, orbitExtra);
    const wroteOrbit = uploadedOrbit !== orbit;
    if (wroteOrbit) {
      device.queue.writeBuffer(orbitBuffer, 0, orbit.buffer, orbit.byteOffset, orbit.byteLength);
      uploadedOrbit = orbit;
    }

    const force = frame.fgpu || null;
    const hasTinyZ = force !== 'f32' && !!orbit.hasTinyZ;
    const effectiveOrbitDs = hasTinyZ || orbitDs;

    let blaAlgo = 'PT';
    if (frame.blaPlan && (frame.blaPlan.algo === 'BLA' || frame.blaPlan.algo === 'BQA')) {
      const plan = frame.blaPlan;
      blaAlgo = plan.algo;
      const tableKind = blaAlgo === 'BLA' ? 'BLA table' : 'BQA table';
      ensureBlaBuffer(plan.totalBytes, tableKind, orbitExtra);
      if (uploadedBla !== plan || wroteOrbit) {
        buildSkipTableOnGpu(plan, effectiveOrbitDs);
        uploadedBla = plan;
      }
    } else {
      blaAlgo = skipBufferAlgo(frame.blaBuffer);
      if (blaAlgo !== 'PT') {
        const bla = frame.blaBuffer;
        const tableKind = blaAlgo === 'BLA' ? 'BLA table' : 'BQA table';
        ensureBlaBuffer(bla.byteLength, tableKind, orbitExtra);
        if (uploadedBla !== bla) {
          device.queue.writeBuffer(blaBuffer, 0, bla.buffer, bla.byteOffset, bla.byteLength);
          uploadedBla = bla;
        }
      }
    }

    const hx = frame.size[0];
    const hy = frame.size[1];
    const subF64 = !!(frame.sigma && frame.sigma.m);
    const scale = subF64
      ? 0
      : (frame.pixelScale != null
        ? frame.pixelScale
        : Math.max(Math.abs(hx), Math.abs(hy), 1e-300));
    const inv = subF64 ? 1 : 1 / scale;
    const extended = resolveGpuTier(scale, subF64, force, hasTinyZ);
    return {
      orbitLen,
      orbitDs: effectiveOrbitDs,
      scale,
      sigma: subF64 ? frame.sigma : null,
      extended,
      blaAlgo,
      hasTinyZ,
      center: [frame.center[0] * inv, frame.center[1] * inv],
      size: [hx * inv, hy * inv],
    };
  }

  async function mapRead(buffer) {
    try {
      await buffer.mapAsync(GPUMapMode.READ);
    } catch (err) {
      const msg = gpuErrorText(err);
      if (isGpuLostError(err)) {
        lost = true;
        lostReason = msg;
        throw new Error(msg);
      }
      throw err;
    }
  }

  function writeComputeUniforms(slot, {
    rotor, center, size, imax, orbitLen,
    pixelScale, sigma, stride, canvasWidth, canvasHeight, reusePrev,
    skipInterior, reuseEscaped, originX = 0, originY = 0,
  }) {
    const f32 = computeUniformF32;
    const u32 = computeUniformU32;
    const i32 = computeUniformI32;
    const cw = Math.max(1, canvasWidth | 0);
    const ch = Math.max(1, canvasHeight | 0);
    const s = Math.max(1, stride | 0);
    const strideShift = (Math.clz32(s) ^ 31) & 7;
    const rx = rotor[0];
    const ry = rotor[1];
    // Fold σ.m into dc_center / dc_dx / dc_dy in f64 so σ = 2^sigma_exp on GPU.
    const scale = pixelScale != null ? pixelScale : 1;
    let sigM = 1;
    let sigE = 0;
    if (sigma && sigma.m) {
      sigM = sigma.m;
      sigE = sigma.e | 0;
    } else {
      const f = frexp64(scale);
      if (f.m !== 0) {
        sigM = f.m;
        sigE = f.e | 0;
      }
    }
    // dc per screen pixel (stride-scaled in the shader by the integer texel index).
    const dx = (2 / cw) * size[0] * sigM;
    const dy = (2 / ch) * size[1] * sigM;
    f32[0] = center[0] * sigM;
    f32[1] = center[1] * sigM;
    f32[2] = dx * ry;
    f32[3] = dx * rx;
    f32[4] = dy * rx;
    f32[5] = -dy * ry;
    u32[6] = imax >>> 0;
    u32[7] = orbitLen >>> 0;
    u32[8] = (reusePrev ? FLAG_REUSE_PREV : 0)
      | (skipInterior ? FLAG_SKIP_INTERIOR : 0)
      | (reuseEscaped ? FLAG_REUSE_ESCAPED : 0)
      | (strideShift << STRIDE_SHIFT_BITS);
    f32[9] = 1.0;
    i32[10] = sigE;
    // Clip ±1 must span the canvas, not the padded texture (keeps center aligned).
    u32[11] = (cw & 0xffff) | ((ch & 0xffff) << 16);
    u32[12] = (originX & 0xffff) | ((originY & 0xffff) << 16);
    u32[13] = 0;
    const ubo = computeUniformBuffers[slot] || computeUniformBuffers[0];
    device.queue.writeBuffer(ubo, 0, computeUniformBytes);
  }

  function clearWinnerBuffer() {
    device.queue.writeBuffer(winnerBuffer, 0, new Uint32Array([0, 0]));
  }

  /** Extract normalized positive scale { m ∈ [0.5, 1), e } without f64 underflow. */
  function aimScaleME(a) {
    if (a && a.hxM > 0 && Number.isFinite(a.hxExp2)) {
      return { m: a.hxM, e: a.hxExp2 };
    }
    if (a && a.hxBd != null) {
      const f = frexp(a.hxBd);
      if (f.m !== 0) return { m: Math.abs(f.m), e: f.e };
    }
    const hx = a && a.hx != null && Number.isFinite(a.hx) && a.hx !== 0 ? Math.abs(a.hx) : 1;
    const f = frexp64(hx);
    return f.m !== 0 ? { m: Math.abs(f.m), e: f.e } : { m: 0.5, e: 1 };
  }

  /** Exact |a.hx| / |b.hx| without f64 underflow at deep scales (e.g. 1e-1000). */
  function scaleRatio(a, b) {
    if (a === b) return 1;
    const sa = aimScaleME(a);
    const sb = aimScaleME(b);
    const de = sa.e - sb.e;
    if (de > 1020) return Infinity;
    if (de < -1070) return 0;
    return (sa.m / sb.m) * Math.pow(2, de);
  }

  function aimAspectOf(a, fallback) {
    if (a && a.aspect > 0 && Number.isFinite(a.aspect)) return a.aspect;
    if (a && a.hx && a.hy && Number.isFinite(a.hx) && Number.isFinite(a.hy) && a.hy !== 0) {
      return Math.abs(a.hx / a.hy);
    }
    return fallback;
  }

  const IDENTITY_FORWARD_MAP = { mapMat: [1, 0, 0, 1], mapOff: [0, 0] };
  const forwardMapCache = Array.from({ length: PRESENT_UNIFORM_SLOTS }, () => null);
  /** Cache (baked - disp.base) / |disp.base.hx| across frames of an eased transition. */
  const baseDeltaCache = Array.from({ length: PRESENT_UNIFORM_SLOTS }, () => null);

  /**
   * Normalized center delta (baked - disp) / |disp.hx| without f64 underflow.
   * During eased transitions (disp.base != null), uses cached base delta → 0 BigInt ops/frame.
   */
  function normalizedCenterDelta(baked, disp, slot) {
    if (baked === disp) return [0, 0];
    if (disp.base) {
      const base = disp.base;
      let bx0 = 0;
      let by0 = 0;
      if (baked !== base && !(baked.xBd != null && baked.xBd === base.xBd && baked.yBd != null && baked.yBd === base.yBd)) {
        const dc = baseDeltaCache[slot];
        if (dc && dc.bx === baked.xBd && dc.by === baked.yBd && dc.ox === base.xBd && dc.oy === base.yBd
          && dc.om === base.hxM && dc.oe === base.hxExp2) {
          bx0 = dc.dx;
          by0 = dc.dy;
        } else {
          const so = aimScaleME(base);
          const ax = baked.xBd != null ? baked.xBd : realFrom(baked.x || 0);
          const ay = baked.yBd != null ? baked.yBd : realFrom(baked.y || 0);
          const ox = base.xBd != null ? base.xBd : realFrom(base.x || 0);
          const oy = base.yBd != null ? base.yBd : realFrom(base.y || 0);
          bx0 = deltaDivScale(ax, ox, so.m, so.e);
          by0 = deltaDivScale(ay, oy, so.m, so.e);
          baseDeltaCache[slot] = {
            bx: baked.xBd, by: baked.yBd, ox: base.xBd, oy: base.yBd,
            om: base.hxM, oe: base.hxExp2, dx: bx0, dy: by0,
          };
        }
      }
      const baseOverDisp = scaleRatio(base, disp);
      return [
        (bx0 - (disp.offX || 0)) * baseOverDisp,
        (by0 - (disp.offY || 0)) * baseOverDisp,
      ];
    }
    if (baked.xBd != null && baked.xBd === disp.xBd && baked.yBd != null && baked.yBd === disp.yBd) {
      return [0, 0];
    }
    const sd = aimScaleME(disp);
    const ax = baked.xBd != null ? baked.xBd : realFrom(baked.x || 0);
    const ay = baked.yBd != null ? baked.yBd : realFrom(baked.y || 0);
    const dx = disp.xBd != null ? disp.xBd : realFrom(disp.x || 0);
    const dy = disp.yBd != null ? disp.yBd : realFrom(disp.y || 0);
    return [
      deltaDivScale(ax, dx, sd.m, sd.e),
      deltaDivScale(ay, dy, sd.m, sd.e),
    ];
  }

  /**
   * Forward map as O(1) clip affine in f64: clip = M·a + off.
   * Ratios and deltas stay normalized by |disp.hx|, working down to 1e-1000+.
   */
  function buildForwardMap(baked, disp, aspect, slot = 0) {
    if (baked === disp && !disp.base) {
      return IDENTITY_FORWARD_MAP;
    }
    const asp = Math.max(aspect > 0 ? aspect : 1, 1e-6);
    const aspectD = aimAspectOf(disp, asp);
    const aspectB = aimAspectOf(baked, asp);
    const r = scaleRatio(baked, disp);
    const [nx, ny] = normalizedCenterDelta(baked, disp, slot);
    const dPhi = (baked.phi || 0) - (disp.phi || 0);
    const cosD = Math.cos(dPhi);
    const sinD = Math.sin(dPhi);
    const dcos = Math.cos(disp.phi || 0);
    const dsin = Math.sin(disp.phi || 0);
    return {
      mapMat: [
        r * cosD,
        r * aspectD * sinD,
        (-r / aspectB) * sinD,
        r * (aspectD / aspectB) * cosD,
      ],
      mapOff: [
        nx * dcos + ny * dsin,
        (-nx * dsin + ny * dcos) * aspectD,
      ],
    };
  }

  function resolveForwardMap(slot, baked, disp, aspect) {
    const cached = forwardMapCache[slot];
    if (
      cached
      && cached.baked === baked
      && cached.disp === disp
      && cached.aspect === aspect
      && cached.bHxM === baked.hxM && cached.bHxE === baked.hxExp2 && cached.bHx === baked.hx && cached.bPhi === baked.phi
      && cached.dHxM === disp.hxM && cached.dHxE === disp.hxExp2 && cached.dHx === disp.hx && cached.dPhi === disp.phi
      && cached.bx === baked.xBd && cached.by === baked.yBd
      && cached.dx === disp.xBd && cached.dy === disp.yBd
      && cached.dBase === disp.base && cached.dOffX === disp.offX && cached.dOffY === disp.offY
    ) {
      return cached.fm;
    }
    const fm = buildForwardMap(baked, disp, aspect, slot);
    forwardMapCache[slot] = {
      baked, disp, aspect,
      bHxM: baked.hxM, bHxE: baked.hxExp2, bHx: baked.hx, bPhi: baked.phi,
      dHxM: disp.hxM, dHxE: disp.hxExp2, dHx: disp.hx, dPhi: disp.phi,
      bx: baked.xBd, by: baked.yBd, dx: disp.xBd, dy: disp.yBd,
      dBase: disp.base, dOffX: disp.offX, dOffY: disp.offY,
      fm,
    };
    return fm;
  }

  /** True if forward-mapped quad [-1,1]² intersects clip [-1,1]² and is >= ~0.2 px. */
  function isQuadVisible(fm) {
    const m = fm.mapMat;
    const o = fm.mapOff;
    const extX = Math.abs(m[0]) + Math.abs(m[2]);
    const extY = Math.abs(m[1]) + Math.abs(m[3]);
    if (!Number.isFinite(extX) || !Number.isFinite(extY) || !Number.isFinite(o[0]) || !Number.isFinite(o[1])) {
      return false;
    }
    if (extX < 1e-4 || extY < 1e-4) return false;
    if (Math.abs(o[0]) - extX > 1 || Math.abs(o[1]) - extY > 1) return false;
    return true;
  }

  /** Conservative check: true when opaque quad covers the entire clip viewport [-1,1]². */
  function quadCoversViewport(fm) {
    if (fm === IDENTITY_FORWARD_MAP) return true;
    const m = fm.mapMat;
    const o = fm.mapOff;
    // Fast check for unrotated (or nearly axis-aligned) quads covering [-1,1]².
    if (Math.abs(m[1]) < 1e-6 && Math.abs(m[2]) < 1e-6) {
      const sx = Math.abs(m[0]);
      const sy = Math.abs(m[3]);
      return (sx - Math.abs(o[0]) >= 1 - 1e-5) && (sy - Math.abs(o[1]) >= 1 - 1e-5);
    }
    return false;
  }

  function writePresentUniforms(slot, {
    time,
    discardEmpty,
    contentScale,
    fm,
  }) {
    const { mapMat, mapOff } = fm;
    presentUniformF32[0] = time || 0;
    presentUniformU32[1] = discardEmpty ? 1 : 0;
    presentUniformF32[2] = contentScale ? contentScale[0] : 1;
    presentUniformF32[3] = contentScale ? contentScale[1] : 1;
    presentUniformF32[4] = mapMat[0];
    presentUniformF32[5] = mapMat[1];
    presentUniformF32[6] = mapMat[2];
    presentUniformF32[7] = mapMat[3];
    presentUniformF32[8] = mapOff[0];
    presentUniformF32[9] = mapOff[1];
    presentUniformF32[10] = 0;
    presentUniformF32[11] = 0;
    device.queue.writeBuffer(presentUniformBuffers[slot], 0, presentUniformBytes);
  }

  /**
   * Invalidate screen before a new progressive run so stale 1×1 never overlays.
   * Clear is folded into the next compute encoder (no separate submit).
   */
  function beginProgressive() {
    hasScreen = false;
    bestPassStride = 0;
    writingStride = 0;
    pendingScreenClear = !!(screen && screenSampleView);
  }

  function encodePendingScreenClear(encoder) {
    if (!pendingScreenClear || !screenSampleView) return;
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: screenSampleView,
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.end();
    pendingScreenClear = false;
  }

  function getComputeBindGroups(extended, storeView, prevView, lastFrameView, uboSlot, scout = false, blaAlgo = 'BQA', tinyz = false, orbitDs = true) {
    const slot = uboSlot % COMPUTE_UNIFORM_SLOTS;
    const pipeKey = computePipeKey(coloringId, extended, scout, blaAlgo, tinyz, orbitDs);
    const pipeline = getComputePipelineSync(extended, scout, blaAlgo, tinyz, orbitDs);

    const key0 = `${pipeKey}|${viewCacheId(storeView)}|${slot}`;
    let bg0 = computeBgCache0.get(key0);
    if (!bg0) {
      bg0 = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: computeUniformBuffers[slot] } },
          { binding: 1, resource: storeView },
        ],
      });
      computeBgCache0.set(key0, bg0);
    }

    const key1 = `${pipeKey}|${viewCacheId(prevView)}|${viewCacheId(lastFrameView)}`;
    let bg1 = computeBgCache1.get(key1);
    if (!bg1) {
      const entries = [
        { binding: 0, resource: prevView },
        { binding: 1, resource: lastFrameView },
      ];
      // Scout WGSL declares group 1 binding 2 (winner); progressive does not.
      if (scout) {
        entries.push({ binding: 2, resource: { buffer: winnerBuffer } });
      }
      bg1 = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(1),
        entries,
      });
      computeBgCache1.set(key1, bg1);
    }

    // Orbit + skip-table buffer objects are stable until ensure* realloc; one entry per pipe.
    // PT omits @group(2) @binding(1) completely; BLA and BQA bind blaBuffer (SoA probes + payload).
    let bg2 = computeBgCache2.get(pipeKey);
    if (!bg2) {
      const entries2 = [
        { binding: 0, resource: { buffer: orbitBuffer } },
      ];
      if (blaAlgo !== 'PT') {
        entries2.push({ binding: 1, resource: { buffer: blaBuffer } });
      }
      bg2 = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(2),
        entries: entries2,
      });
      computeBgCache2.set(pipeKey, bg2);
    }

    return [bg0, bg1, bg2];
  }

  /**
   * Resolve pass geometry (full logical size) without encoding.
   * @param {object} frame
   * @param {object} opts
   */
  function resolvePassGeometry(frame, opts = {}) {
    const scout = !!opts.scout;
    const stride = scout ? 1 : Math.max(1, opts.stride | 0);
    const reusePrev = !scout && !!opts.reusePrev;
    const trackWinner = !!opts.trackWinner || scout;
    // Only skip interior for PT (O(imax) per pixel) at stride 1 (4px coarse neighbors);
    // BQA/BLA already skip periods in O(1) and coarse skipping clips thin filaments.
    const blaAlgo = frameSkipAlgo(frame);
    const skipInterior = reusePrev && !trackWinner && opts.skipInterior !== false
      && blaAlgo === 'PT' && stride === 1;
    const reuseEscaped = !scout && !trackWinner && !!opts.reuseEscaped
      && !!(prevScreenView && hasPrevScreen);

    let width;
    let height;
    let storeView;
    let prevView = dummyPrevView;
    let lastFrameView = dummyPrevView;
    let outStride = stride;

    if (scout) {
      const idx16 = coarseIndexForStride(16);
      width = Math.max(1, texW / 16);
      height = Math.max(1, texH / 16);
      storeView = coarseStoreViews[idx16];
      outStride = 1;
    } else if (stride === 1) {
      width = Math.max(1, poolContentW || canvasW);
      height = Math.max(1, poolContentH || canvasH);
      storeView = screenStoreView;
      if (reusePrev) {
        prevView = coarseSampleViews[coarseIndexForStride(4)];
      }
    } else {
      const idx = coarseIndexForStride(stride);
      if (idx < 0) throw new Error(`invalid coarse stride ${stride}`);
      width = texW / stride;
      height = texH / stride;
      storeView = coarseStoreViews[idx];
      if (reusePrev) {
        const prevIdx = coarseIndexForStride(stride * 4);
        if (prevIdx < 0) throw new Error(`no coarser pass for stride ${stride}`);
        prevView = coarseSampleViews[prevIdx];
      }
    }

    if (reuseEscaped) {
      lastFrameView = prevScreenView;
    }

    return {
      scout,
      stride,
      outStride,
      reusePrev,
      trackWinner,
      skipInterior,
      reuseEscaped,
      width,
      height,
      storeView,
      prevView,
      lastFrameView,
    };
  }

  /**
   * Encode one progressive (or scout) compute pass into `encoder` (no submit).
   * Passes in the same encoder get an implicit barrier between compute passes
   * (storage write → sample on the next stride).
   * Tile strips: pass `tile` { originX, originY, dispatchW, dispatchH };
   * uniforms keep full width/height; gid is offset by origin_*.
   * @param {GPUCommandEncoder} encoder
   * @param {object} frame
   * @param {{
   *   stride: number,
   *   reusePrev?: boolean,
   *   skipInterior?: boolean,
   *   reuseEscaped?: boolean,
   *   trackWinner?: boolean,
   *   scout?: boolean,
   * }} opts
   * @param {number} uboSlot
   * @param {{ originX?: number, originY?: number, dispatchW?: number, dispatchH?: number, clearWinner?: boolean, clearScreen?: boolean }|null} tile
   */
  function encodeComputePass(encoder, frame, opts = {}, uboSlot = 0, tile = null) {
    const geo = resolvePassGeometry(frame, opts);
    const {
      scout, outStride, reusePrev, trackWinner, skipInterior, reuseEscaped,
      width, height, storeView, prevView, lastFrameView,
    } = geo;

    const originX = tile && tile.originX != null ? tile.originX | 0 : 0;
    const originY = tile && tile.originY != null ? tile.originY | 0 : 0;
    let dispatchW = tile && tile.dispatchW != null
      ? Math.max(1, tile.dispatchW | 0)
      : width;
    let dispatchH = tile && tile.dispatchH != null
      ? Math.max(1, tile.dispatchH | 0)
      : height;
    const doClearWinner = tile ? tile.clearWinner !== false && trackWinner : trackWinner;
    const doClearScreen = tile ? tile.clearScreen !== false : true;

    if (scout) {
      writingStride = -1;
    } else {
      writingStride = opts.stride | 0 || 1;
    }

    const prep = uploadFrame(frame);
    const imax = trackWinner
      ? Math.max(1, Math.min(SCOUT_IMAX_CAP, Math.floor(frame.imax) || 0))
      : Math.max(1, Math.floor(frame.imax) || 0);

    if (doClearWinner) clearWinnerBuffer();

    // Fold beginProgressive clear into this encoder (typically with stride 16).
    if (doClearScreen) encodePendingScreenClear(encoder);

    const slot = uboSlot % COMPUTE_UNIFORM_SLOTS;
    writeComputeUniforms(slot, {
      rotor: frame.rotor,
      center: prep.center,
      size: prep.size,
      imax,
      orbitLen: prep.orbitLen,
      pixelScale: prep.scale,
      sigma: prep.sigma,
      extended: prep.extended,
      stride: outStride,
      canvasWidth: scout ? width : (poolContentW || canvasW),
      canvasHeight: scout ? height : (poolContentH || canvasH),
      reusePrev,
      skipInterior,
      reuseEscaped,
      originX,
      originY,
    });

    const useScoutPipe = trackWinner; // winner atomics live only in scout WGSL
    const [bg0, bg1, bg2] = getComputeBindGroups(
      prep.extended, storeView, prevView, lastFrameView, slot, useScoutPipe, prep.blaAlgo, prep.hasTinyZ, prep.orbitDs,
    );

    let passDesc;
    let tsSlot = -1;
    if (
      gpuTimestampsEnabled
      && hasTimestamps
      && timestampQuerySet
      && tsPassCount < TS_MAX_PASSES
    ) {
      tsSlot = tsPassCount;
      tsPassCount += 1;
      passDesc = {
        timestampWrites: {
          querySet: timestampQuerySet,
          beginningOfPassWriteIndex: tsSlot * TS_STAMPS_PER_PASS,
          endOfPassWriteIndex: tsSlot * TS_STAMPS_PER_PASS + 1,
        },
      };
    }
    const pass = passDesc
      ? encoder.beginComputePass(passDesc)
      : encoder.beginComputePass();
    pass.setPipeline(pipelineForPass(prep.extended, useScoutPipe, prep.blaAlgo, prep.hasTinyZ, prep.orbitDs));
    pass.setBindGroup(0, bg0);
    pass.setBindGroup(1, bg1);
    pass.setBindGroup(2, bg2);
    pass.dispatchWorkgroups(
      Math.ceil(dispatchW / WORKGROUP_X),
      Math.ceil(dispatchH / WORKGROUP_Y),
    );
    pass.end();

    if (tsSlot >= 0) {
      const byteOff = tsSlot * TS_PASS_STRIDE;
      encoder.resolveQuerySet(
        timestampQuerySet,
        tsSlot * TS_STAMPS_PER_PASS,
        TS_STAMPS_PER_PASS,
        timestampResolveBuffer,
        byteOff,
      );
      encoder.copyBufferToBuffer(
        timestampResolveBuffer,
        byteOff,
        timestampReadBuffer,
        byteOff,
        TS_PASS_PAYLOAD,
      );
    }

    if (scout) {
      lastWinnerW = width;
      lastWinnerH = height;
      writingStride = 0;
    }

    return {
      width,
      height,
      imax,
      orbitLen: prep.orbitLen,
      stride: outStride,
      scout,
    };
  }

  function isCoarsePointer() {
    return typeof matchMedia === 'function'
      && matchMedia('(hover: none), (any-pointer: coarse)').matches;
  }

  /**
   * Initial strip height sized by pixel×iter work so GPUs stay saturated.
   * Mobile stays conservative so Metal/Android watchdogs fence frequently;
   * desktop uses larger tiles scaled by shader skip throughput (PT: 1, BLA: 16, BQA: 64).
   */
  function tileRowsForPass(width, height, imax, stride, blaAlgo = 'PT') {
    const w = Math.max(1, width);
    const h = Math.max(1, height);
    const pixels = w * h;
    // Small passes (scout / stride 16) fit in one CB.
    if (pixels <= 96 * 96) return h;
    const iter = Math.max(1, Math.floor(imax) || 0);
    const mobile = isCoarsePointer();
    let rows;
    if (mobile) {
      if (iter >= 50000) rows = 8;
      else if (iter >= 10000) rows = 8;
      else if (iter >= 4000) rows = 16;
      else rows = 24;
      if (stride >= 4) rows *= 2;
      if (stride >= 16) rows *= 2;
    } else {
      // Desktop: keep small passes (e.g. 160x120 or coarse) in 1-2 submits so
      // GPU shader cores reach full occupancy instead of stalling on 8-row strips.
      // BQA skips ~99%+ of iterations; linear BLA skips ~90%+; PT steps every iter.
      const skipFactor = blaAlgo === 'BQA' ? 64 : (blaAlgo === 'BLA' ? 16 : 1);
      const totalWork = pixels * iter;
      if (pixels <= 65536 && totalWork <= 1.6e10 * skipFactor) return h;
      const targetWork = (stride >= 4 ? 6e9 : 3e9) * skipFactor;
      rows = Math.floor(targetWork / Math.max(1, w * iter));
      // Guarantee >= ~128 workgroups (8192 px) per tile where height allows, except
      // at extreme iteration counts (>= 20M) where smaller strips avoid GPU watchdogs.
      const minRowsForOcc = Math.ceil(8192 / w);
      const minTileRows = iter >= 20000000
        ? WORKGROUP_Y
        : Math.max(WORKGROUP_Y * 4, minRowsForOcc);
      rows = Math.max(rows, Math.min(h, minTileRows));
    }
    // Align to workgroup Y.
    rows = Math.max(WORKGROUP_Y, Math.ceil(rows / WORKGROUP_Y) * WORKGROUP_Y);
    return Math.min(h, rows);
  }

  /** Tile width: full width unless strip is still huge (mobile full-DPR or >20M desktop). */
  function tileColsForPass(width, tileH, imax, blaAlgo = 'PT') {
    const mobile = isCoarsePointer();
    const work = Math.max(1, width) * Math.max(1, tileH) * Math.max(1, Math.floor(imax) || 0);
    if (!mobile) {
      const skipFactor = blaAlgo === 'BQA' ? 64 : (blaAlgo === 'BLA' ? 16 : 1);
      const maxStripWork = 1e11 * skipFactor;
      if (work > maxStripWork && width > WORKGROUP_X * 4) {
        const splits = Math.min(8, Math.ceil(work / maxStripWork));
        const cols = Math.max(WORKGROUP_X * 4, Math.ceil(width / splits));
        return Math.min(width, Math.ceil(cols / WORKGROUP_X) * WORKGROUP_X);
      }
      return width;
    }
    // Rough budget: split X when a strip is still a huge iter×pixel product.
    if (work > 8e7 && width > WORKGROUP_X * 4) {
      const cols = Math.max(WORKGROUP_X * 4, Math.ceil(width / 4));
      return Math.min(width, Math.ceil(cols / WORKGROUP_X) * WORKGROUP_X);
    }
    return width;
  }

  function alignTileDim(n, wg) {
    return Math.max(wg, Math.ceil(Math.max(1, n) / wg) * wg);
  }

  function assertDeviceAlive() {
    if (lost) throw new Error(lostReason || 'GPU device lost');
  }

  function submitEncoder(encoder) {
    assertDeviceAlive();
    try {
      device.queue.submit([encoder.finish()]);
    } catch (err) {
      const msg = gpuErrorText(err);
      if (isGpuLostError(err)) {
        lost = true;
        lostReason = msg;
        throw new Error(lostReason || 'GPU device lost');
      }
      throw err;
    }
  }

  /**
   * Dispatch one progressive (or scout) compute pass (single submit, no tiling).
   * Prefer computePassAsync for interactive progressive frames on mobile.
   * Progressive: with reusePrev, every 4th texel copies from coarser (1/16).
   * skipInterior (default on with reusePrev): 8 coarse perimeter taps skip PT.
   * reuseEscaped: copy exterior from prev_screen (iters-only refine).
   * Scout writes the same coarse_16 texture (winner atomics only need the pass).
   */
  function computePass(frame, opts = {}) {
    assertDeviceAlive();
    const display = configureDisplay();
    if (display.width < 1 || display.height < 1) {
      return { width: 0, height: 0 };
    }
    const encoder = device.createCommandEncoder();
    const result = encodeComputePass(encoder, frame, opts, 0);
    submitEncoder(encoder);
    // bestPassStride / writingStride cleared in finishPass() after GPU idle.
    return result;
  }

  /**
   * Tiled progressive/scout: adaptive strip (and optional X) submits + fence.
   * Time-budget: slow tiles shrink next height; fast tiles grow slowly.
   * @param {object} frame
   * @param {object} opts
   * @param {() => boolean} [shouldContinue] return false to abort remaining tiles
   * @returns {Promise<{ cancelled: boolean, width: number, height: number, imax: number, orbitLen: number, stride: number, scout: boolean }>}
   */
  async function computePassAsync(frame, opts = {}, shouldContinue = null) {
    assertDeviceAlive();
    await ensurePipelineForFrame(frame, opts);
    assertDeviceAlive();
    const display = configureDisplay();
    if (display.width < 1 || display.height < 1) {
      return {
        cancelled: false,
        width: 0,
        height: 0,
        imax: 0,
        orbitLen: 0,
        stride: opts.stride | 0 || 1,
        scout: !!opts.scout,
      };
    }

    const geo = resolvePassGeometry(frame, opts);
    const { width, height, scout, outStride } = geo;
    const imax = geo.trackWinner
      ? Math.max(1, Math.min(SCOUT_IMAX_CAP, Math.floor(frame.imax) || 0))
      : Math.max(1, Math.floor(frame.imax) || 0);
    const strideHint = scout ? 16 : (opts.stride | 0 || 1);
    const blaAlgo = frameSkipAlgo(frame);
    let tileH = tileRowsForPass(width, height, imax, strideHint, blaAlgo);
    let tileW = tileColsForPass(width, tileH, imax, blaAlgo);
    const mobile = isCoarsePointer();
    // Soft CB budget. Exceed → shrink; under 40% → grow multiplicatively.
    const TILE_BUDGET_MS = mobile ? 64 : 120;
    // Desktop pipelines 2 tiles in flight (distinct UBO slots) to hide fence bubbles.
    const pipelineTiles = !mobile && COMPUTE_UNIFORM_SLOTS >= 2;

    let result = {
      width,
      height,
      imax,
      orbitLen: 0,
      stride: outStride,
      scout,
    };
    let first = true;
    let tileIdx = 0;
    let prevFence = null;
    for (let y0 = 0; y0 < height; ) {
      const rows = Math.min(tileH, height - y0);
      for (let x0 = 0; x0 < width; ) {
        if (shouldContinue && !shouldContinue()) {
          writingStride = 0;
          return { ...result, cancelled: true };
        }
        assertDeviceAlive();
        // Query slots are reused only after the in-flight tile has landed.
        if (gpuTimestampsEnabled && hasTimestamps && tsPassCount >= TS_MAX_PASSES) {
          if (prevFence) {
            await prevFence.promise;
            assertDeviceAlive();
            prevFence = null;
          }
          await readGpuTimingMs();
        }
        const cols = Math.min(tileW, width - x0);
        const slot = pipelineTiles ? (tileIdx % COMPUTE_UNIFORM_SLOTS) : 0;
        const t0 = performance.now();
        const encoder = device.createCommandEncoder();
        result = encodeComputePass(encoder, frame, opts, slot, {
          originX: x0,
          originY: y0,
          dispatchW: cols,
          dispatchH: rows,
          clearWinner: first,
          clearScreen: first,
        });
        first = false;
        tileIdx += 1;
        submitEncoder(encoder);
        const donePromise = device.queue.onSubmittedWorkDone();

        if (pipelineTiles) {
          if (prevFence) {
            await prevFence.promise;
            assertDeviceAlive();
            const dt = performance.now() - prevFence.t0;
            if (dt > TILE_BUDGET_MS) {
              tileH = alignTileDim(Math.max(WORKGROUP_Y, Math.floor(tileH / 2)), WORKGROUP_Y);
              tileW = tileColsForPass(width, tileH, imax, blaAlgo);
            } else if (dt < TILE_BUDGET_MS * 0.4 && tileH < height) {
              tileH = alignTileDim(Math.min(height, tileH * 2), WORKGROUP_Y);
              tileW = tileColsForPass(width, tileH, imax, blaAlgo);
            }
          }
          prevFence = { promise: donePromise, t0 };
        } else {
          await donePromise;
          assertDeviceAlive();
          const dt = performance.now() - t0;
          if (dt > TILE_BUDGET_MS) {
            tileH = alignTileDim(Math.max(WORKGROUP_Y, Math.floor(tileH / 2)), WORKGROUP_Y);
            tileW = tileColsForPass(width, tileH, imax, blaAlgo);
          } else if (dt < TILE_BUDGET_MS * 0.35 && tileH < height) {
            tileH = alignTileDim(Math.min(height, tileH + WORKGROUP_Y), WORKGROUP_Y);
            tileW = tileColsForPass(width, tileH, imax, blaAlgo);
          }
        }
        x0 += cols;
      }
      y0 += rows;
    }
    if (prevFence) {
      await prevFence.promise;
      assertDeviceAlive();
    }
    return { ...result, cancelled: false };
  }

  /**
   * Encode multiple progressive passes in one queue.submit (still one fence).
   * Each pass is its own command buffer so Metal's per-CB watchdog does not
   * treat 4+1 as one long Impacting-Interactivity buffer; submit order is the
   * barrier (coarser storage write completes before the finer sample).
   * Used for 4→1 after presenting stride 16.
   * @param {object} frame
   * @param {object[]} optsList
   */
  function computePasses(frame, optsList) {
    assertDeviceAlive();
    const display = configureDisplay();
    if (display.width < 1 || display.height < 1 || !optsList || !optsList.length) {
      return [];
    }
    const results = [];
    const commandBuffers = [];
    for (let i = 0; i < optsList.length; i++) {
      const encoder = device.createCommandEncoder();
      results.push(encodeComputePass(encoder, frame, optsList[i], i % COMPUTE_UNIFORM_SLOTS));
      commandBuffers.push(encoder.finish());
    }
    try {
      device.queue.submit(commandBuffers);
    } catch (err) {
      const msg = gpuErrorText(err);
      if (isGpuLostError(err)) {
        lost = true;
        lostReason = msg;
        throw new Error(lostReason || 'GPU device lost');
      }
      throw err;
    }
    return results;
  }

  /** Call after onSubmittedWorkDone() for a progressive pass. */
  function finishPass(stride) {
    writingStride = 0;
    if (stride > 0) bestPassStride = stride;
    if (stride === 1) hasScreen = true;
  }

  /** @deprecated use computePass — kept for callers that still expect full-res. */
  function recompute(frame) {
    return computePass(frame, { stride: 1, reusePrev: false });
  }

  function scout(frame, _opts = {}) {
    return computePass(frame, { scout: true, trackWinner: true });
  }

  async function readWinner() {
    assertDeviceAlive();
    if (lastWinnerW < 1 || lastWinnerH < 1) return null;

    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(winnerBuffer, 0, winnerReadBuffer, 0, WINNER_BYTES);
    submitEncoder(encoder);
    await mapRead(winnerReadBuffer);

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

  /** Copy finished screen into prev_screen for the next transition underlay. */
  function commitPrevScreen() {
    if (lost || !screen || !prevScreen || !hasScreen) return;
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToTexture(
      { texture: screen },
      { texture: prevScreen },
      [texW, texH],
    );
    try {
      submitEncoder(encoder);
    } catch {
      return;
    }
    hasPrevScreen = true;
    // Full-res supersedes any older interrupted coarse snapshot.
    hasPrevCoarse = false;
    prevCoarseStride = 0;
  }

  /**
   * Copy a completed coarse pass (stride 4 or 16) into prevCoarse so
   * interrupting a render before 1×1 keeps the updated texture visible in transitions.
   * Preserves prevScreen (full-res) behind it for exposed edges when panning/zooming out.
   */
  function commitPrevCoarse(stride = bestPassStride) {
    const idx = coarseIndexForStride(stride);
    if (lost || idx < 0 || !coarse[idx] || !prevCoarse[idx]) return;
    const cw = texW / stride;
    const ch = texH / stride;
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToTexture(
      { texture: coarse[idx] },
      { texture: prevCoarse[idx] },
      [cw, ch],
    );
    try {
      submitEncoder(encoder);
    } catch {
      return;
    }
    hasPrevCoarse = true;
    prevCoarseStride = stride;
  }

  function getPresentBindGroup(slot, texView, sampler) {
    const sampId = sampler === nearestSampler ? 'n' : 'o';
    const tileId = presentHasTile ? `t${viewCacheId(tileTextureView)}` : '';
    const key = `${slot}|${viewCacheId(texView)}|${sampId}|${tileId}`;
    let bg = presentBindGroupCache.get(key);
    if (bg) return bg;
    bg = device.createBindGroup({
      layout: presentPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: presentUniformBuffers[slot] } },
        { binding: 1, resource: texView },
        { binding: 2, resource: sampler },
        ...(presentHasTile
          ? [
            { binding: 3, resource: tileTextureView },
            { binding: 4, resource: tileSampler },
          ]
          : []),
      ],
    });
    presentBindGroupCache.set(key, bg);
    return bg;
  }

  function drawTexturedQuad(pass, slot, {
    texView,
    sampler,
    time,
    discardEmpty,
    contentScale,
    fm,
    clampUnderlay = false,
  }) {
    writePresentUniforms(slot, {
      time,
      discardEmpty,
      contentScale,
      fm,
    });
    const bindGroup = getPresentBindGroup(slot, texView, sampler);
    pass.setPipeline(clampUnderlay ? presentClampPipeline : presentPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(6); // two-triangle content quad, or fullscreen clamp underlay
  }

  /**
   * @param {{
   *   time: number,
   *   presentMode?: number,
   *   displayAim?: object,
   *   prevAim?: object,
   *   prevCoarseAim?: object,
   *   screenAim?: object,
   *   coarseAim?: object,
   *   overlayAim?: object,
   * }} opts
   */
  function present(opts = {}) {
    if (lost) return { width: canvasW, height: canvasH };
    const { width, height } = configureDisplay();
    if (width < 1 || height < 1) return { width, height };

    const mode = opts.presentMode != null ? opts.presentMode | 0 : PRESENT_MODE_STATIC;
    const canShowScreen = hasScreen && writingStride !== 1;
    const canShowCoarse = bestPassStride > 1
      && writingStride !== bestPassStride
      && !(bestPassStride === 16 && writingStride === -1);
    const prevCoarseIdx = hasPrevCoarse ? coarseIndexForStride(prevCoarseStride) : -1;
    const canShowPrevCoarse = prevCoarseIdx >= 0 && !!prevCoarseSampleViews[prevCoarseIdx];
    const hasAnyPrev = hasPrevScreen || canShowPrevCoarse;
    const useTransition = mode === PRESENT_MODE_TRANSITION && hasAnyPrev;

    // Cold start: nothing rendered yet.
    if (!canShowScreen && !canShowCoarse && !hasAnyPrev) return { width, height };

    // UV extent of valid content in the padded pool (not the live swapchain size).
    const contentScale = [
      (poolContentW || canvasW) / Math.max(1, texW),
      (poolContentH || canvasH) / Math.max(1, texH),
    ];
    const aspect = canvasW / Math.max(1, canvasH);
    const time = opts.time || 0;
    const displayAim = opts.displayAim || { x: 0, y: 0, hx: 1, phi: 0 };
    const prevAim = opts.prevAim || displayAim;
    const prevCoarseAim = opts.prevCoarseAim || displayAim;
    const screenAim = opts.screenAim || opts.overlayAim || displayAim;
    const coarseAim = opts.coarseAim || opts.overlayAim || displayAim;

    // Assemble draw list before opening render pass (culls offscreen + occluded quads).
    const drawList = [];
    if (useTransition) {
      const candidates = [];
      if (hasPrevScreen && prevScreenView) {
        candidates.push({ texView: prevScreenView, bakedAim: prevAim, stride: 1, age: 0 });
      }
      if (canShowPrevCoarse) {
        candidates.push({
          texView: prevCoarseSampleViews[prevCoarseIdx],
          bakedAim: prevCoarseAim,
          stride: prevCoarseStride,
          age: 1,
        });
      }
      if (canShowScreen && screenSampleView) {
        candidates.push({ texView: screenSampleView, bakedAim: screenAim, stride: 1, age: 2 });
      } else if (canShowCoarse) {
        const cIdx = coarseIndexForStride(bestPassStride);
        if (cIdx >= 0 && coarseSampleViews[cIdx]) {
          candidates.push({
            texView: coarseSampleViews[cIdx],
            bakedAim: coarseAim,
            stride: bestPassStride,
            age: 2,
          });
        }
      }
      // Painter's order: coarser world texel size (|hx| * stride) draws first (underlay),
      // sharper/tighter draws on top; equal resolution draws older first so newer wins.
      // Prevents a 16×16 coarse pass from stamping over a sharper 1×1 prevScreen on
      // pan, small/4× zoom-in, or interrupted zoom-in → zoom-out.
      candidates.sort((a, b) => {
        const ratio = scaleRatio(a.bakedAim, b.bakedAim) * (a.stride / b.stride);
        if (ratio > 1 + 1e-6) return -1;
        if (ratio < 1 - 1e-6) return 1;
        return a.age - b.age;
      });
      for (let i = 0; i < candidates.length; i++) {
        const c = candidates[i];
        const fm = resolveForwardMap(i, c.bakedAim, displayAim, aspect);
        // Underlay always draws: fullscreen clamp fills zoom-out / pan borders
        // even when the mapped inset is tiny or offscreen.
        if (i === 0 || isQuadVisible(fm)) {
          drawList.push({ texView: c.texView, fm });
        }
      }
      // Occlusion cull: if an upper opaque layer covers [-1,1]², drop everything behind it.
      let startIdx = 0;
      for (let i = drawList.length - 1; i > 0; i--) {
        if (quadCoversViewport(drawList[i].fm)) {
          startIdx = i;
          break;
        }
      }
      if (startIdx > 0) drawList.splice(0, startIdx);
    } else if (canShowScreen && screenSampleView) {
      const fm = resolveForwardMap(0, screenAim, displayAim, aspect);
      drawList.push({ texView: screenSampleView, fm });
    } else if (canShowCoarse) {
      const cIdx = coarseIndexForStride(bestPassStride);
      if (cIdx >= 0 && coarseSampleViews[cIdx]) {
        const fm = resolveForwardMap(0, coarseAim, displayAim, aspect);
        drawList.push({ texView: coarseSampleViews[cIdx], fm });
      }
    } else if (canShowPrevCoarse) {
      const fm = resolveForwardMap(0, prevCoarseAim, displayAim, aspect);
      drawList.push({ texView: prevCoarseSampleViews[prevCoarseIdx], fm });
    } else if (hasPrevScreen && prevScreenView) {
      const fm = resolveForwardMap(0, prevAim, displayAim, aspect);
      drawList.push({ texView: prevScreenView, fm });
    }

    let encoder;
    let pass;
    try {
      encoder = device.createCommandEncoder();
      pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: context.getCurrentTexture().createView(),
          clearValue: { r: 0.04, g: 0.04, b: 0.04, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
    } catch (err) {
      const msg = gpuErrorText(err);
      if (isGpuLostError(err)) {
        lost = true;
        lostReason = msg;
        return { width, height };
      }
      throw err;
    }

    for (let i = 0; i < drawList.length; i++) {
      drawTexturedQuad(pass, i, {
        texView: drawList[i].texView,
        sampler: nearestSampler,
        time,
        discardEmpty: false,
        contentScale,
        fm: drawList[i].fm,
        clampUnderlay: i === 0,
      });
    }

    pass.end();
    try {
      submitEncoder(encoder);
    } catch (err) {
      // Present must never throw into rAF — that freezes mobile tabs after loss.
      if (lost) return { width, height };
      throw err;
    }

    return { width, height, presentMode: useTransition ? PRESENT_MODE_TRANSITION : PRESENT_MODE_STATIC };
  }

  let gbufferReadChain = Promise.resolve();

  /** Read a gbuffer texture (screen or coarse_16) to Float32Array(w*h*4). */
  function readGbufferTexture(tex, readW, readH) {
    const run = async () => {
      assertDeviceAlive();
      if (!tex || readW < 1 || readH < 1) return null;

      const bytesPerRow = gbufferBytesPerRow(readW);
      ensureGbufferReadBuffer(bytesPerRow * readH);
      const buf = gbufferReadBuffer;
      if (!buf || buf.mapState !== 'unmapped') return null;

      const encoder = device.createCommandEncoder();
      encoder.copyTextureToBuffer(
        { texture: tex, mipLevel: 0 },
        { buffer: buf, bytesPerRow, rowsPerImage: readH },
        { width: readW, height: readH },
      );
      submitEncoder(encoder);
      await mapRead(buf);

      try {
        const mapped = new Uint8Array(buf.getMappedRange());
        const view = new DataView(mapped.buffer, mapped.byteOffset, mapped.byteLength);
        const data = new Float32Array(readW * readH * 4);
        const rowFloats = readW * 4;
        if (gbufferFormat === 'rg16float') {
          for (let y = 0; y < readH; y++) {
            const rowOff = y * bytesPerRow;
            const dstRow = y * rowFloats;
            for (let x = 0; x < readW; x++) {
              const src = rowOff + x * 4;
              const dst = dstRow + x * 4;
              data[dst] = f16ToF32(view.getUint16(src, true));
              data[dst + 1] = f16ToF32(view.getUint16(src + 2, true));
            }
          }
        } else {
          for (let y = 0; y < readH; y++) {
            const rowOff = y * bytesPerRow;
            const dstOff = y * rowFloats;
            for (let i = 0; i < rowFloats; i++) {
              data[dstOff + i] = f16ToF32(view.getUint16(rowOff + i * 2, true));
            }
          }
        }
        return { width: readW, height: readH, data, coloring: coloringId, format: gbufferFormat };
      } finally {
        if (buf.mapState === 'mapped') {
          try { buf.unmap(); } catch { /* ignore */ }
        }
      }
    };
    const next = gbufferReadChain.then(run, run);
    gbufferReadChain = next.catch(() => {});
    return next;
  }

  /** Read screen (full-res) for export capture. */
  async function readGbuffer() {
    if (!screen || !hasScreen) return null;
    return readGbufferTexture(screen, canvasW, canvasH);
  }

  /**
   * Read the stride-16 coarse G-buffer (~80×60, ~16–32 KB) for the coarse
   * escape-tail iteration tuner. Fast (< 0.3 ms) and resolution-independent.
   */
  async function readCoarse16() {
    const tex = coarse[1];
    if (!tex) return null;
    const readW = Math.min(tex.width, Math.max(1, Math.ceil(canvasW / 16)));
    const readH = Math.min(tex.height, Math.max(1, Math.ceil(canvasH / 16)));
    return readGbufferTexture(tex, readW, readH);
  }

  function destroy() {
    if (orbitBuffer) orbitBuffer.destroy();
    if (blaBuffer) blaBuffer.destroy();
    if (gbufferReadBuffer) gbufferReadBuffer.destroy();
    destroyPool();
    if (dummyPrev) dummyPrev.destroy();
    if (tileTexture) tileTexture.destroy();
    if (winnerBuffer) winnerBuffer.destroy();
    if (winnerReadBuffer) winnerReadBuffer.destroy();
    orbitBuffer = null;
    blaBuffer = null;
    gbufferReadBuffer = null;
    dummyPrev = null;
    dummyPrevView = null;
    tileTexture = null;
    tileTextureView = null;
    winnerBuffer = null;
    winnerReadBuffer = null;
    uploadedOrbit = null;
    uploadedBla = null;
    orbitCapacity = 0;
    blaCapacity = 0;
    gbufferReadCapacity = 0;
    configuredW = 0;
    configuredH = 0;
    lastWinnerW = 0;
    lastWinnerH = 0;
    poolFrozen = false;
    pendingScreenClear = false;
    clearBindGroupCaches();
    if (canvasResizeObserver) {
      canvasResizeObserver.disconnect();
      canvasResizeObserver = null;
    }
    for (const buf of computeUniformBuffers) buf.destroy();
    for (const buf of presentUniformBuffers) buf.destroy();
    skipBuildUniformBuffer.destroy();
    skipMaxKeyBuffer.destroy();
    if (skipRootScratchBuffer) skipRootScratchBuffer.destroy();
    if (timestampQuerySet) timestampQuerySet.destroy();
    if (timestampResolveBuffer) timestampResolveBuffer.destroy();
    if (timestampReadBuffer) timestampReadBuffer.destroy();
    if (typeof device.destroy === 'function') device.destroy();
  }

    configure();
  return {
    device,
    recompute,
    computePass,
    computePassAsync,
    computePasses,
    finishPass,
    beginProgressive,
    commitPrevScreen,
    commitPrevCoarse,
    markLayoutDirty,
    ensurePipelineForFrame,
    ensureTinyZ,
    scout,
    present,
    setColoring,
    setTileImage,
    getTextureSizes,
    readGbuffer,
    readCoarse16,
    readWinner,
    get coloring() {
      return coloringId;
    },
    get gbufferFormat() {
      return gbufferFormat;
    },
    configureDisplay,
    setForceSize,
    freezeTexturePool,
    unfreezeTexturePool,
    resetGpuTiming,
    readGpuTimingMs,
    getGpuTimingTotalMs,
    setGpuTimestamps(on) {
      gpuTimestampsEnabled = !!on && hasTimestamps;
      if (!gpuTimestampsEnabled) {
        tsPassCount = 0;
      }
    },
    shrinkBuffers,
    destroy,
    get lost() {
      return lost;
    },
    get lostReason() {
      return lostReason;
    },
    get hasTimestamps() {
      return hasTimestamps;
    },
    get gpuTimestampsEnabled() {
      return gpuTimestampsEnabled;
    },
    get hasScreen() {
      return hasScreen;
    },
    get hasPrevScreen() {
      return hasPrevScreen;
    },
    get hasPrevCoarse() {
      return hasPrevCoarse;
    },
    get storageLimit() {
      return storageLimit();
    },
    get hasAnyPrev() {
      return hasPrevScreen || hasPrevCoarse;
    },
    get bestPassStride() {
      return bestPassStride;
    },
  };
}
