/**
 * WebGPU renderer: BigDecimal reference orbit → storage buffer,
 * perturbation-theory fragment shader.
 */
import { SHADER } from './shaders.wgsl.js';

const UNIFORM_SIZE = 48;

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
  device.addEventListener('uncapturederror', (e) => {
    console.error('WebGPU error:', e.error);
  });

  const context = canvas.getContext('webgpu');
  if (!context) {
    throw new Error('Failed to get WebGPU canvas context');
  }

  const format = navigator.gpu.getPreferredCanvasFormat();
  const shaderModule = device.createShaderModule({ code: SHADER });
  device.pushErrorScope('validation');
  const pipeline = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: { module: shaderModule, entryPoint: 'vs' },
    fragment: {
      module: shaderModule,
      entryPoint: 'fs',
      targets: [{ format }],
    },
    primitive: { topology: 'triangle-list' },
  });
  const pipelineErr = await device.popErrorScope();
  if (pipelineErr) {
    throw new Error(`Invalid ShaderModule / pipeline: ${pipelineErr.message}`);
  }

  const uniformBuffer = device.createBuffer({
    size: UNIFORM_SIZE,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  let orbitBuffer = null;
  let orbitCapacity = 0;
  let bindGroup = null;

  function configure() {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    context.configure({
      device,
      format,
      alphaMode: 'opaque',
    });
    return { width: w, height: h };
  }

  function ensureOrbitBuffer(byteLength) {
    const bytes = Math.max(16, ((byteLength + 15) & ~15));
    if (orbitBuffer && orbitCapacity >= bytes) return;
    if (orbitBuffer) orbitBuffer.destroy();
    orbitCapacity = bytes;
    orbitBuffer = device.createBuffer({
      size: orbitCapacity,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    bindGroup = null;
  }

  function writeUniforms({ rotator, center, size, imax, orbitLen, squareRadius }) {
    const buf = new ArrayBuffer(UNIFORM_SIZE);
    const f32 = new Float32Array(buf);
    const u32 = new Uint32Array(buf);
    f32[0] = rotator[0];
    f32[1] = rotator[1];
    f32[2] = center[0];
    f32[3] = center[1];
    f32[4] = size[0];
    f32[5] = size[1];
    u32[6] = imax >>> 0;
    u32[7] = orbitLen >>> 0;
    f32[8] = squareRadius;
    f32[9] = 0;
    device.queue.writeBuffer(uniformBuffer, 0, buf);
  }

  /**
   * @param {{
   *   rotator: [number, number],
   *   center: [number, number],
   *   size: [number, number],
   *   imax: number,
   *   squareRadius?: number,
   *   orbit: Float32Array,
   * }} frame
   */
  function draw(frame) {
    const { width, height } = configure();
    if (width < 1 || height < 1) return { width, height };

    const orbit = frame.orbit instanceof Float32Array
      ? frame.orbit
      : new Float32Array(frame.orbit);
    const M = Math.max(1, (orbit.length / 4) | 0);

    ensureOrbitBuffer(orbit.byteLength);
    device.queue.writeBuffer(orbitBuffer, 0, orbit.buffer, orbit.byteOffset, orbit.byteLength);

    const imax = Math.max(1, frame.imax | 0);
    writeUniforms({
      rotator: frame.rotator,
      center: frame.center,
      size: frame.size,
      imax,
      orbitLen: M,
      squareRadius: frame.squareRadius != null ? frame.squareRadius : 65536,
    });

    if (!bindGroup) {
      bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniformBuffer } },
          { binding: 1, resource: { buffer: orbitBuffer } },
        ],
      });
    }

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: context.getCurrentTexture().createView(),
        clearValue: { r: 0.04, g: 0.04, b: 0.04, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);

    return { width, height, imax, orbitLen: M };
  }

  function destroy() {
    if (orbitBuffer) orbitBuffer.destroy();
    uniformBuffer.destroy();
    if (typeof device.destroy === 'function') device.destroy();
  }

  configure();
  return { device, draw, configure, destroy, limits: device.limits };
}
