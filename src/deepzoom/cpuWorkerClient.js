/**
 * Main-thread client for cpu.worker.js.
 *
 * Uses two dedicated worker channels so lightweight DE / autopilot probes
 * (`autoIterations`, `acquireAutopilotTarget`) never queue behind or interrupt
 * heavy reference / BLA / BQA preparation (`prepare`, `scoutSeed`, `scoutNucleus`, `searchNewton`).
 *
 * Zero-copy buffer reuse:
 *   Transferred Float32Arrays (`orbit`, `blaBuffer`) are stored in bounded maps
 *   keyed by `${workerEpoch}:${id}`. On worker cache hits (orbitId/blaId unchanged),
 *   0 bytes are transferred and the exact same Float32Array reference is returned
 *   so `webgpu.js` skips GPU buffer re-uploads.
 */
import {
  deserializeReal,
  deserializePoint,
  serializePoint,
  serializeAim,
} from './workerCodec.js';

const WORKER_URL = '/build/cpu.worker.js';
// Worker preparedCache only holds 1 active view; keeping >2 old multi-MB buffers
// pinned on the main thread causes mobile OOM during deep coarse escape-tail iteration tuner hops.
const MAX_BUFFER_CACHE = 2;
const DEFAULT_PREEMPT_MS = 60;

export class WorkerAbortError extends Error {
  constructor(message = 'Worker task aborted') {
    super(message);
    this.name = 'WorkerAbortError';
    this.aborted = true;
  }
}

export function isWorkerAbortError(err) {
  return !!(err && (err.aborted || err.name === 'WorkerAbortError'));
}

export class CpuMemoryLimitError extends Error {
  constructor(message = 'CPU memory limit exceeded') {
    super(message);
    this.name = 'CpuMemoryLimitError';
    this.cpuMemoryLimit = true;
  }
}

export function isCpuMemoryError(err) {
  if (!err) return false;
  if (err.cpuMemoryLimit || err.name === 'CpuMemoryLimitError') return true;
  const msg = String(err.message || err);
  return /out of memory|allocation failed|array buffer allocation|RangeError/i.test(msg);
}

function setBounded(map, key, value, maxSize = MAX_BUFFER_CACHE) {
  if (map.has(key)) map.delete(key);
  map.set(key, value);
  while (map.size > maxSize) {
    const oldest = map.keys().next().value;
    map.delete(oldest);
  }
}

function canShareAbortBuffer() {
  return (
    typeof SharedArrayBuffer !== 'undefined'
    && typeof Atomics !== 'undefined'
    && typeof crossOriginIsolated !== 'undefined'
    && crossOriginIsolated === true
  );
}

class WorkerChannel {
  constructor(url, preemptMs = DEFAULT_PREEMPT_MS) {
    this.url = url;
    this.preemptMs = preemptMs;
    this.worker = null;
    this.epoch = 0;
    this.nextId = 1;
    this.abortBuf = null;
    this.abortI32 = null;
    /** @type {Map<number, { id: number, type: string, payload: any, resolve: Function, reject: Function, isStale?: () => boolean, epoch: number }>} */
    this.inflight = new Map();
    /** IDs of stale tasks already rejected on main thread but still executing in worker. */
    this.droppedStaleIds = new Set();
    this.preemptTimer = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    this.epoch += 1;
    const w = new Worker(this.url);
    this.worker = w;
    if (canShareAbortBuffer()) {
      try {
        this.abortBuf = new SharedArrayBuffer(4);
        this.abortI32 = new Int32Array(this.abortBuf);
        Atomics.store(this.abortI32, 0, 0);
        w.postMessage({ type: 'init', abortBuf: this.abortBuf });
      } catch {
        this.abortBuf = null;
        this.abortI32 = null;
      }
    } else {
      this.abortBuf = null;
      this.abortI32 = null;
    }

    w.onmessage = (e) => {
      if (this.worker !== w) return;
      const msg = e.data;
      if (!msg || msg.id == null) return;
      if (this.droppedStaleIds.has(msg.id)) {
        this.droppedStaleIds.delete(msg.id);
        if (this.droppedStaleIds.size === 0) this._clearPreemptTimer();
        return;
      }
      const entry = this.inflight.get(msg.id);
      if (!entry) return;
      this.inflight.delete(msg.id);
      if (this.inflight.size === 0 && this.droppedStaleIds.size === 0) {
        this._clearPreemptTimer();
      }

      if (entry.isStale && entry.isStale()) {
        entry.reject(new WorkerAbortError());
        return;
      }
      if (!msg.ok) {
        if (msg.errorName === 'CpuMemoryLimitError') {
          entry.reject(new CpuMemoryLimitError(msg.error));
        } else {
          entry.reject(new Error(msg.error || 'Worker execution error'));
        }
        return;
      }
      if (msg.result && msg.result.aborted) {
        entry.reject(new WorkerAbortError());
        return;
      }
      entry.resolve({ result: msg.result, epoch: entry.epoch });
    };

    w.onerror = (err) => {
      if (this.worker !== w) return;
      const message = err && err.message ? err.message : 'Worker crashed';
      this._resetWorker(new Error(message));
    };

    return w;
  }

  _clearPreemptTimer() {
    if (this.preemptTimer) {
      clearTimeout(this.preemptTimer);
      this.preemptTimer = null;
    }
  }

  _resetWorker(reasonErr = new WorkerAbortError()) {
    this._clearPreemptTimer();
    const w = this.worker;
    this.worker = null;
    this.abortBuf = null;
    this.abortI32 = null;
    this.droppedStaleIds.clear();
    if (w) {
      try { w.terminate(); } catch { /* ignore */ }
    }
    const pending = Array.from(this.inflight.values());
    this.inflight.clear();
    for (const entry of pending) {
      entry.reject(reasonErr);
    }
  }

  _preemptAndReplay() {
    this._clearPreemptTimer();
    if (!this.worker || this.droppedStaleIds.size === 0) return;

    const replay = [];
    for (const entry of this.inflight.values()) {
      if (entry.isStale && entry.isStale()) {
        entry.reject(new WorkerAbortError());
      } else {
        replay.push(entry);
      }
    }
    this.inflight.clear();
    this.droppedStaleIds.clear();

    const old = this.worker;
    this.worker = null;
    this.abortBuf = null;
    this.abortI32 = null;
    try { old.terminate(); } catch { /* ignore */ }

    if (replay.length > 0) {
      const w = this._ensureWorker();
      const epoch = this.epoch;
      for (const entry of replay) {
        entry.epoch = epoch;
        this.inflight.set(entry.id, entry);
        if (this.abortI32) Atomics.store(this.abortI32, 0, entry.id);
        w.postMessage({ id: entry.id, type: entry.type, payload: entry.payload });
      }
    }
  }

  /**
   * Signal cooperative abort to any older in-flight jobs and schedule a hard
   * terminate+respawn if an uncooperative loop does not finish within `preemptMs`.
   */
  abortStale(keepLatest = false) {
    if (this.inflight.size === 0) return;
    let hasStale = false;
    let maxCancelledId = 0;
    for (const [id, entry] of this.inflight) {
      const stale = !keepLatest || (entry.isStale && entry.isStale());
      if (stale) {
        hasStale = true;
        if (id > maxCancelledId) maxCancelledId = id;
        this.inflight.delete(id);
        this.droppedStaleIds.add(id);
        entry.reject(new WorkerAbortError());
      }
    }
    if (!hasStale) return;
    if (this.abortI32) {
      Atomics.store(this.abortI32, 0, maxCancelledId + 1);
      return;
    }
    // Without SharedArrayBuffer, allow a short grace window so fast jobs preserve
    // workerPreparedCache; if still wedged after preemptMs, terminate & replay fresh jobs.
    if (!this.preemptTimer) {
      this.preemptTimer = setTimeout(() => {
        this._preemptAndReplay();
      }, this.preemptMs);
    }
  }

  call(type, payload, { isStale, preempt = true } = {}) {
    if (isStale && isStale()) {
      return Promise.reject(new WorkerAbortError());
    }
    if (preempt && this.inflight.size > 0) {
      // If there are already stale jobs blocking this worker, signal/preempt them.
      this.abortStale(true);
    }
    const w = this._ensureWorker();
    const id = this.nextId++;
    const epoch = this.epoch;
    if (this.abortI32) {
      Atomics.store(this.abortI32, 0, id);
    }
    return new Promise((resolve, reject) => {
      this.inflight.set(id, { id, type, payload, resolve, reject, isStale, epoch });
      w.postMessage({ id, type, payload });
    });
  }

  dispose() {
    this._resetWorker(new WorkerAbortError('Worker disposed'));
  }
}

export function createCpuWorkerClient(opts = {}) {
  const maxBufferCache = Math.max(1, (opts.maxBufferCache | 0) || MAX_BUFFER_CACHE);
  const prepChannel = new WorkerChannel(WORKER_URL, DEFAULT_PREEMPT_MS);
  const probeChannel = new WorkerChannel(WORKER_URL, 80);

  // Start loading and compiling cpu.worker.js immediately in parallel with WebGPU init.
  if (typeof Worker !== 'undefined') {
    try { prepChannel._ensureWorker(); } catch { /* ignore */ }
  }

  const orbitById = new Map();
  const blaById = new Map();

  function hydratePrepared(raw, epoch) {
    if (!raw) return null;
    const oKey = raw.orbitId ? `${epoch}:${raw.orbitId}` : null;
    if (raw.orbitBuf instanceof Float32Array && oKey) {
      raw.orbitBuf.hasTinyZ = !!raw.orbitHasTinyZ;
      raw.orbitBuf.orbitDs = raw.orbitDs !== false;
      setBounded(orbitById, oKey, raw.orbitBuf, maxBufferCache);
    }
    const orbit = oKey ? (orbitById.get(oKey) || null) : null;

    const bKey = raw.blaId ? `${epoch}:${raw.blaId}` : null;
    if (raw.blaBuf instanceof Float32Array && bKey) {
      setBounded(blaById, bKey, raw.blaBuf, maxBufferCache);
    } else if (raw.blaPlan && bKey && !blaById.has(bKey)) {
      setBounded(blaById, bKey, raw.blaPlan, maxBufferCache);
    }
    const blaEntry = bKey ? (blaById.get(bKey) || null) : null;
    const blaBuffer = blaEntry instanceof Float32Array ? blaEntry : null;
    const blaPlan = blaEntry && !(blaEntry instanceof Float32Array) ? blaEntry : null;

    return {
      algo: raw.algo,
      origin: deserializePoint(raw.origin),
      view: raw.view,
      digits: raw.digits,
      maxIters: raw.maxIters,
      cacheHit: !!raw.cacheHit,
      refMs: raw.refMs || 0,
      blaMs: raw.blaMs || 0,
      orbit,
      blaBuffer,
      blaPlan,
      refMeta: raw.refMeta || null,
    };
  }

  function clearCache() {
    orbitById.clear();
    blaById.clear();
    if (!prepChannel.worker) return Promise.resolve();
    return prepChannel.call('clearCache', {}, { preempt: false }).catch(() => {});
  }

  function cancelPrep() {
    prepChannel.abortStale(true);
  }

  async function prepare(aim, maxIters, opts = {}, { isStale } = {}) {
    const payloadOpts = {
      digits: opts.digits,
      origin: opts.origin ? serializePoint(opts.origin) : undefined,
      algo: opts.algo,
      algoPinned: !!opts.algoPinned,
      maxStorageBytes: opts.maxStorageBytes || 0,
      maxSingleBytes: opts.maxSingleBytes || 0,
      maxTotalBytes: opts.maxTotalBytes || 0,
      bqaByteCap: opts.bqaByteCap || 0,
      tinyz: opts.tinyz,
      orbitDs: opts.orbitDs,
      tryNucleusIters: opts.tryNucleusIters,
      precomputedRefId: opts.precomputedRefId || 0,
      precomputedBudget: opts.precomputedBudget,
      escapeR2: opts.escapeR2,
      blaCAbs: opts.blaCAbs,
      blaEps: opts.blaEps,
      blaMinLevel: opts.blaMinLevel,
      gpuSkipTable: !!opts.gpuSkipTable,
    };
    const { result, epoch } = await prepChannel.call(
      'prepare',
      { aim: serializeAim(aim), maxIters, opts: payloadOpts },
      { isStale },
    );
    return hydratePrepared(result.prepared, epoch);
  }

  async function scoutSeed(params, { isStale } = {}) {
    const { result, epoch } = await prepChannel.call(
      'scoutSeed',
      {
        seedOrigin: serializePoint(params.seedOrigin),
        viewAim: serializeAim(params.viewAim),
        scoutImax: params.scoutImax,
        imax: params.imax,
        dig: params.dig,
        algo: params.algo,
        tinyz: params.tinyz,
        orbitDs: params.orbitDs,
        seedCentral: !!params.seedCentral,
        gpuSkipTable: !!params.gpuSkipTable,
      },
      { isStale },
    );
    return {
      outcome: result.outcome,
      origin: result.origin ? deserializePoint(result.origin) : null,
      prepared: result.prepared ? hydratePrepared(result.prepared, epoch) : null,
      precomputedRefId: result.precomputedRefId || 0,
      precomputedBudget: result.precomputedBudget || 0,
      seedRefId: result.seedRefId || 0,
      refMeta: result.refMeta || null,
    };
  }

  async function scoutNucleus(params, { isStale } = {}) {
    const { result } = await prepChannel.call(
      'scoutNucleus',
      {
        targetOrigin: serializePoint(params.targetOrigin),
        viewAim: serializeAim(params.viewAim),
        dig: params.dig,
        imax: params.imax,
        probeCap: params.probeCap,
        reuseSeedRefId: params.reuseSeedRefId || 0,
      },
      { isStale },
    );
    return {
      found: !!result.found,
      origin: result.origin ? deserializePoint(result.origin) : null,
      precomputedRefId: result.precomputedRefId || 0,
      precomputedBudget: result.precomputedBudget || 0,
      refMeta: result.refMeta || null,
    };
  }

  async function searchNewton(aim, maxIters, digits, { isStale } = {}) {
    const { result } = await prepChannel.call(
      'searchNewton',
      { aim: serializeAim(aim), maxIters, digits },
      { isStale },
    );
    return {
      x: deserializeReal(result.x),
      y: deserializeReal(result.y),
      method: result.method || 'newton',
      peakIters: result.peakIters || 0,
      probes: (result.probes || []).map(deserializePoint),
    };
  }

  async function autoIterations(aim, prevIters, opts = {}, { isStale } = {}) {
    const { result } = await probeChannel.call(
      'autoIterations',
      { aim: serializeAim(aim), prevIters, opts },
      { isStale },
    );
    return result.value;
  }

  async function acquireAutopilotTarget(aim, maxIter, { isStale } = {}) {
    const { result } = await probeChannel.call(
      'acquireAutopilotTarget',
      { aim: serializeAim(aim), maxIter },
      { isStale },
    );
    if (!result.target) return null;
    return {
      x: deserializeReal(result.target.x),
      y: deserializeReal(result.target.y),
      score: result.target.score,
    };
  }

  function dispose() {
    prepChannel.dispose();
    probeChannel.dispose();
    orbitById.clear();
    blaById.clear();
  }

  return {
    clearCache,
    cancelPrep,
    prepare,
    scoutSeed,
    scoutNucleus,
    searchNewton,
    autoIterations,
    acquireAutopilotTarget,
    dispose,
  };
}
