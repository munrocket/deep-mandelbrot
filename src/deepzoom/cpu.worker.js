/**
 * Web Worker hosting all heavy CPU computations for deep-mandelbrot:
 *   - prepareView (computeReference / extendReference / findPeriodicNucleus / buildBLA / buildBQA / packOrbitArray)
 *   - GPU scout pre- & post-processing (scoutSeed, scoutNucleus)
 *   - Newton-Raphson fallback origin search (searchNewton)
 *   - DE probe grid budget estimation (autoIterations)
 *   - Autopilot boundary targeting (acquireAutopilotTarget)
 *
 * Orbit and skip-table Float32Arrays are transferred zero-copy to the main thread
 * with monotonically increasing IDs so cache hits transfer 0 bytes and preserve
 * GPU buffer identity on the main thread.
 */
import {
  prepareView,
  preparedCacheKey,
  computeReference,
  findPeriodicNucleus,
  searchOriginNewtonRaphson,
  autoIterations,
  realFrom,
} from './index.js';
import { acquireAutopilotTarget } from './autopilot.js';
import {
  serializeReal,
  deserializeReal,
  serializePoint,
  deserializePoint,
  deserializeAim,
} from './workerCodec.js';

const preparedCache = { key: null, entry: null };
const refStore = new Map();
const MAX_STORED_REFS = 2;

let nextRefId = 1;
let nextOrbitId = 1;
let nextBlaId = 1;

/** Optional SharedArrayBuffer Int32 view for sub-ms cooperative cancellation. */
let abortI32 = null;

function packRefMeta(ref) {
  if (!ref) return null;
  return {
    M: ref.M,
    periodic: !!ref.periodic,
    escaped: !!ref.escaped,
    attracting: !!ref.attracting,
    attractingPeriod: ref.attractingPeriod | 0,
  };
}

function storeRef(ref) {
  if (!ref) return null;
  // Reuse existing ID if identical reference object is already stored.
  for (const [id, existing] of refStore) {
    if (existing === ref) {
      return { refId: id, ...packRefMeta(ref) };
    }
  }
  const refId = nextRefId++;
  refStore.set(refId, ref);
  const limit = ref.M > 500000 ? 1 : MAX_STORED_REFS;
  while (refStore.size > limit) {
    const oldestKey = refStore.keys().next().value;
    refStore.delete(oldestKey);
  }
  return { refId, ...packRefMeta(ref) };
}

function getRef(refId) {
  return refId ? (refStore.get(refId) || null) : null;
}

function makeAbortCheck(reqId) {
  if (!abortI32) return null;
  return () => Atomics.load(abortI32, 0) > reqId;
}

/**
 * Extract transferable buffers from a prepareView entry and replace heavy
 * typed-array fields inside preparedCache.entry with lightweight IDs/metadata
 * so subsequent cache hits cost 0 bytes and never reference detached buffers.
 */
function dehydratePrepared(entry, transfer) {
  let orbitId = entry._orbitId || (entry.orbit && entry.orbit._orbitId) || 0;
  let orbitHasTinyZ = entry._orbitHasTinyZ != null
    ? !!entry._orbitHasTinyZ
    : !!(entry.orbit && entry.orbit.hasTinyZ);
  let orbitDs = entry._orbitDs != null
    ? !!entry._orbitDs
    : (entry.orbit && entry.orbit.orbitDs != null ? !!entry.orbit.orbitDs : true);
  let orbitBuf = null;

  if (entry.orbit instanceof Float32Array) {
    orbitId = nextOrbitId++;
    orbitHasTinyZ = !!entry.orbit.hasTinyZ;
    orbitDs = entry.orbit.orbitDs !== false;
    orbitBuf = entry.orbit;
    transfer.push(orbitBuf.buffer);
    entry._orbitId = orbitId;
    entry._orbitHasTinyZ = orbitHasTinyZ;
    entry._orbitDs = orbitDs;
    // Leave lightweight metadata stub on cached entry so index.js tinyZ/orbitDs checks
    // and PT↔BQA/BLA ref-cache hits preserve orbitId cleanly without retaining RAM.
    entry.orbit = { hasTinyZ: orbitHasTinyZ, orbitDs, _orbitId: orbitId };
  } else if (orbitId) {
    entry._orbitId = orbitId;
    entry._orbitHasTinyZ = orbitHasTinyZ;
    entry._orbitDs = orbitDs;
  }

  let blaId = 0;
  let blaBuf = null;
  let blaPlan = null;
  if (entry.algo !== 'PT') {
    if (entry.blaPlan) {
      if (!entry._blaId) {
        entry._blaId = nextBlaId++;
      }
      blaId = entry._blaId;
      blaPlan = entry.blaPlan;
    } else if (entry.blaBuffer instanceof Float32Array) {
      blaId = nextBlaId++;
      blaBuf = entry.blaBuffer;
      transfer.push(blaBuf.buffer);
      entry._blaId = blaId;
      entry.blaBuffer = null;
      entry.bla = null;
    } else if (entry._blaId) {
      blaId = entry._blaId;
    }
  }

  const refMeta = packRefMeta(entry.ref);

  return {
    algo: entry.algo,
    origin: serializePoint(entry.origin),
    view: entry.view,
    digits: entry.digits,
    maxIters: entry.maxIters,
    cacheHit: !!entry.cacheHit,
    refMs: entry.refMs || 0,
    blaMs: entry.blaMs || 0,
    orbitId,
    orbitHasTinyZ,
    orbitDs,
    orbitBuf,
    blaId,
    blaBuf,
    blaPlan,
    refMeta,
  };
}

function handleClearCache() {
  preparedCache.key = null;
  preparedCache.entry = null;
  refStore.clear();
  return { ok: true };
}

function handlePrepare(payload, reqId, transfer) {
  const shouldAbort = makeAbortCheck(reqId);
  const aim = deserializeAim(payload.aim);
  const opts = payload.opts || {};
  const prepOpts = {
    digits: opts.digits,
    origin: opts.origin ? deserializePoint(opts.origin) : undefined,
    cache: preparedCache,
    algo: opts.algo,
    algoPinned: !!opts.algoPinned,
    maxStorageBytes: opts.maxStorageBytes || 0,
    maxSingleBytes: opts.maxSingleBytes || 0,
    maxTotalBytes: opts.maxTotalBytes || 0,
    bqaByteCap: opts.bqaByteCap || 0,
    tinyz: opts.tinyz,
    orbitDs: opts.orbitDs,
    tryNucleusIters: opts.tryNucleusIters,
    precomputedRef: opts.precomputedRefId ? getRef(opts.precomputedRefId) : null,
    precomputedBudget: opts.precomputedBudget,
    escapeR2: opts.escapeR2,
    blaCAbs: opts.blaCAbs,
    blaEps: opts.blaEps,
    blaMinLevel: opts.blaMinLevel,
    gpuSkipTable: !!opts.gpuSkipTable,
    shouldAbort,
  };
  const entry = prepareView(aim, payload.maxIters, prepOpts);
  if (!entry || (shouldAbort && shouldAbort())) {
    return { aborted: true };
  }
  return {
    aborted: false,
    prepared: dehydratePrepared(entry, transfer),
  };
}

function handleScoutSeed(payload, reqId, transfer) {
  const shouldAbort = makeAbortCheck(reqId);
  const seedOrigin = deserializePoint(payload.seedOrigin);
  const viewAim = deserializeAim(payload.viewAim);
  const { scoutImax, imax, dig, algo, tinyz, orbitDs, seedCentral, gpuSkipTable } = payload;

  let seedPrepared = null;
  if (imax > scoutImax) {
    const seedKey = preparedCacheKey(seedOrigin, dig);
    const cached = preparedCache.key === seedKey ? preparedCache.entry : null;
    if (cached && cached.ref && cached.ref.periodic) {
      return {
        aborted: false,
        outcome: 'nucleus-cached',
        origin: serializePoint(cached.origin),
        prepared: dehydratePrepared(cached, transfer),
        refMeta: { M: cached.ref.M, periodic: true },
      };
    }
    const probe = cached && cached.ref && cached.ref.M >= scoutImax
      ? cached.ref
      : computeReference(seedOrigin.x, seedOrigin.y, scoutImax, {
          digits: dig,
          scale: realFrom(viewAim.hx),
          shouldAbort,
        });
    if ((probe && probe.aborted) || (shouldAbort && shouldAbort())) {
      return { aborted: true };
    }
    if (seedCentral && probe.M >= scoutImax) {
      if (imax >= 65536 && dig <= 160) {
        const nuc = findPeriodicNucleus(seedOrigin, viewAim, probe, dig, imax, { shouldAbort });
        if (shouldAbort && shouldAbort()) return { aborted: true };
        if (nuc) {
          const refInfo = storeRef(nuc.ref);
          return {
            aborted: false,
            outcome: 'nucleus',
            origin: serializePoint(nuc.origin),
            precomputedRefId: refInfo.refId,
            refMeta: { M: nuc.ref.M, periodic: true },
          };
        }
      }
      const refInfo = storeRef(probe);
      return {
        aborted: false,
        outcome: 'seed-cap',
        origin: serializePoint(seedOrigin),
        precomputedRefId: refInfo.refId,
        precomputedBudget: scoutImax,
        refMeta: packRefMeta(probe),
      };
    }
    seedPrepared = prepareView(viewAim, scoutImax, {
      digits: dig,
      origin: seedOrigin,
      cache: preparedCache,
      algo,
      tinyz,
      orbitDs,
      gpuSkipTable: !!gpuSkipTable,
      tryNucleusIters: 0,
      precomputedRef: probe,
      precomputedBudget: scoutImax,
      shouldAbort,
    });
  } else {
    seedPrepared = prepareView(viewAim, scoutImax, {
      digits: dig,
      origin: seedOrigin,
      cache: preparedCache,
      algo,
      tinyz,
      orbitDs,
      gpuSkipTable: !!gpuSkipTable,
      tryNucleusIters: 0,
      shouldAbort,
    });
  }

  if (!seedPrepared || (shouldAbort && shouldAbort())) {
    return { aborted: true };
  }

  const refInfo = storeRef(seedPrepared.ref);
  return {
    aborted: false,
    outcome: 'prepared',
    prepared: dehydratePrepared(seedPrepared, transfer),
    seedRefId: refInfo ? refInfo.refId : 0,
  };
}

function handleScoutNucleus(payload, reqId) {
  const shouldAbort = makeAbortCheck(reqId);
  const targetOrigin = deserializePoint(payload.targetOrigin);
  const viewAim = deserializeAim(payload.viewAim);
  const { dig, imax, probeCap, reuseSeedRefId } = payload;

  if (reuseSeedRefId) {
    const seedRef = getRef(reuseSeedRefId);
    if (!seedRef) return { aborted: false, found: false };
    const nuc = findPeriodicNucleus(targetOrigin, viewAim, seedRef, dig, imax, { shouldAbort });
    if (shouldAbort && shouldAbort()) return { aborted: true };
    if (nuc) {
      const refInfo = storeRef(nuc.ref);
      return {
        aborted: false,
        found: true,
        origin: serializePoint(nuc.origin),
        precomputedRefId: refInfo.refId,
        refMeta: { M: nuc.ref.M, periodic: true },
      };
    }
    return { aborted: false, found: false };
  }

  const probe = computeReference(targetOrigin.x, targetOrigin.y, probeCap, {
    digits: dig,
    scale: realFrom(viewAim.hx),
    shouldAbort,
  });
  if ((probe && probe.aborted) || (shouldAbort && shouldAbort())) {
    return { aborted: true };
  }
  if (probe.M >= probeCap) {
    const nuc = findPeriodicNucleus(targetOrigin, viewAim, probe, dig, imax, { shouldAbort });
    if (shouldAbort && shouldAbort()) return { aborted: true };
    if (nuc) {
      const refInfo = storeRef(nuc.ref);
      return {
        aborted: false,
        found: true,
        origin: serializePoint(nuc.origin),
        precomputedRefId: refInfo.refId,
        refMeta: { M: nuc.ref.M, periodic: true },
      };
    }
  }
  const refInfo = storeRef(probe);
  return {
    aborted: false,
    found: false,
    precomputedRefId: refInfo.refId,
    precomputedBudget: probeCap,
    refMeta: packRefMeta(probe),
  };
}

function handleSearchNewton(payload, reqId) {
  const shouldAbort = makeAbortCheck(reqId);
  const aim = deserializeAim(payload.aim);
  const res = searchOriginNewtonRaphson(aim, {
    maxIters: payload.maxIters,
    digits: payload.digits,
    shouldAbort,
  });
  if (!res || (shouldAbort && shouldAbort())) {
    return { aborted: true };
  }
  return {
    aborted: false,
    x: serializeReal(res.x),
    y: serializeReal(res.y),
    method: res.method,
    peakIters: res.peakIters,
    probes: (res.probes || []).map(serializePoint),
  };
}

function handleAutoIterations(payload) {
  const aim = deserializeAim(payload.aim);
  const value = autoIterations(aim, payload.prevIters, payload.opts || {});
  return { value };
}

function handleAcquireAutopilotTarget(payload, reqId) {
  const shouldAbort = makeAbortCheck(reqId);
  const aim = deserializeAim(payload.aim);
  const res = acquireAutopilotTarget(aim, {
    maxIter: payload.maxIter,
    shouldAbort,
  });
  if (shouldAbort && shouldAbort()) return { aborted: true };
  return {
    aborted: false,
    target: res
      ? { x: serializeReal(res.x), y: serializeReal(res.y), score: res.score }
      : null,
  };
}

self.onmessage = (e) => {
  const msg = e.data;
  if (!msg) return;

  if (msg.type === 'init') {
    abortI32 = msg.abortBuf ? new Int32Array(msg.abortBuf) : null;
    return;
  }

  const { id, type, payload } = msg;
  const transfer = [];
  try {
    let result;
    if (type === 'clearCache') {
      result = handleClearCache();
    } else if (type === 'prepare') {
      result = handlePrepare(payload, id, transfer);
    } else if (type === 'scoutSeed') {
      result = handleScoutSeed(payload, id, transfer);
    } else if (type === 'scoutNucleus') {
      result = handleScoutNucleus(payload, id);
    } else if (type === 'searchNewton') {
      result = handleSearchNewton(payload, id);
    } else if (type === 'autoIterations') {
      result = handleAutoIterations(payload);
    } else if (type === 'acquireAutopilotTarget') {
      result = handleAcquireAutopilotTarget(payload, id);
    } else {
      throw new Error(`Unknown cpu.worker message type: ${type}`);
    }
    self.postMessage({ id, ok: true, result }, transfer);
  } catch (err) {
    const message = err && err.message ? err.message : String(err);
    const isOom = (err instanceof RangeError)
      || /out of memory|allocation failed|array buffer allocation/i.test(message);
    if (isOom) {
      preparedCache.key = null;
      preparedCache.entry = null;
      refStore.clear();
    }
    self.postMessage({
      id,
      ok: false,
      errorName: isOom ? 'CpuMemoryLimitError' : undefined,
      error: message,
    });
  }
};
