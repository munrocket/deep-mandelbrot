/**
 * Scout-only WGSL snippets: packed winner atomic reduction.
 * Progressive compute shaders omit these entirely (see shaders.wgsl.js).
 *
 * packed = (iter << WIN_ITER_SHIFT) | (pixel_index & WIN_INDEX_MASK)
 * so a single atomicMax cannot pair a high iter with a stale index.
 */

export const WIN_ITER_SHIFT = 16;
export const WIN_INDEX_MASK = 0xffff;

/** Group 1 binding 2 + Winner type/constants (progressive omits this binding). */
export const WINNER_BIND = /* wgsl */ `
struct Winner {
  packed: atomic<u32>,
  _pad: u32,
};

const WIN_ITER_SHIFT: u32 = 16u;       // 16-bit iter → max 65535 (scout cap)
const WIN_INDEX_MASK: u32 = 0xFFFFu;   // 16-bit index → max 65535

@group(1) @binding(2) var<storage, read_write> winner: Winner;
`;

export const WINNER_WG = /* wgsl */ `
var<workgroup> wg_best_iter: atomic<u32>;
var<workgroup> wg_best_idx: atomic<u32>;
`;

/** Scout entry takes lid for workgroup reduction. */
export const WINNER_CS_PARAMS = /* wgsl */ `
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) lid: u32,
`;

export const WINNER_INIT = /* wgsl */ `
  // All lanes must reach barriers — never early-return before reduction.
  if (lid == 0u) {
    atomicStore(&wg_best_iter, 0u);
    atomicStore(&wg_best_idx, 0u);
  }
  workgroupBarrier();
`;

export const WINNER_STATE = /* wgsl */ `
  var rebase_count = 0u;
`;

export const WINNER_ON_REBASE = /* wgsl */ `
      rebase_count = rebase_count + 1u;
`;

export const WINNER_TAIL = /* wgsl */ `
  // Workgroup max → one race-free atomicMax into the packed global winner.
  // Among equal iters, prefer *fewer* rebases (stable interior) over glitchy edges.
  {
    var my_iter = 0u;
    var my_key = 0u;
    if (in_bounds && !did_reuse) {
      my_iter = min(u32(n), 0xFFFFu); // fits WIN_ITER_SHIFT packing
      let idx = gy * u.width + gx;
      let rb = min(rebase_count, 255u);
      my_key = ((255u - rb) << 16u) | (idx & WIN_INDEX_MASK);
    }
    atomicMax(&wg_best_iter, my_iter);
    workgroupBarrier();
    let best_iter = atomicLoad(&wg_best_iter);
    if (my_iter == best_iter && best_iter > 0u) {
      atomicMax(&wg_best_idx, my_key);
    }
    workgroupBarrier();
    if (lid == 0u) {
      let w_iter = atomicLoad(&wg_best_iter);
      let w_idx = atomicLoad(&wg_best_idx) & WIN_INDEX_MASK;
      if (w_iter > 0u) {
        let packed = (w_iter << WIN_ITER_SHIFT) | w_idx;
        atomicMax(&winner.packed, packed);
      }
    }
  }
`;

/** Progressive: no winner text. */
export const PROGRESSIVE_SNIPPETS = {
  bind: '',
  wg: '',
  csParams: /* wgsl */ `
  @builtin(global_invocation_id) gid: vec3u,
`,
  init: '',
  state: '',
  onRebase: '',
  tail: '',
};

/** Scout: full winner reduction. */
export const SCOUT_SNIPPETS = {
  bind: WINNER_BIND,
  wg: WINNER_WG,
  csParams: WINNER_CS_PARAMS,
  init: WINNER_INIT,
  state: WINNER_STATE,
  onRebase: WINNER_ON_REBASE,
  tail: WINNER_TAIL,
};

/**
 * Splice winner placeholders into assembled head+body.
 * @param {string} wgsl
 * @param {typeof SCOUT_SNIPPETS} snippets
 */
export function applyWinnerSnippets(wgsl, snippets) {
  return wgsl
    .replaceAll('__WINNER_BIND__', snippets.bind)
    .replaceAll('__WINNER_WG__', snippets.wg)
    .replaceAll('__WINNER_CS_PARAMS__', snippets.csParams)
    .replaceAll('__WINNER_INIT__', snippets.init)
    .replaceAll('__WINNER_STATE__', snippets.state)
    .replaceAll('__WINNER_ON_REBASE__', snippets.onRebase)
    .replaceAll('__WINNER_TAIL__', snippets.tail);
}
