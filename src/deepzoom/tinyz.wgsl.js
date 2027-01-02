/**
 * Tiny reference-orbit Z (|Z| < 2^-124).
 *
 * Packed in Z_lo with Z_hi == (0, 0) as two guaranteed-normal f32s:
 *   exponent bits hold a split 14-bit negative base-2 exponent,
 *   mantissa bits hold the 23-bit significand and sign.
 * Decodes directly into a normalized `cf32e` with zero `frexp` calls.
 */

/** Load reference Z into `cf32e`. Declares w_live, Z_c, has_tiny_z. */
export const TINYZ_LOAD = /* wgsl */ `
    // Tiny-Z: decode |Z_m| < 2^-124 from orbit[m].zw directly into normalized cf32e.
    let w_live = w_mag2 > 0.0;
    let has_tiny_z = Z_hi.x == 0.0 && Z_hi.y == 0.0 && Z_lo.x != 0.0;
    var Z_c: cf32e;
    if (has_tiny_z) {
      let u0 = bitcast<u32>(Z_lo.x);
      let u1 = bitcast<u32>(Z_lo.y);
      let e_lo = i32((u0 >> 23u) & 0xffu) - 64;
      let e_hi = i32((u1 >> 23u) & 0xffu) - 64;
      let exp_z = -(e_lo + (e_hi << 7u));
      let sx = select(1.0, -1.0, (u0 >> 31u) != 0u);
      let sy = select(1.0, -1.0, (u1 >> 31u) != 0u);
      let mx = sx * ldexp(f32(u0 & 0x7fffffu), -23);
      let my = sy * ldexp(f32(u1 & 0x7fffffu), -23);
      Z_c = cf32e(vec2f(mx, my), exp_z);
    } else {
      Z_c = cf_add(cf_norm(Z_hi, 0), cf_norm(Z_lo, 0));
    }
`;

/** Full pixel orbit z = Z + δ in f32 and `cf32e`. */
export const TINYZ_ZFULL = /* wgsl */ `
    let z_tiny_f = cf_to_f32(Z_c);
    var z = select(Z_hi + (Z_lo + sw), z_tiny_f + sw, has_tiny_z);
    let z_c = cf_add(Z_c, delta);
`;

/** No f32 Z vector to clear — tiny Z lives in `Z_c` until rebase. */
export const TINYZ_CLEAR_Z = '';
