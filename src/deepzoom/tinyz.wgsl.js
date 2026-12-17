/**
 * Tiny reference-orbit Z (|Z| < 2^-124).
 *
 * Packed in Z_lo with Z_hi == (0, 0) as two guaranteed-normal f32s:
 *   exponent bits hold a split 14-bit negative base-2 exponent,
 *   mantissa bits hold the 23-bit significand and sign.
 * Otherwise Z is the usual double-single hi+lo. Spliced into the slow `float`
 * path in shaders.wgsl.js; `make_float` lives in each arithmetic backend.
 */

/** Load reference Z into `float`. Declares w_live, Z_re, Z_im, has_tiny_z. */
export const TINYZ_LOAD = /* wgsl */ `
    // Tiny-Z: decode |Z_m| < 2^-124 from orbit[m].zw
    let w_live = w_mag2 > 0.0;
    let has_tiny_z = Z_hi.x == 0.0 && Z_hi.y == 0.0 && Z_lo.x != 0.0;
    var Z_re: float = add(from_f32(Z_hi.x), from_f32(Z_lo.x));
    var Z_im: float = add(from_f32(Z_hi.y), from_f32(Z_lo.y));
    if (has_tiny_z) {
      let u0 = bitcast<u32>(Z_lo.x);
      let u1 = bitcast<u32>(Z_lo.y);
      let e_lo = i32((u0 >> 23u) & 0xffu) - 64;
      let e_hi = i32((u1 >> 23u) & 0xffu) - 64;
      let exp_z = -(e_lo + (e_hi << 7));
      let sx = select(1.0, -1.0, (u0 >> 31u) != 0u);
      let sy = select(1.0, -1.0, (u1 >> 31u) != 0u);
      let mx = sx * ldexp(f32(u0 & 0x7fffffu), -23);
      let my = sy * ldexp(f32(u1 & 0x7fffffu), -23);
      Z_re = make_float(mx, exp_z);
      Z_im = make_float(my, exp_z);
    }
`;

/** Full pixel orbit z = Z + δ in f32 and `float`. */
export const TINYZ_ZFULL = /* wgsl */ `
    let z_tiny_f = vec2f(to_f32(Z_re), to_f32(Z_im));
    var z = select(Z_hi + (Z_lo + sw), z_tiny_f + sw, has_tiny_z);
    let z_re: float = add(Z_re, delta_re);
    let z_im: float = add(Z_im, delta_im);
`;

/** No f32 Z vector to clear — tiny Z lives in `float` until rebase. */
export const TINYZ_CLEAR_Z = '';

/** Z · δ cross term from the `float` reference, not f32(Z_hi + Z_lo). */
export const TINYZ_ZW = /* wgsl */ `
        Zw_re = sub(mul(delta_re, Z_re), mul(delta_im, Z_im));
        Zw_im = add(mul(delta_re, Z_im), mul(delta_im, Z_re));
`;
