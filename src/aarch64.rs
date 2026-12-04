//! aarch64 kernels with NEON.
//!
//! NEON is part of every aarch64 target with std, and this module is only built when it
//! is enabled at compile time, so the kernels need no runtime detection.
//!
//! The nibble lookups of the avx2 kernels in `x86.rs`, built in registers from the
//! products of the basis elements the fields prepare. Shards are worked on in 64-byte
//! blocks, read and written as four vectors of 16 bytes.

use core::arch::aarch64::*;

/// 8-bit field: `x[] ^= y[] * m` if `ADD`, else `x[] = y[] * m`, with `basis` the
/// products of the basis elements. False, with nothing written, when built with
/// `--cfg leopard_no_simd` to test the scalar code.
pub(crate) fn gf8_mul<const ADD: bool>(x: &mut [u8], y: &[u8], basis: &[u8; 8]) -> bool {
    if cfg!(leopard_no_simd) {
        return false;
    }
    // SAFETY: the module is only built with neon enabled
    unsafe { gf8_mul_neon::<ADD>(x, y, basis) };
    true
}

/// 8-bit field butterfly in one pass, FFT: `x[] ^= y[] * m; y[] ^= x[]`, IFFT:
/// `y[] ^= x[]; x[] ^= y[] * m`. As [`gf8_mul`] otherwise.
pub(crate) fn gf8_butterfly<const FFT: bool>(x: &mut [u8], y: &mut [u8], basis: &[u8; 8]) -> bool {
    if cfg!(leopard_no_simd) {
        return false;
    }
    // SAFETY: the module is only built with neon enabled
    unsafe { gf8_butterfly_neon::<FFT>(x, y, basis) };
    true
}

/// [`gf8_mul`] for the 16-bit field, `basis` holding the low and high bytes of the products.
pub(crate) fn gf16_mul<const ADD: bool>(x: &mut [u8], y: &[u8], basis: &[[u8; 2]; 16]) -> bool {
    if cfg!(leopard_no_simd) {
        return false;
    }
    // SAFETY: the module is only built with neon enabled
    unsafe { gf16_mul_neon::<ADD>(x, y, basis) };
    true
}

/// [`gf8_butterfly`] for the 16-bit field, `basis` as in [`gf16_mul`].
pub(crate) fn gf16_butterfly<const FFT: bool>(
    x: &mut [u8],
    y: &mut [u8],
    basis: &[[u8; 2]; 16],
) -> bool {
    if cfg!(leopard_no_simd) {
        return false;
    }
    // SAFETY: the module is only built with neon enabled
    unsafe { gf16_butterfly_neon::<FFT>(x, y, basis) };
    true
}

#[target_feature(enable = "neon")]
fn gf8_mul_neon<const ADD: bool>(x: &mut [u8], y: &[u8], basis: &[u8; 8]) {
    let t = gf8_tables(basis);
    mul_loop::<ADD>(x, y, |v| v.map(|v| gf8_lookup(v, &t)));
}

#[target_feature(enable = "neon")]
fn gf8_butterfly_neon<const FFT: bool>(x: &mut [u8], y: &mut [u8], basis: &[u8; 8]) {
    let t = gf8_tables(basis);
    butterfly_loop::<FFT>(x, y, |v| v.map(|v| gf8_lookup(v, &t)));
}

#[target_feature(enable = "neon")]
fn gf16_mul_neon<const ADD: bool>(x: &mut [u8], y: &[u8], basis: &[[u8; 2]; 16]) {
    let t = gf16_tables(basis);
    mul_loop::<ADD>(x, y, |v| gf16_lookup(v, &t));
}

#[target_feature(enable = "neon")]
fn gf16_butterfly_neon<const FFT: bool>(x: &mut [u8], y: &mut [u8], basis: &[[u8; 2]; 16]) {
    let t = gf16_tables(basis);
    butterfly_loop::<FFT>(x, y, |v| gf16_lookup(v, &t));
}

/// Stores `product` of each 64-byte block of `y` in the block of `x`, or xors it in if `ADD`.
#[inline]
#[target_feature(enable = "neon")]
fn mul_loop<const ADD: bool>(
    x: &mut [u8],
    y: &[u8],
    product: impl Fn([uint8x16_t; 4]) -> [uint8x16_t; 4],
) {
    for (x, y) in x.as_chunks_mut().0.iter_mut().zip(y.as_chunks().0) {
        let mut p = product(load(y));
        if ADD {
            p = xor(p, load(x));
        }
        store(x, p);
    }
}

/// The butterfly on each pair of 64-byte blocks, with `product` the multiplication.
#[inline]
#[target_feature(enable = "neon")]
fn butterfly_loop<const FFT: bool>(
    x: &mut [u8],
    y: &mut [u8],
    product: impl Fn([uint8x16_t; 4]) -> [uint8x16_t; 4],
) {
    for (x, y) in x.as_chunks_mut().0.iter_mut().zip(y.as_chunks_mut().0) {
        let (mut xv, mut yv) = (load(x), load(y));
        if FFT {
            xv = xor(xv, product(yv));
            yv = xor(yv, xv);
        } else {
            yv = xor(yv, xv);
            xv = xor(xv, product(yv));
        }
        store(x, xv);
        store(y, yv);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn load(block: &[u8; 64]) -> [uint8x16_t; 4] {
    // SAFETY: reads the 64 bytes, which need no alignment
    let uint8x16x4_t(a, b, c, d) = unsafe { vld1q_u8_x4(block.as_ptr()) };
    [a, b, c, d]
}

#[inline]
#[target_feature(enable = "neon")]
fn store(block: &mut [u8; 64], [a, b, c, d]: [uint8x16_t; 4]) {
    // SAFETY: writes the 64 bytes, which need no alignment
    unsafe { vst1q_u8_x4(block.as_mut_ptr(), uint8x16x4_t(a, b, c, d)) };
}

#[inline]
#[target_feature(enable = "neon")]
fn xor(a: [uint8x16_t; 4], b: [uint8x16_t; 4]) -> [uint8x16_t; 4] {
    [0, 1, 2, 3].map(|i| veorq_u8(a[i], b[i]))
}

/// Products of the 16 values of the low and of the high nibble.
#[inline]
#[target_feature(enable = "neon")]
fn gf8_tables(basis: &[u8; 8]) -> [uint8x16_t; 2] {
    // SAFETY: reads the 8 bytes, which need no alignment
    let products = unsafe { vld1_u8(basis.as_ptr()) };
    let products = vcombine_u8(products, products);
    [nibble_table(products, 0, 1), nibble_table(products, 4, 1)]
}

#[inline]
#[target_feature(enable = "neon")]
fn gf8_lookup(v: uint8x16_t, t: &[uint8x16_t; 2]) -> uint8x16_t {
    let lo = vqtbl1q_u8(t[0], vandq_u8(v, vdupq_n_u8(0x0f)));
    let hi = vqtbl1q_u8(t[1], vshrq_n_u8::<4>(v));
    veorq_u8(lo, hi)
}

/// `t[2 * j + i]` holds byte `i` of the products of the 16 values of nibble `j` of the
/// elements.
#[inline]
#[target_feature(enable = "neon")]
fn gf16_tables(basis: &[[u8; 2]; 16]) -> [uint8x16_t; 8] {
    // `products.l` holds the products of the bits of byte `l`, byte `i` of the one of
    // bit `n` at `2 * n + i`
    // SAFETY: reads the 32 bytes of the products, which need no alignment
    let products = unsafe { vld1q_u8_x2(basis.as_flattened().as_ptr()) };
    let uint8x16x2_t(p0, p1) = products;
    // written out: through `array::from_fn` the tables were built in a loop on the stack
    [
        nibble_table(p0, 0, 2),
        nibble_table(p0, 1, 2),
        nibble_table(p0, 8, 2),
        nibble_table(p0, 9, 2),
        nibble_table(p1, 0, 2),
        nibble_table(p1, 1, 2),
        nibble_table(p1, 8, 2),
        nibble_table(p1, 9, 2),
    ]
}

/// Low and high bytes of the products of the 32 elements of a 64-byte block: the low
/// bytes of the elements are in the first two vectors, the high bytes in the last two.
#[inline]
#[target_feature(enable = "neon")]
fn gf16_lookup(v: [uint8x16_t; 4], t: &[uint8x16_t; 8]) -> [uint8x16_t; 4] {
    let [lo0, hi0] = gf16_lookup_half(v[0], v[2], t);
    let [lo1, hi1] = gf16_lookup_half(v[1], v[3], t);
    [lo0, lo1, hi0, hi1]
}

/// Low and high bytes of the products of 16 elements.
#[inline]
#[target_feature(enable = "neon")]
fn gf16_lookup_half(lo: uint8x16_t, hi: uint8x16_t, t: &[uint8x16_t; 8]) -> [uint8x16_t; 2] {
    let mask = vdupq_n_u8(0x0f);
    let nibbles = [
        vandq_u8(lo, mask),
        vshrq_n_u8::<4>(lo),
        vandq_u8(hi, mask),
        vshrq_n_u8::<4>(hi),
    ];
    let mut product = [vdupq_n_u8(0); 2];
    for (j, nibble) in nibbles.into_iter().enumerate() {
        for (i, product) in product.iter_mut().enumerate() {
            *product = veorq_u8(*product, vqtbl1q_u8(t[2 * j + i], nibble));
        }
    }
    product
}

/// Byte `v < 16` is the xor of the bytes `first + stride * bit` of `products` for the
/// set bits of `v`.
#[inline]
#[target_feature(enable = "neon")]
fn nibble_table(products: uint8x16_t, first: u8, stride: u8) -> uint8x16_t {
    const VALUES: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    // SAFETY: reads the 16 bytes, which need no alignment
    let v = unsafe { vld1q_u8(VALUES.as_ptr()) };
    let mut t = vdupq_n_u8(0);
    for bit in 0..4 {
        let product = vqtbl1q_u8(products, vdupq_n_u8(first + stride * bit));
        let set = vtstq_u8(v, vdupq_n_u8(1 << bit));
        t = veorq_u8(t, vandq_u8(product, set));
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{check_kernels, gf16_logs};
    use crate::{Gf16, Gf8};

    #[test]
    fn kernels_match_mul64() {
        check_kernels::<Gf8>(
            0..=u8::MAX,
            [gf8_mul_neon::<false>, gf8_mul_neon::<true>],
            [gf8_butterfly_neon::<false>, gf8_butterfly_neon::<true>],
        );
        check_kernels::<Gf16>(
            gf16_logs(),
            [gf16_mul_neon::<false>, gf16_mul_neon::<true>],
            [gf16_butterfly_neon::<false>, gf16_butterfly_neon::<true>],
        );
    }

    /// The scalar code is tested with `--cfg leopard_no_simd`, so it must turn off the SIMD.
    #[test]
    fn simd_follows_cfg() {
        let mut x = [0u8; 64];
        assert_eq!(
            gf8_mul::<false>(&mut x, &[0; 64], &[0; 8]),
            !cfg!(leopard_no_simd)
        );
    }
}
