//! aarch64 kernels with NEON, which all aarch64 targets have.
//!
//! The same nibble lookups as the avx2 kernels in `x86.rs`, with 16 byte vectors.

use core::arch::aarch64::*;

/// 16-bit field: `x[] ^= y[] * m` if `ADD`, else `x[] = y[] * m`.
///
/// `t[2 * j]` and `t[2 * j + 1]` are the low and high bytes of the products of
/// the 16 values of the element's nibble `j`.
#[target_feature(enable = "neon")]
pub(crate) fn gf16_mul<const ADD: bool>(x: &mut [u8], y: &[u8], t: &[[u8; 16]; 8]) {
    let t = tables(t);
    for (x, y) in x
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(y.as_chunks::<64>().0)
    {
        let mut p = gf16_product(load(y), &t);
        if ADD {
            p = xor(p, load(x));
        }
        store(x, p);
    }
}

/// 16-bit field butterfly in one pass, FFT: `x[] ^= y[] * m; y[] ^= x[]`,
/// IFFT: `y[] ^= x[]; x[] ^= y[] * m`. `t` as in [`gf16_mul`].
#[target_feature(enable = "neon")]
pub(crate) fn gf16_butterfly<const FFT: bool>(x: &mut [u8], y: &mut [u8], t: &[[u8; 16]; 8]) {
    let t = tables(t);
    for (x, y) in x
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(y.as_chunks_mut::<64>().0)
    {
        let (mut xv, mut yv) = (load(x), load(y));
        if FFT {
            xv = xor(xv, gf16_product(yv, &t));
            yv = xor(yv, xv);
        } else {
            yv = xor(yv, xv);
            xv = xor(xv, gf16_product(yv, &t));
        }
        store(x, xv);
        store(y, yv);
    }
}

/// 8-bit field: `x[] ^= y[] * m` if `ADD`, else `x[] = y[] * m`.
///
/// `t[0]` and `t[1]` are the products of the 16 values of the low and high nibble.
#[target_feature(enable = "neon")]
pub(crate) fn gf8_mul<const ADD: bool>(x: &mut [u8], y: &[u8], t: &[[u8; 16]; 2]) {
    let t = tables(t);
    for (x, y) in x
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(y.as_chunks::<64>().0)
    {
        let mut p = load(y).map(|v| gf8_product(v, &t));
        if ADD {
            p = xor(p, load(x));
        }
        store(x, p);
    }
}

/// 8-bit field butterfly in one pass, as [`gf16_butterfly`]. `t` as in [`gf8_mul`].
#[target_feature(enable = "neon")]
pub(crate) fn gf8_butterfly<const FFT: bool>(x: &mut [u8], y: &mut [u8], t: &[[u8; 16]; 2]) {
    let t = tables(t);
    for (x, y) in x
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(y.as_chunks_mut::<64>().0)
    {
        let (mut xv, mut yv) = (load(x), load(y));
        if FFT {
            xv = xor(xv, yv.map(|v| gf8_product(v, &t)));
            yv = xor(yv, xv);
        } else {
            yv = xor(yv, xv);
            xv = xor(xv, yv.map(|v| gf8_product(v, &t)));
        }
        store(x, xv);
        store(y, yv);
    }
}

/// 16-bit field: two FFT (`FFT`) or IFFT layers over the 4 rows `r` in one pass, as
/// `Field::fft4`. `t` are the tables of `[m01, m23, m02]` as in [`gf16_mul`].
#[target_feature(enable = "neon")]
pub(crate) fn gf16_dit4<const FFT: bool>(r: [&mut [u8]; 4], t: [&[[u8; 16]; 8]; 3]) {
    let t = [tables(t[0]), tables(t[1]), tables(t[2])];
    dit4_loop::<FFT>(r, |i, v| gf16_product(v, &t[i]));
}

/// 8-bit field: [`gf16_dit4`] with the tables of `[m01, m23, m02]` as in [`gf8_mul`].
#[target_feature(enable = "neon")]
pub(crate) fn gf8_dit4<const FFT: bool>(r: [&mut [u8]; 4], t: [&[[u8; 16]; 2]; 3]) {
    let t = [tables(t[0]), tables(t[1]), tables(t[2])];
    dit4_loop::<FFT>(r, |i, v| v.map(|v| gf8_product(v, &t[i])));
}

/// 64 byte blocks of each of the 4 rows are loaded once, go through both layers in
/// registers and are stored once. `product(i, v)` multiplies by multiplier `i` of
/// `[m01, m23, m02]`.
#[inline]
#[target_feature(enable = "neon")]
fn dit4_loop<const FFT: bool>(
    r: [&mut [u8]; 4],
    product: impl Fn(usize, [uint8x16_t; 4]) -> [uint8x16_t; 4],
) {
    let butterfly = |v: &mut [[uint8x16_t; 4]; 4], x: usize, y: usize, m: usize| {
        if FFT {
            v[x] = xor(v[x], product(m, v[y]));
            v[y] = xor(v[y], v[x]);
        } else {
            v[y] = xor(v[y], v[x]);
            v[x] = xor(v[x], product(m, v[y]));
        }
    };
    let [r0, r1, r2, r3] = r;
    let rows = r0.as_chunks_mut::<64>().0.iter_mut();
    let rows = rows.zip(r1.as_chunks_mut::<64>().0.iter_mut());
    let rows = rows.zip(r2.as_chunks_mut::<64>().0.iter_mut());
    let rows = rows.zip(r3.as_chunks_mut::<64>().0.iter_mut());
    for (((a, b), c), d) in rows {
        let mut v = [load(a), load(b), load(c), load(d)];
        if FFT {
            butterfly(&mut v, 0, 2, 2);
            butterfly(&mut v, 1, 3, 2);
            butterfly(&mut v, 0, 1, 0);
            butterfly(&mut v, 2, 3, 1);
        } else {
            butterfly(&mut v, 0, 1, 0);
            butterfly(&mut v, 2, 3, 1);
            butterfly(&mut v, 0, 2, 2);
            butterfly(&mut v, 1, 3, 2);
        }
        store(a, v[0]);
        store(b, v[1]);
        store(c, v[2]);
        store(d, v[3]);
    }
}

#[target_feature(enable = "neon")]
fn load(bytes: &[u8; 64]) -> [uint8x16_t; 4] {
    // SAFETY: 4 vectors of 16 bytes fit in 64 bytes
    core::array::from_fn(|i| unsafe { vld1q_u8(bytes.as_ptr().add(16 * i)) })
}

#[target_feature(enable = "neon")]
fn store(bytes: &mut [u8; 64], v: [uint8x16_t; 4]) {
    for (i, v) in v.into_iter().enumerate() {
        // SAFETY: 4 vectors of 16 bytes fit in 64 bytes
        unsafe { vst1q_u8(bytes.as_mut_ptr().add(16 * i), v) };
    }
}

#[target_feature(enable = "neon")]
fn tables<const N: usize>(t: &[[u8; 16]; N]) -> [uint8x16_t; N] {
    // SAFETY: each table is 16 bytes
    core::array::from_fn(|i| unsafe { vld1q_u8(t[i].as_ptr()) })
}

#[target_feature(enable = "neon")]
fn xor(a: [uint8x16_t; 4], b: [uint8x16_t; 4]) -> [uint8x16_t; 4] {
    core::array::from_fn(|i| veorq_u8(a[i], b[i]))
}

/// Products of a 64 byte block of 32 elements: low bytes in the first two vectors,
/// high bytes in the last two.
#[target_feature(enable = "neon")]
fn gf16_product(v: [uint8x16_t; 4], t: &[uint8x16_t; 8]) -> [uint8x16_t; 4] {
    let mask = vdupq_n_u8(0x0f);
    let mut product = [vdupq_n_u8(0); 4];
    for k in 0..2 {
        let (lo, hi) = (v[k], v[2 + k]);
        let nibbles = [
            vandq_u8(lo, mask),
            vshrq_n_u8::<4>(lo),
            vandq_u8(hi, mask),
            vshrq_n_u8::<4>(hi),
        ];
        for (j, nibble) in nibbles.into_iter().enumerate() {
            product[k] = veorq_u8(product[k], vqtbl1q_u8(t[2 * j], nibble));
            product[2 + k] = veorq_u8(product[2 + k], vqtbl1q_u8(t[2 * j + 1], nibble));
        }
    }
    product
}

#[target_feature(enable = "neon")]
fn gf8_product(v: uint8x16_t, t: &[uint8x16_t; 2]) -> uint8x16_t {
    let lo = vqtbl1q_u8(t[0], vandq_u8(v, vdupq_n_u8(0x0f)));
    let hi = vqtbl1q_u8(t[1], vshrq_n_u8::<4>(v));
    veorq_u8(lo, hi)
}
