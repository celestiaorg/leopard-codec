//! x86_64 kernels, called only after runtime feature detection.

use core::arch::x86_64::*;

/// 16-bit field: `x[] ^= y[] * m` if `ADD`, else `x[] = y[] * m`.
///
/// `t[2 * j]` and `t[2 * j + 1]` are the low and high bytes of the products of
/// the 16 values of the element's nibble `j`, the product of an element is the
/// xor of the products of its nibbles.
#[target_feature(enable = "avx2")]
pub(crate) fn gf16_mul<const ADD: bool>(x: &mut [u8], y: &[u8], t: &[[u8; 16]; 8]) {
    // SAFETY: each table is 16 bytes, read unaligned
    let t: [__m256i; 8] = core::array::from_fn(|i| unsafe {
        _mm256_broadcastsi128_si256(_mm_loadu_si128(t[i].as_ptr().cast()))
    });
    let mask = _mm256_set1_epi8(0x0f);

    for (x, y) in x
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(y.as_chunks::<64>().0)
    {
        // SAFETY: the chunks are 64 bytes, read and written unaligned as two halves of 32
        unsafe {
            let y_lo = _mm256_loadu_si256(y.as_ptr().cast());
            let y_hi = _mm256_loadu_si256(y.as_ptr().add(32).cast());
            let nibbles = [
                _mm256_and_si256(y_lo, mask),
                _mm256_and_si256(_mm256_srli_epi64(y_lo, 4), mask),
                _mm256_and_si256(y_hi, mask),
                _mm256_and_si256(_mm256_srli_epi64(y_hi, 4), mask),
            ];

            let mut lo = _mm256_setzero_si256();
            let mut hi = _mm256_setzero_si256();
            for (j, nibble) in nibbles.into_iter().enumerate() {
                lo = _mm256_xor_si256(lo, _mm256_shuffle_epi8(t[2 * j], nibble));
                hi = _mm256_xor_si256(hi, _mm256_shuffle_epi8(t[2 * j + 1], nibble));
            }

            let x_lo = x.as_mut_ptr().cast::<__m256i>();
            let x_hi = x.as_mut_ptr().add(32).cast::<__m256i>();
            if ADD {
                lo = _mm256_xor_si256(lo, _mm256_loadu_si256(x_lo));
                hi = _mm256_xor_si256(hi, _mm256_loadu_si256(x_hi));
            }
            _mm256_storeu_si256(x_lo, lo);
            _mm256_storeu_si256(x_hi, hi);
        }
    }
}

/// 8-bit field: `x[] ^= y[] * m` if `ADD`, else `x[] = y[] * m`.
///
/// `t[0]` and `t[1]` are the products of the 16 values of the low and high nibble.
#[target_feature(enable = "avx2")]
pub(crate) fn gf8_mul<const ADD: bool>(x: &mut [u8], y: &[u8], t: &[[u8; 16]; 2]) {
    let t = gf8_tables(t);
    for (x, y) in x
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(y.as_chunks::<32>().0)
    {
        // SAFETY: the chunks are 32 bytes, read and written unaligned
        unsafe {
            let mut product = gf8_product(_mm256_loadu_si256(y.as_ptr().cast()), t);
            if ADD {
                product = _mm256_xor_si256(product, _mm256_loadu_si256(x.as_ptr().cast()));
            }
            _mm256_storeu_si256(x.as_mut_ptr().cast(), product);
        }
    }
}

/// 8-bit field butterfly in one pass, FFT: `x[] ^= y[] * m; y[] ^= x[]`,
/// IFFT: `y[] ^= x[]; x[] ^= y[] * m`. `t` as in [`gf8_mul`].
#[target_feature(enable = "avx2")]
pub(crate) fn gf8_butterfly<const FFT: bool>(x: &mut [u8], y: &mut [u8], t: &[[u8; 16]; 2]) {
    let t = gf8_tables(t);
    for (x, y) in x
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(y.as_chunks_mut::<32>().0)
    {
        // SAFETY: the chunks are 32 bytes, read and written unaligned
        unsafe {
            let mut xv = _mm256_loadu_si256(x.as_ptr().cast());
            let mut yv = _mm256_loadu_si256(y.as_ptr().cast());
            if FFT {
                xv = _mm256_xor_si256(xv, gf8_product(yv, t));
                yv = _mm256_xor_si256(yv, xv);
            } else {
                yv = _mm256_xor_si256(yv, xv);
                xv = _mm256_xor_si256(xv, gf8_product(yv, t));
            }
            _mm256_storeu_si256(x.as_mut_ptr().cast(), xv);
            _mm256_storeu_si256(y.as_mut_ptr().cast(), yv);
        }
    }
}

#[target_feature(enable = "avx2")]
fn gf8_tables(t: &[[u8; 16]; 2]) -> [__m256i; 2] {
    // SAFETY: each table is 16 bytes, read unaligned
    core::array::from_fn(|i| unsafe {
        _mm256_broadcastsi128_si256(_mm_loadu_si128(t[i].as_ptr().cast()))
    })
}

#[inline]
#[target_feature(enable = "avx2")]
fn gf8_product(v: __m256i, t: [__m256i; 2]) -> __m256i {
    let mask = _mm256_set1_epi8(0x0f);
    let lo = _mm256_shuffle_epi8(t[0], _mm256_and_si256(v, mask));
    let hi = _mm256_shuffle_epi8(t[1], _mm256_and_si256(_mm256_srli_epi64(v, 4), mask));
    _mm256_xor_si256(lo, hi)
}
