//! x86_64 kernels, called only after runtime feature detection.
//!
//! Multiplying by a constant is linear over GF(2), so a product is the xor of the
//! products of an element's nibbles, looked up with byte shuffles (avx2), or a bit
//! matrix applied to each byte (gfni).

use core::arch::x86_64::*;

/// 16-bit field: `x[] ^= y[] * m` if `ADD`, else `x[] = y[] * m`.
///
/// `t[2 * j]` and `t[2 * j + 1]` are the low and high bytes of the products of
/// the 16 values of the element's nibble `j`.
#[target_feature(enable = "avx2")]
pub(crate) fn gf16_mul<const ADD: bool>(x: &mut [u8], y: &[u8], t: &[[u8; 16]; 8]) {
    let t = broadcast(t);
    gf16_mul_loop::<ADD>(x, y, |lo, hi| gf16_shuffle(lo, hi, &t));
}

/// 16-bit field butterfly in one pass, FFT: `x[] ^= y[] * m; y[] ^= x[]`,
/// IFFT: `y[] ^= x[]; x[] ^= y[] * m`. `t` as in [`gf16_mul`].
#[target_feature(enable = "avx2")]
pub(crate) fn gf16_butterfly<const FFT: bool>(x: &mut [u8], y: &mut [u8], t: &[[u8; 16]; 8]) {
    let t = broadcast(t);
    gf16_butterfly_loop::<FFT>(x, y, |lo, hi| gf16_shuffle(lo, hi, &t));
}

/// [`gf16_mul`] with bit matrices: `a[2 * i + j]` maps input byte `i` to output byte `j`.
#[target_feature(enable = "avx2,gfni")]
pub(crate) fn gf16_mul_gfni<const ADD: bool>(x: &mut [u8], y: &[u8], a: &[u64; 4]) {
    let a = splat(a);
    gf16_mul_loop::<ADD>(x, y, |lo, hi| gf16_affine(lo, hi, &a));
}

/// [`gf16_butterfly`] with bit matrices as in [`gf16_mul_gfni`].
#[target_feature(enable = "avx2,gfni")]
pub(crate) fn gf16_butterfly_gfni<const FFT: bool>(x: &mut [u8], y: &mut [u8], a: &[u64; 4]) {
    let a = splat(a);
    gf16_butterfly_loop::<FFT>(x, y, |lo, hi| gf16_affine(lo, hi, &a));
}

/// 8-bit field: `x[] ^= y[] * m` if `ADD`, else `x[] = y[] * m`.
///
/// `t[0]` and `t[1]` are the products of the 16 values of the low and high nibble.
#[target_feature(enable = "avx2")]
pub(crate) fn gf8_mul<const ADD: bool>(x: &mut [u8], y: &[u8], t: &[[u8; 16]; 2]) {
    let t = broadcast(t);
    gf8_mul_loop::<ADD>(x, y, |v| gf8_shuffle(v, &t));
}

/// 8-bit field butterfly in one pass, as [`gf16_butterfly`]. `t` as in [`gf8_mul`].
#[target_feature(enable = "avx2")]
pub(crate) fn gf8_butterfly<const FFT: bool>(x: &mut [u8], y: &mut [u8], t: &[[u8; 16]; 2]) {
    let t = broadcast(t);
    gf8_butterfly_loop::<FFT>(x, y, |v| gf8_shuffle(v, &t));
}

/// [`gf8_mul`] with the bit matrix `a` of the multiplication.
#[target_feature(enable = "avx2,gfni")]
pub(crate) fn gf8_mul_gfni<const ADD: bool>(x: &mut [u8], y: &[u8], a: u64) {
    let a = _mm256_set1_epi64x(a as i64);
    gf8_mul_loop::<ADD>(x, y, |v| _mm256_gf2p8affine_epi64_epi8::<0>(v, a));
}

/// [`gf8_butterfly`] with the bit matrix `a` of the multiplication.
#[target_feature(enable = "avx2,gfni")]
pub(crate) fn gf8_butterfly_gfni<const FFT: bool>(x: &mut [u8], y: &mut [u8], a: u64) {
    let a = _mm256_set1_epi64x(a as i64);
    gf8_butterfly_loop::<FFT>(x, y, |v| _mm256_gf2p8affine_epi64_epi8::<0>(v, a));
}

/// `output[] ^= input[]`, the plain loop compiled with avx2.
#[target_feature(enable = "avx2")]
pub(crate) fn xor(input: &[u8], output: &mut [u8]) {
    for (out, inp) in output.iter_mut().zip(input) {
        *out ^= inp;
    }
}

/// The bit matrix for `vgf2p8affineqb` of the linear map with these images of the
/// bits `1 << k`: row `i` (byte `7 - i`) has bit `k` set if image `k` has bit `i`.
pub(crate) fn bit_matrix(images: [u8; 8]) -> u64 {
    // transpose the 8x8 bits with image k in byte k, then reverse the rows
    let mut x = u64::from_le_bytes(images);
    let t = (x ^ (x >> 7)) & 0x00aa_00aa_00aa_00aa;
    x ^= t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_cccc_0000_cccc;
    x ^= t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_f0f0_f0f0;
    x ^= t ^ (t << 28);
    x.swap_bytes()
}

/// 64 byte blocks of 32 elements, low bytes in the first and high bytes in the second half.
#[inline]
#[target_feature(enable = "avx2")]
fn gf16_mul_loop<const ADD: bool>(
    x: &mut [u8],
    y: &[u8],
    product: impl Fn(__m256i, __m256i) -> [__m256i; 2],
) {
    for (x, y) in x
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(y.as_chunks::<64>().0)
    {
        // SAFETY: the chunks are 64 bytes, read and written unaligned as two halves of 32
        unsafe {
            let y = [y.as_ptr(), y.as_ptr().add(32)].map(|p| _mm256_loadu_si256(p.cast()));
            let x = [x.as_mut_ptr(), x.as_mut_ptr().add(32)].map(|p| p.cast::<__m256i>());
            let mut p = product(y[0], y[1]);
            if ADD {
                p = [0, 1].map(|i| _mm256_xor_si256(p[i], _mm256_loadu_si256(x[i])));
            }
            _mm256_storeu_si256(x[0], p[0]);
            _mm256_storeu_si256(x[1], p[1]);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn gf16_butterfly_loop<const FFT: bool>(
    x: &mut [u8],
    y: &mut [u8],
    product: impl Fn(__m256i, __m256i) -> [__m256i; 2],
) {
    for (x, y) in x
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(y.as_chunks_mut::<64>().0)
    {
        // SAFETY: the chunks are 64 bytes, read and written unaligned as two halves of 32
        unsafe {
            let x = [x.as_mut_ptr(), x.as_mut_ptr().add(32)].map(|p| p.cast::<__m256i>());
            let y = [y.as_mut_ptr(), y.as_mut_ptr().add(32)].map(|p| p.cast::<__m256i>());
            let mut xv = x.map(|p| _mm256_loadu_si256(p));
            let mut yv = y.map(|p| _mm256_loadu_si256(p));
            if FFT {
                let p = product(yv[0], yv[1]);
                xv = [0, 1].map(|i| _mm256_xor_si256(xv[i], p[i]));
                yv = [0, 1].map(|i| _mm256_xor_si256(yv[i], xv[i]));
            } else {
                yv = [0, 1].map(|i| _mm256_xor_si256(yv[i], xv[i]));
                let p = product(yv[0], yv[1]);
                xv = [0, 1].map(|i| _mm256_xor_si256(xv[i], p[i]));
            }
            for i in 0..2 {
                _mm256_storeu_si256(x[i], xv[i]);
                _mm256_storeu_si256(y[i], yv[i]);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn gf8_mul_loop<const ADD: bool>(x: &mut [u8], y: &[u8], product: impl Fn(__m256i) -> __m256i) {
    for (x, y) in x
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(y.as_chunks::<32>().0)
    {
        // SAFETY: the chunks are 32 bytes, read and written unaligned
        unsafe {
            let mut p = product(_mm256_loadu_si256(y.as_ptr().cast()));
            if ADD {
                p = _mm256_xor_si256(p, _mm256_loadu_si256(x.as_ptr().cast()));
            }
            _mm256_storeu_si256(x.as_mut_ptr().cast(), p);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn gf8_butterfly_loop<const FFT: bool>(
    x: &mut [u8],
    y: &mut [u8],
    product: impl Fn(__m256i) -> __m256i,
) {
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
                xv = _mm256_xor_si256(xv, product(yv));
                yv = _mm256_xor_si256(yv, xv);
            } else {
                yv = _mm256_xor_si256(yv, xv);
                xv = _mm256_xor_si256(xv, product(yv));
            }
            _mm256_storeu_si256(x.as_mut_ptr().cast(), xv);
            _mm256_storeu_si256(y.as_mut_ptr().cast(), yv);
        }
    }
}

/// 16 byte tables repeated in both 128 bit lanes, for byte shuffles.
///
/// Written without closures: a closure doesn't inherit `avx2`, and its intrinsics then
/// become calls.
#[inline]
#[target_feature(enable = "avx2")]
fn broadcast<const N: usize>(t: &[[u8; 16]; N]) -> [__m256i; N] {
    let mut v = [_mm256_setzero_si256(); N];
    for (v, t) in v.iter_mut().zip(t) {
        // SAFETY: each table is 16 bytes, read unaligned
        *v = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(t.as_ptr().cast()) });
    }
    v
}

/// Each bit matrix in all four 64 bit lanes, without closures as [`broadcast`].
#[inline]
#[target_feature(enable = "avx2")]
fn splat(a: &[u64; 4]) -> [__m256i; 4] {
    let mut v = [_mm256_setzero_si256(); 4];
    for (v, &a) in v.iter_mut().zip(a) {
        *v = _mm256_set1_epi64x(a as i64);
    }
    v
}

/// Low and high bytes of the products of 32 elements, by nibble shuffles.
#[inline]
#[target_feature(enable = "avx2")]
fn gf16_shuffle(lo: __m256i, hi: __m256i, t: &[__m256i; 8]) -> [__m256i; 2] {
    let mask = _mm256_set1_epi8(0x0f);
    let nibbles = [
        _mm256_and_si256(lo, mask),
        _mm256_and_si256(_mm256_srli_epi64(lo, 4), mask),
        _mm256_and_si256(hi, mask),
        _mm256_and_si256(_mm256_srli_epi64(hi, 4), mask),
    ];
    let mut product = [_mm256_setzero_si256(); 2];
    for (j, nibble) in nibbles.into_iter().enumerate() {
        for (i, product) in product.iter_mut().enumerate() {
            *product = _mm256_xor_si256(*product, _mm256_shuffle_epi8(t[2 * j + i], nibble));
        }
    }
    product
}

/// Low and high bytes of the products of 32 elements, by bit matrices.
#[inline]
#[target_feature(enable = "avx2,gfni")]
fn gf16_affine(lo: __m256i, hi: __m256i, a: &[__m256i; 4]) -> [__m256i; 2] {
    [0, 1].map(|j| {
        _mm256_xor_si256(
            _mm256_gf2p8affine_epi64_epi8::<0>(lo, a[j]),
            _mm256_gf2p8affine_epi64_epi8::<0>(hi, a[2 + j]),
        )
    })
}

#[inline]
#[target_feature(enable = "avx2")]
fn gf8_shuffle(v: __m256i, t: &[__m256i; 2]) -> __m256i {
    let mask = _mm256_set1_epi8(0x0f);
    let lo = _mm256_shuffle_epi8(t[0], _mm256_and_si256(v, mask));
    let hi = _mm256_shuffle_epi8(t[1], _mm256_and_si256(_mm256_srli_epi64(v, 4), mask));
    _mm256_xor_si256(lo, hi)
}

/// 16-bit field: two FFT (`FFT`) or IFFT layers over the 4 rows `r` in one pass, as
/// `Field::fft4`. `t` are the tables of `[m01, m23, m02]` as in [`gf16_mul`].
#[target_feature(enable = "avx2")]
pub(crate) fn gf16_dit4<const FFT: bool>(r: [&mut [u8]; 4], t: [&[[u8; 16]; 8]; 3]) {
    let t = [broadcast(t[0]), broadcast(t[1]), broadcast(t[2])];
    dit4_loop::<FFT, 2>(r, |i, [lo, hi]| gf16_shuffle(lo, hi, &t[i]));
}

/// [`gf16_dit4`] with the bit matrices of `[m01, m23, m02]` as in [`gf16_mul_gfni`].
#[target_feature(enable = "avx2,gfni")]
pub(crate) fn gf16_dit4_gfni<const FFT: bool>(r: [&mut [u8]; 4], a: [&[u64; 4]; 3]) {
    let a = [splat(a[0]), splat(a[1]), splat(a[2])];
    dit4_loop::<FFT, 2>(r, |i, [lo, hi]| gf16_affine(lo, hi, &a[i]));
}

/// 8-bit field: [`gf16_dit4`] with the tables of `[m01, m23, m02]` as in [`gf8_mul`].
#[target_feature(enable = "avx2")]
pub(crate) fn gf8_dit4<const FFT: bool>(r: [&mut [u8]; 4], t: [&[[u8; 16]; 2]; 3]) {
    let t = [broadcast(t[0]), broadcast(t[1]), broadcast(t[2])];
    dit4_loop::<FFT, 1>(r, |i, [v]| [gf8_shuffle(v, &t[i])]);
}

/// [`gf8_dit4`] with the bit matrices of `[m01, m23, m02]`.
#[target_feature(enable = "avx2,gfni")]
pub(crate) fn gf8_dit4_gfni<const FFT: bool>(r: [&mut [u8]; 4], a: [u64; 3]) {
    let a = [
        _mm256_set1_epi64x(a[0] as i64),
        _mm256_set1_epi64x(a[1] as i64),
        _mm256_set1_epi64x(a[2] as i64),
    ];
    dit4_loop::<FFT, 1>(r, |i, [v]| [_mm256_gf2p8affine_epi64_epi8::<0>(v, a[i])]);
}

/// Blocks of `W` vectors of each of the 4 rows are loaded once, go through both layers
/// in registers and are stored once. `product(i, v)` multiplies by multiplier `i` of
/// `[m01, m23, m02]`.
#[inline]
#[target_feature(enable = "avx2")]
fn dit4_loop<const FFT: bool, const W: usize>(
    r: [&mut [u8]; 4],
    product: impl Fn(usize, [__m256i; W]) -> [__m256i; W],
) {
    let blocks = r.iter().map(|r| r.len()).min().unwrap_or(0) / (32 * W);
    let p = r.map(|r| r.as_mut_ptr());
    let xor =
        |a: [__m256i; W], b: [__m256i; W]| core::array::from_fn(|k| _mm256_xor_si256(a[k], b[k]));
    let butterfly = |v: &mut [[__m256i; W]; 4], x: usize, y: usize, m: usize| {
        if FFT {
            v[x] = xor(v[x], product(m, v[y]));
            v[y] = xor(v[y], v[x]);
        } else {
            v[y] = xor(v[y], v[x]);
            v[x] = xor(v[x], product(m, v[y]));
        }
    };
    for b in 0..blocks {
        // SAFETY: each row has at least `blocks` blocks of 32 * W bytes, read and written
        // unaligned; the rows don't overlap
        unsafe {
            let at = |row: usize, k: usize| p[row].add(32 * (W * b + k)).cast::<__m256i>();
            let mut v: [[__m256i; W]; 4] = core::array::from_fn(|row| {
                core::array::from_fn(|k| _mm256_loadu_si256(at(row, k)))
            });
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
            for (row, v) in v.iter().enumerate() {
                for (k, &v) in v.iter().enumerate() {
                    _mm256_storeu_si256(at(row, k), v);
                }
            }
        }
    }
}

/// [`gf16_dit4_gfni`] with 512 bit vectors: a vector holds a whole 64 byte block, low
/// bytes in its lower and high bytes in its upper half, so a product is two bit matrix
/// multiplications, of the block and of its halves swapped, with a matrix per half.
#[target_feature(enable = "avx512f,gfni")]
pub(crate) fn gf16_dit4_avx512<const FFT: bool>(r: [&mut [u8]; 4], a: [&[u64; 4]; 3]) {
    // `a[2i + j]` maps input byte i to output byte j: the same half takes a[0] / a[3],
    // the swapped one a[2] / a[1]
    let same = |a: &[u64; 4]| {
        _mm512_set_epi64(
            a[3] as i64,
            a[3] as i64,
            a[3] as i64,
            a[3] as i64,
            a[0] as i64,
            a[0] as i64,
            a[0] as i64,
            a[0] as i64,
        )
    };
    let swapped = |a: &[u64; 4]| {
        _mm512_set_epi64(
            a[1] as i64,
            a[1] as i64,
            a[1] as i64,
            a[1] as i64,
            a[2] as i64,
            a[2] as i64,
            a[2] as i64,
            a[2] as i64,
        )
    };
    let m = [
        [same(a[0]), swapped(a[0])],
        [same(a[1]), swapped(a[1])],
        [same(a[2]), swapped(a[2])],
    ];
    let product = |i: usize, v: __m512i| {
        let s = _mm512_shuffle_i64x2::<0x4e>(v, v);
        _mm512_xor_si512(
            _mm512_gf2p8affine_epi64_epi8::<0>(v, m[i][0]),
            _mm512_gf2p8affine_epi64_epi8::<0>(s, m[i][1]),
        )
    };
    let butterfly = |v: &mut [__m512i; 4], x: usize, y: usize, m: usize| {
        if FFT {
            v[x] = _mm512_xor_si512(v[x], product(m, v[y]));
            v[y] = _mm512_xor_si512(v[y], v[x]);
        } else {
            v[y] = _mm512_xor_si512(v[y], v[x]);
            v[x] = _mm512_xor_si512(v[x], product(m, v[y]));
        }
    };
    let blocks = r.iter().map(|r| r.len()).min().unwrap_or(0) / 64;
    let p = r.map(|r| r.as_mut_ptr());
    for b in 0..blocks {
        // SAFETY: each row has at least `blocks` blocks of 64 bytes, read and written
        // unaligned; the rows don't overlap
        unsafe {
            let at = |row: usize| p[row].add(64 * b).cast::<__m512i>();
            let mut v = [
                _mm512_loadu_si512(at(0)),
                _mm512_loadu_si512(at(1)),
                _mm512_loadu_si512(at(2)),
                _mm512_loadu_si512(at(3)),
            ];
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
            for (row, v) in v.into_iter().enumerate() {
                _mm512_storeu_si512(at(row), v);
            }
        }
    }
}
