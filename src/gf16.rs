use std::array;
use std::sync::{LazyLock, OnceLock};

use crate::{fwht, Field};

const BITS: usize = 16;
/// Finite field order: Number of elements in the field
pub(crate) const ORDER: usize = 1 << BITS;
const MODULUS: u16 = u16::MAX;
const POLYNOMIAL: usize = 0x1002D;
const CANTOR_BASIS: [u16; BITS] = [
    0x0001, 0xACCA, 0x3C0E, 0x163E, 0xC582, 0xED2E, 0x914C, 0x4012, 0x6C98, 0x10D8, 0x6A72, 0xB900,
    0xFDB8, 0xFB34, 0xFF38, 0x991E,
];

static TABLES: LazyLock<Tables> = LazyLock::new(Tables::new);

/// 16-bit field. Each 64 bytes of a shard hold 32 elements, with the low bytes
/// of the elements in the first half and the high bytes in the second half.
pub(crate) struct Gf16;

impl Field for Gf16 {
    type Elem = u16;

    const MODULUS: u16 = MODULUS;

    fn fft_skew() -> &'static [u16] {
        &TABLES.fft_skew
    }

    fn log_walsh(n: usize) -> &'static [u16] {
        static FOLDED: [OnceLock<Vec<u16>>; BITS + 1] = [const { OnceLock::new() }; BITS + 1];
        FOLDED[n.trailing_zeros() as usize]
            .get_or_init(|| crate::fold::<Self>(&TABLES.log_walsh, n))
    }

    fn add_mod(a: u16, b: u16) -> u16 {
        add_mod(a, b)
    }

    fn sub_mod(a: u16, b: u16) -> u16 {
        let dif = (a as u32).wrapping_sub(b as u32);

        // Partial reduction step, allowing for MODULUS to be returned
        dif.wrapping_add(dif >> BITS) as u16
    }

    fn mul_mod(a: u16, b: u16) -> u16 {
        (a as u32 * b as u32 % MODULUS as u32) as u16
    }

    type Mul = &'static MulTables;

    /// Built on first use and kept, as the FFTs use the same multipliers for
    /// every call with the same amount of shards.
    fn prepare(log_m: u16) -> Self::Mul {
        static CACHE: [OnceLock<Box<MulTables>>; ORDER] = [const { OnceLock::new() }; ORDER];
        CACHE[log_m as usize].get_or_init(|| Box::new(MulTables::new(log_m)))
    }

    fn mul_add(x: &mut [u8], y: &[u8], m: &Self::Mul) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("gfni") {
            // SAFETY: avx2 and gfni are available
            return unsafe { crate::x86::gf16_mul_gfni::<true>(x, y, &m.affine) };
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: avx2 is available
            return unsafe { crate::x86::gf16_mul::<true>(x, y, &m.shuffle) };
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: neon is enabled on all aarch64 targets
        return unsafe { crate::aarch64::gf16_mul::<true>(x, y, &m.shuffle) };
        #[cfg(not(target_arch = "aarch64"))]
        mul_with(x, y, &m.bytes, |x, product| *x ^= product);
    }

    fn fft2(x: &mut [u8], y: &mut [u8], m: &Self::Mul) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("gfni") {
            // SAFETY: avx2 and gfni are available
            return unsafe { crate::x86::gf16_butterfly_gfni::<true>(x, y, &m.affine) };
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: avx2 is available
            return unsafe { crate::x86::gf16_butterfly::<true>(x, y, &m.shuffle) };
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: neon is enabled on all aarch64 targets
        return unsafe { crate::aarch64::gf16_butterfly::<true>(x, y, &m.shuffle) };
        #[cfg(not(target_arch = "aarch64"))]
        {
            Self::mul_add(x, y, m);
            crate::slice_xor(x, y);
        }
    }

    fn fft4(r: [&mut [u8]; 4], m: [Option<&Self::Mul>; 3]) {
        dit4::<true>(r, m);
    }

    fn ifft4(r: [&mut [u8]; 4], m: [Option<&Self::Mul>; 3]) {
        dit4::<false>(r, m);
    }

    fn ifft2(x: &mut [u8], y: &mut [u8], m: &Self::Mul) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("gfni") {
            // SAFETY: avx2 and gfni are available
            return unsafe { crate::x86::gf16_butterfly_gfni::<false>(x, y, &m.affine) };
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: avx2 is available
            return unsafe { crate::x86::gf16_butterfly::<false>(x, y, &m.shuffle) };
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: neon is enabled on all aarch64 targets
        return unsafe { crate::aarch64::gf16_butterfly::<false>(x, y, &m.shuffle) };
        #[cfg(not(target_arch = "aarch64"))]
        {
            crate::slice_xor(x, y);
            Self::mul_add(x, y, m);
        }
    }

    fn mul(out: &mut [u8], input: &[u8], m: &Self::Mul) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("gfni") {
            // SAFETY: avx2 and gfni are available
            return unsafe { crate::x86::gf16_mul_gfni::<false>(out, input, &m.affine) };
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: avx2 is available
            return unsafe { crate::x86::gf16_mul::<false>(out, input, &m.shuffle) };
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: neon is enabled on all aarch64 targets
        return unsafe { crate::aarch64::gf16_mul::<false>(out, input, &m.shuffle) };
        #[cfg(not(target_arch = "aarch64"))]
        mul_with(out, input, &m.bytes, |out, product| *out = product);
    }

    fn mul_once(out: &mut [u8], input: &[u8], log_m: u16) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("gfni") {
            // kept: reconstruct uses the same few error locator values for each erasure pattern
            static AFFINE: [OnceLock<[u64; 4]>; ORDER] = [const { OnceLock::new() }; ORDER];
            let affine =
                AFFINE[log_m as usize].get_or_init(|| bit_matrices(&nibble_products(log_m)));
            // SAFETY: avx2 and gfni are available
            return unsafe { crate::x86::gf16_mul_gfni::<false>(out, input, affine) };
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let shuffle = shuffle_tables(&nibble_products(log_m));
            // SAFETY: avx2 is available
            return unsafe { crate::x86::gf16_mul::<false>(out, input, &shuffle) };
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: neon is enabled on all aarch64 targets
        return unsafe {
            crate::aarch64::gf16_mul::<false>(out, input, &shuffle_tables(&nibble_products(log_m)))
        };
        #[cfg(not(target_arch = "aarch64"))]
        mul_bitsliced(out, input, log_m);
    }
}

/// [`Field::fft4`] / [`Field::ifft4`]. A missing multiplier is a multiplication by 0:
/// the butterfly is then only its xor.
fn dit4<const FFT: bool>(r: [&mut [u8]; 4], m: [Option<&&'static MulTables>; 3]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("gfni") {
        let m = m.map(|m| m.map_or(&[0; 4], |m| &m.affine));
        // SAFETY: avx512f and gfni are available
        return unsafe { crate::x86::gf16_dit4_avx512::<FFT>(r, m) };
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("gfni") {
        let m = m.map(|m| m.map_or(&[0; 4], |m| &m.affine));
        // SAFETY: avx2 and gfni are available
        return unsafe { crate::x86::gf16_dit4_gfni::<FFT>(r, m) };
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        let m = m.map(|m| m.map_or(&[[0; 16]; 8], |m| &m.shuffle));
        // SAFETY: avx2 is available
        return unsafe { crate::x86::gf16_dit4::<FFT>(r, m) };
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: neon is enabled on all aarch64 targets
    return unsafe {
        crate::aarch64::gf16_dit4::<FFT>(r, m.map(|m| m.map_or(&[[0; 16]; 8], |m| &m.shuffle)))
    };
    #[cfg(not(target_arch = "aarch64"))]
    crate::dit4_by_pairs::<Gf16, FFT>(r, m)
}

/// `out[] = input[] * exp(log_m)` bit-sliced: needs only the 16 products of the
/// basis elements, cheaper than building the byte tables for a single shard.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn mul_bitsliced(out: &mut [u8], input: &[u8], log_m: u16) {
    let tables = &*TABLES;
    let products: [[u8; 2]; BITS] =
        array::from_fn(|bit| mul_log(&tables.log, &tables.exp, 1 << bit, log_m).to_le_bytes());
    for (out, input) in out
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(input.as_chunks::<64>().0)
    {
        let (lo, hi) = out.split_at_mut(32);
        lo.fill(0);
        hi.fill(0);
        for (half, products) in products.as_chunks::<8>().0.iter().enumerate() {
            let input = &input[half * 32..][..32];
            for (bit, &[p_lo, p_hi]) in products.iter().enumerate() {
                for ((lo, hi), &input) in lo.iter_mut().zip(hi.iter_mut()).zip(input) {
                    let set = 0u8.wrapping_sub((input >> bit) & 1);
                    *lo ^= p_lo & set;
                    *hi ^= p_hi & set;
                }
            }
        }
    }
}

/// Applies `op` to each byte of `out` and the matching byte of `input[] * t`.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn mul_with(out: &mut [u8], input: &[u8], t: &[[u16; 256]; 2], op: impl Fn(&mut u8, u8)) {
    for (out, input) in out
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(input.as_chunks::<64>().0)
    {
        let (in_lo, in_hi) = input.split_at(32);
        let mut products = [0u16; 32];
        for ((p, &lo), &hi) in products.iter_mut().zip(in_lo).zip(in_hi) {
            *p = t[0][lo as usize] ^ t[1][hi as usize];
        }

        // apart from the lookups, so that this vectorizes
        let (out_lo, out_hi) = out.split_at_mut(32);
        for ((lo, hi), p) in out_lo.iter_mut().zip(out_hi).zip(products) {
            let [p_lo, p_hi] = p.to_le_bytes();
            op(lo, p_lo);
            op(hi, p_hi);
        }
    }
}

/// The ways to multiply by one constant.
pub(crate) struct MulTables {
    /// `bytes[j][v]` is `(v << 8j) * exp(log_m)`.
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    bytes: [[u16; 256]; 2],
    /// Low and high bytes of the nibble products, see [`shuffle_tables`].
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "aarch64")),
        allow(dead_code)
    )]
    shuffle: [[u8; 16]; 8],
    /// Bit matrices, see [`bit_matrices`].
    #[cfg(target_arch = "x86_64")]
    affine: [u64; 4],
}

impl MulTables {
    fn new(log_m: u16) -> Self {
        let nibbles = nibble_products(log_m);

        // Multiplying by a constant is linear over GF(2), so a product is the xor
        // of the products of the element's two bytes, or four nibbles.
        let mut bytes = [[0u16; 256]; 2];
        for (t, [lo, hi]) in bytes.iter_mut().zip([[0, 1], [2, 3]]) {
            for (row, &hi) in t.as_chunks_mut::<16>().0.iter_mut().zip(&nibbles[hi]) {
                for (entry, &lo) in row.iter_mut().zip(&nibbles[lo]) {
                    *entry = lo ^ hi;
                }
            }
        }

        MulTables {
            bytes,
            shuffle: shuffle_tables(&nibbles),
            #[cfg(target_arch = "x86_64")]
            affine: bit_matrices(&nibbles),
        }
    }
}

/// `n[j][v]` is `(v << 4j) * exp(log_m)`.
fn nibble_products(log_m: u16) -> [[u16; 16]; 4] {
    let tables = &*TABLES;
    let mut nibbles = [[0u16; 16]; 4];
    for (j, n) in nibbles.iter_mut().enumerate() {
        for bit in 0..4 {
            let product = mul_log(&tables.log, &tables.exp, 1 << (4 * j + bit), log_m);
            let low = 1 << bit;
            for v in low..2 * low {
                n[v] = n[v - low] ^ product;
            }
        }
    }
    nibbles
}

/// `a[2i + j]` is the bit matrix mapping byte `i` of an element to byte `j` of its product.
#[cfg(target_arch = "x86_64")]
fn bit_matrices(nibbles: &[[u16; 16]; 4]) -> [u64; 4] {
    array::from_fn(|ij| {
        let (i, j) = (ij / 2, ij % 2);
        crate::x86::bit_matrix(array::from_fn(|k| {
            let bit = 8 * i + k;
            nibbles[bit / 4][1 << (bit % 4)].to_le_bytes()[j]
        }))
    })
}

/// `t[2j]` and `t[2j + 1]` are the low and high bytes of `n[j]`, for byte shuffles.
fn shuffle_tables(nibbles: &[[u16; 16]; 4]) -> [[u8; 16]; 8] {
    array::from_fn(|i| array::from_fn(|v| nibbles[i / 2][v].to_le_bytes()[i % 2]))
}

struct Tables {
    log: Vec<u16>,
    exp: Vec<u16>,
    fft_skew: Vec<u16>,
    log_walsh: Vec<u16>,
}

impl Tables {
    fn new() -> Self {
        let mut log = vec![0u16; ORDER];
        let mut exp = vec![0u16; ORDER];

        // generate field group with LFSR
        let mut state = 1;
        for i in 0..MODULUS {
            exp[state] = i;
            state <<= 1;
            if state >= ORDER {
                state ^= POLYNOMIAL;
            }
        }
        exp[0] = MODULUS;

        // convert to Cantor basis
        for (i, basis) in CANTOR_BASIS.iter().enumerate() {
            let width = 1 << i;
            for j in 0..width {
                log[j + width] = log[j] ^ basis;
            }
        }
        for log in log.iter_mut() {
            *log = exp[*log as usize];
        }

        // generate exponent table from logarithm table
        for (i, &log) in log.iter().enumerate() {
            exp[log as usize] = i as u16;
        }
        // note: handles modulus wrap around with LUT
        exp[MODULUS as usize] = exp[0];

        let mut temp: [u16; BITS - 1] = array::from_fn(|n| 1 << (n + 1));
        let mut fft_skew = vec![0u16; MODULUS as usize];

        for n in 0..BITS - 1 {
            let step = 1 << (n + 1);
            let start = (1 << n) - 1;
            fft_skew[start] = 0;

            #[allow(clippy::needless_range_loop)]
            for i in n..BITS - 1 {
                let s = 1 << (i + 1);

                for j in (start..s).step_by(step) {
                    fft_skew[j + s] = fft_skew[j] ^ temp[i];
                }
            }

            let mul = mul_log(&log, &exp, temp[n], log[(temp[n] ^ 1) as usize]);
            temp[n] = MODULUS - log[mul as usize];

            for i in n + 1..BITS - 1 {
                let sum = add_mod(log[(temp[i] ^ 1) as usize], temp[n]);
                temp[i] = mul_log(&log, &exp, temp[i], sum);
            }
        }
        for skew in fft_skew.iter_mut() {
            *skew = log[*skew as usize];
        }

        let mut log_walsh = log.clone();
        log_walsh[0] = 0;
        fwht::<Gf16>(&mut log_walsh, ORDER, ORDER);

        Self {
            log,
            exp,
            fft_skew,
            log_walsh,
        }
    }
}

// z = x + y (mod MODULUS)
const fn add_mod(a: u16, b: u16) -> u16 {
    let sum = a as u32 + b as u32;

    // Partial reduction step, allowing for MODULUS to be returned
    (sum + (sum >> BITS)) as u16
}

// a * exp(log_b)
#[inline]
fn mul_log(log: &[u16], exp: &[u16], a: u16, log_b: u16) -> u16 {
    if a == 0 {
        0
    } else {
        exp[add_mod(log[a as usize], log_b) as usize]
    }
}

#[cfg(test)]
mod tests {
    use rand::{rngs::StdRng, RngCore, SeedableRng};

    use super::*;

    /// `x[] ^ y[] * m` with the scalar byte tables.
    fn ix_or(x: &[u8], y: &[u8], m: &MulTables) -> Vec<u8> {
        let mut x = x.to_vec();
        mul_with(&mut x, y, &m.bytes, |x, p| *x ^= p);
        x
    }

    #[test]
    fn dit4_matches_pairs() {
        let muls: Vec<_> = std::iter::once(None)
            .chain(
                (0..=MODULUS)
                    .step_by(1997)
                    .map(|log_m| Some(Gf16::prepare(log_m))),
            )
            .collect();
        crate::tests::check_dit4::<Gf16>(
            &muls,
            |fft, r, m| {
                if fft {
                    Gf16::fft4(r, m)
                } else {
                    Gf16::ifft4(r, m)
                }
            },
            "fft4",
        );

        // avx2 gfni kernel, also where the avx512 one is used
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("gfni") {
            crate::tests::check_dit4::<Gf16>(
                &muls,
                |fft, r, m| {
                    let a = m.map(|m| m.map_or(&[0; 4], |m| &m.affine));
                    // SAFETY: avx2 and gfni are available
                    unsafe {
                        if fft {
                            crate::x86::gf16_dit4_gfni::<true>(r, a)
                        } else {
                            crate::x86::gf16_dit4_gfni::<false>(r, a)
                        }
                    }
                },
                "gfni",
            );
        }

        // avx2 kernels, also where gfni ones are used
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let zero = [[0; 16]; 8];
            crate::tests::check_dit4::<Gf16>(
                &muls,
                |fft, r, m| {
                    let t = m.map(|m| m.map_or(&zero, |m| &m.shuffle));
                    // SAFETY: avx2 is available
                    unsafe {
                        if fft {
                            crate::x86::gf16_dit4::<true>(r, t)
                        } else {
                            crate::x86::gf16_dit4::<false>(r, t)
                        }
                    }
                },
                "avx2",
            );
        }
    }

    /// The kernels used on this machine against the scalar byte tables and bit slicing.
    #[test]
    fn kernels_match_scalar() {
        let mut rng = StdRng::seed_from_u64(0);
        let mut x = vec![0u8; 512];
        let mut y = vec![0u8; 512];
        for log_m in (0..MODULUS).step_by(97).chain([1, MODULUS - 1, MODULUS]) {
            rng.fill_bytes(&mut x);
            rng.fill_bytes(&mut y);
            let m = Gf16::prepare(log_m);

            let mut expected = x.clone();
            mul_with(&mut expected, &y, &m.bytes, |x, p| *x ^= p);
            let mut got = x.clone();
            Gf16::mul_add(&mut got, &y, &m);
            assert_eq!(got, expected, "mul_add {log_m}");

            mul_with(&mut expected, &y, &m.bytes, |x, p| *x = p);
            Gf16::mul(&mut got, &y, &m);
            assert_eq!(got, expected, "mul {log_m}");
            got.fill(0);
            Gf16::mul_once(&mut got, &y, log_m);
            assert_eq!(got, expected, "mul_once {log_m}");
            got.fill(0);
            mul_bitsliced(&mut got, &y, log_m);
            assert_eq!(got, expected, "mul_bitsliced {log_m}");

            let (mut gx, mut gy) = (x.clone(), y.clone());
            Gf16::fft2(&mut gx, &mut gy, &m);
            let mut fx = x.clone();
            mul_with(&mut fx, &y, &m.bytes, |x, p| *x ^= p);
            let fy: Vec<u8> = y.iter().zip(&fx).map(|(y, x)| y ^ x).collect();
            assert_eq!((&gx, &gy), (&fx, &fy), "fft2 {log_m}");

            let (mut gx, mut gy) = (x.clone(), y.clone());
            Gf16::ifft2(&mut gx, &mut gy, &m);
            let iy: Vec<u8> = y.iter().zip(&x).map(|(y, x)| y ^ x).collect();
            let mut ix = x.clone();
            mul_with(&mut ix, &iy, &m.bytes, |x, p| *x ^= p);
            assert_eq!((&gx, &gy), (&ix, &iy), "ifft2 {log_m}");

            // avx2 kernels, also where gfni ones are used
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                use crate::x86::{gf16_butterfly, gf16_mul};
                let mut got = x.clone();
                // SAFETY: avx2 is available
                unsafe { gf16_mul::<true>(&mut got, &y, &m.shuffle) };
                assert_eq!(got, ix_or(&x, &y, m), "avx2 mul_add {log_m}");
                let (mut gx, mut gy) = (x.clone(), y.clone());
                // SAFETY: avx2 is available
                unsafe { gf16_butterfly::<true>(&mut gx, &mut gy, &m.shuffle) };
                assert_eq!((&gx, &gy), (&fx, &fy), "avx2 fft2 {log_m}");
                let (mut gx, mut gy) = (x.clone(), y.clone());
                // SAFETY: avx2 is available
                unsafe { gf16_butterfly::<false>(&mut gx, &mut gy, &m.shuffle) };
                assert_eq!((&gx, &gy), (&ix, &iy), "avx2 ifft2 {log_m}");
            }
        }
    }
}
