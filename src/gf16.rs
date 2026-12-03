use std::array;
use std::sync::LazyLock;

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
#[derive(Debug, Clone, Copy)]
pub struct Gf16;

impl Field for Gf16 {
    type Elem = u16;

    const ORDER: usize = ORDER;
    const MODULUS: u16 = MODULUS;

    fn fft_skew() -> &'static [u16] {
        &TABLES.fft_skew
    }

    fn log_walsh() -> &'static [u16] {
        &TABLES.log_walsh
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

    /// `m[j][v]` is `(v << 8j) * exp(log_m)`. Multiplying by a constant is linear over
    /// GF(2), so a product is the xor of the products of the element's two bytes.
    type Mul = [[u16; 256]; 2];

    fn prepare(log_m: u16) -> Self::Mul {
        let tables = &*TABLES;
        // products of the 4 nibbles of an element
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

        let mut m = [[0u16; 256]; 2];
        for (table, [lo_nib, hi_nib]) in m.iter_mut().zip([[0, 1], [2, 3]]) {
            for (row, &hi) in table.chunks_exact_mut(16).zip(&nibbles[hi_nib]) {
                for (entry, &lo) in row.iter_mut().zip(&nibbles[lo_nib]) {
                    *entry = lo ^ hi;
                }
            }
        }
        m
    }

    fn mul_add(x: &mut [u8], y: &[u8], m: &Self::Mul) {
        mul_with(x, y, m, |x, product| *x ^= product);
    }

    fn mul(out: &mut [u8], input: &[u8], m: &Self::Mul) {
        mul_with(out, input, m, |out, product| *out = product);
    }

    /// Bit-sliced: needs only the 16 products of the basis elements, cheaper than
    /// building the byte tables for a single shard.
    fn mul_once(out: &mut [u8], input: &[u8], log_m: u16) {
        let tables = &*TABLES;
        let products: [[u8; 2]; BITS] =
            array::from_fn(|bit| mul_log(&tables.log, &tables.exp, 1 << bit, log_m).to_le_bytes());
        for (out, input) in out.chunks_exact_mut(64).zip(input.chunks_exact(64)) {
            let (lo, hi) = out.split_at_mut(32);
            lo.fill(0);
            hi.fill(0);
            for (half, products) in products.chunks_exact(8).enumerate() {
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
}

/// Applies `op` to each byte of `out` and the matching byte of the products of
/// `input[]` looked up in `t`.
fn mul_with(out: &mut [u8], input: &[u8], t: &[[u16; 256]; 2], op: impl Fn(&mut u8, u8)) {
    debug_assert!(out.len() == input.len() && out.len() % 64 == 0);
    for (out, input) in out.chunks_exact_mut(64).zip(input.chunks_exact(64)) {
        let (in_lo, in_hi) = input.split_at(32);
        let mut products = [0u16; 32];
        for ((p, &lo), &hi) in products.iter_mut().zip(in_lo).zip(in_hi) {
            *p = t[0][lo as usize] ^ t[1][hi as usize];
        }

        // Split the products into bytes in a separate pass: without the table lookups
        // this loop vectorizes.
        let (out_lo, out_hi) = out.split_at_mut(32);
        for ((lo, hi), p) in out_lo.iter_mut().zip(out_hi).zip(products) {
            let [p_lo, p_hi] = p.to_le_bytes();
            op(lo, p_lo);
            op(hi, p_hi);
        }
    }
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
    use rand::{rngs::StdRng, Rng, RngCore, SeedableRng};

    use super::*;

    // a * b, for b != 0
    fn mul(a: u16, b: u16) -> u16 {
        mul_log(&TABLES.log, &TABLES.exp, a, TABLES.log[b as usize])
    }

    // converts the element from the Cantor basis to the polynomial one
    fn to_poly(x: u16) -> u16 {
        (0..BITS)
            .filter(|i| x >> i & 1 == 1)
            .fold(0, |acc, i| acc ^ CANTOR_BASIS[i])
    }

    // carry-less multiplication modulo POLYNOMIAL
    fn poly_mul(a: u16, b: u16) -> u16 {
        let mut a = a as usize;
        let mut product = 0;
        for i in 0..BITS {
            if b >> i & 1 == 1 {
                product ^= a;
            }
            a <<= 1;
            if a >= ORDER {
                a ^= POLYNOMIAL;
            }
        }
        product as u16
    }

    #[test]
    fn mul_matches_polynomial_multiplication() {
        let multipliers = (0..BITS)
            .map(|i| 1 << i)
            .chain(CANTOR_BASIS)
            .chain([3, 0x00FF, 0x0100, 0x1234, 0x318A, 0xFFFE, 0xFFFF]);

        for b in multipliers {
            for a in 0..=u16::MAX {
                assert_eq!(
                    to_poly(mul(a, b)),
                    poly_mul(to_poly(a), to_poly(b)),
                    "{a} * {b}"
                );
            }
        }
    }

    /// The kernels against multiplying element by element with `mul_log`, for edge
    /// and random multipliers, over input with every byte value in both halves.
    #[test]
    fn kernels_match_mul_log() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut logs = vec![0, 1, 2, 0x5a5a, MODULUS - 1, MODULUS];
        logs.extend((0..300).map(|_| rng.random::<u16>()));

        let mut input = vec![0u8; 64 * 64];
        rng.fill_bytes(&mut input);
        for (k, chunk) in input.chunks_exact_mut(64).enumerate() {
            for j in 0..32 {
                chunk[j] = (k * 32 + j) as u8;
                chunk[32 + j] = (k * 32 + j + 7) as u8;
            }
        }

        for log_m in logs {
            let mut expected = vec![0u8; input.len()];
            for (out, input) in expected.chunks_exact_mut(64).zip(input.chunks_exact(64)) {
                for i in 0..32 {
                    let elem = u16::from_le_bytes([input[i], input[32 + i]]);
                    let [lo, hi] = mul_log(&TABLES.log, &TABLES.exp, elem, log_m).to_le_bytes();
                    out[i] = lo;
                    out[32 + i] = hi;
                }
            }

            let m = Gf16::prepare(log_m);
            let mut out = vec![0u8; input.len()];
            Gf16::mul(&mut out, &input, &m);
            assert_eq!(out, expected, "log_m={log_m}");

            let mut acc = vec![0x3Cu8; input.len()];
            Gf16::mul_add(&mut acc, &input, &m);
            for (&a, &product) in acc.iter().zip(&expected) {
                assert_eq!(a, 0x3C ^ product, "log_m={log_m}");
            }
        }
    }

    #[test]
    fn mul_known_value() {
        // from rsema1d of lumina, where it comes from the Go implementation
        assert_eq!(mul(0x0100, 0x318A), 0xAC4C);
    }

    #[test]
    fn log_and_exp_are_inverse() {
        let Tables { log, exp, .. } = &*TABLES;

        assert_eq!(log[0], MODULUS);
        assert_eq!(exp[0], 1);
        assert_eq!(exp[MODULUS as usize], 1);

        for x in 1..=u16::MAX {
            assert!(log[x as usize] < MODULUS);
            assert_eq!(exp[log[x as usize] as usize], x);
        }
    }
}
