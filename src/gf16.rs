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

    type Mul = &'static [[u16; 256]; 2];

    /// Built on first use and kept, as the FFTs use the same multipliers for
    /// every call with the same amount of shards.
    fn prepare(log_m: u16) -> Self::Mul {
        static CACHE: [OnceLock<Box<[[u16; 256]; 2]>>; ORDER] = [const { OnceLock::new() }; ORDER];
        CACHE[log_m as usize].get_or_init(|| Box::new(byte_tables(log_m)))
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

/// Applies `op` to each byte of `out` and the matching byte of `input[] * t`.
fn mul_with(out: &mut [u8], input: &[u8], t: &[[u16; 256]; 2], op: impl Fn(&mut u8, u8)) {
    for (out, input) in out.chunks_exact_mut(64).zip(input.chunks_exact(64)) {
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

/// `t[j][v]` is `(v << 8j) * exp(log_m)`. Multiplying by a constant is linear over
/// GF(2), so a product is the xor of the products of the element's two bytes.
fn byte_tables(log_m: u16) -> [[u16; 256]; 2] {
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

    let mut t = [[0u16; 256]; 2];
    for (t, [lo, hi]) in t.iter_mut().zip([[0, 1], [2, 3]]) {
        for (row, &hi) in t.chunks_exact_mut(16).zip(&nibbles[hi]) {
            for (entry, &lo) in row.iter_mut().zip(&nibbles[lo]) {
                *entry = lo ^ hi;
            }
        }
    }
    t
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
