//! The 16-bit field, on top of [`reed_solomon_simd`].
//!
//! It implements the same leopard algorithm over the same field, with SIMD where
//! the CPU supports it. Its high rate encoder gives the same parity as
//! `klauspost/reedsolomon` for every supported amount of shards. The low rate one,
//! which [`reed_solomon_simd::encode`] picks when there is more parity than data,
//! does not, so it must not be used.
//!
//! Reconstruction is done here with its transforms, see [`Gf16::reconstruct`].

use reed_solomon_simd::engine::{DefaultEngine, Engine, ShardsRefMut};
use reed_solomon_simd::rate::{HighRateEncoder, RateEncoder};

use crate::Field;

/// Finite field order: Number of elements in the field
pub(crate) const ORDER: usize = 1 << 16;
/// Modulus for the operations on logarithms
const MODULUS: u16 = u16::MAX;

/// The amounts and sizes of shards are validated before reaching
/// `reed_solomon_simd`, see `rate_high_supports_the_same_amounts`.
const VALIDATED: &str = "amounts and sizes of shards were validated";

/// 16-bit field. Each 64 bytes of a shard hold 32 elements, with the low bytes
/// of the elements in the first half and the high bytes in the second half.
#[derive(Debug, Clone, Copy)]
pub struct Gf16;

impl Field for Gf16 {
    const ORDER: usize = ORDER;

    fn encode(shards: &mut [&mut [u8]], data_shards: usize, shard_size: usize) {
        let (data, parity) = shards.split_at_mut(data_shards);
        let mut encoder = encoder(data.iter().map(|shard| &**shard), parity.len(), shard_size);
        let result = encoder.encode().expect(VALIDATED);

        for (shard, recovery) in parity.iter_mut().zip(result.recovery_iter()) {
            shard.copy_from_slice(recovery);
        }
    }

    fn reconstruct(shards: &mut [&mut Vec<u8>], data_shards: usize, shard_size: usize) {
        let parity_shards = shards.len() - data_shards;
        let engine = DefaultEngine::new();

        // The decoder of reed_solomon_simd restores only the data shards, and doing it
        // here restores the parity the same way klauspost/reedsolomon does, also if
        // the present shards are not a valid encoding.
        //
        // work layout: [parity (power of two = m)] [data] [zero padding up to n]
        let m = parity_shards.next_power_of_two();
        let data_end = m + data_shards;
        let n = data_end.next_power_of_two();
        let chunks = shard_size / 64;
        let position = |shard: usize| match shard.checked_sub(data_shards) {
            Some(parity) => parity,
            None => m + shard,
        };

        let mut err_locs: Box<[u16; ORDER]> = vec![0; ORDER].try_into().expect("ORDER long");
        for (i, shard) in shards.iter().enumerate() {
            if shard.is_empty() {
                err_locs[position(i)] = 1;
            }
        }
        err_locs[parity_shards..m].fill(1);
        DefaultEngine::eval_poly(&mut err_locs, data_end);

        let mut work_mem = vec![[0u8; 64]; n * chunks];
        let mut work = ShardsRefMut::new(n, chunks, &mut work_mem);
        for (i, shard) in shards.iter().enumerate() {
            if !shard.is_empty() {
                let pos = position(i);
                work[pos].as_flattened_mut().copy_from_slice(shard);
                engine.mul(&mut work[pos], err_locs[pos]);
            }
        }

        engine.ifft(&mut work, 0, n, data_end, 0);
        formal_derivative(&mut work, n);
        engine.fft(&mut work, 0, n, data_end, 0);

        for (i, shard) in shards.iter_mut().enumerate() {
            if shard.is_empty() {
                let pos = position(i);
                engine.mul(&mut work[pos], MODULUS - err_locs[pos]);
                shard.extend_from_slice(work[pos].as_flattened());
            }
        }
    }
}

/// `work[i - width..i] ^= work[i..i + width]`, for each `i` with `width` of its lowest set bit.
fn formal_derivative(work: &mut ShardsRefMut, n: usize) {
    for i in 1..n {
        let width = ((i ^ (i - 1)) + 1) >> 1;
        let (mut low, high) = work.split_at_mut(i);
        for j in 0..width {
            let y = high[j].as_flattened();
            let x = low[i - width + j].as_flattened_mut();
            for (x, y) in x.iter_mut().zip(y) {
                *x ^= y;
            }
        }
    }
}

/// A high rate encoder with the data shards added.
fn encoder<'a>(
    data: impl ExactSizeIterator<Item = &'a [u8]>,
    parity_shards: usize,
    shard_size: usize,
) -> HighRateEncoder<DefaultEngine> {
    let mut encoder = HighRateEncoder::new(
        data.len(),
        parity_shards,
        shard_size,
        DefaultEngine::new(),
        None,
    )
    .expect(VALIDATED);

    for shard in data {
        encoder.add_original_shard(shard).expect(VALIDATED);
    }
    encoder
}

#[cfg(test)]
mod tests {
    use reed_solomon_simd::rate::{HighRate, Rate};

    use super::*;
    use crate::is_encode_buf_overflow;

    /// `check_params` accepts exactly the amounts the high rate codec supports,
    /// so the calls to it can't fail.
    #[test]
    fn rate_high_supports_the_same_amounts() {
        let supports = HighRate::<DefaultEngine>::supports;

        for data_shards in 1..ORDER {
            // both sides of every power of two, where the bound changes
            let parity = (0..16).flat_map(|bits| {
                let pow = 1usize << bits;
                [pow - 1, pow, pow + 1]
            });
            for parity_shards in parity.filter(|&p| p >= 1 && data_shards + p <= ORDER) {
                assert_eq!(
                    supports(data_shards, parity_shards),
                    !is_encode_buf_overflow(data_shards, parity_shards, ORDER),
                    "{data_shards} {parity_shards}"
                );
            }
        }
    }
}
