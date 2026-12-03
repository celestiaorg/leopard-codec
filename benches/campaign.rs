//! Single-number benchmark for optimisation campaigns: prints the median time of
//! each component and their geometric mean as `geomean_ms: X`.
//!
//! Same shapes and inputs as `benches/leopard.rs`.

use std::hint::black_box;
use std::time::{Duration, Instant};

use rand::{rngs::StdRng, RngCore, SeedableRng};

const SHARE_SIZE: usize = 512;

fn random_shards(count: usize, size: usize) -> Vec<Vec<u8>> {
    let mut rng = StdRng::seed_from_u64(count as u64 ^ size as u64);
    (0..count)
        .map(|_| {
            let mut shard = vec![0; size];
            rng.fill_bytes(&mut shard);
            shard
        })
        .collect()
}

/// Copy of lumina's `ExtendedDataSquare::from_ods` without the share types.
fn extend_ods(mut ods: Vec<Vec<u8>>, k: usize) -> Vec<Vec<u8>> {
    let width = 2 * k;
    let mut eds = Vec::with_capacity(width * width);
    for _ in 0..k {
        eds.extend(ods.drain(..k));
        for _ in 0..k {
            eds.push(vec![0; SHARE_SIZE]);
        }
    }
    eds.resize(width * width, vec![0; SHARE_SIZE]);

    for row in eds.chunks_mut(width).take(k) {
        leopard_codec::encode(row, k).unwrap();
    }
    for col in 0..k {
        let mut col: Vec<_> = eds.iter_mut().skip(col).step_by(width).collect();
        leopard_codec::encode(&mut col, k).unwrap();
    }
    for row in eds.chunks_mut(width).skip(k) {
        leopard_codec::encode(row, k).unwrap();
    }

    eds
}

/// Runs `setup` untimed and `routine` timed, `warmup` + `iters` times; returns the median.
fn measure<I, O>(
    warmup: usize,
    iters: usize,
    mut setup: impl FnMut() -> I,
    mut routine: impl FnMut(I) -> O,
) -> Duration {
    let mut times = Vec::with_capacity(iters);
    for i in 0..warmup + iters {
        let input = setup();
        let start = Instant::now();
        let output = routine(black_box(input));
        let elapsed = start.elapsed();
        drop(black_box(output));
        if i >= warmup {
            times.push(elapsed);
        }
    }
    times.sort();
    times[times.len() / 2]
}

fn eds(k: usize, iters: usize) -> Duration {
    let ods = random_shards(k * k, SHARE_SIZE);
    measure(1, iters, || ods.clone(), |ods| extend_ods(ods, k))
}

/// All data shards missing, only parity present, as in lumina's `Row::from_raw`.
fn reconstruct(k: usize, iters: usize) -> Duration {
    let mut shards = random_shards(k, SHARE_SIZE);
    shards.resize(2 * k, vec![0; SHARE_SIZE]);
    leopard_codec::encode(&mut shards, k).unwrap();
    let parity = shards.split_off(k);
    measure(
        3,
        iters,
        || {
            let mut shards = vec![Vec::new(); k];
            shards.extend(parity.iter().cloned());
            shards
        },
        |mut shards| {
            leopard_codec::reconstruct(&mut shards, k).unwrap();
            shards
        },
    )
}

fn main() {
    // `cargo bench` passes `--bench`; nothing to parse.
    let start = Instant::now();
    let components = [
        ("eds_k128_ms", eds(128, 9)),
        ("eds_k256_ms", eds(256, 3)),
        ("eds_k512_ms", eds(512, 1)),
        ("rec_k128_ms", reconstruct(128, 101)),
        ("rec_k512_ms", reconstruct(512, 51)),
    ];

    let mut log_sum = 0.0;
    for (name, time) in &components {
        let ms = time.as_secs_f64() * 1e3;
        log_sum += ms.ln();
        println!("{name}: {ms:.4}");
    }
    let geomean = (log_sum / components.len() as f64).exp();
    println!("geomean_ms: {geomean:.4}");
    println!("wall_s: {:.1}", start.elapsed().as_secs_f64());
}
