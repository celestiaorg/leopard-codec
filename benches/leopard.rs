//! API-level benchmarks shaped after lumina's use of the codec: k data and k parity
//! shards of 512 bytes, see `benches/README.md`.

// `criterion_group!` generates an undocumented public function.
#![allow(missing_docs)]

use std::hint::black_box;
use std::iter;

use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput};
use rand::{rngs::StdRng, RngCore, SeedableRng};

/// Celestia share size.
const SHARE_SIZE: usize = 512;
/// Shard size for kernel-bound throughput.
const LARGE_SHARD_SIZE: usize = 64 * 1024;

/// Original data square widths: up to 128 the 8-bit field is used, above it the 16-bit one.
const SHARE_KS: [usize; 5] = [16, 64, 128, 256, 512];
const LARGE_SHARD_KS: [usize; 2] = [32, 512];

const LEOPARD: &str = "leopard-codec";
const RS_SIMD: &str = "reed-solomon-simd";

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

fn size_label(size: usize) -> String {
    if size >= 1024 {
        format!("{}KiB", size / 1024)
    } else {
        format!("{size}B")
    }
}

fn bench_encode(c: &mut Criterion, size: usize, ks: &[usize]) {
    let mut group = c.benchmark_group(format!("encode/{}", size_label(size)));
    if size == LARGE_SHARD_SIZE {
        group.sample_size(10);
    }

    for &k in ks {
        group.throughput(Throughput::Bytes((k * size) as u64));
        let data = random_shards(k, size);

        let mut shards = data.clone();
        shards.resize(2 * k, vec![0; size]);
        group.bench_function(BenchmarkId::new(LEOPARD, format!("k={k}")), |b| {
            b.iter(|| leopard_codec::encode(black_box(&mut shards), k).unwrap())
        });

        group.bench_function(BenchmarkId::new(RS_SIMD, format!("k={k}")), |b| {
            b.iter(|| reed_solomon_simd::encode(k, k, black_box(&data)).unwrap())
        });
    }
}

/// All data shards missing, only parity present, as in lumina's `Row::from_raw`.
fn bench_reconstruct(c: &mut Criterion, size: usize, ks: &[usize]) {
    let mut group = c.benchmark_group(format!("reconstruct/{}", size_label(size)));
    if size == LARGE_SHARD_SIZE {
        group.sample_size(10);
    }

    for &k in ks {
        group.throughput(Throughput::Bytes((k * size) as u64));
        let data = random_shards(k, size);

        let mut shards = data.clone();
        shards.resize(2 * k, vec![0; size]);
        leopard_codec::encode(&mut shards, k).unwrap();
        let parity = shards.split_off(k);
        group.bench_function(BenchmarkId::new(LEOPARD, format!("k={k}")), |b| {
            b.iter_batched(
                || {
                    let mut shards = vec![Vec::new(); k];
                    shards.extend(parity.iter().cloned());
                    shards
                },
                |mut shards| {
                    leopard_codec::reconstruct(black_box(&mut shards), k).unwrap();
                    shards
                },
                BatchSize::LargeInput,
            )
        });

        let parity = reed_solomon_simd::encode(k, k, &data).unwrap();
        group.bench_function(BenchmarkId::new(RS_SIMD, format!("k={k}")), |b| {
            b.iter(|| {
                reed_solomon_simd::decode(
                    k,
                    k,
                    iter::empty::<(usize, &[u8])>(),
                    black_box(parity.iter().enumerate()),
                )
                .unwrap()
            })
        });
    }
}

/// A single data shard missing: the per-call cost which doesn't depend on the erasures.
fn bench_reconstruct_one(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("reconstruct_one/{}", size_label(SHARE_SIZE)));

    for k in [128, 512] {
        group.throughput(Throughput::Bytes((k * SHARE_SIZE) as u64));
        let mut shards = random_shards(k, SHARE_SIZE);
        shards.resize(2 * k, vec![0; SHARE_SIZE]);
        leopard_codec::encode(&mut shards, k).unwrap();
        shards[0] = Vec::new();

        group.bench_function(BenchmarkId::new(LEOPARD, format!("k={k}")), |b| {
            b.iter_batched(
                || shards.clone(),
                |mut shards| {
                    leopard_codec::reconstruct(black_box(&mut shards), k).unwrap();
                    shards
                },
                BatchSize::LargeInput,
            )
        });
    }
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

fn bench_eds(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("eds/{}", size_label(SHARE_SIZE)));
    group.sample_size(10);

    for k in SHARE_KS {
        group.throughput(Throughput::Bytes((k * k * SHARE_SIZE) as u64));
        let ods = random_shards(k * k, SHARE_SIZE);

        group.bench_function(BenchmarkId::new(LEOPARD, format!("k={k}")), |b| {
            b.iter_batched(
                || ods.clone(),
                |ods| extend_ods(black_box(ods), k),
                BatchSize::PerIteration,
            )
        });
    }
}

fn benches(c: &mut Criterion) {
    bench_encode(c, SHARE_SIZE, &SHARE_KS);
    bench_reconstruct(c, SHARE_SIZE, &SHARE_KS);
    bench_reconstruct_one(c);
    bench_eds(c);
    bench_encode(c, LARGE_SHARD_SIZE, &LARGE_SHARD_KS);
    bench_reconstruct(c, LARGE_SHARD_SIZE, &LARGE_SHARD_KS);
}

criterion_group!(leopard, benches);
criterion_main!(leopard);
