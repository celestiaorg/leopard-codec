// Benchmarks of klauspost/reedsolomon's leopard, with the shapes and names of
// the Rust benchmarks in benches/leopard.rs. See benches/README.md.
package bench

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/klauspost/reedsolomon"
)

const (
	shareSize      = 512
	largeShardSize = 64 * 1024
)

var (
	shareKs      = []int{16, 64, 128, 256, 512}
	largeShardKs = []int{32, 512}
)

// The codec rsmt2d's LeoRSCodec (used by celestia-app) creates and caches.
func newCodec(b *testing.B, k int) reedsolomon.Encoder {
	enc, err := reedsolomon.New(k, k, reedsolomon.WithLeopardGF(true))
	if err != nil {
		b.Fatal(err)
	}
	return enc
}

func randomShards(count, size int) [][]byte {
	rng := rand.New(rand.NewSource(int64(count ^ size)))
	shards := make([][]byte, count)
	for i := range shards {
		shards[i] = make([]byte, size)
		rng.Read(shards[i])
	}
	return shards
}

func sizeLabel(size int) string {
	if size >= 1024 {
		return fmt.Sprintf("%dKiB", size/1024)
	}
	return fmt.Sprintf("%dB", size)
}

func encodedShards(b *testing.B, enc reedsolomon.Encoder, k, size int) [][]byte {
	shards := append(randomShards(k, size), make([][]byte, k)...)
	for i := k; i < 2*k; i++ {
		shards[i] = make([]byte, size)
	}
	if err := enc.Encode(shards); err != nil {
		b.Fatal(err)
	}
	return shards
}

func benchEncode(b *testing.B, size int, ks []int) {
	for _, k := range ks {
		b.Run(fmt.Sprintf("%s/k=%d", sizeLabel(size), k), func(b *testing.B) {
			enc := newCodec(b, k)
			shards := encodedShards(b, enc, k, size)
			b.SetBytes(int64(k * size))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := enc.Encode(shards); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// All data shards missing, only parity present, as in lumina's Row::from_raw.
func benchReconstruct(b *testing.B, size int, ks []int) {
	for _, k := range ks {
		b.Run(fmt.Sprintf("%s/k=%d", sizeLabel(size), k), func(b *testing.B) {
			enc := newCodec(b, k)
			shards := encodedShards(b, enc, k, size)
			b.SetBytes(int64(k * size))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				// nil makes ReconstructData allocate the shards, as leopard-codec does
				for j := 0; j < k; j++ {
					shards[j] = nil
				}
				if err := enc.ReconstructData(shards); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkEncode(b *testing.B) {
	benchEncode(b, shareSize, shareKs)
	benchEncode(b, largeShardSize, largeShardKs)
}

func BenchmarkReconstruct(b *testing.B) {
	benchReconstruct(b, shareSize, shareKs)
	benchReconstruct(b, largeShardSize, largeShardKs)
}

// Extends a k x k square to 2k x 2k the same way as benches/leopard.rs:
// rows of the original data, then all columns, then rows of the bottom half.
func BenchmarkEDS(b *testing.B) {
	for _, k := range shareKs {
		b.Run(fmt.Sprintf("%s/k=%d", sizeLabel(shareSize), k), func(b *testing.B) {
			enc := newCodec(b, k)
			width := 2 * k
			ods := randomShards(k*k, shareSize)
			b.SetBytes(int64(k * k * shareSize))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				eds := make([][]byte, 0, width*width)
				for r := 0; r < k; r++ {
					eds = append(eds, ods[r*k:(r+1)*k]...)
					for c := 0; c < k; c++ {
						eds = append(eds, make([]byte, shareSize))
					}
				}
				for len(eds) < width*width {
					eds = append(eds, make([]byte, shareSize))
				}

				for r := 0; r < k; r++ {
					if err := enc.Encode(eds[r*width : (r+1)*width]); err != nil {
						b.Fatal(err)
					}
				}
				col := make([][]byte, width)
				for c := 0; c < k; c++ {
					for r := 0; r < width; r++ {
						col[r] = eds[r*width+c]
					}
					if err := enc.Encode(col); err != nil {
						b.Fatal(err)
					}
				}
				for r := k; r < width; r++ {
					if err := enc.Encode(eds[r*width : (r+1)*width]); err != nil {
						b.Fatal(err)
					}
				}
			}
		})
	}
}
