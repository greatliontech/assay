package choicetree

import (
	"math"
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

func BenchmarkIntervalSetStep(b *testing.B) {
	var is IntervalSet
	for i := uint64(0); i < 1000; i++ {
		is.Add(i * 3)
	}
	b.ReportAllocs()
	var sink uint64
	for i := 0; b.Loop(); i++ {
		v, _ := is.NearestUnexhausted(uint64(i*3)%3000, 0, math.MaxUint64)
		sink ^= v
	}
	runtime.KeepAlive(sink)
}

func BenchmarkIntervalSetInsert50kNonAdjacent(b *testing.B) {
	const n = 50_000
	vals := make([]uint64, n)
	rng := rand.New(rand.NewPCG(0x50a4, 0x1234))
	for i := range vals {
		vals[i] = rng.Uint64() &^ 1
	}
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		var is IntervalSet
		for _, v := range vals {
			is.Add(v)
		}
		sink ^= len(is.blocks)
	}
	runtime.KeepAlive(sink)
}

func BenchmarkIntervalSetStep50k(b *testing.B) {
	const n = 50_000
	var is IntervalSet
	vals := make([]uint64, n)
	rng := rand.New(rand.NewPCG(0x50a4, 0x5678))
	for i := range vals {
		v := rng.Uint64() &^ 1
		vals[i] = v
		is.Add(v)
	}
	b.ReportAllocs()
	var sink uint64
	for i := 0; b.Loop(); i++ {
		v, _ := is.NearestUnexhausted(vals[i%n], 0, math.MaxUint64)
		sink ^= v
	}
	runtime.KeepAlive(sink)
}

func BenchmarkChoiceTreeWalkSmall(b *testing.B) {
	benchmarkWalk(b, 8)
}

func BenchmarkChoiceTreeWalkMedium(b *testing.B) {
	benchmarkWalk(b, 64)
}

func BenchmarkChoiceTreeWalkDeep(b *testing.B) {
	benchmarkWalk(b, 256)
}

func benchmarkWalk(b *testing.B, depth int) {
	b.ReportAllocs()
	rng := rand.New(rand.NewPCG(1, 2))
	tree := NewTree()
	trial := 0
	for b.Loop() {
		if trial >= 2000 {
			tree = NewTree()
			trial = 0
		}
		w := tree.StartTrial(rng, trial, 500, false)
		for range depth {
			_, _ = w.ChooseInt(-1000, 1000, 0, DistBiased)
		}
		w.Commit()
		trial++
	}
}

func BenchmarkChoiceTreeExhaust1000(b *testing.B) {
	pcg := rand.NewPCG(7, 8)
	rng := rand.New(pcg)
	b.ReportAllocs()
	for b.Loop() {
		pcg.Seed(7, 8)
		tree := NewTree()
		for trial := 0; !tree.Exhausted(); trial++ {
			w := tree.StartTrial(rng, trial, 0, true)
			_, _ = w.ChooseUint(0, 999, 0, DistUniform)
			w.Commit()
		}
	}
}

func BenchmarkChooseBytesDigestKey(b *testing.B) {
	alpha := ir.FullByteAlphabet()
	rng := rand.New(rand.NewPCG(9, 10))
	tree := NewTree()
	trial := 0
	b.ReportAllocs()
	for b.Loop() {
		if trial >= 512 {
			tree = NewTree()
			trial = 0
		}
		w := tree.StartTrial(rng, trial, 128, false)
		_, _ = w.ChooseBytes(300, 300, LenSmall, alpha)
		w.Commit()
		trial++
	}
}

func BenchmarkChooseRunes(b *testing.B) {
	cases := []struct {
		name  string
		alpha ir.RuneAlphabet
	}{
		{"ASCII", ir.ASCIIAlphabet()},
		{"AdversarialUTF8", ir.AdversarialUTF8Alphabet()},
	}
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			rng := rand.New(rand.NewPCG(31, 41))
			tree := NewTree()
			trial := 0
			b.ReportAllocs()
			var sink int
			for b.Loop() {
				if trial >= 1024 {
					tree = NewTree()
					trial = 0
				}
				w := tree.StartTrial(rng, trial, 256, false)
				s, err := w.ChooseRunes(0, 16, LenSmall, tc.alpha)
				if err != nil {
					b.Fatalf("ChooseRunes failed: %v", err)
				}
				sink ^= len(s)
				w.Commit()
				trial++
			}
			runtime.KeepAlive(sink)
		})
	}
}

func BenchmarkChooseFloatRank(b *testing.B) {
	flags := ir.FloatSubnormal
	minR, maxR, ok := ir.Float64RangeBounds(-1e6, 1e6, flags)
	if !ok {
		b.Fatal("Float64RangeBounds failed")
	}
	for _, tc := range []struct {
		name string
		dist NumDist
	}{
		{"Biased", DistBiased},
		{"Uniform", DistUniform},
	} {
		b.Run(tc.name, func(b *testing.B) {
			rng := rand.New(rand.NewPCG(51, 61))
			tree := NewTree()
			trial := 0
			b.ReportAllocs()
			var sink uint64
			for b.Loop() {
				if trial >= 2000 {
					tree = NewTree()
					trial = 0
				}
				w := tree.StartTrial(rng, trial, 500, false)
				for range 8 {
					rk, err := w.ChooseFloatRank(64, flags, minR, maxR, tc.dist)
					if err != nil {
						b.Fatalf("ChooseFloatRank failed: %v", err)
					}
					sink ^= rk
				}
				w.Commit()
				trial++
			}
			runtime.KeepAlive(sink)
		})
	}
}

func BenchmarkFilterMarkRewindReject(b *testing.B) {
	pcg := rand.NewPCG(71, 81)
	rng := rand.New(pcg)
	b.ReportAllocs()
	var sink int64
	tree := NewTree()
	trial := 0
	for b.Loop() {
		if trial >= 24 {
			pcg.Seed(71, 81)
			tree = NewTree()
			trial = 0
		}
		w := tree.StartTrial(rng, trial, 6, false)
		for {
			m := w.Mark()
			v, err := w.ChooseInt(0, 63, 0, DistUniform)
			if err != nil {
				b.Fatalf("ChooseInt failed: %v", err)
			}
			if v&1 == 0 {
				sink ^= v
				break
			}
			if w.RewindReject(m) {
				w.Abort()
				break
			}
		}
		w.Commit()
		trial++
	}
	runtime.KeepAlive(sink)
}

func BenchmarkChoiceTreeRecursiveDepthBias(b *testing.B) {
	weights := []uint32{1, 4, 4, 2}
	rng := rand.New(rand.NewPCG(11, 22))
	tree := NewTree()
	trial := 0
	var scratch [4]uint32
	b.ReportAllocs()
	var sink uint64
	for b.Loop() {
		if trial >= 1024 {
			tree = NewTree()
			trial = 0
		}
		w := tree.StartTrial(rng, trial, 256, false)
		for depth := 1; depth <= 6; depth++ {
			scratch = [4]uint32{weights[0], weights[1], weights[2], weights[3]}
			c, _ := w.ChooseChoice(scratch[:], nil, depth, 6)
			sink ^= c
		}
		w.Commit()
		trial++
	}
	runtime.KeepAlive(sink)
}
