package assay

import (
	"runtime"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

func BenchmarkCheckAutoSmall(b *testing.B) {
	intG := testIntGen(-1000, 1000, 0)
	boolG := testBoolGen(0.5)
	spy := newSpyTB(b, "BenchAuto")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			_ = intG.Draw(at, "x")
			_ = boolG.Draw(at, "b")
		}, WithChecks(50), WithSeed(1), WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkCheckMustExhaust(b *testing.B) {
	g1 := testIntGen(0, 7, 0)
	g2 := testIntGen(0, 7, 0)
	spy := newSpyTB(b, "BenchExh")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			_ = g1.Draw(at, "a")
			_ = g2.Draw(at, "b")
		}, MustExhaust(100), WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkCheckShrinkCounterexample(b *testing.B) {
	slG := testSliceIntGen(0, 20, testIntGen(0, 100, 0))
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		spy := newSpyTB(b, "BenchShrink")
		st := Check(spy, func(at *T) {
			xs := slG.Draw(at, "xs")
			sum := int64(0)
			for _, v := range xs {
				sum += v
			}
			if len(xs) >= 2 && sum >= 30 {
				at.FailNow()
			}
		}, WithChecks(50), WithSeed(77), WithShrinkTrials(200), WithEnv(nil))
		sink ^= st.ShrinkTrials
	}
	runtime.KeepAlive(sink)
}

func BenchmarkMakeFuzzDecode(b *testing.B) {
	asciiB := ir.ByteRangeAlphabet('a', 'z')
	seed := []byte("benchmark fuzz payload bytes 0123456789")
	b.ReportAllocs()
	b.SetBytes(int64(len(seed)))
	var sink int
	for b.Loop() {
		fd := newFuzzDecoder(seed)
		bs := fd.chooseBytes(2, 16, asciiB)
		iv := fd.chooseInt(-100, 100, 0)
		sink ^= len(bs) ^ int(iv)
	}
	runtime.KeepAlive(sink)
}

func BenchmarkGeneratorsCompositeAuto(b *testing.B) {
	largeBenchPool := make([]int, 1000)
	for i := range largeBenchPool {
		largeBenchPool[i] = i
	}
	strG := String(2, 16, AdversarialUTF8())
	subG := Subslice([]int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, 2, 6)
	permG := Perm([]int{1, 2, 3, 4, 5, 6})
	psG := PermSlice(largeBenchPool, 2, 5)
	mapG := MapOf(Range(0, 63), FloatRange(-100.0, 100.0), 1, 6)
	spy := newSpyTB(b, "BenchGenerators")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			s := strG.Draw(at, "s")
			sub := subG.Draw(at, "sub")
			p := permG.Draw(at, "p")
			ps := psG.Draw(at, "ps")
			m := mapG.Draw(at, "m")
			sink ^= len(s) ^ len(sub) ^ len(p) ^ len(ps) ^ len(m)
		}, WithChecks(25), WithSeed(42), WithSwarm(), WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkDriverRun(b *testing.B) {
	fix := buildKVParityFixture(WithSteps(5, 15))
	prop := fix.drv.Property(newKVParityModel, func(*T) *kvParitySUT {
		return newKVParitySUT()
	})
	spy := newSpyTB(b, "BenchDriverRun")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, prop, WithChecks(25), WithSeed(77), WithSwarm(), WithEnv(nil))
		sink ^= st.Checks ^ len(st.Driver.Executed)
	}
	runtime.KeepAlive(sink)
}

func BenchmarkDriverGenPlan(b *testing.B) {
	fix := buildKVParityFixture(WithSteps(5, 15))
	planG := fix.drv.GenPlan(newKVParityModel)
	spy := newSpyTB(b, "BenchDriverGenPlan")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			p := planG.Draw(at, "plan")
			s := newKVParitySUT()
			p.Run(at, s)
			sink ^= len(s.trace)
		}, WithChecks(25), WithSeed(77), WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkFilterRetryUndoLogSoak(b *testing.B) {
	valGen := Range(0, 63)
	evenGen := Custom(func(at *T) int {
		v := valGen.Draw(at, "v")
		at.Classify("cand-drawn", true)
		at.Target("cand-mag", float64(v))
		return v
	}).Filter(func(v int) bool {
		return v%2 == 0
	})
	uniqGen := UniqueSlice(evenGen, 4, 8)
	spy := newSpyTB(b, "BenchFilterUndoSoak")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			at.Classify("outer-start", true)
			at.Target("outer-score", 1.0)
			xs := uniqGen.Draw(at, "xs")
			sink ^= len(xs)
		}, WithChecks(100), WithSeed(19), WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkDriverVacuityAndStackCacheSoak(b *testing.B) {
	outerFix := buildKVParityFixture(WithSteps(2, 5))
	spy := newSpyTB(b, "BenchDriverVacuitySoak")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			m1 := newKVParityModel()
			s1 := newKVParitySUT()
			outerFix.drv.Run(at, &m1, s1)

			trialFix := buildKVParityFixture(WithSteps(1, 3))
			m2 := newKVParityModel()
			s2 := newKVParitySUT()
			trialFix.drv.Run(at, &m2, s2)
			sink ^= len(s1.trace) ^ len(s2.trace)
		}, WithChecks(100), WithSeed(88), WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkRecursiveWithMaxDepth(b *testing.B) {
	treeGen := Recursive(func(self *Gen[int]) *Gen[int] {
		return Weighted(
			Alt(1, Range(1, 16)),
			Alt(3, Custom(func(at *T) int {
				return self.Draw(at, "l") + self.Draw(at, "r")
			})),
		)
	}, WithMaxDepth(5))
	spy := newSpyTB(b, "BenchRecursiveDepth")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			sink ^= treeGen.Draw(at, "tree")
		}, WithChecks(50), WithSeed(31), WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkMakeFuzzWeightedRecursiveTarget(b *testing.B) {
	treeGen := Recursive(func(self *Gen[int]) *Gen[int] {
		return Weighted(
			Alt(1, Range(1, 32)),
			Alt(4, Custom(func(at *T) int {
				return self.Draw(at, "l") + self.Draw(at, "r")
			})),
		)
	}, WithMaxDepth(5))
	strGen := String(1, 12, RuneRange('a', 'z'))
	seed := []byte("fuzz-recursive-seed-payload-0123456789abcdef")
	spy := newSpyTB(b, "BenchMakeFuzzTarget")
	b.ReportAllocs()
	b.SetBytes(int64(len(seed)))
	var sink int
	prop := func(at *T) {
		n := treeGen.Draw(at, "tree")
		s := strGen.Draw(at, "ident")
		sink ^= n ^ len(s)
	}
	for b.Loop() {
		runMakeFuzzTarget(spy, prop, seed)
	}
	runtime.KeepAlive(sink)
}
