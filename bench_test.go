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
