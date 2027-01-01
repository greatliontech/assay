package law_test

import (
	"encoding/binary"
	"errors"
	"fmt"
	"runtime"
	"testing"

	"github.com/greatliontech/assay"
	"github.com/greatliontech/assay/law"
)

func BenchmarkEqualerDirect(b *testing.B) {
	diff := law.Equaler[caseInsensitiveText]()
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		sink ^= len(diff("AssayBenchPayload", "assaybenchpayload"))
	}
	runtime.KeepAlive(sink)
}

func BenchmarkEqualerPromotedCallable(b *testing.B) {
	diff := law.Equaler[equalerNode]()
	iv := intNode(42)
	got := equalerNode(outerMultiPtrStruct{&midPtrValStruct{&iv}})
	want := equalerNode(outerMultiPtrStruct{&midPtrValStruct{&iv}})
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		sink ^= len(diff(got, want))
	}
	runtime.KeepAlive(sink)
}

func BenchmarkEqualerUncallableSiblings(b *testing.B) {
	diff := law.Equaler[equalerNode]()
	got := equalerNode(unexportedSibNode{
		secret: 11,
		fixed:  [2]int{1, 2},
		dynArr: [2]any{"a", 3},
		nested: nestedSibMeta{label: "bench", dyn: 99},
	})
	want := equalerNode(unexportedSibNode{
		secret: 11,
		fixed:  [2]int{1, 2},
		dynArr: [2]any{"a", 3},
		nested: nestedSibMeta{label: "bench", dyn: 99},
	})
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		sink ^= len(diff(got, want))
	}
	runtime.KeepAlive(sink)
}

func BenchmarkSliceDiffEqual(b *testing.B) {
	diff := law.SliceDiff(law.Equaler[caseInsensitiveText]())
	xs := make([]caseInsensitiveText, 32)
	ys := make([]caseInsensitiveText, 32)
	for i := range xs {
		xs[i] = caseInsensitiveText(fmt.Sprintf("Item-%02d", i))
		ys[i] = caseInsensitiveText(fmt.Sprintf("item-%02d", i))
	}
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		sink ^= len(diff(xs, ys))
	}
	runtime.KeepAlive(sink)
}

func BenchmarkMapDiffEqual(b *testing.B) {
	diff := law.MapDiff[string](law.Equaler[caseInsensitiveText]())
	gm := make(map[string]caseInsensitiveText, 32)
	wm := make(map[string]caseInsensitiveText, 32)
	for i := range 32 {
		k := fmt.Sprintf("key-%02d", i)
		gm[k] = caseInsensitiveText(fmt.Sprintf("Val-%02d", i))
		wm[k] = caseInsensitiveText(fmt.Sprintf("val-%02d", i))
	}
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		sink ^= len(diff(gm, wm))
	}
	runtime.KeepAlive(sink)
}

func BenchmarkMapDiffMismatch(b *testing.B) {
	diff := law.MapDiff[string](law.Equal[int]())
	gm := make(map[string]int, 32)
	wm := make(map[string]int, 32)
	for i := range 32 {
		k := fmt.Sprintf("key-%02d", i)
		gm[k] = i
		if i%4 == 0 {
			wm[k] = i
		} else {
			wm[k] = i + 1000
		}
	}
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		sink ^= len(diff(gm, wm))
	}
	runtime.KeepAlive(sink)
}

func BenchmarkErrIsAndErrTarget(b *testing.B) {
	s1 := errors.New("s1")
	s2 := errors.New("s2")
	s3 := errors.New("s3")
	got := fmt.Errorf("op: %w", errors.Join(s1, s2))
	wantJoin := errors.Join(s1, s2)
	isDiff := law.ErrIs(s1, s2, s3)
	targetDiff := law.ErrTarget()
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		sink ^= len(isDiff(got, wantJoin)) ^ len(targetDiff(got, wantJoin))
	}
	runtime.KeepAlive(sink)
}

func BenchmarkErrTargetWithTargetAsAndAllDiff(b *testing.B) {
	cat := errors.New("cat")
	coordDiff := law.AllDiff(
		func(got, want *testCoordErr) string {
			if got.Kind != want.Kind {
				return "kind"
			}
			return ""
		},
		func(got, want *testCoordErr) string {
			if got.Path != want.Path || got.Offset != want.Offset {
				return "loc"
			}
			return ""
		},
	)
	got := fmt.Errorf("op: %w", errors.Join(cat, &testCoordErr{Kind: "range", Path: "/api/v1", Offset: 42}))
	want := errors.Join(cat, law.TargetAs(&testCoordErr{Kind: "range", Path: "/api/v1", Offset: 42}, coordDiff))
	targetDiff := law.ErrTarget()
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		sink ^= len(targetDiff(got, want))
	}
	runtime.KeepAlive(sink)
}

func BenchmarkErrAsPointerAndValue(b *testing.B) {
	ptrDiff := testCoordErrDiff()
	valDiff := law.ErrAs(law.Equal[valCoordErr]())
	gotPtr := fmt.Errorf("op: %w", &testCoordErr{Kind: "range", Path: "/api/v1", Offset: 42})
	wantPtr := error(&testCoordErr{Kind: "range", Path: "/api/v1", Offset: 42})
	gotVal := error(valCoordErr{Code: "E_SPAN", Span: [2]int{4, 18}})
	wantVal := error(valCoordErr{Code: "E_SPAN", Span: [2]int{4, 18}})
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		sink ^= len(ptrDiff(gotPtr, wantPtr)) ^ len(valDiff(gotVal, wantVal))
	}
	runtime.KeepAlive(sink)
}

func BenchmarkSingleFault60Arms(b *testing.B) {
	const numArms = 60
	errCat := errors.New("cat")
	joinedErrs := make([]error, numArms)
	faults := make([]law.Fault[int, error], numArms)
	for i := range numArms {
		idx := i
		s := fmt.Errorf("err-%02d", idx)
		joined := errors.Join(errCat, s)
		joinedErrs[idx] = joined
		faults[idx] = law.PureFault(fmt.Sprintf("arm-%02d", idx), joined, func(v int) int {
			return -(10000 + idx*100 + v)
		})
	}
	prop := law.SingleFault(
		assay.Range(0, 50),
		law.Pure(func(v int) error {
			if v >= 0 {
				return nil
			}
			arm := (-v - 10000) / 100
			return joinedErrs[arm]
		}),
		nil,
		law.ErrTarget(),
		faults,
	)
	spy := newLawSpyTB(b.TempDir(), "BenchSingleFault60")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		spy.resetForBench()
		st := assay.Check(spy, prop, assay.WithChecks(75), assay.WithSeed(1), assay.WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkCanonical4ArmProbe(b *testing.B) {
	u32Codec := law.Codec[uint32]{
		Encode: func(v uint32) ([]byte, error) {
			return binary.BigEndian.AppendUint32([]byte{0xA5}, v), nil
		},
		Decode: func(buf []byte) (uint32, error) {
			if len(buf) != 5 || buf[0] != 0xA5 {
				return 0, errTestDecode
			}
			return binary.BigEndian.Uint32(buf[1:5]), nil
		},
	}
	prop := law.Canonical(assay.Int[uint32](), u32Codec)
	spy := newLawSpyTB(b.TempDir(), "BenchCanonical4Arm")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		spy.resetForBench()
		st := assay.Check(spy, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkDifferentialPure(b *testing.B) {
	prop := law.Differential(
		assay.Range(0, 10000),
		law.Pure(func(n int) int { return n >> 1 }),
		law.Pure(func(n int) int { return n / 2 }),
		law.Equal[int](),
	)
	spy := newLawSpyTB(b.TempDir(), "BenchDifferentialPure")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		spy.resetForBench()
		st := assay.Check(spy, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkBijectionCanonical(b *testing.B) {
	bij := law.Bijection[uint32, [5]byte]{
		Forward: func(v uint32) ([5]byte, error) {
			var out [5]byte
			out[0] = 0xA5
			binary.BigEndian.PutUint32(out[1:], v)
			return out, nil
		},
		Reverse: func(raw [5]byte) (uint32, error) {
			if raw[0] != 0xA5 {
				return 0, errTestDecode
			}
			return binary.BigEndian.Uint32(raw[1:]), nil
		},
	}
	probeGen := assay.Custom(func(at *assay.T) [5]byte {
		var out [5]byte
		bs := assay.Bytes(5, 5).Draw(at, "raw")
		copy(out[:], bs)
		return out
	})
	prop := law.BijectionCanonical(
		assay.Int[uint32](),
		probeGen,
		bij,
		law.Equal[uint32](),
		law.Equal[[5]byte](),
	)
	spy := newLawSpyTB(b.TempDir(), "BenchBijectionCanonical")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		spy.resetForBench()
		st := assay.Check(spy, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkDifferentialErr(b *testing.B) {
	errNeg := errors.New("negative-divisor")
	prop := law.DifferentialErr(
		assay.Range(-50, 200),
		law.PureErr(func(n int) (int, error) {
			if n < 0 {
				return 0, errNeg
			}
			return n >> 2, nil
		}),
		law.PureErr(func(n int) (int, error) {
			if n < 0 {
				return 0, errNeg
			}
			return n / 4, nil
		}),
		law.Equal[int](),
		law.ErrTarget(),
	)
	spy := newLawSpyTB(b.TempDir(), "BenchDifferentialErr")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		spy.resetForBench()
		st := assay.Check(spy, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkTotalOrder(b *testing.B) {
	type pairKey struct {
		hi int
		lo int
	}
	gen := assay.Custom(func(at *assay.T) pairKey {
		return pairKey{
			hi: assay.Range(-32, 32).Draw(at, "hi"),
			lo: assay.Range(-32, 32).Draw(at, "lo"),
		}
	})
	cmpFn := func(a, b pairKey) int {
		if a.hi != b.hi {
			if a.hi < b.hi {
				return -1
			}
			return 1
		}
		if a.lo < b.lo {
			return -1
		}
		if a.lo > b.lo {
			return 1
		}
		return 0
	}
	prop := law.TotalOrder(gen, cmpFn, law.Equal[pairKey]())
	spy := newLawSpyTB(b.TempDir(), "BenchTotalOrder")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		spy.resetForBench()
		st := assay.Check(spy, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkJoinSemilattice(b *testing.B) {
	prop := law.JoinSemilattice(
		assay.Int[uint64](),
		law.Pure2(func(a, b uint64) uint64 { return a | b }),
		law.Equal[uint64](),
	)
	spy := newLawSpyTB(b.TempDir(), "BenchJoinSemilattice")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		spy.resetForBench()
		st := assay.Check(spy, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}
