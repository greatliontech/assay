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
	gm := map[string]int{"zeta": 9, "mu": 5, "alpha": 1, "delta": 4}
	wm := map[string]int{"zeta": 90, "mu": 50, "alpha": 10, "delta": 4}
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
	sents := make([]error, numArms)
	faults := make([]law.Fault[int, error], numArms)
	for i := range numArms {
		idx := i
		s := fmt.Errorf("err-%02d", idx)
		sents[idx] = s
		faults[idx] = law.PureFault(fmt.Sprintf("arm-%02d", idx), errors.Join(errCat, s), func(v int) int {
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
			return errors.Join(errCat, sents[arm])
		}),
		nil,
		law.ErrTarget(),
		faults,
	)
	baseTemp := b.TempDir()
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		spy := newLawSpyTB(baseTemp, "BenchSingleFault60")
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
	baseTemp := b.TempDir()
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		spy := newLawSpyTB(baseTemp, "BenchCanonical4Arm")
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
	baseTemp := b.TempDir()
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		spy := newLawSpyTB(baseTemp, "BenchDifferentialPure")
		st := assay.Check(spy, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}
