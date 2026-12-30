package law_test

import (
	"errors"
	"strings"
	"sync"
	"testing"

	"github.com/greatliontech/assay"
	"github.com/greatliontech/assay/law"
)

func TestConcurrentSharingImmutabilityAndMinimizationContracts(t *testing.T) {
	u16Gen := assay.Map(assay.Range(0, 65535), func(v int) uint16 { return uint16(v) })
	goodCodec := validTaggedU16Codec()
	goodPrefix := validTaggedU16PrefixCodec()

	eqDiff := law.Equal[uint16]()
	eqrDiff := law.Equaler[caseInsensitiveText]()
	sliceObjDiff := law.SliceDiff(eqrDiff)
	bytesDiff := law.BytesEqual()
	slicesDiff := law.SlicesEqual[int]()
	presDiff := law.ErrPresence()
	sentErr := errors.New("shared-sentinel")
	isDiff := law.ErrIs(sentErr)
	classDiff := law.ErrClass(func(err error) string { return err.Error() })

	sharedProps := []struct {
		name string
		prop func(*assay.T)
	}{
		{"RoundTrip", law.RoundTrip(u16Gen, goodCodec, eqDiff)},
		{"BijectionRoundTrip", law.BijectionRoundTrip(u16Gen, law.Bijection[uint16, [2]byte]{
			Forward: func(v uint16) ([2]byte, error) {
				return [2]byte{byte(v >> 8), byte(v)}, nil
			},
			Reverse: func(p [2]byte) (uint16, error) {
				return (uint16(p[0]) << 8) | uint16(p[1]), nil
			},
		}, eqDiff)},
		{"Canonical", law.Canonical(u16Gen, goodCodec)},
		{"OrderPreserving", law.OrderPreserving(u16Gen, goodCodec, cmpU16)},
		{"TrailingGarbageRefused", law.TrailingGarbageRefused(u16Gen, goodCodec)},
		{"TruncatedRefused", law.TruncatedRefused(u16Gen, goodCodec)},
		{"PrefixFree", law.PrefixFree(u16Gen, goodPrefix, eqDiff)},
		{"DecodeNoPanic", law.DecodeNoPanic(u16Gen, goodCodec)},
		{"Differential", law.Differential(u16Gen,
			func(v uint16) uint16 { return v >> 1 },
			func(v uint16) uint16 { return v / 2 },
			eqDiff,
		)},
		{"DifferentialErr", law.DifferentialErr(u16Gen,
			func(v uint16) (uint16, error) {
				if v == 0 {
					return 0, sentErr
				}
				return v, nil
			},
			func(v uint16) (uint16, error) {
				if v == 0 {
					return 0, sentErr
				}
				return v, nil
			},
			eqDiff, isDiff,
		)},
		{"TotalOrder", law.TotalOrder(u16Gen, cmpU16, eqDiff)},
		{"Idempotent", law.Idempotent(u16Gen, func(v uint16) uint16 { return v & 0x00FF }, eqDiff)},
		{"Commutative", law.Commutative(u16Gen, func(a, b uint16) uint16 { return a ^ b }, eqDiff)},
		{"Associative", law.Associative(u16Gen, func(a, b uint16) uint16 { return a + b }, eqDiff)},
		{"JoinSemilattice", law.JoinSemilattice(u16Gen, func(a, b uint16) uint16 {
			if a >= b {
				return a
			}
			return b
		}, eqDiff)},
		{"SingleFault", law.SingleFault(
			assay.Range(0, 100),
			func(v int) error {
				if v < 0 || v > 100 {
					return sentErr
				}
				return nil
			},
			nil,
			isDiff,
			[]law.Fault[int, error]{
				{
					Name:  "underflow",
					Apply: func(at *assay.T, _ int) int { return -assay.Range(1, 10).Draw(at, "under") },
					Want:  sentErr,
				},
				{
					Name:  "overflow",
					Pre:   func(v int) bool { return v >= 10 },
					Apply: func(at *assay.T, v int) int { return 101 + v + assay.Range(0, 5).Draw(at, "over") },
					Want:  sentErr,
				},
			},
		)},
		{"SingleFaultSlice", law.SingleFault(
			assay.Range(0, 100),
			func(v int) []caseInsensitiveText {
				if v < 0 {
					return []caseInsensitiveText{"UnderFlow"}
				}
				return nil
			},
			nil,
			sliceObjDiff,
			[]law.Fault[int, []caseInsensitiveText]{
				{
					Name:  "underflow-code",
					Apply: func(at *assay.T, _ int) int { return -assay.Range(1, 10).Draw(at, "under") },
					Want:  []caseInsensitiveText{"underflow"},
				},
			},
		)},
	}

	// 1. Concurrent -race sharing of every Diff, ErrDiff, and law property across workers.
	baseTemp := t.TempDir()
	var wg sync.WaitGroup
	errCh := make(chan string, 32)
	for worker := range 4 {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			if eqDiff(7, 7) != "" || eqDiff(7, 8) == "" {
				errCh <- "Equal race mismatch"
				return
			}
			if eqrDiff("Ab", "aB") != "" || eqrDiff("a", "b") == "" {
				errCh <- "Equaler race mismatch"
				return
			}
			if sliceObjDiff([]caseInsensitiveText{"Ab"}, []caseInsensitiveText{"aB"}) != "" ||
				sliceObjDiff([]caseInsensitiveText{"a"}, []caseInsensitiveText{"b"}) == "" {
				errCh <- "SliceDiff race mismatch"
				return
			}
			if bytesDiff([]byte{1}, []byte{1}) != "" || bytesDiff([]byte{1}, []byte{2}) == "" {
				errCh <- "BytesEqual race mismatch"
				return
			}
			if slicesDiff([]int{1}, []int{1}) != "" || slicesDiff([]int{1}, []int{2}) == "" {
				errCh <- "SlicesEqual race mismatch"
				return
			}
			if presDiff(nil, nil) != "" || presDiff(nil, sentErr) == "" {
				errCh <- "ErrPresence race mismatch"
				return
			}
			if isDiff(sentErr, sentErr) != "" || isDiff(sentErr, errors.New("other")) == "" {
				errCh <- "ErrIs race mismatch"
				return
			}
			if classDiff(sentErr, sentErr) != "" || classDiff(sentErr, errors.New("other")) == "" {
				errCh <- "ErrClass race mismatch"
				return
			}
			for _, sp := range sharedProps {
				f, p, d := runIsolatedCheck(baseTemp, sp.name, sp.prop, []assay.Option{
					assay.WithChecks(15),
					assay.WithSeed(uint64(100 + w)),
				})
				if f || p {
					errCh <- sp.name + ": " + d
					return
				}
			}
		}(worker)
	}
	wg.Wait()
	close(errCh)
	for msg := range errCh {
		t.Fatalf("concurrent sharing failure: %s", msg)
	}

	// 2. Counterexample shrinking through assay.Check on failing law properties:
	//    Verify drawn counterexamples shrink deterministically to exact minimal thresholds.
	fRT, pRT, dRT := runIsolatedCheck(baseTemp, "ShrinkRoundTripThreshold",
		law.RoundTrip(assay.Range(0, 1000), law.Codec[int]{
			Encode: func(v int) ([]byte, error) {
				return []byte{byte(v >> 8), byte(v)}, nil
			},
			Decode: func(b []byte) (int, error) {
				v := (int(b[0]) << 8) | int(b[1])
				if v >= 37 {
					return v + 1, nil
				}
				return v, nil
			},
		}, law.Equal[int]()),
		[]assay.Option{assay.WithChecks(50), assay.WithSeed(77)},
	)
	if !fRT || pRT || !strings.Contains(dRT, "draw x = 37") {
		t.Fatalf("RoundTrip threshold failed=%v panicked=%v, want minimal 'draw x = 37':\n%s", fRT, pRT, dRT)
	}

	fBRT, pBRT, dBRT := runIsolatedCheck(baseTemp, "ShrinkBijectionRoundTripThreshold",
		law.BijectionRoundTrip(assay.Range(0, 1000), law.Bijection[int, [2]int]{
			Forward: func(v int) ([2]int, error) {
				return [2]int{v / 16, v % 16}, nil
			},
			Reverse: func(p [2]int) (int, error) {
				v := p[0]*16 + p[1]
				if v >= 37 {
					return v + 1, nil
				}
				return v, nil
			},
		}, law.Equal[int]()),
		[]assay.Option{assay.WithChecks(50), assay.WithSeed(77)},
	)
	if !fBRT || pBRT || !strings.Contains(dBRT, "draw x = 37") {
		t.Fatalf("BijectionRoundTrip threshold failed=%v panicked=%v, want minimal 'draw x = 37':\n%s", fBRT, pBRT, dBRT)
	}

	fDiff, pDiff, dDiff := runIsolatedCheck(baseTemp, "ShrinkDifferentialThreshold",
		law.Differential(
			assay.Range(0, 1000),
			func(x int) int {
				if x >= 42 {
					return x - 1
				}
				return x
			},
			func(x int) int { return x },
			law.Equal[int](),
		),
		[]assay.Option{assay.WithChecks(50), assay.WithSeed(77)},
	)
	if !fDiff || pDiff || !strings.Contains(dDiff, "draw in = 42") {
		t.Fatalf("Differential threshold failed=%v panicked=%v, want minimal 'draw in = 42':\n%s", fDiff, pDiff, dDiff)
	}

	fDiffErr, pDiffErr, dDiffErr := runIsolatedCheck(baseTemp, "ShrinkDifferentialErrValueThreshold",
		law.DifferentialErr(
			assay.Range(0, 1000),
			func(x int) (int, error) {
				if x >= 42 {
					return x - 1, nil
				}
				return x, nil
			},
			func(x int) (int, error) { return x, nil },
			law.Equal[int](),
			law.ErrPresence(),
		),
		[]assay.Option{assay.WithChecks(50), assay.WithSeed(77)},
	)
	if !fDiffErr || pDiffErr || !strings.Contains(dDiffErr, "draw in = 42") {
		t.Fatalf("DifferentialErr value threshold failed=%v panicked=%v, want minimal 'draw in = 42':\n%s", fDiffErr, pDiffErr, dDiffErr)
	}

	fDiffErrOnly, pDiffErrOnly, dDiffErrOnly := runIsolatedCheck(baseTemp, "ShrinkDifferentialErrErrorThreshold",
		law.DifferentialErr(
			assay.Range(0, 1000),
			func(x int) (int, error) {
				if x >= 42 {
					return 0, sentErr
				}
				return x, nil
			},
			func(x int) (int, error) { return x, nil },
			law.Equal[int](),
			law.ErrPresence(),
		),
		[]assay.Option{assay.WithChecks(50), assay.WithSeed(77)},
	)
	if !fDiffErrOnly || pDiffErrOnly || !strings.Contains(dDiffErrOnly, "draw in = 42") {
		t.Fatalf("DifferentialErr error threshold failed=%v panicked=%v, want minimal 'draw in = 42':\n%s", fDiffErrOnly, pDiffErrOnly, dDiffErrOnly)
	}

	// 3. Top-level draw label rendering and empty-encoding discard attribution across remaining law constructors:
	int1 := assay.Just(1)
	drawLabelCases := []struct {
		name       string
		prop       func(*assay.T)
		wantLabels []string
	}{
		{
			name: "BijectionRoundTrip_Labels",
			prop: law.BijectionRoundTrip(assay.Range(0, 1), law.Bijection[int, int]{
				Forward: func(v int) (int, error) { return v, nil },
				Reverse: func(v int) (int, error) { return v + 1, nil },
			}, law.Equal[int]()),
			wantLabels: []string{"draw x ="},
		},
		{
			name: "Canonical_Labels",
			prop: law.Canonical(assay.Range(1, 2), law.Codec[int]{
				Encode: func(v int) ([]byte, error) { return []byte{byte(v)}, nil },
				Decode: func([]byte) (int, error) { return 1, nil },
			}),
			wantLabels: []string{"draw x =", "draw raw =", "draw ins_pos =", "draw ins_bytes =", "draw flip_idx =", "draw flip_delta =", "draw del_pos =", "draw del_len ="},
		},
		{
			name: "OrderPreserving_Labels",
			prop: law.OrderPreserving(assay.Range(0, 1), law.Codec[int]{
				Encode: func(v int) ([]byte, error) { return []byte{byte(1 - v)}, nil },
				Decode: func(b []byte) (int, error) { return int(1 - b[0]), nil },
			}, func(a, b int) int { return a - b }),
			wantLabels: []string{"draw a =", "draw b ="},
		},
		{
			name: "TrailingGarbageRefused_Labels",
			prop: law.TrailingGarbageRefused(assay.Range(0, 1), law.Codec[int]{
				Encode: func(v int) ([]byte, error) { return []byte{byte(v)}, nil },
				Decode: func(b []byte) (int, error) { return int(b[0]), nil },
			}),
			wantLabels: []string{"draw x =", "draw trailing ="},
		},
		{
			name: "TruncatedRefused_Labels",
			prop: law.TruncatedRefused(assay.Range(1, 2), law.Codec[int]{
				Encode: func(v int) ([]byte, error) { return []byte{0xAA, byte(v)}, nil },
				Decode: func([]byte) (int, error) { return 1, nil },
			}),
			wantLabels: []string{"draw x =", "draw prefix_len ="},
		},
		{
			name: "TruncatedRefused_EmptyDiscardReason",
			prop: law.TruncatedRefused(int1, law.Codec[int]{
				Encode: func(int) ([]byte, error) { return nil, nil },
				Decode: func([]byte) (int, error) { return 1, nil },
			}),
			wantLabels: []string{"TruncatedRefused: empty encoding has no strict prefix"},
		},
		{
			name: "PrefixFree_Labels",
			prop: law.PrefixFree(assay.Range(0, 1), law.PrefixCodec[int]{
				Encode:       func(v int) ([]byte, error) { return []byte{byte(v)}, nil },
				DecodePrefix: func(b []byte) (int, int, error) { return int(b[0]), 0, nil },
			}, law.Equal[int]()),
			wantLabels: []string{"draw x =", "draw suffix ="},
		},
		{
			name: "DecodeNoPanic_Labels",
			prop: law.DecodeNoPanic(assay.Range(1, 2), law.Codec[int]{
				Encode: func(v int) ([]byte, error) { return []byte{byte(v)}, nil },
				Decode: func(b []byte) (int, error) {
					if len(b) > 1 {
						panic("boom")
					}
					return int(b[0]), nil
				},
			}),
			wantLabels: []string{"draw x ="},
		},
		{
			name:       "TotalOrder_Labels",
			prop:       law.TotalOrder(assay.Range(0, 1), func(_, _ int) int { return 1 }, law.Equal[int]()),
			wantLabels: []string{"draw a =", "draw b =", "draw c ="},
		},
		{
			name:       "Idempotent_Labels",
			prop:       law.Idempotent(assay.Range(0, 1), func(x int) int { return x + 1 }, law.Equal[int]()),
			wantLabels: []string{"draw x ="},
		},
		{
			name:       "Commutative_Labels",
			prop:       law.Commutative(assay.Range(0, 1), func(a, b int) int { return a - b }, law.Equal[int]()),
			wantLabels: []string{"draw a =", "draw b ="},
		},
		{
			name:       "Associative_Labels",
			prop:       law.Associative(assay.Range(1, 2), func(a, b int) int { return a - b }, law.Equal[int]()),
			wantLabels: []string{"draw a =", "draw b =", "draw c ="},
		},
		{
			name:       "JoinSemilattice_Labels",
			prop:       law.JoinSemilattice(assay.Range(1, 2), func(a, b int) int { return a + b }, law.Equal[int]()),
			wantLabels: []string{"draw a =", "draw b =", "draw c ="},
		},
		{
			name: "Differential_Labels",
			prop: law.Differential(
				assay.Range(0, 1),
				func(x int) int { return x + 1 },
				func(x int) int { return x },
				law.Equal[int](),
			),
			wantLabels: []string{"draw in ="},
		},
		{
			name: "DifferentialErr_Labels",
			prop: law.DifferentialErr(
				assay.Range(0, 1),
				func(x int) (int, error) { return x + 1, nil },
				func(x int) (int, error) { return x, nil },
				law.Equal[int](),
				law.ErrPresence(),
			),
			wantLabels: []string{"draw in ="},
		},
		{
			name: "SingleFault_Labels",
			prop: law.SingleFault(
				assay.Range(1, 2),
				func(int) error { return nil },
				nil,
				law.ErrPresence(),
				[]law.Fault[int, error]{
					{
						Name:  "unrejected-fault",
						Apply: func(_ *assay.T, v int) int { return -v },
						Want:  sentErr,
					},
				},
			),
			wantLabels: []string{"draw baseline =", "draw fault ="},
		},
		{
			name: "SingleFault_NoEligibleDiscardReason",
			prop: law.SingleFault(
				int1,
				func(int) error { return nil },
				nil,
				law.ErrPresence(),
				[]law.Fault[int, error]{
					{
						Name:  "never-eligible",
						Pre:   func(int) bool { return false },
						Apply: func(_ *assay.T, v int) int { return -v },
						Want:  sentErr,
					},
				},
			),
			wantLabels: []string{"SingleFault: no eligible fault for baseline"},
		},
	}
	for _, lc := range drawLabelCases {
		f, p, d := runIsolatedCheck(baseTemp, lc.name, lc.prop, []assay.Option{assay.WithChecks(10), assay.WithShrinkTrials(0)})
		if !f || p {
			t.Fatalf("%s: expected failure without outer panic, got failed=%v panicked=%v diag=%s", lc.name, f, p, d)
		}
		for _, want := range lc.wantLabels {
			if !strings.Contains(d, want) {
				t.Fatalf("%s diagnostic missing %q:\n%s", lc.name, want, d)
			}
		}
	}
}
