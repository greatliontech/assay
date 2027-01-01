package law_test

import (
	"bytes"
	"encoding/binary"
	"errors"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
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
	mapsEqDiff := law.MapsEqual[string, int]()
	mapObjDiff := law.MapDiff[string](eqrDiff)
	bytesDiff := law.BytesEqual()
	slicesDiff := law.SlicesEqual[int]()
	presDiff := law.ErrPresence()
	sentErr := errors.New("shared-sentinel")
	sentCause := errors.New("shared-cause")
	isDiff := law.ErrIs(sentErr, sentCause)
	targetDiff := law.ErrTarget()
	asPtrDiff := testCoordErrDiff()
	asValDiff := law.ErrAs(law.Equal[valCoordErr]())
	classDiff := law.ErrClass(func(err error) string { return err.Error() })
	allValDiff := law.AllDiff(
		func(got, want uint16) string {
			if (got & 1) != (want & 1) {
				return "parity mismatch"
			}
			return ""
		},
		eqDiff,
	)
	allErrDiff := law.AllDiff(isDiff, asPtrDiff)
	sharedTargetAsDesc := errors.Join(
		sentErr,
		law.TargetAs(&testCoordErr{Kind: "underflow", Path: "/shared", Offset: -1}, func(got, want *testCoordErr) string {
			return law.Equal[testCoordErr]()(*got, *want)
		}),
	)

	u16Bij := law.Bijection[uint16, [2]byte]{
		Forward: func(v uint16) ([2]byte, error) {
			return [2]byte{byte(v >> 8), byte(v)}, nil
		},
		Reverse: func(p [2]byte) (uint16, error) {
			return (uint16(p[0]) << 8) | uint16(p[1]), nil
		},
	}
	pairGen := assay.Custom(func(at *assay.T) [2]byte {
		return [2]byte{assay.Int[byte]().Draw(at, "hi"), assay.Int[byte]().Draw(at, "lo")}
	})

	sharedProps := []struct {
		name string
		prop func(*assay.T)
	}{
		{"RoundTrip", law.RoundTrip(u16Gen, goodCodec, eqDiff)},
		{"BijectionRoundTrip", law.BijectionRoundTrip(u16Gen, u16Bij, eqDiff)},
		{"BijectionInverseRoundTrip", law.BijectionRoundTrip(pairGen, u16Bij.Inverse(), law.Equal[[2]byte]())},
		{"BijectionCanonical", law.BijectionCanonical(u16Gen, pairGen, u16Bij, eqDiff, law.Equal[[2]byte]())},
		{"Canonical", law.Canonical(u16Gen, goodCodec)},
		{"OrderPreserving", law.OrderPreserving(u16Gen, goodCodec, cmpU16)},
		{"TrailingGarbageRefused", law.TrailingGarbageRefused(u16Gen, goodCodec)},
		{"TruncatedRefused", law.TruncatedRefused(u16Gen, goodCodec)},
		{"PrefixFree", law.PrefixFree(u16Gen, goodPrefix, eqDiff)},
		{"DecodeNoPanic", law.DecodeNoPanic(u16Gen, goodCodec)},
		{"Differential", law.Differential(u16Gen,
			law.Pure(func(v uint16) uint16 { return v >> 1 }),
			law.Pure(func(v uint16) uint16 { return v / 2 }),
			eqDiff,
		)},
		{"DifferentialErr", law.DifferentialErr(u16Gen,
			law.PureErr(func(v uint16) (uint16, error) {
				if v == 0 {
					return 0, sentErr
				}
				return v, nil
			}),
			law.PureErr(func(v uint16) (uint16, error) {
				if v == 0 {
					return 0, sentErr
				}
				return v, nil
			}),
			eqDiff, isDiff,
		)},
		{"TotalOrder", law.TotalOrder(u16Gen, cmpU16, eqDiff)},
		{"Idempotent", law.Idempotent(u16Gen, law.Pure(func(v uint16) uint16 { return v & 0x00FF }), eqDiff)},
		{"Commutative", law.Commutative(u16Gen, law.Pure2(func(a, b uint16) uint16 { return a ^ b }), eqDiff)},
		{"Associative", law.Associative(u16Gen, law.Pure2(func(a, b uint16) uint16 { return a + b }), eqDiff)},
		{"JoinSemilattice", law.JoinSemilattice(u16Gen, law.Pure2(func(a, b uint16) uint16 {
			if a >= b {
				return a
			}
			return b
		}), eqDiff)},
		{"SingleFault", law.SingleFault(
			assay.Range(0, 100),
			law.Pure(func(v int) error {
				if v < 0 {
					return errors.Join(sentErr, sentCause)
				}
				if v > 100 {
					return sentErr
				}
				return nil
			}),
			nil,
			targetDiff,
			[]law.Fault[int, error]{
				law.PureFault("underflow", errors.Join(sentErr, sentCause), func(v int) int {
					return -1 - v
				}).Check(func(base, faulted int, _ error) string {
					if faulted != -1-base {
						return "faulted mismatch"
					}
					return ""
				}),
				{
					Name:  "overflow",
					Pre:   func(v int) bool { return v >= 10 },
					Apply: func(at *assay.T, v int) int { return 101 + v + assay.Range(0, 5).Draw(at, "over") },
					Want:  sentErr,
				},
			},
		)},
		{"SingleFaultErrAsPureFaultFn", law.SingleFault(
			assay.Range(0, 100),
			law.Pure(func(v int) error {
				if v < 0 {
					return &testCoordErr{Kind: "underflow", Path: "/shared", Offset: v}
				}
				return nil
			}),
			nil,
			asPtrDiff,
			[]law.Fault[int, error]{
				law.PureFaultFn(
					"underflow-coord",
					func(v int) int { return -1 - v },
					func(_, faulted int) error {
						return &testCoordErr{Kind: "underflow", Path: "/shared", Offset: faulted}
					},
				),
			},
		)},
		{"SingleFaultSlice", law.SingleFault(
			assay.Range(0, 100),
			law.Pure(func(v int) []caseInsensitiveText {
				if v < 0 {
					return []caseInsensitiveText{"UnderFlow"}
				}
				return nil
			}),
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
		{"SingleFaultTargetAsAndAllDiff", law.SingleFault(
			assay.Range(0, 100),
			law.Pure(func(v int) error {
				if v == -1 {
					return errors.Join(sentErr, &testCoordErr{Kind: "underflow", Path: "/shared", Offset: -1})
				}
				if v < -1 {
					return sentCause
				}
				return nil
			}),
			nil,
			targetDiff,
			[]law.Fault[int, error]{
				law.PureFault("fixed-coord", sharedTargetAsDesc, func(int) int { return -1 }),
				law.PureFault("bare-cause", sentCause, func(v int) int { return -2 - v }),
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
			if mapsEqDiff(map[string]int{"k": 1}, map[string]int{"k": 1}) != "" ||
				mapsEqDiff(map[string]int{"k": 1}, map[string]int{"k": 2}) == "" {
				errCh <- "MapsEqual race mismatch"
				return
			}
			if mapObjDiff(map[string]caseInsensitiveText{"k": "Ab"}, map[string]caseInsensitiveText{"k": "aB"}) != "" ||
				mapObjDiff(map[string]caseInsensitiveText{"k": "a"}, map[string]caseInsensitiveText{"k": "b"}) == "" {
				errCh <- "MapDiff race mismatch"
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
			if targetDiff(errors.Join(sentErr, sentCause), sentErr) != "" ||
				targetDiff(sentErr, errors.Join(sentErr, sentCause)) == "" {
				errCh <- "ErrTarget race mismatch"
				return
			}
			if asPtrDiff(&testCoordErr{Kind: "k", Path: "p", Offset: 1}, &testCoordErr{Kind: "k", Path: "p", Offset: 1}) != "" ||
				asPtrDiff(&testCoordErr{Kind: "k", Path: "p", Offset: 1}, sentErr) == "" ||
				asValDiff(valCoordErr{Code: "C", Span: [2]int{1, 2}}, valCoordErr{Code: "C", Span: [2]int{1, 2}}) != "" ||
				asValDiff(valCoordErr{Code: "C", Span: [2]int{1, 2}}, sentErr) == "" {
				errCh <- "ErrAs race mismatch"
				return
			}
			if classDiff(sentErr, sentErr) != "" || classDiff(sentErr, errors.New("other")) == "" {
				errCh <- "ErrClass race mismatch"
				return
			}
			if allValDiff(8, 8) != "" || allValDiff(8, 9) == "" || allValDiff(8, 10) == "" {
				errCh <- "AllDiff value race mismatch"
				return
			}
			sharedCoordGot := errors.Join(sentErr, &testCoordErr{Kind: "underflow", Path: "/shared", Offset: -1})
			if allErrDiff(sharedCoordGot, sharedCoordGot) != "" ||
				allErrDiff(sharedCoordGot, errors.Join(sentCause, &testCoordErr{Kind: "underflow", Path: "/shared", Offset: -1})) == "" {
				errCh <- "AllDiff ErrDiff race mismatch"
				return
			}
			if targetDiff(sharedCoordGot, sharedTargetAsDesc) != "" ||
				targetDiff(sentErr, sharedTargetAsDesc) == "" {
				errCh <- "ErrTarget+TargetAs race mismatch"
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

	// Concurrent cold-cache contention across fresh Equaler[equalerNode] instances
	// exercising double-checked lock hits and copy-on-write map growth.
	{
		const cacheWorkers = 4
		const cacheRounds = 24
		var ready atomic.Int32
		var roundGate atomic.Int32
		var coldDiff atomic.Value
		var cacheWG sync.WaitGroup
		cacheErrs := make(chan string, cacheWorkers)
		for range cacheWorkers {
			cacheWG.Add(1)
			go func() {
				defer cacheWG.Done()
				for r := int32(1); r <= cacheRounds; r++ {
					ready.Add(1)
					for roundGate.Load() < r {
						runtime.Gosched()
					}
					d := coldDiff.Load().(law.Diff[equalerNode])
					if d(cyclicPtrRoot{}, cyclicPtrRoot{}) != "" || d(expValDAG{}, expValDAG{}) != "" {
						cacheErrs <- "cold Equaler cache contention mismatch"
						return
					}
				}
			}()
		}
		for r := int32(1); r <= cacheRounds; r++ {
			for ready.Load() < r*cacheWorkers {
				runtime.Gosched()
			}
			coldDiff.Store(law.Equaler[equalerNode]())
			roundGate.Store(r)
		}
		cacheWG.Wait()
		close(cacheErrs)
		for msg := range cacheErrs {
			t.Fatal(msg)
		}
	}

	// 2. Counterexample shrinking through assay.Check on failing law properties:
	shrinkOpts := []assay.Option{assay.WithChecks(50), assay.WithSeed(77)}
	for _, tc := range []struct {
		name     string
		prop     func(*assay.T)
		wantDraw string
	}{
		{
			name: "ShrinkRoundTripThreshold",
			prop: law.RoundTrip(assay.Range(0, 1000), law.Codec[int]{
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
			wantDraw: "draw x = 37",
		},
		{
			name: "ShrinkBijectionRoundTripThreshold",
			prop: law.BijectionRoundTrip(assay.Range(0, 1000), law.Bijection[int, [2]int]{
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
			wantDraw: "draw x = 37",
		},
		{
			name: "ShrinkDifferentialThreshold",
			prop: law.Differential(
				assay.Range(0, 1000),
				law.Pure(func(x int) int {
					if x >= 42 {
						return x - 1
					}
					return x
				}),
				law.Pure(func(x int) int { return x }),
				law.Equal[int](),
			),
			wantDraw: "draw in = 42",
		},
		{
			name: "ShrinkDifferentialErrValueThreshold",
			prop: law.DifferentialErr(
				assay.Range(0, 1000),
				law.PureErr(func(x int) (int, error) {
					if x >= 42 {
						return x - 1, nil
					}
					return x, nil
				}),
				law.PureErr(func(x int) (int, error) { return x, nil }),
				law.Equal[int](),
				law.ErrPresence(),
			),
			wantDraw: "draw in = 42",
		},
		{
			name: "ShrinkDifferentialErrErrorThreshold",
			prop: law.DifferentialErr(
				assay.Range(0, 1000),
				law.PureErr(func(x int) (int, error) {
					if x >= 42 {
						return 0, sentErr
					}
					return x, nil
				}),
				law.PureErr(func(x int) (int, error) { return x, nil }),
				law.Equal[int](),
				law.ErrPresence(),
			),
			wantDraw: "draw in = 42",
		},
	} {
		expectCheckFail(t, baseTemp, tc.name, tc.prop, shrinkOpts, tc.wantDraw)
	}

	// 3. Top-level draw label rendering, post-Encode suffix draw ordering, and empty-encoding discard attribution:
	int1 := assay.Just(1)
	drawLabelCases := []struct {
		name         string
		prop         func(*assay.T)
		wantLabels   []string
		forbidLabels []string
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
			name: "BijectionCanonical_ProbeLabels",
			prop: law.BijectionCanonical(
				assay.Range(0, 1),
				assay.Range(10, 11),
				law.Bijection[int, int]{
					Forward: func(v int) (int, error) { return v, nil },
					Reverse: func(v int) (int, error) { return v % 2, nil },
				},
				law.Equal[int](),
				law.Equal[int](),
			),
			wantLabels: []string{"draw a =", "draw probe ="},
		},
		{
			name: "BijectionCanonical_ForwardFailureOmitsProbeDraw",
			prop: law.BijectionCanonical(
				assay.Range(0, 1),
				assay.Range(10, 11),
				law.Bijection[int, int]{
					Forward: func(int) (int, error) { return 0, errTestEncode },
					Reverse: func(v int) (int, error) { return v, nil },
				},
				law.Equal[int](),
				law.Equal[int](),
			),
			wantLabels:   []string{"draw a ="},
			forbidLabels: []string{"draw probe ="},
		},
		{
			name: "Canonical_SingleProbeLabel",
			prop: law.Canonical(assay.Range(1, 2), law.Codec[int]{
				Encode: func(v int) ([]byte, error) { return []byte{byte(v)}, nil },
				Decode: func([]byte) (int, error) { return 1, nil },
			}),
			wantLabels:   []string{"draw x =", "draw probe = []byte{"},
			forbidLabels: []string{"draw raw =", "draw ins_pos =", "draw ins_bytes =", "draw flip_idx =", "draw flip_delta =", "draw del_pos =", "draw del_len ="},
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
			name: "TrailingGarbageRefused_EncodeFailureOmitsTrailingDraw",
			prop: law.TrailingGarbageRefused(assay.Range(0, 1), law.Codec[int]{
				Encode: func(int) ([]byte, error) { return nil, errTestEncode },
				Decode: func(b []byte) (int, error) { return int(b[0]), nil },
			}),
			wantLabels:   []string{"draw x ="},
			forbidLabels: []string{"draw trailing ="},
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
			name: "PrefixFree_EncodeFailureOmitsSuffixDraw",
			prop: law.PrefixFree(assay.Range(0, 1), law.PrefixCodec[int]{
				Encode:       func(int) ([]byte, error) { return nil, errTestEncode },
				DecodePrefix: func(b []byte) (int, int, error) { return int(b[0]), 1, nil },
			}, law.Equal[int]()),
			wantLabels:   []string{"draw x ="},
			forbidLabels: []string{"draw suffix ="},
		},
		{
			name: "DecodeNoPanic_SingleProbeLabelAndDecodeAttribution",
			prop: law.DecodeNoPanic(assay.Range(1, 2), law.Codec[int]{
				Encode: func(v int) ([]byte, error) { return []byte{byte(v)}, nil },
				Decode: func(b []byte) (int, error) {
					if len(b) != 1 {
						panic("decode-crash")
					}
					return int(b[0]), nil
				},
			}),
			wantLabels:   []string{"draw x =", "draw probe = []byte{", "DecodeNoPanic: panic in Decode on probe []byte{"},
			forbidLabels: []string{"draw raw =", "draw ins_pos =", "draw flip_idx =", "draw del_pos ="},
		},
		{
			name: "DecodeNoPanic_ReEncodeCrashAttribution",
			prop: law.DecodeNoPanic(assay.Range(1, 2), law.Codec[int]{
				Encode: func(v int) ([]byte, error) {
					if v < 0 {
						panic("reencode-crash")
					}
					return []byte{byte(v)}, nil
				},
				Decode: func(b []byte) (int, error) {
					if len(b) == 1 {
						return int(b[0]), nil
					}
					return -1, nil
				},
			}),
			wantLabels: []string{"draw x =", "draw probe = []byte{", "DecodeNoPanic: panic in re-Encode on probe []byte{"},
		},
		{
			name:       "TotalOrder_Labels",
			prop:       law.TotalOrder(assay.Range(0, 1), func(_, _ int) int { return 1 }, law.Equal[int]()),
			wantLabels: []string{"draw a =", "draw b =", "draw c ="},
		},
		{
			name:       "Idempotent_Labels",
			prop:       law.Idempotent(assay.Range(0, 1), law.Pure(func(x int) int { return x + 1 }), law.Equal[int]()),
			wantLabels: []string{"draw x ="},
		},
		{
			name:       "Commutative_Labels",
			prop:       law.Commutative(assay.Range(0, 1), law.Pure2(func(a, b int) int { return a - b }), law.Equal[int]()),
			wantLabels: []string{"draw a =", "draw b ="},
		},
		{
			name:       "Associative_Labels",
			prop:       law.Associative(assay.Range(1, 2), law.Pure2(func(a, b int) int { return a - b }), law.Equal[int]()),
			wantLabels: []string{"draw a =", "draw b =", "draw c ="},
		},
		{
			name:       "JoinSemilattice_Labels",
			prop:       law.JoinSemilattice(assay.Range(1, 2), law.Pure2(func(a, b int) int { return a + b }), law.Equal[int]()),
			wantLabels: []string{"draw a =", "draw b =", "draw c ="},
		},
		{
			name: "Differential_Labels",
			prop: law.Differential(
				assay.Range(0, 1),
				law.Pure(func(x int) int { return x + 1 }),
				law.Pure(func(x int) int { return x }),
				law.Equal[int](),
			),
			wantLabels: []string{"draw in ="},
		},
		{
			name: "DifferentialErr_Labels",
			prop: law.DifferentialErr(
				assay.Range(0, 1),
				law.PureErr(func(x int) (int, error) { return x + 1, nil }),
				law.PureErr(func(x int) (int, error) { return x, nil }),
				law.Equal[int](),
				law.ErrPresence(),
			),
			wantLabels: []string{"draw in ="},
		},
		{
			name: "SingleFault_Labels",
			prop: law.SingleFault(
				assay.Range(1, 2),
				law.Pure(func(int) error { return nil }),
				nil,
				law.ErrPresence(),
				[]law.Fault[int, error]{
					law.PureFault("unrejected-fault", sentErr, func(v int) int { return -v }),
				},
			),
			wantLabels: []string{"draw baseline =", "draw fault ="},
		},
		{
			name: "SingleFault_NoEligibleDiscardReason",
			prop: law.SingleFault(
				int1,
				law.Pure(func(int) error { return nil }),
				nil,
				law.ErrPresence(),
				[]law.Fault[int, error]{
					law.PureFault("never-eligible", sentErr, func(v int) int { return -v }).
						When(func(int) bool { return false }),
				},
			),
			wantLabels: []string{"SingleFault: no eligible fault for baseline"},
		},
	}
	for _, lc := range drawLabelCases {
		_, d := expectCheckFail(t, baseTemp, lc.name, lc.prop, []assay.Option{assay.WithChecks(20), assay.WithShrinkTrials(0)}, lc.wantLabels...)
		for _, forbid := range lc.forbidLabels {
			if strings.Contains(d, forbid) {
				t.Fatalf("%s diagnostic leaked forbidden %q:\n%s", lc.name, forbid, d)
			}
		}
	}
}

func TestFourArmCodecProbeShrinkingAndEmptyTransitionContracts(t *testing.T) {
	baseTemp := t.TempDir()

	// 1. Baseline x shrinks from len(refEnc) > 0 down to len(refEnc) == 0 (empty encoding)
	//    while preserving a non-empty raw probe failure in Arm 0!
	//    Here []byte{} encodes to []byte{} (0 bytes), non-empty slices encode to [0xF0 || payload],
	//    and Decode accepts any non-empty byte slice starting with 0x00..0xEF as non-canonical []byte{}!
	optBytesCodec := law.Codec[[]byte]{
		Encode: func(b []byte) ([]byte, error) {
			if len(b) == 0 {
				return []byte{}, nil
			}
			return append([]byte{0xF0}, b...), nil
		},
		Decode: func(b []byte) ([]byte, error) {
			if len(b) == 0 {
				return []byte{}, nil
			}
			if b[0] == 0xF0 {
				if len(b) == 1 {
					return nil, errTestDecode
				}
				return bytes.Clone(b[1:]), nil
			}
			// Bug: accepts non-empty unframed bytes (b[0] != 0xF0) as empty slice!
			return []byte{}, nil
		},
	}
	var muRaw sync.Mutex
	sawNonEmptyRefEnc := false
	rawShrinkProp := law.Canonical(
		assay.Custom(func(at *assay.T) []byte {
			x := assay.Bytes(0, 12).Draw(at, "payload")
			if len(x) > 0 {
				muRaw.Lock()
				sawNonEmptyRefEnc = true
				muRaw.Unlock()
			}
			return x
		}),
		optBytesCodec,
	)
	findQualifiedSeedFailure(
		t,
		baseTemp,
		"Canonical_ShrinkXToEmptyOnNonEmptyRawProbe",
		64,
		rawShrinkProp,
		[]assay.Option{assay.WithChecks(50)},
		func() {
			muRaw.Lock()
			sawNonEmptyRefEnc = false
			muRaw.Unlock()
		},
		func(string) bool {
			muRaw.Lock()
			defer muRaw.Unlock()
			return sawNonEmptyRefEnc
		},
		"draw x = []byte{}",
		"draw probe = []byte{0x0}",
	)

	// 2. Mutated-arm failure (Arm 1 deletion / truncation with 1 <= len(b) <= 2) switches
	//    across to Arm 0 []byte{} whenever empty input []byte{} also triggers the failure!
	var muCross sync.Mutex
	firstCrashLen := -1
	emptyCrashCodec := law.Codec[int]{
		Encode: func(v int) ([]byte, error) {
			return []byte{0xA5, byte(v >> 8), byte(v)}, nil
		},
		Decode: func(b []byte) (int, error) {
			// Panics on any truncated frame len < 3 (including len == 0 []byte{}!).
			if len(b) < 3 {
				muCross.Lock()
				if firstCrashLen < 0 {
					firstCrashLen = len(b)
				}
				muCross.Unlock()
				panic("short-frame-panic")
			}
			if len(b) != 3 || b[0] != 0xA5 {
				return 0, errTestDecode
			}
			return int(binary.BigEndian.Uint16(b[1:3])), nil
		},
	}
	crossProp := law.DecodeNoPanic(assay.Range(10, 5000), emptyCrashCodec)
	findQualifiedSeedFailure(
		t,
		baseTemp,
		"DecodeNoPanic_CrossArmShrinkToEmptySlice",
		64,
		crossProp,
		[]assay.Option{assay.WithSwarm(), assay.WithChecks(60)},
		func() {
			muCross.Lock()
			firstCrashLen = -1
			muCross.Unlock()
		},
		func(string) bool {
			muCross.Lock()
			defer muCross.Unlock()
			return firstCrashLen > 0
		},
		"draw x = 10",
		"draw probe = []byte{}",
		"DecodeNoPanic: panic in Decode on probe []byte{}",
	)

	// 3. Mutated-arm failure that reproduces strictly on mutated frames (not raw empty bytes)
	//    shrinks both baseline x and mutation offset cleanly:
	mutOnlyCodec := law.Codec[int]{
		Encode: func(v int) ([]byte, error) {
			return []byte{'H', 'D', 'R', '!', byte(v >> 8), byte(v), 'E', 'N', 'D'}, nil
		},
		Decode: func(b []byte) (int, error) {
			if len(b) == 9 && string(b[:4]) == "HDR!" && string(b[6:9]) == "END" {
				return int(binary.BigEndian.Uint16(b[4:6])), nil
			}
			// Bug: accepts deleted trailing bytes when v >= 25 and prefix "HDR!" + payload remain intact (7 <= len <= 8)!
			if (len(b) == 7 || len(b) == 8) && string(b[:4]) == "HDR!" {
				v := int(binary.BigEndian.Uint16(b[4:6]))
				if v >= 25 {
					return v, nil
				}
			}
			return 0, errTestDecode
		},
	}
	expectCheckFail(
		t,
		baseTemp,
		"Canonical_MutatedArmShrinkBaselineAndProbe",
		law.Canonical(assay.Range(0, 1000), mutOnlyCodec),
		[]assay.Option{assay.WithChecks(200), assay.WithSeed(19)},
		"draw x = 25",
	)
}
