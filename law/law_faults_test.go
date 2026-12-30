package law_test

import (
	"context"
	"errors"
	"io"
	"strings"
	"testing"

	"github.com/greatliontech/assay"
	"github.com/greatliontech/assay/law"
)

type (
	chanTB  chan struct{}
	funcTB  func()
	mapTB   map[string]struct{}
	sliceTB []struct{}
)

func (chanTB) Helper()                  {}
func (chanTB) Name() string             { return "chanTB" }
func (chanTB) Context() context.Context { return context.Background() }
func (chanTB) TempDir() string          { return "" }
func (chanTB) Cleanup(func())           {}
func (chanTB) Output() io.Writer        { return io.Discard }
func (chanTB) Log(...any)               {}
func (chanTB) Logf(string, ...any)      {}
func (chanTB) Error(...any)             {}
func (chanTB) Errorf(string, ...any)    {}
func (chanTB) Fatal(...any)             {}
func (chanTB) Fatalf(string, ...any)    {}
func (chanTB) Fail()                    {}
func (chanTB) FailNow()                 {}
func (chanTB) Failed() bool             { return false }

func (funcTB) Helper()                  {}
func (funcTB) Name() string             { return "funcTB" }
func (funcTB) Context() context.Context { return context.Background() }
func (funcTB) TempDir() string          { return "" }
func (funcTB) Cleanup(func())           {}
func (funcTB) Output() io.Writer        { return io.Discard }
func (funcTB) Log(...any)               {}
func (funcTB) Logf(string, ...any)      {}
func (funcTB) Error(...any)             {}
func (funcTB) Errorf(string, ...any)    {}
func (funcTB) Fatal(...any)             {}
func (funcTB) Fatalf(string, ...any)    {}
func (funcTB) Fail()                    {}
func (funcTB) FailNow()                 {}
func (funcTB) Failed() bool             { return false }

func (mapTB) Helper()                  {}
func (mapTB) Name() string             { return "mapTB" }
func (mapTB) Context() context.Context { return context.Background() }
func (mapTB) TempDir() string          { return "" }
func (mapTB) Cleanup(func())           {}
func (mapTB) Output() io.Writer        { return io.Discard }
func (mapTB) Log(...any)               {}
func (mapTB) Logf(string, ...any)      {}
func (mapTB) Error(...any)             {}
func (mapTB) Errorf(string, ...any)    {}
func (mapTB) Fatal(...any)             {}
func (mapTB) Fatalf(string, ...any)    {}
func (mapTB) Fail()                    {}
func (mapTB) FailNow()                 {}
func (mapTB) Failed() bool             { return false }

func (sliceTB) Helper()                  {}
func (sliceTB) Name() string             { return "sliceTB" }
func (sliceTB) Context() context.Context { return context.Background() }
func (sliceTB) TempDir() string          { return "" }
func (sliceTB) Cleanup(func())           {}
func (sliceTB) Output() io.Writer        { return io.Discard }
func (sliceTB) Log(...any)               {}
func (sliceTB) Logf(string, ...any)      {}
func (sliceTB) Error(...any)             {}
func (sliceTB) Errorf(string, ...any)    {}
func (sliceTB) Fatal(...any)             {}
func (sliceTB) Fatalf(string, ...any)    {}
func (sliceTB) Fail()                    {}
func (sliceTB) FailNow()                 {}
func (sliceTB) Failed() bool             { return false }

func assertAssayPanics(t *testing.T, name string, fn func(), wantSubs ...string) {
	t.Helper()
	var recovered any
	panicked := false
	func() {
		defer func() {
			if r := recover(); r != nil {
				panicked = true
				recovered = r
			}
		}()
		fn()
	}()
	if !panicked {
		t.Fatalf("%s: expected assay panic containing %v, returned normally", name, wantSubs)
	}
	msg, ok := recovered.(string)
	if !ok || !strings.HasPrefix(msg, "assay: ") {
		t.Fatalf("%s: got panic %T (%v), want string starting with \"assay: \"", name, recovered, recovered)
	}
	for _, sub := range wantSubs {
		if !strings.Contains(msg, sub) {
			t.Fatalf("%s: panic %q missing expected substring %q", name, msg, sub)
		}
	}
}

func TestLawConstructorNilPanicPreconditionMatrix(t *testing.T) {
	intGen := assay.Range(0, 10)
	var nilGen *assay.Gen[int]

	intDiff := law.Equal[int]()
	var nilDiff law.Diff[int]
	errDiff := law.ErrPresence()
	var nilErrDiff law.ErrDiff

	goodCodec := law.Codec[int]{
		Encode: func(v int) ([]byte, error) { return []byte{byte(v)}, nil },
		Decode: func(b []byte) (int, error) { return int(b[0]), nil },
	}
	goodPrefix := law.PrefixCodec[int]{
		Encode:       goodCodec.Encode,
		DecodePrefix: func(b []byte) (int, int, error) { return int(b[0]), 1, nil },
	}
	goodCmp := func(a, b int) int { return a - b }
	goodUnary := func(x int) int { return x }
	goodBin := func(a, b int) int { return a + b }
	goodOracle := func(x int) (int, error) { return x, nil }

	// SliceDiff
	assertLawPanics(t, "SliceDiff(nil)", func() {
		law.SliceDiff[int](nil)
	}, "SliceDiff requires non-nil Diff")

	// ErrClass
	assertLawPanics(t, "ErrClass(nil)", func() {
		law.ErrClass[int](nil)
	}, "ErrClass requires non-nil classify")

	// RoundTrip
	assertLawPanics(t, "RoundTrip nil gen", func() {
		law.RoundTrip(nilGen, goodCodec, intDiff)
	}, "RoundTrip requires non-nil *assay.Gen")
	assertLawPanics(t, "RoundTrip nil Encode", func() {
		law.RoundTrip(intGen, law.Codec[int]{Decode: goodCodec.Decode}, intDiff)
	}, "RoundTrip requires non-nil Codec.Encode")
	assertLawPanics(t, "RoundTrip nil Decode", func() {
		law.RoundTrip(intGen, law.Codec[int]{Encode: goodCodec.Encode}, intDiff)
	}, "RoundTrip requires non-nil Codec.Decode")
	assertLawPanics(t, "RoundTrip nil Diff", func() {
		law.RoundTrip(intGen, goodCodec, nilDiff)
	}, "RoundTrip requires non-nil Diff")

	// BijectionRoundTrip
	goodBijection := law.Bijection[int, uint64]{
		Forward: func(v int) (uint64, error) { return uint64(v), nil },
		Reverse: func(u uint64) (int, error) { return int(u), nil },
	}
	assertLawPanics(t, "BijectionRoundTrip nil gen", func() {
		law.BijectionRoundTrip(nilGen, goodBijection, intDiff)
	}, "BijectionRoundTrip requires non-nil *assay.Gen")
	assertLawPanics(t, "BijectionRoundTrip nil Forward", func() {
		law.BijectionRoundTrip(intGen, law.Bijection[int, uint64]{Reverse: goodBijection.Reverse}, intDiff)
	}, "BijectionRoundTrip requires non-nil Bijection.Forward")
	assertLawPanics(t, "BijectionRoundTrip nil Reverse", func() {
		law.BijectionRoundTrip(intGen, law.Bijection[int, uint64]{Forward: goodBijection.Forward}, intDiff)
	}, "BijectionRoundTrip requires non-nil Bijection.Reverse")
	assertLawPanics(t, "BijectionRoundTrip nil Diff", func() {
		law.BijectionRoundTrip(intGen, goodBijection, nilDiff)
	}, "BijectionRoundTrip requires non-nil Diff")

	// Canonical
	assertLawPanics(t, "Canonical nil gen", func() {
		law.Canonical(nilGen, goodCodec)
	}, "Canonical requires non-nil *assay.Gen")
	assertLawPanics(t, "Canonical nil Encode", func() {
		law.Canonical(intGen, law.Codec[int]{Decode: goodCodec.Decode})
	}, "Canonical requires non-nil Codec.Encode")
	assertLawPanics(t, "Canonical nil Decode", func() {
		law.Canonical(intGen, law.Codec[int]{Encode: goodCodec.Encode})
	}, "Canonical requires non-nil Codec.Decode")

	// OrderPreserving
	assertLawPanics(t, "OrderPreserving nil gen", func() {
		law.OrderPreserving(nilGen, goodCodec, goodCmp)
	}, "OrderPreserving requires non-nil *assay.Gen")
	assertLawPanics(t, "OrderPreserving nil Encode", func() {
		law.OrderPreserving(intGen, law.Codec[int]{Decode: goodCodec.Decode}, goodCmp)
	}, "OrderPreserving requires non-nil Codec.Encode")
	assertLawPanics(t, "OrderPreserving nil Decode", func() {
		law.OrderPreserving(intGen, law.Codec[int]{Encode: goodCodec.Encode}, goodCmp)
	}, "OrderPreserving requires non-nil Codec.Decode")
	assertLawPanics(t, "OrderPreserving nil cmp", func() {
		law.OrderPreserving(intGen, goodCodec, nil)
	}, "OrderPreserving requires non-nil cmp")

	// TrailingGarbageRefused
	assertLawPanics(t, "TrailingGarbageRefused nil gen", func() {
		law.TrailingGarbageRefused(nilGen, goodCodec)
	}, "TrailingGarbageRefused requires non-nil *assay.Gen")
	assertLawPanics(t, "TrailingGarbageRefused nil Encode", func() {
		law.TrailingGarbageRefused(intGen, law.Codec[int]{Decode: goodCodec.Decode})
	}, "TrailingGarbageRefused requires non-nil Codec.Encode")
	assertLawPanics(t, "TrailingGarbageRefused nil Decode", func() {
		law.TrailingGarbageRefused(intGen, law.Codec[int]{Encode: goodCodec.Encode})
	}, "TrailingGarbageRefused requires non-nil Codec.Decode")

	// TruncatedRefused
	assertLawPanics(t, "TruncatedRefused nil gen", func() {
		law.TruncatedRefused(nilGen, goodCodec)
	}, "TruncatedRefused requires non-nil *assay.Gen")
	assertLawPanics(t, "TruncatedRefused nil Encode", func() {
		law.TruncatedRefused(intGen, law.Codec[int]{Decode: goodCodec.Decode})
	}, "TruncatedRefused requires non-nil Codec.Encode")
	assertLawPanics(t, "TruncatedRefused nil Decode", func() {
		law.TruncatedRefused(intGen, law.Codec[int]{Encode: goodCodec.Encode})
	}, "TruncatedRefused requires non-nil Codec.Decode")

	// PrefixFree
	assertLawPanics(t, "PrefixFree nil gen", func() {
		law.PrefixFree(nilGen, goodPrefix, intDiff)
	}, "PrefixFree requires non-nil *assay.Gen")
	assertLawPanics(t, "PrefixFree nil Encode", func() {
		law.PrefixFree(intGen, law.PrefixCodec[int]{DecodePrefix: goodPrefix.DecodePrefix}, intDiff)
	}, "PrefixFree requires non-nil PrefixCodec.Encode")
	assertLawPanics(t, "PrefixFree nil DecodePrefix", func() {
		law.PrefixFree(intGen, law.PrefixCodec[int]{Encode: goodPrefix.Encode}, intDiff)
	}, "PrefixFree requires non-nil PrefixCodec.DecodePrefix")
	assertLawPanics(t, "PrefixFree nil Diff", func() {
		law.PrefixFree(intGen, goodPrefix, nilDiff)
	}, "PrefixFree requires non-nil Diff")

	// DecodeNoPanic
	assertLawPanics(t, "DecodeNoPanic nil gen", func() {
		law.DecodeNoPanic(nilGen, goodCodec)
	}, "DecodeNoPanic requires non-nil *assay.Gen")
	assertLawPanics(t, "DecodeNoPanic nil Encode", func() {
		law.DecodeNoPanic(intGen, law.Codec[int]{Decode: goodCodec.Decode})
	}, "DecodeNoPanic requires non-nil Codec.Encode")
	assertLawPanics(t, "DecodeNoPanic nil Decode", func() {
		law.DecodeNoPanic(intGen, law.Codec[int]{Encode: goodCodec.Encode})
	}, "DecodeNoPanic requires non-nil Codec.Decode")

	// Differential (single-return)
	assertLawPanics(t, "Differential nil gen", func() {
		law.Differential(nilGen, goodUnary, goodUnary, intDiff)
	}, "Differential requires non-nil *assay.Gen")
	assertLawPanics(t, "Differential nil sut", func() {
		law.Differential(intGen, nil, goodUnary, intDiff)
	}, "Differential requires non-nil sut callback")
	assertLawPanics(t, "Differential nil ref", func() {
		law.Differential(intGen, goodUnary, nil, intDiff)
	}, "Differential requires non-nil ref callback")
	assertLawPanics(t, "Differential nil diff", func() {
		law.Differential(intGen, goodUnary, goodUnary, nilDiff)
	}, "Differential requires non-nil Diff")

	// DifferentialErr
	assertLawPanics(t, "DifferentialErr nil gen", func() {
		law.DifferentialErr(nilGen, goodOracle, goodOracle, intDiff, errDiff)
	}, "DifferentialErr requires non-nil *assay.Gen")
	assertLawPanics(t, "DifferentialErr nil sut", func() {
		law.DifferentialErr(intGen, nil, goodOracle, intDiff, errDiff)
	}, "DifferentialErr requires non-nil sut callback")
	assertLawPanics(t, "DifferentialErr nil ref", func() {
		law.DifferentialErr(intGen, goodOracle, nil, intDiff, errDiff)
	}, "DifferentialErr requires non-nil ref callback")
	assertLawPanics(t, "DifferentialErr nil valDiff", func() {
		law.DifferentialErr(intGen, goodOracle, goodOracle, nilDiff, errDiff)
	}, "DifferentialErr requires non-nil Diff")
	assertLawPanics(t, "DifferentialErr nil errDiff", func() {
		law.DifferentialErr(intGen, goodOracle, goodOracle, intDiff, nilErrDiff)
	}, "DifferentialErr requires non-nil ErrDiff")

	// TotalOrder (nil diff is permitted for total preorders)
	assertLawPanics(t, "TotalOrder nil gen", func() {
		law.TotalOrder(nilGen, goodCmp, intDiff)
	}, "TotalOrder requires non-nil *assay.Gen")
	assertLawPanics(t, "TotalOrder nil cmp", func() {
		law.TotalOrder(intGen, nil, intDiff)
	}, "TotalOrder requires non-nil cmp")

	// Idempotent
	assertLawPanics(t, "Idempotent nil gen", func() {
		law.Idempotent(nilGen, goodUnary, intDiff)
	}, "Idempotent requires non-nil *assay.Gen")
	assertLawPanics(t, "Idempotent nil fn", func() {
		law.Idempotent(intGen, nil, intDiff)
	}, "Idempotent requires non-nil fn")
	assertLawPanics(t, "Idempotent nil diff", func() {
		law.Idempotent(intGen, goodUnary, nilDiff)
	}, "Idempotent requires non-nil Diff")

	// Commutative
	assertLawPanics(t, "Commutative nil gen", func() {
		law.Commutative(nilGen, goodBin, intDiff)
	}, "Commutative requires non-nil *assay.Gen")
	assertLawPanics(t, "Commutative nil op", func() {
		law.Commutative(intGen, nil, intDiff)
	}, "Commutative requires non-nil op")
	assertLawPanics(t, "Commutative nil diff", func() {
		law.Commutative(intGen, goodBin, nilDiff)
	}, "Commutative requires non-nil Diff")

	// Associative
	assertLawPanics(t, "Associative nil gen", func() {
		law.Associative(nilGen, goodBin, intDiff)
	}, "Associative requires non-nil *assay.Gen")
	assertLawPanics(t, "Associative nil op", func() {
		law.Associative(intGen, nil, intDiff)
	}, "Associative requires non-nil op")
	assertLawPanics(t, "Associative nil diff", func() {
		law.Associative(intGen, goodBin, nilDiff)
	}, "Associative requires non-nil Diff")

	// JoinSemilattice
	assertLawPanics(t, "JoinSemilattice nil gen", func() {
		law.JoinSemilattice(nilGen, goodBin, intDiff)
	}, "JoinSemilattice requires non-nil *assay.Gen")
	assertLawPanics(t, "JoinSemilattice nil join", func() {
		law.JoinSemilattice(intGen, nil, intDiff)
	}, "JoinSemilattice requires non-nil join")
	assertLawPanics(t, "JoinSemilattice nil diff", func() {
		law.JoinSemilattice(intGen, goodBin, nilDiff)
	}, "JoinSemilattice requires non-nil Diff")

	// SingleFault structural and baseline-distinctness preconditions
	wantErr := errors.New("invalid int")
	goodEvalErr := func(v int) error {
		if v < 0 {
			return wantErr
		}
		return nil
	}
	goodFault := law.Fault[int, error]{
		Name:  "negative",
		Apply: func(_ *assay.T, _ int) int { return -1 },
		Want:  wantErr,
	}
	goodFaults := []law.Fault[int, error]{goodFault}

	assertLawPanics(t, "SingleFault nil gen", func() {
		law.SingleFault(nilGen, goodEvalErr, nil, errDiff, goodFaults)
	}, "SingleFault requires non-nil *assay.Gen")
	assertLawPanics(t, "SingleFault nil eval", func() {
		law.SingleFault(intGen, nil, nil, errDiff, goodFaults)
	}, "SingleFault requires non-nil eval callback")
	assertLawPanics(t, "SingleFault nil diff", func() {
		law.SingleFault(intGen, goodEvalErr, nil, nilErrDiff, goodFaults)
	}, "SingleFault requires non-nil Diff")
	assertLawPanics(t, "SingleFault nil faults", func() {
		law.SingleFault(intGen, goodEvalErr, nil, errDiff, nil)
	}, "SingleFault requires at least one Fault")
	assertLawPanics(t, "SingleFault empty faults slice", func() {
		law.SingleFault(intGen, goodEvalErr, nil, errDiff, []law.Fault[int, error]{})
	}, "SingleFault requires at least one Fault")
	assertLawPanics(t, "SingleFault empty Fault.Name", func() {
		law.SingleFault(intGen, goodEvalErr, nil, errDiff, []law.Fault[int, error]{
			goodFault,
			{Name: "", Apply: goodFault.Apply, Want: wantErr},
		})
	}, "SingleFault requires non-empty valid UTF-8 Fault.Name")
	assertLawPanics(t, "SingleFault invalid UTF-8 Fault.Name", func() {
		law.SingleFault(intGen, goodEvalErr, nil, errDiff, []law.Fault[int, error]{
			goodFault,
			{Name: "bad-\xff-utf8", Apply: goodFault.Apply, Want: wantErr},
		})
	}, "SingleFault requires non-empty valid UTF-8 Fault.Name")
	assertLawPanics(t, "SingleFault duplicate Fault.Name", func() {
		law.SingleFault(intGen, goodEvalErr, nil, errDiff, []law.Fault[int, error]{
			goodFault,
			goodFault,
		})
	}, "SingleFault duplicate Fault.Name: negative")
	assertLawPanics(t, "SingleFault nil Fault.Apply", func() {
		law.SingleFault(intGen, goodEvalErr, nil, errDiff, []law.Fault[int, error]{
			goodFault,
			{Name: "missing-apply", Want: wantErr},
		})
	}, "SingleFault requires non-nil Fault.Apply")

	// Baseline-distinctness panics when diff(f.Want, clean) == "" across R = error, []string, bool, and custom diff.
	assertLawPanics(t, "SingleFault nil error Want matches nil clean", func() {
		law.SingleFault(intGen, goodEvalErr, nil, errDiff, []law.Fault[int, error]{
			goodFault,
			{Name: "nil-want", Apply: goodFault.Apply, Want: nil},
		})
	}, "SingleFault Fault.Want matches clean baseline: nil-want")
	assertLawPanics(t, "SingleFault non-nil error Want matches identical clean", func() {
		law.SingleFault(intGen, goodEvalErr, wantErr, law.ErrIs(wantErr), []law.Fault[int, error]{
			{Name: "same-err-want", Apply: goodFault.Apply, Want: wantErr},
		})
	}, "SingleFault Fault.Want matches clean baseline: same-err-want")
	assertLawPanics(t, "SingleFault empty []string Want matches nil clean under SlicesEqual", func() {
		law.SingleFault(
			intGen,
			func(int) []string { return nil },
			nil,
			law.SlicesEqual[string](),
			[]law.Fault[int, []string]{
				{Name: "empty-slice-want", Apply: goodFault.Apply, Want: []string{}},
			},
		)
	}, "SingleFault Fault.Want matches clean baseline: empty-slice-want")
	assertLawPanics(t, "SingleFault empty []string Want matches nil clean under SliceDiff", func() {
		law.SingleFault(
			intGen,
			func(int) []string { return nil },
			nil,
			law.SliceDiff(law.Equal[string]()),
			[]law.Fault[int, []string]{
				{Name: "empty-slicediff-want", Apply: goodFault.Apply, Want: []string{}},
			},
		)
	}, "SingleFault Fault.Want matches clean baseline: empty-slicediff-want")
	assertLawPanics(t, "SingleFault bool Want matches clean true", func() {
		law.SingleFault(
			intGen,
			func(v int) bool { return v >= 0 },
			true,
			law.Equal[bool](),
			[]law.Fault[int, bool]{
				{Name: "true-want", Apply: goodFault.Apply, Want: true},
			},
		)
	}, "SingleFault Fault.Want matches clean baseline: true-want")
	assertLawPanics(t, "SingleFault permissive custom diff Want matches clean", func() {
		law.SingleFault(
			intGen,
			goodEvalErr,
			nil,
			func(_, _ error) string { return "" },
			[]law.Fault[int, error]{
				{Name: "permissive-diff-want", Apply: goodFault.Apply, Want: wantErr},
			},
		)
	}, "SingleFault Fault.Want matches clean baseline: permissive-diff-want")

	// Structural-before-semantic ordering proof: Pass 1 validates every structural Fault arm
	// precondition across the full slice before Pass 2 ever invokes diff(f.Want, clean).
	panickingDiff := law.ErrDiff(func(_, _ error) string {
		panic("diff must not execute before structural Fault preconditions pass across all arms")
	})
	arm0MatchingClean := law.Fault[int, error]{
		Name:  "arm-0",
		Apply: goodFault.Apply,
		Want:  nil,
	}
	assertLawPanics(t, "SingleFault structural empty Name on arm 1 precedes arm 0 diff", func() {
		law.SingleFault(intGen, goodEvalErr, nil, panickingDiff, []law.Fault[int, error]{
			arm0MatchingClean,
			{Name: "", Apply: goodFault.Apply, Want: wantErr},
		})
	}, "SingleFault requires non-empty valid UTF-8 Fault.Name")
	assertLawPanics(t, "SingleFault structural invalid UTF-8 Name on arm 1 precedes arm 0 diff", func() {
		law.SingleFault(intGen, goodEvalErr, nil, panickingDiff, []law.Fault[int, error]{
			arm0MatchingClean,
			{Name: "bad-\xff", Apply: goodFault.Apply, Want: wantErr},
		})
	}, "SingleFault requires non-empty valid UTF-8 Fault.Name")
	assertLawPanics(t, "SingleFault structural duplicate Name on arm 1 precedes arm 0 diff", func() {
		law.SingleFault(intGen, goodEvalErr, nil, panickingDiff, []law.Fault[int, error]{
			arm0MatchingClean,
			{Name: "arm-0", Apply: goodFault.Apply, Want: wantErr},
		})
	}, "SingleFault duplicate Fault.Name: arm-0")
	assertLawPanics(t, "SingleFault structural nil Apply on arm 1 precedes arm 0 diff", func() {
		law.SingleFault(intGen, goodEvalErr, nil, panickingDiff, []law.Fault[int, error]{
			arm0MatchingClean,
			{Name: "arm-1", Apply: nil, Want: wantErr},
		})
	}, "SingleFault requires non-nil Fault.Apply")
}

func TestPublicRunnerEntrypointTestingTScopeAndTypedNilPreconditions(t *testing.T) {
	noopProp := func(at *assay.T) {
		_ = assay.Range(0, 100).Draw(at, "n")
	}

	// 1. Multiple t.Run subtests each calling assay.Check once pass cleanly.
	t.Run("isolated-subtest-a", func(st *testing.T) {
		stats := assay.Check(st, noopProp, assay.WithChecks(5), assay.WithSeed(1), assay.WithEnv(nil))
		if stats.Checks != 5 {
			st.Fatalf("Checks = %d, want 5", stats.Checks)
		}
	})
	t.Run("isolated-subtest-b", func(st *testing.T) {
		stats := assay.Check(st, noopProp, assay.WithChecks(5), assay.WithSeed(2), assay.WithEnv(nil))
		if stats.Checks != 5 {
			st.Fatalf("Checks = %d, want 5", stats.Checks)
		}
	})

	// 2. Calling assay.Check a second time on the same live *testing.T panics immediately
	//    (before option or ASSAY_* environment resolution) with t.Run subtest guidance.
	t.Run("duplicate-live-scope", func(st *testing.T) {
		stats := assay.Check(st, noopProp, assay.WithChecks(3), assay.WithSeed(1), assay.WithEnv(nil))
		if stats.Checks != 3 {
			st.Fatalf("first Check Checks = %d, want 3", stats.Checks)
		}
		assertAssayPanics(t, "second Check on live *testing.T", func() {
			assay.Check(st, noopProp, assay.WithChecks(3), assay.WithSeed(1), assay.WithEnv(nil))
		}, "assay: Check called more than once on", "wrap each Check in its own t.Run subtest")

		assertAssayPanics(t, "second Check on live *testing.T with malformed env", func() {
			assay.Check(st, noopProp, assay.WithEnv(func(key string) (string, bool) {
				if key == "ASSAY_CHECKS" || key == "ASSAY_REPLAY" {
					return "malformed", true
				}
				return "", false
			}))
		}, "assay: Check called more than once on", "wrap each Check in its own t.Run subtest")
	})

	// 3. Calling assay.Check on a completed *testing.T after st.Run returns panics immediately.
	var doneST *testing.T
	t.Run("completed-scope", func(st *testing.T) {
		doneST = st
	})
	assertAssayPanics(t, "Check on completed *testing.T", func() {
		assay.Check(doneST, noopProp, assay.WithChecks(1), assay.WithEnv(nil))
	}, "assay: Check called on completed or tearing-down *testing.T")

	// 4. Public assay.Check and assay.AssertShrinks panic on untyped nil and all 5 typed-nil TB kinds.
	typedNilTBs := []struct {
		name string
		tb   assay.TB
	}{
		{"untyped-nil", nil},
		{"chanTB(nil)", chanTB(nil)},
		{"funcTB(nil)", funcTB(nil)},
		{"mapTB(nil)", mapTB(nil)},
		{"(*testing.T)(nil)", (*testing.T)(nil)},
		{"(*lawSpyTB)(nil)", (*lawSpyTB)(nil)},
		{"sliceTB(nil)", sliceTB(nil)},
	}
	intGen := assay.Range(0, 10)
	for _, tc := range typedNilTBs {
		assertAssayPanics(t, "Check "+tc.name, func() {
			assay.Check(tc.tb, noopProp)
		}, "assay: Check requires non-nil TB")
		assertAssayPanics(t, "AssertShrinks "+tc.name, func() {
			assay.AssertShrinks(
				tc.tb,
				intGen,
				func(v int) bool { return v > 0 },
				func(v int) bool { return v == 1 },
			)
		}, "assay: AssertShrinks requires non-nil TB")
	}
}
