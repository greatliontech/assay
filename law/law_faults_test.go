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

func TestLawConstructorNilPanicPreconditionMatrix(t *testing.T) {
	intGen := assay.Range(0, 10)
	u64Gen := assay.Int[uint64]()
	var nilGen *assay.Gen[int]
	var nilU64Gen *assay.Gen[uint64]

	intDiff := law.Equal[int]()
	u64Diff := law.Equal[uint64]()
	var nilDiff law.Diff[int]
	var nilU64Diff law.Diff[uint64]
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
	goodBijection := law.Bijection[int, uint64]{
		Forward: func(v int) (uint64, error) { return uint64(v), nil },
		Reverse: func(u uint64) (int, error) { return int(u), nil },
	}
	goodCmp := func(a, b int) int { return a - b }
	goodUnary := law.Pure(func(x int) int { return x })
	goodBin := law.Pure2(func(a, b int) int { return a + b })
	goodOracle := law.PureErr(func(x int) (int, error) { return x, nil })
	wantErr := errors.New("invalid int")
	goodEvalErr := law.Pure(func(v int) error {
		if v < 0 {
			return wantErr
		}
		return nil
	})
	goodFault := law.PureFault("negative", wantErr, func(int) int { return -1 })
	goodFaults := []law.Fault[int, error]{goodFault}
	errExtra := errors.New("extra fault target")
	goodCoordDiff := func(got, want *testCoordErr) string {
		return law.Equal[testCoordErr]()(*got, *want)
	}
	goodCodedTargetDiff := func(got, want codedTargetErr) string {
		return law.Equal[int]()(got.code(), want.code())
	}

	// 1. Grouped (gen, Codec) constructors sharing identical nil preconditions.
	for _, cc := range []struct {
		name string
		ctor func(*assay.Gen[int], law.Codec[int]) func(*assay.T)
	}{
		{"Canonical", law.Canonical[int]},
		{"TrailingGarbageRefused", law.TrailingGarbageRefused[int]},
		{"TruncatedRefused", law.TruncatedRefused[int]},
		{"DecodeNoPanic", law.DecodeNoPanic[int]},
	} {
		assertLawPanics(t, cc.name+" nil gen", func() {
			cc.ctor(nilGen, goodCodec)
		}, cc.name+" requires non-nil *assay.Gen")
		assertLawPanics(t, cc.name+" nil Encode", func() {
			cc.ctor(intGen, law.Codec[int]{Decode: goodCodec.Decode})
		}, cc.name+" requires non-nil Codec.Encode")
		assertLawPanics(t, cc.name+" nil Decode", func() {
			cc.ctor(intGen, law.Codec[int]{Encode: goodCodec.Encode})
		}, cc.name+" requires non-nil Codec.Decode")
	}

	// 2. Grouped binary algebraic constructors sharing identical (gen, op/join, diff) nil preconditions.
	for _, bc := range []struct {
		name    string
		cbLabel string
		ctor    func(*assay.Gen[int], func(*assay.T, int, int) int, law.Diff[int]) func(*assay.T)
	}{
		{"Commutative", "op", law.Commutative[int, int]},
		{"Associative", "op", law.Associative[int]},
		{"JoinSemilattice", "join", law.JoinSemilattice[int]},
	} {
		assertLawPanics(t, bc.name+" nil gen", func() {
			bc.ctor(nilGen, goodBin, intDiff)
		}, bc.name+" requires non-nil *assay.Gen")
		assertLawPanics(t, bc.name+" nil "+bc.cbLabel, func() {
			bc.ctor(intGen, nil, intDiff)
		}, bc.name+" requires non-nil "+bc.cbLabel)
		assertLawPanics(t, bc.name+" nil diff", func() {
			bc.ctor(intGen, goodBin, nilDiff)
		}, bc.name+" requires non-nil Diff")
	}

	// 3. Remaining comparison, adapter, codec, bijection, differential, algebraic, and SingleFault preconditions.
	panickingDiff := law.ErrDiff(func(_, _ error) string {
		panic("diff must not execute before structural Fault preconditions pass across all arms")
	})
	arm0MatchingClean := law.Fault[int, error]{Name: "arm-0", Apply: goodFault.Apply, Want: nil}

	for _, tc := range []struct {
		name string
		fn   func()
		want string
	}{
		{"SliceDiff(nil)", func() { law.SliceDiff[int](nil) }, "SliceDiff requires non-nil Diff"},
		{"MapDiff(nil)", func() { law.MapDiff[string, int](nil) }, "MapDiff requires non-nil Diff"},
		{"AllDiff()", func() { law.AllDiff[int]() }, "AllDiff requires at least one Diff"},
		{"AllDiff(nil)", func() { law.AllDiff[int](nil) }, "AllDiff requires non-nil Diff"},
		{"AllDiff(intDiff, nil)", func() { law.AllDiff(intDiff, nil) }, "AllDiff requires non-nil Diff"},
		{"ErrIs(nil)", func() { law.ErrIs(nil) }, "ErrIs requires non-nil sentinel targets"},
		{"ErrIs(wantErr, nil)", func() { law.ErrIs(wantErr, nil) }, "ErrIs requires non-nil sentinel targets"},
		{"TargetAs(want, nil)", func() { law.TargetAs(&testCoordErr{Kind: "k"}, nil) }, "TargetAs requires non-nil Diff"},
		{"TargetAs(nilPtr, nil) checks Diff first", func() { law.TargetAs((*testCoordErr)(nil), nil) }, "TargetAs requires non-nil Diff"},
		{"TargetAs((*testCoordErr)(nil), diff)", func() {
			law.TargetAs((*testCoordErr)(nil), goodCoordDiff)
		}, "TargetAs requires non-nil want target"},
		{"TargetAs[codedTargetErr](nil, diff)", func() {
			law.TargetAs[codedTargetErr](nil, goodCodedTargetDiff)
		}, "TargetAs requires non-nil want target"},
		{"TargetAs[codedTargetErr]((*ptrCodedTargetErr)(nil), diff)", func() {
			law.TargetAs[codedTargetErr]((*ptrCodedTargetErr)(nil), goodCodedTargetDiff)
		}, "TargetAs requires non-nil want target"},
		{"TargetAs[error](nil, diff)", func() {
			law.TargetAs[error](nil, errDiff)
		}, "TargetAs requires non-nil want target"},
		{"TargetAs[error]((*testCoordErr)(nil), diff)", func() {
			law.TargetAs[error]((*testCoordErr)(nil), errDiff)
		}, "TargetAs requires non-nil want target"},
		{"TargetAs[chanTargetErr](nil, diff)", func() {
			law.TargetAs[chanTargetErr](nil, law.Equal[chanTargetErr]())
		}, "TargetAs requires non-nil want target"},
		{"TargetAs[funcTargetErr](nil, diff)", func() {
			law.TargetAs[funcTargetErr](nil, func(_, _ funcTargetErr) string { return "" })
		}, "TargetAs requires non-nil want target"},
		{"TargetAs[mapTargetErr](nil, diff)", func() {
			law.TargetAs[mapTargetErr](nil, func(g, w mapTargetErr) string {
				return law.MapsEqual[string, string]()(g, w)
			})
		}, "TargetAs requires non-nil want target"},
		{"TargetAs[sliceTargetErr](nil, diff)", func() {
			law.TargetAs[sliceTargetErr](nil, func(g, w sliceTargetErr) string {
				return law.SlicesEqual[string]()(g, w)
			})
		}, "TargetAs requires non-nil want target"},
		{"TargetAs[codedTargetErr](chanTargetErr(nil), diff)", func() {
			law.TargetAs[codedTargetErr](chanTargetErr(nil), goodCodedTargetDiff)
		}, "TargetAs requires non-nil want target"},
		{"TargetAs[codedTargetErr](funcTargetErr(nil), diff)", func() {
			law.TargetAs[codedTargetErr](funcTargetErr(nil), goodCodedTargetDiff)
		}, "TargetAs requires non-nil want target"},
		{"TargetAs[codedTargetErr](mapTargetErr(nil), diff)", func() {
			law.TargetAs[codedTargetErr](mapTargetErr(nil), goodCodedTargetDiff)
		}, "TargetAs requires non-nil want target"},
		{"TargetAs[codedTargetErr](sliceTargetErr(nil), diff)", func() {
			law.TargetAs[codedTargetErr](sliceTargetErr(nil), goodCodedTargetDiff)
		}, "TargetAs requires non-nil want target"},
		{"ErrAs(nil)", func() { law.ErrAs[*codedErr](nil) }, "ErrAs requires non-nil Diff"},
		{"ErrClass(nil)", func() { law.ErrClass[int](nil) }, "ErrClass requires non-nil classify"},
		{"Pure(nil)", func() { law.Pure[int, int](nil) }, "Pure requires non-nil fn callback"},
		{"Pure2(nil)", func() { law.Pure2[int, int, int](nil) }, "Pure2 requires non-nil fn callback"},
		{"PureErr(nil)", func() { law.PureErr[int, int](nil) }, "PureErr requires non-nil fn callback"},
		{"PureFault empty name", func() { law.PureFault("", wantErr, func(v int) int { return v }) }, "PureFault requires non-empty valid UTF-8 name"},
		{"PureFault invalid UTF-8 name", func() { law.PureFault("bad-\xff-utf8", wantErr, func(v int) int { return v }) }, "PureFault requires non-empty valid UTF-8 name"},
		{"PureFault nil apply", func() { law.PureFault[int, error]("neg", wantErr, nil) }, "PureFault requires non-nil apply callback"},
		{"PureFaultFn empty name", func() {
			law.PureFaultFn("", func(v int) int { return v }, func(_, _ int) error { return wantErr })
		}, "PureFaultFn requires non-empty valid UTF-8 name"},
		{"PureFaultFn invalid UTF-8 name", func() {
			law.PureFaultFn("bad-\xff-utf8", func(v int) int { return v }, func(_, _ int) error { return wantErr })
		}, "PureFaultFn requires non-empty valid UTF-8 name"},
		{"PureFaultFn nil apply", func() {
			law.PureFaultFn[int, error]("neg", nil, func(_, _ int) error { return wantErr })
		}, "PureFaultFn requires non-nil apply callback"},
		{"PureFaultFn nil wantFn", func() {
			law.PureFaultFn[int, error]("neg", func(v int) int { return v }, nil)
		}, "PureFaultFn requires non-nil wantFn callback"},

		{"RoundTrip nil gen", func() { law.RoundTrip(nilGen, goodCodec, intDiff) }, "RoundTrip requires non-nil *assay.Gen"},
		{"RoundTrip nil Encode", func() { law.RoundTrip(intGen, law.Codec[int]{Decode: goodCodec.Decode}, intDiff) }, "RoundTrip requires non-nil Codec.Encode"},
		{"RoundTrip nil Decode", func() { law.RoundTrip(intGen, law.Codec[int]{Encode: goodCodec.Encode}, intDiff) }, "RoundTrip requires non-nil Codec.Decode"},
		{"RoundTrip nil Diff", func() { law.RoundTrip(intGen, goodCodec, nilDiff) }, "RoundTrip requires non-nil Diff"},

		{"BijectionRoundTrip nil gen", func() { law.BijectionRoundTrip(nilGen, goodBijection, intDiff) }, "BijectionRoundTrip requires non-nil *assay.Gen"},
		{"BijectionRoundTrip nil Forward", func() {
			law.BijectionRoundTrip(intGen, law.Bijection[int, uint64]{Reverse: goodBijection.Reverse}, intDiff)
		}, "BijectionRoundTrip requires non-nil Bijection.Forward"},
		{"BijectionRoundTrip nil Reverse", func() {
			law.BijectionRoundTrip(intGen, law.Bijection[int, uint64]{Forward: goodBijection.Forward}, intDiff)
		}, "BijectionRoundTrip requires non-nil Bijection.Reverse"},
		{"BijectionRoundTrip nil Diff", func() { law.BijectionRoundTrip(intGen, goodBijection, nilDiff) }, "BijectionRoundTrip requires non-nil Diff"},

		{"BijectionCanonical nil genA", func() { law.BijectionCanonical(nilGen, u64Gen, goodBijection, intDiff, u64Diff) }, "BijectionCanonical requires non-nil *assay.Gen"},
		{"BijectionCanonical nil genB", func() { law.BijectionCanonical(intGen, nilU64Gen, goodBijection, intDiff, u64Diff) }, "BijectionCanonical requires non-nil *assay.Gen"},
		{"BijectionCanonical nil Forward", func() {
			law.BijectionCanonical(intGen, u64Gen, law.Bijection[int, uint64]{Reverse: goodBijection.Reverse}, intDiff, u64Diff)
		}, "BijectionCanonical requires non-nil Bijection.Forward"},
		{"BijectionCanonical nil Reverse", func() {
			law.BijectionCanonical(intGen, u64Gen, law.Bijection[int, uint64]{Forward: goodBijection.Forward}, intDiff, u64Diff)
		}, "BijectionCanonical requires non-nil Bijection.Reverse"},
		{"BijectionCanonical nil diffA", func() { law.BijectionCanonical(intGen, u64Gen, goodBijection, nilDiff, u64Diff) }, "BijectionCanonical requires non-nil Diff"},
		{"BijectionCanonical nil diffB", func() { law.BijectionCanonical(intGen, u64Gen, goodBijection, intDiff, nilU64Diff) }, "BijectionCanonical requires non-nil Diff"},

		{"OrderPreserving nil gen", func() { law.OrderPreserving(nilGen, goodCodec, goodCmp) }, "OrderPreserving requires non-nil *assay.Gen"},
		{"OrderPreserving nil Encode", func() { law.OrderPreserving(intGen, law.Codec[int]{Decode: goodCodec.Decode}, goodCmp) }, "OrderPreserving requires non-nil Codec.Encode"},
		{"OrderPreserving nil Decode", func() { law.OrderPreserving(intGen, law.Codec[int]{Encode: goodCodec.Encode}, goodCmp) }, "OrderPreserving requires non-nil Codec.Decode"},
		{"OrderPreserving nil cmp", func() { law.OrderPreserving(intGen, goodCodec, nil) }, "OrderPreserving requires non-nil cmp"},

		{"PrefixFree nil gen", func() { law.PrefixFree(nilGen, goodPrefix, intDiff) }, "PrefixFree requires non-nil *assay.Gen"},
		{"PrefixFree nil Encode", func() { law.PrefixFree(intGen, law.PrefixCodec[int]{DecodePrefix: goodPrefix.DecodePrefix}, intDiff) }, "PrefixFree requires non-nil PrefixCodec.Encode"},
		{"PrefixFree nil DecodePrefix", func() { law.PrefixFree(intGen, law.PrefixCodec[int]{Encode: goodPrefix.Encode}, intDiff) }, "PrefixFree requires non-nil PrefixCodec.DecodePrefix"},
		{"PrefixFree nil Diff", func() { law.PrefixFree(intGen, goodPrefix, nilDiff) }, "PrefixFree requires non-nil Diff"},

		{"Differential nil gen", func() { law.Differential(nilGen, goodUnary, goodUnary, intDiff) }, "Differential requires non-nil *assay.Gen"},
		{"Differential nil sut", func() { law.Differential(intGen, nil, goodUnary, intDiff) }, "Differential requires non-nil sut callback"},
		{"Differential nil ref", func() { law.Differential(intGen, goodUnary, nil, intDiff) }, "Differential requires non-nil ref callback"},
		{"Differential nil diff", func() { law.Differential(intGen, goodUnary, goodUnary, nilDiff) }, "Differential requires non-nil Diff"},

		{"DifferentialErr nil gen", func() { law.DifferentialErr(nilGen, goodOracle, goodOracle, intDiff, errDiff) }, "DifferentialErr requires non-nil *assay.Gen"},
		{"DifferentialErr nil sut", func() { law.DifferentialErr(intGen, nil, goodOracle, intDiff, errDiff) }, "DifferentialErr requires non-nil sut callback"},
		{"DifferentialErr nil ref", func() { law.DifferentialErr(intGen, goodOracle, nil, intDiff, errDiff) }, "DifferentialErr requires non-nil ref callback"},
		{"DifferentialErr nil valDiff", func() { law.DifferentialErr(intGen, goodOracle, goodOracle, nilDiff, errDiff) }, "DifferentialErr requires non-nil Diff"},
		{"DifferentialErr nil errDiff", func() { law.DifferentialErr(intGen, goodOracle, goodOracle, intDiff, nilErrDiff) }, "DifferentialErr requires non-nil ErrDiff"},

		{"TotalOrder nil gen", func() { law.TotalOrder(nilGen, goodCmp, intDiff) }, "TotalOrder requires non-nil *assay.Gen"},
		{"TotalOrder nil cmp", func() { law.TotalOrder(intGen, nil, intDiff) }, "TotalOrder requires non-nil cmp"},

		{"Idempotent nil gen", func() { law.Idempotent(nilGen, goodUnary, intDiff) }, "Idempotent requires non-nil *assay.Gen"},
		{"Idempotent nil fn", func() { law.Idempotent(intGen, nil, intDiff) }, "Idempotent requires non-nil fn"},
		{"Idempotent nil diff", func() { law.Idempotent(intGen, goodUnary, nilDiff) }, "Idempotent requires non-nil Diff"},

		{"SingleFault nil gen", func() { law.SingleFault(nilGen, goodEvalErr, nil, errDiff, goodFaults) }, "SingleFault requires non-nil *assay.Gen"},
		{"SingleFault nil eval", func() { law.SingleFault(intGen, nil, nil, errDiff, goodFaults) }, "SingleFault requires non-nil eval callback"},
		{"SingleFault nil diff", func() { law.SingleFault(intGen, goodEvalErr, nil, nilErrDiff, goodFaults) }, "SingleFault requires non-nil Diff"},
		{"SingleFault nil faults", func() { law.SingleFault(intGen, goodEvalErr, nil, errDiff, nil) }, "SingleFault requires at least one Fault"},
		{"SingleFault empty faults slice", func() { law.SingleFault(intGen, goodEvalErr, nil, errDiff, []law.Fault[int, error]{}) }, "SingleFault requires at least one Fault"},
		{"SingleFault empty Fault.Name", func() {
			law.SingleFault(intGen, goodEvalErr, nil, errDiff, []law.Fault[int, error]{goodFault, {Name: "", Apply: goodFault.Apply, Want: wantErr}})
		}, "SingleFault requires non-empty valid UTF-8 Fault.Name"},
		{"SingleFault invalid UTF-8 Fault.Name", func() {
			law.SingleFault(intGen, goodEvalErr, nil, errDiff, []law.Fault[int, error]{goodFault, {Name: "bad-\xff-utf8", Apply: goodFault.Apply, Want: wantErr}})
		}, "SingleFault requires non-empty valid UTF-8 Fault.Name"},
		{"SingleFault duplicate Fault.Name", func() {
			law.SingleFault(intGen, goodEvalErr, nil, errDiff, []law.Fault[int, error]{goodFault, goodFault})
		}, "SingleFault duplicate Fault.Name: negative"},
		{"SingleFault nil Fault.Apply", func() {
			law.SingleFault(intGen, goodEvalErr, nil, errDiff, []law.Fault[int, error]{goodFault, {Name: "missing-apply", Want: wantErr}})
		}, "SingleFault requires non-nil Fault.Apply"},

		// Baseline-distinctness panics when diff(clean, f.Want) == "" across R = error, []string, bool, directional ErrTarget, and custom diff.
		{"SingleFault nil error Want matches nil clean", func() {
			law.SingleFault(intGen, goodEvalErr, nil, errDiff, []law.Fault[int, error]{goodFault, {Name: "nil-want", Apply: goodFault.Apply, Want: nil}})
		}, "SingleFault Fault.Want matches clean baseline: nil-want"},
		{"SingleFault non-nil error Want matches identical clean", func() {
			law.SingleFault(intGen, goodEvalErr, wantErr, law.ErrIs(wantErr), []law.Fault[int, error]{{Name: "same-err-want", Apply: goodFault.Apply, Want: wantErr}})
		}, "SingleFault Fault.Want matches clean baseline: same-err-want"},
		{"SingleFault directional ErrTarget Want == clean panics", func() {
			law.SingleFault(intGen, goodEvalErr, wantErr, law.ErrTarget(), []law.Fault[int, error]{{Name: "same-target-want", Apply: goodFault.Apply, Want: wantErr}})
		}, "SingleFault Fault.Want matches clean baseline: same-target-want"},
		{"SingleFault directional ErrTarget looser Want satisfied by joined clean panics", func() {
			law.SingleFault(intGen, goodEvalErr, errors.Join(wantErr, errExtra), law.ErrTarget(), []law.Fault[int, error]{{Name: "looser-target-want", Apply: goodFault.Apply, Want: wantErr}})
		}, "SingleFault Fault.Want matches clean baseline: looser-target-want"},
		{"SingleFault directional ErrTarget TargetAs satisfied by clean panics", func() {
			var baseCoord error = &testCoordErr{Kind: "base", Path: "/p", Offset: 1}
			law.SingleFault(intGen, goodEvalErr, baseCoord, law.ErrTarget(), []law.Fault[int, error]{
				{Name: "targetas-matches-clean", Apply: goodFault.Apply, Want: law.TargetAs(&testCoordErr{Kind: "base", Path: "/p", Offset: 1}, goodCoordDiff)},
			})
		}, "SingleFault Fault.Want matches clean baseline: targetas-matches-clean"},
		{"SingleFault clean TargetAs satisfies matching TargetAs Want panics", func() {
			cleanDesc := law.TargetAs(&testCoordErr{Kind: "base", Path: "/p", Offset: 1}, goodCoordDiff)
			wantDesc := law.TargetAs(&testCoordErr{Kind: "base", Path: "/p", Offset: 1}, goodCoordDiff)
			law.SingleFault(intGen, goodEvalErr, cleanDesc, law.ErrTarget(), []law.Fault[int, error]{
				{Name: "clean-targetas-matches-targetas", Apply: goodFault.Apply, Want: wantDesc},
			})
		}, "SingleFault Fault.Want matches clean baseline: clean-targetas-matches-targetas"},
		{"SingleFault clean TargetAs satisfies looser wrapped sentinel Want panics", func() {
			cycTagEq := func(got, want *cyclicTargetErr) string {
				return law.Equal[string]()(got.Tag, want.Tag)
			}
			cleanDesc := law.TargetAs(&cyclicTargetErr{Tag: "base", Next: wantErr}, cycTagEq)
			law.SingleFault(intGen, goodEvalErr, cleanDesc, law.ErrTarget(), []law.Fault[int, error]{
				{Name: "clean-targetas-looser-sentinel", Apply: goodFault.Apply, Want: wantErr},
			})
		}, "SingleFault Fault.Want matches clean baseline: clean-targetas-looser-sentinel"},
		{"SingleFault joined clean TargetAs satisfies matching TargetAs Want panics", func() {
			cleanJoin := errors.Join(errExtra, law.TargetAs(&testCoordErr{Kind: "base", Path: "/p", Offset: 1}, goodCoordDiff))
			wantDesc := law.TargetAs(&testCoordErr{Kind: "base", Path: "/p", Offset: 1}, goodCoordDiff)
			law.SingleFault(intGen, goodEvalErr, cleanJoin, law.ErrTarget(), []law.Fault[int, error]{
				{Name: "joined-clean-targetas-matches-targetas", Apply: goodFault.Apply, Want: wantDesc},
			})
		}, "SingleFault Fault.Want matches clean baseline: joined-clean-targetas-matches-targetas"},
		{"SingleFault joined clean TargetAs satisfies looser wrapped sentinel Want panics", func() {
			cycTagEq := func(got, want *cyclicTargetErr) string {
				return law.Equal[string]()(got.Tag, want.Tag)
			}
			cleanJoin := errors.Join(errExtra, law.TargetAs(&cyclicTargetErr{Tag: "base", Next: wantErr}, cycTagEq))
			law.SingleFault(intGen, goodEvalErr, cleanJoin, law.ErrTarget(), []law.Fault[int, error]{
				{Name: "joined-clean-targetas-looser-sentinel", Apply: goodFault.Apply, Want: wantErr},
			})
		}, "SingleFault Fault.Want matches clean baseline: joined-clean-targetas-looser-sentinel"},
		{"SingleFault empty []string Want matches nil clean under SlicesEqual", func() {
			law.SingleFault(intGen, law.Pure(func(int) []string { return nil }), nil, law.SlicesEqual[string](),
				[]law.Fault[int, []string]{{Name: "empty-slice-want", Apply: goodFault.Apply, Want: []string{}}})
		}, "SingleFault Fault.Want matches clean baseline: empty-slice-want"},
		{"SingleFault empty []string Want matches nil clean under SliceDiff", func() {
			law.SingleFault(intGen, law.Pure(func(int) []string { return nil }), nil, law.SliceDiff(law.Equal[string]()),
				[]law.Fault[int, []string]{{Name: "empty-slicediff-want", Apply: goodFault.Apply, Want: []string{}}})
		}, "SingleFault Fault.Want matches clean baseline: empty-slicediff-want"},
		{"SingleFault bool Want matches clean true", func() {
			law.SingleFault(intGen, law.Pure(func(v int) bool { return v >= 0 }), true, law.Equal[bool](),
				[]law.Fault[int, bool]{{Name: "true-want", Apply: goodFault.Apply, Want: true}})
		}, "SingleFault Fault.Want matches clean baseline: true-want"},
		{"SingleFault permissive custom diff Want matches clean", func() {
			law.SingleFault(intGen, goodEvalErr, nil, func(_, _ error) string { return "" },
				[]law.Fault[int, error]{{Name: "permissive-diff-want", Apply: goodFault.Apply, Want: wantErr}})
		}, "SingleFault Fault.Want matches clean baseline: permissive-diff-want"},

		// Structural-before-semantic ordering proof: Pass 1 validates every structural Fault arm
		// precondition across the full slice before Pass 2 ever invokes diff(f.Want, clean).
		{"SingleFault structural empty Name on arm 1 precedes arm 0 diff", func() {
			law.SingleFault(intGen, goodEvalErr, nil, panickingDiff, []law.Fault[int, error]{arm0MatchingClean, {Name: "", Apply: goodFault.Apply, Want: wantErr}})
		}, "SingleFault requires non-empty valid UTF-8 Fault.Name"},
		{"SingleFault structural invalid UTF-8 Name on arm 1 precedes arm 0 diff", func() {
			law.SingleFault(intGen, goodEvalErr, nil, panickingDiff, []law.Fault[int, error]{arm0MatchingClean, {Name: "bad-\xff", Apply: goodFault.Apply, Want: wantErr}})
		}, "SingleFault requires non-empty valid UTF-8 Fault.Name"},
		{"SingleFault structural duplicate Name on arm 1 precedes arm 0 diff", func() {
			law.SingleFault(intGen, goodEvalErr, nil, panickingDiff, []law.Fault[int, error]{arm0MatchingClean, {Name: "arm-0", Apply: goodFault.Apply, Want: wantErr}})
		}, "SingleFault duplicate Fault.Name: arm-0"},
		{"SingleFault structural nil Apply on arm 1 precedes arm 0 diff", func() {
			law.SingleFault(intGen, goodEvalErr, nil, panickingDiff, []law.Fault[int, error]{arm0MatchingClean, {Name: "arm-1", Apply: nil, Want: wantErr}})
		}, "SingleFault requires non-nil Fault.Apply"},
		{"SingleFault mixed dynamic WantFn arm + static Want matching clean still panics", func() {
			dynArm := law.PureFaultFn("dyn-ok", func(v int) int { return -v }, func(_, _ int) error { return wantErr })
			law.SingleFault(intGen, goodEvalErr, nil, errDiff, []law.Fault[int, error]{dynArm, {Name: "static-nil-want", Apply: goodFault.Apply, Want: nil}})
		}, "SingleFault Fault.Want matches clean baseline: static-nil-want"},
	} {
		assertLawPanics(t, tc.name, tc.fn, tc.want)
	}

	// Dynamic WantFn != nil arm whose zero Want matches clean (nil == nil) MUST NOT invoke diff
	// or panic at construction because clean-baseline distinctness is validated per trial.
	ctorNeverDiff := law.ErrDiff(func(_, _ error) string {
		panic("SingleFault must not invoke diff at construction for Fault.WantFn != nil arms")
	})
	dynProp := law.SingleFault(intGen, goodEvalErr, nil, ctorNeverDiff, []law.Fault[int, error]{
		law.PureFaultFn("dyn-arm", func(v int) int { return -v }, func(_, _ int) error { return wantErr }),
	})
	if dynProp == nil {
		t.Fatalf("SingleFault returned nil property for dynamic PureFaultFn arm")
	}

	// Paired positive construction controls: zero-value value-struct TargetAs and
	// directional SingleFault with clean = wantErr and f.Want = errors.Join(wantErr, errExtra)
	// succeed at construction without panicking.
	if law.TargetAs(valCoordErr{}, law.Equal[valCoordErr]()) == nil ||
		law.TargetAs[error](valCoordErr{}, errDiff) == nil {
		t.Fatalf("TargetAs returned nil target descriptor for zero-value valCoordErr")
	}
	refinementProp := law.SingleFault(intGen, goodEvalErr, wantErr, law.ErrTarget(), []law.Fault[int, error]{
		law.PureFault("stricter-joined-target", errors.Join(wantErr, errExtra), func(v int) int { return -v }),
	})
	if refinementProp == nil {
		t.Fatalf("SingleFault returned nil property for directional target refinement")
	}
}

func TestPureAdaptersAndFaultBuilderValueCopyImmutability(t *testing.T) {
	// 1. Type-inferred Pure, Pure2, and PureErr adapters.
	u := law.Pure(func(s string) int { return len(s) })
	b2 := law.Pure2(func(s string, n int) bool { return len(s) == n })
	pe := law.PureErr(func(n int) (string, error) {
		if n < 0 {
			return "", errTestDomain
		}
		return "ok", nil
	})
	if u(nil, "assay") != 5 || !b2(nil, "assay", 5) || b2(nil, "assay", 4) {
		t.Fatalf("Pure/Pure2 adapter output mismatch")
	}
	if s, err := pe(nil, 1); err != nil || s != "ok" {
		t.Fatalf("PureErr(1) = (%q, %v), want (\"ok\", nil)", s, err)
	}
	if _, err := pe(nil, -1); !errors.Is(err, errTestDomain) {
		t.Fatalf("PureErr(-1) err = %v, want errTestDomain", err)
	}

	// 2. PureFault, Fault.When, Fault.Check, and Bijection.Inverse value-copy immutability.
	wantErr := errors.New("negated")
	f0 := law.PureFault("negate", wantErr, func(v int) int { return -v })
	if f0.Name != "negate" || f0.Want != wantErr || f0.Pre != nil || f0.Post != nil || f0.Apply == nil {
		t.Fatalf("PureFault initial struct fields mismatch: %+v", f0)
	}
	if got := f0.Apply(nil, 9); got != -9 {
		t.Fatalf("PureFault Apply(9) = %d, want -9", got)
	}

	f1 := f0.When(func(v int) bool { return v > 0 })
	if f0.Pre != nil || f1.Pre == nil || !f1.Pre(3) || f1.Pre(0) || f1.Post != nil {
		t.Fatalf("Fault.When mutated receiver or misconfigured copy: f0.Pre=%v f1.Pre=%v", f0.Pre != nil, f1.Pre != nil)
	}
	f1Cleared := f1.When(nil)
	if f1.Pre == nil || f1Cleared.Pre != nil {
		t.Fatalf("Fault.When(nil) did not clear Pre without mutating f1")
	}

	f2 := f1.Check(func(base, faulted int, got error) string {
		if faulted != -base || got != wantErr {
			return "bad post"
		}
		return ""
	})
	if f1.Post != nil || f2.Post == nil || f2.Pre == nil || f2.Post(4, -4, wantErr) != "" || f2.Post(4, -3, wantErr) == "" {
		t.Fatalf("Fault.Check mutated receiver or misconfigured copy")
	}
	f2Cleared := (&f2).Check(nil)
	if f2.Post == nil || f2Cleared.Post != nil || f2Cleared.Pre == nil {
		t.Fatalf("(*Fault).Check(nil) did not clear Post without mutating f2")
	}

	fn0 := law.PureFaultFn(
		"negate-dynamic",
		func(v int) int { return -v },
		func(base, faulted int) int { return base - faulted },
	)
	if fn0.Name != "negate-dynamic" || fn0.Want != 0 || fn0.WantFn == nil || fn0.Pre != nil || fn0.Post != nil || fn0.Apply == nil {
		t.Fatalf("PureFaultFn initial struct fields mismatch: %+v", fn0)
	}
	if got := fn0.Apply(nil, 9); got != -9 {
		t.Fatalf("PureFaultFn Apply(9) = %d, want -9", got)
	}
	if gotWant := fn0.WantFn(9, -9); gotWant != 18 {
		t.Fatalf("PureFaultFn WantFn(9, -9) = %d, want 18", gotWant)
	}
	fn1 := fn0.When(func(v int) bool { return v > 0 }).Check(func(base, faulted, got int) string {
		if got != base-faulted {
			return "bad dynamic post"
		}
		return ""
	})
	if fn0.Pre != nil || fn0.Post != nil || fn1.WantFn == nil || fn1.Pre == nil || fn1.Post == nil || fn1.WantFn(5, -5) != 10 {
		t.Fatalf("PureFaultFn When/Check copy semantics mismatch")
	}

	bij := law.Bijection[int, string]{
		Forward: func(n int) (string, error) {
			if n == 1 {
				return "one", nil
			}
			return "", errTestEncode
		},
		Reverse: func(s string) (int, error) {
			if s == "one" {
				return 1, nil
			}
			return 0, errTestDecode
		},
	}
	inv := bij.Inverse()
	if got, err := inv.Forward("one"); err != nil || got != 1 {
		t.Fatalf("Bijection.Inverse Forward = (%d, %v), want (1, nil)", got, err)
	}
	if got, err := inv.Reverse(1); err != nil || got != "one" {
		t.Fatalf("Bijection.Inverse Reverse = (%q, %v), want (\"one\", nil)", got, err)
	}
}

func TestWithoutDrawsContractRefusalMatrixAcrossEvaluatorCallbacks(t *testing.T) {
	baseTemp := t.TempDir()
	intGen := assay.Range(1, 5)
	intDiff := law.Equal[int]()
	wantErr := errors.New("fault-err")
	errDiff := law.ErrIs(wantErr)

	miniDrv := assay.NewDriver([]assay.Operation[int, *int]{
		assay.Op("Inc", func(m *int) { *m++ }, func(_ *assay.T, s *int) { *s++ }),
	}, assay.WithSteps(1, 2))

	forbiddenActions := []struct {
		name string
		act  func(*assay.T)
		want string
	}{
		{
			name: "GenDraw",
			act: func(at *assay.T) {
				_ = assay.Bool().Draw(at, "illegal_draw")
			},
			want: "WithoutDraws",
		},
		{
			name: "Discard",
			act: func(at *assay.T) {
				at.Discard("illegal-discard")
			},
			want: "WithoutDraws",
		},
		{
			name: "DriverRun",
			act: func(at *assay.T) {
				m, s := 0, 0
				miniDrv.Run(at, &m, &s)
			},
			want: "WithoutDraws",
		},
	}

	for _, fa := range forbiddenActions {
		sites := []struct {
			name string
			prop func(*assay.T)
		}{
			{
				name: "Differential_SUT",
				prop: law.Differential(intGen, func(at *assay.T, x int) int {
					fa.act(at)
					return x
				}, law.Pure(func(x int) int { return x }), intDiff),
			},
			{
				name: "Differential_Ref",
				prop: law.Differential(intGen, law.Pure(func(x int) int { return x }), func(at *assay.T, x int) int {
					fa.act(at)
					return x
				}, intDiff),
			},
			{
				name: "DifferentialErr_SUT",
				prop: law.DifferentialErr(intGen, func(at *assay.T, x int) (int, error) {
					fa.act(at)
					return x, nil
				}, law.PureErr(func(x int) (int, error) { return x, nil }), intDiff, errDiff),
			},
			{
				name: "DifferentialErr_Ref",
				prop: law.DifferentialErr(intGen, law.PureErr(func(x int) (int, error) { return x, nil }), func(at *assay.T, x int) (int, error) {
					fa.act(at)
					return x, nil
				}, intDiff, errDiff),
			},
			{
				name: "Idempotent_Fn",
				prop: law.Idempotent(intGen, func(at *assay.T, x int) int {
					fa.act(at)
					return x
				}, intDiff),
			},
			{
				name: "Commutative_Op",
				prop: law.Commutative(intGen, func(at *assay.T, a, b int) int {
					fa.act(at)
					return a + b
				}, intDiff),
			},
			{
				name: "Associative_Op",
				prop: law.Associative(intGen, func(at *assay.T, a, b int) int {
					fa.act(at)
					return a + b
				}, intDiff),
			},
			{
				name: "JoinSemilattice_Join",
				prop: law.JoinSemilattice(intGen, func(at *assay.T, a, b int) int {
					fa.act(at)
					return max(a, b)
				}, intDiff),
			},
			{
				name: "SingleFault_BaselineEval",
				prop: law.SingleFault(intGen, func(at *assay.T, v int) error {
					fa.act(at)
					if v < 0 {
						return wantErr
					}
					return nil
				}, nil, errDiff, []law.Fault[int, error]{
					law.PureFault("neg", wantErr, func(v int) int { return -v }),
				}),
			},
			{
				name: "SingleFault_FaultedEval",
				prop: law.SingleFault(intGen, func(at *assay.T, v int) error {
					if v < 0 {
						fa.act(at)
						return wantErr
					}
					return nil
				}, nil, errDiff, []law.Fault[int, error]{
					law.PureFault("neg", wantErr, func(v int) int { return -v }),
				}),
			},
			{
				name: "SingleFault_FaultWantFn",
				prop: func() func(*assay.T) {
					var capturedT *assay.T
					return law.SingleFault(intGen, law.Pure(func(v int) error {
						if v < 0 {
							return wantErr
						}
						return nil
					}), nil, errDiff, []law.Fault[int, error]{
						{
							Name: "neg-with-wantfn",
							Apply: func(at *assay.T, v int) int {
								capturedT = at
								return -v
							},
							WantFn: func(_, _ int) error {
								fa.act(capturedT)
								return wantErr
							},
						},
					})
				}(),
			},
			{
				name: "SingleFault_FaultPost",
				prop: func() func(*assay.T) {
					var capturedT *assay.T
					return law.SingleFault(intGen, law.Pure(func(v int) error {
						if v < 0 {
							return wantErr
						}
						return nil
					}), nil, errDiff, []law.Fault[int, error]{
						{
							Name: "neg-with-post",
							Apply: func(at *assay.T, v int) int {
								capturedT = at
								return -v
							},
							Want: wantErr,
							Post: func(_, _ int, _ error) string {
								fa.act(capturedT)
								return ""
							},
						},
					})
				}(),
			},
		}

		for _, site := range sites {
			caseName := site.name + "_" + fa.name
			st, diag := expectCheckFail(
				t,
				baseTemp,
				"WithoutDraws_"+caseName,
				site.prop,
				[]assay.Option{assay.WithChecks(10), assay.WithSeed(1)},
				fa.want,
			)
			if st.ShrinkTrials != 0 || strings.Contains(diag, "ASSAY_REPLAY=") {
				t.Fatalf("%s: expected non-shrinkable WithoutDraws contract failure, got stats=%+v diag=%s",
					caseName, st, diag)
			}
		}
	}

	// Paired positive control: Gen.Draw and conditional t.Discard inside Fault.Apply
	// execute outside WithoutDraws and succeed cleanly.
	applyDrawProp := law.SingleFault(
		assay.Range(1, 10),
		law.Pure(func(v int) error {
			if v < 0 {
				return wantErr
			}
			return nil
		}),
		nil,
		errDiff,
		[]law.Fault[int, error]{
			{
				Name: "draw-and-conditional-discard-in-apply",
				Apply: func(at *assay.T, v int) int {
					delta := assay.Range(0, 3).Draw(at, "delta")
					if delta == 0 {
						at.Discard("zero delta skipped in Apply")
					}
					return -(v + delta)
				},
				Want: wantErr,
			},
		},
	)
	if stOK := expectCheckPass(t, baseTemp, "SingleFault_ApplyDrawsAllowed", applyDrawProp, assay.WithChecks(30), assay.WithSeed(7)); stOK.Checks != 30 {
		t.Fatalf("SingleFault Apply draws/discards Checks = %d, want 30", stOK.Checks)
	}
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
		assertPrefixedPanic(t, "assay: ", "second Check on live *testing.T", func() {
			assay.Check(st, noopProp, assay.WithChecks(3), assay.WithSeed(1), assay.WithEnv(nil))
		}, "assay: Check called more than once on", "wrap each Check in its own t.Run subtest")

		assertPrefixedPanic(t, "assay: ", "second Check on live *testing.T with malformed env", func() {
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
	assertPrefixedPanic(t, "assay: ", "Check on completed *testing.T", func() {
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
		assertPrefixedPanic(t, "assay: ", "Check "+tc.name, func() {
			assay.Check(tc.tb, noopProp)
		}, "assay: Check requires non-nil TB")
		assertPrefixedPanic(t, "assay: ", "AssertShrinks "+tc.name, func() {
			assay.AssertShrinks(
				tc.tb,
				intGen,
				func(v int) bool { return v > 0 },
				func(v int) bool { return v == 1 },
			)
		}, "assay: AssertShrinks requires non-nil TB")
	}

	// 5. Public assay.Check and assay.AssertShrinks reject active and inactive (*assay.T).TestingTB()
	//    upfront with the nested or leaked *assay.T panic message, and standalone Driver.Replay on a
	//    real *testing.T executes 2-level tb.Helper() chains cleanly.
	var postTrialBridge testing.TB
	t.Run("testing-tb-bridge-nested-and-leaked-refusal", func(st *testing.T) {
		assay.Check(st, func(at *assay.T) {
			_ = assay.Bool().Draw(at, "b")
			postTrialBridge = at.TestingTB()
			assertPrefixedPanic(t, "assay: ", "active TestingTB() to Check", func() {
				assay.Check(at.TestingTB(), noopProp)
			}, "assay: nested or leaked *assay.T passed as outer TB to Check")
			assertPrefixedPanic(t, "assay: ", "active TestingTB() to AssertShrinks", func() {
				assay.AssertShrinks(
					at.TestingTB(),
					intGen,
					func(v int) bool { return v > 0 },
					func(v int) bool { return v == 1 },
				)
			}, "assay: nested or leaked *assay.T passed as outer TB to AssertShrinks")
		}, assay.WithChecks(1), assay.WithEnv(nil))
	})
	assertPrefixedPanic(t, "assay: ", "inactive TestingTB() to Check", func() {
		assay.Check(postTrialBridge, noopProp)
	}, "assay: nested or leaked *assay.T passed as outer TB to Check")
	assertPrefixedPanic(t, "assay: ", "inactive TestingTB() to AssertShrinks", func() {
		assay.AssertShrinks(
			postTrialBridge,
			intGen,
			func(v int) bool { return v > 0 },
			func(v int) bool { return v == 1 },
		)
	}, "assay: nested or leaked *assay.T passed as outer TB to AssertShrinks")

	t.Run("standalone-replay-real-testing-t-helper-chain", func(st *testing.T) {
		innerLogHelper := func(tb testing.TB) {
			tb.Helper()
			tb.Logf("standalone bridge log via 2-level helper")
		}
		outerLogHelper := func(tb testing.TB) {
			tb.Helper()
			innerLogHelper(tb)
		}
		logged := false
		opLog := assay.Op("LogViaBridge", func(m *int) { *m++ }, func(et *assay.T, _ *int) {
			outerLogHelper(et.TestingTB())
			logged = true
		})
		m, s := 0, 0
		assay.NewDriver([]assay.Operation[int, *int]{opLog}).Replay(st, &m, &s, opLog.Call())
		if !logged {
			st.Fatalf("standalone Replay did not run opLog")
		}
	})
}
