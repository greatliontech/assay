package law_test

import (
	"errors"
	"testing"

	"github.com/greatliontech/assay"
	"github.com/greatliontech/assay/law"
)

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

	// Differential
	assertLawPanics(t, "Differential nil gen", func() {
		law.Differential(nilGen, goodOracle, goodOracle, intDiff, errDiff)
	}, "Differential requires non-nil *assay.Gen")
	assertLawPanics(t, "Differential nil sut", func() {
		law.Differential(intGen, nil, goodOracle, intDiff, errDiff)
	}, "Differential requires non-nil sut")
	assertLawPanics(t, "Differential nil ref", func() {
		law.Differential(intGen, goodOracle, nil, intDiff, errDiff)
	}, "Differential requires non-nil ref")
	assertLawPanics(t, "Differential nil valDiff", func() {
		law.Differential(intGen, goodOracle, goodOracle, nilDiff, errDiff)
	}, "Differential requires non-nil Diff")
	assertLawPanics(t, "Differential nil errDiff", func() {
		law.Differential(intGen, goodOracle, goodOracle, intDiff, nilErrDiff)
	}, "Differential requires non-nil ErrDiff")

	// TotalOrder (note: nil diff IS permitted!)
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

	// SingleFault
	wantErr := errors.New("invalid int")
	goodValidate := func(v int) error {
		if v < 0 {
			return wantErr
		}
		return nil
	}
	goodFault := law.Fault[int]{
		Name:  "negative",
		Apply: func(_ *assay.T, _ int) int { return -1 },
		Want:  wantErr,
	}
	assertLawPanics(t, "SingleFault nil gen", func() {
		law.SingleFault(nilGen, goodValidate, errDiff, goodFault)
	}, "SingleFault requires non-nil *assay.Gen")
	assertLawPanics(t, "SingleFault nil validate", func() {
		law.SingleFault(intGen, nil, errDiff, goodFault)
	}, "SingleFault requires non-nil validate callback")
	assertLawPanics(t, "SingleFault nil errDiff", func() {
		law.SingleFault(intGen, goodValidate, nilErrDiff, goodFault)
	}, "SingleFault requires non-nil ErrDiff")
	assertLawPanics(t, "SingleFault empty faults", func() {
		law.SingleFault(intGen, goodValidate, errDiff)
	}, "SingleFault requires at least one Fault")
	assertLawPanics(t, "SingleFault empty Fault.Name", func() {
		law.SingleFault(intGen, goodValidate, errDiff, goodFault, law.Fault[int]{
			Name:  "",
			Apply: goodFault.Apply,
			Want:  wantErr,
		})
	}, "SingleFault requires non-empty valid UTF-8 Fault.Name")
	assertLawPanics(t, "SingleFault invalid UTF-8 Fault.Name", func() {
		law.SingleFault(intGen, goodValidate, errDiff, goodFault, law.Fault[int]{
			Name:  "bad-\xff-utf8",
			Apply: goodFault.Apply,
			Want:  wantErr,
		})
	}, "SingleFault requires non-empty valid UTF-8 Fault.Name")
	assertLawPanics(t, "SingleFault duplicate Fault.Name", func() {
		law.SingleFault(intGen, goodValidate, errDiff, goodFault, goodFault)
	}, "SingleFault duplicate Fault.Name: negative")
	assertLawPanics(t, "SingleFault nil Fault.Apply", func() {
		law.SingleFault(intGen, goodValidate, errDiff, goodFault, law.Fault[int]{
			Name: "missing-apply",
			Want: wantErr,
		})
	}, "SingleFault requires non-nil Fault.Apply")
	assertLawPanics(t, "SingleFault nil Fault.Want", func() {
		law.SingleFault(intGen, goodValidate, errDiff, goodFault, law.Fault[int]{
			Name:  "missing-want",
			Apply: goodFault.Apply,
		})
	}, "SingleFault requires non-nil Fault.Want")
}
