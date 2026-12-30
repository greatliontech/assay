package choicetree

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

// Closed 1-to-1 per-emitter refusal fault matrix with paired positive
// and negative controls using errors.Is and negative !errors.Is assertions.

func TestMustExhaustRefusalFaultMatrix(t *testing.T) {
	rng := rand.New(rand.NewPCG(909, 1010))

	// Helper to assert exact RefusalError sentinel and non-match against a distinct sentinel.
	assertRefusal := func(t *testing.T, err error, want RefusalError) {
		t.Helper()
		if err == nil {
			t.Fatalf("expected error %q, got nil", want)
		}
		if !errors.Is(err, want) {
			t.Fatalf("errors.Is(%v, %v) = false", err, want)
		}
		other := ErrCardOverflow
		if want == ErrCardOverflow {
			other = ErrNonSingletonFloat
		}
		if errors.Is(err, other) {
			t.Fatalf("errors.Is(%v, %v) = true, want false", err, other)
		}
	}

	// 1. ErrCardOverflow: full 2^64 signed Int, unsigned Uint, ChooseU64, and Bytes/Runes
	//    full-domain overflow checked deterministically BEFORE length sampling.
	t.Run("Int_overflow_MustExhaust_vs_AUTO", func(t *testing.T) {
		// Positive control: AUTO mode succeeds on full int64 range.
		autoTree := newCheckedTree(t)
		wa := autoTree.StartTrial(rng, 0, 2, false)
		if _, err := wa.ChooseInt(math.MinInt64, math.MaxInt64, 0, DistBiased); err != nil {
			t.Fatalf("AUTO full int64 failed: %v", err)
		}
		wa.Commit()

		// Positive control: MustExhaust succeeds on [MinInt64+1, MaxInt64] (card == MaxUint64, no overflow).
		okTree := newCheckedTree(t)
		wo := okTree.StartTrial(rng, 0, 0, true)
		if _, err := wo.ChooseInt(math.MinInt64+1, math.MaxInt64, 0, DistUniform); err != nil {
			t.Fatalf("MustExhaust card==MaxUint64 failed: %v", err)
		}

		// Fault control: MustExhaust on [MinInt64, MaxInt64] -> ErrCardOverflow.
		exhTree := newCheckedTree(t)
		we := exhTree.StartTrial(rng, 0, 0, true)
		_, err := we.ChooseInt(math.MinInt64, math.MaxInt64, 0, DistUniform)
		assertRefusal(t, err, ErrCardOverflow)
	})

	t.Run("Uint_overflow_MustExhaust_vs_AUTO", func(t *testing.T) {
		autoTree := newCheckedTree(t)
		wa := autoTree.StartTrial(rng, 0, 2, false)
		if _, err := wa.ChooseUint(0, math.MaxUint64, 0, DistUniform); err != nil {
			t.Fatalf("AUTO full uint64 failed: %v", err)
		}
		wa.Commit()

		exhTree := newCheckedTree(t)
		we := exhTree.StartTrial(rng, 0, 0, true)
		_, err := we.ChooseUint(0, math.MaxUint64, 0, DistUniform)
		assertRefusal(t, err, ErrCardOverflow)
	})

	t.Run("Bytes_full_domain_overflow_before_length_sampling", func(t *testing.T) {
		// FullByteAlphabet over [0, 8]: 256^8 overflows uint64!
		// Even though minBytes == 0 is small, MustExhaust MUST refuse deterministically
		// before sampling length (on trial 0, regardless of RNG).
		full := ir.FullByteAlphabet()
		autoTree := newCheckedTree(t)
		wa := autoTree.StartTrial(rng, 0, 2, false)
		if _, err := wa.ChooseBytes(0, 8, LenSmall, full); err != nil {
			t.Fatalf("AUTO Bytes(0,8) failed: %v", err)
		}

		okTree := newCheckedTree(t)
		wo := okTree.StartTrial(rng, 0, 0, true)
		if _, err := wo.ChooseBytes(0, 7, LenSmall, full); err != nil {
			t.Fatalf("MustExhaust Bytes(0,7) (fits uint64) failed: %v", err)
		}

		exhTree := newCheckedTree(t)
		we := exhTree.StartTrial(rng, 0, 0, true)
		_, err := we.ChooseBytes(0, 8, LenSmall, full)
		assertRefusal(t, err, ErrCardOverflow)
	})

	t.Run("Runes_full_domain_overflow_before_length_sampling", func(t *testing.T) {
		// UTF8 over [0, 4]: 1112064^4 overflows uint64, whereas [0, 3] fits.
		u8 := ir.UTF8Alphabet()
		autoTree := newCheckedTree(t)
		wa := autoTree.StartTrial(rng, 0, 2, false)
		if _, err := wa.ChooseRunes(0, 4, LenSmall, u8); err != nil {
			t.Fatalf("AUTO Runes(0,4) failed: %v", err)
		}

		okTree := newCheckedTree(t)
		wo := okTree.StartTrial(rng, 0, 0, true)
		if _, err := wo.ChooseRunes(0, 3, LenSmall, u8); err != nil {
			t.Fatalf("MustExhaust Runes(0,3) (fits uint64) failed: %v", err)
		}

		exhTree := newCheckedTree(t)
		we := exhTree.StartTrial(rng, 0, 0, true)
		_, err := we.ChooseRunes(0, 4, LenSmall, u8)
		assertRefusal(t, err, ErrCardOverflow)
	})

	// 2. ErrNonSingletonFloat: non-singleton float refuses under MustExhaust,
	//    while singleton succeeds under MustExhaust and non-singleton succeeds under AUTO.
	t.Run("Float_non_singleton_MustExhaust_vs_AUTO", func(t *testing.T) {
		lo, hi, _ := ir.Float64RangeBounds(0.0, 1.0, 0)
		autoTree := newCheckedTree(t)
		wa := autoTree.StartTrial(rng, 0, 2, false)
		if _, err := wa.ChooseFloatRank(64, 0, lo, hi, DistBiased); err != nil {
			t.Fatalf("AUTO FloatRank failed: %v", err)
		}
		if _, err := wa.ChooseFloatRank(64, 0, lo, hi, DistUniform); err != nil {
			t.Fatalf("AUTO uniform FloatRank failed: %v", err)
		}

		exhTree := newCheckedTree(t)
		we := exhTree.StartTrial(rng, 0, 0, true)
		if r, err := we.ChooseFloatRank(64, 0, lo, lo, DistBiased); err != nil || r != lo {
			t.Fatalf("MustExhaust singleton FloatRank = (%d,%v)", r, err)
		}
		rBad, err := we.ChooseFloatRank(64, 0, lo, hi, DistBiased)
		if rBad != 0 {
			t.Fatalf("MustExhaust non-singleton FloatRank returned non-zero %d on error", rBad)
		}
		assertRefusal(t, err, ErrNonSingletonFloat)
	})

	// 3. ErrDomainExhausted across every draw method on exhausted or invalid domains.
	t.Run("ErrDomainExhausted_all_methods", func(t *testing.T) {
		// Exhaust a 2-value Bool domain, then draw once more without resetting.
		bTree := newCheckedTree(t)
		for i := range 2 {
			w := bTree.StartTrial(rng, i, 0, true)
			if _, err := w.ChooseBool(0.5); err != nil {
				t.Fatalf("bool %d: %v", i, err)
			}
			w.Commit()
		}
		wb := bTree.StartTrial(rng, 2, 0, true)
		_, err := wb.ChooseBool(0.5)
		assertRefusal(t, err, ErrDomainExhausted)

		// Exhaust a 2-arm Choice domain, then draw once more + empty/all-zero weights.
		cTree := newCheckedTree(t)
		for i := range 2 {
			w := cTree.StartTrial(rng, i, 0, true)
			if _, err := w.ChooseChoice([]uint32{1, 1}, nil, 0, DefaultMaxRecDepth); err != nil {
				t.Fatalf("choice %d: %v", i, err)
			}
			w.Commit()
		}
		wc := cTree.StartTrial(rng, 2, 0, true)
		_, err = wc.ChooseChoice([]uint32{1, 1}, nil, 0, DefaultMaxRecDepth)
		assertRefusal(t, err, ErrDomainExhausted)
		_, err = wc.ChooseChoice([]uint32{0, 0}, nil, 0, DefaultMaxRecDepth)
		assertRefusal(t, err, ErrDomainExhausted)

		// Exhaust a 2-value small U64 domain & biased U64 domain & large (>256) domain.
		uTree := newCheckedTree(t)
		for i := range 2 {
			w := uTree.StartTrial(rng, i, 0, true)
			if _, err := w.ChooseU64(5, 6, nil, nil); err != nil {
				t.Fatalf("u64 %d: %v", i, err)
			}
			w.Commit()
		}
		wu := uTree.StartTrial(rng, 2, 0, true)
		_, err = wu.ChooseU64(5, 6, nil, nil)
		assertRefusal(t, err, ErrDomainExhausted)
		// Biased sampler on exhausted branch hits NearestUnexhausted -> ErrDomainExhausted.
		wu2 := uTree.StartTrial(rng, 3, 0, false)
		_, err = wu2.ChooseU64(5, 6, func(*rand.Rand) uint64 { return 5 }, nil)
		assertRefusal(t, err, ErrDomainExhausted)

		// Exhaust a large (>256) domain [0, 300] so Step 5 NearestUnexhausted returns ErrDomainExhausted.
		bigTree := newCheckedTree(t)
		for i := range 301 {
			w := bigTree.StartTrial(rng, i, 0, true)
			if _, err := w.ChooseU64(0, 300, nil, nil); err != nil {
				t.Fatalf("big %d: %v", i, err)
			}
			w.Commit()
		}
		wbig := bigTree.StartTrial(rng, 301, 0, true)
		_, err = wbig.ChooseU64(0, 300, nil, nil)
		assertRefusal(t, err, ErrDomainExhausted)

		// Invalid/empty bounds across all typed Choose* entrypoints.
		emptyTree := newCheckedTree(t)
		we := emptyTree.StartTrial(rng, 0, 0, false)
		_, err = we.ChooseU64(10, 5, nil, nil)
		assertRefusal(t, err, ErrDomainExhausted)
		_, err = we.ChooseInt(10, 5, 0, DistUniform)
		assertRefusal(t, err, ErrDomainExhausted)
		_, err = we.ChooseUint(10, 5, 0, DistUniform)
		assertRefusal(t, err, ErrDomainExhausted)
		rBadBits, err := we.ChooseFloatRank(16, 0, 0, 1, DistUniform)
		if rBadBits != 0 {
			t.Fatalf("ChooseFloatRank invalid bits returned non-zero %d on error", rBadBits)
		}
		assertRefusal(t, err, ErrDomainExhausted)

		// Paired valid vs out-of-space (bits, flags) validation at ChooseFloatRank entry.
		max64Sub, _ := ir.FloatMaxRank(64, ir.FloatSubnormal)
		if _, err := we.ChooseFloatRank(64, ir.FloatSubnormal, max64Sub-1, max64Sub, DistUniform); err != nil {
			t.Fatalf("valid ChooseFloatRank(64, FloatSubnormal) at spaceMax failed: %v", err)
		}
		if rOutFlags, err := we.ChooseFloatRank(64, 0, max64Sub-1, max64Sub, DistUniform); rOutFlags != 0 || err != ErrDomainExhausted {
			t.Fatalf("ChooseFloatRank(64, 0) above flags=0 spaceMax = (%d, %v), want (0, ErrDomainExhausted)", rOutFlags, err)
		}
		if rOut32, err := we.ChooseFloatRank(32, ir.FloatSubnormal, max64Sub-1, max64Sub, DistUniform); rOut32 != 0 || err != ErrDomainExhausted {
			t.Fatalf("ChooseFloatRank(32, FloatSubnormal) above 32-bit spaceMax = (%d, %v), want (0, ErrDomainExhausted)", rOut32, err)
		}
		_, err = we.ChooseLen(-1, 5, LenSmall)
		assertRefusal(t, err, ErrDomainExhausted)
		_, err = we.ChooseLen(5, 2, LenSmall)
		assertRefusal(t, err, ErrDomainExhausted)
		_, err = we.ChooseBytes(-1, 2, LenSmall, ir.FullByteAlphabet())
		assertRefusal(t, err, ErrDomainExhausted)
		_, err = we.ChooseBytes(0, 2, LenSmall, ir.ByteAlphabet{})
		assertRefusal(t, err, ErrDomainExhausted)
		_, err = we.ChooseRunes(-1, 2, LenSmall, ir.UTF8Alphabet())
		assertRefusal(t, err, ErrDomainExhausted)
		_, err = we.ChooseRunes(0, 2, LenSmall, ir.RuneAlphabet{})
		assertRefusal(t, err, ErrDomainExhausted)
		_, err = we.ChooseRune(ir.RuneAlphabet{})
		assertRefusal(t, err, ErrDomainExhausted)
	})
}

func TestRefusalErrorFormatting(t *testing.T) {
	if got := ErrCardOverflow.Error(); got != "cardinality overflows uint64 under MustExhaust" {
		t.Fatalf("ErrCardOverflow.Error() = %q", got)
	}
	if got := ErrNonSingletonFloat.Error(); got != "non-singleton float draw is forbidden under MustExhaust" {
		t.Fatalf("ErrNonSingletonFloat.Error() = %q", got)
	}
	if got := ErrDomainExhausted.Error(); got != "choice domain exhausted" {
		t.Fatalf("ErrDomainExhausted.Error() = %q", got)
	}
}
