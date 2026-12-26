package ir

import (
	"math"
	"reflect"
	"slices"
	"testing"
	"unicode"
)

// Pillar 2: Constructive ground-truth models & exhaustive discrete matrices.

func TestFloatRankExactCountsAndOrigins(t *testing.T) {
	// Verify exact global origin (rank 0) and exact counts across all 8 flag combos.
	for _, flags := range []FloatFlags{
		0, FloatSubnormal, FloatInf, FloatNaN,
		FloatSubnormal | FloatInf, FloatSubnormal | FloatNaN, FloatInf | FloatNaN,
		FloatSubnormal | FloatInf | FloatNaN,
	} {
		// Exact closed-form counts derived directly from IEEE-754 layout (REQ-eng-float-rank).
		var infOff, nanOff uint64
		if flags&FloatInf != 0 {
			infOff = 1
		}
		if flags&FloatNaN != 0 {
			nanOff = 1
		}
		var sub32Cnt, sub64Cnt uint64
		if flags&FloatSubnormal != 0 {
			sub32Cnt = (uint64(1) << 23) - 1
			sub64Cnt = (uint64(1) << 52) - 1
		}
		const (
			norm32Cnt = uint64(0xfe) << 23
			norm64Cnt = uint64(0x7fe) << 52
		)
		wantNegZ32 := infOff + norm32Cnt + sub32Cnt
		wantPosZ32 := wantNegZ32 + 1
		wantMaxR32 := 2*infOff + 2*norm32Cnt + 2*sub32Cnt + 1 + nanOff
		if got, ok := FloatNegZeroRank(32, flags); !ok || got != wantNegZ32 {
			t.Fatalf("f32 flags=%d negZeroRank = (%d,%v), want %d", flags, got, ok, wantNegZ32)
		}
		if got, ok := FloatPosZeroRank(32, flags); !ok || got != wantPosZ32 {
			t.Fatalf("f32 flags=%d posZeroRank = (%d,%v), want %d", flags, got, ok, wantPosZ32)
		}
		if got, ok := FloatMaxRank(32, flags); !ok || got != wantMaxR32 {
			t.Fatalf("f32 flags=%d maxRank = (%d,%v), want %d", flags, got, ok, wantMaxR32)
		}
		if flags&FloatSubnormal != 0 {
			// Verify +/-maxSubnormal and +/-minNormal are distinct and strictly adjacent.
			rNegNorm, ok1 := Float32ToRank(-math.Float32frombits(f32MinNormal), flags)
			rNegSub, ok2 := Float32ToRank(-math.Float32frombits(f32MinNormal-1), flags)
			rPosSub, ok3 := Float32ToRank(math.Float32frombits(f32MinNormal-1), flags)
			rPosNorm, ok4 := Float32ToRank(math.Float32frombits(f32MinNormal), flags)
			if !ok1 || !ok2 || !ok3 || !ok4 || rNegSub != rNegNorm+1 || rPosNorm != rPosSub+1 {
				t.Fatalf("f32 flags=%d normal/subnormal transition broken: -norm=%d -sub=%d +sub=%d +norm=%d",
					flags, rNegNorm, rNegSub, rPosSub, rPosNorm)
			}
		}

		// Float32
		r0, ok := RankToFloat32(0, flags)
		if !ok {
			t.Fatalf("f32 rank 0 failed flags=%d", flags)
		}
		if flags&FloatInf != 0 {
			if !math.IsInf(float64(r0), -1) {
				t.Fatalf("f32 flags=%d rank 0 = %v, want -Inf", flags, r0)
			}
		} else if r0 != -math.MaxFloat32 {
			t.Fatalf("f32 flags=%d rank 0 = %v, want -MaxFloat32", flags, r0)
		}

		maxR32, _ := FloatMaxRank(32, flags)
		top32, ok := RankToFloat32(maxR32, flags)
		if !ok {
			t.Fatalf("f32 maxRank decode failed flags=%d", flags)
		}
		switch {
		case flags&FloatNaN != 0:
			if math.Float32bits(top32) != CanonicalNaN32Bits {
				t.Fatalf("f32 flags=%d top bits=%08x want canonical NaN", flags, math.Float32bits(top32))
			}
		case flags&FloatInf != 0:
			if !math.IsInf(float64(top32), +1) {
				t.Fatalf("f32 flags=%d top=%v want +Inf", flags, top32)
			}
		default:
			if top32 != math.MaxFloat32 {
				t.Fatalf("f32 flags=%d top=%v want +MaxFloat32", flags, top32)
			}
		}

		// Verify illegal values are rejected when their flag is clear.
		sub32 := math.Float32frombits(1)
		if _, ok := Float32ToRank(sub32, flags); ok != (flags&FloatSubnormal != 0) {
			t.Fatalf("f32 +subnormal legality mismatch flags=%d: got %v", flags, ok)
		}
		if _, ok := Float32ToRank(-sub32, flags); ok != (flags&FloatSubnormal != 0) {
			t.Fatalf("f32 -subnormal legality mismatch flags=%d: got %v", flags, ok)
		}
		if _, ok := Float32ToRank(float32(math.Inf(1)), flags); ok != (flags&FloatInf != 0) {
			t.Fatalf("f32 +Inf legality mismatch flags=%d: got %v", flags, ok)
		}
		if _, ok := Float32ToRank(float32(math.Inf(-1)), flags); ok != (flags&FloatInf != 0) {
			t.Fatalf("f32 -Inf legality mismatch flags=%d: got %v", flags, ok)
		}
		// Non-canonical signaling NaN still maps to the canonical NaN rank when FloatNaN is enabled,
		// and CanonicalFloat32Bits / Float32Event normalize it directly.
		sNaN32 := math.Float32frombits(0x7f800001)
		if CanonicalFloat32Bits(sNaN32) != CanonicalNaN32Bits {
			t.Fatalf("CanonicalFloat32Bits(sNaN32) = %08x", CanonicalFloat32Bits(sNaN32))
		}
		if Float32Event(sNaN32).UintVal != uint64(CanonicalNaN32Bits) {
			t.Fatalf("Float32Event(sNaN32).UintVal = %08x", Float32Event(sNaN32).UintVal)
		}
		if r, ok := Float32ToRank(sNaN32, flags); ok != (flags&FloatNaN != 0) || (ok && r != maxR32) {
			t.Fatalf("f32 NaN legality mismatch flags=%d: got (%d,%v)", flags, r, ok)
		}

		// Float64 exact closed-form counts, origin & top.
		wantNegZ64 := infOff + norm64Cnt + sub64Cnt
		wantPosZ64 := wantNegZ64 + 1
		wantMaxR64 := 2*infOff + 2*norm64Cnt + 2*sub64Cnt + 1 + nanOff
		if got, ok := FloatNegZeroRank(64, flags); !ok || got != wantNegZ64 {
			t.Fatalf("f64 flags=%d negZeroRank = (%d,%v), want %d", flags, got, ok, wantNegZ64)
		}
		if got, ok := FloatPosZeroRank(64, flags); !ok || got != wantPosZ64 {
			t.Fatalf("f64 flags=%d posZeroRank = (%d,%v), want %d", flags, got, ok, wantPosZ64)
		}
		if got, ok := FloatMaxRank(64, flags); !ok || got != wantMaxR64 {
			t.Fatalf("f64 flags=%d maxRank = (%d,%v), want %d", flags, got, ok, wantMaxR64)
		}
		if flags&FloatSubnormal != 0 {
			rNegNorm, ok1 := Float64ToRank(-math.Float64frombits(f64MinNormal), flags)
			rNegSub, ok2 := Float64ToRank(-math.Float64frombits(f64MinNormal-1), flags)
			rPosSub, ok3 := Float64ToRank(math.Float64frombits(f64MinNormal-1), flags)
			rPosNorm, ok4 := Float64ToRank(math.Float64frombits(f64MinNormal), flags)
			if !ok1 || !ok2 || !ok3 || !ok4 || rNegSub != rNegNorm+1 || rPosNorm != rPosSub+1 {
				t.Fatalf("f64 flags=%d normal/subnormal transition broken: -norm=%d -sub=%d +sub=%d +norm=%d",
					flags, rNegNorm, rNegSub, rPosSub, rPosNorm)
			}
		}
		r064, ok := RankToFloat64(0, flags)
		if !ok {
			t.Fatalf("f64 rank 0 failed flags=%d", flags)
		}
		if flags&FloatInf != 0 {
			if !math.IsInf(r064, -1) {
				t.Fatalf("f64 flags=%d rank 0 = %v, want -Inf", flags, r064)
			}
		} else if r064 != -math.MaxFloat64 {
			t.Fatalf("f64 flags=%d rank 0 = %v, want -MaxFloat64", flags, r064)
		}
		maxR64, _ := FloatMaxRank(64, flags)
		top64, _ := RankToFloat64(maxR64, flags)
		switch {
		case flags&FloatNaN != 0:
			if math.Float64bits(top64) != CanonicalNaN64Bits {
				t.Fatalf("f64 flags=%d top bits=%016x want canonical NaN", flags, math.Float64bits(top64))
			}
		case flags&FloatInf != 0:
			if !math.IsInf(top64, +1) {
				t.Fatalf("f64 flags=%d top=%v want +Inf", flags, top64)
			}
		default:
			if top64 != math.MaxFloat64 {
				t.Fatalf("f64 flags=%d top=%v want +MaxFloat64", flags, top64)
			}
		}
		sub64 := math.Float64frombits(1)
		if _, ok := Float64ToRank(sub64, flags); ok != (flags&FloatSubnormal != 0) {
			t.Fatalf("f64 +subnormal legality mismatch flags=%d", flags)
		}
		if _, ok := Float64ToRank(-sub64, flags); ok != (flags&FloatSubnormal != 0) {
			t.Fatalf("f64 -subnormal legality mismatch flags=%d", flags)
		}
		if _, ok := Float64ToRank(math.Inf(1), flags); ok != (flags&FloatInf != 0) {
			t.Fatalf("f64 +Inf legality mismatch flags=%d", flags)
		}
		if _, ok := Float64ToRank(math.Inf(-1), flags); ok != (flags&FloatInf != 0) {
			t.Fatalf("f64 -Inf legality mismatch flags=%d", flags)
		}
		sNaN64 := math.Float64frombits(0xfff0000000000001)
		if CanonicalFloat64Bits(sNaN64) != CanonicalNaN64Bits {
			t.Fatalf("CanonicalFloat64Bits(sNaN64) = %016x", CanonicalFloat64Bits(sNaN64))
		}
		if Float64Event(sNaN64).UintVal != CanonicalNaN64Bits {
			t.Fatalf("Float64Event(sNaN64).UintVal = %016x", Float64Event(sNaN64).UintVal)
		}
		if r, ok := Float64ToRank(sNaN64, flags); ok != (flags&FloatNaN != 0) || (ok && r != maxR64) {
			t.Fatalf("f64 NaN legality mismatch flags=%d", flags)
		}
	}
}

func TestFloatRangeInwardClampingAndTargets(t *testing.T) {
	negZero64 := math.Copysign(0, -1)
	posZero64 := 0.0
	posSub1 := math.Float64frombits(1)
	posSub2 := math.Float64frombits(10)
	negSub1 := -posSub2
	negSub2 := -posSub1
	minNorm64 := math.Float64frombits(f64MinNormal)

	negZ, _ := FloatNegZeroRank(64, 0)
	posZ, _ := FloatPosZeroRank(64, 0)

	// Valid -0.0..+0.0 has exactly 2 ranks; +0.0..1.0 and -1.0..-0.0 preserve exact zero endpoints
	// without falsely clamping +/-0.0 as subnormals when FloatSubnormal is off.
	lo, hi, ok := Float64RangeBounds(negZero64, posZero64, 0)
	if !ok || hi != lo+1 {
		t.Fatalf("Float64RangeBounds(-0,+0) = (%d,%d,%v), want consecutive pair", lo, hi, ok)
	}
	wantOne64, _ := Float64ToRank(1.0, 0)
	wantNegOne64, _ := Float64ToRank(-1.0, 0)
	if lo, hi, ok := Float64RangeBounds(posZero64, 1.0, 0); !ok || lo != posZ || hi != wantOne64 {
		t.Fatalf("Float64RangeBounds(+0,1,0) = (%d,%d,%v), want (%d,%d,true)", lo, hi, ok, posZ, wantOne64)
	}
	if lo, hi, ok := Float64RangeBounds(-1.0, negZero64, 0); !ok || lo != wantNegOne64 || hi != negZ {
		t.Fatalf("Float64RangeBounds(-1,-0,0) = (%d,%d,%v), want (%d,%d,true)", lo, hi, ok, wantNegOne64, negZ)
	}
	if lo, hi, ok := Float64RangeBounds(posZero64, posZero64, 0); !ok || lo != posZ || hi != posZ {
		t.Fatalf("Float64RangeBounds(+0,+0,0) = (%d,%d,%v), want (%d,%d,true)", lo, hi, ok, posZ, posZ)
	}
	posZ32, _ := FloatPosZeroRank(32, 0)
	negZ32, _ := FloatNegZeroRank(32, 0)
	wantOne32, _ := Float32ToRank(1.0, 0)
	wantNegOne32, _ := Float32ToRank(-1.0, 0)
	if lo, hi, ok := Float32RangeBounds(0.0, 1.0, 0); !ok || lo != posZ32 || hi != wantOne32 {
		t.Fatalf("Float32RangeBounds(+0,1,0) = (%d,%d,%v), want (%d,%d,true)", lo, hi, ok, posZ32, wantOne32)
	}
	if lo, hi, ok := Float32RangeBounds(-1.0, float32(math.Copysign(0, -1)), 0); !ok || lo != wantNegOne32 || hi != negZ32 {
		t.Fatalf("Float32RangeBounds(-1,-0,0) = (%d,%d,%v), want (%d,%d,true)", lo, hi, ok, wantNegOne32, negZ32)
	}
	// Total-order inversion +0.0..-0.0 rejected.
	if _, _, ok := Float64RangeBounds(posZero64, negZero64, 0); ok {
		t.Fatalf("Float64RangeBounds(+0,-0) unexpectedly succeeded")
	}
	// Range spanning [-1, 1] shrinks to +0.0.
	loMid, hiMid, ok := Float64RangeBounds(-1.0, 1.0, 0)
	if !ok {
		t.Fatalf("Float64RangeBounds(-1,1) failed")
	}
	if tgtMid, ok := FloatShrinkTargetRank(64, 0, loMid, hiMid); !ok || tgtMid != posZ {
		t.Fatalf("FloatShrinkTargetRank([-1,1]) = (%d,%v), want %d", tgtMid, ok, posZ)
	}
	// Singleton -0.0..-0.0 shrinks to -0.0.
	lo, hi, ok = Float64RangeBounds(negZero64, negZero64, 0)
	if !ok || lo != hi {
		t.Fatalf("Float64RangeBounds(-0,-0) = (%d,%d,%v)", lo, hi, ok)
	}
	tgt, ok := FloatShrinkTargetRank(64, 0, lo, hi)
	if !ok || tgt != lo {
		t.Fatalf("shrink target for [-0,-0] = (%d,%v), want %d", tgt, ok, lo)
	}
	// Positive subnormal-only range without WithSubnormal is empty -> rejected.
	if _, _, ok := Float64RangeBounds(posSub1, posSub2, 0); ok {
		t.Fatalf("positive subnormal-only range unexpectedly succeeded without FloatSubnormal")
	}
	// Negative subnormal-only range without WithSubnormal is empty -> rejected.
	if _, _, ok := Float64RangeBounds(negSub1, negSub2, 0); ok {
		t.Fatalf("negative subnormal-only range unexpectedly succeeded without FloatSubnormal")
	}
	// Same ranges WITH FloatSubnormal succeed with exact rank span.
	lo, hi, ok = Float64RangeBounds(posSub1, posSub2, FloatSubnormal)
	if !ok || hi-lo != 9 {
		t.Fatalf("posSub range with FloatSubnormal = (%d,%d,%v), want span 9", lo, hi, ok)
	}
	// Range spanning negSub..posSub without FloatSubnormal clamps inward to [-0.0, +0.0].
	lo, hi, ok = Float64RangeBounds(negSub1, posSub2, 0)
	if !ok || lo != negZ || hi != posZ {
		t.Fatalf("negSub..posSub clamped to (%d,%d,%v), want (%d,%d)", lo, hi, ok, negZ, posZ)
	}
	// Range spanning posSub1..1.0 without FloatSubnormal clamps min upward to +minNormal.
	lo, hi, ok = Float64RangeBounds(posSub1, 1.0, 0)
	wantMin, _ := Float64ToRank(minNorm64, 0)
	wantMax, _ := Float64ToRank(1.0, 0)
	if !ok || lo != wantMin || hi != wantMax {
		t.Fatalf("posSub1..1.0 clamped to (%d,%d,%v), want (%d,%d)", lo, hi, ok, wantMin, wantMax)
	}
	// Range spanning -1.0..negSub1 without FloatSubnormal clamps max downward to -minNormal.
	lo, hi, ok = Float64RangeBounds(-1.0, negSub1, 0)
	wantMin, _ = Float64ToRank(-1.0, 0)
	wantMax, _ = Float64ToRank(-minNorm64, 0)
	if !ok || lo != wantMin || hi != wantMax {
		t.Fatalf("-1.0..negSub1 clamped to (%d,%d,%v), want (%d,%d)", lo, hi, ok, wantMin, wantMax)
	}
	// Inf and NaN bounds always rejected even if flags pass FloatInf|FloatNaN,
	// and FloatInf|FloatNaN flags passed with valid finite bounds are masked off
	// so ranks remain in the FloatRange (non-Inf, non-NaN) space.
	if _, _, ok := Float64RangeBounds(math.Inf(-1), 1.0, FloatInf); ok {
		t.Fatalf("Float64RangeBounds accepted -Inf")
	}
	if _, _, ok := Float64RangeBounds(0, math.NaN(), FloatNaN); ok {
		t.Fatalf("Float64RangeBounds accepted NaN")
	}
	loPlain, hiPlain, ok := Float64RangeBounds(-1.0, 1.0, 0)
	if !ok {
		t.Fatalf("Float64RangeBounds(-1,1,0) failed")
	}
	loMasked, hiMasked, ok := Float64RangeBounds(-1.0, 1.0, FloatInf|FloatNaN)
	if !ok || loMasked != loPlain || hiMasked != hiPlain {
		t.Fatalf("Float64RangeBounds(-1,1,FloatInf|FloatNaN) = (%d,%d,%v), want (%d,%d,true)", loMasked, hiMasked, ok, loPlain, hiPlain)
	}
	loPlainSub, hiPlainSub, ok := Float32RangeBounds(-1.0, 1.0, FloatSubnormal)
	loMaskedSub, hiMaskedSub, ok2 := Float32RangeBounds(-1.0, 1.0, FloatSubnormal|FloatInf|FloatNaN)
	if !ok || !ok2 || loMaskedSub != loPlainSub || hiMaskedSub != hiPlainSub {
		t.Fatalf("Float32RangeBounds flag masking mismatch: (%d,%d,%v) vs (%d,%d,%v)", loMaskedSub, hiMaskedSub, ok2, loPlainSub, hiPlainSub, ok)
	}
	// Float32 equivalent check + shrink target clamping below/above zero.
	lo32, hi32, ok := Float32RangeBounds(2.0, 5.0, 0)
	if !ok {
		t.Fatalf("Float32RangeBounds(2,5) failed")
	}
	if tgt32, ok := FloatShrinkTargetRank(32, 0, lo32, hi32); !ok || tgt32 != lo32 {
		t.Fatalf("FloatShrinkTargetRank([2,5]) = (%d,%v), want %d", tgt32, ok, lo32)
	}
	lo32, hi32, ok = Float32RangeBounds(-5.0, -2.0, 0)
	if !ok {
		t.Fatalf("Float32RangeBounds(-5,-2) failed")
	}
	if tgt32, ok := FloatShrinkTargetRank(32, 0, lo32, hi32); !ok || tgt32 != hi32 {
		t.Fatalf("FloatShrinkTargetRank([-5,-2]) = (%d,%v), want %d", tgt32, ok, hi32)
	}
	// Boundary tables stay strictly inside [minRank, maxRank], are deduplicated,
	// and contain every required class for both 32-bit and 64-bit across all 8 flag combos.
	for _, flags := range []FloatFlags{
		0, FloatSubnormal, FloatInf, FloatNaN,
		FloatSubnormal | FloatInf, FloatSubnormal | FloatNaN, FloatInf | FloatNaN,
		FloatSubnormal | FloatInf | FloatNaN,
	} {
		assertFullFloatBoundaryTable(t, 32, flags)
		assertFullFloatBoundaryTable(t, 64, flags)
	}
	subBounds := FloatBoundaryRanks(32, FloatSubnormal|FloatInf|FloatNaN, lo32, hi32)
	for _, b := range subBounds {
		if b < lo32 || b > hi32 {
			t.Fatalf("boundary rank %d outside [%d,%d]", b, lo32, hi32)
		}
	}
	if !slices.Contains(subBounds, lo32) || !slices.Contains(subBounds, hi32) || !slices.Contains(subBounds, lo32+(hi32-lo32)/2) {
		t.Fatalf("subinterval boundary table missing lo/hi/mid: %v", subBounds)
	}
}

func assertFullFloatBoundaryTable(t *testing.T, bits uint8, flags FloatFlags) {
	t.Helper()
	maxR, _ := FloatMaxRank(bits, flags)
	got := FloatBoundaryRanks(bits, flags, 0, maxR)
	seen := make(map[uint64]bool, len(got))
	for _, r := range got {
		if r > maxR {
			t.Fatalf("bits=%d flags=%d: boundary rank %d > maxR %d", bits, flags, r, maxR)
		}
		if seen[r] {
			t.Fatalf("bits=%d flags=%d: duplicate boundary rank %d", bits, flags, r)
		}
		seen[r] = true
	}
	mustHave := func(label string, r uint64) {
		if !seen[r] {
			t.Fatalf("bits=%d flags=%d: boundary table missing %s (rank %d)", bits, flags, label, r)
		}
	}
	posZ, _ := FloatPosZeroRank(bits, flags)
	negZ, _ := FloatNegZeroRank(bits, flags)
	mustHave("+0.0", posZ)
	mustHave("-0.0", negZ)
	mustHave("minRank", 0)
	mustHave("maxRank", maxR)
	mustHave("mid", maxR/2)

	if bits == 32 {
		for _, tc := range []struct {
			name string
			v    float32
		}{
			{"+1", 1}, {"-1", -1},
			{"+minNormal", math.Float32frombits(f32MinNormal)},
			{"-minNormal", -math.Float32frombits(f32MinNormal)},
			{"+MaxFloat32", math.MaxFloat32}, {"-MaxFloat32", -math.MaxFloat32},
		} {
			r, ok := Float32ToRank(tc.v, flags)
			if !ok {
				t.Fatalf("f32 %s illegal", tc.name)
			}
			mustHave(tc.name, r)
		}
		if flags&FloatSubnormal != 0 {
			rPos, _ := Float32ToRank(math.Float32frombits(1), flags)
			rNeg, _ := Float32ToRank(-math.Float32frombits(1), flags)
			mustHave("+sub", rPos)
			mustHave("-sub", rNeg)
		}
		if flags&FloatInf != 0 {
			rPos, _ := Float32ToRank(float32(math.Inf(1)), flags)
			rNeg, _ := Float32ToRank(float32(math.Inf(-1)), flags)
			mustHave("+Inf", rPos)
			mustHave("-Inf", rNeg)
		}
		if flags&FloatNaN != 0 {
			rNaN, _ := Float32ToRank(float32(math.NaN()), flags)
			mustHave("NaN", rNaN)
		}
	} else {
		for _, tc := range []struct {
			name string
			v    float64
		}{
			{"+1", 1}, {"-1", -1},
			{"+minNormal", math.Float64frombits(f64MinNormal)},
			{"-minNormal", -math.Float64frombits(f64MinNormal)},
			{"+MaxFloat64", math.MaxFloat64}, {"-MaxFloat64", -math.MaxFloat64},
		} {
			r, ok := Float64ToRank(tc.v, flags)
			if !ok {
				t.Fatalf("f64 %s illegal", tc.name)
			}
			mustHave(tc.name, r)
		}
		if flags&FloatSubnormal != 0 {
			rPos, _ := Float64ToRank(math.Float64frombits(1), flags)
			rNeg, _ := Float64ToRank(-math.Float64frombits(1), flags)
			mustHave("+sub", rPos)
			mustHave("-sub", rNeg)
		}
		if flags&FloatInf != 0 {
			rPos, _ := Float64ToRank(math.Inf(1), flags)
			rNeg, _ := Float64ToRank(math.Inf(-1), flags)
			mustHave("+Inf", rPos)
			mustHave("-Inf", rNeg)
		}
		if flags&FloatNaN != 0 {
			rNaN, _ := Float64ToRank(math.NaN(), flags)
			mustHave("NaN", rNaN)
		}
	}
}

func assertRuneSpansOracle(t *testing.T, name string, a RuneAlphabet, wantMode RuneAlphabetMode, wantSpans []RuneSpan) {
	t.Helper()
	if a.Mode != wantMode {
		t.Fatalf("%s: Mode = %d, want %d", name, a.Mode, wantMode)
	}
	spans := a.Spans()
	if wantSpans != nil {
		if !reflect.DeepEqual(spans, wantSpans) {
			t.Fatalf("%s: Spans() = %+v, want %+v", name, spans, wantSpans)
		}
	}
	if a.Mode == RuneModeCustom {
		if spans != nil {
			t.Fatalf("%s: custom Spans() = %+v, want nil", name, spans)
		}
		return
	}
	var cumul uint64
	for i, s := range spans {
		if s.Lo < 0 || s.Hi < s.Lo || s.Hi > maxScalar || (s.Lo <= surrogateHi && s.Hi >= surrogateLo) {
			t.Fatalf("%s: span[%d]=%+v contains illegal scalars", name, i, s)
		}
		if i > 0 && spans[i-1].Hi+1 >= s.Lo {
			t.Fatalf("%s: spans[%d]=%+v and spans[%d]=%+v not strictly non-adjacent/coalesced", name, i-1, spans[i-1], i, s)
		}
		if s.Cumul != cumul {
			t.Fatalf("%s: span[%d].Cumul = %d, want %d", name, i, s.Cumul, cumul)
		}
		cumul += uint64(s.Hi-s.Lo) + 1
	}
	if cumul != a.Len() {
		t.Fatalf("%s: span cumulative total = %d, want Len()=%d", name, cumul, a.Len())
	}
}

func TestRuneTableNormalizationGroundTruth(t *testing.T) {
	// Verify exported Mode and RuneSpan fields across all standard constructors.
	assertRuneSpansOracle(t, "UTF8", UTF8Alphabet(), RuneModeUTF8, []RuneSpan{
		{Lo: 0x0000, Hi: 0xD7FF, Cumul: 0},
		{Lo: 0xE000, Hi: maxScalar, Cumul: 0xD800},
	})
	assertRuneSpansOracle(t, "AdversarialUTF8", AdversarialUTF8Alphabet(), RuneModeAdversarialUTF8, []RuneSpan{
		{Lo: 0x0000, Hi: 0xD7FF, Cumul: 0},
		{Lo: 0xE000, Hi: maxScalar, Cumul: 0xD800},
	})
	assertRuneSpansOracle(t, "ASCII", ASCIIAlphabet(), RuneModeASCII, []RuneSpan{
		{Lo: 0x00, Hi: 0x7F, Cumul: 0},
	})
	assertRuneSpansOracle(t, "Custom", CustomRuneAlphabet("ab"), RuneModeCustom, nil)

	// Test stride == 1 with overlapping, strictly nested, adjacent, Lo > Hi, surrogates & >0x10FFFF stripped.
	rt1 := &unicode.RangeTable{
		R16: []unicode.Range16{
			{Lo: 0x0065, Hi: 0x0060, Stride: 1}, // Lo > Hi -> ignored
			{Lo: 0xD7FE, Hi: 0xE002, Stride: 1}, // crosses entire surrogate block
			{Lo: 0x0060, Hi: 0x0065, Stride: 1}, // contains 'a' (0x61) and strictly contains 0x62..0x63
			{Lo: 0x0060, Hi: 0x0061, Stride: 1}, // same Lo, smaller Hi (tie-breaker)
			{Lo: 0x0062, Hi: 0x0063, Stride: 1}, // strictly nested inside 0x60..0x65
			{Lo: 0x0066, Hi: 0x0067, Stride: 1}, // directly adjacent to 0x60..0x65 -> must coalesce to 0x60..0x67
		},
		R32: []unicode.Range32{
			{Lo: 0x10FFFE, Hi: 0x110020, Stride: 1}, // exceeds MaxRune
			{Lo: 0x120000, Hi: 0x120005, Stride: 1}, // entirely > MaxRune -> stripped
		},
	}
	alpha1 := FromRuneTables(rt1)
	assertRuneSpansOracle(t, "rt1", alpha1, RuneModeTable, []RuneSpan{
		{Lo: 0x0060, Hi: 0x0067, Cumul: 0},
		{Lo: 0xD7FE, Hi: 0xD7FF, Cumul: 8},
		{Lo: 0xE000, Hi: 0xE002, Cumul: 10},
		{Lo: 0x10FFFE, Hi: 0x10FFFF, Cumul: 13},
	})
	want1 := []rune{0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0xD7FE, 0xD7FF, 0xE000, 0xE001, 0xE002, 0x10FFFE, 0x10FFFF}
	if alpha1.Len() != uint64(len(want1)) {
		t.Fatalf("alpha1.Len() = %d, want %d", alpha1.Len(), len(want1))
	}
	if alpha1.Target() != 'a' {
		t.Fatalf("alpha1.Target() = %U, want 'a'", alpha1.Target())
	}
	for i, r := range want1 {
		if got := alpha1.At(uint64(i)); got != r {
			t.Fatalf("alpha1.At(%d) = %U, want %U", i, got, r)
		}
	}
	if alpha1.Contains(0xD800) || alpha1.Contains(0xDFFF) || alpha1.Contains(0x110000) || alpha1.Contains(-1) {
		t.Fatalf("alpha1 accepted illegal surrogate or out-of-range rune")
	}

	// Exact Lo == unicode.MaxRune (0x10FFFF) boundary on BOTH stride-1 interval and stride>1 bitset paths.
	rtMaxInterval := &unicode.RangeTable{
		R32: []unicode.Range32{{Lo: 0x10FFFF, Hi: 0x10FFFF, Stride: 1}},
	}
	assertRuneSpansOracle(t, "rtMaxInterval", FromRuneTables(rtMaxInterval), RuneModeTable, []RuneSpan{
		{Lo: 0x10FFFF, Hi: 0x10FFFF, Cumul: 0},
	})
	rtMaxBitset := &unicode.RangeTable{
		R32: []unicode.Range32{
			{Lo: 0x10000, Hi: 0x10002, Stride: 2},
			{Lo: 0x10FFFF, Hi: 0x10FFFF, Stride: 1},
		},
	}
	assertRuneSpansOracle(t, "rtMaxBitset", FromRuneTables(rtMaxBitset), RuneModeTable, []RuneSpan{
		{Lo: 0x10000, Hi: 0x10000, Cumul: 0},
		{Lo: 0x10002, Hi: 0x10002, Cumul: 1},
		{Lo: 0x10FFFF, Hi: 0x10FFFF, Cumul: 2},
	})

	// Test R32-only Stride > 1 (zero R16 entries) plus Lo > maxScalar (both stride=1 and stride=2) inside the bitset path.
	rtR32Only := &unicode.RangeTable{
		R32: []unicode.Range32{
			{Lo: 0x10000, Hi: 0x10006, Stride: 2},   // 0x10000, 0x10002, 0x10004, 0x10006
			{Lo: 0x110000, Hi: 0x110004, Stride: 2}, // Lo > maxScalar (stride 2) -> ignored without panic
			{Lo: 0x110000, Hi: 0x110004, Stride: 1}, // Lo > maxScalar (stride 1) -> ignored without bs OOB panic
		},
	}
	alphaR32 := FromRuneTables(rtR32Only)
	assertRuneSpansOracle(t, "rtR32Only", alphaR32, RuneModeTable, []RuneSpan{
		{Lo: 0x10000, Hi: 0x10000, Cumul: 0},
		{Lo: 0x10002, Hi: 0x10002, Cumul: 1},
		{Lo: 0x10004, Hi: 0x10004, Cumul: 2},
		{Lo: 0x10006, Hi: 0x10006, Cumul: 3},
	})
	if alphaR32.Target() != 0x10000 {
		t.Fatalf("alphaR32.Target() = %U, want U+10000", alphaR32.Target())
	}

	// Test Stride > 1 overlapping with Stride == 1 across full word boundaries + surrogates + >MaxRune.
	rt2 := &unicode.RangeTable{
		R16: []unicode.Range16{
			{Lo: 0x0000, Hi: 0x00FF, Stride: 1}, // spans multiple 64-bit full words
			{Lo: 0x0100, Hi: 0x010A, Stride: 2}, // even runes: 0x100, 0x102, 0x104, 0x106, 0x108, 0x10A
			{Lo: 0x0101, Hi: 0x0105, Stride: 2}, // odd runes: 0x101, 0x103, 0x105 -> coalesces 0x0000..0x0106!
			{Lo: 0xD7FF, Hi: 0xE001, Stride: 2}, // crosses surrogates with stride 2
			{Lo: 0x0050, Hi: 0x0040, Stride: 2}, // Lo > Hi ignored
		},
		R32: []unicode.Range32{
			{Lo: 0x10FFFC, Hi: 0x110004, Stride: 2}, // 0x10FFFC, 0x10FFFE (0x110000+ stripped)
			{Lo: 0x10000, Hi: 0x10005, Stride: 1},   // single-word stride=1 inside bitset path
			{Lo: 0x10040, Hi: 0x1007F, Stride: 1},   // exact 64-bit word stride=1 inside bitset path
		},
	}
	alpha2 := FromRuneTables(rt2)
	assertRuneSpansOracle(t, "rt2", alpha2, RuneModeTable, []RuneSpan{
		{Lo: 0x0000, Hi: 0x0106, Cumul: 0},
		{Lo: 0x0108, Hi: 0x0108, Cumul: 263},
		{Lo: 0x010A, Hi: 0x010A, Cumul: 264},
		{Lo: 0xD7FF, Hi: 0xD7FF, Cumul: 265},
		{Lo: 0xE001, Hi: 0xE001, Cumul: 266},
		{Lo: 0x10000, Hi: 0x10005, Cumul: 267},
		{Lo: 0x10040, Hi: 0x1007F, Cumul: 273},
		{Lo: 0x10FFFC, Hi: 0x10FFFC, Cumul: 337},
		{Lo: 0x10FFFE, Hi: 0x10FFFE, Cumul: 338},
	})
	// Independent brute-force ground truth over all scalars 0..0x10FFFF.
	var want2 []rune
	for r := rune(0); r <= maxScalar; r++ {
		if r >= surrogateLo && r <= surrogateHi {
			continue
		}
		in := (r >= 0 && r <= 0xFF) ||
			(r >= 0x100 && r <= 0x10A && (r-0x100)%2 == 0) ||
			(r >= 0x101 && r <= 0x105 && (r-0x101)%2 == 0) ||
			(r == 0xD7FF || r == 0xE001) ||
			(r == 0x10FFFC || r == 0x10FFFE) ||
			(r >= 0x10000 && r <= 0x10005) ||
			(r >= 0x10040 && r <= 0x1007F)
		if in {
			want2 = append(want2, r)
		}
	}
	if alpha2.Len() != uint64(len(want2)) {
		t.Fatalf("alpha2.Len() = %d, want %d", alpha2.Len(), len(want2))
	}
	for i, r := range want2 {
		if got := alpha2.At(uint64(i)); got != r {
			t.Fatalf("alpha2.At(%d) = %U, want %U", i, got, r)
		}
	}

	// Table without 'a' shrinks toward smallest legal rune.
	rtNoA := &unicode.RangeTable{
		R16: []unicode.Range16{{Lo: 'x', Hi: 'z', Stride: 1}},
	}
	alphaNoA := FromRuneTables(rtNoA)
	if alphaNoA.Target() != 'x' {
		t.Fatalf("alphaNoA.Target() = %U, want 'x'", alphaNoA.Target())
	}

	// Stdlib unicode.Lower (uses Stride == 2 heavily) matches unicode.IsLower verbatim.
	alphaLower := FromRuneTables(unicode.Lower)
	for r := rune(0); r <= 0x2000; r++ {
		if alphaLower.Contains(r) != unicode.IsLower(r) {
			t.Fatalf("unicode.Lower mismatch at %U: got %v want %v", r, alphaLower.Contains(r), unicode.IsLower(r))
		}
	}
}

func TestAlphabetIntersections(t *testing.T) {
	// ByteAlphabet intersections spanning all 4 64-bit bitmask words (0x00..0xFF).
	a := ByteRangeAlphabet('a', 'f')
	b := CustomByteAlphabet([]byte{'z', 'd', 'b', 'a'})
	inter, ok := a.Intersect(b)
	if !ok || inter.Len() != 3 || inter.At(0) != 'a' || inter.At(1) != 'b' || inter.At(2) != 'd' {
		t.Fatalf("ByteAlphabet.Intersect unexpected: ok=%v len=%d", ok, inter.Len())
	}
	allWordsA := CustomByteAlphabet([]byte{0x00, 0x3F, 0x40, 0x7F, 0x80, 0xBF, 0xC0, 0xFF})
	allWordsB := CustomByteAlphabet([]byte{0xFF, 0xC0, 0x80, 0x40, 0x00, 0x10})
	interAll, ok := allWordsA.Intersect(allWordsB)
	wantAll := []byte{0x00, 0x40, 0x80, 0xC0, 0xFF}
	if !ok || interAll.Len() != uint64(len(wantAll)) || interAll.Target() != wantAll[0] {
		t.Fatalf("all-words ByteAlphabet.Intersect: ok=%v len=%d", ok, interAll.Len())
	}
	for i, w := range wantAll {
		if got := interAll.At(uint64(i)); got != w {
			t.Fatalf("all-words intersect[%d] = 0x%02x, want 0x%02x", i, got, w)
		}
	}
	if _, ok := ByteRangeAlphabet('a', 'c').Intersect(ByteRangeAlphabet('x', 'z')); ok {
		t.Fatalf("disjoint ByteAlphabet.Intersect succeeded")
	}

	// RuneAlphabet intersections across all mode combinations.
	rInterval1 := FromRuneTables(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 'a', Hi: 'f', Stride: 1}, {Lo: 'm', Hi: 'p', Stride: 1}}})
	rInterval2 := FromRuneTables(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 'd', Hi: 'n', Stride: 1}}})
	ri, ok := rInterval1.Intersect(rInterval2)
	if !ok || ri.Len() != 5 || ri.Target() != 'd' {
		t.Fatalf("interval x interval intersection = (ok=%v, len=%d, tgt=%U)", ok, ri.Len(), ri.Target())
	}
	assertRuneSpansOracle(t, "interval_intersect", ri, RuneModeTable, []RuneSpan{
		{Lo: 'd', Hi: 'f', Cumul: 0},
		{Lo: 'm', Hi: 'n', Cumul: 3},
	})
	rCustom := CustomRuneAlphabet("zmdq")
	rc1, ok := rCustom.Intersect(rInterval1)
	if !ok || rc1.Mode != RuneModeCustom || rc1.Len() != 2 || rc1.At(0) != 'm' || rc1.At(1) != 'd' {
		t.Fatalf("custom x interval intersection unexpected")
	}
	rc2, ok := rInterval1.Intersect(rCustom)
	if !ok || rc2.Mode != RuneModeCustom || rc2.Len() != 2 || rc2.At(0) != 'm' || rc2.At(1) != 'd' {
		t.Fatalf("interval x custom intersection unexpected")
	}
	rcc, ok := CustomRuneAlphabet("abcd").Intersect(CustomRuneAlphabet("xdyb"))
	if !ok || rcc.Mode != RuneModeCustom || rcc.Len() != 2 || rcc.At(0) != 'b' || rcc.At(1) != 'd' {
		t.Fatalf("custom x custom intersection unexpected: ok=%v len=%d", ok, rcc.Len())
	}
	if _, ok := CustomRuneAlphabet("ab").Intersect(CustomRuneAlphabet("cd")); ok {
		t.Fatalf("disjoint custom x custom succeeded")
	}
	if _, ok := CustomRuneAlphabet("xyz").Intersect(rInterval1); ok {
		t.Fatalf("disjoint custom x interval succeeded")
	}
	if _, ok := rInterval1.Intersect(CustomRuneAlphabet("xyz")); ok {
		t.Fatalf("disjoint interval x custom succeeded")
	}
	if _, ok := FromRuneTables(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 'a', Hi: 'b', Stride: 1}}}).
		Intersect(FromRuneTables(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 'x', Hi: 'y', Stride: 1}}})); ok {
		t.Fatalf("disjoint interval x interval succeeded")
	}
}
