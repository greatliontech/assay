package ir

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"reflect"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"testing"
	"unicode"
)

// Constructive ground-truth models and exhaustive discrete matrices.

func TestFloatRankExactCountsAndOrigins(t *testing.T) {
	// Verify exact global origin (rank 0), closed-form IEEE-754 layout counts,
	// normal/subnormal adjacency, disabled-class rejections, and signaling-NaN
	// canonicalization across all 8 flag combinations.
	for _, flags := range []FloatFlags{
		0, FloatSubnormal, FloatInf, FloatNaN,
		FloatSubnormal | FloatInf, FloatSubnormal | FloatNaN, FloatInf | FloatNaN,
		FloatSubnormal | FloatInf | FloatNaN,
	} {
		checkedFloatRank(t, 32, flags, nil)
		checkedFloatRank(t, 64, flags, nil)

		maxR32, _ := FloatMaxRank(32, flags)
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

		maxR64, _ := FloatMaxRank(64, flags)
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

	// Valid -0.0..+0.0 has exactly 2 ranks, while +0.0..1.0 and -1.0..-0.0 preserve exact zero endpoints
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
	alpha1 := mustFromRuneTables(t, rt1)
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
	assertRuneSpansOracle(t, "rtMaxInterval", mustFromRuneTables(t, rtMaxInterval), RuneModeTable, []RuneSpan{
		{Lo: 0x10FFFF, Hi: 0x10FFFF, Cumul: 0},
	})
	rtMaxBitset := &unicode.RangeTable{
		R32: []unicode.Range32{
			{Lo: 0x10000, Hi: 0x10002, Stride: 2},
			{Lo: 0x10FFFF, Hi: 0x10FFFF, Stride: 1},
		},
	}
	assertRuneSpansOracle(t, "rtMaxBitset", mustFromRuneTables(t, rtMaxBitset), RuneModeTable, []RuneSpan{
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
	alphaR32 := mustFromRuneTables(t, rtR32Only)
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
	alpha2 := mustFromRuneTables(t, rt2)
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
	alphaNoA := mustFromRuneTables(t, rtNoA)
	if alphaNoA.Target() != 'x' {
		t.Fatalf("alphaNoA.Target() = %U, want 'x'", alphaNoA.Target())
	}

	// Stdlib unicode.Lower (uses Stride == 2 heavily) matches unicode.IsLower verbatim.
	alphaLower := mustFromRuneTables(t, unicode.Lower)
	for r := rune(0); r <= 0x2000; r++ {
		if alphaLower.Contains(r) != unicode.IsLower(r) {
			t.Fatalf("unicode.Lower mismatch at %U: got %v want %v", r, alphaLower.Contains(r), unicode.IsLower(r))
		}
	}

	rng := rand.New(rand.NewPCG(0x7ab1e001, 0x7ab1e002))
	for _, ra := range []RuneAlphabet{alpha1, alphaR32, alpha2, alphaNoA, alphaLower} {
		checkedRuneAlphabetRank(t, ra, 2, rng)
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
	rInterval1 := mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{{Lo: 'a', Hi: 'f', Stride: 1}, {Lo: 'm', Hi: 'p', Stride: 1}}})
	rInterval2 := mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{{Lo: 'd', Hi: 'n', Stride: 1}}})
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
	if _, ok := mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{{Lo: 'a', Hi: 'b', Stride: 1}}}).
		Intersect(mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{{Lo: 'x', Hi: 'y', Stride: 1}}})); ok {
		t.Fatalf("disjoint interval x interval succeeded")
	}

	rng := rand.New(rand.NewPCG(0x117e25ec, 0x778899aa))
	checkedByteAlphabetRank(t, inter, 3, rng)
	checkedByteAlphabetRank(t, interAll, 3, rng)
	for _, ra := range []RuneAlphabet{ri, rc1, rc2, rcc} {
		checkedRuneAlphabetRank(t, ra, 2, rng)
	}
}

type sampleNamed struct {
	Exported   int    `json:"exp"`
	unexported string //nolint:unused
}

type sampleEmbed struct{}

type SampleExportedEmbed struct{}

type sampleIface interface {
	Alpha(int, ...string) (bool, error)
	beta()
}

func TestCanonicalTypeTagMatrix(t *testing.T) {
	pkg := reflect.TypeFor[sampleNamed]().PkgPath()
	cases := []struct {
		name string
		typ  reflect.Type
		want string
	}{
		{"nil", nil, "<nil>"},
		{"predeclared_int", reflect.TypeFor[int](), "int"},
		{"predeclared_error", reflect.TypeFor[error](), "error"},
		{"named_struct", reflect.TypeFor[sampleNamed](), pkg + ".sampleNamed"},
		{"pointer", reflect.TypeFor[*int](), "*int"},
		{"slice", reflect.TypeFor[[]string](), "[]string"},
		{"array", reflect.TypeFor[[3]byte](), "[3]uint8"},
		{"map", reflect.TypeFor[map[string]*sampleNamed](), "map[string]*" + pkg + ".sampleNamed"},
		{"chan_both", reflect.TypeFor[chan int](), "chan int"},
		{"chan_recv", reflect.TypeFor[<-chan int](), "<-chan int"},
		{"chan_send", reflect.TypeFor[chan<- int](), "chan<- int"},
		{"func_0_0", reflect.TypeFor[func()](), "func()"},
		{"func_1_1", reflect.TypeFor[func(int) string](), "func(int) string"},
		{"func_variadic_multi", reflect.TypeFor[func(int, ...string) (bool, error)](), "func(int,...string) (bool,error)"},
		{
			"anon_struct_all_field_forms",
			reflect.TypeFor[struct {
				sampleEmbed
				SampleExportedEmbed
				A int `k:"v"`
				b string
			}](),
			"struct{" + pkg + "." + pkg + ".sampleEmbed;" + pkg + ".SampleExportedEmbed;A int \"k:\\\"v\\\"\";" + pkg + ".b string}",
		},
		{"empty_iface", reflect.TypeFor[any](), "interface{}"},
		{
			"anon_iface_methods",
			reflect.TypeFor[interface {
				Alpha(int, ...string) (bool, error)
				beta()
			}](),
			"interface{Alpha(int,...string) (bool,error);" + pkg + ".beta()}",
		},
	}
	for _, tc := range cases {
		if got := CanonicalTypeTag(tc.typ); got != tc.want {
			t.Errorf("%s: CanonicalTypeTag = %q, want %q", tc.name, got, tc.want)
		}
	}
	// Named interface uses package-qualified name.
	if got, want := CanonicalTypeTag(reflect.TypeFor[sampleIface]()), pkg+".sampleIface"; got != want {
		t.Errorf("named interface = %q, want %q", got, want)
	}
}

func TestFormatTapeSummaryDepthZeroOnly(t *testing.T) {
	negZero64 := math.Copysign(0, -1)
	negZero32 := float32(math.Copysign(0, -1))
	events := []Event{
		// Depth-0 labeled draw with nested SpanDraw (nested SpanDraw must not create a new top-level line).
		PushSpanEvent(SpanDraw, "outer"),
		BoolEvent(true),
		PushSpanEvent(SpanDraw, "nested"),
		IntEvent(-7),
		UintEvent(42),
		PopSpanEvent(),
		Float32Event(negZero32),
		Float32Event(-1.5),
		Float32Event(1.5),
		Float32Event(float32(math.Inf(-1))),
		Float32Event(float32(math.NaN())),
		Float64Event(negZero64),
		Float64Event(-2.25),
		Float64Event(2.25),
		Float64Event(math.Inf(1)),
		Float64Event(math.NaN()),
		ChoiceEvent(3),
		BytesEvent([]byte{0xde, 0xad}),
		RunesEvent("hi"),
		PopSpanEvent(),
		// Depth-0 unlabeled singleton draw.
		PushSpanEvent(SpanDraw, ""),
		PopSpanEvent(),
		// Primitive outside any SpanDraw is ignored by summary.
		BoolEvent(false),
		// Depth-0 non-SpanDraw, non-SpanCollection span must NOT render a summary line,
		// and depth-0 SpanCollection with SpanElement children (no SpanAction) emits nothing.
		PushSpanEvent(SpanRecursive, "tree"),
		IntEvent(123),
		PopSpanEvent(),
		PushSpanEvent(SpanCollection, "slice"),
		IntEvent(1),
		PushSpanEvent(SpanElement, ""),
		IntEvent(456),
		PopSpanEvent(),
		PopSpanEvent(),
		// Depth-0 Driver SpanCollection renders SpanAction step lines without advancing drawIdx.
		PushSpanEvent(SpanCollection, "steps"),
		IntEvent(2),
		PushSpanEvent(SpanAction, ""),
		ChoiceEvent(0),
		PushSpanEvent(SpanBranch, "0"),
		PopSpanEvent(),
		PopSpanEvent(),
		PushSpanEvent(SpanAction, ""),
		PushSpanEvent(SpanBranch, "2"),
		RunesEvent("alpha"),
		IntEvent(42),
		PopSpanEvent(),
		PopSpanEvent(),
		PopSpanEvent(),
		// Unlabeled depth-0 SpanDraw after SpanCollection keeps drawIdx == 2.
		PushSpanEvent(SpanDraw, ""),
		IntEvent(5),
		PopSpanEvent(),
		// Unclosed in-progress depth-0 draw (FlushRepro mid-draw).
		PushSpanEvent(SpanDraw, "pending"),
	}
	got := FormatTapeSummary(events)
	want := "draw outer = true, -7, 42, -0, -1.5, 1.5, -Inf, NaN, -0, -2.25, 2.25, +Inf, NaN, arm#3, 0xdead, \"hi\"\n" +
		"draw #1 = <singleton>\n" +
		"step #0 (op 0)\n" +
		"step #1 (op 2) = \"alpha\", 42\n" +
		"draw #2 = 5\n" +
		"draw pending = <in-progress>"
	if got != want {
		t.Fatalf("FormatTapeSummary:\ngot:\n%s\nwant:\n%s", got, want)
	}

	// Driver SpanCollection + SpanAction matrix:
	// - leading SpanCollection (first line in summary, wroteLine == false),
	// - multi-phase reopen SpanCollection resetting stepIdx back to #0,
	// - EvChoice-present vs single-eligible omitted-EvChoice SpanBranch tag,
	// - UnitOp closed (no " = ...") vs open "<in-progress>",
	// - InputOp closed vs open mid-draw (already has values -> no "<in-progress>"),
	// - open SpanAction before EvChoice/SpanBranch ("step #k = <in-progress>"),
	// - closed SpanAction with neither EvChoice nor tagged SpanBranch ("step #k"),
	// - non-SpanBranch child inside SpanAction before SpanBranch (inner EvChoice ignored for opStr),
	// - nested SpanCollection+SpanAction inside depth-0 SpanDraw remaining a single draw line.
	driverMatrix := []struct {
		name   string
		events []Event
		want   string
	}{
		{
			name: "multi_phase_driver_reopen_and_open_choice_in_progress",
			events: []Event{
				PushSpanEvent(SpanCollection, ""),
				IntEvent(2),
				PushSpanEvent(SpanAction, ""),
				ChoiceEvent(1),
				PushSpanEvent(SpanBranch, "1"),
				PopSpanEvent(),
				PopSpanEvent(),
				PushSpanEvent(SpanAction, ""),
				PushSpanEvent(SpanBranch, "3"),
				UintEvent(99),
				BoolEvent(true),
				PopSpanEvent(),
				PopSpanEvent(),
				PopSpanEvent(),
				// Phase 2 reopen resets step #0
				PushSpanEvent(SpanCollection, ""),
				IntEvent(2),
				PushSpanEvent(SpanAction, ""),
				ChoiceEvent(4),
			},
			want: "step #0 (op 1)\n" +
				"step #1 (op 3) = 99, true\n" +
				"step #0 (op 4) = <in-progress>",
		},
		{
			name: "open_action_before_branch_without_choice",
			events: []Event{
				PushSpanEvent(SpanCollection, ""),
				IntEvent(1),
				PushSpanEvent(SpanAction, ""),
			},
			want: "step #0 = <in-progress>",
		},
		{
			name: "open_action_inside_branch_before_input_draws",
			events: []Event{
				PushSpanEvent(SpanCollection, ""),
				IntEvent(1),
				PushSpanEvent(SpanAction, ""),
				PushSpanEvent(SpanBranch, "2"),
			},
			want: "step #0 (op 2) = <in-progress>",
		},
		{
			name: "open_action_mid_input_draw_with_partial_values",
			events: []Event{
				PushSpanEvent(SpanCollection, ""),
				IntEvent(1),
				PushSpanEvent(SpanAction, ""),
				ChoiceEvent(2),
				PushSpanEvent(SpanBranch, "2"),
				RunesEvent("part"),
				IntEvent(8),
			},
			want: "step #0 (op 2) = \"part\", 8",
		},
		{
			name: "synthetic_action_variants_and_nested_plan_inside_spandraw",
			events: []Event{
				PushSpanEvent(SpanCollection, ""),
				// Closed action with no EvChoice and no SpanBranch
				PushSpanEvent(SpanAction, ""),
				PopSpanEvent(),
				// Action with non-SpanBranch child containing EvChoice before tagged SpanBranch
				PushSpanEvent(SpanAction, ""),
				PushSpanEvent(SpanElement, ""),
				ChoiceEvent(9),
				PopSpanEvent(),
				PushSpanEvent(SpanBranch, "5"),
				PopSpanEvent(),
				PopSpanEvent(),
				// Action with untagged SpanBranch and direct primitive
				PushSpanEvent(SpanAction, ""),
				PushSpanEvent(SpanBranch, ""),
				IntEvent(11),
				PopSpanEvent(),
				PopSpanEvent(),
				PopSpanEvent(),
				// Nested SpanCollection + SpanAction inside depth-0 SpanDraw stays one draw line
				PushSpanEvent(SpanDraw, "plan"),
				PushSpanEvent(SpanCollection, ""),
				IntEvent(1),
				PushSpanEvent(SpanAction, ""),
				ChoiceEvent(2),
				PushSpanEvent(SpanBranch, "2"),
				IntEvent(77),
				PopSpanEvent(),
				PopSpanEvent(),
				PopSpanEvent(),
				PopSpanEvent(),
			},
			want: "step #0\n" +
				"step #1 (op 5) = arm#9\n" +
				"step #2 = 11\n" +
				"draw plan = 1, arm#2, 77",
		},
		{
			name: "closed_root_collection_then_non_collection_with_action_and_nested_element_action",
			events: []Event{
				PushSpanEvent(SpanCollection, ""),
				// Nested SpanAction inside SpanElement at depth 2 is not a direct root-collection step
				PushSpanEvent(SpanElement, ""),
				PushSpanEvent(SpanAction, ""),
				ChoiceEvent(8),
				PushSpanEvent(SpanBranch, "8"),
				PopSpanEvent(),
				PopSpanEvent(),
				PopSpanEvent(),
				// Sibling direct SpanAction at depth 1 still renders after SpanElement pop
				PushSpanEvent(SpanAction, ""),
				ChoiceEvent(0),
				PushSpanEvent(SpanBranch, "0"),
				PopSpanEvent(),
				PopSpanEvent(),
				PopSpanEvent(),
				// Closed root SpanCollection resets inRootCol so SpanAction under depth-0 SpanRecursive is ignored
				PushSpanEvent(SpanRecursive, "rec"),
				PushSpanEvent(SpanAction, ""),
				ChoiceEvent(1),
				PushSpanEvent(SpanBranch, "1"),
				IntEvent(42),
				PopSpanEvent(),
				PopSpanEvent(),
				PopSpanEvent(),
			},
			want: "step #0 (op 0)",
		},
		{
			name: "nested_span_branch_at_reldepth_3_inside_span_action",
			events: []Event{
				PushSpanEvent(SpanCollection, ""),
				// Nested SpanBranch("99") at relDepth 3 without any direct SpanBranch at relDepth 2
				PushSpanEvent(SpanAction, ""),
				PushSpanEvent(SpanElement, ""),
				PushSpanEvent(SpanBranch, "99"),
				PopSpanEvent(),
				PopSpanEvent(),
				PopSpanEvent(),
				// Nested SpanBranch("99") at relDepth 3 before direct SpanBranch("5") at relDepth 2
				PushSpanEvent(SpanAction, ""),
				PushSpanEvent(SpanElement, ""),
				PushSpanEvent(SpanBranch, "99"),
				PopSpanEvent(),
				PopSpanEvent(),
				PushSpanEvent(SpanBranch, "5"),
				ChoiceEvent(3),
				PopSpanEvent(),
				PopSpanEvent(),
				// Nested SpanBranch("99") at relDepth 3 before direct ChoiceEvent(7) + SpanBranch("7") at relDepth 2
				PushSpanEvent(SpanAction, ""),
				PushSpanEvent(SpanElement, ""),
				PushSpanEvent(SpanBranch, "99"),
				PopSpanEvent(),
				PopSpanEvent(),
				ChoiceEvent(7),
				PushSpanEvent(SpanBranch, "7"),
				PopSpanEvent(),
				PopSpanEvent(),
				PopSpanEvent(),
			},
			want: "step #0\n" +
				"step #1 (op 5) = arm#3\n" +
				"step #2 (op 7)",
		},
	}
	for _, tc := range driverMatrix {
		isPrefix := false
		if _, balanced := BuildSpanTree(tc.events); balanced {
			nodes, _ := BuildSpanTree(tc.events)
			for _, nd := range nodes[1:] {
				if nd.Open {
					isPrefix = true
					break
				}
			}
		}
		_ = checkedTokenCodec(t, Token{
			IsPrefix: isPrefix,
			Target:   MakeTargetID("TestFormatSummary/"+tc.name, "pkg.TestFormatSummary"),
			Events:   tc.events,
		})
		if gotSummary := FormatTapeSummary(tc.events); gotSummary != tc.want {
			t.Fatalf("%s: FormatTapeSummary:\ngot:\n%s\nwant:\n%s", tc.name, gotSummary, tc.want)
		}
	}

	// Zero-value Event{} and unknown EventKind values outside EvBool..EvRunes must be ignored
	// without emitting spurious separators or suppressing <singleton> / <in-progress>, matching
	// BuildSpanTree + refFormatSummaryFromSpanTree identically.
	unknownHi := Event{Kind: EvRunes + 1}
	unknownMax := Event{Kind: 255}
	unknownCases := []struct {
		name   string
		events []Event
		want   string
	}{
		{
			name: "zero_and_unknown_events_in_singleton_and_value_draws",
			events: []Event{
				Event{},
				unknownHi,
				PushSpanEvent(SpanDraw, "x"),
				Event{},
				unknownHi,
				unknownMax,
				PopSpanEvent(),
				PushSpanEvent(SpanDraw, "vals"),
				Event{},
				IntEvent(1),
				Event{},
				unknownHi,
				IntEvent(2),
				unknownMax,
				PopSpanEvent(),
				PushSpanEvent(SpanDraw, "open"),
				Event{},
				unknownHi,
			},
			want: "draw x = <singleton>\n" +
				"draw vals = 1, 2\n" +
				"draw open = <in-progress>",
		},
		{
			name: "zero_and_unknown_events_in_driver_actions",
			events: []Event{
				PushSpanEvent(SpanCollection, ""),
				Event{},
				PushSpanEvent(SpanAction, ""),
				Event{},
				ChoiceEvent(0),
				unknownHi,
				PushSpanEvent(SpanBranch, "0"),
				Event{},
				unknownMax,
				PopSpanEvent(),
				PopSpanEvent(),
				PushSpanEvent(SpanAction, ""),
				ChoiceEvent(2),
				PushSpanEvent(SpanBranch, "2"),
				Event{},
				IntEvent(1),
				Event{},
				unknownHi,
				IntEvent(2),
				unknownMax,
				PopSpanEvent(),
				PopSpanEvent(),
				PushSpanEvent(SpanAction, ""),
				ChoiceEvent(4),
				Event{},
				unknownHi,
			},
			want: "step #0 (op 0)\n" +
				"step #1 (op 2) = 1, 2\n" +
				"step #2 (op 4) = <in-progress>",
		},
	}
	for _, tc := range unknownCases {
		nodes, balanced := BuildSpanTree(tc.events)
		if !balanced {
			t.Fatalf("%s: BuildSpanTree reported unbalanced", tc.name)
		}
		gotSummary := FormatTapeSummary(tc.events)
		wantOracle := refFormatSummaryFromSpanTree(nodes, tc.events)
		if gotSummary != tc.want || gotSummary != wantOracle {
			t.Fatalf("%s: FormatTapeSummary = %q, want %q (oracle %q)", tc.name, gotSummary, tc.want, wantOracle)
		}
	}

	// Unclosed depth-0 SpanDraw with primitives already emitted must NOT append "<in-progress>".
	partialWithVals := []Event{
		PushSpanEvent(SpanDraw, "partial"),
		IntEvent(9),
		BoolEvent(false),
	}
	if got := FormatTapeSummary(partialWithVals); got != "draw partial = 9, false" {
		t.Fatalf("FormatTapeSummary(partialWithVals) = %q, want %q", got, "draw partial = 9, false")
	}

	// Stray leading unbalanced PopSpan must not drive depth negative and suppress later depth-0 draws.
	strayPop := []Event{
		PopSpanEvent(),
		PushSpanEvent(SpanDraw, "after"),
		BoolEvent(true),
		PopSpanEvent(),
	}
	if got := FormatTapeSummary(strayPop); got != "draw after = true" {
		t.Fatalf("FormatTapeSummary(strayPop) = %q, want %q", got, "draw after = true")
	}
}

func TestWireFormatGoldenBytesAndSeedingOracle(t *testing.T) {
	// Independent SHA-256 oracle for TargetID and DefaultSeed.
	const (
		testName   = "TestGolden/sub"
		propFunc   = "example.com/p.Prop"
		callerBase = "example.com/p.TestGolden"
		callerFunc = "example.com/p.TestGolden.func1.2-range1"
	)
	shaLE := func(s string) uint64 {
		sum := sha256.Sum256([]byte(s))
		return binary.LittleEndian.Uint64(sum[:8])
	}
	wantTarget := TargetID{
		EnclosingFuncHash: shaLE(callerBase),
		TestName:          testName,
	}
	gotTarget := MakeTargetID(testName, callerFunc)
	if gotTarget != wantTarget {
		t.Fatalf("MakeTargetID = %+v, want %+v", gotTarget, wantTarget)
	}
	// MakeTargetID sanitizes invalid UTF-8 bytes from custom TB implementations.
	sanitized := MakeTargetID("Test\xffBad", callerFunc)
	if sanitized.TestName != "Test\uFFFDBad" || sanitized.EnclosingFuncHash != wantTarget.EnclosingFuncHash {
		t.Fatalf("MakeTargetID invalid UTF-8 sanitization = %+v", sanitized)
	}
	wantSeed := shaLE(testName + "\x00" + propFunc + "\x00" + callerFunc)
	if gotSeed := DefaultSeed(testName, propFunc, callerFunc); gotSeed != wantSeed {
		t.Fatalf("DefaultSeed = %016x, want %016x", gotSeed, wantSeed)
	}
	// Single-field perturbation sensitivity across all three identity components (including closure suffix).
	if DefaultSeed(testName+"x", propFunc, callerFunc) == wantSeed {
		t.Fatalf("DefaultSeed insensitive to testName")
	}
	if DefaultSeed(testName, propFunc+"x", callerFunc) == wantSeed {
		t.Fatalf("DefaultSeed insensitive to propFunc")
	}
	if DefaultSeed(testName, propFunc, callerBase) == wantSeed {
		t.Fatalf("DefaultSeed insensitive to closure suffix in callerFunc")
	}

	// Build exact literal spec wire payload covering EVERY opcode and wire SpanKind (1..8,
	// both untagged 0x01..0x08 and tagged 0x11..0x18) without using any internal op*
	// constants, verifying EncodeToken, DecodeToken, and TapeDigest.
	negZero32 := float32(math.Copysign(0, -1))
	negZero64 := math.Copysign(0, -1)
	events := []Event{
		PushSpanEvent(SpanDraw, "x"),       // 0x11, 0x01, 'x'
		PushSpanEvent(SpanDraw, ""),        // 0x01
		PushSpanEvent(SpanBranch, ""),      // 0x02
		PushSpanEvent(SpanBranch, "0"),     // 0x12, 0x01, '0'
		PushSpanEvent(SpanCollection, ""),  // 0x03
		PushSpanEvent(SpanCollection, "C"), // 0x13, 0x01, 'C'
		PushSpanEvent(SpanElement, ""),     // 0x04
		PushSpanEvent(SpanElement, "E"),    // 0x14, 0x01, 'E'
		PushSpanEvent(SpanAction, ""),      // 0x05
		PushSpanEvent(SpanAction, "A"),     // 0x15, 0x01, 'A'
		PushSpanEvent(SpanSubslice, ""),    // 0x06
		PushSpanEvent(SpanSubslice, "S"),   // 0x16, 0x01, 'S'
		PushSpanEvent(SpanRecursive, ""),   // 0x07
		PushSpanEvent(SpanRecursive, "T"),  // 0x17, 0x01, 'T'
		PushSpanEvent(SpanPermSlice, ""),   // 0x08
		PushSpanEvent(SpanPermSlice, "P"),  // 0x18, 0x01, 'P'
		BoolEvent(false),                   // 0x21
		BoolEvent(true),                    // 0x22
		IntEvent(0),                        // 0x23, 0x00
		IntEvent(-1),                       // 0x23, 0x01
		IntEvent(1),                        // 0x23, 0x02
		IntEvent(math.MinInt64),            // 0x23, 10-byte zigzag MaxUint64
		IntEvent(math.MaxInt64),            // 0x23, 10-byte zigzag MaxUint64-1
		UintEvent(0),                       // 0x24, 0x00
		UintEvent(math.MaxUint64),          // 0x24, 10-byte LEB128 MaxUint64
		Float32Event(negZero32),            // 0x25, 00 00 00 80
		Float32Event(float32(math.NaN())),  // 0x25, 00 00 c0 7f
		ChoiceEvent(5),                     // 0x26, 0x05
		BytesEvent([]byte{0xab, 0xcd}),     // 0x27, 0x02, 0xab, 0xcd
		RunesEvent("λ"),                    // 0x28, 0x02, 0xce, 0xbb
		Float64Event(negZero64),            // 0x29, 00 00 00 00 00 00 00 80
		Float64Event(math.NaN()),           // 0x29, 00 00 00 00 00 00 f8 7f
		PopSpanEvent(), PopSpanEvent(), PopSpanEvent(), PopSpanEvent(),
		PopSpanEvent(), PopSpanEvent(), PopSpanEvent(), PopSpanEvent(),
		PopSpanEvent(), PopSpanEvent(), PopSpanEvent(), PopSpanEvent(),
		PopSpanEvent(), PopSpanEvent(), PopSpanEvent(), PopSpanEvent(),
	}

	var wantPayload []byte
	wantPayload = append(wantPayload,
		0x11, 0x01, 'x',
		0x01,
		0x02,
		0x12, 0x01, '0',
		0x03,
		0x13, 0x01, 'C',
		0x04,
		0x14, 0x01, 'E',
		0x05,
		0x15, 0x01, 'A',
		0x06,
		0x16, 0x01, 'S',
		0x07,
		0x17, 0x01, 'T',
		0x08,
		0x18, 0x01, 'P',
		0x21,
		0x22,
		0x23, 0x00,
		0x23, 0x01,
		0x23, 0x02,
		0x23, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
		0x23, 0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
		0x24, 0x00,
		0x24, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
		0x25, 0x00, 0x00, 0x00, 0x80,
		0x25, 0x00, 0x00, 0xc0, 0x7f,
		0x26, 0x05,
		0x27, 0x02, 0xab, 0xcd,
		0x28, 0x02, 0xce, 0xbb,
		0x29, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80,
		0x29, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf8, 0x7f,
		0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
		0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
	)

	// Verify TapeDigest against independent sha256(wantPayload) golden oracle + perturbation sensitivity.
	if gotTD, wantTD := TapeDigest(events), sha256.Sum256(wantPayload); gotTD != wantTD {
		t.Fatalf("TapeDigest = %x, want %x", gotTD, wantTD)
	}
	if TapeDigest(events) == TapeDigest(events[:len(events)-1]) {
		t.Fatalf("TapeDigest insensitive to event perturbation")
	}
	if TapeDigest(nil) == TapeDigest([]Event{BoolEvent(false)}) {
		t.Fatalf("TapeDigest collapsed empty and non-empty tapes")
	}

	// Verify ChoiceDigest against independent sha256(kind || LE64(len) || payload) oracle +
	// kind, length, and payload perturbation sensitivity.
	choiceOracle := func(k EventKind, p []byte) [sha256.Size]byte {
		var buf []byte
		buf = append(buf, byte(k))
		buf = binary.LittleEndian.AppendUint64(buf, uint64(len(p)))
		buf = append(buf, p...)
		return sha256.Sum256(buf)
	}
	payloadA := []byte("abc")
	payloadB := []byte("abd")
	if gotCD, wantCD := ChoiceDigest(EvBytes, payloadA), choiceOracle(EvBytes, payloadA); gotCD != wantCD {
		t.Fatalf("ChoiceDigest(EvBytes, abc) = %x, want %x", gotCD, wantCD)
	}
	if gotCD, wantCD := ChoiceDigest(EvRunes, payloadA), choiceOracle(EvRunes, payloadA); gotCD != wantCD {
		t.Fatalf("ChoiceDigest(EvRunes, abc) = %x, want %x", gotCD, wantCD)
	}
	if ChoiceDigest(EvBytes, payloadA) == ChoiceDigest(EvBytes, payloadB) {
		t.Fatalf("ChoiceDigest insensitive to payload contents")
	}
	if ChoiceDigest(EvBytes, nil) == ChoiceDigest(EvBytes, []byte{0}) {
		t.Fatalf("ChoiceDigest insensitive to payload length")
	}
	if ChoiceDigest(EvBytes, payloadA) == ChoiceDigest(EvRunes, payloadA) {
		t.Fatalf("ChoiceDigest insensitive to EventKind")
	}

	// Build exact uncompressed target header (1B flags + 8B EnclosingFuncHash + uvarint len + UTF-8 TestName)
	// + payload and decode it independently.
	var raw []byte
	raw = append(raw, 0x00) // complete, uncompressed
	raw = binary.LittleEndian.AppendUint64(raw, wantTarget.EnclosingFuncHash)
	raw = append(raw, byte(len(testName))) // 14 < 128 -> single-byte uvarint 0x0e
	raw = append(raw, testName...)
	raw = append(raw, wantPayload...)
	goldenToken := "assay1:" + base64.RawURLEncoding.EncodeToString(raw)

	dec, err := DecodeToken(goldenToken)
	if err != nil {
		t.Fatalf("DecodeToken(goldenToken) failed: %v", err)
	}
	if dec.Target != wantTarget || dec.IsPrefix || !EqualEvents(dec.Events, events) {
		t.Fatalf("DecodeToken(goldenToken) mismatch:\ngot:  %+v\nwant: %+v", dec, Token{Target: wantTarget, Events: events})
	}

	// Verify EncodeToken emits exact header byte positions and exact uncompressed payload
	// on an incompressible single-event token (where flate would expand).
	tinyTok := Token{Target: wantTarget, IsPrefix: true, Events: []Event{IntEvent(-1), UintEvent(7)}}
	tinyEnc := EncodeToken(tinyTok)
	tinyRaw, err := base64.RawURLEncoding.Strict().DecodeString(tinyEnc[len("assay1:"):])
	if err != nil {
		t.Fatalf("base64 decode of tinyEnc failed: %v", err)
	}
	var wantTinyRaw []byte
	wantTinyRaw = append(wantTinyRaw, 0x01) // prefix=1, deflated=0
	wantTinyRaw = binary.LittleEndian.AppendUint64(wantTinyRaw, wantTarget.EnclosingFuncHash)
	wantTinyRaw = append(wantTinyRaw, byte(len(testName)))
	wantTinyRaw = append(wantTinyRaw, testName...)
	wantTinyRaw = append(wantTinyRaw, 0x23, 0x01, 0x24, 0x07)
	if !bytes.Equal(tinyRaw, wantTinyRaw) {
		t.Fatalf("EncodeToken literal bytes:\ngot:  %x\nwant: %x", tinyRaw, wantTinyRaw)
	}
	_ = checkedTokenCodec(t, Token{Target: wantTarget, Events: events})
	_ = checkedTokenCodec(t, tinyTok)
}

func TestStripClosureSuffixAndRunFlagModels(t *testing.T) {
	closureCases := []struct {
		in   string
		want string
	}{
		{"", ""},
		{"123", "123"},
		{"TestNoPkg", "TestNoPkg"},
		{"TestNoPkg-range1", "TestNoPkg-range1"},
		{"example.com/TestNoPkg-range1", "example.com/TestNoPkg-range1"},
		// A single-dot identifier <pkg>.func1 has no symbol after <pkg> if .func1 were stripped,
		// so <pkg>.<symbol> preservation retains it unchanged, whereas main.TestMain.func1 and 1-char symbols strip.
		{"NoPkg.func1", "NoPkg.func1"},
		{"main.TestMain.func1", "main.TestMain"},
		{"example.com/pkg.F.func1", "example.com/pkg.F"},
		{"p.F.func1", "p.F"},
		// Top-level function literally named func1 must NOT lose its symbol name, while closures (.func1, .2) inside it strip.
		{"pkg.func1", "pkg.func1"},
		{"pkg.0", "pkg.0"},
		{"example.com/a/b.func1", "example.com/a/b.func1"},
		{"example.com/a/b.func1.2", "example.com/a/b.func1"},
		{"example.com/a/b.func1.func1", "example.com/a/b.func1"},
		{"example.com/a/b.func1.func2.3", "example.com/a/b.func1"},
		// Standard compiler closure & wrapper suffix forms (including standalone inlined .<digits> and digit boundaries 0 and 9).
		{"example.com/p.TestA.func0", "example.com/p.TestA"},
		{"example.com/p.TestA.func19", "example.com/p.TestA"},
		{"example.com/p.TestA.func1.2.3", "example.com/p.TestA"},
		{"example.com/p.checkCodecLaws.1", "example.com/p.checkCodecLaws"},
		{"example.com/p.checkCodecLaws.1.2", "example.com/p.checkCodecLaws"},
		{"example.com/p.TestA-range1", "example.com/p.TestA"},
		{"example.com/p.TestA-range1.2", "example.com/p.TestA"},
		{"example.com/p.TestA.deferwrap1", "example.com/p.TestA"},
		{"example.com/p.TestA.gowrap9", "example.com/p.TestA"},
		{"example.com/p.TestA.func1-range2.deferwrap3.gowrap4.5", "example.com/p.TestA"},
		// Receiver methods (preserving method names matching closure keywords!), %2e-escaped dotted import paths,
		// init.0 blocks, and generic shape/elision names.
		{"example.com/p.(*Suite).TestA.func1", "example.com/p.(*Suite).TestA"},
		{"example.com/p.(*Suite).TestA.1", "example.com/p.(*Suite).TestA"},
		{"example.com/p.(*Suite).F.func1", "example.com/p.(*Suite).F"},
		{"example.com/p.(*Suite).func1", "example.com/p.(*Suite).func1"},
		{"example.com/p.(*Suite).func1.2", "example.com/p.(*Suite).func1"},
		{"example.com/p.(*Suite).func1.func1", "example.com/p.(*Suite).func1"},
		{"example.com/p.(*Suite).deferwrap1", "example.com/p.(*Suite).deferwrap1"},
		{"example.com/p.(*Suite).gowrap1", "example.com/p.(*Suite).gowrap1"},
		{"example.com/p.(*Suite[[2]int]).TestA.func1", "example.com/p.(*Suite[[2]int]).TestA"},
		{"example.com/p.(*Suite[a/b]).TestA.func1", "example.com/p.(*Suite[a/b]).TestA"},
		{"example.com/p.(*Suite[...]/[...]).func1", "example.com/p.(*Suite[...]/[...]).func1"},
		{"example.com/p.(*Suite[...]/[...]).func1.func1", "example.com/p.(*Suite[...]/[...]).func1"},
		{"example.com/p.(*Box[func(int) (bool, error)]).TestA.func1", "example.com/p.(*Box[func(int) (bool, error)]).TestA"},
		{"example.com/p.(*Box[func(int)]).func1", "example.com/p.(*Box[func(int)]).func1"},
		{"example.com/p.(*Box[struct{ X int \"a)b\" }]).TestA.func1", "example.com/p.(*Box[struct{ X int \"a)b\" }]).TestA"},
		{"example.com/p.(*Box[struct{ X int \"a\\\")b\" }]).TestA.func1", "example.com/p.(*Box[struct{ X int \"a\\\")b\" }]).TestA"},
		{"example.com/p.(*Box[struct{ X int \"a\\\")b\" }]).func1", "example.com/p.(*Box[struct{ X int \"a\\\")b\" }]).func1"},
		{"example.com/p.(*Box[struct{ X int \"a)\\\\\" }]).TestA.func1", "example.com/p.(*Box[struct{ X int \"a)\\\\\" }]).TestA"},
		{"example.com/p.(*Box[struct{ X int \"a)\\\\\" }]).func1", "example.com/p.(*Box[struct{ X int \"a)\\\\\" }]).func1"},
		{"example.com/p.(*Box[struct{ X int \"a)\\\"\" }]).TestA.func1", "example.com/p.(*Box[struct{ X int \"a)\\\"\" }]).TestA"},
		{"example.com/p.(*Box[struct{ X int \"a\" }]).TestA.func1", "example.com/p.(*Box[struct{ X int \"a\" }]).TestA"},
		{"gopkg.in/yaml%2ev3.func1", "gopkg.in/yaml%2ev3.func1"},
		{"gopkg.in/yaml%2ev3.TestA.func1", "gopkg.in/yaml%2ev3.TestA"},
		{"gopkg.in/yaml%2ev3.TestA.1", "gopkg.in/yaml%2ev3.TestA"},
		{"example.com/p.init.0", "example.com/p.init"},
		{"example.com/p.init.0.func1", "example.com/p.init"},
		{"example.com/p.init.0.func2.1", "example.com/p.init"},
		{"example.com/p.check[other.com/q.Type].func1.2", "example.com/p.check[other.com/q.Type]"},
		{"example.com/p.check[other.com/q.Type].1", "example.com/p.check[other.com/q.Type]"},
		{"example.com/p.check[other.com/q.Type]", "example.com/p.check[other.com/q.Type]"},
		{"example.com/p.TestA[struct{X int \"a/b\"}].func1", "example.com/p.TestA[struct{X int \"a/b\"}]"},
		{"example.com/p.GenFn[go.shape.struct { X [2]int \"tag:\\\"]/\\\"\" }].func1", "example.com/p.GenFn[go.shape.struct { X [2]int \"tag:\\\"]/\\\"\" }]"},
		{"example.com/p.GenFn[...]/[...].func1", "example.com/p.GenFn[...]/[...]"},
		{"example.com/p.GenFn[...]/[...].1", "example.com/p.GenFn[...]/[...]"},
		{"example.com/p.Fn(int).func1", "example.com/p.Fn(int)"},
		{"example.com/p.[a/b].func1", "example.com/p.[a/b]"},
		{"a.b/c.func1", "a.b/c.func1"},
		{"func1[other.com/q.Type].func1", "func1[other.com/q.Type].func1"},
		{"[other.com/q.Type].func1", "[other.com/q.Type].func1"},
		{"(*Suite).func1", "(*Suite).func1"},
		{"(*Suite).TestA.func1", "(*Suite).TestA.func1"},
		{".a/p.(*Suite.func1", ".a/p.(*Suite.func1"},
		{"example.com/p.(*Suite)xy.func1", "example.com/p.(*Suite)xy.func1"},
		{"example.com/p.(*Suite)..func1", "example.com/p.(*Suite)..func1"},
		// Non-closure suffixes, zero-digit keywords/dots, and boundary characters around '0'..'9' ('/' and ':') must remain intact.
		{"example.com/p.TestA2", "example.com/p.TestA2"},
		{"example.com/p.TestA.func", "example.com/p.TestA.func"},
		{"example.com/p.TestA-range", "example.com/p.TestA-range"},
		{"example.com/p.(*Suite).deferwrap", "example.com/p.(*Suite).deferwrap"},
		{"example.com/p.(*Suite).gowrap", "example.com/p.(*Suite).gowrap"},
		{"example.com/p.TestA.", "example.com/p.TestA."},
		{"example.com/p.glob..func1", "example.com/p.glob."},
		{"example.com/p.TestA.func/", "example.com/p.TestA.func/"},
		{"example.com/p.TestA.func:", "example.com/p.TestA.func:"},
		{"example.com/p.TestA.func1/", "example.com/p.TestA.func1/"},
		{"example.com/p.TestA.func1:", "example.com/p.TestA.func1:"},
		{"example.com/p.(*Suite).TestA.func/", "example.com/p.(*Suite).TestA.func/"},
		{"example.com/p.(*Suite).TestA.func1/", "example.com/p.(*Suite).TestA.func1/"},
		// Malformed / degenerate prefixes preserve <pkg>.<symbol> totality.
		{".func1", ".func1"},
		{".func1.func2", ".func1.func2"},
		{"a/.func1.func2", "a/.func1.func2"},
		{"pkg..func1", "pkg..func1"},
		// Inlined function, method, and generic closure chains plus parser boundary guards.
		{"github.com/greatliontech/assay/internal/ir.TestStripClosureSuffixAndRunFlagModels.inlinedClosureProbeHelper.func3", "github.com/greatliontech/assay/internal/ir.inlinedClosureProbeHelper"},
		{"github.com/greatliontech/assay/internal/ir.TestStripClosureSuffixAndRunFlagModels.func1.inlinedClosureProbeHelper.1", "github.com/greatliontech/assay/internal/ir.inlinedClosureProbeHelper"},
		{"example.com/p.TestFoo.func1.h1.h2.1", "example.com/p.h2"},
		{"example.com/p.(*Suite).TestFoo.func1.inlinedHelper.1", "example.com/p.inlinedHelper"},
		{"example.com/p.TestFoo.func1.(*Helper[int]).func1.1", "example.com/p.(*Helper[int]).func1"},
		{"example.com/p.TestFoo.func1.genHelper[other.com/q.Type].1", "example.com/p.genHelper[other.com/q.Type]"},
		{"example.com/p.TestFoo-range1.inlinedHelper.func2", "example.com/p.inlinedHelper"},
		{"example.com/p.(*Suite).Method-fm.func1", "example.com/p.(*Suite).Method-fm"},
		{"example.com/p.(T).TestA.func1", "example.com/p.(T).TestA"},
		{"example.com/p.glob.-range1", "example.com/p.glob."},
		{"example.com/p.glob.func1", "example.com/p.glob"},
		{"example.com/p.Outer.func1x.func2", "example.com/p.func1x"},
		{"example.com/p.TestA-range1x.func1", "example.com/p.TestA-range1x"},
		{"example.com/p.TestA.glob..func1", "example.com/p.TestA.glob..func1"},
		{"example.com/p.().TestA.func1", "example.com/p.().TestA.func1"},
		{"example.com/p.(*Suite).(bad).func1", "example.com/p.(*Suite).(bad).func1"},
		{"example.com/p.(*Suite).", "example.com/p.(*Suite)."},
		{"example.com/p.(*Suite)", "example.com/p.(*Suite)"},
		{"pkg.", "pkg."},
		{"example.com/p.Gen[unclosed.func1", "example.com/p.Gen[unclosed.func1"},
		{"example.com/p.GenFn[...]/[unclosed.func1", "example.com/p.GenFn[...]/[unclosed.func1"},
		{"p.GenFn[...]/[unclosed.func1", "p.GenFn[...]/[unclosed.func1"},
		{"example.com/p.Fn(unclosed.func1", "example.com/p.Fn(unclosed.func1"},
		{"example.com/p.TestA.func1-notrange", "example.com/p.TestA.func1-notrange"},
		{"example.com/p.-range1", "example.com/p.-range1"},
		{"example.com/p.)bad.func1", "example.com/p.)bad.func1"},
		{"example.com/p.]bad.func1", "example.com/p.]bad.func1"},
		{"example.com/p.Gen[int].bad/sym.func1", "example.com/p.Gen[int].bad/sym.func1"},
		{"example.com/p.bad:sym.func1", "example.com/p.bad:sym.func1"},
	}
	for _, tc := range closureCases {
		got := StripClosureSuffix(tc.in)
		if got != tc.want {
			t.Fatalf("StripClosureSuffix(%q) = %q, want %q", tc.in, got, tc.want)
		}
		if twice := StripClosureSuffix(got); twice != got {
			t.Fatalf("StripClosureSuffix(%q) not idempotent: %q", got, twice)
		}
		if gotHash, wantHash := EnclosingFuncHash(tc.in), HashIdentity(tc.want); gotHash != wantHash {
			t.Fatalf("EnclosingFuncHash(%q) = %x, want %x", tc.in, gotHash, wantHash)
		}
	}

	// Exact golden output assertions for FormatGoTestRunFlag before constructive model sweep.
	goldenFlags := []struct {
		in   string
		want string
	}{
		{"", ""},
		{"TestSimple", "-run '^TestSimple$'"},
		{"TestParent/sub_1/leaf#02", "-run '^TestParent$/^sub_1$/^leaf#02$'"},
		{"TestQuotes/it's", `-run '^TestQuotes$/^it'\''s$'`},
	}
	for _, gf := range goldenFlags {
		if got := FormatGoTestRunFlag(gf.in); got != gf.want {
			t.Fatalf("FormatGoTestRunFlag(%q) = %q, want %q", gf.in, got, gf.want)
		}
	}

	// Constructive ground-truth equivalence against stdlib regexp.QuoteMeta + canonical
	// single-quote escaping across every ASCII byte, regex metacharacters, slashes, quotes, and UTF-8.
	var allASCII strings.Builder
	for b := range 128 {
		if b != '/' {
			allASCII.WriteByte(byte(b))
		}
	}
	runNames := []string{
		"TestSimple",
		"TestParent/sub_1/leaf#02",
		"TestMeta/a+b*(c)?|[d]{1,2}^$.\\",
		"TestQuotes/it's_'quoted'/end'",
		"TestEmptySeg//tail",
		"TestUnicode/λ_🔥_العربية",
		"TestAllASCII/" + allASCII.String(),
	}

	for _, name := range runNames {
		segs := strings.Split(name, "/")
		wantParts := make([]string, len(segs))
		for i, seg := range segs {
			wantParts[i] = "^" + regexp.QuoteMeta(seg) + "$"
		}
		wantPattern := strings.Join(wantParts, "/")
		wantFlag := "-run '" + strings.ReplaceAll(wantPattern, "'", `'\''`) + "'"

		flagStr := FormatGoTestRunFlag(name)
		if flagStr != wantFlag {
			t.Fatalf("FormatGoTestRunFlag(%q) = %q, want %q", name, flagStr, wantFlag)
		}
		// Compile each anchored segment regex and verify exact match + sibling non-match.
		for i, part := range wantParts {
			re, err := regexp.Compile(part)
			if err != nil {
				t.Fatalf("invalid segment regex %q for %q: %v", part, name, err)
			}
			if !re.MatchString(segs[i]) {
				t.Fatalf("segment regex %q failed to match %q", part, segs[i])
			}
			if re.MatchString(segs[i] + "Extra") {
				t.Fatalf("segment regex %q unexpectedly matched suffix %q", part, segs[i]+"Extra")
			}
		}
	}

	// End-to-end live runtime.CallersFrames verification across direct calls,
	// non-inlined helpers, inlined helpers called directly and inside outer
	// closures, range-over-func bodies, and pointer-receiver methods named func1.
	wantHelper := "github.com/greatliontech/assay/internal/ir.inlinedClosureProbeHelper"
	directClosureFrame := inlinedClosureProbeHelper()
	var inlinedIntoOuterClosureFrame string
	func() {
		inlinedIntoOuterClosureFrame = inlinedClosureProbeHelper()
	}()
	if StripClosureSuffix(directClosureFrame) != wantHelper {
		t.Fatalf("direct helper closure frame %q stripped to %q, want %q",
			directClosureFrame, StripClosureSuffix(directClosureFrame), wantHelper)
	}
	if StripClosureSuffix(inlinedIntoOuterClosureFrame) != wantHelper {
		t.Fatalf("inlined-into-closure helper frame %q stripped to %q, want %q",
			inlinedIntoOuterClosureFrame, StripClosureSuffix(inlinedIntoOuterClosureFrame), wantHelper)
	}
	if EnclosingFuncHash(directClosureFrame) != EnclosingFuncHash(inlinedIntoOuterClosureFrame) {
		t.Fatalf("EnclosingFuncHash differed between direct (%q) and inlined-into-closure (%q)",
			directClosureFrame, inlinedIntoOuterClosureFrame)
	}

	wantNoinlineHelper := "github.com/greatliontech/assay/internal/ir.noinlineClosureProbeHelper"
	directNoinlineFrame := noinlineClosureProbeHelper()
	var outerClosureNoinlineFrame string
	func() {
		outerClosureNoinlineFrame = noinlineClosureProbeHelper()
	}()
	if StripClosureSuffix(directNoinlineFrame) != wantNoinlineHelper {
		t.Fatalf("direct noinline helper closure frame %q stripped to %q, want %q",
			directNoinlineFrame, StripClosureSuffix(directNoinlineFrame), wantNoinlineHelper)
	}
	if StripClosureSuffix(outerClosureNoinlineFrame) != wantNoinlineHelper {
		t.Fatalf("outer-closure noinline helper frame %q stripped to %q, want %q",
			outerClosureNoinlineFrame, StripClosureSuffix(outerClosureNoinlineFrame), wantNoinlineHelper)
	}
	if EnclosingFuncHash(directNoinlineFrame) != EnclosingFuncHash(outerClosureNoinlineFrame) {
		t.Fatalf("EnclosingFuncHash differed between direct (%q) and outer-closure (%q) noinline helper",
			directNoinlineFrame, outerClosureNoinlineFrame)
	}

	var ps probeReceiverSuite
	wantRecvFunc1 := "github.com/greatliontech/assay/internal/ir.(*probeReceiverSuite).func1"
	if got := StripClosureSuffix(ps.func1(false)); got != wantRecvFunc1 {
		t.Fatalf("pointer-receiver method func1 frame %q stripped to %q, want %q", ps.func1(false), got, wantRecvFunc1)
	}
	if got := StripClosureSuffix(ps.func1(true)); got != wantRecvFunc1 {
		t.Fatalf("closure inside pointer-receiver method func1 frame %q stripped to %q, want %q", ps.func1(true), got, wantRecvFunc1)
	}
	var inlinedRecvClosureFrame string
	func() {
		inlinedRecvClosureFrame = ps.func1(true)
	}()
	if got := StripClosureSuffix(inlinedRecvClosureFrame); got != wantRecvFunc1 {
		t.Fatalf("inlined receiver-method closure frame %q stripped to %q, want %q",
			inlinedRecvClosureFrame, got, wantRecvFunc1)
	}
	if EnclosingFuncHash(inlinedRecvClosureFrame) != HashIdentity(wantRecvFunc1) {
		t.Fatalf("EnclosingFuncHash(%q) = %x, want %x",
			inlinedRecvClosureFrame, EnclosingFuncHash(inlinedRecvClosureFrame), HashIdentity(wantRecvFunc1))
	}

	var rangeBodyFrame string
	iterOnce := func(yield func(int) bool) { _ = yield(1) }
	for range iterOnce {
		rangeBodyFrame = captureImmediateCallerFunction()
	}
	wantSelf := "github.com/greatliontech/assay/internal/ir.TestStripClosureSuffixAndRunFlagModels"
	if got := StripClosureSuffix(rangeBodyFrame); got != wantSelf {
		t.Fatalf("range-over-func frame %q stripped to %q, want %q", rangeBodyFrame, got, wantSelf)
	}
}

func captureImmediateCallerFunction() string {
	var pcs [4]uintptr
	n := runtime.Callers(2, pcs[:])
	frames := runtime.CallersFrames(pcs[:n])
	f, _ := frames.Next()
	return f.Function
}

func inlinedClosureProbeHelper() string {
	return func() string {
		return captureImmediateCallerFunction()
	}()
}

//go:noinline
func noinlineClosureProbeHelper() string {
	return func() string {
		return captureImmediateCallerFunction()
	}()
}

type probeReceiverSuite struct{}

func (s *probeReceiverSuite) func1(inClosure bool) string {
	if !inClosure {
		return captureImmediateCallerFunction()
	}
	return func() string {
		return captureImmediateCallerFunction()
	}()
}

func TestPrimitiveOrderChoiceAndUintParseModels(t *testing.T) {
	// 1. Exact golden order-bijection points for Int64ToOrderU64 and OrderU64ToInt64.
	orderGoldens := []struct {
		i int64
		u uint64
	}{
		{math.MinInt64, 0},
		{math.MinInt64 + 1, 1},
		{-2, (uint64(1) << 63) - 2},
		{-1, (uint64(1) << 63) - 1},
		{0, uint64(1) << 63},
		{1, (uint64(1) << 63) + 1},
		{2, (uint64(1) << 63) + 2},
		{math.MaxInt64 - 1, math.MaxUint64 - 1},
		{math.MaxInt64, math.MaxUint64},
	}
	for _, tc := range orderGoldens {
		if gotU := Int64ToOrderU64(tc.i); gotU != tc.u {
			t.Fatalf("Int64ToOrderU64(%d) = 0x%x, want 0x%x", tc.i, gotU, tc.u)
		}
		if gotI := OrderU64ToInt64(tc.u); gotI != tc.i {
			t.Fatalf("OrderU64ToInt64(0x%x) = %d, want %d", tc.u, gotI, tc.i)
		}
	}

	// 2. Exact PositiveArms, ChoiceCard, and ClampChoiceArm boundary tables.
	type clampProbe struct {
		raw    uint64
		want   uint64
		wantOK bool
	}
	zeroProbes := []clampProbe{
		{0, 0, false},
		{1, 0, false},
		{2, 0, false},
		{uint64(1) << 32, 0, false},
		{math.MaxUint64, 0, false},
	}
	choiceCases := []struct {
		name      string
		weights   []uint32
		wantFirst int
		wantCount int
		probes    []clampProbe
	}{
		{name: "nil_weights", weights: nil, wantFirst: -1, wantCount: 0, probes: zeroProbes},
		{name: "empty_weights", weights: []uint32{}, wantFirst: -1, wantCount: 0, probes: zeroProbes},
		{name: "single_zero", weights: []uint32{0}, wantFirst: -1, wantCount: 0, probes: zeroProbes},
		{name: "all_zeros", weights: []uint32{0, 0, 0}, wantFirst: -1, wantCount: 0, probes: zeroProbes},
		{
			name:      "single_positive_at_zero",
			weights:   []uint32{1},
			wantFirst: 0,
			wantCount: 1,
			probes: []clampProbe{
				{0, 0, true},
				{1, 0, true},
				{math.MaxUint64, 0, true},
			},
		},
		{
			name:      "arm_zero_and_later_positive",
			weights:   []uint32{1, 0, 2},
			wantFirst: 0,
			wantCount: 2,
			probes: []clampProbe{
				{0, 0, true},
				{1, 0, true},
				{2, 2, true},
				{math.MaxUint64, 2, true},
			},
		},
		{
			name:      "dense_positive_from_zero",
			weights:   []uint32{1, 2},
			wantFirst: 0,
			wantCount: 2,
			probes: []clampProbe{
				{0, 0, true},
				{1, 1, true},
				{2, 1, true},
				{99, 1, true},
				{math.MaxUint64, 1, true},
			},
		},
		{
			name:      "single_positive_interior",
			weights:   []uint32{0, 1, 0},
			wantFirst: 1,
			wantCount: 1,
			probes: []clampProbe{
				{0, 1, true},
				{1, 1, true},
				{2, 1, true},
				{50, 1, true},
				{math.MaxUint64, 1, true},
			},
		},
		{
			name:      "adjacent_fallback_positive",
			weights:   []uint32{0, 1, 2},
			wantFirst: 1,
			wantCount: 2,
			probes: []clampProbe{
				{0, 1, true},
				{1, 1, true},
				{2, 2, true},
				{math.MaxUint64, 2, true},
			},
		},
		{
			name:      "single_positive_last",
			weights:   []uint32{0, 0, 1},
			wantFirst: 2,
			wantCount: 1,
			probes: []clampProbe{
				{0, 2, true},
				{1, 2, true},
				{2, 2, true},
				{3, 2, true},
				{math.MaxUint64, 2, true},
			},
		},
		{
			name:      "sparse_positive_backoff",
			weights:   []uint32{0, 0, 1, 0, 0, 5, 0},
			wantFirst: 2,
			wantCount: 2,
			probes: []clampProbe{
				{0, 2, true},
				{1, 2, true},
				{2, 2, true},
				{3, 2, true},
				{4, 2, true},
				{5, 5, true},
				{6, 5, true},
				{7, 5, true},
				{uint64(1) << 32, 5, true},
				{math.MaxUint64, 5, true},
			},
		},
		{
			name:      "three_sparse_positive_arms",
			weights:   []uint32{0, 2, 0, 7, 0, 9},
			wantFirst: 1,
			wantCount: 3,
			probes: []clampProbe{
				{0, 1, true},
				{1, 1, true},
				{2, 1, true},
				{3, 3, true},
				{4, 3, true},
				{5, 5, true},
				{6, 5, true},
				{math.MaxUint64, 5, true},
			},
		},
	}
	for _, tc := range choiceCases {
		gotFirst, gotCount := PositiveArms(tc.weights)
		if gotFirst != tc.wantFirst || gotCount != tc.wantCount {
			t.Fatalf("%s: PositiveArms(%v) = (%d, %d), want (%d, %d)",
				tc.name, tc.weights, gotFirst, gotCount, tc.wantFirst, tc.wantCount)
		}
		gotCard, gotOK := ChoiceCard(tc.weights)
		if !gotOK || gotCard != uint64(tc.wantCount) {
			t.Fatalf("%s: ChoiceCard(%v) = (%d, %v), want (%d, true)",
				tc.name, tc.weights, gotCard, gotOK, tc.wantCount)
		}
		for _, p := range tc.probes {
			if got, ok := ClampChoiceArm(p.raw, tc.weights); ok != p.wantOK || got != p.want {
				t.Fatalf("%s: ClampChoiceArm(%d, %v) = (%d, %v), want (%d, %v)",
					tc.name, p.raw, tc.weights, got, ok, p.want, p.wantOK)
			}
		}
	}

	// 3. Exact valid ParseASCIIUint64 boundary table.
	validUintCases := []struct {
		in   string
		want uint64
	}{
		{"0", 0},
		{"00", 0},
		{"007", 7},
		{"9", 9},
		{"10", 10},
		{"1234567890", 1234567890},
		{"18446744073709551614", math.MaxUint64 - 1},
		{"18446744073709551615", math.MaxUint64},
		{"00018446744073709551615", math.MaxUint64},
	}
	for _, tc := range validUintCases {
		if got, ok := ParseASCIIUint64(tc.in); !ok || got != tc.want {
			t.Fatalf("ParseASCIIUint64(%q) = (%d, %v), want (%d, true)", tc.in, got, ok, tc.want)
		}
	}

	// 4. Constructive TryFromRuneTables models across interval (Stride == 1 with
	// ignored inverted Stride > 1) and bitset (R16 and R32 Stride > 1, including Lo == Hi) paths.
	rtInterval, errMsg := TryFromRuneTables(&unicode.RangeTable{
		R16: []unicode.Range16{
			{Lo: 'c', Hi: 'a', Stride: 3},
			{Lo: 'x', Hi: 'z', Stride: 1},
		},
		R32: []unicode.Range32{
			{Lo: 0x10010, Hi: 0x10000, Stride: 3},
		},
	})
	if errMsg != "" {
		t.Fatalf("TryFromRuneTables(rtInterval) failed: %q", errMsg)
	}
	assertRuneSpansOracle(t, "try_rtInterval", rtInterval, RuneModeTable, []RuneSpan{
		{Lo: 'x', Hi: 'z', Cumul: 0},
	})
	if rtInterval.Target() != 'x' {
		t.Fatalf("rtInterval.Target() = %U, want 'x'", rtInterval.Target())
	}

	rtBitset16, errMsg := TryFromRuneTables(&unicode.RangeTable{
		R16: []unicode.Range16{
			{Lo: 'a', Hi: 'e', Stride: 2},
			{Lo: 'k', Hi: 'k', Stride: 2},
		},
	})
	if errMsg != "" {
		t.Fatalf("TryFromRuneTables(rtBitset16) failed: %q", errMsg)
	}
	assertRuneSpansOracle(t, "try_rtBitset16", rtBitset16, RuneModeTable, []RuneSpan{
		{Lo: 'a', Hi: 'a', Cumul: 0},
		{Lo: 'c', Hi: 'c', Cumul: 1},
		{Lo: 'e', Hi: 'e', Cumul: 2},
		{Lo: 'k', Hi: 'k', Cumul: 3},
	})
	if rtBitset16.Target() != 'a' {
		t.Fatalf("rtBitset16.Target() = %U, want 'a'", rtBitset16.Target())
	}

	rtBitset32, errMsg := TryFromRuneTables(&unicode.RangeTable{
		R32: []unicode.Range32{
			{Lo: 0x10000, Hi: 0x10004, Stride: 2},
			{Lo: 0x10010, Hi: 0x10010, Stride: 2},
		},
	})
	if errMsg != "" {
		t.Fatalf("TryFromRuneTables(rtBitset32) failed: %q", errMsg)
	}
	assertRuneSpansOracle(t, "try_rtBitset32", rtBitset32, RuneModeTable, []RuneSpan{
		{Lo: 0x10000, Hi: 0x10000, Cumul: 0},
		{Lo: 0x10002, Hi: 0x10002, Cumul: 1},
		{Lo: 0x10004, Hi: 0x10004, Cumul: 2},
		{Lo: 0x10010, Hi: 0x10010, Cumul: 3},
	})
	if rtBitset32.Target() != 0x10000 {
		t.Fatalf("rtBitset32.Target() = %U, want U+10000", rtBitset32.Target())
	}
}

func TestRuneRangeAlphabetModels(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x20ee2a6e, 0x00010203))

	cases := []struct {
		name       string
		lo         rune
		hi         rune
		wantLen    uint64
		wantTarget rune
		wantSpans  []RuneSpan
		maxSeqLen  int
	}{
		{
			name:       "contains_a_interior",
			lo:         'A',
			hi:         'z',
			wantLen:    58,
			wantTarget: 'a',
			wantSpans:  []RuneSpan{{Lo: 'A', Hi: 'z', Cumul: 0}},
			maxSeqLen:  2,
		},
		{
			name:       "contains_a_lower_bound",
			lo:         'a',
			hi:         'z',
			wantLen:    26,
			wantTarget: 'a',
			wantSpans:  []RuneSpan{{Lo: 'a', Hi: 'z', Cumul: 0}},
			maxSeqLen:  3,
		},
		{
			name:       "contains_a_upper_bound",
			lo:         '0',
			hi:         'a',
			wantLen:    50,
			wantTarget: 'a',
			wantSpans:  []RuneSpan{{Lo: '0', Hi: 'a', Cumul: 0}},
			maxSeqLen:  2,
		},
		{
			name:       "below_a_digits",
			lo:         '0',
			hi:         '9',
			wantLen:    10,
			wantTarget: '0',
			wantSpans:  []RuneSpan{{Lo: '0', Hi: '9', Cumul: 0}},
			maxSeqLen:  3,
		},
		{
			name:       "adjacent_below_a",
			lo:         'A',
			hi:         '`',
			wantLen:    32,
			wantTarget: 'A',
			wantSpans:  []RuneSpan{{Lo: 'A', Hi: '`', Cumul: 0}},
			maxSeqLen:  2,
		},
		{
			name:       "adjacent_above_a",
			lo:         'b',
			hi:         'z',
			wantLen:    25,
			wantTarget: 'b',
			wantSpans:  []RuneSpan{{Lo: 'b', Hi: 'z', Cumul: 0}},
			maxSeqLen:  3,
		},
		{
			name:       "post_surrogate_supplementary",
			lo:         0x1F600,
			hi:         0x1F604,
			wantLen:    5,
			wantTarget: 0x1F600,
			wantSpans:  []RuneSpan{{Lo: 0x1F600, Hi: 0x1F604, Cumul: 0}},
			maxSeqLen:  3,
		},
		{
			name:       "singleton_a",
			lo:         'a',
			hi:         'a',
			wantLen:    1,
			wantTarget: 'a',
			wantSpans:  []RuneSpan{{Lo: 'a', Hi: 'a', Cumul: 0}},
			maxSeqLen:  4,
		},
		{
			name:       "singleton_non_a",
			lo:         'x',
			hi:         'x',
			wantLen:    1,
			wantTarget: 'x',
			wantSpans:  []RuneSpan{{Lo: 'x', Hi: 'x', Cumul: 0}},
			maxSeqLen:  4,
		},
		{
			name:       "singleton_nul",
			lo:         0x0000,
			hi:         0x0000,
			wantLen:    1,
			wantTarget: 0x0000,
			wantSpans:  []RuneSpan{{Lo: 0x0000, Hi: 0x0000, Cumul: 0}},
			maxSeqLen:  4,
		},
		{
			name:       "singleton_pre_surrogate_boundary",
			lo:         0xD7FF,
			hi:         0xD7FF,
			wantLen:    1,
			wantTarget: 0xD7FF,
			wantSpans:  []RuneSpan{{Lo: 0xD7FF, Hi: 0xD7FF, Cumul: 0}},
			maxSeqLen:  4,
		},
		{
			name:       "singleton_post_surrogate_boundary",
			lo:         0xE000,
			hi:         0xE000,
			wantLen:    1,
			wantTarget: 0xE000,
			wantSpans:  []RuneSpan{{Lo: 0xE000, Hi: 0xE000, Cumul: 0}},
			maxSeqLen:  4,
		},
		{
			name:       "singleton_max_scalar",
			lo:         0x10FFFF,
			hi:         0x10FFFF,
			wantLen:    1,
			wantTarget: 0x10FFFF,
			wantSpans:  []RuneSpan{{Lo: 0x10FFFF, Hi: 0x10FFFF, Cumul: 0}},
			maxSeqLen:  4,
		},
		{
			name:       "surrogate_straddle_minimal_2",
			lo:         0xD7FF,
			hi:         0xE000,
			wantLen:    2,
			wantTarget: 0xD7FF,
			wantSpans: []RuneSpan{
				{Lo: 0xD7FF, Hi: 0xD7FF, Cumul: 0},
				{Lo: 0xE000, Hi: 0xE000, Cumul: 1},
			},
			maxSeqLen: 4,
		},
		{
			name:       "surrogate_straddle_4",
			lo:         0xD7FE,
			hi:         0xE001,
			wantLen:    4,
			wantTarget: 0xD7FE,
			wantSpans: []RuneSpan{
				{Lo: 0xD7FE, Hi: 0xD7FF, Cumul: 0},
				{Lo: 0xE000, Hi: 0xE001, Cumul: 2},
			},
			maxSeqLen: 3,
		},
		{
			name:       "full_unicode_scalar_domain",
			lo:         0x0000,
			hi:         0x10FFFF,
			wantLen:    utf8Count,
			wantTarget: 'a',
			wantSpans: []RuneSpan{
				{Lo: 0x0000, Hi: 0xD7FF, Cumul: 0},
				{Lo: 0xE000, Hi: 0x10FFFF, Cumul: 0xD800},
			},
			maxSeqLen: 2,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			alpha := RuneRangeAlphabet(tc.lo, tc.hi)
			assertRuneSpansOracle(t, tc.name, alpha, RuneModeTable, tc.wantSpans)
			if alpha.Len() != tc.wantLen {
				t.Fatalf("Len() = %d, want %d", alpha.Len(), tc.wantLen)
			}
			if alpha.Target() != tc.wantTarget {
				t.Fatalf("Target() = %U, want %U", alpha.Target(), tc.wantTarget)
			}
			if alpha.At(0) != tc.lo {
				t.Fatalf("At(0) = %U, want %U", alpha.At(0), tc.lo)
			}
			if alpha.At(tc.wantLen-1) != tc.hi {
				t.Fatalf("At(%d) = %U, want %U", tc.wantLen-1, alpha.At(tc.wantLen-1), tc.hi)
			}
			if alpha.Contains(surrogateLo) || alpha.Contains(surrogateHi) {
				t.Fatalf("RuneRangeAlphabet(%U, %U) accepted surrogate scalar", tc.lo, tc.hi)
			}
			checkedRuneAlphabetRank(t, alpha, tc.maxSeqLen, rng)
		})
	}

	// Exact rank mapping across surrogate split on 0xD7FE..0xE001 and 0x0000..0x10FFFF.
	straddle4 := RuneRangeAlphabet(0xD7FE, 0xE001)
	wantStraddle4 := []rune{0xD7FE, 0xD7FF, 0xE000, 0xE001}
	for i, wantR := range wantStraddle4 {
		if gotR := straddle4.At(uint64(i)); gotR != wantR {
			t.Fatalf("straddle4.At(%d) = %U, want %U", i, gotR, wantR)
		}
		if idx, ok := straddle4.IndexOf(wantR); !ok || idx != uint64(i) {
			t.Fatalf("straddle4.IndexOf(%U) = (%d, %v), want (%d, true)", wantR, idx, ok, i)
		}
	}
	full := RuneRangeAlphabet(0x0000, 0x10FFFF)
	if full.At(0xD7FF) != 0xD7FF || full.At(0xD800) != 0xE000 || full.At(utf8Count-1) != 0x10FFFF {
		t.Fatalf("full surrogate seam mapping mismatch: At(0xD7FF)=%U At(0xD800)=%U At(last)=%U",
			full.At(0xD7FF), full.At(0xD800), full.At(utf8Count-1))
	}

	// Interval intersection over surrogate-straddling RuneRangeAlphabet pairs.
	inter, ok := RuneRangeAlphabet(0xD7FD, 0xE002).Intersect(RuneRangeAlphabet(0xD7FF, 0xE001))
	if !ok || inter.Len() != 3 || inter.Target() != 0xD7FF {
		t.Fatalf("RuneRangeAlphabet.Intersect = (ok=%v, len=%d, target=%U), want (true, 3, U+D7FF)",
			ok, inter.Len(), inter.Target())
	}
	assertRuneSpansOracle(t, "runerange_intersect", inter, RuneModeTable, []RuneSpan{
		{Lo: 0xD7FF, Hi: 0xD7FF, Cumul: 0},
		{Lo: 0xE000, Hi: 0xE001, Cumul: 1},
	})
	checkedRuneAlphabetRank(t, inter, 3, rng)
}

func TestFloatBitsRankClampAndProjectionModels(t *testing.T) {
	allFlags := []FloatFlags{
		0, FloatSubnormal, FloatInf, FloatNaN,
		FloatSubnormal | FloatInf, FloatSubnormal | FloatNaN, FloatInf | FloatNaN,
		FloatSubnormal | FloatInf | FloatNaN,
	}

	// 1. Width-unified FloatBitsToRank and RankToFloatBits agreement with
	// Float32ToRank/RankToFloat32 and Float64ToRank/RankToFloat64, including
	// 32-bit dirty high-word masking and signaling/negative NaN canonicalization.
	for _, flags := range allFlags {
		maxR32, _ := FloatMaxRank(32, flags)
		negZ32, _ := FloatNegZeroRank(32, flags)
		posZ32, _ := FloatPosZeroRank(32, flags)
		for _, r := range []uint64{0, 1, negZ32 - 1, negZ32, posZ32, posZ32 + 1, maxR32 / 2, maxR32 - 1, maxR32} {
			bits32, okB := RankToFloatBits(32, r, flags)
			f32, okF := RankToFloat32(r, flags)
			if !okB || !okF || bits32 > math.MaxUint32 || bits32 != uint64(CanonicalFloat32Bits(f32)) {
				t.Fatalf("RankToFloatBits(32, %d, %d) = (0x%x, %v) vs RankToFloat32 (%v, %v)",
					r, flags, bits32, okB, f32, okF)
			}
			if back, ok := FloatBitsToRank(32, bits32, flags); !ok || back != r {
				t.Fatalf("FloatBitsToRank(32, 0x%x, %d) = (%d, %v), want (%d, true)", bits32, flags, back, ok, r)
			}
			// Dirty upper 32 bits must be masked cleanly when bits == 32.
			dirty := (uint64(0xdeadbeef) << 32) | bits32
			if back, ok := FloatBitsToRank(32, dirty, flags); !ok || back != r {
				t.Fatalf("FloatBitsToRank(32, dirty 0x%x, %d) = (%d, %v), want (%d, true)", dirty, flags, back, ok, r)
			}
		}
		for _, nan32 := range []uint64{0x7f800001, 0x7fffffff, 0xff800001, (uint64(9) << 32) | 0x7f800001} {
			r, ok := FloatBitsToRank(32, nan32, flags)
			wantOK := flags&FloatNaN != 0
			if ok != wantOK || (ok && r != maxR32) {
				t.Fatalf("FloatBitsToRank(32, 0x%x, %d) = (%d, %v), want (%d, %v)", nan32, flags, r, ok, maxR32, wantOK)
			}
		}

		maxR64, _ := FloatMaxRank(64, flags)
		negZ64, _ := FloatNegZeroRank(64, flags)
		posZ64, _ := FloatPosZeroRank(64, flags)
		for _, r := range []uint64{0, 1, negZ64 - 1, negZ64, posZ64, posZ64 + 1, maxR64 / 2, maxR64 - 1, maxR64} {
			bits64, okB := RankToFloatBits(64, r, flags)
			f64, okF := RankToFloat64(r, flags)
			if !okB || !okF || bits64 != CanonicalFloat64Bits(f64) {
				t.Fatalf("RankToFloatBits(64, %d, %d) = (0x%x, %v) vs RankToFloat64 (%v, %v)",
					r, flags, bits64, okB, f64, okF)
			}
			if back, ok := FloatBitsToRank(64, bits64, flags); !ok || back != r {
				t.Fatalf("FloatBitsToRank(64, 0x%x, %d) = (%d, %v), want (%d, true)", bits64, flags, back, ok, r)
			}
		}
		for _, nan64 := range []uint64{0x7ff0000000000001, 0x7fffffffffffffff, 0xfff0000000000001, 0xffffffffffffffff} {
			r, ok := FloatBitsToRank(64, nan64, flags)
			wantOK := flags&FloatNaN != 0
			if ok != wantOK || (ok && r != maxR64) {
				t.Fatalf("FloatBitsToRank(64, 0x%x, %d) = (%d, %v), want (%d, %v)", nan64, flags, r, ok, maxR64, wantOK)
			}
		}
	}

	// 2. Complete ClampFloatBitsToRank model across 32-bit and 64-bit widths:
	// in-domain clamping, dirty 32-bit high words, disallowed NaN -> shrink target,
	// allowed NaN clamped when maxRank < spaceMax vs preserved at spaceMax,
	// disallowed -Inf -> minRank, disallowed +Inf -> clamp(maxNonNaNRank, minRank, maxRank),
	// and disallowed +/-subnormals across intervals straddling zero, strictly positive,
	// strictly negative, and ending at -0.0.
	checkClampWidth := func(bits uint8) {
		t.Helper()
		l, _ := layoutFor(bits)
		var loMid, hiMid, loPos, hiPos, loNeg, hiNeg, loToNegZ, hiToNegZ uint64
		var rTwo uint64
		if bits == 32 {
			loMid, hiMid, _ = Float32RangeBounds(-10, 10, 0)
			loPos, hiPos, _ = Float32RangeBounds(2, 5, 0)
			loNeg, hiNeg, _ = Float32RangeBounds(-5, -2, 0)
			loToNegZ, hiToNegZ, _ = Float32RangeBounds(-5, float32(math.Copysign(0, -1)), 0)
			rTwo, _ = Float32ToRank(2.0, 0)
		} else {
			loMid, hiMid, _ = Float64RangeBounds(-10, 10, 0)
			loPos, hiPos, _ = Float64RangeBounds(2, 5, 0)
			loNeg, hiNeg, _ = Float64RangeBounds(-5, -2, 0)
			loToNegZ, hiToNegZ, _ = Float64RangeBounds(-5, math.Copysign(0, -1), 0)
			rTwo, _ = Float64ToRank(2.0, 0)
		}
		negZ, _ := FloatNegZeroRank(bits, 0)
		posZ, _ := FloatPosZeroRank(bits, 0)
		twoBits, _ := RankToFloatBits(bits, rTwo, 0)
		belowLoBits, _ := RankToFloatBits(bits, loMid-5, 0)
		aboveHiBits, _ := RankToFloatBits(bits, hiMid+5, 0)

		minNaN := l.posInfBits + 1
		negNaN := l.signBit | (l.posInfBits + 1)
		posInf := l.posInfBits
		negInf := l.signBit | l.posInfBits
		posSubMin := uint64(1)
		posSubMax := l.minNormal - 1
		negSubMin := l.signBit | 1
		negSubMax := l.signBit | (l.minNormal - 1)

		maxNaNSpace, _ := FloatMaxRank(bits, FloatNaN)
		maxNonNaN := maxNaNSpace - 1

		cases := []struct {
			name    string
			rawBits uint64
			minR    uint64
			maxR    uint64
			flags   FloatFlags
			want    uint64
		}{
			{"in_domain_interior", twoBits, loMid, hiMid, 0, rTwo},
			{"in_domain_singleton", twoBits, loPos, loPos, 0, loPos},
			{"in_domain_below_min", belowLoBits, loMid, hiMid, 0, loMid},
			{"in_domain_above_max", aboveHiBits, loMid, hiMid, 0, hiMid},
			{"disallowed_pos_snan_mid", minNaN, loMid, hiMid, 0, posZ},
			{"disallowed_neg_snan_mid", negNaN, loMid, hiMid, 0, posZ},
			{"disallowed_nan_pos_range", l.canonNaN, loPos, hiPos, 0, loPos},
			{"disallowed_nan_neg_range", l.canonNaN, loNeg, hiNeg, 0, hiNeg},
			{"allowed_nan_full_space", minNaN, 0, maxNaNSpace, FloatNaN, maxNaNSpace},
			{"allowed_nan_clamped_below_nan", minNaN, 0, maxNonNaN, FloatNaN, maxNonNaN},
			{"disallowed_neg_inf_mid", negInf, loMid, hiMid, 0, loMid},
			{"disallowed_pos_inf_mid", posInf, loMid, hiMid, 0, hiMid},
			{"disallowed_pos_inf_under_nan_flag", posInf, 0, maxNaNSpace, FloatNaN, maxNonNaN},
			{"disallowed_pos_inf_nan_singleton", posInf, maxNaNSpace, maxNaNSpace, FloatNaN, maxNaNSpace},
			{"disallowed_neg_sub_min_mid", negSubMin, loMid, hiMid, 0, negZ},
			{"disallowed_neg_sub_max_mid", negSubMax, loMid, hiMid, 0, negZ},
			{"disallowed_neg_sub_pos_range", negSubMin, loPos, hiPos, 0, loPos},
			{"disallowed_neg_sub_neg_range", negSubMin, loNeg, hiNeg, 0, hiNeg},
			{"disallowed_pos_sub_min_mid", posSubMin, loMid, hiMid, 0, posZ},
			{"disallowed_pos_sub_max_mid", posSubMax, loMid, hiMid, 0, posZ},
			{"disallowed_pos_sub_pos_range", posSubMin, loPos, hiPos, 0, loPos},
			{"disallowed_pos_sub_to_neg_zero", posSubMin, loToNegZ, hiToNegZ, 0, negZ},
		}
		for _, tc := range cases {
			got, ok := ClampFloatBitsToRank(bits, tc.rawBits, tc.minR, tc.maxR, tc.flags)
			if !ok || got != tc.want {
				t.Fatalf("bits=%d %s: ClampFloatBitsToRank(0x%x, [%d,%d], %d) = (%d, %v), want (%d, true)",
					bits, tc.name, tc.rawBits, tc.minR, tc.maxR, tc.flags, got, ok, tc.want)
			}
			if bits == 32 {
				dirty := (uint64(0xfeedface) << 32) | tc.rawBits
				if gotDirty, okDirty := ClampFloatBitsToRank(32, dirty, tc.minR, tc.maxR, tc.flags); !okDirty || gotDirty != tc.want {
					t.Fatalf("bits=32 dirty %s: ClampFloatBitsToRank(0x%x) = (%d, %v), want (%d, true)",
						tc.name, dirty, gotDirty, okDirty, tc.want)
				}
			}
		}
	}
	checkClampWidth(32)
	checkClampWidth(64)

	// 3. Constructive ByteAlphabet.ProjectBytes and RuneAlphabet.ProjectString models.
	bfBytes := ByteRangeAlphabet('b', 'f')
	customBytes := CustomByteAlphabet([]byte("zyx"))
	byteCases := []struct {
		name   string
		alpha  ByteAlphabet
		src    []byte
		minLen int
		maxLen int
		want   []byte
	}{
		{"empty_zero_bounds", bfBytes, nil, 0, 0, []byte{}},
		{"truncate_to_zero", bfBytes, []byte("def"), 0, 0, []byte{}},
		{"pad_from_nil", bfBytes, nil, 3, 5, []byte("bbb")},
		{"pad_and_filter_range", bfBytes, []byte{'f', 'z', '!'}, 5, 6, []byte("fbbbb")},
		{"truncate_and_filter_custom", customBytes, []byte("y!x?z"), 1, 4, []byte("yzxz")},
		{"exact_in_domain", bfBytes, []byte("fed"), 2, 4, []byte("fed")},
		{"negative_min_clamped", bfBytes, []byte("bc"), -3, 4, []byte("bc")},
		{"negative_both_clamped", bfBytes, []byte("bc"), -3, -1, []byte{}},
		{"inverted_max_clamped_to_min", bfBytes, []byte("fedcba"), 4, 2, []byte("fedc")},
		{"zero_alphabet_passthrough_and_zero_pad", ByteAlphabet{}, []byte{0x42, 0xff}, 4, 6, []byte{0x42, 0xff, 0x00, 0x00}},
	}
	for _, tc := range byteCases {
		srcCopy := slices.Clone(tc.src)
		got := tc.alpha.ProjectBytes(srcCopy, tc.minLen, tc.maxLen)
		if got == nil {
			t.Fatalf("%s: ProjectBytes returned nil slice", tc.name)
		}
		if !bytes.Equal(got, tc.want) {
			t.Fatalf("%s: ProjectBytes(%q, %d, %d) = %q, want %q",
				tc.name, tc.src, tc.minLen, tc.maxLen, got, tc.want)
		}
		if len(srcCopy) > 0 && len(got) > 0 {
			srcCopy[0] ^= 0xff
			if !bytes.Equal(got, tc.want) {
				t.Fatalf("%s: ProjectBytes aliased caller slice", tc.name)
			}
		}
	}

	bfRunes := CustomRuneAlphabet("bcdef")
	asciiRunes := ASCIIAlphabet()
	utf8Runes := UTF8Alphabet()
	strCases := []struct {
		name   string
		alpha  RuneAlphabet
		src    string
		minLen int
		maxLen int
		want   string
	}{
		{"empty_zero_bounds", bfRunes, "", 0, 0, ""},
		{"truncate_to_zero", bfRunes, "def", 0, 0, ""},
		{"pad_from_empty", bfRunes, "", 3, 5, "bbb"},
		{"filter_non_ascii_and_bad_byte_and_pad", asciiRunes, "Zλ\xff", 5, 6, "Zaaaa"},
		{"filter_valid_fffd_and_invalid_byte_non_utf8_alpha", bfRunes, "c\uFFFD\xff", 3, 4, "cbb"},
		{"preserve_valid_fffd_replace_invalid_byte", utf8Runes, "x\uFFFD\xff", 3, 3, "x\uFFFDa"},
		{"multibyte_rune_count_truncate", utf8Runes, "λ🔥Ω", 1, 2, "λ🔥"},
		{"overlong_and_surrogate_utf8_bytes", utf8Runes, "\xc0\xaf\xed\xa0\x80", 1, 8, "aaaaa"},
		{"negative_min_clamped", bfRunes, "cd", -4, 4, "cd"},
		{"negative_both_clamped", bfRunes, "cd", -4, -2, ""},
		{"inverted_max_clamped_to_min", bfRunes, "fedcba", 4, 2, "fedc"},
		{"zero_alphabet_passthrough_and_a_pad", RuneAlphabet{}, "Zλ\xff", 4, 6, "Zλaa"},
	}
	for _, tc := range strCases {
		got := tc.alpha.ProjectString(tc.src, tc.minLen, tc.maxLen)
		if got != tc.want {
			t.Fatalf("%s: ProjectString(%q, %d, %d) = %q, want %q",
				tc.name, tc.src, tc.minLen, tc.maxLen, got, tc.want)
		}
	}
}
