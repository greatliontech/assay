package ir

import (
	"math"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unicode"
)

// Deterministic API contracts, extreme/32-bit bounds, defensive cloning,
// panic preconditions, linear scaling, and internal helper totality.

func TestCardinalityExactBoundsAndOverflow(t *testing.T) {
	// BoolCard
	if c, ok := BoolCard(0); !ok || c != 1 {
		t.Fatalf("BoolCard(0)=(%d,%v)", c, ok)
	}
	if c, ok := BoolCard(1); !ok || c != 1 {
		t.Fatalf("BoolCard(1)=(%d,%v)", c, ok)
	}
	if c, ok := BoolCard(0.5); !ok || c != 2 {
		t.Fatalf("BoolCard(0.5)=(%d,%v)", c, ok)
	}
	if c, ok := BoolCard(math.NaN()); !ok || c != 0 {
		t.Fatalf("BoolCard(NaN)=(%d,%v)", c, ok)
	}
	if c, ok := BoolCard(-0.1); !ok || c != 0 {
		t.Fatalf("BoolCard(-0.1)=(%d,%v)", c, ok)
	}
	if c, ok := BoolCard(1.1); !ok || c != 0 {
		t.Fatalf("BoolCard(1.1)=(%d,%v)", c, ok)
	}

	// IntCard
	if c, ok := IntCard(5, 3); !ok || c != 0 {
		t.Fatalf("IntCard(5,3)=(%d,%v)", c, ok)
	}
	if c, ok := IntCard(-5, -5); !ok || c != 1 {
		t.Fatalf("IntCard(-5,-5)=(%d,%v)", c, ok)
	}
	if c, ok := IntCard(math.MinInt64, math.MaxInt64); ok || c != 0 {
		t.Fatalf("IntCard(MinInt64,MaxInt64)=(%d,%v), want overflow", c, ok)
	}
	if c, ok := IntCard(math.MinInt64+1, math.MaxInt64); !ok || c != math.MaxUint64 {
		t.Fatalf("IntCard(MinInt64+1,MaxInt64)=(%d,%v), want MaxUint64", c, ok)
	}

	// UintCard
	if c, ok := UintCard(5, 3); !ok || c != 0 {
		t.Fatalf("UintCard(5,3)=(%d,%v)", c, ok)
	}
	if c, ok := UintCard(42, 42); !ok || c != 1 {
		t.Fatalf("UintCard(42,42)=(%d,%v), want (1,true)", c, ok)
	}
	if c, ok := UintCard(0, math.MaxUint64); ok || c != 0 {
		t.Fatalf("UintCard(0,MaxUint64)=(%d,%v), want overflow", c, ok)
	}
	if c, ok := UintCard(1, math.MaxUint64); !ok || c != math.MaxUint64 {
		t.Fatalf("UintCard(1,MaxUint64)=(%d,%v), want MaxUint64", c, ok)
	}

	// ChoiceCard deterministic positive-arm count.
	if c, ok := ChoiceCard([]uint32{0, 2, 0, 5, 1}); !ok || c != 3 {
		t.Fatalf("ChoiceCard=(%d,%v), want 3", c, ok)
	}

	// PowCard & SeqCard exact boundaries (including O(1) termination on huge lengths).
	if c, ok := PowCard(2, -1); !ok || c != 0 {
		t.Fatalf("PowCard(2,-1)=(%d,%v)", c, ok)
	}
	if c, ok := PowCard(0, 0); !ok || c != 1 {
		t.Fatalf("PowCard(0,0)=(%d,%v)", c, ok)
	}
	if c, ok := PowCard(0, 3); !ok || c != 0 {
		t.Fatalf("PowCard(0,3)=(%d,%v)", c, ok)
	}
	if c, ok := PowCard(1, 100000); !ok || c != 1 {
		t.Fatalf("PowCard(1,100000)=(%d,%v)", c, ok)
	}
	if c, ok := PowCard(2, 63); !ok || c != uint64(1)<<63 {
		t.Fatalf("PowCard(2,63)=(%d,%v), want 1<<63", c, ok)
	}
	if _, ok := PowCard(2, 64); ok {
		t.Fatalf("PowCard(2,64) should overflow")
	}
	if _, ok := PowCard(1<<32, 2); ok {
		t.Fatalf("PowCard(2^32,2) should overflow (base*base)")
	}
	if _, ok := PowCard(1<<22, 3); ok {
		t.Fatalf("PowCard(2^22,3) should overflow (res*base)")
	}
	if c, ok := SeqCard(0, 0, 5); !ok || c != 1 {
		t.Fatalf("SeqCard(0,0,5)=(%d,%v)", c, ok)
	}
	if c, ok := SeqCard(0, 1, 5); !ok || c != 0 {
		t.Fatalf("SeqCard(0,1,5)=(%d,%v)", c, ok)
	}
	if c, ok := SeqCard(2, -1, 2); !ok || c != 0 {
		t.Fatalf("SeqCard invalid minLen=(%d,%v)", c, ok)
	}
	if c, ok := SeqCard(2, 5, 2); !ok || c != 0 {
		t.Fatalf("SeqCard inverted bounds=(%d,%v)", c, ok)
	}
	if c, ok := SeqCard(1, 0, 100); !ok || c != 101 {
		t.Fatalf("SeqCard(1,0,100)=(%d,%v)", c, ok)
	}
	if c, ok := SeqCard(1, 3, 5); !ok || c != 3 {
		t.Fatalf("SeqCard(1,3,5)=(%d,%v), want (3,true)", c, ok)
	}
	if c, ok := SeqCard(2, 0, 63); !ok || c != math.MaxUint64 {
		t.Fatalf("SeqCard(2,0,63)=(%d,%v), want MaxUint64", c, ok)
	}
	if _, ok := SeqCard(2, 0, 64); ok {
		t.Fatalf("SeqCard(2,0,64) should overflow")
	}
	if _, ok := SeqCard(2, 0, 1<<30); ok {
		t.Fatalf("SeqCard(2,0,1<<30) should overflow immediately")
	}
	// Overflow during accumulation (pow fits, sum overflows): alpha=math.MaxUint64/2+2, len 0..1 -> 1 + alpha fits, len 0..2 overflows pow.
	// Try alpha = (1<<63), min=1, max=1 fits, whereas alpha=256, min=8 -> PowCard overflows immediately.
	if _, ok := FullByteAlphabet().Card(8, 8); ok {
		t.Fatalf("Bytes(8,8) full alphabet should overflow uint64")
	}
	if c, ok := FullByteAlphabet().Card(0, 7); !ok || c != 0x0101010101010101 {
		t.Fatalf("Bytes(0,7) card = (0x%x,%v)", c, ok)
	}
	// Sum carry overflow: alpha = math.MaxUint64, min=0, max=1 -> 1 + MaxUint64 overflows uint64!
	if _, ok := SeqCard(math.MaxUint64, 0, 1); ok {
		t.Fatalf("SeqCard(MaxUint64, 0, 1) should overflow on sum carry")
	}
	// Next-power overflow in loop: alpha = 1<<33, min=0, max=2 -> 1 + 2^33 fits, (2^33)^2 = 2^66 overflows!
	if _, ok := SeqCard(1<<33, 0, 2); ok {
		t.Fatalf("SeqCard(1<<33, 0, 2) should overflow on next power")
	}
	// UTF8 String(0,3) fits, String(0,4) overflows.
	if c, ok := UTF8Alphabet().Card(0, 3); !ok || c == 0 {
		t.Fatalf("UTF8 Card(0,3) should fit: (%d,%v)", c, ok)
	}
	if _, ok := UTF8Alphabet().Card(0, 4); ok {
		t.Fatalf("UTF8 Card(0,4) should overflow")
	}
}

func TestPanicPreconditionsAndDefensiveCloning(t *testing.T) {
	mustPanic := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Fatalf("%s: expected panic, got none", name)
			}
		}()
		fn()
	}

	mustPanic("PushSpanEvent_root", func() { _ = PushSpanEvent(SpanRoot, "") })
	mustPanic("PushSpanEvent_span9", func() { _ = PushSpanEvent(SpanKind(9), "") })
	mustPanic("PushSpanEvent_invalid_utf8", func() { _ = PushSpanEvent(SpanDraw, "\xff") })
	mustPanic("RunesEvent_invalid_utf8", func() { _ = RunesEvent("\xff") })
	mustPanic("ByteRange_inverted", func() { _ = ByteRangeAlphabet(10, 5) })
	mustPanic("CustomByteAlphabet_empty", func() { _ = CustomByteAlphabet(nil) })
	mustPanic("CustomRuneAlphabet_empty", func() { _ = CustomRuneAlphabet("") })
	mustPanic("CustomRuneAlphabet_invalid_utf8", func() { _ = CustomRuneAlphabet("\xff") })
	mustPanic("EncodeToken_non_wire_span", func() {
		_ = EncodeToken(Token{Events: []Event{{Kind: EvPushSpan, SpanKind: SpanRoot}}})
	})
	mustPanic("EncodeToken_non_wire_span9", func() {
		_ = EncodeToken(Token{Events: []Event{{Kind: EvPushSpan, SpanKind: SpanKind(9)}}})
	})
	mustPanic("EncodeToken_invalid_tag_utf8", func() {
		_ = EncodeToken(Token{Events: []Event{{Kind: EvPushSpan, SpanKind: SpanDraw, Tag: "\xff"}}})
	})
	mustPanic("EncodeToken_invalid_test_name_utf8", func() {
		_ = EncodeToken(Token{Target: TargetID{TestName: "\xff"}})
	})
	mustPanic("EncodeToken_invalid_runes_utf8", func() {
		_ = EncodeToken(Token{Events: []Event{{Kind: EvRunes, StrVal: "\xff"}}})
	})
	mustPanic("EncodeToken_unknown_event", func() {
		_ = EncodeToken(Token{Events: []Event{{Kind: EventKind(99)}}})
	})

	// Defensive cloning checks.
	srcBytes := []byte{1, 2, 3}
	ev := BytesEvent(srcBytes)
	srcBytes[0] = 99
	if ev.BytesVal[0] != 1 {
		t.Fatalf("BytesEvent aliased caller slice")
	}
	cloned := CloneEvents([]Event{ev})
	if !EqualEvents(cloned, []Event{ev}) {
		t.Fatalf("CloneEvents content mismatch")
	}
	cloned[0].BytesVal[1] = 88
	if ev.BytesVal[1] != 2 {
		t.Fatalf("CloneEvents aliased BytesVal")
	}
	if CloneEvents(nil) != nil {
		t.Fatalf("CloneEvents(nil) != nil")
	}
	alphaSrc := []byte{'a', 'b'}
	ba := CustomByteAlphabet(alphaSrc)
	alphaSrc[0] = 'z'
	if ba.Target() != 'a' {
		t.Fatalf("CustomByteAlphabet aliased caller slice")
	}
	ra := UTF8Alphabet()
	spans := ra.Spans()
	spans[0].Lo = 999
	if ra.Spans()[0].Lo != 0 {
		t.Fatalf("RuneAlphabet.Spans aliased internal slice")
	}
	if CustomRuneAlphabet("a").Spans() != nil {
		t.Fatalf("CustomRuneAlphabet.Spans != nil")
	}

	// Post-call caller-slice mutation checks on TryFromRuneTables across both
	// the interval path (all non-empty Stride == 1) and the bitset path
	// (non-empty Stride > 1).
	rtInterval := &unicode.RangeTable{
		R16: []unicode.Range16{{Lo: 'a', Hi: 'c', Stride: 1}},
		R32: []unicode.Range32{{Lo: 0x10000, Hi: 0x10002, Stride: 1}},
	}
	tablesInterval := []*unicode.RangeTable{rtInterval}
	alphaInterval, errMsg := TryFromRuneTables(tablesInterval...)
	if errMsg != "" {
		t.Fatalf("TryFromRuneTables(interval) failed: %q", errMsg)
	}
	wantIntervalSpans := alphaInterval.Spans()
	wantIntervalLen := alphaInterval.Len()
	wantIntervalTarget := alphaInterval.Target()
	rtInterval.R16[0] = unicode.Range16{Lo: 'x', Hi: 'z', Stride: 0}
	rtInterval.R32[0] = unicode.Range32{Lo: 0x20000, Hi: 0x20005, Stride: 0}
	tablesInterval[0] = nil
	if alphaInterval.Len() != wantIntervalLen || alphaInterval.Target() != wantIntervalTarget ||
		!slices.Equal(alphaInterval.Spans(), wantIntervalSpans) ||
		!alphaInterval.Contains('a') || !alphaInterval.Contains('c') ||
		!alphaInterval.Contains(0x10000) || !alphaInterval.Contains(0x10002) ||
		alphaInterval.Contains('x') || alphaInterval.Contains(0x20000) ||
		alphaInterval.At(0) != 'a' || alphaInterval.At(wantIntervalLen-1) != 0x10002 {
		t.Fatalf("TryFromRuneTables(interval) aliased caller tables or range slices")
	}

	rtBitset := &unicode.RangeTable{
		R16: []unicode.Range16{{Lo: 'a', Hi: 'e', Stride: 2}},
		R32: []unicode.Range32{
			{Lo: 0x10000, Hi: 0x10004, Stride: 2},
			{Lo: 0x10100, Hi: 0x10100, Stride: 1},
		},
	}
	tablesBitset := []*unicode.RangeTable{rtBitset}
	alphaBitset, errMsg := TryFromRuneTables(tablesBitset...)
	if errMsg != "" {
		t.Fatalf("TryFromRuneTables(bitset) failed: %q", errMsg)
	}
	wantBitsetSpans := alphaBitset.Spans()
	wantBitsetLen := alphaBitset.Len()
	wantBitsetTarget := alphaBitset.Target()
	rtBitset.R16[0] = unicode.Range16{Lo: 'x', Hi: 'z', Stride: 0}
	rtBitset.R32[0] = unicode.Range32{Lo: 0x20000, Hi: 0x20005, Stride: 0}
	tablesBitset[0] = nil
	if alphaBitset.Len() != wantBitsetLen || alphaBitset.Target() != wantBitsetTarget ||
		!slices.Equal(alphaBitset.Spans(), wantBitsetSpans) ||
		!alphaBitset.Contains('a') || alphaBitset.Contains('b') || !alphaBitset.Contains('c') ||
		!alphaBitset.Contains(0x10000) || alphaBitset.Contains(0x10001) || !alphaBitset.Contains(0x10002) ||
		alphaBitset.Contains('x') || alphaBitset.Contains(0x20000) ||
		alphaBitset.At(0) != 'a' || alphaBitset.At(wantBitsetLen-1) != 0x10100 {
		t.Fatalf("TryFromRuneTables(bitset) aliased caller tables or range slices")
	}
}

func TestHelpersAndIdentityContracts(t *testing.T) {
	// Exact SpanKind numeric values, IsWire boundaries, and String projections (including unknown fallbacks).
	wantSpanStrings := map[SpanKind]string{
		SpanRoot:       "SpanRoot",
		SpanDraw:       "SpanDraw",
		SpanBranch:     "SpanBranch",
		SpanCollection: "SpanCollection",
		SpanElement:    "SpanElement",
		SpanAction:     "SpanAction",
		SpanSubslice:   "SpanSubslice",
		SpanRecursive:  "SpanRecursive",
		SpanPermSlice:  "SpanPermSlice",
		SpanKind(9):    "SpanKind(9)",
	}
	for k, want := range wantSpanStrings {
		if got := k.String(); got != want {
			t.Fatalf("SpanKind(%d).String() = %q, want %q", k, got, want)
		}
	}
	if SpanRoot != 0 || SpanDraw != 1 || SpanBranch != 2 || SpanCollection != 3 ||
		SpanElement != 4 || SpanAction != 5 || SpanSubslice != 6 || SpanRecursive != 7 || SpanPermSlice != 8 {
		t.Fatalf("unexpected SpanKind wire IDs")
	}
	if SpanRoot.IsWire() {
		t.Fatalf("SpanRoot.IsWire() = true, want false")
	}
	for k := SpanDraw; k <= SpanPermSlice; k++ {
		if !k.IsWire() {
			t.Fatalf("SpanKind(%d).IsWire() = false, want true", k)
		}
	}
	for _, outOfBounds := range []SpanKind{SpanKind(9), SpanKind(15), SpanKind(255)} {
		if outOfBounds.IsWire() {
			t.Fatalf("SpanKind(%d).IsWire() = true, want false", outOfBounds)
		}
	}
	wantEventStrings := map[EventKind]string{
		EventKind(0):  "EventKind(0)",
		EvPushSpan:    "PushSpan",
		EvPopSpan:     "PopSpan",
		EvBool:        "Bool",
		EvInt:         "Int",
		EvUint:        "Uint",
		EvFloat32:     "Float32",
		EvFloat64:     "Float64",
		EvChoice:      "Choice",
		EvBytes:       "Bytes",
		EvRunes:       "Runes",
		EventKind(11): "EventKind(11)",
	}
	for k, want := range wantEventStrings {
		if got := k.String(); got != want {
			t.Fatalf("EventKind(%d).String() = %q, want %q", k, got, want)
		}
	}

	// DefaultSeed and ChoiceDigest determinism and separation.
	s1 := DefaultSeed("TestA", "pkg.Prop", "pkg.TestA")
	s2 := DefaultSeed("TestA", "pkg.Prop", "pkg.TestA")
	s3 := DefaultSeed("TestA\x00", "pkg.Prop", "pkg.TestA")
	if s1 != s2 || s1 == s3 {
		t.Fatalf("DefaultSeed determinism/separation failed: %x %x %x", s1, s2, s3)
	}
	d1 := ChoiceDigest(EvBytes, []byte("abc"))
	d2 := ChoiceDigest(EvRunes, []byte("abc"))
	if d1 == d2 {
		t.Fatalf("ChoiceDigest failed domain separation between Bytes and Runes")
	}

	// EqualEvents difference matrix covering length and every single Event field.
	if EqualEvents([]Event{BoolEvent(true)}, []Event{BoolEvent(true), BoolEvent(false)}) {
		t.Fatalf("EqualEvents length mismatch returned true")
	}
	eqDiffPairs := [][2]Event{
		{BoolEvent(false), IntEvent(0)},                                // Kind
		{PushSpanEvent(SpanDraw, "x"), PushSpanEvent(SpanBranch, "x")}, // SpanKind
		{PushSpanEvent(SpanDraw, "x"), PushSpanEvent(SpanDraw, "y")},   // Tag
		{BoolEvent(false), BoolEvent(true)},                            // BoolVal
		{IntEvent(1), IntEvent(2)},                                     // IntVal
		{UintEvent(1), UintEvent(2)},                                   // UintVal
		{RunesEvent("a"), RunesEvent("b")},                             // StrVal
		{BytesEvent([]byte{1}), BytesEvent([]byte{2})},                 // BytesVal
	}
	for i, pair := range eqDiffPairs {
		if EqualEvents([]Event{pair[0]}, []Event{pair[1]}) {
			t.Fatalf("EqualEvents diff pair %d unexpectedly returned true: %+v vs %+v", i, pair[0], pair[1])
		}
	}

	// BuildSpanTree rejects unbalanced PopSpan both with and without prior pushes,
	// and closes inner spans cleanly when an outer prefix span remains open.
	if _, ok := BuildSpanTree([]Event{PopSpanEvent()}); ok {
		t.Fatalf("BuildSpanTree accepted unbalanced PopSpan (no push)")
	}
	if _, ok := BuildSpanTree([]Event{PushSpanEvent(SpanDraw, "x"), PopSpanEvent(), PopSpanEvent()}); ok {
		t.Fatalf("BuildSpanTree accepted unbalanced PopSpan (after push)")
	}
	prefixEvents := []Event{PushSpanEvent(SpanDraw, "outer"), PushSpanEvent(SpanBranch, "0"), PopSpanEvent()}
	prefixNodes, ok := BuildSpanTree(prefixEvents)
	if !ok {
		t.Fatalf("BuildSpanTree rejected valid prefix stream")
	}
	assertSpanTreeOracle(t, 0, prefixEvents, prefixNodes, true)

	// Invalid float width/range edge cases for internal totalizing helpers.
	if _, ok := FloatMaxRank(16, 0); ok {
		t.Fatalf("FloatMaxRank(16) should fail")
	}
	if _, ok := FloatPosZeroRank(16, 0); ok {
		t.Fatalf("FloatPosZeroRank(16) should fail")
	}
	if _, ok := FloatNegZeroRank(16, 0); ok {
		t.Fatalf("FloatNegZeroRank(16) should fail")
	}
	if _, ok := FloatShrinkTargetRank(16, 0, 0, 1); ok {
		t.Fatalf("FloatShrinkTargetRank(16) should fail")
	}
	if _, ok := FloatShrinkTargetRank(64, 0, 5, 2); ok {
		t.Fatalf("FloatShrinkTargetRank inverted range should fail")
	}
	max32, _ := FloatMaxRank(32, 0)
	max64, _ := FloatMaxRank(64, 0)
	if _, ok := FloatShrinkTargetRank(32, 0, 0, max32+1); ok {
		t.Fatalf("FloatShrinkTargetRank(32) accepted maxRank > spaceMax")
	}
	if _, ok := FloatShrinkTargetRank(32, 0, max32+1, max32+5); ok {
		t.Fatalf("FloatShrinkTargetRank(32) accepted minRank,maxRank > spaceMax")
	}
	if _, ok := FloatShrinkTargetRank(64, 0, 0, max64+1); ok {
		t.Fatalf("FloatShrinkTargetRank(64) accepted maxRank > spaceMax")
	}
	if tgt, ok := FloatShrinkTargetRank(32, 0, max32, max32); !ok || tgt != max32 {
		t.Fatalf("FloatShrinkTargetRank(32, max32, max32) = (%d,%v)", tgt, ok)
	}

	// Exhaustive negative + positive rejection matrix for ValidateFloat{32,64}WireBits.
	posZ32, _ := FloatPosZeroRank(32, 0)
	oneR32, _ := Float32ToRank(1.0, 0)
	if _, _, ok := ValidateFloat32WireBits(0x7f800001, FloatNaN, 0, max32); ok {
		t.Fatalf("ValidateFloat32WireBits accepted non-canonical NaN")
	}
	if _, _, ok := ValidateFloat32WireBits(CanonicalNaN32Bits, 0, 0, max32); ok {
		t.Fatalf("ValidateFloat32WireBits accepted canonical NaN without FloatNaN")
	}
	if _, _, ok := ValidateFloat32WireBits(f32PosInfBits, 0, 0, max32); ok {
		t.Fatalf("ValidateFloat32WireBits accepted +Inf without FloatInf")
	}
	if _, _, ok := ValidateFloat32WireBits(1, 0, 0, max32); ok {
		t.Fatalf("ValidateFloat32WireBits accepted subnormal without FloatSubnormal")
	}
	if _, _, ok := ValidateFloat32WireBits(0, 0, 20, 10); ok {
		t.Fatalf("ValidateFloat32WireBits accepted inverted minRank > maxRank")
	}
	// -0.0 has rank posZ32-1, strictly < posZ32 (tests r < minRank!).
	if _, _, ok := ValidateFloat32WireBits(f32SignBit, 0, posZ32, oneR32); ok {
		t.Fatalf("ValidateFloat32WireBits accepted -0.0 below [rank(+0.0), rank(1.0)]")
	}
	// +2.0 has rank > oneR32 (tests r > maxRank!).
	if _, _, ok := ValidateFloat32WireBits(math.Float32bits(2.0), 0, posZ32, oneR32); ok {
		t.Fatalf("ValidateFloat32WireBits accepted 2.0 above [rank(+0.0), rank(1.0)]")
	}
	if v, r, ok := ValidateFloat32WireBits(0, 0, posZ32, oneR32); !ok || math.Float32bits(v) != 0 || r != posZ32 {
		t.Fatalf("ValidateFloat32WireBits rejected valid +0.0: (%v,%d,%v)", v, r, ok)
	}

	posZ64, _ := FloatPosZeroRank(64, 0)
	oneR64, _ := Float64ToRank(1.0, 0)
	if _, _, ok := ValidateFloat64WireBits(0xfff0000000000001, FloatNaN, 0, max64); ok {
		t.Fatalf("ValidateFloat64WireBits accepted non-canonical NaN")
	}
	if _, _, ok := ValidateFloat64WireBits(CanonicalNaN64Bits, 0, 0, max64); ok {
		t.Fatalf("ValidateFloat64WireBits accepted canonical NaN without FloatNaN")
	}
	if _, _, ok := ValidateFloat64WireBits(f64PosInfBits, 0, 0, max64); ok {
		t.Fatalf("ValidateFloat64WireBits accepted +Inf without FloatInf")
	}
	if _, _, ok := ValidateFloat64WireBits(1, 0, 0, max64); ok {
		t.Fatalf("ValidateFloat64WireBits accepted subnormal without FloatSubnormal")
	}
	if _, _, ok := ValidateFloat64WireBits(0, 0, 20, 10); ok {
		t.Fatalf("ValidateFloat64WireBits accepted inverted minRank > maxRank")
	}
	if _, _, ok := ValidateFloat64WireBits(f64SignBit, 0, posZ64, oneR64); ok {
		t.Fatalf("ValidateFloat64WireBits accepted -0.0 below [rank(+0.0), rank(1.0)]")
	}
	if _, _, ok := ValidateFloat64WireBits(math.Float64bits(2.0), 0, posZ64, oneR64); ok {
		t.Fatalf("ValidateFloat64WireBits accepted 2.0 above [rank(+0.0), rank(1.0)]")
	}
	if v, r, ok := ValidateFloat64WireBits(0, 0, posZ64, oneR64); !ok || math.Float64bits(v) != 0 || r != posZ64 {
		t.Fatalf("ValidateFloat64WireBits rejected valid +0.0: (%v,%d,%v)", v, r, ok)
	}

	if got := FloatBoundaryRanks(16, 0, 0, 10); got != nil {
		t.Fatalf("FloatBoundaryRanks(16) = %v, want nil", got)
	}
	if got := FloatBoundaryRanks(32, 0, 10, 5); got != nil {
		t.Fatalf("FloatBoundaryRanks inverted = %v, want nil", got)
	}
	if got := FloatBoundaryRanks(32, 0, max32+1, max32+5); got != nil {
		t.Fatalf("FloatBoundaryRanks above spaceMax = %v, want nil", got)
	}
	// Clamping maxRank > spaceMax down to spaceMax when minRank <= spaceMax.
	if got := FloatBoundaryRanks(32, 0, max32, max32+5); len(got) != 1 || got[0] != max32 {
		t.Fatalf("FloatBoundaryRanks clamped maxRank = %v", got)
	}

	// Zero-value & invalid alphabet rank helpers.
	var zeroBA ByteAlphabet
	if _, ok := zeroBA.EncodeBytesRank([]byte{0}); ok {
		t.Fatalf("zero ByteAlphabet EncodeBytesRank should fail")
	}
	if _, ok := zeroBA.DecodeBytesRank(1, 0); ok {
		t.Fatalf("zero ByteAlphabet DecodeBytesRank should fail")
	}
	if _, ok := ByteRangeAlphabet('a', 'b').EncodeBytesRank([]byte{'z'}); ok {
		t.Fatalf("illegal byte EncodeBytesRank should fail")
	}
	if _, ok := FullByteAlphabet().EncodeBytesRank(make([]byte, 9)); ok {
		t.Fatalf("overflow EncodeBytesRank should fail")
	}
	if _, ok := ByteRangeAlphabet('a', 'b').IndexOf('z'); ok {
		t.Fatalf("illegal byte IndexOf should fail")
	}
	var zeroRA RuneAlphabet
	if _, ok := zeroRA.EncodeRunesRank("a"); ok {
		t.Fatalf("zero RuneAlphabet EncodeRunesRank should fail")
	}
	if _, ok := zeroRA.DecodeRunesRank(1, 0); ok {
		t.Fatalf("zero RuneAlphabet DecodeRunesRank should fail")
	}
	if _, ok := ASCIIAlphabet().EncodeRunesRank("\xff"); ok {
		t.Fatalf("invalid UTF-8 EncodeRunesRank should fail")
	}
	if _, ok := ASCIIAlphabet().EncodeRunesRank("λ"); ok {
		t.Fatalf("illegal rune EncodeRunesRank should fail")
	}
	if _, ok := UTF8Alphabet().EncodeRunesRank("abcd"); ok {
		t.Fatalf("overflow EncodeRunesRank should fail")
	}
	if _, ok := CustomRuneAlphabet("ab").IndexOf('z'); ok {
		t.Fatalf("custom alphabet illegal rune IndexOf should fail")
	}
	if _, ok := ASCIIAlphabet().IndexOf(0xD800); ok {
		t.Fatalf("surrogate IndexOf should fail")
	}
	if _, ok := ASCIIAlphabet().IndexOf('λ'); ok {
		t.Fatalf("out-of-range ASCII IndexOf should fail")
	}

	// EncodeToken canonicalizes non-canonical NaN bits injected directly into Event structs.
	rawNaNTok := Token{
		Events: []Event{
			{Kind: EvFloat32, UintVal: 0x7f800001},
			{Kind: EvFloat64, UintVal: 0xfff0000000000001},
		},
	}
	dec := checkedTokenCodec(t, rawNaNTok)
	if dec.Events[0].UintVal != uint64(CanonicalNaN32Bits) || dec.Events[1].UintVal != CanonicalNaN64Bits {
		t.Fatalf("decoded NaN bits not canonical: %x %x", dec.Events[0].UintVal, dec.Events[1].UintVal)
	}
}

func TestSpanTreeLinearScaling(t *testing.T) {
	// Deep nesting + wide fan-out: 10,000 spans must build and encode/decode linearly.
	const n = 5000
	events := make([]Event, 0, n*4)
	for range n {
		events = append(events, PushSpanEvent(SpanElement, ""))
		events = append(events, IntEvent(1))
		events = append(events, PopSpanEvent())
	}
	for range 1000 {
		events = append(events, PushSpanEvent(SpanRecursive, "node"))
	}
	for range 1000 {
		events = append(events, PopSpanEvent())
	}
	nodes, ok := BuildSpanTree(events)
	if !ok || len(nodes) != n+1000+1 {
		t.Fatalf("BuildSpanTree scaling: ok=%v len=%d", ok, len(nodes))
	}
	tok := Token{Target: MakeTargetID("Scale", "pkg.Scale"), Events: events}
	if dec := checkedTokenCodec(t, tok); len(dec.Events) != len(events) {
		t.Fatalf("scaling wire round-trip failed: len=%d", len(dec.Events))
	}

	// Deep closure/wrapper suffix chains and deep inlined-caller chains must strip in O(N) time.
	deepChain := "example.com/pkg.Sym" + strings.Repeat(".func1", 5000) + strings.Repeat(".0", 5000)
	if got := StripClosureSuffix(deepChain); got != "example.com/pkg.Sym" {
		t.Fatalf("StripClosureSuffix(deepChain) = %q, want %q", got, "example.com/pkg.Sym")
	}
	deepDotDigits := "example.com/pkg.Sym" + strings.Repeat(".0", 10000)
	if got := StripClosureSuffix(deepDotDigits); got != "example.com/pkg.Sym" {
		t.Fatalf("StripClosureSuffix(deepDotDigits) = %q, want %q", got, "example.com/pkg.Sym")
	}
	deepInlined := "example.com/pkg.Outer" + strings.Repeat(".mid", 5000) + ".Inner.func1"
	if got := StripClosureSuffix(deepInlined); got != "example.com/pkg.Inner" {
		t.Fatalf("StripClosureSuffix(deepInlined) = %q, want %q", got, "example.com/pkg.Inner")
	}
	if got := StripClosureSuffix("p.(*Suite)"); got != "p.(*Suite)" {
		t.Fatalf("StripClosureSuffix(\"p.(*Suite)\") = %q, want %q", got, "p.(*Suite)")
	}
	var stripSink string
	const singleSegLong = "github.com/greatliontech/assay/internal/ir.TestSingleSegmentFastPath.func1.2"
	const singleSegWant = "github.com/greatliontech/assay/internal/ir.TestSingleSegmentFastPath"
	if allocs := testing.AllocsPerRun(100, func() {
		stripSink = StripClosureSuffix(singleSegLong)
	}); allocs != 0 || stripSink != singleSegWant {
		t.Fatalf("StripClosureSuffix single-segment fast path allocs = %.2f (got %q), want 0 (%q)",
			allocs, stripSink, singleSegWant)
	}

	// Non-scalar rune rejection across RuneAlphabet.Contains and RuneAlphabet.IndexOf
	// (negative runes, UTF-16 surrogates 0xD800..0xDFFF, and code points > 0x10FFFF).
	for _, alpha := range []RuneAlphabet{UTF8Alphabet(), ASCIIAlphabet(), CustomRuneAlphabet("az")} {
		for _, badRune := range []rune{-1, -100, 0xD800, 0xDBFF, 0xDFFF, 0x110000, 0x1FFFFF} {
			if alpha.Contains(badRune) {
				t.Fatalf("RuneAlphabet(mode=%d).Contains(0x%x) = true, want false", alpha.Mode, badRune)
			}
			if idx, ok := alpha.IndexOf(badRune); ok || idx != 0 {
				t.Fatalf("RuneAlphabet(mode=%d).IndexOf(0x%x) = (%d, %v), want (0, false)", alpha.Mode, badRune, idx, ok)
			}
		}
	}
}

func TestEventPackedSizeAndAdversarialRunePoolContracts(t *testing.T) {
	// Event packs Kind (1B), SpanKind (1B), and BoolVal (1B) into a single word
	// before Tag, keeping sizeof(Event) at 80 bytes on 64-bit and 48 bytes on 32-bit.
	wantEventBytes := uintptr(80)
	if strconv.IntSize == 32 {
		wantEventBytes = 48
	}
	if got := reflect.TypeFor[Event]().Size(); got != wantEventBytes {
		t.Fatalf("reflect.TypeFor[Event]().Size() = %d, want %d", got, wantEventBytes)
	}

	if AdversarialRuneCount != 41 {
		t.Fatalf("AdversarialRuneCount = %d, want 41", AdversarialRuneCount)
	}
	wantPool := [41]rune{
		0x0000,
		0x0001,
		0x0007,
		0x0008,
		0x0009,
		0x000A,
		0x000D,
		0x001B,
		0x001F,
		0x007F,
		0x0080,
		0x0085,
		0x009F,
		0x00A0,
		0x00AD,
		0x0300,
		0x0301,
		0x034F,
		0x061C,
		0x200B,
		0x200C,
		0x200D,
		0x200E,
		0x200F,
		0x2028,
		0x2029,
		0x202A,
		0x202D,
		0x202E,
		0x2066,
		0x2069,
		0xFE0F,
		0xFEFF,
		0xFFFD,
		0xFFFE,
		0xFFFF,
		0x10000,
		0x1F600,
		0x1F469,
		0xE0001,
		0x10FFFF,
	}
	adv := AdversarialUTF8Alphabet()
	seenAdv := make(map[rune]bool, AdversarialRuneCount)
	var hasNUL, hasC0, hasC1, hasCf, hasMn, hasBOM, hasRepl, hasNonchar, hasSep, has4Byte bool
	for i, want := range wantPool {
		r := AdversarialRuneAt(i)
		if r != want {
			t.Fatalf("AdversarialRuneAt(%d) = %U, want %U", i, r, want)
		}
		if !adv.Contains(r) {
			t.Fatalf("AdversarialRuneAt(%d) = %U not in AdversarialUTF8Alphabet", i, r)
		}
		if seenAdv[r] {
			t.Fatalf("AdversarialRuneAt(%d) duplicate %U", i, r)
		}
		seenAdv[r] = true
		switch {
		case r == 0x0000:
			hasNUL = true
		case r > 0 && r <= 0x001F:
			hasC0 = true
		case r >= 0x0080 && r <= 0x009F:
			hasC1 = true
		case r == 0xFEFF:
			hasBOM = true
		case r == 0xFFFD:
			hasRepl = true
		case r == 0xFFFE || r == 0xFFFF:
			hasNonchar = true
		case r == 0x2028 || r == 0x2029:
			hasSep = true
		case r >= 0x10000:
			has4Byte = true
		}
		if unicode.Is(unicode.Cf, r) {
			hasCf = true
		}
		if unicode.Is(unicode.Mn, r) {
			hasMn = true
		}
	}
	if !hasNUL || !hasC0 || !hasC1 || !hasCf || !hasMn || !hasBOM || !hasRepl || !hasNonchar || !hasSep || !has4Byte {
		t.Fatalf("adversarial rune pool missing required Unicode classes: NUL=%v C0=%v C1=%v Cf=%v Mn=%v BOM=%v FFFD=%v Nonchar=%v Sep=%v 4B=%v",
			hasNUL, hasC0, hasC1, hasCf, hasMn, hasBOM, hasRepl, hasNonchar, hasSep, has4Byte)
	}

	var sink rune
	if allocs := testing.AllocsPerRun(100, func() {
		for i := range AdversarialRuneCount {
			sink ^= AdversarialRuneAt(i)
		}
	}); allocs != 0 {
		t.Fatalf("AdversarialRuneAt allocated %.2f objects/run (sink=%U), want 0", allocs, sink)
	}

	for _, badIdx := range []int{-1, AdversarialRuneCount} {
		func() {
			defer func() {
				if recover() == nil {
					t.Fatalf("AdversarialRuneAt(%d) did not panic out of bounds", badIdx)
				}
			}()
			_ = AdversarialRuneAt(badIdx)
		}()
	}
}

func TestStreamingTapeHasherAndAlphabetStackCrossoverContracts(t *testing.T) {
	// 1. Reused TapeHasher.Sum allocates 0 objects even with multi-chunk (>128B) Tag, StrVal, and BytesVal.
	heavyEvs := []Event{
		PushSpanEvent(SpanDraw, strings.Repeat("tag-segment-", 24)),
		IntEvent(-123456789),
		UintEvent(math.MaxUint64),
		Float32Event(float32(math.NaN())),
		Float64Event(math.NaN()),
		ChoiceEvent(7),
		BytesEvent([]byte("short-bytes")),
		BytesEvent(bytesRepeat(0xAB, 320)),
		RunesEvent(strings.Repeat("α\u200B\U0001F600", 60)),
		BoolEvent(true),
		BoolEvent(false),
		PopSpanEvent(),
	}
	var th TapeHasher
	firstDig := th.Sum(heavyEvs)
	if firstDig != TapeDigest(heavyEvs) {
		t.Fatalf("TapeHasher first Sum = %x, want %x", firstDig, TapeDigest(heavyEvs))
	}
	heavyTarget := MakeTargetID("TestHeavyCrossover/sub", "pkg.TestHeavyCrossover")
	heavyTok := Token{Target: heavyTarget, Events: heavyEvs}
	decHeavy, err := DecodeToken(EncodeToken(heavyTok))
	if err != nil {
		t.Fatalf("DecodeToken(EncodeToken(heavyTok)) failed: %v", err)
	}
	if decHeavy.Target != heavyTarget || decHeavy.IsPrefix || !EqualEvents(decHeavy.Events, canonicalizeNaNEvents(heavyEvs)) {
		t.Fatalf("heavyEvs round-trip mismatch: got %+v", decHeavy)
	}
	_ = checkedTokenCodec(t, heavyTok)
	var digSink [32]byte
	if allocs := testing.AllocsPerRun(100, func() {
		digSink = th.Sum(heavyEvs)
	}); allocs != 0 || digSink != firstDig {
		t.Fatalf("TapeHasher.Sum allocs = %.2f (dig=%x), want 0 (%x)", allocs, digSink, firstDig)
	}
	if emptyEnc := encodeEvents(nil); emptyEnc == nil || len(emptyEnc) != 0 {
		t.Fatalf("encodeEvents(nil) = %v, want non-nil empty slice", emptyEnc)
	}

	// 2. DecodeRunesRank stack fast path (<= 64 runes, 1 single string allocation even on multi-byte UTF-8)
	// and > 64 rune heap fallback on singleton alphabets (base == 1).
	mbAlpha := CustomRuneAlphabet("α\u200B\U0001F600")
	wantMB := strings.Repeat("α\u200B\U0001F600", 5)
	mbRank, okEnc := mbAlpha.EncodeRunesRank(wantMB)
	if !okEnc {
		t.Fatalf("EncodeRunesRank(%q) failed", wantMB)
	}
	var decSink string
	if allocs := testing.AllocsPerRun(100, func() {
		var ok bool
		decSink, ok = mbAlpha.DecodeRunesRank(15, mbRank)
		if !ok {
			t.Fatal("DecodeRunesRank(15) failed")
		}
	}); allocs != 1 || decSink != wantMB {
		t.Fatalf("DecodeRunesRank(15 multi-byte) allocs = %.2f (got %q), want 1 (%q)", allocs, decSink, wantMB)
	}

	singleMB := CustomRuneAlphabet("ω")
	for _, nRunes := range []int{64, 65, 96} {
		got, ok := singleMB.DecodeRunesRank(nRunes, 0)
		want := strings.Repeat("ω", nRunes)
		if !ok || got != want {
			t.Fatalf("DecodeRunesRank(base=1, len=%d) = (%q, %v), want (%q, true)", nRunes, got, ok, want)
		}
	}

	// 3. CustomRuneAlphabet stack linear-dedup fast path (len(chars) <= 32) vs map fallback (len(chars) > 32),
	// including NUL-rune deduplication across the zero-initialized [32]rune stack buffer.
	aNul := CustomRuneAlphabet("\x00")
	if aNul.Len() != 1 || aNul.At(0) != '\x00' || !aNul.Contains('\x00') || aNul.Contains('a') {
		t.Fatalf("CustomRuneAlphabet(NUL) mismatch: len=%d", aNul.Len())
	}
	aMidNul := CustomRuneAlphabet("a\x00b\x00")
	if aMidNul.Len() != 3 || aMidNul.At(0) != 'a' || aMidNul.At(1) != '\x00' || aMidNul.At(2) != 'b' || !aMidNul.Contains('\x00') {
		t.Fatalf("CustomRuneAlphabet(mid-NUL) mismatch: len=%d", aMidNul.Len())
	}
	nul32 := "\x00a\x00b" + strings.Repeat("z", 28)
	nul33 := "\x00a\x00b" + strings.Repeat("z", 29)
	if len(nul32) != 32 || len(nul33) != 33 {
		t.Fatalf("unexpected NUL fixture byte lengths %d and %d", len(nul32), len(nul33))
	}
	for _, a := range []RuneAlphabet{CustomRuneAlphabet(nul32), CustomRuneAlphabet(nul33)} {
		if a.Len() != 4 || a.At(0) != '\x00' || a.At(1) != 'a' || a.At(2) != 'b' || a.At(3) != 'z' || !a.Contains('\x00') {
			t.Fatalf("CustomRuneAlphabet NUL crossover dedup mismatch: len=%d", a.Len())
		}
	}

	chars32 := "abca" + strings.Repeat("z", 28) // exact len == 32 with duplicates
	chars33 := "abca" + strings.Repeat("z", 29) // exact len == 33 with duplicates
	if len(chars32) != 32 || len(chars33) != 33 {
		t.Fatalf("unexpected fixture byte lengths %d and %d", len(chars32), len(chars33))
	}
	a32 := CustomRuneAlphabet(chars32)
	a33 := CustomRuneAlphabet(chars33)
	for _, a := range []RuneAlphabet{a32, a33} {
		if a.Len() != 4 || a.At(0) != 'a' || a.At(1) != 'b' || a.At(2) != 'c' || a.At(3) != 'z' {
			t.Fatalf("CustomRuneAlphabet dedup mismatch: len=%d", a.Len())
		}
	}
	var alphaSink RuneAlphabet
	allocs32 := testing.AllocsPerRun(100, func() {
		alphaSink = CustomRuneAlphabet(chars32)
	})
	allocs33 := testing.AllocsPerRun(100, func() {
		alphaSink = CustomRuneAlphabet(chars33)
	})
	if allocs32 > 2 || allocs33 <= allocs32 || alphaSink.Len() != 4 {
		t.Fatalf("CustomRuneAlphabet crossover allocs: len32=%.2f len33=%.2f, want len32<=2 < len33",
			allocs32, allocs33)
	}
}

func bytesRepeat(b byte, n int) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = b
	}
	return out
}
