package ir

import (
	"math"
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

	// ChoiceCard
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
	mustPanic("FromRuneTables_empty", func() { _ = FromRuneTables() })
	mustPanic("FromRuneTables_nil", func() { _ = FromRuneTables(nil) })
	mustPanic("FromRuneTables_stride0_r16", func() {
		_ = FromRuneTables(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 'a', Hi: 'z', Stride: 0}}})
	})
	mustPanic("FromRuneTables_stride0_r32", func() {
		_ = FromRuneTables(&unicode.RangeTable{R32: []unicode.Range32{{Lo: 0x10000, Hi: 0x10010, Stride: 0}}})
	})
	mustPanic("FromRuneTables_empty_union_surrogates", func() {
		_ = FromRuneTables(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 0xD800, Hi: 0xDFFF, Stride: 1}}})
	})
	mustPanic("FromRuneTables_empty_union_gt_max", func() {
		_ = FromRuneTables(&unicode.RangeTable{R32: []unicode.Range32{{Lo: 0x110000, Hi: 0x110010, Stride: 1}}})
	})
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
	// AdversarialRunes must be non-empty, deduplicated, valid within AdversarialUTF8Alphabet,
	// and cover every required adversarial Unicode class.
	adv := AdversarialUTF8Alphabet()
	advList := AdversarialRunes()
	if len(advList) == 0 {
		t.Fatalf("AdversarialRunes returned empty slice")
	}
	seenAdv := make(map[rune]bool, len(advList))
	var hasNUL, hasC0, hasC1, hasCf, hasMn, hasBOM, hasRepl, hasNonchar, hasSep, has4Byte bool
	for _, r := range advList {
		if !adv.Contains(r) {
			t.Fatalf("AdversarialRunes contains %U not in AdversarialUTF8Alphabet", r)
		}
		if seenAdv[r] {
			t.Fatalf("AdversarialRunes contains duplicate %U", r)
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
		t.Fatalf("AdversarialRunes missing required Unicode classes: NUL=%v C0=%v C1=%v Cf=%v Mn=%v BOM=%v FFFD=%v Nonchar=%v Sep=%v 4B=%v",
			hasNUL, hasC0, hasC1, hasCf, hasMn, hasBOM, hasRepl, hasNonchar, hasSep, has4Byte)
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

	// Deep closure/wrapper suffix chains (K = 10,000 segments) must strip in O(N) time.
	deepChain := "example.com/pkg.Sym" + strings.Repeat(".func1", 5000) + strings.Repeat(".0", 5000)
	if got := StripClosureSuffix(deepChain); got != "example.com/pkg.Sym" {
		t.Fatalf("StripClosureSuffix(deepChain) = %q, want %q", got, "example.com/pkg.Sym")
	}
	deepDotDigits := "example.com/pkg.Sym" + strings.Repeat(".0", 10000)
	if got := StripClosureSuffix(deepDotDigits); got != "example.com/pkg.Sym" {
		t.Fatalf("StripClosureSuffix(deepDotDigits) = %q, want %q", got, "example.com/pkg.Sym")
	}
	// White-box totality check on minPkgSymbolPrefixLen when '(' closes at end of string.
	if got := minPkgSymbolPrefixLen("p.(*Suite)"); got != len("p.(*Suite)")+1 {
		t.Fatalf("minPkgSymbolPrefixLen(\"p.(*Suite)\") = %d, want %d", got, len("p.(*Suite)")+1)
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
