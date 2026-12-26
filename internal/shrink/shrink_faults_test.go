package shrink

import (
	"bytes"
	"math"
	"math/rand/v2"
	"testing"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
)

var _ choicetree.HintSource = (*ReplayCursor)(nil)

// Pillar 3: Adaptive replay isolation/clamping fault matrix and negative controls.

func TestAdaptiveReplaySpanBranchIsolationAndSiblings(t *testing.T) {
	events := []ir.Event{
		ir.ChoiceEvent(2),
		ir.PushSpanEvent(ir.SpanBranch, "2"),
		ir.IntEvent(77),
		ir.IntEvent(88),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanDraw, "after"),
		ir.IntEvent(42),
		ir.PopSpanEvent(),
	}
	c := NewReplayCursor(events)
	if idx, ok := c.Choice([]uint32{1, 1, 1}); !ok || idx != 2 {
		t.Fatalf("Choice = (%d,%v), want (2,true)", idx, ok)
	}
	c.EnterSpan(ir.SpanBranch, "0")
	if v := c.Int(0, 100, 5); v != 5 {
		t.Fatalf("switched arm Int = %d, want shrink target 5", v)
	}
	if b := c.Bool(); b {
		t.Fatalf("switched arm Bool = true, want false")
	}
	c.EnterSpan(ir.SpanDraw, "nested")
	if u := c.Uint(10, 50, 10); u != 10 {
		t.Fatalf("nested inactive Uint = %d, want 10", u)
	}
	c.PopSpan()
	c.PopSpan()

	// Sibling SpanDraw("after") MUST still read 42!
	c.EnterSpan(ir.SpanDraw, "after")
	if v := c.Int(0, 100, 0); v != 42 {
		t.Fatalf("sibling after switched SpanBranch = %d, want 42", v)
	}
	if extra := c.Int(10, 20, 12); extra != 12 {
		t.Fatalf("missing choice inside sibling = %d, want 12", extra)
	}
	c.PopSpan()
	c.PopSpan()

	// Two consecutive OneOf/SpanBranch draws in the same parent:
	// switching OneOf #1 from arm "2" to arm "0" MUST consume and discard SpanBranch("2")
	// WITHOUT scanning ahead and stealing OneOf #2's SpanBranch("0") (Int 99)!
	twoBranch := []ir.Event{
		ir.ChoiceEvent(2),
		ir.PushSpanEvent(ir.SpanBranch, "2"),
		ir.IntEvent(77),
		ir.PopSpanEvent(),
		ir.ChoiceEvent(0),
		ir.PushSpanEvent(ir.SpanBranch, "0"),
		ir.IntEvent(99),
		ir.PopSpanEvent(),
	}
	c2 := NewReplayCursor(twoBranch)
	_, _ = c2.Choice([]uint32{1, 1, 1})
	c2.EnterSpan(ir.SpanBranch, "0") // switched from "2" to "0"!
	if v1 := c2.Int(0, 100, 5); v1 != 5 {
		t.Fatalf("OneOf #1 switched arm stole sibling SpanBranch(\"0\"): got %d, want default 5", v1)
	}
	c2.PopSpan()
	if arm2, ok := c2.Choice([]uint32{1, 1, 1}); !ok || arm2 != 0 {
		t.Fatalf("OneOf #2 Choice = (%d,%v), want (0,true)", arm2, ok)
	}
	c2.EnterSpan(ir.SpanBranch, "0")
	if v2 := c2.Int(0, 100, 5); v2 != 99 {
		t.Fatalf("OneOf #2 lost its SpanBranch(\"0\") value: got %d, want 99", v2)
	}
	// Depth-16 omitted EvChoice followed by sibling EvChoice:
	// Choice/HintChoice before SpanBranch("0") MUST NOT skip past SpanBranch("0")
	// and steal the following sibling's EvChoice(2)!
	depthForcedEv := []ir.Event{
		ir.PushSpanEvent(ir.SpanBranch, "0"),
		ir.IntEvent(11),
		ir.PopSpanEvent(),
		ir.ChoiceEvent(2),
		ir.PushSpanEvent(ir.SpanBranch, "2"),
		ir.IntEvent(22),
		ir.PopSpanEvent(),
	}
	cd := NewReplayCursor(depthForcedEv)
	if _, hasHint := cd.HintChoice([]uint32{1, 1, 1}); hasHint {
		t.Fatalf("HintChoice stole sibling EvChoice across unconsumed SpanBranch")
	}
	if arm1, ok := cd.Choice([]uint32{1, 1, 1}); !ok || arm1 != 0 {
		t.Fatalf("Choice before unconsumed SpanBranch = (%d,%v), want default (0,true)", arm1, ok)
	}
	cd.EnterSpan(ir.SpanBranch, "0")
	if v1 := cd.Int(0, 100, 0); v1 != 11 {
		t.Fatalf("depth-forced SpanBranch(\"0\") Int = %d, want 11", v1)
	}
	cd.PopSpan()
	if arm2, ok := cd.Choice([]uint32{1, 1, 1}); !ok || arm2 != 2 {
		t.Fatalf("sibling Choice after depth-forced SpanBranch = (%d,%v), want (2,true)", arm2, ok)
	}
	cd.EnterSpan(ir.SpanBranch, "2")
	if v2 := cd.Int(0, 100, 0); v2 != 22 {
		t.Fatalf("sibling SpanBranch(\"2\") Int = %d, want 22", v2)
	}
	cd.PopSpan()
}

func TestAdaptiveReplayClampingAndInvalidInputs(t *testing.T) {
	events := []ir.Event{
		ir.IntEvent(500),
		ir.IntEvent(-500),
		ir.UintEvent(999),
		ir.UintEvent(1),
		ir.ChoiceEvent(2),
		ir.ChoiceEvent(0),
		ir.ChoiceEvent(99),
		ir.BytesEvent([]byte{0x00, 'b', 0xFF, 'c'}),
		ir.BytesEvent([]byte{'b'}),
		ir.RunesEvent("\x00b\U0001F600c"),
		ir.RunesEvent("z"),
	}
	c := NewReplayCursor(events)
	if v := c.Int(10, 50, 20); v != 50 {
		t.Fatalf("Int clamp high = %d, want 50", v)
	}
	if v := c.Int(10, 50, 20); v != 10 {
		t.Fatalf("Int clamp low = %d, want 10", v)
	}
	if v := c.Int(20, 10, 15); v != 20 {
		t.Fatalf("Int inverted bounds = %d, want 20", v)
	}
	if v := c.Uint(10, 50, 10); v != 50 {
		t.Fatalf("Uint clamp high = %d, want 50", v)
	}
	if v := c.Uint(10, 50, 10); v != 10 {
		t.Fatalf("Uint clamp low = %d, want 10", v)
	}
	if v := c.Uint(20, 10, 15); v != 20 {
		t.Fatalf("Uint inverted bounds = %d, want 20", v)
	}
	if idx, ok := c.Choice([]uint32{0, 1, 0, 1}); !ok || idx != 1 {
		t.Fatalf("Choice(2) on [0,1,0,1] = (%d,%v), want (1,true)", idx, ok)
	}
	if idx, ok := c.Choice([]uint32{0, 0, 1, 1}); !ok || idx != 2 {
		t.Fatalf("Choice(0) on [0,0,1,1] = (%d,%v), want (2,true)", idx, ok)
	}
	if idx, ok := c.Choice([]uint32{1, 0, 1, 0}); !ok || idx != 2 {
		t.Fatalf("Choice(99) on [1,0,1,0] = (%d,%v), want (2,true)", idx, ok)
	}
	if _, ok := c.Choice([]uint32{0, 0}); ok {
		t.Fatalf("Choice on all-zero weights returned ok=true")
	}
	if _, ok := c.HintChoice([]uint32{0, 0}); ok {
		t.Fatalf("HintChoice on all-zero weights returned ok=true")
	}
	if idx, ok := c.Choice([]uint32{0, 5, 1}); !ok || idx != 1 {
		t.Fatalf("missing Choice = (%d,%v), want (1,true)", idx, ok)
	}

	// Universal Singleton Law across all 7 primitives: singleton calls MUST return
	// their deterministic value and consume ZERO recorded events from ReplayCursor!
	singleB := ir.CustomByteAlphabet([]byte{'x'})
	singleR := ir.CustomRuneAlphabet("q")
	loSingF, _ := ir.Float64ToRank(1.5, 0)
	singCursor := NewReplayCursor([]ir.Event{
		ir.IntEvent(42),
		ir.UintEvent(77),
		ir.Float64Event(9.5),
		ir.ChoiceEvent(2),
		ir.BytesEvent([]byte("bc")),
		ir.RunesEvent("bc"),
	})
	if v, ok := singCursor.HintInt(5, 5); ok || v != 5 {
		t.Fatalf("singleton HintInt = (%d,%v), want (5,false)", v, ok)
	}
	if v := singCursor.Int(5, 5, 5); v != 5 {
		t.Fatalf("singleton Int = %d, want 5", v)
	}
	if v, ok := singCursor.HintUint(9, 9); ok || v != 9 {
		t.Fatalf("singleton HintUint = (%d,%v), want (9,false)", v, ok)
	}
	if v := singCursor.Uint(9, 9, 9); v != 9 {
		t.Fatalf("singleton Uint = %d, want 9", v)
	}
	if r, ok := singCursor.HintFloatRank(64, 0, loSingF, loSingF); ok || r != loSingF {
		t.Fatalf("singleton HintFloatRank = (%d,%v), want (%d,false)", r, ok, loSingF)
	}
	if r := singCursor.FloatRank(64, 0, loSingF, loSingF); r != loSingF {
		t.Fatalf("singleton FloatRank = %d, want %d", r, loSingF)
	}
	if arm, ok := singCursor.HintChoice([]uint32{0, 7, 0}); ok || arm != 1 {
		t.Fatalf("singleton HintChoice = (%d,%v), want (1,false)", arm, ok)
	}
	if arm, ok := singCursor.Choice([]uint32{0, 7, 0}); !ok || arm != 1 {
		t.Fatalf("singleton Choice = (%d,%v), want (1,true)", arm, ok)
	}
	if bs, ok := singCursor.HintBytes(0, 0, singleB); ok || bs != nil {
		t.Fatalf("singleton HintBytes(0,0) = (%v,%v), want (nil,false)", bs, ok)
	}
	if bs, ok := singCursor.HintBytes(2, 2, singleB); ok || bs != nil {
		t.Fatalf("singleton HintBytes(2,2,1B) = (%v,%v), want (nil,false)", bs, ok)
	}
	if bs := singCursor.Bytes(0, 0, singleB); bs == nil || len(bs) != 0 {
		t.Fatalf("singleton Bytes(0,0) = %#v, want empty non-nil", bs)
	}
	if bs := singCursor.Bytes(2, 2, singleB); string(bs) != "xx" {
		t.Fatalf("singleton Bytes(2,2,1B) = %q, want \"xx\"", bs)
	}
	if rs, ok := singCursor.HintRunes(0, 0, singleR); ok || rs != "" {
		t.Fatalf("singleton HintRunes(0,0) = (%q,%v), want (\"\",false)", rs, ok)
	}
	if rs, ok := singCursor.HintRunes(2, 2, singleR); ok || rs != "" {
		t.Fatalf("singleton HintRunes(2,2,1R) = (%q,%v), want (\"\",false)", rs, ok)
	}
	if rs := singCursor.Runes(0, 0, singleR); rs != "" {
		t.Fatalf("singleton Runes(0,0) = %q, want \"\"", rs)
	}
	if rs := singCursor.Runes(2, 2, singleR); rs != "qq" {
		t.Fatalf("singleton Runes(2,2,1R) = %q, want \"qq\"", rs)
	}
	if rn := singCursor.Rune(singleR); rn != 'q' {
		t.Fatalf("singleton Rune(1R) = %q, want 'q'", rn)
	}
	// Verify every non-singleton recorded event is still intact!
	if v, ok := singCursor.HintInt(0, 100); !ok || v != 42 {
		t.Fatalf("post-singleton HintInt = (%d,%v), want (42,true)", v, ok)
	}
	if v, ok := singCursor.HintUint(0, 100); !ok || v != 77 {
		t.Fatalf("post-singleton HintUint = (%d,%v), want (77,true)", v, ok)
	}
	lo95, _ := ir.Float64ToRank(0, 0)
	hi95, _ := ir.Float64ToRank(20, 0)
	want95, _ := ir.Float64ToRank(9.5, 0)
	if r, ok := singCursor.HintFloatRank(64, 0, lo95, hi95); !ok || r != want95 {
		t.Fatalf("post-singleton HintFloatRank = (%d,%v), want (%d,true)", r, ok, want95)
	}
	if arm, ok := singCursor.HintChoice([]uint32{1, 1, 1}); !ok || arm != 2 {
		t.Fatalf("post-singleton HintChoice = (%d,%v), want (2,true)", arm, ok)
	}
	if bs, ok := singCursor.HintBytes(1, 4, ir.ByteRangeAlphabet('a', 'c')); !ok || string(bs) != "bc" {
		t.Fatalf("post-singleton HintBytes = (%q,%v), want (\"bc\",true)", bs, ok)
	}
	if rs, ok := singCursor.HintRunes(1, 4, ir.CustomRuneAlphabet("abc")); !ok || rs != "bc" {
		t.Fatalf("post-singleton HintRunes = (%q,%v), want (\"bc\",true)", rs, ok)
	}
	if b, ok := singCursor.HintBool(); ok || b {
		t.Fatalf("EOF HintBool = (%v,%v), want (false,false)", b, ok)
	}

	bAlpha := ir.ByteRangeAlphabet('a', 'c')
	if got := c.Bytes(2, 3, bAlpha); !bytes.Equal(got, []byte{'a', 'b', 'a'}) {
		t.Fatalf("Bytes clamp+project = %q, want \"aba\"", got)
	}
	// Short Bytes event padded to minLen with alpha.Target().
	if got := c.Bytes(3, 5, bAlpha); !bytes.Equal(got, []byte("baa")) {
		t.Fatalf("short Bytes pad = %q, want \"baa\"", got)
	}
	if got := c.Bytes(3, 5, bAlpha); !bytes.Equal(got, []byte("aaa")) {
		t.Fatalf("missing Bytes(3,5) = %q, want \"aaa\"", got)
	}
	if got := c.Bytes(-1, -2, ir.ByteAlphabet{}); got == nil || len(got) != 0 {
		t.Fatalf("missing Bytes(-1,-2) = %#v, want non-nil empty", got)
	}

	rAlpha := ir.CustomRuneAlphabet("abc")
	// Truncates to maxLen=3 ("aba") and pads when short.
	if got := c.Runes(1, 3, rAlpha); got != "aba" {
		t.Fatalf("Runes truncate+project = %q, want \"aba\"", got)
	}
	if got := c.Rune(rAlpha); got != 'a' {
		t.Fatalf("Rune project 'z' -> %U, want 'a'", got)
	}
	if got := c.Runes(2, 4, rAlpha); got != "aa" {
		t.Fatalf("missing Runes(2,4) = %q, want \"aa\"", got)
	}
	if got := c.Runes(-1, -2, ir.RuneAlphabet{}); got != "" {
		t.Fatalf("missing Runes(-1,-2) = %q, want \"\"", got)
	}
	// Short Runes padded to minLen with alpha.Target().
	cShortR := NewReplayCursor([]ir.Event{ir.RunesEvent("b")})
	if got := cShortR.Runes(3, 5, rAlpha); got != "baa" {
		t.Fatalf("short Runes pad = %q, want \"baa\"", got)
	}

	// FloatRank adaptive clamping when flags forbid recorded NaN, +/-Inf, or +/-subnormals (32 & 64).
	sub32Pos := math.Float32frombits(1)
	sub32Neg := math.Float32frombits(0x80000001)
	sub64Pos := math.Float64frombits(1)
	sub64Neg := math.Float64frombits(0x8000000000000001)
	fEvents := []ir.Event{
		ir.Float32Event(float32(math.NaN())),
		ir.Float32Event(float32(math.Inf(-1))),
		ir.Float32Event(float32(math.Inf(+1))),
		ir.Float32Event(sub32Neg),
		ir.Float32Event(sub32Pos),
		ir.Float64Event(math.NaN()),
		ir.Float64Event(math.Inf(-1)),
		ir.Float64Event(math.Inf(+1)),
		ir.Float64Event(sub64Neg),
		ir.Float64Event(sub64Pos),
	}
	fc := NewReplayCursor(fEvents)
	lo32, hi32, _ := ir.Float32RangeBounds(-10, 10, 0)
	tgt32, _ := ir.FloatShrinkTargetRank(32, 0, lo32, hi32)
	negZ32, _ := ir.FloatNegZeroRank(32, 0)
	posZ32, _ := ir.FloatPosZeroRank(32, 0)
	if r := fc.FloatRank(32, 0, lo32, hi32); r != tgt32 {
		t.Fatalf("f32 NaN -> %d, want tgt %d", r, tgt32)
	}
	if r := fc.FloatRank(32, 0, lo32, hi32); r != lo32 {
		t.Fatalf("f32 -Inf -> %d, want lo %d", r, lo32)
	}
	if r := fc.FloatRank(32, 0, lo32, hi32); r != hi32 {
		t.Fatalf("f32 +Inf -> %d, want hi %d", r, hi32)
	}
	if r := fc.FloatRank(32, 0, lo32, hi32); r != negZ32 {
		t.Fatalf("f32 -sub -> %d, want -0.0 rank %d", r, negZ32)
	}
	if r := fc.FloatRank(32, 0, lo32, hi32); r != posZ32 {
		t.Fatalf("f32 +sub -> %d, want +0.0 rank %d", r, posZ32)
	}

	lo64, hi64, _ := ir.Float64RangeBounds(-10, 10, 0)
	tgt64, _ := ir.FloatShrinkTargetRank(64, 0, lo64, hi64)
	negZ64, _ := ir.FloatNegZeroRank(64, 0)
	posZ64, _ := ir.FloatPosZeroRank(64, 0)
	if r := fc.FloatRank(64, 0, lo64, hi64); r != tgt64 {
		t.Fatalf("f64 NaN -> %d, want tgt %d", r, tgt64)
	}
	if r := fc.FloatRank(64, 0, lo64, hi64); r != lo64 {
		t.Fatalf("f64 -Inf -> %d, want lo %d", r, lo64)
	}
	if r := fc.FloatRank(64, 0, lo64, hi64); r != hi64 {
		t.Fatalf("f64 +Inf -> %d, want hi %d", r, hi64)
	}
	if r := fc.FloatRank(64, 0, lo64, hi64); r != negZ64 {
		t.Fatalf("f64 -sub -> %d, want -0.0 rank %d", r, negZ64)
	}
	if r := fc.FloatRank(64, 0, lo64, hi64); r != posZ64 {
		t.Fatalf("f64 +sub -> %d, want +0.0 rank %d", r, posZ64)
	}
	if r := fc.FloatRank(64, 0, lo64, hi64); r != tgt64 {
		t.Fatalf("missing f64 -> %d, want tgt %d", r, tgt64)
	}
	if r := fc.FloatRank(64, 0, lo64, lo64); r != lo64 {
		t.Fatalf("singleton f64 -> %d, want %d", r, lo64)
	}
	if r := fc.FloatRank(16, 0, 5, 10); r != 5 {
		t.Fatalf("invalid bits f16 -> %d, want minRank 5", r)
	}

	// +Inf under FloatNaN (without FloatInf) MUST clamp to +MaxFloat (maxNonNaNRank), NEVER NaN!
	fcInfNaN := NewReplayCursor([]ir.Event{
		ir.Float32Event(float32(math.Inf(+1))),
		ir.Float64Event(math.Inf(+1)),
	})
	max32NaN, _ := ir.FloatMaxRank(32, ir.FloatNaN)
	max64NaN, _ := ir.FloatMaxRank(64, ir.FloatNaN)
	r32Inf := fcInfNaN.FloatRank(32, ir.FloatNaN, 0, max32NaN)
	f32Inf, _ := ir.RankToFloat32(r32Inf, ir.FloatNaN)
	if math.IsNaN(float64(f32Inf)) || f32Inf != math.MaxFloat32 {
		t.Fatalf("f32 +Inf under FloatNaN clamped to %v (rank %d), want +MaxFloat32", f32Inf, r32Inf)
	}
	r64Inf := fcInfNaN.FloatRank(64, ir.FloatNaN, 0, max64NaN)
	f64Inf, _ := ir.RankToFloat64(r64Inf, ir.FloatNaN)
	if math.IsNaN(f64Inf) || f64Inf != math.MaxFloat64 {
		t.Fatalf("f64 +Inf under FloatNaN clamped to %v (rank %d), want +MaxFloat64", f64Inf, r64Inf)
	}
}

func TestAdaptiveReplayActionPeekSkipAndUnbalancedGuard(t *testing.T) {
	events := []ir.Event{
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.IntEvent(6),
		ir.BoolEvent(false), // non-span primitive inside collection before SpanAction!
		ir.PushSpanEvent(ir.SpanElement, "other"),
		ir.PopSpanEvent(),
		// Action 0: EvChoice(1) mutated from SpanBranch("2") -> EvChoice MUST win!
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.BoolEvent(true),
		ir.ChoiceEvent(1),
		ir.PushSpanEvent(ir.SpanBranch, "2"),
		ir.IntEvent(99),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		// Action 1: empty SpanAction (neither EvChoice nor SpanBranch) -> (0, false, true).
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PopSpanEvent(),
		// Action 2: omitted EvChoice, non-branch child span skipped, multi-digit SpanBranch("14") -> (14, true, true).
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanDraw, "aux"),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanBranch, "14"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		// Action 3..6: malformed SpanBranch tags ("", "00", "1a", overflow) -> (0, false, true).
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, ""),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "00"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "1a"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "18446744073709551616"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		// Action 7: omitted EvChoice, SpanBranch("0") -> (0, true, true).
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "0"),
		ir.IntEvent(7),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	}
	c := NewReplayCursor(events)
	c.EnterSpan(ir.SpanCollection, "")
	if n := c.Int(0, 10, 0); n != 6 {
		t.Fatalf("col len = %d, want 6", n)
	}
	if opIdx, valid, has := c.PeekNextActionOp(); !has || !valid || opIdx != 1 {
		t.Fatalf("Peek 0 (mutated EvChoice) = (%d,%v,%v), want (1,true,true)", opIdx, valid, has)
	}
	if !c.SkipNextActionSpan() {
		t.Fatalf("SkipNextActionSpan 0 failed")
	}
	if opIdx, valid, has := c.PeekNextActionOp(); !has || valid || opIdx != 0 {
		t.Fatalf("Peek 1 (empty) = (%d,%v,%v), want (0,false,true)", opIdx, valid, has)
	}
	if !c.SkipNextActionSpan() {
		t.Fatalf("SkipNextActionSpan 1 failed")
	}
	if opIdx, valid, has := c.PeekNextActionOp(); !has || !valid || opIdx != 14 {
		t.Fatalf("Peek 2 (SpanBranch 14) = (%d,%v,%v), want (14,true,true)", opIdx, valid, has)
	}
	if !c.SkipNextActionSpan() {
		t.Fatalf("SkipNextActionSpan 2 failed")
	}
	for badIdx := range 4 {
		if opIdx, valid, has := c.PeekNextActionOp(); !has || valid || opIdx != 0 {
			t.Fatalf("Peek malformed #%d = (%d,%v,%v), want (0,false,true)", badIdx, opIdx, valid, has)
		}
		if !c.SkipNextActionSpan() {
			t.Fatalf("SkipNextActionSpan malformed #%d failed", badIdx)
		}
	}
	if opIdx, valid, has := c.PeekNextActionOp(); !has || !valid || opIdx != 0 {
		t.Fatalf("Peek 7 (SpanBranch 0) = (%d,%v,%v), want (0,true,true)", opIdx, valid, has)
	}
	c.EnterSpan(ir.SpanAction, "")
	c.EnterSpan(ir.SpanBranch, "0")
	if v := c.Int(0, 100, 0); v != 7 {
		t.Fatalf("action 7 Int = %d, want 7", v)
	}
	c.PopSpan()
	c.PopSpan()
	if opIdx, valid, has := c.PeekNextActionOp(); has || valid || opIdx != 0 {
		t.Fatalf("Peek past end = (%d,%v,%v), want (0,false,false)", opIdx, valid, has)
	}
	if c.SkipNextActionSpan() {
		t.Fatalf("SkipNextActionSpan past end returned true")
	}
	c.PopSpan()

	// Unbalanced PopSpan input falls back to safe inactive cursor.
	unbal := []ir.Event{ir.PopSpanEvent(), ir.IntEvent(10)}
	uc := NewReplayCursor(unbal)
	if v := uc.Int(0, 100, 3); v != 3 {
		t.Fatalf("unbalanced cursor Int = %d, want default 3", v)
	}
	if _, valid, has := uc.PeekNextActionOp(); has || valid {
		t.Fatalf("inactive cursor PeekNextActionOp returned (%v,%v)", valid, has)
	}
	if uc.SkipNextActionSpan() {
		t.Fatalf("inactive cursor SkipNextActionSpan returned true")
	}
	uc.EnterSpan(ir.SpanDraw, "x")
	uc.PopSpan()

	skipEv := []ir.Event{
		ir.PushSpanEvent(ir.SpanDraw, "inner"),
		ir.IntEvent(999),
		ir.PopSpanEvent(),
		ir.IntEvent(11),
	}
	sc := NewReplayCursor(skipEv)
	sc.EnterSpan(ir.SpanDraw, "missing")
	sc.PopSpan()
	if v := sc.Int(0, 100, 0); v != 11 {
		t.Fatalf("nextPrimitive after missing span = %d, want 11", v)
	}

	openEv := []ir.Event{
		ir.PushSpanEvent(ir.SpanDraw, "prefix"),
		ir.IntEvent(33),
	}
	oc := NewReplayCursor(openEv)
	oc.EnterSpan(ir.SpanDraw, "prefix")
	if v := oc.Int(0, 100, 0); v != 33 {
		t.Fatalf("open prefix span Int = %d, want 33", v)
	}
	oc.PopSpan()

	rng := rand.New(rand.NewPCG(1, 2))
	ts := NewTargetScheduler(TargetConfig{})
	ts.RecordTrial(rng, 0, 10, Tape{Events: []ir.Event{ir.IntEvent(1)}}, nil)
	ts.RecordTrial(rng, 0, 10, Tape{Events: []ir.Event{ir.IntEvent(1)}}, map[string]float64{"x": math.NaN()})
	if ts.HasTargets() || ts.BestTargets() != nil || ts.Labels() != nil || ts.Elites("x") != nil {
		t.Fatalf("all-NaN RecordTrial polluted TargetScheduler")
	}

	if _, ok := DecodeSubsliceIndices(nil, ir.SpanNode{Kind: ir.SpanDraw}, SubsliceMeta(5, 0, 5)); ok {
		t.Fatalf("DecodeSubsliceIndices accepted non-SpanSubslice")
	}
	if _, ok := DecodeSubsliceIndices([]ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()},
		ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 2}, SubsliceMeta(5, 0, 3)); ok {
		t.Fatalf("DecodeSubsliceIndices accepted missing length EvInt")
	}
	if _, ok := DecodeSubsliceIndices([]ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(4), ir.PopSpanEvent()},
		ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 3}, SubsliceMeta(5, 1, 3)); ok {
		t.Fatalf("DecodeSubsliceIndices accepted k > maxL")
	}
	if _, ok := DecodeSubsliceIndices([]ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent((int64(1) << 32) + 2), ir.PopSpanEvent()},
		ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 3}, SubsliceMeta(5, 1, 3)); ok {
		t.Fatalf("DecodeSubsliceIndices accepted 32-bit truncating int64 length")
	}
	if _, ok := DecodeSubsliceIndices([]ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(1), ir.IntEvent(0), ir.PopSpanEvent()},
		ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 4}, SubsliceMeta(5, 0, 3)); ok {
		t.Fatalf("DecodeSubsliceIndices accepted non-EvBool skip-coin")
	}
	badStr := NewReplayCursor([]ir.Event{{Kind: ir.EvRunes, StrVal: "\xff\xfe"}})
	gotGood := badStr.Runes(1, 5, ir.ASCIIAlphabet())
	if !utf8.ValidString(gotGood) || gotGood != "aa" {
		t.Fatalf("bad UTF-8 Runes replay = %q, want \"aa\"", gotGood)
	}
}
