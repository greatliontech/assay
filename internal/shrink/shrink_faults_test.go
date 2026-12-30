package shrink

import (
	"bytes"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
)

var _ choicetree.HintSource = (*ReplayCursor)(nil)

// Adaptive replay isolation/clamping fault matrix and negative controls.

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
	if c.IsActive() {
		t.Fatalf("switched SpanBranch(\"0\") IsActive() = true, want false")
	}
	if v := c.Int(0, 100, 5); v != 5 {
		t.Fatalf("switched arm Int = %d, want shrink target 5", v)
	}
	if b := c.Bool(); b {
		t.Fatalf("switched arm Bool = true, want false")
	}
	c.EnterSpan(ir.SpanDraw, "nested")
	if c.IsActive() {
		t.Fatalf("nested child under switched SpanBranch IsActive() = true, want false")
	}
	if u := c.Uint(10, 50, 10); u != 10 {
		t.Fatalf("nested inactive Uint = %d, want 10", u)
	}
	c.PopSpan()
	c.PopSpan()
	if !c.IsActive() {
		t.Fatalf("after popping switched SpanBranch IsActive() = false, want true")
	}

	// Sibling SpanDraw("after") MUST still read 42!
	c.EnterSpan(ir.SpanDraw, "after")
	if !c.IsActive() {
		t.Fatalf("matched sibling SpanDraw(\"after\") IsActive() = false, want true")
	}
	if v := c.Int(0, 100, 0); v != 42 {
		t.Fatalf("sibling after switched SpanBranch = %d, want 42", v)
	}
	if extra := c.Int(10, 20, 12); extra != 12 {
		t.Fatalf("missing choice inside sibling = %d, want 12", extra)
	}
	c.PopSpan()
	// Extra PopSpan at root MUST preserve the implicit SpanRoot frame on c.stack!
	c.PopSpan()
	if !c.IsActive() || c.Int(0, 100, 17) != 17 {
		t.Fatalf("extra PopSpan at root corrupted SpanRoot frame")
	}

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
	// Depth-16 / 1-eligible omitted EvChoice followed by sibling EvChoice:
	// HintChoice and Choice recover arm index from unconsumed direct-child SpanBranch
	// canonical decimal tag without consuming SpanBranch or stealing sibling EvChoice(2).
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
	if hintArm, hasHint := cd.HintChoice([]uint32{1, 1, 1}); !hasHint || hintArm != 0 {
		t.Fatalf("HintChoice on SpanBranch(\"0\") = (%d,%v), want (0,true)", hintArm, hasHint)
	}
	if arm1, ok := cd.Choice([]uint32{1, 1, 1}); !ok || arm1 != 0 {
		t.Fatalf("Choice before unconsumed SpanBranch(\"0\") = (%d,%v), want (0,true)", arm1, ok)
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

	// SpanBranch("2") tag recovery with positive weight (1 -> >=2 transition), downward clamping
	// when arm 2 weight becomes 0, upward fallback to firstPos when <=2 weights are 0, non-SpanBranch
	// child span skipping, >=2 -> 1 positive-weight transition, inactive frame guard, and malformed
	// SpanBranch("not-an-int") returning ok==false without stealing sibling EvChoice(2).
	omittedArm2 := []ir.Event{
		ir.PushSpanEvent(ir.SpanDraw, "skip_me"),
		ir.IntEvent(99),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanBranch, "2"),
		ir.IntEvent(77),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanDraw, "tail"),
		ir.IntEvent(33),
		ir.PopSpanEvent(),
	}
	cRecPos := NewReplayCursor(omittedArm2)
	if arm, ok := cRecPos.Choice([]uint32{1, 1, 5}); !ok || arm != 2 {
		t.Fatalf("1 -> >=2 transition Choice on SpanBranch(\"2\") = (%d,%v), want (2,true)", arm, ok)
	}
	cRecPos.EnterSpan(ir.SpanBranch, "2")
	if !cRecPos.IsActive() || cRecPos.Int(0, 100, 0) != 77 {
		t.Fatalf("SpanBranch(\"2\") did not remain unconsumed and active after tag recovery")
	}
	cRecPos.PopSpan()
	cRecPos.EnterSpan(ir.SpanDraw, "tail")
	if cRecPos.Int(0, 100, 0) != 33 {
		t.Fatalf("trailing sibling after SpanBranch(\"2\") recovery desynced")
	}
	cRecPos.PopSpan()

	cRecClampDown := NewReplayCursor(omittedArm2)
	if arm, ok := cRecClampDown.HintChoice([]uint32{1, 5, 0}); !ok || arm != 1 {
		t.Fatalf("HintChoice downward clamp on SpanBranch(\"2\") = (%d,%v), want (1,true)", arm, ok)
	}
	cRecClampDown.EnterSpan(ir.SpanBranch, "1")
	if cRecClampDown.IsActive() {
		t.Fatalf("clamped-away SpanBranch(\"1\") vs recorded \"2\" unexpectedly active")
	}
	if _, ok := cRecClampDown.HintChoice([]uint32{1, 1, 1}); ok {
		t.Fatalf("HintChoice on inactive replay frame returned ok=true")
	}
	cRecClampDown.PopSpan()
	cRecClampDown.EnterSpan(ir.SpanDraw, "tail")
	if cRecClampDown.Int(0, 100, 0) != 33 {
		t.Fatalf("trailing sibling after clamped SpanBranch(\"2\") desynced")
	}
	cRecClampDown.PopSpan()

	cRecClampFirst := NewReplayCursor(omittedArm2)
	if arm, ok := cRecClampFirst.HintChoice([]uint32{0, 0, 0, 5, 1}); !ok || arm != 3 {
		t.Fatalf("HintChoice firstPos fallback on SpanBranch(\"2\") = (%d,%v), want (3,true)", arm, ok)
	}

	// >= 2 -> 1 positive-weight transition: recorded EvChoice(2) + SpanBranch("2") replayed
	// when only arm 2 has positive weight consumes 0 events in Choice and enters SpanBranch("2").
	cTwoToOne := NewReplayCursor([]ir.Event{
		ir.ChoiceEvent(2),
		ir.PushSpanEvent(ir.SpanBranch, "2"),
		ir.IntEvent(77),
		ir.PopSpanEvent(),
	})
	if arm, ok := cTwoToOne.Choice([]uint32{0, 0, 5}); !ok || arm != 2 {
		t.Fatalf(">=2 -> 1 transition Choice = (%d,%v), want (2,true)", arm, ok)
	}
	cTwoToOne.EnterSpan(ir.SpanBranch, "2")
	if !cTwoToOne.IsActive() || cTwoToOne.Int(0, 100, 0) != 77 {
		t.Fatalf(">=2 -> 1 transition lost SpanBranch(\"2\") payload")
	}
	cTwoToOne.PopSpan()

	// Malformed SpanBranch("not-an-int") MUST stop scan and return (0, false) without stealing sibling EvChoice(2).
	cMalformedBr := NewReplayCursor([]ir.Event{
		ir.PushSpanEvent(ir.SpanBranch, "not-an-int"),
		ir.IntEvent(11),
		ir.PopSpanEvent(),
		ir.ChoiceEvent(2),
		ir.PushSpanEvent(ir.SpanBranch, "2"),
		ir.IntEvent(22),
		ir.PopSpanEvent(),
	})
	if arm, ok := cMalformedBr.HintChoice([]uint32{1, 1, 1}); ok || arm != 0 {
		t.Fatalf("HintChoice on malformed SpanBranch(\"not-an-int\") = (%d,%v), want (0,false)", arm, ok)
	}
	if arm1, ok := cMalformedBr.Choice([]uint32{0, 5, 1}); !ok || arm1 != 1 {
		t.Fatalf("Choice on malformed SpanBranch(\"not-an-int\") = (%d,%v), want firstPos (1,true)", arm1, ok)
	}
	cMalformedBr.EnterSpan(ir.SpanBranch, "1")
	if cMalformedBr.IsActive() {
		t.Fatalf("EnterSpan on malformed SpanBranch(\"not-an-int\") unexpectedly active")
	}
	cMalformedBr.PopSpan()
	if arm2, ok := cMalformedBr.Choice([]uint32{1, 1, 1}); !ok || arm2 != 2 {
		t.Fatalf("sibling Choice after malformed SpanBranch = (%d,%v), want (2,true)", arm2, ok)
	}
	cMalformedBr.EnterSpan(ir.SpanBranch, "2")
	if v2 := cMalformedBr.Int(0, 100, 0); v2 != 22 {
		t.Fatalf("sibling SpanBranch(\"2\") after malformed SpanBranch = %d, want 22", v2)
	}
	cMalformedBr.PopSpan()

	// Unconsumed primitive and closed non-SpanBranch sibling before EvChoice-omitted SpanBranch("2"):
	// HintChoice and Choice MUST recover (2, true) while leaving top.pos unadvanced at start so
	// subsequent primitive and sibling span draws before EnterSpan(SpanBranch, "2") still replay.
	prefixedOmitted := []ir.Event{
		ir.IntEvent(42),
		ir.PushSpanEvent(ir.SpanDraw, "pre"),
		ir.IntEvent(99),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanBranch, "2"),
		ir.IntEvent(77),
		ir.PopSpanEvent(),
	}
	for _, useChoice := range []bool{false, true} {
		cp := NewReplayCursor(prefixedOmitted)
		var (
			arm uint64
			ok  bool
		)
		if useChoice {
			arm, ok = cp.Choice([]uint32{1, 1, 5})
		} else {
			arm, ok = cp.HintChoice([]uint32{1, 1, 5})
		}
		if !ok || arm != 2 {
			t.Fatalf("prefixed SpanBranch(\"2\") recovery (useChoice=%v) = (%d,%v), want (2,true)", useChoice, arm, ok)
		}
		if v := cp.Int(0, 100, 0); v != 42 {
			t.Fatalf("prefixed Int after SpanBranch(\"2\") recovery (useChoice=%v) = %d, want 42", useChoice, v)
		}
		cp.EnterSpan(ir.SpanDraw, "pre")
		if !cp.IsActive() || cp.Int(0, 100, 0) != 99 {
			t.Fatalf("prefixed SpanDraw(\"pre\") after SpanBranch(\"2\") recovery (useChoice=%v) lost payload", useChoice)
		}
		cp.PopSpan()
		cp.EnterSpan(ir.SpanBranch, "2")
		if !cp.IsActive() || cp.Int(0, 100, 0) != 77 {
			t.Fatalf("SpanBranch(\"2\") after prefixed draws (useChoice=%v) lost payload", useChoice)
		}
		cp.PopSpan()
	}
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
	if arm, ok := singCursor.HintChoice(nil); ok || arm != 0 {
		t.Fatalf("nil-weights HintChoice = (%d,%v), want (0,false)", arm, ok)
	}
	if arm, ok := singCursor.HintChoice([]uint32{0, 0}); ok || arm != 0 {
		t.Fatalf("zero-weights HintChoice = (%d,%v), want (0,false)", arm, ok)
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
		// Non-matching SpanElement containing a nested untagged SpanAction MUST be skipped as a whole subtree
		// (never descending into nested subtrees to steal nested GenPlan SpanActions!).
		ir.PushSpanEvent(ir.SpanElement, "other"),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.ChoiceEvent(77),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		// Non-empty-tagged SpanAction (even wrapping a nested untagged SpanAction) MUST be skipped as a whole subtree
		// in lockstep with EnterSpan(ir.SpanAction, "").
		ir.PushSpanEvent(ir.SpanAction, "tagged"),
		ir.PushSpanEvent(ir.SpanBranch, "9"),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.ChoiceEvent(88),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		// Action 0: EvChoice(1) mutated from SpanBranch("2") -> EvChoice MUST win,
		// and SkipNextActionSpan MUST skip the entire subtree (both inner primitives/branches and direct/nested SpanActions)!
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.BoolEvent(true),
		ir.ChoiceEvent(1),
		ir.PushSpanEvent(ir.SpanBranch, "2"),
		ir.IntEvent(99),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.ChoiceEvent(55),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.ChoiceEvent(56),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		// Action 1: empty SpanAction (neither EvChoice nor SpanBranch) followed by a sibling EvChoice
		// inside SpanCollection -> MUST stay bounded to Action 1's bodyEnd and report (0, false, true).
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PopSpanEvent(),
		ir.ChoiceEvent(91),
		// Action 2: omitted EvChoice, non-branch child span containing inner decoy EvChoice+SpanBranch MUST be skipped,
		// and SpanBranch("19") containing inner input EvChoice MUST win over inner/trailing EvChoices -> (19, true, true).
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanDraw, "aux"),
		ir.ChoiceEvent(55),
		ir.PushSpanEvent(ir.SpanBranch, "5"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanBranch, "19"),
		ir.ChoiceEvent(66),
		ir.PopSpanEvent(),
		ir.ChoiceEvent(44),
		ir.PopSpanEvent(),
		// Valid inclusive boundary SpanBranch tags: "9", "10", "18446744073709551615" (math.MaxUint64).
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "9"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "10"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "18446744073709551615"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		// Malformed SpanBranch tags ("", "00", "01", "/1", ":1", "1/", "1:", "1a", "18446744073709551616", "18446744073709551620") -> (0, false, true).
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, ""),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "00"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "01"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "/1"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, ":1"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "1/"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "1:"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "1a"),
		ir.ChoiceEvent(7),
		ir.PopSpanEvent(),
		ir.ChoiceEvent(8),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "18446744073709551616"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "18446744073709551620"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		// Final Action inside SpanCollection: omitted EvChoice, SpanBranch("0") -> (0, true, true).
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "0"),
		ir.IntEvent(7),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(), // closes outer SpanCollection
		// Outer trailing siblings after SpanCollection MUST NOT leak across top.bodyEnd!
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "3"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanDraw, "outer-after"),
		ir.IntEvent(123),
		ir.PopSpanEvent(),
	}
	c := NewReplayCursor(events)
	if !c.IsActive() {
		t.Fatalf("balanced root cursor IsActive() = false, want true")
	}
	c.EnterSpan(ir.SpanCollection, "")
	if !c.IsActive() {
		t.Fatalf("matched SpanCollection IsActive() = false, want true")
	}
	if n := c.Int(0, 10, 0); n != 6 {
		t.Fatalf("col len = %d, want 6", n)
	}
	// PeekNextActionOp MUST be non-advancing and idempotent (leaving preceding BoolEvent(false) readable).
	if opIdx, valid, has := c.PeekNextActionOp(); !has || !valid || opIdx != 1 {
		t.Fatalf("Peek 0 first = (%d,%v,%v), want (1,true,true)", opIdx, valid, has)
	}
	if b, ok := c.HintBool(); !ok || b {
		t.Fatalf("HintBool after PeekNextActionOp = (%v,%v), want (false,true)", b, ok)
	}
	if opIdx, valid, has := c.PeekNextActionOp(); !has || !valid || opIdx != 1 {
		t.Fatalf("Peek 0 second (mutated EvChoice) = (%d,%v,%v), want (1,true,true)", opIdx, valid, has)
	}
	if !c.SkipNextActionSpan() {
		t.Fatalf("SkipNextActionSpan 0 failed")
	}
	if b, ok := c.HintBool(); ok || b {
		t.Fatalf("SkipNextActionSpan 0 leaked inner Action 0 BoolEvent: (%v,%v)", b, ok)
	}
	if opIdx, valid, has := c.PeekNextActionOp(); !has || valid || opIdx != 0 {
		t.Fatalf("Peek 1 (empty) = (%d,%v,%v), want (0,false,true)", opIdx, valid, has)
	}
	if !c.SkipNextActionSpan() {
		t.Fatalf("SkipNextActionSpan 1 failed")
	}
	if opIdx, valid, has := c.PeekNextActionOp(); !has || !valid || opIdx != 19 {
		t.Fatalf("Peek 2 (SpanBranch 19) = (%d,%v,%v), want (19,true,true)", opIdx, valid, has)
	}
	if !c.SkipNextActionSpan() {
		t.Fatalf("SkipNextActionSpan 2 failed")
	}
	for _, wantOp := range []uint64{9, 10, math.MaxUint64} {
		if opIdx, valid, has := c.PeekNextActionOp(); !has || !valid || opIdx != wantOp {
			t.Fatalf("Peek boundary %d = (%d,%v,%v), want (%d,true,true)", wantOp, opIdx, valid, has, wantOp)
		}
		if !c.SkipNextActionSpan() {
			t.Fatalf("SkipNextActionSpan boundary %d failed", wantOp)
		}
	}
	for badIdx := range 10 {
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
	if !c.IsActive() {
		t.Fatalf("exhausted active SpanCollection IsActive() = false, want true")
	}
	if c.SkipNextActionSpan() {
		t.Fatalf("SkipNextActionSpan past end returned true")
	}
	c.EnterSpan(ir.SpanDraw, "outer-after")
	if c.IsActive() {
		t.Fatalf("EnterSpan inside exhausted SpanCollection escaped top.bodyEnd into outer sibling")
	}
	c.PopSpan()
	c.PopSpan() // exits SpanCollection back to SpanRoot
	if opIdx, valid, has := c.PeekNextActionOp(); !has || !valid || opIdx != 3 {
		t.Fatalf("root trailing PeekNextActionOp = (%d,%v,%v), want (3,true,true)", opIdx, valid, has)
	}
	if !c.SkipNextActionSpan() {
		t.Fatalf("root trailing SkipNextActionSpan failed")
	}
	c.EnterSpan(ir.SpanDraw, "outer-after")
	if !c.IsActive() || c.Int(0, 200, 0) != 123 {
		t.Fatalf("root trailing SpanDraw(\"outer-after\") not readable after PopSpan")
	}
	c.PopSpan()

	// Nil and empty event slices initialize a balanced active root cursor.
	for _, emptyEv := range [][]ir.Event{nil, {}} {
		ec := NewReplayCursor(emptyEv)
		if !ec.IsActive() {
			t.Fatalf("empty balanced root cursor IsActive() = false, want true")
		}
		if opIdx, valid, has := ec.PeekNextActionOp(); has || valid || opIdx != 0 {
			t.Fatalf("empty cursor PeekNextActionOp = (%d,%v,%v), want (0,false,false)", opIdx, valid, has)
		}
		if ec.SkipNextActionSpan() {
			t.Fatalf("empty cursor SkipNextActionSpan returned true")
		}
		ec.EnterSpan(ir.SpanDraw, "x")
		if ec.IsActive() {
			t.Fatalf("empty cursor missing child IsActive() = true, want false")
		}
		ec.PopSpan()
		if !ec.IsActive() {
			t.Fatalf("empty cursor after PopSpan IsActive() = false, want true")
		}
	}

	// Unbalanced PopSpan input falls back to safe inactive cursor.
	unbal := []ir.Event{ir.PopSpanEvent(), ir.IntEvent(10)}
	uc := NewReplayCursor(unbal)
	if uc.IsActive() {
		t.Fatalf("unbalanced root cursor IsActive() = true, want false")
	}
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
	if uc.IsActive() {
		t.Fatalf("child under inactive parent IsActive() = true, want false")
	}
	uc.PopSpan()

	skipEv := []ir.Event{
		ir.PushSpanEvent(ir.SpanDraw, "inner"),
		ir.PushSpanEvent(ir.SpanDraw, "missing"),
		ir.IntEvent(888),
		ir.PopSpanEvent(),
		ir.IntEvent(999),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanDraw, "later"),
		ir.IntEvent(777),
		ir.PopSpanEvent(),
		ir.IntEvent(11),
	}
	sc := NewReplayCursor(skipEv)
	sc.EnterSpan(ir.SpanDraw, "missing")
	if sc.IsActive() {
		t.Fatalf("unmatched direct-child EnterSpan stole nested grandchild IsActive() = true, want false")
	}
	sc.PopSpan()
	if !sc.IsActive() {
		t.Fatalf("after PopSpan of unmatched child IsActive() = false, want true")
	}
	// Neither unmatched EnterSpan(SpanDraw, "missing") nor unmatched EnterSpan(SpanBranch, "0")
	// may consume non-matching sibling SpanDraw("inner").
	sc.EnterSpan(ir.SpanBranch, "0")
	if sc.IsActive() {
		t.Fatalf("unmatched SpanBranch IsActive() = true, want false")
	}
	sc.PopSpan()
	sc.EnterSpan(ir.SpanDraw, "inner")
	if !sc.IsActive() || sc.Int(0, 2000, 0) != 999 {
		t.Fatalf("unmatched EnterSpan consumed SpanDraw(\"inner\")")
	}
	sc.PopSpan()
	if v := sc.Int(0, 100, 0); v != 11 {
		t.Fatalf("nextPrimitive after SpanDraw(\"inner\") = %d, want 11", v)
	}

	// Non-SpanBranch EnterSpan skips non-matching direct-child SpanDraw("inner")
	// to match subsequent sibling SpanDraw("later").
	scLater := NewReplayCursor(skipEv)
	scLater.EnterSpan(ir.SpanDraw, "later")
	if !scLater.IsActive() || scLater.Int(0, 2000, 0) != 777 {
		t.Fatalf("EnterSpan(SpanDraw, \"later\") failed to skip non-matching sibling")
	}
	scLater.PopSpan()
	if v := scLater.Int(0, 100, 0); v != 11 {
		t.Fatalf("nextPrimitive after SpanDraw(\"later\") = %d, want 11", v)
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

	openAct := NewReplayCursor([]ir.Event{
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.BoolEvent(true),
	})
	if opIdx, valid, has := openAct.PeekNextActionOp(); !has || valid || opIdx != 0 {
		t.Fatalf("open prefix SpanAction PeekNextActionOp = (%d,%v,%v), want (0,false,true)", opIdx, valid, has)
	}
	if !openAct.SkipNextActionSpan() {
		t.Fatalf("open prefix SpanAction SkipNextActionSpan returned false")
	}
	if opIdx, valid, has := openAct.PeekNextActionOp(); has || valid || opIdx != 0 {
		t.Fatalf("open prefix SpanAction post-skip PeekNextActionOp = (%d,%v,%v), want (0,false,false)", opIdx, valid, has)
	}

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
	for _, badSpan := range []struct {
		name string
		evs  []ir.Event
		sp   ir.SpanNode
		meta EventMeta
	}{
		{"nil events with End=4", nil, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 4}, SubsliceMeta(5, 0, 3)},
		{"nil events with zero SpanNode", nil, ir.SpanNode{Kind: ir.SpanSubslice}, SubsliceMeta(5, 2, 2)},
		{"mismatched SpanNode.Kind on valid SpanSubslice events", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanDraw, Start: 0, End: 2}, SubsliceMeta(5, 0, 0)},
		{"negative Start", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: -1, End: 2}, SubsliceMeta(5, 0, 0)},
		{"inverted Start > End", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 1, End: 0}, SubsliceMeta(5, 0, 0)},
		{"Start >= end on closed 1-event span", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, "")}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 1}, SubsliceMeta(5, 0, 0)},
		{"Start == end on open boundary span", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, "")}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 1, End: 1, Open: true}, SubsliceMeta(5, 0, 0)},
		{"non-PushSpan carrying SpanSubslice kind at Start", []ir.Event{{Kind: ir.EvBool, SpanKind: ir.SpanSubslice}, ir.BoolEvent(false), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 3}, SubsliceMeta(5, 1, 1)},
		{"wrong SpanKind at Start", []ir.Event{ir.PushSpanEvent(ir.SpanDraw, ""), ir.BoolEvent(false), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 3}, SubsliceMeta(5, 1, 1)},
		{"open variable span truncated before length EvInt", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, "")}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 1, Open: true}, SubsliceMeta(5, 1, 3)},
		{"closed span missing PopSpan at End-1", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.BoolEvent(false), ir.BoolEvent(false)}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 3}, SubsliceMeta(5, 1, 1)},
		{"negative minLen in SubsliceMeta", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 2}, SubsliceMeta(5, -3, 2)},
		{"negative maxLen with minLen==0 in SubsliceMeta", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 2}, SubsliceMeta(5, 0, -1)},
		{"negative subN in SubsliceMeta", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 2}, SubsliceMeta(-5, 0, 0)},
		{"mismatched PermSliceMeta kind", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 2}, PermSliceMeta(5, 0, 0)},
		{"mismatched IntMeta kind", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 2}, IntMeta(0, 0, 5)},
		{"mismatched 32-bit wrapping UintMeta", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 2}, UintMeta((uint64(1)<<32)+1, (uint64(1)<<32)+2, (uint64(1)<<32)+5)},
		{"zero EventMeta", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 2}, EventMeta{}},
		{"RecursiveMeta carrying positive lo", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 2}, RecursiveMeta(5)},
		{"length k < minL", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(0), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 3}, SubsliceMeta(5, 1, 3)},
		{"non-EvInt length header", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.BoolEvent(false), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 3}, SubsliceMeta(5, 0, 3)},
		{"closed fixed span missing required skip-coins", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 2}, SubsliceMeta(3, 1, 1)},
		{"closed variable span missing required skip-coins after skip", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(2), ir.BoolEvent(true), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 4}, SubsliceMeta(5, 1, 4)},
		{"closed variable span missing required skip-coins after take", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(2), ir.BoolEvent(false), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 4}, SubsliceMeta(4, 1, 3)},
		{"closed fixed k==0 with trailing extra Bool", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.BoolEvent(false), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 3}, SubsliceMeta(3, 0, 0)},
		{"closed variable k==0 with trailing extra Bool", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(0), ir.BoolEvent(false), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 4}, SubsliceMeta(3, 0, 2)},
		{"open variable k==0 with trailing extra Bool", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(0), ir.BoolEvent(false)}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 3, Open: true}, SubsliceMeta(3, 0, 2)},
		{"closed fixed k==0 with nested child span", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PushSpanEvent(ir.SpanDraw, "x"), ir.PopSpanEvent(), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 4}, SubsliceMeta(2, 0, 0)},
		{"open fixed k==0 with nested child span", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PushSpanEvent(ir.SpanDraw, "x"), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 3, Open: true}, SubsliceMeta(2, 0, 0)},
		{"closed k>0 with trailing extra Bool after rem==0", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.BoolEvent(false), ir.BoolEvent(true), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 4}, SubsliceMeta(3, 1, 1)},
		{"open k>0 with trailing extra Bool after rem==0", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.BoolEvent(false), ir.BoolEvent(true)}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 3, Open: true}, SubsliceMeta(3, 1, 1)},
		{"closed k>0 with trailing extra Bool after avail==rem", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.BoolEvent(true), ir.BoolEvent(false), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 4}, SubsliceMeta(3, 2, 2)},
		{"open k>0 with trailing extra Bool after avail==rem", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.BoolEvent(true), ir.BoolEvent(false)}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 3, Open: true}, SubsliceMeta(3, 2, 2)},
		{"closed k==subN with nested child span", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PushSpanEvent(ir.SpanDraw, "x"), ir.PopSpanEvent(), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 4}, SubsliceMeta(2, 2, 2)},
		{"closed k>0 with nested child span after valid coins", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.BoolEvent(false), ir.PushSpanEvent(ir.SpanDraw, "x"), ir.PopSpanEvent(), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 5}, SubsliceMeta(3, 1, 1)},
		{"open k>0 with nested child span after valid coins", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.BoolEvent(false), ir.PushSpanEvent(ir.SpanDraw, "x"), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 4, Open: true}, SubsliceMeta(3, 1, 1)},
		{"open k>0 with non-EvBool coin", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(0)}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 2, Open: true}, SubsliceMeta(3, 1, 1)},
	} {
		if got, ok := DecodeSubsliceIndices(badSpan.evs, badSpan.sp, badSpan.meta); ok || got != nil {
			t.Fatalf("DecodeSubsliceIndices(%s) = (%v, %v), want (nil, false)", badSpan.name, got, ok)
		}
	}
	// Paired open SpanSubslice positive controls: truncated prefix with fewer than required
	// skip-coins (and k == 0 open prefix) decodes cleanly when sp.Open == true.
	for _, openSub := range []struct {
		name string
		evs  []ir.Event
		sp   ir.SpanNode
		meta EventMeta
		want []int
	}{
		{
			name: "open fixed truncated after 1 skip coin",
			evs:  []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.BoolEvent(true)},
			sp:   ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 2, Open: true},
			meta: SubsliceMeta(5, 3, 3),
			want: []int{1, 2, 3},
		},
		{
			name: "open variable truncated with 0 coins",
			evs:  []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(2)},
			sp:   ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 2, Open: true},
			meta: SubsliceMeta(6, 0, 4),
			want: []int{0, 1},
		},
		{
			name: "open variable k==0",
			evs:  []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(0)},
			sp:   ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: 2, Open: true},
			meta: SubsliceMeta(6, 0, 4),
			want: []int{},
		},
	} {
		got, ok := DecodeSubsliceIndices(openSub.evs, openSub.sp, openSub.meta)
		if !ok || got == nil || !slices.Equal(got, openSub.want) {
			t.Fatalf("DecodeSubsliceIndices(%s) = (%#v, %v), want (%#v, true)", openSub.name, got, ok, openSub.want)
		}
	}
	if IntMeta(99, 100, 99).GenID() != 0 || (EventMeta{}).GenID() != 0 || RecursiveMeta(42).GenID() != 42 {
		t.Fatalf("GenID kind guard failed")
	}
	// Inclusive math.MaxInt upper-bound positive control for SubsliceMeta / EncodeSubsliceSpan / DecodeSubsliceIndices.
	maxSubMeta := SubsliceMeta(math.MaxInt, 0, 2)
	maxSubEv, _ := EncodeSubsliceSpan("", maxSubMeta, []int{0, 1}, false)
	if len(maxSubEv) != 5 {
		t.Fatalf("EncodeSubsliceSpan(subN=math.MaxInt, [0,1]) len=%d, want 5", len(maxSubEv))
	}
	maxSubNodes, maxSubBal := ir.BuildSpanTree(maxSubEv)
	if !maxSubBal {
		t.Fatalf("EncodeSubsliceSpan(subN=math.MaxInt) unbalanced")
	}
	if gotMaxSub, ok := DecodeSubsliceIndices(maxSubEv, maxSubNodes[1], maxSubMeta); !ok || len(gotMaxSub) != 2 || gotMaxSub[0] != 0 || gotMaxSub[1] != 1 {
		t.Fatalf("DecodeSubsliceIndices(subN=math.MaxInt) = (%v, %v), want ([0 1], true)", gotMaxSub, ok)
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
	for _, bad := range []struct {
		name string
		meta EventMeta
		idxs []int
	}{
		{"zero EventMeta", EventMeta{}, nil},
		{"RecursiveMeta", RecursiveMeta(5), nil},
		{"mismatched IntMeta", IntMeta(0, 2, 5), nil},
		{"mismatched 32-bit wrapping UintMeta", UintMeta((uint64(1)<<32)+1, (uint64(1)<<32)+2, (uint64(1)<<32)+5), []int{0}},
		{"subN == 0", SubsliceMeta(0, 0, 0), nil},
		{"negative subN", SubsliceMeta(-4, 0, 0), nil},
		{"negative minLen via SubsliceMeta", SubsliceMeta(5, -3, 2), nil},
		{"negative maxLen with minLen==0 via SubsliceMeta", SubsliceMeta(5, 0, -1), nil},
		{"minL > maxL", SubsliceMeta(5, 3, 2), []int{0, 1}},
		{"k < minL", SubsliceMeta(5, 2, 4), []int{0}},
		{"k > maxL", SubsliceMeta(5, 1, 2), []int{0, 1, 2}},
		{"maxL > subN", SubsliceMeta(2, 1, 3), []int{0}},
		{"negative index", SubsliceMeta(5, 1, 3), []int{-1}},
		{"index >= subN", SubsliceMeta(5, 1, 3), []int{1, 5}},
		{"duplicate index", SubsliceMeta(5, 2, 3), []int{1, 1}},
		{"unsorted indices", SubsliceMeta(5, 2, 3), []int{2, 1}},
	} {
		panicked := false
		func() {
			defer func() {
				if recover() != nil {
					panicked = true
				}
			}()
			_, _ = EncodeSubsliceSpan("", bad.meta, bad.idxs, false)
		}()
		if !panicked {
			t.Fatalf("EncodeSubsliceSpan(%s: %v) did not panic", bad.name, bad.idxs)
		}
	}

	// Complete DecodePermSliceIndices and EncodePermSliceSpan negative fault matrix (plus open prefix control).
	if _, ok := DecodePermSliceIndices(nil, ir.SpanNode{Kind: ir.SpanDraw}, PermSliceMeta(5, 0, 5)); ok {
		t.Fatalf("DecodePermSliceIndices accepted non-SpanPermSlice")
	}
	for _, badPS := range []struct {
		name string
		evs  []ir.Event
		sp   ir.SpanNode
		meta EventMeta
	}{
		{"nil events with End=4", nil, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 4}, PermSliceMeta(5, 0, 3)},
		{"nil events with zero SpanNode", nil, ir.SpanNode{Kind: ir.SpanPermSlice}, PermSliceMeta(5, 2, 2)},
		{"negative Start", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: -1, End: 2}, PermSliceMeta(5, 0, 0)},
		{"Start >= end on closed 1-event span", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, "")}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 1}, PermSliceMeta(5, 0, 0)},
		{"Start == end on open boundary span", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, "")}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 1, End: 1, Open: true}, PermSliceMeta(5, 0, 0)},
		{"non-PushSpan carrying SpanPermSlice kind at Start", []ir.Event{{Kind: ir.EvBool, SpanKind: ir.SpanPermSlice}, ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 2}, PermSliceMeta(5, 1, 1)},
		{"wrong SpanKind at Start", []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(0), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 3}, PermSliceMeta(5, 1, 1)},
		{"open variable span truncated before length EvInt", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, "")}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 1, Open: true}, PermSliceMeta(5, 1, 3)},
		{"closed span missing PopSpan at End-1", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(0)}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 2}, PermSliceMeta(5, 1, 1)},
		{"negative minLen in PermSliceMeta", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 2}, PermSliceMeta(5, -3, 2)},
		{"negative maxLen with minLen==0 in PermSliceMeta", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 2}, PermSliceMeta(5, 0, -1)},
		{"negative permN in PermSliceMeta", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 2}, PermSliceMeta(-5, 0, 0)},
		{"mismatched SubsliceMeta kind", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 2}, SubsliceMeta(5, 0, 0)},
		{"mismatched IntMeta kind", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 2}, IntMeta(0, 0, 5)},
		{"mismatched 32-bit wrapping UintMeta", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 2}, UintMeta((uint64(1)<<32)+1, (uint64(1)<<32)+2, (uint64(1)<<32)+5)},
		{"zero EventMeta", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 2}, EventMeta{}},
		{"missing variable length EvInt", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 2}, PermSliceMeta(5, 0, 3)},
		{"non-EvInt length header", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.BoolEvent(false), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 3}, PermSliceMeta(5, 0, 3)},
		{"length k < minL", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(0), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 3}, PermSliceMeta(5, 1, 3)},
		{"length k > maxL", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(4), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 3}, PermSliceMeta(5, 1, 3)},
		{"32-bit truncating int64 length", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent((int64(1) << 32) + 2), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 3}, PermSliceMeta(5, 1, 3)},
		{"non-EvInt Lehmer digit", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(1), ir.BoolEvent(false), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 4}, PermSliceMeta(5, 0, 3)},
		{"negative Lehmer digit", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(-1), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 3}, PermSliceMeta(5, 1, 1)},
		{"out-of-bounds Lehmer digit > permN-1-i", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(0), ir.IntEvent(4), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 4}, PermSliceMeta(5, 2, 2)},
		{"32-bit truncating int64 Lehmer digit", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent((int64(1) << 32) + 1), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 3}, PermSliceMeta(5, 1, 1)},
		{"closed span missing Lehmer digit", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(2), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 3}, PermSliceMeta(4, 2, 2)},
		{"closed span trailing extra event when k==permN", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(0), ir.IntEvent(0), ir.IntEvent(0), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 5}, PermSliceMeta(3, 3, 3)},
		{"closed span trailing extra event when k==0", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(0), ir.PopSpanEvent()}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 3}, PermSliceMeta(3, 0, 0)},
		{"open span trailing extra event past wantDigits", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(1), ir.IntEvent(0), ir.IntEvent(0)}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 4, Open: true}, PermSliceMeta(4, 0, 3)},
		{"open span non-EvInt digit", []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.BoolEvent(false)}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 2, Open: true}, PermSliceMeta(4, 2, 2)},
	} {
		if got, ok := DecodePermSliceIndices(badPS.evs, badPS.sp, badPS.meta); ok || got != nil {
			t.Fatalf("DecodePermSliceIndices(%s) = (%v, %v), want (nil, false)", badPS.name, got, ok)
		}
	}
	// Paired open positive control: truncated prefix with < wantDigits digits succeeds when sp.Open == true.
	if gotOpen, okOpen := DecodePermSliceIndices(
		[]ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(2)},
		ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: 2, Open: true},
		PermSliceMeta(4, 2, 2),
	); !okOpen || !slices.Equal(gotOpen, []int{2, 0}) {
		t.Fatalf("DecodePermSliceIndices open truncated prefix = (%v, %v), want ([2 0], true)", gotOpen, okOpen)
	}
	for _, badEnc := range []struct {
		name string
		meta EventMeta
		seq  []int
	}{
		{"zero EventMeta", EventMeta{}, nil},
		{"SubsliceMeta", SubsliceMeta(5, 0, 2), nil},
		{"permN == 0", PermSliceMeta(0, 0, 0), nil},
		{"negative permN", PermSliceMeta(-3, 0, 0), nil},
		{"negative minLen", PermSliceMeta(5, -2, 2), nil},
		{"negative maxLen with minLen==0", PermSliceMeta(5, 0, -1), nil},
		{"minL > maxL", PermSliceMeta(5, 3, 2), []int{0, 1}},
		{"maxL > permN", PermSliceMeta(2, 1, 3), []int{0}},
		{"k < minL", PermSliceMeta(5, 2, 4), []int{0}},
		{"k > maxL", PermSliceMeta(5, 1, 2), []int{0, 1, 2}},
		{"negative index", PermSliceMeta(5, 1, 3), []int{-1}},
		{"index == permN", PermSliceMeta(5, 1, 3), []int{1, 5}},
		{"index > permN", PermSliceMeta(5, 1, 3), []int{1, 7}},
		{"duplicate index", PermSliceMeta(5, 2, 3), []int{2, 2}},
		{"non-adjacent duplicate index", PermSliceMeta(5, 3, 4), []int{3, 1, 3}},
	} {
		panicked := false
		func() {
			defer func() {
				if recover() != nil {
					panicked = true
				}
			}()
			_, _ = EncodePermSliceSpan("", badEnc.meta, badEnc.seq, false)
		}()
		if !panicked {
			t.Fatalf("EncodePermSliceSpan(%s: %v) did not panic", badEnc.name, badEnc.seq)
		}
	}

	// Mismatched or invalid sequence metadata on EvBytes / EvRunes (wrong metaKind with positive
	// bounds IntMeta(2,5,2), negative maxLen BytesMeta(2,-1)/RunesMeta(2,-1), inverted min>max,
	// negative IntMeta, and 32-bit wrapping UintMeta) must degrade safely to [0, curLen] (shrinking
	// non-empty sequences all the way to length 0 without panicking in Shrink, MutateTape, or compareEvents).
	for _, badSeqMeta := range []EventMeta{
		IntMeta(2, 5, 2),
		IntMeta(-5, -1, -3),
		UintMeta(uint64(1)<<31, uint64(1)<<31, 0),
		BytesMeta(2, -1, nil),
		BytesMeta(-5, -1, nil),
		BytesMeta(5, 2, nil),
		RunesMeta(2, -1, nil),
		RunesMeta(-5, -1, nil),
		RunesMeta(5, 2, nil),
	} {
		for _, seqTape := range []Tape{
			{Events: []ir.Event{ir.BytesEvent([]byte("abc"))}, Meta: []EventMeta{badSeqMeta}},
			{Events: []ir.Event{ir.BytesEvent(nil)}, Meta: []EventMeta{badSeqMeta}},
			{Events: []ir.Event{ir.RunesEvent("abc")}, Meta: []EventMeta{badSeqMeta}},
			{Events: []ir.Event{ir.RunesEvent("")}, Meta: []EventMeta{badSeqMeta}},
		} {
			resSeq := checkedShrinkOpts(t, seqTape, Config{Budget: 15}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
				return EvalResult{Accepted: true, Recorded: cand}
			})
			if len(resSeq.Best.Events[0].BytesVal) != 0 || resSeq.Best.Events[0].StrVal != "" {
				t.Fatalf("invalid sequence meta %+v did not fall back to minLen=0: got %+v", badSeqMeta, resSeq.Best.Events[0])
			}
			for range 10 {
				_ = MutateTape(rng, seqTape)
			}
			_ = compareEvents(seqTape.Events[0], seqTape.Events[0], badSeqMeta)
		}
	}

	// Cross-kind EventMeta punning on scalar primitives (EvInt with UintMeta, EvUint with IntMeta,
	// EvFloat32/EvFloat64 with IntMeta, and EvBytes with tampered non-metaBytes byteAlpha) must fall
	// back to unconstrained default targets (0 / +0.0) in both Shrink and compareEvents.
	resBadInt := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.IntEvent(100)},
		Meta:   []EventMeta{UintMeta(50, 200, 150)},
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: cand}
	})
	if resBadInt.Best.Events[0].IntVal != 0 {
		t.Fatalf("EvInt with mismatched UintMeta shrunk to %d, want 0", resBadInt.Best.Events[0].IntVal)
	}
	if compareEvents(ir.IntEvent(0), ir.IntEvent(150), UintMeta(50, 200, 150)) >= 0 {
		t.Fatalf("compareEvents(EvInt) punned UintMeta target 150 ahead of 0")
	}

	// EvInt slots carrying punned non-metaInt metadata with non-zero aux (CollectionMeta(true) and
	// LeafChoiceMeta) must report permGroup() == 0, never be misclassified as Perm Lehmer digits,
	// and shrink normally across whole-span reset, coarse target sweep, and coupled-equal passes.
	if PermMeta(3, 7).permGroup() != 7 ||
		IntMeta(0, 10, 0).permGroup() != 0 ||
		(EventMeta{}).permGroup() != 0 ||
		CollectionMeta(true).permGroup() != 0 ||
		LeafChoiceMeta([]uint32{1, 1}).permGroup() != 0 {
		t.Fatalf("EventMeta.permGroup() kind guard failed")
	}
	for _, punnedAuxMeta := range []EventMeta{
		CollectionMeta(true),
		LeafChoiceMeta([]uint32{1, 1}),
	} {
		resPunnedWhole := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanDraw, "d"),
				ir.BoolEvent(true),
				ir.IntEvent(-50),
				ir.PopSpanEvent(),
			},
			Meta: []EventMeta{{}, {}, punnedAuxMeta, {}},
		}, Config{Budget: 1}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
			return EvalResult{Accepted: true, Recorded: cand}
		})
		if resPunnedWhole.Best.Events[1].BoolVal || resPunnedWhole.Best.Events[2].IntVal != 0 {
			t.Fatalf("whole-span reset skipped EvInt with punned %+v: got %+v",
				punnedAuxMeta, resPunnedWhole.Best.Events)
		}

		resPunnedCoarse := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.IntEvent(-100), ir.BoolEvent(true)},
			Meta:   []EventMeta{punnedAuxMeta, {}},
		}, Config{Budget: 1}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
			return EvalResult{Accepted: true, Recorded: cand}
		})
		if resPunnedCoarse.Best.Events[0].IntVal != 0 || !resPunnedCoarse.Best.Events[1].BoolVal {
			t.Fatalf("coarse target sweep skipped EvInt with punned %+v: got %+v",
				punnedAuxMeta, resPunnedCoarse.Best.Events)
		}

		resPunnedCoupled := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.IntEvent(-50), ir.IntEvent(-50)},
			Meta:   []EventMeta{punnedAuxMeta, punnedAuxMeta},
		}, Config{Budget: 25}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
			a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
			return EvalResult{Accepted: a == b && a <= -7, Recorded: cand}
		})
		if resPunnedCoupled.Best.Events[0].IntVal != -7 || resPunnedCoupled.Best.Events[1].IntVal != -7 {
			t.Fatalf("coupled-equal pass skipped EvInt pair with punned %+v: got %+v",
				punnedAuxMeta, resPunnedCoupled.Best.Events)
		}

		_ = checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.IntEvent(50), ir.IntEvent(50)},
			Meta:   []EventMeta{punnedAuxMeta, punnedAuxMeta},
		}, Config{Budget: 25}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
			a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
			if a == 1 && b == 1 {
				t.Fatalf("nextPermRange misclassified EvInt pair with punned %+v as Perm Lehmer digits (1, 1)", punnedAuxMeta)
			}
			return EvalResult{Accepted: a == 50 && b == 50, Recorded: cand}
		})
	}

	resBadUint := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.UintEvent(100)},
		Meta:   []EventMeta{IntMeta(50, 200, 150)},
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: cand}
	})
	if resBadUint.Best.Events[0].UintVal != 0 {
		t.Fatalf("EvUint with mismatched IntMeta shrunk to %d, want 0", resBadUint.Best.Events[0].UintVal)
	}
	if compareEvents(ir.UintEvent(0), ir.UintEvent(150), IntMeta(50, 200, 150)) >= 0 {
		t.Fatalf("compareEvents(EvUint) punned IntMeta target 150 ahead of 0")
	}

	resBadF64 := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.Float64Event(12.5)},
		Meta:   []EventMeta{IntMeta(0, 1000, 500)},
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: cand}
	})
	if got := math.Float64frombits(resBadF64.Best.Events[0].UintVal); got != 0 || math.Signbit(got) {
		t.Fatalf("EvFloat64 with mismatched IntMeta shrunk to %v, want +0.0", got)
	}
	if compareEvents(ir.Float64Event(0), ir.Float64Event(-1e100), IntMeta(0, 1000, 500)) >= 0 {
		t.Fatalf("compareEvents(EvFloat64) punned IntMeta rank target ahead of +0.0")
	}

	resBadF32 := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.Float32Event(12.5)},
		Meta:   []EventMeta{IntMeta(0, 1000, 500)},
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: cand}
	})
	if got := math.Float32frombits(uint32(resBadF32.Best.Events[0].UintVal)); got != 0 || math.Signbit(float64(got)) {
		t.Fatalf("EvFloat32 with mismatched IntMeta shrunk to %v, want +0.0", got)
	}
	revB := ir.CustomByteAlphabet([]byte{'z', 'a'})
	revR := ir.CustomRuneAlphabet("za")
	if compareEvents(ir.BytesEvent([]byte{'a'}), ir.BytesEvent([]byte{'z'}), RunesMeta(2, 5, &revR)) >= 0 {
		t.Fatalf("compareEvents(EvBytes) punned RunesMeta onto EvBytes")
	}
	if compareEvents(ir.RunesEvent("a"), ir.RunesEvent("z"), BytesMeta(2, 5, &revB)) >= 0 {
		t.Fatalf("compareEvents(EvRunes) punned BytesMeta onto EvRunes")
	}
	// Inclusive math.MaxInt maxLen positive control for BytesMeta and RunesMeta: minLen=2 MUST be honored.
	resMaxBytes := checkedShrink(t, Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("abc"))},
		Meta:   []EventMeta{BytesMeta(2, math.MaxInt, nil)},
	}, Config{Budget: 20}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: cand}
	})
	if len(resMaxBytes.Best.Events[0].BytesVal) != 2 {
		t.Fatalf("BytesMeta(2, math.MaxInt) shrunk to len=%d, want 2", len(resMaxBytes.Best.Events[0].BytesVal))
	}
	resMaxRunes := checkedShrink(t, Tape{
		Events: []ir.Event{ir.RunesEvent("abc")},
		Meta:   []EventMeta{RunesMeta(2, math.MaxInt, nil)},
	}, Config{Budget: 20}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: cand}
	})
	if resMaxRunes.Best.Events[0].StrVal != "aa" {
		t.Fatalf("RunesMeta(2, math.MaxInt) shrunk to %q, want \"aa\"", resMaxRunes.Best.Events[0].StrVal)
	}

	// Empty *ir.ByteAlphabet / *ir.RuneAlphabet pointers, inverted UintMeta, and inverted or
	// cross-width FloatMeta must fall back cleanly to full default domains and targets.
	var emptyB ir.ByteAlphabet
	resEmptyB := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("zz"))},
		Meta:   []EventMeta{BytesMeta(1, 3, &emptyB)},
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: cand}
	})
	if len(resEmptyB.Best.Events[0].BytesVal) != 1 || resEmptyB.Best.Events[0].BytesVal[0] != 0 {
		t.Fatalf("BytesMeta with empty ByteAlphabet shrunk to %v, want [0]", resEmptyB.Best.Events[0].BytesVal)
	}

	var emptyR ir.RuneAlphabet
	resEmptyR := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.RunesEvent("zz")},
		Meta:   []EventMeta{RunesMeta(1, 3, &emptyR)},
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: cand}
	})
	if resEmptyR.Best.Events[0].StrVal != "a" {
		t.Fatalf("RunesMeta with empty RuneAlphabet shrunk to %q, want \"a\"", resEmptyR.Best.Events[0].StrVal)
	}

	resInvUint := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.UintEvent(80)},
		Meta:   []EventMeta{UintMeta(100, 50, 75)},
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: cand}
	})
	if resInvUint.Best.Events[0].UintVal != 0 {
		t.Fatalf("inverted UintMeta shrunk to %d, want 0", resInvUint.Best.Events[0].UintVal)
	}

	resInvFloat := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.Float64Event(12.5)},
		Meta:   []EventMeta{FloatMeta(0, 500, 100)},
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: cand}
	})
	if got := math.Float64frombits(resInvFloat.Best.Events[0].UintVal); got != 0 || math.Signbit(got) {
		t.Fatalf("inverted FloatMeta shrunk to %v, want +0.0", got)
	}

	max64, _ := ir.FloatMaxRank(64, 0)
	resCrossFloat := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.Float32Event(12.5)},
		Meta:   []EventMeta{FloatMeta(0, max64-10, max64)},
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: cand}
	})
	if got := math.Float32frombits(uint32(resCrossFloat.Best.Events[0].UintVal)); got != 0 || math.Signbit(float64(got)) {
		t.Fatalf("cross-width 64-bit FloatMeta on EvFloat32 shrunk to %v, want +0.0", got)
	}
	badStr := NewReplayCursor([]ir.Event{{Kind: ir.EvRunes, StrVal: "\xff\xfe"}})
	gotGood := badStr.Runes(1, 5, ir.ASCIIAlphabet())
	if !utf8.ValidString(gotGood) || gotGood != "aa" {
		t.Fatalf("bad UTF-8 Runes replay = %q, want \"aa\"", gotGood)
	}
}

func TestShrinkMetadataAlignmentPanics(t *testing.T) {
	expectPanic := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Fatalf("%s: expected panic, got none", name)
			}
		}()
		fn()
	}

	// Empty Tape{} (both Events and Meta nil, len 0 == 0) is valid.
	resEmpty := checkedShrink(t, Tape{}, Config{Budget: 5}, func(Tape) EvalResult { return EvalResult{} })
	if resEmpty.Trials != 0 || len(resEmpty.Best.Events) != 0 {
		t.Fatalf("empty Tape Shrink = %+v", resEmpty)
	}

	// Misaligned initial Tape MUST panic even when Budget <= 0 or eval == nil.
	for _, tc := range []struct {
		name string
		tape Tape
		cfg  Config
		eval func(Tape) EvalResult
	}{
		{"nil_meta_budget_zero", Tape{Events: []ir.Event{ir.IntEvent(1)}}, Config{Budget: 0}, nil},
		{"nil_meta_positive_budget", Tape{Events: []ir.Event{ir.IntEvent(1)}}, Config{Budget: 5}, func(Tape) EvalResult { return EvalResult{} }},
		{"excess_meta", Tape{Events: []ir.Event{ir.IntEvent(1)}, Meta: []EventMeta{{}, {}}}, Config{Budget: 5}, func(Tape) EvalResult { return EvalResult{} }},
		{"nil_events_nonempty_meta", Tape{Meta: []EventMeta{{}}}, Config{Budget: 0}, nil},
		{"half_nil_empty_events_budget_zero", Tape{Events: []ir.Event{}}, Config{Budget: 0}, nil},
		{"half_nil_empty_meta_budget_zero", Tape{Meta: []EventMeta{}}, Config{Budget: 0}, nil},
		{"half_nil_empty_events_positive_budget", Tape{Events: []ir.Event{}}, Config{Budget: 5}, func(Tape) EvalResult { return EvalResult{} }},
		{"half_nil_empty_meta_positive_budget", Tape{Meta: []EventMeta{}}, Config{Budget: 5}, func(Tape) EvalResult { return EvalResult{} }},
	} {
		expectPanic(tc.name, func() {
			_ = Shrink(tc.tape, tc.cfg, tc.eval)
		})
	}

	// Accepted replay supplying an explicit misaligned Recorded Tape MUST panic immediately,
	// even if Recorded would otherwise be rejected by compareShrinkTapes or discard taint.
	validInit := Tape{Events: []ir.Event{ir.IntEvent(10)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
	for _, badRec := range []struct {
		name string
		rec  Tape
	}{
		{"events_without_meta", Tape{Events: []ir.Event{ir.IntEvent(5)}}},
		{"meta_without_events", Tape{Meta: []EventMeta{IntMeta(0, 20, 0)}}},
		{"worse_events_without_meta", Tape{Events: []ir.Event{ir.IntEvent(15)}}},
		{"short_meta", Tape{Events: []ir.Event{ir.IntEvent(5), ir.IntEvent(5)}, Meta: []EventMeta{{}}}},
		{"half_nil_empty_events", Tape{Events: []ir.Event{}}},
		{"half_nil_empty_meta", Tape{Meta: []EventMeta{}}},
	} {
		expectPanic("recorded_"+badRec.name, func() {
			_ = Shrink(validInit, Config{Budget: 5}, func(Tape) EvalResult {
				return EvalResult{Accepted: true, Recorded: badRec.rec}
			})
		})
	}
}

func TestShrinkRealizedTapeMemoizationAndLeafBranchFaultControls(t *testing.T) {
	baseSeed := Tape{
		Events: []ir.Event{ir.IntEvent(10), ir.IntEvent(10)},
		Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 0)},
	}
	realizedTarget := []ir.Event{ir.IntEvent(0), ir.IntEvent(10)}

	// 1. Direct harness self-test: auditShrink MUST fail loudly when a buggy shrinker
	//    re-evaluates a candidate whose digest was already returned in EvalResult.Realized
	//    by an earlier rejected candidate evaluation.
	badHooks := shrinkHooks{
		run: func(initial Tape, _ Config, eval func(Tape) EvalResult, _ func(shrinkTransition)) Result {
			firstCand := Tape{
				Events: []ir.Event{ir.IntEvent(5), ir.IntEvent(10)},
				Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 0)},
			}
			_ = eval(firstCand)
			dupRealizedCand := Tape{
				Events: ir.CloneEvents(realizedTarget),
				Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 0)},
			}
			_ = eval(dupRealizedCand)
			return Result{Best: initial, Trials: 2}
		},
	}
	failed, msg := runShrinkAuditCapture(func(r shrinkFailReporter) {
		auditShrink(r, badHooks, baseSeed, Config{Budget: 10}, shrinkAuditOpts{}, func(cand Tape) EvalResult {
			if cand.Events[0].IntVal == 5 {
				return EvalResult{Accepted: false, Realized: ir.CloneEvents(realizedTarget)}
			}
			return EvalResult{}
		})
	})
	if !failed || !slices.Contains([]bool{len(msg) > 0}, true) || msg == "" {
		t.Fatalf("expected auditShrink to reject duplicate realized-tape evaluation")
	}
	if want := "duplicate realized-tape evaluation"; !bytes.Contains([]byte(msg), []byte(want)) {
		t.Fatalf("auditShrink message = %q, want substring %q", msg, want)
	}

	// 2. Positive production control: Shrink memoizes rejected EvalResult.Realized digests in
	//    s.visited so later passes proposing that exact realized event stream skip eval and
	//    consume 0 extra trials, while never overwriting an already-cached Accepted entry.
	drawPairSeed := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "pair"),
			ir.IntEvent(10),
			ir.IntEvent(10),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{{}, IntMeta(0, 20, 0), IntMeta(0, 20, 0), {}},
	}
	drawRealizedZeroTen := []ir.Event{
		ir.PushSpanEvent(ir.SpanDraw, "pair"),
		ir.IntEvent(0),
		ir.IntEvent(10),
		ir.PopSpanEvent(),
	}
	evalZeroTenCalls := 0
	resMemo := checkedShrink(t, drawPairSeed, Config{Budget: 40}, func(cand Tape) EvalResult {
		a, b := cand.Events[1].IntVal, cand.Events[2].IntVal
		if a == 0 && b == 10 {
			evalZeroTenCalls++
		}
		if a == 0 && b == 0 {
			// Coarse Step 4 whole-span reset (0, 0) fails and reports post-clamp Realized=(0, 10).
			return EvalResult{
				Accepted: false,
				Realized: ir.CloneEvents(drawRealizedZeroTen),
			}
		}
		if a >= 4 && b >= 4 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if evalZeroTenCalls != 0 {
		t.Fatalf("Shrink evaluated already-memoized realized tape (0, 10) %d times, want 0", evalZeroTenCalls)
	}
	if resMemo.Best.Events[1].IntVal != 4 || resMemo.Best.Events[2].IntVal != 4 {
		t.Fatalf("realized-memo shrink Best = (%d, %d), want (4, 4)",
			resMemo.Best.Events[1].IntVal, resMemo.Best.Events[2].IntVal)
	}

	// Non-overwrite control: if realDig was already evaluated as Accepted earlier in s.visited
	// (waiting for later-incumbent promotion), a subsequent rejected candidate reporting Realized
	// with realDig MUST NOT overwrite the cached Accepted EvalResult.
	calls57 := 0
	resKeepAccepted := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.IntEvent(6), ir.IntEvent(7)},
		Meta:   []EventMeta{IntMeta(0, 20, 4), IntMeta(0, 20, 5)},
	}, Config{Budget: 40}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
		if a == 4 && b == 5 {
			// Coarse whole-span or coupled target probe rejected, reporting Realized=(5, 7) BEFORE or AFTER (5, 7).
			return EvalResult{}
		}
		if a == 5 && b == 7 {
			calls57++
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.IntEvent(1), ir.IntEvent(7)},
					Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 7)},
				},
			}
		}
		if a == 4 && b == 7 {
			// Coarse target probe on slot 0 rejects and reports Realized=(6, 7) (initial incumbent, already in visited).
			return EvalResult{
				Accepted: false,
				Realized: []ir.Event{ir.IntEvent(6), ir.IntEvent(7)},
			}
		}
		if a == 6 && b == 5 {
			return EvalResult{
				Accepted: false,
				Realized: []ir.Event{ir.IntEvent(5), ir.IntEvent(7)},
			}
		}
		if a == 6 && b == 6 {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.IntEvent(6), ir.IntEvent(6)},
					Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 7)},
				},
			}
		}
		return EvalResult{}
	})
	if calls57 > 1 || resKeepAccepted.Best.Events[0].IntVal > 6 {
		t.Fatalf("existing visited entry corrupted by Realized memoization: calls57=%d best=%+v",
			calls57, resKeepAccepted.Best.Events)
	}

	// Pre-populate Accepted (5, 7) FIRST, then report Realized=(5, 7) on a later rejected probe,
	// and verify cached promotion of (5, 7) -> (1, 7) still succeeds!
	calls57First := 0
	sawRealizedAfterAccept := false
	resNoOverwrite := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.IntEvent(6), ir.IntEvent(7)},
		Meta:   []EventMeta{IntMeta(0, 20, 5), IntMeta(0, 20, 5)},
	}, Config{Budget: 40}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
		if a == 5 && b == 7 {
			calls57First++
			// Under incumbent target (5, 5), Recorded=(1, 7) has dist(1,5)=4 > dist(6,5)=1 so it cannot commit yet!
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.IntEvent(1), ir.IntEvent(7)},
					Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 7)},
				},
			}
		}
		if a == 6 && b == 5 {
			// Evaluated AFTER (5, 7) in Coarse Step 5! Reports Realized=(5, 7), which MUST NOT overwrite s.visited[(5, 7)]!
			sawRealizedAfterAccept = true
			return EvalResult{
				Accepted: false,
				Realized: []ir.Event{ir.IntEvent(5), ir.IntEvent(7)},
			}
		}
		if a == 6 && b == 6 {
			// Shifts incumbent slot 0 target to 0 so cached (5, 7) -> (1, 7) now promotes from s.visited!
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.IntEvent(6), ir.IntEvent(6)},
					Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 7)},
				},
			}
		}
		return EvalResult{}
	})
	if !sawRealizedAfterAccept || calls57First != 1 || resNoOverwrite.Best.Events[0].IntVal != 1 || resNoOverwrite.Best.Events[1].IntVal != 7 {
		t.Fatalf("Realized overwrote cached Accepted entry: saw=%v calls=%d best=(%d, %d), want (true, 1, 1, 7)",
			sawRealizedAfterAccept, calls57First, resNoOverwrite.Best.Events[0].IntVal, resNoOverwrite.Best.Events[1].IntVal)
	}

	// 3. LeafChoiceMeta non-pruning of immediately following sibling SpanBranch(itoa(cur)) across
	//    Coarse Step 4 whole-span reset, Coarse Step 5 lowest-arm probe, and Fine shrinkChoiceAt
	//    (both <= 12 linear and > 12 binary search), plus oldTag != itoa(cur) non-pruning and
	//    open-prefix dead-SpanBranch pruning on non-leaf ChoiceMeta.
	bigWts := make([]uint32, 30)
	for i := range bigWts {
		bigWts[i] = 1
	}
	leafFollowedBySameTagBranch := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "pair"),
			ir.ChoiceEvent(25),
			ir.PushSpanEvent(ir.SpanBranch, "25"),
			ir.IntEvent(77),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			LeafChoiceMeta(bigWts),
			{},
			IntMeta(0, 100, 0),
			{},
			{},
		},
	}
	resLeafSafe := checkedShrink(t, leafFollowedBySameTagBranch, Config{Budget: 60}, func(cand Tape) EvalResult {
		// Sibling SpanBranch("25") MUST retain its inner Int event across EVERY candidate!
		if len(cand.Events) != 6 || cand.Events[2].SpanKind != ir.SpanBranch || cand.Events[3].Kind != ir.EvInt {
			t.Fatalf("LeafChoiceMeta candidate pruned sibling SpanBranch(\"25\"): %+v", cand.Events)
		}
		if cand.Events[1].UintVal >= 17 && cand.Events[3].IntVal >= 42 {
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	if resLeafSafe.Best.Events[1].UintVal != 17 || resLeafSafe.Best.Events[3].IntVal != 42 {
		t.Fatalf("LeafChoiceMeta shrink = (choice=%d, branchInt=%d), want (17, 42)",
			resLeafSafe.Best.Events[1].UintVal, resLeafSafe.Best.Events[3].IntVal)
	}

	// Non-leaf ChoiceMeta with mismatched SpanBranch tag (oldTag "1" != itoa(cur=2)) MUST NOT prune.
	mismatchBranch := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "mis"),
			ir.ChoiceEvent(2),
			ir.PushSpanEvent(ir.SpanBranch, "1"),
			ir.IntEvent(55),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			ChoiceMeta([]uint32{1, 1, 1}),
			{},
			IntMeta(0, 100, 0),
			{},
			{},
		},
	}
	resMismatch := checkedShrink(t, mismatchBranch, Config{Budget: 40}, func(cand Tape) EvalResult {
		if len(cand.Events) != 6 || cand.Events[3].Kind != ir.EvInt {
			t.Fatalf("mismatched SpanBranch(\"1\") was pruned on cur=2: %+v", cand.Events)
		}
		if cand.Events[3].IntVal >= 30 {
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	if resMismatch.Best.Events[1].UintVal != 0 || resMismatch.Best.Events[3].IntVal != 30 {
		t.Fatalf("mismatched SpanBranch shrink = (%d, %d), want (0, 30)",
			resMismatch.Best.Events[1].UintVal, resMismatch.Best.Events[3].IntVal)
	}

	// Open-prefix dead-SpanBranch pruning on non-leaf ChoiceMeta (both standalone and inside open SpanDraw):
	// switching EvChoice(2 -> 0) prunes trailing [idx+2 .. len(Events)) leaving trailing open PushSpan(SpanBranch, "2").
	openBranchTape := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "aborted"),
			ir.IntEvent(15),
			ir.ChoiceEvent(2),
			ir.PushSpanEvent(ir.SpanBranch, "2"),
			ir.IntEvent(88),
			ir.BoolEvent(true),
		},
		Meta: []EventMeta{
			{},
			IntMeta(0, 20, 0),
			ChoiceMeta([]uint32{1, 1, 1}),
			{},
			IntMeta(0, 100, 0),
			{},
		},
	}
	sawPrunedOpen := false
	resOpenBranch := checkedShrink(t, openBranchTape, Config{Budget: 40}, func(cand Tape) EvalResult {
		if cand.Events[2].Kind == ir.EvChoice && cand.Events[2].UintVal == 0 {
			if len(cand.Events) != 4 || cand.Events[3].Kind != ir.EvPushSpan || cand.Events[3].SpanKind != ir.SpanBranch || cand.Events[3].Tag != "2" {
				t.Fatalf("open SpanBranch body was not pruned cleanly: %+v", cand.Events)
			}
			sawPrunedOpen = true
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	if !sawPrunedOpen || len(resOpenBranch.Best.Events) != 4 || resOpenBranch.Best.Events[1].IntVal != 0 || resOpenBranch.Best.Events[2].UintVal != 0 {
		t.Fatalf("open SpanBranch pruning result = %+v (saw=%v)", resOpenBranch.Best.Events, sawPrunedOpen)
	}

	// Malformed all-zero ChoiceMeta([]uint32{0, 0}) under allowMalformedSeed skips safely in
	// lowestPositiveChoiceArm and precedingPositiveArms across Coarse Step 4, Step 5, and Fine shrinkChoiceAt.
	zeroWtSeed := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "zw"),
			ir.ChoiceEvent(1),
			ir.IntEvent(10),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			ChoiceMeta([]uint32{0, 0}),
			IntMeta(0, 20, 0),
			{},
		},
	}
	resZeroWt := checkedShrinkOpts(t, zeroWtSeed, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		if cand.Events[1].UintVal != 1 {
			t.Fatalf("zero-weight ChoiceMeta mutated arm 1 -> %d", cand.Events[1].UintVal)
		}
		return EvalResult{Accepted: true}
	})
	if resZeroWt.Best.Events[1].UintVal != 1 || resZeroWt.Best.Events[2].IntVal != 0 {
		t.Fatalf("zero-weight ChoiceMeta result = %+v", resZeroWt.Best.Events)
	}
}

func TestShrinkDirectCommitSpanEndsInvalidationFaultControls(t *testing.T) {
	// (a) Direct non-diverged Choice dead-SpanBranch pruning (Recorded: Tape{}) followed
	//     by a closed variable-length SpanCollection (min=1, max=5, Int(2) + 2 required
	//     SpanElements) across both coarse (1 -> 0) and fine (2 -> 1) passes:
	//     classifyPrimitiveIntAt must refresh spanEnds on every incumbent commit and
	//     never treat the closed SpanCollection as open or propose Int(2 -> 1) without
	//     deleting children.
	for _, tc := range []struct {
		name      string
		initArm   uint64
		branchTag string
		weights   []uint32
		minArm    uint64
	}{
		{
			name:      "coarse_choice_1_to_0",
			initArm:   1,
			branchTag: "1",
			weights:   []uint32{1, 1},
			minArm:    0,
		},
		{
			name:      "fine_choice_2_to_1",
			initArm:   2,
			branchTag: "2",
			weights:   []uint32{1, 1, 1},
			minArm:    1,
		},
	} {
		colAfterPrune := Tape{
			Events: []ir.Event{
				ir.ChoiceEvent(tc.initArm),
				ir.PushSpanEvent(ir.SpanBranch, tc.branchTag),
				ir.IntEvent(99),
				ir.PopSpanEvent(),
				ir.PushSpanEvent(ir.SpanCollection, ""),
				ir.IntEvent(2),
				ir.PushSpanEvent(ir.SpanElement, ""),
				ir.IntEvent(10),
				ir.PopSpanEvent(),
				ir.PushSpanEvent(ir.SpanElement, ""),
				ir.IntEvent(20),
				ir.PopSpanEvent(),
				ir.PopSpanEvent(),
			},
			Meta: []EventMeta{
				ChoiceMeta(tc.weights),
				{},
				IntMeta(0, 100, 0),
				{},
				{},
				IntMeta(1, 5, 1),
				{},
				IntMeta(0, 20, 0),
				{},
				{},
				IntMeta(0, 20, 0),
				{},
				{},
			},
		}
		resCol := checkedShrink(t, colAfterPrune, Config{Budget: 60}, func(cand Tape) EvalResult {
			nodes, bal := ir.BuildSpanTree(cand.Events)
			if !bal {
				t.Fatalf("%s: unbalanced candidate %+v", tc.name, cand.Events)
			}
			var col ir.SpanNode
			foundCol := false
			for i := 1; i < len(nodes); i++ {
				if nodes[i].Kind == ir.SpanCollection {
					col = nodes[i]
					foundCol = true
					break
				}
			}
			if !foundCol || col.Open {
				t.Fatalf("%s: closed SpanCollection missing or open in candidate %+v", tc.name, cand.Events)
			}
			gotHeader := cand.Events[col.Start+1].IntVal
			if gotHeader != int64(len(col.Children)) {
				t.Fatalf("%s: stale spanEnds proposed closed SpanCollection len=%d with %d children",
					tc.name, gotHeader, len(col.Children))
			}
			if cand.Events[0].UintVal < tc.minArm || len(col.Children) != 2 {
				return EvalResult{}
			}
			e0 := cand.Events[nodes[col.Children[0]].Start+1].IntVal
			e1 := cand.Events[nodes[col.Children[1]].Start+1].IntVal
			if e0 >= 10 && e1 >= 20 {
				return EvalResult{Accepted: true}
			}
			return EvalResult{}
		})
		if resCol.Best.Events[0].UintVal != tc.minArm || len(resCol.Best.Events) != 12 || resCol.Best.Events[4].IntVal != 2 {
			t.Fatalf("%s: unexpected minimized tape %+v", tc.name, resCol.Best.Events)
		}
	}

	// (b) Direct non-diverged Choice(1 -> 0) dead-SpanBranch pruning followed by a second
	//     closed Choice(1 -> 0) + SpanBranch("1"){...} and a trailing outer PopSpan:
	//     deadBranchBodyRange must see the second SpanBranch's closed PopSpan rather than
	//     treating it as open to EOF and stripping trailing PopSpan boundaries.
	twoClosedBranches := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "outer"),
			ir.ChoiceEvent(1),
			ir.PushSpanEvent(ir.SpanBranch, "1"),
			ir.IntEvent(99),
			ir.PopSpanEvent(),
			ir.ChoiceEvent(1),
			ir.PushSpanEvent(ir.SpanBranch, "1"),
			ir.IntEvent(88),
			ir.PopSpanEvent(),
			ir.IntEvent(7),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			ChoiceMeta([]uint32{1, 1}),
			{},
			IntMeta(0, 100, 0),
			{},
			ChoiceMeta([]uint32{1, 1}),
			{},
			IntMeta(0, 100, 0),
			{},
			IntMeta(0, 10, 0),
			{},
		},
	}
	resBranches := checkedShrink(t, twoClosedBranches, Config{Budget: 60}, func(cand Tape) EvalResult {
		nodes, bal := ir.BuildSpanTree(cand.Events)
		if !bal {
			t.Fatalf("twoClosedBranches: unbalanced candidate %+v", cand.Events)
		}
		for i := 1; i < len(nodes); i++ {
			if nodes[i].Open {
				t.Fatalf("twoClosedBranches: stale spanEnds left unclosed span %+v in candidate %+v",
					nodes[i], cand.Events)
			}
		}
		n := len(cand.Events)
		if n >= 2 && cand.Events[n-1].Kind == ir.EvPopSpan && cand.Events[n-2].Kind == ir.EvInt && cand.Events[n-2].IntVal == 7 {
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	if len(resBranches.Best.Events) != 9 ||
		resBranches.Best.Events[1].UintVal != 0 ||
		resBranches.Best.Events[4].UintVal != 0 ||
		resBranches.Best.Events[7].IntVal != 7 ||
		resBranches.Best.Events[8].Kind != ir.EvPopSpan {
		t.Fatalf("twoClosedBranches: unexpected minimized tape %+v", resBranches.Best.Events)
	}

	// (c) Direct non-diverged Choice(1 -> 0) dead-SpanBranch pruning followed by a closed
	//     metadata-owned SpanSubslice or SpanPermSlice and a trailing shrinkable EvInt(50 -> 0):
	//     ownedSelectionEndAt must skip strictly the closed selection span and still shrink
	//     the trailing EvInt(50 -> 0).
	subMeta := SubsliceMeta(4, 2, 2)
	subEvs, subMetas := EncodeSubsliceSpan("", subMeta, []int{1, 2}, true)
	subTrailTape := Tape{
		Events: slices.Concat(
			[]ir.Event{
				ir.ChoiceEvent(1),
				ir.PushSpanEvent(ir.SpanBranch, "1"),
				ir.IntEvent(99),
				ir.PopSpanEvent(),
			},
			subEvs,
			[]ir.Event{ir.IntEvent(50)},
		),
		Meta: slices.Concat(
			[]EventMeta{
				ChoiceMeta([]uint32{1, 1}),
				{},
				IntMeta(0, 100, 0),
				{},
			},
			subMetas,
			[]EventMeta{IntMeta(0, 100, 0)},
		),
	}
	resSubTrail := checkedShrink(t, subTrailTape, Config{Budget: 60}, func(cand Tape) EvalResult {
		nodes, bal := ir.BuildSpanTree(cand.Events)
		if !bal {
			t.Fatalf("subTrailTape: unbalanced candidate %+v", cand.Events)
		}
		for i := 1; i < len(nodes); i++ {
			if nodes[i].Kind == ir.SpanSubslice {
				idxs, ok := DecodeSubsliceIndices(cand.Events, nodes[i], cand.MetaAt(nodes[i].Start))
				if ok && slices.Equal(idxs, []int{1, 2}) && cand.Events[len(cand.Events)-1].Kind == ir.EvInt {
					return EvalResult{Accepted: true}
				}
			}
		}
		return EvalResult{}
	})
	if resSubTrail.Best.Events[0].UintVal != 0 || resSubTrail.Best.Events[len(resSubTrail.Best.Events)-1].IntVal != 0 {
		t.Fatalf("subTrailTape: trailing EvInt not shrunk after SpanSubslice: %+v", resSubTrail.Best.Events)
	}

	permMeta := PermSliceMeta(4, 2, 2)
	permEvs, permMetas := EncodePermSliceSpan("", permMeta, []int{2, 1}, true)
	permTrailTape := Tape{
		Events: slices.Concat(
			[]ir.Event{
				ir.ChoiceEvent(1),
				ir.PushSpanEvent(ir.SpanBranch, "1"),
				ir.IntEvent(99),
				ir.PopSpanEvent(),
			},
			permEvs,
			[]ir.Event{ir.IntEvent(50)},
		),
		Meta: slices.Concat(
			[]EventMeta{
				ChoiceMeta([]uint32{1, 1}),
				{},
				IntMeta(0, 100, 0),
				{},
			},
			permMetas,
			[]EventMeta{IntMeta(0, 100, 0)},
		),
	}
	resPermTrail := checkedShrink(t, permTrailTape, Config{Budget: 60}, func(cand Tape) EvalResult {
		nodes, bal := ir.BuildSpanTree(cand.Events)
		if !bal {
			t.Fatalf("permTrailTape: unbalanced candidate %+v", cand.Events)
		}
		for i := 1; i < len(nodes); i++ {
			if nodes[i].Kind == ir.SpanPermSlice {
				seq, ok := DecodePermSliceIndices(cand.Events, nodes[i], cand.MetaAt(nodes[i].Start))
				if ok && slices.Equal(seq, []int{2, 1}) && cand.Events[len(cand.Events)-1].Kind == ir.EvInt {
					return EvalResult{Accepted: true}
				}
			}
		}
		return EvalResult{}
	})
	if resPermTrail.Best.Events[0].UintVal != 0 || resPermTrail.Best.Events[len(resPermTrail.Best.Events)-1].IntVal != 0 {
		t.Fatalf("permTrailTape: trailing EvInt not shrunk after SpanPermSlice: %+v", resPermTrail.Best.Events)
	}
}

func TestShrinkUniqueCollectionDedupLiveResyncFaultControls(t *testing.T) {
	elemMeta := IntMeta(10, 30, 10)
	buildUnique4Tape := func(pairs [4][2]int64, closed bool) Tape {
		evs := []ir.Event{ir.PushSpanEvent(ir.SpanCollection, "")}
		metas := []EventMeta{CollectionMeta(true)}
		for _, p := range pairs {
			evs = append(evs,
				ir.PushSpanEvent(ir.SpanElement, ""),
				ir.IntEvent(p[0]),
				ir.IntEvent(p[1]),
				ir.PopSpanEvent(),
			)
			metas = append(metas, EventMeta{}, elemMeta, elemMeta, EventMeta{})
		}
		if closed {
			evs = append(evs, ir.PopSpanEvent())
			metas = append(metas, EventMeta{})
		}
		return Tape{Events: evs, Meta: metas}
	}
	extractElemPairs := func(cand Tape) ([][2]int64, bool, bool) {
		nodes, bal := ir.BuildSpanTree(cand.Events)
		if !bal || len(nodes) < 2 || nodes[1].Kind != ir.SpanCollection {
			return nil, false, false
		}
		col := nodes[1]
		pairs := make([][2]int64, 0, len(col.Children))
		for _, chIdx := range col.Children {
			ch := nodes[chIdx]
			if ch.Open || ch.End-ch.Start != 4 || cand.Events[ch.Start+1].Kind != ir.EvInt || cand.Events[ch.Start+2].Kind != ir.EvInt {
				return nil, false, false
			}
			pairs = append(pairs, [2]int64{cand.Events[ch.Start+1].IntVal, cand.Events[ch.Start+2].IntVal})
		}
		return pairs, !col.Open, true
	}
	hasDuplicatePairs := func(pairs [][2]int64) bool {
		for i := range pairs {
			for j := i + 1; j < len(pairs); j++ {
				if pairs[i] == pairs[j] {
					return true
				}
			}
		}
		return false
	}

	initPairs := [4][2]int64{{11, 11}, {14, 15}, {18, 19}, {22, 23}}
	firstDedupPairs := [4][2]int64{{11, 11}, {11, 11}, {18, 19}, {22, 23}}
	recordedUniquePairs := [4][2]int64{{11, 11}, {12, 13}, {18, 19}, {22, 23}}
	closedUniqueRecorded := buildUnique4Tape(recordedUniquePairs, true)

	for _, tc := range []struct {
		name          string
		seedClosed    bool
		initDiscarded bool
		initTaint     string
	}{
		{
			name:          "open_unique_closes_on_first_dedup",
			seedClosed:    false,
			initDiscarded: false,
		},
		{
			name:          "discarded_closed_unique_tightens_on_first_dedup",
			seedClosed:    true,
			initDiscarded: true,
			initTaint:     "precond:uniq",
		},
		{
			name:          "discarded_open_unique_closes_and_tightens_on_first_dedup",
			seedClosed:    false,
			initDiscarded: true,
			initTaint:     "precond:uniq",
		},
	} {
		seed := buildUnique4Tape(initPairs, tc.seedClosed)
		sawFirstDedup := false
		res := checkedShrink(t, seed, Config{
			Budget:              400,
			InitialDiscarded:    tc.initDiscarded,
			InitialDiscardTaint: tc.initTaint,
		}, func(cand Tape) EvalResult {
			pairs, isClosed, ok := extractElemPairs(cand)
			if !ok {
				return EvalResult{}
			}
			if len(pairs) == 4 && isClosed == tc.seedClosed && slices.Equal(pairs, firstDedupPairs[:]) {
				sawFirstDedup = true
				return EvalResult{
					Accepted:  true,
					Discarded: false,
					Recorded:  closedUniqueRecorded.Clone(),
				}
			}
			if hasDuplicatePairs(pairs) {
				t.Fatalf("%s: shrinker proposed duplicate-element candidate after unique collection became closed and non-discarded: closed=%v pairs=%v",
					tc.name, isClosed, pairs)
			}
			if len(pairs) == 4 && isClosed && slices.Equal(pairs, recordedUniquePairs[:]) {
				return EvalResult{Accepted: true, Discarded: false}
			}
			return EvalResult{}
		})
		if !sawFirstDedup {
			t.Fatalf("%s: first (i=0, j=1) ReplaceSpan candidate was never evaluated", tc.name)
		}
		if res.Discarded || res.DiscardTaint != "" {
			t.Fatalf("%s: expected non-discarded final state, got (%v, %q)", tc.name, res.Discarded, res.DiscardTaint)
		}
		if res.Best.Digest() != closedUniqueRecorded.Digest() {
			t.Fatalf("%s: unexpected Best = %+v, want %+v", tc.name, res.Best.Events, closedUniqueRecorded.Events)
		}
	}
}
