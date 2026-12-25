package replay

import (
	"bytes"
	"compress/flate"
	"encoding/base64"
	"encoding/binary"
	"strings"
	"testing"
)

// TestTokenSizesAndCompression measures real "assay1:..." string lengths (raw vs conditional flate)
// across 5 realistic failure traces so we know exact shell copy-pasteability.
func TestTokenSizesAndCompression(t *testing.T) {
	tgt := MakeTargetID("TestKV", "pkg.TestKV.func1", "pkg.TestKV")

	// Workload 1: Tiny 2-scalar failure (50, 50)
	tiny := []Event{
		{Kind: EvPushSpan, SpanKind: SpanDraw, Tag: "a"},
		{Kind: EvInt, IntVal: 50},
		{Kind: EvPopSpan},
		{Kind: EvPushSpan, SpanKind: SpanDraw, Tag: "b"},
		{Kind: EvInt, IntVal: 50},
		{Kind: EvPopSpan},
	}

	// Workload 2: Shrunk 4-step stateful KV (Put("a",0), Delete("a"), Put("a",0), Get("a"))
	shrunkKV := []Event{
		{Kind: EvPushSpan, SpanKind: SpanCollection, Tag: "state"},
		{Kind: EvInt, IntVal: 4},
		{Kind: EvPushSpan, SpanKind: SpanAction}, {Kind: EvChoice, UintVal: 0}, {Kind: EvRunes, StrVal: "a"}, {Kind: EvInt, IntVal: 0}, {Kind: EvPopSpan},
		{Kind: EvPushSpan, SpanKind: SpanAction}, {Kind: EvChoice, UintVal: 1}, {Kind: EvRunes, StrVal: "a"}, {Kind: EvPopSpan},
		{Kind: EvPushSpan, SpanKind: SpanAction}, {Kind: EvChoice, UintVal: 0}, {Kind: EvRunes, StrVal: "a"}, {Kind: EvInt, IntVal: 0}, {Kind: EvPopSpan},
		{Kind: EvPushSpan, SpanKind: SpanAction}, {Kind: EvChoice, UintVal: 2}, {Kind: EvRunes, StrVal: "a"}, {Kind: EvPopSpan},
		{Kind: EvPopSpan},
	}

	// Workload 3: Unshrunk 25-step FlushRepro() trace (open SpanCollection & SpanAction at EOF!)
	var unshrunkKV []Event
	unshrunkKV = append(unshrunkKV, Event{Kind: EvPushSpan, SpanKind: SpanCollection, Tag: "state"}, Event{Kind: EvInt, IntVal: 25})
	for i := range 25 {
		unshrunkKV = append(unshrunkKV,
			Event{Kind: EvPushSpan, SpanKind: SpanAction},
			Event{Kind: EvChoice, UintVal: uint64(i % 4)},
			Event{Kind: EvRunes, StrVal: "key_abc"},
			Event{Kind: EvInt, IntVal: int64(i * 17)},
		)
		if i < 24 {
			unshrunkKV = append(unshrunkKV, Event{Kind: EvPopSpan})
		}
	}

	// Workload 4: 64-byte binary payload + 5 labeled draws
	binPayload := []Event{
		{Kind: EvPushSpan, SpanKind: SpanDraw, Tag: "hdr"}, {Kind: EvInt, IntVal: 7}, {Kind: EvPopSpan},
		{Kind: EvPushSpan, SpanKind: SpanDraw, Tag: "payload"}, {Kind: EvBytes, BytesVal: bytes.Repeat([]byte{0xde, 0xad, 0xbe, 0xef}, 16)}, {Kind: EvPopSpan},
		{Kind: EvPushSpan, SpanKind: SpanDraw, Tag: "flag"}, {Kind: EvBool, BoolVal: true}, {Kind: EvPopSpan},
	}

	cases := []struct {
		name     string
		isPrefix bool
		events   []Event
	}{
		{"1_tiny_2_scalars", false, tiny},
		{"2_shrunk_4step_KV", false, shrunkKV},
		{"3_unshrunk_25step_FlushRepro", true, unshrunkKV},
		{"4_64B_binary_payload", false, binPayload},
	}

	for _, tc := range cases {
		tok := Token{Target: tgt, IsPrefix: tc.isPrefix, Events: tc.events}
		rawTok := EncodeToken(tok, false)
		optTok := EncodeToken(tok, true)
		dec, err := DecodeToken(optTok)
		if err != nil {
			t.Fatalf("%s: decode failed: %v", tc.name, err)
		}
		if dec.Target != tgt || dec.IsPrefix != tc.isPrefix || len(dec.Events) != len(tc.events) {
			t.Fatalf("%s: round-trip mismatch: got %d events, want %d", tc.name, len(dec.Events), len(tc.events))
		}
		t.Logf("%-30s | raw=%3d chars | auto-flate=%3d chars | sample=%s",
			tc.name, len(rawTok), len(optTok), optTok[:min(len(optTok), 72)])
	}
}

// TestCompleteTokenSemantics verifies complete tokens (normal return with non-fatal Errorf):
//   - Reproduces bug verbatim before fix.
//   - Passes cleanly after fix.
//   - Fails loud on target mismatch, draw past EOF, premature exit, type/domain mismatch, or Discard.
func TestCompleteTokenSemantics(t *testing.T) {
	tgt := MakeTargetID("TestComplete", "propA", "TestComplete")
	buggy := true
	prop := func(rt *T) {
		x := rt.DrawInt("x", 0, 100)
		y := rt.DrawInt("y", 0, 100)
		if buggy && x+y >= 0 {
			rt.Errorf("non-fatal bug %d+%d", x, y)
		}
	}

	recRes, tok := RecordTrial(tgt, 1, prop)
	if recRes.Outcome != OutcomeFail || recRes.IsPrefix {
		t.Fatalf("expected FAIL complete token, got %+v", recRes)
	}

	// 1. Before fix -> reproduces FAIL verbatim.
	if r := ReplayToken(tgt, 1, tok, prop); r.Outcome != OutcomeFail {
		t.Fatalf("expected FAIL before fix, got %+v", r)
	}
	// 2. After fix -> PASS cleanly!
	buggy = false
	if r := ReplayToken(tgt, 1, tok, prop); r.Outcome != OutcomePass {
		t.Fatalf("expected PASS after fix, got %+v", r)
	}
	// 3. Target mismatch -> REPLAY_ERROR.
	wrongTgt := MakeTargetID("TestOther", "propA", "TestOther")
	if r := ReplayToken(wrongTgt, 1, tok, prop); r.Outcome != OutcomeReplayError {
		t.Fatalf("expected REPLAY_ERROR on target mismatch, got %+v", r)
	}
	// 4. Draw past EOF -> REPLAY_ERROR.
	if r := ReplayToken(tgt, 1, tok, func(rt *T) {
		_ = rt.DrawInt("x", 0, 100)
		_ = rt.DrawInt("y", 0, 100)
		_ = rt.DrawInt("z", 0, 100)
	}); r.Outcome != OutcomeReplayError {
		t.Fatalf("expected REPLAY_ERROR on draw past EOF, got %+v", r)
	}
	// 5. Premature non-failing exit -> REPLAY_ERROR.
	if r := ReplayToken(tgt, 1, tok, func(rt *T) {
		_ = rt.DrawInt("x", 0, 100)
	}); r.Outcome != OutcomeReplayError {
		t.Fatalf("expected REPLAY_ERROR on premature exit, got %+v", r)
	}
	// 6. Early failure before EOF -> reports FAIL directly (NOT masked by surplus error!).
	if r := ReplayToken(tgt, 1, tok, func(rt *T) {
		_ = rt.DrawInt("x", 0, 100)
		rt.Fatalf("early failure")
	}); r.Outcome != OutcomeFail {
		t.Fatalf("expected direct FAIL on early abort, got %+v", r)
	}
	// 7. Complete token hitting t.Discard -> REPLAY_ERROR.
	if r := ReplayToken(tgt, 1, tok, func(rt *T) {
		_ = rt.DrawInt("x", 0, 100)
		_ = rt.DrawInt("y", 0, 100)
		rt.Discard("unexpected discard")
	}); r.Outcome != OutcomeReplayError {
		t.Fatalf("expected REPLAY_ERROR on Discard in complete token, got %+v", r)
	}
	// 8. String alphabet domain-containment mismatch -> REPLAY_ERROR.
	_, tokStr := RecordTrial(tgt, 5, func(rt *T) {
		_ = rt.DrawString("s", 1, 4, []rune("abc"))
		rt.Errorf("fail")
	})
	if r := ReplayToken(tgt, 5, tokStr, func(rt *T) {
		_ = rt.DrawString("s", 1, 4, []rune("xyz"))
	}); r.Outcome != OutcomeReplayError {
		t.Fatalf("expected REPLAY_ERROR on out-of-alphabet string replay, got %+v", r)
	}
}

// TestPrefixTokenEdgeCases exercises complete vs. prefix edge cases:
//  1. Fatal mid-Span (unclosed enclosing span at prefix EOF closes cleanly after fix!).
//  2. Non-fatal Error + Discard -> classified as prefix token!
//  3. Discard AT prefix EOF (0 draws past EOF) -> PASS after fix, FAIL before fix!
//  4. Discard AFTER prefix EOF (via post-EOF unsatisfiable Filter) -> PASS after fix!
//  5. Discard BEFORE prefix EOF (without prior error) -> REPLAY_ERROR!
//  6. Post-EOF seeded continuation determinism (same seed -> identical post-EOF values).
func TestPrefixTokenEdgeCases(t *testing.T) {
	tgt := MakeTargetID("TestPrefix", "propP", "TestPrefix")

	// Case A: Fatal INSIDE an open SpanCollection + SpanElement (PopSpan is NOT deferred,
	// so unwinding never appends synthetic PopSpans!); after fix, spans close normally
	// and second element draws deterministically via seeded PRNG!
	buggy := true
	var postDraw1, postDraw2 int64
	propSpan := func(rt *T) {
		rt.PushSpan(SpanCollection, "items")
		rt.PushSpan(SpanElement, "")
		x := rt.DrawInt("elem0", 0, 100)
		if buggy && x >= 0 {
			rt.Fatalf("fatal inside open SpanCollection+SpanElement")
		}
		rt.PopSpan()
		// Post-EOF draw inside the still-open SpanCollection!
		rt.PushSpan(SpanElement, "")
		postDraw1 = rt.DrawInt("elem1", 0, 100000)
		rt.PopSpan()
		rt.PopSpan()
	}

	recRes, tok := RecordTrial(tgt, 7, propSpan)
	if recRes.Outcome != OutcomeFail || !recRes.IsPrefix {
		t.Fatalf("expected FAIL prefix token, got %+v", recRes)
	}
	// Before fix -> reproduces FAIL verbatim.
	if r := ReplayToken(tgt, 99, tok, propSpan); r.Outcome != OutcomeFail {
		t.Fatalf("expected FAIL before fix, got %+v", r)
	}
	// After fix -> PASS cleanly (unclosed SpanCollection+SpanElement close normally, elem1 drawn deterministically)!
	buggy = false
	if r := ReplayToken(tgt, 99, tok, propSpan); r.Outcome != OutcomePass {
		t.Fatalf("expected PASS after fix, got %+v", r)
	}
	saved := postDraw1
	if r := ReplayToken(tgt, 99, tok, func(rt *T) {
		rt.PushSpan(SpanCollection, "items")
		rt.PushSpan(SpanElement, "")
		_ = rt.DrawInt("elem0", 0, 100)
		rt.PopSpan()
		rt.PushSpan(SpanElement, "")
		postDraw2 = rt.DrawInt("elem1", 0, 100000)
		rt.PopSpan()
		rt.PopSpan()
	}); r.Outcome != OutcomePass || postDraw2 != saved {
		t.Fatalf("post-EOF seeded continuation not deterministic: %d vs %d (%+v)", saved, postDraw2, r)
	}

	// Case A2: Unexpected panic INSIDE an open SpanCollection + SpanAction -> NO synthetic unwind PopSpan!
	buggyPanic := true
	propPanic := func(rt *T) {
		rt.PushSpan(SpanCollection, "state")
		rt.PushSpan(SpanAction, "")
		_ = rt.DrawInt("step0", 0, 100)
		if buggyPanic {
			panic("unexpected nil deref in step0")
		}
		rt.PopSpan()
		rt.PushSpan(SpanAction, "")
		_ = rt.DrawInt("step1", 0, 100)
		rt.PopSpan()
		rt.PopSpan()
	}
	resP, tokP := RecordTrial(tgt, 8, propPanic)
	if resP.Outcome != OutcomeFail || !resP.IsPrefix {
		t.Fatalf("expected FAIL prefix token on panic, got %+v", resP)
	}
	if r := ReplayToken(tgt, 8, tokP, propPanic); r.Outcome != OutcomeFail {
		t.Fatalf("expected FAIL reproducing panic, got %+v", r)
	}
	buggyPanic = false
	if r := ReplayToken(tgt, 8, tokP, propPanic); r.Outcome != OutcomePass {
		t.Fatalf("expected PASS after fixing panic mid-SpanCollection, got %+v", r)
	}

	// Case B: Non-fatal Error followed immediately by Discard AT EOF (0 draws between)!
	buggyErr := true
	propErrDiscard := func(rt *T) {
		x := rt.DrawInt("x", 0, 100)
		if buggyErr && x >= 0 {
			rt.Errorf("non-fatal bug before discard")
		}
		rt.Discard("phase 2 N/A")
	}
	resB, tokB := RecordTrial(tgt, 11, propErrDiscard)
	if resB.Outcome != OutcomeFail || !resB.IsPrefix {
		t.Fatalf("Error+Discard must emit FAIL prefix token, got %+v", resB)
	}
	// Before fix: reports FAIL (Fail > Discard > Pass)!
	if r := ReplayToken(tgt, 11, tokB, propErrDiscard); r.Outcome != OutcomeFail {
		t.Fatalf("expected FAIL before fix, got %+v", r)
	}
	// After fix: Discard fires AT prefix EOF (cursor == len(tape)) -> returns PASS cleanly!
	buggyErr = false
	if r := ReplayToken(tgt, 11, tokB, propErrDiscard); r.Outcome != OutcomePass {
		t.Fatalf("expected PASS on Discard at prefix EOF after fix, got %+v", r)
	}

	// Case C: Post-EOF Filter uses bounded span-rewinding local retries (without ChoiceTree),
	// succeeding on satisfiable Filter and returning PASS cleanly on unsatisfiable Filter's Discard!
	propPostFilterOK := func(rt *T) {
		_ = rt.DrawInt("x", 0, 100)
		v := rt.DrawFilteredInt("even", 0, 100, func(v int64) bool { return v%2 == 0 })
		if v%2 != 0 {
			rt.Fatalf("filter invariant violated")
		}
	}
	if r := ReplayToken(tgt, 12, tokB, propPostFilterOK); r.Outcome != OutcomePass {
		t.Fatalf("expected post-EOF satisfiable Filter to PASS, got %+v", r)
	}
	propPostFilterUnsat := func(rt *T) {
		_ = rt.DrawInt("x", 0, 100)
		_ = rt.DrawFilteredInt("impossible", 0, 10, func(int64) bool { return false })
	}
	if r := ReplayToken(tgt, 12, tokB, propPostFilterUnsat); r.Outcome != OutcomePass {
		t.Fatalf("expected post-EOF unsatisfiable Filter Discard to PASS, got %+v", r)
	}

	// Case D: Discard BEFORE consuming recorded prefix (and without prior error) -> REPLAY_ERROR!
	propTwoDraws := func(rt *T) {
		_ = rt.DrawInt("a", 0, 100)
		_ = rt.DrawInt("b", 0, 100)
		rt.Fatalf("fail after 2 draws")
	}
	_, tokD := RecordTrial(tgt, 13, propTwoDraws)
	if r := ReplayToken(tgt, 13, tokD, func(rt *T) {
		_ = rt.DrawInt("a", 0, 100)
		rt.Discard("early discard before consuming b")
	}); r.Outcome != OutcomeReplayError {
		t.Fatalf("expected REPLAY_ERROR on Discard before prefix EOF, got %+v", r)
	}

	// Case E: Non-failing premature return before prefix EOF -> REPLAY_ERROR!
	if r := ReplayToken(tgt, 13, tokD, func(rt *T) {
		_ = rt.DrawInt("a", 0, 100)
	}); r.Outcome != OutcomeReplayError {
		t.Fatalf("expected REPLAY_ERROR on premature return before prefix EOF, got %+v", r)
	}

	// Case F: Cleanup Discard after non-fatal Errorf -> FAIL prefix token!
	buggyClean := true
	propCleanDiscard := func(rt *T) {
		rt.Cleanup(func() { rt.Discard("cleanup discard") })
		_ = rt.DrawInt("a", 0, 100)
		if buggyClean {
			rt.Errorf("body error")
		}
	}
	resF, tokF := RecordTrial(tgt, 14, propCleanDiscard)
	if resF.Outcome != OutcomeFail || !resF.IsPrefix {
		t.Fatalf("cleanup discard: expected FAIL prefix token, got %+v", resF)
	}
	if r := ReplayToken(tgt, 14, tokF, propCleanDiscard); r.Outcome != OutcomeFail {
		t.Fatalf("cleanup discard: expected FAIL before fix, got %+v", r)
	}
	buggyClean = false
	if r := ReplayToken(tgt, 14, tokF, propCleanDiscard); r.Outcome != OutcomePass {
		t.Fatalf("cleanup discard: expected PASS after fix, got %+v", r)
	}
}

// TestFlushReproRenderingAndReplay verifies t.FlushRepro() renders top-level SpanDraw
// summaries directly from Choice-IR and emits a valid replayable prefix token.
func TestFlushReproRenderingAndReplay(t *testing.T) {
	tgt := MakeTargetID("TestFlush", "propF", "TestFlush")
	var drawnA int64
	var drawnS string
	res, _ := RecordTrial(tgt, 21, func(rt *T) {
		drawnA = rt.DrawInt("count", 1, 100)
		drawnS = rt.DrawString("key", 2, 4, []rune("abc"))
		rt.FlushRepro()
		// Suppose SUT crashed with SIGSEGV right after FlushRepro(); on replay we run normally.
		_ = rt.DrawInt("afterCrash", 0, 50)
	})
	if !strings.Contains(res.FlushOutput, "ASSAY_REPLAY=\"assay1:") {
		t.Fatalf("missing ASSAY_REPLAY in FlushRepro output: %s", res.FlushOutput)
	}
	if !strings.Contains(res.FlushOutput, "draw count = ") || !strings.Contains(res.FlushOutput, "draw key = ") {
		t.Fatalf("missing IR-rendered draw lines in FlushRepro output:\n%s", res.FlushOutput)
	}
	// Extract the emitted token and verify strict replay reproduces (drawnA, drawnS) verbatim!
	start := strings.Index(res.FlushOutput, "assay1:")
	end := strings.IndexByte(res.FlushOutput[start:], '"')
	tok := res.FlushOutput[start : start+end]

	var repA int64
	var repS string
	repRes := ReplayToken(tgt, 21, tok, func(rt *T) {
		repA = rt.DrawInt("count", 1, 100)
		repS = rt.DrawString("key", 2, 4, []rune("abc"))
		_ = rt.DrawInt("afterCrash", 0, 50)
	})
	if repRes.Outcome != OutcomePass {
		t.Fatalf("FlushRepro replay failed: %+v", repRes)
	}
	if repA != drawnA || repS != drawnS {
		t.Fatalf("FlushRepro replay mismatch: got (%d,%q), want (%d,%q)", repA, repS, drawnA, drawnS)
	}
	// Verify EvFloatRank renders non-empty summary value too.
	flSummary := RenderFlushSummary([]Event{
		{Kind: EvPushSpan, SpanKind: SpanDraw, Tag: "rate"},
		{Kind: EvFloatRank, UintVal: 42},
		{Kind: EvPopSpan},
	})
	if !strings.Contains(flSummary, "draw rate = floatRank#42") {
		t.Fatalf("expected EvFloatRank rendered in FlushRepro summary, got %q", flSummary)
	}
}

// TestMalformedTokensAndDecompressionBomb verifies fail-closed token decoding.
func TestMalformedTokensAndDecompressionBomb(t *testing.T) {
	tgt := MakeTargetID("TestBad", "p", "TestBad")

	// Craft a decompression bomb: 2 MiB of zeros deflated to ~2 KB!
	var bombBuf bytes.Buffer
	fw, _ := flate.NewWriter(&bombBuf, flate.BestCompression)
	_, _ = fw.Write(bytes.Repeat([]byte{opBoolFalse}, 2<<20))
	_ = fw.Close()
	bombFrame := make([]byte, 25+bombBuf.Len())
	bombFrame[0] = flagDeflated
	binary.LittleEndian.PutUint64(bombFrame[1:9], tgt.TestNameHash)
	binary.LittleEndian.PutUint64(bombFrame[9:17], tgt.PropFuncHash)
	binary.LittleEndian.PutUint64(bombFrame[17:25], tgt.CallerFuncHash)
	copy(bombFrame[25:], bombBuf.Bytes())
	bombTok := TokenPrefix + base64.RawURLEncoding.EncodeToString(bombFrame)

	// Craft invalid UTF-8 string payload token:
	badUTF8Frame := make([]byte, 25+3)
	badUTF8Frame[25] = opRunes
	badUTF8Frame[26] = 1
	badUTF8Frame[27] = 0xff // invalid UTF-8 byte!
	badUTF8Tok := TokenPrefix + base64.RawURLEncoding.EncodeToString(badUTF8Frame)

	// Craft reserved flag bit token:
	resFlagFrame := make([]byte, 25)
	resFlagFrame[0] = 1 << 5
	resFlagTok := TokenPrefix + base64.RawURLEncoding.EncodeToString(resFlagFrame)

	// Craft complete token with unclosed span:
	unclosedFrame := make([]byte, 25+1)
	unclosedFrame[25] = byte(SpanDraw)
	unclosedTok := TokenPrefix + base64.RawURLEncoding.EncodeToString(unclosedFrame)

	// Craft unbalanced PopSpan token:
	popFrame := make([]byte, 25+1)
	popFrame[25] = opPopSpan
	popTok := TokenPrefix + base64.RawURLEncoding.EncodeToString(popFrame)

	// Craft flate token with trailing garbage bytes appended after valid deflate stream:
	var goodFlate bytes.Buffer
	fw2, _ := flate.NewWriter(&goodFlate, flate.BestCompression)
	_, _ = fw2.Write([]byte{opBoolTrue, opBoolFalse, opBoolTrue, opBoolFalse})
	_ = fw2.Close()
	trailFrame := make([]byte, 25+goodFlate.Len()+2)
	trailFrame[0] = flagDeflated
	copy(trailFrame[25:], goodFlate.Bytes())
	trailFrame[len(trailFrame)-2] = 0xde
	trailFrame[len(trailFrame)-1] = 0xad
	trailTok := TokenPrefix + base64.RawURLEncoding.EncodeToString(trailFrame)

	// Non-canonical base64url trailing pad bits (25-byte frame -> 34 chars, last char has 4 pad bits):
	nonCanon := EncodeToken(Token{Target: tgt}, false)
	// Flip lowest bit of final base64 char (unused trailing pad bit on 25-byte raw frame):
	lastIdx := len(nonCanon) - 1
	b64Chars := []byte(nonCanon)
	if b64Chars[lastIdx] == 'A' {
		b64Chars[lastIdx] = 'B'
	} else {
		b64Chars[lastIdx] = 'B' // 'B' = 0b000001 has bit 0 set (unused trailing pad bit!)
	}
	nonCanonTok := string(b64Chars)

	badTokens := []struct {
		name string
		tok  string
	}{
		{"wrong_version", "assay2:AAAA"},
		{"bad_base64", "assay1:!!!not-b64!!!"},
		{"non_canonical_b64_pad_bits", nonCanonTok},
		{"truncated_header", "assay1:AAAA"},
		{"reserved_flags", resFlagTok},
		{"decompression_bomb", bombTok},
		{"flate_trailing_garbage", trailTok},
		{"invalid_utf8", badUTF8Tok},
		{"unclosed_span_complete", unclosedTok},
		{"unbalanced_popspan", popTok},
	}

	for _, tc := range badTokens {
		if _, err := DecodeToken(tc.tok); err == nil {
			t.Errorf("%s: expected decode error, got nil", tc.name)
		}
	}
}
