package shrink

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"unicode"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/ir"
)

func TestShrinkEdgeContractsAndZeroMetaMode(t *testing.T) {
	orig := bareAlignedTape(ir.IntEvent(42))
	if res := checkedShrink(t, orig, Config{Budget: 0}, func(Tape) EvalResult { t.Fatal("should not call"); return EvalResult{} }); res.Trials != 0 || res.Best.Events[0].IntVal != 42 {
		t.Fatalf("Budget=0 failed: %+v", res)
	}
	if res := checkedShrink(t, orig, Config{Budget: 10}, nil); res.Trials != 0 || res.Best.Events[0].IntVal != 42 {
		t.Fatalf("nil eval failed: %+v", res)
	}

	resNilRec := checkedShrink(t, orig, Config{Budget: 50}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: cand.Events[0].IntVal >= 5}
	})
	if resNilRec.Best.Events[0].IntVal != 5 {
		t.Fatalf("nil-Recorded Shrink got %d, want 5", resNilRec.Best.Events[0].IntVal)
	}

	unbal := bareAlignedTape(ir.PopSpanEvent(), ir.IntEvent(100))
	resUnbal := checkedShrinkOpts(t, unbal, Config{Budget: 50}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: cand.Events[1].IntVal >= 7}
	})
	if resUnbal.Best.Events[1].IntVal != 7 {
		t.Fatalf("unbalanced tape primitive shrink got %d, want 7", resUnbal.Best.Events[1].IntVal)
	}

	// Wire-decoded Tape with aligned zero EventMeta shrinks all 7 primitives cleanly via fallback domains.
	noMeta := bareAlignedTape(
		ir.BoolEvent(true),
		ir.IntEvent(50),
		ir.UintEvent(60),
		ir.Float32Event(12.5),
		ir.Float64Event(24.5),
		ir.ChoiceEvent(3),
		ir.BytesEvent([]byte{9, 8, 7}),
		ir.RunesEvent("xyz"),
	)
	resNM := checkedShrink(t, noMeta, Config{Budget: 500}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true}
	})
	if resNM.Best.Events[0].BoolVal ||
		resNM.Best.Events[1].IntVal != 0 ||
		resNM.Best.Events[2].UintVal != 0 ||
		math.Float32frombits(uint32(resNM.Best.Events[3].UintVal)) != 0 ||
		math.Float64frombits(resNM.Best.Events[4].UintVal) != 0 ||
		resNM.Best.Events[5].UintVal != 0 ||
		len(resNM.Best.Events[6].BytesVal) != 0 ||
		resNM.Best.Events[7].StrVal != "" {
		t.Fatalf("zero-Meta shrink did not minimize all 7 primitives: %+v", resNM.Best.Events)
	}

	// Empty SpanCollection, open SpanCollection, zero-element SpanCollection, and nil-alpha BytesMeta/RunesMeta.
	emptyCol := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(0),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanSubslice, ""),
			ir.PopSpanEvent(),
			ir.BytesEvent([]byte{5, 4}),
			ir.RunesEvent("cb"),
		},
		Meta: []EventMeta{
			{}, {},
			{}, IntMeta(0, 5, 0), {},
			{}, {},
			BytesMeta(0, 5, nil),
			RunesMeta(0, 5, nil),
		},
	}
	resEmptyCol := checkedShrink(t, emptyCol, Config{Budget: 20}, func(cand Tape) EvalResult {
		if _, bal := ir.BuildSpanTree(cand.Events); !bal {
			t.Fatalf("emptyCol produced unbalanced candidate")
		}
		return EvalResult{}
	})
	if resEmptyCol.Best.Digest() != emptyCol.Digest() || resEmptyCol.Trials > 20 {
		t.Fatalf("emptyCol reject-only shrink altered best or exceeded budget: trials=%d", resEmptyCol.Trials)
	}

	// Open prefix SpanCollection exercises spanBodyEnd(nd.Open == true) without corrupting span tree.
	openCol := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(1),
			ir.PushSpanEvent(ir.SpanElement, ""),
			ir.IntEvent(9),
		},
		Meta: []EventMeta{{}, IntMeta(0, 5, 0), {}, IntMeta(0, 10, 0)},
	}
	resOpenCol := checkedShrink(t, openCol, Config{Budget: 20}, func(cand Tape) EvalResult {
		if _, bal := ir.BuildSpanTree(cand.Events); !bal {
			t.Fatalf("openCol produced unbalanced candidate: %+v", cand.Events)
		}
		return EvalResult{}
	})
	if resOpenCol.Best.Digest() != openCol.Digest() || resOpenCol.Trials == 0 {
		t.Fatalf("openCol shrink unexpected result: trials=%d", resOpenCol.Trials)
	}

	// Disjoint coupled Bytes/Runes & disjoint Int/Uint/Float ranges MUST NEVER propose a joint coupled move.
	abB := ir.ByteRangeAlphabet('a', 'b')
	abR := ir.CustomRuneAlphabet("ab")
	for _, ad := range seqTestAdapters() {
		resDisj := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ad.mkEv("aa"), ad.mkEv("aa")},
			Meta:   []EventMeta{ad.rangeMeta(1, 5, 'a', 'b'), ad.rangeMeta(1, 5, 'c', 'd')},
		}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
			if ad.readStr(cand.Events[0]) == ad.readStr(cand.Events[1]) {
				t.Fatalf("coupled %s proposed joint candidate on disjoint alphabets: %q", ad.name, ad.readStr(cand.Events[0]))
			}
			return EvalResult{}
		})
		if resDisj.Trials > 20 {
			t.Fatalf("disjoint %s exceeded budget: %d", ad.name, resDisj.Trials)
		}
	}
	for _, sc := range ordScalarTestAdapters() {
		resDisj := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{sc.mkEv(10), sc.mkEv(10)},
			Meta:   []EventMeta{sc.mkMeta(0, 5, 0), sc.mkMeta(20, 30, 20)},
		}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
			if sc.readV(cand.Events[0]) == sc.readV(cand.Events[1]) {
				t.Fatalf("coupled %s proposed joint candidate (%d,%d) on disjoint domains",
					sc.name, sc.readV(cand.Events[0]), sc.readV(cand.Events[1]))
			}
			return EvalResult{}
		})
		if sc.readV(resDisj.Best.Events[0]) != 10 {
			t.Fatalf("disjoint %s mutated best unexpectedly", sc.name)
		}
	}

	lo1, hi1, _ := ir.Float64RangeBounds(1.0, 2.0, 0)
	lo2, hi2, _ := ir.Float64RangeBounds(10.0, 20.0, 0)
	resDisjF := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.Float64Event(5.0), ir.Float64Event(5.0)},
		Meta:   []EventMeta{FloatMeta(0, lo1, hi1), FloatMeta(0, lo2, hi2)},
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		if cand.Events[0].UintVal == cand.Events[1].UintVal {
			t.Fatalf("shrinkFloatGroup proposed joint candidate (%g,%g) on disjoint domains",
				math.Float64frombits(cand.Events[0].UintVal), math.Float64frombits(cand.Events[1].UintVal))
		}
		return EvalResult{}
	})
	if math.Float64frombits(resDisjF.Best.Events[0].UintVal) != 5.0 {
		t.Fatalf("disjoint Float mutated best unexpectedly")
	}

	// Coupled Float with NaN when one member forbids NaN -> ir.FloatBitsToRank returns !ok and skips joint move.
	max64, _ := ir.FloatMaxRank(64, 0)
	max64NaN, _ := ir.FloatMaxRank(64, ir.FloatNaN)
	resNaNCoupled := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.Float64Event(math.NaN()), ir.Float64Event(math.NaN())},
		Meta:   []EventMeta{FloatMeta(0, 0, max64), FloatMeta(ir.FloatNaN, 0, max64NaN)},
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		if cand.Events[0].UintVal == cand.Events[1].UintVal {
			t.Fatalf("shrinkFloatGroup proposed joint candidate for forbidden NaN")
		}
		return EvalResult{}
	})
	if !math.IsNaN(math.Float64frombits(resNaNCoupled.Best.Events[0].UintVal)) {
		t.Fatalf("forbidden NaN coupled float mutated best unexpectedly")
	}

	// Coupled Float already at shrink target (curR == tgtR) consumes 0 trials.
	resZeroF := checkedShrink(t, Tape{
		Events: []ir.Event{ir.Float64Event(0), ir.Float64Event(0)},
		Meta:   []EventMeta{FloatMeta(0, 0, max64), FloatMeta(0, 0, max64)},
	}, Config{Budget: 20}, func(Tape) EvalResult { return EvalResult{} })
	if resZeroF.Trials != 0 {
		t.Fatalf("already-minimal coupled Float consumed %d trials, want 0", resZeroF.Trials)
	}

	// Single Float32 and Float64 out-of-flag seeds on a zero-spanning interval [-2.0, 2.0] (tgtR != minR and tgtR != maxR):
	// disallowed NaN clamps to tgtR (+0.0) via ir.ClampFloatBitsToRank (0 trials), while disallowed +Inf clamps to maxR != tgtR
	// and shrinks directly to +0.0 (or to +1.0 when 0.0 is rejected).
	spanLo32, spanHi32, _ := ir.Float32RangeBounds(-2.0, 2.0, 0)
	spanLo64, spanHi64, _ := ir.Float64RangeBounds(-2.0, 2.0, 0)
	for _, fc := range []struct {
		name  string
		nanEv ir.Event
		infEv ir.Event
		meta  EventMeta
		readV func(ir.Event) float64
	}{
		{
			name:  "Float32",
			nanEv: ir.Float32Event(float32(math.NaN())),
			infEv: ir.Float32Event(float32(math.Inf(+1))),
			meta:  FloatMeta(0, spanLo32, spanHi32),
			readV: func(ev ir.Event) float64 { return float64(math.Float32frombits(uint32(ev.UintVal))) },
		},
		{
			name:  "Float64",
			nanEv: ir.Float64Event(math.NaN()),
			infEv: ir.Float64Event(math.Inf(+1)),
			meta:  FloatMeta(0, spanLo64, spanHi64),
			readV: func(ev ir.Event) float64 { return math.Float64frombits(ev.UintVal) },
		},
	} {
		resClampNaN := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{fc.nanEv},
			Meta:   []EventMeta{fc.meta},
		}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(Tape) EvalResult { return EvalResult{} })
		if resClampNaN.Trials != 0 {
			t.Fatalf("out-of-flag %s NaN clamped to tgtR consumed %d trials, want 0", fc.name, resClampNaN.Trials)
		}
		resClampInfZero := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{fc.infEv},
			Meta:   []EventMeta{fc.meta},
		}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(Tape) EvalResult {
			return EvalResult{Accepted: true}
		})
		if got := fc.readV(resClampInfZero.Best.Events[0]); got != 0.0 || math.Signbit(got) {
			t.Fatalf("out-of-flag %s +Inf failed to shrink to +0.0: got %v", fc.name, got)
		}
		resClampInfOne := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{fc.infEv},
			Meta:   []EventMeta{fc.meta},
		}, Config{Budget: 64}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
			return EvalResult{Accepted: fc.readV(cand.Events[0]) >= 1.0}
		})
		if got := fc.readV(resClampInfOne.Best.Events[0]); got != 1.0 {
			t.Fatalf("out-of-flag %s +Inf clamped to maxR failed to shrink to 1.0: got %v", fc.name, got)
		}
	}

	// Coupled Uint with singleton b domain (zero headroom on b): shrinkPairDelta skips without modifying b.
	resZeroHead := checkedShrink(t, Tape{
		Events: []ir.Event{ir.UintEvent(50), ir.UintEvent(10)},
		Meta:   []EventMeta{UintMeta(0, 100, 0), UintMeta(10, 10, 10)},
	}, Config{Budget: 20}, func(cand Tape) EvalResult {
		if cand.Events[1].UintVal != 10 {
			t.Fatalf("zero-headroom paired-delta mutated singleton b to %d", cand.Events[1].UintVal)
		}
		return EvalResult{}
	})
	if resZeroHead.Best.Events[0].UintVal != 50 {
		t.Fatalf("zero-headroom reject-only shrink mutated best")
	}

	// Eval dynamically shrinking/rewriting tape mid-pass exercises all isKind/allKind/headroom guards cleanly.
	for _, tc := range []Tape{
		// Two groups so group 1's shortened Recorded forces group 2 to hit entry !allKind,
		// while accepting on trial 2 (mid-binary-search) hits tryAll !allKind!
		{Events: []ir.Event{ir.IntEvent(10), ir.IntEvent(10), ir.IntEvent(20), ir.IntEvent(20)}, Meta: []EventMeta{IntMeta(0, 30, 0), IntMeta(0, 30, 0), IntMeta(0, 30, 0), IntMeta(0, 30, 0)}},
		{Events: []ir.Event{ir.UintEvent(10), ir.UintEvent(10), ir.UintEvent(20), ir.UintEvent(20)}, Meta: []EventMeta{UintMeta(0, 40, 0), UintMeta(0, 40, 0), UintMeta(0, 40, 0), UintMeta(0, 40, 0)}},
		{Events: []ir.Event{ir.Float64Event(5.0), ir.Float64Event(5.0), ir.Float64Event(9.0), ir.Float64Event(9.0)}, Meta: []EventMeta{FloatMeta(0, 0, max64), FloatMeta(0, 0, max64), FloatMeta(0, 0, max64), FloatMeta(0, 0, max64)}},
		{Events: []ir.Event{ir.BytesEvent([]byte("bb")), ir.BytesEvent([]byte("bb")), ir.BytesEvent([]byte("ba")), ir.BytesEvent([]byte("ba"))}, Meta: []EventMeta{BytesMeta(2, 10, &abB), BytesMeta(2, 10, &abB), BytesMeta(2, 10, &abB), BytesMeta(2, 10, &abB)}},
		{Events: []ir.Event{ir.RunesEvent("bb"), ir.RunesEvent("bb"), ir.RunesEvent("ba"), ir.RunesEvent("ba")}, Meta: []EventMeta{RunesMeta(2, 10, &abR), RunesMeta(2, 10, &abR), RunesMeta(2, 10, &abR), RunesMeta(2, 10, &abR)}},
		{Events: []ir.Event{ir.IntEvent(10), ir.IntEvent(30)}, Meta: []EventMeta{IntMeta(0, 50, 0), IntMeta(0, 50, 0)}},
		{Events: []ir.Event{ir.IntEvent(10)}, Meta: []EventMeta{IntMeta(0, 50, 0)}},
		{Events: []ir.Event{ir.UintEvent(10)}, Meta: []EventMeta{UintMeta(0, 50, 0)}},
		{Events: []ir.Event{ir.Float64Event(10.0)}, Meta: []EventMeta{FloatMeta(0, 0, max64)}},
		{Events: []ir.Event{ir.BytesEvent([]byte("bb"))}, Meta: []EventMeta{BytesMeta(2, 10, &abB)}},
		{Events: []ir.Event{ir.RunesEvent("bb")}, Meta: []EventMeta{RunesMeta(2, 10, &abR)}},
	} {
		// Accept on trial 2 (after target fails and first binary-search mid runs) with a 1-event Bool tape,
		// so both tryAll/tryV inside the active binary-search loop AND subsequent groups hit isKind/allKind == false!
		calls := 0
		res := checkedShrinkOpts(t, tc, Config{Budget: 20}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			calls++
			if calls == 2 {
				return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}}
			}
			return EvalResult{}
		})
		if len(res.Best.Events) != 1 || res.Best.Events[0].Kind != ir.EvBool {
			t.Fatalf("dynamic tape rewrite produced unexpected best: %+v", res.Best.Events)
		}
	}
	// Eval mutating a later group's value in-place (preserving length/kind) hits value-drift guards
	// in shrinkFloatGroup, shrinkCoupledBytes, and shrinkCoupledRunes, and shrinking bounds in shrinkPairDelta.
	{
		calls := 0
		res := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.Float64Event(5.0), ir.Float64Event(5.0), ir.Float64Event(9.0), ir.Float64Event(9.0)},
			Meta:   []EventMeta{FloatMeta(0, 0, max64), FloatMeta(0, 0, max64), FloatMeta(0, 0, max64), FloatMeta(0, 0, max64)},
		}, Config{Budget: 20}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			calls++
			if calls == 1 {
				rec := cand.Clone()
				rec.Events[3] = ir.Float64Event(12.0) // breaks group 2 equality!
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if math.Float64frombits(res.Best.Events[3].UintVal) != 12.0 {
			t.Fatalf("value-drift Float64 Recorded did not commit: got %g", math.Float64frombits(res.Best.Events[3].UintVal))
		}
	}
	{
		calls := 0
		res := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.BytesEvent([]byte("bb")), ir.BytesEvent([]byte("bb")), ir.BytesEvent([]byte("ba")), ir.BytesEvent([]byte("ba"))},
			Meta:   []EventMeta{BytesMeta(2, 10, &abB), BytesMeta(2, 10, &abB), BytesMeta(2, 10, &abB), BytesMeta(2, 10, &abB)},
		}, Config{Budget: 20}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			calls++
			if calls == 1 {
				rec := cand.Clone()
				rec.Events[3] = ir.BytesEvent([]byte("ab")) // breaks group 2 equality!
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if string(res.Best.Events[3].BytesVal) != "ab" {
			t.Fatalf("value-drift Bytes Recorded did not commit: got %q", res.Best.Events[3].BytesVal)
		}
	}
	{
		calls := 0
		res := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.RunesEvent("bb"), ir.RunesEvent("bb"), ir.RunesEvent("ba"), ir.RunesEvent("ba")},
			Meta:   []EventMeta{RunesMeta(2, 10, &abR), RunesMeta(2, 10, &abR), RunesMeta(2, 10, &abR), RunesMeta(2, 10, &abR)},
		}, Config{Budget: 20}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			calls++
			if calls == 1 {
				rec := cand.Clone()
				rec.Events[3] = ir.RunesEvent("ab") // breaks group 2 equality!
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if res.Best.Events[3].StrVal != "ab" {
			t.Fatalf("value-drift Runes Recorded did not commit: got %q", res.Best.Events[3].StrVal)
		}
	}
	{
		// shrinkIntAt & shrinkPairDelta: accept narrowing Recorded domain to singleton [narrowedVal, narrowedVal]
		// so subsequent iterations must not step draw 0 outside its newly narrowed Recorded domain.
		narrowed := false
		var narrowedVal int64
		res := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(150)},
			Meta:   []EventMeta{IntMeta(0, 200, 0), IntMeta(0, 200, 0)},
		}, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			if !narrowed && cand.Events[0].IntVal == 50 && cand.Events[1].IntVal == 150 {
				narrowed = true
				narrowedVal = 50
				rec := cand.Clone()
				rec.Meta[0] = IntMeta(50, 50, 50)
				return EvalResult{Accepted: true, Recorded: rec}
			}
			if narrowed && cand.Events[0].IntVal != narrowedVal {
				t.Fatalf("shrinkIntAt stepped draw 0 outside narrowed singleton [%d,%d]: got %d",
					narrowedVal, narrowedVal, cand.Events[0].IntVal)
			}
			return EvalResult{}
		})
		if res.Best.Events[0].IntVal != 50 {
			t.Fatalf("narrowed shrinkIntAt best got %d, want 50", res.Best.Events[0].IntVal)
		}
	}
	{
		// shrinkPairDelta specifically: reject single-draw Pass 4, accept Pass 6 paired-delta mid (50, 100)
		// with narrowed Recorded singleton [50, 50] so the next paired-delta step hits !fitA || !fitB cleanly.
		narrowed := false
		res := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(150)},
			Meta:   []EventMeta{IntMeta(0, 200, 0), IntMeta(0, 200, 0)},
		}, Config{Budget: 40}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			if !narrowed && cand.Events[0].IntVal == 50 && cand.Events[1].IntVal == 100 {
				narrowed = true
				rec := cand.Clone()
				rec.Meta[0] = IntMeta(50, 50, 0)
				return EvalResult{Accepted: true, Recorded: rec}
			}
			if narrowed && cand.Events[0].IntVal != 50 {
				t.Fatalf("shrinkPairDelta stepped draw 0 outside narrowed singleton [50,50]: got %d", cand.Events[0].IntVal)
			}
			return EvalResult{}
		})
		if !narrowed || res.Best.Events[0].IntVal != 50 || res.Best.Events[1].IntVal != 100 {
			t.Fatalf("narrowed shrinkPairDelta best got (%d,%d), want (50,100)", res.Best.Events[0].IntVal, res.Best.Events[1].IntVal)
		}
	}
	{
		// shrinkPairDelta dynamic tape shortening to [Bool(false)] during Pass 6 exercises readOrderedU64 !isKind & len(rec)<prevLen.
		res := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.IntEvent(10), ir.IntEvent(30)},
			Meta:   []EventMeta{IntMeta(0, 50, 0), IntMeta(0, 50, 0)},
		}, Config{Budget: 40}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			if len(cand.Events) == 2 && cand.Events[0].IntVal == 5 && cand.Events[1].IntVal == 25 {
				return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}}
			}
			return EvalResult{}
		})
		if len(res.Best.Events) != 1 || res.Best.Events[0].Kind != ir.EvBool {
			t.Fatalf("shrinkPairDelta dynamic shortening failed: %+v", res.Best.Events)
		}
	}
	{
		// shrinkFloatAt dynamically narrowed Recorded domain prevents stepping below new minR.
		loF, hiF, _ := ir.Float64RangeBounds(0.0, 20.0, 0)
		loNarrow, hiNarrow, _ := ir.Float64RangeBounds(5.0, 20.0, 0)
		narrowed := false
		res := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.Float64Event(10.0)},
			Meta:   []EventMeta{FloatMeta(0, loF, hiF)},
		}, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			v := math.Float64frombits(cand.Events[0].UintVal)
			if narrowed && v < 5.0 {
				t.Fatalf("shrinkFloatAt stepped below narrowed Recorded min 5.0: got %g", v)
			}
			if !narrowed && v == 5.0 {
				narrowed = true
				rec := cand.Clone()
				rec.Meta[0] = FloatMeta(0, loNarrow, hiNarrow)
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if !narrowed || math.Float64frombits(res.Best.Events[0].UintVal) != 5.0 {
			t.Fatalf("narrowed shrinkFloatAt got %g (narrowed=%v), want 5.0", math.Float64frombits(res.Best.Events[0].UintVal), narrowed)
		}
	}
	{
		// shrinkUintAt dynamically narrowed Recorded domain prevents stepping below new minV.
		narrowed := false
		res := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.UintEvent(100)},
			Meta:   []EventMeta{UintMeta(0, 200, 0)},
		}, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			v := cand.Events[0].UintVal
			if narrowed && v < 50 {
				t.Fatalf("shrinkUintAt stepped below narrowed Recorded min 50: got %d", v)
			}
			if !narrowed && v == 50 {
				narrowed = true
				rec := cand.Clone()
				rec.Meta[0] = UintMeta(50, 200, 50)
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if !narrowed || res.Best.Events[0].UintVal != 50 {
			t.Fatalf("narrowed shrinkUintAt got %d (narrowed=%v), want 50", res.Best.Events[0].UintVal, narrowed)
		}
	}
	{
		// shrinkFloatAt dynamic FloatFlags change in Recorded prevents reusing stale rank space.
		// Initial range [-20.0, 20.0] with FloatInf (target +0.0), and on accepting 5.0 Recorded switches
		// to 0.0 with FloatMeta(0, 0, max64) (< 10.0 under target +0.0, and already at target +0.0 so
		// pass 2 takes 0 trials and any post-switch eval call can only come from pass 1 ignoring fl != flags).
		loInf, hiInf, _ := ir.Float64RangeBounds(-20.0, 20.0, ir.FloatInf)
		switched := false
		res := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.Float64Event(10.0)},
			Meta:   []EventMeta{FloatMeta(ir.FloatInf, loInf, hiInf)},
		}, Config{Budget: 15}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			v := math.Float64frombits(cand.Events[0].UintVal)
			if switched {
				t.Fatalf("shrinkFloatAt proposed %g after Recorded changed FloatFlags from FloatInf to 0", v)
			}
			if v == 5.0 {
				switched = true
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: []ir.Event{ir.Float64Event(0.0)},
						Meta:   []EventMeta{FloatMeta(0, 0, max64)},
					},
				}
			}
			return EvalResult{}
		})
		if !switched || math.Float64frombits(res.Best.Events[0].UintVal) != 0.0 {
			t.Fatalf("flag-switch shrinkFloatAt got %g (switched=%v), want 0.0", math.Float64frombits(res.Best.Events[0].UintVal), switched)
		}
	}
	// stopOnFirst==false binary-search + ddmin + tgt skip + repeated-tgt skip on Bytes & Runes!
	azB := ir.ByteRangeAlphabet('a', 'z')
	resBMid := checkedShrink(t, Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("aaaaefxxxx"))},
		Meta:   []EventMeta{BytesMeta(2, 20, &azB)},
	}, Config{Budget: 400}, func(cand Tape) EvalResult {
		b := cand.Events[0].BytesVal
		hasE, hasF := false, false
		for _, ch := range b {
			if ch == 'e' {
				hasE = true
			}
			if ch == 'f' {
				hasF = true
			}
		}
		return EvalResult{Accepted: len(b) >= 4 && hasE && hasF}
	})
	if string(resBMid.Best.Events[0].BytesVal) != "aaef" {
		t.Fatalf("Bytes mid-slice binary-search+ddmin+tgt produced %q, want \"aaef\"", resBMid.Best.Events[0].BytesVal)
	}
	u8 := ir.UTF8Alphabet()
	resRMid := checkedShrink(t, Tape{
		Events: []ir.Event{ir.RunesEvent("aaaaefxxxx")},
		Meta:   []EventMeta{RunesMeta(2, 20, &u8)},
	}, Config{Budget: 400}, func(cand Tape) EvalResult {
		rs := []rune(cand.Events[0].StrVal)
		hasE, hasF := false, false
		for _, ch := range rs {
			if ch == 'e' {
				hasE = true
			}
			if ch == 'f' {
				hasF = true
			}
		}
		return EvalResult{Accepted: len(rs) >= 4 && hasE && hasF}
	})
	if resRMid.Best.Events[0].StrVal != "aaef" {
		t.Fatalf("Runes mid-slice repeated-tgt produced %q, want \"aaef\"", resRMid.Best.Events[0].StrVal)
	}
	// Single negative Int positive-mirror probe (-50 -> 50 -> 10 when |x| >= 10).
	resNegSingle := checkedShrink(t, Tape{
		Events: []ir.Event{ir.IntEvent(-50)},
		Meta:   []EventMeta{IntMeta(-100, 100, 0)},
	}, Config{Budget: 100}, func(cand Tape) EvalResult {
		v := cand.Events[0].IntVal
		return EvalResult{Accepted: v >= 10 || v <= -10}
	})
	if resNegSingle.Best.Events[0].IntVal != 10 {
		t.Fatalf("single negative Int mirror shrunk to %d, want 10", resNegSingle.Best.Events[0].IntVal)
	}

	// Non-monotonic element dedup on Bytes & Runes (Step 2 binary search cannot reach 'b'
	// from 'z' because intermediate values fail, so Step 3 element dedup jumps straight to "bb"!).
	resNonMonoB := checkedShrink(t, Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("zb"))},
		Meta:   []EventMeta{BytesMeta(2, 2, &azB)},
	}, Config{Budget: 200}, func(cand Tape) EvalResult {
		b := cand.Events[0].BytesVal
		return EvalResult{Accepted: string(b) == "zb" || (len(b) == 2 && b[0] == b[1] && b[0] >= 'b')}
	})
	if string(resNonMonoB.Best.Events[0].BytesVal) != "bb" {
		t.Fatalf("non-monotonic Bytes element dedup produced %q, want \"bb\"", resNonMonoB.Best.Events[0].BytesVal)
	}
	resNonMonoR := checkedShrink(t, Tape{
		Events: []ir.Event{ir.RunesEvent("zb")},
		Meta:   []EventMeta{RunesMeta(2, 2, &u8)},
	}, Config{Budget: 200}, func(cand Tape) EvalResult {
		s := cand.Events[0].StrVal
		rs := []rune(s)
		return EvalResult{Accepted: s == "zb" || (len(rs) == 2 && rs[0] == rs[1] && rs[0] >= 'b')}
	})
	if resNonMonoR.Best.Events[0].StrVal != "bb" {
		t.Fatalf("non-monotonic Runes element dedup produced %q, want \"bb\"", resNonMonoR.Best.Events[0].StrVal)
	}

	// Coupled & single Bytes/Runes dynamic tape type-replacement during shrinkSliceLen (calls==3,
	// mid=2) forces the next shrinkSliceLen iteration to hit tryAll/tryBytes/tryRunes !allKind/!isKind.
	for _, tc := range []Tape{
		{Events: []ir.Event{ir.BytesEvent([]byte("bbbb")), ir.BytesEvent([]byte("bbbb"))}, Meta: []EventMeta{BytesMeta(1, 10, &abB), BytesMeta(1, 10, &abB)}},
		{Events: []ir.Event{ir.RunesEvent("bbbb"), ir.RunesEvent("bbbb")}, Meta: []EventMeta{RunesMeta(1, 10, &abR), RunesMeta(1, 10, &abR)}},
		{Events: []ir.Event{ir.BytesEvent([]byte("bbbb"))}, Meta: []EventMeta{BytesMeta(1, 10, &abB)}},
		{Events: []ir.Event{ir.RunesEvent("bbbb")}, Meta: []EventMeta{RunesMeta(1, 10, &abR)}},
	} {
		calls := 0
		res := checkedShrinkOpts(t, tc, Config{Budget: 20}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			calls++
			if calls == 3 {
				return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}}
			}
			return EvalResult{}
		})
		if len(res.Best.Events) != 1 || res.Best.Events[0].Kind != ir.EvBool {
			t.Fatalf("shrinkSliceLen dynamic type-replacement did not commit: %+v", res.Best.Events)
		}
	}

	// Float where curExp == tgtExp (range [1.0, 2.0], cur=1.5, tgt=1.0 -> both exp==1023) preserves bounds.
	resSameExp := checkedShrink(t, Tape{Events: []ir.Event{ir.Float64Event(1.5)}, Meta: []EventMeta{FloatMeta(0, lo1, hi1)}}, Config{Budget: 20}, func(cand Tape) EvalResult {
		v := math.Float64frombits(cand.Events[0].UintVal)
		if v < 1.0 || v > 2.0 {
			t.Fatalf("same-exp Float64 escaped [1,2]: %g", v)
		}
		return EvalResult{}
	})
	if math.Float64frombits(resSameExp.Best.Events[0].UintVal) != 1.5 {
		t.Fatalf("reject-only same-exp Float64 mutated best")
	}
	// Out-of-alphabet byte inside synthetic EvBytes skips element binary search without crashing.
	resOOB := checkedShrinkOpts(t, Tape{Events: []ir.Event{ir.BytesEvent([]byte("zz")), ir.BytesEvent([]byte("zz"))}, Meta: []EventMeta{BytesMeta(2, 2, &abB), BytesMeta(2, 2, &abB)}}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		return EvalResult{}
	})
	if string(resOOB.Best.Events[0].BytesVal) != "zz" || resOOB.Trials > 20 {
		t.Fatalf("out-of-alphabet Bytes reject-only shrink failed: trials=%d", resOOB.Trials)
	}
	// Out-of-alphabet rune >= alpha0.Target() ('a') when interval intersection ('A'..'C') lies strictly
	// below 'a' (plus dynamic Recorded narrowing from UTF8 to 'A'..'C' mid-search): every coupled proposal
	// MUST remain strictly inside 'A'..'C' (never proposing '\x00' outside shared).
	u8All := ir.UTF8Alphabet()
	acTable := mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{{Lo: 'A', Hi: 'C', Stride: 1}}})
	resOOBRune := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.RunesEvent("\u0200"), ir.RunesEvent("\u0200")},
		Meta:   []EventMeta{RunesMeta(1, 1, &u8All), RunesMeta(1, 1, &acTable)},
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		if cand.Events[0].StrVal == cand.Events[1].StrVal {
			for _, ch := range cand.Events[0].StrVal {
				if !acTable.Contains(ch) {
					t.Fatalf("coupled Runes proposed out-of-intersection rune %U outside 'A'..'C'", ch)
				}
			}
		}
		return EvalResult{}
	})
	if resOOBRune.Best.Events[0].StrVal != "\u0200" {
		t.Fatalf("out-of-alphabet Runes reject-only mutated best to %q", resOOBRune.Best.Events[0].StrVal)
	}
	narrowedAC := false
	resNarrowAC := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.RunesEvent("\u0200\u0200"), ir.RunesEvent("\u0200\u0200")},
		Meta:   []EventMeta{RunesMeta(2, 2, &u8All), RunesMeta(2, 2, &u8All)},
	}, Config{Budget: 80}, shrinkAuditOpts{allowMalformedRecorded: true, nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		s0, s1 := cand.Events[0].StrVal, cand.Events[1].StrVal
		if s0 != s1 {
			return EvalResult{}
		}
		rs := []rune(s0)
		if narrowedAC && len(rs) == 2 && !acTable.Contains(rs[1]) {
			t.Fatalf("narrowed coupled Runes proposed out-of-intersection rune %U at pos 1 in %q", rs[1], s0)
		}
		if (!narrowedAC && len(rs) == 2 && rs[0] == 'a' && rs[1] == '\u0200') ||
			(len(rs) == 2 && rs[0] == 'C' && rs[1] >= 'A' && rs[1] <= 'B') {
			narrowedAC = true
			clamped := "C" + string(rs[1])
			rec := cand.Clone()
			rec.Events[0] = ir.RunesEvent(clamped)
			rec.Events[1] = ir.RunesEvent(clamped)
			rec.Meta[1] = RunesMeta(2, 2, &acTable)
			return EvalResult{Accepted: true, Recorded: rec}
		}
		return EvalResult{}
	})
	if !narrowedAC || resNarrowAC.Best.Events[0].StrVal != "CB" {
		t.Fatalf("narrowed UTF8 x 'A'..'C' coupled Runes got narrowed=%v best=%q, want \"CB\"",
			narrowedAC, resNarrowAC.Best.Events[0].StrVal)
	}
	// Symmetric cur < alpha0.Target() ('a') out-of-alphabet control when interval intersection ('x'..'z')
	// lies strictly above 'a' while alpha0 contains '\x00' (not 'B'): MUST NOT propose '\x00' outside 'x'..'z'!
	nulLowerTable := mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{
		{Lo: 0, Hi: 0, Stride: 1},
		{Lo: 'a', Hi: 'z', Stride: 1},
	}})
	xyzOnlyTable := mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{{Lo: 'x', Hi: 'z', Stride: 1}}})
	resOOBRuneNeg := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.RunesEvent("B"), ir.RunesEvent("B")},
		Meta:   []EventMeta{RunesMeta(1, 1, &nulLowerTable), RunesMeta(1, 1, &xyzOnlyTable)},
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		if cand.Events[0].StrVal == cand.Events[1].StrVal {
			for _, ch := range cand.Events[0].StrVal {
				if !xyzOnlyTable.Contains(ch) {
					t.Fatalf("coupled Runes (cur < tgt0) proposed out-of-intersection rune %U outside 'x'..'z'", ch)
				}
			}
		}
		return EvalResult{}
	})
	if resOOBRuneNeg.Best.Events[0].StrVal != "B" {
		t.Fatalf("out-of-alphabet Runes (cur < tgt0) reject-only mutated best to %q", resOOBRuneNeg.Best.Events[0].StrVal)
	}
	// Tier-2 SpanRecursive skip when child already matched Tier-1 (same GenID and Tag, eval always rejects).
	expr1 := buildExprTape(1, 5, 0x99, "pkg.Expr")
	resExpr1 := checkedShrink(t, expr1, Config{Budget: 50}, func(cand Tape) EvalResult {
		if _, bal := ir.BuildSpanTree(cand.Events); !bal {
			t.Fatalf("SpanRecursive candidate unbalanced")
		}
		return EvalResult{}
	})
	if resExpr1.Best.Digest() != expr1.Digest() {
		t.Fatalf("reject-only SpanRecursive mutated best")
	}
	// stepOrderedU64 overflow/underflow/out-of-bounds guard white-box check.
	if _, ok := stepOrderedU64(10, 5, 20, 10, 1); ok {
		t.Fatalf("stepOrderedU64 underflow returned ok=true")
	}
	if _, ok := stepOrderedU64(10, 5, 20, 15, -1); ok {
		t.Fatalf("stepOrderedU64 overflow returned ok=true")
	}
	if _, ok := stepOrderedU64(2, 5, 20, 1, -1); ok {
		t.Fatalf("stepOrderedU64 cur<mn returned ok=true")
	}
	if _, ok := stepOrderedU64(25, 5, 20, 1, 1); ok {
		t.Fatalf("stepOrderedU64 cur>mx returned ok=true")
	}
	// runeShrinkOrder rejects out-of-alphabet runes for non-custom alphabets.
	if _, ok := runeShrinkOrder(ir.ASCIIAlphabet(), 'Ω'); ok {
		t.Fatalf("runeShrinkOrder accepted non-ASCII rune under ASCIIAlphabet")
	}
	// Standalone empty-cursor precondition guard on binarySearchRuneInSharedAlpha (interval mode).
	u8Guard, ascGuard := ir.UTF8Alphabet(), ir.ASCIIAlphabet()
	(&shrinkState{budget: 5}).binarySearchRuneInSharedAlpha(&u8Guard, &ascGuard, func() (rune, bool) { return 0, false }, func(rune) bool {
		t.Fatal("binarySearchRuneInSharedAlpha called tryCh on empty getCur")
		return false
	})
	// clampFloatBoundInward full-table white-box check across 32/64 bits (in-domain, NaN, +/-Inf, +/-subnormals, isMin/!isMin).
	negZ64, _ := ir.FloatNegZeroRank(64, 0)
	posZ64, _ := ir.FloatPosZeroRank(64, 0)
	negZ32, _ := ir.FloatNegZeroRank(32, 0)
	posZ32, _ := ir.FloatPosZeroRank(32, 0)
	max64NoSpecial, _ := ir.FloatMaxRank(64, 0)
	max32NoSpecial, _ := ir.FloatMaxRank(32, 0)
	inDom64Neg, _ := ir.Float64ToRank(-100.0, 0)
	inDom64Pos, _ := ir.Float64ToRank(2.5, 0)
	inDom64Sub, _ := ir.FloatBitsToRank(64, 0x0000000000000001, ir.FloatSubnormal)
	inDom32Neg, _ := ir.Float32ToRank(-100.0, 0)
	inDom32Pos, _ := ir.Float32ToRank(2.5, 0)
	inDom32SubPos, _ := ir.FloatBitsToRank(32, 0x00000001, ir.FloatSubnormal)
	inDom32SubNeg, _ := ir.FloatBitsToRank(32, 0x80000001, ir.FloatSubnormal)
	for _, tc := range []struct {
		bits  uint8
		flags ir.FloatFlags
		raw   uint64
		isMin bool
		wantR uint64
		want  bool
	}{
		{64, 0, math.Float64bits(-100.0), true, inDom64Neg, true},
		{64, 0, math.Float64bits(2.5), false, inDom64Pos, true},
		{64, ir.FloatSubnormal, 0x0000000000000001, true, inDom64Sub, true},
		{64, 0, math.Float64bits(math.NaN()), true, 0, false},
		{64, 0, math.Float64bits(math.NaN()), false, max64NoSpecial, true},
		{64, 0, math.Float64bits(math.Inf(-1)), true, 0, true},
		{64, 0, math.Float64bits(math.Inf(-1)), false, 0, false},
		{64, 0, math.Float64bits(math.Inf(+1)), true, 0, false},
		{64, 0, math.Float64bits(math.Inf(+1)), false, max64NoSpecial, true},
		{64, 0, 0x8000000000000001, true, negZ64, true},
		{64, 0, 0x0000000000000001, true, posZ64 + 1, true},
		{64, 0, 0x8000000000000001, false, negZ64 - 1, true},
		{64, 0, 0x0000000000000001, false, posZ64, true},
		{64, ir.FloatNaN, math.Float64bits(math.Inf(+1)), false, max64NoSpecial, true},
		{32, 0, uint64(math.Float32bits(-100.0)), true, inDom32Neg, true},
		{32, 0, uint64(math.Float32bits(2.5)), false, inDom32Pos, true},
		{32, ir.FloatSubnormal, 0x00000001, true, inDom32SubPos, true},
		{32, ir.FloatSubnormal, 0x80000001, false, inDom32SubNeg, true},
		{32, 0, uint64(math.Float32bits(float32(math.NaN()))), true, 0, false},
		{32, 0, uint64(math.Float32bits(float32(math.NaN()))), false, max32NoSpecial, true},
		{32, 0, uint64(math.Float32bits(float32(math.Inf(-1)))), true, 0, true},
		{32, 0, uint64(math.Float32bits(float32(math.Inf(-1)))), false, 0, false},
		{32, 0, uint64(math.Float32bits(float32(math.Inf(+1)))), true, 0, false},
		{32, 0, uint64(math.Float32bits(float32(math.Inf(+1)))), false, max32NoSpecial, true},
		{32, 0, 0x80000001, true, negZ32, true},
		{32, 0, 0x00000001, true, posZ32 + 1, true},
		{32, 0, 0x80000001, false, negZ32 - 1, true},
		{32, 0, 0x00000001, false, posZ32, true},
		{32, ir.FloatNaN, uint64(math.Float32bits(float32(math.Inf(+1)))), false, max32NoSpecial, true},
	} {
		gotR, gotOK := clampFloatBoundInward(tc.bits, tc.flags, tc.raw, tc.isMin)
		if gotOK != tc.want || (gotOK && gotR != tc.wantR) {
			t.Fatalf("clampFloatBoundInward(%d,%v,0x%x,%v) = (%d,%v), want (%d,%v)",
				tc.bits, tc.flags, tc.raw, tc.isMin, gotR, gotOK, tc.wantR, tc.want)
		}
	}
	// Coupled float where one member's domain is strictly [+Inf, +Inf] while the other forbids Inf
	// must skip joint shrinking cleanly without proposing an equal pair.
	max64Inf, _ := ir.FloatMaxRank(64, ir.FloatInf)
	resInfDisj := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.Float64Event(5.0), ir.Float64Event(5.0)},
		Meta:   []EventMeta{FloatMeta(0, 0, max64), FloatMeta(ir.FloatInf, max64Inf, max64Inf)},
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		if cand.Events[0].UintVal == cand.Events[1].UintVal {
			t.Fatalf("shrinkFloatGroup proposed joint move when clampFloatBoundInward returned !okMin")
		}
		return EvalResult{}
	})
	if resInfDisj.Trials > 20 {
		t.Fatalf("singleton +Inf coupled float exceeded budget: %d", resInfDisj.Trials)
	}
	// Budget=1 on single Int/Uint/negative-Int/Float stops strictly after 1 trial without altering best.
	for _, tc := range []Tape{
		{Events: []ir.Event{ir.IntEvent(10)}, Meta: []EventMeta{IntMeta(0, 20, 0)}},
		{Events: []ir.Event{ir.UintEvent(10)}, Meta: []EventMeta{UintMeta(0, 20, 0)}},
		{Events: []ir.Event{ir.IntEvent(-10)}, Meta: []EventMeta{IntMeta(-20, 20, 0)}},
		{Events: []ir.Event{ir.Float64Event(1.5)}, Meta: []EventMeta{FloatMeta(0, lo1, hi1)}},
	} {
		res1 := checkedShrink(t, tc, Config{Budget: 1}, func(Tape) EvalResult { return EvalResult{} })
		if res1.Trials != 1 || res1.Best.Digest() != tc.Digest() {
			t.Fatalf("Budget=1 contract violated: trials=%d", res1.Trials)
		}
	}
	// Dynamic tape shortening & type-replacement inside shrinkBytesFineAt/shrinkRunesFineAt:
	// (a) Step 1 first single-element shrink,
	// (b) Step 2 outer loop ("yyzz" with idx==1 so outer len==0 guard prevents panic on 'z'),
	// (c) Step 2 inner binary-search loop ("zz" with idx==1 so inner len>0 guard prevents panic).
	shortBool := Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}
	for _, tc := range []struct {
		ad    seqTestAdapter
		metaV func(minL, maxL int) EventMeta
	}{
		{seqTestAdapters()[0], func(mn, mx int) EventMeta { return BytesMeta(mn, mx, &azB) }},
		{seqTestAdapters()[1], func(mn, mx int) EventMeta { return RunesMeta(mn, mx, &u8) }},
	} {
		calls := 0
		resStep2 := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.BoolEvent(false), tc.ad.mkEv("zz")},
			Meta:   []EventMeta{{}, tc.metaV(2, 10)},
		}, Config{Budget: 20}, shrinkAuditOpts{nonCausalOrStateful: true}, func(Tape) EvalResult {
			calls++
			if calls == 1 {
				return EvalResult{Accepted: true, Recorded: shortBool}
			}
			return EvalResult{}
		})
		if len(resStep2.Best.Events) != 1 || resStep2.Best.Events[0].Kind != ir.EvBool {
			t.Fatalf("%s Step 1 tape shortening did not commit: %+v", tc.ad.name, resStep2.Best.Events)
		}

		resOuter := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.BoolEvent(false), tc.ad.mkEv("yyzz")},
			Meta:   []EventMeta{{}, tc.metaV(4, 4)},
		}, Config{Budget: 200}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			if len(cand.Events) > 1 && cand.Events[1].Kind == tc.ad.kind && tc.ad.readStr(cand.Events[1]) == "aazz" {
				return EvalResult{Accepted: true, Recorded: shortBool}
			}
			return EvalResult{}
		})
		if len(resOuter.Best.Events) != 1 || resOuter.Best.Events[0].Kind != ir.EvBool {
			t.Fatalf("%s Step 2 outer shortening did not commit: %+v", tc.ad.name, resOuter.Best.Events)
		}

		resInner := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.BoolEvent(false), tc.ad.mkEv("zz")},
			Meta:   []EventMeta{{}, tc.metaV(2, 2)},
		}, Config{Budget: 200}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			if len(cand.Events) > 1 && cand.Events[1].Kind == tc.ad.kind {
				rs := []rune(tc.ad.readStr(cand.Events[1]))
				if len(rs) == 2 && rs[0] == rs[1] && rs[0] > 'a' && rs[0] < 'z' {
					return EvalResult{Accepted: true, Recorded: shortBool}
				}
			}
			return EvalResult{}
		})
		if len(resInner.Best.Events) != 1 || resInner.Best.Events[0].Kind != ir.EvBool {
			t.Fatalf("%s Step 2 inner shortening did not commit: %+v", tc.ad.name, resInner.Best.Events)
		}
	}

	// Post-replay propRecursiveLift guards: reject diverged logical-complexity expansion,
	// metadata-only logical-complexity expansion, and equal-recCount non-decreasing recursion.
	subEvs, subMeta := EncodeSubsliceSpan("", SubsliceMeta(5, 2, 2), []int{3, 4}, true)
	metaDivInit := Tape{
		Events: slices.Concat(
			[]ir.Event{ir.PushSpanEvent(ir.SpanRecursive, "node"), ir.IntEvent(1), ir.PushSpanEvent(ir.SpanRecursive, "node")},
			subEvs,
			[]ir.Event{ir.PopSpanEvent(), ir.PopSpanEvent()},
		),
		Meta: slices.Concat(
			[]EventMeta{RecursiveMeta(1), IntMeta(0, 10, 0), RecursiveMeta(1)},
			subMeta,
			[]EventMeta{{}, {}},
		),
	}
	for _, tc := range []struct {
		name   string
		init   Tape
		budget int
		divRec func(cand Tape) (Tape, bool)
	}{
		{
			name: "diverged_logical_comp_expansion",
			init: bareAlignedTape(
				ir.PushSpanEvent(ir.SpanRecursive, "node"), ir.IntEvent(1),
				ir.PushSpanEvent(ir.SpanRecursive, "node"), ir.IntEvent(2),
				ir.PopSpanEvent(), ir.PopSpanEvent(),
			),
			budget: 10,
			divRec: func(cand Tape) (Tape, bool) {
				if len(cand.Events) == 3 && cand.Events[0].Kind == ir.EvPushSpan && cand.Events[1].IntVal == 2 {
					return bareAlignedTape(
						ir.PushSpanEvent(ir.SpanRecursive, "node"),
						ir.IntEvent(0), ir.IntEvent(0), ir.IntEvent(0), ir.IntEvent(2),
						ir.PopSpanEvent(),
					), true
				}
				return Tape{}, false
			},
		},
		{
			name:   "metadata_only_logical_comp_expansion",
			init:   metaDivInit,
			budget: 15,
			divRec: func(cand Tape) (Tape, bool) {
				if cand.Events[0].Kind == ir.EvPushSpan && len(cand.Events) < len(metaDivInit.Events) && cand.Events[1].Kind == ir.EvPushSpan {
					stripped := cand.Clone()
					stripped.Meta[1] = EventMeta{}
					return stripped, true
				}
				return Tape{}, false
			},
		},
		{
			name: "equal_rec_count_lower_logical_comp",
			init: Tape{
				Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanRecursive, "node"), ir.IntEvent(1), ir.IntEvent(2),
					ir.PushSpanEvent(ir.SpanRecursive, "node"), ir.IntEvent(3),
					ir.PopSpanEvent(), ir.PopSpanEvent(),
				},
				Meta: []EventMeta{RecursiveMeta(1), IntMeta(0, 10, 0), IntMeta(0, 10, 0), RecursiveMeta(1), IntMeta(0, 10, 0), {}, {}},
			},
			budget: 15,
			divRec: func(cand Tape) (Tape, bool) {
				if len(cand.Events) == 3 && cand.Events[0].Kind == ir.EvPushSpan && cand.Events[1].IntVal == 3 {
					return Tape{
						Events: []ir.Event{
							ir.PushSpanEvent(ir.SpanRecursive, "node"),
							ir.PushSpanEvent(ir.SpanRecursive, "node"),
							ir.IntEvent(0),
							ir.PopSpanEvent(), ir.PopSpanEvent(),
						},
						Meta: []EventMeta{RecursiveMeta(1), RecursiveMeta(1), IntMeta(0, 10, 0), {}, {}},
					}, true
				}
				return Tape{}, false
			},
		},
	} {
		attempts := 0
		res := checkedShrinkOpts(t, tc.init, Config{Budget: tc.budget}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			if rec, ok := tc.divRec(cand); ok {
				attempts++
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if attempts == 0 || res.Best.Digest() != tc.init.Digest() || computeTapeMetrics(res.Best).recCount != 2 {
			t.Fatalf("propRecursiveLift %s failed: attempts=%d best=%+v", tc.name, attempts, res.Best.Events)
		}
	}

	// Adaptive divergence in shrinkPrimitives at index i=1 into an enclosing owned SpanSubslice
	// pushed at p=0 <= i: subsequent i++ MUST skip past the owned SpanSubslice rather than flipping
	// trailing Knuth-S EvBool skip-coins standalone!
	divSubEvs, divSubMeta := EncodeSubsliceSpan("", SubsliceMeta(5, 2, 2), []int{3, 4}, true)
	divSubRec := Tape{
		Events: append(slices.Clone(divSubEvs), ir.IntEvent(9)),
		Meta:   append(slices.Clone(divSubMeta), IntMeta(0, 10, 0)),
	}
	divSubInit := Tape{
		Events: []ir.Event{ir.IntEvent(5), ir.IntEvent(20), ir.IntEvent(30), ir.IntEvent(40)},
		Meta:   []EventMeta{IntMeta(0, 10, 5), IntMeta(0, 30, 0), IntMeta(0, 40, 0), IntMeta(0, 50, 0)},
	}
	resDivSub := checkedShrinkOpts(t, divSubInit, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if len(cand.Events) == 4 && cand.Events[0].IntVal == 5 && cand.Events[1].IntVal == 0 {
			return EvalResult{Accepted: true, Recorded: divSubRec}
		}
		if len(cand.Events) == len(divSubRec.Events) && cand.Events[0].Kind == ir.EvPushSpan && cand.Events[len(cand.Events)-1].IntVal == 0 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if gotIdx, ok := DecodeSubsliceIndices(resDivSub.Best.Events, ir.SpanNode{
		Kind:  ir.SpanSubslice,
		Start: 0,
		End:   len(divSubEvs),
	}, resDivSub.Best.Meta[0]); !ok || !slices.Equal(gotIdx, []int{3, 4}) || resDivSub.Best.Events[len(resDivSub.Best.Events)-1].IntVal != 0 {
		t.Fatalf("shrinkPrimitives corrupted enclosing SpanSubslice or skipped tail after divergence: ok=%v idx=%v best=%+v",
			ok, gotIdx, resDivSub.Best.Events)
	}

	// Adaptive divergence in shrinkIntAt from an ordinary EvInt (i=1) into an open SpanCollection
	// length header mid-binary-search: subsequent binary-search steps MUST dynamically enforce
	// openColLen (!diverged || len(rec.Events) < prevLen) so equal-length padded replays are rejected!
	dynOpenInit := Tape{
		Events: []ir.Event{ir.BoolEvent(false), ir.IntEvent(100), ir.IntEvent(1), ir.IntEvent(2), ir.IntEvent(3), ir.IntEvent(4)},
		Meta:   []EventMeta{{}, IntMeta(1, 100, 1), IntMeta(0, 10, 0), IntMeta(0, 10, 0), IntMeta(0, 10, 0), IntMeta(0, 10, 0)},
	}
	resDynOpen := checkedShrinkOpts(t, dynOpenInit, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		// Step 1: mid=50 diverges slot 1 into an OPEN SpanCollection length header (len 6 -> 5, logicalComp 6 -> 4).
		if len(cand.Events) == 6 && cand.Events[0].Kind == ir.EvBool && cand.Events[1].IntVal == 50 {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{
						ir.PushSpanEvent(ir.SpanCollection, ""),
						ir.IntEvent(50),
						ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(7), ir.PopSpanEvent(),
					},
					Meta: []EventMeta{{}, IntMeta(1, 100, 1), {}, IntMeta(0, 10, 0), {}},
				},
			}
		}
		// Step 2: mid=25 on the now-open SpanCollection returns a diverged closed replay with
		// lower logicalComp (3 < 4) but equal raw length (5 == prevLen=5) -> MUST be rejected!
		if len(cand.Events) == 5 && cand.Events[0].Kind == ir.EvPushSpan && cand.Events[1].IntVal == 25 {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{
						ir.PushSpanEvent(ir.SpanCollection, ""),
						ir.IntEvent(1),
						ir.PushSpanEvent(ir.SpanElement, ""), ir.PopSpanEvent(),
						ir.PopSpanEvent(),
					},
					Meta: []EventMeta{{}, IntMeta(1, 100, 1), {}, {}, {}},
				},
			}
		}
		return EvalResult{}
	})
	if len(resDynOpen.Best.Events) != 5 || resDynOpen.Best.Events[1].IntVal != 50 {
		t.Fatalf("shrinkIntAt failed to enforce dynamic openColLen raw-length decrease: best=%+v", resDynOpen.Best.Events)
	}

	// Adjacent swap across non-zero inter-element gap (elems[i+1].Start - elems[i].End == 1):
	gapCol := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(30), ir.PopSpanEvent(),
			ir.BoolEvent(false),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(20), ir.PopSpanEvent(),
			ir.BoolEvent(false),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(10), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			{}, IntMeta(10, 30, 10), {},
			{},
			{}, IntMeta(10, 30, 10), {},
			{},
			{}, IntMeta(10, 30, 10), {},
			{},
		},
	}
	resGapSwap := checkedShrink(t, gapCol, Config{Budget: 60}, func(cand Tape) EvalResult {
		if len(cand.Events) == 13 && (cand.Events[4].Kind != ir.EvBool || cand.Events[8].Kind != ir.EvBool) {
			t.Fatalf("adjacent swap corrupted inter-element gap positions: %+v", cand.Events)
		}
		if len(cand.Events) != 13 {
			return EvalResult{}
		}
		vals := []int64{cand.Events[2].IntVal, cand.Events[6].IntVal, cand.Events[10].IntVal}
		slices.Sort(vals)
		return EvalResult{Accepted: slices.Equal(vals, []int64{10, 20, 30})}
	})
	gotGap := []int64{resGapSwap.Best.Events[2].IntVal, resGapSwap.Best.Events[6].IntVal, resGapSwap.Best.Events[10].IntVal}
	if !slices.Equal(gotGap, []int64{10, 20, 30}) {
		t.Fatalf("adjacent swap across non-zero gap produced %v, want [10 20 30]", gotGap)
	}

	// binarySearchByteInAlpha & binarySearchRuneInAlpha diverged target & post-mid target shortening:
	for _, ad := range seqTestAdapters() {
		azMeta := ad.rangeMeta(1, 1, 'a', 'z')
		bzMeta := ad.rangeMeta(1, 1, 'b', 'z')
		resInitClamp := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ad.mkEv("z")},
			Meta:   []EventMeta{azMeta},
		}, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			ch := ad.readStr(cand.Events[0])[0]
			if ch == 'a' {
				return EvalResult{Accepted: true, Recorded: Tape{
					Events: []ir.Event{ad.mkEv("m")},
					Meta:   []EventMeta{azMeta},
				}}
			}
			if ch >= 'f' && ch < 'm' {
				return EvalResult{Accepted: true, Recorded: cand}
			}
			return EvalResult{}
		})
		if ad.readStr(resInitClamp.Best.Events[0]) != "f" {
			t.Fatalf("%s initial target clamp stopped at %q, want \"f\"", ad.name, ad.readStr(resInitClamp.Best.Events[0]))
		}

		midDiv := false
		resMidDrop := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ad.mkEv("z")},
			Meta:   []EventMeta{azMeta},
		}, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			if len(cand.Events) != 1 || cand.Events[0].Kind != ad.kind {
				return EvalResult{}
			}
			ch := ad.readStr(cand.Events[0])[0]
			if !midDiv && ch > 'a' && ch < 'z' {
				midDiv = true
				return EvalResult{Accepted: true, Recorded: Tape{
					Events: []ir.Event{ad.mkEv("t")},
					Meta:   []EventMeta{bzMeta},
				}}
			}
			if midDiv && ch == 'b' {
				return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}}
			}
			return EvalResult{}
		})
		if resMidDrop.Best.Events[0].Kind != ir.EvBool {
			t.Fatalf("%s post-mid target drop failed: %+v", ad.name, resMidDrop.Best.Events)
		}
	}

	// Exact-integer bisection ceiling on shrinkFloatAt (1<<24 for float32, 1<<53 for float64):
	// irreducible floats above the active width's exact-integer ceiling MUST NOT waste
	// ~50 integer-bisection trials and starve a trailing shrinkable draw under a tight budget.
	max32, _ := ir.FloatMaxRank(32, 0)
	max64F, _ := ir.FloatMaxRank(64, 0)
	const hi32 = float32(1e15) // > 2^24 (1.67e7) and <= 2^53 (9.007e15)!
	resCeil32 := checkedShrink(t, Tape{
		Events: []ir.Event{ir.Float32Event(hi32), ir.BoolEvent(true)},
		Meta:   []EventMeta{FloatMeta(0, 0, max32), {}},
	}, Config{Budget: 50}, func(cand Tape) EvalResult {
		f := math.Float32frombits(uint32(cand.Events[0].UintVal))
		return EvalResult{Accepted: f >= hi32}
	})
	if resCeil32.Best.Events[1].BoolVal {
		t.Fatalf("float32 > 1<<24 wasted budget on float64 integer bisection and starved trailing Bool (trials=%d)", resCeil32.Trials)
	}

	const hi64 = float64(1e30) // > 2^53
	resCeil64 := checkedShrink(t, Tape{
		Events: []ir.Event{ir.Float64Event(hi64), ir.BoolEvent(true)},
		Meta:   []EventMeta{FloatMeta(0, 0, max64F), {}},
	}, Config{Budget: 85}, func(cand Tape) EvalResult {
		f := math.Float64frombits(cand.Events[0].UintVal)
		return EvalResult{Accepted: f >= hi64}
	})
	if resCeil64.Best.Events[1].BoolVal {
		t.Fatalf("float64 > 1<<53 wasted budget on integer bisection and starved trailing Bool (trials=%d)", resCeil64.Trials)
	}
}

func TestShrinkAdaptiveRecordedDivergenceContracts(t *testing.T) {
	max64, _ := ir.FloatMaxRank(64, 0)
	abB := ir.ByteRangeAlphabet('a', 'b')
	abR := ir.CustomRuneAlphabet("ab")
	_, _, _ = max64, abB, abR
	{
		// Coupled Int/Uint/Float dynamic Recorded narrowing on member 1 prevents stepping outside narrowed domain
		// even when the out-of-domain midpoint is strictly closer to member 1's narrowed target than cur
		// (dist(25, 30)=5 < dist(50, 30)=20 for min=30, and dist(150, 140)=10 < dist(100, 140)=40 for max=140).
		for _, sc := range ordScalarTestAdapters() {
			narrowedMin := false
			resMin := checkedShrinkOpts(t, Tape{
				Events: []ir.Event{sc.mkEv(100), sc.mkEv(100)},
				Meta:   []EventMeta{sc.mkMeta(0, 200, 0), sc.mkMeta(0, 200, 0)},
			}, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
				a, b := sc.readV(cand.Events[0]), sc.readV(cand.Events[1])
				if narrowedMin && a == b && a < 30 {
					t.Fatalf("coupled %s stepped below narrowed member-1 min 30: (%d,%d)", sc.name, a, b)
				}
				if !narrowedMin && a == 50 && b == 50 {
					narrowedMin = true
					rec := cand.Clone()
					rec.Meta[1] = sc.mkMeta(30, 200, 30)
					return EvalResult{Accepted: true, Recorded: rec}
				}
				return EvalResult{}
			})
			if !narrowedMin || sc.readV(resMin.Best.Events[0]) != 50 {
				t.Fatalf("narrowed-min coupled %s got %d", sc.name, sc.readV(resMin.Best.Events[0]))
			}

			narrowedMax := false
			resMax := checkedShrinkOpts(t, Tape{
				Events: []ir.Event{sc.mkEv(0), sc.mkEv(0)},
				Meta:   []EventMeta{sc.mkMeta(0, 200, 200), sc.mkMeta(0, 200, 200)},
			}, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
				a, b := sc.readV(cand.Events[0]), sc.readV(cand.Events[1])
				if narrowedMax && a == b && a > 140 {
					t.Fatalf("coupled %s stepped above narrowed member-1 max 140: (%d,%d)", sc.name, a, b)
				}
				if !narrowedMax && a == 100 && b == 100 {
					narrowedMax = true
					rec := cand.Clone()
					rec.Meta[1] = sc.mkMeta(0, 140, 140)
					return EvalResult{Accepted: true, Recorded: rec}
				}
				return EvalResult{}
			})
			if !narrowedMax || sc.readV(resMax.Best.Events[0]) != 100 {
				t.Fatalf("narrowed-max coupled %s got %d", sc.name, sc.readV(resMax.Best.Events[0]))
			}
		}

		loF0, hiF0, _ := ir.Float64RangeBounds(0.0, 20.0, 0)
		narrowedF := false
		var narrowedFloor float64
		resCF := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.Float64Event(10.0), ir.Float64Event(10.0)},
			Meta:   []EventMeta{FloatMeta(0, loF0, hiF0), FloatMeta(0, loF0, hiF0)},
		}, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			a, b := math.Float64frombits(cand.Events[0].UintVal), math.Float64frombits(cand.Events[1].UintVal)
			if narrowedF && cand.Events[0].UintVal == cand.Events[1].UintVal && a < narrowedFloor {
				t.Fatalf("shrinkFloatGroup stepped below narrowed member-1 min %g: (%g,%g)", narrowedFloor, a, b)
			}
			if !narrowedF && cand.Events[0].UintVal == cand.Events[1].UintVal && a > 0 && a < 10.0 {
				narrowedF = true
				narrowedFloor = a
				loMid, _, _ := ir.Float64RangeBounds(a, 20.0, 0)
				rec := cand.Clone()
				rec.Meta[1] = FloatMeta(0, loMid, hiF0)
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if !narrowedF || math.Float64frombits(resCF.Best.Events[0].UintVal) != narrowedFloor {
			t.Fatalf("narrowed shrinkFloatGroup failed: narrowed=%v best=%g want=%g", narrowedF, math.Float64frombits(resCF.Best.Events[0].UintVal), narrowedFloor)
		}

		// Coupled & single-draw Bytes/Runes dynamic Recorded narrowing (minLen + alphabet during
		// shrinkSliceLen, element BS, repeated-value clamp, and dedup !okI break).
		for _, ad := range seqTestAdapters() {
			narrowedC := false
			resC := checkedShrinkOpts(t, Tape{
				Events: []ir.Event{ad.mkEv("wxyz"), ad.mkEv("wxyz")},
				Meta:   []EventMeta{ad.rangeMeta(1, 10, 'a', 'z'), ad.rangeMeta(1, 10, 'a', 'z')},
			}, Config{Budget: 80}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
				s0, s1 := ad.readStr(cand.Events[0]), ad.readStr(cand.Events[1])
				if s0 != s1 {
					return EvalResult{}
				}
				if narrowedC {
					if len(s0) < 2 {
						t.Fatalf("coupled %s stepped below narrowed minLen=2: %q", ad.name, s0)
					}
					for i := range len(s0) {
						if s0[i] < 'm' || s0[i] > 'z' {
							t.Fatalf("coupled %s proposed out-of-narrowed-alphabet char %q in %q", ad.name, s0[i], s0)
						}
					}
				}
				if len(s0) >= 2 && s0[0] >= 'm' && s0[1] >= 'm' {
					rec := cand.Clone()
					if len(s0) <= 2 {
						narrowedC = true
						rec.Meta[1] = ad.rangeMeta(2, 10, 'm', 'z')
					}
					return EvalResult{Accepted: true, Recorded: rec}
				}
				return EvalResult{}
			})
			if !narrowedC || ad.readStr(resC.Best.Events[0]) != "mm" {
				t.Fatalf("narrowed coupled %s failed: narrowed=%v best=%q, want \"mm\"", ad.name, narrowedC, ad.readStr(resC.Best.Events[0]))
			}

			for _, mode := range []int{0, 1, 2, 3} {
				narrowedMid := false
				resCM := checkedShrinkOpts(t, Tape{
					Events: []ir.Event{ad.mkEv("zz"), ad.mkEv("zz")},
					Meta:   []EventMeta{ad.rangeMeta(2, 2, 'a', 'z'), ad.rangeMeta(2, 2, 'a', 'z')},
				}, Config{Budget: 80}, shrinkAuditOpts{
					allowMalformedRecorded: mode == 3,
					nonCausalOrStateful:    true,
				}, func(cand Tape) EvalResult {
					s0, s1 := ad.readStr(cand.Events[0]), ad.readStr(cand.Events[1])
					if s0 != s1 || len(s0) != 2 {
						return EvalResult{}
					}
					c0 := s0[0]
					switch mode {
					case 0:
						if narrowedMid && c0 < 'm' {
							t.Fatalf("coupled %s BS mode 0 proposed %q < 'm'", ad.name, c0)
						}
						if c0 >= 'm' {
							rec := cand.Clone()
							if c0 < 'z' {
								narrowedMid = true
								rec.Meta[1] = ad.rangeMeta(2, 2, 'm', 'z')
							}
							return EvalResult{Accepted: true, Recorded: rec}
						}
					case 1:
						if narrowedMid && c0 < 'j' {
							t.Fatalf("coupled %s BS mode 1 proposed %q < 'j'", ad.name, c0)
						}
						if c0 >= 'j' && (narrowedMid || c0 >= 'm') {
							rec := cand.Clone()
							if c0 < 'z' {
								narrowedMid = true
								rec.Meta[1] = ad.rangeMeta(2, 2, 'j', 'z')
							}
							return EvalResult{Accepted: true, Recorded: rec}
						}
					case 2:
						if narrowedMid && c0 < 'j' {
							t.Fatalf("coupled %s BS mode 2 proposed %q < 'j'", ad.name, c0)
						}
						if c0 >= 'k' && (narrowedMid || c0 >= 'm') {
							rec := cand.Clone()
							if c0 < 'z' {
								narrowedMid = true
								rec.Meta[1] = ad.rangeMeta(2, 2, 'j', 'z')
							}
							return EvalResult{Accepted: true, Recorded: rec}
						}
					case 3:
						if c0 >= 'm' && c0 < 'z' {
							rec := cand.Clone()
							rec.Meta[0] = ad.rangeMeta(2, 2, 'm', 'z')
							rec.Meta[1] = ad.rangeMeta(2, 2, 'a', 'b')
							return EvalResult{Accepted: true, Recorded: rec}
						}
					}
					return EvalResult{}
				})
				got0 := ad.readStr(resCM.Best.Events[0])[0]
				switch mode {
				case 0:
					if !narrowedMid || got0 != 'm' {
						t.Fatalf("coupled %s BS mode 0 got %q", ad.name, ad.readStr(resCM.Best.Events[0]))
					}
				case 1:
					if !narrowedMid || got0 != 'j' {
						t.Fatalf("coupled %s BS mode 1 got %q", ad.name, ad.readStr(resCM.Best.Events[0]))
					}
				case 2:
					if !narrowedMid || got0 != 'k' {
						t.Fatalf("coupled %s BS mode 2 got %q", ad.name, ad.readStr(resCM.Best.Events[0]))
					}
				case 3:
					if got0 >= 'z' {
						t.Fatalf("coupled %s BS mode 3 did not accept transition: %q", ad.name, ad.readStr(resCM.Best.Events[0]))
					}
				}
			}

			narrowSingle := false
			resS := checkedShrinkOpts(t, Tape{
				Events: []ir.Event{ad.mkEv("wxyz")},
				Meta:   []EventMeta{ad.rangeMeta(1, 10, 'a', 'z')},
			}, Config{Budget: 80}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
				s := ad.readStr(cand.Events[0])
				if narrowSingle {
					if len(s) < 2 {
						t.Fatalf("single %s stepped below narrowed minLen=2: %q", ad.name, s)
					}
					for i := range len(s) {
						if s[i] < 'm' || s[i] > 'z' {
							t.Fatalf("single %s proposed out-of-alphabet char %q in %q", ad.name, s[i], s)
						}
					}
				}
				if len(s) >= 2 && s[0] >= 'm' && s[1] >= 'm' {
					rec := cand.Clone()
					if len(s) <= 2 {
						narrowSingle = true
						rec.Meta[0] = ad.rangeMeta(2, 10, 'm', 'z')
					}
					return EvalResult{Accepted: true, Recorded: rec}
				}
				return EvalResult{}
			})
			if !narrowSingle || ad.readStr(resS.Best.Events[0]) != "mm" {
				t.Fatalf("narrowed single %s failed: narrowed=%v best=%q", ad.name, narrowSingle, ad.readStr(resS.Best.Events[0]))
			}
		}

		// shrinkChoiceAt with cur > len(weights) MUST clamp to len(weights) and never spin.
		choiceCalls := 0
		resChoiceClamp := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.ChoiceEvent(math.MaxUint64)},
			Meta:   []EventMeta{ChoiceMeta([]uint32{0, 1})},
		}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true, nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			choiceCalls++
			if cand.Events[0].UintVal >= 2 {
				t.Fatalf("shrinkChoiceAt probed out-of-weights arm %d", cand.Events[0].UintVal)
			}
			return EvalResult{}
		})
		if choiceCalls != 1 || resChoiceClamp.Best.Events[0].UintVal != math.MaxUint64 {
			t.Fatalf("shrinkChoiceAt clamp: calls=%d best=%d, want calls=1 best=MaxUint64", choiceCalls, resChoiceClamp.Best.Events[0].UintVal)
		}

		// shrinkOneCollectionLength Open->Closed Recorded transition refreshes mn/minLen and refuses len < minLen.
		// Start with Open collection (minLen=5, 6 elements: elem0 has 4 ints, elems 1..5 have 1 int each = 25 events).
		// Dropping elem0 produces a closed 5-element collection (18 events < 25 events), and subsequent len < 5 must NOT be proposed.
		openColEvs := []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(6),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.IntEvent(2), ir.IntEvent(3), ir.IntEvent(4), ir.PopSpanEvent(),
		}
		openColMeta := []EventMeta{
			{},
			IntMeta(5, 20, 5),
			{}, IntMeta(0, 10, 0), IntMeta(0, 10, 0), IntMeta(0, 10, 0), IntMeta(0, 10, 0), {},
		}
		for k := 1; k <= 5; k++ {
			openColEvs = append(openColEvs, ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(int64(k+10)), ir.PopSpanEvent())
			openColMeta = append(openColMeta, EventMeta{}, IntMeta(0, 20, 0), EventMeta{})
		}
		closedNow := false
		resOpenToClosed := checkedShrinkOpts(t, Tape{Events: openColEvs, Meta: openColMeta}, Config{Budget: 80}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			nodes, bal := ir.BuildSpanTree(cand.Events)
			if !bal || len(nodes) < 2 {
				return EvalResult{}
			}
			col := nodes[1]
			nElems := len(col.Children)
			if closedNow && !col.Open && nElems < 5 {
				t.Fatalf("shrinkOneCollectionLength proposed closed collection with %d < minLen=5 elements", nElems)
			}
			if !closedNow && nElems == 5 && cand.Events[2].Kind == ir.EvPushSpan && nodes[col.Children[0]].End-nodes[col.Children[0]].Start == 3 {
				closedNow = true
				rec := cand.Clone()
				rec.Events = append(rec.Events, ir.PopSpanEvent())
				rec.Meta = append(rec.Meta, EventMeta{})
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if !closedNow || resOpenToClosed.Best.Events[1].IntVal != 5 {
			t.Fatalf("Open->Closed collection transition failed: closed=%v len=%d", closedNow, resOpenToClosed.Best.Events[1].IntVal)
		}

		// Diverged Recorded resync in shrinkOneCollectionLength must repopulate elems via extractCollectionElems
		// so Stage 2 prefix binary search continues shrinking 8 -> 4 -> 2 within Budget=3.
		divCol8 := buildSliceTape(0, 8, []int64{1, 2, 3, 4, 5, 6, 7, 8}, 0, 10)
		resDivCol8 := checkedShrinkOpts(t, divCol8, Config{Budget: 3}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			nodes, bal := ir.BuildSpanTree(cand.Events)
			if !bal || len(nodes) < 2 || len(nodes[1].Children) < 2 {
				return EvalResult{}
			}
			rec := cand.Clone()
			if len(nodes[1].Children) == 4 {
				lastEl := nodes[nodes[1].Children[3]]
				rec.Events[lastEl.Start+1].IntVal = 0
			}
			return EvalResult{Accepted: true, Recorded: rec}
		})
		if resDivCol8.Best.Events[1].IntVal != 2 {
			t.Fatalf("diverged shrinkOneCollectionLength failed to continue 8->4->2 in Budget=3: len=%d",
				resDivCol8.Best.Events[1].IntVal)
		}

		// resyncCollectionNodeAndElems in shrinkOneCollectionOrder must keep deduplicating subsequent elements
		// (i=0, j=1 then i=0, j=2) within the same Pass 5A sweep without burning another Pass 4 sweep.
		sing5 := IntMeta(5, 5, 5)
		dedupResyncSeed := Tape{
			Events: []ir.Event{
				ir.BoolEvent(true),
				ir.PushSpanEvent(ir.SpanCollection, ""),
				ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(5), ir.PopSpanEvent(),
				ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(5), ir.IntEvent(5), ir.PopSpanEvent(),
				ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(5), ir.IntEvent(5), ir.PopSpanEvent(),
				ir.PopSpanEvent(),
			},
			Meta: []EventMeta{
				{},
				{},
				{}, sing5, {},
				{}, sing5, sing5, {},
				{}, sing5, sing5, {},
				{},
			},
		}
		resDedupResync := checkedShrink(t, dedupResyncSeed, Config{Budget: 3}, func(cand Tape) EvalResult {
			if cand.Events[0].BoolVal || len(cand.Events) == 12 {
				return EvalResult{Accepted: true, Recorded: cand}
			}
			return EvalResult{}
		})
		if len(resDedupResync.Best.Events) != 12 {
			t.Fatalf("resyncCollectionNodeAndElems failed to complete 2 dedups in Budget=3: got %d events, want 12",
				len(resDedupResync.Best.Events))
		}

		// Single-draw shrinkSeqFine mid-BS collapse (pos >= len(*seq)).
		for _, ad := range seqTestAdapters() {
			resCollapse := checkedShrinkOpts(t, Tape{
				Events: []ir.Event{ad.mkEv("zz")},
				Meta:   []EventMeta{ad.rangeMeta(2, 2, 'a', 'z')},
			}, Config{Budget: 40}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
				s := ad.readStr(cand.Events[0])
				if len(s) == 2 && s[0] >= 'm' && s[0] < 'z' {
					return EvalResult{Accepted: true, Recorded: bareAlignedTape(ir.BoolEvent(false))}
				}
				return EvalResult{}
			})
			if resCollapse.Best.Events[0].Kind != ir.EvBool {
				t.Fatalf("%s mid-BS collapse failed: %+v", ad.name, resCollapse.Best.Events)
			}
		}

		// Open owned SpanSubslice in shrinkPrimitives skips trailing events cleanly.
		resOpenSub := checkedShrink(t, Tape{
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanSubslice, ""),
				ir.IntEvent(1),
				ir.BoolEvent(true),
			},
			Meta: []EventMeta{SubsliceMeta(2, 1, 2), {}, {}},
		}, Config{Budget: 20}, func(cand Tape) EvalResult {
			if len(cand.Events) == 3 && !cand.Events[2].BoolVal {
				t.Fatalf("shrinkPrimitives mutated Bool inside open owned SpanSubslice")
			}
			return EvalResult{}
		})
		if len(resOpenSub.Best.Events) != 3 || !resOpenSub.Best.Events[2].BoolVal {
			t.Fatalf("open SpanSubslice test unexpectedly mutated tape: %+v", resOpenSub.Best.Events)
		}

		// shrinkPrimitives refreshes cached spanEnds when tryCandKind invalidates spanEnds on structural Recorded divergence.
		// Place a closed SpanCollection BEFORE Int(10) so spanEnds is already populated, and a second closed
		// SpanCollection AFTER Int(10) that Recorded converts to Open on Int(10)->0. With Budget=2, pass 1
		// must immediately refresh spanEnds and shrink the second SpanCollection's lenEv 5->0 in trial #2.
		divTriggered := false
		resPrimDiv := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(0), ir.PopSpanEvent(),
				ir.IntEvent(10),
				ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(5), ir.PopSpanEvent(),
				ir.IntEvent(8),
			},
			Meta: []EventMeta{
				{}, IntMeta(0, 10, 0), {},
				IntMeta(0, 10, 0),
				{}, IntMeta(0, 10, 0), {},
				IntMeta(0, 10, 0),
			},
		}, Config{Budget: 2}, shrinkAuditOpts{
			allowMalformedSeed:  true,
			nonCausalOrStateful: true,
		}, func(cand Tape) EvalResult {
			if !divTriggered && len(cand.Events) == 8 && cand.Events[3].IntVal == 0 {
				divTriggered = true
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: []ir.Event{
							ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(0), ir.PopSpanEvent(),
							ir.IntEvent(0),
							ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(5),
							ir.IntEvent(8),
						},
						Meta: []EventMeta{
							{}, IntMeta(0, 10, 0), {},
							IntMeta(0, 10, 0),
							{}, IntMeta(0, 10, 0),
							IntMeta(0, 10, 0),
						},
					},
				}
			}
			if divTriggered && len(cand.Events) == 7 {
				if cand.Events[5].IntVal != 0 {
					t.Fatalf("shrinkPrimitives used stale spanEnds and skipped open SpanCollection lenEv (got %+v)", cand.Events)
				}
				return EvalResult{Accepted: true, Recorded: cand}
			}
			return EvalResult{}
		})
		if !divTriggered || len(resPrimDiv.Best.Events) != 7 || resPrimDiv.Best.Events[5].IntVal != 0 {
			t.Fatalf("shrinkPrimitives diverged spanEnds refresh failed in pass 1: div=%v trials=%d events=%+v",
				divTriggered, resPrimDiv.Trials, resPrimDiv.Best.Events)
		}

		// shrinkOneSubslice dynamic Recorded minLen narrowing & Step 2 idxs[j-1] upward shift.
		subNarrowMeta0 := SubsliceMeta(10, 1, 8)
		subNarrowMeta2 := SubsliceMeta(10, 2, 8)
		subEvs, subMetas := EncodeSubsliceSpan("", subNarrowMeta0, []int{1, 3, 5, 7}, true)
		subNarrowed := false
		resSubDyn := checkedShrinkOpts(t, Tape{Events: subEvs, Meta: subMetas}, Config{Budget: 80}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			if subNarrowed && len(cand.Events) >= 2 && cand.Events[1].Kind == ir.EvInt && cand.Events[1].IntVal < 2 {
				t.Fatalf("shrinkOneSubslice proposed len=%d below narrowed minLen=2", cand.Events[1].IntVal)
			}
			nodes, bal := ir.BuildSpanTree(cand.Events)
			if !bal || len(nodes) < 2 {
				return EvalResult{}
			}
			idxs, ok := DecodeSubsliceIndices(cand.Events, nodes[1], cand.MetaAt(nodes[1].Start))
			if !ok {
				return EvalResult{}
			}
			if len(idxs) >= 2 && idxs[len(idxs)-1] >= 3 {
				if len(idxs) == 2 {
					subNarrowed = true
					reEvs, reMetas := EncodeSubsliceSpan("", subNarrowMeta2, idxs, true)
					return EvalResult{Accepted: true, Recorded: Tape{Events: reEvs, Meta: reMetas}}
				}
				return EvalResult{Accepted: true, Recorded: cand}
			}
			return EvalResult{}
		})
		if !subNarrowed {
			t.Fatalf("shrinkOneSubslice minLen narrowing did not trigger")
		}
		nodesDyn, _ := ir.BuildSpanTree(resSubDyn.Best.Events)
		gotDyn, okDyn := DecodeSubsliceIndices(resSubDyn.Best.Events, nodesDyn[1], resSubDyn.Best.MetaAt(nodesDyn[1].Start))
		if !okDyn || len(gotDyn) != 2 || gotDyn[0] != 0 || gotDyn[1] != 3 {
			t.Fatalf("shrinkOneSubslice narrowed final idxs = %v (ok=%v), want [0 3]", gotDyn, okDyn)
		}

		// shrinkOneSubslice Step 2: Recorded shifts idxs[0] upward during BS on idxs[1] while shrinking leading Int(10 -> 5).
		subShiftMeta := SubsliceMeta(12, 2, 2)
		shiftEvs, shiftMetas := EncodeSubsliceSpan("", subShiftMeta, []int{1, 10}, true)
		shiftTape := Tape{
			Events: append([]ir.Event{ir.IntEvent(10)}, shiftEvs...),
			Meta:   append([]EventMeta{IntMeta(0, 20, 0)}, shiftMetas...),
		}
		shifted := false
		resSubShift := checkedShrinkOpts(t, shiftTape, Config{Budget: 60}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			nodes, bal := ir.BuildSpanTree(cand.Events)
			if !bal || len(nodes) < 2 {
				return EvalResult{}
			}
			idxs, ok := DecodeSubsliceIndices(cand.Events, nodes[1], subShiftMeta)
			if !ok || len(idxs) != 2 {
				return EvalResult{}
			}
			if shifted && idxs[1] > 6 {
				t.Fatalf("shrinkOneSubslice Step 2 probed regressed index %v after [5,6]", idxs)
			}
			if !shifted && cand.Events[0].IntVal == 10 && idxs[0] == 1 && idxs[1] == 6 {
				shifted = true
				// Replay decreases leading Int 10 -> 5 while shifting idxs[0] upward 1 -> 5 and keeping idxs[1]=6!
				reEvs, reMetas := EncodeSubsliceSpan("", subShiftMeta, []int{5, 6}, true)
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: append([]ir.Event{ir.IntEvent(5)}, reEvs...),
						Meta:   append([]EventMeta{IntMeta(0, 20, 0)}, reMetas...),
					},
				}
			}
			return EvalResult{}
		})
		if !shifted {
			t.Fatalf("shrinkOneSubslice Step 2 upward shift did not trigger")
		}
		nodesSh, _ := ir.BuildSpanTree(resSubShift.Best.Events)
		gotSh, okSh := DecodeSubsliceIndices(resSubShift.Best.Events, nodesSh[1], subShiftMeta)
		if !okSh || len(gotSh) != 2 || gotSh[0] != 5 || gotSh[1] != 6 {
			t.Fatalf("shrinkOneSubslice Step 2 shifted idxs = %v (ok=%v), want [5 6]", gotSh, okSh)
		}

		// shrinkSeqFine repeated-value clamped Recorded under narrowed alphabet (immediate probe of
		// new target "nnxx" after clamping "mmyy" -> "qqxx" and missing second repVal firstPos < 0),
		// plus shrinkSeqOrder dedup !okI break when dynamic Recorded narrows alphabet past seq[i].
		for _, ad := range seqTestAdapters() {
			nzMeta4 := ad.rangeMeta(4, 4, 'n', 'z')
			step4Clamped := false
			step4Immediate := false
			resStep4 := checkedShrinkOpts(t, Tape{
				Events: []ir.Event{ad.mkEv("zzyy")},
				Meta:   []EventMeta{ad.rangeMeta(4, 4, 'a', 'z')},
			}, Config{Budget: 120}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
				s := ad.readStr(cand.Events[0])
				if len(s) != 4 {
					return EvalResult{}
				}
				if step4Clamped && !step4Immediate {
					if s != "nnxx" {
						t.Fatalf("%s Step 4 did not immediately target live seq[firstPos] 'q'->'n': next probe was %q", ad.name, s)
					}
					step4Immediate = true
				}
				if !step4Clamped && s == "mmyy" {
					step4Clamped = true
					return EvalResult{
						Accepted: true,
						Recorded: Tape{Events: []ir.Event{ad.mkEv("qqxx")}, Meta: []EventMeta{nzMeta4}},
					}
				}
				if step4Clamped && s[0] == s[1] && s[0] >= 'n' && s[2] == 'x' && s[3] == 'x' {
					return EvalResult{
						Accepted: true,
						Recorded: Tape{Events: []ir.Event{ad.mkEv(s)}, Meta: []EventMeta{nzMeta4}},
					}
				}
				return EvalResult{}
			})
			if !step4Clamped || !step4Immediate || ad.readStr(resStep4.Best.Events[0]) != "nnxx" {
				t.Fatalf("%s Step 4 clamped Recorded failed: clamped=%v imm=%v best=%q",
					ad.name, step4Clamped, step4Immediate, ad.readStr(resStep4.Best.Events[0]))
			}

			pzMeta3 := ad.rangeMeta(3, 3, 'p', 'z')
			step3Drop := false
			resStep3 := checkedShrinkOpts(t, Tape{
				Events: []ir.Event{ad.mkEv("mpq")},
				Meta:   []EventMeta{ad.rangeMeta(3, 3, 'a', 'z')},
			}, Config{Budget: 80}, shrinkAuditOpts{
				allowMalformedRecorded: true,
				nonCausalOrStateful:    true,
			}, func(cand Tape) EvalResult {
				s := ad.readStr(cand.Events[0])
				if len(s) != 3 {
					return EvalResult{}
				}
				if step3Drop && s == "qmq" {
					t.Fatalf("%s Step 3 dedup continued using stale rI after seq[0]='m' left narrowed alphabet p..z", ad.name)
				}
				if !step3Drop && s == "mmq" {
					step3Drop = true
					return EvalResult{
						Accepted: true,
						Recorded: Tape{Events: []ir.Event{ad.mkEv("mmq")}, Meta: []EventMeta{pzMeta3}},
					}
				}
				return EvalResult{}
			})
			if !step3Drop || ad.readStr(resStep3.Best.Events[0]) != "mmq" {
				t.Fatalf("%s Step 3 !okI break failed: drop=%v best=%q", ad.name, step3Drop, ad.readStr(resStep3.Best.Events[0]))
			}
		}

		// shrinkOrderedScalarGroup (EvInt) dynamic ShrinkTo target shift within unchanged [mn, mx].
		tgtShiftI := false
		seenPass4I := false
		resTgtI := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(100)},
			Meta:   []EventMeta{IntMeta(0, 200, 0), IntMeta(0, 200, 0)},
		}, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
			if a != b {
				seenPass4I = true
			}
			if tgtShiftI && !seenPass4I && a == b && a < 50 {
				t.Fatalf("shrinkOrderedScalarGroup stepped away from shifted member-1 target=80: (%d,%d)", a, b)
			}
			if !tgtShiftI && a == 50 && b == 50 {
				tgtShiftI = true
				rec := cand.Clone()
				rec.Meta[1] = IntMeta(0, 200, 80)
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if !tgtShiftI || resTgtI.Best.Events[0].IntVal != 50 {
			t.Fatalf("shrinkOrderedScalarGroup dynamic target shift failed: shifted=%v best=%d", tgtShiftI, resTgtI.Best.Events[0].IntVal)
		}

		// shrinkPairDelta rejects a diverged Recorded tape that expands logical complexity / length even if ia kind changes.
		resPairGrow := checkedShrinkOpts(t, Tape{
			Events: []ir.Event{ir.IntEvent(10), ir.IntEvent(10)},
			Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 0)},
		}, Config{Budget: 40}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			if len(cand.Events) == 2 && cand.Events[0].IntVal < 10 && cand.Events[0].IntVal+cand.Events[1].IntVal == 20 {
				return EvalResult{
					Accepted: true,
					Recorded: bareAlignedTape(ir.BoolEvent(false), ir.IntEvent(10), ir.IntEvent(10)),
				}
			}
			return EvalResult{}
		})
		if len(resPairGrow.Best.Events) != 2 || resPairGrow.Best.Events[0].IntVal != 10 {
			t.Fatalf("shrinkPairDelta failed to reject expanded diverged Recorded tape: %+v", resPairGrow.Best.Events)
		}
	}
}

func TestShrinkWorstCaseLinearScaling(t *testing.T) {
	vals := make([]int64, 500)
	for i := range vals {
		vals[i] = 1
	}
	vals[123] = 50
	vals[389] = 80
	tape := buildSliceTape(0, 500, vals, 0, 100)

	res := checkedShrink(t, tape, Config{Budget: 2000}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		xs := r.SliceInt(0, 500, 0, 100)
		has13, has7 := false, false
		for _, v := range xs {
			if v >= 13 && !has13 {
				has13 = true
			} else if v >= 7 {
				has7 = true
			}
		}
		if has13 && has7 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(res.Best).SliceInt(0, 500, 0, 100); !slices.Equal(got, []int64{7, 13}) {
		t.Fatalf("500-elem scaling shrink produced %v (trials=%d), want [7 13]", got, res.Trials)
	}

	// Multi-collection non-starvation: an irreducible leading 30-element distinct fixed slice
	// MUST NOT burn quadratic budget re-probing on every micro-step of a trailing 50-element slice.
	leadVals := make([]int64, 30)
	for i := range leadVals {
		leadVals[i] = int64(i)
	}
	trailVals := make([]int64, 50)
	for i := range trailVals {
		trailVals[i] = 1
	}
	trailVals[17], trailVals[39] = 50, 80
	tLead := buildSliceTape(30, 30, leadVals, 0, 100)
	tTrail := buildSliceTape(0, 50, trailVals, 0, 100)
	twoCols := Tape{
		Events: append(slices.Clone(tLead.Events), tTrail.Events...),
		Meta:   append(slices.Clone(tLead.Meta), tTrail.Meta...),
	}
	resTwoCols := checkedShrink(t, twoCols, Config{Budget: 350}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.SliceInt(30, 30, 0, 100)
		b := r.SliceInt(0, 50, 0, 100)
		if !slices.Equal(a, leadVals) {
			return EvalResult{}
		}
		has13, has7 := false, false
		for _, v := range b {
			if v >= 13 && !has13 {
				has13 = true
			} else if v >= 7 {
				has7 = true
			}
		}
		if has13 && has7 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	rTwo := newRecReplay(resTwoCols.Best)
	_ = rTwo.SliceInt(30, 30, 0, 100)
	if gotB := rTwo.SliceInt(0, 50, 0, 100); len(gotB) != 2 || gotB[0] > 13 || gotB[1] > 13 {
		t.Fatalf("two-collection shrink starved trailing slice: got %v (trials=%d), want len=2 <=13", gotB, resTwoCols.Trials)
	}

	// Nested 2D collection linear scaling: 20 distinct rows x 10 cols each shrinking to [rowIdx]
	// must complete well within Budget=600 (O(R*K) rather than quadratic O(R^2*K)).
	var nested2D Tape
	nested2D.Events = append(nested2D.Events, ir.PushSpanEvent(ir.SpanCollection, ""))
	nested2D.Meta = append(nested2D.Meta, EventMeta{})
	for row := range 20 {
		nested2D.Events = append(nested2D.Events, ir.PushSpanEvent(ir.SpanElement, ""))
		nested2D.Meta = append(nested2D.Meta, EventMeta{})
		rowVals := make([]int64, 10)
		for col := range 10 {
			rowVals[col] = int64(row + 1)
		}
		rt := buildSliceTape(0, 10, rowVals, 0, 30)
		nested2D.Events = append(nested2D.Events, rt.Events...)
		nested2D.Meta = append(nested2D.Meta, rt.Meta...)
		nested2D.Events = append(nested2D.Events, ir.PopSpanEvent())
		nested2D.Meta = append(nested2D.Meta, EventMeta{})
	}
	nested2D.Events = append(nested2D.Events, ir.PopSpanEvent())
	nested2D.Meta = append(nested2D.Meta, EventMeta{})
	replay2D := func(cand Tape) ([][]int64, Tape) {
		r := newRecReplay(cand)
		r.push(ir.SpanCollection, "", EventMeta{})
		rows := make([][]int64, 20)
		for row := range 20 {
			r.push(ir.SpanElement, "", EventMeta{})
			rows[row] = r.SliceInt(0, 10, 0, 30)
			r.pop()
		}
		r.pop()
		return rows, r.out
	}
	res2D := checkedShrink(t, nested2D, Config{Budget: 600}, func(cand Tape) EvalResult {
		rows, rec := replay2D(cand)
		for row := range 20 {
			if len(rows[row]) < 1 || rows[row][0] != int64(row+1) {
				return EvalResult{}
			}
		}
		return EvalResult{Accepted: true, Recorded: rec}
	})
	gotRows, _ := replay2D(res2D.Best)
	for row := range 20 {
		if !slices.Equal(gotRows[row], []int64{int64(row + 1)}) {
			t.Fatalf("2D nested collection row %d shrunk to %v (trials=%d), want [%d]", row, gotRows[row], res2D.Trials, row+1)
		}
	}

	// Multi-perm non-starvation: an irreducible leading Perm(16) MUST NOT starve a trailing reversed Perm(16).
	rev16 := reversedPerm(16)
	p16a, p16b := buildPermGroupTape(rev16, 1), buildPermGroupTape(rev16, 2)
	twoPerms := Tape{
		Events: slices.Concat(p16a.Events, p16b.Events),
		Meta:   slices.Concat(p16a.Meta, p16b.Meta),
	}
	resTwoPerms := checkedShrink(t, twoPerms, Config{Budget: 35}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		p1 := r.Perm(16)
		p2 := r.Perm(16)
		if slices.Equal(p1, rev16) && p2[0] == 15 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	rTwoP := newRecReplay(resTwoPerms.Best)
	_ = rTwoP.Perm(16)
	wantP2 := []int{15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}
	if gotP2 := rTwoP.Perm(16); !slices.Equal(gotP2, wantP2) {
		t.Fatalf("two-perm shrink starved trailing perm: got %v (trials=%d), want %v", gotP2, resTwoPerms.Trials, wantP2)
	}
	// Both perms shrinkable: shrinking perm 0 advances cleanly to perm 1 via nextPermRange re-location.
	resBothPerms := checkedShrink(t, twoPerms, Config{Budget: 40}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		p1 := r.Perm(16)
		p2 := r.Perm(16)
		if p1[0] == 15 && p2[0] == 15 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	rBothP := newRecReplay(resBothPerms.Best)
	if gotP1, gotP2 := rBothP.Perm(16), rBothP.Perm(16); !slices.Equal(gotP1, wantP2) || !slices.Equal(gotP2, wantP2) {
		t.Fatalf("two shrinkable perms produced (%v, %v), want both %v", gotP1, gotP2, wantP2)
	}

	// Multi-subslice non-starvation: irreducible leading Subslice(100,10,10) MUST NOT starve trailing Subslice(100,1,20).
	leadSubMeta := SubsliceMeta(100, 10, 10)
	leadSubIdxs := []int{90, 91, 92, 93, 94, 95, 96, 97, 98, 99}
	lEv, lMe := EncodeSubsliceSpan("", leadSubMeta, leadSubIdxs, true)
	trailSubMeta := SubsliceMeta(100, 1, 20)
	trailSubIdxs := make([]int, 20)
	for i := range 20 {
		trailSubIdxs[i] = 50 + i
	}
	tEv, tMe := EncodeSubsliceSpan("", trailSubMeta, trailSubIdxs, true)
	twoSubs := Tape{
		Events: append(lEv, tEv...),
		Meta:   append(lMe, tMe...),
	}
	resTwoSubs := checkedShrink(t, twoSubs, Config{Budget: 120}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		s1 := r.Subslice(100, 10, 10)
		s2 := r.Subslice(100, 1, 20)
		if slices.Equal(s1, leadSubIdxs) && len(s2) >= 1 && s2[len(s2)-1] >= 5 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	rTwoS := newRecReplay(resTwoSubs.Best)
	_ = rTwoS.Subslice(100, 10, 10)
	if gotS2 := rTwoS.Subslice(100, 1, 20); !slices.Equal(gotS2, []int{5}) {
		t.Fatalf("two-subslice shrink starved trailing subslice: got %v (trials=%d), want [5]", gotS2, resTwoSubs.Trials)
	}

	// Multi-recursive-tree non-starvation: irreducible leading depth-3 tree MUST NOT starve trailing depth-4 tree.
	treeA := buildExprTape(3, 50, 0xA1, "pkg.Expr")
	treeB := buildExprTape(4, 50, 0xA1, "pkg.Expr")
	twoTrees := Tape{
		Events: append(slices.Clone(treeA.Events), treeB.Events...),
		Meta:   append(slices.Clone(treeA.Meta), treeB.Meta...),
	}
	resTwoTrees := checkedShrink(t, twoTrees, Config{Budget: 80}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := replayExpr(r, 0xA1, "pkg.Expr")
		b := replayExpr(r, 0xA1, "pkg.Expr")
		if a.size() == 15 && b.maxLeaf() >= 10 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	rTwoT := newRecReplay(resTwoTrees.Best)
	_ = replayExpr(rTwoT, 0xA1, "pkg.Expr")
	if gotB := replayExpr(rTwoT, 0xA1, "pkg.Expr"); gotB.size() != 1 || gotB.leaf != 10 {
		t.Fatalf("two-tree recursive shrink starved trailing tree: size=%d leaf=%d (trials=%d), want (1,10)",
			gotB.size(), gotB.leaf, resTwoTrees.Trials)
	}

	// UniqueSlice adjacent-swap non-starvation: 15-element reversed permutation [15..1] where
	// every dedup fails MUST sort to [1..15] within Budget=300 (without re-running Step 2 dedup
	// between swaps, which would burn ~8,900 trials).
	uniqInit := make([]int64, 15)
	wantUniq := make([]int64, 15)
	for i := range 15 {
		uniqInit[i] = int64(15 - i)
		wantUniq[i] = int64(i + 1)
	}
	resUniq := checkedShrink(t, buildSliceTape(15, 15, uniqInit, 1, 15), Config{Budget: 300}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		xs := r.SliceInt(15, 15, 1, 15)
		var seen [16]bool
		for _, v := range xs {
			if v < 1 || v > 15 || seen[v] {
				return EvalResult{}
			}
			seen[v] = true
		}
		return EvalResult{Accepted: true, Recorded: r.out}
	})
	if got := newRecReplay(resUniq.Best).SliceInt(15, 15, 1, 15); !slices.Equal(got, wantUniq) {
		t.Fatalf("UniqueSlice 15-elem swap starved: got %v (trials=%d), want %v", got, resUniq.Trials, wantUniq)
	}

	// Multi-index Subslice(200, 10, 10) preserved-lo non-starvation: [190..199] -> [10,20..100] in Budget=120,
	// plus Subslice(1000, 1, 1) [999] -> [500] in Budget=12 (O(log N) instead of O(log^2 N)).
	sub10Meta := SubsliceMeta(200, 10, 10)
	s10Ev, s10Me := EncodeSubsliceSpan("", sub10Meta, []int{190, 191, 192, 193, 194, 195, 196, 197, 198, 199}, true)
	resSub10 := checkedShrink(t, Tape{Events: s10Ev, Meta: s10Me}, Config{Budget: 120}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(200, 10, 10)
		if len(idxs) != 10 {
			return EvalResult{}
		}
		for i, v := range idxs {
			if v < 10*(i+1) {
				return EvalResult{}
			}
		}
		return EvalResult{Accepted: true, Recorded: r.out}
	})
	wantSub10 := []int{10, 20, 30, 40, 50, 60, 70, 80, 90, 100}
	if got := newRecReplay(resSub10.Best).Subslice(200, 10, 10); !slices.Equal(got, wantSub10) {
		t.Fatalf("Subslice(200,10,10) starved: got %v (trials=%d), want %v", got, resSub10.Trials, wantSub10)
	}
	sub1kMeta := SubsliceMeta(1000, 1, 1)
	s1kEv, s1kMe := EncodeSubsliceSpan("", sub1kMeta, []int{999}, true)
	resSub1k := checkedShrink(t, Tape{Events: s1kEv, Meta: s1kMe}, Config{Budget: 12}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(1000, 1, 1)
		if len(idxs) == 1 && idxs[0] >= 500 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resSub1k.Best).Subslice(1000, 1, 1); !slices.Equal(got, []int{500}) {
		t.Fatalf("Subslice(1000,1,1) discarded lo: got %v (trials=%d), want [500]", got, resSub1k.Trials)
	}

	// Multi-EvChoice linear sweep: 20 irreducible fixed-slice Bool/Bytes elements followed by
	// 10 shrinkable EvChoices MUST shrink all 10 choices to 0 in one linear pass (Budget=350).
	var choiceTape Tape
	choiceTape.Events = append(choiceTape.Events, ir.PushSpanEvent(ir.SpanCollection, ""))
	choiceTape.Meta = append(choiceTape.Meta, EventMeta{})
	for i := range 20 {
		choiceTape.Events = append(choiceTape.Events,
			ir.PushSpanEvent(ir.SpanElement, ""),
			ir.BytesEvent([]byte{byte('a' + i)}),
			ir.PopSpanEvent(),
		)
		bA := ir.ByteRangeAlphabet('a', 'z')
		choiceTape.Meta = append(choiceTape.Meta, EventMeta{}, BytesMeta(1, 1, &bA), EventMeta{})
	}
	choiceTape.Events = append(choiceTape.Events, ir.PopSpanEvent())
	choiceTape.Meta = append(choiceTape.Meta, EventMeta{})
	choiceStart := len(choiceTape.Events)
	for range 10 {
		choiceTape.Events = append(choiceTape.Events, ir.ChoiceEvent(2))
		choiceTape.Meta = append(choiceTape.Meta, ChoiceMeta([]uint32{1, 1, 1}))
	}
	resMultiChoice := checkedShrink(t, choiceTape, Config{Budget: 350}, func(cand Tape) EvalResult {
		// Pin the 20 Bytes elements and allow all 10 trailing choices to shrink freely to 0.
		for i := range 20 {
			evIdx := 2 + i*3
			if len(cand.Events[evIdx].BytesVal) != 1 || cand.Events[evIdx].BytesVal[0] != byte('a'+i) {
				return EvalResult{}
			}
		}
		return EvalResult{Accepted: true, Recorded: cand}
	})
	for i := range 10 {
		if got := resMultiChoice.Best.Events[choiceStart+i].UintVal; got != 0 {
			t.Fatalf("multi-EvChoice choice %d stayed %d (trials=%d), want 0", i, got, resMultiChoice.Trials)
		}
	}

	// Pinned-prefix Perm(64): preserving lo across multiple Step 2 acceptances collapses p[34..63]
	// to [0..29] in Budget=9 (7 trials with preserved lo vs >=12 trials when lo is discarded).
	perm64Tape := buildPermGroupTape(reversedPerm(64), 7)
	resPerm64 := checkedShrink(t, perm64Tape, Config{Budget: 9}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		p := r.Perm(64)
		for i := range 34 {
			if p[i] != 63-i {
				return EvalResult{}
			}
		}
		return EvalResult{Accepted: true, Recorded: r.out}
	})
	wantTail64 := make([]int, 30)
	for i := range 30 {
		wantTail64[i] = i
	}
	if got := newRecReplay(resPerm64.Best).Perm(64); !slices.Equal(got[34:], wantTail64) {
		t.Fatalf("pinned-prefix Perm(64) Step 2 discarded lo: tail=%v (trials=%d), want %v", got[34:], resPerm64.Trials, wantTail64)
	}

	// Dynamic Recorded resync checks for shrinkOneCollection Step 2/3 (including unbalanced Recorded),
	// shrinkOneSubslice Step 2, and shrinkOnePerm Step 3 (both gid==0 and mid-group gid mismatch).
	for _, repl := range []Tape{
		{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}},
		{Events: []ir.Event{ir.PopSpanEvent()}, Meta: []EventMeta{{}}},
	} {
		resColDrop := checkedShrinkOpts(t, buildSliceTape(2, 2, []int64{20, 2}, 0, 30), Config{Budget: 20}, shrinkAuditOpts{
			allowMalformedRecorded: true,
			nonCausalOrStateful:    true,
		}, func(cand Tape) EvalResult {
			if len(cand.Events) > 5 && cand.Events[2].IntVal == 2 && cand.Events[5].IntVal == 2 {
				return EvalResult{Accepted: true, Recorded: repl}
			}
			return EvalResult{}
		})
		if resColDrop.Best.Digest() != repl.Digest() {
			t.Fatalf("shrinkOneCollection Step 2 drop resync failed: %+v", resColDrop.Best.Events)
		}
	}
	subResyncMeta := SubsliceMeta(10, 1, 1)
	srEv, srMe := EncodeSubsliceSpan("", subResyncMeta, []int{9}, true)
	srTape := Tape{
		Events: append(srEv, ir.IntEvent(50)),
		Meta:   append(srMe, IntMeta(0, 100, 0)),
	}
	resSubRecDiff := checkedShrinkOpts(t, srTape, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(10, 1, 1)
		_ = r.Int(0, 100, 0)
		// Modify trailing Int in Recorded so s.bestDigest != s.lastCandDigest on every acceptance!
		r.out.Events[len(r.out.Events)-1].IntVal = int64(idxs[0])
		if len(idxs) == 1 && idxs[0] >= 3 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resSubRecDiff.Best).Subslice(10, 1, 1); !slices.Equal(got, []int{3}) {
		t.Fatalf("shrinkOneSubslice Recorded-diff resync produced %v, want [3]", got)
	}
	emptyRec := Tape{Events: []ir.Event{}, Meta: []EventMeta{}}
	resSubDrop := checkedShrink(t, Tape{Events: srEv, Meta: srMe}, Config{Budget: 20}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: emptyRec}
	})
	if len(resSubDrop.Best.Events) != 0 {
		t.Fatalf("shrinkOneSubslice drop resync failed: %+v", resSubDrop.Best.Events)
	}
	resSubMidDrop := checkedShrinkOpts(t, Tape{Events: srEv, Meta: srMe}, Config{Budget: 20}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(10, 1, 1)
		if len(idxs) == 1 && idxs[0] >= 4 {
			return EvalResult{Accepted: true, Recorded: emptyRec}
		}
		return EvalResult{}
	})
	if len(resSubMidDrop.Best.Events) != 0 {
		t.Fatalf("shrinkOneSubslice binary-search mid drop resync failed: %+v", resSubMidDrop.Best.Events)
	}
	subEarlyMeta := SubsliceMeta(6, 2, 2)
	seEv, seMe := EncodeSubsliceSpan("", subEarlyMeta, []int{4, 5}, true)
	earlyDivTriggered := false
	resSubEarlyDiv := checkedShrinkOpts(t, Tape{Events: seEv, Meta: seMe}, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if earlyDivTriggered && len(cand.Events) > 0 {
			t.Fatalf("shrinkOneSubslice early-gap loop continued probing stale SpanSubslice after divergence: %+v", cand.Events)
		}
		r := newRecReplay(cand)
		idxs := r.Subslice(6, 2, 2)
		if len(idxs) == 2 && idxs[0] >= 1 && idxs[1] == 4 {
			earlyDivTriggered = true
			return EvalResult{Accepted: true, Recorded: emptyRec}
		}
		return EvalResult{}
	})
	if !earlyDivTriggered || len(resSubEarlyDiv.Best.Events) != 0 {
		t.Fatalf("shrinkOneSubslice early-gap binary-search divergence break failed: %+v", resSubEarlyDiv.Best.Events)
	}
	// Recorded dropping SubsliceMeta to zero EventMeta (while shrinking a leading Int so logical
	// complexity strictly decreases) during SpanSubslice shrinking (both length reduction and Step 2B
	// binary search) must halt subslice probes cleanly via DecodeSubsliceIndices !ok -> idxs = nil.
	bareVarMeta := SubsliceMeta(6, 0, 4)
	bvEv, bvMe := EncodeSubsliceSpan("", bareVarMeta, []int{1, 3, 5}, true)
	bvLead := Tape{
		Events: append([]ir.Event{ir.IntEvent(10)}, bvEv...),
		Meta:   append([]EventMeta{IntMeta(0, 20, 0)}, bvMe...),
	}
	resBareVar := checkedShrinkOpts(t, bvLead, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		nodes, bal := ir.BuildSpanTree(cand.Events)
		if !bal || len(nodes) != 2 {
			t.Fatalf("SpanSubslice emitted unbalanced events: %+v", cand.Events)
		}
		if len(cand.Events) == 2 {
			return EvalResult{}
		}
		idxs, ok := DecodeSubsliceIndices(cand.Events, nodes[1], bareVarMeta)
		if !ok {
			t.Fatalf("SpanSubslice emitted malformed headerless events: %+v", cand.Events)
		}
		if len(idxs) >= 1 && idxs[len(idxs)-1] >= 3 {
			return EvalResult{
				Accepted: true,
				Recorded: bareAlignedTape(ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()),
			}
		}
		return EvalResult{}
	})
	if len(resBareVar.Best.Events) != 2 {
		t.Fatalf("zero-meta variable SpanSubslice resync failed: %+v", resBareVar.Best.Events)
	}
	seLead := Tape{
		Events: append([]ir.Event{ir.IntEvent(10)}, seEv...),
		Meta:   append([]EventMeta{IntMeta(0, 20, 0)}, seMe...),
	}
	resBareEarly := checkedShrinkOpts(t, seLead, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		nodes, bal := ir.BuildSpanTree(cand.Events)
		if !bal || len(nodes) != 2 {
			t.Fatalf("fixed SpanSubslice emitted unbalanced events: %+v", cand.Events)
		}
		if len(cand.Events) == 2 {
			return EvalResult{}
		}
		idxs, ok := DecodeSubsliceIndices(cand.Events, nodes[1], subEarlyMeta)
		if !ok {
			t.Fatalf("fixed SpanSubslice emitted malformed events: %+v", cand.Events)
		}
		if len(idxs) == 2 && idxs[0] >= 2 && slices.Contains(idxs, 4) {
			return EvalResult{
				Accepted: true,
				Recorded: bareAlignedTape(ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()),
			}
		}
		return EvalResult{}
	})
	if len(resBareEarly.Best.Events) != 2 {
		t.Fatalf("zero-meta early-gap SpanSubslice = %+v, want 2-event empty SpanSubslice", resBareEarly.Best.Events)
	}
	// shrinkOnePerm Step 3 dynamic gid==0 and mid-group gid-mismatch resync on [2, 0, 1, 3].
	permDrop3 := buildPermGroupTape([]int{2, 0, 1, 3}, 8)
	for _, replMeta := range [][]EventMeta{
		{IntMeta(0, 3, 0), IntMeta(0, 3, 0), IntMeta(0, 3, 0)},
		{PermMeta(3, 8), IntMeta(0, 3, 0), PermMeta(1, 8)},
	} {
		resPermStep3Drop := checkedShrinkOpts(t, permDrop3, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			p := DecodeLehmer([]int{int(cand.Events[0].IntVal), int(cand.Events[1].IntVal), int(cand.Events[2].IntVal)})
			if slices.Equal(p, []int{0, 2, 1, 3}) {
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: []ir.Event{ir.IntEvent(0), ir.IntEvent(1), ir.IntEvent(0)},
						Meta:   slices.Clone(replMeta),
					},
				}
			}
			return EvalResult{}
		})
		if resPermStep3Drop.Best.Meta[1].permGroup() != 0 {
			t.Fatalf("shrinkOnePerm Step 3 gid-change resync failed: %+v", resPermStep3Drop.Best.Meta)
		}
	}

	// Pass 4 SpanSubslice skip-coin non-starvation: Subslice(500,1,1) at [400] followed by Int(900)
	// MUST NOT burn 400 trials flipping Knuth-S skip-coins in shrinkPrimitives, shrinking Int(900) -> 10 in Budget=60!
	sub500Meta := SubsliceMeta(500, 1, 1)
	s500Ev, s500Me := EncodeSubsliceSpan("", sub500Meta, []int{400}, true)
	subIntTape := Tape{
		Events: append(s500Ev, ir.IntEvent(900)),
		Meta:   append(s500Me, IntMeta(0, 1000, 0)),
	}
	resSubInt := checkedShrink(t, subIntTape, Config{Budget: 60}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(500, 1, 1)
		v := r.Int(0, 1000, 0)
		if len(idxs) == 1 && idxs[0] >= 400 && v >= 10 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	rSubInt := newRecReplay(resSubInt.Best)
	gotSub500 := rSubInt.Subslice(500, 1, 1)
	gotTrailingInt := rSubInt.Int(0, 1000, 0)
	if !slices.Equal(gotSub500, []int{400}) || gotTrailingInt != 10 {
		t.Fatalf("Pass 4 SpanSubslice skip-coins starved trailing Int: sub=%v int=%d (trials=%d), want ([400], 10)",
			gotSub500, gotTrailingInt, resSubInt.Trials)
	}
	// Wire-decoded SpanSubslice (aligned zero EventMeta) still falls through Pass 4 so raw EvBool/EvInt shrink cleanly.
	wireSub := bareAlignedTape(ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(2), ir.BoolEvent(true), ir.PopSpanEvent())
	resWireSub := checkedShrink(t, wireSub, Config{Budget: 30}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true}
	})
	if resWireSub.Best.Events[1].IntVal != 0 || resWireSub.Best.Events[2].BoolVal {
		t.Fatalf("wire-decoded SpanSubslice (zero Meta) did not shrink in Pass 4: %+v", resWireSub.Best.Events)
	}

	// Pass 4 closed SpanCollection length header skip (prevents desync on nil-Recorded eval),
	// while Open SpanCollection length header falls through to canonicalize stale lenEv > len(elems).
	closed10 := buildSliceTape(0, 20, []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, 0, 20)
	resClosedNoRec := checkedShrink(t, closed10, Config{Budget: 200}, func(cand Tape) EvalResult {
		nodes, bal := ir.BuildSpanTree(cand.Events)
		if !bal || len(nodes) < 2 {
			return EvalResult{}
		}
		if len(nodes[1].Children) != 10 {
			return EvalResult{}
		}
		// Return Recorded.Events == nil: Pass 4 MUST NOT shrink lenEv below 10 leaving a desynced tape!
		return EvalResult{Accepted: true}
	})
	if resClosedNoRec.Best.Events[1].IntVal != 10 {
		t.Fatalf("Pass 4 desynced closed SpanCollection lenEv to %d with 10 children", resClosedNoRec.Best.Events[1].IntVal)
	}
	openStaleLen := buildOpenSliceTape(ir.SpanAction, 5, 20, 18, []int64{1, 2}, 0, 10, true)
	resOpenStale := checkedShrink(t, openStaleLen, Config{Budget: 50}, func(cand Tape) EvalResult {
		if len(cand.Events) == 7 && cand.Events[1].IntVal >= 5 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if resOpenStale.Best.Events[1].IntVal != 5 {
		t.Fatalf("Pass 4 did not canonicalize Open SpanCollection stale lenEv: got %d, want 5", resOpenStale.Best.Events[1].IntVal)
	}

	// shrinkSliceLen Stage 2 O(log N) preserved-lo prefix binary search: 1000-byte slice failing len>=501 in Budget=12.
	fullB := ir.FullByteAlphabet()
	buf1k := make([]byte, 1000)
	for i := range buf1k {
		buf1k[i] = 'x'
	}
	resBS1k := checkedShrink(t, Tape{
		Events: []ir.Event{ir.BytesEvent(buf1k)},
		Meta:   []EventMeta{BytesMeta(0, 1000, &fullB)},
	}, Config{Budget: 12}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: len(cand.Events[0].BytesVal) >= 501}
	})
	if len(resBS1k.Best.Events[0].BytesVal) != 501 {
		t.Fatalf("shrinkSliceLen Stage 2 discarded lo: len=%d (trials=%d), want 501",
			len(resBS1k.Best.Events[0].BytesVal), resBS1k.Trials)
	}

	// shrinkSliceLen Stage 3 true Zeller ddmin (no restart-from-top): 60 distinct elements with 10 spaced
	// required indices {0,6,12,18,24,30,36,42,48,59} converges cleanly within Budget=110 (vs ~500+ with restart).
	dd60Vals := make([]int64, 60)
	for i := range 60 {
		dd60Vals[i] = int64(i)
	}
	reqSet := []int64{0, 6, 12, 18, 24, 30, 36, 42, 48, 59}
	resDD60 := checkedShrink(t, buildSliceTape(0, 60, dd60Vals, 0, 60), Config{Budget: 85}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		xs := r.SliceInt(0, 60, 0, 60)
		for _, need := range reqSet {
			if !slices.Contains(xs, need) {
				return EvalResult{}
			}
		}
		return EvalResult{Accepted: true, Recorded: r.out}
	})
	if got := newRecReplay(resDD60.Best).SliceInt(0, 60, 0, 60); !slices.Equal(got, reqSet) {
		t.Fatalf("shrinkSliceLen ddmin starved on 60->10 spaced elements: got %v (trials=%d), want %v",
			got, resDD60.Trials, reqSet)
	}

	// shrinkSliceLen adaptive Recorded edge paths:
	// (a) Stage 2 lo >= hi reset after Recorded shrinks sequence below lo,
	// (b) Stage 3 ddmin same-length Recorded break guard,
	// (c) shrinkOneCollection Step 1 dynamic collection removal fallback.
	resLoReset := checkedShrinkOpts(t, bareAlignedTape(ir.BytesEvent([]byte("abcdefgh"))), Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		b := cand.Events[0].BytesVal
		if len(b) == 6 { // mid=4 failed -> lo=4, and mid=6 accepts with Recorded len=2 < lo=4!
			return EvalResult{Accepted: true, Recorded: bareAlignedTape(ir.BytesEvent([]byte("xy")))}
		}
		return EvalResult{}
	})
	if string(resLoReset.Best.Events[0].BytesVal) != "xy" {
		t.Fatalf("shrinkSliceLen Stage 2 lo>=hi reset failed: got %q", resLoReset.Best.Events[0].BytesVal)
	}
	resDDPad := checkedShrinkOpts(t, bareAlignedTape(ir.BytesEvent([]byte("abcd"))), Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if string(cand.Events[0].BytesVal) == "cd" { // Stage 3 ddmin deletes "ab", eval pads back to len 4 ("aabc" < "abcd")!
			return EvalResult{Accepted: true, Recorded: bareAlignedTape(ir.BytesEvent([]byte("aabc")))}
		}
		return EvalResult{}
	})
	if string(resDDPad.Best.Events[0].BytesVal) != "aabc" {
		t.Fatalf("shrinkSliceLen Stage 3 same-len Recorded guard failed: got %q", resDDPad.Best.Events[0].BytesVal)
	}
	resColStep1Drop := checkedShrink(t, buildSliceTape(0, 10, []int64{1, 2, 3, 4}, 0, 10), Config{Budget: 20}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}}
	})
	if len(resColStep1Drop.Best.Events) != 1 || resColStep1Drop.Best.Events[0].Kind != ir.EvBool {
		t.Fatalf("shrinkOneCollection Step 1 drop resync failed: %+v", resColStep1Drop.Best.Events)
	}
	colRecDiff := buildSliceTape(0, 10, []int64{1, 2, 3, 4, 5, 6}, 0, 10)
	colRecDiff.Events = append(colRecDiff.Events, ir.IntEvent(99))
	colRecDiff.Meta = append(colRecDiff.Meta, IntMeta(0, 100, 0))
	resColStep1RecDiff := checkedShrinkOpts(t, colRecDiff, Config{Budget: 60}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		xs := r.SliceInt(0, 10, 0, 10)
		_ = r.Int(0, 100, 0)
		// Modify trailing Int in Recorded so s.bestDigest != s.lastCandDigest during Step 1 resync!
		r.out.Events[len(r.out.Events)-1].IntVal = int64(len(xs))
		if len(xs) >= 2 && xs[len(xs)-1] >= 4 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resColStep1RecDiff.Best).SliceInt(0, 10, 0, 10); !slices.Equal(got, []int64{0, 4}) {
		t.Fatalf("shrinkOneCollection Step 1 Recorded-diff resync produced %v, want [0 4]", got)
	}

	// shrinkSeqOrder convergence: reversed 15-element unique string "onmlkjihgfedcba" sorts to
	// "abcdefghijklmno" within Budget=300 across both EvBytes and EvRunes!
	for _, ad := range seqTestAdapters() {
		resSort15 := checkedShrink(t, Tape{
			Events: []ir.Event{ad.mkEv("onmlkjihgfedcba")},
			Meta:   []EventMeta{ad.rangeMeta(15, 15, 'a', 'o')},
		}, Config{Budget: 300}, func(cand Tape) EvalResult {
			s := ad.readStr(cand.Events[0])
			if len(s) != 15 {
				return EvalResult{}
			}
			var seen [15]bool
			for i := range 15 {
				ch := s[i]
				if ch < 'a' || ch > 'o' || seen[ch-'a'] {
					return EvalResult{}
				}
				seen[ch-'a'] = true
			}
			return EvalResult{Accepted: true, Recorded: cand}
		})
		if got := ad.readStr(resSort15.Best.Events[0]); got != "abcdefghijklmno" {
			t.Fatalf("%s unique-15 order shrink starved: got %q (trials=%d), want \"abcdefghijklmno\"", ad.name, got, resSort15.Trials)
		}
	}

	// Pass 4 before Pass 5A (SpanCollection): descending 40-element fixed slice [40..1] failing
	// xs[39]>=1 zeroes unconstrained elements [0..38] in ~39 trials within Budget=100 (instead of
	// burning 1,036+ trials on dedup + bubble-sort before primitive shrinking runs).
	desc40 := make([]int64, 40)
	want40 := make([]int64, 40)
	for i := range 40 {
		desc40[i] = int64(40 - i)
	}
	want40[39] = 1
	resDesc40 := checkedShrink(t, buildSliceTape(40, 40, desc40, 0, 40), Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		xs := r.SliceInt(40, 40, 0, 40)
		if len(xs) == 40 && xs[39] >= 1 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resDesc40.Best).SliceInt(40, 40, 0, 40); !slices.Equal(got, want40) {
		t.Fatalf("descending 40-elem slice starved primitive zeroing: got %v (trials=%d), want [0..0 1]", got, resDesc40.Trials)
	}

	// Pass 2 prefix+suffix O(log k) zeroing & Pass 4 before Pass 5B (Perm):
	// (a) Perm(40) reversed failing p[38] > p[39] collapses via prefix zeroing in Budget=20 (vs 779 swaps).
	perm40Tape := buildPermGroupTape(reversedPerm(40), 9)
	resP40Tail := checkedShrink(t, perm40Tape, Config{Budget: 20}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		p := r.Perm(40)
		if p[38] > p[39] {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	wantP40Tail := make([]int, 40)
	for i := range 40 {
		wantP40Tail[i] = i
	}
	wantP40Tail[38], wantP40Tail[39] = 39, 38
	if got := newRecReplay(resP40Tail.Best).Perm(40); !slices.Equal(got, wantP40Tail) {
		t.Fatalf("Perm(40) tail inversion prefix zeroing got %v (trials=%d), want %v", got, resP40Tail.Trials, wantP40Tail)
	}

	// (b) Perm(40) reversed failing middle inversion p[19] > p[20] collapses via suffix+prefix+Pass 4 in Budget=30 (vs 590 swaps).
	resP40Mid := checkedShrink(t, perm40Tape, Config{Budget: 30}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		p := r.Perm(40)
		if p[19] > p[20] {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	wantP40Mid := make([]int, 40)
	for i := range 40 {
		wantP40Mid[i] = i
	}
	wantP40Mid[19], wantP40Mid[20] = 20, 19
	if got := newRecReplay(resP40Mid.Best).Perm(40); !slices.Equal(got, wantP40Mid) {
		t.Fatalf("Perm(40) middle inversion got %v (trials=%d), want %v", got, resP40Mid.Trials, wantP40Mid)
	}

	// (c) Perm(50) reversed failing p[49] == 0 collapses via Pass 4 digit shrink in Budget=350 (vs 1,176 swaps).
	perm50Tape := buildPermGroupTape(reversedPerm(50), 10)
	resP50Zero := checkedShrink(t, perm50Tape, Config{Budget: 350}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		p := r.Perm(50)
		if p[49] == 0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	wantP50Zero := make([]int, 50)
	for i := range 49 {
		wantP50Zero[i] = i + 1
	}
	wantP50Zero[49] = 0
	if got := newRecReplay(resP50Zero.Best).Perm(50); !slices.Equal(got, wantP50Zero) {
		t.Fatalf("Perm(50) p[49]==0 got %v (trials=%d), want %v", got, resP50Zero.Trials, wantP50Zero)
	}

	// (d) Prefix zeroing dynamic tape-shortening resync exercises end > len(s.best.Events) !ok exit in Pass 2 Step 3.
	resP40PrefixDrop := checkedShrinkOpts(t, perm40Tape, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		p := DecodeLehmer(func() []int {
			d := make([]int, 39)
			for i := range 39 {
				d[i] = int(cand.Events[i].IntVal)
			}
			return d
		}())
		if p[38] > p[39] {
			return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{}, Meta: []EventMeta{}}}
		}
		return EvalResult{}
	})
	if len(resP40PrefixDrop.Best.Events) != 0 {
		t.Fatalf("prefix-zeroing shortening resync did not commit empty tape: %+v", resP40PrefixDrop.Best.Events)
	}

	// Pre-evaluation four-tier comparator guard in tryCandKind: when a variable SpanSubslice carries
	// custom IntMeta(2, 4, 3) (ShrinkTo(3)) on its length header at [0, 1, 2], Stage 1's length-2
	// proposal is blocked pre-evaluation by compareShrinkTapes(cand, s.best) >= 0 with 0 eval calls.
	subCustomLenMeta := SubsliceMeta(5, 2, 4)
	sclEv, sclMe := EncodeSubsliceSpan("", subCustomLenMeta, []int{0, 1, 2}, true)
	sclMe[1] = IntMeta(2, 4, 3)
	resSubCustomLen := checkedShrink(t, Tape{Events: sclEv, Meta: sclMe}, Config{Budget: 30}, func(cand Tape) EvalResult {
		t.Fatalf("tryCandKind pre-eval guard failed to block length=%d away from ShrinkTo(3)", cand.Events[1].IntVal)
		return EvalResult{}
	})
	if resSubCustomLen.Trials != 0 {
		t.Fatalf("SpanSubslice custom-target pre-eval guard consumed %d trials, want 0", resSubCustomLen.Trials)
	}

	// isStructuralLenEvent SpanSubslice guard with partner EvInt(3) under nil-Recorded eval:
	// Pass 3A (shrinkCoupledOrderedScalars) and Pass 6 (shrinkPairedDelta) MUST NOT desync SpanSubslice's length header!
	varSubMeta := SubsliceMeta(10, 1, 5)
	vsEv, vsMe := EncodeSubsliceSpan("", varSubMeta, []int{2, 5, 8}, true)
	varSubPartner := Tape{
		Events: append(vsEv, ir.IntEvent(3)),
		Meta:   append(vsMe, IntMeta(0, 10, 0)),
	}
	resVarSubPartner := checkedShrink(t, varSubPartner, Config{Budget: 100}, func(cand Tape) EvalResult {
		nodes, bal := ir.BuildSpanTree(cand.Events)
		if !bal || len(nodes) < 2 {
			return EvalResult{}
		}
		// Require exact 3 selected indices (pinning skip-coins/count) while accepting nil Recorded!
		// If Pass 3A or Pass 6 mutates SpanSubslice's length EvInt (Events[1]) alongside the partner Int(3),
		// DecodeSubsliceIndices length will desync from the 3 true-take coins or drop below 3.
		if cand.Events[1].IntVal != 3 {
			// Accept on desync if partner also moved (simulating nil-Recorded predicate that checks raw coins/partner).
			if cand.Events[len(cand.Events)-1].IntVal == cand.Events[1].IntVal {
				return EvalResult{Accepted: true}
			}
			return EvalResult{}
		}
		idxs, ok := DecodeSubsliceIndices(cand.Events, nodes[1], varSubMeta)
		if ok && len(idxs) == 3 && cand.Events[len(cand.Events)-1].IntVal == 3 {
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	if resVarSubPartner.Best.Events[1].IntVal != 3 {
		t.Fatalf("Pass 3A/6 desynced variable SpanSubslice length header to %d", resVarSubPartner.Best.Events[1].IntVal)
	}
	// Converse witness for isStructuralLenEvent case ir.SpanSubslice: when Meta is absent (wire-decoded)
	// or invalid (SubsliceMeta(0, 0, 0)), Events[1] is NOT owned by Pass 1C and MUST participate in Pass 3
	// coupled equal-scalar shrinking ((5, 5) -> (0, 0) under a == b).
	for _, unownedTape := range []Tape{
		bareAlignedTape(ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(5), ir.PopSpanEvent(), ir.IntEvent(5)),
		{
			Events: []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(5), ir.PopSpanEvent(), ir.IntEvent(5)},
			Meta:   []EventMeta{SubsliceMeta(0, 0, 0), IntMeta(0, 10, 0), {}, IntMeta(0, 10, 0)},
		},
	} {
		resUnowned := checkedShrinkOpts(t, unownedTape, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
			if len(cand.Events) == 4 && cand.Events[1].IntVal == cand.Events[3].IntVal {
				return EvalResult{Accepted: true, Recorded: cand}
			}
			return EvalResult{}
		})
		if resUnowned.Best.Events[1].IntVal != 0 || resUnowned.Best.Events[3].IntVal != 0 {
			t.Fatalf("unowned SpanSubslice EvInt failed coupled Pass 3 shrink: %+v", resUnowned.Best.Events)
		}
	}
}

func TestTargetMutateTapeAllPrimitivesAndSpans(t *testing.T) {
	rng := rand.New(rand.NewPCG(1357, 2468))

	var zeroTS TargetScheduler
	if zeroTS.HasTargets() || zeroTS.BestTargets() != nil || zeroTS.Labels() != nil || zeroTS.Elites("a") != nil {
		t.Fatalf("zero TargetScheduler unexpected non-empty state")
	}
	if _, _, ok := zeroTS.Propose(rng); ok {
		t.Fatalf("zero TargetScheduler.Propose returned ok=true")
	}
	if _, _, ok := zeroTS.NextCandidate(rng); ok {
		t.Fatalf("zero TargetScheduler.NextCandidate returned ok=true")
	}
	zeroTS.RecordTrial(rng, 0, 10, Tape{}, map[string]float64{"empty": 1})
	if _, _, ok := zeroTS.Propose(rng); ok {
		t.Fatalf("empty-tape TargetScheduler.Propose returned ok=true")
	}
	if len(MutateTape(rng, Tape{}).Events) != 0 {
		t.Fatalf("MutateTape(empty) returned non-empty")
	}

	max32, _ := ir.FloatMaxRank(32, 0)
	loR32, hiR32, _ := ir.Float32RangeBounds(2.0, 8.0, 0)
	seedR32, _ := ir.Float32ToRank(4.0, 0)
	loR64, hiR64, _ := ir.Float64RangeBounds(10.0, 20.0, 0)
	if loR64 <= max32 {
		t.Fatalf("expected Float64 rank interval above max32: loR64=%d max32=%d", loR64, max32)
	}
	seedR64, _ := ir.Float64ToRank(15.0, 0)
	bAlpha := ir.ByteRangeAlphabet('a', 'f')
	rAlpha := ir.CustomRuneAlphabet("α€𝄞β∂🚀")
	primTape := Tape{
		Events: []ir.Event{
			ir.BoolEvent(false),
			ir.ChoiceEvent(1),
			ir.IntEvent(50),
			ir.UintEvent(50),
			ir.Float32Event(4.0),
			ir.Float64Event(15.0),
			ir.BytesEvent([]byte("abc")),
			ir.RunesEvent("α€𝄞"),
		},
		Meta: []EventMeta{
			{},
			ChoiceMeta([]uint32{0, 1, 0, 1}),
			IntMeta(10, 100, 10),
			UintMeta(10, 100, 10),
			FloatMeta(0, loR32, hiR32),
			FloatMeta(0, loR64, hiR64),
			BytesMeta(1, 6, &bAlpha),
			RunesMeta(1, 6, &rAlpha),
		},
	}
	var sawBoolFlip, sawF32Change, sawF32Local, sawF64Change, sawF64Local bool
	for range 400 {
		m := MutateTape(rng, primTape)
		if m.Events[0].BoolVal {
			sawBoolFlip = true
		}
		if c := m.Events[1].UintVal; c != 1 && c != 3 {
			t.Fatalf("MutateTape Choice escaped positive arms: %d", c)
		}
		if v := m.Events[2].IntVal; v < 10 || v > 100 {
			t.Fatalf("MutateTape Int out of [10,100]: %d", v)
		}
		if v := m.Events[3].UintVal; v < 10 || v > 100 {
			t.Fatalf("MutateTape Uint out of [10,100]: %d", v)
		}
		u32 := m.Events[4].UintVal
		if u32 > math.MaxUint32 || !ir.IsCanonicalFloat32Bits(uint32(u32)) {
			t.Fatalf("MutateTape Float32 non-canonical bits: 0x%x", u32)
		}
		r32, ok32 := ir.FloatBitsToRank(32, u32, 0)
		if !ok32 || r32 < loR32 || r32 > hiR32 {
			t.Fatalf("MutateTape Float32 rank (%d,%v) escaped [%d,%d]", r32, ok32, loR32, hiR32)
		}
		if r32 != seedR32 {
			sawF32Change = true
			if absDiffU64(r32, seedR32) <= 64 {
				sawF32Local = true
			}
		}
		u64 := m.Events[5].UintVal
		if !ir.IsCanonicalFloat64Bits(u64) {
			t.Fatalf("MutateTape Float64 non-canonical bits: 0x%x", u64)
		}
		r64, ok64 := ir.FloatBitsToRank(64, u64, 0)
		if !ok64 || r64 < loR64 || r64 > hiR64 {
			t.Fatalf("MutateTape Float64 rank (%d,%v) escaped [%d,%d]", r64, ok64, loR64, hiR64)
		}
		if r64 != seedR64 {
			sawF64Change = true
			if absDiffU64(r64, seedR64) <= 64 {
				sawF64Local = true
			}
		}
		if b := m.Events[6].BytesVal; len(b) < 1 || len(b) > 6 {
			t.Fatalf("MutateTape Bytes len out of [1,6]: %d", len(b))
		} else {
			for _, ch := range b {
				if !bAlpha.Contains(ch) {
					t.Fatalf("MutateTape Bytes illegal byte 0x%02x", ch)
				}
			}
		}
		if !utf8.ValidString(m.Events[7].StrVal) {
			t.Fatalf("MutateTape Runes invalid UTF-8: %q", m.Events[7].StrVal)
		}
		if rs := []rune(m.Events[7].StrVal); len(rs) < 1 || len(rs) > 6 {
			t.Fatalf("MutateTape Runes len out of [1,6]: %d", len(rs))
		} else {
			for _, ch := range rs {
				if !rAlpha.Contains(ch) {
					t.Fatalf("MutateTape Runes illegal rune %U", ch)
				}
			}
		}
	}
	if !sawBoolFlip || !sawF32Change || !sawF32Local || !sawF64Change || !sawF64Local {
		t.Fatalf("MutateTape missed primitive coverage: bool=%v f32=(%v,%v) f64=(%v,%v)",
			sawBoolFlip, sawF32Change, sawF32Local, sawF64Change, sawF64Local)
	}

	// Bare-Meta (Meta == nil) EvFloat32(4.0) and EvFloat64(4.0) MutateTape fallback-domain contracts:
	// canonical bit encoding, local ULP perturbation around the 4.0 seed rank (never collapsing curR
	// to rank 0 = -Inf), and global-jump perturbations across the full rank space (including ranks
	// strictly above spaceMax(32) for bare EvFloat64).
	allFloatFlags := ir.FloatSubnormal | ir.FloatInf | ir.FloatNaN
	spaceMax32All, _ := ir.FloatMaxRank(32, allFloatFlags)
	spaceMax64All, _ := ir.FloatMaxRank(64, allFloatFlags)
	seedBare32, _ := ir.Float32ToRank(4.0, allFloatFlags)
	seedBare64, _ := ir.Float64ToRank(4.0, allFloatFlags)
	bareFloatRng := rand.New(rand.NewPCG(4242, 8484))

	bareF32Tape := Tape{Events: []ir.Event{ir.Float32Event(4.0)}}
	var sawBare32Local, sawBare32GlobalLow, sawBare32GlobalHigh bool
	for range 128 {
		bm := MutateTape(bareFloatRng, bareF32Tape)
		u := bm.Events[0].UintVal
		if u > math.MaxUint32 || !ir.IsCanonicalFloat32Bits(uint32(u)) {
			t.Fatalf("MutateTape bare Float32 non-canonical bits: 0x%x", u)
		}
		r, ok := ir.FloatBitsToRank(32, u, allFloatFlags)
		if !ok || r > spaceMax32All {
			t.Fatalf("MutateTape bare Float32 rank (%d,%v) escaped [0,%d]", r, ok, spaceMax32All)
		}
		if r != seedBare32 && absDiffU64(r, seedBare32) <= 64 {
			sawBare32Local = true
		}
		if r+64 < seedBare32 {
			sawBare32GlobalLow = true
		}
		if r > seedBare32+64 {
			sawBare32GlobalHigh = true
		}
	}
	if !sawBare32Local || !sawBare32GlobalLow || !sawBare32GlobalHigh {
		t.Fatalf("MutateTape bare Float32 missed perturbation classes: local=%v globalLow=%v globalHigh=%v",
			sawBare32Local, sawBare32GlobalLow, sawBare32GlobalHigh)
	}

	bareF64Tape := Tape{Events: []ir.Event{ir.Float64Event(4.0)}}
	var sawBare64Local, sawBare64GlobalLowAbove32, sawBare64GlobalHighAbove32 bool
	for range 128 {
		bm := MutateTape(bareFloatRng, bareF64Tape)
		u := bm.Events[0].UintVal
		if !ir.IsCanonicalFloat64Bits(u) {
			t.Fatalf("MutateTape bare Float64 non-canonical bits: 0x%x", u)
		}
		r, ok := ir.FloatBitsToRank(64, u, allFloatFlags)
		if !ok || r > spaceMax64All {
			t.Fatalf("MutateTape bare Float64 rank (%d,%v) escaped [0,%d]", r, ok, spaceMax64All)
		}
		if r != seedBare64 && absDiffU64(r, seedBare64) <= 64 {
			sawBare64Local = true
		}
		if r > spaceMax32All && r+64 < seedBare64 {
			sawBare64GlobalLowAbove32 = true
		}
		if r > spaceMax32All && r > seedBare64+64 {
			sawBare64GlobalHighAbove32 = true
		}
	}
	if !sawBare64Local || !sawBare64GlobalLowAbove32 || !sawBare64GlobalHighAbove32 {
		t.Fatalf("MutateTape bare Float64 missed perturbation classes: local=%v globalLowAbove32=%v globalHighAbove32=%v",
			sawBare64Local, sawBare64GlobalLowAbove32, sawBare64GlobalHighAbove32)
	}

	// Out-of-flag (disallowed NaN clamping to +0.0) and out-of-range float seed clamping across EvFloat32 and EvFloat64.
	clampLo32, clampHi32, _ := ir.Float32RangeBounds(-100.0, 100.0, 0)
	posZero32, _ := ir.FloatPosZeroRank(32, 0)
	clampLo64, clampHi64, _ := ir.Float64RangeBounds(-100.0, 100.0, 0)
	posZero64, _ := ir.FloatPosZeroRank(64, 0)
	for _, cc := range []struct {
		name      string
		bits      uint8
		seedEv    ir.Event
		loR, hiR  uint64
		clampBase uint64
	}{
		{"Float32/NaN", 32, ir.Float32Event(float32(math.NaN())), clampLo32, clampHi32, posZero32},
		{"Float32/OutOfRangeHi", 32, ir.Float32Event(1000.0), loR32, hiR32, hiR32},
		{"Float64/NaN", 64, ir.Float64Event(math.NaN()), clampLo64, clampHi64, posZero64},
		{"Float64/OutOfRangeHi", 64, ir.Float64Event(1000.0), loR64, hiR64, hiR64},
	} {
		clampRng := rand.New(rand.NewPCG(9191, 3737))
		clampTape := Tape{
			Events: []ir.Event{cc.seedEv},
			Meta:   []EventMeta{FloatMeta(0, cc.loR, cc.hiR)},
		}
		sawLocalClamp := false
		for range 32 {
			cm := MutateTape(clampRng, clampTape)
			u := cm.Events[0].UintVal
			if cc.bits == 32 {
				if u > math.MaxUint32 || !ir.IsCanonicalFloat32Bits(uint32(u)) {
					t.Fatalf("MutateTape %s non-canonical float32 bits: 0x%x", cc.name, u)
				}
			} else if !ir.IsCanonicalFloat64Bits(u) {
				t.Fatalf("MutateTape %s non-canonical float64 bits: 0x%x", cc.name, u)
			}
			r, ok := ir.FloatBitsToRank(cc.bits, u, 0)
			if !ok || r < cc.loR || r > cc.hiR {
				t.Fatalf("MutateTape %s rank (%d,%v) escaped [%d,%d]", cc.name, r, ok, cc.loR, cc.hiR)
			}
			if absDiffU64(r, cc.clampBase) <= 64 {
				sawLocalClamp = true
			}
		}
		if !sawLocalClamp {
			t.Fatalf("MutateTape %s did not perturb around clamped seed rank %d", cc.name, cc.clampBase)
		}
	}

	// EvBytes and multi-byte EvRunes move-class reachability (insert, delete, in-place replace),
	// non-empty [minL, maxL] boundary enforcement (at minL, at maxL, tight interior, fixed minL == maxL),
	// and caller-slice non-aliasing across both single-step helpers and MutateTape.
	seqRng := rand.New(rand.NewPCG(2468, 9753))
	aliasBacking := []byte{'a', 'b', 'c', 'X', 'Y', 'Z'}
	aliasSeed := aliasBacking[:3]
	for range 80 {
		got := mutateByteSlice(seqRng, aliasSeed, 1, 6, bAlpha)
		if string(aliasBacking) != "abcXYZ" {
			t.Fatalf("mutateByteSlice mutated caller slice or spare capacity: %q", aliasBacking)
		}
		got[0] ^= 0xff
		if string(aliasBacking) != "abcXYZ" {
			t.Fatalf("mutateByteSlice returned slice aliasing caller buffer: %q", aliasBacking)
		}
	}
	type seqMutFamily struct {
		name      string
		syms      [6]rune
		toSyms    func(string) ([]rune, bool)
		mkTape    func(string, int, int) Tape
		readTape  func(Tape) string
		mutateOne func(*rand.Rand, string, int, int) string
	}
	for _, fam := range [2]seqMutFamily{
		{
			name: "Bytes",
			syms: [6]rune{'a', 'b', 'c', 'd', 'e', 'f'},
			toSyms: func(s string) ([]rune, bool) {
				out := make([]rune, len(s))
				for i := 0; i < len(s); i++ {
					if !bAlpha.Contains(s[i]) {
						return nil, false
					}
					out[i] = rune(s[i])
				}
				return out, true
			},
			mkTape: func(s string, mn, mx int) Tape {
				return Tape{
					Events: []ir.Event{ir.BytesEvent([]byte(s))},
					Meta:   []EventMeta{BytesMeta(mn, mx, &bAlpha)},
				}
			},
			readTape: func(tp Tape) string { return string(tp.Events[0].BytesVal) },
			mutateOne: func(r *rand.Rand, s string, mn, mx int) string {
				return string(mutateByteSlice(r, []byte(s), mn, mx, bAlpha))
			},
		},
		{
			name: "MultiByteRunes",
			syms: [6]rune{'α', '€', '𝄞', 'β', '∂', '🚀'},
			toSyms: func(s string) ([]rune, bool) {
				if !utf8.ValidString(s) {
					return nil, false
				}
				rs := []rune(s)
				for _, ch := range rs {
					if !rAlpha.Contains(ch) {
						return nil, false
					}
				}
				return rs, true
			},
			mkTape: func(s string, mn, mx int) Tape {
				return Tape{
					Events: []ir.Event{ir.RunesEvent(s)},
					Meta:   []EventMeta{RunesMeta(mn, mx, &rAlpha)},
				}
			},
			readTape: func(tp Tape) string { return tp.Events[0].StrVal },
			mutateOne: func(r *rand.Rand, s string, mn, mx int) string {
				return mutateRuneString(r, s, mn, mx, rAlpha)
			},
		},
	} {
		for _, rc := range []struct {
			name    string
			minL    int
			maxL    int
			seedLen int
			wantDel bool
			wantIns bool
		}{
			{name: "interior_1_6", minL: 1, maxL: 6, seedLen: 3, wantDel: true, wantIns: true},
			{name: "tight_interior_2_4", minL: 2, maxL: 4, seedLen: 3, wantDel: true, wantIns: true},
			{name: "at_min_2_4", minL: 2, maxL: 4, seedLen: 2, wantDel: false, wantIns: true},
			{name: "at_max_2_4", minL: 2, maxL: 4, seedLen: 4, wantDel: true, wantIns: false},
			{name: "fixed_3_3", minL: 3, maxL: 3, seedLen: 3, wantDel: false, wantIns: false},
		} {
			seedSyms := fam.syms[:rc.seedLen]
			seedStr := string(seedSyms)
			minStep, maxStep := rc.seedLen, rc.seedLen
			if rc.wantDel {
				minStep--
			}
			if rc.wantIns {
				maxStep++
			}
			var sawOneDel, sawOneIns, sawOneRepl bool
			delSlots := make([]bool, rc.seedLen)
			insSlots := make([]bool, rc.seedLen+1)
			replSlots := make([]bool, rc.seedLen)
			for range 300 {
				gotStr := fam.mutateOne(seqRng, seedStr, rc.minL, rc.maxL)
				gotSyms, ok := fam.toSyms(gotStr)
				if !ok || len(gotSyms) < minStep || len(gotSyms) > maxStep {
					t.Fatalf("%s/%s mutateOne(%q) = %q (ok=%v len=%d, want [%d,%d])",
						fam.name, rc.name, seedStr, gotStr, ok, len(gotSyms), minStep, maxStep)
				}
				switch len(gotSyms) {
				case rc.seedLen - 1:
					sawOneDel = true
					matched := -1
					for p := 0; p < rc.seedLen; p++ {
						if slices.Equal(gotSyms[:p], seedSyms[:p]) && slices.Equal(gotSyms[p:], seedSyms[p+1:]) {
							matched = p
							break
						}
					}
					if matched < 0 {
						t.Fatalf("%s/%s deletion corrupted survivor order: seed=%q got=%q", fam.name, rc.name, seedStr, gotStr)
					}
					delSlots[matched] = true
				case rc.seedLen + 1:
					sawOneIns = true
					matched := -1
					for p := 0; p <= rc.seedLen; p++ {
						if slices.Equal(gotSyms[:p], seedSyms[:p]) && slices.Equal(gotSyms[p+1:], seedSyms[p:]) {
							matched = p
							break
						}
					}
					if matched < 0 {
						t.Fatalf("%s/%s insertion corrupted existing order: seed=%q got=%q", fam.name, rc.name, seedStr, gotStr)
					}
					if !slices.Contains(seedSyms, gotSyms[matched]) {
						insSlots[matched] = true
					}
				case rc.seedLen:
					if gotStr == seedStr {
						continue
					}
					sawOneRepl = true
					diffCnt, diffPos := 0, -1
					for p := 0; p < rc.seedLen; p++ {
						if gotSyms[p] != seedSyms[p] {
							diffCnt++
							diffPos = p
						}
					}
					if diffCnt != 1 {
						t.Fatalf("%s/%s single-step replacement changed %d slots: seed=%q got=%q",
							fam.name, rc.name, diffCnt, seedStr, gotStr)
					}
					replSlots[diffPos] = true
				}
			}
			if sawOneDel != rc.wantDel || sawOneIns != rc.wantIns || !sawOneRepl {
				t.Fatalf("%s/%s mutateOne move classes (del=%v ins=%v repl=%v), want (%v,%v,true)",
					fam.name, rc.name, sawOneDel, sawOneIns, sawOneRepl, rc.wantDel, rc.wantIns)
			}
			if slices.Contains(replSlots, false) {
				t.Fatalf("%s/%s mutateOne missed replacement slot: %v", fam.name, rc.name, replSlots)
			}
			if rc.wantDel && slices.Contains(delSlots, false) {
				t.Fatalf("%s/%s mutateOne missed deletion slot: %v", fam.name, rc.name, delSlots)
			}
			if rc.wantIns && slices.Contains(insSlots, false) {
				t.Fatalf("%s/%s mutateOne missed insertion slot: %v", fam.name, rc.name, insSlots)
			}

			seedTape := fam.mkTape(seedStr, rc.minL, rc.maxL)
			var sawTapeDel, sawTapeIns, sawTapeRepl bool
			for range 200 {
				m := MutateTape(seqRng, seedTape)
				gotStr := fam.readTape(m)
				gotSyms, ok := fam.toSyms(gotStr)
				if !ok || len(gotSyms) < rc.minL || len(gotSyms) > rc.maxL {
					t.Fatalf("%s/%s MutateTape(%q) = %q (ok=%v len=%d, want [%d,%d])",
						fam.name, rc.name, seedStr, gotStr, ok, len(gotSyms), rc.minL, rc.maxL)
				}
				switch {
				case len(gotSyms) == rc.seedLen-1:
					sawTapeDel = true
				case len(gotSyms) == rc.seedLen+1:
					sawTapeIns = true
				case len(gotSyms) == rc.seedLen && gotStr != seedStr:
					sawTapeRepl = true
				}
			}
			if sawTapeDel != rc.wantDel || sawTapeIns != rc.wantIns || !sawTapeRepl {
				t.Fatalf("%s/%s MutateTape move classes (del=%v ins=%v repl=%v), want (%v,%v,true)",
					fam.name, rc.name, sawTapeDel, sawTapeIns, sawTapeRepl, rc.wantDel, rc.wantIns)
			}
		}
		bareSeed := fam.mkTape(string(fam.syms[:3]), 1, 6).Events[0]
		bareTape := Tape{Events: []ir.Event{bareSeed}}
		for range 60 {
			got := fam.readTape(MutateTape(seqRng, bareTape))
			if fam.name == "MultiByteRunes" && (!utf8.ValidString(got) || utf8.RuneCountInString(got) > 3) {
				t.Fatalf("unowned MultiByteRunes MutateTape exceeded 3-rune fallback ceiling: %q", got)
			}
			if fam.name == "Bytes" && len(got) > 3 {
				t.Fatalf("unowned Bytes MutateTape exceeded 3-byte fallback ceiling: %d", len(got))
			}
		}
	}

	// SpanCollection structural mutations (swap, delete, duplicate) plus edge cases (empty, 1-elem, fixed-len).
	colTape := buildSliceTape(1, 6, []int64{10, 20, 30}, 0, 100)
	var sawColLen [7]bool
	for range 200 {
		m := MutateTape(rng, colTape)
		nodes, bal := ir.BuildSpanTree(m.Events)
		if !bal {
			t.Fatalf("MutateTape unbalanced SpanCollection")
		}
		l := int(m.Events[1].IntVal)
		if l < 1 || l > 6 || len(nodes[1].Children) != l {
			t.Fatalf("MutateTape SpanCollection len=%d children=%d out of sync", l, len(nodes[1].Children))
		}
		sawColLen[l] = true
	}
	if !sawColLen[2] || !sawColLen[4] {
		t.Fatalf("MutateTape SpanCollection did not exercise delete & duplicate: %v", sawColLen)
	}
	// Mismatched (UintMeta) or inverted (IntMeta(5, 2, 2)) length metadata on a 2-element
	// SpanCollection must conservatively retain fixed length (2, 2) (only swapping, never deleting/duplicating).
	for _, badLenMeta := range []EventMeta{UintMeta(0, 6, 0), IntMeta(5, 2, 2)} {
		badCol := buildSliceTape(1, 6, []int64{10, 20}, 0, 100)
		badCol.Meta[1] = badLenMeta
		for range 80 {
			m, ok := mutateCollectionSpan(rng, badCol, func() []ir.SpanNode { n, _ := ir.BuildSpanTree(badCol.Events); return n }(), ir.SpanNode{
				Kind: ir.SpanCollection, Start: 0, End: len(badCol.Events), Children: []int{2, 3},
			})
			if !ok {
				continue
			}
			nodes, bal := ir.BuildSpanTree(m.Events)
			if !bal || m.Events[1].IntVal != 2 || len(nodes[1].Children) != 2 {
				t.Fatalf("mutateCollectionSpan with invalid meta %+v mutated collection length: %+v", badLenMeta, m.Events)
			}
		}
	}
	// Edge SpanCollection mutations: empty, 0-element, 1-element at min==max, at max, and aborted prefix Open tail!
	for range 30 {
		for _, edgeCol := range []Tape{
			{Events: []ir.Event{ir.PushSpanEvent(ir.SpanCollection, ""), ir.PopSpanEvent()}},
			{Events: []ir.Event{ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(0), ir.PopSpanEvent()}, Meta: []EventMeta{{}, IntMeta(0, 0, 0), {}}},
			buildSliceTape(1, 1, []int64{5}, 0, 10),
			buildSliceTape(1, 2, []int64{5, 6}, 0, 10),
		} {
			if m := MutateTape(rng, edgeCol); func() bool { _, bal := ir.BuildSpanTree(m.Events); return !bal }() {
				t.Fatalf("edge SpanCollection mutation produced unbalanced span tree: %+v", m.Events)
			}
		}
	}
	openColMut := buildOpenSliceTape(ir.SpanElement, 1, 6, 3, []int64{10, 20, 30}, 0, 100, true)
	for range 200 {
		m := MutateTape(rng, openColMut)
		nodes, bal := ir.BuildSpanTree(m.Events)
		if !bal {
			t.Fatalf("MutateTape produced unbalanced tree on open SpanCollection: %+v", m.Events)
		}
		col := nodes[1]
		if len(col.Children) != int(m.Events[1].IntVal) {
			t.Fatalf("MutateTape open SpanCollection len=%d children=%d mismatch", m.Events[1].IntVal, len(col.Children))
		}
		for i := 0; i < len(col.Children)-1; i++ {
			if nodes[col.Children[i]].Open {
				t.Fatalf("MutateTape moved Open element into non-trailing index %d: %+v", i, m.Events)
			}
		}
	}

	// SpanSubslice structural mutations (drop, add, perturb) plus fixed-k perturbation probe.
	subMeta := SubsliceMeta(8, 1, 5)
	subEvs, subMetas := EncodeSubsliceSpan("", subMeta, []int{1, 3, 6}, true)
	subTape := Tape{Events: subEvs, Meta: subMetas}
	var sawSubLen [6]bool
	for range 200 {
		m := MutateTape(rng, subTape)
		nodes, bal := ir.BuildSpanTree(m.Events)
		if !bal {
			t.Fatalf("MutateTape unbalanced SpanSubslice")
		}
		idxs, ok := DecodeSubsliceIndices(m.Events, nodes[1], subMeta)
		if !ok || len(idxs) < 1 || len(idxs) > 5 {
			t.Fatalf("MutateTape invalid SpanSubslice: (%v,%v)", idxs, ok)
		}
		sawSubLen[len(idxs)] = true
	}
	if !sawSubLen[2] || !sawSubLen[4] {
		t.Fatalf("MutateTape SpanSubslice did not exercise drop & add: %v", sawSubLen)
	}
	// Fixed-k SpanSubslice (MinLen == MaxLen == 2, SubN == 5) across interior [1, 3],
	// left-packed [0, 1] (idxs[j]-j == 0 so r >= idxs[j]-j always triggers), and right-packed [3, 4]:
	// every ok==true perturbation MUST strictly differ from base, stay strictly increasing in [0, 5),
	// and cover all 6 distinct 1-index replacements onto unselected indices.
	subFix2Meta := SubsliceMeta(5, 2, 2)
	for _, tc := range []struct {
		base [2]int
		want [6][2]int
	}{
		{
			base: [2]int{1, 3},
			want: [6][2]int{{0, 3}, {2, 3}, {3, 4}, {0, 1}, {1, 2}, {1, 4}},
		},
		{
			base: [2]int{0, 1},
			want: [6][2]int{{1, 2}, {1, 3}, {1, 4}, {0, 2}, {0, 3}, {0, 4}},
		},
		{
			base: [2]int{3, 4},
			want: [6][2]int{{0, 4}, {1, 4}, {2, 4}, {0, 3}, {1, 3}, {2, 3}},
		},
	} {
		sEv, sMe := EncodeSubsliceSpan("", subFix2Meta, tc.base[:], true)
		sTape := Tape{Events: sEv, Meta: sMe}
		seenRepl := make(map[[2]int]bool, 6)
		for range 300 {
			m, ok := mutateSubsliceSpan(rng, sTape, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: len(sEv)})
			if !ok {
				continue
			}
			nodes, bal := ir.BuildSpanTree(m.Events)
			if !bal {
				t.Fatalf("fixed-k mutateSubsliceSpan(%v) produced unbalanced tree", tc.base)
			}
			idxs, ok := DecodeSubsliceIndices(m.Events, nodes[1], subFix2Meta)
			if !ok || len(idxs) != 2 || idxs[0] < 0 || idxs[0] >= idxs[1] || idxs[1] >= 5 {
				t.Fatalf("fixed-k mutateSubsliceSpan(%v) invalid idxs (%v,%v)", tc.base, idxs, ok)
			}
			pair := [2]int{idxs[0], idxs[1]}
			if pair == tc.base {
				t.Fatalf("fixed-k mutateSubsliceSpan(%v) returned ok=true with unchanged indices", tc.base)
			}
			seenRepl[pair] = true
		}
		if len(seenRepl) != 6 {
			t.Fatalf("fixed-k mutateSubsliceSpan(%v) hit %d/6 replacements: %v", tc.base, len(seenRepl), seenRepl)
		}
		for _, w := range tc.want {
			if !seenRepl[w] {
				t.Fatalf("fixed-k mutateSubsliceSpan(%v) missed replacement %v (got %v)", tc.base, w, seenRepl)
			}
		}
	}
	// Full k == SubN ([0, 1] on SubN=2, MinLen=MaxLen=2) must return ok == false cleanly.
	full2Meta := SubsliceMeta(2, 2, 2)
	f2e, f2m := EncodeSubsliceSpan("", full2Meta, []int{0, 1}, true)
	for range 20 {
		if _, ok := mutateSubsliceSpan(rng, Tape{Events: f2e, Meta: f2m}, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: len(f2e)}); ok {
			t.Fatalf("full k==SubN fixed SpanSubslice unexpectedly reported ok=true")
		}
	}
	// Uniform O(k) unselected-index addition in mutateSubsliceSpan (case 1): verify every unselected
	// index in {0, 2, 4, 5} is reachable and always inserted in strictly sorted order without duplicates.
	subAddMeta := SubsliceMeta(6, 2, 3)
	sAe, sAm := EncodeSubsliceSpan("", subAddMeta, []int{1, 3}, true)
	subAddTape := Tape{Events: sAe, Meta: sAm}
	var sawAdded [6]bool
	for range 200 {
		m, ok := mutateSubsliceSpan(rng, subAddTape, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: len(sAe)})
		if !ok {
			continue
		}
		nodes, bal := ir.BuildSpanTree(m.Events)
		if !bal {
			t.Fatalf("mutateSubsliceSpan add produced unbalanced tree")
		}
		idxs, ok := DecodeSubsliceIndices(m.Events, nodes[1], subAddMeta)
		if !ok {
			t.Fatalf("mutateSubsliceSpan add invalid decode")
		}
		if len(idxs) == 3 {
			if idxs[0] < 0 || idxs[0] >= idxs[1] || idxs[1] >= idxs[2] || idxs[2] >= 6 || !slices.Contains(idxs, 1) || !slices.Contains(idxs, 3) {
				t.Fatalf("mutateSubsliceSpan add corrupted existing indices [1,3]: got %v", idxs)
			}
			for _, v := range idxs {
				if v != 1 && v != 3 {
					sawAdded[v] = true
				}
			}
		}
	}
	if !sawAdded[0] || !sawAdded[2] || !sawAdded[4] || !sawAdded[5] {
		t.Fatalf("mutateSubsliceSpan add did not cover all unselected indices {0,2,4,5}: %v", sawAdded)
	}
	sub0Meta := SubsliceMeta(4, 0, 2)
	s0e, s0m := EncodeSubsliceSpan("", sub0Meta, nil, true)
	subFullMeta := SubsliceMeta(2, 2, 2)
	sFe, sFm := EncodeSubsliceSpan("", subFullMeta, []int{0, 1}, true)
	subGapMeta := SubsliceMeta(3, 1, 1)
	sGe, sGm := EncodeSubsliceSpan("", subGapMeta, []int{1}, true)
	for range 40 {
		for _, edgeSub := range []Tape{
			{Events: s0e, Meta: s0m},
			{Events: sFe, Meta: sFm},
			{Events: sGe, Meta: sGm},
			{Events: []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()}},
		} {
			if m := MutateTape(rng, edgeSub); func() bool { _, bal := ir.BuildSpanTree(m.Events); return !bal }() {
				t.Fatalf("edge SpanSubslice mutation produced unbalanced span tree: %+v", m.Events)
			}
		}
	}
	// Metadata-owned SpanSubslice skip-coins are never flipped raw by mutatePrimitiveEvent
	// (preserving canonical Knuth-S framing on closed spans and leaving open owned tails untouched,
	// while still perturbing leading and trailing sibling primitives and bare unowned SpanSubslice Booleans).
	openOwnedSubMut := Tape{
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(2), ir.BoolEvent(false)},
		Meta:   []EventMeta{SubsliceMeta(5, 1, 3), IntMeta(1, 3, 1), {}},
	}
	for range 20 {
		if m := mutatePrimitiveEvent(rng, openOwnedSubMut.Clone()); !ir.EqualEvents(m.Events, openOwnedSubMut.Events) {
			t.Fatalf("mutatePrimitiveEvent corrupted open metadata-owned SpanSubslice: %+v", m.Events)
		}
	}
	openOwnedSubWithPrefix := Tape{
		Events: []ir.Event{ir.IntEvent(5), ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(2), ir.BoolEvent(false)},
		Meta:   []EventMeta{IntMeta(0, 10, 0), SubsliceMeta(5, 1, 3), IntMeta(1, 3, 1), {}},
	}
	sawPrefixMut := false
	for range 40 {
		m := mutatePrimitiveEvent(rng, openOwnedSubWithPrefix.Clone())
		if !ir.EqualEvents(m.Events[1:], openOwnedSubWithPrefix.Events[1:]) {
			t.Fatalf("mutatePrimitiveEvent corrupted open metadata-owned SpanSubslice tail: %+v", m.Events)
		}
		if m.Events[0].IntVal != 5 {
			sawPrefixMut = true
		}
	}
	if !sawPrefixMut {
		t.Fatalf("mutatePrimitiveEvent failed to mutate leading sibling Int before open SpanSubslice")
	}
	closedOwnedSubWithTail := Tape{
		Events: append(slices.Clone(subEvs), ir.IntEvent(5)),
		Meta:   append(slices.Clone(subMetas), IntMeta(0, 10, 0)),
	}
	sawTailMutAfterSub := false
	for range 40 {
		m := mutatePrimitiveEvent(rng, closedOwnedSubWithTail.Clone())
		nodes, _ := ir.BuildSpanTree(m.Events)
		if gotSub, okSub := DecodeSubsliceIndices(m.Events, nodes[1], subMeta); !okSub || !slices.Equal(gotSub, []int{1, 3, 6}) {
			t.Fatalf("mutatePrimitiveEvent mutated closed metadata-owned SpanSubslice: (%v, %v)", gotSub, okSub)
		}
		if m.Events[len(m.Events)-1].IntVal != 5 {
			sawTailMutAfterSub = true
		}
	}
	if !sawTailMutAfterSub {
		t.Fatalf("mutatePrimitiveEvent failed to mutate trailing sibling Int after closed SpanSubslice")
	}
	bareSubMut := Tape{
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(1), ir.BoolEvent(false), ir.PopSpanEvent()},
	}
	if m := mutatePrimitiveEvent(rng, bareSubMut.Clone()); m.Events[1].IntVal != 1 || !m.Events[2].BoolVal {
		t.Fatalf("mutatePrimitiveEvent on bare SpanSubslice = %+v, want header=1 and flipped Bool=true", m.Events)
	}
	barePSMut := Tape{
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(2), ir.BoolEvent(false), ir.PopSpanEvent()},
	}
	if m := mutatePrimitiveEvent(rng, barePSMut.Clone()); m.Events[1].IntVal != 2 || !m.Events[2].BoolVal {
		t.Fatalf("mutatePrimitiveEvent on bare SpanPermSlice = %+v, want header=2 and flipped Bool=true", m.Events)
	}
	// Paired positive/negative white-box checks on isBareSelectionHeaderInt across bare vs metadata-owned selection headers.
	for _, tc := range []struct {
		name string
		tape Tape
		idx  int
		want bool
	}{
		{"neg_idx", bareSubMut, -1, false},
		{"zero_idx", bareSubMut, 0, false},
		{"non_int", Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.BoolEvent(false)}}, 1, false},
		{"non_push_prev", Tape{Events: []ir.Event{ir.BoolEvent(false), ir.IntEvent(1)}}, 1, false},
		{"bare_subslice", bareSubMut, 1, true},
		{"owned_subslice", Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(1)}, Meta: []EventMeta{SubsliceMeta(3, 1, 2), {}}}, 1, false},
		{"bare_permslice", barePSMut, 1, true},
		{"owned_permslice", Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(1)}, Meta: []EventMeta{PermSliceMeta(3, 1, 1), {}}}, 1, false},
		{"collection_len", Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(1)}}, 1, false},
	} {
		if got := isBareSelectionHeaderInt(tc.tape, tc.idx); got != tc.want {
			t.Fatalf("isBareSelectionHeaderInt(%s) = %v, want %v", tc.name, got, tc.want)
		}
	}

	// SpanRecursive mutations: multi-node crossover/lift MUST NEVER splice an enclosing
	// ancestor into its own descendant (bounded tree size), and single-node has no peers.
	recTape := buildExprTape(2, 42, 0x77, "pkg.Expr")
	recNodes, _ := ir.BuildSpanTree(recTape.Events)
	singleRec := buildExprTape(0, 42, 0x77, "pkg.Expr")
	singleNodes, _ := ir.BuildSpanTree(singleRec.Events)
	if _, ok := mutateRecursiveSpan(rng, singleRec, singleNodes, singleNodes[1]); ok {
		t.Fatalf("mutateRecursiveSpan succeeded on single-node recursive tree")
	}
	for _, nd := range recNodes[1:] {
		if nd.Kind != ir.SpanRecursive {
			continue
		}
		// Compute max peer size excluding enclosing ancestors of nd.
		maxPeerLen := 0
		for _, peer := range recNodes[1:] {
			if peer.Kind != ir.SpanRecursive || peer.Start == nd.Start {
				continue
			}
			if peer.Start < nd.Start && peer.End >= nd.End {
				continue
			}
			maxPeerLen = max(maxPeerLen, peer.End-peer.Start)
		}
		maxAllowedTotal := len(recTape.Events) - (nd.End - nd.Start) + maxPeerLen
		for range 50 {
			m, ok := mutateRecursiveSpan(rng, recTape, recNodes, nd)
			if !ok {
				t.Fatalf("mutateRecursiveSpan failed on multi-node tree node %+v", nd)
			}
			if _, bal := ir.BuildSpanTree(m.Events); !bal {
				t.Fatalf("mutateRecursiveSpan produced unbalanced tree")
			}
			if len(m.Events) > maxAllowedTotal {
				t.Fatalf("mutateRecursiveSpan spliced enclosing ancestor into descendant: len=%d > maxAllowed=%d",
					len(m.Events), maxAllowedTotal)
			}
		}
	}
	for range 100 {
		if _, bal := ir.BuildSpanTree(MutateTape(rng, recTape).Events); !bal {
			t.Fatalf("MutateTape unbalanced SpanRecursive")
		}
		if _, bal := ir.BuildSpanTree(MutateTape(rng, singleRec).Events); !bal {
			t.Fatalf("MutateTape unbalanced single SpanRecursive")
		}
	}

	// Open prefix SpanRecursive trace: cand.End == target.End == len(Events), so
	// mutating the inner open descendant MUST NOT splice its enclosing open ancestor into itself.
	openRec := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanRecursive, "pkg.Expr"),
			ir.IntEvent(1),
			ir.PushSpanEvent(ir.SpanRecursive, "pkg.Expr"),
			ir.IntEvent(2),
		},
	}
	openRecNodes, _ := ir.BuildSpanTree(openRec.Events)
	if _, ok := mutateRecursiveSpan(rng, openRec, openRecNodes, openRecNodes[2]); ok {
		t.Fatalf("mutateRecursiveSpan spliced open enclosing ancestor into open descendant")
	}
	mLiftOpen, okLift := mutateRecursiveSpan(rng, openRec, openRecNodes, openRecNodes[1])
	if !okLift || len(mLiftOpen.Events) != 2 {
		t.Fatalf("mutateRecursiveSpan lifting open descendant into open ancestor = (%v, len=%d), want (true, 2)", okLift, len(mLiftOpen.Events))
	}

	// Edge perturbations: singleton bounds, signed negative and zero-crossing bounds, full 64-bit uint64 span,
	// empty bytes/runes, span-only & unbalanced tapes.
	if got := perturbInt64(rng, 5, 5, 5); got != 5 {
		t.Fatalf("perturbInt64 singleton = %d", got)
	}
	var sawPosInt, sawNegInt int
	var nearZeroInt int
	for range 60 {
		g := perturbInt64(rng, 0, -1000, 1000)
		if g < -1000 || g > 1000 {
			t.Fatalf("perturbInt64(0, [-1000, 1000]) = %d out of range", g)
		}
		if g > 0 {
			sawPosInt++
		} else if g < 0 {
			sawNegInt++
		}
		if g >= -64 && g <= 64 {
			nearZeroInt++
		}
		gn := perturbInt64(rng, -50, -100, -10)
		if gn < -100 || gn > -10 {
			t.Fatalf("perturbInt64(-50, [-100, -10]) = %d out of range", gn)
		}
	}
	if sawPosInt == 0 || sawNegInt == 0 || nearZeroInt < 25 {
		t.Fatalf("perturbInt64(0, [-1000, 1000]) distribution broken: pos=%d neg=%d nearZero=%d",
			sawPosInt, sawNegInt, nearZeroInt)
	}
	if got := perturbUint64(rng, 5, 5, 5); got != 5 {
		t.Fatalf("perturbUint64 singleton = %d", got)
	}
	var sawFullLoMove, sawFullHiMove bool
	for range 50 {
		if g := perturbUint64(rng, 0, 0, math.MaxUint64); g != 0 {
			sawFullLoMove = true
		}
		if g := perturbUint64(rng, math.MaxUint64, 0, math.MaxUint64); g != math.MaxUint64 {
			sawFullHiMove = true
		}
		for _, tc := range [][3]uint64{{0, 10, 20}, {99, 10, 20}, {11, 10, 20}} {
			g := perturbUint64(rng, tc[0], tc[1], tc[2])
			if g < tc[1] || g > tc[2] {
				t.Fatalf("perturbUint64(%d, [%d,%d]) = %d out of range", tc[0], tc[1], tc[2], g)
			}
		}
	}
	if !sawFullLoMove || !sawFullHiMove {
		t.Fatalf("perturbUint64 full-range endpoints never moved: lo=%v hi=%v", sawFullLoMove, sawFullHiMove)
	}
	// Empty slice/string with maxL > 0 MUST grow on every call (both case 0 insert and default fallback append).
	for range 30 {
		if b := mutateByteSlice(rng, nil, 0, 4, ir.ByteAlphabet{}); len(b) != 1 {
			t.Fatalf("mutateByteSlice(nil, 0, 4) len = %d, want 1", len(b))
		}
		if s := mutateRuneString(rng, "", 0, 4, ir.RuneAlphabet{}); !utf8.ValidString(s) || utf8.RuneCountInString(s) != 1 {
			t.Fatalf("mutateRuneString(\"\", 0, 4) = %q, want 1 valid rune", s)
		}
	}
	if b := mutateByteSlice(rng, nil, 0, 0, ir.ByteAlphabet{}); len(b) != 0 {
		t.Fatalf("mutateByteSlice(nil, 0, 0) len = %d, want 0", len(b))
	}
	if s := mutateRuneString(rng, "", 0, 0, ir.RuneAlphabet{}); s != "" {
		t.Fatalf("mutateRuneString(\"\", 0, 0) = %q, want empty", s)
	}
	// Equal-score equal-length tapes in RecordTrial exercise exact tie return 0.
	tsTie := NewTargetScheduler(TargetConfig{ArchiveK: 4})
	tsTie.RecordTrial(rng, 0, 10, Tape{Events: []ir.Event{ir.IntEvent(1)}}, map[string]float64{"t": 5.0})
	tsTie.RecordTrial(rng, 1, 10, Tape{Events: []ir.Event{ir.IntEvent(2)}}, map[string]float64{"t": 5.0})
	if len(tsTie.Elites("t")) != 2 {
		t.Fatalf("equal-score equal-len elites = %d, want 2", len(tsTie.Elites("t")))
	}
	if m := mutatePrimitiveEvent(rng, Tape{Events: []ir.Event{ir.ChoiceEvent(0)}}); m.Events[0].UintVal != 1 {
		t.Fatalf("unbounded Choice(0) mutation = %d, want 1", m.Events[0].UintVal)
	}
	if m := mutatePrimitiveEvent(rng, Tape{Events: []ir.Event{ir.ChoiceEvent(2)}}); m.Events[0].UintVal != 1 {
		t.Fatalf("unbounded Choice(2) mutation = %d, want 1", m.Events[0].UintVal)
	}
	spanOnly := Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "only"), ir.PopSpanEvent()}}
	if _, ok := mutateStructuralSpan(rng, Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "only"), ir.BoolEvent(false), ir.PopSpanEvent()}}); ok {
		t.Fatalf("mutateStructuralSpan returned ok=true on non-structural SpanDraw tape")
	}
	for range 30 {
		if m := MutateTape(rng, spanOnly); !ir.EqualEvents(m.Events, spanOnly.Events) {
			t.Fatalf("span-only tape mutated unexpectedly: %+v", m.Events)
		}
	}
	if m := MutateTape(rng, Tape{Events: []ir.Event{ir.PopSpanEvent(), ir.IntEvent(1)}}); len(m.Events) != 2 {
		t.Fatalf("unbalanced tape mutation altered length: %+v", m.Events)
	}

	// 32-bit Float32 positive-mirror probe (Budget: 2) and fractional mantissa-halving shrink
	// (Budget: 4, well below 30-step rank binary search), defaultIntTarget clamping on
	// positive-only and negative-only intervals, and AcceptAnneal NaN candidate rejection.
	loF32Mirror, hiF32Mirror, okF32Mirror := ir.Float32RangeBounds(-1000, 1000, 0)
	if !okF32Mirror {
		t.Fatal("Float32RangeBounds(-1000, 1000) failed")
	}
	resF32Mirror := checkedShrink(t, Tape{
		Events: []ir.Event{ir.Float32Event(float32(-10.5))},
		Meta:   []EventMeta{FloatMeta(0, loF32Mirror, hiF32Mirror)},
	}, Config{Budget: 2}, func(cand Tape) EvalResult {
		v := math.Float32frombits(uint32(cand.Events[0].UintVal))
		return EvalResult{Accepted: v <= float32(-10.5) || v >= float32(10.5)}
	})
	if got := math.Float32frombits(uint32(resF32Mirror.Best.Events[0].UintVal)); got != float32(10.5) {
		t.Fatalf("Float32 positive-mirror shrink (Budget=2) = %.9g, want exact +10.5", got)
	}
	loF32, hiF32, okF32 := ir.Float32RangeBounds(0, 10, 0)
	if !okF32 {
		t.Fatal("Float32RangeBounds(0, 10) failed")
	}
	resF32 := checkedShrink(t, Tape{
		Events: []ir.Event{ir.Float32Event(float32(1.890625))},
		Meta:   []EventMeta{FloatMeta(0, loF32, hiF32)},
	}, Config{Budget: 4}, func(cand Tape) EvalResult {
		v := math.Float32frombits(uint32(cand.Events[0].UintVal))
		if v > 0 && v < 1.0 {
			t.Fatalf("Float32 mantissa pass corrupted exponent bits: proposed %.9g (0x%08x)", v, uint32(cand.Events[0].UintVal))
		}
		return EvalResult{Accepted: v >= float32(1.5)}
	})
	if got := math.Float32frombits(uint32(resF32.Best.Events[0].UintVal)); got != float32(1.5) {
		t.Fatalf("Float32 mantissa-halving shrink (Budget=4) = %.9g, want exact 1.5", got)
	}
	if got := defaultIntTarget(10, 50); got != 10 {
		t.Fatalf("defaultIntTarget(10, 50) = %d, want 10", got)
	}
	if got := defaultIntTarget(-50, -10); got != -10 {
		t.Fatalf("defaultIntTarget(-50, -10) = %d, want -10", got)
	}
	if AcceptAnneal(rng, math.NaN(), 1.0, 1.0) || AcceptAnneal(rng, math.NaN(), math.NaN(), 1.0) {
		t.Fatal("AcceptAnneal accepted NaN candidate score")
	}

	// SpanPermSlice structural mutations (drop, insert, replace, swap) and primitive mutations.
	psMeta := PermSliceMeta(6, 1, 4)
	psEvs, psMetas := EncodePermSliceSpan("ps", psMeta, []int{4, 1, 3}, true)
	psTape := Tape{Events: psEvs, Meta: psMetas}
	var sawPSLen [5]bool
	sawPSReplace := false
	sawPSSwap := false
	for range 400 {
		m := MutateTape(rng, psTape)
		nodes, bal := ir.BuildSpanTree(m.Events)
		if !bal {
			t.Fatalf("MutateTape unbalanced SpanPermSlice")
		}
		seq, ok := DecodePermSliceIndices(m.Events, nodes[1], psMeta)
		if !ok || !validPermSliceIndices(seq, psMeta) {
			t.Fatalf("MutateTape invalid SpanPermSlice: (%v, %v)", seq, ok)
		}
		sawPSLen[len(seq)] = true
		if len(seq) == 3 && !slices.Equal(seq, []int{4, 1, 3}) {
			sSorted := slices.Clone(seq)
			slices.Sort(sSorted)
			if slices.Equal(sSorted, []int{1, 3, 4}) {
				sawPSSwap = true
			} else {
				sawPSReplace = true
			}
		}
	}
	if !sawPSLen[2] || !sawPSLen[4] || !sawPSReplace || !sawPSSwap {
		t.Fatalf("MutateTape SpanPermSlice missed move classes: len=%v replace=%v swap=%v",
			sawPSLen, sawPSReplace, sawPSSwap)
	}

	// Direct mutatePermSliceSpan boundary controls:
	// (a0) Case 0 drop boundary at k == minL + 1 -> minL (PermSliceMeta(5, 1, 3) on [2, 4])
	//      and k == minL no-drop floor (PermSliceMeta(5, 2, 4) on [2, 4]):
	psDropNextMeta := PermSliceMeta(5, 1, 3)
	psDNEv, psDNMe := EncodePermSliceSpan("ps_drop", psDropNextMeta, []int{2, 4}, true)
	psDNTape := Tape{Events: psDNEv, Meta: psDNMe}
	var sawDropTo1 [5]bool
	for range 200 {
		m, ok := mutatePermSliceSpan(rng, psDNTape, ir.SpanNode{Kind: ir.SpanPermSlice, Tag: "ps_drop", Start: 0, End: len(psDNEv)})
		if !ok {
			t.Fatalf("mutatePermSliceSpan(k=2 in [1,3], permN=5) unexpectedly returned ok=false")
		}
		nodes, bal := ir.BuildSpanTree(m.Events)
		if mn, mx, pN, okM := m.MetaAt(nodes[1].Start).PermSliceBounds(); !bal || nodes[1].Tag != "ps_drop" || !okM || mn != 1 || mx != 3 || pN != 5 {
			t.Fatalf("mutatePermSliceSpan(ps_drop) lost tag or meta: bal=%v node=%+v meta=%+v",
				bal, nodes[1], m.MetaAt(0))
		}
		seq, okDec := DecodePermSliceIndices(m.Events, nodes[1], m.MetaAt(nodes[1].Start))
		if !okDec {
			t.Fatalf("mutatePermSliceSpan(ps_drop) invalid decode: %+v", m.Events)
		}
		if len(seq) == 1 {
			sawDropTo1[seq[0]] = true
		}
	}
	if !sawDropTo1[2] || !sawDropTo1[4] {
		t.Fatalf("mutatePermSliceSpan(k=minL+1) did not drop to both singleton survivors: %v", sawDropTo1)
	}
	psAtMinMeta := PermSliceMeta(5, 2, 4)
	psAMEv, psAMMe := EncodePermSliceSpan("ps_min", psAtMinMeta, []int{2, 4}, true)
	psAMTape := Tape{Events: psAMEv, Meta: psAMMe}
	for range 120 {
		m, ok := mutatePermSliceSpan(rng, psAMTape, ir.SpanNode{Kind: ir.SpanPermSlice, Tag: "ps_min", Start: 0, End: len(psAMEv)})
		if !ok {
			continue
		}
		nodes, bal := ir.BuildSpanTree(m.Events)
		if !bal || nodes[1].Tag != "ps_min" {
			t.Fatalf("mutatePermSliceSpan(k==minL) corrupted span: %+v", m.Events)
		}
		seq, okDec := DecodePermSliceIndices(m.Events, nodes[1], m.MetaAt(nodes[1].Start))
		if !okDec || len(seq) < 2 {
			t.Fatalf("mutatePermSliceSpan(k==minL) dropped below minL=2: (%v, %v)", seq, okDec)
		}
	}

	// (a1) Case 1 insert boundary at k == maxL - 1 -> maxL on unsorted [3, 1] (PermSliceMeta(4, 2, 3),
	//      unused={0, 2}), plus k == maxL < permN ceiling (PermSliceMeta(5, 2, 2) on [1, 3]) and
	//      k == 0 == maxL < permN (PermSliceMeta(4, 0, 0) on []) returning ok == false across all arms:
	psInsMeta := PermSliceMeta(4, 2, 3)
	psInsEv, psInsMe := EncodePermSliceSpan("ps_ins", psInsMeta, []int{3, 1}, true)
	psInsTape := Tape{Events: psInsEv, Meta: psInsMe}
	seenIns3 := make(map[[3]int]bool, 6)
	for range 300 {
		m, ok := mutatePermSliceSpan(rng, psInsTape, ir.SpanNode{Kind: ir.SpanPermSlice, Tag: "ps_ins", Start: 0, End: len(psInsEv)})
		if !ok {
			continue
		}
		nodes, bal := ir.BuildSpanTree(m.Events)
		if !bal || nodes[1].Tag != "ps_ins" {
			t.Fatalf("mutatePermSliceSpan(ps_ins) corrupted span: %+v", m.Events)
		}
		seq, okDec := DecodePermSliceIndices(m.Events, nodes[1], m.MetaAt(nodes[1].Start))
		if !okDec {
			t.Fatalf("mutatePermSliceSpan(ps_ins) invalid decode: %+v", m.Events)
		}
		if len(seq) == 3 {
			seenIns3[[3]int{seq[0], seq[1], seq[2]}] = true
		}
	}
	for _, want3 := range [][3]int{
		{0, 3, 1}, {3, 0, 1}, {3, 1, 0},
		{2, 3, 1}, {3, 2, 1}, {3, 1, 2},
	} {
		if !seenIns3[want3] {
			t.Fatalf("mutatePermSliceSpan(k=maxL-1) missed insertion %v (got %v)", want3, seenIns3)
		}
	}
	psAtMaxLtNMeta := PermSliceMeta(4, 2, 2)
	psMXEv, psMXMe := EncodePermSliceSpan("ps_max", psAtMaxLtNMeta, []int{1, 3}, true)
	psMXTape := Tape{Events: psMXEv, Meta: psMXMe}
	sawSwapK2 := false
	for range 160 {
		m, ok := mutatePermSliceSpan(rng, psMXTape, ir.SpanNode{Kind: ir.SpanPermSlice, Tag: "ps_max", Start: 0, End: len(psMXEv)})
		if !ok {
			continue
		}
		nodes, bal := ir.BuildSpanTree(m.Events)
		if !bal || nodes[1].Tag != "ps_max" {
			t.Fatalf("mutatePermSliceSpan(ps_max) corrupted span: %+v", m.Events)
		}
		seq, okDec := DecodePermSliceIndices(m.Events, nodes[1], m.MetaAt(nodes[1].Start))
		if !okDec || len(seq) != 2 || slices.Equal(seq, []int{1, 3}) {
			t.Fatalf("mutatePermSliceSpan(k==maxL==2) produced (%v, %v)", seq, okDec)
		}
		if slices.Equal(seq, []int{3, 1}) {
			sawSwapK2 = true
		}
	}
	if !sawSwapK2 {
		t.Fatalf("mutatePermSliceSpan(k=2) never swapped [1, 3] -> [3, 1]")
	}
	psEmptyFixedMeta := PermSliceMeta(4, 0, 0)
	psE0Ev, psE0Me := EncodePermSliceSpan("", psEmptyFixedMeta, nil, true)
	for range 40 {
		if _, ok := mutatePermSliceSpan(rng, Tape{Events: psE0Ev, Meta: psE0Me}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: len(psE0Ev)}); ok {
			t.Fatalf("mutatePermSliceSpan(PermSliceMeta(4, 0, 0)) unexpectedly returned ok=true")
		}
	}

	// (a2) Case 2 replace boundary at k == permN - 1 on unsorted [2, 0] (PermSliceMeta(3, 2, 2),
	//      unique unused element 1), plus Case 3 swap-only k == 2 == permN (PermSliceMeta(2, 2, 2)
	//      on [0, 1] -> [1, 0]) and replace-only k == 1 < permN (PermSliceMeta(4, 1, 1) on [2]):
	psRepBoundaryMeta := PermSliceMeta(3, 2, 2)
	psRBEv, psRBMe := EncodePermSliceSpan("ps_rep", psRepBoundaryMeta, []int{2, 0}, true)
	psRBTape := Tape{Events: psRBEv, Meta: psRBMe}
	var sawRep10, sawRep21, sawSwap02 bool
	for range 200 {
		m, ok := mutatePermSliceSpan(rng, psRBTape, ir.SpanNode{Kind: ir.SpanPermSlice, Tag: "ps_rep", Start: 0, End: len(psRBEv)})
		if !ok {
			continue
		}
		nodes, bal := ir.BuildSpanTree(m.Events)
		if !bal || nodes[1].Tag != "ps_rep" {
			t.Fatalf("mutatePermSliceSpan(ps_rep) corrupted span: %+v", m.Events)
		}
		seq, okDec := DecodePermSliceIndices(m.Events, nodes[1], m.MetaAt(nodes[1].Start))
		if !okDec || len(seq) != 2 {
			t.Fatalf("mutatePermSliceSpan(k=permN-1) invalid decode: (%v, %v)", seq, okDec)
		}
		switch [2]int{seq[0], seq[1]} {
		case [2]int{1, 0}:
			sawRep10 = true
		case [2]int{2, 1}:
			sawRep21 = true
		case [2]int{0, 2}:
			sawSwap02 = true
		default:
			t.Fatalf("mutatePermSliceSpan(k=permN-1 on [2,0]) unexpected sequence %v", seq)
		}
	}
	if !sawRep10 || !sawRep21 || !sawSwap02 {
		t.Fatalf("mutatePermSliceSpan(k=permN-1) missed outcome: rep10=%v rep21=%v swap02=%v",
			sawRep10, sawRep21, sawSwap02)
	}
	psSwap2Meta := PermSliceMeta(2, 2, 2)
	psS2Ev, psS2Me := EncodePermSliceSpan("ps_sw2", psSwap2Meta, []int{0, 1}, true)
	psS2Tape := Tape{Events: psS2Ev, Meta: psS2Me}
	sawOnlySwap2 := false
	for range 120 {
		m, ok := mutatePermSliceSpan(rng, psS2Tape, ir.SpanNode{Kind: ir.SpanPermSlice, Tag: "ps_sw2", Start: 0, End: len(psS2Ev)})
		if !ok {
			continue
		}
		nodes, bal := ir.BuildSpanTree(m.Events)
		if !bal || nodes[1].Tag != "ps_sw2" {
			t.Fatalf("mutatePermSliceSpan(ps_sw2) corrupted span: %+v", m.Events)
		}
		seq, okDec := DecodePermSliceIndices(m.Events, nodes[1], m.MetaAt(nodes[1].Start))
		if !okDec || !slices.Equal(seq, []int{1, 0}) {
			t.Fatalf("mutatePermSliceSpan(PermSliceMeta(2,2,2) on [0,1]) = (%v, %v), want ([1 0], true)", seq, okDec)
		}
		sawOnlySwap2 = true
	}
	if !sawOnlySwap2 {
		t.Fatalf("mutatePermSliceSpan(PermSliceMeta(2,2,2)) never swapped [0,1] -> [1,0]")
	}
	psK1Meta := PermSliceMeta(4, 1, 1)
	psK1Ev, psK1Me := EncodePermSliceSpan("ps_k1", psK1Meta, []int{2}, true)
	psK1Tape := Tape{Events: psK1Ev, Meta: psK1Me}
	var sawK1Repl [4]bool
	for range 160 {
		m, ok := mutatePermSliceSpan(rng, psK1Tape, ir.SpanNode{Kind: ir.SpanPermSlice, Tag: "ps_k1", Start: 0, End: len(psK1Ev)})
		if !ok {
			continue
		}
		nodes, bal := ir.BuildSpanTree(m.Events)
		if !bal || nodes[1].Tag != "ps_k1" {
			t.Fatalf("mutatePermSliceSpan(ps_k1) corrupted span: %+v", m.Events)
		}
		seq, okDec := DecodePermSliceIndices(m.Events, nodes[1], m.MetaAt(nodes[1].Start))
		if !okDec || len(seq) != 1 || seq[0] == 2 {
			t.Fatalf("mutatePermSliceSpan(k=1 on [2]) = (%v, %v), want distinct singleton", seq, okDec)
		}
		sawK1Repl[seq[0]] = true
	}
	if !sawK1Repl[0] || !sawK1Repl[1] || !sawK1Repl[3] {
		t.Fatalf("mutatePermSliceSpan(k=1 on [2]) missed replacement in {0,1,3}: %v", sawK1Repl)
	}

	// (a) k == permN (PermSliceMeta(3, 3, 3) on [0, 1, 2]): only swap succeeds, covering all 3
	//     transpositions uniformly (~1/3 each).
	psFull3Meta := PermSliceMeta(3, 3, 3)
	psF3Ev, psF3Me := EncodePermSliceSpan("", psFull3Meta, []int{0, 1, 2}, true)
	psF3Tape := Tape{Events: psF3Ev, Meta: psF3Me}
	seenSwaps := make(map[[3]int]int, 3)
	totalSwaps := 0
	for range 800 {
		m, ok := mutatePermSliceSpan(rng, psF3Tape, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: len(psF3Ev)})
		if !ok {
			continue
		}
		nodes, bal := ir.BuildSpanTree(m.Events)
		if !bal {
			t.Fatalf("mutatePermSliceSpan(k==permN) unbalanced")
		}
		seq, okDec := DecodePermSliceIndices(m.Events, nodes[1], psFull3Meta)
		if !okDec || len(seq) != 3 {
			t.Fatalf("mutatePermSliceSpan(k==permN) invalid decode: (%v, %v)", seq, okDec)
		}
		arr := [3]int{seq[0], seq[1], seq[2]}
		if arr == [3]int{0, 1, 2} {
			t.Fatalf("mutatePermSliceSpan(k==permN) returned ok=true with unchanged sequence")
		}
		seenSwaps[arr]++
		totalSwaps++
	}
	for _, wantArr := range [][3]int{{1, 0, 2}, {2, 1, 0}, {0, 2, 1}} {
		if seenSwaps[wantArr]*4 < totalSwaps {
			t.Fatalf("mutatePermSliceSpan(k==permN) skewed transposition %v count=%d/%d: %v",
				wantArr, seenSwaps[wantArr], totalSwaps, seenSwaps)
		}
	}
	// (b) k == 1 == permN (PermSliceMeta(1, 1, 1) on [0]): all 4 arms return ok == false.
	psSing1Meta := PermSliceMeta(1, 1, 1)
	psS1Ev, psS1Me := EncodePermSliceSpan("", psSing1Meta, []int{0}, true)
	for range 30 {
		if _, ok := mutatePermSliceSpan(rng, Tape{Events: psS1Ev, Meta: psS1Me}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: len(psS1Ev)}); ok {
			t.Fatalf("mutatePermSliceSpan(permN=1, k=1) unexpectedly returned ok=true")
		}
	}
	// (c) k == 0 on PermSliceMeta(4, 0, 2): drop, replace, and swap return ok == false while insert adds 1 element.
	psZeroMeta := PermSliceMeta(4, 0, 2)
	psZEv, psZMe := EncodePermSliceSpan("", psZeroMeta, nil, true)
	sawZeroInsert := false
	for range 80 {
		m, ok := mutatePermSliceSpan(rng, Tape{Events: psZEv, Meta: psZMe}, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: len(psZEv)})
		if !ok {
			continue
		}
		nodes, _ := ir.BuildSpanTree(m.Events)
		seq, okDec := DecodePermSliceIndices(m.Events, nodes[1], psZeroMeta)
		if !okDec || len(seq) != 1 || seq[0] < 0 || seq[0] >= 4 {
			t.Fatalf("mutatePermSliceSpan(k=0) produced (%v, %v)", seq, okDec)
		}
		sawZeroInsert = true
	}
	if !sawZeroInsert {
		t.Fatalf("mutatePermSliceSpan(k=0) never inserted an element")
	}
	// (d) Bare SpanPermSlice without Meta: mutatePermSliceSpan returns false, and mutatePrimitiveEvent
	//     skips pushIdx+1 (possible length header) while perturbing subsequent Lehmer digits.
	psBareTape := Tape{Events: ir.CloneEvents(psEvs)}
	if _, ok := mutatePermSliceSpan(rng, psBareTape, ir.SpanNode{Kind: ir.SpanPermSlice, Start: 0, End: len(psEvs)}); ok {
		t.Fatalf("mutatePermSliceSpan without Meta returned ok=true")
	}
	sawBareDigitPerturb := false
	for range 60 {
		m := mutatePrimitiveEvent(rng, psBareTape.Clone())
		if m.Events[1].IntVal != psBareTape.Events[1].IntVal {
			t.Fatalf("mutatePrimitiveEvent mutated bare SpanPermSlice header Events[1]: %d -> %d",
				psBareTape.Events[1].IntVal, m.Events[1].IntVal)
		}
		if !ir.EqualEvents(m.Events, psBareTape.Events) {
			sawBareDigitPerturb = true
		}
	}
	if !sawBareDigitPerturb {
		t.Fatalf("mutatePrimitiveEvent never perturbed trailing digits on bare SpanPermSlice")
	}
	// (e) Variable-length vs fixed-length mutatePrimitiveEvent with Meta:
	//     variable-length never mutates Events[1] (length header), while fixed-length DOES perturb Events[1] (d_0).
	for range 60 {
		mv := mutatePrimitiveEvent(rng, psTape.Clone())
		if mv.Events[1].IntVal != 3 {
			t.Fatalf("mutatePrimitiveEvent mutated variable SpanPermSlice length header to %d", mv.Events[1].IntVal)
		}
	}
	psFix2Meta := PermSliceMeta(5, 2, 2)
	psF2Ev, psF2Me := EncodePermSliceSpan("", psFix2Meta, []int{2, 3}, true)
	psF2Tape := Tape{Events: psF2Ev, Meta: psF2Me}
	sawD0Mut, sawD1Mut := false, false
	for range 80 {
		mf := mutatePrimitiveEvent(rng, psF2Tape.Clone())
		if mf.Events[1].IntVal < 0 || mf.Events[1].IntVal > 4 || mf.Events[2].IntVal < 0 || mf.Events[2].IntVal > 3 {
			t.Fatalf("mutatePrimitiveEvent out-of-bounds fixed SpanPermSlice digit: %+v", mf.Events)
		}
		if mf.Events[1].IntVal != psF2Tape.Events[1].IntVal {
			sawD0Mut = true
		}
		if mf.Events[2].IntVal != psF2Tape.Events[2].IntVal {
			sawD1Mut = true
		}
	}
	if !sawD0Mut || !sawD1Mut {
		t.Fatalf("mutatePrimitiveEvent on fixed SpanPermSlice did not perturb both d_0 and d_1: (%v, %v)", sawD0Mut, sawD1Mut)
	}
}

func TestShrinkPermSliceDivergenceAndSelectionSkipContracts(t *testing.T) {
	// 1. Malformed SpanPermSlice (missing PermSliceMeta or un-decodable body) is skipped safely by
	//    shrinkOnePermSlice, and open owned SpanPermSlice skips trailing events in shrinkPrimitives.
	openOwnedPS := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanPermSlice, ""),
			ir.BoolEvent(true),
		},
		Meta: []EventMeta{PermSliceMeta(3, 1, 2), {}},
	}
	resOpenSkip := checkedShrinkOpts(t, openOwnedPS, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		t.Fatalf("shrinkPrimitives or shrinkOnePermSlice mutated malformed open owned SpanPermSlice: %+v", cand.Events)
		return EvalResult{}
	})
	if len(resOpenSkip.Best.Events) != 2 {
		t.Fatalf("openOwnedPS unexpectedly mutated")
	}

	// 2. Adaptive divergence in shrinkPrimitives at i=1 landing inside an enclosing owned
	//    SpanPermSlice([0..3]) skips d_1 at i=2 via enclosingOwnedSelectionEnd so Trial #2
	//    immediately shrinks the trailing Int(9) at i=4 to 0 under Budget=2.
	psFixedEv, psFixedMe := EncodePermSliceSpan("", PermSliceMeta(5, 2, 2), []int{3, 4}, true)
	divInit := Tape{
		Events: []ir.Event{ir.IntEvent(10), ir.IntEvent(20), ir.IntEvent(30), ir.IntEvent(40), ir.IntEvent(50)},
		Meta: []EventMeta{
			IntMeta(10, 10, 10),
			IntMeta(0, 20, 0),
			IntMeta(30, 30, 30),
			IntMeta(40, 40, 40),
			IntMeta(50, 50, 50),
		},
	}
	resDivPS := checkedShrinkOpts(t, divInit, Config{Budget: 2}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if cand.Events[0].Kind == ir.EvInt && cand.Events[1].IntVal == 0 {
			evs := append(slices.Clone(psFixedEv), ir.IntEvent(9))
			metas := append(slices.Clone(psFixedMe), IntMeta(0, 9, 0))
			return EvalResult{Accepted: true, Recorded: Tape{Events: evs, Meta: metas}}
		}
		if cand.Events[0].Kind == ir.EvPushSpan && cand.Events[1].IntVal == 3 && cand.Events[2].IntVal == 3 && cand.Events[len(cand.Events)-1].IntVal == 0 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if resDivPS.Best.Events[1].IntVal != 3 || resDivPS.Best.Events[2].IntVal != 3 || resDivPS.Best.Events[len(resDivPS.Best.Events)-1].IntVal != 0 {
		t.Fatalf("enclosingOwnedSelectionEnd failed to skip past SpanPermSlice under Budget=2: %+v",
			resDivPS.Best.Events)
	}

	// Same divergence skip when owned SpanPermSlice starts at p == i == 1 (p == idx boundary),
	// plus direct enclosingOwnedSelectionEnd boundary assertions at idx == 0 and idx == skipTo.
	resDivPSAt1 := checkedShrinkOpts(t, divInit, Config{Budget: 2}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if len(cand.Events) == 5 && cand.Events[0].Kind == ir.EvInt && cand.Events[1].Kind == ir.EvInt && cand.Events[1].IntVal == 0 {
			evs := append([]ir.Event{ir.IntEvent(10)}, psFixedEv...)
			evs = append(evs, ir.IntEvent(9))
			metas := append([]EventMeta{IntMeta(10, 10, 10)}, psFixedMe...)
			metas = append(metas, IntMeta(0, 9, 0))
			return EvalResult{Accepted: true, Recorded: Tape{Events: evs, Meta: metas}}
		}
		if len(cand.Events) == 6 && cand.Events[1].Kind == ir.EvPushSpan && cand.Events[2].IntVal == 3 && cand.Events[3].IntVal == 3 && cand.Events[5].IntVal == 0 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if resDivPSAt1.Best.Events[2].IntVal != 3 || resDivPSAt1.Best.Events[3].IntVal != 3 || resDivPSAt1.Best.Events[5].IntVal != 0 {
		t.Fatalf("enclosingOwnedSelectionEnd(p==idx) failed under Budget=2: %+v", resDivPSAt1.Best.Events)
	}
	stNonSel := shrinkState{best: Tape{Events: []ir.Event{ir.IntEvent(0)}, Meta: []EventMeta{{}}}}
	if _, ok := stNonSel.enclosingOwnedSelectionEnd(0); ok {
		t.Fatalf("enclosingOwnedSelectionEnd(0) returned ok=true on non-selection tape")
	}
	stSelEnd := shrinkState{best: Tape{
		Events: append(slices.Clone(psFixedEv), ir.IntEvent(5)),
		Meta:   append(slices.Clone(psFixedMe), IntMeta(0, 5, 0)),
	}}
	for _, idx := range []int{0, 1, 2, 3} {
		if endIdx, ok := stSelEnd.enclosingOwnedSelectionEnd(idx); !ok || endIdx != 3 {
			t.Fatalf("enclosingOwnedSelectionEnd(%d) = (%d, %v), want (3, true)", idx, endIdx, ok)
		}
	}
	if _, ok := stSelEnd.enclosingOwnedSelectionEnd(4); ok {
		t.Fatalf("enclosingOwnedSelectionEnd(4) after PopSpan returned ok=true")
	}

	// 3. Diverged Recorded in shrinkOnePermSlice:
	//    (a) Recorded drops SpanPermSlice completely (!okFind -> seq = nil),
	//    (b) Recorded strips PermSliceMeta to bare EventMeta{} (!okDec -> seq = nil),
	//    (c) Recorded narrows minLen dynamically during shrinkSliceLen (!validPermSliceIndices),
	//    (d) Recorded rewrites SpanPermSlice indices mid-Step-3 binary search (!slices.Equal(seq, sub) -> break).
	psDropEv, psDropMe := EncodePermSliceSpan("", PermSliceMeta(5, 1, 4), []int{3, 4}, true)
	dropSeed := Tape{
		Events: append([]ir.Event{ir.PushSpanEvent(ir.SpanRecursive, "r"), ir.PopSpanEvent()}, psDropEv...),
		Meta:   append([]EventMeta{RecursiveMeta(1), {}}, psDropMe...),
	}
	droppedPS := false
	resDrop := checkedShrinkOpts(t, dropSeed, Config{Budget: 10}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if droppedPS {
			for _, ev := range cand.Events {
				if ev.Kind == ir.EvPushSpan && ev.SpanKind == ir.SpanPermSlice {
					t.Fatalf("shrinkOnePermSlice re-spliced SpanPermSlice after !okFind drop: %+v", cand.Events)
				}
			}
			return EvalResult{}
		}
		if len(cand.Events) < len(dropSeed.Events) && !droppedPS {
			droppedPS = true
			var flatEv []ir.Event
			var flatMe []EventMeta
			for range 8 {
				flatEv = append(flatEv, ir.IntEvent(9))
				flatMe = append(flatMe, IntMeta(9, 9, 9))
			}
			return EvalResult{
				Accepted: true,
				Recorded: Tape{Events: flatEv, Meta: flatMe},
			}
		}
		return EvalResult{}
	})
	if len(resDrop.Best.Events) != 8 || resDrop.Best.Events[0].IntVal != 9 {
		t.Fatalf("shrinkOnePermSlice !okFind divergence got %+v", resDrop.Best.Events)
	}

	resStripMeta := checkedShrinkOpts(t, Tape{
		Events: append([]ir.Event{ir.IntEvent(5)}, psDropEv...),
		Meta:   append([]EventMeta{IntMeta(0, 10, 0)}, psDropMe...),
	}, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if len(cand.Events) >= 2 && cand.Events[1].Kind == ir.EvPushSpan && cand.MetaAt(1).kind == metaPermSlice && len(cand.Events) < 1+len(psDropEv) {
			stripped := cand.Clone()
			stripped.Events[0].IntVal = 1
			stripped.Meta[1] = EventMeta{}
			return EvalResult{Accepted: true, Recorded: stripped}
		}
		return EvalResult{}
	})
	if resStripMeta.Best.Events[0].IntVal != 1 {
		t.Fatalf("shrinkOnePermSlice !okDec stripped-meta divergence got %+v", resStripMeta.Best.Events)
	}
	malSeedEv, malSeedMe := EncodePermSliceSpan("", PermSliceMeta(6, 2, 2), []int{4, 5}, true)
	malBodyDiverged := false
	resMalBody := checkedShrinkOpts(t, Tape{
		Events: append([]ir.Event{ir.BoolEvent(true)}, malSeedEv...),
		Meta:   append([]EventMeta{{}}, malSeedMe...),
	}, Config{Budget: 20}, shrinkAuditOpts{allowMalformedRecorded: true, nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if malBodyDiverged {
			t.Fatalf("shrinkOnePermSlice spliced stale seq after !okDec with intact PermSliceMeta: %+v", cand.Events)
		}
		if len(cand.Events) == 5 && cand.Events[0].BoolVal && cand.Events[2].Kind == ir.EvInt && cand.Events[2].IntVal == 0 && cand.Events[3].IntVal == 4 {
			malBodyDiverged = true
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{
						ir.BoolEvent(false),
						ir.PushSpanEvent(ir.SpanPermSlice, ""),
						ir.UintEvent(0),
						ir.UintEvent(0),
						ir.PopSpanEvent(),
					},
					Meta: []EventMeta{{}, PermSliceMeta(6, 2, 2), {}, {}, {}},
				},
			}
		}
		return EvalResult{}
	})
	if !malBodyDiverged || resMalBody.Best.Events[0].BoolVal || resMalBody.Best.Events[2].Kind != ir.EvUint {
		t.Fatalf("shrinkOnePermSlice !okDec malformed-body divergence failed: %+v", resMalBody.Best.Events)
	}

	narrow0 := PermSliceMeta(6, 1, 5)
	narrow2 := PermSliceMeta(6, 2, 5)
	narEv, narMe := EncodePermSliceSpan("", narrow0, []int{2, 3, 4, 5}, true)
	narrowTriggered := false
	resNarrow := checkedShrinkOpts(t, Tape{Events: narEv, Meta: narMe}, Config{Budget: 80}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		nodes, _ := ir.BuildSpanTree(cand.Events)
		seq, ok := DecodePermSliceIndices(cand.Events, nodes[1], cand.MetaAt(0))
		if !ok {
			return EvalResult{}
		}
		if len(seq) < 2 {
			if narrowTriggered {
				t.Fatalf("shrinkOnePermSlice proposed len=%d below narrowed minLen=2", len(seq))
			}
			return EvalResult{}
		}
		if len(seq) <= 3 {
			narrowTriggered = true
			rEv, rMe := EncodePermSliceSpan("", narrow2, seq, true)
			return EvalResult{Accepted: true, Recorded: Tape{Events: rEv, Meta: rMe}}
		}
		return EvalResult{}
	})
	if !narrowTriggered {
		t.Fatalf("shrinkOnePermSlice dynamic minLen narrowing did not trigger")
	}
	narNodes, _ := ir.BuildSpanTree(resNarrow.Best.Events)
	if gotNar, okNar := DecodePermSliceIndices(resNarrow.Best.Events, narNodes[1], resNarrow.Best.MetaAt(0)); !okNar || !slices.Equal(gotNar, []int{0, 1}) {
		t.Fatalf("shrinkOnePermSlice narrowed final seq = (%v, %v), want ([0 1], true)", gotNar, okNar)
	}

	// Dynamic minLen narrowing entering Stage 3 ddmin with chunk=2 > len-newMinL=1:
	// !validPermSliceIndices must return false (not true) so ddmin halves chunk to 1 and drops 2
	// within the current structural visit under Budget=8 before primitive shrinking burns trials
	// on the trailing Int(100).
	narDD0 := PermSliceMeta(6, 1, 6)
	narDD4 := PermSliceMeta(6, 4, 6)
	narDDEv, narDDMe := EncodePermSliceSpan("", narDD0, []int{0, 1, 2, 3, 4, 5}, true)
	narDDSeed := Tape{
		Events: append(slices.Clone(narDDEv), ir.IntEvent(100)),
		Meta:   append(slices.Clone(narDDMe), IntMeta(0, 100, 0)),
	}
	resNarDD := checkedShrinkOpts(t, narDDSeed, Config{Budget: 8}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		nodes, _ := ir.BuildSpanTree(cand.Events)
		seq, ok := DecodePermSliceIndices(cand.Events, nodes[1], cand.MetaAt(0))
		if !ok || cand.Events[len(cand.Events)-1].IntVal < 37 {
			return EvalResult{}
		}
		for _, req := range []int{0, 1, 3, 4} {
			if !slices.Contains(seq, req) {
				return EvalResult{}
			}
		}
		if len(seq) <= 5 {
			rEv, rMe := EncodePermSliceSpan("", narDD4, seq, true)
			tail := cand.Events[len(cand.Events)-1]
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: append(rEv, tail),
					Meta:   append(rMe, IntMeta(0, 100, 0)),
				},
			}
		}
		return EvalResult{Accepted: true, Recorded: cand}
	})
	narDDNodes, _ := ir.BuildSpanTree(resNarDD.Best.Events)
	if gotDD, okDD := DecodePermSliceIndices(resNarDD.Best.Events, narDDNodes[1], resNarDD.Best.MetaAt(0)); !okDD || !slices.Equal(gotDD, []int{0, 1, 3, 4}) {
		t.Fatalf("shrinkOnePermSlice Stage 3 ddmin narrowed seq = (%v, %v), want ([0 1 3 4], true)", gotDD, okDD)
	}

	// Prefix-shifting Recorded divergence (sp.Start shifts 2 -> 1 mid-Move-3) and multi-SpanPermSlice
	// ordinal advancement (ord=0 unchanged, ord=1 diverges mid-Move-3):
	psShiftMeta := PermSliceMeta(6, 2, 2)
	psShiftEv, psShiftMe := EncodePermSliceSpan("", psShiftMeta, []int{4, 5}, true)
	shiftSeed := Tape{
		Events: append([]ir.Event{ir.IntEvent(9), ir.IntEvent(9)}, psShiftEv...),
		Meta:   append([]EventMeta{IntMeta(9, 9, 9), IntMeta(9, 9, 9)}, psShiftMe...),
	}
	resShift := checkedShrinkOpts(t, shiftSeed, Config{Budget: 4}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		nodes, _ := ir.BuildSpanTree(cand.Events)
		if len(nodes) < 2 {
			return EvalResult{}
		}
		seq, ok := DecodePermSliceIndices(cand.Events, nodes[1], psShiftMeta)
		if !ok || seq[0] < 1 || seq[1] != 5 {
			return EvalResult{}
		}
		rEv, rMe := EncodePermSliceSpan("", psShiftMeta, seq, true)
		return EvalResult{
			Accepted: true,
			Recorded: Tape{
				Events: append([]ir.Event{ir.IntEvent(9)}, rEv...),
				Meta:   append([]EventMeta{IntMeta(9, 9, 9)}, rMe...),
			},
		}
	})
	shiftNodes, _ := ir.BuildSpanTree(resShift.Best.Events)
	if gotSh, okSh := DecodePermSliceIndices(resShift.Best.Events, shiftNodes[1], psShiftMeta); !okSh || !slices.Equal(gotSh, []int{1, 5}) {
		t.Fatalf("prefix-shifted SpanPermSlice under Budget=4 = (%v, %v), want ([1 5], true)", gotSh, okSh)
	}

	ps1Ev, ps1Me := EncodePermSliceSpan("ps1", psShiftMeta, []int{0, 1}, true)
	ps2Ev, ps2Me := EncodePermSliceSpan("ps2", psShiftMeta, []int{4, 5}, true)
	twoPSSeed := Tape{
		Events: append(append(slices.Clone(ps1Ev), ps2Ev...), ir.IntEvent(9)),
		Meta:   append(append(slices.Clone(ps1Me), ps2Me...), IntMeta(0, 9, 0)),
	}
	resTwoPS := checkedShrinkOpts(t, twoPSSeed, Config{Budget: 5}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		nodes, bal := ir.BuildSpanTree(cand.Events)
		if !bal || len(nodes) < 3 || nodes[1].Tag != "ps1" || nodes[2].Tag != "ps2" {
			return EvalResult{}
		}
		s1, ok1 := DecodePermSliceIndices(cand.Events, nodes[1], psShiftMeta)
		s2, ok2 := DecodePermSliceIndices(cand.Events, nodes[2], psShiftMeta)
		if !ok1 || !ok2 || !slices.Equal(s1, []int{0, 1}) || s2[0] < 1 || s2[1] != 5 {
			return EvalResult{}
		}
		if s2[0] == 4 && cand.Events[len(cand.Events)-1].IntVal != 9 {
			return EvalResult{}
		}
		r1Ev, r1Me := EncodePermSliceSpan(nodes[1].Tag, psShiftMeta, s1, true)
		r2Ev, r2Me := EncodePermSliceSpan(nodes[2].Tag, psShiftMeta, s2, true)
		return EvalResult{
			Accepted: true,
			Recorded: Tape{
				Events: append(append(r1Ev, r2Ev...), ir.IntEvent(int64(s2[0]))),
				Meta:   append(append(r1Me, r2Me...), IntMeta(0, 9, 0)),
			},
		}
	})
	twoNodes, _ := ir.BuildSpanTree(resTwoPS.Best.Events)
	if twoNodes[1].Tag != "ps1" || twoNodes[2].Tag != "ps2" {
		t.Fatalf("second SpanPermSlice tags = (%q, %q), want (\"ps1\", \"ps2\")", twoNodes[1].Tag, twoNodes[2].Tag)
	}
	if got2, ok2 := DecodePermSliceIndices(resTwoPS.Best.Events, twoNodes[2], psShiftMeta); !ok2 || !slices.Equal(got2, []int{1, 5}) {
		t.Fatalf("second SpanPermSlice (ord=1) under Budget=4 = (%v, %v), want ([1 5], true)", got2, ok2)
	}

	tagSubMeta := SubsliceMeta(6, 1, 4)
	tagSubEv, tagSubMe := EncodeSubsliceSpan("sub_tag", tagSubMeta, []int{1, 4, 5}, true)
	resTagSub := checkedShrink(t, Tape{Events: tagSubEv, Meta: tagSubMe}, Config{Budget: 30}, func(cand Tape) EvalResult {
		nodes, bal := ir.BuildSpanTree(cand.Events)
		if !bal || len(nodes) < 2 {
			return EvalResult{}
		}
		idxs, ok := DecodeSubsliceIndices(cand.Events, nodes[1], tagSubMeta)
		if !ok || len(idxs) < 2 || idxs[1] < 3 {
			return EvalResult{}
		}
		return EvalResult{Accepted: true}
	})
	tagSubNodes, _ := ir.BuildSpanTree(resTagSub.Best.Events)
	if tagSubNodes[1].Tag != "sub_tag" {
		t.Fatalf("non-diverged SpanSubslice tag = %q, want \"sub_tag\"", tagSubNodes[1].Tag)
	}
	if gotTagSub, okTagSub := DecodeSubsliceIndices(resTagSub.Best.Events, tagSubNodes[1], tagSubMeta); !okTagSub || !slices.Equal(gotTagSub, []int{0, 3}) {
		t.Fatalf("non-diverged tagged SpanSubslice = (%v, %v), want ([0 3], true)", gotTagSub, okTagSub)
	}

	rewMeta := PermSliceMeta(12, 2, 2)
	rewEv, rewMe := EncodePermSliceSpan("", rewMeta, []int{1, 10}, true)
	rewSeed := Tape{
		Events: append([]ir.Event{ir.IntEvent(10)}, rewEv...),
		Meta:   append([]EventMeta{IntMeta(0, 10, 0)}, rewMe...),
	}
	rewTriggered := false
	postRewFreshPass := false
	resRew := checkedShrinkOpts(t, rewSeed, Config{Budget: 80}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if cand.Events[0].Kind != ir.EvInt {
			return EvalResult{}
		}
		nodes, _ := ir.BuildSpanTree(cand.Events)
		seq, ok := DecodePermSliceIndices(cand.Events, nodes[1], rewMeta)
		if !ok {
			return EvalResult{}
		}
		if rewTriggered && !postRewFreshPass {
			if cand.Events[0].IntVal < 5 || seq[0] == 0 {
				postRewFreshPass = true
			} else {
				t.Fatalf("stale post-rewrite slot binary-search probe arrived after rewrite: head=%d seq=%v",
					cand.Events[0].IntVal, seq)
			}
		}
		if cand.Events[0].IntVal == 10 && seq[0] == 1 && seq[1] > 2 && seq[1] < 10 {
			rewTriggered = true
			rEv, rMe := EncodePermSliceSpan("", rewMeta, []int{4, 5}, true)
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: append([]ir.Event{ir.IntEvent(5)}, rEv...),
					Meta:   append([]EventMeta{IntMeta(0, 10, 0)}, rMe...),
				},
			}
		}
		if cand.Events[0].IntVal == 5 && seq[0] >= 4 && seq[1] >= 5 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if !rewTriggered {
		t.Fatalf("shrinkOnePermSlice mid-binary-search sequence rewrite did not trigger")
	}
	rewNodes, _ := ir.BuildSpanTree(resRew.Best.Events)
	if gotRew, okRew := DecodePermSliceIndices(resRew.Best.Events, rewNodes[1], rewMeta); !okRew || !slices.Equal(gotRew, []int{4, 5}) {
		t.Fatalf("shrinkOnePermSlice rewritten seq = (%v, %v), want ([4 5], true)", gotRew, okRew)
	}

	// 4. Multi-sweep adjacent inversion swaps in shrinkOnePermSlice converge across all
	//    inversions in a single structural pass visit under tight Budget=35 without burning
	//    intermediate paired-delta and pool-search trials on partially sorted permutations.
	invMeta := PermSliceMeta(12, 5, 5)
	invEv, invMe := EncodePermSliceSpan("inv_ps", invMeta, []int{10, 8, 6, 4, 2}, true)
	resInv := checkedShrink(t, Tape{Events: invEv, Meta: invMe}, Config{Budget: 35}, func(cand Tape) EvalResult {
		nodes, _ := ir.BuildSpanTree(cand.Events)
		seq, ok := DecodePermSliceIndices(cand.Events, nodes[1], invMeta)
		if !ok {
			return EvalResult{}
		}
		for _, v := range seq {
			if v < 2 || v > 10 || v%2 != 0 {
				return EvalResult{}
			}
		}
		if slices.Index(seq, 4) < slices.Index(seq, 2) {
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	invNodes, _ := ir.BuildSpanTree(resInv.Best.Events)
	if invNodes[1].Tag != "inv_ps" {
		t.Fatalf("non-diverged SpanPermSlice tag = %q, want \"inv_ps\"", invNodes[1].Tag)
	}
	if gotInv, okInv := DecodePermSliceIndices(resInv.Best.Events, invNodes[1], invMeta); !okInv || !slices.Equal(gotInv, []int{4, 2, 6, 8, 10}) {
		t.Fatalf("tight-budget multi-sweep SpanPermSlice inversion shrink = (%v, %v), want ([4 2 6 8 10], true)",
			gotInv, okInv)
	}
}

func TestShrinkPermSliceDigitDomainUnificationContracts(t *testing.T) {
	ps311 := PermSliceMeta(3, 1, 1)

	// 1. Metadata-owned SpanPermSlice subtrees and Perm Lehmer digits (Meta.permGroup() != 0) are
	//    excluded from shrinkCoupledOrderedScalars and shrinkPairedDelta:
	//    (a) Sibling EvInt(14) + SpanPermSlice(3, 1, 1){d0=1} NEVER transfers +1 delta from x
	//        into d0 (x stays 14 and d0 stays 1 when x+d0 == 15 with d0 >= 1 is required).
	pairExcludedPS := Tape{
		Events: []ir.Event{
			ir.IntEvent(14),
			ir.PushSpanEvent(ir.SpanPermSlice, ""),
			ir.IntEvent(1),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{IntMeta(0, 20, 0), ps311, IntMeta(0, 2, 0), {}},
	}
	resExclPS := checkedShrink(t, pairExcludedPS, Config{Budget: 60}, func(cand Tape) EvalResult {
		if cand.Events[0].IntVal != 14 && cand.Events[2].IntVal != 1 {
			t.Fatalf("coupled or paired-delta pass mutated sibling Int and SpanPermSlice digit simultaneously: %+v", cand.Events)
		}
		return EvalResult{Accepted: cand.Events[0].IntVal == 14 && cand.Events[2].IntVal == 1}
	})
	if resExclPS.Best.Events[0].IntVal != 14 || resExclPS.Best.Events[2].IntVal != 1 {
		t.Fatalf("SpanPermSlice paired-delta exclusion = (%d, %d), want (14, 1)",
			resExclPS.Best.Events[0].IntVal, resExclPS.Best.Events[2].IntVal)
	}

	//    (b) Sibling EvInt(2) + Perm Lehmer digits [2, 1, 0] (PermMeta permGroup != 0) NEVER couple in
	//        shrinkCoupledOrderedScalars or transfer delta in shrinkPairedDelta!
	permExcluded := Tape{
		Events: []ir.Event{
			ir.IntEvent(2),
			ir.IntEvent(2),
			ir.IntEvent(1),
			ir.IntEvent(0),
		},
		Meta: []EventMeta{
			IntMeta(0, 10, 0),
			PermMeta(3, 1),
			PermMeta(2, 1),
			PermMeta(1, 1),
		},
	}
	resExclPerm := checkedShrink(t, permExcluded, Config{Budget: 60}, func(cand Tape) EvalResult {
		x, d0, d1 := cand.Events[0].IntVal, cand.Events[1].IntVal, cand.Events[2].IntVal
		if x != 2 && (d0 != 2 || d1 != 1) {
			t.Fatalf("coupled or paired-delta pass coupled scalar Int with Perm Lehmer digits: %+v", cand.Events)
		}
		return EvalResult{Accepted: x == 2 && d0 == 2 && d1 == 1}
	})
	if resExclPerm.Best.Events[0].IntVal != 2 || resExclPerm.Best.Events[1].IntVal != 2 || resExclPerm.Best.Events[2].IntVal != 1 {
		t.Fatalf("Perm coupled/paired-delta exclusion mutated witness: %+v", resExclPerm.Best.Events)
	}

	//    (c) Dynamic divergence during shrinkCoupledOrderedScalars and shrinkPairedDelta converting a slot
	//        into a Perm Lehmer digit or enclosing SpanPermSlice aborts further coupled probes on
	//        that slot via isCoupledEligibleInt!
	divToPermCoupled := false
	resDivCoupled := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.IntEvent(8), ir.IntEvent(8)},
		Meta:   []EventMeta{IntMeta(0, 10, 0), IntMeta(0, 10, 0)},
	}, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
		if !divToPermCoupled && a == 4 && b == 4 {
			divToPermCoupled = true
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.IntEvent(4), ir.IntEvent(4)},
					Meta:   []EventMeta{IntMeta(0, 10, 0), PermMeta(4, 1)},
				},
			}
		}
		if divToPermCoupled && cand.MetaAt(1).permGroup() != 0 && a != 4 && b != 4 {
			t.Fatalf("shrinkOrderedScalarGroup continued coupling slot 1 after it diverged to PermMeta: %+v", cand.Events)
		}
		return EvalResult{}
	})
	if !divToPermCoupled || resDivCoupled.Best.Events[0].IntVal != 4 {
		t.Fatalf("diverged coupled-to-Perm guard failed: div=%v best=%+v", divToPermCoupled, resDivCoupled.Best.Events)
	}

	divToSelPair := false
	resDivPair := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.IntEvent(8), ir.IntEvent(2), ir.IntEvent(0), ir.IntEvent(0)},
		Meta:   []EventMeta{IntMeta(0, 10, 0), IntMeta(0, 10, 0), IntMeta(0, 0, 0), IntMeta(0, 0, 0)},
	}, Config{Budget: 40}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
		if !divToSelPair && a == 4 && b == 6 {
			divToSelPair = true
			psEv, psMe := EncodePermSliceSpan("", PermSliceMeta(8, 1, 1), []int{6}, true)
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: append([]ir.Event{ir.IntEvent(4)}, psEv...),
					Meta:   append([]EventMeta{IntMeta(0, 10, 0)}, psMe...),
				},
			}
		}
		if divToSelPair && cand.Events[1].Kind == ir.EvPushSpan && cand.Events[0].IntVal != 4 && cand.Events[2].IntVal != 6 {
			t.Fatalf("shrinkPairDelta continued mutating slot inside diverged SpanPermSlice: %+v", cand.Events)
		}
		return EvalResult{}
	})
	if !divToSelPair || resDivPair.Best.Events[0].IntVal != 4 {
		t.Fatalf("diverged paired-delta-to-SpanPermSlice guard failed: div=%v best=%+v", divToSelPair, resDivPair.Best.Events)
	}

	// 2. intDomain narrow/disjoint intersections for Target MutateTape on SpanPermSlice digit slots:
	//    Narrower intersecting IntMeta bounds (lo > 0, hi < maxD, interior target lo < tg < hi,
	//    and singleton lo == hi) are preserved, while malformed disjoint IntMeta(mn, mx, tg)
	//    falls back to [0, maxD] with target clampInt64(tg, 0, maxD) matching intOrderKey.
	ps411 := PermSliceMeta(4, 1, 1)
	if mn, mx, tg := intDomain(Tape{
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(2), ir.PopSpanEvent()},
		Meta:   []EventMeta{ps411, IntMeta(1, 2, 1), {}},
	}, 1); mn != 1 || mx != 2 || tg != 1 {
		t.Fatalf("intDomain narrow intersection = (%d, %d, %d), want (1, 2, 1)", mn, mx, tg)
	}
	if mn, mx, tg := intDomain(Tape{
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(0), ir.PopSpanEvent()},
		Meta:   []EventMeta{ps311, IntMeta(0, 5, 1), {}},
	}, 1); mn != 0 || mx != 2 || tg != 1 {
		t.Fatalf("intDomain interior target intersection = (%d, %d, %d), want (0, 2, 1)", mn, mx, tg)
	}
	if mn, mx, tg := intDomain(Tape{
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(2), ir.PopSpanEvent()},
		Meta:   []EventMeta{ps311, IntMeta(2, 5, 4), {}},
	}, 1); mn != 2 || mx != 2 || tg != 2 {
		t.Fatalf("intDomain singleton boundary intersection = (%d, %d, %d), want (2, 2, 2)", mn, mx, tg)
	}

	ps511 := PermSliceMeta(5, 1, 1)
	if mn, mx, tg := intDomain(Tape{
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(3), ir.PopSpanEvent()},
		Meta:   []EventMeta{ps511, IntMeta(5, 10, 5), {}},
	}, 1); mn != 0 || mx != 4 || tg != 4 {
		t.Fatalf("intDomain positive-disjoint = (%d, %d, %d), want (0, 4, 4)", mn, mx, tg)
	}
	if mn, mx, tg := intDomain(Tape{
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(3), ir.PopSpanEvent()},
		Meta:   []EventMeta{ps511, IntMeta(-10, -5, -5), {}},
	}, 1); mn != 0 || mx != 4 || tg != 0 {
		t.Fatalf("intDomain negative-disjoint = (%d, %d, %d), want (0, 4, 0)", mn, mx, tg)
	}

	rng := rand.New(rand.NewPCG(0x51a7, 0x9912))
	disjMutSeed := Tape{
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(7), ir.PopSpanEvent()},
		Meta:   []EventMeta{ps311, IntMeta(5, 10, 5), {}},
	}
	for range 40 {
		m := MutateTape(rng, disjMutSeed)
		if m.Events[1].IntVal < 0 || m.Events[1].IntVal > 2 {
			t.Fatalf("MutateTape on disjoint IntMeta SpanPermSlice produced digit %d outside [0, 2]", m.Events[1].IntVal)
		}
	}

	// 3. MutateTape on PermSliceMeta-backed SpanPermSlice with EventMeta{} on digit slots
	//    (fixed-length and variable-length) plus enclosingPermSliceDigitMax structural boundaries.
	fixedBareDigits := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanPermSlice, ""),
			ir.IntEvent(2),
			ir.IntEvent(1),
			ir.IntEvent(0),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{PermSliceMeta(4, 3, 3), {}, {}, {}, {}},
	}
	for range 80 {
		m := MutateTape(rng, fixedBareDigits)
		nodes, _ := ir.BuildSpanTree(m.Events)
		if _, ok := DecodePermSliceIndices(m.Events, nodes[1], PermSliceMeta(4, 3, 3)); !ok {
			t.Fatalf("MutateTape corrupted fixed SpanPermSlice with bare digit Meta: %+v", m.Events)
		}
	}

	varBareDigits := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanPermSlice, ""),
			ir.IntEvent(3),
			ir.IntEvent(2),
			ir.IntEvent(1),
			ir.IntEvent(0),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{PermSliceMeta(4, 1, 3), {}, {}, {}, {}, {}},
	}
	for range 80 {
		m := MutateTape(rng, varBareDigits)
		nodes, _ := ir.BuildSpanTree(m.Events)
		if _, ok := DecodePermSliceIndices(m.Events, nodes[1], PermSliceMeta(4, 1, 3)); !ok {
			t.Fatalf("MutateTape corrupted variable SpanPermSlice with bare digit Meta: %+v", m.Events)
		}
	}

	// Trailing extra EvInt slots past wantDigits (both dIdx == k and dIdx > k) clamp to [0, 0].
	trailingExtra := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanPermSlice, ""),
			ir.IntEvent(0),
			ir.IntEvent(9),
			ir.IntEvent(7),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{ps511, IntMeta(0, 0, 0), {}, {}, {}},
	}
	if maxD, ok := enclosingPermSliceDigitMax(trailingExtra, 1); !ok || maxD != 4 {
		t.Fatalf("enclosingPermSliceDigitMax valid d0 = (%d, %v), want (4, true)", maxD, ok)
	}
	if maxD, ok := enclosingPermSliceDigitMax(trailingExtra, 2); !ok || maxD != 0 {
		t.Fatalf("enclosingPermSliceDigitMax trailing dIdx==wantDigits = (%d, %v), want (0, true)", maxD, ok)
	}
	if maxD, ok := enclosingPermSliceDigitMax(trailingExtra, 3); !ok || maxD != 0 {
		t.Fatalf("enclosingPermSliceDigitMax trailing dIdx>wantDigits = (%d, %v), want (0, true)", maxD, ok)
	}
	for range 20 {
		m := mutatePrimitiveEvent(rng, trailingExtra.Clone())
		if m.Events[2].IntVal != 0 && m.Events[2].IntVal != 9 {
			t.Fatalf("mutatePrimitiveEvent perturbed trailing extra EvInt outside [0, 0]: %d", m.Events[2].IntVal)
		}
	}

	// Full-permutation k == permN (wantDigits == permN-1) and singleton pool permN == 1 (wantDigits == 0).
	full333 := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanPermSlice, ""),
			ir.IntEvent(0),
			ir.IntEvent(0),
			ir.IntEvent(5),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{PermSliceMeta(3, 3, 3), {}, {}, {}, {}},
	}
	if maxD, ok := enclosingPermSliceDigitMax(full333, 2); !ok || maxD != 1 {
		t.Fatalf("enclosingPermSliceDigitMax full perm d1 = (%d, %v), want (1, true)", maxD, ok)
	}
	if maxD, ok := enclosingPermSliceDigitMax(full333, 3); !ok || maxD != 0 {
		t.Fatalf("enclosingPermSliceDigitMax full perm extra d2 = (%d, %v), want (0, true)", maxD, ok)
	}
	single111 := Tape{
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(3), ir.PopSpanEvent()},
		Meta:   []EventMeta{PermSliceMeta(1, 1, 1), {}, {}},
	}
	if maxD, ok := enclosingPermSliceDigitMax(single111, 1); !ok || maxD != 0 {
		t.Fatalf("enclosingPermSliceDigitMax permN=1 extra slot = (%d, %v), want (0, true)", maxD, ok)
	}

	// Standalone bounds, nested child spans, closed preceding spans, non-EvInt prefixes, and
	// variable-length header boundaries.
	if _, ok := enclosingPermSliceDigitMax(varBareDigits, -1); ok {
		t.Fatalf("enclosingPermSliceDigitMax(idx=-1) returned ok=true")
	}
	if _, ok := enclosingPermSliceDigitMax(varBareDigits, 0); ok {
		t.Fatalf("enclosingPermSliceDigitMax(idx=0) returned ok=true")
	}
	if _, ok := enclosingPermSliceDigitMax(varBareDigits, len(varBareDigits.Events)); ok {
		t.Fatalf("enclosingPermSliceDigitMax(idx=len) returned ok=true")
	}
	if _, ok := enclosingPermSliceDigitMax(varBareDigits, len(varBareDigits.Events)+5); ok {
		t.Fatalf("enclosingPermSliceDigitMax(idx>len) returned ok=true")
	}
	if _, ok := enclosingPermSliceDigitMax(varBareDigits, 1); ok {
		t.Fatalf("enclosingPermSliceDigitMax on variable length header returned ok=true")
	}
	for _, tc := range []struct {
		name   string
		tape   Tape
		idx    int
		wantMx int64
		wantOK bool
	}{
		{
			name: "non-EvInt target inside SpanPermSlice",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.BoolEvent(true), ir.PopSpanEvent()},
				Meta:   []EventMeta{ps311, {}, {}},
			},
			idx: 1,
		},
		{
			name: "nested SpanDraw inside SpanPermSlice",
			tape: Tape{
				Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanPermSlice, ""),
					ir.PushSpanEvent(ir.SpanDraw, "nested"),
					ir.IntEvent(50),
					ir.PopSpanEvent(),
					ir.PopSpanEvent(),
				},
				Meta: []EventMeta{ps311, {}, {}, {}, {}},
			},
			idx: 2,
		},
		{
			name: "EvInt after closed nested child span inside SpanPermSlice",
			tape: Tape{
				Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanPermSlice, ""),
					ir.PushSpanEvent(ir.SpanDraw, "nested"),
					ir.PopSpanEvent(),
					ir.IntEvent(50),
					ir.PopSpanEvent(),
				},
				Meta: []EventMeta{ps311, {}, {}, {}, {}},
			},
			idx: 3,
		},
		{
			name: "EvInt after closed SpanPermSlice sibling",
			tape: Tape{
				Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanPermSlice, ""),
					ir.IntEvent(1),
					ir.PopSpanEvent(),
					ir.IntEvent(50),
				},
				Meta: []EventMeta{ps311, {}, {}, {}},
			},
			idx: 3,
		},
		{
			name: "non-EvInt primitive prefix inside SpanPermSlice",
			tape: Tape{
				Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanPermSlice, ""),
					ir.BoolEvent(false),
					ir.IntEvent(1),
					ir.PopSpanEvent(),
				},
				Meta: []EventMeta{PermSliceMeta(4, 2, 2), {}, {}, {}},
			},
			idx: 2,
		},
		{
			name: "SpanPermSlice without PermSliceMeta",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(50), ir.PopSpanEvent()},
				Meta:   []EventMeta{{}, {}, {}},
			},
			idx: 1,
		},
		{
			name: "non-SpanPermSlice PushSpan carrying stray PermSliceMeta",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanDraw, ""), ir.IntEvent(50), ir.PopSpanEvent()},
				Meta:   []EventMeta{ps311, {}, {}},
			},
			idx: 1,
		},
		{
			name: "variable length header below minL",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(1), ir.IntEvent(0), ir.PopSpanEvent()},
				Meta:   []EventMeta{PermSliceMeta(4, 2, 3), {}, {}, {}},
			},
			idx: 2,
		},
		{
			name: "variable length header equal to minL",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(2), ir.IntEvent(0), ir.PopSpanEvent()},
				Meta:   []EventMeta{PermSliceMeta(4, 2, 3), {}, {}, {}},
			},
			idx:    2,
			wantMx: 3,
			wantOK: true,
		},
		{
			name: "variable length header equal to maxL",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(2), ir.IntEvent(0), ir.PopSpanEvent()},
				Meta:   []EventMeta{PermSliceMeta(4, 1, 2), {}, {}, {}},
			},
			idx:    2,
			wantMx: 3,
			wantOK: true,
		},
		{
			name: "variable length header above maxL",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(3), ir.IntEvent(0), ir.PopSpanEvent()},
				Meta:   []EventMeta{PermSliceMeta(4, 1, 2), {}, {}, {}},
			},
			idx: 2,
		},
	} {
		gotMx, gotOK := enclosingPermSliceDigitMax(tc.tape, tc.idx)
		if gotOK != tc.wantOK || gotMx != tc.wantMx {
			t.Fatalf("%s: enclosingPermSliceDigitMax = (%d, %v), want (%d, %v)",
				tc.name, gotMx, gotOK, tc.wantMx, tc.wantOK)
		}
	}

	// Single-allocation DecodePartialLehmer and pre-sized extractCollectionElems contracts.
	lehmerDigits := []int{3, 1, 2, 0}
	var lehmerOut []int
	if allocs := testing.AllocsPerRun(100, func() {
		lehmerOut = DecodePartialLehmer(100_000, 4, lehmerDigits)
	}); allocs != 1 {
		t.Fatalf("DecodePartialLehmer(100_000, 4, %v) allocated %.2f objects/run, want 1", lehmerDigits, allocs)
	}
	if !slices.Equal(lehmerOut, []int{3, 1, 4, 0}) || cap(lehmerOut) != 4 {
		t.Fatalf("DecodePartialLehmer(100_000, 4, %v) = %v (cap=%d), want [3 1 4 0] (cap=4)",
			lehmerDigits, lehmerOut, cap(lehmerOut))
	}

	colAllocTape := buildSliceTape(0, 8, []int64{1, 2, 3, 4, 5, 6, 7, 8}, 0, 10)
	colAllocNodes, _ := ir.BuildSpanTree(colAllocTape.Events)
	var colElemsOut []ir.SpanNode
	if allocs := testing.AllocsPerRun(100, func() {
		colElemsOut = extractCollectionElems(colAllocNodes, colAllocNodes[1])
	}); allocs != 1 {
		t.Fatalf("extractCollectionElems(8 elems) allocated %.2f objects/run, want 1", allocs)
	}
	if len(colElemsOut) != 8 || cap(colElemsOut) != len(colAllocNodes[1].Children) {
		t.Fatalf("extractCollectionElems(8 elems) len=%d cap=%d, want len=8 cap=%d",
			len(colElemsOut), cap(colElemsOut), len(colAllocNodes[1].Children))
	}
}

func TestShrinkWholeSpanTargetsUniqueDedupAndChoiceBisectionContracts(t *testing.T) {
	// 1. In-place whole-span target reset across SpanDraw, non-unique SpanElement, and
	//    SpanAction SpanBranch on BOTH direct-tape (Recorded: Tape{}) and ReplayCursor evaluators:
	//    resets all 7 primitive kinds (Bool, Int, Uint, Float32, Float64, Bytes with minL>0,
	//    Runes with multi-byte UTF-8 target and minL>0, and Choice with closed & open dead-SpanBranch
	//    pruning) in 1 single trial per eligible span while skipping:
	//    - empty spans (bodyStart >= bodyEnd) and 1-primitive spans (changedCount < 2),
	//    - SpanElement under unique SpanCollection (CollectionMeta(true)),
	//    - SpanCollection length headers (isStructuralLenEvent),
	//    - Perm Lehmer digits (Meta.permGroup() != 0),
	//    - metadata-owned SpanSubslice and SpanPermSlice subtrees (closed and open),
	//    - nested unique SpanCollection subtrees (closed and open).
	lo32, hi32, _ := ir.Float32RangeBounds(0, 100, 0)
	lo64, hi64, _ := ir.Float64RangeBounds(0, 100, 0)
	byAlpha := ir.ByteRangeAlphabet('c', 'z')
	mbAlpha := ir.CustomRuneAlphabet("αβγδ")
	subCanonEv, subCanonMe := EncodeSubsliceSpan("", SubsliceMeta(4, 2, 2), []int{0, 1}, true)
	psCanonEv, psCanonMe := EncodePermSliceSpan("", PermSliceMeta(4, 2, 2), []int{0, 1}, true)

	// Build a Coarse-Step-4 isolation tape where Steps 1..3 have 0 work, so Trial #1 IS
	// SpanDraw("all7") whole-span reset and Trial #2 IS SpanAction SpanBranch("1") whole-span reset.
	var isoEvs []ir.Event
	var isoMeta []EventMeta
	addIso := func(ev ir.Event, m EventMeta) {
		isoEvs = append(isoEvs, ev)
		isoMeta = append(isoMeta, m)
	}
	addIso(ir.PushSpanEvent(ir.SpanDraw, "empty"), EventMeta{})
	addIso(ir.PopSpanEvent(), EventMeta{})
	addIso(ir.PushSpanEvent(ir.SpanDraw, "single"), EventMeta{})
	addIso(ir.IntEvent(99), IntMeta(0, 100, 0))
	addIso(ir.PopSpanEvent(), EventMeta{})

	addIso(ir.PushSpanEvent(ir.SpanDraw, "all7"), EventMeta{})
	addIso(ir.BoolEvent(true), EventMeta{})
	addIso(ir.IntEvent(42), IntMeta(5, 100, 5))
	addIso(ir.UintEvent(77), UintMeta(3, 100, 3))
	addIso(ir.Float32Event(25.5), FloatMeta(0, lo32, hi32))
	addIso(ir.Float64Event(64.25), FloatMeta(0, lo64, hi64))
	addIso(ir.BytesEvent([]byte("zz")), BytesMeta(2, 4, &byAlpha))
	addIso(ir.BytesEvent([]byte("cc")), BytesMeta(2, 4, &byAlpha))
	addIso(ir.BytesEvent([]byte("cd")), BytesMeta(2, 4, &byAlpha))
	addIso(ir.RunesEvent("δγβ"), RunesMeta(2, 4, &mbAlpha))
	addIso(ir.RunesEvent("αα"), RunesMeta(2, 4, &mbAlpha))
	addIso(ir.RunesEvent("αβ"), RunesMeta(2, 4, &mbAlpha))
	addIso(ir.ChoiceEvent(2), ChoiceMeta([]uint32{0, 1, 1}))
	addIso(ir.PushSpanEvent(ir.SpanBranch, "2"), EventMeta{})
	addIso(ir.IntEvent(88), IntMeta(0, 100, 0))
	addIso(ir.PopSpanEvent(), EventMeta{})
	addIso(ir.IntEvent(0), PermMeta(3, 1))
	isoEvs = append(isoEvs, subCanonEv...)
	isoMeta = append(isoMeta, subCanonMe...)
	isoEvs = append(isoEvs, psCanonEv...)
	isoMeta = append(isoMeta, psCanonMe...)
	addIso(ir.PushSpanEvent(ir.SpanCollection, ""), CollectionMeta(true))
	addIso(ir.IntEvent(2), IntMeta(2, 2, 2))
	addIso(ir.PushSpanEvent(ir.SpanElement, ""), EventMeta{})
	addIso(ir.IntEvent(11), IntMeta(0, 50, 0))
	addIso(ir.IntEvent(12), IntMeta(0, 50, 0))
	addIso(ir.PopSpanEvent(), EventMeta{})
	addIso(ir.PushSpanEvent(ir.SpanElement, ""), EventMeta{})
	addIso(ir.IntEvent(21), IntMeta(0, 50, 0))
	addIso(ir.IntEvent(22), IntMeta(0, 50, 0))
	addIso(ir.PopSpanEvent(), EventMeta{})
	addIso(ir.PopSpanEvent(), EventMeta{})
	addIso(ir.PopSpanEvent(), EventMeta{})

	addIso(ir.PushSpanEvent(ir.SpanCollection, ""), EventMeta{})
	addIso(ir.IntEvent(1), IntMeta(1, 1, 1))
	addIso(ir.PushSpanEvent(ir.SpanAction, ""), EventMeta{})
	addIso(ir.ChoiceEvent(1), ChoiceMeta([]uint32{1, 1}))
	addIso(ir.PushSpanEvent(ir.SpanBranch, "1"), EventMeta{})
	addIso(ir.IntEvent(61), IntMeta(0, 100, 0))
	addIso(ir.UintEvent(62), UintMeta(0, 100, 0))
	addIso(ir.PopSpanEvent(), EventMeta{})
	addIso(ir.PopSpanEvent(), EventMeta{})
	addIso(ir.PopSpanEvent(), EventMeta{})

	// Direct-tape (Recorded: Tape{}) Budget=2 run:
	// Trial #1 resets all 9 non-target primitives in SpanDraw("all7") simultaneously (pruning SpanBranch("2")
	// while leaving single=99 and nested UniqueCollection 11,12,21,22 untouched!).
	// Trial #2 resets both primitives (61->0, 62->0) inside SpanAction's SpanBranch("1") while keeping op Choice(1)!
	resIsoDirect := checkedShrink(t, Tape{Events: isoEvs, Meta: isoMeta}, Config{Budget: 2}, func(cand Tape) EvalResult {
		// SpanDraw("single") has only 1 primitive so Step 4 MUST NOT have touched Int(99) yet!
		if cand.Events[3].IntVal != 99 {
			t.Fatalf("Step 4 reset 1-primitive SpanDraw(\"single\"): %+v", cand.Events)
		}
		return EvalResult{Accepted: true}
	})
	// Verify SpanDraw("all7") primitives were all reset to target and SpanBranch("2") body was pruned:
	bAll := resIsoDirect.Best.Events
	if bAll[6].BoolVal || bAll[7].IntVal != 5 || bAll[8].UintVal != 3 ||
		math.Float32frombits(uint32(bAll[9].UintVal)) != 0 ||
		math.Float64frombits(bAll[10].UintVal) != 0 ||
		string(bAll[11].BytesVal) != "cc" || string(bAll[12].BytesVal) != "cc" || string(bAll[13].BytesVal) != "cc" ||
		bAll[14].StrVal != "αα" || bAll[15].StrVal != "αα" || bAll[16].StrVal != "αα" ||
		bAll[17].UintVal != 1 || bAll[18].SpanKind != ir.SpanBranch || bAll[19].Kind != ir.EvPopSpan {
		t.Fatalf("Step 4 SpanDraw(\"all7\") in-place target reset mismatch: %+v", bAll[:21])
	}
	// Verify nested UniqueCollection elements [11, 12] and [21, 22] were untouched, and SpanAction SpanBranch("1") reset 61,62 -> 0,0 while Choice(1) stayed 1!
	nAll := len(bAll)
	if bAll[nAll-7].UintVal != 1 || bAll[nAll-5].IntVal != 0 || bAll[nAll-4].UintVal != 0 {
		t.Fatalf("Step 4 SpanAction SpanBranch(\"1\") reset mismatch: %+v", bAll[nAll-8:])
	}

	// Open nested unique SpanCollection inside open SpanDraw is skipped cleanly to bodyEnd in Step 4.
	openUniqueInDraw := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "open_outer"),
			ir.IntEvent(20),
			ir.IntEvent(30),
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""),
			ir.IntEvent(44),
		},
		Meta: []EventMeta{
			{},
			IntMeta(0, 50, 0),
			IntMeta(0, 50, 0),
			CollectionMeta(true),
			{},
			IntMeta(0, 50, 0),
		},
	}
	resOpenUnique := checkedShrink(t, openUniqueInDraw, Config{Budget: 2}, func(cand Tape) EvalResult {
		if len(cand.Events) < 6 {
			return EvalResult{}
		}
		if cand.Events[5].IntVal != 44 {
			t.Fatalf("Step 4 reset element inside open nested unique SpanCollection: %+v", cand.Events)
		}
		return EvalResult{Accepted: true}
	})
	if resOpenUnique.Best.Events[1].IntVal != 0 || resOpenUnique.Best.Events[2].IntVal != 0 || resOpenUnique.Best.Events[5].IntVal != 44 {
		t.Fatalf("open nested unique SpanCollection Step 4 result = %+v", resOpenUnique.Best.Events)
	}

	// 2. Unique-collection dedup skipping vs non-unique, open, and discard-tainted controls:
	// (a) Closed CollectionMeta(true) with !s.discarded: 0 ReplaceSpan duplicate-element probes!
	lockedUnique := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(10), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(20), ir.IntEvent(20), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			CollectionMeta(true),
			{}, IntMeta(10, 10, 10), {},
			{}, IntMeta(20, 20, 20), IntMeta(20, 20, 20), {},
			{},
		},
	}
	resLockedUnique := checkedShrink(t, lockedUnique, Config{Budget: 20}, func(cand Tape) EvalResult {
		t.Fatalf("closed non-discarded CollectionMeta(true) proposed unexpected candidate: %+v", cand.Events)
		return EvalResult{}
	})
	if resLockedUnique.Trials != 0 {
		t.Fatalf("closed non-discarded CollectionMeta(true) consumed %d trials, want 0", resLockedUnique.Trials)
	}

	// (b) Discard-tainted closed CollectionMeta(true) DOES still probe ReplaceSpan dedup:
	resTaintedUnique := checkedShrink(t, lockedUnique, Config{
		Budget:              20,
		InitialDiscarded:    true,
		InitialDiscardTaint: "unique@a:1",
	}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Discarded: true, DiscardTaint: "unique@a:1"}
	})
	if len(resTaintedUnique.Best.Events) != 8 {
		t.Fatalf("discard-tainted CollectionMeta(true) did not deduplicate 2-Int element into 1-Int element: len=%d",
			len(resTaintedUnique.Best.Events))
	}

	// (c) Open CollectionMeta(true) DOES still probe ReplaceSpan dedup:
	openLockedUnique := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(10), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(20), ir.IntEvent(20),
		},
		Meta: []EventMeta{
			CollectionMeta(true),
			{}, IntMeta(10, 10, 10), {},
			{}, IntMeta(20, 20, 20), IntMeta(20, 20, 20),
		},
	}
	resOpenLockedUnique := checkedShrink(t, openLockedUnique, Config{Budget: 20}, func(cand Tape) EvalResult {
		if len(cand.Events) < 7 {
			return EvalResult{}
		}
		return EvalResult{Accepted: true}
	})
	if len(resOpenLockedUnique.Best.Events) != 7 || resOpenLockedUnique.Best.Events[5].IntVal != 10 {
		t.Fatalf("open CollectionMeta(true) did not deduplicate open trailing element: %+v",
			resOpenLockedUnique.Best.Events)
	}

	// 3. shrinkChoiceAt boundaries:
	//    (a) <= 12 linear scan budget exhaustion mid-loop, and
	//    (b) > 12 binary search slot-level divergence early exits when accepted replay changes
	//        the slot's kind/existence, arm index, or choiceWeights (re-entering the next cycle cleanly).
	wts10 := make([]uint32, 10)
	for i := range wts10 {
		wts10[i] = 1
	}
	resLinBudget := checkedShrink(t, Tape{
		Events: []ir.Event{ir.ChoiceEvent(8)},
		Meta:   []EventMeta{LeafChoiceMeta(wts10)},
	}, Config{Budget: 3}, func(Tape) EvalResult { return EvalResult{} })
	if resLinBudget.Trials != 3 || resLinBudget.Best.Events[0].UintVal != 8 {
		t.Fatalf("linear Choice budget cap = (trials=%d, best=%d), want (3, 8)",
			resLinBudget.Trials, resLinBudget.Best.Events[0].UintVal)
	}

	wts40 := make([]uint32, 40)
	for i := range wts40 {
		wts40[i] = 1
	}
	divChoiceOnce := false
	resDivChoiceBS := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.ChoiceEvent(32), ir.IntEvent(9)},
		Meta:   []EventMeta{LeafChoiceMeta(wts40), IntMeta(0, 10, 0)},
	}, Config{Budget: 40}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		arm, tail := cand.Events[0].UintVal, cand.Events[1].IntVal
		if divChoiceOnce && arm == 8 {
			t.Fatalf("shrinkChoiceAt continued stale [0, 16) binary search after Recorded diverged to arm 28")
		}
		if !divChoiceOnce && arm == 16 {
			divChoiceOnce = true
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.ChoiceEvent(28), ir.IntEvent(0)},
					Meta:   []EventMeta{LeafChoiceMeta(wts40), IntMeta(0, 10, 0)},
				},
			}
		}
		if divChoiceOnce && arm >= 22 && tail == 0 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if !divChoiceOnce || resDivChoiceBS.Best.Events[0].UintVal != 22 || resDivChoiceBS.Best.Events[1].IntVal != 0 {
		t.Fatalf("diverged Choice(>12) arm-mismatch resync = (div=%v, best=%+v), want (true, [22, 0])",
			divChoiceOnce, resDivChoiceBS.Best.Events)
	}

	wtsEven80 := make([]uint32, 80)
	for i := 0; i < len(wtsEven80); i += 2 {
		wtsEven80[i] = 1
	}
	wtsHigh80 := make([]uint32, 80)
	for i := 20; i < len(wtsHigh80); i++ {
		wtsHigh80[i] = 1
	}
	divChoiceWts := false
	resDivChoiceWts := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.ChoiceEvent(64), ir.IntEvent(9)},
		Meta:   []EventMeta{LeafChoiceMeta(wtsEven80), IntMeta(0, 10, 0)},
	}, Config{Budget: 40}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		arm, tail := cand.Events[0].UintVal, cand.Events[1].IntVal
		if divChoiceWts && arm == 24 {
			t.Fatalf("shrinkChoiceAt continued stale armAt mapping (probing arm 24) after choiceWeights diverged")
		}
		if !divChoiceWts && arm == 32 {
			divChoiceWts = true
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.ChoiceEvent(32), ir.IntEvent(0)},
					Meta:   []EventMeta{LeafChoiceMeta(wtsHigh80), IntMeta(0, 10, 0)},
				},
			}
		}
		if divChoiceWts && arm >= 20 && tail == 0 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if !divChoiceWts || resDivChoiceWts.Best.Events[0].UintVal != 20 || resDivChoiceWts.Best.Events[1].IntVal != 0 {
		t.Fatalf("diverged Choice(>12) weights-mismatch resync = (div=%v, best=%+v), want (true, [20, 0])",
			divChoiceWts, resDivChoiceWts.Best.Events)
	}

	// Positive-weight magnitude rescaling (e.g. 32:1 unreached-arm search bias replaying at 32 vs 1
	// while keeping the exact same positive-arm mask, including 0-weight masked slots) preserves
	// uninterrupted O(log K) Choice binary search within a single Fine pass.
	wtsBiased := func(reachedArm uint64) []uint32 {
		w := make([]uint32, 35)
		for i := range w {
			if i == 1 {
				continue // masked 0-weight slot preserved across all replays
			}
			if uint64(i) == reachedArm {
				w[i] = 1
			} else {
				w[i] = 32
			}
		}
		return w
	}
	resRescaledWts := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.ChoiceEvent(34), ir.IntEvent(100)},
		Meta:   []EventMeta{LeafChoiceMeta(wtsBiased(34)), IntMeta(0, 100, 0)},
	}, Config{Budget: 7}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		arm, tail := cand.Events[0].UintVal, cand.Events[1].IntVal
		if arm != 1 && arm >= 8 && tail >= 50 {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.ChoiceEvent(arm), ir.IntEvent(tail)},
					Meta:   []EventMeta{LeafChoiceMeta(wtsBiased(arm)), IntMeta(0, 100, 0)},
				},
			}
		}
		return EvalResult{}
	})
	if resRescaledWts.Best.Events[0].UintVal != 8 {
		t.Fatalf("rescaled positive choiceWeights binary search got arm %d (trials=%d), want 8",
			resRescaledWts.Best.Events[0].UintVal, resRescaledWts.Trials)
	}

	// ChoiceWeights slice-length divergence in both directions (empty -> populated and populated -> empty)
	// aborts the active Choice binary search cleanly instead of indexing stale arm mappings.
	divNilToPop := false
	resNilToPop := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.ChoiceEvent(64), ir.IntEvent(9)},
		Meta:   []EventMeta{{}, IntMeta(0, 10, 0)},
	}, Config{Budget: 40}, shrinkAuditOpts{allowMalformedSeed: true, nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		arm, tail := cand.Events[0].UintVal, cand.Events[1].IntVal
		if divNilToPop && arm == 16 {
			t.Fatalf("shrinkChoiceAt continued stale bare armAt mapping (probing masked arm 16) after choiceWeights populated")
		}
		if !divNilToPop && arm == 32 {
			divNilToPop = true
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.ChoiceEvent(32), ir.IntEvent(0)},
					Meta:   []EventMeta{LeafChoiceMeta(wtsHigh80), IntMeta(0, 10, 0)},
				},
			}
		}
		if divNilToPop && arm >= 20 && tail == 0 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if !divNilToPop || resNilToPop.Best.Events[0].UintVal != 20 {
		t.Fatalf("diverged Choice(nil->populated) resync = (div=%v, arm=%d), want (true, 20)",
			divNilToPop, resNilToPop.Best.Events[0].UintVal)
	}

	wtsHigh40 := make([]uint32, 40)
	for i := 8; i < len(wtsHigh40); i++ {
		wtsHigh40[i] = 1
	}
	divPopToNil := false
	resPopToNil := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.ChoiceEvent(39), ir.IntEvent(9)},
		Meta:   []EventMeta{LeafChoiceMeta(wtsHigh40), IntMeta(0, 10, 0)},
	}, Config{Budget: 40}, shrinkAuditOpts{allowMalformedSeed: true, nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		arm, tail := cand.Events[0].UintVal, cand.Events[1].IntVal
		if divPopToNil && arm == 15 {
			t.Fatalf("shrinkChoiceAt continued stale wtsHigh40 armAt mapping (probing arm 15 instead of bare mid) after choiceWeights cleared")
		}
		if !divPopToNil && arm == 23 {
			divPopToNil = true
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.ChoiceEvent(23), ir.IntEvent(0)},
					Meta:   []EventMeta{{}, IntMeta(0, 10, 0)},
				},
			}
		}
		if divPopToNil && arm >= 4 && tail == 0 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if !divPopToNil || resPopToNil.Best.Events[0].UintVal != 4 {
		t.Fatalf("diverged Choice(populated->nil) resync = (div=%v, arm=%d), want (true, 4)",
			divPopToNil, resPopToNil.Best.Events[0].UintVal)
	}

	resDivChoiceKind := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.BoolEvent(false), ir.ChoiceEvent(32)},
		Meta:   []EventMeta{{}, LeafChoiceMeta(wts40)},
	}, Config{Budget: 20}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if len(cand.Events) == 2 && cand.Events[1].Kind == ir.EvChoice && cand.Events[1].UintVal == 16 {
			return EvalResult{
				Accepted: true,
				Recorded: bareAlignedTape(ir.BoolEvent(false)),
			}
		}
		return EvalResult{}
	})
	if len(resDivChoiceKind.Best.Events) != 1 || resDivChoiceKind.Best.Events[0].Kind != ir.EvBool {
		t.Fatalf("diverged Choice(>12) kind/len collapse = %+v, want [Bool(false)]",
			resDivChoiceKind.Best.Events)
	}

	// 4. Empty UnitOp-style SpanBranch Choice shrinking (arm 3 -> arm 1 when arm 0 passes,
	//    exercising deadBranchBodyRange bodyStart == bodyEnd and shrinkChoiceAt <= 12 k > 0):
	unitOpChoice := Tape{
		Events: []ir.Event{
			ir.ChoiceEvent(3),
			ir.PushSpanEvent(ir.SpanBranch, "3"),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{ChoiceMeta([]uint32{1, 1, 1, 1}), {}, {}},
	}
	resUnitOp := checkedShrink(t, unitOpChoice, Config{Budget: 20}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: cand.Events[0].UintVal == 1 || cand.Events[0].UintVal == 3}
	})
	if resUnitOp.Best.Events[0].UintVal != 1 {
		t.Fatalf("empty-SpanBranch Choice(3->1) got %d, want 1", resUnitOp.Best.Events[0].UintVal)
	}

	// 5. Mid-sweep Fine unlocking: bisecting slot 0 Int(10 -> 5) in shrinkPrimitivesFine
	//    unlocks direct target 0 / +0.0 / arm 0 on trailing Uint, Float64, and Choice(>12) slots
	//    within the same shrinkPrimitivesFine pass!
	fineUnlockSeed := Tape{
		Events: []ir.Event{
			ir.IntEvent(10),
			ir.UintEvent(40),
			ir.Float64Event(12.5),
			ir.ChoiceEvent(30),
		},
		Meta: []EventMeta{
			IntMeta(0, 20, 0),
			UintMeta(0, 50, 0),
			FloatMeta(0, lo64, hi64),
			LeafChoiceMeta(wts40),
		},
	}
	resFineUnlock := checkedShrink(t, fineUnlockSeed, Config{Budget: 40}, func(cand Tape) EvalResult {
		i0 := cand.Events[0].IntVal
		u1 := cand.Events[1].UintVal
		f2 := math.Float64frombits(cand.Events[2].UintVal)
		c3 := cand.Events[3].UintVal
		if i0 == 5 {
			return EvalResult{Accepted: true}
		}
		if i0 > 5 && u1 >= 20 && f2 >= 4.0 && c3 >= 15 {
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	if resFineUnlock.Best.Events[0].IntVal != 5 ||
		resFineUnlock.Best.Events[1].UintVal != 0 ||
		math.Float64frombits(resFineUnlock.Best.Events[2].UintVal) != 0 ||
		resFineUnlock.Best.Events[3].UintVal != 0 {
		t.Fatalf("mid-sweep Fine target unlock got %+v", resFineUnlock.Best.Events)
	}

	// 6. Partial-inversion fallback after rejected 1-trial full-sort probe across EvBytes,
	//    EvRunes, and diverged SwapRanges in SpanCollection:
	//    On "cba" with distinct required characters {a,b,c} AND at least 1 inversion (s != "abc"),
	//    full-sort "abc" is rejected in 1 trial, and adjacent swaps step "cba" -> "bca" -> "bac"!
	isNonSortedPermABC := func(s string) bool {
		if len(s) != 3 || s == "abc" {
			return false
		}
		var mask uint8
		for i := range 3 {
			if s[i] < 'a' || s[i] > 'c' {
				return false
			}
			mask |= 1 << (s[i] - 'a')
		}
		return mask == 0b111
	}
	for _, ad := range seqTestAdapters() {
		resPartialSwap := checkedShrink(t, Tape{
			Events: []ir.Event{ad.mkEv("cba")},
			Meta:   []EventMeta{ad.rangeMeta(3, 3, 'a', 'c')},
		}, Config{Budget: 40}, func(cand Tape) EvalResult {
			return EvalResult{Accepted: isNonSortedPermABC(ad.readStr(cand.Events[0]))}
		})
		if ad.readStr(resPartialSwap.Best.Events[0]) != "bac" {
			t.Fatalf("%s partial-inversion swap fallback = %q, want \"bac\"", ad.name, ad.readStr(resPartialSwap.Best.Events[0]))
		}
	}

	// Diverged SwapRanges resyncCollectionNodeAndElems in SpanCollection after full-sort is rejected:
	divSwapCol := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.PushSpanEvent(ir.SpanDraw, "c"), ir.PopSpanEvent(), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.PushSpanEvent(ir.SpanDraw, "b"), ir.PopSpanEvent(), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.PushSpanEvent(ir.SpanDraw, "a"), ir.PopSpanEvent(), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.IntEvent(9),
		},
		Meta: append(append([]EventMeta{CollectionMeta(true)}, make([]EventMeta, 13)...), IntMeta(9, 9, 9)),
	}
	divSwapFired := false
	resDivColSwap := checkedShrinkOpts(t, divSwapCol, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		t0, t1, t2 := cand.Events[2].Tag, cand.Events[6].Tag, cand.Events[10].Tag
		order := t0 + t1 + t2
		if !isNonSortedPermABC(order) {
			return EvalResult{}
		}
		if !divSwapFired && order == "bca" {
			divSwapFired = true
			rec := cand.Clone()
			rec.Events[14] = ir.IntEvent(5)
			rec.Meta[14] = IntMeta(5, 9, 5)
			return EvalResult{Accepted: true, Recorded: rec}
		}
		return EvalResult{Accepted: true, Recorded: cand}
	})
	if !divSwapFired || resDivColSwap.Best.Events[2].Tag+resDivColSwap.Best.Events[6].Tag+resDivColSwap.Best.Events[10].Tag != "bac" {
		t.Fatalf("diverged SpanCollection swap fallback failed: div=%v best=%+v", divSwapFired, resDivColSwap.Best.Events)
	}

	// 7. Multi-group divergence guards in shrinkOrderedScalarGroup and shrinkFloatGroup when Coarse Step 5
	//    rejects individual 0/+0.0 probes and group 1's coupled shrink mutates group 2's slots:
	divUintGroups := Tape{
		Events: []ir.Event{
			ir.UintEvent(8), ir.UintEvent(8),
			ir.UintEvent(6), ir.UintEvent(6),
		},
		Meta: []EventMeta{
			UintMeta(0, 10, 0), UintMeta(0, 10, 0),
			UintMeta(0, 10, 0), UintMeta(0, 10, 0),
		},
	}
	resDivUG := checkedShrinkOpts(t, divUintGroups, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if cand.Events[0].Kind == ir.EvUint && cand.Events[0].UintVal == 4 && cand.Events[1].UintVal == 4 {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.UintEvent(4), ir.UintEvent(4), ir.BoolEvent(false), ir.BoolEvent(false)},
					Meta:   []EventMeta{UintMeta(0, 10, 0), UintMeta(0, 10, 0), {}, {}},
				},
			}
		}
		return EvalResult{}
	})
	if resDivUG.Best.Events[2].Kind != ir.EvBool {
		t.Fatalf("shrinkOrderedScalarGroup multi-group kind-change guard failed: %+v", resDivUG.Best.Events)
	}

	divFloatGroups := Tape{
		Events: []ir.Event{
			ir.Float64Event(8.0), ir.Float64Event(8.0),
			ir.Float64Event(6.0), ir.Float64Event(6.0),
			ir.Float64Event(4.0), ir.Float64Event(4.0),
		},
		Meta: []EventMeta{
			FloatMeta(0, lo64, hi64), FloatMeta(0, lo64, hi64),
			FloatMeta(0, lo64, hi64), FloatMeta(0, lo64, hi64),
			FloatMeta(0, lo64, hi64), FloatMeta(0, lo64, hi64),
		},
	}
	fgDiverged := false
	resDivFG := checkedShrinkOpts(t, divFloatGroups, Config{Budget: 120}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if !fgDiverged &&
			cand.Events[0].Kind == ir.EvFloat64 &&
			cand.Events[0].UintVal == cand.Events[1].UintVal &&
			math.Float64frombits(cand.Events[0].UintVal) < 8.0 &&
			math.Float64frombits(cand.Events[0].UintVal) > 0 {
			fgDiverged = true
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{
						cand.Events[0], cand.Events[1],
						ir.BoolEvent(false), ir.BoolEvent(false),
						ir.Float64Event(4.0), ir.Float64Event(2.0),
					},
					Meta: []EventMeta{
						FloatMeta(0, lo64, hi64), FloatMeta(0, lo64, hi64),
						{}, {},
						FloatMeta(0, lo64, hi64), FloatMeta(0, lo64, hi64),
					},
				},
			}
		}
		return EvalResult{}
	})
	if resDivFG.Best.Events[2].Kind != ir.EvBool {
		t.Fatalf("shrinkFloatGroup multi-group divergence guard failed: %+v", resDivFG.Best.Events)
	}
}

func TestReplayCursorResetShrinkIndexAndTargetElitePrecheckContracts(t *testing.T) {
	// 1. ReplayCursor.Reset allocates 0 objects across small, unbalanced, and pre-grown large tapes.
	smallEvs := []ir.Event{
		ir.PushSpanEvent(ir.SpanDraw, "x"),
		ir.IntEvent(42),
		ir.PopSpanEvent(),
	}
	largeEvs := make([]ir.Event, 0, 120)
	for i := range 40 {
		largeEvs = append(largeEvs,
			ir.PushSpanEvent(ir.SpanElement, ""),
			ir.IntEvent(int64(i)),
			ir.PopSpanEvent(),
		)
	}
	unbalEvs := []ir.Event{ir.PopSpanEvent()}

	var cur ReplayCursor
	cur.Reset(largeEvs) // grow closeAt once to cap >= 120
	var replaySink int64
	if allocs := testing.AllocsPerRun(100, func() {
		cur.Reset(smallEvs)
		cur.EnterSpan(ir.SpanDraw, "x")
		replaySink ^= cur.Int(0, 100, 0)
		cur.PopSpan()
		cur.Reset(unbalEvs)
		if cur.IsActive() {
			t.Fatal("unbalanced Reset left root active")
		}
		cur.Reset(largeEvs)
		cur.EnterSpan(ir.SpanElement, "")
		replaySink ^= cur.Int(0, 100, 0)
		cur.PopSpan()
	}); allocs != 0 {
		t.Fatalf("ReplayCursor.Reset reuse allocated %.2f objects/run (sink=%d), want 0", allocs, replaySink)
	}

	// 2. syncBestIndex totality: out-of-range enclosingOwnedSelectionEnd indices, open selection spans,
	//    and symmetric nested selection spans (PermSlice inside Subslice and Subslice inside PermSlice).
	nestedSel := shrinkState{
		best: Tape{
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanSubslice, ""),
				ir.PushSpanEvent(ir.SpanPermSlice, ""),
				ir.IntEvent(5),
				ir.PopSpanEvent(),
				ir.PopSpanEvent(),
				ir.IntEvent(9),
			},
			Meta: []EventMeta{
				SubsliceMeta(4, 1, 2),
				PermSliceMeta(3, 1, 1),
				IntMeta(0, 10, 0),
				{},
				{},
				IntMeta(0, 10, 0),
			},
		},
	}
	if _, ok := nestedSel.enclosingOwnedSelectionEnd(-1); ok {
		t.Fatal("enclosingOwnedSelectionEnd(-1) returned ok=true")
	}
	if _, ok := nestedSel.enclosingOwnedSelectionEnd(6); ok {
		t.Fatal("enclosingOwnedSelectionEnd(len) returned ok=true")
	}
	for idx := range 5 {
		if endIdx, ok := nestedSel.enclosingOwnedSelectionEnd(idx); !ok || endIdx != 4 {
			t.Fatalf("nested enclosingOwnedSelectionEnd(%d) = (%d, %v), want (4, true)", idx, endIdx, ok)
		}
	}
	if _, ok := nestedSel.enclosingOwnedSelectionEnd(5); ok {
		t.Fatal("enclosingOwnedSelectionEnd(5) outside selection returned ok=true")
	}
	if !nestedSel.hasPermSlice {
		t.Fatal("syncBestIndex missed nested PermSliceMeta for hasPermSlice")
	}
	if mn1, mx1, tg1 := nestedSel.bestIntDomain(2); mn1 != 0 || mx1 != 2 || tg1 != 0 {
		t.Fatalf("nested bestIntDomain(2) = (%d, %d, %d), want (0, 2, 0)", mn1, mx1, tg1)
	}

	nestedSubInPerm := shrinkState{
		best: Tape{
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanPermSlice, ""),
				ir.PushSpanEvent(ir.SpanSubslice, ""),
				ir.IntEvent(2),
				ir.PopSpanEvent(),
				ir.IntEvent(7),
				ir.PopSpanEvent(),
				ir.IntEvent(9),
			},
			Meta: []EventMeta{
				PermSliceMeta(4, 1, 2),
				SubsliceMeta(3, 1, 1),
				IntMeta(0, 10, 0),
				{},
				IntMeta(0, 10, 0),
				{},
				IntMeta(0, 10, 0),
			},
		},
	}
	for idx := range 6 {
		if endIdx, ok := nestedSubInPerm.enclosingOwnedSelectionEnd(idx); !ok || endIdx != 5 {
			t.Fatalf("nestedSubInPerm enclosingOwnedSelectionEnd(%d) = (%d, %v), want (5, true)", idx, endIdx, ok)
		}
	}
	if _, ok := nestedSubInPerm.enclosingOwnedSelectionEnd(6); ok {
		t.Fatal("nestedSubInPerm enclosingOwnedSelectionEnd(6) outside selection returned ok=true")
	}
	if !nestedSubInPerm.hasPermSlice {
		t.Fatal("syncBestIndex missed outer PermSliceMeta for hasPermSlice")
	}

	openSub := shrinkState{
		best: Tape{
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanSubslice, ""),
				ir.BoolEvent(false),
			},
			Meta: []EventMeta{SubsliceMeta(3, 1, 1), {}},
		},
	}
	if endIdx, ok := openSub.ownedSelectionEndAt(0); !ok || endIdx != 1 {
		t.Fatalf("open ownedSelectionEndAt(0) = (%d, %v), want (1, true)", endIdx, ok)
	}
	if endIdx, ok := openSub.enclosingOwnedSelectionEnd(1); !ok || endIdx != 1 {
		t.Fatalf("open enclosingOwnedSelectionEnd(1) = (%d, %v), want (1, true)", endIdx, ok)
	}
	openSubSingle := shrinkState{
		best: Tape{
			Events: []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, "")},
			Meta:   []EventMeta{SubsliceMeta(3, 1, 1)},
		},
	}
	if endIdx, ok := openSubSingle.enclosingOwnedSelectionEnd(0); !ok || endIdx != 0 {
		t.Fatalf("1-event open enclosingOwnedSelectionEnd(0) = (%d, %v), want (0, true)", endIdx, ok)
	}

	// 3. Ownership isolation across initial, eval argument, Recorded return, OnAccept callback, and Result.Best.
	initAlias := Tape{
		Events: []ir.Event{ir.BytesEvent([]byte{9, 9, 9})},
		Meta:   []EventMeta{BytesMeta(1, 3, nil)},
	}
	var acceptedSnapshots []Tape
	resAlias := Shrink(initAlias, Config{
		Budget: 30,
		OnAccept: func(acc Tape) {
			acceptedSnapshots = append(acceptedSnapshots, acc.Clone())
			acc.Events[0].BytesVal[0] = 0xEE
			acc.Events[0] = ir.BytesEvent([]byte{0xFF})
		},
	}, func(cand Tape) EvalResult {
		ok := len(cand.Events[0].BytesVal) >= 1 && cand.Events[0].BytesVal[0] >= 4
		rec := cand.Clone()
		cand.Events[0].BytesVal[0] = 0xDD
		if !ok {
			return EvalResult{}
		}
		res := EvalResult{Accepted: true, Recorded: rec}
		return res
	})
	initAlias.Events[0].BytesVal[0] = 0xAA
	if len(resAlias.Best.Events[0].BytesVal) != 1 || resAlias.Best.Events[0].BytesVal[0] != 4 {
		t.Fatalf("Shrink ownership aliasing corrupted Result.Best: %v", resAlias.Best.Events[0].BytesVal)
	}
	resAlias.Best.Events[0].BytesVal[0] = 0xBB
	if len(acceptedSnapshots) == 0 || acceptedSnapshots[len(acceptedSnapshots)-1].Events[0].BytesVal[0] != 4 {
		t.Fatalf("Result.Best mutation aliased OnAccept snapshot: %+v", acceptedSnapshots)
	}

	// 4. TargetScheduler.RecordTrial lazy cloning, worst-elite O(1) precheck tie-breaking,
	//    duplicate-digest score updates, and >8 label stack-buffer spillover.
	ts := NewTargetScheduler(TargetConfig{ArchiveK: 3})
	tRng := rand.New(rand.NewPCG(42, 99))
	makeBytesTape := func(tag byte, extraInts int) Tape {
		payload := make([]byte, 256)
		payload[0] = tag
		evs := make([]ir.Event, 0, 1+extraInts)
		meta := make([]EventMeta, 0, 1+extraInts)
		evs = append(evs, ir.BytesEvent(payload))
		meta = append(meta, BytesMeta(256, 256, nil))
		for i := range extraInts {
			evs = append(evs, ir.IntEvent(int64(i+1)))
			meta = append(meta, IntMeta(0, 100, 0))
		}
		return Tape{Events: evs, Meta: meta}
	}

	t30 := makeBytesTape(1, 3) // len == 4, score +Inf (makes AcceptAnneal deterministic false on finite scores)
	t20 := makeBytesTape(2, 3) // len == 4, score 20
	t10 := makeBytesTape(3, 3) // len == 4, score 10
	ts.RecordTrial(tRng, 100, 100, t30, map[string]float64{"m": math.Inf(1)})
	ts.RecordTrial(tRng, 100, 100, t20, map[string]float64{"m": 20.0})
	ts.RecordTrial(tRng, 100, 100, t10, map[string]float64{"m": 10.0})

	// Duplicate digest with lower/equal score does not demote or duplicate.
	ts.RecordTrial(tRng, 100, 100, t20, map[string]float64{"m": 15.0})
	ts.RecordTrial(tRng, 100, 100, t20, map[string]float64{"m": 20.0})
	// Duplicate digest with strictly higher score promotes t10 above t20 -> elites become (+Inf,len4), (25,len4), (20,len4).
	ts.RecordTrial(tRng, 100, 100, t10, map[string]float64{"m": 25.0})
	elites := ts.Elites("m")
	if len(elites) != 3 || !math.IsInf(elites[0].Score, 1) || elites[1].Score != 25.0 || elites[2].Score != 20.0 {
		t.Fatalf("duplicate-digest elite promotion mismatch: %+v", elites)
	}

	// Worse score (-1000 < 20), equal score + longer tape (20, len=5 > 4), and equal score + equal length (20, len=4)
	// must all be rejected by the worst-elite precheck without entering elites, and repeated rejected trials
	// (including exact tie on score and length) must perform 0 heap allocations.
	tLow := makeBytesTape(4, 0)      // len == 1, score -1000
	tTieLong := makeBytesTape(5, 4)  // len == 5 > 4, score 20
	tTieEqual := makeBytesTape(6, 3) // len == 4 == 4, score 20
	lowScores := map[string]float64{"m": -1000.0}
	tieLongScores := map[string]float64{"m": 20.0}
	tieEqScores := map[string]float64{"m": 20.0}
	ts.RecordTrial(tRng, 100, 100, tLow, lowScores)
	ts.RecordTrial(tRng, 100, 100, tTieLong, tieLongScores)
	ts.RecordTrial(tRng, 100, 100, tTieEqual, tieEqScores)
	if allocs := testing.AllocsPerRun(100, func() {
		ts.RecordTrial(tRng, 100, 100, tLow, lowScores)
		ts.RecordTrial(tRng, 100, 100, tTieLong, tieLongScores)
		ts.RecordTrial(tRng, 100, 100, tTieEqual, tieEqScores)
	}); allocs != 0 {
		t.Fatalf("rejected worst-elite RecordTrial calls allocated %.2f objects/run, want 0", allocs)
	}
	elitesAfterRej := ts.Elites("m")
	if len(elitesAfterRej) != 3 ||
		elitesAfterRej[2].Score != 20.0 ||
		elitesAfterRej[2].Tape.Events[0].BytesVal[0] != 2 {
		t.Fatalf("worst-elite precheck accepted worse/tied-length candidate: tag=%d score=%v",
			elitesAfterRej[2].Tape.Events[0].BytesVal[0], elitesAfterRej[2].Score)
	}

	// Equal score + strictly shorter tape (20, len=2 < 4) MUST displace worst elite (20, len=4).
	tTieShort := makeBytesTape(7, 1) // len == 2 < 4, score 20
	ts.RecordTrial(tRng, 100, 100, tTieShort, map[string]float64{"m": 20.0})
	elitesShort := ts.Elites("m")
	if elitesShort[2].Score != 20.0 || len(elitesShort[2].Tape.Events) != 2 || elitesShort[2].Tape.Events[0].BytesVal[0] != 7 {
		t.Fatalf("shorter equal-score candidate failed to displace worst elite: len=%d tag=%d",
			len(elitesShort[2].Tape.Events), elitesShort[2].Tape.Events[0].BytesVal[0])
	}

	// Strictly higher score with longer tape (22 > 20, len=6 > 2) MUST displace worst elite (20, len=2).
	tHigherLong := makeBytesTape(8, 5) // len == 6, score 22
	ts.RecordTrial(tRng, 100, 100, tHigherLong, map[string]float64{"m": 22.0})
	elitesHigher := ts.Elites("m")
	if elitesHigher[2].Score != 22.0 || elitesHigher[2].Tape.Events[0].BytesVal[0] != 8 {
		t.Fatalf("higher-score candidate failed to displace worst elite: score=%v tag=%d",
			elitesHigher[2].Score, elitesHigher[2].Tape.Events[0].BytesVal[0])
	}

	// >8 labels in one RecordTrial call exercises labelBuf spillover cleanly.
	manyLabels := make(map[string]float64, 12)
	for i := range 12 {
		manyLabels[string(rune('a'+i))] = float64(i)
	}
	tsMany := NewTargetScheduler(TargetConfig{ArchiveK: 2})
	tsMany.RecordTrial(tRng, 0, 10, tLow, manyLabels)
	if len(tsMany.Labels()) != 12 {
		t.Fatalf("tsMany.Labels() len = %d, want 12", len(tsMany.Labels()))
	}

	// Single-clone memoization in RecordTrial: an improving trial accepted into
	// current and top-K elites across 4 pre-warmed labels performs exact 1
	// tape.Clone() allocation rather than cloning per label or archive slot.
	tsMemo := NewTargetScheduler(TargetConfig{ArchiveK: 2})
	memoScores := map[string]float64{"a": 0, "b": 0, "c": 0, "d": 0}
	var seq int64
	var oneEv [1]ir.Event
	recordImproving := func(base float64) {
		seq++
		oneEv[0] = ir.IntEvent(seq)
		sc := base + float64(seq)
		memoScores["a"] = sc
		memoScores["b"] = sc
		memoScores["c"] = sc
		memoScores["d"] = sc
		tsMemo.RecordTrial(tRng, 10, 100, Tape{Events: oneEv[:]}, memoScores)
	}
	for range 3 {
		recordImproving(0)
	}
	if memoAllocs := testing.AllocsPerRun(20, func() {
		recordImproving(1000)
	}); memoAllocs != 1 {
		t.Fatalf("improving multi-label RecordTrial allocated %.2f objects/run, want 1", memoAllocs)
	}
	wantTop := 1000 + float64(seq)
	bestMemo := tsMemo.BestTargets()
	for _, lbl := range []string{"a", "b", "c", "d"} {
		el := tsMemo.Elites(lbl)
		if bestMemo[lbl] != wantTop || len(el) != 2 || el[0].Score != wantTop || el[0].Tape.Events[0].IntVal != seq {
			t.Fatalf("single-clone multi-label archive mismatch for %q: best=%v elites=%+v", lbl, bestMemo[lbl], el)
		}
	}
}
