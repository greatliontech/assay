package shrink

import (
	"math"
	"slices"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

func TestShrinkEdgeContractsAndZeroMetaMode(t *testing.T) {
	orig := Tape{Events: []ir.Event{ir.IntEvent(42)}}
	if res := Shrink(orig, Config{Budget: 0}, func(Tape) EvalResult { t.Fatal("should not call"); return EvalResult{} }); res.Trials != 0 || res.Best.Events[0].IntVal != 42 {
		t.Fatalf("Budget=0 failed: %+v", res)
	}
	if res := Shrink(orig, Config{Budget: 10}, nil); res.Trials != 0 || res.Best.Events[0].IntVal != 42 {
		t.Fatalf("nil eval failed: %+v", res)
	}

	resNilRec := Shrink(orig, Config{Budget: 50}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: cand.Events[0].IntVal >= 5}
	})
	if resNilRec.Best.Events[0].IntVal != 5 {
		t.Fatalf("nil-Recorded Shrink got %d, want 5", resNilRec.Best.Events[0].IntVal)
	}

	unbal := Tape{Events: []ir.Event{ir.PopSpanEvent(), ir.IntEvent(100)}}
	resUnbal := Shrink(unbal, Config{Budget: 50}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: cand.Events[1].IntVal >= 7}
	})
	if resUnbal.Best.Events[1].IntVal != 7 {
		t.Fatalf("unbalanced tape primitive shrink got %d, want 7", resUnbal.Best.Events[1].IntVal)
	}

	// Wire-decoded Tape with Meta == nil shrinks all 7 primitives cleanly via fallback domains.
	noMeta := Tape{
		Events: []ir.Event{
			ir.BoolEvent(true),
			ir.IntEvent(50),
			ir.UintEvent(60),
			ir.Float32Event(12.5),
			ir.Float64Event(24.5),
			ir.ChoiceEvent(3),
			ir.BytesEvent([]byte{9, 8, 7}),
			ir.RunesEvent("xyz"),
		},
	}
	resNM := Shrink(noMeta, Config{Budget: 500}, func(cand Tape) EvalResult {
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
			SubsliceMeta(0, 0, 0), {},
			BytesMeta(0, 5, nil),
			RunesMeta(0, 5, nil),
		},
	}
	resEmptyCol := Shrink(emptyCol, Config{Budget: 20}, func(cand Tape) EvalResult {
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
	resOpenCol := Shrink(openCol, Config{Budget: 20}, func(cand Tape) EvalResult {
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
	cdB := ir.ByteRangeAlphabet('c', 'd')
	resDisjB := Shrink(Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("aa")), ir.BytesEvent([]byte("aa"))},
		Meta:   []EventMeta{BytesMeta(1, 5, &abB), BytesMeta(1, 5, &cdB)},
	}, Config{Budget: 20}, func(cand Tape) EvalResult {
		if slices.Equal(cand.Events[0].BytesVal, cand.Events[1].BytesVal) {
			t.Fatalf("shrinkCoupledBytes proposed joint candidate on disjoint alphabets: %q", cand.Events[0].BytesVal)
		}
		return EvalResult{}
	})
	if resDisjB.Trials > 20 {
		t.Fatalf("disjoint Bytes exceeded budget: %d", resDisjB.Trials)
	}

	abR := ir.CustomRuneAlphabet("ab")
	cdR := ir.CustomRuneAlphabet("cd")
	resDisjR := Shrink(Tape{
		Events: []ir.Event{ir.RunesEvent("aa"), ir.RunesEvent("aa")},
		Meta:   []EventMeta{RunesMeta(1, 5, &abR), RunesMeta(1, 5, &cdR)},
	}, Config{Budget: 20}, func(cand Tape) EvalResult {
		if cand.Events[0].StrVal == cand.Events[1].StrVal {
			t.Fatalf("shrinkCoupledRunes proposed joint candidate on disjoint alphabets: %q", cand.Events[0].StrVal)
		}
		return EvalResult{}
	})
	if resDisjR.Trials > 20 {
		t.Fatalf("disjoint Runes exceeded budget: %d", resDisjR.Trials)
	}

	resDisjInt := Shrink(Tape{
		Events: []ir.Event{ir.IntEvent(10), ir.IntEvent(10)},
		Meta:   []EventMeta{IntMeta(0, 5, 0), IntMeta(20, 30, 20)},
	}, Config{Budget: 20}, func(cand Tape) EvalResult {
		if cand.Events[0].IntVal == cand.Events[1].IntVal {
			t.Fatalf("shrinkIntGroup proposed joint candidate (%d,%d) on disjoint domains",
				cand.Events[0].IntVal, cand.Events[1].IntVal)
		}
		return EvalResult{}
	})
	if resDisjInt.Best.Events[0].IntVal != 10 {
		t.Fatalf("disjoint Int mutated best unexpectedly")
	}

	resDisjUint := Shrink(Tape{
		Events: []ir.Event{ir.UintEvent(10), ir.UintEvent(10)},
		Meta:   []EventMeta{UintMeta(0, 5, 0), UintMeta(20, 30, 20)},
	}, Config{Budget: 20}, func(cand Tape) EvalResult {
		if cand.Events[0].UintVal == cand.Events[1].UintVal {
			t.Fatalf("shrinkUintGroup proposed joint candidate (%d,%d) on disjoint domains",
				cand.Events[0].UintVal, cand.Events[1].UintVal)
		}
		return EvalResult{}
	})
	if resDisjUint.Best.Events[0].UintVal != 10 {
		t.Fatalf("disjoint Uint mutated best unexpectedly")
	}

	lo1, hi1, _ := ir.Float64RangeBounds(1.0, 2.0, 0)
	lo2, hi2, _ := ir.Float64RangeBounds(10.0, 20.0, 0)
	resDisjF := Shrink(Tape{
		Events: []ir.Event{ir.Float64Event(5.0), ir.Float64Event(5.0)},
		Meta:   []EventMeta{FloatMeta(0, lo1, hi1), FloatMeta(0, lo2, hi2)},
	}, Config{Budget: 20}, func(cand Tape) EvalResult {
		if cand.Events[0].UintVal == cand.Events[1].UintVal {
			t.Fatalf("shrinkFloatGroup proposed joint candidate (%g,%g) on disjoint domains",
				math.Float64frombits(cand.Events[0].UintVal), math.Float64frombits(cand.Events[1].UintVal))
		}
		return EvalResult{}
	})
	if math.Float64frombits(resDisjF.Best.Events[0].UintVal) != 5.0 {
		t.Fatalf("disjoint Float mutated best unexpectedly")
	}

	// Coupled Float with NaN when one member forbids NaN -> rawBitsToRank returns !ok and skips joint move.
	max64, _ := ir.FloatMaxRank(64, 0)
	max64NaN, _ := ir.FloatMaxRank(64, ir.FloatNaN)
	resNaNCoupled := Shrink(Tape{
		Events: []ir.Event{ir.Float64Event(math.NaN()), ir.Float64Event(math.NaN())},
		Meta:   []EventMeta{FloatMeta(0, 0, max64), FloatMeta(ir.FloatNaN, 0, max64NaN)},
	}, Config{Budget: 20}, func(cand Tape) EvalResult {
		if cand.Events[0].UintVal == cand.Events[1].UintVal {
			t.Fatalf("shrinkFloatGroup proposed joint candidate for forbidden NaN")
		}
		return EvalResult{}
	})
	if !math.IsNaN(math.Float64frombits(resNaNCoupled.Best.Events[0].UintVal)) {
		t.Fatalf("forbidden NaN coupled float mutated best unexpectedly")
	}

	// Coupled Float already at shrink target (curR == tgtR) consumes 0 trials.
	resZeroF := Shrink(Tape{
		Events: []ir.Event{ir.Float64Event(0), ir.Float64Event(0)},
		Meta:   []EventMeta{FloatMeta(0, 0, max64), FloatMeta(0, 0, max64)},
	}, Config{Budget: 20}, func(Tape) EvalResult { return EvalResult{} })
	if resZeroF.Trials != 0 {
		t.Fatalf("already-minimal coupled Float consumed %d trials, want 0", resZeroF.Trials)
	}

	// Single Float with recorded NaN while flags forbid NaN clamps to tgtR via eventBitsToClampedRank (0 trials).
	resClampNaN := Shrink(Tape{
		Events: []ir.Event{ir.Float64Event(math.NaN())},
		Meta:   []EventMeta{FloatMeta(0, lo1, hi1)},
	}, Config{Budget: 20}, func(Tape) EvalResult { return EvalResult{} })
	if resClampNaN.Trials != 0 {
		t.Fatalf("out-of-flag NaN clamped to tgtR consumed %d trials, want 0", resClampNaN.Trials)
	}

	// Coupled Uint with singleton b domain (zero headroom on b): shrinkPairDelta skips without modifying b.
	resZeroHead := Shrink(Tape{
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
		res := Shrink(tc, Config{Budget: 20}, func(cand Tape) EvalResult {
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
		res := Shrink(Tape{
			Events: []ir.Event{ir.Float64Event(5.0), ir.Float64Event(5.0), ir.Float64Event(9.0), ir.Float64Event(9.0)},
			Meta:   []EventMeta{FloatMeta(0, 0, max64), FloatMeta(0, 0, max64), FloatMeta(0, 0, max64), FloatMeta(0, 0, max64)},
		}, Config{Budget: 20}, func(cand Tape) EvalResult {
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
		res := Shrink(Tape{
			Events: []ir.Event{ir.BytesEvent([]byte("bb")), ir.BytesEvent([]byte("bb")), ir.BytesEvent([]byte("ba")), ir.BytesEvent([]byte("ba"))},
			Meta:   []EventMeta{BytesMeta(2, 10, &abB), BytesMeta(2, 10, &abB), BytesMeta(2, 10, &abB), BytesMeta(2, 10, &abB)},
		}, Config{Budget: 20}, func(cand Tape) EvalResult {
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
		res := Shrink(Tape{
			Events: []ir.Event{ir.RunesEvent("bb"), ir.RunesEvent("bb"), ir.RunesEvent("ba"), ir.RunesEvent("ba")},
			Meta:   []EventMeta{RunesMeta(2, 10, &abR), RunesMeta(2, 10, &abR), RunesMeta(2, 10, &abR), RunesMeta(2, 10, &abR)},
		}, Config{Budget: 20}, func(cand Tape) EvalResult {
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
		res := Shrink(Tape{
			Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(150)},
			Meta:   []EventMeta{IntMeta(0, 200, 0), IntMeta(0, 200, 0)},
		}, Config{Budget: 30}, func(cand Tape) EvalResult {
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
		res := Shrink(Tape{
			Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(150)},
			Meta:   []EventMeta{IntMeta(0, 200, 0), IntMeta(0, 200, 0)},
		}, Config{Budget: 40}, func(cand Tape) EvalResult {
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
		res := Shrink(Tape{
			Events: []ir.Event{ir.IntEvent(10), ir.IntEvent(30)},
			Meta:   []EventMeta{IntMeta(0, 50, 0), IntMeta(0, 50, 0)},
		}, Config{Budget: 40}, func(cand Tape) EvalResult {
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
		res := Shrink(Tape{
			Events: []ir.Event{ir.Float64Event(10.0)},
			Meta:   []EventMeta{FloatMeta(0, loF, hiF)},
		}, Config{Budget: 30}, func(cand Tape) EvalResult {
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
		res := Shrink(Tape{
			Events: []ir.Event{ir.UintEvent(100)},
			Meta:   []EventMeta{UintMeta(0, 200, 0)},
		}, Config{Budget: 30}, func(cand Tape) EvalResult {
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
		// Initial range [1.0, 20.0] with FloatInf; on accepting 5.0, Recorded switches to 0.0
		// with FloatMeta(0, 0, max64) (already at target +0.0, so Round 2 takes 0 trials and any
		// post-switch eval call can only come from Round 1 ignoring fl != flags).
		loInf, hiInf, _ := ir.Float64RangeBounds(1.0, 20.0, ir.FloatInf)
		switched := false
		res := Shrink(Tape{
			Events: []ir.Event{ir.Float64Event(10.0)},
			Meta:   []EventMeta{FloatMeta(ir.FloatInf, loInf, hiInf)},
		}, Config{Budget: 15}, func(cand Tape) EvalResult {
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
	resBMid := Shrink(Tape{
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
	resRMid := Shrink(Tape{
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
	resNegSingle := Shrink(Tape{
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
	// from 'z' because intermediate values fail; Step 3 element dedup jumps straight to "bb"!).
	resNonMonoB := Shrink(Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("zb"))},
		Meta:   []EventMeta{BytesMeta(2, 2, &azB)},
	}, Config{Budget: 200}, func(cand Tape) EvalResult {
		b := cand.Events[0].BytesVal
		return EvalResult{Accepted: string(b) == "zb" || (len(b) == 2 && b[0] == b[1] && b[0] >= 'b')}
	})
	if string(resNonMonoB.Best.Events[0].BytesVal) != "bb" {
		t.Fatalf("non-monotonic Bytes element dedup produced %q, want \"bb\"", resNonMonoB.Best.Events[0].BytesVal)
	}
	resNonMonoR := Shrink(Tape{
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
		res := Shrink(tc, Config{Budget: 20}, func(cand Tape) EvalResult {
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
	resSameExp := Shrink(Tape{Events: []ir.Event{ir.Float64Event(1.5)}, Meta: []EventMeta{FloatMeta(0, lo1, hi1)}}, Config{Budget: 20}, func(cand Tape) EvalResult {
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
	resOOB := Shrink(Tape{Events: []ir.Event{ir.BytesEvent([]byte("zz")), ir.BytesEvent([]byte("zz"))}, Meta: []EventMeta{BytesMeta(2, 2, &abB), BytesMeta(2, 2, &abB)}}, Config{Budget: 20}, func(cand Tape) EvalResult {
		return EvalResult{}
	})
	if string(resOOB.Best.Events[0].BytesVal) != "zz" || resOOB.Trials > 20 {
		t.Fatalf("out-of-alphabet Bytes reject-only shrink failed: trials=%d", resOOB.Trials)
	}
	// Tier-2 SpanRecursive skip when child already matched Tier-1 (same GenID and Tag, eval always rejects).
	expr1 := buildExprTape(1, 5, 0x99, "pkg.Expr")
	resExpr1 := Shrink(expr1, Config{Budget: 50}, func(cand Tape) EvalResult {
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
	// clampFloatBoundInward full-table white-box check across 32/64 bits (NaN, +/-Inf, +/-subnormals, isMin/!isMin).
	negZ64, _ := ir.FloatNegZeroRank(64, 0)
	posZ64, _ := ir.FloatPosZeroRank(64, 0)
	max64NoSpecial := maxNonNaNRank(64, 0)
	for _, tc := range []struct {
		bits  uint8
		flags ir.FloatFlags
		raw   uint64
		isMin bool
		wantR uint64
		want  bool
	}{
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
		{32, 0, uint64(math.Float32bits(float32(math.Inf(+1)))), false, maxNonNaNRank(32, 0), true},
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
	resInfDisj := Shrink(Tape{
		Events: []ir.Event{ir.Float64Event(5.0), ir.Float64Event(5.0)},
		Meta:   []EventMeta{FloatMeta(0, 0, max64), FloatMeta(ir.FloatInf, max64Inf, max64Inf)},
	}, Config{Budget: 20}, func(cand Tape) EvalResult {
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
		res1 := Shrink(tc, Config{Budget: 1}, func(Tape) EvalResult { return EvalResult{} })
		if res1.Trials != 1 || res1.Best.Digest() != tc.Digest() {
			t.Fatalf("Budget=1 contract violated: trials=%d", res1.Trials)
		}
	}
	// Dynamic tape shortening & type-replacement inside shrinkBytesAt/shrinkRunesAt:
	// (a) Step 2 (first single-element shrink),
	// (b) Step 4 outer loop (replaceAll(old, tgt) on "yyzz" with idx==1 so outer len(b)==0 guard prevents panic on 'z'),
	// (c) Step 4 inner binary-search loop (replaceAll(curVal, nextVal) on "zz" with idx==1 so inner len(b)>0 guard prevents panic).
	for _, tc := range []Tape{
		{Events: []ir.Event{ir.BoolEvent(false), ir.BytesEvent([]byte("zz"))}, Meta: []EventMeta{{}, BytesMeta(2, 10, &azB)}},
		{Events: []ir.Event{ir.BoolEvent(false), ir.RunesEvent("zz")}, Meta: []EventMeta{{}, RunesMeta(2, 10, &u8)}},
	} {
		// (a) Trigger tape shortening in Step 2 (first trial).
		calls := 0
		resStep2 := Shrink(tc, Config{Budget: 20}, func(cand Tape) EvalResult {
			calls++
			if calls == 1 {
				return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}}
			}
			return EvalResult{}
		})
		if len(resStep2.Best.Events) != 1 || resStep2.Best.Events[0].Kind != ir.EvBool {
			t.Fatalf("Step 2 tape shortening did not commit: %+v", resStep2.Best.Events)
		}
	}
	// (b) Step 4 outer loop: idx==1 has "yyzz"; reject Steps 1-3, accept ONLY when "yy" -> "aa" ("aazz")
	//     and return a 1-event tape [Bool(false)] so the second repVal ('z') MUST hit len==0 and NOT panic on Events[1]!
	resBStep4Outer := Shrink(Tape{
		Events: []ir.Event{ir.BoolEvent(false), ir.BytesEvent([]byte("yyzz"))},
		Meta:   []EventMeta{{}, BytesMeta(4, 4, &azB)},
	}, Config{Budget: 200}, func(cand Tape) EvalResult {
		if len(cand.Events) > 1 && cand.Events[1].Kind == ir.EvBytes && string(cand.Events[1].BytesVal) == "aazz" {
			return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}}
		}
		return EvalResult{}
	})
	if len(resBStep4Outer.Best.Events) != 1 || resBStep4Outer.Best.Events[0].Kind != ir.EvBool {
		t.Fatalf("Bytes Step 4 outer shortening did not commit: %+v", resBStep4Outer.Best.Events)
	}
	resRStep4Outer := Shrink(Tape{
		Events: []ir.Event{ir.BoolEvent(false), ir.RunesEvent("yyzz")},
		Meta:   []EventMeta{{}, RunesMeta(4, 4, &u8)},
	}, Config{Budget: 200}, func(cand Tape) EvalResult {
		if len(cand.Events) > 1 && cand.Events[1].Kind == ir.EvRunes && cand.Events[1].StrVal == "aazz" {
			return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}}
		}
		return EvalResult{}
	})
	if len(resRStep4Outer.Best.Events) != 1 || resRStep4Outer.Best.Events[0].Kind != ir.EvBool {
		t.Fatalf("Runes Step 4 outer shortening did not commit: %+v", resRStep4Outer.Best.Events)
	}
	// (c) Step 4 inner binary-search loop: idx==1 has "zz"; reject single-char edits and "aa",
	//     accept first equal-pair binary-search midpoint and return 1-event [Bool(false)] so next inner iter MUST NOT panic!
	resBStep4Inner := Shrink(Tape{
		Events: []ir.Event{ir.BoolEvent(false), ir.BytesEvent([]byte("zz"))},
		Meta:   []EventMeta{{}, BytesMeta(2, 2, &azB)},
	}, Config{Budget: 200}, func(cand Tape) EvalResult {
		if len(cand.Events) > 1 && cand.Events[1].Kind == ir.EvBytes {
			b := cand.Events[1].BytesVal
			if len(b) == 2 && b[0] == b[1] && b[0] > 'a' && b[0] < 'z' {
				return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}}
			}
		}
		return EvalResult{}
	})
	if len(resBStep4Inner.Best.Events) != 1 || resBStep4Inner.Best.Events[0].Kind != ir.EvBool {
		t.Fatalf("Bytes Step 4 inner shortening did not commit: %+v", resBStep4Inner.Best.Events)
	}
	resRStep4Inner := Shrink(Tape{
		Events: []ir.Event{ir.BoolEvent(false), ir.RunesEvent("zz")},
		Meta:   []EventMeta{{}, RunesMeta(2, 2, &u8)},
	}, Config{Budget: 200}, func(cand Tape) EvalResult {
		if len(cand.Events) > 1 && cand.Events[1].Kind == ir.EvRunes {
			rs := []rune(cand.Events[1].StrVal)
			if len(rs) == 2 && rs[0] == rs[1] && rs[0] > 'a' && rs[0] < 'z' {
				return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}}
			}
		}
		return EvalResult{}
	})
	if len(resRStep4Inner.Best.Events) != 1 || resRStep4Inner.Best.Events[0].Kind != ir.EvBool {
		t.Fatalf("Runes Step 4 inner shortening did not commit: %+v", resRStep4Inner.Best.Events)
	}

	// Diverged shrinkRecursiveLifting: reject Recorded expansion >= prevLen, accept < prevLen.
	recLiftInit := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanRecursive, "node"),
			ir.IntEvent(1),
			ir.PushSpanEvent(ir.SpanRecursive, "node"),
			ir.IntEvent(2),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
	}
	liftAttempt := 0
	resLiftDiv := Shrink(recLiftInit, Config{Budget: 10}, func(cand Tape) EvalResult {
		if len(cand.Events) == 3 && cand.Events[0].Kind == ir.EvPushSpan && cand.Events[1].IntVal == 2 {
			liftAttempt++
			return EvalResult{Accepted: true, Recorded: Tape{
				Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanRecursive, "node"),
					ir.IntEvent(0),
					ir.IntEvent(0),
					ir.IntEvent(0),
					ir.IntEvent(2),
					ir.PopSpanEvent(),
				},
			}}
		}
		return EvalResult{}
	})
	if liftAttempt == 0 || len(resLiftDiv.Best.Events) != 6 || resLiftDiv.Best.Events[1].IntVal != 1 {
		t.Fatalf("shrinkRecursiveLifting accepted expanded Recorded tape: attempts=%d best=%+v", liftAttempt, resLiftDiv.Best.Events)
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
	resGapSwap := Shrink(gapCol, Config{Budget: 60}, func(cand Tape) EvalResult {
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
	azFullB := ir.ByteRangeAlphabet('a', 'z')
	azFullR := ir.CustomRuneAlphabet("abcdefghijklmnopqrstuvwxyz")
	resByteInitClamp := Shrink(Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("z"))},
		Meta:   []EventMeta{BytesMeta(1, 1, &azFullB)},
	}, Config{Budget: 30}, func(cand Tape) EvalResult {
		ch := cand.Events[0].BytesVal[0]
		if ch == 'a' {
			return EvalResult{Accepted: true, Recorded: Tape{
				Events: []ir.Event{ir.BytesEvent([]byte("m"))},
				Meta:   []EventMeta{BytesMeta(1, 1, &azFullB)},
			}}
		}
		if ch >= 'f' && ch < 'm' {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if string(resByteInitClamp.Best.Events[0].BytesVal) != "f" {
		t.Fatalf("binarySearchByteInAlpha initial target clamp stopped at %q, want \"f\"", resByteInitClamp.Best.Events[0].BytesVal)
	}

	resRuneInitClamp := Shrink(Tape{
		Events: []ir.Event{ir.RunesEvent("z")},
		Meta:   []EventMeta{RunesMeta(1, 1, &azFullR)},
	}, Config{Budget: 30}, func(cand Tape) EvalResult {
		ch := cand.Events[0].StrVal[0]
		if ch == 'a' {
			return EvalResult{Accepted: true, Recorded: Tape{
				Events: []ir.Event{ir.RunesEvent("m")},
				Meta:   []EventMeta{RunesMeta(1, 1, &azFullR)},
			}}
		}
		if ch >= 'f' && ch < 'm' {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if resRuneInitClamp.Best.Events[0].StrVal != "f" {
		t.Fatalf("binarySearchRuneInAlpha initial target clamp stopped at %q, want \"f\"", resRuneInitClamp.Best.Events[0].StrVal)
	}

	midDivB := false
	resByteMidDrop := Shrink(Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("z"))},
		Meta:   []EventMeta{BytesMeta(1, 1, &azFullB)},
	}, Config{Budget: 30}, func(cand Tape) EvalResult {
		if len(cand.Events) != 1 || cand.Events[0].Kind != ir.EvBytes {
			return EvalResult{}
		}
		ch := cand.Events[0].BytesVal[0]
		if !midDivB && ch > 'a' && ch < 'z' {
			midDivB = true
			narrowB := ir.ByteRangeAlphabet('b', 'z')
			return EvalResult{Accepted: true, Recorded: Tape{
				Events: []ir.Event{ir.BytesEvent([]byte("t"))},
				Meta:   []EventMeta{BytesMeta(1, 1, &narrowB)},
			}}
		}
		if midDivB && ch == 'b' {
			return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}}
		}
		return EvalResult{}
	})
	if resByteMidDrop.Best.Events[0].Kind != ir.EvBool {
		t.Fatalf("binarySearchByteInAlpha post-mid target drop failed: %+v", resByteMidDrop.Best.Events)
	}

	midDivR := false
	resRuneMidDrop := Shrink(Tape{
		Events: []ir.Event{ir.RunesEvent("z")},
		Meta:   []EventMeta{RunesMeta(1, 1, &azFullR)},
	}, Config{Budget: 30}, func(cand Tape) EvalResult {
		if len(cand.Events) != 1 || cand.Events[0].Kind != ir.EvRunes {
			return EvalResult{}
		}
		ch := cand.Events[0].StrVal[0]
		if !midDivR && ch > 'a' && ch < 'z' {
			midDivR = true
			narrowR := ir.CustomRuneAlphabet("bcdefghijklmnopqrstuvwxyz")
			return EvalResult{Accepted: true, Recorded: Tape{
				Events: []ir.Event{ir.RunesEvent("t")},
				Meta:   []EventMeta{RunesMeta(1, 1, &narrowR)},
			}}
		}
		if midDivR && ch == 'b' {
			return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}}
		}
		return EvalResult{}
	})
	if resRuneMidDrop.Best.Events[0].Kind != ir.EvBool {
		t.Fatalf("binarySearchRuneInAlpha post-mid target drop failed: %+v", resRuneMidDrop.Best.Events)
	}

	// Exact-integer bisection ceiling on shrinkFloatAt (1<<24 for float32, 1<<53 for float64):
	// irreducible floats above the active width's exact-integer ceiling MUST NOT waste
	// ~50 integer-bisection trials and starve a trailing shrinkable draw under a tight budget.
	max32, _ := ir.FloatMaxRank(32, 0)
	max64F, _ := ir.FloatMaxRank(64, 0)
	const hi32 = float32(1e15) // > 2^24 (1.67e7) and <= 2^53 (9.007e15)!
	resCeil32 := Shrink(Tape{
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
	resCeil64 := Shrink(Tape{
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
