package shrink

import (
	"math"
	"slices"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

func TestShrinkAdaptiveRecordedDivergenceContracts(t *testing.T) {
	max64, _ := ir.FloatMaxRank(64, 0)
	abB := ir.ByteRangeAlphabet('a', 'b')
	abR := ir.CustomRuneAlphabet("ab")
	_, _, _ = max64, abB, abR
	{
		// Coupled Int/Uint/Float dynamic Recorded narrowing on member 1 prevents stepping outside narrowed domain.
		narrowedI := false
		resCI := Shrink(Tape{
			Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(100)},
			Meta:   []EventMeta{IntMeta(0, 200, 0), IntMeta(0, 200, 0)},
		}, Config{Budget: 30}, func(cand Tape) EvalResult {
			a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
			if narrowedI && a == b && a < 50 {
				t.Fatalf("shrinkIntGroup stepped below narrowed member-1 min 50: (%d,%d)", a, b)
			}
			if !narrowedI && a == 50 && b == 50 {
				narrowedI = true
				rec := cand.Clone()
				rec.Meta[1] = IntMeta(50, 200, 50)
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if !narrowedI || resCI.Best.Events[0].IntVal != 50 {
			t.Fatalf("narrowed shrinkIntGroup got %d", resCI.Best.Events[0].IntVal)
		}

		narrowedU := false
		resCU := Shrink(Tape{
			Events: []ir.Event{ir.UintEvent(100), ir.UintEvent(100)},
			Meta:   []EventMeta{UintMeta(0, 200, 0), UintMeta(0, 200, 0)},
		}, Config{Budget: 30}, func(cand Tape) EvalResult {
			a, b := cand.Events[0].UintVal, cand.Events[1].UintVal
			if narrowedU && a == b && a < 50 {
				t.Fatalf("shrinkUintGroup stepped below narrowed member-1 min 50: (%d,%d)", a, b)
			}
			if !narrowedU && a == 50 && b == 50 {
				narrowedU = true
				rec := cand.Clone()
				rec.Meta[1] = UintMeta(50, 200, 50)
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if !narrowedU || resCU.Best.Events[0].UintVal != 50 {
			t.Fatalf("narrowed shrinkUintGroup got %d", resCU.Best.Events[0].UintVal)
		}

		loF0, hiF0, _ := ir.Float64RangeBounds(0.0, 20.0, 0)
		narrowedF := false
		var narrowedFloor float64
		resCF := Shrink(Tape{
			Events: []ir.Event{ir.Float64Event(10.0), ir.Float64Event(10.0)},
			Meta:   []EventMeta{FloatMeta(0, loF0, hiF0), FloatMeta(0, loF0, hiF0)},
		}, Config{Budget: 30}, func(cand Tape) EvalResult {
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

		// Coupled Bytes dynamic Recorded narrowing (minLen + byteAlpha during shrinkSliceLen and element BS, plus empty intersection).
		azAll := ir.ByteRangeAlphabet('a', 'z')
		mzSub := ir.ByteRangeAlphabet('m', 'z')
		jzSub := ir.ByteRangeAlphabet('j', 'z')
		abDisjoint := ir.ByteRangeAlphabet('a', 'b')
		narrowedB := false
		resCB := Shrink(Tape{
			Events: []ir.Event{ir.BytesEvent([]byte("wxyz")), ir.BytesEvent([]byte("wxyz"))},
			Meta:   []EventMeta{BytesMeta(1, 10, &azAll), BytesMeta(1, 10, &azAll)},
		}, Config{Budget: 80}, func(cand Tape) EvalResult {
			b0, b1 := cand.Events[0].BytesVal, cand.Events[1].BytesVal
			if !slices.Equal(b0, b1) {
				return EvalResult{}
			}
			if narrowedB {
				if len(b0) < 2 {
					t.Fatalf("shrinkCoupledBytes stepped below narrowed minLen=2: %q", b0)
				}
				for _, ch := range b0 {
					if !mzSub.Contains(ch) {
						t.Fatalf("shrinkCoupledBytes proposed out-of-narrowed-alphabet byte %q in %q", ch, b0)
					}
				}
			}
			if len(b0) >= 2 && b0[0] >= 'm' && b0[1] >= 'm' {
				rec := cand.Clone()
				if len(b0) <= 2 {
					narrowedB = true
					rec.Meta[1] = BytesMeta(2, 10, &mzSub)
				}
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if !narrowedB || string(resCB.Best.Events[0].BytesVal) != "mm" {
			t.Fatalf("narrowed shrinkCoupledBytes failed: narrowed=%v best=%q, want \"mm\"", narrowedB, resCB.Best.Events[0].BytesVal)
		}

		// Coupled Bytes mid-element-BS alphabet narrowing (both hitting new target 'j', continuing BS in narrowed alphabet, and empty intersection).
		for _, mode := range []int{0, 1, 2, 3} {
			narrowedMid := false
			resCBM := Shrink(Tape{
				Events: []ir.Event{ir.BytesEvent([]byte("zz")), ir.BytesEvent([]byte("zz"))},
				Meta:   []EventMeta{BytesMeta(2, 2, &azAll), BytesMeta(2, 2, &azAll)},
			}, Config{Budget: 80}, func(cand Tape) EvalResult {
				b0, b1 := cand.Events[0].BytesVal, cand.Events[1].BytesVal
				if !slices.Equal(b0, b1) || len(b0) != 2 {
					return EvalResult{}
				}
				switch mode {
				case 0: // Narrow to m..z on accepting 'm' -> nextIdx == 0 break.
					if narrowedMid && b0[0] < 'm' {
						t.Fatalf("shrinkCoupledBytes BS mode 0 proposed %q < 'm'", b0[0])
					}
					if b0[0] >= 'm' {
						rec := cand.Clone()
						if b0[0] < 'z' {
							narrowedMid = true
							rec.Meta[1] = BytesMeta(2, 2, &mzSub)
						}
						return EvalResult{Accepted: true, Recorded: rec}
					}
				case 1: // Narrow to j..z on accepting 'm' -> new target 'j' accepted (break).
					if narrowedMid && b0[0] < 'j' {
						t.Fatalf("shrinkCoupledBytes BS mode 1 proposed %q < 'j'", b0[0])
					}
					if b0[0] >= 'j' && (narrowedMid || b0[0] >= 'm') {
						rec := cand.Clone()
						if b0[0] < 'z' {
							narrowedMid = true
							rec.Meta[1] = BytesMeta(2, 2, &jzSub)
						}
						return EvalResult{Accepted: true, Recorded: rec}
					}
				case 2: // Narrow to j..z on accepting 'm' -> reject 'j', continue BS to 'k'.
					if narrowedMid && b0[0] < 'j' {
						t.Fatalf("shrinkCoupledBytes BS mode 2 proposed %q < 'j'", b0[0])
					}
					if b0[0] >= 'k' && (narrowedMid || b0[0] >= 'm') {
						rec := cand.Clone()
						if b0[0] < 'z' {
							narrowedMid = true
							rec.Meta[1] = BytesMeta(2, 2, &jzSub)
						}
						return EvalResult{Accepted: true, Recorded: rec}
					}
				case 3: // Narrow to disjoint a..b vs m..z -> empty intersection stops cleanly (b = nil -> i >= len(b)).
					if b0[0] >= 'm' && b0[0] < 'z' {
						rec := cand.Clone()
						rec.Meta[0] = BytesMeta(2, 2, &mzSub)
						rec.Meta[1] = BytesMeta(2, 2, &abDisjoint)
						return EvalResult{Accepted: true, Recorded: rec}
					}
				}
				return EvalResult{}
			})
			switch mode {
			case 0:
				if !narrowedMid || resCBM.Best.Events[0].BytesVal[0] != 'm' {
					t.Fatalf("coupledBytes BS mode 0 got %q", resCBM.Best.Events[0].BytesVal)
				}
			case 1:
				if !narrowedMid || resCBM.Best.Events[0].BytesVal[0] != 'j' {
					t.Fatalf("coupledBytes BS mode 1 got %q", resCBM.Best.Events[0].BytesVal)
				}
			case 2:
				if !narrowedMid || resCBM.Best.Events[0].BytesVal[0] != 'k' {
					t.Fatalf("coupledBytes BS mode 2 got %q", resCBM.Best.Events[0].BytesVal)
				}
			case 3:
				if resCBM.Best.Events[0].BytesVal[0] >= 'z' {
					t.Fatalf("coupledBytes BS mode 3 did not accept transition: %q", resCBM.Best.Events[0].BytesVal)
				}
			}
		}

		// Coupled Runes dynamic Recorded narrowing (minLen + runeAlpha during shrinkSliceLen and binarySearchRuneInAlpha).
		azR := ir.CustomRuneAlphabet("abcdefghijklmnopqrstuvwxyz")
		mzR := ir.CustomRuneAlphabet("mnopqrstuvwxyz")
		jzR := ir.CustomRuneAlphabet("jklmnopqrstuvwxyz")
		abR := ir.CustomRuneAlphabet("ab")
		narrowedR := false
		resCR := Shrink(Tape{
			Events: []ir.Event{ir.RunesEvent("wxyz"), ir.RunesEvent("wxyz")},
			Meta:   []EventMeta{RunesMeta(1, 10, &azR), RunesMeta(1, 10, &azR)},
		}, Config{Budget: 80}, func(cand Tape) EvalResult {
			s0, s1 := cand.Events[0].StrVal, cand.Events[1].StrVal
			if s0 != s1 {
				return EvalResult{}
			}
			rs := []rune(s0)
			if narrowedR {
				if len(rs) < 2 {
					t.Fatalf("shrinkCoupledRunes stepped below narrowed minLen=2: %q", s0)
				}
				for _, ch := range rs {
					if !mzR.Contains(ch) {
						t.Fatalf("shrinkCoupledRunes proposed out-of-narrowed-alphabet rune %q in %q", ch, s0)
					}
				}
			}
			if len(rs) >= 2 && rs[0] >= 'm' && rs[1] >= 'm' {
				rec := cand.Clone()
				if len(rs) <= 2 {
					narrowedR = true
					rec.Meta[1] = RunesMeta(2, 10, &mzR)
				}
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if !narrowedR || resCR.Best.Events[0].StrVal != "mm" {
			t.Fatalf("narrowed shrinkCoupledRunes failed: narrowed=%v best=%q, want \"mm\"", narrowedR, resCR.Best.Events[0].StrVal)
		}

		for _, mode := range []int{0, 1, 2, 3} {
			narrowedMid := false
			resCRM := Shrink(Tape{
				Events: []ir.Event{ir.RunesEvent("zz"), ir.RunesEvent("zz")},
				Meta:   []EventMeta{RunesMeta(2, 2, &azR), RunesMeta(2, 2, &azR)},
			}, Config{Budget: 80}, func(cand Tape) EvalResult {
				s0, s1 := cand.Events[0].StrVal, cand.Events[1].StrVal
				if s0 != s1 || len(s0) != 2 {
					return EvalResult{}
				}
				c0 := rune(s0[0])
				switch mode {
				case 0: // Narrow to m..z on accepting 'm' -> nextCurIdx == nextTgtIdx break.
					if narrowedMid && c0 < 'm' {
						t.Fatalf("shrinkCoupledRunes BS mode 0 proposed %q < 'm'", c0)
					}
					if c0 >= 'm' {
						rec := cand.Clone()
						if c0 < 'z' {
							narrowedMid = true
							rec.Meta[1] = RunesMeta(2, 2, &mzR)
						}
						return EvalResult{Accepted: true, Recorded: rec}
					}
				case 1: // Narrow to j..z on accepting 'm' -> new target 'j' accepted (break).
					if narrowedMid && c0 < 'j' {
						t.Fatalf("shrinkCoupledRunes BS mode 1 proposed %q < 'j'", c0)
					}
					if c0 >= 'j' && (narrowedMid || c0 >= 'm') {
						rec := cand.Clone()
						if c0 < 'z' {
							narrowedMid = true
							rec.Meta[1] = RunesMeta(2, 2, &jzR)
						}
						return EvalResult{Accepted: true, Recorded: rec}
					}
				case 2: // Narrow to j..z on accepting 'm' -> reject 'j', continue BS to 'k'.
					if narrowedMid && c0 < 'j' {
						t.Fatalf("shrinkCoupledRunes BS mode 2 proposed %q < 'j'", c0)
					}
					if c0 >= 'k' && (narrowedMid || c0 >= 'm') {
						rec := cand.Clone()
						if c0 < 'z' {
							narrowedMid = true
							rec.Meta[1] = RunesMeta(2, 2, &jzR)
						}
						return EvalResult{Accepted: true, Recorded: rec}
					}
				case 3: // Disjoint intersection -> rs = nil -> pos >= len(*rs) break.
					if c0 >= 'm' && c0 < 'z' {
						rec := cand.Clone()
						rec.Meta[0] = RunesMeta(2, 2, &mzR)
						rec.Meta[1] = RunesMeta(2, 2, &abR)
						return EvalResult{Accepted: true, Recorded: rec}
					}
				}
				return EvalResult{}
			})
			switch mode {
			case 0:
				if !narrowedMid || resCRM.Best.Events[0].StrVal[0] != 'm' {
					t.Fatalf("coupledRunes BS mode 0 got %q", resCRM.Best.Events[0].StrVal)
				}
			case 1:
				if !narrowedMid || resCRM.Best.Events[0].StrVal[0] != 'j' {
					t.Fatalf("coupledRunes BS mode 1 got %q", resCRM.Best.Events[0].StrVal)
				}
			case 2:
				if !narrowedMid || resCRM.Best.Events[0].StrVal[0] != 'k' {
					t.Fatalf("coupledRunes BS mode 2 got %q", resCRM.Best.Events[0].StrVal)
				}
			case 3:
				if resCRM.Best.Events[0].StrVal[0] >= 'z' {
					t.Fatalf("coupledRunes BS mode 3 did not accept transition: %q", resCRM.Best.Events[0].StrVal)
				}
			}
		}

		// shrinkChoiceAt with cur > len(weights) MUST clamp to len(weights) and never spin.
		choiceCalls := 0
		resChoiceClamp := Shrink(Tape{
			Events: []ir.Event{ir.ChoiceEvent(math.MaxUint64)},
			Meta:   []EventMeta{ChoiceMeta([]uint32{0, 1})},
		}, Config{Budget: 20}, func(cand Tape) EvalResult {
			choiceCalls++
			if cand.Events[0].UintVal >= 2 {
				t.Fatalf("shrinkChoiceAt probed out-of-weights arm %d", cand.Events[0].UintVal)
			}
			return EvalResult{}
		})
		if choiceCalls != 1 || resChoiceClamp.Best.Events[0].UintVal != math.MaxUint64 {
			t.Fatalf("shrinkChoiceAt clamp: calls=%d best=%d, want calls=1 best=MaxUint64", choiceCalls, resChoiceClamp.Best.Events[0].UintVal)
		}

		// Single-draw shrinkBytesAt & shrinkRunesAt dynamic Recorded minLen + alphabet narrowing.
		narrowSingleB := false
		resSB := Shrink(Tape{
			Events: []ir.Event{ir.BytesEvent([]byte("wxyz"))},
			Meta:   []EventMeta{BytesMeta(1, 10, &azAll)},
		}, Config{Budget: 80}, func(cand Tape) EvalResult {
			b := cand.Events[0].BytesVal
			if narrowSingleB {
				if len(b) < 2 {
					t.Fatalf("shrinkBytesAt stepped below narrowed minLen=2: %q", b)
				}
				for _, ch := range b {
					if !mzSub.Contains(ch) {
						t.Fatalf("shrinkBytesAt proposed out-of-alphabet byte %q in %q", ch, b)
					}
				}
			}
			if len(b) >= 2 && b[0] >= 'm' && b[1] >= 'm' {
				rec := cand.Clone()
				if len(b) <= 2 {
					narrowSingleB = true
					rec.Meta[0] = BytesMeta(2, 10, &mzSub)
				}
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if !narrowSingleB || string(resSB.Best.Events[0].BytesVal) != "mm" {
			t.Fatalf("narrowed shrinkBytesAt failed: narrowed=%v best=%q", narrowSingleB, resSB.Best.Events[0].BytesVal)
		}

		narrowSingleR := false
		resSR := Shrink(Tape{
			Events: []ir.Event{ir.RunesEvent("wxyz")},
			Meta:   []EventMeta{RunesMeta(1, 10, &azR)},
		}, Config{Budget: 80}, func(cand Tape) EvalResult {
			rs := []rune(cand.Events[0].StrVal)
			if narrowSingleR {
				if len(rs) < 2 {
					t.Fatalf("shrinkRunesAt stepped below narrowed minLen=2: %q", cand.Events[0].StrVal)
				}
				for _, ch := range rs {
					if !mzR.Contains(ch) {
						t.Fatalf("shrinkRunesAt proposed out-of-alphabet rune %q in %q", ch, cand.Events[0].StrVal)
					}
				}
			}
			if len(rs) >= 2 && rs[0] >= 'm' && rs[1] >= 'm' {
				rec := cand.Clone()
				if len(rs) <= 2 {
					narrowSingleR = true
					rec.Meta[0] = RunesMeta(2, 10, &mzR)
				}
				return EvalResult{Accepted: true, Recorded: rec}
			}
			return EvalResult{}
		})
		if !narrowSingleR || resSR.Best.Events[0].StrVal != "mm" {
			t.Fatalf("narrowed shrinkRunesAt failed: narrowed=%v best=%q", narrowSingleR, resSR.Best.Events[0].StrVal)
		}

		// shrinkOneCollectionLength Open->Closed Recorded transition refreshes mn/minLen and refuses len < minLen.
		// Start with Open collection (minLen=5, 6 elements: elem0 has 4 ints, elems 1..5 have 1 int each = 25 events).
		// Dropping elem0 produces a closed 5-element collection (18 events < 25 events); subsequent len < 5 must NOT be proposed.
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
		resOpenToClosed := Shrink(Tape{Events: openColEvs, Meta: openColMeta}, Config{Budget: 80}, func(cand Tape) EvalResult {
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

		// Single-draw shrinkBytesAt & shrinkRunesAt Step 2 mid-BS collapse (pos >= len(b)/len(rs)).
		resSBCollapse := Shrink(Tape{
			Events: []ir.Event{ir.BytesEvent([]byte("zz"))},
			Meta:   []EventMeta{BytesMeta(2, 2, &azAll)},
		}, Config{Budget: 40}, func(cand Tape) EvalResult {
			if len(cand.Events[0].BytesVal) == 2 && cand.Events[0].BytesVal[0] >= 'm' && cand.Events[0].BytesVal[0] < 'z' {
				return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}}}
			}
			return EvalResult{}
		})
		if resSBCollapse.Best.Events[0].Kind != ir.EvBool {
			t.Fatalf("shrinkBytesAt mid-BS collapse failed: %+v", resSBCollapse.Best.Events)
		}
		resSRCollapse := Shrink(Tape{
			Events: []ir.Event{ir.RunesEvent("zz")},
			Meta:   []EventMeta{RunesMeta(2, 2, &azR)},
		}, Config{Budget: 40}, func(cand Tape) EvalResult {
			if len(cand.Events[0].StrVal) == 2 && cand.Events[0].StrVal[0] >= 'm' && cand.Events[0].StrVal[0] < 'z' {
				return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}}}
			}
			return EvalResult{}
		})
		if resSRCollapse.Best.Events[0].Kind != ir.EvBool {
			t.Fatalf("shrinkRunesAt mid-BS collapse failed: %+v", resSRCollapse.Best.Events)
		}

		// Open owned SpanSubslice in shrinkPrimitives skips trailing events cleanly.
		resOpenSub := Shrink(Tape{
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

		// shrinkPrimitives refreshes cached spanEnds when recDiverge increments on structural Recorded divergence.
		// Place a closed SpanCollection BEFORE Int(10) so spanEnds is already populated, and a second closed
		// SpanCollection AFTER Int(10) that Recorded converts to Open on Int(10)->0; with Budget=2, Round 1
		// must immediately refresh spanEnds and shrink the second SpanCollection's lenEv 5->0 in trial #2.
		divTriggered := false
		resPrimDiv := Shrink(Tape{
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
		}, Config{Budget: 2}, func(cand Tape) EvalResult {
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
			t.Fatalf("shrinkPrimitives recDiverge spanEnds refresh failed in Round 1: div=%v trials=%d events=%+v",
				divTriggered, resPrimDiv.Trials, resPrimDiv.Best.Events)
		}

		// shrinkOneSubslice dynamic Recorded minLen narrowing & Step 2 idxs[j-1] upward shift.
		subNarrowMeta0 := SubsliceMeta(10, 1, 8)
		subNarrowMeta2 := SubsliceMeta(10, 2, 8)
		subEvs, subMetas := EncodeSubsliceSpan("", subNarrowMeta0, []int{1, 3, 5, 7}, true)
		subNarrowed := false
		resSubDyn := Shrink(Tape{Events: subEvs, Meta: subMetas}, Config{Budget: 80}, func(cand Tape) EvalResult {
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

		// shrinkOneSubslice Step 2: Recorded shifts idxs[0] upward during BS on idxs[1].
		subShiftMeta := SubsliceMeta(12, 2, 2)
		shiftEvs, shiftMetas := EncodeSubsliceSpan("", subShiftMeta, []int{1, 10}, true)
		shifted := false
		resSubShift := Shrink(Tape{Events: shiftEvs, Meta: shiftMetas}, Config{Budget: 60}, func(cand Tape) EvalResult {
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
			if !shifted && idxs[0] == 1 && idxs[1] == 6 {
				shifted = true
				// Replay shifts idxs[0] upward from 1 -> 5 while keeping idxs[1]=6!
				reEvs, reMetas := EncodeSubsliceSpan("", subShiftMeta, []int{5, 6}, true)
				return EvalResult{Accepted: true, Recorded: Tape{Events: reEvs, Meta: reMetas}}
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

		// shrinkBytesAt & shrinkRunesAt Step 4: clamped Recorded value under narrowed alphabet
		// plus missing second repeated value (firstPos < 0). Assert Step 4 immediately probes
		// the new target "nnxx" on the very next trial after clamping "mmyy" -> "qqxx".
		nzB := ir.ByteRangeAlphabet('n', 'z')
		nzR := ir.CustomRuneAlphabet("nopqrstuvwxyz")
		step4ClampedB := false
		step4ImmediateB := false
		resStep4B := Shrink(Tape{
			Events: []ir.Event{ir.BytesEvent([]byte("zzyy"))},
			Meta:   []EventMeta{BytesMeta(4, 4, &azAll)},
		}, Config{Budget: 120}, func(cand Tape) EvalResult {
			b := cand.Events[0].BytesVal
			if len(b) != 4 {
				return EvalResult{}
			}
			if step4ClampedB && !step4ImmediateB {
				if string(b) != "nnxx" {
					t.Fatalf("shrinkBytesAt Step 4 did not immediately target live b[firstPos] 'q'->'n': next probe was %q", b)
				}
				step4ImmediateB = true
			}
			if !step4ClampedB && string(b) == "mmyy" {
				step4ClampedB = true
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: []ir.Event{ir.BytesEvent([]byte("qqxx"))},
						Meta:   []EventMeta{BytesMeta(4, 4, &nzB)},
					},
				}
			}
			if step4ClampedB && b[0] == b[1] && b[0] >= 'n' && b[2] == 'x' && b[3] == 'x' {
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: []ir.Event{ir.BytesEvent(b)},
						Meta:   []EventMeta{BytesMeta(4, 4, &nzB)},
					},
				}
			}
			return EvalResult{}
		})
		if !step4ClampedB || !step4ImmediateB || string(resStep4B.Best.Events[0].BytesVal) != "nnxx" {
			t.Fatalf("shrinkBytesAt Step 4 clamped Recorded failed: clamped=%v imm=%v best=%q",
				step4ClampedB, step4ImmediateB, resStep4B.Best.Events[0].BytesVal)
		}

		step4ClampedR := false
		step4ImmediateR := false
		resStep4R := Shrink(Tape{
			Events: []ir.Event{ir.RunesEvent("zzyy")},
			Meta:   []EventMeta{RunesMeta(4, 4, &azR)},
		}, Config{Budget: 120}, func(cand Tape) EvalResult {
			s := cand.Events[0].StrVal
			if len(s) != 4 {
				return EvalResult{}
			}
			if step4ClampedR && !step4ImmediateR {
				if s != "nnxx" {
					t.Fatalf("shrinkRunesAt Step 4 did not immediately target live rs[firstPos] 'q'->'n': next probe was %q", s)
				}
				step4ImmediateR = true
			}
			if !step4ClampedR && s == "mmyy" {
				step4ClampedR = true
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: []ir.Event{ir.RunesEvent("qqxx")},
						Meta:   []EventMeta{RunesMeta(4, 4, &nzR)},
					},
				}
			}
			if step4ClampedR && s[0] == s[1] && s[0] >= 'n' && s[2] == 'x' && s[3] == 'x' {
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: []ir.Event{ir.RunesEvent(s)},
						Meta:   []EventMeta{RunesMeta(4, 4, &nzR)},
					},
				}
			}
			return EvalResult{}
		})
		if !step4ClampedR || !step4ImmediateR || resStep4R.Best.Events[0].StrVal != "nnxx" {
			t.Fatalf("shrinkRunesAt Step 4 clamped Recorded failed: clamped=%v imm=%v best=%q",
				step4ClampedR, step4ImmediateR, resStep4R.Best.Events[0].StrVal)
		}

		// shrinkBytesAt & shrinkRunesAt Step 3: dynamic Recorded narrows alpha so b[i]/rs[i] leaves alpha (!okI -> break).
		// Use "ehz": Step 2 BS on 'h' (idx 7) probes a(0), d(3), f(5), g(6) — never e(4); Step 3 dedup probes "eez".
		step3DropB := false
		resStep3B := Shrink(Tape{
			Events: []ir.Event{ir.BytesEvent([]byte("ehz"))},
			Meta:   []EventMeta{BytesMeta(3, 3, &azAll)},
		}, Config{Budget: 80}, func(cand Tape) EvalResult {
			b := cand.Events[0].BytesVal
			if len(b) != 3 {
				return EvalResult{}
			}
			if step3DropB && b[0] == 'e' && b[2] == 'e' {
				t.Fatalf("shrinkBytesAt Step 3 copied out-of-alphabet b[0]='e' into b[2] after alpha narrowed to n..z")
			}
			if !step3DropB && string(b) == "eez" {
				step3DropB = true
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: []ir.Event{ir.BytesEvent([]byte("eez"))},
						Meta:   []EventMeta{BytesMeta(3, 3, &nzB)},
					},
				}
			}
			return EvalResult{}
		})
		if !step3DropB || string(resStep3B.Best.Events[0].BytesVal) != "eez" {
			t.Fatalf("shrinkBytesAt Step 3 !okI break failed: drop=%v best=%q", step3DropB, resStep3B.Best.Events[0].BytesVal)
		}

		step3DropR := false
		resStep3R := Shrink(Tape{
			Events: []ir.Event{ir.RunesEvent("ehz")},
			Meta:   []EventMeta{RunesMeta(3, 3, &azR)},
		}, Config{Budget: 80}, func(cand Tape) EvalResult {
			s := cand.Events[0].StrVal
			if len(s) != 3 {
				return EvalResult{}
			}
			if step3DropR && s[0] == 'e' && s[2] == 'e' {
				t.Fatalf("shrinkRunesAt Step 3 copied out-of-alphabet rs[0]='e' into rs[2] after alpha narrowed to n..z")
			}
			if !step3DropR && s == "eez" {
				step3DropR = true
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: []ir.Event{ir.RunesEvent("eez")},
						Meta:   []EventMeta{RunesMeta(3, 3, &nzR)},
					},
				}
			}
			return EvalResult{}
		})
		if !step3DropR || resStep3R.Best.Events[0].StrVal != "eez" {
			t.Fatalf("shrinkRunesAt Step 3 !okI break failed: drop=%v best=%q", step3DropR, resStep3R.Best.Events[0].StrVal)
		}

		// shrinkIntGroup dynamic ShrinkTo target shift within unchanged [mn, mx].
		tgtShiftI := false
		seenPass4I := false
		resTgtI := Shrink(Tape{
			Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(100)},
			Meta:   []EventMeta{IntMeta(0, 200, 0), IntMeta(0, 200, 0)},
		}, Config{Budget: 30}, func(cand Tape) EvalResult {
			a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
			if a != b {
				seenPass4I = true
			}
			if tgtShiftI && !seenPass4I && a == b && a < 50 {
				t.Fatalf("shrinkIntGroup stepped away from shifted member-1 target=80: (%d,%d)", a, b)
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
			t.Fatalf("shrinkIntGroup dynamic target shift failed: shifted=%v best=%d", tgtShiftI, resTgtI.Best.Events[0].IntVal)
		}

		// shrinkPairDelta rejects a diverged Recorded tape that expands length (> prevLen) even if ia kind changes.
		resPairGrow := Shrink(Tape{
			Events: []ir.Event{ir.IntEvent(10), ir.IntEvent(10)},
			Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 0)},
		}, Config{Budget: 40}, func(cand Tape) EvalResult {
			if len(cand.Events) == 2 && cand.Events[0].IntVal < 10 && cand.Events[0].IntVal+cand.Events[1].IntVal == 20 {
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: []ir.Event{ir.BoolEvent(false), ir.IntEvent(10), ir.IntEvent(10)},
					},
				}
			}
			return EvalResult{}
		})
		if len(resPairGrow.Best.Events) != 2 || resPairGrow.Best.Events[0].IntVal != 10 {
			t.Fatalf("shrinkPairDelta failed to reject expanded diverged Recorded tape: %+v", resPairGrow.Best.Events)
		}
	}
}
