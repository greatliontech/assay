package shrink

import (
	"slices"
	"strconv"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

func TestShrinkSpanCollectionHeterogeneousAndOpenPrefixes(t *testing.T) {
	// (d) Heterogeneous DepSlice collections: single-destination metadata comparison prevents
	//     regression on sorted DepSlice [50, 60] -> [10, 15] and swap oscillation on [20, 50].
	evalDepSorted := func(cand Tape, min0, min1 int64) EvalResult {
		r := newRecReplay(cand)
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		x0 := r.Int(0, 100, 0)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		x1 := r.Int(x0, 100, x0)
		r.pop()
		r.pop()
		if x0 >= min0 && x1 >= min1 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	}
	depInit := evalDepSorted(Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(50), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(60), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
	}, 10, 15).Recorded
	resDep1 := Shrink(depInit, Config{Budget: 300}, func(cand Tape) EvalResult {
		return evalDepSorted(cand, 10, 15)
	})
	if resDep1.Best.Events[2].IntVal != 10 || resDep1.Best.Events[5].IntVal != 15 {
		t.Fatalf("DepSlice [50,60] regressed to [%d,%d], want [10,15]",
			resDep1.Best.Events[2].IntVal, resDep1.Best.Events[5].IntVal)
	}
	depMinInit := evalDepSorted(Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(10), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(11), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
	}, 10, 11).Recorded
	resDep2 := Shrink(depMinInit, Config{Budget: 200}, func(cand Tape) EvalResult {
		return evalDepSorted(cand, 10, 11)
	})
	if resDep2.Best.Events[2].IntVal != 10 || resDep2.Best.Events[5].IntVal != 11 {
		t.Fatalf("DepSlice [10,11] regressed to [%d,%d], want [10,11]",
			resDep2.Best.Events[2].IntVal, resDep2.Best.Events[5].IntVal)
	}

	// Heterogeneous targets: elem[0] tgt=0, elem[1] tgt=50.
	// [20, 50] must NOT swap/oscillate; [50, 20] must swap directly to [20, 50].
	evalHeteroTgt := func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		x0 := r.Int(0, 100, 0)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		x1 := r.Int(0, 100, 50)
		r.pop()
		r.pop()
		if x0 >= 20 && x1 >= 20 && x0 != x1 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	}
	hetMin := evalHeteroTgt(Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(20), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(50), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
	}).Recorded
	resHetMin := Shrink(hetMin, Config{Budget: 200}, evalHeteroTgt)
	if resHetMin.Best.Events[2].IntVal != 20 || resHetMin.Best.Events[5].IntVal != 50 {
		t.Fatalf("heterogeneous [20,50] oscillated/regressed to [%d,%d], want [20,50]",
			resHetMin.Best.Events[2].IntVal, resHetMin.Best.Events[5].IntVal)
	}
	if resHetMin.Trials >= 50 {
		t.Fatalf("heterogeneous [20,50] burned %d trials (oscillation suspected)", resHetMin.Trials)
	}
	hetRev := evalHeteroTgt(Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(50), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(20), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
	}).Recorded
	resHetRev := Shrink(hetRev, Config{Budget: 200}, evalHeteroTgt)
	if resHetRev.Best.Events[2].IntVal != 20 || resHetRev.Best.Events[5].IntVal != 50 {
		t.Fatalf("heterogeneous [50,20] got [%d,%d], want [20,50]",
			resHetRev.Best.Events[2].IntVal, resHetRev.Best.Events[5].IntVal)
	}
	// Opposite-target atomic 2-draw elements where Pass 4 cannot move one draw at a time:
	// Pass 5A dedup must (1) refuse regressing slot 1 from (80,80) -> (20,20) under tgt1=100,
	// (2) refuse regressing slot 0 from (20,20) -> (80,80) under tgt0=0, and
	// (3) accept j->i (0,0) -> (10,10) when slot 0 targets 10 and i->j is rejected.
	make2ElemCol := func(a0, a1, b0, b1, tgt0, tgt1 int64) Tape {
		return Tape{
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanCollection, ""),
				ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(a0), ir.IntEvent(a1), ir.PopSpanEvent(),
				ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(b0), ir.IntEvent(b1), ir.PopSpanEvent(),
				ir.PopSpanEvent(),
			},
			Meta: []EventMeta{
				{},
				{}, IntMeta(0, 100, tgt0), IntMeta(0, 100, tgt0), {},
				{}, IntMeta(0, 100, tgt1), IntMeta(0, 100, tgt1), {},
				{},
			},
		}
	}
	resNoRegJ := Shrink(make2ElemCol(20, 20, 80, 80, 0, 100), Config{Budget: 100}, func(cand Tape) EvalResult {
		e0a, e0b := cand.Events[2].IntVal, cand.Events[3].IntVal
		e1a, e1b := cand.Events[6].IntVal, cand.Events[7].IntVal
		if e0a == 20 && e0b == 20 && ((e1a == 80 && e1b == 80) || (e1a == 20 && e1b == 20)) {
			rec := cand.Clone()
			rec.Meta[2], rec.Meta[3] = IntMeta(0, 100, 0), IntMeta(0, 100, 0)
			rec.Meta[6], rec.Meta[7] = IntMeta(0, 100, 100), IntMeta(0, 100, 100)
			return EvalResult{Accepted: true, Recorded: rec}
		}
		return EvalResult{}
	})
	if resNoRegJ.Best.Events[6].IntVal != 80 {
		t.Fatalf("Pass 5A dedup i->j regressed slot 1 (tgt=100) from 80 to %d", resNoRegJ.Best.Events[6].IntVal)
	}
	resNoRegI := Shrink(make2ElemCol(20, 20, 80, 80, 0, 100), Config{Budget: 100}, func(cand Tape) EvalResult {
		e0a, e0b := cand.Events[2].IntVal, cand.Events[3].IntVal
		e1a, e1b := cand.Events[6].IntVal, cand.Events[7].IntVal
		if e1a == 80 && e1b == 80 && ((e0a == 20 && e0b == 20) || (e0a == 80 && e0b == 80)) {
			rec := cand.Clone()
			rec.Meta[2], rec.Meta[3] = IntMeta(0, 100, 0), IntMeta(0, 100, 0)
			rec.Meta[6], rec.Meta[7] = IntMeta(0, 100, 100), IntMeta(0, 100, 100)
			return EvalResult{Accepted: true, Recorded: rec}
		}
		return EvalResult{}
	})
	if resNoRegI.Best.Events[2].IntVal != 20 {
		t.Fatalf("Pass 5A dedup j->i regressed slot 0 (tgt=0) from 20 to %d", resNoRegI.Best.Events[2].IntVal)
	}
	resOpp := Shrink(make2ElemCol(0, 0, 10, 10, 10, 0), Config{Budget: 100}, func(cand Tape) EvalResult {
		e0a, e0b := cand.Events[2].IntVal, cand.Events[3].IntVal
		e1a, e1b := cand.Events[6].IntVal, cand.Events[7].IntVal
		if e1a == 10 && e1b == 10 && ((e0a == 0 && e0b == 0) || (e0a == 10 && e0b == 10)) {
			rec := cand.Clone()
			rec.Meta[2], rec.Meta[3] = IntMeta(0, 100, 10), IntMeta(0, 100, 10)
			rec.Meta[6], rec.Meta[7] = IntMeta(0, 100, 0), IntMeta(0, 100, 0)
			return EvalResult{Accepted: true, Recorded: rec}
		}
		return EvalResult{}
	})
	if resOpp.Best.Events[2].IntVal != 10 || resOpp.Best.Events[3].IntVal != 10 {
		t.Fatalf("opposite-target atomic dedup j->i got (%d,%d), want (10,10)",
			resOpp.Best.Events[2].IntVal, resOpp.Best.Events[3].IntVal)
	}

	// (e) Post-replay monotonicity guard in Pass 5A across heterogeneous Bytes/Runes minLen,
	//     Choice weight masks, unequal element draw counts, and Meta==nil clamping.
	azB := ir.ByteRangeAlphabet('a', 'z')
	evalDepBytesMin := func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Bytes(3, 3, &azB)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		s1 := r.Bytes(1, 3, &azB)
		r.pop()
		r.pop()
		if string(s1) == "z" {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	}
	depBytesInit := evalDepBytesMin(Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("aaa")), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("z")), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
	}).Recorded
	resDepBytes := Shrink(depBytesInit, Config{Budget: 100}, evalDepBytesMin)
	if string(resDepBytes.Best.Events[2].BytesVal) != "aaa" || string(resDepBytes.Best.Events[5].BytesVal) != "z" {
		t.Fatalf("DepSlice Bytes minLen regressed to [%q, %q], want [\"aaa\", \"z\"]",
			resDepBytes.Best.Events[2].BytesVal, resDepBytes.Best.Events[5].BytesVal)
	}

	azR := ir.CustomRuneAlphabet("abcdefghijklmnopqrstuvwxyz")
	evalDepRunesMin := func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Runes(3, 3, &azR)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		s1 := r.Runes(1, 3, &azR)
		r.pop()
		r.pop()
		if s1 == "z" {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	}
	depRunesInit := evalDepRunesMin(Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.RunesEvent("aaa"), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.RunesEvent("z"), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
	}).Recorded
	resDepRunes := Shrink(depRunesInit, Config{Budget: 100}, evalDepRunesMin)
	if resDepRunes.Best.Events[2].StrVal != "aaa" || resDepRunes.Best.Events[5].StrVal != "z" {
		t.Fatalf("DepSlice Runes minLen regressed to [%q, %q], want [\"aaa\", \"z\"]",
			resDepRunes.Best.Events[2].StrVal, resDepRunes.Best.Events[5].StrVal)
	}

	// Heterogeneous Choice zero-weight mask (both with Meta and wire-decoded Meta==nil).
	evalChoiceMask := func(cand Tape, stripMeta bool) EvalResult {
		r := newRecReplay(cand)
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		c0 := r.Choice([]uint32{0, 0, 1, 1})
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		c1 := r.Choice([]uint32{1, 1, 1, 1})
		r.pop()
		r.pop()
		if c0 == 2 && (c1 == 0 || c1 == 2) {
			rec := r.out
			if stripMeta {
				rec.Meta = nil
			}
			return EvalResult{Accepted: true, Recorded: rec}
		}
		return EvalResult{}
	}
	for _, strip := range []bool{false, true} {
		initC := evalChoiceMask(Tape{
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanCollection, ""),
				ir.PushSpanEvent(ir.SpanElement, ""), ir.ChoiceEvent(2), ir.PopSpanEvent(),
				ir.PushSpanEvent(ir.SpanElement, ""), ir.ChoiceEvent(0), ir.PopSpanEvent(),
				ir.PopSpanEvent(),
			},
		}, strip).Recorded
		resC := Shrink(initC, Config{Budget: 100}, func(cand Tape) EvalResult {
			return evalChoiceMask(cand, strip)
		})
		if resC.Best.Events[2].UintVal != 2 || resC.Best.Events[5].UintVal != 0 {
			t.Fatalf("Choice mask (stripMeta=%v) regressed to [%d, %d], want [2, 0]",
				strip, resC.Best.Events[2].UintVal, resC.Best.Events[5].UintVal)
		}
		if !strip && resC.Trials != 0 {
			t.Fatalf("Choice mask with Meta wasted %d trials on illegal arm 0", resC.Trials)
		}
	}

	// Unequal element draw counts: Slot 0 draws (0, 0), Slot 1 draws (50).
	evalUnequal := func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Int(0, 100, 0)
		_ = r.Int(0, 100, 0)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		s1 := r.Int(0, 100, 0)
		r.pop()
		r.pop()
		if s1 == 50 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	}
	uneqInit := evalUnequal(Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(0), ir.IntEvent(0), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(50), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
	}).Recorded
	resUneq := Shrink(uneqInit, Config{Budget: 100}, evalUnequal)
	if resUneq.Best.Events[2].IntVal != 0 || resUneq.Best.Events[3].IntVal != 0 || resUneq.Best.Events[6].IntVal != 50 {
		t.Fatalf("unequal-draw DepSlice regressed to [(%d,%d), (%d)], want [(0,0), (50)]",
			resUneq.Best.Events[2].IntVal, resUneq.Best.Events[3].IntVal, resUneq.Best.Events[6].IntVal)
	}

	// Wire-decoded Meta==nil heterogeneous collection [10, 0] with Slot 0 clamped to >= 10.
	evalWireClamp := func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		x0 := r.Int(10, 100, 10)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Int(0, 100, 0)
		r.pop()
		r.pop()
		if x0 >= 10 {
			rec := r.out
			rec.Meta = nil
			return EvalResult{Accepted: true, Recorded: rec}
		}
		return EvalResult{}
	}
	wireInit := evalWireClamp(Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(10), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(0), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
	}).Recorded
	resWireClamp := Shrink(wireInit, Config{Budget: 100}, evalWireClamp)
	if resWireClamp.Best.Events[2].IntVal != 10 || resWireClamp.Best.Events[5].IntVal != 0 {
		t.Fatalf("wire-decoded Meta==nil clamp regressed to [%d, %d], want [10, 0]",
			resWireClamp.Best.Events[2].IntVal, resWireClamp.Best.Events[5].IntVal)
	}

	// acceptCollectionOrder edge branches (distinct 2-draw elements so Pass 3 & Pass 4 cannot move both draws):
	// Recorded dropping collection ord (shorter accepted) and changing element count (longer rejected).
	resDropCol := Shrink(make2ElemCol(5, 6, 2, 3, 0, 0), Config{Budget: 80}, func(cand Tape) EvalResult {
		if len(cand.Events) == 10 && cand.Events[2].IntVal == 2 && cand.Events[3].IntVal == 3 && cand.Events[6].IntVal == 2 && cand.Events[7].IntVal == 3 {
			return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.IntEvent(1)}}}
		}
		return EvalResult{}
	})
	if len(resDropCol.Best.Events) != 1 || resDropCol.Best.Events[0].IntVal != 1 {
		t.Fatalf("acceptCollectionOrder collection-vanished shorter tape failed: %+v", resDropCol.Best.Events)
	}
	resGrowElems := Shrink(make2ElemCol(5, 6, 2, 3, 0, 0), Config{Budget: 80}, func(cand Tape) EvalResult {
		if len(cand.Events) == 10 && cand.Events[2].IntVal == 2 && cand.Events[3].IntVal == 3 && cand.Events[6].IntVal == 2 && cand.Events[7].IntVal == 3 {
			return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanCollection, ""),
				ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(2), ir.IntEvent(3), ir.PopSpanEvent(),
				ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(2), ir.IntEvent(3), ir.PopSpanEvent(),
				ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(2), ir.IntEvent(3), ir.PopSpanEvent(),
				ir.PopSpanEvent(),
			}}}
		}
		return EvalResult{}
	})
	if len(resGrowElems.Best.Events) != 10 || resGrowElems.Best.Events[2].IntVal != 5 {
		t.Fatalf("acceptCollectionOrder failed to reject expanded collection: %+v", resGrowElems.Best.Events)
	}

	// Open recElems[k] balancing in acceptCollectionOrder:
	// (1) Both prev and rec Open with Meta==nil: replay pads "z" -> Open "zaa" must NOT regress "aaa".
	resOpenRecReg1 := Shrink(Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("z")), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("aaa")),
		},
	}, Config{Budget: 80}, func(cand Tape) EvalResult {
		// Only accept initial ("z", "aaa") or padded Open ("z", "zaa") when Pass 5A tries ("z", "z").
		nodes, bal := ir.BuildSpanTree(cand.Events)
		if !bal || len(nodes) < 2 || len(nodes[1].Children) != 2 {
			return EvalResult{}
		}
		e0 := nodes[nodes[1].Children[0]]
		e1 := nodes[nodes[1].Children[1]]
		if e0.Start+1 >= len(cand.Events) || e1.Start+1 >= len(cand.Events) {
			return EvalResult{}
		}
		b0 := cand.Events[e0.Start+1].BytesVal
		b1 := cand.Events[e1.Start+1].BytesVal
		if string(b0) == "z" && string(b1) == "z" {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanCollection, ""),
					ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("z")), ir.PopSpanEvent(),
					ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("zaa")),
				}},
			}
		}
		return EvalResult{}
	})
	if len(resOpenRecReg1.Best.Events) != 6 || string(resOpenRecReg1.Best.Events[5].BytesVal) != "aaa" {
		t.Fatalf("acceptCollectionOrder Open recElems regressed \"aaa\" to %q", resOpenRecReg1.Best.Events[5].BytesVal)
	}

	// (2) prev Closed [Int(1), Int(5)] -> Pass 5A i->j -> replay clamps to Open Int(99) (REJECTED) vs Open Int(1) (ACCEPTED).
	resOpenRecReg2 := Shrink(Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(5), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
	}, Config{Budget: 60}, func(cand Tape) EvalResult {
		if len(cand.Events) == 8 && cand.Events[2].IntVal == 1 && cand.Events[5].IntVal == 1 {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanCollection, ""),
					ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.PopSpanEvent(),
					ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(99),
				}},
			}
		}
		return EvalResult{}
	})
	if resOpenRecReg2.Best.Events[5].IntVal != 5 {
		t.Fatalf("acceptCollectionOrder Closed->Open clamp regressed 5 to %d", resOpenRecReg2.Best.Events[5].IntVal)
	}
	resOpenRecAcc := Shrink(Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(5), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
	}, Config{Budget: 60}, func(cand Tape) EvalResult {
		if len(cand.Events) == 8 && cand.Events[2].IntVal == 1 && cand.Events[5].IntVal == 1 {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanCollection, ""),
					ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.PopSpanEvent(),
					ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1),
				}},
			}
		}
		return EvalResult{}
	})
	if len(resOpenRecAcc.Best.Events) != 6 || resOpenRecAcc.Best.Events[5].IntVal != 1 {
		t.Fatalf("acceptCollectionOrder rejected genuine Closed->Open improvement: %+v", resOpenRecAcc.Best.Events)
	}

	// (3) Genuine diverged DepSlice swap clamping: Slot 0 [10,100] = 15, Slot 1 [0,100] = 8.
	//     Predicate requires x0+x1 >= 23 && x0 >= 10 && x1 >= 8; Pass 5A swap proposes [8,15],
	//     replay clamps to [10,15] (recDig != dig -> exercises Step 2 diverged resync + acceptance).
	evalDepSwapClamp := func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		x0 := r.Int(10, 100, 10)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		x1 := r.Int(0, 100, 0)
		r.pop()
		r.pop()
		if x0+x1 >= 23 && x0 >= 10 && x1 >= 8 && ((x0 == 15 && x1 == 8) || (x0 == 10 && x1 >= 13)) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	}
	depSwapInit := evalDepSwapClamp(Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(15), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(8), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
	}).Recorded
	resDepSwap := Shrink(depSwapInit, Config{Budget: 100}, evalDepSwapClamp)
	if resDepSwap.Best.Events[2].IntVal != 10 || resDepSwap.Best.Events[5].IntVal != 13 {
		t.Fatalf("diverged DepSlice swap clamp got [%d, %d], want [10, 13]",
			resDepSwap.Best.Events[2].IntVal, resDepSwap.Best.Events[5].IntVal)
	}
}

func TestShrinkSpanSubslicePasses(t *testing.T) {
	meta := SubsliceMeta(20, 2, 15)
	evs, metas := EncodeSubsliceSpan("", meta, []int{3, 5, 7, 9, 11, 13, 15, 17, 18, 19}, true)
	res := Shrink(Tape{Events: evs, Meta: metas}, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(20, 2, 15)
		if len(idxs) >= 2 && idxs[len(idxs)-1] >= 6 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(res.Best).Subslice(20, 2, 15); !slices.Equal(got, []int{0, 6}) {
		t.Fatalf("variable SpanSubslice shrunk to %v, want [0 6]", got)
	}

	metaFix := SubsliceMeta(10, 3, 3)
	evsFix, metasFix := EncodeSubsliceSpan("", metaFix, []int{4, 7, 9}, true)
	resFix := Shrink(Tape{Events: evsFix, Meta: metasFix}, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(10, 3, 3)
		if len(idxs) == 3 && idxs[2] >= 5 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resFix.Best).Subslice(10, 3, 3); !slices.Equal(got, []int{0, 1, 5}) {
		t.Fatalf("fixed SpanSubslice shrunk to %v, want [0 1 5]", got)
	}

	evsHi, metasHi := EncodeSubsliceSpan("", meta, []int{10, 12, 15, 18}, true)
	resCanon := Shrink(Tape{Events: evsHi, Meta: metasHi}, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(20, 2, 15)
		if len(idxs) >= 2 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resCanon.Best).Subslice(20, 2, 15); !slices.Equal(got, []int{0, 1}) {
		t.Fatalf("SpanSubslice canon collapse shrunk to %v, want [0 1]", got)
	}

	// Tight-budget leftward binary search on Subslice(200, 1, 1): [199] -> [50] in Budget=25.
	metaBig := SubsliceMeta(200, 1, 1)
	evsBig, metasBig := EncodeSubsliceSpan("", metaBig, []int{199}, true)
	resBig := Shrink(Tape{Events: evsBig, Meta: metasBig}, Config{Budget: 25}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(200, 1, 1)
		if len(idxs) == 1 && idxs[0] >= 50 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resBig.Best).Subslice(200, 1, 1); !slices.Equal(got, []int{50}) {
		t.Fatalf("tight-budget SpanSubslice leftward binary search produced %v (trials=%d), want [50]", got, resBig.Trials)
	}

	// Variable SpanSubslice with minLen=0 collapses cleanly to empty [].
	metaMin0 := SubsliceMeta(6, 0, 4)
	eMin0, mMin0 := EncodeSubsliceSpan("", metaMin0, []int{2, 5}, true)
	resMin0 := Shrink(Tape{Events: eMin0, Meta: mMin0}, Config{Budget: 30}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		_ = r.Subslice(6, 0, 4)
		return EvalResult{Accepted: true, Recorded: r.out}
	})
	if got := newRecReplay(resMin0.Best).Subslice(6, 0, 4); len(got) != 0 {
		t.Fatalf("minLen=0 SpanSubslice shrunk to %v, want []", got)
	}
}

type exprNode struct {
	leaf  int64
	left  *exprNode
	right *exprNode
}

func (e *exprNode) maxLeaf() int64 {
	if e.left == nil {
		return e.leaf
	}
	return max(e.left.maxLeaf(), e.right.maxLeaf())
}

func (e *exprNode) size() int {
	if e.left == nil {
		return 1
	}
	return 1 + e.left.size() + e.right.size()
}

func replayExpr(r *recReplay, genID uintptr, tag string) *exprNode {
	r.push(ir.SpanRecursive, tag, RecursiveMeta(genID))
	arm := r.Choice([]uint32{1, 1})
	r.push(ir.SpanBranch, strconv.Itoa(arm), EventMeta{})
	var nd *exprNode
	if arm == 0 {
		nd = &exprNode{leaf: r.Int(0, 100, 0)}
	} else {
		nd = &exprNode{
			left:  replayExpr(r, genID, tag),
			right: replayExpr(r, genID, tag),
		}
	}
	r.pop()
	r.pop()
	return nd
}

func buildExprTape(depth int, leafVal int64, genID uintptr, tag string) Tape {
	var t Tape
	var emit func(d int, val int64)
	emit = func(d int, val int64) {
		t.Events = append(t.Events, ir.PushSpanEvent(ir.SpanRecursive, tag))
		t.Meta = append(t.Meta, RecursiveMeta(genID))
		if d == 0 {
			t.Events = append(t.Events, ir.ChoiceEvent(0))
			t.Meta = append(t.Meta, ChoiceMeta([]uint32{1, 1}))
			t.Events = append(t.Events, ir.PushSpanEvent(ir.SpanBranch, "0"))
			t.Meta = append(t.Meta, EventMeta{})
			t.Events = append(t.Events, ir.IntEvent(val))
			t.Meta = append(t.Meta, IntMeta(0, 100, 0))
			t.Events = append(t.Events, ir.PopSpanEvent())
			t.Meta = append(t.Meta, EventMeta{})
		} else {
			t.Events = append(t.Events, ir.ChoiceEvent(1))
			t.Meta = append(t.Meta, ChoiceMeta([]uint32{1, 1}))
			t.Events = append(t.Events, ir.PushSpanEvent(ir.SpanBranch, "1"))
			t.Meta = append(t.Meta, EventMeta{})
			emit(d-1, 1)
			emit(d-1, val)
			t.Events = append(t.Events, ir.PopSpanEvent())
			t.Meta = append(t.Meta, EventMeta{})
		}
		t.Events = append(t.Events, ir.PopSpanEvent())
		t.Meta = append(t.Meta, EventMeta{})
	}
	emit(depth, leafVal)
	return t
}

func TestShrinkSpanRecursiveTwoTierLifting(t *testing.T) {
	// Tier 1: matching in-memory GenID lifts deep leaf directly to size=1, leaf=10.
	t1 := buildExprTape(4, 42, 0x1234, "pkg.Expr")
	res1 := Shrink(t1, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		e := replayExpr(r, 0x1234, "pkg.Expr")
		if e.maxLeaf() >= 10 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := replayExpr(newRecReplay(res1.Best), 0x1234, "pkg.Expr"); got.size() != 1 || got.leaf != 10 {
		t.Fatalf("Tier-1 SpanRecursive lifting shrunk to size=%d leaf=%d, want (1, 10)", got.size(), got.leaf)
	}

	// Tier 2: GenID == 0 lifts via matching process-stable Tag.
	t2 := buildExprTape(4, 42, 0, "pkg.Expr")
	res2 := Shrink(t2, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		e := replayExpr(r, 0, "pkg.Expr")
		if e.maxLeaf() >= 10 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := replayExpr(newRecReplay(res2.Best), 0, "pkg.Expr"); got.size() != 1 || got.leaf != 10 {
		t.Fatalf("Tier-2 SpanRecursive lifting shrunk to size=%d leaf=%d, want (1, 10)", got.size(), got.leaf)
	}

	// Tier-1 priority over Tier-2: middle nodes have GenID=0xB, root & leaves have GenID=0xA.
	// With budget=1, Tier-1 MUST try lifting the matching GenID=0xA leaf FIRST!
	tPrio := buildExprTape(2, 42, 0xA, "pkg.Expr")
	nodes, _ := ir.BuildSpanTree(tPrio.Events)
	for _, nd := range nodes[1:] {
		if nd.Kind == ir.SpanRecursive && nd.Depth == 3 {
			tPrio.Meta[nd.Start] = RecursiveMeta(0xB)
		}
	}
	var firstLiftedSize int
	Shrink(tPrio, Config{Budget: 1}, func(cand Tape) EvalResult {
		e := replayExpr(newRecReplay(cand), 0xA, "pkg.Expr")
		firstLiftedSize = e.size()
		return EvalResult{}
	})
	if firstLiftedSize != 1 {
		t.Fatalf("Tier-1 GenID lifting did not run before Tier-2 Tag lifting: first candidate size=%d, want 1", firstLiftedSize)
	}

	// Non-matching GenID AND Tag (or empty Tag with GenID==0) skips lifting safely.
	unmatched := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanRecursive, ""),
			ir.PushSpanEvent(ir.SpanRecursive, "other"),
			ir.IntEvent(5),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{RecursiveMeta(0), RecursiveMeta(0x9), IntMeta(0, 10, 0), {}, {}},
	}
	resUnm := Shrink(unmatched, Config{Budget: 20}, func(cand Tape) EvalResult { return EvalResult{} })
	if len(resUnm.Best.Events) != len(unmatched.Events) {
		t.Fatalf("unmatched recursive spans unexpectedly mutated")
	}
}

func TestShrinkPermLehmerPasses(t *testing.T) {
	initDigits := EncodeLehmer([]int{7, 6, 5, 4, 3, 2, 1, 0})
	var initTape Tape
	for i, d := range initDigits {
		initTape.Events = append(initTape.Events, ir.IntEvent(int64(d)))
		initTape.Meta = append(initTape.Meta, PermMeta(int64(7-i), 1))
	}
	res := Shrink(initTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		p := r.Perm(8)
		if p[2] > p[3] {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(res.Best).Perm(8); !slices.Equal(got, []int{0, 1, 3, 2, 4, 5, 6, 7}) {
		t.Fatalf("Perm Lehmer shrink produced %v, want [0 1 3 2 4 5 6 7]", got)
	}

	resId := Shrink(initTape, Config{Budget: 50}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		_ = r.Perm(8)
		return EvalResult{Accepted: true, Recorded: r.out}
	})
	if got := newRecReplay(resId.Best).Perm(8); !slices.Equal(got, []int{0, 1, 2, 3, 4, 5, 6, 7}) {
		t.Fatalf("Perm identity shrink produced %v, want identity", got)
	}

	// Non-separable adjacent inversion swap: [2,0,1,3] (d=[2,0,0], 2 inversions) failing ONLY
	// for [2,0,1,3] or [0,2,1,3] (d=[0,1,0], 1 inversion). Single-digit shrink and paired-delta
	// cannot move d=[2,0,0] -> d=[0,1,0]; ONLY Lehmer adjacent inversion swap (2,0)->(0,2) solves it!
	dSwap := EncodeLehmer([]int{2, 0, 1, 3})
	var swapPerm Tape
	for i, d := range dSwap {
		swapPerm.Events = append(swapPerm.Events, ir.IntEvent(int64(d)))
		swapPerm.Meta = append(swapPerm.Meta, PermMeta(int64(3-i), 2))
	}
	resSwapP := Shrink(swapPerm, Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		p := r.Perm(4)
		if slices.Equal(p, []int{2, 0, 1, 3}) || slices.Equal(p, []int{0, 2, 1, 3}) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resSwapP.Best).Perm(4); !slices.Equal(got, []int{0, 2, 1, 3}) {
		t.Fatalf("Perm Lehmer adjacent inversion swap produced %v, want [0 2 1 3]", got)
	}

	// Tight-budget O(log k) activeLen suffix zeroing on reversed Perm(16):
	// failing iff p[0] == 15 -> collapses d[1..14] to 0 in <= 15 trials!
	rev16 := make([]int, 16)
	for i := range 16 {
		rev16[i] = 15 - i
	}
	dRev16 := EncodeLehmer(rev16)
	var perm16Tape Tape
	for i, d := range dRev16 {
		perm16Tape.Events = append(perm16Tape.Events, ir.IntEvent(int64(d)))
		perm16Tape.Meta = append(perm16Tape.Meta, PermMeta(int64(15-i), 3))
	}
	resP16 := Shrink(perm16Tape, Config{Budget: 15}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		p := r.Perm(16)
		if p[0] == 15 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	wantP16 := []int{15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}
	if got := newRecReplay(resP16.Best).Perm(16); !slices.Equal(got, wantP16) {
		t.Fatalf("tight-budget Perm(16) activeLen suffix zeroing produced %v (trials=%d), want %v", got, resP16.Trials, wantP16)
	}

	// shrinkPerms MUST NOT panic when an accepted Recorded tape drops Meta (Meta == nil).
	dRev4 := EncodeLehmer([]int{3, 2, 1, 0})
	var permNilMeta Tape
	for i, d := range dRev4 {
		permNilMeta.Events = append(permNilMeta.Events, ir.IntEvent(int64(d)))
		permNilMeta.Meta = append(permNilMeta.Meta, PermMeta(int64(3-i), 4))
	}
	resNilMetaPerm := Shrink(permNilMeta, Config{Budget: 50}, func(cand Tape) EvalResult {
		d := []int{int(cand.Events[0].IntVal), int(cand.Events[1].IntVal), int(cand.Events[2].IntVal)}
		p := DecodeLehmer(d)
		if p[0] > p[1] {
			return EvalResult{Accepted: true, Recorded: Tape{Events: ir.CloneEvents(cand.Events)}} // Meta == nil!
		}
		return EvalResult{}
	})
	gotNilP := DecodeLehmer([]int{
		int(resNilMetaPerm.Best.Events[0].IntVal),
		int(resNilMetaPerm.Best.Events[1].IntVal),
		int(resNilMetaPerm.Best.Events[2].IntVal),
	})
	if !slices.Equal(gotNilP, []int{1, 0, 2, 3}) {
		t.Fatalf("Perm with Meta==nil Recorded produced %v, want [1 0 2 3]", gotNilP)
	}
}
