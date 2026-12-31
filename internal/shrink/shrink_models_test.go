package shrink

import (
	"bytes"
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unicode"

	"github.com/greatliontech/assay/internal/ir"
)

func TestShrinkSpanCollectionPasses(t *testing.T) {
	// 1. Scattered 2-element failure in 24-element collection -> ddmin + binary search + swap + value shrink -> [7, 13].
	initVals := make([]int64, 24)
	for i := range initVals {
		initVals[i] = int64(i + 100)
	}
	initVals[5] = 50
	initVals[19] = 20
	initTape := buildSliceTape(0, 30, initVals, 0, 200)

	res := checkedShrink(t, initTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		xs := r.SliceInt(0, 30, 0, 200)
		hasA, hasB := false, false
		for _, v := range xs {
			if v >= 13 && !hasA {
				hasA = true
			} else if v >= 7 {
				hasB = true
			}
		}
		if hasA && hasB {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	r := newRecReplay(res.Best)
	if got := r.SliceInt(0, 30, 0, 200); !slices.Equal(got, []int64{7, 13}) {
		t.Fatalf("scattered SpanCollection shrunk to %v, want [7 13]", got)
	}

	// 2. Tail-only requirement with minLen=2 -> exercises suffix minLen + prefix trim!
	tailVals := []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 50}
	tailTape := buildSliceTape(2, 15, tailVals, 0, 100)
	resTail := checkedShrink(t, tailTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		xs := r.SliceInt(2, 15, 0, 100)
		if len(xs) >= 2 && xs[len(xs)-1] >= 40 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resTail.Best).SliceInt(2, 15, 0, 100); !slices.Equal(got, []int64{0, 40}) {
		t.Fatalf("tail SpanCollection shrunk to %v, want [0 40]", got)
	}

	// 2b. Binary-search prefix drop (requires >= 4 tail elements so direct minLen=1 suffix fails
	//     and binary-search drop cuts leading junk cleanly!).
	tail4Vals := []int64{0, 0, 0, 0, 0, 0, 9, 9, 9, 9}
	resTail4 := checkedShrink(t, buildSliceTape(1, 15, tail4Vals, 0, 20), Config{Budget: 400}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		xs := r.SliceInt(1, 15, 0, 20)
		if len(xs) >= 4 && xs[len(xs)-1] >= 5 && xs[len(xs)-2] >= 5 && xs[len(xs)-3] >= 5 && xs[len(xs)-4] >= 5 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resTail4.Best).SliceInt(1, 15, 0, 20); !slices.Equal(got, []int64{5, 5, 5, 5}) {
		t.Fatalf("binary-search prefix drop SpanCollection shrunk to %v, want [5 5 5 5]", got)
	}

	// 3. Fixed-length collection: adjacent swaps & element deduplication in both directions.
	fixedTape := buildSliceTape(4, 4, []int64{10, 8, 0, 0}, 0, 20)
	resFixed := checkedShrink(t, fixedTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		xs := r.SliceInt(4, 4, 0, 20)
		cnt := 0
		for _, v := range xs {
			if v >= 7 {
				cnt++
			}
		}
		if cnt >= 2 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resFixed.Best).SliceInt(4, 4, 0, 20); !slices.Equal(got, []int64{0, 0, 7, 7}) {
		t.Fatalf("fixed SpanCollection shrunk to %v, want [0 0 7 7]", got)
	}

	// Non-monotonic element dedup in both directions: binary search on 20 tries 0, 10, 15, 17, 18, 19
	// (never visiting 2), so ONLY SpanCollection element dedup (cmp < 0 and cmp > 0) jumps straight to [2, 2]!
	for _, start := range [][2]int64{{2, 20}, {20, 2}} {
		dedupTape := buildSliceTape(2, 2, []int64{start[0], start[1]}, 0, 30)
		resDedup := checkedShrink(t, dedupTape, Config{Budget: 200}, func(cand Tape) EvalResult {
			r := newRecReplay(cand)
			xs := r.SliceInt(2, 2, 0, 30)
			if (xs[0] == start[0] && xs[1] == start[1]) || (xs[0] == xs[1] && xs[0] >= 2) {
				return EvalResult{Accepted: true, Recorded: r.out}
			}
			return EvalResult{}
		})
		if got := newRecReplay(resDedup.Best).SliceInt(2, 2, 0, 30); !slices.Equal(got, []int64{2, 2}) {
			t.Fatalf("SpanCollection non-monotonic dedup(%v) shrunk to %v, want [2 2]", start, got)
		}
	}

	// Adjacent element swap on non-numeric SpanCollection elements (["z", "a"] -> ["a", "z"]):
	// neither paired-delta nor single-element shrinking can swap non-numeric elements across positions!
	azAlpha := ir.ByteRangeAlphabet('a', 'z')
	swapTape := buildTwoElemColTape(
		func(r *recReplay) { _ = r.Bytes(1, 1, &azAlpha) },
		ir.BytesEvent([]byte("z")),
		ir.BytesEvent([]byte("a")),
	)
	resSwap := checkedShrink(t, swapTape, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		b0 := r.Bytes(1, 1, &azAlpha)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		b1 := r.Bytes(1, 1, &azAlpha)
		r.pop()
		r.pop()
		if (string(b0) == "z" && string(b1) == "a") || (string(b0) == "a" && string(b1) == "z") {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if string(resSwap.Best.Events[2].BytesVal) != "a" || string(resSwap.Best.Events[5].BytesVal) != "z" {
		t.Fatalf("SpanCollection adjacent swap produced [%q %q], want [\"a\" \"z\"]",
			resSwap.Best.Events[2].BytesVal, resSwap.Best.Events[5].BytesVal)
	}

	// Tight-budget shrinkSliceLen probe isolation:
	// (a) Direct suffix minL jump: 32 elements [0..0, 42, 43] with minLen=2 -> [42, 43] in Budget=3.
	sufVals := make([]int64, 32)
	sufVals[30], sufVals[31] = 42, 43
	resSuf := checkedShrink(t, buildSliceTape(2, 40, sufVals, 0, 100), Config{Budget: 3}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		xs := r.SliceInt(2, 40, 0, 100)
		if len(xs) >= 2 && xs[len(xs)-2] == 42 && xs[len(xs)-1] == 43 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resSuf.Best).SliceInt(2, 40, 0, 100); !slices.Equal(got, []int64{42, 43}) {
		t.Fatalf("tight-budget direct suffix minL shrunk to %v (trials=%d), want [42 43]", got, resSuf.Trials)
	}

	// (b) Prefix binary-search length reduction: 64 elements [0..63] requiring prefix [0..16] intact
	//     collapses to len 17 in Budget=12 (ddmin alone starts deleting from index 0 and needs >18 trials).
	prefVals := make([]int64, 64)
	for i := range prefVals {
		prefVals[i] = int64(i)
	}
	resPref := checkedShrink(t, buildSliceTape(0, 64, prefVals, 0, 64), Config{Budget: 12}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		xs := r.SliceInt(0, 64, 0, 64)
		if len(xs) >= 17 && xs[0] == 0 && xs[16] == 16 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resPref.Best).SliceInt(0, 64, 0, 64); len(got) != 17 {
		t.Fatalf("tight-budget prefix binary search shrunk to len=%d (trials=%d), want 17", len(got), resPref.Trials)
	}

	// Open trailing SpanElement from an aborted prefix trace: shrinkOneCollection MUST NOT
	// swap the open tail leftward (every candidate must keep a valid balanced span tree).
	openSwapTape := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""),
			ir.IntEvent(50),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""),
			ir.IntEvent(5), // smaller than 50, but Open!
		},
		Meta: []EventMeta{
			{},
			{}, IntMeta(0, 100, 0), {},
			{}, IntMeta(0, 100, 0),
		},
	}
	resOpenSwap := checkedShrink(t, openSwapTape, Config{Budget: 30}, func(cand Tape) EvalResult {
		if _, bal := ir.BuildSpanTree(cand.Events); !bal {
			t.Fatalf("shrinkOneCollection produced unbalanced span tree from open tail: %+v", cand.Events)
		}
		// Verify Open elements never move before closed elements, and same-length candidates keep both direct children.
		nodes, _ := ir.BuildSpanTree(cand.Events)
		if len(nodes) < 2 || nodes[1].Kind != ir.SpanCollection {
			t.Fatalf("shrinkOneCollection corrupted SpanCollection root: %+v", cand.Events)
		}
		for i := 0; i+1 < len(nodes[1].Children); i++ {
			if nodes[nodes[1].Children[i]].Open {
				t.Fatalf("shrinkOneCollection moved Open element before closed sibling: %+v", cand.Events)
			}
		}
		if len(cand.Events) == len(openSwapTape.Events) && len(nodes[1].Children) != 2 {
			t.Fatalf("shrinkOneCollection corrupted Open trailing element hierarchy: %+v", cand.Events)
		}
		return EvalResult{}
	})
	if resOpenSwap.Best.Digest() != openSwapTape.Digest() {
		t.Fatalf("reject-only openSwapTape mutated best unexpectedly")
	}

	// Open trailing SpanElement dedup negative & positive controls:
	// (1) Closed smaller element (10) CAN replace open larger trailing element (999) without synthesizing PopSpan,
	//     while open larger element (999) never regresses closed smaller element (10).
	openDedupNoRegress := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(10), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(999), // Open!
		},
		Meta: []EventMeta{
			{},
			{}, IntMeta(0, 1000, 0), {},
			{}, IntMeta(0, 1000, 0),
		},
	}
	resOpenNoReg := checkedShrink(t, openDedupNoRegress, Config{Budget: 50}, func(cand Tape) EvalResult {
		if len(cand.Events) != 6 {
			return EvalResult{}
		}
		x0, x1 := cand.Events[2].IntVal, cand.Events[5].IntVal
		if (x0 == 10 || x0 == 999) && x1 == 999 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if resOpenNoReg.Best.Events[2].IntVal != 10 || resOpenNoReg.Best.Events[5].IntVal != 999 {
		t.Fatalf("open element dedup regressed closed element: got (%d,%d), want (10,999)",
			resOpenNoReg.Best.Events[2].IntVal, resOpenNoReg.Best.Events[5].IntVal)
	}
	resClosedIntoOpen := checkedShrink(t, openDedupNoRegress, Config{Budget: 50}, func(cand Tape) EvalResult {
		// Reject single-int binary search on 999 and accept ONLY closed-into-open dedup (len==7, both elements == 10)!
		if len(cand.Events) == 7 && cand.Events[2].IntVal == 10 && cand.Events[5].IntVal == 10 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if len(resClosedIntoOpen.Best.Events) != 7 || resClosedIntoOpen.Best.Events[5].IntVal != 10 {
		t.Fatalf("closed-into-open dedup failed: %+v", resClosedIntoOpen.Best.Events)
	}

	// (2) Open trailing element (10) MUST NEVER be synthetically force-closed with PopSpan into closed slot 0 (999)!
	openDedupNoSyntheticClose := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(999), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(10), // Open!
		},
		Meta: []EventMeta{
			{},
			{}, IntMeta(0, 1000, 0), {},
			{}, IntMeta(0, 1000, 0),
		},
	}
	resOpenNoClose := checkedShrink(t, openDedupNoSyntheticClose, Config{Budget: 50}, func(cand Tape) EvalResult {
		if len(cand.Events) == 6 && cand.Events[2].IntVal == 10 && cand.Events[5].IntVal == 10 {
			t.Fatalf("shrinkOneCollectionOrder synthetically force-closed open trailing element into closed slot 0")
		}
		return EvalResult{}
	})
	if resOpenNoClose.Best.Events[2].IntVal != 999 || resOpenNoClose.Best.Events[5].IntVal != 10 {
		t.Fatalf("open-into-closed negative control unexpectedly mutated best: got (%d,%d), want (999,10)",
			resOpenNoClose.Best.Events[2].IntVal, resOpenNoClose.Best.Events[5].IntVal)
	}

	// Nested Open tail (raw len 3, balanced len 5) MUST NOT replace a 3-event closed element and grow tape!
	openNestedTail := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(10), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.PushSpanEvent(ir.SpanDraw, "x"), ir.IntEvent(1),
		},
		Meta: []EventMeta{
			{},
			{}, IntMeta(0, 100, 0), {},
			{}, {}, IntMeta(0, 100, 0),
		},
	}
	resOpenNested := checkedShrink(t, openNestedTail, Config{Budget: 30}, func(cand Tape) EvalResult {
		if len(cand.Events) > len(openNestedTail.Events) {
			t.Fatalf("open element dedup grew tape from %d to %d events: %+v",
				len(openNestedTail.Events), len(cand.Events), cand.Events)
		}
		return EvalResult{}
	})
	if len(resOpenNested.Best.Events) != len(openNestedTail.Events) {
		t.Fatalf("open nested tail unexpectedly mutated tape")
	}

	// Aborted Open SpanCollection prefix reduction:
	// (a) Variable-length WithSteps(5, 20) crashing at step 3 (n=3 < minLen=5): drops steps 0 & 1
	//     down to the 1 crashing step while keeping lenEv.IntVal == 5, and rejects padded replay.
	openVarAbort := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(5),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(1), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(2), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(99), // Open crash!
		},
		Meta: []EventMeta{
			{}, IntMeta(5, 20, 5),
			{}, IntMeta(0, 100, 0), {},
			{}, IntMeta(0, 100, 0), {},
			{}, IntMeta(0, 100, 0),
		},
	}
	resOpenVar := checkedShrink(t, openVarAbort, Config{Budget: 100}, func(cand Tape) EvalResult {
		if len(cand.Events) >= 2 && cand.Events[1].Kind == ir.EvInt {
			if lv := cand.Events[1].IntVal; lv < 5 || lv > 20 {
				t.Fatalf("openVarAbort proposed out-of-domain lenEv=%d outside [5, 20]", lv)
			}
		}
		c := NewReplayCursor(cand.Events)
		c.EnterSpan(ir.SpanCollection, "")
		nSteps := int(c.Int(5, 20, 5))
		rec := Tape{
			Events: []ir.Event{ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(int64(nSteps))},
			Meta:   []EventMeta{{}, IntMeta(5, 20, 5)},
		}
		for i := range nSteps {
			c.EnterSpan(ir.SpanAction, "")
			v := c.Int(0, 100, 0)
			rec.Events = append(rec.Events, ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(v))
			rec.Meta = append(rec.Meta, EventMeta{}, IntMeta(0, 100, 0))
			if v >= 50 {
				// Aborted crash leaves SpanAction and SpanCollection Open!
				return EvalResult{Accepted: true, Recorded: rec}
			}
			c.PopSpan()
			rec.Events = append(rec.Events, ir.PopSpanEvent())
			rec.Meta = append(rec.Meta, EventMeta{})
			if i == nSteps-1 && len(cand.Events) == 2 {
				// Non-aborting padding path when Step 1 drops all actions: produces MORE events
				// than openVarAbort, so shrinkOneCollection's acceptRec (len < prevLen) MUST reject it!
				rec.Events = append(rec.Events, ir.PopSpanEvent())
				rec.Meta = append(rec.Meta, EventMeta{})
				return EvalResult{Accepted: true, Recorded: rec}
			}
		}
		return EvalResult{}
	})
	// Expected: [Push(Col), Int(5), Push(Action), Int(50)] (1 executed step, lenEv==5).
	if len(resOpenVar.Best.Events) != 4 || resOpenVar.Best.Events[1].IntVal != 5 || resOpenVar.Best.Events[3].IntVal != 50 {
		t.Fatalf("open variable SpanCollection prefix shrink produced %+v, want [Push(Col), Int(5), Push(Action), Int(50)]",
			resOpenVar.Best.Events)
	}

	// (b) Fixed-length WithSteps(10, 10) (lenIdx < 0) crashing at step 4 (n=4 open): drops steps 0..2 down to 1 step.
	openFixAbort := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(1), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(2), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(3), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(99), // Open crash!
		},
		Meta: []EventMeta{
			{},
			{}, IntMeta(0, 100, 0), {},
			{}, IntMeta(0, 100, 0), {},
			{}, IntMeta(0, 100, 0), {},
			{}, IntMeta(0, 100, 0),
		},
	}
	resOpenFix := checkedShrink(t, openFixAbort, Config{Budget: 100}, func(cand Tape) EvalResult {
		c := NewReplayCursor(cand.Events)
		c.EnterSpan(ir.SpanCollection, "")
		rec := Tape{
			Events: []ir.Event{ir.PushSpanEvent(ir.SpanCollection, "")},
			Meta:   []EventMeta{{}},
		}
		for range 10 {
			c.EnterSpan(ir.SpanAction, "")
			v := c.Int(0, 100, 0)
			rec.Events = append(rec.Events, ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(v))
			rec.Meta = append(rec.Meta, EventMeta{}, IntMeta(0, 100, 0))
			if v >= 50 {
				return EvalResult{Accepted: true, Recorded: rec}
			}
			c.PopSpan()
			rec.Events = append(rec.Events, ir.PopSpanEvent())
			rec.Meta = append(rec.Meta, EventMeta{})
		}
		return EvalResult{}
	})
	// Expected: [Push(Col), Push(Action), Int(50)] (1 executed step).
	if len(resOpenFix.Best.Events) != 3 || resOpenFix.Best.Events[2].IntVal != 50 {
		t.Fatalf("open fixed SpanCollection prefix shrink produced %+v, want [Push(Col), Push(Action), Int(50)]",
			resOpenFix.Best.Events)
	}

	// (c) Open variable-length SpanCollection aborting BEFORE pushing child #k (lenEv.IntVal > len(elems),
	//     modeling a Driver Pre(&m) panic at step k < n after k closed SpanActions, including leading
	//     arm-0 Noise steps that neither Choice shrinking nor Pass 5A can delete):
	//     [Noise(), Noise(), Accum(25)] with lenEv=4 (min=1, max=8) -> [Accum(10)] with lenEv=2!
	openPreStepAbort := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(4),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.ChoiceEvent(0),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.ChoiceEvent(0),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.ChoiceEvent(1),
			ir.PushSpanEvent(ir.SpanBranch, "1"),
			ir.IntEvent(25),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			IntMeta(1, 8, 1),
			{}, ChoiceMeta([]uint32{1, 1}), {}, {}, {},
			{}, ChoiceMeta([]uint32{1, 1}), {}, {}, {},
			{}, ChoiceMeta([]uint32{1, 1}), {}, IntMeta(0, 40, 0), {}, {},
		},
	}
	resOpenPreStep := checkedShrink(t, openPreStepAbort, Config{Budget: 200}, func(cand Tape) EvalResult {
		c := NewReplayCursor(cand.Events)
		c.EnterSpan(ir.SpanCollection, "")
		nSteps := int(c.Int(1, 8, 1))
		rec := Tape{
			Events: []ir.Event{ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(int64(nSteps))},
			Meta:   []EventMeta{{}, IntMeta(1, 8, 1)},
		}
		state := int64(0)
		executed := 0
		for executed < nSteps {
			if state >= 10 {
				// Pre(&m) panic before pushing SpanAction leaves SpanCollection open with lenEv == nSteps > executed!
				return EvalResult{Accepted: true, Recorded: rec}
			}
			opIdx, _, hasAct := c.PeekNextActionOp()
			if !hasAct {
				break
			}
			c.EnterSpan(ir.SpanAction, "")
			_, _ = c.Choice([]uint32{1, 1})
			rec.Events = append(rec.Events, ir.PushSpanEvent(ir.SpanAction, ""), ir.ChoiceEvent(opIdx))
			rec.Meta = append(rec.Meta, EventMeta{}, ChoiceMeta([]uint32{1, 1}))
			if opIdx == 0 {
				c.EnterSpan(ir.SpanBranch, "0")
				c.PopSpan()
				rec.Events = append(rec.Events, ir.PushSpanEvent(ir.SpanBranch, "0"), ir.PopSpanEvent())
				rec.Meta = append(rec.Meta, EventMeta{}, EventMeta{})
			} else {
				c.EnterSpan(ir.SpanBranch, "1")
				v := c.Int(0, 40, 0)
				c.PopSpan()
				state += v
				rec.Events = append(rec.Events, ir.PushSpanEvent(ir.SpanBranch, "1"), ir.IntEvent(v), ir.PopSpanEvent())
				rec.Meta = append(rec.Meta, EventMeta{}, IntMeta(0, 40, 0), EventMeta{})
			}
			c.PopSpan()
			rec.Events = append(rec.Events, ir.PopSpanEvent())
			rec.Meta = append(rec.Meta, EventMeta{})
			executed++
		}
		return EvalResult{}
	})
	// Expected: [Push(Col), Int(2), Push(Action), Choice(1), Push(Branch,"1"), Int(10), Pop, Pop] (len == 8).
	if len(resOpenPreStep.Best.Events) != 8 ||
		resOpenPreStep.Best.Events[1].IntVal != 2 ||
		resOpenPreStep.Best.Events[3].UintVal != 1 ||
		resOpenPreStep.Best.Events[5].IntVal != 10 {
		t.Fatalf("open pre-step SpanCollection prefix shrink produced %+v, want single Accum(10) with lenEv=2",
			resOpenPreStep.Best.Events)
	}

	// (d) Boundary & safety guards on open-prefix SpanCollection length reduction & open lenEv headers:
	//     1. Real ReplayCursor open-prefix `len(keep) >= minLen` (`minLen = 1`) preceded by a coupled `SpanDraw`
	//        header (`col.Start == 3`, `bodyStart == 4 != 1`):
	//        - When `nSteps == 1` (`step0 == 2`), ReplayCursor trims surplus `step1` and fails to abort early,
	//          padding out to EXACT equal length `len(rec.Events) == prevLen` (10 events), so BOTH Pass 1B and Pass 4
	//          (`shrinkIntAt` on open `lenEv`) MUST reject equal-length (`== prevLen`) and bloated (`> prevLen`)
	//          diverged replays, while Pass 3 (`shrinkCoupledInts`) and Pass 6 (`shrinkPairedDelta`) MUST treat
	//          open `SpanCollection` `lenEv` as structural (never coupling `hdr=2` with `lenEv=2` or transferring
	//          delta from `lenEv` into payload `Int(10)`!).
	openPadGeMin := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "hdr"), ir.IntEvent(2), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(2),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(2), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(10), // Open, prevLen == 10!
		},
		Meta: []EventMeta{
			{}, IntMeta(0, 10, 0), {},
			{}, IntMeta(1, 5, 1),
			{}, IntMeta(0, 100, 0), {},
			{}, IntMeta(0, 100, 0),
		},
	}
	resOpenPadGeMin := checkedShrink(t, openPadGeMin, Config{Budget: 100}, func(cand Tape) EvalResult {
		c := NewReplayCursor(cand.Events)
		c.EnterSpan(ir.SpanDraw, "hdr")
		hdr := c.Int(0, 10, 0)
		c.PopSpan()
		if hdr != 2 {
			// Pin hdr == 2 so Pass 3 coupling (hdr=2, lenEv=2)->(1,1) would succeed if open lenEv were coupled!
			return EvalResult{}
		}
		c.EnterSpan(ir.SpanCollection, "")
		nSteps := int(c.Int(1, 5, 1))
		rec := Tape{
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanDraw, "hdr"), ir.IntEvent(hdr), ir.PopSpanEvent(),
				ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(int64(nSteps)),
			},
			Meta: []EventMeta{
				{}, IntMeta(0, 10, 0), {},
				{}, IntMeta(1, 5, 1),
			},
		}
		for i := range nSteps {
			c.EnterSpan(ir.SpanAction, "")
			v := c.Int(0, 100, 0)
			rec.Events = append(rec.Events, ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(v))
			rec.Meta = append(rec.Meta, EventMeta{}, IntMeta(0, 100, 0))
			if i == 1 && v >= 10 {
				// Aborts open inside step 1 at exact 10 events!
				return EvalResult{Accepted: true, Recorded: rec}
			}
			c.PopSpan()
			rec.Events = append(rec.Events, ir.PopSpanEvent())
			rec.Meta = append(rec.Meta, EventMeta{})
		}
		// When nSteps == 1 (Step 1 skipped by Pass 1B subset drop or Pass 4 open-lenEv shrink), closes
		// SpanCollection and draws a 1-event tail failing at exact equal length `len(rec.Events) == 10 == prevLen`!
		if nSteps == 1 {
			c.PopSpan()
			rec.Events = append(rec.Events, ir.PopSpanEvent(), ir.IntEvent(99))
			rec.Meta = append(rec.Meta, EventMeta{}, IntMeta(0, 100, 0))
			return EvalResult{Accepted: true, Recorded: rec}
		}
		return EvalResult{}
	})
	// step0 shrinks `2 -> 0`, step1 stays `10` (NOT inflated to `11` by Pass 6 paired-delta from `lenEv`!),
	// and `lenEv` stays `2` (NOT padded to closed 10-event replay by Pass 1B, Pass 3, or Pass 4)!
	if len(resOpenPadGeMin.Best.Events) != 10 ||
		resOpenPadGeMin.Best.Events[4].IntVal != 2 ||
		resOpenPadGeMin.Best.Events[6].IntVal != 0 ||
		resOpenPadGeMin.Best.Events[9].IntVal != 10 {
		t.Fatalf("openPadGeMin accepted padded/coupled/delta-corrupted replay: %+v",
			resOpenPadGeMin.Best.Events)
	}

	// Also verify Pass 6 paired-delta never transfers `+1` out of open `lenEv` (`3 -> 2`) into payload `Int(9 -> 10)`
	// under nil-Recorded evaluation!
	openNilRecDelta := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(3),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(9),
		},
		Meta: []EventMeta{
			{}, IntMeta(1, 5, 1),
			{}, IntMeta(0, 20, 0),
		},
	}
	resNilRecDelta := checkedShrink(t, openNilRecDelta, Config{Budget: 40}, func(cand Tape) EvalResult {
		if len(cand.Events) == 4 && cand.Events[1].IntVal+cand.Events[3].IntVal == 12 && cand.Events[3].IntVal >= 9 {
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	if resNilRecDelta.Best.Events[1].IntVal != 3 || resNilRecDelta.Best.Events[3].IntVal != 9 {
		t.Fatalf("Pass 6 paired-delta transferred across structural open SpanCollection lenEv: %+v",
			resNilRecDelta.Best.Events)
	}

	// Stateless causal open -> closed SpanCollection transition mid-shrinkIntAt binary search:
	// n in [1, 10], each element draws v in [0, 100], and when k == 2 and xs[0], xs[1], v >= 1,
	// trial fails (if n >= 6, draws 9 extra Ints inside element #2 and aborts open at len=19,
	// if n <= 5, finishes all n elements and closes SpanCollection at len=18 < 19 for n=5).
	// Once mid=5 closes SpanCollection, shrinkIntAt MUST NOT mutate the newly closed length
	// header standalone, and subsequent Pass 1B deletes trailing elements down to closed [1, 1, 1].
	openToClosedProg := func(r *recReplay) bool {
		r.push(ir.SpanCollection, "", EventMeta{})
		n := int(r.Int(1, 10, 1))
		failed := false
		var xs [10]int64
		for k := 0; k < n; k++ {
			r.push(ir.SpanElement, "", EventMeta{})
			v := r.Int(0, 100, 0)
			if k < len(xs) {
				xs[k] = v
			}
			if k == 2 && xs[0] >= 1 && xs[1] >= 1 && v >= 1 {
				failed = true
				if n >= 6 {
					for range 9 {
						_ = r.Int(0, 10, 0)
					}
					return true
				}
			}
			r.pop()
		}
		r.pop()
		return failed
	}
	openToClosedInit := recordTape(func(r *recReplay) {
		_ = openToClosedProg(r)
	},
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.IntEvent(9),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1),
	)
	resOpenToClosed := checkedShrink(t, openToClosedInit, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		if openToClosedProg(r) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resOpenToClosed.Best).SliceInt(1, 10, 0, 100); !slices.Equal(got, []int64{1, 1, 1}) {
		t.Fatalf("open -> closed SpanCollection transition shrunk to %v, want [1 1 1]", got)
	}

	//     2. `stepPastLen` equal-length (`len(rec.Events) == prevLen`) padding rejection AND non-zero `col.Start > 0`
	//        (`bodyStart == 4 != 1` via leading `SpanDraw` header)!
	openStepPastPad := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(3),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(1), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(2), ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{}, IntMeta(1, 5, 1),
			{}, IntMeta(0, 10, 0), {},
			{}, IntMeta(0, 10, 0), {},
		},
	}
	resStepPastPad := checkedShrinkOpts(t, openStepPastPad, Config{Budget: 50}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if cand.Events[1].IntVal == 2 && len(cand.Events) == 5 {
			// Diverged replay on stepPastLen=2 pads back out to EXACT equal length 8 == prevLen!
			bloatedEq := Tape{
				Events: make([]ir.Event, len(openStepPastPad.Events)),
				Meta:   make([]EventMeta, len(openStepPastPad.Events)),
			}
			for i := range bloatedEq.Events {
				bloatedEq.Events[i] = ir.IntEvent(int64(i))
			}
			return EvalResult{Accepted: true, Recorded: bloatedEq}
		}
		return EvalResult{}
	})
	if len(resStepPastPad.Best.Events) != len(openStepPastPad.Events) {
		t.Fatalf("stepPastLen accepted equal-length padded replay of len %d == %d",
			len(resStepPastPad.Best.Events), len(openStepPastPad.Events))
	}

	//     3. Exact `stepPastLen = len(keep) + 1` under tight budget (`Budget: 5` on `[Noise, Accum(10)]` with `lenEv=3`
	//        and leading `SpanDraw` so `col.Start == 3`, `bodyStart == 4 != 1`), plus strict `col.Open` and
	//        `lenEv > int64(len(elems))` guards!
	tightPreStep := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "lead"), ir.IntEvent(0), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(3),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(0), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(10), ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{}, IntMeta(0, 5, 0), {},
			{}, IntMeta(1, 8, 1),
			{}, IntMeta(0, 20, 0), {},
			{}, IntMeta(0, 20, 0), {},
		},
	}
	// Probes: #1 empty `keep=[]`, #2..#3 prefix `keep=[0]` (`lenEv=1,2`), #4..#5 ddmin `keep=[10]` (`lenEv=1,2`) -> ACCEPTED in 5 trials before Pass 4!
	resTightPreStep := checkedShrink(t, tightPreStep, Config{Budget: 5}, func(cand Tape) EvalResult {
		if len(cand.Events) == 8 && cand.Events[4].IntVal == 2 && cand.Events[6].IntVal == 10 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if len(resTightPreStep.Best.Events) != 8 || resTightPreStep.Best.Events[4].IntVal != 2 {
		t.Fatalf("tight-budget stepPastLen (bodyStart=4) failed to reach lenEv=2 in 5 trials: %+v",
			resTightPreStep.Best.Events)
	}

	// Closed `SpanCollection` (`col.Open == false`) with stale `lenEv = 5 > len(elems) = 2` MUST NEVER probe `len(keep)+1`!
	closedStaleLen := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(5),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(0), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(10), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{}, IntMeta(1, 8, 1),
			{}, IntMeta(0, 20, 0), {},
			{}, IntMeta(0, 20, 0), {},
			{},
		},
	}
	checkedShrinkOpts(t, closedStaleLen, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
		if len(cand.Events) < len(closedStaleLen.Events) {
			nodes, _ := ir.BuildSpanTree(cand.Events)
			if len(nodes) >= 2 && cand.Events[1].IntVal != int64(len(nodes[1].Children)) {
				t.Fatalf("closed SpanCollection proposed desynced stepPastLen=%d for %d children",
					cand.Events[1].IntVal, len(nodes[1].Children))
			}
		}
		return EvalResult{}
	})

	// `!ok` guard before `stepPastLen`: when `baseTargetLen` (`len(keep) = 2`) ALREADY succeeds via a shorter
	// diverged `Recorded` (`len = 8 < prevLen = 11`, with `Recorded.Events[1].IntVal = 3 > 2`), `stepPastLen`
	// MUST NOT run a second probe that overwrites `ok = false` on stale pre-resync element offsets!
	divBaseAcceptTape := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(4),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(1), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(2), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(10), ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{}, IntMeta(1, 8, 1),
			{}, IntMeta(0, 20, 0), {},
			{}, IntMeta(0, 20, 0), {},
			{}, IntMeta(0, 20, 0), {},
		},
	}
	resDivBase := checkedShrinkOpts(t, divBaseAcceptTape, Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		// Accept 2-elem `[2, 10]` at `baseTargetLen = 2` with a shorter diverged Recorded (`len = 8 < 11`, `lenEv = 4 > len(elems)=3`),
		// while rejecting `lenEv == 3` on `[2, 10]` and also accepting 1-elem `[10]` at `lenEv = 2`:
		if len(cand.Events) == 8 && cand.Events[1].IntVal == 2 && cand.Events[6].IntVal == 10 {
			rec := cand.Clone()
			rec.Events[1].IntVal = 4
			return EvalResult{Accepted: true, Recorded: rec}
		}
		if len(cand.Events) == 5 && cand.Events[1].IntVal == 2 && cand.Events[3].IntVal == 10 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if len(resDivBase.Best.Events) != 5 || resDivBase.Best.Events[1].IntVal != 2 {
		t.Fatalf("diverged baseTargetLen acceptance failed to resync and reach 1-elem [10]: %+v",
			resDivBase.Best.Events)
	}

	equalLenOpen := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(2), // lenEv == len(elems) == 2 (abort occurred inside child #1, NOT pre-step #2!)
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(0), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(10),
		},
		Meta: []EventMeta{
			{}, IntMeta(1, 8, 1),
			{}, IntMeta(0, 20, 0), {},
			{}, IntMeta(0, 20, 0),
		},
	}
	checkedShrink(t, equalLenOpen, Config{Budget: 30}, func(cand Tape) EvalResult {
		if len(cand.Events) == 4 && cand.Events[1].IntVal > 1 {
			t.Fatalf("equalLenOpen (lenEv==len(elems)) illegitimately probed stepPastLen=%d on 1-elem subset",
				cand.Events[1].IntVal)
		}
		return EvalResult{}
	})

	//     4. Upper-domain `stepPastLen <= mx` boundary (`stepPastLen == mx` probed vs `stepPastLen > mx` refused)
	//        plus non-vacuous 4->3->1 dynamic `mx` narrowing (`mx: 8 -> 2`, refusing `stepPastLen=3 > 2` on 2-elem
	//        subsets AND succeeding with `stepPastLen=2 <= 2` on 1-elem `[10]` across both exact-digest in-place
	//        resync and diverged-digest `findSpanByOrd` resync!).
	for _, maxAllow := range []int64{2, 1} {
		staleLenTape := Tape{
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanCollection, ""),
				ir.IntEvent(5), // stale/unclamped > mx
				ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(0), ir.PopSpanEvent(),
				ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(10), ir.PopSpanEvent(),
			},
			Meta: []EventMeta{
				{}, IntMeta(1, maxAllow, 1),
				{}, IntMeta(0, 20, 0), {},
				{}, IntMeta(0, 20, 0), {},
			},
		}
		resStale := checkedShrinkOpts(t, staleLenTape, Config{Budget: 20}, shrinkAuditOpts{allowMalformedSeed: true}, func(cand Tape) EvalResult {
			if len(cand.Events) < len(staleLenTape.Events) && cand.Events[1].IntVal > maxAllow {
				t.Fatalf("stepPastLen proposed out-of-domain lenEv=%d > mx=%d", cand.Events[1].IntVal, maxAllow)
			}
			if cand.Events[1].IntVal == 2 && len(cand.Events) == 5 && cand.Events[3].IntVal == 10 {
				return EvalResult{Accepted: true, Recorded: cand}
			}
			return EvalResult{}
		})
		if maxAllow == 2 && (len(resStale.Best.Events) != 5 || resStale.Best.Events[1].IntVal != 2) {
			t.Fatalf("stepPastLen == mx (2) failed to shrink: %+v", resStale.Best.Events)
		}
	}

	for _, divergeOnStep1 := range []bool{false, true} {
		for _, narrowedMx := range []int64{2, 1} {
			dynMxTape := Tape{
				Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanCollection, ""),
					ir.IntEvent(5),
					ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(15), ir.PopSpanEvent(),
					ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(20), ir.PopSpanEvent(),
					ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(30), ir.PopSpanEvent(),
					ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(40), ir.PopSpanEvent(),
				},
				Meta: []EventMeta{
					{}, IntMeta(1, 8, 1),
					{}, IntMeta(0, 50, 0), {},
					{}, IntMeta(0, 50, 0), {},
					{}, IntMeta(0, 50, 0), {},
					{}, IntMeta(0, 50, 0), {},
				},
			}
			narrowed := false
			resDynMx := checkedShrinkOpts(t, dynMxTape, Config{Budget: 5}, shrinkAuditOpts{
				allowMalformedRecorded: true,
				nonCausalOrStateful:    true,
			}, func(cand Tape) EvalResult {
				if narrowed && len(cand.Events) < 8 && cand.Events[1].IntVal > narrowedMx {
					t.Fatalf("dynamic mx resync (diverge=%v, mx=%d) proposed out-of-domain lenEv=%d",
						divergeOnStep1, narrowedMx, cand.Events[1].IntVal)
				}
				// Stage 2 probe 1 (`mid = 2`): accept `[15, 20]` at `stepPastLen = 3`, narrowing `Meta[1]` to `narrowedMx`:
				if !narrowed && len(cand.Events) == 8 && cand.Events[1].IntVal == 3 &&
					cand.Events[3].IntVal == 15 && cand.Events[6].IntVal == 20 {
					narrowed = true
					rec := cand.Clone()
					if divergeOnStep1 {
						rec.Events[6].IntVal = 21
					}
					rec.Meta[1] = IntMeta(1, narrowedMx, 1)
					return EvalResult{Accepted: true, Recorded: rec}
				}
				// Stage 2 probe 2 (`mid = 1`): `[15]` at `stepPastLen = 2` (probed iff `2 <= narrowedMx`!):
				if narrowed && len(cand.Events) == 5 && cand.Events[1].IntVal == 2 && cand.Events[3].IntVal == 15 {
					return EvalResult{Accepted: true, Recorded: cand}
				}
				return EvalResult{}
			})
			if !narrowed {
				t.Fatalf("dynamic mx resync (diverge=%v, mx=%d) missed 2-elem step", divergeOnStep1, narrowedMx)
			}
			if narrowedMx == 2 && (len(resDynMx.Best.Events) != 5 || resDynMx.Best.Events[1].IntVal != 2) {
				t.Fatalf("dynamic mx resync (diverge=%v, mx=2) failed to reach 1-elem [15] at lenEv=2: %+v",
					divergeOnStep1, resDynMx.Best.Events)
			}
		}
	}

	// Metadata-aware Pass 5A ordering & dedup regressions:
	// (a) IEEE-754 float dedup: [-1.0, NaN] -> [-1.0, -1.0] (never [NaN, NaN]), and [-1.0, 1000.0] -> [-1.0, -1.0].
	max64NaN, _ := ir.FloatMaxRank(64, ir.FloatNaN)
	fColNaN := buildTwoElemColTape(
		func(r *recReplay) { _ = r.Float64(ir.FloatNaN, 0, max64NaN) },
		ir.Float64Event(-1.0),
		ir.Float64Event(math.NaN()),
	)
	resFColNaN := checkedShrink(t, fColNaN, Config{Budget: 200}, func(cand Tape) EvalResult {
		x0 := math.Float64frombits(cand.Events[2].UintVal)
		x1 := math.Float64frombits(cand.Events[5].UintVal)
		if (x0 <= -1.0 || math.IsNaN(x0)) && (x1 <= -1.0 || math.IsNaN(x1)) {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if x0, x1 := math.Float64frombits(resFColNaN.Best.Events[2].UintVal), math.Float64frombits(resFColNaN.Best.Events[5].UintVal); x0 != -1.0 || x1 != -1.0 {
		t.Fatalf("Float64 collection [-1.0, NaN] regressed to (%g, %g), want (-1, -1)", x0, x1)
	}

	max64InfNaN, _ := ir.FloatMaxRank(64, ir.FloatInf|ir.FloatNaN)
	fColNegInfNaN := buildTwoElemColTape(
		func(r *recReplay) { _ = r.Float64(ir.FloatInf|ir.FloatNaN, 0, max64InfNaN) },
		ir.Float64Event(math.Inf(-1)),
		ir.Float64Event(math.NaN()),
	)
	resFColNegInfNaN := checkedShrink(t, fColNegInfNaN, Config{Budget: 200}, func(cand Tape) EvalResult {
		x0 := math.Float64frombits(cand.Events[2].UintVal)
		x1 := math.Float64frombits(cand.Events[5].UintVal)
		if (math.IsInf(x0, -1) || math.IsNaN(x0)) && (math.IsInf(x1, -1) || math.IsNaN(x1)) {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if x0, x1 := math.Float64frombits(resFColNegInfNaN.Best.Events[2].UintVal), math.Float64frombits(resFColNegInfNaN.Best.Events[5].UintVal); !math.IsInf(x0, -1) || !math.IsInf(x1, -1) {
		t.Fatalf("Float64 collection [-Inf, NaN] regressed to (%g, %g), want (-Inf, -Inf)", x0, x1)
	}

	max64Fin, _ := ir.FloatMaxRank(64, 0)
	fColMag := buildTwoElemColTape(
		func(r *recReplay) { _ = r.Float64(0, 0, max64Fin) },
		ir.Float64Event(-1.0),
		ir.Float64Event(1000.0),
	)
	resFColMag := checkedShrink(t, fColMag, Config{Budget: 200}, func(cand Tape) EvalResult {
		x0 := math.Float64frombits(cand.Events[2].UintVal)
		x1 := math.Float64frombits(cand.Events[5].UintVal)
		if (x0 <= -1.0 || x0 >= 1000.0) && (x1 <= -1.0 || x1 >= 1000.0) {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if x0, x1 := math.Float64frombits(resFColMag.Best.Events[2].UintVal), math.Float64frombits(resFColMag.Best.Events[5].UintVal); x0 != -1.0 || x1 != -1.0 {
		t.Fatalf("Float64 collection [-1.0, 1000.0] regressed to (%g, %g), want (-1, -1)", x0, x1)
	}

	// (b) Custom ShrinkTo(500) Int & Uint collections: Pass 5A and Pass 6 MUST NOT oscillate on [400, 499] -> [500, 399].
	intTgtCol := buildTwoElemColTape(
		func(r *recReplay) { _ = r.Int(0, 1000, 500) },
		ir.IntEvent(400),
		ir.IntEvent(499),
	)
	resIntTgtCol := checkedShrink(t, intTgtCol, Config{Budget: 200}, func(cand Tape) EvalResult {
		if cand.Events[2].IntVal+cand.Events[5].IntVal == 899 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if resIntTgtCol.Best.Events[2].IntVal != 500 || resIntTgtCol.Best.Events[5].IntVal != 399 {
		t.Fatalf("ShrinkTo(500) Int collection oscillated to (%d, %d), want (500, 399)",
			resIntTgtCol.Best.Events[2].IntVal, resIntTgtCol.Best.Events[5].IntVal)
	}

	uintTgtCol := buildTwoElemColTape(
		func(r *recReplay) { _ = r.Uint(0, 1000, 500) },
		ir.UintEvent(400),
		ir.UintEvent(499),
	)
	resUintTgtCol := checkedShrink(t, uintTgtCol, Config{Budget: 200}, func(cand Tape) EvalResult {
		if cand.Events[2].UintVal+cand.Events[5].UintVal == 899 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if resUintTgtCol.Best.Events[2].UintVal != 500 || resUintTgtCol.Best.Events[5].UintVal != 399 {
		t.Fatalf("ShrinkTo(500) Uint collection oscillated to (%d, %d), want (500, 399)",
			resUintTgtCol.Best.Events[2].UintVal, resUintTgtCol.Best.Events[5].UintVal)
	}

	// (c) Default UTF8Alphabet ('a' target) and custom ByteAlphabet ('z' target) collection ordering never regress.
	u8A := ir.UTF8Alphabet()
	strCol := buildTwoElemColTape(
		func(r *recReplay) { _ = r.Runes(1, 1, &u8A) },
		ir.RunesEvent("a"),
		ir.RunesEvent("\x00"),
	)
	resStrCol := checkedShrink(t, strCol, Config{Budget: 100}, func(cand Tape) EvalResult {
		s0, s1 := cand.Events[2].StrVal, cand.Events[5].StrVal
		if s0 == "\x00" || s1 == "\x00" {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if resStrCol.Best.Events[2].StrVal != "a" || resStrCol.Best.Events[5].StrVal != "\x00" {
		t.Fatalf("UTF8Alphabet collection [\"a\", \"\\x00\"] regressed to [%q, %q], want [\"a\", \"\\x00\"]",
			resStrCol.Best.Events[2].StrVal, resStrCol.Best.Events[5].StrVal)
	}

	revBA := ir.CustomByteAlphabet([]byte{'z', 'y', 'x'})
	byteCustCol := buildTwoElemColTape(
		func(r *recReplay) { _ = r.Bytes(1, 1, &revBA) },
		ir.BytesEvent([]byte("z")),
		ir.BytesEvent([]byte("x")),
	)
	resByteCustCol := checkedShrink(t, byteCustCol, Config{Budget: 100}, func(cand Tape) EvalResult {
		b0, b1 := string(cand.Events[2].BytesVal), string(cand.Events[5].BytesVal)
		if b0 == "x" || b1 == "x" {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if string(resByteCustCol.Best.Events[2].BytesVal) != "z" || string(resByteCustCol.Best.Events[5].BytesVal) != "x" {
		t.Fatalf("CustomByteAlphabet collection [\"z\", \"x\"] regressed to [%q, %q], want [\"z\", \"x\"]",
			resByteCustCol.Best.Events[2].BytesVal, resByteCustCol.Best.Events[5].BytesVal)
	}
}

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
	resDep1 := checkedShrink(t, depInit, Config{Budget: 300}, func(cand Tape) EvalResult {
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
	resDep2 := checkedShrink(t, depMinInit, Config{Budget: 200}, func(cand Tape) EvalResult {
		return evalDepSorted(cand, 10, 11)
	})
	if resDep2.Best.Events[2].IntVal != 10 || resDep2.Best.Events[5].IntVal != 11 {
		t.Fatalf("DepSlice [10,11] regressed to [%d,%d], want [10,11]",
			resDep2.Best.Events[2].IntVal, resDep2.Best.Events[5].IntVal)
	}

	// Heterogeneous targets: elem[0] tgt=0, elem[1] tgt=50.
	// [20, 50] must NOT swap/oscillate, whereas [50, 20] must swap directly to [20, 50].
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
	resHetMin := checkedShrink(t, hetMin, Config{Budget: 200}, evalHeteroTgt)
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
	resHetRev := checkedShrink(t, hetRev, Config{Budget: 200}, evalHeteroTgt)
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
	resNoRegJ := checkedShrink(t, make2ElemCol(20, 20, 80, 80, 0, 100), Config{Budget: 100}, func(cand Tape) EvalResult {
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
	resNoRegI := checkedShrink(t, make2ElemCol(20, 20, 80, 80, 0, 100), Config{Budget: 100}, func(cand Tape) EvalResult {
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
	resOpp := checkedShrink(t, make2ElemCol(0, 0, 10, 10, 10, 0), Config{Budget: 100}, func(cand Tape) EvalResult {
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
	resDepBytes := checkedShrink(t, depBytesInit, Config{Budget: 100}, evalDepBytesMin)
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
	resDepRunes := checkedShrink(t, depRunesInit, Config{Budget: 100}, evalDepRunesMin)
	if resDepRunes.Best.Events[2].StrVal != "aaa" || resDepRunes.Best.Events[5].StrVal != "z" {
		t.Fatalf("DepSlice Runes minLen regressed to [%q, %q], want [\"aaa\", \"z\"]",
			resDepRunes.Best.Events[2].StrVal, resDepRunes.Best.Events[5].StrVal)
	}

	// Already-minimal heterogeneous DepSlice fixpoint (0 trials) on:
	// 1) ["aaa" (minLen=3), "a" (minLen=1)] for Bytes and Runes (short < minLen penalty prevents swapping "a" into slot 0),
	// 2) ["z" (custom "zyx" target idx 0), "\x00" (general)] for Bytes and Runes (out-of-alphabet penalty prevents swapping "\x00" into slot 0),
	// 3) 2-element SpanCollection leftward swap of [Int(99)] (subtree comp=2) ahead of [OwnedSubslice + Int(0)] (subtree comp=3).
	depBytesTargetInit := recordTape(func(r *recReplay) {
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Bytes(3, 3, &azB)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Bytes(1, 3, &azB)
		r.pop()
		r.pop()
	},
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("aaa")), ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("a")), ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	)
	if res := checkedShrink(t, depBytesTargetInit, Config{Budget: 20}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Bytes(3, 3, &azB)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Bytes(1, 3, &azB)
		r.pop()
		r.pop()
		return EvalResult{Accepted: true, Recorded: r.out}
	}); res.Trials != 0 {
		t.Fatalf("already-minimal DepSlice Bytes [\"aaa\", \"a\"] consumed %d trials, want 0", res.Trials)
	}

	depRunesTargetInit := recordTape(func(r *recReplay) {
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Runes(3, 3, &azR)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Runes(1, 3, &azR)
		r.pop()
		r.pop()
	},
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.RunesEvent("aaa"), ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.RunesEvent("a"), ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	)
	if res := checkedShrink(t, depRunesTargetInit, Config{Budget: 20}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Runes(3, 3, &azR)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Runes(1, 3, &azR)
		r.pop()
		r.pop()
		return EvalResult{Accepted: true, Recorded: r.out}
	}); res.Trials != 0 {
		t.Fatalf("already-minimal DepSlice Runes [\"aaa\", \"a\"] consumed %d trials, want 0", res.Trials)
	}

	zyxB := ir.CustomByteAlphabet([]byte{'z', 'y', 'x'})
	depBytesOOBInit := recordTape(func(r *recReplay) {
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Bytes(1, 1, &zyxB)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Bytes(1, 1, nil)
		r.pop()
		r.pop()
	},
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("z")), ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte{0}), ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	)
	if res := checkedShrink(t, depBytesOOBInit, Config{Budget: 20}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Bytes(1, 1, &zyxB)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Bytes(1, 1, nil)
		r.pop()
		r.pop()
		return EvalResult{Accepted: true, Recorded: r.out}
	}); res.Trials != 0 {
		t.Fatalf("already-minimal DepSlice Bytes [\"z\", \"\\x00\"] consumed %d trials, want 0", res.Trials)
	}

	zyxR := ir.CustomRuneAlphabet("zyx")
	nulToZR := mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{{Lo: 0, Hi: 'Z', Stride: 1}}})
	depRunesOOBInit := recordTape(func(r *recReplay) {
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Runes(1, 1, &zyxR)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Runes(1, 1, &nulToZR)
		r.pop()
		r.pop()
	},
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.RunesEvent("z"), ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.RunesEvent("\x00"), ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	)
	if res := checkedShrink(t, depRunesOOBInit, Config{Budget: 20}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Runes(1, 1, &zyxR)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		_ = r.Runes(1, 1, &nulToZR)
		r.pop()
		r.pop()
		return EvalResult{Accepted: true, Recorded: r.out}
	}); res.Trials != 0 {
		t.Fatalf("already-minimal DepSlice Runes [\"z\", \"\\x00\"] consumed %d trials, want 0", res.Trials)
	}

	subElemEvs, subElemMeta := EncodeSubsliceSpan("", SubsliceMeta(4, 1, 1), []int{0}, true)
	colSubSwapInit := Tape{
		Events: slices.Concat(
			[]ir.Event{ir.PushSpanEvent(ir.SpanCollection, ""), ir.PushSpanEvent(ir.SpanElement, "")},
			subElemEvs,
			[]ir.Event{
				ir.IntEvent(0), ir.PopSpanEvent(),
				ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(99), ir.PopSpanEvent(),
				ir.PopSpanEvent(),
			},
		),
		Meta: slices.Concat(
			[]EventMeta{{}, {}},
			subElemMeta,
			[]EventMeta{
				IntMeta(0, 10, 0), {},
				{}, IntMeta(0, 100, 0), {},
				{},
			},
		),
	}
	resColSubSwap := checkedShrink(t, colSubSwapInit, Config{Budget: 100}, func(cand Tape) EvalResult {
		nodes, bal := ir.BuildSpanTree(cand.Events)
		if !bal || len(nodes) < 2 || nodes[1].Kind != ir.SpanCollection || len(nodes[1].Children) != 2 {
			return EvalResult{}
		}
		var has99, hasSub bool
		for _, chIdx := range nodes[1].Children {
			el := nodes[chIdx]
			if el.End-el.Start == 3 && cand.Events[el.Start+1].Kind == ir.EvInt && cand.Events[el.Start+1].IntVal == 99 {
				has99 = true
			}
			if el.End-el.Start > 3 && cand.Events[el.Start+1].Kind == ir.EvPushSpan && cand.Events[el.Start+1].SpanKind == ir.SpanSubslice {
				hasSub = true
			}
		}
		if has99 && hasSub {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if resColSubSwap.Best.Events[2].Kind != ir.EvInt || resColSubSwap.Best.Events[2].IntVal != 99 {
		t.Fatalf("2-element SpanCollection failed to swap simpler Int(99) element ahead of OwnedSubslice+Int(0) element: %+v",
			resColSubSwap.Best.Events)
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
				rec.Meta = make([]EventMeta, len(rec.Events))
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
		resC := checkedShrink(t, initC, Config{Budget: 100}, func(cand Tape) EvalResult {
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
	resUneq := checkedShrink(t, uneqInit, Config{Budget: 100}, evalUnequal)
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
			rec.Meta = make([]EventMeta, len(rec.Events))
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
	resWireClamp := checkedShrink(t, wireInit, Config{Budget: 100}, evalWireClamp)
	if resWireClamp.Best.Events[2].IntVal != 10 || resWireClamp.Best.Events[5].IntVal != 0 {
		t.Fatalf("wire-decoded Meta==nil clamp regressed to [%d, %d], want [10, 0]",
			resWireClamp.Best.Events[2].IntVal, resWireClamp.Best.Events[5].IntVal)
	}

	// Post-replay compareShrinkTapes collection-order edge branches (distinct 2-draw elements so Pass 3 & Pass 4 cannot move both draws):
	// Recorded dropping collection ord (shorter accepted) and changing element count (longer rejected).
	resDropCol := checkedShrinkOpts(t, make2ElemCol(5, 6, 2, 3, 0, 0), Config{Budget: 80}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if len(cand.Events) == 10 && cand.Events[2].IntVal == 2 && cand.Events[3].IntVal == 3 && cand.Events[6].IntVal == 2 && cand.Events[7].IntVal == 3 {
			return EvalResult{Accepted: true, Recorded: bareAlignedTape(ir.IntEvent(1))}
		}
		return EvalResult{}
	})
	if len(resDropCol.Best.Events) != 1 || resDropCol.Best.Events[0].IntVal != 1 {
		t.Fatalf("post-replay collection-vanished shorter tape failed: %+v", resDropCol.Best.Events)
	}
	resGrowElems := checkedShrinkOpts(t, make2ElemCol(5, 6, 2, 3, 0, 0), Config{Budget: 80}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if len(cand.Events) == 10 && cand.Events[2].IntVal == 2 && cand.Events[3].IntVal == 3 && cand.Events[6].IntVal == 2 && cand.Events[7].IntVal == 3 {
			return EvalResult{Accepted: true, Recorded: bareAlignedTape(
				ir.PushSpanEvent(ir.SpanCollection, ""),
				ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(2), ir.IntEvent(3), ir.PopSpanEvent(),
				ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(2), ir.IntEvent(3), ir.PopSpanEvent(),
				ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(2), ir.IntEvent(3), ir.PopSpanEvent(),
				ir.PopSpanEvent(),
			)}
		}
		return EvalResult{}
	})
	if len(resGrowElems.Best.Events) != 10 || resGrowElems.Best.Events[2].IntVal != 5 {
		t.Fatalf("compareShrinkTapes failed to reject expanded collection: %+v", resGrowElems.Best.Events)
	}

	// Open recElems[k] post-replay comparison:
	// (1) Both prev and rec Open with zero Meta: replay pads "z" -> Open "zaa" must NOT regress "aaa".
	resOpenRecReg1 := checkedShrinkOpts(t, bareAlignedTape(
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("z")), ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("aaa")),
	), Config{Budget: 80}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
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
				Recorded: bareAlignedTape(
					ir.PushSpanEvent(ir.SpanCollection, ""),
					ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("z")), ir.PopSpanEvent(),
					ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("zaa")),
				),
			}
		}
		return EvalResult{}
	})
	if len(resOpenRecReg1.Best.Events) != 6 || string(resOpenRecReg1.Best.Events[5].BytesVal) != "aaa" {
		t.Fatalf("post-replay Open recElems regressed \"aaa\" to %q", resOpenRecReg1.Best.Events[5].BytesVal)
	}

	// (2) prev Closed [Int(1), Int(5)] -> Pass 5A i->j -> replay clamps to Open Int(99) (REJECTED) vs Open Int(1) (ACCEPTED).
	resOpenRecReg2 := checkedShrinkOpts(t, bareAlignedTape(
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(5), ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	), Config{Budget: 60}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if len(cand.Events) == 8 && cand.Events[2].IntVal == 1 && cand.Events[5].IntVal == 1 {
			return EvalResult{
				Accepted: true,
				Recorded: bareAlignedTape(
					ir.PushSpanEvent(ir.SpanCollection, ""),
					ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.PopSpanEvent(),
					ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(99),
				),
			}
		}
		return EvalResult{}
	})
	if resOpenRecReg2.Best.Events[5].IntVal != 5 {
		t.Fatalf("post-replay Closed->Open clamp regressed 5 to %d", resOpenRecReg2.Best.Events[5].IntVal)
	}
	resOpenRecAcc := checkedShrinkOpts(t, bareAlignedTape(
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(5), ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	), Config{Budget: 60}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if len(cand.Events) == 8 && cand.Events[2].IntVal == 1 && cand.Events[5].IntVal == 1 {
			return EvalResult{
				Accepted: true,
				Recorded: bareAlignedTape(
					ir.PushSpanEvent(ir.SpanCollection, ""),
					ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.PopSpanEvent(),
					ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1),
				),
			}
		}
		return EvalResult{}
	})
	if len(resOpenRecAcc.Best.Events) != 6 || resOpenRecAcc.Best.Events[5].IntVal != 1 {
		t.Fatalf("compareShrinkTapes rejected genuine Closed->Open improvement: %+v", resOpenRecAcc.Best.Events)
	}

	// (3) Genuine diverged DepSlice swap clamping: Slot 0 [10,100] = 15, Slot 1 [0,100] = 8.
	//     Predicate requires x0+x1 >= 23 && x0 >= 10 && x1 >= 8, so Pass 5A swap proposes [8,15],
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
	resDepSwap := checkedShrink(t, depSwapInit, Config{Budget: 100}, evalDepSwapClamp)
	if resDepSwap.Best.Events[2].IntVal != 10 || resDepSwap.Best.Events[5].IntVal != 13 {
		t.Fatalf("diverged DepSlice swap clamp got [%d, %d], want [10, 13]",
			resDepSwap.Best.Events[2].IntVal, resDepSwap.Best.Events[5].IntVal)
	}
}

func TestShrinkSpanSubslicePasses(t *testing.T) {
	meta := SubsliceMeta(20, 2, 15)
	evs, metas := EncodeSubsliceSpan("", meta, []int{3, 5, 7, 9, 11, 13, 15, 17, 18, 19}, true)
	res := checkedShrink(t, Tape{Events: evs, Meta: metas}, Config{Budget: 500}, func(cand Tape) EvalResult {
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
	resFix := checkedShrink(t, Tape{Events: evsFix, Meta: metasFix}, Config{Budget: 200}, func(cand Tape) EvalResult {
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

	// Coupled consecutive-triple predicate (idxs[2]-idxs[0] == 2 on fixed k=3) rejects every
	// single-element move in Step 2A/2B, non-vacuously requiring the Step 2 canon 0..k-1 probe.
	metaConsec := SubsliceMeta(15, 3, 3)
	evsConsec, metasConsec := EncodeSubsliceSpan("", metaConsec, []int{10, 11, 12}, true)
	resCanon := checkedShrink(t, Tape{Events: evsConsec, Meta: metasConsec}, Config{Budget: 20}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(15, 3, 3)
		if len(idxs) == 3 && idxs[2]-idxs[0] == 2 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resCanon.Best).Subslice(15, 3, 3); !slices.Equal(got, []int{0, 1, 2}) {
		t.Fatalf("SpanSubslice coupled canon collapse shrunk to %v, want [0 1 2]", got)
	}

	// Tight-budget leftward binary search on Subslice(200, 1, 1): [199] -> [50] in Budget=25.
	metaBig := SubsliceMeta(200, 1, 1)
	evsBig, metasBig := EncodeSubsliceSpan("", metaBig, []int{199}, true)
	resBig := checkedShrink(t, Tape{Events: evsBig, Meta: metasBig}, Config{Budget: 25}, func(cand Tape) EvalResult {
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
	resMin0 := checkedShrink(t, Tape{Events: eMin0, Meta: mMin0}, Config{Budget: 30}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		_ = r.Subslice(6, 0, 4)
		return EvalResult{Accepted: true, Recorded: r.out}
	})
	if got := newRecReplay(resMin0.Best).Subslice(6, 0, 4); len(got) != 0 {
		t.Fatalf("minLen=0 SpanSubslice shrunk to %v, want []", got)
	}

	// Spectator elements trapped to the right of a required element MUST jump left across
	// required elements into unselected prefix/interior gaps:
	// 1) [3, 4] on Subslice(5, 2, 4) with index 3 required -> [0, 3],
	// 2) [4, 5] on Subslice(6, 2, 2) with index 4 required and idxs[0] >= 2 -> [2, 4] (binary search across gap),
	// 3) [3, 4, 5] on Subslice(6, 3, 3) with index 3 required and idxs[0] >= 1 -> [1, 2, 3].
	metaTrap2 := SubsliceMeta(5, 2, 4)
	eTrap2, mTrap2 := EncodeSubsliceSpan("", metaTrap2, []int{3, 4}, true)
	resTrap2 := checkedShrink(t, Tape{Events: eTrap2, Meta: mTrap2}, Config{Budget: 50}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(5, 2, 4)
		if slices.Contains(idxs, 3) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resTrap2.Best).Subslice(5, 2, 4); !slices.Equal(got, []int{0, 3}) {
		t.Fatalf("right-trapped SpanSubslice [3,4] shrunk to %v, want [0 3]", got)
	}

	metaTrapBS := SubsliceMeta(6, 2, 2)
	eTrapBS, mTrapBS := EncodeSubsliceSpan("", metaTrapBS, []int{4, 5}, true)
	resTrapBS := checkedShrink(t, Tape{Events: eTrapBS, Meta: mTrapBS}, Config{Budget: 50}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(6, 2, 2)
		if len(idxs) == 2 && idxs[0] >= 2 && slices.Contains(idxs, 4) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resTrapBS.Best).Subslice(6, 2, 2); !slices.Equal(got, []int{2, 4}) {
		t.Fatalf("right-trapped SpanSubslice [4,5] (idxs[0]>=2) shrunk to %v, want [2 4]", got)
	}

	metaTrap3 := SubsliceMeta(6, 3, 3)
	eTrap3, mTrap3 := EncodeSubsliceSpan("", metaTrap3, []int{3, 4, 5}, true)
	resTrap3 := checkedShrink(t, Tape{Events: eTrap3, Meta: mTrap3}, Config{Budget: 80}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(6, 3, 3)
		if len(idxs) == 3 && idxs[0] >= 1 && slices.Contains(idxs, 3) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resTrap3.Best).Subslice(6, 3, 3); !slices.Equal(got, []int{1, 2, 3}) {
		t.Fatalf("right-trapped SpanSubslice [3,4,5] shrunk to %v, want [1 2 3]", got)
	}

	// Interior spectator trapped between two required elements [1, 2, 4] (1 and 4 required, early == 1)
	// must jump 2 -> 0 across required 1 to reach [0, 1, 4] (where canon [0,1,2] is rejected and early == 1).
	metaMidTrap := SubsliceMeta(5, 3, 3)
	eMidTrap, mMidTrap := EncodeSubsliceSpan("", metaMidTrap, []int{1, 2, 4}, true)
	resMidTrap := checkedShrink(t, Tape{Events: eMidTrap, Meta: mMidTrap}, Config{Budget: 50}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(5, 3, 3)
		if slices.Contains(idxs, 1) && slices.Contains(idxs, 4) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resMidTrap.Best).Subslice(5, 3, 3); !slices.Equal(got, []int{0, 1, 4}) {
		t.Fatalf("interior-trapped SpanSubslice [1,2,4] shrunk to %v, want [0 1 4]", got)
	}

	// Multi-gap binary search on [1, 4, 5] over Subslice(6, 3, 3) where 1 and 4 are required:
	// - excluding {0} shrinks to [1, 2, 4] (lower-half unselected rank),
	// - excluding {0, 2} shrinks to [1, 3, 4] (strict upper-half unselected rank > early/2, exercising loE = midE).
	metaMultiGap := SubsliceMeta(6, 3, 3)
	eMG, mMG := EncodeSubsliceSpan("", metaMultiGap, []int{1, 4, 5}, true)
	resMG := checkedShrink(t, Tape{Events: eMG, Meta: mMG}, Config{Budget: 50}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(6, 3, 3)
		if slices.Contains(idxs, 1) && slices.Contains(idxs, 4) && !slices.Contains(idxs, 0) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resMG.Best).Subslice(6, 3, 3); !slices.Equal(got, []int{1, 2, 4}) {
		t.Fatalf("multi-gap SpanSubslice [1,4,5] shrunk to %v, want [1 2 4]", got)
	}
	resMGUpper := checkedShrink(t, Tape{Events: eMG, Meta: mMG}, Config{Budget: 50}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(6, 3, 3)
		if slices.Contains(idxs, 1) && slices.Contains(idxs, 4) && !slices.Contains(idxs, 0) && !slices.Contains(idxs, 2) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resMGUpper.Best).Subslice(6, 3, 3); !slices.Equal(got, []int{1, 3, 4}) {
		t.Fatalf("upper-half multi-gap SpanSubslice [1,4,5] shrunk to %v, want [1 3 4]", got)
	}

	// Tight-budget O(log N) cross-element binary search across multiple required barriers
	// (exercising in-pass hiE = midE refinement across [50, 99, 198] -> [10, 50, 198])
	// and single-pass multi-spectator leftward jump (exercising continue across j=1..k-1).
	metaTightBS := SubsliceMeta(200, 3, 3)
	eTBS, mTBS := EncodeSubsliceSpan("", metaTightBS, []int{50, 198, 199}, true)
	resTBS := checkedShrink(t, Tape{Events: eTBS, Meta: mTBS}, Config{Budget: 34}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(200, 3, 3)
		if len(idxs) == 3 && idxs[0] >= 10 && slices.Contains(idxs, 50) && slices.Contains(idxs, 198) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resTBS.Best).Subslice(200, 3, 3); !slices.Equal(got, []int{10, 50, 198}) {
		t.Fatalf("tight-budget O(log N) cross-element [50,198,199] shrunk to %v in %d trials, want [10 50 198]",
			got, resTBS.Trials)
	}

	metaMultiSpec := SubsliceMeta(100, 3, 3)
	eMS, mMS := EncodeSubsliceSpan("", metaMultiSpec, []int{50, 51, 52}, true)
	resMS := checkedShrink(t, Tape{Events: eMS, Meta: mMS}, Config{Budget: 12}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(100, 3, 3)
		if len(idxs) == 3 && slices.Contains(idxs, 50) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resMS.Best).Subslice(100, 3, 3); !slices.Equal(got, []int{0, 1, 50}) {
		t.Fatalf("tight-budget multi-spectator [50,51,52] shrunk to %v in %d trials, want [0 1 50]",
			got, resMS.Trials)
	}

	// Cross-element binary search with a trailing dependent Int draw whose lower bound
	// clamps upward on every accepted subslice move (s.bestDigest != s.lastCandDigest while
	// SpanSubslice itself matches candSub) must continue O(log N) binary search in one pass.
	depTailEv := append(slices.Clone(eTBS), ir.IntEvent(152))
	depTailMe := append(slices.Clone(mTBS), IntMeta(152, 500, 152))
	resDepTail := checkedShrink(t, Tape{Events: depTailEv, Meta: depTailMe}, Config{Budget: 36}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(200, 3, 3)
		loTail := int64(400 - idxs[0] - idxs[1])
		_ = r.Int(loTail, 500, loTail)
		if len(idxs) == 3 && idxs[0] >= 10 && slices.Contains(idxs, 50) && slices.Contains(idxs, 198) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	rDepOut := newRecReplay(resDepTail.Best)
	gotDepIdxs := rDepOut.Subslice(200, 3, 3)
	gotDepTail := rDepOut.Int(int64(400-gotDepIdxs[0]-gotDepIdxs[1]), 500, int64(400-gotDepIdxs[0]-gotDepIdxs[1]))
	if !slices.Equal(gotDepIdxs, []int{10, 50, 198}) || gotDepTail != 340 {
		t.Fatalf("cross-element BS with trailing dependent clamping shrunk to (%v, %d) in %d trials, want ([10 50 198], 340)",
			gotDepIdxs, gotDepTail, resDepTail.Trials)
	}

	// Tight-budget early == 0 skip guard in Step 2B: after j=1 jumps [1, 2, 5, 7] -> [0, 1, 5, 7],
	// j=2 has early == 0 (idxs[:2] == [0, 1]) and MUST skip cleanly so trial #7 reaches j=3 -> [0, 1, 2, 5].
	metaEarlyZero := SubsliceMeta(10, 4, 4)
	eEZ, mEZ := EncodeSubsliceSpan("", metaEarlyZero, []int{1, 2, 5, 7}, true)
	resEZ := checkedShrink(t, Tape{Events: eEZ, Meta: mEZ}, Config{Budget: 7}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idxs := r.Subslice(10, 4, 4)
		if slices.Equal(idxs, []int{1, 2, 5, 7}) || (len(idxs) == 4 && idxs[0] == 0 && idxs[1] == 1 && slices.Contains(idxs, 5)) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resEZ.Best).Subslice(10, 4, 4); !slices.Equal(got, []int{0, 1, 2, 5}) {
		t.Fatalf("early==0 guard SpanSubslice [1,2,5,7] shrunk to %v in %d trials, want [0 1 2 5]", got, resEZ.Trials)
	}

	// Open truncated SubsliceMeta(8, 1, 7) prefix (sp.Open == true, k = 7, only 2 of 7 skip-coins
	// recorded) transitions sp.Open -> false on first exact splice acceptance so Stage 2 prefix
	// binary search reaches length 3 in one pass under tight Budget=5 without aborting on idxs == nil.
	openSub817 := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanSubslice, ""),
			ir.IntEvent(7),
			ir.BoolEvent(false),
			ir.BoolEvent(false),
		},
		Meta: []EventMeta{
			SubsliceMeta(8, 1, 7),
			IntMeta(1, 7, 1),
			{},
			{},
		},
	}
	resOpenSubBS := checkedShrink(t, openSub817, Config{Budget: 5}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		sub := r.Subslice(8, 1, 7)
		if len(sub) >= 3 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resOpenSubBS.Best).Subslice(8, 1, 7); !slices.Equal(got, []int{0, 1, 2}) {
		t.Fatalf("tight-budget open SpanSubslice Stage 2 binary search shrunk to %v (trials=%d), want [0 1 2]",
			got, resOpenSubBS.Trials)
	}

	// Same-pass leftward shift after open-prefix length reduction on non-zero sp.Start:
	// open SubsliceMeta(8, 3, 7) prefix (k = 5, 2 skip-coins skipping 0 and 1, missing 3 coins -> [2, 3, 4, 5, 6])
	// reduces length 5 -> 3 ([2, 3, 4]) in coarse, checks x=0 (1 trial), and shifts leftward to
	// [0, 1, 4] in fine before primitive bisection touches the leading Int(10) under Budget=5.
	openSubShift := Tape{
		Events: []ir.Event{
			ir.IntEvent(10),
			ir.PushSpanEvent(ir.SpanSubslice, ""),
			ir.IntEvent(5),
			ir.BoolEvent(true),
			ir.BoolEvent(true),
		},
		Meta: []EventMeta{
			IntMeta(0, 10, 0),
			SubsliceMeta(8, 3, 7),
			IntMeta(3, 7, 3),
			{},
			{},
		},
	}
	resOpenSubShift := checkedShrink(t, openSubShift, Config{Budget: 5}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Int(0, 10, 0)
		sub := r.Subslice(8, 3, 7)
		if x >= 3 && len(sub) >= 3 && sub[len(sub)-1] >= 4 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	rSubShift := newRecReplay(resOpenSubShift.Best)
	if gx, gsub := rSubShift.Int(0, 10, 0), rSubShift.Subslice(8, 3, 7); gx != 10 || !slices.Equal(gsub, []int{0, 1, 4}) {
		t.Fatalf("same-pass open SpanSubslice length+shift under Budget=5 shrunk to (x=%d, sub=%v), want (10, [0 1 4])",
			gx, gsub)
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
	var seed []ir.Event
	var emit func(d int, val int64)
	emit = func(d int, val int64) {
		seed = append(seed, ir.PushSpanEvent(ir.SpanRecursive, tag))
		if d == 0 {
			seed = append(seed,
				ir.ChoiceEvent(0),
				ir.PushSpanEvent(ir.SpanBranch, "0"),
				ir.IntEvent(val),
				ir.PopSpanEvent(),
			)
		} else {
			seed = append(seed, ir.ChoiceEvent(1), ir.PushSpanEvent(ir.SpanBranch, "1"))
			emit(d-1, 1)
			emit(d-1, val)
			seed = append(seed, ir.PopSpanEvent())
		}
		seed = append(seed, ir.PopSpanEvent())
	}
	emit(depth, leafVal)
	return recordTape(func(r *recReplay) {
		_ = replayExpr(r, genID, tag)
	}, seed...)
}

func TestShrinkSpanRecursiveTwoTierLifting(t *testing.T) {
	// Tier 1: matching in-memory GenID lifts deep leaf directly to size=1, leaf=10.
	t1 := buildExprTape(4, 42, 0x1234, "pkg.Expr")
	res1 := checkedShrink(t, t1, Config{Budget: 200}, func(cand Tape) EvalResult {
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
	res2 := checkedShrink(t, t2, Config{Budget: 200}, func(cand Tape) EvalResult {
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
	checkedShrinkOpts(t, tPrio, Config{Budget: 1}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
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
	resUnm := checkedShrink(t, unmatched, Config{Budget: 20}, func(cand Tape) EvalResult { return EvalResult{} })
	if len(resUnm.Best.Events) != len(unmatched.Events) {
		t.Fatalf("unmatched recursive spans unexpectedly mutated")
	}

	// Exact logicalComp == prevMetrics.logicalComp boundary on diverged recursive lifting:
	// recCount drops 2 -> 1 while post-replay logicalComp stays equal (4 -> 4) -> MUST be accepted!
	eqCompInit := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanRecursive, "eq"),
			ir.IntEvent(1),
			ir.PushSpanEvent(ir.SpanRecursive, "eq"),
			ir.IntEvent(5),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			RecursiveMeta(0x7),
			IntMeta(0, 10, 0),
			RecursiveMeta(0x7),
			IntMeta(0, 10, 0),
			{},
			{},
		},
	}
	resEqComp := checkedShrinkOpts(t, eqCompInit, Config{Budget: 20}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		if len(cand.Events) == 3 && cand.Events[0].Kind == ir.EvPushSpan && cand.Events[1].IntVal == 5 {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{
						ir.PushSpanEvent(ir.SpanRecursive, "eq"),
						ir.IntEvent(5),
						ir.IntEvent(0),
						ir.IntEvent(0),
						ir.PopSpanEvent(),
					},
					Meta: []EventMeta{
						RecursiveMeta(0x7),
						IntMeta(0, 10, 0),
						IntMeta(0, 10, 0),
						IntMeta(0, 10, 0),
						{},
					},
				},
			}
		}
		return EvalResult{}
	})
	if len(resEqComp.Best.Events) != 5 || resEqComp.Best.Events[1].IntVal != 5 {
		t.Fatalf("recursive lifting rejected equal post-replay logicalComp: best=%+v", resEqComp.Best.Events)
	}

	// Self-similar recursive collection grammar Val := Leaf(Int) | Arr(Slice(Val, 1, 5)):
	// 1) Open outer Arr_2([Arr_1([Leaf(5)]), Leaf_abort(19)]) lifts closed child Arr_1([Leaf(5)])
	//    to root (placing child's SpanCollection at Start=3 == pCol.Start with 1 < 2 children)
	//    whose normal completion executes 6 singleton SpanDraws (equal raw length 28 == 28 while
	//    recCount drops 4 -> 2 and logicalComp drops 17 -> 14 <= 17).
	var replayRecArr func(r *recReplay) (hasTarget, isArr, aborted bool)
	replayRecArr = func(r *recReplay) (bool, bool, bool) {
		r.push(ir.SpanRecursive, "Val", RecursiveMeta(0x55))
		arm := r.Choice([]uint32{1, 1})
		if arm == 0 {
			r.push(ir.SpanBranch, "0", EventMeta{})
			v := r.Int(0, 20, 0)
			if v == 19 {
				return false, false, true
			}
			r.pop()
			r.pop()
			return v >= 5 && v <= 10, false, false
		}
		r.push(ir.SpanBranch, "1", EventMeta{})
		r.push(ir.SpanCollection, "", EventMeta{})
		n := int(r.Int(1, 5, 1))
		hasT := false
		for i := 0; i < n; i++ {
			r.push(ir.SpanElement, "", EventMeta{})
			ht, _, ab := replayRecArr(r)
			hasT = hasT || ht
			if ab {
				return hasT, true, true
			}
			r.pop()
		}
		r.pop()
		r.pop()
		r.pop()
		return hasT, true, false
	}
	recArrProg := func(r *recReplay) bool {
		hasT, isArr, ab := replayRecArr(r)
		if !ab {
			for _, tag := range [6]string{"d0", "d1", "d2", "d3", "d4", "d5"} {
				r.push(ir.SpanDraw, tag, EventMeta{})
				r.pop()
			}
		}
		return isArr && hasT
	}
	recArrInit := recordTape(func(r *recReplay) {
		_ = recArrProg(r)
	},
		ir.PushSpanEvent(ir.SpanRecursive, "Val"), ir.ChoiceEvent(1), ir.PushSpanEvent(ir.SpanBranch, "1"),
		ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(2),
		ir.PushSpanEvent(ir.SpanElement, ""),
		ir.PushSpanEvent(ir.SpanRecursive, "Val"), ir.ChoiceEvent(1), ir.PushSpanEvent(ir.SpanBranch, "1"),
		ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(1),
		ir.PushSpanEvent(ir.SpanElement, ""),
		ir.PushSpanEvent(ir.SpanRecursive, "Val"), ir.ChoiceEvent(0), ir.PushSpanEvent(ir.SpanBranch, "0"), ir.IntEvent(5), ir.PopSpanEvent(), ir.PopSpanEvent(),
		ir.PopSpanEvent(), ir.PopSpanEvent(), ir.PopSpanEvent(), ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanElement, ""),
		ir.PushSpanEvent(ir.SpanRecursive, "Val"), ir.ChoiceEvent(0), ir.PushSpanEvent(ir.SpanBranch, "0"), ir.IntEvent(19),
	)
	resRecArr := checkedShrink(t, recArrInit, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		if recArrProg(r) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if computeTapeMetrics(resRecArr.Best).recCount != 2 {
		t.Fatalf("self-similar open recursive collection lifting got recCount=%d, want 2",
			computeTapeMetrics(resRecArr.Best).recCount)
	}

	// 2) Self-similar Slice(Tree, 2, 2) where Pass 1A proposes [Leaf(5), Leaf(5)] (rejected by
	//    propRecursiveLift because d0==0 adds 5 trailing Bools expanding logicalComp 11 -> 14,
	//    memoized in visited[dig]) and Pass 5A collection deduplication re-proposes the identical
	//    [Leaf(5), Leaf(5)] candidate under propDefault, promoting from cache via Tier-1 recCount (2 < 3)!
	var replayUnaryTree func(r *recReplay) (depth, val int64)
	replayUnaryTree = func(r *recReplay) (int64, int64) {
		r.push(ir.SpanRecursive, "Tree", RecursiveMeta(0x66))
		arm := r.Choice([]uint32{1, 1})
		if arm == 0 {
			r.push(ir.SpanBranch, "0", EventMeta{})
			v := r.Int(0, 10, 0)
			r.pop()
			r.pop()
			return 0, v
		}
		r.push(ir.SpanBranch, "1", EventMeta{})
		d, v := replayUnaryTree(r)
		r.pop()
		r.pop()
		return d + 1, v
	}
	dedupCacheLiftProg := func(r *recReplay) bool {
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		d0, v0 := replayUnaryTree(r)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		d1, v1 := replayUnaryTree(r)
		r.pop()
		r.pop()
		if d0 == 0 {
			for range 5 {
				_ = r.Bool()
			}
		}
		return v0 >= 5 && v1 >= 5 && d1 == 0
	}
	dedupCacheLiftInit := recordTape(func(r *recReplay) {
		_ = dedupCacheLiftProg(r)
	},
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.PushSpanEvent(ir.SpanElement, ""),
		ir.PushSpanEvent(ir.SpanRecursive, "Tree"), ir.ChoiceEvent(1), ir.PushSpanEvent(ir.SpanBranch, "1"),
		ir.PushSpanEvent(ir.SpanRecursive, "Tree"), ir.ChoiceEvent(0), ir.PushSpanEvent(ir.SpanBranch, "0"), ir.IntEvent(5), ir.PopSpanEvent(), ir.PopSpanEvent(),
		ir.PopSpanEvent(), ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanElement, ""),
		ir.PushSpanEvent(ir.SpanRecursive, "Tree"), ir.ChoiceEvent(0), ir.PushSpanEvent(ir.SpanBranch, "0"), ir.IntEvent(5), ir.PopSpanEvent(), ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	)
	resDedupLift := checkedShrink(t, dedupCacheLiftInit, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		if dedupCacheLiftProg(r) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if computeTapeMetrics(resDedupLift.Best).recCount != 2 {
		t.Fatalf("collection-dedup promotion of recursive-lift collision got recCount=%d, want 2",
			computeTapeMetrics(resDedupLift.Best).recCount)
	}
}

func TestShrinkPermLehmerPasses(t *testing.T) {
	initTape := buildPermTape([]int{7, 6, 5, 4, 3, 2, 1, 0})
	res := checkedShrink(t, initTape, Config{Budget: 500}, func(cand Tape) EvalResult {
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

	resId := checkedShrink(t, initTape, Config{Budget: 50}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		_ = r.Perm(8)
		return EvalResult{Accepted: true, Recorded: r.out}
	})
	if got := newRecReplay(resId.Best).Perm(8); !slices.Equal(got, []int{0, 1, 2, 3, 4, 5, 6, 7}) {
		t.Fatalf("Perm identity shrink produced %v, want identity", got)
	}

	// Non-separable adjacent inversion swap: [2,0,1,3] (d=[2,0,0], 2 inversions) failing ONLY
	// for [2,0,1,3] or [0,2,1,3] (d=[0,1,0], 1 inversion). Single-digit shrink and paired-delta
	// cannot move d=[2,0,0] -> d=[0,1,0], so ONLY Lehmer adjacent inversion swap (2,0)->(0,2) solves it!
	swapPerm := buildPermTape([]int{2, 0, 1, 3})
	resSwapP := checkedShrink(t, swapPerm, Config{Budget: 100}, func(cand Tape) EvalResult {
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
	perm16Tape := buildPermTape(rev16)
	resP16 := checkedShrink(t, perm16Tape, Config{Budget: 15}, func(cand Tape) EvalResult {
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

	// shrinkPerms MUST NOT panic when an accepted Recorded tape drops PermMeta (zero EventMeta).
	permNilMeta := buildPermTape([]int{3, 2, 1, 0})
	resNilMetaPerm := checkedShrinkOpts(t, permNilMeta, Config{Budget: 50}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		d := []int{int(cand.Events[0].IntVal), int(cand.Events[1].IntVal), int(cand.Events[2].IntVal)}
		p := DecodeLehmer(d)
		if p[0] > p[1] {
			return EvalResult{Accepted: true, Recorded: bareAlignedTape(cand.Events...)}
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

func TestShrinkPrimitivesAndFloatPrecisionHalving(t *testing.T) {
	// 1. Choice skips zero-weight arms and handles branch arm switch cleanly.
	choiceProg := func(r *recReplay) {
		arm := r.Choice([]uint32{0, 1, 0, 1})
		r.push(ir.SpanBranch, strconv.Itoa(arm), EventMeta{})
		_ = r.Int(0, 100, 0)
		r.pop()
	}
	choiceTape := recordTape(choiceProg,
		ir.ChoiceEvent(3),
		ir.PushSpanEvent(ir.SpanBranch, "3"),
		ir.IntEvent(99),
		ir.PopSpanEvent(),
	)
	resChoice := checkedShrink(t, choiceTape, Config{Budget: 100}, func(cand Tape) EvalResult {
		if cand.Events[0].UintVal == 0 || cand.Events[0].UintVal == 2 {
			t.Fatalf("Choice shrink tried zero-weight arm %d", cand.Events[0].UintVal)
		}
		r := newRecReplay(cand)
		choiceProg(r)
		return EvalResult{Accepted: true, Recorded: r.out}
	})
	if resChoice.Best.Events[0].UintVal != 1 {
		t.Fatalf("Choice shrunk to %d, want 1", resChoice.Best.Events[0].UintVal)
	}

	// 2. Float64 & Float32 precision halving, exponent halving, subnormal, negative, NaN & +/-Inf.
	flagsAll := ir.FloatSubnormal | ir.FloatInf | ir.FloatNaN
	max64, _ := ir.FloatMaxRank(64, flagsAll)
	f64TapeOf := func(v float64) Tape {
		return recordTape(func(r *recReplay) { _ = r.Float64(flagsAll, 0, max64) }, ir.Float64Event(v))
	}
	fMant := f64TapeOf(1.734567890123456)
	resMant := checkedShrink(t, fMant, Config{Budget: 20}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		if !math.IsNaN(x) && x >= 1.5 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float64frombits(resMant.Best.Events[0].UintVal); got != 1.5 {
		t.Fatalf("Float64 mantissa halving produced %g (trials=%d), want 1.5", got, resMant.Trials)
	}

	resULP := checkedShrink(t, fMant, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		if x > 1.0 && x < 2.0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got, want := math.Float64frombits(resULP.Best.Events[0].UintVal), math.Nextafter(1.0, 2.0); got != want {
		t.Fatalf("Float64 open-interval shrink produced %g, want %g", got, want)
	}

	fExp := f64TapeOf(-1e200)
	resExp := checkedShrink(t, fExp, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		if !math.IsNaN(x) && math.Abs(x) >= 10.0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float64frombits(resExp.Best.Events[0].UintVal); got != 10.0 {
		t.Fatalf("Float64 exponent+mirror+int shrink produced %g, want 10", got)
	}

	fExpOnly := f64TapeOf(math.Ldexp(1.5, 500))
	resExpOnly := checkedShrink(t, fExpOnly, Config{Budget: 30}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		if !math.IsNaN(x) && x >= 1.5 && (x != math.Trunc(x) || x >= math.Ldexp(1, 500)) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float64frombits(resExpOnly.Best.Events[0].UintVal); got != 1.5 {
		t.Fatalf("Float64 exponent halving produced %g (trials=%d), want 1.5", got, resExpOnly.Trials)
	}
	// Tight-budget shrinkFloatExponent binary-search probe: Ldexp(1.5, 500) -> Ldexp(1.5, 100) in Budget=16.
	resExpBS := checkedShrink(t, fExpOnly, Config{Budget: 16}, func(cand Tape) EvalResult {
		x := math.Float64frombits(cand.Events[0].UintVal)
		const mantMask uint64 = 0x000fffffffffffff
		if !math.IsNaN(x) && x >= math.Ldexp(1.5, 100) && (math.Float64bits(x)&mantMask) == 0x0008000000000000 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if got := math.Float64frombits(resExpBS.Best.Events[0].UintVal); got != math.Ldexp(1.5, 100) {
		t.Fatalf("tight-budget Float64 exponent binary search produced %g (trials=%d), want %g",
			got, resExpBS.Trials, math.Ldexp(1.5, 100))
	}
	// Trailing-zero active mantissa width halving (float64 1.75, 1.625+2^-52, and float32 1.75):
	// under tight budget with non-integer predicate, ONLY active-width shrinkFloatMantissa reaches 1.5!
	for _, startF := range []float64{1.75, 1.625 + math.Ldexp(1, -52)} {
		resTZ := checkedShrink(t, f64TapeOf(startF), Config{Budget: 8}, func(cand Tape) EvalResult {
			x := math.Float64frombits(cand.Events[0].UintVal)
			return EvalResult{Accepted: !math.IsNaN(x) && x >= 1.5 && x != math.Trunc(x)}
		})
		if got := math.Float64frombits(resTZ.Best.Events[0].UintVal); got != 1.5 {
			t.Fatalf("Float64 active mantissa halving(%g) produced %g (trials=%d), want 1.5", startF, got, resTZ.Trials)
		}
	}
	max32All, _ := ir.FloatMaxRank(32, flagsAll)
	f32TapeOf := func(v float32) Tape {
		return recordTape(func(r *recReplay) { _ = r.Float32(flagsAll, 0, max32All) }, ir.Float32Event(v))
	}
	for _, startF32 := range []float32{1.75, float32(1.625 + math.Ldexp(1, -23))} {
		resTZ32 := checkedShrink(t, f32TapeOf(startF32), Config{Budget: 8}, func(cand Tape) EvalResult {
			x := math.Float32frombits(uint32(cand.Events[0].UintVal))
			return EvalResult{Accepted: !math.IsNaN(float64(x)) && x >= 1.5 && x != float32(math.Trunc(float64(x)))}
		})
		if got := math.Float32frombits(uint32(resTZ32.Best.Events[0].UintVal)); got != 1.5 {
			t.Fatalf("Float32 active mantissa halving(%g) produced %g (trials=%d), want 1.5", startF32, got, resTZ32.Trials)
		}
	}
	resExpBS32 := checkedShrink(t, f32TapeOf(float32(math.Ldexp(1.5, 100))), Config{Budget: 16}, func(cand Tape) EvalResult {
		x := math.Float32frombits(uint32(cand.Events[0].UintVal))
		if !math.IsNaN(float64(x)) && x >= float32(math.Ldexp(1.5, 20)) && (math.Float32bits(x)&0x007fffff) == 0x00400000 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if got := math.Float32frombits(uint32(resExpBS32.Best.Events[0].UintVal)); got != float32(math.Ldexp(1.5, 20)) {
		t.Fatalf("tight-budget Float32 exponent binary search produced %g (trials=%d), want %g",
			got, resExpBS32.Trials, float32(math.Ldexp(1.5, 20)))
	}
	// Sub-1.0 float (curExp <= expBias) and subnormal float (curExp == 0) + negative range (curR < tgtR).
	fSmall := f64TapeOf(0.75)
	resSmall := checkedShrink(t, fSmall, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		if !math.IsNaN(x) && x >= 0.125 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float64frombits(resSmall.Best.Events[0].UintVal); got != 0.125 {
		t.Fatalf("Float64 sub-1.0 shrink produced %g, want 0.125", got)
	}
	// Subnormal float shrink (curExp == 0).
	fSub := f64TapeOf(math.Float64frombits(100))
	resSub := checkedShrink(t, fSub, Config{Budget: 50}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		if x > 0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float64bits(math.Float64frombits(resSub.Best.Events[0].UintVal)); got != 1 {
		t.Fatalf("Float64 subnormal shrink bits = %d, want 1", got)
	}
	// Negative range [-100, -1] (tgtF = -1.0, curF = -50.5 -> positive mirror skipped, shrinks toward -1.0).
	loNeg, hiNeg, _ := ir.Float64RangeBounds(-100.0, -1.0, 0)
	fNegRng := recordTape(func(r *recReplay) { _ = r.Float64(0, loNeg, hiNeg) }, ir.Float64Event(-50.5))
	resNegRng := checkedShrink(t, fNegRng, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(0, loNeg, hiNeg)
		if x <= -5.0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float64frombits(resNegRng.Best.Events[0].UintVal); got != -5.0 {
		t.Fatalf("Float64 negative range shrink produced %g, want -5.0", got)
	}

	max32, _ := ir.FloatMaxRank(32, flagsAll)
	f32 := f32TapeOf(float32(1.734567))
	res32 := checkedShrink(t, f32, Config{Budget: 20}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float32(flagsAll, 0, max32)
		if !math.IsNaN(float64(x)) && x >= 1.5 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float32frombits(uint32(res32.Best.Events[0].UintVal)); got != 1.5 {
		t.Fatalf("Float32 mantissa halving produced %g (trials=%d), want 1.5", got, res32.Trials)
	}

	fNaN := f64TapeOf(math.NaN())
	// Verify NaN skips integer/exponent/mantissa probes: trial 1 is tgt (+0.0) and trial 2 MUST be exact
	// dense-rank midpoint (NOT exponent-halved 1.5 from mutating NaN bits!).
	posZ64, _ := ir.FloatPosZeroRank(64, flagsAll)
	wantMidNaN, _ := ir.RankToFloat64(midpointUint64(posZ64, max64), flagsAll)
	var nanProbes []float64
	resNaN := checkedShrinkOpts(t, fNaN, Config{Budget: 100}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		nanProbes = append(nanProbes, x)
		if math.IsNaN(x) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if !math.IsNaN(math.Float64frombits(resNaN.Best.Events[0].UintVal)) {
		t.Fatalf("NaN-only predicate did not preserve NaN")
	}
	if len(nanProbes) < 2 || nanProbes[0] != 0 || nanProbes[1] != wantMidNaN {
		t.Fatalf("NaN did not skip precision-halving probes: probes[:2]=%v, want [0 %v]", nanProbes[:min(2, len(nanProbes))], wantMidNaN)
	}

	fInf := f64TapeOf(math.Inf(+1))
	infRank, _ := ir.Float64ToRank(math.Inf(+1), flagsAll)
	wantMidInf, _ := ir.RankToFloat64(midpointUint64(posZ64, infRank), flagsAll)
	var infProbes []float64
	resInf := checkedShrinkOpts(t, fInf, Config{Budget: 300}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		infProbes = append(infProbes, x)
		if !math.IsNaN(x) && x >= 100.0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if len(infProbes) < 2 || infProbes[0] != 0 || infProbes[1] != wantMidInf {
		t.Fatalf("+Inf did not skip precision-halving probes: probes[:2]=%v, want [0 %v]", infProbes[:min(2, len(infProbes))], wantMidInf)
	}
	if got := math.Float64frombits(resInf.Best.Events[0].UintVal); got != 100.0 {
		t.Fatalf("+Inf shrink produced %g, want 100", got)
	}

	// Tight-budget shrinkFloatAt probe isolation:
	// (a) Trunc probe: [64.0, 127.0] has curExp == tgtExp so exponent halving skips, and Trunc(100.75)=100.0 hits on trial 2!
	loT, hiT, _ := ir.Float64RangeBounds(64.0, 127.0, 0)
	resTrunc := checkedShrink(t, recordTape(func(r *recReplay) { _ = r.Float64(0, loT, hiT) }, ir.Float64Event(100.75)), Config{Budget: 4}, func(cand Tape) EvalResult {
		x := math.Float64frombits(cand.Events[0].UintVal)
		return EvalResult{Accepted: x == 100.75 || (x >= 100.0 && x == math.Trunc(x))}
	})
	if got := math.Float64frombits(resTrunc.Best.Events[0].UintVal); got != 100.0 {
		t.Fatalf("tight-budget Float Trunc probe produced %g (trials=%d), want 100.0", got, resTrunc.Trials)
	}

	// (b) Exact integer binary search: 1000000.0 failing x >= 12345 && x == Trunc(x) -> 12345.0 in Budget=45.
	loIB, hiIB, _ := ir.Float64RangeBounds(0.0, 2000000.0, 0)
	resIntBS := checkedShrink(t, recordTape(func(r *recReplay) { _ = r.Float64(0, loIB, hiIB) }, ir.Float64Event(1000000.0)), Config{Budget: 45}, func(cand Tape) EvalResult {
		x := math.Float64frombits(cand.Events[0].UintVal)
		return EvalResult{Accepted: x >= 12345.0 && x == math.Trunc(x)}
	})
	if got := math.Float64frombits(resIntBS.Best.Events[0].UintVal); got != 12345.0 {
		t.Fatalf("tight-budget Float exact integer binary search produced %g (trials=%d), want 12345.0", got, resIntBS.Trials)
	}

	// 3. Bytes sequence shrinking: length, element, dedup (both directions), simultaneous equal-byte, adjacent swap.
	bAlpha := ir.ByteRangeAlphabet('a', 'z')
	bTape := recordTape(func(r *recReplay) { _ = r.Bytes(2, 20, &bAlpha) }, ir.BytesEvent([]byte("xxxxxxxxzy")))
	resB := checkedShrink(t, bTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		b := r.Bytes(2, 20, &bAlpha)
		hasF, hasD := false, false
		for _, ch := range b {
			if ch >= 'f' && !hasF {
				hasF = true
			} else if ch >= 'd' {
				hasD = true
			}
		}
		if hasF && hasD {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if string(resB.Best.Events[0].BytesVal) != "df" {
		t.Fatalf("Bytes sequence shrink produced %q, want \"df\"", resB.Best.Events[0].BytesVal)
	}
	bytes2Of := func(s string) Tape {
		return recordTape(func(r *recReplay) { _ = r.Bytes(2, 2, &bAlpha) }, ir.BytesEvent([]byte(s)))
	}
	for _, start := range []string{"ed", "de"} {
		resBDed := checkedShrink(t, bytes2Of(start), Config{Budget: 200}, func(cand Tape) EvalResult {
			r := newRecReplay(cand)
			b := r.Bytes(2, 2, &bAlpha)
			if string(b) == start || (len(b) == 2 && b[0] == b[1] && b[0] >= 'c') {
				return EvalResult{Accepted: true, Recorded: r.out}
			}
			return EvalResult{}
		})
		if string(resBDed.Best.Events[0].BytesVal) != "cc" {
			t.Fatalf("Bytes dedup(%q) produced %q, want \"cc\"", start, resBDed.Best.Events[0].BytesVal)
		}
	}
	// Bytes equal-byte direct to target: "zz" failing iff b[0]==b[1] -> "aa".
	resBAll := checkedShrink(t, bytes2Of("zz"), Config{Budget: 100}, func(cand Tape) EvalResult {
		b := cand.Events[0].BytesVal
		return EvalResult{Accepted: len(b) == 2 && b[0] == b[1]}
	})
	if string(resBAll.Best.Events[0].BytesVal) != "aa" {
		t.Fatalf("Bytes equal-byte direct target produced %q, want \"aa\"", resBAll.Best.Events[0].BytesVal)
	}
	// Bytes swap-only probe: "za" -> "az" when only {"za","az"} fail.
	resBSwap := checkedShrink(t, bytes2Of("za"), Config{Budget: 100}, func(cand Tape) EvalResult {
		s := string(cand.Events[0].BytesVal)
		return EvalResult{Accepted: s == "za" || s == "az"}
	})
	if string(resBSwap.Best.Events[0].BytesVal) != "az" {
		t.Fatalf("Bytes adjacent swap-only produced %q, want \"az\"", resBSwap.Best.Events[0].BytesVal)
	}
	// shrinkSliceLen resync from normalized Recorded: once Recorded shortens "abcdefgh" to "xx" (len 2),
	// shrinkSliceLen MUST NOT keep slicing stale pre-normalization length-3/4/5/6 prefixes!
	seenNorm := false
	resNormLen := checkedShrinkOpts(t, bareAlignedTape(ir.BytesEvent([]byte("abcdefgh"))), Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		b := cand.Events[0].BytesVal
		if seenNorm && len(b) > 2 {
			t.Fatalf("shrinkSliceLen sliced stale pre-normalization sequence after Recorded shortened to len 2: %q", b)
		}
		if len(b) == 4 {
			seenNorm = true
			return EvalResult{
				Accepted: true,
				Recorded: bareAlignedTape(ir.BytesEvent([]byte("xx"))),
			}
		}
		return EvalResult{}
	})
	if !seenNorm || string(resNormLen.Best.Events[0].BytesVal) != "xx" {
		t.Fatalf("shrinkSliceLen normalization resync failed: seen=%v best=%q", seenNorm, resNormLen.Best.Events[0].BytesVal)
	}
	// shrinkSliceLen break guard when Recorded preserves length (no spin when adaptive replay pads back).
	resPadBreak := checkedShrinkOpts(t, bareAlignedTape(ir.BytesEvent([]byte("zzzz"))), Config{Budget: 30}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		b := cand.Events[0].BytesVal
		if len(b) == 2 {
			return EvalResult{
				Accepted: true,
				Recorded: bareAlignedTape(ir.BytesEvent([]byte("yyyy"))),
			}
		}
		return EvalResult{}
	})
	if string(resPadBreak.Best.Events[0].BytesVal) != "yyyy" {
		t.Fatalf("shrinkSliceLen same-length Recorded normalization got %q, want \"yyyy\"", resPadBreak.Best.Events[0].BytesVal)
	}

	// 4. Runes sequence shrinking (UTF8 multi-byte & <'a' runes, Custom alphabet, dedup, simultaneous equal-rune, swap).
	u8 := ir.UTF8Alphabet()
	rTape := recordTape(func(r *recReplay) { _ = r.Runes(2, 20, &u8) }, ir.RunesEvent("😀😀😀😀Ωβ"))
	resR := checkedShrink(t, rTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		s := r.Runes(2, 20, &u8)
		rs := []rune(s)
		hasF, hasC := false, false
		for _, ch := range rs {
			if ch >= 'f' && !hasF {
				hasF = true
			} else if ch >= 'c' {
				hasC = true
			}
		}
		if hasF && hasC {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resR.Best.Events[0].StrVal != "cf" {
		t.Fatalf("Runes UTF8 shrink produced %q, want \"cf\"", resR.Best.Events[0].StrVal)
	}
	runes2Of := func(alpha *ir.RuneAlphabet, s string) Tape {
		return recordTape(func(r *recReplay) { _ = r.Runes(2, 2, alpha) }, ir.RunesEvent(s))
	}
	// Runes with codepoints < 'a' (e.g. "AB" -> runeShrinkOrder(r < tgt)) & swap "aA" vs "Aa".
	resRLow := checkedShrink(t, runes2Of(&u8, "AB"), Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		s := r.Runes(2, 2, &u8)
		rs := []rune(s)
		if len(rs) == 2 && (rs[0] < 'a' || rs[1] < 'a') {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resRLow.Best.Events[0].StrVal != "a`" {
		t.Fatalf("Runes <'a' shrink produced %q, want \"a`\"", resRLow.Best.Events[0].StrVal)
	}
	// Custom RuneAlphabet dedup (both directions) + simultaneous equal-rune + direct-to-target.
	rCust := ir.CustomRuneAlphabet("zyxwv")
	for _, start := range []string{"vw", "wv"} {
		resRDed := checkedShrink(t, runes2Of(&rCust, start), Config{Budget: 200}, func(cand Tape) EvalResult {
			r := newRecReplay(cand)
			s := r.Runes(2, 2, &rCust)
			rs := []rune(s)
			if s == start || (len(rs) == 2 && rs[0] == rs[1] && rs[0] != 'z') {
				return EvalResult{Accepted: true, Recorded: r.out}
			}
			return EvalResult{}
		})
		if resRDed.Best.Events[0].StrVal != "yy" {
			t.Fatalf("Runes dedup(%q) produced %q, want \"yy\"", start, resRDed.Best.Events[0].StrVal)
		}
	}
	resRAll := checkedShrink(t, runes2Of(&rCust, "vv"), Config{Budget: 100}, func(cand Tape) EvalResult {
		rs := []rune(cand.Events[0].StrVal)
		return EvalResult{Accepted: len(rs) == 2 && rs[0] == rs[1]}
	})
	if resRAll.Best.Events[0].StrVal != "zz" {
		t.Fatalf("Runes equal-rune direct target produced %q, want \"zz\"", resRAll.Best.Events[0].StrVal)
	}
	// Runes swap-only probe: "za" -> "az" when only {"za","az"} fail.
	resRSwap := checkedShrink(t, runes2Of(&u8, "za"), Config{Budget: 100}, func(cand Tape) EvalResult {
		s := cand.Events[0].StrVal
		return EvalResult{Accepted: s == "za" || s == "az"}
	})
	if resRSwap.Best.Events[0].StrVal != "az" {
		t.Fatalf("Runes adjacent swap-only produced %q, want \"az\"", resRSwap.Best.Events[0].StrVal)
	}
}

func TestTargetSchedulerAnnealingRoundRobinAndStructuralMutations(t *testing.T) {
	rng := rand.New(rand.NewPCG(4242, 8484))
	ts := NewTargetScheduler(TargetConfig{ArchiveK: 3})

	var sc map[string]float64
	sc = RecordTrialScore(sc, "ignored", math.NaN())
	if sc != nil {
		t.Fatalf("RecordTrialScore(NaN) allocated map")
	}
	sc = RecordTrialScore(sc, "a", 10.0)
	sc = RecordTrialScore(sc, "a", 5.0)
	sc = RecordTrialScore(sc, "a", 25.0)
	sc = RecordTrialScore(sc, "a", math.NaN())
	sc = RecordTrialScore(sc, "neg", math.Inf(-1))
	negZero := math.Copysign(0, -1)
	sc = RecordTrialScore(sc, "z1", negZero)
	sc = RecordTrialScore(sc, "z2", negZero)
	sc = RecordTrialScore(sc, "z2", 0.0)
	if sc["a"] != 25.0 || !math.IsInf(sc["neg"], -1) || math.Signbit(sc["z1"]) || math.Signbit(sc["z2"]) {
		t.Fatalf("RecordTrialScore aggregation = %+v", sc)
	}

	t0 := Tape{Events: []ir.Event{ir.IntEvent(10), ir.IntEvent(10)}, Meta: []EventMeta{IntMeta(0, 1000, 0), IntMeta(0, 1000, 0)}}
	t1 := Tape{Events: []ir.Event{ir.IntEvent(20)}, Meta: []EventMeta{IntMeta(0, 1000, 0)}}
	t2 := Tape{Events: []ir.Event{ir.IntEvent(30), ir.IntEvent(30), ir.IntEvent(30)}, Meta: []EventMeta{IntMeta(0, 1000, 0), IntMeta(0, 1000, 0), IntMeta(0, 1000, 0)}}
	ts.RecordTrial(rng, 0, 100, t0, map[string]float64{"beta": 1.0, "": 5.0})
	ts.RecordTrial(rng, 1, 100, t1, map[string]float64{"alpha": 3.0, "": 5.0}) // same score 5.0, shorter tape -> sorts ahead of t0!
	ts.RecordTrial(rng, 2, 100, t2, map[string]float64{"": 5.0, "alpha": 3.0}) // same score 5.0, longer tape -> sorts after t0!
	if !slices.Equal(ts.Labels(), []string{"", "alpha", "beta"}) {
		t.Fatalf("Labels() = %v, want [\"\" alpha beta]", ts.Labels())
	}
	elites := ts.Elites("")
	if len(elites) != 3 || len(elites[0].Tape.Events) != 1 || len(elites[1].Tape.Events) != 2 || len(elites[2].Tape.Events) != 3 {
		t.Fatalf("equal-score tie-break did not order shorter tapes first: %+v", elites)
	}
	if ts.Elites("unknown") != nil {
		t.Fatalf("Elites(unknown) != nil")
	}
	best := ts.BestTargets()
	best[""] = -999
	if ts.BestTargets()[""] != 5.0 {
		t.Fatalf("BestTargets aliased internal archive")
	}
	// ArchiveK cap = 3 & same-digest score update.
	t3 := Tape{Events: []ir.Event{ir.IntEvent(40)}, Meta: []EventMeta{IntMeta(0, 1000, 0)}}
	ts.RecordTrial(rng, 3, 100, t3, map[string]float64{"": 9.0})
	ts.RecordTrial(rng, 4, 100, t3, map[string]float64{"": 12.0})
	if el := ts.Elites(""); len(el) != 3 || el[0].Score != 12.0 || el[1].Score != 5.0 {
		t.Fatalf("ArchiveK cap / same-digest update failed: %+v", el)
	}

	// Strict round-robin label selection across 6 consecutive Propose calls.
	wantRR := []string{"", "alpha", "beta", "", "alpha", "beta"}
	for i, want := range wantRR {
		cand, lbl, ok := ts.Propose(rng)
		if !ok || lbl != want || len(cand.Events) == 0 {
			t.Fatalf("Propose #%d = (lbl=%q, ok=%v), want (%q, true)", i, lbl, ok, want)
		}
	}

	// Metropolis hill-climbing test on [0, 1000]^2.
	sa := NewTargetScheduler(TargetConfig{ArchiveK: 4})
	saRng := rand.New(rand.NewPCG(7777, 9999))
	const totalTrials = 300
	for trial := range totalTrials {
		var cand Tape
		if next, _, ok := sa.NextCandidate(saRng); ok {
			cand = next
		} else {
			cand = Tape{
				Events: []ir.Event{
					ir.IntEvent(int64(saRng.IntN(1001))),
					ir.IntEvent(int64(saRng.IntN(1001))),
				},
				Meta: []EventMeta{IntMeta(0, 1000, 0), IntMeta(0, 1000, 0)},
			}
		}
		x := cand.Events[0].IntVal
		y := cand.Events[1].IntVal
		dist := math.Abs(float64(x-700)) + math.Abs(float64(y-300))
		sa.RecordTrial(saRng, trial, totalTrials, cand, map[string]float64{"peak": -dist})
	}
	if peak := sa.BestTargets()["peak"]; peak < -20.0 {
		t.Fatalf("Target SA failed to hill-climb close to optimum (0): peak = %v", peak)
	}

	// Neighborhood exhaustion fallback on 1-bit Bool tape.
	tiny := NewTargetScheduler(TargetConfig{})
	tiny.RecordTrial(rng, 0, 10, Tape{Events: []ir.Event{ir.BoolEvent(false)}}, map[string]float64{"b": 1})
	tiny.RecordTrial(rng, 1, 10, Tape{Events: []ir.Event{ir.BoolEvent(true)}}, map[string]float64{"b": 2})
	if _, _, ok := tiny.Propose(rng); ok {
		t.Fatalf("exhausted 1-bit Bool neighborhood should signal fallback (ok=false)")
	}

	// Metropolis uphill transition check inside RecordTrial: at temp=1.0 (trial 0 of 100),
	// a small downhill move (10.0 -> 9.9, p ~= 0.99) updates arch.current while BestTargets stays 10.0.
	tsMet := NewTargetScheduler(TargetConfig{ArchiveK: 1})
	metRng := rand.New(rand.NewPCG(1, 2))
	tsMet.RecordTrial(metRng, 0, 100, Tape{Events: []ir.Event{ir.IntEvent(1)}}, map[string]float64{"m": 10.0})
	acceptedUphill := false
	for step := range 20 {
		tsMet.RecordTrial(metRng, 0, 100, Tape{Events: []ir.Event{ir.IntEvent(int64(step + 2))}}, map[string]float64{"m": 9.9})
		if tsMet.archives["m"].current.Score == 9.9 {
			acceptedUphill = true
			break
		}
	}
	if !acceptedUphill || tsMet.BestTargets()["m"] != 10.0 {
		t.Fatalf("RecordTrial did not perform Metropolis AcceptAnneal transition: accepted=%v best=%v", acceptedUphill, tsMet.BestTargets()["m"])
	}
}

func TestShrinkCoupledDrawsPasses(t *testing.T) {
	// 1. Equal Int group with 3 members separated beyond pairedDeltaWindow (8 intervening draws)
	//    so ONLY shrinkCoupledInts' pairwise fallback (not paired-delta!) can shrink (a, b) together!
	farTape := recordTape(func(r *recReplay) {
		for range 11 {
			_ = r.Int(-1000, 1000, 0)
		}
	},
		ir.IntEvent(-200),
		ir.IntEvent(0), ir.IntEvent(0), ir.IntEvent(0), ir.IntEvent(0),
		ir.IntEvent(0), ir.IntEvent(0), ir.IntEvent(0), ir.IntEvent(0),
		ir.IntEvent(-200),
		ir.IntEvent(-200),
	)
	resInt := checkedShrink(t, farTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.Int(-1000, 1000, 0)
		for range 8 {
			_ = r.Int(-1000, 1000, 0)
		}
		b := r.Int(-1000, 1000, 0)
		c := r.Int(-1000, 1000, 0)
		if a == b && (a >= 50 || a <= -50) && c == -200 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resInt.Best.Events[0].IntVal != 50 || resInt.Best.Events[9].IntVal != 50 || resInt.Best.Events[10].IntVal != -200 {
		t.Fatalf("coupled Int far pairwise + mirror failed: got (%d,%d,%d), want (50,50,-200)",
			resInt.Best.Events[0].IntVal, resInt.Best.Events[9].IntVal, resInt.Best.Events[10].IntVal)
	}
	// Coupled Int direct-to-target probe (a == b -> (0,0)).
	resInt0 := checkedShrink(t, recordTape(func(r *recReplay) {
		_ = r.Int(0, 200, 0)
		_ = r.Int(0, 200, 0)
	}, ir.IntEvent(100), ir.IntEvent(100)), Config{Budget: 50}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: cand.Events[0].IntVal == cand.Events[1].IntVal}
	})
	if resInt0.Best.Events[0].IntVal != 0 {
		t.Fatalf("coupled Int direct target got %d, want 0", resInt0.Best.Events[0].IntVal)
	}

	// 2. Equal Uint group (3-way pairwise fallback + direct-to-target).
	uintTape := recordTape(func(r *recReplay) {
		_ = r.Uint(0, 1000, 0)
		_ = r.Uint(0, 1000, 0)
		_ = r.Uint(0, 1000, 0)
	}, ir.UintEvent(500), ir.UintEvent(500), ir.UintEvent(500))
	resUint := checkedShrink(t, uintTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.Uint(0, 1000, 0)
		b := r.Uint(0, 1000, 0)
		c := r.Uint(0, 1000, 0)
		if a == b && a >= 75 && c == 500 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resUint.Best.Events[0].UintVal != 75 || resUint.Best.Events[1].UintVal != 75 {
		t.Fatalf("coupled Uint pairwise failed: got (%d,%d), want (75,75)",
			resUint.Best.Events[0].UintVal, resUint.Best.Events[1].UintVal)
	}
	resUint0 := checkedShrink(t, recordTape(func(r *recReplay) {
		_ = r.Uint(0, 100, 0)
		_ = r.Uint(0, 100, 0)
	}, ir.UintEvent(50), ir.UintEvent(50)), Config{Budget: 50}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: cand.Events[0].UintVal == cand.Events[1].UintVal}
	})
	if resUint0.Best.Events[0].UintVal != 0 {
		t.Fatalf("coupled Uint direct target got %d, want 0", resUint0.Best.Events[0].UintVal)
	}

	// 3. Equal Float64 and Float32 groups (with differing member flags intersected, plus direct-to-target & disjoint skip).
	max64, _ := ir.FloatMaxRank(64, 0)
	max64Inf, _ := ir.FloatMaxRank(64, ir.FloatInf)
	f64Tape := recordTape(func(r *recReplay) {
		_ = r.Float64(0, 0, max64)
		_ = r.Float64(ir.FloatInf, 0, max64Inf)
	}, ir.Float64Event(250.5), ir.Float64Event(250.5))
	resF64 := checkedShrink(t, f64Tape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(0, 0, max64)
		y := r.Float64(ir.FloatInf, 0, max64Inf)
		if x == y && x >= 10.0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if rx := math.Float64frombits(resF64.Best.Events[0].UintVal); rx != 10.0 {
		t.Fatalf("coupled Float64 failed: got %v, want 10", rx)
	}
	f64PairOf := func(v float64) Tape {
		return recordTape(func(r *recReplay) {
			_ = r.Float64(0, 0, max64)
			_ = r.Float64(0, 0, max64)
		}, ir.Float64Event(v), ir.Float64Event(v))
	}
	// Coupled Float direct target (x == y -> 0.0) & negative float binary search (midpointUint64 hi < lo).
	resF64Neg := checkedShrink(t, f64PairOf(-20.0), Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(0, 0, max64)
		y := r.Float64(0, 0, max64)
		if x == y && x <= -5.0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if rx := math.Float64frombits(resF64Neg.Best.Events[0].UintVal); rx != -5.0 {
		t.Fatalf("coupled negative Float64 failed: got %v, want -5.0", rx)
	}
	resF64Zero := checkedShrink(t, f64PairOf(5.0), Config{Budget: 50}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: cand.Events[0].UintVal == cand.Events[1].UintVal}
	})
	if rx := math.Float64frombits(resF64Zero.Best.Events[0].UintVal); rx != 0 {
		t.Fatalf("coupled Float64 direct zero got %v, want 0", rx)
	}

	max32, _ := ir.FloatMaxRank(32, 0)
	f32Tape := recordTape(func(r *recReplay) {
		_ = r.Float32(0, 0, max32)
		_ = r.Float32(0, 0, max32)
	}, ir.Float32Event(80.25), ir.Float32Event(80.25))
	resF32 := checkedShrink(t, f32Tape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float32(0, 0, max32)
		y := r.Float32(0, 0, max32)
		if x == y && x >= 4.0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if math.Float32frombits(uint32(resF32.Best.Events[0].UintVal)) != 4.0 {
		t.Fatalf("coupled Float32 failed: got %v, want 4.0", math.Float32frombits(uint32(resF32.Best.Events[0].UintVal)))
	}

	// 4. Equal Bytes group strictly within alphabet intersection (exercises ddmin + element binary search).
	alpha1 := ir.ByteRangeAlphabet(0x00, 0x7F)
	alpha2 := ir.ByteRangeAlphabet('A', 'Z')
	bTape := recordTape(func(r *recReplay) {
		_ = r.Bytes(1, 20, &alpha1)
		_ = r.Bytes(2, 20, &alpha2)
	}, ir.BytesEvent([]byte("BBBBZZ")), ir.BytesEvent([]byte("BBBBZZ")))
	resB := checkedShrink(t, bTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		for _, ch := range cand.Events[1].BytesVal {
			if !alpha2.Contains(ch) {
				t.Fatalf("coupled Bytes proposed illegal byte 0x%02x outside alpha2", ch)
			}
		}
		r := newRecReplay(cand)
		x := r.Bytes(1, 20, &alpha1)
		y := r.Bytes(2, 20, &alpha2)
		if bytes.Equal(x, y) && len(x) >= 2 && x[len(x)-1] >= 'D' {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if string(resB.Best.Events[0].BytesVal) != "AD" || string(resB.Best.Events[1].BytesVal) != "AD" {
		t.Fatalf("coupled Bytes shrunk to (%q,%q), want (\"AD\",\"AD\")", resB.Best.Events[0].BytesVal, resB.Best.Events[1].BytesVal)
	}

	// 5. Equal Runes group strictly within alphabet intersection ordered by first member's shrink-target order.
	rAlpha1 := ir.ASCIIAlphabet()
	rAlpha2 := ir.CustomRuneAlphabet("xyz")
	rTape := recordTape(func(r *recReplay) {
		_ = r.Runes(1, 20, &rAlpha1)
		_ = r.Runes(2, 20, &rAlpha2)
	}, ir.RunesEvent("zzzzzz"), ir.RunesEvent("zzzzzz"))
	resR := checkedShrink(t, rTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		for _, ch := range cand.Events[1].StrVal {
			if !rAlpha2.Contains(ch) {
				t.Fatalf("coupled Runes proposed illegal rune %U outside rAlpha2", ch)
			}
		}
		r := newRecReplay(cand)
		x := r.Runes(1, 20, &rAlpha1)
		y := r.Runes(2, 20, &rAlpha2)
		if x == y && len(x) >= 2 && (strings.ContainsRune(x, 'y') || x == "zzzzzz") {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resR.Best.Events[0].StrVal != "yx" && resR.Best.Events[0].StrVal != "xy" {
		t.Fatalf("coupled Runes shrunk to %q, want \"xy\" or \"yx\"", resR.Best.Events[0].StrVal)
	}

	// 5b. ASCII (target 'a', where 'x' < 'y' < 'z') intersected with reversed custom Alphabet("zyx")
	//     MUST shrink ("zz", "zz") -> ("xx", "xx") under first-member ASCII order (not "zz"!).
	rAlphaRev := ir.CustomRuneAlphabet("zyx")
	resRFirstCustom := checkedShrink(t, recordTape(func(r *recReplay) {
		_ = r.Runes(2, 2, &rAlpha1)
		_ = r.Runes(2, 2, &rAlphaRev)
	}, ir.RunesEvent("zz"), ir.RunesEvent("zz")), Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Runes(2, 2, &rAlpha1)
		y := r.Runes(2, 2, &rAlphaRev)
		if x == y {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resRFirstCustom.Best.Events[0].StrVal != "xx" {
		t.Fatalf("ASCII x Alphabet(\"zyx\") shrunk to %q, want \"xx\"", resRFirstCustom.Best.Events[0].StrVal)
	}

	// 5c. UTF8 (target 'a') intersected with interval RuneTable('A'..'Z') (where 'Z' is closest to 'a'!)
	//     MUST shrink ("AA", "AA") -> ("ZZ", "ZZ") unconstrained and -> ("MM", "MM") under r <= 'M'.
	u8First := ir.UTF8Alphabet()
	upperTable := mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{{Lo: 'A', Hi: 'Z', Stride: 1}}})
	upperInit := recordTape(func(r *recReplay) {
		_ = r.Runes(2, 2, &u8First)
		_ = r.Runes(2, 2, &upperTable)
	}, ir.RunesEvent("AA"), ir.RunesEvent("AA"))
	resRUpper := checkedShrink(t, upperInit, Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Runes(2, 2, &u8First)
		y := r.Runes(2, 2, &upperTable)
		if x == y {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resRUpper.Best.Events[0].StrVal != "ZZ" {
		t.Fatalf("UTF8 x RuneTable('A'..'Z') shrunk to %q, want \"ZZ\"", resRUpper.Best.Events[0].StrVal)
	}
	resRUpperMid := checkedShrink(t, upperInit, Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Runes(2, 2, &u8First)
		y := r.Runes(2, 2, &upperTable)
		if x == y && x[0] <= 'M' && x[1] <= 'M' {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resRUpperMid.Best.Events[0].StrVal != "MM" {
		t.Fatalf("UTF8 x RuneTable('A'..'Z') (<= 'M') shrunk to %q, want \"MM\"", resRUpperMid.Best.Events[0].StrVal)
	}

	// 5d. Straddling disjoint interval spans {'0'..'2'} U {'A'..'C'} U {'x'..'z'} U {'\u0100'..'\u0105'}
	//     under UTF8 (target 'a'):
	//     - from ("AA", "AA") (dist 32) jumps to positive mirror side and binary-searches down to ("yy", "yy") (dist 24),
	//     - under r <= 'B' stays on negative side and shrinks ("AA", "AA") -> ("BB", "BB"),
	//     - from ("\u0105\u0105", "\u0105\u0105") (positive side, dist 164, key 327) under runeOrderKey >= 62
	//       mirrors across 'a' into negative spans {'0'..'2'} U {'A'..'C'} (>= 2 disjoint spans < 'a') and
	//       binary-searches across both spans to ("BB", "BB") (dist 31, key 62).
	straddleTable := mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{
		{Lo: '0', Hi: '2', Stride: 1},
		{Lo: 'A', Hi: 'C', Stride: 1},
		{Lo: 'x', Hi: 'z', Stride: 1},
		{Lo: 0x0100, Hi: 0x0105, Stride: 1},
	}})
	straddleInit := recordTape(func(r *recReplay) {
		_ = r.Runes(2, 2, &u8First)
		_ = r.Runes(2, 2, &straddleTable)
	}, ir.RunesEvent("AA"), ir.RunesEvent("AA"))
	resRStraddle := checkedShrink(t, straddleInit, Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Runes(2, 2, &u8First)
		y := r.Runes(2, 2, &straddleTable)
		if x == y && (x[0] == 'A' || (x[0] >= 'y' && x[0] <= 'z')) && (x[1] == 'A' || (x[1] >= 'y' && x[1] <= 'z')) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resRStraddle.Best.Events[0].StrVal != "yy" {
		t.Fatalf("UTF8 x straddling RuneTable shrunk to %q, want \"yy\"", resRStraddle.Best.Events[0].StrVal)
	}
	resRStraddleNeg := checkedShrink(t, straddleInit, Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Runes(2, 2, &u8First)
		y := r.Runes(2, 2, &straddleTable)
		if x == y && x[0] >= 'A' && x[0] <= 'B' && x[1] >= 'A' && x[1] <= 'B' {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resRStraddleNeg.Best.Events[0].StrVal != "BB" {
		t.Fatalf("UTF8 x straddling RuneTable (<= 'B') shrunk to %q, want \"BB\"", resRStraddleNeg.Best.Events[0].StrVal)
	}
	straddlePosInit := recordTape(func(r *recReplay) {
		_ = r.Runes(2, 2, &u8First)
		_ = r.Runes(2, 2, &straddleTable)
	}, ir.RunesEvent("\u0105\u0105"), ir.RunesEvent("\u0105\u0105"))
	resRStraddlePosToNeg := checkedShrink(t, straddlePosInit, Config{Budget: 150}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Runes(2, 2, &u8First)
		y := r.Runes(2, 2, &straddleTable)
		rs := []rune(x)
		if x == y && len(rs) == 2 && runeOrderKey(u8First, rs[0]) >= 62 && runeOrderKey(u8First, rs[1]) >= 62 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resRStraddlePosToNeg.Best.Events[0].StrVal != "BB" {
		t.Fatalf("UTF8 x straddling RuneTable (+ -> - mirror) shrunk to %q, want \"BB\"", resRStraddlePosToNeg.Best.Events[0].StrVal)
	}

	// 5e. UTF8 x ASCII (both interval alphabets containing target 'a'):
	//     - ("zz", "zz") under r >= 'd' -> ("dd", "dd"),
	//     - ("zz", "zz") under r == 'b' -> ("bb", "bb") (cur == tgt0+1 boundary where no negative rune has key < 1),
	//     - ("00", "00") (key 98) under r == '0' || r == 'W' || r >= 'l' jumps negative -> positive ('\x7f'),
	//       narrows positive side to 'l' (key 21), and re-mirrors positive -> negative to 'W' (key 20 < 21)!
	u8AsciiInit := recordTape(func(r *recReplay) {
		_ = r.Runes(2, 2, &u8First)
		_ = r.Runes(2, 2, &rAlpha1)
	}, ir.RunesEvent("zz"), ir.RunesEvent("zz"))
	resRU8Ascii := checkedShrink(t, u8AsciiInit, Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Runes(2, 2, &u8First)
		y := r.Runes(2, 2, &rAlpha1)
		if x == y && x[0] >= 'd' && x[1] >= 'd' {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resRU8Ascii.Best.Events[0].StrVal != "dd" {
		t.Fatalf("UTF8 x ASCII (>= 'd') shrunk to %q, want \"dd\"", resRU8Ascii.Best.Events[0].StrVal)
	}
	resRU8AsciiB := checkedShrink(t, u8AsciiInit, Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Runes(2, 2, &u8First)
		y := r.Runes(2, 2, &rAlpha1)
		if x == y && x[0] >= 'b' && x[1] >= 'b' {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resRU8AsciiB.Best.Events[0].StrVal != "bb" {
		t.Fatalf("UTF8 x ASCII (>= 'b', tgt+1 boundary) shrunk to %q, want \"bb\"", resRU8AsciiB.Best.Events[0].StrVal)
	}
	u8AsciiZeroInit := recordTape(func(r *recReplay) {
		_ = r.Runes(2, 2, &u8First)
		_ = r.Runes(2, 2, &rAlpha1)
	}, ir.RunesEvent("00"), ir.RunesEvent("00"))
	isZigZag := func(ch byte) bool {
		return ch == '0' || ch == 'W' || ch >= 'l'
	}
	resRZigZag := checkedShrink(t, u8AsciiZeroInit, Config{Budget: 150}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Runes(2, 2, &u8First)
		y := r.Runes(2, 2, &rAlpha1)
		if x == y && len(x) == 2 && isZigZag(x[0]) && isZigZag(x[1]) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resRZigZag.Best.Events[0].StrVal != "WW" {
		t.Fatalf("UTF8 x ASCII alternating re-mirroring shrunk to %q, want \"WW\"", resRZigZag.Best.Events[0].StrVal)
	}
	// Exact equal-distance negative -> positive mirror ("``", dist=1 key=2 -> "bb", dist=1 key=1 < 2)
	// when target 'a' itself is excluded.
	u8AsciiBacktickInit := recordTape(func(r *recReplay) {
		_ = r.Runes(2, 2, &u8First)
		_ = r.Runes(2, 2, &rAlpha1)
	}, ir.RunesEvent("``"), ir.RunesEvent("``"))
	resREqMirror := checkedShrink(t, u8AsciiBacktickInit, Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Runes(2, 2, &u8First)
		y := r.Runes(2, 2, &rAlpha1)
		if x == y && x[0] != 'a' && x[1] != 'a' {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resREqMirror.Best.Events[0].StrVal != "bb" {
		t.Fatalf("UTF8 x ASCII equal-distance mirror (\"``\" -> \"bb\") shrunk to %q, want \"bb\"",
			resREqMirror.Best.Events[0].StrVal)
	}

	// 5f. Stateless causal branch-to-closed-SpanCollection mid-shrinkCoupledInts:
	//     shrinking group {0, 1} from (3, 3) -> (0, 0) removes 4 prefix Ints so pre-collected
	//     pair {3, 5} (formerly plain Int(2), Int(2)) now lands on [3]=closed SpanCollection
	//     length header Int(2) and [5]=xs[0] Int(2), so MUST NOT mutate [3] standalone!
	coupledBranchProg := func(r *recReplay) bool {
		a := r.Int(0, 10, 0)
		b := r.Int(0, 10, 0)
		var c3, c5 int64
		if a != 0 || b != 0 {
			_ = r.Int(0, 10, 0)
			c3 = r.Int(0, 10, 0)
			_ = r.Int(0, 10, 0)
			c5 = r.Int(0, 10, 0)
		}
		xs := r.SliceInt(0, 5, 0, 10)
		if a != 0 || b != 0 {
			return a == 3 && b == 3 && c3 == 2 && c5 == 2 && len(xs) == 2 && xs[0] >= 2 && xs[1] >= 2
		}
		return len(xs) == 2 && xs[0] >= 2 && xs[1] >= 2
	}
	coupledBranchInit := recordTape(func(r *recReplay) {
		_ = coupledBranchProg(r)
	},
		ir.IntEvent(3), ir.IntEvent(3),
		ir.IntEvent(0), ir.IntEvent(2), ir.IntEvent(0), ir.IntEvent(2),
		ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(2),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(2), ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(2), ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	)
	resCoupledBranch := checkedShrink(t, coupledBranchInit, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		if coupledBranchProg(r) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resCoupledBranch.Best.Events[0].IntVal != 0 || resCoupledBranch.Best.Events[1].IntVal != 0 || resCoupledBranch.Best.Events[3].IntVal != 2 {
		t.Fatalf("branch-to-collection coupled Int shrunk to %+v", resCoupledBranch.Best.Events)
	}

	// 5g. Stateless causal live shared.Mode transitions inside binarySearchRuneInSharedAlpha:
	//     - Interval (UTF8 x RuneTable('x'..'z')) -> Custom ("zyxw") on both direct bestR ('x')
	//       and binary-search midpoint ('y') without panicking on Spans(), continuing to "ww",
	//     - Custom ("zyxm") -> Interval (UTF8 x UTF8, 1.1M scalar values) re-dispatching to O(log |UTF8|)
	//       interval binary search down to "dd" without materializing 1.1M runes in reorderCustomRuneAlpha.
	xyzTable := mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{{Lo: 'x', Hi: 'z', Stride: 1}}})
	wxyzCustom := ir.CustomRuneAlphabet("zyxw")
	intToCustProg := func(r *recReplay, forbidX bool) bool {
		s0 := r.Runes(2, 2, &u8First)
		var s1 string
		if s0 == "zz" {
			s1 = r.Runes(2, 2, &xyzTable)
		} else {
			s1 = r.Runes(2, 2, &wxyzCustom)
		}
		if forbidX && (s0[0] == 'x' || s0[1] == 'x') {
			return false
		}
		return s0 == s1
	}
	intToCustInit := recordTape(func(r *recReplay) {
		_ = intToCustProg(r, false)
	}, ir.RunesEvent("zz"), ir.RunesEvent("zz"))
	resIntToCustBest := checkedShrink(t, intToCustInit, Config{Budget: 120}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		if intToCustProg(r, false) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resIntToCustBest.Best.Events[0].StrVal != "ww" {
		t.Fatalf("Interval -> Custom coupled Runes (via bestR) shrunk to %q, want \"ww\"",
			resIntToCustBest.Best.Events[0].StrVal)
	}
	resIntToCustMid := checkedShrink(t, intToCustInit, Config{Budget: 120}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		if intToCustProg(r, true) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resIntToCustMid.Best.Events[0].StrVal != "ww" {
		t.Fatalf("Interval -> Custom coupled Runes (via midpoint) shrunk to %q, want \"ww\"",
			resIntToCustMid.Best.Events[0].StrVal)
	}
	// Tight-budget in-pass re-dispatch proof: with Budget=2 on length-1 ("z","z"), Trial 1
	// shrinks "z"->"x" (flipping Interval -> Custom) and in-pass re-dispatch immediately shrinks
	// "x"->"w" on Trial 2 before Pass 4 can burn budget on uncoupled single-side probes.
	intToCust1Init := recordTape(func(r *recReplay) {
		_ = r.Runes(1, 1, &u8First)
		_ = r.Runes(1, 1, &xyzTable)
	}, ir.RunesEvent("z"), ir.RunesEvent("z"))
	resIntToCustTight := checkedShrink(t, intToCust1Init, Config{Budget: 2}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		s0 := r.Runes(1, 1, &u8First)
		var s1 string
		if s0 == "z" {
			s1 = r.Runes(1, 1, &xyzTable)
		} else {
			s1 = r.Runes(1, 1, &wxyzCustom)
		}
		if s0 == s1 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resIntToCustTight.Best.Events[0].StrVal != "w" {
		t.Fatalf("tight-budget Interval -> Custom in-pass re-dispatch got %q in %d trials, want \"w\"",
			resIntToCustTight.Best.Events[0].StrVal, resIntToCustTight.Trials)
	}

	// Active midpoint mode-flip abort controls:
	// 1) Interval ('x'..'z') -> Custom ("zabyxw", containing 'a' out of target order) on midpoint 'y':
	//    under Budget=4, aborting active interval search immediately re-orders to "abwxyz" and hits 'w' on Trial 4.
	zabyxwCustom := ir.CustomRuneAlphabet("zabyxw")
	resMidIntToCustTight := checkedShrink(t, intToCust1Init, Config{Budget: 4}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		s0 := r.Runes(1, 1, &u8First)
		var s1 string
		if s0 == "z" {
			s1 = r.Runes(1, 1, &xyzTable)
		} else {
			s1 = r.Runes(1, 1, &zabyxwCustom)
		}
		if s0 == s1 && (s0 == "z" || s0 == "y" || s0 == "w") {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resMidIntToCustTight.Best.Events[0].StrVal != "w" {
		t.Fatalf("midpoint Interval -> Custom abort got %q in %d trials, want \"w\"",
			resMidIntToCustTight.Best.Events[0].StrVal, resMidIntToCustTight.Trials)
	}

	// 2) Custom ("zyxwm") -> UTF8 on midpoint 'x' (rejecting custom target 'm'):
	//    under Budget=7, aborting active custom search immediately bisects UTF8('a'..'x') down to 'd' on Trial 7.
	zyxwmCustom := ir.CustomRuneAlphabet("zyxwm")
	custToU81Init := recordTape(func(r *recReplay) {
		_ = r.Runes(1, 1, &u8First)
		_ = r.Runes(1, 1, &zyxwmCustom)
	}, ir.RunesEvent("z"), ir.RunesEvent("z"))
	resMidCustToU8Tight := checkedShrink(t, custToU81Init, Config{Budget: 7}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		s0 := r.Runes(1, 1, &u8First)
		var s1 string
		if s0 == "z" {
			s1 = r.Runes(1, 1, &zyxwmCustom)
		} else {
			s1 = r.Runes(1, 1, &u8First)
		}
		if s0 == s1 && s0 != "m" && s0[0] >= 'd' {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resMidCustToU8Tight.Best.Events[0].StrVal != "d" {
		t.Fatalf("midpoint Custom -> UTF8 abort got %q in %d trials, want \"d\"",
			resMidCustToU8Tight.Best.Events[0].StrVal, resMidCustToU8Tight.Trials)
	}

	mxyzCustom := ir.CustomRuneAlphabet("zyxm")
	custToU8Prog := func(r *recReplay) bool {
		s0 := r.Runes(2, 2, &u8First)
		var s1 string
		if s0 == "zz" {
			s1 = r.Runes(2, 2, &mxyzCustom)
		} else {
			s1 = r.Runes(2, 2, &u8First)
		}
		return s0 == s1 && s0[0] >= 'd' && s0[1] >= 'd'
	}
	custToU8Init := recordTape(func(r *recReplay) {
		_ = custToU8Prog(r)
	}, ir.RunesEvent("zz"), ir.RunesEvent("zz"))
	resCustToU8 := checkedShrink(t, custToU8Init, Config{Budget: 120}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		if custToU8Prog(r) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resCustToU8.Best.Events[0].StrVal != "dd" {
		t.Fatalf("Custom -> UTF8 coupled Runes shrunk to %q, want \"dd\"",
			resCustToU8.Best.Events[0].StrVal)
	}

	// 6. Acyclic i < j paired-delta transfers (Int diff/sum/negative, Uint diff/sum/upward).
	// 6a. Stateless causal branch-to-closed-SpanCollection mid-shrinkPairedDelta:
	//     pair (0, 1) transferring (2, 2) -> (0, 4) removes 4 prefix Ints so pre-collected
	//     pair (3, 5) now lands on [3]=closed SpanCollection length header Int(2) and [5]=xs[0] Int(1).
	deltaBranchProg := func(r *recReplay) bool {
		p0 := r.Int(0, 10, 0)
		p1 := r.Int(0, 10, 0)
		var x3, x5 int64
		if p0 > 0 {
			_ = r.Int(0, 10, 0)
			x3 = r.Int(0, 10, 0)
			_ = r.Int(0, 10, 0)
			x5 = r.Int(0, 10, 0)
		}
		xs := r.SliceInt(0, 5, 0, 10)
		if p0 > 0 {
			return p0+p1 == 4 && x3 == 2 && x5 == 1 && len(xs) == 2 && xs[0] >= 1 && xs[1] >= 1
		}
		return p1 == 4 && len(xs) == 2 && xs[0] >= 1 && xs[1] >= 1
	}
	deltaBranchInit := recordTape(func(r *recReplay) {
		_ = deltaBranchProg(r)
	},
		ir.IntEvent(2), ir.IntEvent(2),
		ir.IntEvent(0), ir.IntEvent(2), ir.IntEvent(0), ir.IntEvent(1),
		ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(2),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	)
	resDeltaBranch := checkedShrink(t, deltaBranchInit, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		if deltaBranchProg(r) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resDeltaBranch.Best.Events[0].IntVal != 0 || resDeltaBranch.Best.Events[1].IntVal != 4 || resDeltaBranch.Best.Events[3].IntVal != 2 {
		t.Fatalf("branch-to-collection paired-delta shrunk to %+v", resDeltaBranch.Best.Events)
	}
	diffTape := recordTape(func(r *recReplay) {
		_ = r.Int(-10000, 10000, 0)
		_ = r.Int(-10000, 10000, 0)
	}, ir.IntEvent(1000), ir.IntEvent(1050))
	resDiff := checkedShrink(t, diffTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.Int(-10000, 10000, 0)
		b := r.Int(-10000, 10000, 0)
		if b-a == 50 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resDiff.Best.Events[0].IntVal != 0 || resDiff.Best.Events[1].IntVal != 50 {
		t.Fatalf("Int paired-delta (a-d,b-d) shrunk to (%d,%d), want (0,50)",
			resDiff.Best.Events[0].IntVal, resDiff.Best.Events[1].IntVal)
	}

	// Partial binary-search paired-delta (can only shift down to a>=30, exercising hi/2 loop!).
	resPartial := checkedShrink(t, diffTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.Int(-10000, 10000, 0)
		b := r.Int(-10000, 10000, 0)
		if a >= 30 && b-a == 50 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resPartial.Best.Events[0].IntVal != 30 || resPartial.Best.Events[1].IntVal != 80 {
		t.Fatalf("Int partial paired-delta shrunk to (%d,%d), want (30,80)",
			resPartial.Best.Events[0].IntVal, resPartial.Best.Events[1].IntVal)
	}

	negDiffTape := recordTape(func(r *recReplay) {
		_ = r.Int(math.MinInt64, math.MaxInt64, 0)
		_ = r.Int(math.MinInt64, math.MaxInt64, 0)
	}, ir.IntEvent(-1000), ir.IntEvent(-950))
	resNegDiff := checkedShrink(t, negDiffTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.Int(math.MinInt64, math.MaxInt64, 0)
		b := r.Int(math.MinInt64, math.MaxInt64, 0)
		if b-a == 50 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resNegDiff.Best.Events[0].IntVal != 0 || resNegDiff.Best.Events[1].IntVal != 50 {
		t.Fatalf("negative Int paired-delta shrunk to (%d,%d), want (0,50)",
			resNegDiff.Best.Events[0].IntVal, resNegDiff.Best.Events[1].IntVal)
	}

	uSumTape := recordTape(func(r *recReplay) {
		_ = r.Uint(0, 500, 0)
		_ = r.Uint(0, 500, 0)
	}, ir.UintEvent(80), ir.UintEvent(40))
	resUSum := checkedShrink(t, uSumTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.Uint(0, 500, 0)
		b := r.Uint(0, 500, 0)
		if a+b == 120 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resUSum.Best.Events[0].UintVal != 0 || resUSum.Best.Events[1].UintVal != 120 {
		t.Fatalf("Uint paired-delta (a-d,b+d) shrunk to (%d,%d), want (0,120)",
			resUSum.Best.Events[0].UintVal, resUSum.Best.Events[1].UintVal)
	}
	// Upward Uint paired-delta with bHeadroom == 0 edge + partial shift.
	uUpTape := recordTape(func(r *recReplay) {
		_ = r.Uint(0, 500, 100)
		_ = r.Uint(0, 500, 0)
	}, ir.UintEvent(10), ir.UintEvent(20))
	resUUp := checkedShrink(t, uUpTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.Uint(0, 500, 100)
		b := r.Uint(0, 500, 0)
		if b-a == 10 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resUUp.Best.Events[0].UintVal != 100 || resUUp.Best.Events[1].UintVal != 110 {
		t.Fatalf("Uint upward paired-delta shrunk to (%d,%d), want (100,110)",
			resUUp.Best.Events[0].UintVal, resUUp.Best.Events[1].UintVal)
	}

	// 7. Custom ShrinkTo targets in shrinkIntGroup / shrinkUintGroup (separated beyond
	//    pairedDeltaWindow so shrinkIntGroup/shrinkUintGroup are verified directly, never
	//    drifting away from any member's ShrinkTo target).
	for _, tc := range []struct {
		name              string
		cur, t0, t1, want int64
	}{
		{"same_at_target", 50, 50, 50, 50},
		{"same_above", 80, 50, 50, 50},
		{"same_below", 20, 50, 50, 50},
		{"mixed_between", 50, 20, 80, 50},
		{"mixed_above", 90, 20, 80, 80},
		{"mixed_below", 10, 20, 80, 20},
	} {
		intEvs := make([]ir.Event, 10)
		uintEvs := make([]ir.Event, 10)
		for i := range 10 {
			intEvs[i] = ir.IntEvent(0)
			uintEvs[i] = ir.UintEvent(0)
		}
		intEvs[0], intEvs[9] = ir.IntEvent(tc.cur), ir.IntEvent(tc.cur)
		intTape := recordTape(func(r *recReplay) {
			_ = r.Int(0, 100, tc.t0)
			for range 8 {
				_ = r.Int(0, 100, 0)
			}
			_ = r.Int(0, 100, tc.t1)
		}, intEvs...)
		resIT := checkedShrink(t, intTape, Config{Budget: 100}, func(cand Tape) EvalResult {
			return EvalResult{Accepted: cand.Events[0].IntVal == cand.Events[9].IntVal}
		})
		if resIT.Best.Events[0].IntVal != tc.want || resIT.Best.Events[9].IntVal != tc.want {
			t.Fatalf("coupled Int ShrinkTo %s: got (%d,%d), want (%d,%d)",
				tc.name, resIT.Best.Events[0].IntVal, resIT.Best.Events[9].IntVal, tc.want, tc.want)
		}

		uintEvs[0], uintEvs[9] = ir.UintEvent(uint64(tc.cur)), ir.UintEvent(uint64(tc.cur))
		uintTapeTC := recordTape(func(r *recReplay) {
			_ = r.Uint(0, 100, uint64(tc.t0))
			for range 8 {
				_ = r.Uint(0, 100, 0)
			}
			_ = r.Uint(0, 100, uint64(tc.t1))
		}, uintEvs...)
		resUT := checkedShrink(t, uintTapeTC, Config{Budget: 100}, func(cand Tape) EvalResult {
			return EvalResult{Accepted: cand.Events[0].UintVal == cand.Events[9].UintVal}
		})
		if resUT.Best.Events[0].UintVal != uint64(tc.want) || resUT.Best.Events[9].UintVal != uint64(tc.want) {
			t.Fatalf("coupled Uint ShrinkTo %s: got (%d,%d), want (%d,%d)",
				tc.name, resUT.Best.Events[0].UintVal, resUT.Best.Events[9].UintVal, tc.want, tc.want)
		}
	}

	// 8. Custom ByteAlphabet shrink order preserved across shrinkCoupledBytes.
	revAlpha := ir.CustomByteAlphabet([]byte{'z', 'y', 'x'})
	resRevB := checkedShrink(t, recordTape(func(r *recReplay) {
		_ = r.Bytes(2, 2, &revAlpha)
		_ = r.Bytes(2, 2, &revAlpha)
	}, ir.BytesEvent([]byte("xx")), ir.BytesEvent([]byte("xx"))), Config{Budget: 100}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: bytes.Equal(cand.Events[0].BytesVal, cand.Events[1].BytesVal)}
	})
	if string(resRevB.Best.Events[0].BytesVal) != "zz" || string(resRevB.Best.Events[1].BytesVal) != "zz" {
		t.Fatalf("coupled custom ByteAlphabet shrunk to (%q,%q), want (\"zz\",\"zz\")",
			resRevB.Best.Events[0].BytesVal, resRevB.Best.Events[1].BytesVal)
	}

	// 9. Zero-Meta paired-delta MUST NOT accept worse Recorded when adaptive replay clamps a back.
	resClampInt := checkedShrink(t, bareAlignedTape(ir.IntEvent(5), ir.IntEvent(10)), Config{Budget: 200}, func(cand Tape) EvalResult {
		c := NewReplayCursor(cand.Events)
		a := c.Int(5, 100, 5) // clamps a >= 5!
		b := c.Int(0, 100, 0)
		if b >= 10 {
			return EvalResult{
				Accepted: true,
				Recorded: bareAlignedTape(ir.IntEvent(a), ir.IntEvent(b)),
			}
		}
		return EvalResult{}
	})
	if resClampInt.Best.Events[0].IntVal != 5 || resClampInt.Best.Events[1].IntVal != 10 {
		t.Fatalf("zero-Meta Int paired-delta regressed clamped tape to (%d,%d), want (5,10)",
			resClampInt.Best.Events[0].IntVal, resClampInt.Best.Events[1].IntVal)
	}
	resClampUint := checkedShrink(t, bareAlignedTape(ir.UintEvent(5), ir.UintEvent(10)), Config{Budget: 200}, func(cand Tape) EvalResult {
		c := NewReplayCursor(cand.Events)
		a := c.Uint(5, 100, 5) // clamps a >= 5!
		b := c.Uint(0, 100, 0)
		if b >= 10 {
			return EvalResult{
				Accepted: true,
				Recorded: bareAlignedTape(ir.UintEvent(a), ir.UintEvent(b)),
			}
		}
		return EvalResult{}
	})
	if resClampUint.Best.Events[0].UintVal != 5 || resClampUint.Best.Events[1].UintVal != 10 {
		t.Fatalf("wire-decoded Uint paired-delta regressed clamped tape to (%d,%d), want (5,10)",
			resClampUint.Best.Events[0].UintVal, resClampUint.Best.Events[1].UintVal)
	}

	// 10. Coupled Float inward subnormal clamping: never widens outside member domain!
	posSub := math.Float64frombits(10)
	negSub := math.Float64frombits(0x800000000000000a)
	minNorm64 := math.Float64frombits(0x0010000000000000)
	loSubPos, hiSubPos, _ := ir.Float64RangeBounds(posSub, 10.0, ir.FloatSubnormal)
	loNormAll, hiNormAll, _ := ir.Float64RangeBounds(-10.0, 10.0, 0)
	resSubPos := checkedShrink(t, recordTape(func(r *recReplay) {
		_ = r.Float64(ir.FloatSubnormal, loSubPos, hiSubPos)
		_ = r.Float64(0, loNormAll, hiNormAll)
	}, ir.Float64Event(5.0), ir.Float64Event(5.0)), Config{Budget: 200}, func(cand Tape) EvalResult {
		x0 := math.Float64frombits(cand.Events[0].UintVal)
		x1 := math.Float64frombits(cand.Events[1].UintVal)
		if x0 < posSub {
			t.Fatalf("coupled Float proposed %g below member 0 min %g", x0, posSub)
		}
		if _, ok := ir.Float64ToRank(x1, 0); !ok {
			t.Fatalf("coupled Float proposed non-normal %g for member 1 (flags=0)", x1)
		}
		if cand.Events[0].UintVal == cand.Events[1].UintVal && x0 < minNorm64 {
			t.Fatalf("coupled Float widened joint proposal below +minNormal: %g", x0)
		}
		return EvalResult{Accepted: cand.Events[0].UintVal == cand.Events[1].UintVal}
	})
	if got := math.Float64frombits(resSubPos.Best.Events[0].UintVal); got != minNorm64 {
		t.Fatalf("coupled Float positive subnormal inward clamp shrunk to %g, want +minNormal (%g)", got, minNorm64)
	}

	loSubNeg, hiSubNeg, _ := ir.Float64RangeBounds(-10.0, negSub, ir.FloatSubnormal)
	resSubNeg := checkedShrink(t, recordTape(func(r *recReplay) {
		_ = r.Float64(ir.FloatSubnormal, loSubNeg, hiSubNeg)
		_ = r.Float64(0, loNormAll, hiNormAll)
	}, ir.Float64Event(-5.0), ir.Float64Event(-5.0)), Config{Budget: 200}, func(cand Tape) EvalResult {
		x0 := math.Float64frombits(cand.Events[0].UintVal)
		x1 := math.Float64frombits(cand.Events[1].UintVal)
		if x0 > negSub {
			t.Fatalf("coupled Float proposed %g above member 0 max %g", x0, negSub)
		}
		if _, ok := ir.Float64ToRank(x1, 0); !ok {
			t.Fatalf("coupled Float proposed non-normal %g for member 1 (flags=0)", x1)
		}
		if cand.Events[0].UintVal == cand.Events[1].UintVal && x0 > -minNorm64 {
			t.Fatalf("coupled Float widened joint proposal above -minNormal: %g", x0)
		}
		return EvalResult{Accepted: cand.Events[0].UintVal == cand.Events[1].UintVal}
	})
	if got := math.Float64frombits(resSubNeg.Best.Events[0].UintVal); got != -minNorm64 {
		t.Fatalf("coupled Float negative subnormal inward clamp shrunk to %g, want -minNormal (%g)", got, -minNorm64)
	}

	// 11. shrinkPairDelta mid-loop adaptive jump to target: once adaptive replay moves ia to its
	//     target (0), shrinkPairDelta MUST NOT propose candidates stepping ia past target (< 0).
	resJump := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(150)},
		Meta:   []EventMeta{IntMeta(-200, 200, 0), IntMeta(-200, 200, 0)},
	}, Config{Budget: 40}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
		if a < 0 {
			t.Fatalf("shrinkPairDelta proposed candidate moving ia past target 0: (%d,%d)", a, b)
		}
		if a == 50 && b == 100 {
			// Adaptive replay jumps a directly to target 0 while keeping b = 100!
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.IntEvent(0), ir.IntEvent(100)},
					Meta:   []EventMeta{IntMeta(-200, 200, 0), IntMeta(-200, 200, 0)},
				},
			}
		}
		return EvalResult{}
	})
	if resJump.Best.Events[0].IntVal != 0 || resJump.Best.Events[1].IntVal != 100 {
		t.Fatalf("shrinkPairDelta adaptive jump got (%d,%d), want (0,100)",
			resJump.Best.Events[0].IntVal, resJump.Best.Events[1].IntVal)
	}

	// Asymmetric bHeadroom: b=110 in [0,120] has 110 downward headroom vs only 10 upward headroom,
	// shrinking b-a==10 from (100,110) must jump directly to (0,10) once Pass 6 runs (Budget=20).
	resAsym := checkedShrink(t, recordTape(func(r *recReplay) {
		_ = r.Int(0, 120, 0)
		_ = r.Int(0, 120, 0)
	}, ir.IntEvent(100), ir.IntEvent(110)), Config{Budget: 20}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: cand.Events[1].IntVal-cand.Events[0].IntVal == 10}
	})
	if resAsym.Best.Events[0].IntVal != 0 || resAsym.Best.Events[1].IntVal != 10 {
		t.Fatalf("asymmetric bHeadroom paired-delta got (%d,%d) in %d trials, want (0,10)",
			resAsym.Best.Events[0].IntVal, resAsym.Best.Events[1].IntVal, resAsym.Trials)
	}

	// Post-replay rejection on tryMag(maxMag) MUST return false so shrinkPairDelta falls through to hi/2 binary search!
	resAcceptRecFallthrough := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(50)},
		Meta:   []EventMeta{IntMeta(0, 200, 0), IntMeta(0, 200, 0)},
	}, Config{Budget: 25}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
		if a == 0 && b == 150 {
			// Adaptive replay clamps a back to 100 while b shifts up to 150 -> compareShrinkTapes rejects!
			return EvalResult{
				Accepted: true,
				Recorded: Tape{Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(150)}, Meta: []EventMeta{IntMeta(0, 200, 0), IntMeta(0, 200, 0)}},
			}
		}
		if a == 50 && b == 100 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if resAcceptRecFallthrough.Best.Events[0].IntVal != 50 || resAcceptRecFallthrough.Best.Events[1].IntVal != 100 {
		t.Fatalf("acceptRec rejection did not continue to binary search: got (%d,%d), want (50,100)",
			resAcceptRecFallthrough.Best.Events[0].IntVal, resAcceptRecFallthrough.Best.Events[1].IntVal)
	}
}

func verifyClosedLoopShrinkOracle(
	t *testing.T,
	name string,
	seedEvents []ir.Event,
	budget int,
	evalProg func(*recReplay) bool,
	checkAnalyticalMin func(*testing.T, *recReplay),
) {
	t.Helper()
	eval := func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		if evalProg(r) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	}
	origRes := eval(Tape{Events: seedEvents})
	if !origRes.Accepted {
		t.Fatalf("%s: initial seed witness did not trigger fault", name)
	}
	orig := origRes.Recorded

	// 1 & 2. Candidate/span/order/budget/determinism/fixpoint verification via checkedShrink.
	res1 := checkedShrink(t, orig, Config{Budget: budget}, eval)

	// 3. Closed-loop ReplayCursor fixed-point canonicality, Meta alignment, span balance, and wire round-trip totality.
	if len(res1.Best.Meta) != len(res1.Best.Events) {
		t.Fatalf("%s: minimized tape Meta len %d != Events len %d", name, len(res1.Best.Meta), len(res1.Best.Events))
	}
	reEval := eval(res1.Best)
	if !reEval.Accepted {
		t.Fatalf("%s: minimized tape rejected on ReplayCursor re-evaluation", name)
	}
	if len(reEval.Recorded.Meta) != len(reEval.Recorded.Events) {
		t.Fatalf("%s: re-evaluated tape Meta len %d != Events len %d",
			name, len(reEval.Recorded.Meta), len(reEval.Recorded.Events))
	}
	if !ir.EqualEvents(reEval.Recorded.Events, res1.Best.Events) {
		t.Fatalf("%s: ReplayCursor re-evaluation drifted from minimized events:\ngot:  %+v\nwant: %+v",
			name, reEval.Recorded.Events, res1.Best.Events)
	}
	if _, bal := ir.BuildSpanTree(res1.Best.Events); !bal {
		t.Fatalf("%s: minimized tape has unbalanced spans: %+v", name, res1.Best.Events)
	}
	wireTok := ir.EncodeToken(ir.Token{Events: res1.Best.Events})
	decTok, err := ir.DecodeToken(wireTok)
	if err != nil || !ir.EqualEvents(decTok.Events, res1.Best.Events) {
		t.Fatalf("%s: wire round-trip failed on minimized tape: err=%v", name, err)
	}

	// 4 & 5. Domain legality and analytical global minimality.
	rMin := newRecReplay(res1.Best)
	if !evalProg(rMin) {
		t.Fatalf("%s: final decode did not satisfy fault predicate", name)
	}
	rCheck := newRecReplay(res1.Best)
	checkAnalyticalMin(t, rCheck)
}

type oracleAST struct {
	isAdd       bool
	val         int64
	left, right *oracleAST
}

func evalOracleAST(n *oracleAST) int64 {
	if !n.isAdd {
		return n.val
	}
	return evalOracleAST(n.left) + evalOracleAST(n.right)
}

func replayOracleAST(t *testing.T, r *recReplay, depth int) *oracleAST {
	r.push(ir.SpanRecursive, "oracleAST", RecursiveMeta(0x77))
	weights := []uint32{1, 1}
	arm := 0
	if depth < 16 {
		arm = r.Choice(weights)
	}
	r.push(ir.SpanBranch, strconv.Itoa(arm), EventMeta{})
	var nd *oracleAST
	if arm == 0 {
		v := r.Int(0, 500, 0)
		if v < 0 || v > 500 {
			t.Fatalf("oracleAST leaf Int out of bounds: %d", v)
		}
		nd = &oracleAST{val: v}
	} else {
		l := replayOracleAST(t, r, depth+1)
		ri := replayOracleAST(t, r, depth+1)
		nd = &oracleAST{isAdd: true, left: l, right: ri}
	}
	r.pop()
	r.pop()
	return nd
}

// TestGenerativeClosedLoopShrinkReplayOracle synthesizes 32 randomized dependent
// Choice-IR programs across all 7 primitives (including both Float32 and Float64
// fractional dyadic mantissa thresholds), SpanBranch arm switching with trailing
// sibling-span alignment preservation, SpanCollection (SliceInt and DepSlice),
// SpanSubslice, Perm, coupled equal-group & paired-delta transfers, and
// SpanRecursive AST lifting, verifying determinism, fixpoint idempotency,
// ReplayCursor canonicality, Meta/span/wire legality, and analytical minimality.
func TestGenerativeClosedLoopShrinkReplayOracle(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x20261227, 0x5171))
	bAlpha := ir.ByteRangeAlphabet('a', 'f')
	rAlpha := ir.CustomRuneAlphabet("αβγδ")
	loF64, hiF64, _ := ir.Float64RangeBounds(0.0, 200.0, 0)
	loF32, hiF32, _ := ir.Float32RangeBounds(0.0, 100.0, 0)
	weights := []uint32{0, 2, 0, 3}

	// Family 1A (4 synthesized programs): Scalar and sequence Choice-IR primitives (Bool, Int, Uint,
	// Float64, Float32, Bytes, Runes, Rune), including fractional dyadic thresholds exercising
	// active-width IEEE-754 mantissa halving.
	for range 4 {
		kInt := int64(5 + rng.IntN(40))
		kUint := uint64(3 + rng.IntN(30))
		kFloat64 := float64(2+rng.IntN(25)) + 0.5
		kFloat32 := float32(1+rng.IntN(20)) + 0.25
		minByte := byte('b' + rng.IntN(4))
		minRune := rAlpha.At(uint64(1 + rng.IntN(3)))

		multiPrimProg := func(r *recReplay) bool {
			r.push(ir.SpanDraw, "all_prims", EventMeta{})
			b := r.Bool()
			iv := r.Int(-100, 100, 0)
			uv := r.Uint(0, 100, 0)
			fv64 := r.Float64(0, loF64, hiF64)
			fv32 := r.Float32(0, loF32, hiF32)
			bs := r.Bytes(1, 5, &bAlpha)
			rs := r.Runes(1, 4, &rAlpha)
			rn := r.Rune(&rAlpha)
			r.pop()
			if iv < -100 || iv > 100 || uv > 100 || fv64 < 0 || fv64 > 200 ||
				fv32 < 0 || fv32 > 100 || len(bs) < 1 || len(bs) > 5 || !rAlpha.Contains(rn) {
				t.Fatalf("Family 1A domain violation")
			}
			return b && iv >= kInt && uv >= kUint && fv64 >= kFloat64 && fv32 >= kFloat32 &&
				bs[len(bs)-1] >= minByte && strings.ContainsRune(rs, minRune) && rn >= minRune
		}
		seed := []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "all_prims"),
			ir.BoolEvent(true),
			ir.IntEvent(95),
			ir.UintEvent(88),
			ir.Float64Event(173.84375),
			ir.Float32Event(87.9375),
			ir.BytesEvent([]byte("fffe" + string(minByte))),
			ir.RunesEvent("δδ" + string(minRune)),
			ir.RunesEvent("δ"),
			ir.PopSpanEvent(),
		}
		verifyClosedLoopShrinkOracle(t, "family1a_all_primitives", seed, 1100, multiPrimProg, func(t *testing.T, r *recReplay) {
			r.push(ir.SpanDraw, "all_prims", EventMeta{})
			b := r.Bool()
			iv := r.Int(-100, 100, 0)
			uv := r.Uint(0, 100, 0)
			fv64 := r.Float64(0, loF64, hiF64)
			fv32 := r.Float32(0, loF32, hiF32)
			bs := r.Bytes(1, 5, &bAlpha)
			rs := r.Runes(1, 4, &rAlpha)
			rn := r.Rune(&rAlpha)
			r.pop()
			if !b || iv != kInt || uv != kUint || fv64 != kFloat64 || fv32 != kFloat32 ||
				string(bs) != string(minByte) || rs != string(minRune) || rn != minRune {
				t.Fatalf("family1a_all_primitives non-minimal: b=%v iv=%d/%d uv=%d/%d f64=%v/%v f32=%v/%v bs=%q rs=%q rn=%U",
					b, iv, kInt, uv, kUint, fv64, kFloat64, fv32, kFloat32, bs, rs, rn)
			}
		})
	}

	// Family 1B (4 synthesized programs): Dependent Choice + SpanBranch arm switch (arm 3 -> arm 1)
	// followed by a trailing sibling SpanDraw, verifying replaced-arm subtree discard onto non-zero
	// ShrinkTo target AND sibling-span alignment preservation across the arm switch.
	for range 4 {
		arm1Target := int64(60 + rng.IntN(30))
		sibFloor := int64(7 + rng.IntN(25))
		branchProg := func(r *recReplay) bool {
			r.push(ir.SpanDraw, "branch", EventMeta{})
			arm := r.Choice(weights)
			if arm != 1 && arm != 3 {
				t.Fatalf("illegal zero-weight arm %d", arm)
			}
			r.push(ir.SpanBranch, strconv.Itoa(arm), EventMeta{})
			var branchOK bool
			if arm == 1 {
				// Shrink target is arm1Target, so switching arm 3 -> 1 defaults v to arm1Target!
				v := r.Int(0, 200, arm1Target)
				branchOK = v == arm1Target
			} else {
				x := r.Int(0, 500, 0)
				s := r.Bytes(2, 6, &bAlpha)
				branchOK = x >= 20 && len(s) >= 2
			}
			r.pop()
			r.pop()

			r.push(ir.SpanDraw, "trailing_sibling", EventMeta{})
			sib := r.Int(0, 200, 0)
			r.pop()
			return branchOK && sib >= sibFloor
		}
		seedSwitch := []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "branch"),
			ir.ChoiceEvent(3),
			ir.PushSpanEvent(ir.SpanBranch, "3"),
			ir.IntEvent(350),
			ir.BytesEvent([]byte("fedcba")),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanDraw, "trailing_sibling"),
			ir.IntEvent(sibFloor + 90),
			ir.PopSpanEvent(),
		}
		verifyClosedLoopShrinkOracle(t, "family1b_branch_switch_sibling", seedSwitch, 400, branchProg, func(t *testing.T, r *recReplay) {
			r.push(ir.SpanDraw, "branch", EventMeta{})
			arm := r.Choice(weights)
			r.push(ir.SpanBranch, strconv.Itoa(arm), EventMeta{})
			v := r.Int(0, 200, arm1Target)
			r.pop()
			r.pop()
			r.push(ir.SpanDraw, "trailing_sibling", EventMeta{})
			sib := r.Int(0, 200, 0)
			r.pop()
			if arm != 1 || v != arm1Target || sib != sibFloor {
				t.Fatalf("family1b_branch_switch_sibling non-minimal: arm=%d v=%d/%d sib=%d/%d",
					arm, v, arm1Target, sib, sibFloor)
			}
		})
	}

	// Family 2 (4 synthesized programs): Scattered SpanCollection subset + order minimization.
	for range 4 {
		nInit := 16 + rng.IntN(8)
		loT := int64(4 + rng.IntN(15))
		hiT := loT + int64(3+rng.IntN(15))
		vals := make([]int64, nInit)
		for i := range vals {
			vals[i] = int64(rng.IntN(3))
		}
		p1 := 2 + rng.IntN(5)
		p2 := 10 + rng.IntN(nInit-10)
		vals[p1] = hiT + 40
		vals[p2] = loT + 30
		initSlice := buildSliceTape(0, 30, vals, 0, 200)

		verifyClosedLoopShrinkOracle(t, "family2_collection", initSlice.Events, 700, func(r *recReplay) bool {
			xs := r.SliceInt(0, 30, 0, 200)
			hasHi, hasLo := false, false
			for _, v := range xs {
				if v < 0 || v > 200 {
					t.Fatalf("SliceInt element out of bounds: %d", v)
				}
				if v >= hiT && !hasHi {
					hasHi = true
				} else if v >= loT {
					hasLo = true
				}
			}
			return hasHi && hasLo
		}, func(t *testing.T, r *recReplay) {
			got := r.SliceInt(0, 30, 0, 200)
			want := []int64{loT, hiT}
			if !slices.Equal(got, want) {
				t.Fatalf("family2_collection got %v, want %v", got, want)
			}
		})
	}

	// Family 3 (4 synthesized programs): Dependent DepSlice where each element's min bound is the previous element.
	for range 4 {
		goal := int64(10 + rng.IntN(40))
		depSeed := []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(3),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(goal + 20), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(goal + 45), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(goal + 80), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}
		readDep := func(r *recReplay) []int64 {
			r.push(ir.SpanCollection, "", EventMeta{})
			n := int(r.Int(1, 5, 1))
			out := make([]int64, n)
			prev := int64(0)
			for i := range n {
				r.push(ir.SpanElement, "", EventMeta{})
				v := r.Int(prev, 200, prev)
				if v < prev || v > 200 {
					t.Fatalf("DepSlice bound violated: %d < %d", v, prev)
				}
				out[i] = v
				prev = v
				r.pop()
			}
			r.pop()
			return out
		}
		verifyClosedLoopShrinkOracle(t, "family3_depslice", depSeed, 600, func(r *recReplay) bool {
			xs := readDep(r)
			return len(xs) >= 2 && xs[len(xs)-1] >= goal
		}, func(t *testing.T, r *recReplay) {
			got := readDep(r)
			want := []int64{0, goal}
			if !slices.Equal(got, want) {
				t.Fatalf("family3_depslice got %v, want %v", got, want)
			}
		})
	}

	// Family 4 (4 synthesized programs): SpanSubslice Knuth Algorithm S index-set shrinking.
	for range 4 {
		n := 8 + rng.IntN(4)
		kReq := 2 + rng.IntN(2)
		minLast := kReq + 1 + rng.IntN(n-kReq-1)
		var initIdxs []int
		for i := range n {
			if i >= n-kReq-2 {
				initIdxs = append(initIdxs, i)
			}
		}
		initSubEvs, _ := EncodeSubsliceSpan("", SubsliceMeta(n, 1, n), initIdxs, false)
		verifyClosedLoopShrinkOracle(t, "family4_subslice", initSubEvs, 600, func(r *recReplay) bool {
			idxs := r.Subslice(n, 1, n)
			for i, idx := range idxs {
				if idx < 0 || idx >= n || (i > 0 && idx <= idxs[i-1]) {
					t.Fatalf("illegal Subslice indices: %v (n=%d)", idxs, n)
				}
			}
			return len(idxs) >= kReq && idxs[len(idxs)-1] >= minLast
		}, func(t *testing.T, r *recReplay) {
			got := r.Subslice(n, 1, n)
			want := make([]int, kReq)
			for i := range kReq - 1 {
				want[i] = i
			}
			want[kReq-1] = minLast
			if !slices.Equal(got, want) {
				t.Fatalf("family4_subslice got %v, want %v", got, want)
			}
		})
	}

	// Family 5 (4 synthesized programs): Perm Lehmer-code inversion minimization.
	for range 4 {
		n := 5 + rng.IntN(2)
		pos := rng.IntN(n - 2)
		minVal := pos + 1 + rng.IntN(n-pos-1)
		// Initial high-inversion permutation placing n-1 at pos and reversing all remaining elements.
		var initPerm []int
		for v := n - 2; v >= 0; v-- {
			initPerm = append(initPerm, v)
		}
		initPerm = slices.Insert(initPerm, pos, n-1)
		var revSeed []ir.Event
		for _, d := range EncodeLehmer(initPerm) {
			revSeed = append(revSeed, ir.IntEvent(int64(d)))
		}
		verifyClosedLoopShrinkOracle(t, "family5_perm", revSeed, 600, func(r *recReplay) bool {
			p := r.Perm(n)
			seen := make([]bool, n)
			for _, v := range p {
				if v < 0 || v >= n || seen[v] {
					t.Fatalf("illegal permutation: %v", p)
				}
				seen[v] = true
			}
			return p[pos] >= minVal
		}, func(t *testing.T, r *recReplay) {
			got := r.Perm(n)
			// Unique minimum-inversion permutation placing minVal at pos puts sorted remaining elements around pos.
			var want []int
			for v := range n {
				if v != minVal {
					want = append(want, v)
				}
			}
			want = slices.Insert(want, pos, minVal)
			if !slices.Equal(got, want) {
				t.Fatalf("family5_perm got %v, want %v (pos=%d minVal=%d)", got, want, pos, minVal)
			}
		})
	}

	// Family 6 (4 synthesized programs): Coupled equal-scalar + paired-delta transfer (a == b && c + d == sumGoal).
	for range 4 {
		eqFloor := int64(15 + rng.IntN(50))
		sumGoal := int64(40 + rng.IntN(120))
		cStart := sumGoal - int64(10+rng.IntN(25))
		dStart := sumGoal - cStart
		seed := []ir.Event{
			ir.IntEvent(-(eqFloor + 120)),
			ir.IntEvent(-(eqFloor + 120)),
			ir.IntEvent(cStart),
			ir.IntEvent(dStart),
		}
		verifyClosedLoopShrinkOracle(t, "family6_coupled", seed, 800, func(r *recReplay) bool {
			a := r.Int(-500, 500, 0)
			b := r.Int(-500, 500, 0)
			c := r.Int(0, 500, 0)
			d := r.Int(0, 500, 0)
			return a == b && (a >= eqFloor || a <= -eqFloor) && c+d == sumGoal
		}, func(t *testing.T, r *recReplay) {
			a := r.Int(-500, 500, 0)
			b := r.Int(-500, 500, 0)
			c := r.Int(0, 500, 0)
			d := r.Int(0, 500, 0)
			if a != eqFloor || b != eqFloor || c != 0 || d != sumGoal {
				t.Fatalf("family6_coupled got (%d,%d,%d,%d), want (%d,%d,0,%d)",
					a, b, c, d, eqFloor, eqFloor, sumGoal)
			}
		})
	}

	// Family 7 (4 synthesized programs): Recursive AST two-tier subtree lifting + leaf minimization.
	for range 4 {
		thresh := int64(25 + rng.IntN(100))
		// Build a 3-Add nested AST Add(Add(Leaf(5), Leaf(thresh+90)), Leaf(12)) -> lifts Leaf(thresh+90) and shrinks to Leaf(thresh)!
		recSeed := []ir.Event{
			ir.PushSpanEvent(ir.SpanRecursive, "oracleAST"),
			ir.ChoiceEvent(1),
			ir.PushSpanEvent(ir.SpanBranch, "1"),
			ir.PushSpanEvent(ir.SpanRecursive, "oracleAST"),
			ir.ChoiceEvent(1),
			ir.PushSpanEvent(ir.SpanBranch, "1"),
			ir.PushSpanEvent(ir.SpanRecursive, "oracleAST"),
			ir.ChoiceEvent(0),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.IntEvent(5),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanRecursive, "oracleAST"),
			ir.ChoiceEvent(0),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.IntEvent(thresh + 90),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanRecursive, "oracleAST"),
			ir.ChoiceEvent(0),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.IntEvent(12),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}
		verifyClosedLoopShrinkOracle(t, "family7_recursive_ast", recSeed, 800, func(r *recReplay) bool {
			ast := replayOracleAST(t, r, 1)
			return evalOracleAST(ast) >= thresh
		}, func(t *testing.T, r *recReplay) {
			ast := replayOracleAST(t, r, 1)
			if ast.isAdd || ast.val != thresh {
				t.Fatalf("family7_recursive_ast did not lift & minimize to Leaf(%d): isAdd=%v val=%d",
					thresh, ast.isAdd, ast.val)
			}
		})
	}

	// Family 8 (4 synthesized programs): SpanPermSlice partial-Lehmer subsequence minimization.
	for range 4 {
		n := 7 + rng.IntN(3)
		kReq := 2 + rng.IntN(2)
		minLast := kReq + 1 + rng.IntN(n-kReq-1)
		initSeq := make([]int, n)
		for i := range n {
			initSeq[i] = n - 1 - i
		}
		initPermEvs, _ := EncodePermSliceSpan("", PermSliceMeta(n, 1, n), initSeq, false)
		verifyClosedLoopShrinkOracle(t, "family8_permslice", initPermEvs, 600, func(r *recReplay) bool {
			seq := r.PermSlice(n, 1, n)
			seen := make([]bool, n)
			for _, idx := range seq {
				if idx < 0 || idx >= n || seen[idx] {
					t.Fatalf("illegal PermSlice indices: %v (n=%d)", seq, n)
				}
				seen[idx] = true
			}
			for _, idx := range seq {
				if idx >= minLast && len(seq) >= kReq {
					return true
				}
			}
			return false
		}, func(t *testing.T, r *recReplay) {
			got := r.PermSlice(n, 1, n)
			want := make([]int, kReq)
			for i := range kReq - 1 {
				want[i] = i
			}
			want[kReq-1] = minLast
			if !slices.Equal(got, want) {
				t.Fatalf("family8_permslice got %v, want %v", got, want)
			}
		})
	}
}

func TestShrinkSpanPermSlicePasses(t *testing.T) {
	// 1. Variable-length PermSlice starting at full k == n (where k == n and k == n-1 both have
	//    n-1 Lehmer digits) shrinking k = 6 -> 5 -> 2 via ddmin, unused pool binary search, and
	//    adjacent inversion swaps down to [3, 4].
	metaVar := PermSliceMeta(6, 1, 6)
	evVar, meVar := EncodePermSliceSpan("", metaVar, []int{5, 1, 4, 0, 3, 2}, true)
	resVar := checkedShrink(t, Tape{Events: evVar, Meta: meVar}, Config{Budget: 400}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		seq := r.PermSlice(6, 1, 6)
		hasHighA, hasHighB := false, false
		for _, v := range seq {
			if v >= 4 && !hasHighA {
				hasHighA = true
			} else if v >= 3 {
				hasHighB = true
			}
		}
		if hasHighA && hasHighB {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resVar.Best).PermSlice(6, 1, 6); !slices.Equal(got, []int{3, 4}) {
		t.Fatalf("variable SpanPermSlice k=n shrunk to %v, want [3 4]", got)
	}

	// 2. Variable-length PermSlice with minLen=0 collapses cleanly to empty [].
	metaMin0 := PermSliceMeta(5, 0, 4)
	evMin0, meMin0 := EncodePermSliceSpan("", metaMin0, []int{4, 2, 1}, true)
	resMin0 := checkedShrink(t, Tape{Events: evMin0, Meta: meMin0}, Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		_ = r.PermSlice(5, 0, 4)
		return EvalResult{Accepted: true, Recorded: r.out}
	})
	if got := newRecReplay(resMin0.Best).PermSlice(5, 0, 4); len(got) != 0 {
		t.Fatalf("minLen=0 SpanPermSlice shrunk to %v, want []", got)
	}

	// 3. Direct canonical prefix probe [0..k-1] from fixed-point-free derangement [5, 4, 3] over
	//    PermSliceMeta(6, 3, 3) collapses in 1 single trial under Budget=1 (unreachable by single-slot
	//    search or 1 swap), and an already-canonical [0, 1, 2] seed consumes 0 trials.
	metaCanon := PermSliceMeta(6, 3, 3)
	evCanon, meCanon := EncodePermSliceSpan("", metaCanon, []int{5, 4, 3}, true)
	resCanon := checkedShrink(t, Tape{Events: evCanon, Meta: meCanon}, Config{Budget: 1}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		_ = r.PermSlice(6, 3, 3)
		return EvalResult{Accepted: true, Recorded: r.out}
	})
	if got := newRecReplay(resCanon.Best).PermSlice(6, 3, 3); !slices.Equal(got, []int{0, 1, 2}) {
		t.Fatalf("canonical prefix probe [5,4,3] under Budget=1 shrunk to %v, want [0 1 2]", got)
	}
	evAlreadyCanon, meAlreadyCanon := EncodePermSliceSpan("", metaCanon, []int{0, 1, 2}, true)
	resAlreadyCanon := checkedShrink(t, Tape{Events: evAlreadyCanon, Meta: meAlreadyCanon}, Config{Budget: 10}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		_ = r.PermSlice(6, 3, 3)
		return EvalResult{Accepted: true, Recorded: r.out}
	})
	if resAlreadyCanon.Trials != 0 {
		t.Fatalf("already-canonical [0,1,2] evaluated %d trials, want 0", resAlreadyCanon.Trials)
	}

	// 4. Tight-budget O(log N) smaller unused pool-index binary search across blocked elements:
	//    (a) PermSlice(200, 1, 1) [199] -> [50] in Budget=15,
	//    (b) PermSlice(200, 2, 2) [50, 199] with seq[0]==50 && seq[1]>=51 -> [50, 51] (skipping 50),
	//    (c) PermSlice(200, 2, 2) [50, 199] with seq[0]==50 && seq[1]>=10 && seq[0]>seq[1] -> [50, 10]
	//        (jumping below required seq[0]=50).
	evBig1, meBig1 := EncodePermSliceSpan("", PermSliceMeta(200, 1, 1), []int{199}, true)
	resBig1 := checkedShrink(t, Tape{Events: evBig1, Meta: meBig1}, Config{Budget: 15}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		seq := r.PermSlice(200, 1, 1)
		if seq[0] >= 50 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resBig1.Best).PermSlice(200, 1, 1); !slices.Equal(got, []int{50}) {
		t.Fatalf("tight-budget PermSlice(200,1,1) shrunk to %v in %d trials, want [50]", got, resBig1.Trials)
	}

	evBlocked, meBlocked := EncodePermSliceSpan("", PermSliceMeta(200, 2, 2), []int{50, 199}, true)
	resBlocked := checkedShrink(t, Tape{Events: evBlocked, Meta: meBlocked}, Config{Budget: 35}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		seq := r.PermSlice(200, 2, 2)
		if seq[0] == 50 && seq[1] >= 51 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resBlocked.Best).PermSlice(200, 2, 2); !slices.Equal(got, []int{50, 51}) {
		t.Fatalf("blocked PermSlice [50,199] shrunk to %v, want [50 51]", got)
	}

	resJumpBelow := checkedShrink(t, Tape{Events: evBlocked, Meta: meBlocked}, Config{Budget: 35}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		seq := r.PermSlice(200, 2, 2)
		if seq[0] == 50 && seq[1] >= 10 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resJumpBelow.Best).PermSlice(200, 2, 2); !slices.Equal(got, []int{50, 10}) {
		t.Fatalf("jump-below PermSlice [50,199] shrunk to %v, want [50 10]", got)
	}

	// Direct lowest-unused slot shortcut under Budget=2 (when canonical [0..k-1] is rejected on
	// trial #1, rank-0 unselectedSlot jumps straight to the lowest unused pool element on trial #2
	// without intermediate binary-search steps), plus hi == 1 ([1, 5] -> [0, 5]) and hi == 2
	// ([2, 5] -> [1, 5]) single-unused-slot and single-midpoint boundaries:
	evRank0Fast, meRank0Fast := EncodePermSliceSpan("", PermSliceMeta(6, 2, 2), []int{4, 5}, true)
	resRank0Fast := checkedShrink(t, Tape{Events: evRank0Fast, Meta: meRank0Fast}, Config{Budget: 2}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		seq := r.PermSlice(6, 2, 2)
		if seq[len(seq)-1] == 5 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resRank0Fast.Best).PermSlice(6, 2, 2); !slices.Equal(got, []int{0, 5}) {
		t.Fatalf("Budget=2 rank-0 shortcut on [4,5] shrunk to %v, want [0 5]", got)
	}

	evDirect0, meDirect0 := EncodePermSliceSpan("", PermSliceMeta(12, 3, 3), []int{0, 5, 9}, true)
	resDirect0 := checkedShrink(t, Tape{Events: evDirect0, Meta: meDirect0}, Config{Budget: 2}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		seq := r.PermSlice(12, 3, 3)
		if seq[2] >= 9 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resDirect0.Best).PermSlice(12, 3, 3); !slices.Equal(got, []int{0, 1, 9}) {
		t.Fatalf("Budget=2 direct unused[0] PermSlice [0,5,9] shrunk to %v, want [0 1 9]", got)
	}

	evHi1, meHi1 := EncodePermSliceSpan("", PermSliceMeta(6, 2, 2), []int{1, 5}, true)
	resHi1 := checkedShrink(t, Tape{Events: evHi1, Meta: meHi1}, Config{Budget: 40}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		seq := r.PermSlice(6, 2, 2)
		if seq[len(seq)-1] == 5 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resHi1.Best).PermSlice(6, 2, 2); !slices.Equal(got, []int{0, 5}) {
		t.Fatalf("hi==1 single-unused-slot PermSlice [1,5] shrunk to %v, want [0 5]", got)
	}

	evHi2, meHi2 := EncodePermSliceSpan("", PermSliceMeta(6, 2, 2), []int{2, 5}, true)
	resHi2 := checkedShrink(t, Tape{Events: evHi2, Meta: meHi2}, Config{Budget: 3}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		seq := r.PermSlice(6, 2, 2)
		if seq[0] >= 1 && seq[len(seq)-1] == 5 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resHi2.Best).PermSlice(6, 2, 2); !slices.Equal(got, []int{1, 5}) {
		t.Fatalf("hi==2 single-midpoint PermSlice [2,5] under Budget=3 shrunk to %v, want [1 5]", got)
	}

	// Unsorted takenPoolBelow elements < seq[j] ([3, 1, 9] with pinned prefix [3, 1]) must be sorted
	// before unselectedSlot so j=2 can reach max(takenBelow)+1 == 4 ([3, 1, 4]).
	evUnsortedTaken, meUnsortedTaken := EncodePermSliceSpan("", PermSliceMeta(10, 3, 3), []int{3, 1, 9}, true)
	resUnsortedTaken := checkedShrink(t, Tape{Events: evUnsortedTaken, Meta: meUnsortedTaken}, Config{Budget: 40}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		seq := r.PermSlice(10, 3, 3)
		if seq[0] == 3 && seq[1] == 1 && seq[2] >= 4 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resUnsortedTaken.Best).PermSlice(10, 3, 3); !slices.Equal(got, []int{3, 1, 4}) {
		t.Fatalf("unsorted takenPoolBelow PermSlice [3,1,9] shrunk to %v, want [3 1 4]", got)
	}

	// 5. Monotonic adjacent inversion swaps:
	//    (a) [5, 4, 3, 2] where {2, 3, 4, 5} are required sorts to [2, 3, 4, 5],
	//    (b) non-contiguous [5, 3] (Lehmer [5, 3]) -> [3, 5] (Lehmer [3, 4], asymmetric delta (-2, +1)
	//        unreachable by any equal-group or +-d paired-delta pass) when exact set {3, 5} is required.
	evInv, meInv := EncodePermSliceSpan("", PermSliceMeta(6, 4, 4), []int{5, 4, 3, 2}, true)
	resInv := checkedShrink(t, Tape{Events: evInv, Meta: meInv}, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		seq := r.PermSlice(6, 4, 4)
		for _, v := range seq {
			if v < 2 {
				return EvalResult{}
			}
		}
		return EvalResult{Accepted: true, Recorded: r.out}
	})
	if got := newRecReplay(resInv.Best).PermSlice(6, 4, 4); !slices.Equal(got, []int{2, 3, 4, 5}) {
		t.Fatalf("inversion-swap PermSlice [5,4,3,2] shrunk to %v, want [2 3 4 5]", got)
	}

	evNonContig, meNonContig := EncodePermSliceSpan("", PermSliceMeta(6, 2, 2), []int{5, 3}, true)
	resNonContig := checkedShrink(t, Tape{Events: evNonContig, Meta: meNonContig}, Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		seq := r.PermSlice(6, 2, 2)
		if (seq[0] == 5 && seq[1] == 3) || (seq[0] == 3 && seq[1] == 5) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resNonContig.Best).PermSlice(6, 2, 2); !slices.Equal(got, []int{3, 5}) {
		t.Fatalf("non-contiguous inversion-swap PermSlice [5,3] shrunk to %v, want [3 5]", got)
	}

	// 6. Fixed-length (min == max) SpanPermSlice exclusion from shrinkCoupledInts and shrinkPairedDelta:
	//    Verify isStructuralLenEvent is false on d_0 when min == max (and true on the length header
	//    when min < max), while metadata-owned SpanPermSlice subtrees are skipped via ownedSelectionEndAt
	//    in coupled passes so two equal fixed-length PermSlice draws never propose coupled raw Lehmer
	//    digit mutations outside shrinkPermSlices.
	evFixed, meFixed := EncodePermSliceSpan("", PermSliceMeta(10, 2, 2), []int{8, 9}, true)
	if isStructuralLenEvent(Tape{Events: evFixed, Meta: meFixed}, 1) {
		t.Fatalf("isStructuralLenEvent returned true on fixed-length SpanPermSlice Lehmer digit d_0")
	}
	if isStructuralLenEvent(Tape{Events: evFixed, Meta: meFixed}, -1) {
		t.Fatalf("isStructuralLenEvent returned true on negative index -1")
	}
	if isStructuralLenEvent(Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanCollection, ""), ir.BoolEvent(true), ir.PopSpanEvent()}}, 1) {
		t.Fatalf("isStructuralLenEvent returned true on non-EvInt following PushSpan")
	}
	if !isStructuralLenEvent(Tape{Events: evVar, Meta: meVar}, 1) {
		t.Fatalf("isStructuralLenEvent returned false on variable-length SpanPermSlice length header")
	}
	var coupledEvs []ir.Event
	var coupledMetas []EventMeta
	coupledEvs = append(coupledEvs, evFixed...)
	coupledEvs = append(coupledEvs, evFixed...)
	coupledMetas = append(coupledMetas, meFixed...)
	coupledMetas = append(coupledMetas, meFixed...)
	resCoupledPS := checkedShrink(t, Tape{Events: coupledEvs, Meta: coupledMetas}, Config{Budget: 300}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		p1 := r.PermSlice(10, 2, 2)
		p2 := r.PermSlice(10, 2, 2)
		if !slices.Equal(p1, []int{8, 9}) && !slices.Equal(p2, []int{8, 9}) {
			t.Fatalf("coupled pass mutated both SpanPermSlice subtrees simultaneously: p1=%v p2=%v", p1, p2)
		}
		if slices.Equal(p1, p2) && p1[0] >= 4 && p1[1] >= 6 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	rc := newRecReplay(resCoupledPS.Best)
	gotP1 := rc.PermSlice(10, 2, 2)
	gotP2 := rc.PermSlice(10, 2, 2)
	if !slices.Equal(gotP1, []int{8, 9}) || !slices.Equal(gotP2, []int{8, 9}) {
		t.Fatalf("excluded fixed-length PermSlice pair unexpectedly coupled to (%v, %v), want ([8 9], [8 9])", gotP1, gotP2)
	}

	// Coupled Int(2) + variable-length PermSlice(6, 1, 4) with length 2 MUST NOT desynchronize
	// the PermSlice length header from its 2 Lehmer digits during Pass 3 or Pass 6.
	evVar2, meVar2 := EncodePermSliceSpan("", PermSliceMeta(6, 1, 4), []int{4, 5}, true)
	guardEvs := append([]ir.Event{ir.IntEvent(2)}, evVar2...)
	guardMetas := append([]EventMeta{IntMeta(0, 6, 0)}, meVar2...)
	resGuard := checkedShrink(t, Tape{Events: guardEvs, Meta: guardMetas}, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Int(0, 6, 0)
		ps := r.PermSlice(6, 1, 4)
		if x == int64(len(ps)) && len(ps) == 2 && ps[0] >= 1 && ps[1] >= 2 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	rg := newRecReplay(resGuard.Best)
	if gx, gps := rg.Int(0, 6, 0), rg.PermSlice(6, 1, 4); gx != 2 || !slices.Equal(gps, []int{1, 2}) {
		t.Fatalf("coupled Int + variable PermSlice shrunk to (%d, %v), want (2, [1 2])", gx, gps)
	}

	// 7. Open aborted SpanPermSlice prefix trace (truncated after 1 of 3 Lehmer digits) decodes
	//    cleanly and shrinks to a minimal closed SpanPermSlice.
	openPSEvs := []ir.Event{
		ir.PushSpanEvent(ir.SpanPermSlice, ""),
		ir.IntEvent(3),
		ir.IntEvent(4),
	}
	openPSMeta := []EventMeta{
		PermSliceMeta(5, 1, 4),
		IntMeta(1, 4, 1),
		IntMeta(0, 4, 0),
	}
	resOpenPS := checkedShrink(t, Tape{Events: openPSEvs, Meta: openPSMeta}, Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		ps := r.PermSlice(5, 1, 4)
		if len(ps) >= 1 && ps[0] >= 2 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resOpenPS.Best).PermSlice(5, 1, 4); !slices.Equal(got, []int{2}) {
		t.Fatalf("open aborted SpanPermSlice shrunk to %v, want [2]", got)
	}

	// 8. Tight-budget multi-step open-prefix PermSliceMeta(8, 1, 7) Stage 2 binary search:
	//    sp.Open == true, k = 7, 6 recorded Lehmer digits [7, 6, 5, 4, 3, 2] (decoding to [7, 6, 5, 4, 3, 2, 0])
	//    transitions sp.Open -> false on first exact splice acceptance (len 4) so Stage 2 reaches
	//    length 3 [7, 6, 5] in one pass under Budget=5 without aborting on seq == nil.
	openPS817 := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanPermSlice, ""),
			ir.IntEvent(7),
			ir.IntEvent(7),
			ir.IntEvent(6),
			ir.IntEvent(5),
			ir.IntEvent(4),
			ir.IntEvent(3),
			ir.IntEvent(2),
		},
		Meta: []EventMeta{
			PermSliceMeta(8, 1, 7),
			IntMeta(1, 7, 1),
			IntMeta(0, 7, 0),
			IntMeta(0, 6, 0),
			IntMeta(0, 5, 0),
			IntMeta(0, 4, 0),
			IntMeta(0, 3, 0),
			IntMeta(0, 2, 0),
		},
	}
	resOpenPSBS := checkedShrink(t, openPS817, Config{Budget: 5}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		ps := r.PermSlice(8, 1, 7)
		if len(ps) >= 3 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := newRecReplay(resOpenPSBS.Best).PermSlice(8, 1, 7); !slices.Equal(got, []int{7, 6, 5}) {
		t.Fatalf("tight-budget open SpanPermSlice Stage 2 binary search shrunk to %v (trials=%d), want [7 6 5]",
			got, resOpenPSBS.Trials)
	}

	// 9. Same-pass Move 2, Move 3, and Move 4 element minimization after open-prefix length reduction
	//    on non-zero sp.Start: open PermSliceMeta(8, 3, 7) prefix (k = 7, 6 digits [4, 3, 2, 1, 1, 1]
	//    decoding to [4, 3, 2, 1, 5, 6, 0]) shrinks length 7 -> 3 ([4, 3, 2]), probes canonical [0, 1, 2],
	//    binary-searches unused pool [4, 3, 2] -> [1, 3, 2], and swaps inversion [1, 3, 2] -> [1, 2, 3]
	//    in a single visit under Budget=7 before primitive shrinking touches the leading Int(10).
	openPSMoves := Tape{
		Events: []ir.Event{
			ir.IntEvent(10),
			ir.PushSpanEvent(ir.SpanPermSlice, ""),
			ir.IntEvent(7),
			ir.IntEvent(4),
			ir.IntEvent(3),
			ir.IntEvent(2),
			ir.IntEvent(1),
			ir.IntEvent(1),
			ir.IntEvent(1),
		},
		Meta: []EventMeta{
			IntMeta(0, 10, 0),
			PermSliceMeta(8, 3, 7),
			IntMeta(3, 7, 3),
			IntMeta(0, 7, 0),
			IntMeta(0, 6, 0),
			IntMeta(0, 5, 0),
			IntMeta(0, 4, 0),
			IntMeta(0, 3, 0),
			IntMeta(0, 2, 0),
		},
	}
	resOpenPSMoves := checkedShrink(t, openPSMoves, Config{Budget: 7}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Int(0, 10, 0)
		ps := r.PermSlice(8, 3, 7)
		if x >= 3 && len(ps) >= 3 && !slices.Contains(ps[:3], 0) && slices.Contains(ps, 2) && slices.Contains(ps, 3) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	rPSMoves := newRecReplay(resOpenPSMoves.Best)
	if gx, gps := rPSMoves.Int(0, 10, 0), rPSMoves.PermSlice(8, 3, 7); gx != 10 || !slices.Equal(gps, []int{1, 3, 2}) {
		t.Fatalf("open SpanPermSlice coarse+fine under Budget=7 shrunk to (x=%d, ps=%v), want (10, [1 3 2])",
			gx, gps)
	}
	resOpenPSFull := checkedShrink(t, openPSMoves, Config{Budget: 20}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Int(0, 10, 0)
		ps := r.PermSlice(8, 3, 7)
		if x >= 3 && len(ps) >= 3 && !slices.Contains(ps[:3], 0) && slices.Contains(ps, 2) && slices.Contains(ps, 3) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	rPSFull := newRecReplay(resOpenPSFull.Best)
	if gx, gps := rPSFull.Int(0, 10, 0), rPSFull.PermSlice(8, 3, 7); gx != 3 || !slices.Equal(gps, []int{1, 2, 3}) {
		t.Fatalf("open SpanPermSlice full two-tier convergence shrunk to (x=%d, ps=%v), want (3, [1 2 3])",
			gx, gps)
	}
}

func TestShrinkOnAcceptFiresStrictlyOnCommittedTransitions(t *testing.T) {
	seed := Tape{
		Events: []ir.Event{ir.IntEvent(1), ir.IntEvent(20)},
		Meta:   []EventMeta{IntMeta(0, 1, 0), IntMeta(0, 20, 0)},
	}
	var committed [][2]int64
	res := checkedShrink(t, seed, Config{
		Budget:              40,
		InitialDiscarded:    true,
		InitialDiscardTaint: "siteA\x00same",
		OnAccept: func(best Tape) {
			committed = append(committed, [2]int64{best.Events[0].IntVal, best.Events[1].IntVal})
			// Mutating callback clone must not corrupt shrinker incumbent!
			best.Events[1].IntVal = 999
		},
	}, func(cand Tape) EvalResult {
		gate, x := cand.Events[0].IntVal, cand.Events[1].IntVal
		if gate == 1 && x >= 12 {
			return EvalResult{Accepted: true, Recorded: cand, Discarded: true, DiscardTaint: "siteA\x00same"}
		}
		if gate == 0 && x >= 5 {
			// Clean non-discarded failure permanently tightens incumbent!
			return EvalResult{Accepted: true, Recorded: cand, Discarded: false}
		}
		if gate == 0 && x >= 2 {
			// Reproduces failure, but tainted with siteA after permanent tightening -> MUST NOT fire OnAccept!
			return EvalResult{Accepted: true, Recorded: cand, Discarded: true, DiscardTaint: "siteA\x00same"}
		}
		return EvalResult{}
	})
	if res.Best.Events[0].IntVal != 0 || res.Best.Events[1].IntVal != 5 {
		t.Fatalf("final Best = (%d, %d), want (0, 5)", res.Best.Events[0].IntVal, res.Best.Events[1].IntVal)
	}
	if len(committed) == 0 || committed[len(committed)-1] != [2]int64{0, 5} {
		t.Fatalf("OnAccept committed sequence = %v, want non-empty ending in [0 5]", committed)
	}
	for _, step := range committed {
		if step[0] == 0 && step[1] < 5 {
			t.Fatalf("OnAccept fired on discard-taint-rejected candidate %v", step)
		}
	}
}

func TestShrinkTwoTierCoarseFirstModelsAndFullSortProbes(t *testing.T) {
	// 1. Heavy-integration multi-draw witness: early multi-field struct SpanDraw (Int, Uint,
	//    Float64, Bytes, Runes) + 12-element SpanCollection of 3-field SpanElements + Sample(500) +
	//    trailing OneOf/Bool where only one collection element (a >= 10) and trailing Choice == 0
	//    are required. Coarse-first loop MUST converge to the exact minimal witness in <= 35 trials!
	loF, hiF, _ := ir.Float64RangeBounds(-1000, 1000, 0)
	azAlpha := ir.CustomRuneAlphabet("abcdefghijklmnopqrstuvwxyz")
	byAlpha := ir.ByteRangeAlphabet('a', 'z')
	sample500 := make([]uint32, 500)
	for i := range sample500 {
		sample500[i] = 1
	}

	drawHeavy := func(r *recReplay) (hdrSum int64, items [][3]int64, pick int, flag bool, arm int) {
		r.push(ir.SpanDraw, "header", EventMeta{})
		i1 := r.Int(0, 10000, 0)
		u1 := r.Uint(0, 10000, 0)
		f1 := r.Float64(0, loF, hiF)
		b1 := r.Bytes(0, 24, &byAlpha)
		s1 := r.Runes(0, 24, &azAlpha)
		r.pop()
		hdrSum = i1 + int64(u1) + int64(f1) + int64(len(b1)) + int64(len(s1))

		r.push(ir.SpanDraw, "items", EventMeta{})
		r.push(ir.SpanCollection, "", EventMeta{})
		n := int(r.Int(1, 16, 1))
		items = make([][3]int64, n)
		for idx := range n {
			r.push(ir.SpanElement, "", EventMeta{})
			items[idx] = [3]int64{
				r.Int(0, 500, 0),
				r.Int(0, 500, 0),
				r.Int(0, 500, 0),
			}
			r.pop()
		}
		r.pop()
		r.pop()

		r.push(ir.SpanDraw, "pick", EventMeta{})
		pick = r.LeafChoice(sample500)
		r.pop()

		r.push(ir.SpanDraw, "tail", EventMeta{})
		flag = r.Bool()
		arm = r.Choice([]uint32{1, 1, 1})
		r.push(ir.SpanBranch, strconv.Itoa(arm), EventMeta{})
		if arm > 0 {
			_ = r.Runes(0, 20, &azAlpha)
			_ = r.Float64(0, loF, hiF)
		}
		r.pop()
		r.pop()
		return hdrSum, items, pick, flag, arm
	}

	var heavySeed []ir.Event
	heavySeed = append(heavySeed,
		ir.PushSpanEvent(ir.SpanDraw, "header"),
		ir.IntEvent(8421),
		ir.UintEvent(9137),
		ir.Float64Event(731.875),
		ir.BytesEvent([]byte("zyxwvutsrqponmlkjihg")),
		ir.RunesEvent("wvutsrqponmlkjihgfed"),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanDraw, "items"),
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.IntEvent(12),
	)
	for idx := range 12 {
		v := int64(50 + idx*10)
		heavySeed = append(heavySeed,
			ir.PushSpanEvent(ir.SpanElement, ""),
			ir.IntEvent(v),
			ir.IntEvent(v+3),
			ir.IntEvent(v+7),
			ir.PopSpanEvent(),
		)
	}
	heavySeed = append(heavySeed,
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanDraw, "pick"),
		ir.ChoiceEvent(473),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanDraw, "tail"),
		ir.BoolEvent(true),
		ir.ChoiceEvent(2),
		ir.PushSpanEvent(ir.SpanBranch, "2"),
		ir.RunesEvent("zzzzzzzzzzzzzzzz"),
		ir.Float64Event(-419.375),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	)
	heavyInit := recordTape(func(r *recReplay) {
		_, _, _, _, _ = drawHeavy(r)
	}, heavySeed...)

	resHeavy := checkedShrink(t, heavyInit, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		_, items, _, _, _ := drawHeavy(r)
		for _, it := range items {
			if it[0] >= 10 {
				return EvalResult{Accepted: true, Recorded: r.out}
			}
		}
		return EvalResult{}
	})
	rh := newRecReplay(resHeavy.Best)
	gotHdr, gotItems, gotPick, gotFlag, gotArm := drawHeavy(rh)
	if gotHdr != 0 || len(gotItems) != 1 || gotItems[0] != [3]int64{10, 0, 0} || gotPick != 0 || gotFlag || gotArm != 0 {
		t.Fatalf("heavy multi-draw witness minimized to (hdr=%d, items=%v, pick=%d, flag=%v, arm=%d), want (0, [[10 0 0]], 0, false, 0)",
			gotHdr, gotItems, gotPick, gotFlag, gotArm)
	}
	if resHeavy.Trials > 35 {
		t.Fatalf("heavy multi-draw witness took %d trials, want <= 35 under coarse-first two-tier schedule", resHeavy.Trials)
	}

	// 2. Sample(500) O(log K) shrinking (both LeafChoiceMeta and bare zero-meta EvChoice(500)):
	//    converges 487 -> 137 in <= 25 trials instead of > 350 linear probes!
	sampleInit := recordTape(func(r *recReplay) {
		_ = r.LeafChoice(sample500)
	}, ir.ChoiceEvent(487))
	resSample500 := checkedShrink(t, sampleInit, Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		idx := r.LeafChoice(sample500)
		if idx >= 137 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resSample500.Best.Events[0].UintVal != 137 || resSample500.Trials > 25 {
		t.Fatalf("Sample(500) shrunk to %d in %d trials, want 137 in <= 25 trials",
			resSample500.Best.Events[0].UintVal, resSample500.Trials)
	}

	bareChoice500 := bareAlignedTape(ir.ChoiceEvent(487))
	resBare500 := checkedShrink(t, bareChoice500, Config{Budget: 100}, func(cand Tape) EvalResult {
		if cand.Events[0].UintVal >= 137 {
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	if resBare500.Best.Events[0].UintVal != 137 || resBare500.Trials > 25 {
		t.Fatalf("bare Choice(500) shrunk to %d in %d trials, want 137 in <= 25 trials",
			resBare500.Best.Events[0].UintVal, resBare500.Trials)
	}

	// Branch-paired 500-arm Choice + SpanBranch (with an inner draw inside each arm) must keep
	// shrinkChoiceAt binary search in-loop across normal SpanBranch tag re-recording, converging
	// 499 -> 254 in <= 25 total trials and without repeating trailing scalar bisections.
	drawBranch500 := func(r *recReplay) (arm int, inner int64) {
		arm = r.Choice(sample500)
		r.push(ir.SpanBranch, strconv.Itoa(arm), EventMeta{})
		inner = r.Int(0, 100, 0)
		r.pop()
		return arm, inner
	}
	branch500Init := recordTape(func(r *recReplay) {
		_, _ = drawBranch500(r)
	},
		ir.ChoiceEvent(499),
		ir.PushSpanEvent(ir.SpanBranch, "499"),
		ir.IntEvent(85),
		ir.PopSpanEvent(),
	)
	resBranch500 := checkedShrink(t, branch500Init, Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		arm, _ := drawBranch500(r)
		if arm >= 254 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resBranch500.Best.Events[0].UintVal != 254 ||
		resBranch500.Best.Events[1].Tag != "254" ||
		resBranch500.Best.Events[2].IntVal != 0 ||
		resBranch500.Trials > 25 {
		t.Fatalf("branch-paired Choice(500) shrunk to %+v in %d trials, want arm=254 tag=\"254\" inner=0 in <= 25 trials",
			resBranch500.Best.Events, resBranch500.Trials)
	}

	branch500TailInit := recordTape(func(r *recReplay) {
		_, _ = drawBranch500(r)
		_ = r.Int(0, 1000, 0)
	},
		ir.ChoiceEvent(499),
		ir.PushSpanEvent(ir.SpanBranch, "499"),
		ir.IntEvent(85),
		ir.PopSpanEvent(),
		ir.IntEvent(900),
	)
	resBranch500Tail := checkedShrink(t, branch500TailInit, Config{Budget: 25}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		arm, _ := drawBranch500(r)
		tail := r.Int(0, 1000, 0)
		if arm >= 254 && tail >= 500 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resBranch500Tail.Best.Events[0].UintVal != 254 ||
		resBranch500Tail.Best.Events[1].Tag != "254" ||
		resBranch500Tail.Best.Events[2].IntVal != 0 ||
		resBranch500Tail.Best.Events[4].IntVal != 500 {
		t.Fatalf("branch-paired Choice(500) + trailing draw under Budget=25 shrunk to %+v (trials=%d), want arm=254 inner=0 tail=500",
			resBranch500Tail.Best.Events, resBranch500Tail.Trials)
	}

	// 3. Non-integer Float64 and Float32 point-hole predicates (x >= 1.5 && x != math.Trunc(x)):
	//    integer probes (Trunc/Round/Ceil/Floor and exact-int bisection) are all rejected at
	//    integer points 2.0, 3.0, ..., so Step-3 full [tgtR, curR] rank bisection MUST cross below
	//    2.0 and converge cleanly to exact 1.5!
	f64HoleInit := recordTape(func(r *recReplay) {
		_ = r.Float64(0, loF, hiF)
	}, ir.Float64Event(187.625))
	resF64Hole := checkedShrink(t, f64HoleInit, Config{Budget: 250}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(0, loF, hiF)
		if x >= 1.5 && x != math.Trunc(x) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float64frombits(resF64Hole.Best.Events[0].UintVal); got != 1.5 {
		t.Fatalf("Float64 non-integer point-hole predicate shrunk to %.17g, want exact 1.5", got)
	}

	loF32, hiF32, _ := ir.Float32RangeBounds(-1000, 1000, 0)
	f32HoleInit := recordTape(func(r *recReplay) {
		_ = r.Float32(0, loF32, hiF32)
	}, ir.Float32Event(187.625))
	resF32Hole := checkedShrink(t, f32HoleInit, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float32(0, loF32, hiF32)
		if x >= 1.5 && float64(x) != math.Trunc(float64(x)) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float32frombits(uint32(resF32Hole.Best.Events[0].UintVal)); got != 1.5 {
		t.Fatalf("Float32 non-integer point-hole predicate shrunk to %v, want exact 1.5", got)
	}

	// 4. Open SpanCollection 1-probe stale-length clamping:
	//    (a) 4 required recorded SpanActions with stale header n=25 clamps 25 -> 4 in 1 probe.
	//    (b) 0 recorded SpanActions with stale header n=25 and minLen=1 clamps 25 -> 1 in 1 probe.
	//    (c) 4 required setup SpanActions where failure occurs in step #4 Pre before pushing
	//        SpanAction #4 probes clampLen=4 (rejected) then stepPastLen=5 (accepted) in 2 probes!
	open4Req := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(25),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(1), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(2), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(3), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(4),
		},
		Meta: []EventMeta{
			{}, IntMeta(1, 30, 1),
			{}, IntMeta(1, 1, 1), {},
			{}, IntMeta(2, 2, 2), {},
			{}, IntMeta(3, 3, 3), {},
			{}, IntMeta(4, 4, 4),
		},
	}
	resOpen4Clamp := checkedShrink(t, open4Req, Config{Budget: 40}, func(cand Tape) EvalResult {
		// All 4 recorded SpanActions are required and n must be >= 4 (must clamp 25->4 in 1 probe without bisecting 13!).
		nodes, _ := ir.BuildSpanTree(cand.Events)
		elems := extractCollectionElems(nodes, nodes[1])
		if len(elems) == 4 && cand.Events[1].IntVal == 13 {
			t.Fatalf("open 4-action stale length fell back to scalar bisection (13) instead of 1-probe clamp to 4")
		}
		if len(elems) == 4 && cand.Events[1].IntVal >= 4 {
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	if resOpen4Clamp.Best.Events[1].IntVal != 4 {
		t.Fatalf("open 4-action stale length = %d, want 4", resOpen4Clamp.Best.Events[1].IntVal)
	}

	open0Req := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(25),
		},
		Meta: []EventMeta{{}, IntMeta(1, 30, 1)},
	}
	resOpen0Clamp := checkedShrink(t, open0Req, Config{Budget: 1}, func(cand Tape) EvalResult {
		if cand.Events[1].IntVal >= 1 {
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	if resOpen0Clamp.Best.Events[1].IntVal != 1 || resOpen0Clamp.Trials != 1 {
		t.Fatalf("open 0-action 1-probe clamp = (len=%d, trials=%d), want (1, 1)",
			resOpen0Clamp.Best.Events[1].IntVal, resOpen0Clamp.Trials)
	}

	resOpen4StepPast := checkedShrink(t, open4Req, Config{Budget: 40}, func(cand Tape) EvalResult {
		nodes, _ := ir.BuildSpanTree(cand.Events)
		elems := extractCollectionElems(nodes, nodes[1])
		if len(elems) == 4 && cand.Events[1].IntVal == 13 {
			t.Fatalf("open 4-action step-past stale length fell back to scalar bisection (13) instead of 2-probe clamp to 5")
		}
		if len(elems) == 4 && cand.Events[1].IntVal >= 5 {
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	if resOpen4StepPast.Best.Events[1].IntVal != 5 {
		t.Fatalf("open 4-action step-past stale length = %d, want 5", resOpen4StepPast.Best.Events[1].IntVal)
	}

	// 5. 1-trial strict-weak-order full-sort probes across SpanCollection (including DepSlice
	//    heterogeneous ShrinkTo targets, trailing Open element preservation, and inter-element
	//    gap preservation), SpanPermSlice, EvBytes, and EvRunes!
	// (a) 12-element unique collection with 0-choice tagged child spans ["l", "k", ..., "a"] sorts
	//     to ["a", "b", ..., "l"] in exact 1 trial (vs 66 adjacent bubble-swap trials)!
	var revColEvs []ir.Event
	var revColMeta []EventMeta
	revColEvs = append(revColEvs, ir.PushSpanEvent(ir.SpanCollection, ""))
	revColMeta = append(revColMeta, CollectionMeta(true))
	for ch := byte('l'); ch >= 'a'; ch-- {
		revColEvs = append(revColEvs,
			ir.PushSpanEvent(ir.SpanElement, ""),
			ir.PushSpanEvent(ir.SpanDraw, string(ch)),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		)
		revColMeta = append(revColMeta, EventMeta{}, EventMeta{}, EventMeta{}, EventMeta{})
	}
	revColEvs = append(revColEvs, ir.PopSpanEvent())
	revColMeta = append(revColMeta, EventMeta{})

	hasAllAToL := func(t Tape) ([]string, bool) {
		nodes, _ := ir.BuildSpanTree(t.Events)
		elems := extractCollectionElems(nodes, nodes[1])
		if len(elems) != 12 {
			return nil, false
		}
		var seen [12]bool
		out := make([]string, 12)
		for i, el := range elems {
			tag := t.Events[el.Start+1].Tag
			if len(tag) != 1 || tag[0] < 'a' || tag[0] > 'l' || seen[tag[0]-'a'] {
				return nil, false
			}
			seen[tag[0]-'a'] = true
			out[i] = tag
		}
		return out, true
	}
	resColFullSort := checkedShrink(t, Tape{Events: revColEvs, Meta: revColMeta}, Config{Budget: 20}, func(cand Tape) EvalResult {
		if _, ok := hasAllAToL(cand); ok {
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	sortedTags, okSorted := hasAllAToL(resColFullSort.Best)
	if !okSorted || !slices.IsSorted(sortedTags) || resColFullSort.Trials != 1 {
		t.Fatalf("12-elem unique SpanCollection full-sort = (ok=%v, sorted=%v, trials=%d), want sorted in exact 1 trial",
			okSorted, sortedTags, resColFullSort.Trials)
	}

	// (b) Causal DepSlice with heterogeneous per-slot ShrinkTo targets (slot 0 -> 0, slot 1 -> 10,
	//     slot 2 -> 20) plus a trailing Open element: full-sort probe never violates strict weak
	//     order in SortStableFunc, sorts [10, 0, 5] -> [0, 5, 10] in 1 probe before adjacent
	//     slot-target swap refines slot 1 toward target 10 at [0, 10, 5], and leaves the trailing
	//     Open element untouched.
	replayDepHet := func(cand Tape) (vals [3]int64, out Tape, ok bool) {
		if len(cand.Events) < 13 || cand.Events[4].Kind != ir.EvBool || cand.Events[12].IntVal != 99 {
			return [3]int64{}, Tape{}, false
		}
		v0, v1, v2 := cand.Events[2].IntVal, cand.Events[6].IntVal, cand.Events[9].IntVal
		rec := cand.Clone()
		// Real DepSlice re-records each slot's position-dependent ShrinkTo metadata on replay:
		rec.Meta[2] = IntMeta(0, 20, 0)
		rec.Meta[6] = IntMeta(0, 20, 10)
		rec.Meta[9] = IntMeta(0, 20, 20)
		return [3]int64{v0, v1, v2}, rec, true
	}
	depHetTape := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(10), ir.PopSpanEvent(),
			ir.BoolEvent(false),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(0), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(5), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(99),
		},
		Meta: []EventMeta{
			CollectionMeta(false),
			{}, IntMeta(0, 20, 0), {},
			{},
			{}, IntMeta(0, 20, 10), {},
			{}, IntMeta(0, 20, 20), {},
			{}, IntMeta(99, 99, 99),
		},
	}
	resDepHet := checkedShrink(t, depHetTape, Config{Budget: 40}, func(cand Tape) EvalResult {
		vals, rec, ok := replayDepHet(cand)
		if !ok {
			return EvalResult{}
		}
		sorted := vals
		slices.Sort(sorted[:])
		if sorted == [3]int64{0, 5, 10} {
			return EvalResult{Accepted: true, Recorded: rec}
		}
		return EvalResult{}
	})
	if resDepHet.Best.Events[2].IntVal != 0 || resDepHet.Best.Events[6].IntVal != 10 || resDepHet.Best.Events[9].IntVal != 5 ||
		resDepHet.Best.Events[4].Kind != ir.EvBool || resDepHet.Best.Events[12].IntVal != 99 {
		t.Fatalf("DepSlice heterogeneous full-sort failed: got %+v", resDepHet.Best.Events)
	}

	// (c) SpanPermSlice 1-trial full-sort probe on 10 reversed elements [18, 16, ..., 2]:
	//     pool-index search rejects odd/0 values, then shrinkPermSlicesOrder sorts to [2, 4, ..., 18]
	//     in 1 trial instead of 45 adjacent bubble swaps!
	ps10Meta := PermSliceMeta(20, 10, 10)
	ps10Ev, ps10Me := EncodePermSliceSpan("", ps10Meta, []int{18, 16, 14, 12, 10, 8, 6, 4, 2, 0}, true)
	resPS10Sort := checkedShrink(t, Tape{Events: ps10Ev, Meta: ps10Me}, Config{Budget: 40}, func(cand Tape) EvalResult {
		nodes, _ := ir.BuildSpanTree(cand.Events)
		seq, ok := DecodePermSliceIndices(cand.Events, nodes[1], ps10Meta)
		if !ok || len(seq) != 10 {
			return EvalResult{}
		}
		for _, v := range seq {
			if v%2 != 0 {
				return EvalResult{}
			}
		}
		return EvalResult{Accepted: true}
	})
	ps10Nodes, _ := ir.BuildSpanTree(resPS10Sort.Best.Events)
	gotPS10, _ := DecodePermSliceIndices(resPS10Sort.Best.Events, ps10Nodes[1], ps10Meta)
	if !slices.Equal(gotPS10, []int{0, 2, 4, 6, 8, 10, 12, 14, 16, 18}) {
		t.Fatalf("10-elem SpanPermSlice full-sort = %v, want [0 2 4 6 8 10 12 14 16 18] (trials=%d)",
			gotPS10, resPS10Sort.Trials)
	}

	// (d) EvBytes & EvRunes 1-trial full-sort probes on 12-char reversed anagrams "lkjihgfedcba":
	//     when all 12 distinct letters a..l are required, Tier 3 sorts to "abcdefghijkl" in 1 sort
	//     probe instead of 66 adjacent character swaps!
	ab12 := ir.ByteRangeAlphabet('a', 'l')
	ar12 := ir.CustomRuneAlphabet("abcdefghijkl")
	isPermAL := func(s string) bool {
		if len(s) != 12 {
			return false
		}
		var mask uint32
		for i := range 12 {
			ch := s[i]
			if ch < 'a' || ch > 'l' {
				return false
			}
			mask |= 1 << (ch - 'a')
		}
		return mask == (1<<12)-1
	}
	resBytesSort := checkedShrink(t, Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("lkjihgfedcba"))},
		Meta:   []EventMeta{BytesMeta(12, 12, &ab12)},
	}, Config{Budget: 80}, func(cand Tape) EvalResult {
		if isPermAL(string(cand.Events[0].BytesVal)) {
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	if string(resBytesSort.Best.Events[0].BytesVal) != "abcdefghijkl" {
		t.Fatalf("EvBytes 1-trial full-sort = %q (trials=%d), want \"abcdefghijkl\"",
			resBytesSort.Best.Events[0].BytesVal, resBytesSort.Trials)
	}

	resRunesSort := checkedShrink(t, Tape{
		Events: []ir.Event{ir.RunesEvent("lkjihgfedcba")},
		Meta:   []EventMeta{RunesMeta(12, 12, &ar12)},
	}, Config{Budget: 80}, func(cand Tape) EvalResult {
		if isPermAL(cand.Events[0].StrVal) {
			return EvalResult{Accepted: true}
		}
		return EvalResult{}
	})
	if resRunesSort.Best.Events[0].StrVal != "abcdefghijkl" {
		t.Fatalf("EvRunes 1-trial full-sort = %q (trials=%d), want \"abcdefghijkl\"",
			resRunesSort.Best.Events[0].StrVal, resRunesSort.Trials)
	}
}
