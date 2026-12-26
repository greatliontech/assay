package shrink

import (
	"math"
	"slices"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

type recReplay struct {
	cur  *ReplayCursor
	out  Tape
	pSeq uint32
}

func newRecReplay(cand Tape) *recReplay {
	return &recReplay{cur: NewReplayCursor(cand.Events)}
}

func (r *recReplay) emit(ev ir.Event, meta EventMeta) {
	r.out.Events = append(r.out.Events, ev)
	r.out.Meta = append(r.out.Meta, meta)
}

func (r *recReplay) push(kind ir.SpanKind, tag string, meta EventMeta) {
	r.cur.EnterSpan(kind, tag)
	r.emit(ir.PushSpanEvent(kind, tag), meta)
}

func (r *recReplay) pop() {
	r.cur.PopSpan()
	r.emit(ir.PopSpanEvent(), EventMeta{})
}

func (r *recReplay) Bool() bool {
	v := r.cur.Bool()
	r.emit(ir.BoolEvent(v), EventMeta{})
	return v
}

func (r *recReplay) Int(minV, maxV, target int64) int64 {
	v := r.cur.Int(minV, maxV, target)
	r.emit(ir.IntEvent(v), IntMeta(minV, maxV, target))
	return v
}

func (r *recReplay) Uint(minV, maxV, target uint64) uint64 {
	v := r.cur.Uint(minV, maxV, target)
	r.emit(ir.UintEvent(v), UintMeta(minV, maxV, target))
	return v
}

func (r *recReplay) Float32(flags ir.FloatFlags, minR, maxR uint64) float32 {
	rk := r.cur.FloatRank(32, flags, minR, maxR)
	f, _ := ir.RankToFloat32(rk, flags)
	r.emit(ir.Float32Event(f), FloatMeta(flags, minR, maxR))
	return f
}

func (r *recReplay) Float64(flags ir.FloatFlags, minR, maxR uint64) float64 {
	rk := r.cur.FloatRank(64, flags, minR, maxR)
	f, _ := ir.RankToFloat64(rk, flags)
	r.emit(ir.Float64Event(f), FloatMeta(flags, minR, maxR))
	return f
}

func (r *recReplay) Choice(weights []uint32) int {
	idx, _ := r.cur.Choice(weights)
	r.emit(ir.ChoiceEvent(idx), ChoiceMeta(weights))
	return int(idx)
}

func (r *recReplay) Bytes(minL, maxL int, alpha *ir.ByteAlphabet) []byte {
	var a ir.ByteAlphabet
	if alpha != nil {
		a = *alpha
	}
	b := r.cur.Bytes(minL, maxL, a)
	r.emit(ir.BytesEvent(b), BytesMeta(minL, maxL, alpha))
	return b
}

func (r *recReplay) Runes(minL, maxL int, alpha *ir.RuneAlphabet) string {
	var a ir.RuneAlphabet
	if alpha != nil {
		a = *alpha
	}
	s := r.cur.Runes(minL, maxL, a)
	r.emit(ir.RunesEvent(s), RunesMeta(minL, maxL, alpha))
	return s
}

func (r *recReplay) SliceInt(minL, maxL int, elemMin, elemMax int64) []int64 {
	r.push(ir.SpanCollection, "", EventMeta{})
	n := minL
	if minL < maxL {
		n = int(r.Int(int64(minL), int64(maxL), int64(minL)))
	}
	vals := make([]int64, n)
	for i := range n {
		r.push(ir.SpanElement, "", EventMeta{})
		vals[i] = r.Int(elemMin, elemMax, defaultIntTarget(elemMin, elemMax))
		r.pop()
	}
	r.pop()
	return vals
}

func (r *recReplay) Subslice(n, minL, maxL int) []int {
	r.push(ir.SpanSubslice, "", SubsliceMeta(n, minL, maxL))
	k := minL
	if minL < maxL {
		k = int(r.Int(int64(minL), int64(maxL), int64(minL)))
	}
	out := make([]int, 0, k)
	rem := k
	for i := 0; i < n && rem > 0; i++ {
		avail := n - i
		if rem == avail {
			for j := i; j < n; j++ {
				out = append(out, j)
			}
			break
		}
		if !r.Bool() {
			out = append(out, i)
			rem--
		}
	}
	r.pop()
	return out
}

func (r *recReplay) Perm(n int) []int {
	r.pSeq++
	gid := r.pSeq
	digits := make([]int, n-1)
	for i := range n - 1 {
		v := r.cur.Int(0, int64(n-1-i), 0)
		r.emit(ir.IntEvent(v), PermMeta(int64(n-1-i), gid))
		digits[i] = int(v)
	}
	return DecodeLehmer(digits)
}

func buildSliceTape(minL, maxL int, vals []int64, elemMin, elemMax int64) Tape {
	var t Tape
	t.Events = append(t.Events, ir.PushSpanEvent(ir.SpanCollection, ""))
	t.Meta = append(t.Meta, EventMeta{})
	if minL < maxL {
		t.Events = append(t.Events, ir.IntEvent(int64(len(vals))))
		t.Meta = append(t.Meta, IntMeta(int64(minL), int64(maxL), int64(minL)))
	}
	for _, v := range vals {
		t.Events = append(t.Events, ir.PushSpanEvent(ir.SpanElement, ""))
		t.Meta = append(t.Meta, EventMeta{})
		t.Events = append(t.Events, ir.IntEvent(v))
		t.Meta = append(t.Meta, IntMeta(elemMin, elemMax, defaultIntTarget(elemMin, elemMax)))
		t.Events = append(t.Events, ir.PopSpanEvent())
		t.Meta = append(t.Meta, EventMeta{})
	}
	t.Events = append(t.Events, ir.PopSpanEvent())
	t.Meta = append(t.Meta, EventMeta{})
	return t
}

func TestShrinkSpanCollectionPasses(t *testing.T) {
	// 1. Scattered 2-element failure in 24-element collection -> ddmin + binary search + swap + value shrink -> [7, 13].
	initVals := make([]int64, 24)
	for i := range initVals {
		initVals[i] = int64(i + 100)
	}
	initVals[5] = 50
	initVals[19] = 20
	initTape := buildSliceTape(0, 30, initVals, 0, 200)

	res := Shrink(initTape, Config{Budget: 500}, func(cand Tape) EvalResult {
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
	resTail := Shrink(tailTape, Config{Budget: 500}, func(cand Tape) EvalResult {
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
	resTail4 := Shrink(buildSliceTape(1, 15, tail4Vals, 0, 20), Config{Budget: 400}, func(cand Tape) EvalResult {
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
	resFixed := Shrink(fixedTape, Config{Budget: 500}, func(cand Tape) EvalResult {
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
	// (never visiting 2); ONLY SpanCollection element dedup (cmp < 0 and cmp > 0) jumps straight to [2, 2]!
	for _, start := range [][2]int64{{2, 20}, {20, 2}} {
		dedupTape := buildSliceTape(2, 2, []int64{start[0], start[1]}, 0, 30)
		resDedup := Shrink(dedupTape, Config{Budget: 200}, func(cand Tape) EvalResult {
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
	swapTape := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""),
			ir.BytesEvent([]byte("z")),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""),
			ir.BytesEvent([]byte("a")),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			{}, BytesMeta(1, 1, &azAlpha), {},
			{}, BytesMeta(1, 1, &azAlpha), {},
			{},
		},
	}
	resSwap := Shrink(swapTape, Config{Budget: 200}, func(cand Tape) EvalResult {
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

	// Tight-budget shrinkSliceLen mutant killers:
	// (a) Direct suffix minL jump: 32 elements [0..0, 42, 43] with minLen=2 -> [42, 43] in Budget=3.
	sufVals := make([]int64, 32)
	sufVals[30], sufVals[31] = 42, 43
	resSuf := Shrink(buildSliceTape(2, 40, sufVals, 0, 100), Config{Budget: 3}, func(cand Tape) EvalResult {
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
	resPref := Shrink(buildSliceTape(0, 64, prefVals, 0, 64), Config{Budget: 12}, func(cand Tape) EvalResult {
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
	resOpenSwap := Shrink(openSwapTape, Config{Budget: 30}, func(cand Tape) EvalResult {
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

	// Open trailing SpanElement dedup comparison: balanced closed slices must be compared so an
	// unclosed trailing Open span with larger value (999) NEVER replaces a smaller closed element (10),
	// whereas a smaller Open element (10) DOES cleanly replace a larger closed element (999) balanced.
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
	resOpenNoReg := Shrink(openDedupNoRegress, Config{Budget: 50}, func(cand Tape) EvalResult {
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

	openDedupShrink := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(999), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(10), // Open, smaller balanced value!
		},
		Meta: []EventMeta{
			{},
			{}, IntMeta(0, 1000, 0), {},
			{}, IntMeta(0, 1000, 0),
		},
	}
	resOpenShrink := Shrink(openDedupShrink, Config{Budget: 50}, func(cand Tape) EvalResult {
		if _, bal := ir.BuildSpanTree(cand.Events); !bal {
			t.Fatalf("open element dedup produced unbalanced span tree")
		}
		if len(cand.Events) != 6 {
			return EvalResult{}
		}
		x0, x1 := cand.Events[2].IntVal, cand.Events[5].IntVal
		if (x0 == 999 || x0 == 10) && x1 == 10 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if resOpenShrink.Best.Events[2].IntVal != 10 || resOpenShrink.Best.Events[5].IntVal != 10 {
		t.Fatalf("open element dedup did not shrink closed element via balanced open tail: got (%d,%d), want (10,10)",
			resOpenShrink.Best.Events[2].IntVal, resOpenShrink.Best.Events[5].IntVal)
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
	resOpenNested := Shrink(openNestedTail, Config{Budget: 30}, func(cand Tape) EvalResult {
		if len(cand.Events) > len(openNestedTail.Events) {
			t.Fatalf("open element dedup grew tape from %d to %d events: %+v",
				len(openNestedTail.Events), len(cand.Events), cand.Events)
		}
		return EvalResult{}
	})
	if len(resOpenNested.Best.Events) != len(openNestedTail.Events) {
		t.Fatalf("open nested tail unexpectedly mutated tape")
	}

	// Aborted Open SpanCollection prefix reduction (REQ-eng-spans / REQ-state-selection-and-shrink):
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
	resOpenVar := Shrink(openVarAbort, Config{Budget: 100}, func(cand Tape) EvalResult {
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
				// than openVarAbort; shrinkOneCollection's acceptRec (len < prevLen) MUST reject it!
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
	resOpenFix := Shrink(openFixAbort, Config{Budget: 100}, func(cand Tape) EvalResult {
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

	// Metadata-aware Pass 5A ordering & dedup regressions:
	// (a) IEEE-754 float dedup: [-1.0, NaN] -> [-1.0, -1.0] (never [NaN, NaN]), and [-1.0, 1000.0] -> [-1.0, -1.0].
	max64NaN, _ := ir.FloatMaxRank(64, ir.FloatNaN)
	fColNaN := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.Float64Event(-1.0), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.Float64Event(math.NaN()), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			{}, FloatMeta(ir.FloatNaN, 0, max64NaN), {},
			{}, FloatMeta(ir.FloatNaN, 0, max64NaN), {},
			{},
		},
	}
	resFColNaN := Shrink(fColNaN, Config{Budget: 200}, func(cand Tape) EvalResult {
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
	fColNegInfNaN := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.Float64Event(math.Inf(-1)), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.Float64Event(math.NaN()), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			{}, FloatMeta(ir.FloatInf|ir.FloatNaN, 0, max64InfNaN), {},
			{}, FloatMeta(ir.FloatInf|ir.FloatNaN, 0, max64InfNaN), {},
			{},
		},
	}
	resFColNegInfNaN := Shrink(fColNegInfNaN, Config{Budget: 200}, func(cand Tape) EvalResult {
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
	fColMag := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.Float64Event(-1.0), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.Float64Event(1000.0), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			{}, FloatMeta(0, 0, max64Fin), {},
			{}, FloatMeta(0, 0, max64Fin), {},
			{},
		},
	}
	resFColMag := Shrink(fColMag, Config{Budget: 200}, func(cand Tape) EvalResult {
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
	intTgtCol := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(400), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(499), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			{}, IntMeta(0, 1000, 500), {},
			{}, IntMeta(0, 1000, 500), {},
			{},
		},
	}
	resIntTgtCol := Shrink(intTgtCol, Config{Budget: 200}, func(cand Tape) EvalResult {
		if cand.Events[2].IntVal+cand.Events[5].IntVal == 899 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if resIntTgtCol.Best.Events[2].IntVal != 500 || resIntTgtCol.Best.Events[5].IntVal != 399 {
		t.Fatalf("ShrinkTo(500) Int collection oscillated to (%d, %d), want (500, 399)",
			resIntTgtCol.Best.Events[2].IntVal, resIntTgtCol.Best.Events[5].IntVal)
	}

	uintTgtCol := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.UintEvent(400), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.UintEvent(499), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			{}, UintMeta(0, 1000, 500), {},
			{}, UintMeta(0, 1000, 500), {},
			{},
		},
	}
	resUintTgtCol := Shrink(uintTgtCol, Config{Budget: 200}, func(cand Tape) EvalResult {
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
	strCol := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.RunesEvent("a"), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.RunesEvent("\x00"), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			{}, RunesMeta(1, 1, &u8A), {},
			{}, RunesMeta(1, 1, &u8A), {},
			{},
		},
	}
	resStrCol := Shrink(strCol, Config{Budget: 100}, func(cand Tape) EvalResult {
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
	byteCustCol := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("z")), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.BytesEvent([]byte("x")), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			{}, BytesMeta(1, 1, &revBA), {},
			{}, BytesMeta(1, 1, &revBA), {},
			{},
		},
	}
	resByteCustCol := Shrink(byteCustCol, Config{Budget: 100}, func(cand Tape) EvalResult {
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
