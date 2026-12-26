package shrink

import (
	"slices"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

func TestShrinkWorstCaseLinearScaling(t *testing.T) {
	vals := make([]int64, 500)
	for i := range vals {
		vals[i] = 1
	}
	vals[123] = 50
	vals[389] = 80
	tape := buildSliceTape(0, 500, vals, 0, 100)

	res := Shrink(tape, Config{Budget: 2000}, func(cand Tape) EvalResult {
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
	resTwoCols := Shrink(twoCols, Config{Budget: 350}, func(cand Tape) EvalResult {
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
	res2D := Shrink(nested2D, Config{Budget: 600}, func(cand Tape) EvalResult {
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
	rev16 := make([]int, 16)
	for i := range 16 {
		rev16[i] = 15 - i
	}
	dRev16 := EncodeLehmer(rev16)
	var twoPerms Tape
	for g := uint32(1); g <= 2; g++ {
		for i, d := range dRev16 {
			twoPerms.Events = append(twoPerms.Events, ir.IntEvent(int64(d)))
			twoPerms.Meta = append(twoPerms.Meta, PermMeta(int64(15-i), g))
		}
	}
	resTwoPerms := Shrink(twoPerms, Config{Budget: 35}, func(cand Tape) EvalResult {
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
	resBothPerms := Shrink(twoPerms, Config{Budget: 40}, func(cand Tape) EvalResult {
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
	resTwoSubs := Shrink(twoSubs, Config{Budget: 120}, func(cand Tape) EvalResult {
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
	resTwoTrees := Shrink(twoTrees, Config{Budget: 80}, func(cand Tape) EvalResult {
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
	resUniq := Shrink(buildSliceTape(15, 15, uniqInit, 1, 15), Config{Budget: 300}, func(cand Tape) EvalResult {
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
	resSub10 := Shrink(Tape{Events: s10Ev, Meta: s10Me}, Config{Budget: 120}, func(cand Tape) EvalResult {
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
	resSub1k := Shrink(Tape{Events: s1kEv, Meta: s1kMe}, Config{Budget: 12}, func(cand Tape) EvalResult {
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
	resMultiChoice := Shrink(choiceTape, Config{Budget: 350}, func(cand Tape) EvalResult {
		// Pin the 20 Bytes elements; allow all 10 trailing choices to shrink freely to 0.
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
	rev64 := make([]int, 64)
	for i := range 64 {
		rev64[i] = 63 - i
	}
	dRev64 := EncodeLehmer(rev64)
	var perm64Tape Tape
	for i, d := range dRev64 {
		perm64Tape.Events = append(perm64Tape.Events, ir.IntEvent(int64(d)))
		perm64Tape.Meta = append(perm64Tape.Meta, PermMeta(int64(63-i), 7))
	}
	resPerm64 := Shrink(perm64Tape, Config{Budget: 9}, func(cand Tape) EvalResult {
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
		resColDrop := Shrink(buildSliceTape(2, 2, []int64{20, 2}, 0, 30), Config{Budget: 20}, func(cand Tape) EvalResult {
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
	resSubRecDiff := Shrink(srTape, Config{Budget: 30}, func(cand Tape) EvalResult {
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
	resSubDrop := Shrink(Tape{Events: srEv, Meta: srMe}, Config{Budget: 20}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}}
	})
	if len(resSubDrop.Best.Events) != 1 || resSubDrop.Best.Events[0].Kind != ir.EvBool {
		t.Fatalf("shrinkOneSubslice drop resync failed: %+v", resSubDrop.Best.Events)
	}
	// shrinkOnePerm Step 3 dynamic gid==0 and mid-group gid-mismatch resync on [2, 0, 1, 3].
	dSwap4 := EncodeLehmer([]int{2, 0, 1, 3})
	var permDrop3 Tape
	for i, d := range dSwap4 {
		permDrop3.Events = append(permDrop3.Events, ir.IntEvent(int64(d)))
		permDrop3.Meta = append(permDrop3.Meta, PermMeta(int64(3-i), 8))
	}
	for _, replMeta := range [][]EventMeta{
		{IntMeta(0, 3, 0), IntMeta(0, 3, 0), IntMeta(0, 3, 0)},
		{PermMeta(3, 8), IntMeta(0, 3, 0), PermMeta(1, 8)},
	} {
		resPermStep3Drop := Shrink(permDrop3, Config{Budget: 30}, func(cand Tape) EvalResult {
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
		if resPermStep3Drop.Best.Meta[1].aux != 0 {
			t.Fatalf("shrinkOnePerm Step 3 gid-change resync failed: %+v", resPermStep3Drop.Best.Meta)
		}
	}

	// Pass 4 SpanSubslice skip-coin non-starvation: Subslice(500,1,1) at [400] followed by Int(900)
	// MUST NOT burn 400 trials flipping Knuth-S skip-coins in shrinkPrimitives; shrinks Int(900) -> 10 in Budget=60!
	sub500Meta := SubsliceMeta(500, 1, 1)
	s500Ev, s500Me := EncodeSubsliceSpan("", sub500Meta, []int{400}, true)
	subIntTape := Tape{
		Events: append(s500Ev, ir.IntEvent(900)),
		Meta:   append(s500Me, IntMeta(0, 1000, 0)),
	}
	resSubInt := Shrink(subIntTape, Config{Budget: 60}, func(cand Tape) EvalResult {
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
	// Wire-decoded SpanSubslice (Meta == nil) still falls through Pass 4 so raw EvBool/EvInt shrink cleanly.
	wireSub := Tape{
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(2), ir.BoolEvent(true), ir.PopSpanEvent()},
	}
	resWireSub := Shrink(wireSub, Config{Budget: 30}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true}
	})
	if resWireSub.Best.Events[1].IntVal != 0 || resWireSub.Best.Events[2].BoolVal {
		t.Fatalf("wire-decoded SpanSubslice (Meta==nil) did not shrink in Pass 4: %+v", resWireSub.Best.Events)
	}

	// Pass 4 closed SpanCollection length header skip (prevents desync on nil-Recorded eval),
	// while Open SpanCollection length header falls through to canonicalize stale lenEv > len(elems).
	closed10 := buildSliceTape(0, 20, []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, 0, 20)
	resClosedNoRec := Shrink(closed10, Config{Budget: 200}, func(cand Tape) EvalResult {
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
	openStaleLen := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(18), // stale planned length > 2 executed steps!
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(1), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(2),
		},
		Meta: []EventMeta{
			{}, IntMeta(5, 20, 5),
			{}, IntMeta(0, 10, 0), {},
			{}, IntMeta(0, 10, 0),
		},
	}
	resOpenStale := Shrink(openStaleLen, Config{Budget: 50}, func(cand Tape) EvalResult {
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
	resBS1k := Shrink(Tape{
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
	resDD60 := Shrink(buildSliceTape(0, 60, dd60Vals, 0, 60), Config{Budget: 85}, func(cand Tape) EvalResult {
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
	resLoReset := Shrink(Tape{Events: []ir.Event{ir.BytesEvent([]byte("abcdefgh"))}}, Config{Budget: 30}, func(cand Tape) EvalResult {
		b := cand.Events[0].BytesVal
		if len(b) == 6 { // mid=4 failed -> lo=4; mid=6 accepts with Recorded len=2 < lo=4!
			return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BytesEvent([]byte("xy"))}}}
		}
		return EvalResult{}
	})
	if string(resLoReset.Best.Events[0].BytesVal) != "xy" {
		t.Fatalf("shrinkSliceLen Stage 2 lo>=hi reset failed: got %q", resLoReset.Best.Events[0].BytesVal)
	}
	resDDPad := Shrink(Tape{Events: []ir.Event{ir.BytesEvent([]byte("abcd"))}}, Config{Budget: 30}, func(cand Tape) EvalResult {
		if string(cand.Events[0].BytesVal) == "cd" { // Stage 3 ddmin deletes "ab", eval pads back to len 4!
			return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BytesEvent([]byte("wxyz"))}}}
		}
		return EvalResult{}
	})
	if string(resDDPad.Best.Events[0].BytesVal) != "wxyz" {
		t.Fatalf("shrinkSliceLen Stage 3 same-len Recorded guard failed: got %q", resDDPad.Best.Events[0].BytesVal)
	}
	resColStep1Drop := Shrink(buildSliceTape(0, 10, []int64{1, 2, 3, 4}, 0, 10), Config{Budget: 20}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{{}}}}
	})
	if len(resColStep1Drop.Best.Events) != 1 || resColStep1Drop.Best.Events[0].Kind != ir.EvBool {
		t.Fatalf("shrinkOneCollection Step 1 drop resync failed: %+v", resColStep1Drop.Best.Events)
	}
	colRecDiff := buildSliceTape(0, 10, []int64{1, 2, 3, 4, 5, 6}, 0, 10)
	colRecDiff.Events = append(colRecDiff.Events, ir.IntEvent(99))
	colRecDiff.Meta = append(colRecDiff.Meta, IntMeta(0, 100, 0))
	resColStep1RecDiff := Shrink(colRecDiff, Config{Budget: 60}, func(cand Tape) EvalResult {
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

	// shrinkBytesAt & shrinkRunesAt Step 5 in-place adjacent-swap convergence:
	// reversed 15-element unique string "onmlkjihgfedcba" sorts to "abcdefghijklmno" within Budget=300!
	az15B := ir.ByteRangeAlphabet('a', 'o')
	resBytesSort15 := Shrink(Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("onmlkjihgfedcba"))},
		Meta:   []EventMeta{BytesMeta(15, 15, &az15B)},
	}, Config{Budget: 300}, func(cand Tape) EvalResult {
		b := cand.Events[0].BytesVal
		if len(b) != 15 {
			return EvalResult{}
		}
		var seen [15]bool
		for _, ch := range b {
			if ch < 'a' || ch > 'o' || seen[ch-'a'] {
				return EvalResult{}
			}
			seen[ch-'a'] = true
		}
		return EvalResult{Accepted: true, Recorded: cand}
	})
	if got := string(resBytesSort15.Best.Events[0].BytesVal); got != "abcdefghijklmno" {
		t.Fatalf("Bytes Step 5 unique-15 adjacent swap starved: got %q (trials=%d), want \"abcdefghijklmno\"", got, resBytesSort15.Trials)
	}
	az15R := ir.CustomRuneAlphabet("abcdefghijklmno")
	resRunesSort15 := Shrink(Tape{
		Events: []ir.Event{ir.RunesEvent("onmlkjihgfedcba")},
		Meta:   []EventMeta{RunesMeta(15, 15, &az15R)},
	}, Config{Budget: 300}, func(cand Tape) EvalResult {
		rs := []rune(cand.Events[0].StrVal)
		if len(rs) != 15 {
			return EvalResult{}
		}
		var seen [15]bool
		for _, ch := range rs {
			if ch < 'a' || ch > 'o' || seen[ch-'a'] {
				return EvalResult{}
			}
			seen[ch-'a'] = true
		}
		return EvalResult{Accepted: true, Recorded: cand}
	})
	if got := resRunesSort15.Best.Events[0].StrVal; got != "abcdefghijklmno" {
		t.Fatalf("Runes Step 5 unique-15 adjacent swap starved: got %q (trials=%d), want \"abcdefghijklmno\"", got, resRunesSort15.Trials)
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
	resDesc40 := Shrink(buildSliceTape(40, 40, desc40, 0, 40), Config{Budget: 100}, func(cand Tape) EvalResult {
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
	rev40 := make([]int, 40)
	for i := range 40 {
		rev40[i] = 39 - i
	}
	dRev40 := EncodeLehmer(rev40)
	var perm40Tape Tape
	for i, d := range dRev40 {
		perm40Tape.Events = append(perm40Tape.Events, ir.IntEvent(int64(d)))
		perm40Tape.Meta = append(perm40Tape.Meta, PermMeta(int64(39-i), 9))
	}
	resP40Tail := Shrink(perm40Tape, Config{Budget: 20}, func(cand Tape) EvalResult {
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
	resP40Mid := Shrink(perm40Tape, Config{Budget: 30}, func(cand Tape) EvalResult {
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
	rev50 := make([]int, 50)
	for i := range 50 {
		rev50[i] = 49 - i
	}
	dRev50 := EncodeLehmer(rev50)
	var perm50Tape Tape
	for i, d := range dRev50 {
		perm50Tape.Events = append(perm50Tape.Events, ir.IntEvent(int64(d)))
		perm50Tape.Meta = append(perm50Tape.Meta, PermMeta(int64(49-i), 10))
	}
	resP50Zero := Shrink(perm50Tape, Config{Budget: 350}, func(cand Tape) EvalResult {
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

	// (d) Prefix zeroing dynamic Meta-drop resync exercises !ok exit in Pass 2 Step 3.
	resP40PrefixDrop := Shrink(perm40Tape, Config{Budget: 30}, func(cand Tape) EvalResult {
		p := DecodeLehmer(func() []int {
			d := make([]int, 39)
			for i := range 39 {
				d[i] = int(cand.Events[i].IntVal)
			}
			return d
		}())
		if p[38] > p[39] {
			return EvalResult{Accepted: true, Recorded: Tape{Events: ir.CloneEvents(cand.Events)}} // Meta == nil!
		}
		return EvalResult{}
	})
	if resP40PrefixDrop.Best.HasMeta() {
		t.Fatalf("prefix-zeroing Meta-drop did not commit nil Meta")
	}

	// isStructuralLenEvent SpanSubslice guard with partner EvInt(3) under nil-Recorded eval:
	// Pass 3A (shrinkCoupledInts) and Pass 6 (shrinkPairedDelta) MUST NOT desync SpanSubslice's length header!
	varSubMeta := SubsliceMeta(10, 1, 5)
	vsEv, vsMe := EncodeSubsliceSpan("", varSubMeta, []int{2, 5, 8}, true)
	varSubPartner := Tape{
		Events: append(vsEv, ir.IntEvent(3)),
		Meta:   append(vsMe, IntMeta(0, 10, 0)),
	}
	resVarSubPartner := Shrink(varSubPartner, Config{Budget: 100}, func(cand Tape) EvalResult {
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
}
