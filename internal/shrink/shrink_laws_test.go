package shrink

import (
	"crypto/sha256"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

// Universal structural, bijection, ordering, cache, and arithmetic laws.

func TestTapeSpliceCloneAndOrderingLaws(t *testing.T) {
	fullB := ir.FullByteAlphabet()
	ascii := ir.ASCIIAlphabet()
	orig := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "a"),
			ir.IntEvent(10),
			ir.BytesEvent([]byte{1, 2, 3}),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanDraw, "b"),
			ir.RunesEvent("hi"),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			{},
			IntMeta(0, 100, 0),
			BytesMeta(0, 10, &fullB),
			{},
			{},
			RunesMeta(0, 10, &ascii),
			{},
		},
	}

	// Clone deep-copy isolation.
	cp := orig.Clone()
	if cp.Digest() != orig.Digest() {
		t.Fatalf("Clone digest mismatch")
	}
	cp.Events[2].BytesVal[0] = 0xFF
	cp.Meta[1] = IntMeta(0, 999, 0)
	if orig.Events[2].BytesVal[0] != 1 || int64(orig.Meta[1].hi) != 100 {
		t.Fatalf("Clone aliased original BytesVal or Meta")
	}
	if !orig.HasMeta() || orig.MetaAt(-1).kind != metaNone || orig.MetaAt(99).kind != metaNone {
		t.Fatalf("MetaAt bounds guard failed")
	}

	// ChoiceMeta defensive clone & Tape.Len / Record / RecordBare / Truncate laws.
	rawWts := []uint32{1, 2, 3}
	cm := ChoiceMeta(rawWts)
	rawWts[0] = 0
	if cm.choiceWeights[0] != 1 {
		t.Fatalf("ChoiceMeta aliased caller slice: got %v", cm.choiceWeights)
	}
	var recTape Tape
	if recTape.Len() != 0 {
		t.Fatalf("empty Tape.Len() = %d, want 0", recTape.Len())
	}
	recTape.RecordBare(ir.IntEvent(1))
	if recTape.Meta != nil || recTape.Len() != 1 {
		t.Fatalf("RecordBare on empty tape allocated Meta: len=%d meta=%v", recTape.Len(), recTape.Meta)
	}
	rawPay := []byte{9, 8}
	// Transition from bare (len(Meta)=0 < len(Events)=1) to aligned Meta via Record!
	recTape.Record(ir.Event{Kind: ir.EvBytes, BytesVal: rawPay}, BytesMeta(1, 4, &fullB))
	rawPay[0] = 77
	if recTape.Events[1].BytesVal[0] != 9 || !recTape.HasMeta() || recTape.Len() != 2 {
		t.Fatalf("Record failed to clone BytesVal or backfill Meta: %+v", recTape)
	}
	// RecordBare when Meta is active keeps len(Meta) == len(Events).
	recTape.RecordBare(ir.BoolEvent(true))
	if !recTape.HasMeta() || recTape.Len() != 3 {
		t.Fatalf("RecordBare desynchronized active Meta: events=%d meta=%d", len(recTape.Events), len(recTape.Meta))
	}
	// Corrupt excess Meta length and verify Record trims it back to alignment.
	recTape.Meta = append(recTape.Meta, IntMeta(1, 2, 1), IntMeta(3, 4, 3))
	recTape.Record(ir.UintEvent(5), UintMeta(0, 10, 0))
	if !recTape.HasMeta() || recTape.Len() != 4 {
		t.Fatalf("Record failed to trim excess Meta: events=%d meta=%d", len(recTape.Events), len(recTape.Meta))
	}
	recTape.Truncate(10) // >= len is a no-op
	if recTape.Len() != 4 {
		t.Fatalf("Truncate(10) altered len to %d", recTape.Len())
	}
	recTape.Truncate(2)
	if !recTape.HasMeta() || recTape.Len() != 2 {
		t.Fatalf("Truncate(2) failed: len=%d hasMeta=%v", recTape.Len(), recTape.HasMeta())
	}
	recTape.Truncate(-5) // negative clamps to 0
	if recTape.Len() != 0 || len(recTape.Meta) != 0 {
		t.Fatalf("Truncate(-5) failed: events=%d meta=%d", len(recTape.Events), len(recTape.Meta))
	}

	// SwapRanges involution law: swapping two disjoint spans twice restores exact tape.
	swapped := SwapRanges(orig, 0, 4, 4, 7)
	if !ir.EqualEvents(swapped.Events[:3], orig.Events[4:7]) || !ir.EqualEvents(swapped.Events[3:7], orig.Events[0:4]) {
		t.Fatalf("SwapRanges produced unexpected layout: %+v", swapped.Events)
	}
	restored := SwapRanges(swapped, 0, 3, 3, 7)
	if !ir.EqualEvents(restored.Events, orig.Events) || len(restored.Meta) != len(orig.Meta) {
		t.Fatalf("SwapRanges is not an involution")
	}
	// Invalid/overlapping SwapRanges returns a clean clone.
	if inv := SwapRanges(orig, 2, 5, 4, 7); !ir.EqualEvents(inv.Events, orig.Events) {
		t.Fatalf("overlapping SwapRanges did not return clone")
	}

	// Splice + DeleteRange clamping (start<0, start>n, end<start, end>n) & Meta-nil preservation.
	deleted := DeleteRange(orig, 4, 7)
	if len(deleted.Events) != 4 || len(deleted.Meta) != 4 {
		t.Fatalf("DeleteRange len = (%d,%d), want (4,4)", len(deleted.Events), len(deleted.Meta))
	}
	rebuilt := Splice(deleted, 99, -1, orig.Events[4:7], orig.Meta[4:7])
	if !ir.EqualEvents(rebuilt.Events, orig.Events) {
		t.Fatalf("Splice clamping/reinsert mismatch")
	}
	clampedEnd := Splice(deleted, 1, 99, nil, nil)
	if len(clampedEnd.Events) != 1 {
		t.Fatalf("Splice end>n clamp len=%d, want 1", len(clampedEnd.Events))
	}
	clampedNeg := Splice(deleted, -5, -2, []ir.Event{ir.BoolEvent(true)}, nil)
	if len(clampedNeg.Events) != 5 || len(clampedNeg.Meta) != 5 || !clampedNeg.Events[0].BoolVal {
		t.Fatalf("Splice negative clamp + nil replMeta padding failed: %+v", clampedNeg)
	}
	partialMeta := Splice(deleted, 0, 0, []ir.Event{ir.BoolEvent(false), ir.BoolEvent(true)}, []EventMeta{IntMeta(0, 7, 0)})
	if len(partialMeta.Meta) != 6 || partialMeta.Meta[0].hi != 7 || partialMeta.Meta[1].kind != metaNone {
		t.Fatalf("Splice partial replMeta padding failed")
	}
	noMeta := Tape{Events: ir.CloneEvents(orig.Events)}
	if noMeta.HasMeta() {
		t.Fatalf("nil Meta reported HasMeta() == true")
	}
	if sNoMeta := Splice(noMeta, 0, 4, nil, nil); sNoMeta.Meta != nil || len(sNoMeta.Events) != 3 {
		t.Fatalf("Splice on nil-Meta tape unexpectedly created Meta")
	}
	emptyNoMeta := Tape{}
	if s := Splice(emptyNoMeta, 0, 0, []ir.Event{ir.BoolEvent(true)}, nil); s.Meta != nil || len(s.Events) != 1 {
		t.Fatalf("Splice on empty nil-Meta tape unexpectedly created Meta: %+v", s)
	}
	if sw := SwapRanges(emptyNoMeta, 0, 0, 0, 0); sw.Meta != nil {
		t.Fatalf("SwapRanges on empty nil-Meta tape unexpectedly created Meta")
	}
	openNoMeta := Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "x"), ir.IntEvent(1)}}
	nodesNM, _ := ir.BuildSpanTree(openNoMeta.Events)
	dstClosedNM := nodesNM[1]
	dstClosedNM.Open = false
	if rp := ReplaceSpan(openNoMeta, dstClosedNM, nodesNM[1]); rp.Meta != nil || len(rp.Events) != 3 {
		t.Fatalf("ReplaceSpan on nil-Meta open tape unexpectedly created Meta or failed balance: %+v", rp)
	}

	// ReplaceSpan balances an Open prefix-trace source span when spliced into a closed dst
	// and preserves aligned EventMeta with zero-padded Meta for appended PopSpans.
	openPrefix := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanRecursive, "node"),
			ir.PushSpanEvent(ir.SpanRecursive, "node"),
			ir.PushSpanEvent(ir.SpanDraw, "leaf"),
			ir.IntEvent(5),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{
			RecursiveMeta(1),
			RecursiveMeta(2),
			{},
			IntMeta(0, 99, 0),
			{},
		},
	}
	nodes, balanced := ir.BuildSpanTree(openPrefix.Events)
	if !balanced || len(nodes) != 4 {
		t.Fatalf("BuildSpanTree openPrefix = (%d,%v)", len(nodes), balanced)
	}
	dstClosed := nodes[1]
	dstClosed.Open = false
	lifted := ReplaceSpan(openPrefix, dstClosed, nodes[2])
	liftedNodes, liftedBal := ir.BuildSpanTree(lifted.Events)
	if !liftedBal || liftedNodes[1].Open || len(lifted.Meta) != len(lifted.Events) || lifted.Meta[2].hi != 99 {
		t.Fatalf("ReplaceSpan failed to balance open src or preserve Meta: events=%+v meta=%+v", lifted.Events, lifted.Meta)
	}

	// compareShrinkTapes strict total-order laws for every fixed destination slot metadata
	// across all EventKinds, zero-Meta, ShrinkTo targets, float domains, custom alphabets,
	// and all four comparator tiers (SpanRecursive count, logical complexity, shared-prefix
	// target/subtree order with PopSpan < PushSpan and shortlex tags, and raw length).
	revByteA := ir.CustomByteAlphabet([]byte{'z', 'y', 'x'})
	revRuneA := ir.CustomRuneAlphabet("zyx")
	azByteA := ir.ByteRangeAlphabet('a', 'z')
	azRuneA := ir.CustomRuneAlphabet("abcdefghijklmnopqrstuvwxyz")
	max64All, _ := ir.FloatMaxRank(64, ir.FloatSubnormal|ir.FloatInf|ir.FloatNaN)
	max64Fin, _ := ir.FloatMaxRank(64, 0)
	max32All, _ := ir.FloatMaxRank(32, ir.FloatSubnormal|ir.FloatInf|ir.FloatNaN)
	samples := [][]ir.Event{
		nil,
		{ir.PopSpanEvent()},
		{ir.PushSpanEvent(ir.SpanDraw, "a")},
		{ir.PushSpanEvent(ir.SpanDraw, "b")},
		{ir.PushSpanEvent(ir.SpanBranch, "0")},
		{ir.PushSpanEvent(ir.SpanBranch, "2")},
		{ir.PushSpanEvent(ir.SpanBranch, "10")},
		{ir.PushSpanEvent(ir.SpanRecursive, "R"), ir.PopSpanEvent()},
		{ir.PushSpanEvent(ir.SpanDraw, "0"), ir.PopSpanEvent()},
		{ir.BoolEvent(false)},
		{ir.BoolEvent(true)},
		{ir.IntEvent(0)},
		{ir.IntEvent(5)},
		{ir.IntEvent(-5)},
		{ir.IntEvent(math.MinInt64)},
		{ir.IntEvent(500)},
		{ir.IntEvent(399)},
		{ir.UintEvent(0)},
		{ir.UintEvent(10)},
		{ir.UintEvent(500)},
		{ir.UintEvent(399)},
		{ir.Float32Event(0)},
		{{Kind: ir.EvFloat32, UintVal: uint64(1) << 32}},
		{ir.Float32Event(-1.0)},
		{ir.Float32Event(float32(math.NaN()))},
		{ir.Float64Event(0)},
		{ir.Float64Event(math.Copysign(0, -1))},
		{ir.Float64Event(-1.0)},
		{ir.Float64Event(1000.0)},
		{ir.Float64Event(math.Inf(-1))},
		{ir.Float64Event(math.Inf(+1))},
		{ir.Float64Event(math.NaN())},
		{ir.ChoiceEvent(0)},
		{ir.ChoiceEvent(2)},
		{ir.ChoiceEvent(3)},
		{ir.ChoiceEvent(9)},
		{ir.BytesEvent(nil)},
		{ir.BytesEvent([]byte{0})},
		{ir.BytesEvent([]byte{1})},
		{ir.BytesEvent([]byte("a"))},
		{ir.BytesEvent([]byte("aa"))},
		{ir.BytesEvent([]byte("aaa"))},
		{ir.BytesEvent([]byte("z"))},
		{ir.BytesEvent([]byte("x"))},
		{ir.BytesEvent([]byte("?"))},
		{ir.BytesEvent([]byte{0, 0})},
		{ir.RunesEvent("")},
		{ir.RunesEvent("a")},
		{ir.RunesEvent("aa")},
		{ir.RunesEvent("aaa")},
		{ir.RunesEvent("\x00")},
		{ir.RunesEvent("z")},
		{ir.RunesEvent("x")},
		{ir.RunesEvent("?")},
		{{Kind: ir.EvRunes, StrVal: "\xfe"}},
		{{Kind: ir.EvRunes, StrVal: "\xff"}},
		{{Kind: ir.EventKind(99)}},
		{ir.IntEvent(1), ir.IntEvent(2)},
	}
	dstMetas := [][]EventMeta{
		nil,
		{IntMeta(0, 1000, 500)},
		{UintMeta(0, 1000, 500)},
		{ChoiceMeta([]uint32{0, 0, 1, 1})},
		{FloatMeta(ir.FloatSubnormal|ir.FloatInf|ir.FloatNaN, 0, max32All)},
		{FloatMeta(ir.FloatSubnormal|ir.FloatInf|ir.FloatNaN, 0, max64All)},
		{FloatMeta(0, 0, max64Fin)},
		{BytesMeta(1, 1, &revByteA)},
		{BytesMeta(3, 5, &azByteA)},
		{RunesMeta(1, 1, &revRuneA)},
		{RunesMeta(3, 5, &azRuneA)},
	}
	tapeWithFixedMeta := func(evs []ir.Event, dm []EventMeta) Tape {
		meta := make([]EventMeta, len(evs))
		copy(meta, dm)
		return Tape{Events: evs, Meta: meta}
	}
	for mIdx, dm := range dstMetas {
		for i, a := range samples {
			ta := tapeWithFixedMeta(a, dm)
			if c := compareShrinkTapes(ta, ta); c != 0 {
				t.Fatalf("irreflexivity failed (meta=%d idx=%d): %d", mIdx, i, c)
			}
			for j, b := range samples {
				tb := tapeWithFixedMeta(b, dm)
				cab := compareShrinkTapes(ta, tb)
				cba := compareShrinkTapes(tb, ta)
				if cab != -cba {
					t.Fatalf("antisymmetry failed (meta=%d %d,%d): %d vs %d", mIdx, i, j, cab, cba)
				}
				if (cab == 0) != ir.EqualEvents(a, b) {
					t.Fatalf("equality correspondence failed (meta=%d %d,%d): cmp=%d equal=%v",
						mIdx, i, j, cab, ir.EqualEvents(a, b))
				}
			}
		}
		for i, a := range samples {
			ta := tapeWithFixedMeta(a, dm)
			for j, b := range samples {
				tb := tapeWithFixedMeta(b, dm)
				if compareShrinkTapes(ta, tb) >= 0 {
					continue
				}
				for k, c := range samples {
					tc := tapeWithFixedMeta(c, dm)
					if compareShrinkTapes(tb, tc) < 0 && compareShrinkTapes(ta, tc) >= 0 {
						t.Fatalf("transitivity failed (meta=%d %d,%d,%d)", mIdx, i, j, k)
					}
				}
			}
		}
	}
	// Explicit four-tier & destination-metadata shrink-target order checks.
	if compareShrinkTapes(
		bareAlignedTape(ir.PopSpanEvent(), ir.PushSpanEvent(ir.SpanDraw, "a")),
		bareAlignedTape(ir.PushSpanEvent(ir.SpanDraw, "a"), ir.PopSpanEvent()),
	) >= 0 {
		t.Fatalf("expected PopSpan < PushSpan at equal logical complexity")
	}
	if compareShrinkTapes(
		bareAlignedTape(ir.PushSpanEvent(ir.SpanBranch, "2"), ir.PopSpanEvent()),
		bareAlignedTape(ir.PushSpanEvent(ir.SpanBranch, "10"), ir.PopSpanEvent()),
	) >= 0 {
		t.Fatalf("expected shortlex SpanBranch \"2\" < \"10\"")
	}
	// Tier 1: fewer SpanRecursive spans wins even with more primitive events.
	tRec1 := Tape{
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanRecursive, "R"), ir.IntEvent(1), ir.IntEvent(2), ir.IntEvent(3), ir.PopSpanEvent()},
		Meta:   make([]EventMeta, 5),
	}
	tRec2 := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanRecursive, "R"),
			ir.PushSpanEvent(ir.SpanRecursive, "R"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: make([]EventMeta, 4),
	}
	if compareShrinkTapes(tRec1, tRec2) >= 0 {
		t.Fatalf("expected 1-SpanRecursive tape < 2-SpanRecursive tape")
	}
	// Tier 2: EvChoice immediately before PushSpan(SpanBranch) adds 0 complexity,
	// whereas EvChoice before non-SpanBranch PushSpan is NOT absorbed (complexity 2),
	// and metadata-owned SpanSubslice has complexity 1 regardless of Knuth-S coin count
	// (both at top level and nested inside an enclosing SpanDraw).
	branchChoicePair := bareAlignedTape(ir.ChoiceEvent(0), ir.PushSpanEvent(ir.SpanBranch, "0"), ir.PopSpanEvent())
	nonBranchChoicePair := bareAlignedTape(ir.ChoiceEvent(0), ir.PushSpanEvent(ir.SpanDraw, "0"), ir.PopSpanEvent())
	if got := computeTapeMetrics(branchChoicePair).logicalComp; got != 1 {
		t.Fatalf("EvChoice + PushSpan(SpanBranch) got logicalComp=%d, want 1", got)
	}
	if got := computeTapeMetrics(nonBranchChoicePair).logicalComp; got != 2 {
		t.Fatalf("EvChoice + PushSpan(SpanDraw) got logicalComp=%d, want 2", got)
	}
	if compareShrinkTapes(branchChoicePair, bareAlignedTape(ir.IntEvent(0), ir.IntEvent(0))) >= 0 ||
		compareShrinkTapes(branchChoicePair, nonBranchChoicePair) >= 0 {
		t.Fatalf("expected EvChoice+SpanBranch (logicalComp=1) < 2-event non-SpanBranch tapes")
	}
	// Nested non-branch EvChoice inside PushSpan increments parent subtree logicalComp,
	// and EOF open-stack unwind propagates unclosed child SpanRecursive count to parent PushSpan.
	nestedChoiceSmallLeft := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(99), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.BoolEvent(true), ir.ChoiceEvent(0), ir.PopSpanEvent(),
		},
		Meta: []EventMeta{{}, IntMeta(0, 100, 0), {}, {}, {}, ChoiceMeta([]uint32{1, 1}), {}},
	}
	nestedChoiceBigLeft := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanElement, ""), ir.BoolEvent(true), ir.ChoiceEvent(0), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(99), ir.PopSpanEvent(),
		},
		Meta: []EventMeta{{}, {}, ChoiceMeta([]uint32{1, 1}), {}, {}, IntMeta(0, 100, 0), {}},
	}
	if compareShrinkTapes(nestedChoiceSmallLeft, nestedChoiceBigLeft) >= 0 {
		t.Fatalf("expected nested non-branch EvChoice to increment enclosing PushSpan logicalComp")
	}
	closedRecSubtree := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "x"),
			ir.PushSpanEvent(ir.SpanRecursive, "R"), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.IntEvent(0),
		},
		Meta: []EventMeta{{}, RecursiveMeta(1), {}, {}, IntMeta(0, 10, 0)},
	}
	openRecSubtree := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "x"),
			ir.IntEvent(0),
			ir.PushSpanEvent(ir.SpanRecursive, "R"),
		},
		Meta: []EventMeta{{}, IntMeta(0, 10, 0), RecursiveMeta(1)},
	}
	if compareShrinkTapes(closedRecSubtree, openRecSubtree) >= 0 {
		t.Fatalf("expected closed SpanDraw(rec=1, comp=2) < open SpanDraw(rec=1, comp=3) via EOF recCount unwind")
	}
	sub10Meta := SubsliceMeta(10, 3, 3)
	evSubLeft, meSubLeft := EncodeSubsliceSpan("", sub10Meta, []int{0, 1, 8}, true)   // 11 raw events
	evSubRight, meSubRight := EncodeSubsliceSpan("", sub10Meta, []int{7, 8, 9}, true) // 9 raw events
	if compareShrinkTapes(Tape{Events: evSubLeft, Meta: meSubLeft}, Tape{Events: evSubRight, Meta: meSubRight}) >= 0 {
		t.Fatalf("expected SpanSubslice [0,1,8] (11 raw events) < [7,8,9] (9 raw events)")
	}
	wrapSubDraw := func(ev []ir.Event, me []EventMeta) Tape {
		outEv := append([]ir.Event{ir.PushSpanEvent(ir.SpanDraw, "sub")}, ev...)
		outEv = append(outEv, ir.PopSpanEvent())
		outMe := append([]EventMeta{{}}, me...)
		outMe = append(outMe, EventMeta{})
		return Tape{Events: outEv, Meta: outMe}
	}
	if compareShrinkTapes(wrapSubDraw(evSubLeft, meSubLeft), wrapSubDraw(evSubRight, meSubRight)) >= 0 {
		t.Fatalf("expected SpanDraw-wrapped SpanSubslice [0,1,8] < [7,8,9]")
	}
	// Asymmetric enclosing-span logicalComp contribution of metadata-owned SpanSubslice:
	// SpanDraw("a"){Int(99)} (subtree logicalComp=2) < SpanDraw("a"){OwnedSubslice + Int(0)} (subtree logicalComp=3)
	// at equal total tape logicalComp=5 (whereas omitting parent logicalComp++ on OwnedSubslice ties 2==2 and flips sign on Int(99) > PushSpan).
	subAsymSmallLeft := Tape{
		Events: slices.Concat(
			[]ir.Event{ir.PushSpanEvent(ir.SpanDraw, "a"), ir.IntEvent(99), ir.PopSpanEvent()},
			[]ir.Event{ir.PushSpanEvent(ir.SpanDraw, "b")}, evSubRight, []ir.Event{ir.IntEvent(0), ir.PopSpanEvent()},
		),
		Meta: slices.Concat(
			[]EventMeta{{}, IntMeta(0, 100, 0), {}},
			[]EventMeta{{}}, meSubRight, []EventMeta{IntMeta(0, 100, 0), {}},
		),
	}
	subAsymBigLeft := Tape{
		Events: slices.Concat(
			[]ir.Event{ir.PushSpanEvent(ir.SpanDraw, "a")}, evSubRight, []ir.Event{ir.IntEvent(0), ir.PopSpanEvent()},
			[]ir.Event{ir.PushSpanEvent(ir.SpanDraw, "b"), ir.IntEvent(99), ir.PopSpanEvent()},
		),
		Meta: slices.Concat(
			[]EventMeta{{}}, meSubRight, []EventMeta{IntMeta(0, 100, 0), {}},
			[]EventMeta{{}, IntMeta(0, 100, 0), {}},
		),
	}
	if compareShrinkTapes(subAsymSmallLeft, subAsymBigLeft) >= 0 || compareShrinkTapes(subAsymBigLeft, subAsymSmallLeft) <= 0 {
		t.Fatalf("expected SpanDraw{Int(99)} (comp=2) < SpanDraw{OwnedSubslice, Int(0)} (comp=3)")
	}
	// Metadata-owned SpanSubslice with exact subN Bool skip-coins (<= 1 leading Int + subN Bools)
	// IS absorbed as logical complexity 1, while subN+1 Bool coins is NOT absorbed.
	exactNSub := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanSubslice, ""),
			ir.IntEvent(1),
			ir.BoolEvent(true), ir.BoolEvent(false),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{SubsliceMeta(2, 1, 2), IntMeta(1, 2, 1), {}, {}, {}},
	}
	if m := computeTapeMetrics(exactNSub); m.logicalComp != 1 {
		t.Fatalf("metadata-owned SpanSubslice with exact subN=2 coins got complexity %d, want 1", m.logicalComp)
	}
	// Malformed SpanSubslice exceeding subN coins is NOT absorbed as complexity 1.
	malSub := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanSubslice, ""),
			ir.BoolEvent(false), ir.BoolEvent(false), ir.BoolEvent(false),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{SubsliceMeta(2, 1, 2), {}, {}, {}, {}},
	}
	if m := computeTapeMetrics(malSub); m.logicalComp <= 1 {
		t.Fatalf("malformed SpanSubslice with >subN coins absorbed as complexity %d", m.logicalComp)
	}
	// Malformed SpanSubslice containing nested child spans or non-Bool events (even with <= subN body events)
	// MUST NOT be absorbed as complexity 1.
	nestedSpanSub := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanSubslice, ""),
			ir.PushSpanEvent(ir.SpanDraw, "x"), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{SubsliceMeta(5, 0, 2), {}, {}, {}},
	}
	if m := computeTapeMetrics(nestedSpanSub); m.logicalComp <= 1 {
		t.Fatalf("malformed SpanSubslice with nested SpanDraw absorbed as complexity %d", m.logicalComp)
	}
	nonBoolSub := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanSubslice, ""),
			ir.BoolEvent(false), ir.UintEvent(0),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{SubsliceMeta(5, 1, 1), {}, {}, {}},
	}
	if m := computeTapeMetrics(nonBoolSub); m.logicalComp <= 1 {
		t.Fatalf("malformed SpanSubslice with non-Bool body event absorbed as complexity %d", m.logicalComp)
	}
	// Tier 3 matching PushSpan subtree metrics (colChildren) & Tier 4 raw-length tie-break.
	col1Elem := buildSliceTape(0, 5, []int64{10}, 0, 20)
	col2Empty := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(0),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{{}, IntMeta(0, 5, 0), {}, {}, {}, {}, {}},
	}
	// Wrap both inside SpanDraw so matching PushSpan(SpanDraw) compares equal (recCount=0, logicalComp=5),
	// then matching PushSpan(SpanCollection) compares (recCount=0, logicalComp=4) and breaks tie via colChildren (1 < 2)!
	wrapDraw := func(inner Tape) Tape {
		evs := append([]ir.Event{ir.PushSpanEvent(ir.SpanDraw, "c")}, inner.Events...)
		evs = append(evs, ir.PopSpanEvent())
		me := append([]EventMeta{{}}, inner.Meta...)
		me = append(me, EventMeta{})
		return Tape{Events: evs, Meta: me}
	}
	if compareShrinkTapes(wrapDraw(col1Elem), wrapDraw(col2Empty)) >= 0 {
		t.Fatalf("expected 1-child SpanCollection < 2-child SpanCollection at equal logical complexity")
	}
	// Tier 3 matching PushSpan subtree recCount tie-breaker: equal total (recCount=1, logicalComp=4),
	// first SpanDraw("a") ties on (SpanKind, Tag, logicalComp=2) and breaks tie via subtree recCount (0 < 1).
	sibRecRight := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "a"), ir.IntEvent(1), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanDraw, "b"), ir.PushSpanEvent(ir.SpanRecursive, "R"), ir.PopSpanEvent(), ir.PopSpanEvent(),
		},
		Meta: []EventMeta{{}, IntMeta(0, 10, 0), {}, {}, RecursiveMeta(1), {}, {}},
	}
	sibRecLeft := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "a"), ir.PushSpanEvent(ir.SpanRecursive, "R"), ir.PopSpanEvent(), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanDraw, "b"), ir.IntEvent(1), ir.PopSpanEvent(),
		},
		Meta: []EventMeta{{}, RecursiveMeta(1), {}, {}, {}, IntMeta(0, 10, 0), {}},
	}
	if compareShrinkTapes(sibRecRight, sibRecLeft) >= 0 || compareShrinkTapes(sibRecLeft, sibRecRight) <= 0 {
		t.Fatalf("expected sibling with earlier 0-recursive SpanDraw < sibling with earlier 1-recursive SpanDraw")
	}
	// Tier 3 matching PushSpan subtree logicalComp tie-breaker (equal total recCount=0, logicalComp=5,
	// Int(99) > Int(1) ensures event-1 order would flip sign if subtree logicalComp were omitted).
	sibCompSmallLeft := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "a"), ir.IntEvent(99), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanDraw, "b"), ir.IntEvent(1), ir.IntEvent(1), ir.PopSpanEvent(),
		},
		Meta: []EventMeta{{}, IntMeta(0, 100, 0), {}, {}, IntMeta(0, 100, 0), IntMeta(0, 100, 0), {}},
	}
	sibCompBigLeft := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "a"), ir.IntEvent(1), ir.IntEvent(1), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanDraw, "b"), ir.IntEvent(99), ir.PopSpanEvent(),
		},
		Meta: []EventMeta{{}, IntMeta(0, 100, 0), IntMeta(0, 100, 0), {}, {}, IntMeta(0, 100, 0), {}},
	}
	if compareShrinkTapes(sibCompSmallLeft, sibCompBigLeft) >= 0 || compareShrinkTapes(sibCompBigLeft, sibCompSmallLeft) <= 0 {
		t.Fatalf("expected earlier smaller-logicalComp SpanDraw < earlier larger-logicalComp SpanDraw")
	}
	// Tier 3 PushSpan (SpanKind, len(Tag), Tag) precedence & full 10-kind event order chain
	// at identical (recCount=0, logicalComp=1, len=2).
	if compareShrinkTapes(
		bareAlignedTape(ir.PushSpanEvent(ir.SpanDraw, "zz"), ir.PopSpanEvent()),
		bareAlignedTape(ir.PushSpanEvent(ir.SpanBranch, "a"), ir.PopSpanEvent()),
	) >= 0 {
		t.Fatalf("expected PushSpan SpanKind precedence (SpanDraw < SpanBranch) over len(Tag)")
	}
	if compareShrinkTapes(
		bareAlignedTape(ir.PushSpanEvent(ir.SpanDraw, "z"), ir.PopSpanEvent()),
		bareAlignedTape(ir.PushSpanEvent(ir.SpanDraw, "aa"), ir.PopSpanEvent()),
	) >= 0 {
		t.Fatalf("expected PushSpan shortlex len(Tag) precedence (\"z\" < \"aa\")")
	}
	if compareShrinkTapes(
		bareAlignedTape(ir.PushSpanEvent(ir.SpanDraw, "ab"), ir.PopSpanEvent()),
		bareAlignedTape(ir.PushSpanEvent(ir.SpanDraw, "ac"), ir.PopSpanEvent()),
	) >= 0 {
		t.Fatalf("expected PushSpan lexicographic Tag tie-break (\"ab\" < \"ac\")")
	}
	kindChain := []Tape{
		bareAlignedTape(ir.PopSpanEvent(), ir.PushSpanEvent(ir.SpanDraw, "z")),
		bareAlignedTape(ir.PushSpanEvent(ir.SpanDraw, "z"), ir.PopSpanEvent()),
		bareAlignedTape(ir.BoolEvent(true), ir.PopSpanEvent()),
		bareAlignedTape(ir.IntEvent(9), ir.PopSpanEvent()),
		bareAlignedTape(ir.UintEvent(9), ir.PopSpanEvent()),
		bareAlignedTape(ir.Float32Event(9), ir.PopSpanEvent()),
		bareAlignedTape(ir.Float64Event(9), ir.PopSpanEvent()),
		bareAlignedTape(ir.ChoiceEvent(9), ir.PopSpanEvent()),
		bareAlignedTape(ir.BytesEvent([]byte("z")), ir.PopSpanEvent()),
		bareAlignedTape(ir.RunesEvent("z"), ir.PopSpanEvent()),
	}
	for k := 0; k+1 < len(kindChain); k++ {
		if compareShrinkTapes(kindChain[k], kindChain[k+1]) >= 0 {
			t.Fatalf("10-kind event rank chain violated at %d (%v) vs %d (%v)",
				k, kindChain[k].Events[0].Kind, k+1, kindChain[k+1].Events[0].Kind)
		}
	}
	// Positive-side (>= target) tie-breakers for UintMeta & FloatMeta, plus disallowed non-NaN float class==2.
	if compareShrinkTapes(
		Tape{Events: []ir.Event{ir.UintEvent(510)}, Meta: []EventMeta{UintMeta(0, 1000, 500)}},
		Tape{Events: []ir.Event{ir.UintEvent(490)}, Meta: []EventMeta{UintMeta(0, 1000, 500)}},
	) >= 0 {
		t.Fatalf("expected Uint 510 (tgt+10) < 490 (tgt-10) under UintMeta(0, 1000, 500)")
	}
	minNorm64 := math.Float64frombits(uint64(1) << 52)
	if compareShrinkTapes(
		Tape{Events: []ir.Event{ir.Float64Event(minNorm64)}, Meta: []EventMeta{FloatMeta(0, 0, max64Fin)}},
		Tape{Events: []ir.Event{ir.Float64Event(math.Copysign(0, -1))}, Meta: []EventMeta{FloatMeta(0, 0, max64Fin)}},
	) >= 0 {
		t.Fatalf("expected +minNormal (tgtR+1) < -0.0 (tgtR-1) under FloatMeta(0, 0, max64Fin)")
	}
	subnorm64 := math.Float64frombits(1)
	if compareShrinkTapes(
		Tape{Events: []ir.Event{ir.Float64Event(1000.0)}, Meta: []EventMeta{FloatMeta(0, 0, max64Fin)}},
		Tape{Events: []ir.Event{ir.Float64Event(subnorm64)}, Meta: []EventMeta{FloatMeta(0, 0, max64Fin)}},
	) >= 0 {
		t.Fatalf("expected legal 1000.0 < disallowed subnormal under FloatMeta(0, 0, max64Fin)")
	}
	// Legal NaN (class 1 when FloatNaN is enabled) < disallowed subnormal (class 2 when FloatSubnormal is disabled),
	// whereas disallowed subnormal (class 2) < disallowed NaN (class 2, larger mag) when FloatNaN is disabled,
	// and bare Meta orders -Inf < NaN.
	max64NaNNoSub, _ := ir.FloatMaxRank(64, ir.FloatInf|ir.FloatNaN)
	if compareShrinkTapes(
		Tape{Events: []ir.Event{ir.Float64Event(math.NaN())}, Meta: []EventMeta{FloatMeta(ir.FloatInf|ir.FloatNaN, 0, max64NaNNoSub)}},
		Tape{Events: []ir.Event{ir.Float64Event(subnorm64)}, Meta: []EventMeta{FloatMeta(ir.FloatInf|ir.FloatNaN, 0, max64NaNNoSub)}},
	) >= 0 {
		t.Fatalf("expected legal NaN (class 1) < disallowed subnormal (class 2) under FloatMeta(FloatInf|FloatNaN)")
	}
	if compareShrinkTapes(
		Tape{Events: []ir.Event{ir.Float64Event(subnorm64)}, Meta: []EventMeta{FloatMeta(0, 0, max64Fin)}},
		Tape{Events: []ir.Event{ir.Float64Event(math.NaN())}, Meta: []EventMeta{FloatMeta(0, 0, max64Fin)}},
	) >= 0 {
		t.Fatalf("expected disallowed subnormal < disallowed NaN under FloatMeta(0, 0, max64Fin)")
	}
	if compareShrinkTapes(
		bareAlignedTape(ir.Float64Event(math.Inf(-1))),
		bareAlignedTape(ir.Float64Event(math.NaN())),
	) >= 0 {
		t.Fatalf("expected -Inf < NaN under bare EventMeta{}")
	}
	// IEEE-754 +-Inf vs NaN magnitude boundary (32-bit 0x7f800000 and 64-bit 0x7ff0000000000000):
	// legal +Inf stays in class 0 (rank distance N+1, side 0 < -MaxFloat at rank distance N+1, side 1).
	if compareShrinkTapes(
		Tape{Events: []ir.Event{ir.Float32Event(float32(math.Inf(+1)))}, Meta: []EventMeta{FloatMeta(ir.FloatSubnormal|ir.FloatInf|ir.FloatNaN, 0, max32All)}},
		Tape{Events: []ir.Event{ir.Float32Event(-math.MaxFloat32)}, Meta: []EventMeta{FloatMeta(ir.FloatSubnormal|ir.FloatInf|ir.FloatNaN, 0, max32All)}},
	) >= 0 {
		t.Fatalf("expected legal Float32 +Inf < -MaxFloat32 under full-domain FloatMeta")
	}
	if compareShrinkTapes(
		Tape{Events: []ir.Event{ir.Float64Event(math.Inf(+1))}, Meta: []EventMeta{FloatMeta(ir.FloatSubnormal|ir.FloatInf|ir.FloatNaN, 0, max64All)}},
		Tape{Events: []ir.Event{ir.Float64Event(-math.MaxFloat64)}, Meta: []EventMeta{FloatMeta(ir.FloatSubnormal|ir.FloatInf|ir.FloatNaN, 0, max64All)}},
	) >= 0 {
		t.Fatalf("expected legal Float64 +Inf < -MaxFloat64 under full-domain FloatMeta")
	}
	// EvFloat32 and EvFloat64 target-rank width sensitivity across subnormal and bounded non-zero target intervals.
	max32Sub, _ := ir.FloatMaxRank(32, ir.FloatSubnormal)
	f32SubMeta := FloatMeta(ir.FloatSubnormal, 0, max32Sub)
	f32SubChain := []ir.Event{
		ir.Float32Event(float32(math.Copysign(0, -1))),
		ir.Float32Event(-1.0),
		ir.Float32Event(2.0),
		ir.Float32Event(1000.0),
	}
	for k := 0; k+1 < len(f32SubChain); k++ {
		if compareEvents(f32SubChain[k], f32SubChain[k+1], f32SubMeta) >= 0 {
			t.Fatalf("EvFloat32 FloatSubnormal order violated at %d vs %d", k, k+1)
		}
	}
	posLo32, posHi32, _ := ir.Float32RangeBounds(10.0, 20.0, 0)
	f32PosMeta := FloatMeta(0, posLo32, posHi32)
	f32PosChain := []ir.Event{
		ir.Float32Event(10.0),
		ir.Float32Event(15.0),
		ir.Float32Event(20.0),
		ir.Float32Event(1.0),
	}
	for k := 0; k+1 < len(f32PosChain); k++ {
		if compareEvents(f32PosChain[k], f32PosChain[k+1], f32PosMeta) >= 0 {
			t.Fatalf("EvFloat32 [10,20] target order violated at %d vs %d", k, k+1)
		}
	}
	negLo32, negHi32, _ := ir.Float32RangeBounds(-20.0, -10.0, 0)
	f32NegMeta := FloatMeta(0, negLo32, negHi32)
	f32NegChain := []ir.Event{
		ir.Float32Event(-10.0),
		ir.Float32Event(-15.0),
		ir.Float32Event(-20.0),
		ir.Float32Event(-100.0),
	}
	for k := 0; k+1 < len(f32NegChain); k++ {
		if compareEvents(f32NegChain[k], f32NegChain[k+1], f32NegMeta) >= 0 {
			t.Fatalf("EvFloat32 [-20,-10] target order violated at %d vs %d", k, k+1)
		}
	}
	posLo64, posHi64, _ := ir.Float64RangeBounds(10.0, 20.0, 0)
	f64PosMeta := FloatMeta(0, posLo64, posHi64)
	f64PosChain := []ir.Event{
		ir.Float64Event(10.0),
		ir.Float64Event(15.0),
		ir.Float64Event(20.0),
		ir.Float64Event(1.0),
	}
	for k := 0; k+1 < len(f64PosChain); k++ {
		if compareEvents(f64PosChain[k], f64PosChain[k+1], f64PosMeta) >= 0 {
			t.Fatalf("EvFloat64 [10,20] target order violated at %d vs %d", k, k+1)
		}
	}
	// EvBytes & EvRunes short-below-minLen penalty ("aaa" < "a" under minLen=3) and
	// out-of-alphabet penalty (in-alphabet target "z" [idx 0] < out-of-alphabet "\x00" under custom "zyx").
	if compareShrinkTapes(
		Tape{Events: []ir.Event{ir.BytesEvent([]byte("aaa"))}, Meta: []EventMeta{BytesMeta(3, 5, &azByteA)}},
		Tape{Events: []ir.Event{ir.BytesEvent([]byte("a"))}, Meta: []EventMeta{BytesMeta(3, 5, &azByteA)}},
	) >= 0 {
		t.Fatalf("expected legal minLen=3 Bytes \"aaa\" < short out-of-bounds \"a\"")
	}
	if compareShrinkTapes(
		Tape{Events: []ir.Event{ir.RunesEvent("aaa")}, Meta: []EventMeta{RunesMeta(3, 5, &azRuneA)}},
		Tape{Events: []ir.Event{ir.RunesEvent("a")}, Meta: []EventMeta{RunesMeta(3, 5, &azRuneA)}},
	) >= 0 {
		t.Fatalf("expected legal minLen=3 Runes \"aaa\" < short out-of-bounds \"a\"")
	}
	if compareShrinkTapes(
		Tape{Events: []ir.Event{ir.BytesEvent([]byte("z"))}, Meta: []EventMeta{BytesMeta(1, 1, &revByteA)}},
		Tape{Events: []ir.Event{ir.BytesEvent([]byte{0})}, Meta: []EventMeta{BytesMeta(1, 1, &revByteA)}},
	) >= 0 {
		t.Fatalf("expected in-alphabet target Bytes \"z\" < out-of-alphabet \"\\x00\" under CustomByteAlphabet(\"zyx\")")
	}
	if compareShrinkTapes(
		Tape{Events: []ir.Event{ir.RunesEvent("z")}, Meta: []EventMeta{RunesMeta(1, 1, &revRuneA)}},
		Tape{Events: []ir.Event{ir.RunesEvent("\x00")}, Meta: []EventMeta{RunesMeta(1, 1, &revRuneA)}},
	) >= 0 {
		t.Fatalf("expected in-alphabet target Runes \"z\" < out-of-alphabet \"\\x00\" under CustomRuneAlphabet(\"zyx\")")
	}
	if compareShrinkTapes(
		bareAlignedTape(ir.PushSpanEvent(ir.SpanDraw, "x")),
		bareAlignedTape(ir.PushSpanEvent(ir.SpanDraw, "x"), ir.PopSpanEvent()),
	) >= 0 {
		t.Fatalf("expected shorter raw event length to win Tier 4 tie")
	}
	if compareShrinkTapes(bareAlignedTape(ir.Float64Event(-1.0)), bareAlignedTape(ir.Float64Event(1000.0))) >= 0 {
		t.Fatalf("expected -1.0 < 1000.0")
	}
	if compareShrinkTapes(
		Tape{Events: []ir.Event{ir.Float64Event(math.Inf(-1))}, Meta: []EventMeta{FloatMeta(ir.FloatSubnormal|ir.FloatInf|ir.FloatNaN, 0, max64All)}},
		Tape{Events: []ir.Event{ir.Float64Event(math.NaN())}, Meta: []EventMeta{FloatMeta(ir.FloatSubnormal|ir.FloatInf|ir.FloatNaN, 0, max64All)}},
	) >= 0 {
		t.Fatalf("expected -Inf < NaN")
	}
	if compareShrinkTapes(bareAlignedTape(ir.RunesEvent("a")), bareAlignedTape(ir.RunesEvent("\x00"))) >= 0 {
		t.Fatalf("expected \"a\" < \"\\x00\" under default UTF8Alphabet")
	}
	if compareShrinkTapes(
		Tape{Events: []ir.Event{ir.IntEvent(500)}, Meta: []EventMeta{IntMeta(0, 1000, 500)}},
		Tape{Events: []ir.Event{ir.IntEvent(399)}, Meta: []EventMeta{IntMeta(0, 1000, 500)}},
	) >= 0 {
		t.Fatalf("expected 500 < 399 under ShrinkTo(500)")
	}
	if compareShrinkTapes(
		Tape{Events: []ir.Event{ir.IntEvent(15)}, Meta: []EventMeta{IntMeta(0, 100, 0)}},
		Tape{Events: []ir.Event{ir.IntEvent(10)}, Meta: []EventMeta{IntMeta(0, 100, 0)}},
	) <= 0 {
		t.Fatalf("expected 15 > 10 under IntMeta(0, 100, 0)")
	}
}

func TestSubsliceAndLehmerBijectionLaws(t *testing.T) {
	// Exhaustive 2^n bijection check for EncodeSubsliceSpan <-> DecodeSubsliceIndices (n=1..5).
	for n := 1; n <= 5; n++ {
		for minL := 0; minL <= n; minL++ {
			for maxL := minL; maxL <= n; maxL++ {
				meta := SubsliceMeta(n, minL, maxL)
				for mask := 0; mask < (1 << n); mask++ {
					var idxs []int
					for i := range n {
						if (mask & (1 << i)) != 0 {
							idxs = append(idxs, i)
						}
					}
					if len(idxs) < minL || len(idxs) > maxL {
						continue
					}
					evs, metas := EncodeSubsliceSpan("", meta, idxs, true)
					if len(evs) != len(metas) {
						t.Fatalf("EncodeSubsliceSpan meta len mismatch: %d vs %d", len(evs), len(metas))
					}
					if cap(evs) != len(evs) || cap(metas) != len(metas) {
						t.Fatalf("EncodeSubsliceSpan over-allocated n=%d [%d,%d] idxs=%v: cap=(%d,%d) len=(%d,%d)",
							n, minL, maxL, idxs, cap(evs), cap(metas), len(evs), len(metas))
					}
					nodes, bal := ir.BuildSpanTree(evs)
					if !bal || len(nodes) != 2 {
						t.Fatalf("EncodeSubsliceSpan produced unbalanced tree for n=%d idxs=%v", n, idxs)
					}
					got, ok := DecodeSubsliceIndices(evs, nodes[1], meta)
					if !ok || !slices.Equal(got, idxs) {
						t.Fatalf("Subslice bijection failed n=%d [%d,%d]: want %v, got (%v,%v)", n, minL, maxL, idxs, got, ok)
					}
				}
			}
		}
	}
	// Large-subN tight-allocation law: encoding a tiny prefix subset over subN=100_000
	// allocates strictly O(coins) events rather than O(subN).
	largeMeta := SubsliceMeta(100_000, 0, 10)
	for _, tc := range []struct {
		idxs    []int
		wantLen int
	}{
		{nil, 3},
		{[]int{0, 1}, 5},
		{[]int{99_998, 99_999}, 100_001},
	} {
		evs, metas := EncodeSubsliceSpan("", largeMeta, tc.idxs, true)
		if len(evs) != tc.wantLen || cap(evs) != tc.wantLen || cap(metas) != tc.wantLen {
			t.Fatalf("EncodeSubsliceSpan(subN=100000, %v) len/cap=(%d/%d,%d), want %d",
				tc.idxs, len(evs), cap(evs), cap(metas), tc.wantLen)
		}
	}

	// Exhaustive combinadic rank-bijection law for removeIndexAt and insertUnselectedAt (n=1..6):
	// 1) insertUnselectedAt(idxs, r) for r in [0, n-k) bijects onto [0, n) \ idxs,
	// 2) single-element replacement r in [0, n-k) (skipping idxs[j]-j) bijects onto [0, n) \ idxs,
	// 3) early-gap rank r in [0, idxs[j-1]-(j-1)) for j >= 1 bijects onto unselected indices < idxs[j-1].
	for n := 1; n <= 6; n++ {
		for mask := 0; mask < (1 << n); mask++ {
			var idxs []int
			var wantUnsel []int
			for i := range n {
				if (mask & (1 << i)) != 0 {
					idxs = append(idxs, i)
				} else {
					wantUnsel = append(wantUnsel, i)
				}
			}
			k := len(idxs)
			gotAdd := make([]int, 0, n-k)
			for r := range n - k {
				ins := insertUnselectedAt(idxs, r)
				if len(ins) != k+1 {
					t.Fatalf("insertUnselectedAt(%v, %d) len=%d, want %d", idxs, r, len(ins), k+1)
				}
				for p := range ins {
					if ins[p] < 0 || ins[p] >= n || (p > 0 && ins[p] <= ins[p-1]) {
						t.Fatalf("insertUnselectedAt(%v, %d) out-of-bounds/unsorted: %v (n=%d)", idxs, r, ins, n)
					}
				}
				for _, u := range ins {
					if !slices.Contains(idxs, u) {
						gotAdd = append(gotAdd, u)
					}
				}
			}
			if !slices.Equal(gotAdd, wantUnsel) {
				t.Fatalf("insertUnselectedAt(%v) added %v, want %v", idxs, gotAdd, wantUnsel)
			}

			for j := range k {
				others := removeIndexAt(idxs, j)
				if len(others) != k-1 || slices.Contains(others, idxs[j]) {
					t.Fatalf("removeIndexAt(%v, %d) = %v", idxs, j, others)
				}
				gotRepl := make([]int, 0, n-k)
				for rawR := range n - k {
					r := rawR
					if r >= idxs[j]-j {
						r++
					}
					repl := insertUnselectedAt(others, r)
					if len(repl) != k || slices.Equal(repl, idxs) {
						t.Fatalf("replacement(%v, j=%d, rawR=%d) = %v", idxs, j, rawR, repl)
					}
					for p := range repl {
						if repl[p] < 0 || repl[p] >= n || (p > 0 && repl[p] <= repl[p-1]) {
							t.Fatalf("replacement(%v, j=%d, rawR=%d) out-of-bounds/unsorted: %v (n=%d)", idxs, j, rawR, repl, n)
						}
					}
					for _, u := range repl {
						if !slices.Contains(others, u) {
							gotRepl = append(gotRepl, u)
						}
					}
				}
				if !slices.Equal(gotRepl, wantUnsel) {
					t.Fatalf("replacement(%v, j=%d) covered %v, want %v", idxs, j, gotRepl, wantUnsel)
				}

				if j >= 1 {
					early := idxs[j-1] - (j - 1)
					var wantEarly []int
					for _, u := range wantUnsel {
						if u < idxs[j-1] {
							wantEarly = append(wantEarly, u)
						}
					}
					gotEarly := make([]int, 0, max(0, early))
					for r := range early {
						cand := insertUnselectedAt(others, r)
						for p := range cand {
							if cand[p] < 0 || cand[p] >= n || (p > 0 && cand[p] <= cand[p-1]) {
								t.Fatalf("early-jump(%v, j=%d, r=%d) out-of-bounds/unsorted: %v (n=%d)", idxs, j, r, cand, n)
							}
						}
						for _, u := range cand {
							if !slices.Contains(others, u) {
								gotEarly = append(gotEarly, u)
							}
						}
					}
					if !slices.Equal(gotEarly, wantEarly) {
						t.Fatalf("early-jump(%v, j=%d) covered %v, want %v", idxs, j, gotEarly, wantEarly)
					}
				}
			}
		}
	}

	// Exhaustive n! bijection check for DecodeLehmer <-> EncodeLehmer (n=1..5) + inversion law.
	if got := EncodeLehmer([]int{0}); got != nil {
		t.Fatalf("EncodeLehmer(len=1) = %v, want nil", got)
	}
	for n := 2; n <= 5; n++ {
		base := make([]int, n)
		for i := range n {
			base[i] = i
		}
		var perms [][]int
		var gen func(k int)
		gen = func(k int) {
			if k == n {
				perms = append(perms, slices.Clone(base))
				return
			}
			for i := k; i < n; i++ {
				base[k], base[i] = base[i], base[k]
				gen(k + 1)
				base[k], base[i] = base[i], base[k]
			}
		}
		gen(0)
		for _, p := range perms {
			d := EncodeLehmer(p)
			if len(d) != n-1 {
				t.Fatalf("EncodeLehmer(%v) len=%d, want %d", p, len(d), n-1)
			}
			got := DecodeLehmer(d)
			if !slices.Equal(got, p) {
				t.Fatalf("Lehmer bijection failed: p=%v d=%v got=%v", p, d, got)
			}
			invSum := 0
			for _, x := range d {
				invSum += x
			}
			for i := 0; i+1 < n; i++ {
				nextD := 0
				if i+1 < len(d) {
					nextD = d[i+1]
				}
				if (p[i] > p[i+1]) != (d[i] > nextD) {
					t.Fatalf("Lehmer inversion predicate mismatch on %v at %d: p=(%d,%d) d=(%d,%d)",
						p, i, p[i], p[i+1], d[i], nextD)
				}
				if p[i] > p[i+1] {
					swapped := slices.Clone(p)
					swapped[i], swapped[i+1] = swapped[i+1], swapped[i]
					d2 := EncodeLehmer(swapped)
					dFast := slices.Clone(d)
					dFast[i] = nextD
					if i+1 < len(d) {
						dFast[i+1] = d[i] - 1
					}
					if !slices.Equal(dFast, d2) {
						t.Fatalf("O(1) Lehmer adjacent swap mismatch on %v at %d: got %v, want %v", p, i, dFast, d2)
					}
					inv2 := 0
					for _, x := range d2 {
						inv2 += x
					}
					if inv2 != invSum-1 {
						t.Fatalf("adjacent inversion swap on %v gave inv %d, want %d", p, inv2, invSum-1)
					}
				}
			}
		}
	}
	if got := DecodeLehmer([]int{-5, 99}); !slices.Equal(got, []int{0, 2, 1}) {
		t.Fatalf("DecodeLehmer clamping = %v, want [0 2 1]", got)
	}

	// Exhaustive partial-Lehmer bijection check across all 0 <= k <= n <= 6
	// for EncodePartialLehmer <-> DecodePartialLehmer and EncodePermSliceSpan <-> DecodePermSliceIndices,
	// including n == 0, n == 1, k == 0, k == n vs k == n-1 both emitting n-1 digits,
	// out-of-range digit clamping, and compareShrinkTapes strict decrease across all PermSlice moves.
	if got := DecodePartialLehmer(0, 0, []int{1}); len(got) != 0 || got == nil {
		t.Fatalf("DecodePartialLehmer(0, 0) = %#v, want empty non-nil slice", got)
	}
	if got := DecodePartialLehmer(-2, 1, []int{0}); len(got) != 0 || got == nil {
		t.Fatalf("DecodePartialLehmer(-2, 1) = %#v, want empty non-nil slice", got)
	}
	if got := DecodePartialLehmer(4, 0, []int{2}); len(got) != 0 || got == nil {
		t.Fatalf("DecodePartialLehmer(4, 0) = %#v, want empty non-nil slice", got)
	}
	if got := DecodePartialLehmer(3, -1, []int{1}); len(got) != 0 || got == nil {
		t.Fatalf("DecodePartialLehmer(3, -1) = %#v, want empty non-nil slice", got)
	}
	if got := DecodePartialLehmer(3, 9, []int{2, 1, 99}); !slices.Equal(got, []int{2, 1, 0}) {
		t.Fatalf("DecodePartialLehmer(3, 9) clamp = %v, want [2 1 0]", got)
	}
	if got := DecodePartialLehmer(4, 3, []int{-7, 99}); !slices.Equal(got, []int{0, 3, 1}) {
		t.Fatalf("DecodePartialLehmer(4, 3, [-7, 99]) = %v, want [0 3 1]", got)
	}
	if got := EncodePartialLehmer(0, nil); got != nil {
		t.Fatalf("EncodePartialLehmer(0, nil) = %v, want nil", got)
	}
	if got := EncodePartialLehmer(1, []int{0}); got != nil {
		t.Fatalf("EncodePartialLehmer(1, [0]) = %v, want nil", got)
	}
	if got := EncodePartialLehmer(5, nil); got != nil {
		t.Fatalf("EncodePartialLehmer(5, nil) = %v, want nil", got)
	}

	for n := 0; n <= 6; n++ {
		used := make([]bool, n)
		cur := make([]int, 0, n)
		for k := 0; k <= n; k++ {
			var seqs [][]int
			var enumK func()
			enumK = func() {
				if len(cur) == k {
					seqs = append(seqs, slices.Clone(cur))
					return
				}
				for v := range n {
					if !used[v] {
						used[v] = true
						cur = append(cur, v)
						enumK()
						cur = cur[:len(cur)-1]
						used[v] = false
					}
				}
			}
			enumK()

			wantDigits := min(k, max(0, n-1))
			seenDigitTuples := make(map[[5]int]struct{}, len(seqs))
			for _, seq := range seqs {
				d := EncodePartialLehmer(n, seq)
				if len(d) != wantDigits {
					t.Fatalf("EncodePartialLehmer(n=%d, seq=%v) len=%d, want %d", n, seq, len(d), wantDigits)
				}
				var key [5]int
				for i, di := range d {
					if di < 0 || di > n-1-i {
						t.Fatalf("EncodePartialLehmer(n=%d, seq=%v) digit[%d]=%d outside [0, %d]",
							n, seq, i, di, n-1-i)
					}
					key[i] = di
				}
				if _, dup := seenDigitTuples[key]; dup {
					t.Fatalf("EncodePartialLehmer(n=%d, k=%d) duplicate digit tuple %v for %v", n, k, d, seq)
				}
				seenDigitTuples[key] = struct{}{}

				dec := DecodePartialLehmer(n, k, d)
				if !slices.Equal(dec, seq) {
					t.Fatalf("PartialLehmer bijection failed n=%d k=%d: seq=%v d=%v dec=%v", n, k, seq, d, dec)
				}
				if k == n && n >= 1 {
					if !slices.Equal(EncodeLehmer(seq), d) || !slices.Equal(DecodeLehmer(d), seq) {
						t.Fatalf("full Lehmer delegation mismatch on n=%d seq=%v", n, seq)
					}
				}
			}

			if n == 0 {
				continue
			}
			// Span bijection and comparator monotonicity for fixed [k, k] and variable [0, n] bounds.
			for _, bounds := range [][2]int{{k, k}, {0, n}} {
				minL, maxL := bounds[0], bounds[1]
				meta := PermSliceMeta(n, minL, maxL)
				for _, seq := range seqs {
					evs, metas := EncodePermSliceSpan("ps", meta, seq, true)
					if len(evs) != len(metas) || cap(evs) != len(evs) || cap(metas) != len(metas) {
						t.Fatalf("EncodePermSliceSpan(n=%d [%d,%d] %v) len/cap=(%d/%d, %d/%d)",
							n, minL, maxL, seq, len(evs), cap(evs), len(metas), cap(metas))
					}
					dPos := 1
					if minL < maxL {
						if mn, mx, tg, okM := intMetaBounds(metas[1]); !okM || mn != int64(minL) || mx != int64(maxL) || tg != int64(minL) {
							t.Fatalf("EncodePermSliceSpan length IntMeta = (%d,%d,%d,%v), want (%d,%d,%d,true)",
								mn, mx, tg, okM, minL, maxL, minL)
						}
						dPos = 2
					}
					for di := range wantDigits {
						if mn, mx, tg, okM := intMetaBounds(metas[dPos+di]); !okM || mn != 0 || mx != int64(n-1-di) || tg != 0 {
							t.Fatalf("EncodePermSliceSpan digit[%d] IntMeta = (%d,%d,%d,%v), want (0,%d,0,true)",
								di, mn, mx, tg, okM, n-1-di)
						}
					}
					evsBare, metasBare := EncodePermSliceSpan("ps", meta, seq, false)
					if metasBare != nil || !ir.EqualEvents(evsBare, evs) {
						t.Fatalf("EncodePermSliceSpan withMeta=false mismatch")
					}
					nodes, bal := ir.BuildSpanTree(evs)
					if !bal || len(nodes) != 2 {
						t.Fatalf("EncodePermSliceSpan unbalanced for n=%d seq=%v", n, seq)
					}
					got, ok := DecodePermSliceIndices(evs, nodes[1], meta)
					if !ok || !slices.Equal(got, seq) {
						t.Fatalf("PermSlice span bijection failed n=%d [%d,%d]: want %v, got (%v, %v)",
							n, minL, maxL, seq, got, ok)
					}

					// Verify shrink-comparator monotonicity for n <= 4 across length drops, unused pool
					// replacements, and adjacent inversion swaps (including k = n -> n - 1).
					if n <= 4 {
						baseTape := Tape{Events: evs, Meta: metas}
						if minL < maxL && k > minL {
							shorterEv, shorterMe := EncodePermSliceSpan("ps", meta, seq[:k-1], true)
							if cmp := compareShrinkTapes(Tape{Events: shorterEv, Meta: shorterMe}, baseTape); cmp >= 0 {
								t.Fatalf("PermSlice length drop %v -> %v did not decrease compareShrinkTapes: %d",
									seq, seq[:k-1], cmp)
							}
						}
						for j := range k {
							for u := 0; u < seq[j]; u++ {
								if slices.Contains(seq, u) {
									continue
								}
								repl := slices.Clone(seq)
								repl[j] = u
								rEv, rMe := EncodePermSliceSpan("ps", meta, repl, true)
								if cmp := compareShrinkTapes(Tape{Events: rEv, Meta: rMe}, baseTape); cmp >= 0 {
									t.Fatalf("PermSlice smaller pool replacement %v -> %v did not decrease compareShrinkTapes: %d",
										seq, repl, cmp)
								}
							}
							if j+1 < k && seq[j] > seq[j+1] {
								sw := slices.Clone(seq)
								sw[j], sw[j+1] = sw[j+1], sw[j]
								sEv, sMe := EncodePermSliceSpan("ps", meta, sw, true)
								if cmp := compareShrinkTapes(Tape{Events: sEv, Meta: sMe}, baseTape); cmp >= 0 {
									t.Fatalf("PermSlice inversion swap %v -> %v did not decrease compareShrinkTapes: %d",
										seq, sw, cmp)
								}
							}
						}
					}
				}
			}
		}
	}

	// Large-permN O(k) allocation law: PermSliceMeta(math.MaxInt, 0, 2) encodes and decodes
	// in O(k) events and memory without materializing an O(permN) pool slice.
	largePermMeta := PermSliceMeta(math.MaxInt, 0, 2)
	lpEvs, lpMetas := EncodePermSliceSpan("", largePermMeta, []int{100_000, 42}, true)
	if len(lpEvs) != 5 || cap(lpEvs) != 5 || cap(lpMetas) != 5 {
		t.Fatalf("EncodePermSliceSpan(permN=math.MaxInt, [100000, 42]) len/cap=(%d/%d, %d)",
			len(lpEvs), cap(lpEvs), cap(lpMetas))
	}
	lpNodes, _ := ir.BuildSpanTree(lpEvs)
	if gotLP, okLP := DecodePermSliceIndices(lpEvs, lpNodes[1], largePermMeta); !okLP || !slices.Equal(gotLP, []int{100_000, 42}) {
		t.Fatalf("DecodePermSliceIndices(permN=math.MaxInt) = (%v, %v), want ([100000 42], true)", gotLP, okLP)
	}
}

func TestShrinkVisitedCacheDeterminismAndIdempotencyLaw(t *testing.T) {
	initial := Tape{
		Events: []ir.Event{ir.IntEvent(1000), ir.IntEvent(1000), ir.BoolEvent(true)},
		Meta: []EventMeta{
			IntMeta(0, 2000, 0),
			IntMeta(0, 2000, 0),
			{},
		},
	}

	makeEval := func(seen map[[sha256.Size]byte]int) func(Tape) EvalResult {
		return func(cand Tape) EvalResult {
			dig := cand.Digest()
			seen[dig]++
			if seen[dig] > 1 {
				t.Fatalf("Shrink evaluated duplicate candidate digest %x", dig)
			}
			c := NewReplayCursor(cand.Events)
			a := c.Int(0, 2000, 0)
			b := c.Int(0, 2000, 0)
			flag := c.Bool()
			if a+b >= 150 && flag {
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: []ir.Event{ir.IntEvent(a), ir.IntEvent(b), ir.BoolEvent(flag)},
						Meta:   slices.Clone(initial.Meta),
					},
				}
			}
			return EvalResult{}
		}
	}

	seen1 := make(map[[sha256.Size]byte]int)
	res1 := checkedShrinkOpts(t, initial, Config{Budget: 500}, shrinkAuditOpts{nonCausalOrStateful: true}, makeEval(seen1))
	seen2 := make(map[[sha256.Size]byte]int)
	res2 := checkedShrinkOpts(t, initial, Config{Budget: 500}, shrinkAuditOpts{nonCausalOrStateful: true}, makeEval(seen2))

	if res1.Trials != res2.Trials || res1.Best.Digest() != res2.Best.Digest() {
		t.Fatalf("Shrink non-deterministic: (%d,%x) vs (%d,%x)", res1.Trials, res1.Best.Digest(), res2.Trials, res2.Best.Digest())
	}
	if res1.Trials > 500 || res1.Trials != len(seen1) {
		t.Fatalf("Trials=%d vs distinct evals=%d", res1.Trials, len(seen1))
	}
	if res1.Best.Events[0].IntVal != 0 || res1.Best.Events[1].IntVal != 150 || !res1.Best.Events[2].BoolVal {
		t.Fatalf("did not minimize to (0, 150, true): got (%d, %d, %v)",
			res1.Best.Events[0].IntVal, res1.Best.Events[1].IntVal, res1.Best.Events[2].BoolVal)
	}

	// Fixpoint idempotency via full stateless checkedShrink.
	statelessEval := func(cand Tape) EvalResult {
		c := NewReplayCursor(cand.Events)
		a := c.Int(0, 2000, 0)
		b := c.Int(0, 2000, 0)
		flag := c.Bool()
		if a+b >= 150 && flag {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.IntEvent(a), ir.IntEvent(b), ir.BoolEvent(flag)},
					Meta:   slices.Clone(initial.Meta),
				},
			}
		}
		return EvalResult{}
	}
	res3 := checkedShrink(t, res1.Best, Config{Budget: 500}, statelessEval)
	if res3.Best.Digest() != res1.Best.Digest() {
		t.Fatalf("fixpoint not idempotent: %v -> %v", res1.Best.Events, res3.Best.Events)
	}

	// Tight budget stops strictly at Budget.
	seenTight := make(map[[sha256.Size]byte]int)
	resTight := checkedShrinkOpts(t, initial, Config{Budget: 3}, shrinkAuditOpts{nonCausalOrStateful: true}, makeEval(seenTight))
	if resTight.Trials != 3 {
		t.Fatalf("tight budget Trials=%d, want 3", resTight.Trials)
	}

	// Canonical re-record snap-back law: if eval accepts cand=[0,true] but snaps Recorded back
	// to best=[10,true], tryCand MUST return false so shrinkIntAt(0) immediately continues binary
	// search to [5,true] on trial 2 rather than falsely exiting early and burning trial 2 on Bool!
	snapRes := checkedShrinkOpts(t,
		Tape{
			Events: []ir.Event{ir.IntEvent(10), ir.BoolEvent(true)},
			Meta:   []EventMeta{IntMeta(0, 20, 0), {}},
		},
		Config{Budget: 2},
		shrinkAuditOpts{nonCausalOrStateful: true},
		func(cand Tape) EvalResult {
			a, b := cand.Events[0].IntVal, cand.Events[1].BoolVal
			if a == 0 && b {
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: []ir.Event{ir.IntEvent(10), ir.BoolEvent(true)},
						Meta:   []EventMeta{IntMeta(0, 20, 0), {}},
					},
				}
			}
			if a >= 5 && b {
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: []ir.Event{ir.IntEvent(a), ir.BoolEvent(b)},
						Meta:   []EventMeta{IntMeta(0, 20, 0), {}},
					},
				}
			}
			return EvalResult{}
		},
	)
	if snapRes.Best.Events[0].IntVal != 5 {
		t.Fatalf("snap-back caused premature exit from shrinkIntAt: got %d, want 5", snapRes.Best.Events[0].IntVal)
	}

	// Replay-cycle rejection law: after advancing 10 -> 5, if a later candidate replays
	// to an earlier superseded tape (10) already in acceptedIncumbents, tryCand MUST reject it
	// so shrinking never oscillates or regresses back to a superseded state.
	cycRes := checkedShrinkOpts(t,
		Tape{
			Events: []ir.Event{ir.IntEvent(10)},
			Meta:   []EventMeta{IntMeta(0, 20, 0)},
		},
		Config{Budget: 20},
		shrinkAuditOpts{nonCausalOrStateful: true},
		func(cand Tape) EvalResult {
			v := cand.Events[0].IntVal
			if v == 5 {
				return EvalResult{
					Accepted: true,
					Recorded: Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}},
				}
			}
			if v == 2 {
				return EvalResult{
					Accepted: true,
					Recorded: Tape{Events: []ir.Event{ir.IntEvent(10)}, Meta: []EventMeta{IntMeta(0, 20, 0)}},
				}
			}
			return EvalResult{}
		},
	)
	if cycRes.Best.Events[0].IntVal != 5 {
		t.Fatalf("replay-cycle regressed best from 5 to %d", cycRes.Best.Events[0].IntVal)
	}

	// Normalized Recorded-digest cycle cache: once cand=5 replays to Recorded=7 and later advances
	// to 4, another candidate replaying back to 7 MUST be rejected!
	recCycRes := checkedShrinkOpts(t,
		Tape{
			Events: []ir.Event{ir.IntEvent(10)},
			Meta:   []EventMeta{IntMeta(0, 20, 0)},
		},
		Config{Budget: 20},
		shrinkAuditOpts{nonCausalOrStateful: true},
		func(cand Tape) EvalResult {
			v := cand.Events[0].IntVal
			switch v {
			case 5:
				return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.IntEvent(7)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}}
			case 2:
				return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.IntEvent(4)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}}
			case 1:
				return EvalResult{Accepted: true, Recorded: Tape{Events: []ir.Event{ir.IntEvent(7)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}}
			}
			return EvalResult{}
		},
	)
	if recCycRes.Best.Events[0].IntVal != 4 {
		t.Fatalf("Recorded-digest visited cache regressed best from 4 to %d", recCycRes.Best.Events[0].IntVal)
	}

	// Memoized visited-cache later-incumbent promotion & defensive-clone ownership law:
	// Against B0=[6, 7] (targets [4, 5]), cand C=[5, 7] is evaluated once, returning Recorded R=[1, 7]
	// (dist(1, 4)=3 > dist(6, 4)=2 -> rejected against B0, memoized in s.visited). Later B1=[6, 6]
	// mutates the caller's scratch Recorded slice in place and commits with targets [0, 7], and
	// paired-delta re-proposes C=[5, 7] (< B1 under target 0), promoting an uncorrupted R=[1, 7]
	// directly from the memoized cache with ZERO duplicate eval invocations!
	memoSeed, eval57Calls, memoEval := buildMemoPromotionFixture(4, true, nil)
	memoRes := checkedShrinkOpts(t,
		memoSeed,
		Config{Budget: 40},
		shrinkAuditOpts{nonCausalOrStateful: true},
		memoEval,
	)
	if *eval57Calls != 1 || memoRes.Best.Events[0].IntVal != 1 || memoRes.Best.Events[1].IntVal != 7 {
		t.Fatalf("memoized visited-cache promotion: calls(5,7)=%d best=(%d,%d), want calls=1 best=(1,7)",
			*eval57Calls, memoRes.Best.Events[0].IntVal, memoRes.Best.Events[1].IntVal)
	}

	// Discard-taint non-regression, permanent tightening, and OnAccept committed-only callback law:
	// 1) Mismatched taint ("filter@b") is rejected while discard-tainted ("filter@a").
	// 2) A non-discarded evaluation whose diverged Recorded fails compareShrinkTapes MUST NOT
	//    prematurely tighten s.discarded (so subsequent matching-taint shrinks still commit!).
	// 3) Once a valid non-discarded candidate commits, s.discarded tightens permanently to false
	//    and all subsequent discard-tainted candidates are rejected without firing OnAccept.
	var onAcceptVals []int64
	discRes := checkedShrink(t,
		Tape{
			Events: []ir.Event{ir.IntEvent(20)},
			Meta:   []EventMeta{IntMeta(0, 30, 0)},
		},
		Config{
			Budget:              40,
			InitialDiscarded:    true,
			InitialDiscardTaint: "filter@a:10",
			OnAccept: func(best Tape) {
				onAcceptVals = append(onAcceptVals, best.Events[0].IntVal)
				best.Events[0].IntVal = 999
			},
		},
		func(cand Tape) EvalResult {
			v := cand.Events[0].IntVal
			switch {
			case v == 0:
				// Non-discarded, but diverged Recorded [25] > incumbent [20] -> rejected!
				return EvalResult{
					Accepted:  true,
					Discarded: false,
					Recorded:  Tape{Events: []ir.Event{ir.IntEvent(25)}, Meta: []EventMeta{IntMeta(0, 30, 0)}},
				}
			case v >= 17:
				return EvalResult{Accepted: true, Recorded: cand, Discarded: true, DiscardTaint: "filter@a:10"}
			case v == 15:
				return EvalResult{Accepted: true, Recorded: cand, Discarded: true, DiscardTaint: "filter@b:99"}
			case v == 16:
				return EvalResult{Accepted: true, Recorded: cand, Discarded: false}
			case v == 13:
				// Discard-tainted below 16 MUST be rejected once tightened at 16!
				return EvalResult{Accepted: true, Recorded: cand, Discarded: true, DiscardTaint: "filter@a:10"}
			default:
				return EvalResult{}
			}
		},
	)
	if discRes.Discarded || discRes.DiscardTaint != "" || discRes.Best.Events[0].IntVal != 16 {
		t.Fatalf("discard-taint tightening law got (disc=%v, taint=%q, val=%d), want (false, \"\", 16)",
			discRes.Discarded, discRes.DiscardTaint, discRes.Best.Events[0].IntVal)
	}
	if len(onAcceptVals) == 0 || onAcceptVals[len(onAcceptVals)-1] != 16 {
		t.Fatalf("OnAccept committed sequence = %v, want non-empty ending in 16", onAcceptVals)
	}
	for _, v := range onAcceptVals {
		if v < 16 || v >= 20 {
			t.Fatalf("OnAccept fired on rejected or unshrunk candidate %d (seq=%v)", v, onAcceptVals)
		}
	}

	// bestDigest update skips redundant pairwise fallback after a 3-element equal group already shrunk
	// (members spaced beyond pairedDeltaWindow so only pairwise fallback can propose (0, 0, 1)).
	evs3 := make([]ir.Event, 17)
	meta3 := make([]EventMeta, 17)
	for i := range 17 {
		evs3[i] = ir.IntEvent(0)
		meta3[i] = IntMeta(0, 10, 0)
	}
	evs3[0], evs3[8], evs3[16] = ir.IntEvent(2), ir.IntEvent(2), ir.IntEvent(2)
	res3Eq := checkedShrink(t,
		Tape{Events: evs3, Meta: meta3},
		Config{Budget: 6},
		func(cand Tape) EvalResult {
			a, b, c := cand.Events[0].IntVal, cand.Events[8].IntVal, cand.Events[16].IntVal
			if a == 0 && b == 0 && c == 1 {
				t.Fatalf("pairwise fallback ran on same pass after full 3-way group already improved bestDigest")
			}
			return EvalResult{Accepted: a == b && b == c && a >= 1}
		},
	)
	if res3Eq.Best.Events[0].IntVal != 1 {
		t.Fatalf("3-way equal group got %d, want 1", res3Eq.Best.Events[0].IntVal)
	}

	// Non-discarded taint normalization law (Config.InitialDiscarded == false and EvalResult.Discarded == false
	// MUST normalize Result.DiscardTaint to "") + direct exported Shrink verification.
	staleZero := Shrink(
		Tape{Events: []ir.Event{ir.IntEvent(9)}, Meta: []EventMeta{IntMeta(0, 10, 0)}},
		Config{Budget: 0, InitialDiscarded: false, InitialDiscardTaint: "stale@zero"},
		nil,
	)
	if staleZero.Discarded || staleZero.DiscardTaint != "" || len(staleZero.Best.Events) != 1 || staleZero.Best.Events[0].IntVal != 9 {
		t.Fatalf("Shrink(Budget=0, !InitialDiscarded) = %+v, want clean Best=9 with empty taint", staleZero)
	}
	stalePos := Shrink(
		Tape{Events: []ir.Event{ir.IntEvent(9)}, Meta: []EventMeta{IntMeta(0, 10, 0)}},
		Config{Budget: 10, InitialDiscarded: false, InitialDiscardTaint: "stale@pos"},
		func(Tape) EvalResult { return EvalResult{} },
	)
	if stalePos.Discarded || stalePos.DiscardTaint != "" || stalePos.Best.Events[0].IntVal != 9 {
		t.Fatalf("Shrink(Budget=10, !InitialDiscarded) = %+v, want clean Best=9 with empty taint", stalePos)
	}
	staleCommit := checkedShrink(t,
		Tape{Events: []ir.Event{ir.IntEvent(9)}, Meta: []EventMeta{IntMeta(0, 10, 0)}},
		Config{Budget: 10, InitialDiscarded: true, InitialDiscardTaint: "filter@a:1"},
		func(cand Tape) EvalResult {
			if cand.Events[0].IntVal >= 5 {
				return EvalResult{
					Accepted:     true,
					Recorded:     cand,
					Discarded:    false,
					DiscardTaint: "stale-on-nondiscarded",
				}
			}
			return EvalResult{}
		},
	)
	if staleCommit.Discarded || staleCommit.DiscardTaint != "" || staleCommit.Best.Events[0].IntVal != 5 {
		t.Fatalf("non-discarded commit retained stale taint: %+v", staleCommit)
	}

	// Deep-copy ownership isolation law across initial, eval(cand), omitted Recorded, memoized
	// visited[dig].Recorded cache hits, and Result.Best:
	// 1) Mutating initial after Shrink starts, mutating cand inside eval (when omitting Recorded),
	//    and mutating a shared scratch Recorded buffer after evaluation MUST NOT corrupt incumbents
	//    or memoized visited-cache promotions.
	azB := ir.ByteRangeAlphabet('a', 'z')
	ownInit := Tape{
		Events: []ir.Event{ir.IntEvent(6), ir.IntEvent(7), ir.BytesEvent([]byte("zz"))},
		Meta:   []EventMeta{IntMeta(0, 20, 4), IntMeta(0, 20, 5), BytesMeta(2, 2, &azB)},
	}
	scratchBytes := []byte("aa")
	scratchRec := Tape{
		Events: []ir.Event{ir.IntEvent(1), ir.IntEvent(7), ir.BytesEvent(scratchBytes)},
		Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 7), BytesMeta(2, 2, &azB)},
	}
	ownRes := Shrink(ownInit, Config{Budget: 60}, func(cand Tape) EvalResult {
		a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
		s := string(cand.Events[2].BytesVal)
		// Aggressively mutate cand in place across every evaluation.
		cand.Events[0].IntVal = 99
		if len(cand.Events[2].BytesVal) > 0 {
			cand.Events[2].BytesVal[0] = 'X'
		}
		cand.Meta[0] = IntMeta(0, 99, 99)
		if a == 5 && b == 7 && s == "zz" {
			// Memoized before B1=[6,6,"aa"] commits, and later scratchRec is mutated in place!
			scratchBytes[0], scratchBytes[1] = 'a', 'a'
			scratchRec.Events[0] = ir.IntEvent(1)
			scratchRec.Events[1] = ir.IntEvent(7)
			scratchRec.Events[2] = ir.Event{Kind: ir.EvBytes, BytesVal: scratchBytes}
			scratchRec.Meta[0] = IntMeta(0, 20, 0)
			scratchRec.Meta[1] = IntMeta(0, 20, 7)
			return EvalResult{Accepted: true, Recorded: scratchRec}
		}
		if a == 6 && b == 7 && s == "aa" {
			// Accept with OMITTED Recorded right after mutating cand in place!
			return EvalResult{Accepted: true}
		}
		if a == 6 && b == 6 && s == "aa" {
			// Corrupt scratchRec backing arrays BEFORE returning B1 so a later cache hit on (5,7)
			// would see corrupted [18, 19, "QQ"] if visited[dig].Recorded aliased scratchRec!
			scratchBytes[0], scratchBytes[1] = 'Q', 'Q'
			scratchRec.Events[0].IntVal = 18
			scratchRec.Events[1].IntVal = 19
			scratchRec.Meta[0] = IntMeta(18, 20, 18)
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.IntEvent(6), ir.IntEvent(6), ir.BytesEvent([]byte("aa"))},
					Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 7), BytesMeta(2, 2, &azB)},
				},
			}
		}
		return EvalResult{}
	})
	ownInit.Events[0].IntVal = 88
	ownInit.Events[2].BytesVal[0] = 'Y'
	if ownRes.Best.Events[0].IntVal != 6 && ownRes.Best.Events[0].IntVal != 1 {
		t.Fatalf("ownership isolation corrupted Best[0]=%d", ownRes.Best.Events[0].IntVal)
	}
	if string(ownRes.Best.Events[2].BytesVal) != "aa" {
		t.Fatalf("ownership isolation corrupted Best[2]=%q, want \"aa\"", ownRes.Best.Events[2].BytesVal)
	}
}

func TestTargetScoreDeltaTemperatureAndAnnealLaws(t *testing.T) {
	vals := []float64{
		math.Inf(-1),
		-1e308,
		-100.5,
		-1.0,
		math.Copysign(0, -1),
		0.0,
		1.0,
		100.5,
		1e308,
		math.Inf(+1),
	}
	for _, a := range vals {
		for _, b := range vals {
			delta, imp, eq := ScoreDelta(a, b)
			if math.IsNaN(delta) {
				t.Fatalf("ScoreDelta(%v, %v) produced NaN", a, b)
			}
			if a == b && (!eq || imp || delta != 0) {
				t.Fatalf("ScoreDelta(%v, %v) = (%v,%v,%v), want (0,false,true)", a, b, delta, imp, eq)
			}
			if a > b && (!imp || eq || delta <= 0) {
				t.Fatalf("ScoreDelta(%v, %v) = (%v,%v,%v), want (>0,true,false)", a, b, delta, imp, eq)
			}
			if a < b && (imp || eq || delta >= 0) {
				t.Fatalf("ScoreDelta(%v, %v) = (%v,%v,%v), want (<0,false,false)", a, b, delta, imp, eq)
			}
		}
	}

	prev := Temperature(-1, 100)
	if prev != 1.0 {
		t.Fatalf("Temperature(-1, 100) = %v, want 1.0", prev)
	}
	if got := Temperature(0, 1); got != 1.0 {
		t.Fatalf("Temperature(0, 1) = %v, want 1.0", got)
	}
	for i := 0; i <= 105; i++ {
		cur := Temperature(i, 100)
		if cur < 0.01 || cur > 1.0 || cur > prev {
			t.Fatalf("Temperature(%d, 100) = %v violated monotonicity/bounds (prev=%v)", i, cur, prev)
		}
		prev = cur
	}
	if prev != 0.01 {
		t.Fatalf("Temperature(105, 100) = %v, want 0.01", prev)
	}

	rng := rand.New(rand.NewPCG(11, 22))
	if AcceptAnneal(rng, math.NaN(), 1.0, 1.0) {
		t.Fatalf("AcceptAnneal accepted NaN candidate")
	}
	if !AcceptAnneal(rng, 1.0, math.NaN(), 1.0) {
		t.Fatalf("AcceptAnneal rejected finite candidate against NaN cur")
	}
	if !AcceptAnneal(rng, math.Inf(+1), math.Inf(+1), 0.01) {
		t.Fatalf("AcceptAnneal rejected +Inf == +Inf")
	}
	if !AcceptAnneal(rng, math.Inf(-1), math.Inf(-1), 0.01) {
		t.Fatalf("AcceptAnneal rejected -Inf == -Inf")
	}
	if AcceptAnneal(rng, 100.0, math.Inf(+1), 1.0) {
		t.Fatalf("AcceptAnneal accepted finite regression from +Inf")
	}
	if AcceptAnneal(rng, math.Inf(-1), 0.0, 1.0) {
		t.Fatalf("AcceptAnneal accepted -Inf regression from finite")
	}
	if AcceptAnneal(rng, 9.0, 10.0, 0) {
		t.Fatalf("AcceptAnneal accepted regression at temp=0")
	}

	var hotAcc, coldAcc int
	for range 400 {
		if AcceptAnneal(rng, 9.5, 10.0, 1.0) {
			hotAcc++
		}
		if AcceptAnneal(rng, 9.5, 10.0, 0.01) {
			coldAcc++
		}
	}
	if hotAcc <= coldAcc || hotAcc < 300 || coldAcc > 50 {
		t.Fatalf("AcceptAnneal hot=%d/400 cold=%d/400 failed temperature monotonicity", hotAcc, coldAcc)
	}
}

func TestCompareSubtreesWithRefMetaStrictWeakOrderAndMetaLaws(t *testing.T) {
	// 1. Metadata constructor and cloning laws for LeafChoiceMeta and CollectionMeta.
	rawWts := []uint32{1, 2, 3}
	lcm := LeafChoiceMeta(rawWts)
	rawWts[0] = 99
	if !lcm.IsLeafChoice() || lcm.IsUniqueCollection() || lcm.choiceWeights[0] != 1 {
		t.Fatalf("LeafChoiceMeta failed defensive clone or predicate law: %+v", lcm)
	}
	bcm := ChoiceMeta([]uint32{1, 2})
	if bcm.IsLeafChoice() || (EventMeta{}).IsLeafChoice() {
		t.Fatalf("ChoiceMeta or zero EventMeta reported IsLeafChoice() == true")
	}
	ucTrue := CollectionMeta(true)
	ucFalse := CollectionMeta(false)
	if !ucTrue.IsUniqueCollection() || ucTrue.IsLeafChoice() || ucFalse.IsUniqueCollection() || (EventMeta{}).IsUniqueCollection() {
		t.Fatalf("CollectionMeta uniqueness predicate law failed: true=%v false=%v", ucTrue.IsUniqueCollection(), ucFalse.IsUniqueCollection())
	}

	// 2. Logical complexity law: non-leaf ChoiceMeta preceding PushSpan(SpanBranch) contributes 0
	//    added complexity (logicalComp == 1), whereas LeafChoiceMeta preceding PushSpan(SpanBranch)
	//    contributes 1 complexity (logicalComp == 2).
	nonLeafBranch := Tape{
		Events: []ir.Event{ir.ChoiceEvent(1), ir.PushSpanEvent(ir.SpanBranch, "1"), ir.PopSpanEvent()},
		Meta:   []EventMeta{ChoiceMeta([]uint32{1, 1}), {}, {}},
	}
	leafBeforeBranch := Tape{
		Events: []ir.Event{ir.ChoiceEvent(1), ir.PushSpanEvent(ir.SpanBranch, "1"), ir.PopSpanEvent()},
		Meta:   []EventMeta{LeafChoiceMeta([]uint32{1, 1}), {}, {}},
	}
	if got := computeTapeMetrics(nonLeafBranch).logicalComp; got != 1 {
		t.Fatalf("ChoiceMeta + SpanBranch logicalComp = %d, want 1", got)
	}
	if got := computeTapeMetrics(leafBeforeBranch).logicalComp; got != 2 {
		t.Fatalf("LeafChoiceMeta + SpanBranch logicalComp = %d, want 2", got)
	}
	if compareShrinkTapes(nonLeafBranch, leafBeforeBranch) >= 0 {
		t.Fatalf("expected nonLeafBranch (logicalComp=1) < leafBeforeBranch (logicalComp=2)")
	}

	// 3. Strict-weak-order law on compareSubtreeMetricsWithRefMeta across heterogeneous ShrinkTo
	//    element tapes (including shorter/longer element tapes falling back to zero EventMeta past
	//    len(refMeta)).
	elemA := Tape{
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(0), ir.PopSpanEvent()},
		Meta:   []EventMeta{{}, IntMeta(0, 20, 0), {}},
	}
	elemB := Tape{
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(10), ir.PopSpanEvent()},
		Meta:   []EventMeta{{}, IntMeta(0, 20, 10), {}},
	}
	// Demonstrate why asymmetric compareShrinkTapes cannot be passed to SortStableFunc on DepSlice:
	if compareShrinkTapes(elemA, elemB) <= 0 || compareShrinkTapes(elemB, elemA) <= 0 {
		t.Fatalf("expected asymmetric compareShrinkTapes cycle on heterogeneous ShrinkTo targets")
	}

	corpus := []Tape{
		elemA,
		elemB,
		{
			Events: []ir.Event{ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(5), ir.PopSpanEvent()},
			Meta:   []EventMeta{{}, IntMeta(0, 20, 20), {}},
		},
		{
			Events: []ir.Event{ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(5), ir.BoolEvent(true), ir.PopSpanEvent()},
			Meta:   []EventMeta{{}, IntMeta(0, 20, 5), {}, {}},
		},
		{
			Events: []ir.Event{ir.PushSpanEvent(ir.SpanElement, ""), ir.PopSpanEvent()},
			Meta:   []EventMeta{{}, {}},
		},
	}
	metrics := make([]tapeMetrics, len(corpus))
	for i, sub := range corpus {
		metrics[i] = computeTapeMetrics(sub)
	}
	for _, ref := range [][]EventMeta{elemA.Meta, elemB.Meta, {}, nil} {
		for i, a := range corpus {
			if c := compareSubtreeMetricsWithRefMeta(a, a, metrics[i], metrics[i], ref); c != 0 {
				t.Fatalf("irreflexivity violated at %d: cmp(a, a) = %d", i, c)
			}
			for j, b := range corpus {
				cab := compareSubtreeMetricsWithRefMeta(a, b, metrics[i], metrics[j], ref)
				cba := compareSubtreeMetricsWithRefMeta(b, a, metrics[j], metrics[i], ref)
				if cab != -cba {
					t.Fatalf("antisymmetry violated (%d, %d): cmp(a,b)=%d cmp(b,a)=%d", i, j, cab, cba)
				}
				for k, c := range corpus {
					cbc := compareSubtreeMetricsWithRefMeta(b, c, metrics[j], metrics[k], ref)
					cac := compareSubtreeMetricsWithRefMeta(a, c, metrics[i], metrics[k], ref)
					if cab < 0 && cbc < 0 && cac >= 0 {
						t.Fatalf("transitivity violated (%d, %d, %d): %d, %d -> %d", i, j, k, cab, cbc, cac)
					}
					if cab == 0 && cbc == 0 && cac != 0 {
						t.Fatalf("incomparability transitivity violated (%d, %d, %d): %d", i, j, k, cac)
					}
				}
			}
		}
	}

	// 4. Coarse Step 5 snap-back continuation laws on EvUint, EvFloat32, and EvFloat64:
	//    when the 1-probe target check accepts and snaps Recorded back to bestDigest,
	//    shrinkPrimitivesCoarse immediately continues local bisection on Trial #2 before
	//    moving on to a trailing EvBool.
	snapUint := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.UintEvent(10), ir.BoolEvent(true)},
		Meta:   []EventMeta{UintMeta(0, 20, 0), {}},
	}, Config{Budget: 2}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		u, b := cand.Events[0].UintVal, cand.Events[1].BoolVal
		if u == 0 && b {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.UintEvent(10), ir.BoolEvent(true)},
					Meta:   []EventMeta{UintMeta(0, 20, 0), {}},
				},
			}
		}
		if u >= 5 && b {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if snapUint.Best.Events[0].UintVal != 5 {
		t.Fatalf("EvUint snap-back did not continue bisection on trial 2: got %d, want 5", snapUint.Best.Events[0].UintVal)
	}

	loF32, hiF32, _ := ir.Float32RangeBounds(0, 8, 0)
	snapF32 := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.Float32Event(8.0), ir.BoolEvent(true)},
		Meta:   []EventMeta{FloatMeta(0, loF32, hiF32), {}},
	}, Config{Budget: 2}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		f := math.Float32frombits(uint32(cand.Events[0].UintVal))
		b := cand.Events[1].BoolVal
		if f == 0 && b {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.Float32Event(8.0), ir.BoolEvent(true)},
					Meta:   []EventMeta{FloatMeta(0, loF32, hiF32), {}},
				},
			}
		}
		if f >= 1.0 && b {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if got := math.Float32frombits(uint32(snapF32.Best.Events[0].UintVal)); got >= 8.0 {
		t.Fatalf("EvFloat32 snap-back did not continue bisection on trial 2: got %v < 8.0 expected", got)
	}

	loF64, hiF64, _ := ir.Float64RangeBounds(0, 8, 0)
	snapF64 := checkedShrinkOpts(t, Tape{
		Events: []ir.Event{ir.Float64Event(8.0), ir.BoolEvent(true)},
		Meta:   []EventMeta{FloatMeta(0, loF64, hiF64), {}},
	}, Config{Budget: 2}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
		f := math.Float64frombits(cand.Events[0].UintVal)
		b := cand.Events[1].BoolVal
		if f == 0 && b {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.Float64Event(8.0), ir.BoolEvent(true)},
					Meta:   []EventMeta{FloatMeta(0, loF64, hiF64), {}},
				},
			}
		}
		if f >= 1.0 && b {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if got := math.Float64frombits(snapF64.Best.Events[0].UintVal); got >= 8.0 {
		t.Fatalf("EvFloat64 snap-back did not continue bisection on trial 2: got %v < 8.0 expected", got)
	}
}

func TestReplayCursorResetEquivalenceLaw(t *testing.T) {
	largeBalanced := make([]ir.Event, 0, 160)
	largeBalanced = append(largeBalanced, ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(36))
	for i := range 36 {
		largeBalanced = append(largeBalanced,
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.ChoiceEvent(uint64(i%3)),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.IntEvent(int64(i*7-50)),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		)
	}
	largeBalanced = append(largeBalanced, ir.PopSpanEvent())

	corpus := [][]ir.Event{
		nil,
		{},
		{ir.PopSpanEvent()},
		{ir.PushSpanEvent(ir.SpanDraw, "a"), ir.PopSpanEvent(), ir.PopSpanEvent()},
		{
			ir.PushSpanEvent(ir.SpanDraw, "x"),
			ir.IntEvent(42),
			ir.UintEvent(99),
			ir.BoolEvent(true),
			ir.BytesEvent([]byte("abc")),
			ir.RunesEvent("αβ"),
			ir.PopSpanEvent(),
		},
		{
			ir.PushSpanEvent(ir.SpanDraw, "openPrefix"),
			ir.IntEvent(17),
			ir.PushSpanEvent(ir.SpanBranch, "1"),
			ir.BoolEvent(true),
		},
		largeBalanced,
	}

	exerciseCursor := func(c *ReplayCursor, leaveUnpopped bool) string {
		var out []byte
		appendBool := func(b bool) {
			if b {
				out = append(out, '1')
			} else {
				out = append(out, '0')
			}
		}
		appendBool(c.IsActive())
		c.EnterSpan(ir.SpanDraw, "x")
		appendBool(c.IsActive())
		vInt := c.Int(-100, 100, 0)
		vUint := c.Uint(0, 200, 0)
		vBool := c.Bool()
		vBytes := c.Bytes(0, 8, ir.FullByteAlphabet())
		vRunes := c.Runes(0, 8, ir.UTF8Alphabet())
		c.PopSpan()

		c.EnterSpan(ir.SpanCollection, "")
		n := c.Int(0, 64, 0)
		op0, ok0, has0 := c.PeekNextActionOp()
		skip0 := c.SkipNextActionSpan()
		op1, ok1, has1 := c.PeekNextActionOp()
		appendBool(ok0)
		appendBool(has0)
		appendBool(skip0)
		appendBool(ok1)
		appendBool(has1)
		if !leaveUnpopped {
			c.PopSpan()
		} else {
			// Leave deep nested frames on c.stack so the next Reset must clear them.
			for range 20 {
				c.EnterSpan(ir.SpanDraw, "unpopped")
			}
		}
		out = append(out, byte(vInt), byte(vUint), byte(n), byte(op0), byte(op1))
		appendBool(vBool)
		out = append(out, vBytes...)
		out = append(out, vRunes...)
		return string(out)
	}

	var reused ReplayCursor
	order := []int{4, 6, 2, 0, 5, 3, 6, 1, 4, 2, 6, 4}
	for step, idx := range order {
		evs := corpus[idx]
		fresh := NewReplayCursor(evs)
		reused.Reset(evs)
		gotReuse := exerciseCursor(&reused, step%2 == 0)
		gotFresh := exerciseCursor(fresh, false)
		if gotReuse != gotFresh {
			t.Fatalf("step %d (corpus %d): ReplayCursor.Reset trace %x != NewReplayCursor %x",
				step, idx, gotReuse, gotFresh)
		}
	}
}
