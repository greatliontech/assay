package shrink

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/ir"
)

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
	max64, _ := ir.FloatMaxRank(64, 0)
	bAlpha := ir.ByteRangeAlphabet('a', 'f')
	rAlpha := ir.CustomRuneAlphabet("abcdef")
	primTape := Tape{
		Events: []ir.Event{
			ir.BoolEvent(false),
			ir.ChoiceEvent(1),
			ir.IntEvent(50),
			ir.UintEvent(50),
			ir.Float32Event(1.5),
			ir.Float64Event(2.5),
			ir.BytesEvent([]byte("abc")),
			ir.RunesEvent("def"),
		},
		Meta: []EventMeta{
			{},
			ChoiceMeta([]uint32{0, 1, 0, 1}),
			IntMeta(10, 100, 10),
			UintMeta(10, 100, 10),
			FloatMeta(0, 0, max32),
			FloatMeta(0, 0, max64),
			BytesMeta(1, 6, &bAlpha),
			RunesMeta(1, 6, &rAlpha),
		},
	}
	for range 200 {
		m := MutateTape(rng, primTape)
		if c := m.Events[1].UintVal; c != 1 && c != 3 {
			t.Fatalf("MutateTape Choice escaped positive arms: %d", c)
		}
		if v := m.Events[2].IntVal; v < 10 || v > 100 {
			t.Fatalf("MutateTape Int out of [10,100]: %d", v)
		}
		if v := m.Events[3].UintVal; v < 10 || v > 100 {
			t.Fatalf("MutateTape Uint out of [10,100]: %d", v)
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
	openColMut := Tape{
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(3),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(10), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(20), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(30), // Open trailing element!
		},
		Meta: []EventMeta{
			{}, IntMeta(1, 6, 1),
			{}, IntMeta(0, 100, 0), {},
			{}, IntMeta(0, 100, 0), {},
			{}, IntMeta(0, 100, 0),
		},
	}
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

	// SpanSubslice structural mutations (drop, add, perturb) plus fixed-k perturbation mutant killer.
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
	// Fixed-k SpanSubslice (MinLen == MaxLen == 2, SubN == 5, [1, 3]): every ok==true perturbation
	// MUST strictly differ from [1, 3] and remain strictly increasing in [0, 5).
	subFix2Meta := SubsliceMeta(5, 2, 2)
	sF2e, sF2m := EncodeSubsliceSpan("", subFix2Meta, []int{1, 3}, true)
	subFix2Tape := Tape{Events: sF2e, Meta: sF2m}
	sawFix2Change := false
	for range 100 {
		m, ok := mutateSubsliceSpan(rng, subFix2Tape, ir.SpanNode{Kind: ir.SpanSubslice, Start: 0, End: len(sF2e)})
		if !ok {
			continue
		}
		nodes, bal := ir.BuildSpanTree(m.Events)
		if !bal {
			t.Fatalf("fixed-k mutateSubsliceSpan produced unbalanced tree")
		}
		idxs, ok := DecodeSubsliceIndices(m.Events, nodes[1], subFix2Meta)
		if !ok || len(idxs) != 2 || idxs[0] < 0 || idxs[0] >= idxs[1] || idxs[1] >= 5 {
			t.Fatalf("fixed-k mutateSubsliceSpan invalid idxs (%v,%v)", idxs, ok)
		}
		if slices.Equal(idxs, []int{1, 3}) {
			t.Fatalf("fixed-k mutateSubsliceSpan returned ok=true with unchanged indices [1,3]")
		}
		sawFix2Change = true
	}
	if !sawFix2Change {
		t.Fatalf("fixed-k mutateSubsliceSpan never perturbed indices [1,3]")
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

	// Edge perturbations: singleton bounds, full 64-bit uint64 span, empty bytes/runes, span-only & unbalanced tapes.
	if got := perturbInt64(rng, 5, 5, 5); got != 5 {
		t.Fatalf("perturbInt64 singleton = %d", got)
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
	for range 30 {
		if m := MutateTape(rng, spanOnly); !ir.EqualEvents(m.Events, spanOnly.Events) {
			t.Fatalf("span-only tape mutated unexpectedly: %+v", m.Events)
		}
	}
	if m := MutateTape(rng, Tape{Events: []ir.Event{ir.PopSpanEvent(), ir.IntEvent(1)}}); len(m.Events) != 2 {
		t.Fatalf("unbalanced tape mutation altered length: %+v", m.Events)
	}
}
