package choicetree

import (
	"bytes"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

// Edge contracts, smallEdgeCap -> bigEdges promotion, boundary table
// exactness, defensive cloning, prefix split/extension cases, and linear scaling.

func TestSmallEdgePromotionAndBranchUpdates(t *testing.T) {
	// Exceed smallEdgeCap (8) at a single branch node to exercise promotion from
	// smallEdges slice to bigEdges map, plus lookups/exhaustion on both paths.
	tree := newCheckedTree(t)
	rng := rand.New(rand.NewPCG(123, 456))
	const fanout = 20
	got := make(map[uint64]bool)
	for trial := 0; !tree.Exhausted(); trial++ {
		if trial > 30 {
			t.Fatalf("20-way fanout did not exhaust")
		}
		w := tree.StartTrial(rng, trial, 0, true)
		v, err := w.ChooseUint(0, fanout-1, 0, DistUniform)
		if err != nil {
			t.Fatalf("trial %d: %v", trial, err)
		}
		w.Commit()
		got[v] = true
		if trial >= 1 && trial <= smallEdgeCap-1 {
			nd := &tree.raw.nodes[tree.raw.root]
			if nd.bigEdges != nil || len(nd.smallEdges) != trial+1 {
				t.Fatalf("trial %d: expected smallEdges len=%d bigEdges=nil, got len=%d bigEdges=%v",
					trial, trial+1, len(nd.smallEdges), nd.bigEdges != nil)
			}
		}
		if trial == smallEdgeCap {
			nd := &tree.raw.nodes[tree.raw.root]
			if nd.smallEdges != nil || len(nd.bigEdges) != smallEdgeCap+1 {
				t.Fatalf("trial %d: expected promotion to bigEdges len=%d smallEdges=nil, got small=%d big=%d",
					trial, smallEdgeCap+1, len(nd.smallEdges), len(nd.bigEdges))
			}
		}
	}
	if len(got) != fanout {
		t.Fatalf("exhausted %d values, want %d", len(got), fanout)
	}
	if tree.InternalNodes() != 1 {
		t.Fatalf("InternalNodes() = %d, want 1", tree.InternalNodes())
	}
}

func TestPrefixExtensionShortToLongAndLongToShort(t *testing.T) {
	rng := rand.New(rand.NewPCG(222, 333))

	// 1. Shorter committed leaf followed by longer extending path (leaf -> branch conversion).
	tree := newCheckedTree(t)
	w1 := tree.StartTrial(rng, 0, 0, false)
	if _, err := w1.ChooseBool(0.5); err != nil {
		t.Fatal(err)
	}
	w1.Commit() // root is leaf with prefixLen=1

	// Manually force a longer path sharing prefix[0] to exercise leaf-to-branch conversion
	// and resyncFromRoot hitting nd.isLeaf, and verify child b2 is marked exhausted (allSing).
	w2 := tree.StartTrial(rng, 1, 0, false)
	k0 := tree.raw.prefixSlab[0].key
	w2.advance(prefixStep{key: k0, domLo: 0, domHi: 1, finite: true})
	// Now w2 is at leaf end, so advancing again triggers nd.isLeaf -> diverged=true.
	b2, err := w2.ChooseBool(0.5)
	if err != nil {
		t.Fatal(err)
	}
	w2.Commit()
	if tree.InternalNodes() != 1 {
		t.Fatalf("expected 1 internal node after leaf extension, got %d", tree.InternalNodes())
	}
	// Under k0, child b2 MUST be marked exhausted so drawing another Bool under k0 yields !b2
	// and committing it exhausts the branch node at depth 1.
	w2b := tree.StartTrial(rng, 2, 0, false)
	w2b.advance(prefixStep{key: k0, domLo: 0, domHi: 1, finite: true})
	b2Alt, err := w2b.ChooseBool(0.5)
	if err != nil || b2Alt == b2 {
		t.Fatalf("after leaf->branch extension, expected !%v under k0, got (%v,%v)", b2, b2Alt, err)
	}
	w2b.Commit()
	if !tree.raw.nodes[tree.raw.root].branchExh {
		t.Fatalf("leaf->branch node did not become branchExh after committing both bool children")
	}

	// 2. Longer committed leaf followed by shorter path ending mid-prefix (splitAtPrefix idx == len(path)).
	tree2 := newCheckedTree(t)
	w3 := tree2.StartTrial(rng, 0, 0, false)
	b0, _ := w3.ChooseBool(0.5)
	_, _ = w3.ChooseBool(0.5)
	w3.Commit() // root is leaf with prefixLen=2

	w4 := tree2.StartTrial(rng, 1, 0, false)
	kFirst := ChoiceKey(0)
	if b0 {
		kFirst = 1
	}
	w4.advance(prefixStep{key: kFirst, domLo: 0, domHi: 1, finite: true})
	w4.Commit() // splits prefixLen=2 at matchLen=1 with idx==len(path) -> marks root branchExh=true
	if tree2.InternalNodes() != 1 || tree2.Exhausted() {
		t.Fatalf("unexpected state after mid-prefix commit: internal=%d exhausted=%v", tree2.InternalNodes(), tree2.Exhausted())
	}
	// Since splitAtPrefix marked the prefix [kFirst] branchExh=true, drawing ChooseBool(0.5)
	// MUST avoid kFirst, yield !b0, and exhaust tree2 upon commit!
	w4b := tree2.StartTrial(rng, 2, 0, false)
	bAlt, err := w4b.ChooseBool(0.5)
	if err != nil || bAlt == b0 {
		t.Fatalf("after splitAtPrefix(idx==len(path)), expected !%v, got (%v,%v)", b0, bAlt, err)
	}
	w4b.Commit()
	if !tree2.Exhausted() {
		t.Fatalf("tree2 did not exhaust after committing !b0 alongside splitAtPrefix branchExh prefix")
	}

	// 2b. Re-committing exact prefix of an unexhausted internal node hits insert's
	//     matchLen == prefixLen && idx == len(path) -> marks branchExh = true.
	tree2b := newCheckedTree(t)
	ws0 := tree2b.StartTrial(rng, 0, 0, false)
	sb0, _ := ws0.ChooseBool(0.5)
	_, _ = ws0.ChooseUint(0, 2, 0, DistUniform)
	ws0.Commit()
	ws1 := tree2b.StartTrial(rng, 1, 0, false)
	kS0 := ChoiceKey(0)
	if sb0 {
		kS0 = 1
	}
	ws1.advance(prefixStep{key: kS0, domLo: 0, domHi: 1, finite: true})
	_, _ = ws1.ChooseUint(0, 2, 0, DistUniform)
	ws1.Commit() // root is now internal node with prefix=[kS0], prefixLen=1, branchExh=false
	ws2 := tree2b.StartTrial(rng, 2, 0, false)
	ws2.advance(prefixStep{key: kS0, domLo: 0, domHi: 1, finite: true})
	ws2.Commit() // hits insert idx==len(path) -> marks root branchExh=true
	ws3 := tree2b.StartTrial(rng, 3, 0, false)
	sbAlt, err := ws3.ChooseBool(0.5)
	if err != nil || sbAlt == sb0 {
		t.Fatalf("after insert(idx==len(path)), expected !%v, got (%v,%v)", sb0, sbAlt, err)
	}
	ws3.Commit()
	if !tree2b.Exhausted() {
		t.Fatalf("tree2b did not exhaust after insert(idx==len(path)) and !sb0")
	}

	// 3. splitAtPrefix must read branchStep's zero-weight arms from t.zeroSlab, NOT the
	//    current trial's zeroScratch. Advance t.zeroSlab across multiple committed trials so
	//    branchStep.zeroOff exceeds cap(zeroScratch), then split that later leaf's prefix!
	treeZero := newCheckedTree(t)
	for trial := range 8 {
		wz := treeZero.StartTrial(rng, trial, 0, true)
		_, _ = wz.ChooseUint(0, 15, 0, DistUniform)
		_, _ = wz.ChooseChoice([]uint32{0, 0, 1, 1}, nil, 0, DefaultMaxRecDepth) // appends 2 zeros per trial to t.zeroSlab
		wz.Commit()
	}
	// Trial 8 draws an unexhausted first key and commits one leaf whose
	// branchStep.zeroOff == len(t.zeroSlab) >= 16 > cap(zeroScratch) == 2.
	wzLeaf := treeZero.StartTrial(rng, 8, 0, true)
	uLeaf, _ := wzLeaf.ChooseUint(0, 15, 0, DistUniform)
	cLeaf, _ := wzLeaf.ChooseChoice([]uint32{0, 0, 1, 1}, nil, 0, DefaultMaxRecDepth)
	wzLeaf.Commit()
	otherC := uint64(3)
	if cLeaf == 3 {
		otherC = 2
	}
	// Now split uLeaf's leaf at matchLen=0 of the child leaf (where branchStep.zeroOff >= 16 > cap(zeroScratch))!
	wzSplit := treeZero.StartTrial(rng, 9, 0, false)
	wzSplit.advance(prefixStep{key: ChoiceKey(uLeaf), domLo: 0, domHi: 15, finite: true})
	wzSplit.advance(prefixStep{key: ChoiceKey(otherC), domLo: 0, domHi: 3, finite: true})
	wzSplit.Commit()
	// Verify the split child under uLeaf exhausted completely (arms 0,1 from t.zeroSlab + cLeaf + otherC).
	uChildID := treeZero.raw.nodes[treeZero.raw.root].getChild(ChoiceKey(uLeaf))
	if uChildID == noNode || !treeZero.raw.nodes[uChildID].exhausted {
		t.Fatalf("treeZero split child under %d did not exhaust via t.zeroSlab", uLeaf)
	}

	// 4. splitAtPrefix with non-empty remaining suffix (prefixLen=3 split at matchLen=1):
	//    use distinct keys (0, 0, 1) so prefixSlab[0].key != prefixSlab[2].key, verifying
	//    moved.prefixOff = oldNode.prefixOff + matchLen + 1 preserves suffix key c=1.
	treeSuff := newCheckedTree(t)
	wf0 := treeSuff.StartTrial(rng, 0, 0, false)
	wf0.advance(prefixStep{key: 0, domLo: 0, domHi: 1, finite: true})
	wf0.advance(prefixStep{key: 0, domLo: 0, domHi: 1, finite: true})
	wf0.advance(prefixStep{key: 1, domLo: 0, domHi: 1, finite: true})
	wf0.Commit() // root leaf prefix=[0, 0, 1]
	wf1 := treeSuff.StartTrial(rng, 1, 0, false)
	wf1.advance(prefixStep{key: 0, domLo: 0, domHi: 1, finite: true})
	wf1.advance(prefixStep{key: 1, domLo: 0, domHi: 1, finite: true})
	wf1.advance(prefixStep{key: 1, domLo: 0, domHi: 1, finite: true})
	wf1.Commit() // splits at matchLen=1: moved child under (0,0) keeps prefix=[1] at prefixOff=2!
	wf2 := treeSuff.StartTrial(rng, 2, 0, false)
	wf2.advance(prefixStep{key: 0, domLo: 0, domHi: 1, finite: true})
	wf2.advance(prefixStep{key: 0, domLo: 0, domHi: 1, finite: true})
	cSuff, err := wf2.ChooseU64(0, 1, func(*rand.Rand) uint64 { return 1 }, nil)
	if err != nil || cSuff != 0 {
		t.Fatalf("splitAtPrefix remaining suffix lost c=1: got (%d,%v), want (0,nil)", cSuff, err)
	}
	wf2.Commit()

	// 5. WalkCursor.advance divergence isolation: stepping onto an unrecorded key at a 1-step leaf
	//    prefix (where blockedSuffixExh==true) or at an internal branch with exhausted child 0
	//    MUST set w.diverged = true so subsequent draws do not inherit old-node exhaustion.
	divLeaf := newCheckedTree(t)
	wd0 := divLeaf.StartTrial(rng, 0, 0, false)
	wd0.advance(prefixStep{key: 0, domLo: 0, domHi: 10, finite: true})
	wd0.Commit() // 1-step exhausted leaf [0]: prefIdx=0 has blockedSingle=0, blockedSuffixExh=true!
	// Diverge on prefix mismatch (a=1 != 0) -> subsequent draw of 0 MUST remain allowed!
	wd1 := divLeaf.StartTrial(rng, 1, 0, false)
	wd1.advance(prefixStep{key: 1, domLo: 0, domHi: 10, finite: true})
	if b, err := wd1.ChooseU64(0, 10, func(*rand.Rand) uint64 { return 0 }, nil); err != nil || b != 0 {
		t.Fatalf("diverged on prefix mismatch inherited leaf exhaustion: got (%d,%v), want 0", b, err)
	}
	wd1.Commit() // root is now internal branch with exhausted child 0 and child 1!
	// Diverge at internal branch (a=2 -> next==noNode) -> subsequent draw of 0 MUST remain allowed!
	wd2 := divLeaf.StartTrial(rng, 2, 0, false)
	wd2.advance(prefixStep{key: 2, domLo: 0, domHi: 10, finite: true})
	if b, err := wd2.ChooseU64(0, 10, func(*rand.Rand) uint64 { return 0 }, nil); err != nil || b != 0 {
		t.Fatalf("diverged at internal branch inherited exhausted child 0: got (%d,%v), want 0", b, err)
	}
	wd2.Abort()
}

func TestDistributionAndBoundaryTableContracts(t *testing.T) {
	rng := rand.New(rand.NewPCG(444, 555))

	// Inverted bounds return nil boundary tables.
	if got := IntBoundaryTable(10, 5, 7); got != nil {
		t.Fatalf("IntBoundaryTable(10,5) = %v, want nil", got)
	}
	if got := UintBoundaryTable(10, 5, 7); got != nil {
		t.Fatalf("UintBoundaryTable(10,5) = %v, want nil", got)
	}
	if got := LenBoundaryTable(-1, 5, LenSmall); got != nil {
		t.Fatalf("LenBoundaryTable(-1,5) = %v, want nil", got)
	}
	if got := LenBoundaryTable(5, 2, LenBoundary); got != nil {
		t.Fatalf("LenBoundaryTable(5,2) = %v, want nil", got)
	}
	// Singleton LenBoundaryTable has length 1.
	if got := LenBoundaryTable(4, 4, LenSmall); len(got) != 1 || got[0] != 4 {
		t.Fatalf("LenBoundaryTable(4,4) = %v", got)
	}
	// Exact ordered membership of IntBoundaryTable and UintBoundaryTable (including mid).
	ib := IntBoundaryTable(math.MinInt64, math.MaxInt64, 0)
	wantIB := []uint64{
		ir.Int64ToOrderU64(0),
		ir.Int64ToOrderU64(math.MinInt64), ir.Int64ToOrderU64(math.MaxInt64),
		ir.Int64ToOrderU64(1), ir.Int64ToOrderU64(-1), ir.Int64ToOrderU64(2), ir.Int64ToOrderU64(-2),
		ir.Int64ToOrderU64(math.MaxInt8), ir.Int64ToOrderU64(math.MinInt8),
		ir.Int64ToOrderU64(math.MaxInt16), ir.Int64ToOrderU64(math.MinInt16),
		ir.Int64ToOrderU64(math.MaxInt32), ir.Int64ToOrderU64(math.MinInt32),
	}
	if !slices.Equal(ib, wantIB) {
		t.Fatalf("IntBoundaryTable full range = %v, want %v", ib, wantIB)
	}
	ibMid := IntBoundaryTable(100, 300, 100)
	wantIBMid := []uint64{ir.Int64ToOrderU64(100), ir.Int64ToOrderU64(300), ir.Int64ToOrderU64(math.MaxInt8), ir.Int64ToOrderU64(200)}
	if !slices.Equal(ibMid, wantIBMid) {
		t.Fatalf("IntBoundaryTable(100,300,100) = %v, want %v", ibMid, wantIBMid)
	}
	ub := UintBoundaryTable(0, math.MaxUint64, 0)
	wantUB := []uint64{
		0, math.MaxUint64, 1, 2,
		math.MaxUint8, math.MaxUint8 + 1,
		math.MaxUint16, math.MaxUint16 + 1,
		math.MaxUint32, math.MaxUint32 + 1,
		math.MaxUint64 / 2,
	}
	if !slices.Equal(ub, wantUB) {
		t.Fatalf("UintBoundaryTable full range = %v, want %v", ub, wantUB)
	}
	ubMid := UintBoundaryTable(1000, 3000, 1000)
	if !slices.Equal(ubMid, []uint64{1000, 3000, 2000}) {
		t.Fatalf("UintBoundaryTable(1000,3000,1000) = %v, want [1000 3000 2000]", ubMid)
	}
	lbU := LenBoundaryTable(0, 10, LenUniform)
	if len(lbU) != 4 || lbU[0] != 0 || lbU[1] != 10 || lbU[2] != 1 || lbU[3] != 5 {
		t.Fatalf("LenBoundaryTable(0,10,LenUniform) = %v", lbU)
	}

	// SampleUniformU64 / SampleBiasedU64 / SampleLen / sampleSmallOffset edge cases.
	if got := SampleUniformU64(rng, 7, 7); got != 7 {
		t.Fatalf("SampleUniformU64(7,7) = %d", got)
	}
	if got := SampleUniformU64(rng, 10, 5); got != 10 {
		t.Fatalf("SampleUniformU64(10,5) = %d", got)
	}
	_ = SampleUniformU64(rng, 0, math.MaxUint64)
	if got := SampleBiasedU64(rng, 7, 7, 7); got != 7 {
		t.Fatalf("SampleBiasedU64(7,7) = %d", got)
	}
	if got := SampleLen(rng, 5, 5, LenSmall); got != 5 {
		t.Fatalf("SampleLen(5,5) = %d", got)
	}
	if got := SampleLen(rng, -1, 5, LenBoundary); got != 0 {
		t.Fatalf("SampleLen(-1,5,LenBoundary) = %d, want 0", got)
	}
	if got := SampleLen(rng, -1, 5, LenSmall); got != 0 {
		t.Fatalf("SampleLen(-1,5,LenSmall) = %d, want 0", got)
	}
	if got := SampleLen(rng, 5, 2, LenUniform); got != 0 {
		t.Fatalf("SampleLen(5,2,LenUniform) = %d, want 0", got)
	}
	// Negative trialIdx must not enter boundary phase or panic on slice indexing.
	negTree := newCheckedTree(t)
	wNeg := negTree.StartTrial(rng, -1, 5, false)
	if _, err := wNeg.ChooseBool(0.5); err != nil {
		t.Fatalf("negative trialIdx ChooseBool failed: %v", err)
	}
	if _, err := wNeg.ChooseU64(0, 100, nil, []uint64{0, 100}); err != nil {
		t.Fatalf("negative trialIdx ChooseU64 failed: %v", err)
	}
	if _, err := wNeg.ChooseChoice([]uint32{1, 1}, nil, 0, DefaultMaxRecDepth); err != nil {
		t.Fatalf("negative trialIdx ChooseChoice failed: %v", err)
	}
	// Extreme trialIdx near math.MaxInt across multiple multi-boundary draws must not overflow
	// signed int addition (trialIdx + nodeDepth) into a negative slice index or 32-bit sign extension
	// (nb = 7 is coprime to (2^32 - 1) * 2^32, distinguishing 0x80000000 % 7 == 2 from 0xffffffff80000000 % 7 == 0 on GOARCH=386).
	wMaxIdx := negTree.StartTrial(rng, math.MaxInt-1, math.MaxInt, false)
	sevenOnes := []uint32{1, 1, 1, 1, 1, 1, 1}
	for draw := range 4 {
		arm, err := wMaxIdx.ChooseChoice(sevenOnes, nil, 0, DefaultMaxRecDepth)
		wantArm := (uint64(math.MaxInt-1) + uint64(draw+1)) % 7
		if err != nil || arm != wantArm {
			t.Fatalf("MaxInt-1 boundary draw %d = (%d,%v), want %d", draw, arm, err, wantArm)
		}
	}
	wMaxIdx.Abort()
	// Mixed-radix ChooseBytes at card == 3 ('a'..'c') must produce deduplicated 3-element
	// boundary table [0, 2, 1] -> ["a", "c", "b"] (NOT 4-element [0, 2, 1, 1]), so a 2-draw
	// sequence hits diagonal ("a","a"), ("c","c"), ("b","b") and off-diagonal trial 3 ("c","b").
	b3Tree := newCheckedTree(t)
	b3Alpha := ir.ByteRangeAlphabet('a', 'c')
	wantB3 := [][2]string{
		{"a", "a"},
		{"c", "c"},
		{"b", "b"},
		{"c", "b"}, // trial 3 with nb==3: ((3+1)%3=1 -> "c", (3+2)%3=2 -> "b")
	}
	for trial, want := range wantB3 {
		w := b3Tree.StartTrial(rng, trial, 10, false)
		s1, err := w.ChooseBytes(1, 1, LenSmall, b3Alpha)
		if err != nil {
			t.Fatalf("card==3 Bytes trial %d first: %v", trial, err)
		}
		s2, err := w.ChooseBytes(1, 1, LenSmall, b3Alpha)
		if err != nil {
			t.Fatalf("card==3 Bytes trial %d second: %v", trial, err)
		}
		w.Commit()
		if string(s1) != want[0] || string(s2) != want[1] {
			t.Fatalf("card==3 Bytes trial %d = (%q,%q), want (%q,%q)", trial, s1, s2, want[0], want[1])
		}
	}
	if got := sampleSmallOffset(rng, 0); got != 0 {
		t.Fatalf("sampleSmallOffset(0) = %d", got)
	}
	// Exercise target clamping below lo, above hi, at lo, at hi, and full 64-bit maxDist.
	for range 200 {
		if v := SampleBiasedU64(rng, 10, 20, 0); v < 10 || v > 20 {
			t.Fatalf("SampleBiasedU64 clamped low out of range: %d", v)
		}
		if v := SampleBiasedU64(rng, 10, 20, 99); v < 10 || v > 20 {
			t.Fatalf("SampleBiasedU64 clamped high out of range: %d", v)
		}
		_ = SampleBiasedU64(rng, 0, math.MaxUint64, 0)
		_ = SampleBiasedU64(rng, 0, math.MaxUint64, math.MaxUint64)
		_ = SampleBiasedU64(rng, 0, math.MaxUint64, math.MaxUint64/2)
	}

	// IntervalSet inverted/out-of-range guards and Spans defensive cloning.
	var is IntervalSet
	is.Add(10)
	if is.Full(20, 10) {
		t.Fatalf("IntervalSet.Full accepted inverted range")
	}
	if _, ok := is.NearestUnexhausted(10, 20, 10); ok {
		t.Fatalf("IntervalSet.NearestUnexhausted accepted inverted range")
	}
	if _, ok := is.NearestUnexhausted(5, 10, 20); ok {
		t.Fatalf("IntervalSet.NearestUnexhausted accepted x < domLo")
	}
	if _, ok := is.NearestUnexhausted(25, 10, 20); ok {
		t.Fatalf("IntervalSet.NearestUnexhausted accepted x > domHi")
	}
	sp := is.Spans()
	sp[0].Lo = 999
	if is.Spans()[0].Lo != 10 {
		t.Fatalf("IntervalSet.Spans aliased internal slice")
	}

	// Single-value collision stepping on hasBlockedSingle for both cand < domHi and cand == domHi,
	// non-colliding passthrough, and MustExhaust ignoring custom sampleFn.
	for _, tc := range []struct{ pinned, wantStep uint64 }{{0, 1}, {500, 499}} {
		tr := newCheckedTree(t)
		w0 := tr.StartTrial(rng, 0, 0, false)
		_, _ = w0.ChooseU64(0, 500, func(*rand.Rand) uint64 { return tc.pinned }, nil)
		w0.Commit() // root is leaf with blockedSingle == tc.pinned

		// Biased sampler proposes the exact blocked single -> steps to exact neighbor (1 or 499).
		w1 := tr.StartTrial(rng, 1, 0, false)
		v, err := w1.ChooseU64(0, 500, func(*rand.Rand) uint64 { return tc.pinned }, nil)
		if err != nil || v != tc.wantStep {
			t.Fatalf("biased hasBlockedSingle(%d) got (%d,%v), want (%d,nil)", tc.pinned, v, err, tc.wantStep)
		}
		// Non-colliding proposal (42 != tc.pinned) MUST pass through untouched.
		wPass := tr.StartTrial(rng, 1, 0, false)
		vPass, err := wPass.ChooseU64(0, 500, func(*rand.Rand) uint64 { return 42 }, nil)
		if err != nil || vPass != 42 {
			t.Fatalf("non-colliding stepAroundSingle got (%d,%v), want (42,nil)", vPass, err)
		}
		// Out-of-range sampleFn proposals clamp cleanly into [10, 500].
		w2 := tr.StartTrial(rng, 2, 0, false)
		vLo, err := w2.ChooseU64(10, 500, func(*rand.Rand) uint64 { return 0 }, nil)
		if err != nil || vLo < 10 || vLo > 500 {
			t.Fatalf("sampleFn clamp-low got (%d,%v)", vLo, err)
		}
		w3 := tr.StartTrial(rng, 3, 0, false)
		vHi, err := w3.ChooseU64(10, 500, func(*rand.Rand) uint64 { return 9999 }, nil)
		if err != nil || vHi < 10 || vHi > 500 {
			t.Fatalf("sampleFn clamp-high got (%d,%v)", vHi, err)
		}
	}

	// MustExhaust MUST ignore sampleFn (sampling uniformly over unexhausted instead of pinning 0).
	mustZeroHits := 0
	for range 100 {
		v, err := newCheckedTree(t).StartTrial(rng, 0, 0, true).ChooseU64(0, 1_000_000_000, func(*rand.Rand) uint64 { return 0 }, nil)
		if err != nil {
			t.Fatalf("MustExhaust ChooseU64: %v", err)
		}
		if v == 0 {
			mustZeroHits++
		}
	}
	if mustZeroHits > 5 {
		t.Fatalf("MustExhaust honored biased sampleFn: zeroHits=%d/100", mustZeroHits)
	}

	// Out-of-range caller-supplied boundaries MUST be skipped by ChooseU64 (never escaping [domLo, domHi]).
	oobTree := newCheckedTree(t)
	if v, err := oobTree.StartTrial(rng, 0, 5, false).ChooseU64(10, 500, nil, []uint64{0, 250}); err != nil || v != 250 {
		t.Fatalf("ChooseU64 out-of-range low boundary: got (%d,%v), want (250,nil)", v, err)
	}
	if v, err := oobTree.StartTrial(rng, 0, 5, false).ChooseU64(10, 500, nil, []uint64{9999, 250}); err != nil || v != 250 {
		t.Fatalf("ChooseU64 out-of-range high boundary: got (%d,%v), want (250,nil)", v, err)
	}
	if v, err := oobTree.StartTrial(rng, 0, 5, false).ChooseU64(10, 500, nil, []uint64{0, 9999}); err != nil || v < 10 || v > 500 {
		t.Fatalf("ChooseU64 all out-of-range boundaries escaped [10,500]: got (%d,%v)", v, err)
	}

	// Large-domain uniform Step 5 single-leaf collision (hasBlockedSingle == true, sampleFn == nil):
	// cloned PCG guarantees trial 1 proposes the exact committed leaf value v5a and must step to its exact neighbor.
	step5Tree := newCheckedTree(t)
	w5a := step5Tree.StartTrial(rand.New(rand.NewPCG(777, 888)), 0, 0, false)
	v5a, err := w5a.ChooseU64(0, 500, nil, nil)
	if err != nil {
		t.Fatalf("Step 5 trial 0: %v", err)
	}
	w5a.Commit()
	w5b := step5Tree.StartTrial(rand.New(rand.NewPCG(777, 888)), 1, 0, false)
	v5b, err := w5b.ChooseU64(0, 500, nil, nil)
	want5b := v5a + 1
	if v5a == 500 {
		want5b = 499
	}
	if err != nil || v5b != want5b {
		t.Fatalf("Step 5 uniform single-leaf collision: got (%d,%v), want (%d,nil) for blocked %d", v5b, err, want5b, v5a)
	}

	// Linear scaling: 2,000 trials x 16 draws completes fast with <= 1,999 internal nodes.
	scaleTree := newCheckedTree(t)
	for trial := range 2000 {
		w := scaleTree.StartTrial(rng, trial, 500, false)
		for range 16 {
			if _, err := w.ChooseInt(-10000, 10000, 0, DistBiased); err != nil {
				t.Fatalf("scale trial %d: %v", trial, err)
			}
		}
		w.Commit()
	}
	if scaleTree.InternalNodes() > 1999 {
		t.Fatalf("scale InternalNodes()=%d > 1999", scaleTree.InternalNodes())
	}

	// Direct singleton ChooseU64 emits zero ChoiceTree steps and exhausts in 1 trial.
	singU := newCheckedTree(t)
	ws := singU.StartTrial(rng, 0, 0, true)
	if v, err := ws.ChooseU64(7, 7, nil, nil); err != nil || v != 7 {
		t.Fatalf("ChooseU64(7,7) = (%d,%v)", v, err)
	}
	ws.Commit()
	if !singU.Exhausted() {
		t.Fatalf("singleton ChooseU64 did not exhaust in 1 trial")
	}

	// Exercise ChooseBytes mixed-radix boundary phase (AUTO mode, card==2 and card>2).
	autoBytes := newCheckedTree(t)
	bAB := ir.ByteRangeAlphabet('a', 'b')
	for trial := range 6 {
		w := autoBytes.StartTrial(rng, trial, 6, false)
		if _, err := w.ChooseBytes(1, 3, LenSmall, bAB); err != nil {
			t.Fatalf("AUTO ChooseBytes(1,3) trial %d: %v", trial, err)
		}
		w.Commit()
	}

	// Exercise ChooseUint(DistBiased), ChooseFloatRank(DistBiased), and ChooseInt error propagation
	// outside the boundary phase (trialIdx >= boundCap) plus fixed-length exhausted Bytes/Runes.
	biasedTree := newCheckedTree(t)
	loF, hiF, _ := ir.Float64RangeBounds(-10.0, 10.0, 0)
	for trial := range 6 {
		w := biasedTree.StartTrial(rng, trial, 2, false)
		uv, err := w.ChooseUint(0, 1000, 0, DistBiased)
		if err != nil || uv > 1000 {
			t.Fatalf("ChooseUint(DistBiased) = (%d,%v)", uv, err)
		}
		fr, err := w.ChooseFloatRank(64, 0, loF, hiF, DistBiased)
		if err != nil || fr < loF || fr > hiF {
			t.Fatalf("ChooseFloatRank(DistBiased) = (%d,%v)", fr, err)
		}
		w.Commit()
	}

	// Exhaust fixed-length Bytes(1,1) and Runes(1,1) directly on their element rank node,
	// plus exhausted ChooseInt and ChooseLen.
	exhFixB := newCheckedTree(t)
	bAlpha := ir.ByteRangeAlphabet('a', 'b')
	for i := range 2 {
		w := exhFixB.StartTrial(rng, i, 0, true)
		if _, err := w.ChooseBytes(1, 1, LenSmall, bAlpha); err != nil {
			t.Fatalf("fixed bytes %d: %v", i, err)
		}
		w.Commit()
	}
	if _, err := exhFixB.StartTrial(rng, 2, 0, true).ChooseBytes(1, 1, LenSmall, bAlpha); err != ErrDomainExhausted {
		t.Fatalf("expected ErrDomainExhausted on exhausted fixed Bytes, got %v", err)
	}

	exhFixR := newCheckedTree(t)
	rAlpha := ir.CustomRuneAlphabet("ab")
	for i := range 2 {
		w := exhFixR.StartTrial(rng, i, 0, true)
		if _, err := w.ChooseRunes(1, 1, LenSmall, rAlpha); err != nil {
			t.Fatalf("fixed runes %d: %v", i, err)
		}
		w.Commit()
	}
	if _, err := exhFixR.StartTrial(rng, 2, 0, true).ChooseRunes(1, 1, LenSmall, rAlpha); err != ErrDomainExhausted {
		t.Fatalf("expected ErrDomainExhausted on exhausted fixed Runes, got %v", err)
	}

	exhInt := newCheckedTree(t)
	for i := range 2 {
		w := exhInt.StartTrial(rng, i, 0, true)
		if _, err := w.ChooseInt(0, 1, 0, DistUniform); err != nil {
			t.Fatalf("int %d: %v", i, err)
		}
		w.Commit()
	}
	if _, err := exhInt.StartTrial(rng, 2, 0, true).ChooseInt(0, 1, 0, DistUniform); err != ErrDomainExhausted {
		t.Fatalf("expected ErrDomainExhausted on exhausted ChooseInt, got %v", err)
	}

	// Verify ChooseBytes/ChooseRunes/ChooseRune propagate ErrDomainExhausted on exhausted length/element nodes.
	exhLenTree := newCheckedTree(t)
	for i := range 3 {
		w := exhLenTree.StartTrial(rng, i, 0, true)
		if _, err := w.ChooseBytes(0, 1, LenSmall, bAlpha); err != nil {
			t.Fatalf("bytes exh %d: %v", i, err)
		}
		w.Commit()
	}
	wExh := exhLenTree.StartTrial(rng, 3, 0, true)
	if _, err := wExh.ChooseBytes(0, 1, LenSmall, bAlpha); err != ErrDomainExhausted {
		t.Fatalf("expected ErrDomainExhausted on exhausted Bytes, got %v", err)
	}
	// Same for Runes and Rune.
	exhRTree := newCheckedTree(t)
	for i := range 3 {
		w := exhRTree.StartTrial(rng, i, 0, true)
		if _, err := w.ChooseRunes(0, 1, LenSmall, rAlpha); err != nil {
			t.Fatalf("runes exh %d: %v", i, err)
		}
		w.Commit()
	}
	wRExh := exhRTree.StartTrial(rng, 3, 0, true)
	if _, err := wRExh.ChooseRunes(0, 1, LenSmall, rAlpha); err != ErrDomainExhausted {
		t.Fatalf("expected ErrDomainExhausted on exhausted Runes, got %v", err)
	}
	exhSingleR := newCheckedTree(t)
	for i := range 2 {
		w := exhSingleR.StartTrial(rng, i, 0, true)
		if _, err := w.ChooseRune(rAlpha); err != nil {
			t.Fatalf("rune exh %d: %v", i, err)
		}
		w.Commit()
	}
	wSExh := exhSingleR.StartTrial(rng, 2, 0, true)
	if _, err := wSExh.ChooseRune(rAlpha); err != ErrDomainExhausted {
		t.Fatalf("expected ErrDomainExhausted on exhausted Rune, got %v", err)
	}

	// Cross-namespace isolation between isValue (overflow Bytes/Runes) and !isValue (numeric/choice)
	// nodes when a non-deterministic property diverges at an existing prefix or internal branch node:
	// 1. isValue leaf & branch followed by !isValue ChooseUint(1, 2) + RewindReject + Commit (must not
	//    treat intern IDs 1, 2 as exhausted uints or panic on Uint64N(0)).
	nsTree1 := newCheckedTree(t)
	wns0 := nsTree1.StartTrial(rng, 0, 2, false)
	if _, err := wns0.ChooseBytes(300, 300, LenSmall, ir.FullByteAlphabet()); err != nil {
		t.Fatal(err)
	}
	wns0.Commit() // root is 1-step isValue leaf (ChoiceKey(1))

	// Diverge against 1-step isValue prefix leaf with !isValue key=1 + RewindReject + Commit:
	wnsPref := nsTree1.StartTrial(rng, 0, 0, false)
	if u, err := wnsPref.ChooseU64(1, 2, func(*rand.Rand) uint64 { return 1 }, nil); err != nil || u != 1 {
		t.Fatalf("isValue leaf -> ChooseU64(1,2) = (%d,%v), want 1", u, err)
	}
	mDiv := wnsPref.Mark()
	_, _ = wnsPref.ChooseBool(0.5)
	if wnsPref.RewindReject(mDiv) {
		t.Fatalf("diverged RewindReject falsely reported subtree exhausted")
	}
	wnsPref.Commit() // ignored at mismatched prefix without splitting isValue leaf on key=1
	if nsTree1.InternalNodes() != 0 || nsTree1.Exhausted() {
		t.Fatalf("diverged !isValue commit corrupted isValue prefix leaf: internal=%d exh=%v", nsTree1.InternalNodes(), nsTree1.Exhausted())
	}

	wns1 := nsTree1.StartTrial(rng, 1, 2, false)
	if _, err := wns1.ChooseBytes(300, 300, LenSmall, ir.FullByteAlphabet()); err != nil {
		t.Fatal(err)
	}
	wns1.Commit() // splits root into isValue internal branch with exhausted children {1, 2}

	// Diverge against isValue internal branch with ChooseUint(1, 2) and ChooseUint(3, 4)
	// (must NOT panic on Uint64N(0) or allocate bogus !isValue children under an isValue branch!):
	wantNodes1 := len(nsTree1.raw.nodes)
	wns2 := nsTree1.StartTrial(rng, 2, 2, false)
	if u, err := wns2.ChooseUint(1, 2, 1, DistUniform); err != nil || (u != 1 && u != 2) {
		t.Fatalf("isValue branch -> ChooseUint(1,2) = (%d,%v)", u, err)
	}
	wns2.Commit()
	wns3 := nsTree1.StartTrial(rng, 3, 2, false)
	if u, err := wns3.ChooseUint(3, 4, 3, DistUniform); err != nil || (u != 3 && u != 4) {
		t.Fatalf("isValue branch -> ChooseUint(3,4) = (%d,%v)", u, err)
	}
	wns3.Commit()
	if len(nsTree1.raw.nodes) != wantNodes1 {
		t.Fatalf("diverged !isValue commits allocated nodes under isValue branch: got %d, want %d", len(nsTree1.raw.nodes), wantNodes1)
	}

	// 2. !isValue finite branch [0, 1] with child 0 exhausted and child 1 having Bool=false exhausted
	//    followed by divergent isValue ChooseBytes(300, 300) (ChoiceKey(1)):
	//    (a) stepCursor must diverge (so boundary trial 0 Bool still picks false),
	//    (b) committing [ChoiceKey(1), Bool=true] or 1-step [ChoiceKey(1)] must NOT touch !isValue child 1!
	nsTree2 := newCheckedTree(t)
	wnu0 := nsTree2.StartTrial(rng, 0, 0, false)
	_, _ = wnu0.ChooseU64(0, 1, func(*rand.Rand) uint64 { return 0 }, nil)
	wnu0.Commit() // child 0 exhausted (1-step leaf)

	wnu1 := nsTree2.StartTrial(rng, 0, 10, false)
	_, _ = wnu1.ChooseU64(0, 1, func(*rand.Rand) uint64 { return 1 }, nil)
	_, _ = wnu1.ChooseBool(0.5) // boundary trial 0 -> false (key=0)
	wnu1.Commit()               // root is !isValue branch [0, 1], child 1 has Bool=false exhausted and Bool=true unexhausted

	wnuDiv := nsTree2.StartTrial(rng, 0, 10, false)
	firstBytes, err := wnuDiv.ChooseBytes(300, 300, LenSmall, ir.FullByteAlphabet()) // ChoiceKey(1), isValue=true
	if err != nil {
		t.Fatal(err)
	}
	if b, err := wnuDiv.ChooseBool(0.5); err != nil || b {
		t.Fatalf("divergent stepCursor stepped into !isValue branch child 1: got (%v,%v), want false", b, err)
	}
	wnuDiv.Abort()

	wnuCommit := nsTree2.StartTrial(rng, 1, 10, false) // boundary trial 1 -> Bool=true
	wnuCommit.SetHint(&stubHintSource{bytesV: [][]byte{firstBytes}})
	if _, err := wnuCommit.ChooseBytes(300, 300, LenSmall, ir.FullByteAlphabet()); err != nil {
		t.Fatal(err)
	}
	wnuCommit.SetHintEnabled(false)
	if b, err := wnuCommit.ChooseBool(0.5); err != nil || !b {
		t.Fatalf("boundary trial 1 Bool = (%v,%v), want true", b, err)
	}
	wnuCommit.Commit() // [ChoiceKey(1), true] must NOT enter !isValue child 1 or exhaust nsTree2!
	if nsTree2.Exhausted() {
		t.Fatalf("divergent 2-step isValue commit falsely marked finite !isValue tree exhausted")
	}

	// Also cover !isValue branch [0, 2] where children 0 and 2 are exhausted and child 1 is noNode:
	// a 1-step isValue ChooseBytes(300, 300) (ChoiceKey(1)) must NOT create child 1 or exhaust [0, 2]!
	nsTree2b := newCheckedTree(t)
	for _, k := range []uint64{0, 2} {
		wk := nsTree2b.StartTrial(rng, 0, 0, false)
		_, _ = wk.ChooseU64(0, 2, func(*rand.Rand) uint64 { return k }, nil)
		wk.Commit()
	}
	wkDiv := nsTree2b.StartTrial(rng, 2, 2, false)
	if _, err := wkDiv.ChooseBytes(300, 300, LenSmall, ir.FullByteAlphabet()); err != nil {
		t.Fatal(err)
	}
	wkDiv.Commit()
	if nsTree2b.Exhausted() {
		t.Fatalf("divergent 1-step isValue commit created noNode child 1 and falsely exhausted [0, 2]")
	}

	// 3. Symmetric 1-step, 2-step, branch, and exhausted-root RewindReject isolation across both directions:
	wantBytes := bytes.Repeat([]byte{'z'}, 300)

	// 3a. 1-step !isValue prefix leaf [key=1] on [1, 2] -> hinted isValue ChoiceKey(1) must return wantBytes
	//     (nodeState !ps.isValue && wantValue) and 1-step !isValue [key=0] on [0, 1] -> 1-step isValue ChoiceKey(1)
	//     commit must not splitAtPrefix or exhaust (insert !prefixSlab.isValue && path.isValue).
	nsOneU := newCheckedTree(t)
	w1u := nsOneU.StartTrial(rng, 0, 0, false)
	_, _ = w1u.ChooseU64(1, 2, func(*rand.Rand) uint64 { return 1 }, nil)
	w1u.Commit()
	w1uHint := nsOneU.StartTrial(rng, 0, 10, false)
	w1uHint.SetHint(&stubHintSource{bytesV: [][]byte{wantBytes}})
	if bs, err := w1uHint.ChooseBytes(300, 300, LenSmall, ir.FullByteAlphabet()); err != nil || !bytes.Equal(bs, wantBytes) {
		t.Fatalf("1-step !isValue leaf leaked blockedSingle=1 onto hinted isValue ChoiceKey(1)")
	}
	w1uHint.Commit()
	if nsOneU.InternalNodes() != 0 || nsOneU.Exhausted() {
		t.Fatalf("1-step !isValue leaf corrupted by isValue commit: internal=%d exh=%v", nsOneU.InternalNodes(), nsOneU.Exhausted())
	}

	nsOneU0 := newCheckedTree(t)
	w1u0 := nsOneU0.StartTrial(rng, 0, 0, false)
	_, _ = w1u0.ChooseU64(0, 1, func(*rand.Rand) uint64 { return 0 }, nil)
	w1u0.Commit()
	w1u0Div := nsOneU0.StartTrial(rng, 0, 0, false)
	if _, err := w1u0Div.ChooseBytes(300, 300, LenSmall, ir.FullByteAlphabet()); err != nil {
		t.Fatal(err)
	}
	w1u0Div.Commit()
	if nsOneU0.InternalNodes() != 0 || nsOneU0.Exhausted() {
		t.Fatalf("1-step !isValue [0] leaf split by isValue ChoiceKey(1): internal=%d exh=%v", nsOneU0.InternalNodes(), nsOneU0.Exhausted())
	}

	// 3b. 2-step !isValue prefix leaf [1, false] & !isValue branch with exhausted child 1 -> isValue ChoiceKey(1).
	nsTree3 := newCheckedTree(t)
	wnp0 := nsTree3.StartTrial(rng, 0, 10, false)
	_, _ = wnp0.ChooseU64(1, 2, func(*rand.Rand) uint64 { return 1 }, nil)
	_, _ = wnp0.ChooseBool(0.5) // boundary trial 0 -> false (0)
	wnp0.Commit()               // 2-step !isValue prefix leaf [key=1, key=0]

	wnpPref := nsTree3.StartTrial(rng, 0, 10, false)
	wnpPref.SetHint(&stubHintSource{bytesV: [][]byte{wantBytes}})
	if bs, err := wnpPref.ChooseBytes(300, 300, LenSmall, ir.FullByteAlphabet()); err != nil || !bytes.Equal(bs, wantBytes) {
		t.Fatalf("isValue hint at !isValue prefix leaf failed (err=%v)", err)
	}
	if b, err := wnpPref.ChooseBool(0.5); err != nil || b {
		t.Fatalf("stepCursor matched !isValue prefix step key=1 on isValue step: got (%v,%v), want false", b, err)
	}
	wnpPref.Abort()

	// Commit [ChoiceKey(1) (isValue), Bool=true] against 2-step !isValue leaf [key=1, key=0]: must NOT split leaf!
	wnpPrefCommit := nsTree3.StartTrial(rng, 1, 10, false)
	wnpPrefCommit.SetHint(&stubHintSource{bytesV: [][]byte{wantBytes}})
	_, _ = wnpPrefCommit.ChooseBytes(300, 300, LenSmall, ir.FullByteAlphabet())
	wnpPrefCommit.SetHintEnabled(false)
	_, _ = wnpPrefCommit.ChooseBool(0.5) // true
	wnpPrefCommit.Commit()
	if nsTree3.InternalNodes() != 0 {
		t.Fatalf("diverged isValue commit split 2-step !isValue prefix leaf: internal=%d", nsTree3.InternalNodes())
	}

	// Split nsTree3 root into !isValue internal branch with child 1 FULLY exhausted (Bool false+true)
	// and child 2 unexhausted, then verify hinted isValue ChoiceKey(1) is NOT treated as exhausted!
	wnp1 := nsTree3.StartTrial(rng, 1, 10, false)
	_, _ = wnp1.ChooseU64(1, 2, func(*rand.Rand) uint64 { return 1 }, nil)
	_, _ = wnp1.ChooseBool(0.5) // true -> child 1 is now fully exhausted!
	wnp1.Commit()
	wnp2 := nsTree3.StartTrial(rng, 0, 0, false)
	_, _ = wnp2.ChooseU64(1, 2, func(*rand.Rand) uint64 { return 2 }, nil)
	_, _ = wnp2.ChooseBool(0.5)
	wnp2.Commit() // root is !isValue branch [1, 2] where child 1 is EXHAUSTED!

	wnpBr := nsTree3.StartTrial(rng, 0, 10, false)
	wnpBr.SetHint(&stubHintSource{bytesV: [][]byte{wantBytes}})
	if bs, err := wnpBr.ChooseBytes(300, 300, LenSmall, ir.FullByteAlphabet()); err != nil || !bytes.Equal(bs, wantBytes) {
		t.Fatalf("nodeState(true) leaked !isValue exhausted child 1 onto hinted isValue ChoiceKey(1)")
	}
	wnpBr.Abort()

	// 3c. Reverse 2-step isValue prefix leaf [Bytes#1, false] & isValue internal branch
	//     {[Bytes#1, false], [Bytes#2, false]} -> !isValue [key=1, Bool] (stepCursor & insert).
	nsRevV := newCheckedTree(t)
	wrv0 := nsRevV.StartTrial(rng, 0, 10, false)
	_, _ = wrv0.ChooseBytes(300, 300, LenSmall, ir.FullByteAlphabet()) // ChoiceKey(1), isValue=true
	_, _ = wrv0.ChooseBool(0.5)                                        // false
	wrv0.Commit()                                                      // 2-step isValue-led prefix leaf

	wrvPref := nsRevV.StartTrial(rng, 0, 10, false)
	_, _ = wrvPref.ChooseU64(1, 2, func(*rand.Rand) uint64 { return 1 }, nil)
	if b, err := wrvPref.ChooseBool(0.5); err != nil || b {
		t.Fatalf("stepCursor matched isValue prefix step key=1 on !isValue step: got (%v,%v), want false", b, err)
	}
	wrvPref.Abort()

	wrvPrefCommit := nsRevV.StartTrial(rng, 1, 10, false)
	_, _ = wrvPrefCommit.ChooseU64(1, 2, func(*rand.Rand) uint64 { return 1 }, nil)
	_, _ = wrvPrefCommit.ChooseBool(0.5) // true
	wrvPrefCommit.Commit()
	if nsRevV.InternalNodes() != 0 {
		t.Fatalf("diverged !isValue commit split 2-step isValue prefix leaf: internal=%d", nsRevV.InternalNodes())
	}

	wrv1 := nsRevV.StartTrial(rng, 2, 10, false) // boundary trial 2 % 2 == 0 -> Bool=false, fills[0]=0 vs fills[1]=255
	wrv1.SetHint(&stubHintSource{bytesV: [][]byte{bytes.Repeat([]byte{'q'}, 300)}})
	_, _ = wrv1.ChooseBytes(300, 300, LenSmall, ir.FullByteAlphabet()) // ChoiceKey(2), isValue=true
	wrv1.SetHintEnabled(false)
	_, _ = wrv1.ChooseBool(0.5) // false
	wrv1.Commit()               // splits root into isValue branch {1 -> [false], 2 -> [false]}

	wrvBr := nsRevV.StartTrial(rng, 0, 10, false)
	_, _ = wrvBr.ChooseU64(1, 2, func(*rand.Rand) uint64 { return 1 }, nil)
	if b, err := wrvBr.ChooseBool(0.5); err != nil || b {
		t.Fatalf("stepCursor descended into isValue branch child 1 on !isValue step: got (%v,%v), want false", b, err)
	}
	wrvBr.Abort()

	// 3d. Exhausted !isValue branch root (prefixLen == 0, branchExh == true) followed by divergent
	//     isValue step + Mark + RewindReject must return localExhausted == false (isCurrentSubtreeExhausted w.diverged).
	nsExhRoot := newCheckedTree(t)
	for _, k := range []uint64{0, 1} {
		we := nsExhRoot.StartTrial(rng, 0, 0, false)
		_, _ = we.ChooseU64(0, 1, func(*rand.Rand) uint64 { return k }, nil)
		we.Commit()
	}
	if !nsExhRoot.Exhausted() {
		t.Fatalf("expected nsExhRoot exhausted")
	}
	weDiv := nsExhRoot.StartTrial(rng, 0, 0, false)
	_, _ = weDiv.ChooseBytes(300, 300, LenSmall, ir.FullByteAlphabet())
	mExh := weDiv.Mark()
	_, _ = weDiv.ChooseBool(0.5)
	if weDiv.RewindReject(mExh) {
		t.Fatalf("diverged RewindReject at exhausted !isValue root falsely reported localExhausted=true")
	}
	weDiv.Abort()

	// 4. SampleU64 and SampleWeightedChoice direct totality across nil allow, empty/zero weights,
	//    zero-weight firstPos at recDepth=15, recDepth < 4, recDepth=5 otherScale*otherTotal, and recDepth >= 16/17.
	for range 20 {
		if u := SampleU64(rng, 10, 20, 10, DistUniform); u < 10 || u > 20 {
			t.Fatalf("SampleU64 uniform = %d", u)
		}
		if b := SampleU64(rng, 10, 20, 12, DistBiased); b < 10 || b > 20 {
			t.Fatalf("SampleU64 biased = %d", b)
		}
	}
	if arm, ok := SampleWeightedChoice(rng, []uint32{0, 0}, 0, 0, DefaultMaxRecDepth, nil); ok || arm != 0 {
		t.Fatalf("SampleWeightedChoice all-zero = (%d,%v), want (0,false)", arm, ok)
	}
	for _, d := range []int{16, 17, 30} {
		for range 10 {
			if arm, ok := SampleWeightedChoice(rng, []uint32{0, 2, 50000}, 1, d, DefaultMaxRecDepth, nil); !ok || arm != 1 {
				t.Fatalf("SampleWeightedChoice recDepth=%d = (%d,%v), want forced firstPos=1", d, arm, ok)
			}
		}
	}
	for range 20 {
		if arm, ok := SampleWeightedChoice(rng, []uint32{0, 5, 5}, 0, 15, DefaultMaxRecDepth, nil); !ok || arm == 0 {
			t.Fatalf("SampleWeightedChoice zero-weight firstPos=0 picked arm (%d,%v)", arm, ok)
		}
	}
	if arm, ok := SampleWeightedChoice(rng, []uint32{0, 2, 500}, 1, 20, DefaultMaxRecDepth, func(i int) bool { return i != 1 }); !ok || arm != 2 {
		t.Fatalf("SampleWeightedChoice recDepth=20 with disallowed firstPos = (%d,%v), want (2,true)", arm, ok)
	}
	sparseW := []uint32{0, 2, 0, 5, 0}
	for range 20 {
		arm, ok := SampleWeightedChoice(rng, sparseW, 1, 0, DefaultMaxRecDepth, func(i int) bool {
			if sparseW[i] == 0 {
				t.Fatalf("SampleWeightedChoice invoked allow on zero-weight arm %d", i)
			}
			return true
		})
		if !ok || (arm != 1 && arm != 3) {
			t.Fatalf("SampleWeightedChoice sparse = (%d,%v)", arm, ok)
		}
	}
	arm1AtD5 := 0
	for range 400 {
		if arm, ok := SampleWeightedChoice(rng, []uint32{100, 100}, 0, 5, DefaultMaxRecDepth, nil); !ok {
			t.Fatalf("SampleWeightedChoice d=5 failed")
		} else if arm == 1 {
			arm1AtD5++
		}
	}
	// At recDepth=5: effFirst = 1300+200 = 1500, otherScale*otherTotal = 11*100 = 1100 -> P(arm1) = 1100/2600 = 42.3%.
	if arm1AtD5 < 100 || arm1AtD5 > 240 {
		t.Fatalf("SampleWeightedChoice d=5 otherScale*otherTotal broken: arm1=%d/400", arm1AtD5)
	}
	hitsD3, hitsD4 := 0, 0
	for range 200 {
		if arm, ok := SampleWeightedChoice(rng, []uint32{0, 1, 10000}, 1, 3, DefaultMaxRecDepth, nil); !ok || (arm != 1 && arm != 2) {
			t.Fatalf("SampleWeightedChoice d=3 = (%d,%v)", arm, ok)
		} else if arm == 1 {
			hitsD3++
		}
		if arm, ok := SampleWeightedChoice(rng, []uint32{0, 1, 10000}, 1, 4, DefaultMaxRecDepth, nil); !ok || (arm != 1 && arm != 2) {
			t.Fatalf("SampleWeightedChoice d=4 = (%d,%v)", arm, ok)
		} else if arm == 1 {
			hitsD4++
		}
	}
	if hitsD3 > 3 || hitsD4 < 5 {
		t.Fatalf("SampleWeightedChoice depth-4 onset violated: d3=%d/200 d4=%d/200", hitsD3, hitsD4)
	}

	// 5. SampleUniformFloatRank and SampleFloatRank totality across float32/float64,
	//    same-sign and opposite-sign extreme [-MaxFloat, +MaxFloat] intervals,
	//    single-rounding subnormal intervals (FloatSubnormal enabled: 4-rank [-eps,+eps]
	//    zero-sign preservation and even/odd parity coverage on [-minNorm,+minNorm]),
	//    [-0.0, +0.0] equal-value fallback, independent non-finite/out-of-domain fallbacks,
	//    and asymmetric subnormal-gap rounding when FloatSubnormal is disabled.
	if r := SampleUniformFloatRank(rng, 64, 0, 10, 5); r != 10 {
		t.Fatalf("SampleUniformFloatRank inverted bounds = %d, want 10", r)
	}
	if r := SampleUniformFloatRank(rng, 64, 0, 10, 10); r != 10 {
		t.Fatalf("SampleUniformFloatRank singleton bounds = %d, want 10", r)
	}
	for range 20 {
		if r := SampleFloatRank(rng, 16, 0, 7, 20, DistBiased); r != 7 {
			t.Fatalf("SampleFloatRank invalid bits DistBiased = %d, want 7", r)
		}
	}
	sawInvalidBitsInterior := false
	for range 20 {
		r := SampleFloatRank(rng, 16, 0, 7, 20, DistUniform)
		if r < 7 || r > 20 {
			t.Fatalf("SampleFloatRank invalid bits DistUniform = %d", r)
		}
		if r > 7 && r < 20 {
			sawInvalidBitsInterior = true
		}
	}
	if !sawInvalidBitsInterior {
		t.Fatalf("SampleFloatRank invalid bits DistUniform never drew interior rank")
	}

	// Independent fallback disjuncts:
	// (a) valid bits=64 with minRank <= spaceMax < maxRank (!ok == true while lo is valid),
	// (b) math.IsNaN(hi) with finite lo,
	// (c) math.IsInf(lo, -1) with finite hi,
	// (d) math.IsInf(hi, +1) with finite lo,
	// (e) lo == hi on [-0.0, +0.0].
	spaceMax64, _ := ir.FloatMaxRank(64, 0)
	sawAboveSpace := false
	for range 30 {
		r := SampleUniformFloatRank(rng, 64, 0, spaceMax64-10, spaceMax64+100)
		if r > spaceMax64 {
			sawAboveSpace = true
		}
	}
	if !sawAboveSpace {
		t.Fatalf("SampleUniformFloatRank 64-bit out-of-space maxRank failed to fall back to uniform rank")
	}

	spaceMax32, _ := ir.FloatMaxRank(32, 0)
	sawAboveSpace32 := false
	for range 30 {
		r := SampleUniformFloatRank(rng, 32, 0, spaceMax32-10, spaceMax32+100)
		if r > spaceMax32 {
			sawAboveSpace32 = true
		}
	}
	if !sawAboveSpace32 {
		t.Fatalf("SampleUniformFloatRank 32-bit out-of-space maxRank failed to fall back to uniform rank")
	}

	rOneNaN, _ := ir.Float64ToRank(1.0, ir.FloatNaN)
	maxOnlyNaN, _ := ir.FloatMaxRank(64, ir.FloatNaN)
	sawNaNInterior := false
	for range 30 {
		r := SampleUniformFloatRank(rng, 64, ir.FloatNaN, rOneNaN, maxOnlyNaN)
		if r < rOneNaN || r > maxOnlyNaN {
			t.Fatalf("SampleUniformFloatRank([1,NaN]) = %d outside [%d,%d]", r, rOneNaN, maxOnlyNaN)
		}
		if r > rOneNaN && r < maxOnlyNaN {
			sawNaNInterior = true
		}
	}
	if !sawNaNInterior {
		t.Fatalf("SampleUniformFloatRank([1,NaN]) collapsed instead of rank-uniform fallback")
	}

	rPosOneInf, _ := ir.Float64ToRank(1.0, ir.FloatInf)
	rNegOneInf, _ := ir.Float64ToRank(-1.0, ir.FloatInf)
	maxOnlyInf, _ := ir.FloatMaxRank(64, ir.FloatInf)
	sawNegInfInterior, sawPosInfInterior := false, false
	for range 30 {
		rLo := SampleUniformFloatRank(rng, 64, ir.FloatInf, 0, rPosOneInf)
		if rLo > rPosOneInf {
			t.Fatalf("SampleUniformFloatRank([-Inf,1]) = %d > %d", rLo, rPosOneInf)
		}
		if rLo > 0 && rLo < rPosOneInf {
			sawNegInfInterior = true
		}
		rHi := SampleUniformFloatRank(rng, 64, ir.FloatInf, rNegOneInf, maxOnlyInf)
		if rHi < rNegOneInf || rHi > maxOnlyInf {
			t.Fatalf("SampleUniformFloatRank([-1,+Inf]) = %d outside [%d,%d]", rHi, rNegOneInf, maxOnlyInf)
		}
		if rHi > rNegOneInf && rHi < maxOnlyInf {
			sawPosInfInterior = true
		}
	}
	if !sawNegInfInterior || !sawPosInfInterior {
		t.Fatalf("SampleUniformFloatRank Inf fallback collapsed: negInfInt=%v posInfInt=%v",
			sawNegInfInterior, sawPosInfInterior)
	}

	negZ64, _ := ir.FloatNegZeroRank(64, 0)
	posZ64, _ := ir.FloatPosZeroRank(64, 0)
	sawNegZ, sawPosZ := false, false
	for range 40 {
		r := SampleUniformFloatRank(rng, 64, 0, negZ64, posZ64)
		if r == negZ64 {
			sawNegZ = true
		} else if r == posZ64 {
			sawPosZ = true
		} else {
			t.Fatalf("SampleUniformFloatRank([-0,+0]) = %d", r)
		}
	}
	if !sawNegZ || !sawPosZ {
		t.Fatalf("SampleUniformFloatRank([-0,+0]) missed sign: neg=%v pos=%v", sawNegZ, sawPosZ)
	}

	// Real-interval uniform distribution at BOTH 64-bit and 32-bit widths,
	// plus extreme [-MaxFloat64, +MaxFloat64] (Inf span branch) and [-MaxFloat32, +MaxFloat32].
	loPos64, hiPos64, _ := ir.Float64RangeBounds(10.0, 90.0, 0)
	upperHalf64 := 0
	sawBiasedInterior := false
	for range 200 {
		ru := SampleFloatRank(rng, 64, 0, loPos64, hiPos64, DistUniform)
		rb := SampleFloatRank(rng, 64, 0, loPos64, hiPos64, DistBiased)
		if ru < loPos64 || ru > hiPos64 || rb < loPos64 || rb > hiPos64 {
			t.Fatalf("SampleFloatRank64 out of bounds: ru=%d rb=%d [%d,%d]", ru, rb, loPos64, hiPos64)
		}
		if rb > loPos64 {
			sawBiasedInterior = true
		}
		if fv, _ := ir.RankToFloat64(ru, 0); fv >= 50.0 {
			upperHalf64++
		}
	}
	if !sawBiasedInterior || upperHalf64 < 65 || upperHalf64 > 135 {
		t.Fatalf("SampleFloatRank64([10,90]) interior=%v upperHalf=%d/200, want true & ~100", sawBiasedInterior, upperHalf64)
	}

	// SampleFloatRank(..., DistBiased) with non-zero flags (FloatSubnormal shifts rank(+0.0) by 2^52-1)
	// must concentrate strongly around rank(+0.0, FloatSubnormal) rather than uniform or flags=0 target!
	loBiasSub, hiBiasSub, _ := ir.Float64RangeBounds(-1e6, 1e6, ir.FloatSubnormal)
	tgtBiasSub, _ := ir.FloatShrinkTargetRank(64, ir.FloatSubnormal, loBiasSub, hiBiasSub)
	nearBiasSub := 0
	for range 200 {
		rb := SampleFloatRank(rng, 64, ir.FloatSubnormal, loBiasSub, hiBiasSub, DistBiased)
		var dist uint64
		if rb >= tgtBiasSub {
			dist = rb - tgtBiasSub
		} else {
			dist = tgtBiasSub - rb
		}
		if dist <= 1<<40 {
			nearBiasSub++
		}
	}
	if nearBiasSub < 25 {
		t.Fatalf("SampleFloatRank(64, FloatSubnormal, DistBiased) near target(+0.0) = %d/200, want >= 25", nearBiasSub)
	}

	loBiasSub32, hiBiasSub32, _ := ir.Float32RangeBounds(-1e6, 1e6, ir.FloatSubnormal)
	tgtBiasSub32, _ := ir.FloatShrinkTargetRank(32, ir.FloatSubnormal, loBiasSub32, hiBiasSub32)
	nearBiasSub32 := 0
	for range 200 {
		rb := SampleFloatRank(rng, 32, ir.FloatSubnormal, loBiasSub32, hiBiasSub32, DistBiased)
		var dist uint64
		if rb >= tgtBiasSub32 {
			dist = rb - tgtBiasSub32
		} else {
			dist = tgtBiasSub32 - rb
		}
		if dist <= 1<<18 {
			nearBiasSub32++
		}
	}
	if nearBiasSub32 < 25 {
		t.Fatalf("SampleFloatRank(32, FloatSubnormal, DistBiased) near target(+0.0) = %d/200, want >= 25", nearBiasSub32)
	}

	loPos32, hiPos32, _ := ir.Float32RangeBounds(10.0, 90.0, 0)
	upperHalf32 := 0
	for range 200 {
		ru := SampleUniformFloatRank(rng, 32, 0, loPos32, hiPos32)
		if ru < loPos32 || ru > hiPos32 {
			t.Fatalf("SampleUniformFloatRank32 out of bounds: %d not in [%d,%d]", ru, loPos32, hiPos32)
		}
		if fv, _ := ir.RankToFloat32(ru, 0); fv >= 50.0 {
			upperHalf32++
		}
	}
	if upperHalf32 < 65 || upperHalf32 > 135 {
		t.Fatalf("SampleUniformFloatRank32([10,90]) upperHalf=%d/200, want ~100", upperHalf32)
	}

	loMax64, hiMax64, _ := ir.Float64RangeBounds(-math.MaxFloat64, math.MaxFloat64, 0)
	posExtreme64 := 0
	for range 160 {
		r := SampleUniformFloatRank(rng, 64, 0, loMax64, hiMax64)
		fv, ok := ir.RankToFloat64(r, 0)
		if !ok || math.IsNaN(fv) || math.IsInf(fv, 0) {
			t.Fatalf("SampleUniformFloatRank([-MaxFloat64,+MaxFloat64]) produced (%v,%v)", fv, ok)
		}
		if fv > 0 {
			posExtreme64++
		}
	}
	if posExtreme64 < 45 || posExtreme64 > 115 {
		t.Fatalf("SampleUniformFloatRank([-MaxFloat64,+MaxFloat64]) pos=%d/160", posExtreme64)
	}

	loMax32, hiMax32, _ := ir.Float32RangeBounds(-math.MaxFloat32, math.MaxFloat32, 0)
	posExtreme32 := 0
	for range 160 {
		r := SampleUniformFloatRank(rng, 32, 0, loMax32, hiMax32)
		fv, ok := ir.RankToFloat32(r, 0)
		if !ok || math.IsNaN(float64(fv)) || math.IsInf(float64(fv), 0) {
			t.Fatalf("SampleUniformFloatRank([-MaxFloat32,+MaxFloat32]) produced (%v,%v)", fv, ok)
		}
		if fv > 0 {
			posExtreme32++
		}
	}
	if posExtreme32 < 45 || posExtreme32 > 115 {
		t.Fatalf("SampleUniformFloatRank([-MaxFloat32,+MaxFloat32]) pos=%d/160", posExtreme32)
	}

	// Single-rounding subnormal intervals with FloatSubnormal enabled:
	// 1) 64-bit & 32-bit [-SmallestNonzero, +SmallestNonzero] (4 legal ranks, 25% each, preserving -0.0 vs +0.0),
	// 2) Asymmetric [-3*eps64, +eps64] (zero crossing at u = 0.75: ~50% negative subnormals, ~25% -0.0 or -eps,
	//    verifying u < (-lo)/span zero-sign threshold at u > 0.5),
	// 3) 64-bit [-minNorm64, +minNorm64] with FloatSubnormal hitting both even and odd subnormal ranks (~50% each).
	loEps64, hiEps64, _ := ir.Float64RangeBounds(-math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64, ir.FloatSubnormal)
	var eps64Counts [4]int
	for range 400 {
		r := SampleUniformFloatRank(rng, 64, ir.FloatSubnormal, loEps64, hiEps64)
		if r < loEps64 || r > hiEps64 {
			t.Fatalf("64-bit [-eps,+eps] rank %d outside [%d,%d]", r, loEps64, hiEps64)
		}
		eps64Counts[r-loEps64]++
	}
	for i, c := range eps64Counts {
		if c < 60 || c > 145 {
			t.Fatalf("64-bit [-eps,+eps] rank offset %d count = %d/400 (counts=%v), want ~100 each", i, c, eps64Counts)
		}
	}

	loAsymEps64, hiAsymEps64, _ := ir.Float64RangeBounds(-3*math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64, ir.FloatSubnormal)
	negZeroSub64, _ := ir.FloatNegZeroRank(64, ir.FloatSubnormal)
	posZeroSub64, _ := ir.FloatPosZeroRank(64, ir.FloatSubnormal)
	negZeroHits, posZeroHits := 0, 0
	for range 600 {
		r := SampleUniformFloatRank(rng, 64, ir.FloatSubnormal, loAsymEps64, hiAsymEps64)
		if r == negZeroSub64 {
			negZeroHits++
		} else if r == posZeroSub64 {
			posZeroHits++
		}
	}
	// Span = 4*eps64: (-0.5*eps64, 0) -> -0.0 (1/8 = 75/600), and (0, +0.5*eps64) -> +0.0 (1/8 = 75/600).
	// Critically, -0.0 falls inside u in (0.625, 0.75) where u > 0.5, exercising hi - (1-u)*span == 0 with u < (-lo)/span!
	if negZeroHits < 35 || negZeroHits > 125 || posZeroHits < 35 || posZeroHits > 125 {
		t.Fatalf("64-bit [-3*eps,+eps] zero-sign balance broken: -0.0=%d/600 +0.0=%d/600 (want ~75 each)",
			negZeroHits, posZeroHits)
	}

	loEps32, hiEps32, _ := ir.Float32RangeBounds(-math.SmallestNonzeroFloat32, math.SmallestNonzeroFloat32, ir.FloatSubnormal)
	var eps32Counts [4]int
	for range 400 {
		r := SampleUniformFloatRank(rng, 32, ir.FloatSubnormal, loEps32, hiEps32)
		if r < loEps32 || r > hiEps32 {
			t.Fatalf("32-bit [-eps,+eps] rank %d outside [%d,%d]", r, loEps32, hiEps32)
		}
		eps32Counts[r-loEps32]++
	}
	for i, c := range eps32Counts {
		if c < 60 || c > 145 {
			t.Fatalf("32-bit [-eps,+eps] rank offset %d count = %d/400 (counts=%v), want ~100 each", i, c, eps32Counts)
		}
	}

	const minNorm64 = 0x1p-1022
	loSubFull64, hiSubFull64, _ := ir.Float64RangeBounds(-minNorm64, minNorm64, ir.FloatSubnormal)
	oddRanks64 := 0
	for range 200 {
		r := SampleUniformFloatRank(rng, 64, ir.FloatSubnormal, loSubFull64, hiSubFull64)
		if r&1 == 1 {
			oddRanks64++
		}
	}
	if oddRanks64 < 60 || oddRanks64 > 140 {
		t.Fatalf("64-bit [-minNorm,+minNorm] with FloatSubnormal parity collapse: oddRanks=%d/200, want ~100", oddRanks64)
	}

	// Asymmetric subnormal-gap rounding when FloatSubnormal == 0 (under non-zero FloatInf so
	// negZeroRank is shifted by +1 relative to flags == 0, verifying flags forwarding through
	// SampleUniformFloatRank -> nearestLegalFloatRank -> roundSubnormalGapRank at both 64-bit and 32-bit):
	// On [0.0, 3*minNorm], [0, 0.5*minNorm) (1/6 = 16.7% of real measure, vs ~0% of rank count) rounds to +0.0,
	// [0.5*minNorm, minNorm] (1/6 = 16.7%) hits +minNorm, and [1.5*minNorm, 3*minNorm] (50%) hits >= 1.5*minNorm.
	// Symmetrically on [-3*minNorm, -0.0], (-0.5*minNorm, 0] (1/6 = 16.7%) rounds to -0.0 and [-minNorm, -0.5*minNorm) hits -minNorm.
	negZero64 := math.Copysign(0, -1)
	loPosGap64, _ := ir.Float64ToRank(0.0, ir.FloatInf)
	hiPosGap64, _ := ir.Float64ToRank(3*minNorm64, ir.FloatInf)
	loNegGap64, _ := ir.Float64ToRank(-3*minNorm64, ir.FloatInf)
	hiNegGap64, _ := ir.Float64ToRank(negZero64, ir.FloatInf)
	pZero64Hits, pMinNorm64Hits, nZero64Hits, nMinNorm64Hits := 0, 0, 0, 0
	for range 600 {
		rp := SampleUniformFloatRank(rng, 64, ir.FloatInf, loPosGap64, hiPosGap64)
		if rp == loPosGap64 {
			pZero64Hits++
		} else if rp == loPosGap64+1 {
			pMinNorm64Hits++
		}
		rn := SampleUniformFloatRank(rng, 64, ir.FloatInf, loNegGap64, hiNegGap64)
		if rn == hiNegGap64 {
			nZero64Hits++
		} else if rn == hiNegGap64-1 {
			nMinNorm64Hits++
		}
	}
	for name, hits := range map[string]int{
		"+0.0 (64)":     pZero64Hits,
		"+minNorm (64)": pMinNorm64Hits,
		"-0.0 (64)":     nZero64Hits,
		"-minNorm (64)": nMinNorm64Hits,
	} {
		// Expected = 600 * (1/6) = 100 hits each (would be ~0 under rank-uniform or if FloatInf were dropped).
		if hits < 55 || hits > 150 {
			t.Fatalf("subnormal-gap %s hits = %d/600, want ~100 (1/6)", name, hits)
		}
	}

	const minNorm32 = float32(0x1p-126)
	negZero32 := float32(negZero64)
	loPosGap32, _ := ir.Float32ToRank(0.0, ir.FloatInf)
	hiPosGap32, _ := ir.Float32ToRank(3*minNorm32, ir.FloatInf)
	loNegGap32, _ := ir.Float32ToRank(-3*minNorm32, ir.FloatInf)
	hiNegGap32, _ := ir.Float32ToRank(negZero32, ir.FloatInf)
	pZero32Hits, pMinNorm32Hits, nZero32Hits, nMinNorm32Hits := 0, 0, 0, 0
	for range 600 {
		rp := SampleUniformFloatRank(rng, 32, ir.FloatInf, loPosGap32, hiPosGap32)
		if rp == loPosGap32 {
			pZero32Hits++
		} else if rp == loPosGap32+1 {
			pMinNorm32Hits++
		}
		rn := SampleUniformFloatRank(rng, 32, ir.FloatInf, loNegGap32, hiNegGap32)
		if rn == hiNegGap32 {
			nZero32Hits++
		} else if rn == hiNegGap32-1 {
			nMinNorm32Hits++
		}
	}
	for name, hits := range map[string]int{
		"+0.0 (32)":     pZero32Hits,
		"+minNorm (32)": pMinNorm32Hits,
		"-0.0 (32)":     nZero32Hits,
		"-minNorm (32)": nMinNorm32Hits,
	} {
		if hits < 55 || hits > 150 {
			t.Fatalf("subnormal-gap %s hits = %d/600, want ~100 (1/6)", name, hits)
		}
	}

	// Deterministic boundary table for roundSubnormalGapRank and interpolateUniformFloat:
	// - exact +/-halfMinNorm threshold behavior and all 4 adjacent rank outputs,
	// - Inf-span u=0 and u=1 endpoint totality (0 * +Inf must never happen),
	// - nearer-endpoint precision at u near 0, u == 0.5, and u near 1 on [-1e16, 1] and [-1, 1e16],
	// - exact zero-sign threshold u < (-lo)/span across lo<0<hi, lo==+0, and hi==-0.
	const halfMin64 = 0x1p-1023
	gapCases := []struct {
		v    float64
		want uint64
	}{
		{-1.5 * halfMin64, negZ64 - 1},
		{-halfMin64, negZ64 - 1},
		{-0.5 * halfMin64, negZ64},
		{0.0, negZ64 + 1},
		{0.5 * halfMin64, negZ64 + 1},
		{halfMin64, negZ64 + 2},
		{1.5 * halfMin64, negZ64 + 2},
	}
	for _, tc := range gapCases {
		if got := roundSubnormalGapRank(64, 0, tc.v, halfMin64); got != tc.want {
			t.Fatalf("roundSubnormalGapRank(%g) = %d, want %d", tc.v, got, tc.want)
		}
	}
	// Non-zero FloatInf shifts negZeroRank by +1 at both 64-bit and 32-bit widths.
	negZ64Inf, _ := ir.FloatNegZeroRank(64, ir.FloatInf)
	negZ32Inf, _ := ir.FloatNegZeroRank(32, ir.FloatInf)
	if got := roundSubnormalGapRank(64, ir.FloatInf, -0.5*halfMin64, halfMin64); got != negZ64Inf {
		t.Fatalf("roundSubnormalGapRank(64, FloatInf) = %d, want %d", got, negZ64Inf)
	}
	if got := roundSubnormalGapRank(32, ir.FloatInf, 0.5*0x1p-127, 0x1p-127); got != negZ32Inf+1 {
		t.Fatalf("roundSubnormalGapRank(32, FloatInf) = %d, want %d", got, negZ32Inf+1)
	}

	if got := interpolateUniformFloat(0.0, -math.MaxFloat64, math.MaxFloat64); got != -math.MaxFloat64 {
		t.Fatalf("interpolateUniformFloat(0, -Max, +Max) = %v, want -Max", got)
	}
	if got := interpolateUniformFloat(0.25, -math.MaxFloat64, math.MaxFloat64); math.IsNaN(got) || math.IsInf(got, 0) || math.Abs(got+0.5*math.MaxFloat64) > 1e293 {
		t.Fatalf("interpolateUniformFloat(0.25, -Max, +Max) = %v, want ~-0.5*Max", got)
	}
	if got := interpolateUniformFloat(1.0, -math.MaxFloat64, math.MaxFloat64); got != math.MaxFloat64 {
		t.Fatalf("interpolateUniformFloat(1, -Max, +Max) = %v, want +Max", got)
	}
	// Exact left-endpoint bit preservation at u == 0 for both +0.0 and -0.0.
	if z := interpolateUniformFloat(0.0, 0.0, 1.0); z != 0 || math.Signbit(z) {
		t.Fatalf("interpolateUniformFloat(0.0, +0.0, 1.0) = %v (signbit=%v), want +0.0", z, math.Signbit(z))
	}
	if z := interpolateUniformFloat(0.0, negZero64, 1.0); z != 0 || !math.Signbit(z) {
		t.Fatalf("interpolateUniformFloat(0.0, -0.0, 1.0) = %v (signbit=%v), want -0.0", z, math.Signbit(z))
	}
	// Nearer-endpoint anchoring preserves precision near the smaller-magnitude endpoint
	// (lo + u*span would round to -1.0 at u = 1-2^-53 on [-1e16, 1], and hi - (1-u)*span would round to +1.0 at u = 2^-53 on [-1, 1e16]).
	if got := interpolateUniformFloat(1.0-0x1p-53, -1e16, 1.0); math.Abs(got - -0.11022302462515654) > 1e-12 {
		t.Fatalf("interpolateUniformFloat(1-2^-53, -1e16, 1) = %.17g, want ~-0.11022302462515654", got)
	}
	if got := interpolateUniformFloat(0x1p-53, -1.0, 1e16); math.Abs(got-0.11022302462515654) > 1e-12 {
		t.Fatalf("interpolateUniformFloat(2^-53, -1, 1e16) = %.17g, want ~+0.11022302462515654", got)
	}
	if got := interpolateUniformFloat(0.5, -1.0, 1e16); got != 4999999999999999.0 {
		t.Fatalf("interpolateUniformFloat(0.5, -1, 1e16) = %.17g, want 4999999999999999", got)
	}
	// Zero-sign preservation across symmetric, non-negative, and non-positive subnormal intervals.
	eps := math.SmallestNonzeroFloat64
	if z := interpolateUniformFloat(0.3, -eps, eps); z != 0 || !math.Signbit(z) {
		t.Fatalf("interpolateUniformFloat(0.3, -eps, +eps) = %v (signbit=%v), want -0.0", z, math.Signbit(z))
	}
	if z := interpolateUniformFloat(0.5, -eps, eps); z != 0 || math.Signbit(z) {
		t.Fatalf("interpolateUniformFloat(0.5, -eps, +eps) = %v (signbit=%v), want +0.0 at midpoint", z, math.Signbit(z))
	}
	if z := interpolateUniformFloat(0.7, -eps, eps); z != 0 || math.Signbit(z) {
		t.Fatalf("interpolateUniformFloat(0.7, -eps, +eps) = %v (signbit=%v), want +0.0", z, math.Signbit(z))
	}
	if z := interpolateUniformFloat(0.1, 0.0, eps); z != 0 || math.Signbit(z) {
		t.Fatalf("interpolateUniformFloat(0.1, +0.0, +eps) = %v (signbit=%v), want +0.0", z, math.Signbit(z))
	}
	if z := interpolateUniformFloat(0.9, -eps, 0.0); z != 0 || !math.Signbit(z) {
		t.Fatalf("interpolateUniformFloat(0.9, -eps, +0.0) = %v (signbit=%v), want -0.0", z, math.Signbit(z))
	}
	if z := interpolateUniformFloat(1.0, -eps, 0.0); z != 0 || math.Signbit(z) {
		t.Fatalf("interpolateUniformFloat(1.0, -eps, +0.0) = %v (signbit=%v), want +0.0", z, math.Signbit(z))
	}
	if z := interpolateUniformFloat(1.0, -eps, negZero64); z != 0 || !math.Signbit(z) {
		t.Fatalf("interpolateUniformFloat(1.0, -eps, -0.0) = %v (signbit=%v), want -0.0", z, math.Signbit(z))
	}

	// SampleU64 DistUniform vs DistBiased separation and non-zero-minLen LenBoundaryTable midpoint.
	rngDist := rand.New(rand.NewPCG(42, 99))
	unifHighHits, biasedHighHits := 0, 0
	const halfU64 = uint64(1) << 63
	for range 400 {
		if SampleU64(rngDist, 0, math.MaxUint64, 0, DistUniform) >= halfU64 {
			unifHighHits++
		}
		if SampleU64(rngDist, 0, math.MaxUint64, 0, DistBiased) >= halfU64 {
			biasedHighHits++
		}
	}
	if unifHighHits < 140 || unifHighHits > 260 || biasedHighHits > 80 {
		t.Fatalf("SampleU64 DistUniform vs DistBiased separation failed: unifHigh=%d/400 biasedHigh=%d/400",
			unifHighHits, biasedHighHits)
	}
	bTab := LenBoundaryTable(10, 20, LenBoundary)
	if !slices.Equal(bTab, []uint64{10, 20, 11, 19, 15}) {
		t.Fatalf("LenBoundaryTable(10, 20, LenBoundary) = %v, want [10 20 11 19 15]", bTab)
	}

	// SampleRune across AdversarialUTF8Alphabet and UTF8Alphabet executes with zero heap allocations
	// and reaches every entry in [0, ir.AdversarialRuneCount).
	advAlpha := ir.AdversarialUTF8Alphabet()
	utf8Alpha := ir.UTF8Alphabet()
	rngRuneAlloc := rand.New(rand.NewPCG(7, 13))
	var runeSink rune
	if allocs := testing.AllocsPerRun(100, func() {
		for range 16 {
			runeSink ^= SampleRune(rngRuneAlloc, advAlpha)
			runeSink ^= SampleRune(rngRuneAlloc, utf8Alpha)
		}
	}); allocs != 0 {
		t.Fatalf("SampleRune(AdversarialUTF8/UTF8) allocated %.2f objects/run (sink=%U), want 0", allocs, runeSink)
	}

	advIndex := make(map[rune]int, ir.AdversarialRuneCount)
	for i := range ir.AdversarialRuneCount {
		advIndex[ir.AdversarialRuneAt(i)] = i
	}
	var seenAdvMode, seenUTF8Mode [ir.AdversarialRuneCount]bool
	seenAdvCount, seenUTF8Count := 0, 0
	for range 1500 {
		if idx, ok := advIndex[SampleRune(rngRuneAlloc, advAlpha)]; ok && !seenAdvMode[idx] {
			seenAdvMode[idx] = true
			seenAdvCount++
		}
	}
	for range 5000 {
		if idx, ok := advIndex[SampleRune(rngRuneAlloc, utf8Alpha)]; ok && !seenUTF8Mode[idx] {
			seenUTF8Mode[idx] = true
			seenUTF8Count++
		}
	}
	if seenAdvCount != ir.AdversarialRuneCount {
		t.Fatalf("SampleRune(AdversarialUTF8) reached %d/%d adversarial runes", seenAdvCount, ir.AdversarialRuneCount)
	}
	if seenUTF8Count != ir.AdversarialRuneCount {
		t.Fatalf("SampleRune(UTF8) reached %d/%d adversarial runes", seenUTF8Count, ir.AdversarialRuneCount)
	}
}

func TestIntervalSetSoak50kLinearScaling(t *testing.T) {
	// Insert 50,000 pseudo-random non-adjacent even uint64 singletons across [0, math.MaxUint64)
	// so intervals never trivially collapse into one span, verifying O(log m) segmented block
	// scaling, structural invariants, zero-alloc lookups, and defensive multi-block Spans cloning.
	const n = 50_000
	rng := rand.New(rand.NewPCG(0x50a4c0de, 0x99887766))
	var is IntervalSet
	if sp := is.Spans(); sp != nil {
		t.Fatalf("empty IntervalSet.Spans() = %v, want nil", sp)
	}
	inserted := make([]uint64, 0, n)
	seen := make(map[uint64]struct{}, n)
	for len(inserted) < n {
		v := rng.Uint64() &^ 1
		if _, dup := seen[v]; dup {
			continue
		}
		seen[v] = struct{}{}
		inserted = append(inserted, v)
		is.Add(v)
	}
	assertIntervalInvariants(t, &is)
	if len(is.blocks) < n/maxBlockSpans {
		t.Fatalf("expected >= %d segmented blocks for %d disjoint spans, got %d",
			n/maxBlockSpans, n, len(is.blocks))
	}
	spans := is.Spans()
	if len(spans) != n {
		t.Fatalf("50k non-adjacent IntervalSet produced %d spans, want %d", len(spans), n)
	}

	// Verify zero-allocation read queries across 50,000 segmented spans.
	var querySink uint64
	if allocs := testing.AllocsPerRun(100, func() {
		for i := range 32 {
			v := inserted[(i*1543)%n]
			if is.Contains(v) {
				querySink ^= 1
			}
			if is.Full(v, v) {
				querySink ^= 2
			}
			step, ok := is.NearestUnexhausted(v, 0, math.MaxUint64)
			if ok {
				querySink ^= step
			}
		}
	}); allocs != 0 {
		t.Fatalf("segmented IntervalSet queries allocated %.2f objects/run (sink=%d), want 0", allocs, querySink)
	}

	for i := 0; i < n; i += 97 {
		v := inserted[i]
		if !is.Contains(v) || is.Contains(v+1) {
			t.Fatalf("Contains mismatch at inserted[%d]=%d", i, v)
		}
		step, ok := is.NearestUnexhausted(v, 0, math.MaxUint64)
		if !ok || step != v+1 {
			t.Fatalf("NearestUnexhausted(%d) = (%d, %v), want (%d, true)", v, step, ok, v+1)
		}
	}

	// Mutating both head and tail of returned Spans slice must never alias internal blocks.
	origHead := spans[0]
	origTail := spans[len(spans)-1]
	spans[0] = Interval{Lo: 1, Hi: 999}
	spans[len(spans)-1] = Interval{Lo: 1, Hi: 999}
	fresh := is.Spans()
	if fresh[0] != origHead || fresh[len(fresh)-1] != origTail {
		t.Fatalf("multi-block Spans() aliased internal block storage: head=%+v tail=%+v",
			fresh[0], fresh[len(fresh)-1])
	}
}
