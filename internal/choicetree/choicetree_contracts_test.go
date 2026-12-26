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
	tree := NewTree()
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
			nd := &tree.nodes[tree.root]
			if nd.bigEdges != nil || len(nd.smallEdges) != trial+1 {
				t.Fatalf("trial %d: expected smallEdges len=%d bigEdges=nil, got len=%d bigEdges=%v",
					trial, trial+1, len(nd.smallEdges), nd.bigEdges != nil)
			}
		}
		if trial == smallEdgeCap {
			nd := &tree.nodes[tree.root]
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
	tree := NewTree()
	w1 := tree.StartTrial(rng, 0, 0, false)
	if _, err := w1.ChooseBool(0.5); err != nil {
		t.Fatal(err)
	}
	w1.Commit() // root is leaf with prefixLen=1

	// Manually force a longer path sharing prefix[0] to exercise leaf-to-branch conversion
	// and resyncFromRoot hitting nd.isLeaf, and verify child b2 is marked exhausted (allSing).
	w2 := tree.StartTrial(rng, 1, 0, false)
	k0 := tree.prefixSlab[0].key
	w2.advance(prefixStep{key: k0, domLo: 0, domHi: 1, finite: true})
	// Now w2 is at leaf end; advancing again triggers nd.isLeaf -> diverged=true.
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
	if !tree.nodes[tree.root].branchExh {
		t.Fatalf("leaf->branch node did not become branchExh after committing both bool children")
	}

	// 2. Longer committed leaf followed by shorter path ending mid-prefix (splitAtPrefix idx == len(path)).
	tree2 := NewTree()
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
	tree2b := NewTree()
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
	treeZero := NewTree()
	for trial := range 8 {
		wz := treeZero.StartTrial(rng, trial, 0, true)
		_, _ = wz.ChooseUint(0, 15, 0, DistUniform)
		_, _ = wz.ChooseChoice([]uint32{0, 0, 1, 1}, nil, 0) // appends 2 zeros per trial to t.zeroSlab
		wz.Commit()
	}
	// Trial 8 picks a brand-new prefix u=15 (Wait: pick an unexhausted first key, commit 1 leaf
	// whose branchStep.zeroOff == len(t.zeroSlab) >= 16 > cap(zeroScratch) == 2!).
	wzLeaf := treeZero.StartTrial(rng, 8, 0, true)
	uLeaf, _ := wzLeaf.ChooseUint(0, 15, 0, DistUniform)
	cLeaf, _ := wzLeaf.ChooseChoice([]uint32{0, 0, 1, 1}, nil, 0)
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
	uChildID := treeZero.nodes[treeZero.root].getChild(ChoiceKey(uLeaf))
	if uChildID == noNode || !treeZero.nodes[uChildID].exhausted {
		t.Fatalf("treeZero split child under %d did not exhaust via t.zeroSlab", uLeaf)
	}

	// 4. splitAtPrefix with non-empty remaining suffix (prefixLen=3 split at matchLen=1):
	//    use distinct keys (0, 0, 1) so prefixSlab[0].key != prefixSlab[2].key, verifying
	//    moved.prefixOff = oldNode.prefixOff + matchLen + 1 preserves suffix key c=1.
	treeSuff := NewTree()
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
	divLeaf := NewTree()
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
		int64ToU64(0),
		int64ToU64(math.MinInt64), int64ToU64(math.MaxInt64),
		int64ToU64(1), int64ToU64(-1), int64ToU64(2), int64ToU64(-2),
		int64ToU64(math.MaxInt8), int64ToU64(math.MinInt8),
		int64ToU64(math.MaxInt16), int64ToU64(math.MinInt16),
		int64ToU64(math.MaxInt32), int64ToU64(math.MinInt32),
	}
	if !slices.Equal(ib, wantIB) {
		t.Fatalf("IntBoundaryTable full range = %v, want %v", ib, wantIB)
	}
	ibMid := IntBoundaryTable(100, 300, 100)
	wantIBMid := []uint64{int64ToU64(100), int64ToU64(300), int64ToU64(math.MaxInt8), int64ToU64(200)}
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
	negTree := NewTree()
	wNeg := negTree.StartTrial(rng, -1, 5, false)
	if _, err := wNeg.ChooseBool(0.5); err != nil {
		t.Fatalf("negative trialIdx ChooseBool failed: %v", err)
	}
	if _, err := wNeg.ChooseU64(0, 100, nil, []uint64{0, 100}); err != nil {
		t.Fatalf("negative trialIdx ChooseU64 failed: %v", err)
	}
	if _, err := wNeg.ChooseChoice([]uint32{1, 1}, nil, 0); err != nil {
		t.Fatalf("negative trialIdx ChooseChoice failed: %v", err)
	}
	// Extreme trialIdx near math.MaxInt across multiple multi-boundary draws must not overflow
	// signed int addition (trialIdx + nodeDepth) into a negative slice index or 32-bit sign extension
	// (nb = 7 is coprime to (2^32 - 1) * 2^32, distinguishing 0x80000000 % 7 == 2 from 0xffffffff80000000 % 7 == 0 on GOARCH=386).
	wMaxIdx := negTree.StartTrial(rng, math.MaxInt-1, math.MaxInt, false)
	sevenOnes := []uint32{1, 1, 1, 1, 1, 1, 1}
	for draw := range 4 {
		arm, err := wMaxIdx.ChooseChoice(sevenOnes, nil, 0)
		wantArm := (uint64(math.MaxInt-1) + uint64(draw+1)) % 7
		if err != nil || arm != wantArm {
			t.Fatalf("MaxInt-1 boundary draw %d = (%d,%v), want %d", draw, arm, err, wantArm)
		}
	}
	wMaxIdx.Abort()
	// Mixed-radix ChooseBytes at card == 3 ('a'..'c') must produce deduplicated 3-element
	// boundary table [0, 2, 1] -> ["a", "c", "b"] (NOT 4-element [0, 2, 1, 1]), so a 2-draw
	// sequence hits diagonal ("a","a"), ("c","c"), ("b","b") and off-diagonal trial 3 ("c","b").
	b3Tree := NewTree()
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
		tr := NewTree()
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
		v, err := NewTree().StartTrial(rng, 0, 0, true).ChooseU64(0, 1_000_000_000, func(*rand.Rand) uint64 { return 0 }, nil)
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
	oobTree := NewTree()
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
	step5Tree := NewTree()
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
	scaleTree := NewTree()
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
	singU := NewTree()
	ws := singU.StartTrial(rng, 0, 0, true)
	if v, err := ws.ChooseU64(7, 7, nil, nil); err != nil || v != 7 {
		t.Fatalf("ChooseU64(7,7) = (%d,%v)", v, err)
	}
	ws.Commit()
	if !singU.Exhausted() {
		t.Fatalf("singleton ChooseU64 did not exhaust in 1 trial")
	}

	// Exercise ChooseBytes mixed-radix boundary phase (AUTO mode, card==2 and card>2).
	autoBytes := NewTree()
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
	biasedTree := NewTree()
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
	exhFixB := NewTree()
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

	exhFixR := NewTree()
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

	exhInt := NewTree()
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
	exhLenTree := NewTree()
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
	exhRTree := NewTree()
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
	exhSingleR := NewTree()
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
	nsTree1 := NewTree()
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
	wantNodes1 := len(nsTree1.nodes)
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
	if len(nsTree1.nodes) != wantNodes1 {
		t.Fatalf("diverged !isValue commits allocated nodes under isValue branch: got %d, want %d", len(nsTree1.nodes), wantNodes1)
	}

	// 2. !isValue finite branch [0, 1] with child 0 exhausted and child 1 having Bool=false exhausted
	//    followed by divergent isValue ChooseBytes(300, 300) (ChoiceKey(1)):
	//    (a) stepCursor must diverge (so boundary trial 0 Bool still picks false);
	//    (b) committing [ChoiceKey(1), Bool=true] or 1-step [ChoiceKey(1)] must NOT touch !isValue child 1!
	nsTree2 := NewTree()
	wnu0 := nsTree2.StartTrial(rng, 0, 0, false)
	_, _ = wnu0.ChooseU64(0, 1, func(*rand.Rand) uint64 { return 0 }, nil)
	wnu0.Commit() // child 0 exhausted (1-step leaf)

	wnu1 := nsTree2.StartTrial(rng, 0, 10, false)
	_, _ = wnu1.ChooseU64(0, 1, func(*rand.Rand) uint64 { return 1 }, nil)
	_, _ = wnu1.ChooseBool(0.5) // boundary trial 0 -> false (key=0)
	wnu1.Commit()               // root is !isValue branch [0, 1]; child 1 has Bool=false exhausted, Bool=true unexhausted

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
	nsTree2b := NewTree()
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
	nsOneU := NewTree()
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

	nsOneU0 := NewTree()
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
	nsTree3 := NewTree()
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
	nsRevV := NewTree()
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
	nsExhRoot := NewTree()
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
	if arm, ok := SampleWeightedChoice(rng, []uint32{0, 0}, 0, 0, nil); ok || arm != 0 {
		t.Fatalf("SampleWeightedChoice all-zero = (%d,%v), want (0,false)", arm, ok)
	}
	for _, d := range []int{16, 17, 30} {
		for range 10 {
			if arm, ok := SampleWeightedChoice(rng, []uint32{0, 2, 50000}, 1, d, nil); !ok || arm != 1 {
				t.Fatalf("SampleWeightedChoice recDepth=%d = (%d,%v), want forced firstPos=1", d, arm, ok)
			}
		}
	}
	for range 20 {
		if arm, ok := SampleWeightedChoice(rng, []uint32{0, 5, 5}, 0, 15, nil); !ok || arm == 0 {
			t.Fatalf("SampleWeightedChoice zero-weight firstPos=0 picked arm (%d,%v)", arm, ok)
		}
	}
	if arm, ok := SampleWeightedChoice(rng, []uint32{0, 2, 500}, 1, 20, func(i int) bool { return i != 1 }); !ok || arm != 2 {
		t.Fatalf("SampleWeightedChoice recDepth=20 with disallowed firstPos = (%d,%v), want (2,true)", arm, ok)
	}
	sparseW := []uint32{0, 2, 0, 5, 0}
	for range 20 {
		arm, ok := SampleWeightedChoice(rng, sparseW, 1, 0, func(i int) bool {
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
		if arm, ok := SampleWeightedChoice(rng, []uint32{100, 100}, 0, 5, nil); !ok {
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
		if arm, ok := SampleWeightedChoice(rng, []uint32{0, 1, 10000}, 1, 3, nil); !ok || (arm != 1 && arm != 2) {
			t.Fatalf("SampleWeightedChoice d=3 = (%d,%v)", arm, ok)
		} else if arm == 1 {
			hitsD3++
		}
		if arm, ok := SampleWeightedChoice(rng, []uint32{0, 1, 10000}, 1, 4, nil); !ok || (arm != 1 && arm != 2) {
			t.Fatalf("SampleWeightedChoice d=4 = (%d,%v)", arm, ok)
		} else if arm == 1 {
			hitsD4++
		}
	}
	if hitsD3 > 3 || hitsD4 < 5 {
		t.Fatalf("SampleWeightedChoice depth-4 onset violated: d3=%d/200 d4=%d/200", hitsD3, hitsD4)
	}
}
