package choicetree

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

// Pillar 4: Edge contracts, smallEdgeCap -> bigEdges promotion, boundary table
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
		_, _ = wz.ChooseChoice([]uint32{0, 0, 1, 1}, nil) // appends 2 zeros per trial to t.zeroSlab
		wz.Commit()
	}
	// Trial 8 picks a brand-new prefix u=15 (Wait: pick an unexhausted first key, commit 1 leaf
	// whose branchStep.zeroOff == len(t.zeroSlab) >= 16 > cap(zeroScratch) == 2!).
	wzLeaf := treeZero.StartTrial(rng, 8, 0, true)
	uLeaf, _ := wzLeaf.ChooseUint(0, 15, 0, DistUniform)
	cLeaf, _ := wzLeaf.ChooseChoice([]uint32{0, 0, 1, 1}, nil)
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
	if _, err := wNeg.ChooseChoice([]uint32{1, 1}, nil); err != nil {
		t.Fatalf("negative trialIdx ChooseChoice failed: %v", err)
	}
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
}
