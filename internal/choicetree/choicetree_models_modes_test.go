package choicetree

import (
	"math/rand/v2"
	"slices"
	"testing"
)

func TestSwarmMaskingAndExhaustionFallback(t *testing.T) {
	// Declared weights: [0, 1, 1, 1] -> legal arms {1, 2, 3}.
	// Swarm enables ONLY arm 2 (NOT the first positive arm 1!) on every trial (`[false, false, true, false]`).
	// Trial 0 must pick Swarm-enabled arm 2 in both random (boundCap=0) and boundary (boundCap=10) modes.
	// Once arm 2 is exhausted, Trials 1 and 2 MUST fall back to Swarm-disabled arms {1, 3},
	// never prematurely marking the tree exhausted after arm 2 alone!
	baseWeights := []uint32{0, 1, 1, 1}
	swarmOnlyArm2 := []bool{false, false, true, false}

	for _, boundCap := range []int{0, 10} {
		tree := NewTree()
		rng := rand.New(rand.NewPCG(77, 88))
		var order []uint64
		for trial := range 3 {
			w := tree.StartTrial(rng, trial, boundCap, false)
			arm, err := w.ChooseChoice(baseWeights, swarmOnlyArm2, 0)
			if err != nil {
				t.Fatalf("boundCap=%d trial %d: ChooseChoice failed: %v", boundCap, trial, err)
			}
			w.Commit()
			order = append(order, arm)
			if trial < 2 && tree.Exhausted() {
				t.Fatalf("boundCap=%d trial %d: Swarm prematurely exhausted tree after arms %v", boundCap, trial, order)
			}
		}
		if order[0] != 2 {
			t.Fatalf("boundCap=%d: first trial picked %d, want Swarm-enabled arm 2", boundCap, order[0])
		}
		if !tree.Exhausted() {
			t.Fatalf("boundCap=%d: tree not exhausted after all 3 legal arms %v", boundCap, order)
		}
		slices.Sort(order)
		if !slices.Equal(order, []uint64{1, 2, 3}) {
			t.Fatalf("boundCap=%d: arms = %v, want [1 2 3]", boundCap, order)
		}
	}

	// Verify ChooseChoice weighted proportions in both directions ([100, 1] favors arm 0,
	// [0, 1, 100] with Swarm [false, true, true] favors arm 2 — catching broken accumulation/break/skip).
	wRng := rand.New(rand.NewPCG(79, 89))
	var arm0Wins, arm2Wins int
	for range 100 {
		if a, err := NewTree().StartTrial(wRng, 0, 0, false).ChooseChoice([]uint32{100, 1}, nil, 0); err != nil {
			t.Fatalf("ChooseChoice([100,1]): %v", err)
		} else if a == 0 {
			arm0Wins++
		}
		if a, err := NewTree().StartTrial(wRng, 0, 0, false).ChooseChoice([]uint32{0, 1, 100}, []bool{false, true, true}, 0); err != nil {
			t.Fatalf("ChooseChoice([0,1,100]): %v", err)
		} else if a == 2 {
			arm2Wins++
		}
	}
	if arm0Wins < 85 || arm2Wins < 85 {
		t.Fatalf("ChooseChoice weighted skew failed: arm0=%d/100 arm2=%d/100", arm0Wins, arm2Wins)
	}

	// Verify deterministic Swarm boundary-phase fallback selects the exact unmasked boundary arm
	// (trial 1 -> index 1%3=1 -> arm 2) even when arm 3 has 1,000,000x higher random weight.
	swarmOnlyArm1 := []bool{false, true, false, false}
	heavyWeights := []uint32{0, 1, 1, 1_000_000}
	tDet := NewTree()
	rngDet := rand.New(rand.NewPCG(93, 94))
	wd0 := tDet.StartTrial(rngDet, 0, 10, false)
	if arm, err := wd0.ChooseChoice(heavyWeights, swarmOnlyArm1, 0); err != nil || arm != 1 {
		t.Fatalf("det swarm trial 0 = (%d,%v), want 1", arm, err)
	}
	wd0.Commit()
	wd1 := tDet.StartTrial(rngDet, 1, 10, false)
	if arm, err := wd1.ChooseChoice(heavyWeights, swarmOnlyArm1, 0); err != nil || arm != 2 {
		t.Fatalf("det swarm boundary fallback trial 1 = (%d,%v), want exact boundary arm 2", arm, err)
	}
	wd1.Commit()

	// Verify MustExhaust ignores non-nil swarmEnabled (does not restrict selection to Swarm-enabled arm).
	tMust := NewTree()
	rngMust := rand.New(rand.NewPCG(95, 96))
	// Give arm 3 overwhelming weight (1_000_000 vs 1) while Swarm enables ONLY arm 1.
	// Under MustExhaust, Swarm is inactive so weighted sampling picks arm 3 with ~99.9999% probability.
	wm := tMust.StartTrial(rngMust, 0, 0, true)
	if arm, err := wm.ChooseChoice(heavyWeights, swarmOnlyArm1, 0); err != nil || arm != 3 {
		t.Fatalf("MustExhaust honored Swarm mask: got (%d,%v), want arm 3", arm, err)
	}

	// Verify Swarm boundary fallback when Swarm enables zero positive-weight arms
	// and weighted selection when Swarm enables 2 arms (1 exhausted, 1 remaining).
	tFallback := NewTree()
	rng := rand.New(rand.NewPCG(91, 92))
	wEmpty := tFallback.StartTrial(rng, 0, 5, false)
	if arm, err := wEmpty.ChooseChoice(baseWeights, []bool{true, false, false, false}, 0); err != nil || arm == 0 {
		t.Fatalf("all-disabled-positive-arms Swarm fallback failed: (%d,%v)", arm, err)
	}
	wEmpty.Commit()

	tTwo := NewTree()
	swarmTwo := []bool{false, true, true, false}
	for trial := range 3 {
		w := tTwo.StartTrial(rng, trial, 0, false)
		arm, err := w.ChooseChoice(baseWeights, swarmTwo, 0)
		if err != nil {
			t.Fatalf("two-arm swarm trial %d: %v", trial, err)
		}
		if trial < 2 && arm != 1 && arm != 2 {
			t.Fatalf("trial %d picked %d outside Swarm {1,2} while enabled arms unexhausted", trial, arm)
		}
		if trial == 2 && arm != 3 {
			t.Fatalf("trial 2 did not fall back to arm 3, got %d", arm)
		}
		w.Commit()
	}
	if !tTwo.Exhausted() {
		t.Fatalf("two-arm Swarm tree did not exhaust after all 3 arms")
	}

	// Compressed multi-step leaf (prefixLen == 2): Trial 0 commits (arm=0, false).
	// On Trial 1, arm=0 still has unexplored child (arm=0, true), so nodeState MUST NOT report
	// arm=0 exhausted (w.prefIdx+1 != nd.prefixLen); Swarm enabling only arm=0 MUST stay on arm=0!
	tMulti := NewTree()
	swarmArm0 := []bool{true, false}
	wm0 := tMulti.StartTrial(rng, 0, 0, false)
	a0, err := wm0.ChooseChoice([]uint32{1, 1}, swarmArm0, 0)
	if err != nil || a0 != 0 {
		t.Fatalf("multi-step Swarm trial 0 arm = (%d,%v), want 0", a0, err)
	}
	b0, err := wm0.ChooseBool(0.5)
	if err != nil {
		t.Fatalf("multi-step Swarm trial 0 bool: %v", err)
	}
	wm0.Commit()

	wm1 := tMulti.StartTrial(rng, 1, 0, false)
	a1, err := wm1.ChooseChoice([]uint32{1, 1}, swarmArm0, 0)
	if err != nil || a1 != 0 {
		t.Fatalf("multi-step Swarm trial 1 prematurely abandoned unexhausted arm 0 for arm %d", a1)
	}
	b1, err := wm1.ChooseBool(0.5)
	if err != nil || b1 == b0 {
		t.Fatalf("multi-step Swarm trial 1 bool = (%v,%v), want opposite of %v", b1, err, b0)
	}
	wm1.Commit()

	// Compressed internal branch node with prefixLen == 1 and branchExh == false:
	// arm in {0, 1} followed by 3-way child b in {0, 1, 2} under Swarm [true, false].
	// Committing (0, b0) and (0, b1) splits root into an internal node with prefix=[0],
	// prefixLen=1, isLeaf=false, branchExh=false (b2 still unexhausted).
	// Trial 2 at prefIdx==0 has prefIdx+1 == prefixLen (1 == 1) with branchExh == false,
	// so nodeState MUST report arm 0 unexhausted and keep Swarm on arm 0 until b2 commits.
	tInt := NewTree()
	var seenB [3]bool
	for trial := range 3 {
		wi := tInt.StartTrial(rng, trial, 0, false)
		arm, err := wi.ChooseChoice([]uint32{1, 1}, swarmArm0, 0)
		if err != nil || arm != 0 {
			t.Fatalf("internal-prefix Swarm trial %d arm = (%d,%v), want 0", trial, arm, err)
		}
		bv, err := wi.ChooseUint(0, 2, 0, DistUniform)
		if err != nil || seenB[bv] {
			t.Fatalf("internal-prefix Swarm trial %d child = (%d,%v), seen=%v", trial, bv, err, seenB)
		}
		seenB[bv] = true
		wi.Commit()
		if trial == 1 {
			root := &tInt.nodes[tInt.root]
			if root.isLeaf || root.prefixLen != 1 || root.branchExh {
				t.Fatalf("expected internal root with prefixLen=1 branchExh=false, got isLeaf=%v prefixLen=%d branchExh=%v",
					root.isLeaf, root.prefixLen, root.branchExh)
			}
		}
	}
	// Now all 3 children under arm 0 are exhausted -> trial 3 falls back to arm 1.
	wi3 := tInt.StartTrial(rng, 3, 0, false)
	if arm, err := wi3.ChooseChoice([]uint32{1, 1}, swarmArm0, 0); err != nil || arm != 1 {
		t.Fatalf("internal-prefix Swarm trial 3 after exhausting arm 0 = (%d,%v), want 1", arm, err)
	}
	wi3.Abort()
}

func TestFilterMarkRewindRejectAndAbortSoundness(t *testing.T) {
	// Case 1: Local subtree exhaustion exits immediately and marks parent edge exhausted.
	// Outer x in {0, 1}; inside Filter, y in {0, 1}; predicate accepts iff x == 1 && y == 1.
	tree := NewTree()
	rng := rand.New(rand.NewPCG(101, 202))
	var accepted [][2]int64
	discards := 0
	for trial := 0; !tree.Exhausted(); trial++ {
		if trial > 20 {
			t.Fatalf("Filter rewind test failed to exhaust")
		}
		w := tree.StartTrial(rng, trial, 0, false)
		x, err := w.ChooseInt(0, 1, 0, DistUniform)
		if err != nil {
			t.Fatalf("trial %d x: %v", trial, err)
		}
		m := w.Mark()
		found := false
		for retry := 0; retry < 10; retry++ {
			y, err := w.ChooseInt(0, 1, 0, DistUniform)
			if err != nil {
				t.Fatalf("trial %d retry %d y: %v", trial, retry, err)
			}
			if x == 1 && y == 1 {
				accepted = append(accepted, [2]int64{x, y})
				found = true
				break
			}
			if w.RewindReject(m) {
				// Local subtree under x completely exhausted -> stop retrying immediately!
				if x == 0 && retry != 1 {
					t.Fatalf("x=0 expected local exhaustion on retry 1 (after 2 values), got retry %d", retry)
				}
				break
			}
		}
		if found {
			w.Commit()
		} else {
			// Local exhaustion already marked x's leaves; do NOT re-commit aborted cursor.
			w.Abort()
			discards++
		}
	}
	if len(accepted) != 1 || accepted[0] != [2]int64{1, 1} {
		t.Fatalf("accepted = %v, want [[1 1]]", accepted)
	}
	if discards == 0 {
		t.Fatalf("expected at least 1 discard for x=0")
	}

	// Case 2: Retry cap firing BEFORE local subtree exhaustion leaves parent prefix UNMARKED
	// so future trials still explore remaining legal branches under that parent!
	tree2 := NewTree()
	rng2 := rand.New(rand.NewPCG(303, 404))
	// Outer x in {0, 1}; inner y in [0, 20]; cap = 2 retries; accept iff x == 0 && y == 17.
	foundTarget := false
	for trial := range 200 {
		if tree2.Exhausted() {
			t.Fatalf("trial %d: tree2 prematurely exhausted before finding (0,17)", trial)
		}
		w := tree2.StartTrial(rng2, trial, 0, false)
		x, err := w.ChooseInt(0, 1, 0, DistUniform)
		if err != nil {
			t.Fatalf("trial %d x: %v", trial, err)
		}
		m := w.Mark()
		ok := false
		for range 2 {
			y, err := w.ChooseInt(0, 20, 0, DistUniform)
			if err != nil {
				t.Fatalf("trial %d y: %v", trial, err)
			}
			if x == 0 && y == 17 {
				foundTarget = true
				ok = true
				break
			}
			if w.RewindReject(m) {
				break
			}
		}
		if ok {
			w.Commit()
			break
		}
		w.Abort()
	}
	if !foundTarget {
		t.Fatalf("parent prefix was prematurely pruned after retry cap; never reached (0,17)")
	}

	// Case 3: Singleton rejection inside Filter (0 choices since Mark) commits prefix
	// and reports localExhausted == true immediately on attempt 1.
	tree3 := NewTree()
	w3 := tree3.StartTrial(rng2, 0, 0, false)
	m3 := w3.Mark()
	if !w3.RewindReject(m3) {
		t.Fatalf("RewindReject on 0-choice singleton did not return localExhausted=true")
	}
	if !tree3.Exhausted() {
		t.Fatalf("0-choice singleton RewindReject did not exhaust root")
	}

	// Case 4: Abort() followed by Commit() MUST be a no-op: neither committing the aborted
	// path (which would exhaust a 2-value [0,1] domain) nor committing an empty root path.
	tree4 := NewTree()
	wa0 := tree4.StartTrial(rng2, 0, 0, false)
	v0, _ := wa0.ChooseInt(0, 1, 0, DistUniform)
	wa0.Commit()
	wa1 := tree4.StartTrial(rng2, 1, 0, false)
	v1, _ := wa1.ChooseInt(0, 1, 0, DistUniform)
	if v1 == v0 {
		t.Fatalf("expected distinct second value over [0,1]")
	}
	wa1.Abort()
	if len(wa1.path) != 0 || len(wa1.zeroScratch) != 0 || !wa1.diverged || !wa1.aborted {
		t.Fatalf("Abort() did not clear cursor state: path=%d zero=%d diverged=%v aborted=%v",
			len(wa1.path), len(wa1.zeroScratch), wa1.diverged, wa1.aborted)
	}
	wa1.Commit() // MUST be a no-op!
	if tree4.Exhausted() {
		t.Fatalf("Abort() followed by Commit() falsely exhausted 2-value tree")
	}
	// Trial 2 must still be able to draw v1 (proving v1 was not committed by Abort+Commit).
	wa2 := tree4.StartTrial(rng2, 2, 0, false)
	v2, err := wa2.ChooseInt(0, 1, 0, DistUniform)
	if err != nil || v2 != v1 {
		t.Fatalf("after Abort+Commit, expected v1=%d to remain unexhausted, got (%d,%v)", v1, v2, err)
	}
	wa2.Commit()
	if !tree4.Exhausted() {
		t.Fatalf("tree4 should exhaust after committing v0 and v1")
	}

	// Case 5: RewindReject properly rewinds both zeroScratch (zero-weight Choice inside Filter)
	// and nodeDepth (during boundary phase boundCap > 0), including nested Filter marks.
	tree5 := NewTree()
	w5 := tree5.StartTrial(rng2, 3, 10, false) // trialIdx=3 >= nb=3 -> off-diagonal uses nodeDepth!
	mOuter := w5.Mark()
	// Draw a zero-weight Choice inside Filter and reject -> zeroScratch and nodeDepth must rewind!
	if _, err := w5.ChooseChoice([]uint32{0, 1, 1}, nil, 0); err != nil {
		t.Fatalf("tree5 ChooseChoice: %v", err)
	}
	if len(w5.zeroScratch) != 1 || w5.nodeDepth != 1 {
		t.Fatalf("expected zeroScratch=1 nodeDepth=1 before rewind, got %d %d", len(w5.zeroScratch), w5.nodeDepth)
	}
	if w5.RewindReject(mOuter) {
		t.Fatalf("tree5 prematurely reported local exhaustion after 1 of 2 arms")
	}
	if len(w5.zeroScratch) != 0 || w5.nodeDepth != 0 {
		t.Fatalf("RewindReject failed to restore zeroScratch=%d nodeDepth=%d", len(w5.zeroScratch), w5.nodeDepth)
	}
	// Nested Mark: second arm succeeds outer filter, inner Mark rejects and rewinds inner only.
	if _, err := w5.ChooseChoice([]uint32{0, 1, 1}, nil, 0); err != nil {
		t.Fatalf("tree5 outer retry: %v", err)
	}
	mInner := w5.Mark()
	if _, err := w5.ChooseChoice([]uint32{0, 0, 1, 1}, nil, 0); err != nil {
		t.Fatalf("tree5 inner draw: %v", err)
	}
	if len(w5.zeroScratch) != 3 || w5.nodeDepth != 2 {
		t.Fatalf("expected zeroScratch=3 nodeDepth=2 inside nested mark, got %d %d", len(w5.zeroScratch), w5.nodeDepth)
	}
	if w5.RewindReject(mInner) {
		t.Fatalf("nested RewindReject prematurely exhausted 2-arm inner choice")
	}
	if len(w5.zeroScratch) != 1 || w5.nodeDepth != 1 {
		t.Fatalf("nested RewindReject failed to restore outer mark state: zeroScratch=%d nodeDepth=%d", len(w5.zeroScratch), w5.nodeDepth)
	}
	w5.Abort()

	// Case 6: Multi-level resyncFromRoot traversal across a non-empty root prefix (prefIdx>0),
	// internal branch transition (resetting prefIdx=0), and child prefix.
	tree6 := NewTree()
	w6a := tree6.StartTrial(rng2, 0, 0, false)
	w6a.advance(prefixStep{key: 9, domLo: 0, domHi: 10, finite: true})
	w6a.advance(prefixStep{key: 1, domLo: 0, domHi: 10, finite: true})
	w6a.advance(prefixStep{key: 0, domLo: 0, domHi: 10, finite: true})
	w6a.advance(prefixStep{key: 0, domLo: 0, domHi: 1, finite: true})
	w6a.Commit()
	w6b := tree6.StartTrial(rng2, 1, 0, false)
	w6b.advance(prefixStep{key: 9, domLo: 0, domHi: 10, finite: true})
	w6b.advance(prefixStep{key: 0, domLo: 0, domHi: 10, finite: true})
	w6b.advance(prefixStep{key: 1, domLo: 0, domHi: 10, finite: true})
	w6b.advance(prefixStep{key: 0, domLo: 0, domHi: 1, finite: true})
	w6b.Commit()
	// Now root has prefix=[9] (prefixLen=1 -> prefIdx reaches 1 before descending via getChild(0)
	// which MUST reset prefIdx=0 for child's prefix!).
	w6c := tree6.StartTrial(rng2, 2, 0, false)
	w6c.advance(prefixStep{key: 9, domLo: 0, domHi: 10, finite: true})
	w6c.advance(prefixStep{key: 0, domLo: 0, domHi: 10, finite: true})
	w6c.advance(prefixStep{key: 0, domLo: 0, domHi: 10, finite: true})
	m6 := w6c.Mark()
	c0, err := w6c.ChooseU64(0, 1, func(*rand.Rand) uint64 { return 0 }, nil)
	if err != nil || c0 != 0 {
		t.Fatalf("tree6 retry 0 c = (%d,%v), want 0", c0, err)
	}
	if w6c.RewindReject(m6) {
		t.Fatalf("tree6 prematurely exhausted after rejecting c=0 alone")
	}
	c1, err := w6c.ChooseU64(0, 1, func(*rand.Rand) uint64 { return 0 }, nil)
	if err != nil || c1 != 1 {
		t.Fatalf("tree6 retry 1 after multi-level resyncFromRoot = (%d,%v), want 1", c1, err)
	}
	if !w6c.RewindReject(m6) {
		t.Fatalf("tree6 failed to detect local exhaustion after rejecting both c=0 and c=1")
	}
	w6c.Abort()

	// Case 7: resyncFromRoot with a compressed 2-step root prefix (prefIdx increments twice before Mark).
	tree7 := NewTree()
	w7 := tree7.StartTrial(rng2, 0, 0, false)
	w7.advance(prefixStep{key: 5, domLo: 0, domHi: 10, finite: true})
	w7.advance(prefixStep{key: 6, domLo: 0, domHi: 10, finite: true})
	m7 := w7.Mark()
	if c, err := w7.ChooseU64(0, 1, func(*rand.Rand) uint64 { return 0 }, nil); err != nil || c != 0 {
		t.Fatalf("tree7 retry 0 = (%d,%v), want 0", c, err)
	}
	if w7.RewindReject(m7) {
		t.Fatalf("tree7 prematurely exhausted after c=0")
	}
	if c, err := w7.ChooseU64(0, 1, func(*rand.Rand) uint64 { return 0 }, nil); err != nil || c != 1 {
		t.Fatalf("tree7 retry 1 after prefix resyncFromRoot = (%d,%v), want 1", c, err)
	}
	if !w7.RewindReject(m7) {
		t.Fatalf("tree7 failed to exhaust after c=1")
	}
	w7.Abort()
}
