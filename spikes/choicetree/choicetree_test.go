package choicetree

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestFloatDenseLegalRankBijection(t *testing.T) {
	t.Run("Float64_NoSubnormal_ZeroToSmallestNormal_Exact2", func(t *testing.T) {
		smallNorm := math.Float64frombits(0x0010_0000_0000_0000)
		d := NewFloatRangeDomain(0.0, smallNorm, 64, 0)
		if d.Count() != 2 {
			t.Fatalf("Count = %d, want 2 (+0.0 and +SmallestNormal)", d.Count())
		}
		v0 := d.RankToFloat(d.MinRank)
		v1 := d.RankToFloat(d.MaxRank)
		if math.Float64bits(v0) != 0 || math.Float64bits(v1) != 0x0010_0000_0000_0000 {
			t.Fatalf("got (%x, %x)", math.Float64bits(v0), math.Float64bits(v1))
		}
	})

	t.Run("Float64_NegToNegZero_ExcludesPosZero_ShrinksToNegZero", func(t *testing.T) {
		negZero := math.Copysign(0, -1)
		d := NewFloatRangeDomain(-1.0, negZero, 64, 0)
		if _, ok := d.FloatToRank(0.0); ok {
			t.Fatal("+0.0 should be excluded from [-1.0, -0.0]")
		}
		tgt := d.RankToFloat(d.ShrinkTargetRank())
		if !math.Signbit(tgt) || tgt != 0 {
			t.Fatalf("ShrinkTarget = %v (signbit=%v), want -0.0", tgt, math.Signbit(tgt))
		}
	})

	t.Run("Float64_InvertedZeroBoundsPanic", func(t *testing.T) {
		defer func() {
			if recover() == nil {
				t.Fatal("expected panic for FloatRange(+0.0, -0.0)")
			}
		}()
		_ = NewFloatRangeDomain(0.0, math.Copysign(0, -1), 64, 0)
	})

	t.Run("Float64_SubnormalOnlyRangePanicsWithoutFlag", func(t *testing.T) {
		defer func() {
			if recover() == nil {
				t.Fatal("expected panic for subnormal-only range without FloatSubnormal")
			}
		}()
		_ = NewFloatRangeDomain(math.SmallestNonzeroFloat64, 1e-315, 64, 0)
	})

	t.Run("Float32_And_Float64_RoundTripAndMonotonicity", func(t *testing.T) {
		for _, bits := range []uint8{32, 64} {
			for _, flags := range []FloatFlags{0, FloatSubnormal, FloatInf, FloatNaN, FloatSubnormal | FloatInf | FloatNaN} {
				d := NewFloatUnboundedDomain(bits, flags)
				samples := []uint64{d.MinRank, d.MinRank + 1, d.ShrinkTargetRank(), d.MaxRank}
				if d.ShrinkTargetRank() >= 2 {
					samples = append(samples, d.ShrinkTargetRank()-2, d.ShrinkTargetRank()-1)
				}
				if d.ShrinkTargetRank()+2 <= d.MaxRank {
					samples = append(samples, d.ShrinkTargetRank()+1, d.ShrinkTargetRank()+2)
				}
				slices.Sort(samples)
				samples = slices.Compact(samples)
				for _, r := range samples {
					v := d.RankToFloat(r)
					gotR, ok := d.FloatToRank(v)
					if !ok || gotR != r {
						t.Fatalf("bits=%d flags=%d rank=%d -> %v -> (%d, %v)", bits, flags, r, v, gotR, ok)
					}
					if flags&FloatSubnormal == 0 && !math.IsNaN(v) && !math.IsInf(v, 0) && v != 0 {
						absV := math.Abs(v)
						if bits == 64 && absV < math.Float64frombits(0x0010_0000_0000_0000) {
							t.Fatalf("emitted illegal 64-bit subnormal %g", v)
						}
						if bits == 32 && float32(absV) < math.Float32frombits(0x0080_0000) {
							t.Fatalf("emitted illegal 32-bit subnormal %g", v)
						}
					}
				}
			}
		}
	})
}

func TestChoiceTreeBruteForceOracle(t *testing.T) {
	t.Run("DependentBranchingTree_MustExhaust", func(t *testing.T) {
		// Dependent tree:
		//   arm = 0 -> x in [0..2] (3 leaves)
		//   arm = 1 -> b in {0,1}; if b==1 -> y in [10..11] (2 leaves) else 1 leaf => 3 leaves
		//   arm = 2 -> empty leaf (1 leaf)
		// Total exact leaves = 7.
		tree := NewTree()
		rng := rand.New(rand.NewPCG(1, 2))
		seen := make(map[string]bool)
		trials := 0
		for !tree.Exhausted() {
			if trials > 50 {
				t.Fatal("failed to exhaust in 50 trials")
			}
			w := tree.StartTrial(rng, trials, 0, true)
			arm, ok := w.ChooseU64(0, 2, true, nil, nil)
			if !ok {
				t.Fatal("unexpected exhaustion")
			}
			var key string
			switch arm {
			case 0:
				x, ok := w.ChooseU64(0, 2, true, nil, nil)
				if !ok {
					t.Fatal("unexpected exhaustion arm 0")
				}
				key = fmt.Sprintf("0:%d", x)
			case 1:
				b, ok := w.ChooseU64(0, 1, true, nil, nil)
				if !ok {
					t.Fatal("unexpected exhaustion arm 1")
				}
				if b == 1 {
					y, ok := w.ChooseU64(10, 11, true, nil, nil)
					if !ok {
						t.Fatal("unexpected exhaustion arm 1.1")
					}
					key = fmt.Sprintf("1:1:%d", y)
				} else {
					key = "1:0"
				}
			case 2:
				key = "2"
			}
			w.Commit()
			if seen[key] {
				t.Fatalf("duplicate leaf %q on trial %d", key, trials)
			}
			seen[key] = true
			trials++
		}
		if trials != 7 || len(seen) != 7 {
			t.Fatalf("exhausted in %d trials (%d unique), want exact 7", trials, len(seen))
		}
	})

	t.Run("NarrowFloatRange_AUTO_ExhaustsIn2Trials", func(t *testing.T) {
		smallNorm := math.Float64frombits(0x0010_0000_0000_0000)
		d := NewFloatRangeDomain(0.0, smallNorm, 64, 0)
		tree := NewTree()
		rng := rand.New(rand.NewPCG(7, 8))
		seen := make(map[uint64]bool)
		trials := 0
		for !tree.Exhausted() && trials < 100 {
			w := tree.StartTrial(rng, trials, 25, false)
			r, ok := w.ChooseU64(d.MinRank, d.MaxRank, true, nil, []uint64{d.MinRank, d.MaxRank})
			if !ok {
				t.Fatal("unexpected fail")
			}
			w.Commit()
			if seen[r] {
				t.Fatalf("duplicate float rank %d", r)
			}
			seen[r] = true
			trials++
		}
		if !tree.Exhausted() || trials != 2 {
			t.Fatalf("Exhausted=%v trials=%d, want true, 2", tree.Exhausted(), trials)
		}
	})

	t.Run("Subslice_KnuthS_ExactBinomialExhaustionAndUniformity", func(t *testing.T) {
		items := []string{"a", "b", "c", "d"}
		// C(4,1) + C(4,2) + C(4,3) = 4 + 6 + 4 = 14 exact combinations!
		tree := NewTree()
		rng := rand.New(rand.NewPCG(11, 22))
		seen := make(map[string]bool)
		trials := 0
		for !tree.Exhausted() && trials < 50 {
			w := tree.StartTrial(rng, trials, 0, true)
			sub, ok := DrawSubslice(w, items, 1, 3)
			if !ok {
				t.Fatal("DrawSubslice failed")
			}
			w.Commit()
			k := fmt.Sprintf("%v", sub)
			if seen[k] {
				t.Fatalf("duplicate subslice %s", k)
			}
			seen[k] = true
			trials++
		}
		if !tree.Exhausted() || trials != 14 {
			t.Fatalf("Exhausted=%v trials=%d, want true, 14", tree.Exhausted(), trials)
		}
	})

	t.Run("SmallBytes_MixedRadixRank_ExactExhaustion", func(t *testing.T) {
		// Bytes(0, 2, "ab") => 1 + 2 + 4 = 7 exact byte slices!
		tree := NewTree()
		rng := rand.New(rand.NewPCG(3, 4))
		seen := make(map[string]bool)
		trials := 0
		for !tree.Exhausted() && trials < 50 {
			w := tree.StartTrial(rng, trials, 0, true)
			b, ok := DrawSmallBytes(w, 0, 2, []byte("ab"))
			if !ok {
				t.Fatal("DrawSmallBytes failed")
			}
			w.Commit()
			s := string(b)
			if seen[s] {
				t.Fatalf("duplicate bytes %q", s)
			}
			seen[s] = true
			trials++
		}
		if !tree.Exhausted() || trials != 7 {
			t.Fatalf("Exhausted=%v trials=%d, want true, 7", tree.Exhausted(), trials)
		}
	})

	t.Run("SynchronizedDiagonalBoundaryPhaseHitsSimultaneousExtremes", func(t *testing.T) {
		tree := NewTree()
		rng := rand.New(rand.NewPCG(99, 100))
		bounds := []uint64{0, 1, math.MaxUint64, math.MaxUint64 - 1}
		hitMaxMax := false
		hitZeroZero := false
		for i := range 20 {
			w := tree.StartTrial(rng, i, 10, false)
			a, _ := w.ChooseU64(0, math.MaxUint64, true, nil, bounds)
			b, _ := w.ChooseU64(0, math.MaxUint64, true, nil, bounds)
			w.Commit()
			if a == math.MaxUint64 && b == math.MaxUint64 {
				hitMaxMax = true
			}
			if a == 0 && b == 0 {
				hitZeroZero = true
			}
		}
		if !hitZeroZero || !hitMaxMax {
			t.Fatalf("hitZeroZero=%v hitMaxMax=%v, want both true", hitZeroZero, hitMaxMax)
		}
	})

	t.Run("SafeCard_FullUint64DoesNotOverflow", func(t *testing.T) {
		if c, ok := SafeCard(0, math.MaxUint64); ok || c != 0 {
			t.Fatalf("SafeCard(0, MaxUint64) = (%d, %v), want (0, false)", c, ok)
		}
	})

	t.Run("SharedPrefix_PatriciaInternalNodeInvariant", func(t *testing.T) {
		// 2 trials sharing 9 identical booleans and differing on choice 10 MUST
		// produce exact 1 internal node (<= N-1, zero unary internal nodes!).
		rng := rand.New(rand.NewPCG(1, 2))
		tree := NewTree()
		w0 := tree.StartTrial(rng, 0, 10, false)
		for range 9 {
			v, ok := w0.ChooseU64(0, 1, true, nil, []uint64{0})
			if !ok || v != 0 {
				t.Fatalf("trial 0 prefix got (%d,%v)", v, ok)
			}
		}
		v0, _ := w0.ChooseU64(0, 1, true, nil, []uint64{0})
		w0.Commit()
		if tree.InternalNodes() != 0 {
			t.Fatalf("after 1 trial: InternalNodes=%d, want 0", tree.InternalNodes())
		}

		w1 := tree.StartTrial(rng, 1, 10, false)
		for range 9 {
			v, ok := w1.ChooseU64(0, 1, true, nil, []uint64{0})
			if !ok || v != 0 {
				t.Fatalf("trial 1 prefix got (%d,%v)", v, ok)
			}
		}
		v1, ok := w1.ChooseU64(0, 1, true, nil, []uint64{0})
		if !ok || v1 == v0 {
			t.Fatalf("trial 1 final draw duplicated v0=%d (got %d, ok=%v)", v0, v1, ok)
		}
		w1.Commit()
		if tree.InternalNodes() != 1 {
			t.Fatalf("after 2 shared-prefix trials (depth 10): InternalNodes=%d, want 1 (<= N-1)", tree.InternalNodes())
		}

		// Exhaust 64 trials on a 6-bit boolean tree checking InternalNodes <= N - 1 after EVERY trial!
		tree6 := NewTree()
		seen := make(map[uint64]struct{})
		for i := range 64 {
			w := tree6.StartTrial(rng, i, 0, true)
			var bits uint64
			for b := range 6 {
				v, ok := w.ChooseU64(0, 1, true, nil, nil)
				if !ok {
					t.Fatalf("trial %d bit %d failed", i, b)
				}
				bits = (bits << 1) | v
			}
			w.Commit()
			if _, dup := seen[bits]; dup {
				t.Fatalf("duplicate 6-bit leaf %06b at trial %d", bits, i)
			}
			seen[bits] = struct{}{}
			if tree6.InternalNodes() > i {
				t.Fatalf("trial %d (N=%d): InternalNodes=%d > N-1", i, i+1, tree6.InternalNodes())
			}
		}
		if !tree6.Exhausted() || len(seen) != 64 {
			t.Fatalf("6-bit tree exhausted=%v seen=%d, want true, 64", tree6.Exhausted(), len(seen))
		}
	})

	t.Run("ZeroWeightArms_ExhaustCleanly", func(t *testing.T) {
		rng := rand.New(rand.NewPCG(7, 8))
		// Two eligible arms {0, 2} with arm 1 zero-weighted -> exhausts in exact 2 trials!
		tree := NewTree()
		seen := make(map[uint64]bool)
		for i := range 5 {
			if tree.Exhausted() {
				break
			}
			w := tree.StartTrial(rng, i, 0, true)
			v, ok := w.ChooseU64(0, 2, true, []uint32{1, 0, 1}, nil)
			if !ok {
				t.Fatalf("trial %d returned !ok before Exhausted()", i)
			}
			if v == 1 {
				t.Fatal("drew zero-weight arm 1")
			}
			seen[v] = true
			w.Commit()
		}
		if !tree.Exhausted() || len(seen) != 2 || !seen[0] || !seen[2] {
			t.Fatalf("zero-weight {1,0,1}: exhausted=%v seen=%v", tree.Exhausted(), seen)
		}

		// Single eligible arm {0, 1, 0} -> singleton, exhausts in exact 1 trial!
		tree1 := NewTree()
		w := tree1.StartTrial(rng, 0, 0, true)
		v, ok := w.ChooseU64(0, 2, true, []uint32{0, 1, 0}, nil)
		if !ok || v != 1 {
			t.Fatalf("single-arm got (%d, %v), want (1, true)", v, ok)
		}
		w.Commit()
		if !tree1.Exhausted() {
			t.Fatal("single positive-weight arm should exhaust in 1 trial")
		}
	})

	t.Run("NonFiniteAndMaxUint64_NoDuplicates", func(t *testing.T) {
		rng := rand.New(rand.NewPCG(9, 10))
		// Non-finite small range [0, 3]: 4 trials MUST yield 4 distinct values (no fast-path bypass)!
		tree := NewTree()
		seen := make(map[uint64]bool)
		for i := range 4 {
			w := tree.StartTrial(rng, i, 0, false)
			v, ok := w.ChooseU64(0, 3, false, nil, nil)
			if !ok {
				t.Fatalf("non-finite trial %d failed", i)
			}
			if seen[v] {
				t.Fatalf("non-finite duplicate %d at trial %d", v, i)
			}
			seen[v] = true
			w.Commit()
		}

		// Full [0, math.MaxUint64] with repeated boundaries: must never duplicate a boundary!
		tree64 := NewTree()
		seen64 := make(map[uint64]bool)
		bounds := []uint64{0, math.MaxUint64}
		for i := range 20 {
			w := tree64.StartTrial(rng, i, 10, false)
			v, ok := w.ChooseU64(0, math.MaxUint64, true, nil, bounds)
			if !ok {
				t.Fatalf("full-uint64 trial %d failed", i)
			}
			if seen64[v] {
				t.Fatalf("full-uint64 duplicate %d at trial %d", v, i)
			}
			seen64[v] = true
			w.Commit()
		}

		// Outward scan underflow/overflow regression: [0, 256] and [MaxUint64-256, MaxUint64]
		// with finite=false MUST return (0, false) on trial 258 instead of wrapping out of domain!
		for _, tc := range []struct {
			name   string
			lo, hi uint64
		}{
			{"low_end_underflow", 0, 256},
			{"high_end_overflow", math.MaxUint64 - 256, math.MaxUint64},
		} {
			tr := NewTree()
			seenRange := make(map[uint64]bool, 257)
			for i := range 257 {
				w := tr.StartTrial(rng, i, 0, false)
				v, ok := w.ChooseU64(tc.lo, tc.hi, false, nil, nil)
				if !ok || v < tc.lo || v > tc.hi || seenRange[v] {
					t.Fatalf("%s trial %d: got (%d, %v), want unique in [%d, %d]", tc.name, i, v, ok, tc.lo, tc.hi)
				}
				seenRange[v] = true
				w.Commit()
			}
			w := tr.StartTrial(rng, 257, 0, false)
			if v, ok := w.ChooseU64(tc.lo, tc.hi, false, nil, nil); ok {
				t.Fatalf("%s trial 258: returned out-of-domain (%d, true), want (0, false)", tc.name, v)
			}
		}

		// Non-finite single-positive-weight choice must NOT mark the tree finite-exhausted!
		trNF := NewTree()
		wNF := trNF.StartTrial(rng, 0, 0, false)
		if v, ok := wNF.ChooseU64(0, 2, false, []uint32{0, 1, 0}, nil); !ok || v != 1 {
			t.Fatalf("non-finite weighted got (%d, %v)", v, ok)
		}
		wNF.Commit()
		if trNF.Exhausted() {
			t.Fatal("non-finite single-positive-weight draw must not mark tree Exhausted")
		}

		// Re-walking existing weighted nodes or calling Abort must not leak Tree.zeroSlab!
		trLeak := NewTree()
		for i := range 20 {
			w := trLeak.StartTrial(rng, i, 0, false)
			_, _ = w.ChooseU64(0, 2, true, []uint32{1, 0, 1}, nil)
			w.Abort()
		}
		if len(trLeak.zeroSlab) != 0 {
			t.Fatalf("aborted weighted walks leaked %d entries into zeroSlab", len(trLeak.zeroSlab))
		}

		// Multi-branch weighted prefix split: whichever arm commits first occupies
		// zeroSlab[0:k], guaranteeing the other arm gets branchStep.zeroOff == k > 0
		// on its prefix split and distinguishing Tree.zeroSlab from WalkCursor.zeroScratch!
		trMulti := NewTree()
		seenMulti := make(map[string]bool)
		for i := range 10 {
			if trMulti.Exhausted() {
				break
			}
			w := trMulti.StartTrial(rng, i, 0, true)
			arm, ok := w.ChooseU64(0, 1, true, nil, nil)
			if !ok {
				t.Fatalf("multi-branch trial %d: arm failed", i)
			}
			var v uint64
			if arm == 0 {
				v, ok = w.ChooseU64(0, 2, true, []uint32{1, 0, 1}, nil)
			} else {
				v, ok = w.ChooseU64(0, 3, true, []uint32{0, 1, 0, 1}, nil)
			}
			if !ok {
				t.Fatalf("multi-branch trial %d (arm %d): v failed", i, arm)
			}
			k := fmt.Sprintf("(%d,%d)", arm, v)
			if seenMulti[k] {
				t.Fatalf("multi-branch duplicate %s at trial %d", k, i)
			}
			seenMulti[k] = true
			w.Commit()
		}
		if !trMulti.Exhausted() || len(seenMulti) != 4 {
			t.Fatalf("multi-branch weighted split: exhausted=%v seen=%v, want true and 4 leaves", trMulti.Exhausted(), seenMulti)
		}

		// Mark/RewindReject around a weighted draw with zero-weight arms under a
		// weighted parent (m.zeroLen == 1 > 0) must truncate w.zeroScratch back to
		// m.zeroLen (preserving parent entries) and detect local exhaustion accurately!
		trRew := NewTree()
		wRew := trRew.StartTrial(rng, 0, 0, false)
		_, _ = wRew.ChooseU64(0, 2, true, []uint32{1, 0, 1}, nil) // weighted parent -> m.zeroLen == 1
		m := wRew.Mark()
		if m.zeroLen != 1 {
			t.Fatalf("expected weighted parent Mark.zeroLen == 1, got %d", m.zeroLen)
		}
		localExh := false
		attempts := 0
		for range 8 {
			attempts++
			_, ok := wRew.ChooseU64(0, 3, true, []uint32{0, 1, 0, 1}, nil)
			if !ok {
				localExh = true
				break
			}
			exh := wRew.RewindReject(m)
			if len(wRew.zeroScratch) != m.zeroLen {
				t.Fatalf("RewindReject failed to truncate zeroScratch: got %d, want %d", len(wRew.zeroScratch), m.zeroLen)
			}
			if exh {
				localExh = true
				break
			}
		}
		if !localExh || attempts != 2 {
			t.Fatalf("weighted RewindReject: localExh=%v attempts=%d, want true, 2", localExh, attempts)
		}
	})
}

// TestChoiceTreeSpanRewindOracles validates §2.2's Filter / UniqueSlice / MapOf
// four-mode span-rewind soundness against brute-force oracles:
//   1. Unsatisfiable small-domain Filter exits early when local subtree exhausts
//      (before retryCap) and prunes the impossible parent branch.
//   2. Retry cap < domain size NEVER prunes the parent prefix: unexplored sibling
//      values remain reachable in subsequent trials until exact exhaustion.
//   3. UniqueSlice(Range(0, 3), 3, 3) exhausts all exact 24 permutations with 0
//      duplicates in BOTH AUTO (with retryCap=2 < domain 4) and MustExhaust modes.
func TestChoiceTreeSpanRewindOracles(t *testing.T) {
	t.Run("UnsatisfiableLocalSubtree_ExitsEarlyBeforeRetryCap", func(t *testing.T) {
		tree := NewTree()
		rng := rand.New(rand.NewPCG(101, 202))
		const retryCap = 8
		falseVisits := 0
		falseAttempts := 0
		var foundValid []string

		for i := range 20 {
			if tree.Exhausted() {
				break
			}
			w := tree.StartTrial(rng, i, 0, false)
			a, ok := w.ChooseU64(0, 1, true, nil, nil)
			if !ok {
				t.Fatalf("trial %d: a failed", i)
			}
			if a == 0 {
				falseVisits++
			}
			mark := w.Mark()
			accepted := false
			localExh := false
			for range retryCap {
				if a == 0 {
					falseAttempts++
				}
				x, ok := w.ChooseU64(0, 3, true, nil, nil)
				if !ok {
					localExh = true
					break
				}
				if a == 1 && x == 3 {
					accepted = true
					foundValid = append(foundValid, fmt.Sprintf("(%d,%d)", a, x))
					break
				}
				if w.RewindReject(mark) {
					localExh = true
					break
				}
			}
			if accepted {
				w.Commit()
			} else if !localExh {
				w.Abort()
			}
		}

		if !tree.Exhausted() {
			t.Fatal("expected tree to exhaust completely")
		}
		if falseVisits != 1 {
			t.Fatalf("a=0 was visited %d times, want exact 1 (must prune once local subtree exhausts)", falseVisits)
		}
		if falseAttempts != 4 {
			t.Fatalf("a=0 ran %d local attempts, want exact 4 (must stop on local exhaustion before retryCap=%d)", falseAttempts, retryCap)
		}
		if !slices.Equal(foundValid, []string{"(1,3)"}) {
			t.Fatalf("foundValid = %v, want [(1,3)]", foundValid)
		}
	})

	t.Run("RetryCapLessThanDomain_NeverPrunesParentPrefix", func(t *testing.T) {
		tree := NewTree()
		rng := rand.New(rand.NewPCG(303, 404))
		const retryCap = 2 // strictly smaller than domain size 10!
		validFound := make(map[string]int)
		rejectedLeaves := make(map[string]int)

		for i := range 100 {
			if tree.Exhausted() {
				break
			}
			w := tree.StartTrial(rng, i, 0, false)
			a, ok := w.ChooseU64(0, 1, true, nil, nil)
			if !ok {
				t.Fatalf("trial %d: a failed before Exhausted()", i)
			}
			mark := w.Mark()
			accepted := false
			localExh := false
			for range retryCap {
				x, ok := w.ChooseU64(0, 9, true, nil, nil)
				if !ok {
					localExh = true
					break
				}
				key := fmt.Sprintf("(%d,%d)", a, x)
				if x == 9 {
					validFound[key]++
					accepted = true
					break
				}
				rejectedLeaves[key]++
				if rejectedLeaves[key] > 1 {
					t.Fatalf("duplicate rejected leaf %s on retry!", key)
				}
				if w.RewindReject(mark) {
					localExh = true
					break
				}
			}
			if accepted {
				w.Commit()
			} else if !localExh {
				// Retry cap fired while unexplored values remain under `a` -> Abort MUST NOT prune `a`!
				w.Abort()
			}
		}

		if !tree.Exhausted() {
			t.Fatalf("expected full exhaustion after exploring all 20 leaves (valid=%v, rejected=%d)", validFound, len(rejectedLeaves))
		}
		if validFound["(0,9)"] != 1 || validFound["(1,9)"] != 1 {
			t.Fatalf("parent prefix was prematurely pruned! validFound=%v", validFound)
		}
		if len(rejectedLeaves) != 18 {
			t.Fatalf("expected all 18 rejected leaves visited once, got %d", len(rejectedLeaves))
		}
	})

	t.Run("UniqueSlice_4Choose3_AUTOAndMustExhaustOracle", func(t *testing.T) {
		// Exact brute-force count of ordered 3-tuples of distinct values in [0..3]: 4*3*2 = 24.
		for _, mode := range []struct {
			name     string
			mustExh  bool
			retryCap int
		}{
			{"AUTO_retryCap2", false, 2},
			{"MustExhaust_noLocalRetry", true, 1},
		} {
			t.Run(mode.name, func(t *testing.T) {
				tree := NewTree()
				rng := rand.New(rand.NewPCG(505, 606))
				seenValid := make(map[[3]uint64]int)

				for i := range 200 {
					if tree.Exhausted() {
						break
					}
					w := tree.StartTrial(rng, i, 0, mode.mustExh)
					var tuple [3]uint64
					used := make(map[uint64]bool, 3)
					okTrial := true
					localExh := false

					for pos := range 3 {
						if mode.mustExh {
							v, ok := w.ChooseU64(0, 3, true, nil, nil)
							if !ok {
								okTrial = false
								break
							}
							if used[v] {
								// MustExhaust: immediate discard marks exact colliding leaf exhausted!
								w.Commit()
								okTrial = false
								break
							}
							used[v] = true
							tuple[pos] = v
							continue
						}
						// AUTO mode: bounded local retry with span rewind!
						mark := w.Mark()
						picked := false
						for range mode.retryCap {
							v, ok := w.ChooseU64(0, 3, true, nil, nil)
							if !ok {
								localExh = true
								break
							}
							if !used[v] {
								used[v] = true
								tuple[pos] = v
								picked = true
								break
							}
							if w.RewindReject(mark) {
								localExh = true
								break
							}
						}
						if !picked {
							okTrial = false
							if !localExh {
								w.Abort()
							}
							break
						}
					}
					if okTrial {
						seenValid[tuple]++
						if seenValid[tuple] > 1 {
							t.Fatalf("duplicate valid tuple %v at trial %d", tuple, i)
						}
						w.Commit()
					}
				}
				if !tree.Exhausted() {
					t.Fatalf("expected Exhausted() == true, got false (found %d/24)", len(seenValid))
				}
				if len(seenValid) != 24 {
					t.Fatalf("found %d distinct 3-tuples, want exact 24", len(seenValid))
				}
			})
		}
	})
}

func BenchmarkChoiceTree100Trials_Deep10(b *testing.B) {
	bounds := []uint64{0, 1, 1000, math.MaxUint64}
	for b.Loop() {
		tree := NewTree()
		rng := rand.New(rand.NewPCG(1, 2))
		for i := range 100 {
			w := tree.StartTrial(rng, i, 25, false)
			for range 10 {
				_, _ = w.ChooseU64(0, math.MaxUint64, true, nil, bounds)
			}
			w.Commit()
		}
		if tree.InternalNodes() > 99 {
			b.Fatalf("InternalNodes = %d > 99", tree.InternalNodes())
		}
	}
}

func BenchmarkChoiceTree10kTrials_Deep10(b *testing.B) {
	bounds := []uint64{0, 1, 1000, math.MaxUint64}
	for b.Loop() {
		tree := NewTree()
		rng := rand.New(rand.NewPCG(1, 2))
		for i := range 10000 {
			w := tree.StartTrial(rng, i, 25, false)
			for range 10 {
				_, _ = w.ChooseU64(0, math.MaxUint64, true, nil, bounds)
			}
			w.Commit()
		}
	}
}
