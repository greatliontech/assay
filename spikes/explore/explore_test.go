package explore

import (
	"bytes"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// TestMakeFuzzSplitStructuralInvariance proves that inserting/deleting a byte
// inside a head payload leaves tail structural/control choices 100% invariant
// under SplitFuzzStream, while SeqFuzzStream scrambles them.
func TestMakeFuzzSplitStructuralInvariance(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 99))
	const trials = 500
	splitPreserved := 0
	seqPreserved := 0

	for range trials {
		// Build a 48-byte fuzz buffer.
		buf := make([]byte, 48)
		for i := range buf {
			buf[i] = byte(rng.IntN(256))
		}
		// Control mutation: insert 1 byte at position 0 (head payload edit).
		mut := append([]byte{0xAB}, buf...)

		pSplit1 := DecodePacket(NewSplitFuzzStream(buf))
		pSplit2 := DecodePacket(NewSplitFuzzStream(mut))
		if pSplit1.Version == pSplit2.Version &&
			pSplit1.Mode == pSplit2.Mode &&
			pSplit1.FlagA == pSplit2.FlagA &&
			pSplit1.FlagB == pSplit2.FlagB &&
			pSplit1.Check == pSplit2.Check {
			splitPreserved++
		}

		pSeq1 := DecodePacket(NewSeqFuzzStream(buf))
		pSeq2 := DecodePacket(NewSeqFuzzStream(mut))
		if pSeq1.Version == pSeq2.Version &&
			pSeq1.Mode == pSeq2.Mode &&
			pSeq1.FlagA == pSeq2.FlagA &&
			pSeq1.FlagB == pSeq2.FlagB &&
			pSeq1.Check == pSeq2.Check {
			seqPreserved++
		}
	}
	t.Logf("Structural field invariance under head byte insert: Split=%d/%d (%.1f%%), Seq=%d/%d (%.1f%%)",
		splitPreserved, trials, 100*float64(splitPreserved)/trials,
		seqPreserved, trials, 100*float64(seqPreserved)/trials)

	if splitPreserved < trials*95/100 {
		t.Fatalf("expected SplitFuzzStream structural invariance >= 95%%, got %d/%d", splitPreserved, trials)
	}
	if seqPreserved > trials*10/100 {
		t.Fatalf("expected SeqFuzzStream invariance < 10%%, got %d/%d", seqPreserved, trials)
	}
}

// TestMakeFuzzOOMCap proves adversarial all-0xFF short buffers cannot trigger huge
// allocations and that minLen is always honored even when rem == minLen or minLen == maxLen.
func TestMakeFuzzOOMCap(t *testing.T) {
	evil := bytes.Repeat([]byte{0xff}, 16)
	s := NewSplitFuzzStream(evil)
	b := s.Bytes(0, 1<<30) // asks for up to 1 GiB!
	if len(b) > len(evil) {
		t.Fatalf("OOM cap violated: allocated %d bytes from %d-byte fuzz input", len(b), len(evil))
	}

	// Regression: rem == minLen and minLen == maxLen must never return fewer than minLen bytes!
	for _, tc := range []struct {
		name   string
		stream FuzzStream
		minL   int
		maxL   int
	}{
		{"split_rem_eq_min", NewSplitFuzzStream(make([]byte, 4)), 4, 16},
		{"split_fixed_len", NewSplitFuzzStream(make([]byte, 4)), 4, 4},
		{"compact_rem_eq_min", NewSplitCompactFuzzStream(make([]byte, 4)), 4, 16},
		{"compact_fixed_len", NewSplitCompactFuzzStream(make([]byte, 4)), 4, 4},
		{"split_rem_gt_min_by_1", NewSplitFuzzStream(make([]byte, 5)), 4, 16},
		{"compact_rem_gt_min_by_1", NewSplitCompactFuzzStream(make([]byte, 5)), 4, 16},
	} {
		got := tc.stream.Bytes(tc.minL, tc.maxL)
		if len(got) < tc.minL || len(got) > tc.maxL {
			t.Fatalf("%s: got len=%d, want [%d, %d]", tc.name, len(got), tc.minL, tc.maxL)
		}
	}
}

// TestMakeFuzzSplitVsSeqConvergence models a real coverage-guided fuzzer on a
// gated protocol parser:
//   - Gate 1 (structural header & footer fields drawn around variable-length
//     payloads): Version == 5 && Mode == 11 && FlagA && !FlagB && Check&0x0F == 0x0A
//   - Gate 2 (reached ONLY when Gate 1 passes): len(Key) >= 3 && Key[0..2] == {1,2,3} (low nibble)
//   - Gate 3 (reached ONLY when Gate 2 passes): len(Body) >= 3 && Body[0..2] == {4,5,6} (low nibble) -> BUG!
//
// In a naive sequential stream, growing Key or Body via byte-insertion shifts
// Mode/FlagA/FlagB/Check and immediately drops out of Gate 1! In SplitFuzzStream,
// tail control choices stay locked while the fuzzer grows and mutates head payloads.
func TestMakeFuzzSplitVsSeqConvergence(t *testing.T) {
	// Returns reached coverage milestone bitmask (modeling edge coverage) + bug hit.
	evalPacket := func(p Packet) (edges uint32, bug bool) {
		if p.Version != 5 {
			return edges, false
		}
		edges |= 1 << 0
		if p.Mode != 11 {
			return edges, false
		}
		edges |= 1 << 1
		if !p.FlagA || p.FlagB {
			return edges, false
		}
		edges |= 1 << 2
		if p.Check&0x0F != 0x0A {
			return edges, false
		}
		edges |= 1 << 3
		// Gate 1 passed! Now inspect variable-length Key:
		wantKey := []byte{1, 2, 3}
		if len(p.Key) < 1 {
			return edges, false
		}
		edges |= 1 << 4
		if p.Key[0]&0x0F != wantKey[0] {
			return edges, false
		}
		edges |= 1 << 5
		if len(p.Key) < 2 {
			return edges, false
		}
		edges |= 1 << 6
		if p.Key[1]&0x0F != wantKey[1] {
			return edges, false
		}
		edges |= 1 << 7
		if len(p.Key) < 3 {
			return edges, false
		}
		edges |= 1 << 8
		if p.Key[2]&0x0F != wantKey[2] {
			return edges, false
		}
		edges |= 1 << 9
		// Gate 2 passed! Now inspect variable-length Body:
		wantBody := []byte{4, 5, 6}
		if len(p.Body) < 1 {
			return edges, false
		}
		edges |= 1 << 10
		if p.Body[0]&0x0F != wantBody[0] {
			return edges, false
		}
		edges |= 1 << 11
		if len(p.Body) < 2 {
			return edges, false
		}
		edges |= 1 << 12
		if p.Body[1]&0x0F != wantBody[1] {
			return edges, false
		}
		edges |= 1 << 13
		if len(p.Body) < 3 {
			return edges, false
		}
		edges |= 1 << 14
		if p.Body[2]&0x0F != wantBody[2] {
			return edges, false
		}
		edges |= 1 << 15
		return edges, true
	}

	runFuzz := func(seed uint64, mode int, maxIters int) (hit bool, iters int, maxEdges int) {
		rng := rand.New(rand.NewPCG(seed, seed^0x123456789abcdef))
		// Minimal 8-byte initial seed (must grow via byte insertion to satisfy Gate 2 & Gate 3).
		corpus := [][]byte{make([]byte, 8)}
		seenMask := uint32(0)
		for i := range maxIters {
			parent := corpus[rng.IntN(len(corpus))]
			cand := MutateBytes(rng, parent)
			var p Packet
			switch mode {
			case 0:
				p = DecodePacket(NewSeqFuzzStream(cand))
			case 1:
				p = DecodePacket(NewSplitFuzzStream(cand))
			case 2:
				p = DecodePacket(NewSplitCompactFuzzStream(cand))
			case 3:
				p = DecodePacket(NewSplitDelimFuzzStream(cand))
			}
			edges, bug := evalPacket(p)
			if edges&^seenMask != 0 {
				seenMask |= edges
				corpus = append(corpus, cand)
			}
			if bug {
				return true, i + 1, 16
			}
		}
		cnt := 0
		for b := range 16 {
			if seenMask&(1<<b) != 0 {
				cnt++
			}
		}
		return false, maxIters, cnt
	}

	const seeds = 20
	const budget = 30000
	var hits, iters, edges [4]int
	for s := range uint64(seeds) {
		for m := range 4 {
			h, n, e := runFuzz(100+s, m, budget)
			if h {
				hits[m]++
			}
			iters[m] += n
			edges[m] += e
		}
	}
	t.Logf("Gated parser fuzz convergence (%d seeds, budget %d):", seeds, budget)
	t.Logf("  Seq (naive head):          hits=%2d/%d (avg %5d iters, avg %.1f/16 edges)", hits[0], seeds, iters[0]/seeds, float64(edges[0])/seeds)
	t.Logf("  Split (tail-len uniform):  hits=%2d/%d (avg %5d iters, avg %.1f/16 edges)", hits[1], seeds, iters[1]/seeds, float64(edges[1])/seeds)
	t.Logf("  SplitCompact (tail-len):   hits=%2d/%d (avg %5d iters, avg %.1f/16 edges)", hits[2], seeds, iters[2]/seeds, float64(edges[2])/seeds)
	t.Logf("  SplitDelim (LLVM FDP):     hits=%2d/%d (avg %5d iters, avg %.1f/16 edges)", hits[3], seeds, iters[3]/seeds, float64(edges[3])/seeds)

	if hits[2] <= hits[0] {
		t.Fatalf("expected SplitCompact to beat Seq: Seq=%d SplitCompact=%d", hits[0], hits[2])
	}
}

// TestTargetGuidedVsRandom verifies deterministic t.Target hill-climbing / elite
// archives vs plain random search on:
//  1. A deep narrow numeric/path target (10 independent coordinates must sum near 10000).
//  2. Multi-objective competing targets ("left" vs "right" where only "right" hides the bug).
func TestTargetGuidedVsRandom(t *testing.T) {
	// Problem 1: 8-coordinate narrow target sum >= 7600 (out of [0..1000]^8).
	// Random probability of sum >= 7600 is tiny (~10^-7), impossible in 2000 random trials.
	propSum := func(rt *TargetT) {
		var sum int64
		for range 8 {
			sum += rt.IntRange(0, 1000)
		}
		rt.Target(float64(sum), "sum")
		if sum >= 7600 {
			rt.Fail()
		}
	}

	rRand := RunRandom(1, 2000, propSum)
	rTgt1 := RunTargeted(1, 2000, propSum)
	rTgt2 := RunTargeted(1, 2000, propSum)

	t.Logf("8D sum>=7600 (budget 2000): Random found=%v (best=%.0f), Targeted found=%v in %d trials (best=%.0f)",
		rRand.Found, rRand.BestScore["sum"], rTgt1.Found, rTgt1.Trials, rTgt1.BestScore["sum"])

	if !rTgt1.Found {
		t.Fatalf("expected Targeted to find 8D sum>=7600 within 2000 trials (best=%.0f)", rTgt1.BestScore["sum"])
	}
	// Determinism invariant: identical seed MUST produce identical trial count and trace!
	if rTgt1.Trials != rTgt2.Trials || !slices.Equal(rTgt1.Final, rTgt2.Final) {
		t.Fatalf("Targeted exploration not deterministic! trials %d vs %d", rTgt1.Trials, rTgt2.Trials)
	}

	// Problem 2: Multi-objective competing targets ("trap" has higher absolute scale 1e6,
	// "real" has scale 0..1000 and hides the bug at >= 920). Per-label archives ensure
	// "trap" cannot starve "real"!
	propMulti := func(rt *TargetT) {
		mode := rt.IntRange(0, 1)
		var acc int64
		for range 6 {
			acc += rt.IntRange(0, 200)
		}
		if mode == 0 {
			rt.Target(float64(acc)*1000, "trap")
		} else {
			rt.Target(float64(acc), "real")
			if acc >= 1120 {
				rt.Fail()
			}
		}
	}
	rMultiRand := RunRandom(7, 3000, propMulti)
	rMultiTgt := RunTargeted(7, 3000, propMulti)
	t.Logf("Multi-objective trap vs real (budget 3000): Random found=%v (best real=%.0f), Targeted found=%v in %d trials (best real=%.0f)",
		rMultiRand.Found, rMultiRand.BestScore["real"], rMultiTgt.Found, rMultiTgt.Trials, rMultiTgt.BestScore["real"])
	if !rMultiTgt.Found {
		t.Fatalf("expected per-label archive to defeat high-scale trap and find bug in 3000 trials")
	}

	// Verify NaN is ignored while +/-Inf are ordered safely and full int64 ranges
	// do not panic or overflow inside mutateTrace!
	propEdge := func(rt *TargetT) {
		v := rt.IntRange(math.MinInt64, math.MaxInt64)
		rt.Target(math.NaN(), "nan")
		rt.Target(math.Inf(1), "posinf")
		rt.Target(math.Inf(-1), "neginf")
		if v > 0 {
			rt.Target(float64(v), "pos")
		}
	}
	rEdge := RunTargeted(9, 200, propEdge)
	if _, hasNaN := rEdge.BestScore["nan"]; hasNaN {
		t.Fatalf("NaN score must be ignored, got BestScore[nan]=%v", rEdge.BestScore["nan"])
	}
	if !math.IsInf(rEdge.BestScore["posinf"], 1) {
		t.Fatalf("expected +Inf recorded for posinf, got %v", rEdge.BestScore["posinf"])
	}
	if !math.IsInf(rEdge.BestScore["neginf"], -1) {
		t.Fatalf("expected -Inf recorded for neginf, got %v", rEdge.BestScore["neginf"])
	}
}

// TestSwarmVsUniform validates WithSwarm() on a 12-op state machine where
// ops 3..11 are distractors (with ops 3..5 acting as "Reset" that clear state!)
// and the bug triggers when ops 0, 1, 2 occur without an intervening Reset!
func TestSwarmVsUniform(t *testing.T) {
	// 12 ops:
	//   op 0: Open
	//   op 1: Write (requires Open)
	//   op 2: Commit (requires Write >= 4 times since Open) -> BUG!
	//   ops 3, 4, 5: Reset/Close (clears Open & Write count!)
	//   ops 6..11: Noop distractors
	checkBug := func(seq []int) bool {
		open := false
		writes := 0
		for _, op := range seq {
			switch op {
			case 0:
				open = true
			case 1:
				if open {
					writes++
				}
			case 2:
				if open && writes >= 4 {
					return true
				}
			case 3, 4, 5:
				open = false
				writes = 0
			}
		}
		return false
	}

	const seeds = 30
	const budget = 2000
	swarmHits, unifHits := 0, 0
	swarmTrials, unifTrials := 0, 0
	for s := range uint64(seeds) {
		f1, n1 := RunSwarmSearch(200+s, budget, 20, 12, true, checkBug)
		f2, n2 := RunSwarmSearch(200+s, budget, 20, 12, false, checkBug)
		if f1 {
			swarmHits++
		}
		if f2 {
			unifHits++
		}
		swarmTrials += n1
		unifTrials += n2
	}
	t.Logf("Swarm vs Uniform on 12-op Reset-diluted machine (%d seeds, budget %d): Swarm hits=%d/%d (avg %d trials), Uniform hits=%d/%d (avg %d trials)",
		seeds, budget, swarmHits, seeds, swarmTrials/seeds, unifHits, seeds, unifTrials/seeds)

	if swarmHits <= unifHits || swarmTrials >= unifTrials {
		t.Fatalf("expected Swarm to beat Uniform: Swarm=%d/%d (%d avg) vs Uniform=%d/%d (%d avg)",
			swarmHits, seeds, swarmTrials/seeds, unifHits, seeds, unifTrials/seeds)
	}
}
