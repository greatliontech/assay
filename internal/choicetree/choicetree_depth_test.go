package choicetree

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestRecursiveDepthLinearBiasAndSwarmFirstPos(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x7777, 0x8888))

	// 1. Inside SpanRecursive (recDepth >= 1), firstPos (2 for [0, 0, 1, 1]) MUST always remain
	//    Swarm-enabled, while at recDepth == 0 Swarm strictly masks arm 2 out.
	weightsWithLeadingZeros := []uint32{0, 0, 1, 1}
	swarmOnlyArm3 := []bool{false, false, false, true}

	for trial := range 20 {
		w := NewTree().StartTrial(rng, trial, 5, false)
		arm, err := w.ChooseChoice(weightsWithLeadingZeros, swarmOnlyArm3, 0)
		if err != nil || arm != 3 {
			t.Fatalf("recDepth=0 Swarm trial %d picked (%d,%v), want arm 3", trial, arm, err)
		}
	}

	wb1 := NewTree().StartTrial(rng, 0, 10, false)
	if arm, err := wb1.ChooseChoice(weightsWithLeadingZeros, swarmOnlyArm3, 1); err != nil || arm != 2 {
		t.Fatalf("recDepth=1 boundary trial 0 with Swarm [F,F,F,T] picked (%d,%v), want firstPos=2", arm, err)
	}
	var saw2, saw3 bool
	for range 64 {
		w := NewTree().StartTrial(rng, 0, 0, false)
		arm, err := w.ChooseChoice(weightsWithLeadingZeros, swarmOnlyArm3, 1)
		if err != nil || (arm != 2 && arm != 3) {
			t.Fatalf("recDepth=1 weighted Swarm picked (%d,%v)", arm, err)
		}
		if arm == 2 {
			saw2 = true
		} else {
			saw3 = true
		}
	}
	if !saw2 || !saw3 {
		t.Fatalf("recDepth=1 weighted Swarm failed to sample both firstPos=2 and arm 3: saw2=%v saw3=%v", saw2, saw3)
	}

	// 1b. Joint (1 <= recDepth <= 15) x Swarm with a Swarm-disabled non-firstPos positive arm:
	//     baseWeights = [0, 1, 100, 12], swarmEnabled = [false, false, false, true]:
	//     firstPos = 1 (forced enabled by recDepth >= 1), arm 2 (weight 100) MUST remain Swarm-masked
	//     while {1, 3} are unexhausted, and at recDepth = 15 linear bias favors firstPos = 1 over arm 3!
	jointWts := []uint32{0, 1, 100, 12}
	jointSwarm := []bool{false, false, false, true}
	for trial := range 40 {
		w := NewTree().StartTrial(rng, trial, 5, false)
		arm, err := w.ChooseChoice(jointWts, jointSwarm, 1)
		if err != nil || (arm != 1 && arm != 3) {
			t.Fatalf("recDepth=1 joint Swarm leaked masked arm 2: got (%d,%v)", arm, err)
		}
	}
	// Once {1, 3} are exhausted in a single Tree at recDepth = 1, trial 2 MUST fall back to masked arm 2.
	jointTree := NewTree()
	for trial := range 2 {
		wj := jointTree.StartTrial(rng, trial, 10, false)
		arm, err := wj.ChooseChoice(jointWts, jointSwarm, 1)
		if err != nil || (arm != 1 && arm != 3) {
			t.Fatalf("jointTree trial %d = (%d,%v)", trial, arm, err)
		}
		wj.Commit()
	}
	wjFallback := jointTree.StartTrial(rng, 2, 10, false)
	if arm, err := wjFallback.ChooseChoice(jointWts, jointSwarm, 1); err != nil || arm != 2 {
		t.Fatalf("jointTree fallback after exhausting {1,3} = (%d,%v), want 2", arm, err)
	}
	wjFallback.Commit()

	// At recDepth = 15 under jointSwarm, arm 2 MUST remain masked (0 hits) while linear bias
	// favors firstPos = 1 (effFirst = 13*1 + 12*12 = 157) over arm 3 (eff3 = 1*12 = 12 -> ~92.9% arm 1!).
	var joint15Hits1, joint15Hits3 int
	for range 200 {
		arm, err := NewTree().StartTrial(rng, 0, 0, false).ChooseChoice(jointWts, jointSwarm, 15)
		if err != nil || (arm != 1 && arm != 3) {
			t.Fatalf("recDepth=15 joint Swarm picked (%d,%v), expected only {1,3}", arm, err)
		}
		if arm == 1 {
			joint15Hits1++
		} else {
			joint15Hits3++
		}
	}
	if joint15Hits1 < 165 || joint15Hits3 == 0 {
		t.Fatalf("recDepth=15 joint Swarm failed linear bias: arm1=%d arm3=%d", joint15Hits1, joint15Hits3)
	}

	// Mismatched-length swarmEnabled slices (shorter or longer than baseWeights) MUST be ignored cleanly without panic.
	if arm, err := NewTree().StartTrial(rng, 1, 10, false).ChooseChoice([]uint32{1, 1}, []bool{false}, 0); err != nil || arm != 1 {
		t.Fatalf("short swarmEnabled ChooseChoice = (%d,%v), want boundary arm 1", arm, err)
	}
	// Over-long []bool{false, true, false} on trialIdx=0, boundCap=10: if honored via >=, picks arm 1;
	// ignoring mismatched-length Swarm picks boundary arm 0!
	if arm, err := NewTree().StartTrial(rng, 0, 10, false).ChooseChoice([]uint32{1, 1}, []bool{false, true, false}, 0); err != nil || arm != 0 {
		t.Fatalf("long swarmEnabled ChooseChoice = (%d,%v), want boundary arm 0", arm, err)
	}

	// 2. Boundary phase cutoff at recDepth == 4:
	for range 20 {
		w3 := NewTree().StartTrial(rng, 1, 10, false)
		if arm, err := w3.ChooseChoice([]uint32{1, 1}, nil, 3); err != nil || arm != 1 {
			t.Fatalf("recDepth=3 boundary trial 1 picked (%d,%v), want deterministic arm 1", arm, err)
		}
	}
	arm0AtDepth4BoundaryTrial := 0
	for range 100 {
		w4 := NewTree().StartTrial(rng, 1, 10, false)
		arm, err := w4.ChooseChoice([]uint32{1, 1}, nil, 4)
		if err != nil {
			t.Fatal(err)
		}
		if arm == 0 {
			arm0AtDepth4BoundaryTrial++
		}
	}
	if arm0AtDepth4BoundaryTrial < 30 || arm0AtDepth4BoundaryTrial > 80 {
		t.Fatalf("recDepth=4 during trialIdx<boundCap did not switch to linear bias: arm0=%d/100", arm0AtDepth4BoundaryTrial)
	}

	// 3. Maximum recursion depth recDepth >= 16 (REQ-eng-spans: recursive-depth & combinator-framing):
	//    Forces firstPos deterministically across AUTO (lifting Swarm mask and ignoring HintChoice) and
	//    MustExhaust, emitting zero ChoiceTree steps and consuming zero HintSource calls.
	for _, depth := range []int{16, 17, 32} {
		for _, mustExh := range []bool{false, true} {
			tr := NewTree()
			h := &stubHintSource{choices: []uint64{3}}
			wd := tr.StartTrial(rng, 1, 10, mustExh)
			wd.SetHint(h)
			arm, err := wd.ChooseChoice([]uint32{0, 0, 1, 1_000_000}, swarmOnlyArm3, depth)
			if err != nil || arm != 2 {
				t.Fatalf("depth=%d mustExh=%v ChooseChoice = (%d,%v), want forced firstPos=2", depth, mustExh, arm, err)
			}
			if h.calls != 0 || len(wd.path) != 0 || wd.nodeDepth != 0 {
				t.Fatalf("depth=%d mustExh=%v emitted hintCalls=%d pathLen=%d nodeDepth=%d, want 0/0/0",
					depth, mustExh, h.calls, len(wd.path), wd.nodeDepth)
			}
			wd.Commit()
			if !tr.Exhausted() {
				t.Fatalf("depth=%d forced ChooseChoice did not behave as 0-choice singleton", depth)
			}
		}
	}

	// 4. Exact skewed 3-positive-arm linear interpolation across recDepth = 0, 3, 4, 9, 15:
	//    Using skewed weights [0, 1, 6, 6] (firstPos = 1 with firstWt = 1, arms 2 & 3 with otherTotal = 12,
	//    total base W = 13 -> denominator 13*13 = 169):
	//    - d = 0 and d = 3: P(1) = 13/169 (~1300/16900), P(2) = 78/169 (~7800), P(3) = 78/169 (~7800)
	//    - d = 4:           P(1) = (13*1 + 1*12)/169 = 25/169 (~2500),  P(2) = 72/169 (~7200), P(3) = 72/169 (~7200)
	//    - d = 9:           P(1) = (13*1 + 6*12)/169 = 85/169 (~8500),  P(2) = 42/169 (~4200), P(3) = 42/169 (~4200)
	//    - d = 15:          P(1) = (13*1 + 12*12)/169 = 157/169 (~15700), P(2) = 6/169 (~600),  P(3) = 6/169 (~600)
	//    This simultaneously pins otherTotal += wt across >=3 positive arms, firstWt != otherTotal asymmetry,
	//    and exact constants 13, (d - 3), and (16 - d).
	skewWeights := []uint32{0, 1, 6, 6}
	const skewSamples = 16900
	sampleSkew := func(depth int) [4]int {
		var counts [4]int
		localRng := rand.New(rand.NewPCG(0x4321, uint64(200+depth)))
		for range skewSamples {
			arm, err := NewTree().StartTrial(localRng, 0, 0, false).ChooseChoice(skewWeights, nil, depth)
			if err != nil {
				t.Fatalf("skew depth %d: %v", depth, err)
			}
			counts[arm]++
		}
		if counts[0] != 0 {
			t.Fatalf("skew depth %d picked zero-weight arm 0", depth)
		}
		return counts
	}
	checkArm := func(depth, arm, got, want, tol int) {
		t.Helper()
		if got < want-tol || got > want+tol {
			t.Fatalf("depth %d arm %d: hits = %d/%d, want %d ± %d", depth, arm, got, skewSamples, want, tol)
		}
	}

	for _, d := range []int{0, 1, 2, 3} {
		cd := sampleSkew(d)
		checkArm(d, 1, cd[1], 1300, 160)
		checkArm(d, 2, cd[2], 7800, 260)
		checkArm(d, 3, cd[3], 7800, 260)
	}

	c4 := sampleSkew(4)
	c9 := sampleSkew(9)
	c15 := sampleSkew(15)

	checkArm(4, 1, c4[1], 2500, 200)
	checkArm(4, 2, c4[2], 7200, 260)
	checkArm(4, 3, c4[3], 7200, 260)

	checkArm(9, 1, c9[1], 8500, 260)
	checkArm(9, 2, c9[2], 4200, 240)
	checkArm(9, 3, c9[3], 4200, 240)

	checkArm(15, 1, c15[1], 15700, 150)
	checkArm(15, 2, c15[2], 600, 110)
	checkArm(15, 3, c15[3], 600, 110)

	// Equal-weight [1, 1] at d = 4 over 26,000 draws: exact P(0) = 14/26 (14,000 ± 220),
	// whereas 12*firstWt yields 13/25 = 0.5200 (13,520) and 14*firstWt yields 15/27 = 0.5556 (14,444).
	eqRng := rand.New(rand.NewPCG(0x9999, 0xaaaa))
	eq0Hits := 0
	const eqSamples = 26000
	for range eqSamples {
		arm, err := NewTree().StartTrial(eqRng, 0, 0, false).ChooseChoice([]uint32{1, 1}, nil, 4)
		if err != nil {
			t.Fatal(err)
		}
		if arm == 0 {
			eq0Hits++
		}
	}
	if eq0Hits < 14000-220 || eq0Hits > 14000+220 {
		t.Fatalf("equal [1,1] depth 4: arm 0 hits = %d/%d, want 14000 ± 220", eq0Hits, eqSamples)
	}

	// Verify uint32 MaxUint32 weights never overflow 64-bit arithmetic at recDepth = 15.
	maxWts := []uint32{0, math.MaxUint32, math.MaxUint32, math.MaxUint32}
	var maxHits1 int
	for range 200 {
		arm, err := NewTree().StartTrial(rng, 0, 0, false).ChooseChoice(maxWts, nil, 15)
		if err != nil || arm == 0 {
			t.Fatalf("MaxUint32 depth 15 = (%d,%v)", arm, err)
		}
		if arm == 1 {
			maxHits1++
		}
	}
	if maxHits1 < 170 {
		t.Fatalf("MaxUint32 depth 15 overflowed weight bias: hits=%d/200", maxHits1)
	}

	// 5. When firstPos is already exhausted at a ChoiceTree node, recDepth >= 4 MUST preserve
	//    remaining unexhausted arms' relative weights (firstWt == 0 guard).
	exhFirstTree := NewTree()
	wf0 := exhFirstTree.StartTrial(rng, 0, 0, false)
	wf0.SetHint(&stubHintSource{choices: []uint64{0}})
	if a, err := wf0.ChooseChoice([]uint32{1, 1, 100}, nil, 15); err != nil || a != 0 {
		t.Fatalf("exhaust firstPos setup = (%d,%v)", a, err)
	}
	wf0.Commit()

	arm2Hits := 0
	for range 100 {
		wf := exhFirstTree.StartTrial(rng, 1, 0, false)
		a, err := wf.ChooseChoice([]uint32{1, 1, 100}, nil, 15)
		if err != nil || a == 0 {
			t.Fatalf("exhausted firstPos draw = (%d,%v)", a, err)
		}
		if a == 2 {
			arm2Hits++
		}
		wf.Abort()
	}
	if arm2Hits < 85 {
		t.Fatalf("exhausted firstPos lost relative weights [1, 100] at recDepth=15: arm2Hits=%d/100", arm2Hits)
	}

	// 6. MustExhaust MUST NOT apply recDepth = 15 linear bias (arm 1 with weight 1,000,000 wins on trial 0).
	wm := NewTree().StartTrial(rng, 0, 0, true)
	if arm, err := wm.ChooseChoice([]uint32{1, 1_000_000}, nil, 15); err != nil || arm != 1 {
		t.Fatalf("MustExhaust applied recDepth=15 bias: got (%d,%v), want arm 1", arm, err)
	}
}
