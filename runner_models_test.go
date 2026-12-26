package assay

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
	"github.com/greatliontech/assay/internal/shrink"
)

// Constructive ground-truth models for AUTO, MustExhaust, Filter modes,
// Swarm, Target annealing, VerdictKey inlining, config precedence, eager repro,
// and AssertShrinks.

func TestCheckAutoMustExhaustSwarmAndTargetModels(t *testing.T) {
	// 1. AUTO early exhaustion completion on a finite 3x2 = 6-state space.
	spyAutoExh := newSpyTB(t, "TestAutoExh")
	seenAuto := make(map[string]int)
	stAuto := Check(spyAutoExh, func(at *T) {
		a := testIntGen(-1, 1, 0).Draw(at, "a")
		b := testBoolGen(0.5).Draw(at, "b")
		seenAuto[fmt.Sprintf("%d:%v", a, b)]++
	}, WithChecks(100), WithEnv(nil))
	if spyAutoExh.Failed() || !stAuto.Exhausted || stAuto.Checks != 6 || len(seenAuto) != 6 {
		t.Fatalf("AUTO early exhaustion: stats=%+v seen=%d err=%s", stAuto, len(seenAuto), spyAutoExh.joinedErrors())
	}

	// Exact synchronized diagonal boundary phase cap = checks / 4 (REQ-eng-boundary-phase):
	// Over [0, 1_000_000_000] (target 0 -> 4 boundary entries: 0, 1, 1e9, 1e9-1),
	// WithChecks(16) runs boundCap = 16/4 = 4 diagonal trials where independent draws (a, b)
	// synchronize to identical boundary values (a == b on trials 0..3) and exit boundary phase on trial 4!
	spyBound := newSpyTB(t, "TestExactBoundaryCap")
	var pairEqual []bool
	bigG := testIntGen(0, 1_000_000_000, 0)
	Check(spyBound, func(at *T) {
		a := bigG.Draw(at, "a")
		b := bigG.Draw(at, "b")
		pairEqual = append(pairEqual, a == b)
	}, WithChecks(16), WithSeed(42), WithEnv(nil))
	spyBound.requirePass(t)
	if len(pairEqual) != 16 || !pairEqual[0] || !pairEqual[1] || !pairEqual[2] || !pairEqual[3] || pairEqual[4] {
		t.Fatalf("exact checks/4 boundary phase violated: pairEqual[:6]=%v", pairEqual[:6])
	}

	// 2. MustExhaust over dependent multi-primitive tree (Choice, Bool, Int, Uint, Bytes, Runes, Rune, Perm, Singletons).
	abB := ir.ByteRangeAlphabet('a', 'b')
	xyR := ir.CustomRuneAlphabet("xy")
	oneB := ir.CustomByteAlphabet([]byte{'k'})
	oneR := ir.CustomRuneAlphabet("q")
	loSing32, _ := ir.Float32ToRank(2.5, 0)
	loSing64, _ := ir.Float64ToRank(-3.5, 0)

	spyMust := newSpyTB(t, "TestMustExhaustDependent")
	seenMust := make(map[string]int)
	armGen := testBranchGen([]uint32{1, 1, 1}, []*Gen[string]{
		Custom(func(at *T) string {
			// Arm 0: Bytes(1,1,"ab") x Rune("xy") -> 2 x 2 = 4 leaves (+ singletons emitting 0 choices!)
			_ = testBoolGen(0).draw(at)
			_ = testBoolGen(1).draw(at)
			_ = testIntGen(7, 7, 7).draw(at)
			_ = testUintGen(9, 9).draw(at)
			_ = testFloat32Gen(0, loSing32, loSing32, choicetree.DistBiased).draw(at)
			_ = testFloat64Gen(0, loSing64, loSing64, choicetree.DistBiased).draw(at)
			_ = testBytesGen(0, 0, &abB).draw(at)
			_ = testBytesGen(2, 2, &oneB).draw(at)
			_ = testRunesGen(0, 0, &xyR).draw(at)
			_ = testRunesGen(2, 2, &oneR).draw(at)
			_ = testRuneGen(&oneR).draw(at)
			_ = testSampleIdxGen(1).draw(at)
			_ = testPermDigitsGen(1).draw(at)
			_ = testSliceIntGen(0, 0, testIntGen(0, 5, 0)).draw(at)
			bs := testBytesGen(1, 1, &abB).draw(at)
			rn := testRuneGen(&xyR).draw(at)
			return fmt.Sprintf("0:%s:%c", bs, rn)
		}),
		Custom(func(at *T) string {
			// Arm 1: Runes(1,1,"xy") x Uint(10,11) -> 2 x 2 = 4 leaves
			rs := testRunesGen(1, 1, &xyR).draw(at)
			u := testUintGen(10, 11).draw(at)
			return fmt.Sprintf("1:%s:%d", rs, u)
		}),
		Custom(func(at *T) string {
			// Arm 2: Perm(3) -> 3! = 6 leaves
			ds := testPermDigitsGen(3).draw(at)
			return fmt.Sprintf("2:%v", ds)
		}),
	})
	// Total exact leaves = 4 + 4 + 6 = 14! Satisfies exact maxCases == 14 boundary!
	stMust := Check(spyMust, func(at *T) {
		key := armGen.Draw(at, "item")
		seenMust[key]++
	}, MustExhaust(14), WithMinChecks(10), WithEnv(nil))
	if spyMust.Failed() || !stMust.Exhausted || stMust.Checks != 14 || len(seenMust) != 14 {
		t.Fatalf("MustExhaust dependent tree: stats=%+v len=%d err=%s", stMust, len(seenMust), spyMust.joinedErrors())
	}

	// Exact lower-bound MustExhaust(1) + WithMinChecks(1) on a 1-state singleton domain,
	// verifying that ALL singleton Choice-IR primitives emit ZERO primitive events on at.tape!
	spySingMust := newSpyTB(t, "TestSingletonMustExhaust1")
	stSingMust := Check(spySingMust, func(at *T) {
		beforeLen := at.tapeLen()
		if at.chooseBool(0) || at.chooseBool(-0.25) || !at.chooseBool(1) || !at.chooseBool(1.25) {
			at.Fatal("singleton chooseBool mismatch")
		}
		if at.chooseInt(7, 7, 7, choicetree.DistBiased) != 7 ||
			at.chooseLen(3, 3, choicetree.LenSmall) != 3 ||
			at.chooseUint(9, 9, 9, choicetree.DistBiased) != 9 ||
			at.chooseFloat32(0, loSing32, loSing32, choicetree.DistBiased) != 2.5 ||
			at.chooseFloat64(0, loSing64, loSing64, choicetree.DistBiased) != -3.5 ||
			at.chooseChoice([]uint32{0, 5, 0}, nil, false) != 1 ||
			len(at.chooseBytes(0, 0, choicetree.LenSmall, &abB)) != 0 ||
			string(at.chooseBytes(2, 2, choicetree.LenSmall, &oneB)) != "kk" ||
			at.chooseRunes(0, 0, choicetree.LenSmall, &xyR) != "" ||
			at.chooseRunes(2, 2, choicetree.LenSmall, &oneR) != "qq" ||
			at.chooseRune(&oneR) != 'q' {
			at.Fatal("singleton primitive value mismatch")
		}
		if at.tapeLen() != beforeLen {
			at.Fatalf("singleton primitives emitted %d events on tape, want 0", at.tapeLen()-beforeLen)
		}
		if v := testIntGen(7, 7, 7).Draw(at, "sing"); v != 7 {
			at.Fatalf("got %d, want 7", v)
		}
	}, MustExhaust(1), WithMinChecks(1), WithEnv(nil))
	spySingMust.requirePass(t)
	if !stSingMust.Exhausted || stSingMust.Checks != 1 {
		t.Fatalf("MustExhaust(1)+WithMinChecks(1) singleton failed: %+v", stSingMust)
	}

	// 3. Four-mode Filter soundness and ChoiceTree interaction models (see TestFilterModesAndOutcomeInteractionMatrix
	//    below for the full {prior-state x filter-outcome x mode} Cartesian matrix):
	evenGen := testIntGen(0, 5, 0).Filter(func(v int64) bool { return v%2 == 0 })
	spyFiltAuto := newSpyTB(t, "TestFilterAuto")
	stFiltAuto := Check(spyFiltAuto, func(at *T) {
		v := evenGen.Draw(at, "even")
		if v%2 != 0 {
			at.Fatalf("odd value %d escaped Filter", v)
		}
	}, WithChecks(50), WithEnv(nil))
	if spyFiltAuto.Failed() || !stFiltAuto.Exhausted || stFiltAuto.Checks != 3 || stFiltAuto.Discards != 0 {
		t.Fatalf("AUTO Filter exhaustion: stats=%+v err=%s", stFiltAuto, spyFiltAuto.joinedErrors())
	}

	spyFiltMust := newSpyTB(t, "TestFilterMust")
	stFiltMust := Check(spyFiltMust, func(at *T) {
		v := evenGen.Draw(at, "even")
		if v%2 != 0 {
			at.Fatalf("odd value %d", v)
		}
	}, MustExhaust(6), WithEnv(nil))
	if spyFiltMust.Failed() || !stFiltMust.Exhausted || stFiltMust.Checks != 3 || stFiltMust.Discards != 3 {
		t.Fatalf("MustExhaust Filter strict-discard: stats=%+v err=%s", stFiltMust, spyFiltMust.joinedErrors())
	}

	spyLocalExh := newSpyTB(t, "TestFilterLocalSubtreeExh")
	stLocal := Check(spyLocalExh, func(at *T) {
		b := testBoolGen(0.5).Draw(at, "branch")
		if b {
			_ = testIntGen(0, 1, 0).Filter(func(int64) bool { return false }).Draw(at, "imp")
		}
	}, WithChecks(20), WithEnv(nil))
	if spyLocalExh.Failed() || !stLocal.Exhausted || stLocal.Checks != 1 || stLocal.Discards != 1 {
		t.Fatalf("AUTO local subtree exhaustion: stats=%+v err=%s", stLocal, spyLocalExh.joinedErrors())
	}

	spyCapUnmarked := newSpyTB(t, "TestFilterRetryCapLeavesParentUnmarked")
	seenCap := make(map[int64]bool)
	stCap := Check(spyCapUnmarked, func(at *T) {
		b := testBoolGen(0.5).Draw(at, "branch")
		if b {
			v := testIntGen(0, 99, 0).Filter(func(x int64) bool { return x >= 95 }).Draw(at, "high")
			seenCap[v] = true
		} else {
			seenCap[-1] = true
		}
	}, WithChecks(50), WithSeed(1), WithEnv(nil))
	spyCapUnmarked.requirePass(t)
	if !stCap.Exhausted || stCap.Checks != 6 || len(seenCap) != 6 || stCap.Discards < 1 {
		t.Fatalf("Filter retry-cap parent-unmarked invariant violated: stats=%+v seen=%v", stCap, seenCap)
	}

	// 4. WithSwarm() runner option:
	//    (a) Finite exhaustion fallback still exhausts all 6 arms without marking masked arms exhausted.
	//    (b) Multi-draw per-trial subset masking actively restricts per-trial arm diversity in BOTH Check and AssertShrinks!
	spySwarm := newSpyTB(t, "TestRunnerSwarm")
	seenSwarm := make(map[uint64]int)
	sample6 := testSampleIdxGen(6)
	stSwarm := Check(spySwarm, func(at *T) {
		idx := sample6.Draw(at, "idx")
		seenSwarm[idx]++
	}, WithSwarm(), WithChecks(50), WithSeed(19), WithEnv(nil))
	if spySwarm.Failed() || !stSwarm.Exhausted || stSwarm.Checks != 6 || len(seenSwarm) != 6 {
		t.Fatalf("Swarm finite exhaustion fallback failed: stats=%+v seen=%v err=%s",
			stSwarm, seenSwarm, spySwarm.joinedErrors())
	}

	sample8 := testSampleIdxGen(8)
	// Boundary trials over Choice([1..1] x 8) only ever draw {0, 7}.
	// Drawing 24 choices in one trial that hit <= 2 distinct arms AND include at least one interior arm in 1..6
	// has probability ~1e-13 under uniform non-Swarm sampling, whereas per-trial Swarm subset masking hits 1- or 2-arm
	// subsets containing interior arms routinely in both Check and AssertShrinks!
	multi24ArmsGen := Custom(func(at *T) [24]uint64 {
		var out [24]uint64
		for i := range out {
			out[i] = sample8.draw(at)
		}
		return out
	})
	isTwoArmSwarmSubset := func(xs [24]uint64) bool {
		var mask uint8
		for _, v := range xs {
			mask |= uint8(1) << v
		}
		// Diagonal boundary trials hit pop==1 ([k,...,k]); off-diagonal boundary trials hit pop==8;
		// non-Swarm random 24-draw trials hit pop==2 with probability ~1e-13; 2-arm Swarm masks hit pop==2 (~11%/trial).
		pop := 0
		for m := mask; m != 0; m &= m - 1 {
			pop++
		}
		return pop == 2
	}

	spySwarmMask := newSpyTB(t, "TestSwarmPerTrialSubsetMasking")
	sawSwarmSubsetInCheck := false
	Check(spySwarmMask, func(at *T) {
		xs := multi24ArmsGen.Draw(at, "arms")
		if isTwoArmSwarmSubset(xs) {
			sawSwarmSubsetInCheck = true
		}
	}, WithSwarm(), WithChecks(60), WithSeed(7), WithEnv(nil))
	spySwarmMask.requirePass(t)
	if !sawSwarmSubsetInCheck {
		t.Fatalf("Check WithSwarm() never produced a 2-arm subset across 60 trials")
	}

	// AssertShrinks also honors WithSwarm(): finds a non-minimal 2-arm subset (sum > 1)
	// and shrinks it under pop == 2 down to exact minimal sum == 1 (23 zeros and one 1)!
	spyASSwarm := newSpyTB(t, "TestAssertShrinksHonorsSwarm")
	AssertShrinks(spyASSwarm,
		multi24ArmsGen,
		isTwoArmSwarmSubset,
		func(xs [24]uint64) bool {
			var sum uint64
			for _, v := range xs {
				sum += v
			}
			return sum == 1
		},
		WithSwarm(), WithChecks(60), WithSeed(7), WithEnv(nil),
	)
	spyASSwarm.requirePass(t)

	// 5. Recursion depth 4..15 linear bias and depth-16 deterministic forcing inside SpanRecursive (with Swarm active!).
	var recTreeGen *Gen[int]
	recInst := new(byte)
	recTreeGen = Custom(func(at *T) int {
		at.pushSpan(ir.SpanRecursive, "Node", shrink.RecursiveMeta(0x11))
		// Arm 0 is terminal leaf (depth 1); Arm 1 recurses with huge weight 1000 so depth 16 MUST force Arm 0!
		arm := at.chooseChoice([]uint32{1, 1000}, recInst, true)
		at.pushSpan(ir.SpanBranch, itoaArm(arm), shrink.EventMeta{})
		var d int
		if arm == 0 {
			d = 1
		} else {
			d = 1 + recTreeGen.draw(at)
		}
		at.popSpan()
		at.popSpan()
		return d
	})
	spyRec := newSpyTB(t, "TestRecDepth16")
	maxDepthSeen := 0
	Check(spyRec, func(at *T) {
		d := recTreeGen.Draw(at, "tree")
		if d > maxDepthSeen {
			maxDepthSeen = d
		}
		if d == 16 {
			choices := 0
			for _, ev := range at.tape.Events {
				if ev.Kind == ir.EvChoice {
					choices++
				}
			}
			if choices != 15 {
				at.Fatalf("depth-16 forced recursion recorded %d Choice events, want exact 15 (zero Choice at depth 16)", choices)
			}
		}
		if d > 16 {
			at.Fatalf("recursion exceeded depth 16: got %d", d)
		}
	}, WithSwarm(), WithChecks(25), WithSeed(55), WithEnv(nil))
	if spyRec.Failed() || maxDepthSeen != 16 {
		t.Fatalf("recursion depth forcing: maxDepth=%d failed=%v err=%s", maxDepthSeen, spyRec.Failed(), spyRec.joinedErrors())
	}

	// 6. Target simulated annealing routed through ChoiceTree deduplication (ignoring NaN, canonicalizing -0.0).
	spyTgt := newSpyTB(t, "TestTargetAnneal")
	xGen := testIntGen(0, 1000, 0)
	yGen := testIntGen(0, 1000, 0)
	stTgt := Check(spyTgt, func(at *T) {
		x := xGen.Draw(at, "x")
		y := yGen.Draw(at, "y")
		// Exercise Filter retry disabling/re-enabling HintSource during Target search!
		_ = testIntGen(0, 9, 0).Filter(func(v int64) bool { return v != 4 }).Draw(at, "f")
		at.Target("nan_only", math.NaN())
		at.Target("zero_sign", math.Copysign(0, -1))
		dist := math.Abs(float64(x-750)) + math.Abs(float64(y-250))
		at.Target("closeness", -dist)
		if x == 9999 { // never discards valid domain, test discard target exclusion separately
			at.Discard("never")
		}
	}, WithChecks(250), WithSeed(12345), WithEnv(nil))
	if spyTgt.Failed() {
		t.Fatalf("Target run failed: %s", spyTgt.joinedErrors())
	}
	if _, hasNaN := stTgt.Targets["nan_only"]; hasNaN {
		t.Fatalf("NaN Target score leaked into Stats.Targets: %+v", stTgt.Targets)
	}
	if z, ok := stTgt.Targets["zero_sign"]; !ok || math.Signbit(z) {
		t.Fatalf("-0.0 Target score was not canonicalized to +0.0: got %v (ok=%v)", z, ok)
	}
	if peak := stTgt.Targets["closeness"]; peak < -60.0 {
		t.Fatalf("Target simulated annealing failed to climb toward (750, 250): peak=%v", peak)
	}

	// Nested Filter under active Target HintSource MUST preserve outer hintEnabled == false across inner retries!
	spyNestedHint := newSpyTB(t, "TestNestedFilterHintScoping")
	innerGen := Custom(func(at *T) int64 {
		return at.chooseInt(0, 30, 0, choicetree.DistBiased)
	}).Filter(func(v int64) bool {
		// Reject 0 and 1 so inner Filter often retries at least once.
		return v >= 2
	})
	sawHintedOuterRetry := false
	Check(spyNestedHint, func(at *T) {
		hadHintAtStart := at.hintEnabled
		checkGen := Custom(func(inner *T) int64 {
			attempt := 0
			var got int64
			inner.filterRetry("outer", func() bool {
				attempt++
				val := innerGen.draw(inner)
				if attempt >= 2 && hadHintAtStart {
					sawHintedOuterRetry = true
					if inner.hintEnabled {
						inner.Fatalf("inner Filter leaked hintEnabled=true into outer Filter retry #%d", attempt)
					}
				}
				if val%5 == 0 {
					got = val
					return true
				}
				return false
			})
			return got
		})
		v := checkGen.Draw(at, "nested")
		if hadHintAtStart && !at.hintEnabled {
			at.Fatalf("outer Filter did not restore hintEnabled=true after succeeding")
		}
		at.Target("climb", float64(v))
	}, WithChecks(60), WithSeed(77), WithEnv(nil))
	spyNestedHint.requirePass(t)
	if !sawHintedOuterRetry {
		t.Fatalf("nested Filter under Target never exercised outer retry >= 2 with active hint")
	}

	// Span-bearing Filter retries inside a composite span under active Target HintSource MUST NOT
	// steal downstream sibling SpanBranch hints, and mid-span recovered panics on attempt 0 MUST
	// rewind hintSpanDepth cleanly!
	spySpanHint := newSpyTB(t, "TestFilterSpanHintPreservesDownstreamSibling")
	sawSiblingHintAfterRetry := false
	pairCompositeGen := Custom(func(at *T) int64 {
		// Child 1: filtered SpanBranch sibling (delegated via .draw inside SpanDraw("pair"), zero outer SpanDraw!).
		retriedWithHint := false
		panickedMidSpan := false
		at.filterRetry("span-hint", func() bool {
			arm := at.chooseChoice([]uint32{1, 1}, nil, false)
			at.pushSpan(ir.SpanBranch, itoaArm(arm), shrink.EventMeta{})
			if !panickedMidSpan && at.hintCursor != nil && at.hintEnabled {
				panickedMidSpan = true
				// Draw a primitive choice so walk advances past wMark before mid-span panic unwinds!
				_ = at.chooseInt(0, 9, 0, choicetree.DistBiased)
				panicRecovered := false
				func() {
					defer func() {
						if recover() != nil {
							panicRecovered = true
						}
					}()
					panic("abort-mid-hint-span")
				}()
				_ = panicRecovered
				return false
			}
			if at.hintCursor != nil && !at.hintEnabled {
				retriedWithHint = true
			}
			v := at.chooseInt(0, 9, 0, choicetree.DistBiased)
			at.popSpan()
			return v >= 7
		})
		// Inside SpanDraw("pair"), hintSpanDepth MUST be back to 1 (strictly the enclosing SpanDraw("pair")),
		// and Child 2's SpanBranch hint MUST still be intact on hintCursor (not stolen by Child 1's retries!).
		if retriedWithHint && at.hintCursor != nil {
			if at.hintSpanDepth != 1 {
				at.Fatalf("leaked hintSpanDepth=%d inside SpanDraw(\"pair\"), want 1", at.hintSpanDepth)
			}
			// Peek Child 2's sibling SpanBranch without consuming it permanently? EnterSpan consumes it,
			// so verify Child 2 receives a valid HintInt directly inside its SpanBranch below!
		}
		sibArm := at.chooseChoice([]uint32{1, 1}, nil, false)
		at.pushSpan(ir.SpanBranch, itoaArm(sibArm), shrink.EventMeta{})
		if retriedWithHint && at.hintCursor != nil && at.hintEnabled {
			// At this exact point inside Child 2's SpanBranch, if Child 1's retry stole Child 2's SpanBranch,
			// Child 2's frame in hintCursor is inactive and HintInt returns ok == false!
			if _, ok := at.hintCursor.HintInt(0, 1000); ok {
				sawSiblingHintAfterRetry = true
			}
		}
		sib := at.chooseInt(0, 1000, 0, choicetree.DistBiased)
		at.popSpan()
		return sib
	})
	Check(spySpanHint, func(at *T) {
		sib := pairCompositeGen.Draw(at, "pair")
		if at.hintSpanDepth != 0 {
			at.Fatalf("post-Draw hintSpanDepth=%d, want 0", at.hintSpanDepth)
		}
		at.Target("sib_goal", float64(sib))
	}, WithChecks(40), WithSeed(99), WithEnv(nil))
	spySpanHint.requirePass(t)
	if !sawSiblingHintAfterRetry {
		t.Fatalf("Filter retries stole downstream sibling SpanBranch hint from hintCursor")
	}

	// Discarded trial scores MUST NOT enter Stats.Targets or elite archives!
	spyDiscTgt := newSpyTB(t, "TestTargetDiscardExcluded")
	stDiscTgt := Check(spyDiscTgt, func(at *T) {
		b := testBoolGen(0.5).Draw(at, "b")
		if b {
			at.Target("score", 9999.0)
			at.Discard("drop")
		}
		at.Target("score", 10.0)
	}, WithChecks(10), WithEnv(nil))
	if spyDiscTgt.Failed() || stDiscTgt.Targets["score"] != 10.0 {
		t.Fatalf("discarded trial polluted Stats.Targets: %+v err=%s", stDiscTgt.Targets, spyDiscTgt.joinedErrors())
	}

	// Non-discarded FAILING top-level search trial MUST record its non-NaN Target score in Stats.Targets!
	spyFailTgt := newSpyTB(t, "TestTargetRecordedOnFail")
	stFailTgt := Check(spyFailTgt, func(at *T) {
		x := testIntGen(0, 20, 0).Draw(at, "x")
		at.Target("peak_on_fail", float64(x)+100.0)
		if x >= 5 {
			at.Fatalf("fail at %d", x)
		}
	}, WithChecks(20), WithSeed(7), WithShrinkTrials(10), WithEnv(nil))
	if !spyFailTgt.Failed() || stFailTgt.Targets["peak_on_fail"] < 105.0 {
		t.Fatalf("failing search trial Target score missing from Stats.Targets: %+v", stFailTgt.Targets)
	}
}

func inlinedAssertHelper(at *T, cond bool, msg string) {
	at.Helper()
	if !cond {
		at.Fatalf("%s", msg)
	}
}

func TestVerdictIdentityInliningAndShrinkingModels(t *testing.T) {
	// 1. Two distinct call sites invoking the SAME inlined Helper() function:
	//    Shrinking MUST hold (innermost, firstNonHelperSite) constant so a later bug at
	//    call site 2 with smaller values (x >= 3) NEVER steals a failure latched at call site 1 (x >= 25)!
	spy := newSpyTB(t, "TestInlinedVerdict")
	var finalX int64
	Check(spy, func(at *T) {
		x := testIntGen(0, 100, 0).Draw(at, "x")
		finalX = x
		inlinedAssertHelper(at, x < 25, "site-one") // Call site 1: shrinks to 25
		inlinedAssertHelper(at, x < 3, "site-two")  // Call site 2: must NOT hijack shrink to 3!
	}, WithSeed(11), WithChecks(100), WithEnv(nil))
	if !spy.Failed() || finalX != 25 {
		t.Fatalf("inlined Helper() verdict identity failed: finalX=%d, want 25 (err=%s)", finalX, spy.joinedErrors())
	}
	if !strings.Contains(spy.joinedErrors(), "site-one") || !strings.Contains(spy.joinedErrors(), "draw x = 25") {
		t.Fatalf("rendered failure missing site-one or draw x = 25:\n%s", spy.joinedErrors())
	}

	// 2. Explicit t.Verdict(class) override precedence (last call wins) allows deliberately unifying two sites!
	spyOverride := newSpyTB(t, "TestVerdictOverride")
	var finalOv int64
	Check(spyOverride, func(at *T) {
		x := testIntGen(0, 100, 0).Draw(at, "x")
		finalOv = x
		if x >= 25 {
			at.Verdict("first")
			at.Verdict("unified")
			at.Fatalf("high %d", x)
		}
		if x >= 4 {
			at.Verdict("unified")
			at.Fatalf("low %d", x)
		}
	}, WithSeed(11), WithChecks(100), WithEnv(nil))
	if !spyOverride.Failed() || finalOv != 4 {
		t.Fatalf("explicit Verdict override did not unify sites to 4: got %d", finalOv)
	}

	// 3. Panic verdict identity (skipping runtime.* frames like runtime.panicIndex) + UnexpectedGoexit shrinking!
	spyPanic := newSpyTB(t, "TestPanicShrink")
	var finalIdx int64
	Check(spyPanic, func(at *T) {
		idx := testIntGen(0, 50, 0).Draw(at, "idx")
		finalIdx = idx
		var arr [5]int
		if idx >= 5 {
			_ = arr[idx] // triggers runtime.panicIndex!
		}
	}, WithSeed(3), WithChecks(50), WithEnv(nil))
	if !spyPanic.Failed() || finalIdx != 5 {
		t.Fatalf("runtime.panicIndex shrink got %d, want 5 (err=%s)", finalIdx, spyPanic.joinedErrors())
	}

	spyGoexit := newSpyTB(t, "TestUnexpectedGoexitShrink")
	var finalGe int64
	Check(spyGoexit, func(at *T) {
		v := testIntGen(0, 50, 0).Draw(at, "v")
		finalGe = v
		if v >= 8 {
			runtime.Goexit()
		}
	}, WithSeed(3), WithChecks(50), WithEnv(nil))
	if !spyGoexit.Failed() || finalGe != 8 || !strings.Contains(spyGoexit.joinedErrors(), "unexpected runtime.Goexit()") {
		t.Fatalf("UnexpectedGoexit shrink got %d, want 8 (err=%s)", finalGe, spyGoexit.joinedErrors())
	}

	// 4. Lazy Go value capture strictly on the single final verified failing replay + depth-0 SpanDraw filtering!
	formatCalls := 0
	countedGen := Custom(func(at *T) countFormatVal {
		// Nested Draw at depth > 0 MUST NOT appear in rendered draws!
		inner := testIntGen(0, 100, 0).Draw(at, "nested_hidden")
		return countFormatVal{v: inner, counter: &formatCalls}
	})
	spyLazy := newSpyTB(t, "TestLazyFormatCapture")
	Check(spyLazy, func(at *T) {
		at.Log("buffered log line")
		at.OnFailure(func() string { return "custom-on-failure" })
		at.OnFailure(func() string { panic("callback-panic-captured") })
		got := countedGen.Draw(at, "") // unlabeled depth-0 -> "draw #0 = ..."
		if got.v >= 15 {
			at.Fail()
		}
	}, WithChecks(50), WithSeed(9), WithShrinkTrials(40), WithEnv(nil))
	errTxt := spyLazy.joinedErrors()
	if !spyLazy.Failed() || formatCalls != 1 {
		t.Fatalf("GoStringer called %d times, want strictly 1 on final verified replay!\n%s", formatCalls, errTxt)
	}
	if !strings.Contains(errTxt, "draw #0 = formatted(15)") ||
		strings.Contains(errTxt, "nested_hidden") ||
		!strings.Contains(errTxt, "buffered log line") ||
		!strings.Contains(errTxt, "custom-on-failure") ||
		!strings.Contains(errTxt, "panic: callback-panic-captured") {
		t.Fatalf("unexpected final failure rendering:\n%s", errTxt)
	}

	// 5. Multiple non-fatal Error calls on distinct lines render secondary file:line sites,
	//    ASSAY_VERBOSE=1 logs shrink steps, and FlushRepro() is suppressed during shrinking and flaky-replay!
	var flushSink bytes.Buffer
	spyMultiErr := newSpyTB(t, "TestMultiErrorAndFlushSuppression")
	topLevelTrials := 0
	Check(spyMultiErr, func(at *T) {
		if at.mode == modeAuto {
			topLevelTrials++
		}
		x := testIntGen(0, 100, 0).Draw(at, "x")
		at.FlushRepro() // MUST emit strictly on top-level search trials, NEVER during shrink or flaky-replay!
		if x >= 12 {
			at.Error("primary-site-failure")
			at.Error("secondary-site-failure")
		}
	}, WithChecks(30), WithSeed(4), WithShrinkTrials(30), WithEagerOutput(&flushSink),
		mapEnv(map[string]string{"ASSAY_VERBOSE": "1"}))
	msgMulti := spyMultiErr.requireFail(t, spyFailProperty, ": secondary-site-failure")
	if !strings.Contains(msgMulti, "\n  failure: primary-site-failure\n") {
		t.Fatalf("primary failure line stuttered displaySite prefix:\n%s", msgMulti)
	}
	if !strings.Contains(spyMultiErr.joinedLogs(), "shrink accepted candidate") {
		t.Fatalf("ASSAY_VERBOSE=1 did not stream accepted shrink steps:\n%s", spyMultiErr.joinedLogs())
	}
	flushCount := strings.Count(flushSink.String(), "assay: flush repro:")
	if flushCount != topLevelTrials || topLevelTrials == 0 {
		t.Fatalf("FlushRepro fired %d times across %d top-level trials (leaked into shrink or flaky-replay!)",
			flushCount, topLevelTrials)
	}

	// 6. In-place mutation of drawn []byte by SUT MUST NOT corrupt recorded tape events
	//    across pre-shrink verifyFlakyReplay, shrinking, or ASSAY_REPLAY!
	abBytes := ir.ByteRangeAlphabet('a', 'd')
	runMutatingBytes := func(tb TB, opts ...Option) {
		tb.Helper()
		Check(tb, func(at *T) {
			bs := testBytesGen(1, 1, &abBytes).Draw(at, "bs")
			first := bs[0]
			bs[0] = 'a' // In-place SUT mutation overwriting bs[0] after observing it
			if first == 'd' {
				at.Error("saw-d-in-bytes")
			}
		}, opts...)
	}
	for _, shrinkBudget := range []int{0, 200} {
		spyMutB := newSpyTB(t, "TestMutatingBytes")
		runMutatingBytes(spyMutB, WithChecks(30), WithSeed(5), WithShrinkTrials(shrinkBudget), WithEnv(nil))
		msgMutB := spyMutB.requireFail(t, spyFailProperty, "saw-d-in-bytes", "ASSAY_REPLAY=")
		tokMutB, ok := extractReplayToken(msgMutB)
		if !ok {
			t.Fatalf("budget=%d missing replay token: %s", shrinkBudget, msgMutB)
		}
		spyMutBRep := newSpyTB(t, "TestMutatingBytes")
		runMutatingBytes(spyMutBRep, mapEnv(map[string]string{"ASSAY_REPLAY": tokMutB}))
		spyMutBRep.requireFail(t, spyFailProperty, "saw-d-in-bytes")
	}

	// 7. Two-site panic identity isolation through internal/ir frames (isAssayProdFrame skips internal/*).
	spyInternalPanic := newSpyTB(t, "TestInternalPkgPanicVerdict")
	var finalPanicX int64
	Check(spyInternalPanic, func(at *T) {
		x := testIntGen(0, 100, 0).Draw(at, "x")
		finalPanicX = x
		if x >= 20 {
			_ = ir.ByteRangeAlphabet('z', 'a') // Site 1: panics inside internal/ir; must shrink to 20
		}
		if x >= 5 {
			_ = ir.ByteRangeAlphabet('y', 'b') // Site 2: distinct user site; must NOT hijack shrink to 5!
		}
	}, WithChecks(20), WithSeed(11), WithEnv(nil))
	msgIntPanic := spyInternalPanic.requireFail(t, spyFailProperty, "runner_models_test.go:")
	if finalPanicX != 20 || strings.Contains(msgIntPanic, "alphabet.go:") {
		t.Fatalf("panic inside internal/ir collapsed call sites or leaked internal frame: finalX=%d msg=%s",
			finalPanicX, msgIntPanic)
	}

	// 8. Shrinking across orig.isPrefix != bestIsPrefix transitions (complete -> prefix and prefix -> complete)
	//    must emit valid, decodable, reproducible "assay1:..." tokens matching bestIsPrefix!
	runCompleteToPrefix := func(tb TB, envOpt Option) {
		tb.Helper()
		Check(tb, func(at *T) {
			x := testIntGen(0, 100, 0).Draw(at, "x")
			if x >= 10 {
				at.Errorf("bad-x=%d", x)
				if x == 10 {
					_ = Custom(func(inner *T) int64 {
						inner.Fatalf("minimal-mid-draw-abort")
						return 0
					}).Draw(at, "unclosed_tail")
				}
			}
		}, WithChecks(20), WithSeed(7), envOpt)
	}
	spyC2P := newSpyTB(t, "TestCompleteToPrefix")
	runCompleteToPrefix(spyC2P, WithEnv(nil))
	msgC2P := spyC2P.requireFail(t, spyFailProperty, "bad-x=10", "ASSAY_REPLAY=")
	tokC2PStr, ok := extractReplayToken(msgC2P)
	if !ok {
		t.Fatalf("missing replay token in %q", msgC2P)
	}
	tokC2P, err := ir.DecodeToken(tokC2PStr)
	if err != nil || !tokC2P.IsPrefix {
		t.Fatalf("complete->prefix shrunk token decode failed: isPrefix=%v err=%v tok=%q", tokC2P.IsPrefix, err, tokC2PStr)
	}
	spyC2PReplay := newSpyTB(t, "TestCompleteToPrefix")
	runCompleteToPrefix(spyC2PReplay, mapEnv(map[string]string{"ASSAY_REPLAY": tokC2PStr}))
	spyC2PReplay.requireFail(t, spyFailProperty, "bad-x=10")

	runPrefixToComplete := func(tb TB, envOpt Option) {
		tb.Helper()
		Check(tb, func(at *T) {
			x := testIntGen(0, 100, 0).Draw(at, "x")
			if x >= 10 {
				at.Errorf("bad-p2c=%d", x)
				if x > 10 {
					at.FailNow()
				}
			}
		}, WithChecks(20), WithSeed(7), envOpt)
	}
	spyP2C := newSpyTB(t, "TestPrefixToComplete")
	runPrefixToComplete(spyP2C, WithEnv(nil))
	msgP2C := spyP2C.requireFail(t, spyFailProperty, "bad-p2c=10", "ASSAY_REPLAY=")
	tokP2CStr, ok := extractReplayToken(msgP2C)
	if !ok {
		t.Fatalf("missing replay token in %q", msgP2C)
	}
	tokP2C, err := ir.DecodeToken(tokP2CStr)
	if err != nil || tokP2C.IsPrefix {
		t.Fatalf("prefix->complete shrunk token decode failed: isPrefix=%v err=%v tok=%q", tokP2C.IsPrefix, err, tokP2CStr)
	}
		spyP2CReplay := newSpyTB(t, "TestPrefixToComplete")
	runPrefixToComplete(spyP2CReplay, mapEnv(map[string]string{"ASSAY_REPLAY": tokP2CStr}))
	msgP2CRep := spyP2CReplay.requireFail(t, spyFailProperty, "bad-p2c=10")
	if strings.Contains(msgP2CRep, "failed on check #") || strings.Contains(msgP2CRep, "contract error:") {
		t.Fatalf("single-trial ASSAY_REPLAY failure rendered non-replay check/shrink or contract header:\n%s", msgP2CRep)
	}

	// 9. Perm Lehmer-digit shrinking reduces non-zero Lehmer digits toward [1, 0, 0] via PermMeta.
	spyPermShrink := newSpyTB(t, "TestPermLehmerShrink")
	var bestPerm []int64
	Check(spyPermShrink, func(at *T) {
		ds := testPermDigitsGen(4).Draw(at, "perm")
		if ds[0] >= 1 {
			bestPerm = ds
			at.Error("perm-non-identity")
		}
	}, WithChecks(24), WithSeed(3), WithEnv(nil))
	spyPermShrink.requireFail(t, spyFailProperty, "perm-non-identity")
	if len(bestPerm) != 3 || bestPerm[0] != 1 || bestPerm[1] != 0 || bestPerm[2] != 0 {
		t.Fatalf("Perm Lehmer digits shrunk to %v, want [1 0 0]", bestPerm)
	}

	// 10. Passing trial buffers Logf and Output().Write without leaking into outerTB;
	//     WithShrinkTrials(0) runs strictly 1 verification replay (2 total invocations) and renders Fail();
	//     non-inlined (*T).Helper() skips helper line on displaySite; and >=11-arm SpanBranch tags use base-10.
	spyPassBuf := newSpyTB(t, "TestPassingTrialBuffering")
	Check(spyPassBuf, func(at *T) {
		_ = testBoolGen(0.5).Draw(at, "b")
		at.Logf("buffered-trial-log-%d", 1)
		_, _ = at.Output().Write([]byte("buffered-trial-output\n"))
	}, WithChecks(2), WithEnv(nil))
	spyPassBuf.requirePass(t)
	if len(spyPassBuf.logs) != 0 || spyPassBuf.outBuf.Len() != 0 {
		t.Fatalf("passing trial leaked logs=%v or outBuf=%q into outerTB", spyPassBuf.logs, spyPassBuf.outBuf.String())
	}

	spyZeroShrinkFail := newSpyTB(t, "TestZeroShrinkSingleReplayAndFail")
	zeroShrinkCalls := 0
	var zeroShrinkSink bytes.Buffer
	Check(spyZeroShrinkFail, func(at *T) {
		zeroShrinkCalls++
		_ = testBoolGen(0.5).Draw(at, "b")
		at.Classify("zero_shrink_lbl", true)
		at.FlushRepro()
		at.Fail()
	}, WithChecks(5), WithShrinkTrials(0), WithEagerOutput(&zeroShrinkSink), WithEnv(nil))
	spyZeroShrinkFail.requireFail(t, spyFailProperty, "trial failed via Fail()")
	if zeroShrinkCalls != 2 {
		t.Fatalf("WithShrinkTrials(0) failing property ran %d times, want exact 2 (1 search + 1 verification replay)", zeroShrinkCalls)
	}
	if flushes := strings.Count(zeroShrinkSink.String(), "assay: flush repro:"); flushes != 1 {
		t.Fatalf("FlushRepro fired %d times during WithShrinkTrials(0) failure, want exact 1", flushes)
	}

	spyHelperSkip := newSpyTB(t, "TestTHelperSkipsFrame")
	var callerLine int
	Check(spyHelperSkip, func(at *T) {
		_ = testBoolGen(0.5).Draw(at, "b")
		_, _, callerLine, _ = runtime.Caller(0)
		nonInlinedTrialHelperError(at, "helper-forwarded-err")
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	wantCallerSite := fmt.Sprintf("runner_models_test.go:%d", callerLine+1)
	spyHelperSkip.requireFail(t, spyFailProperty, "at "+wantCallerSite, "helper-forwarded-err")

	elevenWeights := []uint32{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 50}
	runElevenArm := func(tb TB, opts ...Option) {
		tb.Helper()
		Check(tb, func(at *T) {
			arm := Custom(func(inner *T) uint64 {
				a := inner.chooseChoice(elevenWeights, nil, false)
				inner.pushSpan(ir.SpanBranch, itoaArm(a), shrink.EventMeta{})
				inner.popSpan()
				return a
			}).Draw(at, "arm")
			if arm == 10 {
				at.Error("hit-arm-10")
			}
		}, opts...)
	}
	spyEleven := newSpyTB(t, "TestElevenArmTag10")
	runElevenArm(spyEleven, WithChecks(30), WithSeed(9), WithShrinkTrials(0), WithEnv(nil))
	msgEleven := spyEleven.requireFail(t, spyFailProperty, "hit-arm-10")
	tokEleven, ok := extractReplayToken(msgEleven)
	if !ok {
		t.Fatalf("missing replay token for 11-arm failure: %s", msgEleven)
	}
	decEleven, err := ir.DecodeToken(tokEleven)
	if err != nil || len(decEleven.Events) < 3 || decEleven.Events[2].Tag != "10" {
		t.Fatalf("11-arm SpanBranch tag was not base-10 \"10\": events=%+v err=%v", decEleven.Events, err)
	}
	spyElevenRep := newSpyTB(t, "TestElevenArmTag10")
	runElevenArm(spyElevenRep, mapEnv(map[string]string{"ASSAY_REPLAY": tokEleven}))
	spyElevenRep.requireFail(t, spyFailProperty, "hit-arm-10")
}

//go:noinline
func nonInlinedTrialHelperError(at *T, msg string) {
	at.Helper()
	at.Error(msg)
}

// TestFilterModesAndOutcomeInteractionMatrix verifies the closed Cartesian product of
// {prior trial state: clean vs non-fatal Error} x
// {Filter behavior: retry-then-match, nested-Filter retry/exhaust, recovered mid-span panic on retry,
//  new Error/Fatal/panic on retry, finite local-subtree exhaustion, maxFilterRetries cap} x
// {AUTO + Shrink + verifyFlakyReplay, MustExhaust, ASSAY_REPLAY complete & prefix continuation, MakeFuzz},
// including per-attempt Driver/draw telemetry rewinding on every rejected attempt.
func TestFilterModesAndOutcomeInteractionMatrix(t *testing.T) {
	type filterScenario struct {
		name           string
		expectComplete bool
		buildFilterGen func(drvSite string) *Gen[int64]
	}
	scenarios := []filterScenario{
		{
			name:           "retry_then_match_with_telemetry_and_recovered_span_panic",
			expectComplete: true,
			buildFilterGen: func(drvSite string) *Gen[int64] {
				return Custom(func(at *T) int64 {
					panickedOnce := false
					var out int64
					at.filterRetry("matrix-retry-match", func() bool {
						p := at.noteDriverPhase(drvSite, 3)
						at.noteDriverStepExecuted(p, "attempt_op")
						at.noteDriverOpIneligible("attempt_inelig")
						at.noteDriverEarlyStop()
						if !panickedOnce && (at.mode == modeAuto || (at.mode == modeStrictReplay && at.strict.inContinuation())) {
							panickedOnce = true
							func() {
								defer func() { _ = recover() }()
								at.pushSpan(ir.SpanRecursive, "MatrixRec", shrink.RecursiveMeta(1))
								_ = at.chooseBool(0.5)
								panic("recovered-mid-span-retry")
							}()
							return false
						}
						v := at.chooseInt(0, 9, 0, choicetree.DistBiased)
						if v%2 == 0 {
							out = v
							return true
						}
						return false
					})
					return out
				})
			},
		},
		{
			name:           "finite_local_subtree_exhaustion",
			expectComplete: false,
			buildFilterGen: func(drvSite string) *Gen[int64] {
				return Custom(func(at *T) int64 {
					p := at.noteDriverPhase(drvSite, 2)
					at.noteDriverStepExecuted(p, "dead_op")
					_ = at.chooseBool(0.5)
					return -1
				}).Filter(func(int64) bool { return false })
			},
		},
		{
			name:           "nested_filter_inner_local_exhaustion_after_outer_retry",
			expectComplete: false,
			buildFilterGen: func(drvSite string) *Gen[int64] {
				return Custom(func(at *T) int64 {
					var out int64
					at.filterRetry("outer-nested", func() bool {
						p := at.noteDriverPhase(drvSite, 2)
						at.noteDriverStepExecuted(p, "outer_op")
						tag := at.chooseInt(0, 5, 0, choicetree.DistBiased)
						if tag == 0 {
							return false
						}
						// Inner Filter exhausts its 2-state local subtree!
						_ = testBoolGen(0.5).Filter(func(bool) bool { return false }).draw(at)
						out = tag
						return true
					})
					return out
				})
			},
		},
		{
			name:           "retry_cap_64_exhaustion",
			expectComplete: false,
			buildFilterGen: func(drvSite string) *Gen[int64] {
				return Custom(func(at *T) int64 {
					p := at.noteDriverPhase(drvSite, 2)
					at.noteDriverStepExecuted(p, "cap_op")
					return at.chooseInt(0, 1_000_000, 0, choicetree.DistBiased)
				}).Filter(func(int64) bool { return false })
			},
		},
		{
			name:           "new_error_on_second_retry_attempt",
			expectComplete: false,
			buildFilterGen: func(drvSite string) *Gen[int64] {
				return Custom(func(at *T) int64 {
					var out int64
					at.filterRetry("err-on-retry", func() bool {
						p := at.noteDriverPhase(drvSite, 2)
						at.noteDriverStepExecuted(p, "err_retry_op")
						v := at.chooseInt(0, 20, 0, choicetree.DistBiased)
						if v == 0 {
							return false
						}
						at.Error("inner-retry-error")
						out = v
						return false
					})
					return out
				})
			},
		},
	}

	// Capture a 0-event prefix token reusable across post-EOF continuation cells.
	var zeroBuf bytes.Buffer
	var zeroTok string
	for _, sc := range scenarios {
		for _, priorError := range []bool{false, true} {
			cellName := fmt.Sprintf("%s/priorError=%v", sc.name, priorError)
			t.Run(cellName, func(t *testing.T) {
				fg := sc.buildFilterGen("matrix_drv:" + sc.name)

				runProp := func(tb TB, opts ...Option) Stats {
					tb.Helper()
					return Check(tb, func(at *T) {
						x := testIntGen(0, 9, 0).Draw(at, "x")
						if priorError && x >= 6 {
							at.Errorf("prior-bug-x=%d", x)
						}
						if x < 6 {
							return
						}
						v := fg.Draw(at, "f")
						if at.recSpanDepth != 0 || len(at.spanKindStack) != 0 {
							at.Fatalf("leaked recSpanDepth=%d or spanKindStack=%v", at.recSpanDepth, at.spanKindStack)
						}
						if v%2 != 0 {
							at.Fatalf("unexpected odd Filter value %d", v)
						}
					}, opts...)
				}

				spyAuto := newSpyTB(t, "MatrixAuto_"+sc.name)
				stAuto := runProp(spyAuto, WithChecks(6), WithSeed(19), WithEnv(nil))
				expectFail := priorError || sc.name == "new_error_on_second_retry_attempt"
				if expectFail {
					wantSub := "prior-bug-x=6"
					if !priorError {
						wantSub = "inner-retry-error"
					}
					msg := spyAuto.requireFail(t, spyFailProperty, wantSub, "draw x = 6", "ASSAY_REPLAY=")
					tokStr, ok := extractReplayToken(msg)
					if !ok {
						t.Fatalf("missing replay token: %s", msg)
					}
					dec, err := ir.DecodeToken(tokStr)
					if err != nil || dec.IsPrefix == sc.expectComplete {
						t.Fatalf("token IsPrefix=%v (expectComplete=%v) err=%v", dec.IsPrefix, sc.expectComplete, err)
					}
					// Rejected Filter attempts MUST rewind their Driver telemetry!
					if !sc.expectComplete && len(stAuto.Driver.Executed) != 0 {
						t.Fatalf("rejected Filter attempt leaked Driver telemetry into Stats: %+v", stAuto.Driver)
					}
					spyRep := newSpyTB(t, "MatrixAuto_"+sc.name)
					_ = runProp(spyRep, mapEnv(map[string]string{"ASSAY_REPLAY": tokStr}))
					spyRep.requireFail(t, spyFailProperty, wantSub)
				} else {
					spyAuto.requirePass(t)
					if sc.expectComplete && stAuto.Driver.Executed["attempt_op"] != stAuto.Checks {
						// Only trials with x >= 6 ran fg.Draw; rejected retry #1 must NEVER double-count attempt_op!
						if stAuto.Driver.Executed["attempt_op"] > stAuto.Checks {
							t.Fatalf("Filter retries over-counted Driver telemetry: %+v (checks=%d)", stAuto.Driver, stAuto.Checks)
						}
					}
				}

				// Post-EOF prefix continuation mode on the exact same cell:
				zeroBuf.Reset()
				zeroTok = ""
				spyFlush := newSpyTB(t, "MatrixCont_"+sc.name)
				Check(spyFlush, func(at *T) {
					if zeroTok == "" {
						at.FlushRepro()
						zeroTok, _ = extractReplayToken(zeroBuf.String())
					}
					_ = testBoolGen(0.5).Draw(at, "b")
				}, WithChecks(1), WithEagerOutput(&zeroBuf), WithEnv(nil))
				spyFlush.requirePass(t)

				runCont := func(tb TB, tok string) Stats {
					tb.Helper()
					return Check(tb, func(at *T) {
						if priorError {
							at.Error("cont-prior-bug")
						}
						_ = fg.Draw(at, "f_cont")
					}, WithSeed(13), mapEnv(map[string]string{"ASSAY_REPLAY": tok}))
				}
				spyCont := newSpyTB(t, "MatrixCont_"+sc.name)
				stCont := runCont(spyCont, zeroTok)
				if expectFail {
					msgC := spyCont.requireFail(t, spyFailProperty)
					reTok, ok := extractReplayToken(msgC)
					if !ok {
						t.Fatalf("missing re-encoded token in %s", msgC)
					}
					if !sc.expectComplete && len(stCont.Driver.Executed) != 0 {
						t.Fatalf("continuation rejected Filter leaked Driver telemetry: %+v", stCont.Driver)
					}
					spyCont2 := newSpyTB(t, "MatrixCont_"+sc.name)
					_ = runCont(spyCont2, reTok)
					spyCont2.requireFail(t, spyFailProperty)
				} else {
					spyCont.requirePass(t)
				}

				// MakeFuzz mode on the exact same cell:
				fuzzSpy := newSpyTB(t, "MatrixFuzz_"+sc.name)
				runMakeFuzzTarget(fuzzSpy, func(at *T) {
					if priorError {
						at.Error("fuzz-prior-bug")
					}
					_ = fg.Draw(at, "f_fuzz")
				}, []byte{0x04, 0x02, 0x01, 0x00})
				if expectFail {
					fuzzSpy.requireFail(t, spyFailMakeFuzz)
				} else {
					fuzzSpy.requirePass(t)
				}
			})
		}
	}
}

type countFormatVal struct {
	v       int64
	counter *int
}

func (c countFormatVal) GoString() string {
	*c.counter++
	return fmt.Sprintf("formatted(%d)", c.v)
}

func TestConfigPrecedenceSeedingEagerAndAssertShrinksModels(t *testing.T) {
	// 1. Two-class precedence:
	//    - WithSeed(999) (Class 1) overrides ASSAY_SEED=111
	//    - ASSAY_CHECKS=12 overrides WithChecks(50)
	//    - ASSAY_SHRINK_TRIALS=0 disables WithShrinkTrials(100)
	//    - ASSAY_EAGER_REPRO=0 disables WithEagerRepro()
	//    - ASSAY_VERBOSE=1 streams verbose logs
	var eagerBuf bytes.Buffer
	spyPrec := newSpyTB(t, "TestPrec")
	stPrec := Check(spyPrec, func(at *T) {
		_ = testIntGen(0, 1000, 0).Draw(at, "x")
		at.Event("hit")
	},
		WithChecks(20),
		WithChecks(50),
		WithSeed(555),
		WithSeed(999),
		WithShrinkTrials(100),
		WithMinChecks(5),
		WithMinChecks(10),
		WithEagerRepro(),
		WithEagerOutput(&eagerBuf),
		RequireReached("hit"),
		RequireCoverage("hit", 100),
		mapEnv(map[string]string{
			"ASSAY_CHECKS":        "12",
			"ASSAY_SEED":          "111",
			"ASSAY_SHRINK_TRIALS": "0",
			"ASSAY_EAGER_REPRO":   "0",
			"ASSAY_VERBOSE":       "1",
		}),
	)
	if spyPrec.Failed() || stPrec.Checks != 12 || stPrec.Seed != 999 || eagerBuf.Len() != 0 ||
		!strings.Contains(spyPrec.joinedLogs(), "assay: completed checks=12") ||
		!strings.Contains(spyPrec.joinedLogs(), "assay: labels:\n  hit: 12/12") {
		t.Fatalf("precedence check failed: stats=%+v eager=%q logs=%q err=%s",
			stPrec, eagerBuf.String(), spyPrec.joinedLogs(), spyPrec.joinedErrors())
	}

	// Verbose summary with 0 labels logs completed summary without "assay: labels:" section.
	spyVerbNoLbl := newSpyTB(t, "TestVerboseNoLabels")
	Check(spyVerbNoLbl, func(at *T) {
		_ = testIntGen(0, 5, 0).Draw(at, "x")
	}, WithChecks(2), mapEnv(map[string]string{"ASSAY_VERBOSE": "1"}))
	spyVerbNoLbl.requirePass(t)
	if !strings.Contains(spyVerbNoLbl.joinedLogs(), "assay: completed checks=2") ||
		strings.Contains(spyVerbNoLbl.joinedLogs(), "assay: labels:") {
		t.Fatalf("0-label ASSAY_VERBOSE summary unexpected: %q", spyVerbNoLbl.joinedLogs())
	}

	// Numeric ASSAY_SEED (including MaxUint64 & digit '9'), MaxInt ASSAY_SHRINK_TRIALS, ASSAY_VERBOSE=0,
	// default os.LookupEnv, and last-wins precedence on repeated scalar options.
	spyNumSeed := newSpyTB(t, "TestNumericEnvSeed")
	stNumSeed := Check(spyNumSeed, func(at *T) {
		_ = testIntGen(0, 10, 0).Draw(at, "x")
	}, mapEnv(map[string]string{
		"ASSAY_SEED":          "18446744073709551615",
		"ASSAY_CHECKS":        "9",
		"ASSAY_SHRINK_TRIALS": strconv.Itoa(math.MaxInt),
		"ASSAY_VERBOSE":       "0",
	}))
	spyNumSeed.requirePass(t)
	if stNumSeed.Seed != math.MaxUint64 || stNumSeed.Checks != 9 || spyNumSeed.joinedLogs() != "" {
		t.Fatalf("MaxUint64 ASSAY_SEED / ASSAY_CHECKS=9 / ASSAY_VERBOSE=0 failed: stats=%+v logs=%q", stNumSeed, spyNumSeed.joinedLogs())
	}

	var eagerFirst, eagerSecond bytes.Buffer
	spyLastWins := newSpyTB(t, "TestRepeatedOptionsLastWins")
	stLW := Check(spyLastWins, func(at *T) {
		_ = testIntGen(0, 5, 0).Draw(at, "x")
	},
		MustExhaust(2),
		MustExhaust(6),
		WithEagerRepro(),
		WithEagerOutput(&eagerFirst),
		WithEagerOutput(&eagerSecond),
		WithEnv(func(string) (string, bool) { return "bad", true }),
		WithEnv(nil),
	)
	spyLastWins.requirePass(t)
	if !stLW.Exhausted || stLW.Checks != 6 || eagerFirst.Len() != 0 || eagerSecond.Len() == 0 {
		t.Fatalf("last-wins MustExhaust/WithEagerOutput/WithEnv failed: stats=%+v buf1=%d buf2=%d",
			stLW, eagerFirst.Len(), eagerSecond.Len())
	}

	spyShrinkLW := newSpyTB(t, "TestWithShrinkTrialsLastWins")
	stSLW := Check(spyShrinkLW, func(at *T) {
		x := testIntGen(0, 100, 0).Draw(at, "x")
		if x >= 10 {
			at.Fatal("fail")
		}
	}, WithSeed(7), WithShrinkTrials(50), WithShrinkTrials(0), WithEnv(nil))
	spyShrinkLW.requireFail(t, spyFailProperty)
	if stSLW.ShrinkTrials != 0 {
		t.Fatalf("WithShrinkTrials last-wins(0) ran %d shrink trials", stSLW.ShrinkTrials)
	}

	// Positive shrink budget caps, per-trial Classify deduplication, WithSeed(0),
	// WithSeed overriding ASSAY_SEED=random, MustExhaust ignoring ASSAY_CHECKS,
	// RequireReached(hit==1), and RequireCoverage(exact 50.0% boundary).
	spyCap2 := newSpyTB(t, "TestShrinkBudgetCap2")
	stCap2 := Check(spyCap2, func(at *T) {
		at.Classify("dup", true)
		at.Classify("dup", true)
		at.Event("dup")
		x := testIntGen(0, 1_000_000, 0).Draw(at, "x")
		if x >= 10 {
			at.Fatal("fail")
		}
	}, WithSeed(7), WithShrinkTrials(2), WithEnv(nil))
	spyCap2.requireFail(t, spyFailProperty)
	if stCap2.ShrinkTrials != 2 || stCap2.Labels["dup"] != stCap2.Checks {
		t.Fatalf("WithShrinkTrials(2) / Classify dedup failed: stats=%+v", stCap2)
	}

	spyEnvShrink3 := newSpyTB(t, "TestEnvShrinkBudgetCap3")
	stEnv3 := Check(spyEnvShrink3, func(at *T) {
		x := testIntGen(0, 1_000_000, 0).Draw(at, "x")
		if x >= 10 {
			at.Fatal("fail")
		}
	}, WithSeed(7), WithShrinkTrials(50), mapEnv(map[string]string{"ASSAY_SHRINK_TRIALS": "3"}))
	spyEnvShrink3.requireFail(t, spyFailProperty)
	if stEnv3.ShrinkTrials != 3 {
		t.Fatalf("ASSAY_SHRINK_TRIALS=3 ran %d shrink trials", stEnv3.ShrinkTrials)
	}

	spySeed0 := newSpyTB(t, "TestWithSeedZero")
	stSeed0 := Check(spySeed0, func(at *T) {
		_ = testIntGen(0, 10, 0).Draw(at, "x")
	}, WithChecks(2), WithSeed(0), WithEnv(nil))
	spySeed0.requirePass(t)
	if stSeed0.Seed != 0 {
		t.Fatalf("WithSeed(0) resolved to seed %d, want 0", stSeed0.Seed)
	}

	spySeedOverridesRandom := newSpyTB(t, "TestWithSeedOverridesEnvRandom")
	stSOR := Check(spySeedOverridesRandom, func(at *T) {
		_ = testIntGen(0, 10, 0).Draw(at, "x")
		at.Fatal("check-repro")
	}, WithSeed(42), WithShrinkTrials(0), mapEnv(map[string]string{"ASSAY_SEED": "random"}))
	outSOR := spySeedOverridesRandom.requireFail(t, spyFailProperty)
	if stSOR.Seed != 42 || strings.Contains(outSOR, "ASSAY_SEED=42") {
		t.Fatalf("WithSeed(42) did not override ASSAY_SEED=random cleanly: seed=%d out=\n%s", stSOR.Seed, outSOR)
	}

	spyMustIgnoresEnvChecks := newSpyTB(t, "TestMustExhaustIgnoresEnvChecks")
	stMIE := Check(spyMustIgnoresEnvChecks, func(at *T) {
		_ = testIntGen(0, 5, 0).Draw(at, "x")
	}, MustExhaust(6), mapEnv(map[string]string{"ASSAY_CHECKS": "2"}))
	spyMustIgnoresEnvChecks.requirePass(t)
	if !stMIE.Exhausted || stMIE.Checks != 6 {
		t.Fatalf("MustExhaust(6) weakened by ASSAY_CHECKS=2: stats=%+v", stMIE)
	}

	spyCovExact := newSpyTB(t, "TestCoverageGatesExactBoundaries")
	covTrial := 0
	stCov := Check(spyCovExact, func(at *T) {
		_ = testIntGen(0, 1000, 0).Draw(at, "x")
		covTrial++
		at.Classify("once", covTrial == 1)
		at.Classify("half", covTrial <= 5)
	}, WithChecks(10), RequireReached("once"), RequireCoverage("half", 50.0), WithEnv(nil))
	spyCovExact.requirePass(t)
	if stCov.Labels["once"] != 1 || stCov.Labels["half"] != 5 {
		t.Fatalf("exact boundary coverage labels=%+v", stCov.Labels)
	}

	t.Setenv("ASSAY_CHECKS", "3")
	spyDefaultEnv := newSpyTB(t, "TestDefaultOsLookupEnv")
	stDefEnv := Check(spyDefaultEnv, func(at *T) {
		_ = testIntGen(0, 10, 0).Draw(at, "x")
	})
	if spyDefaultEnv.Failed() || stDefEnv.Checks != 3 {
		t.Fatalf("default os.LookupEnv failed: stats=%+v err=%s", stDefEnv, spyDefaultEnv.joinedErrors())
	}

	// 2. ASSAY_SEED=random + ASSAY_EAGER_REPRO=1 + FlushRepro (both pre-draw 0-event and mid-trial)
	//    and full prefix ASSAY_REPLAY continuation with Filter local retries.
	eagerBuf.Reset()
	spyRand := newSpyTB(t, "TestRand/Sub.1")
	var flushedPreTok, flushedMidTok, eagerHeaderBeforeFlush string
	stRand := Check(spyRand, func(at *T) {
		if flushedPreTok == "" {
			eagerHeaderBeforeFlush = eagerBuf.String()
			at.FlushRepro()
			flushedPreTok, _ = extractReplayToken(eagerBuf.String())
			eagerBuf.Reset()
		}
		x := testIntGen(10, 50, 10).Draw(at, "x")
		if flushedMidTok == "" {
			at.FlushRepro()
			flushedMidTok, _ = extractReplayToken(eagerBuf.String())
		}
		if x >= 10 {
			at.Fatalf("stop on %d", x)
		}
	}, WithEagerOutput(&eagerBuf), WithShrinkTrials(0), mapEnv(map[string]string{
		"ASSAY_SEED":        "random",
		"ASSAY_EAGER_REPRO": "1",
		"ASSAY_VERBOSE":     "1",
	}))
	if !spyRand.Failed() || stRand.ShrinkTrials != 0 || flushedPreTok == "" || flushedMidTok == "" ||
		!strings.Contains(eagerHeaderBeforeFlush, "assay: trial #1 ASSAY_SEED=") ||
		!strings.Contains(eagerBuf.String(), "\ndraw x = ") {
		t.Fatalf("random/eager/FlushRepro failed: header=%q pre=%q mid=%q buf=%q err=%s",
			eagerHeaderBeforeFlush, flushedPreTok, flushedMidTok, eagerBuf.String(), spyRand.joinedErrors())
	}
	if !strings.Contains(spyRand.joinedErrors(), fmt.Sprintf("ASSAY_SEED=%d ASSAY_REPLAY=", stRand.Seed)) ||
		!strings.Contains(spyRand.joinedErrors(), "-run '^TestRand$/^Sub\\.1$'") {
		t.Fatalf("random failure missing ASSAY_SEED or anchored -run flag:\n%s", spyRand.joinedErrors())
	}

	loF32, hiF32, _ := ir.Float32RangeBounds(-10, 10, 0)
	loF64, hiF64, _ := ir.Float64RangeBounds(-10, 10, 0)
	abAlpha := ir.ByteRangeAlphabet('a', 'd')
	rnAlpha := ir.CustomRuneAlphabet("abcd")

	spyContPass := newSpyTB(t, "TestRand/Sub.1")
	contFilterAttempts := 0
	arm0AtDepth3 := 0
	arm0AtDepth4 := 0
	arm0AtDepth15 := 0
	stContPass := Check(spyContPass, func(at *T) {
		_ = testBoolGen(0.5).Draw(at, "b")
		_ = testIntGen(-20, 20, 0).Draw(at, "i")
		_ = testUniformIntGen(-20, 20).Draw(at, "iu")
		_ = testUintGen(0, 20).Draw(at, "u")
		_ = testUniformUintGen(0, 20).Draw(at, "uu")
		_ = testFloat32Gen(0, loF32, hiF32, choicetree.DistBiased).Draw(at, "f32")
		_ = testFloat32Gen(0, loF32, hiF32, choicetree.DistUniform).Draw(at, "f32u")
		_ = testFloat64Gen(0, loF64, hiF64, choicetree.DistBiased).Draw(at, "f64")
		_ = testFloat64Gen(0, loF64, hiF64, choicetree.DistUniform).Draw(at, "f64u")
		for range 3 {
			at.pushSpan(ir.SpanRecursive, "D3", shrink.EventMeta{})
		}
		for range 200 {
			if at.chooseChoice([]uint32{1, 10000}, nil, true) == 0 {
				arm0AtDepth3++
			}
		}
		at.pushSpan(ir.SpanRecursive, "D4", shrink.EventMeta{})
		for range 200 {
			if at.chooseChoice([]uint32{1, 10000}, nil, true) == 0 {
				arm0AtDepth4++
			}
		}
		_ = testBranchGen([]uint32{0, 2, 3}, []*Gen[int64]{
			testIntGen(0, 0, 0), testIntGen(3, 4, 3), testIntGen(5, 6, 5),
		}).Draw(at, "br")
		for range 4 {
			at.popSpan()
		}
		// Verify sampleWeightedContinuation applies linear termination bias starting at recDepth == 4 up to 15:
		// weights [1, 1000] pick arm 0 with probability <0.1% at depth 0..3, ~7.7% at depth 4, and >92% at depth 15!
		for range 15 {
			at.pushSpan(ir.SpanRecursive, "Deep", shrink.EventMeta{})
		}
		for range 20 {
			if at.chooseChoice([]uint32{1, 1000}, nil, true) == 0 {
				arm0AtDepth15++
			}
		}
		for range 15 {
			at.popSpan()
		}
		_ = testBytesGen(1, 3, &abAlpha).Draw(at, "bs")
		_ = testRunesGen(1, 3, &rnAlpha).Draw(at, "rs")
		_ = testRuneGen(&rnAlpha).Draw(at, "rn")
		_ = testSliceIntGen(1, 3, testIntGen(0, 5, 0)).Draw(at, "sl")
		contDrvSite := "cont_drv:1"
		_ = Custom(func(inner *T) int64 {
			contFilterAttempts++
			p := inner.noteDriverPhase(contDrvSite, 3)
			inner.noteDriverStepExecuted(p, "cont_step")
			if contFilterAttempts == 1 {
				// Deterministically force attempt 1 to open SpanRecursive, panic, recover, and reject
				// so inPrefixContinuation MUST rewind spanKindStack, recSpanDepth, and driverTelemetry!
				func() {
					defer func() { _ = recover() }()
					inner.pushSpan(ir.SpanRecursive, "ContRec", shrink.RecursiveMeta(2))
					_ = inner.chooseInt(0, 5, 0, choicetree.DistBiased)
					panic("cont-mid-recursive-abort")
				}()
				return -1
			}
			return inner.chooseInt(0, 5, 0, choicetree.DistBiased)
		}).Filter(func(v int64) bool { return v >= 0 }).Draw(at, "drv_cont")
		if at.recSpanDepth != 0 || len(at.spanKindStack) != 0 {
			at.Fatalf("continuation Filter leaked recSpanDepth=%d or spanKindStack=%v", at.recSpanDepth, at.spanKindStack)
		}
		_ = testIntGen(0, 5, 0).Filter(func(v int64) bool { return v%2 == 0 }).Draw(at, "ev")
		at.Event("cont_ok")
	}, WithSeed(stRand.Seed), MustExhaust(10), WithMinChecks(50),
		RequireReached("never_hit_in_replay"), RequireCoverage("never_hit_in_replay", 100),
		WithEagerRepro(), WithEagerOutput(&eagerBuf), mapEnv(map[string]string{
			"ASSAY_REPLAY":  flushedPreTok,
			"ASSAY_VERBOSE": "1",
		}))
	spyContPass.requirePass(t)
	if stContPass.Checks != 1 || stContPass.Labels["cont_ok"] != 1 ||
		contFilterAttempts != 2 || stContPass.Driver.Executed["cont_step"] != 1 ||
		arm0AtDepth3 > 3 || arm0AtDepth4 < 5 || arm0AtDepth15 < 12 {
		t.Fatalf("0-event prefix continuation failed: attempts=%d d3=%d/200 d4=%d/200 d15=%d/20 stats=%+v err=%s",
			contFilterAttempts, arm0AtDepth3, arm0AtDepth4, arm0AtDepth15, stContPass, spyContPass.joinedErrors())
	}

	spyContDisc := newSpyTB(t, "TestRand/Sub.1")
	stContDisc := Check(spyContDisc, func(at *T) {
		_ = testIntGen(10, 50, 10).Draw(at, "x")
		at.Event("discarded_replay_label")
		at.Classify("discarded_replay_class", true)
		p := at.noteDriverPhase("cont_disc_drv:1", 3)
		at.noteDriverStepExecuted(p, "discarded_replay_op")
		at.noteDriverOpIneligible("discarded_replay_inelig")
		at.noteDriverEarlyStop()
		_ = testIntGen(0, 10, 0).Filter(func(int64) bool { return false }).Draw(at, "after_eof_cap")
	}, WithSeed(42), mapEnv(map[string]string{
		"ASSAY_REPLAY":  flushedMidTok,
		"ASSAY_VERBOSE": "1",
	}))
	spyContDisc.requirePass(t)
	if stContDisc.Checks != 0 || stContDisc.Discards != 1 ||
		len(stContDisc.Labels) != 0 || len(stContDisc.Driver.Executed) != 0 ||
		len(stContDisc.Driver.Ineligible) != 0 || stContDisc.Driver.EarlyStops != 0 {
		t.Fatalf("post-EOF prefix Discard leaked telemetry or failed: stats=%+v err=%s", stContDisc, spyContDisc.joinedErrors())
	}

	spyContFailInFilt := newSpyTB(t, "TestRand/Sub.1")
	Check(spyContFailInFilt, func(at *T) {
		_ = testIntGen(10, 50, 10).Draw(at, "x")
		_ = Custom(func(inner *T) int64 {
			v := inner.chooseInt(0, 5, 0, choicetree.DistBiased)
			inner.Error("post-eof-filter-bug")
			return v
		}).Filter(func(int64) bool { return false }).Draw(at, "f")
	}, mapEnv(map[string]string{"ASSAY_REPLAY": flushedMidTok}))
	if !spyContFailInFilt.Failed() || !strings.Contains(spyContFailInFilt.joinedErrors(), "post-eof-filter-bug") {
		t.Fatalf("post-EOF Fail > Discard inside Filter continuation failed:\n%s", spyContFailInFilt.joinedErrors())
	}

	spyContPreErr := newSpyTB(t, "TestRand/Sub.1")
	Check(spyContPreErr, func(at *T) {
		_ = testIntGen(10, 50, 10).Draw(at, "x")
		at.Error("pre-cont-filter-err")
		v := testIntGen(1, 9, 1).Filter(func(n int64) bool { return n%2 == 0 }).Draw(at, "even_cont")
		if v%2 != 0 {
			at.Fatalf("odd value %d escaped continuation Filter after pre-Error", v)
		}
	}, mapEnv(map[string]string{"ASSAY_REPLAY": flushedMidTok}))
	spyContPreErr.requireFail(t, spyFailProperty, "pre-cont-filter-err")

	// 3. AssertShrinks: skips already-minimal boundary hit (x == 10 on boundary trial) to find
	//    fault(v) && !minimal(v), shrinks under fault(v) down to 10, honors WithEagerRepro + ASSAY_VERBOSE,
	//    and ignores ASSAY_REPLAY.
	var asEager bytes.Buffer
	spyAS := newSpyTB(t, "TestAssertShrinksOK")
	AssertShrinks(spyAS,
		testIntGen(10, 1000, 10),
		func(v int64) bool { return v >= 10 },
		func(v int64) bool { return v == 10 },
		WithEagerRepro(),
		WithEagerOutput(&asEager),
		mapEnv(map[string]string{
			"ASSAY_REPLAY":  "ignored-garbage-token",
			"ASSAY_VERBOSE": "1",
		}),
	)
	spyAS.requirePass(t)
	if !strings.Contains(asEager.String(), "ASSAY_SEED=") ||
		!strings.Contains(spyAS.joinedLogs(), "AssertShrinks verified minimal counterexample") {
		t.Fatalf("AssertShrinks did not honor eager/verbose options: eager=%q logs=%q",
			asEager.String(), spyAS.joinedLogs())
	}

	spyASMust := newSpyTB(t, "TestAssertShrinksMust")
	pairFloorGen := Custom(func(at *T) int64 {
		v := at.chooseInt(0, 20, 0, choicetree.DistBiased)
		if at.mode == modeAdaptiveReplay && v == 8 {
			at.rejectShrinkCandidate()
		}
		return v
	}).Filter(func(v int64) bool { return v%2 == 0 && v != 8 })
	AssertShrinks(spyASMust,
		pairFloorGen,
		func(v int64) bool { return v >= 8 },
		func(v int64) bool { return v == 10 },
		MustExhaust(30),
		WithEnv(nil),
	)
	spyASMust.requirePass(t)

	// AssertShrinks evaluates minimal(finalVal) INSIDE the final verification trial goroutine
	// BEFORE Context() cancellation and TempDir()/Cleanup() teardown!
	type trialScopedHandle struct {
		ctx      context.Context
		filePath string
		cleaned  *atomic.Bool
		n        int64
	}
	var lastFinalCleaned *atomic.Bool
	scopedGen := Custom(func(at *T) trialScopedHandle {
		n := at.chooseInt(0, 50, 0, choicetree.DistBiased)
		dir := at.TempDir()
		fp := filepath.Join(dir, "payload.bin")
		if err := os.WriteFile(fp, bytes.Repeat([]byte{'x'}, int(n)), 0o600); err != nil {
			at.Fatalf("WriteFile: %v", err)
		}
		cl := &atomic.Bool{}
		at.Cleanup(func() { cl.Store(true) })
		lastFinalCleaned = cl
		return trialScopedHandle{ctx: at.Context(), filePath: fp, cleaned: cl, n: n}
	})
	spyASScoped := newSpyTB(t, "TestAssertShrinksLiveTrialResources")
	AssertShrinks(spyASScoped,
		scopedGen,
		func(h trialScopedHandle) bool {
			if h.ctx.Err() != nil || h.cleaned.Load() {
				t.Errorf("fault observed cancelled context or prematurely cleaned resource")
				return false
			}
			st, err := os.Stat(h.filePath)
			return err == nil && st.Size() >= 7
		},
		func(h trialScopedHandle) bool {
			if h.ctx.Err() != nil || h.cleaned.Load() {
				return false
			}
			st, err := os.Stat(h.filePath)
			return err == nil && st.Size() == 7 && h.n == 7
		},
		WithChecks(20),
		WithSeed(17),
		WithEnv(nil),
	)
	spyASScoped.requirePass(t)
	if lastFinalCleaned == nil || !lastFinalCleaned.Load() {
		t.Fatalf("AssertShrinks final verification trial did not execute Cleanup after minimal check")
	}

	// 4. Stats.Labels and Stats.Driver exclude discarded search trials, shrink trials, and flaky-replay trials.
	spyLabelExcl := newSpyTB(t, "TestDiscardTelemetryExclusion")
	sharedDrvSite := "shared_drv:1"
	stLabelExcl := Check(spyLabelExcl, func(at *T) {
		v := testIntGen(0, 9, 0).Draw(at, "v")
		p := at.noteDriverPhase(sharedDrvSite, 2)
		if v%2 == 1 {
			at.Event("discard_only_label")
			at.noteDriverStepExecuted(p, "discard_op")
			at.noteDriverOpIneligible("discard_inelig")
			at.noteDriverEarlyStop()
			at.Discard("odd")
		}
		at.noteDriverStepExecuted(p, "pass_op")
		at.Event("pass_only_label")
	}, WithChecks(20), WithEnv(nil))
	spyLabelExcl.requirePass(t)
	if stLabelExcl.Discards == 0 || stLabelExcl.Labels["pass_only_label"] != stLabelExcl.Checks ||
		stLabelExcl.Labels["discard_only_label"] != 0 || len(stLabelExcl.Labels) != 1 ||
		stLabelExcl.Driver.Executed["pass_op"] != stLabelExcl.Checks ||
		stLabelExcl.Driver.Executed["discard_op"] != 0 || len(stLabelExcl.Driver.Executed) != 1 ||
		len(stLabelExcl.Driver.Ineligible) != 0 || stLabelExcl.Driver.EarlyStops != 0 {
		t.Fatalf("discarded search trials leaked into Stats.Labels or Stats.Driver: %+v", stLabelExcl)
	}

	spyEnv1 := newSpyTB(t, "TestAssayChecksOne")
	stEnv1 := Check(spyEnv1, func(at *T) {
		_ = testIntGen(0, 10, 0).Draw(at, "x")
	}, mapEnv(map[string]string{"ASSAY_CHECKS": "1"}))
	spyEnv1.requirePass(t)
	if stEnv1.Checks != 1 {
		t.Fatalf("ASSAY_CHECKS=1 ran %d checks, want 1", stEnv1.Checks)
	}

	spyASDiag := newSpyTB(t, "TestAssertShrinksBoundaryPhase")
	pairExtremeGen := Custom(func(at *T) [2]int64 {
		a := at.chooseInt(0, 1_000_000_000, 0, choicetree.DistBiased)
		b := at.chooseInt(0, 1_000_000_000, 0, choicetree.DistBiased)
		return [2]int64{a, b}
	})
	AssertShrinks(spyASDiag,
		pairExtremeGen,
		func(p [2]int64) bool { return p[0] >= 999_999_999 && p[1] >= 999_999_999 },
		func(p [2]int64) bool { return p[0] == 999_999_999 && p[1] == 999_999_999 },
		WithChecks(12),
		WithEnv(nil),
	)
	spyASDiag.requirePass(t)

	// Default seed derivation includes propFuncName (Check) and faultFuncName (AssertShrinks)
	// per REQ-run-seeding: distinct prop/fault functions invoked from the SAME caller frame
	// and SAME t.Name() derive distinct deterministic seeds matching ir.DefaultSeed!
	stPropA, callerA := runCheckSeedDerivationProbe(t, seedProbePropA)
	stPropB, _ := runCheckSeedDerivationProbe(t, seedProbePropB)
	wantPropASeed := ir.DefaultSeed(
		"TestPropSeedIdentity",
		runtime.FuncForPC(reflect.ValueOf(seedProbePropA).Pointer()).Name(),
		callerA,
	)
	if stPropA.Seed != wantPropASeed || stPropA.Seed == stPropB.Seed {
		t.Fatalf("Check propFuncName seed derivation broken: seedA=%d (want %d) seedB=%d caller=%q",
			stPropA.Seed, wantPropASeed, stPropB.Seed, callerA)
	}

	asSeedA, asCallerA := runAssertShrinksSeedDerivationProbe(t, seedProbeFaultA)
	asSeedB, _ := runAssertShrinksSeedDerivationProbe(t, seedProbeFaultB)
	wantFaultASeed := ir.DefaultSeed(
		"TestFaultSeedIdentity",
		runtime.FuncForPC(reflect.ValueOf(seedProbeFaultA).Pointer()).Name(),
		asCallerA,
	)
	if asSeedA != wantFaultASeed || asSeedA == asSeedB {
		t.Fatalf("AssertShrinks faultFuncName seed derivation broken: seedA=%d (want %d) seedB=%d caller=%q",
			asSeedA, wantFaultASeed, asSeedB, asCallerA)
	}
}

func seedProbePropA(at *T) { _ = testBoolGen(0.5).Draw(at, "b") }
func seedProbePropB(at *T) { _ = testBoolGen(0.5).Draw(at, "b") }

func runCheckSeedDerivationProbe(t *testing.T, prop func(*T)) (Stats, string) {
	t.Helper()
	var pcs [1]uintptr
	runtime.Callers(1, pcs[:])
	fr, _ := runtime.CallersFrames(pcs[:]).Next()
	spy := newSpyTB(t, "TestPropSeedIdentity")
	st := Check(spy, prop, WithChecks(1), WithEnv(nil))
	spy.requirePass(t)
	return st, fr.Function
}

func seedProbeFaultA(v int64) bool { return v >= 10 }
func seedProbeFaultB(v int64) bool { return v >= 10 }

func runAssertShrinksSeedDerivationProbe(t *testing.T, fault func(int64) bool) (uint64, string) {
	t.Helper()
	var pcs [1]uintptr
	runtime.Callers(1, pcs[:])
	fr, _ := runtime.CallersFrames(pcs[:]).Next()
	var eager bytes.Buffer
	spy := newSpyTB(t, "TestFaultSeedIdentity")
	AssertShrinks(spy, testIntGen(10, 100, 10), fault, func(v int64) bool { return v == 10 },
		WithEagerRepro(), WithEagerOutput(&eager), WithEnv(nil))
	spy.requirePass(t)
	const prefix = "ASSAY_SEED="
	idx := strings.Index(eager.String(), prefix)
	if idx < 0 {
		t.Fatalf("missing ASSAY_SEED= in eager output %q", eager.String())
	}
	rest := eager.String()[idx+len(prefix):]
	if nl := strings.IndexByte(rest, '\n'); nl >= 0 {
		rest = rest[:nl]
	}
	seed, err := strconv.ParseUint(strings.TrimSpace(rest), 10, 64)
	if err != nil {
		t.Fatalf("parse ASSAY_SEED %q: %v", rest, err)
	}
	return seed, fr.Function
}
