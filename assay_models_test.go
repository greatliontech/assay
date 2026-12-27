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
	"unicode"
	"unicode/utf8"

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
	msgIntPanic := spyInternalPanic.requireFail(t, spyFailProperty, "assay_models_test.go:")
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
	wantCallerSite := fmt.Sprintf("assay_models_test.go:%d", callerLine+1)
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
//
//	new Error/Fatal/panic on retry, finite local-subtree exhaustion, maxFilterRetries cap} x
//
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

func TestGeneratorDistributionsSwarmAndMetaShrinkingModels(t *testing.T) {
	// 1. Option left-to-right last-wins precedence across every independent dimension,
	//    plus additive/idempotent float special flags.
	spyPrec := newSpyTB(t, "TestGenOptionPrecedence")
	Check(spyPrec, func(at *T) {
		// Last-wins ShrinkTo(7) overrides ShrinkTo(2); Uniform() overrides biased.
		_ = Range(0, 10, ShrinkTo(2), Uniform(), ShrinkTo(7)).Draw(at, "i")
		// Last-wins ByteRange('x','y') overrides ByteAlphabet; UniformLen overrides SmallLen/BoundaryLen.
		bs := Bytes(1, 3, ByteAlphabet([]byte("ab")), SmallLen(), BoundaryLen(), UniformLen(), ByteRange('x', 'y')).Draw(at, "bs")
		for _, b := range bs {
			if b != 'x' && b != 'y' {
				at.Fatalf("ByteRange last-wins violated: %q", bs)
			}
		}
		// Last-wins Alphabet("12") overrides UTF8/AdversarialUTF8/ASCII.
		rs := String(1, 3, UTF8(), AdversarialUTF8(), ASCII(), SmallLen(), BoundaryLen(), Alphabet("12")).Draw(at, "rs")
		for _, r := range rs {
			if r != '1' && r != '2' {
				at.Fatalf("String Alphabet last-wins violated: %q", rs)
			}
		}
		rn := Rune(UTF8(), ASCII(), Alphabet("Z")).Draw(at, "rn")
		if rn != 'Z' {
			at.Fatalf("Rune last-wins violated: %U", rn)
		}
	}, WithChecks(20), WithSeed(11), WithEnv(nil))
	spyPrec.requirePass(t)

	// Verify ShrinkTo(7) won over ShrinkTo(2), and FloatRange(-10, -0.0) clamps shrink target to -0.0!
	spyShrinkTo := newSpyTB(t, "TestShrinkToLastWins")
	AssertShrinks(spyShrinkTo,
		Range(0, 20, ShrinkTo(2), ShrinkTo(15)),
		func(v int) bool { return v <= 10 },
		func(v int) bool { return v == 10 },
		WithSeed(3), WithEnv(nil),
	)
	spyShrinkTo.requirePass(t)

	negZero := math.Copysign(0, -1)
	spyNegZeroTgt := newSpyTB(t, "TestFloatRangeNegZeroTarget")
	AssertShrinks(spyNegZeroTgt,
		FloatRange(-100.0, negZero),
		func(v float64) bool { return v <= 0.0 },
		func(v float64) bool { return v == 0.0 && math.Signbit(v) },
		WithSeed(5), WithEnv(nil),
	)
	spyNegZeroTgt.requirePass(t)

	// Additive & idempotent Float flags (WithNaN + WithInf + WithSubnormal).
	spyFloatFlags := newSpyTB(t, "TestFloatAdditiveFlags")
	var sawNaN, sawPosInf, sawNegInf, sawSub bool
	fAllGen := Float[float64](WithNaN(), WithInf(), WithSubnormal(), WithNaN(), WithInf(), WithSubnormal())
	Check(spyFloatFlags, func(at *T) {
		x := fAllGen.Draw(at, "f")
		switch {
		case math.IsNaN(x):
			sawNaN = true
		case math.IsInf(x, 1):
			sawPosInf = true
		case math.IsInf(x, -1):
			sawNegInf = true
		case x != 0 && math.Abs(x) < math.Float64frombits(0x0010000000000000):
			sawSub = true
		}
	}, WithChecks(80), WithSeed(42), WithEnv(nil))
	spyFloatFlags.requirePass(t)
	if !sawNaN || !sawPosInf || !sawNegInf || !sawSub {
		t.Fatalf("Float additive flags missed boundary specials: nan=%v +inf=%v -inf=%v sub=%v",
			sawNaN, sawPosInf, sawNegInf, sawSub)
	}

	// Subnormal-only FloatRange succeeds when WithSubnormal() is active (both float64 and float32).
	spySubRange := newSpyTB(t, "TestSubnormalOnlyFloatRange")
	AssertShrinks(spySubRange,
		FloatRange(math.SmallestNonzeroFloat64, math.Float64frombits(200), WithSubnormal()),
		func(v float64) bool { return v >= math.Float64frombits(5) },
		func(v float64) bool { return math.Float64bits(v) == 5 },
		WithChecks(40), WithSeed(9), WithEnv(nil),
	)
	spySubRange.requirePass(t)

	spySubRange32 := newSpyTB(t, "TestSubnormalOnlyFloatRange32")
	AssertShrinks(spySubRange32,
		FloatRange(float32(math.SmallestNonzeroFloat32), math.Float32frombits(200), WithSubnormal()),
		func(v float32) bool { return v >= math.Float32frombits(5) },
		func(v float32) bool { return math.Float32bits(v) == 5 },
		WithChecks(40), WithSeed(9), WithEnv(nil),
	)
	spySubRange32.requirePass(t)

	// Real-interval uniform FloatRange distribution across [-100, 100] (both float64 and float32).
	spyUnifFloat := newSpyTB(t, "TestFloatRangeRealUniformQuartiles")
	var fq64, fq32 [4]int
	fr64U := FloatRange(-100.0, 100.0, Uniform())
	fr32U := FloatRange[float32](-100.0, 100.0, Uniform())
	Check(spyUnifFloat, func(at *T) {
		x64 := fr64U.Draw(at, "f64")
		x32 := fr32U.Draw(at, "f32")
		switch {
		case x64 < -50:
			fq64[0]++
		case x64 < 0:
			fq64[1]++
		case x64 < 50:
			fq64[2]++
		default:
			fq64[3]++
		}
		switch {
		case x32 < -50:
			fq32[0]++
		case x32 < 0:
			fq32[1]++
		case x32 < 50:
			fq32[2]++
		default:
			fq32[3]++
		}
	}, WithChecks(200), WithSeed(1234), WithEnv(nil))
	spyUnifFloat.requirePass(t)
	for i := range 4 {
		if fq64[i] < 25 || fq64[i] > 80 || fq32[i] < 25 || fq32[i] > 80 {
			t.Fatalf("FloatRange(-100,100,Uniform()) quartile %d skewed: q64=%v q32=%v", i, fq64, fq32)
		}
	}

	// 2. Anti-collapse distribution checks:
	//    - Perm([0,1,2]): 6 permutations ~1/6 each across 600 fresh seeds (or single-run non-deduped large space:
	//      use Perm([0..7]) first element distribution across 400 checks: each of 8 elements appears ~50 times!).
	spyPermDist := newSpyTB(t, "TestPermAntiCollapse")
	var firstCounts [8]int
	perm8 := Perm([]int{0, 1, 2, 3, 4, 5, 6, 7})
	Check(spyPermDist, func(at *T) {
		p := perm8.Draw(at, "p")
		firstCounts[p[0]]++
	}, WithChecks(400), WithSeed(101), WithEnv(nil))
	spyPermDist.requirePass(t)
	for elem, c := range firstCounts {
		if c < 20 || c > 85 {
			t.Fatalf("Perm(8) first-element distribution skewed at %d: counts=%v", elem, firstCounts)
		}
	}

	//    - Subslice([0..9], 3, 3): C(10,3)=120 combinations; each element 0..9 has exact inclusion probability 3/10 = 30%.
	spySubDist := newSpyTB(t, "TestSubsliceUniformCombination")
	var incCounts [10]int
	sub10 := Subslice([]int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, 3, 3)
	stSub10 := Check(spySubDist, func(at *T) {
		xs := sub10.Draw(at, "sub")
		for _, v := range xs {
			incCounts[v]++
		}
	}, MustExhaust(120), WithEnv(nil))
	spySubDist.requirePass(t)
	if stSub10.Checks != 120 {
		t.Fatalf("Subslice(10,3,3) exhausted in %d checks, want 120", stSub10.Checks)
	}
	for elem, c := range incCounts {
		// Exact combinatorial symmetry: every element appears in C(9,2) = 36 subsets!
		if c != 36 {
			t.Fatalf("Subslice(10,3,3) element %d appeared %d times across all 120 subsets, want exact 36", elem, c)
		}
	}

	// AUTO-mode non-exhausted Subslice([0..29], 3, 3) (C(30,3)=4060): Knuth Algorithm S skip-coin
	// probabilities (avail-rem)/avail must sample all three index thirds [0..9], [10..19], [20..29]
	// uniformly (~200 picks each across 200 trials) rather than front-loading early elements.
	items30 := make([]int, 30)
	for i := range items30 {
		items30[i] = i
	}
	sub30 := Subslice(items30, 3, 3)
	var subThirds [3]int
	spySubAuto := newSpyTB(t, "TestSubsliceAutoModeKnuthSUniformThirds")
	Check(spySubAuto, func(at *T) {
		for _, v := range sub30.Draw(at, "s30") {
			subThirds[v/10]++
		}
	}, WithChecks(200), WithSeed(404), WithEnv(nil))
	spySubAuto.requirePass(t)
	for th, c := range subThirds {
		if c < 130 || c > 270 {
			t.Fatalf("AUTO-mode Subslice(30,3,3) third %d skewed (counts=%v)", th, subThirds)
		}
	}

	// Multi-table RuneTable variadic union (including a leading table with only ignored Lo > Hi entries):
	// exhausts exact union {'b', 'c', 'x', 'y'} (4 scalars) and shrinks toward smallest legal rune 'b'.
	tblIgnoredOnly := &unicode.RangeTable{R16: []unicode.Range16{{Lo: 30, Hi: 10, Stride: 1}}}
	tblBC := &unicode.RangeTable{R16: []unicode.Range16{{Lo: 'b', Hi: 'c', Stride: 1}}}
	tblXY := &unicode.RangeTable{R16: []unicode.Range16{{Lo: 'x', Hi: 'y', Stride: 1}}}
	multiRuneG := Rune(RuneTable(tblIgnoredOnly, tblBC, tblXY))
	seenMultiRune := make(map[rune]bool, 4)
	spyMultiRT := newSpyTB(t, "TestMultiTableRuneTableUnionExhaust")
	stMultiRT := Check(spyMultiRT, func(at *T) {
		seenMultiRune[multiRuneG.Draw(at, "mr")] = true
	}, MustExhaust(8), WithEnv(nil))
	spyMultiRT.requirePass(t)
	if stMultiRT.Checks != 4 || !seenMultiRune['b'] || !seenMultiRune['c'] || !seenMultiRune['x'] || !seenMultiRune['y'] {
		t.Fatalf("multi-table RuneTable union exhausted %d checks with %v, want 4 checks over {b,c,x,y}",
			stMultiRT.Checks, seenMultiRune)
	}
	spyMultiRTShrink := newSpyTB(t, "TestMultiTableRuneTableShrink")
	AssertShrinks(spyMultiRTShrink,
		multiRuneG,
		func(r rune) bool { return r >= 'x' },
		func(r rune) bool { return r == 'x' },
		WithChecks(10), WithSeed(5), WithEnv(nil),
	)
	spyMultiRTShrink.requirePass(t)

	//    - AdversarialUTF8 vs ASCII vs RuneTable (stripping surrogates & >0x10FFFF, 'a'-present vs non-'a' shrink target).
	advPool := make(map[rune]bool)
	for _, r := range ir.AdversarialRunes() {
		advPool[r] = true
	}
	spyAdv := newSpyTB(t, "TestAdversarialUTF8PoolBias")
	advHits, plainHits, defStrHits := 0, 0, 0
	advRuneHits, plainRuneHits, defRuneHits := 0, 0, 0
	advStrGen := String(8, 8, AdversarialUTF8())
	plainStrGen := String(8, 8, UTF8())
	defPlainStrGen := String(8, 8)
	advRuneGen := Rune(AdversarialUTF8())
	plainRuneGen := Rune(UTF8())
	defPlainRuneGen := Rune()
	Check(spyAdv, func(at *T) {
		s := advStrGen.Draw(at, "s")
		if !utf8.ValidString(s) {
			at.Fatalf("AdversarialUTF8 emitted invalid UTF-8: %x", s)
		}
		for _, r := range s {
			if advPool[r] {
				advHits++
			}
		}
		for _, r := range plainStrGen.Draw(at, "p") {
			if advPool[r] {
				plainHits++
			}
		}
		for _, r := range defPlainStrGen.Draw(at, "ds8") {
			if advPool[r] {
				defStrHits++
			}
		}
		for range 8 {
			if advPool[advRuneGen.Draw(at, "ar")] {
				advRuneHits++
			}
			if advPool[plainRuneGen.Draw(at, "pr")] {
				plainRuneHits++
			}
			if advPool[defPlainRuneGen.Draw(at, "dr8")] {
				defRuneHits++
			}
		}
	}, WithChecks(120), WithSeed(33), WithEnv(nil))
	spyAdv.requirePass(t)
	if advHits < 450 || advHits <= 2*plainHits || advHits <= 2*defStrHits {
		t.Fatalf("String AdversarialUTF8 vs UTF8/default separation failed: adv=%d utf8=%d def=%d (960 runes)",
			advHits, plainHits, defStrHits)
	}
	if advRuneHits < 450 || advRuneHits <= 2*plainRuneHits || advRuneHits <= 2*defRuneHits {
		t.Fatalf("Rune AdversarialUTF8 vs UTF8/default separation failed: adv=%d utf8=%d def=%d (960 runes)",
			advRuneHits, plainRuneHits, defRuneHits)
	}

	rawTbl := &unicode.RangeTable{
		R16: []unicode.Range16{
			{Lo: 0x0050, Hi: 0x0040, Stride: 1}, // Lo > Hi ignored
			{Lo: 'd', Hi: 'g', Stride: 1},
			{Lo: 0xD800, Hi: 0xDFFF, Stride: 1}, // surrogates stripped
		},
		R32: []unicode.Range32{
			{Lo: 0x10FFFE, Hi: 0x110010, Stride: 1}, // > 0x10FFFF stripped, keeping 0x10FFFE..0x10FFFF
		},
	}
	rtOpt := RuneTable(rawTbl)
	rawTbl.R16[1].Lo = 'z' // Mutating caller RangeTable after RuneTable() MUST NOT leak!
	spyRT := newSpyTB(t, "TestRuneTableStrippingAndTarget")
	AssertShrinks(spyRT,
		Rune(rtOpt),
		func(r rune) bool { return r >= 'e' },
		func(r rune) bool { return r == 'e' }, // shrinks toward 'd' (smallest legal rune since 'a' absent)
		MustExhaust(10), WithEnv(nil),
	)
	spyRT.requirePass(t)

	// RuneTable containing 'a' shrinks toward 'a' (not smallest rune '0')!
	rtWithA := RuneTable(&unicode.RangeTable{
		R16: []unicode.Range16{{Lo: '0', Hi: '2', Stride: 1}, {Lo: 'a', Hi: 'c', Stride: 1}},
	})
	spyRTA := newSpyTB(t, "TestRuneTableWithATarget")
	var minRTA rune
	Check(spyRTA, func(at *T) {
		r := Rune(rtWithA).Draw(at, "r")
		minRTA = r
		at.Error("always-fail-to-find-shrink-origin")
	}, WithChecks(5), WithSeed(1), WithEnv(nil))
	spyRTA.requireFail(t, spyFailProperty)
	if minRTA != 'a' {
		t.Fatalf("RuneTable containing 'a' shrunk to %q, want 'a'", minRTA)
	}

	// 3. WithSwarm() across Sample (>=2), OneOf, and Weighted + outside-then-inside-SpanRecursive
	//    lowest-arm guarantee + mutual Deferred recursion depth-16 forcing
	//    and two-tier SpanRecursive lifting (Tier-1 same-GenID prioritized before Tier-2 same-type-tag!).
	//    Use 2-arm generators drawn 30 times per trial: without Swarm P(single value in 30 draws) = 2^-29 (~0/40 trials),
	//    whereas with Swarm 75% of trials (~30/40) mask onto 1 arm!
	spySwarmGen := newSpyTB(t, "TestSwarmAcrossSampleOneOfWeighted")
	samp2 := Sample(0, 1)
	oneOf2 := OneOf(Just(0), Just(1))
	weighted2 := Weighted(Alt(0, Just(-1)), Alt(1, Just(0)), Alt(1, Just(1)))
	maskedSample, maskedOneOf, maskedWeighted := 0, 0, 0
	allSeenSample := make(map[int]bool)
	allSeenOneOf := make(map[int]bool)
	allSeenWeighted := make(map[int]bool)
	Check(spySwarmGen, func(at *T) {
		tsS, tsO, tsW := make(map[int]bool), make(map[int]bool), make(map[int]bool)
		for range 30 {
			sv := samp2.Draw(at, "s")
			ov := oneOf2.Draw(at, "o")
			wv := weighted2.Draw(at, "w")
			tsS[sv], allSeenSample[sv] = true, true
			tsO[ov], allSeenOneOf[ov] = true, true
			tsW[wv], allSeenWeighted[wv] = true, true
		}
		if len(tsS) == 1 {
			maskedSample++
		}
		if len(tsO) == 1 {
			maskedOneOf++
		}
		if len(tsW) == 1 {
			maskedWeighted++
		}
	}, WithChecks(40), WithSeed(71), WithSwarm(), WithEnv(nil))
	spySwarmGen.requirePass(t)
	if maskedSample < 12 || len(allSeenSample) != 2 ||
		maskedOneOf < 12 || len(allSeenOneOf) != 2 ||
		maskedWeighted < 12 || len(allSeenWeighted) != 2 {
		t.Fatalf("WithSwarm 2-arm subset masking or full coverage failed: sample=(%d,%d) oneOf=(%d,%d) weighted=(%d,%d)",
			maskedSample, len(allSeenSample), maskedOneOf, len(allSeenOneOf), maskedWeighted, len(allSeenWeighted))
	}

	// Drawing a 2-positive-arm Weighted generator FIRST outside SpanRecursive 30 times (where ~37.5% of trials
	// mask arm 1 off completely across all 30 draws, vs 2^-30 without Swarm) and THEN inside SpanRecursive must
	// still keep its lowest-index positive base arm enabled inside SpanRecursive (REQ-eng-swarm)!
	var sharedRec *Gen[int]
	var sharedArmGen *Gen[int]
	sharedRec = Deferred(func() *Gen[int] {
		return sharedArmGen
	})
	sharedArmGen = Weighted(
		Alt(0, Just(-99)),
		Alt(1, Just(0)), // lowest-index positive arm (index 1)
		Alt(1, Custom(func(at *T) int {
			if at.recSpanDepth == 0 {
				return 1
			}
			return sharedRec.draw(at) + 1
		})),
	)
	spyOutThenIn := newSpyTB(t, "TestSwarmOutsideThenInsideSpanRecursive")
	outsideMaskedBaseTrials := 0
	insideEarlyBaseWhenOutsideMasked := 0
	Check(spyOutThenIn, func(at *T) {
		sawBaseOutside := false
		for range 30 {
			if sharedArmGen.Draw(at, "out") == 0 {
				sawBaseOutside = true
			}
		}
		if !sawBaseOutside {
			outsideMaskedBaseTrials++
			for range 10 {
				if sharedRec.Draw(at, "in") < 16 {
					insideEarlyBaseWhenOutsideMasked++
				}
			}
		}
	}, WithChecks(40), WithSeed(313), WithSwarm(), WithEnv(nil))
	spyOutThenIn.requirePass(t)
	if outsideMaskedBaseTrials < 5 || insideEarlyBaseWhenOutsideMasked == 0 {
		t.Fatalf("outside-then-inside SpanRecursive Swarm check failed: outsideMasked=%d insideEarly=%d",
			outsideMaskedBaseTrials, insideEarlyBaseWhenOutsideMasked)
	}

	// Mutual recursion A -> B -> A bounded at total enclosing SpanRecursive depth 16!
	var mutualA, mutualB *Gen[int]
	mutualA = Deferred(func() *Gen[int] {
		return Weighted(
			Alt(1, Just(1)),
			Alt(1000, Map(mutualB, func(d int) int { return d + 1 })),
		)
	})
	mutualB = Deferred(func() *Gen[int] {
		return Weighted(
			Alt(1, Just(1)),
			Alt(1000, Map(mutualA, func(d int) int { return d + 1 })),
		)
	})
	spyMutual := newSpyTB(t, "TestMutualDeferredDepth16")
	maxMutualDepth := 0
	Check(spyMutual, func(at *T) {
		d := mutualA.Draw(at, "mutual")
		if d > maxMutualDepth {
			maxMutualDepth = d
		}
		if d > 16 {
			at.Fatalf("mutual Deferred recursion exceeded depth 16: %d", d)
		}
	}, WithChecks(25), WithSeed(19), WithSwarm(), WithEnv(nil))
	spyMutual.requirePass(t)
	if maxMutualDepth != 16 {
		t.Fatalf("mutual Deferred max depth = %d, want exact 16", maxMutualDepth)
	}

	// Sample inside SpanRecursive strictly at depth >= 16 remains a terminal leaf choice
	// (emitting EvChoice and exhausting all values without recursion-depth forcing, REQ-eng-swarm)!
	deep16Sample := Sample("L", "R")
	for range 16 {
		inner := deep16Sample
		deep16Sample = Deferred(func() *Gen[string] { return inner })
	}
	spyD16Sample := newSpyTB(t, "TestDepth16SampleLeafNoForcing")
	seenD16Sample := make(map[string]bool)
	stD16Sample := Check(spyD16Sample, func(at *T) {
		seenD16Sample[deep16Sample.Draw(at, "d16s")] = true
	}, MustExhaust(4), WithEnv(nil))
	spyD16Sample.requirePass(t)
	if stD16Sample.Checks != 2 || !seenD16Sample["L"] || !seenD16Sample["R"] {
		t.Fatalf("Sample at exact recursion depth 16 forced arm instead of exhausting 2 leaf values: checks=%d seen=%v",
			stD16Sample.Checks, seenD16Sample)
	}

	// UniformLen vs SmallLen distribution effects across Slice, Bytes, and String on [0, 1000],
	// Uniform() integer distribution effect, Frac() shrinking to exact 0, Float[float32](WithInf()) reaching -Inf,
	// and signed Range(-50, -5) recording exact clamped shrink target -5 in EventMeta.
	spyDistEffects := newSpyTB(t, "TestUniformLenUniformIntFracAndFloat32NegInf")
	sumSliceU, sumBytesU, sumStrU, highIntU := 0, 0, 0, 0
	sawNegInf32 := false
	slU := Slice(Just(0), 0, 1000, UniformLen())
	bsU := Bytes(0, 1000, UniformLen())
	stU := String(0, 1000, ASCII(), UniformLen())
	intU := Range(0, 1_000_000, Uniform())
	fl32Inf := Float[float32](WithInf())
	negClampRange := Range(-50, -5)
	firstNegDraw := 0
	sawFirstNeg := false
	Check(spyDistEffects, func(at *T) {
		nv := negClampRange.Draw(at, "neg")
		if !sawFirstNeg {
			firstNegDraw = nv
			sawFirstNeg = true
		}
		sumSliceU += len(slU.Draw(at, "sl"))
		sumBytesU += len(bsU.Draw(at, "bs"))
		sumStrU += len(stU.Draw(at, "st"))
		if intU.Draw(at, "iu") >= 100_000 {
			highIntU++
		}
		if math.IsInf(float64(fl32Inf.Draw(at, "f32")), -1) {
			sawNegInf32 = true
		}
	}, WithChecks(80), WithSeed(55), WithEnv(nil))
	spyDistEffects.requirePass(t)
	if firstNegDraw != -5 {
		t.Fatalf("Range(-50, -5) boundary trial 0 = %d, want clamped shrink target -5", firstNegDraw)
	}
	if sumSliceU/80 < 350 || sumBytesU/80 < 350 || sumStrU/80 < 350 {
		t.Fatalf("UniformLen collapsed to SmallLen mean on [0,1000]: slice=%d bytes=%d str=%d",
			sumSliceU/80, sumBytesU/80, sumStrU/80)
	}
	if highIntU < 45 {
		t.Fatalf("Range(0, 1e6, Uniform()) drew >=100k only %d/80 times", highIntU)
	}
	if !sawNegInf32 {
		t.Fatalf("Float[float32](WithInf()) never reached rank 0 (-Inf)")
	}

	spyFracZero := newSpyTB(t, "TestFracShrinksToExactZero")
	var minFrac Fraction
	Check(spyFracZero, func(at *T) {
		minFrac = Frac().Draw(at, "f")
		at.Error("shrink-frac-to-origin")
	}, WithChecks(5), WithSeed(2), WithEnv(nil))
	spyFracZero.requireFail(t, spyFailProperty)
	if minFrac != 0 {
		t.Fatalf("Frac() shrunk to %d, want exact 0", minFrac)
	}

	// Two distinct Deferred[*recContractTree] instances share the same Go type tag while owning distinct in-memory GenIDs.
	// Direct Choice(1 -> 0) arm switching on twoTierGen defaults arm 0 to shrink target 0 (< 105, passing),
	// so flattening Next != nil -> Next == nil while preserving Leaf >= 105 requires Tier-2 type-tag lifting!
	var otherTreeGen *Gen[*recContractTree]
	otherTreeGen = Deferred(func() *Gen[*recContractTree] {
		return OneOf(
			Map(Range(105, 115), func(n int) *recContractTree { return &recContractTree{Leaf: n} }),
			Map(otherTreeGen, func(inner *recContractTree) *recContractTree { return &recContractTree{Leaf: inner.Leaf, Next: inner} }),
		)
	})
	var twoTierGen *Gen[*recContractTree]
	twoTierGen = Deferred(func() *Gen[*recContractTree] {
		return Weighted(
			Alt(1, Map(Range(0, 115), func(n int) *recContractTree { return &recContractTree{Leaf: n} })),
			Alt(50, Map(otherTreeGen, func(inner *recContractTree) *recContractTree { return &recContractTree{Leaf: inner.Leaf, Next: inner} })),
			Alt(50, Map(twoTierGen, func(inner *recContractTree) *recContractTree { return &recContractTree{Leaf: inner.Leaf, Next: inner} })),
		)
	})
	spyTwoTier := newSpyTB(t, "TestTwoTierDeferredShrink")
	sawWrappedTwoTier := false
	AssertShrinks(spyTwoTier,
		twoTierGen,
		func(tr *recContractTree) bool {
			if tr.Next != nil && tr.Leaf >= 105 {
				sawWrappedTwoTier = true
			}
			return tr.Leaf >= 105
		},
		func(tr *recContractTree) bool { return tr.Next == nil && tr.Leaf == 105 },
		WithChecks(60), WithSeed(23), WithEnv(nil),
	)
	spyTwoTier.requirePass(t)
	if !sawWrappedTwoTier {
		t.Fatalf("TestTwoTierDeferredShrink never observed wrapped Next!=nil witness from otherTreeGen")
	}

	// 4. Adversarial meta-shrinking: coupled equal draws & paired-delta sum conservation (a + b == 100).
	spyCoupled := newSpyTB(t, "TestMetaShrinkPairedDelta")
	var minA, minB int
	Check(spyCoupled, func(at *T) {
		a := Range(0, 200).Draw(at, "a")
		b := Range(0, 200).Draw(at, "b")
		if a+b >= 100 && a >= 20 {
			minA, minB = a, b
			at.Error("sum-threshold")
		}
	}, WithChecks(80), WithSeed(13), WithEnv(nil))
	spyCoupled.requireFail(t, spyFailProperty, "sum-threshold")
	if minA != 20 || minB != 80 {
		t.Fatalf("paired-delta meta-shrink got (%d, %d), want (20, 80)", minA, minB)
	}

	// 5. Tier-1 per-instance Deferred GenID prioritization ahead of Tier-2 type-tag lifting:
	//    On a depth>=3 witness tierA -> ... -> tierA -> tierB(Leaf>=105), Pass 1A Tier 1 (matching tierA's
	//    distinct non-zero GenID) skips deepest child tierB and lifts the deepest inner tierA on shrink trial #1
	//    (stopping at exact depth 2 under WithShrinkTrials(1)), whereas WithShrinkTrials(50) continues to Tier 2
	//    lifting tierB down to depth 1 (Leaf == 105, Next == nil). Arm 0 of tierA is Range(0, 110) so Tier-2
	//    lifting of tierB's tagged arm "0" replays Leaf == 105 cleanly.
	var tierA, tierB *Gen[*recContractTree]
	tierB = Deferred(func() *Gen[*recContractTree] {
		return OneOf(
			Map(Range(105, 110), func(n int) *recContractTree { return &recContractTree{Leaf: n} }),
			Map(tierB, func(inner *recContractTree) *recContractTree { return &recContractTree{Leaf: inner.Leaf, Next: inner} }),
		)
	})
	tierA = Deferred(func() *Gen[*recContractTree] {
		return Weighted(
			Alt(1, Map(Range(0, 110), func(n int) *recContractTree { return &recContractTree{Leaf: n} })),
			Alt(20, Map(tierB, func(inner *recContractTree) *recContractTree { return &recContractTree{Leaf: inner.Leaf, Next: inner} })),
			Alt(400, Map(tierA, func(inner *recContractTree) *recContractTree { return &recContractTree{Leaf: inner.Leaf, Next: inner} })),
		)
	})
	runTierPriority := func(budget int) *recContractTree {
		spy := newSpyTB(t, "TestTier1BeforeTier2")
		var got *recContractTree
		Check(spy, func(at *T) {
			tr := tierA.Draw(at, "t")
			if tr.Leaf >= 105 {
				got = tr
				at.Error("tier-priority-fault")
			}
		}, WithChecks(50), WithSeed(41), WithShrinkTrials(budget), WithEnv(nil))
		spy.requireFail(t, spyFailProperty, "tier-priority-fault")
		return got
	}
	initWitness := runTierPriority(0)
	if initWitness == nil || initWitness.Next == nil || initWitness.Next.Next == nil {
		t.Fatalf("expected initial witness depth >= 3 for seed 41, got %#v", initWitness)
	}
	afterOneTrial := runTierPriority(1)
	if afterOneTrial == nil || afterOneTrial.Next == nil || afterOneTrial.Next.Next != nil {
		t.Fatalf("Tier-1 GenID priority violated under WithShrinkTrials(1): want exact depth 2 (tierA->tierB), got %#v", afterOneTrial)
	}
	afterFullShrink := runTierPriority(50)
	if afterFullShrink == nil || afterFullShrink.Next != nil || afterFullShrink.Leaf != 105 {
		t.Fatalf("Tier-2 fallback after Tier-1 failed under WithShrinkTrials(50): got %#v", afterFullShrink)
	}

	// 6. Default domains (zero-option Rune/String/Bytes & last-wins UTF8 after ASCII, ASCII 'a' shrink target),
	//    isolated Float special flags (<==>) & zero-option Float/FloatRange non-subnormal finiteness + inward clamping,
	//    SmallLen override + BoundaryLen concentration + LenOption forwarding across DepSlice/UniqueSlice/UniqueSliceBy/MapOf/Subslice,
	//    Bool vs Chance Bernoulli rates, and ASSAY_REPLAY post-EOF continuation SampleFloatRank uniformity.
	spyDefaults := newSpyTB(t, "TestGeneratorDefaultsIsolatedFlagsAndOverrides")
	sawHighByte, sawZeroByte := false, false
	sawDefRuneNonASCII, sawDefStrSupp, sawUTF8OverrideNonASCII, sawUTF8OverrideSupp := false, false, false, false
	smallOverrideSum, boundaryExactHits := 0, 0
	depLenSum, uniqLenSum, uniqByLenSum, mapLenSum, subLenSum := 0, 0, 0, 0, 0
	sawEmptyVarCol := false
	boolTrue, lowChanceTrue, highChanceTrue := 0, 0, 0

	defBytesG := Bytes(4, 16)
	defRuneG := Rune()
	defStrG := String(4, 16)
	utf8OverRuneG := Rune(ASCII(), UTF8())
	utf8OverStrG := String(4, 16, ASCII(), UTF8())
	smallOverSliceG := Slice(Just(0), 0, 1000, UniformLen(), SmallLen())
	boundSliceG := Slice(Just(0), 0, 1000, BoundaryLen())

	base200 := make([]int, 200)
	for i := range base200 {
		base200[i] = i
	}
	depU := DepSlice(func(_ *T, p []int) int { return len(p) }, 0, 200, UniformLen())
	uniqU := UniqueSlice(Range(0, 1_000_000, Uniform()), 0, 100, UniformLen())
	uniqByU := UniqueSliceBy(Range(0, 1_000_000, Uniform()), 0, 100, func(v int) int { return v }, UniformLen())
	mapU := MapOf(Range(0, 1_000_000, Uniform()), Just(1), 0, 100, UniformLen())
	subU := Subslice(base200, 0, 200, UniformLen())
	depZeroable := DepSlice(func(*T, []int) int { return 1 }, 0, 3)

	defF32 := Float[float32]()
	defF64 := Float[float64]()
	defFR32 := FloatRange[float32](-1.0, 1.0)
	defFR64 := FloatRange(-1.0, 1.0)
	onlyNaNG := Float[float64](WithNaN())
	onlyInfG := Float[float64](WithInf())
	onlySubG := Float[float64](WithSubnormal())
	var sawOnlyNaN, sawOnlyPosInf, sawOnlyNegInf, sawOnlySub bool

	boolG := Bool()
	lowCG := Chance(0.15)
	highCG := Chance(0.85)

	isSub64 := func(x float64) bool {
		return x != 0 && !math.IsNaN(x) && !math.IsInf(x, 0) && math.Abs(x) < 0x1p-1022
	}
	isSub32 := func(x float32) bool {
		return x != 0 && !math.IsNaN(float64(x)) && !math.IsInf(float64(x), 0) && math.Abs(float64(x)) < 0x1p-126
	}

	Check(spyDefaults, func(at *T) {
		for _, b := range defBytesG.Draw(at, "db") {
			if b >= 0x80 {
				sawHighByte = true
			}
			if b == 0 {
				sawZeroByte = true
			}
		}
		if r := defRuneG.Draw(at, "dr"); r > 0x7f {
			sawDefRuneNonASCII = true
		}
		for _, r := range defStrG.Draw(at, "ds") {
			if r > 0xffff {
				sawDefStrSupp = true
			}
		}
		if r := utf8OverRuneG.Draw(at, "uor"); r > 0x7f {
			sawUTF8OverrideNonASCII = true
		}
		for _, r := range utf8OverStrG.Draw(at, "uos") {
			if r > 0xffff {
				sawUTF8OverrideSupp = true
			}
		}

		smallOverrideSum += len(smallOverSliceG.Draw(at, "sm"))
		bl := len(boundSliceG.Draw(at, "bd"))
		if bl == 0 || bl == 1 || bl == 500 || bl == 999 || bl == 1000 {
			boundaryExactHits++
		}

		depLenSum += len(depU.Draw(at, "du"))
		uniqLenSum += len(uniqU.Draw(at, "uu"))
		uniqByLenSum += len(uniqByU.Draw(at, "ubu"))
		mapLenSum += len(mapU.Draw(at, "mu"))
		subLenSum += len(subU.Draw(at, "su"))
		if dz := depZeroable.Draw(at, "dz"); dz == nil {
			at.Fatalf("DepSlice returned nil slice")
		} else if len(dz) == 0 {
			sawEmptyVarCol = true
		}

		// Zero-option Float & FloatRange MUST exclude NaN, +/-Inf, and subnormals!
		x32 := defF32.Draw(at, "df32")
		x64 := defF64.Draw(at, "df64")
		xr32 := defFR32.Draw(at, "dfr32")
		xr64 := defFR64.Draw(at, "dfr64")
		if math.IsNaN(float64(x32)) || math.IsInf(float64(x32), 0) || isSub32(x32) {
			at.Fatalf("Float[float32]() emitted forbidden special/subnormal: %v", x32)
		}
		if math.IsNaN(x64) || math.IsInf(x64, 0) || isSub64(x64) {
			at.Fatalf("Float[float64]() emitted forbidden special/subnormal: %v", x64)
		}
		if math.IsNaN(float64(xr32)) || math.IsInf(float64(xr32), 0) || isSub32(xr32) {
			at.Fatalf("FloatRange[float32](-1,1) emitted forbidden special/subnormal: %v", xr32)
		}
		if math.IsNaN(xr64) || math.IsInf(xr64, 0) || isSub64(xr64) {
			at.Fatalf("FloatRange(-1,1) emitted forbidden special/subnormal: %v", xr64)
		}

		// Isolated single-flag Float checks (<==>).
		fn := onlyNaNG.Draw(at, "onan")
		if math.IsInf(fn, 0) || isSub64(fn) {
			at.Fatalf("Float(WithNaN()) leaked Inf/subnormal: %v", fn)
		}
		if math.IsNaN(fn) {
			sawOnlyNaN = true
		}
		fi := onlyInfG.Draw(at, "oinf")
		if math.IsNaN(fi) || isSub64(fi) {
			at.Fatalf("Float(WithInf()) leaked NaN/subnormal: %v", fi)
		}
		if math.IsInf(fi, 1) {
			sawOnlyPosInf = true
		} else if math.IsInf(fi, -1) {
			sawOnlyNegInf = true
		}
		fs := onlySubG.Draw(at, "osub")
		if math.IsNaN(fs) || math.IsInf(fs, 0) {
			at.Fatalf("Float(WithSubnormal()) leaked NaN/Inf: %v", fs)
		}
		if isSub64(fs) {
			sawOnlySub = true
		}

		for range 4 {
			if boolG.Draw(at, "b") {
				boolTrue++
			}
			if lowCG.Draw(at, "lc") {
				lowChanceTrue++
			}
			if highCG.Draw(at, "hc") {
				highChanceTrue++
			}
		}
	}, WithChecks(80), WithSeed(909), WithEnv(nil))
	spyDefaults.requirePass(t)

	if !sawHighByte || !sawZeroByte {
		t.Fatalf("default Bytes missed high/zero bytes: high=%v zero=%v", sawHighByte, sawZeroByte)
	}
	if !sawDefRuneNonASCII || !sawDefStrSupp || !sawUTF8OverrideNonASCII || !sawUTF8OverrideSupp {
		t.Fatalf("default/override UTF8 missed non-ASCII or supplementary scalars: defRune=%v defStr=%v overRune=%v overStr=%v",
			sawDefRuneNonASCII, sawDefStrSupp, sawUTF8OverrideNonASCII, sawUTF8OverrideSupp)
	}
	if smallOverrideSum/80 > 260 {
		t.Fatalf("SmallLen() failed to override UniformLen(): mean=%d", smallOverrideSum/80)
	}
	if boundaryExactHits < 45 {
		t.Fatalf("BoundaryLen() hit boundary points only %d/80 times", boundaryExactHits)
	}
	if depLenSum/80 < 70 || uniqLenSum/80 < 35 || uniqByLenSum/80 < 35 || mapLenSum/80 < 35 || subLenSum/80 < 70 {
		t.Fatalf("UniformLen forwarding broken on collection/subslice: dep=%d uniq=%d uniqBy=%d map=%d sub=%d",
			depLenSum/80, uniqLenSum/80, uniqByLenSum/80, mapLenSum/80, subLenSum/80)
	}
	if !sawEmptyVarCol {
		t.Fatalf("variable-length 0..3 DepSlice never drew n==0 empty non-nil slice")
	}
	if !sawOnlyNaN || !sawOnlyPosInf || !sawOnlyNegInf || !sawOnlySub {
		t.Fatalf("isolated Float special flags missed target class: nan=%v +inf=%v -inf=%v sub=%v",
			sawOnlyNaN, sawOnlyPosInf, sawOnlyNegInf, sawOnlySub)
	}
	// Out of 320 Bernoulli draws each: Bool ~160, Chance(0.15) ~48, Chance(0.85) ~272.
	if boolTrue < 110 || boolTrue > 210 || lowChanceTrue > 90 || highChanceTrue < 230 {
		t.Fatalf("Bool/Chance empirical rates skewed (N=320): bool=%d low=%d high=%d",
			boolTrue, lowChanceTrue, highChanceTrue)
	}

	// ASCII() shrink target is 'a': faults below 'a' (r <= 'N') MUST shrink UPWARD to 'N'!
	spyASCIIUp := newSpyTB(t, "TestASCIIShrinkUpwardTowardA")
	AssertShrinks(spyASCIIUp,
		Rune(ASCII()),
		func(r rune) bool { return r <= 'N' },
		func(r rune) bool { return r == 'N' },
		WithChecks(100), WithSeed(7), WithEnv(nil),
	)
	spyASCIIUp.requirePass(t)

	// Inward-clamped subnormal-zero FloatRange singletons without WithSubnormal() (REQ-eng-float-rank):
	// [-SmallestNonzeroFloat64, -0.0] clamps to singleton -0.0; [+0.0, +SmallestNonzeroFloat64] clamps to singleton +0.0.
	spyClampNegZ := newSpyTB(t, "TestFloatRangeInwardClampNegZeroSingleton")
	stClampNegZ := Check(spyClampNegZ, func(at *T) {
		v := FloatRange(-math.SmallestNonzeroFloat64, negZero).Draw(at, "nz")
		if v != 0 || !math.Signbit(v) {
			at.Fatalf("got %v (signbit=%v), want -0.0", v, math.Signbit(v))
		}
	}, MustExhaust(4), WithEnv(nil))
	spyClampNegZ.requirePass(t)
	if !stClampNegZ.Exhausted || stClampNegZ.Checks != 1 {
		t.Fatalf("inward-clamped [-eps, -0.0] stats = %+v, want Checks=1 Exhausted=true", stClampNegZ)
	}

	spyClampPosZ := newSpyTB(t, "TestFloatRangeInwardClampPosZeroSingleton")
	stClampPosZ := Check(spyClampPosZ, func(at *T) {
		v := FloatRange(0.0, math.SmallestNonzeroFloat64).Draw(at, "pz")
		if v != 0 || math.Signbit(v) {
			at.Fatalf("got %v (signbit=%v), want +0.0", v, math.Signbit(v))
		}
	}, MustExhaust(4), WithEnv(nil))
	spyClampPosZ.requirePass(t)
	if !stClampPosZ.Exhausted || stClampPosZ.Checks != 1 {
		t.Fatalf("inward-clamped [+0.0, +eps] stats = %+v, want Checks=1 Exhausted=true", stClampPosZ)
	}

	// ASSAY_REPLAY post-EOF prefix continuation on FloatRange(..., Uniform()) MUST use real-interval
	// uniform SampleFloatRank (choice_modes.go:517), not rank-uniform SampleU64 (which clusters >99% in |x|<1).
	var contFlush bytes.Buffer
	spyContRec := newSpyTB(t, "TestFloatContinuationRealUniform")
	Check(spyContRec, func(at *T) {
		at.FlushRepro()
		_ = Bool().Draw(at, "b")
	}, WithChecks(1), WithSeed(17), WithEagerOutput(&contFlush), WithEnv(nil))
	spyContRec.requirePass(t)
	contPreTok, ok := extractReplayToken(contFlush.String())
	if !ok {
		t.Fatalf("missing FlushRepro prefix token: %q", contFlush.String())
	}
	spyContRun := newSpyTB(t, "TestFloatContinuationRealUniform")
	far64, far32 := 0, 0
	contFR64 := FloatRange(-100.0, 100.0, Uniform())
	contFR32 := FloatRange[float32](-100.0, 100.0, Uniform())
	Check(spyContRun, func(at *T) {
		for range 60 {
			if math.Abs(contFR64.Draw(at, "cf64")) >= 20.0 {
				far64++
			}
			if math.Abs(float64(contFR32.Draw(at, "cf32"))) >= 20.0 {
				far32++
			}
		}
	}, WithSeed(17), mapEnv(map[string]string{"ASSAY_REPLAY": contPreTok}))
	spyContRun.requirePass(t)
	if far64 < 30 || far32 < 30 {
		t.Fatalf("post-EOF prefix continuation FloatRange(..., Uniform()) collapsed near 0: far64=%d/60 far32=%d/60",
			far64, far32)
	}

	// Zero-option default SmallLen() concentration across String, Bytes, Slice, DepSlice,
	// UniqueSlice, UniqueSliceBy, MapOf, and Subslice, zero-option default FloatRange(-1000, 1000)
	// rank-biased concentration near 0.0, and unsigned Range[uint64] biased default vs Uniform().
	spyZeroOptBias := newSpyTB(t, "TestZeroOptionSmallLenFloatRangeAndUintDistDefaults")
	defSliceSum, defBytesSum, defStrSum := 0, 0, 0
	defDepSum, defUniqSum, defUniqBySum, defMapSum, defSubSum := 0, 0, 0, 0, 0
	nearZero64, nearZero32 := 0, 0
	smallBiasedU64, highUniformU64 := 0, 0
	defSl1000 := Slice(Just(0), 0, 1000)
	defBs1000 := Bytes(0, 1000)
	defSt1000 := String(0, 1000, ASCII())
	defDep200 := DepSlice(func(_ *T, p []int) int { return len(p) }, 0, 200)
	defUniq200 := UniqueSlice(Range(0, 1_000_000, Uniform()), 0, 200)
	defUniqBy200 := UniqueSliceBy(Range(0, 1_000_000, Uniform()), 0, 200, func(v int) int { return v })
	defMap200 := MapOf(Range(0, 1_000_000, Uniform()), Just(1), 0, 200)
	defSub200 := Subslice(base200, 0, 200)
	defBiasedFR64 := FloatRange(-1000.0, 1000.0)
	defBiasedFR32 := FloatRange[float32](-1000.0, 1000.0)
	biasedU64G := Range[uint64](0, 1_000_000)
	uniformU64G := Range[uint64](0, 1_000_000, Uniform())
	Check(spyZeroOptBias, func(at *T) {
		defSliceSum += len(defSl1000.Draw(at, "dsl"))
		defBytesSum += len(defBs1000.Draw(at, "dbs"))
		defStrSum += len(defSt1000.Draw(at, "dst"))
		defDepSum += len(defDep200.Draw(at, "ddep"))
		defUniqSum += len(defUniq200.Draw(at, "duniq"))
		defUniqBySum += len(defUniqBy200.Draw(at, "duby"))
		defMapSum += len(defMap200.Draw(at, "dmap"))
		defSubSum += len(defSub200.Draw(at, "dsub"))
		if math.Abs(defBiasedFR64.Draw(at, "bfr64")) <= 1.0 {
			nearZero64++
		}
		if math.Abs(float64(defBiasedFR32.Draw(at, "bfr32"))) <= 1.0 {
			nearZero32++
		}
		if biasedU64G.Draw(at, "bu64") <= 1024 {
			smallBiasedU64++
		}
		if uniformU64G.Draw(at, "uu64") >= 100_000 {
			highUniformU64++
		}
	}, WithChecks(80), WithSeed(314), WithEnv(nil))
	spyZeroOptBias.requirePass(t)
	if defSliceSum/80 >= 260 || defBytesSum/80 >= 260 || defStrSum/80 >= 260 {
		t.Fatalf("zero-option SmallLen() default drifted to uniform mean on [0,1000]: slice=%d bytes=%d str=%d",
			defSliceSum/80, defBytesSum/80, defStrSum/80)
	}
	if defDepSum/80 >= 68 || defUniqSum/80 >= 68 || defUniqBySum/80 >= 68 || defMapSum/80 >= 68 || defSubSum/80 >= 68 {
		t.Fatalf("zero-option SmallLen() default drifted on collections [0,200]: dep=%d uniq=%d uniqBy=%d map=%d sub=%d",
			defDepSum/80, defUniqSum/80, defUniqBySum/80, defMapSum/80, defSubSum/80)
	}
	if nearZero64 < 20 || nearZero32 < 20 {
		t.Fatalf("zero-option FloatRange(-1000,1000) failed biased near-zero concentration: f64=%d/80 f32=%d/80",
			nearZero64, nearZero32)
	}
	if smallBiasedU64 < 20 || highUniformU64 < 45 {
		t.Fatalf("unsigned Range[uint64] biased/Uniform separation failed: smallBiased=%d/80 highUniform=%d/80",
			smallBiasedU64, highUniformU64)
	}

	// Isolated Float[float32] special-flag checks (<==>), cross-dimension option non-interference
	// when UniformLen()/Uniform() precedes an orthogonal option (Bytes, String, Range, FloatRange),
	// non-Swarm AUTO sampling weights on Sample, OneOf, and Weighted, and DepSlice forked-prefix isolation.
	onlyNaN32G := Float[float32](WithNaN())
	onlyInf32G := Float[float32](WithInf())
	onlySub32G := Float[float32](WithSubnormal())
	var sawNaN32, sawPosInf32, sawNegInf32Iso, sawSub32 bool
	spyF32Flags := newSpyTB(t, "TestFloat32IsolatedSpecialFlags")
	Check(spyF32Flags, func(at *T) {
		fn := onlyNaN32G.Draw(at, "nan32")
		if math.IsInf(float64(fn), 0) || isSub32(fn) {
			at.Fatalf("Float[float32](WithNaN()) leaked Inf/subnormal: %v", fn)
		}
		if math.IsNaN(float64(fn)) {
			sawNaN32 = true
		}
		fi := onlyInf32G.Draw(at, "inf32")
		if math.IsNaN(float64(fi)) || isSub32(fi) {
			at.Fatalf("Float[float32](WithInf()) leaked NaN/subnormal: %v", fi)
		}
		if math.IsInf(float64(fi), 1) {
			sawPosInf32 = true
		} else if math.IsInf(float64(fi), -1) {
			sawNegInf32Iso = true
		}
		fs := onlySub32G.Draw(at, "sub32")
		if math.IsNaN(float64(fs)) || math.IsInf(float64(fs), 0) {
			at.Fatalf("Float[float32](WithSubnormal()) leaked NaN/Inf: %v", fs)
		}
		if isSub32(fs) {
			sawSub32 = true
		}
	}, WithChecks(80), WithSeed(717), WithEnv(nil))
	spyF32Flags.requirePass(t)
	if !sawNaN32 || !sawPosInf32 || !sawNegInf32Iso || !sawSub32 {
		t.Fatalf("Float[float32] isolated special flags missed target class: nan=%v +inf=%v -inf=%v sub=%v",
			sawNaN32, sawPosInf32, sawNegInf32Iso, sawSub32)
	}

	crossBytesG := Bytes(0, 1000, UniformLen(), ByteRange('a', 'z'))
	crossBytesRevG := Bytes(0, 1000, ByteRange('a', 'z'), UniformLen())
	crossStrG := String(0, 1000, UniformLen(), ASCII())
	crossStrRevG := String(0, 1000, ASCII(), UniformLen())
	crossIntG := Range(0, 1_000_000, Uniform(), ShrinkTo(5))
	crossFloatG := FloatRange(-100.0, 100.0, Uniform(), WithSubnormal())
	subOnlyF64A := FloatRange(math.SmallestNonzeroFloat64, math.Float64frombits(10_000), WithSubnormal(), Uniform())
	subOnlyF64B := FloatRange(math.SmallestNonzeroFloat64, math.Float64frombits(10_000), Uniform(), WithSubnormal())
	subOnlyF32A := FloatRange(float32(math.SmallestNonzeroFloat32), math.Float32frombits(10_000), WithSubnormal(), Uniform())
	subOnlyF32B := FloatRange(float32(math.SmallestNonzeroFloat32), math.Float32frombits(10_000), Uniform(), WithSubnormal())
	crossBytesSum, crossBytesRevSum, crossStrSum, crossStrRevSum, crossIntHigh, crossFloatFar := 0, 0, 0, 0, 0, 0
	subUpper64A, subUpper64B, subUpper32A, subUpper32B := 0, 0, 0, 0
	spyCrossOpts := newSpyTB(t, "TestCrossDimensionOptionNonInterference")
	Check(spyCrossOpts, func(at *T) {
		cb := crossBytesG.Draw(at, "cb")
		for _, b := range cb {
			if b < 'a' || b > 'z' {
				at.Fatalf("Bytes ByteRange after UniformLen leaked %d", b)
			}
		}
		crossBytesSum += len(cb)
		cbr := crossBytesRevG.Draw(at, "cbr")
		for _, b := range cbr {
			if b < 'a' || b > 'z' {
				at.Fatalf("Bytes UniformLen after ByteRange leaked %d", b)
			}
		}
		crossBytesRevSum += len(cbr)
		cs := crossStrG.Draw(at, "cs")
		for _, r := range cs {
			if r > 0x7f {
				at.Fatalf("String ASCII after UniformLen leaked %U", r)
			}
		}
		crossStrSum += len(cs)
		csr := crossStrRevG.Draw(at, "csr")
		for _, r := range csr {
			if r > 0x7f {
				at.Fatalf("String UniformLen after ASCII leaked %U", r)
			}
		}
		crossStrRevSum += len(csr)
		if crossIntG.Draw(at, "ci") >= 100_000 {
			crossIntHigh++
		}
		if math.Abs(crossFloatG.Draw(at, "cf")) >= 20.0 {
			crossFloatFar++
		}
		if subOnlyF64A.Draw(at, "sf64a") >= math.Float64frombits(5_000) {
			subUpper64A++
		}
		if subOnlyF64B.Draw(at, "sf64b") >= math.Float64frombits(5_000) {
			subUpper64B++
		}
		if subOnlyF32A.Draw(at, "sf32a") >= math.Float32frombits(5_000) {
			subUpper32A++
		}
		if subOnlyF32B.Draw(at, "sf32b") >= math.Float32frombits(5_000) {
			subUpper32B++
		}
	}, WithChecks(80), WithSeed(628), WithEnv(nil))
	spyCrossOpts.requirePass(t)
	if crossBytesSum/80 < 350 || crossBytesRevSum/80 < 350 || crossStrSum/80 < 350 || crossStrRevSum/80 < 350 || crossIntHigh < 45 || crossFloatFar < 40 {
		t.Fatalf("cross-dimension option clobbered earlier option: bytes=(%d,%d) str=(%d,%d) intHigh=%d/80 floatFar=%d/80",
			crossBytesSum/80, crossBytesRevSum/80, crossStrSum/80, crossStrRevSum/80, crossIntHigh, crossFloatFar)
	}
	if subUpper64A < 20 || subUpper64B < 20 || subUpper32A < 20 || subUpper32B < 20 {
		t.Fatalf("subnormal-only FloatRange WithSubnormal/Uniform cross-order failed uniformity: f64=(%d,%d)/80 f32=(%d,%d)/80",
			subUpper64A, subUpper64B, subUpper32A, subUpper32B)
	}
	spyCrossIntRev := newSpyTB(t, "TestCrossDimensionRangeShrinkToBeforeUniform")
	AssertShrinks(spyCrossIntRev,
		Range(0, 1_000, ShrinkTo(500), Uniform()),
		func(v int) bool { return v <= 400 },
		func(v int) bool { return v == 400 },
		WithChecks(60), WithSeed(11), WithEnv(nil),
	)
	spyCrossIntRev.requirePass(t)

	// UniformLen() -> SmallLen() last-wins override on Bytes and String, plus ByteRange -> ByteAlphabet last-wins on Bytes.
	overSmallBytesG := Bytes(0, 1000, UniformLen(), SmallLen(), ByteRange('a', 'z'), ByteAlphabet([]byte{'1', '2'}))
	overSmallStrG := String(0, 1000, UniformLen(), SmallLen(), ASCII())
	overSmallBytesSum, overSmallStrSum := 0, 0
	spyOverSmall := newSpyTB(t, "TestBytesStringSmallLenAndByteAlphabetLastWins")
	Check(spyOverSmall, func(at *T) {
		ob := overSmallBytesG.Draw(at, "ob")
		for _, b := range ob {
			if b != '1' && b != '2' {
				at.Fatalf("ByteAlphabet failed to override ByteRange: %q", b)
			}
		}
		overSmallBytesSum += len(ob)
		overSmallStrSum += len(overSmallStrG.Draw(at, "os"))
	}, WithChecks(80), WithSeed(919), WithEnv(nil))
	spyOverSmall.requirePass(t)
	if overSmallBytesSum/80 >= 260 || overSmallStrSum/80 >= 260 {
		t.Fatalf("SmallLen() failed to override UniformLen() on Bytes/String: bytes=%d str=%d",
			overSmallBytesSum/80, overSmallStrSum/80)
	}

	armWithTail := func(id int) *Gen[int] {
		return Map(Int[uint64](Uniform()), func(uint64) int { return id })
	}
	sample4G := Sample(0, 1, 2, 3)
	tailU64G := Int[uint64](Uniform())
	oneOf4G := OneOf(armWithTail(0), armWithTail(1), armWithTail(2), armWithTail(3))
	weighted19G := Weighted(Alt(1, armWithTail(0)), Alt(9, armWithTail(1)))
	var sampleCounts, oneOfCounts [4]int
	weightedHeavyHits := 0
	spyChoiceWeights := newSpyTB(t, "TestSampleOneOfWeightedAutoEmpiricalWeights")
	Check(spyChoiceWeights, func(at *T) {
		sIdx := sample4G.Draw(at, "s4")
		_ = tailU64G.Draw(at, "tail")
		sampleCounts[sIdx]++
		oneOfCounts[oneOf4G.Draw(at, "o4")]++
		if weighted19G.Draw(at, "w19") == 1 {
			weightedHeavyHits++
		}
	}, WithChecks(300), WithSeed(808), WithEnv(nil))
	spyChoiceWeights.requirePass(t)
	for arm := range 4 {
		if sampleCounts[arm] < 45 || sampleCounts[arm] > 105 || oneOfCounts[arm] < 45 || oneOfCounts[arm] > 105 {
			t.Fatalf("Sample/OneOf uniform arm %d skewed across 300 checks: sample=%v oneOf=%v",
				arm, sampleCounts, oneOfCounts)
		}
	}
	if weightedHeavyHits < 230 || weightedHeavyHits > 292 {
		t.Fatalf("Weighted(1, 9) arm-1 hit %d/300 times, want ~270", weightedHeavyHits)
	}

	spyDepFork := newSpyTB(t, "TestDepSlicePrefixForkIsolation")
	Check(spyDepFork, func(at *T) {
		var forked [][]int
		xs := DepSlice(func(_ *T, prefix []int) int {
			forked = append(forked, append(prefix, -777))
			return len(prefix) + 10
		}, 3, 3).Draw(at, "dep_fork")
		if len(xs) != 3 || xs[0] != 10 || xs[1] != 11 || xs[2] != 12 {
			at.Fatalf("DepSlice drew %v, want [10 11 12]", xs)
		}
		if forked[0][0] != -777 || forked[1][1] != -777 || forked[2][2] != -777 {
			at.Fatalf("DepSlice append to prefix aliased backing array: forked=%v", forked)
		}
	}, WithChecks(1), WithEnv(nil))
	spyDepFork.requirePass(t)

	// Per-*Gen-instance Swarm mask isolation: distinct Sample, OneOf, and Weighted instances of equal
	// arity drawn inside the same trial MUST receive independent per-instance Swarm masks (REQ-eng-swarm).
	swSampA, swSampB := Sample(0, 1), Sample(0, 1)
	swOneA, swOneB := OneOf(armWithTail(0), armWithTail(1)), OneOf(armWithTail(0), armWithTail(1))
	swWgtA, swWgtB := Weighted(Alt(1, armWithTail(0)), Alt(1, armWithTail(1))), Weighted(Alt(1, armWithTail(0)), Alt(1, armWithTail(1)))
	sawDisjointSamp, sawDisjointOne, sawDisjointWgt := false, false, false
	spySwarmIso := newSpyTB(t, "TestPerInstanceSwarmMaskIsolation")
	Check(spySwarmIso, func(at *T) {
		var maskSA, maskSB, maskOA, maskOB, maskWA, maskWB int
		for range 16 {
			maskSA |= 1 << swSampA.Draw(at, "sa")
			_ = tailU64G.Draw(at, "tsa")
			maskSB |= 1 << swSampB.Draw(at, "sb")
			_ = tailU64G.Draw(at, "tsb")
			maskOA |= 1 << swOneA.Draw(at, "oa")
			maskOB |= 1 << swOneB.Draw(at, "ob")
			maskWA |= 1 << swWgtA.Draw(at, "wa")
			maskWB |= 1 << swWgtB.Draw(at, "wb")
		}
		if (maskSA == 1 && maskSB == 2) || (maskSA == 2 && maskSB == 1) {
			sawDisjointSamp = true
		}
		if (maskOA == 1 && maskOB == 2) || (maskOA == 2 && maskOB == 1) {
			sawDisjointOne = true
		}
		if (maskWA == 1 && maskWB == 2) || (maskWA == 2 && maskWB == 1) {
			sawDisjointWgt = true
		}
	}, WithChecks(120), WithSeed(4242), WithSwarm(), WithEnv(nil))
	spySwarmIso.requirePass(t)
	if !sawDisjointSamp || !sawDisjointOne || !sawDisjointWgt {
		t.Fatalf("distinct *Gen instances shared per-trial Swarm masks: sample=%v oneOf=%v weighted=%v",
			sawDisjointSamp, sawDisjointOne, sawDisjointWgt)
	}

	// Concurrent first-draw resolution on an unresolved Deferred instance MUST block competing
	// callers inside sync.Once until fn() finishes (never panicking with nil *Gen or double-calling fn).
	var defInitCalls atomic.Int32
	enteredOnce := make(chan struct{})
	releaseOnce := make(chan struct{})
	freshConcurrentDef := Deferred(func() *Gen[int] {
		if defInitCalls.Add(1) == 1 {
			close(enteredOnce)
			<-releaseOnce
		}
		return Just(77)
	})
	g1Done := make(chan struct{})
	spyConcDef1 := newSpyTB(t, "TestConcurrentUnresolvedDeferred1")
	go func() {
		defer close(g1Done)
		Check(spyConcDef1, func(at *T) {
			if got := freshConcurrentDef.Draw(at, "cd1"); got != 77 {
				at.Fatalf("got %d, want 77", got)
			}
		}, WithChecks(1), WithEnv(nil))
	}()
	<-enteredOnce

	g2Entering := make(chan struct{})
	g2Done := make(chan struct{})
	spyConcDef2 := newSpyTB(t, "TestConcurrentUnresolvedDeferred2")
	go func() {
		defer close(g2Done)
		Check(spyConcDef2, func(at *T) {
			close(g2Entering)
			if got := freshConcurrentDef.Draw(at, "cd2"); got != 77 {
				at.Fatalf("got %d, want 77", got)
			}
		}, WithChecks(1), WithEnv(nil))
	}()
	<-g2Entering
	for range 64 {
		runtime.Gosched()
	}
	close(releaseOnce)
	<-g1Done
	<-g2Done
	spyConcDef1.requirePass(t)
	spyConcDef2.requirePass(t)
	if calls := defInitCalls.Load(); calls != 1 {
		t.Fatalf("unresolved concurrent Deferred invoked fn() %d times, want exact 1", calls)
	}

	// Back-to-back Perm draws inside a single MapOf element span (no intermediate SpanDraw wrapper)
	// must assign distinct PermMeta group IDs via nextPermGroup() so Pass 2's direct-identity probe
	// collapses the first Perm to identity in 1 shrink trial without zeroing the second Perm.
	toArr5 := func(xs []int) [5]int { return [5]int{xs[0], xs[1], xs[2], xs[3], xs[4]} }
	backToBackMapPerm := MapOf(
		Map(Perm([]int{1, 2, 3, 4, 5}), toArr5),
		Perm([]int{10, 20, 30, 40, 50}),
		1, 1,
	)
	spyAdjPerm1 := newSpyTB(t, "TestBackToBackPermDistinctGroupSingleTrialIdentity")
	AssertShrinks(spyAdjPerm1,
		backToBackMapPerm,
		func(m map[[5]int][]int) bool {
			for _, v := range m {
				return v[0] > v[1]
			}
			return false
		},
		func(m map[[5]int][]int) bool {
			for k, v := range m {
				return k == [5]int{1, 2, 3, 4, 5} && v[0] > v[1]
			}
			return false
		},
		WithChecks(60), WithSeed(19), WithShrinkTrials(1), WithEnv(nil),
	)
	spyAdjPerm1.requirePass(t)

	spyAdjPermFull := newSpyTB(t, "TestBackToBackPermInsideMapOfElementSpanFull")
	AssertShrinks(spyAdjPermFull,
		backToBackMapPerm,
		func(m map[[5]int][]int) bool {
			for k, v := range m {
				return k[0] > k[1] && v[1] > v[2]
			}
			return false
		},
		func(m map[[5]int][]int) bool {
			for k, v := range m {
				return k == [5]int{2, 1, 3, 4, 5} && len(v) == 5 && v[0] == 10 && v[1] == 30 && v[2] == 20 && v[3] == 40 && v[4] == 50
			}
			return false
		},
		WithChecks(60), WithSeed(19), WithEnv(nil),
	)
	spyAdjPermFull.requirePass(t)
}
