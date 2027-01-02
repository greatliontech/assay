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
	"slices"
	"strconv"
	"strings"
	"sync"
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

	// Exact synchronized diagonal boundary phase cap = checks / 4:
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
	armGen := Weighted(
		Alt(1, Custom(func(at *T) string {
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
			_ = Sample[uint64](0).draw(at)
			_ = testPermDigitsGen(1).draw(at)
			_ = Slice(testIntGen(0, 5, 0), 0, 0).draw(at)
			bs := testBytesGen(1, 1, &abB).draw(at)
			rn := testRuneGen(&xyR).draw(at)
			return fmt.Sprintf("0:%s:%c", bs, rn)
		})),
		Alt(1, Custom(func(at *T) string {
			// Arm 1: Runes(1,1,"xy") x Uint(10,11) -> 2 x 2 = 4 leaves
			rs := testRunesGen(1, 1, &xyR).draw(at)
			u := testUintGen(10, 11).draw(at)
			return fmt.Sprintf("1:%s:%d", rs, u)
		})),
		Alt(1, Custom(func(at *T) string {
			// Arm 2: Perm(3) -> 3! = 6 leaves
			ds := testPermDigitsGen(3).draw(at)
			return fmt.Sprintf("2:%v", ds)
		})),
	)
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
			at.chooseChoice([]uint32{0, 5, 0}, nil, nil, false) != 1 ||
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

	// 3. Four-mode Filter soundness and ChoiceTree interaction models (see
	//    TestFilterRollbackPreservationDiscardTaintAndDriverSeamModels for the full multi-mode Filter matrix):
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
	sample6 := Sample[uint64](0, 1, 2, 3, 4, 5)
	stSwarm := Check(spySwarm, func(at *T) {
		idx := sample6.Draw(at, "idx")
		seenSwarm[idx]++
	}, WithSwarm(), WithChecks(50), WithSeed(19), WithEnv(nil))
	if spySwarm.Failed() || !stSwarm.Exhausted || stSwarm.Checks != 6 || len(seenSwarm) != 6 {
		t.Fatalf("Swarm finite exhaustion fallback failed: stats=%+v seen=%v err=%s",
			stSwarm, seenSwarm, spySwarm.joinedErrors())
	}

	sample8 := Sample[uint64](0, 1, 2, 3, 4, 5, 6, 7)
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
		// Diagonal boundary trials hit pop==1 ([k,...,k]) and off-diagonal boundary trials hit pop==8.
		// Non-Swarm random 24-draw trials hit pop==2 with probability ~1e-13, whereas 2-arm Swarm masks hit pop==2 (~11%/trial).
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

	// 5. Recursion frame depth 4..16 linear bias and frame-17 (16 expansions) deterministic forcing inside SpanRecursive (with Swarm active!).
	var recTreeGen *Gen[int]
	recInst := &swarmInst{}
	recTreeGen = Custom(func(at *T) int {
		at.pushSpan(ir.SpanRecursive, "Node", shrink.RecursiveMeta(0x11))
		// Arm 0 is terminal leaf (depth 1) and Arm 1 recurses with huge weight 1000 so frame depth 17 MUST force Arm 0!
		arm := at.chooseChoice([]uint32{1, 1000}, nil, recInst, true)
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
	spyRec := newSpyTB(t, "TestRecDepth17")
	maxDepthSeen := 0
	Check(spyRec, func(at *T) {
		d := recTreeGen.Draw(at, "tree")
		if d > maxDepthSeen {
			maxDepthSeen = d
		}
		if d == 17 {
			choices := 0
			for _, ev := range at.tape.Events {
				if ev.Kind == ir.EvChoice {
					choices++
				}
			}
			if choices != 16 {
				at.Fatalf("depth-17 forced recursion recorded %d Choice events, want exact 16 (zero Choice at frame 17)", choices)
			}
		}
		if d > 17 {
			at.Fatalf("recursion exceeded frame depth 17: got %d", d)
		}
	}, WithSwarm(), WithChecks(25), WithSeed(55), WithEnv(nil))
	if spyRec.Failed() || maxDepthSeen != 17 {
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
			inner.filterRetry(discardOrigin{reason: "outer", taintID: "outer"}, func() bool {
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
		at.filterRetry(discardOrigin{reason: "span-hint", taintID: "span-hint"}, func() bool {
			arm := at.chooseChoice([]uint32{1, 1}, nil, nil, false)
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
		sibArm := at.chooseChoice([]uint32{1, 1}, nil, nil, false)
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
	sawAdaptiveNoop := false
	sawFlakyNoop := false
	Check(spyLazy, func(at *T) {
		if at.mode == modeAdaptiveReplay || at.mode == modeStrictReplay {
			if allocs := testing.AllocsPerRun(20, func() {
				at.RequireReached("shrink_flaky_noop_a", "shrink_flaky_noop_b")
			}); allocs != 0 || len(at.trialReqReached) != 0 {
				at.Fatalf("mode=%d RequireReached allocs=%.2f len=%d, want 0/0", at.mode, allocs, len(at.trialReqReached))
			}
			if at.mode == modeAdaptiveReplay {
				sawAdaptiveNoop = true
			} else {
				sawFlakyNoop = true
			}
		} else {
			at.RequireReached("search_prologue_gate")
		}
		at.Log("buffered log line")
		at.OnFailure(func() string { return "custom-on-failure" })
		at.OnFailure(func() string { panic("callback-panic-captured") })
		got := countedGen.Draw(at, "") // unlabeled depth-0 -> "draw #0 = ..."
		if got.v >= 15 {
			at.Fail()
		}
	}, WithChecks(50), WithSeed(9), WithShrinkTrials(40), WithEnv(nil))
	if !sawAdaptiveNoop || !sawFlakyNoop {
		t.Fatalf("did not observe shrink/flaky-replay prologue no-op: adaptive=%v flaky=%v", sawAdaptiveNoop, sawFlakyNoop)
	}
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
			_ = ir.ByteRangeAlphabet('z', 'a') // Site 1: panics inside internal/ir and must shrink to 20
		}
		if x >= 5 {
			_ = ir.ByteRangeAlphabet('y', 'b') // Site 2: distinct user site that must NOT hijack shrink to 5!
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
				_ = Custom(func(inner *T) int64 {
					if x == 10 {
						inner.Fatalf("minimal-mid-draw-abort")
					}
					return 0
				}).Draw(at, "unclosed_tail")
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
	msgP2C := spyP2C.requireFail(t, spyFailProperty, "failed on check #", "shrunk in ", ", seed=7)", "bad-p2c=10", "ASSAY_REPLAY=")
	if strings.Contains(msgP2C, ";") {
		t.Fatalf("non-replay failure rendered semicolon:\n%s", msgP2C)
	}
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

	// 10. Passing trial buffers Logf and Output().Write without leaking into outerTB,
	//     WithShrinkTrials(0) runs strictly 1 verification replay (2 total invocations) and renders Fail(),
	//     non-inlined (*T).Helper() skips helper line on displaySite, and >=11-arm SpanBranch tags use base-10.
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
				a := inner.chooseChoice(elevenWeights, nil, nil, false)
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
	callerLabels := []string{"once", "half"}
	variadicReqOpt := RequireReached(callerLabels...)
	callerLabels[0] = "mutated_after_construction"
	stCov := Check(spyCovExact, func(at *T) {
		at.RequireReached("trial_prologue_a", "trial_prologue_b")
		_ = testIntGen(0, 1000, 0).Draw(at, "x")
		covTrial++
		at.Classify("once", covTrial == 1)
		at.Classify("half", covTrial <= 5)
		at.Classify("trial_prologue_a", covTrial == 2)
		at.Classify("trial_prologue_b", covTrial == 3)
	}, WithChecks(10), variadicReqOpt, RequireCoverage("half", 50.0), WithEnv(nil))
	spyCovExact.requirePass(t)
	if stCov.Labels["once"] != 1 || stCov.Labels["half"] != 5 ||
		stCov.Labels["trial_prologue_a"] != 1 || stCov.Labels["trial_prologue_b"] != 1 {
		t.Fatalf("exact boundary coverage labels=%+v", stCov.Labels)
	}

	// Discarded trials must never commit (*T).RequireReached gates into post-search coverage checks.
	spyDiscReq := newSpyTB(t, "TestDiscardedTrialDoesNotCommitRequireReached")
	discReqSeq := 0
	stDiscReq := Check(spyDiscReq, func(at *T) {
		discReqSeq++
		if discReqSeq == 1 {
			at.RequireReached("discard_only_unreached_gate")
		} else {
			at.RequireReached("passing_reached_gate")
		}
		_ = testIntGen(0, 100, 0).Draw(at, "x")
		if discReqSeq == 1 {
			at.Discard("drop-first-trial")
		}
		at.Event("passing_reached_gate")
	}, WithChecks(4), WithEnv(nil))
	spyDiscReq.requirePass(t)
	if stDiscReq.Checks != 4 || stDiscReq.Discards != 1 || stDiscReq.Labels["passing_reached_gate"] != 4 {
		t.Fatalf("discarded trial RequireReached isolation mismatch: %+v", stDiscReq)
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
		!strings.Contains(spyRand.joinedErrors(), "\" go test github.com/greatliontech/assay -run '^TestRand$/^Sub\\.1$'") ||
		!strings.Contains(eagerBuf.String(), "\" go test github.com/greatliontech/assay -run '^TestRand$/^Sub\\.1$'") {
		t.Fatalf("random failure or FlushRepro missing ASSAY_SEED, package import path, or anchored -run flag:\nerr=%s\neager=%s",
			spyRand.joinedErrors(), eagerBuf.String())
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
		if allocs := testing.AllocsPerRun(100, func() {
			at.RequireReached("trial_replay_skipped_gate", "trial_replay_skipped_gate_2")
		}); allocs != 0 || len(at.trialReqReached) != 0 {
			at.Fatalf("ASSAY_REPLAY prologue RequireReached allocs=%.2f len=%d, want 0/0", allocs, len(at.trialReqReached))
		}
		_ = testBoolGen(0.5).Draw(at, "b")
		_ = testIntGen(-20, 20, 0).Draw(at, "i")
		_ = Range[int64](-20, 20, Uniform()).Draw(at, "iu")
		_ = testUintGen(0, 20).Draw(at, "u")
		_ = Range[uint64](0, 20, Uniform()).Draw(at, "uu")
		_ = testFloat32Gen(0, loF32, hiF32, choicetree.DistBiased).Draw(at, "f32")
		_ = testFloat32Gen(0, loF32, hiF32, choicetree.DistUniform).Draw(at, "f32u")
		_ = testFloat64Gen(0, loF64, hiF64, choicetree.DistBiased).Draw(at, "f64")
		_ = testFloat64Gen(0, loF64, hiF64, choicetree.DistUniform).Draw(at, "f64u")
		for range 3 {
			at.pushSpan(ir.SpanRecursive, "D3", shrink.EventMeta{})
		}
		for range 200 {
			if at.chooseChoice([]uint32{1, 10000}, nil, nil, true) == 0 {
				arm0AtDepth3++
			}
		}
		at.pushSpan(ir.SpanRecursive, "D4", shrink.EventMeta{})
		for range 200 {
			if at.chooseChoice([]uint32{1, 10000}, nil, nil, true) == 0 {
				arm0AtDepth4++
			}
		}
		_ = Weighted(
			Alt(0, testIntGen(0, 0, 0)),
			Alt(2, testIntGen(3, 4, 3)),
			Alt(3, testIntGen(5, 6, 5)),
		).Draw(at, "br")
		for range 4 {
			at.popSpan()
		}
		// Verify sampleWeightedContinuation applies linear termination bias starting at recDepth == 4 up to 15:
		// weights [1, 1000] pick arm 0 with probability <0.1% at depth 0..3, ~7.7% at depth 4, and >92% at depth 15!
		for range 15 {
			at.pushSpan(ir.SpanRecursive, "Deep", shrink.EventMeta{})
		}
		for range 20 {
			if at.chooseChoice([]uint32{1, 1000}, nil, nil, true) == 0 {
				arm0AtDepth15++
			}
		}
		for range 15 {
			at.popSpan()
		}
		_ = testBytesGen(1, 3, &abAlpha).Draw(at, "bs")
		_ = testRunesGen(1, 3, &rnAlpha).Draw(at, "rs")
		_ = testRuneGen(&rnAlpha).Draw(at, "rn")
		_ = Slice(testIntGen(0, 5, 0), 1, 3).Draw(at, "sl")
		contDrvSite := "cont_drv:1"
		_ = Custom(func(inner *T) int64 {
			contFilterAttempts++
			p := inner.noteDriverPhase(contDrvSite, nil, 3)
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
	}, WithSeed(424242), MustExhaust(10), WithMinChecks(50),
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
		p := at.noteDriverPhase("cont_disc_drv:1", nil, 3)
		at.noteDriverStepExecuted(p, "discarded_replay_op")
		at.noteDriverOpIneligible(p, "discarded_replay_inelig")
		at.noteDriverEarlyStop(p)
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
		p := at.noteDriverPhase(sharedDrvSite, nil, 2)
		if v%2 == 1 {
			at.Event("discard_only_label")
			at.noteDriverStepExecuted(p, "discard_op")
			at.noteDriverOpIneligible(p, "discard_inelig")
			at.noteDriverEarlyStop(p)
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

	// Default seed derivation includes propFuncName (Check) and faultFuncName (AssertShrinks):
	// distinct prop/fault functions invoked from the SAME caller frame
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
		// Last-wins ShrinkTo(7) overrides ShrinkTo(2), and Uniform() overrides biased.
		_ = Range(0, 10, ShrinkTo(2), Uniform(), ShrinkTo(7)).Draw(at, "i")
		// Last-wins ByteRange('x','y') overrides ByteAlphabet, and UniformLen overrides SmallLen/BoundaryLen.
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

	//    - Subslice([0..9], 3, 3): C(10,3)=120 combinations where each element 0..9 has exact inclusion probability 3/10 = 30%.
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

	// PermSlice([0..4], 2, 2): exact P(5,2)=20 ordered pairs without replacement in MustExhaust,
	// balanced first-element and last-element frequencies in AUTO mode on PermSlice([0..7], 3, 3),
	// and shrinking toward items[:min] on min > 0 and ordered inversions.
	spyPSExhaust := newSpyTB(t, "TestPermSliceUniformOrderedPairs")
	var psPos0, psPos1 [5]int
	seenPSPairs := make(map[[2]int]bool, 20)
	ps52 := PermSlice([]int{0, 1, 2, 3, 4}, 2, 2)
	stPS52 := Check(spyPSExhaust, func(at *T) {
		xs := ps52.Draw(at, "ps")
		psPos0[xs[0]]++
		psPos1[xs[1]]++
		seenPSPairs[[2]int{xs[0], xs[1]}] = true
	}, MustExhaust(20), WithEnv(nil))
	spyPSExhaust.requirePass(t)
	if stPS52.Checks != 20 || len(seenPSPairs) != 20 {
		t.Fatalf("PermSlice(5,2,2) exhausted Checks=%d distinct=%d, want 20/20", stPS52.Checks, len(seenPSPairs))
	}
	for elem := range 5 {
		if psPos0[elem] != 4 || psPos1[elem] != 4 {
			t.Fatalf("PermSlice(5,2,2) element %d slot counts=(%d,%d), want (4,4)", elem, psPos0[elem], psPos1[elem])
		}
	}

	spyPSAuto := newSpyTB(t, "TestPermSliceAutoModeAntiCollapse")
	var psAutoFirst, psAutoLast [8]int
	ps83 := PermSlice([]int{0, 1, 2, 3, 4, 5, 6, 7}, 3, 3)
	Check(spyPSAuto, func(at *T) {
		xs := ps83.Draw(at, "ps83")
		psAutoFirst[xs[0]]++
		psAutoLast[xs[2]]++
	}, WithChecks(400), WithSeed(202), WithEnv(nil))
	spyPSAuto.requirePass(t)
	for elem := range 8 {
		if psAutoFirst[elem] < 20 || psAutoFirst[elem] > 85 || psAutoLast[elem] < 20 || psAutoLast[elem] > 85 {
			t.Fatalf("PermSlice(8,3,3) slot distribution skewed at %d: first=%v last=%v", elem, psAutoFirst, psAutoLast)
		}
	}

	spyPSShrinkMin := newSpyTB(t, "TestPermSliceShrinksTowardPrefixMin")
	AssertShrinks(spyPSShrinkMin,
		PermSlice([]int{10, 20, 30, 40, 50}, 2, 4, UniformLen()),
		func(xs []int) bool { return slices.Contains(xs, 40) },
		func(xs []int) bool { return slices.Equal(xs, []int{10, 40}) },
		WithChecks(80), WithSeed(11), WithEnv(nil),
	)
	spyPSShrinkMin.requirePass(t)

	spyPSShrinkInv := newSpyTB(t, "TestPermSliceShrinksOrderedInversion")
	AssertShrinks(spyPSShrinkInv,
		PermSlice([]int{10, 20, 30, 40, 50}, 2, 4, UniformLen()),
		func(xs []int) bool {
			i40 := slices.Index(xs, 40)
			i30 := slices.Index(xs, 30)
			return i40 >= 0 && i30 >= 0 && i40 < i30
		},
		func(xs []int) bool { return slices.Equal(xs, []int{40, 30}) },
		WithChecks(120), WithSeed(19), WithEnv(nil),
	)
	spyPSShrinkInv.requirePass(t)

	// Irreducible partial PermSlice([0..4], 2, 2) (k = 2 < n - 1 = 4) records permGroup == 0 on its
	// Lehmer digits and is excluded from coupled integer and paired-delta passes so full-Perm
	// clamping never fires while trailing sibling Range(0, 100) shrinks to 0 in the coarse sweep.
	for _, tc := range []struct {
		budget     int
		wantTrials int
	}{
		{5, 5},
		{35, 9},
	} {
		spyPSNoPermGroup := newSpyTB(t, "TestPermSlicePartialZeroPermGroupNoFullPermClamping")
		var firstFailTail int = -1
		stPSNoPermGroup := Check(spyPSNoPermGroup, func(at *T) {
			xs := ps52.Draw(at, "ps")
			tail := Range(0, 100).Draw(at, "tail")
			if xs[0] == 3 && xs[1] == 4 && tail >= 0 {
				if firstFailTail < 0 {
					firstFailTail = tail
				}
				at.Fatal("partial-permslice-tail-fail")
			}
		}, WithChecks(120), WithSeed(7), WithShrinkTrials(tc.budget), WithEnv(nil))
		spyPSNoPermGroup.requireFail(t, spyFailProperty,
			"partial-permslice-tail-fail",
			"draw ps = []int{3, 4}",
			"draw tail = 0",
		)
		if firstFailTail <= 0 || stPSNoPermGroup.ShrinkTrials != tc.wantTrials {
			t.Fatalf("PermSlice(5,2,2) budget=%d firstFailTail=%d ShrinkTrials=%d, want firstFailTail>0 and ShrinkTrials=%d",
				tc.budget, firstFailTail, stPSNoPermGroup.ShrinkTrials, tc.wantTrials)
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
	advPool := make(map[rune]bool, ir.AdversarialRuneCount)
	for i := range ir.AdversarialRuneCount {
		advPool[ir.AdversarialRuneAt(i)] = true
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
	//    lowest-arm guarantee + mutual Deferred recursion 16-expansion (17-frame) forcing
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
	// still keep its lowest-index positive base arm enabled inside SpanRecursive!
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

	// Mutual recursion A -> B -> A bounded at 16 recursive expansions (17 enclosing SpanRecursive frames)!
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
	spyMutual := newSpyTB(t, "TestMutualDeferredDepth17Frames")
	maxMutualDepth := 0
	Check(spyMutual, func(at *T) {
		d := mutualA.Draw(at, "mutual")
		if d > maxMutualDepth {
			maxMutualDepth = d
		}
		if d > 17 {
			at.Fatalf("mutual Deferred recursion exceeded 17 frames: %d", d)
		}
	}, WithChecks(25), WithSeed(19), WithSwarm(), WithEnv(nil))
	spyMutual.requirePass(t)
	if maxMutualDepth != 17 {
		t.Fatalf("mutual Deferred max frames = %d, want exact 17", maxMutualDepth)
	}

	// Sample inside SpanRecursive strictly at frame depth >= 17 remains a terminal leaf choice
	// (emitting EvChoice and exhausting all values without recursion-depth forcing)!
	deep17Sample := Sample("L", "R")
	for range 17 {
		inner := deep17Sample
		deep17Sample = Deferred(func() *Gen[string] { return inner })
	}
	spyD17Sample := newSpyTB(t, "TestDepth17SampleLeafNoForcing")
	seenD17Sample := make(map[string]bool)
	stD17Sample := Check(spyD17Sample, func(at *T) {
		seenD17Sample[deep17Sample.Draw(at, "d17s")] = true
	}, MustExhaust(4), WithEnv(nil))
	spyD17Sample.requirePass(t)
	if stD17Sample.Checks != 2 || !seenD17Sample["L"] || !seenD17Sample["R"] {
		t.Fatalf("Sample at exact recursion frame depth 17 forced arm instead of exhausting 2 leaf values: checks=%d seen=%v",
			stD17Sample.Checks, seenD17Sample)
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

	// Multi-arm Weighted complexity-invariant shrinking across 2 <-> 1 dynamic positive-weight arms:
	// transitioning between 2 positive-weight arms and 1 positive-weight arm preserves SpanBranch("1")
	// and its inner Range(100, 150) draw without logical complexity regression in either direction!
	spyW2To1 := newSpyTB(t, "TestWeightedDynamicTwoToOnePosArmShrink")
	var minEnable0 bool
	var minW2To1Val int
	sawTwoPosInit := false
	Check(spyW2To1, func(at *T) {
		enable0 := Bool().Draw(at, "enable0")
		w0 := uint32(0)
		if enable0 {
			w0 = 1
		}
		v := Weighted(Alt(w0, Range(0, 10)), Alt(10, Range(100, 150))).Draw(at, "v")
		if enable0 && v > 123 {
			sawTwoPosInit = true
		}
		if sawTwoPosInit && v >= 123 {
			minEnable0 = enable0
			minW2To1Val = v
			at.Error("weighted-2to1-fault")
		}
	}, WithChecks(80), WithSeed(31), WithEnv(nil))
	spyW2To1.requireFail(t, spyFailProperty, "weighted-2to1-fault")
	if !sawTwoPosInit || minEnable0 || minW2To1Val != 123 {
		t.Fatalf("Weighted 2->1 dynamic pos-arm shrink got (init=%v, enable0=%v, v=%d), want (true, false, 123)",
			sawTwoPosInit, minEnable0, minW2To1Val)
	}

	spyW1To2 := newSpyTB(t, "TestWeightedDynamicOneToTwoPosArmShrink")
	var minSolo1 bool
	var minW1To2Val int
	sawOnePosInit := false
	Check(spyW1To2, func(at *T) {
		solo1 := Bool().Draw(at, "solo1")
		w0 := uint32(1)
		if solo1 {
			w0 = 0
		}
		v := Weighted(Alt(w0, Range(0, 10)), Alt(10, Range(100, 150))).Draw(at, "v")
		if solo1 && v > 123 {
			sawOnePosInit = true
		}
		if sawOnePosInit && v >= 123 {
			minSolo1 = solo1
			minW1To2Val = v
			at.Error("weighted-1to2-fault")
		}
	}, WithChecks(80), WithSeed(37), WithEnv(nil))
	spyW1To2.requireFail(t, spyFailProperty, "weighted-1to2-fault")
	if !sawOnePosInit || minSolo1 || minW1To2Val != 123 {
		t.Fatalf("Weighted 1->2 dynamic pos-arm shrink got (init=%v, solo1=%v, v=%d), want (true, false, 123)",
			sawOnePosInit, minSolo1, minW1To2Val)
	}

	// 6. Default domains (zero-option Rune/String/Bytes & last-wins UTF8 after ASCII, ASCII 'a' shrink target),
	//    isolated Float special flags (<==>) & zero-option Float/FloatRange non-subnormal finiteness + inward clamping,
	//    SmallLen override + BoundaryLen concentration + LenOption forwarding across DepSlice/UniqueSlice/UniqueSliceBy/MapOf/Subslice/PermSlice,
	//    Bool vs Chance Bernoulli rates, and ASSAY_REPLAY post-EOF continuation SampleFloatRank uniformity.
	spyDefaults := newSpyTB(t, "TestGeneratorDefaultsIsolatedFlagsAndOverrides")
	sawHighByte, sawZeroByte := false, false
	sawDefRuneNonASCII, sawDefStrSupp, sawUTF8OverrideNonASCII, sawUTF8OverrideSupp := false, false, false, false
	smallOverrideSum, boundaryExactHits := 0, 0
	depLenSum, uniqLenSum, uniqByLenSum, mapLenSum, subLenSum, psLenSum := 0, 0, 0, 0, 0, 0
	psBoundaryHits, psSmallOverSum := 0, 0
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
	psU := PermSlice(base200, 0, 200, UniformLen())
	psB := PermSlice(base200, 0, 200, BoundaryLen())
	psSmOver := PermSlice(base200, 0, 200, UniformLen(), SmallLen())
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
		psLenSum += len(psU.Draw(at, "psu"))
		psSmallOverSum += len(psSmOver.Draw(at, "pssm"))
		if pbl := len(psB.Draw(at, "psb")); pbl == 0 || pbl == 1 || pbl == 100 || pbl == 199 || pbl == 200 {
			psBoundaryHits++
		}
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
	if depLenSum/80 < 70 || uniqLenSum/80 < 35 || uniqByLenSum/80 < 35 || mapLenSum/80 < 35 || subLenSum/80 < 70 || psLenSum/80 < 70 {
		t.Fatalf("UniformLen forwarding broken on collection/subslice/permslice: dep=%d uniq=%d uniqBy=%d map=%d sub=%d ps=%d",
			depLenSum/80, uniqLenSum/80, uniqByLenSum/80, mapLenSum/80, subLenSum/80, psLenSum/80)
	}
	if psBoundaryHits < 45 || psSmallOverSum/80 >= 68 {
		t.Fatalf("PermSlice BoundaryLen/SmallLen override mismatch: boundaryHits=%d/80 smallMean=%d",
			psBoundaryHits, psSmallOverSum/80)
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

	// Inward-clamped subnormal-zero FloatRange singletons without WithSubnormal():
	// [-SmallestNonzeroFloat64, -0.0] clamps to singleton -0.0, and [+0.0, +SmallestNonzeroFloat64] clamps to singleton +0.0.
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
	// UniqueSlice, UniqueSliceBy, MapOf, Subslice, and PermSlice, zero-option default FloatRange(-1000, 1000)
	// rank-biased concentration near 0.0, and unsigned Range[uint64] biased default vs Uniform().
	spyZeroOptBias := newSpyTB(t, "TestZeroOptionSmallLenFloatRangeAndUintDistDefaults")
	defSliceSum, defBytesSum, defStrSum := 0, 0, 0
	defDepSum, defUniqSum, defUniqBySum, defMapSum, defSubSum, defPSSum := 0, 0, 0, 0, 0, 0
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
	defPS200 := PermSlice(base200, 0, 200)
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
		defPSSum += len(defPS200.Draw(at, "dps"))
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
	if defDepSum/80 >= 68 || defUniqSum/80 >= 68 || defUniqBySum/80 >= 68 || defMapSum/80 >= 68 || defSubSum/80 >= 68 || defPSSum/80 >= 68 {
		t.Fatalf("zero-option SmallLen() default drifted on collections [0,200]: dep=%d uniq=%d uniqBy=%d map=%d sub=%d ps=%d",
			defDepSum/80, defUniqSum/80, defUniqBySum/80, defMapSum/80, defSubSum/80, defPSSum/80)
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
	// arity drawn inside the same trial MUST receive independent per-instance Swarm masks.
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

func TestDriverShrinkPreDropPreconditionCoupledAdversaries(t *testing.T) {
	// 1. Deleting an early setup op (Open) renders downstream ops (Write, Close)
	// ineligible. shrink-pre-drop MUST prune Write/Close rather than clamping onto unrelated ops,
	// canonically omit/re-emit EvChoice as eligible op count crosses 1 <-> >1, render drv.Replay(...)
	// in OnFailure, and produce a strict ASSAY_REPLAY-reproducible minimal counterexample!
	type sessModel struct {
		open   bool
		writes int
	}
	type sessSUT struct {
		open   bool
		writes int
		steps  []string
	}
	openSess := Op("Open",
		func(m *sessModel) { m.open = true },
		func(_ *T, s *sessSUT) { s.open = true; s.steps = append(s.steps, "Open") },
	).Pre(func(m *sessModel) bool { return !m.open }).Weight(3)
	writeSess := OpIn("Write",
		func(*sessModel) *Gen[string] { return String(1, 5, ASCII()) },
		func(m *sessModel, _ string) { m.writes++ },
		func(_ *T, s *sessSUT, payload string) { s.writes++; s.steps = append(s.steps, "Write:"+payload) },
	).Pre(func(m *sessModel) bool { return m.open }).Weight(4)
	closeSess := Op("Close",
		func(m *sessModel) { m.open = false },
		func(_ *T, s *sessSUT) { s.open = false; s.steps = append(s.steps, "Close") },
	).Pre(func(m *sessModel) bool { return m.open }).Weight(2)
	faultSess := OpIn("Fault",
		func(*sessModel) *Gen[int] { return Range(0, 50) },
		func(*sessModel, int) {},
		func(at *T, s *sessSUT, code int) {
			s.steps = append(s.steps, fmt.Sprintf("Fault:%d", code))
			// Bug triggers whenever code >= 12, completely independent of Open/Write/Close!
			if code >= 12 {
				at.Errorf("fault triggered at code=%d", code)
			}
		},
	).Weight(1)

	drv1 := NewDriver([]Operation[sessModel, *sessSUT]{openSess, writeSess, closeSess, faultSess}, WithSteps(1, 12))
	var finalSteps []string
	runSessProp := func(tb TB, opts ...Option) Stats {
		return Check(tb, func(at *T) {
			m := sessModel{}
			s := &sessSUT{}
			drv1.Run(at, &m, s)
			finalSteps = slices.Clone(s.steps)
		}, opts...)
	}
	spyShrink1 := newSpyTB(t, "TestDriverShrinkPreDropSetupPrune")
	runSessProp(spyShrink1, WithChecks(100), WithSeed(31415), WithEnv(nil))
	wantFaultReplay := "drv.Replay(t, &m, s,\n      Fault.Call(12), // #0\n    )"
	failMsg1 := spyShrink1.requireFail(t, spyFailProperty, wantFaultReplay)
	if !slices.Equal(finalSteps, []string{"Fault:12"}) {
		t.Fatalf("shrink-pre-drop converged to %v, want exact [Fault:12] (msg=%s)", finalSteps, failMsg1)
	}
	tok1, ok := extractReplayToken(failMsg1)
	if !ok {
		t.Fatalf("missing ASSAY_REPLAY token: %s", failMsg1)
	}
	spyRep1 := newSpyTB(t, "TestDriverShrinkPreDropSetupPrune")
	repStats1 := runSessProp(spyRep1, mapEnv(map[string]string{"ASSAY_REPLAY": tok1}))
	spyRep1.requireFail(t, spyFailProperty, wantFaultReplay)
	if repStats1.Driver.Executed["Fault"] != 1 {
		t.Fatalf("ASSAY_REPLAY Stats.Driver.Executed = %v, want Fault:1", repStats1.Driver.Executed)
	}

	// 2A. Normal completion of shrink-pre-drop with executed < minSteps MUST reject the
	// shrink candidate even if step 0 already recorded a non-fatal t.Error!
	// Setup: WithSteps(3, 6). Step 0 (Start) records non-fatal t.Error when x >= 5 and sets started=true
	// ONLY if x >= 10! Wait: if x shrinks below 10 (say x=5), started stays false so Work (which requires
	// started==true) becomes ineligible and gets pruned, dropping executed below minSteps=3!
	// Because normal loop completion rejects executed < 3 (overriding step 0's non-fatal t.Error),
	// shrunk counterexample MUST retain x == 10 and exact 3 executed steps [Start(10), Work(), Work()]!
	type minFloorModel struct {
		started bool
		ran     int
	}
	startOp := OpIn("Start",
		func(*minFloorModel) *Gen[int] { return Range(0, 30) },
		func(m *minFloorModel, x int) {
			m.ran++
			if x >= 10 {
				m.started = true
			}
		},
		func(at *T, trace *[]string, x int) {
			*trace = append(*trace, fmt.Sprintf("Start:%d", x))
			if x >= 5 {
				at.Errorf("non-fatal start fault x=%d", x)
			}
		},
	).Pre(func(m *minFloorModel) bool { return m.ran == 0 })
	workOp := Op("Work",
		func(m *minFloorModel) { m.ran++ },
		func(_ *T, trace *[]string) { *trace = append(*trace, "Work") },
	).Pre(func(m *minFloorModel) bool { return m.started })

	minFloorDrv := NewDriver([]Operation[minFloorModel, *[]string]{startOp, workOp}, WithSteps(3, 6))
	var minFloorTrace []string
	spyMinFloor := newSpyTB(t, "TestDriverShrinkPreDropMinStepsFloorOverridesNonFatalError")
	Check(spyMinFloor, func(at *T) {
		m := minFloorModel{}
		var tr []string
		minFloorDrv.Run(at, &m, &tr)
		minFloorTrace = tr
	}, WithChecks(80), WithSeed(2718), WithEnv(nil))
	spyMinFloor.requireFail(t, spyFailProperty, "drv.Replay(t, &m, s,\n      Start.Call(10), // #0\n      Work.Call(), // #1\n      Work.Call(), // #2\n    )")
	if !slices.Equal(minFloorTrace, []string{"Start:10", "Work", "Work"}) {
		t.Fatalf("minSteps floor candidate rejection failed: got %v, want [Start:10 Work Work]", minFloorTrace)
	}

	// 2B. When recorded steps remain after a skipped ineligible SpanAction during
	// shrink-pre-drop, do NOT reject eagerly because a remaining step aborting via Fatal (or panic)
	// before executed reaches minSteps MUST succeed as a valid prefix counterexample!
	type prefixAbortModel struct {
		unlocked bool
	}
	unlockOp := Op("Unlock",
		func(m *prefixAbortModel) { m.unlocked = true },
		func(*T, *[]string) {},
	).Pre(func(m *prefixAbortModel) bool { return !m.unlocked }).Weight(3)
	lockedWorkOp := Op("LockedWork",
		func(*prefixAbortModel) {},
		func(_ *T, tr *[]string) { *tr = append(*tr, "LockedWork") },
	).Pre(func(m *prefixAbortModel) bool { return m.unlocked }).Weight(4)
	fatalNowOp := OpIn("FatalBoom",
		func(*prefixAbortModel) *Gen[int] { return Range(0, 20) },
		func(*prefixAbortModel, int) {},
		func(at *T, tr *[]string, v int) {
			*tr = append(*tr, fmt.Sprintf("FatalBoom:%d", v))
			if v >= 7 {
				at.Fatalf("fatal boom v=%d", v)
			}
		},
	).Weight(1)

	prefixDrv := NewDriver([]Operation[prefixAbortModel, *[]string]{unlockOp, lockedWorkOp, fatalNowOp}, WithSteps(3, 6))
	var prefixTrace []string
	runPrefixProp := func(tb TB, opts ...Option) {
		Check(tb, func(at *T) {
			m := prefixAbortModel{}
			var tr []string
			prefixDrv.Run(at, &m, &tr)
			prefixTrace = tr
		}, opts...)
	}
	spyPrefixAbort := newSpyTB(t, "TestDriverShrinkPreDropFatalPrefixBelowMinSteps")
	runPrefixProp(spyPrefixAbort, WithChecks(100), WithSeed(1618), WithEnv(nil))
	msgPrefix := spyPrefixAbort.requireFail(t, spyFailProperty, "drv.Replay(t, &m, s,\n      FatalBoom.Call(7), // #0\n    )")
	tokPrefix, ok := extractReplayToken(msgPrefix)
	if !ok {
		t.Fatalf("missing prefix token: %s", msgPrefix)
	}
	decPre, err := ir.DecodeToken(tokPrefix)
	if err != nil || !decPre.IsPrefix {
		t.Fatalf("expected valid prefix token, got isPrefix=%v err=%v", decPre.IsPrefix, err)
	}
	spyPrefixRep := newSpyTB(t, "TestDriverShrinkPreDropFatalPrefixBelowMinSteps")
	runPrefixProp(spyPrefixRep, mapEnv(map[string]string{"ASSAY_REPLAY": tokPrefix}))
	spyPrefixRep.requireFail(t, spyFailProperty, "fatal boom v=7")
	_ = prefixTrace

	// 2C. Choice operation switch during shrinking discards the replaced SpanBranch's
	// input subtree onto the newly selected operation's shrink target, and malformed/out-of-range
	// recorded SpanAction children in adaptive replay are pruned cleanly without panicking.
	opLow := OpIn("LowOp",
		func(*int) *Gen[int] { return Range(100, 120, ShrinkTo(105)) },
		func(m *int, v int) { *m += v },
		func(at *T, got *[]string, v int) {
			*got = append(*got, fmt.Sprintf("Low:%d", v))
			at.Errorf("any op fails")
		},
	)
	opHigh := OpIn("HighOp",
		func(*int) *Gen[string] { return String(3, 5, Alphabet("xyz")) },
		func(m *int, s string) { *m += len(s) },
		func(at *T, got *[]string, s string) {
			*got = append(*got, "High:"+s)
			at.Errorf("any op fails")
		},
	)
	switchDrv := NewDriver([]Operation[int, *[]string]{opLow, opHigh}, WithSteps(1, 3))
	// Construct an adaptive candidate tape containing malformed SpanActions (empty, non-numeric tag,
	// out-of-range op index 99) followed by HighOp (op 1) switched in EvChoice to LowOp (op 0) while
	// still carrying SpanBranch("1") with string payload "zzz"!
	malformedAdaptiveEvents := []ir.Event{
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.IntEvent(5),
		// Malformed 1: empty SpanAction (missing Choice and SpanBranch)
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PopSpanEvent(),
		// Malformed 2: unparseable SpanBranch tag
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "not-an-int"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		// Malformed 3: out-of-range op index 99
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.ChoiceEvent(99),
		ir.PushSpanEvent(ir.SpanBranch, "99"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		// Valid switched action: EvChoice(0) while SpanBranch still has tag "1" + EvRunes("zzzz")
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.ChoiceEvent(0),
		ir.PushSpanEvent(ir.SpanBranch, "1"),
		ir.RunesEvent("zzzz"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	}
	adEnv := newRunnerEnv(newSpyTB(t, "DirectAdaptiveEnv"), resolvedConfig{})
	var switchedGot []string
	adRes := adEnv.runOneTrial(trialSpec{
		mode:       modeAdaptiveReplay,
		adaptive:   shrink.NewReplayCursor(malformedAdaptiveEvents),
		recordMeta: true,
	}, func(at *T) {
		m := 0
		switchDrv.Run(at, &m, &switchedGot)
	})
	if adRes.shrinkRejected || adRes.outcome != outcomeFail {
		t.Fatalf("expected adaptive switched action to execute and fail, got rejected=%v outcome=%v",
			adRes.shrinkRejected, adRes.outcome)
	}
	if !slices.Equal(switchedGot, []string{"Low:105"}) {
		t.Fatalf("SpanBranch op switch failed to default LowOp input to shrink target 105: got %v", switchedGot)
	}
	verifyDriverTapeFraming(t, adRes.tape.Events, 1, 3, false, false)

	// In-place n-- decrement on skipped ineligible SpanActions during shrink-pre-drop when n > minSteps:
	// (1) when a remaining step aborts via Fatal, the open prefix SpanCollection's recorded EvInt length
	//     MUST reflect the in-place decremented n (clamped at >= minSteps), and
	// (2) when extra recorded SpanActions exist past n, decrementing n prevents pulling in extra trailing steps!
	ineligSkipOp := Op("Inelig", func(*int) {}, func(*T, *[]string) {}).
		Pre(func(*int) bool { return false })
	fatalKeepOp := Op("FatalKeep", func(*int) {}, func(et *T, got *[]string) {
		*got = append(*got, "FatalKeep")
		et.Fatalf("prefix-after-skip")
	})
	passKeepOp := Op("PassKeep", func(*int) {}, func(_ *T, got *[]string) {
		*got = append(*got, "PassKeep")
	})
	skipDecDrv := NewDriver([]Operation[int, *[]string]{ineligSkipOp, fatalKeepOp, passKeepOp}, WithSteps(1, 5))

	// Case (1): recorded EvInt(3) with [Inelig, FatalKeep, PassKeep] -> skips Inelig (n: 3 -> 2 in-place on tape!),
	// then FatalKeep aborts via Fatalf before loop completion, leaving recorded prefix EvInt == 2!
	var decGot1 []string
	decRes1 := adEnv.runOneTrial(trialSpec{
		mode: modeAdaptiveReplay,
		adaptive: shrink.NewReplayCursor([]ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(3),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.ChoiceEvent(0),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.ChoiceEvent(1),
			ir.PushSpanEvent(ir.SpanBranch, "1"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.ChoiceEvent(2),
			ir.PushSpanEvent(ir.SpanBranch, "2"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}),
		recordMeta: true,
	}, func(at *T) {
		m := 0
		skipDecDrv.Run(at, &m, &decGot1)
	})
	if decRes1.outcome != outcomeFail || !decRes1.isPrefix || len(decRes1.tape.Events) < 2 || decRes1.tape.Events[1].IntVal != 2 {
		t.Fatalf("shrink-pre-drop failed to decrement prefix EvInt in-place from 3 to 2: events=%v", decRes1.tape.Events)
	}

	// Case (2): recorded EvInt(2) with 3 SpanActions [Inelig, PassKeep, PassKeep] -> skipping Inelig
	// decrements n from 2 to 1 so loop stops after 1 executed PassKeep without pulling in the 3rd SpanAction!
	var decGot2 []string
	decRes2 := adEnv.runOneTrial(trialSpec{
		mode: modeAdaptiveReplay,
		adaptive: shrink.NewReplayCursor([]ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(2),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.ChoiceEvent(0),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.ChoiceEvent(2),
			ir.PushSpanEvent(ir.SpanBranch, "2"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.ChoiceEvent(2),
			ir.PushSpanEvent(ir.SpanBranch, "2"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}),
		recordMeta: true,
	}, func(at *T) {
		m := 0
		skipDecDrv.Run(at, &m, &decGot2)
	})
	if decRes2.outcome != outcomePass || !slices.Equal(decGot2, []string{"PassKeep"}) {
		t.Fatalf("shrink-pre-drop n-- failed to bound loop at 1 step: got=%v outcome=%v", decGot2, decRes2.outcome)
	}

	// Case (3): unexecuted tail / over-declared EvInt(4) with only 1 recorded SpanAction and ZERO skipped
	// ineligible actions (minSteps=1 <= executed=1 < n=4) MUST canonicalize recorded EvInt to executed=1
	// upon normal loop completion, and consecutive skipped ineligible actions at unchanged *m MUST evaluate
	// Pre(&m) only once per distinct step state!
	preEvalCalls := 0
	countedIneligOp := Op("CountedInelig", func(*int) {}, func(*T, *[]string) {}).
		Pre(func(*int) bool {
			preEvalCalls++
			return false
		})
	countedDrv := NewDriver([]Operation[int, *[]string]{countedIneligOp, passKeepOp}, WithSteps(1, 5))

	var tailGot []string
	tailRes := adEnv.runOneTrial(trialSpec{
		mode: modeAdaptiveReplay,
		adaptive: shrink.NewReplayCursor([]ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(4),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.PushSpanEvent(ir.SpanBranch, "1"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}),
		recordMeta: true,
	}, func(at *T) {
		m := 0
		countedDrv.Run(at, &m, &tailGot)
	})
	if tailRes.outcome != outcomePass || !slices.Equal(tailGot, []string{"PassKeep"}) {
		t.Fatalf("short prefix tail replay failed: got=%v outcome=%v", tailGot, tailRes.outcome)
	}
	verifyDriverTapeFraming(t, tailRes.tape.Events, 1, 5, false, true)
	if tailRes.tape.Events[1].IntVal != 1 {
		t.Fatalf("post-loop setTapeIntAt failed to canonicalize EvInt(4) -> 1: %v", tailRes.tape.Events)
	}

	preEvalCalls = 0
	var skipBatchGot []string
	skipBatchRes := adEnv.runOneTrial(trialSpec{
		mode: modeAdaptiveReplay,
		adaptive: shrink.NewReplayCursor([]ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(4),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.PushSpanEvent(ir.SpanBranch, "1"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}),
		recordMeta: true,
	}, func(at *T) {
		m := 0
		countedDrv.Run(at, &m, &skipBatchGot)
	})
	if skipBatchRes.outcome != outcomePass || preEvalCalls != 1 {
		t.Fatalf("expected single Pre(&m) evaluation across 3 consecutive skipped ineligible actions at unchanged state, got preEvalCalls=%d outcome=%v",
			preEvalCalls, skipBatchRes.outcome)
	}

	// 2F. Pre(&m) panicking at step k (minSteps < maxSteps) after an initial top-level Draw
	// and step transitions MUST reproduce during adaptive shrinking so preceding top-level Draws, step
	// inputs, deletable setup steps, and open-prefix EvInt length n all minimize cleanly!
	noiseSetupOp := Op("Noise", func(*int) {}, func(*T, *int) {}).Weight(3)
	accumPanicPreOp := OpIn("Accum",
		func(*int) *Gen[int] { return Range(0, 40) },
		func(m *int, v int) { *m += v },
		func(_ *T, s *int, v int) { *s += v },
	).Pre(func(m *int) bool {
		if *m >= 10 {
			panic("precondition-state-corrupted")
		}
		return true
	}).Weight(2)
	prePanicDrv := NewDriver([]Operation[int, *int]{noiseSetupOp, accumPanicPreOp}, WithSteps(1, 8))
	var shrunkCfg int
	runPrePanicProp := func(tb TB, opts ...Option) {
		Check(tb, func(at *T) {
			cfg := Range(5, 50).Draw(at, "cfg")
			shrunkCfg = cfg
			m, s := 0, 0
			prePanicDrv.Run(at, &m, &s)
		}, opts...)
	}
	spyPrePanic := newSpyTB(t, "TestDriverShrinksWhenPreconditionPanics")
	runPrePanicProp(spyPrePanic, WithChecks(100), WithSeed(9191), WithEnv(nil))
	msgPrePanic := spyPrePanic.requireFail(t, spyFailProperty,
		"panic: precondition-state-corrupted",
		"draw cfg = 5",
		"drv.Replay(t, &m, s,\n      Accum.Call(10), // #0\n    )",
	)
	if shrunkCfg != 5 {
		t.Fatalf("top-level Draw before Pre(&m) panic failed to shrink to 5: got %d", shrunkCfg)
	}
	prePanicTok, ok := extractReplayToken(msgPrePanic)
	if !ok {
		t.Fatalf("missing ASSAY_REPLAY token on Pre(&m) panic:\n%s", msgPrePanic)
	}
	spyPrePanicRep := newSpyTB(t, "TestDriverShrinksWhenPreconditionPanics")
	runPrePanicProp(spyPrePanicRep, mapEnv(map[string]string{"ASSAY_REPLAY": prePanicTok}))
	spyPrePanicRep.requireFail(t, spyFailProperty, "panic: precondition-state-corrupted")

	// 2D. Outer OneOf(drv.GenPlan, other) SpanBranch arm-switch during shrinking defaults
	// an unrecorded Driver sequence to minSteps shrink-target steps under the
	// four-tier shrink order (where switching from a higher-complexity arm 1 to arm 0 strictly reduces
	// logical choice-tape complexity, covering both 1-eligible-op step 0 omitting EvChoice and
	// >1-eligible-op step 1 emitting EvChoice, and rejecting if 0 ops become eligible before minSteps).
	armOpenOp := Op("Open", func(m *bool) { *m = true }, func(*T, *int) {}).
		Pre(func(m *bool) bool { return !*m })
	armActA := OpIn("ActA", func(*bool) *Gen[int] { return Range(10, 20, ShrinkTo(12)) }, func(*bool, int) {}, func(*T, *int, int) {}).
		Pre(func(m *bool) bool { return *m })
	armActB := Op("ActB", func(*bool) {}, func(*T, *int) {}).
		Pre(func(m *bool) bool { return *m })
	armSwitch1Then2Drv := NewDriver([]Operation[bool, *int]{armOpenOp, armActA, armActB}, WithSteps(2, 3))
	armSwitchPlanGen := OneOf(
		armSwitch1Then2Drv.GenPlan(func() bool { return false }),
		Map(Slice(Range(1, 10), 5, 6), func([]int) Plan[bool, *int] { return Plan[bool, *int]{} }),
	)
	spyOuterBranch := newSpyTB(t, "TestOuterOneOfToGenPlanArmSwitch")
	AssertShrinks(spyOuterBranch,
		armSwitchPlanGen,
		func(Plan[bool, *int]) bool { return true },
		func(p Plan[bool, *int]) bool { return p.String() == "Plan[Open(), ActA(12)]" },
		WithChecks(30), WithSeed(55), WithEnv(nil),
	)
	spyOuterBranch.requirePass(t)

	// Unrecorded Driver sequence via outer arm-switch whose step 1 finds 0 eligible ops (< minSteps=2)
	// rejects that arm-switch candidate cleanly without corrupting shrinking.
	oneShotOp := Op("Once", func(m *bool) { *m = true }, func(*T, *int) {}).
		Pre(func(m *bool) bool { return !*m })
	twoStepImpossibleDrv := NewDriver([]Operation[bool, *int]{oneShotOp}, WithSteps(2, 3))
	fallbackValidOp := OpIn("ValidStep", func(*bool) *Gen[int] { return Range(10, 30) }, func(*bool, int) {}, func(*T, *int, int) {})
	fallbackValidDrv := NewDriver([]Operation[bool, *int]{fallbackValidOp}, WithSteps(1, 1))
	impossibleBranchGen := OneOf(
		twoStepImpossibleDrv.GenPlan(func() bool { return false }),
		fallbackValidDrv.GenPlan(func() bool { return false }),
	)
	spyImpBranch := newSpyTB(t, "TestOuterOneOfRejectsUnrecordedImpossibleMinSteps")
	AssertShrinks(spyImpBranch,
		impossibleBranchGen,
		func(p Plan[bool, *int]) bool {
			return p.String() == "Plan[Once()]" || (len(p.Steps()) == 1 && p.String() >= "Plan[ValidStep(15)]")
		},
		func(p Plan[bool, *int]) bool { return p.String() == "Plan[ValidStep(15)]" },
		WithChecks(40), WithSeed(88), WithEnv(nil),
	)
	spyImpBranch.requirePass(t)

	// 2E. External-consumer Custom input generator calling public .Draw(t, ...) inside
	// Driver.Run / Driver.Property MUST NOT leak nested step field draws into depth-0 capturedDraws,
	// and a panic inside modelFn or snapFn on step k MUST still include step k in OnFailure's drv.Replay(...)!
	nestedInputOp := OpIn("CompositePut",
		func(*int) *Gen[kvPutInput] {
			return Custom(func(t *T) kvPutInput {
				return kvPutInput{
					Key: String(1, 2, Alphabet("ab")).Draw(t, "nested_key"),
					Val: Range(1, 3).Draw(t, "nested_val"),
				}
			})
		},
		func(m *int, in kvPutInput) { *m += in.Val },
		func(et *T, _ *int, in kvPutInput) {
			et.Errorf("step failed on %s=%d", in.Key, in.Val)
		},
	)
	nestedDrawDrv := NewDriver([]Operation[int, *int]{nestedInputOp}, WithSteps(2, 2))
	spyNestedSupp := newSpyTB(t, "TestDriverRunSuppressesNestedInputDraws")
	Check(spyNestedSupp, func(at *T) {
		_ = Just(99).Draw(at, "top_cfg")
		m, s := 0, 0
		nestedDrawDrv.Run(at, &m, &s)
		_ = Just(77).Draw(at, "post_cfg")
	}, WithChecks(5), WithShrinkTrials(0), WithEnv(nil))
	msgNested := spyNestedSupp.requireFail(t, spyFailProperty, "draw top_cfg = 99", "draw post_cfg = 77")
	if strings.Contains(msgNested, "draw nested_key") || strings.Contains(msgNested, "draw nested_val") {
		t.Fatalf("Driver.Run leaked nested InputOp .Draw into depth-0 failure output:\n%s", msgNested)
	}

	// Recovered panic inside an InputOp input generator MUST also restore t.drawDepth via defer so a
	// subsequent top-level .Draw(t, "after_rec") is still captured at depth 0!
	recInputPanicOp := OpIn("RecInPanic",
		func(*int) *Gen[int] {
			return Custom(func(inner *T) int {
				_ = Range(1, 2).Draw(inner, "hidden_inner")
				panic("input-gen-boom")
			})
		},
		func(*int, int) {},
		func(*T, *int, int) {},
	)
	recInputPanicDrv := NewDriver([]Operation[int, *int]{recInputPanicOp}, WithSteps(1, 1))
	spyRecInputPanic := newSpyTB(t, "TestDriverInputOpPanicRestoresDrawDepth")
	Check(spyRecInputPanic, func(at *T) {
		func() {
			defer func() {
				if r := recover(); r != nil {
					at.Errorf("recovered input-gen: %v", r)
				}
			}()
			m, s := 0, 0
			recInputPanicDrv.Run(at, &m, &s)
		}()
		_ = Just(88).Draw(at, "after_rec")
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	msgRecIn := spyRecInputPanic.requireFail(t, spyFailProperty, "recovered input-gen: input-gen-boom", "draw after_rec = 88")
	if strings.Contains(msgRecIn, "draw hidden_inner") {
		t.Fatalf("recovered InputOp draw leaked hidden_inner into depth-0 output:\n%s", msgRecIn)
	}

	panicModelOp := OpIn("ModelPanic",
		func(*int) *Gen[int] { return Just(7) },
		func(*int, int) { panic("model-boom") },
		func(*T, *int, int) {},
	)
	panicModelDrv := NewDriver([]Operation[int, *int]{panicModelOp}, WithSteps(1, 1))
	spyModelPanic := newSpyTB(t, "TestDriverRunModelPanicIncludesStepInOnFailure")
	Check(spyModelPanic, func(at *T) { m, s := 0, 0; panicModelDrv.Run(at, &m, &s) }, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	spyModelPanic.requireFail(t, spyFailProperty, "drv.Replay(t, &m, s,\n      ModelPanic.Call(7), // #0\n    )")

	panicSnapOp := OpIn("SnapStep", func(*int) *Gen[int] { return Just(9) }, func(m *int, v int) { *m = v }, func(*T, *int, int) {})
	panicSnapDrv := WithInvariant(NewDriver([]Operation[int, *int]{panicSnapOp}, WithSteps(1, 1)),
		func(m *int) int {
			if *m == 9 {
				panic("snap-boom")
			}
			return *m
		},
		func(*T, *int, int) {},
	)
	spySnapPanic := newSpyTB(t, "TestDriverRunSnapPanicIncludesStepInOnFailure")
	Check(spySnapPanic, func(at *T) { m, s := 0, 0; panicSnapDrv.Run(at, &m, &s) }, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	spySnapPanic.requireFail(t, spyFailProperty, "drv.Replay(t, &m, s,\n      SnapStep.Call(9), // #0\n    )")
}

func TestDriverEarlyStopMultiPhaseSwarmAndTelemetryModels(t *testing.T) {
	// 1. Generation-time early termination at k >= minSteps updates recorded SpanCollection length n=k
	// atomically without blocking finite ChoiceTree exhaustion, while k < minSteps calls t.Discard and also
	// exhausts finite ChoiceTree cleanly!
	takeSlot := Op("TakeSlot",
		func(used *int) { *used++ },
		func(_ *T, s *int) { *s++ },
	).Pre(func(used *int) bool { return *used < 2 })

	// WithSteps(1, 4): drawn length n in {1, 2, 3, 4} (card 4), where n=3 and n=4 terminate early at k=2!
	earlyStopDrv := NewDriver([]Operation[int, *int]{takeSlot}, WithSteps(1, 4))
	spyEarlyExh := newSpyTB(t, "TestDriverEarlyStopFiniteExhaustion")
	stEarly := Check(spyEarlyExh, func(at *T) {
		used, sut := 0, 0
		earlyStopDrv.Run(at, &used, &sut)
		verifyDriverTapeFraming(t, at.tape.Events, 1, 4, false, true)
		if sut < 1 || sut > 2 {
			at.Fatalf("unexpected executed count %d", sut)
		}
	}, MustExhaust(10), WithEnv(nil))
	spyEarlyExh.requirePass(t)
	if !stEarly.Exhausted || stEarly.Checks != 4 || stEarly.Discards != 0 || stEarly.Driver.EarlyStops != 2 || stEarly.Driver.Executed["TakeSlot"] != 7 || stEarly.Driver.Ineligible["TakeSlot"] != 2 {
		t.Fatalf("early-stop MustExhaust telemetry mismatch: %+v", stEarly)
	}

	// WithSteps(3, 4) when at most 2 slots exist before TakeSlot becomes ineligible, plus an initial
	// capacity draw in {2, 3}: cap=2 discards at k=2 < minSteps=3, while cap=3 passes for n=3 and early-stops at k=3 for n=4!
	capTake := Op("TakeCap",
		func(rem *int) { *rem-- },
		func(_ *T, s *int) { *s++ },
	).Pre(func(rem *int) bool { return *rem > 0 })
	discardOrPassDrv := NewDriver([]Operation[int, *int]{capTake}, WithSteps(3, 4))
	spyDiscExh := newSpyTB(t, "TestDriverIneligibleBelowMinStepsDiscardExhaustion")
	stDisc := Check(spyDiscExh, func(at *T) {
		capVal := Range(2, 3).Draw(at, "cap")
		rem, sut := capVal, 0
		discardOrPassDrv.Run(at, &rem, &sut)
		if sut != 3 {
			at.Fatalf("expected 3 executed steps on non-discarded trial, got %d", sut)
		}
	}, MustExhaust(10), WithEnv(nil))
	spyDiscExh.requirePass(t)
	// Domain: cap=2 x n in {3,4} gives 2 discards, and cap=3 x n in {3,4} gives 2 passing checks (n=4 early-stops at k=3).
	if !stDisc.Exhausted || stDisc.Checks != 2 || stDisc.Discards != 2 || stDisc.Driver.EarlyStops != 1 || stDisc.Driver.Executed["TakeCap"] != 6 || stDisc.Driver.Ineligible["TakeCap"] != 1 {
		t.Fatalf("discarded trials leaked into Stats.Driver or exhaustion drifted: %+v", stDisc)
	}

	// FlushRepro prefix token continuation into early-stop: record prefix token at step 0, then continue
	// past prefix EOF via ASSAY_REPLAY where step 2 hits 0 eligible ops and early-stops cleanly.
	var earlyFlushBuf bytes.Buffer
	runEarlyFlush := func(tb TB, doFlush bool, opts ...Option) Stats {
		return Check(tb, func(at *T) {
			used, sut := 0, 0
			op := Op("StepOnce",
				func(u *int) { *u++ },
				func(et *T, s *int) {
					*s++
					if doFlush && *s == 1 {
						et.FlushRepro()
					}
				},
			).Pre(func(u *int) bool { return *u < 1 })
			d := NewDriver([]Operation[int, *int]{op}, WithSteps(1, 4), BoundaryLen())
			d.Run(at, &used, &sut)
		}, opts...)
	}
	spyFlushRec := newSpyTB(t, "TestDriverFlushReproPrefixEarlyStop")
	runEarlyFlush(spyFlushRec, true, WithChecks(4), WithSeed(12), WithEagerOutput(&earlyFlushBuf), WithEnv(nil))
	spyFlushRec.requirePass(t)
	preEarlyTok, ok := extractReplayToken(earlyFlushBuf.String())
	if !ok {
		t.Fatalf("missing FlushRepro token: %s", earlyFlushBuf.String())
	}
	if !strings.Contains(earlyFlushBuf.String(), "\nstep #0 (op 0)\n") {
		t.Fatalf("single-op Driver FlushRepro missing step #0 (op 0) summary:\n%s", earlyFlushBuf.String())
	}
	spyFlushCont := newSpyTB(t, "TestDriverFlushReproPrefixEarlyStop")
	stFlushCont := runEarlyFlush(spyFlushCont, false, WithSeed(12), mapEnv(map[string]string{"ASSAY_REPLAY": preEarlyTok}))
	spyFlushCont.requirePass(t)
	if stFlushCont.Checks != 1 || stFlushCont.Driver.Executed["StepOnce"] != 1 {
		t.Fatalf("prefix continuation Stats = %+v", stFlushCont)
	}

	// End-to-end FlushRepro inside multi-op Driver.Run (depth-0 SpanDraw + UnitOp + InputOp + mid-draw
	// Custom input FlushRepro + multi-phase reopen resetting step #0).
	var driverSummaryBuf bytes.Buffer
	spyDrvFlush := newSpyTB(t, "TestDriverFlushReproStepSummary")
	Check(spyDrvFlush, func(at *T) {
		_ = Just(7).Draw(at, "seedCfg")
		phase := 0
		model, sut := 0, 0
		unitReset := Op("Reset",
			func(m *int) { *m = 1 },
			func(_ *T, s *int) { *s = 1 },
		).Pre(func(m *int) bool { return *m == 0 })
		addWithFlush := OpIn("Add",
			func(*int) *Gen[int] {
				return Custom(func(gt *T) int {
					if phase == 1 {
						gt.FlushRepro()
					}
					return Range(5, 6).draw(gt)
				})
			},
			func(m *int, v int) { *m += v },
			func(et *T, s *int, v int) {
				*s += v
				if phase == 0 {
					et.FlushRepro()
				}
			},
		).Pre(func(m *int) bool { return *m >= 1 })
		drv := NewDriver([]Operation[int, *int]{unitReset, addWithFlush}, WithSteps(2, 2))
		drv.Run(at, &model, &sut)

		// Phase 2 reopen with both ops eligible so op selection emits EvChoice before mid-input FlushRepro!
		phase = 1
		bothModel, bothSUT := 1, 1
		noopEligible := Op("Ping",
			func(*int) {},
			func(*T, *int) {},
		)
		drv2 := NewDriver([]Operation[int, *int]{noopEligible, addWithFlush}, WithSteps(1, 1))
		drv2.Run(at, &bothModel, &bothSUT)
	}, WithChecks(8), WithSeed(31), WithEagerOutput(&driverSummaryBuf), WithEnv(nil))
	spyDrvFlush.requirePass(t)
	drvFlushOut := driverSummaryBuf.String()
	for _, wantFrag := range []string{
		"draw seedCfg = <singleton>\nstep #0 (op 0)\nstep #1 (op 1) = 5\n",
		"step #0 (op 1) = <in-progress>\n",
	} {
		if !strings.Contains(drvFlushOut, wantFrag) {
			t.Fatalf("Driver.Run FlushRepro output missing %q:\n%s", wantFrag, drvFlushOut)
		}
	}

	// 2. Joint initial config + multi-phase reopen shrinking (Phase 1 -> crash/reopen -> Phase 2).
	type walModel struct {
		limit int
		items []int
	}
	type walSUT struct {
		durable []int
	}
	appendOp := OpIn("Append",
		func(*walModel) *Gen[int] { return Range(1, 30) },
		func(m *walModel, v int) { m.items = append(m.items, v) },
		func(_ *T, s *walSUT, v int) { s.durable = append(s.durable, v) },
	).Pre(func(m *walModel) bool { return len(m.items) < m.limit })
	checkCountOp := OpOut("Count",
		func(m *walModel) int { return len(m.items) },
		func(at *T, s *walSUT, want int) {
			if len(s.durable) != want {
				at.Fatalf("durable count=%d, want %d", len(s.durable), want)
			}
		},
	)
	walDrv := NewDriver([]Operation[walModel, *walSUT]{appendOp, checkCountOp}, WithSteps(1, 5))
	var shrunkLim int
	var shrunkItems []int
	spyMultiPhase := newSpyTB(t, "TestDriverJointConfigAndMultiPhaseReopenShrink")
	Check(spyMultiPhase, func(at *T) {
		lim := Range(1, 6).Draw(at, "limit")
		m := walModel{limit: lim}
		s := &walSUT{}
		walDrv.Run(at, &m, s) // Phase 1 before reopen
		reopened := &walSUT{durable: slices.Clone(s.durable)}
		// Bug triggers after reopen if limit >= 2 and total durable sum >= 15 across phases!
		walDrv.Run(at, &m, reopened) // Phase 2 after reopen
		sum := 0
		for _, x := range reopened.durable {
			sum += x
		}
		if lim >= 2 && sum >= 15 {
			shrunkLim = lim
			shrunkItems = slices.Clone(reopened.durable)
			at.Errorf("post-reopen sum fault lim=%d items=%v", lim, reopened.durable)
		}
	}, WithChecks(100), WithSeed(7331), WithEnv(nil))
	msgMulti := spyMultiPhase.requireFail(t, spyFailProperty, "draw limit = 2")
	if shrunkLim != 2 || strings.Count(msgMulti, "drv.Replay(t, &m, s") != 2 {
		t.Fatalf("multi-phase joint shrink mismatch: lim=%d items=%v msg=%s", shrunkLim, shrunkItems, msgMulti)
	}
	gotSum := 0
	for _, x := range shrunkItems {
		gotSum += x
	}
	if gotSum != 15 {
		t.Fatalf("multi-phase items %v sum=%d, want exact minimal sum 15", shrunkItems, gotSum)
	}

	// 3. Per-driver WithSwarm() (without runner-level WithSwarm()), fallback when all Swarm-enabled ops
	// are Pre-ineligible while a Swarm-disabled op IS eligible, arbitrary-arity (>16 ops) Driver buffer
	// crossover + Swarm masking, and zero Swarm interference with Stats.Driver.Ineligible!
	// Setup 20 ops: Op0 is ONLY eligible at step 0 (!m.init), and Ops 1..19 are ONLY eligible after step 0 (m.init).
	// On ~50% of trials, per-driver Swarm disables Op0 in its trial mask, yet step 0 MUST fall back to
	// unmasked eligible Op0 (with 0 early stops, 0 discards, and Ineligible counting strictly Pre==false!).
	type manyModel struct {
		init bool
		hits [20]int
	}
	manyOps := make([]Operation[manyModel, *[20]int], 20)
	manyOps[0] = Op("Init0",
		func(m *manyModel) { m.init = true; m.hits[0]++ },
		func(_ *T, s *[20]int) { s[0]++ },
	).Pre(func(m *manyModel) bool { return !m.init })
	for idx := 1; idx < 20; idx++ {
		opIdx := idx
		manyOps[opIdx] = Op(fmt.Sprintf("Act%02d", opIdx),
			func(m *manyModel) { m.hits[opIdx]++ },
			func(_ *T, s *[20]int) { s[opIdx]++ },
		).Pre(func(m *manyModel) bool { return m.init })
	}
	perDriverSwarm := NewDriver(manyOps, WithSteps(30, 30), WithSwarm())
	perDriverNoSwarm := NewDriver(manyOps, WithSteps(30, 30))

	countDistinctUsed := func(drv *Driver[manyModel, *[20]int], name string) (avgDistinct float64, stats Stats) {
		spy := newSpyTB(t, name)
		totalDistinct := 0
		stats = Check(spy, func(at *T) {
			var m manyModel
			var s [20]int
			drv.Run(at, &m, &s)
			for i := 1; i < 20; i++ {
				if s[i] > 0 {
					totalDistinct++
				}
			}
		}, WithChecks(80), WithSeed(404), WithEnv(nil)) // NOTE: no runner-level WithSwarm()!
		spy.requirePass(t)
		return float64(totalDistinct) / float64(stats.Checks), stats
	}
	avgSwarm, stSwarm := countDistinctUsed(perDriverSwarm, "TestPerDriverWithSwarm20Ops")
	avgPlain, _ := countDistinctUsed(perDriverNoSwarm, "TestPerDriverPlain20Ops")
	if avgSwarm >= avgPlain-3.0 {
		t.Fatalf("per-driver WithSwarm() failed to concentrate active op subsets without runner WithSwarm(): swarm=%.2f plain=%.2f",
			avgSwarm, avgPlain)
	}
	// Exact Stats.Driver.Ineligible check across 80 trials of 30 steps:
	// Step 0: Act01..Act19 are Pre-ineligible (1 hit each per trial = 80 each).
	// Steps 1..29 (29 steps): Init0 is Pre-ineligible (29 hits per trial = 2320), regardless of Swarm mask!
	if stSwarm.Driver.EarlyStops != 0 || stSwarm.Driver.Executed["Init0"] != 80 || stSwarm.Driver.Ineligible["Init0"] != 80*29 || stSwarm.Driver.Ineligible["Act01"] != 80 {
		t.Fatalf("Swarm tainted Stats.Driver accounting: init0_exec=%d init0_inelig=%d act01_inelig=%d early=%d",
			stSwarm.Driver.Executed["Init0"], stSwarm.Driver.Ineligible["Init0"], stSwarm.Driver.Ineligible["Act01"], stSwarm.Driver.EarlyStops)
	}

	// 4. Filter-wrapped GenPlan rewinds Driver telemetry on rejected attempts, and non-driver Check leaves
	// Stats.Driver at exact zero-value DriverStats{}.
	spyNoDrv := newSpyTB(t, "TestNoDriverZeroStats")
	stNoDrv := Check(spyNoDrv, func(at *T) {
		_ = Bool().Draw(at, "b")
	}, WithChecks(5), WithEnv(nil))
	spyNoDrv.requirePass(t)
	if stNoDrv.Driver.Executed != nil || stNoDrv.Driver.Ineligible != nil || stNoDrv.Driver.EarlyStops != 0 {
		t.Fatalf("non-driver Check populated Stats.Driver: %+v", stNoDrv.Driver)
	}

	filtPlanG := earlyStopDrv.GenPlan(func() int { return 0 }).Filter(func(p Plan[int, *int]) bool {
		return len(p.Steps()) == 2
	})
	spyFiltPlan := newSpyTB(t, "TestFilteredGenPlanRewindsDriverTelemetry")
	stFiltPlan := Check(spyFiltPlan, func(at *T) {
		p := filtPlanG.Draw(at, "fp")
		s := 0
		p.Run(at, &s)
		if s != 2 {
			at.Fatalf("got %d, want 2", s)
		}
	}, WithChecks(10), WithSeed(99), WithEnv(nil))
	spyFiltPlan.requirePass(t)
	// Finite domain n in {1, 2, 3, 4}: n=1 is rejected by Filter (1 TakeSlot rewound!) and marked exhausted, while
	// n in {2, 3, 4} pass (3 checks x 2 steps = exact 6 executed, 0 leaked from n=1!) and exhaust AUTO early.
	if !stFiltPlan.Exhausted || stFiltPlan.Checks != 3 || stFiltPlan.Driver.Executed["TakeSlot"] != 6 {
		t.Fatalf("Filter-rejected GenPlan attempts leaked into Stats.Driver or exhaustion drifted: %+v",
			stFiltPlan)
	}

	// 5. Filter-wrapped Custom generator invoking Driver.Run MUST rewind registered OnFailure callbacks
	// across rejected attempts in ASSAY_REPLAY prefix continuation AND on unaccepted Fail > Discard exits
	// in Check (verifyFlakyReplay) and MakeFuzz (zero phantom drv.Replay(...) blocks)!
	tagStepOp := OpIn("TagStep",
		func(*int) *Gen[int] { return Range(1, 5) },
		func(m *int, v int) { *m = v },
		func(_ *T, s *int, v int) { *s = v },
	)
	tagStepDrv := NewDriver([]Operation[int, *int]{tagStepOp}, WithSteps(1, 1))

	// (a) ASSAY_REPLAY prefix continuation: attempt 0 rejected, attempt 1 accepted -> exact 1 drv.Replay(...)!
	var prefixFiltBuf bytes.Buffer
	runPrefixFiltDrv := func(tb TB, isRecord bool, opts ...Option) {
		attempt := 0
		filtRunG := Custom(func(inner *T) int {
			attempt++
			m, s := 0, 0
			tagStepDrv.Run(inner, &m, &s)
			return attempt
		}).Filter(func(att int) bool { return att >= 2 })

		Check(tb, func(at *T) {
			_ = Just(1).Draw(at, "head")
			if isRecord {
				at.FlushRepro()
				return
			}
			gotAtt := filtRunG.Draw(at, "accepted_drv")
			if gotAtt != 2 {
				at.Fatalf("expected attempt 2, got %d", gotAtt)
			}
			at.Errorf("post-continuation-fail")
		}, opts...)
	}
	spyRecPrefFilt := newSpyTB(t, "TestFilterRewindsDriverOnFailureInPrefixContinuation")
	runPrefixFiltDrv(spyRecPrefFilt, true, WithChecks(1), WithSeed(33), WithEagerOutput(&prefixFiltBuf), WithEnv(nil))
	spyRecPrefFilt.requirePass(t)
	prefFiltTok, ok := extractReplayToken(prefixFiltBuf.String())
	if !ok {
		t.Fatalf("missing FlushRepro token: %s", prefixFiltBuf.String())
	}
	spyContPrefFilt := newSpyTB(t, "TestFilterRewindsDriverOnFailureInPrefixContinuation")
	runPrefixFiltDrv(spyContPrefFilt, false, WithSeed(33), mapEnv(map[string]string{"ASSAY_REPLAY": prefFiltTok}))
	msgContPref := spyContPrefFilt.requireFail(t, spyFailProperty, "post-continuation-fail")
	if c := strings.Count(msgContPref, "drv.Replay(t, &m, s"); c != 1 {
		t.Fatalf("expected exact 1 accepted drv.Replay(...) block after prefix-continuation Filter retry, got %d:\n%s",
			c, msgContPref)
	}

	// (b) Fail > Discard in Check and MakeFuzz: prior non-fatal t.Errorf followed by an unaccepted Filter
	// invoking Driver.Run MUST rewind the rejected attempt's drv.Replay(...) callback (0 phantom blocks)!
	failThenRejectProp := func(at *T) {
		_ = Just(1).Draw(at, "anchor")
		at.Errorf("prior-nonfatal-error")
		_ = Custom(func(inner *T) int {
			m, s := 0, 0
			tagStepDrv.Run(inner, &m, &s)
			return s
		}).Filter(func(int) bool { return false }).Draw(at, "rejected_drv")
	}
	spyFailOverDiscCheck := newSpyTB(t, "TestFailOverDiscardRewindsRejectedDriverOnFailureCheck")
	Check(spyFailOverDiscCheck, failThenRejectProp, WithChecks(3), WithShrinkTrials(0), WithEnv(nil))
	msgFODCheck := spyFailOverDiscCheck.requireFail(t, spyFailProperty, "prior-nonfatal-error")
	if strings.Contains(msgFODCheck, "drv.Replay(") {
		t.Fatalf("Check Fail > Discard leaked phantom drv.Replay(...) from unaccepted Filter:\n%s", msgFODCheck)
	}

	spyFailOverDiscFuzz := newSpyTB(t, "TestFailOverDiscardRewindsRejectedDriverOnFailureFuzz")
	runMakeFuzzTarget(spyFailOverDiscFuzz, failThenRejectProp, []byte{3, 1})
	msgFODFuzz := spyFailOverDiscFuzz.requireFail(t, spyFailMakeFuzz, "prior-nonfatal-error")
	if strings.Contains(msgFODFuzz, "drv.Replay(") {
		t.Fatalf("MakeFuzz Fail > Discard leaked phantom drv.Replay(...) from unaccepted Filter:\n%s", msgFODFuzz)
	}
}

func TestFilterRollbackPreservationDiscardTaintAndDriverSeamModels(t *testing.T) {
	stepOp := Op("Tick", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ })
	stepDrv := NewDriver([]Operation[int, *int]{stepOp}, WithSteps(1, 1))

	// 0. Closed Cartesian product of {prior trial state: clean vs non-fatal Error} x
	//    {retry-then-match with recovered mid-span panic, finite local-subtree exhaustion,
	//    nested-Filter inner exhaustion, 64-retry cap exhaustion, new Error on second retry}
	//    across {AUTO + Shrink + replay, ASSAY_REPLAY post-EOF prefix continuation, MakeFuzz}.
	{
		type filterModeScenario struct {
			name           string
			expectComplete bool
			buildFilterGen func(drvSite string) *Gen[int64]
		}
		scenarios := []filterModeScenario{
			{
				name:           "retry_then_match_with_telemetry_and_recovered_span_panic",
				expectComplete: true,
				buildFilterGen: func(drvSite string) *Gen[int64] {
					return Custom(func(at *T) int64 {
						panickedOnce := false
						var out int64
						at.filterRetry(discardOrigin{reason: "matrix-retry-match", taintID: "matrix-retry-match"}, func() bool {
							p := at.noteDriverPhase(drvSite, nil, 3)
							at.noteDriverStepExecuted(p, "attempt_op")
							at.noteDriverOpIneligible(p, "attempt_inelig")
							at.noteDriverEarlyStop(p)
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
						p := at.noteDriverPhase(drvSite, nil, 2)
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
						at.filterRetry(discardOrigin{reason: "outer-nested", taintID: "outer-nested"}, func() bool {
							p := at.noteDriverPhase(drvSite, nil, 2)
							at.noteDriverStepExecuted(p, "outer_op")
							tag := at.chooseInt(0, 5, 0, choicetree.DistBiased)
							if tag == 0 {
								return false
							}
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
						p := at.noteDriverPhase(drvSite, nil, 2)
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
						at.filterRetry(discardOrigin{reason: "err-on-retry", taintID: "err-on-retry"}, func() bool {
							p := at.noteDriverPhase(drvSite, nil, 2)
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

		for _, sc := range scenarios {
			contName := "MatrixCont_" + sc.name
			var zeroBuf bytes.Buffer
			spyFlush := newSpyTB(t, contName)
			Check(spyFlush, func(at *T) {
				at.FlushRepro()
				_ = testBoolGen(0.5).Draw(at, "b")
			}, WithChecks(1), WithEagerOutput(&zeroBuf), WithEnv(nil))
			spyFlush.requirePass(t)
			zeroTok, okZero := extractReplayToken(zeroBuf.String())
			if !okZero {
				t.Fatalf("missing 0-event prefix token for %s: %q", contName, zeroBuf.String())
			}

			for _, priorError := range []bool{false, true} {
				fg := sc.buildFilterGen("matrix_drv:" + sc.name)
				expectFail := priorError || sc.name == "new_error_on_second_retry_attempt"
				assertTelemetry := func(label string, st Stats) {
					t.Helper()
					if sc.name == "new_error_on_second_retry_attempt" {
						if st.Driver.Executed["err_retry_op"] != 1 {
							t.Fatalf("%s: failing Filter attempt #2 did not preserve exact 1 Driver step: %+v", label, st.Driver)
						}
					} else if !sc.expectComplete && len(st.Driver.Executed) != 0 {
						t.Fatalf("%s: rejected Filter attempt leaked Driver telemetry: %+v", label, st.Driver)
					}
				}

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
					assertTelemetry(sc.name+"/auto", stAuto)
					spyRep := newSpyTB(t, "MatrixAuto_"+sc.name)
					_ = runProp(spyRep, mapEnv(map[string]string{"ASSAY_REPLAY": tokStr}))
					spyRep.requireFail(t, spyFailProperty, wantSub)
				} else {
					spyAuto.requirePass(t)
					if sc.expectComplete && stAuto.Driver.Executed["attempt_op"] > stAuto.Checks {
						t.Fatalf("Filter retries over-counted Driver telemetry: %+v (checks=%d)", stAuto.Driver, stAuto.Checks)
					}
					assertTelemetry(sc.name+"/auto-pass", stAuto)
				}

				runCont := func(tb TB, tok string) Stats {
					tb.Helper()
					return Check(tb, func(at *T) {
						if priorError {
							at.Error("cont-prior-bug")
						}
						_ = fg.Draw(at, "f_cont")
					}, WithSeed(13), mapEnv(map[string]string{"ASSAY_REPLAY": tok}))
				}
				spyCont := newSpyTB(t, contName)
				stCont := runCont(spyCont, zeroTok)
				if expectFail {
					msgC := spyCont.requireFail(t, spyFailProperty)
					reTok, ok := extractReplayToken(msgC)
					if !ok {
						t.Fatalf("missing re-encoded token in %s", msgC)
					}
					assertTelemetry(sc.name+"/cont", stCont)
					spyCont2 := newSpyTB(t, contName)
					_ = runCont(spyCont2, reTok)
					spyCont2.requireFail(t, spyFailProperty)
				} else {
					spyCont.requirePass(t)
				}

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
			}
		}
	}

	// 1. Unaccepted Filter / inner-Discard rollback vs failing-attempt preservation across direct
	//    Error/Fatal/panic/Goexit, outer-Discard defer Filter panic, inner-Discard defer
	//    panic/Error/Fatal, and nested outer-Goexit + inner-Discard Filter stacks.
	for _, viaInnerDiscard := range []bool{false, true} {
		cleanupsRan := 0
		spyRoll := newSpyTB(t, fmt.Sprintf("TestFilterFullRollback_innerDisc_%v", viaInnerDiscard))
		stRoll := Check(spyRoll, func(at *T) {
			_ = Just(1).Draw(at, "anchor")
			at.Log("prior-kept-log")
			at.Event("prior_kept_lbl")
			at.Target("prior_kept_tgt", 10)
			at.Verdict("prior-kept-verdict")
			at.OnFailure(func() string { return "PRIOR_KEPT_ONFAIL" })
			at.Errorf("prior-error-message")

			_ = Custom(func(inner *T) int {
				inner.Cleanup(func() { cleanupsRan++ })
				inner.Log("speculative-leaked-log")
				inner.Event("speculative_leaked_lbl")
				inner.Target("speculative_leaked_tgt", 99)
				inner.Verdict("speculative-leaked-verdict")
				inner.OnFailure(func() string { return "SPECULATIVE_LEAKED_ONFAIL" })
				m, s := 0, 0
				stepDrv.Run(inner, &m, &s)
				if viaInnerDiscard {
					inner.Discard("inner-explicit-discard")
				}
				return int(inner.chooseInt(0, 2, 0, choicetree.DistBiased))
			}).Filter(func(int) bool { return false }).Draw(at, "unaccepted")
		}, WithChecks(4), WithShrinkTrials(0), WithEnv(nil))

		msgRoll := spyRoll.requireFail(t, spyFailProperty, "prior-error-message", "prior-kept-log", "PRIOR_KEPT_ONFAIL")
		if strings.Contains(msgRoll, "speculative-leaked-log") ||
			strings.Contains(msgRoll, "SPECULATIVE_LEAKED_ONFAIL") ||
			strings.Contains(msgRoll, "drv.Replay(") {
			t.Fatalf("viaInnerDiscard=%v: unaccepted Filter leaked speculative logs/OnFailure:\n%s", viaInnerDiscard, msgRoll)
		}
		if stRoll.Labels["prior_kept_lbl"] != 1 || stRoll.Labels["speculative_leaked_lbl"] != 0 {
			t.Fatalf("viaInnerDiscard=%v: unexpected Stats.Labels=%v", viaInnerDiscard, stRoll.Labels)
		}
		if stRoll.Targets["prior_kept_tgt"] != 10 {
			t.Fatalf("viaInnerDiscard=%v: missing prior_kept_tgt in Stats.Targets=%v", viaInnerDiscard, stRoll.Targets)
		}
		if _, leaked := stRoll.Targets["speculative_leaked_tgt"]; leaked {
			t.Fatalf("viaInnerDiscard=%v: leaked speculative_leaked_tgt in Stats.Targets=%v", viaInnerDiscard, stRoll.Targets)
		}
		if len(stRoll.Driver.Executed) != 0 {
			t.Fatalf("viaInnerDiscard=%v: leaked speculative Driver telemetry=%+v", viaInnerDiscard, stRoll.Driver)
		}
		if cleanupsRan == 0 {
			t.Fatalf("viaInnerDiscard=%v: Filter rolled back registered Cleanup callbacks", viaInnerDiscard)
		}
	}

	assertAttemptPreserved := func(
		label string, spy *spyTB, st Stats,
		presLog, presOnFail, presLbl, presTgt string, wantTgt float64,
		rejLog, rejOnFail, rejLbl, rejTgt string,
		extraWant ...string,
	) {
		t.Helper()
		wants := append([]string{presLog, presOnFail, "Tick.Call()"}, extraWant...)
		msg := spy.requireFail(t, spyFailProperty, wants...)
		if strings.Contains(msg, rejLog) || strings.Contains(msg, rejOnFail) {
			t.Fatalf("%s: leaked rejected attempt diagnostics:\n%s", label, msg)
		}
		if c := strings.Count(msg, "drv.Replay("); c != 1 {
			t.Fatalf("%s: expected exact 1 preserved drv.Replay(...), got %d:\n%s", label, c, msg)
		}
		if st.Labels[presLbl] != 1 || st.Labels[rejLbl] != 0 {
			t.Fatalf("%s: Stats.Labels=%v, want %s:1 only", label, st.Labels, presLbl)
		}
		if st.Targets[presTgt] != wantTgt {
			t.Fatalf("%s: Stats.Targets=%v, want %s:%v", label, st.Targets, presTgt, wantTgt)
		}
		if _, leaked := st.Targets[rejTgt]; leaked {
			t.Fatalf("%s: leaked %s in Stats.Targets=%v", label, rejTgt, st.Targets)
		}
		if st.Driver.Executed["Tick"] != 1 {
			t.Fatalf("%s: Stats.Driver=%+v, want Tick:1", label, st.Driver)
		}
	}

	for _, tc := range []struct {
		kind    string
		outer   bool
		shrink  bool
		wantSub string
	}{
		{"direct-error", false, false, "attempt2-error"},
		{"direct-fatal", false, false, "attempt2-fatal"},
		{"direct-panic", false, false, "attempt2-panic"},
		{"direct-goexit", false, false, "unexpected runtime.Goexit()"},
		{"outer-discard-defer-panic", true, true, "defer-filter-boom-shrunk"},
		{"inner-discard-defer-panic", false, true, "inner-disc-defer-panic-shrunk"},
		{"inner-discard-defer-error", false, true, "inner-disc-defer-err-shrunk"},
		{"inner-discard-defer-fatal", false, true, "inner-disc-defer-fatal-shrunk"},
		{"inner-raw-goexit", false, true, "unexpected runtime.Goexit()"},
	} {
		spyPres := newSpyTB(t, "TestFilterAttemptPreserved_"+tc.kind)
		var rejCount int
		opts := []Option{WithChecks(20), WithSeed(89), WithEnv(nil)}
		if !tc.shrink {
			opts = []Option{WithChecks(5), WithShrinkTrials(0), WithEnv(nil)}
		}
		stPres := Check(spyPres, func(at *T) {
			v := 10
			if tc.shrink {
				v = Range(0, 10).Draw(at, "v")
				if v < 6 {
					return
				}
			} else {
				_ = Just(1).Draw(at, "anchor")
			}
			runFilter := func() {
				_ = Custom(func(inner *T) int {
					var firstAttempt bool
					if tc.shrink {
						firstAttempt = !Bool().draw(inner)
					} else {
						firstAttempt = inner.chooseInt(0, 10, 0, choicetree.DistBiased) == 0
					}
					if firstAttempt {
						rejCount++
						inner.Log("rej-log-" + tc.kind)
						inner.Verdict("rej-verdict-" + tc.kind)
						inner.Event("rej_lbl")
						inner.Target("rej_tgt", 100)
						inner.OnFailure(func() string { return "REJ_ONFAIL_" + tc.kind })
						return -1
					}
					inner.Log("pres-log-" + tc.kind)
					inner.Verdict("pres-verdict-" + tc.kind)
					inner.Event("pres_lbl")
					inner.Target("pres_tgt", 42)
					inner.OnFailure(func() string { return "PRES_ONFAIL_" + tc.kind })
					m, s := 0, 0
					stepDrv.Run(inner, &m, &s)
					switch tc.kind {
					case "direct-error":
						inner.Error("attempt2-error")
						return -1
					case "direct-fatal":
						inner.Fatal("attempt2-fatal")
					case "direct-panic":
						panic("attempt2-panic")
					case "direct-goexit", "inner-raw-goexit":
						runtime.Goexit()
					case "outer-discard-defer-panic":
						if v == 10 {
							panic("defer-filter-boom-initial")
						}
						panic("defer-filter-boom-shrunk")
					default:
						defer func() {
							switch tc.kind {
							case "inner-discard-defer-panic":
								if v == 10 {
									panic("inner-disc-defer-panic-init")
								}
								panic("inner-disc-defer-panic-shrunk")
							case "inner-discard-defer-error":
								if v == 10 {
									inner.Error("inner-disc-defer-err-init")
								} else {
									inner.Error("inner-disc-defer-err-shrunk")
								}
							case "inner-discard-defer-fatal":
								if v == 10 {
									inner.Fatal("inner-disc-defer-fatal-init")
								} else {
									inner.Fatal("inner-disc-defer-fatal-shrunk")
								}
							}
						}()
						inner.Discard("inner-discard-before-defer-fail")
					}
					return 1
				}).Filter(func(x int) bool { return x > 0 }).Draw(at, "failing_filter")
			}
			if tc.outer {
				defer runFilter()
				at.Discard("pre-discard-before-defer-panic")
			}
			runFilter()
		}, opts...)
		if rejCount == 0 {
			t.Fatalf("%s: never exercised rejected attempt #0", tc.kind)
		}
		extra := []string{tc.wantSub}
		if tc.shrink {
			extra = append(extra, "draw v = 6")
		}
		assertAttemptPreserved(
			tc.kind, spyPres, stPres,
			"pres-log-"+tc.kind, "PRES_ONFAIL_"+tc.kind, "pres_lbl", "pres_tgt", 42,
			"rej-log-"+tc.kind, "REJ_ONFAIL_"+tc.kind, "rej_lbl", "rej_tgt",
			extra...,
		)
	}

	// Clean inner.Discard, recover()+Discard with outer-defer sibling Filter, popped-depth pruning,
	// and nested Filter inside defer of raw-Goexit outer Filter (+/- trailing sibling pass defer).
	{
		var padFilterCall func(at *T, pad int, fn func())
		padFilterCall = func(at *T, pad int, fn func()) {
			if pad > 0 {
				padFilterCall(at, pad-1, fn)
				return
			}
			fn()
		}
		for _, withRecover := range []bool{false, true} {
			spyClean := newSpyTB(t, fmt.Sprintf("TestFilterInnerCleanOrRecoveredDiscard_%v", withRecover))
			stClean := Check(spyClean, func(at *T) {
				v := Range(0, 5).Draw(at, "v")
				if v < 3 {
					return
				}
				if withRecover {
					defer func() {
						_ = Custom(func(sib *T) int {
							sib.Event("sib_rolled_back_lbl")
							sib.Discard("sib-disc")
							return 1
						}).Filter(func(x int) bool { return x > 0 }).Draw(at, "sib_f")
					}()
				}
				_ = Custom(func(inner *T) int {
					if withRecover {
						defer func() {
							if r := recover(); r != nil {
								inner.Discard("recovered-in-filter-attempt")
							}
						}()
					}
					inner.Log("rolled-back-inner-disc-log")
					inner.Event("rolled_back_inner_disc_lbl")
					inner.Target("rolled_back_inner_disc_tgt", 77)
					m, s := 0, 0
					stepDrv.Run(inner, &m, &s)
					if withRecover {
						panic("caught-inside-attempt")
					}
					inner.Discard("clean-inner-discard")
					return 1
				}).Filter(func(x int) bool { return x > 0 }).Draw(at, "f")
			}, WithChecks(10), WithSeed(31), WithEnv(nil))
			spyClean.requirePass(t)
			if len(stClean.Labels) != 0 || len(stClean.Targets) != 0 || len(stClean.Driver.Executed) != 0 {
				t.Fatalf("withRecover=%v: inner.Discard inside Filter leaked telemetry: %+v", withRecover, stClean)
			}
		}

		spyPrunePopped := newSpyTB(t, "TestFilterPrunesRecoveredUnwoundScopeDepths")
		Check(spyPrunePopped, func(at *T) {
			_ = Bool().Draw(at, "b")
			for pad := range 8 {
				func() {
					defer func() { _ = recover() }()
					padFilterCall(at, pad, func() {
						_ = Custom(func(*T) int {
							panic("recovered-popped-filter")
						}).Filter(func(int) bool { return true }).Draw(at, "popped_f")
					})
				}()
			}
			defer func() {
				padFilterCall(at, 3, func() {
					_ = Custom(func(inner *T) int {
						inner.Log("PRUNED_DEPTH_MUST_ROLL_BACK_LOG")
						inner.OnFailure(func() string { return "PRUNED_DEPTH_MUST_ROLL_BACK_ONFAIL" })
						inner.Discard("pruned-depth-inner-disc")
						return 0
					}).Filter(func(int) bool { return true }).Draw(at, "after_prune_f")
				})
			}()
			runtime.Goexit()
		}, WithChecks(5), WithShrinkTrials(0), WithEnv(nil))
		msgPrunePopped := spyPrunePopped.requireFail(t, spyFailProperty, "unexpected runtime.Goexit()")
		if strings.Contains(msgPrunePopped, "PRUNED_DEPTH_MUST_ROLL_BACK_LOG") ||
			strings.Contains(msgPrunePopped, "PRUNED_DEPTH_MUST_ROLL_BACK_ONFAIL") {
			t.Fatalf("popped unwoundScopeDepths was not pruned and leaked:\n%s", msgPrunePopped)
		}

		for _, withSiblingPassDefer := range []bool{false, true} {
			name := fmt.Sprintf("TestNestedFilterInnerDiscardInsideOuterGoexitDefer_%v", withSiblingPassDefer)
			spyNestedTwo := newSpyTB(t, name)
			stNestedTwo := Check(spyNestedTwo, func(at *T) {
				v := Range(0, 10).Draw(at, "v")
				if v < 6 {
					return
				}
				_ = Custom(func(outer *T) int {
					outer.Log("outer-filter-preserved-log")
					outer.Verdict("outer-filter-preserved-verdict")
					outer.Event("outer_filter_preserved_lbl")
					outer.Target("outer_filter_preserved_tgt", 42)
					outer.OnFailure(func() string { return "OUTER_FILTER_PRESERVED_ONFAIL" })
					m, s := 0, 0
					stepDrv.Run(outer, &m, &s)
					if withSiblingPassDefer {
						defer func() {
							_ = Just(1).Filter(func(int) bool { return true }).Draw(outer, "sibling_pass_f")
						}()
					}
					defer func() {
						_ = Custom(func(inner *T) int {
							inner.Log("inner-filter-rolled-back-log")
							inner.Verdict("inner-filter-rolled-back-verdict")
							inner.Event("inner_filter_rolled_back_lbl")
							inner.Target("inner_filter_rolled_back_tgt", 99)
							inner.OnFailure(func() string { return "INNER_FILTER_ROLLED_BACK_ONFAIL" })
							inner.Discard("inner-filter-disc")
							return 0
						}).Filter(func(int) bool { return true }).Draw(outer, "inner_f")
					}()
					runtime.Goexit()
					return 1
				}).Filter(func(int) bool { return true }).Draw(at, "outer_f")
			}, WithChecks(20), WithSeed(89), WithEnv(nil))
			assertAttemptPreserved(
				name, spyNestedTwo, stNestedTwo,
				"outer-filter-preserved-log", "OUTER_FILTER_PRESERVED_ONFAIL", "outer_filter_preserved_lbl", "outer_filter_preserved_tgt", 42,
				"inner-filter-rolled-back-log", "INNER_FILTER_ROLLED_BACK_ONFAIL", "inner_filter_rolled_back_lbl", "inner_filter_rolled_back_tgt",
				"unexpected runtime.Goexit()", "draw v = 6",
			)
		}
	}

	// 2. Discard-source + call-site taint isolation & permanent non-discarded tightening
	//    (including ASSAY_VERBOSE=1 logging strictly committed incumbent transitions).
	for _, tc := range []struct {
		name      string
		seed      uint64
		maxX      int
		threshold int
		runSites  func(at *T, site int)
	}{
		{
			name: "direct_sites", seed: 71, maxX: 30, threshold: 11,
			runSites: func(at *T, site int) {
				if site == 1 {
					at.Discard("same")
				} else {
					at.Discard("same")
				}
			},
		},
		{
			name: "noinline_helper_caller_sites", seed: 73, maxX: 20, threshold: 11,
			runSites: func(at *T, site int) {
				if site == 1 {
					testNoinlineDiscardHelper(at)
				} else {
					testNoinlineDiscardHelper(at)
				}
			},
		},
		{
			name: "same_line_closures", seed: 79, maxX: 20, threshold: 9,
			runSites: func(at *T, site int) {
				discArms := [2]func(){func() { at.Discard("same") }, func() { at.Discard("same") }}
				discArms[site]()
			},
		},
	} {
		spySite := newSpyTB(t, "TestShrinkDiscardSiteIsolation_"+tc.name)
		var gotMode, gotX int
		Check(spySite, func(at *T) {
			mode := Range(0, 2).Draw(at, "mode")
			x := Range(0, tc.maxX).Draw(at, "x")
			if mode == 2 && x >= tc.threshold {
				gotMode, gotX = mode, x
				at.Verdict("shared-taint-v-" + tc.name)
				at.Error("taint-bug")
				tc.runSites(at, 1)
			}
			if mode == 1 {
				gotMode, gotX = mode, x
				at.Verdict("shared-taint-v-" + tc.name)
				at.Error("taint-bug")
				tc.runSites(at, 0)
			}
		}, WithChecks(50), WithSeed(tc.seed), WithEnv(nil))
		spySite.requireFail(t, spyFailProperty, "draw mode = 2", fmt.Sprintf("draw x = %d", tc.threshold))
		if gotMode != 2 || gotX != tc.threshold {
			t.Fatalf("%s: cross-tainted across sites: got (%d, %d), want (2, %d)", tc.name, gotMode, gotX, tc.threshold)
		}
	}

	spySameLineFilt := newSpyTB(t, "TestShrinkSameLineFilterConstructorIsolation")
	var slFiltGate int
	Check(spySameLineFilt, func(at *T) {
		gate := Range(0, 10).Draw(at, "gate")
		sameLineOneOf := OneOf(Range(0, 2).Filter(func(int) bool { return false }), Range(0, 5).Filter(func(int) bool { return false }))
		if gate < 5 {
			return
		}
		slFiltGate = gate
		at.Verdict("sameline-filt-v")
		at.Error("sameline-filt-err")
		_ = sameLineOneOf.Draw(at, "v")
	}, WithChecks(20), WithSeed(83), WithEnv(nil))
	msgSLF := spySameLineFilt.requireFail(t, spyFailProperty, "draw gate = 5")
	tokSLF, okSLF := extractReplayToken(msgSLF)
	if !okSLF {
		t.Fatalf("missing replay token: %s", msgSLF)
	}
	decSLF, errSLF := ir.DecodeToken(tokSLF)
	if errSLF != nil {
		t.Fatalf("DecodeToken failed: %v", errSLF)
	}
	sawArm1 := false
	for _, ev := range decSLF.Events {
		if ev.Kind == ir.EvPushSpan && ev.SpanKind == ir.SpanBranch && ev.Tag == "1" {
			sawArm1 = true
		}
	}
	if slFiltGate != 5 || !sawArm1 {
		t.Fatalf("same-line Filter constructors cross-tainted from arm 1 into arm 0: gate=%d events=%+v",
			slFiltGate, decSLF.Events)
	}

	curDrawSite := 0
	sharedTwoSiteFilter := Range(0, 10).Filter(func(v int) bool {
		return curDrawSite == 1 && v >= 3
	})
	spySharedTwoSites := newSpyTB(t, "TestSharedFilterTwoDrawSitesCallTaintIsolation")
	var finalSite1Val int
	Check(spySharedTwoSites, func(at *T) {
		finalSite1Val = -1
		gate := Range(0, 10).Draw(at, "gate")
		if gate < 5 {
			return
		}
		at.Verdict("shared-two-sites-verdict")
		at.Error("pre-two-sites-err")
		curDrawSite = 1
		finalSite1Val = sharedTwoSiteFilter.Draw(at, "site1")
		curDrawSite = 2
		_ = sharedTwoSiteFilter.Draw(at, "site2")
	}, WithChecks(20), WithSeed(97), WithEnv(nil))
	spySharedTwoSites.requireFail(t, spyFailProperty, "pre-two-sites-err", "draw gate = 5", "draw site1 = 3")
	if finalSite1Val != 3 {
		t.Fatalf("shared Filter cross-tainted across distinct .Draw call sites: finalSite1Val=%d, want 3", finalSite1Val)
	}

	discardSameLine := func(at *T) {
		at.Discard("shared-helper-site")
	}
	for _, verbose := range []bool{false, true} {
		envOpt := WithEnv(nil)
		if verbose {
			envOpt = mapEnv(map[string]string{"ASSAY_VERBOSE": "1"})
		}
		spyTight := newSpyTB(t, fmt.Sprintf("TestShrinkPermanentNonDiscardedTightening_%v", verbose))
		var forcedGate, forcedX int
		Check(spyTight, func(at *T) {
			gate := Range(0, 1).Draw(at, "gate")
			x := Range(0, 20).Draw(at, "x")
			if gate == 1 {
				if x >= 12 {
					forcedGate, forcedX = gate, x
					at.Verdict("forced-tighten")
					at.Errorf("init-tainted x=%d", x)
					discardSameLine(at)
				}
				return
			}
			if x >= 5 {
				forcedGate, forcedX = gate, x
				at.Verdict("forced-tighten")
				at.Errorf("clean-tightened x=%d", x)
				return
			}
			if x >= 2 {
				forcedGate, forcedX = gate, x
				at.Verdict("forced-tighten")
				at.Errorf("regressed-tainted x=%d", x)
				discardSameLine(at)
			}
		}, WithChecks(40), WithSeed(23), envOpt)
		spyTight.requireFail(t, spyFailProperty, "draw gate = 0", "draw x = 5")
		if forcedGate != 0 || forcedX != 5 {
			t.Fatalf("verbose=%v: expected permanent tightening to stop at (0, 5), got (%d, %d)", verbose, forcedGate, forcedX)
		}
		if verbose {
			if gotCommits := strings.Count(spyTight.joinedLogs(), "assay: shrink accepted candidate"); gotCommits != 3 {
				t.Fatalf("ASSAY_VERBOSE=1 logged %d accepted candidates, want exact 3:\n%s",
					gotCommits, spyTight.joinedLogs())
			}
		}
	}

	// 3. Fixed-length WithSteps(2, 2) rejecting zero-action deletion, WithSteps(0, 0) 0-event shrink,
	//    and per-layer Driver.Property / loop lineage isolation vs aggregation.
	fix2Drv := NewDriver([]Operation[int, *int]{
		OpIn("AddFixed", func(*int) *Gen[int] { return Range(1, 20) }, func(m *int, v int) { *m += v }, func(_ *T, s *int, v int) { *s += v }),
	}, WithSteps(2, 2))
	spyFix2 := newSpyTB(t, "TestFixedStep2DriverRejectsZeroActionDeletion")
	Check(spyFix2, func(at *T) {
		m, s := 0, 0
		fix2Drv.Run(at, &m, &s)
		at.Error("always-fail-after-fixed-2")
	}, WithChecks(5), WithSeed(31), WithEnv(nil))
	spyFix2.requireFail(t, spyFailProperty, "drv.Replay(t, &m, s,\n      AddFixed.Call(1), // #0\n      AddFixed.Call(1), // #1\n    )")

	zeroStepFailDrv := WithInvariant(
		NewDriver([]Operation[int, *int]{stepOp}, WithSteps(0, 0)),
		func(m *int) int { return *m },
		func(et *T, _ *int, snap int) { et.Errorf("zero-step-init-inv snap=%d", snap) },
	)
	spyZeroStepShrink := newSpyTB(t, "TestZeroStepDriverZeroEventTapeShrink")
	Check(spyZeroStepShrink, zeroStepFailDrv.Property(func() int { return 0 }, func(*T) *int { v := 0; return &v }),
		WithChecks(5), WithShrinkTrials(20), WithEnv(nil))
	spyZeroStepShrink.requireFail(t, spyFailProperty, "zero-step-init-inv snap=0", "drv.Replay(t, &m, s)")

	gatedOp := Op("PropLayerOp", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).
		Pre(func(m *int) bool { return *m > 0 })
	sharedDrvForProp := NewDriver([]Operation[int, *int]{gatedOp}, WithSteps(0, 3))
	newPropSUT := func(*T) *int { v := 0; return &v }
	mkPropLayer := func(initM int) func(*T) {
		return sharedDrvForProp.Property(func() int { return initM }, newPropSUT)
	}
	propActive, propVacuous := mkPropLayer(1), mkPropLayer(0)
	loopDrv := NewDriver([]Operation[int, *int]{stepOp}, WithSteps(0, 3))
	mkLoopLazyPlan := func(initVal int) *Gen[Plan[int, *int]] {
		return Deferred(func() *Gen[Plan[int, *int]] {
			return sharedDrvForProp.GenPlan(func() int { return initVal })
		})
	}
	for _, tc := range []struct {
		name        string
		seed        uint64
		wantVacuity bool
		trial       func(*T)
	}{
		{
			name: "preconstructed_same_factory_line_isolates_vacuous", seed: 41, wantVacuity: true,
			trial: func(at *T) {
				[2]func(*T){propActive, propVacuous}[Range(0, 1).Draw(at, "pick")](at)
			},
		},
		{
			name: "pertrial_same_line_isolates_vacuous", seed: 42, wantVacuity: true,
			trial: func(at *T) {
				pair := [2]func(*T){sharedDrvForProp.Property(func() int { return 1 }, newPropSUT), sharedDrvForProp.Property(func() int { return 0 }, newPropSUT)}
				pair[Range(0, 1).Draw(at, "pick")](at)
			},
		},
		{
			name: "pertrial_single_site_aggregates", seed: 44, wantVacuity: false,
			trial: func(at *T) {
				initVal := Range(0, 1).Draw(at, "init")
				sharedDrvForProp.Property(func() int { return initVal }, newPropSUT)(at)
			},
		},
		{
			name: "driver_run_variable_loop_aggregates", seed: 43, wantVacuity: false,
			trial: func(at *T) {
				for range Range(1, 4).Draw(at, "iters") {
					m, s := 0, 0
					loopDrv.Run(at, &m, &s)
				}
			},
		},
		{
			name: "pertrial_deferred_genplan_loop_aggregates", seed: 61, wantVacuity: false,
			trial: func(at *T) {
				for i := range Range(1, 3).Draw(at, "iters") {
					s := 0
					mkLoopLazyPlan(i%2).Draw(at, "lp").Run(at, &s)
				}
			},
		},
	} {
		spLin := newSpyTB(t, "TestDriverLineage_"+tc.name)
		Check(spLin, tc.trial, WithChecks(20), WithSeed(tc.seed), WithEnv(nil))
		if tc.wantVacuity {
			spLin.requireFail(t, spyFailHealthStatefulVacuity, "stateful-vacuity")
		} else {
			spLin.requirePass(t)
		}
	}

	// 4. Recorded IsActive() and unrecorded !IsActive() adaptive-replay Driver < minSteps enforcement,
	//    immediate Goexit unwinding before post-Run statements, prefix-abort shrinking,
	//    and nested Driver raw-Goexit adaptive shrink replay.
	recFiltDrv := NewDriver([]Operation[int, *int]{
		OpIn("AddPosBefore2",
			func(m *int) *Gen[int] {
				curSteps := *m
				return Range(0, 3).Filter(func(v int) bool { return curSteps < 2 && v > 0 })
			},
			func(m *int, _ int) { *m++ },
			func(_ *T, s *int, v int) { *s += v },
		),
	}, WithSteps(2, 3))
	spyPreErrMinSteps := newSpyTB(t, "TestDriverAdaptiveEarlyFilterDiscardEnforcesMinSteps")
	var finalRecSteps, finalRecSum int
	recPostRunOnUnderflow := false
	Check(spyPreErrMinSteps, func(at *T) {
		gate := Range(0, 10).Draw(at, "gate")
		if gate < 5 {
			return
		}
		at.Verdict("rec-step2-discard-verdict")
		at.Error("pre-driver-nonfatal")
		m, s := 0, 0
		at.Cleanup(func() { finalRecSteps, finalRecSum = m, s })
		recFiltDrv.Run(at, &m, &s)
		if m < 2 {
			recPostRunOnUnderflow = true
		}
		at.Verdict("rec-normal-return-different-verdict")
	}, WithChecks(20), WithSeed(17), WithEnv(nil))
	spyPreErrMinSteps.requireFail(t, spyFailProperty,
		"pre-driver-nonfatal",
		"draw gate = 5",
		"drv.Replay(t, &m, s,\n      AddPosBefore2.Call(1), // #0\n      AddPosBefore2.Call(1), // #1\n    )",
	)
	if finalRecSteps != 2 || finalRecSum != 2 || recPostRunOnUnderflow {
		t.Fatalf("expected recorded IsActive() WithSteps(2, 3) Driver to execute 2 steps (m=2, s=2) without post-Run underflow, got (%d, %d, underflow=%v)",
			finalRecSteps, finalRecSum, recPostRunOnUnderflow)
	}

	// Driver shrink-candidate rejection when executed < minSteps unwinds immediately via Goexit
	// without executing post-Driver.Run statements in the trial body.
	sawMinStepAdaptiveUnderflow := false
	postRunReachedOnUnderflow := false
	minStepOpA := Op("Init", func(m *int) { *m = 1 }, func(*T, *int) {}).Pre(func(m *int) bool { return *m == 0 })
	minStepOpB := Op("Work", func(m *int) { *m++ }, func(et *T, _ *int) {
		et.Errorf("nonfatal-work-bug")
	}).Pre(func(m *int) bool { return *m >= 1 })
	minStepDrv := NewDriver([]Operation[int, *int]{minStepOpA, minStepOpB}, WithSteps(2, 4))
	spyMinStepUnwind := newSpyTB(t, "TestMinStepsShrinkRejectImmediateGoexit")
	Check(spyMinStepUnwind, func(at *T) {
		m, s := 0, 0
		at.Cleanup(func() {
			if at.mode == modeAdaptiveReplay && m < 2 {
				sawMinStepAdaptiveUnderflow = true
			}
		})
		minStepDrv.Run(at, &m, &s)
		if m < 2 {
			postRunReachedOnUnderflow = true
		}
	}, WithChecks(20), WithSeed(7), WithEnv(nil))
	spyMinStepUnwind.requireFail(t, spyFailProperty, "nonfatal-work-bug")
	if !sawMinStepAdaptiveUnderflow || postRunReachedOnUnderflow {
		t.Fatalf("Driver.Run < minSteps shrink reject: sawUnderflow=%v postRunReached=%v, want (true, false)",
			sawMinStepAdaptiveUnderflow, postRunReachedOnUnderflow)
	}

	type unrecM struct{ arm, step, sum int }
	var unrecModelArm, unrecModelSteps, unrecModelSum int
	unrecDrv := NewDriver([]Operation[unrecM, *int]{
		OpIn("StepMode",
			func(m *unrecM) *Gen[int] {
				cur := *m
				return Range(0, 5).Filter(func(v int) bool {
					if cur.arm == 1 {
						return cur.step < 2 && v >= 1
					}
					return v >= 3
				})
			},
			func(m *unrecM, v int) {
				m.step++
				m.sum += v
				unrecModelArm, unrecModelSteps, unrecModelSum = m.arm, m.step, m.sum
			},
			func(_ *T, s *int, v int) { *s += v },
		),
	}, WithSteps(2, 3))
	spyUnrecMinSteps := newSpyTB(t, "TestUnrecordedAdaptiveBranchDriverRejectsEarlyFilterDiscard")
	var finalModelArm, finalModelSteps, finalModelSum int
	Check(spyUnrecMinSteps, func(at *T) {
		unrecModelArm, unrecModelSteps, unrecModelSum = -1, 0, 0
		gate := Range(0, 10).Draw(at, "gate")
		planChoice := OneOf(
			unrecDrv.GenPlan(func() unrecM { return unrecM{arm: 0} }),
			unrecDrv.GenPlan(func() unrecM { return unrecM{arm: 1} }),
		)
		if gate < 5 {
			return
		}
		at.Verdict("unrec-step2-discard-verdict")
		at.Error("pre-branch-nonfatal")
		s := 0
		at.Cleanup(func() { finalModelArm, finalModelSteps, finalModelSum = unrecModelArm, unrecModelSteps, unrecModelSum })
		planChoice.Draw(at, "plan").Run(at, &s)
		at.Verdict("unrec-normal-return-different-verdict")
	}, WithChecks(30), WithSeed(53), WithEnv(nil))
	spyUnrecMinSteps.requireFail(t, spyFailProperty, "pre-branch-nonfatal", "draw gate = 5")
	if finalModelArm != 1 || finalModelSteps != 2 || finalModelSum != 2 {
		t.Fatalf("shrinker accepted unrecorded !IsActive() Driver branch with < minSteps steps: got (%d, %d, %d), want (1, 2, 2)",
			finalModelArm, finalModelSteps, finalModelSum)
	}

	// Unrecorded !IsActive() adaptive branch hitting eligCount == 0 before minSteps also unwinds
	// immediately via Goexit without falling through or executing post-GenPlan statements.
	unrecZeroEligSawInactiveAdaptive := false
	unrecZeroEligPostOrPanic := false
	unrecOnceOp := Op("OnceOnly", func(m *int) { *m++ }, func(*T, *int) {}).
		Pre(func(m *int) bool { return *m == 0 })
	unrecZeroEligDrv := NewDriver([]Operation[int, *int]{unrecOnceOp}, WithSteps(2, 3))
	validArmFailOp := Op("ValidFail", func(m *int) { *m++ }, func(et *T, _ *int) {
		et.Errorf("valid-arm-work-bug")
	})
	validArmFailDrv := NewDriver([]Operation[int, *int]{validArmFailOp}, WithSteps(1, 1))
	unrecZeroEligBranchGen := OneOf(
		Custom(func(gt *T) Plan[int, *int] {
			defer func() {
				if gt.mode == modeAdaptiveReplay && !gt.adaptive.IsActive() {
					unrecZeroEligSawInactiveAdaptive = true
				}
				if recover() != nil {
					unrecZeroEligPostOrPanic = true
				}
			}()
			p := unrecZeroEligDrv.GenPlan(func() int { return 0 }).draw(gt)
			unrecZeroEligPostOrPanic = true
			return p
		}),
		validArmFailDrv.GenPlan(func() int { return 0 }),
	)
	spyUnrecZeroElig := newSpyTB(t, "TestUnrecordedAdaptiveZeroEligImmediateGoexit")
	Check(spyUnrecZeroElig, func(at *T) {
		s := 0
		unrecZeroEligBranchGen.Draw(at, "plan").Run(at, &s)
	}, WithChecks(20), WithSeed(7), WithEnv(nil))
	spyUnrecZeroElig.requireFail(t, spyFailProperty, "valid-arm-work-bug")
	if !unrecZeroEligSawInactiveAdaptive || unrecZeroEligPostOrPanic {
		t.Fatalf("unrecorded !IsActive() eligCount==0 shrink reject: sawInactiveAdaptive=%v postOrPanic=%v, want (true, false)",
			unrecZeroEligSawInactiveAdaptive, unrecZeroEligPostOrPanic)
	}

	for _, mode := range []string{"outer-disc-step-fatal", "outer-disc-step-panic", "outer-disc-step-goexit", "instep-disc-defer-panic", "instep-disc-defer-fatal"} {
		spyPrefixShrink := newSpyTB(t, "TestDriverMinStepsPrefixAbortShrinks_"+mode)
		var curX int
		prefixOp := OpIn("PrefixAbortOp",
			func(*int) *Gen[int] {
				return Custom(func(gt *T) int {
					v := Range(0, 5).draw(gt)
					switch mode {
					case "instep-disc-defer-panic":
						defer func() { panic("instep-defer-panic") }()
						gt.Discard("instep-pre-disc")
					case "instep-disc-defer-fatal":
						defer func() { gt.Fatal("instep-defer-fatal") }()
						gt.Discard("instep-pre-disc")
					}
					return v
				})
			},
			func(m *int, v int) { *m += v + 1 },
			func(et *T, s *int, v int) {
				*s += v + 1
				switch mode {
				case "outer-disc-step-fatal":
					et.Fatalf("step0-fatal x=%d", curX)
				case "outer-disc-step-panic":
					panic("step0-panic")
				case "outer-disc-step-goexit":
					runtime.Goexit()
				}
			},
		)
		prefixDrv := NewDriver([]Operation[int, *int]{prefixOp}, WithSteps(2, 4))
		Check(spyPrefixShrink, func(at *T) {
			x := Range(0, 50).Draw(at, "x")
			if x < 10 {
				return
			}
			curX = x
			at.Verdict("minsteps-prefix-" + mode)
			if strings.HasPrefix(mode, "outer-disc-") {
				defer func() {
					m, s := 0, 0
					prefixDrv.Run(at, &m, &s)
				}()
				at.Discard("outer-pre-discard")
			}
			m, s := 0, 0
			prefixDrv.Run(at, &m, &s)
		}, WithChecks(30), WithSeed(43), WithEnv(nil))
		spyPrefixShrink.requireFail(t, spyFailProperty, "draw x = 10")
	}

	for _, viaRecover := range []bool{false, true} {
		var floorGate int
		floorDrv := NewDriver([]Operation[int, *int]{
			OpIn("StepErrThenStep1Disc",
				func(m *int) *Gen[int] {
					stepIdx := *m
					if !viaRecover {
						return Range(0, 5).Filter(func(int) bool {
							return stepIdx != 1 || floorGate >= 20
						})
					}
					return Custom(func(gt *T) int {
						v := Range(0, 5).draw(gt)
						if stepIdx == 1 && floorGate < 20 {
							defer func() {
								if r := recover(); r != nil {
									gt.Discard("step1-recovered-disc")
								}
							}()
							panic("step1-expected-internal-panic")
						}
						return v
					})
				},
				func(m *int, _ int) { *m++ },
				func(et *T, s *int, _ int) {
					if *s == 0 {
						et.Error("step0-nonfatal-err")
					}
					*s++
				},
			),
		}, WithSteps(2, 3))
		spyFloor := newSpyTB(t, fmt.Sprintf("TestDriverStep0NonFatalThenStep1DiscMinSteps_%v", viaRecover))
		Check(spyFloor, func(at *T) {
			x := Range(0, 50).Draw(at, "x")
			if x < 10 {
				return
			}
			floorGate = x
			at.Verdict("step0-nonfatal-floor")
			m, s := 0, 0
			floorDrv.Run(at, &m, &s)
		}, WithChecks(30), WithSeed(61), WithEnv(nil))
		msgFloor := spyFloor.requireFail(t, spyFailProperty, "step0-nonfatal-err", "draw x = 20")
		if strings.Contains(msgFloor, "panic: <nil>") {
			t.Fatalf("viaRecover=%v: fabricated panic: <nil>:\n%s", viaRecover, msgFloor)
		}
	}

	var innerAdaptiveDiscardHits int
	innerZeroPlanGen := NewDriver([]Operation[int, *int]{
		OpIn("InnerZeroMinDisc",
			func(*int) *Gen[int] {
				return Custom(func(gt *T) int {
					if gt.mode == modeAdaptiveReplay {
						innerAdaptiveDiscardHits++
					}
					gt.Discard("inner-zero-min-disc")
					return 0
				})
			},
			func(m *int, _ int) { *m++ },
			func(_ *T, s *int, _ int) { *s++ },
		),
	}, WithSteps(0, 4), BoundaryLen()).GenPlan(func() int { return 0 })
	outerNestedGoexitDrv := NewDriver([]Operation[int, *int]{
		OpIn("OuterGoexitWithInnerDrvDefer",
			func(*int) *Gen[int] {
				return Custom(func(gt *T) int {
					defer func() { _ = innerZeroPlanGen.draw(gt) }()
					runtime.Goexit()
					return 0
				})
			},
			func(m *int, _ int) { *m++ },
			func(_ *T, s *int, _ int) { *s++ },
		),
	}, WithSteps(2, 2))
	spyNestedDrvShrink := newSpyTB(t, "TestNestedDriverInnerDiscardInOuterGoexitDeferShrinks")
	var finalNestedLen int
	Check(spyNestedDrvShrink, func(at *T) {
		xs := Slice(Just(1), 1, 5, BoundaryLen()).Draw(at, "xs")
		if len(xs) < 3 {
			return
		}
		finalNestedLen = len(xs)
		at.Verdict("nested-drv-goexit-shrink")
		m, s := 0, 0
		outerNestedGoexitDrv.Run(at, &m, &s)
	}, WithChecks(12), WithSeed(43), WithShrinkTrials(4), WithEnv(nil))
	spyNestedDrvShrink.requireFail(t, spyFailProperty, "unexpected runtime.Goexit()")
	if innerAdaptiveDiscardHits == 0 || finalNestedLen != 3 {
		t.Fatalf("nested Driver shrink got adaptiveHits=%d len=%d, want (>0, 3)", innerAdaptiveDiscardHits, finalNestedLen)
	}
}

//go:noinline
func testNoinlineDiscardHelper(at *T) {
	at.Helper()
	at.Discard("helper-pre")
}

func TestMapOfSampleWeightedSiblingSpanBranchAndUniqueCollectionShrinkModels(t *testing.T) {
	// 1. MapOf(Sample(...), Weighted(...)) where Weighted has 1 positive-weight arm at index 2
	//    (omitting its own Choice event so PushSpan(SpanBranch, "2") immediately follows Sample's
	//    Choice(2) with oldTag == itoa(cur)). Sample's LeafChoiceMeta prevents dead-branch pruning
	//    from clobbering Weighted's SpanBranch("2") payload while Sample shrinks "k2" -> "k0" and
	//    Weighted's inner Range(40, 80) shrinks to 55.
	mapSameTag := MapOf(
		Sample("k0", "k1", "k2"),
		Weighted(
			Alt(0, Just(10)),
			Alt(0, Just(20)),
			Alt(5, Range(40, 80)),
		),
		1, 3,
	)
	spySameTag := newSpyTB(t, "TestMapOfSampleWeightedSameTagNonClobber")
	AssertShrinks(spySameTag,
		mapSameTag,
		func(m map[string]int) bool {
			if v, ok := m["k2"]; ok && v >= 55 {
				return true
			}
			if v, ok := m["k0"]; ok && v >= 55 {
				return true
			}
			return false
		},
		func(m map[string]int) bool {
			return len(m) == 1 && m["k0"] == 55
		},
		WithChecks(120), WithSeed(31), WithEnv(nil),
	)
	spySameTag.requirePass(t)

	// 2. MapOf(Sample(...), Weighted(...)) where Weighted has multiple positive-weight arms and
	//    oldTag != itoa(cur) (Sample at arm 2, Weighted at arm 1). Sample shrinks "k2" -> "k0"
	//    while Weighted stays on arm 1 with inner value shrunk to 55 when arm 0 (value 10) cannot
	//    satisfy the failure predicate.
	mapDiffTag := MapOf(
		Sample("k0", "k1", "k2"),
		Weighted(
			Alt(1, Just(10)),
			Alt(5, Range(40, 80)),
		),
		1, 3,
	)
	spyDiffTag := newSpyTB(t, "TestMapOfSampleWeightedDiffTagNonClobber")
	AssertShrinks(spyDiffTag,
		mapDiffTag,
		func(m map[string]int) bool {
			for _, v := range m {
				if v >= 55 {
					return true
				}
			}
			return false
		},
		func(m map[string]int) bool {
			return len(m) == 1 && m["k0"] == 55
		},
		WithChecks(120), WithSeed(37), WithEnv(nil),
	)
	spyDiffTag.requirePass(t)

	// 3. UniqueSlice and MapOf carrying CollectionMeta(true) shrink unsorted witnesses to sorted
	//    minimal values via the 1-trial full-sort probe without burning guaranteed-collision
	//    SpanElement whole-span resets or ReplaceSpan element-deduplication trials.
	spyUniqueSort := newSpyTB(t, "TestUniqueSliceFullSortAndNoCollisionDedup")
	stUnique := Check(spyUniqueSort, func(at *T) {
		xs := UniqueSlice(Range(0, 50), 3, 6).Draw(at, "xs")
		sum := 0
		for _, v := range xs {
			sum += v
		}
		if len(xs) >= 3 && sum >= 30 {
			at.Fatal("unique-sum-30")
		}
	}, WithChecks(80), WithSeed(43), WithEnv(nil))
	spyUniqueSort.requireFail(t, spyFailProperty, "unique-sum-30", "draw xs = []int{0, 1, 29}")
	if stUnique.ShrinkTrials > 42 {
		t.Fatalf("UniqueSlice shrink consumed %d trials, want <= 42", stUnique.ShrinkTrials)
	}

	type uniqueKV struct {
		K, V int
	}
	uniqueKVGen := Custom(func(at *T) uniqueKV {
		k := Range(0, 25).Draw(at, "k")
		v := Range(0, 10).Draw(at, "v")
		return uniqueKV{K: k, V: v}
	})
	spyUnique10 := newSpyTB(t, "TestUniqueSliceBy10NoCollisionResetOrDedupBudget")
	AssertShrinks(spyUnique10,
		UniqueSliceBy(uniqueKVGen, 10, 10, func(e uniqueKV) int { return e.K }),
		func(xs []uniqueKV) bool {
			if len(xs) != 10 {
				return false
			}
			for _, e := range xs {
				if e.V < 1 {
					return false
				}
			}
			return true
		},
		func(xs []uniqueKV) bool {
			if len(xs) != 10 {
				return false
			}
			for i, e := range xs {
				if e != (uniqueKV{K: i, V: 1}) {
					return false
				}
			}
			return true
		},
		WithChecks(120), WithSeed(47), WithShrinkTrials(140), WithEnv(nil),
	)
	spyUnique10.requirePass(t)

	spyMap10 := newSpyTB(t, "TestMapOf10NoCollisionResetOrDedupBudget")
	AssertShrinks(spyMap10,
		MapOf(Range(0, 25), Range(0, 10), 10, 10),
		func(m map[int]int) bool {
			if len(m) != 10 {
				return false
			}
			for _, v := range m {
				if v < 1 {
					return false
				}
			}
			return true
		},
		func(m map[int]int) bool {
			if len(m) != 10 {
				return false
			}
			for k := range 10 {
				if m[k] != 1 {
					return false
				}
			}
			return true
		},
		WithChecks(120), WithSeed(61), WithShrinkTrials(155), WithEnv(nil),
	)
	spyMap10.requirePass(t)

	// 4. Non-unique Slice carrying CollectionMeta(false) runs Tier 3 ReplaceSpan element
	//    deduplication: switching arm 1 -> arm 0 standalone prunes SpanBranch("1") so arm 0's
	//    Range(0, 20) defaults to 0 and passes, leaving only ReplaceSpan copying arm 0(5) onto
	//    the arm 1 element able to minimize [{Arm: 0, A: 5}, {Arm: 1, A: 5, B: 5}] to
	//    [{Arm: 0, A: 5}, {Arm: 0, A: 5}].
	type sliceDedupElem struct {
		Arm  int
		A, B int
	}
	sliceArm0 := Map(Range(0, 20), func(a int) sliceDedupElem {
		return sliceDedupElem{Arm: 0, A: a}
	})
	sliceArm1 := Custom(func(at *T) sliceDedupElem {
		a := Range(0, 20).Draw(at, "a")
		b := Range(0, 20).Draw(at, "b")
		return sliceDedupElem{Arm: 1, A: a, B: b}
	})
	sliceDedupGen := Slice(Weighted(Alt(1, sliceArm0), Alt(12, sliceArm1)), 2, 2)
	sliceFault := func(xs []sliceDedupElem) bool {
		if len(xs) != 2 {
			return false
		}
		hasArm0 := false
		for _, e := range xs {
			if e.Arm == 0 {
				hasArm0 = true
				if e.A < 5 {
					return false
				}
			} else if e.A < 5 || e.B < 5 {
				return false
			}
		}
		return hasArm0
	}
	sliceMinimal := func(xs []sliceDedupElem) bool {
		return len(xs) == 2 &&
			xs[0] == (sliceDedupElem{Arm: 0, A: 5}) &&
			xs[1] == (sliceDedupElem{Arm: 0, A: 5})
	}
	var firstNonMinSlice []sliceDedupElem
	spySliceDedup := newSpyTB(t, "TestSliceNonUniqueReplaceSpanDedup")
	AssertShrinks(spySliceDedup,
		sliceDedupGen,
		func(xs []sliceDedupElem) bool {
			ok := sliceFault(xs)
			if ok && !sliceMinimal(xs) && firstNonMinSlice == nil {
				firstNonMinSlice = slices.Clone(xs)
			}
			return ok
		},
		sliceMinimal,
		WithChecks(120), WithSeed(53), WithEnv(nil),
	)
	if len(firstNonMinSlice) != 2 || firstNonMinSlice[0].Arm == firstNonMinSlice[1].Arm {
		t.Fatalf("expected mixed-arm initial Slice witness, got %+v", firstNonMinSlice)
	}
	spySliceDedup.requirePass(t)

	// 5. Non-unique DepSlice carrying CollectionMeta(false) runs Coarse Step 4 in-place
	//    whole-span target reset on SpanElement: element 0 requires A >= 1 (blocking outer
	//    SpanDraw reset and Tier 3 ReplaceSpan from element 0) and element 1 fails only at
	//    (0, 0) or distinct (A >= 5, B >= 5) (blocking single-primitive shrinking, Tier 2
	//    equal-scalar coupling, and Tier 3 paired-delta transfers), so only SpanElement
	//    whole-span reset can collapse element 1 to (0, 0).
	type depResetPair struct {
		A, B int
	}
	depResetGen := DepSlice(func(at *T, prefix []depResetPair) depResetPair {
		hi := 20
		if len(prefix) > 0 && prefix[0].A > 10 {
			hi = 25
		}
		a := Range(0, hi, Uniform()).Draw(at, "a")
		b := Range(0, hi, Uniform()).Draw(at, "b")
		return depResetPair{A: a, B: b}
	}, 2, 2)
	depFault := func(ps []depResetPair) bool {
		if len(ps) != 2 || ps[0].A < 1 {
			return false
		}
		p1 := ps[1]
		return (p1.A == 0 && p1.B == 0) || (p1.A >= 5 && p1.B >= 5 && p1.A != p1.B)
	}
	depMinimal := func(ps []depResetPair) bool {
		return len(ps) == 2 &&
			ps[0] == (depResetPair{A: 1, B: 0}) &&
			ps[1] == (depResetPair{A: 0, B: 0})
	}
	var firstNonMinDep []depResetPair
	spyDepReset := newSpyTB(t, "TestDepSliceNonUniqueWholeSpanElementReset")
	AssertShrinks(spyDepReset,
		depResetGen,
		func(ps []depResetPair) bool {
			ok := depFault(ps)
			if ok && !depMinimal(ps) && firstNonMinDep == nil {
				firstNonMinDep = slices.Clone(ps)
			}
			return ok
		},
		depMinimal,
		WithChecks(80), WithSeed(59), WithEnv(nil),
	)
	if len(firstNonMinDep) != 2 || firstNonMinDep[1].A < 5 || firstNonMinDep[1].B < 5 {
		t.Fatalf("expected non-zero (A>=5, B>=5) initial DepSlice element 1, got %+v", firstNonMinDep)
	}
	spyDepReset.requirePass(t)
}

func TestCompositionalMetaPropertyOracle(t *testing.T) {
	progs := enumerateLowDepthMetaPrograms()
	progs = append(progs, metaProgram{
		name:   "low_driver_seal_earlystop",
		checks: 20,
		seed:   909,
		root:   &metaNode{kind: metaDriverRun, tag: "es", minSteps: 1, maxSteps: 6},
	})
	progs = append(progs, generateRandomMetaPrograms(0x20261228, 24)...)
	sawExecuted, sawIneligible, sawEarlyStop, sawMidShrinkTightening := false, false, false, false
	for _, prog := range progs {
		t.Run(prog.name, func(t *testing.T) {
			tx := executeMetaProgram(prog)
			auditMetaTranscript(t, tx)
			if len(tx.stats.Driver.Executed) > 0 {
				sawExecuted = true
			}
			if len(tx.stats.Driver.Ineligible) > 0 {
				sawIneligible = true
			}
			if tx.stats.Driver.EarlyStops > 0 {
				sawEarlyStop = true
			}
			if len(tx.acceptedShrinks) >= 2 && tx.acceptedShrinks[0].discarded && !tx.acceptedShrinks[len(tx.acceptedShrinks)-1].discarded {
				sawMidShrinkTightening = true
			}
		})
	}
	if !sawExecuted || !sawIneligible || !sawEarlyStop || !sawMidShrinkTightening {
		t.Fatalf("MetaPropertyOracle corpus missed dimensions: exec=%v inelig=%v early=%v tighten=%v",
			sawExecuted, sawIneligible, sawEarlyStop, sawMidShrinkTightening)
	}
}

type recLiftExpr struct {
	Leaf     int
	Children []recLiftExpr
}

func TestHasReachedMakeFuzzCaptureRecursiveCeilingAndUndoRollbackModels(t *testing.T) {
	// 1. (*T).HasReached across all execution modes:
	//    - AUTO search: false on trial 1 (including after in-trial Event and rejected Filter attempts),
	//      false after discarded trials hitting the label, true on subsequent trials after a prior
	//      completed non-discarded trial committed the label (including inside WithoutDraws and Driver exec),
	//      and drives adaptive unreached-arm search to hit all 16 arms in 16 checks!
	//    - MustExhaust, shrinking, flaky-replay, ASSAY_REPLAY, AssertShrinks, MakeFuzz, and standalone Driver:
	//      always false!
	spyHR := newSpyTB(t, "TestHasReachedLifecycleAndModes")
	trialOrd := 0
	sawTrueAfterCommit := false
	sawTrueInWithoutDraws := false
	sawTrueInDriverExec := false
	hrDrv := NewDriver([]Operation[int, *int]{
		Op("ProbeHR", func(m *int) { *m++ }, func(et *T, _ *int) {
			if et.HasReached("committed_lbl") {
				sawTrueInDriverExec = true
			}
		}),
	}, WithSteps(1, 1))
	Check(spyHR, func(at *T) {
		trialOrd++
		_ = Range(0, 100).Draw(at, "x")
		switch trialOrd {
		case 1:
			// Trial 1 hits "disc_only" then discards -> MUST NOT commit to HasReached!
			if at.HasReached("disc_only") || at.HasReached("committed_lbl") {
				at.Fatalf("trial 1 HasReached unexpectedly true")
			}
			at.Event("disc_only")
			if at.HasReached("disc_only") {
				at.Fatalf("in-progress trial 1 leaked Event into HasReached before commit")
			}
			at.Discard("drop-trial-1")
		case 2:
			if at.HasReached("disc_only") || at.HasReached("committed_lbl") {
				at.Fatalf("trial 2 saw discarded or uncommitted label in HasReached")
			}
			at.Event("committed_lbl")
			if at.HasReached("committed_lbl") {
				at.Fatalf("in-progress trial 2 leaked Event into HasReached before trial completion")
			}
		default:
			if at.HasReached("disc_only") {
				at.Fatalf("discarded label leaked into HasReached on trial %d", trialOrd)
			}
			if !at.HasReached("committed_lbl") {
				at.Fatalf("committed label missing from HasReached on trial %d", trialOrd)
			}
			sawTrueAfterCommit = true
			at.WithoutDraws(func(gt *T) {
				if gt.HasReached("committed_lbl") {
					sawTrueInWithoutDraws = true
				}
			})
			m, s := 0, 0
			hrDrv.Run(at, &m, &s)
		}
	}, WithChecks(3), WithSeed(11), WithEnv(nil))
	spyHR.requirePass(t)
	if !sawTrueAfterCommit || !sawTrueInWithoutDraws || !sawTrueInDriverExec {
		t.Fatalf("HasReached true observations = (%v, %v, %v), want all true",
			sawTrueAfterCommit, sawTrueInWithoutDraws, sawTrueInDriverExec)
	}

	// Adaptive unreached-arm search bias via HasReached hits 16/16 arms in exact 16 checks.
	spyBias16 := newSpyTB(t, "TestHasReachedUnreachedArmBias16")
	stBias16 := Check(spyBias16, func(at *T) {
		weights := make([]WeightedAlt[int], 16)
		for i := range 16 {
			lbl := fmt.Sprintf("arm_%02d", i)
			w := uint32(1)
			if !at.HasReached(lbl) {
				w = 64
			}
			weights[i] = Alt(w, Just(i))
		}
		picked := Weighted(weights...).Draw(at, "arm")
		at.Event(fmt.Sprintf("arm_%02d", picked))
	}, WithChecks(48), WithSeed(5), RequireReached(
		"arm_00", "arm_01", "arm_02", "arm_03", "arm_04", "arm_05", "arm_06", "arm_07",
		"arm_08", "arm_09", "arm_10", "arm_11", "arm_12", "arm_13", "arm_14", "arm_15",
	), WithEnv(nil))
	spyBias16.requirePass(t)
	if len(stBias16.Labels) != 16 {
		t.Fatalf("expected all 16 arms reached, got %d", len(stBias16.Labels))
	}

	// MustExhaust, shrinking, flaky-replay, ASSAY_REPLAY, AssertShrinks, MakeFuzz, and standalone Driver
	// always observe HasReached == false even after prior trials hit the label.
	spyHRMust := newSpyTB(t, "TestHasReachedFalseInMustExhaust")
	Check(spyHRMust, func(at *T) {
		_ = Bool().Draw(at, "b")
		at.Event("me_lbl")
		if at.HasReached("me_lbl") {
			at.Fatalf("MustExhaust returned HasReached=true")
		}
	}, MustExhaust(4), WithEnv(nil))
	spyHRMust.requirePass(t)

	var sawHRDuringShrinkOrFlaky bool
	spyHRShrink := newSpyTB(t, "TestHasReachedFalseDuringShrinkAndFlakyReplay")
	hrShrinkMsg := func() string {
		Check(spyHRShrink, func(at *T) {
			v := Range(0, 20).Draw(at, "v")
			at.Event("hit_before_fail")
			if at.mode != modeAuto && at.HasReached("hit_before_fail") {
				sawHRDuringShrinkOrFlaky = true
			}
			if v >= 5 {
				at.Fatalf("fail-at-%d", v)
			}
		}, WithChecks(10), WithSeed(2), WithEnv(nil))
		return spyHRShrink.requireFail(t, spyFailProperty, "fail-at-5")
	}()
	if sawHRDuringShrinkOrFlaky {
		t.Fatalf("HasReached returned true during shrinking or flaky-replay")
	}
	hrTok, ok := extractReplayToken(hrShrinkMsg)
	if !ok {
		t.Fatalf("missing replay token: %s", hrShrinkMsg)
	}
	spyHRReplay := newSpyTB(t, "TestHasReachedFalseDuringShrinkAndFlakyReplay")
	Check(spyHRReplay, func(at *T) {
		_ = Range(0, 20).Draw(at, "v")
		at.Event("hit_before_fail")
		if at.HasReached("hit_before_fail") {
			t.Errorf("ASSAY_REPLAY returned HasReached=true")
		}
	}, mapEnv(map[string]string{"ASSAY_REPLAY": hrTok}))
	spyHRReplay.requirePass(t)

	spyHRAssertShrinks := newSpyTB(t, "TestHasReachedFalseInAssertShrinks")
	AssertShrinks(spyHRAssertShrinks, Custom(func(at *T) int {
		at.Event("as_lbl")
		if at.HasReached("as_lbl") {
			t.Errorf("AssertShrinks returned HasReached=true")
		}
		return int(at.chooseInt(0, 20, 0, choicetree.DistBiased))
	}), func(v int) bool { return v >= 4 }, func(v int) bool { return v == 4 }, WithSeed(3), WithEnv(nil))
	spyHRAssertShrinks.requirePass(t)

	spyHRFuzz := newSpyTB(t, "TestHasReachedFalseInMakeFuzz")
	runMakeFuzzTarget(spyHRFuzz, func(at *T) {
		at.Event("fuzz_lbl")
		if at.HasReached("fuzz_lbl") {
			at.Fatalf("MakeFuzz returned HasReached=true")
		}
	}, []byte{1, 2})
	spyHRFuzz.requirePass(t)

	spyHRStandalone := newSpyTB(t, "TestHasReachedFalseInStandaloneReplay")
	stOp := Op("StandaloneHR", func(*int) {}, func(et *T, _ *int) {
		et.Event("st_lbl")
		if et.HasReached("st_lbl") {
			t.Errorf("standalone Replay returned HasReached=true")
		}
	})
	stm, sts := 0, 0
	NewDriver([]Operation[int, *int]{stOp}).Replay(spyHRStandalone, &stm, &sts, stOp.Call())
	spyHRStandalone.requirePass(t)

	// 2. MakeFuzz failing-seed draw capture (depth-0 draw <label> = ... + Driver OnFailure replay)
	//    with zero capture on passing seeds, plus non-deterministic fallback to initial failure.
	passingCaptureObserved := false
	spyFuzzPassZeroCap := newSpyTB(t, "TestMakeFuzzPassingSkipsCapture")
	runMakeFuzzTarget(spyFuzzPassZeroCap, func(at *T) {
		if at.captureDraws {
			passingCaptureObserved = true
		}
		_ = Range(0, 50).Draw(at, "cfg")
	}, []byte{12})
	spyFuzzPassZeroCap.requirePass(t)
	if passingCaptureObserved {
		t.Fatalf("passing MakeFuzz enabled captureDraws on hot path")
	}

	fuzzCapOp := OpIn("Add",
		func(*int) *Gen[int] { return Range(1, 20) },
		func(m *int, v int) { *m += v },
		func(et *T, s *int, v int) {
			*s += v
			if *s >= 10 {
				et.Errorf("makefuzz-sum=%d", *s)
			}
		},
	)
	fuzzCapDrv := NewDriver([]Operation[int, *int]{fuzzCapOp}, WithSteps(1, 2))
	spyFuzzFailCap := newSpyTB(t, "TestMakeFuzzFailureCapturesDrawsAndDriverReplay")
	runMakeFuzzTarget(spyFuzzFailCap, func(at *T) {
		tag := String(2, 2, Alphabet("xy")).Draw(at, "tag")
		_ = tag
		m, s := 0, 0
		fuzzCapDrv.Run(at, &m, &s)
	}, []byte{'x', 'y', 15, 0})
	spyFuzzFailCap.requireFail(t, spyFailMakeFuzz,
		"makefuzz-sum=",
		`draw tag = "xy"`,
		"drv.Replay(t, &m, s,\n      Add.Call(",
	)

	// Non-deterministic MakeFuzz target failing on run 1 and passing on run 2 falls back to run 1 failure!
	nonDetRuns := 0
	spyFuzzNonDet := newSpyTB(t, "TestMakeFuzzNonDeterministicFallback")
	runMakeFuzzTarget(spyFuzzNonDet, func(at *T) {
		nonDetRuns++
		runNum := nonDetRuns
		_ = Range(0, 10).Draw(at, "v")
		at.OnFailure(func() string { return fmt.Sprintf("nondet-run-%d", runNum) })
		if runNum == 1 {
			at.Error("transient-first-run-fuzz-bug")
		}
	}, []byte{5})
	spyFuzzNonDet.requireFail(t, spyFailMakeFuzz, "transient-first-run-fuzz-bug", "nondet-run-1")
	if nonDetRuns != 2 {
		t.Fatalf("non-deterministic MakeFuzz ran %d times, want exact 2", nonDetRuns)
	}

	// 3. Recursive 1-step leaf lifting from Slice(self, 1, 2) + WithMaxDepth ceiling stack
	//    across direct, mutually-recursive, and sequentially-nested grammars + Filter rollback + last-wins.
	//    First verify sequentially nested tighter ceiling (WithMaxDepth(8), biasStart=2) entered inside
	//    3 outer Recursive frames (d == 4, ownCeil = 12 < 17) under WithMaxDepth(16) rebases
	//    origin = d - 1 = 3 so its root draw runs at unbiased (effRecDepth=1, effMaxDepth=9).
	innerUnbiasedRoot8 := Recursive(Just(10), func(*Gen[int]) *Gen[int] {
		return Just(20)
	}, WithMaxDepth(8))
	spyOriginRebase := newSpyTB(t, "TestNestedTighterCeilingOriginRebaseUnbiasedRoot")
	var gotOriginRebase int
	runMakeFuzzTarget(spyOriginRebase, func(at *T) {
		outerStep := 0
		outer16 := Recursive(Just(-1), func(self *Gen[int]) *Gen[int] {
			return Custom(func(inner *T) int {
				outerStep++
				if outerStep < 3 {
					return self.draw(inner)
				}
				return innerUnbiasedRoot8.draw(inner)
			})
		}, WithMaxDepth(16))
		gotOriginRebase = outer16.Draw(at, "rebased")
	}, []byte{0x01, 0x01, 0x01, 0x01})
	spyOriginRebase.requirePass(t)
	if gotOriginRebase != 20 {
		t.Fatalf("nested WithMaxDepth(8) root at outer d=3 selected %d, want 20 (unbiased effRecDepth=1)", gotOriginRebase)
	}

	// At exact ceiling equality (ownCeil == parent.ceil: inner WithMaxDepth(8) entered at outer d=8 -> global d=9,
	// ownCeil = 9 + 8 = 17 == 17), pushRecCeiling MUST keep parent.origin == 0 rather than rebasing to unbiased (1, 9).
	spyOriginEqualCeil := newSpyTB(t, "TestNestedEqualCeilingPreservesParentOriginBias")
	var gotOriginEqualCeil int
	runMakeFuzzTarget(spyOriginEqualCeil, func(at *T) {
		outerStep := 0
		outer16Eq := Recursive(Just(-1), func(self *Gen[int]) *Gen[int] {
			return Custom(func(inner *T) int {
				outerStep++
				if outerStep < 8 {
					return self.draw(inner)
				}
				return innerUnbiasedRoot8.draw(inner)
			})
		}, WithMaxDepth(16))
		gotOriginEqualCeil = outer16Eq.Draw(at, "equal_ceil")
	}, []byte{0x01, 27, 27, 27, 27, 27, 0x01, 0x01, 0x01})
	spyOriginEqualCeil.requirePass(t)
	if gotOriginEqualCeil != 10 {
		t.Fatalf("nested WithMaxDepth(8) at exact ceiling equality (d=9, ownCeil=17==17) selected %d, want 10 (parent origin=0 bias)",
			gotOriginEqualCeil)
	}

	recExprGen := Recursive(
		Map(Range(0, 20), func(n int) recLiftExpr { return recLiftExpr{Leaf: n} }),
		func(self *Gen[recLiftExpr]) *Gen[recLiftExpr] {
			return Map(Slice(self, 1, 2), func(ch []recLiftExpr) recLiftExpr { return recLiftExpr{Children: ch} })
		},
	)
	var exprMaxLeaf func(e recLiftExpr) int
	exprMaxLeaf = func(e recLiftExpr) int {
		best := e.Leaf
		for _, c := range e.Children {
			best = max(best, exprMaxLeaf(c))
		}
		return best
	}
	spyRecLift := newSpyTB(t, "TestRecursiveOneStepLeafLiftingFromMin1Slice")
	AssertShrinks(spyRecLift,
		recExprGen,
		func(e recLiftExpr) bool { return exprMaxLeaf(e) >= 7 },
		func(e recLiftExpr) bool { return len(e.Children) == 0 && e.Leaf == 7 },
		WithChecks(60), WithSeed(17), WithEnv(nil),
	)
	spyRecLift.requirePass(t)

	// Left-to-right last-wins precedence on WithMaxDepth and direct maxDepth=64 support
	// (counting 0-based recursive expansions via Just(0) + 1 per step):
	chainExpansionsGen := func(opts ...DeferredOption) *Gen[int] {
		var self *Gen[int]
		self = Deferred(func() *Gen[int] {
			return Weighted(
				Alt(1, Just(0)),
				Alt(1000, Map(self, func(d int) int { return d + 1 })),
			)
		}, opts...)
		return self
	}
	gLast3 := chainExpansionsGen(WithMaxDepth(12), WithMaxDepth(3))
	gLast64 := chainExpansionsGen(WithMaxDepth(2), WithMaxDepth(64))
	maxExp3, maxExp64 := 0, 0
	spyDepthLW := newSpyTB(t, "TestWithMaxDepthLastWinsAndAbove16")
	Check(spyDepthLW, func(at *T) {
		e3 := gLast3.Draw(at, "e3")
		e64 := gLast64.Draw(at, "e64")
		if e3 > 3 || e64 > 64 {
			at.Fatalf("exceeded configured WithMaxDepth expansions: e3=%d e64=%d", e3, e64)
		}
		maxExp3 = max(maxExp3, e3)
		maxExp64 = max(maxExp64, e64)
	}, WithChecks(40), WithSeed(23), WithEnv(nil))
	spyDepthLW.requirePass(t)
	if maxExp3 != 3 || maxExp64 <= 16 {
		t.Fatalf("WithMaxDepth last-wins / >16 expansions failed: maxExp3=%d (want 3), maxExp64=%d (want > 16)",
			maxExp3, maxExp64)
	}

	// Direct deterministic verification that default Recursive and Deferred (no WithMaxDepth) reach
	// and clamp strictly at exact 16 recursive expansions (17 SpanRecursive frames, effMaxDepth == 17,
	// MakeFuzz max biased remainder 27 == 2*14 - 1), and WithMaxDepth(64) on both Recursive and Deferred
	// reaches and clamps strictly at exact 64 recursive expansions (65 SpanRecursive frames,
	// effMaxDepth == 65, MakeFuzz max biased remainder 99 == 2*50 - 1):
	defaultRec16Gen := Recursive(Just(0), func(self *Gen[int]) *Gen[int] {
		return Map(self, func(n int) int { return n + 1 })
	})
	var gotDefaultRec16 int
	spyDefaultRec16 := newSpyTB(t, "TestDefaultRecursiveReachesExact16Expansions")
	runMakeFuzzTarget(spyDefaultRec16, func(at *T) {
		gotDefaultRec16 = defaultRec16Gen.Draw(at, "def_rec16")
	}, bytes.Repeat([]byte{27}, 128))
	spyDefaultRec16.requirePass(t)
	if gotDefaultRec16 != 16 {
		t.Fatalf("default Recursive max expansions = %d, want exact 16", gotDefaultRec16)
	}

	defaultRecWeightedGen := Recursive(Just(0), func(self *Gen[int]) *Gen[int] {
		return Map(self, func(n int) int { return n + 1 })
	}, WithWeights(1, 1000))
	maxDefaultRecCheck := 0
	maxDefaultRecFrames := 0
	spyDefaultRecCheck := newSpyTB(t, "TestDefaultRecursiveCheckReachesAndClampsAt16Expansions")
	stDefaultRecCheck := Check(spyDefaultRecCheck, func(at *T) {
		e := defaultRecWeightedGen.Draw(at, "def_rec_chk")
		frames := countSpanKind(at.tape.Events, ir.SpanRecursive)
		if e < 0 || e > 16 || frames != e+1 {
			at.Fatalf("default Recursive Check expansions=%d frames=%d, want 0<=e<=16 and frames==e+1", e, frames)
		}
		maxDefaultRecCheck = max(maxDefaultRecCheck, e)
		maxDefaultRecFrames = max(maxDefaultRecFrames, frames)
	}, WithChecks(40), WithSeed(29), WithEnv(nil))
	spyDefaultRecCheck.requirePass(t)
	if maxDefaultRecCheck != 16 || maxDefaultRecFrames != 17 || !stDefaultRecCheck.Exhausted || stDefaultRecCheck.Checks != 17 {
		t.Fatalf("default Recursive Check clamping mismatch: maxExp=%d (want 16), maxFrames=%d (want 17), stats=%+v",
			maxDefaultRecCheck, maxDefaultRecFrames, stDefaultRecCheck)
	}

	oneOfChainExpansionsGen := func(opts ...DeferredOption) *Gen[int] {
		var self *Gen[int]
		self = Deferred(func() *Gen[int] {
			return OneOf(
				Just(0),
				Map(self, func(n int) int { return n + 1 }),
			)
		}, opts...)
		return self
	}
	defaultDef16Gen := oneOfChainExpansionsGen()
	var gotDefaultDef16 int
	spyDefaultDef16 := newSpyTB(t, "TestDefaultDeferredReachesExact16Expansions")
	runMakeFuzzTarget(spyDefaultDef16, func(at *T) {
		gotDefaultDef16 = defaultDef16Gen.Draw(at, "def_def16")
	}, bytes.Repeat([]byte{27}, 128))
	spyDefaultDef16.requirePass(t)
	if gotDefaultDef16 != 16 {
		t.Fatalf("default Deferred max expansions = %d, want exact 16", gotDefaultDef16)
	}

	exact64Gen := Recursive(Just(0), func(self *Gen[int]) *Gen[int] {
		return Map(self, func(n int) int { return n + 1 })
	}, WithMaxDepth(64))
	exact64DefGen := oneOfChainExpansionsGen(WithMaxDepth(64))
	var gotExact64, gotExact64Def int
	spyExact64 := newSpyTB(t, "TestWithMaxDepth64ReachesExact64Expansions")
	runMakeFuzzTarget(spyExact64, func(at *T) {
		gotExact64 = exact64Gen.Draw(at, "exact64")
	}, bytes.Repeat([]byte{99}, 128))
	spyExact64.requirePass(t)
	spyExact64Def := newSpyTB(t, "TestDeferredWithMaxDepth64ReachesExact64Expansions")
	runMakeFuzzTarget(spyExact64Def, func(at *T) {
		gotExact64Def = exact64DefGen.Draw(at, "exact64_def")
	}, bytes.Repeat([]byte{99}, 128))
	spyExact64Def.requirePass(t)
	if gotExact64 != 64 || gotExact64Def != 64 {
		t.Fatalf("WithMaxDepth(64) max expansions: rec=%d def=%d, want exact 64 and 64", gotExact64, gotExact64Def)
	}

	// Mutual recursion A(maxDepth=10) <-> B(maxDepth=4) enforces B's tighter ceiling (2 + 4 = 6 total frames!),
	// while sequential field nesting inside Outer(maxDepth=6, 7 frames) grants Field(maxDepth=3) its 3-expansion
	// budget (4 frames) when outer remaining budget permits, and clamps Field(maxDepth=5) when outer remaining
	// budget is tighter, preserving exact recCeilStack across Filter retry rewinds!
	chainFramesGen := func(opts ...DeferredOption) *Gen[int] {
		var self *Gen[int]
		self = Deferred(func() *Gen[int] {
			return Weighted(
				Alt(1, Just(1)),
				Alt(1000, Map(self, func(d int) int { return d + 1 })),
			)
		}, opts...)
		return self
	}
	var mutA, mutB *Gen[int]
	mutA = Deferred(func() *Gen[int] {
		return Weighted(Alt(1, Just(1)), Alt(1000, Map(mutB, func(d int) int { return d + 1 })))
	}, WithMaxDepth(10))
	mutB = Deferred(func() *Gen[int] {
		return Weighted(Alt(1, Just(1)), Alt(1000, Map(mutA, func(d int) int { return d + 1 })))
	}, WithMaxDepth(4))

	field3 := chainFramesGen(WithMaxDepth(3))
	field5 := chainFramesGen(WithMaxDepth(5))
	filteredField3 := Custom(func(at *T) int {
		attempt := 0
		var out int
		at.filterRetry(discardOrigin{reason: "ceil-rewind", taintID: "ceil-rewind"}, func() bool {
			attempt++
			d := field3.draw(at)
			if attempt == 1 && at.mode == modeAuto {
				return false
			}
			out = d
			return true
		})
		return out
	})
	type nestedBudgets struct {
		outerDepth int
		sub3       int
		sub5AtEnd  int
	}
	var outer6 *Gen[nestedBudgets]
	outer6 = Deferred(func() *Gen[nestedBudgets] {
		return Weighted(
			Alt(1, Custom(func(at *T) nestedBudgets {
				// At outer terminal forced base arm (d == 7, outer ceiling == 7), remaining outer budget is 0,
				// so nested field5 enters at d == 8 > parent.ceil (7) and is clamped to 1 frame (0 expansions)!
				s5 := field5.draw(at)
				return nestedBudgets{outerDepth: 1, sub3: 1, sub5AtEnd: s5}
			})),
			Alt(1000, Custom(func(at *T) nestedBudgets {
				s3 := filteredField3.draw(at)
				ch := outer6.draw(at)
				return nestedBudgets{
					outerDepth: ch.outerDepth + 1,
					sub3:       max(s3, ch.sub3),
					sub5AtEnd:  ch.sub5AtEnd,
				}
			})),
		)
	}, WithMaxDepth(6))

	maxMutDepth, maxSub3 := 0, 0
	spyCeilStack := newSpyTB(t, "TestMutualAndSequentialCeilingStackWithFilterRewind")
	Check(spyCeilStack, func(at *T) {
		md := mutA.Draw(at, "mut")
		if md > 6 {
			at.Fatalf("mutual recursion A(10)<->B(4) exceeded frame ceiling 6: got %d", md)
		}
		maxMutDepth = max(maxMutDepth, md)

		nb := outer6.Draw(at, "outer6")
		wantMaxSub5 := max(1, 7-nb.outerDepth)
		if nb.outerDepth > 7 || nb.sub3 > 4 || nb.sub5AtEnd > wantMaxSub5 {
			at.Fatalf("sequential ceiling violated: %+v (want outer<=7, sub3<=4, sub5AtEnd<=%d)", nb, wantMaxSub5)
		}
		if len(at.recCeilStack) != 0 || at.recSpanDepth != 0 {
			at.Fatalf("leaked recCeilStack=%v recSpanDepth=%d", at.recCeilStack, at.recSpanDepth)
		}
		maxSub3 = max(maxSub3, nb.sub3)
	}, WithChecks(35), WithSeed(31), WithEnv(nil))
	spyCeilStack.requirePass(t)
	if maxMutDepth != 6 || maxSub3 != 4 {
		t.Fatalf("ceiling budgets under-explored: maxMutDepth=%d (want 6), maxSub3=%d (want 4)", maxMutDepth, maxSub3)
	}

	// 4. Undo-logged Filter / UniqueSlice rollback & preservation of Classify/Event and Target:
	//    - Rejected inner and outer Filter attempts undo newly added labels, restore overwritten peak targets,
	//      delete newly inserted target keys, and reset trialTargets back to nil when rewound to len == 0
	//      (so Stats.Targets remains nil when all Target calls were rolled back!).
	spyUndoNilTargets := newSpyTB(t, "TestUndoLogResetsTargetsToNilWhenAllRolledBack")
	stUndoNil := Check(spyUndoNilTargets, func(at *T) {
		attempt := 0
		v := Custom(func(inner *T) int {
			attempt++
			x := int(inner.chooseInt(0, 10, 0, choicetree.DistBiased))
			if attempt == 1 {
				inner.Event("rolled_back_outer_lbl")
				inner.Target("rolled_back_tgt", 42.0)
				inner.Target("rolled_back_tgt", math.NaN())
				// Nested Filter that ACCEPTS on attempt 1 before outer Filter rejects!
				_ = Custom(func(deep *T) int {
					deep.Event("rolled_back_nested_accepted_lbl")
					deep.Target("rolled_back_nested_tgt", 99.0)
					return 1
				}).Filter(func(int) bool { return true }).draw(inner)
				return -1
			}
			return x
		}).Filter(func(x int) bool { return x >= 0 }).Draw(at, "v")
		if v < 0 {
			at.Fatalf("negative v=%d", v)
		}
		if at.trialTargets != nil {
			at.Fatalf("rewound trialTargets was non-nil empty map: %#v", at.trialTargets)
		}
	}, WithChecks(5), WithSeed(9), WithEnv(nil))
	spyUndoNilTargets.requirePass(t)
	if stUndoNil.Targets != nil || len(stUndoNil.Labels) != 0 {
		t.Fatalf("rolled-back undo log leaked Targets=%#v or Labels=%#v (want both nil/empty)",
			stUndoNil.Targets, stUndoNil.Labels)
	}

	spyUndoOverwrite := newSpyTB(t, "TestUndoLogRestoresOverwrittenTargetAndPreExistingLabel")
	stUndoOver := Check(spyUndoOverwrite, func(at *T) {
		at.Event("pre_existing_lbl")
		at.Target("shared_score", 10.0)
		attempt := 0
		_ = Custom(func(inner *T) int {
			attempt++
			_ = inner.chooseInt(0, 10, 0, choicetree.DistBiased)
			if attempt == 1 {
				inner.Event("pre_existing_lbl")
				inner.Event("speculative_lbl")
				inner.Target("shared_score", 5.0)   // lower than 10.0 (no-op)
				inner.Target("shared_score", 100.0) // overwrites 10.0 -> 100.0
				inner.Target("shared_score", 250.0) // overwrites 100.0 -> 250.0 (LIFO must restore 10.0!)
				inner.Target("speculative_only", 88.0)
				return -1
			}
			inner.Event("accepted_lbl")
			inner.Target("shared_score", 25.0)
			return 1
		}).Filter(func(x int) bool { return x > 0 }).Draw(at, "f")
	}, WithChecks(4), WithSeed(12), WithEnv(nil))
	spyUndoOver := spyUndoOverwrite
	spyUndoOver.requirePass(t)
	if stUndoOver.Labels["pre_existing_lbl"] != 4 || stUndoOver.Labels["accepted_lbl"] != 4 ||
		stUndoOver.Labels["speculative_lbl"] != 0 || stUndoOver.Targets["shared_score"] != 25.0 {
		t.Fatalf("overwritten undo rollback mismatch: Labels=%+v Targets=%+v",
			stUndoOver.Labels, stUndoOver.Targets)
	}
	if _, leaked := stUndoOver.Targets["speculative_only"]; leaked {
		t.Fatalf("leaked speculative_only target key: %+v", stUndoOver.Targets)
	}

	// 5. Rejected post-replay EvalResult.Realized deduplication in both Check and AssertShrinks:
	//    When gate == 0 clamps x from >10 down to 10 (realizing [gate=0, x=10]), memoizing Realized
	//    ensures that once the incumbent shrinks to [gate=1, x=10], the subsequent [gate=0, x=10]
	//    candidate hits s.visited and is never re-evaluated!
	clampingDepGen := Custom(func(at *T) [2]int64 {
		gate := at.chooseInt(0, 1, 0, choicetree.DistBiased)
		maxX := int64(10)
		if gate == 1 {
			maxX = 11
		}
		x := at.chooseInt(0, maxX, 0, choicetree.DistBiased)
		return [2]int64{gate, x}
	})

	gate0X10HitsAS := 0
	shrinkingAS := false
	spyRealizedAS := newSpyTB(t, "TestAssertShrinksRealizedTapeMemoization")
	AssertShrinks(spyRealizedAS,
		clampingDepGen,
		func(pair [2]int64) bool {
			if shrinkingAS && pair == [2]int64{0, 10} {
				gate0X10HitsAS++
			}
			isFault := pair[0] == 1 && pair[1] >= 10
			if isFault && pair[1] > 10 {
				shrinkingAS = true
			}
			return isFault
		},
		func(pair [2]int64) bool {
			return pair == [2]int64{1, 10}
		},
		WithChecks(40), WithSeed(7), WithEnv(nil),
	)
	spyRealizedAS.requirePass(t)
	if gate0X10HitsAS != 1 {
		t.Fatalf("AssertShrinks evaluated realized [0, 10] %d times during shrinking, want exact 1", gate0X10HitsAS)
	}

	gate0X10HitsCheck := 0
	spyRealizedCheck := newSpyTB(t, "TestCheckRealizedTapeMemoization")
	Check(spyRealizedCheck, func(at *T) {
		pair := clampingDepGen.Draw(at, "pair")
		if at.mode == modeAdaptiveReplay && pair == [2]int64{0, 10} {
			gate0X10HitsCheck++
		}
		if pair[0] == 1 && ((at.mode == modeAuto && pair[1] == 11) || (at.mode != modeAuto && pair[1] >= 10)) {
			at.Verdict("dep-clamp-bug")
			at.Fatalf("dep fail: %v", pair)
		}
	}, WithChecks(40), WithSeed(7), WithEnv(nil))
	spyRealizedCheck.requireFail(t, spyFailProperty, "draw pair = [2]int64{1, 10}")
	if gate0X10HitsCheck != 1 {
		t.Fatalf("Check evaluated realized [0, 10] %d times during shrinking, want exact 1", gate0X10HitsCheck)
	}
}

type (
	modelNamedFloat64   float64
	modelNamedComplex64 complex64
	modelSelfPtr        *modelSelfPtr
	modelNonEmptyIface  interface{ Marker() }
	modelZeroGoSlice    []struct{}
	modelNilSafeSliceGS []int
	modelNilSafeMapGS   map[string]int
	modelValGoStr       struct{ V int }
	modelPtrGoStr       struct{ V int }
	modelCycGoStr       struct {
		Label string
		Next  *modelCycGoStr
	}
	modelChainBox struct {
		Back *modelCycGoStr
	}
	modelDeepGoStr struct {
		Mid *modelChainBox
	}
	modelValInfiniteGoStr int
)

func (z modelZeroGoSlice) GoString() string {
	return fmt.Sprintf("zeroSlice(%d)", len(z))
}

func (s modelNilSafeSliceGS) GoString() string {
	if s == nil {
		return "nilSliceGS()"
	}
	return fmt.Sprintf("sliceGS(%d)", len(s))
}

func (m modelNilSafeMapGS) GoString() string {
	if m == nil {
		return "nilMapGS()"
	}
	return fmt.Sprintf("mapGS(%d)", len(m))
}

func (v modelValGoStr) GoString() string {
	return fmt.Sprintf("valGS(%d)", v.V)
}

func (p *modelPtrGoStr) GoString() string {
	if p == nil {
		return "ptrGS(nil)"
	}
	return fmt.Sprintf("ptrGS(%d)", p.V)
}

func (c *modelCycGoStr) GoString() string {
	return "cycGS(" + c.Label + " -> " + FormatValue(c.Next) + ")"
}

func (d *modelDeepGoStr) GoString() string {
	return "deepGS(" + FormatValue(d.Mid) + ")"
}

func (v modelValInfiniteGoStr) GoString() string {
	return "loop(" + FormatValue(v) + ")"
}

type modelInlineInner struct {
	X int
}

type modelInlineOuter struct {
	Inl modelInlineInner
	Ptr *modelInlineInner
}

type modelDAGNode struct {
	ID   int
	L, R *modelDAGNode
}

type modelUnexportedHolder struct {
	Public int
	hidden modelValGoStr
	atom   *atomic.Pointer[int]
}

type modelMultiLineGS string

func (m modelMultiLineGS) GoString() string {
	return string(m)
}

type modelNamedVoidFunc func()

func TestFormatValueGroundTruthDAGsCyclesAndAllKindsModels(t *testing.T) {
	// 1. Finite discrete ground-truth matrix across nil, typed nils, pointer partitions,
	//    scalars, floats (NaN, +/-Inf), complex numbers, channels, funcs, unsafe.Pointer,
	//    unexported fields, non-empty interfaces, and GoStringer dispatch.
	intVal := 42
	intPtr := &intVal
	strVal := "hello"
	var nilIntSlice []int
	var nilStrMap map[string]int
	nonNilEmptySlice := []int{}
	nonNilEmptyMap := map[string]int{}
	var anyNil any
	var anySeven any = 7
	var fnNil func(int) bool
	fnLive := func(v int) bool { return v > 0 }
	var chBothNil chan int
	var chRecvNil <-chan string
	var chSendNil chan<- bool
	var chNestedNil chan (<-chan int)
	chLive := make(chan int)
	arr2 := [2]int{10, 20}

	holderZero := modelUnexportedHolder{
		Public: 1,
		hidden: modelValGoStr{V: 9},
		atom:   new(atomic.Pointer[int]),
	}

	holderLive := modelUnexportedHolder{
		Public: 2,
		hidden: modelValGoStr{V: 8},
		atom:   new(atomic.Pointer[int]),
	}
	holderLive.atom.Store(&intVal)

	var nonEmptyIfSlice []modelNonEmptyIface
	nonEmptyIfSlice = []modelNonEmptyIface{nil}

	var nilValGSPtr *modelValGoStr
	var nilPtrGSPtr *modelPtrGoStr

	exactCases := []struct {
		name string
		val  any
		want string
	}{
		{"untyped_nil", nil, "nil"},
		{"bool_true", true, "true"},
		{"int_neg", -17, "-17"},
		{"uint_hex", uint64(0x2a), "0x2a"},
		{"byte_slice_nil", []byte(nil), "[]byte(nil)"},
		{"byte_slice_empty", []byte{}, "[]byte{}"},
		{"byte_slice_vals", []byte{0x01, 0xab}, "[]byte{0x1, 0xab}"},
		{"float64_finite", 3.25, "3.25"},
		{"float64_nan", math.NaN(), "math.NaN()"},
		{"float64_pos_inf", math.Inf(1), "math.Inf(1)"},
		{"float64_neg_inf", math.Inf(-1), "math.Inf(-1)"},
		{"float32_nan", float32(math.NaN()), "float32(math.NaN())"},
		{"float32_pos_inf", float32(math.Inf(1)), "float32(math.Inf(1))"},
		{"named_float64_neg_inf", modelNamedFloat64(math.Inf(-1)), "assay.modelNamedFloat64(math.Inf(-1))"},
		{"complex128_pos_imag", complex(1.5, 2.5), "(1.5+2.5i)"},
		{"complex128_neg_imag", complex(1.5, -2.5), "(1.5-2.5i)"},
		{"complex128_nan_real", complex(math.NaN(), 2), "complex(math.NaN(), 2)"},
		{"complex64_inf_imag", complex64(complex(1, math.Inf(-1))), "complex(1, float32(math.Inf(-1)))"},
		{"named_complex64_nan", modelNamedComplex64(complex(float32(math.NaN()), float32(math.Inf(1)))), "assay.modelNamedComplex64(complex(float32(math.NaN()), float32(math.Inf(1))))"},
		{"nil_ptr", (*int)(nil), "(*int)(nil)"},
		{"ptr_scalar_int", &intVal, "&[]int{42}[0]"},
		{"ptr_scalar_str", &strVal, `&[]string{"hello"}[0]`},
		{"ptr_to_ptr", &intPtr, "&[]*int{&[]int{42}[0]}[0]"},
		{"ptr_to_nil_slice", &nilIntSlice, "&[][]int{[]int(nil)}[0]"},
		{"ptr_to_nil_map", &nilStrMap, "&[]map[string]int{map[string]int(nil)}[0]"},
		{"ptr_to_non_nil_slice", &nonNilEmptySlice, "&[]int{}"},
		{"ptr_to_non_nil_map", &nonNilEmptyMap, "&map[string]int{}"},
		{"ptr_to_array", &arr2, "&[2]int{10, 20}"},
		{"ptr_to_any_nil", &anyNil, "&[]any{nil}[0]"},
		{"ptr_to_any_int", &anySeven, "&[]any{7}[0]"},
		{"ptr_to_nil_func", &fnNil, "&[]func(int) bool{(func(int) bool)(nil)}[0]"},
		{"func_nil", fnNil, "(func(int) bool)(nil)"},
		{"func_live", fnLive, "<func(int) bool>"},
		{"chan_both_nil", chBothNil, "(chan int)(nil)"},
		{"chan_recv_nil", chRecvNil, "(<-chan string)(nil)"},
		{"chan_send_nil", chSendNil, "(chan<- bool)(nil)"},
		{"chan_nested_recv_nil", chNestedNil, "(chan (<-chan int))(nil)"},
		{"chan_live", chLive, "<chan int>"},
		{"anon_struct_empty", struct{}{}, "struct {}{}"},
		{"non_empty_iface_slice", nonEmptyIfSlice, "[]assay.modelNonEmptyIface{nil}"},
		{"unnamed_non_empty_iface_slice", []interface{ Marker() }{nil}, "[]interface { Marker() }{nil}"},
		{"nil_safe_slice_gostringer", modelNilSafeSliceGS(nil), "nilSliceGS()"},
		{"nil_safe_map_gostringer", modelNilSafeMapGS(nil), "nilMapGS()"},
		{"interface_key_tiebreak_map", map[any]int{int64(1): 10, int32(1): 20}, "map[any]int{1: 20, 1: 10}"},
		{"zero_sized_elem_slice", make([]struct{}, 2), "[]struct {}{struct {}{}, struct {}{}}"},
		{"zero_sized_gostring_slice", modelZeroGoSlice(make([]struct{}, 3)), "zeroSlice(3)"},
		{"val_gostringer", modelValGoStr{V: 5}, "valGS(5)"},
		{"nil_ptr_val_gostringer_guarded", nilValGSPtr, "(*assay.modelValGoStr)(nil)"},
		{"nil_ptr_ptr_gostringer_callable", nilPtrGSPtr, "ptrGS(nil)"},
		{"live_ptr_ptr_gostringer", &modelPtrGoStr{V: 6}, "ptrGS(6)"},
		{"unexported_with_nil_unsafe_ptr", holderZero, "assay.modelUnexportedHolder{Public: 1, hidden: assay.modelValGoStr{V: 9}, atom: &atomic.Pointer[int]{_: [0]*int{}, _: atomic.noCopy{}, v: (unsafe.Pointer)(nil)}}"},
		{"unexported_with_live_unsafe_ptr", holderLive, "assay.modelUnexportedHolder{Public: 2, hidden: assay.modelValGoStr{V: 8}, atom: &atomic.Pointer[int]{_: [0]*int{}, _: atomic.noCopy{}, v: <unsafe.Pointer>}}"},
		{"nil_slice_void_func", ([]func())(nil), "([]func())(nil)"},
		{"nil_slice_func_returning_void_func", ([]func() func())(nil), "([]func() func())(nil)"},
		{"nil_slice_func_returning_ptr_void_func", ([]func() *func())(nil), "([]func() *func())(nil)"},
		{"nil_slice_recv_chan_void_func", ([]<-chan func())(nil), "([]<-chan func())(nil)"},
		{"nil_slice_send_chan_void_func", ([]chan<- func())(nil), "([]chan<- func())(nil)"},
		{"nil_slice_both_chan_void_func", ([]chan func())(nil), "([]chan func())(nil)"},
		{"nil_slice_both_chan_recv_chan_void_func", ([]chan (<-chan func()))(nil), "[]chan (<-chan func())(nil)"},
		{"nil_slice_array_void_func", ([][2]func())(nil), "([][2]func())(nil)"},
		{"nil_slice_map_void_func", ([]map[string]func())(nil), "([]map[string]func())(nil)"},
		{"nil_map_void_func", (map[string]func())(nil), "(map[string]func())(nil)"},
		{"nil_map_slice_chain_void_func", (map[int][]func() func())(nil), "(map[int][]func() func())(nil)"},
		{"nil_slice_func_single_named_out", ([]func() int)(nil), "[]func() int(nil)"},
		{"nil_slice_func_multi_out", ([]func() (int, bool))(nil), "[]func() (int, bool)(nil)"},
		{"nil_slice_named_void_func", ([]modelNamedVoidFunc)(nil), "[]assay.modelNamedVoidFunc(nil)"},
		{"nil_slice_struct_with_void_func", ([]struct{ F func() })(nil), "[]struct { F func() }(nil)"},
		{"nil_slice_func_returning_both_chan_recv_chan_void_func", ([]func() chan (<-chan func()))(nil), "[]func() chan (<-chan func())(nil)"},
		{"anon_struct_nested_recv_chan_zero", struct{ Ch chan (<-chan int) }{}, "struct { Ch chan (<-chan int) }{Ch: (chan (<-chan int))(nil)}"},
		{"ptr_anon_struct_nested_recv_chan", &struct{ Ch chan (<-chan int) }{}, "&struct { Ch chan (<-chan int) }{Ch: (chan (<-chan int))(nil)}"},
		{"unnamed_variadic_func_nested_recv_chan_nil", (func(int, ...chan (<-chan string)) (bool, error))(nil), "(func(int, ...chan (<-chan string)) (bool, error))(nil)"},
		{"unnamed_variadic_func_any_and_byte_slice_nested_recv_chan_nil", (func(any, ...chan (<-chan []byte)) ([]byte, error))(nil), "(func(any, ...chan (<-chan []byte)) ([]byte, error))(nil)"},
		{"anon_struct_embedded_and_tagged_nested_recv_chan", struct {
			int
			A  any
			B  []byte
			Ch chan (<-chan int) `json:"ch"`
		}{int: 9}, "struct { int\x3b A any\x3b B []byte\x3b Ch chan (<-chan int) \"json:\\\"ch\\\"\" }{int: 9, A: nil, B: []byte(nil), Ch: (chan (<-chan int))(nil)}"},
		{"unnamed_non_empty_iface_recv_nested_chan_slice", ([]interface{ Recv() chan (<-chan int) })(nil), "[]interface { Recv() chan (<-chan int) }(nil)"},
		{"unnamed_non_empty_iface_multi_method_nested_recv_chan", ([]interface {
			Marker(any) []byte
			Recv() chan (<-chan int)
		})(nil), "[]interface { Marker(any) []byte\x3b Recv() chan (<-chan int) }(nil)"},
	}
	checkBuiltinExpr := makeLawGoValueExprChecker(t)
	for _, tc := range exactCases {
		got := FormatValue(tc.val)
		if got != tc.want {
			t.Fatalf("FormatValue(%s):\n got: %s\nwant: %s", tc.name, got, tc.want)
		}
		if strings.HasPrefix(tc.name, "nil_slice_func_returning_both_chan") ||
			strings.HasPrefix(tc.name, "anon_struct_nested_recv_chan") ||
			strings.HasPrefix(tc.name, "ptr_anon_struct_nested_recv_chan") ||
			strings.HasPrefix(tc.name, "unnamed_variadic_func_nested_recv_chan") ||
			strings.HasPrefix(tc.name, "anon_struct_embedded_and_tagged") ||
			strings.HasPrefix(tc.name, "unnamed_non_empty_iface_recv") ||
			strings.HasPrefix(tc.name, "unnamed_non_empty_iface_multi_method") {
			if err := checkBuiltinExpr(got); err != nil {
				t.Fatalf("FormatValue(%s) failed go/types expression check: %v\nexpr: %s", tc.name, err, got)
			}
		}
	}

	// 2. Shared acyclic DAGs (diamond pointers, inline-first-field pointer &outer.Inl,
	//    shared *struct{} siblings, and prefix sub-slice s[1] = s[:1]) render in full without <cycle>.
	leaf := &modelDAGNode{ID: 3}
	midL := &modelDAGNode{ID: 2, L: leaf, R: leaf}
	rootDAG := &modelDAGNode{ID: 1, L: midL, R: midL}
	gotDAG := FormatValue(rootDAG)
	if strings.Contains(gotDAG, "<cycle>") || strings.Count(gotDAG, "ID: 3") != 4 {
		t.Fatalf("diamond DAG falsely collapsed shared nodes:\n%s", gotDAG)
	}

	outerInl := &modelInlineOuter{Inl: modelInlineInner{X: 77}}
	outerInl.Ptr = &outerInl.Inl
	if got := FormatValue(outerInl); got != "&assay.modelInlineOuter{Inl: assay.modelInlineInner{X: 77}, Ptr: &assay.modelInlineInner{X: 77}}" {
		t.Fatalf("inline offset-0 field pointer falsely triggered cycle: %s", got)
	}

	var emptyA, emptyB struct{}
	if got := FormatValue([2]*struct{}{&emptyA, &emptyB}); strings.Contains(got, "<cycle>") {
		t.Fatalf("zero-sized struct pointer siblings falsely triggered cycle: %s", got)
	}

	prefixSub := []any{42, nil}
	prefixSub[1] = prefixSub[:1]
	if got := FormatValue(prefixSub); got != "[]any{42, []any{42}}" {
		t.Fatalf("acyclic prefix sub-slice FormatValue = %s, want []any{42, []any{42}}", got)
	}

	// 3. True cyclic graphs (pointer cycle, self-pointer, slice cycle, &slice cycle, map cycle,
	//    &map cycle, cyclic GoString() calling FormatValue across 1 and >1 active refs, and
	//    value-type infinite GoString() recursion) all terminate deterministically.
	cycA := &modelDAGNode{ID: 10}
	cycB := &modelDAGNode{ID: 20, L: cycA}
	cycA.R = cycB
	if got := FormatValue(cycA); !strings.Contains(got, "<cycle>") {
		t.Fatalf("mutual pointer cycle missing <cycle>: %s", got)
	}

	var sp modelSelfPtr
	sp = &sp
	if got := FormatValue(sp); got != "&[]assay.modelSelfPtr{<cycle>}[0]" {
		t.Fatalf("self-pointer cycle = %s", got)
	}

	cycSlice := make([]any, 1)
	cycSlice[0] = cycSlice
	if got := FormatValue(cycSlice); got != "[]any{<cycle>}" {
		t.Fatalf("slice cycle = %s, want []any{<cycle>}", got)
	}
	cycSlicePtr := make([]any, 1)
	cycSlicePtr[0] = &cycSlicePtr
	if got := FormatValue(cycSlicePtr); got != "[]any{&<cycle>}" {
		t.Fatalf("pointer-to-ancestor-slice cycle = %s, want []any{&<cycle>}", got)
	}

	cycMap := map[string]any{}
	cycMap["self"] = cycMap
	if got := FormatValue(cycMap); got != `map[string]any{"self": <cycle>}` {
		t.Fatalf("map cycle = %s", got)
	}
	cycMapPtr := map[string]any{}
	cycMapPtr["self"] = &cycMapPtr
	if got := FormatValue(cycMapPtr); got != `map[string]any{"self": &<cycle>}` {
		t.Fatalf("pointer-to-ancestor-map cycle = %s", got)
	}

	cycGS := &modelCycGoStr{Label: "root"}
	cycGS.Next = cycGS
	if got := FormatValue(cycGS); got != "cycGS(root -> <cycle>)" {
		t.Fatalf("cyclic GoStringer calling FormatValue = %s, want cycGS(root -> <cycle>)", got)
	}

	deepRoot := &modelCycGoStr{Label: "outer"}
	deepMid := &modelChainBox{Back: deepRoot}
	deepLeaf := &modelDeepGoStr{Mid: deepMid}
	// Outer struct holds deepRoot -> Next holds wrapper calling FormatValue across 2 active refs.
	type multiRefRoot struct {
		Child *modelDeepGoStr
	}
	mr := &multiRefRoot{Child: deepLeaf}
	deepRoot.Next = &modelCycGoStr{Label: "back"}
	deepMid.Back = deepRoot
	deepRoot.Next = deepRoot
	if got := FormatValue(mr); !strings.Contains(got, "<cycle>") {
		t.Fatalf("multi-ancestor GoStringer cycle missing <cycle>: %s", got)
	}

	if got := FormatValue(modelValInfiniteGoStr(7)); !strings.HasSuffix(got, "(7))))))))") {
		t.Fatalf("value-type infinite GoStringer did not bound re-entrancy: %s", got)
	}

	// Exact maxFormatValueBytes (16384 vs 16385) truncation boundary across single-write and multi-write values.
	exact16384Str := FormatValue(strings.Repeat("x", maxFormatValueBytes-2))
	if len(exact16384Str) != maxFormatValueBytes || strings.HasSuffix(exact16384Str, "...") {
		t.Fatalf("exact %d-byte quoted string falsely truncated: len=%d suffix=%q",
			maxFormatValueBytes, len(exact16384Str), exact16384Str[len(exact16384Str)-8:])
	}
	over16385Str := FormatValue(strings.Repeat("x", maxFormatValueBytes-1))
	if len(over16385Str) != maxFormatValueBytes+3 || !strings.HasSuffix(over16385Str, "...") {
		t.Fatalf("%d-byte quoted string missed exact truncation boundary: len=%d suffix=%q",
			maxFormatValueBytes+1, len(over16385Str), over16385Str[len(over16385Str)-8:])
	}
	// Multi-write slice: `[]string{"<8000>", "<rem>"}` has 9 (`[]string{`) + 8002 + 2 (`, `) + (N+2) + 1 (`}`) = 8016 + N bytes.
	exactMultiSlice := FormatValue([]string{
		strings.Repeat("a", 8000),
		strings.Repeat("b", maxFormatValueBytes-8016),
	})
	if len(exactMultiSlice) != maxFormatValueBytes || strings.HasSuffix(exactMultiSlice, "...") || !strings.HasSuffix(exactMultiSlice, `"}`) {
		t.Fatalf("exact %d-byte multi-write slice falsely truncated: len=%d tail=%q",
			maxFormatValueBytes, len(exactMultiSlice), exactMultiSlice[len(exactMultiSlice)-8:])
	}
	overMultiSlice := FormatValue([]string{
		strings.Repeat("a", 8000),
		strings.Repeat("b", maxFormatValueBytes-8015),
	})
	if len(overMultiSlice) != maxFormatValueBytes+3 || !strings.HasSuffix(overMultiSlice, "...") {
		t.Fatalf("%d-byte multi-write slice missed exact truncation boundary: len=%d tail=%q",
			maxFormatValueBytes+1, len(overMultiSlice), overMultiSlice[len(overMultiSlice)-8:])
	}

	// Multi-byte UTF-8 rune ("😀" = 4 bytes) straddling maxFormatValueBytes MUST NOT split mid-rune.
	for pad := range 4 {
		var sb strings.Builder
		sb.WriteString(strings.Repeat("a", maxFormatValueBytes-pad))
		sb.WriteString(strings.Repeat("😀", 4))
		gotCut := FormatValue(modelMultiLineGS(sb.String()))
		if !utf8.ValidString(gotCut) || !strings.HasSuffix(gotCut, "...") {
			t.Fatalf("pad=%d UTF-8 boundary cut produced invalid string (len=%d valid=%v)",
				pad, len(gotCut), utf8.ValidString(gotCut))
		}
	}

	// 4. Draw, AssertShrinks, and multi-line continuation indentation on failure messages and draw values.
	spyMultiLine := newSpyTB(t, "TestMultiLineDrawAndFailureIndentation")
	Check(spyMultiLine, func(at *T) {
		_ = Just(modelMultiLineGS("alpha {\n  beta: 1,\n}\n")).Draw(at, "block")
		p := &modelInlineInner{X: 9}
		_ = Just(p).Draw(at, "ptr")
		at.Errorf("header mismatch:\ndetail line 1\ndetail line 2\n")
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	msgML := spyMultiLine.requireFail(t, spyFailProperty,
		"  failure: header mismatch:\n    detail line 1\n    detail line 2\n",
		"  draw block = alpha {\n      beta: 1,\n    }\n",
		"  draw ptr = &assay.modelInlineInner{X: 9}\n",
	)
	_ = msgML

	ptrNodeGen := Map(Range(0, 20), func(v int) *modelInlineInner {
		return &modelInlineInner{X: v}
	})
	spyASFail := newSpyTB(t, "TestAssertShrinksPointerFormattingNonMinimal")
	AssertShrinks(spyASFail,
		ptrNodeGen,
		func(n *modelInlineInner) bool { return n.X >= 5 },
		func(n *modelInlineInner) bool { return n.X == 999 },
		WithChecks(30), WithSeed(3), WithEnv(nil),
	)
	spyASFail.requireFail(t, spyFailAssertShrinks,
		"counterexample &assay.modelInlineInner{X: 5} did not satisfy minimal predicate")

	spyASUnexpectedML := newSpyTB(t, "TestAssertShrinksMultiLineUnexpectedErrorIndentation")
	AssertShrinks(spyASUnexpectedML,
		Custom(func(at *T) int {
			at.Errorf("gen boom line 1\ngen boom line 2")
			return 0
		}),
		func(int) bool { return true },
		func(int) bool { return true },
		WithChecks(5), WithEnv(nil),
	)
	spyASUnexpectedML.requireFail(t, spyFailAssertShrinks,
		"  failure: assay_models_test.go:",
		"gen boom line 1\n    gen boom line 2",
	)
}

func TestDriverWithRequireOpsReachedBiasPreMutationSnapshotAndStepAttributionModels(t *testing.T) {
	// 1. 32:1 AUTO unreached-op search bias over 40 positive-weight ops (exceeding inline [32]bool
	//    stack buffer) + 1 zero-weight op, where Op00 has weight 40 and Op01..Op39 have weight 1.
	const numPosOps = 40
	buildManyOps := func(req bool) *Driver[int, *int] {
		ops := make([]Operation[int, *int], 0, numPosOps+1)
		for i := range numPosOps {
			name := fmt.Sprintf("Op%02d", i)
			w := uint32(1)
			if i == 0 {
				w = 40
			}
			ops = append(ops, Op(name, func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).Weight(w))
		}
		ops = append(ops, Op("OpZero", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).Weight(0))
		opts := []DriverOption{WithSteps(4, 4)}
		if req {
			opts = append(opts, WithRequireOpsReached(), WithRequireOpsReached())
		}
		return NewDriver(ops, opts...)
	}

	unbiasedDrv := buildManyOps(false)
	spyUnbiased := newSpyTB(t, "TestUnbiased40OpsControl")
	stUnbiased := Check(spyUnbiased, func(at *T) {
		m, s := 0, 0
		unbiasedDrv.Run(at, &m, &s)
	}, WithChecks(25), WithSeed(12345), WithEnv(nil))
	spyUnbiased.requirePass(t)
	if len(stUnbiased.Driver.Executed) >= numPosOps {
		t.Fatalf("unbiased 25x4 control unexpectedly hit all %d ops: %d", numPosOps, len(stUnbiased.Driver.Executed))
	}

	biasedDrv := buildManyOps(true)
	spyBiased := newSpyTB(t, "TestBiased40OpsReachesAll")
	stBiased := Check(spyBiased, func(at *T) {
		m, s := 0, 0
		biasedDrv.Run(at, &m, &s)
	}, WithChecks(25), WithSeed(12345), WithEnv(nil))
	spyBiased.requirePass(t)
	if len(stBiased.Driver.Executed) != numPosOps || stBiased.Driver.Executed["OpZero"] != 0 {
		t.Fatalf("WithRequireOpsReached 32:1 bias reached %d ops (want %d): %v",
			len(stBiased.Driver.Executed), numPosOps, stBiased.Driver.Executed)
	}

	// 2. driverIdentity aggregation across:
	//    (a) Multi-phase reopen flow on outer Driver (Phase 1 runs Open/Put, Phase 2 runs Close).
	//    (b) Per-trial NewDriver(..., WithRequireOpsReached()) across 80 trials (tentative -> swept committed).
	//    (c) Trial-0 constructed Driver leaked into an outer cache and reused on trials 1..15.
	type reopenM struct {
		phase int
	}
	reopenDrv := NewDriver([]Operation[reopenM, *int]{
		Op("PhaseOneOp", func(*reopenM) {}, func(_ *T, s *int) { *s++ }).
			Pre(func(m *reopenM) bool { return m.phase == 1 }),
		Op("PhaseTwoOp", func(*reopenM) {}, func(_ *T, s *int) { *s++ }).
			Pre(func(m *reopenM) bool { return m.phase == 2 }),
	}, WithSteps(1, 2), WithRequireOpsReached())

	var leakedDrv *Driver[int, *int]
	spyAggModes := newSpyTB(t, "TestOpsReachedDriverIdentityAggregationModes")
	Check(spyAggModes, func(at *T) {
		s := 0
		m1 := reopenM{phase: 1}
		reopenDrv.Run(at, &m1, &s)
		m2 := reopenM{phase: 2}
		reopenDrv.Run(at, &m2, &s)

		perTrialDrv := NewDriver([]Operation[int, *int]{
			Op("TrialA", func(m *int) { *m++ }, func(_ *T, st *int) { *st++ }),
			Op("TrialB", func(m *int) { *m++ }, func(_ *T, st *int) { *st++ }),
			Op("TrialC", func(m *int) { *m++ }, func(_ *T, st *int) { *st++ }),
		}, WithSteps(1, 2), WithRequireOpsReached())
		tm := 0
		perTrialDrv.Run(at, &tm, &s)

		if leakedDrv == nil {
			leakedDrv = NewDriver([]Operation[int, *int]{
				Op("LeakA", func(m *int) { *m++ }, func(_ *T, st *int) { *st++ }).Weight(20),
				Op("LeakB", func(m *int) { *m++ }, func(_ *T, st *int) { *st++ }).Weight(1),
			}, WithSteps(1, 2), WithRequireOpsReached())
		}
		lm := 0
		leakedDrv.Run(at, &lm, &s)
	}, WithChecks(80), WithSeed(99), WithEnv(nil))
	spyAggModes.requirePass(t)

	//    (d) Rolled-back Gen.Filter attempt invoking a prior trial's leaked Driver MUST NOT mutate
	//        agg.layers or split subsequent accepted fresh S(L) drivers into a false WithRequireOpsReached
	//        or stateful-vacuity failure.
	{
		newSiteDrv := func(targetPhase int) *Driver[int, *int] {
			return NewDriver([]Operation[int, *int]{
				Op("SiteOp1", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).
					Pre(func(*int) bool { return targetPhase == 1 }),
				Op("SiteOp2", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).
					Pre(func(*int) bool { return targetPhase == 2 }),
			}, WithSteps(1, 1), WithRequireOpsReached())
		}
		var prevSiteDrv *Driver[int, *int]
		trialCounter := 0
		spyFilterRollbackOps := newSpyTB(t, "TestSnapshotReachedOpsReadOnlyUnderFilterRollback")
		Check(spyFilterRollbackOps, func(at *T) {
			trialCounter++
			curTrial := trialCounter
			attempt := 0
			_ = Range(0, 100).Filter(func(int) bool {
				attempt++
				if curTrial == 2 && attempt == 1 && prevSiteDrv != nil {
					m, s := 0, 0
					prevSiteDrv.Run(at, &m, &s)
					return false
				}
				return true
			}).Draw(at, "flt")

			phase := 2
			if curTrial == 1 {
				phase = 1
			}
			d := newSiteDrv(phase)
			if curTrial == 1 {
				prevSiteDrv = d
			}
			m, s := 0, 0
			d.Run(at, &m, &s)
		}, WithChecks(6), WithSeed(42), WithEnv(nil))
		spyFilterRollbackOps.requirePass(t)

		// Same read-only guarantee for stateful-vacuity when Trial 1 executes 0 steps and Trial 2's
		// rejected Filter attempt invokes prevVacDrv before fresh S(L) drivers execute > 0 steps.
		newVacSiteDrv := func(canRun bool) *Driver[int, *int] {
			return NewDriver([]Operation[int, *int]{
				Op("VacOp", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).
					Pre(func(*int) bool { return canRun }),
			}, WithSteps(0, 2), WithRequireOpsReached())
		}
		var prevVacDrv *Driver[int, *int]
		vacTrial := 0
		spyFilterRollbackVac := newSpyTB(t, "TestSnapshotReachedOpsReadOnlyVacuityUnderFilterRollback")
		Check(spyFilterRollbackVac, func(at *T) {
			vacTrial++
			cur := vacTrial
			att := 0
			_ = Range(0, 100).Filter(func(int) bool {
				att++
				if cur == 2 && att == 1 && prevVacDrv != nil {
					m, s := 0, 0
					prevVacDrv.Run(at, &m, &s)
					return false
				}
				return true
			}).Draw(at, "flt_vac")

			d := newVacSiteDrv(cur > 1)
			if cur == 1 {
				prevVacDrv = d
			}
			m, s := 0, 0
			d.Run(at, &m, &s)
		}, WithChecks(10), WithSeed(42), WithEnv(nil))
		spyFilterRollbackVac.requirePass(t)
	}

	//    (e) Read-only provisional promotion scan across multi-layer WithInvariant wrappers,
	//        late-appearing second outer Driver (!seen early return), and refreshTentativeIdentities
	//        removing promoted tentative counts so remaining S(L) drivers preserve 32:1 bias.
	{
		lateOuterDrv := NewDriver([]Operation[int, *int]{
			Op("LateA", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }),
			Op("LateB", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }),
		}, WithSteps(1, 2), WithRequireOpsReached())

		makeSkewedSiteDrv := func() *Driver[int, *int] {
			return NewDriver([]Operation[int, *int]{
				Op("SkewRare", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).Weight(1),
				Op("SkewHeavy", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).Weight(60),
			}, WithSteps(1, 1), WithRequireOpsReached())
		}
		wrapInvSiteB := func(base *Driver[int, *int]) *Driver[int, *int] {
			return WithInvariant(base, func(m *int) int { return *m }, func(*T, *int, int) {})
		}

		makeDelayedPromoSiteDrv := func(forceRareOnly bool) *Driver[int, *int] {
			return NewDriver([]Operation[int, *int]{
				Op("ProvHeavy", func(m *int) { *m++ }, func(_ *T, st *int) { *st++ }).Weight(80).
					Pre(func(*int) bool { return !forceRareOnly }),
				Op("ProvRare", func(m *int) { *m++ }, func(_ *T, st *int) { *st++ }).Weight(1).
					Pre(func(m *int) bool { return forceRareOnly || *m >= 1 }),
			}, WithSteps(6, 6), WithRequireOpsReached())
		}

		var promotedFromSite *Driver[int, *int]
		var delayedPromoBase *Driver[int, *int]
		var otherLeakedBase *Driver[int, *int]
		skewTrial := 0
		spyProvScanAndRefresh := newSpyTB(t, "TestProvisionalPromotionScanAndTentativeRefreshBias")
		Check(spyProvScanAndRefresh, func(at *T) {
			_ = Range(0, 10000).Draw(at, "salt")
			skewTrial++
			s := 0
			// Plain non-requireOpsReached per-trial driver populates agg.provisional with !requireOpsReached entry.
			plainProv := NewDriver([]Operation[int, *int]{
				Op("PlainTick", func(m *int) { *m++ }, func(_ *T, st *int) { *st++ }),
			}, WithSteps(1, 1))
			pm := 0
			plainProv.Run(at, &pm, &s)

			if skewTrial == 1 {
				otherLeakedBase = makeSkewedSiteDrv()
			}
			om := 0
			otherLeakedBase.Run(at, &om, &s)

			// Single lexical site S(L_delayed) constructs:
			// - Trial 1 idx 0: ephemeral executing ONLY ProvRare (polluting agg.tentativeOps[S(L_delayed)]["ProvRare"]),
			// - Trial 1 idx 1: delayedPromoBase executing ONLY ProvHeavy (m = -10), reused first on Trial 6 (> boundCap=4),
			// - Trial 2 idx 1: ephemeral executing ProvHeavy so S(L_delayed) satisfies {ProvRare, ProvHeavy}.
			if skewTrial <= 2 {
				for idx := range 2 {
					if skewTrial == 2 && idx == 0 {
						continue
					}
					candDelayed := makeDelayedPromoSiteDrv(skewTrial == 1 && idx == 0)
					dm := -10
					if skewTrial == 1 && idx == 0 {
						dm = 0
					} else if skewTrial == 1 && idx == 1 {
						delayedPromoBase = candDelayed
					}
					candDelayed.Run(at, &dm, &s)
				}
			}
			if skewTrial == 6 {
				dm := 1
				delayedPromoBase.Run(at, &dm, &s)
			}

			// Single call expression constructs promotedFromSite on Trial 1 (executing SkewRare in boundary phase)
			// and fresh S(L) ephemerals strictly AFTER boundary phase (skewTrial >= 5 > boundCap=4),
			// so S(L) only reaches SkewRare (weight 1 vs 60) if refreshTentativeIdentities removed Trial 1's
			// SkewRare from S(L) when promotedFromSite promoted to I-cross on Trial 2!
			if skewTrial == 1 || skewTrial >= 5 {
				siteCand := makeSkewedSiteDrv()
				if skewTrial == 1 {
					promotedFromSite = siteCand
				}
				mc := 0
				siteCand.Run(at, &mc, &s)
			}
			if skewTrial >= 2 {
				mp := 0
				promotedFromSite.Run(at, &mp, &s)
			}

			// Two distinct WithInvariant lexical sites on promotedFromSite: invA skips Trial 2 so it remains
			// an unpromoted sibling in agg.provisional during Trial 2's invB snapshotReachedOps scan, then
			// runs on Trials 3..16 so invA also reaches all positive-weight operations.
			if skewTrial != 2 {
				invA := WithInvariant(promotedFromSite, func(m *int) int { return *m }, func(*T, *int, int) {})
				ma := 0
				invA.Run(at, &ma, &s)
			}
			invB := wrapInvSiteB(promotedFromSite)
			mb := 0
			invB.Run(at, &mb, &s)

			if skewTrial >= 2 {
				// lateOuterDrv runs for the first time on Trial 2 when committed/tentative is non-empty!
				lm := 0
				lateOuterDrv.Run(at, &lm, &s)
			}
		}, WithChecks(16), WithSeed(7), WithEnv(nil))
		spyProvScanAndRefresh.requirePass(t)
	}

	// 3. Pre-modelFn step snapshotting across Run, Property, MakeFuzz, and GenPlan under in-place
	//    slice/map/pointer mutations in BOTH modelFn and execFn, lazy Call formatting, and
	//    Call.GoString() decoupling from InputOp.Format (including empty "" and multiline Format).
	type mutPayload struct {
		Buf []byte
		Map map[string]int
		Ptr *int
	}
	newMutPayloadGen := func(*int) *Gen[mutPayload] {
		return Custom(func(at *T) mutPayload {
			v := Range(10, 20).Draw(at, "v")
			return mutPayload{
				Buf: []byte{'A', 'B'},
				Map: map[string]int{"orig": v},
				Ptr: &v,
			}
		})
	}
	mutModel := func(m *int, in mutPayload) {
		*m += *in.Ptr
		// Mutate backing slice, map, and pointer target in-place inside modelFn!
		in.Buf[0] = 'X'
		delete(in.Map, "orig")
		in.Map["corrupted_by_model"] = -999
		*in.Ptr = -111
	}
	mutExec := func(et *T, s *int, in mutPayload) {
		*s++
		// Mutate again inside execFn before failing!
		in.Buf[1] = 'Z'
		in.Map["corrupted_by_exec"] = -888
		*in.Ptr = -222
		if *s >= 2 {
			et.Errorf("mut-step-boom")
		}
	}

	fmtCounter := 0
	mutCustomOp := OpIn("MutCustom", newMutPayloadGen, mutModel, mutExec).
		Format(func(in mutPayload) string {
			fmtCounter++
			return fmt.Sprintf("buf=%s orig=%d ptr=%d\nline2", string(in.Buf), in.Map["orig"], *in.Ptr)
		})
	mutEmptyFmtOp := OpIn("MutEmptyFmt", newMutPayloadGen, func(m *int, _ mutPayload) { *m++ }, func(*T, *int, mutPayload) {}).
		Pre(func(m *int) bool { return *m == 0 }).
		Format(func(mutPayload) string { return "" })
	mutDefaultOp := OpIn("MutDefault", newMutPayloadGen, mutModel, mutExec).
		Pre(func(m *int) bool { return *m > 0 })

	// Lazy Call verification: Call(in) and passing Replay perform 0 custom Format evaluations.
	v77 := 77
	lazyCall := mutCustomOp.Call(mutPayload{Buf: []byte("OK"), Map: map[string]int{"orig": 77}, Ptr: &v77})
	if fmtCounter != 0 {
		t.Fatalf("InputOp.Call eagerly invoked Format %d times", fmtCounter)
	}
	passDrv := NewDriver([]Operation[int, *int]{
		OpIn("PassCustom", newMutPayloadGen, func(*int, mutPayload) {}, func(*T, *int, mutPayload) {}).
			Format(func(mutPayload) string {
				fmtCounter++
				return "never-called-on-passing-replay"
			}),
	})
	var pm, ps int
	passOp := passDrv.ops[0].(*InputOp[int, *int, mutPayload])
	spyPassRep := newSpyTB(t, "TestLazyCallPassingReplay")
	passDrv.Replay(spyPassRep, &pm, &ps, passOp.Call(mutPayload{Buf: []byte("OK"), Ptr: &v77}))
	spyPassRep.requirePass(t)
	if fmtCounter != 0 {
		t.Fatalf("passing Driver.Replay invoked Format %d times, want 0", fmtCounter)
	}
	// Call.GoString() MUST NOT invoke Format and MUST render compilable Go literal syntax.
	wantCallGo := `MutCustom.Call(assay.mutPayload{Buf: []byte{0x4f, 0x4b}, Map: map[string]int{"orig": 77}, Ptr: &[]int{77}[0]})`
	if gotGo := lazyCall.GoString(); gotGo != wantCallGo || fmtCounter != 0 {
		t.Fatalf("Call.GoString() = %s (fmtCounter=%d), want %s (0)", gotGo, fmtCounter, wantCallGo)
	}
	if gotStr := lazyCall.String(); gotStr != "MutCustom(buf=OK orig=77 ptr=77\nline2)" || fmtCounter != 1 {
		t.Fatalf("Call.String() = %q (fmtCounter=%d)", gotStr, fmtCounter)
	}

	// Driver.Run pre-mutation snapshotting (Check + MakeFuzz).
	mutRunDrv := NewDriver([]Operation[int, *int]{mutEmptyFmtOp, mutCustomOp}, WithSteps(3, 3))
	spyMutRun := newSpyTB(t, "TestDriverRunPreModelMutationSnapshotting")
	Check(spyMutRun, mutRunDrv.Property(func() int { return 0 }, func(*T) *int { v := 0; return &v }),
		WithChecks(10), WithSeed(5), WithEnv(nil))
	msgMutRun := spyMutRun.requireFail(t, spyFailProperty,
		`[step #2: MutCustom(buf=AB orig=10 ptr=10`+"\n"+`    line2)] mut-step-boom`,
		`MutEmptyFmt.Call(assay.mutPayload{Buf: []byte{0x41, 0x42}, Map: map[string]int{"orig": 10}, Ptr: &[]int{10}[0]}), // #0`+"\n",
		`MutCustom.Call(assay.mutPayload{Buf: []byte{0x41, 0x42}, Map: map[string]int{"orig": 10}, Ptr: &[]int{10}[0]}), // #1: buf=AB orig=10 ptr=10\nline2`+"\n",
	)
	if strings.Contains(msgMutRun, "corrupted_by_") || strings.Contains(msgMutRun, "-111") || strings.Contains(msgMutRun, "-222") {
		t.Fatalf("in-place modelFn/execFn mutation corrupted Replay or step attribution:\n%s", msgMutRun)
	}

	spyMutFuzz := newSpyTB(t, "TestMakeFuzzPreModelMutationSnapshotting")
	runMakeFuzzTarget(spyMutFuzz, mutRunDrv.Property(func() int { return 0 }, func(*T) *int { v := 0; return &v }),
		[]byte{0, 0, 0, 1, 1})
	msgMutFuzz := spyMutFuzz.requireFail(t, spyFailMakeFuzz, `// #1: buf=AB orig=`)
	if strings.Contains(msgMutFuzz, "corrupted_by_") {
		t.Fatalf("MakeFuzz replay corrupted by in-place mutation:\n%s", msgMutFuzz)
	}

	// Driver.GenPlan pre-mutation snapshotting across Step.String(), Step.GoString(), Plan.String(),
	// Plan.GoString(), and standalone Step.Exec attribution.
	mutPlanDrv := NewDriver([]Operation[int, *int]{mutEmptyFmtOp, mutDefaultOp, mutCustomOp}, WithSteps(3, 3))
	var snapPlan Plan[int, *int]
	spyBuildMutPlan := newSpyTB(t, "TestGenPlanPreModelMutationSnapshotting")
	Check(spyBuildMutPlan, func(at *T) {
		snapPlan = mutPlanDrv.GenPlan(func() int { return 0 }).Draw(at, "mp")
	}, WithChecks(1), WithSeed(1), WithEnv(nil))
	spyBuildMutPlan.requirePass(t)

	if strings.Contains(snapPlan.String(), "corrupted_by_") || strings.Contains(snapPlan.GoString(), "corrupted_by_") ||
		strings.Contains(snapPlan.GoString(), "0xc0") {
		t.Fatalf("GenPlan String/GoString corrupted or leaked pointer:\nstr=%s\ngo=%s",
			snapPlan.String(), snapPlan.GoString())
	}
	pSteps := snapPlan.Steps()
	if len(pSteps) < 2 {
		t.Fatalf("expected 3 steps, got %d", len(pSteps))
	}
	// Execute step #0 then standalone out-of-order step #2 to prove 0-based index preservation (#2, not #0)
	// and pre-execFn snapshot immunity!
	stExecSpy := newSpyTB(t, "TestStandaloneStepExecPreservesIndexAndSnapshot")
	sutVal := 1 // triggers failure on first mutExec call!
	pSteps[len(pSteps)-1].Exec(stExecSpy, &sutVal)
	if !stExecSpy.Failed() || !strings.Contains(stExecSpy.joinedErrors(), "[step #2: Mut") ||
		strings.Contains(stExecSpy.joinedErrors(), "corrupted_by_") {
		t.Fatalf("standalone Step.Exec failed to preserve index #2 or pre-mutation snapshot: %s",
			stExecSpy.joinedErrors())
	}

	// 4. Complete 4-mode [init invariant] and [step #k: <Step.String()>] attribution matrix across
	//    Error, Errorf, Fail, Fatal, Fatalf, FailNow, and panic (both active *T and standalone TB),
	//    plus unattributed post-step trial teardown Cleanups and recovered outer failures.
	type attrTrigger uint8
	const (
		trigNone attrTrigger = iota
		trigError
		trigErrorf
		trigFail
		trigFatal
		trigFatalf
		trigFailNow
		trigPanic
	)
	fireTrigger := func(et *T, trig attrTrigger, tag string) {
		switch trig {
		case trigError:
			et.Error(tag)
		case trigErrorf:
			et.Errorf("%s", tag)
		case trigFail:
			et.Fail()
		case trigFatal:
			et.Fatal(tag)
		case trigFatalf:
			et.Fatalf("%s", tag)
		case trigFailNow:
			et.FailNow()
		case trigPanic:
			panic(tag)
		}
	}
	wantTriggerBody := func(trig attrTrigger, tag string) string {
		switch trig {
		case trigFail:
			return "trial failed via Fail()"
		case trigFailNow:
			return "trial failed via FailNow()"
		case trigPanic:
			return "panic: " + tag
		default:
			return tag
		}
	}

	for _, trig := range []attrTrigger{trigError, trigErrorf, trigFail, trigFatal, trigFatalf, trigFailNow, trigPanic} {
		// (a) Initial invariant attribution across Run, Property, Plan.CheckInit (active & standalone),
		//     Plan.Run (active & standalone), and Replay (active & standalone).
		initTag := fmt.Sprintf("init-fault-%d", trig)
		noopUnit := Op("Tick", func(m *int) { *m++ }, func(*T, *int) {})
		initDrv := WithInvariant(
			NewDriver([]Operation[int, *int]{noopUnit}, WithSteps(1, 1)),
			func(m *int) int { return *m },
			func(et *T, _ *int, _ int) { fireTrigger(et, trig, initTag) },
		)
		var initPlan Plan[int, *int]
		spBuildInit := newSpyTB(t, "BuildInitAttrPlan")
		Check(spBuildInit, func(at *T) {
			initPlan = initDrv.GenPlan(func() int { return 0 }).Draw(at, "ip")
		}, WithChecks(1), WithEnv(nil))
		spBuildInit.requirePass(t)

		runStandaloneCapture := func(fn func(*spyTB)) string {
			sp := newSpyTB(t, "StandaloneAttrCapture")
			done := make(chan struct{})
			go func() {
				defer close(done)
				defer func() { _ = recover() }()
				fn(sp)
			}()
			<-done
			return sp.joinedErrors()
		}

		initOutputs := make(map[string]string, 8)
		spRun := newSpyTB(t, "InitAttr_Run")
		Check(spRun, func(at *T) { m, s := 0, 0; initDrv.Run(at, &m, &s) }, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		initOutputs["run"] = spRun.joinedErrors()

		spProp := newSpyTB(t, "InitAttr_Prop")
		Check(spProp, initDrv.Property(func() int { return 0 }, func(*T) *int { v := 0; return &v }), WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		initOutputs["property"] = spProp.joinedErrors()

		spChkAct := newSpyTB(t, "InitAttr_CheckInitActive")
		Check(spChkAct, func(at *T) { _ = Bool().Draw(at, "b"); s := 0; initPlan.CheckInit(at, &s) }, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		initOutputs["check_init_active"] = spChkAct.joinedErrors()
		initOutputs["check_init_standalone"] = runStandaloneCapture(func(sp *spyTB) { s := 0; initPlan.CheckInit(sp, &s) })

		spPRunAct := newSpyTB(t, "InitAttr_PlanRunActive")
		Check(spPRunAct, func(at *T) { _ = Bool().Draw(at, "b"); s := 0; initPlan.Run(at, &s) }, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		initOutputs["plan_run_active"] = spPRunAct.joinedErrors()
		initOutputs["plan_run_standalone"] = runStandaloneCapture(func(sp *spyTB) { s := 0; initPlan.Run(sp, &s) })

		spRepAct := newSpyTB(t, "InitAttr_ReplayActive")
		Check(spRepAct, func(at *T) { _ = Bool().Draw(at, "b"); m, s := 0, 0; initDrv.Replay(at, &m, &s, noopUnit.Call()) }, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		initOutputs["replay_active"] = spRepAct.joinedErrors()
		initOutputs["replay_standalone"] = runStandaloneCapture(func(sp *spyTB) { m, s := 0, 0; initDrv.Replay(sp, &m, &s, noopUnit.Call()) })

		auditDriverAttributionParity(t, fmt.Sprintf("init_trig_%d", trig), "[init invariant]", wantTriggerBody(trig, initTag), initOutputs)

		// (b) Step #1 execFn and post-step invariant attribution across all 4 modes.
		for _, inPostInv := range []bool{false, true} {
			stepTag := fmt.Sprintf("step1-fault-%d-inv-%v", trig, inPostInv)
			op0 := Op("Setup", func(m *int) { *m = 1 }, func(*T, *int) {}).
				Pre(func(m *int) bool { return *m == 0 })
			op1 := OpIn("Write",
				func(*int) *Gen[int] { return Just(42) },
				func(m *int, v int) { *m = v },
				func(et *T, _ *int, _ int) {
					if !inPostInv {
						fireTrigger(et, trig, stepTag)
					}
				},
			).Pre(func(m *int) bool { return *m == 1 }).Format(func(v int) string { return fmt.Sprintf("val=%d", v) })

			stepDrv := NewDriver([]Operation[int, *int]{op0, op1}, WithSteps(2, 2))
			if inPostInv {
				stepDrv = WithInvariant(stepDrv,
					func(m *int) int { return *m },
					func(et *T, _ *int, snap int) {
						if snap == 42 {
							fireTrigger(et, trig, stepTag)
						}
					},
				)
			}

			var stepPlan Plan[int, *int]
			spBuildStep := newSpyTB(t, "BuildStepAttrPlan")
			Check(spBuildStep, func(at *T) {
				stepPlan = stepDrv.GenPlan(func() int { return 0 }).Draw(at, "sp")
			}, WithChecks(1), WithEnv(nil))
			spBuildStep.requirePass(t)

			stepOutputs := make(map[string]string, 7)
			spSRun := newSpyTB(t, "StepAttr_Run")
			Check(spSRun, func(at *T) { m, s := 0, 0; stepDrv.Run(at, &m, &s) }, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
			stepOutputs["run"] = spSRun.joinedErrors()

			spSProp := newSpyTB(t, "StepAttr_Prop")
			Check(spSProp, stepDrv.Property(func() int { return 0 }, func(*T) *int { v := 0; return &v }), WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
			stepOutputs["property"] = spSProp.joinedErrors()

			spSPRun := newSpyTB(t, "StepAttr_PlanRun")
			Check(spSPRun, func(at *T) { _ = Bool().Draw(at, "b"); s := 0; stepPlan.Run(at, &s) }, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
			stepOutputs["plan_run_active"] = spSPRun.joinedErrors()
			stepOutputs["plan_run_standalone"] = runStandaloneCapture(func(sp *spyTB) { s := 0; stepPlan.Run(sp, &s) })

			stepOutputs["step_exec_standalone"] = runStandaloneCapture(func(sp *spyTB) {
				s := 0
				stepPlan.Steps()[1].Exec(sp, &s)
			})

			spSRep := newSpyTB(t, "StepAttr_Replay")
			Check(spSRep, func(at *T) {
				_ = Bool().Draw(at, "b")
				m, s := 0, 0
				stepDrv.Replay(at, &m, &s, op0.Call(), op1.Call(42))
			}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
			stepOutputs["replay_active"] = spSRep.joinedErrors()
			stepOutputs["replay_standalone"] = runStandaloneCapture(func(sp *spyTB) { m, s := 0, 0; stepDrv.Replay(sp, &m, &s, op0.Call(), op1.Call(42)) })

			auditDriverAttributionParity(t, fmt.Sprintf("step_trig_%d_inv_%v", trig, inPostInv),
				"[step #1: Write(val=42)]", wantTriggerBody(trig, stepTag), stepOutputs)
		}
	}

	// Teardown Cleanup registered inside step #0 MUST NOT be falsely attributed to step #0 at trial teardown,
	// and a recovered panic inside drv.Run MUST NOT leak its step prefix onto an unrelated outer panic!
	cleanAttrDrv := NewDriver([]Operation[int, *int]{
		Op("RegCleanup", func(m *int) { *m++ }, func(et *T, _ *int) {
			et.Cleanup(func() {
				et.Error("teardown-cleanup-leak")
			})
		}),
	}, WithSteps(1, 1))
	spyCleanNoAttr := newSpyTB(t, "TestTeardownCleanupNotAttributedToFinishedStep")
	Check(spyCleanNoAttr, func(at *T) {
		m, s := 0, 0
		cleanAttrDrv.Run(at, &m, &s)
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	msgCleanNoAttr := spyCleanNoAttr.requireFail(t, spyFailProperty, "teardown-cleanup-leak")
	if strings.Contains(msgCleanNoAttr, "[step #0") {
		t.Fatalf("teardown Cleanup was falsely attributed to finished step #0:\n%s", msgCleanNoAttr)
	}

	recStepPanicDrv := NewDriver([]Operation[int, *int]{
		Op("BoomStep", func(m *int) { *m++ }, func(*T, *int) { panic("caught-step-panic") }),
	}, WithSteps(1, 1))
	spyRecOuterPanic := newSpyTB(t, "TestRecoveredStepPanicDoesNotLeakPrefixToOuterPanic")
	Check(spyRecOuterPanic, func(at *T) {
		func() {
			defer func() { _ = recover() }()
			m, s := 0, 0
			recStepPanicDrv.Run(at, &m, &s)
		}()
		panic("unrelated-outer-panic")
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	msgOuterPanic := spyRecOuterPanic.requireFail(t, spyFailProperty, "panic: unrelated-outer-panic")
	if strings.Contains(msgOuterPanic, "[step #0") {
		t.Fatalf("recovered step panic leaked [step #0] onto unrelated outer panic:\n%s", msgOuterPanic)
	}

	// 5. Unified stack-signature panic attribution across BOTH active *T and standalone TB:
	//    (a) et.Fatal(...) followed by a panicking defer inside execFn preserves [step #k: ...] on the panic,
	//    (b) recovered inner Replay(et, ...) and Step.Exec(et, ...) panics pass cleanly with 0 errors on outerTB,
	//    (c) recovered inner Replay(et, ...) panic followed by outer step panic raised via the EXACT SAME
	//        sharedPanicHelper() attributes to [step #0: OuterStep()], while unrecovered inner Replay(et, ...)
	//        panic attributes to [step #0: InnerBoom()], and > 64-frame deep recursive step panics preserve
	//        attribution across overflow stack capture.
	runStandalonePanicCapture := func(fn func(*spyTB)) (panicked bool, pVal any, errs string) {
		sp := newSpyTB(t, "StandalonePanicStackSigCapture")
		done := make(chan struct{})
		go func() {
			defer close(done)
			defer func() {
				if r := recover(); r != nil {
					panicked = true
					pVal = r
				}
			}()
			fn(sp)
		}()
		<-done
		return panicked, pVal, sp.joinedErrors()
	}

	// (a) Fatal followed by panicking defer inside execFn (active *T and standalone TB).
	fatalThenDeferPanicOp := Op("FatalDeferBoom", func(m *int) { *m++ }, func(et *T, _ *int) {
		defer func() {
			panic("defer-panic-after-fatal")
		}()
		et.Fatal("initial-step-fatal")
	})
	fatalDeferDrv := NewDriver([]Operation[int, *int]{fatalThenDeferPanicOp}, WithSteps(1, 1))
	spFatalDeferAct := newSpyTB(t, "TestFatalThenDeferPanicActive")
	Check(spFatalDeferAct, func(at *T) {
		m, s := 0, 0
		fatalDeferDrv.Run(at, &m, &s)
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	spFatalDeferAct.requireFail(t, spyFailProperty,
		"[step #0: FatalDeferBoom()] initial-step-fatal",
		"[step #0: FatalDeferBoom()] panic: defer-panic-after-fatal",
	)
	fdPanicked, fdVal, fdErrs := runStandalonePanicCapture(func(sp *spyTB) {
		m, s := 0, 0
		fatalDeferDrv.Replay(sp, &m, &s, fatalThenDeferPanicOp.Call())
	})
	if !fdPanicked || fdVal != "defer-panic-after-fatal" ||
		!strings.Contains(fdErrs, "[step #0: FatalDeferBoom()] initial-step-fatal") ||
		!strings.Contains(fdErrs, "[step #0: FatalDeferBoom()] panic: defer-panic-after-fatal") {
		t.Fatalf("standalone Fatal+defer-panic mismatch: panicked=%v val=%v errs=%q", fdPanicked, fdVal, fdErrs)
	}

	// (b) Recovered inner Replay(et, ...) and recovered inner Step.Exec(et, ...) panics -> clean pass (0 errors).
	sharedPanicHelper := func(tag string) {
		panic(tag)
	}
	innerBoomOp := Op("InnerBoom", func(m *int) { *m++ }, func(*T, *int) {
		sharedPanicHelper("shared-boom")
	})
	innerDrv := NewDriver([]Operation[int, *int]{innerBoomOp}, WithSteps(1, 1))
	var innerPlan Plan[int, *int]
	spBuildInner := newSpyTB(t, "BuildInnerBoomPlan")
	Check(spBuildInner, func(at *T) {
		innerPlan = innerDrv.GenPlan(func() int { return 0 }).Draw(at, "ip")
	}, WithChecks(1), WithEnv(nil))
	spBuildInner.requirePass(t)
	innerStep0 := innerPlan.Steps()[0]

	recInnerOnlyOp := Op("OuterRecoversInner", func(m *int) { *m++ }, func(et *T, _ *int) {
		func() {
			defer func() { _ = recover() }()
			im, is := 0, 0
			innerDrv.Replay(et, &im, &is, innerBoomOp.Call())
		}()
		func() {
			defer func() { _ = recover() }()
			is := 0
			innerStep0.Exec(et, &is)
		}()
	})
	recInnerOnlyDrv := NewDriver([]Operation[int, *int]{recInnerOnlyOp}, WithSteps(1, 1))
	spRecInnerAct := newSpyTB(t, "TestRecoveredInnerPanicsPassActive")
	Check(spRecInnerAct, func(at *T) {
		m, s := 0, 0
		recInnerOnlyDrv.Run(at, &m, &s)
	}, WithChecks(2), WithEnv(nil))
	spRecInnerAct.requirePass(t)

	spRecInnerSt := newSpyTB(t, "TestRecoveredInnerPanicsPassStandalone")
	rm0, rs0 := 0, 0
	recInnerOnlyDrv.Replay(spRecInnerSt, &rm0, &rs0, recInnerOnlyOp.Call())
	spRecInnerSt.requirePass(t)

	// (c) Recovered inner Replay(et, ...) panic followed by outer step panic via the EXACT SAME sharedPanicHelper!
	recInnerThenOuterBoomOp := Op("OuterStep", func(m *int) { *m++ }, func(et *T, _ *int) {
		func() {
			defer func() { _ = recover() }()
			im, is := 0, 0
			innerDrv.Replay(et, &im, &is, innerBoomOp.Call())
		}()
		sharedPanicHelper("shared-boom")
	})
	recThenOuterDrv := NewDriver([]Operation[int, *int]{recInnerThenOuterBoomOp}, WithSteps(1, 1))

	spOuterWinsAct := newSpyTB(t, "TestRecoveredInnerThenOuterSharedPanicActive")
	Check(spOuterWinsAct, func(at *T) {
		m, s := 0, 0
		recThenOuterDrv.Run(at, &m, &s)
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	msgOuterWinsAct := spOuterWinsAct.requireFail(t, spyFailProperty, "[step #0: OuterStep()] panic: shared-boom")
	if strings.Contains(msgOuterWinsAct, "InnerBoom") {
		t.Fatalf("stale InnerBoom leaked onto OuterStep panic:\n%s", msgOuterWinsAct)
	}

	owPanicked, owVal, owErrs := runStandalonePanicCapture(func(sp *spyTB) {
		m, s := 0, 0
		recThenOuterDrv.Replay(sp, &m, &s, recInnerThenOuterBoomOp.Call())
	})
	if !owPanicked || owVal != "shared-boom" ||
		!strings.Contains(owErrs, "[step #0: OuterStep()] panic: shared-boom") ||
		strings.Contains(owErrs, "InnerBoom") {
		t.Fatalf("standalone recovered-inner then outer panic mismatch: panicked=%v val=%v errs=%q",
			owPanicked, owVal, owErrs)
	}

	// Unrecovered inner Replay(et, ...) panic inside OuterUnrecovered MUST preserve innermost [step #0: InnerBoom()]!
	unrecInnerOp := Op("OuterUnrecovered", func(m *int) { *m++ }, func(et *T, _ *int) {
		im, is := 0, 0
		innerDrv.Replay(et, &im, &is, innerBoomOp.Call())
	})
	unrecInnerDrv := NewDriver([]Operation[int, *int]{unrecInnerOp}, WithSteps(1, 1))
	spUnrecAct := newSpyTB(t, "TestUnrecoveredInnerPanicPreservesInnermostActive")
	Check(spUnrecAct, func(at *T) {
		m, s := 0, 0
		unrecInnerDrv.Run(at, &m, &s)
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	msgUnrecAct := spUnrecAct.requireFail(t, spyFailProperty, "[step #0: InnerBoom()] panic: shared-boom")
	if strings.Contains(msgUnrecAct, "[step #0: OuterUnrecovered()]") {
		t.Fatalf("outer step overwrote unrecovered innermost step attribution:\n%s", msgUnrecAct)
	}
	unPanicked, _, unErrs := runStandalonePanicCapture(func(sp *spyTB) {
		m, s := 0, 0
		unrecInnerDrv.Replay(sp, &m, &s, unrecInnerOp.Call())
	})
	if !unPanicked || !strings.Contains(unErrs, "[step #0: InnerBoom()] panic: shared-boom") ||
		strings.Contains(unErrs, "[step #0: OuterUnrecovered()]") {
		t.Fatalf("standalone unrecovered inner panic mismatch: panicked=%v errs=%q", unPanicked, unErrs)
	}

	// Same-callsite Replay loop where iter 0 recovers step #0 Alpha and iter 1 panics in step #1 Beta via same closure!
	loopTurn := 0
	sharedStepExec := func(_ *T, s *int) {
		*s++
		if (loopTurn == 0 && *s == 1) || (loopTurn == 1 && *s == 2) {
			sharedPanicHelper("same-stack-loop-boom")
		}
	}
	alphaOp := Op("Alpha", func(m *int) { *m++ }, sharedStepExec)
	betaOp := Op("Beta", func(m *int) { *m++ }, sharedStepExec)
	sameLoopDrv := NewDriver([]Operation[int, *int]{alphaOp, betaOp})
	spSameLoop := newSpyTB(t, "TestSameCallsiteLoopReplayPanicAttribution")
	Check(spSameLoop, func(at *T) {
		_ = Bool().Draw(at, "b")
		for iter := range 2 {
			loopTurn = iter
			func() {
				if iter == 0 {
					defer func() { _ = recover() }()
				}
				m, s := 0, 0
				sameLoopDrv.Replay(at, &m, &s, alphaOp.Call(), betaOp.Call())
			}()
		}
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	msgSameLoop := spSameLoop.requireFail(t, spyFailProperty, "[step #1: Beta()] panic: same-stack-loop-boom")
	if strings.Contains(msgSameLoop, "Alpha") {
		t.Fatalf("same-callsite loop kept stale Alpha attribution:\n%s", msgSameLoop)
	}

	// Deep (> 64 frames) recursive panic inside a Driver step exercises overflow PC capture in BOTH
	// activePanicStackSig and observeStep while preserving exact [step #0: DeepPanicStep()] attribution!
	var deepPanicRecurse func(depth int) int
	deepPanicRecurse = func(depth int) int {
		if depth <= 0 {
			panic("deep-80-frame-step-boom")
		}
		v := deepPanicRecurse(depth - 1)
		runtime.KeepAlive(depth)
		return v + 1
	}
	deepStepOp := Op("DeepPanicStep", func(m *int) { *m++ }, func(*T, *int) {
		_ = deepPanicRecurse(80)
	})
	deepStepDrv := NewDriver([]Operation[int, *int]{deepStepOp}, WithSteps(1, 1))
	spDeepAct := newSpyTB(t, "TestDeep80FrameStepPanicAttributionActive")
	Check(spDeepAct, func(at *T) {
		m, s := 0, 0
		deepStepDrv.Run(at, &m, &s)
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	spDeepAct.requireFail(t, spyFailProperty, "[step #0: DeepPanicStep()] panic: deep-80-frame-step-boom")

	// 6. Goroutine-isolated multi-actor Driver step and panic attribution on a shared active *assay.T
	//    and deep nested standalone outerTB.Helper() preservation across multi-quad tower slots (0..4).
	{
		// (a) Concurrent G1 (Alpha, slot 0) + G2 (Beta, slot 1) both mid-step reporting Errorf.
		spConcAB := newSpyTB(t, "TestConcurrentActorsIsolatedStepAttribution")
		Check(spConcAB, func(at *T) {
			_ = Bool().Draw(at, "b")
			g1InA := make(chan struct{})
			bothInA := make(chan struct{})
			g1ReportedA := make(chan struct{})
			g2ReportedA := make(chan struct{})
			noopA := Op("NoopA", func(m *int) { *m++ }, func(*T, *int) {})
			opAlphaA := Op("Alpha", func(m *int) { *m++ }, func(et *T, _ *int) {
				close(g1InA)
				<-bothInA
				et.Errorf("g1-alpha-fail")
				close(g1ReportedA)
				<-g2ReportedA
			})
			opBetaA := Op("Beta", func(m *int) { *m++ }, func(et *T, _ *int) {
				close(bothInA)
				<-g1ReportedA
				et.Errorf("g2-beta-fail")
				close(g2ReportedA)
			})
			drvA := NewDriver([]Operation[int, *int]{noopA, opAlphaA, opBetaA})
			var wg sync.WaitGroup
			wg.Add(2)
			go func() {
				defer wg.Done()
				m, s := 0, 0
				drvA.Replay(at, &m, &s, opAlphaA.Call())
			}()
			go func() {
				defer wg.Done()
				<-g1InA
				m, s := 0, 0
				drvA.Replay(at, &m, &s, noopA.Call(), opBetaA.Call())
			}()
			wg.Wait()
		}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		msgConcAB := spConcAB.requireFail(t, spyFailProperty,
			"[step #0: Alpha()] g1-alpha-fail",
			"[step #1: Beta()] g2-beta-fail",
		)
		if strings.Contains(msgConcAB, "[step #1: Beta()] g1-alpha-fail") ||
			strings.Contains(msgConcAB, "[step #0: Alpha()] g2-beta-fail") {
			t.Fatalf("cross-goroutine step attribution leak:\n%s", msgConcAB)
		}

		// (b) Out-of-order completion (G1 finishes slot 0 while G2 stays active in slot 1,
		//     G2 spawns a child helper while slot 1 is sole active slot, then G3 re-acquires slot 0).
		spOutOrder := newSpyTB(t, "TestNonLIFOCompletionAndSlotReuseAttribution")
		Check(spOutOrder, func(at *T) {
			_ = Bool().Draw(at, "b")
			g1InB := make(chan struct{})
			g2InB := make(chan struct{})
			g1ExitB := make(chan struct{})
			g2ChildDoneB := make(chan struct{})
			g3InB := make(chan struct{})
			g2DoneB := make(chan struct{})

			noopB := Op("NoopB", func(m *int) { *m++ }, func(*T, *int) {})
			opAlphaB := Op("Alpha", func(m *int) { *m++ }, func(_ *T, _ *int) {
				close(g1InB)
				<-g2InB
			})
			opBetaB := Op("Beta", func(m *int) { *m++ }, func(et *T, _ *int) {
				close(g2InB)
				<-g1ExitB
				et.Errorf("g2-after-g1-exit")
				// While slot 1 is the sole active slot (slot 0 is inactive), a child helper
				// goroutine spawned inside Beta inherits [step #1: Beta()]!
				childDone := make(chan struct{})
				go func() {
					defer close(childDone)
					et.Errorf("g2-sole-slot1-child")
				}()
				<-childDone
				close(g2ChildDoneB)
				<-g3InB
				et.Errorf("g2-concurrent-with-g3")
				close(g2DoneB)
			})
			opGammaB := Op("Gamma", func(m *int) { *m++ }, func(et *T, _ *int) {
				close(g3InB)
				<-g2DoneB
				et.Errorf("g3-reacquired-slot0")
			})
			drvB := NewDriver([]Operation[int, *int]{noopB, opAlphaB, opBetaB, opGammaB})
			var wg sync.WaitGroup
			wg.Add(3)
			go func() {
				defer wg.Done()
				m, s := 0, 0
				drvB.Replay(at, &m, &s, opAlphaB.Call())
				close(g1ExitB)
			}()
			go func() {
				defer wg.Done()
				<-g1InB
				m, s := 0, 0
				drvB.Replay(at, &m, &s, noopB.Call(), opBetaB.Call())
			}()
			go func() {
				defer wg.Done()
				<-g2ChildDoneB
				m, s := 0, 0
				drvB.Replay(at, &m, &s, noopB.Call(), noopB.Call(), opGammaB.Call())
			}()
			wg.Wait()
		}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		spOutOrder.requireFail(t, spyFailProperty,
			"[step #1: Beta()] g2-after-g1-exit",
			"[step #1: Beta()] g2-sole-slot1-child",
			"[step #1: Beta()] g2-concurrent-with-g3",
			"[step #2: Gamma()] g3-reacquired-slot0",
		)

		// (c) Trial goroutine G0 reporting at.Errorf outside withDriverAttr while G1 is mid-step
		//     MUST NOT inherit G1's [step #0: HoldStep()] prefix!
		spG0Outer := newSpyTB(t, "TestTrialGoroutineOutsideStepNeverInheritsChildStep")
		Check(spG0Outer, func(at *T) {
			_ = Bool().Draw(at, "b")
			g1MidC := make(chan struct{})
			g0DoneC := make(chan struct{})
			holdOpC := Op("HoldStep", func(m *int) { *m++ }, func(_ *T, _ *int) {
				close(g1MidC)
				<-g0DoneC
			})
			drvC := NewDriver([]Operation[int, *int]{holdOpC})
			g1Finished := make(chan struct{})
			go func() {
				defer close(g1Finished)
				m, s := 0, 0
				drvC.Replay(at, &m, &s, holdOpC.Call())
			}()
			<-g1MidC
			at.Errorf("outer-trial-check")
			close(g0DoneC)
			<-g1Finished
		}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		msgG0Outer := spG0Outer.requireFail(t, spyFailProperty, "outer-trial-check")
		if strings.Contains(msgG0Outer, "[step #") {
			t.Fatalf("G0 outside step falsely inherited child G1 step attribution:\n%s", msgG0Outer)
		}

		// (d) Sequential execFn spawning a child helper goroutine inherits [step #0: SeqParent()]
		//     across both Check and standalone TB, whereas root-goroutine calls outside withDriverAttr
		//     and unanchored background goroutines when >= 2 steps are active receive no [step #...] prefix.
		seqChildOp := Op("SeqParent", func(m *int) { *m++ }, func(et *T, _ *int) {
			done := make(chan struct{})
			go func() {
				defer close(done)
				et.Errorf("child-worker-fail")
			}()
			<-done
		})
		seqChildDrv := NewDriver([]Operation[int, *int]{seqChildOp})
		spSeqChild := newSpyTB(t, "TestSequentialStepChildGoroutineInheritsStepAttr")
		Check(spSeqChild, func(at *T) {
			_ = Bool().Draw(at, "b")
			m, s := 0, 0
			seqChildDrv.Replay(at, &m, &s, seqChildOp.Call())
		}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		spSeqChild.requireFail(t, spyFailProperty, "[step #0: SeqParent()] child-worker-fail")

		spStandaloneChild := newSpyTB(t, "TestStandaloneStepChildGoroutineInheritsStepAttr")
		sm, ss := 0, 0
		seqChildDrv.Replay(spStandaloneChild, &sm, &ss, seqChildOp.Call())
		if !strings.Contains(spStandaloneChild.joinedErrors(), "[step #0: SeqParent()] child-worker-fail") {
			t.Fatalf("standalone child worker goroutine dropped step attribution: %q", spStandaloneChild.joinedErrors())
		}

		// Standalone root-goroutine Cleanup running outside withDriverAttr while a child goroutine is
		// mid-step inside nested Replay(et, ...) MUST NOT inherit the child's [step #...] prefix,
		// and 2 concurrent standalone steps suppress ambiguous unanchored background attribution.
		spStRootAndTwoBg := newSpyTB(t, "TestStandaloneRootCleanupAndTwoActiveAmbiguousBg")
		stCleanupOuterOp := Op("StOuter", func(m *int) { *m++ }, func(et *T, _ *int) {
			et.Cleanup(func() {
				childInStep := make(chan struct{})
				releaseChild := make(chan struct{})
				childDone := make(chan struct{})
				holdOp := Op("StHold", func(m *int) { *m++ }, func(*T, *int) {
					close(childInStep)
					<-releaseChild
				})
				holdDrv := NewDriver([]Operation[int, *int]{holdOp})
				go func() {
					defer close(childDone)
					hm, hs := 0, 0
					holdDrv.Replay(et, &hm, &hs, holdOp.Call())
				}()
				<-childInStep
				et.Errorf("standalone-root-outside-step")
				twoEntered := make(chan struct{})
				bgReported := make(chan struct{})
				secondOp := Op("StSecond", func(m *int) { *m++ }, func(*T, *int) {
					close(twoEntered)
					<-bgReported
				})
				secondDrv := NewDriver([]Operation[int, *int]{secondOp})
				var wg2 sync.WaitGroup
				wg2.Add(2)
				go func() {
					defer wg2.Done()
					m2, s2 := 0, 0
					secondDrv.Replay(et, &m2, &s2, secondOp.Call())
				}()
				go func() {
					defer wg2.Done()
					<-twoEntered
					et.Errorf("standalone-two-active-bg")
					close(bgReported)
				}()
				wg2.Wait()
				close(releaseChild)
				<-childDone
			})
		})
		stCleanupOuterDrv := NewDriver([]Operation[int, *int]{stCleanupOuterOp})
		om, os := 0, 0
		stCleanupOuterDrv.Replay(spStRootAndTwoBg, &om, &os, stCleanupOuterOp.Call())
		spStRootAndTwoBg.runCleanups()
		stRootErrs := spStRootAndTwoBg.joinedErrors()
		if !strings.Contains(stRootErrs, "standalone-root-outside-step") ||
			!strings.Contains(stRootErrs, "standalone-two-active-bg") ||
			strings.Contains(stRootErrs, "[step #") {
			t.Fatalf("standalone root/ambiguous-bg attribution leaked [step #...]: %q", stRootErrs)
		}

		spTwoBg := newSpyTB(t, "TestTwoConcurrentStepsUnanchoredBgGoroutineReturnsEmpty")
		Check(spTwoBg, func(at *T) {
			_ = Bool().Draw(at, "b")
			twoActive1 := make(chan struct{})
			twoActive2 := make(chan struct{})
			bgDone := make(chan struct{})
			waitTwoOp := Op("WaitTwo", func(m *int) { *m++ }, func(_ *T, s *int) {
				if *s == 0 {
					close(twoActive1)
				} else {
					close(twoActive2)
				}
				<-bgDone
			})
			waitTwoDrv := NewDriver([]Operation[int, *int]{waitTwoOp})
			var wg sync.WaitGroup
			wg.Add(3)
			go func() {
				defer wg.Done()
				m, s := 0, 0
				waitTwoDrv.Replay(at, &m, &s, waitTwoOp.Call())
			}()
			go func() {
				defer wg.Done()
				<-twoActive1
				m, s := 0, 1
				waitTwoDrv.Replay(at, &m, &s, waitTwoOp.Call())
			}()
			go func() {
				defer wg.Done()
				<-twoActive2
				at.Errorf("unanchored-bg-when-two-active")
				close(bgDone)
			}()
			wg.Wait()
		}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		msgTwoBg := spTwoBg.requireFail(t, spyFailProperty, "unanchored-bg-when-two-active")
		if strings.Contains(msgTwoBg, "[step #") {
			t.Fatalf("ambiguous background goroutine falsely attributed when 2 steps active:\n%s", msgTwoBg)
		}

		// (e) Concurrent G1 recovering a panic around step1.Exec(at, sut) while G0 unwinds
		//     an unrecovered step #0 panic MUST NOT clobber G0's [step #0: StepZero()] attribution!
		pOp0 := Op("StepZero", func(m *int) { *m = 1 }, func(*T, *int) {
			panic("g0-unrecovered-step0-boom")
		}).Pre(func(m *int) bool { return *m == 0 })
		pOp1 := Op("StepOne", func(m *int) { *m = 2 }, func(*T, *int) {
			panic("g1-recovered-step1-boom")
		}).Pre(func(m *int) bool { return *m == 1 })
		pDrv := NewDriver([]Operation[int, *int]{pOp0, pOp1}, WithSteps(2, 2))
		var pPlan Plan[int, *int]
		spBuildP := newSpyTB(t, "BuildConcurrentPanicPlan")
		Check(spBuildP, func(at *T) {
			pPlan = pDrv.GenPlan(func() int { return 0 }).Draw(at, "pp")
		}, WithChecks(1), WithEnv(nil))
		spBuildP.requirePass(t)
		pSteps := pPlan.Steps()

		spConcPanic := newSpyTB(t, "TestConcurrentRecoveredPanicDoesNotClobberUnrecoveredStepPanic")
		Check(spConcPanic, func(at *T) {
			_ = Bool().Draw(at, "b")
			g0Unwinding := make(chan struct{})
			g1RecoveredDone := make(chan struct{})
			go func() {
				<-g0Unwinding
				defer close(g1RecoveredDone)
				defer func() { _ = recover() }()
				s1 := 0
				pSteps[1].Exec(at, &s1)
			}()
			defer func() {
				close(g0Unwinding)
				<-g1RecoveredDone
			}()
			s0 := 0
			pSteps[0].Exec(at, &s0)
		}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		msgConcPanic := spConcPanic.requireFail(t, spyFailProperty,
			"[step #0: StepZero()] panic: g0-unrecovered-step0-boom",
		)
		if strings.Contains(msgConcPanic, "StepOne") {
			t.Fatalf("G1 recovered panic leaked StepOne onto G0 panic:\n%s", msgConcPanic)
		}

		// (f) 5-level nested standalone Replay (slots 0, 1, 2, 3, 4 covering Slot0 and Q0..Q3)
		//     with outerTB.Helper() in every user callback MUST preserve 0 leaked internal assay frames!
		spDeepHelper := newSpyTB(t, "TestStandaloneFiveLevelNestedDriverAttrHelperChain")
		var nestDrvs [5]*Driver[int, *int]
		var nestOps [5]*UnitOp[int, *int]
		for lvl := 4; lvl >= 0; lvl-- {
			curLvl := lvl
			nestOps[curLvl] = Op(fmt.Sprintf("NestLvl%d", curLvl), func(m *int) { *m++ }, func(et *T, _ *int) {
				spDeepHelper.Helper()
				et.Errorf("nest-lvl-%d-err", curLvl)
				if curLvl+1 < len(nestDrvs) {
					nm, ns := 0, 0
					nestDrvs[curLvl+1].Replay(et, &nm, &ns, nestOps[curLvl+1].Call())
				}
			})
			nestDrvs[curLvl] = NewDriver([]Operation[int, *int]{nestOps[curLvl]})
		}
		nm0, ns0 := 0, 0
		nestDrvs[0].Replay(spDeepHelper, &nm0, &ns0, nestOps[0].Call())
		spDeepHelper.requireCallerSitesExternal(t)
		for lvl := range 5 {
			want := fmt.Sprintf("[step #0: NestLvl%d()] nest-lvl-%d-err", lvl, lvl)
			if !strings.Contains(spDeepHelper.joinedErrors(), want) {
				t.Fatalf("missing nested standalone level %d error %q in:\n%s", lvl, want, spDeepHelper.joinedErrors())
			}
		}
	}
}

func consumeTestingTBHelper(tb testing.TB, tag string) string {
	tb.Helper()
	if tb.Name() == "" {
		tb.Fatalf("empty Name() on testing.TB bridge")
	}
	dir := tb.TempDir()
	_, _ = tb.Output().Write([]byte("out:" + tag + "\n"))
	tb.Log("log:" + tag)
	tb.Logf("logf:%s", tag)
	return dir
}

func failViaTestingTBHelper(tb testing.TB, mode string) {
	tb.Helper()
	switch mode {
	case "error":
		tb.Error("bridge-error")
	case "errorf":
		tb.Errorf("bridge-errorf-%d", 7)
	case "fail":
		tb.Fail()
	case "failnow":
		tb.FailNow()
	case "fatal":
		tb.Fatal("bridge-fatal")
	case "fatalf":
		tb.Fatalf("bridge-fatalf-%d", 9)
	}
}

func twoLevelTestingTBHelper(tb testing.TB, mode string) {
	tb.Helper()
	failViaTestingTBHelper(tb, mode)
}

func invokeTestingTBAtDepth(tb testing.TB, depthName string) {
	tb.Helper()
	if depthName == "1lvl" {
		failViaTestingTBHelper(tb, "error")
		return
	}
	twoLevelTestingTBHelper(tb, "errorf")
}

func requireSpyEventAtExactSite(t *testing.T, spy *spyTB, wantKind, wantSite string) {
	t.Helper()
	spy.mu.Lock()
	evs := slices.Clone(spy.events)
	spy.mu.Unlock()
	wantSuffix := "@" + wantSite
	for _, ev := range evs {
		if ev.kind == wantKind && strings.HasSuffix(ev.site, wantSuffix) {
			return
		}
	}
	t.Fatalf("spyTB %q events %+v missing kind=%q at exact caller site %q", spy.name, evs, wantKind, wantSite)
}

func TestTestingTBBridgeForwardingLifecycleAndDriverAttributionModel(t *testing.T) {
	// 1. Active trial forwarding across all 15 assay.TB methods: isolated per-trial TempDir,
	//    Context cancellation before LIFO Cleanup, Helper caller-frame skipping, Output/Log/Logf,
	//    and Failed/Skipped outcome lattice across pass, unshadowed Discard, and failure-shadowed Discard.
	var trialDirs []string
	var cleanupOrder []string
	var activeBodySkipped, unshadowedDiscardCleanupSkipped, unshadowedDiscardCleanupFailed bool
	var shadowedCleanupSkipped, shadowedCleanupFailed bool
	var postDiscardTB, postPassTB testing.TB

	spyPassAndDisc := newSpyTB(t, "TestTestingTBBridgePassAndDiscard")
	trialNum := 0
	stBridge := Check(spyPassAndDisc, func(at *T) {
		trialNum++
		_ = Range(1, 5).Draw(at, "x")
		tb := at.TestingTB()
		if tb.Skipped() || tb.Failed() {
			at.Fatalf("fresh trial bridge reported Skipped=%v Failed=%v", tb.Skipped(), tb.Failed())
		}
		activeBodySkipped = activeBodySkipped || tb.Skipped()
		ctx := tb.Context()
		if ctx.Err() != nil {
			at.Fatalf("active trial Context already cancelled: %v", ctx.Err())
		}
		dir := consumeTestingTBHelper(tb, "pass")
		if err := os.WriteFile(filepath.Join(dir, "probe.txt"), []byte("ok"), 0o600); err != nil {
			at.Fatalf("WriteFile in TestingTB().TempDir(): %v", err)
		}
		trialDirs = append(trialDirs, dir)

		isDiscardTrial := trialNum == 1
		tb.Cleanup(func() {
			cleanupOrder = append(cleanupOrder, "first")
			if ctx.Err() == nil {
				t.Errorf("trial Context was not cancelled before TestingTB().Cleanup ran")
			}
			if isDiscardTrial {
				unshadowedDiscardCleanupSkipped = tb.Skipped()
				unshadowedDiscardCleanupFailed = tb.Failed()
			}
		})
		tb.Cleanup(func() {
			cleanupOrder = append(cleanupOrder, "second")
		})
		if isDiscardTrial {
			postDiscardTB = tb
			at.Discard("unmet-precondition")
		}
		postPassTB = tb
	}, WithChecks(2), WithSeed(3), WithEnv(nil))
	spyPassAndDisc.requirePass(t)
	spyPassAndDisc.requireCallerSitesExternal(t)
	if stBridge.Checks != 2 || stBridge.Discards != 1 {
		t.Fatalf("unexpected bridge stats: %+v", stBridge)
	}
	if activeBodySkipped || !unshadowedDiscardCleanupSkipped || unshadowedDiscardCleanupFailed {
		t.Fatalf("Discard Skipped/Failed lattice mismatch: activeSkipped=%v discCleanupSkipped=%v discCleanupFailed=%v",
			activeBodySkipped, unshadowedDiscardCleanupSkipped, unshadowedDiscardCleanupFailed)
	}
	if postDiscardTB == nil || !postDiscardTB.Skipped() || postDiscardTB.Failed() {
		t.Fatalf("post-trial discarded TestingTB handle Skipped/Failed mismatch")
	}
	if postPassTB == nil || postPassTB.Skipped() || postPassTB.Failed() {
		t.Fatalf("post-trial passed TestingTB handle Skipped/Failed mismatch")
	}
	if len(cleanupOrder) < 2 || cleanupOrder[0] != "second" || cleanupOrder[1] != "first" {
		t.Fatalf("TestingTB.Cleanup did not run in LIFO order: %v", cleanupOrder)
	}
	for _, d := range trialDirs {
		if _, err := os.Stat(d); !os.IsNotExist(err) {
			t.Fatalf("per-trial TestingTB().TempDir() %q was not cleaned up: err=%v", d, err)
		}
	}

	// Failure-shadowed Discard: Error before Discard resolves to Failed() == true and Skipped() == false in Cleanup.
	spyShadowed := newSpyTB(t, "TestTestingTBShadowedDiscard")
	Check(spyShadowed, func(at *T) {
		_ = Bool().Draw(at, "b")
		tb := at.TestingTB()
		tb.Cleanup(func() {
			shadowedCleanupSkipped = tb.Skipped()
			shadowedCleanupFailed = tb.Failed()
		})
		failViaTestingTBHelper(tb, "error")
		if !tb.Failed() || tb.Skipped() {
			t.Errorf("after tb.Error: Failed=%v Skipped=%v, want true/false", tb.Failed(), tb.Skipped())
		}
		at.Discard("shadowed-by-error")
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	spyShadowed.requireFail(t, spyFailProperty, "bridge-error")
	if shadowedCleanupSkipped || !shadowedCleanupFailed {
		t.Fatalf("failure-shadowed Discard in Cleanup gave Skipped=%v Failed=%v, want false/true",
			shadowedCleanupSkipped, shadowedCleanupFailed)
	}

	// UnexpectedGoexit-shadowed Discard: raw runtime.Goexit() in a later-registered LIFO Cleanup
	// after Discard leaves t.failed == false, t.unexpectedGoexit == true, and t.discarded == true,
	// resolving to Failed() == true and Skipped() == false in outer Cleanup and post-trial.
	var goexitShadowedCleanupSkipped, goexitShadowedCleanupFailed, goexitOuterCleanupRan bool
	var postGoexitShadowedTB testing.TB
	spyGoexitShadowed := newSpyTB(t, "TestTestingTBGoexitShadowedDiscard")
	Check(spyGoexitShadowed, func(at *T) {
		_ = Bool().Draw(at, "b")
		tb := at.TestingTB()
		postGoexitShadowedTB = tb
		tb.Cleanup(func() {
			goexitOuterCleanupRan = true
			goexitShadowedCleanupSkipped = tb.Skipped()
			goexitShadowedCleanupFailed = tb.Failed()
		})
		tb.Cleanup(func() {
			runtime.Goexit()
		})
		at.Discard("shadowed-by-goexit")
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	spyGoexitShadowed.requireFail(t, spyFailProperty, "unexpected runtime.Goexit() in trial or cleanup")
	if !goexitOuterCleanupRan || goexitShadowedCleanupSkipped || !goexitShadowedCleanupFailed {
		t.Fatalf("UnexpectedGoexit-shadowed Discard in outer Cleanup gave ran=%v Skipped=%v Failed=%v, want true/false/true",
			goexitOuterCleanupRan, goexitShadowedCleanupSkipped, goexitShadowedCleanupFailed)
	}
	if postGoexitShadowedTB == nil || postGoexitShadowedTB.Skipped() || !postGoexitShadowedTB.Failed() {
		t.Fatalf("post-trial UnexpectedGoexit-shadowed TestingTB handle gave Skipped=%v Failed=%v, want false/true",
			postGoexitShadowedTB != nil && postGoexitShadowedTB.Skipped(),
			postGoexitShadowedTB != nil && postGoexitShadowedTB.Failed())
	}

	// Exercise Errorf, Fail, FailNow, Fatal, and Fatalf via TestingTB() across trial and Driver attribution scopes.
	for _, fc := range []struct {
		mode string
		want string
	}{
		{"errorf", "bridge-errorf-7"},
		{"fail", "property failed"},
		{"failnow", "property failed"},
		{"fatal", "bridge-fatal"},
		{"fatalf", "bridge-fatalf-9"},
	} {
		sp := newSpyTB(t, "TestTestingTBFailMode_"+fc.mode)
		Check(sp, func(at *T) {
			_ = Bool().Draw(at, "b")
			tb := at.TestingTB()
			_ = consumeTestingTBHelper(tb, fc.mode)
			failViaTestingTBHelper(tb, fc.mode)
			if fc.mode == "failnow" || fc.mode == "fatal" || fc.mode == "fatalf" {
				t.Errorf("%s via TestingTB() returned instead of aborting trial", fc.mode)
			}
		}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		out := sp.requireFail(t, spyFailProperty, fc.want)
		if !strings.Contains(out, "out:"+fc.mode) || !strings.Contains(out, "log:"+fc.mode) || !strings.Contains(out, "logf:"+fc.mode) {
			t.Fatalf("%s failure report missing Output/Log/Logf lines:\n%s", fc.mode, out)
		}
	}

	// 2. Driver [init invariant] and [step #k: ...] attribution + Helper() frame skipping
	//    across BOTH active trial Driver.Run and standalone Driver.Replay bridges.
	invCheckInit := false
	stepOp := Op("StepBridgeOp", func(m *int) { *m++ }, func(et *T, _ *int) {
		tb := et.TestingTB()
		_ = consumeTestingTBHelper(tb, "step")
		failViaTestingTBHelper(tb, "errorf")
	})
	drv := WithInvariant(
		NewDriver([]Operation[int, *int]{stepOp}, WithSteps(1, 1)),
		func(m *int) int { return *m },
		func(et *T, _ *int, snap int) {
			if invCheckInit && snap == 0 {
				failViaTestingTBHelper(et.TestingTB(), "error")
			}
		},
	)
	invCheckInit = true
	spyDrvTrial := newSpyTB(t, "TestTestingTBDriverTrialAttribution")
	Check(spyDrvTrial, func(at *T) {
		m, s := 0, 0
		drv.Run(at, &m, &s)
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	spyDrvTrial.requireFail(t, spyFailProperty,
		"[init invariant] bridge-error",
		"[step #0: StepBridgeOp()] bridge-errorf-7",
	)

	spyDrvStandalone := newSpyTB(t, "TestTestingTBDriverStandaloneAttribution")
	standaloneCleanupRan := false
	stepOpClean := Op("StepBridgeOp", func(m *int) { *m++ }, func(et *T, _ *int) {
		tb := et.TestingTB()
		tb.Cleanup(func() { standaloneCleanupRan = true })
		_ = consumeTestingTBHelper(tb, "step")
		failViaTestingTBHelper(tb, "errorf")
	})
	drvSt := WithInvariant(
		NewDriver([]Operation[int, *int]{stepOpClean}, WithSteps(1, 1)),
		func(m *int) int { return *m },
		func(et *T, _ *int, snap int) {
			if invCheckInit && snap == 0 {
				failViaTestingTBHelper(et.TestingTB(), "error")
			}
		},
	)
	mSt, sSt := 0, 0
	drvSt.Replay(spyDrvStandalone, &mSt, &sSt, stepOpClean.Call())
	spyDrvStandalone.runCleanups()
	spyDrvStandalone.requireCallerSitesExternal(t)
	if !standaloneCleanupRan ||
		!strings.Contains(spyDrvStandalone.joinedErrors(), "[init invariant] bridge-error") ||
		!strings.Contains(spyDrvStandalone.joinedErrors(), "[step #0: StepBridgeOp()] bridge-errorf-7") {
		t.Fatalf("standalone Driver.Replay TestingTB attribution/cleanup mismatch (cleaned=%v):\n%s",
			standaloneCleanupRan, spyDrvStandalone.joinedErrors())
	}

	// Standalone Fail, FailNow, Fatal, Fatalf, and Skipped() delegation on nonExitingTB / spyTB.
	for _, stMode := range []string{"fail", "failnow", "fatal", "fatalf"} {
		ne := nonExitingTB{spyTB: newSpyTB(t, "StandaloneMode_"+stMode)}
		opSt := Op("StOp", func(*int) {}, func(et *T, _ *int) {
			failViaTestingTBHelper(et.TestingTB(), stMode)
		})
		m, s := 0, 0
		NewDriver([]Operation[int, *int]{opSt}).Replay(ne, &m, &s, opSt.Call())
		ne.requireCallerSitesExternal(t)
		if !ne.Failed() {
			t.Fatalf("standalone %s did not mark outer TB failed", stMode)
		}
	}

	spySkipOuter := newSpyTB(t, "StandaloneSkippedDelegation")
	spySkipOuter.skipped = true
	var gotSkipBeforeFail, gotSkipAfterFail bool
	opSkipCheck := Op("SkipCheck", func(*int) {}, func(et *T, _ *int) {
		tb := et.TestingTB()
		gotSkipBeforeFail = tb.Skipped()
		tb.Fail()
		gotSkipAfterFail = tb.Skipped()
	})
	mSk, sSk := 0, 0
	NewDriver([]Operation[int, *int]{opSkipCheck}).Replay(spySkipOuter, &mSk, &sSk, opSkipCheck.Call())
	spySkipOuter.requireCallerSitesExternal(t)
	if !gotSkipBeforeFail || gotSkipAfterFail {
		t.Fatalf("standalone Skipped() lattice = (before=%v, after=%v), want (true, false)",
			gotSkipBeforeFail, gotSkipAfterFail)
	}
	if (testingTBBridge{at: &T{standalone: true}}).Skipped() {
		t.Fatalf("standalone TestingTB with non-Skipped outerTB returned true")
	}

	// 3. Exact caller file:line attribution across 1-level and 2-level nested Helper() chains
	//    in active trial mode (body, Cleanup, and child goroutine) and standalone Driver.Replay,
	//    Plan.Run, Plan.CheckInit, and Step.Exec modes (body, Cleanup, and child goroutine).
	for _, depthName := range []string{"1lvl", "2lvl"} {
		// (a) Active trial body exact file:line display site.
		var wantBodySite string
		spTrialBody := newSpyTB(t, "TestExactHelperSiteTrialBody_"+depthName)
		Check(spTrialBody, func(at *T) {
			_ = Bool().Draw(at, "b")
			tb := at.TestingTB()
			_, f, l, _ := runtime.Caller(0)
			wantBodySite = filepath.Base(f) + ":" + strconv.Itoa(l+2)
			invokeTestingTBAtDepth(tb, depthName)
		}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		spTrialBody.requireFail(t, spyFailProperty, "at "+wantBodySite)

		// (b) Active trial Cleanup exact file:line display site.
		var wantCleanSite string
		spTrialClean := newSpyTB(t, "TestExactHelperSiteTrialCleanup_"+depthName)
		Check(spTrialClean, func(at *T) {
			_ = Bool().Draw(at, "b")
			tb := at.TestingTB()
			tb.Cleanup(func() {
				_, f, l, _ := runtime.Caller(0)
				wantCleanSite = filepath.Base(f) + ":" + strconv.Itoa(l+2)
				invokeTestingTBAtDepth(tb, depthName)
			})
		}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		spTrialClean.requireFail(t, spyFailProperty, "at "+wantCleanSite)

		// (c) Active trial child goroutine exact file:line display site.
		var wantChildSite string
		spTrialChild := newSpyTB(t, "TestExactHelperSiteTrialChild_"+depthName)
		Check(spTrialChild, func(at *T) {
			_ = Bool().Draw(at, "b")
			tb := at.TestingTB()
			done := make(chan struct{})
			go func() {
				defer close(done)
				_, f, l, _ := runtime.Caller(0)
				wantChildSite = filepath.Base(f) + ":" + strconv.Itoa(l+2)
				invokeTestingTBAtDepth(tb, depthName)
			}()
			<-done
		}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		spTrialChild.requireFail(t, spyFailProperty, "at "+wantChildSite)

		// (d) Standalone Driver.Replay, Plan.Run, Plan.CheckInit, and Step.Exec exact file:line sites,
		//     plus standalone Cleanup and standalone child goroutine exact file:line attribution.
		var siteStepBody, siteInitBody, siteCleanBody, siteChildBody string
		opAttr := Op("AttrStep", func(m *int) { *m++ }, func(et *T, _ *int) {
			tb := et.TestingTB()
			_, f, l, _ := runtime.Caller(0)
			siteStepBody = filepath.Base(f) + ":" + strconv.Itoa(l+2)
			invokeTestingTBAtDepth(tb, depthName)

			tb.Cleanup(func() {
				_, cf, cl, _ := runtime.Caller(0)
				siteCleanBody = filepath.Base(cf) + ":" + strconv.Itoa(cl+2)
				invokeTestingTBAtDepth(tb, depthName)
			})

			ch := make(chan struct{})
			go func() {
				defer close(ch)
				_, gf, gl, _ := runtime.Caller(0)
				siteChildBody = filepath.Base(gf) + ":" + strconv.Itoa(gl+2)
				invokeTestingTBAtDepth(tb, depthName)
			}()
			<-ch
		})
		drvAttr := WithInvariant(
			NewDriver([]Operation[int, *int]{opAttr}, WithSteps(1, 1)),
			func(m *int) int { return *m },
			func(et *T, _ *int, snap int) {
				if snap == 0 {
					tb := et.TestingTB()
					_, f, l, _ := runtime.Caller(0)
					siteInitBody = filepath.Base(f) + ":" + strconv.Itoa(l+2)
					invokeTestingTBAtDepth(tb, depthName)
				}
			},
		)

		spStReplay := newSpyTB(t, "TestExactHelperSiteStandaloneReplay_"+depthName)
		mr, sr := 0, 0
		drvAttr.Replay(spStReplay, &mr, &sr, opAttr.Call())
		spStReplay.runCleanups()
		spStReplay.requireCallerSitesExternal(t)
		requireSpyEventAtExactSite(t, spStReplay, "error", siteInitBody)
		requireSpyEventAtExactSite(t, spStReplay, "error", siteStepBody)
		requireSpyEventAtExactSite(t, spStReplay, "error", siteCleanBody)
		requireSpyEventAtExactSite(t, spStReplay, "error", siteChildBody)

		var attrPlan Plan[int, *int]
		spBuildPlan := newSpyTB(t, "BuildExactAttrPlan_"+depthName)
		Check(spBuildPlan, func(at *T) {
			attrPlan = drvAttr.GenPlan(func() int { return 0 }).Draw(at, "ap")
		}, WithChecks(1), WithEnv(nil))
		spBuildPlan.requirePass(t)

		spStPlanInit := newSpyTB(t, "TestExactHelperSiteStandalonePlanCheckInit_"+depthName)
		si := 0
		attrPlan.CheckInit(spStPlanInit, &si)
		spStPlanInit.requireCallerSitesExternal(t)
		requireSpyEventAtExactSite(t, spStPlanInit, "error", siteInitBody)

		spStPlanRun := newSpyTB(t, "TestExactHelperSiteStandalonePlanRun_"+depthName)
		sp := 0
		attrPlan.Run(spStPlanRun, &sp)
		spStPlanRun.runCleanups()
		spStPlanRun.requireCallerSitesExternal(t)
		requireSpyEventAtExactSite(t, spStPlanRun, "error", siteInitBody)
		requireSpyEventAtExactSite(t, spStPlanRun, "error", siteStepBody)
		requireSpyEventAtExactSite(t, spStPlanRun, "error", siteCleanBody)
		requireSpyEventAtExactSite(t, spStPlanRun, "error", siteChildBody)

		spStStepExec := newSpyTB(t, "TestExactHelperSiteStandaloneStepExec_"+depthName)
		se := 0
		attrPlan.Steps()[0].Exec(spStStepExec, &se)
		spStStepExec.runCleanups()
		spStStepExec.requireCallerSitesExternal(t)
		requireSpyEventAtExactSite(t, spStStepExec, "error", siteStepBody)
		requireSpyEventAtExactSite(t, spStStepExec, "error", siteCleanBody)
		requireSpyEventAtExactSite(t, spStStepExec, "error", siteChildBody)
	}

	// Standalone unrecovered panic caller-site attribution across Driver.Replay, Plan.CheckInit,
	// Plan.Run (both init and nested Step.Exec), Step.Exec, and nested Plan.Run(et.TestingTB()).
	{
		opStPanic := Op("StPanicStep", func(m *int) { *m++ }, func(et *T, mode *int) {
			et.TestingTB().Helper()
			if *mode == 2 {
				panic("st-step-panic")
			}
		})
		drvStPanic := WithInvariant(
			NewDriver([]Operation[int, *int]{opStPanic}, WithSteps(1, 1)),
			func(m *int) int { return *m },
			func(et *T, mode *int, snap int) {
				et.TestingTB().Helper()
				if snap == 0 && *mode == 1 {
					panic("st-init-panic")
				}
			},
		)
		var stPanicPlan Plan[int, *int]
		spBuildStP := newSpyTB(t, "BuildStPanicPlan")
		Check(spBuildStP, func(at *T) {
			stPanicPlan = drvStPanic.GenPlan(func() int { return 0 }).Draw(at, "spp")
		}, WithChecks(1), WithEnv(nil))
		spBuildStP.requirePass(t)

		spRepP := newSpyTB(t, "TestStPanicCallerSiteReplay")
		var siteRepP string
		panRep, _ := catchPanicForTest(func() {
			m, mode := 0, 2
			_, f, l, _ := runtime.Caller(0)
			siteRepP = filepath.Base(f) + ":" + strconv.Itoa(l+2)
			drvStPanic.Replay(spRepP, &m, &mode, opStPanic.Call())
		})
		if !panRep {
			t.Fatal("expected Replay panic")
		}
		spRepP.requireCallerSitesExternal(t)
		requireSpyEventAtExactSite(t, spRepP, "error", siteRepP)

		spInitP := newSpyTB(t, "TestStPanicCallerSitePlanCheckInit")
		var siteInitP string
		panInit, _ := catchPanicForTest(func() {
			mode := 1
			_, f, l, _ := runtime.Caller(0)
			siteInitP = filepath.Base(f) + ":" + strconv.Itoa(l+2)
			stPanicPlan.CheckInit(spInitP, &mode)
		})
		if !panInit {
			t.Fatal("expected Plan.CheckInit panic")
		}
		spInitP.requireCallerSitesExternal(t)
		requireSpyEventAtExactSite(t, spInitP, "error", siteInitP)

		spRunInitP := newSpyTB(t, "TestStPanicCallerSitePlanRunInit")
		var siteRunInitP string
		panRunInit, _ := catchPanicForTest(func() {
			mode := 1
			_, f, l, _ := runtime.Caller(0)
			siteRunInitP = filepath.Base(f) + ":" + strconv.Itoa(l+2)
			stPanicPlan.Run(spRunInitP, &mode)
		})
		if !panRunInit {
			t.Fatal("expected Plan.Run init panic")
		}
		spRunInitP.requireCallerSitesExternal(t)
		requireSpyEventAtExactSite(t, spRunInitP, "error", siteRunInitP)

		spRunStepP := newSpyTB(t, "TestStPanicCallerSitePlanRunStep")
		var siteRunStepP string
		panRunStep, _ := catchPanicForTest(func() {
			mode := 2
			_, f, l, _ := runtime.Caller(0)
			siteRunStepP = filepath.Base(f) + ":" + strconv.Itoa(l+2)
			stPanicPlan.Run(spRunStepP, &mode)
		})
		if !panRunStep {
			t.Fatal("expected Plan.Run step panic")
		}
		spRunStepP.requireCallerSitesExternal(t)
		requireSpyEventAtExactSite(t, spRunStepP, "error", siteRunStepP)

		spStepP := newSpyTB(t, "TestStPanicCallerSiteStepExec")
		var siteStepP string
		panStep, _ := catchPanicForTest(func() {
			mode := 2
			_, f, l, _ := runtime.Caller(0)
			siteStepP = filepath.Base(f) + ":" + strconv.Itoa(l+2)
			stPanicPlan.Steps()[0].Exec(spStepP, &mode)
		})
		if !panStep {
			t.Fatal("expected Step.Exec panic")
		}
		spStepP.requireCallerSitesExternal(t)
		requireSpyEventAtExactSite(t, spStepP, "error", siteStepP)
	}

	// 4. Passing active at.TestingTB() into Plan.Run, Plan.CheckInit, Step.Exec, and Driver.Replay
	//    unwraps directly into the active trial *T: forwarding Event, Classify, HasReached, Target,
	//    FlushRepro, Verdict, OnFailure, single-diagnostic [step #k] verdictPanic latching, and
	//    draw-lock contract refusals without creating a standalone modeStandaloneBridge wrapper.
	{
		var eagerBuf bytes.Buffer
		var sawHasReached [4]bool
		opForward := Op("FwdStep", func(m *int) { *m++ }, func(et *T, mode *int) {
			switch *mode {
			case 0:
				if et.HasReached("step_ev") {
					sawHasReached[0] = true
				}
				et.Event("step_ev")
				et.Classify("step_cls", true)
				et.Target("step_tgt", 12.5)
				et.FlushRepro()
				et.OnFailure(func() string { return "passing-trial-never-emitted" })
			case 1:
				if et.HasReached("rp_ev") {
					sawHasReached[1] = true
				}
				et.Event("rp_ev")
				et.Classify("rp_cls", true)
				et.Target("rp_tgt", 25.0)
				et.FlushRepro()
			}
		})
		drvForward := WithInvariant(
			NewDriver([]Operation[int, *int]{opForward}, WithSteps(1, 1)),
			func(m *int) int { return *m },
			func(et *T, mode *int, snap int) {
				if snap == 0 && *mode == 2 {
					if et.HasReached("init_ev") {
						sawHasReached[2] = true
					}
					et.Event("init_ev")
					et.Classify("init_cls", true)
					et.Target("init_tgt", 7.5)
					et.FlushRepro()
				}
				if snap == 1 && *mode == 3 {
					if et.HasReached("plan_ev") {
						sawHasReached[3] = true
					}
					et.Event("plan_ev")
					et.Classify("plan_cls", true)
					et.Target("plan_tgt", 50.0)
					et.FlushRepro()
				}
			},
		)

		spUnwrapPass := newSpyTB(t, "TestActiveTestingTBUnwrapsAcrossAllFourDriverEntrypoints")
		stUnwrap := Check(spUnwrapPass, func(at *T) {
			_ = Range(0, 100).Draw(at, "trial_seq")
			plan := drvForward.GenPlan(func() int { return 0 }).Draw(at, "p")
			tb := at.TestingTB()

			mStep := 0
			plan.Steps()[0].Exec(tb, &mStep)

			mRepModel, mRepSUT := 0, 1
			drvForward.Replay(tb, &mRepModel, &mRepSUT, opForward.Call())

			mInit := 2
			plan.CheckInit(tb, &mInit)

			mPlan := 3
			plan.Run(tb, &mPlan)
		}, WithChecks(2), WithSeed(19), WithEagerOutput(&eagerBuf), WithEnv(nil))
		spUnwrapPass.requirePass(t)
		if strings.Contains(spUnwrapPass.joinedLogs(), "passing-trial-never-emitted") {
			t.Fatalf("passing active TestingTB trial flushed standalone OnFailure to logs: %q", spUnwrapPass.joinedLogs())
		}
		for i, hit := range sawHasReached {
			if !hit {
				t.Fatalf("entrypoint #%d never observed HasReached==true on trial 2 via active TestingTB()", i)
			}
		}
		for _, lbl := range []string{"step_ev", "step_cls", "rp_ev", "rp_cls", "init_ev", "init_cls", "plan_ev", "plan_cls"} {
			if stUnwrap.Labels[lbl] != 2 {
				t.Fatalf("active TestingTB() label %q count = %d, want 2 (labels=%v)", lbl, stUnwrap.Labels[lbl], stUnwrap.Labels)
			}
		}
		if stUnwrap.Targets["step_tgt"] != 12.5 || stUnwrap.Targets["rp_tgt"] != 25.0 ||
			stUnwrap.Targets["init_tgt"] != 7.5 || stUnwrap.Targets["plan_tgt"] != 50.0 {
			t.Fatalf("active TestingTB() Targets = %v", stUnwrap.Targets)
		}
		if strings.Count(eagerBuf.String(), "assay: flush repro: ASSAY_REPLAY=") != 8 {
			t.Fatalf("active TestingTB() FlushRepro count = %d, want 8:\n%s",
				strings.Count(eagerBuf.String(), "assay: flush repro: ASSAY_REPLAY="), eagerBuf.String())
		}

		// Verdict, OnFailure, and single-diagnostic [step #0] panic verdict latching across
		// Plan.Run(at.TestingTB()), Step.Exec(at.TestingTB()), and Driver.Replay(at.TestingTB()).
		opVerdictAndDiag := Op("VerdictStep", func(m *int) { *m++ }, func(et *T, v *int) {
			if *v >= 5 {
				et.Verdict("custom-bridge-verdict")
				et.OnFailure(func() string { return fmt.Sprintf("bridge-on-fail-val=%d", *v) })
				et.Errorf("verdict-step-failed-%d", *v)
			}
		})
		drvVerdict := NewDriver([]Operation[int, *int]{opVerdictAndDiag}, WithSteps(1, 1))
		spVerdict := newSpyTB(t, "TestActiveTestingTBForwardsVerdictAndOnFailureAcrossShrinking")
		Check(spVerdict, func(at *T) {
			v := Range(0, 20).Draw(at, "v")
			plan := drvVerdict.GenPlan(func() int { return 0 }).Draw(at, "vp")
			plan.Run(at.TestingTB(), &v)
		}, WithChecks(30), WithSeed(7), WithEnv(nil))
		spVerdict.requireFail(t, spyFailProperty,
			"[step #0: VerdictStep()] verdict-step-failed-5",
			"bridge-on-fail-val=5",
		)

		opPanicStep := Op("BoomStep", func(m *int) { *m++ }, func(_ *T, shouldPanic *bool) {
			if *shouldPanic {
				panic("active-bridge-step-boom")
			}
		})
		drvPanic := NewDriver([]Operation[int, *bool]{opPanicStep}, WithSteps(1, 1))
		for _, panicEntry := range []string{"Plan.Run", "Step.Exec", "Driver.Replay"} {
			spPanic := newSpyTB(t, "TestActiveTestingTBPanicLatch_"+panicEntry)
			Check(spPanic, func(at *T) {
				n := Range(5, 20).Draw(at, "n")
				plan := drvPanic.GenPlan(func() int { return 0 }).Draw(at, "bp")
				fire := n >= 5
				tb := at.TestingTB()
				switch panicEntry {
				case "Plan.Run":
					plan.Run(tb, &fire)
				case "Step.Exec":
					plan.Steps()[0].Exec(tb, &fire)
				case "Driver.Replay":
					m := 0
					drvPanic.Replay(tb, &m, &fire, opPanicStep.Call())
				}
			}, WithChecks(5), WithSeed(3), WithShrinkTrials(5), WithEnv(nil))
			outPanic := spPanic.requireFail(t, spyFailProperty,
				"[step #0: BoomStep()] panic: active-bridge-step-boom",
				"draw n = 5",
			)
			if strings.Count(outPanic, "active-bridge-step-boom") != 1 {
				t.Fatalf("%s via active TestingTB() emitted duplicate standalone Errorf before panic:\n%s",
					panicEntry, outPanic)
			}
		}

		// Draw-lock refusal inside Plan.CheckInit, Plan.Run, Step.Exec, and Driver.Replay when
		// invoked with at.TestingTB() fails the enclosing Check trial as a non-shrinkable contract error.
		opIllegalDraw := Op("IllegalDrawStep", func(m *int) { *m++ }, func(et *T, kind *int) {
			switch *kind {
			case 0:
				_ = Bool().Draw(et, "forbidden_draw")
			case 1:
				et.Discard("forbidden_discard")
			default:
				et.RequireReached("forbidden_req")
			}
		})
		drvIllegal := WithInvariant(
			NewDriver([]Operation[int, *int]{opIllegalDraw}, WithSteps(1, 1)),
			func(m *int) int { return *m },
			func(et *T, kind *int, snap int) {
				if snap == 0 && *kind == 3 {
					_ = Bool().Draw(et, "forbidden_init_draw")
				}
			},
		)
		for _, guardCase := range []struct {
			name string
			kind int
			mode string
			want string
		}{
			{"PlanCheckInit_Draw", 3, "CheckInit", "Draw is forbidden inside Driver executor or invariant callback"},
			{"PlanRun_Draw", 0, "Run", "Draw is forbidden inside Driver executor or invariant callback"},
			{"StepExec_Discard", 1, "Exec", "Discard is forbidden inside Driver executor or invariant callback"},
			{"DriverReplay_RequireReached", 2, "Replay", "RequireReached must be called in the trial prologue"},
		} {
			spGuard := newSpyTB(t, "TestActiveTestingTBDrawLock_"+guardCase.name)
			stGuard := Check(spGuard, func(at *T) {
				_ = Range(0, 50).Draw(at, "x")
				plan := drvIllegal.GenPlan(func() int { return 0 }).Draw(at, "gp")
				k := guardCase.kind
				tb := at.TestingTB()
				switch guardCase.mode {
				case "CheckInit":
					plan.CheckInit(tb, &k)
				case "Run":
					plan.Run(tb, &k)
				case "Exec":
					plan.Steps()[0].Exec(tb, &k)
				case "Replay":
					m := 0
					drvIllegal.Replay(tb, &m, &k, opIllegalDraw.Call())
				}
			}, WithChecks(5), WithSeed(11), WithEnv(nil))
			spGuard.requireFail(t, spyFailContract, guardCase.want)
			if stGuard.ShrinkTrials != 0 {
				t.Fatalf("%s via active TestingTB() ran %d shrink trials, want 0", guardCase.name, stGuard.ShrinkTrials)
			}
		}
	}
}

func TestWithSwarmDynamicTrialLocalVsHoistedCallSiteIdentityModel(t *testing.T) {
	// 1. Dynamic inline Sample, OneOf, and Weighted constructed inside Custom on the active trial
	//    goroutine share one per-trial Swarm mask per (trialCtorStack, arity), frequently locking
	//    a 20-element draw sequence onto 1 or 2 of the 4 arms (which has probability < 6e-6 per
	//    trial under uniform independent re-rolling).
	countDistinct := func(xs []string) int {
		seen := make(map[string]struct{}, len(xs))
		for _, x := range xs {
			seen[x] = struct{}{}
		}
		return len(seen)
	}

	inlineSampleTrialsSubset := 0
	inlineOneOfTrialsSubset := 0
	inlineWeightedTrialsSubset := 0
	spyInlineSwarm := newSpyTB(t, "TestWithSwarmInlineDynamicChoiceLocksSubset")
	Check(spyInlineSwarm, func(at *T) {
		xsSample := Slice(Custom(func(inner *T) string {
			return Sample("A", "B", "C", "D").Draw(inner, "sym")
		}), 20, 20).Draw(at, "xs_sample")
		if countDistinct(xsSample) <= 2 {
			inlineSampleTrialsSubset++
		}

		xsOneOf := Slice(Custom(func(inner *T) string {
			return OneOf(Just("A"), Just("B"), Just("C"), Just("D")).Draw(inner, "one")
		}), 20, 20).Draw(at, "xs_oneof")
		if countDistinct(xsOneOf) <= 2 {
			inlineOneOfTrialsSubset++
		}

		xsWeighted := Slice(Custom(func(inner *T) string {
			return Weighted(Alt(1, Just("A")), Alt(1, Just("B")), Alt(1, Just("C")), Alt(1, Just("D"))).Draw(inner, "wt")
		}), 20, 20).Draw(at, "xs_weighted")
		if countDistinct(xsWeighted) <= 2 {
			inlineWeightedTrialsSubset++
		}
	}, WithChecks(40), WithSeed(11), WithSwarm(), WithEnv(nil))
	spyInlineSwarm.requirePass(t)
	if inlineSampleTrialsSubset < 10 || inlineOneOfTrialsSubset < 10 || inlineWeightedTrialsSubset < 10 {
		t.Fatalf("inline dynamic choice generators failed to lock per-trial Swarm subset: sample=%d oneOf=%d weighted=%d (out of 40)",
			inlineSampleTrialsSubset, inlineOneOfTrialsSubset, inlineWeightedTrialsSubset)
	}

	// Deep (>= 24 stack frames) inline dynamic Sample inside Check(..., WithSwarm()) overflows
	// the 24-PC fast buffer onto collectOverflowCallerPCs and still locks one per-trial subset.
	var drawDeepInlineSample func(depth int, inner *T) string
	drawDeepInlineSample = func(depth int, inner *T) string {
		if depth <= 0 {
			return Sample("A", "B", "C", "D").Draw(inner, "deep_sym")
		}
		res := drawDeepInlineSample(depth-1, inner)
		runtime.KeepAlive(depth)
		return res
	}
	deepInlineSubsetTrials := 0
	spyDeepInline := newSpyTB(t, "TestWithSwarmDeepOverflowDynamicSampleLocksSubset")
	Check(spyDeepInline, func(at *T) {
		xsDeep := Slice(Custom(func(inner *T) string {
			return drawDeepInlineSample(30, inner)
		}), 20, 20).Draw(at, "xs_deep")
		if countDistinct(xsDeep) <= 2 {
			deepInlineSubsetTrials++
		}
	}, WithChecks(40), WithSeed(13), WithSwarm(), WithEnv(nil))
	spyDeepInline.requirePass(t)
	if deepInlineSubsetTrials < 10 {
		t.Fatalf("deep (>=24 frame) inline Sample locked <=2 symbols on only %d/40 trials", deepInlineSubsetTrials)
	}

	// AssertShrinks(..., WithSwarm()) also anchors trial-local constructor stacks on its trial goroutine.
	type swarmShrinkSample struct {
		extra int
		syms  []int
	}
	allThrees := func(xs []int) bool {
		if len(xs) != 12 {
			return false
		}
		for _, v := range xs {
			if v != 3 {
				return false
			}
		}
		return true
	}
	spyASSwarm := newSpyTB(t, "TestAssertShrinksWithSwarmDynamicCallSite")
	AssertShrinks(spyASSwarm,
		Custom(func(at *T) swarmShrinkSample {
			extra := Range(0, 100).Draw(at, "extra")
			syms := Slice(Custom(func(inner *T) int {
				return Sample(0, 1, 2, 3).Draw(inner, "d")
			}), 12, 12).Draw(at, "syms")
			return swarmShrinkSample{extra: extra, syms: syms}
		}),
		func(v swarmShrinkSample) bool {
			return v.extra >= 7 && allThrees(v.syms)
		},
		func(v swarmShrinkSample) bool {
			return v.extra == 7 && allThrees(v.syms)
		},
		WithChecks(200), WithSeed(5), WithSwarm(), WithEnv(nil),
	)
	spyASSwarm.requirePass(t)

	// Dynamic trial-local Deferred and Recursive generators constructed inside unanchored
	// AssertShrinks(..., WithSwarm()) capture non-zero trial-local constructor stack hashes,
	// lock stable per-trial Swarm subsets across repeated inline constructions, and assign
	// independent masks across distinct inline construction sites.
	{
		defSubsetTrials := 0
		recSubsetTrials := 0
		disjointDefSingletons := 0
		disjointRecSingletons := 0
		var sawDefHashA, sawDefHashB, sawRecHashA, sawRecHashB uint64

		// (a) Dynamic Deferred inside AssertShrinks(..., WithSwarm()) locks a per-trial subset and shrinks cleanly.
		spyASDef := newSpyTB(t, "TestAssertShrinksWithSwarmDynamicDeferred")
		AssertShrinks(spyASDef,
			Custom(func(at *T) swarmShrinkSample {
				extra := Range(0, 100).Draw(at, "extra")
				syms := Slice(Custom(func(inner *T) int {
					return Deferred(func() *Gen[int] {
						return Sample(0, 1, 2, 3)
					}).Draw(inner, "dd")
				}), 12, 12).Draw(at, "syms")
				return swarmShrinkSample{extra: extra, syms: syms}
			}),
			func(v swarmShrinkSample) bool {
				return v.extra >= 9 && allThrees(v.syms)
			},
			func(v swarmShrinkSample) bool {
				return v.extra == 9 && allThrees(v.syms)
			},
			WithChecks(200), WithSeed(5), WithSwarm(), WithEnv(nil),
		)
		spyASDef.requirePass(t)

		// (b) Dynamic Recursive inside AssertShrinks(..., WithSwarm()) locks a per-trial step subset
		//     and shrinks excess recursive step arms down to base leaves (exact 4 threes and 4 zeros).
		countThreesNoOneTwo := func(xs []int) (threes int, pure bool) {
			for _, x := range xs {
				switch x {
				case 0:
				case 3:
					threes++
				default:
					return 0, false
				}
			}
			return threes, true
		}
		spyASRec := newSpyTB(t, "TestAssertShrinksWithSwarmDynamicRecursive")
		AssertShrinks(spyASRec,
			Custom(func(at *T) swarmShrinkSample {
				extra := Range(0, 100).Draw(at, "extra")
				syms := Slice(Custom(func(inner *T) int {
					return Recursive(Just(0), func(*Gen[int]) *Gen[int] {
						return Sample(1, 2, 3)
					}).Draw(inner, "rd")
				}), 8, 8).Draw(at, "rec_syms")
				return swarmShrinkSample{extra: extra, syms: syms}
			}),
			func(v swarmShrinkSample) bool {
				c3, pure := countThreesNoOneTwo(v.syms)
				return v.extra >= 9 && pure && c3 >= 3
			},
			func(v swarmShrinkSample) bool {
				c3, pure := countThreesNoOneTwo(v.syms)
				return v.extra == 9 && pure && c3 == 3
			},
			WithChecks(200), WithSeed(17), WithSwarm(), WithEnv(nil),
		)
		spyASRec.requirePass(t)

		// (c) Multi-site trial-local hash distinctness and subset masking across two inline Deferred
		//     sites and two inline Recursive sites inside unanchored AssertShrinks(..., WithSwarm()).
		for _, seed := range []uint64{19, 23, 29, 31} {
			spSites := newSpyTB(t, "TestAssertShrinksWithSwarmMultiSiteHashes")
			AssertShrinks(spSites,
				Custom(func(at *T) int {
					gate := Range(0, 19, ShrinkTo(19), Uniform()).Draw(at, "gate")
					extra := Range(0, 50).Draw(at, "extra")
					defSymsA := make([]string, 16)
					defSymsB := make([]string, 16)
					recSymsA := make([]string, 16)
					recSymsB := make([]string, 16)
					for i := range 16 {
						defSymsA[i] = Deferred(func() *Gen[string] {
							sawDefHashA = captureTrialLocalCtorHash()
							return Sample("A", "B", "C", "D")
						}).Draw(at, "da")
						defSymsB[i] = Deferred(func() *Gen[string] {
							sawDefHashB = captureTrialLocalCtorHash()
							return Sample("A", "B", "C", "D")
						}).Draw(at, "db")
						recSymsA[i] = Recursive(Just("Z"), func(*Gen[string]) *Gen[string] {
							sawRecHashA = captureTrialLocalCtorHash()
							return Sample("A", "B", "C", "D")
						}, WithMaxDepth(2)).Draw(at, "ra")
						recSymsB[i] = Recursive(Just("Z"), func(*Gen[string]) *Gen[string] {
							sawRecHashB = captureTrialLocalCtorHash()
							return Sample("A", "B", "C", "D")
						}, WithMaxDepth(2)).Draw(at, "rb")
					}
					if at.mode == modeAuto {
						if countDistinct(defSymsA) <= 2 {
							defSubsetTrials++
						}
						var nonZA, nonZB []string
						for _, s := range recSymsA {
							if s != "Z" {
								nonZA = append(nonZA, s)
							}
						}
						for _, s := range recSymsB {
							if s != "Z" {
								nonZB = append(nonZB, s)
							}
						}
						if len(nonZA) >= 6 && countDistinct(nonZA) <= 2 {
							recSubsetTrials++
						}
						if countDistinct(defSymsA) == 1 && countDistinct(defSymsB) == 1 && defSymsA[0] != defSymsB[0] {
							disjointDefSingletons++
						}
						if len(nonZA) >= 4 && len(nonZB) >= 4 && countDistinct(nonZA) == 1 && countDistinct(nonZB) == 1 && nonZA[0] != nonZB[0] {
							disjointRecSingletons++
						}
					}
					if gate == 19 {
						return 100 + extra
					}
					return 0
				}),
				func(v int) bool { return v >= 109 },
				func(v int) bool { return v == 109 },
				WithChecks(200), WithSeed(seed), WithSwarm(), WithEnv(nil),
			)
			spSites.requirePass(t)
		}
		if sawDefHashA == 0 || sawDefHashB == 0 || sawDefHashA == sawDefHashB {
			t.Fatalf("AssertShrinks dynamic Deferred trialCtorHash = (0x%x, 0x%x), want distinct non-zero",
				sawDefHashA, sawDefHashB)
		}
		if sawRecHashA == 0 || sawRecHashB == 0 || sawRecHashA == sawRecHashB {
			t.Fatalf("AssertShrinks dynamic Recursive trialCtorHash = (0x%x, 0x%x), want distinct non-zero",
				sawRecHashA, sawRecHashB)
		}
		if defSubsetTrials == 0 || recSubsetTrials == 0 || disjointDefSingletons == 0 || disjointRecSingletons == 0 {
			t.Fatalf("AssertShrinks dynamic Deferred/Recursive Swarm masking failed: defSub=%d recSub=%d disjDef=%d disjRec=%d",
				defSubsetTrials, recSubsetTrials, disjointDefSingletons, disjointRecSingletons)
		}
	}

	// 2. Dynamic inline Sample inside Driver OpIn genFn under WithSwarm() locks a per-trial
	//    subset across all 20 steps.
	drvInlineSubsetTrials := 0
	putInlineOp := OpIn("PutSym",
		func(*[]string) *Gen[string] {
			return Sample("A", "B", "C", "D")
		},
		func(m *[]string, sym string) { *m = append(*m, sym) },
		func(_ *T, s *[]string, sym string) { *s = append(*s, sym) },
	)
	drvInlineSwarm := NewDriver([]Operation[[]string, *[]string]{putInlineOp}, WithSteps(20, 20), WithSwarm())
	spyDrvSwarm := newSpyTB(t, "TestDriverWithSwarmOpInGenFnDynamicSubset")
	Check(spyDrvSwarm, func(at *T) {
		var m, s []string
		drvInlineSwarm.Run(at, &m, &s)
		if countDistinct(s) <= 2 {
			drvInlineSubsetTrials++
		}
	}, WithChecks(40), WithSeed(29), WithSwarm(), WithEnv(nil))
	spyDrvSwarm.requirePass(t)
	if drvInlineSubsetTrials < 10 {
		t.Fatalf("Driver WithSwarm OpIn genFn locked <=2 symbols on only %d/40 trials", drvInlineSubsetTrials)
	}

	// Variable-arity dynamic inline Sample inside Driver OpIn genFn under WithSwarm()
	// (len(pool) == 2 on step 0, then len(pool) == 4 across steps 1..20) caches distinct
	// masks per (trialCtorStack, arity) so the 4-arm draws receive a 4-arm Swarm mask.
	type varArityState struct {
		pool   []string
		picks4 []string
	}
	varAritySubsetTrials := 0
	varArityOp := OpIn("SamplePool",
		func(m *varArityState) *Gen[string] {
			return Sample(m.pool...)
		},
		func(m *varArityState, sym string) {
			if len(m.pool) == 2 {
				m.pool = []string{"A", "B", "C", "D"}
				return
			}
			m.picks4 = append(m.picks4, sym)
		},
		func(_ *T, s *varArityState, sym string) {
			if len(s.pool) == 2 {
				s.pool = []string{"A", "B", "C", "D"}
				return
			}
			s.picks4 = append(s.picks4, sym)
		},
	)
	drvVarAritySwarm := NewDriver([]Operation[varArityState, *varArityState]{varArityOp}, WithSteps(21, 21), WithSwarm())
	spyDrvVarArity := newSpyTB(t, "TestDriverWithSwarmOpInVariableArityDynamicSubset")
	Check(spyDrvVarArity, func(at *T) {
		m := varArityState{pool: []string{"A", "B"}}
		s := varArityState{pool: []string{"A", "B"}}
		drvVarAritySwarm.Run(at, &m, &s)
		if len(s.picks4) == 20 && countDistinct(s.picks4) <= 2 {
			varAritySubsetTrials++
		}
	}, WithChecks(40), WithSeed(37), WithSwarm(), WithEnv(nil))
	spyDrvVarArity.requirePass(t)
	if varAritySubsetTrials < 10 {
		t.Fatalf("variable-arity Driver OpIn genFn locked <=2 of 4 symbols on only %d/40 trials", varAritySubsetTrials)
	}

	// 3. Two inline Sample sites on consecutive lines inside the same callback receive independent
	//    per-trial Swarm masks (frequently locking onto distinct singletons in the same trial).
	disjointInlineSingletons := 0
	spyTwoInline := newSpyTB(t, "TestTwoConsecutiveInlineSampleSitesIndependentMasks")
	Check(spyTwoInline, func(at *T) {
		var xs1, xs2 []string
		for range 12 {
			xs1 = append(xs1, Sample("A", "B", "C", "D").Draw(at, "s1"))
			xs2 = append(xs2, Sample("A", "B", "C", "D").Draw(at, "s2"))
		}
		if countDistinct(xs1) == 1 && countDistinct(xs2) == 1 && xs1[0] != xs2[0] {
			disjointInlineSingletons++
		}
	}, WithChecks(80), WithSeed(41), WithSwarm(), WithEnv(nil))
	spyTwoInline.requirePass(t)
	if disjointInlineSingletons == 0 {
		t.Fatalf("two consecutive inline Sample sites never drew disjoint singletons across 80 Swarm trials")
	}

	// 4. Two hoisted Sample generators (and two hoisted Deferred Sample generators) constructed
	//    inside a setup loop share identical lexical construction PCs outside the trial goroutine
	//    (trialCtorHash == 0) and MUST keep independent pointer-keyed per-trial Swarm masks.
	var hoistedLoop [2]*Gen[string]
	var hoistedDefLoop [2]*Gen[string]
	for i := range 2 {
		hoistedLoop[i] = Sample("A", "B", "C", "D")
		hoistedDefLoop[i] = Deferred(func() *Gen[string] {
			return Sample("A", "B", "C", "D")
		})
	}
	disjointHoistedSingletons := 0
	disjointHoistedDefSingletons := 0
	spyHoistedLoop := newSpyTB(t, "TestHoistedLoopSampleAndDeferredIndependentSwarmMasks")
	Check(spyHoistedLoop, func(at *T) {
		a := Slice(hoistedLoop[0], 12, 12).Draw(at, "h0")
		b := Slice(hoistedLoop[1], 12, 12).Draw(at, "h1")
		if countDistinct(a) == 1 && countDistinct(b) == 1 && a[0] != b[0] {
			disjointHoistedSingletons++
		}
		da := Slice(hoistedDefLoop[0], 12, 12).Draw(at, "hd0")
		db := Slice(hoistedDefLoop[1], 12, 12).Draw(at, "hd1")
		if countDistinct(da) == 1 && countDistinct(db) == 1 && da[0] != db[0] {
			disjointHoistedDefSingletons++
		}
	}, WithChecks(80), WithSeed(53), WithSwarm(), WithEnv(nil))
	spyHoistedLoop.requirePass(t)
	if disjointHoistedSingletons == 0 || disjointHoistedDefSingletons == 0 {
		t.Fatalf("hoisted setup-loop generators shared Swarm masks: direct=%d deferred=%d",
			disjointHoistedSingletons, disjointHoistedDefSingletons)
	}
}

func TestVerboseSummaryDriverStatsLoggingModel(t *testing.T) {
	// 1. When a Driver executes during Check under ASSAY_VERBOSE=1, logVerboseSummary emits
	//    sorted per-op executed and ineligible counts alongside early_stops.
	openOp := Op("Open", func(m *int) { *m = 1 }, func(*T, *int) {}).
		Pre(func(m *int) bool { return *m == 0 })
	closeOp := Op("Close", func(m *int) { *m = 2 }, func(*T, *int) {}).
		Pre(func(m *int) bool { return *m == 1 })
	drv := NewDriver([]Operation[int, *int]{openOp, closeOp}, WithSteps(1, 3))

	spyVerbDrv := newSpyTB(t, "TestVerboseSummaryLogsDriverStats")
	stVerbDrv := Check(spyVerbDrv, func(at *T) {
		m, s := 0, 0
		drv.Run(at, &m, &s)
	}, WithChecks(10), WithSeed(17), mapEnv(map[string]string{"ASSAY_VERBOSE": "1"}))
	spyVerbDrv.requirePass(t)
	logs := spyVerbDrv.joinedLogs()
	wantHeader := fmt.Sprintf("assay: driver (early_stops=%d):", stVerbDrv.Driver.EarlyStops)
	wantClose := fmt.Sprintf("  Close: executed=%d ineligible=%d",
		stVerbDrv.Driver.Executed["Close"], stVerbDrv.Driver.Ineligible["Close"])
	wantOpen := fmt.Sprintf("  Open: executed=%d ineligible=%d",
		stVerbDrv.Driver.Executed["Open"], stVerbDrv.Driver.Ineligible["Open"])
	if stVerbDrv.Driver.EarlyStops == 0 ||
		!strings.Contains(logs, wantHeader) ||
		!strings.Contains(logs, wantClose+"\n"+wantOpen) {
		t.Fatalf("ASSAY_VERBOSE=1 Driver summary mismatch: stats=%+v\nlogs:\n%s", stVerbDrv.Driver, logs)
	}

	// 2. Negative control confirming non-Driver Check omits "assay: driver".
	spyNoDrv := newSpyTB(t, "TestVerboseSummaryNoDriverOmitsBlock")
	Check(spyNoDrv, func(at *T) {
		_ = Bool().Draw(at, "b")
	}, WithChecks(3), mapEnv(map[string]string{"ASSAY_VERBOSE": "1"}))
	spyNoDrv.requirePass(t)
	if strings.Contains(spyNoDrv.joinedLogs(), "assay: driver") {
		t.Fatalf("non-Driver Check logged unexpected driver summary: %q", spyNoDrv.joinedLogs())
	}
}

func TestRecursiveWithSwarmSuspendedAndEnclosingBranchCeilingModel(t *testing.T) {
	// 1. Top-level Recursive(base, step, WithMaxDepth(4)) suspends its own frame's branch ceiling
	//    while evaluating base and step so WithSwarm() can mask out arm 0 (lit0 and op0) on both
	//    OneOf and Weighted across multi-node trees while every trial terminates within 4 recursive
	//    expansions (tree depth 5).
	type recSwarmTree struct {
		kind     string
		children []recSwarmTree
	}
	var measureTree func(n recSwarmTree) (depth, leaves, internals, lit0s, op0s int)
	measureTree = func(n recSwarmTree) (depth, leaves, internals, lit0s, op0s int) {
		if len(n.children) == 0 {
			if n.kind == "lit0" {
				lit0s = 1
			}
			return 1, 1, 0, lit0s, 0
		}
		if n.kind == "op0" {
			op0s = 1
		}
		maxChildDepth := 0
		for _, ch := range n.children {
			cd, cl, ci, c0, co0 := measureTree(ch)
			maxChildDepth = max(maxChildDepth, cd)
			leaves += cl
			internals += ci
			lit0s += c0
			op0s += co0
		}
		return 1 + maxChildDepth, leaves, 1 + internals, lit0s, op0s
	}
	makeTriOp := func(kind string, self *Gen[recSwarmTree]) *Gen[recSwarmTree] {
		return Custom(func(at *T) recSwarmTree {
			c0 := self.draw(at)
			c1 := self.draw(at)
			c2 := self.draw(at)
			return recSwarmTree{kind: kind, children: []recSwarmTree{c0, c1, c2}}
		})
	}

	lit0 := Just(recSwarmTree{kind: "lit0"})
	lit1 := Just(recSwarmTree{kind: "lit1"})
	lit2 := Just(recSwarmTree{kind: "lit2"})

	oneOfRecGen := Recursive(
		OneOf(lit0, lit1, lit2),
		func(self *Gen[recSwarmTree]) *Gen[recSwarmTree] {
			return OneOf(makeTriOp("op0", self), makeTriOp("op1", self), makeTriOp("op2", self))
		},
		WithMaxDepth(4),
	)
	weightedRecGen := Recursive(
		Weighted(Alt(8, lit0), Alt(1, lit1), Alt(1, lit2)),
		func(self *Gen[recSwarmTree]) *Gen[recSwarmTree] {
			return Weighted(Alt(8, makeTriOp("op0", self)), Alt(1, makeTriOp("op1", self)), Alt(1, makeTriOp("op2", self)))
		},
		WithMaxDepth(4),
	)

	measureForest := func(at *T, label string, trees []recSwarmTree) (maxD, totLeaves, totInt, totLit0, totOp0 int, sawZeroArm0MultiTree bool) {
		for _, tr := range trees {
			d, lv, in, l0, o0 := measureTree(tr)
			if d < 1 || d > 5 {
				at.Fatalf("%s Recursive tree depth=%d outside [1, 5]", label, d)
			}
			maxD = max(maxD, d)
			totLeaves += lv
			totInt += in
			totLit0 += l0
			totOp0 += o0
			if in >= 2 && lv >= 5 && l0 == 0 && o0 == 0 {
				sawZeroArm0MultiTree = true
			}
		}
		return maxD, totLeaves, totInt, totLit0, totOp0, sawZeroArm0MultiTree
	}

	maxOneDepth, maxWtDepth := 0, 0
	zeroArm0MultiTreeOneOf, zeroArm0MultiTreeWeighted := 0, 0
	zeroArm0ForestOneOf, zeroArm0ForestWeighted := 0, 0
	spyTopRec := newSpyTB(t, "TestTopLevelRecursiveWithSwarmMasksArm0AndBoundsDepth")
	Check(spyTopRec, func(at *T) {
		oneTrees := Slice(oneOfRecGen, 4, 4).Draw(at, "oneof_trees")
		dOne, lvOne, inOne, l0One, o0One, treeZeroOne := measureForest(at, "OneOf", oneTrees)
		maxOneDepth = max(maxOneDepth, dOne)
		if treeZeroOne {
			zeroArm0MultiTreeOneOf++
		}
		if inOne >= 5 && lvOne >= 12 && l0One == 0 && o0One == 0 {
			zeroArm0ForestOneOf++
		}

		wtTrees := Slice(weightedRecGen, 4, 4).Draw(at, "weighted_trees")
		dWt, lvWt, inWt, l0Wt, o0Wt, treeZeroWt := measureForest(at, "Weighted", wtTrees)
		maxWtDepth = max(maxWtDepth, dWt)
		if treeZeroWt {
			zeroArm0MultiTreeWeighted++
		}
		if inWt >= 5 && lvWt >= 12 && l0Wt == 0 && o0Wt == 0 {
			zeroArm0ForestWeighted++
		}
	}, WithChecks(160), WithSeed(31), WithSwarm(), WithEnv(nil))
	spyTopRec.requirePass(t)
	if maxOneDepth != 5 || maxWtDepth != 5 ||
		zeroArm0MultiTreeOneOf < 5 || zeroArm0MultiTreeWeighted < 5 ||
		zeroArm0ForestOneOf < 5 || zeroArm0ForestWeighted < 5 {
		t.Fatalf("top-level Recursive WithSwarm failed: maxOne=%d maxWt=%d treeZero=(%d,%d) forestZero=(%d,%d)",
			maxOneDepth, maxWtDepth, zeroArm0MultiTreeOneOf, zeroArm0MultiTreeWeighted, zeroArm0ForestOneOf, zeroArm0ForestWeighted)
	}

	// 2. Recursive nested inside an enclosing Deferred(..., WithMaxDepth(3)) (effMaxDepth = 4 frames)
	//    preserves arm-0 Swarm enablement below effMaxDepth (even on trials where the same hoisted
	//    OneOf or Weighted had arm 0 masked out at top level) and lifts the Swarm mask completely at
	//    effMaxDepth.
	sharedOneOf := OneOf(Just("A0"), Just("A1"), Just("A2"))
	sharedWeighted := Weighted(Alt(2, Just("W0")), Alt(1, Just("W1")), Alt(1, Just("W2")))

	type nestedCeilObs struct {
		recSteps       int
		onePicks       []string
		wtPicks        []string
		choicesEmitted int
	}
	countChoiceEvents := func(evs []ir.Event) int {
		n := 0
		for _, ev := range evs {
			if ev.Kind == ir.EvChoice {
				n++
			}
		}
		return n
	}
	allEqual := func(xs []string, target string) bool {
		for _, x := range xs {
			if x != target {
				return false
			}
		}
		return len(xs) > 0
	}

	enclosingDef := Deferred(func() *Gen[nestedCeilObs] {
		innerRec := Recursive(
			Custom(func(at *T) nestedCeilObs {
				before := countChoiceEvents(at.tape.Events)
				op := make([]string, 12)
				wp := make([]string, 12)
				for i := range 12 {
					op[i] = sharedOneOf.draw(at)
					wp[i] = sharedWeighted.draw(at)
				}
				after := countChoiceEvents(at.tape.Events)
				return nestedCeilObs{
					recSteps:       0,
					onePicks:       op,
					wtPicks:        wp,
					choicesEmitted: after - before,
				}
			}),
			func(self *Gen[nestedCeilObs]) *Gen[nestedCeilObs] {
				return Map(self, func(sub nestedCeilObs) nestedCeilObs {
					sub.recSteps++
					return sub
				})
			},
			WithMaxDepth(6),
		)
		return OneOf(Just(nestedCeilObs{recSteps: -1}), innerRec)
	}, WithMaxDepth(3))

	sawOneArm0RestoredBelowCeil := 0
	sawWtArm0RestoredBelowCeil := 0
	sawLiftedAtCeilWhileMasked := 0
	spyNestedRec := newSpyTB(t, "TestEnclosingDeferredPreservesArm0SwarmAndLiftsAtEffMaxDepth")
	Check(spyNestedRec, func(at *T) {
		topOne := Slice(sharedOneOf, 16, 16).Draw(at, "top_one")
		topWt := Slice(sharedWeighted, 16, 16).Draw(at, "top_wt")
		obs := enclosingDef.Draw(at, "nested")
		if obs.recSteps > 2 {
			at.Fatalf("inner Recursive exceeded enclosing Deferred WithMaxDepth(3): recSteps=%d", obs.recSteps)
		}
		switch obs.recSteps {
		case 0, 1:
			if obs.choicesEmitted != 24 {
				at.Fatalf("below effMaxDepth emitted %d Choice events, want 24", obs.choicesEmitted)
			}
			if !slices.Contains(topOne, "A0") && slices.Contains(obs.onePicks, "A0") && (slices.Contains(obs.onePicks, "A1") || slices.Contains(obs.onePicks, "A2")) {
				sawOneArm0RestoredBelowCeil++
			}
			if !slices.Contains(topWt, "W0") && slices.Contains(obs.wtPicks, "W0") && (slices.Contains(obs.wtPicks, "W1") || slices.Contains(obs.wtPicks, "W2")) {
				sawWtArm0RestoredBelowCeil++
			}
		case 2:
			if !allEqual(obs.onePicks, "A0") || !allEqual(obs.wtPicks, "W0") || obs.choicesEmitted != 0 {
				at.Fatalf("at enclosing Deferred effMaxDepth=4 failed to lift Swarm mask: one=%v wt=%v choices=%d",
					obs.onePicks, obs.wtPicks, obs.choicesEmitted)
			}
			if !slices.Contains(topOne, "A0") || !slices.Contains(topWt, "W0") {
				sawLiftedAtCeilWhileMasked++
			}
		}
	}, WithChecks(200), WithSeed(37), WithSwarm(), WithEnv(nil))
	spyNestedRec.requirePass(t)
	if sawOneArm0RestoredBelowCeil == 0 || sawWtArm0RestoredBelowCeil == 0 || sawLiftedAtCeilWhileMasked == 0 {
		t.Fatalf("enclosing Deferred -> Recursive Swarm ceiling check under-observed: oneRestored=%d wtRestored=%d liftedWhileMasked=%d",
			sawOneArm0RestoredBelowCeil, sawWtArm0RestoredBelowCeil, sawLiftedAtCeilWhileMasked)
	}

	// 3. Rebased enclosing Deferred branchOrigin (entered at outer Recursive d=3 -> Deferred d=4 with
	//    branchOrigin=3, branchCeil=8, effMaxDepth=5) is restored verbatim by an inner tighter
	//    Recursive(..., WithMaxDepth(1)) at d=6 so effective branch depth is (3, 5) (threshold 6/8).
	buildRebasedTarget := func(out *string) func(*T) {
		return func(at *T) {
			defStep := 0
			var def4 *Gen[string]
			def4 = Deferred(func() *Gen[string] {
				innerRec1 := Recursive(
					OneOf(Just("L0"), Just("L1")),
					func(self *Gen[string]) *Gen[string] { return self },
					WithMaxDepth(1),
				)
				return Custom(func(dt *T) string {
					defStep++
					if defStep == 1 {
						return OneOf(Just("done"), def4).draw(dt)
					}
					return OneOf(Just("done"), innerRec1).draw(dt)
				})
			}, WithMaxDepth(4))

			outerSteps := 0
			outer16 := Recursive(Just("base"), func(self *Gen[string]) *Gen[string] {
				return Custom(func(ot *T) string {
					outerSteps++
					if outerSteps < 3 {
						return self.draw(ot)
					}
					return def4.draw(ot)
				})
			}, WithMaxDepth(16))
			*out = outer16.Draw(at, "rebased_branch_origin")
		}
	}
	var gotBelow, gotAt string
	spyRebaseLow := newSpyTB(t, "TestSuspendRecRestoresRebasedParentBranchOriginLow")
	runMakeFuzzTarget(spyRebaseLow, buildRebasedTarget(&gotBelow), []byte{5, 0, 5, 1, 1, 1, 1})
	spyRebaseLow.requirePass(t)
	spyRebaseHigh := newSpyTB(t, "TestSuspendRecRestoresRebasedParentBranchOriginHigh")
	runMakeFuzzTarget(spyRebaseHigh, buildRebasedTarget(&gotAt), []byte{6, 0, 5, 1, 1, 1, 1})
	spyRebaseHigh.requirePass(t)
	if gotBelow != "L0" || gotAt != "L1" {
		t.Fatalf("rebased parent branchOrigin restoration mismatch: raw=5->%q (want L0), raw=6->%q (want L1)",
			gotBelow, gotAt)
	}
}

func TestWithInvariantIndependentSwarmInstanceIdentityModel(t *testing.T) {
	mkOp := func(name string) Operation[[]string, *[]string] {
		return Op(name,
			func(m *[]string) { *m = append(*m, name) },
			func(_ *T, s *[]string) { *s = append(*s, name) },
		)
	}
	ops := []Operation[[]string, *[]string]{mkOp("A"), mkOp("B"), mkOp("C")}
	drv := NewDriver(ops, WithSteps(15, 15), WithSwarm())
	invChecks := 0
	invDrv := WithInvariant(drv,
		func(m *[]string) int { return len(*m) },
		func(et *T, s *[]string, wantLen int) {
			invChecks++
			if len(*s) != wantLen {
				et.Fatalf("invariant len(*s)=%d, want %d", len(*s), wantLen)
			}
		},
	)

	singleUniformOp := func(steps []string) (string, bool) {
		if len(steps) != 15 {
			return "", false
		}
		first := steps[0]
		for _, op := range steps[1:] {
			if op != first {
				return "", false
			}
		}
		return first, true
	}

	disjointSingletonTrials := 0
	baseADisjointInvTrials := 0
	const trials = 120
	spy := newSpyTB(t, "TestWithInvariantIndependentSwarmMasks")
	Check(spy, func(at *T) {
		var mBase, sBase []string
		drv.Run(at, &mBase, &sBase)

		var mInv, sInv []string
		invDrv.Run(at, &mInv, &sInv)

		opBase, okBase := singleUniformOp(sBase)
		opInv, okInv := singleUniformOp(sInv)
		if okBase && okInv && opBase != opInv {
			disjointSingletonTrials++
			if opBase == "A" && (opInv == "B" || opInv == "C") {
				baseADisjointInvTrials++
			}
		}
	}, WithChecks(trials), WithSeed(43), WithEnv(nil))
	spy.requirePass(t)
	if invChecks != trials*16 {
		t.Fatalf("WithInvariant ran %d invariant checks across %d 15-step trials, want %d",
			invChecks, trials, trials*16)
	}
	if disjointSingletonTrials < 5 || baseADisjointInvTrials == 0 {
		t.Fatalf("drv and WithInvariant(drv) failed to draw independent Swarm masks: disjoint=%d baseA_invBC=%d",
			disjointSingletonTrials, baseADisjointInvTrials)
	}
}

func TestRecursiveRootUnbiasedBoundaryProbingAndWithWeightsModels(t *testing.T) {
	// 1. Recursive(base, step, WithMaxDepth(1..3)) runs root draw effRecDepth == 1 below
	//    RecursionBiasStart(effMaxDepth) == 2:
	//    (a) Trial 0 hits simultaneous diagonal boundary index 0 (base, base) and Trial 1 hits
	//        simultaneous diagonal boundary index 1 (step, step) deterministically even at WithMaxDepth(1).
	//    (b) Random-phase root draws at effRecDepth == 1 sample step vs base unbiased (~50/50),
	//        while expansion 1 (effRecDepth == 2) under WithMaxDepth(2) and WithMaxDepth(3) applies
	//        linear termination bias and effRecDepth == maxD + 1 deterministically forces base.
	for _, maxD := range []int{1, 2, 3} {
		recA := Recursive(
			Map(Range(0, 1_000_000, Uniform()), func(v int) int { return v }),
			func(self *Gen[int]) *Gen[int] {
				return Map(self, func(sub int) int { return 10_000_000 + sub })
			},
			WithMaxDepth(maxD),
		)
		recB := Recursive(
			Map(Range(0, 1_000_000, Uniform()), func(v int) int { return v }),
			func(self *Gen[int]) *Gen[int] {
				return Map(self, func(sub int) int { return 10_000_000 + sub })
			},
			WithMaxDepth(maxD),
		)

		var trialPairs [][2]bool
		rootStepsA := 0
		depth2StepsA := 0
		maxExpSeenA := 0
		spyRoot := newSpyTB(t, fmt.Sprintf("TestRecursiveUnbiasedRootMaxDepth%d", maxD))
		Check(spyRoot, func(at *T) {
			va := recA.Draw(at, "a")
			vb := recB.Draw(at, "b")
			isStepA := va >= 10_000_000
			isStepB := vb >= 10_000_000
			trialPairs = append(trialPairs, [2]bool{isStepA, isStepB})
			if isStepA {
				rootStepsA++
			}
			if va >= 20_000_000 {
				depth2StepsA++
			}
			expA := va / 10_000_000
			maxExpSeenA = max(maxExpSeenA, expA)
			if expA > maxD {
				at.Fatalf("WithMaxDepth(%d) exceeded %d expansions: va=%d", maxD, maxD, va)
			}
		}, WithChecks(400), WithSeed(73), WithEnv(nil))
		spyRoot.requirePass(t)

		if len(trialPairs) != 400 || trialPairs[0] != [2]bool{false, false} || trialPairs[1] != [2]bool{true, true} {
			t.Fatalf("WithMaxDepth(%d) root diagonal boundary trials = (%v, %v), want ([false false], [true true])",
				maxD, trialPairs[0], trialPairs[1])
		}
		if maxExpSeenA != maxD {
			t.Fatalf("WithMaxDepth(%d) max expansions seen = %d, want exact %d", maxD, maxExpSeenA, maxD)
		}
		if rootStepsA < 160 || rootStepsA > 240 {
			t.Fatalf("WithMaxDepth(%d) root step count = %d/400, want unbiased ~200 in [160, 240]",
				maxD, rootStepsA)
		}
		if maxD >= 2 && (depth2StepsA < 15 || depth2StepsA >= rootStepsA/2) {
			t.Fatalf("WithMaxDepth(%d) expansion-2 biased step count = %d (rootSteps=%d), want 0 < depth2 < rootSteps/2",
				maxD, depth2StepsA, rootStepsA)
		}
	}

	// 2. WithWeights(baseWeight, stepWeight) left-to-right last-wins precedence, orthogonal
	//    composition with WithMaxDepth(3), ~75% root container distribution under WithWeights(1, 3),
	//    ~25% root container distribution under WithWeights(3, 1), and subtree shrinking.
	type wtNode struct {
		leaf     int
		children []wtNode
	}
	var maxNodeLeaf func(n wtNode) int
	maxNodeLeaf = func(n wtNode) int {
		best := n.leaf
		for _, ch := range n.children {
			best = max(best, maxNodeLeaf(ch))
		}
		return best
	}
	var nodeDepth func(n wtNode) int
	nodeDepth = func(n wtNode) int {
		best := 1
		for _, ch := range n.children {
			best = max(best, 1+nodeDepth(ch))
		}
		return best
	}

	makeWeightedTree := func(opts ...RecursiveOption) *Gen[wtNode] {
		return Recursive(
			Map(Range(0, 1_000_000), func(v int) wtNode { return wtNode{leaf: v} }),
			func(self *Gen[wtNode]) *Gen[wtNode] {
				return Map(Slice(self, 1, 2), func(ch []wtNode) wtNode { return wtNode{children: ch} })
			},
			opts...,
		)
	}

	// Last-wins: WithWeights(9, 1) overridden by WithWeights(1, 3), composed with WithMaxDepth(8) overridden by WithMaxDepth(3).
	stepHeavyGen := makeWeightedTree(WithWeights(9, 1), WithMaxDepth(8), WithWeights(1, 3), WithMaxDepth(3))
	baseHeavyGen := makeWeightedTree(WithMaxDepth(3), WithWeights(1, 9), WithWeights(3, 1))

	stepHeavyContainers := 0
	baseHeavyContainers := 0
	maxStepHeavyDepth := 0
	spyWeights := newSpyTB(t, "TestRecursiveWithWeightsDistributionAndPrecedence")
	Check(spyWeights, func(at *T) {
		sh := stepHeavyGen.Draw(at, "step_heavy")
		bh := baseHeavyGen.Draw(at, "base_heavy")
		dsh := nodeDepth(sh)
		dbh := nodeDepth(bh)
		if dsh > 4 || dbh > 4 {
			at.Fatalf("Recursive WithMaxDepth(3) exceeded 4 node levels (3 container expansions): dsh=%d dbh=%d", dsh, dbh)
		}
		maxStepHeavyDepth = max(maxStepHeavyDepth, dsh)
		if len(sh.children) > 0 {
			stepHeavyContainers++
		}
		if len(bh.children) > 0 {
			baseHeavyContainers++
		}
	}, WithChecks(400), WithSeed(91), WithEnv(nil))
	spyWeights.requirePass(t)
	// Skip the bounded checks/4 == 100 boundary phase when checking expected 75% vs 25% ratio:
	// Across 400 checks (100 boundary ~50/50 -> ~50, plus 300 weighted ~75% -> ~225 => ~275 total vs ~125 total).
	if maxStepHeavyDepth != 4 || stepHeavyContainers < 235 || stepHeavyContainers > 315 {
		t.Fatalf("WithWeights(1, 3) + WithMaxDepth(3) containers=%d/400 maxDepth=%d, want ~275 in [235, 315] and maxDepth=4",
			stepHeavyContainers, maxStepHeavyDepth)
	}
	if baseHeavyContainers < 85 || baseHeavyContainers > 165 {
		t.Fatalf("WithWeights(3, 1) + WithMaxDepth(3) containers=%d/400, want ~125 in [85, 165]",
			baseHeavyContainers)
	}

	spyWeightShrink := newSpyTB(t, "TestRecursiveWithWeightsShrinksToMinimalLeaf")
	AssertShrinks(spyWeightShrink,
		stepHeavyGen,
		func(n wtNode) bool { return maxNodeLeaf(n) >= 14 },
		func(n wtNode) bool { return len(n.children) == 0 && n.leaf == 14 },
		WithChecks(80), WithSeed(19), WithEnv(nil),
	)
	spyWeightShrink.requirePass(t)
}

func TestWeightedAltPinnedAndDriverUnreachedSwarmProtectionModels(t *testing.T) {
	// 1. Direct Weighted with 1 positive-weight .Pinned() arm, 1 zero-weight .Pinned() arm,
	//    and 3 unpinned positive-weight arms under WithSwarm() (each arm carrying a distinct payload
	//    range so ChoiceTree never exhausts a single arm):
	//    - After the checks/4 == 50 synchronized diagonal boundary phase, the pinned positive-weight
	//      arm ("pin") remains enabled on 100% of all 150 random-phase Swarm trials (including pure
	//      "pin"-only trials where all 3 unpinned arms' 50/50 Swarm coins land 0).
	//    - Zero-weight .Pinned() arm ("zero-pin") is NEVER selected across any trial.
	//    - Unpinned arms ("u1", "u2", "u3") still flip independent 50/50 Swarm coins (producing
	//      both pure-"pin"-only trials and partial subset trials omitting >= 1 unpinned arm).
	tagArm := func(prefix string) *Gen[string] {
		return Map(Range(0, 1_000_000, Uniform()), func(int) string { return prefix })
	}
	pinnedFourGen := Weighted(
		Alt(0, tagArm("zero-pin")).Pinned(),
		Alt(6, tagArm("pin")).Pinned(),
		Alt(2, tagArm("u1")),
		Alt(2, tagArm("u2")),
		Alt(2, tagArm("u3")),
	)
	trialNum := 0
	pinOnlyTrials := 0
	partialUnpinnedSubsetTrials := 0
	everyPostBoundaryTrialSawPin := true
	seenUnpinned := make(map[string]int, 3)

	spyPinned := newSpyTB(t, "TestWeightedAltPinnedWithSwarm")
	Check(spyPinned, func(at *T) {
		idx := trialNum
		trialNum++
		picks := Slice(pinnedFourGen, 32, 32).Draw(at, "picks")
		sawPin := false
		distinctUnpinned := make(map[string]bool, 3)
		for _, p := range picks {
			if p == "zero-pin" {
				at.Fatalf("zero-weight Pinned arm selected under WithSwarm")
			}
			if p == "pin" {
				sawPin = true
			} else {
				distinctUnpinned[p] = true
				seenUnpinned[p]++
			}
		}
		if idx >= 50 && !sawPin {
			everyPostBoundaryTrialSawPin = false
		}
		if len(distinctUnpinned) == 0 {
			pinOnlyTrials++
		} else if len(distinctUnpinned) <= 2 {
			partialUnpinnedSubsetTrials++
		}
	}, WithChecks(200), WithSeed(53), WithSwarm(), WithEnv(nil))
	spyPinned.requirePass(t)
	if !everyPostBoundaryTrialSawPin || pinOnlyTrials < 8 || partialUnpinnedSubsetTrials < 40 ||
		seenUnpinned["u1"] == 0 || seenUnpinned["u2"] == 0 || seenUnpinned["u3"] == 0 {
		t.Fatalf("WeightedAlt.Pinned Swarm model mismatch: everyPostBoundSawPin=%v pinOnly=%d partial=%d seenUnpinned=%v",
			everyPostBoundaryTrialSawPin, pinOnlyTrials, partialUnpinnedSubsetTrials, seenUnpinned)
	}

	// 2. Large 20-arm Weighted (> 16 stack scratch crossover) with 1 .Pinned() arm + 19 unpinned arms
	//    under WithSwarm() keeps arm 0 enabled across all post-boundary random Swarm trials while
	//    masking subsets of arms 1..19.
	largeAlts := make([]WeightedAlt[int], 20)
	largeAlts[0] = Alt(20, Map(Range(0, 1_000_000, Uniform()), func(int) int { return 0 })).Pinned()
	for i := 1; i < 20; i++ {
		armVal := i
		largeAlts[i] = Alt(1, Map(Range(0, 1_000_000, Uniform()), func(int) int { return armVal }))
	}
	largePinnedGen := Weighted(largeAlts...)
	largeTrialNum := 0
	largePostBoundaryEverySaw0 := true
	largeMaskedSubsetTrials := 0
	spyLargePinned := newSpyTB(t, "TestWeightedAltPinned20ArmsWithSwarm")
	Check(spyLargePinned, func(at *T) {
		idx := largeTrialNum
		largeTrialNum++
		xs := Slice(largePinnedGen, 40, 40).Draw(at, "xs")
		saw0 := false
		distinct := make(map[int]bool, 20)
		for _, x := range xs {
			if x == 0 {
				saw0 = true
			}
			distinct[x] = true
		}
		if idx >= 30 && !saw0 {
			largePostBoundaryEverySaw0 = false
		}
		if len(distinct) <= 13 {
			largeMaskedSubsetTrials++
		}
	}, WithChecks(120), WithSeed(61), WithSwarm(), WithEnv(nil))
	spyLargePinned.requirePass(t)
	if !largePostBoundaryEverySaw0 || largeMaskedSubsetTrials < 20 {
		t.Fatalf("20-arm WeightedAlt.Pinned WithSwarm mismatch: everyPostBoundSaw0=%v subsetTrials=%d",
			largePostBoundaryEverySaw0, largeMaskedSubsetTrials)
	}

	// 3. Driver with WithRequireOpsReached() + WithSwarm() protects unreached multi-step gated
	//    operations from Swarm omission while preserving Swarm diversity across reached operations
	//    (so Reset is masked out on trials where Setup advances progress to unlock bucket-gated
	//    RareCommit0..RareCommit5, each guaranteed Swarm-enabled while unreached, and unpinned once reached!).
	type gatedSwarmM struct {
		progress int
		bucket   int
	}
	const numRareCommits = 6
	buildGatedSwarmDriver := func(driverLevelSwarm bool) *Driver[gatedSwarmM, *[]string] {
		setupOp := OpIn("Setup",
			func(*gatedSwarmM) *Gen[int] { return Range(0, numRareCommits-1, Uniform()) },
			func(m *gatedSwarmM, b int) {
				if m.progress == 0 {
					m.bucket = b
				}
				m.progress++
			},
			func(_ *T, s *[]string, _ int) { *s = append(*s, "Setup") },
		)
		resetOp := Op("Reset",
			func(m *gatedSwarmM) { m.progress = 0 },
			func(_ *T, s *[]string) { *s = append(*s, "Reset") },
		).Weight(8)
		noiseA := Op("NoiseA",
			func(*gatedSwarmM) {},
			func(_ *T, s *[]string) { *s = append(*s, "NoiseA") },
		).Weight(3)
		noiseB := Op("NoiseB",
			func(*gatedSwarmM) {},
			func(_ *T, s *[]string) { *s = append(*s, "NoiseB") },
		).Weight(3)
		zeroOp := Op("DisabledZero",
			func(*gatedSwarmM) {},
			func(_ *T, s *[]string) { *s = append(*s, "DisabledZero") },
		).Weight(0)

		ops := []Operation[gatedSwarmM, *[]string]{setupOp, resetOp, noiseA, noiseB, zeroOp}
		for k := range numRareCommits {
			wantBucket := k
			name := fmt.Sprintf("RareCommit%d", k)
			ops = append(ops, Op(name,
				func(m *gatedSwarmM) { m.progress = 0 },
				func(_ *T, s *[]string) { *s = append(*s, name) },
			).Pre(func(m *gatedSwarmM) bool {
				return m.progress >= 4 && m.bucket == wantBucket
			}))
		}

		dOpts := []DriverOption{WithSteps(12, 16), WithRequireOpsReached()}
		if driverLevelSwarm {
			dOpts = append(dOpts, WithSwarm())
		}
		return NewDriver(ops, dOpts...)
	}

	for _, tc := range []struct {
		name             string
		driverLevelSwarm bool
		runOpts          []Option
	}{
		{"RunnerWithSwarm", false, []Option{WithChecks(110), WithSeed(29), WithSwarm(), WithEnv(nil)}},
		{"DriverWithSwarm", true, []Option{WithChecks(110), WithSeed(29), WithEnv(nil)}},
	} {
		drv := buildGatedSwarmDriver(tc.driverLevelSwarm)
		postReachMaskedRareTrials := 0
		reachedRare := make(map[string]bool, numRareCommits)
		spyDrv := newSpyTB(t, "TestDriverUnreachedSwarmProtection_"+tc.name)
		stDrv := Check(spyDrv, func(at *T) {
			var m gatedSwarmM
			var trace []string
			drv.Run(at, &m, &trace)
			prog := 0
			sawRare := ""
			eligibleSteps := 0
			for _, stepName := range trace {
				if prog >= 4 {
					eligibleSteps++
				}
				switch {
				case stepName == "Setup":
					prog++
				case stepName == "Reset":
					prog = 0
				case strings.HasPrefix(stepName, "RareCommit"):
					sawRare = stepName
					prog = 0
				}
			}
			if len(reachedRare) == numRareCommits && eligibleSteps >= 3 && sawRare == "" {
				postReachMaskedRareTrials++
			}
			if sawRare != "" {
				reachedRare[sawRare] = true
			}
		}, tc.runOpts...)
		spyDrv.requirePass(t)
		for k := range numRareCommits {
			name := fmt.Sprintf("RareCommit%d", k)
			if stDrv.Driver.Executed[name] == 0 {
				t.Fatalf("%s Driver missed %s: %v", tc.name, name, stDrv.Driver.Executed)
			}
		}
		if stDrv.Driver.Executed["DisabledZero"] != 0 || postReachMaskedRareTrials == 0 {
			t.Fatalf("%s Driver unreached Swarm protection stats: DisabledZero=%d postReachMasked=%d",
				tc.name, stDrv.Driver.Executed["DisabledZero"], postReachMaskedRareTrials)
		}
	}

	// 4. 40-op (> 32 unreachedBuf and > 16 maskBuf crossover) Driver under BOTH WithRequireOpsReached()
	//    and WithSwarm() reaches all 40 positive-weight ops cleanly within 30 trials.
	ops40 := make([]Operation[int, *int], 0, 41)
	for i := range 40 {
		w := uint32(1)
		if i == 0 {
			w = 40
		}
		ops40 = append(ops40, Op(fmt.Sprintf("SwOp%02d", i), func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).Weight(w))
	}
	ops40 = append(ops40, Op("SwOpZero", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).Weight(0))
	drv40Swarm := NewDriver(ops40, WithSteps(4, 4), WithRequireOpsReached())
	spy40Swarm := newSpyTB(t, "TestDriver40OpsWithRequireOpsReachedAndSwarm")
	st40Swarm := Check(spy40Swarm, func(at *T) {
		m, s := 0, 0
		drv40Swarm.Run(at, &m, &s)
	}, WithChecks(30), WithSeed(12345), WithSwarm(), WithEnv(nil))
	spy40Swarm.requirePass(t)
	if len(st40Swarm.Driver.Executed) != 40 || st40Swarm.Driver.Executed["SwOpZero"] != 0 {
		t.Fatalf("40-op Driver WithRequireOpsReached + WithSwarm reached %d ops, want 40: %v",
			len(st40Swarm.Driver.Executed), st40Swarm.Driver.Executed)
	}
}
