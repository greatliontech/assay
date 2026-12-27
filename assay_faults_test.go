package assay

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"testing/synctest"
	"unicode"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
	"github.com/greatliontech/assay/internal/shrink"
)

// Closed per-emitter panic precondition, env/contract refusal, MakeFuzz diagnostic,
// and AssertShrinks fault matrix verified via typed spyFailKind assertions.

func TestEntrypointAndOptionPanicPreconditions(t *testing.T) {
	spy := newSpyTB(t, "TestPanics")
	intG := testIntGen(0, 10, 0)
	var nilGen *Gen[int64]

	var typedNilT *T
	assertPanics(t, "Check nil TB", func() { Check(nil, func(*T) {}) }, "Check requires non-nil TB")
	assertPanics(t, "Check typed-nil *T", func() { Check(typedNilT, func(*T) {}) }, "Check requires non-nil TB")
	assertPanics(t, "Check nil prop", func() { Check(spy, nil) }, "Check requires non-nil property")
	assertPanics(t, "Check nil Option", func() { Check(spy, func(*T) {}, nil) }, "nil Option")
	assertPanics(t, "MakeFuzz nil prop", func() { MakeFuzz(nil) }, "MakeFuzz requires non-nil property")
	assertPanics(t, "MakeFuzz call nil *testing.T", func() { MakeFuzz(func(*T) {})(nil, nil) }, "nil *testing.T")

	assertPanics(t, "AssertShrinks nil TB", func() {
		AssertShrinks(nil, intG, func(int64) bool { return true }, func(int64) bool { return true })
	}, "AssertShrinks requires non-nil TB")
	assertPanics(t, "AssertShrinks typed-nil *T", func() {
		AssertShrinks(typedNilT, intG, func(int64) bool { return true }, func(int64) bool { return true })
	}, "AssertShrinks requires non-nil TB")
	assertPanics(t, "AssertShrinks nil Gen", func() {
		AssertShrinks(spy, nilGen, func(int64) bool { return true }, func(int64) bool { return true })
	})
	assertPanics(t, "AssertShrinks nil fault", func() {
		AssertShrinks(spy, intG, nil, func(int64) bool { return true })
	})
	assertPanics(t, "AssertShrinks nil minimal", func() {
		AssertShrinks(spy, intG, func(int64) bool { return true }, nil)
	})
	assertPanics(t, "AssertShrinks nil Option", func() {
		AssertShrinks(spy, intG, func(int64) bool { return true }, func(int64) bool { return true }, nil)
	})
	assertPanics(t, "runWithExecutorTB(nil, fn)", func() { runWithExecutorTB(nil, func(*T) {}) })
	assertPanics(t, "runWithExecutorTB(spy, nil)", func() { runWithExecutorTB(spy, nil) })
	assertPanics(t, "runWithExecutorTB(typedNilT, fn)", func() { runWithExecutorTB(typedNilT, func(*T) {}) })

	var leakedT *T
	nestedSpy := newSpyTB(t, "TestNested")
	Check(nestedSpy, func(at *T) {
		leakedT = at
		_ = intG.Draw(at, "x")
		assertPanics(t, "nested Check(at)", func() {
			Check(at, func(*T) {})
		})
		assertPanics(t, "nested AssertShrinks(at)", func() {
			AssertShrinks(at, intG, func(int64) bool { return true }, func(int64) bool { return true })
		})
	}, WithChecks(1), WithEnv(nil))
	nestedSpy.requirePass(t)
	// Leaked/inactive *assay.T after trial exit MUST also panic loudly in Check, AssertShrinks, and runWithExecutorTB!
	assertPanics(t, "Check(leakedT)", func() { Check(leakedT, func(*T) {}) })
	assertPanics(t, "AssertShrinks(leakedT)", func() {
		AssertShrinks(leakedT, intG, func(int64) bool { return true }, func(int64) bool { return true })
	})
	assertPanics(t, "runWithExecutorTB(leakedT)", func() { runWithExecutorTB(leakedT, func(*T) {}) })

	assertPanics(t, "WithChecks(0)", func() { WithChecks(0) })
	assertPanics(t, "WithChecks(-1)", func() { WithChecks(-1) })
	assertPanics(t, "WithShrinkTrials(-1)", func() { WithShrinkTrials(-1) })
	assertPanics(t, "WithMinChecks(0)", func() { WithMinChecks(0) })
	assertPanics(t, "MustExhaust(0)", func() { MustExhaust(0) })
	assertPanics(t, "WithEagerOutput(nil)", func() { WithEagerOutput(nil) })
	assertPanics(t, "RequireReached empty", func() { RequireReached("") })
	assertPanics(t, "RequireCoverage empty", func() { RequireCoverage("", 50) })
	assertPanics(t, "RequireCoverage NaN", func() { RequireCoverage("a", math.NaN()) })
	assertPanics(t, "RequireCoverage 0", func() { RequireCoverage("a", 0) })
	assertPanics(t, "RequireCoverage >100", func() { RequireCoverage("a", 100.1) })

	assertPanics(t, "Custom(nil)", func() { Custom[int](nil) })
	sNilDraw := newSpyTB(t, "NilDraw")
	Check(sNilDraw, func(at *T) {
		assertPanics(t, "nilGen.Draw", func() { nilGen.Draw(at, "x") })
		_ = intG.Draw(at, "ok")
	}, WithChecks(1), WithEnv(nil))
	sNilDraw.requirePass(t)

	assertPanics(t, "Draw(nil, ...)", func() { intG.Draw(nil, "x") })
	sBadLabel := newSpyTB(t, "BadLabel")
	Check(sBadLabel, func(at *T) {
		assertPanics(t, "Draw bad UTF-8", func() { intG.Draw(at, "\xff") })
		_ = intG.Draw(at, "ok")
	}, WithChecks(1), WithEnv(nil))
	sBadLabel.requirePass(t)

	assertPanics(t, "nilGen.Filter", func() { nilGen.Filter(func(int64) bool { return true }) })
	assertPanics(t, "Filter(nil)", func() { intG.Filter(nil) })

	sZeroWts := newSpyTB(t, "ZeroWts")
	Check(sZeroWts, func(at *T) {
		assertPanics(t, "zero weights", func() { at.chooseChoice([]uint32{0, 0}, nil, false) })
		_ = intG.Draw(at, "ok")
	}, WithChecks(1), WithEnv(nil))
	sZeroWts.requirePass(t)

	checkMethodPanics := func(at *T) {
		assertPanics(t, "Cleanup(nil)", func() { at.Cleanup(nil) })
		assertPanics(t, "Verdict(\"\")", func() { at.Verdict("") })
		assertPanics(t, "Classify(\"\", true)", func() { at.Classify("", true) })
		assertPanics(t, "Event(\"\")", func() { at.Event("") })
		assertPanics(t, "Target(\"\", 1.0)", func() { at.Target("", 1.0) })
		assertPanics(t, "OnFailure(nil)", func() { at.OnFailure(nil) })
	}

	for _, opt := range []Option{WithChecks(1), MustExhaust(5)} {
		s := newSpyTB(t, "MethodPanics")
		Check(s, func(at *T) {
			_ = testBoolGen(0.5).Draw(at, "b")
			checkMethodPanics(at)
		}, opt, WithEnv(nil))
		s.requirePass(t)
	}

	t.Run("makefuzz_method_panics", func(st *testing.T) {
		MakeFuzz(func(at *T) {
			checkMethodPanics(at)
		})(st, []byte{1, 2})
	})

	// Standalone TB bridge panics on empty arguments BEFORE no-op, forwards all 15 TB methods,
	// flushes OnFailure registered before OR after non-fatal Error, flushes OnFailure on panics,
	// and does NOT fire OnFailure on passing runs or outerTB SkipNow().
	bridgeSpy := newSpyTB(t, "BridgeSpy")
	var firedOrder []int
	var bridgedCleaned bool
	runWithExecutorTB(bridgeSpy, func(bridged *T) {
		checkMethodPanics(bridged)
		bridged.Helper()
		if bridged.Name() != "BridgeSpy" || bridged.Context() != bridgeSpy.Context() {
			t.Fatalf("standalone bridge Name/Context mismatch")
		}
		_ = bridged.TempDir()
		bridged.Cleanup(func() { bridgedCleaned = true })
		_, _ = bridged.Output().Write([]byte("hi"))
		bridged.Log("log1")
		bridged.Logf("logf %d", 2)
		bridged.Classify("noop", true)
		bridged.Event("noop")
		bridged.Target("noop", 1.0)
		bridged.Verdict("noop")
		bridged.FlushRepro()
		if bridged.Failed() {
			t.Fatalf("standalone bridge failed unexpectedly")
		}
		bridged.OnFailure(func() string {
			firedOrder = append(firedOrder, 1)
			return "bridge-on-fail-1"
		})
		bridged.Error("e1")
		// OnFailure registered AFTER a non-fatal Error MUST also fire in registration order!
		bridged.OnFailure(func() string {
			firedOrder = append(firedOrder, 2)
			return "bridge-on-fail-2"
		})
		bridged.Errorf("e%d", 2)
		bridged.Fail()
		if !bridged.Failed() || len(firedOrder) != 0 {
			t.Fatalf("standalone bridge fired OnFailure prematurely: failed=%v order=%v", bridged.Failed(), firedOrder)
		}
	})
	if !slices.Equal(firedOrder, []int{1, 2}) {
		t.Fatalf("standalone bridge OnFailure order = %v, want [1 2]", firedOrder)
	}
	if bridgeSpy.outBuf.String() != "hi" ||
		!slices.Equal(bridgeSpy.logs, []string{"log1", "logf 2", "bridge-on-fail-1", "bridge-on-fail-2"}) ||
		!slices.Equal(bridgeSpy.errors, []string{"e1", "e2"}) ||
		len(bridgeSpy.helperFuncs) == 0 {
		t.Fatalf("standalone bridge forwarding mismatch: out=%q logs=%v errors=%v helpers=%v",
			bridgeSpy.outBuf.String(), bridgeSpy.logs, bridgeSpy.errors, bridgeSpy.helperFuncs)
	}
	bridgeSpy.runCleanups()
	if !bridgedCleaned {
		t.Fatalf("standalone bridge Cleanup was not forwarded")
	}

	// Standalone Fail() alone (without Error/Errorf) MUST mark outerTB failed and flush OnFailure!
	failOnlySpy := newSpyTB(t, "StandaloneFailOnly")
	runWithExecutorTB(failOnlySpy, func(br *T) {
		br.OnFailure(func() string { return "fail-only-diag" })
		br.Fail()
	})
	if !failOnlySpy.Failed() || !strings.Contains(failOnlySpy.joinedLogs(), "fail-only-diag") {
		t.Fatalf("standalone Fail() did not mark outerTB failed or flush OnFailure: failed=%v logs=%q",
			failOnlySpy.Failed(), failOnlySpy.joinedLogs())
	}

	preFailedOuter := newSpyTB(t, "PreFailedOuter")
	preFailedOuter.Error("earlier-unrelated-error")
	passFired := 0
	runWithExecutorTB(preFailedOuter, func(passBr *T) {
		passBr.OnFailure(func() string { passFired++; return "never" })
	})
	if passFired != 0 {
		t.Fatalf("passing standalone bridge on pre-failed outerTB fired OnFailure %d times", passFired)
	}

	directOuter := newSpyTB(t, "DirectOuterFail")
	directFired := 0
	runWithExecutorTB(directOuter, func(directBr *T) {
		directBr.OnFailure(func() string { directFired++; return "direct-outer-diag" })
		directOuter.Error("sut-failed-outer-tb-directly")
		if !directBr.Failed() {
			t.Fatalf("directBr.Failed() returned false after outerTB failed")
		}
	})
	if directFired != 1 {
		t.Fatalf("direct outerTB failure during bridged step fired OnFailure %d times, want 1", directFired)
	}

	// Panic inside standalone runWithExecutorTB MUST fire registered OnFailure callbacks before propagating panic!
	panicOuter := newSpyTB(t, "PanicOuter")
	panicFired := 0
	panickedSUT, pValSUT, _ := runStepCatchingPanic(func() {
		runWithExecutorTB(panicOuter, func(br *T) {
			br.OnFailure(func() string {
				panicFired++
				return "panic-bridge-diag"
			})
			panic("standalone-sut-boom")
		})
	})
	if !panickedSUT || pValSUT != "standalone-sut-boom" || panicFired != 1 || !strings.Contains(panicOuter.joinedLogs(), "panic-bridge-diag") {
		t.Fatalf("standalone panic OnFailure: panicked=%v val=%v fired=%d logs=%q",
			panickedSUT, pValSUT, panicFired, panicOuter.joinedLogs())
	}

	// Outer TB SkipNow() inside standalone runWithExecutorTB MUST NOT fire OnFailure callbacks!
	skipOuter := newSpyTB(t, "SkipOuter")
	skipFired := 0
	skipDone := make(chan struct{})
	go func() {
		defer close(skipDone)
		runWithExecutorTB(skipOuter, func(br *T) {
			br.OnFailure(func() string { skipFired++; return "should-not-fire-on-skip" })
			skipOuter.SkipNow()
		})
	}()
	<-skipDone
	if !skipOuter.Skipped() || skipFired != 0 {
		t.Fatalf("standalone SkipNow fired OnFailure: skipped=%v fired=%d", skipOuter.Skipped(), skipFired)
	}

	for modeIdx := range 3 {
		s := newSpyTB(t, "BridgeFatal")
		var timeline []string
		done := make(chan struct{})
		go func() {
			defer close(done)
			runWithExecutorTB(s, func(br *T) {
				defer func() {
					timeline = append(timeline, "user-defer")
				}()
				br.OnFailure(func() string {
					if !s.Failed() {
						timeline = append(timeline, "onfailure-saw-unfailed-outerTB")
					}
					timeline = append(timeline, "onfailure-cb")
					return "fatal-cb"
				})
				switch modeIdx {
				case 0:
					br.Fatal("f1")
				case 1:
					br.Fatalf("f%d", 2)
				default:
					br.FailNow()
				}
			})
		}()
		<-done
		s.requireCallerSitesExternal(t)
		if !s.Failed() || !slices.Equal(timeline, []string{"user-defer", "onfailure-cb"}) {
			t.Fatalf("standalone bridge fatal #%d ordering failed: failed=%v timeline=%v", modeIdx, s.Failed(), timeline)
		}
		if len(s.events) != 2 || (s.events[0].kind != "fatal" && s.events[0].kind != "failnow") || s.events[1].kind != "log" || s.events[1].msg != "fatal-cb" {
			t.Fatalf("standalone bridge fatal #%d chronological TB events = %+v, want [fatal/failnow, log(fatal-cb)]", modeIdx, s.events)
		}
	}

	// MakeFuzz failure diagnostics: buffered logs, secondary error sites, OnFailure, contract errors, and Goexit+Error.
	sFuzzFail := newSpyTB(t, "FuzzFail")
	runMakeFuzzTarget(sFuzzFail, func(at *T) {
		at.Log("fuzz-buffered-log")
		at.OnFailure(func() string { return "fuzz-cb" })
		at.Error("fuzz-primary")
		at.Error("fuzz-secondary")
	}, []byte{1})
	sFuzzFail.requireFail(t, spyFailMakeFuzz, "fuzz-primary", ": fuzz-secondary", "fuzz-buffered-log", "fuzz-cb")

	sFuzzContract := newSpyTB(t, "FuzzContract")
	runMakeFuzzTarget(sFuzzContract, func(at *T) {
		runWithExecutorTB(at, func(g *T) {
			_ = intG.Draw(g, "illegal")
		})
	}, []byte{1})
	sFuzzContract.requireFail(t, spyFailMakeFuzz, "contract error: Draw is forbidden")

	sFuzzGoexit := newSpyTB(t, "FuzzGoexit")
	runMakeFuzzTarget(sFuzzGoexit, func(at *T) {
		at.Cleanup(func() { at.Error("fuzz-cleanup-err") })
		at.recordUnexpectedGoexit()
	}, nil)
	sFuzzGoexit.requireFail(t, spyFailMakeFuzz, "unexpected runtime.Goexit()", "fuzz-cleanup-err")
}

func TestEnvAndMustExhaustContractRefusalMatrix(t *testing.T) {
	intG := testIntGen(0, 5, 0)

	// 1. Strict ASCII environment validation matrix (every malformed value fails TB with spyFailConfig).
	badEnvs := []struct {
		env     map[string]string
		wantSub string
	}{
		{map[string]string{"ASSAY_CHECKS": ""}, "invalid ASSAY_CHECKS="},
		{map[string]string{"ASSAY_CHECKS": "0"}, "invalid ASSAY_CHECKS="},
		{map[string]string{"ASSAY_CHECKS": "/"}, "invalid ASSAY_CHECKS="},
		{map[string]string{"ASSAY_CHECKS": ":"}, "invalid ASSAY_CHECKS="},
		{map[string]string{"ASSAY_CHECKS": "-5"}, "invalid ASSAY_CHECKS="},
		{map[string]string{"ASSAY_CHECKS": "+5"}, "invalid ASSAY_CHECKS="},
		{map[string]string{"ASSAY_CHECKS": " 5"}, "invalid ASSAY_CHECKS="},
		{map[string]string{"ASSAY_CHECKS": strconv.FormatUint(uint64(math.MaxInt)+1, 10)}, "invalid ASSAY_CHECKS="},
		{map[string]string{"ASSAY_CHECKS": "99999999999999999999999"}, "invalid ASSAY_CHECKS="},
		{map[string]string{"ASSAY_SEED": ""}, "invalid ASSAY_SEED="},
		{map[string]string{"ASSAY_SEED": "-1"}, "invalid ASSAY_SEED="},
		{map[string]string{"ASSAY_SEED": "1/2"}, "invalid ASSAY_SEED="},
		{map[string]string{"ASSAY_SEED": "1:2"}, "invalid ASSAY_SEED="},
		{map[string]string{"ASSAY_SEED": "18446744073709551616"}, "invalid ASSAY_SEED="},
		{map[string]string{"ASSAY_SHRINK_TRIALS": ""}, "invalid ASSAY_SHRINK_TRIALS="},
		{map[string]string{"ASSAY_SHRINK_TRIALS": "-1"}, "invalid ASSAY_SHRINK_TRIALS="},
		{map[string]string{"ASSAY_SHRINK_TRIALS": strconv.FormatUint(uint64(math.MaxInt)+1, 10)}, "invalid ASSAY_SHRINK_TRIALS="},
		{map[string]string{"ASSAY_EAGER_REPRO": ""}, "invalid ASSAY_EAGER_REPRO="},
		{map[string]string{"ASSAY_EAGER_REPRO": "true"}, "invalid ASSAY_EAGER_REPRO="},
		{map[string]string{"ASSAY_EAGER_REPRO": "2"}, "invalid ASSAY_EAGER_REPRO="},
		{map[string]string{"ASSAY_VERBOSE": ""}, "invalid ASSAY_VERBOSE="},
		{map[string]string{"ASSAY_VERBOSE": "yes"}, "invalid ASSAY_VERBOSE="},
		{map[string]string{"ASSAY_REPLAY": ""}, "invalid ASSAY_REPLAY="},
		{map[string]string{"ASSAY_CHECKS": "bad", "ASSAY_REPLAY": "assay1:AAAA"}, "invalid ASSAY_CHECKS="},
	}
	for _, tc := range badEnvs {
		s := newSpyTB(t, "BadEnv")
		st := Check(s, func(at *T) { _ = intG.Draw(at, "x") }, mapEnv(tc.env))
		s.requireFail(t, spyFailConfig, tc.wantSub)
		if st.Checks != 0 {
			t.Fatalf("bad env %v ran %d checks", tc.env, st.Checks)
		}
	}

	sASBad := newSpyTB(t, "ASBadEnv")
	AssertShrinks(sASBad, intG, func(int64) bool { return true }, func(int64) bool { return true },
		mapEnv(map[string]string{"ASSAY_CHECKS": "bad", "ASSAY_REPLAY": "ignored"}))
	sASBad.requireFail(t, spyFailConfig, "invalid ASSAY_CHECKS=")

	// 2. Class 1 proof contract refusals (WithMinChecks & MustExhaust conflicts -> spyFailConfig).
	for _, opts := range [][]Option{
		{WithChecks(10), WithMinChecks(20), WithEnv(nil)},
		{WithChecks(10), WithMinChecks(20), WithMinChecks(5), WithEnv(nil)}, // descending max(20, 5) == 20!
		{WithMinChecks(50), mapEnv(map[string]string{"ASSAY_CHECKS": "25"})},
		{MustExhaust(10), WithMinChecks(20), WithEnv(nil)},
		{MustExhaust(20), WithSwarm(), WithEnv(nil)},
	} {
		s := newSpyTB(t, "Class1Refusal")
		Check(s, func(at *T) { _ = intG.Draw(at, "x") }, opts...)
		s.requireFail(t, spyFailConfig)
	}

	for i, opts := range [][]Option{
		{WithChecks(6), WithMinChecks(6), WithEnv(nil)},
		{MustExhaust(6), WithMinChecks(6), WithEnv(nil)},
		{WithChecks(100), WithMinChecks(50), WithEnv(nil)},
	} {
		sOK := newSpyTB(t, "MinChecksBoundaryOK")
		stOK := Check(sOK, func(at *T) { _ = intG.Draw(at, "x") }, opts...)
		sOK.requirePass(t)
		if !stOK.Exhausted || stOK.Checks != 6 {
			t.Fatalf("WithMinChecks boundary case #%d stats=%+v", i, stOK)
		}
	}

	// 3. MustExhaust runtime non-shrinkable contract refusals (-> spyFailContract).
	mustRefusals := []struct {
		prop    func(*T)
		wantSub string
	}{
		{func(at *T) { _ = testIntGen(0, 100, 0).Draw(at, "x") }, "MustExhaust(5) reached trial limit"},
		{func(at *T) { _ = intG.Draw(at, "x"); at.Target("obj", math.NaN()) }, "t.Target(obj) is forbidden under MustExhaust"},
		{func(at *T) {
			lo, hi := uint64(10), uint64(100)
			_ = testFloat64Gen(0, lo, hi, choicetree.DistBiased).Draw(at, "f")
		}, choicetree.ErrNonSingletonFloat.Error()},
		{func(at *T) { _ = testUintGen(0, math.MaxUint64).Draw(at, "u") }, "cardinality overflows uint64"},
		{func(at *T) { _ = testBytesGen(0, 100, nil).Draw(at, "bs") }, "cardinality overflows uint64"},
	}
	for _, tc := range mustRefusals {
		s := newSpyTB(t, "MustRefusal")
		st := Check(s, tc.prop, MustExhaust(5), WithEnv(nil))
		s.requireFail(t, spyFailContract, tc.wantSub)
		if st.ShrinkTrials != 0 {
			t.Fatalf("MustExhaust contract error unexpectedly ran %d shrink trials", st.ShrinkTrials)
		}
	}

	// 4. TempDir creation error fails trial as non-shrinkable contract error.
	sTempFail := newSpyTB(t, "TempFail")
	sTempFail.failTempDir = true
	Check(sTempFail, func(at *T) {
		_ = intG.Draw(at, "x")
		_ = at.TempDir()
	}, WithChecks(5), WithEnv(nil))
	sTempFail.requireFail(t, spyFailContract, "TempDir creation failed")

	// MustExhaust trial-limit refusal counts Checks + Discards (not Checks alone).
	spyMustLimit := newSpyTB(t, "MustExhaustChecksPlusDiscards")
	stMustLimit := Check(spyMustLimit, func(at *T) {
		v := testIntGen(0, 15, 0).Draw(at, "v")
		if v%2 == 0 {
			at.Discard("even")
		}
	}, MustExhaust(4), WithEnv(nil))
	spyMustLimit.requireFail(t, spyFailContract, "MustExhaust(4) reached trial limit")
	if stMustLimit.Checks+stMustLimit.Discards != 4 || stMustLimit.Discards == 0 || stMustLimit.Checks >= 4 {
		t.Fatalf("MustExhaust(4) limit did not count Checks+Discards: %+v", stMustLimit)
	}

	// 5. Executor guard (runWithExecutorTB) forbids Draw and Discard on both active *T and standalone TB,
	//    unwinding immediately BEFORE g.draw executes or Discard falls through!
	strictRangeGen := testIntGen(10, 20, 10)
	for _, drawAttempt := range []bool{true, false} {
		sAct := newSpyTB(t, "GuardActive")
		Check(sAct, func(at *T) {
			_ = intG.Draw(at, "x")
			runWithExecutorTB(at, func(guarded *T) {
				if drawAttempt {
					_ = strictRangeGen.Draw(guarded, "forbidden")
				} else {
					guarded.Discard("forbidden")
				}
				t.Errorf("active guard fell through past Draw/Discard (draw=%v)", drawAttempt)
			})
		}, WithChecks(5), WithEnv(nil))
		sAct.requireFail(t, spyFailContract, "forbidden inside Driver executor")

		sSt := newSpyTB(t, "GuardStandalone")
		stFired := 0
		fellThrough := false
		done := make(chan struct{})
		go func() {
			defer close(done)
			runWithExecutorTB(sSt, func(guardedSt *T) {
				guardedSt.OnFailure(func() string { stFired++; return "guard-on-fail" })
				if drawAttempt {
					v := strictRangeGen.Draw(guardedSt, "forbidden")
					if v < 10 || v > 20 {
						fellThrough = true
					}
				} else {
					guardedSt.Discard("forbidden")
				}
				fellThrough = true
			})
		}()
		<-done
		sSt.requireFail(t, spyFailContract, "forbidden inside Driver executor")
		if fellThrough || stFired != 1 {
			t.Fatalf("standalone guard (draw=%v) fellThrough=%v stFired=%d", drawAttempt, fellThrough, stFired)
		}
	}
}

func TestAssertShrinksFaultMatrix(t *testing.T) {
	intG := testIntGen(0, 20, 0)
	alwaysReject := testIntGen(0, 1_000_000, 0).Filter(func(int64) bool { return false })

	sNever := newSpyTB(t, "ASNever")
	AssertShrinks(sNever, intG, func(int64) bool { return false }, func(int64) bool { return false }, WithChecks(10), WithEnv(nil))
	sNever.requireFail(t, spyFailAssertShrinks, "never triggered fault")

	sOnlyMin := newSpyTB(t, "ASOnlyMin")
	AssertShrinks(sOnlyMin, intG, func(v int64) bool { return v == 3 }, func(v int64) bool { return v == 3 }, MustExhaust(30), WithEnv(nil))
	sOnlyMin.requireFail(t, spyFailAssertShrinks, "only on values already satisfying minimal")

	sNotMin := newSpyTB(t, "ASNotMin")
	AssertShrinks(sNotMin, testIntGen(0, 1000, 0), func(v int64) bool { return v >= 10 }, func(v int64) bool { return v == 10 },
		WithShrinkTrials(0), WithSeed(7), WithEnv(nil))
	sNotMin.requireFail(t, spyFailAssertShrinks, "did not satisfy minimal predicate after 0 shrink trials")

	sNotMinCap1 := newSpyTB(t, "ASNotMinBudget1")
	AssertShrinks(sNotMinCap1, testIntGen(0, 1_000_000, 0), func(v int64) bool { return v >= 10 }, func(v int64) bool { return v == 10 },
		WithShrinkTrials(1), WithSeed(7), WithEnv(nil))
	sNotMinCap1.requireFail(t, spyFailAssertShrinks, "after 1 shrink trials")

	sASMustLim := newSpyTB(t, "ASMustLim")
	AssertShrinks(sASMustLim, testIntGen(0, 100, 0), func(int64) bool { return false }, func(int64) bool { return false }, MustExhaust(3), WithEnv(nil))
	sASMustLim.requireFail(t, spyFailAssertShrinks, "MustExhaust(3) reached trial limit")

	// AssertShrinks MustExhaust trial-limit refusal also counts Checks + Discards (not Checks alone).
	spyASMustLimit := newSpyTB(t, "AssertShrinksMustExhaustChecksPlusDiscards")
	asTrials := 0
	oddFilteredGen := Custom(func(at *T) int64 {
		asTrials++
		return at.chooseInt(0, 15, 0, choicetree.DistBiased)
	}).Filter(func(v int64) bool { return v%2 == 1 })
	AssertShrinks(spyASMustLimit,
		oddFilteredGen,
		func(int64) bool { return false },
		func(int64) bool { return false },
		MustExhaust(4),
		WithEnv(nil),
	)
	spyASMustLimit.requireFail(t, spyFailAssertShrinks, "MustExhaust(4) reached trial limit before exhausting domain")
	if asTrials != 4 {
		t.Fatalf("AssertShrinks MustExhaust(4) ran %d trials, want exact 4 (checks+discards)", asTrials)
	}

	sASDisc := newSpyTB(t, "ASDisc")
	AssertShrinks(sASDisc, alwaysReject, func(int64) bool { return true }, func(int64) bool { return true }, WithChecks(5), WithEnv(nil))
	sASDisc.requireFail(t, spyFailAssertShrinks, "exceeded discard cap")

	// Exact AssertShrinks discardCap boundary for WithChecks(1) (discardCap == 100): 100 passes, 101 fails!
	for _, discCount := range []int{100, 101} {
		sB := newSpyTB(t, "ASDiscBoundary")
		seen := 0
		g := Custom(func(at *T) int64 {
			v := at.chooseInt(0, 1000, 0, choicetree.DistBiased)
			if at.mode == modeAuto {
				seen++
				if seen <= discCount {
					at.Discard("warmup")
				}
				return 50
			}
			return v
		})
		AssertShrinks(sB, g, func(v int64) bool { return v >= 10 }, func(v int64) bool { return v == 10 }, WithChecks(1), WithEnv(nil))
		if discCount == 100 {
			sB.requirePass(t)
		} else {
			sB.requireFail(t, spyFailAssertShrinks, "exceeded discard cap")
		}
	}

	sASContract := newSpyTB(t, "ASContract")
	AssertShrinks(sASContract, Custom(func(at *T) int64 { at.Target("x", 1); return 0 }),
		func(int64) bool { return true }, func(int64) bool { return true }, MustExhaust(5), WithEnv(nil))
	sASContract.requireFail(t, spyFailContract, "forbidden under MustExhaust")

	sASUnexp := newSpyTB(t, "ASUnexp")
	AssertShrinks(sASUnexp, intG, func(int64) bool { panic("fault-boom") }, func(int64) bool { return false }, WithChecks(5), WithEnv(nil))
	sASUnexp.requireFail(t, spyFailAssertShrinks, "unexpected failure before fault predicate")

	// Non-fatal Error raised inside gen.Draw MUST NOT be masked by witnessVerdict!
	sASGenErr := newSpyTB(t, "ASGenNonFatalErr")
	AssertShrinks(sASGenErr, Custom(func(at *T) int64 {
		v := at.chooseInt(10, 50, 10, choicetree.DistBiased)
		at.Error("generator-internal-error")
		return v
	}), func(v int64) bool { return v >= 10 }, func(v int64) bool { return v == 10 }, WithChecks(5), WithEnv(nil))
	sASGenErr.requireFail(t, spyFailAssertShrinks, "unexpected failure before fault predicate")

	// Flaky final witness: stops faulting, discards in Cleanup, diverges in choice sequence,
	// or raises non-fatal Error inside Draw on final strict verification (skipping fault and minimal!).
	for mode := range 4 {
		sFlaky := newSpyTB(t, "ASFinalVerifyFail")
		witnessTriggered := false
		strictDrawFailed := false
		gen := Custom(func(at *T) int64 {
			if mode == 2 && at.mode == modeStrictReplay {
				// Diverge choice kind on final strict verification!
				_ = at.chooseBool(0.5)
			}
			v := at.chooseInt(0, 100, 0, choicetree.DistBiased)
			if mode == 1 && at.mode == modeStrictReplay {
				at.Cleanup(func() { at.Discard("late-cleanup-discard") })
			}
			if mode == 3 && at.mode == modeStrictReplay {
				strictDrawFailed = true
				at.Error("late-draw-err-on-final-verify")
			}
			return v
		})
		AssertShrinks(sFlaky, gen, func(v int64) bool {
			if strictDrawFailed {
				t.Errorf("AssertShrinks invoked fault after Draw failed on final verification")
			}
			if v > 10 {
				if mode == 0 && witnessTriggered {
					return false
				}
				witnessTriggered = true
				return true
			}
			return false
		}, func(v int64) bool {
			if strictDrawFailed {
				t.Errorf("AssertShrinks invoked minimal after Draw failed on final verification")
			}
			return v == 10
		}, WithShrinkTrials(0), WithSeed(3), WithEnv(nil))
		if mode == 3 {
			sFlaky.requireFail(t, spyFailAssertShrinks, "unexpected failure during final verification")
		} else {
			sFlaky.requireFail(t, spyFailAssertShrinks, "failed to reproduce fault deterministically")
		}
	}

	// Non-fatal Error raised inside gen.Draw during modeAdaptiveReplay MUST NOT be accepted as a shrink candidate!
	sASShrinkDrawErr := newSpyTB(t, "ASAdaptiveDrawErrRejected")
	AssertShrinks(sASShrinkDrawErr, Custom(func(at *T) int64 {
		v := at.chooseInt(0, 50, 0, choicetree.DistBiased)
		if at.mode == modeAdaptiveReplay && v < 20 {
			at.Error("broken-shrink-candidate-draw")
		}
		return v
	}), func(v int64) bool { return v >= 10 }, func(v int64) bool { return v == 20 }, WithSeed(3), WithEnv(nil))
	sASShrinkDrawErr.requirePass(t)

	sASMinPanic := newSpyTB(t, "ASFinalMinimalPanic")
	minCalls := 0
	AssertShrinks(sASMinPanic, testIntGen(0, 50, 0), func(v int64) bool { return v >= 10 }, func(v int64) bool {
		minCalls++
		if minCalls >= 2 {
			panic("minimal-boom-on-final-verify")
		}
		return v == 10
	}, WithShrinkTrials(0), WithSeed(3), WithEnv(nil))
	sASMinPanic.requireFail(t, spyFailAssertShrinks, "unexpected failure during final verification")

	// rejectShrinkCandidate clamps shrink floor cleanly during Check even when a non-fatal Error already latched outcomeFail with identical Verdict.
	sRejShrink := newSpyTB(t, "RejectShrinkCand")
	rejGen := Custom(func(at *T) int64 {
		v := at.chooseInt(0, 50, 0, choicetree.DistBiased)
		if at.mode == modeAdaptiveReplay && v < 20 {
			if v >= 10 {
				at.Verdict("rej-same-verdict")
				at.Error("prior-non-fatal-before-reject")
			}
			at.rejectShrinkCandidate()
		}
		return v
	})
	var bestRej int64
	Check(sRejShrink, func(at *T) {
		v := rejGen.Draw(at, "v")
		if v >= 10 {
			bestRej = v
			at.Verdict("rej-same-verdict")
			at.Error("prior-non-fatal-before-reject")
		}
	}, WithSeed(1), WithEnv(nil))
	sRejShrink.requireFail(t, spyFailProperty)
	if bestRej != 20 {
		t.Fatalf("rejectShrinkCandidate did not override outcomeFail below floor 20: got %d", bestRej)
	}
	_ = shrink.EventMeta{}
}

func TestHealthCheckCoverageGateAndStrictReplayFaultMatrix(t *testing.T) {
	intG := testIntGen(0, 20, 0)

	// 1. zero-draw-vacuity (discarded trials MUST NOT mask 0 draws on passing trials!).
	sZeroFail := newSpyTB(t, "ZeroDrawFail")
	Check(sZeroFail, func(*T) {}, WithChecks(5), WithEnv(nil))
	sZeroFail.requireFail(t, spyFailHealthZeroDraw)

	sZeroDiscMasked := newSpyTB(t, "ZeroDrawNotMaskedByDiscards")
	discOnce := true
	Check(sZeroDiscMasked, func(at *T) {
		if discOnce {
			discOnce = false
			_ = intG.Draw(at, "discarded_draw")
			at.Discard("drop")
		}
	}, WithChecks(3), WithEnv(nil))
	sZeroDiscMasked.requireFail(t, spyFailHealthZeroDraw)

	// Discarded Driver phase with MaxSteps == 0 MUST NOT mask zero-draw-vacuity on 0-draw passing trials!
	sZeroDiscDrv0 := newSpyTB(t, "ZeroDrawNotMaskedByDiscardedMaxSteps0Driver")
	discDrv0Once := true
	Check(sZeroDiscDrv0, func(at *T) {
		if discDrv0Once {
			discDrv0Once = false
			_ = at.noteDriverPhase("disc_drv0:1", 0)
			// Simulate a retry-cap discard so root is not marked exhausted while 0 .Draw calls run on passing trials.
			at.mu.Lock()
			at.filterCapDiscard = true
			at.mu.Unlock()
			at.Discard("drop-drv0")
		}
	}, WithChecks(3), WithEnv(nil))
	sZeroDiscDrv0.requireFail(t, spyFailHealthZeroDraw)

	sSingOK := newSpyTB(t, "SingletonOneDrawOK")
	stSing := Check(sSingOK, func(at *T) {
		_ = testIntGen(7, 7, 7).Draw(at, "const")
	}, WithChecks(10), WithEnv(nil))
	sSingOK.requirePass(t)
	if !stSing.Exhausted || stSing.Checks != 1 {
		t.Fatalf("singleton 1-draw stats=%+v", stSing)
	}

	drvSite := "fault_drv:1"
	sDrvZeroMaxOK := newSpyTB(t, "DriverMaxZeroOK")
	Check(sDrvZeroMaxOK, func(at *T) {
		_ = at.noteDriverPhase(drvSite, 0)
	}, WithChecks(3), WithEnv(nil))
	sDrvZeroMaxOK.requirePass(t)

	sPreDrawFail := newSpyTB(t, "PreDrawBug")
	Check(sPreDrawFail, func(at *T) {
		at.Fatal("bug before draw")
	}, WithChecks(5), WithEnv(nil))
	sPreDrawFail.requireFail(t, spyFailProperty, "bug before draw")

	// 2. stateful-vacuity (discarded trials executing ops MUST NOT mask 0 executed ops across passing trials,
	//    a conditional Driver phase that always discards with 0 executed ops MUST still fail stateful-vacuity,
	//    per-trial NewDriver at the same site executing 0 steps on trial #0 and >0 steps on later trials MUST pass,
	//    and per-trial dynamic MaxSteps upgrading from 0 on trial #0 to >0 with 0 executed ops MUST fail!).
	sStVacFail := newSpyTB(t, "StatefulVacFail")
	Check(sStVacFail, func(at *T) {
		p1 := at.noteDriverPhase(drvSite, 5)
		at.noteDriverStepExecuted(p1, "push")
		_ = at.noteDriverPhase("other_drv:1", 0) // distinct driver site must not increment drvSite's ordinal!
		_ = at.noteDriverPhase(drvSite, 7)       // phase #2 of drvSite with 0 executed ops!
		at.noteDriverOpIneligible("pop")
	}, WithChecks(3), WithEnv(nil))
	sStVacFail.requireFail(t, spyFailHealthStatefulVacuity, "Driver phase #2 (MaxSteps=7)")

	sStVacDiscOps := newSpyTB(t, "StatefulVacDiscardedOpsNotCounted")
	firstDrvTrial := true
	Check(sStVacDiscOps, func(at *T) {
		_ = intG.Draw(at, "x")
		p := at.noteDriverPhase(drvSite, 5)
		if firstDrvTrial {
			firstDrvTrial = false
			at.noteDriverStepExecuted(p, "push")
			at.Discard("drop-after-step")
		}
	}, WithChecks(3), WithEnv(nil))
	sStVacDiscOps.requireFail(t, spyFailHealthStatefulVacuity)

	sStVacCondDisc := newSpyTB(t, "StatefulVacConditionalAlwaysDiscards")
	Check(sStVacCondDisc, func(at *T) {
		b := testBoolGen(0.5).Draw(at, "b")
		if b {
			_ = at.noteDriverPhase(drvSite, 5)
			at.Discard("zero-eligible-below-minSteps")
		}
	}, WithChecks(4), WithEnv(nil))
	sStVacCondDisc.requireFail(t, spyFailHealthStatefulVacuity)

	sStVacPerTrialOK := newSpyTB(t, "StatefulVacPerTrialDriverZeroOnFirstTrialOK")
	perTrialCall := 0
	Check(sStVacPerTrialOK, func(at *T) {
		perTrialCall++
		_ = intG.Draw(at, "x")
		// Freshly constructed string value per trial simulating per-trial NewDriver/WithInvariant at one site.
		perTrialSite := fmt.Sprintf("per_trial_site:%d", 42)
		p := at.noteDriverPhase(perTrialSite, 5)
		if perTrialCall > 1 {
			at.noteDriverStepExecuted(p, "push")
		}
	}, WithChecks(4), WithEnv(nil))
	sStVacPerTrialOK.requirePass(t)

	sStVacDynMaxFail := newSpyTB(t, "StatefulVacDynamicMaxStepsUpgradedFromZeroFails")
	dynMaxCall := 0
	Check(sStVacDynMaxFail, func(at *T) {
		dynMaxCall++
		_ = intG.Draw(at, "x")
		maxS := 0
		if dynMaxCall > 1 {
			maxS = 6
		}
		_ = at.noteDriverPhase("dyn_max_site:1", maxS)
	}, WithChecks(3), WithEnv(nil))
	sStVacDynMaxFail.requireFail(t, spyFailHealthStatefulVacuity, "Driver phase #1 (MaxSteps=6)")

	sStVacOK := newSpyTB(t, "StatefulVacOK")
	stDrv := Check(sStVacOK, func(at *T) {
		_ = intG.Draw(at, "x")
		p := at.noteDriverPhase(drvSite, 5)
		_ = at.noteDriverPhase(drvSite, 8)
		at.noteDriverStepExecuted(p, "push")
		at.noteDriverStepExecuted(1, "push")
		at.noteDriverOpIneligible("pop")
		at.noteDriverEarlyStop()
	}, WithChecks(2), WithEnv(nil))
	sStVacOK.requirePass(t)
	if stDrv.Driver.Executed["push"] != 4 || stDrv.Driver.Ineligible["pop"] != 2 || stDrv.Driver.EarlyStops != 2 {
		t.Fatalf("DriverStats aggregation failed: stats=%+v", stDrv)
	}

	// 3. discard-exhaustion:
	//    - Exhausted with Checks == 0 -> fails with spyFailHealthDiscardExhaustion
	//    - Exact boundary max(100, 10*checks):
	//      * WithChecks(1): 100 discards passes, 101 discards fails
	//      * WithChecks(15): 150 discards passes, 151 discards fails
	//      * WithChecks(math.MaxInt): saturates without signed overflow (105 discards + finite exhaustion passes!)
	//    - Sorted filter@file:line + explicit Discard histogram
	//    - Fail > Discard when Error occurs INSIDE Filter attempt
	sExhZero := newSpyTB(t, "DiscardExhZero")
	Check(sExhZero, func(at *T) {
		_ = testBoolGen(0.5).Draw(at, "b")
		at.Discard("")
	}, WithChecks(10), WithEnv(nil))
	sExhZero.requireFail(t, spyFailHealthDiscardExhaustion, "domain exhausted with 0 passing checks")

	for _, tc := range []struct {
		checks      int
		maxAllowed  int
		shouldPass  bool
		discardRuns int
	}{
		{1, 100, true, 100},
		{1, 100, false, 101},
		{15, 150, true, 150},
		{15, 150, false, 151},
	} {
		s := newSpyTB(t, "DiscardBoundary")
		seen := 0
		Check(s, func(at *T) {
			_ = testIntGen(0, 1_000_000, 0).Draw(at, "x")
			seen++
			if seen <= tc.discardRuns {
				at.Discard("warmup")
			}
		}, WithChecks(tc.checks), WithEnv(nil))
		if tc.shouldPass {
			s.requirePass(t)
		} else {
			s.requireFail(t, spyFailHealthDiscardExhaustion, "discards exceeded limit", "discard warmup:")
		}
	}

	sOverflowCap := newSpyTB(t, "DiscardMaxIntOverflowSafe")
	stOverflow := Check(sOverflowCap, func(at *T) {
		v := testIntGen(0, 109, 0).Draw(at, "v")
		if v < 105 {
			at.Discard("most-discard")
		}
	}, WithChecks(math.MaxInt), WithEnv(nil))
	sOverflowCap.requirePass(t)
	if !stOverflow.Exhausted || stOverflow.Checks != 5 || stOverflow.Discards != 105 {
		t.Fatalf("MaxInt checks exhaustion stats=%+v", stOverflow)
	}

	sAutoDiscCap := newSpyTB(t, "DiscardAutoCap")
	alwaysReject := testIntGen(0, 1_000_000, 0).Filter(func(int64) bool { return false })
	Check(sAutoDiscCap, func(at *T) {
		b := testBoolGen(0.5).Draw(at, "b")
		if b {
			_ = alwaysReject.Draw(at, "r")
		}
		at.Discard("explicit-reason")
	}, WithChecks(5), WithEnv(nil))
	sAutoDiscCap.requireFail(t, spyFailHealthDiscardExhaustion, "filter@", "explicit-reason")

	sFailOverDisc := newSpyTB(t, "FailOverDiscardInFilter")
	Check(sFailOverDisc, func(at *T) {
		_ = Custom(func(inner *T) int64 {
			x := inner.chooseInt(0, 10, 0, choicetree.DistBiased)
			inner.Error("boom-inside-filter")
			return x
		}).Filter(func(int64) bool { return false }).Draw(at, "x")
	}, WithChecks(5), WithShrinkTrials(0), WithEnv(nil))
	sFailOverDisc.requireFail(t, spyFailProperty, "boom-inside-filter")

	// 4. flaky-replay across all 10 failure modes (including non-fatal Error followed by replay-only extra draw!).
	for mode := range 10 {
		sFlaky := newSpyTB(t, "Flaky")
		call := 0
		shrinkB := 0
		if mode >= 8 {
			shrinkB = 10
		}
		Check(sFlaky, func(at *T) {
			call++
			switch mode {
			case 0: // passes on verification replay
				_ = intG.Draw(at, "x")
				if call == 1 {
					at.Fatal("once")
				}
			case 1: // discards on verification replay
				_ = intG.Draw(at, "x")
				if call == 1 {
					at.Fatal("once")
				}
				at.Discard("gone")
			case 2: // different verdict on verification replay
				_ = intG.Draw(at, "x")
				if call == 1 {
					at.Verdict("v1")
				} else {
					at.Verdict("v2")
				}
				at.Fatal("diff")
			case 3: // unconsumed events on replay
				_ = intG.Draw(at, "x")
				if call == 1 {
					_ = intG.Draw(at, "extra")
					at.Error("err1")
				} else {
					at.Error("err1")
				}
			case 4: // contract error on replay
				_ = intG.Draw(at, "x")
				if call == 1 {
					at.Fatal("once")
				}
				runWithExecutorTB(at, func(g *T) {
					_ = intG.Draw(g, "illegal")
				})
			case 5: // PopSpan past EOF on replay
				_ = Custom(func(inner *T) int64 {
					v := inner.chooseInt(0, 10, 0, choicetree.DistBiased)
					if call == 1 {
						inner.Fatal("abort-mid-draw")
					}
					return v
				}).Draw(at, "mid")
			case 6: // primitive draw past EOF on replay
				_ = Custom(func(inner *T) int64 {
					v := inner.chooseInt(0, 10, 0, choicetree.DistBiased)
					if call == 1 {
						inner.Fatal("abort-mid-draw")
					}
					return v + inner.chooseInt(0, 10, 0, choicetree.DistBiased)
				}).Draw(at, "mid2")
			case 7: // non-fatal Error BEFORE replay-only extra draw past EOF (failedBeforeDiverge MUST NOT suppress flaky-replay!)
				_ = intG.Draw(at, "x")
				at.Error("same-non-fatal-error")
				if call == 2 {
					_ = intG.Draw(at, "extra_on_replay")
				}
			case 8: // pre-shrink flaky when shrinkBudget > 0
				_ = intG.Draw(at, "x")
				if call == 1 {
					at.Fatal("once")
				}
			default: // post-shrink flaky
				x := intG.Draw(at, "x")
				if x >= 5 && !(at.mode == modeStrictReplay && x == 5) {
					at.Verdict("same")
					at.Fatal("fail-until-post")
				}
			}
		}, WithChecks(5), WithShrinkTrials(shrinkB), WithEnv(nil))
		wantSub := ""
		switch mode {
		case 0, 8, 9:
			wantSub = "passed instead of reproducing failure"
		case 1:
			wantSub = "discarded instead of reproducing failure"
		case 2:
			wantSub = "failed with a different verdict identity"
		case 3:
			wantSub = "left unconsumed recorded events"
		case 4:
			wantSub = "hit contract error:"
		case 5, 6, 7:
			wantSub = "diverged in choice/span sequence:"
		}
		sFlaky.requireFail(t, spyFailHealthFlakyReplay, wantSub)
	}

	// 5. Coverage gates failure: isolated RequireReached failure (empty "(none)" table) AND isolated RequireCoverage failure (5/10 < 50.1%).
	sGateReached := newSpyTB(t, "CovGateReachedOnly")
	Check(sGateReached, func(at *T) {
		_ = intG.Draw(at, "x")
	}, WithChecks(10), RequireReached("missing"), WithEnv(nil))
	sGateReached.requireFail(t, spyFailCoverageGate, `RequireReached("missing")`, "(none)")

	sGatePctOnly := newSpyTB(t, "CovGatePctOnly")
	pctTrial := 0
	Check(sGatePctOnly, func(at *T) {
		x := intG.Draw(at, "x")
		pctTrial++
		at.Classify("rare", x == 9999)
		at.Classify("half", pctTrial <= 5)
	}, WithChecks(10), RequireCoverage("half", 50.1), WithEnv(nil))
	sGatePctOnly.requireFail(t, spyFailCoverageGate, `RequireCoverage("half", 50.10%): 5/10 (50.00%)`)

	// 6. Strict ASSAY_REPLAY decode error, target mismatch (all 4 TestName combinations), and divergence matrix.
	var capturedID ir.TargetID
	runReplayTarget := func(spy *spyTB, prop func(*T), tok string) Stats {
		if capturedID.EnclosingFuncHash == 0 {
			probeSpy := newSpyTB(t, "ReplayTarget")
			Check(probeSpy, func(at *T) {
				capturedID = at.env.id.targetID
				_ = intG.Draw(at, "x")
			}, WithChecks(1), WithEnv(nil))
		}
		return Check(spy, prop, mapEnv(map[string]string{"ASSAY_REPLAY": tok}))
	}
	_ = runReplayTarget(newSpyTB(t, "ReplayTarget"), func(at *T) { _ = intG.Draw(at, "x") }, "assay1:bad")

	sBadTok := newSpyTB(t, "ReplayTarget")
	stBadTok := runReplayTarget(sBadTok, func(at *T) { _ = intG.Draw(at, "x") }, "not-an-assay-token")
	sBadTok.requireFail(t, spyFailReplayDecode)
	if stBadTok.Checks != 0 || stBadTok.Discards != 0 {
		t.Fatalf("bad token replay stats=%+v", stBadTok)
	}

	tokWrongName := ir.EncodeToken(ir.Token{
		Target: ir.TargetID{EnclosingFuncHash: capturedID.EnclosingFuncHash ^ 9, TestName: "TestOther/Case+1"},
	})
	sMisName := newSpyTB(t, "ReplayTarget")
	stMis1 := runReplayTarget(sMisName, func(at *T) { _ = intG.Draw(at, "x") }, tokWrongName)
	sMisName.requireFail(t, spyFailReplayTargetMismatch, "enclosing hash", "go test -run '^TestOther$/^Case\\+1$'")
	if stMis1.Checks != 0 {
		t.Fatalf("target mismatch ran %d checks", stMis1.Checks)
	}

	// Empty recorded TestName vs non-empty current TestName with identical EnclosingFuncHash.
	tokEmptyRecordedName := ir.EncodeToken(ir.Token{
		Target: ir.TargetID{EnclosingFuncHash: capturedID.EnclosingFuncHash, TestName: ""},
	})
	sMisEmptyRec := newSpyTB(t, "ReplayTarget")
	_ = runReplayTarget(sMisEmptyRec, func(at *T) { _ = intG.Draw(at, "x") }, tokEmptyRecordedName)
	errEmptyRec := sMisEmptyRec.requireFail(t, spyFailReplayTargetMismatch, `token was recorded for test "" (current test "ReplayTarget")`)
	if strings.Contains(errEmptyRec, "!=") || strings.Contains(errEmptyRec, "go test -run") {
		t.Fatalf("empty recorded TestName with matching hash printed spurious hash diff or -run flag:\n%s", errEmptyRec)
	}

	tokSameNameWrongHash := ir.EncodeToken(ir.Token{
		Target: ir.TargetID{EnclosingFuncHash: capturedID.EnclosingFuncHash ^ 1, TestName: "ReplayTarget"},
	})
	sMisSame := newSpyTB(t, "ReplayTarget")
	_ = runReplayTarget(sMisSame, func(at *T) { _ = intG.Draw(at, "x") }, tokSameNameWrongHash)
	sMisSame.requireFail(t, spyFailReplayTargetMismatch, `(test "ReplayTarget")`, "go test -run '^ReplayTarget$'", subtestIsolationHint)

	tokEmptyNameWrongHash := ir.EncodeToken(ir.Token{
		Target: ir.TargetID{EnclosingFuncHash: 0xdeadbeef, TestName: ""},
	})
	sMisEmpty := newSpyTB(t, "")
	Check(sMisEmpty, func(at *T) { _ = intG.Draw(at, "x") }, mapEnv(map[string]string{"ASSAY_REPLAY": tokEmptyNameWrongHash}))
	errMisEmpty := sMisEmpty.requireFail(t, spyFailReplayTargetMismatch, "0x00000000deadbeef", subtestIsolationHint)
	if strings.Contains(errMisEmpty, "go test -run") {
		t.Fatalf("empty TestName target mismatch printed spurious -run flag:\n%s", errMisEmpty)
	}

	bcdB := ir.ByteRangeAlphabet('b', 'd')
	greekR := ir.CustomRuneAlphabet("αβγ") // 2-byte UTF-8 runes so len(str) != RuneCountInString(str)!
	loF32, hiF32, _ := ir.Float32RangeBounds(1, 10, 0)
	loF64, hiF64, _ := ir.Float64RangeBounds(1, 10, 0)
	minF32, _ := ir.RankToFloat32(loF32, 0)
	maxF32, _ := ir.RankToFloat32(hiF32, 0)
	belowMinF32, _ := ir.RankToFloat32(loF32-1, 0)
	aboveMaxF32, _ := ir.RankToFloat32(hiF32+1, 0)
	minF64, _ := ir.RankToFloat64(loF64, 0)
	maxF64, _ := ir.RankToFloat64(hiF64, 0)
	belowMinF64, _ := ir.RankToFloat64(loF64-1, 0)
	aboveMaxF64, _ := ir.RankToFloat64(hiF64+1, 0)

	// Closed Matrix C1: Paired valid exact inclusive lower & upper bound controls in modeStrictReplay
	// across all 7 Choice-IR primitives + chooseLen + PushSpan/PopSpan.
	validReplayBounds := []struct {
		name   string
		events []ir.Event
		prop   func(*T)
	}{
		{"span_and_bool_false", []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "b"), ir.BoolEvent(false), ir.PopSpanEvent()},
			func(at *T) {
				if testBoolGen(0.5).Draw(at, "b") {
					at.Fatal("want false")
				}
			}},
		{"span_and_bool_true", []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "b"), ir.BoolEvent(true), ir.PopSpanEvent()},
			func(at *T) {
				if !testBoolGen(0.5).Draw(at, "b") {
					at.Fatal("want true")
				}
			}},
		{"int_exact_min_and_max", []ir.Event{ir.IntEvent(-5), ir.IntEvent(10)},
			func(at *T) {
				if a, b := at.chooseInt(-5, 10, 0, choicetree.DistBiased), at.chooseInt(-5, 10, 0, choicetree.DistBiased); a != -5 || b != 10 {
					at.Fatalf("got (%d,%d)", a, b)
				}
			}},
		{"len_exact_min_and_max", []ir.Event{ir.IntEvent(2), ir.IntEvent(5)},
			func(at *T) {
				if a, b := at.chooseLen(2, 5, choicetree.LenSmall), at.chooseLen(2, 5, choicetree.LenSmall); a != 2 || b != 5 {
					at.Fatalf("got (%d,%d)", a, b)
				}
			}},
		{"uint_exact_min_and_max", []ir.Event{ir.UintEvent(5), ir.UintEvent(10)},
			func(at *T) {
				if a, b := at.chooseUint(5, 10, 5, choicetree.DistBiased), at.chooseUint(5, 10, 5, choicetree.DistBiased); a != 5 || b != 10 {
					at.Fatalf("got (%d,%d)", a, b)
				}
			}},
		{"float32_exact_min_and_max", []ir.Event{ir.Float32Event(minF32), ir.Float32Event(maxF32)},
			func(at *T) {
				if a, b := at.chooseFloat32(0, loF32, hiF32, choicetree.DistBiased), at.chooseFloat32(0, loF32, hiF32, choicetree.DistBiased); a != minF32 || b != maxF32 {
					at.Fatalf("got (%v,%v)", a, b)
				}
			}},
		{"float64_exact_min_and_max", []ir.Event{ir.Float64Event(minF64), ir.Float64Event(maxF64)},
			func(at *T) {
				if a, b := at.chooseFloat64(0, loF64, hiF64, choicetree.DistBiased), at.chooseFloat64(0, loF64, hiF64, choicetree.DistBiased); a != minF64 || b != maxF64 {
					at.Fatalf("got (%v,%v)", a, b)
				}
			}},
		{"choice_exact_positive_arms", []ir.Event{ir.ChoiceEvent(1), ir.ChoiceEvent(3)},
			func(at *T) {
				w := []uint32{0, 2, 0, 5}
				if a, b := at.chooseChoice(w, nil, false), at.chooseChoice(w, nil, false); a != 1 || b != 3 {
					at.Fatalf("got (%d,%d)", a, b)
				}
			}},
		{"bytes_exact_min_and_max_len", []ir.Event{ir.BytesEvent([]byte("bc")), ir.BytesEvent([]byte("bcdd"))},
			func(at *T) {
				a := at.chooseBytes(2, 4, choicetree.LenSmall, &bcdB)
				b := at.chooseBytes(2, 4, choicetree.LenSmall, &bcdB)
				if string(a) != "bc" || string(b) != "bcdd" {
					at.Fatalf("got (%q,%q)", a, b)
				}
			}},
		{"runes_multibyte_exact_min_and_max_runes", []ir.Event{ir.RunesEvent("αβ"), ir.RunesEvent("αβγ")},
			func(at *T) {
				a := at.chooseRunes(2, 3, choicetree.LenSmall, &greekR)
				b := at.chooseRunes(2, 3, choicetree.LenSmall, &greekR)
				if a != "αβ" || b != "αβγ" {
					at.Fatalf("got (%q,%q)", a, b)
				}
			}},
		{"rune_multibyte_valid", []ir.Event{ir.RunesEvent("γ")},
			func(at *T) {
				if r := at.chooseRune(&greekR); r != 'γ' {
					at.Fatalf("got %U", r)
				}
			}},
	}
	for _, vc := range validReplayBounds {
		tok := ir.EncodeToken(ir.Token{Target: capturedID, Events: vc.events})
		s := newSpyTB(t, "ReplayTarget")
		_ = runReplayTarget(s, vc.prop, tok)
		s.requirePass(t)
	}

	// Closed Matrix C2: Single-fault strict-replay divergence across every primitive/span bound & mid-tape exit.
	divCases := []struct {
		isPrefix bool
		events   []ir.Event
		prop     func(*T)
	}{
		// Span & EOF mismatches (PushSpan past EOF, raw primitive draw past EOF, tag mismatch, SpanKind mismatch with same tag, wrong kind, PopSpan mismatch, PopSpan past EOF)
		{false, nil, func(at *T) { _ = intG.Draw(at, "x") }},
		{false, nil, func(at *T) { _ = at.chooseBool(0.5) }},
		{false, []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "y"), ir.IntEvent(1), ir.PopSpanEvent()}, func(at *T) { _ = intG.Draw(at, "x") }},
		{false, []ir.Event{ir.PushSpanEvent(ir.SpanBranch, "x"), ir.IntEvent(1), ir.PopSpanEvent()}, func(at *T) { _ = intG.Draw(at, "x") }},
		{false, []ir.Event{ir.IntEvent(1)}, func(at *T) { _ = intG.Draw(at, "x") }},
		{false, []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "x"), ir.IntEvent(1), ir.IntEvent(2), ir.PopSpanEvent()}, func(at *T) { _ = intG.Draw(at, "x") }},
		{true, []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "x"), ir.IntEvent(1)}, func(at *T) {
			// In verifyFlakyReplay (no continuation), PopSpan past EOF must diverge; in ASSAY_REPLAY, complete token requires balanced spans,
			// so test primitive draw past EOF on complete token and mid-tape premature exits below.
			at.Discard("early")
		}},
		{false, []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "x"), ir.BoolEvent(true), ir.PopSpanEvent()}, func(at *T) { _ = intG.Draw(at, "x") }},
		// Premature return & Discard at pos == 0, 0 < pos < len, and pos == len (complete token)
		{false, []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "x"), ir.IntEvent(1), ir.PopSpanEvent()}, func(*T) {}},
		{false, []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "x"), ir.IntEvent(1), ir.PopSpanEvent()}, func(at *T) {
			_ = intG.Draw(at, "x")
			at.Discard("not-allowed")
		}},
		{true, []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "x"), ir.IntEvent(1)}, func(*T) {}},
		{true, []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "x"), ir.IntEvent(1), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanDraw, "y"), ir.IntEvent(2),
		}, func(at *T) {
			_ = intG.Draw(at, "x")
			at.Discard("mid-prefix")
		}},
		{false, []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "x"), ir.IntEvent(1), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanDraw, "y"), ir.IntEvent(2), ir.PopSpanEvent(),
		}, func(at *T) {
			_ = intG.Draw(at, "x")
		}},
		{true, []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "x"), ir.IntEvent(1), ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanDraw, "y"), ir.IntEvent(2),
		}, func(at *T) {
			_ = intG.Draw(at, "x")
		}},
		// Int: minV-1 and maxV+1
		{false, []ir.Event{ir.IntEvent(-6)}, func(at *T) { _ = at.chooseInt(-5, 10, 0, choicetree.DistBiased) }},
		{false, []ir.Event{ir.IntEvent(11)}, func(at *T) { _ = at.chooseInt(-5, 10, 0, choicetree.DistBiased) }},
		// Len: minLen-1 and maxLen+1
		{false, []ir.Event{ir.IntEvent(1)}, func(at *T) { _ = at.chooseLen(2, 5, choicetree.LenSmall) }},
		{false, []ir.Event{ir.IntEvent(6)}, func(at *T) { _ = at.chooseLen(2, 5, choicetree.LenSmall) }},
		// Uint: minV-1 and maxV+1
		{false, []ir.Event{ir.UintEvent(4)}, func(at *T) { _ = at.chooseUint(5, 10, 5, choicetree.DistBiased) }},
		{false, []ir.Event{ir.UintEvent(11)}, func(at *T) { _ = at.chooseUint(5, 10, 5, choicetree.DistBiased) }},
		// Float32: minRank-1, maxRank+1, -0.0 below +1.0, +Inf
		{false, []ir.Event{ir.Float32Event(belowMinF32)}, func(at *T) { _ = at.chooseFloat32(0, loF32, hiF32, choicetree.DistBiased) }},
		{false, []ir.Event{ir.Float32Event(aboveMaxF32)}, func(at *T) { _ = at.chooseFloat32(0, loF32, hiF32, choicetree.DistBiased) }},
		// Float64: minRank-1, maxRank+1, +Inf
		{false, []ir.Event{ir.Float64Event(belowMinF64)}, func(at *T) { _ = at.chooseFloat64(0, loF64, hiF64, choicetree.DistBiased) }},
		{false, []ir.Event{ir.Float64Event(aboveMaxF64)}, func(at *T) { _ = at.chooseFloat64(0, loF64, hiF64, choicetree.DistBiased) }},
		{false, []ir.Event{ir.Float64Event(math.Inf(1))}, func(at *T) { _ = at.chooseFloat64(0, loF64, hiF64, choicetree.DistBiased) }},
		// Choice: zero-weight arm (0, 2) and exact out-of-range arm == len(weights) (4)
		{false, []ir.Event{ir.ChoiceEvent(0)}, func(at *T) { _ = at.chooseChoice([]uint32{0, 2, 0, 5}, nil, false) }},
		{false, []ir.Event{ir.ChoiceEvent(2)}, func(at *T) { _ = at.chooseChoice([]uint32{0, 2, 0, 5}, nil, false) }},
		{false, []ir.Event{ir.ChoiceEvent(4)}, func(at *T) { _ = at.chooseChoice([]uint32{0, 2, 0, 5}, nil, false) }},
		// Bytes: minBytes-1, maxBytes+1, out-of-alphabet low ('a') & high ('e')
		{false, []ir.Event{ir.BytesEvent([]byte("b"))}, func(at *T) { _ = at.chooseBytes(2, 4, choicetree.LenSmall, &bcdB) }},
		{false, []ir.Event{ir.BytesEvent([]byte("bcddb"))}, func(at *T) { _ = at.chooseBytes(2, 4, choicetree.LenSmall, &bcdB) }},
		{false, []ir.Event{ir.BytesEvent([]byte("ab"))}, func(at *T) { _ = at.chooseBytes(2, 4, choicetree.LenSmall, &bcdB) }},
		{false, []ir.Event{ir.BytesEvent([]byte("be"))}, func(at *T) { _ = at.chooseBytes(2, 4, choicetree.LenSmall, &bcdB) }},
		// Runes: minRunes-1, maxRunes+1, out-of-alphabet rune
		{false, []ir.Event{ir.RunesEvent("α")}, func(at *T) { _ = at.chooseRunes(2, 3, choicetree.LenSmall, &greekR) }},
		{false, []ir.Event{ir.RunesEvent("αβγα")}, func(at *T) { _ = at.chooseRunes(2, 3, choicetree.LenSmall, &greekR) }},
		{false, []ir.Event{ir.RunesEvent("αω")}, func(at *T) { _ = at.chooseRunes(2, 3, choicetree.LenSmall, &greekR) }},
		// Rune: empty "", multi-rune "αβ", out-of-alphabet "ω"
		{false, []ir.Event{ir.RunesEvent("")}, func(at *T) { _ = at.chooseRune(nil) }},
		{false, []ir.Event{ir.RunesEvent("αβ")}, func(at *T) { _ = at.chooseRune(&greekR) }},
		{false, []ir.Event{ir.RunesEvent("ω")}, func(at *T) { _ = at.chooseRune(&greekR) }},
	}
	for _, tc := range divCases {
		tok := ir.EncodeToken(ir.Token{
			IsPrefix: tc.isPrefix,
			Target:   capturedID,
			Events:   tc.events,
		})
		s := newSpyTB(t, "ReplayTarget")
		_ = runReplayTarget(s, tc.prop, tok)
		s.requireFail(t, spyFailReplayDivergence, subtestIsolationHint)
	}

	// Premature failure/return BEFORE EOF (with zero draw/span mismatch) reports the failure directly,
	// whereas an actual draw/span mismatch AFTER non-fatal Error MUST report ASSAY_REPLAY divergence + subtestIsolationHint!
	tokEarlyFail := ir.EncodeToken(ir.Token{
		IsPrefix: false,
		Target:   capturedID,
		Events:   []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "x"), ir.IntEvent(5), ir.PopSpanEvent()},
	})
	sPrior := newSpyTB(t, "ReplayTarget")
	_ = runReplayTarget(sPrior, func(at *T) {
		at.Error("real-bug-before-eof")
	}, tokEarlyFail)
	sPrior.requireFail(t, spyFailProperty, "real-bug-before-eof")

	sMismatchSpanKind := newSpyTB(t, "ReplayTarget")
	_ = runReplayTarget(sMismatchSpanKind, func(at *T) {
		_ = intG.Draw(at, "x")
	}, ir.EncodeToken(ir.Token{
		Target: capturedID,
		Events: []ir.Event{ir.PushSpanEvent(ir.SpanBranch, "x"), ir.IntEvent(5), ir.PopSpanEvent()},
	}))
	sMismatchSpanKind.requireFail(t, spyFailReplayDivergence, `recorded PushSpan(SpanBranch, "x")`, subtestIsolationHint)

	sMismatchAfterErr := newSpyTB(t, "ReplayTarget")
	_ = runReplayTarget(sMismatchAfterErr, func(at *T) {
		at.Error("non-fatal-before-mismatch")
		_ = testBoolGen(0.5).Draw(at, "wrong")
	}, tokEarlyFail)
	sMismatchAfterErr.requireFail(t, spyFailReplayDivergence, subtestIsolationHint)

	sRepContract := newSpyTB(t, "ReplayTarget")
	_ = runReplayTarget(sRepContract, func(at *T) {
		runWithExecutorTB(at, func(g *T) {
			_ = intG.Draw(g, "x")
		})
	}, tokEarlyFail)
	sRepContract.requireFail(t, spyFailContract, "Draw is forbidden")

	// Closed Matrix D: Stats invariants (Checks, Labels, Targets, Driver, Seed) preserved across
	// every Check exit path (normal pass, early exhaustion, property failure, discardCap, contractErr,
	// HealthChecks, and coverage gates).
	exitCases := []struct {
		name     string
		wantKind spyFailKind
		run      func(s *spyTB) Stats
	}{
		{
			name:     "discard_cap_preserves_prior_stats",
			wantKind: spyFailHealthDiscardExhaustion,
			run: func(s *spyTB) Stats {
				n := 0
				return Check(s, func(at *T) {
					n++
					_ = testIntGen(0, 1000, 0).Draw(at, "x")
					if n == 1 {
						at.Event("ok")
						at.Target("peak", 42.5)
						return
					}
					at.Discard("after-first")
				}, WithChecks(2), WithSeed(77), WithEnv(nil))
			},
		},
		{
			name:     "contract_err_preserves_prior_stats",
			wantKind: spyFailContract,
			run: func(s *spyTB) Stats {
				n := 0
				return Check(s, func(at *T) {
					n++
					_ = testIntGen(0, 1000, 0).Draw(at, "x")
					if n == 1 {
						at.Event("ok")
						at.Target("peak", 88.0)
						return
					}
					runWithExecutorTB(at, func(g *T) { g.Discard("illegal") })
				}, WithChecks(5), WithSeed(77), WithEnv(nil))
			},
		},
		{
			name:     "coverage_gate_preserves_prior_stats",
			wantKind: spyFailCoverageGate,
			run: func(s *spyTB) Stats {
				return Check(s, func(at *T) {
					_ = testIntGen(0, 10, 0).Draw(at, "x")
					at.Event("ok")
					at.Target("peak", 19.0)
				}, WithChecks(2), WithSeed(77), RequireReached("missing"), WithEnv(nil))
			},
		},
	}
	for _, ec := range exitCases {
		s := newSpyTB(t, "ExitMatrix_"+ec.name)
		st := ec.run(s)
		s.requireFail(t, ec.wantKind)
		if st.Seed != 77 || st.Checks < 1 || st.Labels["ok"] != st.Checks || st.Targets["peak"] <= 0 {
			t.Fatalf("%s dropped Stats fields on exit: %+v", ec.name, st)
		}
	}
}

type nonExitingTB struct {
	*spyTB
}

func (n nonExitingTB) Fatal(args ...any) {
	n.recordError("fatal", strings.TrimSuffix(fmt.Sprintln(args...), "\n"))
}
func (n nonExitingTB) Fatalf(format string, args ...any) {
	n.recordError("fatal", strings.TrimSuffix(fmt.Sprintf(format, args...), "\n"))
}
func (n nonExitingTB) FailNow() { n.recordError("failnow", "") }

// TestTLifecycleAndGoroutinePhaseMatrix verifies the closed Matrix B over
// {*T phases: active trial goroutine, active child goroutine, active standalone Goexiting TB,
//
//	active standalone non-Goexiting TB, OnFailure durably-joined worker goroutine (in synctest),
//	post-completion leaked *T, zero-value &T{}} x
//
// {read-only inspection, Helper() caller-site attribution, TempDir failure, exiting Fatal/Discard,
//
//	and all 18 requireActive-guarded operations}.
func TestTLifecycleAndGoroutinePhaseMatrix(t *testing.T) {
	// 1. Custom non-Goexiting TB: standalone Draw, Discard, Fatal, Fatalf, and FailNow
	//    must preserve Helper() attribution, short-circuit Draw before evaluating g.draw,
	//    and flush OnFailure chronologically after fn returns.
	neSpy := newSpyTB(t, "NonExitingStandalone")
	neTB := nonExitingTB{spyTB: neSpy}
	drawBodyCalled := false
	forbiddenGen := Custom(func(*T) int {
		drawBodyCalled = true
		return 77
	})
	var gotVal int
	runWithExecutorTB(neTB, func(br *T) {
		br.OnFailure(func() string { return "ne-diag" })
		gotVal = forbiddenGen.Draw(br, "x")
		br.Discard("ne-discard")
		br.Fatal("ne-fatal")
		br.Fatalf("ne-fatalf-%d", 1)
		br.FailNow()
	})
	neSpy.requireCallerSitesExternal(t)
	if drawBodyCalled || gotVal != 0 || !neSpy.Failed() || len(neSpy.errors) != 4 || !strings.Contains(neSpy.joinedLogs(), "ne-diag") {
		t.Fatalf("non-exiting standalone TB failed: drawCalled=%v gotVal=%d errors=%v logs=%q",
			drawBodyCalled, gotVal, neSpy.errors, neSpy.joinedLogs())
	}

	// Verify caller-site attribution across standalone bridge, MakeFuzz, and Check flaky-replay.
	bridgeSpy := newSpyTB(t, "CallerSiteBridge")
	sDiscBridge := newSpyTB(t, "CallerSiteDiscard")
	sDrawBridge := newSpyTB(t, "CallerSiteDraw")
	done := make(chan struct{})
	go func() {
		defer close(done)
		runWithExecutorTB(sDiscBridge, func(br *T) { br.Discard("no") })
	}()
	<-done
	done2 := make(chan struct{})
	go func() {
		defer close(done2)
		runWithExecutorTB(sDrawBridge, func(br *T) { _ = testIntGen(1, 2, 1).Draw(br, "x") })
	}()
	<-done2
	runWithExecutorTB(bridgeSpy, func(br *T) {
		br.Log("hello")
		br.Logf("hello %d", 2)
		br.Error("err1")
		br.Errorf("err%d", 2)
		br.Fail()
	})
	bridgeSpy.requireCallerSitesExternal(t)
	sDiscBridge.requireFail(t, spyFailContract, "Discard is forbidden")
	sDrawBridge.requireFail(t, spyFailContract, "Draw is forbidden")

	fuzzSpy := newSpyTB(t, "CallerSiteFuzz")
	runMakeFuzzTarget(fuzzSpy, func(at *T) {
		at.Fatal("fuzz-boom")
	}, []byte{1, 2, 3})
	fuzzSpy.requireFail(t, spyFailMakeFuzz, "at assay_faults_test.go:", "fuzz-boom")

	// 2. Child goroutine TempDir() failure MUST NOT unwind the child goroutine via runtime.Goexit(),
	//    while failing the trial with a non-shrinkable contract error.
	spyChildTemp := newSpyTB(t, "ChildTempDirFail")
	spyChildTemp.failTempDir = true
	childReturnedNormally := false
	Check(spyChildTemp, func(at *T) {
		ch := make(chan string, 1)
		go func() {
			dir := at.TempDir()
			childReturnedNormally = true
			ch <- dir
		}()
		if gotDir := <-ch; gotDir != "" {
			at.Errorf("expected empty dir on failed child TempDir(), got %q", gotDir)
		}
	}, WithChecks(5), WithEnv(nil))
	spyChildTemp.requireFail(t, spyFailContract, "TempDir creation failed")
	if !childReturnedNormally {
		t.Fatalf("child goroutine TempDir() failure unwound child goroutine instead of returning cleanly")
	}

	// 3. Child goroutine calling Discard() MUST NOT set trial-goroutine stepIntentionalExit
	//    or mask a subsequent unexpected runtime.Goexit() on the trial goroutine
	//    (UnexpectedGoexit > Discard under REQ-run-trial-lifecycle).
	spyChildDiscGoexit := newSpyTB(t, "ChildDiscardPlusTrialGoexit")
	Check(spyChildDiscGoexit, func(at *T) {
		_ = testIntGen(0, 5, 0).Draw(at, "x")
		childDone := make(chan struct{})
		go func() {
			defer close(childDone)
			at.Discard("child-discard")
		}()
		<-childDone
		runtime.Goexit()
	}, WithChecks(5), WithShrinkTrials(0), WithEnv(nil))
	spyChildDiscGoexit.requireFail(t, spyFailProperty, "unexpected runtime.Goexit()")

	// 4. Deep (>40 frames) stack walk in onTrialGoroutine() works accurately on both
	//    the trial goroutine and a child goroutine.
	var deepWalk func(at *T, depth int) bool
	deepWalk = func(at *T, depth int) bool {
		if depth <= 0 {
			return at.onTrialGoroutine()
		}
		// Prevent tail-call elision across recursion frames.
		res := deepWalk(at, depth-1)
		runtime.KeepAlive(depth)
		return res
	}
	spyDeep := newSpyTB(t, "DeepGoroutineIdentity")
	Check(spyDeep, func(at *T) {
		_ = testBoolGen(0.5).Draw(at, "b")
		if !deepWalk(at, 45) {
			at.Fatalf("deepWalk on trial goroutine returned false")
		}
		ch := make(chan bool, 1)
		go func() {
			ch <- deepWalk(at, 45)
		}()
		if <-ch {
			at.Fatalf("deepWalk on child goroutine returned true")
		}
	}, WithChecks(2), WithEnv(nil))
	spyDeep.requirePass(t)

	// 5. OnFailure callbacks executing runtime.Goexit() / at.Fatal / at.Discard / st.Fatal
	//    must remain isolated in a durably-joined goroutine (including inside testing/synctest.Test)
	//    without aborting Check, MakeFuzz, ASSAY_REPLAY, or runWithExecutorTB or leaking st.active!
	synctest.Test(t, func(st *testing.T) {
		spyOF := newSpyTB(st, "TestOnFailureGoexitIsolation")
		Check(spyOF, func(at *T) {
			x := testIntGen(0, 20, 0).Draw(at, "x")
			at.OnFailure(func() string {
				at.Fatal("fatal-inside-onfailure")
				return "unreachable"
			})
			at.OnFailure(func() string {
				at.Discard("discard-inside-onfailure")
				return "unreachable"
			})
			at.OnFailure(func() string {
				runtime.Goexit()
				return "unreachable"
			})
			at.OnFailure(func() string {
				return "surviving-final-diag"
			})
			if x >= 5 {
				at.Errorf("boom-x=%d", x)
			}
		}, WithChecks(20), WithSeed(3), WithEnv(nil))
		msgOF := spyOF.requireFail(st, spyFailProperty,
			"boom-x=5",
			"panic: assay: Fatal called on inactive *T",
			"panic: assay: Discard called on inactive *T",
			"on-failure callback exited via runtime.Goexit()",
			"surviving-final-diag",
			"ASSAY_REPLAY=",
		)
		tokOF, ok := extractReplayToken(msgOF)
		if !ok {
			st.Fatalf("missing replay token after OnFailure Goexit: %s", msgOF)
		}
		spyOFRep := newSpyTB(st, "TestOnFailureGoexitIsolation")
		Check(spyOFRep, func(at *T) {
			_ = testIntGen(0, 20, 0).Draw(at, "x")
			at.OnFailure(func() string { runtime.Goexit(); return "" })
			at.OnFailure(func() string { _ = testIntGen(1, 2, 1).Draw(at, "late"); return "" })
			at.OnFailure(func() string { return "replay-second-diag" })
			at.Error("replay-boom")
		}, mapEnv(map[string]string{"ASSAY_REPLAY": tokOF}))
		spyOFRep.requireFail(st, spyFailProperty,
			"replay-boom",
			"on-failure callback exited via runtime.Goexit()",
			"panic: assay: Draw called on inactive *T",
			"replay-second-diag",
		)
	})

	fuzzOFSpy := newSpyTB(t, "FuzzOnFailureGoexit")
	runMakeFuzzTarget(fuzzOFSpy, func(at *T) {
		at.OnFailure(func() string { runtime.Goexit(); return "" })
		at.OnFailure(func() string { _ = testIntGen(1, 2, 1).Draw(at, "late_fuzz"); return "" })
		at.OnFailure(func() string { return "fuzz-after-goexit" })
		at.Error("fuzz-err")
	}, []byte{1})
	fuzzOFSpy.requireFail(t, spyFailMakeFuzz,
		"fuzz-err",
		"on-failure callback exited via runtime.Goexit()",
		"panic: assay: Draw called on inactive *T",
		"fuzz-after-goexit",
	)

	stBridgeOF := newSpyTB(t, "StandaloneOnFailureGoexit")
	var capturedSt *T
	runWithExecutorTB(stBridgeOF, func(br *T) {
		capturedSt = br
		br.Error("initial-standalone-err")
		br.OnFailure(func() string { runtime.Goexit(); return "" })
		br.OnFailure(func() string { br.Fatal("cb-fatal"); return "" })
		br.OnFailure(func() string { return "standalone-final-diag" })
	})
	stBridgeOF.requireCallerSitesExternal(t)
	if capturedSt == nil || capturedSt.active.Load() ||
		!strings.Contains(stBridgeOF.joinedLogs(), "on-failure callback exited via runtime.Goexit()") ||
		!strings.Contains(stBridgeOF.joinedLogs(), "panic: assay: Fatal called on inactive *T") ||
		!strings.Contains(stBridgeOF.joinedLogs(), "standalone-final-diag") {
		t.Fatalf("standalone OnFailure Goexit leaked active=%v or dropped diag: logs=%q errors=%v",
			capturedSt.active.Load(), stBridgeOF.joinedLogs(), stBridgeOF.errors)
	}

	// Exhaustive inactive *T panic enforcement across zero-value &T{}, leaked post-Check *T,
	// and leaked post-runWithExecutorTB standalone *T (preventing silent unfailed runtime.Goexit(),
	// dropped errors/cleanups, or post-finalization Draw mutations).
	var leakedTrialT *T
	spyLeak := newSpyTB(t, "LeakCapture")
	Check(spyLeak, func(at *T) {
		leakedTrialT = at
		_ = testBoolGen(0.5).Draw(at, "b")
	}, WithChecks(1), WithEnv(nil))
	spyLeak.requirePass(t)

	for idx, deadT := range []*T{&T{}, leakedTrialT, capturedSt} {
		// Read-only inspection methods remain safe and total on inactive *T:
		_ = deadT.Name()
		_ = deadT.Failed()
		deadT.Helper()
		w := deadT.Output()
		if !deadT.standalone && deadT.Context().Err() == nil {
			t.Fatalf("inactive *T #%d Context() returned uncancelled context", idx)
		}
		_ = deadT.Context()

		inactiveOps := []struct {
			wantOp string
			fn     func()
		}{
			{"Draw", func() { _ = testIntGen(0, 5, 0).Draw(deadT, "x") }},
			{"TempDir", func() { _ = deadT.TempDir() }},
			{"Cleanup", func() { deadT.Cleanup(func() {}) }},
			{"Output.Write", func() { _, _ = w.Write([]byte("x")) }},
			{"Log", func() { deadT.Log("x") }},
			{"Logf", func() { deadT.Logf("%s", "x") }},
			{"Error", func() { deadT.Error("x") }},
			{"Errorf", func() { deadT.Errorf("%s", "x") }},
			{"Fail", func() { deadT.Fail() }},
			{"Fatal", func() { deadT.Fatal("x") }},
			{"Fatalf", func() { deadT.Fatalf("%s", "x") }},
			{"FailNow", func() { deadT.FailNow() }},
			{"Discard", func() { deadT.Discard("x") }},
			{"Verdict", func() { deadT.Verdict("v") }},
			{"Classify", func() { deadT.Classify("c", true) }},
			{"Classify", func() { deadT.Event("e") }},
			{"Target", func() { deadT.Target("tg", 1.0) }},
			{"OnFailure", func() { deadT.OnFailure(func() string { return "" }) }},
			{"FlushRepro", func() { deadT.FlushRepro() }},
		}
		for _, op := range inactiveOps {
			assertPanics(t, fmt.Sprintf("inactive #%d %s", idx, op.wantOp), op.fn, op.wantOp+" called on inactive *T")
		}
	}
}

func TestGeneratorAndOptionPanicPreconditionMatrix(t *testing.T) {
	intG := Int[int]()
	var nilIntGen *Gen[int]

	// 1. Option constructor panics.
	assertPanics(t, "ByteAlphabet nil", func() { _ = ByteAlphabet(nil) }, "ByteAlphabet requires non-empty")
	assertPanics(t, "ByteAlphabet empty", func() { _ = ByteAlphabet([]byte{}) }, "ByteAlphabet requires non-empty")
	assertPanics(t, "ByteRange lo > hi", func() { _ = ByteRange('z', 'a') }, "ByteRange requires lo <= hi")
	assertPanics(t, "Alphabet empty", func() { _ = Alphabet("") }, "Alphabet requires non-empty valid UTF-8")
	assertPanics(t, "Alphabet invalid UTF-8", func() { _ = Alphabet("ab\xffcd") }, "Alphabet requires non-empty valid UTF-8")
	assertPanics(t, "RuneTable empty", func() { _ = RuneTable() }, "RuneTable requires at least one RangeTable")
	assertPanics(t, "RuneTable nil entry", func() { _ = RuneTable(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 'a', Hi: 'b', Stride: 1}}}, nil) }, "RuneTable received nil RangeTable")
	assertPanics(t, "RuneTable R16 Stride 0", func() { _ = RuneTable(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 'a', Hi: 'b', Stride: 0}}}) }, "Range16 with Stride == 0")
	assertPanics(t, "RuneTable R32 Stride 0", func() {
		_ = RuneTable(&unicode.RangeTable{R32: []unicode.Range32{{Lo: 0x10000, Hi: 0x10005, Stride: 0}}})
	}, "Range32 with Stride == 0")
	assertPanics(t, "RuneTable surrogate-only", func() {
		_ = RuneTable(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 0xD800, Hi: 0xDFFF, Stride: 1}}})
	}, "assay: RuneTable produced empty legal scalar union")
	assertPanics(t, "RuneTable 0xDFFF upper surrogate singleton", func() {
		_ = RuneTable(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 0xDFFF, Hi: 0xDFFF, Stride: 1}}})
	}, "assay: RuneTable produced empty legal scalar union")
	assertPanics(t, "RuneTable surrogate stride skip", func() {
		_ = RuneTable(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 0xD800, Hi: 0xE000, Stride: 0x801}}})
	}, "empty legal scalar union")
	assertPanics(t, "RuneTable >MaxRune only", func() {
		_ = RuneTable(&unicode.RangeTable{R32: []unicode.Range32{{Lo: 0x110000, Hi: 0x110005, Stride: 1}}})
	}, "empty legal scalar union")
	assertPanics(t, "RuneTable stride jumps past MaxRune inside Hi", func() {
		_ = RuneTable(&unicode.RangeTable{R32: []unicode.Range32{{Lo: 0xD800, Hi: 0x120000, Stride: 0x110000}}})
	}, "empty legal scalar union")
	assertPanics(t, "RuneTable Lo>Hi only", func() { _ = RuneTable(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 20, Hi: 10, Stride: 1}}}) }, "empty legal scalar union")

	// Positive boundary controls on RuneTable: Lo==Hi singleton, 0xD7FF..0xD800, 0xDFFF..0xE000, stride crossing 0xD800..0xE000, and 0x10FFFF!
	_ = RuneTable(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 'x', Hi: 'x', Stride: 1}}})
	_ = RuneTable(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 0xD7FF, Hi: 0xD800, Stride: 1}}})
	_ = RuneTable(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 0xDFFF, Hi: 0xE000, Stride: 1}}})
	_ = RuneTable(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 0xE000, Hi: 0xE000, Stride: 1}}})
	_ = RuneTable(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 0xD800, Hi: 0xE000, Stride: 0x800}}})
	_ = RuneTable(&unicode.RangeTable{R32: []unicode.Range32{{Lo: 0x10FFFF, Hi: 0x110005, Stride: 1}}})

	// 2. Nil option elements across every option-accepting generator constructor.
	assertPanics(t, "Int nil opt", func() { _ = Int[int](nil) }, "Int received nil IntOption")
	assertPanics(t, "Range nil opt", func() { _ = Range(0, 10, nil) }, "Range received nil IntOption")
	assertPanics(t, "Float nil opt", func() { _ = Float[float64](nil) }, "Float received nil FloatOption")
	assertPanics(t, "FloatRange nil opt", func() { _ = FloatRange(0.0, 1.0, nil) }, "FloatRange received nil FloatRangeOption")
	assertPanics(t, "Bytes nil opt", func() { _ = Bytes(0, 4, nil) }, "Bytes received nil BytesOption")
	assertPanics(t, "String nil opt", func() { _ = String(0, 4, nil) }, "String received nil StringOption")
	assertPanics(t, "Rune nil opt", func() { _ = Rune(nil) }, "Rune received nil RuneOption")
	assertPanics(t, "Slice nil opt", func() { _ = Slice(intG, 0, 4, nil) }, "Slice received nil LenOption")
	assertPanics(t, "DepSlice nil opt", func() { _ = DepSlice(func(*T, []int) int { return 0 }, 0, 4, nil) }, "DepSlice received nil LenOption")
	assertPanics(t, "UniqueSlice nil opt", func() { _ = UniqueSlice(intG, 0, 4, nil) }, "UniqueSlice received nil LenOption")
	assertPanics(t, "UniqueSliceBy nil opt", func() { _ = UniqueSliceBy(intG, 0, 4, func(v int) int { return v }, nil) }, "UniqueSliceBy received nil LenOption")
	assertPanics(t, "MapOf nil opt", func() { _ = MapOf(intG, intG, 0, 4, nil) }, "MapOf received nil LenOption")
	assertPanics(t, "Subslice nil opt", func() { _ = Subslice([]int{1, 2}, 0, 2, nil) }, "Subslice received nil LenOption")

	// 3. Chance, Range, ShrinkTo (cross-type signed/unsigned & every-supplied-target validation), Fraction.Index, FloatRange.
	assertPanics(t, "Chance NaN", func() { _ = Chance(math.NaN()) }, "Chance requires 0 <= p <= 1")
	assertPanics(t, "Chance < 0", func() { _ = Chance(-0.0001) }, "Chance requires 0 <= p <= 1")
	assertPanics(t, "Chance > 1", func() { _ = Chance(1.0001) }, "Chance requires 0 <= p <= 1")
	assertPanics(t, "Range min > max signed", func() { _ = Range(5, 4) }, "Range requires min <= max")
	assertPanics(t, "Range min > max unsigned", func() { _ = Range[uint](5, 4) }, "Range requires min <= max")
	assertPanics(t, "Int8 ShrinkTo 128", func() { _ = Int[int8](ShrinkTo(128)) }, "assay: Int ShrinkTo target outside [min, max]")
	assertPanics(t, "Int8 ShrinkTo -129", func() { _ = Int[int8](ShrinkTo(-129)) }, "assay: Int ShrinkTo target outside [min, max]")
	assertPanics(t, "Int64 ShrinkTo MaxUint64", func() { _ = Int[int64](ShrinkTo(uint64(math.MaxUint64))) }, "assay: Int ShrinkTo target outside [min, max]")
	assertPanics(t, "Int64 ShrinkTo MaxInt64+1", func() { _ = Int[int64](ShrinkTo(uint64(math.MaxInt64) + 1)) }, "assay: Int ShrinkTo target outside [min, max]")
	assertPanics(t, "Uint64 ShrinkTo -1", func() { _ = Int[uint64](ShrinkTo(-1)) }, "assay: Int ShrinkTo target outside [min, max]")
	assertPanics(t, "Range unsigned ShrinkTo < min", func() { _ = Range[uint32](10, 20, ShrinkTo(uint32(9))) }, "assay: Range ShrinkTo target outside [min, max]")
	assertPanics(t, "Range unsigned ShrinkTo > max", func() { _ = Range[uint32](10, 20, ShrinkTo(uint32(21))) }, "assay: Range ShrinkTo target outside [min, max]")
	assertPanics(t, "Range early invalid ShrinkTo before valid ShrinkTo", func() {
		_ = Range(0, 10, ShrinkTo(11), ShrinkTo(5))
	}, "assay: Range ShrinkTo target outside [min, max]")

	// Positive boundary controls on ShrinkTo across 0, 1, exact min/max, MinInt64, and MaxInt64.
	_ = Range[uint](0, 10, ShrinkTo(uint(0)))
	_ = Range[uint](0, 10, ShrinkTo(uint(1)))
	_ = Int[int64](ShrinkTo(int64(math.MaxInt64)))
	_ = Int[int64](ShrinkTo(int64(math.MinInt64)))
	_ = Range(10, 20, ShrinkTo(10))
	_ = Range(10, 20, ShrinkTo(20))
	_ = Range[uint32](10, 20, ShrinkTo(uint32(10)))
	_ = Range[uint32](10, 20, ShrinkTo(uint32(20)))

	assertPanics(t, "Fraction.Index(0)", func() { _ = Fraction(0).Index(0) }, "Fraction.Index requires n > 0")
	assertPanics(t, "Fraction.Index(-3)", func() { _ = Fraction(10).Index(-3) }, "Fraction.Index requires n > 0")

	negZero64 := math.Copysign(0, -1)
	negZero32 := float32(negZero64)
	assertPanics(t, "FloatRange64 NaN min", func() { _ = FloatRange(math.NaN(), 1.0) }, "FloatRange requires finite ordered")
	assertPanics(t, "FloatRange64 +Inf max", func() { _ = FloatRange(0.0, math.Inf(1)) }, "FloatRange requires finite ordered")
	assertPanics(t, "FloatRange64 -Inf min", func() { _ = FloatRange(math.Inf(-1), 0.0) }, "FloatRange requires finite ordered")
	assertPanics(t, "FloatRange64 +0.0 > -0.0", func() { _ = FloatRange(0.0, negZero64) }, "FloatRange requires finite ordered")
	assertPanics(t, "FloatRange32 +0.0 > -0.0", func() { _ = FloatRange(float32(0.0), negZero32) }, "FloatRange requires finite ordered")
	assertPanics(t, "FloatRange64 subnormal-only without WithSubnormal", func() {
		_ = FloatRange(math.SmallestNonzeroFloat64, math.Float64frombits(10))
	}, "FloatRange requires finite ordered")
	assertPanics(t, "FloatRange32 subnormal-only without WithSubnormal", func() {
		_ = FloatRange(float32(math.SmallestNonzeroFloat32), math.Float32frombits(10))
	}, "FloatRange requires finite ordered")

	// 4. Bytes, String, Collection, and Composition constructor panics.
	assertPanics(t, "Bytes min < 0", func() { _ = Bytes(-1, 2) }, "Bytes requires 0 <= minBytes <= maxBytes")
	assertPanics(t, "Bytes max < min", func() { _ = Bytes(3, 2) }, "Bytes requires 0 <= minBytes <= maxBytes")
	assertPanics(t, "String min < 0", func() { _ = String(-1, 2) }, "String requires 0 <= minRunes <= maxRunes")
	assertPanics(t, "String max < min", func() { _ = String(3, 2) }, "String requires 0 <= minRunes <= maxRunes")

	assertPanics(t, "Slice nil elem", func() { _ = Slice(nilIntGen, 0, 2) }, "Slice requires non-nil element *Gen")
	assertPanics(t, "Slice min < 0", func() { _ = Slice(intG, -1, 2) }, "Slice requires 0 <= min <= max")
	assertPanics(t, "Slice max < min", func() { _ = Slice(intG, 3, 2) }, "Slice requires 0 <= min <= max")

	assertPanics(t, "DepSlice nil fn", func() { _ = DepSlice[int](nil, 0, 2) }, "DepSlice requires non-nil element callback")
	assertPanics(t, "DepSlice min < 0", func() { _ = DepSlice(func(*T, []int) int { return 0 }, -1, 2) }, "DepSlice requires 0 <= min <= max")
	assertPanics(t, "DepSlice max < min", func() { _ = DepSlice(func(*T, []int) int { return 0 }, 3, 2) }, "DepSlice requires 0 <= min <= max")

	assertPanics(t, "UniqueSlice nil elem", func() { _ = UniqueSlice(nilIntGen, 0, 2) }, "UniqueSlice requires non-nil element *Gen")
	assertPanics(t, "UniqueSlice min < 0", func() { _ = UniqueSlice(intG, -1, 2) }, "UniqueSlice requires 0 <= min <= max")
	assertPanics(t, "UniqueSlice max < min", func() { _ = UniqueSlice(intG, 3, 2) }, "UniqueSlice requires 0 <= min <= max")

	assertPanics(t, "UniqueSliceBy nil keyFn", func() { _ = UniqueSliceBy[int, int](intG, 0, 2, nil) }, "UniqueSliceBy requires non-nil key callback")
	assertPanics(t, "UniqueSliceBy nil elem", func() { _ = UniqueSliceBy(nilIntGen, 0, 2, func(v int) int { return v }) }, "UniqueSliceBy requires non-nil element *Gen")
	assertPanics(t, "UniqueSliceBy min < 0", func() { _ = UniqueSliceBy(intG, -1, 2, func(v int) int { return v }) }, "UniqueSliceBy requires 0 <= min <= max")
	assertPanics(t, "UniqueSliceBy max < min", func() { _ = UniqueSliceBy(intG, 3, 2, func(v int) int { return v }) }, "UniqueSliceBy requires 0 <= min <= max")

	assertPanics(t, "MapOf nil key", func() { _ = MapOf(nilIntGen, intG, 0, 2) }, "MapOf requires non-nil key *Gen")
	assertPanics(t, "MapOf nil val", func() { _ = MapOf(intG, nilIntGen, 0, 2) }, "MapOf requires non-nil value *Gen")
	assertPanics(t, "MapOf min < 0", func() { _ = MapOf(intG, intG, -1, 2) }, "MapOf requires 0 <= min <= max")
	assertPanics(t, "MapOf max < min", func() { _ = MapOf(intG, intG, 3, 2) }, "MapOf requires 0 <= min <= max")

	assertPanics(t, "Subslice min < 0", func() { _ = Subslice([]int{1, 2}, -1, 1) }, "Subslice requires 0 <= min <= max <= len(items)")
	assertPanics(t, "Subslice max < min", func() { _ = Subslice([]int{1, 2}, 2, 1) }, "Subslice requires 0 <= min <= max <= len(items)")
	assertPanics(t, "Subslice max > len", func() { _ = Subslice([]int{1, 2}, 0, 3) }, "Subslice requires 0 <= min <= max <= len(items)")

	assertPanics(t, "Sample empty", func() { _ = Sample[int]() }, "Sample requires at least one value")
	assertPanics(t, "Alt nil gen", func() { _ = Alt(1, nilIntGen) }, "Alt requires non-nil *Gen")
	assertPanics(t, "OneOf empty", func() { _ = OneOf[int]() }, "OneOf requires at least one *Gen")
	assertPanics(t, "OneOf nil elem", func() { _ = OneOf(intG, nilIntGen) }, "assay: OneOf received nil *Gen")
	assertPanics(t, "Weighted empty", func() { _ = Weighted[int]() }, "Weighted requires at least one alternative")
	assertPanics(t, "Weighted zero-value WeightedAlt", func() { _ = Weighted(Alt(1, intG), WeightedAlt[int]{}) }, "Weighted received nil *Gen")
	assertPanics(t, "Weighted zero total weight", func() { _ = Weighted(Alt(0, intG), Alt(0, intG)) }, "Weighted requires positive total weight")

	// Paired positive control: 4 arms of weight 1<<30 sum to 1<<32 (0 mod 2^32, > 0 in uint64) and MUST NOT panic!
	heavyGen := Weighted(
		Alt(1<<30, Just(1)),
		Alt(1<<30, Just(2)),
		Alt(1<<30, Just(3)),
		Alt(1<<30, Just(4)),
	)
	spyHeavy := newSpyTB(t, "TestWeightedUint64SumNoWrap")
	Check(spyHeavy, func(at *T) {
		v := heavyGen.Draw(at, "h")
		if v < 1 || v > 4 {
			at.Fatalf("heavyGen drew %d", v)
		}
	}, MustExhaust(4), WithEnv(nil))
	spyHeavy.requirePass(t)

	assertPanics(t, "Map nil gen", func() { _ = Map(nilIntGen, func(v int) int { return v }) }, "Map requires non-nil *Gen")
	assertPanics(t, "Map nil fn", func() { _ = Map[int, int](intG, nil) }, "Map requires non-nil transform callback")
	assertPanics(t, "Deferred nil fn", func() { _ = Deferred[int](nil) }, "Deferred requires non-nil callback")

	// Deferred callback returning nil *Gen MUST panic on EVERY draw attempt while invoking fn() only once!
	nilDefCalls := 0
	nilDefGen := Deferred(func() *Gen[int] {
		nilDefCalls++
		return nil
	})
	for attempt := 1; attempt <= 2; attempt++ {
		spyDefNil := newSpyTB(t, "TestDeferredNilReturn")
		Check(spyDefNil, func(at *T) {
			_ = nilDefGen.Draw(at, "bad_def")
		}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		spyDefNil.requireFail(t, spyFailProperty, "panic: assay: Deferred callback returned nil *Gen")
	}
	if nilDefCalls != 1 {
		t.Fatalf("Deferred sync.Once invoked nil-returning callback %d times, want exact 1", nilDefCalls)
	}

	// Unsatisfiable UniqueSlice, UniqueSliceBy, and MapOf report attributed discard sites in discard-exhaustion healthcheck.
	for _, dc := range []struct {
		name string
		gen  func(*T)
		want string
	}{
		{"UniqueSlice", func(at *T) { _ = UniqueSlice(Just(1), 2, 2).Draw(at, "u") }, "unique@"},
		{"UniqueSliceBy", func(at *T) { _ = UniqueSliceBy(Just(1), 2, 2, func(v int) int { return v }).Draw(at, "ub") }, "uniqueby@"},
		{"MapOf", func(at *T) { _ = MapOf(Just(1), Just(1), 2, 2).Draw(at, "m") }, "mapof@"},
	} {
		spyDisc := newSpyTB(t, "TestUniquenessDiscardSite_"+dc.name)
		Check(spyDisc, dc.gen, WithChecks(5), WithEnv(nil))
		spyDisc.requireFail(t, spyFailHealthDiscardExhaustion, dc.want)
	}
}
