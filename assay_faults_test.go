package assay

import (
	"context"
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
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
	var typedNilSpy *spyTB
	assertPanics(t, "Check nil TB", func() { Check(nil, func(*T) {}) }, "Check requires non-nil TB")
	assertPanics(t, "Check typed-nil *T", func() { Check(typedNilT, func(*T) {}) }, "Check requires non-nil TB")
	assertPanics(t, "Check typed-nil *testing.T", func() { Check((*testing.T)(nil), func(*T) {}) }, "Check requires non-nil TB")
	assertPanics(t, "Check typed-nil *testing.B", func() { Check((*testing.B)(nil), func(*T) {}) }, "Check requires non-nil TB")
	assertPanics(t, "Check typed-nil *testing.F", func() { Check((*testing.F)(nil), func(*T) {}) }, "Check requires non-nil TB")
	assertPanics(t, "Check typed-nil *spyTB", func() { Check(typedNilSpy, func(*T) {}) }, "Check requires non-nil TB")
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
	assertPanics(t, "AssertShrinks typed-nil *testing.T", func() {
		AssertShrinks((*testing.T)(nil), intG, func(int64) bool { return true }, func(int64) bool { return true })
	}, "AssertShrinks requires non-nil TB")
	assertPanics(t, "AssertShrinks typed-nil *testing.B", func() {
		AssertShrinks((*testing.B)(nil), intG, func(int64) bool { return true }, func(int64) bool { return true })
	}, "AssertShrinks requires non-nil TB")
	assertPanics(t, "AssertShrinks typed-nil *testing.F", func() {
		AssertShrinks((*testing.F)(nil), intG, func(int64) bool { return true }, func(int64) bool { return true })
	}, "AssertShrinks requires non-nil TB")
	assertPanics(t, "AssertShrinks typed-nil *spyTB", func() {
		AssertShrinks(typedNilSpy, intG, func(int64) bool { return true }, func(int64) bool { return true })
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
		}, "nested or leaked *assay.T passed as outer TB to Check")
		assertPanics(t, "nested AssertShrinks(at)", func() {
			AssertShrinks(at, intG, func(int64) bool { return true }, func(int64) bool { return true })
		}, "nested or leaked *assay.T passed as outer TB to AssertShrinks")
	}, WithChecks(1), WithEnv(nil))
	nestedSpy.requirePass(t)
	// Leaked/inactive *assay.T after trial exit MUST also panic loudly in Check, AssertShrinks, and runWithExecutorTB!
	assertPanics(t, "Check(leakedT)", func() {
		Check(leakedT, func(*T) {})
	}, "nested or leaked *assay.T passed as outer TB to Check")
	assertPanics(t, "AssertShrinks(leakedT)", func() {
		AssertShrinks(leakedT, intG, func(int64) bool { return true }, func(int64) bool { return true })
	}, "nested or leaked *assay.T passed as outer TB to AssertShrinks")
	assertPanics(t, "runWithExecutorTB(leakedT)", func() { runWithExecutorTB(leakedT, func(*T) {}) })

	// Non-pointer value struct implementing TB must pass validateOuterTB without calling reflect.Value.IsNil on a struct.
	valCheckSpy := newSpyTB(t, "ValueStructCheck")
	Check(nonExitingTB{spyTB: valCheckSpy}, func(at *T) {
		_ = intG.Draw(at, "x")
	}, WithChecks(1), WithEnv(nil))
	valCheckSpy.requirePass(t)

	valShrinkSpy := newSpyTB(t, "ValueStructAssertShrinks")
	AssertShrinks(nonExitingTB{spyTB: valShrinkSpy}, intG,
		func(v int64) bool { return v >= 3 },
		func(v int64) bool { return v == 3 },
		WithSeed(1), WithEnv(nil),
	)
	valShrinkSpy.requirePass(t)

	assertPanics(t, "WithChecks(0)", func() { WithChecks(0) })
	assertPanics(t, "WithChecks(-1)", func() { WithChecks(-1) })
	assertPanics(t, "WithShrinkTrials(-1)", func() { WithShrinkTrials(-1) })
	assertPanics(t, "WithMinChecks(0)", func() { WithMinChecks(0) })
	assertPanics(t, "WithMaxChecks(0)", func() { WithMaxChecks(0) }, "WithMaxChecks requires n > 0")
	assertPanics(t, "WithMaxChecks(-3)", func() { WithMaxChecks(-3) }, "WithMaxChecks requires n > 0")
	assertPanics(t, "MustExhaust(0)", func() { MustExhaust(0) })
	assertPanics(t, "WithEagerOutput(nil)", func() { WithEagerOutput(nil) })
	assertPanics(t, "nil *T HasReached", func() { typedNilT.HasReached("x") }, "HasReached called on nil *T")
	assertPanics(t, "nil *T WithoutDraws", func() { typedNilT.WithoutDraws(func(*T) {}) }, "WithoutDraws called on nil *T")
	assertPanics(t, "RequireReached 0-arg", func() { RequireReached() }, "at least one label")
	assertPanics(t, "RequireReached empty", func() { RequireReached("") }, "non-empty label")
	assertPanics(t, "RequireReached second empty", func() { RequireReached("ok", "") }, "non-empty label")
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
		assertPanics(t, "zero weights", func() { at.chooseChoice([]uint32{0, 0}, nil, nil, false) })
		_ = intG.Draw(at, "ok")
	}, WithChecks(1), WithEnv(nil))
	sZeroWts.requirePass(t)

	checkMethodPanics := func(at *T) {
		assertPanics(t, "Cleanup(nil)", func() { at.Cleanup(nil) })
		assertPanics(t, "Verdict(\"\")", func() { at.Verdict("") })
		assertPanics(t, "Classify(\"\", true)", func() { at.Classify("", true) })
		assertPanics(t, "Event(\"\")", func() { at.Event("") })
		assertPanics(t, "HasReached(\"\")", func() { _ = at.HasReached("") }, "HasReached label must not be empty")
		assertPanics(t, "WithoutDraws(nil)", func() { at.WithoutDraws(nil) }, "WithoutDraws requires non-nil callback")
		assertPanics(t, "T.RequireReached()", func() { at.RequireReached() }, "at least one label")
		assertPanics(t, "T.RequireReached(\"\")", func() { at.RequireReached("") }, "must not be empty")
		assertPanics(t, "T.RequireReached(\"ok\", \"\")", func() { at.RequireReached("ok", "") }, "must not be empty")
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

	makeFuzzRan := false
	var makeFuzzDecoded byte
	t.Run("makefuzz_method_panics", func(st *testing.T) {
		MakeFuzz(func(at *T) {
			if allocs := testing.AllocsPerRun(100, func() {
				at.RequireReached("fuzz_prologue_noop_a", "fuzz_prologue_noop_b")
			}); allocs != 0 || len(at.trialReqReached) != 0 {
				at.Fatalf("MakeFuzz prologue RequireReached allocs=%.2f len=%d, want 0/0", allocs, len(at.trialReqReached))
			}
			makeFuzzDecoded = Bytes(1, 1).Draw(at, "b")[0]
			checkMethodPanics(at)
			makeFuzzRan = true
		})(st, []byte{0x5a, 0x01})
	})
	if !makeFuzzRan || makeFuzzDecoded != 0x5a {
		t.Fatalf("MakeFuzz did not execute property or decode data: ran=%v byte=0x%02x, want (true, 0x5a)",
			makeFuzzRan, makeFuzzDecoded)
	}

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
	panickedSUT, pValSUT := catchPanicForTest(func() {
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

	// Direct unit check on observeStep across panic(nil) under GODEBUG=panicnil=1,
	// pure runtime.Goexit(), and runtime.Goexit() followed by a panicking defer.
	{
		t.Setenv("GODEBUG", "panicnil=1")
		var obsDone, obsPan, obsUnexp bool
		var obsVal any
		var obsPCs []uintptr
		observeStep(func() { panic(nil) }, &obsDone, &obsPan, &obsUnexp, &obsVal, &obsPCs)
		if obsDone || !obsPan || obsUnexp || obsVal != nil || len(obsPCs) == 0 {
			t.Fatalf("observeStep panic(nil) under panicnil=1: done=%v pan=%v unexp=%v val=%v pcs=%d",
				obsDone, obsPan, obsUnexp, obsVal, len(obsPCs))
		}

		var gxDone, gxPan, gxUnexp bool
		var gxVal any
		var gxPCs []uintptr
		chGx := make(chan struct{})
		go func() {
			defer close(chGx)
			observeStep(func() { runtime.Goexit() }, &gxDone, &gxPan, &gxUnexp, &gxVal, &gxPCs)
		}()
		<-chGx
		if gxDone || gxPan || !gxUnexp {
			t.Fatalf("observeStep pure Goexit: done=%v pan=%v unexp=%v", gxDone, gxPan, gxUnexp)
		}

		var gxpDone, gxpPan, gxpUnexp bool
		var gxpVal any
		var gxpPCs []uintptr
		chGxP := make(chan struct{})
		go func() {
			defer close(chGxP)
			observeStep(func() {
				defer func() { panic("goexit-defer-boom") }()
				runtime.Goexit()
			}, &gxpDone, &gxpPan, &gxpUnexp, &gxpVal, &gxpPCs)
		}()
		<-chGxP
		if gxpDone || !gxpPan || gxpUnexp || gxpVal != "goexit-defer-boom" || len(gxpPCs) == 0 {
			t.Fatalf("observeStep Goexit+defer panic: done=%v pan=%v unexp=%v val=%v pcs=%d",
				gxpDone, gxpPan, gxpUnexp, gxpVal, len(gxpPCs))
		}

		// Goexit + defer panic(nil) under GODEBUG=panicnil=1 MUST also record panicked=true!
		var gxNilDone, gxNilPan, gxNilUnexp bool
		var gxNilVal any = "sentinel"
		var gxNilPCs []uintptr
		chGxNil := make(chan struct{})
		go func() {
			defer close(chGxNil)
			observeStep(func() {
				defer func() { panic(nil) }()
				runtime.Goexit()
			}, &gxNilDone, &gxNilPan, &gxNilUnexp, &gxNilVal, &gxNilPCs)
		}()
		<-chGxNil
		if gxNilDone || !gxNilPan || gxNilUnexp || gxNilVal != nil || len(gxNilPCs) == 0 {
			t.Fatalf("observeStep Goexit+defer panic(nil) under panicnil=1: done=%v pan=%v unexp=%v val=%v pcs=%d",
				gxNilDone, gxNilPan, gxNilUnexp, gxNilVal, len(gxNilPCs))
		}

		// Goexit + user defer that recovers its own panic MUST resume pure Goexit (panicked=false, unexp=true)!
		var gxSelfDone, gxSelfPan, gxSelfUnexp bool
		var gxSelfVal any
		var gxSelfPCs []uintptr
		chGxSelf := make(chan struct{})
		go func() {
			defer close(chGxSelf)
			observeStep(func() {
				defer func() {
					defer func() { _ = recover() }()
					panic("self-recovered")
				}()
				runtime.Goexit()
			}, &gxSelfDone, &gxSelfPan, &gxSelfUnexp, &gxSelfVal, &gxSelfPCs)
		}()
		<-chGxSelf
		if gxSelfDone || gxSelfPan || !gxSelfUnexp {
			t.Fatalf("observeStep Goexit+self-recovered panic: done=%v pan=%v unexp=%v",
				gxSelfDone, gxSelfPan, gxSelfUnexp)
		}

		// End-to-end Check, OnFailure, and MakeFuzz under GODEBUG=panicnil=1 with Goexit + defer panic(nil):
		spyDiscNil := newSpyTB(t, "TestCheckDiscardThenDeferPanicNil")
		Check(spyDiscNil, func(at *T) {
			_ = Bool().Draw(at, "b")
			at.OnFailure(func() string {
				defer func() { panic(nil) }()
				runtime.Goexit()
				return "unreachable"
			})
			defer func() { panic(nil) }()
			at.Discard("pre-discard-nil-panic")
		}, WithChecks(5), WithShrinkTrials(0), WithEnv(nil))
		msgDiscNil := spyDiscNil.requireFail(t, spyFailProperty, "panic: <nil>")
		if strings.Contains(msgDiscNil, "exited via runtime.Goexit()") {
			t.Fatalf("OnFailure Goexit+defer panic(nil) misclassified as Goexit:\n%s", msgDiscNil)
		}

		spyFatalNil := newSpyTB(t, "TestCheckFatalThenDeferPanicNil")
		Check(spyFatalNil, func(at *T) {
			_ = Bool().Draw(at, "b")
			defer func() { panic(nil) }()
			at.Fatal("primary-fatal-before-nil-panic")
		}, WithChecks(5), WithShrinkTrials(0), WithEnv(nil))
		spyFatalNil.requireFail(t, spyFailProperty, "primary-fatal-before-nil-panic", "panic: <nil>")

		spyFuzzNil := newSpyTB(t, "TestMakeFuzzDiscardThenDeferPanicNil")
		runMakeFuzzTarget(spyFuzzNil, func(at *T) {
			_ = Bool().Draw(at, "b")
			defer func() { panic(nil) }()
			at.Discard("fuzz-discard-nil-panic")
		}, []byte{1})
		spyFuzzNil.requireFail(t, spyFailMakeFuzz, "panic: <nil>")

		// Idiomatic recover() + at.Discard(...) MUST discard cleanly (never fabricate panic: <nil>)
		// across both Check and MakeFuzz, and recover() + at.Fatalf(...) MUST NOT append panic: <nil>!
		spyRecDisc := newSpyTB(t, "TestCheckRecoverThenDiscardPasses")
		stRecDisc := Check(spyRecDisc, func(at *T) {
			x := Range(0, 5).Draw(at, "x")
			defer func() {
				if r := recover(); r != nil {
					at.Discard("recovered-expected-panic")
				}
			}()
			if x >= 3 {
				panic("expected-sut-panic")
			}
		}, MustExhaust(10), WithShrinkTrials(5), WithEnv(nil))
		spyRecDisc.requirePass(t)
		if stRecDisc.Checks != 3 || stRecDisc.Discards != 3 {
			t.Fatalf("recover()+Discard stats = %+v, want Checks=3 Discards=3", stRecDisc)
		}

		spyFuzzRecDisc := newSpyTB(t, "TestMakeFuzzRecoverThenDiscardPasses")
		runMakeFuzzTarget(spyFuzzRecDisc, func(at *T) {
			_ = Bool().Draw(at, "b")
			defer func() {
				if r := recover(); r != nil {
					at.Discard("fuzz-recovered-panic")
				}
			}()
			panic("expected-fuzz-panic")
		}, []byte{1})
		spyFuzzRecDisc.requirePass(t)

		spyRecFatalf := newSpyTB(t, "TestCheckRecoverThenFatalfNoPhantomNilPanic")
		Check(spyRecFatalf, func(at *T) {
			_ = Bool().Draw(at, "b")
			at.OnFailure(func() string {
				defer func() {
					if r := recover(); r != nil {
						runtime.Goexit()
					}
				}()
				panic("onfailure-recovered-before-goexit")
			})
			defer func() {
				if r := recover(); r != nil {
					at.Fatalf("caught expected panic: %v", r)
				}
			}()
			panic("boom-val")
		}, WithChecks(5), WithShrinkTrials(0), WithEnv(nil))
		msgRecFatalf := spyRecFatalf.requireFail(t, spyFailProperty,
			"caught expected panic: boom-val",
			"on-failure callback exited via runtime.Goexit()",
		)
		if strings.Contains(msgRecFatalf, "panic: <nil>") {
			t.Fatalf("recover()+Fatalf/Goexit fabricated phantom panic: <nil>:\n%s", msgRecFatalf)
		}

		// Cleanup calling at.Discard after prop(at) panicked MUST still fail with the primary panic!
		spyPanicCleanDisc := newSpyTB(t, "TestCheckPanicThenCleanupDiscardPreservesPrimaryPanic")
		Check(spyPanicCleanDisc, func(at *T) {
			_ = Bool().Draw(at, "b")
			at.Cleanup(func() { at.Discard("cleanup-discard-after-panic") })
			panic("primary-panic-before-cleanup-discard")
		}, WithChecks(5), WithShrinkTrials(0), WithEnv(nil))
		spyPanicCleanDisc.requireFail(t, spyFailProperty, "panic: primary-panic-before-cleanup-discard")

		// Deep recursive call stack (> 128 frames) exercises collectOverflowCallerPCs geometric doubling
		// (64 -> 128 -> 256) and preserves trialAnchorBoundary resolution at the base of the stack:
		var runAtDepth func(at *T, depth int)
		runAtDepth = func(at *T, depth int) {
			if depth > 0 {
				runAtDepth(at, depth-1)
				return
			}
			d := NewDriver([]Operation[int, *int]{
				Op("DeepTick", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }),
			}, WithSteps(0, 2))
			m, s := 0, 0
			d.Run(at, &m, &s)
		}
		spyDeepStack := newSpyTB(t, "TestDeepRecursiveStackGeometricPCCollection")
		Check(spyDeepStack, func(at *T) {
			v := Range(0, 4).Draw(at, "v")
			runAtDepth(at, 160)
			if v == 4 {
				at.Discard("deep-discard")
			}
		}, WithChecks(10), WithSeed(77), WithEnv(nil))
		spyDeepStack.requirePass(t)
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

	sFuzzPureGoexitDraws := newSpyTB(t, "FuzzPureGoexitDraws")
	runMakeFuzzTarget(sFuzzPureGoexitDraws, func(at *T) {
		_ = Range(10, 20).Draw(at, "before_goexit")
		runtime.Goexit()
	}, []byte{5})
	sFuzzPureGoexitDraws.requireFail(t, spyFailMakeFuzz, "unexpected runtime.Goexit()", "draw before_goexit = ")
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

	// 2. Class 1 proof and bound contract refusals (WithMinChecks, WithMaxChecks, & MustExhaust conflicts -> spyFailConfig).
	for _, tc := range []struct {
		opts    []Option
		wantSub string
	}{
		{[]Option{WithChecks(10), WithMinChecks(20), WithEnv(nil)}, "configured checks (10) is smaller than WithMinChecks(20)"},
		{[]Option{WithChecks(10), WithMinChecks(20), WithMinChecks(5), WithEnv(nil)}, "configured checks (10) is smaller than WithMinChecks(20)"},
		{[]Option{WithMinChecks(50), mapEnv(map[string]string{"ASSAY_CHECKS": "25"})}, "configured checks (25) is smaller than WithMinChecks(50)"},
		{[]Option{WithMinChecks(50), WithMaxChecks(20), WithEnv(nil)}, "WithMinChecks(50) exceeds WithMaxChecks(20)"},
		{[]Option{WithMinChecks(15), WithMinChecks(50), WithMaxChecks(100), WithMaxChecks(20), WithEnv(nil)}, "WithMinChecks(50) exceeds WithMaxChecks(20)"},
		{[]Option{MustExhaust(10), WithMinChecks(20), WithEnv(nil)}, "MustExhaust(10) is smaller than WithMinChecks(20)"},
		{[]Option{MustExhaust(20), WithMaxChecks(19), WithEnv(nil)}, "MustExhaust(20) exceeds WithMaxChecks(19)"},
		{[]Option{MustExhaust(20), WithChecks(20), WithEnv(nil)}, "MustExhaust cannot be combined with WithChecks()"},
		{[]Option{MustExhaust(20), WithSwarm(), WithEnv(nil)}, "MustExhaust cannot be combined with WithSwarm()"},
		{[]Option{WithChecks(41), WithMaxChecks(40), mapEnv(map[string]string{"ASSAY_CHECKS": "10"})}, "WithChecks(41) exceeds WithMaxChecks(40)"},
		{[]Option{WithMinChecks(20), WithMaxChecks(40), mapEnv(map[string]string{"ASSAY_CHECKS": "10"})}, "configured checks (10) is smaller than WithMinChecks(20)"},
	} {
		s := newSpyTB(t, "Class1Refusal")
		Check(s, func(at *T) { _ = intG.Draw(at, "x") }, tc.opts...)
		s.requireFail(t, spyFailConfig, tc.wantSub)
	}

	wideIntG := testIntGen(0, 1_000_000, 0)
	for _, posCase := range []struct {
		name       string
		opts       []Option
		wantChecks int
	}{
		{"min_raises_unset_default_above_100", []Option{WithMinChecks(140), WithEnv(nil)}, 140},
		{"max_clamps_unset_default_below_100", []Option{WithMaxChecks(35), WithMaxChecks(60), WithEnv(nil)}, 35},
		{"min_and_max_above_100", []Option{WithMinChecks(120), WithMaxChecks(180), WithEnv(nil)}, 120},
		{"min_and_max_below_100", []Option{WithMinChecks(15), WithMaxChecks(30), WithEnv(nil)}, 30},
		{"max_clamps_env_checks_down_into_min", []Option{WithChecks(25), WithMinChecks(20), WithMaxChecks(40), mapEnv(map[string]string{"ASSAY_CHECKS": "500"})}, 40},
	} {
		sPos := newSpyTB(t, "BoundsOK_"+posCase.name)
		stPos := Check(sPos, func(at *T) { _ = wideIntG.Draw(at, "x") }, posCase.opts...)
		sPos.requirePass(t)
		if stPos.Checks != posCase.wantChecks {
			t.Fatalf("%s resolved Checks=%d, want %d", posCase.name, stPos.Checks, posCase.wantChecks)
		}
	}

	for i, opts := range [][]Option{
		{WithChecks(6), WithMinChecks(6), WithMaxChecks(6), WithEnv(nil)},
		{MustExhaust(6), WithMinChecks(6), WithMaxChecks(6), WithEnv(nil)},
		{WithChecks(100), WithMinChecks(50), WithMaxChecks(100), WithEnv(nil)},
	} {
		sOK := newSpyTB(t, "MinChecksBoundaryOK")
		stOK := Check(sOK, func(at *T) { _ = intG.Draw(at, "x") }, opts...)
		sOK.requirePass(t)
		if !stOK.Exhausted || stOK.Checks != 6 {
			t.Fatalf("WithMinChecks boundary case #%d stats=%+v", i, stOK)
		}
	}

	// 2b. (*T).WithoutDraws draw-lock refusal matrix, prologue closure, and Cleanup guard inheritance.
	wdDrv := NewDriver([]Operation[int, *int]{
		Op("NoopWD", func(*int) {}, func(*T, *int) {}),
	}, WithSteps(0, 1))
	wdProp := wdDrv.Property(func() int { return 0 }, func(*T) *int { v := 0; return &v })
	for _, wdBad := range []struct {
		name    string
		fn      func(*T)
		wantSub string
	}{
		{"Draw", func(gt *T) { _ = intG.Draw(gt, "bad") }, "Draw is forbidden inside Driver executor or invariant callback or WithoutDraws"},
		{"Discard", func(gt *T) { gt.Discard("bad") }, "Discard is forbidden inside Driver executor or invariant callback or WithoutDraws"},
		{"DriverRun", func(gt *T) { m, s := 0, 0; wdDrv.Run(gt, &m, &s) }, "Driver.Run is forbidden inside Driver executor or invariant callback or WithoutDraws"},
		{"DriverProperty", func(gt *T) { wdProp(gt) }, "Driver.Property is forbidden inside Driver executor or invariant callback or WithoutDraws"},
		{"RequireReachedInside", func(gt *T) { gt.RequireReached("bad") }, "RequireReached must be called in the trial prologue before any Draw, Driver, or Cleanup execution"},
	} {
		sWD := newSpyTB(t, "WithoutDraws_"+wdBad.name)
		stWD := Check(sWD, func(at *T) {
			_ = intG.Draw(at, "ok")
			at.WithoutDraws(func(gt *T) {
				wdBad.fn(gt)
				t.Errorf("WithoutDraws(%s) fell through past contract refusal", wdBad.name)
			})
		}, WithChecks(5), WithEnv(nil))
		sWD.requireFail(t, spyFailContract, wdBad.wantSub)
		if stWD.ShrinkTrials != 0 {
			t.Fatalf("WithoutDraws(%s) unexpectedly ran %d shrink trials", wdBad.name, stWD.ShrinkTrials)
		}

		// Cleanup (and nested Cleanup) registered while WithoutDraws is active MUST inherit the draw-lock guard!
		sWDClean := newSpyTB(t, "WithoutDrawsCleanup_"+wdBad.name)
		Check(sWDClean, func(at *T) {
			_ = intG.Draw(at, "ok")
			at.WithoutDraws(func(gt *T) {
				gt.Cleanup(func() {
					gt.Cleanup(func() {
						wdBad.fn(gt)
					})
				})
			})
		}, WithChecks(5), WithEnv(nil))
		sWDClean.requireFail(t, spyFailContract, wdBad.wantSub)
	}

	// WithoutDraws closes the trial prologue even when invoked before any Draw,
	// while ordinary trial Cleanup registered BEFORE WithoutDraws runs with restored draw permission.
	sWDClosesPrologue := newSpyTB(t, "WithoutDrawsClosesPrologue")
	Check(sWDClosesPrologue, func(at *T) {
		at.WithoutDraws(func(gt *T) {
			gt.Event("inside_wd_event")
			gt.Target("inside_wd_target", 3.0)
			_ = gt.HasReached("inside_wd_event")
		})
		at.RequireReached("too_late_after_wd")
	}, WithChecks(3), WithEnv(nil))
	sWDClosesPrologue.requireFail(t, spyFailContract, "RequireReached must be called in the trial prologue")

	sWDRestoresDepth := newSpyTB(t, "WithoutDrawsRestoresGuardDepth")
	wdOrdinaryCleanupDraws := 0
	stWDRestore := Check(sWDRestoresDepth, func(at *T) {
		at.Cleanup(func() {
			_ = Bool().Draw(at, "ordinary_cleanup_draw")
			wdOrdinaryCleanupDraws++
		})
		at.WithoutDraws(func(gt *T) {
			gt.Event("wd_ok")
		})
		_ = Bool().Draw(at, "post_wd_draw")
	}, WithChecks(4), WithEnv(nil))
	sWDRestoresDepth.requirePass(t)
	if stWDRestore.Checks != 4 || stWDRestore.Labels["wd_ok"] != 4 || wdOrdinaryCleanupDraws != 4 {
		t.Fatalf("WithoutDraws restore check mismatch: stats=%+v cleanDraws=%d", stWDRestore, wdOrdinaryCleanupDraws)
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

	// 6. Pre-draw / pre-Driver / pre-Cleanup trial-prologue enforcement on (*T).RequireReached:
	//    Calling (*T).RequireReached after Gen.Draw, inside Custom/Filter generator or predicate,
	//    after Driver.Run, inside Driver.Property newSUT, inside Driver executor (active or standalone),
	//    inside per-trial Cleanup (even when unwinding before any Draw via Discard or zero-draw return),
	//    in MakeFuzz after Draw or in Cleanup, or in ASSAY_REPLAY after Draw fails immediately as a
	//    non-shrinkable contract error.
	const wantPrologueContractErr = "RequireReached must be called in the trial prologue before any Draw, Driver, or Cleanup execution"
	noopPropDrv := NewDriver([]Operation[int, *int]{
		Op("Noop", func(*int) {}, func(*T, *int) {}),
	}, WithSteps(0, 0))
	for _, postCase := range []struct {
		name string
		prop func(*T)
	}{
		{
			name: "after_draw",
			prop: func(at *T) {
				_ = intG.Draw(at, "x")
				at.RequireReached("branch_after_draw")
				t.Errorf("fell through past post-Draw RequireReached")
			},
		},
		{
			name: "after_singleton_just_draw",
			prop: func(at *T) {
				_ = Just(1).Draw(at, "singleton")
				at.RequireReached("branch_after_singleton")
				t.Errorf("fell through past post-singleton RequireReached")
			},
		},
		{
			name: "inside_filter_generator",
			prop: func(at *T) {
				_ = Custom(func(inner *T) int {
					inner.RequireReached("inside_filter")
					return 1
				}).Filter(func(int) bool { return true }).Draw(at, "f")
			},
		},
		{
			name: "inside_filter_predicate",
			prop: func(at *T) {
				_ = intG.Filter(func(int64) bool {
					at.RequireReached("inside_filter_pred")
					return true
				}).Draw(at, "fp")
			},
		},
		{
			name: "after_driver_run",
			prop: func(at *T) {
				m, s := 0, 0
				noopPropDrv.Run(at, &m, &s)
				at.RequireReached("after_driver")
			},
		},
		{
			name: "driver_property_newSUT",
			prop: noopPropDrv.Property(
				func() int { return 0 },
				func(at *T) *int {
					at.RequireReached("sut_init_gate")
					at.Event("sut_init_gate")
					v := 0
					return &v
				},
			),
		},
		{
			name: "inside_active_driver_executor",
			prop: func(at *T) {
				runWithExecutorTB(at, func(et *T) {
					et.RequireReached("inside_executor")
					t.Errorf("fell through past executor RequireReached")
				})
			},
		},
		{
			name: "cleanup_after_early_discard_before_draw",
			prop: func(at *T) {
				at.Cleanup(func() {
					at.RequireReached("cleanup_gate")
				})
				at.Discard("early")
			},
		},
		{
			name: "cleanup_after_zero_draw_return",
			prop: func(at *T) {
				at.Cleanup(func() {
					at.RequireReached("cleanup_gate")
				})
			},
		},
	} {
		for _, modeOpt := range []Option{WithChecks(5), MustExhaust(10)} {
			sPost := newSpyTB(t, "PostPrologueReqReached_"+postCase.name)
			stPost := Check(sPost, postCase.prop, modeOpt, WithEnv(nil))
			sPost.requireFail(t, spyFailContract, wantPrologueContractErr)
			if stPost.ShrinkTrials != 0 {
				t.Fatalf("%s unexpectedly ran %d shrink trials", postCase.name, stPost.ShrinkTrials)
			}
		}
	}

	sStReq := newSpyTB(t, "GuardStandaloneReqReached")
	doneStReq := make(chan struct{})
	go func() {
		defer close(doneStReq)
		runWithExecutorTB(sStReq, func(guardedSt *T) {
			guardedSt.RequireReached("standalone_forbidden")
		})
	}()
	<-doneStReq
	sStReq.requireFail(t, spyFailContract, wantPrologueContractErr)

	sFuzzPostReq := newSpyTB(t, "FuzzPostDrawReqReached")
	runMakeFuzzTarget(sFuzzPostReq, func(at *T) {
		_ = intG.Draw(at, "x")
		at.RequireReached("fuzz_post_draw")
	}, []byte{1})
	sFuzzPostReq.requireFail(t, spyFailMakeFuzz, "contract error: "+wantPrologueContractErr)

	sFuzzCleanupReq := newSpyTB(t, "FuzzCleanupReqReached")
	runMakeFuzzTarget(sFuzzCleanupReq, func(at *T) {
		at.Cleanup(func() {
			at.RequireReached("fuzz_cleanup_gate")
		})
	}, []byte{1})
	sFuzzCleanupReq.requireFail(t, spyFailMakeFuzz, "contract error: "+wantPrologueContractErr)

	// Concurrent child-goroutine prologue serialization against Gen.Draw / Filter:
	// Either "child_gate" registers before closePrologue (surviving Filter rewind and failing post-search
	// coverage gate evaluation since "child_gate" is never hit), or it runs after closePrologue and fails
	// immediately as a non-shrinkable contract error, never passing or silently dropping "child_gate".
	for round := range 18 {
		yieldMode := round % 3
		sRaceReq := newSpyTB(t, fmt.Sprintf("ConcurrentChildReqReached_%d", round))
		stRaceReq := Check(sRaceReq, func(at *T) {
			start := make(chan struct{})
			childDone := make(chan struct{})
			go func() {
				defer close(childDone)
				<-start
				if yieldMode == 1 {
					runtime.Gosched()
				}
				at.RequireReached("child_gate")
			}()
			close(start)
			if yieldMode == 2 {
				runtime.Gosched()
			}
			attempt := 0
			v := Custom(func(inner *T) int64 {
				attempt++
				x := inner.chooseInt(0, 5, 0, choicetree.DistBiased)
				if attempt == 1 {
					return -1
				}
				return x
			}).Filter(func(x int64) bool { return x >= 0 }).Draw(at, "filtered")
			if v < 0 {
				at.Fatalf("negative v=%d escaped Filter", v)
			}
			<-childDone
		}, WithChecks(4), WithSeed(uint64(round+1)), WithEnv(nil))
		if stRaceReq.ShrinkTrials != 0 {
			t.Fatalf("round %d ran %d shrink trials on concurrent RequireReached", round, stRaceReq.ShrinkTrials)
		}
		switch sRaceReq.failureKind() {
		case spyFailCoverageGate:
			sRaceReq.requireFail(t, spyFailCoverageGate, `RequireReached("child_gate"): 0/`)
		case spyFailContract:
			sRaceReq.requireFail(t, spyFailContract, wantPrologueContractErr)
		default:
			t.Fatalf("round %d concurrent child RequireReached unexpected outcome %s:\n%s",
				round, sRaceReq.failureKind(), sRaceReq.joinedErrors())
		}
	}

	// Post-close child goroutine RequireReached on a discarding trial MUST fail as a contract error
	// rather than silently appending onto a discarded trial.
	sPostCloseDiscChild := newSpyTB(t, "PostCloseChildReqReachedOnDiscardedTrial")
	trialSeqChild := 0
	stPostCloseDisc := Check(sPostCloseDiscChild, func(at *T) {
		trialSeqChild++
		afterDraw := make(chan struct{})
		childDone := make(chan struct{})
		if trialSeqChild == 1 {
			go func() {
				defer close(childDone)
				<-afterDraw
				at.RequireReached("child_gate")
			}()
		} else {
			close(childDone)
		}
		_ = intG.Draw(at, "x")
		close(afterDraw)
		<-childDone
		if trialSeqChild == 1 {
			at.Discard("drop-after-post-close-child")
		}
	}, WithChecks(3), WithEnv(nil))
	sPostCloseDiscChild.requireFail(t, spyFailContract, wantPrologueContractErr)
	if stPostCloseDisc.ShrinkTrials != 0 {
		t.Fatalf("post-close child RequireReached ran %d shrink trials", stPostCloseDisc.ShrinkTrials)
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

	sASReqReached := newSpyTB(t, "ASReqReachedInGen")
	AssertShrinks(sASReqReached, Custom(func(at *T) int64 {
		at.RequireReached("assert_shrinks_gate")
		return 0
	}), func(int64) bool { return true }, func(int64) bool { return true }, WithChecks(5), WithEnv(nil))
	sASReqReached.requireFail(t, spyFailContract, "RequireReached must be called in the trial prologue before any Draw, Driver, or Cleanup execution")

	sASGateReached := newSpyTB(t, "ASGateReachedRefused")
	asGateRan := false
	AssertShrinks(sASGateReached, intG,
		func(int64) bool { asGateRan = true; return true },
		func(int64) bool { return true },
		RequireReached("forbidden"), WithEnv(nil),
	)
	sASGateReached.requireFail(t, spyFailConfig, "AssertShrinks does not support RequireReached or RequireCoverage options")
	if asGateRan {
		t.Fatalf("AssertShrinks executed trials despite unsupported RequireReached option")
	}

	sASGateCov := newSpyTB(t, "ASGateCoverageRefused")
	AssertShrinks(sASGateCov, intG,
		func(int64) bool { asGateRan = true; return true },
		func(int64) bool { return true },
		RequireCoverage("forbidden", 50), WithEnv(nil),
	)
	sASGateCov.requireFail(t, spyFailConfig, "AssertShrinks does not support RequireReached or RequireCoverage options")
	if asGateRan {
		t.Fatalf("AssertShrinks executed trials despite unsupported RequireCoverage option")
	}

	sASUnexp := newSpyTB(t, "ASUnexp")
	AssertShrinks(sASUnexp, intG, func(int64) bool { panic("fault-boom") }, func(int64) bool { return false }, WithChecks(5), WithEnv(nil))
	sASUnexp.requireFail(t, spyFailAssertShrinks, "unexpected failure before fault predicate", "panic: fault-boom", "assay_faults_test.go:")

	sASGoexit := newSpyTB(t, "ASUnexpectedGoexitBeforeFault")
	AssertShrinks(sASGoexit, intG, func(int64) bool { runtime.Goexit(); return false }, func(int64) bool { return false }, WithChecks(5), WithEnv(nil))
	sASGoexit.requireFail(t, spyFailAssertShrinks, "unexpected failure before fault predicate", "unexpected runtime.Goexit() in trial or cleanup")

	// Non-fatal Error raised inside gen.Draw MUST NOT be masked by witnessVerdict and MUST retain error message!
	sASGenErr := newSpyTB(t, "ASGenNonFatalErr")
	AssertShrinks(sASGenErr, Custom(func(at *T) int64 {
		v := at.chooseInt(10, 50, 10, choicetree.DistBiased)
		at.Error("generator-internal-error")
		return v
	}), func(v int64) bool { return v >= 10 }, func(v int64) bool { return v == 10 }, WithChecks(5), WithEnv(nil))
	sASGenErr.requireFail(t, spyFailAssertShrinks, "unexpected failure before fault predicate", "generator-internal-error")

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
	sASMinPanic.requireFail(t, spyFailAssertShrinks, "unexpected failure during final verification", "panic: minimal-boom-on-final-verify")

	// AssertShrinks shrink callback rejects shrinkRejected candidates cleanly and tightens
	// initial witness discard taint without regressing to a different discard taint.
	sASSkipRej := newSpyTB(t, "ASAdaptiveShrinkRejectedAndDiscardTightening")
	AssertShrinks(sASSkipRej, Custom(func(at *T) int64 {
		v := at.chooseInt(0, 50, 0, choicetree.DistBiased)
		if at.mode == modeAdaptiveReplay && v < 15 {
			at.rejectShrinkCandidate()
		}
		if v >= 30 {
			at.Cleanup(func() { at.Discard("initial-high-taint") })
		} else if v >= 15 && v < 20 {
			at.Cleanup(func() { at.Discard("regressed-other-taint") })
		}
		return v
	}), func(v int64) bool { return v >= 15 }, func(v int64) bool { return v == 20 }, WithSeed(3), WithEnv(nil))
	sASSkipRej.requirePass(t)

	// AssertShrinks preserves and verifies persistent cleanup discard taint across search, same-taint
	// shrinking, and final verification, fails closed on final-verification discard-taint drift or
	// newly introduced flaky cleanup discard, and recognizes already-minimal fault hits even when
	// cleanup calls Discard.
	sASPersistTaint := newSpyTB(t, "ASPersistentCleanupDiscardTaint")
	AssertShrinks(sASPersistTaint, Custom(func(at *T) int64 {
		v := at.chooseInt(0, 50, 0, choicetree.DistBiased)
		if v >= 20 {
			at.Cleanup(func() { at.Discard("persistent-fault-taint") })
		} else if v >= 15 {
			at.Cleanup(func() { at.Discard("regressed-other-taint") })
		}
		return v
	}), func(v int64) bool { return v >= 15 }, func(v int64) bool { return v == 20 }, WithSeed(3), WithEnv(nil))
	sASPersistTaint.requirePass(t)

	sASFinalTaintDrift := newSpyTB(t, "ASFinalVerificationDiscardTaintDrift")
	AssertShrinks(sASFinalTaintDrift, Custom(func(at *T) int64 {
		v := at.chooseInt(0, 50, 0, choicetree.DistBiased)
		if v >= 20 {
			if at.mode == modeStrictReplay {
				at.Cleanup(func() { at.Discard("drifted-final-taint") })
			} else {
				at.Cleanup(func() { at.Discard("search-shrink-taint") })
			}
		}
		return v
	}), func(v int64) bool { return v >= 20 }, func(v int64) bool { return v == 20 }, WithSeed(3), WithEnv(nil))
	sASFinalTaintDrift.requireFail(t, spyFailAssertShrinks, "shrunk witness failed to reproduce fault deterministically")

	sASOnlyMinTainted := newSpyTB(t, "ASOnlyMinimalCleanupDiscarded")
	AssertShrinks(sASOnlyMinTainted, Custom(func(at *T) int64 {
		v := at.chooseInt(0, 3, 0, choicetree.DistUniform)
		if v == 2 {
			at.Cleanup(func() { at.Discard("minimal-only-taint") })
		}
		return v
	}), func(v int64) bool { return v == 2 }, func(v int64) bool { return v == 2 }, MustExhaust(10), WithEnv(nil))
	sASOnlyMinTainted.requireFail(t, spyFailAssertShrinks, "triggered fault only on values already satisfying minimal")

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
			_ = at.noteDriverPhase("disc_drv0:1", nil, 0)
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
		_ = at.noteDriverPhase(drvSite, nil, 0)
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
		p1 := at.noteDriverPhase(drvSite, nil, 5)
		at.noteDriverStepExecuted(p1, "push")
		_ = at.noteDriverPhase("other_drv:1", nil, 0) // distinct driver site must not increment drvSite's ordinal!
		p2 := at.noteDriverPhase(drvSite, nil, 7)     // phase #2 of drvSite with 0 executed ops!
		at.noteDriverOpIneligible(p2, "pop")
	}, WithChecks(3), WithEnv(nil))
	sStVacFail.requireFail(t, spyFailHealthStatefulVacuity, "Driver phase #2 (MaxSteps=7)")

	// Applicable operations executed ONLY on discarded trials MUST NOT satisfy stateful-vacuity (which requires
	// applicable operations across non-discarded trials, matching Stats.Driver.Executed),
	// whereas executing >= 1 applicable operation on at least one non-discarded trial satisfies stateful-vacuity
	// while keeping discarded trials excluded from Stats.Driver.Executed.
	sStVacOnlyDiscOps := newSpyTB(t, "StatefulVacOnlyDiscardedOpsStillFails")
	firstDrvTrial := true
	stOnlyDiscOps := Check(sStVacOnlyDiscOps, func(at *T) {
		_ = intG.Draw(at, "x")
		p := at.noteDriverPhase(drvSite, nil, 5)
		if firstDrvTrial {
			firstDrvTrial = false
			at.noteDriverStepExecuted(p, "push")
			at.Discard("drop-after-step")
		}
	}, WithChecks(3), WithEnv(nil))
	sStVacOnlyDiscOps.requireFail(t, spyFailHealthStatefulVacuity, "Driver phase #1 (MaxSteps=5)")
	if len(stOnlyDiscOps.Driver.Executed) != 0 {
		t.Fatalf("discarded trial leaked into Stats.Driver.Executed: %+v", stOnlyDiscOps.Driver)
	}

	sStVacNonDiscOps := newSpyTB(t, "StatefulVacNonDiscardedOpsSatisfy")
	discTrialNum := 0
	stDiscOps := Check(sStVacNonDiscOps, func(at *T) {
		discTrialNum++
		_ = intG.Draw(at, "x")
		p := at.noteDriverPhase(drvSite, nil, 5)
		at.noteDriverStepExecuted(p, "push")
		if discTrialNum == 1 {
			at.Discard("drop-first-after-step")
		}
	}, WithChecks(3), WithEnv(nil))
	sStVacNonDiscOps.requirePass(t)
	if stDiscOps.Driver.Executed["push"] != 3 {
		t.Fatalf("expected exact 3 non-discarded executed steps, got %+v", stDiscOps.Driver)
	}

	sStVacCondDisc := newSpyTB(t, "StatefulVacConditionalAlwaysDiscards")
	Check(sStVacCondDisc, func(at *T) {
		b := testBoolGen(0.5).Draw(at, "b")
		if b {
			_ = at.noteDriverPhase(drvSite, nil, 5)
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
		p := at.noteDriverPhase(perTrialSite, nil, 5)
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
		_ = at.noteDriverPhase("dyn_max_site:1", nil, maxS)
	}, WithChecks(3), WithEnv(nil))
	sStVacDynMaxFail.requireFail(t, spyFailHealthStatefulVacuity, "Driver phase #1 (MaxSteps=6)")

	sStVacOK := newSpyTB(t, "StatefulVacOK")
	stDrv := Check(sStVacOK, func(at *T) {
		_ = intG.Draw(at, "x")
		p := at.noteDriverPhase(drvSite, nil, 5)
		p2 := at.noteDriverPhase(drvSite, nil, 8)
		at.noteDriverStepExecuted(p, "push")
		at.noteDriverStepExecuted(p2, "push")
		at.noteDriverOpIneligible(p, "pop")
		at.noteDriverEarlyStop(p2)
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

	// 5. Coverage gates failure: isolated RequireReached failure (empty "(none)" table),
	//    pre-draw (*T).RequireReached failure, variadic/cross-source deduplication in first-seen order,
	//    AND isolated RequireCoverage failure (5/10 < 50.1%).
	sGateReached := newSpyTB(t, "CovGateReachedOnly")
	Check(sGateReached, func(at *T) {
		_ = intG.Draw(at, "x")
	}, WithChecks(10), RequireReached("missing"), WithEnv(nil))
	sGateReached.requireFail(t, spyFailCoverageGate, `RequireReached("missing")`, "(none)")

	for _, tc := range []struct {
		name      string
		opt       Option
		wantCount string
	}{
		{"Auto", WithChecks(10), "10"},
		{"MustExhaust", MustExhaust(25), "21"},
	} {
		sGateTrialReached := newSpyTB(t, "CovGateTrialReached_"+tc.name)
		Check(sGateTrialReached, func(at *T) {
			at.RequireReached("reached_ok", "missing_from_trial")
			_ = intG.Draw(at, "x")
			at.Event("reached_ok")
		}, tc.opt, WithEnv(nil))
		sGateTrialReached.requireFail(t, spyFailCoverageGate,
			`RequireReached("missing_from_trial"): 0/`+tc.wantCount+` hits`,
			"reached_ok: "+tc.wantCount+"/"+tc.wantCount,
		)
	}

	sGateDedup := newSpyTB(t, "CovGateReachedDedup")
	Check(sGateDedup, func(at *T) {
		at.RequireReached("shared_unreached", "trial_unreached", "shared_unreached")
		_ = intG.Draw(at, "x")
	}, WithChecks(5), RequireReached("opt_first", "shared_unreached", "opt_first"), RequireReached("shared_unreached"), WithEnv(nil))
	dedupMsg := sGateDedup.requireFail(t, spyFailCoverageGate,
		`RequireReached("opt_first"): 0/5 hits`,
		`RequireReached("shared_unreached"): 0/5 hits`,
		`RequireReached("trial_unreached"): 0/5 hits`,
	)
	for _, lbl := range []string{"opt_first", "shared_unreached", "trial_unreached"} {
		needle := fmt.Sprintf("RequireReached(%q):", lbl)
		if c := strings.Count(dedupMsg, needle); c != 1 {
			t.Fatalf("RequireReached(%q) appeared %d times, want exact 1:\n%s", lbl, c, dedupMsg)
		}
	}
	idxOpt := strings.Index(dedupMsg, `RequireReached("opt_first")`)
	idxShared := strings.Index(dedupMsg, `RequireReached("shared_unreached")`)
	idxTrial := strings.Index(dedupMsg, `RequireReached("trial_unreached")`)
	if !(idxOpt < idxShared && idxShared < idxTrial) {
		t.Fatalf("deduplicated RequireReached gates out of first-seen order:\n%s", dedupMsg)
	}

	sGatePctOnly := newSpyTB(t, "CovGatePctOnly")
	pctTrial := 0
	Check(sGatePctOnly, func(at *T) {
		x := intG.Draw(at, "x")
		pctTrial++
		at.Classify("rare", x == 9999)
		at.Classify("half", pctTrial <= 5)
	}, WithChecks(10), RequireCoverage("half", 50.1), WithEnv(nil))
	sGatePctOnly.requireFail(t, spyFailCoverageGate, `RequireCoverage("half", 50.10%): 5/10 (50.00%)`)

	// Same-label RequireReached("half") (satisfied at 5/10 hits) combined with RequireCoverage("half", 50.1)
	// (failing at 5/10 < 50.1%) MUST evaluate RequireCoverage independently of seenReached deduplication.
	sGateSameLabelReachedAndPct := newSpyTB(t, "CovGateSameLabelReachedThenPct")
	sameLabelTrial := 0
	Check(sGateSameLabelReachedAndPct, func(at *T) {
		at.RequireReached("half")
		_ = intG.Draw(at, "x")
		sameLabelTrial++
		at.Classify("half", sameLabelTrial <= 5)
	}, WithChecks(10), RequireReached("half"), RequireCoverage("half", 50.1), WithEnv(nil))
	sameLabelMsg := sGateSameLabelReachedAndPct.requireFail(t, spyFailCoverageGate, `RequireCoverage("half", 50.10%): 5/10 (50.00%)`)
	if strings.Contains(sameLabelMsg, `RequireReached("half")`) {
		t.Fatalf("satisfied RequireReached(\"half\") falsely reported alongside RequireCoverage:\n%s", sameLabelMsg)
	}

	sGatePctThenReachedZero := newSpyTB(t, "CovGateSameLabelPctThenReachedZero")
	Check(sGatePctThenReachedZero, func(at *T) {
		_ = intG.Draw(at, "x")
	}, WithChecks(10), RequireCoverage("unhit", 50.0), RequireReached("unhit"), WithEnv(nil))
	noHintMsg := sGatePctThenReachedZero.requireFail(t, spyFailCoverageGate,
		`RequireCoverage("unhit", 50.00%): 0/10 (0.00%)`,
		`RequireReached("unhit"): 0/10 hits`,
	)
	if strings.Contains(noHintMsg, "WithMinChecks") {
		t.Fatalf("RequireReached with 1 <= 10 checks unexpectedly included WithMinChecks hint:\n%s", noHintMsg)
	}

	// RequireReached failure when distinct required labels exceed Stats.Checks includes WithMinChecks hint,
	// whereas a RequireCoverage-only failure when all distinct RequireReached labels passed omits the hint.
	sGateHint := newSpyTB(t, "CovGateWithMinChecksHint")
	Check(sGateHint, func(at *T) {
		at.RequireReached("lbl_c")
		_ = intG.Draw(at, "x")
		at.Event("lbl_a")
	}, WithChecks(2), RequireReached("lbl_a", "lbl_b"), WithEnv(nil))
	sGateHint.requireFail(t, spyFailCoverageGate,
		`RequireReached("lbl_b"): 0/2 hits`,
		`RequireReached("lbl_c"): 0/2 hits`,
		"3 distinct RequireReached labels exceed 2 executed checks, consider WithMinChecks(3)",
	)

	sGateExactEqNoHint := newSpyTB(t, "CovGateExactEqNoMinChecksHint")
	Check(sGateExactEqNoHint, func(at *T) {
		_ = intG.Draw(at, "x")
		at.Event("lbl_a")
	}, WithChecks(2), RequireReached("lbl_a", "lbl_b"), WithEnv(nil))
	exactEqMsg := sGateExactEqNoHint.requireFail(t, spyFailCoverageGate, `RequireReached("lbl_b"): 0/2 hits`)
	if strings.Contains(exactEqMsg, "WithMinChecks") {
		t.Fatalf("RequireReached with 2 distinct labels == 2 checks printed spurious WithMinChecks hint:\n%s", exactEqMsg)
	}

	sGateNoHintWhenReachedPassed := newSpyTB(t, "CovGateNoMinChecksHintWhenReachedPassed")
	Check(sGateNoHintWhenReachedPassed, func(at *T) {
		_ = intG.Draw(at, "x")
		at.Event("lbl_a")
		at.Event("lbl_b")
		at.Event("lbl_c")
	}, WithChecks(2), RequireReached("lbl_a", "lbl_b", "lbl_c"), RequireCoverage("lbl_d", 50.0), WithEnv(nil))
	onlyCovMsg := sGateNoHintWhenReachedPassed.requireFail(t, spyFailCoverageGate, `RequireCoverage("lbl_d", 50.00%): 0/2 (0.00%)`)
	if strings.Contains(onlyCovMsg, "WithMinChecks") {
		t.Fatalf("RequireCoverage failure without RequireReached failure printed spurious WithMinChecks hint:\n%s", onlyCovMsg)
	}

	// Direct non-colliding RequireCoverage and label-table percentage formatting across rounding-collision,
	// positive sub-0.005%, 1-ULP IEEE-754 boundary (1/3 vs 100.0/3.0), and 0-check boundaries.
	near10Msg := evaluateCoverageGates(
		[]coverageGate{{label: "near10", pct: 10.0}},
		100_000,
		map[string]int{"near10": 9_996},
	)
	if !strings.Contains(near10Msg, `RequireCoverage("near10", 10.000%): 9996/100000 (9.996%)`) {
		t.Fatalf("9996/100000 3-decimal rounding-collision formatting = %q", near10Msg)
	}
	near10FourDecMsg := evaluateCoverageGates(
		[]coverageGate{{label: "near10", pct: 10.0}},
		1_000_000,
		map[string]int{"near10": 99_996},
	)
	if !strings.Contains(near10FourDecMsg, `RequireCoverage("near10", 10.0000%): 99996/1000000 (9.9996%)`) {
		t.Fatalf("99996/1000000 4-decimal rounding-collision formatting = %q", near10FourDecMsg)
	}
	tinyPosMsg := evaluateCoverageGates(
		[]coverageGate{{label: "tiny", pct: 1.0}},
		100_000,
		map[string]int{"tiny": 1},
	)
	if !strings.Contains(tinyPosMsg, `RequireCoverage("tiny", 1.000%): 1/100000 (0.001%)`) ||
		!strings.Contains(tinyPosMsg, "tiny: 1/100000 (0.001%)") {
		t.Fatalf("1/100000 positive sub-0.005%% formatting = %q", tinyPosMsg)
	}
	sGateOneThirdULP := newSpyTB(t, "CovGateOneThirdULP")
	ulpTrial := 0
	Check(sGateOneThirdULP, func(at *T) {
		_ = intG.Draw(at, "x")
		ulpTrial++
		at.Classify("third", ulpTrial == 1)
	}, WithChecks(3), RequireCoverage("third", 100.0/3.0), WithEnv(nil))
	ulpMsg := sGateOneThirdULP.requireFail(t, spyFailCoverageGate, "1/3 (")
	if strings.Contains(ulpMsg, `33.333333333333336%): 1/3 (33.333333333333336%)`) {
		t.Fatalf("1-ULP 1/3 RequireCoverage formatted identical want and got percentages:\n%s", ulpMsg)
	}
	zeroChecksMsg := evaluateCoverageGates(
		[]coverageGate{{label: "z", pct: 10.0}},
		0,
		map[string]int{"z": 0},
	)
	if !strings.Contains(zeroChecksMsg, `RequireCoverage("z", 10.00%): 0/0 (0.00%)`) ||
		!strings.Contains(zeroChecksMsg, "z: 0/0 (0.00%)") {
		t.Fatalf("0-checks coverage formatting = %q", zeroChecksMsg)
	}

	// Subnormal and extreme 128-bit exact RequireCoverage and formatCoveragePcts boundaries:
	// 0 hits against math.SmallestNonzeroFloat64 fails closed without pct/100 underflow,
	// >= 1 hit passes, standalone formatCoveragePcts(1, 10, math.SmallestNonzeroFloat64) terminates,
	// and 128-bit scaledHitBelowPct handles tight bitLen+shift == 117/118, shift >= 64, and hiL != 0 regimes.
	sGateSubnormZero := newSpyTB(t, "CovGateSubnormZero")
	Check(sGateSubnormZero, func(at *T) {
		_ = intG.Draw(at, "x")
	}, WithChecks(10), RequireCoverage("never_subnorm", math.SmallestNonzeroFloat64), WithEnv(nil))
	sGateSubnormZero.requireFail(t, spyFailCoverageGate, `RequireCoverage("never_subnorm", 0.`, `: 0/10 (0.`)

	sGateSubnormPass := newSpyTB(t, "CovGateSubnormPass")
	subnormHitOnce := false
	Check(sGateSubnormPass, func(at *T) {
		_ = intG.Draw(at, "x")
		if !subnormHitOnce {
			subnormHitOnce = true
			at.Event("once_subnorm")
		}
	}, WithChecks(10), RequireCoverage("once_subnorm", math.SmallestNonzeroFloat64), WithEnv(nil))
	sGateSubnormPass.requirePass(t)

	wSmallest, gSmallest := formatCoveragePcts(1, 10, math.SmallestNonzeroFloat64)
	if wSmallest == gSmallest || !isZeroFormattedPct(gSmallest) || isZeroFormattedPct(wSmallest) {
		t.Fatalf("formatCoveragePcts(1, 10, SmallestNonzeroFloat64) = (%q, %q)", wSmallest, gSmallest)
	}
	wRoundUp2Dec, gRoundUp2Dec := formatCoveragePcts(6, 100_000, 1.0)
	if wRoundUp2Dec != "1.00" || gRoundUp2Dec != "0.01" {
		t.Fatalf("formatCoveragePcts(6, 100000, 1.0) = (%q, %q), want (\"1.00\", \"0.01\")", wRoundUp2Dec, gRoundUp2Dec)
	}
	subHalfBpMsg := evaluateCoverageGates(
		[]coverageGate{{label: "four_bp", pct: 1.0}},
		100_000,
		map[string]int{"four_bp": 4, "six_bp": 6},
	)
	if !strings.Contains(subHalfBpMsg, `RequireCoverage("four_bp", 1.000%): 4/100000 (0.004%)`) ||
		!strings.Contains(subHalfBpMsg, "four_bp: 4/100000 (0.004%)") ||
		!strings.Contains(subHalfBpMsg, "six_bp: 6/100000 (0.01%)") {
		t.Fatalf("0.004%% vs 0.006%% label-table rounding formatting = %q", subHalfBpMsg)
	}

	pctTight117 := math.Ldexp(math.Nextafter(2.0, 0.0), -58)
	if !scaledHitBelowPct(1, math.MaxUint64, pctTight117) {
		t.Fatalf("scaledHitBelowPct tight 117-bit boundary returned false, want true")
	}
	pct118 := math.Ldexp(math.Nextafter(2.0, 0.0), -59)
	if scaledHitBelowPct(1, math.MaxUint64, pct118) {
		t.Fatalf("scaledHitBelowPct 118-bit boundary returned true, want false")
	}
	pctShift66 := math.Ldexp(1.0, -14)
	if !scaledHitBelowPct(1, (100<<14)+1, pctShift66) || scaledHitBelowPct(1, 100<<14, pctShift66) {
		t.Fatalf("scaledHitBelowPct shift >= 64 (2^-14%%) boundary mismatch")
	}
	const highHit = (uint64(1) << 60) - 1
	const highChecks = uint64(1) << 60
	if !scaledHitBelowPct(highHit, highChecks, 100.0) || scaledHitBelowPct(highChecks-1, highChecks, 50.0) {
		t.Fatalf("scaledHitBelowPct hiL != 0 / 2^60 precision boundary mismatch")
	}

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
	errMisName := sMisName.requireFail(t, spyFailReplayTargetMismatch, "enclosing hash", ", run with: go test -run '^TestOther$/^Case\\+1$'")
	if strings.Contains(errMisName, ";") {
		t.Fatalf("target mismatch rendered semicolon:\n%s", errMisName)
	}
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
	errMisSame := sMisSame.requireFail(t, spyFailReplayTargetMismatch, `(test "ReplayTarget")`, ", run with: go test -run '^ReplayTarget$'", subtestIsolationHint)
	if strings.Contains(errMisSame, ";") {
		t.Fatalf("same-name target mismatch rendered semicolon:\n%s", errMisSame)
	}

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
				if a, b := at.chooseChoice(w, nil, nil, false), at.chooseChoice(w, nil, nil, false); a != 1 || b != 3 {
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
			// In verifyFlakyReplay (no continuation), PopSpan past EOF must diverge. In ASSAY_REPLAY, a complete token requires balanced spans,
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
		{false, []ir.Event{ir.ChoiceEvent(0)}, func(at *T) { _ = at.chooseChoice([]uint32{0, 2, 0, 5}, nil, nil, false) }},
		{false, []ir.Event{ir.ChoiceEvent(2)}, func(at *T) { _ = at.chooseChoice([]uint32{0, 2, 0, 5}, nil, nil, false) }},
		{false, []ir.Event{ir.ChoiceEvent(4)}, func(at *T) { _ = at.chooseChoice([]uint32{0, 2, 0, 5}, nil, nil, false) }},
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

	sRepPostReq := newSpyTB(t, "ReplayTarget")
	_ = runReplayTarget(sRepPostReq, func(at *T) {
		_ = intG.Draw(at, "x")
		at.RequireReached("post_draw_in_replay")
	}, tokEarlyFail)
	sRepPostReq.requireFail(t, spyFailContract, "RequireReached must be called in the trial prologue before any Draw, Driver, or Cleanup execution")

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
		br.RequireReached("ne-req")
		br.Fatal("ne-fatal")
		br.Fatalf("ne-fatalf-%d", 1)
		br.FailNow()
	})
	neSpy.requireCallerSitesExternal(t)
	if drawBodyCalled || gotVal != 0 || !neSpy.Failed() || len(neSpy.errors) != 5 || !strings.Contains(neSpy.joinedLogs(), "ne-diag") {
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
	//    (UnexpectedGoexit outranks Discard).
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
			{"HasReached", func() { _ = deadT.HasReached("r") }},
			{"RequireReached", func() { deadT.RequireReached("r") }},
			{"WithoutDraws", func() { deadT.WithoutDraws(func(*T) {}) }},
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
	assertPanics(t, "RuneRange lo < 0", func() { _ = RuneRange(-1, 'a') }, "RuneRange requires valid Unicode scalar bounds lo <= hi")
	assertPanics(t, "RuneRange hi > MaxRune", func() { _ = RuneRange('a', 0x110000) }, "RuneRange requires valid Unicode scalar bounds lo <= hi")
	assertPanics(t, "RuneRange lo surrogate 0xD800", func() { _ = RuneRange(0xD800, 0xE000) }, "RuneRange requires valid Unicode scalar bounds lo <= hi")
	assertPanics(t, "RuneRange lo surrogate 0xDFFF", func() { _ = RuneRange(0xDFFF, 0xE000) }, "RuneRange requires valid Unicode scalar bounds lo <= hi")
	assertPanics(t, "RuneRange hi surrogate 0xD800", func() { _ = RuneRange(0xD7FF, 0xD800) }, "RuneRange requires valid Unicode scalar bounds lo <= hi")
	assertPanics(t, "RuneRange hi surrogate 0xDFFF", func() { _ = RuneRange(0xD7FF, 0xDFFF) }, "RuneRange requires valid Unicode scalar bounds lo <= hi")
	assertPanics(t, "RuneRange lo > hi", func() { _ = RuneRange('z', 'a') }, "RuneRange requires valid Unicode scalar bounds lo <= hi")
	assertPanics(t, "WithMaxDepth(0)", func() { _ = WithMaxDepth(0) }, "WithMaxDepth requires 1 <= maxDepth <= 64")
	assertPanics(t, "WithMaxDepth(-4)", func() { _ = WithMaxDepth(-4) }, "WithMaxDepth requires 1 <= maxDepth <= 64")
	assertPanics(t, "WithMaxDepth(65)", func() { _ = WithMaxDepth(65) }, "WithMaxDepth requires 1 <= maxDepth <= 64")
	_ = WithMaxDepth(1)
	_ = WithMaxDepth(64)
	assertPanics(t, "WithWeights(0, 1)", func() { _ = WithWeights(0, 1) }, "assay: WithWeights requires positive baseWeight and stepWeight")
	assertPanics(t, "WithWeights(1, 0)", func() { _ = WithWeights(1, 0) }, "assay: WithWeights requires positive baseWeight and stepWeight")
	assertPanics(t, "WithWeights(0, 0)", func() { _ = WithWeights(0, 0) }, "assay: WithWeights requires positive baseWeight and stepWeight")
	_ = WithWeights(1, 1)
	_ = WithWeights(math.MaxUint32, math.MaxUint32)
	assertPanics(t, "Weighted zero-value Pinned", func() { _ = Weighted((WeightedAlt[int]{}).Pinned()) }, "Weighted received nil *Gen")
	assertPanics(t, "Weighted zero-weight-only Pinned", func() { _ = Weighted(Alt(0, intG).Pinned()) }, "Weighted requires positive total weight")
	_ = RuneRange(0, 0x10FFFF)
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
	assertPanics(t, "Deferred nil opt", func() { _ = Deferred(func() *Gen[int] { return intG }, nil) }, "Deferred received nil DeferredOption")
	assertPanics(t, "Recursive nil opt", func() { _ = Recursive(intG, func(*Gen[int]) *Gen[int] { return intG }, nil) }, "assay: Recursive received nil RecursiveOption")
	assertPanics(t, "Recursive second nil opt", func() {
		_ = Recursive(intG, func(*Gen[int]) *Gen[int] { return intG }, WithWeights(1, 3), nil)
	}, "assay: Recursive received nil RecursiveOption")
	assertPanics(t, "Slice nil opt", func() { _ = Slice(intG, 0, 4, nil) }, "Slice received nil LenOption")
	assertPanics(t, "DepSlice nil opt", func() { _ = DepSlice(func(*T, []int) int { return 0 }, 0, 4, nil) }, "DepSlice received nil LenOption")
	assertPanics(t, "UniqueSlice nil opt", func() { _ = UniqueSlice(intG, 0, 4, nil) }, "UniqueSlice received nil LenOption")
	assertPanics(t, "UniqueSliceBy nil opt", func() { _ = UniqueSliceBy(intG, 0, 4, func(v int) int { return v }, nil) }, "UniqueSliceBy received nil LenOption")
	assertPanics(t, "MapOf nil opt", func() { _ = MapOf(intG, intG, 0, 4, nil) }, "MapOf received nil LenOption")
	assertPanics(t, "Subslice nil opt", func() { _ = Subslice([]int{1, 2}, 0, 2, nil) }, "Subslice received nil LenOption")
	assertPanics(t, "PermSlice nil opt", func() { _ = PermSlice([]int{1, 2}, 0, 2, nil) }, "PermSlice received nil LenOption")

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

	assertPanics(t, "PermSlice min < 0", func() { _ = PermSlice([]int{1, 2}, -1, 1) }, "PermSlice requires 0 <= min <= max <= len(items)")
	assertPanics(t, "PermSlice max < min", func() { _ = PermSlice([]int{1, 2}, 2, 1) }, "PermSlice requires 0 <= min <= max <= len(items)")
	assertPanics(t, "PermSlice max > len", func() { _ = PermSlice([]int{1, 2}, 0, 3) }, "PermSlice requires 0 <= min <= max <= len(items)")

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
	assertPanics(t, "Recursive nil base", func() { _ = Recursive(nilIntGen, func(*Gen[int]) *Gen[int] { return intG }) }, "Recursive requires non-nil base *Gen")
	assertPanics(t, "Recursive zero-value base", func() { _ = Recursive(&Gen[int]{}, func(*Gen[int]) *Gen[int] { return intG }) }, "Recursive requires non-nil base *Gen")
	assertPanics(t, "Recursive nil fn", func() { _ = Recursive[int](intG, nil) }, "Recursive requires non-nil step callback")

	// Panicking or nil-returning Deferred / Recursive callbacks MUST NOT poison subsequent draws:
	// verifyFlakyReplay reproduces the exact original panic site and message without reporting a
	// false verdict-mismatch flaky-replay failure, and once a transient fault clears, memoization
	// stores the valid *Gen and invokes fn() strictly once thereafter.
	panicDefCalls := 0
	panicDefGen := Deferred(func() *Gen[int] {
		panicDefCalls++
		panic("deferred-setup-explosion")
	})
	spyDefPanic := newSpyTB(t, "TestDeferredPanicNotPoisonedOnFlakyReplay")
	Check(spyDefPanic, func(at *T) {
		_ = panicDefGen.Draw(at, "bad_panic_def")
	}, WithChecks(5), WithEnv(nil))
	spyDefPanic.requireFail(t, spyFailProperty, "panic: deferred-setup-explosion")
	if panicDefCalls < 2 {
		t.Fatalf("panicking Deferred callback ran %d times across search + flaky-replay, want >= 2", panicDefCalls)
	}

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
	if nilDefCalls != 4 {
		t.Fatalf("non-poisoning Deferred invoked nil-returning callback %d times across 2 (search+flaky) runs, want exact 4", nilDefCalls)
	}

	transientFault := true
	transientCalls := 0
	recTransientGen := Recursive(Just(41), func(*Gen[int]) *Gen[int] {
		transientCalls++
		if transientFault {
			panic("transient-recursive-init-boom")
		}
		return Just(42)
	})
	spyRecBoom := newSpyTB(t, "TestRecursiveTransientPanicFirstRun")
	Check(spyRecBoom, func(at *T) {
		_ = recTransientGen.Draw(at, "rt")
	}, WithChecks(20), WithSeed(7), WithShrinkTrials(0), WithEnv(nil))
	spyRecBoom.requireFail(t, spyFailProperty, "panic: transient-recursive-init-boom")

	transientFault = false
	beforeValidCalls := transientCalls
	spyRecRecovered := newSpyTB(t, "TestRecursiveTransientPanicRecoveredRun")
	Check(spyRecRecovered, func(at *T) {
		if got := recTransientGen.Draw(at, "rt"); got != 41 && got != 42 {
			at.Fatalf("got %d, want 41 or 42", got)
		}
	}, WithChecks(20), WithSeed(7), WithEnv(nil))
	spyRecRecovered.requirePass(t)
	if transientCalls != beforeValidCalls+1 {
		t.Fatalf("memoized Recursive invoked callback %d times after recovery, want exact 1", transientCalls-beforeValidCalls)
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

func TestDriverClosedPanicRefusalGuardAndHealthCheckMatrix(t *testing.T) {
	noopModel := func(*int) {}
	noopModelOut := func(*int) int { return 0 }
	noopExec := func(*T, *int) {}
	noopExecOut := func(*T, *int, int) {}
	noopGen := func(*int) *Gen[int] { return Just(1) }
	noopModelIn := func(*int, int) {}
	noopModelInOut := func(*int, int) int { return 0 }
	noopExecIn := func(*T, *int, int) {}
	noopExecInOut := func(*T, *int, int, int) {}

	// 1. Operation constructor & nil-receiver panics.
	assertPanics(t, "Op empty name", func() { _ = Op("", noopModel, noopExec) }, "Op requires non-empty name")
	assertPanics(t, "Op nil modelFn", func() { _ = Op[int, *int]("A", nil, noopExec) }, "Op requires non-nil modelFn")
	assertPanics(t, "Op nil execFn", func() { _ = Op[int, *int]("A", noopModel, nil) }, "Op requires non-nil execFn")

	assertPanics(t, "OpOut empty name", func() { _ = OpOut("", noopModelOut, noopExecOut) }, "OpOut requires non-empty name")
	assertPanics(t, "OpOut nil modelFn", func() { _ = OpOut[int, *int, int]("A", nil, noopExecOut) }, "OpOut requires non-nil modelFn")
	assertPanics(t, "OpOut nil execFn", func() { _ = OpOut[int, *int, int]("A", noopModelOut, nil) }, "OpOut requires non-nil execFn")

	assertPanics(t, "OpIn empty name", func() { _ = OpIn("", noopGen, noopModelIn, noopExecIn) }, "OpIn requires non-empty name")
	assertPanics(t, "OpIn nil genFn", func() { _ = OpIn[int, *int, int]("A", nil, noopModelIn, noopExecIn) }, "OpIn requires non-nil genFn")
	assertPanics(t, "OpIn nil modelFn", func() { _ = OpIn[int, *int, int]("A", noopGen, nil, noopExecIn) }, "OpIn requires non-nil modelFn")
	assertPanics(t, "OpIn nil execFn", func() { _ = OpIn[int, *int, int]("A", noopGen, noopModelIn, nil) }, "OpIn requires non-nil execFn")

	assertPanics(t, "OpInOut empty name", func() { _ = OpInOut("", noopGen, noopModelInOut, noopExecInOut) }, "OpInOut requires non-empty name")
	assertPanics(t, "OpInOut nil genFn", func() { _ = OpInOut[int, *int, int, int]("A", nil, noopModelInOut, noopExecInOut) }, "OpInOut requires non-nil genFn")
	assertPanics(t, "OpInOut nil modelFn", func() { _ = OpInOut[int, *int, int, int]("A", noopGen, nil, noopExecInOut) }, "OpInOut requires non-nil modelFn")
	assertPanics(t, "OpInOut nil execFn", func() { _ = OpInOut[int, *int, int, int]("A", noopGen, noopModelInOut, nil) }, "OpInOut requires non-nil execFn")

	var nilUnit *UnitOp[int, *int]
	var nilInput *InputOp[int, *int, int]
	zeroUnitPtr := &UnitOp[int, *int]{}
	zeroInputPtr := &InputOp[int, *int, int]{}
	zeroGenPtr := &Gen[int]{}
	assertPanics(t, "nil UnitOp.Weight", func() { _ = nilUnit.Weight(1) }, "UnitOp.Weight called on nil")
	assertPanics(t, "nil UnitOp.Pre", func() { _ = nilUnit.Pre(nil) }, "UnitOp.Pre called on nil")
	assertPanics(t, "nil UnitOp.Call", func() { _ = nilUnit.Call() }, "UnitOp.Call called on nil")
	assertPanics(t, "zero UnitOp.Weight", func() { _ = zeroUnitPtr.Weight(1) }, "UnitOp.Weight called on nil or uninitialized")
	assertPanics(t, "zero UnitOp.Pre", func() { _ = zeroUnitPtr.Pre(nil) }, "UnitOp.Pre called on nil or uninitialized")
	assertPanics(t, "zero UnitOp.Call", func() { _ = zeroUnitPtr.Call() }, "UnitOp.Call called on nil or uninitialized")
	assertPanics(t, "nil InputOp.Weight", func() { _ = nilInput.Weight(1) }, "InputOp.Weight called on nil")
	assertPanics(t, "nil InputOp.Pre", func() { _ = nilInput.Pre(nil) }, "InputOp.Pre called on nil")
	assertPanics(t, "nil InputOp.Format", func() { _ = nilInput.Format(nil) }, "InputOp.Format called on nil")
	assertPanics(t, "nil InputOp.Call", func() { _ = nilInput.Call(1) }, "InputOp.Call called on nil")
	assertPanics(t, "zero InputOp.Weight", func() { _ = zeroInputPtr.Weight(1) }, "InputOp.Weight called on nil or uninitialized")
	assertPanics(t, "zero InputOp.Pre", func() { _ = zeroInputPtr.Pre(nil) }, "InputOp.Pre called on nil or uninitialized")
	assertPanics(t, "zero InputOp.Format", func() { _ = zeroInputPtr.Format(nil) }, "InputOp.Format called on nil or uninitialized")
	assertPanics(t, "zero InputOp.Call", func() { _ = zeroInputPtr.Call(1) }, "InputOp.Call called on nil or uninitialized")

	// Zero-value &Gen[int]{} pointer rejected everywhere a nil *Gen is rejected!
	assertPanics(t, "zero Gen.Draw", func() { zeroGenPtr.Draw(nil, "x") }, "Draw called on nil or uninitialized *Gen")
	assertPanics(t, "zero Gen.Filter", func() { _ = zeroGenPtr.Filter(func(int) bool { return true }) }, "Filter called on nil or uninitialized *Gen")
	assertPanics(t, "Slice zero Gen", func() { _ = Slice(zeroGenPtr, 0, 2) }, "Slice requires non-nil element *Gen")
	assertPanics(t, "UniqueSlice zero Gen", func() { _ = UniqueSlice(zeroGenPtr, 0, 2) }, "UniqueSlice requires non-nil element *Gen")
	assertPanics(t, "MapOf zero key Gen", func() { _ = MapOf(zeroGenPtr, Just(1), 0, 2) }, "MapOf requires non-nil key *Gen")
	assertPanics(t, "MapOf zero val Gen", func() { _ = MapOf(Just(1), zeroGenPtr, 0, 2) }, "MapOf requires non-nil value *Gen")
	assertPanics(t, "Alt zero Gen", func() { _ = Alt(1, zeroGenPtr) }, "Alt requires non-nil *Gen")
	assertPanics(t, "OneOf zero Gen", func() { _ = OneOf(Just(1), zeroGenPtr) }, "OneOf received nil *Gen")
	assertPanics(t, "Map zero Gen", func() { _ = Map(zeroGenPtr, func(v int) int { return v }) }, "Map requires non-nil *Gen")
	assertPanics(t, "AssertShrinks zero Gen", func() {
		AssertShrinks(newSpyTB(t, "ZeroGenAS"), zeroGenPtr, func(int) bool { return true }, func(int) bool { return true })
	}, "AssertShrinks requires non-nil *Gen")
	spyZeroDef := newSpyTB(t, "TestDeferredZeroStructGenReturn")
	Check(spyZeroDef, func(at *T) {
		_ = Deferred(func() *Gen[int] { return zeroGenPtr }).Draw(at, "zd")
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	spyZeroDef.requireFail(t, spyFailProperty, "panic: assay: Deferred callback returned nil *Gen")

	zeroGenOp := OpIn("ZeroStructGen", func(*int) *Gen[int] { return zeroGenPtr }, noopModelIn, noopExecIn)
	zeroGenDrv := NewDriver([]Operation[int, *int]{zeroGenOp}, WithSteps(1, 1))
	spyZeroGenOp := newSpyTB(t, "TestDriverZeroStructGenFn")
	Check(spyZeroGenOp, zeroGenDrv.Property(func() int { return 0 }, func(*T) *int { v := 0; return &v }),
		WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	spyZeroGenOp.requireFail(t, spyFailProperty, `panic: assay: operation "ZeroStructGen" genFn returned nil *Gen`)

	// genFn(&m) returning nil *Gen at generation time panics loudly in both Run and GenPlan.
	nilGenOp := OpIn("NilGen", func(*int) *Gen[int] { return nil }, noopModelIn, noopExecIn)
	nilGenDrv := NewDriver([]Operation[int, *int]{nilGenOp}, WithSteps(1, 1))
	spyNilGenRun := newSpyTB(t, "TestDriverNilGenFnRun")
	Check(spyNilGenRun, nilGenDrv.Property(func() int { return 0 }, func(*T) *int { v := 0; return &v }),
		WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	spyNilGenRun.requireFail(t, spyFailProperty, `panic: assay: operation "NilGen" genFn returned nil *Gen`)

	spyNilGenPlan := newSpyTB(t, "TestDriverNilGenFnPlan")
	Check(spyNilGenPlan, func(at *T) {
		_ = nilGenDrv.GenPlan(func() int { return 0 }).Draw(at, "p")
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	spyNilGenPlan.requireFail(t, spyFailProperty, `panic: assay: operation "NilGen" genFn returned nil *Gen`)

	// 2. WithSteps, NewDriver, WithInvariant, and entry-point nil panics + uint64 weight sum positive control.
	assertPanics(t, "WithSteps min < 0", func() { _ = WithSteps(-1, 5) }, "WithSteps requires 0 <= min <= max")
	assertPanics(t, "WithSteps max < min", func() { _ = WithSteps(5, 4) }, "WithSteps requires 0 <= min <= max")

	validOp := Op("Inc", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ })
	assertPanics(t, "NewDriver nil option", func() {
		_ = NewDriver([]Operation[int, *int]{validOp}, nil)
	}, "nil DriverOption")
	assertPanics(t, "NewDriver empty ops", func() {
		_ = NewDriver[int, *int](nil)
	}, "NewDriver requires at least one Operation")
	assertPanics(t, "NewDriver untyped nil op", func() {
		_ = NewDriver([]Operation[int, *int]{validOp, nil})
	}, "NewDriver received nil Operation")
	assertPanics(t, "NewDriver typed nil UnitOp", func() {
		_ = NewDriver([]Operation[int, *int]{validOp, nilUnit})
	}, "NewDriver received nil Operation")
	assertPanics(t, "NewDriver typed nil InputOp", func() {
		_ = NewDriver([]Operation[int, *int]{validOp, nilInput})
	}, "NewDriver received nil Operation")
	assertPanics(t, "NewDriver zero-value &UnitOp{}", func() {
		_ = NewDriver([]Operation[int, *int]{validOp, zeroUnitPtr})
	}, "NewDriver received nil Operation")
	assertPanics(t, "NewDriver zero-value &InputOp{}", func() {
		_ = NewDriver([]Operation[int, *int]{validOp, zeroInputPtr})
	}, "NewDriver received nil Operation")
	assertPanics(t, "NewDriver duplicate op name", func() {
		_ = NewDriver([]Operation[int, *int]{validOp, Op("Inc", noopModel, noopExec)})
	}, `duplicate operation name "Inc"`)
	assertPanics(t, "NewDriver zero total weight", func() {
		_ = NewDriver([]Operation[int, *int]{validOp.Weight(0), Op("B", noopModel, noopExec).Weight(0)})
	}, "NewDriver requires positive total operation weight")

	// Paired positive control: 4 ops each with weight 1<<30 sum to 1<<32 (0 mod 2^32, > 0 in uint64) and MUST NOT panic!
	heavyDrv := NewDriver([]Operation[int, *int]{
		Op("H1", noopModel, noopExec).Weight(1 << 30),
		Op("H2", noopModel, noopExec).Weight(1 << 30),
		Op("H3", noopModel, noopExec).Weight(1 << 30),
		Op("H4", noopModel, noopExec).Weight(1 << 30),
	}, WithSteps(1, 1))
	spyHeavyDrv := newSpyTB(t, "TestDriverUint64TotalWeightNoWrap")
	Check(spyHeavyDrv, heavyDrv.Property(func() int { return 0 }, func(*T) *int { v := 0; return &v }),
		MustExhaust(4), WithEnv(nil))
	spyHeavyDrv.requirePass(t)

	validDrv := NewDriver([]Operation[int, *int]{validOp}, WithSteps(1, 2))
	var nilDrv *Driver[int, *int]
	zeroDrvPtr := &Driver[int, *int]{}
	assertPanics(t, "WithInvariant nil drv", func() {
		_ = WithInvariant(nilDrv, func(m *int) int { return *m }, func(*T, *int, int) {})
	}, "WithInvariant called on nil or uninitialized *Driver")
	assertPanics(t, "WithInvariant zero &Driver{}", func() {
		_ = WithInvariant(zeroDrvPtr, func(m *int) int { return *m }, func(*T, *int, int) {})
	}, "WithInvariant called on nil or uninitialized *Driver")
	assertPanics(t, "WithInvariant nil snapFn", func() {
		_ = WithInvariant[int, *int, int](validDrv, nil, func(*T, *int, int) {})
	}, "WithInvariant requires non-nil snapFn")
	assertPanics(t, "WithInvariant nil checkFn", func() {
		_ = WithInvariant[int, *int, int](validDrv, func(m *int) int { return *m }, nil)
	}, "WithInvariant requires non-nil checkFn")

	var leakedT *T
	spyLeak := newSpyTB(t, "CaptureInactiveTForDriver")
	Check(spyLeak, func(at *T) {
		leakedT = at
		_ = Bool().Draw(at, "b")
	}, WithChecks(1), WithEnv(nil))
	spyLeak.requirePass(t)

	m0, s0 := 0, 0
	assertPanics(t, "nil Driver.Run", func() { nilDrv.Run(leakedT, &m0, &s0) }, "Driver.Run called on nil")
	assertPanics(t, "zero &Driver{}.Run", func() { zeroDrvPtr.Run(leakedT, &m0, &s0) }, "Driver.Run called on nil or uninitialized")
	assertPanics(t, "Driver.Run nil T", func() { validDrv.Run(nil, &m0, &s0) }, "Driver.Run requires non-nil *T")
	assertPanics(t, "Driver.Run nil model", func() { validDrv.Run(leakedT, nil, &s0) }, "Driver.Run requires non-nil model")
	assertPanics(t, "Driver.Run inactive T", func() { validDrv.Run(leakedT, &m0, &s0) }, "Driver.Run called on inactive *T")

	assertPanics(t, "nil Driver.Property", func() {
		_ = nilDrv.Property(func() int { return 0 }, func(*T) *int { return &s0 })
	}, "Driver.Property called on nil")
	assertPanics(t, "zero &Driver{}.Property", func() {
		_ = zeroDrvPtr.Property(func() int { return 0 }, func(*T) *int { return &s0 })
	}, "Driver.Property called on nil or uninitialized")
	assertPanics(t, "Driver.Property nil newModel", func() {
		_ = validDrv.Property(nil, func(*T) *int { return &s0 })
	}, "Driver.Property requires non-nil newModel")
	assertPanics(t, "Driver.Property nil newSUT", func() {
		_ = validDrv.Property(func() int { return 0 }, nil)
	}, "Driver.Property requires non-nil newSUT")
	validProp := validDrv.Property(func() int { return 0 }, func(*T) *int { return &s0 })
	assertPanics(t, "Driver.Property(nil *T)", func() { validProp(nil) }, "Driver.Property invoked with nil *T")
	assertPanics(t, "Driver.Property(inactive *T)", func() { validProp(leakedT) }, "Driver.Property called on inactive *T")

	assertPanics(t, "nil Driver.GenPlan", func() { _ = nilDrv.GenPlan(func() int { return 0 }) }, "Driver.GenPlan called on nil")
	assertPanics(t, "zero &Driver{}.GenPlan", func() { _ = zeroDrvPtr.GenPlan(func() int { return 0 }) }, "Driver.GenPlan called on nil or uninitialized")
	assertPanics(t, "Driver.GenPlan nil newModel", func() { _ = validDrv.GenPlan(nil) }, "Driver.GenPlan requires non-nil newModel")

	assertPanics(t, "nil Driver.Replay", func() { nilDrv.Replay(spyLeak, &m0, &s0) }, "Driver.Replay called on nil")
	assertPanics(t, "zero &Driver{}.Replay", func() { zeroDrvPtr.Replay(spyLeak, &m0, &s0) }, "Driver.Replay called on nil or uninitialized")
	assertPanics(t, "Driver.Replay nil TB", func() { validDrv.Replay(nil, &m0, &s0) }, "Driver.Replay requires non-nil TB")
	assertPanics(t, "Driver.Replay nil model", func() { validDrv.Replay(spyLeak, nil, &s0) }, "Driver.Replay requires non-nil model")
	assertPanics(t, "Driver.Replay inactive *T", func() { validDrv.Replay(leakedT, &m0, &s0) }, "Driver callback invoked with nil or inactive *assay.T")

	assertPanics(t, "Plan.CheckInit nil TB", func() { (Plan[int, *int]{}).CheckInit(nil, &s0) }, "non-nil TB")
	assertPanics(t, "Plan.Run nil TB", func() { (Plan[int, *int]{}).Run(nil, &s0) }, "non-nil TB")
	assertPanics(t, "Step.Exec nil TB", func() { (Step[int, *int]{}).Exec(nil, &s0) }, "Step.Exec requires non-nil TB")
	assertPanics(t, "zero-value Step.Exec", func() { (Step[int, *int]{}).Exec(newSpyTB(t, "ZeroStep"), &s0) }, "Step.Exec called on zero-value Step")

	// Typed-nil (*T)(nil) passed as TB interface to Step.Exec, Plan.CheckInit, Plan.Run, and Driver.Replay
	// MUST panic with the clean inactive/nil *assay.T message rather than nil-dereferencing at.standalone!
	var typedNilAssayTB TB = (*T)(nil)
	var livePlanForNil Plan[int, *int]
	spyBuildLive := newSpyTB(t, "BuildLivePlanForTypedNilTB")
	Check(spyBuildLive, func(at *T) {
		livePlanForNil = validDrv.GenPlan(func() int { return 0 }).Draw(at, "lp")
	}, WithChecks(1), WithEnv(nil))
	spyBuildLive.requirePass(t)
	liveStepForNil := livePlanForNil.Steps()[0]
	assertPanics(t, "Step.Exec typed-nil *T", func() {
		liveStepForNil.Exec(typedNilAssayTB, &s0)
	}, "Driver callback invoked with nil or inactive *assay.T")
	assertPanics(t, "Plan.CheckInit typed-nil *T", func() {
		livePlanForNil.CheckInit(typedNilAssayTB, &s0)
	}, "Driver callback invoked with nil or inactive *assay.T")
	assertPanics(t, "Plan.Run typed-nil *T", func() {
		livePlanForNil.Run(typedNilAssayTB, &s0)
	}, "Driver callback invoked with nil or inactive *assay.T")
	assertPanics(t, "Driver.Replay typed-nil *T", func() {
		validDrv.Replay(typedNilAssayTB, &m0, &s0)
	}, "Driver callback invoked with nil or inactive *assay.T")

	// 3. Driver.Replay contract refusals & immediate halt on zero-value, foreign, modified-copy Call,
	// or false Pre(&m), verified on BOTH standalone TB and active *assay.T inside Check!
	regUnit := Op("Open", func(m *int) { *m = 1 }, func(_ *T, s *int) { *s++ }).
		Pre(func(m *int) bool { return *m == 0 })
	regInput := OpIn("Add", func(*int) *Gen[int] { return Just(1) }, func(m *int, v int) { *m += v }, func(_ *T, s *int, v int) { *s += v }).
		Pre(func(m *int) bool { return *m > 0 })
	foreignSameName := Op("Open", func(m *int) { *m = 1 }, func(_ *T, s *int) { *s++ })
	foreignDiffName := Op("Unregistered", func(m *int) { *m = 1 }, func(_ *T, s *int) { *s++ })
	repDrv := NewDriver([]Operation[int, *int]{regUnit, regInput})

	badCalls := []struct {
		name     string
		calls    []Call[int, *int]
		want     string
		wantHint bool
	}{
		{"zero_call", []Call[int, *int]{{}, regUnit.Call()}, "not a registered operation", false},
		{"foreign_diff_name", []Call[int, *int]{foreignDiffName.Call(), regInput.Call(5)}, "not a registered operation", false},
		{"foreign_same_name", []Call[int, *int]{foreignSameName.Call(), regInput.Call(5)}, "not a registered operation", true},
		{"modified_unit_weight", []Call[int, *int]{regUnit.Weight(2).Call(), regInput.Call(5)}, "not a registered operation", true},
		{"modified_unit_pre", []Call[int, *int]{regUnit.Pre(nil).Call(), regInput.Call(5)}, "not a registered operation", true},
		{"modified_input_weight", []Call[int, *int]{regUnit.Call(), regInput.Weight(3).Call(5)}, "not a registered operation", true},
		{"modified_input_pre", []Call[int, *int]{regUnit.Call(), regInput.Pre(nil).Call(5)}, "not a registered operation", true},
		{"modified_input_format", []Call[int, *int]{regUnit.Call(), regInput.Format(strconv.Itoa).Call(5)}, "not a registered operation", true},
		{"violated_pre", []Call[int, *int]{regInput.Call(5), regUnit.Call()}, "violated precondition Pre(&m)", false},
	}
	for _, bc := range badCalls {
		wantExec := 0
		if strings.HasPrefix(bc.name, "modified_input_") {
			wantExec = 1 // step 0 (regUnit) runs, then step 1 fails contract and halts immediately!
		}
		// Standalone TB (plus an extra trailing regInput.Call(99) to prove immediate halt even if outer TB doesn't Goexit):
		seq := append(slices.Clone(bc.calls), regInput.Call(99))
		stSpy := newSpyTB(t, "ReplayRefusalStandalone_"+bc.name)
		var stDone sync.WaitGroup
		stDone.Add(1)
		stSUT := 0
		go func() {
			defer stDone.Done()
			m := 0
			repDrv.Replay(stSpy, &m, &stSUT, seq...)
		}()
		stDone.Wait()
		stMsg := stSpy.requireFail(t, spyFailContract, bc.want)
		if strings.Contains(stMsg, replayModifierIdentityHint) != bc.wantHint {
			t.Fatalf("standalone Replay %s hint presence = %v, want %v:\n%s",
				bc.name, !bc.wantHint, bc.wantHint, stMsg)
		}
		if stSUT != wantExec {
			t.Fatalf("standalone Replay %s executed SUT=%d after refusal, want exact %d", bc.name, stSUT, wantExec)
		}

		// Active *assay.T inside Check (must fail as non-shrinkable contract error):
		actSpy := newSpyTB(t, "ReplayRefusalActive_"+bc.name)
		actSUT := 0
		st := Check(actSpy, func(at *T) {
			_ = Range(1, 100).Draw(at, "noise")
			m := 0
			actSUT = 0
			repDrv.Replay(at, &m, &actSUT, seq...)
		}, WithChecks(5), WithEnv(nil))
		actMsg := actSpy.requireFail(t, spyFailContract, bc.want)
		if strings.Contains(actMsg, replayModifierIdentityHint) != bc.wantHint {
			t.Fatalf("active Replay %s hint presence = %v, want %v:\n%s",
				bc.name, !bc.wantHint, bc.wantHint, actMsg)
		}
		if st.ShrinkTrials != 0 || actSUT != wantExec {
			t.Fatalf("active Replay %s shrunk (%d) or continued executing (sut=%d, want %d)",
				bc.name, st.ShrinkTrials, actSUT, wantExec)
		}
	}

	// 4. Unified draw-lock executor guard across all four Driver modes (Run, Property, GenPlan, Replay),
	// inside both execFn and checkFn, plus Helper()-marked standalone Replay and standalone/active/nested Cleanup!
	forbiddenActions := []struct {
		name string
		fn   func(*T)
		want string
	}{
		{"Draw", func(et *T) { _ = Bool().Draw(et, "illegal") }, "Draw is forbidden inside Driver executor or invariant callback"},
		{"Discard", func(et *T) { et.Discard("illegal") }, "Discard is forbidden inside Driver executor or invariant callback"},
		{"RequireReached", func(et *T) { et.RequireReached("illegal") }, "RequireReached must be called in the trial prologue before any Draw, Driver, or Cleanup execution"},
		{"DriverRun", func(et *T) { m, s := 0, 0; validDrv.Run(et, &m, &s) }, "Driver.Run is forbidden inside Driver executor or invariant callback"},
		{"DriverProperty", func(et *T) { validProp(et) }, "Driver.Property is forbidden inside Driver executor or invariant callback"},
	}
	runSyncStandalone := func(fn func()) {
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			fn()
		}()
		wg.Wait()
	}
	for _, fa := range forbiddenActions {
		for _, inInvariant := range []bool{false, true} {
			op := Op("Step", func(m *int) { *m++ }, func(et *T, s *int) {
				if !inInvariant {
					fa.fn(et)
				}
				*s++
			})
			d := NewDriver([]Operation[int, *int]{op}, WithSteps(1, 1))
			if inInvariant {
				d = WithInvariant(d, func(m *int) int { return *m }, func(et *T, _ *int, snap int) {
					if snap == 1 {
						fa.fn(et)
					}
				})
			}

			var capturedPlan Plan[int, *int]
			for _, modeCase := range []struct {
				tag  string
				prop func(*T)
			}{
				{"Run", func(at *T) { m, s := 0, 0; d.Run(at, &m, &s) }},
				{"Prop", d.Property(func() int { return 0 }, func(*T) *int { s := 0; return &s })},
				{"GenPlan", func(at *T) {
					capturedPlan = d.GenPlan(func() int { return 0 }).Draw(at, "p")
					s := 0
					capturedPlan.Run(at, &s)
				}},
				{"Replay", func(at *T) {
					_ = Just(0).Draw(at, "a")
					m, s := 0, 0
					d.Replay(at, &m, &s, op.Call())
				}},
			} {
				spy := newSpyTB(t, fmt.Sprintf("Guard_%s_%s_inv%v", modeCase.tag, fa.name, inInvariant))
				Check(spy, modeCase.prop, WithChecks(3), WithEnv(nil))
				spy.requireFail(t, spyFailContract, fa.want)
			}

			for _, stMode := range []struct {
				tag string
				run func(TB)
			}{
				{"GenPlanStandalone", func(tb TB) { s := 0; capturedPlan.Run(tb, &s) }},
				{"ReplayStandalone", func(tb TB) { m, s := 0, 0; d.Replay(tb, &m, &s, op.Call()) }},
			} {
				spy := newSpyTB(t, fmt.Sprintf("Guard_%s_%s_inv%v", stMode.tag, fa.name, inInvariant))
				runSyncStandalone(func() { stMode.run(spy) })
				spy.requireFail(t, spyFailContract, fa.want)
			}
		}

		// Helper()-marked standalone Replay callback and standalone/active/nested Cleanup callbacks:
		var hSpy *spyTB
		hOp := Op("HForbid_"+fa.name, noopModel, func(et *T, _ *int) { hSpy.Helper(); fa.fn(et) })
		hDrv := NewDriver([]Operation[int, *int]{hOp})
		hSpy = newSpyTB(t, "TestStandaloneHelperForbidden_"+fa.name)
		runSyncStandalone(func() { m, s := 0, 0; hDrv.Replay(hSpy, &m, &s, hOp.Call()) })
		hSpy.requireFail(t, spyFailContract, fa.want)

		bcOp := Op("BadClean_"+fa.name, noopModel, func(et *T, _ *int) { et.Cleanup(func() { fa.fn(et) }) })
		bcDrv := NewDriver([]Operation[int, *int]{bcOp}, WithSteps(1, 1))
		spyBC := newSpyTB(t, "TestStandaloneCleanupForbidden_"+fa.name)
		m, s := 0, 0
		bcDrv.Replay(spyBC, &m, &s, bcOp.Call())
		runSyncStandalone(spyBC.runCleanups)
		spyBC.requireFail(t, spyFailContract, fa.want)

		spyAC := newSpyTB(t, "TestActiveAssayTCleanupForbidden_"+fa.name)
		Check(spyAC, func(at *T) { m, s := 0, 0; bcDrv.Run(at, &m, &s) }, WithChecks(5), WithEnv(nil))
		spyAC.requireFail(t, spyFailContract, fa.want)

		acNestedOp := Op("ActiveNestedClean_"+fa.name, noopModel, func(et *T, _ *int) {
			et.Cleanup(func() { et.Cleanup(func() { fa.fn(et) }) })
		})
		acNestedDrv := NewDriver([]Operation[int, *int]{acNestedOp}, WithSteps(1, 1))
		spyACNested := newSpyTB(t, "TestActiveAssayTNestedCleanupForbidden_"+fa.name)
		Check(spyACNested, func(at *T) { m, s := 0, 0; acNestedDrv.Run(at, &m, &s) }, WithChecks(5), WithEnv(nil))
		spyACNested.requireFail(t, spyFailContract, fa.want)
	}

	// Standalone TB bridge across Plan.Run and Replay: OnFailure registered in step 0 fires when step 1 fails,
	// empty Event/Classify/Target/Verdict arguments panic, and valid Event/Classify/Target/Verdict/FlushRepro no-op cleanly!
	bridgeOp0 := Op("Setup", func(m *int) { *m = 1 }, func(et *T, _ *int) {
		et.Event("ev")
		et.Classify("cls", true)
		et.Target("tgt", 42)
		et.Verdict("verd")
		et.FlushRepro()
		et.OnFailure(func() string { return "step0-onfailure-diagnostic" })
	})
	bridgeOp1 := Op("FailStep", func(m *int) { *m = 2 }, func(et *T, _ *int) {
		et.Errorf("step1-boom")
	})
	bridgeDrv := NewDriver([]Operation[int, *int]{bridgeOp0, bridgeOp1})
	spyStBridge := newSpyTB(t, "TestDriverStandaloneMultiStepOnFailureAndNoOps")
	bm, bs := 0, 0
	bridgeDrv.Replay(spyStBridge, &bm, &bs, bridgeOp0.Call(), bridgeOp1.Call())
	if !spyStBridge.Failed() || !strings.Contains(spyStBridge.joinedLogs(), "step0-onfailure-diagnostic") {
		t.Fatalf("standalone Replay failed to fire step 0 OnFailure when step 1 failed: err=%s logs=%s",
			spyStBridge.joinedErrors(), spyStBridge.joinedLogs())
	}

	for _, emptyArgCheck := range []struct {
		name string
		fn   func(*T)
	}{
		{"Event_empty", func(et *T) { et.Event("") }},
		{"Classify_empty", func(et *T) { et.Classify("", true) }},
		{"Target_empty", func(et *T) { et.Target("", 1.0) }},
		{"Verdict_empty", func(et *T) { et.Verdict("") }},
	} {
		opEmpty := Op("BadArg", noopModel, func(et *T, _ *int) { emptyArgCheck.fn(et) })
		dEmpty := NewDriver([]Operation[int, *int]{opEmpty})
		assertPanics(t, "StandaloneReplay_"+emptyArgCheck.name, func() {
			m, s := 0, 0
			dEmpty.Replay(newSpyTB(t, "EmptyArg"), &m, &s, opEmpty.Call())
		}, "must not be empty")
	}

	// 5. MustExhaust non-shrinkable contract refusal on NewDriver(..., WithSwarm()) (both MaxSteps > 0 and MaxSteps == 0).
	for _, maxS := range []int{2, 0} {
		swDrv := NewDriver([]Operation[int, *int]{validOp}, WithSteps(0, maxS), WithSwarm())
		for _, mode := range []struct {
			tag  string
			prop func(*T)
		}{
			{"Run", func(at *T) { m, s := 0, 0; swDrv.Run(at, &m, &s) }},
			{"GenPlan", func(at *T) { _ = swDrv.GenPlan(func() int { return 0 }).Draw(at, "p") }},
		} {
			spy := newSpyTB(t, fmt.Sprintf("TestMustExhaustDriverSwarm%s_%d", mode.tag, maxS))
			Check(spy, mode.prop, MustExhaust(10), WithEnv(nil))
			spy.requireFail(t, spyFailContract, "Driver configured with WithSwarm() cannot be used under MustExhaust")
		}
	}

	neverEligOp := Op("Never", noopModel, noopExec).Pre(func(*int) bool { return false })
	vacDrv := NewDriver([]Operation[int, *int]{neverEligOp}, WithSteps(0, 4))
	zeroStepDrv := NewDriver([]Operation[int, *int]{validOp}, WithSteps(0, 0))
	vacFailInitDrv := WithInvariant(vacDrv, func(m *int) int { return *m }, func(et *T, _ *int, _ int) {
		et.Errorf("initial-invariant-broken")
	})
	vacMin1Drv := NewDriver([]Operation[int, *int]{neverEligOp}, WithSteps(1, 3))

	// 6. Forged ASSAY_REPLAY non-canonical early-stop length divergence control.
	var forgedTarget ir.TargetID
	runForgedEarlyProp := func(tb TB, env map[string]string) {
		Check(tb, func(at *T) {
			if env == nil {
				forgedTarget = at.env.id.targetID
			}
			m, s := 0, 0
			vacDrv.Run(at, &m, &s)
		}, WithChecks(1), mapEnv(env))
	}
	runForgedEarlyProp(newSpyTB(t, "TestDriverForgedEarlyStopReplayDivergence"), nil)
	forgedTok := ir.EncodeToken(ir.Token{
		Target: forgedTarget,
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(3),
			ir.PopSpanEvent(),
		},
	})
	spyForgedRep := newSpyTB(t, "TestDriverForgedEarlyStopReplayDivergence")
	runForgedEarlyProp(spyForgedRep, map[string]string{"ASSAY_REPLAY": forgedTok})
	spyForgedRep.requireFail(t, spyFailReplayDivergence, "exceeds early-stop step count")

	// 7. Standalone TB outerTB.Helper() frame attribution across Op, OpOut, OpIn, OpInOut, and WithInvariant
	// in Replay, Plan.Run, Plan.CheckInit, Step.Exec, and nested bridged Plan.Run/Replay, plus standalone Cleanup lifecycle.
	var activeHelperSpy *spyTB
	helperOp := Op("HOp", noopModel, func(et *T, _ *int) { activeHelperSpy.Helper(); et.Errorf("hop-err") })
	helperOpOut := OpOut("HOpOut", noopModelOut, func(et *T, _ *int, _ int) { activeHelperSpy.Helper(); et.Errorf("hopout-err") })
	helperOpIn := OpIn("HOpIn", noopGen, noopModelIn, func(et *T, _ *int, _ int) { activeHelperSpy.Helper(); et.Errorf("hopin-err") })
	helperOpInOut := OpInOut("HOpInOut", noopGen, noopModelInOut, func(et *T, _ *int, _, _ int) { activeHelperSpy.Helper(); et.Errorf("hopinout-err") })
	helperDrv := WithInvariant(
		NewDriver([]Operation[int, *int]{helperOp, helperOpOut, helperOpIn, helperOpInOut}, WithSteps(4, 4)),
		func(m *int) int { return *m },
		func(et *T, _ *int, _ int) { activeHelperSpy.Helper(); et.Errorf("hinv-err") },
	)

	var helperPlan Plan[int, *int]
	spyBuildHelperPlan := newSpyTB(t, "BuildHelperPlan")
	Check(spyBuildHelperPlan, func(at *T) {
		helperPlan = helperDrv.GenPlan(func() int { return 0 }).Draw(at, "hp")
	}, WithChecks(1), WithSeed(7), WithEnv(nil))
	spyBuildHelperPlan.requirePass(t)

	nestedStandaloneOp := Op("NestedBridge", func(*string) {}, func(et *T, _ *string) {
		activeHelperSpy.Helper()
		s, nm := 0, 0
		helperPlan.Run(et, &s)
		helperDrv.Replay(et, &nm, &s, helperOp.Call())
	})
	nestedStandaloneDrv := NewDriver([]Operation[string, *string]{nestedStandaloneOp}, WithSteps(1, 1))
	var outerStringPlan Plan[string, *string]
	spyBuildOuterStrPlan := newSpyTB(t, "BuildOuterStringPlan")
	Check(spyBuildOuterStrPlan, func(at *T) {
		outerStringPlan = nestedStandaloneDrv.GenPlan(func() string { return "" }).Draw(at, "osp")
	}, WithChecks(1), WithEnv(nil))
	spyBuildOuterStrPlan.requirePass(t)

	for _, hc := range []struct {
		name string
		run  func()
	}{
		{"TestStandaloneHelperChainReplay", func() {
			hm, hs := 0, 0
			helperDrv.Replay(activeHelperSpy, &hm, &hs, helperOp.Call(), helperOpOut.Call(), helperOpIn.Call(1), helperOpInOut.Call(2))
		}},
		{"TestStandaloneHelperChainPlanRun", func() {
			hs := 0
			helperPlan.Run(activeHelperSpy, &hs)
		}},
		{"TestStandaloneHelperChainCheckInitAndStepExec", func() {
			hs := 0
			helperPlan.CheckInit(activeHelperSpy, &hs)
			for _, st := range helperPlan.Steps() {
				st.Exec(activeHelperSpy, &hs)
			}
		}},
		{"TestNestedStandalonePlanRunAndReplayHelperChain", func() {
			nsStr := ""
			outerStringPlan.Run(activeHelperSpy, &nsStr)
		}},
	} {
		activeHelperSpy = newSpyTB(t, hc.name)
		hc.run()
		activeHelperSpy.requireCallerSitesExternal(t)
	}

	var cleanupEvents []string
	var stCapturedInExec *T
	stCleanupOp := Op("OpenWithCleanup",
		func(m *int) { *m++ },
		func(et *T, s *int) {
			stCapturedInExec = et
			*s++
			et.Cleanup(func() {
				if !et.active.Load() {
					panic("standalone *T inactive inside Cleanup")
				}
				et.Log("cleanup-outer-log")
				_, _ = et.Output().Write([]byte("cleanup-output\n"))
				_ = et.TempDir()
				et.Event("cleanup-event")
				cleanupEvents = append(cleanupEvents, "outer")
				et.Cleanup(func() {
					et.Logf("cleanup-nested-%d", *s)
					cleanupEvents = append(cleanupEvents, "nested")
				})
			})
		},
	)
	stCleanupDrv := NewDriver([]Operation[int, *int]{stCleanupOp}, WithSteps(1, 1))
	spyStClean := newSpyTB(t, "TestStandaloneCleanupReplayLifecycle")
	cm, cs := 0, 0
	stCleanupDrv.Replay(spyStClean, &cm, &cs, stCleanupOp.Call())
	if stCapturedInExec == nil || stCapturedInExec.active.Load() {
		t.Fatalf("standalone *T must be inactive between Replay return and Cleanup execution")
	}
	spyStClean.runCleanups()
	spyStClean.requirePass(t)
	spyStClean.requireCallerSitesExternal(t)
	if stCapturedInExec.active.Load() || !slices.Equal(cleanupEvents, []string{"outer", "nested"}) ||
		!strings.Contains(spyStClean.joinedLogs(), "cleanup-outer-log") ||
		!strings.Contains(spyStClean.joinedLogs(), "cleanup-nested-1") {
		t.Fatalf("standalone Cleanup LIFO or active lifecycle mismatch: events=%v logs=%q",
			cleanupEvents, spyStClean.joinedLogs())
	}

	t.Run("RealTestingTStandaloneCleanup", func(subT *testing.T) {
		rm, rs := 0, 0
		stCleanupDrv.Replay(subT, &rm, &rs, stCleanupOp.Call())
	})

	stCleanFailOp := Op("OpenFailOnClose",
		func(m *int) { *m++ },
		func(et *T, _ *int) {
			et.OnFailure(func() string { return "exec-on-failure-diag" })
			et.Cleanup(func() {
				et.OnFailure(func() string { return "cleanup-on-failure-diag" })
				et.Errorf("close-failed-in-cleanup")
			})
		},
	)
	stCleanFailDrv := NewDriver([]Operation[int, *int]{stCleanFailOp}, WithSteps(1, 1))
	var stCleanFailPlan Plan[int, *int]
	spyBuildCFPlan := newSpyTB(t, "BuildStandaloneCleanFailPlan")
	Check(spyBuildCFPlan, func(at *T) {
		stCleanFailPlan = stCleanFailDrv.GenPlan(func() int { return 0 }).Draw(at, "cfp")
	}, WithChecks(1), WithEnv(nil))
	spyBuildCFPlan.requirePass(t)

	spyStCleanFail := newSpyTB(t, "TestStandaloneCleanupFailureFiresOnFailure")
	cfs := 0
	stCleanFailPlan.Run(spyStCleanFail, &cfs)
	if spyStCleanFail.Failed() {
		t.Fatalf("Plan.Run failed prematurely before Cleanup executed")
	}
	spyStCleanFail.runCleanups()
	spyStCleanFail.requireCallerSitesExternal(t)
	if !spyStCleanFail.Failed() ||
		!strings.Contains(spyStCleanFail.joinedErrors(), "close-failed-in-cleanup") ||
		strings.Count(spyStCleanFail.joinedLogs(), "exec-on-failure-diag") != 1 ||
		strings.Count(spyStCleanFail.joinedLogs(), "cleanup-on-failure-diag") != 1 {
		t.Fatalf("standalone Cleanup failure missed error or OnFailure diagnostics: errs=%q logs=%q",
			spyStCleanFail.joinedErrors(), spyStCleanFail.joinedLogs())
	}

	// Ordinary trial at.Cleanup registered outside execFn/checkFn observes restored execGuardDepth == 0.
	var ordinaryCleanupDraws int
	restoreCleanDrv := NewDriver([]Operation[int, *int]{
		Op("RestoreGuardAfterExecCleanup", noopModel, func(et *T, s *int) { et.Cleanup(func() { *s += 10 }) }),
	}, WithSteps(1, 1))
	spyRestoreClean := newSpyTB(t, "TestActiveAssayTExecCleanupRestoresDepthForOrdinaryCleanup")
	stRestore := Check(spyRestoreClean, func(at *T) {
		at.Cleanup(func() {
			_ = Bool().Draw(at, "post_exec_cleanup_draw")
			ordinaryCleanupDraws++
		})
		m, s := 0, 0
		restoreCleanDrv.Run(at, &m, &s)
	}, WithChecks(5), WithSeed(91), WithEnv(nil))
	spyRestoreClean.requirePass(t)
	if !stRestore.Exhausted || stRestore.Checks != 2 || ordinaryCleanupDraws != 2 {
		t.Fatalf("ordinary Cleanup draws = %d (stats=%+v), want Exhausted=true Checks=2 draws=2",
			ordinaryCleanupDraws, stRestore)
	}

	// Standalone direct outerTB.Errorf during Replay latches failure so Cleanup-registered OnFailure callbacks fire.
	spyDirectOuter := newSpyTB(t, "TestStandaloneDirectOuterFailureLatchesForCleanupOnFailure")
	directOuterOp := Op("DirectOuterErr", noopModel, func(et *T, _ *int) {
		et.runStandaloneScope(func() { spyDirectOuter.Errorf("direct-outer-err") })
		et.Cleanup(func() {
			if !et.Failed() {
				t.Errorf("standalone *T did not report Failed() after direct outerTB failure")
			}
			et.OnFailure(func() string { return "latched-cleanup-diag" })
		})
		et.Cleanup(func() { et.Log("first-lifo-cleanup-pass") })
	})
	directOuterDrv := NewDriver([]Operation[int, *int]{directOuterOp}, WithSteps(1, 1))
	dom, dos := 0, 0
	directOuterDrv.Replay(spyDirectOuter, &dom, &dos, directOuterOp.Call())
	spyDirectOuter.runCleanups()
	if !strings.Contains(spyDirectOuter.joinedLogs(), "latched-cleanup-diag") {
		t.Fatalf("Cleanup-registered OnFailure dropped after direct outerTB error: logs=%q",
			spyDirectOuter.joinedLogs())
	}

	// 8. Declarative Driver healthcheck, stateful-vacuity, and cross-trial/per-trial lineage matrix.
	mkFactoryDriver := func(eligible bool) *Driver[int, *int] {
		op := Op("SameNameOp", noopModel, noopExec).Pre(func(*int) bool { return eligible })
		return WithInvariant(NewDriver([]Operation[int, *int]{op}, WithSteps(0, 3)),
			func(m *int) int { return *m },
			func(*T, *int, int) {})
	}
	dPreActive := mkFactoryDriver(true)
	dPreVacuous := mkFactoryDriver(false)

	mkHost1HitFactory := func(eligible bool) *Driver[int, *int] {
		op := Op("Host1HitOp", noopModel, noopExec).Pre(func(*int) bool { return eligible })
		return NewDriver([]Operation[int, *int]{op}, WithSteps(1, 1))
	}
	dHost1Act := mkHost1HitFactory(true)
	dHost1Vac := mkHost1HitFactory(false)

	mkModelGatedFactory := func() *Driver[int, *int] {
		op := Op("GatedOp", noopModel, noopExec).Pre(func(m *int) bool { return *m > 0 })
		return NewDriver([]Operation[int, *int]{op}, WithSteps(0, 3))
	}
	dCond1 := mkModelGatedFactory()
	dCond2 := mkModelGatedFactory()

	condBaseOp := Op("CondOp", noopModel, noopExec).Pre(func(m *int) bool { return *m > 0 })
	sharedBaseDrv := NewDriver([]Operation[int, *int]{condBaseOp}, WithSteps(0, 3))
	derivedActive := WithInvariant(sharedBaseDrv, func(m *int) int { return *m }, func(*T, *int, int) {})
	derivedVacuous := WithInvariant(sharedBaseDrv, func(m *int) int { return *m }, func(*T, *int, int) {})

	mkLazyPlan := func(initModel int) *Gen[Plan[int, *int]] {
		return Deferred(func() *Gen[Plan[int, *int]] {
			op := Op("LazyGated", noopModel, noopExec).Pre(func(m *int) bool { return *m > 0 })
			return NewDriver([]Operation[int, *int]{op}, WithSteps(0, 3)).GenPlan(func() int { return initModel })
		})
	}
	lazyPlanActive := mkLazyPlan(1)
	lazyPlanVacuous := mkLazyPlan(0)

	mkLazy1HitPlan := func(initModel int) *Gen[Plan[int, *int]] {
		return Deferred(func() *Gen[Plan[int, *int]] {
			op := Op("Lazy1HitGated", noopModel, noopExec).Pre(func(m *int) bool { return *m > 0 })
			return NewDriver([]Operation[int, *int]{op}, WithSteps(1, 1)).GenPlan(func() int { return initModel })
		})
	}
	lazy1HitAct := mkLazy1HitPlan(1)
	lazy1HitVac := mkLazy1HitPlan(0)

	var dynLazyModel int
	mkDynLazyPlan := func() *Gen[Plan[int, *int]] {
		return Deferred(func() *Gen[Plan[int, *int]] {
			op := Op("DynLazyGated", noopModel, noopExec).Pre(func(m *int) bool { return *m > 0 })
			return NewDriver([]Operation[int, *int]{op}, WithSteps(0, 3)).GenPlan(func() int { return dynLazyModel })
		})
	}
	dynLazy1 := mkDynLazyPlan()
	dynLazy2 := mkDynLazyPlan()

	var buildDeepSeparateGoroutineDriver func(depth, minS int) *Driver[int, *int]
	buildDeepSeparateGoroutineDriver = func(depth, minS int) *Driver[int, *int] {
		if depth > 0 {
			return buildDeepSeparateGoroutineDriver(depth-1, minS)
		}
		return NewDriver([]Operation[int, *int]{validOp}, WithSteps(minS, 3))
	}

	var dOnceActive, dOnceVacuous *Driver[int, *int]
	var onceInit sync.Once
	var dOnceCond1, dOnceCond2 *Driver[int, *int]
	var onceCond sync.Once
	var dOnce1Act, dOnce1Vac *Driver[int, *int]
	var once1Hit sync.Once
	mkOnce1Hit := func(elig bool) *Driver[int, *int] {
		op := Op("Once1HitOp", noopModel, noopExec).Pre(func(*int) bool { return elig })
		return NewDriver([]Operation[int, *int]{op}, WithSteps(1, 1))
	}

	healthyStepDrv := NewDriver([]Operation[int, *int]{validOp}, WithSteps(0, 4))
	healthyFilteredPlanG := healthyStepDrv.GenPlan(func() int { return 0 }).
		Filter(func(p Plan[int, *int]) bool { return len(p.Steps()) >= 2 })
	unrewoundVacPlanG := vacDrv.GenPlan(func() int { return 0 })
	recoveringOneOfVacG := OneOf(
		healthyStepDrv.GenPlan(func() int { return 0 }),
		vacDrv.GenPlan(func() int { return 0 }),
	).Filter(func(p Plan[int, *int]) bool { return len(p.Steps()) > 0 })
	sliceFiltMin0G := Slice(NewDriver([]Operation[int, *int]{validOp}, WithSteps(0, 2)).GenPlan(func() int { return 0 }), 1, 2).
		Filter(func(ps []Plan[int, *int]) bool { return len(ps) == 1 })
	sliceFiltMin1G := Slice(NewDriver([]Operation[int, *int]{validOp}, WithSteps(1, 2)).GenPlan(func() int { return 0 }), 1, 2).
		Filter(func(ps []Plan[int, *int]) bool { return len(ps) == 1 })
	sliceUnfilteredG := Slice(NewDriver([]Operation[int, *int]{validOp}, WithSteps(0, 20)).GenPlan(func() int { return 0 }), 1, 20)

	sharedModelGatedDrv := NewDriver([]Operation[int, *int]{
		Op("SharedGated", noopModel, noopExec).Pre(func(m *int) bool { return *m > 0 }),
	}, WithSteps(0, 3))
	mkSharedPlan := func(initM int) *Gen[Plan[int, *int]] {
		return sharedModelGatedDrv.GenPlan(func() int { return initM })
	}
	sharedPlanAct := mkSharedPlan(1)
	sharedPlanVac := mkSharedPlan(0)
	healthyMin1Drv := NewDriver([]Operation[int, *int]{validOp}, WithSteps(1, 2))

	var dPromoted *Driver[int, *int]
	promoTrial := 0
	var dBackdate *Driver[int, *int]
	backdateTrial := 0

	suiteSyncOK := &testMethodValueDriverSuite{elig: true, async: false}
	suiteSyncVac := &testMethodValueDriverSuite{elig: false, async: false}
	suiteAsyncOK := &testMethodValueDriverSuite{elig: true, async: true}
	suiteAsyncVac := &testMethodValueDriverSuite{elig: false, async: true}

	c5 := []Option{WithChecks(5), WithEnv(nil)}
	c20s77 := []Option{WithChecks(20), WithSeed(77), WithEnv(nil)}
	c20s101 := []Option{WithChecks(20), WithSeed(101), WithEnv(nil)}
	c20s123 := []Option{WithChecks(20), WithSeed(123), WithEnv(nil)}
	c20s303 := []Option{WithChecks(20), WithSeed(303), WithEnv(nil)}
	c20s321 := []Option{WithChecks(20), WithSeed(321), WithEnv(nil)}
	me10 := []Option{MustExhaust(10), WithEnv(nil)}

	for _, vc := range []struct {
		name     string
		opts     []Option
		prop     func(*T)
		wantKind spyFailKind
		wantSub  string
		post     func(Stats)
	}{
		{"ZeroDrawVacuityReplayOnly", c5, func(at *T) { m, s := 0, 0; validDrv.Replay(at, &m, &s, validOp.Call()) }, spyFailHealthZeroDraw, "zero-draw-vacuity", nil},
		{"ZeroMaxStepsDriverPasses", c5, func(at *T) { m, s := 0, 0; zeroStepDrv.Run(at, &m, &s) }, spyPass, "", nil},
		{"StatefulVacuityDriverRun", c5, func(at *T) { m, s := 0, 0; vacDrv.Run(at, &m, &s) }, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"StatefulVacuityDriverGenPlan", c5, func(at *T) { s := 0; vacDrv.GenPlan(func() int { return 0 }).Draw(at, "vp").Run(at, &s) }, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"StatefulVacuityPhase2", c5, func(at *T) { m, s := 0, 0; validDrv.Run(at, &m, &s); vacDrv.Run(at, &m, &s) }, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"StatefulVacuityDoesNotMaskInitFailure", c5, func(at *T) { m, s := 0, 0; vacFailInitDrv.Run(at, &m, &s) }, spyFailProperty, "initial-invariant-broken", nil},
		{"DriverDiscardExhaustionAttribution", c5, func(at *T) { m, s := 0, 0; vacMin1Drv.Run(at, &m, &s) }, spyFailHealthDiscardExhaustion, "driver-ineligible@", nil},
		{"PreConstructedSameFactoryLineVacuity", c20s123, func(at *T) {
			m, s := 0, 0
			if Bool().Draw(at, "coin") {
				dPreActive.Run(at, &m, &s)
			} else {
				dPreVacuous.Run(at, &m, &s)
			}
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"PreConstructedHostGoroutineOneHitMustExhaust", me10, func(at *T) {
			m, s := 0, 0
			if Bool().Draw(at, "coin") {
				dHost1Act.Run(at, &m, &s)
			} else {
				dHost1Vac.Run(at, &m, &s)
			}
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"PerTrialSameFactoryLineAggregates", c20s123, func(at *T) {
			m, s := 0, 0
			mkFactoryDriver(Bool().Draw(at, "elig")).Run(at, &m, &s)
		}, spyPass, "", nil},
		{"IntraTrialSequentialSameFactoryLinePhase1", []Option{WithChecks(5), WithSeed(9), WithEnv(nil)}, func(at *T) {
			m1, m2, s := 0, 0, 0
			dPreActive.Run(at, &m1, &s)
			dPreVacuous.Run(at, &m2, &s)
		}, spyFailHealthStatefulVacuity, "Driver phase #1 (MaxSteps=3)", nil},
		{"IntraTrialConditionalSameFactoryLineNoCollision", c20s77, func(at *T) {
			s, m2 := 0, 1
			if Bool().Draw(at, "coin") {
				m1 := 1
				dCond1.Run(at, &m1, &s)
				m2 = 0
			}
			dCond2.Run(at, &m2, &s)
		}, spyPass, "", nil},
		{"BranchedDistinctCallSitesSameDriverPhase2", c20s77, func(at *T) {
			s := 0
			if Bool().Draw(at, "coin") {
				m2 := 0
				dCond2.Run(at, &m2, &s)
			} else {
				m2 := 1
				dCond2.Run(at, &m2, &s)
			}
		}, spyFailHealthStatefulVacuity, "Driver phase #2 (MaxSteps=3)", nil},
		{"PreConstructedWithInvariantSharedBaseVacuity", c20s321, func(at *T) {
			s := 0
			if Bool().Draw(at, "coin") {
				m := 1
				derivedActive.Run(at, &m, &s)
			} else {
				m := 0
				derivedVacuous.Run(at, &m, &s)
			}
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"OnTrialBaseVsWithInvariantVacuity", c20s321, func(at *T) {
			s := 0
			if Bool().Draw(at, "coin") {
				m := 1
				sharedBaseDrv.Run(at, &m, &s)
			} else {
				m := 0
				WithInvariant(sharedBaseDrv, func(m *int) int { return *m }, func(*T, *int, int) {}).Run(at, &m, &s)
			}
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"OnTrialTwoWithInvariantSitesVacuity", c20s321, func(at *T) {
			s := 0
			if Bool().Draw(at, "coin") {
				m := 1
				WithInvariant(sharedBaseDrv, func(m *int) int { return *m }, func(*T, *int, int) {}).Run(at, &m, &s)
			} else {
				m := 0
				WithInvariant(sharedBaseDrv, func(m *int) int { return *m }, func(*T, *int, int) {}).Run(at, &m, &s)
			}
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"OnTrialWithInvariantPreservesPreConstructedInstID", c20s321, func(at *T) {
			m, s := 0, 0
			chosen := dPreActive
			if !Bool().Draw(at, "coin") {
				chosen = dPreVacuous
			}
			WithInvariant(chosen, func(m *int) int { return *m }, func(*T, *int, int) {}).Run(at, &m, &s)
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"DeferredLazyGenPlanVacuity", c20s77, func(at *T) {
			s := 0
			if Bool().Draw(at, "coin") {
				lazyPlanActive.Draw(at, "pa").Run(at, &s)
			} else {
				lazyPlanVacuous.Draw(at, "pv").Run(at, &s)
			}
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"DeferredLazyOneHitMustExhaustVacuity", me10, func(at *T) {
			s := 0
			if Bool().Draw(at, "coin") {
				lazy1HitAct.Draw(at, "pa1").Run(at, &s)
			} else {
				lazy1HitVac.Draw(at, "pv1").Run(at, &s)
			}
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"DeferredLazyConditionalNoOrdinalCollision", c20s77, func(at *T) {
			s := 0
			if Bool().Draw(at, "coin") {
				dynLazyModel = 1
				dynLazy1.Draw(at, "p1").Run(at, &s)
				dynLazyModel = 0
			} else {
				dynLazyModel = 1
			}
			dynLazy2.Draw(at, "p2").Run(at, &s)
		}, spyPass, "", nil},
		{"PerTrialDeferredGenPlanAggregates", c20s77, func(at *T) {
			elig := Bool().Draw(at, "elig")
			perTrialDef := Deferred(func() *Gen[Plan[int, *int]] {
				op := Op("PerTrialDefOp", noopModel, noopExec).Pre(func(*int) bool { return elig })
				return NewDriver([]Operation[int, *int]{op}, WithSteps(0, 3)).GenPlan(func() int { return 0 })
			})
			s := 0
			perTrialDef.Draw(at, "ptd").Run(at, &s)
		}, spyPass, "", nil},
		{"NestedMetaCheckDriverPhaseIsolation", []Option{WithChecks(1), WithEnv(nil)}, func(outer *T) {
			_ = Just(0).Draw(outer, "meta_anchor")
			innerActive, innerVacuous := mkFactoryDriver(true), mkFactoryDriver(false)
			spyInnerVac := newSpyTB(nil, "NestedInnerVac")
			Check(spyInnerVac, func(inner *T) {
				m, s := 0, 0
				if Bool().Draw(inner, "coin") {
					innerActive.Run(inner, &m, &s)
				} else {
					innerVacuous.Run(inner, &m, &s)
				}
			}, WithChecks(12), WithSeed(55), WithEnv(nil))
			if spyInnerVac.failureKind() != spyFailHealthStatefulVacuity {
				outer.Fatalf("nested inner Check missed stateful-vacuity: kind=%v err=%s",
					spyInnerVac.failureKind(), spyInnerVac.joinedErrors())
			}
			innerCond1, innerCond2 := mkModelGatedFactory(), mkModelGatedFactory()
			spyInnerCondOK := newSpyTB(nil, "NestedInnerCondOK")
			Check(spyInnerCondOK, func(inner *T) {
				s, m2 := 0, 1
				if Bool().Draw(inner, "coin") {
					m1 := 1
					innerCond1.Run(inner, &m1, &s)
					m2 = 0
				}
				innerCond2.Run(inner, &m2, &s)
			}, WithChecks(12), WithSeed(55), WithEnv(nil))
			if spyInnerCondOK.Failed() {
				outer.Fatalf("nested inner Check false ordinal collision: %s", spyInnerCondOK.joinedErrors())
			}
		}, spyPass, "", nil},
		{"SeparateGoroutineNewDriverActivePasses", c20s101, func(at *T) {
			ch := make(chan *Driver[int, *int], 1)
			go func() { ch <- buildDeepSeparateGoroutineDriver(40, 1) }()
			m, s := 0, 0
			(<-ch).Run(at, &m, &s)
		}, spyPass, "", nil},
		{"SeparateGoroutineNewDriverZeroStepFailsVacuity", c20s101, func(at *T) {
			ch := make(chan *Driver[int, *int], 1)
			go func() { ch <- buildDeepSeparateGoroutineDriver(40, 0) }()
			m, s := 0, 0
			(<-ch).Run(at, &m, &s)
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"TopLevelHelperAsyncDriverPasses", c20s101, func(at *T) {
			m, s := 0, 0
			testBuildDriverAsyncHelper(true).Run(at, &m, &s)
		}, spyPass, "", nil},
		{"TopLevelHelperAsyncDriverVacuousFails", c20s101, func(at *T) {
			m, s := 0, 0
			testBuildDriverAsyncHelper(false).Run(at, &m, &s)
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"MethodValuePropSyncPasses", []Option{WithChecks(20), WithSeed(102), WithEnv(nil)}, suiteSyncOK.prop, spyPass, "", nil},
		{"MethodValuePropSyncVacuousFails", []Option{WithChecks(20), WithSeed(102), WithEnv(nil)}, suiteSyncVac.prop, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"MethodValuePropAsyncPasses", []Option{WithChecks(20), WithSeed(102), WithEnv(nil)}, suiteAsyncOK.prop, spyPass, "", nil},
		{"MethodValuePropAsyncVacuousFails", []Option{WithChecks(20), WithSeed(102), WithEnv(nil)}, suiteAsyncVac.prop, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"SyncOnceInPropCrossTrialVacuity", c20s303, func(at *T) {
			onceInit.Do(func() { dOnceActive, dOnceVacuous = mkFactoryDriver(true), mkFactoryDriver(false) })
			m, s := 0, 0
			if Range(1, 20).Draw(at, "pick") == 1 {
				dOnceVacuous.Run(at, &m, &s)
			} else {
				dOnceActive.Run(at, &m, &s)
			}
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"SyncOnceInPropConditionalNoCollision", c20s303, func(at *T) {
			onceCond.Do(func() { dOnceCond1, dOnceCond2 = mkModelGatedFactory(), mkModelGatedFactory() })
			s, m2 := 0, 1
			if Bool().Draw(at, "coin") {
				m1 := 1
				dOnceCond1.Run(at, &m1, &s)
				m2 = 0
			}
			dOnceCond2.Run(at, &m2, &s)
		}, spyPass, "", nil},
		{"SyncOnceInPropOneHitMustExhaustVacuity", me10, func(at *T) {
			once1Hit.Do(func() { dOnce1Act, dOnce1Vac = mkOnce1Hit(true), mkOnce1Hit(false) })
			m, s := 0, 0
			if Bool().Draw(at, "coin") {
				dOnce1Act.Run(at, &m, &s)
			} else {
				dOnce1Vac.Run(at, &m, &s)
			}
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"PerTrialVariableMaxStepsPromotesAndFailsVacuity", []Option{WithChecks(12), WithSeed(404), WithEnv(nil)}, func(at *T) {
			d := NewDriver([]Operation[int, *int]{neverEligOp}, WithSteps(0, Range(0, 3).Draw(at, "mx")))
			m, s := 0, 0
			d.Run(at, &m, &s)
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"FilterWrappedHealthyGenPlanPasses", []Option{WithChecks(15), WithSeed(505), WithEnv(nil)}, func(at *T) {
			s := 0
			healthyFilteredPlanG.Draw(at, "hfp").Run(at, &s)
		}, spyPass, "", nil},
		{"UnrewoundVacuousGenPlanAutoFails", []Option{WithChecks(20), WithSeed(505), WithEnv(nil)}, func(at *T) {
			if Bool().Draw(at, "run_vac") {
				s := 0
				unrewoundVacPlanG.Draw(at, "vfp").Run(at, &s)
			} else {
				_ = Range(1, 4).Draw(at, "other")
			}
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"UnrewoundVacuousGenPlanMustExhaustFails", []Option{MustExhaust(50), WithEnv(nil)}, func(at *T) {
			if Bool().Draw(at, "run_vac") {
				s := 0
				unrewoundVacPlanG.Draw(at, "vfp").Run(at, &s)
			} else {
				_ = Range(1, 4).Draw(at, "other")
			}
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"FilterOneOfExcludesRolledBackRejectedGenPlan", []Option{WithChecks(20), WithSeed(506), WithEnv(nil)}, func(at *T) {
			s := 0
			recoveringOneOfVacG.Draw(at, "rofp").Run(at, &s)
		}, spyPass, "", nil},
		{"SliceGenPlanFilterLen1PassesMin0", []Option{WithChecks(12), WithSeed(507), WithEnv(nil)}, func(at *T) {
			s := 0
			for _, p := range sliceFiltMin0G.Draw(at, "ps") {
				p.Run(at, &s)
			}
		}, spyPass, "", nil},
		{"SliceGenPlanFilterLen1PassesMin1", []Option{WithChecks(12), WithSeed(507), WithEnv(nil)}, func(at *T) {
			s := 0
			for _, p := range sliceFiltMin1G.Draw(at, "ps") {
				p.Run(at, &s)
			}
		}, spyPass, "", nil},
		{"SliceGenPlanUnfilteredPasses", []Option{WithChecks(12), WithSeed(508), WithEnv(nil)}, func(at *T) {
			s := 0
			for _, p := range sliceUnfilteredG.Draw(at, "ups") {
				p.Run(at, &s)
			}
		}, spyPass, "", nil},
		{"SharedDriverDistinctGenPlanVacuity", []Option{WithChecks(15), WithSeed(509), WithEnv(nil)}, func(at *T) {
			s := 0
			if Bool().Draw(at, "coin") {
				sharedPlanAct.Draw(at, "spa").Run(at, &s)
			} else {
				sharedPlanVac.Draw(at, "spv").Run(at, &s)
			}
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"SequentialPerTrialSharedDriverGenPlanVacuity", []Option{WithChecks(5), WithSeed(510), WithEnv(nil)}, func(at *T) {
			s := 0
			mkSharedPlan(1).Draw(at, "p1").Run(at, &s)
			mkSharedPlan(0).Draw(at, "p2").Run(at, &s)
		}, spyFailHealthStatefulVacuity, "Driver phase #1 (MaxSteps=3)", nil},
		{"SameDriverTwoSequentialSitesPhase2", []Option{WithChecks(5), WithSeed(510), WithEnv(nil)}, func(at *T) {
			m1, m2, s := 1, 0, 0
			sharedModelGatedDrv.Run(at, &m1, &s)
			sharedModelGatedDrv.Run(at, &m2, &s)
		}, spyFailHealthStatefulVacuity, "Driver phase #2 (MaxSteps=3)", nil},
		{"DriverOnlyOnDiscardedTrialsFailsStatefulVacuity", []Option{MustExhaust(20), WithEnv(nil)}, func(at *T) {
			if Bool().Draw(at, "b") {
				m, s := 0, 0
				healthyMin1Drv.Run(at, &m, &s)
				at.Discard("downstream")
			} else {
				_ = Range(1, 4).Draw(at, "x")
			}
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", func(st Stats) {
			if len(st.Driver.Executed) != 0 {
				t.Fatalf("discarded Driver.Run leaked into Stats.Driver.Executed: %+v", st.Driver)
			}
		}},
		{"PerTrialDeferredEvaluatedInInnerThenOuterCheckPasses", []Option{WithChecks(12), WithSeed(602), WithEnv(nil)}, func(outer *T) {
			planGen := Deferred(func() *Gen[Plan[int, *int]] {
				return NewDriver([]Operation[int, *int]{validOp}, WithSteps(0, 2)).GenPlan(func() int { return 0 })
			})
			innerSpy := newSpyTB(nil, "InnerEvalOuterDeferred")
			Check(innerSpy, func(inner *T) {
				s := 0
				planGen.Draw(inner, "p_in").Run(inner, &s)
			}, WithChecks(8), WithSeed(601), WithEnv(nil))
			if innerSpy.Failed() {
				outer.Fatalf("inner Check failed on outer Deferred: %s", innerSpy.joinedErrors())
			}
			sOut := 0
			planGen.Draw(outer, "p_out").Run(outer, &sOut)
		}, spyPass, "", nil},
		{"SeparateGoroutineDeferredActivePasses", []Option{WithChecks(12), WithSeed(603), WithEnv(nil)}, func(at *T) {
			ch := make(chan *Gen[Plan[int, *int]], 1)
			go func() {
				ch <- Deferred(func() *Gen[Plan[int, *int]] {
					return NewDriver([]Operation[int, *int]{validOp}, WithSteps(1, 2)).GenPlan(func() int { return 0 })
				})
			}()
			s := 0
			(<-ch).Draw(at, "agd").Run(at, &s)
		}, spyPass, "", nil},
		{"SeparateGoroutineDeferredZeroStepFailsVacuity", []Option{WithChecks(12), WithSeed(603), WithEnv(nil)}, func(at *T) {
			ch := make(chan *Gen[Plan[int, *int]], 1)
			go func() {
				ch <- Deferred(func() *Gen[Plan[int, *int]] {
					return NewDriver([]Operation[int, *int]{validOp}, WithSteps(0, 2)).GenPlan(func() int { return 0 })
				})
			}()
			s := 0
			(<-ch).Draw(at, "agd").Run(at, &s)
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"TrialConstructedCrossPromoteDoesNotMaskSameStackEphemeral", []Option{WithChecks(3), WithEnv(nil)}, func(at *T) {
			_ = Range(0, 9).Draw(at, "step")
			promoTrial++
			if promoTrial > 3 {
				return
			}
			m, s := 0, 0
			var drv *Driver[int, *int]
			if promoTrial == 2 {
				drv = dPromoted
			} else {
				elig := promoTrial == 1
				op := Op("SameStackOp", noopModel, noopExec).Pre(func(*int) bool { return elig })
				drv = NewDriver([]Operation[int, *int]{op}, WithSteps(1, 1))
				if promoTrial == 1 {
					dPromoted = drv
				}
			}
			drv.Run(at, &m, &s)
		}, spyFailHealthStatefulVacuity, "Driver phase #1 (MaxSteps=1)", nil},
		{"PromotedProvisionalFirstSeqBackdatePreservesPhaseOrdinal", []Option{WithChecks(8), WithEnv(nil)}, func(at *T) {
			_ = Range(0, 9).Draw(at, "step")
			backdateTrial++
			if backdateTrial == 1 {
				op := Op("BackdateOp", func(m *int) { *m = 2 }, noopExec).Pre(func(m *int) bool { return *m > 0 })
				dBackdate = NewDriver([]Operation[int, *int]{op}, WithSteps(0, 1))
			} else {
				m0, s0 := 0, 0
				dBackdate.Run(at, &m0, &s0)
			}
			m1, s1 := 1, 0
			dBackdate.Run(at, &m1, &s1)
		}, spyFailHealthStatefulVacuity, "Driver phase #2 (MaxSteps=1)", nil},
		{"CleanupPerTrialDriverAggregatesAcrossTrials", []Option{WithChecks(10), WithSeed(77), WithEnv(nil)}, func(at *T) {
			_ = Range(0, 5).Draw(at, "seed_v")
			at.Cleanup(func() {
				d := NewDriver([]Operation[int, *int]{Op("CleanStep", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ })}, WithSteps(0, 3))
				m, s := 0, 0
				d.Run(at, &m, &s)
			})
		}, spyPass, "", nil},
		{"CleanupPerTrialVacuousDriverFailsStatefulVacuity", []Option{WithChecks(5), WithSeed(77), WithEnv(nil)}, func(at *T) {
			_ = Range(0, 5).Draw(at, "seed_v")
			at.Cleanup(func() {
				d := NewDriver([]Operation[int, *int]{Op("CleanNever", noopModel, noopExec).Pre(func(*int) bool { return false })}, WithSteps(0, 3))
				m, s := 0, 0
				d.Run(at, &m, &s)
			})
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
		{"TwoDistinctCleanupsTrackIndependentDriverPhases", []Option{WithChecks(5), WithSeed(77), WithEnv(nil)}, func(at *T) {
			_ = Range(0, 5).Draw(at, "seed_v")
			at.Cleanup(func() {
				dActive := NewDriver([]Operation[int, *int]{Op("CleanActive", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ })}, WithSteps(1, 2))
				m, s := 0, 0
				dActive.Run(at, &m, &s)
			})
			at.Cleanup(func() {
				dVac := NewDriver([]Operation[int, *int]{Op("CleanVacuousSibling", noopModel, noopExec).Pre(func(*int) bool { return false })}, WithSteps(0, 2))
				m, s := 0, 0
				dVac.Run(at, &m, &s)
			})
		}, spyFailHealthStatefulVacuity, "stateful-vacuity", nil},
	} {
		spy := newSpyTB(t, "TestVacuityLineage_"+vc.name)
		st := Check(spy, vc.prop, vc.opts...)
		if vc.wantKind == spyPass {
			spy.requirePass(t)
		} else {
			spy.requireFail(t, vc.wantKind, vc.wantSub)
		}
		if vc.post != nil {
			vc.post(st)
		}
	}

	// Recursive / shared-helper nested Check depth isolation and worker-goroutine 1-hit MustExhaust vacuity.
	{
		mkFixed1Factory := func(eligible bool) *Driver[int, *int] {
			op := Op("RecFixed1Op", noopModel, noopExec).Pre(func(*int) bool { return eligible })
			return NewDriver([]Operation[int, *int]{op}, WithSteps(1, 1))
		}
		var runRecursiveLayer func(tb TB, inner bool, d1, d2 *Driver[int, *int])
		runRecursiveLayer = func(tb TB, inner bool, d1, d2 *Driver[int, *int]) {
			opts := []Option{WithChecks(1), WithEnv(nil)}
			if inner {
				opts = me10
			}
			Check(tb, func(cur *T) {
				if !inner {
					_ = Just(0).Draw(cur, "outer_anchor")
					act, vac := mkFixed1Factory(true), mkFixed1Factory(false)
					innerSpyVac := newSpyTB(nil, "RecursiveInnerVac")
					runRecursiveLayer(innerSpyVac, true, act, vac)
					if innerSpyVac.failureKind() != spyFailHealthStatefulVacuity {
						cur.Fatalf("recursive nested Check missed 1-hit stateful-vacuity: kind=%v err=%s",
							innerSpyVac.failureKind(), innerSpyVac.joinedErrors())
					}
					act2 := mkFixed1Factory(true)
					innerSpyOK := newSpyTB(nil, "RecursiveInnerOK")
					runRecursiveLayer(innerSpyOK, true, act, act2)
					if innerSpyOK.Failed() {
						cur.Fatalf("recursive nested Check failed valid drivers: %s", innerSpyOK.joinedErrors())
					}
					return
				}
				m, s := 0, 0
				switch Range(0, 2).Draw(cur, "pick") {
				case 0:
					d1.Run(cur, &m, &s)
				case 1:
					d2.Run(cur, &m, &s)
				default:
					NewDriver([]Operation[int, *int]{validOp}, WithSteps(0, 1)).Run(cur, &m, &s)
				}
			}, opts...)
		}
		spyRecMeta := newSpyTB(t, "TestRecursiveNestedCheckDriverDepthIsolation")
		runRecursiveLayer(spyRecMeta, false, nil, nil)
		spyRecMeta.requirePass(t)

		var spyWorkerDirect, spyWorkerDef *spyTB
		runSyncStandalone(func() {
			mkW1 := func(elig bool) *Driver[int, *int] {
				op := Op("Worker1Hit", noopModel, noopExec).Pre(func(*int) bool { return elig })
				return NewDriver([]Operation[int, *int]{op}, WithSteps(1, 1))
			}
			wAct, wVac := mkW1(true), mkW1(false)
			spyWorkerDirect = newSpyTB(nil, "TestWorkerGoroutineOneHitDirectVacuity")
			Check(spyWorkerDirect, func(at *T) {
				m, s := 0, 0
				if Bool().Draw(at, "coin") {
					wAct.Run(at, &m, &s)
				} else {
					wVac.Run(at, &m, &s)
				}
			}, me10...)

			wdAct := Deferred(func() *Gen[Plan[int, *int]] { return mkW1(true).GenPlan(func() int { return 0 }) })
			wdVac := Deferred(func() *Gen[Plan[int, *int]] { return mkW1(false).GenPlan(func() int { return 0 }) })
			spyWorkerDef = newSpyTB(nil, "TestWorkerGoroutineOneHitDeferredVacuity")
			Check(spyWorkerDef, func(at *T) {
				s := 0
				if Bool().Draw(at, "coin") {
					wdAct.Draw(at, "wda").Run(at, &s)
				} else {
					wdVac.Draw(at, "wdv").Run(at, &s)
				}
			}, me10...)
		})
		spyWorkerDirect.requireFail(t, spyFailHealthStatefulVacuity, "stateful-vacuity")
		spyWorkerDef.requireFail(t, spyFailHealthStatefulVacuity, "stateful-vacuity")
	}

	// (l) Shrinking Discard-rejection preservation after non-fatal Error:
	//     1. Driver WithSteps(3, 6) where step 0 records non-fatal t.Errorf(x >= 5) and steps 1..2 draw
	//        Range(0, 20).Filter(v >= 10) (both without and with a trailing post-Driver t.Discard!) MUST
	//        preserve minSteps == 3 (`Start.Call(5), Put.Call(10), Put.Call(10)`) during shrinking!
	//     2. General Check property recording non-fatal t.Errorf(x >= 10) before drawing y from
	//        Range(0, 20).Filter(v >= 10) MUST shrink to complete counterexample (x=10, y=10) without
	//        accepting a Filter-discarded prefix!
	{
		startNonFatalOp := OpIn("Start",
			func(*int) *Gen[int] { return Range(0, 30) },
			func(m *int, _ int) { *m++ },
			func(et *T, s *int, x int) {
				*s++
				if x >= 5 {
					et.Errorf("start-nonfatal x=%d", x)
				}
			},
		).Pre(func(m *int) bool { return *m == 0 })
		putFilteredOp := OpIn("Put",
			func(*int) *Gen[int] {
				return Range(0, 20).Filter(func(v int) bool { return v >= 10 })
			},
			func(m *int, _ int) { *m++ },
			func(_ *T, s *int, _ int) { *s++ },
		).Pre(func(m *int) bool { return *m > 0 })
		min3FilterDrv := NewDriver([]Operation[int, *int]{startNonFatalOp, putFilteredOp}, WithSteps(3, 6))

		for _, trailingDiscard := range []bool{false, true} {
			spyMin3Shrink := newSpyTB(t, fmt.Sprintf("TestDriverMinStepsNotBypassedByFilterDiscardAfterNonFatal_trail_%v", trailingDiscard))
			Check(spyMin3Shrink, func(at *T) {
				m, s := 0, 0
				min3FilterDrv.Run(at, &m, &s)
				if trailingDiscard {
					at.Discard("post-driver-discard")
				}
			}, WithChecks(30), WithSeed(707), WithEnv(nil))
			msgMin3 := spyMin3Shrink.requireFail(t, spyFailProperty,
				"start-nonfatal x=5",
				"drv.Replay(t, &m, s,\n      Start.Call(5), // #0\n      Put.Call(10), // #1\n      Put.Call(10), // #2\n    )",
			)
			tokMin3, ok := extractReplayToken(msgMin3)
			if !ok {
				t.Fatalf("missing replay token in %s", msgMin3)
			}
			decMin3, err := ir.DecodeToken(tokMin3)
			if err != nil || decMin3.IsPrefix != trailingDiscard {
				t.Fatalf("unexpected token IsPrefix=%v (want %v) err=%v", decMin3.IsPrefix, trailingDiscard, err)
			}
		}

		spyGenFilterShrink := newSpyTB(t, "TestNonFatalErrorBeforeFilteredDrawShrinksInDomain")
		Check(spyGenFilterShrink, func(at *T) {
			x := Range(0, 100).Draw(at, "x")
			if x >= 10 {
				at.Errorf("nonfatal-x=%d", x)
			}
			y := Range(0, 20).Filter(func(v int) bool { return v >= 10 }).Draw(at, "y")
			if y < 10 {
				at.Fatalf("unreachable out-of-domain y=%d", y)
			}
		}, WithChecks(30), WithSeed(708), WithEnv(nil))
		msgGenFilt := spyGenFilterShrink.requireFail(t, spyFailProperty,
			"nonfatal-x=10",
			"draw x = 10",
			"draw y = 10",
		)
		tokGF, ok := extractReplayToken(msgGenFilt)
		if !ok {
			t.Fatalf("missing replay token in %s", msgGenFilt)
		}
		decGF, err := ir.DecodeToken(tokGF)
		if err != nil || decGF.IsPrefix {
			t.Fatalf("expected complete shrunk token, got IsPrefix=%v err=%v", decGF.IsPrefix, err)
		}
	}

	// 10. Panicking user .Format(fn) on a shrunk input in Driver.Run MUST NOT break post-shrink flaky-replay
	// (preserving the shrunk counterexample and ASSAY_REPLAY command while isolating the .Format panic under
	// on-failure:), and MakeFuzz failures over Driver.Run MUST render the drv.Replay(...) OnFailure sequence!
	panicFmtOp := OpIn("SliceOp",
		func(*int) *Gen[[]int] { return Slice(Range(0, 10), 0, 4) },
		func(*int, []int) {},
		func(et *T, _ *int, xs []int) {
			et.Errorf("slice-fault len=%d", len(xs))
		},
	).Format(func(xs []int) string {
		return fmt.Sprintf("first=%d", xs[0]) // panics once Slice shrinks to []int{}!
	})
	panicFmtDrv := NewDriver([]Operation[int, *int]{panicFmtOp}, WithSteps(1, 2))
	spyFmtPanic := newSpyTB(t, "TestDriverFormatPanicOnShrunkInputDoesNotBreakFlakyReplay")
	Check(spyFmtPanic, func(at *T) {
		m, s := 0, 0
		panicFmtDrv.Run(at, &m, &s)
	}, WithChecks(20), WithSeed(11), WithEnv(nil))
	msgFmtPanic := spyFmtPanic.requireFail(t, spyFailProperty, "slice-fault len=0", "panic: runtime error: index out of range")
	if _, hasTok := extractReplayToken(msgFmtPanic); !hasTok {
		t.Fatalf("missing ASSAY_REPLAY token when .Format panicked in OnFailure:\n%s", msgFmtPanic)
	}

	fuzzOp := OpIn("FuzzPut",
		func(*int) *Gen[int] { return Range(1, 50) },
		func(m *int, v int) { *m += v },
		func(et *T, s *int, v int) {
			*s += v
			if v >= 10 {
				et.Errorf("fuzz-driver-fault v=%d", v)
			}
		},
	)
	fuzzDrv := NewDriver([]Operation[int, *int]{fuzzOp}, WithSteps(1, 3))
	spyFuzzDrv := newSpyTB(t, "TestMakeFuzzDriverRunRendersReplayOnFailure")
	runMakeFuzzTarget(spyFuzzDrv, fuzzDrv.Property(func() int { return 0 }, func(*T) *int { v := 0; return &v }),
		[]byte{25, 0, 1})
	spyFuzzDrv.requireFail(t, spyFailMakeFuzz, "fuzz-driver-fault", "drv.Replay(t, &m, s,\n      FuzzPut.Call(")

	// 12. Same-line per-trial GenPlan / Run call sites and per-trial Deferred distinct call sites
	//     MUST NOT collide in (driverIdentity, trialInvokeStack) stateful-vacuity tracking.
	sameLineOp := Op("SameLineStep", noopModel, noopExec).Pre(func(m *int) bool { return *m > 0 })
	sameLineSharedDrv := NewDriver([]Operation[int, *int]{sameLineOp}, WithSteps(0, 3))
	initValid := func() int { return 1 }
	initVacuous := func() int { return 0 }

	spySameLineGenPlan := newSpyTB(t, "TestSameLinePerTrialGenPlanDetectsVacuousArm")
	Check(spySameLineGenPlan, func(at *T) {
		p := OneOf(sameLineSharedDrv.GenPlan(initValid), sameLineSharedDrv.GenPlan(initVacuous)).Draw(at, "p")
		s := 0
		p.Run(at, &s)
	}, WithChecks(20), WithSeed(303), WithEnv(nil))
	spySameLineGenPlan.requireFail(t, spyFailHealthStatefulVacuity, "stateful-vacuity")

	spySameLineRun := newSpyTB(t, "TestSameLineInvokeStackDetectsVacuousBranch")
	Check(spySameLineRun, func(at *T) {
		mValid, mVac, s := 1, 0, 0
		arms := [2]func(){func() { sameLineSharedDrv.Run(at, &mValid, &s) }, func() { sameLineSharedDrv.Run(at, &mVac, &s) }}
		arms[Range(0, 1).Draw(at, "idx")]()
	}, WithChecks(20), WithSeed(304), WithEnv(nil))
	spySameLineRun.requireFail(t, spyFailHealthStatefulVacuity, "stateful-vacuity")

	// Single GenPlan call site inside Deferred callback so outer Deferred construction stack
	// lineage (deferredStackHash) is strictly load-bearing across distinct-line, same-line,
	// and nested per-trial Deferred constructors!
	mkPerTrialLazyPlan := func(initFn func() int) *Gen[Plan[int, *int]] {
		return Deferred(func() *Gen[Plan[int, *int]] {
			return sameLineSharedDrv.GenPlan(initFn)
		})
	}
	spyPerTrialDefDistinct := newSpyTB(t, "TestPerTrialDeferredDistinctCallSitesDetectVacuousSite")
	Check(spyPerTrialDefDistinct, func(at *T) {
		gActive := mkPerTrialLazyPlan(initValid)
		gVacuous := mkPerTrialLazyPlan(initVacuous)
		for _, g := range []*Gen[Plan[int, *int]]{gActive, gVacuous} {
			s := 0
			g.Draw(at, "p").Run(at, &s)
		}
	}, WithChecks(10), WithSeed(305), WithEnv(nil))
	spyPerTrialDefDistinct.requireFail(t, spyFailHealthStatefulVacuity, "stateful-vacuity")

	spyPerTrialDefSameLine := newSpyTB(t, "TestPerTrialDeferredSameLineCallSitesDetectVacuousSite")
	Check(spyPerTrialDefSameLine, func(at *T) {
		pair := [2]*Gen[Plan[int, *int]]{mkPerTrialLazyPlan(initValid), mkPerTrialLazyPlan(initVacuous)}
		for _, g := range pair {
			s := 0
			g.Draw(at, "p").Run(at, &s)
		}
	}, WithChecks(10), WithSeed(306), WithEnv(nil))
	spyPerTrialDefSameLine.requireFail(t, spyFailHealthStatefulVacuity, "stateful-vacuity")

	mkNestedLazyPlan := func(initFn func() int) *Gen[Plan[int, *int]] {
		return Deferred(func() *Gen[Plan[int, *int]] {
			return mkPerTrialLazyPlan(initFn)
		})
	}
	spyPerTrialDefNested := newSpyTB(t, "TestPerTrialNestedDeferredCallSitesDetectVacuousSite")
	Check(spyPerTrialDefNested, func(at *T) {
		gActive := mkNestedLazyPlan(initValid)
		gVacuous := mkNestedLazyPlan(initVacuous)
		for _, g := range []*Gen[Plan[int, *int]]{gActive, gVacuous} {
			s := 0
			g.Draw(at, "p").Run(at, &s)
		}
	}, WithChecks(10), WithSeed(307), WithEnv(nil))
	spyPerTrialDefNested.requireFail(t, spyFailHealthStatefulVacuity, "stateful-vacuity")

	// 13. Single-invoke-site & single-ctor-site non-vacuous controls isolating deriveTrialAnchor
	//     (both trial seq and per-run runNonce), ctorTrialAnchor != recAnchor, and WithInvariant's
	//     per-layer driverIdentity contribution.
	// (a) Same-Check cross-trial 1-hit MustExhaust with ONE NewDriver loop site and ONE .Run site:
	var onceCrossPool sync.Once
	var crossPool [2]*Driver[int, *int]
	spyCrossOneSite := newSpyTB(t, "TestCrossTrialSingleCtorAndInvokeSiteMustExhaustVacuity")
	Check(spyCrossOneSite, func(at *T) {
		pick := Range(0, 1).Draw(at, "pick")
		onceCrossPool.Do(func() {
			for i := range 2 {
				elig := i == 0
				op := Op("CrossPoolStep", noopModel, noopExec).Pre(func(*int) bool { return elig })
				crossPool[i] = NewDriver([]Operation[int, *int]{op}, WithSteps(1, 1))
			}
		})
		m, s := 0, 0
		crossPool[pick].Run(at, &m, &s)
	}, MustExhaust(10), WithEnv(nil))
	spyCrossOneSite.requireFail(t, spyFailHealthStatefulVacuity, "stateful-vacuity")

	// (b) Cross-run & nested-Check seq==1 isolation via per-runnerEnv runNonce with identical
	//     compiled closure (#0xPC) and ONE .Run site:
	spyNestedNonceInner := newSpyTB(t, "TestNestedCheckRunNonceSeq1VacuityInner")
	spyNestedNonceOuter := newSpyTB(t, "TestNestedCheckRunNonceSeq1VacuityOuter")
	Check(spyNestedNonceOuter, testMakeNestedNonceProp(0, nil, spyNestedNonceInner), WithChecks(1), WithEnv(nil))
	spyNestedNonceOuter.requirePass(t)
	spyNestedNonceInner.requireFail(t, spyFailHealthStatefulVacuity, "stateful-vacuity")

	var leakedRun0VacDrv *Driver[int, *int]
	seqRunSpies := [2]*spyTB{
		newSpyTB(t, "TestSequentialCheckRunNonceSeq1Run0"),
		newSpyTB(t, "TestSequentialCheckRunNonceSeq1Run1"),
	}
	for run := range 2 {
		Check(seqRunSpies[run], func(at *T) {
			elig := run == 1
			minS := 0
			if elig {
				minS = 1
			}
			op := Op("SeqRunNonceStep", noopModel, noopExec).Pre(func(*int) bool { return elig })
			d := NewDriver([]Operation[int, *int]{op}, WithSteps(minS, 2))
			if run == 0 {
				leakedRun0VacDrv = d
				_ = Just(1).Draw(at, "run0_anchor")
				return
			}
			for _, drv := range []*Driver[int, *int]{leakedRun0VacDrv, d} {
				m, s := 0, 0
				drv.Run(at, &m, &s)
			}
		}, WithChecks(1), WithEnv(nil))
	}
	seqRunSpies[0].requirePass(t)
	seqRunSpies[1].requireFail(t, spyFailHealthStatefulVacuity, "stateful-vacuity")

	// (c) WithInvariant layer identity at ONE .Run call site (pre-constructed same-factory-line,
	//     per-trial same-line, and per-trial single-site aggregation positive control):
	mkInvOnShared := func(base *Driver[int, *int]) *Driver[int, *int] {
		return WithInvariant(base, func(m *int) int { return *m }, func(*T, *int, int) {})
	}
	invPreAct := mkInvOnShared(sameLineSharedDrv)
	invPreVac := mkInvOnShared(sameLineSharedDrv)
	spyInvPreOneSite := newSpyTB(t, "TestWithInvariantPreConstructedSingleInvokeSiteVacuity")
	Check(spyInvPreOneSite, func(at *T) {
		pick := Range(0, 1).Draw(at, "pick")
		m, s := 1-pick, 0
		[2]*Driver[int, *int]{invPreAct, invPreVac}[pick].Run(at, &m, &s)
	}, WithChecks(20), WithSeed(308), WithEnv(nil))
	spyInvPreOneSite.requireFail(t, spyFailHealthStatefulVacuity, "stateful-vacuity")

	spyInvPerTrialSameLine := newSpyTB(t, "TestWithInvariantPerTrialSameLineSingleInvokeSiteVacuity")
	Check(spyInvPerTrialSameLine, func(at *T) {
		pick := Range(0, 1).Draw(at, "pick")
		m, s := 1-pick, 0
		pair := [2]*Driver[int, *int]{WithInvariant(sameLineSharedDrv, func(m *int) int { return *m }, func(*T, *int, int) {}), WithInvariant(sameLineSharedDrv, func(m *int) int { return *m }, func(*T, *int, int) {})}
		pair[pick].Run(at, &m, &s)
	}, WithChecks(20), WithSeed(309), WithEnv(nil))
	spyInvPerTrialSameLine.requireFail(t, spyFailHealthStatefulVacuity, "stateful-vacuity")

	spyInvPerTrialAgg := newSpyTB(t, "TestWithInvariantPerTrialSingleSiteAggregatesAcrossTrials")
	Check(spyInvPerTrialAgg, func(at *T) {
		m := Range(0, 1).Draw(at, "m")
		s := 0
		WithInvariant(sameLineSharedDrv, func(mv *int) int { return *mv }, func(*T, *int, int) {}).Run(at, &m, &s)
	}, WithChecks(20), WithSeed(310), WithEnv(nil))
	spyInvPerTrialAgg.requirePass(t)
}

//go:noinline
func testMakeNestedNonceProp(depth int, outerVac *Driver[int, *int], innerSpy *spyTB) func(*T) {
	return func(cur *T) {
		elig := depth > 0
		minS := 0
		if elig {
			minS = 1
		}
		op := Op("NestedNonceStep", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).
			Pre(func(*int) bool { return elig })
		localDrv := NewDriver([]Operation[int, *int]{op}, WithSteps(minS, 2))
		if depth == 0 {
			_ = Just(1).Draw(cur, "outer_anchor")
			Check(innerSpy, testMakeNestedNonceProp(1, localDrv, nil), WithChecks(1), WithSeed(7), WithEnv(nil))
			return
		}
		for _, drv := range []*Driver[int, *int]{outerVac, localDrv} {
			m, s := 0, 0
			drv.Run(cur, &m, &s)
		}
	}
}

func testBuildDriverAsyncHelper(elig bool) *Driver[int, *int] {
	ch := make(chan *Driver[int, *int], 1)
	go func() {
		minS := 0
		if elig {
			minS = 1
		}
		op := Op("AsyncHelperStep", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).
			Pre(func(*int) bool { return elig })
		ch <- NewDriver([]Operation[int, *int]{op}, WithSteps(minS, 3))
	}()
	return <-ch
}

type testMethodValueDriverSuite struct {
	elig  bool
	async bool
}

func (s *testMethodValueDriverSuite) prop(at *T) {
	var drv *Driver[int, *int]
	if s.async {
		drv = testBuildDriverAsyncHelper(s.elig)
	} else {
		op := Op("MethodValStep", func(m *int) { *m++ }, func(_ *T, st *int) { *st++ }).
			Pre(func(*int) bool { return s.elig })
		drv = NewDriver([]Operation[int, *int]{op}, WithSteps(0, 3))
	}
	m, sut := 0, 0
	drv.Run(at, &m, &sut)
}

func TestCheckTestingTScopeIsolationAndGuardRaces(t *testing.T) {
	snapshotActiveScopes := func() (count int, isNil bool) {
		activeCheckScopes.mu.Lock()
		defer activeCheckScopes.mu.Unlock()
		return len(activeCheckScopes.active), activeCheckScopes.active == nil
	}
	requireActiveScopes := func(where string, wantCount int, wantNil bool) {
		t.Helper()
		gotCount, gotNil := snapshotActiveScopes()
		if gotCount != wantCount || gotNil != wantNil {
			t.Fatalf("%s: activeCheckScopes = (len=%d, nil=%v), want (len=%d, nil=%v)",
				where, gotCount, gotNil, wantCount, wantNil)
		}
	}

	requireActiveScopes("initial", 0, true)

	// 1. Check precondition panics execute before scope claiming, and non-*testing.T TBs
	//    are clean no-ops that never populate activeCheckScopes or block reuse.
	spy := newSpyTB(t, "PreconditionAndReuseSpy")
	assertPanics(t, "Check nil prop before claim", func() {
		Check(spy, nil)
	}, "Check requires non-nil property")
	requireActiveScopes("after nil prop panic", 0, true)

	assertPanics(t, "Check nil Option before claim", func() {
		Check(spy, func(*T) {}, nil)
	}, "nil Option")
	requireActiveScopes("after nil Option panic", 0, true)

	claimTestingTScope(spy)
	requireActiveScopes("after claimTestingTScope(spy)", 0, true)

	claimTestingTScope(new(testing.T))
	requireActiveScopes("after claimTestingTScope(new(testing.T))", 0, true)

	for run := 0; run < 2; run++ {
		st := Check(spy, func(at *T) {
			_ = Bool().Draw(at, "b")
		}, WithChecks(1), WithEnv(nil))
		if st.Checks != 1 {
			t.Fatalf("spy Check run #%d Checks = %d, want 1", run, st.Checks)
		}
		requireActiveScopes("after spy Check", 0, true)
	}
	spy.requirePass(t)

	// AssertShrinks precondition panics also execute before scope claiming, and non-*testing.T TBs
	// remain reusable across multiple AssertShrinks calls with zero persistent scope entries.
	var nilBoolGen *Gen[bool]
	assertPanics(t, "AssertShrinks nil *Gen before claim", func() {
		AssertShrinks(spy, nilBoolGen, func(bool) bool { return true }, func(bool) bool { return true })
	}, "AssertShrinks requires non-nil *Gen")
	requireActiveScopes("after AssertShrinks nil *Gen panic", 0, true)
	assertPanics(t, "AssertShrinks nil Option before claim", func() {
		AssertShrinks(spy, Bool(), func(bool) bool { return true }, func(bool) bool { return true }, nil)
	}, "nil Option")
	requireActiveScopes("after AssertShrinks nil Option panic", 0, true)
	for run := 0; run < 2; run++ {
		AssertShrinks(spy, Range(0, 10), func(v int) bool { return v >= 3 }, func(v int) bool { return v == 3 }, WithSeed(1), WithEnv(nil))
		requireActiveScopes("after spy AssertShrinks", 0, true)
	}
	spy.requirePass(t)

	// 2. Real t.Run subtest *testing.T scope claim, nested child subtest coexistence,
	//    duplicate-claim panic, automatic t.Cleanup eviction, and post-completion refusal.
	var doneST *testing.T
	var doneName string
	t.Run("live_subtest_scope", func(st *testing.T) {
		doneST = st
		doneName = st.Name()
		claimTestingTScope(st)
		requireActiveScopes("inside live_subtest_scope after claim", 1, false)

		assertPanics(t, "duplicate claim on live subtest", func() {
			claimTestingTScope(st)
		}, "assay: Check called more than once on "+strconv.Quote(doneName), "wrap each Check in its own t.Run subtest")
		requireActiveScopes("inside live_subtest_scope after duplicate panic", 1, false)

		st.Run("nested_child_subtest", func(child *testing.T) {
			childName := child.Name()
			claimTestingTScope(child)
			requireActiveScopes("inside nested_child_subtest", 2, false)

			assertPanics(t, "duplicate claim on child subtest", func() {
				claimTestingTScope(child)
			}, "assay: Check called more than once on "+strconv.Quote(childName))
		})
		requireActiveScopes("after nested_child_subtest cleanup eviction", 1, false)

		assertPanics(t, "parent subtest still claimed after child eviction", func() {
			claimTestingTScope(st)
		}, "assay: Check called more than once on "+strconv.Quote(doneName))
	})
	requireActiveScopes("after live_subtest_scope completion", 0, true)

	assertPanics(t, "claim on completed *testing.T", func() {
		claimTestingTScope(doneST)
	}, "assay: Check called on completed or tearing-down *testing.T "+strconv.Quote(doneName))
	requireActiveScopes("after completed *testing.T panic", 0, true)

	// 3. LIFO t.Cleanup teardown refusal: registering st.Cleanup BEFORE claimTestingTScope(st)
	//    causes claimTestingTScope's eviction cleanup to run FIRST during teardown, and the
	//    earlier-registered cleanup still cannot re-claim the tearing-down *testing.T.
	preCleanupRan := false
	t.Run("lifo_cleanup_after_eviction", func(st *testing.T) {
		subName := st.Name()
		st.Cleanup(func() {
			preCleanupRan = true
			requireActiveScopes("inside pre-registered cleanup after LIFO eviction", 0, true)
			assertPanics(t, "claim inside LIFO tearing-down cleanup", func() {
				claimTestingTScope(st)
			}, "assay: Check called on completed or tearing-down *testing.T "+strconv.Quote(subName))
			requireActiveScopes("after tearing-down cleanup panic", 0, true)
		})
		claimTestingTScope(st)
		requireActiveScopes("inside lifo_cleanup_after_eviction", 1, false)
	})
	if !preCleanupRan {
		t.Fatalf("pre-registered st.Cleanup did not execute")
	}
	requireActiveScopes("after lifo_cleanup_after_eviction", 0, true)

	// 4. Direct checkScopeGuard unit checks: pre-canceled context, concurrent teardown race
	//    cancelling ctx inside registerCleanup, multi-entry release, and 32-goroutine -race contention.
	{
		var g checkScopeGuard
		preCanceledCtx, preCancel := context.WithCancel(context.Background())
		preCancel()
		regCalls := 0
		assertPanics(t, "pre-canceled ctx claim", func() {
			g.claim("k0", "TestPreCanceled", preCanceledCtx, func(func()) {
				regCalls++
			})
		}, `assay: Check called on completed or tearing-down *testing.T "TestPreCanceled"`)
		if regCalls != 0 || g.active != nil {
			t.Fatalf("pre-canceled claim registered=%d active=%v, want 0 and nil", regCalls, g.active)
		}

		raceCtx, raceCancel := context.WithCancel(context.Background())
		var lateCleanup func()
		assertPanics(t, "ctx canceled during registerCleanup", func() {
			g.claim("krace", "TestCleanupRace", raceCtx, func(fn func()) {
				lateCleanup = fn
				raceCancel()
			})
		}, `assay: Check called on completed or tearing-down *testing.T "TestCleanupRace"`)
		if g.active != nil {
			t.Fatalf("teardown race left non-nil g.active: %v", g.active)
		}
		if lateCleanup == nil {
			t.Fatalf("registerCleanup did not capture cleanup callback")
		}
		lateCleanup()
		if g.active != nil {
			t.Fatalf("idempotent lateCleanup mutated g.active: %v", g.active)
		}

		liveCtx := context.Background()
		var clean1, clean2 func()
		g.claim("k1", "TestMulti1", liveCtx, func(fn func()) { clean1 = fn })
		g.claim("k2", "TestMulti2", liveCtx, func(fn func()) { clean2 = fn })
		if len(g.active) != 2 {
			t.Fatalf("len(g.active) = %d, want 2", len(g.active))
		}
		assertPanics(t, "duplicate k1 while k2 active", func() {
			g.claim("k1", "TestMulti1", liveCtx, func(func()) {})
		}, `assay: Check called more than once on "TestMulti1"`)
		clean1()
		if g.active == nil || len(g.active) != 1 {
			t.Fatalf("after releasing k1 of 2, g.active = %v (want len 1 non-nil)", g.active)
		}
		assertPanics(t, "duplicate k2 after k1 released", func() {
			g.claim("k2", "TestMulti2", liveCtx, func(func()) {})
		}, `assay: Check called more than once on "TestMulti2"`)
		clean2()
		if g.active != nil {
			t.Fatalf("after releasing k2 of 2, g.active = %v, want nil", g.active)
		}
	}

	// 5. Concurrent 32-goroutine contention on distinct keys and on a shared duplicate key.
	{
		const workers = 32
		var g checkScopeGuard
		liveCtx := context.Background()

		startDistinct := make(chan struct{})
		var wgDistinct sync.WaitGroup
		wgDistinct.Add(workers)
		for i := 0; i < workers; i++ {
			key := i
			go func() {
				defer wgDistinct.Done()
				<-startDistinct
				var cln func()
				g.claim(key, "TestConcDistinct", liveCtx, func(fn func()) { cln = fn })
				runtime.Gosched()
				cln()
			}()
		}
		close(startDistinct)
		wgDistinct.Wait()
		if g.active != nil {
			t.Fatalf("concurrent distinct claims left non-nil g.active: %v", g.active)
		}

		sharedKey := new(byte)
		startShared := make(chan struct{})
		var (
			wgShared   sync.WaitGroup
			resMu      sync.Mutex
			wins       int
			dupPanics  int
			winCleanup func()
		)
		wgShared.Add(workers)
		for i := 0; i < workers; i++ {
			go func() {
				defer wgShared.Done()
				<-startShared
				defer func() {
					if r := recover(); r != nil {
						msg := fmt.Sprint(r)
						if strings.Contains(msg, `assay: Check called more than once on "TestConcShared"`) {
							resMu.Lock()
							dupPanics++
							resMu.Unlock()
							return
						}
						panic(r)
					}
				}()
				var localCln func()
				g.claim(sharedKey, "TestConcShared", liveCtx, func(fn func()) { localCln = fn })
				resMu.Lock()
				wins++
				winCleanup = localCln
				resMu.Unlock()
			}()
		}
		close(startShared)
		wgShared.Wait()
		if wins != 1 || dupPanics != workers-1 || winCleanup == nil || len(g.active) != 1 {
			t.Fatalf("shared concurrent race: wins=%d dupPanics=%d len(active)=%d, want (1, %d, 1)",
				wins, dupPanics, len(g.active), workers-1)
		}
		winCleanup()
		if g.active != nil {
			t.Fatalf("shared concurrent winner cleanup left non-nil g.active: %v", g.active)
		}
	}

	// 6. Bubbled *testing.T inside testing/synctest.Test: claiming an outer subtest st and an
	//    inner synctest.Test(st, ...) bubble bt simultaneously proves pointer-identity keying
	//    (since bt != st while bt.Name() == st.Name()), rejects duplicate claims inside the
	//    bubble, evicts bt via bubble-scoped bt.Cleanup before synctest.Test returns while
	//    keeping st claimed (and allowing a second sequential synctest.Test bubble sharing
	//    st.Name()), evicts st on subtest exit, and rejects post-bubble claims on the completed bt.
	var doneBubbleT *testing.T
	t.Run("live_subtest_with_synctest_bubble", func(st *testing.T) {
		claimTestingTScope(st)
		requireActiveScopes("inside outer subtest before synctest bubble", 1, false)

		synctest.Test(st, func(bt *testing.T) {
			doneBubbleT = bt
			if bt == st || bt.Name() != st.Name() {
				st.Fatalf("expected distinct bubbled *testing.T sharing Name()=%q", st.Name())
			}
			claimTestingTScope(bt)
			requireActiveScopes("inside first synctest bubble alongside claimed outer subtest", 2, false)
			assertPanics(st, "duplicate claim inside synctest bubble", func() {
				claimTestingTScope(bt)
			}, "assay: Check called more than once on "+strconv.Quote(bt.Name()))
			requireActiveScopes("inside first synctest bubble after duplicate panic", 2, false)
		})
		requireActiveScopes("after first synctest bubble cleanup eviction with outer subtest still active", 1, false)

		assertPanics(st, "outer subtest still claimed after first synctest bubble eviction", func() {
			claimTestingTScope(st)
		}, "assay: Check called more than once on "+strconv.Quote(st.Name()))

		synctest.Test(st, func(bt2 *testing.T) {
			claimTestingTScope(bt2)
			requireActiveScopes("inside second sequential synctest bubble alongside outer subtest", 2, false)
		})
		requireActiveScopes("after second synctest bubble cleanup eviction with outer subtest still active", 1, false)
	})
	requireActiveScopes("after outer subtest completion", 0, true)

	assertPanics(t, "claim on completed synctest bubble *testing.T", func() {
		claimTestingTScope(doneBubbleT)
	}, "completed or tearing-down *testing.T")
	requireActiveScopes("after completed synctest bubble panic", 0, true)
}

type (
	faultPtrGoStr    struct{ X int }
	faultSliceGoStr  []int
	faultMapGoStr    map[string]int
	faultStructGoStr struct{ X int }
	faultArrayGoStr  [2]int
	faultScalarGoStr int
)

func (p *faultPtrGoStr) GoString() string {
	if p == nil || p.X < 0 {
		panic("ptr-gostring-boom")
	}
	return fmt.Sprintf("okPtr(%d)", p.X)
}

func (s faultSliceGoStr) GoString() string {
	if s == nil || (len(s) > 0 && s[0] < 0) {
		panic("slice-gostring-boom")
	}
	return fmt.Sprintf("okSlice(%d)", len(s))
}

func (m faultMapGoStr) GoString() string {
	if m == nil || m["bad"] < 0 {
		panic("map-gostring-boom")
	}
	return fmt.Sprintf("okMap(%d)", len(m))
}

func (s faultStructGoStr) GoString() string {
	if s.X < 0 {
		panic("struct-gostring-boom")
	}
	return fmt.Sprintf("okStruct(%d)", s.X)
}

func (a faultArrayGoStr) GoString() string {
	if a[0] < 0 {
		panic("array-gostring-boom")
	}
	return fmt.Sprintf("okArray(%d,%d)", a[0], a[1])
}

func (v faultScalarGoStr) GoString() string {
	if v < 0 {
		panic("scalar-gostring-boom")
	}
	return fmt.Sprintf("okScalar(%d)", v)
}

func TestWithRequireOpsReachedPanickingGoStringerAndReplayContractFaultMatrix(t *testing.T) {
	// 1. Paired positive and single-fault controls for WithRequireOpsReached().
	openOp := Op("Open", func(m *int) { *m = 1 }, func(_ *T, s *int) { *s = 1 }).
		Pre(func(m *int) bool { return *m == 0 })
	putOp := Op("Put", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).
		Pre(func(m *int) bool { return *m >= 1 }).Weight(3)
	zeroWtOp := Op("ManualZero", func(m *int) { *m = 0 }, func(_ *T, s *int) { *s = 0 }).Weight(0)

	// (a) Valid positive controls: all positive-weight ops reached (Weight(0) exempt),
	//     MaxSteps == 0 exempt, and single-trial ASSAY_REPLAY exempt.
	validReqDrv := NewDriver([]Operation[int, *int]{openOp, putOp, zeroWtOp},
		WithSteps(2, 4), WithRequireOpsReached())
	var capturedValidTarget ir.TargetID
	runValidReq := func(tb TB, opts ...Option) {
		Check(tb, func(at *T) {
			if at.mode == modeAuto {
				capturedValidTarget = at.env.id.targetID
			}
			m, s := 0, 0
			validReqDrv.Run(at, &m, &s)
		}, opts...)
	}
	spyValidReq := newSpyTB(t, "TestWithRequireOpsReachedValidControl")
	runValidReq(spyValidReq, WithChecks(15), WithSeed(11), WithEnv(nil))
	spyValidReq.requirePass(t)

	// Single-trial ASSAY_REPLAY executing only 1 step (reaching Open but not Put) MUST NOT
	// enforce multi-trial WithRequireOpsReached!
	oneStepDrv := NewDriver([]Operation[int, *int]{
		Op("OnlyA", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }),
		Op("OnlyB", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }),
	}, WithSteps(1, 2), WithRequireOpsReached())
	var oneStepTarget ir.TargetID
	runOneStep := func(tb TB, env map[string]string) {
		Check(tb, func(at *T) {
			if env == nil {
				oneStepTarget = at.env.id.targetID
			}
			m, s := 0, 0
			oneStepDrv.Run(at, &m, &s)
		}, WithChecks(10), WithSeed(3), mapEnv(env))
	}
	spInitOne := newSpyTB(t, "TestWithRequireOpsReachedSkippedInAssayReplay")
	runOneStep(spInitOne, nil)
	spInitOne.requirePass(t)
	singleStepTok := ir.EncodeToken(ir.Token{
		Target: oneStepTarget,
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(1),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.ChoiceEvent(0),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		},
	})
	spRepOne := newSpyTB(t, "TestWithRequireOpsReachedSkippedInAssayReplay")
	runOneStep(spRepOne, map[string]string{"ASSAY_REPLAY": singleStepTok})
	spRepOne.requirePass(t)
	_ = capturedValidTarget

	zeroStepReqDrv := NewDriver([]Operation[int, *int]{openOp, putOp},
		WithSteps(0, 0), WithRequireOpsReached())
	spyZeroStepReq := newSpyTB(t, "TestWithRequireOpsReachedZeroMaxStepsExempt")
	Check(spyZeroStepReq, func(at *T) {
		m, s := 0, 0
		zeroStepReqDrv.Run(at, &m, &s)
	}, WithChecks(5), WithEnv(nil))
	spyZeroStepReq.requirePass(t)

	// (b) Single-fault control 1: dead Pre(&m) on 1 of 3 positive-weight ops in Driver.Run
	//     renders sorted per-operation Executed distribution (including weight=0 annotation).
	deadFlushOp := Op("DeadFlush", func(*int) {}, func(*T, *int) {}).
		Pre(func(*int) bool { return false }).Weight(2)
	deadReqDrv := NewDriver([]Operation[int, *int]{putOp, openOp, zeroWtOp, deadFlushOp},
		WithSteps(2, 4), WithRequireOpsReached())
	spyDeadRun := newSpyTB(t, "TestWithRequireOpsReachedDetectsDeadPreRun")
	Check(spyDeadRun, func(at *T) {
		m, s := 0, 0
		deadReqDrv.Run(at, &m, &s)
	}, WithChecks(10), WithSeed(7), WithEnv(nil))
	spyDeadRun.requireFail(t, spyFailDriverOpsReached,
		"Driver #1 unreached positive-weight operations across 3 checks: DeadFlush",
		"  operations:\n    DeadFlush: 0 executed, 9 ineligible\n    ManualZero: 0 executed (weight=0)\n    Open: 3 executed, 6 ineligible\n    Put: 6 executed, 3 ineligible",
	)

	// (c) Single-fault control 2: dead Pre(&m) in Driver.GenPlan.
	spyDeadPlan := newSpyTB(t, "TestWithRequireOpsReachedDetectsDeadPreGenPlan")
	Check(spyDeadPlan, func(at *T) {
		p := deadReqDrv.GenPlan(func() int { return 0 }).Draw(at, "p")
		s := 0
		p.Run(at, &s)
	}, WithChecks(10), WithSeed(7), WithEnv(nil))
	spyDeadPlan.requireFail(t, spyFailDriverOpsReached, "DeadFlush")

	// (d) Single-fault control 3: op executed strictly on discarded trials MUST still fail WithRequireOpsReached.
	discOnlyDrv := NewDriver([]Operation[int, *int]{
		Op("CommonOp", func(m *int) { *m = 1 }, func(*T, *int) {}),
		Op("DiscardedOnlyOp", func(m *int) { *m = 2 }, func(*T, *int) {}),
	}, WithSteps(1, 1), WithRequireOpsReached())
	spyDiscOnly := newSpyTB(t, "TestWithRequireOpsReachedRejectsDiscardedOnlyOp")
	Check(spyDiscOnly, func(at *T) {
		m, s := 0, 0
		discOnlyDrv.Run(at, &m, &s)
		if m == 2 {
			at.Discard("discard-whenever-second-op-runs")
		}
	}, WithChecks(12), WithSeed(21), WithEnv(nil))
	spyDiscOnly.requireFail(t, spyFailDriverOpsReached,
		"unreached positive-weight operations across 1 checks: DiscardedOnlyOp",
		"DiscardedOnlyOp: 0 executed, 0 ineligible",
	)

	// (e) Single-fault control 4: two distinct Drivers sharing operation name "SharedOp"
	//     track per-driverIdentity without cross-driver masking (and report multiple failing drivers in order).
	drvOne := NewDriver([]Operation[int, *int]{
		Op("SharedOp", func(m *int) { *m++ }, func(*T, *int) {}),
		Op("UnreachedAlpha", func(*int) {}, func(*T, *int) {}).Pre(func(*int) bool { return false }),
	}, WithSteps(1, 2), WithRequireOpsReached())
	drvTwo := NewDriver([]Operation[int, *int]{
		Op("ActiveTwo", func(m *int) { *m++ }, func(*T, *int) {}),
		Op("SharedOp", func(*int) {}, func(*T, *int) {}).Pre(func(*int) bool { return false }),
	}, WithSteps(1, 2), WithRequireOpsReached())
	spyTwoDrv := newSpyTB(t, "TestWithRequireOpsReachedPerDriverIdentityIsolation")
	Check(spyTwoDrv, func(at *T) {
		m1, s1 := 0, 0
		drvOne.Run(at, &m1, &s1)
		m2, s2 := 0, 0
		drvTwo.Run(at, &m2, &s2)
	}, WithChecks(10), WithSeed(5), WithEnv(nil))
	spyTwoDrv.requireFail(t, spyFailDriverOpsReached,
		"Driver #1 unreached positive-weight operations across 4 checks: UnreachedAlpha",
		"Driver #2 unreached positive-weight operations across 4 checks: SharedOp",
	)

	// (f) Single-fault control 5: per-trial same-line distinct NewDriver instances isolate unreached arm.
	spySameLineOps := newSpyTB(t, "TestWithRequireOpsReachedSameLinePerTrialIsolation")
	Check(spySameLineOps, func(at *T) {
		pick := Range(0, 1).Draw(at, "pick")
		okOp := Op("SameOp", func(m *int) { *m++ }, func(*T, *int) {})
		deadOp := Op("DeadSameLine", func(*int) {}, func(*T, *int) {}).Pre(func(*int) bool { return false })
		pair := [2]*Driver[int, *int]{NewDriver([]Operation[int, *int]{okOp}, WithSteps(1, 1), WithRequireOpsReached()), NewDriver([]Operation[int, *int]{okOp, deadOp}, WithSteps(1, 1), WithRequireOpsReached())}
		m, s := 0, 0
		pair[pick].Run(at, &m, &s)
	}, WithChecks(20), WithSeed(13), WithEnv(nil))
	spySameLineOps.requireFail(t, spyFailDriverOpsReached, "DeadSameLine")

	// (g) Single-fault control 6: real property failure is NEVER masked by WithRequireOpsReached.
	failStepDrv := NewDriver([]Operation[int, *int]{
		Op("FailFast", func(m *int) { *m++ }, func(et *T, _ *int) { et.Error("real-sut-bug") }),
		deadFlushOp,
	}, WithSteps(1, 2), WithRequireOpsReached())
	spyNoMask := newSpyTB(t, "TestWithRequireOpsReachedNeverMasksPropertyFailure")
	Check(spyNoMask, func(at *T) {
		m, s := 0, 0
		failStepDrv.Run(at, &m, &s)
	}, WithChecks(10), WithSeed(1), WithEnv(nil))
	spyNoMask.requireFail(t, spyFailProperty, "[step #0: FailFast()] real-sut-bug")

	// (h) Paired valid vs single-fault control 7: unrewound Trial-1 d1 constructed at helper site S(L)
	//     (executing Op1) and reused on Trial 2 as cross-trial I1 (executing Op2) MUST NOT mask an
	//     unreached Op2 on fresh Trial-2+ ephemeral d2 instances constructed at the exact same lexical site S(L)!
	runPromotedPlusSameSiteEphemeral := func(ephemReachesOp2 bool) *spyTB {
		makeSameHelperDrv := func() *Driver[int, *int] {
			return NewDriver([]Operation[int, *int]{
				Op("Op1", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).
					Pre(func(m *int) bool { return *m == 1 }),
				Op("Op2", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).
					Pre(func(m *int) bool { return *m == 2 }),
			}, WithSteps(1, 1), WithRequireOpsReached())
		}
		var d1 *Driver[int, *int]
		trialIdx := 0
		sp := newSpyTB(t, "TestPromotedCrossVsSameLexicalSiteEphemeralOpsReached")
		Check(sp, func(at *T) {
			_ = Range(0, 99).Draw(at, "pick")
			trialIdx++
			s := 0
			// Single lexical site S(L) constructs both Trial-1 d1 (promoted to I1 on Trial 2)
			// and fresh Trial-2+ ephemeral drivers!
			cur := makeSameHelperDrv()
			if trialIdx == 1 {
				d1 = cur
				m1 := 1
				d1.Run(at, &m1, &s)
				return
			}
			// Reused d1 (I1) executes Op2 on Trial >= 2, completing {Op1, Op2} for I1.
			mCross := 2
			d1.Run(at, &mCross, &s)

			// Fresh ephemeral cur constructed at the exact same lexical site S(L):
			mEphem := 1
			if ephemReachesOp2 && trialIdx >= 3 {
				mEphem = 2
			}
			cur.Run(at, &mEphem, &s)
		}, WithChecks(5), WithSeed(17), WithEnv(nil))
		return sp
	}
	runPromotedPlusSameSiteEphemeral(true).requirePass(t)
	runPromotedPlusSameSiteEphemeral(false).requireFail(t, spyFailDriverOpsReached,
		"Driver #1 unreached positive-weight operations across 5 checks: Op2",
		"  operations:\n    Op1: 4 executed, 0 ineligible\n    Op2: 0 executed, 4 ineligible",
	)

	// (i) Paired valid vs single-fault controls 8 & 9: shared S(L) driverIdentity where Trial 0
	//     draws Weight(0) or omits "Dead" while Trial 1+ draws positive weight for "Dead" MUST
	//     merge opSpecs across observations (taking max weight and appending newly observed ops)
	//     and fail WithRequireOpsReached naming "Dead" when "Dead" never executes!
	runTrial0ZeroWeightMerge := func(deadReachable bool) *spyTB {
		makeDynWeightDrv := func(deadWeight uint32) *Driver[int, *int] {
			return NewDriver([]Operation[int, *int]{
				Op("Alive", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }),
				Op("Dead", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).
					Pre(func(*int) bool { return deadReachable }).
					Weight(deadWeight),
			}, WithSteps(1, 2), WithRequireOpsReached())
		}
		sawZeroFirst := false
		sawPosLater := false
		trialSeq := 0
		sp := newSpyTB(t, "TestTrial0ZeroWeightMergedWithLaterPositiveWeightAtSameSite")
		Check(sp, func(at *T) {
			w := uint32(Range(0, 3).Draw(at, "dead_w"))
			if trialSeq == 0 && w == 0 {
				sawZeroFirst = true
			}
			if trialSeq > 0 && w > 0 {
				sawPosLater = true
			}
			trialSeq++
			m, s := 0, 0
			makeDynWeightDrv(w).Run(at, &m, &s)
		}, WithChecks(12), WithSeed(31), WithEnv(nil))
		if !sawZeroFirst || !sawPosLater {
			t.Fatalf("expected Trial 0 w==0 (%v) and later w>0 (%v)", sawZeroFirst, sawPosLater)
		}
		return sp
	}
	runTrial0ZeroWeightMerge(true).requirePass(t)
	runTrial0ZeroWeightMerge(false).requireFail(t, spyFailDriverOpsReached,
		"unreached positive-weight operations",
		"Dead",
	)

	runTrial0OmittedOpMerge := func(deadReachable bool) *spyTB {
		makeVarOpsDrv := func(ops []Operation[int, *int]) *Driver[int, *int] {
			return NewDriver(ops, WithSteps(1, 2), WithRequireOpsReached())
		}
		aliveOp := Op("Alive", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ })
		deadOp := Op("Dead", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).
			Pre(func(*int) bool { return deadReachable })
		sawOmittedFirst := false
		sawIncludedLater := false
		trialSeq := 0
		sp := newSpyTB(t, "TestTrial0OmittedOpMergedWithLaterExtraOpAtSameSite")
		Check(sp, func(at *T) {
			inc := Bool().Draw(at, "inc_dead")
			if trialSeq == 0 && !inc {
				sawOmittedFirst = true
			}
			if trialSeq > 0 && inc {
				sawIncludedLater = true
			}
			trialSeq++
			ops := []Operation[int, *int]{aliveOp}
			if inc {
				ops = append(ops, deadOp)
			}
			m, s := 0, 0
			makeVarOpsDrv(ops).Run(at, &m, &s)
		}, WithChecks(12), WithSeed(37), WithEnv(nil))
		if !sawOmittedFirst || !sawIncludedLater {
			t.Fatalf("expected Trial 0 omitted (%v) and later included (%v)", sawOmittedFirst, sawIncludedLater)
		}
		return sp
	}
	runTrial0OmittedOpMerge(true).requirePass(t)
	runTrial0OmittedOpMerge(false).requireFail(t, spyFailDriverOpsReached,
		"unreached positive-weight operations",
		"Dead",
	)

	// Decreasing weights across observations (Trial 0 Weight(3), Trial 1+ Weight(0)) MUST preserve max weight 3 > 0!
	{
		makeDecWeightDrv := func(w uint32) *Driver[int, *int] {
			return NewDriver([]Operation[int, *int]{
				Op("Alive", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }),
				Op("DeadHighFirst", func(*int) {}, func(*T, *int) {}).
					Pre(func(*int) bool { return false }).
					Weight(w),
			}, WithSteps(1, 1), WithRequireOpsReached())
		}
		seq := 0
		spDec := newSpyTB(t, "TestDecreasingWeightPreservesMaxPositiveWeight")
		Check(spDec, func(at *T) {
			_ = Bool().Draw(at, "b")
			w := uint32(0)
			if seq == 0 {
				w = 3
			}
			seq++
			m, s := 0, 0
			makeDecWeightDrv(w).Run(at, &m, &s)
		}, WithChecks(4), WithSeed(41), WithEnv(nil))
		spDec.requireFail(t, spyFailDriverOpsReached, "DeadHighFirst")
	}

	// (j) Valid controls 10 & 11: discarded-trial-only extra op "UnsupportedOp" at S(L) and
	//     MaxSteps == 0 extra op "ZeroStepsOnlyOp" at S(L) MUST NOT poison passing non-discarded
	//     MaxSteps > 0 trials at the same lexical constructor site S(L)!
	{
		alive := Op("Alive", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ })
		unsupported := Op("UnsupportedOp", func(*int) {}, func(*T, *int) {}).
			Pre(func(*int) bool { return false })
		zeroStepsOnly := Op("ZeroStepsOnlyOp", func(*int) {}, func(*T, *int) {}).
			Pre(func(*int) bool { return false })

		sawDiscardedBranch := false
		sawZeroStepsBranch := false
		spNoPoison := newSpyTB(t, "TestDiscardedAndZeroMaxStepsPhasesDoNotPoisonSharedSiteOpSpecs")
		Check(spNoPoison, func(at *T) {
			kind := Range(0, 2).Draw(at, "kind")
			ops := []Operation[int, *int]{alive}
			minSteps, maxSteps := 1, 2
			switch kind {
			case 1:
				sawDiscardedBranch = true
				ops = []Operation[int, *int]{alive, unsupported}
			case 2:
				sawZeroStepsBranch = true
				ops = []Operation[int, *int]{alive, zeroStepsOnly}
				minSteps, maxSteps = 0, 0
			}
			m, s := 0, 0
			NewDriver(ops, WithSteps(minSteps, maxSteps), WithRequireOpsReached()).Run(at, &m, &s)
			if kind == 1 {
				at.Discard("unsupported-mode")
			}
		}, WithChecks(20), WithSeed(53), WithEnv(nil))
		if !sawDiscardedBranch || !sawZeroStepsBranch {
			t.Fatalf("expected both discarded (%v) and maxSteps==0 (%v) branches to run",
				sawDiscardedBranch, sawZeroStepsBranch)
		}
		spNoPoison.requirePass(t)
	}

	// 2. Paired positive vs panicking GoStringer fallback across Pointer (nil & non-nil),
	//    Slice (nil & non-nil), Map (nil & non-nil), Struct, Array, and Scalar kinds,
	//    plus panicking InputOp.Format fallback during Driver.Replay failure attribution.
	goStringPairs := []struct {
		name     string
		okVal    any
		wantOK   string
		boomVal  any
		wantFall string
	}{
		{"ptr_live", &faultPtrGoStr{X: 3}, "okPtr(3)", &faultPtrGoStr{X: -1}, "&assay.faultPtrGoStr{X: -1}"},
		{"ptr_nil", &faultPtrGoStr{X: 0}, "okPtr(0)", (*faultPtrGoStr)(nil), "(*assay.faultPtrGoStr)(nil)"},
		{"slice_live", faultSliceGoStr{4, 5}, "okSlice(2)", faultSliceGoStr{-1, 2}, "assay.faultSliceGoStr{-1, 2}"},
		{"slice_nil", faultSliceGoStr{}, "okSlice(0)", faultSliceGoStr(nil), "assay.faultSliceGoStr(nil)"},
		{"map_live", faultMapGoStr{"ok": 1}, "okMap(1)", faultMapGoStr{"bad": -1}, `assay.faultMapGoStr{"bad": -1}`},
		{"map_nil", faultMapGoStr{}, "okMap(0)", faultMapGoStr(nil), "assay.faultMapGoStr(nil)"},
		{"struct_val", faultStructGoStr{X: 8}, "okStruct(8)", faultStructGoStr{X: -2}, "assay.faultStructGoStr{X: -2}"},
		{"array_val", faultArrayGoStr{1, 2}, "okArray(1,2)", faultArrayGoStr{-1, 2}, "assay.faultArrayGoStr{-1, 2}"},
		{"scalar_val", faultScalarGoStr(9), "okScalar(9)", faultScalarGoStr(-3), "-3"},
	}
	for _, tc := range goStringPairs {
		if got := FormatValue(tc.okVal); got != tc.wantOK {
			t.Fatalf("%s ok GoStringer = %s, want %s", tc.name, got, tc.wantOK)
		}
		if got := FormatValue(tc.boomVal); got != tc.wantFall {
			t.Fatalf("%s panicking GoStringer fallback = %s, want %s", tc.name, got, tc.wantFall)
		}
	}

	panicAttrOp := OpIn("PanicAttrOp",
		func(*int) *Gen[[]int] { return Just([]int{}) },
		func(*int, []int) {},
		func(et *T, _ *int, _ []int) { et.Error("replay-attr-err") },
	).Format(func(xs []int) string {
		return strconv.Itoa(xs[0]) // panics on empty slice during Replay step attribution!
	})
	panicAttrDrv := NewDriver([]Operation[int, *int]{panicAttrOp})
	spyRepPanicFmt := newSpyTB(t, "TestReplayStepAttributionRecoversPanickingCustomFormat")
	rm, rs := 0, 0
	panicAttrDrv.Replay(spyRepPanicFmt, &rm, &rs, panicAttrOp.Call([]int{}))
	if !spyRepPanicFmt.Failed() || !strings.Contains(spyRepPanicFmt.joinedErrors(), "[step #0: PanicAttrOp([]int{})] replay-attr-err") {
		t.Fatalf("Replay step attribution failed to recover panicking Format: %s", spyRepPanicFmt.joinedErrors())
	}

	// 3. Driver.Replay contract refusals (unregistered op and false Pre(&m)) MUST remain unprefixed!
	foreignOp := Op("Foreign", func(*int) {}, func(*T, *int) {})
	preFalseOp := Op("Blocked", func(*int) {}, func(*T, *int) {}).Pre(func(*int) bool { return false })
	contractDrv := NewDriver([]Operation[int, *int]{preFalseOp})

	for _, contractCase := range []struct {
		name string
		call Call[int, *int]
		want string
	}{
		{"unregistered_call", foreignOp.Call(), "not a registered operation of this Driver"},
		{"false_pre_call", preFalseOp.Call(), "violated precondition Pre(&m)"},
	} {
		spC := newSpyTB(t, "TestReplayContractUnprefixed_"+contractCase.name)
		Check(spC, func(at *T) {
			_ = Bool().Draw(at, "b")
			m, s := 0, 0
			contractDrv.Replay(at, &m, &s, contractCase.call)
		}, WithChecks(1), WithEnv(nil))
		msgC := spC.requireFail(t, spyFailContract, contractCase.want)
		if strings.Contains(msgC, "[step #") || strings.Contains(msgC, "[init invariant]") {
			t.Fatalf("%s contract error was falsely prefixed with step attribution:\n%s",
				contractCase.name, msgC)
		}
	}
}

func TestTestingTBBridgePreconditionPanicsAndFailClosedContractRefusals(t *testing.T) {
	// 1. Nil and inactive *T panics on (*T).TestingTB() and on fail-closed bridge methods
	//    called after a trial *T becomes inactive.
	var nilAssayT *T
	assertPanics(t, "nil (*T).TestingTB", func() { _ = nilAssayT.TestingTB() }, "TestingTB called on nil *T")
	inactiveT := &T{}
	assertPanics(t, "inactive (*T).TestingTB", func() { _ = inactiveT.TestingTB() }, "TestingTB called on inactive *T")

	var postTrialTB testing.TB
	var livePlan Plan[int, *int]
	noopStepOp := Op("NoopStep", func(m *int) { *m++ }, func(*T, *int) {})
	noopDrv := NewDriver([]Operation[int, *int]{noopStepOp}, WithSteps(1, 1))
	spyCapture := newSpyTB(t, "CaptureInactiveTestingTB")
	Check(spyCapture, func(at *T) {
		livePlan = noopDrv.GenPlan(func() int { return 0 }).Draw(at, "lp")
		postTrialTB = at.TestingTB()
		assertPanics(t, "nested Check(at.TestingTB())", func() {
			Check(at.TestingTB(), func(*T) {})
		}, "nested or leaked *assay.T passed as outer TB to Check")
		assertPanics(t, "nested AssertShrinks(at.TestingTB())", func() {
			AssertShrinks(at.TestingTB(), Bool(), func(bool) bool { return true }, func(bool) bool { return true })
		}, "nested or leaked *assay.T passed as outer TB to AssertShrinks")
	}, WithChecks(1), WithEnv(nil))
	spyCapture.requirePass(t)

	// Inactive post-trial TestingTB() and zero/typed-nil *testingTBBridge panic upfront across
	// Check, AssertShrinks, Plan.Run, Plan.CheckInit, Step.Exec, and Driver.Replay (including zero Plan{}).
	assertPanics(t, "Check(inactive testingTBBridge)", func() {
		Check(testingTBBridge{at: inactiveT}, func(*T) {})
	}, "nested or leaked *assay.T passed as outer TB to Check")
	assertPanics(t, "AssertShrinks(inactive testingTBBridge)", func() {
		AssertShrinks(testingTBBridge{at: inactiveT}, Bool(), func(bool) bool { return true }, func(bool) bool { return true })
	}, "nested or leaked *assay.T passed as outer TB to AssertShrinks")
	assertPanics(t, "Check(new(testingTBBridge))", func() {
		Check(new(testingTBBridge), func(*T) {})
	}, "nested or leaked *assay.T passed as outer TB to Check")
	assertPanics(t, "AssertShrinks(new(testingTBBridge))", func() {
		AssertShrinks(new(testingTBBridge), Bool(), func(bool) bool { return true }, func(bool) bool { return true })
	}, "nested or leaked *assay.T passed as outer TB to AssertShrinks")
	assertPanics(t, "Check((*testingTBBridge)(nil))", func() {
		Check((*testingTBBridge)(nil), func(*T) {})
	}, "Check requires non-nil TB")
	assertPanics(t, "AssertShrinks((*testingTBBridge)(nil))", func() {
		AssertShrinks((*testingTBBridge)(nil), Bool(), func(bool) bool { return true }, func(bool) bool { return true })
	}, "AssertShrinks requires non-nil TB")

	sutVal, modelVal := 0, 0
	liveStep := livePlan.Steps()[0]
	var zeroPlan Plan[int, *int]
	assertPanics(t, "Plan.Run(inactive postTrialTB)", func() {
		livePlan.Run(postTrialTB, &sutVal)
	}, "Driver callback invoked with nil or inactive *assay.T")
	assertPanics(t, "zero Plan.Run(inactive postTrialTB)", func() {
		zeroPlan.Run(postTrialTB, &sutVal)
	}, "Driver callback invoked with nil or inactive *assay.T")
	assertPanics(t, "Plan.CheckInit(inactive postTrialTB)", func() {
		livePlan.CheckInit(postTrialTB, &sutVal)
	}, "Driver callback invoked with nil or inactive *assay.T")
	assertPanics(t, "zero Plan.CheckInit(inactive postTrialTB)", func() {
		zeroPlan.CheckInit(postTrialTB, &sutVal)
	}, "Driver callback invoked with nil or inactive *assay.T")
	assertPanics(t, "Step.Exec(inactive postTrialTB)", func() {
		liveStep.Exec(postTrialTB, &sutVal)
	}, "Driver callback invoked with nil or inactive *assay.T")
	assertPanics(t, "Driver.Replay(inactive postTrialTB)", func() {
		noopDrv.Replay(postTrialTB, &modelVal, &sutVal, noopStepOp.Call())
	}, "Driver callback invoked with nil or inactive *assay.T")
	assertPanics(t, "zero Plan.Run((*testingTBBridge)(nil))", func() {
		zeroPlan.Run((*testingTBBridge)(nil), &sutVal)
	}, "Driver callback invoked with nil or inactive *assay.T")
	assertPanics(t, "zero Plan.Run(new(testingTBBridge))", func() {
		zeroPlan.Run(new(testingTBBridge), &sutVal)
	}, "Driver callback invoked with nil or inactive *assay.T")

	assertPanics(t, "inactive TestingTB.Skip", func() { postTrialTB.Skip("late") }, "TestingTB.Skip called on inactive *T")
	assertPanics(t, "inactive TestingTB.Skipf", func() { postTrialTB.Skipf("late %d", 1) }, "TestingTB.Skipf called on inactive *T")
	assertPanics(t, "inactive TestingTB.SkipNow", func() { postTrialTB.SkipNow() }, "TestingTB.SkipNow called on inactive *T")
	assertPanics(t, "inactive TestingTB.Setenv", func() { postTrialTB.Setenv("K", "V") }, "TestingTB.Setenv called on inactive *T")
	assertPanics(t, "inactive TestingTB.Chdir", func() { postTrialTB.Chdir(".") }, "TestingTB.Chdir called on inactive *T")
	assertPanics(t, "inactive TestingTB.Attr", func() { postTrialTB.Attr("k", "v") }, "TestingTB.Attr called on inactive *T")
	assertPanics(t, "inactive TestingTB.ArtifactDir", func() { _ = (testingTBBridge{at: inactiveT}).ArtifactDir() }, "TestingTB.ArtifactDir called on inactive *T")

	// 2. Active trial fail-closed contract refusals (non-shrinkable ShrinkTrials == 0)
	//    across Skip, Skipf, SkipNow, Setenv, Chdir, Attr, and ArtifactDir, plus standalone
	//    Driver.Replay nonExitingTB controls verifying caller-site attribution.
	failClosedCases := []struct {
		name    string
		wantSub string
		invoke  func(at *T)
	}{
		{"Skip", "TestingTB.Skip: skipping the outer test is forbidden inside a property trial, skip on the outer *testing.T before Check or call (*assay.T).Discard", func(at *T) { at.TestingTB().Skip("skip-arg") }},
		{"Skipf", "TestingTB.Skipf: skipping the outer test is forbidden inside a property trial, skip on the outer *testing.T before Check or call (*assay.T).Discard", func(at *T) { at.TestingTB().Skipf("skip-%d", 2) }},
		{"SkipNow", "TestingTB.SkipNow: skipping the outer test is forbidden inside a property trial, skip on the outer *testing.T before Check or call (*assay.T).Discard", func(at *T) { at.TestingTB().SkipNow() }},
		{"Setenv", "TestingTB.Setenv: process environment mutation violates per-trial isolation", func(at *T) { at.TestingTB().Setenv("ASSAY_TEST_K", "V") }},
		{"Chdir", "TestingTB.Chdir: process working-directory mutation violates per-trial isolation", func(at *T) { at.TestingTB().Chdir(".") }},
		{"Attr", "TestingTB.Attr: outer test attributes cannot be isolated across search and shrink trials", func(at *T) { at.TestingTB().Attr("suite", "val") }},
		{"ArtifactDir", "TestingTB.ArtifactDir: outer test artifact directories are shared across trials, use TempDir() for per-trial scratch directories or call (*testing.T).ArtifactDir outside Check", func(at *T) { _ = (testingTBBridge{at: at}).ArtifactDir() }},
	}

	for _, fc := range failClosedCases {
		spTrial := newSpyTB(t, "TestTestingTBFailClosedTrial_"+fc.name)
		stTrial := Check(spTrial, func(at *T) {
			_ = Range(0, 50).Draw(at, "n")
			fc.invoke(at)
			t.Errorf("%s returned instead of aborting active trial", fc.name)
		}, WithChecks(5), WithSeed(11), WithEnv(nil))
		spTrial.requireFail(t, spyFailContract, fc.wantSub)
		if stTrial.ShrinkTrials != 0 {
			t.Fatalf("%s contract refusal ran %d shrink trials, want 0", fc.name, stTrial.ShrinkTrials)
		}

		ne := nonExitingTB{spyTB: newSpyTB(t, "TestTestingTBFailClosedStandalone_"+fc.name)}
		opFC := Op("Call"+fc.name, func(*int) {}, func(et *T, _ *int) {
			fc.invoke(et)
		})
		m, s := 0, 0
		NewDriver([]Operation[int, *int]{opFC}).Replay(ne, &m, &s, opFC.Call())
		ne.requireCallerSitesExternal(t)
		ne.requireFail(t, spyFailContract, fc.wantSub)

		// Active trial Cleanup and child goroutine fail-closed contract refusals (ShrinkTrials == 0).
		spTrialClean := newSpyTB(t, "TestTestingTBFailClosedTrialCleanup_"+fc.name)
		stTrialClean := Check(spTrialClean, func(at *T) {
			_ = Range(0, 50).Draw(at, "n")
			at.TestingTB().Cleanup(func() {
				fc.invoke(at)
			})
		}, WithChecks(5), WithSeed(11), WithEnv(nil))
		spTrialClean.requireFail(t, spyFailContract, fc.wantSub)
		if stTrialClean.ShrinkTrials != 0 {
			t.Fatalf("%s Cleanup contract refusal ran %d shrink trials, want 0", fc.name, stTrialClean.ShrinkTrials)
		}

		spTrialChild := newSpyTB(t, "TestTestingTBFailClosedTrialChild_"+fc.name)
		stTrialChild := Check(spTrialChild, func(at *T) {
			_ = Range(0, 50).Draw(at, "n")
			done := make(chan struct{})
			go func() {
				defer close(done)
				fc.invoke(at)
			}()
			<-done
		}, WithChecks(5), WithSeed(11), WithEnv(nil))
		spTrialChild.requireFail(t, spyFailContract, fc.wantSub)
		if stTrialChild.ShrinkTrials != 0 {
			t.Fatalf("%s child-goroutine contract refusal ran %d shrink trials, want 0", fc.name, stTrialChild.ShrinkTrials)
		}
	}

	// Standalone Cleanup fail-closed contract refusal via 2-level Helper() attributes exact caller file:line.
	{
		innerSetenvHelper := func(tb testing.TB) {
			tb.Helper()
			tb.Setenv("ASSAY_CLEANUP_K", "V")
		}
		outerSetenvHelper := func(tb testing.TB) {
			tb.Helper()
			innerSetenvHelper(tb)
		}
		var wantCleanContractSite string
		spClean := newSpyTB(t, "TestTestingTBFailClosedStandaloneCleanupSite")
		opClean := Op("RegCleanupSetenv", func(*int) {}, func(et *T, _ *int) {
			tb := et.TestingTB()
			tb.Cleanup(func() {
				_, f, l, _ := runtime.Caller(0)
				wantCleanContractSite = filepath.Base(f) + ":" + strconv.Itoa(l+2)
				outerSetenvHelper(tb)
			})
		})
		m, s := 0, 0
		NewDriver([]Operation[int, *int]{opClean}).Replay(spClean, &m, &s, opClean.Call())
		doneClean := make(chan struct{})
		go func() {
			defer close(doneClean)
			spClean.runCleanups()
		}()
		<-doneClean
		spClean.requireCallerSitesExternal(t)
		spClean.requireFail(t, spyFailContract, "TestingTB.Setenv: process environment mutation violates per-trial isolation")
		requireSpyEventAtExactSite(t, spClean, "fatal", wantCleanContractSite)
	}
}

func TestRecursiveNilAndUninitializedStepReturnNonPoisoningFaultControl(t *testing.T) {
	// Transient nil or uninitialized *Gen returned by Recursive's step callback panics with a
	// clear contract message and does not poison subsequent draws once the fault clears.
	mode := 0
	calls := 0
	recStepFaultGen := Recursive(Just(10), func(*Gen[int]) *Gen[int] {
		calls++
		switch mode {
		case 0:
			return nil
		case 1:
			return &Gen[int]{}
		default:
			return Just(20)
		}
	})

	spyNilStep := newSpyTB(t, "TestRecursiveStepNilReturn")
	Check(spyNilStep, func(at *T) {
		_ = recStepFaultGen.Draw(at, "r")
	}, WithChecks(20), WithSeed(7), WithShrinkTrials(0), WithEnv(nil))
	spyNilStep.requireFail(t, spyFailProperty, "panic: assay: Recursive step callback returned nil *Gen")

	mode = 1
	spyZeroStep := newSpyTB(t, "TestRecursiveStepZeroGenReturn")
	Check(spyZeroStep, func(at *T) {
		_ = recStepFaultGen.Draw(at, "r")
	}, WithChecks(20), WithSeed(7), WithShrinkTrials(0), WithEnv(nil))
	spyZeroStep.requireFail(t, spyFailProperty, "panic: assay: Recursive step callback returned nil *Gen")

	mode = 2
	beforeOK := calls
	spyRecovered := newSpyTB(t, "TestRecursiveStepRecoveredValidReturn")
	Check(spyRecovered, func(at *T) {
		v := recStepFaultGen.Draw(at, "r")
		if v != 10 && v != 20 {
			at.Fatalf("unexpected Recursive draw %d", v)
		}
	}, WithChecks(20), WithSeed(7), WithEnv(nil))
	spyRecovered.requirePass(t)
	if calls != beforeOK+1 {
		t.Fatalf("Recursive step callback invoked %d times after recovery, want exact 1", calls-beforeOK)
	}
}

func TestWithRequireOpsReachedEarlyStopsAndMustExhaustUniqueSliceHintFaultMatrix(t *testing.T) {
	// 1. WithRequireOpsReached() includes "  early stops: <N>" when the failing driver stopped
	//    early due to zero eligible ops before planned steps, and omits "early stops:" when 0.
	onceOp := Op("OnceOnly", func(m *int) { *m = 1 }, func(*T, *int) {}).
		Pre(func(m *int) bool { return *m == 0 })
	neverOp := Op("NeverEligible", func(m *int) { *m = 2 }, func(*T, *int) {}).
		Pre(func(*int) bool { return false })
	earlyStopDrv := NewDriver([]Operation[int, *int]{onceOp, neverOp}, WithSteps(1, 3), WithRequireOpsReached())

	spyEarlyReq := newSpyTB(t, "TestWithRequireOpsReachedRendersEarlyStops")
	Check(spyEarlyReq, func(at *T) {
		m, s := 0, 0
		earlyStopDrv.Run(at, &m, &s)
	}, WithChecks(6), WithSeed(3), WithEnv(nil))
	outEarly := spyEarlyReq.requireFail(t, spyFailDriverOpsReached,
		"Driver #1 unreached positive-weight operations across 3 checks: NeverEligible",
		"    NeverEligible: 0 executed, 5 ineligible",
		"    OnceOnly: 3 executed, 2 ineligible",
		"\n  early stops: 2",
	)
	if !strings.HasSuffix(outEarly, "\n  early stops: 2") {
		t.Fatalf("hoisted WithRequireOpsReached early-stop suffix mismatch:\n%s", outEarly)
	}

	// Trial-local provisional Driver with WithRequireOpsReached() routes earlyStops through
	// provisionalObs and statefulVacuityAggregator.sweep into commitOps.
	spyProvEarlyReq := newSpyTB(t, "TestWithRequireOpsReachedProvisionalDriverRendersEarlyStops")
	Check(spyProvEarlyReq, func(at *T) {
		m, s := 0, 0
		provDrv := NewDriver([]Operation[int, *int]{onceOp, neverOp}, WithSteps(1, 4), WithRequireOpsReached())
		provDrv.Run(at, &m, &s)
	}, WithChecks(8), WithSeed(3), WithEnv(nil))
	outProvEarly := spyProvEarlyReq.requireFail(t, spyFailDriverOpsReached,
		"Driver #1 unreached positive-weight operations across 4 checks: NeverEligible",
		"    NeverEligible: 0 executed, 7 ineligible",
		"    OnceOnly: 4 executed, 3 ineligible",
		"\n  early stops: 3",
	)
	if !strings.HasSuffix(outProvEarly, "\n  early stops: 3") {
		t.Fatalf("provisional WithRequireOpsReached early-stop suffix mismatch:\n%s", outProvEarly)
	}

	// Paired control with 0 early stops omits "early stops:".
	alwaysOp := Op("AlwaysEligible", func(m *int) { *m++ }, func(*T, *int) {})
	noEarlyDrv := NewDriver([]Operation[int, *int]{alwaysOp, neverOp}, WithSteps(2, 2), WithRequireOpsReached())
	spyNoEarlyReq := newSpyTB(t, "TestWithRequireOpsReachedOmitsZeroEarlyStops")
	Check(spyNoEarlyReq, func(at *T) {
		m, s := 0, 0
		noEarlyDrv.Run(at, &m, &s)
	}, WithChecks(3), WithSeed(3), WithEnv(nil))
	outNoEarly := spyNoEarlyReq.requireFail(t, spyFailDriverOpsReached,
		"AlwaysEligible: 2 executed, 0 ineligible",
		"NeverEligible: 0 executed, 2 ineligible",
	)
	if strings.Contains(outNoEarly, "early stops:") {
		t.Fatalf("0-early-stop WithRequireOpsReached output unexpectedly included early stops:\n%s", outNoEarly)
	}

	// 2. MustExhaust(maxCases) limit-exceeded diagnostic matrix:
	//    (a) Valid positive control: small UniqueSlice domain exhausts cleanly within maxCases.
	spyValidExh := newSpyTB(t, "TestMustExhaustUniqueSliceSmallDomainPass")
	stValidExh := Check(spyValidExh, func(at *T) {
		xs := UniqueSlice(Range(1, 3), 2, 2).Draw(at, "xs")
		if len(xs) != 2 || xs[0] == xs[1] {
			at.Fatalf("invalid unique pair %v", xs)
		}
	}, MustExhaust(20), WithEnv(nil))
	spyValidExh.requirePass(t)
	if stValidExh.Checks != 6 || !stValidExh.Exhausted {
		t.Fatalf("UniqueSlice(1..3, 2, 2) exhausted %d checks, want exact 6", stValidExh.Checks)
	}

	//    (b) Zero-discard MustExhaust limit-exceeded omits discard reasons and UniqueSlice hint.
	spyZeroDiscExh := newSpyTB(t, "TestMustExhaustLimitZeroDiscards")
	Check(spyZeroDiscExh, func(at *T) {
		_ = Range(1, 50).Draw(at, "n")
	}, MustExhaust(4), WithEnv(nil))
	outZeroDisc := spyZeroDiscExh.requireFail(t, spyFailContract,
		"MustExhaust(4) reached trial limit (4 checks, 0 discards) before exhausting domain",
	)
	if strings.Contains(outZeroDisc, "  discard ") || strings.Contains(outZeroDisc, "PermSlice") {
		t.Fatalf("zero-discard MustExhaust limit unexpectedly included discard histogram or hint:\n%s", outZeroDisc)
	}

	//    (c) Filter/Discard MustExhaust limit-exceeded appends sorted discard reasons without UniqueSlice hint.
	spyFilterExh := newSpyTB(t, "TestMustExhaustLimitWithFilterAndDiscardReasons")
	Check(spyFilterExh, func(at *T) {
		n := Range(1, 30).Filter(func(v int) bool { return v%2 == 0 }).Draw(at, "even")
		if n%4 == 0 {
			at.Discard("multiple-of-4")
		}
	}, MustExhaust(5), WithEnv(nil))
	outFilterExh := spyFilterExh.requireFail(t, spyFailContract,
		"before exhausting domain",
		"  discard filter@",
		"  discard multiple-of-4:",
	)
	if strings.Contains(outFilterExh, "PermSlice") {
		t.Fatalf("non-UniqueSlice MustExhaust limit unexpectedly included UniqueSlice hint:\n%s", outFilterExh)
	}

	//    (d) UniqueSlice and UniqueSliceBy collision discards append sorted discard reasons AND PermSlice/Subslice hint.
	spyUniqueExh := newSpyTB(t, "TestMustExhaustLimitWithUniqueSliceHint")
	Check(spyUniqueExh, func(at *T) {
		_ = UniqueSlice(Range(1, 5), 4, 4).Draw(at, "u")
	}, MustExhaust(5), WithEnv(nil))
	spyUniqueExh.requireFail(t, spyFailContract,
		"  discard unique@",
		"  hint: UniqueSlice and UniqueSliceBy sample with replacement and discard duplicate collisions under MustExhaust, consider PermSlice or Subslice over a finite slice for zero-discard exhaustion",
	)

	spyUniqueByExh := newSpyTB(t, "TestMustExhaustLimitWithUniqueSliceByHint")
	Check(spyUniqueByExh, func(at *T) {
		_ = UniqueSliceBy(Range(1, 5), 4, 4, func(v int) int { return v }).Draw(at, "ub")
	}, MustExhaust(5), WithEnv(nil))
	spyUniqueByExh.requireFail(t, spyFailContract,
		"  discard uniqueby@",
		"  hint: UniqueSlice and UniqueSliceBy sample with replacement and discard duplicate collisions under MustExhaust",
	)

	//    (e) Negative controls: user t.Discard("unique@custom") and t.Discard("uniqueby@custom")
	//        print the discard reasons WITHOUT falsely emitting uniqueSliceExhaustHint.
	for _, customReason := range []string{"unique@custom", "uniqueby@custom"} {
		spyCustomPref := newSpyTB(t, "TestMustExhaustCustomPrefixNoFalseHint_"+customReason)
		Check(spyCustomPref, func(at *T) {
			n := Range(1, 30).Draw(at, "n")
			if n%2 == 0 {
				at.Discard(customReason)
			}
		}, MustExhaust(5), WithEnv(nil))
		outCustom := spyCustomPref.requireFail(t, spyFailContract,
			"before exhausting domain",
			"  discard "+customReason+":",
		)
		if strings.Contains(outCustom, "PermSlice") || strings.Contains(outCustom, "UniqueSlice") {
			t.Fatalf("t.Discard(%q) under MustExhaust falsely emitted UniqueSlice hint:\n%s",
				customReason, outCustom)
		}
	}
}
