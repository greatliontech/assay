package assay

import (
	"bytes"
	"context"
	"fmt"
	"go/ast"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"math"
	"os"
	"reflect"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
	"github.com/greatliontech/assay/internal/shrink"
)

// Determinism, replay equivalence, normal-exit span recording,
// trial lifecycle outcome lattice, synctest bubble safety, and MakeFuzz totality.

var replayTokenRe = regexp.MustCompile(`ASSAY_REPLAY="(assay1:[A-Za-z0-9_-]+)"`)

func extractReplayToken(s string) (string, bool) {
	m := replayTokenRe.FindStringSubmatch(s)
	if len(m) != 2 {
		return "", false
	}
	return m[1], true
}

func TestRunnerDeterminismAndReplayEquivalenceLaw(t *testing.T) {
	intG := testIntGen(-500, 500, 0)
	strG := testRunesGen(0, 8, nil)

	runSeq := func() ([]int64, []string, Stats) {
		spy := newSpyTB(t, "TestDet")
		var xs []int64
		var ss []string
		st := Check(spy, func(at *T) {
			x := intG.Draw(at, "x")
			s := strG.Draw(at, "s")
			at.Classify("neg", x < 0)
			xs = append(xs, x)
			ss = append(ss, s)
		}, WithChecks(35), WithEnv(nil))
		if spy.Failed() {
			t.Fatalf("unexpected spy failure: %s", spy.joinedErrors())
		}
		return xs, ss, st
	}

	xs1, ss1, st1 := runSeq()
	xs2, ss2, st2 := runSeq()
	if st1.Seed != st2.Seed || st1.Checks != 35 || !slices.Equal(xs1, xs2) || !slices.Equal(ss1, ss2) {
		t.Fatalf("determinism law violated: st1=%+v st2=%+v", st1, st2)
	}

	// Failing run produces a complete or prefix token that replays to the exact same drawn values.
	failSpy := newSpyTB(t, "TestReplayLaw/Sub$1")
	var shrunkPair [2]int64
	prop := func(at *T) {
		a := intG.Draw(at, "a")
		b := intG.Draw(at, "b")
		at.Event("checked")
		if a >= 12 && b <= -7 {
			shrunkPair = [2]int64{a, b}
			at.Fatalf("boom a=%d b=%d", a, b)
		}
	}
	stFail := Check(failSpy, prop, WithChecks(200), WithSeed(42), WithEnv(nil))
	if !failSpy.Failed() || shrunkPair != [2]int64{12, -7} || stFail.ShrinkTrials == 0 {
		t.Fatalf("expected minimized (12, -7), got %v (failed=%v, err=%s)", shrunkPair, failSpy.Failed(), failSpy.joinedErrors())
	}
	tokStr, ok := extractReplayToken(failSpy.joinedErrors())
	if !ok {
		t.Fatalf("missing ASSAY_REPLAY token in failure report:\n%s", failSpy.joinedErrors())
	}
	// Fatal unwinds mid-trial -> token MUST be a prefix token with zero synthetic trailing PopSpan!
	decoded, err := ir.DecodeToken(tokStr)
	if err != nil || !decoded.IsPrefix {
		t.Fatalf("expected valid prefix token after Fatal, got isPrefix=%v err=%v", decoded.IsPrefix, err)
	}

	// Replaying that exact token under ASSAY_REPLAY executes 1 trial hitting exact (12, -7).
	repSpy := newSpyTB(t, "TestReplayLaw/Sub$1")
	shrunkPair = [2]int64{}
	stRep := Check(repSpy, prop, mapEnv(map[string]string{"ASSAY_REPLAY": tokStr}))
	if !repSpy.Failed() || stRep.Checks != 1 || stRep.ShrinkTrials != 0 || stRep.Targets != nil || shrunkPair != [2]int64{12, -7} {
		t.Fatalf("ASSAY_REPLAY did not reproduce exact (12, -7): pair=%v stats=%+v err=%s",
			shrunkPair, stRep, repSpy.joinedErrors())
	}

	// Non-fatal Error returns normally -> token MUST be a complete token (!IsPrefix) with balanced spans!
	nonFatalSpy := newSpyTB(t, "TestCompleteTok")
	nonFatalProp := func(at *T) {
		v := Custom(func(inner *T) int64 {
			x := inner.chooseInt(0, 50, 0, choicetree.DistBiased)
			if x >= 9 {
				inner.Errorf("non-fatal x=%d", x)
			}
			return x
		}).Draw(at, "v")
		_ = v
	}
	Check(nonFatalSpy, nonFatalProp, WithSeed(7), WithEnv(nil))
	cTokStr, ok := extractReplayToken(nonFatalSpy.joinedErrors())
	if !ok {
		t.Fatalf("missing token on non-fatal failure:\n%s", nonFatalSpy.joinedErrors())
	}
	cTok, err := ir.DecodeToken(cTokStr)
	if err != nil || cTok.IsPrefix {
		t.Fatalf("expected complete token on normal-return Errorf, got isPrefix=%v err=%v", cTok.IsPrefix, err)
	}

	// Aborting mid-Draw via Fatal MUST NOT emit synthetic trailing PopSpan(SpanDraw)!
	abortSpy := newSpyTB(t, "TestMidDrawAbort")
	Check(abortSpy, func(at *T) {
		_ = Custom(func(inner *T) int64 {
			v := inner.chooseInt(0, 20, 0, choicetree.DistBiased)
			if v >= 5 {
				inner.Fatal("mid-draw fatal")
			}
			return v
		}).Draw(at, "mid")
	}, WithSeed(99), WithEnv(nil))
	midTokStr, ok := extractReplayToken(abortSpy.joinedErrors())
	if !ok {
		t.Fatalf("missing token on mid-draw abort")
	}
	midTok, err := ir.DecodeToken(midTokStr)
	if err != nil || !midTok.IsPrefix {
		t.Fatalf("mid-draw token decode: isPrefix=%v err=%v", midTok.IsPrefix, err)
	}
	if len(midTok.Events) == 0 || midTok.Events[len(midTok.Events)-1].Kind == ir.EvPopSpan {
		t.Fatalf("mid-draw abort appended synthetic trailing PopSpan: %+v", midTok.Events)
	}

	// Recovered mid-Draw panic followed by second depth-0 Draw and normal return MUST:
	// (a) restore drawDepth to 0 so the second Draw is captured,
	// (b) mark the trial as a prefix token (len(spanKindStack) > 0) so EncodeToken/DecodeToken never fails with ErrUnclosedSpans,
	// (c) replay cleanly under ASSAY_REPLAY!
	recMidSpy := newSpyTB(t, "TestRecoveredMidDrawPanic")
	recMidProp := func(at *T) {
		func() {
			defer func() {
				if r := recover(); r != nil {
					at.Errorf("recovered mid-draw: %v", r)
				}
			}()
			_ = Custom(func(inner *T) int64 {
				_ = inner.chooseInt(0, 10, 0, choicetree.DistBiased)
				panic("mid-draw-boom")
			}).Draw(at, "unclosed")
		}()
		second := testIntGen(7, 7, 7).Draw(at, "after_recover")
		if second != 7 {
			at.Fatalf("got %d", second)
		}
	}
	Check(recMidSpy, recMidProp, WithChecks(5), WithShrinkTrials(0), WithEnv(nil))
	recMidOut := recMidSpy.requireFail(t, spyFailProperty, "recovered mid-draw: mid-draw-boom", "draw after_recover = 7")
	recMidTokStr, ok := extractReplayToken(recMidOut)
	if !ok {
		t.Fatalf("missing token after recovered mid-draw panic:\n%s", recMidOut)
	}
	recMidTok, err := ir.DecodeToken(recMidTokStr)
	if err != nil || !recMidTok.IsPrefix {
		t.Fatalf("recovered mid-draw panic emitted invalid/non-prefix token: isPrefix=%v err=%v", recMidTok.IsPrefix, err)
	}
	recMidRep := newSpyTB(t, "TestRecoveredMidDrawPanic")
	Check(recMidRep, recMidProp, mapEnv(map[string]string{"ASSAY_REPLAY": recMidTokStr}))
	recMidRep.requireFail(t, spyFailProperty, "recovered mid-draw: mid-draw-boom", "draw after_recover = 7")

	// Cross-primitive shrink + flaky-replay + ASSAY_REPLAY equivalence across all 7 Choice-IR primitives!
	lo32, hi32, _ := ir.Float32RangeBounds(-20, 20, 0)
	lo64, hi64, _ := ir.Float64RangeBounds(-20, 20, 0)
	abB := ir.ByteRangeAlphabet('a', 'd')
	abR := ir.CustomRuneAlphabet("abcd")
	multiGen := Weighted(
		Alt(1, Custom(func(at *T) int {
			_ = testBoolGen(0.5).draw(at)
			_ = testUintGen(0, 50).draw(at)
			_ = testFloat32Gen(0, lo32, hi32, choicetree.DistBiased).draw(at)
			_ = testFloat64Gen(0, lo64, hi64, choicetree.DistBiased).draw(at)
			_ = testBytesGen(1, 3, &abB).draw(at)
			_ = testRunesGen(1, 3, &abR).draw(at)
			_ = testRuneGen(&abR).draw(at)
			_ = Slice(testIntGen(0, 5, 0), 2, 2).draw(at) // fixed minLen == maxLen
			xs := Slice(testIntGen(0, 20, 0), 1, 4).draw(at)
			return len(xs)
		})),
		Alt(2, Custom(func(at *T) int {
			u := testUintGen(10, 60).draw(at)
			_ = testFloat32Gen(0, lo32, hi32, choicetree.DistBiased).draw(at)
			_ = testFloat64Gen(0, lo64, hi64, choicetree.DistBiased).draw(at)
			_ = testBytesGen(1, 4, &abB).draw(at)
			_ = testRunesGen(1, 4, &abR).draw(at)
			_ = testRuneGen(&abR).draw(at)
			_ = testBoolGen(0.5).draw(at)
			xs := Slice(testIntGen(0, 20, 0), 1, 4).draw(at)
			return int(u) + len(xs)
		})),
	)
	multiSpy := newSpyTB(t, "TestMultiPrimShrink")
	multiProp := func(at *T) {
		n := multiGen.Draw(at, "multi")
		if n >= 2 {
			at.Fatalf("multi triggered n=%d", n)
		}
	}
	Check(multiSpy, multiProp, WithChecks(40), WithSeed(13), WithShrinkTrials(60), WithEnv(nil))
	if !multiSpy.Failed() {
		t.Fatalf("expected multi-primitive failure")
	}
	multiTok, ok := extractReplayToken(multiSpy.joinedErrors())
	if !ok {
		t.Fatalf("missing multi-primitive replay token:\n%s", multiSpy.joinedErrors())
	}
	multiRepSpy := newSpyTB(t, "TestMultiPrimShrink")
	stMultiRep := Check(multiRepSpy, multiProp, mapEnv(map[string]string{"ASSAY_REPLAY": multiTok}))
	if !multiRepSpy.Failed() || stMultiRep.Checks != 1 {
		t.Fatalf("multi-primitive ASSAY_REPLAY failed to reproduce: stats=%+v err=%s",
			stMultiRep, multiRepSpy.joinedErrors())
	}
}

func TestTrialOutcomeLatticeAndLifecycleLaws(t *testing.T) {
	// 1. Exhaustive Cartesian product over body exit x cleanup exit verifying:
	//    Fail/Panic > UnexpectedGoexit > Discard > Pass, LIFO recursive-defer
	//    cleanups (including cleanups registered from inside another cleanup),
	//    and Context() cancellation strictly before cleanups run.
	type exitAction uint8
	const (
		actPass exitAction = iota
		actDiscard
		actError
		actFatal
		actPanic
		actPanicNil
		actUnexpectedGoexit
	)
	actions := []exitAction{actPass, actDiscard, actError, actFatal, actPanic, actPanicNil, actUnexpectedGoexit}
	rankOf := func(a exitAction) trialOutcome {
		switch a {
		case actPass:
			return outcomePass
		case actDiscard:
			return outcomeDiscard
		case actUnexpectedGoexit:
			return outcomeUnexpectedGoexit
		default:
			return outcomeFail
		}
	}

	env := newRunnerEnv(newSpyTB(t, "Lattice"), resolvedConfig{})
	runAct := func(at *T, a exitAction) {
		switch a {
		case actPass:
		case actDiscard:
			at.Discard("skip")
		case actError:
			at.Error("non-fatal err")
		case actFatal:
			at.Fatal("fatal err")
		case actPanic:
			panic("boom")
		case actPanicNil:
			panic(nil)
		case actUnexpectedGoexit:
			runtime.Goexit()
		}
	}

	for _, bodyAct := range actions {
		for _, cleanAct := range actions {
			var order []int
			var ctxErrInCleanup error
			var lateCtxErr error
			var tempDir1, tempDir2 string

			tr := env.runOneTrial(trialSpec{mode: modeAuto, walk: choicetree.NewTree().StartTrial(nil, 0, 0, false)}, func(at *T) {
				ctx := at.Context()
				if ctx.Err() != nil {
					t.Fatalf("trial Context() cancelled before trial ended")
				}
				tempDir1 = at.TempDir()
				tempDir2 = at.TempDir()
				if tempDir1 == tempDir2 {
					t.Fatalf("two TempDir() calls returned identical directory %q", tempDir1)
				}
				at.Cleanup(func() {
					order = append(order, 1)
				})
				at.Cleanup(func() {
					ctxErrInCleanup = ctx.Err()
					order = append(order, 2)
					// Register nested cleanup + late TempDir before cleanup aborts!
					at.Cleanup(func() {
						order = append(order, 25)
					})
					runAct(at, cleanAct)
				})
				at.Cleanup(func() {
					order = append(order, 3)
				})
				runAct(at, bodyAct)
			})

			wantOutcome := max(rankOf(bodyAct), rankOf(cleanAct))
			if tr.outcome != wantOutcome {
				t.Fatalf("body=%d clean=%d: got outcome %d, want %d", bodyAct, cleanAct, tr.outcome, wantOutcome)
			}
			bodyNormal := bodyAct == actPass || bodyAct == actError
			cleanNormal := cleanAct == actPass || cleanAct == actError
			wantPrefix := !(bodyNormal && cleanNormal)
			if tr.isPrefix != wantPrefix {
				t.Fatalf("body=%d clean=%d: isPrefix=%v, want %v", bodyAct, cleanAct, tr.isPrefix, wantPrefix)
			}
			if !slices.Equal(order, []int{3, 2, 25, 1}) {
				t.Fatalf("body=%d clean=%d: LIFO cleanup order = %v, want [3 2 25 1]", bodyAct, cleanAct, order)
			}
			if ctxErrInCleanup == nil {
				t.Fatalf("body=%d clean=%d: Context() was not cancelled before Cleanup ran", bodyAct, cleanAct)
			}
			if _, err := os.Stat(tempDir1); !os.IsNotExist(err) {
				t.Fatalf("tempDir1 %q leaked after trial teardown", tempDir1)
			}
			if _, err := os.Stat(tempDir2); !os.IsNotExist(err) {
				t.Fatalf("tempDir2 %q leaked after trial teardown", tempDir2)
			}

			// Also verify Context() called for the VERY FIRST time inside Cleanup returns already-cancelled!
			_ = env.runOneTrial(trialSpec{mode: modeAuto, walk: choicetree.NewTree().StartTrial(nil, 0, 0, false)}, func(at *T) {
				at.Cleanup(func() {
					lateCtxErr = at.Context().Err()
				})
			})
			if lateCtxErr == nil {
				t.Fatalf("Context() first called inside Cleanup was not already cancelled")
			}
		}
	}

	// 2. When BOTH Error and Panic occur in one trial, trial fails, ALL diagnostics are preserved,
	//    and the chronologically first event latches automatic verdict identity.
	trErrThenPanic := env.runOneTrial(trialSpec{mode: modeAuto, walk: choicetree.NewTree().StartTrial(nil, 0, 0, false)}, func(at *T) {
		at.Errorf("first error")
		panic("second panic")
	})
	if trErrThenPanic.outcome != outcomeFail || len(trErrThenPanic.errors) != 2 || trErrThenPanic.verdict.kind != verdictReport {
		t.Fatalf("Error-then-Panic: outcome=%d errs=%+v verdict=%+v", trErrThenPanic.outcome, trErrThenPanic.errors, trErrThenPanic.verdict)
	}
	trPanicThenErrInCleanup := env.runOneTrial(trialSpec{mode: modeAuto, walk: choicetree.NewTree().StartTrial(nil, 0, 0, false)}, func(at *T) {
		at.Cleanup(func() {
			at.Error("cleanup second error")
		})
		panic("first panic")
	})
	if trPanicThenErrInCleanup.outcome != outcomeFail || len(trPanicThenErrInCleanup.errors) != 2 || trPanicThenErrInCleanup.verdict.kind != verdictPanic {
		t.Fatalf("Panic-then-Error: outcome=%d errs=%+v verdict=%+v",
			trPanicThenErrInCleanup.outcome, trPanicThenErrInCleanup.errors, trPanicThenErrInCleanup.verdict)
	}
	trGoexitThenErrInCleanup := env.runOneTrial(trialSpec{mode: modeAuto, walk: choicetree.NewTree().StartTrial(nil, 0, 0, false)}, func(at *T) {
		at.Cleanup(func() {
			at.Error("cleanup after raw goexit")
		})
		runtime.Goexit()
	})
	if trGoexitThenErrInCleanup.outcome != outcomeFail ||
		len(trGoexitThenErrInCleanup.errors) != 2 ||
		trGoexitThenErrInCleanup.verdict.kind != verdictUnexpectedGoexit ||
		trGoexitThenErrInCleanup.errors[0].msg != "unexpected runtime.Goexit() in trial or cleanup" {
		t.Fatalf("Goexit-then-Error: outcome=%d errs=%+v verdict=%+v",
			trGoexitThenErrInCleanup.outcome, trGoexitThenErrInCleanup.errors, trGoexitThenErrInCleanup.verdict)
	}

	// Cleanup Fatal after normal body return + older normal TempDir cleanup MUST emit a prefix token!
	cleanupFatalSpy := newSpyTB(t, "CleanupFatalPrefix")
	Check(cleanupFatalSpy, func(at *T) {
		_ = at.TempDir() // registers older normal-returning RemoveAll cleanup
		at.Cleanup(func() {
			at.Fatal("teardown fatal")
		})
		_ = testIntGen(0, 5, 0).Draw(at, "x")
	}, WithChecks(5), WithShrinkTrials(0), WithEnv(nil))
	cfErr := cleanupFatalSpy.requireFail(t, spyFailProperty, "teardown fatal")
	cfTokStr, ok := extractReplayToken(cfErr)
	if !ok {
		t.Fatalf("missing replay token on cleanup Fatal:\n%s", cfErr)
	}
	cfTok, err := ir.DecodeToken(cfTokStr)
	if err != nil || !cfTok.IsPrefix {
		t.Fatalf("cleanup Fatal followed by normal older cleanup must produce prefix token: isPrefix=%v err=%v", cfTok.IsPrefix, err)
	}

	// 3. Child goroutines concurrently calling mutex-synchronized TB methods (including FlushRepro) under -race.
	var raceEager bytes.Buffer
	raceSpy := newSpyTB(t, "TestChildGoroutinesRace")
	Check(raceSpy, func(at *T) {
		var wg sync.WaitGroup
		for g := range 6 {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				at.Helper()
				at.Log("child", id)
				at.Logf("childf %d", id)
				_, _ = at.Output().Write([]byte("out\n"))
				_ = at.Context()
				_ = at.TempDir()
				_ = at.Failed()
				at.Classify("worker", true)
				at.Target("worker_score", float64(id))
				at.OnFailure(func() string { return "worker-diag" })
				at.FlushRepro()
				at.Cleanup(func() {})
			}(g)
		}
		_ = testIntGen(0, 9, 0).Filter(func(v int64) bool { return v%2 == 0 }).Draw(at, "even")
		wg.Wait()
	}, WithChecks(5), WithEagerOutput(&raceEager), WithEnv(nil))
	raceSpy.requirePass(t)

	// 4. testing/synctest.Test bubble safety (zero fake-clock deadlock, zero leaked goroutines).
	synctest.Test(t, func(st *testing.T) {
		spy := newSpyTB(st, "TestSynctestBubble")
		stats := Check(spy, func(at *T) {
			x := testIntGen(0, 20, 0).Draw(at, "x")
			ch := make(chan int64, 1)
			go func() {
				ch <- x + 1
			}()
			if got := <-ch; got != x+1 {
				at.Fatalf("got %d, want %d", got, x+1)
			}
		}, WithChecks(10), WithEnv(nil))
		if spy.Failed() || stats.Checks != 10 {
			st.Fatalf("Check inside synctest.Test failed: stats=%+v err=%s", stats, spy.joinedErrors())
		}
	})

	// 5. Parent Context() inheritance: trial Context() inherits parent values and parent cancellation
	//    while per-trial Cleanup cancellation leaves outerTB.Context() uncancelled.
	type ctxProbeKey struct{}
	parentBase, cancelParent := context.WithCancel(context.WithValue(t.Context(), ctxProbeKey{}, "inherited-outer-value"))
	defer cancelParent()
	ctxSpy := newSpyTB(t, "ParentCtxInheritance")
	ctxSpy.ctx = parentBase
	trialIdx := 0
	Check(ctxSpy, func(at *T) {
		trialIdx++
		_ = testBoolGen(0.5).Draw(at, "b")
		if got := at.Context().Value(ctxProbeKey{}); got != "inherited-outer-value" {
			at.Fatalf("trial Context() lost parent value: got %v", got)
		}
		if trialIdx == 2 {
			cancelParent()
			if at.Context().Err() == nil {
				at.Fatalf("cancelling outerTB.Context() did not propagate to trial Context()")
			}
		}
	}, WithChecks(2), WithEnv(nil))
	ctxSpy.requirePass(t)
}

func TestMakeFuzzSplitEndsLaws(t *testing.T) {
	asciiB := ir.ByteRangeAlphabet('a', 'z')
	oneB := ir.CustomByteAlphabet([]byte{'z'})
	customR := ir.CustomRuneAlphabet("αβγ!")
	oneR := ir.CustomRuneAlphabet("ω")
	lo32, hi32, _ := ir.Float32RangeBounds(-100, 100, 0)
	lo64, hi64, _ := ir.Float64RangeBounds(-100, 100, ir.FloatSubnormal)

	// Verify split-from-both-ends domain invariants across empty, tiny, ASCII, UTF-8, invalid UTF-8, and large seeds.
	seeds := [][]byte{
		nil,
		{},
		{0x00},
		{0xff, 0xfe, 0xfd},
		[]byte("hello world αβγ! \xff\x80\xed\xa0\x80"),
		bytes.Repeat([]byte{0x01}, 64),
		bytes.Repeat([]byte{0xab, 0xcd, 0x12, 0x34}, 64),
	}

	for _, seed := range seeds {
		fd := newFuzzDecoder(seed)
		if len(fd.chooseBytes(0, 0, asciiB)) != 0 || string(fd.chooseBytes(3, 3, oneB)) != "zzz" {
			t.Fatalf("MakeFuzz singleton chooseBytes failed")
		}
		if fd.chooseRunes(0, 0, customR) != "" || fd.chooseRunes(3, 3, oneR) != "ωωω" {
			t.Fatalf("MakeFuzz singleton chooseRunes failed")
		}
		b := fd.chooseBool(0.5)
		_ = b
		if fd.chooseBool(0) || !fd.chooseBool(1) {
			t.Fatalf("endpoint chooseBool violated")
		}
		arm := fd.chooseChoice([]uint32{0, 2, 0, 5}, 0, 16)
		if arm != 1 && arm != 3 {
			t.Fatalf("MakeFuzz chooseChoice picked illegal arm %d", arm)
		}
		iv := fd.chooseInt(-50, 50, 0)
		if iv < -50 || iv > 50 {
			t.Fatalf("MakeFuzz chooseInt out of range: %d", iv)
		}
		// Full 2^64 [0, MaxUint64] span == MaxUint64 check!
		_ = fd.chooseU64Payload(0, math.MaxUint64, 0)
		bs := fd.chooseBytes(2, 10, asciiB)
		if len(bs) < 2 || len(bs) > 10 {
			t.Fatalf("MakeFuzz chooseBytes len=%d outside [2, 10]", len(bs))
		}
		for _, c := range bs {
			if !asciiB.Contains(c) {
				t.Fatalf("MakeFuzz chooseBytes emitted out-of-alphabet %q", c)
			}
		}
		rs := fd.chooseRunes(2, 8, customR)
		if !utf8.ValidString(rs) || utf8.RuneCountInString(rs) < 2 || utf8.RuneCountInString(rs) > 8 {
			t.Fatalf("MakeFuzz chooseRunes invalid: %q", rs)
		}
		for _, r := range rs {
			if !customR.Contains(r) {
				t.Fatalf("MakeFuzz chooseRunes emitted out-of-alphabet %U", r)
			}
		}
		rn := fd.chooseRune(customR)
		if !customR.Contains(rn) {
			t.Fatalf("MakeFuzz chooseRune emitted out-of-alphabet %U", rn)
		}
		if fd.head > fd.tail {
			t.Fatalf("MakeFuzz violated head <= tail invariant: head=%d tail=%d", fd.head, fd.tail)
		}
	}

	// Exact decoupled-length tail-skip boundary and OOM-preventing clamp:
	// For [minLen=2, maxLen=10], span=8 -> lenWidth=1 -> minLen+lenWidth = 3.
	// At tail-head == 3, chooseLen MUST skip the tail draw (preserving tail == 3) and yield 2,
	// whereas at tail-head == 4 with tail byte 1, chooseLen consumes 1 tail byte (tail == 3) and yields min(2+1, 3) == 3.
	fd3 := newFuzzDecoder([]byte{'a', 'b', 1})
	if got := fd3.chooseLen(2, 10); got != 2 || fd3.tail != 3 {
		t.Fatalf("chooseLen at tail-head==minLen+lenWidth: got=%d tail=%d, want got=2 tail=3", got, fd3.tail)
	}
	fd4 := newFuzzDecoder([]byte{'a', 'b', 'c', 1})
	if got := fd4.chooseLen(2, 10); got != 3 || fd4.tail != 3 {
		t.Fatalf("chooseLen at tail-head==minLen+lenWidth+1: got=%d tail=%d, want got=3 tail=3", got, fd4.tail)
	}
	// When decoded L exceeds remaining tail-head (L = 1 + 50 = 51 > 3), chooseLen MUST clamp to tail-head == 3.
	fdClamp := newFuzzDecoder([]byte{'a', 'b', 'c', 50})
	if got := fdClamp.chooseLen(1, 100); got != 3 || fdClamp.tail != 3 {
		t.Fatalf("chooseLen OOM clamp failed: got=%d tail=%d, want got=3 tail=3", got, fdClamp.tail)
	}
	// Exact multi-byte little-endian head & tail decoding, chooseBool parity, chooseChoice arm indexing,
	// and chooseBytes verbatim preservation of in-alphabet head bytes.
	fdLE := newFuzzDecoder([]byte{0x34, 0x12, 0x02, 0x01})
	if gotHead := fdLE.chooseU64Payload(0, 0xFFFF, 0); gotHead != 0x1234 || fdLE.head != 2 {
		t.Fatalf("2B LE head decode: got=0x%x head=%d, want 0x1234 head=2", gotHead, fdLE.head)
	}
	if gotTail := fdLE.choosePermDigit(0x1FF); gotTail != 0x0102 || fdLE.tail != 2 {
		t.Fatalf("2B LE tail decode: got=0x%x tail=%d, want 0x0102 tail=2", gotTail, fdLE.tail)
	}
	fdBool0 := newFuzzDecoder([]byte{0})
	fdBool1 := newFuzzDecoder([]byte{1})
	if fdBool0.chooseBool(0.5) || !fdBool1.chooseBool(0.5) {
		t.Fatalf("chooseBool tail LSB parity failed")
	}
	sparseW := []uint32{0, 2, 0, 5}
	for raw := byte(0); raw < 7; raw++ {
		wantArm := uint64(1)
		if raw >= 2 {
			wantArm = 3
		}
		fdChoice := newFuzzDecoder([]byte{raw})
		if got := fdChoice.chooseChoice(sparseW, 0, 16); got != wantArm {
			t.Fatalf("weighted chooseChoice(raw=%d) = %d, want %d", raw, got, wantArm)
		}
	}
	fdChoiceWrap := newFuzzDecoder([]byte{7})
	if fdChoiceWrap.chooseChoice(sparseW, 0, 16) != 1 {
		t.Fatalf("weighted chooseChoice wraparound raw=7 != arm 1")
	}
	fdW256 := newFuzzDecoder([]byte{9, 8, 200})
	if got256 := fdW256.chooseChoice([]uint32{128, 128}, 0, 16); got256 != 1 || fdW256.tail != 2 {
		t.Fatalf("total=256 chooseChoice consumed %d tail bytes (got=%d), want 1 tail byte (got=1)", 3-fdW256.tail, got256)
	}
	fdW257 := newFuzzDecoder([]byte{9, 1, 0})
	if got257 := fdW257.chooseChoice([]uint32{128, 129}, 0, 16); got257 != 0 || fdW257.tail != 1 {
		t.Fatalf("total=257 chooseChoice consumed %d tail bytes (got=%d), want 2 tail bytes (got=0)", 3-fdW257.tail, got257)
	}

	// Recursive Weighted tree under MakeFuzz with 4096-byte 0xff seed and mixed byte patterns
	// remains strictly bounded via weight-proportional recursion-biased chooseChoice.
	sumInts := func(xs []int) int {
		s := 0
		for _, x := range xs {
			s += x
		}
		return s
	}
	var recWeightedFuzz *Gen[int]
	{
		var self *Gen[int]
		self = Deferred(func() *Gen[int] {
			return Weighted(
				Alt(4, Just(1)),
				Alt(1, Map(Slice(self, 1, 4), sumInts)),
			)
		})
		recWeightedFuzz = self
	}
	for _, fuzzBuf := range [][]byte{
		bytes.Repeat([]byte{0xff}, 4096),
		bytes.Repeat([]byte{0x04, 0x03, 0x02, 0x01}, 1024),
	} {
		var leafCount int
		spyRecFuzz := newSpyTB(t, "FuzzWeightedRecursiveBounded")
		runMakeFuzzTarget(spyRecFuzz, func(at *T) {
			leafCount = recWeightedFuzz.Draw(at, "rw_tree")
		}, fuzzBuf)
		spyRecFuzz.requirePass(t)
		if leafCount < 1 || leafCount > 4096 {
			t.Fatalf("MakeFuzz recursive Weighted leafCount = %d outside [1, 4096]", leafCount)
		}
	}
	fdVerbatim := newFuzzDecoder([]byte{'a', 'f'})
	if gotVerbatim := fdVerbatim.chooseBytes(2, 2, asciiB); string(gotVerbatim) != "af" {
		t.Fatalf("chooseBytes did not preserve in-alphabet head bytes verbatim: got %q, want \"af\"", gotVerbatim)
	}
	// Singleton draws on a non-empty fuzzDecoder MUST consume ZERO bytes (preserving head == 0 && tail == 4).
	fdSing := newFuzzDecoder([]byte{9, 8, 7, 6})
	if fdSing.chooseBool(0) || fdSing.chooseBool(-0.5) || !fdSing.chooseBool(1) || !fdSing.chooseBool(1.5) ||
		fdSing.chooseInt(4, 4, 4) != 4 || fdSing.chooseU64Payload(9, 9, 9) != 9 ||
		fdSing.chooseLen(3, 3) != 3 || fdSing.choosePermDigit(0) != 0 || fdSing.choosePermDigit(-1) != 0 ||
		len(fdSing.chooseBytes(0, 0, asciiB)) != 0 || string(fdSing.chooseBytes(3, 3, oneB)) != "zzz" ||
		fdSing.chooseRunes(0, 0, customR) != "" || fdSing.chooseRunes(3, 3, oneR) != "ωωω" ||
		fdSing.chooseRune(oneR) != 'ω' {
		t.Fatalf("non-empty fuzzDecoder singleton value mismatch")
	}
	if fdSing.head != 0 || fdSing.tail != 4 {
		t.Fatalf("fuzzDecoder singleton draws consumed bytes: head=%d tail=%d, want 0,4", fdSing.head, fdSing.tail)
	}
	// choosePermDigit via *T in modeMakeFuzz consumes from tail (not head):
	var permTailVal int64
	runMakeFuzzTarget(newSpyTB(t, "FuzzPermTail"), func(at *T) {
		_ = testIntGen(0, 10, 0).Draw(at, "head_payload") // consumes byte 0 (0) from head
		ds := testPermDigitsGen(4).Draw(at, "perm")       // consumes byte 1 (2) from tail -> 2 % 4 == 2
		permTailVal = ds[0]
	}, []byte{0, 2})
	if permTailVal != 2 {
		t.Fatalf("modeMakeFuzz choosePermDigit did not consume from tail: got %d, want 2", permTailVal)
	}
	// PermSlice inside MakeFuzz consumes both variable length k and partial Lehmer digits right-to-left
	// from tail without consuming head payload bytes:
	var psHead0, psHead1 int
	var psTailOut []int
	runMakeFuzzTarget(newSpyTB(t, "FuzzPermSliceTail"), func(at *T) {
		psHead0 = Range(0, 100).Draw(at, "hp0")                  // consumes byte 0 (42) from head
		psTailOut = PermSlice([]int{10, 20, 30, 40}, 1, 3).Draw( // consumes length byte 4 (1 -> k=2), d0 byte 3 (2 -> 30), d1 byte 2 (1 -> 20) from tail
			at, "ps",
		)
		psHead1 = Range(0, 100).Draw(at, "hp1") // consumes byte 1 (99) from head
	}, []byte{42, 99, 1, 2, 1})
	if psHead0 != 42 || psHead1 != 99 || !slices.Equal(psTailOut, []int{30, 20}) {
		t.Fatalf("modeMakeFuzz PermSlice split-ends mismatch: hp0=%d hp1=%d ps=%v, want (42, 99, [30 20])",
			psHead0, psHead1, psTailOut)
	}
	// Recursive SpanRecursive grammar in modeMakeFuzz applies proportional termination bias
	// starting at biasStart = 4 (so all-0x01 tail bytes terminate at depth 4 once effFirst > 1)
	// and forces hard termination at exact frame depth 17 (16 recursive expansions) when tail
	// bytes (27) select the recursive arm across frame depths 1..16!
	runRecFuzz := func(name string, seed []byte) int {
		var depth int
		runMakeFuzzTarget(newSpyTB(t, name), func(at *T) {
			var recF *Gen[int]
			recF = Custom(func(inner *T) int {
				inner.pushSpan(ir.SpanRecursive, "RF", shrink.RecursiveMeta(1))
				arm := inner.chooseChoice([]uint32{1, 1}, nil, nil, true)
				inner.pushSpan(ir.SpanBranch, itoaArm(arm), shrink.EventMeta{})
				d := 1
				if arm == 1 {
					d = 1 + recF.draw(inner)
				}
				inner.popSpan()
				inner.popSpan()
				return d
			})
			depth = recF.Draw(at, "rf")
		}, seed)
		return depth
	}
	if dBias := runRecFuzz("FuzzRecBiasStart4", bytes.Repeat([]byte{0x01}, 32)); dBias != 4 {
		t.Fatalf("modeMakeFuzz 0x01 recursion bias termination depth = %d, want exact 4", dBias)
	}
	if fuzzRecDepth := runRecFuzz("FuzzRecForce17", bytes.Repeat([]byte{27}, 32)); fuzzRecDepth != 17 {
		t.Fatalf("modeMakeFuzz recursion forcing depth = %d, want exact 17", fuzzRecDepth)
	}

	// Partial-width (< width) remaining bytes MUST still be consumed from head/tail up to head == tail,
	// defaulting to shrink targets strictly once head == tail!
	fdPartialHead := newFuzzDecoder([]byte{7})
	if got1 := fdPartialHead.chooseInt(0, 1000, 0); got1 != 7 || fdPartialHead.head != 1 || fdPartialHead.tail != 1 {
		t.Fatalf("partial 1B draw on 2B Int[0,1000]: got=%d head=%d tail=%d, want 7,1,1",
			got1, fdPartialHead.head, fdPartialHead.tail)
	}
	if got2 := fdPartialHead.chooseInt(0, 10, 3); got2 != 3 {
		t.Fatalf("draw at head==tail defaulted to %d, want shrink target 3", got2)
	}
	fdShort64a := newFuzzDecoder([]byte{1})
	fdShort64b := newFuzzDecoder([]byte{2})
	v64a := fdShort64a.chooseInt(math.MinInt64, math.MaxInt64, 0)
	v64b := fdShort64b.chooseInt(math.MinInt64, math.MaxInt64, 0)
	if v64a == 0 || v64b == 0 || v64a == v64b || fdShort64a.head != 1 {
		t.Fatalf("1B seeds on 8B Int64 collapsed: a=%d b=%d head=%d", v64a, v64b, fdShort64a.head)
	}
	fdPartialTail := newFuzzDecoder([]byte{5})
	if d := fdPartialTail.choosePermDigit(1000); d != 5 || fdPartialTail.tail != 0 {
		t.Fatalf("partial 1B tail draw on 2B PermDigit(1000): got=%d tail=%d, want 5,0", d, fdPartialTail.tail)
	}
	if dEmpty := fdPartialTail.choosePermDigit(1000); dEmpty != 0 {
		t.Fatalf("empty tail PermDigit defaulted to %d, want 0", dEmpty)
	}
	if fdPartialTail.chooseBool(0.5) {
		t.Fatalf("exhausted fuzzDecoder chooseBool(0.5) = true, want false")
	}
	if got := fdPartialTail.chooseChoice([]uint32{0, 1, 5}, 0, 16); got != 1 {
		t.Fatalf("exhausted fuzzDecoder chooseChoice([0,1,5]) = %d, want 1", got)
	}
	if got := fdPartialTail.chooseChoice([]uint32{1, 1}, 0, 16); got != 0 {
		t.Fatalf("exhausted fuzzDecoder chooseChoice([1,1]) = %d, want 0", got)
	}
	tgtB := asciiB.Target()
	tgtR := customR.Target()
	fdEmptyLaw := newFuzzDecoder([]byte{})
	if fdEmptyLaw.chooseBool(0.5) {
		t.Fatalf("empty seed chooseBool(0.5) = true, want false")
	}
	if got := fdEmptyLaw.chooseChoice([]uint32{0, 1, 5}, 0, 16); got != 1 {
		t.Fatalf("empty seed chooseChoice([0,1,5]) = %d, want 1", got)
	}
	if got := fdEmptyLaw.chooseChoice([]uint32{1, 1}, 0, 16); got != 0 {
		t.Fatalf("empty seed chooseChoice([1,1]) = %d, want 0", got)
	}
	if got := fdEmptyLaw.chooseBytes(3, 5, asciiB); !bytes.Equal(got, []byte{tgtB, tgtB, tgtB}) {
		t.Fatalf("empty seed chooseBytes(3,5) = %q, want %q", got, []byte{tgtB, tgtB, tgtB})
	}
	if got, want := fdEmptyLaw.chooseRunes(3, 5, customR), strings.Repeat(string(tgtR), 3); got != want {
		t.Fatalf("empty seed chooseRunes(3,5) = %q, want %q", got, want)
	}
	if got := fdEmptyLaw.chooseRune(customR); got != tgtR {
		t.Fatalf("empty seed chooseRune(customR) = %U, want %U", got, tgtR)
	}
	fdPadBytesIn := newFuzzDecoder([]byte{'x'})
	if got := fdPadBytesIn.chooseBytes(3, 5, asciiB); !bytes.Equal(got, []byte{'x', tgtB, tgtB}) || fdPadBytesIn.head != 1 || fdPadBytesIn.tail != 1 {
		t.Fatalf("1B in-alphabet chooseBytes(3,5) = %q (head=%d tail=%d), want %q (1,1)",
			got, fdPadBytesIn.head, fdPadBytesIn.tail, []byte{'x', tgtB, tgtB})
	}
	fdPadBytesMap := newFuzzDecoder([]byte{1})
	wantPadBytesMap := []byte{asciiB.At(1), tgtB, tgtB}
	if got := fdPadBytesMap.chooseBytes(3, 5, asciiB); !bytes.Equal(got, wantPadBytesMap) || fdPadBytesMap.head != 1 || fdPadBytesMap.tail != 1 {
		t.Fatalf("1B mapped chooseBytes(3,5) = %q (head=%d tail=%d), want %q (1,1)",
			got, fdPadBytesMap.head, fdPadBytesMap.tail, wantPadBytesMap)
	}
	fdPadRunesIn := newFuzzDecoder([]byte{'!'})
	wantPadRunesIn := string([]rune{'!', tgtR, tgtR})
	if got := fdPadRunesIn.chooseRunes(3, 5, customR); got != wantPadRunesIn || fdPadRunesIn.head != 1 || fdPadRunesIn.tail != 1 {
		t.Fatalf("1B in-alphabet chooseRunes(3,5) = %q (head=%d tail=%d), want %q (1,1)",
			got, fdPadRunesIn.head, fdPadRunesIn.tail, wantPadRunesIn)
	}
	fdPadRunesMap := newFuzzDecoder([]byte{2})
	wantPadRunesMap := string([]rune{customR.At(2), tgtR, tgtR})
	if got := fdPadRunesMap.chooseRunes(3, 5, customR); got != wantPadRunesMap || fdPadRunesMap.head != 1 || fdPadRunesMap.tail != 1 {
		t.Fatalf("1B mapped chooseRunes(3,5) = %q (head=%d tail=%d), want %q (1,1)",
			got, fdPadRunesMap.head, fdPadRunesMap.tail, wantPadRunesMap)
	}
	fdRecForce := newFuzzDecoder([]byte{0xff})
	if arm1 := fdRecForce.chooseChoice([]uint32{0, 5, 0}, 0, 0); arm1 != 1 || fdRecForce.tail != 1 {
		t.Fatalf("1-positive-arm chooseChoice consumed tail or returned wrong arm: arm=%d tail=%d", arm1, fdRecForce.tail)
	}
	if armMax := fdRecForce.chooseChoice([]uint32{1, 1}, 16, 16); armMax != 0 || fdRecForce.tail != 1 {
		t.Fatalf("recDepth==maxRecDepth chooseChoice consumed tail or returned wrong arm: arm=%d tail=%d", armMax, fdRecForce.tail)
	}
	// Literal 3-byte UTF-8 U+FFFD ("\uFFFD" = 0xef 0xbf 0xbd, width == 3 != 1) MUST be consumed directly
	// as '\uFFFD' rather than treated as a 1-byte invalid UTF-8 error!
	fdReplacement := newFuzzDecoder([]byte("\uFFFDz"))
	if r1 := fdReplacement.chooseRune(ir.UTF8Alphabet()); r1 != '\uFFFD' || fdReplacement.head != 3 {
		t.Fatalf("chooseRune on valid 3-byte U+FFFD: got (%U, head=%d), want (U+FFFD, head=3)", r1, fdReplacement.head)
	}
	if r2 := fdReplacement.chooseRune(ir.UTF8Alphabet()); r2 != 'z' || fdReplacement.head != 4 {
		t.Fatalf("chooseRune trailing byte after U+FFFD: got (%U, head=%d), want ('z', head=4)", r2, fdReplacement.head)
	}

	// Verify MakeFuzz entrypoint behavior on Pass and unshadowed Discard via real *testing.T subtest,
	// asserting exact outer execution count and byte-for-byte decoded draw parity against runMakeFuzzTarget.
	var makeFuzzExecCount int
	var lastPublicDraw string
	evalFuzzBody := func(at *T) string {
		b0 := testBoolGen(0.5).Draw(at, "b")
		x := testIntGen(-100, 100, 0).Draw(at, "x")
		u := testUintGen(0, math.MaxUint64).Draw(at, "u")
		_ = testFloat32Gen(0, lo32, hi32, choicetree.DistBiased).Draw(at, "f32")
		_ = testFloat64Gen(ir.FloatSubnormal, lo64, hi64, choicetree.DistBiased).Draw(at, "f64")
		c := Sample[uint64](0, 1, 2).Draw(at, "c")
		bs := testBytesGen(1, 6, &asciiB).Draw(at, "bs")
		rs := testRunesGen(1, 6, &customR).Draw(at, "rs")
		rn := testRuneGen(&customR).Draw(at, "rn")
		_ = testPermDigitsGen(4).Draw(at, "perm")
		ps := PermSlice([]int{10, 20, 30, 40}, 0, 3).Draw(at, "ps")
		_ = Slice(testIntGen(0, 10, 0), 0, 5).Draw(at, "sl")
		// Recursive SpanRecursive grammar inside MakeFuzz MUST also force frame depth 17 termination!
		var recFuzz *Gen[int]
		recFuzz = Custom(func(inner *T) int {
			inner.pushSpan(ir.SpanRecursive, "RecFuzz", shrink.RecursiveMeta(1))
			arm := inner.chooseChoice([]uint32{1, 1}, nil, nil, true)
			inner.pushSpan(ir.SpanBranch, itoaArm(arm), shrink.EventMeta{})
			d := 1
			if arm == 1 {
				d = 1 + recFuzz.draw(inner)
			}
			inner.popSpan()
			inner.popSpan()
			return d
		})
		d := recFuzz.Draw(at, "rec")
		if d > 17 {
			at.Fatalf("MakeFuzz recursion exceeded 17: %d", d)
		}
		// No-ops after validating non-empty label/class:
		at.Classify("lbl", true)
		at.Event("ev")
		at.Target("obj", 1.5)
		at.Verdict("v")
		at.FlushRepro()
		return fmt.Sprintf("%v|%d|%d|%d|%s|%s|%U|%d|%v", b0, x, u, c, bs, rs, rn, d, ps)
	}
	fuzzTarget := MakeFuzz(func(at *T) {
		makeFuzzExecCount++
		lastPublicDraw = evalFuzzBody(at)
		if strings.Contains(lastPublicDraw, "|-") {
			at.Discard("negative")
		}
	})
	distinctPublicDraws := make(map[string]struct{}, len(seeds))
	for i, s := range seeds {
		lastPublicDraw = ""
		t.Run("seed", func(st *testing.T) {
			fuzzTarget(st, s)
		})
		var wantDraw string
		refSpy := newSpyTB(t, fmt.Sprintf("MakeFuzzParity_%d", i))
		runMakeFuzzTarget(refSpy, func(at *T) {
			wantDraw = evalFuzzBody(at)
		}, s)
		refSpy.requirePass(t)
		if lastPublicDraw != wantDraw {
			t.Fatalf("MakeFuzz seed #%d (%x) decoded %q, want exact %q", i, s, lastPublicDraw, wantDraw)
		}
		distinctPublicDraws[lastPublicDraw] = struct{}{}
	}
	if makeFuzzExecCount != len(seeds) || len(distinctPublicDraws) < 4 {
		t.Fatalf("MakeFuzz executed %d/%d seeds with %d distinct decoded payloads",
			makeFuzzExecCount, len(seeds), len(distinctPublicDraws))
	}
}

func FuzzMakeFuzzSplitEndsTotality(f *testing.F) {
	f.Add([]byte{})
	f.Add([]byte{0})
	f.Add([]byte("assay fuzz seed αβγ \xff\x00\x7f"))
	var invoked atomic.Int64
	f.Cleanup(func() {
		if invoked.Load() == 0 {
			f.Fatalf("MakeFuzz fuzz target callback never executed property body")
		}
	})
	bGen := Bytes(2, 12, ByteRange('a', 'f'))
	sGen := String(1, 10, Alphabet("abcd1234"))
	fn := MakeFuzz(func(at *T) {
		invoked.Add(1)
		bs := bGen.Draw(at, "bs")
		rs := sGen.Draw(at, "rs")
		for _, b := range bs {
			if b < 'a' || b > 'f' {
				at.Fatalf("illegal byte %q", b)
			}
		}
		if !utf8.ValidString(rs) {
			at.Fatalf("invalid UTF-8 %q", rs)
		}
		for _, r := range rs {
			if !strings.ContainsRune("abcd1234", r) {
				at.Fatalf("illegal rune %U", r)
			}
		}
	})
	f.Fuzz(fn)
}

type recContractTree struct {
	Leaf int
	Next *recContractTree
}

func TestGeneratorSixModeUniversalContractLaws(t *testing.T) {
	// 1. Booleans (Bool, Chance interior & Chance(0)/Chance(1) singletons).
	verifyGenContract(t, genContractSpec[bool]{
		name:            "Bool",
		gen:             Bool(),
		inDomain:        func(bool) bool { return true },
		forbidInnerDraw: true,
		exactCard:       2,
		fault:           func(bool) bool { return true },
		minimal:         func(b bool) bool { return !b },
	})
	verifyGenContract(t, genContractSpec[bool]{
		name:            "Chance_0.8_shrink_to_false",
		gen:             Chance(0.8),
		inDomain:        func(bool) bool { return true },
		forbidInnerDraw: true,
		exactCard:       2,
		fault:           func(bool) bool { return true },
		minimal:         func(b bool) bool { return !b },
	})
	verifyGenContract(t, genContractSpec[bool]{
		name:            "Chance_0_singleton",
		gen:             Chance(0),
		inDomain:        func(b bool) bool { return !b },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})
	verifyGenContract(t, genContractSpec[bool]{
		name:            "Chance_1_singleton",
		gen:             Chance(1),
		inDomain:        func(b bool) bool { return b },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})

	// 2. Integers & Fractions (Int, Range signed/unsigned/ShrinkTo/Uniform/singleton, Frac).
	verifyGenContract(t, genContractSpec[int8]{
		name:            "Int_int8",
		gen:             Int[int8](),
		inDomain:        func(int8) bool { return true },
		forbidInnerDraw: true,
		exactCard:       256,
		mustExhaustMax:  260,
		fault:           func(v int8) bool { return v <= -15 || v >= 15 },
		minimal:         func(v int8) bool { return v == 15 || v == -15 },
	})
	verifyGenContract(t, genContractSpec[uint8]{
		name:            "Int_uint8_ShrinkTo_100",
		gen:             Int[uint8](ShrinkTo(50), ShrinkTo(100), Uniform()),
		inDomain:        func(uint8) bool { return true },
		forbidInnerDraw: true,
		exactCard:       256,
		mustExhaustMax:  260,
		fault:           func(v uint8) bool { return v >= 140 },
		minimal:         func(v uint8) bool { return v == 140 },
	})
	verifyGenContract(t, genContractSpec[uint8]{
		name:            "Int_uint8_ShrinkTo_100_upward",
		gen:             Int[uint8](ShrinkTo(50), ShrinkTo(100), Uniform()),
		inDomain:        func(uint8) bool { return true },
		forbidInnerDraw: true,
		exactCard:       256,
		mustExhaustMax:  260,
		fault:           func(v uint8) bool { return v <= 80 },
		minimal:         func(v uint8) bool { return v == 80 },
	})
	verifyGenContract(t, genContractSpec[uint8]{
		name:            "Int_uint8_ShrinkTo_decreasing_override",
		gen:             Int[uint8](ShrinkTo(200), ShrinkTo(100), Uniform()),
		inDomain:        func(uint8) bool { return true },
		forbidInnerDraw: true,
		exactCard:       256,
		mustExhaustMax:  260,
		fault:           func(v uint8) bool { return v >= 140 },
		minimal:         func(v uint8) bool { return v == 140 },
	})
	verifyGenContract(t, genContractSpec[int]{
		name:            "Range_int_ShrinkTo_decreasing_override",
		gen:             Range(-30, 30, ShrinkTo(15), ShrinkTo(-10)),
		inDomain:        func(v int) bool { return v >= -30 && v <= 30 },
		forbidInnerDraw: true,
		exactCard:       61,
		mustExhaustMax:  65,
		fault:           func(v int) bool { return v >= -3 },
		minimal:         func(v int) bool { return v == -3 },
	})
	verifyGenContract(t, genContractSpec[uint16]{
		name:            "Range_uint16_default_min_target",
		gen:             Range[uint16](15, 45),
		inDomain:        func(v uint16) bool { return v >= 15 && v <= 45 },
		forbidInnerDraw: true,
		exactCard:       31,
		mustExhaustMax:  35,
		fault:           func(v uint16) bool { return v >= 28 },
		minimal:         func(v uint16) bool { return v == 28 },
	})
	verifyGenContract(t, genContractSpec[int]{
		name:            "Range_int_negative_ShrinkTo_downward",
		gen:             Range(-40, 40, ShrinkTo(-10)),
		inDomain:        func(v int) bool { return v >= -40 && v <= 40 },
		forbidInnerDraw: true,
		exactCard:       81,
		mustExhaustMax:  85,
		fault:           func(v int) bool { return v >= -3 },
		minimal:         func(v int) bool { return v == -3 },
	})
	verifyGenContract(t, genContractSpec[int]{
		name:            "Range_int_negative_ShrinkTo_upward",
		gen:             Range(-40, 40, ShrinkTo(-10)),
		inDomain:        func(v int) bool { return v >= -40 && v <= 40 },
		forbidInnerDraw: true,
		exactCard:       81,
		mustExhaustMax:  85,
		fault:           func(v int) bool { return v <= -25 },
		minimal:         func(v int) bool { return v == -25 },
	})
	verifyGenContract(t, genContractSpec[int]{
		name:            "Range_singleton",
		gen:             Range(42, 42),
		inDomain:        func(v int) bool { return v == 42 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})
	verifyGenContract(t, genContractSpec[Fraction]{
		name:               "Frac",
		gen:                Frac(),
		inDomain:           func(f Fraction) bool { idx := f.Index(10); return idx >= 0 && idx < 10 },
		forbidInnerDraw:    true,
		mustExhaustRefuses: true,
		fault:              func(f Fraction) bool { return f.Index(100) >= 25 },
		minimal:            func(f Fraction) bool { return f.Index(100) == 25 && (f == 0 || (f-1).Index(100) < 25) },
	})

	// 3. Floats (Float32, Float64 with special flags, FloatRange, singleton FloatRange(-0.0, -0.0)).
	verifyGenContract(t, genContractSpec[float32]{
		name:               "Float32_specials",
		gen:                Float[float32](WithSubnormal(), WithInf(), WithNaN()),
		inDomain:           func(float32) bool { return true },
		forbidInnerDraw:    true,
		mustExhaustRefuses: true,
		fault:              func(f float32) bool { return !math.IsNaN(float64(f)) && f >= 3.5 },
		minimal:            func(f float32) bool { return f == 3.5 },
	})
	verifyGenContract(t, genContractSpec[float32]{
		name: "FloatRange32_subnormal",
		gen:  FloatRange(float32(-25.0), float32(25.0), WithSubnormal()),
		inDomain: func(f float32) bool {
			return !math.IsNaN(float64(f)) && !math.IsInf(float64(f), 0) && f >= -25.0 && f <= 25.0
		},
		forbidInnerDraw:    true,
		mustExhaustRefuses: true,
		fault:              func(f float32) bool { return f <= -4.5 },
		minimal:            func(f float32) bool { return f == -4.5 },
	})
	verifyGenContract(t, genContractSpec[float64]{
		name:               "FloatRange64_uniform",
		gen:                FloatRange(-50.0, 50.0, Uniform()),
		inDomain:           func(f float64) bool { return !math.IsNaN(f) && !math.IsInf(f, 0) && f >= -50.0 && f <= 50.0 },
		forbidInnerDraw:    true,
		mustExhaustRefuses: true,
		fault:              func(f float64) bool { return f >= 7.25 },
		minimal:            func(f float64) bool { return f == 7.25 },
	})
	negZero := math.Copysign(0, -1)
	verifyGenContract(t, genContractSpec[float64]{
		name:            "FloatRange64_negZero_singleton",
		gen:             FloatRange(negZero, negZero),
		inDomain:        func(f float64) bool { return f == 0 && math.Signbit(f) },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})

	// 4. Bytes, String, Rune (including defaults, singletons, and caller/output mutation safety).
	verifyGenContract(t, genContractSpec[[]byte]{
		name:            "Bytes_default",
		gen:             Bytes(1, 3),
		inDomain:        func(b []byte) bool { return b != nil && len(b) >= 1 && len(b) <= 3 },
		mutateDrawn:     func(b []byte) { b[0] ^= 0xff },
		forbidInnerDraw: true,
		fault:           func(b []byte) bool { return len(b) >= 2 && (b[0] != 0 || b[1] != 0) },
		minimal:         func(b []byte) bool { return len(b) == 2 && b[0] == 0 && b[1] == 1 },
	})
	abSlice := []byte{'d', 'c', 'd'}
	bOpt := ByteAlphabet(abSlice)
	abSlice[0] = 'z' // Mutating caller slice after ByteAlphabet MUST NOT affect generator!
	verifyGenContract(t, genContractSpec[[]byte]{
		name:            "Bytes_ByteAlphabet",
		gen:             Bytes(1, 3, bOpt, SmallLen()),
		inDomain:        func(b []byte) bool { return b != nil && len(b) >= 1 && len(b) <= 3 && !bytes.ContainsAny(b, "abz") },
		mutateDrawn:     func(b []byte) { b[0] = 0xff },
		forbidInnerDraw: true,
		exactCard:       2 + 4 + 8,
		fault:           func(b []byte) bool { return len(b) >= 2 && bytes.Contains(b, []byte{'c'}) },
		minimal:         func(b []byte) bool { return string(b) == "dc" },
	})
	verifyGenContract(t, genContractSpec[[]byte]{
		name:            "Bytes_0_0_singleton",
		gen:             Bytes(0, 0),
		inDomain:        func(b []byte) bool { return b != nil && len(b) == 0 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})
	verifyGenContract(t, genContractSpec[[]byte]{
		name:            "Bytes_ByteRange",
		gen:             Bytes(1, 2, ByteRange('x', 'z')),
		inDomain:        func(b []byte) bool { return b != nil && len(b) >= 1 && len(b) <= 2 && b[0] >= 'x' && b[0] <= 'z' },
		mutateDrawn:     func(b []byte) { b[0] = '!' },
		forbidInnerDraw: true,
		exactCard:       3 + 9,
		mustExhaustMax:  12,
		fault:           func(b []byte) bool { return len(b) == 2 && bytes.Contains(b, []byte{'z'}) },
		minimal:         func(b []byte) bool { return string(b) == "xz" },
	})
	verifyGenContract(t, genContractSpec[[]byte]{
		name:            "Bytes_fixed_1char_singleton",
		gen:             Bytes(3, 3, ByteRange('q', 'q')),
		inDomain:        func(b []byte) bool { return string(b) == "qqq" },
		mutateDrawn:     func(b []byte) { b[0] = '!' },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})
	verifyGenContract(t, genContractSpec[string]{
		name:            "String_default",
		gen:             String(1, 3),
		inDomain:        func(s string) bool { rc := utf8.RuneCountInString(s); return utf8.ValidString(s) && rc >= 1 && rc <= 3 },
		forbidInnerDraw: true,
		fault:           func(s string) bool { return utf8.RuneCountInString(s) >= 2 && s != "aa" },
		minimal:         func(s string) bool { return utf8.RuneCountInString(s) == 2 && strings.HasPrefix(s, "a") && s != "aa" },
	})
	verifyGenContract(t, genContractSpec[string]{
		name:            "String_Alphabet",
		gen:             String(1, 3, Alphabet("βaβ"), BoundaryLen()),
		inDomain:        func(s string) bool { rc := utf8.RuneCountInString(s); return utf8.ValidString(s) && rc >= 1 && rc <= 3 },
		forbidInnerDraw: true,
		exactCard:       2 + 4 + 8,
		fault:           func(s string) bool { return utf8.RuneCountInString(s) >= 2 && strings.ContainsRune(s, 'a') },
		minimal:         func(s string) bool { return s == "βa" },
	})
	verifyGenContract(t, genContractSpec[string]{
		name:            "String_0_0_singleton",
		gen:             String(0, 0),
		inDomain:        func(s string) bool { return s == "" },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})
	verifyGenContract(t, genContractSpec[string]{
		name:            "String_fixed_1char_singleton",
		gen:             String(3, 3, Alphabet("λ")),
		inDomain:        func(s string) bool { return s == "λλλ" },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})
	verifyGenContract(t, genContractSpec[rune]{
		name:            "Rune_default",
		gen:             Rune(),
		inDomain:        func(r rune) bool { return utf8.ValidRune(r) },
		forbidInnerDraw: true,
		fault:           func(r rune) bool { return r != 'a' },
		minimal:         func(r rune) bool { return r == 'b' || r == '`' },
	})
	verifyGenContract(t, genContractSpec[rune]{
		name:            "Rune_ASCII",
		gen:             Rune(ASCII()),
		inDomain:        func(r rune) bool { return r >= 0 && r <= 0x7f },
		forbidInnerDraw: true,
		exactCard:       128,
		mustExhaustMax:  132,
		fault:           func(r rune) bool { return r >= 'f' },
		minimal:         func(r rune) bool { return r == 'f' },
	})
	verifyGenContract(t, genContractSpec[rune]{
		name:            "Rune_1char_singleton",
		gen:             Rune(Alphabet("λ")),
		inDomain:        func(r rune) bool { return r == 'λ' },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})

	// 5. Collections (Slice, DepSlice, UniqueSlice, UniqueSliceBy, MapOf, Perm, Subslice, PermSlice + singletons).
	verifyGenContract(t, genContractSpec[[]int]{
		name:     "Slice_varlen",
		gen:      Slice(Range(0, 20), 0, 5),
		inDomain: func(xs []int) bool { return xs != nil && len(xs) <= 5 },
		mutateDrawn: func(xs []int) {
			if len(xs) > 0 {
				xs[0] = -999
			}
		},
		forbidInnerDraw: true,
		checkTape: func(t *testing.T, evs []ir.Event, xs []int) {
			if countSpanKind(evs, ir.SpanCollection) != 1 || countSpanKind(evs, ir.SpanElement) != len(xs) {
				t.Fatalf("Slice span framing mismatch for len=%d: %+v", len(xs), evs)
			}
		},
		fault: func(xs []int) bool {
			s := 0
			for _, v := range xs {
				s += v
			}
			return len(xs) >= 2 && s >= 15
		},
		minimal: func(xs []int) bool {
			return len(xs) == 2 && xs[0]+xs[1] == 15 && xs[0] == 0
		},
	})
	verifyGenContract(t, genContractSpec[[]int]{
		name:            "Slice_0_0_singleton",
		gen:             Slice(Int[int](), 0, 0),
		inDomain:        func(xs []int) bool { return xs != nil && len(xs) == 0 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})

	verifyGenContract(t, genContractSpec[[]int]{
		name: "DepSlice_monotone",
		gen: DepSlice(func(at *T, prefix []int) int {
			if cap(prefix) != len(prefix) {
				at.Fatalf("DepSlice prefix capacity not clamped: len=%d cap=%d", len(prefix), cap(prefix))
			}
			lo := 0
			if len(prefix) > 0 {
				lo = prefix[len(prefix)-1]
			}
			_ = append(prefix, -777)
			return Range(lo, lo+2).Draw(at, "dep_elem")
		}, 2, 2, UniformLen()),
		inDomain: func(xs []int) bool {
			return len(xs) == 2 && xs[0] >= 0 && xs[0] <= 2 && xs[1] >= xs[0] && xs[1] <= xs[0]+2
		},
		mutateDrawn: func(xs []int) { xs[0] = 999 },
		exactCard:   9,
		checkTape: func(t *testing.T, evs []ir.Event, xs []int) {
			// min == max == 2 omits the collection length Int event!
			if !sameEvent(evs[1], ir.PushSpanEvent(ir.SpanCollection, "")) || !sameEvent(evs[2], ir.PushSpanEvent(ir.SpanElement, "")) {
				t.Fatalf("DepSlice fixed-len did not omit length Int event: %+v", evs)
			}
			_ = xs
		},
		fault:   func(xs []int) bool { return xs[1] >= 2 },
		minimal: func(xs []int) bool { return slices.Equal(xs, []int{0, 2}) },
	})

	verifyGenContract(t, genContractSpec[[]int]{
		name: "DepSlice_varlen",
		gen: DepSlice(func(at *T, prefix []int) int {
			lo := 0
			if len(prefix) > 0 {
				lo = prefix[len(prefix)-1]
			}
			return Range(lo, lo+2).Draw(at, "dep_v")
		}, 0, 3, UniformLen()),
		inDomain: func(xs []int) bool {
			if xs == nil || len(xs) > 3 {
				return false
			}
			for i, v := range xs {
				prev := 0
				if i > 0 {
					prev = xs[i-1]
				}
				if v < prev || v > prev+2 {
					return false
				}
			}
			return true
		},
		mutateDrawn: func(xs []int) {
			if len(xs) > 0 {
				xs[0] = 777
			}
		},
		exactCard: 1 + 3 + 9 + 27, // 40
		checkTape: func(t *testing.T, evs []ir.Event, xs []int) {
			if !sameEvent(evs[1], ir.PushSpanEvent(ir.SpanCollection, "")) || evs[2].Kind != ir.EvInt || evs[2].IntVal != int64(len(xs)) {
				t.Fatalf("DepSlice varlen missing collection length Int(%d): %+v", len(xs), evs)
			}
		},
		fault:   func(xs []int) bool { return len(xs) >= 1 && xs[len(xs)-1] >= 2 },
		minimal: func(xs []int) bool { return slices.Equal(xs, []int{2}) },
	})

	verifyGenContract(t, genContractSpec[[]int]{
		name: "DepSlice_0_0_singleton",
		gen: DepSlice(func(*T, []int) int {
			t.Fatalf("DepSlice(0, 0) invoked elemFn")
			return 0
		}, 0, 0),
		inDomain:        func(xs []int) bool { return xs != nil && len(xs) == 0 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})

	verifyGenContract(t, genContractSpec[[]int]{
		name:            "UniqueSlice",
		gen:             UniqueSlice(Range(0, 3), 2, 2),
		inDomain:        func(xs []int) bool { return len(xs) == 2 && xs[0] != xs[1] && xs[0] >= 0 && xs[1] <= 3 },
		mutateDrawn:     func(xs []int) { xs[0] = xs[1] },
		forbidInnerDraw: true,
		exactCard:       12, // 4 * 3 ordered distinct pairs (+ 4 discards = 16 total trials)
		mustExhaustMax:  20,
		fault:           func(xs []int) bool { return xs[0]+xs[1] >= 4 },
		minimal:         func(xs []int) bool { return slices.Equal(xs, []int{1, 3}) },
	})

	verifyGenContract(t, genContractSpec[[]int]{
		name: "UniqueSlice_varlen",
		gen:  UniqueSlice(Range(0, 3), 0, 3, UniformLen()),
		inDomain: func(xs []int) bool {
			if xs == nil || len(xs) > 3 {
				return false
			}
			for i := range xs {
				if xs[i] < 0 || xs[i] > 3 {
					return false
				}
				for j := range i {
					if xs[i] == xs[j] {
						return false
					}
				}
			}
			return true
		},
		mutateDrawn: func(xs []int) {
			if len(xs) > 0 {
				xs[0] = -1
			}
		},
		forbidInnerDraw: true,
		exactCard:       1 + 4 + 12 + 24, // 41 valid (+ discards <= 85 total)
		mustExhaustMax:  100,
		checkTape: func(t *testing.T, evs []ir.Event, xs []int) {
			if evs[2].Kind != ir.EvInt || evs[2].IntVal != int64(len(xs)) {
				t.Fatalf("UniqueSlice varlen missing length Int(%d): %+v", len(xs), evs)
			}
		},
		fault:   func(xs []int) bool { return slices.Contains(xs, 3) },
		minimal: func(xs []int) bool { return slices.Equal(xs, []int{3}) },
	})

	verifyGenContract(t, genContractSpec[[]int]{
		name:            "UniqueSlice_0_0_singleton",
		gen:             UniqueSlice(Int[int](), 0, 0),
		inDomain:        func(xs []int) bool { return xs != nil && len(xs) == 0 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})

	type taggedItem struct {
		K int
		V int
	}
	verifyGenContract(t, genContractSpec[[]taggedItem]{
		name: "UniqueSliceBy",
		gen: UniqueSliceBy(
			Map(Range(0, 5), func(n int) taggedItem { return taggedItem{K: n / 2, V: n} }),
			2, 2,
			func(it taggedItem) int { return it.K },
		),
		inDomain: func(xs []taggedItem) bool {
			return len(xs) == 2 && xs[0].K != xs[1].K
		},
		forbidInnerDraw: true,
		exactCard:       24, // 6 * 4 valid pairs (+ 6 * 2 discards = 36 total trials)
		mustExhaustMax:  40,
		fault:           func(xs []taggedItem) bool { return xs[0].K == 2 || xs[1].K == 2 },
		minimal:         func(xs []taggedItem) bool { return xs[0] == (taggedItem{0, 0}) && xs[1] == (taggedItem{2, 4}) },
	})

	verifyGenContract(t, genContractSpec[[]taggedItem]{
		name: "UniqueSliceBy_varlen",
		gen: UniqueSliceBy(
			Map(Range(0, 5), func(n int) taggedItem { return taggedItem{K: n / 2, V: n} }),
			0, 2,
			func(it taggedItem) int { return it.K },
			UniformLen(),
		),
		inDomain: func(xs []taggedItem) bool {
			return xs != nil && len(xs) <= 2 && (len(xs) < 2 || xs[0].K != xs[1].K)
		},
		forbidInnerDraw: true,
		exactCard:       1 + 6 + 24, // 31
		mustExhaustMax:  55,
		fault:           func(xs []taggedItem) bool { return len(xs) >= 1 && xs[len(xs)-1].K == 2 },
		minimal:         func(xs []taggedItem) bool { return len(xs) == 1 && xs[0] == (taggedItem{2, 4}) },
	})
	verifyGenContract(t, genContractSpec[[]taggedItem]{
		name:            "UniqueSliceBy_0_0_singleton",
		gen:             UniqueSliceBy(Just(taggedItem{1, 1}), 0, 0, func(it taggedItem) int { return it.K }),
		inDomain:        func(xs []taggedItem) bool { return xs != nil && len(xs) == 0 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})

	verifyGenContract(t, genContractSpec[map[int]int]{
		name: "MapOf_varlen",
		gen:  MapOf(Range(1, 3), Range(10, 12), 0, 2, UniformLen()),
		inDomain: func(m map[int]int) bool {
			if m == nil || len(m) > 2 {
				return false
			}
			for k, v := range m {
				if k < 1 || k > 3 || v < 10 || v > 12 {
					return false
				}
			}
			return true
		},
		mutateDrawn:     func(m map[int]int) { m[99] = 99 },
		forbidInnerDraw: true,
		exactCard:       1 + 9 + 54, // 0->1, 1->3*3=9, 2->3*3*2*3=54 => 64 valid (+ 3*3*1=9 discards = 73 total)
		mustExhaustMax:  80,
		checkTape: func(t *testing.T, evs []ir.Event, m map[int]int) {
			if evs[2].Kind != ir.EvInt || evs[2].IntVal != int64(len(m)) {
				t.Fatalf("MapOf varlen missing length Int(%d): %+v", len(m), evs)
			}
		},
		fault:   func(m map[int]int) bool { v, ok := m[2]; return ok && v >= 11 },
		minimal: func(m map[int]int) bool { return len(m) == 1 && m[2] == 11 },
	})

	verifyGenContract(t, genContractSpec[map[int]string]{
		name:            "MapOf_key_first",
		gen:             MapOf(Range(1, 2), Sample("a", "b", "c"), 2, 2),
		inDomain:        func(m map[int]string) bool { return m != nil && len(m) == 2 && m[1] != "" && m[2] != "" },
		mutateDrawn:     func(m map[int]string) { delete(m, 1); m[99] = "mut" },
		forbidInnerDraw: true,
		exactCard:       18, // 2 * 3 * 1 * 3 = 18 valid checks (+ 6 key-collision discards = EXACT 24 total trials, NOT 36!)
		mustExhaustMax:  24,
		fault:           func(m map[int]string) bool { return m[2] == "c" },
		minimal:         func(m map[int]string) bool { return m[1] == "a" && m[2] == "c" },
	})
	verifyGenContract(t, genContractSpec[map[int]int]{
		name:            "MapOf_0_0_singleton",
		gen:             MapOf(Int[int](), Int[int](), 0, 0),
		inDomain:        func(m map[int]int) bool { return m != nil && len(m) == 0 },
		mutateDrawn:     func(m map[int]int) { m[1] = 2 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})

	permSrc := []int{10, 20, 30, 40}
	permGen := Perm(permSrc)
	permSrc[0] = 999 // Caller slice mutation after Perm MUST NOT leak!
	verifyGenContract(t, genContractSpec[[]int]{
		name: "Perm_4",
		gen:  permGen,
		inDomain: func(xs []int) bool {
			cp := slices.Clone(xs)
			slices.Sort(cp)
			return slices.Equal(cp, []int{10, 20, 30, 40})
		},
		mutateDrawn:     func(xs []int) { xs[0] = -1 },
		forbidInnerDraw: true,
		exactCard:       24,
		mustExhaustMax:  24,
		checkTape: func(t *testing.T, evs []ir.Event, _ []int) {
			// Perm emits n-1 = 3 bare Int Lehmer digits inside SpanDraw with NO extra wrapping span!
			if len(evs) != 5 || evs[1].Kind != ir.EvInt || evs[2].Kind != ir.EvInt || evs[3].Kind != ir.EvInt {
				t.Fatalf("Perm(4) did not emit exact 3 bare Lehmer Int events: %+v", evs)
			}
		},
		fault:   func(xs []int) bool { return xs[0] > xs[1] },
		minimal: func(xs []int) bool { return slices.Equal(xs, []int{20, 10, 30, 40}) },
	})
	verifyGenContract(t, genContractSpec[[]int]{
		name:            "Perm_2",
		gen:             Perm([]int{10, 20}),
		inDomain:        func(xs []int) bool { return slices.Equal(xs, []int{10, 20}) || slices.Equal(xs, []int{20, 10}) },
		mutateDrawn:     func(xs []int) { xs[0] = -1 },
		forbidInnerDraw: true,
		exactCard:       2,
	})
	verifyGenContract(t, genContractSpec[[]int]{
		name:            "Perm_0_singleton",
		gen:             Perm[int](nil),
		inDomain:        func(xs []int) bool { return xs != nil && len(xs) == 0 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})
	verifyGenContract(t, genContractSpec[[]int]{
		name:            "Perm_1_singleton",
		gen:             Perm([]int{7}),
		inDomain:        func(xs []int) bool { return slices.Equal(xs, []int{7}) },
		mutateDrawn:     func(xs []int) { xs[0] = 0 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})

	subSrc := []int{10, 20, 30, 40, 50}
	subGen := Subslice(subSrc, 2, 4, UniformLen())
	subSrc[0] = -999 // Caller slice mutation after Subslice MUST NOT leak!
	verifyGenContract(t, genContractSpec[[]int]{
		name: "Subslice_5_2_4",
		gen:  subGen,
		inDomain: func(xs []int) bool {
			if len(xs) < 2 || len(xs) > 4 {
				return false
			}
			for i, v := range xs {
				if v < 10 || v > 50 || v%10 != 0 || (i > 0 && v <= xs[i-1]) {
					return false
				}
			}
			return true
		},
		mutateDrawn:     func(xs []int) { xs[0] = 888 },
		forbidInnerDraw: true,
		exactCard:       10 + 10 + 5, // C(5,2)+C(5,3)+C(5,4) = 25
		mustExhaustMax:  25,
		checkTape: func(t *testing.T, evs []ir.Event, _ []int) {
			if countSpanKind(evs, ir.SpanSubslice) != 1 {
				t.Fatalf("Subslice missing SpanSubslice: %+v", evs)
			}
		},
		fault:   func(xs []int) bool { return slices.Contains(xs, 40) },
		minimal: func(xs []int) bool { return slices.Equal(xs, []int{10, 40}) },
	})
	verifyGenContract(t, genContractSpec[[]int]{
		name: "Subslice_3_0_1",
		gen:  Subslice([]int{10, 20, 30}, 0, 1),
		inDomain: func(xs []int) bool {
			return xs != nil && (len(xs) == 0 || (len(xs) == 1 && (xs[0] == 10 || xs[0] == 20 || xs[0] == 30)))
		},
		forbidInnerDraw: true,
		exactCard:       4, // C(3,0) + C(3,1) = 1 + 3 = 4
	})
	verifyGenContract(t, genContractSpec[[]int]{
		name:            "Subslice_full_singleton",
		gen:             Subslice([]int{1, 2, 3}, 3, 3),
		inDomain:        func(xs []int) bool { return slices.Equal(xs, []int{1, 2, 3}) },
		mutateDrawn:     func(xs []int) { xs[0] = 99 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})
	verifyGenContract(t, genContractSpec[[]int]{
		name:            "Subslice_zero_singleton",
		gen:             Subslice([]int{1, 2, 3}, 0, 0),
		inDomain:        func(xs []int) bool { return xs != nil && len(xs) == 0 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})

	psSrc := []int{10, 20, 30, 40}
	psGen := PermSlice(psSrc, 1, 3, UniformLen())
	psSrc[0] = -999 // Caller slice mutation after PermSlice MUST NOT leak!
	isDistinctFromPool := func(xs []int, minL, maxL int, pool []int) bool {
		if xs == nil || len(xs) < minL || len(xs) > maxL {
			return false
		}
		for i, v := range xs {
			if !slices.Contains(pool, v) || slices.Contains(xs[:i], v) {
				return false
			}
		}
		return true
	}
	verifyGenContract(t, genContractSpec[[]int]{
		name:            "PermSlice_4_1_3",
		gen:             psGen,
		inDomain:        func(xs []int) bool { return isDistinctFromPool(xs, 1, 3, []int{10, 20, 30, 40}) },
		mutateDrawn:     func(xs []int) { xs[0] = 777 },
		forbidInnerDraw: true,
		exactCard:       4 + 12 + 24, // P(4,1)+P(4,2)+P(4,3) = 40
		mustExhaustMax:  40,
		checkTape: func(t *testing.T, evs []ir.Event, xs []int) {
			if countSpanKind(evs, ir.SpanPermSlice) != 1 || len(evs) != 5+len(xs) {
				t.Fatalf("PermSlice(4,1,3) framing mismatch for xs=%v: %+v", xs, evs)
			}
		},
		fault:   func(xs []int) bool { return len(xs) >= 2 && xs[0] > xs[1] },
		minimal: func(xs []int) bool { return slices.Equal(xs, []int{20, 10}) },
	})
	verifyGenContract(t, genContractSpec[[]int]{
		name:     "PermSlice_3_0_2",
		gen:      PermSlice([]int{10, 20, 30}, 0, 2),
		inDomain: func(xs []int) bool { return isDistinctFromPool(xs, 0, 2, []int{10, 20, 30}) },
		mutateDrawn: func(xs []int) {
			if len(xs) > 0 {
				xs[0] = -1
			}
		},
		forbidInnerDraw: true,
		exactCard:       1 + 3 + 6, // P(3,0)+P(3,1)+P(3,2) = 10
		mustExhaustMax:  10,
		checkTape: func(t *testing.T, evs []ir.Event, xs []int) {
			if countSpanKind(evs, ir.SpanPermSlice) != 1 || len(evs) != 5+len(xs) {
				t.Fatalf("PermSlice(3,0,2) framing mismatch for xs=%v: %+v", xs, evs)
			}
		},
		fault:   func(xs []int) bool { return slices.Contains(xs, 30) },
		minimal: func(xs []int) bool { return slices.Equal(xs, []int{30}) },
	})
	verifyGenContract(t, genContractSpec[[]int]{
		name:            "PermSlice_3_3_3",
		gen:             PermSlice([]int{10, 20, 30}, 3, 3),
		inDomain:        func(xs []int) bool { return isDistinctFromPool(xs, 3, 3, []int{10, 20, 30}) },
		mutateDrawn:     func(xs []int) { xs[0] = -1 },
		forbidInnerDraw: true,
		exactCard:       6, // P(3,3) = 6
		mustExhaustMax:  6,
		checkTape: func(t *testing.T, evs []ir.Event, _ []int) {
			// Fixed length min==max omits length header and emits min(3, 3-1) == 2 Lehmer Int events inside SpanPermSlice.
			if countSpanKind(evs, ir.SpanPermSlice) != 1 || len(evs) != 6 || evs[2].Kind != ir.EvInt || evs[3].Kind != ir.EvInt {
				t.Fatalf("PermSlice(3,3,3) did not emit exact 0 length + 2 Lehmer Int events: %+v", evs)
			}
		},
		fault:   func(xs []int) bool { return xs[0] == 30 },
		minimal: func(xs []int) bool { return slices.Equal(xs, []int{30, 10, 20}) },
	})
	verifyGenContract(t, genContractSpec[[]int]{
		name:     "PermSlice_1_0_1",
		gen:      PermSlice([]int{42}, 0, 1),
		inDomain: func(xs []int) bool { return isDistinctFromPool(xs, 0, 1, []int{42}) },
		mutateDrawn: func(xs []int) {
			if len(xs) > 0 {
				xs[0] = -1
			}
		},
		forbidInnerDraw: true,
		exactCard:       2, // P(1,0)+P(1,1) = 2
		mustExhaustMax:  2,
		checkTape: func(t *testing.T, evs []ir.Event, _ []int) {
			// Variable length 0..1 over 1-item pool emits SpanPermSlice with 1 length Int and 0 Lehmer digits.
			if countSpanKind(evs, ir.SpanPermSlice) != 1 || len(evs) != 5 || evs[2].Kind != ir.EvInt {
				t.Fatalf("PermSlice(1,0,1) did not emit exact 1 length + 0 Lehmer Int events: %+v", evs)
			}
		},
		fault:   func([]int) bool { return true },
		minimal: func(xs []int) bool { return xs != nil && len(xs) == 0 },
	})
	verifyGenContract(t, genContractSpec[[]int]{
		name:            "PermSlice_zero_singleton",
		gen:             PermSlice([]int{1, 2, 3}, 0, 0),
		inDomain:        func(xs []int) bool { return xs != nil && len(xs) == 0 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})
	verifyGenContract(t, genContractSpec[[]int]{
		name:            "PermSlice_empty_items_singleton",
		gen:             PermSlice[int](nil, 0, 0),
		inDomain:        func(xs []int) bool { return xs != nil && len(xs) == 0 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})
	verifyGenContract(t, genContractSpec[[]int]{
		name:            "PermSlice_one_item_singleton",
		gen:             PermSlice([]int{42}, 1, 1),
		inDomain:        func(xs []int) bool { return slices.Equal(xs, []int{42}) },
		mutateDrawn:     func(xs []int) { xs[0] = -99 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})

	// 6. Composition & Recursion (Just, Sample, OneOf, Weighted, Filter, Map, Custom, Deferred).
	verifyGenContract(t, genContractSpec[int]{
		name:            "Filter_even",
		gen:             Range(0, 10).Filter(func(v int) bool { return v%2 == 0 }),
		inDomain:        func(v int) bool { return v >= 0 && v <= 10 && v%2 == 0 },
		forbidInnerDraw: true,
		exactCard:       6,
		mustExhaustMax:  12,
		fault:           func(v int) bool { return v >= 6 },
		minimal:         func(v int) bool { return v == 6 },
	})
	verifyGenContract(t, genContractSpec[int]{
		name:            "Map_standalone",
		gen:             Map(Range(0, 5), func(v int) int { return v * 10 }),
		inDomain:        func(v int) bool { return v >= 0 && v <= 50 && v%10 == 0 },
		forbidInnerDraw: true,
		exactCard:       6,
		mustExhaustMax:  6,
		fault:           func(v int) bool { return v >= 30 },
		minimal:         func(v int) bool { return v == 30 },
	})
	verifyGenContract(t, genContractSpec[int]{
		name:            "Custom_standalone",
		gen:             Custom(func(at *T) int { return int(at.chooseInt(0, 5, 0, choicetree.DistBiased)) }),
		inDomain:        func(v int) bool { return v >= 0 && v <= 5 },
		forbidInnerDraw: true,
		exactCard:       6,
		mustExhaustMax:  6,
		fault:           func(v int) bool { return v >= 3 },
		minimal:         func(v int) bool { return v == 3 },
	})
	verifyGenContract(t, genContractSpec[string]{
		name:            "Just_singleton",
		gen:             Just("const"),
		inDomain:        func(s string) bool { return s == "const" },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})
	sampleSrc := []string{"alpha", "beta", "gamma"}
	sampleGen := Sample(sampleSrc...)
	sampleSrc[0] = "mutated"
	verifyGenContract(t, genContractSpec[string]{
		name:            "Sample_3",
		gen:             sampleGen,
		inDomain:        func(s string) bool { return s == "alpha" || s == "beta" || s == "gamma" },
		forbidInnerDraw: true,
		exactCard:       3,
		checkTape: func(t *testing.T, evs []ir.Event, _ string) {
			if countSpanKind(evs, ir.SpanBranch) != 0 || len(evs) != 3 || evs[1].Kind != ir.EvChoice {
				t.Fatalf("Sample emitted unexpected SpanBranch or non-Choice events: %+v", evs)
			}
		},
		fault:   func(s string) bool { return s != "alpha" },
		minimal: func(s string) bool { return s == "beta" },
	})
	verifyGenContract(t, genContractSpec[int]{
		name:            "Sample_1_singleton",
		gen:             Sample(99),
		inDomain:        func(v int) bool { return v == 99 },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})

	verifyGenContract(t, genContractSpec[int]{
		name:            "OneOf_1_direct_delegation",
		gen:             OneOf(Range(5, 8)),
		inDomain:        func(v int) bool { return v >= 5 && v <= 8 },
		forbidInnerDraw: true,
		exactCard:       4,
		checkTape: func(t *testing.T, evs []ir.Event, _ int) {
			if countSpanKind(evs, ir.SpanBranch) != 0 || len(evs) != 3 || evs[1].Kind != ir.EvInt {
				t.Fatalf("1-arm OneOf emitted Choice or SpanBranch: %+v", evs)
			}
		},
		fault:   func(v int) bool { return v >= 7 },
		minimal: func(v int) bool { return v == 7 },
	})
	verifyGenContract(t, genContractSpec[int]{
		name:            "Weighted_1arm_direct_delegation",
		gen:             Weighted(Alt(5, Range(5, 8))),
		inDomain:        func(v int) bool { return v >= 5 && v <= 8 },
		forbidInnerDraw: true,
		exactCard:       4,
		checkTape: func(t *testing.T, evs []ir.Event, _ int) {
			if countSpanKind(evs, ir.SpanBranch) != 0 || len(evs) != 3 || evs[1].Kind != ir.EvInt {
				t.Fatalf("1-arm Weighted emitted Choice or SpanBranch: %+v", evs)
			}
		},
		fault:   func(v int) bool { return v >= 7 },
		minimal: func(v int) bool { return v == 7 },
	})
	verifyGenContract(t, genContractSpec[int]{
		name:            "Weighted_multi_arm_1pos_branch_framed",
		gen:             Weighted(Alt(0, Range(100, 200)), Alt(5, Range(5, 8)), Alt(0, Range(300, 400))),
		inDomain:        func(v int) bool { return v >= 5 && v <= 8 },
		forbidInnerDraw: true,
		exactCard:       4,
		checkTape: func(t *testing.T, evs []ir.Event, _ int) {
			if countSpanKind(evs, ir.SpanBranch) != 1 || len(evs) != 5 ||
				!sameEvent(evs[1], ir.PushSpanEvent(ir.SpanBranch, "1")) || evs[2].Kind != ir.EvInt {
				t.Fatalf("multi-arm 1-positive-weight Weighted framing mismatch: %+v", evs)
			}
		},
		fault:   func(v int) bool { return v >= 7 },
		minimal: func(v int) bool { return v == 7 },
	})
	verifyGenContract(t, genContractSpec[int]{
		name:            "Weighted_multi_arm_sparse",
		gen:             Weighted(Alt(0, Just(-1)), Alt(2, Range(1, 4, ShrinkTo(3))), Alt(0, Just(-2)), Alt(3, Range(10, 12))),
		inDomain:        func(v int) bool { return (v >= 1 && v <= 4) || (v >= 10 && v <= 12) },
		forbidInnerDraw: true,
		exactCard:       7,
		checkTape: func(t *testing.T, evs []ir.Event, v int) {
			wantTag := "1"
			if v >= 10 {
				wantTag = "3"
			}
			if countSpanKind(evs, ir.SpanBranch) != 1 || evs[1].Kind != ir.EvChoice || !sameEvent(evs[2], ir.PushSpanEvent(ir.SpanBranch, wantTag)) {
				t.Fatalf("multi-arm Weighted framing mismatch for v=%d: %+v", v, evs)
			}
		},
		fault:   func(v int) bool { return v >= 2 },
		minimal: func(v int) bool { return v == 3 },
	})

	var treeGen *Gen[*recContractTree]
	treeGen = Deferred(func() *Gen[*recContractTree] {
		return OneOf(
			Map(Range(0, 30), func(n int) *recContractTree { return &recContractTree{Leaf: n} }),
			Map(treeGen, func(ch *recContractTree) *recContractTree { return &recContractTree{Leaf: ch.Leaf, Next: ch} }),
		)
	})
	wantRecTag := ir.CanonicalTypeTag(reflect.TypeFor[*recContractTree]())
	verifyGenContract(t, genContractSpec[*recContractTree]{
		name:            "Deferred_recursive",
		gen:             treeGen,
		inDomain:        func(tr *recContractTree) bool { return tr != nil && tr.Leaf >= 0 && tr.Leaf <= 30 },
		forbidInnerDraw: true,
		checkTape: func(t *testing.T, evs []ir.Event, _ *recContractTree) {
			if !sameEvent(evs[1], ir.PushSpanEvent(ir.SpanRecursive, wantRecTag)) {
				t.Fatalf("Deferred SpanRecursive tag = %+v, want tag %q", evs[1], wantRecTag)
			}
		},
		fault:   func(tr *recContractTree) bool { return tr.Leaf >= 9 },
		minimal: func(tr *recContractTree) bool { return tr.Next == nil && tr.Leaf == 9 },
	})

	recFixedGen := Recursive(
		Map(Range(0, 30), func(n int) *recContractTree { return &recContractTree{Leaf: n} }),
		func(self *Gen[*recContractTree]) *Gen[*recContractTree] {
			return Map(self, func(ch *recContractTree) *recContractTree { return &recContractTree{Leaf: ch.Leaf, Next: ch} })
		},
		WithMaxDepth(4),
	)
	verifyGenContract(t, genContractSpec[*recContractTree]{
		name:            "Recursive_WithMaxDepth_4",
		gen:             recFixedGen,
		inDomain:        func(tr *recContractTree) bool { return tr != nil && tr.Leaf >= 0 && tr.Leaf <= 30 },
		forbidInnerDraw: true,
		exactCard:       31 * 5,
		checkTape: func(t *testing.T, evs []ir.Event, _ *recContractTree) {
			if n := countSpanKind(evs, ir.SpanRecursive); n < 1 || n > 5 {
				t.Fatalf("Recursive WithMaxDepth(4) SpanRecursive count = %d, want in [1, 5]", n)
			}
		},
		fault:   func(tr *recContractTree) bool { return tr.Leaf >= 9 },
		minimal: func(tr *recContractTree) bool { return tr.Next == nil && tr.Leaf == 9 },
	})

	recWeightedGen := Recursive(
		Map(Range(0, 20), func(n int) *recContractTree { return &recContractTree{Leaf: n} }),
		func(self *Gen[*recContractTree]) *Gen[*recContractTree] {
			return Map(self, func(ch *recContractTree) *recContractTree { return &recContractTree{Leaf: ch.Leaf, Next: ch} })
		},
		WithWeights(1, 3),
		WithMaxDepth(3),
	)
	verifyGenContract(t, genContractSpec[*recContractTree]{
		name:            "Recursive_WithWeights_1_3_WithMaxDepth_3",
		gen:             recWeightedGen,
		inDomain:        func(tr *recContractTree) bool { return tr != nil && tr.Leaf >= 0 && tr.Leaf <= 20 },
		forbidInnerDraw: true,
		exactCard:       21 * 4,
		checkTape: func(t *testing.T, evs []ir.Event, _ *recContractTree) {
			if n := countSpanKind(evs, ir.SpanRecursive); n < 1 || n > 4 {
				t.Fatalf("Recursive WithWeights(1, 3) WithMaxDepth(3) SpanRecursive count = %d, want in [1, 4]", n)
			}
		},
		fault:   func(tr *recContractTree) bool { return tr.Leaf >= 9 },
		minimal: func(tr *recContractTree) bool { return tr.Next == nil && tr.Leaf == 9 },
	})

	verifyGenContract(t, genContractSpec[int]{
		name: "Weighted_With_Pinned_And_ZeroWeight_Pinned",
		gen: Weighted(
			Alt(0, Just(-1)).Pinned(),
			Alt(1, Range(0, 10)).Pinned(),
			Alt(3, Range(20, 30)),
		),
		inDomain:        func(v int) bool { return (v >= 0 && v <= 10) || (v >= 20 && v <= 30) },
		forbidInnerDraw: true,
		exactCard:       22,
		fault:           func(v int) bool { return v >= 25 },
		minimal:         func(v int) bool { return v == 25 },
	})

	checkDepth1ExpansionTape := func(t *testing.T, evs []ir.Event, v int) {
		choices := 0
		for _, ev := range evs {
			if ev.Kind == ir.EvChoice {
				choices++
			}
		}
		wantFrames := 1
		if v >= 11 {
			wantFrames = 2
		}
		if countSpanKind(evs, ir.SpanRecursive) != wantFrames ||
			countSpanKind(evs, ir.SpanBranch) != wantFrames ||
			choices != 1 {
			t.Fatalf("WithMaxDepth(1) v=%d framing mismatch (want %d frames, 1 Choice): %+v",
				v, wantFrames, evs)
		}
	}
	recDepth1Gen := Recursive(
		Range(1, 5),
		func(self *Gen[int]) *Gen[int] {
			return Map(self, func(x int) int { return x + 10 })
		},
		WithMaxDepth(1),
	)
	verifyGenContract(t, genContractSpec[int]{
		name:            "Recursive_WithMaxDepth_1_one_expansion",
		gen:             recDepth1Gen,
		inDomain:        func(v int) bool { return (v >= 1 && v <= 5) || (v >= 11 && v <= 15) },
		forbidInnerDraw: true,
		exactCard:       10,
		checkTape:       checkDepth1ExpansionTape,
		fault:           func(v int) bool { return v >= 3 },
		minimal:         func(v int) bool { return v == 3 },
	})

	var defDepth1Gen *Gen[int]
	defDepth1Gen = Deferred(func() *Gen[int] {
		return OneOf(
			Range(1, 5),
			Map(defDepth1Gen, func(x int) int { return x + 10 }),
		)
	}, WithMaxDepth(1))
	verifyGenContract(t, genContractSpec[int]{
		name:            "Deferred_WithMaxDepth_1_one_expansion",
		gen:             defDepth1Gen,
		inDomain:        func(v int) bool { return (v >= 1 && v <= 5) || (v >= 11 && v <= 15) },
		forbidInnerDraw: true,
		exactCard:       10,
		checkTape:       checkDepth1ExpansionTape,
		fault:           func(v int) bool { return v >= 3 },
		minimal:         func(v int) bool { return v == 3 },
	})

	verifyGenContract(t, genContractSpec[rune]{
		name:            "Rune_RuneRange_straddling_surrogates",
		gen:             Rune(RuneRange(0xD7FE, 0xE001)),
		inDomain:        func(r rune) bool { return (r >= 0xD7FE && r <= 0xD7FF) || (r >= 0xE000 && r <= 0xE001) },
		forbidInnerDraw: true,
		exactCard:       4,
		fault:           func(r rune) bool { return r >= 0xE000 },
		minimal:         func(r rune) bool { return r == 0xE000 },
	})
	verifyGenContract(t, genContractSpec[string]{
		name:            "String_RuneRange_containing_a",
		gen:             String(1, 2, RuneRange('Z', 'b')),
		inDomain:        func(s string) bool { return utf8.ValidString(s) && len(s) >= 1 && len(s) <= 2 },
		forbidInnerDraw: true,
		exactCard:       9 + 81,
		fault:           func(s string) bool { return len(s) == 2 },
		minimal:         func(s string) bool { return s == "aa" },
	})
	verifyGenContract(t, genContractSpec[rune]{
		name:            "Rune_RuneRange_singleton",
		gen:             Rune(RuneRange('q', 'q')),
		inDomain:        func(r rune) bool { return r == 'q' },
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
	})
}

func TestFractionIndexMonotonicityAndUniformityLaw(t *testing.T) {
	if Fraction(0).Index(10) != 0 {
		t.Fatalf("Fraction(0).Index(10) != 0")
	}
	if Fraction(math.MaxUint64).Index(10) != 9 {
		t.Fatalf("Fraction(MaxUint64).Index(10) = %d, want 9", Fraction(math.MaxUint64).Index(10))
	}
	if Fraction(math.MaxUint64).Index(1) != 0 {
		t.Fatalf("Fraction(MaxUint64).Index(1) != 0")
	}
	// Monotonicity in both f and n across grid points.
	fs := []Fraction{0, 1, 1 << 32, 1 << 62, 1 << 63, (1 << 63) + (1 << 62), math.MaxUint64 - 1, math.MaxUint64}
	ns := []int{1, 2, 3, 7, 16, 100, 1000, 1 << 20}
	for _, n := range ns {
		prev := 0
		for _, f := range fs {
			got := f.Index(n)
			if got < 0 || got >= n || got < prev {
				t.Fatalf("Fraction(%d).Index(%d) = %d broke monotonicity/bounds (prev=%d)", f, n, got, prev)
			}
			prev = got
		}
	}
	for _, f := range fs {
		prev := 0
		for _, n := range ns {
			got := f.Index(n)
			if got < prev {
				t.Fatalf("Fraction(%d).Index(%d) = %d < Index(smaller n)=%d", f, n, got, prev)
			}
			prev = got
		}
	}

	// Empirical quartile uniformity of Frac() over [0, math.MaxUint64].
	var quartiles [4]int
	spyFracUnif := newSpyTB(t, "TestFracEmpiricalUniformity")
	fracG := Frac()
	Check(spyFracUnif, func(at *T) {
		f := fracG.Draw(at, "f")
		quartiles[f.Index(4)]++
	}, WithChecks(200), WithSeed(77), WithEnv(nil))
	spyFracUnif.requirePass(t)
	for q, c := range quartiles {
		if c < 25 || c > 80 {
			t.Fatalf("Frac().Index(4) quartile %d skewed: counts=%v", q, quartiles)
		}
	}
}

func TestDriverFourModeParityAndSpanFramingLaws(t *testing.T) {
	// 1. Variable-step Driver (WithSteps(1, 6)): Run, Property, GenPlan, and Replay parity + Span framing.
	fixVar := buildKVParityFixture(WithSteps(1, 6))
	verifyDriverFourModeParity(t, fixVar, 1, 6, 25, 9001)

	// 2. Fixed-step Driver (WithSteps(2, 2)) through the 6-mode universal generator contract harness!
	// Step 0 has 1 eligible op (Open: card 1) and step 1 has 2 eligible ops: Commit (card 1) and Put (3*2 = 6),
	// so exact finite exhaustion cardinality is 1 * (1 + 6) = 7!
	finiteOpen := Op("Open", func(m *bool) { *m = true }, func(_ *T, s *int) { *s += 1 }).
		Pre(func(m *bool) bool { return !*m })
	finiteCommit := Op("Commit", func(*bool) {}, func(_ *T, s *int) { *s += 10 }).
		Pre(func(m *bool) bool { return *m })
	finitePut := OpIn("Put",
		func(*bool) *Gen[int] { return Range(1, 6) },
		func(*bool, int) {},
		func(_ *T, s *int, v int) { *s += 100 * v },
	).Pre(func(m *bool) bool { return *m })
	fixFixedDrv := NewDriver([]Operation[bool, *int]{finiteOpen, finiteCommit, finitePut}, WithSteps(2, 2))
	verifyGenContract(t, genContractSpec[Plan[bool, *int]]{
		name:     "Driver_GenPlan_fixed_2_steps",
		gen:      fixFixedDrv.GenPlan(func() bool { return false }),
		inDomain: func(p Plan[bool, *int]) bool { return len(p.Steps()) == 2 && p.Steps()[0].Name() == "Open" },
		equal: func(a, b Plan[bool, *int]) bool {
			return a.String() == b.String() && a.GoString() == b.GoString()
		},
		forbidInnerDraw: true,
		exactCard:       7,
		mustExhaustMax:  10,
		checkTape: func(t *testing.T, evs []ir.Event, _ Plan[bool, *int]) {
			verifyDriverTapeFraming(t, evs, 2, 2, true, true)
		},
		fault: func(p Plan[bool, *int]) bool {
			v := 0
			spy := newSpyTB(nil, "eval")
			p.Run(spy, &v)
			return v >= 400
		},
		minimal: func(p Plan[bool, *int]) bool {
			return p.String() == "Plan[Open(), Put(4)]"
		},
	})

	// 3. Zero-step Driver (WithSteps(0, 0)): omits SpanCollection while checking initial invariants.
	zeroFix := buildKVParityFixture(WithSteps(0, 0))
	verifyGenContract(t, genContractSpec[Plan[kvParityModel, *kvParitySUT]]{
		name:     "Driver_GenPlan_zero_steps",
		gen:      zeroFix.drv.GenPlan(newKVParityModel),
		inDomain: func(p Plan[kvParityModel, *kvParitySUT]) bool { return len(p.Steps()) == 0 && p.String() == "Plan[]" },
		equal: func(a, b Plan[kvParityModel, *kvParitySUT]) bool {
			return a.String() == b.String() && a.GoString() == b.GoString()
		},
		isSingleton:     true,
		forbidInnerDraw: true,
		exactCard:       1,
		checkTape: func(t *testing.T, evs []ir.Event, _ Plan[kvParityModel, *kvParitySUT]) {
			verifyDriverTapeFraming(t, evs, 0, 0, true, true)
		},
	})
	spyZeroRun := newSpyTB(t, "TestDriverZeroStepsRunChecksInitInvariants")
	initChecked := 0
	Check(spyZeroRun, func(at *T) {
		m := newKVParityModel()
		s := newKVParitySUT()
		zeroFix.drv.Run(at, &m, s)
		verifyDriverTapeFraming(t, at.tape.Events, 0, 0, false, true)
		initChecked += len(s.invTrace)
	}, MustExhaust(5), WithEnv(nil))
	spyZeroRun.requirePass(t)
	if initChecked != 2 {
		t.Fatalf("WithSteps(0, 0) MustExhaust ran %d initial invariant checks, want 2", initChecked)
	}

	// 4. Concurrent -race sharing of immutable *Driver, *UnitOp, *InputOp, and copy-on-modify modifiers.
	sharedFix := buildKVParityFixture(WithSteps(1, 8))
	sharedPlanG := sharedFix.drv.GenPlan(newKVParityModel)
	var wg sync.WaitGroup
	for w := range 8 {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			// Concurrent copy-on-modify derivations on shared ops & driver must be 100% race-free.
			_ = sharedFix.openOp.Weight(uint32(worker + 1)).Pre(nil)
			_ = sharedFix.putOp.Weight(uint32(worker + 1)).Pre(nil).Format(nil)
			derivedDrv := WithInvariant(sharedFix.drv,
				func(m *kvParityModel) bool { return m.open },
				func(t *T, s *kvParitySUT, open bool) {
					if s.open != open {
						t.Fatalf("worker %d open mismatch", worker)
					}
				},
			)
			s1 := newSpyTB(nil, fmt.Sprintf("RaceDrvRun_%d", worker))
			Check(s1, derivedDrv.Property(newKVParityModel, func(*T) *kvParitySUT {
				return newKVParitySUT()
			}), WithChecks(10), WithSeed(uint64(1000+worker)), WithSwarm(), WithEnv(nil))
			if s1.Failed() {
				t.Errorf("worker %d Run failed: %s", worker, s1.joinedErrors())
			}

			s2 := newSpyTB(nil, fmt.Sprintf("RaceDrvPlan_%d", worker))
			Check(s2, func(at *T) {
				p := sharedPlanG.Draw(at, "p")
				sut := newKVParitySUT()
				p.Run(at, sut)
			}, WithChecks(10), WithSeed(uint64(2000+worker)), WithEnv(nil))
			if s2.Failed() {
				t.Errorf("worker %d GenPlan failed: %s", worker, s2.joinedErrors())
			}

			s3 := newSpyTB(nil, fmt.Sprintf("RaceDrvReplay_%d", worker))
			rm := newKVParityModel()
			rs := newKVParitySUT()
			sharedFix.drv.Replay(s3, &rm, rs, sharedFix.openOp.Call(), sharedFix.commitOp.Call())
			if s3.Failed() {
				t.Errorf("worker %d Replay failed: %s", worker, s3.joinedErrors())
			}
		}(w)
	}
	wg.Wait()

	// 5. Concurrent Plan.Run, Plan.CheckInit, Step.Exec, and Driver.Replay across child goroutines
	// sharing ONE active *assay.T inside a trial, followed by a post-join top-level Draw on the trial goroutine!
	spyConcActiveT := newSpyTB(t, "TestConcurrentPlanAndReplayOnSharedActiveT")
	Check(spyConcActiveT, func(at *T) {
		plans := make([]Plan[kvParityModel, *kvParitySUT], 4)
		for i := range plans {
			plans[i] = sharedPlanG.Draw(at, fmt.Sprintf("p%d", i))
		}
		var innerWG sync.WaitGroup
		for i := range 4 {
			innerWG.Add(1)
			go func(idx int) {
				defer innerWG.Done()
				sut1 := newKVParitySUT()
				plans[idx].Run(at, sut1)

				sut2 := newKVParitySUT()
				plans[idx].CheckInit(at, sut2)
				for _, st := range plans[idx].Steps() {
					st.Exec(at, sut2)
				}

				rm := newKVParityModel()
				rs := newKVParitySUT()
				sharedFix.drv.Replay(at, &rm, rs, sharedFix.openOp.Call(), sharedFix.commitOp.Call())
			}(i)
		}
		innerWG.Wait()
		// Post-join top-level Draw MUST see execGuardDepth == 0 (never lost decrements!).
		if tail := Range(7, 7).Draw(at, "post_join"); tail != 7 {
			at.Fatalf("got %d, want 7", tail)
		}
	}, WithChecks(10), WithSeed(777), WithEnv(nil))
	spyConcActiveT.requirePass(t)

	// 6. Concurrent multi-actor step attribution isolation law under randomized completion order
	// on a shared active *assay.T (slots 0..4 simultaneously active across 5 actors).
	for trialOrder := range 5 {
		const numActors = 5
		spMultiLaw := newSpyTB(t, "TestConcurrentMultiActorStepAttributionLaw")
		Check(spMultiLaw, func(at *T) {
			_ = Bool().Draw(at, "anchor")
			entered := make(chan struct{}, numActors)
			allReady := make(chan struct{})
			release := make([]chan struct{}, numActors)
			reported := make([]chan struct{}, numActors)
			exitGate := make([]chan struct{}, numActors)
			for i := range numActors {
				release[i] = make(chan struct{})
				reported[i] = make(chan struct{})
				exitGate[i] = make(chan struct{})
			}
			noopTick := Op("NoopTick", func(m *int) { *m++ }, func(*T, *int) {})
			actorOps := make([]*UnitOp[int, *int], numActors)
			regOps := make([]Operation[int, *int], 0, numActors+1)
			regOps = append(regOps, noopTick)
			for i := range numActors {
				idx := i
				opName := fmt.Sprintf("LawActor%d", idx)
				actorOps[i] = Op(opName, func(m *int) { *m++ }, func(et *T, _ *int) {
					entered <- struct{}{}
					<-allReady
					<-release[idx]
					et.Errorf("actor-tag-%d", idx)
					close(reported[idx])
					<-exitGate[idx]
				})
				regOps = append(regOps, actorOps[i])
			}
			actorDrv := NewDriver(regOps)
			var actorWG sync.WaitGroup
			for i := range numActors {
				actorWG.Add(1)
				go func(idx int) {
					defer actorWG.Done()
					calls := make([]Call[int, *int], idx+1)
					for k := range idx {
						calls[k] = noopTick.Call()
					}
					calls[idx] = actorOps[idx].Call()
					m, s := 0, 0
					actorDrv.Replay(at, &m, &s, calls...)
				}(i)
			}
			for range numActors {
				<-entered
			}
			close(allReady)
			for step := range numActors {
				who := (trialOrder + step*2) % numActors
				close(release[who])
				<-reported[who]
			}
			for step := range numActors {
				who := (trialOrder + step*3) % numActors
				close(exitGate[who])
			}
			actorWG.Wait()
		}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
		joined := spMultiLaw.requireFail(t, spyFailProperty)
		for i := range numActors {
			wantLine := fmt.Sprintf("[step #%d: LawActor%d()] actor-tag-%d", i, i, i)
			if !strings.Contains(joined, wantLine) {
				t.Fatalf("order=%d missing exact actor attribution %q in:\n%s", trialOrder, wantLine, joined)
			}
			for j := range numActors {
				if i == j {
					continue
				}
				cross := fmt.Sprintf("[step #%d: LawActor%d()] actor-tag-%d", j, j, i)
				if strings.Contains(joined, cross) {
					t.Fatalf("order=%d cross-actor attribution leak %q in:\n%s", trialOrder, cross, joined)
				}
			}
		}
	}
}

type lawFixedPkgImporter map[string]*types.Package

func (m lawFixedPkgImporter) Import(path string) (*types.Package, error) {
	pkg, ok := m[path]
	if !ok {
		return nil, fmt.Errorf("unexpected import %q", path)
	}
	return pkg, nil
}

func makeLawGoValueExprTypeChecker(t *testing.T) func(expr string) (types.Type, error) {
	t.Helper()
	mathPkg, err := importer.Default().Import("math")
	if err != nil {
		t.Fatalf("import math for law expression typecheck: %v", err)
	}
	imp := lawFixedPkgImporter{
		"math": mathPkg,
	}
	return func(expr string) (types.Type, error) {
		var b strings.Builder
		b.WriteString("package p\n")
		if strings.Contains(expr, "math.") {
			b.WriteString("import \"math\"\n")
		}
		if expr == "nil" {
			b.WriteString("var x any = nil\nvar _ = x\n")
		} else {
			b.WriteString("var x = ")
			b.WriteString(expr)
			b.WriteString("\nvar _ = x\n")
		}
		fset := token.NewFileSet()
		file, parseErr := parser.ParseFile(fset, "expr.go", b.String(), 0)
		if parseErr != nil {
			return nil, parseErr
		}
		conf := types.Config{Importer: imp}
		pkg, checkErr := conf.Check("p", fset, []*ast.File{file}, nil)
		if checkErr != nil {
			return nil, checkErr
		}
		return pkg.Scope().Lookup("x").Type(), nil
	}
}

func makeLawGoValueExprChecker(t *testing.T) func(expr string) error {
	t.Helper()
	tc := makeLawGoValueExprTypeChecker(t)
	return func(expr string) error {
		_, err := tc(expr)
		return err
	}
}

func reflectMatchesGoType(rt reflect.Type, gt types.Type) error {
	if rt == nil {
		return nil
	}
	gt = types.Default(gt)
	switch rt.Kind().String() {
	case "bool",
		"int", "int8", "int16", "int32", "int64",
		"uint", "uint8", "uint16", "uint32", "uint64", "uintptr",
		"float32", "float64",
		"complex64", "complex128",
		"string":
		bt, ok := gt.Underlying().(*types.Basic)
		if !ok {
			return fmt.Errorf("want basic %v, got %v", rt, gt)
		}
		same := rt.Name() == bt.Name() ||
			(rt.Name() == "uint8" && bt.Kind() == types.Uint8) ||
			(rt.Name() == "int32" && bt.Kind() == types.Int32)
		if !same {
			return fmt.Errorf("basic mismatch: reflect=%s go/types=%s", rt.Name(), bt.Name())
		}
		return nil
	case "slice":
		st, ok := gt.(*types.Slice)
		if !ok {
			return fmt.Errorf("want slice %v, got %v", rt, gt)
		}
		return reflectMatchesGoType(rt.Elem(), st.Elem())
	case "array":
		at, ok := gt.(*types.Array)
		if !ok || int(at.Len()) != rt.Len() {
			return fmt.Errorf("want array %v, got %v", rt, gt)
		}
		return reflectMatchesGoType(rt.Elem(), at.Elem())
	case "ptr":
		pt, ok := gt.(*types.Pointer)
		if !ok {
			return fmt.Errorf("want pointer %v, got %v", rt, gt)
		}
		return reflectMatchesGoType(rt.Elem(), pt.Elem())
	case "map":
		mt, ok := gt.(*types.Map)
		if !ok {
			return fmt.Errorf("want map %v, got %v", rt, gt)
		}
		if err := reflectMatchesGoType(rt.Key(), mt.Key()); err != nil {
			return err
		}
		return reflectMatchesGoType(rt.Elem(), mt.Elem())
	case "chan":
		ct, ok := gt.(*types.Chan)
		if !ok {
			return fmt.Errorf("want chan %v, got %v", rt, gt)
		}
		var wantDir types.ChanDir
		switch rt.ChanDir().String() {
		case "chan":
			wantDir = types.SendRecv
		case "chan<-":
			wantDir = types.SendOnly
		case "<-chan":
			wantDir = types.RecvOnly
		}
		if ct.Dir() != wantDir {
			return fmt.Errorf("chan dir mismatch: reflect=%v go/types=%v", rt, gt)
		}
		return reflectMatchesGoType(rt.Elem(), ct.Elem())
	case "func":
		ft, ok := gt.(*types.Signature)
		if !ok || ft.Variadic() != rt.IsVariadic() ||
			ft.Params().Len() != rt.NumIn() || ft.Results().Len() != rt.NumOut() {
			return fmt.Errorf("func signature mismatch: reflect=%v go/types=%v", rt, gt)
		}
		for i := range rt.NumIn() {
			if err := reflectMatchesGoType(rt.In(i), ft.Params().At(i).Type()); err != nil {
				return err
			}
		}
		for i := range rt.NumOut() {
			if err := reflectMatchesGoType(rt.Out(i), ft.Results().At(i).Type()); err != nil {
				return err
			}
		}
		return nil
	case "struct":
		st, ok := gt.(*types.Struct)
		if !ok || st.NumFields() != rt.NumField() {
			return fmt.Errorf("struct mismatch: reflect=%v go/types=%v", rt, gt)
		}
		for i := range rt.NumField() {
			rf := rt.Field(i)
			gf := st.Field(i)
			if gf.Name() != rf.Name || gf.Embedded() != rf.Anonymous || st.Tag(i) != string(rf.Tag) {
				return fmt.Errorf("struct field #%d mismatch: reflect=%+v go/types=(%s embedded=%v tag=%q)",
					i, rf, gf.Name(), gf.Embedded(), st.Tag(i))
			}
			if err := reflectMatchesGoType(rf.Type, gf.Type()); err != nil {
				return err
			}
		}
		return nil
	case "interface":
		it, ok := gt.Underlying().(*types.Interface)
		if !ok || it.NumMethods() != rt.NumMethod() {
			return fmt.Errorf("interface mismatch: reflect=%v go/types=%v", rt, gt)
		}
		for i := range rt.NumMethod() {
			rm := rt.Method(i)
			var gm *types.Func
			for j := range it.NumMethods() {
				if it.Method(j).Name() == rm.Name {
					gm = it.Method(j)
					break
				}
			}
			if gm == nil {
				return fmt.Errorf("interface missing method %s in %v", rm.Name, gt)
			}
			if err := reflectMatchesGoType(rm.Type, gm.Type()); err != nil {
				return err
			}
		}
		return nil
	default:
		return fmt.Errorf("unsupported reflect kind %v", rt.Kind().String())
	}
}

func genLawBuiltinExprValue() *Gen[any] {
	var nilFnSlice []func()
	leaves := []any{
		([]func())(nil),
		([]func() func())(nil),
		([]func() *func())(nil),
		([]<-chan func())(nil),
		([]chan<- func())(nil),
		([]chan func())(nil),
		([]chan (<-chan func()))(nil),
		([]func() int)(nil),
		([]func() (int, string))(nil),
		(map[string]func())(nil),
		(map[int][]func() func())(nil),
		(map[string]func() bool)(nil),
		[]func(){nil},
		map[string]func(){"k": nil},
		[2]func(){nil, nil},
		float32(math.NaN()),
		complex(math.NaN(), math.Inf(-1)),
		([]func() chan (<-chan func()))(nil),
		([]func(any) chan (<-chan []byte))(nil),
		struct{ Ch chan (<-chan int) }{},
		&struct{ Ch chan (<-chan int) }{},
		(func(int, ...chan (<-chan string)) (bool, error))(nil),
		(func(any, ...chan (<-chan []byte)) ([]byte, error))(nil),
		struct {
			int
			A  any
			B  []byte
			Ch chan (<-chan int) `json:"ch"`
		}{int: 7},
		([]interface {
			Marker(any) []byte
			Recv() chan (<-chan int)
		})(nil),
		&nilFnSlice,
	}
	baseAnyGen := OneOf(
		Sample(leaves...),
		Map(Range(-100, 100), func(v int) any {
			return &v
		}),
		Map(Range(-10, 10), func(a int) any {
			return struct {
				A int
				F []func()
				M map[string]func()
			}{
				A: a,
				F: ([]func())(nil),
				M: (map[string]func())(nil),
			}
		}),
		Map(Range(-5, 5), func(emb int) any {
			return struct {
				int
				A  any
				B  []byte
				Ch chan (<-chan int) `json:"ch"`
			}{int: emb}
		}),
		Map(Bool(), func(nonNil bool) any {
			if nonNil {
				return []interface {
					Marker(any) []byte
					Recv() chan (<-chan int)
				}{nil}
			}
			return ([]interface {
				Marker(any) []byte
				Recv() chan (<-chan int)
			})(nil)
		}),
		Map(Bool(), func(v bool) any {
			if v {
				return (func(any, ...chan (<-chan []byte)) ([]byte, error))(nil)
			}
			return ([]func() chan (<-chan func()))(nil)
		}),
	)
	return Recursive(
		baseAnyGen,
		func(self *Gen[any]) *Gen[any] {
			return OneOf(
				Map(Slice(self, 0, 2), func(sl []any) any {
					return sl
				}),
				Map(self, func(mv any) any {
					return map[string]any{"v": mv}
				}),
			)
		},
		WithMaxDepth(3),
	)
}

type lawASTNode struct {
	Tag      string
	Count    *int
	Left     *lawASTNode
	Right    *lawASTNode
	Children []*lawASTNode
	Meta     map[string]*int
	OptSlice *[]string
	OptMap   *map[string]int
	AnyPtr   *any
	VoidFns  []func()
	FnMap    map[string]func()
}

func cloneLawASTNode(n *lawASTNode) *lawASTNode {
	if n == nil {
		return nil
	}
	cp := &lawASTNode{Tag: n.Tag}
	if n.Count != nil {
		v := *n.Count
		cp.Count = &v
	}
	cp.Left = cloneLawASTNode(n.Left)
	cp.Right = cloneLawASTNode(n.Right)
	if n.Children != nil {
		cp.Children = make([]*lawASTNode, len(n.Children))
		for i, ch := range n.Children {
			cp.Children[i] = cloneLawASTNode(ch)
		}
	}
	if n.Meta != nil {
		cp.Meta = make(map[string]*int, len(n.Meta))
		keys := make([]string, 0, len(n.Meta))
		for k := range n.Meta {
			keys = append(keys, k)
		}
		slices.Reverse(keys)
		for _, k := range keys {
			p := n.Meta[k]
			if p != nil {
				v := *p
				cp.Meta[k] = &v
			} else {
				cp.Meta[k] = nil
			}
		}
	}
	if n.OptSlice != nil {
		var sl []string
		if *n.OptSlice != nil {
			sl = slices.Clone(*n.OptSlice)
		}
		cp.OptSlice = &sl
	}
	if n.OptMap != nil {
		var mp map[string]int
		if *n.OptMap != nil {
			mp = make(map[string]int, len(*n.OptMap))
			for k, v := range *n.OptMap {
				mp[k] = v
			}
		}
		cp.OptMap = &mp
	}
	if n.AnyPtr != nil {
		v := *n.AnyPtr
		cp.AnyPtr = &v
	}
	if n.VoidFns != nil {
		cp.VoidFns = slices.Clone(n.VoidFns)
	}
	if n.FnMap != nil {
		cp.FnMap = make(map[string]func(), len(n.FnMap))
		for k, v := range n.FnMap {
			cp.FnMap[k] = v
		}
	}
	return cp
}

func genLawASTNode() *Gen[*lawASTNode] {
	return Recursive(
		Just((*lawASTNode)(nil)),
		func(self *Gen[*lawASTNode]) *Gen[*lawASTNode] {
			return Custom(func(at *T) *lawASTNode {
				n := &lawASTNode{
					Tag: String(0, 6, AdversarialUTF8()).Draw(at, "tag"),
				}
				if Bool().Draw(at, "has_count") {
					c := Range(-50, 50).Draw(at, "cnt")
					n.Count = &c
				}
				n.Left = self.Draw(at, "l")
				n.Right = self.Draw(at, "r")
				if Bool().Draw(at, "has_children") {
					n.Children = Slice(self, 0, 2).Draw(at, "ch")
				}
				if Bool().Draw(at, "has_meta") {
					raw := MapOf(String(1, 3, ASCII()), Range(0, 20), 0, 3).Draw(at, "meta")
					n.Meta = make(map[string]*int, len(raw))
					for k, v := range raw {
						if v%3 == 0 {
							n.Meta[k] = nil
						} else {
							vv := v
							n.Meta[k] = &vv
						}
					}
				}
				switch Range(0, 2).Draw(at, "opt_sl") {
				case 1:
					var nilSl []string
					n.OptSlice = &nilSl
				case 2:
					nonNilSl := []string{"a"}
					n.OptSlice = &nonNilSl
				}
				switch Range(0, 2).Draw(at, "opt_mp") {
				case 1:
					var nilMp map[string]int
					n.OptMap = &nilMp
				case 2:
					nonNilMp := map[string]int{"k": 1}
					n.OptMap = &nonNilMp
				}
				switch Range(0, 2).Draw(at, "any_ptr") {
				case 1:
					var a any
					n.AnyPtr = &a
				case 2:
					var a any = ([]func())(nil)
					n.AnyPtr = &a
				}
				if Bool().Draw(at, "non_nil_void_fns") {
					n.VoidFns = []func(){nil}
				}
				if Bool().Draw(at, "non_nil_fn_map") {
					n.FnMap = map[string]func(){"fn": nil}
				}
				return n
			})
		},
		WithMaxDepth(4),
	)
}

func TestFormatValueAndDriverOpsReachedInvarianceLaws(t *testing.T) {
	// 1. FormatValue heap-address independence, map-seed determinism (including colliding pointer
	//    and NaN map keys), UTF-8 truncation totality, and Go 1.25 go/types value-expression laws.
	checkGoValueExprType := makeLawGoValueExprTypeChecker(t)
	checkGoValueExpr := makeLawGoValueExprChecker(t)
	if err := checkGoValueExpr("[]func()(nil)"); err == nil {
		t.Fatalf("checkGoValueExpr unexpectedly accepted ambiguous type literal []func()(nil)")
	}
	if err := checkGoValueExpr("map[string]func()(nil)"); err == nil {
		t.Fatalf("checkGoValueExpr unexpectedly accepted ambiguous type literal map[string]func()(nil)")
	}
	if err := checkGoValueExpr("[]func() chan <-chan func()(nil)"); err == nil {
		t.Fatalf("checkGoValueExpr unexpectedly accepted unparenthesized nested recv chan in func return")
	}
	if err := checkGoValueExpr("struct { Ch chan <-chan int }{Ch: (chan (<-chan int))(nil)}"); err == nil {
		t.Fatalf("checkGoValueExpr unexpectedly accepted unparenthesized nested recv chan in struct field")
	}
	if badIfaceTyp, err := checkGoValueExprType("[]interface { Marker()\x3b Recv() chan <-chan int }(nil)"); err != nil {
		t.Fatalf("unexpected parse error on unparenthesized send-chan interface control: %v", err)
	} else if reflectMatchesGoType(reflect.TypeFor[[]interface {
		Marker()
		Recv() chan (<-chan int)
	}](), badIfaceTyp) == nil {
		t.Fatalf("reflectMatchesGoType failed to distinguish chan (<-chan int) from chan<- chan int")
	}

	astGen := genLawASTNode()
	builtinExprGen := genLawBuiltinExprValue()
	spyFmtLaw := newSpyTB(t, "TestFormatValueUniversalLaws")
	Check(spyFmtLaw, func(at *T) {
		ast1 := astGen.Draw(at, "ast")
		ast2 := cloneLawASTNode(ast1)
		if ast1 != nil && ast1 == ast2 {
			at.Fatalf("cloneLawASTNode aliased root pointer")
		}
		s1 := FormatValue(ast1)
		s2 := FormatValue(ast2)
		if s1 != s2 {
			at.Fatalf("FormatValue heap-address dependence:\ns1=%s\ns2=%s", s1, s2)
		}
		if !utf8.ValidString(s1) {
			at.Fatalf("FormatValue emitted invalid UTF-8: %q", s1)
		}
		if !strings.HasSuffix(s1, "...") {
			if _, err := parser.ParseExpr(s1); err != nil {
				at.Fatalf("FormatValue AST output is not a valid Go expression: %v\nexpr=%s", err, s1)
			}
		}

		bv := builtinExprGen.Draw(at, "builtin")
		bs := FormatValue(bv)
		if !utf8.ValidString(bs) {
			at.Fatalf("FormatValue builtin output emitted invalid UTF-8: %q", bs)
		}
		if strings.Contains(bs, "interface {}") || strings.Contains(bs, "[]uint8") {
			at.Fatalf("FormatValue builtin output emitted non-canonical Go 1.25 type spelling: %s", bs)
		}
		if !strings.HasSuffix(bs, "...") {
			gotType, err := checkGoValueExprType(bs)
			if err != nil {
				at.Fatalf("FormatValue builtin output is not a valid typed Go value expression: %v\nexpr=%s", err, bs)
			}
			if err := reflectMatchesGoType(reflect.TypeOf(bv), gotType); err != nil {
				at.Fatalf("FormatValue builtin output changed Go type: %v\nexpr=%s", err, bs)
			}
		}
	}, WithChecks(80), WithShrinkTrials(0), WithSeed(202605), WithEnv(nil))
	spyFmtLaw.requirePass(t)

	// Colliding pointer-keyed maps and multi-NaN-keyed maps MUST format deterministically
	// across fresh allocations and distinct map insertion orders.
	for round := range 20 {
		k1 := &lawASTNode{Tag: "same"}
		k2 := &lawASTNode{Tag: "same"}
		mA := map[*lawASTNode]string{k1: "alpha", k2: "beta"}
		mB := map[*lawASTNode]string{k2: "beta", k1: "alpha"}
		if gotA, gotB := FormatValue(mA), FormatValue(mB); gotA != gotB {
			t.Fatalf("round %d pointer-key map non-determinism:\nA=%s\nB=%s", round, gotA, gotB)
		} else if _, err := parser.ParseExpr(gotA); err != nil {
			t.Fatalf("pointer-key map output failed ParseExpr: %v\n%s", err, gotA)
		}

		nanMap := make(map[float64]string, 2)
		nanMap[math.NaN()] = "second"
		nanMap[math.NaN()] = "first"
		wantNaN := `map[float64]string{math.NaN(): "first", math.NaN(): "second"}`
		if gotNaN := FormatValue(nanMap); gotNaN != wantNaN {
			t.Fatalf("round %d NaN-key map = %s, want %s", round, gotNaN, wantNaN)
		}
	}

	// Call.GoString() and multi-line OnFailure drv.Replay(...) MUST parse via go/parser.ParseExpr
	// even when InputOp.Format returns arbitrary non-Go multiline prose.
	proseOp := OpIn("Send",
		func(*int) *Gen[*lawASTNode] { return Just(&lawASTNode{Tag: "req"}) },
		func(m *int, _ *lawASTNode) { *m++ },
		func(et *T, _ *int, _ *lawASTNode) { et.Error("boom") },
	).Format(func(n *lawASTNode) string {
		return "custom prose: tag=" + n.Tag + "\r\nsecond line\nthird"
	})
	if callExpr := proseOp.Call(&lawASTNode{Tag: "req"}).GoString(); callExpr == "" {
		t.Fatalf("empty Call.GoString()")
	} else if _, err := parser.ParseExpr(callExpr); err != nil {
		t.Fatalf("Call.GoString() failed ParseExpr: %v\n%s", err, callExpr)
	}
	proseDrv := NewDriver([]Operation[int, *int]{proseOp}, WithSteps(2, 2))
	var capturedOnFail string
	spyProse := newSpyTB(t, "TestReplaySnippetParseExprLaw")
	Check(spyProse, func(at *T) {
		m, s := 0, 0
		proseDrv.Run(at, &m, &s)
		at.OnFailure(func() string { return "END_MARKER" })
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	msgProse := spyProse.requireFail(t, spyFailProperty, "drv.Replay(t, &m, s,")
	if start := strings.Index(msgProse, "drv.Replay(t, &m, s,"); start >= 0 {
		sub := msgProse[start:]
		if end := strings.Index(sub, "\n  on-failure:"); end > 0 {
			capturedOnFail = sub[:end]
		}
	}
	if capturedOnFail == "" {
		t.Fatalf("failed to extract drv.Replay snippet from:\n%s", msgProse)
	}
	if _, err := parser.ParseExpr(capturedOnFail); err != nil {
		t.Fatalf("multi-line drv.Replay(...) failed ParseExpr: %v\n%s", err, capturedOnFail)
	}

	// 2. WithRequireOpsReached mode-invariance law across MustExhaust, AssertShrinks,
	//    MakeFuzz, shrinking, flaky-replay, and ASSAY_REPLAY (using near-MaxUint32 weights
	//    where 32x saturation would alter arm selection if leaked outside Check AUTO mode).
	buildInvDrv := func(req bool) *Driver[int, *[]int] {
		opLo := Op("Lo", func(m *int) { *m += 1 }, func(_ *T, s *[]int) { *s = append(*s, 1) }).
			Weight(math.MaxUint32 / 16)
		opHi := Op("Hi", func(m *int) { *m += 10 }, func(_ *T, s *[]int) { *s = append(*s, 10) }).
			Weight(math.MaxUint32)
		opts := []DriverOption{WithSteps(3, 4)}
		if req {
			opts = append(opts, WithRequireOpsReached())
		}
		return NewDriver([]Operation[int, *[]int]{opLo, opHi}, opts...)
	}
	drvPlain := buildInvDrv(false)
	drvReq := buildInvDrv(true)

	// (a) MustExhaust exact trajectory parity.
	collectExhaust := func(d *Driver[int, *[]int]) [][]int {
		var out [][]int
		sp := newSpyTB(t, "TestOpsReachedMustExhaustInvariance")
		Check(sp, func(at *T) {
			var m int
			var tr []int
			d.Run(at, &m, &tr)
			out = append(out, tr)
		}, MustExhaust(40), WithEnv(nil))
		sp.requirePass(t)
		return out
	}
	if !reflect.DeepEqual(collectExhaust(drvPlain), collectExhaust(drvReq)) {
		t.Fatalf("WithRequireOpsReached altered MustExhaust trajectory")
	}

	// (b) AssertShrinks exact search trajectory, witness, and shrink-trial parity.
	type gatedPlan struct {
		gate int
		plan Plan[int, *[]int]
	}
	runAS := func(d *Driver[int, *[]int], seed uint64) ([]string, string, string) {
		sp := newSpyTB(t, "TestOpsReachedAssertShrinksInvariance")
		var seenPlans []string
		var finalStr string
		planG := d.GenPlan(func() int { return 0 })
		pairG := Custom(func(at *T) gatedPlan {
			g := Range(0, 9, Uniform()).Draw(at, "g")
			p := planG.Draw(at, "p")
			return gatedPlan{gate: g, plan: p}
		})
		AssertShrinks(sp,
			pairG,
			func(gp gatedPlan) bool {
				seenPlans = append(seenPlans, gp.plan.String())
				steps := gp.plan.Steps()
				return gp.gate >= 7 && len(steps) >= 3 && steps[len(steps)-1].Name() == "Hi"
			},
			func(gp gatedPlan) bool {
				steps := gp.plan.Steps()
				ok := gp.gate == 7 && len(steps) == 3 &&
					steps[0].Name() == "Lo" && steps[1].Name() == "Lo" && steps[2].Name() == "Hi"
				if ok {
					finalStr = gp.plan.String()
				}
				return ok
			},
			WithChecks(11), WithSeed(seed), mapEnv(map[string]string{"ASSAY_VERBOSE": "1"}),
		)
		sp.requirePass(t)
		return seenPlans, finalStr, sp.joinedLogs()
	}
	for seed := uint64(1); seed <= 6; seed++ {
		asPlainSeen, asPlainStr, asPlainLog := runAS(drvPlain, seed)
		asReqSeen, asReqStr, asReqLog := runAS(drvReq, seed)
		if !slices.Equal(asPlainSeen, asReqSeen) || asPlainStr != asReqStr || asPlainLog != asReqLog {
			t.Fatalf("seed=%d WithRequireOpsReached altered AssertShrinks: plain=(%v,%q) req=(%v,%q)",
				seed, asPlainSeen, asPlainStr, asReqSeen, asReqStr)
		}
	}

	// (c) MakeFuzz exact trajectory parity across arbitrary seeds.
	for _, seed := range [][]byte{nil, {0}, {1, 2, 3, 4}, {0xff, 0x80, 0x01, 0x7f, 0x02}} {
		var trPlain, trReq []int
		spP := newSpyTB(t, "FuzzPlain")
		spR := newSpyTB(t, "FuzzReq")
		runMakeFuzzTarget(spP, func(at *T) { var m int; drvPlain.Run(at, &m, &trPlain) }, seed)
		runMakeFuzzTarget(spR, func(at *T) { var m int; drvReq.Run(at, &m, &trReq) }, seed)
		spP.requirePass(t)
		spR.requirePass(t)
		if !slices.Equal(trPlain, trReq) {
			t.Fatalf("WithRequireOpsReached altered MakeFuzz on seed %x: plain=%v req=%v", seed, trPlain, trReq)
		}
	}

	// (d) Shrinking, flaky-replay, and cross-driver ASSAY_REPLAY parity.
	spyFailReq := newSpyTB(t, "TestOpsReachedReplayCrossParity")
	Check(spyFailReq, func(at *T) {
		var m int
		var tr []int
		drvReq.Run(at, &m, &tr)
		if m >= 11 {
			at.Fatalf("sum=%d", m)
		}
	}, WithChecks(30), WithSeed(19), WithEnv(nil))
	failOut := spyFailReq.requireFail(t, spyFailProperty, "sum=12")
	tok, ok := extractReplayToken(failOut)
	if !ok {
		t.Fatalf("missing ASSAY_REPLAY token: %s", failOut)
	}
	for _, d := range []*Driver[int, *[]int]{drvReq, drvPlain} {
		spRep := newSpyTB(t, "TestOpsReachedReplayCrossParity")
		Check(spRep, func(at *T) {
			var m int
			var tr []int
			d.Run(at, &m, &tr)
			if m >= 11 {
				at.Fatalf("sum=%d", m)
			}
		}, mapEnv(map[string]string{"ASSAY_REPLAY": tok}))
		spRep.requireFail(t, spyFailProperty, "sum=12")
	}

	// (e) 20-operation (> 12 binary-search choice threshold) shrinking-invariance law:
	//     Trial 1 reaches Op00 and Trial 2 fails on opIdx >= 7 from initial witness Op18,
	//     verifying exact minimized counterexample (Op07) and exact Stats.ShrinkTrials
	//     under both tight (5) and default (2000) shrink budgets.
	build20OpShrinkDrv := func(req bool) *Driver[int, *int] {
		ops := make([]Operation[int, *int], 0, 20)
		for i := range 20 {
			idx := i
			name := fmt.Sprintf("Op%02d", idx)
			ops = append(ops, Op(name, func(m *int) { *m = idx }, func(et *T, s *int) {
				*s = idx
				if idx >= 7 {
					et.Fatalf("hit-op-%02d", idx)
				}
			}))
		}
		opts := []DriverOption{WithSteps(1, 1)}
		if req {
			opts = append(opts, WithRequireOpsReached())
		}
		return NewDriver(ops, opts...)
	}
	// (e) 20-operation (> 12 binary-search choice threshold) shrinking-invariance law:
	//     On seed=15 with WithChecks(4), Trial 1 reaches Op00 and Trial 2 fails on opIdx >= 7
	//     from initial witness Op18, verifying exact minimized counterexample (Op07) and exact
	//     Stats.ShrinkTrials under both tight (6) and default (2000) shrink budgets.
	const witnessSeed20 = 15
	for _, isReq := range []bool{false, true} {
		dProbe := build20OpShrinkDrv(isReq)
		var seen []int
		spProbe := newSpyTB(t, "Verify20OpWitnessSeed")
		Check(spProbe, func(at *T) {
			m, s := -1, -1
			at.Cleanup(func() { seen = append(seen, m) })
			dProbe.Run(at, &m, &s)
		}, WithChecks(4), WithShrinkTrials(0), WithSeed(witnessSeed20), WithEnv(nil))
		if len(seen) < 2 || seen[0] != 0 || seen[1] != 18 {
			t.Fatalf("isReq=%v seed=%d initial trials = %v, want [0, 18, ...]", isReq, witnessSeed20, seen)
		}
	}
	for _, shrinkBudget := range []int{6, 2000} {
		dPlain20 := build20OpShrinkDrv(false)
		dReq20 := build20OpShrinkDrv(true)
		spPlain20 := newSpyTB(t, "Test20OpShrinkInvariance")
		spReq20 := newSpyTB(t, "Test20OpShrinkInvariance")
		stPlain20 := Check(spPlain20, func(at *T) {
			m, s := 0, 0
			dPlain20.Run(at, &m, &s)
		}, WithChecks(4), WithShrinkTrials(shrinkBudget), WithSeed(witnessSeed20), WithEnv(nil))
		stReq20 := Check(spReq20, func(at *T) {
			m, s := 0, 0
			dReq20.Run(at, &m, &s)
		}, WithChecks(4), WithShrinkTrials(shrinkBudget), WithSeed(witnessSeed20), WithEnv(nil))

		outPlain20 := spPlain20.requireFail(t, spyFailProperty, "[step #0: Op07()] hit-op-07")
		outReq20 := spReq20.requireFail(t, spyFailProperty, "[step #0: Op07()] hit-op-07")
		if stPlain20.ShrinkTrials != stReq20.ShrinkTrials {
			t.Fatalf("budget=%d WithRequireOpsReached altered ShrinkTrials: plain=%d req=%d\nplain:\n%s\nreq:\n%s",
				shrinkBudget, stPlain20.ShrinkTrials, stReq20.ShrinkTrials, outPlain20, outReq20)
		}
	}
}

func TestRecursiveMultiLeafBaseAndRoseTreeExhaustionAndLiftingLaws(t *testing.T) {
	// 1. Multi-leaf OneOf base with step = OneOf(unary(self), binary(self, self)) reaches
	//    every leaf and 1-level container at WithMaxDepth(1) (exact MustExhaust cardinality
	//    3 + 3 + 9 = 15, zero 2-level containers) and reaches 2-level nested containers at
	//    WithMaxDepth(2) (exact MustExhaust cardinality 3 + 15 + 15*15 = 243, zero 3-level
	//    containers), while choosing unary vs binary fairly in step.
	base3 := OneOf(Just("A"), Just("B"), Just("C"))
	stepExpr := func(self *Gen[string]) *Gen[string] {
		return OneOf(
			Map(self, func(x string) string { return "u(" + x + ")" }),
			Custom(func(at *T) string {
				l := self.Draw(at, "l")
				r := self.Draw(at, "r")
				return "b(" + l + "," + r + ")"
			}),
		)
	}
	exprContainerDepth := func(s string) int {
		cur, best := 0, 0
		for i := range len(s) {
			switch s[i] {
			case '(':
				cur++
				best = max(best, cur)
			case ')':
				cur--
			}
		}
		return best
	}

	recDepth1 := Recursive(base3, stepExpr, WithMaxDepth(1))
	seenDepth1 := make(map[string]bool, 15)
	spyExh1 := newSpyTB(t, "TestRecursiveMultiLeafDepth1Exhaust")
	stExh1 := Check(spyExh1, func(at *T) {
		v := recDepth1.Draw(at, "e1")
		if d := exprContainerDepth(v); d > 1 {
			at.Fatalf("WithMaxDepth(1) produced %d-level container %q", d, v)
		}
		seenDepth1[v] = true
	}, MustExhaust(15), WithEnv(nil))
	spyExh1.requirePass(t)
	if stExh1.Checks != 15 || !stExh1.Exhausted || len(seenDepth1) != 15 ||
		!seenDepth1["A"] || !seenDepth1["B"] || !seenDepth1["C"] ||
		!seenDepth1["u(C)"] || !seenDepth1["b(C,B)"] {
		t.Fatalf("WithMaxDepth(1) multi-leaf base+step failed exact 15 exhaustion: stats=%+v len=%d seen=%v",
			stExh1, len(seenDepth1), seenDepth1)
	}

	recDepth2 := Recursive(base3, stepExpr, WithMaxDepth(2))
	seenDepth2 := make(map[string]bool, 243)
	spyExh2 := newSpyTB(t, "TestRecursiveMultiLeafDepth2Exhaust")
	stExh2 := Check(spyExh2, func(at *T) {
		v := recDepth2.Draw(at, "e2")
		if d := exprContainerDepth(v); d > 2 {
			at.Fatalf("WithMaxDepth(2) produced %d-level container %q", d, v)
		}
		seenDepth2[v] = true
	}, MustExhaust(243), WithEnv(nil))
	spyExh2.requirePass(t)
	if stExh2.Checks != 243 || !stExh2.Exhausted || len(seenDepth2) != 243 ||
		!seenDepth2["C"] || !seenDepth2["u(u(C))"] || !seenDepth2["b(u(A),b(B,C))"] {
		t.Fatalf("WithMaxDepth(2) multi-leaf base+step failed exact 243 exhaustion: stats=%+v len=%d",
			stExh2, len(seenDepth2))
	}

	// Verify step's inner OneOf(unary, binary) is not recursion-biased toward arm 0 even deep inside WithMaxDepth(6).
	recDepth6 := Recursive(base3, stepExpr, WithMaxDepth(6))
	unaryRoots, binaryRoots := 0, 0
	spyFairStep := newSpyTB(t, "TestRecursiveStepInnerOneOfFairness")
	Check(spyFairStep, func(at *T) {
		s := recDepth6.Draw(at, "e6")
		switch {
		case strings.HasPrefix(s, "u("):
			unaryRoots++
		case strings.HasPrefix(s, "b("):
			binaryRoots++
		}
	}, WithChecks(300), WithSeed(19), WithEnv(nil))
	spyFairStep.requirePass(t)
	if unaryRoots < 40 || binaryRoots < 40 {
		t.Fatalf("step inner OneOf(unary, binary) skewed: unary=%d binary=%d", unaryRoots, binaryRoots)
	}

	// 2. Rose tree whose step uses Slice(self, 1, 3) with zero outer OneOf in step terminates
	//    deterministically after 3 container expansions (4 tree node levels) at WithMaxDepth(3)
	//    and shrinks via Tier-1 GenID subtree lifting to root leaf.
	type roseNode struct {
		Leaf     int
		Children []roseNode
	}
	var roseContainerDepth func(r roseNode) int
	roseContainerDepth = func(r roseNode) int {
		best := 0
		for _, ch := range r.Children {
			best = max(best, 1+roseContainerDepth(ch))
		}
		return best
	}
	var roseMaxLeaf func(r roseNode) int
	roseMaxLeaf = func(r roseNode) int {
		best := r.Leaf
		for _, ch := range r.Children {
			best = max(best, roseMaxLeaf(ch))
		}
		return best
	}
	roseGen := Recursive(
		Map(Range(0, 20), func(v int) roseNode { return roseNode{Leaf: v} }),
		func(self *Gen[roseNode]) *Gen[roseNode] {
			return Map(Slice(self, 1, 3), func(ch []roseNode) roseNode {
				return roseNode{Children: ch}
			})
		},
		WithMaxDepth(3),
	)
	maxObservedRoseExpansions := 0
	spyRoseTerm := newSpyTB(t, "TestRoseTreeSliceSelfTerminatesAtMaxDepth3")
	Check(spyRoseTerm, func(at *T) {
		r := roseGen.Draw(at, "rose")
		d := roseContainerDepth(r)
		if d > 3 {
			at.Fatalf("rose tree exceeded WithMaxDepth(3) container expansions: expansions=%d tree=%+v", d, r)
		}
		maxObservedRoseExpansions = max(maxObservedRoseExpansions, d)
	}, WithChecks(80), WithSeed(7), WithEnv(nil))
	spyRoseTerm.requirePass(t)
	if maxObservedRoseExpansions != 3 {
		t.Fatalf("rose tree never reached 3 container expansions: max=%d", maxObservedRoseExpansions)
	}

	spyRoseLift := newSpyTB(t, "TestRoseTreeSubtreeLiftingShrink")
	AssertShrinks(spyRoseLift,
		roseGen,
		func(r roseNode) bool { return roseMaxLeaf(r) >= 9 },
		func(r roseNode) bool { return len(r.Children) == 0 && r.Leaf == 9 },
		WithChecks(80), WithSeed(11), WithEnv(nil),
	)
	spyRoseLift.requirePass(t)

	// 3. Enclosing Deferred(WithMaxDepth(2)) branch ceiling (effMaxDepth = 3 frames) remains
	//    enforced inside an inner Recursive's base generator when suspendRecOwnBranchCeiling
	//    restores the parent ceiling: at d=2 base reaches both "leaf" and "M(done)", while at
	//    d=3 inside "R(...)" base is clamped by the enclosing ceiling to "R(leaf)" and never
	//    enters mutualOuter at d=4.
	var mutualOuter *Gen[string]
	mutualOuter = Deferred(func() *Gen[string] {
		innerRec := Recursive(
			OneOf(Just("leaf"), Map(mutualOuter, func(s string) string { return "M(" + s + ")" })),
			func(self *Gen[string]) *Gen[string] {
				return Map(self, func(s string) string { return "R(" + s + ")" })
			},
			WithMaxDepth(5),
		)
		return OneOf(Just("done"), innerRec)
	}, WithMaxDepth(2))
	seenEnclosing := make(map[string]bool, 4)
	spyEnclosingCeil := newSpyTB(t, "TestEnclosingDeferredBranchCeilingPreservedInRecursiveBase")
	stEnclosing := Check(spyEnclosingCeil, func(at *T) {
		v := mutualOuter.Draw(at, "mut")
		if strings.HasPrefix(v, "R(M(") {
			at.Fatalf("inner Recursive base escaped enclosing Deferred WithMaxDepth(2) at d=4: %q", v)
		}
		seenEnclosing[v] = true
	}, MustExhaust(4), WithEnv(nil))
	spyEnclosingCeil.requirePass(t)
	if stEnclosing.Checks != 4 || !stEnclosing.Exhausted ||
		!seenEnclosing["done"] || !seenEnclosing["leaf"] || !seenEnclosing["M(done)"] || !seenEnclosing["R(leaf)"] {
		t.Fatalf("enclosing Deferred(2) -> Recursive(5) exhausted %d cases (%v), want exact 4",
			stEnclosing.Checks, seenEnclosing)
	}
}
