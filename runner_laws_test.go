package assay

import (
	"bytes"
	"context"
	"math"
	"os"
	"regexp"
	"runtime"
	"slices"
	"sync"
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
	multiGen := testBranchGen([]uint32{1, 2}, []*Gen[int]{
		Custom(func(at *T) int {
			_ = testBoolGen(0.5).draw(at)
			_ = testUintGen(0, 50).draw(at)
			_ = testFloat32Gen(0, lo32, hi32, choicetree.DistBiased).draw(at)
			_ = testFloat64Gen(0, lo64, hi64, choicetree.DistBiased).draw(at)
			_ = testBytesGen(1, 3, &abB).draw(at)
			_ = testRunesGen(1, 3, &abR).draw(at)
			_ = testRuneGen(&abR).draw(at)
			_ = testSliceIntGen(2, 2, testIntGen(0, 5, 0)).draw(at) // fixed minLen == maxLen
			xs := testSliceIntGen(1, 4, testIntGen(0, 20, 0)).draw(at)
			return len(xs)
		}),
		Custom(func(at *T) int {
			u := testUintGen(10, 60).draw(at)
			_ = testFloat32Gen(0, lo32, hi32, choicetree.DistBiased).draw(at)
			_ = testFloat64Gen(0, lo64, hi64, choicetree.DistBiased).draw(at)
			_ = testBytesGen(1, 4, &abB).draw(at)
			_ = testRunesGen(1, 4, &abR).draw(at)
			_ = testRuneGen(&abR).draw(at)
			_ = testBoolGen(0.5).draw(at)
			xs := testSliceIntGen(1, 4, testIntGen(0, 20, 0)).draw(at)
			return int(u) + len(xs)
		}),
	})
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
		arm := fd.chooseChoice([]uint32{0, 2, 0, 5})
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

	// Exact decoupled-length tail-skip boundary and OOM-preventing clamp (REQ-run-makefuzz):
	// For [minLen=2, maxLen=10], span=8 -> lenWidth=1 -> minLen+lenWidth = 3.
	// At tail-head == 3, chooseLen MUST skip the tail draw (preserving tail == 3) and yield 2;
	// at tail-head == 4 with tail byte 1, chooseLen consumes 1 tail byte (tail == 3) and yields min(2+1, 3) == 3.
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
	if newFuzzDecoder([]byte{0}).chooseBool(0.5) || !newFuzzDecoder([]byte{1}).chooseBool(0.5) {
		t.Fatalf("chooseBool tail LSB parity failed")
	}
	sparseW := []uint32{0, 2, 0, 5}
	if newFuzzDecoder([]byte{0}).chooseChoice(sparseW) != 1 || newFuzzDecoder([]byte{1}).chooseChoice(sparseW) != 3 {
		t.Fatalf("chooseChoice positive-arm indexing failed")
	}
	if gotVerbatim := newFuzzDecoder([]byte{'a', 'f'}).chooseBytes(2, 2, asciiB); string(gotVerbatim) != "af" {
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
	// Recursive SpanRecursive grammar in modeMakeFuzz with all-1 tail bytes MUST force termination at exact depth 16!
	var fuzzRecDepth int
	runMakeFuzzTarget(newSpyTB(t, "FuzzRecForce16"), func(at *T) {
		var recF *Gen[int]
		recF = Custom(func(inner *T) int {
			inner.pushSpan(ir.SpanRecursive, "RF", shrink.RecursiveMeta(1))
			arm := inner.chooseChoice([]uint32{1, 1}, nil, true)
			inner.pushSpan(ir.SpanBranch, itoaArm(arm), shrink.EventMeta{})
			d := 1
			if arm == 1 {
				d = 1 + recF.draw(inner)
			}
			inner.popSpan()
			inner.popSpan()
			return d
		})
		fuzzRecDepth = recF.Draw(at, "rf")
	}, bytes.Repeat([]byte{0x01}, 32))
	if fuzzRecDepth != 16 {
		t.Fatalf("modeMakeFuzz recursion forcing depth = %d, want exact 16", fuzzRecDepth)
	}

	// Partial-width (< width) remaining bytes MUST still be consumed from head/tail up to head == tail,
	// defaulting to shrink targets strictly once head == tail (REQ-run-makefuzz)!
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
	// Literal 3-byte UTF-8 U+FFFD ("\uFFFD" = 0xef 0xbf 0xbd, width == 3 != 1) MUST be consumed directly
	// as '\uFFFD' rather than treated as a 1-byte invalid UTF-8 error!
	fdReplacement := newFuzzDecoder([]byte("\uFFFDz"))
	if r1 := fdReplacement.chooseRune(ir.UTF8Alphabet()); r1 != '\uFFFD' || fdReplacement.head != 3 {
		t.Fatalf("chooseRune on valid 3-byte U+FFFD: got (%U, head=%d), want (U+FFFD, head=3)", r1, fdReplacement.head)
	}
	if r2 := fdReplacement.chooseRune(ir.UTF8Alphabet()); r2 != 'z' || fdReplacement.head != 4 {
		t.Fatalf("chooseRune trailing byte after U+FFFD: got (%U, head=%d), want ('z', head=4)", r2, fdReplacement.head)
	}

	// Verify MakeFuzz entrypoint behavior on Pass and unshadowed Discard via real *testing.T subtest.
	fuzzTarget := MakeFuzz(func(at *T) {
		_ = testBoolGen(0.5).Draw(at, "b")
		x := testIntGen(-100, 100, 0).Draw(at, "x")
		_ = testUintGen(0, math.MaxUint64).Draw(at, "u")
		_ = testFloat32Gen(0, lo32, hi32, choicetree.DistBiased).Draw(at, "f32")
		_ = testFloat64Gen(ir.FloatSubnormal, lo64, hi64, choicetree.DistBiased).Draw(at, "f64")
		_ = testSampleIdxGen(3).Draw(at, "c")
		_ = testBytesGen(1, 6, &asciiB).Draw(at, "bs")
		_ = testRunesGen(1, 6, &customR).Draw(at, "rs")
		_ = testRuneGen(&customR).Draw(at, "rn")
		_ = testPermDigitsGen(4).Draw(at, "perm")
		_ = testSliceIntGen(0, 5, testIntGen(0, 10, 0)).Draw(at, "sl")
		// Recursive SpanRecursive grammar inside MakeFuzz MUST also force depth 16 termination!
		var recFuzz *Gen[int]
		recFuzz = Custom(func(inner *T) int {
			inner.pushSpan(ir.SpanRecursive, "RecFuzz", shrink.RecursiveMeta(1))
			arm := inner.chooseChoice([]uint32{1, 1}, nil, true)
			inner.pushSpan(ir.SpanBranch, itoaArm(arm), shrink.EventMeta{})
			d := 1
			if arm == 1 {
				d = 1 + recFuzz.draw(inner)
			}
			inner.popSpan()
			inner.popSpan()
			return d
		})
		if d := recFuzz.Draw(at, "rec"); d > 16 {
			at.Fatalf("MakeFuzz recursion exceeded 16: %d", d)
		}
		// No-ops after validating non-empty label/class:
		at.Classify("lbl", true)
		at.Event("ev")
		at.Target("obj", 1.5)
		at.Verdict("v")
		at.FlushRepro()
		if x < 0 {
			at.Discard("negative")
		}
	})
	for i, s := range seeds {
		t.Run("seed", func(st *testing.T) {
			_ = i
			fuzzTarget(st, s)
		})
	}
}

func FuzzMakeFuzzSplitEndsTotality(f *testing.F) {
	f.Add([]byte{})
	f.Add([]byte{0})
	f.Add([]byte("assay fuzz seed αβγ \xff\x00\x7f"))
	asciiB := ir.ByteRangeAlphabet('a', 'f')
	alphaR := ir.CustomRuneAlphabet("abcd1234")
	fn := MakeFuzz(func(at *T) {
		bs := testBytesGen(2, 12, &asciiB).Draw(at, "bs")
		rs := testRunesGen(1, 10, &alphaR).Draw(at, "rs")
		for _, b := range bs {
			if b < 'a' || b > 'f' {
				at.Fatalf("illegal byte %q", b)
			}
		}
		if !utf8.ValidString(rs) {
			at.Fatalf("invalid UTF-8 %q", rs)
		}
		for _, r := range rs {
			if !alphaR.Contains(r) {
				at.Fatalf("illegal rune %U", r)
			}
		}
	})
	f.Fuzz(fn)
}
