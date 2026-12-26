package assay

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"reflect"
	"strconv"
	"sync"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
	"github.com/greatliontech/assay/internal/shrink"
)

func computeDiscardCap(checks int) int {
	if checks > math.MaxInt/10 {
		return math.MaxInt
	}
	return max(100, 10*checks)
}

type runnerEnv struct {
	outerTB   TB
	parentCtx context.Context
	cfg       resolvedConfig
	id        runIdentity

	eagerMu     sync.Mutex
	tempMu      sync.Mutex
	baseTempDir string
}

func newRunnerEnv(outerTB TB, cfg resolvedConfig) *runnerEnv {
	return &runnerEnv{
		outerTB:   outerTB,
		parentCtx: outerTB.Context(),
		cfg:       cfg,
	}
}

func (env *runnerEnv) lazyBaseTempDir() string {
	env.tempMu.Lock()
	defer env.tempMu.Unlock()
	if env.baseTempDir == "" {
		env.baseTempDir = env.outerTB.TempDir()
	}
	return env.baseTempDir
}

func validateOuterTB(tb TB, caller string) {
	if tb == nil {
		panic("assay: " + caller + " requires non-nil TB")
	}
	if at, ok := tb.(*T); ok {
		if at == nil {
			panic("assay: " + caller + " requires non-nil TB")
		}
		panic("assay: nested or leaked *assay.T passed as outer TB to " + caller)
	}
}

// Check executes prop across generated, exhausted, or replayed trials according
// to opts and ASSAY_* environment configuration (REQ-run-entrypoints).
// Panics on nil t, nil prop, any nil Option, or *assay.T passed as outer TB.
func Check(t TB, prop func(*T), opts ...Option) Stats {
	validateOuterTB(t, "Check")
	if prop == nil {
		panic("assay: Check requires non-nil property")
	}
	rawCfg := applyRunOptions(opts)
	id := extractRunIdentity(t, reflect.ValueOf(prop).Pointer())

	t.Helper()
	cfg, cfgErr := resolveRunConfig(rawCfg, id, false)
	if cfgErr != "" {
		t.Errorf("assay: %s", cfgErr)
		return Stats{}
	}

	env := newRunnerEnv(t, cfg)
	env.id = id

	if cfg.hasReplay {
		return env.executeAssayReplay(prop)
	}
	return env.executeSearch(prop)
}

func (env *runnerEnv) executeAssayReplay(prop func(*T)) Stats {
	env.outerTB.Helper()
	stats := Stats{Seed: env.cfg.seed}

	tok, err := ir.DecodeToken(env.cfg.replayRaw)
	if err != nil {
		env.outerTB.Errorf("assay: invalid ASSAY_REPLAY token: %s", err.Error())
		return stats
	}
	if tok.Target != env.id.targetID {
		env.outerTB.Errorf("%s", renderReplayTargetMismatch(tok.Target, env.id.targetID))
		return stats
	}

	if env.cfg.eagerRepro {
		env.writeEagerHeader(0)
	}

	trialRNG := rand.New(rand.NewPCG(env.cfg.seed, 0))
	sc := newStrictReplayCursor(tok.Events, tok.IsPrefix, false)
	tr := env.runOneTrial(trialSpec{
		mode:         modeStrictReplay,
		rng:          trialRNG,
		strict:       sc,
		recordMeta:   false,
		swarmEnabled: false,
		captureDraws: true,
	}, prop)

	if tr.contractErr != "" {
		stats.Checks = 1
		env.outerTB.Errorf("assay: contract error: %s", tr.contractErr)
		return stats
	}

	if tr.replayDivergeMsg != "" {
		stats.Checks = 1
		env.outerTB.Errorf("%s", renderReplayDivergence(tr.replayDivergeMsg))
		return stats
	}

	if tr.outcome == outcomeFail || tr.outcome == outcomeUnexpectedGoexit {
		stats.Checks = 1
		env.accumulateTrialTelemetry(&stats, tr)
		cbOutputs := invokeOnFailureCallbacks(tr.onFailure)
		reproTok := ir.EncodeToken(ir.Token{
			IsPrefix: tr.isPrefix,
			Target:   env.id.targetID,
			Events:   tr.tape.Events,
		})
		env.outerTB.Errorf("%s", env.renderFinalFailure(tr, cbOutputs, reproTok, 0, 0, true))
		return stats
	}

	if tr.outcome == outcomeDiscard {
		stats.Discards = 1
		if !tok.IsPrefix || sc.pos < len(tok.Events) {
			env.outerTB.Errorf("%s", renderReplayDivergence("property discarded during recorded replay events"))
			return stats
		}
		if env.cfg.verbose {
			env.outerTB.Logf("assay: replay prefix trial discarded cleanly after prefix EOF")
		}
		return stats
	}

	stats.Checks = 1
	if sc.pos < len(tok.Events) {
		env.outerTB.Errorf("%s", renderReplayDivergence(
			"property returned before consuming all recorded replay events ("+
				strconv.Itoa(sc.pos)+"/"+strconv.Itoa(len(tok.Events))+")"))
		return stats
	}

	env.accumulateTrialTelemetry(&stats, tr)
	if env.cfg.verbose {
		env.logVerboseSummary(stats)
	}
	return stats
}

type driverPhaseStat struct {
	maxSteps int
	executed int
}

type searchStepStatus uint8

const (
	searchStepReady searchStepStatus = iota
	searchStepDone
	searchStepMustExhaustLimit
)

type searchSession struct {
	env        *runnerEnv
	tree       *choicetree.Tree
	mode       execMode
	boundCap   int
	discardCap int
	trialIdx   int
}

func (env *runnerEnv) newSearchSession() searchSession {
	mode := modeAuto
	boundCap := env.cfg.checks / 4
	if env.cfg.mustExhaust {
		mode = modeMustExhaust
		boundCap = 0
	}
	return searchSession{
		env:        env,
		tree:       choicetree.NewTree(),
		mode:       mode,
		boundCap:   boundCap,
		discardCap: computeDiscardCap(env.cfg.checks),
	}
}

func (s *searchSession) checkNext(checks, discards int) searchStepStatus {
	if s.tree.Exhausted() {
		return searchStepDone
	}
	if s.env.cfg.mustExhaust {
		if checks+discards >= s.env.cfg.checks {
			return searchStepMustExhaustLimit
		}
	} else if checks >= s.env.cfg.checks {
		return searchStepDone
	}
	return searchStepReady
}

func (s *searchSession) runStep(hintCur *shrink.ReplayCursor, prop func(*T)) trialResult {
	idx := s.trialIdx
	s.trialIdx++
	if s.env.cfg.eagerRepro {
		s.env.writeEagerHeader(idx)
	}
	trialRNG := rand.New(rand.NewPCG(s.env.cfg.seed, uint64(idx)+1))
	walk := s.tree.StartTrial(trialRNG, idx, s.boundCap, s.env.cfg.mustExhaust)
	if hintCur != nil {
		walk.SetHint(hintCur)
	}
	tr := s.env.runOneTrial(trialSpec{
		mode:         s.mode,
		rng:          trialRNG,
		walk:         walk,
		hintCursor:   hintCur,
		recordMeta:   true,
		swarmEnabled: s.mode == modeAuto && s.env.cfg.swarm,
		captureDraws: false,
	}, prop)
	if tr.contractErr != "" {
		walk.Abort()
		return tr
	}
	switch tr.outcome {
	case outcomePass:
		walk.Commit()
	case outcomeDiscard:
		if tr.filterCapDiscard {
			walk.Abort()
		} else {
			walk.Commit()
		}
	default:
		walk.Abort()
	}
	return tr
}

func (env *runnerEnv) executeSearch(prop func(*T)) (stats Stats) {
	env.outerTB.Helper()
	stats = Stats{Seed: env.cfg.seed}
	sess := env.newSearchSession()
	targetSched := shrink.NewTargetScheduler(shrink.TargetConfig{})
	targetRNG := rand.New(rand.NewPCG(env.cfg.seed^0x9e3779b97f4a7c15, 0xa55a7))

	discardReasons := make(map[string]int)
	driverTracker := make(map[driverPhaseKey]*driverPhaseStat)
	var driverKeys []driverPhaseKey
	passingDrawCalls := 0
	passingDriverPhases := 0

	defer func() {
		if sess.mode == modeAuto {
			stats.Targets = targetSched.BestTargets()
		}
	}()

	for {
		switch sess.checkNext(stats.Checks, stats.Discards) {
		case searchStepDone:
			stats.Exhausted = sess.tree.Exhausted()
		case searchStepMustExhaustLimit:
			env.outerTB.Errorf("assay: MustExhaust(%d) reached trial limit (%d checks, %d discards) before exhausting domain",
				env.cfg.checks, stats.Checks, stats.Discards)
			return stats
		case searchStepReady:
		}
		if sess.checkNext(stats.Checks, stats.Discards) == searchStepDone {
			break
		}

		var hintCur *shrink.ReplayCursor
		if sess.mode == modeAuto && targetSched.HasTargets() {
			if cand, _, ok := targetSched.NextCandidate(targetRNG); ok {
				hintCur = shrink.NewReplayCursor(cand.Events)
			}
		}

		trialNum := sess.trialIdx + 1
		tr := sess.runStep(hintCur, prop)
		if tr.contractErr != "" {
			env.outerTB.Errorf("assay: contract error: %s", tr.contractErr)
			return stats
		}

		registerDriverPhases := func(countExecuted bool) {
			for _, dp := range tr.driverPhases {
				ps, exists := driverTracker[dp.key]
				if !exists {
					ps = &driverPhaseStat{maxSteps: dp.maxSteps}
					driverTracker[dp.key] = ps
					driverKeys = append(driverKeys, dp.key)
				} else if dp.maxSteps > ps.maxSteps {
					ps.maxSteps = dp.maxSteps
				}
				if countExecuted {
					ps.executed += dp.executed
				}
			}
		}

		switch tr.outcome {
		case outcomePass:
			stats.Checks++
			passingDrawCalls += tr.drawCalls
			passingDriverPhases += len(tr.driverPhases)
			registerDriverPhases(true)
			env.accumulateTrialTelemetry(&stats, tr)
			if sess.mode == modeAuto && len(tr.targets) > 0 {
				targetSched.RecordTrial(targetRNG, stats.Checks-1, env.cfg.checks, tr.tape, tr.targets)
			}
			if env.cfg.verbose {
				env.outerTB.Logf("assay: trial #%d passed (checks=%d discards=%d)", trialNum, stats.Checks, stats.Discards)
			}
			if sess.tree.Exhausted() {
				stats.Exhausted = true
			}

		case outcomeDiscard:
			stats.Discards++
			registerDriverPhases(false)
			discardReasons[tr.discardReason]++
			if sess.tree.Exhausted() {
				stats.Exhausted = true
				break
			}
			if !env.cfg.mustExhaust && stats.Discards > sess.discardCap {
				env.outerTB.Errorf("%s", renderDiscardExhaustion(stats.Checks, stats.Discards, false, discardReasons))
				return stats
			}

		case outcomeFail, outcomeUnexpectedGoexit:
			stats.Checks++
			env.accumulateTrialTelemetry(&stats, tr)
			if sess.mode == modeAuto && len(tr.targets) > 0 {
				targetSched.RecordTrial(targetRNG, stats.Checks-1, env.cfg.checks, tr.tape, tr.targets)
			}
			env.handleSearchFailure(&stats, tr, prop)
			return stats
		}
	}

	// Post-search HealthChecks (REQ-run-healthcheck).
	if stats.Exhausted && stats.Checks == 0 {
		env.outerTB.Errorf("%s", renderDiscardExhaustion(0, stats.Discards, true, discardReasons))
		return stats
	}
	if passingDrawCalls == 0 && passingDriverPhases == 0 {
		env.outerTB.Errorf("assay: healthcheck zero-draw-vacuity failed: property passed %d checks with zero Draw calls and zero Driver phases",
			stats.Checks)
		return stats
	}
	for _, k := range driverKeys {
		ps := driverTracker[k]
		if ps.maxSteps > 0 && ps.executed == 0 {
			env.outerTB.Errorf("assay: healthcheck stateful-vacuity failed: Driver phase #%d (MaxSteps=%d) executed zero applicable operations across %d checks",
				k.ordinal+1, ps.maxSteps, stats.Checks)
			return stats
		}
	}

	// Declarative coverage gates (REQ-run-coverage-gates).
	if len(env.cfg.gates) > 0 {
		if gateMsg := evaluateCoverageGates(env.cfg.gates, stats.Checks, stats.Labels); gateMsg != "" {
			env.outerTB.Errorf("%s", gateMsg)
			return stats
		}
	}

	if env.cfg.verbose {
		env.logVerboseSummary(stats)
	}
	return stats
}

func (env *runnerEnv) accumulateTrialTelemetry(stats *Stats, tr trialResult) {
	if len(tr.labels) > 0 {
		if stats.Labels == nil {
			stats.Labels = make(map[string]int, len(tr.labels))
		}
		for _, lbl := range tr.labels {
			stats.Labels[lbl]++
		}
	}
	if len(tr.driverExecuted) > 0 {
		if stats.Driver.Executed == nil {
			stats.Driver.Executed = make(map[string]int, len(tr.driverExecuted))
		}
		for k, c := range tr.driverExecuted {
			stats.Driver.Executed[k] += c
		}
	}
	if len(tr.driverInelig) > 0 {
		if stats.Driver.Ineligible == nil {
			stats.Driver.Ineligible = make(map[string]int, len(tr.driverInelig))
		}
		for k, c := range tr.driverInelig {
			stats.Driver.Ineligible[k] += c
		}
	}
	stats.Driver.EarlyStops += tr.driverEarly
}

func (env *runnerEnv) verifyFlakyReplay(events []ir.Event, wantVerdict verdictKey, captureDraws bool, prop func(*T)) (trialResult, string) {
	sc := newStrictReplayCursor(events, false, true)
	vr := env.runOneTrial(trialSpec{
		mode:         modeStrictReplay,
		strict:       sc,
		recordMeta:   false,
		swarmEnabled: false,
		captureDraws: captureDraws,
	}, prop)

	if vr.contractErr != "" {
		return vr, "flaky-replay hit contract error: " + vr.contractErr
	}
	if vr.replayDivergeMsg != "" {
		return vr, "flaky-replay diverged in choice/span sequence: " + vr.replayDivergeMsg
	}
	switch vr.outcome {
	case outcomePass:
		return vr, "flaky-replay passed instead of reproducing failure"
	case outcomeDiscard:
		return vr, "flaky-replay discarded instead of reproducing failure"
	}
	if sc.pos < len(events) {
		return vr, "flaky-replay left unconsumed recorded events"
	}
	if vr.verdict != wantVerdict {
		return vr, "flaky-replay failed with a different verdict identity"
	}
	return vr, ""
}

func (env *runnerEnv) handleSearchFailure(stats *Stats, orig trialResult, prop func(*T)) {
	env.outerTB.Helper()
	checkNum := stats.Checks
	shrinkBudget := env.cfg.shrinkTrials

	if shrinkBudget <= 0 {
		vr, flakyMsg := env.verifyFlakyReplay(orig.tape.Events, orig.verdict, true, prop)
		if flakyMsg != "" {
			env.outerTB.Errorf("assay: healthcheck flaky-replay failed: %s", flakyMsg)
			return
		}
		cbOutputs := invokeOnFailureCallbacks(vr.onFailure)
		reproTok := ir.EncodeToken(ir.Token{
			IsPrefix: vr.isPrefix,
			Target:   env.id.targetID,
			Events:   vr.tape.Events,
		})
		env.outerTB.Errorf("%s", env.renderFinalFailure(vr, cbOutputs, reproTok, checkNum, 0, false))
		return
	}

	// Pre-shrink verification replay (zero Go value capture).
	if _, flakyMsg := env.verifyFlakyReplay(orig.tape.Events, orig.verdict, false, prop); flakyMsg != "" {
		env.outerTB.Errorf("assay: healthcheck flaky-replay failed: %s", flakyMsg)
		return
	}

	shrinkRes := shrink.Shrink(orig.tape, shrink.Config{Budget: shrinkBudget}, func(cand shrink.Tape) shrink.EvalResult {
		sr := env.runOneTrial(trialSpec{
			mode:         modeAdaptiveReplay,
			adaptive:     shrink.NewReplayCursor(cand.Events),
			recordMeta:   true,
			swarmEnabled: false,
			captureDraws: false,
		}, prop)
		if sr.shrinkRejected || sr.contractErr != "" {
			return shrink.EvalResult{}
		}
		if sr.outcome != outcomeFail && sr.outcome != outcomeUnexpectedGoexit {
			return shrink.EvalResult{}
		}
		if sr.verdict != orig.verdict {
			return shrink.EvalResult{}
		}
		if env.cfg.verbose {
			_, _ = fmt.Fprintf(env.outerTB.Output(), "assay: shrink accepted candidate (%d events)\n", len(sr.tape.Events))
		}
		return shrink.EvalResult{
			Accepted: true,
			Recorded: sr.tape,
		}
	})
	stats.ShrinkTrials = shrinkRes.Trials

	// Post-shrink verification replay combined with final Go drawn-value capture.
	vr, flakyMsg := env.verifyFlakyReplay(shrinkRes.Best.Events, orig.verdict, true, prop)
	if flakyMsg != "" {
		env.outerTB.Errorf("assay: healthcheck flaky-replay failed after shrinking: %s", flakyMsg)
		return
	}
	cbOutputs := invokeOnFailureCallbacks(vr.onFailure)
	reproTok := ir.EncodeToken(ir.Token{
		IsPrefix: vr.isPrefix,
		Target:   env.id.targetID,
		Events:   vr.tape.Events,
	})
	env.outerTB.Errorf("%s", env.renderFinalFailure(vr, cbOutputs, reproTok, checkNum, shrinkRes.Trials, false))
}

// AssertShrinks searches for a non-minimal counterexample drawn from gen
// satisfying fault(v) && !minimal(v), shrinks it under fault(v), and verifies
// the minimized counterexample satisfies minimal(v) (REQ-run-entrypoints).
func AssertShrinks[V any](t TB, gen *Gen[V], fault func(V) bool, minimal func(V) bool, opts ...Option) {
	validateOuterTB(t, "AssertShrinks")
	if gen == nil {
		panic("assay: AssertShrinks requires non-nil *Gen")
	}
	if fault == nil {
		panic("assay: AssertShrinks requires non-nil fault predicate")
	}
	if minimal == nil {
		panic("assay: AssertShrinks requires non-nil minimal predicate")
	}
	rawCfg := applyRunOptions(opts)
	id := extractRunIdentity(t, reflect.ValueOf(fault).Pointer())

	t.Helper()
	cfg, cfgErr := resolveRunConfig(rawCfg, id, true)
	if cfgErr != "" {
		t.Errorf("assay: %s", cfgErr)
		return
	}

	env := newRunnerEnv(t, cfg)
	env.id = id
	sess := env.newSearchSession()

	const witnessVerdict = "assert-shrinks-fault"
	wantVerdict := verdictKey{kind: verdictExplicit, explicit: witnessVerdict}

	sawMinimalFault := false
	checks := 0
	discards := 0
	var witnessTape shrink.Tape
	foundWitness := false

	for !foundWitness {
		switch sess.checkNext(checks, discards) {
		case searchStepDone:
		case searchStepMustExhaustLimit:
			t.Errorf("assay: AssertShrinks MustExhaust(%d) reached trial limit before exhausting domain", cfg.checks)
			return
		case searchStepReady:
		}
		if sess.checkNext(checks, discards) == searchStepDone {
			break
		}

		trialNum := sess.trialIdx + 1
		trialSawMinimal := false
		tr := sess.runStep(nil, func(at *T) {
			v := gen.Draw(at, "value")
			if at.Failed() {
				return
			}
			if fault(v) {
				if minimal(v) {
					trialSawMinimal = true
					return
				}
				at.Verdict(witnessVerdict)
				at.FailNow()
			}
		})

		if tr.contractErr != "" {
			t.Errorf("assay: contract error: %s", tr.contractErr)
			return
		}
		switch tr.outcome {
		case outcomePass:
			checks++
			if trialSawMinimal {
				sawMinimalFault = true
			}
			if cfg.verbose {
				t.Logf("assay: AssertShrinks trial #%d passed (checks=%d discards=%d)", trialNum, checks, discards)
			}
		case outcomeDiscard:
			discards++
			if !cfg.mustExhaust && !sess.tree.Exhausted() && discards > sess.discardCap {
				t.Errorf("assay: AssertShrinks exceeded discard cap (%d discards)", discards)
				return
			}
		case outcomeFail, outcomeUnexpectedGoexit:
			if tr.verdict != wantVerdict {
				t.Errorf("assay: AssertShrinks property raised unexpected failure before fault predicate")
				return
			}
			witnessTape = tr.tape
			foundWitness = true
		}
	}

	if !foundWitness {
		if sawMinimalFault {
			t.Errorf("assay: AssertShrinks triggered fault only on values already satisfying minimal")
		} else {
			t.Errorf("assay: AssertShrinks never triggered fault across %d checks (%d discards)", checks, discards)
		}
		return
	}

	shrinkRes := shrink.Shrink(witnessTape, shrink.Config{Budget: cfg.shrinkTrials}, func(cand shrink.Tape) shrink.EvalResult {
		sr := env.runOneTrial(trialSpec{
			mode:       modeAdaptiveReplay,
			adaptive:   shrink.NewReplayCursor(cand.Events),
			recordMeta: true,
		}, func(at *T) {
			v := gen.Draw(at, "value")
			if !at.Failed() && fault(v) {
				at.Verdict(witnessVerdict)
				at.FailNow()
			}
		})
		if sr.shrinkRejected || sr.contractErr != "" || (sr.outcome != outcomeFail && sr.outcome != outcomeUnexpectedGoexit) || sr.verdict != wantVerdict {
			return shrink.EvalResult{}
		}
		if cfg.verbose {
			_, _ = fmt.Fprintf(t.Output(), "assay: AssertShrinks accepted shrink candidate (%d events)\n", len(sr.tape.Events))
		}
		return shrink.EvalResult{Accepted: true, Recorded: sr.tape}
	})

	var finalVal V
	var finalFaulted, finalMinimal bool
	strictCur := newStrictReplayCursor(shrinkRes.Best.Events, false, true)
	vr := env.runOneTrial(trialSpec{
		mode:   modeStrictReplay,
		strict: strictCur,
	}, func(at *T) {
		finalVal = gen.Draw(at, "value")
		if at.Failed() {
			return
		}
		finalFaulted = fault(finalVal)
		if finalFaulted {
			finalMinimal = minimal(finalVal)
		}
	})
	if vr.contractErr != "" || vr.replayDivergeMsg != "" || strictCur.pos != len(shrinkRes.Best.Events) {
		t.Errorf("assay: AssertShrinks shrunk witness failed to reproduce fault deterministically")
		return
	}
	if vr.outcome == outcomeFail || vr.outcome == outcomeUnexpectedGoexit {
		t.Errorf("assay: AssertShrinks property raised unexpected failure during final verification")
		return
	}
	if vr.outcome != outcomePass || !finalFaulted {
		t.Errorf("assay: AssertShrinks shrunk witness failed to reproduce fault deterministically")
		return
	}
	if !finalMinimal {
		t.Errorf("assay: AssertShrinks counterexample %#v did not satisfy minimal predicate after %d shrink trials",
			finalVal, shrinkRes.Trials)
		return
	}
	if cfg.verbose {
		t.Logf("assay: AssertShrinks verified minimal counterexample %#v in %d shrink trials", finalVal, shrinkRes.Trials)
	}
}

func invokeOnFailureCallbacks(cbs []func() string) []string {
	var out []string
	for _, fn := range cbs {
		var (
			text     string
			panicked bool
			pVal     any
			finished bool
		)
		done := make(chan struct{})
		go func() {
			defer close(done)
			panicked, pVal, _ = runStepCatchingPanic(func() {
				text = fn()
			})
			finished = true
		}()
		<-done
		switch {
		case !finished:
			out = append(out, "on-failure callback exited via runtime.Goexit()")
		case panicked:
			out = append(out, formatPanicMessage(pVal))
		case text != "":
			out = append(out, text)
		}
	}
	return out
}
