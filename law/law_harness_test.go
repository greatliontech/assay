package law_test

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"os"
	"runtime"
	"strings"
	"sync"
	"testing"

	"github.com/greatliontech/assay"
)

// auditSink is the minimal failure-recording seam shared between stdlib
// *testing.T and self-test fault recorders so every duality auditor is
// directly unit-testable with zero assay runner calls.
type auditSink interface {
	Helper()
	Fatalf(format string, args ...any)
}

type auditRecorder struct {
	mu       sync.Mutex
	failures []string
}

func (r *auditRecorder) Helper() {}

func (r *auditRecorder) Fatalf(format string, args ...any) {
	r.mu.Lock()
	r.failures = append(r.failures, fmt.Sprintf(format, args...))
	r.mu.Unlock()
}

func (r *auditRecorder) failed() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.failures) > 0
}

func (r *auditRecorder) joined() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return strings.Join(r.failures, "\n")
}

// lawSpyTB is a hermetic black-box assay.TB implementation for external
// consumer verification in package law_test with zero internal imports.
type lawSpyTB struct {
	parentName string
	baseTemp   string

	mu       sync.Mutex
	logs     []string
	errors   []string
	outBuf   bytes.Buffer
	failed   bool
	helpers  int
	cleanups []func()
	ctx      context.Context
	cancel   context.CancelFunc
}

var _ assay.TB = (*lawSpyTB)(nil)

func newLawSpyTB(baseTemp, name string) *lawSpyTB {
	return &lawSpyTB{
		parentName: name,
		baseTemp:   baseTemp,
	}
}

func (s *lawSpyTB) resetForBench() {
	s.failed = false
	s.helpers = 0
	s.logs = s.logs[:0]
	s.errors = s.errors[:0]
	s.cleanups = s.cleanups[:0]
	s.outBuf.Reset()
}

type lawSpyWriter struct {
	s *lawSpyTB
}

func (w lawSpyWriter) Write(p []byte) (int, error) {
	w.s.mu.Lock()
	defer w.s.mu.Unlock()
	return w.s.outBuf.Write(p)
}

func (s *lawSpyTB) Helper() {
	s.mu.Lock()
	s.helpers++
	s.mu.Unlock()
}

func (s *lawSpyTB) Name() string {
	return s.parentName
}

func (s *lawSpyTB) Context() context.Context {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ctx == nil {
		s.ctx, s.cancel = context.WithCancel(context.Background())
	}
	return s.ctx
}

func (s *lawSpyTB) TempDir() string {
	dir, err := os.MkdirTemp(s.baseTemp, "lawspy-*")
	if err != nil {
		panic("lawSpyTB TempDir failed: " + err.Error())
	}
	s.Cleanup(func() {
		_ = os.RemoveAll(dir)
	})
	return dir
}

func (s *lawSpyTB) Cleanup(fn func()) {
	if fn == nil {
		panic("lawSpyTB Cleanup requires non-nil fn")
	}
	s.mu.Lock()
	s.cleanups = append(s.cleanups, fn)
	s.mu.Unlock()
}

func (s *lawSpyTB) runCleanups() {
	s.mu.Lock()
	cancel := s.cancel
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	for {
		s.mu.Lock()
		n := len(s.cleanups)
		if n == 0 {
			s.mu.Unlock()
			return
		}
		fn := s.cleanups[n-1]
		s.cleanups[n-1] = nil
		s.cleanups = s.cleanups[:n-1]
		s.mu.Unlock()
		fn()
	}
}

func (s *lawSpyTB) Output() io.Writer {
	return lawSpyWriter{s: s}
}

func (s *lawSpyTB) Log(args ...any) {
	s.mu.Lock()
	s.logs = append(s.logs, strings.TrimSuffix(fmt.Sprintln(args...), "\n"))
	s.mu.Unlock()
}

func (s *lawSpyTB) Logf(format string, args ...any) {
	s.mu.Lock()
	s.logs = append(s.logs, strings.TrimSuffix(fmt.Sprintf(format, args...), "\n"))
	s.mu.Unlock()
}

func (s *lawSpyTB) Error(args ...any) {
	s.mu.Lock()
	s.failed = true
	s.errors = append(s.errors, strings.TrimSuffix(fmt.Sprintln(args...), "\n"))
	s.mu.Unlock()
}

func (s *lawSpyTB) Errorf(format string, args ...any) {
	s.mu.Lock()
	s.failed = true
	s.errors = append(s.errors, strings.TrimSuffix(fmt.Sprintf(format, args...), "\n"))
	s.mu.Unlock()
}

func (s *lawSpyTB) Fail() {
	s.mu.Lock()
	s.failed = true
	s.mu.Unlock()
}

func (s *lawSpyTB) Failed() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.failed
}

func (s *lawSpyTB) Fatal(args ...any) {
	s.Error(args...)
	runtime.Goexit()
}

func (s *lawSpyTB) Fatalf(format string, args ...any) {
	s.Errorf(format, args...)
	runtime.Goexit()
}

func (s *lawSpyTB) FailNow() {
	s.Fail()
	runtime.Goexit()
}

func (s *lawSpyTB) joinedErrors() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return strings.Join(s.errors, "\n")
}

// auditDiffDuality verifies paired equal ("") controls and single-difference
// non-empty mismatch controls for a Diff or ErrDiff comparison seam.
func auditDiffDuality[V any](
	sink auditSink,
	name string,
	diff func(V, V) string,
	equalPairs [][2]V,
	mismatchPairs [][2]V,
) {
	sink.Helper()
	if diff == nil {
		sink.Fatalf("%s: nil diff function", name)
		return
	}
	if len(equalPairs) == 0 {
		sink.Fatalf("%s: empty equalPairs control matrix", name)
		return
	}
	if len(mismatchPairs) == 0 {
		sink.Fatalf("%s: empty mismatchPairs control matrix", name)
		return
	}
	for i, pair := range equalPairs {
		if got := diff(pair[0], pair[1]); got != "" {
			sink.Fatalf("%s: equal control #%d (%#v, %#v) returned unexpected mismatch %q",
				name, i, pair[0], pair[1], got)
			return
		}
	}
	for i, pair := range mismatchPairs {
		if got := diff(pair[0], pair[1]); got == "" {
			sink.Fatalf("%s: mismatch control #%d (%#v, %#v) silently returned empty diff",
				name, i, pair[0], pair[1])
			return
		}
	}
}

type lawAxiomFault struct {
	axiom         string
	prop          func(*assay.T)
	wantSubstring string
}

type negAxiomOutcome struct {
	axiom         string
	failed        bool
	panicked      bool
	diag          string
	wantSubstring string
}

// auditLawOutcomeMatrix checks that a valid law control passed cleanly and
// every single-axiom-violating negative control failed via assay.TB with its
// expected diagnostic substring.
func auditLawOutcomeMatrix(
	sink auditSink,
	suiteName string,
	validFailed bool,
	validPanicked bool,
	validDiag string,
	negOutcomes []negAxiomOutcome,
) {
	sink.Helper()
	if len(negOutcomes) == 0 {
		sink.Fatalf("%s: empty negative-axiom control matrix", suiteName)
		return
	}
	if validPanicked {
		sink.Fatalf("%s: valid control panicked: %s", suiteName, validDiag)
		return
	}
	if validFailed {
		sink.Fatalf("%s: valid control unexpectedly failed:\n%s", suiteName, validDiag)
		return
	}
	seenAxioms := make(map[string]struct{}, len(negOutcomes))
	for i, neg := range negOutcomes {
		if neg.axiom == "" {
			sink.Fatalf("%s: negative control #%d has empty axiom label", suiteName, i)
			return
		}
		if _, dup := seenAxioms[neg.axiom]; dup {
			sink.Fatalf("%s: duplicate negative-control axiom %q", suiteName, neg.axiom)
			return
		}
		seenAxioms[neg.axiom] = struct{}{}
		if neg.panicked {
			sink.Fatalf("%s[%s]: negative control panicked outside trial instead of failing TB: %s",
				suiteName, neg.axiom, neg.diag)
			return
		}
		if !neg.failed {
			sink.Fatalf("%s[%s]: single-axiom-violating control silently passed", suiteName, neg.axiom)
			return
		}
		if neg.diag == "" {
			sink.Fatalf("%s[%s]: failing control recorded empty diagnostic", suiteName, neg.axiom)
			return
		}
		if neg.wantSubstring != "" && !strings.Contains(neg.diag, neg.wantSubstring) {
			sink.Fatalf("%s[%s]: diagnostic missing %q:\n%s",
				suiteName, neg.axiom, neg.wantSubstring, neg.diag)
			return
		}
	}
}

func runIsolatedCheckStats(baseTemp, name string, prop func(*assay.T), opts []assay.Option) (stats assay.Stats, failed, panicked bool, diag string) {
	spy := newLawSpyTB(baseTemp, name)
	done := make(chan struct{})
	go func() {
		defer close(done)
		defer spy.runCleanups()
		defer func() {
			if r := recover(); r != nil {
				panicked = true
				diag = fmt.Sprintf("panic: %v", r)
			}
		}()
		runOpts := make([]assay.Option, 0, len(opts)+1)
		runOpts = append(runOpts, assay.WithEnv(nil))
		runOpts = append(runOpts, opts...)
		stats = assay.Check(spy, prop, runOpts...)
	}()
	<-done
	if !panicked {
		failed = spy.Failed()
		diag = spy.joinedErrors()
	}
	return stats, failed, panicked, diag
}

func runIsolatedCheck(baseTemp, name string, prop func(*assay.T), opts []assay.Option) (failed, panicked bool, diag string) {
	_, failed, panicked, diag = runIsolatedCheckStats(baseTemp, name, prop, opts)
	return failed, panicked, diag
}

// verifyLawDuality runs validProp and every single-axiom-violating fault
// through assay.Check on a black-box assay.TB spy and audits the resulting
// outcome matrix via auditLawOutcomeMatrix.
func verifyLawDuality(
	t *testing.T,
	suiteName string,
	validProp func(*assay.T),
	faults []lawAxiomFault,
	opts ...assay.Option,
) {
	t.Helper()
	baseTemp := t.TempDir()
	valFailed, valPanicked, valDiag := runIsolatedCheck(baseTemp, suiteName+"/valid", validProp, opts)
	negOutcomes := make([]negAxiomOutcome, len(faults))
	for i, f := range faults {
		negFailed, negPanicked, negDiag := runIsolatedCheck(baseTemp, suiteName+"/fault_"+f.axiom, f.prop, opts)
		negOutcomes[i] = negAxiomOutcome{
			axiom:         f.axiom,
			failed:        negFailed,
			panicked:      negPanicked,
			diag:          negDiag,
			wantSubstring: f.wantSubstring,
		}
	}
	auditLawOutcomeMatrix(t, suiteName, valFailed, valPanicked, valDiag, negOutcomes)
}

func expectCheckPass(t *testing.T, baseTemp, name string, prop func(*assay.T), opts ...assay.Option) assay.Stats {
	t.Helper()
	st, failed, panicked, diag := runIsolatedCheckStats(baseTemp, name, prop, opts)
	if failed || panicked {
		t.Fatalf("%s unexpectedly failed (panicked=%v): %s", name, panicked, diag)
	}
	return st
}

func expectCheckFail(
	t *testing.T,
	baseTemp, name string,
	prop func(*assay.T),
	opts []assay.Option,
	wantSubs ...string,
) (assay.Stats, string) {
	t.Helper()
	st, failed, panicked, diag := runIsolatedCheckStats(baseTemp, name, prop, opts)
	if !failed || panicked {
		t.Fatalf("%s: expected failure without outer panic, got failed=%v panicked=%v diag=%s",
			name, failed, panicked, diag)
	}
	for _, want := range wantSubs {
		if !strings.Contains(diag, want) {
			t.Fatalf("%s diagnostic missing %q:\n%s", name, want, diag)
		}
	}
	return st, diag
}

func findQualifiedSeedFailure(
	t *testing.T,
	baseTemp, name string,
	maxSeed uint64,
	prop func(*assay.T),
	baseOpts []assay.Option,
	reset func(),
	qualify func(diag string) bool,
	wantSubs ...string,
) string {
	t.Helper()
	opts := make([]assay.Option, len(baseOpts)+1)
	copy(opts, baseOpts)
	for seed := uint64(1); seed <= maxSeed; seed++ {
		if reset != nil {
			reset()
		}
		opts[len(baseOpts)] = assay.WithSeed(seed)
		_, diag := expectCheckFail(t, baseTemp, name, prop, opts)
		if qualify(diag) {
			for _, want := range wantSubs {
				if !strings.Contains(diag, want) {
					t.Fatalf("%s (seed=%d) diagnostic missing %q:\n%s", name, seed, want, diag)
				}
			}
			return diag
		}
	}
	t.Fatalf("%s: no seed in 1..%d satisfied qualifying witness condition", name, maxSeed)
	return ""
}

func runExtractedReplayToken(
	t *testing.T,
	baseTemp, testName, initDiag string,
	prop func(*assay.T),
	wantSubs ...string,
) (assay.Stats, string) {
	t.Helper()
	_, afterPrefix, hasPrefix := strings.Cut(initDiag, `ASSAY_REPLAY="`)
	tok, _, hasCloseQuote := strings.Cut(afterPrefix, `"`)
	if !hasPrefix || !hasCloseQuote || !strings.HasPrefix(tok, "assay1:") {
		t.Fatalf("%s: failed to extract ASSAY_REPLAY token from diagnostic:\n%s", testName, initDiag)
	}
	st, diag := expectCheckFail(t, baseTemp, testName, prop, []assay.Option{
		assay.WithEnv(func(key string) (string, bool) {
			if key == "ASSAY_REPLAY" {
				return tok, true
			}
			return "", false
		}),
	}, wantSubs...)
	if st.Checks != 1 || st.ShrinkTrials != 0 || st.Discards != 0 {
		t.Fatalf("%s: ASSAY_REPLAY stats = %+v, want Checks=1 ShrinkTrials=0 Discards=0", testName, st)
	}
	return st, diag
}

func assertPrefixedPanic(t *testing.T, prefix, name string, fn func(), wantSubs ...string) {
	t.Helper()
	var recovered any
	panicked := false
	func() {
		defer func() {
			if r := recover(); r != nil {
				panicked = true
				recovered = r
			}
		}()
		fn()
	}()
	if !panicked {
		t.Fatalf("%s: expected %q panic containing %v, returned normally", name, prefix, wantSubs)
	}
	msg, ok := recovered.(string)
	if !ok || !strings.HasPrefix(msg, prefix) {
		t.Fatalf("%s: got panic %T (%v), want string starting with %q", name, recovered, recovered, prefix)
	}
	for _, sub := range wantSubs {
		if !strings.Contains(msg, sub) {
			t.Fatalf("%s: panic %q missing expected substring %q", name, msg, sub)
		}
	}
}

func assertLawPanics(t *testing.T, name string, fn func(), wantSub string) {
	t.Helper()
	assertPrefixedPanic(t, "law: ", name, fn, wantSub)
}

// TestLawDualityHarnessDetectsInjectedFaults unit-tests lawSpyTB,
// auditDiffDuality, and auditLawOutcomeMatrix directly using Go's
// standard-library testing primitives with zero assay runner entrypoint calls.
func TestLawDualityHarnessDetectsInjectedFaults(t *testing.T) {
	// 1. Direct unit verification of lawSpyTB methods, LIFO cleanups,
	//    context cancellation, temp directory cleanup, and Fatal/FailNow Goexit unwinding.
	baseTemp := t.TempDir()
	spy := newLawSpyTB(baseTemp, "Level0SpySelfTest")
	if spy.Name() != "Level0SpySelfTest" || spy.Failed() {
		t.Fatalf("initial lawSpyTB state mismatch: name=%q failed=%v", spy.Name(), spy.Failed())
	}
	spy.Helper()
	ctx := spy.Context()
	if ctx.Err() != nil {
		t.Fatalf("lawSpyTB Context pre-cancelled: %v", ctx.Err())
	}
	tmpDir := spy.TempDir()
	if _, err := os.Stat(tmpDir); err != nil {
		t.Fatalf("lawSpyTB TempDir missing: %v", err)
	}
	if _, err := spy.Output().Write([]byte("out-bytes")); err != nil {
		t.Fatalf("lawSpyTB Output.Write failed: %v", err)
	}
	spy.Log("line1")
	spy.Logf("line%d", 2)
	var cleanupOrder []int
	spy.Cleanup(func() { cleanupOrder = append(cleanupOrder, 1) })
	spy.Cleanup(func() { cleanupOrder = append(cleanupOrder, 2) })
	spy.Error("err1")
	spy.Errorf("err%d", 2)
	if !spy.Failed() || !strings.Contains(spy.joinedErrors(), "err1\nerr2") {
		t.Fatalf("lawSpyTB Error/Errorf tracking mismatch: failed=%v errs=%q", spy.Failed(), spy.joinedErrors())
	}
	spy.runCleanups()
	if ctx.Err() == nil {
		t.Fatalf("lawSpyTB runCleanups did not cancel Context")
	}
	if len(cleanupOrder) != 2 || cleanupOrder[0] != 2 || cleanupOrder[1] != 1 {
		t.Fatalf("lawSpyTB LIFO cleanup order = %v, want [2 1]", cleanupOrder)
	}
	if _, err := os.Stat(tmpDir); !os.IsNotExist(err) {
		t.Fatalf("lawSpyTB TempDir was not removed by Cleanup: err=%v", err)
	}

	for _, exitCase := range []struct {
		name string
		fn   func(*lawSpyTB)
		want string
	}{
		{"Fatal", func(s *lawSpyTB) { s.Fatal("fatal-msg") }, "fatal-msg"},
		{"Fatalf", func(s *lawSpyTB) { s.Fatalf("fatalf-%d", 7) }, "fatalf-7"},
		{"FailNow", func(s *lawSpyTB) { s.FailNow() }, ""},
	} {
		sExit := newLawSpyTB(baseTemp, "Exit_"+exitCase.name)
		fellThrough := false
		ch := make(chan struct{})
		go func() {
			defer close(ch)
			exitCase.fn(sExit)
			fellThrough = true
		}()
		<-ch
		if fellThrough || !sExit.Failed() {
			t.Fatalf("%s: fellThrough=%v failed=%v", exitCase.name, fellThrough, sExit.Failed())
		}
		if exitCase.want != "" && !strings.Contains(sExit.joinedErrors(), exitCase.want) {
			t.Fatalf("%s: errors=%q missing %q", exitCase.name, sExit.joinedErrors(), exitCase.want)
		}
	}

	var nilCleanupPanicked bool
	func() {
		defer func() {
			if recover() != nil {
				nilCleanupPanicked = true
			}
		}()
		spy.Cleanup(nil)
	}()
	if !nilCleanupPanicked {
		t.Fatalf("lawSpyTB Cleanup(nil) did not panic")
	}

	// 2. Direct fault injection on auditDiffDuality:
	goodIntDiff := func(a, b int) string {
		if a == b {
			return ""
		}
		return "diff"
	}
	recPassDiff := &auditRecorder{}
	auditDiffDuality(recPassDiff, "goodDiff", goodIntDiff, [][2]int{{1, 1}}, [][2]int{{1, 2}})
	if recPassDiff.failed() {
		t.Fatalf("auditDiffDuality rejected valid controls: %s", recPassDiff.joined())
	}

	for _, diffFault := range []struct {
		name string
		run  func(*auditRecorder)
		want string
	}{
		{
			name: "nil_diff",
			run: func(r *auditRecorder) {
				auditDiffDuality[int](r, "nilDiff", nil, [][2]int{{1, 1}}, [][2]int{{1, 2}})
			},
			want: "nil diff",
		},
		{
			name: "empty_equal_controls",
			run: func(r *auditRecorder) {
				auditDiffDuality(r, "emptyEq", goodIntDiff, nil, [][2]int{{1, 2}})
			},
			want: "empty equalPairs",
		},
		{
			name: "empty_mismatch_controls",
			run: func(r *auditRecorder) {
				auditDiffDuality(r, "emptyMis", goodIntDiff, [][2]int{{1, 1}}, nil)
			},
			want: "empty mismatchPairs",
		},
		{
			name: "unexpected_mismatch_on_equal",
			run: func(r *auditRecorder) {
				alwaysMismatch := func(_, _ int) string { return "spurious-mismatch" }
				auditDiffDuality(r, "falsePos", alwaysMismatch, [][2]int{{3, 3}}, [][2]int{{3, 4}})
			},
			want: "unexpected mismatch",
		},
		{
			name: "silent_empty_on_mismatch",
			run: func(r *auditRecorder) {
				alwaysEqual := func(_, _ int) string { return "" }
				auditDiffDuality(r, "falseNeg", alwaysEqual, [][2]int{{3, 3}}, [][2]int{{3, 4}})
			},
			want: "silently returned empty diff",
		},
	} {
		rec := &auditRecorder{}
		diffFault.run(rec)
		if !rec.failed() || !strings.Contains(rec.joined(), diffFault.want) {
			t.Fatalf("auditDiffDuality fault %s: failed=%v msg=%q, want %q",
				diffFault.name, rec.failed(), rec.joined(), diffFault.want)
		}
	}

	// 3. Direct fault injection on auditLawOutcomeMatrix:
	validNegs := []negAxiomOutcome{
		{axiom: "ax1", failed: true, diag: "ax1 violated", wantSubstring: "ax1"},
	}
	recLawPass := &auditRecorder{}
	auditLawOutcomeMatrix(recLawPass, "GoodLaw", false, false, "", validNegs)
	if recLawPass.failed() {
		t.Fatalf("auditLawOutcomeMatrix rejected valid matrix: %s", recLawPass.joined())
	}

	for _, lawFault := range []struct {
		name string
		run  func(*auditRecorder)
		want string
	}{
		{
			name: "empty_negative_controls",
			run: func(r *auditRecorder) {
				auditLawOutcomeMatrix(r, "EmptyNeg", false, false, "", nil)
			},
			want: "empty negative-axiom control matrix",
		},
		{
			name: "valid_control_panicked",
			run: func(r *auditRecorder) {
				auditLawOutcomeMatrix(r, "ValidPanic", false, true, "panic: boom", validNegs)
			},
			want: "valid control panicked",
		},
		{
			name: "valid_control_failed",
			run: func(r *auditRecorder) {
				auditLawOutcomeMatrix(r, "ValidFail", true, false, "unexpected failure", validNegs)
			},
			want: "valid control unexpectedly failed",
		},
		{
			name: "empty_axiom_label",
			run: func(r *auditRecorder) {
				auditLawOutcomeMatrix(r, "EmptyAx", false, false, "", []negAxiomOutcome{
					{axiom: "", failed: true, diag: "err"},
				})
			},
			want: "empty axiom label",
		},
		{
			name: "duplicate_axiom_label",
			run: func(r *auditRecorder) {
				auditLawOutcomeMatrix(r, "DupAx", false, false, "", []negAxiomOutcome{
					{axiom: "dup", failed: true, diag: "err1"},
					{axiom: "dup", failed: true, diag: "err2"},
				})
			},
			want: "duplicate negative-control axiom",
		},
		{
			name: "negative_control_panicked_outside_trial",
			run: func(r *auditRecorder) {
				auditLawOutcomeMatrix(r, "NegPanic", false, false, "", []negAxiomOutcome{
					{axiom: "ax1", failed: true, panicked: true, diag: "panic: nil"},
				})
			},
			want: "panicked outside trial",
		},
		{
			name: "negative_control_silently_passed",
			run: func(r *auditRecorder) {
				auditLawOutcomeMatrix(r, "NegSilent", false, false, "", []negAxiomOutcome{
					{axiom: "ax1", failed: false, diag: ""},
				})
			},
			want: "silently passed",
		},
		{
			name: "negative_control_empty_diagnostic",
			run: func(r *auditRecorder) {
				auditLawOutcomeMatrix(r, "NegEmptyDiag", false, false, "", []negAxiomOutcome{
					{axiom: "ax1", failed: true, diag: ""},
				})
			},
			want: "empty diagnostic",
		},
		{
			name: "negative_control_wrong_diagnostic",
			run: func(r *auditRecorder) {
				auditLawOutcomeMatrix(r, "NegWrongDiag", false, false, "", []negAxiomOutcome{
					{axiom: "ax1", failed: true, diag: "other error", wantSubstring: "expected-token"},
				})
			},
			want: "diagnostic missing",
		},
	} {
		rec := &auditRecorder{}
		lawFault.run(rec)
		if !rec.failed() || !strings.Contains(rec.joined(), lawFault.want) {
			t.Fatalf("auditLawOutcomeMatrix fault %s: failed=%v msg=%q, want %q",
				lawFault.name, rec.failed(), rec.joined(), lawFault.want)
		}
	}
}
