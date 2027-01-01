package assay

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"maps"
	"math/rand/v2"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
	"github.com/greatliontech/assay/internal/shrink"
)

type execMode uint8

const (
	modeAuto execMode = iota
	modeMustExhaust
	modeAdaptiveReplay
	modeStrictReplay
	modeMakeFuzz
	modeStandaloneBridge
)

type trialOutcome uint8

const (
	outcomePass trialOutcome = iota
	outcomeDiscard
	outcomeUnexpectedGoexit
	outcomeFail
)

type capturedDraw struct {
	label string
	value string
}

type recordedDiag struct {
	site string
	msg  string
}

type driverTelemetryKind uint8

const (
	driverEvExecuted driverTelemetryKind = iota
	driverEvIneligible
	driverEvEarlyStop
)

type driverTelemetryEvent struct {
	kind     driverTelemetryKind
	phaseIdx int
	opName   string
}

type driverPhaseKey struct {
	driverIdentity string
	invokeStack    string
}

type rawDriverPhase struct {
	layers            []driverLayerID
	siteHint          string
	invokeStack       string
	maxSteps          int
	executed          int
	requireOpsReached bool
	opSpecs           []driverOpSpec
	executedOps       map[string]int
	ineligibleOps     map[string]int
	earlyStops        int
}

type stepAttrFormatter interface {
	formatStepAttr() string
}

type driverAttrFrame struct {
	isInit  bool
	stepIdx int
	cached  string
	fmtAttr stepAttrFormatter
}

func (f driverAttrFrame) resolve() string {
	if f.isInit {
		return "[init invariant] "
	}
	s := f.cached
	if s == "" && f.fmtAttr != nil {
		s = f.fmtAttr.formatStepAttr()
	}
	return "[step #" + strconv.Itoa(f.stepIdx) + ": " + s + "] "
}

type recCeiling struct {
	origin       int
	ceil         int
	branchOrigin int
	branchCeil   int
}

type swarmInst struct {
	trialCtorHash uint64
}

type swarmMaskKey struct {
	inst     *swarmInst
	ctorHash uint64
	arity    int
}

type targetUndoEntry struct {
	label     string
	prevScore float64
	hadPrev   bool
}

// T is the per-trial execution context passed to property functions, [Custom]
// generators, and state-machine callbacks. T implements [TB] without embedding
// [testing.TB] and intentionally omits Skip, Skipf, SkipNow, Skipped, Setenv,
// Chdir, Attr, ArtifactDir, and Parallel while providing [T.TestingTB] for
// helpers that require [testing.TB].
type T struct {
	env            *runnerEnv
	outerTB        TB
	mode           execMode
	standalone     bool
	outerWasFailed bool
	trackPhases    bool
	skipTelemetry  bool
	trialAnchor    uint64
	active         atomic.Bool
	prologueClosed atomic.Bool
	execGuardDepth atomic.Int32

	// Trial-goroutine Choice-IR state.
	rng            *rand.Rand
	walk           *choicetree.WalkCursor
	hintCursor     *shrink.ReplayCursor
	hintEnabled    bool
	hintSpanDepth  int
	adaptive       *shrink.ReplayCursor
	strict         *strictReplayCursor
	fuzz           fuzzDecoder
	tape           shrink.Tape
	recordMeta     bool
	swarmEnabled   bool
	swarmMasks     map[swarmMaskKey][]bool
	permGroupSeq   uint32
	drawDepth      int
	drawCalls      int
	recSpanDepth   int
	recCeilStack   []recCeiling
	recCeilBuf     [16]recCeiling
	spanKindStack  []ir.SpanKind
	spanKindBuf    [16]ir.SpanKind
	choiceScratch  []uint32
	choiceBuf      [16]uint32
	captureDraws   bool
	capturedDraws  []capturedDraw
	shrinkRejected bool
	bodyNormal     bool
	cleanupAborted bool

	// Per-trial state-machine driver accounting and nested unwind frame tracking.
	driverPhases       []rawDriverPhase
	driverEvents       []driverTelemetryEvent
	unwoundScopeDepths []int

	// Mutex-synchronized TB and property state shared with child goroutines.
	mu                    sync.Mutex
	helpers               map[string]struct{}
	logBuf                bytes.Buffer
	failed                bool
	failureCount          int
	errors                []recordedDiag
	cleanups              []func()
	ctx                   context.Context
	cancel                context.CancelFunc
	inCleanup             bool
	fatalExitCount        int
	unexpectedGoexit      bool
	discarded             bool
	discardReason         string
	discardTaint          string
	discardUniqueCollided bool
	filterCapDiscard      bool
	contractErr           string
	replayDivergeMsg      string

	explicitVerdict    string
	hasExplicitVerdict bool
	autoVerdict        verdictKey
	autoDisplaySite    string

	trialLabels     map[string]struct{}
	trialTargets    map[string]float64
	filterDepth     int
	labelUndoLog    []string
	targetUndoLog   []targetUndoEntry
	trialReqReached []string
	onFailure       []func() string
	standaloneFired int
	standaloneDepth int
	activeAttrCount int
	nextAttrSeq     uint64
	driverAttrBuf   [4]driverAttrSlot
	driverAttrSlots []driverAttrSlot
	pendingPanicBuf [4]pendingPanicAttrEntry
	pendingPanics   []pendingPanicAttrEntry
}

type driverAttrSlot struct {
	active bool
	frame  driverAttrFrame
}

type pendingPanicAttrEntry struct {
	sig      [32]byte
	enterSeq uint64
	prefix   string
}

const (
	trialGoroutineEntryFunc  = "github.com/greatliontech/assay.(*T).runTrialGoroutine"
	standaloneScopeEntryFunc = "github.com/greatliontech/assay.(*T).runStandaloneScope"
)

var _ TB = (*T)(nil)

func (t *T) panicIfNil(op string) {
	if t == nil {
		panic("assay: " + op + " called on nil *T")
	}
}

func (t *T) requireActive(op string) {
	t.panicIfNil(op)
	if !t.active.Load() {
		panic("assay: " + op + " called on inactive *T")
	}
}

func (t *T) lockActive(op string) {
	t.panicIfNil(op)
	t.mu.Lock()
	if !t.active.Load() {
		t.mu.Unlock()
		panic("assay: " + op + " called on inactive *T")
	}
}

type trialOutputWriter struct {
	t *T
}

func (w trialOutputWriter) Write(p []byte) (int, error) {
	w.t.requireActive("Output.Write")
	if w.t.standalone {
		return w.t.outerTB.Output().Write(p)
	}
	w.t.mu.Lock()
	defer w.t.mu.Unlock()
	return w.t.logBuf.Write(p)
}

// Helper marks the calling function as a test helper function when resolving
// failure verdict and display call sites. Calling Helper on an inactive *T is
// a no-op.
func (t *T) Helper() {
	if !t.active.Load() {
		return
	}
	if t.standalone {
		t.outerTB.Helper()
		return
	}
	var pcs [16]uintptr
	n := runtime.Callers(1, pcs[:])
	t.recordHelperFromPCs(pcs[:n])
}

func (t *T) recordHelperFromPCs(pcs []uintptr) {
	fn := helperFuncFromPCs(pcs)
	if fn == "" {
		return
	}
	t.mu.Lock()
	if t.helpers == nil {
		t.helpers = make(map[string]struct{}, 4)
	}
	t.helpers[fn] = struct{}{}
	t.mu.Unlock()
}

// Name returns the enclosing outer [TB]'s test name, even after t becomes
// inactive.
func (t *T) Name() string {
	if t.outerTB == nil {
		return ""
	}
	return t.outerTB.Name()
}

// Context returns a trial-scoped context cancelled immediately before
// per-trial Cleanup callbacks execute (returning an already-cancelled context
// if first called inside a Cleanup callback or after trial completion).
func (t *T) Context() context.Context {
	if t.standalone {
		return t.outerTB.Context()
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.ctx == nil {
		parent := context.Background()
		if t.env != nil && t.env.parentCtx != nil {
			parent = t.env.parentCtx
		}
		t.ctx, t.cancel = context.WithCancel(parent)
		if t.inCleanup || !t.active.Load() {
			t.cancel()
		}
	}
	return t.ctx
}

// TempDir creates a fresh, distinct isolated temporary directory removed in
// per-trial Cleanup. Panics if t is inactive.
func (t *T) TempDir() string {
	t.requireActive("TempDir")
	if t.standalone {
		return t.outerTB.TempDir()
	}
	base := t.env.lazyBaseTempDir()
	dir, err := os.MkdirTemp(base, "trial-*")
	if err != nil {
		msg := "TempDir creation failed: " + err.Error()
		if !t.onTrialGoroutine() {
			t.recordContractFailure(msg)
			return ""
		}
		t.failContract(msg)
	}
	t.Cleanup(func() {
		_ = os.RemoveAll(dir)
	})
	return dir
}

// Cleanup registers fn to execute in LIFO order when the trial finishes.
// Panics if fn == nil or t is inactive.
func (t *T) Cleanup(fn func()) {
	if fn == nil {
		panic("assay: Cleanup requires non-nil callback")
	}
	t.requireActive("Cleanup")
	if !t.standalone && !t.checkDrawAllowed() {
		origFn := fn
		fn = func() {
			t.execGuardDepth.Add(1)
			defer t.execGuardDepth.Add(-1)
			origFn()
		}
	}
	if t.standalone {
		t.outerTB.Helper()
		t.outerTB.Cleanup(func() {
			t.outerTB.Helper()
			t.runStandaloneScope(fn)
		})
		return
	}
	t.mu.Lock()
	t.cleanups = append(t.cleanups, fn)
	t.mu.Unlock()
}

// Output returns a mutex-synchronized [io.Writer] buffered with trial logs and
// emitted strictly on the final minimized counterexample. Writing to the
// returned [io.Writer] panics if t is inactive.
func (t *T) Output() io.Writer {
	return trialOutputWriter{t: t}
}

// Log formats its arguments using default formatting and buffers the line for
// failure reporting. Panics if t is inactive.
func (t *T) Log(args ...any) {
	t.requireActive("Log")
	if t.standalone {
		t.outerTB.Helper()
		t.outerTB.Log(args...)
		return
	}
	msg := fmt.Sprintln(args...)
	t.appendLogLine(msg)
}

// Logf formats its arguments according to format and buffers the line for
// failure reporting. Panics if t is inactive.
func (t *T) Logf(format string, args ...any) {
	t.requireActive("Logf")
	if t.standalone {
		t.outerTB.Helper()
		t.outerTB.Logf(format, args...)
		return
	}
	msg := fmt.Sprintf(format, args...)
	if !strings.HasSuffix(msg, "\n") {
		msg += "\n"
	}
	t.appendLogLine(msg)
}

func (t *T) appendLogLine(msg string) {
	t.mu.Lock()
	t.logBuf.WriteString(msg)
	t.mu.Unlock()
}

func (t *T) currentDriverAttrPrefix() string {
	t.mu.Lock()
	if t.activeAttrCount == 0 {
		t.mu.Unlock()
		return ""
	}
	t.mu.Unlock()

	slotIdx, found, onRootG := findStackDriverAttrSlot()
	if found {
		t.mu.Lock()
		frame := t.driverAttrSlots[slotIdx].frame
		t.mu.Unlock()
		return frame.resolve()
	}
	if onRootG {
		return ""
	}
	t.mu.Lock()
	var fallback driverAttrFrame
	hasFallback := false
	if t.activeAttrCount == 1 {
		for i := range t.driverAttrSlots {
			if t.driverAttrSlots[i].active {
				fallback = t.driverAttrSlots[i].frame
				hasFallback = true
				break
			}
		}
	}
	t.mu.Unlock()
	if !hasFallback {
		return ""
	}
	return fallback.resolve()
}

func (t *T) acquireDriverAttrSlotLocked(frame driverAttrFrame) (slotIdx int, enterSeq uint64) {
	t.nextAttrSeq++
	enterSeq = t.nextAttrSeq
	t.activeAttrCount++
	if t.driverAttrSlots == nil {
		t.driverAttrSlots = t.driverAttrBuf[:0]
	}
	for i := range t.driverAttrSlots {
		if !t.driverAttrSlots[i].active {
			t.driverAttrSlots[i] = driverAttrSlot{active: true, frame: frame}
			return i, enterSeq
		}
	}
	slotIdx = len(t.driverAttrSlots)
	t.driverAttrSlots = append(t.driverAttrSlots, driverAttrSlot{active: true, frame: frame})
	return slotIdx, enterSeq
}

func (t *T) recordPendingPanicLocked(sig [32]byte, enterSeq uint64, pfx string) {
	for i := range t.pendingPanics {
		if t.pendingPanics[i].sig == sig {
			if enterSeq > t.pendingPanics[i].enterSeq {
				t.pendingPanics[i].enterSeq = enterSeq
				t.pendingPanics[i].prefix = pfx
			}
			return
		}
	}
	if t.pendingPanics == nil {
		t.pendingPanics = t.pendingPanicBuf[:0]
	}
	t.pendingPanics = append(t.pendingPanics, pendingPanicAttrEntry{
		sig:      sig,
		enterSeq: enterSeq,
		prefix:   pfx,
	})
}

func (t *T) consumePendingPanicPrefixLocked(sig [32]byte) string {
	for i := range t.pendingPanics {
		if t.pendingPanics[i].sig == sig {
			pfx := t.pendingPanics[i].prefix
			last := len(t.pendingPanics) - 1
			t.pendingPanics[i] = t.pendingPanics[last]
			t.pendingPanics[last] = pendingPanicAttrEntry{}
			t.pendingPanics = t.pendingPanics[:last]
			return pfx
		}
	}
	return ""
}

func (t *T) withDriverAttr(frame driverAttrFrame, fn func()) {
	var helperTB TB
	if t.standalone {
		helperTB = t.outerTB
		helperTB.Helper()
	}
	t.mu.Lock()
	slotIdx, enterSeq := t.acquireDriverAttrSlotLocked(frame)
	t.mu.Unlock()

	completedNormally := false
	defer func() {
		if helperTB != nil {
			helperTB.Helper()
		}
		t.mu.Lock()
		popped := t.driverAttrSlots[slotIdx].frame
		t.driverAttrSlots[slotIdx] = driverAttrSlot{}
		t.activeAttrCount--
		t.mu.Unlock()

		if !completedNormally {
			if sig, isPanic := activePanicStackSig(); isPanic {
				pfx := popped.resolve()
				t.mu.Lock()
				t.recordPendingPanicLocked(sig, enterSeq, pfx)
				t.mu.Unlock()
			}
		}
	}()
	if slotIdx == 0 {
		runDriverAttrSlot0(helperTB, fn)
	} else {
		runWithDriverAttrSlot(uint64(slotIdx), helperTB, fn)
	}
	completedNormally = true
}

func (t *T) recordActiveFailure(msg string, fatal, emptyFail bool) {
	pfx := t.currentDriverAttrPrefix()
	if t.standalone {
		t.outerTB.Helper()
		t.markStandaloneFailed()
		if emptyFail && pfx == "" {
			if fatal {
				t.outerTB.FailNow()
			} else {
				t.outerTB.Fail()
			}
			return
		}
		if fatal {
			t.outerTB.Fatal(pfx + msg)
		} else {
			t.outerTB.Error(pfx + msg)
		}
		return
	}
	t.recordReportFailure(pfx + msg)
	if fatal {
		t.exitIntentional(true)
	}
}

// Error records a non-fatal failure on the trial. Panics if t is inactive.
func (t *T) Error(args ...any) {
	t.requireActive("Error")
	if t.standalone {
		t.outerTB.Helper()
	}
	t.recordActiveFailure(strings.TrimSuffix(fmt.Sprintln(args...), "\n"), false, false)
}

// Errorf records a formatted non-fatal failure on the trial. Panics if t is
// inactive.
func (t *T) Errorf(format string, args ...any) {
	t.requireActive("Errorf")
	if t.standalone {
		t.outerTB.Helper()
	}
	t.recordActiveFailure(strings.TrimSuffix(fmt.Sprintf(format, args...), "\n"), false, false)
}

// Fail marks the trial as failed while continuing execution. Panics if t is
// inactive.
func (t *T) Fail() {
	t.requireActive("Fail")
	if t.standalone {
		t.outerTB.Helper()
	}
	t.recordActiveFailure("trial failed via Fail()", false, true)
}

// Failed reports whether the trial has failed, even after t becomes inactive.
func (t *T) Failed() bool {
	if t.standalone {
		t.mu.Lock()
		f := t.failed
		t.mu.Unlock()
		return f || t.outerTB.Failed()
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.failed || t.unexpectedGoexit
}

// Fatal records a failure and unwinds the trial goroutine immediately via
// runtime.Goexit(). Panics if t is inactive.
func (t *T) Fatal(args ...any) {
	t.requireActive("Fatal")
	if t.standalone {
		t.outerTB.Helper()
	}
	t.recordActiveFailure(strings.TrimSuffix(fmt.Sprintln(args...), "\n"), true, false)
}

// Fatalf records a formatted failure and unwinds the trial goroutine
// immediately via runtime.Goexit(). Panics if t is inactive.
func (t *T) Fatalf(format string, args ...any) {
	t.requireActive("Fatalf")
	if t.standalone {
		t.outerTB.Helper()
	}
	t.recordActiveFailure(strings.TrimSuffix(fmt.Sprintf(format, args...), "\n"), true, false)
}

// FailNow marks the trial as failed and unwinds the trial goroutine
// immediately via runtime.Goexit(). Panics if t is inactive.
func (t *T) FailNow() {
	t.requireActive("FailNow")
	if t.standalone {
		t.outerTB.Helper()
	}
	t.recordActiveFailure("trial failed via FailNow()", true, true)
}

// Verdict overrides automatic failure verdict latching for the current trial
// (last call before trial finalization wins). Panics if class == "" or t is inactive.
func (t *T) Verdict(class string) {
	if class == "" {
		panic("assay: Verdict class must not be empty")
	}
	t.lockActive("Verdict")
	if t.mode == modeMakeFuzz || t.standalone {
		t.mu.Unlock()
		return
	}
	t.explicitVerdict = class
	t.hasExplicitVerdict = true
	t.mu.Unlock()
}

// Discard aborts the current trial as inapplicable due to precondition
// rejection and unwinds via runtime.Goexit(). Fails immediately as a
// non-shrinkable contract error if called inside [T.WithoutDraws] or a [Driver]
// executor or invariant callback. Panics if t is nil or inactive.
func (t *T) Discard(reason string) {
	t.requireActive("Discard")
	if !t.checkDrawAllowed() {
		if t.standalone {
			t.outerTB.Helper()
		}
		t.failContract("Discard is forbidden inside Driver executor or invariant callback or WithoutDraws")
		return
	}
	t.mu.Lock()
	if !t.discarded {
		callTaint, disp := captureDiscardCallSites(t.helpers)
		if reason == "" {
			reason = "discard@" + disp
		}
		t.discarded = true
		t.discardReason = reason
		t.discardTaint = callTaint + "\x00" + reason
	}
	t.mu.Unlock()
	t.exitIntentional(false)
}

func (t *T) discardWithOrigin(origin discardOrigin) {
	t.mu.Lock()
	if !t.discarded {
		callTaint, _ := captureDiscardCallSites(t.helpers)
		t.discarded = true
		t.discardReason = origin.reason
		t.discardTaint = callTaint + "\x00" + origin.taintID
		t.discardUniqueCollided = origin.uniqueCollision
	}
	t.mu.Unlock()
	t.exitIntentional(false)
}

// Classify records a boolean coverage label hit for the current trial,
// deduplicated per trial. Panics if label == "" or t is nil or inactive.
func (t *T) Classify(label string, hit bool) {
	if label == "" {
		panic("assay: Classify label must not be empty")
	}
	t.lockActive("Classify")
	if !hit || !t.trackTelemetry() {
		t.mu.Unlock()
		return
	}
	if _, exists := t.trialLabels[label]; !exists {
		if t.trialLabels == nil {
			t.trialLabels = make(map[string]struct{}, 4)
		}
		t.trialLabels[label] = struct{}{}
		if t.filterDepth > 0 {
			t.labelUndoLog = append(t.labelUndoLog, label)
		}
	}
	t.mu.Unlock()
}

// Event is exact shorthand for t.Classify(label, true). Panics if label == "" or t is nil or inactive.
func (t *T) Event(label string) {
	t.Classify(label, true)
}

// HasReached reports whether label has already been recorded on at least one
// prior completed non-discarded trial of the current default-search [Check]
// run. HasReached returns false across [MustExhaust], shrinking, flaky-replay
// verification, ASSAY_REPLAY, [AssertShrinks], [MakeFuzz], and standalone
// [Driver] bridges. Panics if label == "" or t is nil or inactive.
func (t *T) HasReached(label string) bool {
	if label == "" {
		panic("assay: HasReached label must not be empty")
	}
	t.requireActive("HasReached")
	return t.mode == modeAuto && t.env != nil && t.env.hasCommittedLabel(label)
}

// WithoutDraws closes the pre-draw trial prologue and executes fn(t) inside a
// draw-locked scope shared with [Driver] executors and invariants (inheriting
// the guard into any [T.Cleanup] callback registered while active), failing
// immediately as a non-shrinkable contract error if [Gen.Draw], [Driver.Run],
// [Driver.Property], [T.Discard], or [T.RequireReached] is invoked inside fn.
// Panics if t is nil or inactive or fn == nil.
func (t *T) WithoutDraws(fn func(*T)) {
	t.requireActive("WithoutDraws")
	if fn == nil {
		panic("assay: WithoutDraws requires non-nil callback")
	}
	if t.standalone {
		t.outerTB.Helper()
	}
	t.closePrologue()
	t.execGuardDepth.Add(1)
	defer t.execGuardDepth.Add(-1)
	fn(t)
}

// RequireReached registers coverage gates requiring every label in labels to be
// hit on at least one non-discarded trial of a passing search run.
// RequireReached must be called in the deterministic trial prologue before any
// [Gen.Draw], [Driver], or per-trial [T.Cleanup] execution and fails
// immediately as a non-shrinkable contract error otherwise. Panics across all
// modes if len(labels) == 0, any label == "", or t is inactive.
func (t *T) RequireReached(labels ...string) {
	if len(labels) == 0 {
		panic("assay: RequireReached requires at least one label")
	}
	for _, label := range labels {
		if label == "" {
			panic("assay: RequireReached label must not be empty")
		}
	}
	t.lockActive("RequireReached")
	closed := !t.checkDrawAllowed() || t.prologueClosed.Load() || t.inCleanup
	if closed {
		t.mu.Unlock()
		if t.standalone {
			t.outerTB.Helper()
		}
		t.failContract("RequireReached must be called in the trial prologue before any Draw, Driver, or Cleanup execution")
		return
	}
	if (t.mode == modeAuto || t.mode == modeMustExhaust) && !t.standalone && !t.skipTelemetry {
		t.trialReqReached = append(t.trialReqReached, labels...)
	}
	t.mu.Unlock()
}

// Target supplies a quantitative maximization objective for label in default
// search mode, where NaN scores are ignored while finite and +/-Inf scores are
// ordered toward higher values. Panics across all modes if label == "" or t is
// inactive. Fails immediately as a non-shrinkable contract error under
// [MustExhaust] (even if score is NaN), and acts as a no-op during shrinking,
// flaky-replay verification, ASSAY_REPLAY, [MakeFuzz], and standalone [TB]
// execution.
func (t *T) Target(label string, score float64) {
	if label == "" {
		panic("assay: Target label must not be empty")
	}
	t.requireActive("Target")
	if t.mode == modeMustExhaust {
		t.failContract("t.Target(" + label + ") is forbidden under MustExhaust")
	}
	if t.mode != modeAuto || t.standalone {
		return
	}
	t.mu.Lock()
	prevScore, hadPrev := t.trialTargets[label]
	t.trialTargets = shrink.RecordTrialScore(t.trialTargets, label, score)
	if t.filterDepth > 0 {
		if newScore, hasNow := t.trialTargets[label]; hasNow && (!hadPrev || newScore != prevScore) {
			t.targetUndoLog = append(t.targetUndoLog, targetUndoEntry{
				label:     label,
				prevScore: prevScore,
				hadPrev:   hadPrev,
			})
		}
	}
	t.mu.Unlock()
}

// OnFailure registers fn to produce additional diagnostic text if the trial
// becomes the final verified counterexample. Panics if fn == nil or t is inactive.
func (t *T) OnFailure(fn func() string) {
	if fn == nil {
		panic("assay: OnFailure requires non-nil callback")
	}
	t.lockActive("OnFailure")
	t.onFailure = append(t.onFailure, fn)
	t.mu.Unlock()
}

// FlushRepro immediately flushes a copy-pasteable ASSAY_REPLAY="assay1:..."
// prefix-token reproduction command and top-level drawn-value summary to the
// eager output sink during top-level search trials and ASSAY_REPLAY (acting as
// a no-op during shrinking, flaky-replay verification, [MakeFuzz], and
// standalone [TB] execution). Panics if t is inactive.
func (t *T) FlushRepro() {
	t.lockActive("FlushRepro")
	if t.standalone || t.mode == modeAdaptiveReplay || t.mode == modeMakeFuzz {
		t.mu.Unlock()
		return
	}
	if t.mode == modeStrictReplay && t.strict != nil && t.strict.isFlakyCheck {
		t.mu.Unlock()
		return
	}
	// Snapshot current recorded events safely under t.mu.
	evs := ir.CloneEvents(t.tape.Events)
	t.mu.Unlock()
	t.env.writeFlushRepro(evs)
}

const (
	testingTBSkipContractMsg = "skipping the outer test is forbidden inside a property trial, skip on the outer *testing.T before Check or call (*assay.T).Discard to reject an inapplicable trial input"
)

// TestingTB returns a [testing.TB] adapter over t for helpers that require the
// standard-library [testing.TB] interface. The returned adapter forwards all 15
// [TB] methods directly to t (preserving [T.Helper] attribution, per-trial
// [T.TempDir], [T.Context], and [T.Cleanup] isolation, and [Driver] diagnostic
// prefixes), implements Skipped as the read-only dual of [T.Failed] (callable
// even after t becomes inactive, returning true strictly during teardown of an
// unshadowed [T.Discard] trial or when an unfailed standalone outer [TB]
// reports Skipped), and fails immediately as a non-shrinkable contract error
// if Skip, Skipf, SkipNow, Setenv, Chdir, Attr, or ArtifactDir is called.
// Panics if t is nil or inactive.
func (t *T) TestingTB() testing.TB {
	t.requireActive("TestingTB")
	var h tbHelper = trialTBHelper{at: t}
	if t.standalone {
		h = t.outerTB
	}
	return testingTBBridge{tbHelper: h, at: t}
}

type stdTBSeal struct {
	testing.TB
}

type tbHelper interface {
	Helper()
}

type trialTBHelper struct {
	at *T
}

func (h trialTBHelper) Helper() {
	h.at.Helper()
}

type testingTBBridge struct {
	stdTBSeal
	tbHelper
	at *T
}

var _ testing.TB = testingTBBridge{}

func (b testingTBBridge) Name() string {
	return b.at.Name()
}

func (b testingTBBridge) Context() context.Context {
	return b.at.Context()
}

func (b testingTBBridge) TempDir() string {
	return b.at.TempDir()
}

func (b testingTBBridge) Cleanup(fn func()) {
	if b.at != nil && b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.Cleanup(fn)
}

func (b testingTBBridge) Output() io.Writer {
	return b.at.Output()
}

func (b testingTBBridge) Log(args ...any) {
	if b.at != nil && b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.Log(args...)
}

func (b testingTBBridge) Logf(format string, args ...any) {
	if b.at != nil && b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.Logf(format, args...)
}

func (b testingTBBridge) Error(args ...any) {
	if b.at != nil && b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.Error(args...)
}

func (b testingTBBridge) Errorf(format string, args ...any) {
	if b.at != nil && b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.Errorf(format, args...)
}

func (b testingTBBridge) Fail() {
	if b.at != nil && b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.Fail()
}

func (b testingTBBridge) FailNow() {
	if b.at != nil && b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.FailNow()
}

func (b testingTBBridge) Failed() bool {
	return b.at.Failed()
}

func (b testingTBBridge) Fatal(args ...any) {
	if b.at != nil && b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.Fatal(args...)
}

func (b testingTBBridge) Fatalf(format string, args ...any) {
	if b.at != nil && b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.Fatalf(format, args...)
}

func (b testingTBBridge) Skipped() bool {
	if b.at == nil {
		panic("assay: TestingTB.Skipped called on nil *T")
	}
	if b.at.standalone {
		if sk, ok := b.at.outerTB.(interface{ Skipped() bool }); ok {
			return !b.at.Failed() && sk.Skipped()
		}
		return false
	}
	b.at.mu.Lock()
	defer b.at.mu.Unlock()
	return !b.at.failed && !b.at.unexpectedGoexit && b.at.discarded
}

func (b testingTBBridge) Skip(args ...any) {
	_ = args
	b.at.requireActive("TestingTB.Skip")
	if b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.failContract("TestingTB.Skip: " + testingTBSkipContractMsg)
}

func (b testingTBBridge) Skipf(format string, args ...any) {
	_, _ = format, args
	b.at.requireActive("TestingTB.Skipf")
	if b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.failContract("TestingTB.Skipf: " + testingTBSkipContractMsg)
}

func (b testingTBBridge) SkipNow() {
	b.at.requireActive("TestingTB.SkipNow")
	if b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.failContract("TestingTB.SkipNow: " + testingTBSkipContractMsg)
}

func (b testingTBBridge) Setenv(key, value string) {
	_, _ = key, value
	b.at.requireActive("TestingTB.Setenv")
	if b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.failContract("TestingTB.Setenv: process environment mutation violates per-trial isolation, configure the outer *testing.T before Check or pass explicit configuration")
}

func (b testingTBBridge) Chdir(dir string) {
	_ = dir
	b.at.requireActive("TestingTB.Chdir")
	if b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.failContract("TestingTB.Chdir: process working-directory mutation violates per-trial isolation, use per-trial TempDir() paths or configure the outer *testing.T before Check")
}

func (b testingTBBridge) Attr(key, value string) {
	_, _ = key, value
	b.at.requireActive("TestingTB.Attr")
	if b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.failContract("TestingTB.Attr: outer test attributes cannot be isolated across search and shrink trials, call (*testing.T).Attr outside Check")
}

func (b testingTBBridge) ArtifactDir() string {
	b.at.requireActive("TestingTB.ArtifactDir")
	if b.at.standalone {
		b.at.outerTB.Helper()
	}
	b.at.failContract("TestingTB.ArtifactDir: outer test artifact directories are shared across trials, use TempDir() for per-trial scratch directories or call (*testing.T).ArtifactDir outside Check")
	return ""
}

func (t *T) markShrinkRejected() {
	t.mu.Lock()
	t.shrinkRejected = true
	t.mu.Unlock()
}

func (t *T) markStandaloneFailed() {
	t.mu.Lock()
	t.failed = true
	t.mu.Unlock()
}

func (t *T) flushStandaloneOnFailure() {
	t.outerTB.Helper()
	t.mu.Lock()
	if !t.failed && !t.outerWasFailed && t.outerTB.Failed() {
		t.failed = true
	}
	if !t.failed || t.standaloneFired >= len(t.onFailure) {
		t.mu.Unlock()
		return
	}
	cbs := slices.Clone(t.onFailure[t.standaloneFired:])
	t.standaloneFired = len(t.onFailure)
	t.mu.Unlock()
	for _, out := range invokeOnFailureCallbacks(cbs) {
		if out != "" {
			t.outerTB.Logf("%s", out)
		}
	}
}

func (t *T) recordReportFailure(msg string) {
	t.mu.Lock()
	innermost, nonHelper, display := captureReportSites(t.helpers)
	t.failed = true
	t.failureCount++
	t.errors = append(t.errors, recordedDiag{site: display, msg: msg})
	if t.autoVerdict.kind == verdictNone {
		t.autoVerdict = verdictKey{
			kind:      verdictReport,
			innermost: innermost,
			nonHelper: nonHelper,
		}
		t.autoDisplaySite = display
	}
	t.mu.Unlock()
}

func (t *T) recordPanic(val any, pcs []uintptr) {
	t.mu.Lock()
	site, typeName, display := capturePanicIdentity(val, pcs, t.helpers)
	var pfx string
	if len(t.pendingPanics) > 0 {
		if sig, ok := panicStackSigFromPCs(pcs); ok {
			pfx = t.consumePendingPanicPrefixLocked(sig)
		}
	}
	t.failed = true
	t.failureCount++
	t.errors = append(t.errors, recordedDiag{site: display, msg: pfx + formatPanicMessage(val)})
	if t.autoVerdict.kind == verdictNone {
		t.autoVerdict = verdictKey{
			kind:      verdictPanic,
			panicSite: site,
			panicType: typeName,
		}
		t.autoDisplaySite = display
	}
	t.mu.Unlock()
}

func (t *T) recordUnexpectedGoexit() {
	t.mu.Lock()
	t.unexpectedGoexit = true
	t.failureCount++
	t.errors = append(t.errors, recordedDiag{msg: "unexpected runtime.Goexit() in trial or cleanup"})
	if t.autoVerdict.kind == verdictNone {
		t.autoVerdict = verdictKey{kind: verdictUnexpectedGoexit}
	}
	t.mu.Unlock()
}

func (t *T) recordContractFailure(msg string) {
	t.mu.Lock()
	if t.contractErr == "" {
		t.contractErr = msg
	}
	t.failed = true
	t.failureCount++
	t.mu.Unlock()
}

func (t *T) failContract(msg string) {
	if t.standalone {
		t.outerTB.Helper()
		t.markStandaloneFailed()
		t.outerTB.Fatalf("assay: contract error: %s", msg)
		return
	}
	t.recordContractFailure(msg)
	t.exitIntentional(true)
}

func (t *T) abortReplayDivergence(msg string) {
	t.mu.Lock()
	if t.replayDivergeMsg == "" {
		t.replayDivergeMsg = msg
	}
	t.mu.Unlock()
	t.exitIntentional(false)
}

func (t *T) onTrialGoroutine() bool {
	return isOnTrialGoroutine()
}

type scopeMark struct {
	failures   int
	fatalExits int
}

func (t *T) markScope() scopeMark {
	t.mu.Lock()
	m := scopeMark{
		failures:   t.failureCount,
		fatalExits: t.fatalExitCount,
	}
	t.mu.Unlock()
	return m
}

//go:noinline
func (t *T) exitIntentional(isFatal bool) {
	if isFatal && t.onTrialGoroutine() {
		t.mu.Lock()
		t.fatalExitCount++
		t.mu.Unlock()
	}
	runtime.Goexit()
}

func (t *T) enterUnwindScope(scopeFunc string) {
	if len(t.unwoundScopeDepths) == 0 {
		return
	}
	curDepth := 0
	walkStackFramesFrom(3, func(fr runtime.Frame) bool {
		if curDepth > 0 || fr.Function == scopeFunc {
			curDepth++
		}
		return true
	})
	dst := t.unwoundScopeDepths[:0]
	for _, d := range t.unwoundScopeDepths {
		if d < curDepth {
			dst = append(dst, d)
		}
	}
	t.unwoundScopeDepths = dst
}

// scopeFailed reports whether the scope entered at mark inside scopeFunc
// recorded any new failure or is currently unwinding via an unrecovered panic
// or unexpected runtime.Goexit() while active == true.
func (t *T) scopeFailed(mark scopeMark, active bool, scopeFunc string) bool {
	if t.markScope().failures > mark.failures {
		return true
	}
	if !active {
		return false
	}
	sawPanic, sawUnexp := inspectScopeUnwind(&t.unwoundScopeDepths, scopeFunc)
	return sawPanic || sawUnexp
}

// scopeShouldRejectIncompleteSteps reports whether an unwinding adaptive-step
// scope (!completed) aborted without any in-scope unrecovered panic,
// unexpected runtime.Goexit(), or Fatal/contract abort.
func (t *T) scopeShouldRejectIncompleteSteps(mark scopeMark, scopeFunc string) bool {
	sawPanic, sawUnexp := inspectScopeUnwind(&t.unwoundScopeDepths, scopeFunc)
	return !sawPanic && !sawUnexp && t.markScope().fatalExits == mark.fatalExits
}

//go:noinline
func (t *T) runAdaptiveStepLoop(minSteps int, body func(executed *int)) int {
	t.enterUnwindScope(adaptiveStepLoopFunc)
	executed := 0
	loopCompleted := false
	mark := t.markScope()
	defer func() {
		if !loopCompleted {
			shouldReject := t.scopeShouldRejectIncompleteSteps(mark, adaptiveStepLoopFunc)
			if executed < minSteps && shouldReject {
				t.markShrinkRejected()
			}
		}
	}()
	body(&executed)
	loopCompleted = true
	return executed
}

func (t *T) cancelContextForCleanup() {
	t.mu.Lock()
	t.inCleanup = true
	t.prologueClosed.Store(true)
	cancel := t.cancel
	t.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func (t *T) popCleanup() (func(), bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	n := len(t.cleanups)
	if n == 0 {
		return nil, false
	}
	fn := t.cleanups[n-1]
	t.cleanups[n-1] = nil
	t.cleanups = t.cleanups[:n-1]
	return fn, true
}

func (t *T) runOneStep(fn func()) (completedNormally bool) {
	var panicked, unexpectedGoexit bool
	var pVal any
	var pPCs []uintptr
	defer func() {
		if completedNormally || panicked {
			t.unwoundScopeDepths = t.unwoundScopeDepths[:0]
		}
		if panicked {
			t.recordPanic(pVal, pPCs)
		} else if unexpectedGoexit {
			t.recordUnexpectedGoexit()
		}
	}()
	observeStep(fn, &completedNormally, &panicked, &unexpectedGoexit, &pVal, &pPCs)
	return completedNormally
}

func (t *T) drainCleanupsRecursive() {
	fn, ok := t.popCleanup()
	if !ok {
		return
	}
	stepNormal := false
	defer func() {
		if !stepNormal {
			t.cleanupAborted = true
		}
		t.drainCleanupsRecursive()
	}()
	stepNormal = t.runOneStep(fn)
}

type trialResult struct {
	outcome               trialOutcome
	isPrefix              bool
	verdict               verdictKey
	displaySite           string
	errors                []recordedDiag
	logs                  string
	onFailure             []func() string
	capturedDraws         []capturedDraw
	tape                  shrink.Tape
	drawCalls             int
	wasDiscarded          bool
	discardReason         string
	discardTaint          string
	discardUniqueCollided bool
	filterCapDiscard      bool
	contractErr           string
	replayDivergeMsg      string
	shrinkRejected        bool
	labels                []string
	targets               map[string]float64
	reqReached            []string
	trialAnchor           uint64
	driverPhases          []rawDriverPhase
	driverExecuted        map[string]int
	driverInelig          map[string]int
	driverEarly           int
}

type trialSpec struct {
	mode          execMode
	rng           *rand.Rand
	walk          *choicetree.WalkCursor
	hintCursor    *shrink.ReplayCursor
	adaptive      *shrink.ReplayCursor
	strict        *strictReplayCursor
	fuzz          fuzzDecoder
	recordMeta    bool
	swarmEnabled  bool
	captureDraws  bool
	trackPhases   bool
	skipTelemetry bool
}

func (env *runnerEnv) runOneTrial(spec trialSpec, prop func(*T)) trialResult {
	var anchorID uint64
	if spec.trackPhases {
		anchorID = deriveTrialAnchor(env.runNonce, env.nextTrialSeq.Add(1))
	}
	var initTape shrink.Tape
	if spec.mode != modeMakeFuzz {
		initTape = env.takeScratchTape(spec.recordMeta)
	}
	at := &T{
		env:           env,
		outerTB:       env.outerTB,
		mode:          spec.mode,
		trackPhases:   spec.trackPhases,
		skipTelemetry: spec.skipTelemetry,
		trialAnchor:   anchorID,
		rng:           spec.rng,
		walk:          spec.walk,
		hintCursor:    spec.hintCursor,
		hintEnabled:   spec.hintCursor != nil,
		adaptive:      spec.adaptive,
		strict:        spec.strict,
		fuzz:          spec.fuzz,
		tape:          initTape,
		recordMeta:    spec.recordMeta,
		swarmEnabled:  spec.swarmEnabled,
		captureDraws:  spec.captureDraws,
	}
	at.recCeilStack = at.recCeilBuf[:0]
	at.spanKindStack = at.spanKindBuf[:0]
	at.choiceScratch = at.choiceBuf[:0]
	at.active.Store(true)

	done := make(chan struct{})
	go at.runTrialGoroutine(prop, done)
	<-done

	return at.finalizeTrial(at.bodyNormal && !at.cleanupAborted)
}

func (t *T) runTrialLifecycle(prop func(*T)) {
	defer func() {
		t.cancelContextForCleanup()
		t.drainCleanupsRecursive()
	}()
	t.bodyNormal = t.runOneStep(func() {
		prop(t)
	})
}

//go:noinline
func (t *T) runTrialGoroutine(prop func(*T), done chan<- struct{}) {
	defer close(done)
	if t.trialAnchor != 0 {
		runWithTrialAnchor(t.trialAnchor, func() {
			t.runTrialLifecycle(prop)
		})
		return
	}
	runTrialAnchorBoundary(func() {
		t.runTrialLifecycle(prop)
	})
}

func (t *T) finalizeTrial(completedNormally bool) trialResult {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.active.Store(false)
	resTape := t.tape
	t.tape = shrink.Tape{}

	var outcome trialOutcome
	switch {
	case t.failed:
		outcome = outcomeFail
	case t.unexpectedGoexit:
		outcome = outcomeUnexpectedGoexit
	case t.discarded:
		outcome = outcomeDiscard
	default:
		outcome = outcomePass
	}

	verdict := t.autoVerdict
	if t.hasExplicitVerdict {
		verdict = verdictKey{kind: verdictExplicit, explicit: t.explicitVerdict}
	}

	var labels []string
	if len(t.trialLabels) > 0 {
		labels = make([]string, 0, len(t.trialLabels))
		for k := range t.trialLabels {
			labels = append(labels, k)
		}
		slices.Sort(labels)
	}
	var reqReached []string
	if len(t.trialReqReached) > 0 {
		reqReached = slices.Clone(t.trialReqReached)
	}

	phases := slices.Clone(t.driverPhases)
	var driverExecuted map[string]int
	var driverInelig map[string]int
	driverEarly := 0
	for _, ev := range t.driverEvents {
		switch ev.kind {
		case driverEvExecuted:
			if driverExecuted == nil {
				driverExecuted = make(map[string]int, 4)
			}
			driverExecuted[ev.opName]++
			if ev.phaseIdx >= 0 && ev.phaseIdx < len(phases) && phases[ev.phaseIdx].requireOpsReached {
				if phases[ev.phaseIdx].executedOps == nil {
					phases[ev.phaseIdx].executedOps = make(map[string]int, len(phases[ev.phaseIdx].opSpecs))
				}
				phases[ev.phaseIdx].executedOps[ev.opName]++
			}
		case driverEvIneligible:
			if driverInelig == nil {
				driverInelig = make(map[string]int, 4)
			}
			driverInelig[ev.opName]++
			if ev.phaseIdx >= 0 && ev.phaseIdx < len(phases) && phases[ev.phaseIdx].requireOpsReached {
				if phases[ev.phaseIdx].ineligibleOps == nil {
					phases[ev.phaseIdx].ineligibleOps = make(map[string]int, len(phases[ev.phaseIdx].opSpecs))
				}
				phases[ev.phaseIdx].ineligibleOps[ev.opName]++
			}
		case driverEvEarlyStop:
			driverEarly++
			if ev.phaseIdx >= 0 && ev.phaseIdx < len(phases) && phases[ev.phaseIdx].requireOpsReached {
				phases[ev.phaseIdx].earlyStops++
			}
		}
	}

	return trialResult{
		outcome:               outcome,
		isPrefix:              !completedNormally || len(t.spanKindStack) > 0,
		verdict:               verdict,
		displaySite:           t.autoDisplaySite,
		errors:                slices.Clone(t.errors),
		logs:                  t.logBuf.String(),
		onFailure:             slices.Clone(t.onFailure),
		capturedDraws:         slices.Clone(t.capturedDraws),
		tape:                  resTape,
		drawCalls:             t.drawCalls,
		wasDiscarded:          t.discarded,
		discardReason:         t.discardReason,
		discardTaint:          t.discardTaint,
		discardUniqueCollided: t.discardUniqueCollided,
		filterCapDiscard:      t.filterCapDiscard,
		contractErr:           t.contractErr,
		replayDivergeMsg:      t.replayDivergeMsg,
		shrinkRejected:        t.shrinkRejected,
		labels:                labels,
		targets:               maps.Clone(t.trialTargets),
		reqReached:            reqReached,
		trialAnchor:           t.trialAnchor,
		driverPhases:          phases,
		driverExecuted:        driverExecuted,
		driverInelig:          driverInelig,
		driverEarly:           driverEarly,
	}
}

//go:noinline
func (t *T) runStandaloneScope(fn func()) {
	t.outerTB.Helper()
	t.mu.Lock()
	if t.standaloneDepth == 0 {
		t.outerWasFailed = t.outerTB.Failed() && !t.failed
	}
	t.standaloneDepth++
	t.active.Store(true)
	t.mu.Unlock()

	completedNormally := false
	defer func() {
		t.outerTB.Helper()
		t.mu.Lock()
		t.standaloneDepth--
		isOutermost := t.standaloneDepth == 0
		if isOutermost {
			t.active.Store(false)
		}
		t.mu.Unlock()

		if !completedNormally && isOutermost {
			if sig, isPanic := activePanicStackSig(); isPanic {
				pVal := recover()
				t.mu.Lock()
				pfx := t.consumePendingPanicPrefixLocked(sig)
				t.mu.Unlock()
				t.markStandaloneFailed()
				if pfx != "" {
					t.outerTB.Helper()
					t.outerTB.Errorf("%s%s", pfx, formatPanicMessage(pVal))
				}
				t.flushStandaloneOnFailure()
				panic(pVal)
			}
			skipped := false
			if sk, ok := t.outerTB.(interface{ Skipped() bool }); ok && sk.Skipped() {
				skipped = true
			}
			if !skipped {
				t.markStandaloneFailed()
			}
		}
		if isOutermost {
			t.flushStandaloneOnFailure()
		}
	}()
	fn()
	completedNormally = true
}

// runWithExecutorTB executes fn under a draw-free, discard-free *T around tb
// for Driver executor and invariant callbacks across all four execution modes.
func runWithExecutorTB(tb TB, fn func(*T)) {
	if tb == nil {
		panic("assay: Driver callback requires non-nil TB")
	}
	if fn == nil {
		panic("assay: Driver callback requires non-nil function")
	}
	if existing, ok := unwrapAssayT(tb); ok {
		if existing == nil || !existing.active.Load() {
			panic("assay: Driver callback invoked with nil or inactive *assay.T")
		}
		if existing.standalone {
			existing.outerTB.Helper()
		}
		existing.WithoutDraws(fn)
		return
	}
	tb.Helper()
	st := &T{
		outerTB:    tb,
		mode:       modeStandaloneBridge,
		standalone: true,
	}
	st.closePrologue()
	st.execGuardDepth.Store(1)
	st.runStandaloneScope(func() {
		tb.Helper()
		fn(st)
	})
}
