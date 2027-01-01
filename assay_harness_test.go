package assay

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
)

type l2FailReporter interface {
	Helper()
	Fatalf(format string, args ...any)
}

type l2AuditAbort struct{}

type capturingL2Reporter struct {
	failed bool
	msg    string
}

func (r *capturingL2Reporter) Helper() {}

func (r *capturingL2Reporter) Fatalf(format string, args ...any) {
	r.failed = true
	r.msg = fmt.Sprintf(format, args...)
	panic(l2AuditAbort{})
}

func runL2AuditCapture(fn func(r l2FailReporter)) (failed bool, msg string) {
	var rep capturingL2Reporter
	defer func() {
		if rec := recover(); rec != nil {
			if _, ok := rec.(l2AuditAbort); !ok {
				panic(rec)
			}
		}
		failed = rep.failed
		msg = rep.msg
	}()
	fn(&rep)
	return false, ""
}

type spyEvent struct {
	kind        string
	msg         string
	site        string
	inAssayProd bool
}

// spyTB is a thread-safe, hermetic implementation of assay.TB for positive and
// negative runner, HealthCheck, replay, and lifecycle tests, modeling Go's
// testing.TB Helper() call-site resolution and unified chronological output.
type spyTB struct {
	parent      testing.TB
	name        string
	ctx         context.Context
	failTempDir bool

	mu          sync.Mutex
	failed      bool
	skipped     bool
	helperPCBuf [16]uintptr
	helperPCs   []uintptr
	helperFuncs map[string]struct{}
	events      []spyEvent
	logs        []string
	errors      []string
	cleanups    []func()
	outBuf      bytes.Buffer
	tempRoot    string
}

func newSpyTB(parent testing.TB, name string) *spyTB {
	ctx := context.Background()
	if parent != nil {
		ctx = parent.Context()
	}
	return &spyTB{
		parent: parent,
		name:   name,
		ctx:    ctx,
	}
}

type spyOutputWriter struct {
	s *spyTB
}

func (w spyOutputWriter) Write(p []byte) (int, error) {
	w.s.mu.Lock()
	defer w.s.mu.Unlock()
	w.s.events = append(w.s.events, spyEvent{
		kind: "output",
		msg:  strings.TrimSuffix(string(p), "\n"),
	})
	return w.s.outBuf.Write(p)
}

func (s *spyTB) Helper() {
	var pcs [1]uintptr
	n := runtime.Callers(2, pcs[:])
	if n == 0 {
		return
	}
	pc := pcs[0]
	s.mu.Lock()
	if s.helperPCs == nil {
		s.helperPCs = s.helperPCBuf[:0]
	}
	if !slices.Contains(s.helperPCs, pc) {
		s.helperPCs = append(s.helperPCs, pc)
	}
	s.mu.Unlock()
}

func (s *spyTB) flushHelperPCsLocked() {
	if len(s.helperPCs) == 0 {
		return
	}
	if s.helperFuncs == nil {
		s.helperFuncs = make(map[string]struct{}, 8)
	}
	var onePC [1]uintptr
	for _, pc := range s.helperPCs {
		onePC[0] = pc
		fr, _ := runtime.CallersFrames(onePC[:]).Next()
		if fr.Function != "" {
			s.helperFuncs[fr.Function] = struct{}{}
		}
	}
	s.helperPCs = s.helperPCs[:0]
}

// resolveOuterCallerLocked reproduces testing.TB's Helper()-skipping frame
// walk (caller must hold s.mu).
func (s *spyTB) resolveOuterCallerLocked() (site string, inAssayProd bool) {
	s.flushHelperPCsLocked()
	var pcs [48]uintptr
	n := runtime.Callers(3, pcs[:])
	if n == 0 {
		return "unknown:0", false
	}
	frames := runtime.CallersFrames(pcs[:n])
	for {
		fr, more := frames.Next()
		if strings.HasPrefix(fr.Function, "runtime.") || strings.Contains(fr.Function, "(*spyTB).") {
			if !more {
				break
			}
			continue
		}
		if _, ok := s.helperFuncs[fr.Function]; ok {
			if !more {
				break
			}
			continue
		}
		return fr.Function + "@" + filepath.Base(fr.File) + ":" + strconv.Itoa(fr.Line), isAssayProdFrame(fr)
	}
	return "unknown:0", false
}

func (s *spyTB) Name() string { return s.name }

func (s *spyTB) Context() context.Context { return s.ctx }

func (s *spyTB) TempDir() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.failTempDir {
		return "/nonexistent-assay-temp-root-dir/missing-child"
	}
	if s.tempRoot == "" {
		if s.parent != nil {
			s.tempRoot = s.parent.TempDir()
		} else {
			dir, err := os.MkdirTemp("", "assay-spy-*")
			if err != nil {
				panic(err)
			}
			s.tempRoot = dir
		}
	}
	dir, err := os.MkdirTemp(s.tempRoot, "sub-*")
	if err != nil {
		panic(err)
	}
	return dir
}

func (s *spyTB) Cleanup(fn func()) {
	if fn == nil {
		panic("spyTB: nil Cleanup")
	}
	s.mu.Lock()
	s.cleanups = append(s.cleanups, fn)
	s.mu.Unlock()
}

func (s *spyTB) runCleanups() {
	for {
		s.mu.Lock()
		n := len(s.cleanups)
		if n == 0 {
			s.mu.Unlock()
			return
		}
		fn := s.cleanups[n-1]
		s.cleanups = s.cleanups[:n-1]
		s.mu.Unlock()
		fn()
	}
}

func (s *spyTB) Output() io.Writer { return spyOutputWriter{s: s} }

func (s *spyTB) recordLog(msg string) {
	s.mu.Lock()
	site, inProd := s.resolveOuterCallerLocked()
	s.logs = append(s.logs, msg)
	s.events = append(s.events, spyEvent{
		kind:        "log",
		msg:         msg,
		site:        site,
		inAssayProd: inProd,
	})
	s.mu.Unlock()
}

func (s *spyTB) recordError(kind, msg string) {
	s.mu.Lock()
	site, inProd := s.resolveOuterCallerLocked()
	s.failed = true
	if msg != "" {
		s.errors = append(s.errors, msg)
	}
	s.events = append(s.events, spyEvent{
		kind:        kind,
		msg:         msg,
		site:        site,
		inAssayProd: inProd,
	})
	s.mu.Unlock()
}

func (s *spyTB) Log(args ...any) {
	s.recordLog(strings.TrimSuffix(fmt.Sprintln(args...), "\n"))
}

func (s *spyTB) Logf(format string, args ...any) {
	s.recordLog(strings.TrimSuffix(fmt.Sprintf(format, args...), "\n"))
}

func (s *spyTB) Error(args ...any) {
	s.recordError("error", strings.TrimSuffix(fmt.Sprintln(args...), "\n"))
}

func (s *spyTB) Errorf(format string, args ...any) {
	s.recordError("error", strings.TrimSuffix(fmt.Sprintf(format, args...), "\n"))
}

func (s *spyTB) Fail() {
	s.recordError("fail", "")
}

func (s *spyTB) Failed() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.failed
}

func (s *spyTB) Fatal(args ...any) {
	s.recordError("fatal", strings.TrimSuffix(fmt.Sprintln(args...), "\n"))
	runtime.Goexit()
}

func (s *spyTB) Fatalf(format string, args ...any) {
	s.recordError("fatal", strings.TrimSuffix(fmt.Sprintf(format, args...), "\n"))
	runtime.Goexit()
}

func (s *spyTB) FailNow() {
	s.recordError("failnow", "")
	runtime.Goexit()
}

func (s *spyTB) SkipNow() {
	s.mu.Lock()
	s.skipped = true
	s.mu.Unlock()
	runtime.Goexit()
}

func (s *spyTB) Skipped() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.skipped
}

func (s *spyTB) resetForBench() {
	s.failed = false
	s.skipped = false
	s.events = s.events[:0]
	s.logs = s.logs[:0]
	s.errors = s.errors[:0]
	s.cleanups = s.cleanups[:0]
	s.outBuf.Reset()
	s.helperPCs = s.helperPCs[:0]
	clear(s.helperFuncs)
}

func (s *spyTB) joinedErrors() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return strings.Join(s.errors, "\n")
}

func (s *spyTB) joinedLogs() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	var parts []string
	if len(s.logs) > 0 {
		parts = append(parts, strings.Join(s.logs, "\n"))
	}
	if out := strings.TrimSuffix(s.outBuf.String(), "\n"); out != "" {
		parts = append(parts, out)
	}
	return strings.Join(parts, "\n")
}

func (s *spyTB) auditCallerSitesExternal(r l2FailReporter) {
	r.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	for i, ev := range s.events {
		if ev.inAssayProd {
			r.Fatalf("spyTB %q event #%d (%s %q) leaked internal assay caller frame %s (missing outerTB.Helper())",
				s.name, i, ev.kind, ev.msg, ev.site)
		}
	}
}

func (s *spyTB) requireCallerSitesExternal(t *testing.T) {
	t.Helper()
	s.auditCallerSitesExternal(t)
}

type spyFailKind uint8

const (
	spyPass spyFailKind = iota
	spyFailConfig
	spyFailContract
	spyFailHealthZeroDraw
	spyFailHealthDiscardExhaustion
	spyFailHealthFlakyReplay
	spyFailHealthStatefulVacuity
	spyFailDriverOpsReached
	spyFailCoverageGate
	spyFailReplayDecode
	spyFailReplayTargetMismatch
	spyFailReplayDivergence
	spyFailProperty
	spyFailMakeFuzz
	spyFailAssertShrinks
	spyFailOther
)

func (k spyFailKind) String() string {
	switch k {
	case spyPass:
		return "Pass"
	case spyFailConfig:
		return "ConfigError"
	case spyFailContract:
		return "ContractError"
	case spyFailHealthZeroDraw:
		return "HealthZeroDrawVacuity"
	case spyFailHealthDiscardExhaustion:
		return "HealthDiscardExhaustion"
	case spyFailHealthFlakyReplay:
		return "HealthFlakyReplay"
	case spyFailHealthStatefulVacuity:
		return "HealthStatefulVacuity"
	case spyFailDriverOpsReached:
		return "DriverOpsReached"
	case spyFailCoverageGate:
		return "CoverageGate"
	case spyFailReplayDecode:
		return "ReplayDecodeError"
	case spyFailReplayTargetMismatch:
		return "ReplayTargetMismatch"
	case spyFailReplayDivergence:
		return "ReplayDivergence"
	case spyFailProperty:
		return "PropertyFailure"
	case spyFailMakeFuzz:
		return "MakeFuzzFailure"
	case spyFailAssertShrinks:
		return "AssertShrinksFailure"
	default:
		return "OtherFailure"
	}
}

func classifySpyErrorMessage(msg string) spyFailKind {
	switch {
	case strings.HasPrefix(msg, "assay: invalid ASSAY_REPLAY token:"):
		return spyFailReplayDecode
	case strings.HasPrefix(msg, "assay: ASSAY_REPLAY target mismatch:"):
		return spyFailReplayTargetMismatch
	case strings.HasPrefix(msg, "assay: ASSAY_REPLAY divergence:"):
		return spyFailReplayDivergence
	case strings.HasPrefix(msg, "assay: healthcheck zero-draw-vacuity failed:"):
		return spyFailHealthZeroDraw
	case strings.HasPrefix(msg, "assay: healthcheck discard-exhaustion failed:"):
		return spyFailHealthDiscardExhaustion
	case strings.HasPrefix(msg, "assay: healthcheck flaky-replay failed"):
		return spyFailHealthFlakyReplay
	case strings.HasPrefix(msg, "assay: healthcheck stateful-vacuity failed:"):
		return spyFailHealthStatefulVacuity
	case strings.HasPrefix(msg, "assay: WithRequireOpsReached failed:"):
		return spyFailDriverOpsReached
	case strings.HasPrefix(msg, "assay: coverage gate failed:"):
		return spyFailCoverageGate
	case strings.HasPrefix(msg, "assay: contract error:"),
		strings.Contains(msg, "reached trial limit") && strings.HasPrefix(msg, "assay: MustExhaust("):
		return spyFailContract
	case strings.HasPrefix(msg, "assay: invalid ASSAY_"),
		strings.HasPrefix(msg, "assay: MustExhaust cannot be combined"),
		strings.HasPrefix(msg, "assay: MustExhaust(") && strings.Contains(msg, "WithMinChecks("),
		strings.HasPrefix(msg, "assay: MustExhaust(") && strings.Contains(msg, "WithMaxChecks("),
		strings.HasPrefix(msg, "assay: WithMinChecks(") && strings.Contains(msg, "WithMaxChecks("),
		strings.HasPrefix(msg, "assay: WithChecks(") && strings.Contains(msg, "WithMaxChecks("),
		strings.HasPrefix(msg, "assay: configured checks ("),
		strings.HasPrefix(msg, "assay: AssertShrinks does not support "):
		return spyFailConfig
	case strings.HasPrefix(msg, "assay: property failed"):
		return spyFailProperty
	case strings.HasPrefix(msg, "assay: MakeFuzz property failed"):
		return spyFailMakeFuzz
	case strings.HasPrefix(msg, "assay: AssertShrinks "):
		return spyFailAssertShrinks
	default:
		return spyFailOther
	}
}

func (s *spyTB) failureKind() spyFailKind {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.failed {
		return spyPass
	}
	if len(s.errors) == 0 {
		return spyFailOther
	}
	return classifySpyErrorMessage(s.errors[0])
}

func (s *spyTB) auditPass(r l2FailReporter) {
	r.Helper()
	s.auditCallerSitesExternal(r)
	if s.Failed() {
		r.Fatalf("spyTB %q unexpectedly failed (%s):\n%s", s.name, s.failureKind(), s.joinedErrors())
	}
}

func (s *spyTB) requirePass(t *testing.T) {
	t.Helper()
	s.auditPass(t)
}

func (s *spyTB) auditFail(r l2FailReporter, want spyFailKind, wantSubstrings ...string) string {
	r.Helper()
	s.auditCallerSitesExternal(r)
	s.mu.Lock()
	failed := s.failed
	errCount := len(s.errors)
	joined := strings.Join(s.errors, "\n")
	s.mu.Unlock()

	if !failed {
		r.Fatalf("spyTB %q unexpectedly passed; expected %s", s.name, want)
	}
	got := s.failureKind()
	if got != want {
		r.Fatalf("spyTB %q failed with kind %s, want %s:\n%s", s.name, got, want, joined)
	}
	if want != spyFailOther && errCount != 1 {
		r.Fatalf("spyTB %q recorded %d outer errors, want exactly 1:\n%s", s.name, errCount, joined)
	}
	for _, sub := range wantSubstrings {
		if !strings.Contains(joined, sub) {
			r.Fatalf("spyTB %q (%s) missing expected substring %q:\n%s", s.name, got, sub, joined)
		}
	}
	return joined
}

func (s *spyTB) requireFail(t *testing.T, want spyFailKind, wantSubstrings ...string) string {
	t.Helper()
	return s.auditFail(t, want, wantSubstrings...)
}

func mapEnv(kv map[string]string) Option {
	return WithEnv(func(k string) (string, bool) {
		v, ok := kv[k]
		return v, ok
	})
}

func catchPanicForTest(fn func()) (panicked bool, panicVal any) {
	var done, unexp bool
	var pcs []uintptr
	observeStep(fn, &done, &panicked, &unexp, &panicVal, &pcs)
	return panicked, panicVal
}

func assertPanics(t *testing.T, name string, fn func(), wantSubstrings ...string) {
	t.Helper()
	panicked, pVal := catchPanicForTest(fn)
	if !panicked {
		t.Fatalf("%s: expected assay panic, returned normally", name)
	}
	msg, ok := pVal.(string)
	if !ok || !strings.HasPrefix(msg, "assay: ") {
		t.Fatalf("%s: expected \"assay: ...\" string panic, got %T (%v)", name, pVal, pVal)
	}
	for _, sub := range wantSubstrings {
		if !strings.Contains(msg, sub) {
			t.Fatalf("%s: panic %q missing expected substring %q", name, msg, sub)
		}
	}
}

// --- Minimal Choice-IR Test Generators ---

func testBoolGen(p float64) *Gen[bool] {
	return Chance(p)
}

func testIntGen(minV, maxV, target int64) *Gen[int64] {
	return Range(minV, maxV, ShrinkTo(target))
}

func testUintGen(minV, maxV uint64) *Gen[uint64] {
	return Range(minV, maxV)
}

func testFloat32Gen(flags ir.FloatFlags, minR, maxR uint64, dist choicetree.NumDist) *Gen[float32] {
	return Custom(func(t *T) float32 {
		return t.chooseFloat32(flags, minR, maxR, dist)
	})
}

func testFloat64Gen(flags ir.FloatFlags, minR, maxR uint64, dist choicetree.NumDist) *Gen[float64] {
	return Custom(func(t *T) float64 {
		return t.chooseFloat64(flags, minR, maxR, dist)
	})
}

func testBytesGen(minB, maxB int, alpha *ir.ByteAlphabet) *Gen[[]byte] {
	return Custom(func(t *T) []byte {
		return t.chooseBytes(minB, maxB, choicetree.LenSmall, alpha)
	})
}

func testRunesGen(minR, maxR int, alpha *ir.RuneAlphabet) *Gen[string] {
	return Custom(func(t *T) string {
		return t.chooseRunes(minR, maxR, choicetree.LenSmall, alpha)
	})
}

func testRuneGen(alpha *ir.RuneAlphabet) *Gen[rune] {
	return Custom(func(t *T) rune {
		return t.chooseRune(alpha)
	})
}

func testPermDigitsGen(n int) *Gen[[]int64] {
	return Custom(func(t *T) []int64 {
		if n <= 1 {
			return []int64{}
		}
		gid := t.nextPermGroup()
		out := make([]int64, n-1)
		for i := range n - 1 {
			out[i] = t.choosePermDigit(int64(n-1-i), gid)
		}
		return out
	})
}

// genContractSpec defines the 6-mode behavioral, framing, exhaustion, shrinking,
// replay/fuzz, and concurrent-sharing contract for a public *Gen[V].
type genContractSpec[V any] struct {
	name               string
	gen                *Gen[V]
	inDomain           func(V) bool
	equal              func(V, V) bool
	mutateDrawn        func(V)
	isSingleton        bool
	forbidInnerDraw    bool
	checkTape          func(*testing.T, []ir.Event, V)
	exactCard          int
	mustExhaustMax     int
	mustExhaustRefuses bool
	fault              func(V) bool
	minimal            func(V) bool
	shrinkChecks       int
}

func sameEvent(a, b ir.Event) bool {
	return a.Kind == b.Kind &&
		a.SpanKind == b.SpanKind &&
		a.Tag == b.Tag &&
		a.BoolVal == b.BoolVal &&
		a.IntVal == b.IntVal &&
		a.UintVal == b.UintVal &&
		a.StrVal == b.StrVal &&
		slices.Equal(a.BytesVal, b.BytesVal)
}

func sameDrawnValue[V any](a, b V) bool {
	va, vb := reflect.ValueOf(a), reflect.ValueOf(b)
	if va.IsValid() && vb.IsValid() && va.Kind() == vb.Kind() && (va.Kind() == reflect.Float32 || va.Kind() == reflect.Float64) {
		fa, fb := va.Float(), vb.Float()
		if math.IsNaN(fa) && math.IsNaN(fb) {
			return true
		}
		if fa == 0 && fb == 0 {
			return math.Signbit(fa) == math.Signbit(fb)
		}
	}
	return reflect.DeepEqual(a, b)
}

func countSpanKind(events []ir.Event, want ir.SpanKind) int {
	n := 0
	for _, ev := range events {
		if ev.Kind == ir.EvPushSpan && ev.SpanKind == want {
			n++
		}
	}
	return n
}

func auditGenDrawFraming[V any](
	r l2FailReporter,
	label string,
	evs []ir.Event,
	unclosedSpans int,
	v V,
	inDomain func(V) bool,
	isSingleton, forbidInnerDraw bool,
) {
	r.Helper()
	if !inDomain(v) {
		r.Fatalf("drew out-of-domain value: %#v", v)
	}
	if unclosedSpans != 0 {
		r.Fatalf("Draw left %d unclosed spans on spanKindStack", unclosedSpans)
	}
	if _, bal := ir.BuildSpanTree(evs); !bal {
		r.Fatalf("unbalanced tape events: %+v", evs)
	}
	if len(evs) < 2 || !sameEvent(evs[0], ir.PushSpanEvent(ir.SpanDraw, label)) || !sameEvent(evs[len(evs)-1], ir.PopSpanEvent()) {
		r.Fatalf("Draw did not wrap outer SpanDraw(%q): %+v", label, evs)
	}
	for _, ev := range evs[1 : len(evs)-1] {
		if ev.Kind == ir.EvPushSpan &&
			(ev.SpanKind == ir.SpanCollection || ev.SpanKind == ir.SpanElement || ev.SpanKind == ir.SpanSubslice || ev.SpanKind == ir.SpanPermSlice) &&
			ev.Tag != "" {
			r.Fatalf("structural span %v carried unexpected non-empty tag %q", ev.SpanKind, ev.Tag)
		}
	}
	if isSingleton && len(evs) != 2 {
		r.Fatalf("singleton generator emitted %d events (want exact 2 outer SpanDraw events): %+v", len(evs), evs)
	}
	if forbidInnerDraw && countSpanKind(evs, ir.SpanDraw) != 1 {
		r.Fatalf("built-in combinator emitted nested SpanDraw (%d total): %+v", countSpanKind(evs, ir.SpanDraw), evs)
	}
}

func auditGenReplayParity[V any](r l2FailReporter, got, want V, eqFn func(V, V) bool) {
	r.Helper()
	if !eqFn(got, want) {
		r.Fatalf("complete ASSAY_REPLAY value drifted: got %#v, want %#v", got, want)
	}
}

func verifyGenContract[V any](t *testing.T, spec genContractSpec[V]) {
	t.Helper()
	t.Run(spec.name, func(t *testing.T) {
		if spec.gen == nil || spec.inDomain == nil {
			t.Fatalf("invalid genContractSpec %q", spec.name)
		}

		// Mode 1 & Mode 3: AUTO mode (with Swarm active), domain membership, output mutation isolation,
		// and raw Choice-IR / Span-Tree framing audit.
		spyAuto := newSpyTB(t, "ContractAuto_"+spec.name)
		autoChecks := 24
		var autoTapes [][]ir.Event
		var autoUnclosed []int
		var autoVals []V
		stAuto := Check(spyAuto, func(at *T) {
			v := spec.gen.Draw(at, "g")
			evs := ir.CloneEvents(at.tape.Events)
			autoTapes = append(autoTapes, evs)
			autoUnclosed = append(autoUnclosed, len(at.spanKindStack))
			autoVals = append(autoVals, v)
			if spec.checkTape != nil {
				spec.checkTape(t, evs, v)
			}
			if spec.mutateDrawn != nil {
				// Clone value observation before caller-side mutation when slice/map types are tested,
				// and verify domain membership before mutating in-place.
				if !spec.inDomain(v) {
					at.Fatalf("AUTO drew out-of-domain value: %#v", v)
				}
				spec.mutateDrawn(v)
			}
		}, WithChecks(autoChecks), WithSeed(2026), WithSwarm(), WithEnv(nil))
		spyAuto.requirePass(t)
		for i, evs := range autoTapes {
			vCheck := autoVals[i]
			inDom := spec.inDomain
			if spec.mutateDrawn != nil {
				// Domain membership was already checked prior to mutateDrawn(v) on mutable slices/maps.
				inDom = func(V) bool { return true }
			}
			auditGenDrawFraming(t, "g", evs, autoUnclosed[i], vCheck, inDom, spec.isSingleton, spec.forbidInnerDraw)
		}
		if spec.isSingleton && (!stAuto.Exhausted || stAuto.Checks != 1) {
			t.Fatalf("singleton AUTO did not exhaust in 1 check: stats=%+v", stAuto)
		}

		// Mode 2: MustExhaust exact cardinality OR fail-loud contract refusal.
		if spec.mustExhaustRefuses {
			spyRef := newSpyTB(t, "ContractMustRefuse_"+spec.name)
			Check(spyRef, func(at *T) {
				_ = spec.gen.Draw(at, "g")
			}, MustExhaust(16), WithEnv(nil))
			spyRef.requireFail(t, spyFailContract)
		} else if spec.exactCard > 0 {
			maxC := spec.mustExhaustMax
			if maxC <= 0 {
				maxC = spec.exactCard + 16
			}
			spyExh := newSpyTB(t, "ContractMustExhaust_"+spec.name)
			seen := make(map[string]int)
			stExh := Check(spyExh, func(at *T) {
				v := spec.gen.Draw(at, "g")
				if !spec.inDomain(v) {
					at.Fatalf("MustExhaust drew out-of-domain value: %#v", v)
				}
				seen[fmt.Sprintf("%#v", v)]++
			}, MustExhaust(maxC), WithEnv(nil))
			spyExh.requirePass(t)
			if !stExh.Exhausted || stExh.Checks != spec.exactCard {
				t.Fatalf("MustExhaust checks=%d exhausted=%v, want exact %d (distinct=%d)",
					stExh.Checks, stExh.Exhausted, spec.exactCard, len(seen))
			}
		}

		// Mode 4: AssertShrinks minimality + trailing-sibling adaptive-replay isolation.
		if spec.fault != nil && spec.minimal != nil {
			sChecks := spec.shrinkChecks
			if sChecks <= 0 {
				sChecks = 120
			}
			spyAS := newSpyTB(t, "ContractShrink_"+spec.name)
			AssertShrinks(spyAS, spec.gen, spec.fault, spec.minimal,
				WithChecks(sChecks), WithSeed(77), WithEnv(nil))
			spyAS.requirePass(t)

			// Trailing sibling SpanDraw after spec.gen MUST shrink independently to 13 without desynchronizing!
			spySib := newSpyTB(t, "ContractSiblingShrink_"+spec.name)
			var finalV V
			var finalSib int
			sibGen := Range(0, 80)
			Check(spySib, func(at *T) {
				v := spec.gen.Draw(at, "g")
				sib := sibGen.Draw(at, "sib")
				if spec.fault(v) && sib >= 13 {
					finalV = v
					finalSib = sib
					at.Error("joint-sibling-fault")
				}
			}, WithChecks(sChecks*2), WithSeed(77), WithEnv(nil))
			spySib.requireFail(t, spyFailProperty, "joint-sibling-fault")
			if !spec.minimal(finalV) || finalSib != 13 {
				t.Fatalf("trailing-sibling shrink failed: finalV=%#v (minimal=%v) finalSib=%d (want 13)",
					finalV, spec.minimal(finalV), finalSib)
			}
		}

		// Mode 5: ASSAY_REPLAY (complete + prefix continuation) & MakeFuzz split-ends totality.
		var flushBuf bytes.Buffer
		var hasRecVal, hasReplayVal bool
		var recVal, replayVal V
		eqFn := sameDrawnValue[V]
		if spec.equal != nil {
			eqFn = spec.equal
		}
		runReplayable := func(tb TB, opts ...Option) {
			tb.Helper()
			Check(tb, func(at *T) {
				at.FlushRepro()
				v := spec.gen.Draw(at, "g")
				if !spec.inDomain(v) {
					at.Fatalf("replay drew out-of-domain value: %#v", v)
				}
				if !hasRecVal {
					recVal = v
					hasRecVal = true
				} else if at.mode == modeStrictReplay && !at.strict.allowContinuation {
					replayVal = v
					hasReplayVal = true
				}
				at.Error("force-complete-token")
			}, opts...)
		}
		spyRec := newSpyTB(t, "ContractReplay_"+spec.name)
		runReplayable(spyRec, WithChecks(1), WithSeed(99), WithShrinkTrials(0), WithEagerOutput(&flushBuf), WithEnv(nil))
		msgRec := spyRec.requireFail(t, spyFailProperty, "force-complete-token")
		compTok, ok := extractReplayToken(msgRec)
		if !ok {
			t.Fatalf("missing complete replay token: %s", msgRec)
		}
		preTok, ok := extractReplayToken(flushBuf.String())
		if !ok {
			t.Fatalf("missing prefix FlushRepro token: %s", flushBuf.String())
		}
		spyCompRep := newSpyTB(t, "ContractReplay_"+spec.name)
		runReplayable(spyCompRep, WithEagerOutput(io.Discard), mapEnv(map[string]string{"ASSAY_REPLAY": compTok}))
		spyCompRep.requireFail(t, spyFailProperty, "force-complete-token")
		if !hasReplayVal {
			t.Fatalf("complete ASSAY_REPLAY did not record drawn value")
		}
		auditGenReplayParity(t, replayVal, recVal, eqFn)

		spyPreRep := newSpyTB(t, "ContractReplay_"+spec.name)
		Check(spyPreRep, func(at *T) {
			v := spec.gen.Draw(at, "g")
			if !spec.inDomain(v) {
				at.Fatalf("prefix continuation drew out-of-domain value: %#v", v)
			}
		}, WithSeed(99), mapEnv(map[string]string{"ASSAY_REPLAY": preTok}))
		spyPreRep.requirePass(t)

		fuzzSeeds := [][]byte{
			nil,
			{},
			{0},
			{0xff},
			{0x01, 0x02, 0x03, 0x04},
			bytes.Repeat([]byte{0xa5, 0x5a, 0xff, 0x00, 0x7f}, 4),
			[]byte("fuzz αβγ \xff\xfe\x00 payload 0123456789ABCDEF"),
		}
		for _, fs := range fuzzSeeds {
			fSpy := newSpyTB(t, "ContractFuzz_"+spec.name)
			runMakeFuzzTarget(fSpy, func(at *T) {
				v := spec.gen.Draw(at, "g")
				if !spec.inDomain(v) {
					at.Fatalf("MakeFuzz drew out-of-domain value: %#v", v)
				}
			}, fs)
			fSpy.requirePass(t)
		}

		// Mode 6: Concurrent -race sharing of the single *Gen[V] instance across parallel Check runs.
		var wg sync.WaitGroup
		for worker := range 4 {
			wg.Add(1)
			go func(w int) {
				defer wg.Done()
				wSpy := newSpyTB(nil, fmt.Sprintf("ContractRace_%s_%d", spec.name, w))
				Check(wSpy, func(at *T) {
					v := spec.gen.Draw(at, "g")
					if !spec.inDomain(v) {
						at.Fatalf("concurrent worker %d drew out-of-domain value: %#v", w, v)
					}
					if spec.mutateDrawn != nil {
						spec.mutateDrawn(v)
					}
				}, WithChecks(8), WithSeed(uint64(500+w)), WithSwarm(), WithEnv(nil))
				if wSpy.Failed() {
					t.Errorf("concurrent worker %d failed: %s", w, wSpy.joinedErrors())
				}
			}(worker)
		}
		wg.Wait()
	})
}

// kvParityModel is the pure value model for the 4-mode state-machine parity harness.
type kvParityModel struct {
	open    bool
	entries map[string]int
	commits int
}

func newKVParityModel() kvParityModel {
	return kvParityModel{entries: make(map[string]int)}
}

// kvParitySUT is the stateful SUT actuated ONLY through executor callbacks (never seeing *kvParityModel).
type kvParitySUT struct {
	open     bool
	store    map[string]int
	commits  int
	trace    []string
	invTrace []string
}

func newKVParitySUT() *kvParitySUT {
	return &kvParitySUT{store: make(map[string]int)}
}

type kvParitySnap struct {
	open    bool
	size    int
	sum     int
	commits int
}

func snapshotKVModel(m *kvParityModel) kvParitySnap {
	sum := 0
	for _, v := range m.entries {
		sum += v
	}
	return kvParitySnap{
		open:    m.open,
		size:    len(m.entries),
		sum:     sum,
		commits: m.commits,
	}
}

type kvParityFixture struct {
	openOp   *UnitOp[kvParityModel, *kvParitySUT]
	commitOp *UnitOp[kvParityModel, *kvParitySUT]
	putOp    *InputOp[kvParityModel, *kvParitySUT, kvPutInput]
	takeOp   *InputOp[kvParityModel, *kvParitySUT, string]
	deadOp   *UnitOp[kvParityModel, *kvParitySUT]
	drv      *Driver[kvParityModel, *kvParitySUT]
}

type kvPutInput struct {
	Key string
	Val int
}

func buildKVParityFixture(opts ...DriverOption) kvParityFixture {
	openOp := Op("Open",
		func(m *kvParityModel) {
			m.open = true
		},
		func(t *T, s *kvParitySUT) {
			if s.open {
				t.Fatalf("Open executed while SUT already open")
			}
			s.open = true
			s.trace = append(s.trace, "Open")
		},
	).Pre(func(m *kvParityModel) bool {
		return !m.open
	})

	commitOp := OpOut("Commit",
		func(m *kvParityModel) int {
			m.commits++
			return len(m.entries)
		},
		func(t *T, s *kvParitySUT, wantCount int) {
			s.commits++
			if len(s.store) != wantCount {
				t.Fatalf("Commit count mismatch: got %d, want %d", len(s.store), wantCount)
			}
			s.trace = append(s.trace, fmt.Sprintf("Commit:%d", wantCount))
		},
	).Pre(func(m *kvParityModel) bool {
		return m.open
	}).Weight(2)

	keyGen := Sample("a", "b", "c")
	putOp := OpIn("Put",
		func(_ *kvParityModel) *Gen[kvPutInput] {
			return Custom(func(t *T) kvPutInput {
				return kvPutInput{
					Key: keyGen.draw(t),
					Val: Range(1, 5).draw(t),
				}
			})
		},
		func(m *kvParityModel, in kvPutInput) {
			m.entries[in.Key] = in.Val
		},
		func(_ *T, s *kvParitySUT, in kvPutInput) {
			s.store[in.Key] = in.Val
			s.trace = append(s.trace, fmt.Sprintf("Put:%s=%d", in.Key, in.Val))
		},
	).Pre(func(m *kvParityModel) bool {
		return m.open
	}).Weight(4).Format(func(in kvPutInput) string {
		return fmt.Sprintf("%s:%d", in.Key, in.Val)
	})

	takeOp := OpInOut("Take",
		func(m *kvParityModel) *Gen[string] {
			keys := make([]string, 0, len(m.entries))
			for k := range m.entries {
				keys = append(keys, k)
			}
			slices.Sort(keys)
			return Sample(keys...)
		},
		func(m *kvParityModel, key string) int {
			v := m.entries[key]
			delete(m.entries, key)
			return v
		},
		func(t *T, s *kvParitySUT, key string, wantVal int) {
			got, ok := s.store[key]
			if !ok || got != wantVal {
				t.Fatalf("Take(%q) = (%d, %v), want (%d, true)", key, got, ok, wantVal)
			}
			delete(s.store, key)
			s.trace = append(s.trace, fmt.Sprintf("Take:%s=%d", key, wantVal))
		},
	).Pre(func(m *kvParityModel) bool {
		return m.open && len(m.entries) > 0
	}).Weight(2)

	// Static Weight(0) op: Pre MUST never be evaluated during generation or shrink-pre-drop!
	deadOp := Op("ManualReset",
		func(m *kvParityModel) {
			m.open = false
			clear(m.entries)
		},
		func(_ *T, s *kvParitySUT) {
			s.open = false
			clear(s.store)
			s.trace = append(s.trace, "ManualReset")
		},
	).Pre(func(m *kvParityModel) bool {
		if !m.open {
			panic("Weight(0) Pre must not run when closed during generation; only explicit Replay checks Pre")
		}
		return true
	}).Weight(0)

	base := NewDriver([]Operation[kvParityModel, *kvParitySUT]{
		openOp, commitOp, putOp, takeOp, deadOp,
	}, opts...)

	withInv1 := WithInvariant(base, snapshotKVModel, func(t *T, s *kvParitySUT, snap kvParitySnap) {
		if s.open != snap.open || len(s.store) != snap.size || s.commits != snap.commits {
			t.Fatalf("inv1 mismatch: sut=(open=%v,len=%d,commits=%d) snap=%+v",
				s.open, len(s.store), s.commits, snap)
		}
		s.invTrace = append(s.invTrace, fmt.Sprintf("inv1:%v:%d:%d", snap.open, snap.size, snap.commits))
	})
	withInv2 := WithInvariant(withInv1,
		func(m *kvParityModel) int { return snapshotKVModel(m).sum },
		func(t *T, s *kvParitySUT, wantSum int) {
			gotSum := 0
			for _, v := range s.store {
				gotSum += v
			}
			if gotSum != wantSum {
				t.Fatalf("inv2 sum mismatch: got %d, want %d", gotSum, wantSum)
			}
			s.invTrace = append(s.invTrace, fmt.Sprintf("inv2:%d", wantSum))
		},
	)

	return kvParityFixture{
		openOp:   openOp,
		commitOp: commitOp,
		putOp:    putOp,
		takeOp:   takeOp,
		deadOp:   deadOp,
		drv:      withInv2,
	}
}

// verifyDriverTapeFraming audits exact Choice-IR span framing on a Driver trial tape.
func verifyDriverTapeFraming(t *testing.T, evs []ir.Event, minSteps, maxSteps int, allowOuterDraw, step0SingleEligible bool) {
	t.Helper()
	auditDriverTapeFraming(t, evs, minSteps, maxSteps, allowOuterDraw, step0SingleEligible)
}

func auditDriverTapeFraming(r l2FailReporter, evs []ir.Event, minSteps, maxSteps int, allowOuterDraw, step0SingleEligible bool) {
	r.Helper()
	body := evs
	if allowOuterDraw && len(body) >= 2 && body[0].Kind == ir.EvPushSpan && body[0].SpanKind == ir.SpanDraw {
		if body[len(body)-1].Kind != ir.EvPopSpan {
			r.Fatalf("outer SpanDraw missing closing PopSpan: %v", evs)
		}
		body = body[1 : len(body)-1]
	}
	for i, ev := range body {
		if ev.Kind == ir.EvPushSpan && ev.SpanKind == ir.SpanDraw {
			r.Fatalf("Driver emitted forbidden nested SpanDraw at event #%d: %v", i, body)
		}
	}
	if maxSteps == 0 {
		if len(body) != 0 {
			r.Fatalf("MaxSteps == 0 emitted non-empty Choice-IR events: %v", body)
		}
		return
	}
	nodes, ok := ir.BuildSpanTree(body)
	if !ok {
		r.Fatalf("BuildSpanTree failed on Driver tape: %v", body)
	}
	root := nodes[0]
	if len(root.Children) != 1 || nodes[root.Children[0]].Kind != ir.SpanCollection {
		r.Fatalf("expected single top-level SpanCollection, got nodes=%+v", nodes)
	}
	col := nodes[root.Children[0]]
	pos := col.Start + 1
	wantActions := minSteps
	if minSteps < maxSteps {
		if pos >= col.End || body[pos].Kind != ir.EvInt {
			r.Fatalf("variable-step Driver missing EvInt length header inside SpanCollection: %v", body)
		}
		n := int(body[pos].IntVal)
		if n < minSteps || n > maxSteps {
			r.Fatalf("Driver SpanCollection length %d outside [%d, %d]", n, minSteps, maxSteps)
		}
		wantActions = n
		pos++
	} else if pos < col.End && body[pos].Kind == ir.EvInt {
		r.Fatalf("fixed-step Driver (%d..%d) unexpectedly emitted EvInt length header: %v", minSteps, maxSteps, body)
	}
	if len(col.Children) != wantActions {
		r.Fatalf("SpanCollection children count = %d, want exact recorded length %d (events=%v)",
			len(col.Children), wantActions, body)
	}
	for k, chIdx := range col.Children {
		act := nodes[chIdx]
		if act.Kind != ir.SpanAction || act.Tag != "" {
			r.Fatalf("action #%d kind=%v tag=%q, want untagged SpanAction", k, act.Kind, act.Tag)
		}
		if len(act.Children) != 1 {
			r.Fatalf("action #%d children=%d, want 1 SpanBranch", k, len(act.Children))
		}
		br := nodes[act.Children[0]]
		if br.Kind != ir.SpanBranch || br.Tag == "" {
			r.Fatalf("action #%d child kind=%v tag=%q, want tagged SpanBranch", k, br.Kind, br.Tag)
		}
		// PopSpan(SpanAction) must immediately follow PopSpan(SpanBranch).
		if act.End != br.End+1 {
			r.Fatalf("action #%d did not pop SpanAction immediately after SpanBranch: br.End=%d act.End=%d",
				k, br.End, act.End)
		}
		// Before SpanBranch inside SpanAction, at most one EvChoice may exist (omitted on 1-eligible step 0 Open!).
		prefixLen := br.Start - (act.Start + 1)
		if k == 0 && step0SingleEligible {
			if prefixLen != 0 {
				r.Fatalf("step 0 (single eligible op) must omit EvChoice: prefixLen=%d tag=%q",
					prefixLen, br.Tag)
			}
		} else if prefixLen > 1 || (prefixLen == 1 && body[act.Start+1].Kind != ir.EvChoice) {
			r.Fatalf("action #%d invalid pre-branch events: %v", k, body[act.Start+1:br.Start])
		}
	}
}

type driverFourModeObs struct {
	runTraces          [][]string
	runInvTraces       [][]string
	runTapes           [][]ir.Event
	propTraces         [][]string
	propInvTraces      [][]string
	planTraces         [][]string
	planInvTraces      [][]string
	planTapes          [][]ir.Event
	stepByStepTraces   [][]string
	stepByStepInvTrace [][]string
	replayBeforeLen    int
	replayAfterLen     int
	replayStTrace      []string
	replayStInvTrace   []string
	replayStSnap       kvParitySnap
	replayActTrace     []string
	replayActInvTrace  []string
	replayActSnap      kvParitySnap
}

func auditDriverFourModeObs(r l2FailReporter, obs driverFourModeObs, minSteps, maxSteps int) {
	r.Helper()
	for _, evs := range obs.runTapes {
		auditDriverTapeFraming(r, evs, minSteps, maxSteps, false, true)
	}
	for _, evs := range obs.planTapes {
		auditDriverTapeFraming(r, evs, minSteps, maxSteps, true, true)
	}
	if len(obs.planTraces) != len(obs.stepByStepTraces) || len(obs.planInvTraces) != len(obs.stepByStepInvTrace) {
		r.Fatalf("Plan.Run vs CheckInit+Step.Exec count mismatch: plan=(%d,%d) step=(%d,%d)",
			len(obs.planTraces), len(obs.planInvTraces), len(obs.stepByStepTraces), len(obs.stepByStepInvTrace))
	}
	for i := range obs.planTraces {
		if !slices.Equal(obs.planTraces[i], obs.stepByStepTraces[i]) ||
			!slices.Equal(obs.planInvTraces[i], obs.stepByStepInvTrace[i]) {
			r.Fatalf("Plan.Run vs CheckInit+Step.Exec mismatch:\nrun=(%v, %v)\nstep=(%v, %v)",
				obs.planTraces[i], obs.planInvTraces[i], obs.stepByStepTraces[i], obs.stepByStepInvTrace[i])
		}
	}
	if !reflect.DeepEqual(obs.runTraces, obs.propTraces) || !reflect.DeepEqual(obs.runTraces, obs.planTraces) {
		r.Fatalf("4-mode deterministic trace drift under identical seed:\nrun=%v\nprop=%v\nplan=%v",
			obs.runTraces, obs.propTraces, obs.planTraces)
	}
	if !reflect.DeepEqual(obs.runInvTraces, obs.propInvTraces) || !reflect.DeepEqual(obs.runInvTraces, obs.planInvTraces) {
		r.Fatalf("4-mode invariant trace drift under identical seed")
	}
	if obs.replayAfterLen != obs.replayBeforeLen {
		r.Fatalf("Driver.Replay emitted Choice-IR events: before=%d after=%d", obs.replayBeforeLen, obs.replayAfterLen)
	}
	if !slices.Equal(obs.replayStTrace, obs.replayActTrace) ||
		!slices.Equal(obs.replayStInvTrace, obs.replayActInvTrace) ||
		obs.replayStSnap != obs.replayActSnap {
		r.Fatalf("Replay standalone vs active *T mismatch:\nst=(%v, %+v)\nact=(%v, %+v)",
			obs.replayStTrace, obs.replayStSnap, obs.replayActTrace, obs.replayActSnap)
	}
}

func verifyDriverFourModeParity(t *testing.T, fix kvParityFixture, minSteps, maxSteps, checks int, seed uint64) {
	t.Helper()
	var obs driverFourModeObs

	spyRun := newSpyTB(nil, "DriverParityRun")
	Check(spyRun, func(at *T) {
		m := newKVParityModel()
		s := newKVParitySUT()
		fix.drv.Run(at, &m, s)
		if len(s.invTrace) != 2*(len(s.trace)+1) {
			at.Fatalf("expected 2 invariants before step 0 and after every step: trace=%d inv=%d",
				len(s.trace), len(s.invTrace))
		}
		obs.runTapes = append(obs.runTapes, ir.CloneEvents(at.tape.Events))
		obs.runTraces = append(obs.runTraces, slices.Clone(s.trace))
		obs.runInvTraces = append(obs.runInvTraces, slices.Clone(s.invTrace))
	}, WithChecks(checks), WithSeed(seed), WithEnv(nil))
	spyRun.auditPass(t)

	spyProp := newSpyTB(nil, "DriverParityProperty")
	Check(spyProp, fix.drv.Property(newKVParityModel, func(at *T) *kvParitySUT {
		s := newKVParitySUT()
		at.Cleanup(func() {
			obs.propTraces = append(obs.propTraces, slices.Clone(s.trace))
			obs.propInvTraces = append(obs.propInvTraces, slices.Clone(s.invTrace))
		})
		return s
	}), WithChecks(checks), WithSeed(seed), WithEnv(nil))
	spyProp.auditPass(t)

	var stepSpies []*spyTB
	planGen := fix.drv.GenPlan(newKVParityModel)
	spyPlan := newSpyTB(nil, "DriverParityGenPlan")
	Check(spyPlan, func(at *T) {
		p := planGen.Draw(at, "plan")
		obs.planTapes = append(obs.planTapes, ir.CloneEvents(at.tape.Events))
		steps := p.Steps()
		if len(steps) < minSteps || len(steps) > maxSteps {
			at.Fatalf("GenPlan steps = %d outside [%d, %d]", len(steps), minSteps, maxSteps)
		}
		if len(steps) > 0 {
			origZeroName := steps[0].Name()
			steps[0] = Step[kvParityModel, *kvParitySUT]{}
			if got := p.Steps()[0].Name(); got != origZeroName {
				at.Fatalf("mutating Plan.Steps() slice mutated Plan: got %q, want %q", got, origZeroName)
			}
		}

		sActive := newKVParitySUT()
		p.Run(at, sActive)
		obs.planTraces = append(obs.planTraces, slices.Clone(sActive.trace))
		obs.planInvTraces = append(obs.planInvTraces, slices.Clone(sActive.invTrace))

		stSpy := newSpyTB(nil, "StandalonePlanStepExec")
		sStepByStep := newKVParitySUT()
		p.CheckInit(stSpy, sStepByStep)
		for _, st := range p.Steps() {
			if st.Name() == "" || strings.Contains(st.String(), "0x") || strings.Contains(st.GoString(), "0x") {
				at.Fatalf("Step formatting leaked pointer/empty name: name=%q str=%q goStr=%q",
					st.Name(), st.String(), st.GoString())
			}
			st.Exec(stSpy, sStepByStep)
		}
		stepSpies = append(stepSpies, stSpy)
		obs.stepByStepTraces = append(obs.stepByStepTraces, slices.Clone(sStepByStep.trace))
		obs.stepByStepInvTrace = append(obs.stepByStepInvTrace, slices.Clone(sStepByStep.invTrace))
	}, WithChecks(checks), WithSeed(seed), WithEnv(nil))
	spyPlan.auditPass(t)
	for _, stSpy := range stepSpies {
		stSpy.auditPass(t)
	}

	calls := []Call[kvParityModel, *kvParitySUT]{
		fix.openOp.Call(),
		fix.putOp.Call(kvPutInput{Key: "a", Val: 3}),
		fix.putOp.Call(kvPutInput{Key: "b", Val: 4}),
		fix.commitOp.Call(),
		fix.takeOp.Call("a"),
		fix.deadOp.Call(),
		fix.openOp.Call(),
	}
	replayStSpy := newSpyTB(nil, "DriverReplayStandalone")
	mSt := newKVParityModel()
	sSt := newKVParitySUT()
	fix.drv.Replay(replayStSpy, &mSt, sSt, calls...)
	replayStSpy.auditPass(t)
	obs.replayStTrace = slices.Clone(sSt.trace)
	obs.replayStInvTrace = slices.Clone(sSt.invTrace)
	obs.replayStSnap = snapshotKVModel(&mSt)

	replayActSpy := newSpyTB(nil, "DriverReplayActiveT")
	var sAct *kvParitySUT
	mAct := newKVParityModel()
	Check(replayActSpy, func(at *T) {
		_ = Just(0).Draw(at, "anchor")
		obs.replayBeforeLen = at.tapeLen()
		mAct = newKVParityModel()
		sAct = newKVParitySUT()
		fix.drv.Replay(at, &mAct, sAct, calls...)
		obs.replayAfterLen = at.tapeLen()
	}, WithChecks(1), WithEnv(nil))
	replayActSpy.auditPass(t)
	obs.replayActTrace = slices.Clone(sAct.trace)
	obs.replayActInvTrace = slices.Clone(sAct.invTrace)
	obs.replayActSnap = snapshotKVModel(&mAct)

	auditDriverFourModeObs(t, obs, minSteps, maxSteps)
}

func buildLevel0BaselineDriverObs() driverFourModeObs {
	runTape := []ir.Event{
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.IntEvent(2),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.PushSpanEvent(ir.SpanBranch, "0"),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanAction, ""),
		ir.ChoiceEvent(2),
		ir.PushSpanEvent(ir.SpanBranch, "2"),
		ir.IntEvent(3),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	}
	planTape := make([]ir.Event, 0, len(runTape)+2)
	planTape = append(planTape, ir.PushSpanEvent(ir.SpanDraw, "plan"))
	planTape = append(planTape, runTape...)
	planTape = append(planTape, ir.PopSpanEvent())

	baseTraces := [][]string{{"Open", "Put:a=3"}}
	baseInvs := [][]string{{"inv1:false:0:0", "inv2:0", "inv1:true:0:0", "inv2:0", "inv1:true:1:0", "inv2:3"}}
	clone2D := func(src [][]string) [][]string {
		out := make([][]string, len(src))
		for i := range src {
			out[i] = slices.Clone(src[i])
		}
		return out
	}
	repTrace := []string{"Open", "Put:a=3", "Commit:1"}
	repInv := []string{"inv1:false:0:0", "inv2:0", "inv1:true:0:0", "inv2:0", "inv1:true:1:0", "inv2:3", "inv1:true:1:1", "inv2:3"}
	repSnap := kvParitySnap{open: true, size: 1, sum: 3, commits: 1}
	return driverFourModeObs{
		runTraces:          clone2D(baseTraces),
		runInvTraces:       clone2D(baseInvs),
		runTapes:           [][]ir.Event{ir.CloneEvents(runTape)},
		propTraces:         clone2D(baseTraces),
		propInvTraces:      clone2D(baseInvs),
		planTraces:         clone2D(baseTraces),
		planInvTraces:      clone2D(baseInvs),
		planTapes:          [][]ir.Event{ir.CloneEvents(planTape)},
		stepByStepTraces:   clone2D(baseTraces),
		stepByStepInvTrace: clone2D(baseInvs),
		replayBeforeLen:    2,
		replayAfterLen:     2,
		replayStTrace:      slices.Clone(repTrace),
		replayStInvTrace:   slices.Clone(repInv),
		replayStSnap:       repSnap,
		replayActTrace:     slices.Clone(repTrace),
		replayActInvTrace:  slices.Clone(repInv),
		replayActSnap:      repSnap,
	}
}

// --- Direct Unit Tests for SpyTB, Frame Auditor, and Multi-Mode Contract Verifiers ---
// Pure stdlib harness self-tests with zero invocations of Check, MakeFuzz, or AssertShrinks.

func TestRunnerSpyAndMultiModeAuditorsDetectInjectedFaults(t *testing.T) {
	validGenTape := []ir.Event{
		ir.PushSpanEvent(ir.SpanDraw, "g"),
		ir.IntEvent(4),
		ir.PopSpanEvent(),
	}

	// Positive harness baseline control across spyTB classification, external caller-site
	// resolution, Generator draw/replay auditors, Driver tape framing, and 4-mode Driver parity.
	if failed, msg := runL2AuditCapture(func(r l2FailReporter) {
		sPass := newSpyTB(nil, "BaselinePass")
		sPass.Log("clean log")
		_, _ = sPass.Output().Write([]byte("clean output\n"))
		sPass.auditPass(r)

		classifiedSamples := []struct {
			msg  string
			want spyFailKind
		}{
			{"assay: invalid ASSAY_REPLAY token: bad prefix", spyFailReplayDecode},
			{"assay: ASSAY_REPLAY target mismatch: wrong test", spyFailReplayTargetMismatch},
			{"assay: ASSAY_REPLAY divergence: draw mismatch", spyFailReplayDivergence},
			{"assay: healthcheck zero-draw-vacuity failed: 0 draws", spyFailHealthZeroDraw},
			{"assay: healthcheck discard-exhaustion failed: too many", spyFailHealthDiscardExhaustion},
			{"assay: healthcheck flaky-replay failed: passed", spyFailHealthFlakyReplay},
			{"assay: healthcheck stateful-vacuity failed: phase #1", spyFailHealthStatefulVacuity},
			{"assay: WithRequireOpsReached failed:\n  Driver #1 unreached", spyFailDriverOpsReached},
			{"assay: coverage gate failed: missing label", spyFailCoverageGate},
			{"assay: contract error: bad draw", spyFailContract},
			{"assay: invalid ASSAY_CHECKS=\"0\": bad", spyFailConfig},
			{"assay: WithMinChecks(50) exceeds WithMaxChecks(20)", spyFailConfig},
			{"assay: WithChecks(50) exceeds WithMaxChecks(20)", spyFailConfig},
			{"assay: MustExhaust(50) exceeds WithMaxChecks(20)", spyFailConfig},
			{"assay: AssertShrinks does not support RequireReached or RequireCoverage options", spyFailConfig},
			{"assay: property failed on check #1", spyFailProperty},
			{"assay: MakeFuzz property failed", spyFailMakeFuzz},
			{"assay: AssertShrinks never triggered fault", spyFailAssertShrinks},
		}
		for _, cs := range classifiedSamples {
			sp := newSpyTB(nil, "Classify_"+cs.want.String())
			sp.Errorf("%s", cs.msg)
			_ = sp.auditFail(r, cs.want, "assay:")
		}

		auditGenDrawFraming(r, "g", validGenTape, 0, 4, func(v int) bool { return v >= 0 && v <= 10 }, false, true)
		auditGenReplayParity(r, 4, 4, sameDrawnValue[int])
		auditDriverFourModeObs(r, buildLevel0BaselineDriverObs(), 1, 4)
	}); failed {
		t.Fatalf("positive Level-0 spy/multi-mode baseline unexpectedly failed: %s", msg)
	}

	mustDetect := func(name, wantSubstr string, fn func(r l2FailReporter)) {
		t.Helper()
		failed, msg := runL2AuditCapture(fn)
		if !failed || msg == "" {
			t.Fatalf("%s: expected Level-2 auditor to reject injected fault loudly, got passed", name)
		}
		if !strings.Contains(msg, wantSubstr) {
			t.Fatalf("%s: auditor diagnostic %q did not contain expected %q", name, msg, wantSubstr)
		}
	}

	// 1. Unclassified or ambiguous diagnostic text.
	mustDetect("unclassified_diagnostic_text", "failed with kind OtherFailure, want PropertyFailure", func(r l2FailReporter) {
		sp := newSpyTB(nil, "Unclassified")
		sp.Errorf("ambiguous raw failure without assay category prefix")
		_ = sp.auditFail(r, spyFailProperty)
	})
	mustDetect("wrong_diagnostic_category", "failed with kind ConfigError, want ContractError", func(r l2FailReporter) {
		sp := newSpyTB(nil, "WrongCategory")
		sp.Errorf("assay: invalid ASSAY_SEED=\"bad\"")
		_ = sp.auditFail(r, spyFailContract)
	})
	mustDetect("multiple_outer_errors", "recorded 2 outer errors, want exactly 1", func(r l2FailReporter) {
		sp := newSpyTB(nil, "TwoErrors")
		sp.Errorf("assay: property failed first")
		sp.Errorf("assay: property failed second")
		_ = sp.auditFail(r, spyFailProperty)
	})
	mustDetect("unexpected_pass_on_require_fail", "unexpectedly passed; expected PropertyFailure", func(r l2FailReporter) {
		sp := newSpyTB(nil, "UnexpectedPass")
		_ = sp.auditFail(r, spyFailProperty)
	})
	mustDetect("unexpected_fail_on_require_pass", "unexpectedly failed (PropertyFailure)", func(r l2FailReporter) {
		sp := newSpyTB(nil, "UnexpectedFail")
		sp.Errorf("assay: property failed")
		sp.auditPass(r)
	})
	mustDetect("missing_expected_substring", "missing expected substring \"needle\"", func(r l2FailReporter) {
		sp := newSpyTB(nil, "MissingSub")
		sp.Errorf("assay: property failed without marker")
		_ = sp.auditFail(r, spyFailProperty, "needle")
	})

	// 2. Leaked internal assay production caller frame (missing outerTB.Helper()).
	mustDetect("leaked_internal_assay_caller_frame", "leaked internal assay caller frame", func(r l2FailReporter) {
		sp := newSpyTB(nil, "LeakedFrame")
		sp.events = append(sp.events, spyEvent{
			kind:        "error",
			msg:         "assay: property failed",
			site:        "github.com/greatliontech/assay.Check@runner.go:88",
			inAssayProd: true,
		})
		sp.auditPass(r)
	})

	// 2b. Generator multi-mode framing and replay-parity faults.
	mustDetect("gen_out_of_domain_value", "drew out-of-domain value", func(r l2FailReporter) {
		auditGenDrawFraming(r, "g", validGenTape, 0, 99, func(v int) bool { return v <= 10 }, false, true)
	})
	mustDetect("gen_unclosed_span_stack", "unclosed spans on spanKindStack", func(r l2FailReporter) {
		auditGenDrawFraming(r, "g", validGenTape, 1, 4, func(int) bool { return true }, false, true)
	})
	mustDetect("gen_unbalanced_tape", "unbalanced tape events", func(r l2FailReporter) {
		auditGenDrawFraming(r, "g", []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "g"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}, 0, 4, func(int) bool { return true }, false, true)
	})
	mustDetect("gen_missing_outer_spandraw", "did not wrap outer SpanDraw", func(r l2FailReporter) {
		auditGenDrawFraming(r, "g", []ir.Event{ir.IntEvent(4)}, 0, 4, func(int) bool { return true }, false, true)
	})
	mustDetect("gen_tagged_structural_span", "carried unexpected non-empty tag", func(r l2FailReporter) {
		auditGenDrawFraming(r, "g", []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "g"),
			ir.PushSpanEvent(ir.SpanCollection, "bad"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}, 0, 4, func(int) bool { return true }, false, true)
	})
	mustDetect("gen_tagged_spanpermslice", "carried unexpected non-empty tag", func(r l2FailReporter) {
		auditGenDrawFraming(r, "g", []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "g"),
			ir.PushSpanEvent(ir.SpanPermSlice, "bad"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}, 0, 4, func(int) bool { return true }, false, true)
	})
	mustDetect("gen_singleton_extra_events", "singleton generator emitted 3 events", func(r l2FailReporter) {
		auditGenDrawFraming(r, "g", validGenTape, 0, 4, func(int) bool { return true }, true, true)
	})
	mustDetect("gen_nested_spandraw", "built-in combinator emitted nested SpanDraw", func(r l2FailReporter) {
		auditGenDrawFraming(r, "g", []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "g"),
			ir.PushSpanEvent(ir.SpanDraw, "inner"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}, 0, 4, func(int) bool { return true }, false, true)
	})
	mustDetect("gen_replay_value_drift", "complete ASSAY_REPLAY value drifted", func(r l2FailReporter) {
		auditGenReplayParity(r, 7, 4, sameDrawnValue[int])
	})

	// 3. Cross-mode Driver trajectory and invariant-snapshot mismatches across Run, Property, GenPlan, Step.Exec, and Replay.
	mustDetect("driver_parity_property_trace_drift", "4-mode deterministic trace drift", func(r l2FailReporter) {
		obs := buildLevel0BaselineDriverObs()
		obs.propTraces[0] = append(obs.propTraces[0], "corrupted")
		auditDriverFourModeObs(r, obs, 1, 4)
	})
	mustDetect("driver_parity_genplan_trace_drift", "4-mode deterministic trace drift", func(r l2FailReporter) {
		obs := buildLevel0BaselineDriverObs()
		obs.planTraces[0] = append(obs.planTraces[0], "corrupted")
		obs.stepByStepTraces[0] = append(obs.stepByStepTraces[0], "corrupted")
		auditDriverFourModeObs(r, obs, 1, 4)
	})
	mustDetect("driver_parity_step_by_step_count_drift", "Plan.Run vs CheckInit+Step.Exec count mismatch", func(r l2FailReporter) {
		obs := buildLevel0BaselineDriverObs()
		obs.stepByStepTraces = nil
		auditDriverFourModeObs(r, obs, 1, 4)
	})
	mustDetect("driver_parity_step_by_step_drift", "Plan.Run vs CheckInit+Step.Exec mismatch", func(r l2FailReporter) {
		obs := buildLevel0BaselineDriverObs()
		obs.stepByStepTraces[0] = append(obs.stepByStepTraces[0], "extra-step")
		auditDriverFourModeObs(r, obs, 1, 4)
	})
	mustDetect("driver_parity_invariant_snapshot_drift", "4-mode invariant trace drift", func(r l2FailReporter) {
		obs := buildLevel0BaselineDriverObs()
		obs.planInvTraces[0][0] = "inv1:corrupted"
		obs.stepByStepInvTrace[0][0] = "inv1:corrupted"
		auditDriverFourModeObs(r, obs, 1, 4)
	})
	mustDetect("driver_parity_replay_draw_leak", "Driver.Replay emitted Choice-IR events", func(r l2FailReporter) {
		obs := buildLevel0BaselineDriverObs()
		obs.replayAfterLen = obs.replayBeforeLen + 1
		auditDriverFourModeObs(r, obs, 1, 4)
	})
	mustDetect("driver_parity_replay_trajectory_drift", "Replay standalone vs active *T mismatch", func(r l2FailReporter) {
		obs := buildLevel0BaselineDriverObs()
		obs.replayActTrace = append(obs.replayActTrace, "diverged")
		auditDriverFourModeObs(r, obs, 1, 4)
	})
	mustDetect("driver_parity_replay_model_snap_drift", "Replay standalone vs active *T mismatch", func(r l2FailReporter) {
		obs := buildLevel0BaselineDriverObs()
		obs.replayActSnap.sum = 999
		auditDriverFourModeObs(r, obs, 1, 4)
	})

	// 4. Driver Choice-IR Span framing faults.
	mustDetect("driver_framing_unclosed_outer_spandraw", "outer SpanDraw missing closing PopSpan", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "plan"),
			ir.PushSpanEvent(ir.SpanCollection, ""),
		}, 1, 2, true, true)
	})
	mustDetect("driver_framing_nested_spandraw", "forbidden nested SpanDraw", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "nested"),
			ir.PopSpanEvent(),
		}, 1, 2, false, true)
	})
	mustDetect("driver_framing_maxsteps_zero_nonempty", "MaxSteps == 0 emitted non-empty Choice-IR events", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.BoolEvent(false),
		}, 0, 0, false, false)
	})
	mustDetect("driver_framing_unbalanced_spantree", "BuildSpanTree failed on Driver tape", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PopSpanEvent(),
		}, 1, 2, false, true)
	})
	mustDetect("driver_framing_wrong_root_span", "expected single top-level SpanCollection", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.PopSpanEvent(),
		}, 1, 2, false, true)
	})
	mustDetect("driver_framing_missing_length_header", "variable-step Driver missing EvInt length header", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PopSpanEvent(),
		}, 1, 2, false, true)
	})
	mustDetect("driver_framing_length_below_min", "Driver SpanCollection length 0 outside [1, 2]", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(0),
			ir.PopSpanEvent(),
		}, 1, 2, false, true)
	})
	mustDetect("driver_framing_length_above_max", "Driver SpanCollection length 3 outside [1, 2]", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(3),
			ir.PopSpanEvent(),
		}, 1, 2, false, true)
	})
	mustDetect("driver_framing_fixed_unexpected_length", "fixed-step Driver (1..1) unexpectedly emitted EvInt length header", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(1),
			ir.PopSpanEvent(),
		}, 1, 1, false, true)
	})
	mustDetect("driver_framing_desynced_length_header", "SpanCollection children count = 0, want exact recorded length 2", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.IntEvent(2),
			ir.PopSpanEvent(),
		}, 1, 3, false, true)
	})
	mustDetect("driver_framing_tagged_spanaction", "want untagged SpanAction", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanAction, "badtag"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}, 1, 1, false, true)
	})
	mustDetect("driver_framing_action_missing_branch", "action #0 children=0, want 1 SpanBranch", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}, 1, 1, false, true)
	})
	mustDetect("driver_framing_untagged_spanbranch", "want tagged SpanBranch", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.PushSpanEvent(ir.SpanBranch, ""),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}, 1, 1, false, true)
	})
	mustDetect("driver_framing_trailing_event_after_branch", "did not pop SpanAction immediately after SpanBranch", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.PopSpanEvent(),
			ir.BoolEvent(false),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}, 1, 1, false, true)
	})
	mustDetect("driver_framing_step0_unomitted_choice", "step 0 (single eligible op) must omit EvChoice", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.ChoiceEvent(0),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}, 1, 1, false, true)
	})
	mustDetect("driver_framing_nonchoice_before_branch", "invalid pre-branch events", func(r l2FailReporter) {
		auditDriverTapeFraming(r, []ir.Event{
			ir.PushSpanEvent(ir.SpanCollection, ""),
			ir.PushSpanEvent(ir.SpanAction, ""),
			ir.BoolEvent(true),
			ir.PushSpanEvent(ir.SpanBranch, "0"),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
			ir.PopSpanEvent(),
		}, 1, 1, false, false)
	})
}

// --- Compositional Meta-Property AST Oracle (MetaPropertyOracle) ---

type metaNodeKind uint8

const (
	metaDrawValues metaNodeKind = iota
	metaFilterSat
	metaFilterUnsat
	metaDeferredTree
	metaDriverRun
	metaDriverPlan
	metaSeq
	metaLoop
	metaBranch
	metaLifecycle
	metaFault
)

type metaFaultMode uint8

const (
	metaFaultNone metaFaultMode = iota
	metaFaultError
	metaFaultFatal
	metaFaultPanic
	metaFaultDiscard
)

type metaNode struct {
	kind      metaNodeKind
	tag       string
	minSteps  int
	maxSteps  int
	faultMode metaFaultMode
	threshold int
	maxSum    int
	children  []*metaNode
}

type metaProgram struct {
	name   string
	checks int
	seed   uint64
	root   *metaNode
}

type metaActionKind uint8

const (
	metaActError metaActionKind = iota
	metaActFatal
	metaActPanic
	metaActDiscard
)

type metaTrialObs struct {
	actions          []metaActionKind
	hasDrawOrDriver  bool
	discardSite      string
	labels           map[string]bool
	targets          map[string]float64
	driverExecuted   map[string]int
	driverIneligible map[string]int
	driverEarlyStops int
	expectedOnFail   []string
	forbiddenOnFail  []string
	filterVals       []int
	driverSteps      [][3]int
	cleanupsReg      int
	cleanupsRan      int
	sum              int
}

type metaWitnessObs struct {
	discarded   bool
	discardSite string
	filterVals  []int
	driverSteps [][3]int
}

type metaFuzzObs struct {
	spyKind spyFailKind
	spyErr  string
	obs     metaTrialObs
}

type metaTranscript struct {
	name             string
	configuredChecks int
	checkKind        spyFailKind
	checkErr         string
	stats            Stats
	searchTrials     []metaTrialObs
	acceptedShrinks  []metaWitnessObs
	finalWitness     *metaTrialObs
	hasReplay        bool
	replayKind       spyFailKind
	replayErr        string
	replayStats      Stats
	replayObs        *metaTrialObs
	fuzzRuns         []metaFuzzObs
}

// metaDriverObs independently tracks per-phase DriverStats from model and Pre
// execution with zero reads of internal *T telemetry fields.
type metaDriverObs struct {
	minSteps   int
	roundElig  int
	exec       map[string]int
	inelig     map[string]int
	earlyStops int
}

func newMetaDriverObs(minSteps int) *metaDriverObs {
	return &metaDriverObs{minSteps: minSteps}
}

func (o *metaDriverObs) notePreResult(op string, isFirstPosOp, isLastPosOp, ok bool, curSteps int) {
	if o == nil {
		return
	}
	if isFirstPosOp {
		o.roundElig = 0
	}
	if ok {
		o.roundElig++
	} else {
		if o.inelig == nil {
			o.inelig = make(map[string]int, 4)
		}
		o.inelig[op]++
	}
	if isLastPosOp && o.roundElig == 0 && curSteps >= o.minSteps {
		o.earlyStops++
	}
}

func (o *metaDriverObs) noteExec(op string) {
	if o == nil {
		return
	}
	if o.exec == nil {
		o.exec = make(map[string]int, 4)
	}
	o.exec[op]++
}

type metaCounterModel struct {
	open    bool
	closed  bool
	val     int
	steps   int
	tracker *metaDriverObs
}

type metaCounterSUT struct {
	open   bool
	closed bool
	val    int
	steps  int
}

type metaCounterSnap struct {
	open   bool
	closed bool
	val    int
}

func buildMetaCounterDriver(minSteps, maxSteps int) *Driver[metaCounterModel, *metaCounterSUT] {
	initOp := Op("MetaInit",
		func(m *metaCounterModel) {
			m.open = true
			m.steps++
			m.tracker.noteExec("MetaInit")
		},
		func(_ *T, s *metaCounterSUT) {
			s.open = true
			s.steps++
		},
	).Pre(func(m *metaCounterModel) bool {
		ok := !m.open && !m.closed
		m.tracker.notePreResult("MetaInit", true, false, ok, m.steps)
		return ok
	})

	addOp := OpIn("MetaAdd",
		func(*metaCounterModel) *Gen[int] { return Range(1, 5) },
		func(m *metaCounterModel, v int) {
			m.val += v
			m.steps++
			m.tracker.noteExec("MetaAdd")
		},
		func(_ *T, s *metaCounterSUT, v int) {
			s.val += v
			s.steps++
		},
	).Pre(func(m *metaCounterModel) bool {
		ok := m.open && !m.closed
		m.tracker.notePreResult("MetaAdd", false, false, ok, m.steps)
		return ok
	}).Weight(3)

	snapOp := OpOut("MetaSnap",
		func(m *metaCounterModel) int {
			m.steps++
			m.tracker.noteExec("MetaSnap")
			return m.val
		},
		func(t *T, s *metaCounterSUT, want int) {
			s.steps++
			if s.val != want {
				t.Fatalf("MetaSnap mismatch: got %d, want %d", s.val, want)
			}
		},
	).Pre(func(m *metaCounterModel) bool {
		ok := m.open && !m.closed
		m.tracker.notePreResult("MetaSnap", false, false, ok, m.steps)
		return ok
	})

	sealOp := Op("MetaSeal",
		func(m *metaCounterModel) {
			m.closed = true
			m.steps++
			m.tracker.noteExec("MetaSeal")
		},
		func(_ *T, s *metaCounterSUT) {
			s.closed = true
			s.steps++
		},
	).Pre(func(m *metaCounterModel) bool {
		ok := m.open && !m.closed && m.steps >= minSteps && m.val >= 3
		m.tracker.notePreResult("MetaSeal", false, true, ok, m.steps)
		return ok
	}).Weight(2)

	// Static Weight(0) op: Pre(&m) MUST never execute or increment DriverStats.Ineligible.
	deadOp := Op("MetaDead",
		func(*metaCounterModel) {},
		func(*T, *metaCounterSUT) {},
	).Pre(func(*metaCounterModel) bool {
		panic("MetaDead Weight(0) Pre must never be evaluated during generation or shrink-pre-drop")
	}).Weight(0)

	base := NewDriver([]Operation[metaCounterModel, *metaCounterSUT]{initOp, addOp, snapOp, sealOp, deadOp}, WithSteps(minSteps, maxSteps))
	return WithInvariant(base,
		func(m *metaCounterModel) metaCounterSnap {
			return metaCounterSnap{open: m.open, closed: m.closed, val: m.val}
		},
		func(t *T, s *metaCounterSUT, snap metaCounterSnap) {
			if s.open != snap.open || s.closed != snap.closed || s.val != snap.val {
				t.Fatalf("MetaCounter invariant mismatch: sut=%+v snap=%+v", *s, snap)
			}
		},
	)
}

type metaRecTree struct {
	val   int
	left  *metaRecTree
	right *metaRecTree
}

func (tr *metaRecTree) sumAndDepth() (sum, depth int) {
	if tr == nil {
		return 0, 0
	}
	ls, ld := tr.left.sumAndDepth()
	rs, rd := tr.right.sumAndDepth()
	return tr.val + ls + rs, 1 + max(ld, rd)
}

func buildMetaDeferredTreeGen() *Gen[*metaRecTree] {
	var treeGen *Gen[*metaRecTree]
	treeGen = Deferred(func() *Gen[*metaRecTree] {
		leaf := Map(Range(0, 4), func(v int) *metaRecTree {
			return &metaRecTree{val: v}
		})
		branch := Custom(func(t *T) *metaRecTree {
			return &metaRecTree{
				val:   Range(1, 3).draw(t),
				left:  treeGen.draw(t),
				right: treeGen.draw(t),
			}
		})
		return Weighted(Alt(3, leaf), Alt(1, branch))
	})
	return treeGen
}

type metaCompiledEnv struct {
	drivers    map[[2]int]*Driver[metaCounterModel, *metaCounterSUT]
	planGens   map[[2]int]*Gen[Plan[metaCounterModel, *metaCounterSUT]]
	planObsMu  sync.Mutex
	curPlanObs *metaDriverObs
	recGen     *Gen[*metaRecTree]
	satFiltG   func(obs *metaTrialObs, mu *sync.Mutex, tag string) *Gen[int]
	unsatDrv   *Driver[metaCounterModel, *metaCounterSUT]
}

func compileMetaEnv(root *metaNode) *metaCompiledEnv {
	env := &metaCompiledEnv{
		drivers:  make(map[[2]int]*Driver[metaCounterModel, *metaCounterSUT]),
		planGens: make(map[[2]int]*Gen[Plan[metaCounterModel, *metaCounterSUT]]),
		recGen:   buildMetaDeferredTreeGen(),
		unsatDrv: buildMetaCounterDriver(1, 2),
	}
	var walk func(n *metaNode)
	walk = func(n *metaNode) {
		if n == nil {
			return
		}
		switch n.kind {
		case metaDriverRun:
			k := [2]int{n.minSteps, n.maxSteps}
			if _, ok := env.drivers[k]; !ok {
				env.drivers[k] = buildMetaCounterDriver(n.minSteps, n.maxSteps)
			}
		case metaDriverPlan:
			k := [2]int{n.minSteps, n.maxSteps}
			if _, ok := env.planGens[k]; !ok {
				drv := buildMetaCounterDriver(n.minSteps, n.maxSteps)
				env.planGens[k] = drv.GenPlan(func() metaCounterModel {
					env.planObsMu.Lock()
					tr := env.curPlanObs
					env.planObsMu.Unlock()
					return metaCounterModel{tracker: tr}
				})
			}
		}
		for _, ch := range n.children {
			walk(ch)
		}
	}
	walk(root)
	env.satFiltG = func(obs *metaTrialObs, mu *sync.Mutex, tag string) *Gen[int] {
		return Custom(func(at *T) int {
			v := Range(0, 10).draw(at)
			at.Logf("spec-filter-log-%s-%d", tag, v)
			if v%2 != 0 {
				specLbl := "spec_rejected_lbl_" + tag
				specOnFail := "SPEC_ROLLED_BACK_ONFAIL_" + tag
				at.Event(specLbl)
				at.Target("spec_rejected_tgt_"+tag, 999)
				at.OnFailure(func() string { return specOnFail })
				mu.Lock()
				obs.forbiddenOnFail = append(obs.forbiddenOnFail, specOnFail)
				mu.Unlock()
			} else {
				okOnFail := "ACCEPTED_FILTER_ONFAIL_" + tag
				at.OnFailure(func() string { return okOnFail })
			}
			return v
		}).Filter(func(v int) bool { return v%2 == 0 })
	}
	return env
}

func evalMetaASTOnTrial(at *T, n *metaNode, cenv *metaCompiledEnv, obs *metaTrialObs, mu *sync.Mutex, trackObs bool) {
	if n == nil {
		return
	}
	addLabel := func(lbl string) {
		if !trackObs {
			return
		}
		mu.Lock()
		if obs.labels == nil {
			obs.labels = make(map[string]bool)
		}
		obs.labels[lbl] = true
		mu.Unlock()
	}
	addTarget := func(lbl string, score float64) {
		if !trackObs {
			return
		}
		mu.Lock()
		if obs.targets == nil {
			obs.targets = make(map[string]float64)
		}
		if prev, ok := obs.targets[lbl]; !ok || score > prev {
			obs.targets[lbl] = score
		}
		mu.Unlock()
	}
	addDrvObs := func(tr *metaDriverObs) {
		if !trackObs || tr == nil {
			return
		}
		mu.Lock()
		for op, cnt := range tr.exec {
			if cnt > 0 {
				if obs.driverExecuted == nil {
					obs.driverExecuted = make(map[string]int)
				}
				obs.driverExecuted[op] += cnt
			}
		}
		for op, cnt := range tr.inelig {
			if cnt > 0 {
				if obs.driverIneligible == nil {
					obs.driverIneligible = make(map[string]int)
				}
				obs.driverIneligible[op] += cnt
			}
		}
		obs.driverEarlyStops += tr.earlyStops
		mu.Unlock()
	}

	noteDrawOrDriver := func() {
		mu.Lock()
		obs.hasDrawOrDriver = true
		mu.Unlock()
	}

	switch n.kind {
	case metaDrawValues:
		noteDrawOrDriver()
		x := Range(0, 12).Draw(at, "x_"+n.tag)
		b := Bool().Draw(at, "b_"+n.tag)
		s := String(0, 3, ASCII()).Draw(at, "s_"+n.tag)
		xs := Slice(Range(0, 5), 0, 3).Draw(at, "xs_"+n.tag)
		sub := Subslice([]int{10, 20, 30}, 0, 2).Draw(at, "sub_"+n.tag)
		ps := PermSlice([]int{10, 20, 30}, 0, 2).Draw(at, "ps_"+n.tag)
		if x%2 == 0 {
			at.Classify("even_"+n.tag, true)
			addLabel("even_" + n.tag)
		} else {
			at.Classify("even_"+n.tag, false)
		}
		if at.mode == modeAuto && !at.standalone {
			at.Target("tgt_"+n.tag, float64(x))
			addTarget("tgt_"+n.tag, float64(x))
		}
		delta := x + len(s) + len(xs) + len(sub) + len(ps)
		if b {
			delta++
		}
		mu.Lock()
		obs.sum += delta
		mu.Unlock()

	case metaFilterSat:
		noteDrawOrDriver()
		okMarker := "ACCEPTED_FILTER_ONFAIL_" + n.tag
		v := cenv.satFiltG(obs, mu, n.tag).Draw(at, "fsat_"+n.tag)
		mu.Lock()
		obs.filterVals = append(obs.filterVals, v)
		obs.expectedOnFail = append(obs.expectedOnFail, okMarker)
		obs.sum += v
		mu.Unlock()

	case metaFilterUnsat:
		noteDrawOrDriver()
		forbidMarker := "UNSAT_ROLLED_BACK_ONFAIL_" + n.tag
		mu.Lock()
		obs.forbiddenOnFail = append(obs.forbiddenOnFail, forbidMarker)
		obs.actions = append(obs.actions, metaActDiscard)
		if obs.discardSite == "" {
			obs.discardSite = "filter_unsat_" + n.tag
		}
		mu.Unlock()
		_ = Custom(func(inner *T) int {
			v := Range(0, 2).draw(inner)
			inner.Log("unsat-spec-log")
			inner.Event("unsat_spec_lbl_" + n.tag)
			inner.Target("unsat_spec_tgt_"+n.tag, 500)
			inner.Verdict("unsat-spec-verdict")
			inner.OnFailure(func() string { return forbidMarker })
			m := metaCounterModel{}
			s := &metaCounterSUT{}
			cenv.unsatDrv.Run(inner, &m, s)
			return v
		}).Filter(func(int) bool { return false }).Draw(at, "funsat_"+n.tag)

	case metaDeferredTree:
		noteDrawOrDriver()
		tr := cenv.recGen.Draw(at, "tree_"+n.tag)
		sum, depth := tr.sumAndDepth()
		if depth > 17 {
			at.Fatalf("SpanRecursive exceeded max depth: %d", depth)
		}
		mu.Lock()
		obs.sum += sum
		mu.Unlock()

	case metaDriverRun:
		noteDrawOrDriver()
		drv := cenv.drivers[[2]int{n.minSteps, n.maxSteps}]
		var tracker *metaDriverObs
		if trackObs {
			tracker = newMetaDriverObs(n.minSteps)
		}
		m := metaCounterModel{tracker: tracker}
		s := &metaCounterSUT{}
		func() {
			defer func() {
				addDrvObs(tracker)
				mu.Lock()
				obs.driverSteps = append(obs.driverSteps, [3]int{s.steps, n.minSteps, n.maxSteps})
				obs.sum += m.val + s.steps
				mu.Unlock()
			}()
			drv.Run(at, &m, s)
		}()

	case metaDriverPlan:
		noteDrawOrDriver()
		pg := cenv.planGens[[2]int{n.minSteps, n.maxSteps}]
		var tracker *metaDriverObs
		if trackObs {
			tracker = newMetaDriverObs(n.minSteps)
		}
		cenv.planObsMu.Lock()
		cenv.curPlanObs = tracker
		cenv.planObsMu.Unlock()
		var planSteps int
		s := &metaCounterSUT{}
		func() {
			defer func() {
				cenv.planObsMu.Lock()
				cenv.curPlanObs = nil
				cenv.planObsMu.Unlock()
				addDrvObs(tracker)
				mu.Lock()
				obs.driverSteps = append(obs.driverSteps, [3]int{planSteps, n.minSteps, n.maxSteps})
				obs.sum += s.val + planSteps
				mu.Unlock()
			}()
			plan := pg.Draw(at, "plan_"+n.tag)
			planSteps = len(plan.Steps())
			plan.Run(at, s)
		}()

	case metaSeq:
		for _, ch := range n.children {
			evalMetaASTOnTrial(at, ch, cenv, obs, mu, trackObs)
		}

	case metaLoop:
		noteDrawOrDriver()
		iters := Range(1, 3).Draw(at, "loop_"+n.tag)
		for range iters {
			for _, ch := range n.children {
				evalMetaASTOnTrial(at, ch, cenv, obs, mu, trackObs)
			}
		}

	case metaBranch:
		noteDrawOrDriver()
		if Bool().Draw(at, "br_"+n.tag) {
			if len(n.children) > 0 {
				evalMetaASTOnTrial(at, n.children[0], cenv, obs, mu, trackObs)
			}
		} else if len(n.children) > 1 {
			evalMetaASTOnTrial(at, n.children[1], cenv, obs, mu, trackObs)
		}

	case metaLifecycle:
		marker := "META_ONFAIL_" + n.tag
		at.OnFailure(func() string { return marker })
		mu.Lock()
		obs.expectedOnFail = append(obs.expectedOnFail, marker)
		obs.cleanupsReg++
		mu.Unlock()
		at.Cleanup(func() {
			mu.Lock()
			obs.cleanupsRan++
			mu.Unlock()
		})

		var wg sync.WaitGroup
		wg.Add(1)
		workerLbl := "worker_" + n.tag
		go func() {
			defer wg.Done()
			at.Logf("worker-log-%s", n.tag)
			at.Event(workerLbl)
		}()
		wg.Wait()
		addLabel(workerLbl)

		innerSpy := newSpyTB(nil, "MetaNested_"+n.tag)
		Check(innerSpy, func(inner *T) {
			v := Range(0, 3).Draw(inner, "in_v")
			if v < 0 || v > 3 {
				inner.Fatalf("out of bounds %d", v)
			}
		}, WithChecks(3), WithSeed(17), WithEnv(nil))
		if innerSpy.Failed() {
			at.Fatalf("nested Check unexpectedly failed: %s", innerSpy.joinedErrors())
		}

	case metaFault:
		mu.Lock()
		curSum := obs.sum
		mu.Unlock()
		if curSum < n.threshold || (n.maxSum > 0 && curSum > n.maxSum) {
			return
		}
		switch n.faultMode {
		case metaFaultNone:
		case metaFaultError:
			mu.Lock()
			obs.actions = append(obs.actions, metaActError)
			mu.Unlock()
			at.Errorf("meta-err:%s sum=%d", n.tag, curSum)
		case metaFaultFatal:
			mu.Lock()
			obs.actions = append(obs.actions, metaActFatal)
			mu.Unlock()
			at.Fatalf("meta-fatal:%s sum=%d", n.tag, curSum)
		case metaFaultPanic:
			mu.Lock()
			obs.actions = append(obs.actions, metaActPanic)
			mu.Unlock()
			panic("meta-panic:" + n.tag)
		case metaFaultDiscard:
			reason := "meta-disc:" + n.tag
			mu.Lock()
			obs.actions = append(obs.actions, metaActDiscard)
			if obs.discardSite == "" {
				obs.discardSite = reason
			}
			mu.Unlock()
			at.Discard(reason)
		}
	}
}

func resolveMetaTrialOutcomeFlat(actions []metaActionKind) (failed, discarded bool) {
	for _, a := range actions {
		switch a {
		case metaActError, metaActFatal, metaActPanic:
			failed = true
		case metaActDiscard:
			discarded = true
		}
	}
	if failed {
		return true, discarded
	}
	return false, discarded
}

type metaRefExpectation struct {
	wantKind             spyFailKind
	wantChecks           int
	wantDiscards         int
	wantLabels           map[string]int
	wantTargets          map[string]float64
	wantDriverExecuted   map[string]int
	wantDriverIneligible map[string]int
	wantDriverEarlyStops int
}

// evalMetaReference computes expected failure category and aggregated telemetry
// strictly from flat per-trial observations with zero caching and zero assay calls.
func evalMetaReference(tx metaTranscript) metaRefExpectation {
	var exp metaRefExpectation
	sawPropertyFail := false
	sawNonDiscardedDrawOrDriver := false
	for _, tr := range tx.searchTrials {
		failed, discarded := resolveMetaTrialOutcomeFlat(tr.actions)
		if !failed && discarded {
			exp.wantDiscards++
			continue
		}
		exp.wantChecks++
		if tr.hasDrawOrDriver {
			sawNonDiscardedDrawOrDriver = true
		}
		for lbl := range tr.labels {
			if exp.wantLabels == nil {
				exp.wantLabels = make(map[string]int)
			}
			exp.wantLabels[lbl]++
		}
		for lbl, sc := range tr.targets {
			if exp.wantTargets == nil {
				exp.wantTargets = make(map[string]float64)
			}
			if prev, ok := exp.wantTargets[lbl]; !ok || sc > prev {
				exp.wantTargets[lbl] = sc
			}
		}
		for op, cnt := range tr.driverExecuted {
			if exp.wantDriverExecuted == nil {
				exp.wantDriverExecuted = make(map[string]int)
			}
			exp.wantDriverExecuted[op] += cnt
		}
		for op, cnt := range tr.driverIneligible {
			if exp.wantDriverIneligible == nil {
				exp.wantDriverIneligible = make(map[string]int)
			}
			exp.wantDriverIneligible[op] += cnt
		}
		exp.wantDriverEarlyStops += tr.driverEarlyStops
		if failed {
			sawPropertyFail = true
			break
		}
	}
	discCap := computeDiscardCap(tx.configuredChecks)
	switch {
	case sawPropertyFail:
		exp.wantKind = spyFailProperty
	case (exp.wantChecks == 0 && exp.wantDiscards > 0) || exp.wantDiscards > discCap:
		exp.wantKind = spyFailHealthDiscardExhaustion
	case !sawNonDiscardedDrawOrDriver:
		exp.wantKind = spyFailHealthZeroDraw
	default:
		exp.wantKind = spyPass
	}
	return exp
}

func auditMetaObsLegality(r l2FailReporter, progName, phase string, obs metaTrialObs, checkMinSteps bool) {
	r.Helper()
	if obs.cleanupsRan != obs.cleanupsReg {
		r.Fatalf("%s (%s): Cleanup leak: ran %d of %d registered cleanups",
			progName, phase, obs.cleanupsRan, obs.cleanupsReg)
	}
	for _, fv := range obs.filterVals {
		if fv%2 != 0 || fv < 0 || fv > 10 {
			r.Fatalf("%s (%s): out-of-domain Filter value %d (violated even [0,10] predicate)",
				progName, phase, fv)
		}
	}
	if checkMinSteps {
		for _, ds := range obs.driverSteps {
			got, minS, maxS := ds[0], ds[1], ds[2]
			if got < minS || got > maxS {
				r.Fatalf("%s (%s): Driver step count %d violated [%d, %d] bounds",
					progName, phase, got, minS, maxS)
			}
		}
	}
}

func auditMetaTranscript(r l2FailReporter, tx metaTranscript) {
	r.Helper()
	ref := evalMetaReference(tx)

	// 1. Exact failure category agreement.
	if tx.checkKind != ref.wantKind {
		r.Fatalf("%s: Check failure category = %s, want %s (err=%s)",
			tx.name, tx.checkKind, ref.wantKind, tx.checkErr)
	}

	// 2. Stats and DriverStats exact agreement & zero leaked discarded/rolled-back telemetry.
	if tx.stats.Checks != ref.wantChecks || tx.stats.Discards != ref.wantDiscards {
		r.Fatalf("%s: Stats (Checks=%d, Discards=%d) != reference (%d, %d)",
			tx.name, tx.stats.Checks, tx.stats.Discards, ref.wantChecks, ref.wantDiscards)
	}
	if !maps.Equal(tx.stats.Labels, ref.wantLabels) {
		r.Fatalf("%s: Stats.Labels = %v, want %v (leaked discarded/rolled-back label or miscount)",
			tx.name, tx.stats.Labels, ref.wantLabels)
	}
	if (len(ref.wantTargets) == 0 && tx.stats.Targets != nil) || !maps.Equal(tx.stats.Targets, ref.wantTargets) {
		r.Fatalf("%s: Stats.Targets = %v, want %v (leaked discarded/rolled-back target)",
			tx.name, tx.stats.Targets, ref.wantTargets)
	}
	if (len(ref.wantDriverExecuted) == 0 && tx.stats.Driver.Executed != nil) || !maps.Equal(tx.stats.Driver.Executed, ref.wantDriverExecuted) {
		r.Fatalf("%s: Stats.Driver.Executed = %v, want %v (leaked discarded/rolled-back Driver telemetry)",
			tx.name, tx.stats.Driver.Executed, ref.wantDriverExecuted)
	}
	if (len(ref.wantDriverIneligible) == 0 && tx.stats.Driver.Ineligible != nil) || !maps.Equal(tx.stats.Driver.Ineligible, ref.wantDriverIneligible) {
		r.Fatalf("%s: Stats.Driver.Ineligible = %v, want %v (leaked discarded/rolled-back Driver precondition telemetry)",
			tx.name, tx.stats.Driver.Ineligible, ref.wantDriverIneligible)
	}
	if tx.stats.Driver.EarlyStops != ref.wantDriverEarlyStops {
		r.Fatalf("%s: Stats.Driver.EarlyStops = %d, want %d (leaked discarded/rolled-back Driver early-stop telemetry)",
			tx.name, tx.stats.Driver.EarlyStops, ref.wantDriverEarlyStops)
	}

	// 3. Domain and Cleanup legality across all search trials.
	for i, st := range tx.searchTrials {
		failed, discarded := resolveMetaTrialOutcomeFlat(st.actions)
		// Only non-aborted passing trials require complete Driver [minSteps, maxSteps] loops
		// (an early Fatal/Panic mid-Driver legitimately records < minSteps on an open prefix!).
		auditMetaObsLegality(r, tx.name, fmt.Sprintf("search#%d", i), st, !failed && !discarded)
	}

	// 4. Shrink witness domain/minSteps legality, monotonic non-regression of non-discarded witnesses,
	//    OnFailure diagnostic preservation, and ASSAY_REPLAY equivalence.
	if tx.checkKind == spyFailProperty {
		if tx.finalWitness == nil {
			r.Fatalf("%s: PropertyFailure missing finalWitness observation", tx.name)
		}
		allWitnesses := make([]metaWitnessObs, 0, len(tx.acceptedShrinks)+1)
		allWitnesses = append(allWitnesses, tx.acceptedShrinks...)
		_, finalDisc := resolveMetaTrialOutcomeFlat(tx.finalWitness.actions)
		allWitnesses = append(allWitnesses, metaWitnessObs{
			discarded:   finalDisc,
			discardSite: tx.finalWitness.discardSite,
			filterVals:  tx.finalWitness.filterVals,
			driverSteps: tx.finalWitness.driverSteps,
		})

		seenNonDiscarded := false
		activeDiscardSite := ""
		for wi, w := range allWitnesses {
			for _, fv := range w.filterVals {
				if fv%2 != 0 || fv < 0 || fv > 10 {
					r.Fatalf("%s: witness #%d out-of-domain shrunk Filter value %d", tx.name, wi, fv)
				}
			}
			for _, ds := range w.driverSteps {
				if ds[0] < ds[1] || ds[0] > ds[2] {
					r.Fatalf("%s: witness #%d Driver minSteps/maxSteps violation: got %d, want [%d, %d]",
						tx.name, wi, ds[0], ds[1], ds[2])
				}
			}
			if !w.discarded {
				seenNonDiscarded = true
			} else {
				if seenNonDiscarded {
					r.Fatalf("%s: witness #%d regressed non-discarded witness to discard-tainted witness (%q)",
						tx.name, wi, w.discardSite)
				}
				if activeDiscardSite == "" {
					activeDiscardSite = w.discardSite
				} else if w.discardSite != activeDiscardSite {
					r.Fatalf("%s: witness #%d changed discard taint from %q to %q",
						tx.name, wi, activeDiscardSite, w.discardSite)
				}
			}
		}

		for _, wantMarker := range tx.finalWitness.expectedOnFail {
			if !strings.Contains(tx.checkErr, wantMarker) {
				r.Fatalf("%s: dropped OnFailure diagnostic %q from final failure output:\n%s",
					tx.name, wantMarker, tx.checkErr)
			}
		}
		for _, forbidMarker := range tx.finalWitness.forbiddenOnFail {
			if strings.Contains(tx.checkErr, forbidMarker) {
				r.Fatalf("%s: leaked rolled-back OnFailure diagnostic %q into final failure output:\n%s",
					tx.name, forbidMarker, tx.checkErr)
			}
		}

		if !tx.hasReplay || tx.replayObs == nil {
			r.Fatalf("%s: missing ASSAY_REPLAY execution for PropertyFailure", tx.name)
		}
		if tx.replayKind != spyFailProperty {
			r.Fatalf("%s: ASSAY_REPLAY divergence: kind=%s, want PropertyFailure (err=%s)",
				tx.name, tx.replayKind, tx.replayErr)
		}
		if tx.replayStats.Checks != 1 || tx.replayStats.ShrinkTrials != 0 || tx.replayStats.Targets != nil {
			r.Fatalf("%s: ASSAY_REPLAY Stats invariant violated: %+v", tx.name, tx.replayStats)
		}
		if !slices.Equal(tx.replayObs.filterVals, tx.finalWitness.filterVals) ||
			!slices.Equal(tx.replayObs.driverSteps, tx.finalWitness.driverSteps) {
			r.Fatalf("%s: ASSAY_REPLAY trajectory diverged from minimized counterexample:\nreplay=(%v, %v)\nfinal=(%v, %v)",
				tx.name, tx.replayObs.filterVals, tx.replayObs.driverSteps,
				tx.finalWitness.filterVals, tx.finalWitness.driverSteps)
		}
		for _, wantMarker := range tx.finalWitness.expectedOnFail {
			if !strings.Contains(tx.replayErr, wantMarker) {
				r.Fatalf("%s: ASSAY_REPLAY dropped OnFailure diagnostic %q:\n%s",
					tx.name, wantMarker, tx.replayErr)
			}
		}
	}

	// 5. MakeFuzz totality, outcome lattice, domain legality, and OnFailure diagnostic preservation.
	for fi, fz := range tx.fuzzRuns {
		failed, _ := resolveMetaTrialOutcomeFlat(fz.obs.actions)
		wantFuzzKind := spyPass
		if failed {
			wantFuzzKind = spyFailMakeFuzz
		}
		if fz.spyKind != wantFuzzKind {
			r.Fatalf("%s MakeFuzz#%d: spyKind=%s, want %s (err=%s)",
				tx.name, fi, fz.spyKind, wantFuzzKind, fz.spyErr)
		}
		auditMetaObsLegality(r, tx.name, fmt.Sprintf("fuzz#%d", fi), fz.obs, !failed)
		if failed {
			for _, wantMarker := range fz.obs.expectedOnFail {
				if !strings.Contains(fz.spyErr, wantMarker) {
					r.Fatalf("%s MakeFuzz#%d: dropped OnFailure diagnostic %q:\n%s",
						tx.name, fi, wantMarker, fz.spyErr)
				}
			}
			for _, forbidMarker := range fz.obs.forbiddenOnFail {
				if strings.Contains(fz.spyErr, forbidMarker) {
					r.Fatalf("%s MakeFuzz#%d: leaked rolled-back OnFailure diagnostic %q:\n%s",
						tx.name, fi, forbidMarker, fz.spyErr)
				}
			}
		}
	}
}

func executeMetaProgram(prog metaProgram) metaTranscript {
	cenv := compileMetaEnv(prog.root)
	tx := metaTranscript{
		name:             prog.name,
		configuredChecks: prog.checks,
	}

	var mu sync.Mutex
	inReplayPhase := false
	adaptiveWitnessByDigest := make(map[string]metaWitnessObs)

	prop := func(at *T) {
		var obs metaTrialObs
		var obsMu sync.Mutex
		isTopSearch := (at.mode == modeAuto || at.mode == modeMustExhaust) && !at.standalone
		isAdaptiveShrink := at.mode == modeAdaptiveReplay && !at.standalone
		isFinalVerify := at.mode == modeStrictReplay && at.strict != nil && at.strict.isFlakyCheck && at.captureDraws
		isAssayReplay := at.mode == modeStrictReplay && inReplayPhase

		at.Cleanup(func() {
			obsMu.Lock()
			snap := obs
			snap.actions = slices.Clone(obs.actions)
			snap.labels = maps.Clone(obs.labels)
			snap.targets = maps.Clone(obs.targets)
			snap.driverExecuted = maps.Clone(obs.driverExecuted)
			snap.driverIneligible = maps.Clone(obs.driverIneligible)
			snap.expectedOnFail = slices.Clone(obs.expectedOnFail)
			snap.forbiddenOnFail = slices.Clone(obs.forbiddenOnFail)
			snap.filterVals = slices.Clone(obs.filterVals)
			snap.driverSteps = slices.Clone(obs.driverSteps)
			obsMu.Unlock()

			var adaptiveDigest string
			var adaptiveRejected bool
			if isAdaptiveShrink {
				at.mu.Lock()
				adaptiveRejected = at.shrinkRejected || at.contractErr != ""
				if !adaptiveRejected {
					adaptiveDigest = fmt.Sprintf("%x", ir.TapeDigest(at.tape.Events))
				}
				at.mu.Unlock()
			}

			mu.Lock()
			defer mu.Unlock()
			switch {
			case isTopSearch:
				tx.searchTrials = append(tx.searchTrials, snap)
				if failed, disc := resolveMetaTrialOutcomeFlat(snap.actions); failed {
					tx.acceptedShrinks = append(tx.acceptedShrinks, metaWitnessObs{
						discarded:   disc,
						discardSite: snap.discardSite,
						filterVals:  snap.filterVals,
						driverSteps: snap.driverSteps,
					})
				}
			case isAdaptiveShrink:
				if !adaptiveRejected {
					if failed, disc := resolveMetaTrialOutcomeFlat(snap.actions); failed {
						adaptiveWitnessByDigest[adaptiveDigest] = metaWitnessObs{
							discarded:   disc,
							discardSite: snap.discardSite,
							filterVals:  snap.filterVals,
							driverSteps: snap.driverSteps,
						}
					}
				}
			case isFinalVerify:
				cp := snap
				tx.finalWitness = &cp
			case isAssayReplay:
				cp := snap
				tx.replayObs = &cp
			}
		})

		evalMetaASTOnTrial(at, prog.root, cenv, &obs, &obsMu, isTopSearch || isFinalVerify || isAssayReplay)
	}

	spyCheck := newSpyTB(nil, "MetaOracle_"+prog.name)
	tx.stats = Check(spyCheck, prop,
		WithChecks(prog.checks),
		WithSeed(prog.seed),
		WithShrinkTrials(80),
		mapEnv(map[string]string{"ASSAY_VERBOSE": "1"}),
	)
	tx.checkKind = spyCheck.failureKind()
	tx.checkErr = spyCheck.joinedErrors()
	for _, line := range strings.Split(spyCheck.outBuf.String(), "\n") {
		const prefix = "assay: shrink accepted candidate ("
		if !strings.HasPrefix(line, prefix) {
			continue
		}
		if idx := strings.Index(line, "digest="); idx >= 0 {
			digHex := strings.TrimSuffix(strings.TrimSpace(line[idx+len("digest="):]), ")")
			mu.Lock()
			w, ok := adaptiveWitnessByDigest[digHex]
			mu.Unlock()
			if ok {
				tx.acceptedShrinks = append(tx.acceptedShrinks, w)
			}
		}
	}

	if tok, ok := extractReplayToken(tx.checkErr); ok {
		tx.hasReplay = true
		inReplayPhase = true
		spyRep := newSpyTB(nil, "MetaOracle_"+prog.name)
		tx.replayStats = Check(spyRep, prop,
			WithSeed(prog.seed),
			mapEnv(map[string]string{"ASSAY_REPLAY": tok}),
		)
		inReplayPhase = false
		tx.replayKind = spyRep.failureKind()
		tx.replayErr = spyRep.joinedErrors()
	}

	fuzzInputs := [][]byte{
		nil,
		{0x01, 0x02, 0x03, 0x04},
		{0xff, 0x08, 0x04, 0x02, 0x01, 0x00, 0x7f, 0x03},
	}
	for _, data := range fuzzInputs {
		var fObs metaTrialObs
		var fMu sync.Mutex
		fSpy := newSpyTB(nil, "MetaFuzz_"+prog.name)
		runMakeFuzzTarget(fSpy, func(at *T) {
			evalMetaASTOnTrial(at, prog.root, cenv, &fObs, &fMu, true)
		}, data)
		tx.fuzzRuns = append(tx.fuzzRuns, metaFuzzObs{
			spyKind: fSpy.failureKind(),
			spyErr:  fSpy.joinedErrors(),
			obs:     fObs,
		})
	}
	return tx
}

func enumerateLowDepthMetaPrograms() []metaProgram {
	features := []*metaNode{
		{kind: metaDrawValues, tag: "dv"},
		{kind: metaFilterSat, tag: "fs"},
		{kind: metaFilterUnsat, tag: "fu"},
		{kind: metaDeferredTree, tag: "dt"},
		{kind: metaDriverRun, tag: "dr", minSteps: 1, maxSteps: 3},
		{kind: metaDriverPlan, tag: "dp", minSteps: 2, maxSteps: 4},
		{kind: metaLoop, tag: "lp", children: []*metaNode{{kind: metaDriverRun, tag: "lpd", minSteps: 1, maxSteps: 2}}},
		{kind: metaLifecycle, tag: "lc"},
	}
	faults := []struct {
		suffix string
		mode   metaFaultMode
		thresh int
	}{
		{"pass", metaFaultNone, 0},
		{"err", metaFaultError, 3},
		{"fatal", metaFaultFatal, 4},
		{"panic", metaFaultPanic, 5},
		{"discard", metaFaultDiscard, 4},
	}

	var progs []metaProgram
	idx := 0
	for fi, feat := range features {
		for _, fl := range faults {
			idx++
			progs = append(progs, metaProgram{
				name:   fmt.Sprintf("enum_f%d_%s", fi, fl.suffix),
				checks: 10,
				seed:   uint64(100 + idx),
				root: &metaNode{
					kind: metaSeq,
					children: []*metaNode{
						feat,
						{kind: metaFault, tag: fl.suffix, faultMode: fl.mode, threshold: fl.thresh},
					},
				},
			})
		}
	}

	// Explicit Fail > Discard + Lifecycle + Filter + Driver pairwise compositions:
	progs = append(progs,
		metaProgram{
			name:   "enum_error_then_unsat_filter_discard",
			checks: 10,
			seed:   701,
			root: &metaNode{
				kind: metaSeq,
				children: []*metaNode{
					{kind: metaFilterSat, tag: "pre_fs"},
					{kind: metaLifecycle, tag: "pre_lc"},
					{kind: metaFault, tag: "pre_err", faultMode: metaFaultError, threshold: 4},
					{kind: metaFilterUnsat, tag: "post_fu"},
				},
			},
		},
		metaProgram{
			name:   "enum_error_then_conditional_discard_tightening",
			checks: 20,
			seed:   702,
			root: &metaNode{
				kind: metaSeq,
				children: []*metaNode{
					{kind: metaFilterSat, tag: "tight_fs"},
					{kind: metaBranch, tag: "tight_br", children: []*metaNode{
						{
							kind: metaSeq,
							children: []*metaNode{
								{kind: metaFault, tag: "shared_tight", faultMode: metaFaultError, threshold: 8},
								{kind: metaFault, tag: "shared_tight", faultMode: metaFaultDiscard, threshold: 8},
							},
						},
						{
							kind: metaSeq,
							children: []*metaNode{
								{kind: metaFault, tag: "shared_tight", faultMode: metaFaultError, threshold: 2},
								{kind: metaFault, tag: "shared_tight", faultMode: metaFaultDiscard, threshold: 2, maxSum: 4},
							},
						},
					}},
				},
			},
		},
	)
	return progs
}

func synthRandomMetaNode(rng *rand.Rand, depth, idSeq int) (*metaNode, int) {
	idSeq++
	tag := strconv.Itoa(idSeq)
	if depth <= 0 {
		switch rng.IntN(6) {
		case 0:
			return &metaNode{kind: metaDrawValues, tag: tag}, idSeq
		case 1:
			return &metaNode{kind: metaFilterSat, tag: tag}, idSeq
		case 2:
			return &metaNode{kind: metaDeferredTree, tag: tag}, idSeq
		case 3:
			minS := 1 + rng.IntN(2)
			return &metaNode{kind: metaDriverRun, tag: tag, minSteps: minS, maxSteps: minS + 1 + rng.IntN(2)}, idSeq
		case 4:
			minS := 1 + rng.IntN(2)
			return &metaNode{kind: metaDriverPlan, tag: tag, minSteps: minS, maxSteps: minS + 1 + rng.IntN(2)}, idSeq
		default:
			return &metaNode{kind: metaLifecycle, tag: tag}, idSeq
		}
	}

	switch rng.IntN(4) {
	case 0:
		c1, s1 := synthRandomMetaNode(rng, depth-1, idSeq)
		c2, s2 := synthRandomMetaNode(rng, depth-1, s1)
		return &metaNode{kind: metaSeq, tag: tag, children: []*metaNode{c1, c2}}, s2
	case 1:
		body, s1 := synthRandomMetaNode(rng, depth-1, idSeq)
		return &metaNode{kind: metaLoop, tag: tag, children: []*metaNode{body}}, s1
	case 2:
		l, s1 := synthRandomMetaNode(rng, depth-1, idSeq)
		r, s2 := synthRandomMetaNode(rng, depth-1, s1)
		return &metaNode{kind: metaBranch, tag: tag, children: []*metaNode{l, r}}, s2
	default:
		ch, s1 := synthRandomMetaNode(rng, depth-1, idSeq)
		modes := []metaFaultMode{metaFaultNone, metaFaultError, metaFaultFatal, metaFaultPanic, metaFaultDiscard}
		fm := modes[rng.IntN(len(modes))]
		return &metaNode{
			kind: metaSeq,
			tag:  tag,
			children: []*metaNode{
				ch,
				{kind: metaFault, tag: "rf_" + tag, faultMode: fm, threshold: 4 + rng.IntN(8)},
			},
		}, s1
	}
}

func generateRandomMetaPrograms(seed uint64, count int) []metaProgram {
	rng := rand.New(rand.NewPCG(seed, 0xa55a1))
	progs := make([]metaProgram, count)
	for i := range count {
		body, nextID := synthRandomMetaNode(rng, 2, i*100)
		progs[i] = metaProgram{
			name:   fmt.Sprintf("rand_ast_%02d", i),
			checks: 10,
			seed:   uint64(5000 + nextID),
			root: &metaNode{
				kind: metaSeq,
				children: []*metaNode{
					{kind: metaDrawValues, tag: fmt.Sprintf("anchor_%d", i)},
					body,
				},
			},
		}
	}
	return progs
}

// --- Direct Fault-Injection Unit Tests for MetaPropertyOracle ---
// Pure stdlib harness self-tests with zero invocations of Check, MakeFuzz, or AssertShrinks.

func buildLevel0BaselineMetaTranscript() metaTranscript {
	finalObs := metaTrialObs{
		actions:          []metaActionKind{metaActError},
		hasDrawOrDriver:  true,
		expectedOnFail:   []string{"ACCEPTED_FILTER_ONFAIL_b_fs", "META_ONFAIL_b_lc"},
		forbiddenOnFail:  []string{"SPEC_ROLLED_BACK_ONFAIL_b_fs"},
		filterVals:       []int{2},
		driverSteps:      [][3]int{{2, 2, 3}},
		cleanupsReg:      1,
		cleanupsRan:      1,
		driverExecuted:   map[string]int{"MetaInit": 1, "MetaAdd": 1},
		driverIneligible: map[string]int{"MetaAdd": 1, "MetaSnap": 1, "MetaSeal": 2, "MetaInit": 1},
	}
	repObs := metaTrialObs{
		actions:         []metaActionKind{metaActError},
		hasDrawOrDriver: true,
		filterVals:      []int{2},
		driverSteps:     [][3]int{{2, 2, 3}},
		cleanupsReg:     1,
		cleanupsRan:     1,
	}
	errMsg := "assay: property failed on check #1\nACCEPTED_FILTER_ONFAIL_b_fs\nMETA_ONFAIL_b_lc\nASSAY_REPLAY=\"assay1:baseline\""
	return metaTranscript{
		name:             "baseline_level0_meta_tx",
		configuredChecks: 12,
		checkKind:        spyFailProperty,
		checkErr:         errMsg,
		stats: Stats{
			Checks:       1,
			Discards:     1,
			Seed:         4242,
			ShrinkTrials: 4,
			Labels:       map[string]int{"worker_b_lc": 1},
			Targets:      map[string]float64{"tgt_b": 6},
			Driver: DriverStats{
				Executed:   map[string]int{"MetaInit": 1, "MetaAdd": 2, "MetaSeal": 1},
				Ineligible: map[string]int{"MetaAdd": 5, "MetaSnap": 4, "MetaSeal": 3, "MetaInit": 3},
				EarlyStops: 1,
			},
		},
		searchTrials: []metaTrialObs{
			{
				// Discarded trial whose speculative/discarded telemetry MUST NOT enter Stats!
				actions:          []metaActionKind{metaActDiscard},
				hasDrawOrDriver:  true,
				discardSite:      "meta-disc:early",
				labels:           map[string]bool{"discarded_lbl": true},
				targets:          map[string]float64{"tgt_b": 99},
				driverExecuted:   map[string]int{"MetaInit": 1},
				driverIneligible: map[string]int{"MetaAdd": 1},
				driverEarlyStops: 1,
				filterVals:       []int{0},
				driverSteps:      [][3]int{{1, 2, 3}},
				cleanupsReg:      1,
				cleanupsRan:      1,
			},
			{
				actions:          []metaActionKind{metaActError},
				hasDrawOrDriver:  true,
				labels:           map[string]bool{"worker_b_lc": true},
				targets:          map[string]float64{"tgt_b": 6},
				driverExecuted:   map[string]int{"MetaInit": 1, "MetaAdd": 2, "MetaSeal": 1},
				driverIneligible: map[string]int{"MetaAdd": 5, "MetaSnap": 4, "MetaSeal": 3, "MetaInit": 3},
				driverEarlyStops: 1,
				expectedOnFail:   []string{"ACCEPTED_FILTER_ONFAIL_b_fs", "META_ONFAIL_b_lc"},
				filterVals:       []int{4},
				driverSteps:      [][3]int{{3, 2, 4}},
				cleanupsReg:      1,
				cleanupsRan:      1,
			},
		},
		acceptedShrinks: []metaWitnessObs{
			{
				discarded:   false,
				filterVals:  []int{2},
				driverSteps: [][3]int{{2, 2, 3}},
			},
		},
		finalWitness: &finalObs,
		hasReplay:    true,
		replayKind:   spyFailProperty,
		replayErr:    errMsg,
		replayStats: Stats{
			Checks: 1,
			Seed:   4242,
			Labels: map[string]int{"worker_b_lc": 1},
		},
		replayObs: &repObs,
		fuzzRuns: []metaFuzzObs{
			{
				spyKind: spyPass,
				obs: metaTrialObs{
					hasDrawOrDriver: true,
					filterVals:      []int{0},
					driverSteps:     [][3]int{{2, 2, 3}},
					cleanupsReg:     1,
					cleanupsRan:     1,
				},
			},
		},
	}
}

func TestMetaPropertyOracleDetectsMutatedTranscripts(t *testing.T) {
	baseTx := buildLevel0BaselineMetaTranscript()

	// Positive harness baseline control: genuine transcript passes auditMetaTranscript cleanly.
	if failed, msg := runL2AuditCapture(func(r l2FailReporter) {
		auditMetaTranscript(r, baseTx)
	}); failed {
		t.Fatalf("positive baseline meta transcript unexpectedly failed auditor: %s", msg)
	}

	cloneTx := func() metaTranscript {
		cp := baseTx
		cp.stats.Labels = maps.Clone(baseTx.stats.Labels)
		cp.stats.Targets = maps.Clone(baseTx.stats.Targets)
		cp.stats.Driver.Executed = maps.Clone(baseTx.stats.Driver.Executed)
		cp.stats.Driver.Ineligible = maps.Clone(baseTx.stats.Driver.Ineligible)
		cp.searchTrials = slices.Clone(baseTx.searchTrials)
		for i := range cp.searchTrials {
			cp.searchTrials[i].labels = maps.Clone(baseTx.searchTrials[i].labels)
			cp.searchTrials[i].targets = maps.Clone(baseTx.searchTrials[i].targets)
			cp.searchTrials[i].driverExecuted = maps.Clone(baseTx.searchTrials[i].driverExecuted)
			cp.searchTrials[i].driverIneligible = maps.Clone(baseTx.searchTrials[i].driverIneligible)
			cp.searchTrials[i].filterVals = slices.Clone(baseTx.searchTrials[i].filterVals)
			cp.searchTrials[i].driverSteps = slices.Clone(baseTx.searchTrials[i].driverSteps)
		}
		cp.acceptedShrinks = slices.Clone(baseTx.acceptedShrinks)
		fw := *baseTx.finalWitness
		fw.actions = slices.Clone(fw.actions)
		fw.expectedOnFail = slices.Clone(fw.expectedOnFail)
		fw.forbiddenOnFail = slices.Clone(fw.forbiddenOnFail)
		fw.filterVals = slices.Clone(fw.filterVals)
		fw.driverSteps = slices.Clone(fw.driverSteps)
		cp.finalWitness = &fw
		if baseTx.replayObs != nil {
			ro := *baseTx.replayObs
			ro.filterVals = slices.Clone(ro.filterVals)
			ro.driverSteps = slices.Clone(ro.driverSteps)
			cp.replayObs = &ro
		}
		cp.fuzzRuns = slices.Clone(baseTx.fuzzRuns)
		return cp
	}

	mustRejectTx := func(name, wantSubstr string, mutate func(*metaTranscript)) {
		t.Helper()
		tx := cloneTx()
		mutate(&tx)
		failed, msg := runL2AuditCapture(func(r l2FailReporter) {
			auditMetaTranscript(r, tx)
		})
		if !failed || msg == "" {
			t.Fatalf("%s: expected MetaPropertyOracle auditor to reject mutated transcript, got passed", name)
		}
		if !strings.Contains(msg, wantSubstr) {
			t.Fatalf("%s: auditor diagnostic %q did not contain expected %q", name, msg, wantSubstr)
		}
	}

	// 1. Wrong failure category.
	mustRejectTx("wrong_failure_category", "Check failure category = Pass, want PropertyFailure", func(tx *metaTranscript) {
		tx.checkKind = spyPass
	})

	// 2. Out-of-domain shrunk and search Filter values & Cleanup leak.
	mustRejectTx("out_of_domain_shrunk_filter_odd", "out-of-domain shrunk Filter value 3", func(tx *metaTranscript) {
		tx.finalWitness.filterVals[0] = 3
	})
	mustRejectTx("out_of_domain_shrunk_filter_neg", "out-of-domain shrunk Filter value -2", func(tx *metaTranscript) {
		tx.finalWitness.filterVals[0] = -2
	})
	mustRejectTx("out_of_domain_shrunk_filter_high", "out-of-domain shrunk Filter value 12", func(tx *metaTranscript) {
		tx.finalWitness.filterVals[0] = 12
	})
	mustRejectTx("search_cleanup_leak", "Cleanup leak: ran 0 of 1 registered cleanups", func(tx *metaTranscript) {
		cp := tx.searchTrials[1]
		cp.cleanupsReg = 1
		cp.cleanupsRan = 0
		tx.searchTrials[1] = cp
	})
	mustRejectTx("search_filter_out_of_domain_neg", "out-of-domain Filter value -2", func(tx *metaTranscript) {
		cp := tx.searchTrials[1]
		cp.filterVals = []int{-2}
		tx.searchTrials[1] = cp
	})
	mustRejectTx("search_filter_out_of_domain_high", "out-of-domain Filter value 12", func(tx *metaTranscript) {
		cp := tx.searchTrials[1]
		cp.filterVals = []int{12}
		tx.searchTrials[1] = cp
	})
	mustRejectTx("search_filter_out_of_domain_odd", "out-of-domain Filter value 5", func(tx *metaTranscript) {
		cp := tx.searchTrials[1]
		cp.filterVals = []int{5}
		tx.searchTrials[1] = cp
	})
	mustRejectTx("search_driver_bounds_underflow", "Driver step count 1 violated [2, 3] bounds", func(tx *metaTranscript) {
		tx.searchTrials = append([]metaTrialObs{{
			hasDrawOrDriver: true,
			driverSteps:     [][3]int{{1, 2, 3}},
		}}, tx.searchTrials...)
		tx.stats.Checks++
	})
	mustRejectTx("search_driver_bounds_overflow", "Driver step count 4 violated [2, 3] bounds", func(tx *metaTranscript) {
		tx.searchTrials = append([]metaTrialObs{{
			hasDrawOrDriver: true,
			driverSteps:     [][3]int{{4, 2, 3}},
		}}, tx.searchTrials...)
		tx.stats.Checks++
	})

	// 3. Driver minSteps underflow and maxSteps overflow on minimized counterexample, plus missing finalWitness.
	mustRejectTx("driver_minSteps_underflow", "Driver minSteps/maxSteps violation: got 1, want [2, 3]", func(tx *metaTranscript) {
		tx.finalWitness.driverSteps[0] = [3]int{1, 2, 3}
	})
	mustRejectTx("driver_maxSteps_overflow", "Driver minSteps/maxSteps violation: got 4, want [2, 3]", func(tx *metaTranscript) {
		tx.finalWitness.driverSteps[0] = [3]int{4, 2, 3}
	})
	mustRejectTx("missing_final_witness", "PropertyFailure missing finalWitness observation", func(tx *metaTranscript) {
		tx.finalWitness = nil
	})

	// 4. Regressed discarded prefix (non-discarded witness regressing to discard-tainted witness, and taint switch).
	mustRejectTx("regressed_discarded_prefix", "regressed non-discarded witness to discard-tainted witness", func(tx *metaTranscript) {
		tx.acceptedShrinks = []metaWitnessObs{
			{discarded: false, filterVals: []int{2}, driverSteps: [][3]int{{2, 2, 3}}},
			{discarded: true, discardSite: "late_discard", filterVals: []int{2}, driverSteps: [][3]int{{2, 2, 3}}},
		}
	})
	mustRejectTx("mismatched_discard_taint", "changed discard taint from \"siteA\" to \"siteB\"", func(tx *metaTranscript) {
		tx.acceptedShrinks = []metaWitnessObs{
			{discarded: true, discardSite: "siteA", filterVals: []int{2}, driverSteps: [][3]int{{2, 2, 3}}},
			{discarded: true, discardSite: "siteB", filterVals: []int{2}, driverSteps: [][3]int{{2, 2, 3}}},
		}
	})

	// 5. Dropped OnFailure output & leaked rolled-back OnFailure output (Check, ASSAY_REPLAY, and MakeFuzz).
	mustRejectTx("dropped_onfailure_output", "dropped OnFailure diagnostic \"META_ONFAIL_b_lc\"", func(tx *metaTranscript) {
		tx.checkErr = strings.ReplaceAll(tx.checkErr, "META_ONFAIL_b_lc", "REDACTED")
	})
	mustRejectTx("leaked_rolled_back_onfailure", "leaked rolled-back OnFailure diagnostic", func(tx *metaTranscript) {
		tx.finalWitness.forbiddenOnFail = append(tx.finalWitness.forbiddenOnFail, "LEAKED_SPEC_MARKER")
		tx.checkErr += "\nLEAKED_SPEC_MARKER"
	})
	mustRejectTx("replay_dropped_onfailure_output", "ASSAY_REPLAY dropped OnFailure diagnostic", func(tx *metaTranscript) {
		tx.replayErr = strings.ReplaceAll(tx.replayErr, "META_ONFAIL_b_lc", "REDACTED")
	})
	mustRejectTx("makefuzz_outcome_mismatch", "MakeFuzz#0: spyKind=MakeFuzzFailure, want Pass", func(tx *metaTranscript) {
		cp := tx.fuzzRuns[0]
		cp.obs = metaTrialObs{}
		cp.spyKind = spyFailMakeFuzz
		tx.fuzzRuns[0] = cp
	})
	mustRejectTx("makefuzz_dropped_onfailure", "MakeFuzz#0: dropped OnFailure diagnostic", func(tx *metaTranscript) {
		tx.fuzzRuns[0] = metaFuzzObs{
			spyKind: spyFailMakeFuzz,
			spyErr:  "assay: MakeFuzz property failed without callback marker",
			obs: metaTrialObs{
				actions:        []metaActionKind{metaActError},
				expectedOnFail: []string{"MISSING_FUZZ_ONFAIL"},
			},
		}
	})
	mustRejectTx("makefuzz_leaked_onfailure", "MakeFuzz#0: leaked rolled-back OnFailure diagnostic", func(tx *metaTranscript) {
		tx.fuzzRuns[0] = metaFuzzObs{
			spyKind: spyFailMakeFuzz,
			spyErr:  "assay: MakeFuzz property failed\nFORBIDDEN_FUZZ_ONFAIL",
			obs: metaTrialObs{
				actions:         []metaActionKind{metaActError},
				forbiddenOnFail: []string{"FORBIDDEN_FUZZ_ONFAIL"},
			},
		}
	})

	// 6. Stats & leaked discarded telemetry (Checks/Discards, Labels, Targets including non-nil empty map, and DriverStats.Executed).
	mustRejectTx("stats_checks_mismatch", "Stats (Checks=", func(tx *metaTranscript) {
		tx.stats.Checks++
	})
	mustRejectTx("stats_discards_mismatch", "Stats (Checks=", func(tx *metaTranscript) {
		tx.stats.Discards++
	})
	mustRejectTx("leaked_discarded_label", "Stats.Labels =", func(tx *metaTranscript) {
		if tx.stats.Labels == nil {
			tx.stats.Labels = make(map[string]int)
		}
		tx.stats.Labels["leaked_from_discard"] = 1
	})
	mustRejectTx("leaked_discarded_target", "Stats.Targets =", func(tx *metaTranscript) {
		tx.stats.Targets = map[string]float64{"leaked_tgt": 99}
	})
	mustRejectTx("non_nil_empty_targets_when_unused", "Stats.Targets =", func(tx *metaTranscript) {
		for i := range tx.searchTrials {
			tx.searchTrials[i].targets = nil
		}
		tx.stats.Targets = map[string]float64{}
	})
	mustRejectTx("leaked_discarded_driver_telemetry", "Stats.Driver.Executed =", func(tx *metaTranscript) {
		tx.stats.Driver.Executed["MetaInit"] += 1
	})
	mustRejectTx("non_nil_empty_driver_executed_when_unused", "Stats.Driver.Executed =", func(tx *metaTranscript) {
		for i := range tx.searchTrials {
			tx.searchTrials[i].driverExecuted = nil
		}
		tx.stats.Driver.Executed = map[string]int{}
	})
	mustRejectTx("leaked_discarded_driver_ineligible", "Stats.Driver.Ineligible =", func(tx *metaTranscript) {
		tx.stats.Driver.Ineligible["MetaAdd"] += 1
	})
	mustRejectTx("non_nil_empty_driver_ineligible_when_unused", "Stats.Driver.Ineligible =", func(tx *metaTranscript) {
		for i := range tx.searchTrials {
			tx.searchTrials[i].driverIneligible = nil
		}
		tx.stats.Driver.Ineligible = map[string]int{}
	})
	mustRejectTx("leaked_discarded_driver_earlystops", "Stats.Driver.EarlyStops =", func(tx *metaTranscript) {
		tx.stats.Driver.EarlyStops += 1
	})

	// 7. Replay divergence (missing replay, category, Stats invariants, filterVals trajectory, and driverSteps trajectory).
	mustRejectTx("missing_replay_execution", "missing ASSAY_REPLAY execution for PropertyFailure", func(tx *metaTranscript) {
		tx.hasReplay = false
	})
	mustRejectTx("replay_category_divergence", "ASSAY_REPLAY divergence: kind=Pass, want PropertyFailure", func(tx *metaTranscript) {
		tx.replayKind = spyPass
	})
	mustRejectTx("replay_stats_checks_violation", "ASSAY_REPLAY Stats invariant violated", func(tx *metaTranscript) {
		tx.replayStats.Checks = 2
	})
	mustRejectTx("replay_stats_shrink_violation", "ASSAY_REPLAY Stats invariant violated", func(tx *metaTranscript) {
		tx.replayStats.ShrinkTrials = 1
	})
	mustRejectTx("replay_stats_targets_violation", "ASSAY_REPLAY Stats invariant violated", func(tx *metaTranscript) {
		tx.replayStats.Targets = map[string]float64{"t": 1}
	})
	mustRejectTx("replay_filter_trajectory_divergence", "ASSAY_REPLAY trajectory diverged from minimized counterexample", func(tx *metaTranscript) {
		tx.replayObs.filterVals[0] = 8
	})
	mustRejectTx("replay_driver_trajectory_divergence", "ASSAY_REPLAY trajectory diverged from minimized counterexample", func(tx *metaTranscript) {
		tx.replayObs.driverSteps[0] = [3]int{3, 2, 3}
	})
}

func auditDriverAttributionParity(r l2FailReporter, label, wantPrefix, wantBody string, modeOutputs map[string]string) {
	r.Helper()
	if len(modeOutputs) == 0 {
		r.Fatalf("%s: empty modeOutputs map", label)
		return
	}
	wantCombined := wantPrefix + " " + wantBody
	keys := make([]string, 0, len(modeOutputs))
	for k := range modeOutputs {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		got := modeOutputs[k]
		if !strings.Contains(got, wantCombined) {
			r.Fatalf("%s [%s]: diagnostic missing attributed %q in:\n%s", label, k, wantCombined, got)
			return
		}
	}
}

func TestHarnessDriverAttributionParityAuditorSelfCheck(t *testing.T) {
	validModes := map[string]string{
		"run":        "  failure: [step #1: Put(alpha:42)] mismatch got=0 want=42",
		"property":   "  failure: [step #1: Put(alpha:42)] mismatch got=0 want=42",
		"plan_run":   "  failure: [step #1: Put(alpha:42)] mismatch got=0 want=42",
		"step_exec":  "[step #1: Put(alpha:42)] mismatch got=0 want=42",
		"replay_act": "  failure: [step #1: Put(alpha:42)] mismatch got=0 want=42",
		"replay_st":  "[step #1: Put(alpha:42)] mismatch got=0 want=42",
	}
	if failed, msg := runL2AuditCapture(func(r l2FailReporter) {
		auditDriverAttributionParity(r, "valid-attr", "[step #1: Put(alpha:42)]", "mismatch got=0 want=42", validModes)
	}); failed {
		t.Fatalf("valid attribution baseline failed: %s", msg)
	}
	mustDetectBad := func(name string, fn func(r l2FailReporter)) {
		t.Helper()
		failed, msg := runL2AuditCapture(fn)
		if !failed || msg == "" {
			t.Fatalf("%s: expected attribution auditor to fail", name)
		}
	}
	mustDetectBad("empty_modes", func(r l2FailReporter) {
		auditDriverAttributionParity(r, "empty", "[init invariant]", "bad", nil)
	})
	mustDetectBad("wrong_index", func(r l2FailReporter) {
		m := maps.Clone(validModes)
		m["step_exec"] = "[step #0: Put(alpha:42)] mismatch got=0 want=42"
		auditDriverAttributionParity(r, "wrong-idx", "[step #1: Put(alpha:42)]", "mismatch got=0 want=42", m)
	})
	mustDetectBad("missing_prefix", func(r l2FailReporter) {
		m := maps.Clone(validModes)
		m["replay_st"] = "mismatch got=0 want=42"
		auditDriverAttributionParity(r, "no-pfx", "[step #1: Put(alpha:42)]", "mismatch got=0 want=42", m)
	})
}
