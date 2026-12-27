package assay

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
)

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
	var pcs [8]uintptr
	n := runtime.Callers(2, pcs[:])
	if n == 0 {
		return
	}
	frames := runtime.CallersFrames(pcs[:n])
	fr, _ := frames.Next()
	if fr.Function == "" {
		return
	}
	s.mu.Lock()
	if s.helperFuncs == nil {
		s.helperFuncs = make(map[string]struct{}, 8)
	}
	s.helperFuncs[fr.Function] = struct{}{}
	s.mu.Unlock()
}

// resolveOuterCallerLocked reproduces testing.TB's Helper()-skipping frame
// walk (caller must hold s.mu).
func (s *spyTB) resolveOuterCallerLocked() (site string, inAssayProd bool) {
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

func (s *spyTB) requireCallerSitesExternal(t *testing.T) {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	for i, ev := range s.events {
		if ev.inAssayProd {
			t.Fatalf("spyTB %q event #%d (%s %q) leaked internal assay caller frame %s (missing outerTB.Helper())",
				s.name, i, ev.kind, ev.msg, ev.site)
		}
	}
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
	case strings.HasPrefix(msg, "assay: coverage gate failed:"):
		return spyFailCoverageGate
	case strings.HasPrefix(msg, "assay: contract error:"),
		strings.Contains(msg, "reached trial limit") && strings.HasPrefix(msg, "assay: MustExhaust("):
		return spyFailContract
	case strings.HasPrefix(msg, "assay: invalid ASSAY_"),
		strings.HasPrefix(msg, "assay: MustExhaust cannot be combined"),
		strings.HasPrefix(msg, "assay: MustExhaust(") && strings.Contains(msg, "WithMinChecks("),
		strings.HasPrefix(msg, "assay: configured checks ("):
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

func (s *spyTB) requirePass(t *testing.T) {
	t.Helper()
	s.requireCallerSitesExternal(t)
	if s.Failed() {
		t.Fatalf("spyTB %q unexpectedly failed (%s):\n%s", s.name, s.failureKind(), s.joinedErrors())
	}
}

func (s *spyTB) requireFail(t *testing.T, want spyFailKind, wantSubstrings ...string) string {
	t.Helper()
	s.requireCallerSitesExternal(t)
	s.mu.Lock()
	failed := s.failed
	errCount := len(s.errors)
	joined := strings.Join(s.errors, "\n")
	s.mu.Unlock()

	if !failed {
		t.Fatalf("spyTB %q unexpectedly passed; expected %s", s.name, want)
	}
	got := s.failureKind()
	if got != want {
		t.Fatalf("spyTB %q failed with kind %s, want %s:\n%s", s.name, got, want, joined)
	}
	if want != spyFailOther && errCount != 1 {
		t.Fatalf("spyTB %q recorded %d outer errors, want exactly 1:\n%s", s.name, errCount, joined)
	}
	for _, sub := range wantSubstrings {
		if !strings.Contains(joined, sub) {
			t.Fatalf("spyTB %q (%s) missing expected substring %q:\n%s", s.name, got, sub, joined)
		}
	}
	return joined
}

func mapEnv(kv map[string]string) Option {
	return WithEnv(func(k string) (string, bool) {
		v, ok := kv[k]
		return v, ok
	})
}

func assertPanics(t *testing.T, name string, fn func(), wantSubstrings ...string) {
	t.Helper()
	panicked, pVal, _ := runStepCatchingPanic(fn)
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

func testUniformIntGen(minV, maxV int64) *Gen[int64] {
	return Range(minV, maxV, Uniform())
}

func testUintGen(minV, maxV uint64) *Gen[uint64] {
	return Range(minV, maxV)
}

func testUniformUintGen(minV, maxV uint64) *Gen[uint64] {
	return Range(minV, maxV, Uniform())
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

func testSampleIdxGen(n int) *Gen[uint64] {
	vals := make([]uint64, n)
	for i := range vals {
		vals[i] = uint64(i)
	}
	return Sample(vals...)
}

func testBranchGen[V any](weights []uint32, arms []*Gen[V]) *Gen[V] {
	alts := make([]WeightedAlt[V], len(arms))
	for i, g := range arms {
		alts[i] = Alt(weights[i], g)
	}
	return Weighted(alts...)
}

func testSliceIntGen(minL, maxL int, elem *Gen[int64]) *Gen[[]int64] {
	return Slice(elem, minL, maxL)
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
	return ir.EqualEvents([]ir.Event{a}, []ir.Event{b})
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
		stAuto := Check(spyAuto, func(at *T) {
			v := spec.gen.Draw(at, "g")
			if !spec.inDomain(v) {
				at.Fatalf("AUTO drew out-of-domain value: %#v", v)
			}
			evs := at.tape.Events
			if len(at.spanKindStack) != 0 {
				at.Fatalf("Draw left %d unclosed spans on spanKindStack: %+v", len(at.spanKindStack), at.spanKindStack)
			}
			if _, bal := ir.BuildSpanTree(evs); !bal {
				at.Fatalf("unbalanced tape events: %+v", evs)
			}
			if len(evs) < 2 || !sameEvent(evs[0], ir.PushSpanEvent(ir.SpanDraw, "g")) || !sameEvent(evs[len(evs)-1], ir.PopSpanEvent()) {
				at.Fatalf("Draw did not wrap outer SpanDraw(\"g\"): %+v", evs)
			}
			for _, ev := range evs[1 : len(evs)-1] {
				if ev.Kind == ir.EvPushSpan && (ev.SpanKind == ir.SpanCollection || ev.SpanKind == ir.SpanElement || ev.SpanKind == ir.SpanSubslice) && ev.Tag != "" {
					at.Fatalf("structural span %v carried unexpected non-empty tag %q", ev.SpanKind, ev.Tag)
				}
			}
			if spec.isSingleton && len(evs) != 2 {
				at.Fatalf("singleton generator emitted %d events (want exact 2 outer SpanDraw events): %+v", len(evs), evs)
			}
			if spec.forbidInnerDraw && countSpanKind(evs, ir.SpanDraw) != 1 {
				at.Fatalf("built-in combinator emitted nested SpanDraw (%d total): %+v", countSpanKind(evs, ir.SpanDraw), evs)
			}
			if spec.checkTape != nil {
				spec.checkTape(t, evs, v)
			}
			if spec.mutateDrawn != nil {
				spec.mutateDrawn(v)
			}
		}, WithChecks(autoChecks), WithSeed(2026), WithSwarm(), WithEnv(nil))
		spyAuto.requirePass(t)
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
		var hasRecVal bool
		var recVal V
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
				} else if at.mode == modeStrictReplay && !at.strict.allowContinuation && !sameDrawnValue(v, recVal) {
					at.Fatalf("complete ASSAY_REPLAY value drifted: got %#v, want %#v", v, recVal)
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
