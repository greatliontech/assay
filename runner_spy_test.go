package assay

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
	"github.com/greatliontech/assay/internal/shrink"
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
	return Custom(func(t *T) bool {
		return t.chooseBool(p)
	})
}

func testIntGen(minV, maxV, target int64) *Gen[int64] {
	return Custom(func(t *T) int64 {
		return t.chooseInt(minV, maxV, target, choicetree.DistBiased)
	})
}

func testUniformIntGen(minV, maxV int64) *Gen[int64] {
	tgt := minV
	if minV <= 0 && maxV >= 0 {
		tgt = 0
	}
	return Custom(func(t *T) int64 {
		return t.chooseInt(minV, maxV, tgt, choicetree.DistUniform)
	})
}

func testUintGen(minV, maxV uint64) *Gen[uint64] {
	return Custom(func(t *T) uint64 {
		return t.chooseUint(minV, maxV, minV, choicetree.DistBiased)
	})
}

func testUniformUintGen(minV, maxV uint64) *Gen[uint64] {
	return Custom(func(t *T) uint64 {
		return t.chooseUint(minV, maxV, minV, choicetree.DistUniform)
	})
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
	weights := make([]uint32, n)
	for i := range weights {
		weights[i] = 1
	}
	inst := new(byte)
	return Custom(func(t *T) uint64 {
		return t.chooseChoice(weights, inst, false)
	})
}

func testBranchGen[V any](weights []uint32, arms []*Gen[V]) *Gen[V] {
	inst := new(byte)
	return Custom(func(t *T) V {
		idx := t.chooseChoice(weights, inst, true)
		t.pushSpan(ir.SpanBranch, itoaArm(idx), shrink.EventMeta{})
		v := arms[idx].draw(t)
		t.popSpan()
		return v
	})
}

func testSliceIntGen(minL, maxL int, elem *Gen[int64]) *Gen[[]int64] {
	return Custom(func(t *T) []int64 {
		if maxL == 0 {
			return []int64{}
		}
		t.pushSpan(ir.SpanCollection, "", shrink.EventMeta{})
		n := t.chooseLen(minL, maxL, choicetree.LenSmall)
		out := make([]int64, n)
		for i := range n {
			t.pushSpan(ir.SpanElement, "", shrink.EventMeta{})
			out[i] = elem.draw(t)
			t.popSpan()
		}
		t.popSpan()
		return out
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
