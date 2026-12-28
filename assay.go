// Package assay provides standard-library-only property-based testing, finite
// domain exhaustion, deterministic fixpoint counterexample shrinking, targeted
// simulated annealing, native fuzzing integration, and typed model-based
// state-machine verification for Go.
//
// All generation, exhaustion, targeted search, shrinking, and strict replay
// operate over one typed Choice-Sequence and Span-Tree intermediate
// representation backed by a path-compressed Patricia ChoiceTree. Every
// production package in the module maintains zero init() functions, zero
// non-blank package-level variable declarations, zero wall-clock or ambient
// filesystem reads, and safe execution inside testing/synctest bubbles.
package assay

import (
	"context"
	"fmt"
	"io"
	"math"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
	"github.com/greatliontech/assay/internal/shrink"
)

// TB is the narrow 15-method testing interface natively satisfied by
// *testing.T, *testing.B, *testing.F, and *assay.T.
type TB interface {
	Helper()
	Name() string
	Context() context.Context
	TempDir() string
	Cleanup(func())
	Output() io.Writer
	Log(args ...any)
	Logf(format string, args ...any)
	Error(args ...any)
	Errorf(format string, args ...any)
	Fatal(args ...any)
	Fatalf(format string, args ...any)
	Fail()
	FailNow()
	Failed() bool
}

// DriverStats reports aggregated state-machine telemetry across non-discarded
// search trials or single-trial ASSAY_REPLAY.
type DriverStats struct {
	Executed   map[string]int
	Ineligible map[string]int
	EarlyStops int
}

// Stats summarizes a completed Check invocation.
type Stats struct {
	Checks       int
	Discards     int
	Exhausted    bool
	Seed         uint64
	ShrinkTrials int
	Labels       map[string]int
	Targets      map[string]float64
	Driver       DriverStats
}

// Option configures Check or AssertShrinks. Option is a sealed interface.
type Option interface {
	applyRunOption(*runConfig)
}

// DriverOption configures NewDriver. DriverOption is a sealed interface.
type DriverOption interface {
	applyDriverOption(*driverConfig)
}

// SwarmOption is the compile-time sealed option interface returned by
// WithSwarm(), accepted by Check, AssertShrinks, and NewDriver.
type SwarmOption interface {
	Option
	DriverOption
	sealSwarmOption()
}

type funcRunOption func(*runConfig)

func (f funcRunOption) applyRunOption(cfg *runConfig) { f(cfg) }

type swarmOpt struct{}

func (swarmOpt) applyRunOption(cfg *runConfig)       { cfg.swarm = true }
func (swarmOpt) applyDriverOption(cfg *driverConfig) { cfg.swarm = true }
func (swarmOpt) sealSwarmOption()                    {}

var _ SwarmOption = swarmOpt{}

// WithChecks sets the target number of non-discarded passing trials in AUTO
// mode (default 100). Panics if n <= 0.
func WithChecks(n int) Option {
	if n <= 0 {
		panic("assay: WithChecks requires n > 0")
	}
	return funcRunOption(func(cfg *runConfig) {
		cfg.checks = n
		cfg.hasChecks = true
	})
}

// WithSeed pins the deterministic execution seed, overriding ASSAY_SEED.
func WithSeed(seed uint64) Option {
	return funcRunOption(func(cfg *runConfig) {
		cfg.seed = seed
		cfg.hasSeed = true
	})
}

// WithShrinkTrials sets the deterministic shrink candidate trial budget
// (default 2000; 0 disables shrinking). Panics if n < 0.
func WithShrinkTrials(n int) Option {
	if n < 0 {
		panic("assay: WithShrinkTrials requires n >= 0")
	}
	return funcRunOption(func(cfg *runConfig) {
		cfg.shrinkTrials = n
		cfg.hasShrinkTrials = true
	})
}

// WithMinChecks enforces a minimum configured checks floor that operator
// environment overrides cannot weaken below m. Repeated calls take max.
// Panics if m <= 0.
func WithMinChecks(m int) Option {
	if m <= 0 {
		panic("assay: WithMinChecks requires m > 0")
	}
	return funcRunOption(func(cfg *runConfig) {
		if !cfg.hasMinChecks || m > cfg.minChecks {
			cfg.minChecks = m
			cfg.hasMinChecks = true
		}
	})
}

// MustExhaust requires Check to exhaust the entire finite choice space within
// at most maxCases total executed trials (Checks + Discards). Panics if
// maxCases <= 0.
func MustExhaust(maxCases int) Option {
	if maxCases <= 0 {
		panic("assay: MustExhaust requires maxCases > 0")
	}
	return funcRunOption(func(cfg *runConfig) {
		cfg.mustExhaust = true
		cfg.maxCases = maxCases
	})
}

// WithSwarm enables per-trial generation-time Swarm subset masking in AUTO
// mode across multi-element Sample, multi-arm OneOf/Weighted, and Driver
// instances (or per-driver when passed to NewDriver).
func WithSwarm() SwarmOption {
	return swarmOpt{}
}

// WithEagerRepro emits a deterministic per-trial seed header to the eager
// output sink before each top-level trial begins.
func WithEagerRepro() Option {
	return funcRunOption(func(cfg *runConfig) {
		cfg.eagerRepro = true
	})
}

// WithEagerOutput directs per-trial eager headers and FlushRepro output to w
// (defaulting to os.Stderr) without implicitly enabling per-trial headers.
// Panics if w == nil.
func WithEagerOutput(w io.Writer) Option {
	if w == nil {
		panic("assay: WithEagerOutput requires non-nil io.Writer")
	}
	return funcRunOption(func(cfg *runConfig) {
		cfg.eagerOut = w
	})
}

// WithEnv supplies the environment lookup function used to read ASSAY_*
// variables (defaulting to os.LookupEnv). Passing nil evaluates an empty
// environment.
func WithEnv(lookup func(string) (string, bool)) Option {
	return funcRunOption(func(cfg *runConfig) {
		cfg.envLookup = lookup
		cfg.hasEnvLookup = true
	})
}

// RequireReached registers a declarative coverage gate requiring label to be
// hit on at least one non-discarded trial. Panics if label == "".
func RequireReached(label string) Option {
	if label == "" {
		panic("assay: RequireReached requires non-empty label")
	}
	return funcRunOption(func(cfg *runConfig) {
		cfg.gates = append(cfg.gates, coverageGate{label: label, reachedOnly: true})
	})
}

// RequireCoverage registers a declarative coverage gate requiring label to be
// hit on at least pct percent of non-discarded trials (0 < pct <= 100).
// Panics if label == "", pct is NaN, or pct <= 0 || pct > 100.
func RequireCoverage(label string, pct float64) Option {
	if label == "" {
		panic("assay: RequireCoverage requires non-empty label")
	}
	if math.IsNaN(pct) || pct <= 0 || pct > 100 {
		panic("assay: RequireCoverage requires 0 < pct <= 100")
	}
	return funcRunOption(func(cfg *runConfig) {
		cfg.gates = append(cfg.gates, coverageGate{label: label, pct: pct})
	})
}

// Gen is an immutable, explicitly bounded, concurrency-safe value generator.
type Gen[V any] struct {
	draw func(*T) V
}

func newGen[V any](draw func(*T) V) *Gen[V] {
	return &Gen[V]{
		draw: draw,
	}
}

func (g *Gen[V]) valid() bool {
	return g != nil && g.draw != nil
}

// Custom constructs a generator from fn without emitting an extra SpanDraw
// beyond any enclosing Draw or combinator span. Panics if fn == nil.
func Custom[V any](fn func(*T) V) *Gen[V] {
	if fn == nil {
		panic("assay: Custom requires non-nil callback")
	}
	return newGen(fn)
}

// Draw evaluates g inside t within a SpanDraw scope. Depth-0 SpanDraw scopes
// are formatted on the final minimized counterexample. Panics if g == nil,
// t == nil, or label is not valid UTF-8.
func (g *Gen[V]) Draw(t *T, label string) V {
	if !g.valid() {
		panic("assay: Draw called on nil or uninitialized *Gen")
	}
	if t == nil {
		panic("assay: Draw called with nil *T")
	}
	if !utf8.ValidString(label) {
		panic("assay: Draw label must be valid UTF-8")
	}
	t.requireActive("Draw")
	if !t.checkDrawAllowed() {
		if t.standalone {
			t.outerTB.Helper()
		}
		t.failContract("Draw is forbidden inside Driver executor or invariant callback")
		var zero V
		return zero
	}
	t.noteDrawCall()

	depth := t.drawDepth
	t.drawDepth = depth + 1
	defer func() { t.drawDepth = depth }()
	t.pushSpan(ir.SpanDraw, label, shrink.EventMeta{})
	v := g.draw(t)
	t.popSpan()

	if depth == 0 && t.captureDraws {
		t.capturedDraws = append(t.capturedDraws, capturedDraw{
			label: label,
			value: fmt.Sprintf("%#v", v),
		})
	}
	return v
}

// Filter returns a new generator yielding values from g satisfying pred under
// mode-sound local retry and exhaustion rules. Panics if g == nil or pred == nil.
func (g *Gen[V]) Filter(pred func(V) bool) *Gen[V] {
	if !g.valid() {
		panic("assay: Filter called on nil or uninitialized *Gen")
	}
	if pred == nil {
		panic("assay: Filter requires non-nil predicate")
	}
	origin := captureDiscardOrigin("filter")
	return newGen(func(t *T) V {
		var out V
		t.filterRetry(origin, func() bool {
			cand := g.draw(t)
			if pred(cand) {
				out = cand
				return true
			}
			return false
		})
		return out
	})
}

type driverConfig struct {
	minSteps int
	maxSteps int
	lenDist  choicetree.LenDist
	swarm    bool
}
