package assay

import (
	"context"
	"io"
	"math"
	"slices"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
	"github.com/greatliontech/assay/internal/shrink"
)

// TB is the narrow 15-method testing interface satisfied by [*testing.T],
// [*testing.B], [*testing.F], and *[T].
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
// search or ASSAY_REPLAY trials.
type DriverStats struct {
	// Executed counts completed operation executions by operation name across non-discarded top-level search trials and single-trial ASSAY_REPLAY.
	Executed map[string]int
	// Ineligible counts false precondition evaluations on positive-weight operations by operation name (excluding static zero-weight operations and [WithSwarm] masking).
	Ineligible map[string]int
	// EarlyStops counts sequences that stopped early after reaching minimum steps because no operation remained eligible.
	EarlyStops int
}

// Stats summarizes a completed [Check] invocation.
type Stats struct {
	// Checks is the number of non-discarded search or ASSAY_REPLAY trials executed.
	Checks int
	// Discards is the number of discarded search or ASSAY_REPLAY trials executed.
	Discards int
	// Exhausted reports whether the finite choice space was completely explored (always false during ASSAY_REPLAY).
	Exhausted bool
	// Seed is the root seed used for the run (derived deterministically by default, pinned via [WithSeed] or ASSAY_SEED, or drawn via ASSAY_SEED=random).
	Seed uint64
	// ShrinkTrials is the number of candidate trials evaluated during shrinking.
	ShrinkTrials int
	// Labels maps each [T.Classify] or [T.Event] label to its hit count across non-discarded search or ASSAY_REPLAY trials.
	Labels map[string]int
	// Targets maps each [T.Target] label to its highest non-NaN score across non-discarded search trials (nil when unused or during ASSAY_REPLAY).
	Targets map[string]float64
	// Driver holds aggregated state-machine telemetry across non-discarded search or ASSAY_REPLAY trials.
	Driver DriverStats
}

// Option configures [Check] or [AssertShrinks]. Option is a sealed interface.
type Option interface {
	applyRunOption(*runConfig)
}

// DriverOption configures [NewDriver]. DriverOption is a sealed interface.
type DriverOption interface {
	applyDriverOption(*driverConfig)
}

// SwarmOption is the compile-time sealed option interface returned by
// [WithSwarm], accepted by [Check], [AssertShrinks], and [NewDriver].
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

// WithChecks sets the target number of non-discarded passing trials in default
// search mode (default 100). Panics if n <= 0.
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
// (default 2000, where 0 disables shrinking). Panics if n < 0.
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
// environment overrides cannot weaken below m, raising unset default checks to
// max(100, m). Repeated calls take max. Panics if m <= 0.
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

// WithMaxChecks enforces a maximum configured checks ceiling, clamping
// ASSAY_CHECKS down to n, clamping unset default checks down to min(default, n),
// and failing the run if explicit [WithChecks], [WithMinChecks], or
// [MustExhaust] exceeds n. Repeated calls take min. Panics if n <= 0.
func WithMaxChecks(n int) Option {
	if n <= 0 {
		panic("assay: WithMaxChecks requires n > 0")
	}
	return funcRunOption(func(cfg *runConfig) {
		if !cfg.hasMaxChecks || n < cfg.maxChecks {
			cfg.maxChecks = n
			cfg.hasMaxChecks = true
		}
	})
}

// MustExhaust requires [Check] to exhaust the entire finite choice space within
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

// WithSwarm enables per-trial generation-time subset masking in default search
// mode across multi-element [Sample], multi-arm [OneOf] and [Weighted], and
// [Driver] instances (or per-driver when passed to [NewDriver]). Under
// WithSwarm, each unpinned multi-draw choice layer ([OneOf], [Weighted],
// [Sample]) omits each arm on roughly half of trials, so required labels gated
// behind Swarm-masked choices should either size [WithChecks] or
// [WithMinChecks] accordingly or pin the specific obligation arm via
// [Weighted] and [WeightedAlt.Pinned].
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

// WithEagerOutput directs per-trial eager headers and [T.FlushRepro] output to
// w (defaulting to [os.Stderr]) without implicitly enabling per-trial headers.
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
// variables (defaulting to [os.LookupEnv]). Passing nil evaluates an empty
// environment.
func WithEnv(lookup func(string) (string, bool)) Option {
	return funcRunOption(func(cfg *runConfig) {
		cfg.envLookup = lookup
		cfg.hasEnvLookup = true
	})
}

// RequireReached registers declarative coverage gates requiring every label in
// labels to be hit on at least one non-discarded trial. Under [WithSwarm],
// each unpinned multi-draw choice layer ([OneOf], [Weighted], [Sample]) omits
// each arm on roughly half of trials, so required labels gated behind
// Swarm-masked choices should either size [WithChecks] or [WithMinChecks]
// accordingly or pin the specific obligation arm via [Weighted] and
// [WeightedAlt.Pinned]. The labels slice is cloned at construction, and
// repeated labels are deduplicated in first-seen order. Panics if
// len(labels) == 0 or any label == "".
func RequireReached(labels ...string) Option {
	if len(labels) == 0 {
		panic("assay: RequireReached requires at least one label")
	}
	for _, label := range labels {
		if label == "" {
			panic("assay: RequireReached requires non-empty label")
		}
	}
	cloned := slices.Clone(labels)
	return funcRunOption(func(cfg *runConfig) {
		for _, label := range cloned {
			cfg.gates = append(cfg.gates, coverageGate{label: label, reachedOnly: true})
		}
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

// Custom constructs a generator from fn without recording an extra top-level
// [Gen.Draw] frame. Panics if fn == nil.
func Custom[V any](fn func(*T) V) *Gen[V] {
	if fn == nil {
		panic("assay: Custom requires non-nil callback")
	}
	return newGen(fn)
}

// Draw generates a value from g inside t under label. Top-level Draw calls
// (outside nested Draw calls or [InputOp] input generation) are formatted on
// the final minimized counterexample. Fails immediately as a non-shrinkable
// contract error if called inside [T.WithoutDraws] or a [Driver] executor or
// invariant callback. Panics if g is nil or uninitialized, t is nil or
// inactive, or label is not valid UTF-8.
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
		t.failContract("Draw is forbidden inside Driver executor or invariant callback or WithoutDraws")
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
			value: FormatValue(v),
		})
	}
	return v
}

// Filter returns a new generator yielding values from g satisfying pred under
// mode-sound local retry and exhaustion rules. Panics if g is nil or
// uninitialized or pred == nil.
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
	minSteps          int
	maxSteps          int
	lenDist           choicetree.LenDist
	swarm             bool
	requireOpsReached bool
}
