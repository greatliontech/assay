// Package state spikes the complete Go 1.25 public API surface of assay/state
// (4 symmetric type-inferred Op constructors, non-generic Driver Options,
// immutable WithInvariant[M, S, Snap], distinct Call vs Step, 4 execution modes).
package state

import (
	"fmt"
	"slices"

	"github.com/greatliontech/assay/spikes/api/assay"
)

// Operation is the sealed interface implemented by *UnitOp[M, S] and *InputOp[M, S, In].
type Operation[M, S any] interface {
	sealOp(M, S)
	opName() string
}

// Call is an unevaluated typed operation call for drv.Replay.
// It deliberately exposes NO .Exec method so unevaluated calls cannot bypass drv.Replay.
type Call[M, S any] struct {
	name   string
	str    string
	apply  func(assay.TB, *M, S)
}

func (c Call[M, S]) Name() string   { return c.name }
func (c Call[M, S]) String() string { return c.str }

// Step is a bound, pre-evaluated workload step returned by plan.Steps().
type Step[M, S any] struct {
	name string
	str  string
	exec func(assay.TB, S)
}

func (s Step[M, S]) Name() string             { return s.name }
func (s Step[M, S]) String() string           { return s.str }
func (s Step[M, S]) Exec(t assay.TB, sut S)   { s.exec(t, sut) }

// UnitOp represents an input-free op (from Op or OpOut).
type UnitOp[M, S any] struct {
	name   string
	weight uint32
	pre    func(*M) bool
	apply  func(assay.TB, *M, S)
}

func (*UnitOp[M, S]) sealOp(M, S)    {}
func (o *UnitOp[M, S]) opName() string { return o.name }

func (o *UnitOp[M, S]) Weight(w uint32) *UnitOp[M, S] {
	cp := *o
	cp.weight = w
	return &cp
}

func (o *UnitOp[M, S]) Pre(fn func(*M) bool) *UnitOp[M, S] {
	cp := *o
	cp.pre = fn
	return &cp
}

func (o *UnitOp[M, S]) Call() Call[M, S] {
	return Call[M, S]{name: o.name, str: o.name + "()", apply: o.apply}
}

// InputOp represents an input-taking op (from OpIn or OpInOut).
type InputOp[M, S, In any] struct {
	name   string
	weight uint32
	pre    func(*M) bool
	format func(In) string
	genFn  func(*M) *assay.Gen[In]
	apply  func(assay.TB, *M, S, In)
}

func (*InputOp[M, S, In]) sealOp(M, S)    {}
func (o *InputOp[M, S, In]) opName() string { return o.name }

func (o *InputOp[M, S, In]) Weight(w uint32) *InputOp[M, S, In] {
	cp := *o
	cp.weight = w
	return &cp
}

func (o *InputOp[M, S, In]) Pre(fn func(*M) bool) *InputOp[M, S, In] {
	cp := *o
	cp.pre = fn
	return &cp
}

func (o *InputOp[M, S, In]) Format(fn func(In) string) *InputOp[M, S, In] {
	cp := *o
	cp.format = fn
	return &cp
}

func (o *InputOp[M, S, In]) Call(in In) Call[M, S] {
	s := fmt.Sprintf("%s(%v)", o.name, in)
	if o.format != nil {
		s = o.name + "(" + o.format(in) + ")"
	}
	return Call[M, S]{
		name: o.name,
		str:  s,
		apply: func(tb assay.TB, m *M, sut S) {
			o.apply(tb, m, sut, in)
		},
	}
}

// --- 4 Symmetric, Fully Type-Inferred Op Constructors ---

func Op[M, S any](name string, modelFn func(*M), execFn func(*assay.T, S)) *UnitOp[M, S] {
	return &UnitOp[M, S]{
		name:   name,
		weight: 1,
		apply: func(tb assay.TB, m *M, s S) {
			modelFn(m)
			_ = execFn
			_ = tb
		},
	}
}

func OpIn[M, S, In any](name string, genFn func(*M) *assay.Gen[In], modelFn func(*M, In), execFn func(*assay.T, S, In)) *InputOp[M, S, In] {
	return &InputOp[M, S, In]{
		name:   name,
		weight: 1,
		genFn:  genFn,
		apply: func(tb assay.TB, m *M, s S, in In) {
			modelFn(m, in)
			_ = execFn
			_ = tb
		},
	}
}

func OpOut[M, S, Out any](name string, modelFn func(*M) Out, execFn func(*assay.T, S, Out)) *UnitOp[M, S] {
	return &UnitOp[M, S]{
		name:   name,
		weight: 1,
		apply: func(tb assay.TB, m *M, s S) {
			out := modelFn(m)
			_ = execFn
			_ = out
			_ = tb
		},
	}
}

func OpInOut[M, S, In, Out any](name string, genFn func(*M) *assay.Gen[In], modelFn func(*M, In) Out, execFn func(*assay.T, S, In, Out)) *InputOp[M, S, In] {
	return &InputOp[M, S, In]{
		name:   name,
		weight: 1,
		genFn:  genFn,
		apply: func(tb assay.TB, m *M, s S, in In) {
			out := modelFn(m, in)
			_ = execFn
			_ = out
			_ = tb
		},
	}
}

// --- Driver, Non-Generic Options, & Immutable WithInvariant ---

type Option interface {
	applyDriver(*driverConfig)
}

type driverConfig struct {
	minSteps int
	maxSteps int
	swarm    bool
}

type driverOptFunc func(*driverConfig)

func (f driverOptFunc) applyDriver(c *driverConfig) { f(c) }

func Steps(minSteps, maxSteps int) Option {
	return driverOptFunc(func(c *driverConfig) {
		c.minSteps = minSteps
		c.maxSteps = maxSteps
	})
}

func Swarm() Option {
	return driverOptFunc(func(c *driverConfig) {
		c.swarm = true
	})
}

type invariantCheck[M, S any] func(assay.TB, *M, S)

type Driver[M, S any] struct {
	ops        []Operation[M, S]
	cfg        driverConfig
	invariants []invariantCheck[M, S]
}

func New[M, S any](ops []Operation[M, S], opts ...Option) *Driver[M, S] {
	cfg := driverConfig{minSteps: 1, maxSteps: 30}
	for _, opt := range opts {
		opt.applyDriver(&cfg)
	}
	return &Driver[M, S]{ops: slices.Clone(ops), cfg: cfg}
}

// WithInvariant composes a post-step invariant immutably with full Go type inference.
func WithInvariant[M, S, Snap any](drv *Driver[M, S], snapFn func(*M) Snap, checkFn func(*assay.T, S, Snap)) *Driver[M, S] {
	cp := *drv
	cp.invariants = append(slices.Clone(drv.invariants), func(tb assay.TB, m *M, s S) {
		snap := snapFn(m)
		_ = checkFn
		_ = snap
		_ = tb
	})
	return &cp
}

func (d *Driver[M, S]) Run(_ *assay.T, _ *M, _ S) {}

func (d *Driver[M, S]) Property(newModel func() M, newSUT func(*assay.T) S) func(*assay.T) {
	return func(t *assay.T) {
		m := newModel()
		s := newSUT(t)
		d.Run(t, &m, s)
	}
}

type Plan[M, S any] struct {
	steps []Step[M, S]
}

func (p Plan[M, S]) CheckInit(_ assay.TB, _ S) {}
func (p Plan[M, S]) Steps() []Step[M, S]       { return slices.Clone(p.steps) }
func (p Plan[M, S]) Run(t assay.TB, s S) {
	p.CheckInit(t, s)
	for _, st := range p.steps {
		st.Exec(t, s)
	}
}
func (p Plan[M, S]) Format() string { return "" }

func (d *Driver[M, S]) GenPlan(_ func() M) *assay.Gen[Plan[M, S]] {
	return assay.Custom(func(*assay.T) Plan[M, S] { return Plan[M, S]{} })
}

func (d *Driver[M, S]) Replay(t assay.TB, m *M, s S, calls ...Call[M, S]) {
	for _, inv := range d.invariants {
		inv(t, m, s)
	}
	for _, c := range calls {
		c.apply(t, m, s)
		for _, inv := range d.invariants {
			inv(t, m, s)
		}
	}
}

type Stats struct {
	Executed   map[string]int
	Ineligible map[string]int
	EarlyStops int
}

func StatsOf(_ assay.Stats) Stats {
	return Stats{}
}
