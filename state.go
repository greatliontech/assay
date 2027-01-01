package assay

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
	"github.com/greatliontech/assay/internal/shrink"
)

// Operation is a typed, model-isolated state-machine operation accepted by
// NewDriver. Operation is a sealed interface implemented by *UnitOp[M, S] and
// *InputOp[M, S, In].
type Operation[M, S any] interface {
	isNilOp() bool
	opID() *byte
	opName() string
	opWeight() uint32
	opPre() func(*M) bool
	drawOpStep(t *T, m *M) drawnStep[M, S]
}

type capturedReplayStep struct {
	callGoStr      string
	stepAttrStr    string
	customComment  string
	customPanicked bool
	customPanicVal any
}

type drawnStep[M, S any] interface {
	stepAttrFormatter
	snapshotPlanStrings() (str, goStr string)
	snapshotReplayStep() capturedReplayStep
	bindModel(m *M) boundStep[S]
}

type boundStep[S any] interface {
	stepName() string
	execStep(t *T, s S)
}

type unitBoundStep[M, S any] struct {
	op   *UnitOp[M, S]
	exec func(*T, S)
}

func (u unitBoundStep[M, S]) stepName() string { return u.op.name }
func (u unitBoundStep[M, S]) execStep(t *T, s S) {
	if t.standalone {
		t.outerTB.Helper()
	}
	u.exec(t, s)
}

type drawnInputStep[M, S, In any] struct {
	op *InputOp[M, S, In]
	in In
}

func (d drawnInputStep[M, S, In]) formatStepAttr() string {
	return d.op.safeFormatStepStr(d.in)
}

func (d drawnInputStep[M, S, In]) snapshotPlanStrings() (str, goStr string) {
	if d.op.format != nil {
		s := d.op.name + "(" + d.op.format(d.in) + ")"
		return s, s
	}
	return d.op.formatStepStr(d.in), d.op.name + "(" + FormatValue(d.in) + ")"
}

func (d drawnInputStep[M, S, In]) snapshotReplayStep() capturedReplayStep {
	callGo := d.op.formatCallGoStr(d.in)
	if d.op.format == nil {
		return capturedReplayStep{
			callGoStr:   callGo,
			stepAttrStr: d.op.formatStepStr(d.in),
		}
	}
	customStr, panicked, pVal := safeCallCustomFormat(d.op.format, d.in)
	if panicked {
		return capturedReplayStep{
			callGoStr:      callGo,
			stepAttrStr:    d.op.name + "(" + FormatValue(d.in) + ")",
			customPanicked: true,
			customPanicVal: pVal,
		}
	}
	return capturedReplayStep{
		callGoStr:     callGo,
		stepAttrStr:   d.op.name + "(" + customStr + ")",
		customComment: sanitizeReplayComment(customStr),
	}
}

func (d drawnInputStep[M, S, In]) bindModel(m *M) boundStep[S] {
	return inputBoundStep[M, S]{
		name: d.op.name,
		exec: d.op.evalModel(m, d.in),
	}
}

type inputBoundStep[M, S any] struct {
	name string
	exec func(*T, S)
}

func (b inputBoundStep[M, S]) stepName() string { return b.name }

func (b inputBoundStep[M, S]) execStep(t *T, s S) {
	if t.standalone {
		t.outerTB.Helper()
	}
	b.exec(t, s)
}

func safeCallCustomFormat[In any](fn func(In) string, in In) (out string, panicked bool, panicVal any) {
	normal := false
	defer func() {
		if !normal {
			panicked = true
			panicVal = recover()
		}
	}()
	out = fn(in)
	normal = true
	return out, false, nil
}

func sanitizeReplayComment(s string) string {
	if !strings.ContainsAny(s, "\r\n") {
		return s
	}
	s = strings.ReplaceAll(s, "\r\n", `\n`)
	s = strings.ReplaceAll(s, "\r", `\n`)
	return strings.ReplaceAll(s, "\n", `\n`)
}

type callBinding[M, S any] interface {
	stepAttrFormatter
	formatCall(goSyntax bool) string
	applyCall(m *M) func(*T, S)
}

type inputCallBinding[M, S, In any] struct {
	op *InputOp[M, S, In]
	in In
}

func (b inputCallBinding[M, S, In]) formatStepAttr() string {
	return b.op.safeFormatStepStr(b.in)
}

func (b inputCallBinding[M, S, In]) formatCall(goSyntax bool) string {
	if goSyntax {
		return b.op.formatCallGoStr(b.in)
	}
	return b.op.formatStepStr(b.in)
}

func (b inputCallBinding[M, S, In]) applyCall(m *M) func(*T, S) {
	return b.op.evalModel(m, b.in)
}

// Call is an unevaluated state-machine operation invocation passed to
// Driver.Replay. Call intentionally omits any .Exec method so replayed steps
// always validate against a Driver's registered operation identity,
// preconditions, model transitions, and invariants.
type Call[M, S any] struct {
	opID *byte
	name string
	bind callBinding[M, S]
}

// Name returns the operation name of c, or "" for a zero-value Call.
func (c Call[M, S]) Name() string {
	return c.name
}

// String formats c in human-readable operation call notation.
func (c Call[M, S]) String() string {
	if c.bind == nil {
		return "Call{}"
	}
	return c.bind.formatCall(false)
}

// GoString formats c in compilable Go .Call(...) notation independent of
// [InputOp.Format].
func (c Call[M, S]) GoString() string {
	if c.bind == nil {
		return "assay.Call{}"
	}
	return c.bind.formatCall(true)
}

// Step is a pre-evaluated state-machine step inside a Plan with pre-computed
// model expectations and post-step invariant snapshots.
type Step[M, S any] struct {
	index      int
	str        string
	goStr      string
	bound      boundStep[S]
	postChecks []func(*T, S)
}

// Name returns the operation name of s, or "" for a zero-value Step.
func (s Step[M, S]) Name() string {
	if s.bound == nil {
		return ""
	}
	return s.bound.stepName()
}

// String formats s in human-readable step notation without exposing closures
// or snapshots.
func (s Step[M, S]) String() string {
	if s.bound == nil {
		return "Step{}"
	}
	return s.str
}

// GoString formats s for %#v rendering without exposing closures or snapshots.
func (s Step[M, S]) GoString() string {
	if s.bound == nil {
		return "assay.Step{}"
	}
	return s.goStr
}

func nonAssayCallerHelper(tb TB) tbHelper {
	if tb == nil {
		return nil
	}
	at, isAssayT := unwrapAssayT(tb)
	if !isAssayT {
		return tb
	}
	if at != nil && at.standalone {
		return at.outerTB
	}
	return nil
}

// Exec executes s's bound SUT callback followed by all registered post-step
// invariants against s's pre-computed snapshots under a draw-free, discard-free
// *T. Panics if tb == nil or s is a zero-value Step.
func (s Step[M, S]) Exec(tb TB, sut S) {
	if tb == nil {
		panic("assay: Step.Exec requires non-nil TB")
	}
	if s.bound == nil {
		panic("assay: Step.Exec called on zero-value Step")
	}
	if h := nonAssayCallerHelper(tb); h != nil {
		h.Helper()
	}
	runWithExecutorTB(tb, func(et *T) {
		if et.standalone {
			et.outerTB.Helper()
		}
		et.withDriverAttr(driverAttrFrame{stepIdx: s.index, cached: s.str}, func() {
			if et.standalone {
				et.outerTB.Helper()
			}
			s.bound.execStep(et, sut)
			for _, chk := range s.postChecks {
				chk(et, sut)
			}
		})
	})
}

// Plan is a pre-evaluated, shrinkable sequence of state-machine steps produced
// by Driver.GenPlan. A zero-value Plan[M, S]{} formats cleanly and runs zero
// invariants and zero steps cleanly.
type Plan[M, S any] struct {
	initChecks []func(*T, S)
	steps      []Step[M, S]
}

// CheckInit verifies all registered initial invariants against s using
// pre-computed initial model snapshots. Panics if tb == nil.
func (p Plan[M, S]) CheckInit(tb TB, s S) {
	if h := nonAssayCallerHelper(tb); h != nil {
		h.Helper()
	}
	runWithExecutorTB(tb, func(et *T) {
		if et.standalone {
			et.outerTB.Helper()
		}
		et.withDriverAttr(driverAttrFrame{isInit: true}, func() {
			if et.standalone {
				et.outerTB.Helper()
			}
			for _, chk := range p.initChecks {
				chk(et, s)
			}
		})
	})
}

// Steps returns a defensive clone of p's pre-evaluated steps.
func (p Plan[M, S]) Steps() []Step[M, S] {
	if len(p.steps) == 0 {
		return []Step[M, S]{}
	}
	return slices.Clone(p.steps)
}

// Run executes p.CheckInit(tb, s) followed by every step in p. Panics if
// tb == nil.
func (p Plan[M, S]) Run(tb TB, s S) {
	if h := nonAssayCallerHelper(tb); h != nil {
		h.Helper()
	}
	runWithExecutorTB(tb, func(et *T) {
		if et.standalone {
			et.outerTB.Helper()
		}
		p.CheckInit(et, s)
		for _, st := range p.steps {
			st.Exec(et, s)
		}
	})
}

// String renders p's readable step sequence without exposing unexported
// closures or snapshots.
func (p Plan[M, S]) String() string {
	return p.formatPlan(false)
}

// GoString renders p's readable step sequence for draw <label> = %#v without
// exposing unexported closures or snapshots.
func (p Plan[M, S]) GoString() string {
	return p.formatPlan(true)
}

func (p Plan[M, S]) formatPlan(goSyntax bool) string {
	if len(p.steps) == 0 {
		return "Plan[]"
	}
	var b strings.Builder
	b.WriteString("Plan[")
	for i, st := range p.steps {
		if i > 0 {
			b.WriteString(", ")
		}
		if goSyntax {
			b.WriteString(st.GoString())
		} else {
			b.WriteString(st.String())
		}
	}
	b.WriteByte(']')
	return b.String()
}

// UnitOp is an immutable, zero-input state-machine operation constructed via
// Op or OpOut.
type UnitOp[M, S any] struct {
	id        *byte
	name      string
	stepStr   string
	callGoStr string
	weight    uint32
	pre       func(*M) bool
	evalModel func(*M) func(*T, S)
}

func newUnitOp[M, S any](name string, evalModel func(*M) func(*T, S)) *UnitOp[M, S] {
	return &UnitOp[M, S]{
		id:        new(byte),
		name:      name,
		stepStr:   name + "()",
		callGoStr: name + ".Call()",
		weight:    1,
		evalModel: evalModel,
	}
}

func (o *UnitOp[M, S]) valid() bool {
	return o != nil && o.id != nil
}

func validateOpCallbacks(caller, name string, checkGen, genNil, modelNil, execNil bool) {
	if name == "" {
		panic("assay: " + caller + " requires non-empty name")
	}
	if checkGen && genNil {
		panic("assay: " + caller + " requires non-nil genFn")
	}
	if modelNil {
		panic("assay: " + caller + " requires non-nil modelFn")
	}
	if execNil {
		panic("assay: " + caller + " requires non-nil execFn")
	}
}

// Op constructs a zero-input, zero-output operation with strict lexical model
// isolation and default weight 1. Panics if name == "", modelFn == nil, or
// execFn == nil.
func Op[M, S any](name string, modelFn func(*M), execFn func(*T, S)) *UnitOp[M, S] {
	validateOpCallbacks("Op", name, false, false, modelFn == nil, execFn == nil)
	return newUnitOp(name, func(m *M) func(*T, S) {
		modelFn(m)
		return execFn
	})
}

// OpOut constructs a zero-input operation passing modelFn's independent value
// expectation Out to execFn without exposing *M. Panics if name == "",
// modelFn == nil, or execFn == nil.
func OpOut[M, S, Out any](name string, modelFn func(*M) Out, execFn func(*T, S, Out)) *UnitOp[M, S] {
	validateOpCallbacks("OpOut", name, false, false, modelFn == nil, execFn == nil)
	return newUnitOp(name, func(m *M) func(*T, S) {
		out := modelFn(m)
		return func(t *T, s S) {
			if t.standalone {
				t.outerTB.Helper()
			}
			execFn(t, s, out)
		}
	})
}

// Weight returns an immutable copy of o with static selection weight w and a
// distinct operation identity. Panics if o is nil or uninitialized.
func (o *UnitOp[M, S]) Weight(w uint32) *UnitOp[M, S] {
	if !o.valid() {
		panic("assay: UnitOp.Weight called on nil or uninitialized *UnitOp")
	}
	cp := *o
	cp.id = new(byte)
	cp.weight = w
	return &cp
}

// Pre returns an immutable copy of o with precondition fn (nil clears any
// prior precondition) and a distinct operation identity. Panics if o is nil or
// uninitialized.
func (o *UnitOp[M, S]) Pre(fn func(*M) bool) *UnitOp[M, S] {
	if !o.valid() {
		panic("assay: UnitOp.Pre called on nil or uninitialized *UnitOp")
	}
	cp := *o
	cp.id = new(byte)
	cp.pre = fn
	return &cp
}

// Call constructs an unevaluated Call bound to o's exact operation identity
// for Driver.Replay. Panics if o is nil or uninitialized.
func (o *UnitOp[M, S]) Call() Call[M, S] {
	if !o.valid() {
		panic("assay: UnitOp.Call called on nil or uninitialized *UnitOp")
	}
	return Call[M, S]{
		opID: o.id,
		name: o.name,
		bind: o,
	}
}

func (o *UnitOp[M, S]) isNilOp() bool        { return !o.valid() }
func (o *UnitOp[M, S]) opID() *byte          { return o.id }
func (o *UnitOp[M, S]) opName() string       { return o.name }
func (o *UnitOp[M, S]) opWeight() uint32     { return o.weight }
func (o *UnitOp[M, S]) opPre() func(*M) bool { return o.pre }

func (o *UnitOp[M, S]) formatStepAttr() string { return o.stepStr }

func (o *UnitOp[M, S]) formatCall(goSyntax bool) string {
	if goSyntax {
		return o.callGoStr
	}
	return o.stepStr
}

func (o *UnitOp[M, S]) applyCall(m *M) func(*T, S) {
	return o.evalModel(m)
}

func (o *UnitOp[M, S]) snapshotPlanStrings() (str, goStr string) {
	return o.stepStr, o.stepStr
}

func (o *UnitOp[M, S]) snapshotReplayStep() capturedReplayStep {
	return capturedReplayStep{
		callGoStr:   o.callGoStr,
		stepAttrStr: o.stepStr,
	}
}

func (o *UnitOp[M, S]) bindModel(m *M) boundStep[S] {
	return unitBoundStep[M, S]{
		op:   o,
		exec: o.evalModel(m),
	}
}

func (o *UnitOp[M, S]) drawOpStep(_ *T, _ *M) drawnStep[M, S] {
	return o
}

// InputOp is an immutable, input-drawing state-machine operation constructed
// via OpIn or OpInOut.
type InputOp[M, S, In any] struct {
	id        *byte
	name      string
	weight    uint32
	pre       func(*M) bool
	format    func(In) string
	genFn     func(*M) *Gen[In]
	evalModel func(*M, In) func(*T, S)
}

func newInputOp[M, S, In any](name string, genFn func(*M) *Gen[In], evalModel func(*M, In) func(*T, S)) *InputOp[M, S, In] {
	return &InputOp[M, S, In]{
		id:        new(byte),
		name:      name,
		weight:    1,
		genFn:     genFn,
		evalModel: evalModel,
	}
}

func (o *InputOp[M, S, In]) valid() bool {
	return o != nil && o.id != nil
}

// OpIn constructs an input-parameterized, zero-output operation with strict
// lexical model isolation and default weight 1. Panics if name == "",
// genFn == nil, modelFn == nil, or execFn == nil (and at generation time if
// genFn(&m) returns nil).
func OpIn[M, S, In any](name string, genFn func(*M) *Gen[In], modelFn func(*M, In), execFn func(*T, S, In)) *InputOp[M, S, In] {
	validateOpCallbacks("OpIn", name, true, genFn == nil, modelFn == nil, execFn == nil)
	return newInputOp(name, genFn, func(m *M, in In) func(*T, S) {
		modelFn(m, in)
		return func(t *T, s S) {
			if t.standalone {
				t.outerTB.Helper()
			}
			execFn(t, s, in)
		}
	})
}

// OpInOut constructs an input-parameterized operation passing modelFn's
// independent value expectation Out to execFn without exposing *M. Panics if
// name == "", genFn == nil, modelFn == nil, or execFn == nil (and at
// generation time if genFn(&m) returns nil).
func OpInOut[M, S, In, Out any](name string, genFn func(*M) *Gen[In], modelFn func(*M, In) Out, execFn func(*T, S, In, Out)) *InputOp[M, S, In] {
	validateOpCallbacks("OpInOut", name, true, genFn == nil, modelFn == nil, execFn == nil)
	return newInputOp(name, genFn, func(m *M, in In) func(*T, S) {
		out := modelFn(m, in)
		return func(t *T, s S) {
			if t.standalone {
				t.outerTB.Helper()
			}
			execFn(t, s, in, out)
		}
	})
}

// Weight returns an immutable copy of o with static selection weight w and a
// distinct operation identity. Panics if o is nil or uninitialized.
func (o *InputOp[M, S, In]) Weight(w uint32) *InputOp[M, S, In] {
	if !o.valid() {
		panic("assay: InputOp.Weight called on nil or uninitialized *InputOp")
	}
	cp := *o
	cp.id = new(byte)
	cp.weight = w
	return &cp
}

// Pre returns an immutable copy of o with precondition fn (nil clears any
// prior precondition) and a distinct operation identity. Panics if o is nil or
// uninitialized.
func (o *InputOp[M, S, In]) Pre(fn func(*M) bool) *InputOp[M, S, In] {
	if !o.valid() {
		panic("assay: InputOp.Pre called on nil or uninitialized *InputOp")
	}
	cp := *o
	cp.id = new(byte)
	cp.pre = fn
	return &cp
}

// Format returns an immutable copy of o using fn for human-readable
// [Call.String], [Step.String], [Step.GoString], [Plan.String], and
// [Plan.GoString] formatting (nil restores default %v and [FormatValue]
// formatting), while [Call.GoString] always renders compilable Go syntax,
// with a distinct operation identity. Panics if o is nil or uninitialized.
func (o *InputOp[M, S, In]) Format(fn func(In) string) *InputOp[M, S, In] {
	if !o.valid() {
		panic("assay: InputOp.Format called on nil or uninitialized *InputOp")
	}
	cp := *o
	cp.id = new(byte)
	cp.format = fn
	return &cp
}

// Call constructs a lazily formatted unevaluated Call bound to o's exact
// operation identity and argument in for Driver.Replay. Panics if o is nil or
// uninitialized.
func (o *InputOp[M, S, In]) Call(in In) Call[M, S] {
	if !o.valid() {
		panic("assay: InputOp.Call called on nil or uninitialized *InputOp")
	}
	return Call[M, S]{
		opID: o.id,
		name: o.name,
		bind: inputCallBinding[M, S, In]{op: o, in: in},
	}
}

func (o *InputOp[M, S, In]) safeFormatStepStr(in In) string {
	if o.format != nil {
		s, panicked, _ := safeCallCustomFormat(o.format, in)
		if panicked {
			return o.name + "(" + FormatValue(in) + ")"
		}
		return o.name + "(" + s + ")"
	}
	return fmt.Sprintf("%s(%v)", o.name, in)
}

func (o *InputOp[M, S, In]) formatStepStr(in In) string {
	if o.format != nil {
		return o.name + "(" + o.format(in) + ")"
	}
	return fmt.Sprintf("%s(%v)", o.name, in)
}

func (o *InputOp[M, S, In]) formatCallGoStr(in In) string {
	return o.name + ".Call(" + FormatValue(in) + ")"
}

func (o *InputOp[M, S, In]) isNilOp() bool        { return !o.valid() }
func (o *InputOp[M, S, In]) opID() *byte          { return o.id }
func (o *InputOp[M, S, In]) opName() string       { return o.name }
func (o *InputOp[M, S, In]) opWeight() uint32     { return o.weight }
func (o *InputOp[M, S, In]) opPre() func(*M) bool { return o.pre }

func (o *InputOp[M, S, In]) drawOpStep(t *T, m *M) drawnStep[M, S] {
	inGen := o.genFn(m)
	if !inGen.valid() {
		panic("assay: operation " + strconv.Quote(o.name) + " genFn returned nil *Gen")
	}
	in := func() In {
		depth := t.drawDepth
		t.drawDepth = depth + 1
		defer func() { t.drawDepth = depth }()
		return inGen.draw(t)
	}()
	return drawnInputStep[M, S, In]{
		op: o,
		in: in,
	}
}

type stepsDriverOpt struct {
	minSteps int
	maxSteps int
}

func (o stepsDriverOpt) applyDriverOption(cfg *driverConfig) {
	cfg.minSteps = o.minSteps
	cfg.maxSteps = o.maxSteps
}

// WithSteps sets the [min, max] step count bounds on NewDriver (default 1..30).
// Panics if min < 0 or max < min.
func WithSteps(min, max int) DriverOption {
	if min < 0 || max < min {
		panic("assay: WithSteps requires 0 <= min <= max")
	}
	return stepsDriverOpt{minSteps: min, maxSteps: max}
}

type requireOpsReachedOpt struct{}

func (requireOpsReachedOpt) applyDriverOption(cfg *driverConfig) {
	cfg.requireOpsReached = true
}

// WithRequireOpsReached requires every positive-weight registered [Operation]
// on a [Driver] to execute at least once across non-discarded trials whenever
// that [Driver] runs with MaxSteps > 0 in a passing non-replay [Check] run, and
// biases default-search operation selection in [Check] toward eligible
// positive-weight operations not yet reached on prior non-discarded trials.
func WithRequireOpsReached() DriverOption {
	return requireOpsReachedOpt{}
}

type driverOpSpec struct {
	name   string
	weight uint32
}

type driverInvariant[M, S any] func(*M) func(*T, S)

type driverLayerID struct {
	instID *byte
	origin layerOrigin
}

// newLayerInstID allocates a dedicated non-tiny (>= 24B > 16B maxTinySize)
// heap object so weak.Pointer[byte] tracking in stateful-vacuity aggregation
// is never pinned by Go tiny-allocator slot batching.
func newLayerInstID() *byte {
	return &new([24]byte)[0]
}

// Driver is an immutable, concurrency-safe typed model-based state-machine
// driver supporting inline Run, Property, pre-evaluated GenPlan, and
// zero-draw Replay execution.
type Driver[M, S any] struct {
	swarmID       *swarmInst
	layers        []driverLayerID
	discardOrigin discardOrigin
	cfg           driverConfig
	ops           []Operation[M, S]
	opSpecs       []driverOpSpec
	opTags        []string
	staticWeights []uint32
	opByID        map[*byte]Operation[M, S]
	invariants    []driverInvariant[M, S]
}

func (drv *Driver[M, S]) requireValid(caller string) {
	if drv == nil || len(drv.ops) == 0 {
		panic("assay: " + caller + " called on nil or uninitialized *Driver")
	}
}

// NewDriver constructs an immutable state-machine Driver over ops configured by
// opts (default WithSteps(1, 30) and SmallLen()). Panics on any nil option,
// empty ops, any nil or uninitialized op entry, duplicate operation names, or
// zero total weight summed in uint64.
func NewDriver[M, S any](ops []Operation[M, S], opts ...DriverOption) *Driver[M, S] {
	cfg := driverConfig{
		minSteps: 1,
		maxSteps: 30,
		lenDist:  choicetree.LenSmall,
	}
	for _, opt := range opts {
		if opt == nil {
			panic("assay: nil DriverOption")
		}
		opt.applyDriverOption(&cfg)
	}
	if len(ops) == 0 {
		panic("assay: NewDriver requires at least one Operation")
	}

	clonedOps := make([]Operation[M, S], len(ops))
	opSpecs := make([]driverOpSpec, len(ops))
	opTags := make([]string, len(ops))
	staticWeights := make([]uint32, len(ops))
	opByID := make(map[*byte]Operation[M, S], len(ops))
	seenNames := make(map[string]struct{}, len(ops))
	var totalWeight uint64
	for i, op := range ops {
		if op == nil || op.isNilOp() {
			panic("assay: NewDriver received nil Operation")
		}
		name := op.opName()
		if _, dup := seenNames[name]; dup {
			panic("assay: NewDriver duplicate operation name " + strconv.Quote(name))
		}
		seenNames[name] = struct{}{}
		w := op.opWeight()
		totalWeight += uint64(w)
		clonedOps[i] = op
		opSpecs[i] = driverOpSpec{name: name, weight: w}
		opTags[i] = itoaArm(uint64(i))
		staticWeights[i] = w
		opByID[op.opID()] = op
	}
	if totalWeight == 0 {
		panic("assay: NewDriver requires positive total operation weight")
	}

	disc, origin := captureLayerOrigin("driver-ineligible")
	return &Driver[M, S]{
		swarmID:       &swarmInst{},
		layers:        []driverLayerID{{instID: newLayerInstID(), origin: origin}},
		discardOrigin: disc,
		cfg:           cfg,
		ops:           clonedOps,
		opSpecs:       opSpecs,
		opTags:        opTags,
		staticWeights: staticWeights,
		opByID:        opByID,
	}
}

func appendDriverLayer(base []driverLayerID) []driverLayerID {
	_, origin := captureLayerOrigin("")
	layers := make([]driverLayerID, len(base)+1)
	copy(layers, base)
	layers[len(base)] = driverLayerID{
		instID: newLayerInstID(),
		origin: origin,
	}
	return layers
}

// WithInvariant returns a new immutable *Driver[M, S] checking checkFn against
// snapFn(&m) in registration order before step 0 and after every executed step
// across all four execution modes without mutating drv. Panics if drv is nil or
// uninitialized, snapFn == nil, or checkFn == nil.
func WithInvariant[M, S, Snap any](drv *Driver[M, S], snapFn func(*M) Snap, checkFn func(*T, S, Snap)) *Driver[M, S] {
	drv.requireValid("WithInvariant")
	if snapFn == nil {
		panic("assay: WithInvariant requires non-nil snapFn")
	}
	if checkFn == nil {
		panic("assay: WithInvariant requires non-nil checkFn")
	}
	invs := make([]driverInvariant[M, S], len(drv.invariants)+1)
	copy(invs, drv.invariants)
	invs[len(drv.invariants)] = func(m *M) func(*T, S) {
		snap := snapFn(m)
		return func(t *T, s S) {
			if t.standalone {
				t.outerTB.Helper()
			}
			checkFn(t, s, snap)
		}
	}
	layers := appendDriverLayer(drv.layers)
	cp := *drv
	cp.swarmID = &swarmInst{}
	cp.layers = layers
	cp.invariants = invs
	return &cp
}

func (drv *Driver[M, S]) snapshotInvariantsInto(dst []func(*T, S), m *M) []func(*T, S) {
	if len(drv.invariants) == 0 {
		return nil
	}
	if cap(dst) < len(drv.invariants) {
		dst = make([]func(*T, S), len(drv.invariants))
	} else {
		dst = dst[:len(drv.invariants)]
	}
	for i, inv := range drv.invariants {
		dst[i] = inv(m)
	}
	return dst
}

func (drv *Driver[M, S]) evalEligibility(t *T, m *M, phaseIdx int, eligWeights []uint32) (eligCount, firstIdx int) {
	firstIdx = -1
	for i, op := range drv.ops {
		w := drv.staticWeights[i]
		if w == 0 {
			eligWeights[i] = 0
			continue
		}
		if pre := op.opPre(); pre != nil && !pre(m) {
			eligWeights[i] = 0
			t.noteDriverOpIneligible(phaseIdx, op.opName())
			continue
		}
		eligWeights[i] = w
		if firstIdx < 0 {
			firstIdx = i
		}
		eligCount++
	}
	return eligCount, firstIdx
}

func (drv *Driver[M, S]) allocEligWeights(buf *[16]uint32) []uint32 {
	if len(drv.ops) <= len(buf) {
		return buf[:len(drv.ops)]
	}
	return make([]uint32, len(drv.ops))
}

const maxPlanPreallocSteps = 64

func allocPlanInvChunk[F any](wantSlots, invLen int) []F {
	steps := min(max(1, wantSlots), max(1, 256/invLen), maxPlanPreallocSteps+1)
	return make([]F, steps*invLen)
}

func (drv *Driver[M, S]) initPlanStorage(plan *Plan[M, S], initSnap []func(*T, S), n int) []func(*T, S) {
	if plan == nil {
		return nil
	}
	if n > 0 {
		plan.steps = make([]Step[M, S], 0, min(n, maxPlanPreallocSteps))
	}
	invLen := len(initSnap)
	if invLen == 0 {
		return nil
	}
	slab := allocPlanInvChunk[func(*T, S)](1+min(n, maxPlanPreallocSteps), invLen)
	copy(slab[:invLen], initSnap)
	plan.initChecks = slab[:invLen:invLen]
	return slab[invLen:]
}

func (drv *Driver[M, S]) finishChosenStep(
	t *T,
	m *M,
	s S,
	phaseIdx, stepIdx, opIdx, targetSteps int,
	plan *Plan[M, S],
	planInvSlab *[]func(*T, S),
	checkScratch []func(*T, S),
	onChosenStep func(capturedReplayStep),
) {
	op := drv.ops[opIdx]
	t.pushSpan(ir.SpanBranch, drv.opTags[opIdx], shrink.EventMeta{})
	drawn := op.drawOpStep(t, m)
	t.popSpan() // SpanBranch
	t.popSpan() // SpanAction

	if plan != nil {
		idx := len(plan.steps)
		stepStr, stepGoStr := drawn.snapshotPlanStrings()
		bound := drawn.bindModel(m)
		var postChecks []func(*T, S)
		if invLen := len(drv.invariants); invLen > 0 {
			if len(*planInvSlab) < invLen {
				*planInvSlab = allocPlanInvChunk[func(*T, S)](targetSteps-idx, invLen)
			}
			rem := *planInvSlab
			postChecks = rem[:invLen:invLen]
			*planInvSlab = rem[invLen:]
			for i, inv := range drv.invariants {
				postChecks[i] = inv(m)
			}
		}
		t.noteDriverStepExecuted(phaseIdx, op.opName())
		plan.steps = append(plan.steps, Step[M, S]{
			index:      idx,
			str:        stepStr,
			goStr:      stepGoStr,
			bound:      bound,
			postChecks: postChecks,
		})
		return
	}

	var attrFrame driverAttrFrame
	if onChosenStep != nil {
		snap := drawn.snapshotReplayStep()
		onChosenStep(snap)
		attrFrame = driverAttrFrame{stepIdx: stepIdx, cached: snap.stepAttrStr}
	} else {
		attrFrame = driverAttrFrame{stepIdx: stepIdx, fmtAttr: drawn}
	}
	bound := drawn.bindModel(m)
	postChecks := drv.snapshotInvariantsInto(checkScratch[:0], m)
	t.noteDriverStepExecuted(phaseIdx, op.opName())
	runWithExecutorTB(t, func(et *T) {
		et.withDriverAttr(attrFrame, func() {
			bound.execStep(et, s)
			for _, chk := range postChecks {
				chk(et, s)
			}
		})
	})
}

func (drv *Driver[M, S]) executeAdaptiveSteps(
	t *T,
	m *M,
	s S,
	phaseIdx, minSteps, maxSteps int,
	plan *Plan[M, S],
	initChecks []func(*T, S),
	onChosenStep func(capturedReplayStep),
) {
	var eligBuf [16]uint32
	eligWeights := drv.allocEligWeights(&eligBuf)
	var checkScratch [4]func(*T, S)
	lenEventIdx := -1
	n := minSteps
	if minSteps < maxSteps {
		tgt := int64(minSteps)
		if hinted, ok := t.adaptive.HintInt(int64(minSteps), int64(maxSteps)); ok {
			n = int(hinted)
		}
		t.recordEvent(ir.IntEvent(int64(n)), shrink.IntMeta(int64(minSteps), int64(maxSteps), tgt))
		lenEventIdx = t.tapeLen() - 1
	}
	planInvSlab := drv.initPlanStorage(plan, initChecks, n)

	activeAdaptive := t.adaptive.IsActive()
	executed := t.runAdaptiveStepLoop(minSteps, func(executed *int) {
		if !activeAdaptive {
			// Unrecorded Driver sequence entered via an outer SpanBranch arm switch
			// or newly entered conditional branch: default minSteps steps to their
			// shrink targets during adaptive replay.
			for range minSteps {
				eligCount, firstIdx := drv.evalEligibility(t, m, phaseIdx, eligWeights)
				if eligCount == 0 {
					t.rejectShrinkCandidate()
				}
				t.pushSpan(ir.SpanAction, "", shrink.EventMeta{})
				if eligCount > 1 {
					t.recordChoiceEvent(uint64(firstIdx), eligWeights)
				}
				drv.finishChosenStep(t, m, s, phaseIdx, *executed, firstIdx, minSteps, plan, &planInvSlab, checkScratch[:], onChosenStep)
				(*executed)++
			}
			return
		}
		haveElig := false
		eligCount := 0
		for *executed < n {
			if !haveElig {
				eligCount, _ = drv.evalEligibility(t, m, phaseIdx, eligWeights)
				haveElig = true
			}
			recOpIdx, validOp, hasAction := t.adaptive.PeekNextActionOp()
			if !hasAction {
				break
			}
			if !validOp || recOpIdx >= uint64(len(drv.ops)) || eligWeights[recOpIdx] == 0 {
				t.adaptive.SkipNextActionSpan()
				if lenEventIdx >= 0 && n > minSteps {
					n--
					t.setTapeIntAt(lenEventIdx, int64(n))
				}
				continue
			}
			t.pushSpan(ir.SpanAction, "", shrink.EventMeta{})
			if eligCount > 1 {
				t.recordChoiceEvent(recOpIdx, eligWeights)
			}
			drv.finishChosenStep(t, m, s, phaseIdx, *executed, int(recOpIdx), n, plan, &planInvSlab, checkScratch[:], onChosenStep)
			(*executed)++
			haveElig = false
		}
	})
	if !activeAdaptive {
		return
	}
	if executed < minSteps {
		t.rejectShrinkCandidate()
	}
	if lenEventIdx >= 0 {
		t.setTapeIntAt(lenEventIdx, int64(executed))
	}
}

func (drv *Driver[M, S]) executeSequence(
	t *T,
	m *M,
	s S,
	layers []driverLayerID,
	plan *Plan[M, S],
	onChosenStep func(capturedReplayStep),
) {
	if t.mode == modeMustExhaust && drv.cfg.swarm {
		t.failContract("Driver configured with WithSwarm() cannot be used under MustExhaust")
		return
	}
	var checkBuf [4]func(*T, S)
	phaseIdx := t.noteDriverPhaseWithOps("", layers, drv.cfg.maxSteps, drv.cfg.requireOpsReached, drv.opSpecs)
	initChecks := drv.snapshotInvariantsInto(checkBuf[:0], m)
	if plan == nil {
		runWithExecutorTB(t, func(et *T) {
			et.withDriverAttr(driverAttrFrame{isInit: true}, func() {
				for _, chk := range initChecks {
					chk(et, s)
				}
			})
		})
	}
	if drv.cfg.maxSteps == 0 {
		drv.initPlanStorage(plan, initChecks, 0)
		return
	}

	minSteps := drv.cfg.minSteps
	maxSteps := drv.cfg.maxSteps
	t.pushSpan(ir.SpanCollection, "", shrink.EventMeta{})

	if t.mode == modeAdaptiveReplay {
		drv.executeAdaptiveSteps(t, m, s, phaseIdx, minSteps, maxSteps, plan, initChecks, onChosenStep)
		t.popSpan()
		return
	}

	var eligBuf [16]uint32
	eligWeights := drv.allocEligWeights(&eligBuf)

	var unreachedBuf [32]bool
	var unreachedOps []bool
	var biasBuf [16]uint32
	var biasWeights []uint32
	if drv.cfg.requireOpsReached && t.mode == modeAuto && !t.standalone && !t.skipTelemetry && t.env != nil {
		var snap []bool
		if len(drv.opSpecs) <= len(unreachedBuf) {
			snap = unreachedBuf[:len(drv.opSpecs)]
		} else {
			snap = make([]bool, len(drv.opSpecs))
		}
		t.env.snapshotReachedOps(t.trialAnchor, layers, drv.opSpecs, snap)
		anyUnreached := false
		for i, sp := range drv.opSpecs {
			u := sp.weight > 0 && !snap[i]
			snap[i] = u
			if u {
				anyUnreached = true
			}
		}
		if anyUnreached {
			unreachedOps = snap
			if len(drv.ops) <= len(biasBuf) {
				biasWeights = biasBuf[:len(drv.ops)]
			} else {
				biasWeights = make([]uint32, len(drv.ops))
			}
		}
	}

	lenEventIdx := -1
	n := minSteps
	if minSteps < maxSteps {
		n = t.chooseLen(minSteps, maxSteps, drv.cfg.lenDist)
		if t.mode != modeMakeFuzz {
			lenEventIdx = t.tapeLen() - 1
		}
	}
	planInvSlab := drv.initPlanStorage(plan, initChecks, n)

	for k := 0; k < n; k++ {
		eligCount, _ := drv.evalEligibility(t, m, phaseIdx, eligWeights)
		if eligCount == 0 {
			if k < minSteps {
				t.discardWithOrigin(drv.discardOrigin)
			}
			if t.mode == modeStrictReplay && !t.strict.inContinuation() {
				t.abortReplayDivergence(fmt.Sprintf("replay Driver length(%d) exceeds early-stop step count %d", n, k))
			}
			t.noteDriverEarlyStop(phaseIdx)
			if lenEventIdx >= 0 {
				t.setTapeIntAt(lenEventIdx, int64(k))
			}
			break
		}
		walkWeights := eligWeights
		var stepPinned []bool
		if unreachedOps != nil && eligCount > 1 {
			for i, w := range eligWeights {
				if w > 0 && unreachedOps[i] {
					w = uint32(min(uint64(w)*32, math.MaxUint32))
				}
				biasWeights[i] = w
			}
			walkWeights = biasWeights
			stepPinned = unreachedOps
		}
		t.pushSpan(ir.SpanAction, "", shrink.EventMeta{})
		opIdx := int(t.chooseChoiceWithBiasAndSwarm(eligWeights, walkWeights, drv.staticWeights, stepPinned, drv.swarmID, drv.cfg.swarm, false))
		drv.finishChosenStep(t, m, s, phaseIdx, k, opIdx, n, plan, &planInvSlab, checkBuf[:], onChosenStep)
	}

	t.popSpan()
}

// Run executes drv inline against *m and s inside an active Check or MakeFuzz
// trial, checking registered invariants before step 0 (even when MaxSteps == 0)
// and after every executed step and registering an OnFailure callback rendering
// the typed drv.Replay(...) sequence. Panics if drv is nil or uninitialized,
// t == nil, m == nil, or t is inactive.
func (drv *Driver[M, S]) Run(t *T, m *M, s S) {
	drv.requireValid("Driver.Run")
	if t == nil {
		panic("assay: Driver.Run requires non-nil *T")
	}
	if m == nil {
		panic("assay: Driver.Run requires non-nil model pointer")
	}
	t.requireActive("Driver.Run")
	if !t.checkDrawAllowed() {
		if t.standalone {
			t.outerTB.Helper()
		}
		t.failContract("Driver.Run is forbidden inside Driver executor or invariant callback or WithoutDraws")
		return
	}
	drv.runWithLayers(t, m, s, drv.layers)
}

func (drv *Driver[M, S]) runWithLayers(t *T, m *M, s S, layers []driverLayerID) {
	captureReplay := t.captureDraws
	var executedSteps []capturedReplayStep
	var onChosenStep func(capturedReplayStep)
	if captureReplay {
		onChosenStep = func(st capturedReplayStep) {
			executedSteps = append(executedSteps, st)
		}
		t.OnFailure(func() string {
			for _, st := range executedSteps {
				if st.customPanicked {
					panic(st.customPanicVal)
				}
			}
			if len(executedSteps) == 0 {
				return "drv.Replay(t, &m, s)"
			}
			var b strings.Builder
			b.WriteString("drv.Replay(t, &m, s,\n")
			for i, st := range executedSteps {
				b.WriteString("  ")
				b.WriteString(st.callGoStr)
				b.WriteString(", // #")
				b.WriteString(strconv.Itoa(i))
				if st.customComment != "" {
					b.WriteString(": ")
					b.WriteString(st.customComment)
				}
				b.WriteByte('\n')
			}
			b.WriteByte(')')
			return b.String()
		})
	}

	drv.executeSequence(t, m, s, layers, nil, onChosenStep)
}

// Property returns a Check property initializing a fresh model and SUT per
// trial and running drv.Run. Panics upfront if drv is nil or uninitialized,
// newModel == nil, or newSUT == nil.
func (drv *Driver[M, S]) Property(newModel func() M, newSUT func(*T) S) func(*T) {
	drv.requireValid("Driver.Property")
	if newModel == nil {
		panic("assay: Driver.Property requires non-nil newModel")
	}
	if newSUT == nil {
		panic("assay: Driver.Property requires non-nil newSUT")
	}
	propLayers := appendDriverLayer(drv.layers)
	return func(t *T) {
		if t == nil {
			panic("assay: Driver.Property invoked with nil *T")
		}
		t.requireActive("Driver.Property")
		if !t.checkDrawAllowed() {
			if t.standalone {
				t.outerTB.Helper()
			}
			t.failContract("Driver.Property is forbidden inside Driver executor or invariant callback or WithoutDraws")
			return
		}
		t.closePrologue()
		m := newModel()
		s := newSUT(t)
		drv.runWithLayers(t, &m, s, propLayers)
	}
}

// GenPlan returns a shrinkable generator pre-evaluating model transitions, Out
// expectations, and invariant snapshots into an immutable Plan[M, S]. Panics
// upfront if drv is nil or uninitialized or newModel == nil.
func (drv *Driver[M, S]) GenPlan(newModel func() M) *Gen[Plan[M, S]] {
	drv.requireValid("Driver.GenPlan")
	if newModel == nil {
		panic("assay: Driver.GenPlan requires non-nil newModel")
	}
	planLayers := appendDriverLayer(drv.layers)
	return newGen(func(t *T) Plan[M, S] {
		m := newModel()
		var zeroS S
		var plan Plan[M, S]
		drv.executeSequence(t, &m, zeroS, planLayers, &plan, nil)
		return plan
	})
}

const replayModifierIdentityHint = "hint: .Weight, .Pre, and .Format return a new immutable operation identity, so bind modified operations before passing them to NewDriver and constructing .Call values"

func (drv *Driver[M, S]) hasOpNamed(name string) bool {
	for _, op := range drv.ops {
		if op.opName() == name {
			return true
		}
	}
	return false
}

// Replay deterministically replays calls against *m and s without generator
// draws, checking initial invariants, validating each [Call] against drv's
// exact registered operation identities and registered Pre(&m) callbacks
// (failing tb immediately as a non-shrinkable contract error and halting replay
// on any zero-value, foreign, or modified-copy [Call] or false Pre(&m), with a
// modifier-identity hint when an unregistered non-zero [Call] matches a
// registered operation name), and checking all registered invariants after
// every step. Panics if drv is nil or uninitialized, tb == nil, or m == nil.
func (drv *Driver[M, S]) Replay(tb TB, m *M, s S, calls ...Call[M, S]) {
	drv.requireValid("Driver.Replay")
	if tb == nil {
		panic("assay: Driver.Replay requires non-nil TB")
	}
	if m == nil {
		panic("assay: Driver.Replay requires non-nil model pointer")
	}
	if h := nonAssayCallerHelper(tb); h != nil {
		h.Helper()
	}
	runWithExecutorTB(tb, func(et *T) {
		if et.standalone {
			et.outerTB.Helper()
		}
		var checkBuf [4]func(*T, S)
		initChecks := drv.snapshotInvariantsInto(checkBuf[:0], m)
		et.withDriverAttr(driverAttrFrame{isInit: true}, func() {
			if et.standalone {
				et.outerTB.Helper()
			}
			for _, chk := range initChecks {
				chk(et, s)
			}
		})
		for i, call := range calls {
			regOp, ok := drv.opByID[call.opID]
			if !ok {
				msg := fmt.Sprintf("Driver.Replay step #%d (%s) is not a registered operation of this Driver", i, call.String())
				if call.opID != nil && drv.hasOpNamed(call.Name()) {
					msg += "\n  " + replayModifierIdentityHint
				}
				et.failContract(msg)
				return
			}
			if pre := regOp.opPre(); pre != nil && !pre(m) {
				et.failContract(fmt.Sprintf("Driver.Replay step #%d (%s) violated precondition Pre(&m)", i, call.String()))
				return
			}
			stepExec := call.bind.applyCall(m)
			postChecks := drv.snapshotInvariantsInto(checkBuf[:0], m)
			et.withDriverAttr(driverAttrFrame{stepIdx: i, fmtAttr: call.bind}, func() {
				if et.standalone {
					et.outerTB.Helper()
				}
				stepExec(et, s)
				for _, chk := range postChecks {
					chk(et, s)
				}
			})
		}
	})
}

var (
	_ Operation[int, int] = (*UnitOp[int, int])(nil)
	_ Operation[int, int] = (*InputOp[int, int, string])(nil)
	_ DriverOption        = stepsDriverOpt{}
	_ DriverOption        = requireOpsReachedOpt{}
	_ fmt.Stringer        = Call[int, int]{}
	_ fmt.GoStringer      = Call[int, int]{}
	_ fmt.Stringer        = Step[int, int]{}
	_ fmt.GoStringer      = Step[int, int]{}
	_ fmt.Stringer        = Plan[int, int]{}
	_ fmt.GoStringer      = Plan[int, int]{}
)
