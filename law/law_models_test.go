package law_test

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/greatliontech/assay"
	"github.com/greatliontech/assay/law"
)

type caseInsensitiveText string

func (a caseInsensitiveText) Equal(b caseInsensitiveText) bool {
	return strings.EqualFold(string(a), string(b))
}

type equalerNode interface {
	Equal(equalerNode) bool
}

type intNodeCarrier interface {
	asIntNode() int
}

type wrappedEqualer interface {
	unwrapEqualer() equalerNode
}

type intNode int

func (a intNode) asIntNode() int { return int(a) }

func (a intNode) Equal(b equalerNode) (eq bool) {
	defer func() {
		if recover() != nil {
			eq = false
		}
	}()
	for {
		w, ok := b.(wrappedEqualer)
		if !ok {
			break
		}
		b = w.unwrapEqualer()
	}
	other, ok := b.(intNodeCarrier)
	return ok && int(a) == other.asIntNode()
}

type altValNode int

func (a altValNode) Equal(b equalerNode) bool {
	other, ok := b.(altValNode)
	return ok && a == other
}

type ptrElemCarrier interface {
	equalerNode
	asPtrElemNode() *ptrElemNode
}

type ptrElemNode struct {
	v int
}

func (a *ptrElemNode) asPtrElemNode() *ptrElemNode { return a }

func (a *ptrElemNode) Equal(b equalerNode) (eq bool) {
	defer func() {
		if recover() != nil {
			eq = false
		}
	}()
	for {
		w, ok := b.(wrappedEqualer)
		if !ok {
			break
		}
		b = w.unwrapEqualer()
	}
	carrier, ok := b.(ptrElemCarrier)
	if !ok {
		return false
	}
	other := carrier.asPtrElemNode()
	if a == nil || other == nil {
		return a == nil && other == nil
	}
	return a.v == other.v
}

type ptrBox struct {
	v int
}

func (a *ptrBox) Equal(b *ptrBox) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	return a.v == b.v
}

type valReceiverBox struct {
	v int
}

func (a valReceiverBox) Equal(b *valReceiverBox) bool {
	return b != nil && a.v == b.v
}

// Asymmetric directional Equaler implementations (got.Equal(want) != want.Equal(got)):
type prefixText string

func (got prefixText) Equal(want prefixText) bool {
	return strings.HasPrefix(string(got), string(want))
}

type dirPrefixNode string

func (got dirPrefixNode) Equal(want equalerNode) bool {
	other, ok := want.(dirPrefixNode)
	return ok && strings.HasPrefix(string(got), string(other))
}

// Promoted / embedded struct, pointer, and interface Equaler shapes:
type derivedBaseBox struct {
	v int
}

func (b *derivedBaseBox) Equal(other *derivedFromPtrBox) bool {
	if b == nil || other == nil {
		return b == nil && other == nil
	}
	return b.v == other.v
}

type derivedFromPtrBox struct {
	derivedBaseBox
}

type derivedPtrElemNode struct {
	ptrElemNode
}

type overriddenDerivedNode struct {
	ptrElemNode
}

func (o *overriddenDerivedNode) Equal(other equalerNode) bool {
	ov, ok := other.(*overriddenDerivedNode)
	if !ok {
		return false
	}
	if o == nil || ov == nil {
		return o == nil && ov == nil
	}
	return o.v == ov.v
}

type structWithPtrToValNode struct {
	pad int
	*intNode
}

type structWithPtrToPtrNode struct {
	*ptrElemNode
}

type midPtrValStruct struct {
	*intNode
}

type outerMultiPtrStruct struct {
	*midPtrValStruct
}

type structWithEmbeddedIface struct {
	fmt.Stringer
	equalerNode
}

func (s structWithEmbeddedIface) unwrapEqualer() equalerNode { return s.equalerNode }

type deepEmbeddedNode struct {
	structWithPtrToValNode
}

type shallowEmbeddedNode struct {
	intNode
}

type depthDisambigNode struct {
	deepEmbeddedNode
	shallowEmbeddedNode
}

// addrShallowVsDeep promotes (*ptrElemNode).Equal at depth 1 on *addrShallowVsDeep,
// shadowing depth-2 structWithPtrToValNode (whose *intNode pointer may be nil).
type addrShallowVsDeep struct {
	ptrElemNode
	structWithPtrToValNode
}

type outerPtrToPtrViaAddr struct {
	*derivedPtrElemNode
}

// ptrOnPtrShadowsDeep promotes (*ptrElemNode).Equal via embedded *ptrElemNode at depth 1,
// shadowing depth-2 structWithPtrToValNode (whose *intNode pointer may be nil).
type ptrOnPtrShadowsDeep struct {
	*ptrElemNode
	structWithPtrToValNode
}

// Named (non-anonymous) fields whose types implement Equal preceding anonymous embedded
// Equal fields (verifying resolveStructPromotion ignores non-anonymous fields):
type namedBeforeAnonPtr struct {
	named *intNode
	*ptrElemNode
}

type namedPtrBeforeAnonVal struct {
	named *ptrElemNode
	*intNode
}

type namedShadowsAnonDepth2 struct {
	named *intNode
	shallowEmbeddedNode
}

type stringerVsDeepEqual struct {
	fmt.Stringer
	shallowEmbeddedNode
}

type plainNonStructTag int

type structWithAnonNonStruct struct {
	plainNonStructTag
	shallowEmbeddedNode
}

// Cyclic anonymous pointer-embedding graph + 20-level deep unique Equal chain
// (verifying O(|V|) visited deduplication on cyclic pointer embeddings):
type (
	deadPtrCyc1 struct {
		*deadPtrCyc2
		*deadPtrCyc3
		*deadPtrCyc4
		*deadPtrCyc5
	}
	deadPtrCyc2 struct {
		*deadPtrCyc1
		*deadPtrCyc3
		*deadPtrCyc4
		*deadPtrCyc5
	}
	deadPtrCyc3 struct {
		*deadPtrCyc1
		*deadPtrCyc2
		*deadPtrCyc4
		*deadPtrCyc5
	}
	deadPtrCyc4 struct {
		*deadPtrCyc1
		*deadPtrCyc2
		*deadPtrCyc3
		*deadPtrCyc5
	}
	deadPtrCyc5 struct {
		*deadPtrCyc1
		*deadPtrCyc2
		*deadPtrCyc3
		*deadPtrCyc4
	}
	deepCh01      struct{ *intNode }
	deepCh02      struct{ deepCh01 }
	deepCh03      struct{ deepCh02 }
	deepCh04      struct{ deepCh03 }
	deepCh05      struct{ deepCh04 }
	deepCh06      struct{ deepCh05 }
	deepCh07      struct{ deepCh06 }
	deepCh08      struct{ deepCh07 }
	deepCh09      struct{ deepCh08 }
	deepCh10      struct{ deepCh09 }
	deepCh11      struct{ deepCh10 }
	deepCh12      struct{ deepCh11 }
	deepCh13      struct{ deepCh12 }
	deepCh14      struct{ deepCh13 }
	deepCh15      struct{ deepCh14 }
	deepCh16      struct{ deepCh15 }
	deepCh17      struct{ deepCh16 }
	deepCh18      struct{ deepCh17 }
	deepCh19      struct{ deepCh18 }
	deepCh20      struct{ deepCh19 }
	cyclicPtrRoot struct {
		deadPtrCyc1
		deepCh20
	}
)

// Value-struct diamond DAG + deeper unique Equal chain (exercising value-struct visited deduplication):
type (
	valDiamLeaf struct{}
	valDiamL    struct{ valDiamLeaf }
	valDiamR    struct{ valDiamLeaf }
	valDiamMid  struct {
		valDiamL
		valDiamR
	}
	expValDAG struct {
		valDiamMid
		deepCh04
	}
)

type concreteInnerVal int

func (a concreteInnerVal) Equal(b concreteOuterPtrStruct) bool {
	return b.concreteInnerVal != nil && a == *b.concreteInnerVal
}

type concreteOuterPtrStruct struct {
	*concreteInnerVal
}

type codedErr struct {
	code int
	msg  string
}

func (e *codedErr) Error() string { return e.msg }

type richDiag struct {
	code  string
	label caseInsensitiveText
	tags  []string
}

func (a richDiag) Equal(b richDiag) bool {
	return a.code == b.code && a.label.Equal(b.label) && slices.Equal(a.tags, b.tags)
}

func newCyclicDetGen[V any](items ...V) (*assay.Gen[V], func()) {
	idx := 0
	gen := assay.Custom(func(at *assay.T) V {
		_ = assay.Bool().Draw(at, "tick")
		v := items[idx%len(items)]
		idx++
		return v
	})
	return gen, func() { idx = 0 }
}

type nilAcceptingNode struct {
	empty bool
}

func (n nilAcceptingNode) Equal(other equalerNode) bool {
	if other == nil {
		return n.empty
	}
	if ptr, ok := other.(*nilAcceptingNode); ok && ptr == nil {
		return n.empty
	}
	if ov, ok := other.(nilAcceptingNode); ok {
		return n.empty == ov.empty
	}
	return false
}

type (
	sharedPtrMid struct {
		ptrElemNode
	}
	sharedPtrHolder struct {
		*sharedPtrMid
	}
	sharedAddrDiamond struct {
		sharedPtrMid
		sharedPtrHolder
	}
)

type outerSibPtrStruct struct {
	outerTag string
	*structWithPtrToValNode
}

type outerSibIfaceStruct struct {
	outerID int
	equalerNode
}

type nestedSibMeta struct {
	label string
	dyn   any
}

type unexportedSibNode struct {
	secret int
	fixed  [2]int
	dynArr [2]any
	dyn    any
	nested nestedSibMeta
	*intNode
}

type zeroLenUncompElem struct {
	F []int
}

type zeroLenArraySibNode struct {
	arr [0]zeroLenUncompElem
	*intNode
}

type sliceSibNode struct {
	items []int
	*intNode
}

type multiUnwrapErr struct {
	msg  string
	errs []error
}

func (e *multiUnwrapErr) Error() string   { return e.msg }
func (e *multiUnwrapErr) Unwrap() []error { return e.errs }

type customIsMultiErr struct {
	tag  string
	errs []error
}

func (e *customIsMultiErr) Error() string { return e.tag }
func (e *customIsMultiErr) Is(target error) bool {
	other, ok := target.(*customIsMultiErr)
	return ok && other.tag == e.tag
}
func (e *customIsMultiErr) Unwrap() []error { return e.errs }

type panicOnNilIsErr struct {
	cause error
}

func (e *panicOnNilIsErr) Error() string { return "panic-on-nil-is" }
func (e *panicOnNilIsErr) Is(target error) bool {
	if target == nil {
		panic("errors.Is must never be queried with nil target")
	}
	return target == e.cause
}

type wildcardIsErr struct {
	cause error
}

func (e wildcardIsErr) Error() string        { return "wildcard-is" }
func (e wildcardIsErr) Is(target error) bool { return target != nil || e.cause == nil }
func (e wildcardIsErr) Unwrap() error        { return e.cause }

type identFormatKey struct {
	id int
}

type testCoordErr struct {
	Kind   string
	Path   string
	Offset int
}

func (e *testCoordErr) Error() string {
	return fmt.Sprintf("%s: %s:%d", e.Kind, e.Path, e.Offset)
}

func testCoordErrDiff() law.ErrDiff {
	return law.ErrAs(func(got, want *testCoordErr) string {
		if got == nil || want == nil {
			panic("ErrAs must never invoke diff with nil pointer target")
		}
		return law.Equal[testCoordErr]()(*got, *want)
	})
}

type valCoordErr struct {
	Code string
	Span [2]int
}

func (e valCoordErr) Error() string {
	return fmt.Sprintf("%s[%d:%d]", e.Code, e.Span[0], e.Span[1])
}

type codedTargetErr interface {
	error
	code() int
}

type ptrCodedTargetErr struct {
	c   int
	msg string
}

func (e *ptrCodedTargetErr) Error() string { return e.msg }
func (e *ptrCodedTargetErr) code() int     { return e.c }

type valCodedTargetErr struct {
	c   int
	msg string
}

func (e valCodedTargetErr) Error() string { return e.msg }
func (e valCodedTargetErr) code() int     { return e.c }

type nilTargetAsErr struct{}

func (nilTargetAsErr) Error() string { return "custom-as-nil-target" }
func (nilTargetAsErr) As(target any) bool {
	p, ok := target.(*codedTargetErr)
	if !ok {
		return false
	}
	*p = nil
	return true
}

type silentTypedNilWrapErr struct {
	cause error
}

func (silentTypedNilWrapErr) Error() string   { return "silent-typed-nil-wrapper" }
func (w silentTypedNilWrapErr) Unwrap() error { return w.cause }

type cyclicTargetErr struct {
	Tag  string
	Next error
}

func (e *cyclicTargetErr) Error() string { return e.Tag }
func (e *cyclicTargetErr) Unwrap() error { return e.Next }

type (
	chanTargetErr  chan string
	funcTargetErr  func() string
	mapTargetErr   map[string]string
	sliceTargetErr []string
)

func (chanTargetErr) Error() string  { return "chan-err" }
func (chanTargetErr) code() int      { return 701 }
func (funcTargetErr) Error() string  { return "func-err" }
func (funcTargetErr) code() int      { return 702 }
func (mapTargetErr) Error() string   { return "map-err" }
func (mapTargetErr) code() int       { return 703 }
func (sliceTargetErr) Error() string { return "slice-err" }
func (sliceTargetErr) code() int     { return 704 }

func TestDiffAndErrDiffBuiltInConstructorsDuality(t *testing.T) {
	// 1. Equal[V comparable]()
	auditDiffDuality(t, "Equal[int]", law.Equal[int](),
		[][2]int{{0, 0}, {-42, -42}, {math.MaxInt, math.MaxInt}},
		[][2]int{{0, 1}, {-1, 1}, {math.MinInt, math.MaxInt}},
	)
	type pair struct {
		A int
		B string
	}
	auditDiffDuality(t, "Equal[pair]", law.Equal[pair](),
		[][2]pair{{{1, "x"}, {1, "x"}}, {{}, {}}},
		[][2]pair{{{1, "x"}, {2, "x"}}, {{1, "x"}, {1, "y"}}},
	)

	// 2. Equaler[V interface{ Equal(V) bool }]() across concrete value types, concrete pointer-receiver
	//    types, concrete value-receiver pointer types, and interface values (untyped nil, typed-nil
	//    value-receiver pointers, and typed-nil pointer-receiver pointers).
	auditDiffDuality(t, "Equaler[caseInsensitiveText]", law.Equaler[caseInsensitiveText](),
		[][2]caseInsensitiveText{{"Assay", "assay"}, {"", ""}},
		[][2]caseInsensitiveText{{"assay", "other"}, {"a", ""}},
	)
	auditDiffDuality(t, "Equaler[*ptrBox]", law.Equaler[*ptrBox](),
		[][2]*ptrBox{{nil, nil}, {&ptrBox{v: 7}, &ptrBox{v: 7}}},
		[][2]*ptrBox{{nil, &ptrBox{v: 7}}, {&ptrBox{v: 7}, nil}, {&ptrBox{v: 7}, &ptrBox{v: 8}}},
	)
	auditDiffDuality(t, "Equaler[*valReceiverBox]", law.Equaler[*valReceiverBox](),
		[][2]*valReceiverBox{{nil, nil}, {&valReceiverBox{v: 5}, &valReceiverBox{v: 5}}},
		[][2]*valReceiverBox{{nil, &valReceiverBox{v: 5}}, {&valReceiverBox{v: 5}, nil}, {&valReceiverBox{v: 5}, &valReceiverBox{v: 6}}},
	)
	var typedNilInt equalerNode = (*intNode)(nil)
	var typedNilAlt equalerNode = (*altValNode)(nil)
	var typedNilPtrElem equalerNode = (*ptrElemNode)(nil)
	auditDiffDuality(t, "Equaler[equalerNode]", law.Equaler[equalerNode](),
		[][2]equalerNode{
			{nil, nil},
			{intNode(7), intNode(7)},
			{typedNilInt, (*intNode)(nil)},
			{typedNilPtrElem, (*ptrElemNode)(nil)},
			{&ptrElemNode{v: 3}, &ptrElemNode{v: 3}},
		},
		[][2]equalerNode{
			{nil, intNode(7)},
			{intNode(7), nil},
			{intNode(7), intNode(8)},
			{typedNilInt, nil},
			{nil, typedNilInt},
			{typedNilInt, intNode(7)},
			{intNode(7), typedNilInt},
			{typedNilInt, typedNilAlt},
			{typedNilPtrElem, &ptrElemNode{v: 3}},
			{&ptrElemNode{v: 3}, typedNilPtrElem},
		},
	)

	// 3. BytesEqual()
	auditDiffDuality(t, "BytesEqual", law.BytesEqual(),
		[][2][]byte{{nil, nil}, {nil, {}}, {{}, nil}, {{1, 2, 3}, {1, 2, 3}}},
		[][2][]byte{{{1, 2, 3}, {1, 2, 4}}, {{1, 2}, {1, 2, 3}}, {nil, {0}}},
	)

	// 4. SlicesEqual[E comparable]()
	auditDiffDuality(t, "SlicesEqual[string]", law.SlicesEqual[string](),
		[][2][]string{{nil, nil}, {nil, {}}, {{}, nil}, {{"a", "b"}, {"a", "b"}}},
		[][2][]string{{{"a", "b"}, {"a", "c"}}, {{"a"}, {"a", "b"}}, {nil, {""}}},
	)

	// 4b. SliceDiff[E any](elem Diff[E]) over non-comparable structs, length-first short-circuiting,
	//     and ascending index order stopping at the first mismatching index.
	auditDiffDuality(t, "SliceDiff[richDiag]", law.SliceDiff(law.Equaler[richDiag]()),
		[][2][]richDiag{
			{nil, nil},
			{nil, {}},
			{{}, nil},
			{
				{{code: "E1", label: "Auth", tags: []string{"v1"}}},
				{{code: "E1", label: "auth", tags: []string{"v1"}}},
			},
			{
				{{code: "E1", label: "A", tags: nil}, {code: "E2", label: "B", tags: []string{"x", "y"}}},
				{{code: "E1", label: "a", tags: []string{}}, {code: "E2", label: "b", tags: []string{"x", "y"}}},
			},
		},
		[][2][]richDiag{
			{nil, {{code: "E1"}}},
			{{{code: "E1"}}, nil},
			{{{code: "E1"}}, {{code: "E1"}, {code: "E2"}}},
			{{{code: "E1"}, {code: "E2"}}, {{code: "E1"}}},
			{{{code: "E1", label: "A", tags: []string{"x"}}}, {{code: "E1", label: "A", tags: []string{"y"}}}},
			{
				{{code: "E1", label: "A"}, {code: "E2", label: "B"}, {code: "E3", label: "C"}},
				{{code: "E1", label: "A"}, {code: "E9", label: "B"}, {code: "E3", label: "C"}},
			},
			{
				{{code: "E1", label: "A"}, {code: "E2", label: "B"}, {code: "E3", label: "C"}},
				{{code: "E1", label: "A"}, {code: "E2", label: "B"}, {code: "E3", label: "Z"}},
			},
		},
	)

	// SliceDiff MUST NOT invoke elem when len(got) != len(want).
	lenGuardSliceDiff := law.SliceDiff(func(_, _ int) string {
		panic("SliceDiff must never invoke elem on length mismatch")
	})
	for _, mm := range [][2][]int{
		{nil, {1}},
		{{1}, nil},
		{{1, 2}, {1, 2, 3}},
		{{1, 2, 3}, {1, 2}},
	} {
		if msg := lenGuardSliceDiff(mm[0], mm[1]); !strings.Contains(msg, "slice length mismatch:") {
			t.Fatalf("SliceDiff length mismatch (%v, %v) = %q, want 'slice length mismatch:'", mm[0], mm[1], msg)
		}
	}

	// SliceDiff compares elements in ascending index order 0 <= i < len(got) and returns
	// immediately at the first mismatching index without invoking elem on later elements.
	var seenGot []int
	trackingSliceDiff := law.SliceDiff(func(got, want int) string {
		seenGot = append(seenGot, got)
		return law.Equal[int]()(got, want)
	})
	if msg := trackingSliceDiff([]int{10, 20, 30}, []int{10, 20, 30}); msg != "" || !slices.Equal(seenGot, []int{10, 20, 30}) {
		t.Fatalf("SliceDiff equal order msg=%q seen=%v, want [10 20 30]", msg, seenGot)
	}
	seenGot = nil
	if msg := trackingSliceDiff([]int{99, 88, 77}, []int{10, 20, 30}); msg != "index 0 mismatch: got 99, want 10" || !slices.Equal(seenGot, []int{99}) {
		t.Fatalf("SliceDiff index 0 early-stop msg=%q seen=%v, want [99]", msg, seenGot)
	}
	seenGot = nil
	if msg := trackingSliceDiff([]int{10, 88, 77}, []int{10, 20, 30}); msg != "index 1 mismatch: got 88, want 20" || !slices.Equal(seenGot, []int{10, 88}) {
		t.Fatalf("SliceDiff index 1 early-stop msg=%q seen=%v, want [10 88]", msg, seenGot)
	}

	// 5. ErrPresence()
	e1 := errors.New("e1")
	e2 := errors.New("e2")
	auditDiffDuality(t, "ErrPresence", law.ErrPresence(),
		[][2]error{{nil, nil}, {e1, e1}, {e1, e2}},
		[][2]error{{nil, e1}, {e1, nil}},
	)

	// 6. ErrIs(sentinels...): zero-sentinel parity with ErrPresence, wrapped sentinel matching,
	//    and defensive cloning of caller's sentinels slice at construction.
	auditDiffDuality(t, "ErrIs()", law.ErrIs(),
		[][2]error{{nil, nil}, {e1, e2}},
		[][2]error{{nil, e1}, {e1, nil}},
	)

	sentA := errors.New("sentinel-A")
	sentB := errors.New("sentinel-B")
	callerSlice := []error{sentA, sentB}
	errIsAB := law.ErrIs(callerSlice...)
	// Mutating callerSlice after construction MUST NOT affect errIsAB!
	callerSlice[0] = e1
	callerSlice[1] = e2

	wrapA1 := fmt.Errorf("wrap1: %w", sentA)
	wrapA2 := fmt.Errorf("wrap2: %w", sentA)
	wrapB := fmt.Errorf("wrapB: %w", sentB)
	wrapAB := fmt.Errorf("both: %w / %w", sentA, sentB)

	auditDiffDuality(t, "ErrIs(sentA, sentB)", errIsAB,
		[][2]error{
			{nil, nil},
			{wrapA1, wrapA2},
			{wrapAB, fmt.Errorf("again: %w / %w", sentA, sentB)},
		},
		[][2]error{
			{nil, wrapA1},
			{wrapA1, nil},
			{wrapA1, wrapB},
			{wrapA1, e1},
			{wrapAB, wrapA1},
			{e1, e2},
			{e1, e1},
		},
	)
	if msg := errIsAB(e1, e2); !strings.Contains(msg, "unclassified error:") {
		t.Fatalf("ErrIs distinct unclassified (e1, e2) = %q, want 'unclassified error:'", msg)
	}
	if msg := errIsAB(e1, e1); !strings.Contains(msg, "unclassified error:") {
		t.Fatalf("ErrIs identical unclassified (e1, e1) = %q, want 'unclassified error:'", msg)
	}

	// 7. ErrClass(classify): MUST NOT invoke classify(nil) on (nil, nil), (nil, err), or (err, nil)!
	classifyCalls := 0
	errByCode := law.ErrClass(func(err error) int {
		if err == nil {
			panic("classify MUST NOT be invoked with nil error")
		}
		classifyCalls++
		var ce *codedErr
		if errors.As(err, &ce) {
			return ce.code
		}
		return -1
	})
	auditDiffDuality(t, "ErrClass", errByCode,
		[][2]error{
			{nil, nil},
			{&codedErr{code: 404, msg: "not found A"}, &codedErr{code: 404, msg: "not found B"}},
			{e1, e2},
		},
		[][2]error{
			{nil, &codedErr{code: 404, msg: "not found"}},
			{&codedErr{code: 404, msg: "not found"}, nil},
			{&codedErr{code: 404, msg: "not found"}, &codedErr{code: 500, msg: "server err"}},
			{&codedErr{code: 404, msg: "not found"}, e1},
		},
	)
	if classifyCalls == 0 {
		t.Fatalf("ErrClass never invoked classify on non-nil error pairs")
	}

	// 8. Promoted / embedded struct, pointer, and interface Equaler shapes (verifying 1-to-1
	//    panic-free handling of Go's <autogenerated> promoted wrappers, distinct structural
	//    nil depths, and callable embedded pointer-receiver methods):
	auditDiffDuality(t, "Equaler[*derivedFromPtrBox]", law.Equaler[*derivedFromPtrBox](),
		[][2]*derivedFromPtrBox{
			{nil, nil},
			{&derivedFromPtrBox{derivedBaseBox{v: 9}}, &derivedFromPtrBox{derivedBaseBox{v: 9}}},
		},
		[][2]*derivedFromPtrBox{
			{nil, &derivedFromPtrBox{derivedBaseBox{v: 9}}},
			{&derivedFromPtrBox{derivedBaseBox{v: 9}}, nil},
			{&derivedFromPtrBox{derivedBaseBox{v: 9}}, &derivedFromPtrBox{derivedBaseBox{v: 4}}},
		},
	)

	cv3 := concreteInnerVal(3)
	cv4 := concreteInnerVal(4)
	auditDiffDuality(t, "Equaler[concreteOuterPtrStruct]", law.Equaler[concreteOuterPtrStruct](),
		[][2]concreteOuterPtrStruct{
			{{}, {}},
			{{&cv3}, {&cv3}},
		},
		[][2]concreteOuterPtrStruct{
			{{}, {&cv3}},
			{{&cv3}, {}},
			{{&cv3}, {&cv4}},
		},
	)

	iv7 := intNode(7)
	iv8 := intNode(8)
	makeLocalNilA := func() equalerNode {
		type sameNamedLocal struct{ *intNode }
		return (*sameNamedLocal)(nil)
	}
	makeLocalNilB := func() equalerNode {
		type sameNamedLocal struct{ *intNode }
		return (*sameNamedLocal)(nil)
	}
	auditDiffDuality(t, "Equaler[equalerNode]_PromotedShapes", law.Equaler[equalerNode](),
		[][2]equalerNode{
			{makeLocalNilA(), makeLocalNilA()},
			{(*derivedPtrElemNode)(nil), (*derivedPtrElemNode)(nil)},
			{&derivedPtrElemNode{ptrElemNode{v: 5}}, &derivedPtrElemNode{ptrElemNode{v: 5}}},
			{(*overriddenDerivedNode)(nil), (*overriddenDerivedNode)(nil)},
			{&overriddenDerivedNode{ptrElemNode{v: 5}}, &overriddenDerivedNode{ptrElemNode{v: 5}}},
			{structWithPtrToValNode{}, structWithPtrToValNode{}},
			{structWithPtrToValNode{intNode: &iv7}, structWithPtrToValNode{intNode: &iv7}},
			{(*structWithPtrToValNode)(nil), (*structWithPtrToValNode)(nil)},
			{&structWithPtrToValNode{}, &structWithPtrToValNode{}},
			{structWithPtrToPtrNode{}, structWithPtrToPtrNode{}},
			{structWithPtrToPtrNode{}, (*ptrElemNode)(nil)},
			{(*ptrElemNode)(nil), structWithPtrToPtrNode{}},
			{&addrShallowVsDeep{ptrElemNode: ptrElemNode{v: 5}}, &addrShallowVsDeep{ptrElemNode: ptrElemNode{v: 5}}},
			{(*addrShallowVsDeep)(nil), (*addrShallowVsDeep)(nil)},
			{outerPtrToPtrViaAddr{}, outerPtrToPtrViaAddr{}},
			{outerPtrToPtrViaAddr{&derivedPtrElemNode{ptrElemNode{v: 5}}}, outerPtrToPtrViaAddr{&derivedPtrElemNode{ptrElemNode{v: 5}}}},
			{&iv7, &iv7},
			{ptrOnPtrShadowsDeep{ptrElemNode: &ptrElemNode{v: 5}}, ptrOnPtrShadowsDeep{ptrElemNode: &ptrElemNode{v: 5}}},
			{namedBeforeAnonPtr{named: nil, ptrElemNode: &ptrElemNode{v: 5}}, namedBeforeAnonPtr{named: &iv8, ptrElemNode: &ptrElemNode{v: 5}}},
			{namedPtrBeforeAnonVal{named: &ptrElemNode{v: 1}, intNode: &iv7}, namedPtrBeforeAnonVal{named: &ptrElemNode{v: 2}, intNode: &iv7}},
			{namedShadowsAnonDepth2{shallowEmbeddedNode: shallowEmbeddedNode{intNode(3)}}, namedShadowsAnonDepth2{named: &iv8, shallowEmbeddedNode: shallowEmbeddedNode{intNode(3)}}},
			{stringerVsDeepEqual{shallowEmbeddedNode: shallowEmbeddedNode{intNode(3)}}, stringerVsDeepEqual{shallowEmbeddedNode: shallowEmbeddedNode{intNode(3)}}},
			{structWithAnonNonStruct{shallowEmbeddedNode: shallowEmbeddedNode{intNode(3)}}, structWithAnonNonStruct{plainNonStructTag: 9, shallowEmbeddedNode: shallowEmbeddedNode{intNode(3)}}},
			{cyclicPtrRoot{}, cyclicPtrRoot{}},
			{expValDAG{}, expValDAG{}},
			{structWithEmbeddedIface{}, structWithEmbeddedIface{}},
			{structWithEmbeddedIface{equalerNode: (*intNode)(nil)}, structWithEmbeddedIface{equalerNode: (*intNode)(nil)}},
			{structWithEmbeddedIface{equalerNode: (*ptrElemNode)(nil)}, structWithEmbeddedIface{equalerNode: (*ptrElemNode)(nil)}},
			{structWithEmbeddedIface{equalerNode: intNode(7)}, structWithEmbeddedIface{equalerNode: intNode(7)}},
			{outerMultiPtrStruct{}, outerMultiPtrStruct{}},
			{outerMultiPtrStruct{&midPtrValStruct{}}, outerMultiPtrStruct{&midPtrValStruct{}}},
			{outerMultiPtrStruct{&midPtrValStruct{&iv7}}, outerMultiPtrStruct{&midPtrValStruct{&iv7}}},
			{depthDisambigNode{}, depthDisambigNode{}},
		},
		[][2]equalerNode{
			// Distinct runtime types sharing identical .String() names MUST NOT conflate!
			{makeLocalNilA(), makeLocalNilB()},
			// Distinct structural nil depths MUST NOT conflate!
			{(*structWithPtrToValNode)(nil), &structWithPtrToValNode{}},
			{&structWithPtrToValNode{}, (*structWithPtrToValNode)(nil)},
			{(*structWithPtrToValNode)(nil), structWithPtrToValNode{}},
			{outerMultiPtrStruct{}, outerMultiPtrStruct{&midPtrValStruct{}}},
			{outerMultiPtrStruct{&midPtrValStruct{}}, outerMultiPtrStruct{}},
			{structWithEmbeddedIface{}, structWithEmbeddedIface{equalerNode: (*intNode)(nil)}},
			{structWithEmbeddedIface{equalerNode: (*intNode)(nil)}, structWithEmbeddedIface{}},
			{(*derivedPtrElemNode)(nil), &derivedPtrElemNode{ptrElemNode{v: 5}}},
			{&derivedPtrElemNode{ptrElemNode{v: 5}}, (*derivedPtrElemNode)(nil)},
			{(*overriddenDerivedNode)(nil), &overriddenDerivedNode{ptrElemNode{v: 5}}},
			{structWithPtrToValNode{}, structWithPtrToValNode{intNode: &iv7}},
			{structWithPtrToValNode{intNode: &iv7}, structWithPtrToValNode{intNode: &iv8}},
			{structWithPtrToPtrNode{}, &ptrElemNode{v: 5}},
			{&addrShallowVsDeep{ptrElemNode: ptrElemNode{v: 5}}, &addrShallowVsDeep{ptrElemNode: ptrElemNode{v: 9}}},
			{(*addrShallowVsDeep)(nil), &addrShallowVsDeep{ptrElemNode: ptrElemNode{v: 5}}},
			// Untyped nil MUST NOT conflate with non-nil structs holding nil embedded interfaces or nil embedded pointers!
			{nil, structWithEmbeddedIface{}},
			{nil, outerMultiPtrStruct{}},
			{nil, structWithPtrToValNode{}},
			{&iv7, &iv8},
			{ptrOnPtrShadowsDeep{ptrElemNode: &ptrElemNode{v: 5}}, ptrOnPtrShadowsDeep{ptrElemNode: &ptrElemNode{v: 9}}},
			{outerPtrToPtrViaAddr{}, outerPtrToPtrViaAddr{&derivedPtrElemNode{ptrElemNode{v: 5}}}},
			{namedBeforeAnonPtr{named: nil, ptrElemNode: &ptrElemNode{v: 5}}, namedBeforeAnonPtr{named: nil, ptrElemNode: &ptrElemNode{v: 6}}},
			{namedPtrBeforeAnonVal{named: &ptrElemNode{v: 1}}, namedPtrBeforeAnonVal{named: &ptrElemNode{v: 2}}},
			{namedPtrBeforeAnonVal{named: &ptrElemNode{v: 1}}, namedPtrBeforeAnonVal{named: &ptrElemNode{v: 1}, intNode: &iv7}},
			{namedShadowsAnonDepth2{shallowEmbeddedNode: shallowEmbeddedNode{intNode(1)}}, namedShadowsAnonDepth2{shallowEmbeddedNode: shallowEmbeddedNode{intNode(2)}}},
			{stringerVsDeepEqual{shallowEmbeddedNode: shallowEmbeddedNode{intNode(1)}}, stringerVsDeepEqual{shallowEmbeddedNode: shallowEmbeddedNode{intNode(2)}}},
			{structWithAnonNonStruct{shallowEmbeddedNode: shallowEmbeddedNode{intNode(1)}}, structWithAnonNonStruct{shallowEmbeddedNode: shallowEmbeddedNode{intNode(2)}}},
			{cyclicPtrRoot{}, intNode(7)},
			{expValDAG{}, intNode(7)},
			{outerMultiPtrStruct{&midPtrValStruct{&iv7}}, outerMultiPtrStruct{&midPtrValStruct{&iv8}}},
			{depthDisambigNode{shallowEmbeddedNode: shallowEmbeddedNode{intNode(1)}}, depthDisambigNode{shallowEmbeddedNode: shallowEmbeddedNode{intNode(2)}}},
		},
	)

	// 9. Directional (got, want) ordering across all Diff and ErrDiff constructors:
	if msg := law.Equal[int]()(11, 22); msg != "got 11, want 22" {
		t.Fatalf("Equal directional formatting = %q, want %q", msg, "got 11, want 22")
	}
	if d := law.Equaler[prefixText](); d("foobar", "foo") != "" || d("foo", "foobar") != `got "foo", want "foobar"` {
		t.Fatalf("Equaler fast-path directional mismatch: forward=%q reverse=%q", d("foobar", "foo"), d("foo", "foobar"))
	}
	if d := law.Equaler[equalerNode](); d(dirPrefixNode("foobar"), dirPrefixNode("foo")) != "" ||
		!strings.Contains(d(dirPrefixNode("foo"), dirPrefixNode("foobar")), `got "foo", want "foobar"`) {
		t.Fatalf("Equaler guarded-path directional mismatch: forward=%q reverse=%q",
			d(dirPrefixNode("foobar"), dirPrefixNode("foo")), d(dirPrefixNode("foo"), dirPrefixNode("foobar")))
	}
	if msg := law.BytesEqual()([]byte{1}, []byte{2}); !strings.Contains(msg, "got []byte{0x1}, want []byte{0x2}") {
		t.Fatalf("BytesEqual directional formatting = %q", msg)
	}
	if msg := law.SlicesEqual[int]()([]int{1}, []int{2}); !strings.Contains(msg, "got []int{1}, want []int{2}") {
		t.Fatalf("SlicesEqual directional formatting = %q", msg)
	}
	if msg := law.SliceDiff(law.Equal[int]())([]int{1}, []int{2, 3}); !strings.Contains(msg, "got len 1 ([]int{1}), want len 2 ([]int{2, 3})") {
		t.Fatalf("SliceDiff length directional formatting = %q", msg)
	}
	if d := law.SliceDiff(law.Equaler[prefixText]()); d([]prefixText{"foobar"}, []prefixText{"foo"}) != "" ||
		d([]prefixText{"foo"}, []prefixText{"foobar"}) != `index 0 mismatch: got "foo", want "foobar"` {
		t.Fatalf("SliceDiff element directional formatting: forward=%q reverse=%q",
			d([]prefixText{"foobar"}, []prefixText{"foo"}), d([]prefixText{"foo"}, []prefixText{"foobar"}))
	}
	// Verify ErrDiff = Diff[error] type-alias identity allows passing ErrDiff to SliceDiff[error]
	// and assigning Diff[error] directly to ErrDiff.
	errSliceDiff := law.SliceDiff[error](law.ErrIs(sentA))
	if msg := errSliceDiff([]error{nil, wrapA1}, []error{nil, wrapA2}); msg != "" {
		t.Fatalf("SliceDiff[error](ErrIs) unexpected mismatch: %q", msg)
	}
	if msg := errSliceDiff([]error{nil, wrapA1}, []error{nil, e2}); !strings.Contains(msg, "index 1 mismatch:") {
		t.Fatalf("SliceDiff[error](ErrIs) mismatch = %q, want index 1 mismatch", msg)
	}
	var asErrDiff law.ErrDiff = law.Equal[error]()
	if asErrDiff(e1, e1) != "" || asErrDiff(e1, e2) == "" {
		t.Fatalf("ErrDiff = Diff[error] assignment failed")
	}
	if msg := law.ErrPresence()(e1, nil); !strings.Contains(msg, "got e1, want <nil>") {
		t.Fatalf("ErrPresence directional formatting = %q", msg)
	}
	if msg := law.ErrIs(sentA)(wrapA1, e2); !strings.Contains(msg, "got wrap1: sentinel-A (true), want e2 (false)") {
		t.Fatalf("ErrIs directional formatting = %q", msg)
	}
	if msg := errByCode(&codedErr{code: 404, msg: "nf"}, &codedErr{code: 500, msg: "se"}); !strings.Contains(msg, "got 404 (nf), want 500 (se)") {
		t.Fatalf("ErrClass directional formatting = %q", msg)
	}

	// 10. Equaler addressability diamonds, callable got with nil/typed-nil want, uncallable sibling
	//     comparability matrix, and FormatValue pointer-dereferencing diagnostics:
	eqNodeDiff := law.Equaler[equalerNode]()
	auditDiffDuality(t, "Equaler_AddressabilityDiamonds", eqNodeDiff,
		[][2]equalerNode{
			{
				structWithEmbeddedIface{equalerNode: &addrShallowVsDeep{ptrElemNode: ptrElemNode{v: 5}}},
				structWithEmbeddedIface{equalerNode: &addrShallowVsDeep{ptrElemNode: ptrElemNode{v: 5}, structWithPtrToValNode: structWithPtrToValNode{intNode: &iv8}}},
			},
			{(*sharedAddrDiamond)(nil), (*sharedAddrDiamond)(nil)},
			{
				&sharedAddrDiamond{sharedPtrMid: sharedPtrMid{ptrElemNode{v: 5}}},
				&sharedAddrDiamond{
					sharedPtrMid:    sharedPtrMid{ptrElemNode{v: 5}},
					sharedPtrHolder: sharedPtrHolder{&sharedPtrMid{ptrElemNode{v: 999}}},
				},
			},
		},
		[][2]equalerNode{
			{
				structWithEmbeddedIface{equalerNode: &addrShallowVsDeep{ptrElemNode: ptrElemNode{v: 5}}},
				structWithEmbeddedIface{equalerNode: &addrShallowVsDeep{ptrElemNode: ptrElemNode{v: 6}}},
			},
			{
				(*sharedAddrDiamond)(nil),
				&sharedAddrDiamond{sharedPtrMid: sharedPtrMid{ptrElemNode{v: 5}}},
			},
			{
				&sharedAddrDiamond{sharedPtrMid: sharedPtrMid{ptrElemNode{v: 5}}},
				&sharedAddrDiamond{sharedPtrMid: sharedPtrMid{ptrElemNode{v: 6}}},
			},
		},
	)

	var typedNilAccept equalerNode = (*nilAcceptingNode)(nil)
	auditDiffDuality(t, "Equaler_CallableGotWithNilWant", eqNodeDiff,
		[][2]equalerNode{
			{nilAcceptingNode{empty: true}, nil},
			{nilAcceptingNode{empty: true}, typedNilAccept},
			{nilAcceptingNode{empty: true}, nilAcceptingNode{empty: true}},
			{typedNilAccept, (*nilAcceptingNode)(nil)},
		},
		[][2]equalerNode{
			{nilAcceptingNode{empty: false}, nil},
			{nilAcceptingNode{empty: false}, typedNilAccept},
			{nil, nilAcceptingNode{empty: true}},
			{typedNilAccept, nilAcceptingNode{empty: true}},
		},
	)

	auditDiffDuality(t, "Equaler_UncallableSiblingsMatrix", eqNodeDiff,
		[][2]equalerNode{
			{structWithPtrToValNode{pad: 42}, structWithPtrToValNode{pad: 42}},
			{&structWithPtrToValNode{pad: 42}, &structWithPtrToValNode{pad: 42}},
			{deepEmbeddedNode{structWithPtrToValNode{pad: 7}}, deepEmbeddedNode{structWithPtrToValNode{pad: 7}}},
			{
				outerSibPtrStruct{outerTag: "ok", structWithPtrToValNode: &structWithPtrToValNode{pad: 9}},
				outerSibPtrStruct{outerTag: "ok", structWithPtrToValNode: &structWithPtrToValNode{pad: 9}},
			},
			{
				outerSibIfaceStruct{outerID: 5, equalerNode: structWithPtrToValNode{pad: 9}},
				outerSibIfaceStruct{outerID: 5, equalerNode: structWithPtrToValNode{pad: 9}},
			},
			{
				unexportedSibNode{
					secret: 11,
					fixed:  [2]int{1, 2},
					dynArr: [2]any{"a", 3},
					dyn:    nil,
					nested: nestedSibMeta{label: "m", dyn: 99},
				},
				unexportedSibNode{
					secret: 11,
					fixed:  [2]int{1, 2},
					dynArr: [2]any{"a", 3},
					dyn:    nil,
					nested: nestedSibMeta{label: "m", dyn: 99},
				},
			},
		},
		[][2]equalerNode{
			{structWithPtrToValNode{pad: 1}, structWithPtrToValNode{pad: 2}},
			{&structWithPtrToValNode{pad: 1}, &structWithPtrToValNode{pad: 2}},
			{deepEmbeddedNode{structWithPtrToValNode{pad: 1}}, deepEmbeddedNode{structWithPtrToValNode{pad: 2}}},
			{
				outerSibPtrStruct{outerTag: "a", structWithPtrToValNode: &structWithPtrToValNode{pad: 9}},
				outerSibPtrStruct{outerTag: "b", structWithPtrToValNode: &structWithPtrToValNode{pad: 9}},
			},
			{
				outerSibPtrStruct{outerTag: "a", structWithPtrToValNode: &structWithPtrToValNode{pad: 1}},
				outerSibPtrStruct{outerTag: "a", structWithPtrToValNode: &structWithPtrToValNode{pad: 2}},
			},
			{
				outerSibIfaceStruct{outerID: 5, equalerNode: structWithPtrToValNode{pad: 1}},
				outerSibIfaceStruct{outerID: 5, equalerNode: structWithPtrToValNode{pad: 2}},
			},
			{
				outerSibIfaceStruct{outerID: 5, equalerNode: structWithPtrToValNode{pad: 9}},
				outerSibIfaceStruct{outerID: 6, equalerNode: structWithPtrToValNode{pad: 9}},
			},
			{unexportedSibNode{secret: 1}, unexportedSibNode{secret: 2}},
			{unexportedSibNode{fixed: [2]int{1, 2}}, unexportedSibNode{fixed: [2]int{1, 3}}},
			{unexportedSibNode{dynArr: [2]any{1, []int{1}}}, unexportedSibNode{dynArr: [2]any{1, []int{1}}}},
			{unexportedSibNode{dyn: []int{1}}, unexportedSibNode{dyn: 1}},
			{unexportedSibNode{dyn: 1}, unexportedSibNode{dyn: []int{1}}},
			{unexportedSibNode{dyn: [0]zeroLenUncompElem{}}, unexportedSibNode{dyn: [0]zeroLenUncompElem{}}},
			{zeroLenArraySibNode{}, zeroLenArraySibNode{}},
			{sliceSibNode{}, sliceSibNode{}},
			{
				unexportedSibNode{nested: nestedSibMeta{label: "m", dyn: []int{1}}},
				unexportedSibNode{nested: nestedSibMeta{label: "m", dyn: []int{1}}},
			},
		},
	)

	v1, v2 := 101, 202
	for _, diagCase := range []struct {
		name string
		msg  string
		want string
	}{
		{"Equal[*int]", law.Equal[*int]()(&v1, &v2), "&[]int{101}[0]"},
		{"Equaler[*ptrBox]", law.Equaler[*ptrBox]()(&ptrBox{v: 101}, &ptrBox{v: 202}), "&law_test.ptrBox"},
		{"SlicesEqual[*int]", law.SlicesEqual[*int]()([]*int{&v1}, []*int{&v2}), "&[]int{101}[0]"},
		{"SliceDiff[*int]", law.SliceDiff(law.Equal[*int]())([]*int{&v1}, []*int{&v1, &v2}), "&[]int{101}[0]"},
		{"MapsEqual[string,*int]", law.MapsEqual[string, *int]()(map[string]*int{"k": &v1}, map[string]*int{"k": &v2}), "&[]int{101}[0]"},
		{"MapDiff[string,*int]", law.MapDiff[string](law.Equal[*int]())(map[string]*int{"k": &v1}, map[string]*int{"k": &v1, "k2": &v2}), "&[]int{101}[0]"},
		{"ErrClass[*int]", law.ErrClass(func(err error) *int {
			if err.Error() == "e1" {
				return &v1
			}
			return &v2
		})(errors.New("e1"), errors.New("e2")), "&[]int{101}[0]"},
	} {
		if !strings.Contains(diagCase.msg, diagCase.want) || strings.Contains(diagCase.msg, "0x") {
			t.Fatalf("%s diagnostic = %q, want dereferenced %q with zero raw hex addresses",
				diagCase.name, diagCase.msg, diagCase.want)
		}
	}

	// 11. MapsEqual, MapDiff, and ErrTarget models (including NaN keys, 0-alloc equal maps
	//     and 0-alloc ErrPresence/ErrIs() construction, deterministic tie-breaking, and Unwrap() []error):
	auditDiffDuality(t, "MapsEqual[string,int]", law.MapsEqual[string, int](),
		[][2]map[string]int{
			{nil, nil},
			{nil, {}},
			{{}, nil},
			{{"a": 1, "b": 2}, {"b": 2, "a": 1}},
		},
		[][2]map[string]int{
			{nil, {"a": 1}},
			{{"a": 1}, nil},
			{{"a": 1}, {"a": 2}},
			{{"a": 1}, {"b": 1}},
			{{"a": 1}, {"a": 1, "b": 2}},
		},
	)
	nan1 := math.NaN()
	auditDiffDuality(t, "MapsEqual[float64,int]_NaN", law.MapsEqual[float64, int](),
		[][2]map[float64]int{{{1.5: 7}, {1.5: 7}}},
		[][2]map[float64]int{{{nan1: 1}, {nan1: 1}}},
	)

	auditDiffDuality(t, "MapDiff[string,richDiag]", law.MapDiff[string](law.Equaler[richDiag]()),
		[][2]map[string]richDiag{
			{nil, nil},
			{nil, {}},
			{{}, nil},
			{
				{"k1": {code: "E1", label: "Auth", tags: []string{"v1"}}, "k2": {code: "E2", label: "DB"}},
				{"k2": {code: "E2", label: "db"}, "k1": {code: "E1", label: "auth", tags: []string{"v1"}}},
			},
		},
		[][2]map[string]richDiag{
			{nil, {"k1": {code: "E1"}}},
			{{"k1": {code: "E1"}}, nil},
			{{"k1": {code: "E1"}}, {"k2": {code: "E1"}}},
			{{"k1": {code: "E1", tags: []string{"a"}}}, {"k1": {code: "E1", tags: []string{"b"}}}},
		},
	)

	eqMapA := map[string]int{"alpha": 1, "beta": 2, "gamma": 3}
	eqMapB := map[string]int{"gamma": 3, "alpha": 1, "beta": 2}
	intMapDiff := law.MapDiff[string](law.Equal[int]())
	warmCallable := equalerNode(outerMultiPtrStruct{&midPtrValStruct{&iv7}})
	warmUncallable := equalerNode(unexportedSibNode{secret: 11})
	if allocs := testing.AllocsPerRun(50, func() {
		if eqNodeDiff(warmCallable, warmCallable) != "" || eqNodeDiff(warmUncallable, warmUncallable) != "" {
			t.Fatal("warm multi-type Equaler match failed")
		}
		if d := intMapDiff(eqMapA, eqMapB); d != "" {
			t.Fatal(d)
		}
		if law.ErrPresence()(nil, nil) != "" || law.ErrIs()(nil, nil) != "" {
			t.Fatal("ErrPresence/ErrIs() nil match failed")
		}
	}); allocs != 0 {
		t.Fatalf("warm multi-type Equaler / MapDiff equal / zero-sentinel ErrIs allocated %.1f objects/op, want 0", allocs)
	}

	neverElemMapDiff := law.MapDiff[string](func(_, _ int) string {
		panic("MapDiff must not invoke elem on length mismatch or missing key")
	})
	if msg := neverElemMapDiff(map[string]int{"a": 1}, map[string]int{"a": 1, "b": 2}); !strings.Contains(msg, "map length mismatch:") {
		t.Fatalf("MapDiff length mismatch = %q, want 'map length mismatch:'", msg)
	}
	if msg := neverElemMapDiff(map[string]int{"a": 1}, map[string]int{"b": 1}); msg != `key "a" missing in want (got 1)` {
		t.Fatalf("MapDiff missing key = %q", msg)
	}

	nanA := math.Float64frombits(0x7ff8000000000001)
	nanB := math.Float64frombits(0x7ff8000000000002)
	neverElemFloatMapDiff := law.MapDiff[float64](func(_, _ int) string {
		panic("MapDiff must not invoke elem on NaN key lookup miss")
	})
	for range 16 {
		if msg := neverElemFloatMapDiff(map[float64]int{nanA: 10, nanB: 20}, map[float64]int{nanA: 10, nanB: 20}); msg != "key math.NaN() missing in want (got 10)" {
			t.Fatalf("MapDiff NaN tie-breaking = %q, want exact %q", msg, "key math.NaN() missing in want (got 10)")
		}
	}

	pruneElemCalls := 0
	pruningMapDiff := law.MapDiff[string](func(got, want int) string {
		pruneElemCalls++
		return law.Equal[int]()(got, want)
	})
	for range 32 {
		gotPrune := map[string]int{"a": 1, "m": 2, "z": 3}
		wantPrune := map[string]int{"a": 10, "m": 20, "z": 30}
		if d := pruningMapDiff(gotPrune, wantPrune); d != `key "a" mismatch: got 1, want 10` {
			t.Fatalf("MapDiff pruned result = %q, want key \"a\"", d)
		}
	}
	if pruneElemCalls >= 32*3 {
		t.Fatalf("MapDiff failed to prune elem calls on keys strictly greater than bestKey: calls=%d", pruneElemCalls)
	}

	dirMapDiff := law.MapDiff[string](law.Equaler[prefixText]())
	if d := dirMapDiff(map[string]prefixText{"k": "foobar"}, map[string]prefixText{"k": "foo"}); d != "" {
		t.Fatalf("MapDiff directional forward unexpected mismatch: %q", d)
	}
	if d := dirMapDiff(map[string]prefixText{"k": "foo"}, map[string]prefixText{"k": "foobar"}); d != `key "k" mismatch: got "foo", want "foobar"` {
		t.Fatalf("MapDiff directional reverse = %q", d)
	}

	for range 32 {
		gotM := map[string]int{"zeta": 9, "mu": 5, "alpha": 1, "delta": 4}
		wantM := map[string]int{"zeta": 90, "mu": 50, "alpha": 10, "omega": 40}
		if d := intMapDiff(gotM, wantM); d != `key "alpha" mismatch: got 1, want 10` {
			t.Fatalf("MapDiff multi-key tie-break = %q, want key \"alpha\"", d)
		}
	}
	ptrMapDiff := law.MapDiff[*identFormatKey](law.Equal[int]())
	for range 32 {
		k1 := &identFormatKey{id: 7}
		k2 := &identFormatKey{id: 7}
		gotPtrM := map[*identFormatKey]int{k1: 20, k2: 10}
		wantPtrM := map[*identFormatKey]int{k1: 99, k2: 99}
		wantDiag := "key &law_test.identFormatKey{id: 7} mismatch: got 10, want 99"
		if d := ptrMapDiff(gotPtrM, wantPtrM); d != wantDiag {
			t.Fatalf("MapDiff identical-key-format diag tie-break = %q, want %q", d, wantDiag)
		}
	}

	sentTgtC := errors.New("target-C")
	wrapA := fmt.Errorf("wrapA: %w", sentA)
	wrapJoinAB := fmt.Errorf("wrapAB: %w + %w", sentA, sentB)
	wrapJoinABC := fmt.Errorf("wrapABC: %w + %w + %w", sentA, sentB, sentTgtC)
	et := law.ErrTarget()
	auditDiffDuality(t, "ErrTarget", et,
		[][2]error{
			{nil, nil},
			{sentA, sentA},
			{wrapA, sentA},
			{wrapJoinAB, sentA},
			{wrapJoinAB, errors.Join(sentA, sentB)},
			{wrapJoinABC, errors.Join(sentA, errors.Join(sentB, sentTgtC))},
			{&panicOnNilIsErr{cause: sentA}, &multiUnwrapErr{msg: "mixed-nil", errs: []error{nil, sentA, nil}}},
			{&customIsMultiErr{tag: "same", errs: []error{sentB}}, &customIsMultiErr{tag: "same", errs: []error{sentA}}},
		},
		[][2]error{
			{nil, sentA},
			{sentA, nil},
			{sentA, sentB},
			{sentA, wrapJoinAB},
			{wrapA, errors.Join(sentA, sentB)},
			{wrapJoinAB, errors.Join(sentA, errors.Join(sentB, sentTgtC))},
			{sentA, &multiUnwrapErr{msg: "empty", errs: nil}},
			{sentA, &multiUnwrapErr{msg: "empty-slice", errs: []error{}}},
			{&panicOnNilIsErr{cause: sentA}, &multiUnwrapErr{msg: "all-nil", errs: []error{nil, nil}}},
			{wrapA, &customIsMultiErr{tag: "unmatched", errs: []error{sentA}}},
		},
	)
	if msg := et(wrapA, errors.Join(sentA, sentB)); !strings.Contains(msg, "does not match target sentinel-B") {
		t.Fatalf("ErrTarget partial conjunction miss = %q, want missed sentinel-B", msg)
	}

	// 12. ErrAs[E error](diff Diff[E]) across pointer structured errors, value-struct errors,
	//     and interface error targets (including fail-closed non-matching and typed-nil targets).
	coordDiff := testCoordErrDiff()
	cA := &testCoordErr{Kind: "range", Path: "/api/v1", Offset: 12}
	cACopy := &testCoordErr{Kind: "range", Path: "/api/v1", Offset: 12}
	cWrap := fmt.Errorf("request failed: %w", &testCoordErr{Kind: "range", Path: "/api/v1", Offset: 12})
	cJoin := errors.Join(e1, &testCoordErr{Kind: "range", Path: "/api/v1", Offset: 12})
	cKindMis := &testCoordErr{Kind: "syntax", Path: "/api/v1", Offset: 12}
	cPathMis := &testCoordErr{Kind: "range", Path: "/api/v2", Offset: 12}
	cOffMis := &testCoordErr{Kind: "range", Path: "/api/v1", Offset: 99}
	var typedNilCoord error = (*testCoordErr)(nil)
	wrappedTypedNilCoord := silentTypedNilWrapErr{cause: typedNilCoord}

	auditDiffDuality(t, "ErrAs[*testCoordErr]", coordDiff,
		[][2]error{
			{nil, nil},
			{cA, cACopy},
			{cWrap, cA},
			{cA, cWrap},
			{cJoin, cA},
		},
		[][2]error{
			{nil, cA},
			{cA, nil},
			{cA, cKindMis},
			{cA, cPathMis},
			{cA, cOffMis},
			{e1, cA},
			{cA, e1},
			{e1, e2},
			{e1, e1},
			{typedNilCoord, cA},
			{cA, typedNilCoord},
			{typedNilCoord, typedNilCoord},
			{wrappedTypedNilCoord, cA},
			{cA, wrappedTypedNilCoord},
		},
	)
	for _, diagTC := range []struct {
		name      string
		got, want error
		wantSub   string
	}{
		{"nil-vs-non-nil", nil, cA, "error presence mismatch:"},
		{"non-nil-vs-nil", cA, nil, "error presence mismatch:"},
		{"want-non-matching", cA, e1, "want *errors.errorString (e1) does not match target type"},
		{"both-non-matching", e2, e1, "want *errors.errorString (e1) does not match target type"},
		{"got-non-matching", e1, cA, "got *errors.errorString (e1) does not match target type"},
		{"want-typed-nil", cA, typedNilCoord, "nil target: want *law_test.testCoordErr resolved to nil *law_test.testCoordErr"},
		{"both-typed-nil", typedNilCoord, typedNilCoord, "nil target: want *law_test.testCoordErr resolved to nil *law_test.testCoordErr"},
		{"got-typed-nil", typedNilCoord, cA, "nil target: got *law_test.testCoordErr resolved to nil *law_test.testCoordErr"},
		{"got-wrapped-typed-nil", wrappedTypedNilCoord, cA, "nil target: got law_test.silentTypedNilWrapErr resolved to nil *law_test.testCoordErr"},
	} {
		if msg := coordDiff(diagTC.got, diagTC.want); !strings.Contains(msg, diagTC.wantSub) {
			t.Fatalf("ErrAs[*testCoordErr] %s = %q, want substring %q", diagTC.name, msg, diagTC.wantSub)
		}
	}

	valErrDiff := law.ErrAs(law.Equal[valCoordErr]())
	vA := valCoordErr{Code: "E_SPAN", Span: [2]int{4, 18}}
	vWrap := fmt.Errorf("parse: %w", vA)
	vMis := valCoordErr{Code: "E_SPAN", Span: [2]int{4, 19}}
	auditDiffDuality(t, "ErrAs[valCoordErr]", valErrDiff,
		[][2]error{
			{nil, nil},
			{vA, vA},
			{vWrap, vA},
			{vA, vWrap},
			{valCoordErr{}, valCoordErr{}},
		},
		[][2]error{
			{nil, vA},
			{vA, nil},
			{vA, vMis},
			{e1, vA},
			{vA, e1},
			{e1, valCoordErr{}},
			{valCoordErr{}, e1},
			{e1, e1},
		},
	)

	// Precomputed canBeNil == false on value-struct E performs zero isNilErrorTarget boxing
	// or reflection on comparison (allocating strictly the 2 target boxes for errors.As).
	boxedValGot := error(vA)
	boxedValWant := error(vA)
	if allocs := testing.AllocsPerRun(50, func() {
		if d := valErrDiff(boxedValGot, boxedValWant); d != "" {
			t.Fatal(d)
		}
	}); allocs != 2 {
		t.Fatalf("ErrAs[valCoordErr] allocs = %.1f, want exact 2 (zero extra interface boxing or reflection)", allocs)
	}

	dirValErrDiff := law.ErrAs(func(got, want valCoordErr) string {
		if strings.HasPrefix(got.Code, want.Code) && got.Span == want.Span {
			return ""
		}
		return fmt.Sprintf("got %v, want prefix %v", got, want)
	})
	if d := dirValErrDiff(valCoordErr{Code: "E_SYNTAX_EOF", Span: [2]int{1, 2}}, valCoordErr{Code: "E_SYNTAX", Span: [2]int{1, 2}}); d != "" {
		t.Fatalf("ErrAs directional forward unexpected mismatch: %q", d)
	}
	if d := dirValErrDiff(valCoordErr{Code: "E_SYNTAX", Span: [2]int{1, 2}}, valCoordErr{Code: "E_SYNTAX_EOF", Span: [2]int{1, 2}}); d == "" {
		t.Fatalf("ErrAs directional reverse silently matched")
	}

	ifaceErrDiff := law.ErrAs(func(got, want codedTargetErr) string {
		if got == nil || want == nil {
			panic("ErrAs must never invoke diff with nil interface target")
		}
		return law.Equal[int]()(got.code(), want.code())
	})
	var typedNilCodedPtr error = (*ptrCodedTargetErr)(nil)
	wrappedTypedNilCodedPtr := silentTypedNilWrapErr{cause: typedNilCodedPtr}
	auditDiffDuality(t, "ErrAs[codedTargetErr]", ifaceErrDiff,
		[][2]error{
			{nil, nil},
			{&ptrCodedTargetErr{c: 404, msg: "not found a"}, &ptrCodedTargetErr{c: 404, msg: "not found b"}},
			{valCodedTargetErr{c: 404, msg: "val a"}, &ptrCodedTargetErr{c: 404, msg: "ptr b"}},
			{fmt.Errorf("wrap: %w", valCodedTargetErr{c: 201, msg: "created"}), valCodedTargetErr{c: 201, msg: "want"}},
		},
		[][2]error{
			{nil, valCodedTargetErr{c: 200}},
			{valCodedTargetErr{c: 200}, nil},
			{&ptrCodedTargetErr{c: 404, msg: "nf"}, &ptrCodedTargetErr{c: 500, msg: "se"}},
			{valCodedTargetErr{c: 400, msg: "bad"}, valCodedTargetErr{c: 403, msg: "forbid"}},
			{e1, valCodedTargetErr{c: 200}},
			{valCodedTargetErr{c: 200}, e1},
			{e1, e1},
			{typedNilCodedPtr, valCodedTargetErr{c: 200}},
			{valCodedTargetErr{c: 200}, typedNilCodedPtr},
			{typedNilCodedPtr, typedNilCodedPtr},
			{wrappedTypedNilCodedPtr, valCodedTargetErr{c: 200}},
			{valCodedTargetErr{c: 200}, wrappedTypedNilCodedPtr},
			{nilTargetAsErr{}, valCodedTargetErr{c: 200}},
			{valCodedTargetErr{c: 200}, nilTargetAsErr{}},
			{nilTargetAsErr{}, nilTargetAsErr{}},
			{error(chanTargetErr(nil)), valCodedTargetErr{c: 701}},
			{error(funcTargetErr(nil)), valCodedTargetErr{c: 702}},
			{error(mapTargetErr(nil)), valCodedTargetErr{c: 703}},
			{error(sliceTargetErr(nil)), valCodedTargetErr{c: 704}},
		},
	)

	// Verify all remaining nilable error kinds (Chan, Func, Map, Slice) fail closed on typed-nil E.
	chErrA := make(chanTargetErr)
	auditDiffDuality(t, "ErrAs[chanTargetErr]", law.ErrAs(func(got, want chanTargetErr) string {
		if got == nil || want == nil {
			panic("ErrAs[chanTargetErr] leaked nil chan")
		}
		return law.Equal[chanTargetErr]()(got, want)
	}),
		[][2]error{{nil, nil}, {chErrA, chErrA}},
		[][2]error{{error(chanTargetErr(nil)), chErrA}, {chErrA, error(chanTargetErr(nil))}},
	)
	fnErrA := funcTargetErr(func() string { return "a" })
	auditDiffDuality(t, "ErrAs[funcTargetErr]", law.ErrAs(func(got, want funcTargetErr) string {
		if got == nil || want == nil {
			panic("ErrAs[funcTargetErr] leaked nil func")
		}
		return law.Equal[string]()(got(), want())
	}),
		[][2]error{{nil, nil}, {fnErrA, fnErrA}},
		[][2]error{{error(funcTargetErr(nil)), fnErrA}, {fnErrA, error(funcTargetErr(nil))}},
	)
	mpErrA := mapTargetErr{"k": "v"}
	auditDiffDuality(t, "ErrAs[mapTargetErr]", law.ErrAs(func(got, want mapTargetErr) string {
		if got == nil || want == nil {
			panic("ErrAs[mapTargetErr] leaked nil map")
		}
		return law.MapsEqual[string, string]()(got, want)
	}),
		[][2]error{{nil, nil}, {mpErrA, mapTargetErr{"k": "v"}}},
		[][2]error{{error(mapTargetErr(nil)), mpErrA}, {mpErrA, error(mapTargetErr(nil))}},
	)
	slErrA := sliceTargetErr{"x"}
	auditDiffDuality(t, "ErrAs[sliceTargetErr]", law.ErrAs(func(got, want sliceTargetErr) string {
		if got == nil || want == nil {
			panic("ErrAs[sliceTargetErr] leaked nil slice")
		}
		return law.SlicesEqual[string]()(got, want)
	}),
		[][2]error{{nil, nil}, {slErrA, sliceTargetErr{"x"}}},
		[][2]error{{error(sliceTargetErr(nil)), slErrA}, {slErrA, error(sliceTargetErr(nil))}},
	)

	// 13. AllDiff[V any](diffs ...Diff[V]) composition, len == 1 pass-through, defensive slice
	//     cloning, ascending short-circuiting, directional slot order, and ErrDiff composition.
	singleCalls := 0
	singleBase := law.Diff[int](func(got, want int) string {
		singleCalls++
		return law.Equal[int]()(got, want)
	})
	oneElemSlice := []law.Diff[int]{singleBase}
	unwrappedSingle := law.AllDiff(oneElemSlice...)
	if gotPtr, wantPtr := reflect.ValueOf(unwrappedSingle).Pointer(), reflect.ValueOf(singleBase).Pointer(); gotPtr != wantPtr {
		t.Fatalf("AllDiff(len==1) closure pointer = %#x, want direct pass-through %#x", gotPtr, wantPtr)
	}
	if allocs := testing.AllocsPerRun(100, func() {
		_ = law.AllDiff(oneElemSlice...)
	}); allocs != 0 {
		t.Fatalf("AllDiff(len==1) allocs = %.1f, want exact 0", allocs)
	}
	oneElemSlice[0] = nil
	if unwrappedSingle(5, 5) != "" || unwrappedSingle(5, 6) == "" || singleCalls != 2 {
		t.Fatalf("AllDiff(len==1) pass-through mismatch: calls=%d", singleCalls)
	}

	var callOrder []int
	d0 := law.Diff[richDiag](func(got, want richDiag) string {
		callOrder = append(callOrder, 0)
		if got.code != want.code {
			return fmt.Sprintf("code: got %q, want %q", got.code, want.code)
		}
		return ""
	})
	d1 := law.Diff[richDiag](func(got, want richDiag) string {
		callOrder = append(callOrder, 1)
		if !got.label.Equal(want.label) {
			return fmt.Sprintf("label: got %q, want %q", got.label, want.label)
		}
		return ""
	})
	d2 := law.Diff[richDiag](func(got, want richDiag) string {
		callOrder = append(callOrder, 2)
		return law.SlicesEqual[string]()(got.tags, want.tags)
	})
	rawDiffSlice := []law.Diff[richDiag]{d0, d1, d2}
	composedRich := law.AllDiff(rawDiffSlice...)
	rawDiffSlice[0] = func(_, _ richDiag) string { return "mutated-after-ctor" }
	rawDiffSlice[1] = nil
	rawDiffSlice[2] = nil

	auditDiffDuality(t, "AllDiff[richDiag]", composedRich,
		[][2]richDiag{
			{
				{code: "E1", label: "Auth", tags: []string{"v1"}},
				{code: "E1", label: "auth", tags: []string{"v1"}},
			},
		},
		[][2]richDiag{
			{
				{code: "E1", label: "Auth", tags: []string{"v1"}},
				{code: "E2", label: "Auth", tags: []string{"v1"}},
			},
			{
				{code: "E1", label: "Auth", tags: []string{"v1"}},
				{code: "E1", label: "DB", tags: []string{"v1"}},
			},
			{
				{code: "E1", label: "Auth", tags: []string{"v1"}},
				{code: "E1", label: "auth", tags: []string{"v2"}},
			},
		},
	)

	callOrder = nil
	if msg := composedRich(
		richDiag{code: "BAD", label: "wrong", tags: []string{"x"}},
		richDiag{code: "OK", label: "ok", tags: []string{"y"}},
	); msg != `code: got "BAD", want "OK"` || !slices.Equal(callOrder, []int{0}) {
		t.Fatalf("AllDiff d0 short-circuit msg=%q calls=%v, want [0]", msg, callOrder)
	}
	callOrder = nil
	if msg := composedRich(
		richDiag{code: "OK", label: "wrong", tags: []string{"x"}},
		richDiag{code: "OK", label: "ok", tags: []string{"y"}},
	); msg != `label: got "wrong", want "ok"` || !slices.Equal(callOrder, []int{0, 1}) {
		t.Fatalf("AllDiff d1 short-circuit msg=%q calls=%v, want [0 1]", msg, callOrder)
	}
	callOrder = nil
	if msg := composedRich(
		richDiag{code: "OK", label: "OK", tags: []string{"x"}},
		richDiag{code: "OK", label: "ok", tags: []string{"x"}},
	); msg != "" || !slices.Equal(callOrder, []int{0, 1, 2}) {
		t.Fatalf("AllDiff full pass msg=%q calls=%v, want [0 1 2]", msg, callOrder)
	}

	// Short-circuiting never invokes later panicking Diff elements after an earlier mismatch,
	// and preserves (got, want) directional argument order across all elements.
	shortCircuitGuard := law.AllDiff(
		law.Equaler[prefixText](),
		func(got, want prefixText) string {
			if len(got) > len(want)+3 {
				return "too-long"
			}
			return ""
		},
		func(_, _ prefixText) string {
			panic("unreachable after earlier mismatch")
		},
	)
	if msg := shortCircuitGuard("bar", "foo"); msg == "" {
		t.Fatalf("AllDiff directional prefix mismatch unexpectedly passed")
	}
	if msg := shortCircuitGuard("foobar_extra", "foo"); msg != "too-long" {
		t.Fatalf("AllDiff second directional check = %q, want too-long", msg)
	}

	composedErrDiff := law.AllDiff(law.ErrIs(sentA, sentB), coordDiff)
	auditDiffDuality(t, "AllDiff[error]", composedErrDiff,
		[][2]error{
			{nil, nil},
			{errors.Join(sentA, cA), errors.Join(sentA, cACopy)},
		},
		[][2]error{
			{nil, errors.Join(sentA, cA)},
			{errors.Join(sentB, cA), errors.Join(sentA, cA)},
			{errors.Join(sentA, cOffMis), errors.Join(sentA, cA)},
		},
	)

	// 14. TargetAs[E error](want E, diff Diff[E]) composed with ErrTarget():
	//     Error() and GoString() / FormatValue projection (including cyclic want struct pointers),
	//     Unwrap() / errors.Is / errors.As / self-matching ErrTarget()(desc, desc),
	//     root and recursive errors.Join matching, multiple TargetAs children,
	//     wildcard got.Is immunity, typed-nil got fail-closed guard, and exact diff diagnostic propagation.
	ptrCoordInnerDiff := func(got, want *testCoordErr) string {
		if got == nil || want == nil {
			panic("TargetAs must never invoke diff with nil pointer")
		}
		if got.Kind != want.Kind {
			return fmt.Sprintf("Kind mismatch: got %q, want %q", got.Kind, want.Kind)
		}
		if got.Path != want.Path {
			return fmt.Sprintf("Path mismatch: got %q, want %q", got.Path, want.Path)
		}
		if got.Offset != want.Offset {
			return fmt.Sprintf("Offset mismatch: got %d, want %d", got.Offset, want.Offset)
		}
		return ""
	}
	codedIfaceInnerDiff := func(got, want codedTargetErr) string {
		if got == nil || want == nil {
			panic("TargetAs must never invoke diff with nil interface")
		}
		return law.Equal[int]()(got.code(), want.code())
	}

	tgtPtrDesc := law.TargetAs(cA, ptrCoordInnerDiff)
	if gotStr, wantStr := tgtPtrDesc.Error(), "TargetAs[*law_test.testCoordErr](range: /api/v1:12)"; gotStr != wantStr {
		t.Fatalf("TargetAs[*testCoordErr].Error() = %q, want %q", gotStr, wantStr)
	}
	tgtValDesc := law.TargetAs(vA, law.Equal[valCoordErr]())
	if gotStr, wantStr := tgtValDesc.Error(), "TargetAs[law_test.valCoordErr](E_SPAN[4:18])"; gotStr != wantStr {
		t.Fatalf("TargetAs[valCoordErr].Error() = %q, want %q", gotStr, wantStr)
	}

	tgtCodedDesc := law.TargetAs[codedTargetErr](valCodedTargetErr{c: 404, msg: "want"}, codedIfaceInnerDiff)

	// Verify Unwrap(), errors.Is, and errors.As on TargetAs descriptors directly and inside errors.Join.
	if gotUnwrap := errors.Unwrap(tgtPtrDesc); gotUnwrap != error(cA) {
		t.Fatalf("errors.Unwrap(tgtPtrDesc) = %v, want cA (%v)", gotUnwrap, cA)
	}
	if gotUnwrap := errors.Unwrap(tgtValDesc); gotUnwrap != error(vA) {
		t.Fatalf("errors.Unwrap(tgtValDesc) = %v, want vA (%v)", gotUnwrap, vA)
	}
	cycSentWrap := &cyclicTargetErr{Tag: "wrapped-sentinel", Next: sentA}
	cycTagDiff := func(got, want *cyclicTargetErr) string {
		return law.Equal[string]()(got.Tag, want.Tag)
	}
	tgtWrapDesc := law.TargetAs(cycSentWrap, cycTagDiff)
	if errors.Unwrap(tgtWrapDesc) != error(cycSentWrap) {
		t.Fatalf("errors.Unwrap(tgtWrapDesc) did not return want target")
	}
	if !errors.Is(tgtWrapDesc, cycSentWrap) || !errors.Is(tgtWrapDesc, sentA) || errors.Is(tgtWrapDesc, sentB) {
		t.Fatalf("errors.Is on TargetAs mismatch: self=%t sentA=%t sentB=%t",
			errors.Is(tgtWrapDesc, cycSentWrap), errors.Is(tgtWrapDesc, sentA), errors.Is(tgtWrapDesc, sentB))
	}
	if !errors.Is(errors.Join(sentB, tgtWrapDesc), sentA) {
		t.Fatalf("errors.Is failed to unwrap TargetAs inside errors.Join")
	}
	var asPtrCoord *testCoordErr
	if !errors.As(tgtPtrDesc, &asPtrCoord) || asPtrCoord != cA {
		t.Fatalf("errors.As(tgtPtrDesc) = %v, want cA", asPtrCoord)
	}
	var asJoinedCoord *testCoordErr
	if !errors.As(errors.Join(sentB, tgtPtrDesc), &asJoinedCoord) || asJoinedCoord != cA {
		t.Fatalf("errors.As(Join(sentB, tgtPtrDesc)) = %v, want cA", asJoinedCoord)
	}
	var asValCoord valCoordErr
	if !errors.As(tgtValDesc, &asValCoord) || asValCoord != vA {
		t.Fatalf("errors.As(tgtValDesc) = %+v, want %+v", asValCoord, vA)
	}
	// TargetAs on value-struct E performs zero extra interface boxing or heap
	// allocation on ErrTarget comparison (allocating strictly the single target
	// box for errors.As).
	if allocs := testing.AllocsPerRun(100, func() {
		if d := et(boxedValGot, tgtValDesc); d != "" {
			t.Fatal(d)
		}
	}); allocs != 1 {
		t.Fatalf("ErrTarget(TargetAs[valCoordErr]) allocs = %.1f, want exact 1 (zero extra interface boxing or reflection)", allocs)
	}

	// Verify GoString() and assay.FormatValue(TargetAs(...)) across acyclic, joined, self-cyclic,
	// and mutually cyclic descriptors with zero internal struct or reflection-type leakage.
	selfCyclicWant := &cyclicTargetErr{Tag: "self-loop"}
	selfCyclicWant.Next = selfCyclicWant
	tgtSelfCyclicDesc := law.TargetAs(selfCyclicWant, cycTagDiff)

	mutualCyclicWant := &cyclicTargetErr{Tag: "mutual-loop"}
	tgtMutualCyclicDesc := law.TargetAs(mutualCyclicWant, cycTagDiff)
	mutualCyclicWant.Next = tgtMutualCyclicDesc

	for _, fmtTC := range []struct {
		name      string
		val       any
		wantFmt   string
		wantGoStr string
	}{
		{
			name:      "pointer-target",
			val:       tgtPtrDesc,
			wantFmt:   `TargetAs[*law_test.testCoordErr](&law_test.testCoordErr{Kind: "range", Path: "/api/v1", Offset: 12})`,
			wantGoStr: `TargetAs[*law_test.testCoordErr](&law_test.testCoordErr{Kind: "range", Path: "/api/v1", Offset: 12})`,
		},
		{
			name:      "value-target",
			val:       tgtValDesc,
			wantFmt:   `TargetAs[law_test.valCoordErr](law_test.valCoordErr{Code: "E_SPAN", Span: [2]int{4, 18}})`,
			wantGoStr: `TargetAs[law_test.valCoordErr](law_test.valCoordErr{Code: "E_SPAN", Span: [2]int{4, 18}})`,
		},
		{
			name:      "interface-target",
			val:       tgtCodedDesc,
			wantFmt:   `TargetAs[law_test.codedTargetErr](law_test.valCodedTargetErr{c: 404, msg: "want"})`,
			wantGoStr: `TargetAs[law_test.codedTargetErr](law_test.valCodedTargetErr{c: 404, msg: "want"})`,
		},
		{
			name:      "self-cyclic-want-pointer",
			val:       tgtSelfCyclicDesc,
			wantFmt:   `TargetAs[*law_test.cyclicTargetErr](&law_test.cyclicTargetErr{Tag: "self-loop", Next: <cycle>})`,
			wantGoStr: `TargetAs[*law_test.cyclicTargetErr](&law_test.cyclicTargetErr{Tag: "self-loop", Next: <cycle>})`,
		},
		{
			name:      "mutual-cyclic-want-through-targetas",
			val:       tgtMutualCyclicDesc,
			wantFmt:   `TargetAs[*law_test.cyclicTargetErr](&law_test.cyclicTargetErr{Tag: "mutual-loop", Next: <cycle>})`,
			wantGoStr: `TargetAs[*law_test.cyclicTargetErr](&law_test.cyclicTargetErr{Tag: "mutual-loop", Next: TargetAs[*law_test.cyclicTargetErr](<cycle>)})`,
		},
	} {
		gotFmt := assay.FormatValue(fmtTC.val)
		if gotFmt != fmtTC.wantFmt {
			t.Fatalf("FormatValue(%s) = %q, want %q", fmtTC.name, gotFmt, fmtTC.wantFmt)
		}
		gotGoStr := fmt.Sprintf("%#v", fmtTC.val)
		if gotGoStr != fmtTC.wantGoStr {
			t.Fatalf("GoString(%s) = %q, want %q", fmtTC.name, gotGoStr, fmtTC.wantGoStr)
		}
		for _, leaked := range []string{"targetAsError", "reflect.rtype", "abi.Type"} {
			if strings.Contains(gotFmt, leaked) || strings.Contains(gotGoStr, leaked) {
				t.Fatalf("FormatValue/GoString(%s) leaked internal representation %q in fmt=%q goStr=%q",
					fmtTC.name, leaked, gotFmt, gotGoStr)
			}
		}
	}
	gotJoinedFmt := assay.FormatValue(errors.Join(sentA, tgtPtrDesc))
	for _, leaked := range []string{"reflect.rtype", "abi.Type"} {
		if strings.Contains(gotJoinedFmt, leaked) {
			t.Fatalf("FormatValue(Join(sentA, tgtPtrDesc)) leaked runtime reflection type %q in %q", leaked, gotJoinedFmt)
		}
	}

	bothStructGot := errors.Join(sentA, cWrap, vWrap)
	auditDiffDuality(t, "ErrTarget_WithTargetAs", et,
		[][2]error{
			{cA, tgtPtrDesc},
			{tgtPtrDesc, tgtPtrDesc},
			{tgtValDesc, tgtValDesc},
			{tgtCodedDesc, tgtCodedDesc},
			{tgtWrapDesc, sentA},
			{errors.Join(sentA, tgtPtrDesc), errors.Join(sentA, tgtPtrDesc)},
			{cWrap, tgtPtrDesc},
			{cJoin, tgtPtrDesc},
			{errors.Join(sentA, cWrap), errors.Join(sentA, tgtPtrDesc)},
			{errors.Join(sentA, sentB, cWrap), errors.Join(sentA, errors.Join(sentB, tgtPtrDesc))},
			{cWrap, &multiUnwrapErr{msg: "nil-padded", errs: []error{nil, tgtPtrDesc, nil}}},
			{vWrap, tgtValDesc},
			{&ptrCodedTargetErr{c: 404, msg: "ptr"}, tgtCodedDesc},
			{valCodedTargetErr{c: 404, msg: "val"}, tgtCodedDesc},
			{bothStructGot, errors.Join(sentA, tgtPtrDesc, tgtValDesc)},
			{chErrA, law.TargetAs(chErrA, law.Equal[chanTargetErr]())},
			{fnErrA, law.TargetAs(fnErrA, func(g, w funcTargetErr) string { return law.Equal[string]()(g(), w()) })},
			{mpErrA, law.TargetAs(mapTargetErr{"k": "v"}, func(g, w mapTargetErr) string { return law.MapsEqual[string, string]()(g, w) })},
			{slErrA, law.TargetAs(sliceTargetErr{"x"}, func(g, w sliceTargetErr) string { return law.SlicesEqual[string]()(g, w) })},
		},
		[][2]error{
			{nil, tgtPtrDesc},
			{tgtPtrDesc, nil},
			{sentA, tgtPtrDesc},
			{law.TargetAs(cOffMis, ptrCoordInnerDiff), tgtPtrDesc},
			{cKindMis, tgtPtrDesc},
			{cPathMis, tgtPtrDesc},
			{cOffMis, tgtPtrDesc},
			{cWrap, errors.Join(sentA, tgtPtrDesc)},
			{sentA, errors.Join(sentA, tgtPtrDesc)},
			{errors.Join(sentA, cOffMis), errors.Join(sentA, tgtPtrDesc)},
			{bothStructGot, errors.Join(sentA, tgtPtrDesc, law.TargetAs(vMis, law.Equal[valCoordErr]()))},
			{wildcardIsErr{cause: sentA}, tgtPtrDesc},
			{wildcardIsErr{cause: sentA}, errors.Join(sentA, tgtPtrDesc)},
			{wildcardIsErr{cause: sentA}, errors.Join(sentA, errors.Join(sentB, tgtPtrDesc))},
			{typedNilCoord, tgtPtrDesc},
			{wrappedTypedNilCoord, tgtPtrDesc},
			{errors.Join(sentA, typedNilCoord), errors.Join(sentA, tgtPtrDesc)},
			{typedNilCodedPtr, tgtCodedDesc},
			{wrappedTypedNilCodedPtr, tgtCodedDesc},
			{nilTargetAsErr{}, tgtCodedDesc},
			{error(chanTargetErr(nil)), tgtCodedDesc},
			{error(funcTargetErr(nil)), tgtCodedDesc},
			{error(mapTargetErr(nil)), tgtCodedDesc},
			{error(sliceTargetErr(nil)), tgtCodedDesc},
		},
	)

	for _, ttc := range []struct {
		name string
		got  error
		want error
		diag string
	}{
		{
			name: "root-field-diff-propagated-verbatim",
			got:  cOffMis,
			want: tgtPtrDesc,
			diag: "error target mismatch: Offset mismatch: got 99, want 12",
		},
		{
			name: "joined-field-diff-propagated-without-double-prefix",
			got:  errors.Join(sentA, cPathMis),
			want: errors.Join(sentA, tgtPtrDesc),
			diag: `error target mismatch: Path mismatch: got "/api/v2", want "/api/v1"`,
		},
		{
			name: "wildcard-is-rejected-at-root",
			got:  wildcardIsErr{cause: sentA},
			want: tgtPtrDesc,
			diag: "error target mismatch: errors.As(*law_test.testCoordErr) mismatch: got law_test.wildcardIsErr (wildcard-is) does not match target type",
		},
		{
			name: "wildcard-is-rejected-inside-join",
			got:  wildcardIsErr{cause: sentA},
			want: errors.Join(sentA, tgtPtrDesc),
			diag: "error target mismatch: errors.As(*law_test.testCoordErr) mismatch: got law_test.wildcardIsErr (wildcard-is) does not match target type",
		},
		{
			name: "typed-nil-pointer-rejected-closed",
			got:  errors.Join(sentA, wrappedTypedNilCoord),
			want: errors.Join(sentA, tgtPtrDesc),
			diag: "error target mismatch: errors.As(*law_test.testCoordErr) nil target: got *errors.joinError resolved to nil *law_test.testCoordErr",
		},
	} {
		if gotDiag := et(ttc.got, ttc.want); gotDiag != ttc.diag {
			t.Fatalf("ErrTarget/TargetAs %s:\n got: %q\nwant: %q", ttc.name, gotDiag, ttc.diag)
		}
	}
}

func TestCodecAliasingEmptyEncodingMinIntAndDifferentialModels(t *testing.T) {
	baseTemp := t.TempDir()

	// 1. Empty encoding (len(enc) == 0):
	//    - Canonical & DecodeNoPanic handle len(enc) == 0 via a raw-bytes probe without panicking.
	//    - TruncatedRefused calls t.Discard when len(enc) == 0 and verifies non-empty siblings cleanly.
	rawBytesCodec := law.Codec[[]byte]{
		Encode: func(b []byte) ([]byte, error) { return bytes.Clone(b), nil },
		Decode: func(b []byte) ([]byte, error) { return bytes.Clone(b), nil },
	}
	bytesGen := assay.Bytes(0, 8)
	for _, emptyOK := range []struct {
		name string
		prop func(*assay.T)
	}{
		{"Canonical_EmptyCapable", law.Canonical(bytesGen, rawBytesCodec)},
		{"DecodeNoPanic_EmptyCapable", law.DecodeNoPanic(bytesGen, rawBytesCodec)},
	} {
		expectCheckPass(t, baseTemp, emptyOK.name, emptyOK.prop, assay.WithChecks(30), assay.WithSeed(11))
	}

	// Always-empty encoding (len(enc) == 0) negative controls: raw probe MUST still run and catch
	// non-canonical non-empty acceptance in Canonical and panics on empty and non-empty raw bytes in DecodeNoPanic!
	unitGen := assay.Just(struct{}{})
	emptyFailOpts := []assay.Option{assay.WithChecks(10), assay.WithSeed(11)}
	expectCheckFail(t, baseTemp, "Canonical_AlwaysEmptyCatchesNonCanonicalRaw",
		law.Canonical(unitGen, law.Codec[struct{}]{
			Encode: func(struct{}) ([]byte, error) { return []byte{}, nil },
			Decode: func([]byte) (struct{}, error) { return struct{}{}, nil },
		}),
		emptyFailOpts,
	)
	expectCheckFail(t, baseTemp, "DecodeNoPanic_AlwaysEmptyCatchesRawPanic",
		law.DecodeNoPanic(unitGen, law.Codec[struct{}]{
			Encode: func(struct{}) ([]byte, error) { return []byte{}, nil },
			Decode: func(b []byte) (struct{}, error) {
				if len(b) == 0 {
					panic("empty-codec-zero-len-raw-boom")
				}
				return struct{}{}, nil
			},
		}),
		emptyFailOpts,
	)
	expectCheckFail(t, baseTemp, "DecodeNoPanic_AlwaysEmptyCatchesNonEmptyRawPanic",
		law.DecodeNoPanic(unitGen, law.Codec[struct{}]{
			Encode: func(struct{}) ([]byte, error) { return []byte{}, nil },
			Decode: func(b []byte) (struct{}, error) {
				if len(b) > 0 {
					panic("empty-codec-raw-boom")
				}
				return struct{}{}, nil
			},
		}),
		emptyFailOpts,
	)

	// Tagged optional-uint8 codec where 0 encodes to nil (0 bytes, discarded in TruncatedRefused)
	// and v > 0 encodes to 2 bytes [0xCC, byte(v)]:
	optU8Codec := law.Codec[int]{
		Encode: func(v int) ([]byte, error) {
			if v == 0 {
				return nil, nil
			}
			return []byte{0xCC, byte(v)}, nil
		},
		Decode: func(b []byte) (int, error) {
			if len(b) == 0 {
				return 0, nil
			}
			if len(b) == 2 && b[0] == 0xCC && b[1] != 0 {
				return int(b[1]), nil
			}
			return 0, errTestDecode
		},
	}
	optGen := assay.Range(0, 5)
	expectCheckFail(t, baseTemp, "TruncatedRefused_CatchesEmptyPrefixAcceptance",
		law.TruncatedRefused(optGen, optU8Codec),
		[]assay.Option{assay.MustExhaust(16)},
		"TruncatedRefused: Decode(enc[:0]=",
	)

	strictNonEmptyDecode := law.Codec[int]{
		Encode: optU8Codec.Encode,
		Decode: func(b []byte) (int, error) {
			snooped := b[:cap(b)]
			if len(snooped) == 2 && snooped[0] == 0xCC {
				return int(snooped[1]), nil
			}
			return 0, errTestDecode
		},
	}
	expectCheckPass(t, baseTemp, "TruncatedRefused_DiscardsEmptyAndCapsPrefixCapacity",
		law.TruncatedRefused(optGen, strictNonEmptyDecode), assay.MustExhaust(16))

	// 2. Spare-capacity Encode output + in-place-mutating Decode MUST NOT hide non-canonical or
	//    trailing-garbage / prefix-free bugs via backing-array aliasing!
	sharedBackingCodec := law.Codec[byte]{
		Encode: func(v byte) ([]byte, error) {
			backing := make([]byte, 1, 16)
			backing[0] = v
			return backing, nil
		},
		Decode: func(b []byte) (byte, error) {
			if len(b) != 1 {
				return 0, errTestDecode
			}
			orig := b[0]
			b[0] ^= 0xFF
			return orig, nil
		},
	}
	byteGen := assay.Map(assay.Range(0, 255), func(v int) byte { return byte(v) })
	for _, aliasLaw := range []struct {
		name string
		prop func(*assay.T)
	}{
		{"RoundTrip_InPlaceMutatingDecode", law.RoundTrip(byteGen, sharedBackingCodec, law.Equal[byte]())},
		{"Canonical_InPlaceMutatingDecode", law.Canonical(byteGen, sharedBackingCodec)},
		{"TrailingGarbage_SpareCapEncode", law.TrailingGarbageRefused(byteGen, sharedBackingCodec)},
	} {
		expectCheckPass(t, baseTemp, aliasLaw.name, aliasLaw.prop, assay.WithChecks(25), assay.WithSeed(5))
	}

	brokenAliasRoundTrip := law.Codec[[]byte]{
		Encode: func(x []byte) ([]byte, error) { return x, nil },
		Decode: func(b []byte) ([]byte, error) {
			if len(b) > 0 {
				b[0] ^= 0xFF
			}
			return b, nil
		},
	}
	expectCheckFail(t, baseTemp, "RoundTrip_CatchesZeroCopyMutatingDecode",
		law.RoundTrip(assay.Bytes(1, 4), brokenAliasRoundTrip, law.BytesEqual()),
		[]assay.Option{assay.WithChecks(10), assay.WithSeed(3)},
	)
	expectCheckFail(t, baseTemp, "Canonical_CatchesInPlaceProbeMutation",
		law.Canonical(assay.Bytes(1, 4), law.Codec[[]byte]{
			Encode: func(x []byte) ([]byte, error) { return bytes.Clone(x), nil },
			Decode: func(b []byte) ([]byte, error) {
				if len(b) > 0 {
					b[0] &= 0x7F
				}
				return bytes.Clone(b), nil
			},
		}),
		[]assay.Option{assay.WithChecks(20), assay.WithSeed(3)},
	)

	var canonicalPooledScratch [2]byte
	var canonicalPooledSeq byte
	expectCheckFail(t, baseTemp, "Canonical_CatchesPooledNonDeterministicEncode",
		law.Canonical(byteGen, law.Codec[byte]{
			Encode: func(v byte) ([]byte, error) {
				canonicalPooledSeq ^= 1
				canonicalPooledScratch[0] = canonicalPooledSeq
				canonicalPooledScratch[1] = v
				return canonicalPooledScratch[:], nil
			},
			Decode: func(b []byte) (byte, error) {
				if len(b) != 2 {
					return 0, errTestDecode
				}
				return b[1], nil
			},
		}),
		[]assay.Option{assay.WithChecks(10), assay.WithSeed(5)},
		"Canonical: non-deterministic Encode",
	)

	var pooledScratch [2]byte
	pooledOrderCodec := law.Codec[uint16]{
		Encode: func(v uint16) ([]byte, error) {
			pooledScratch[0] = byte(v >> 8)
			pooledScratch[1] = byte(v)
			return pooledScratch[:], nil
		},
		Decode: func(b []byte) (uint16, error) {
			if len(b) != 2 {
				return 0, errTestDecode
			}
			return (uint16(b[0]) << 8) | uint16(b[1]), nil
		},
	}
	expectCheckPass(t, baseTemp, "OrderPreserving_PooledEncodeBuffer",
		law.OrderPreserving(
			assay.Map(assay.Range(0, 1000), func(v int) uint16 { return uint16(v) }),
			pooledOrderCodec,
			cmpU16,
		),
		assay.WithChecks(25), assay.WithSeed(9),
	)

	var prefixArena [16]byte
	prefixArenaCodec := law.PrefixCodec[byte]{
		Encode: func(v byte) ([]byte, error) {
			prefixArena[0] = 0xAA
			prefixArena[1] = v
			prefixArena[2] = 0xEE
			return prefixArena[:2], nil
		},
		DecodePrefix: func(b []byte) (byte, int, error) {
			if prefixArena[2] != 0xEE {
				return 0, 0, errors.New("PrefixFree overwrote spare capacity of Encode slice")
			}
			if len(b) < 2 || b[0] != 0xAA {
				return 0, 0, errTestDecode
			}
			return b[1], 2, nil
		},
	}
	expectCheckPass(t, baseTemp, "PrefixFree_NonAliasingConcatenation",
		law.PrefixFree(byteGen, prefixArenaCodec, law.Equal[byte]()),
		assay.WithChecks(25), assay.WithSeed(9),
	)

	var trailingArena [16]byte
	trailingArenaCodec := law.Codec[byte]{
		Encode: func(v byte) ([]byte, error) {
			trailingArena[0] = 0xBB
			trailingArena[1] = v
			trailingArena[2] = 0xDD
			return trailingArena[:2], nil
		},
		Decode: func(b []byte) (byte, error) {
			if trailingArena[2] != 0xDD {
				return 0, nil
			}
			if len(b) != 2 || b[0] != 0xBB {
				return 0, errTestDecode
			}
			return b[1], nil
		},
	}
	expectCheckPass(t, baseTemp, "TrailingGarbageRefused_NonAliasingConcatenation",
		law.TrailingGarbageRefused(byteGen, trailingArenaCodec),
		assay.WithChecks(25), assay.WithSeed(9),
	)

	// 3. TotalOrder and JoinSemilattice extreme-sign and single-trial deterministic triple checks:
	extremeSignCmp := func(a, b int) int {
		if a < b {
			return math.MinInt
		}
		if a > b {
			return math.MaxInt
		}
		return 0
	}
	expectCheckPass(t, baseTemp, "TotalOrder_MinIntMaxIntSigns",
		law.TotalOrder(assay.Range(-50, 50), extremeSignCmp, law.Equal[int]()),
		assay.WithChecks(50), assay.WithSeed(13),
	)

	detTriple012, resetTriple012 := newCyclicDetGen(0, 1, 2)
	oneTrialNoShrink := []assay.Option{assay.WithChecks(1), assay.WithShrinkTrials(0)}

	for _, trCase := range []struct {
		name       string
		ab, bc, ac int
	}{
		{"lt_eq_gives_eq", -1, 0, 0},
		{"eq_lt_gives_eq", 0, -1, 0},
		{"eq_eq_gives_lt", 0, 0, -1},
		{"gt_eq_gives_eq", 1, 0, 0},
		{"eq_gt_gives_eq", 0, 1, 0},
		{"gt_gt_gives_lt", 1, 1, -1},
	} {
		resetTriple012()
		badCmp := func(x, y int) int {
			if x == y {
				return 0
			}
			lookup := func(u, v int) int {
				switch {
				case u == 0 && v == 1:
					return trCase.ab
				case u == 1 && v == 2:
					return trCase.bc
				case u == 0 && v == 2:
					return trCase.ac
				default:
					return 0
				}
			}
			if x < y {
				return lookup(x, y)
			}
			return -lookup(y, x)
		}
		wantFrag := fmt.Sprintf("cmp(0, 1)=%d, cmp(1, 2)=%d, cmp(0, 2)=%d", trCase.ab, trCase.bc, trCase.ac)
		expectCheckFail(t, baseTemp, "SingleTrialTransitivity_"+trCase.name,
			law.TotalOrder(detTriple012, badCmp, nil),
			oneTrialNoShrink,
			"TotalOrder: transitivity violated", wantFrag,
		)
	}

	for _, pairCase := range []struct {
		name string
		cmp  func(int, int) int
		want string
	}{
		{"reflexivity_on_first_draw_a", func(x, y int) int {
			if x == 0 && y == 0 {
				return 1
			}
			return x - y
		}, "TotalOrder: reflexivity violated"},
		{"reflexivity_on_second_draw_b", func(x, y int) int {
			if x == 1 && y == 1 {
				return 1
			}
			return x - y
		}, "TotalOrder: reflexivity violated"},
		{"reflexivity_on_third_draw_c", func(x, y int) int {
			if x == 2 && y == 2 {
				return -1
			}
			return x - y
		}, "TotalOrder: reflexivity violated"},
		{"skew_symmetry_on_ab", func(x, y int) int {
			if (x == 0 && y == 1) || (x == 1 && y == 0) {
				return 1
			}
			return x - y
		}, "TotalOrder: skew-symmetry violated"},
		{"skew_symmetry_on_bc", func(x, y int) int {
			if (x == 1 && y == 2) || (x == 2 && y == 1) {
				return 1
			}
			return x - y
		}, "TotalOrder: skew-symmetry violated"},
		{"skew_symmetry_on_ac", func(x, y int) int {
			if (x == 0 && y == 2) || (x == 2 && y == 0) {
				return -1
			}
			return x - y
		}, "TotalOrder: skew-symmetry violated"},
	} {
		resetTriple012()
		expectCheckFail(t, baseTemp, "SingleTrialOrder_"+pairCase.name,
			law.TotalOrder(detTriple012, pairCase.cmp, nil),
			oneTrialNoShrink,
			pairCase.want,
		)
	}

	type taggedSlot struct {
		slot int
		key  int
	}
	for _, antiCase := range []struct {
		name     string
		keys     [3]int
		wantPair string
	}{
		{"bc_only", [3]int{0, 1, 1}, "cmp(law_test.taggedSlot{slot: 1, key: 1}, law_test.taggedSlot{slot: 2, key: 1})==0"},
		{"ac_only", [3]int{1, 2, 1}, "cmp(law_test.taggedSlot{slot: 0, key: 1}, law_test.taggedSlot{slot: 2, key: 1})==0"},
	} {
		detSlotGen, _ := newCyclicDetGen(
			taggedSlot{slot: 0, key: antiCase.keys[0]},
			taggedSlot{slot: 1, key: antiCase.keys[1]},
			taggedSlot{slot: 2, key: antiCase.keys[2]},
		)
		expectCheckFail(
			t,
			baseTemp,
			"TotalOrder_SingleTrialAntisymmetry_"+antiCase.name,
			law.TotalOrder(detSlotGen, func(u, v taggedSlot) int { return u.key - v.key }, law.Equal[taggedSlot]()),
			oneTrialNoShrink,
			"TotalOrder: antisymmetry violated", antiCase.wantPair,
		)
	}

	for _, semiCase := range []struct {
		name string
		join func(int, int) int
		want string
	}{
		{"idempotence_on_b_only", func(u, v int) int {
			if u == 1 && v == 1 {
				return 99
			}
			return max(u, v)
		}, "JoinSemilattice: idempotence violated on 1:"},
		{"idempotence_on_c_only", func(u, v int) int {
			if u == 2 && v == 2 {
				return 99
			}
			return max(u, v)
		}, "JoinSemilattice: idempotence violated on 2:"},
		{"commutativity_on_bc_only", func(u, v int) int {
			if u == 1 && v == 2 {
				return 77
			}
			return max(u, v)
		}, "JoinSemilattice: commutativity violated on (1, 2):"},
		{"commutativity_on_ac_only", func(u, v int) int {
			if u == 0 && v == 2 {
				return 88
			}
			return max(u, v)
		}, "JoinSemilattice: commutativity violated on (0, 2):"},
	} {
		resetTriple012()
		expectCheckFail(
			t,
			baseTemp,
			"JoinSemilattice_SingleTrial_"+semiCase.name,
			law.JoinSemilattice(detTriple012, law.Pure2(semiCase.join), law.Equal[int]()),
			oneTrialNoShrink,
			semiCase.want,
		)
	}

	// 4. DifferentialErr skips valDiff whenever either gotErr != nil or wantErr != nil
	//    (even under a custom permissive ErrDiff returning "" on one-sided errors).
	permissiveErrDiff := law.ErrDiff(func(_, _ error) string { return "" })
	for _, side := range []string{"both-err", "got-err-only", "want-err-only"} {
		expectCheckPass(t, baseTemp, "DifferentialErr_SkipValDiff_"+side,
			law.DifferentialErr(
				assay.Range(1, 5),
				law.PureErr(func(x int) (int, error) {
					if side == "both-err" || side == "got-err-only" {
						return x + 100, errTestDomain
					}
					return x + 100, nil
				}),
				law.PureErr(func(x int) (int, error) {
					if side == "both-err" || side == "want-err-only" {
						return x, errTestDomain
					}
					return x, nil
				}),
				law.Equal[int](),
				permissiveErrDiff,
			),
			assay.MustExhaust(10),
		)
	}

	// 5. Directional (got, want) argument order at every Diff and ErrDiff invocation site across laws:
	type taggedVal struct {
		val int
		tag string
	}
	origGen := assay.Map(assay.Range(1, 5), func(v int) taggedVal {
		return taggedVal{val: v, tag: "orig"}
	})
	decVsOrigDiff := law.Diff[taggedVal](func(got, want taggedVal) string {
		if got.val == want.val && got.tag == "decoded" && want.tag == "orig" {
			return ""
		}
		return fmt.Sprintf("wrong order: got=%+v want=%+v", got, want)
	})
	dirCodec := law.Codec[taggedVal]{
		Encode: func(v taggedVal) ([]byte, error) { return []byte{byte(v.val)}, nil },
		Decode: func(b []byte) (taggedVal, error) {
			if len(b) != 1 {
				return taggedVal{}, errTestDecode
			}
			return taggedVal{val: int(b[0]), tag: "decoded"}, nil
		},
	}
	dirPrefixCodec := law.PrefixCodec[taggedVal]{
		Encode: dirCodec.Encode,
		DecodePrefix: func(b []byte) (taggedVal, int, error) {
			if len(b) < 1 {
				return taggedVal{}, 0, errTestDecode
			}
			return taggedVal{val: int(b[0]), tag: "decoded"}, 1, nil
		},
	}
	dirBijection := law.Bijection[taggedVal, int]{
		Forward: func(v taggedVal) (int, error) { return v.val, nil },
		Reverse: func(n int) (taggedVal, error) {
			return taggedVal{val: n, tag: "decoded"}, nil
		},
	}

	errSUT := errors.New("sut-err")
	errRef := errors.New("ref-err")
	dirErrDiff := law.ErrDiff(func(got, want error) string {
		if got == nil && want == nil {
			return ""
		}
		if errors.Is(got, errSUT) && errors.Is(want, errRef) {
			return ""
		}
		return fmt.Sprintf("wrong errDiff order: got=%v want=%v", got, want)
	})
	dirValDiff := law.Diff[taggedVal](func(got, want taggedVal) string {
		if got.val == want.val && got.tag == "sut" && want.tag == "ref" {
			return ""
		}
		return fmt.Sprintf("wrong valDiff order: got=%+v want=%+v", got, want)
	})

	orderDetGen, resetOrderDet := newCyclicDetGen(
		taggedVal{val: 1, tag: "first"},
		taggedVal{val: 1, tag: "second"},
		taggedVal{val: 2, tag: "third"},
	)
	strDetGen, resetStrDet := newCyclicDetGen("a", "b", "c")

	type taggedA struct {
		n   int
		src string
	}
	type taggedB struct {
		n   int
		src string
	}
	var fwdCall int
	dirBijCanonicalProp := law.BijectionCanonical(
		assay.Just(taggedA{n: 5, src: "genA"}),
		assay.Just(taggedB{n: 5, src: "probeB"}),
		law.Bijection[taggedA, taggedB]{
			Forward: func(a taggedA) (taggedB, error) {
				switch a.src {
				case "genA":
					fwdCall++
					if fwdCall%2 == 1 {
						return taggedB{n: a.n, src: "b1"}, nil
					}
					return taggedB{n: a.n, src: "b2"}, nil
				case "gotA":
					return taggedB{n: a.n, src: "reB"}, nil
				case "probeV":
					return taggedB{n: a.n, src: "reProbeB"}, nil
				default:
					return taggedB{}, errTestEncode
				}
			},
			Reverse: func(b taggedB) (taggedA, error) {
				if b.src == "b1" {
					return taggedA{n: b.n, src: "gotA"}, nil
				}
				if b.src == "probeB" {
					return taggedA{n: b.n, src: "probeV"}, nil
				}
				return taggedA{}, errTestDecode
			},
		},
		func(got, want taggedA) string {
			if got.n == want.n && got.src == "gotA" && want.src == "genA" {
				return ""
			}
			return fmt.Sprintf("wrong diffA order: got=%+v want=%+v", got, want)
		},
		func(got, want taggedB) string {
			if got.n == want.n && ((got.src == "b1" && want.src == "b2") ||
				(got.src == "reB" && want.src == "b1") ||
				(got.src == "reProbeB" && want.src == "probeB")) {
				return ""
			}
			return fmt.Sprintf("wrong diffB order: got=%+v want=%+v", got, want)
		},
	)

	for _, dirLaw := range []struct {
		name string
		prop func(*assay.T)
		opts []assay.Option
	}{
		{
			name: "RoundTrip_GotDecodedWantOrig",
			prop: law.RoundTrip(origGen, dirCodec, decVsOrigDiff),
			opts: []assay.Option{assay.MustExhaust(10)},
		},
		{
			name: "BijectionRoundTrip_GotReversedWantOrig",
			prop: law.BijectionRoundTrip(origGen, dirBijection, decVsOrigDiff),
			opts: []assay.Option{assay.MustExhaust(10)},
		},
		{
			name: "PrefixFree_GotDecodedWantOrig",
			prop: law.PrefixFree(origGen, dirPrefixCodec, decVsOrigDiff),
			opts: []assay.Option{assay.WithChecks(10), assay.WithSeed(7)},
		},
		{
			name: "Differential_GotSUTWantRef",
			prop: law.Differential(
				assay.Range(1, 3),
				law.Pure(func(x int) taggedVal { return taggedVal{val: x, tag: "sut"} }),
				law.Pure(func(x int) taggedVal { return taggedVal{val: x, tag: "ref"} }),
				dirValDiff,
			),
			opts: []assay.Option{assay.MustExhaust(10)},
		},
		{
			name: "DifferentialErr_GotSUTWantRef",
			prop: law.DifferentialErr(
				assay.Range(0, 3),
				law.PureErr(func(x int) (taggedVal, error) {
					if x == 0 {
						return taggedVal{}, errSUT
					}
					return taggedVal{val: x, tag: "sut"}, nil
				}),
				law.PureErr(func(x int) (taggedVal, error) {
					if x == 0 {
						return taggedVal{}, errRef
					}
					return taggedVal{val: x, tag: "ref"}, nil
				}),
				dirValDiff,
				dirErrDiff,
			),
			opts: []assay.Option{assay.MustExhaust(10)},
		},
		{
			name: "TotalOrder_AntisymmetryABOrder",
			prop: law.TotalOrder(
				orderDetGen,
				func(a, b taggedVal) int { return a.val - b.val },
				func(got, want taggedVal) string {
					if got == want || (got.tag == "first" && want.tag == "second") {
						return ""
					}
					return fmt.Sprintf("wrong TotalOrder diff order: got=%+v want=%+v", got, want)
				},
			),
			opts: []assay.Option{assay.WithChecks(1)},
		},
		{
			name: "Idempotent_FFXThenFXOrder",
			prop: law.Idempotent(
				origGen,
				law.Pure(func(v taggedVal) taggedVal {
					if v.tag == "orig" {
						return taggedVal{val: v.val, tag: "fx"}
					}
					return taggedVal{val: v.val, tag: "ffx"}
				}),
				func(got, want taggedVal) string {
					if got.val == want.val && got.tag == "ffx" && want.tag == "fx" {
						return ""
					}
					return fmt.Sprintf("wrong Idempotent diff order: got=%+v want=%+v", got, want)
				},
			),
			opts: []assay.Option{assay.MustExhaust(10)},
		},
		{
			name: "Commutative_ABThenBAOrder",
			prop: law.Commutative(
				strDetGen,
				law.Pure2(func(a, b string) string { return a + ":" + b }),
				func(got, want string) string {
					if got == want || (got == "a:b" && want == "b:a") || (got == "c:a" && want == "a:c") || (got == "b:c" && want == "c:b") {
						return ""
					}
					return fmt.Sprintf("wrong Commutative diff order: got=%q want=%q", got, want)
				},
			),
			opts: []assay.Option{assay.WithChecks(1)},
		},
		{
			name: "Associative_LeftAssocThenRightAssocOrder",
			prop: law.Associative(
				strDetGen,
				law.Pure2(func(a, b string) string { return "(" + a + "+" + b + ")" }),
				func(got, want string) string {
					if got == "((a+b)+c)" && want == "(a+(b+c))" {
						return ""
					}
					return fmt.Sprintf("wrong Associative diff order: got=%q want=%q", got, want)
				},
			),
			opts: []assay.Option{assay.WithChecks(1)},
		},
		{
			name: "JoinSemilattice_AllThreeAxiomArgOrders",
			prop: law.JoinSemilattice(
				strDetGen,
				law.Pure2(func(a, b string) string { return "(" + a + "|" + b + ")" }),
				func(got, want string) string {
					if (got == "(a|a)" && want == "a") ||
						(got == "(b|b)" && want == "b") ||
						(got == "(c|c)" && want == "c") ||
						(got == "(a|b)" && want == "(b|a)") ||
						(got == "(b|c)" && want == "(c|b)") ||
						(got == "(a|c)" && want == "(c|a)") ||
						(got == "((a|b)|c)" && want == "(a|(b|c))") {
						return ""
					}
					return fmt.Sprintf("wrong JoinSemilattice diff order: got=%q want=%q", got, want)
				},
			),
			opts: []assay.Option{assay.WithChecks(1)},
		},
		{
			name: "SingleFault_AllFourDiffSitesDirectionalOrder",
			prop: law.SingleFault(
				assay.Range(1, 3),
				law.Pure(func(x int) string {
					if x < 0 {
						return "eval-fault"
					}
					return "eval-baseline"
				}),
				"clean-ref",
				func(got, want string) string {
					switch {
					case got == "clean-ref" && want == "want-arm":
						return "distinct-at-construction"
					case got == "want-arm" && want == "clean-ref":
						return ""
					case got == "eval-baseline" && want == "clean-ref":
						return ""
					case got == "eval-fault" && want == "want-arm":
						return ""
					default:
						return fmt.Sprintf("wrong SingleFault diff order: got=%q want=%q", got, want)
					}
				},
				[]law.Fault[int, string]{
					{
						Name:  "negate",
						Apply: func(_ *assay.T, x int) int { return -x },
						Want:  "want-arm",
					},
				},
			),
			opts: []assay.Option{assay.MustExhaust(10)},
		},
		{
			name: "SingleFault_WantFnAllDiffSitesDirectionalOrder",
			prop: func() func(*assay.T) {
				inTrial := false
				p := law.SingleFault(
					assay.Range(1, 3),
					law.Pure(func(x int) string {
						if x < 0 {
							return "eval-fault"
						}
						return "eval-baseline"
					}),
					"clean-ref",
					func(got, want string) string {
						if !inTrial {
							panic("SingleFault must not invoke diff at construction for WantFn != nil arm")
						}
						switch {
						case got == "eval-baseline" && want == "clean-ref":
							return ""
						case got == "clean-ref" && want == "wantfn-arm":
							return "wantfn-distinct-from-clean"
						case got == "wantfn-arm" && want == "clean-ref":
							return ""
						case got == "eval-fault" && want == "wantfn-arm":
							return ""
						default:
							return fmt.Sprintf("wrong SingleFault WantFn diff order: got=%q want=%q", got, want)
						}
					},
					[]law.Fault[int, string]{
						law.PureFaultFn(
							"negate-dyn",
							func(x int) int { return -x },
							func(base, faulted int) string {
								if faulted != -base {
									return "bad-coords"
								}
								return "wantfn-arm"
							},
						),
					},
				)
				inTrial = true
				return p
			}(),
			opts: []assay.Option{assay.MustExhaust(10)},
		},
		{
			name: "BijectionCanonical_AllFourDiffSitesDirectionalOrder",
			prop: dirBijCanonicalProp,
			opts: []assay.Option{assay.WithChecks(3)},
		},
	} {
		resetOrderDet()
		resetStrDet()
		expectCheckPass(t, baseTemp, "DirectionalOrder_"+dirLaw.name, dirLaw.prop, dirLaw.opts...)
	}
}

func TestSingleFaultEligibilityExhaustionSwarmAndShrinkingModels(t *testing.T) {
	baseTemp := t.TempDir()
	errFaultA := errors.New("fault-a-err")
	errFaultB := errors.New("fault-b-err")
	errFaultC := errors.New("fault-c-err")
	errFaultD := errors.New("fault-d-err")
	fullErrDiff := law.ErrIs(errFaultA, errFaultB, errFaultC, errFaultD)

	// 1. Defensive cloning of caller's faults slice at construction.
	callerFaults := []law.Fault[int, error]{
		{
			Name:  "arm-0",
			Apply: func(_ *assay.T, _ int) int { return -1 },
			Want:  errFaultA,
		},
		{
			Name:  "arm-1",
			Apply: func(_ *assay.T, _ int) int { return -2 },
			Want:  errFaultB,
		},
	}
	clonedProp := law.SingleFault(
		assay.Range(1, 2),
		law.Pure(func(v int) error {
			switch v {
			case -1:
				return errFaultA
			case -2:
				return errFaultB
			default:
				return nil
			}
		}),
		nil,
		fullErrDiff,
		callerFaults,
	)
	callerFaults[0] = law.Fault[int, error]{}
	callerFaults[1] = law.Fault[int, error]{
		Name:  "mutated-after-ctor",
		Apply: func(_ *assay.T, _ int) int { return 999 },
		Want:  errFaultC,
	}
	stClone := expectCheckPass(t, baseTemp, "SingleFault_DefensiveClone", clonedProp, assay.MustExhaust(16))
	if !stClone.Exhausted || stClone.Checks != 4 || stClone.Discards != 0 ||
		stClone.Labels["arm-0"] != 2 || stClone.Labels["arm-1"] != 2 || stClone.Labels["mutated-after-ctor"] != 0 {
		t.Fatalf("SingleFault defensive clone stats = %+v", stClone)
	}

	// 2. 1-fault SingleFault (len(faults) == 1) under MustExhaust with conditional Pre,
	//    0-eligible baseline discard, drawn fault parameter, and ineligible non-execution guard.
	oneFaultProp := law.SingleFault(
		assay.Range(0, 3),
		law.Pure(func(v int) error {
			if v < 0 {
				return errFaultA
			}
			return nil
		}),
		nil,
		fullErrDiff,
		[]law.Fault[int, error]{
			{
				Name: "only-positive",
				Pre:  func(v int) bool { return v > 0 },
				Apply: func(at *assay.T, v int) int {
					if v <= 0 {
						panic("ineligible 1-fault Apply must never execute")
					}
					delta := assay.Range(1, 2).Draw(at, "delta")
					return -(v + delta)
				},
				Want: errFaultA,
			},
		},
	)
	stOne := expectCheckPass(t, baseTemp, "SingleFault_OneArmMustExhaust", oneFaultProp, assay.MustExhaust(16))
	if !stOne.Exhausted || stOne.Checks != 6 || stOne.Discards != 1 || stOne.Labels["only-positive"] != 6 {
		t.Fatalf("1-fault SingleFault MustExhaust stats = %+v", stOne)
	}

	// 3. Multi-fault SingleFault (len(faults) == 3) under MustExhaust across 0, 1, and 3 eligible arms:
	//    - v == 0: 0 eligible arms -> 1 discard.
	//    - v == 1: 1 eligible arm (fault-a draws k in {1, 2}) -> 2 passing leaves.
	//    - v == 2: 3 eligible arms (fault-a: 2 leaves, fault-b: 1 leaf, fault-c: 2 leaves) -> 5 passing leaves.
	multiValidator := func(v int) error {
		switch {
		case v <= -400:
			return errFaultD
		case v <= -300:
			return errFaultC
		case v <= -200:
			return errFaultB
		case v <= -100:
			return errFaultA
		default:
			return nil
		}
	}
	multiExhaustProp := law.SingleFault(
		assay.Range(0, 2),
		law.Pure(multiValidator),
		nil,
		fullErrDiff,
		[]law.Fault[int, error]{
			{
				Name: "fault-a",
				Pre:  func(v int) bool { return v >= 1 },
				Apply: func(at *assay.T, v int) int {
					if v < 1 {
						panic("ineligible fault-a Apply must never execute")
					}
					k := assay.Range(1, 2).Draw(at, "k")
					return -100 - v*10 - k
				},
				Want: errFaultA,
			},
			{
				Name: "fault-b",
				Pre:  func(v int) bool { return v >= 2 },
				Apply: func(_ *assay.T, v int) int {
					if v < 2 {
						panic("ineligible fault-b Apply must never execute")
					}
					return -200 - v
				},
				Want: errFaultB,
			},
			{
				Name: "fault-c",
				Pre:  func(v int) bool { return v == 2 },
				Apply: func(at *assay.T, v int) int {
					if v != 2 {
						panic("ineligible fault-c Apply must never execute")
					}
					m := assay.Range(1, 2).Draw(at, "m")
					return -300 - m
				},
				Want: errFaultC,
			},
		},
	)
	stMulti := expectCheckPass(t, baseTemp, "SingleFault_MultiArmMustExhaust", multiExhaustProp, assay.MustExhaust(32))
	if !stMulti.Exhausted || stMulti.Checks != 7 || stMulti.Discards != 1 ||
		stMulti.Labels["fault-a"] != 4 || stMulti.Labels["fault-b"] != 1 || stMulti.Labels["fault-c"] != 2 {
		t.Fatalf("3-fault SingleFault MustExhaust stats = %+v", stMulti)
	}

	// 4. Multi-fault SingleFault under WithSwarm() masking eligible arms while never selecting 0-weight arms.
	swarmProp := law.SingleFault(
		assay.Range(0, 20),
		law.Pure(multiValidator),
		nil,
		fullErrDiff,
		[]law.Fault[int, error]{
			{
				Name:  "swarm-0",
				Apply: func(_ *assay.T, v int) int { return -100 - v },
				Want:  errFaultA,
			},
			{
				Name: "swarm-1",
				Pre:  func(v int) bool { return v%2 == 0 },
				Apply: func(_ *assay.T, v int) int {
					if v%2 != 0 {
						panic("ineligible swarm-1 Apply executed under WithSwarm")
					}
					return -200 - v
				},
				Want: errFaultB,
			},
			{
				Name: "swarm-2",
				Pre:  func(v int) bool { return v >= 5 },
				Apply: func(_ *assay.T, v int) int {
					if v < 5 {
						panic("ineligible swarm-2 Apply executed under WithSwarm")
					}
					return -300 - v
				},
				Want: errFaultC,
			},
			{
				Name:  "swarm-3",
				Apply: func(at *assay.T, v int) int { return -400 - v - assay.Range(0, 3).Draw(at, "extra") },
				Want:  errFaultD,
			},
		},
	)
	if stSwarm := expectCheckPass(t, baseTemp, "SingleFault_WithSwarm", swarmProp,
		assay.WithSwarm(), assay.WithChecks(80), assay.WithSeed(17)); stSwarm.Checks != 80 {
		t.Fatalf("SingleFault WithSwarm Checks = %d, want 80", stSwarm.Checks)
	}

	// 4a. Large 40-arm SingleFault table with 8 rare Pre arms (fault-32..fault-39, each eligible
	//     strictly when baseline.rareSlot == k, hitting only ~1-2 trials across the run while
	//     fault-00 is always eligible) under assay.WithSwarm(): unreached fault arms use
	//     WeightedAlt.Pinned() with weight 32 so runner-level WithSwarm() preserves Swarm subset
	//     diversity on baseline and fault-parameter draws without ever masking out unreached
	//     fault obligations.
	type swarm40Input struct {
		rareSlot int
		tokens   []string
		fault    int
	}
	const numSwarmFaults = 40
	faults40 := make([]law.Fault[swarm40Input, int], numSwarmFaults)
	for i := range numSwarmFaults {
		code := i + 1
		f := law.Fault[swarm40Input, int]{
			Name: fmt.Sprintf("fault-%02d", i),
			Apply: func(at *assay.T, base swarm40Input) swarm40Input {
				paramToks := assay.Slice(assay.Sample("p0", "p1", "p2", "p3"), 8, 8).Draw(at, "param_toks")
				cp := base
				cp.tokens = append(slices.Clone(base.tokens), paramToks...)
				cp.fault = code
				return cp
			},
			Want: code,
		}
		switch {
		case i >= 1 && i < 32:
			f = f.When(func(base swarm40Input) bool { return base.rareSlot == 0 })
		case i >= 32:
			wantSlot := i - 31 // 1..8
			f = f.When(func(base swarm40Input) bool { return base.rareSlot == wantSlot })
		}
		faults40[i] = f
	}
	baseSwarmSubsetHits := 0
	paramSwarmSubsetHits := 0
	countDistinctStrs := func(xs []string) int {
		seen := make(map[string]bool, len(xs))
		for _, s := range xs {
			seen[s] = true
		}
		return len(seen)
	}
	// Draw rareSlot from 48 values (1..8 are the 8 rare slots, 9..48 normalize to 0)
	// so each rare arm 32..39 is eligible on only ~1-2 trials across 110 checks!
	slotVals := make([]int, 48)
	for i := range slotVals {
		if i < 8 {
			slotVals[i] = i + 1
		}
	}
	swarm40Prop := law.SingleFault(
		assay.Custom(func(at *assay.T) swarm40Input {
			return swarm40Input{
				rareSlot: assay.Sample(slotVals...).Draw(at, "rare_slot"),
				tokens:   assay.Slice(assay.Sample("b0", "b1", "b2", "b3"), 12, 12).Draw(at, "base_toks"),
			}
		}),
		func(_ *assay.T, in swarm40Input) int {
			if in.fault == 0 {
				if countDistinctStrs(in.tokens) <= 2 {
					baseSwarmSubsetHits++
				}
				return 0
			}
			if len(in.tokens) == 20 && countDistinctStrs(in.tokens[12:]) <= 2 {
				paramSwarmSubsetHits++
			}
			return in.fault
		},
		0,
		law.Equal[int](),
		faults40,
	)
	stSwarm40 := expectCheckPass(t, baseTemp, "SingleFault_40ArmsRarePreWithSwarm", swarm40Prop,
		assay.WithSwarm(), assay.WithChecks(110), assay.WithSeed(11))
	for r := 32; r < numSwarmFaults; r++ {
		name := fmt.Sprintf("fault-%02d", r)
		if stSwarm40.Labels[name] == 0 {
			t.Fatalf("40-arm SingleFault WithSwarm missed %s: %v", name, stSwarm40.Labels)
		}
	}
	if stSwarm40.Checks != 110 || baseSwarmSubsetHits < 15 || paramSwarmSubsetHits < 15 {
		t.Fatalf("40-arm SingleFault WithSwarm stats: checks=%d baseSubsets=%d paramSubsets=%d",
			stSwarm40.Checks, baseSwarmSubsetHits, paramSwarmSubsetHits)
	}

	// 4b. Self-contained SingleFault arm reachability: a 2-arm SingleFault whose second
	//     arm has Pre returning false (while arm 1 passes every trial) automatically fails
	//     assay.Check with RequireReached("dead-arm-2") across default search, WithSwarm(),
	//     and MustExhaust(N) even when the caller supplies zero assay.RequireReached options.
	unreachedSecondArmProp := law.SingleFault(
		assay.Range(1, 4),
		law.Pure(func(v int) error {
			if v < 0 {
				return errFaultA
			}
			return nil
		}),
		nil,
		fullErrDiff,
		[]law.Fault[int, error]{
			{
				Name:  "reachable-arm-1",
				Apply: func(_ *assay.T, v int) int { return -v },
				Want:  errFaultA,
			},
			{
				Name:  "dead-arm-2",
				Pre:   func(int) bool { return false },
				Apply: func(_ *assay.T, _ int) int { return -999 },
				Want:  errFaultB,
			},
		},
	)
	for _, reachCase := range []struct {
		name string
		opts []assay.Option
	}{
		{"DefaultSearch", []assay.Option{assay.WithChecks(20), assay.WithSeed(1)}},
		{"WithSwarm", []assay.Option{assay.WithSwarm(), assay.WithChecks(20), assay.WithSeed(1)}},
		{"MustExhaust", []assay.Option{assay.MustExhaust(16)}},
	} {
		expectCheckFail(
			t,
			baseTemp,
			"SingleFault_AutoRequireReached_"+reachCase.name,
			unreachedSecondArmProp,
			reachCase.opts,
			`RequireReached("dead-arm-2")`,
		)
	}

	// 5. Directional SingleFault diff(clean, want) slot ordering and target refinement under ErrTarget():
	//    non-nil clean = errBase succeeds when f.Want = errors.Join(errBase, errExtra) and when
	//    WantFn returns errors.Join(errBase, TargetAs(...)), fails with "matched clean baseline"
	//    when faulted eval returns errBase, fails with "outcome mismatch" when faulted eval returns
	//    an unrelated error, and fails at trial time when WantFn returns errBase (or a TargetAs
	//    satisfied by clean).
	{
		errBase := errors.New("non-nil-clean-base")
		errExtra := errors.New("fault-extra-detail")
		errUnrelated := errors.New("unrelated-fault-err")
		coordCheck := func(got, want *testCoordErr) string {
			return law.Equal[testCoordErr]()(*got, *want)
		}
		refinementFaults := []law.Fault[int, error]{
			law.PureFault("static-refinement", errors.Join(errBase, errExtra), func(v int) int {
				return -100 - v
			}),
			law.PureFaultFn(
				"dynamic-targetas-refinement",
				func(v int) int { return -1 - v },
				func(base, faulted int) error {
					return errors.Join(
						errBase,
						law.TargetAs(&testCoordErr{Kind: "refined", Path: fmt.Sprintf("b=%d", base), Offset: faulted}, coordCheck),
					)
				},
			),
		}
		validRefinementEval := func(v int) error {
			if v >= 0 {
				return errBase
			}
			if v <= -100 {
				return errors.Join(errBase, errExtra)
			}
			base := -v - 1
			return fmt.Errorf("%w: %w", errBase, &testCoordErr{Kind: "refined", Path: fmt.Sprintf("b=%d", base), Offset: v})
		}
		stRef := expectCheckPass(
			t,
			baseTemp,
			"SingleFault_DirectionalRefinementPass",
			law.SingleFault(assay.Range(0, 20), law.Pure(validRefinementEval), errBase, law.ErrTarget(), refinementFaults),
			assay.WithChecks(30),
			assay.WithSeed(7),
		)
		if len(stRef.Labels) != 2 {
			t.Fatalf("SingleFault directional refinement labels = %+v, want 2 arms", stRef.Labels)
		}

		expectCheckFail(
			t,
			baseTemp,
			"SingleFault_DirectionalRefinementCleanMatchVerdict",
			law.SingleFault(
				assay.Just(4),
				law.Pure(func(int) error { return errBase }),
				errBase,
				law.ErrTarget(),
				[]law.Fault[int, error]{refinementFaults[0]},
			),
			[]assay.Option{assay.WithChecks(1)},
			"matched clean baseline",
		)
		expectCheckFail(
			t,
			baseTemp,
			"SingleFault_DirectionalRefinementOutcomeMismatchVerdict",
			law.SingleFault(
				assay.Just(4),
				law.Pure(func(v int) error {
					if v >= 0 {
						return errBase
					}
					return errUnrelated
				}),
				errBase,
				law.ErrTarget(),
				[]law.Fault[int, error]{refinementFaults[0]},
			),
			[]assay.Option{assay.WithChecks(1)},
			"outcome mismatch: error target mismatch:",
		)
		// Verify diff(got, clean) slot order inside the mismatch branch: when clean = Join(errBase, errExtra)
		// and faulted got = errBase (strictly looser than clean), ErrTarget()(got, clean) != "" produces
		// "outcome mismatch" rather than "matched clean baseline" (which reversed diff(clean, got) would emit).
		expectCheckFail(
			t,
			baseTemp,
			"SingleFault_DirectionalGotCleanSlotOrderOnPartialClean",
			law.SingleFault(
				assay.Just(4),
				law.Pure(func(v int) error {
					if v >= 0 {
						return errors.Join(errBase, errExtra)
					}
					return errBase
				}),
				errors.Join(errBase, errExtra),
				law.ErrTarget(),
				[]law.Fault[int, error]{
					law.PureFault("unrelated-target", errUnrelated, func(v int) int { return -v }),
				},
			),
			[]assay.Option{assay.WithChecks(1)},
			"outcome mismatch: error target mismatch:",
		)

		faultedEvalCalled := false
		expectCheckFail(
			t,
			baseTemp,
			"SingleFault_DirectionalWantFnReturningCleanBaseFailsBeforeEval",
			law.SingleFault(
				assay.Range(1, 5),
				law.Pure(func(v int) error {
					if v < 0 {
						faultedEvalCalled = true
						return errors.Join(errBase, errExtra)
					}
					return errBase
				}),
				errBase,
				law.ErrTarget(),
				[]law.Fault[int, error]{
					law.PureFaultFn("wantfn-equals-clean-base", func(v int) int { return -v }, func(_, _ int) error {
						return errBase
					}),
				},
			),
			[]assay.Option{assay.WithChecks(5), assay.WithShrinkTrials(0)},
			"SingleFault (wantfn-equals-clean-base): WantFn(",
		)
		if faultedEvalCalled {
			t.Fatalf("SingleFault invoked faulted eval after directional WantFn matched clean baseline")
		}

		// Converse directional slot check on WantFn: clean = errors.Join(errBase, errExtra)
		// satisfies looser target errBase (diff(clean, want) == ""), whereas diff(want, clean) != "".
		expectCheckFail(
			t,
			baseTemp,
			"SingleFault_DirectionalWantFnLooserThanJoinedCleanFails",
			law.SingleFault(
				assay.Range(1, 5),
				law.Pure(func(v int) error {
					if v < 0 {
						return errUnrelated
					}
					return errors.Join(errBase, errExtra)
				}),
				errors.Join(errBase, errExtra),
				law.ErrTarget(),
				[]law.Fault[int, error]{
					law.PureFaultFn("wantfn-looser-than-clean", func(v int) int { return -v }, func(_, _ int) error {
						return errBase
					}),
				},
			),
			[]assay.Option{assay.WithChecks(5), assay.WithShrinkTrials(0)},
			"SingleFault (wantfn-looser-than-clean): WantFn(",
		)

		// Clean baseline specified as clean = TargetAs(...): unwraps want inside diff(clean, want)
		// and formats clean cleanly via GoString() on dynamic WantFn refusal and no-op SUT clean-match verdicts.
		cycTagEq := func(got, want *cyclicTargetErr) string {
			return law.Equal[string]()(got.Tag, want.Tag)
		}
		cleanTargetAs := law.TargetAs(&cyclicTargetErr{Tag: "clean-op", Next: errBase}, cycTagEq)
		expectCheckPass(
			t,
			baseTemp,
			"SingleFault_CleanTargetAsRefinementPass",
			law.SingleFault(
				assay.Range(1, 10),
				law.Pure(func(v int) error {
					if v >= 0 {
						return &cyclicTargetErr{Tag: "clean-op", Next: errBase}
					}
					return errors.Join(&cyclicTargetErr{Tag: "clean-op", Next: errBase}, errExtra)
				}),
				cleanTargetAs,
				law.ErrTarget(),
				[]law.Fault[int, error]{
					law.PureFault("stricter-than-clean-targetas", errors.Join(cleanTargetAs, errExtra), func(v int) int {
						return -v
					}),
				},
			),
			assay.WithChecks(10),
			assay.WithSeed(7),
		)

		cleanTargetAsEvalCalled := false
		expectCheckFail(
			t,
			baseTemp,
			"SingleFault_CleanTargetAsWantFnMatchingTargetAsFails",
			law.SingleFault(
				assay.Range(1, 5),
				law.Pure(func(v int) error {
					if v < 0 {
						cleanTargetAsEvalCalled = true
						return errUnrelated
					}
					return &cyclicTargetErr{Tag: "clean-op", Next: errBase}
				}),
				cleanTargetAs,
				law.ErrTarget(),
				[]law.Fault[int, error]{
					law.PureFaultFn("wantfn-matches-clean-targetas", func(v int) int { return -v }, func(_, _ int) error {
						return law.TargetAs(&cyclicTargetErr{Tag: "clean-op", Next: errBase}, cycTagEq)
					}),
				},
			),
			[]assay.Option{assay.WithChecks(5), assay.WithShrinkTrials(0)},
			`matching clean baseline TargetAs[*law_test.cyclicTargetErr](&law_test.cyclicTargetErr{Tag: "clean-op"`,
		)
		if cleanTargetAsEvalCalled {
			t.Fatalf("SingleFault invoked faulted eval after WantFn matched clean TargetAs baseline")
		}

		expectCheckFail(
			t,
			baseTemp,
			"SingleFault_CleanTargetAsWantFnLooserSentinelFails",
			law.SingleFault(
				assay.Range(1, 5),
				law.Pure(func(v int) error {
					if v < 0 {
						cleanTargetAsEvalCalled = true
						return errUnrelated
					}
					return &cyclicTargetErr{Tag: "clean-op", Next: errBase}
				}),
				cleanTargetAs,
				law.ErrTarget(),
				[]law.Fault[int, error]{
					law.PureFaultFn("wantfn-looser-than-clean-targetas", func(v int) int { return -v }, func(_, _ int) error {
						return errBase
					}),
				},
			),
			[]assay.Option{assay.WithChecks(5), assay.WithShrinkTrials(0)},
			`matching clean baseline TargetAs[*law_test.cyclicTargetErr](&law_test.cyclicTargetErr{Tag: "clean-op"`,
		)
		if cleanTargetAsEvalCalled {
			t.Fatalf("SingleFault invoked faulted eval after WantFn returned looser sentinel satisfied by clean TargetAs")
		}

		expectCheckFail(
			t,
			baseTemp,
			"SingleFault_CleanTargetAsNoopSUTMatchedCleanVerdict",
			law.SingleFault(
				assay.Just(3),
				law.Pure(func(int) error {
					return &cyclicTargetErr{Tag: "clean-op", Next: errBase}
				}),
				cleanTargetAs,
				law.ErrTarget(),
				[]law.Fault[int, error]{
					law.PureFault("stricter-than-clean-targetas", errors.Join(cleanTargetAs, errExtra), func(v int) int {
						return -v
					}),
				},
			),
			[]assay.Option{assay.WithChecks(1)},
			`matched clean baseline TargetAs[*law_test.cyclicTargetErr](&law_test.cyclicTargetErr{Tag: "clean-op"`,
		)
	}

	// 6 & 7. Dynamic 1 -> 2 and 2 -> 1 eligibility shrinking preserving fixed full-slice arm indices:
	for _, eligTC := range []struct {
		name      string
		arm0Name  string
		arm0Pre   func(int) bool
		deltaName string
		qualifyV  func(int) bool
	}{
		{
			name:      "SingleFault_Shrink1To2",
			arm0Name:  "low-only",
			arm0Pre:   func(v int) bool { return v <= 10 },
			deltaName: "high-delta",
			qualifyV:  func(fv int) bool { return fv > 10 },
		},
		{
			name:      "SingleFault_Shrink2To1",
			arm0Name:  "high-only",
			arm0Pre:   func(v int) bool { return v >= 10 },
			deltaName: "always-delta",
			qualifyV:  func(fv int) bool { return fv >= 10 },
		},
	} {
		var mu sync.Mutex
		firstFailV := -1
		prop := law.SingleFault(
			assay.Range(0, 60),
			law.Pure(func(x int) error {
				if x == -1 {
					return errFaultA
				}
				if x >= 10000 {
					v := (x - 10000) / 100
					delta := (x - 10000) % 100
					if v >= 3 && delta >= 7 {
						mu.Lock()
						if firstFailV < 0 {
							firstFailV = v
						}
						mu.Unlock()
						return nil
					}
					return errFaultB
				}
				return nil
			}),
			nil,
			fullErrDiff,
			[]law.Fault[int, error]{
				{
					Name:  eligTC.arm0Name,
					Pre:   eligTC.arm0Pre,
					Apply: func(_ *assay.T, _ int) int { return -1 },
					Want:  errFaultA,
				},
				{
					Name: eligTC.deltaName,
					Apply: func(at *assay.T, v int) int {
						delta := assay.Range(5, 50).Draw(at, "delta")
						return 10000 + v*100 + delta
					},
					Want: errFaultB,
				},
			},
		)
		findQualifiedSeedFailure(
			t,
			baseTemp,
			eligTC.name,
			64,
			prop,
			[]assay.Option{assay.WithChecks(60)},
			func() {
				mu.Lock()
				firstFailV = -1
				mu.Unlock()
			},
			func(string) bool {
				mu.Lock()
				defer mu.Unlock()
				return eligTC.qualifyV(firstFailV)
			},
			"SingleFault ("+eligTC.deltaName+"): eval(10307) matched clean baseline",
			"draw baseline = 3",
		)
	}

	// 8. Fault arm-index 1 -> 0 shrinking when both arms trigger a validator failure.
	{
		var mu sync.Mutex
		firstFailArm := ""
		shrinkArmProp := law.SingleFault(
			assay.Range(0, 40),
			law.Pure(func(x int) error {
				if x <= -1000 {
					v := (-x - 1000) / 10
					arm := (-x - 1000) % 10
					if v >= 4 {
						mu.Lock()
						if firstFailArm == "" {
							if arm == 0 {
								firstFailArm = "primary-arm"
							} else {
								firstFailArm = "secondary-arm"
							}
						}
						mu.Unlock()
						return nil
					}
					if arm == 0 {
						return errFaultA
					}
					return errFaultB
				}
				return nil
			}),
			nil,
			fullErrDiff,
			[]law.Fault[int, error]{
				{
					Name:  "primary-arm",
					Apply: func(_ *assay.T, v int) int { return -(1000 + v*10 + 0) },
					Want:  errFaultA,
				},
				{
					Name:  "secondary-arm",
					Apply: func(_ *assay.T, v int) int { return -(1000 + v*10 + 1) },
					Want:  errFaultB,
				},
			},
		)
		findQualifiedSeedFailure(
			t,
			baseTemp,
			"SingleFault_ShrinkArmIndex",
			64,
			shrinkArmProp,
			[]assay.Option{assay.WithChecks(40)},
			func() {
				mu.Lock()
				firstFailArm = ""
				mu.Unlock()
			},
			func(string) bool {
				mu.Lock()
				defer mu.Unlock()
				return firstFailArm == "secondary-arm"
			},
			"SingleFault (primary-arm): eval(-1040) matched clean baseline",
			"draw baseline = 4",
		)
	}

	// 9. Baseline-first ordering controls: diff(eval(v), clean) == "" is checked before Pre(v),
	//    0-eligible t.Discard, Apply(t, v), and t.Event(f.Name).
	errBadBaseline := errors.New("invalid-baseline")
	for _, ordTC := range []struct {
		name string
		pre  func(int) bool
		app  func(*assay.T, int) int
	}{
		{
			name: "ZeroEligiblePreFalse",
			pre:  func(int) bool { return false },
			app:  func(_ *assay.T, _ int) int { return -1 },
		},
		{
			name: "PreAndApplyPanic",
			pre:  func(int) bool { panic("must not run on invalid baseline") },
			app:  func(_ *assay.T, _ int) int { panic("must not run on invalid baseline") },
		},
		{
			name: "NilPreAndApplyPanics",
			pre:  nil,
			app:  func(_ *assay.T, _ int) int { panic("must not run on invalid baseline") },
		},
	} {
		stOrd, dOrd := expectCheckFail(
			t,
			baseTemp,
			"SingleFault_BaselineBefore_"+ordTC.name,
			law.SingleFault(
				assay.Just(99),
				law.Pure(func(int) error { return errBadBaseline }),
				nil,
				fullErrDiff,
				[]law.Fault[int, error]{{Name: "must-not-execute", Pre: ordTC.pre, Apply: ordTC.app, Want: errFaultA}},
			),
			[]assay.Option{assay.WithChecks(5), assay.WithShrinkTrials(0)},
			"SingleFault: baseline eval",
		)
		if stOrd.Discards != 0 || len(stOrd.Labels) != 0 || strings.Contains(dOrd, "must not run on invalid baseline") {
			t.Fatalf("baseline-before-%s stats=%+v diag=%s", ordTC.name, stOrd, dOrd)
		}
	}

	// 10. MakeFuzz and ASSAY_REPLAY consumer integration on SingleFault.
	{
		zeroEligibleFuzzHits := 0
		fuzzArmHits := map[string]int{}
		validSingleFaultProp := law.SingleFault(
			assay.Range(0, 2),
			law.Pure(multiValidator),
			nil,
			fullErrDiff,
			[]law.Fault[int, error]{
				{
					Name: "fuzz-arm-a",
					Pre: func(v int) bool {
						if v == 0 {
							zeroEligibleFuzzHits++
							return false
						}
						return true
					},
					Apply: func(at *assay.T, v int) int {
						fuzzArmHits["fuzz-arm-a"]++
						k := assay.Range(1, 3).Draw(at, "k")
						return -100 - v*10 - k
					},
					Want: errFaultA,
				},
				{
					Name: "fuzz-arm-b",
					Pre:  func(v int) bool { return v == 2 },
					Apply: func(at *assay.T, v int) int {
						fuzzArmHits["fuzz-arm-b"]++
						m := assay.Range(1, 2).Draw(at, "m")
						return -200 - v*10 - m
					},
					Want: errFaultB,
				},
			},
		)

		fuzzFn := assay.MakeFuzz(validSingleFaultProp)
		fuzzInputs := [][]byte{
			nil,
			{},
			{0},
			{1},
			{2},
			{2, 0, 32},
			{1, 2, 3, 4},
			{0xff, 0xff, 0xff, 0xff},
		}
		for b0 := range byte(8) {
			for b1 := range byte(4) {
				fuzzInputs = append(fuzzInputs, []byte{b0 * 31, b1 * 73, b0 ^ b1})
			}
		}
		for _, in := range fuzzInputs {
			fuzzFn(t, in)
			if t.Failed() {
				t.Fatalf("MakeFuzz(validSingleFaultProp) unexpectedly failed on input %x", in)
			}
		}
		if zeroEligibleFuzzHits == 0 || fuzzArmHits["fuzz-arm-a"] == 0 || fuzzArmHits["fuzz-arm-b"] == 0 {
			t.Fatalf("MakeFuzz corpus did not cover both 0-eligible Discard and >=1-eligible arms: zeroEligible=%d armHits=%v",
				zeroEligibleFuzzHits, fuzzArmHits)
		}

		// Failing SingleFault run on lawSpyTB -> extract ASSAY_REPLAY="assay1:..." token ->
		// replay via assay.WithEnv on a fresh lawSpyTB with the matching Name().
		var replayMu sync.Mutex
		observedTrials := 0
		observedArm := ""
		observedBaseline := -1
		observedDelta := -1

		replayProp := law.SingleFault(
			assay.Range(0, 20),
			law.Pure(func(x int) error {
				if x <= -100 {
					return errFaultA
				}
				if x >= 1000 {
					v := (x - 1000) / 100
					delta := (x - 1000) % 100
					if v >= 6 && delta >= 4 {
						return nil
					}
					return errFaultB
				}
				return nil
			}),
			nil,
			fullErrDiff,
			[]law.Fault[int, error]{
				{
					Name: "replay-arm-0",
					Pre:  func(v int) bool { return v >= 1 },
					Apply: func(_ *assay.T, v int) int {
						replayMu.Lock()
						observedTrials++
						observedArm = "replay-arm-0"
						observedBaseline = v
						observedDelta = 0
						replayMu.Unlock()
						return -100 - v
					},
					Want: errFaultA,
				},
				{
					Name: "replay-arm-1",
					Pre:  func(v int) bool { return v >= 5 },
					Apply: func(at *assay.T, v int) int {
						delta := assay.Range(1, 10).Draw(at, "delta")
						replayMu.Lock()
						observedTrials++
						observedArm = "replay-arm-1"
						observedBaseline = v
						observedDelta = delta
						replayMu.Unlock()
						return 1000 + v*100 + delta
					},
					Want: errFaultB,
				},
			},
		)

		const replayTestName = "TestSingleFaultReplay/Subcase"
		_, dInit := expectCheckFail(
			t,
			baseTemp,
			replayTestName,
			replayProp,
			[]assay.Option{assay.WithChecks(80), assay.WithSeed(19)},
			"SingleFault (replay-arm-1): eval(1604) matched clean baseline",
			"draw baseline = 6",
			"draw fault = 1604",
		)

		replayMu.Lock()
		observedTrials = 0
		observedArm = ""
		observedBaseline = -1
		observedDelta = -1
		replayMu.Unlock()

		stRep, _ := runExtractedReplayToken(
			t,
			baseTemp,
			replayTestName,
			dInit,
			replayProp,
			"SingleFault (replay-arm-1): eval(1604) matched clean baseline",
			"draw baseline = 6",
			"draw fault = 1604",
		)
		replayMu.Lock()
		gotTrials := observedTrials
		gotArm := observedArm
		gotBaseline := observedBaseline
		gotDelta := observedDelta
		replayMu.Unlock()

		if stRep.Labels["replay-arm-1"] != 1 || len(stRep.Labels) != 1 ||
			gotTrials != 1 || gotArm != "replay-arm-1" || gotBaseline != 6 || gotDelta != 4 {
			t.Fatalf("ASSAY_REPLAY SingleFault reproduction stats=%+v trials=%d arm=%q baseline=%d delta=%d",
				stRep, gotTrials, gotArm, gotBaseline, gotDelta)
		}
	}

	// 11. Distinct failure-site verdicts (outcome mismatch, clean-baseline match, WantFn clean-baseline match,
	//     and Fault.Post) stay isolated from one another across shrinking at baseline = 12.
	for _, vtc := range []struct {
		name        string
		wantFn      func(base, faulted int) string
		evalFaulted func(v int) string
		post        func(base, faulted int, got string) string
		wantVerdict string
	}{
		{
			name: "SingleFault_VerdictPreservedMismatch",
			wantFn: func(base, _ int) string {
				if base >= 8 && base < 12 {
					return "OK"
				}
				return "E_WANT"
			},
			evalFaulted: func(v int) string {
				if v >= 12 {
					return "E_WRONG"
				}
				if v >= 5 && v < 8 {
					return "OK"
				}
				return "E_WANT"
			},
			wantVerdict: "outcome mismatch",
		},
		{
			name: "SingleFault_VerdictPreservedCleanMatch",
			wantFn: func(base, _ int) string {
				if base >= 8 && base < 12 {
					return "OK"
				}
				return "E_WANT"
			},
			evalFaulted: func(v int) string {
				if v >= 12 {
					return "OK"
				}
				if v >= 5 && v < 8 {
					return "E_WRONG"
				}
				return "E_WANT"
			},
			wantVerdict: "matched clean baseline",
		},
		{
			name: "SingleFault_VerdictPreservedWantFnClean",
			wantFn: func(base, _ int) string {
				if base >= 12 {
					return "OK"
				}
				return "E_WANT"
			},
			evalFaulted: func(v int) string {
				if v >= 6 && v < 12 {
					return "E_WRONG"
				}
				if v >= 3 && v < 6 {
					return "OK"
				}
				return "E_WANT"
			},
			wantVerdict: `WantFn(12, -13) returned "OK" matching clean baseline "OK"`,
		},
		{
			name: "SingleFault_VerdictPreservedPost",
			wantFn: func(base, _ int) string {
				if base >= 9 && base < 12 {
					return "OK"
				}
				return "E_WANT"
			},
			evalFaulted: func(v int) string {
				if v >= 12 {
					return "E_WANT"
				}
				if v >= 6 && v < 9 {
					return "E_WRONG"
				}
				if v >= 3 && v < 6 {
					return "OK"
				}
				return "E_WANT"
			},
			post: func(base, _ int, _ string) string {
				if base >= 12 {
					return fmt.Sprintf("span coordinate %d out of bounds", base)
				}
				return ""
			},
			wantVerdict: "Post(-13) failed: span coordinate 12 out of bounds",
		},
	} {
		var mu sync.Mutex
		hitHigh := false
		prop := law.SingleFault(
			assay.Range(0, 40),
			law.Pure(func(x int) string {
				if x >= 0 {
					return "OK"
				}
				v := -x - 1
				if v >= 12 {
					mu.Lock()
					hitHigh = true
					mu.Unlock()
				}
				return vtc.evalFaulted(v)
			}),
			"OK",
			law.Equal[string](),
			[]law.Fault[int, string]{
				law.PureFaultFn("fault-verdict", func(v int) int {
					return -(v + 1)
				}, func(base, faulted int) string {
					mu.Lock()
					if base >= 12 {
						hitHigh = true
					}
					mu.Unlock()
					return vtc.wantFn(base, faulted)
				}).Check(vtc.post),
			},
		)
		findQualifiedSeedFailure(
			t,
			baseTemp,
			vtc.name,
			64,
			prop,
			[]assay.Option{assay.WithChecks(40)},
			func() {
				mu.Lock()
				hitHigh = false
				mu.Unlock()
			},
			func(d string) bool {
				mu.Lock()
				hi := hitHigh
				mu.Unlock()
				return hi && strings.Contains(d, vtc.wantVerdict)
			},
			"draw baseline = 12",
		)
	}

	// 12. 60-arm SingleFault table built with PureFault / When / Check + ErrTarget:
	//     100% convergence within <= 80 checks across Auto and WithSwarm, >12-arm Choice
	//     binary-search shrinking (47 -> 13), and single-arm ASSAY_REPLAY parity.
	const numArms = 60
	errCat := errors.New("60-arm-category")
	armSentinels := make([]error, numArms)
	faults60 := make([]law.Fault[int, error], numArms)
	for i := range numArms {
		armIdx := i
		sent := fmt.Errorf("arm-sentinel-%02d", armIdx)
		armSentinels[armIdx] = sent
		name := fmt.Sprintf("arm-%02d", armIdx)
		faults60[armIdx] = law.PureFault(name, errors.Join(errCat, sent), func(base int) int {
			return -(10000 + armIdx*100 + base)
		}).When(func(base int) bool {
			return base >= 0
		}).Check(func(base, faulted int, got error) string {
			var de *lawDomainErr
			if !errors.As(got, &de) || de.lo != faulted || de.hi != base {
				return fmt.Sprintf("coord mismatch: got %+v, want lo=%d hi=%d", de, faulted, base)
			}
			return ""
		})
	}
	eval60 := func(brokenArmA, brokenArmB, minFailBase int) func(*assay.T, int) error {
		return law.Pure(func(v int) error {
			if v >= 0 {
				return nil
			}
			enc := -v - 10000
			armIdx := enc / 100
			base := enc % 100
			if (armIdx == brokenArmA || armIdx == brokenArmB) && base >= minFailBase {
				return nil
			}
			return &lawDomainErr{
				field:    fmt.Sprintf("arm-%02d", armIdx),
				lo:       v,
				hi:       base,
				category: errCat,
				cause:    armSentinels[armIdx],
			}
		})
	}

	valid60Prop := law.SingleFault(assay.Range(0, 50), eval60(-1, -1, 0), nil, law.ErrTarget(), faults60)
	for seed := uint64(1); seed <= 8; seed++ {
		for _, mode := range []struct {
			name string
			opts []assay.Option
		}{
			{"Auto", []assay.Option{assay.WithChecks(80), assay.WithSeed(seed)}},
			{"WithSwarm", []assay.Option{assay.WithSwarm(), assay.WithChecks(80), assay.WithSeed(seed)}},
		} {
			st := expectCheckPass(t, baseTemp, fmt.Sprintf("SingleFault60_%s_Seed%d", mode.name, seed), valid60Prop, mode.opts...)
			if st.Checks != 80 || len(st.Labels) != numArms {
				t.Fatalf("60-arm SingleFault (%s, seed=%d) checks=%d reached=%d/%d",
					mode.name, seed, st.Checks, len(st.Labels), numArms)
			}
		}
	}

	expectCheckFail(
		t,
		baseTemp,
		"SingleFault60_Shrink47To13",
		law.SingleFault(assay.Range(0, 50), eval60(13, 47, 5), nil, law.ErrTarget(), faults60),
		[]assay.Option{assay.WithChecks(80), assay.WithSeed(3)},
		"SingleFault (arm-13): eval(-11305) matched clean baseline",
		"draw baseline = 5",
	)

	const replay60Name = "TestSingleFault60Replay/Arm47"
	shrink60OneArmProp := law.SingleFault(assay.Range(0, 50), eval60(47, -1, 6), nil, law.ErrTarget(), faults60)
	_, d47 := expectCheckFail(
		t,
		baseTemp,
		replay60Name,
		shrink60OneArmProp,
		[]assay.Option{assay.WithChecks(80), assay.WithSeed(5)},
		"SingleFault (arm-47): eval(-14706) matched clean baseline",
		"draw baseline = 6",
	)
	stRep60, _ := runExtractedReplayToken(
		t,
		baseTemp,
		replay60Name,
		d47,
		shrink60OneArmProp,
		"SingleFault (arm-47): eval(-14706) matched clean baseline",
	)
	if stRep60.Labels["arm-47"] != 1 {
		t.Fatalf("60-arm ASSAY_REPLAY labels = %+v, want arm-47=1", stRep60.Labels)
	}

	// 13. Mixed static PureFault (Want) + dynamic PureFaultFn (WantFn) + draw-bearing Fault{Apply, WantFn}
	//     table paired with ErrAs[*testCoordErr], WantFn precedence over Want, dynamic Want formatting
	//     when eval matches clean, WantFn-returning-clean pre-eval refusal, shrinking, and ASSAY_REPLAY.
	type sourceSpec struct {
		Path string
		Line int
	}
	specGen := assay.Custom(func(at *assay.T) sourceSpec {
		return sourceSpec{
			Path: "/" + assay.String(1, 6, assay.Alphabet("abc")).Draw(at, "seg"),
			Line: assay.Range(1, 20).Draw(at, "line"),
		}
	})
	var errStaticEmptyPath error = &testCoordErr{Kind: "empty-path", Path: "", Offset: 0}
	validateSourceSpec := func(s sourceSpec) error {
		if s.Path == "" {
			return fmt.Errorf("validate: %w", errStaticEmptyPath)
		}
		if s.Line <= 0 {
			return fmt.Errorf("validate: %w", &testCoordErr{Kind: "bad-line", Path: s.Path, Offset: s.Line})
		}
		return nil
	}
	mixedCoordFaults := []law.Fault[sourceSpec, error]{
		law.PureFault("static-empty-path", errStaticEmptyPath, func(s sourceSpec) sourceSpec {
			s.Path = ""
			return s
		}),
		law.PureFaultFn(
			"pure-negated-line",
			func(s sourceSpec) sourceSpec {
				s.Line = -s.Line
				return s
			},
			func(base, faulted sourceSpec) error {
				return &testCoordErr{Kind: "bad-line", Path: base.Path, Offset: faulted.Line}
			},
		),
		{
			Name: "drawn-line-underflow",
			Pre:  func(s sourceSpec) bool { return s.Line >= 2 },
			Apply: func(at *assay.T, s sourceSpec) sourceSpec {
				delta := assay.Range(0, 5).Draw(at, "delta")
				s.Line = -delta
				return s
			},
			// Set stale static Want alongside WantFn to prove WantFn takes precedence when non-nil.
			Want: &testCoordErr{Kind: "stale-static-want", Path: "/stale", Offset: 999},
			WantFn: func(base, faulted sourceSpec) error {
				return &testCoordErr{Kind: "bad-line", Path: base.Path, Offset: faulted.Line}
			},
		},
	}

	mixedValidProp := law.SingleFault(specGen, law.Pure(validateSourceSpec), nil, testCoordErrDiff(), mixedCoordFaults)
	for _, mode := range []struct {
		name string
		opts []assay.Option
	}{
		{"Auto", []assay.Option{assay.WithChecks(30), assay.WithSeed(11)}},
		{"WithSwarm", []assay.Option{assay.WithSwarm(), assay.WithChecks(30), assay.WithSeed(11)}},
	} {
		stMixed := expectCheckPass(t, baseTemp, "SingleFault_MixedWantAndWantFn_"+mode.name, mixedValidProp, mode.opts...)
		if len(stMixed.Labels) != 3 {
			t.Fatalf("mixed Want/WantFn (%s) reached labels = %+v, want 3 arms", mode.name, stMixed.Labels)
		}
	}

	// Dynamic WantFn returning clean fails immediately with its distinct verdict even when
	// eval(faulted) would have panicked or returned a non-clean error.
	evalCalledAfterCleanWantFn := false
	expectCheckFail(
		t,
		baseTemp,
		"SingleFault_DynamicWantFnReturningCleanStopsBeforeFaultedEval",
		law.SingleFault(
			assay.Range(1, 5),
			law.Pure(func(v int) error {
				if v < 0 {
					evalCalledAfterCleanWantFn = true
					return &testCoordErr{Kind: "non-clean", Path: "/x", Offset: v}
				}
				return nil
			}),
			nil,
			testCoordErrDiff(),
			[]law.Fault[int, error]{
				law.PureFaultFn(
					"accidental-clean-wantfn",
					func(v int) int { return -v },
					func(_, _ int) error { return nil },
				),
			},
		),
		[]assay.Option{assay.WithChecks(5), assay.WithShrinkTrials(0)},
		"SingleFault (accidental-clean-wantfn): WantFn(",
		"returned nil matching clean baseline nil",
	)
	if evalCalledAfterCleanWantFn {
		t.Fatalf("SingleFault invoked faulted eval after WantFn returned clean baseline")
	}

	// When eval(faulted) wrongly matches clean on a PureFaultFn arm, the diagnostic formats
	// the resolved dynamic want value rather than zero f.Want (<nil>).
	expectCheckFail(
		t,
		baseTemp,
		"SingleFault_CleanMatchDiagnosticFormatsResolvedWantFnTarget",
		law.SingleFault(
			assay.Just(sourceSpec{Path: "/cfg", Line: 7}),
			law.Pure(func(sourceSpec) error { return nil }),
			nil,
			testCoordErrDiff(),
			[]law.Fault[sourceSpec, error]{
				law.PureFaultFn(
					"negate-line",
					func(s sourceSpec) sourceSpec {
						s.Line = -s.Line
						return s
					},
					func(base, faulted sourceSpec) error {
						return &testCoordErr{Kind: "bad-line", Path: base.Path, Offset: faulted.Line}
					},
				),
			},
		),
		[]assay.Option{assay.WithChecks(1)},
		`matched clean baseline nil, want &law_test.testCoordErr{Kind: "bad-line", Path: "/cfg", Offset: -7}`,
	)

	// Shrinking + ASSAY_REPLAY across a mixed PureFault + PureFaultFn + drawn Fault{Apply, WantFn} table.
	const mixedReplayName = "TestSingleFaultMixedWantFnReplay/Subcase"
	mixedShrinkProp := law.SingleFault(
		specGen,
		law.Pure(func(s sourceSpec) error {
			if s.Path == "" {
				return errStaticEmptyPath
			}
			if s.Line <= 0 {
				// Bug: reports wrong Offset when Line <= -3 and len(Path) >= 3 ("/aa" or longer).
				if s.Line <= -3 && len(s.Path) >= 3 {
					return &testCoordErr{Kind: "bad-line", Path: s.Path, Offset: 0}
				}
				return &testCoordErr{Kind: "bad-line", Path: s.Path, Offset: s.Line}
			}
			return nil
		}),
		nil,
		testCoordErrDiff(),
		mixedCoordFaults,
	)
	_, dMixedShrink := expectCheckFail(
		t,
		baseTemp,
		mixedReplayName,
		mixedShrinkProp,
		[]assay.Option{assay.WithChecks(80), assay.WithSeed(19)},
		`Path: "/aa", Line: 3`,
		"Offset: 0",
		"Offset: -3",
	)
	stMixedRep, _ := runExtractedReplayToken(
		t,
		baseTemp,
		mixedReplayName,
		dMixedShrink,
		mixedShrinkProp,
		`Path: "/aa", Line: 3`,
		"Offset: 0",
		"Offset: -3",
	)
	if stMixedRep.Checks != 1 {
		t.Fatalf("mixed WantFn ASSAY_REPLAY Checks = %d, want 1", stMixedRep.Checks)
	}
}
