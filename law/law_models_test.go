package law_test

import (
	"bytes"
	"errors"
	"fmt"
	"math"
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
		failed, panicked, diag := runIsolatedCheck(baseTemp, emptyOK.name, emptyOK.prop, []assay.Option{assay.WithChecks(30), assay.WithSeed(11)})
		if failed || panicked {
			t.Fatalf("%s failed (panicked=%v): %s", emptyOK.name, panicked, diag)
		}
	}

	// Always-empty encoding (len(enc) == 0) negative controls: raw probe MUST still run and catch
	// non-canonical non-empty acceptance in Canonical and panics on empty and non-empty raw bytes in DecodeNoPanic!
	unitGen := assay.Just(struct{}{})
	fEmptyCan, pEmptyCan, _ := runIsolatedCheck(baseTemp, "Canonical_AlwaysEmptyCatchesNonCanonicalRaw",
		law.Canonical(unitGen, law.Codec[struct{}]{
			Encode: func(struct{}) ([]byte, error) { return []byte{}, nil },
			Decode: func([]byte) (struct{}, error) { return struct{}{}, nil },
		}),
		[]assay.Option{assay.WithChecks(10), assay.WithSeed(11)})
	if !fEmptyCan || pEmptyCan {
		t.Fatalf("Canonical on len(enc)==0 codec failed to probe non-empty raw bytes: failed=%v panicked=%v", fEmptyCan, pEmptyCan)
	}
	fEmptyDNP, pEmptyDNP, _ := runIsolatedCheck(baseTemp, "DecodeNoPanic_AlwaysEmptyCatchesRawPanic",
		law.DecodeNoPanic(unitGen, law.Codec[struct{}]{
			Encode: func(struct{}) ([]byte, error) { return []byte{}, nil },
			Decode: func(b []byte) (struct{}, error) {
				if len(b) == 0 {
					panic("empty-codec-zero-len-raw-boom")
				}
				return struct{}{}, nil
			},
		}),
		[]assay.Option{assay.WithChecks(10), assay.WithSeed(11)})
	if !fEmptyDNP || pEmptyDNP {
		t.Fatalf("DecodeNoPanic on len(enc)==0 codec failed to probe 0-byte raw slice: failed=%v panicked=%v", fEmptyDNP, pEmptyDNP)
	}
	fEmptyNonZeroDNP, pEmptyNonZeroDNP, _ := runIsolatedCheck(baseTemp, "DecodeNoPanic_AlwaysEmptyCatchesNonEmptyRawPanic",
		law.DecodeNoPanic(unitGen, law.Codec[struct{}]{
			Encode: func(struct{}) ([]byte, error) { return []byte{}, nil },
			Decode: func(b []byte) (struct{}, error) {
				if len(b) > 0 {
					panic("empty-codec-raw-boom")
				}
				return struct{}{}, nil
			},
		}),
		[]assay.Option{assay.WithChecks(10), assay.WithSeed(11)})
	if !fEmptyNonZeroDNP || pEmptyNonZeroDNP {
		t.Fatalf("DecodeNoPanic on len(enc)==0 codec failed to probe non-empty raw bytes: failed=%v panicked=%v", fEmptyNonZeroDNP, pEmptyNonZeroDNP)
	}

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
	// Because optU8Codec.Decode([]byte{}) returns (0, nil), the k=0 strict prefix
	// of a 2-byte frame [0xCC, 1] is accepted as a valid frame, which
	// TruncatedRefused must catch.
	failed, panicked, diag := runIsolatedCheck(baseTemp, "TruncatedRefused_CatchesEmptyPrefixAcceptance",
		law.TruncatedRefused(optGen, optU8Codec), []assay.Option{assay.MustExhaust(16)})
	if !failed || panicked || !strings.Contains(diag, "TruncatedRefused: Decode(enc[:0]=") {
		t.Fatalf("TruncatedRefused did not catch k=0 empty-prefix acceptance: failed=%v panicked=%v diag=%q",
			failed, panicked, diag)
	}

	// When v == 0 encodes to an empty slice (discarded by TruncatedRefused) and
	// v > 0 encodes to [0xCC, byte(v)], a decoder that rejects all 0-byte and
	// 1-byte inputs passes TruncatedRefused across all drawn values.
	strictNonEmptyDecode := law.Codec[int]{
		Encode: optU8Codec.Encode,
		Decode: func(b []byte) (int, error) {
			// Also attempts cap-snooping b[:cap(b)] to ensure cloneTight caps capacity at k!
			snooped := b[:cap(b)]
			if len(snooped) == 2 && snooped[0] == 0xCC {
				return int(snooped[1]), nil
			}
			return 0, errTestDecode
		},
	}
	failed, panicked, diag = runIsolatedCheck(baseTemp, "TruncatedRefused_DiscardsEmptyAndCapsPrefixCapacity",
		law.TruncatedRefused(optGen, strictNonEmptyDecode), []assay.Option{assay.MustExhaust(16)})
	if failed || panicked {
		t.Fatalf("TruncatedRefused with empty-discard + cap-snooping failed (panicked=%v): %s", panicked, diag)
	}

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
			// Buggy in-place mutation of caller buffer + wrong re-encode behavior if aliased:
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
		failed, panicked, diag = runIsolatedCheck(baseTemp, aliasLaw.name, aliasLaw.prop, []assay.Option{assay.WithChecks(25), assay.WithSeed(5)})
		if failed || panicked {
			t.Fatalf("%s failed (panicked=%v): %s", aliasLaw.name, panicked, diag)
		}
	}

	// Broken in-place-mutating zero-copy []byte RoundTrip & Canonical codecs MUST FAIL
	// (would falsely pass if law passed Encode's slice directly to Decode without cloning!):
	brokenAliasRoundTrip := law.Codec[[]byte]{
		Encode: func(x []byte) ([]byte, error) {
			// Zero-copy: returns caller's slice x directly!
			return x, nil
		},
		Decode: func(b []byte) ([]byte, error) {
			if len(b) > 0 {
				// Corrupts buffer in place and returns corrupted buffer!
				b[0] ^= 0xFF
			}
			return b, nil
		},
	}
	fAliasRT, pAliasRT, _ := runIsolatedCheck(baseTemp, "RoundTrip_CatchesZeroCopyMutatingDecode",
		law.RoundTrip(assay.Bytes(1, 4), brokenAliasRoundTrip, law.BytesEqual()),
		[]assay.Option{assay.WithChecks(10), assay.WithSeed(3)})
	if !fAliasRT || pAliasRT {
		t.Fatalf("RoundTrip failed to detect zero-copy in-place-mutating Decode: failed=%v panicked=%v", fAliasRT, pAliasRT)
	}

	fAliasCan, pAliasCan, _ := runIsolatedCheck(baseTemp, "Canonical_CatchesInPlaceProbeMutation",
		law.Canonical(assay.Bytes(1, 4), law.Codec[[]byte]{
			Encode: func(x []byte) ([]byte, error) { return bytes.Clone(x), nil },
			Decode: func(b []byte) ([]byte, error) {
				if len(b) > 0 {
					b[0] &= 0x7F // normalizes non-canonical high bit in place!
				}
				return bytes.Clone(b), nil
			},
		}),
		[]assay.Option{assay.WithChecks(20), assay.WithSeed(3)})
	if !fAliasCan || pAliasCan {
		t.Fatalf("Canonical failed to detect in-place probe normalization: failed=%v panicked=%v", fAliasCan, pAliasCan)
	}

	// Non-deterministic pooled scratch-buffer Encode in Canonical MUST FAIL
	// (would falsely pass if Canonical did not clone enc1 before calling Encode(x) the second time!):
	var canonicalPooledScratch [2]byte
	var canonicalPooledSeq byte
	fCanPool, pCanPool, dCanPool := runIsolatedCheck(baseTemp, "Canonical_CatchesPooledNonDeterministicEncode",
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
		[]assay.Option{assay.WithChecks(10), assay.WithSeed(5)})
	if !fCanPool || pCanPool || !strings.Contains(dCanPool, "Canonical: non-deterministic Encode") {
		t.Fatalf("Canonical failed to detect pooled non-deterministic Encode: failed=%v panicked=%v diag=%q",
			fCanPool, pCanPool, dCanPool)
	}

	// Pooled scratch-buffer Encode in OrderPreserving + spare-capacity sentinel guards in PrefixFree and TrailingGarbageRefused:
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
	fPool, pPool, dPool := runIsolatedCheck(baseTemp, "OrderPreserving_PooledEncodeBuffer",
		law.OrderPreserving(
			assay.Map(assay.Range(0, 1000), func(v int) uint16 { return uint16(v) }),
			pooledOrderCodec,
			cmpU16,
		),
		[]assay.Option{assay.WithChecks(25), assay.WithSeed(9)})
	if fPool || pPool {
		t.Fatalf("OrderPreserving failed on pooled scratch Encode (panicked=%v): %s", pPool, dPool)
	}

	var prefixArena [16]byte
	prefixArenaCodec := law.PrefixCodec[byte]{
		Encode: func(v byte) ([]byte, error) {
			prefixArena[0] = 0xAA
			prefixArena[1] = v
			prefixArena[2] = 0xEE // sentinel after len==2 inside spare capacity!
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
	fPA, pPA, dPA := runIsolatedCheck(baseTemp, "PrefixFree_NonAliasingConcatenation",
		law.PrefixFree(byteGen, prefixArenaCodec, law.Equal[byte]()),
		[]assay.Option{assay.WithChecks(25), assay.WithSeed(9)})
	if fPA || pPA {
		t.Fatalf("PrefixFree overwrote Encode spare capacity (panicked=%v): %s", pPA, dPA)
	}

	var trailingArena [16]byte
	trailingArenaCodec := law.Codec[byte]{
		Encode: func(v byte) ([]byte, error) {
			trailingArena[0] = 0xBB
			trailingArena[1] = v
			trailingArena[2] = 0xDD // sentinel in spare capacity!
			return trailingArena[:2], nil
		},
		Decode: func(b []byte) (byte, error) {
			if trailingArena[2] != 0xDD {
				// Falsely succeed on trailing garbage if spare capacity was overwritten by append(enc, suffix...)!
				return 0, nil
			}
			if len(b) != 2 || b[0] != 0xBB {
				return 0, errTestDecode
			}
			return b[1], nil
		},
	}
	fTA, pTA, dTA := runIsolatedCheck(baseTemp, "TrailingGarbageRefused_NonAliasingConcatenation",
		law.TrailingGarbageRefused(byteGen, trailingArenaCodec),
		[]assay.Option{assay.WithChecks(25), assay.WithSeed(9)})
	if fTA || pTA {
		t.Fatalf("TrailingGarbageRefused overwrote Encode spare capacity (panicked=%v): %s", pTA, dTA)
	}

	// 3. TotalOrder with comparator returning math.MinInt and math.MaxInt (never overflows -math.MinInt)
	//    plus the remaining 6 weak-order transitivity sign combinations on single-trial deterministic triples
	//    (complementing the strict <,< -> > cycle covered in law_laws_test.go).
	extremeSignCmp := func(a, b int) int {
		if a < b {
			return math.MinInt
		}
		if a > b {
			return math.MaxInt
		}
		return 0
	}
	failed, panicked, diag = runIsolatedCheck(baseTemp, "TotalOrder_MinIntMaxIntSigns",
		law.TotalOrder(assay.Range(-50, 50), extremeSignCmp, law.Equal[int]()),
		[]assay.Option{assay.WithChecks(50), assay.WithSeed(13)})
	if failed || panicked {
		t.Fatalf("TotalOrder with math.MinInt/MaxInt signs failed (panicked=%v): %s", panicked, diag)
	}

	// Single-trial deterministic triples verifying immediate detection of every weak-order transitivity breach
	// on (a=0, b=1, c=2) without relying on a later trial drawing a permuted triple:
	for _, trCase := range []struct {
		name string
		ab   int
		bc   int
		ac   int
	}{
		{"lt_eq_gives_eq", -1, 0, 0},
		{"eq_lt_gives_eq", 0, -1, 0},
		{"eq_eq_gives_lt", 0, 0, -1},
		{"gt_eq_gives_eq", 1, 0, 0},
		{"eq_gt_gives_eq", 0, 1, 0},
		{"gt_gt_gives_lt", 1, 1, -1},
	} {
		seqIdx := 0
		detTripleGen := assay.Custom(func(at *assay.T) int {
			_ = assay.Bool().Draw(at, "tick")
			v := seqIdx % 3
			seqIdx++
			return v
		})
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
				}
				return 0
			}
			if x < y {
				return lookup(x, y)
			}
			return -lookup(y, x)
		}
		f, p, d := runIsolatedCheck(baseTemp, "SingleTrialTransitivity_"+trCase.name,
			law.TotalOrder(detTripleGen, badCmp, nil),
			[]assay.Option{assay.WithChecks(1), assay.WithShrinkTrials(0)})
		wantFrag := fmt.Sprintf("cmp(0, 1)=%d, cmp(1, 2)=%d, cmp(0, 2)=%d", trCase.ab, trCase.bc, trCase.ac)
		if !f || p || !strings.Contains(d, "TotalOrder: transitivity violated") || !strings.Contains(d, wantFrag) {
			t.Fatalf("%s: failed=%v panicked=%v wantFrag=%q diag=%q", trCase.name, f, p, wantFrag, d)
		}
	}

	// Single-trial deterministic triples verifying reflexivity across all 3 draw slots (a, b, c)
	// and skew-symmetry across all 3 pairs ((a, b), (b, c), (a, c)):
	for _, pairCase := range []struct {
		name string
		cmp  func(int, int) int
		want string
	}{
		{
			name: "reflexivity_on_first_draw_a",
			cmp: func(x, y int) int {
				if x == 0 && y == 0 {
					return 1
				}
				return x - y
			},
			want: "TotalOrder: reflexivity violated",
		},
		{
			name: "reflexivity_on_second_draw_b",
			cmp: func(x, y int) int {
				if x == 1 && y == 1 {
					return 1
				}
				return x - y
			},
			want: "TotalOrder: reflexivity violated",
		},
		{
			name: "reflexivity_on_third_draw_c",
			cmp: func(x, y int) int {
				if x == 2 && y == 2 {
					return -1
				}
				return x - y
			},
			want: "TotalOrder: reflexivity violated",
		},
		{
			name: "skew_symmetry_on_ab",
			cmp: func(x, y int) int {
				if (x == 0 && y == 1) || (x == 1 && y == 0) {
					return 1
				}
				return x - y
			},
			want: "TotalOrder: skew-symmetry violated",
		},
		{
			name: "skew_symmetry_on_bc",
			cmp: func(x, y int) int {
				if (x == 1 && y == 2) || (x == 2 && y == 1) {
					return 1
				}
				return x - y
			},
			want: "TotalOrder: skew-symmetry violated",
		},
		{
			name: "skew_symmetry_on_ac",
			cmp: func(x, y int) int {
				if (x == 0 && y == 2) || (x == 2 && y == 0) {
					return -1
				}
				return x - y
			},
			want: "TotalOrder: skew-symmetry violated",
		},
	} {
		idx := 0
		detGen := assay.Custom(func(at *assay.T) int {
			_ = assay.Bool().Draw(at, "tick")
			v := idx % 3
			idx++
			return v
		})
		f, p, d := runIsolatedCheck(baseTemp, "SingleTrialOrder_"+pairCase.name,
			law.TotalOrder(detGen, pairCase.cmp, nil),
			[]assay.Option{assay.WithChecks(1), assay.WithShrinkTrials(0)})
		if !f || p || !strings.Contains(d, pairCase.want) {
			t.Fatalf("%s: failed=%v panicked=%v diag=%q", pairCase.name, f, p, d)
		}
	}

	// 4. DifferentialErr skips valDiff whenever either gotErr != nil or wantErr != nil
	//    (even under a custom permissive ErrDiff returning "" on one-sided errors).
	permissiveErrDiff := law.ErrDiff(func(_, _ error) string { return "" })
	for _, side := range []string{"both-err", "got-err-only", "want-err-only"} {
		f, p, d := runIsolatedCheck(baseTemp, "DifferentialErr_SkipValDiff_"+side,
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
			[]assay.Option{assay.MustExhaust(10)},
		)
		if f || p {
			t.Fatalf("DifferentialErr(%s) called valDiff when an error was non-nil (panicked=%v): %s", side, p, d)
		}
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

	var orderSeq int
	orderDetGen := assay.Custom(func(at *assay.T) taggedVal {
		_ = assay.Bool().Draw(at, "tick")
		tags := [3]string{"first", "second", "third"}
		vals := [3]int{1, 1, 2}
		i := orderSeq % 3
		orderSeq++
		return taggedVal{val: vals[i], tag: tags[i]}
	})

	var strSeq int
	strDetGen := assay.Custom(func(at *assay.T) string {
		_ = assay.Bool().Draw(at, "tick")
		items := [3]string{"a", "b", "c"}
		i := strSeq % 3
		strSeq++
		return items[i]
	})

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
					case got == "want-arm" && want == "clean-ref":
						return "distinct-at-construction"
					case got == "clean-ref" && want == "want-arm":
						return ""
					case got == "eval-baseline" && want == "clean-ref":
						return ""
					case got == "eval-fault" && want == "clean-ref":
						return "distinct-from-clean"
					case got == "clean-ref" && want == "eval-fault":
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
	} {
		orderSeq = 0
		strSeq = 0
		f, p, d := runIsolatedCheck(baseTemp, "DirectionalOrder_"+dirLaw.name, dirLaw.prop, dirLaw.opts)
		if f || p {
			t.Fatalf("%s failed (panicked=%v): %s", dirLaw.name, p, d)
		}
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
	stClone, fClone, pClone, dClone := runIsolatedCheckStats(
		baseTemp,
		"SingleFault_DefensiveClone",
		clonedProp,
		[]assay.Option{assay.MustExhaust(16)},
	)
	if fClone || pClone || !stClone.Exhausted || stClone.Checks != 4 || stClone.Discards != 0 ||
		stClone.Labels["arm-0"] != 2 || stClone.Labels["arm-1"] != 2 || stClone.Labels["mutated-after-ctor"] != 0 {
		t.Fatalf("SingleFault defensive clone mismatch: failed=%v panicked=%v stats=%+v diag=%s",
			fClone, pClone, stClone, dClone)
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
	stOne, fOne, pOne, dOne := runIsolatedCheckStats(
		baseTemp,
		"SingleFault_OneArmMustExhaust",
		oneFaultProp,
		[]assay.Option{assay.MustExhaust(16)},
	)
	if fOne || pOne || !stOne.Exhausted || stOne.Checks != 6 || stOne.Discards != 1 || stOne.Labels["only-positive"] != 6 {
		t.Fatalf("1-fault SingleFault MustExhaust mismatch: failed=%v panicked=%v stats=%+v diag=%s",
			fOne, pOne, stOne, dOne)
	}

	// 3. Multi-fault SingleFault (len(faults) == 3) under MustExhaust across 0, 1, and 3 eligible arms:
	//    - v == 0: 0 eligible arms -> 1 discard.
	//    - v == 1: 1 eligible arm (fault-a draws k in {1, 2}) -> 2 passing leaves.
	//    - v == 2: 3 eligible arms (fault-a: 2 leaves, fault-b: 1 leaf, fault-c: 2 leaves) -> 5 passing leaves.
	multiValidator := func(v int) error {
		switch {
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
	stMulti, fMulti, pMulti, dMulti := runIsolatedCheckStats(
		baseTemp,
		"SingleFault_MultiArmMustExhaust",
		multiExhaustProp,
		[]assay.Option{assay.MustExhaust(32)},
	)
	if fMulti || pMulti || !stMulti.Exhausted || stMulti.Checks != 7 || stMulti.Discards != 1 ||
		stMulti.Labels["fault-a"] != 4 || stMulti.Labels["fault-b"] != 1 || stMulti.Labels["fault-c"] != 2 {
		t.Fatalf("3-fault SingleFault MustExhaust mismatch: failed=%v panicked=%v stats=%+v diag=%s",
			fMulti, pMulti, stMulti, dMulti)
	}

	// 4. Multi-fault SingleFault under WithSwarm() masking eligible arms while never selecting 0-weight arms.
	swarmProp := law.SingleFault(
		assay.Range(0, 20),
		law.Pure(func(v int) error {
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
		}),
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
	stSwarm, fSwarm, pSwarm, dSwarm := runIsolatedCheckStats(
		baseTemp,
		"SingleFault_WithSwarm",
		swarmProp,
		[]assay.Option{
			assay.WithSwarm(),
			assay.WithChecks(80),
			assay.WithSeed(17),
		},
	)
	if fSwarm || pSwarm || stSwarm.Checks != 80 {
		t.Fatalf("SingleFault WithSwarm failed=%v panicked=%v stats=%+v diag=%s",
			fSwarm, pSwarm, stSwarm, dSwarm)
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
		fUnr, pUnr, dUnr := runIsolatedCheck(
			baseTemp,
			"SingleFault_AutoRequireReached_"+reachCase.name,
			unreachedSecondArmProp,
			reachCase.opts,
		)
		if !fUnr || pUnr || !strings.Contains(dUnr, `RequireReached("dead-arm-2")`) {
			t.Fatalf("SingleFault automatic arm reachability (%s) failed=%v panicked=%v, want RequireReached(\"dead-arm-2\"):\n%s",
				reachCase.name, fUnr, pUnr, dUnr)
		}
	}

	// 5. Permissive custom Diff returning "" on both (got, clean) and (got, f.Want)
	//    (while distinguishing f.Want from clean at construction) still fails the trial
	//    because diff(got, clean) == "" is checked before diff(got, f.Want).
	permissiveOutcomeDiff := law.Diff[string](func(got, want string) string {
		if got == "want-distinct" && want == "clean" {
			return "distinct"
		}
		return ""
	})
	fPerm, pPerm, dPerm := runIsolatedCheck(
		baseTemp,
		"SingleFault_PermissiveDiffStillRejectsCleanMatchingOutcome",
		law.SingleFault(
			assay.Just(1),
			law.Pure(func(int) string { return "ambiguous-outcome" }),
			"clean",
			permissiveOutcomeDiff,
			[]law.Fault[int, string]{
				{
					Name:  "accepted-fault",
					Apply: func(_ *assay.T, _ int) int { return -1 },
					Want:  "want-distinct",
				},
			},
		),
		[]assay.Option{assay.WithChecks(1)},
	)
	if !fPerm || pPerm || !strings.Contains(dPerm, "matched clean baseline") {
		t.Fatalf("SingleFault with permissive Diff did not fail with clean-baseline match: failed=%v panicked=%v diag=%s",
			fPerm, pPerm, dPerm)
	}

	// 6. Dynamic 1 -> 2 eligibility shrinking:
	//    At large baseline v > 10, only faults[1] ("high-delta") is eligible (1 eligible arm).
	//    When baseline shrinks into v <= 10, faults[0] ("low-only") becomes eligible too (2 eligible arms),
	//    and fixed full-slice arm indices preserve faults[1] and its drawn delta parameter all the way
	//    to minimal baseline = 3 and delta = 7 (faulted = 10000 + 3*100 + 7 = 10307).
	{
		var mu sync.Mutex
		firstFailV := -1
		shrink1To2Prop := law.SingleFault(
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
					Name:  "low-only",
					Pre:   func(v int) bool { return v <= 10 },
					Apply: func(_ *assay.T, _ int) int { return -1 },
					Want:  errFaultA,
				},
				{
					Name: "high-delta",
					Apply: func(at *assay.T, v int) int {
						delta := assay.Range(5, 50).Draw(at, "delta")
						return 10000 + v*100 + delta
					},
					Want: errFaultB,
				},
			},
		)
		var chosenSeed uint64
		var diag1To2 string
		for seed := uint64(1); seed <= 64; seed++ {
			mu.Lock()
			firstFailV = -1
			mu.Unlock()
			f, p, d := runIsolatedCheck(baseTemp, "SingleFault_Shrink1To2", shrink1To2Prop, []assay.Option{
				assay.WithChecks(60),
				assay.WithSeed(seed),
			})
			if !f || p {
				t.Fatalf("seed=%d SingleFault_Shrink1To2 expected failure, got failed=%v panicked=%v diag=%s", seed, f, p, d)
			}
			mu.Lock()
			fv := firstFailV
			mu.Unlock()
			if fv > 10 {
				chosenSeed = seed
				diag1To2 = d
				break
			}
		}
		if chosenSeed == 0 {
			t.Fatal("failed to find seed with initial failing witness in 1-eligible regime (v > 10)")
		}
		if !strings.Contains(diag1To2, "SingleFault (high-delta): eval(10307) matched clean baseline") ||
			!strings.Contains(diag1To2, "draw baseline = 3") {
			t.Fatalf("seed=%d SingleFault 1->2 eligibility shrink did not reach minimal baseline=3, delta=7 (10307):\n%s",
				chosenSeed, diag1To2)
		}
	}

	// 7. Dynamic 2 -> 1 eligibility shrinking:
	//    At large baseline v >= 10, both faults[0] ("high-only") and faults[1] ("always-delta")
	//    are eligible (2 eligible arms). When baseline shrinks below 10, faults[0] becomes ineligible
	//    (1 eligible arm), and fixed full-slice arm indices preserve faults[1] and its drawn delta
	//    parameter all the way to minimal baseline = 3 and delta = 7 (10307).
	{
		var mu sync.Mutex
		firstFailV := -1
		shrink2To1Prop := law.SingleFault(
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
					Name:  "high-only",
					Pre:   func(v int) bool { return v >= 10 },
					Apply: func(_ *assay.T, _ int) int { return -1 },
					Want:  errFaultA,
				},
				{
					Name: "always-delta",
					Apply: func(at *assay.T, v int) int {
						delta := assay.Range(5, 50).Draw(at, "delta")
						return 10000 + v*100 + delta
					},
					Want: errFaultB,
				},
			},
		)
		var chosenSeed uint64
		var diag2To1 string
		for seed := uint64(1); seed <= 64; seed++ {
			mu.Lock()
			firstFailV = -1
			mu.Unlock()
			f, p, d := runIsolatedCheck(baseTemp, "SingleFault_Shrink2To1", shrink2To1Prop, []assay.Option{
				assay.WithChecks(60),
				assay.WithSeed(seed),
			})
			if !f || p {
				t.Fatalf("seed=%d SingleFault_Shrink2To1 expected failure, got failed=%v panicked=%v diag=%s", seed, f, p, d)
			}
			mu.Lock()
			fv := firstFailV
			mu.Unlock()
			if fv >= 10 {
				chosenSeed = seed
				diag2To1 = d
				break
			}
		}
		if chosenSeed == 0 {
			t.Fatal("failed to find seed with initial failing witness in 2-eligible regime (v >= 10)")
		}
		if !strings.Contains(diag2To1, "SingleFault (always-delta): eval(10307) matched clean baseline") ||
			!strings.Contains(diag2To1, "draw baseline = 3") {
			t.Fatalf("seed=%d SingleFault 2->1 eligibility shrink did not reach minimal baseline=3, delta=7 (10307):\n%s",
				chosenSeed, diag2To1)
		}
	}

	// 8. Fault arm-index 1 -> 0 shrinking when both arms trigger a validator failure:
	//    When an initial witness fails on arm 1 ("secondary-arm") and arm 0 ("primary-arm")
	//    also fails for v >= 4, shrinking minimizes both baseline to 4 and arm index 1 -> 0.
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
		var chosenSeed uint64
		var diagArm string
		for seed := uint64(1); seed <= 64; seed++ {
			mu.Lock()
			firstFailArm = ""
			mu.Unlock()
			f, p, d := runIsolatedCheck(baseTemp, "SingleFault_ShrinkArmIndex", shrinkArmProp, []assay.Option{
				assay.WithChecks(40),
				assay.WithSeed(seed),
			})
			if !f || p {
				t.Fatalf("seed=%d SingleFault_ShrinkArmIndex expected failure, got failed=%v panicked=%v diag=%s", seed, f, p, d)
			}
			mu.Lock()
			fa := firstFailArm
			mu.Unlock()
			if fa == "secondary-arm" {
				chosenSeed = seed
				diagArm = d
				break
			}
		}
		if chosenSeed == 0 {
			t.Fatal("failed to find seed with initial failing witness on secondary-arm")
		}
		if !strings.Contains(diagArm, "SingleFault (primary-arm): eval(-1040) matched clean baseline") ||
			!strings.Contains(diagArm, "draw baseline = 4") {
			t.Fatalf("seed=%d SingleFault arm-index shrink did not reach primary-arm at baseline=4 (-1040):\n%s",
				chosenSeed, diagArm)
		}
	}

	// 9. Baseline-first ordering controls: diff(eval(v), clean) == "" is checked before Pre(v),
	//    0-eligible t.Discard, Apply(t, v), and t.Event(f.Name).
	errBadBaseline := errors.New("invalid-baseline")
	{
		// 9a. Invalid baseline where Pre(v) returns false (0 eligible faults):
		//     must fail baseline evaluation immediately with 0 discards and 0 labels.
		stOrderDiscard, fOrderDiscard, pOrderDiscard, dOrderDiscard := runIsolatedCheckStats(
			baseTemp,
			"SingleFault_BaselineBeforePreAndZeroEligibleDiscard",
			law.SingleFault(
				assay.Just(99),
				law.Pure(func(int) error { return errBadBaseline }),
				nil,
				fullErrDiff,
				[]law.Fault[int, error]{
					{
						Name:  "ineligible-on-invalid-baseline",
						Pre:   func(int) bool { return false },
						Apply: func(_ *assay.T, _ int) int { return -1 },
						Want:  errFaultA,
					},
				},
			),
			[]assay.Option{assay.WithChecks(5), assay.WithShrinkTrials(0)},
		)
		if !fOrderDiscard || pOrderDiscard || stOrderDiscard.Discards != 0 || len(stOrderDiscard.Labels) != 0 ||
			!strings.Contains(dOrderDiscard, "SingleFault: baseline eval") {
			t.Fatalf("baseline-before-discard control mismatch: failed=%v panicked=%v stats=%+v diag=%s",
				fOrderDiscard, pOrderDiscard, stOrderDiscard, dOrderDiscard)
		}

		// 9b. Invalid baseline where Pre(v) and Apply(t, v) both panic if invoked
		//     (plus a Pre == nil arm whose Apply panics if invoked):
		//     must fail baseline evaluation before Pre, Apply, or Event runs.
		for _, tc := range []struct {
			name string
			pre  func(int) bool
		}{
			{
				name: "PreAndApplyPanic",
				pre:  func(int) bool { panic("must not run on invalid baseline") },
			},
			{
				name: "NilPreAndApplyPanics",
				pre:  nil,
			},
		} {
			stOrderPanic, fOrderPanic, pOrderPanic, dOrderPanic := runIsolatedCheckStats(
				baseTemp,
				"SingleFault_BaselineBefore"+tc.name,
				law.SingleFault(
					assay.Just(99),
					law.Pure(func(int) error { return errBadBaseline }),
					nil,
					fullErrDiff,
					[]law.Fault[int, error]{
						{
							Name:  "must-not-execute",
							Pre:   tc.pre,
							Apply: func(_ *assay.T, _ int) int { panic("must not run on invalid baseline") },
							Want:  errFaultA,
						},
					},
				),
				[]assay.Option{assay.WithChecks(5), assay.WithShrinkTrials(0)},
			)
			if !fOrderPanic || pOrderPanic || stOrderPanic.Discards != 0 || len(stOrderPanic.Labels) != 0 ||
				!strings.Contains(dOrderPanic, "SingleFault: baseline eval") ||
				strings.Contains(dOrderPanic, "must not run on invalid baseline") {
				t.Fatalf("baseline-before-%s control mismatch: failed=%v panicked=%v stats=%+v diag=%s",
					tc.name, fOrderPanic, pOrderPanic, stOrderPanic, dOrderPanic)
			}
		}
	}

	// 10. MakeFuzz and ASSAY_REPLAY consumer integration on SingleFault.
	{
		zeroEligibleFuzzHits := 0
		fuzzArmHits := map[string]int{}
		validSingleFaultProp := law.SingleFault(
			assay.Range(0, 2),
			law.Pure(func(v int) error {
				switch {
				case v <= -200:
					return errFaultB
				case v <= -100:
					return errFaultA
				default:
					return nil
				}
			}),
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
		_, fInit, pInit, dInit := runIsolatedCheckStats(
			baseTemp,
			replayTestName,
			replayProp,
			[]assay.Option{assay.WithChecks(80), assay.WithSeed(19)},
		)
		if !fInit || pInit ||
			!strings.Contains(dInit, "SingleFault (replay-arm-1): eval(1604) matched clean baseline") ||
			!strings.Contains(dInit, "draw baseline = 6") ||
			!strings.Contains(dInit, "draw fault = 1604") {
			t.Fatalf("initial SingleFault run before ASSAY_REPLAY mismatch: failed=%v panicked=%v diag=%s",
				fInit, pInit, dInit)
		}

		_, afterPrefix, hasPrefix := strings.Cut(dInit, `ASSAY_REPLAY="`)
		tok, _, hasCloseQuote := strings.Cut(afterPrefix, `"`)
		if !hasPrefix || !hasCloseQuote || !strings.HasPrefix(tok, "assay1:") {
			t.Fatalf("failed to extract ASSAY_REPLAY=\"assay1:...\" token from diagnostic:\n%s", dInit)
		}

		replayMu.Lock()
		observedTrials = 0
		observedArm = ""
		observedBaseline = -1
		observedDelta = -1
		replayMu.Unlock()

		stRep, fRep, pRep, dRep := runIsolatedCheckStats(
			baseTemp,
			replayTestName,
			replayProp,
			[]assay.Option{
				assay.WithEnv(func(key string) (string, bool) {
					if key == "ASSAY_REPLAY" {
						return tok, true
					}
					return "", false
				}),
			},
		)
		replayMu.Lock()
		gotTrials := observedTrials
		gotArm := observedArm
		gotBaseline := observedBaseline
		gotDelta := observedDelta
		replayMu.Unlock()

		if !fRep || pRep || stRep.Checks != 1 || stRep.ShrinkTrials != 0 || stRep.Discards != 0 ||
			stRep.Labels["replay-arm-1"] != 1 || len(stRep.Labels) != 1 ||
			gotTrials != 1 || gotArm != "replay-arm-1" || gotBaseline != 6 || gotDelta != 4 ||
			!strings.Contains(dRep, "SingleFault (replay-arm-1): eval(1604) matched clean baseline") ||
			!strings.Contains(dRep, "draw baseline = 6") ||
			!strings.Contains(dRep, "draw fault = 1604") {
			t.Fatalf("ASSAY_REPLAY SingleFault reproduction mismatch: failed=%v panicked=%v stats=%+v trials=%d arm=%q baseline=%d delta=%d diag=%s",
				fRep, pRep, stRep, gotTrials, gotArm, gotBaseline, gotDelta, dRep)
		}
	}

	// 11. Distinct failure-site verdicts between clean-baseline match (diff(got, clean) == "")
	//     and expected-outcome mismatch (diff(got, f.Want) != "") are preserved across shrinking.
	{
		// 11a. Initial failure at v >= 12 is outcome mismatch ("E_WRONG" vs "E_WANT"), while
		//      5 <= v < 12 returns clean ("OK"). Shrinking must preserve the outcome-mismatch
		//      verdict and stop at draw baseline = 12 without crossing into v = 5.
		var muA sync.Mutex
		hitHighA := false
		verdictMismatchProp := law.SingleFault(
			assay.Range(0, 40),
			law.Pure(func(x int) string {
				if x >= 0 {
					return "OK"
				}
				v := -x - 1
				if v >= 12 {
					muA.Lock()
					hitHighA = true
					muA.Unlock()
					return "E_WRONG"
				}
				if v >= 5 {
					return "OK"
				}
				return "E_WANT"
			}),
			"OK",
			law.Equal[string](),
			[]law.Fault[int, string]{
				{
					Name:  "fault-verdict",
					Apply: func(_ *assay.T, v int) int { return -(v + 1) },
					Want:  "E_WANT",
				},
			},
		)
		var diagMis string
		foundMis := false
		for seed := uint64(1); seed <= 64; seed++ {
			muA.Lock()
			hitHighA = false
			muA.Unlock()
			f, p, d := runIsolatedCheck(baseTemp, "SingleFault_VerdictPreservedMismatch", verdictMismatchProp, []assay.Option{
				assay.WithChecks(40),
				assay.WithSeed(seed),
			})
			if !f || p {
				t.Fatalf("seed=%d expected failure, got failed=%v panicked=%v", seed, f, p)
			}
			muA.Lock()
			hi := hitHighA
			muA.Unlock()
			if hi && strings.Contains(d, "outcome mismatch") {
				foundMis = true
				diagMis = d
				break
			}
		}
		if !foundMis || !strings.Contains(diagMis, "draw baseline = 12") {
			t.Fatalf("SingleFault outcome-mismatch verdict did not stay isolated from clean-baseline match at baseline=12:\n%s", diagMis)
		}

		// 11b. Converse direction: v >= 12 returns clean ("OK"), while 5 <= v < 12 returns
		//      "E_WRONG". Shrinking from v >= 12 must preserve clean-baseline-match verdict at baseline = 12.
		var muB sync.Mutex
		hitHighB := false
		verdictCleanProp := law.SingleFault(
			assay.Range(0, 40),
			law.Pure(func(x int) string {
				if x >= 0 {
					return "OK"
				}
				v := -x - 1
				if v >= 12 {
					muB.Lock()
					hitHighB = true
					muB.Unlock()
					return "OK"
				}
				if v >= 5 {
					return "E_WRONG"
				}
				return "E_WANT"
			}),
			"OK",
			law.Equal[string](),
			[]law.Fault[int, string]{
				{
					Name:  "fault-verdict",
					Apply: func(_ *assay.T, v int) int { return -(v + 1) },
					Want:  "E_WANT",
				},
			},
		)
		var diagCln string
		foundCln := false
		for seed := uint64(1); seed <= 64; seed++ {
			muB.Lock()
			hitHighB = false
			muB.Unlock()
			f, p, d := runIsolatedCheck(baseTemp, "SingleFault_VerdictPreservedCleanMatch", verdictCleanProp, []assay.Option{
				assay.WithChecks(40),
				assay.WithSeed(seed),
			})
			if !f || p {
				t.Fatalf("seed=%d expected failure, got failed=%v panicked=%v", seed, f, p)
			}
			muB.Lock()
			hi := hitHighB
			muB.Unlock()
			if hi && strings.Contains(d, "matched clean baseline") {
				foundCln = true
				diagCln = d
				break
			}
		}
		if !foundCln || !strings.Contains(diagCln, "draw baseline = 12") {
			t.Fatalf("SingleFault clean-baseline-match verdict did not stay isolated from outcome mismatch at baseline=12:\n%s", diagCln)
		}
	}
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
	// sharedAddrDiamond promotes (*ptrElemNode).Equal on *sharedAddrDiamond at
	// depth 2 via sharedPtrMid, shadowing depth-3 sharedPtrHolder.*sharedPtrMid.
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

type identFormatKey struct {
	id int
}

func TestEqualerAddressabilitySiblingsNilWantAndFormatValueModels(t *testing.T) {
	eqDiff := law.Equaler[equalerNode]()
	iv8 := intNode(8)

	// 1. Addressability transitions across pointer roots, value roots crossing embedded pointers,
	//    interface-unwrapped pointer structs, and shared-mid diamonds:
	auditDiffDuality(t, "Equaler_AddressabilityDiamonds", eqDiff,
		[][2]equalerNode{
			// Value root outerPtrToPtrViaAddr (rootAddr=false) transitions to addr=true across *derivedPtrElemNode:
			{outerPtrToPtrViaAddr{}, outerPtrToPtrViaAddr{}},
			{
				outerPtrToPtrViaAddr{&derivedPtrElemNode{ptrElemNode{v: 5}}},
				outerPtrToPtrViaAddr{&derivedPtrElemNode{ptrElemNode{v: 5}}},
			},
			// Value root structWithEmbeddedIface (rootAddr=false) unwraps equalerNode to *addrShallowVsDeep (rootAddr=true),
			// where depth-1 (*ptrElemNode).Equal shadows depth-2 *intNode (even when *intNode is nil!):
			{
				structWithEmbeddedIface{equalerNode: &addrShallowVsDeep{ptrElemNode: ptrElemNode{v: 5}}},
				structWithEmbeddedIface{equalerNode: &addrShallowVsDeep{ptrElemNode: ptrElemNode{v: 5}, structWithPtrToValNode: structWithPtrToValNode{intNode: &iv8}}},
			},
			// Shared-mid diamond on *sharedAddrDiamond: depth-2 sharedPtrMid.ptrElemNode shadows depth-3 sharedPtrHolder.*sharedPtrMid:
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
				outerPtrToPtrViaAddr{},
				outerPtrToPtrViaAddr{&derivedPtrElemNode{ptrElemNode{v: 5}}},
			},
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

	// 2. Callable got vs untyped nil and typed-nil want MUST invoke got.Equal(want) directly!
	var typedNilAccept equalerNode = (*nilAcceptingNode)(nil)
	auditDiffDuality(t, "Equaler_CallableGotWithNilWant", eqDiff,
		[][2]equalerNode{
			{nilAcceptingNode{empty: true}, nil},
			{nilAcceptingNode{empty: true}, typedNilAccept},
			{nilAcceptingNode{empty: true}, nilAcceptingNode{empty: true}},
			{typedNilAccept, (*nilAcceptingNode)(nil)},
		},
		[][2]equalerNode{
			{nilAcceptingNode{empty: false}, nil},
			{nilAcceptingNode{empty: false}, typedNilAccept},
			// Reverse direction: got is uncallable nil while want is callable non-nil!
			{nil, nilAcceptingNode{empty: true}},
			{typedNilAccept, nilAcceptingNode{empty: true}},
		},
	)

	// 3. Non-nil enclosing structs with equal vs differing vs uncomparable sibling fields
	//    across direct structs, pointers, nested value/pointer chains, interface unwraps,
	//    unexported fields, arrays, interfaces, and Go 1.25 [0]struct{ F []int } zero-length arrays!
	auditDiffDuality(t, "Equaler_UncallableSiblingsMatrix", eqDiff,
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
			// Differing unexported scalar sibling field:
			{
				unexportedSibNode{secret: 1},
				unexportedSibNode{secret: 2},
			},
			// Differing unexported fixed array:
			{
				unexportedSibNode{fixed: [2]int{1, 2}},
				unexportedSibNode{fixed: [2]int{1, 3}},
			},
			// Uncomparable dynamic slice inside [2]any:
			{
				unexportedSibNode{dynArr: [2]any{1, []int{1}}},
				unexportedSibNode{dynArr: [2]any{1, []int{1}}},
			},
			// Uncomparable dynamic slice inside any (either side):
			{
				unexportedSibNode{dyn: []int{1}},
				unexportedSibNode{dyn: 1},
			},
			{
				unexportedSibNode{dyn: 1},
				unexportedSibNode{dyn: []int{1}},
			},
			// Go 1.25 [0]struct{ F []int } boxed inside any AND as a direct struct field:
			{
				unexportedSibNode{dyn: [0]zeroLenUncompElem{}},
				unexportedSibNode{dyn: [0]zeroLenUncompElem{}},
			},
			{
				zeroLenArraySibNode{},
				zeroLenArraySibNode{},
			},
			// Direct []int slice sibling field (even when both nil, slices are non-comparable):
			{
				sliceSibNode{},
				sliceSibNode{},
			},
			// Uncomparable dynamic slice inside nested struct sibling field:
			{
				unexportedSibNode{nested: nestedSibMeta{label: "m", dyn: []int{1}}},
				unexportedSibNode{nested: nestedSibMeta{label: "m", dyn: []int{1}}},
			},
		},
	)

	// 4. Pointer-dereferencing assay.FormatValue diagnostics without raw 0xc000 hex pointer addresses:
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
}

func TestMapsEqualMapDiffAndErrTargetModels(t *testing.T) {
	// 1. MapsEqual[K, V comparable]():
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
		[][2]map[float64]int{
			{{1.5: 7}, {1.5: 7}},
		},
		[][2]map[float64]int{
			{{nan1: 1}, {nan1: 1}},
		},
	)

	// 2. MapDiff[K comparable, V any](elem Diff[V]):
	richMapDiff := law.MapDiff[string](law.Equaler[richDiag]())
	auditDiffDuality(t, "MapDiff[string,richDiag]", richMapDiff,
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

	// Zero heap allocations on equal maps:
	eqMapA := map[string]int{"alpha": 1, "beta": 2, "gamma": 3}
	eqMapB := map[string]int{"gamma": 3, "alpha": 1, "beta": 2}
	intMapDiff := law.MapDiff[string](law.Equal[int]())
	if allocs := testing.AllocsPerRun(50, func() {
		if d := intMapDiff(eqMapA, eqMapB); d != "" {
			t.Fatal(d)
		}
	}); allocs != 0 {
		t.Fatalf("MapDiff equal maps allocated %.1f objects/op, want 0", allocs)
	}

	// O(1) length-mismatch short-circuit AND missing-key / NaN-key lookup failure MUST NOT invoke elem:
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
	if msg := neverElemFloatMapDiff(map[float64]int{nanA: 10, nanB: 20}, map[float64]int{nanA: 10, nanB: 20}); msg != "key math.NaN() missing in want (got 10)" {
		t.Fatalf("MapDiff NaN tie-breaking = %q, want exact %q", msg, "key math.NaN() missing in want (got 10)")
	}

	// Directional elem(got[k], want[k]) ordering in MapDiff:
	dirMapDiff := law.MapDiff[string](law.Equaler[prefixText]())
	if d := dirMapDiff(map[string]prefixText{"k": "foobar"}, map[string]prefixText{"k": "foo"}); d != "" {
		t.Fatalf("MapDiff directional forward unexpected mismatch: %q", d)
	}
	if d := dirMapDiff(map[string]prefixText{"k": "foo"}, map[string]prefixText{"k": "foobar"}); d != `key "k" mismatch: got "foo", want "foobar"` {
		t.Fatalf("MapDiff directional reverse = %q", d)
	}

	// Deterministic minimum (FormatValue(key), diag) selection across randomized multi-key maps
	// AND across distinct pointer keys with identical FormatValue strings:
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

	// 3. ErrTarget() directional matcher:
	sentA := errors.New("target-A")
	sentB := errors.New("target-B")
	sentC := errors.New("target-C")
	wrapA := fmt.Errorf("wrapA: %w", sentA)
	wrapAB := fmt.Errorf("wrapAB: %w + %w", sentA, sentB)
	wrapABC := fmt.Errorf("wrapABC: %w + %w + %w", sentA, sentB, sentC)
	et := law.ErrTarget()

	auditDiffDuality(t, "ErrTarget", et,
		[][2]error{
			{nil, nil},
			{sentA, sentA},
			{wrapA, sentA},
			// Directional: got carries sentA & sentB, satisfying single target sentA!
			{wrapAB, sentA},
			{wrapAB, errors.Join(sentA, sentB)},
			{wrapABC, errors.Join(sentA, errors.Join(sentB, sentC))},
			// Custom Unwrap() []error with mixed nil slice entries skips nil without querying errors.Is(got, nil)!
			{&panicOnNilIsErr{cause: sentA}, &multiUnwrapErr{msg: "mixed-nil", errs: []error{nil, sentA, nil}}},
			// Custom Is(error) bool + Unwrap() []error matches when errors.Is(got, want) holds:
			{&customIsMultiErr{tag: "same", errs: []error{sentB}}, &customIsMultiErr{tag: "same", errs: []error{sentA}}},
		},
		[][2]error{
			{nil, sentA},
			{sentA, nil},
			{sentA, sentB},
			// Directional asymmetry: got has only sentA while want requires both sentA and sentB!
			{sentA, wrapAB},
			{wrapA, errors.Join(sentA, sentB)},
			{wrapAB, errors.Join(sentA, errors.Join(sentB, sentC))},
			// Empty and all-nil Unwrap() []error fail closed!
			{sentA, &multiUnwrapErr{msg: "empty", errs: nil}},
			{sentA, &multiUnwrapErr{msg: "empty-slice", errs: []error{}}},
			{&panicOnNilIsErr{cause: sentA}, &multiUnwrapErr{msg: "all-nil", errs: []error{nil, nil}}},
			// Custom Is(error) bool on want prevents decomposing Unwrap() []error as a conjunction!
			{wrapA, &customIsMultiErr{tag: "unmatched", errs: []error{sentA}}},
		},
	)
	if msg := et(wrapA, errors.Join(sentA, sentB)); !strings.Contains(msg, "does not match target target-B") {
		t.Fatalf("ErrTarget partial conjunction miss = %q, want missed target-B", msg)
	}
}

func TestBijectionCanonicalDirectionalAndThreeWayAlgebraicPairModels(t *testing.T) {
	baseTemp := t.TempDir()

	// 1. BijectionCanonical exact directional (got, want) argument order at all 4 diffA/diffB sites:
	type taggedA struct {
		n   int
		src string
	}
	type taggedB struct {
		n   int
		src string
	}
	var fwdCall int
	dirBijProp := law.BijectionCanonical(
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
	if f, p, d := runIsolatedCheck(baseTemp, "BijectionCanonical_DirectionalOrder", dirBijProp, []assay.Option{assay.WithChecks(3)}); f || p {
		t.Fatalf("BijectionCanonical directional order failed=%v panicked=%v diag=%s", f, p, d)
	}

	// 2. Single-trial WithChecks(1) detection of TotalOrder antisymmetry breaches strictly on (b, c) and strictly on (a, c):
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
		idx := 0
		detGen := assay.Custom(func(at *assay.T) taggedSlot {
			_ = assay.Bool().Draw(at, "tick")
			s := idx % 3
			idx++
			return taggedSlot{slot: s, key: antiCase.keys[s]}
		})
		f, p, d := runIsolatedCheck(
			baseTemp,
			"TotalOrder_SingleTrialAntisymmetry_"+antiCase.name,
			law.TotalOrder(detGen, func(u, v taggedSlot) int {
				return u.key - v.key
			}, law.Equal[taggedSlot]()),
			[]assay.Option{assay.WithChecks(1), assay.WithShrinkTrials(0)},
		)
		if !f || p || !strings.Contains(d, "TotalOrder: antisymmetry violated") || !strings.Contains(d, antiCase.wantPair) {
			t.Fatalf("%s: failed=%v panicked=%v want=%q diag=%s", antiCase.name, f, p, antiCase.wantPair, d)
		}
	}

	// 3. Single-trial WithChecks(1) detection of JoinSemilattice idempotence breaches on b and c
	//    and commutativity breaches strictly on (b, c) and strictly on (a, c):
	for _, semiCase := range []struct {
		name string
		join func(int, int) int
		want string
	}{
		{
			name: "idempotence_on_b_only",
			join: func(u, v int) int {
				if u == 1 && v == 1 {
					return 99
				}
				return max(u, v)
			},
			want: "JoinSemilattice: idempotence violated on 1:",
		},
		{
			name: "idempotence_on_c_only",
			join: func(u, v int) int {
				if u == 2 && v == 2 {
					return 99
				}
				return max(u, v)
			},
			want: "JoinSemilattice: idempotence violated on 2:",
		},
		{
			name: "commutativity_on_bc_only",
			join: func(u, v int) int {
				if u == 1 && v == 2 {
					return 77
				}
				return max(u, v)
			},
			want: "JoinSemilattice: commutativity violated on (1, 2):",
		},
		{
			name: "commutativity_on_ac_only",
			join: func(u, v int) int {
				if u == 0 && v == 2 {
					return 88
				}
				return max(u, v)
			},
			want: "JoinSemilattice: commutativity violated on (0, 2):",
		},
	} {
		idx := 0
		detGen := assay.Custom(func(at *assay.T) int {
			_ = assay.Bool().Draw(at, "tick")
			s := idx % 3
			idx++
			return s
		})
		f, p, d := runIsolatedCheck(
			baseTemp,
			"JoinSemilattice_SingleTrial_"+semiCase.name,
			law.JoinSemilattice(detGen, law.Pure2(semiCase.join), law.Equal[int]()),
			[]assay.Option{assay.WithChecks(1), assay.WithShrinkTrials(0)},
		)
		if !f || p || !strings.Contains(d, semiCase.want) {
			t.Fatalf("%s: failed=%v panicked=%v want=%q diag=%s", semiCase.name, f, p, semiCase.want, d)
		}
	}
}

func TestSingleFaultLarge60ArmCoverageReplayShrinkingAndPostVerdictModels(t *testing.T) {
	baseTemp := t.TempDir()

	// 1. 60-arm SingleFault table built with PureFault / When / Check + ErrTarget:
	//    Verify 100% convergence within <= 80 checks across 8 seeds under both default AUTO search and WithSwarm().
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
			st, f, p, d := runIsolatedCheckStats(
				baseTemp,
				fmt.Sprintf("SingleFault60_%s_Seed%d", mode.name, seed),
				valid60Prop,
				mode.opts,
			)
			if f || p || st.Checks != 80 || len(st.Labels) != numArms {
				t.Fatalf("60-arm SingleFault (%s, seed=%d) failed=%v panicked=%v checks=%d reached=%d/%d diag=%s",
					mode.name, seed, f, p, st.Checks, len(st.Labels), numArms, d)
			}
		}
	}

	// 2. >12-arm Choice binary-search shrinking + ASSAY_REPLAY parity on 60-arm SingleFault:
	//    2a. Both arm-13 and arm-47 fail for base >= 5: when search first hits arm-47,
	//        shrinking minimizes arm index 47 -> 13 and baseline -> 5.
	shrink60TwoArmsProp := law.SingleFault(assay.Range(0, 50), eval60(13, 47, 5), nil, law.ErrTarget(), faults60)
	_, fTwo, pTwo, dTwo := runIsolatedCheckStats(
		baseTemp,
		"SingleFault60_Shrink47To13",
		shrink60TwoArmsProp,
		[]assay.Option{assay.WithChecks(80), assay.WithSeed(3)},
	)
	if !fTwo || pTwo ||
		!strings.Contains(dTwo, "SingleFault (arm-13): eval(-11305) matched clean baseline") ||
		!strings.Contains(dTwo, "draw baseline = 5") {
		t.Fatalf("60-arm SingleFault >12-arm Choice shrink mismatch: failed=%v panicked=%v diag=%s",
			fTwo, pTwo, dTwo)
	}

	//    2b. Single failing arm-47 for base >= 6: shrinks baseline to 6 and replays in 1 trial via ASSAY_REPLAY.
	const replay60Name = "TestSingleFault60Replay/Arm47"
	shrink60OneArmProp := law.SingleFault(assay.Range(0, 50), eval60(47, -1, 6), nil, law.ErrTarget(), faults60)
	_, f47, p47, d47 := runIsolatedCheckStats(
		baseTemp,
		replay60Name,
		shrink60OneArmProp,
		[]assay.Option{assay.WithChecks(80), assay.WithSeed(5)},
	)
	if !f47 || p47 ||
		!strings.Contains(d47, "SingleFault (arm-47): eval(-14706) matched clean baseline") ||
		!strings.Contains(d47, "draw baseline = 6") {
		t.Fatalf("60-arm SingleFault arm-47 shrink mismatch: failed=%v panicked=%v diag=%s",
			f47, p47, d47)
	}
	_, afterPrefix, okPfx := strings.Cut(d47, `ASSAY_REPLAY="`)
	tok60, _, okEnd := strings.Cut(afterPrefix, `"`)
	if !okPfx || !okEnd || !strings.HasPrefix(tok60, "assay1:") {
		t.Fatalf("missing ASSAY_REPLAY token in 60-arm failure:\n%s", d47)
	}
	stRep60, fRep60, pRep60, dRep60 := runIsolatedCheckStats(
		baseTemp,
		replay60Name,
		shrink60OneArmProp,
		[]assay.Option{
			assay.WithEnv(func(key string) (string, bool) {
				if key == "ASSAY_REPLAY" {
					return tok60, true
				}
				return "", false
			}),
		},
	)
	if !fRep60 || pRep60 || stRep60.Checks != 1 || stRep60.ShrinkTrials != 0 ||
		stRep60.Labels["arm-47"] != 1 || !strings.Contains(dRep60, "SingleFault (arm-47): eval(-14706) matched clean baseline") {
		t.Fatalf("60-arm ASSAY_REPLAY mismatch: failed=%v panicked=%v stats=%+v diag=%s",
			fRep60, pRep60, stRep60, dRep60)
	}

	// 3. Fault.Post 3rd distinct failure-site verdict preservation across shrinking:
	//    v >= 12 passes clean!=got and Want==got, then fails Fault.Post ("Post(...) failed").
	//    6 <= v < 12 fails Want ("outcome mismatch"), and 3 <= v < 6 matches clean ("OK").
	//    Shrinking from v >= 12 MUST preserve the 3rd verdict site and stop at draw baseline = 12!
	var muPost sync.Mutex
	hitPostHigh := false
	postVerdictProp := law.SingleFault(
		assay.Range(0, 40),
		law.Pure(func(x int) string {
			if x >= 0 {
				return "OK"
			}
			v := -x - 1
			if v >= 12 {
				muPost.Lock()
				hitPostHigh = true
				muPost.Unlock()
				return "E_WANT"
			}
			if v >= 6 {
				return "E_WRONG"
			}
			if v >= 3 {
				return "OK"
			}
			return "E_WANT"
		}),
		"OK",
		law.Equal[string](),
		[]law.Fault[int, string]{
			law.PureFault("post-verdict", "E_WANT", func(v int) int {
				return -(v + 1)
			}).Check(func(base, _ int, _ string) string {
				if base >= 12 {
					return fmt.Sprintf("span coordinate %d out of bounds", base)
				}
				return ""
			}),
		},
	)
	foundPost := false
	var diagPost string
	for seed := uint64(1); seed <= 64; seed++ {
		muPost.Lock()
		hitPostHigh = false
		muPost.Unlock()
		f, p, d := runIsolatedCheck(baseTemp, "SingleFault_VerdictPreservedPost", postVerdictProp, []assay.Option{
			assay.WithChecks(40),
			assay.WithSeed(seed),
		})
		if !f || p {
			t.Fatalf("seed=%d expected failure, got failed=%v panicked=%v", seed, f, p)
		}
		muPost.Lock()
		hi := hitPostHigh
		muPost.Unlock()
		if hi && strings.Contains(d, "Post(-13) failed: span coordinate 12 out of bounds") {
			foundPost = true
			diagPost = d
			break
		}
	}
	if !foundPost || !strings.Contains(diagPost, "draw baseline = 12") {
		t.Fatalf("SingleFault Fault.Post verdict did not stay isolated from clean/Want verdicts at baseline=12:\n%s", diagPost)
	}
}
