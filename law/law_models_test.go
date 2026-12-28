package law_test

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"strings"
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

func (a intNode) Equal(b equalerNode) bool {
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

func (a *ptrElemNode) Equal(b equalerNode) bool {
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
			{e1, e2}, // neither matches sentA nor sentB
			{wrapAB, fmt.Errorf("again: %w / %w", sentA, sentB)},
		},
		[][2]error{
			{nil, wrapA1},
			{wrapA1, nil},
			{wrapA1, wrapB},
			{wrapA1, e1},
			{wrapAB, wrapA1},
		},
	)

	// ErrIs with nil sentinel element included alongside non-nil sentinel:
	auditDiffDuality(t, "ErrIs(sentA, nil)", law.ErrIs(sentA, nil),
		[][2]error{{nil, nil}, {wrapA1, wrapA2}, {e1, e2}},
		[][2]error{{nil, wrapA1}, {wrapA1, nil}, {wrapA1, e1}},
	)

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
			{namedPtrBeforeAnonVal{named: &ptrElemNode{v: 1}}, namedPtrBeforeAnonVal{named: &ptrElemNode{v: 2}}},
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
	//    - Canonical & DecodeNoPanic handle len(enc) == 0 via insert-only mutation without panicking.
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
	// non-canonical non-empty acceptance in Canonical and panics on non-empty bytes in DecodeNoPanic!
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

	// Length-prefixed codec where 0 encodes to []byte{} (0 bytes, discarded in TruncatedRefused)
	// and v > 0 encodes to 2 bytes [0xCC, byte(v)] (verified in TruncatedRefused):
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
	// Valid control where non-empty values encode to [0xCC, byte(v)] and Decode rejects []byte{0xCC}
	// AND rejects []byte{} ONLY if empty is not a valid frame; notice above Decode([]byte{}) returns (0, nil),
	// so k=0 of [0xCC, 1] IS []byte{} which decodes to 0 — TruncatedRefused MUST CATCH THAT!
	failed, panicked, diag := runIsolatedCheck(baseTemp, "TruncatedRefused_CatchesEmptyPrefixAcceptance",
		law.TruncatedRefused(optGen, optU8Codec), []assay.Option{assay.MustExhaust(16)})
	if !failed || panicked || !strings.Contains(diag, "TruncatedRefused: Decode(enc[:0]=") {
		t.Fatalf("TruncatedRefused did not catch k=0 empty-prefix acceptance: failed=%v panicked=%v diag=%q",
			failed, panicked, diag)
	}

	// Codec where v==0 encodes to []byte{} (discarded!) while v>0 requires non-empty 2-byte [0xCC, byte(v)]
	// and Decode rejects ALL 0-byte and 1-byte inputs? No, if v==0 encodes to []byte{} then Decode([]byte{})
	// wouldn't round-trip v==0, whereas TruncatedRefused alone tests truncation refusal on whatever Encode emits!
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

	// Pooled scratch-buffer Encode in OrderPreserving + spare-capacity sentinel guard in PrefixFree:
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
	//    plus all 7 transitivity sign combinations on single-trial deterministic triples!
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

	// 4. Differential skips valDiff whenever either gotErr != nil or wantErr != nil
	//    (even under a custom permissive ErrDiff returning "" on one-sided errors!):
	permissiveErrDiff := law.ErrDiff(func(_, _ error) string { return "" })
	for _, side := range []string{"both-err", "got-err-only", "want-err-only"} {
		f, p, d := runIsolatedCheck(baseTemp, "Differential_SkipValDiff_"+side,
			law.Differential(
				assay.Range(1, 5),
				func(x int) (int, error) {
					if side == "both-err" || side == "got-err-only" {
						return x + 100, errTestDomain
					}
					return x + 100, nil
				},
				func(x int) (int, error) {
					if side == "both-err" || side == "want-err-only" {
						return x, errTestDomain
					}
					return x, nil
				},
				law.Equal[int](),
				permissiveErrDiff,
			),
			[]assay.Option{assay.MustExhaust(10)},
		)
		if f || p {
			t.Fatalf("Differential(%s) called valDiff when an error was non-nil (panicked=%v): %s", side, p, d)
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
			name: "PrefixFree_GotDecodedWantOrig",
			prop: law.PrefixFree(origGen, dirPrefixCodec, decVsOrigDiff),
			opts: []assay.Option{assay.WithChecks(10), assay.WithSeed(7)},
		},
		{
			name: "Differential_GotSUTWantRef",
			prop: law.Differential(
				assay.Range(0, 3),
				func(x int) (taggedVal, error) {
					if x == 0 {
						return taggedVal{}, errSUT
					}
					return taggedVal{val: x, tag: "sut"}, nil
				},
				func(x int) (taggedVal, error) {
					if x == 0 {
						return taggedVal{}, errRef
					}
					return taggedVal{val: x, tag: "ref"}, nil
				},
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
				func(v taggedVal) taggedVal {
					if v.tag == "orig" {
						return taggedVal{val: v.val, tag: "fx"}
					}
					return taggedVal{val: v.val, tag: "ffx"}
				},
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
				func(a, b string) string { return a + ":" + b },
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
				func(a, b string) string { return "(" + a + "+" + b + ")" },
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
				func(a, b string) string { return "(" + a + "|" + b + ")" },
				func(got, want string) string {
					if (got == "(a|a)" && want == "a") ||
						(got == "(a|b)" && want == "(b|a)") ||
						(got == "((a|b)|c)" && want == "(a|(b|c))") {
						return ""
					}
					return fmt.Sprintf("wrong JoinSemilattice diff order: got=%q want=%q", got, want)
				},
			),
			opts: []assay.Option{assay.WithChecks(1)},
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
