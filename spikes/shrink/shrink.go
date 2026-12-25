// Package shrink spikes Assay's typed Choice-Sequence + Span-Tree IR,
// Span-isolated adaptive replay, coupled-draw shrinking (equal scalars,
// equal bytes/strings, paired-delta transfers), SpanCollection ddmin,
// SpanSubslice index-set shrinking, SpanRecursive subtree lifting,
// verdict-site identity, and stateful shrink-time precondition drop.
package shrink

import (
	"crypto/sha256"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"unicode/utf8"

	"github.com/greatliontech/assay/spikes/choicetree"
)

// ChoiceKind tags each typed primitive choice in the IR.
type ChoiceKind uint8

const (
	KindBool ChoiceKind = iota + 1
	KindInt
	KindUint
	KindFloat
	KindBytes
	KindRunes
	KindChoice
)

// SpanKind tags hierarchical spans in the Choice-Sequence IR.
type SpanKind uint8

const (
	SpanRoot SpanKind = iota + 1
	SpanDraw
	SpanBranch
	SpanCollection
	SpanElement
	SpanAction
	SpanSubslice
	SpanRecursive
)

// Choice records one typed draw along with its legal domain & shrink target.
type Choice struct {
	Kind ChoiceKind

	// Scalar fields:
	BoolVal   bool
	IntVal    int64
	IntMin    int64
	IntMax    int64
	IntTarget int64

	UintVal    uint64
	UintMin    uint64
	UintMax    uint64
	UintTarget uint64

	FloatDom  choicetree.FloatDomain
	FloatRank uint64

	BytesVal []byte
	BytesMin int
	BytesMax int
	ByteAlph []byte // nil means full 0..255

	RunesVal []rune
	RunesMin int
	RunesMax int
	RuneAlph []rune // nil means printable ASCII + UTF8

	ChoiceVal     int
	ChoiceWeights []uint32
}

// Node is either a primitive Choice or a nested Span holding child Nodes.
type Node struct {
	IsSpan bool
	Choice Choice

	SpanKind SpanKind
	SpanTag  string // for SpanRecursive type/gen matching
	// SpanSubslice metadata:
	SubN   int
	SubMin int
	SubMax int

	Children []*Node
}

func (n *Node) Clone() *Node {
	if n == nil {
		return nil
	}
	cp := *n
	if !n.IsSpan {
		if n.Choice.BytesVal != nil {
			cp.Choice.BytesVal = slices.Clone(n.Choice.BytesVal)
		}
		if n.Choice.RunesVal != nil {
			cp.Choice.RunesVal = slices.Clone(n.Choice.RunesVal)
		}
		if n.Choice.ChoiceWeights != nil {
			cp.Choice.ChoiceWeights = slices.Clone(n.Choice.ChoiceWeights)
		}
		return &cp
	}
	cp.Children = make([]*Node, len(n.Children))
	for i, ch := range n.Children {
		cp.Children[i] = ch.Clone()
	}
	return &cp
}

func (n *Node) hashInto(h interface{ Write([]byte) (int, error) }) {
	var buf [32]byte
	if !n.IsSpan {
		buf[0] = byte(n.Choice.Kind)
		switch n.Choice.Kind {
		case KindBool:
			if n.Choice.BoolVal {
				buf[1] = 1
			}
			_, _ = h.Write(buf[:2])
		case KindInt:
			binary.LittleEndian.PutUint64(buf[1:9], uint64(n.Choice.IntVal))
			_, _ = h.Write(buf[:9])
		case KindUint:
			binary.LittleEndian.PutUint64(buf[1:9], n.Choice.UintVal)
			_, _ = h.Write(buf[:9])
		case KindFloat:
			binary.LittleEndian.PutUint64(buf[1:9], n.Choice.FloatRank)
			_, _ = h.Write(buf[:9])
		case KindChoice:
			binary.LittleEndian.PutUint64(buf[1:9], uint64(n.Choice.ChoiceVal))
			_, _ = h.Write(buf[:9])
		case KindBytes:
			binary.LittleEndian.PutUint64(buf[1:9], uint64(len(n.Choice.BytesVal)))
			_, _ = h.Write(buf[:9])
			_, _ = h.Write(n.Choice.BytesVal)
		case KindRunes:
			binary.LittleEndian.PutUint64(buf[1:9], uint64(len(n.Choice.RunesVal)))
			_, _ = h.Write(buf[:9])
			for _, r := range n.Choice.RunesVal {
				binary.LittleEndian.PutUint32(buf[0:4], uint32(r))
				_, _ = h.Write(buf[:4])
			}
		}
		return
	}
	buf[0] = 0x80 | byte(n.SpanKind)
	binary.LittleEndian.PutUint32(buf[1:5], uint32(len(n.Children)))
	_, _ = h.Write(buf[:5])
	for _, ch := range n.Children {
		ch.hashInto(h)
	}
}

func (n *Node) Digest() [32]byte {
	h := sha256.New()
	n.hashInto(h)
	var out [32]byte
	h.Sum(out[:0])
	return out
}

// VerdictSite identifies one logical callsite (safe across Go function inlining).
type VerdictSite struct {
	PC       uintptr
	Function string
	File     string
	Line     int
}

// VerdictKey anchors failure identity to (innermostReportSite, firstNonHelperSite).
type VerdictKey struct {
	Inner VerdictSite
	Outer VerdictSite
	Panic bool
}

// T is the spike trial handle supporting generation, adaptive replay, and
// verdict-site tracking.
type T struct {
	rng      *rand.Rand
	replaying bool
	inShrink bool

	// Active recording tree:
	recStack []*Node
	// Active replay tree (Span-isolated cursor stack):
	repStack []repFrame

	recDepth int

	failed    bool
	discarded bool
	verdict   VerdictKey
	helpers   map[string]struct{}
}

type repFrame struct {
	span *Node
	idx  int
}

func newGenT(rng *rand.Rand) *T {
	root := &Node{IsSpan: true, SpanKind: SpanRoot}
	return &T{
		rng:      rng,
		recStack: []*Node{root},
	}
}

func newReplayT(root *Node, inShrink bool) *T {
	recRoot := &Node{IsSpan: true, SpanKind: SpanRoot}
	return &T{
		replaying: true,
		inShrink:  inShrink,
		recStack:  []*Node{recRoot},
		repStack:  []repFrame{{span: root, idx: 0}},
	}
}

func (t *T) InShrink() bool { return t.inShrink }

func (t *T) Helper() {
	var pcs [1]uintptr
	if n := runtime.Callers(2, pcs[:]); n > 0 {
		// Use CallersFrames (not FuncForPC) so Go-inlined helpers register
		// their own logical function name instead of their caller's name!
		frames := runtime.CallersFrames(pcs[:n])
		fr, _ := frames.Next()
		if fr.Function != "" {
			if t.helpers == nil {
				t.helpers = make(map[string]struct{})
			}
			t.helpers[fr.Function] = struct{}{}
		}
	}
}

func (t *T) captureVerdict() {
	if t.failed {
		return
	}
	var pcs [16]uintptr
	n := runtime.Callers(3, pcs[:])
	if n == 0 {
		return
	}
	frames := runtime.CallersFrames(pcs[:n])
	var inner, outer VerdictSite
	first := true
	foundOuter := false
	for {
		fr, more := frames.Next()
		site := VerdictSite{PC: fr.PC, Function: fr.Function, File: fr.File, Line: fr.Line}
		if first {
			inner = site
			outer = site
			first = false
		}
		if !foundOuter {
			if _, isH := t.helpers[fr.Function]; !isH {
				outer = site
				foundOuter = true
				break
			}
		}
		if !more {
			break
		}
	}
	t.verdict = VerdictKey{Inner: inner, Outer: outer}
}

func (t *T) Fatalf(_ string, _ ...any) {
	t.captureVerdict()
	t.failed = true
	panic(abortSentinel{})
}

func (t *T) Fatal(_ ...any) {
	t.captureVerdict()
	t.failed = true
	panic(abortSentinel{})
}

func (t *T) Discard(_ string) {
	t.discarded = true
	panic(discardSentinel{})
}

type abortSentinel struct{}
type discardSentinel struct{}

func (t *T) curRec() *Node { return t.recStack[len(t.recStack)-1] }

func (t *T) pushSpan(kind SpanKind, tag string) *Node {
	sp := &Node{IsSpan: true, SpanKind: kind, SpanTag: tag}
	t.curRec().Children = append(t.curRec().Children, sp)
	t.recStack = append(t.recStack, sp)

	if t.replaying {
		var matched *Node
		if len(t.repStack) > 0 {
			top := &t.repStack[len(t.repStack)-1]
			if top.span != nil {
				for top.idx < len(top.span.Children) {
					cand := top.span.Children[top.idx]
					top.idx++
					if cand.IsSpan && cand.SpanKind == kind && cand.SpanTag == tag {
						matched = cand
						break
					}
				}
			}
		}
		t.repStack = append(t.repStack, repFrame{span: matched, idx: 0})
	}
	return sp
}

func (t *T) popSpan() {
	t.recStack = t.recStack[:len(t.recStack)-1]
	if t.replaying {
		t.repStack = t.repStack[:len(t.repStack)-1]
	}
}

func (t *T) nextReplayChoice(kind ChoiceKind) (*Choice, bool) {
	if !t.replaying || len(t.repStack) == 0 {
		return nil, false
	}
	top := &t.repStack[len(t.repStack)-1]
	if top.span == nil {
		return nil, false
	}
	for top.idx < len(top.span.Children) {
		cand := top.span.Children[top.idx]
		top.idx++
		if !cand.IsSpan && cand.Choice.Kind == kind {
			return &cand.Choice, true
		}
	}
	return nil, false
}

func (t *T) record(c Choice) {
	t.curRec().Children = append(t.curRec().Children, &Node{IsSpan: false, Choice: c})
}

// --- Primitive Draws ---

func (t *T) Bool(p float64) bool {
	if p <= 0 {
		return false
	}
	if p >= 1 {
		return true
	}
	var v bool
	if c, ok := t.nextReplayChoice(KindBool); ok {
		v = c.BoolVal
	} else if !t.replaying {
		v = t.rng.Float64() < p
	}
	t.record(Choice{Kind: KindBool, BoolVal: v})
	return v
}

func defaultIntTarget(minV, maxV int64) int64 {
	if minV <= 0 && maxV >= 0 {
		return 0
	}
	if minV > 0 {
		return minV
	}
	return maxV
}

func (t *T) IntRange(minV, maxV int64) int64 {
	if minV == maxV {
		return minV
	}
	tgt := defaultIntTarget(minV, maxV)
	var v int64
	if c, ok := t.nextReplayChoice(KindInt); ok {
		v = c.IntVal
		if v < minV {
			v = minV
		} else if v > maxV {
			v = maxV
		}
	} else if t.replaying {
		v = tgt
	} else {
		// Biased distribution: mix boundaries, small values, uniform.
		span := uint64(maxV) - uint64(minV)
		switch t.rng.IntN(4) {
		case 0:
			// small near target
			capSpan := min(span, uint64(16))
			off := t.rng.Uint64N(capSpan + 1)
			v = int64(uint64(minV) + off)
		default:
			if span == math.MaxUint64 {
				v = int64(t.rng.Uint64())
			} else {
				v = int64(uint64(minV) + t.rng.Uint64N(span+1))
			}
		}
	}
	t.record(Choice{Kind: KindInt, IntVal: v, IntMin: minV, IntMax: maxV, IntTarget: tgt})
	return v
}

func (t *T) FloatDomain(dom choicetree.FloatDomain) float64 {
	tgtR := dom.ShrinkTargetRank()
	var r uint64
	if c, ok := t.nextReplayChoice(KindFloat); ok {
		r = c.FloatRank
		if r < dom.MinRank {
			r = dom.MinRank
		} else if r > dom.MaxRank {
			r = dom.MaxRank
		}
	} else if t.replaying {
		r = tgtR
	} else {
		if dom.HasNaN && t.rng.IntN(4) == 0 {
			r = dom.NaNRank
		} else {
			r = dom.MinRank + t.rng.Uint64N(dom.Count())
		}
	}
	t.record(Choice{Kind: KindFloat, FloatDom: dom, FloatRank: r})
	return dom.RankToFloat(r)
}

func (t *T) FloatRange(minV, maxV float64) float64 {
	dom := choicetree.NewFloatRangeDomain(minV, maxV, 64, 0)
	tgtR := dom.ShrinkTargetRank()
	var r uint64
	if c, ok := t.nextReplayChoice(KindFloat); ok {
		r = c.FloatRank
		if r < dom.MinRank {
			r = dom.MinRank
		} else if r > dom.MaxRank {
			r = dom.MaxRank
		}
	} else if t.replaying {
		r = tgtR
	} else {
		// Biased toward clean fractional values in [minV, maxV] or uniform dense ranks.
		if t.rng.IntN(2) == 0 {
			f := minV + t.rng.Float64()*(maxV-minV)
			if rr, ok := dom.FloatToRank(f); ok {
				r = rr
			} else {
				r = dom.MinRank + t.rng.Uint64N(dom.Count())
			}
		} else {
			r = dom.MinRank + t.rng.Uint64N(dom.Count())
		}
	}
	t.record(Choice{Kind: KindFloat, FloatDom: dom, FloatRank: r})
	return dom.RankToFloat(r)
}

func (t *T) Choice(weights []uint32) int {
	// Find lowest-index positive-weight arm.
	firstPos := -1
	var total uint64
	for i, w := range weights {
		if w > 0 {
			if firstPos < 0 {
				firstPos = i
			}
			total += uint64(w)
		}
	}
	if firstPos < 0 {
		panic("Choice: zero total weight")
	}
	var idx int
	if c, ok := t.nextReplayChoice(KindChoice); ok {
		idx = c.ChoiceVal
		if idx >= len(weights) {
			idx = len(weights) - 1
		}
		if idx < 0 {
			idx = 0
		}
		if weights[idx] == 0 {
			// Clamp onto highest j <= idx with weights[j] > 0, else firstPos.
			found := -1
			for j := idx; j >= 0; j-- {
				if weights[j] > 0 {
					found = j
					break
				}
			}
			if found >= 0 {
				idx = found
			} else {
				idx = firstPos
			}
		}
	} else if t.replaying {
		idx = firstPos
	} else {
		pick := t.rng.Uint64N(total)
		var acc uint64
		for i, w := range weights {
			if w == 0 {
				continue
			}
			acc += uint64(w)
			if pick < acc {
				idx = i
				break
			}
		}
	}
	t.record(Choice{Kind: KindChoice, ChoiceVal: idx, ChoiceWeights: slices.Clone(weights)})
	return idx
}

func (t *T) Bytes(minLen, maxLen int, alph []byte) []byte {
	var v []byte
	if c, ok := t.nextReplayChoice(KindBytes); ok {
		v = slices.Clone(c.BytesVal)
		if len(v) > maxLen {
			v = v[:maxLen]
		}
		if len(alph) > 0 {
			for i, b := range v {
				if !slices.Contains(alph, b) {
					v[i] = alph[0]
				}
			}
		}
		for len(v) < minLen {
			if len(alph) > 0 {
				v = append(v, alph[0])
			} else {
				v = append(v, 0)
			}
		}
	} else if t.replaying {
		v = make([]byte, minLen)
		if len(alph) > 0 {
			for i := range v {
				v[i] = alph[0]
			}
		}
	} else {
		n := minLen
		if maxLen > minLen {
			n = minLen + t.rng.IntN(maxLen-minLen+1)
		}
		v = make([]byte, n)
		for i := range v {
			if len(alph) > 0 {
				v[i] = alph[t.rng.IntN(len(alph))]
			} else {
				v[i] = byte(t.rng.IntN(256))
			}
		}
	}
	t.record(Choice{Kind: KindBytes, BytesVal: slices.Clone(v), BytesMin: minLen, BytesMax: maxLen, ByteAlph: alph})
	return v
}

func (t *T) String(minLen, maxLen int, alph []rune) string {
	var v []rune
	if c, ok := t.nextReplayChoice(KindRunes); ok {
		v = slices.Clone(c.RunesVal)
		if len(v) > maxLen {
			v = v[:maxLen]
		}
		if len(alph) > 0 {
			for i, r := range v {
				if !slices.Contains(alph, r) {
					v[i] = alph[0]
				}
			}
		}
		for len(v) < minLen {
			if len(alph) > 0 {
				v = append(v, alph[0])
			} else {
				v = append(v, 'a')
			}
		}
	} else if t.replaying {
		v = make([]rune, minLen)
		fill := 'a'
		if len(alph) > 0 {
			fill = alph[0]
		}
		for i := range v {
			v[i] = fill
		}
	} else {
		n := minLen
		if maxLen > minLen {
			n = minLen + t.rng.IntN(maxLen-minLen+1)
		}
		v = make([]rune, n)
		for i := range v {
			if len(alph) > 0 {
				v[i] = alph[t.rng.IntN(len(alph))]
			} else {
				// Mix ASCII + multi-byte UTF-8.
				if t.rng.IntN(4) == 0 {
					r := rune(0x03B1 + t.rng.IntN(32)) // Greek α..
					if utf8.ValidRune(r) {
						v[i] = r
						continue
					}
				}
				v[i] = rune('a' + t.rng.IntN(26))
			}
		}
	}
	t.record(Choice{Kind: KindRunes, RunesVal: slices.Clone(v), RunesMin: minLen, RunesMax: maxLen, RuneAlph: alph})
	return string(v)
}

// --- Structured Combinators (Spans) ---

func Slice[E any](t *T, minLen, maxLen int, elem func(*T) E) []E {
	t.pushSpan(SpanCollection, "")
	defer t.popSpan()
	n := int(t.IntRange(int64(minLen), int64(maxLen)))
	out := make([]E, 0, n)
	for range n {
		t.pushSpan(SpanElement, "")
		v := elem(t)
		t.popSpan()
		out = append(out, v)
	}
	return out
}

func DepSlice[E any](t *T, minLen, maxLen int, elem func(*T, []E) E) []E {
	t.pushSpan(SpanCollection, "")
	defer t.popSpan()
	n := int(t.IntRange(int64(minLen), int64(maxLen)))
	out := make([]E, 0, n)
	for range n {
		t.pushSpan(SpanElement, "")
		v := elem(t, out)
		t.popSpan()
		out = append(out, v)
	}
	return out
}

func Subslice[E any](t *T, items []E, minLen, maxLen int) []E {
	n := len(items)
	if n == 0 || (minLen == maxLen && (minLen == 0 || minLen == n)) {
		if minLen == 0 {
			return []E{}
		}
		return slices.Clone(items)
	}
	sp := t.pushSpan(SpanSubslice, "")
	sp.SubN = n
	sp.SubMin = minLen
	sp.SubMax = maxLen
	defer t.popSpan()

	k := int(t.IntRange(int64(minLen), int64(maxLen)))
	out := make([]E, 0, k)
	rem := k
	for i := 0; i < n && rem > 0; i++ {
		avail := n - i
		if rem == avail {
			out = append(out, items[i:]...)
			break
		}
		skip := t.Bool(float64(avail-rem) / float64(avail))
		if !skip {
			out = append(out, items[i])
			rem--
		}
	}
	return out
}

func Branch[V any](t *T, weights []uint32, arms ...func(*T) V) V {
	t.pushSpan(SpanBranch, "")
	defer t.popSpan()
	idx := t.Choice(weights)
	// Wrap chosen arm body in its own nested SpanBranch tagged by arm index so
	// switching idx discards the old arm's draws cleanly!
	t.pushSpan(SpanBranch, string(rune('0'+idx)))
	defer t.popSpan()
	return arms[idx](t)
}

func Recursive[V any](t *T, tag string, fn func(*T, int) V) V {
	t.pushSpan(SpanRecursive, tag)
	t.recDepth++
	d := t.recDepth
	defer func() {
		t.recDepth--
		t.popSpan()
	}()
	return fn(t, d)
}

// --- Runner + Fixpoint Typed Shrinker ---

type Result struct {
	Failed       bool
	Checks       int
	ShrinkTrials int
	FinalTree    *Node
}

func runTrial(t *T, prop func(*T)) (failed, discarded bool, verdict VerdictKey, tree *Node) {
	defer func() {
		if r := recover(); r != nil {
			switch r.(type) {
			case abortSentinel:
				failed = true
			case discardSentinel:
				discarded = true
			default:
				failed = true
				var pcs [16]uintptr
				n := runtime.Callers(2, pcs[:])
				frames := runtime.CallersFrames(pcs[:n])
				for {
					fr, more := frames.Next()
					if fr.Function != "" && len(fr.Function) >= 8 && fr.Function[:8] == "runtime." {
						if !more {
							break
						}
						continue
					}
					site := VerdictSite{PC: fr.PC, Function: fr.Function, File: fr.File, Line: fr.Line}
					t.verdict = VerdictKey{Inner: site, Outer: site, Panic: true}
					break
				}
			}
		}
		verdict = t.verdict
		tree = t.recStack[0]
	}()
	prop(t)
	return t.failed, t.discarded, t.verdict, t.recStack[0]
}

// Check runs up to maxChecks trials; on failure, minimizes using Assay's
// fixpoint Span-Tree + coupled-draw shrinker.
func Check(seed uint64, maxChecks, maxShrinkTrials int, prop func(*T)) Result {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	for i := range maxChecks {
		gt := newGenT(rng)
		failed, discarded, verdict, tree := runTrial(gt, prop)
		if discarded {
			continue
		}
		if failed {
			best, trials := shrinkTree(tree, verdict, maxShrinkTrials, prop)
			// Final execution on best so callers observe the minimized value cleanly.
			ft := newReplayT(best, true)
			_, _, _, _ = runTrial(ft, prop)
			return Result{
				Failed:       true,
				Checks:       i + 1,
				ShrinkTrials: trials,
				FinalTree:    best,
			}
		}
	}
	return Result{Checks: maxChecks}
}

type shrinkState struct {
	best     *Node
	verdict  VerdictKey
	budget   int
	used     int
	visited  map[[32]byte]struct{}
	prop     func(*T)
	improved bool
}

func (s *shrinkState) tryCand(cand *Node) bool {
	if s.used >= s.budget {
		return false
	}
	dig := cand.Digest()
	if _, seen := s.visited[dig]; seen {
		return false
	}
	s.visited[dig] = struct{}{}
	s.used++

	rt := newReplayT(cand, true)
	failed, discarded, verdict, recorded := runTrial(rt, s.prop)
	if failed && !discarded && verdict == s.verdict {
		s.best = recorded
		s.visited[recorded.Digest()] = struct{}{}
		s.improved = true
		return true
	}
	return false
}

func shrinkTree(initial *Node, verdict VerdictKey, budget int, prop func(*T)) (*Node, int) {
	st := &shrinkState{
		best:    initial,
		verdict: verdict,
		budget:  budget,
		visited: map[[32]byte]struct{}{initial.Digest(): {}},
		prop:    prop,
	}

	for st.used < st.budget {
		st.improved = false

		// Pass 1: Structural Span shrinking (SpanRecursive lifting, SpanCollection ddmin, SpanSubslice).
		st.shrinkRecursiveLifting()
		st.shrinkCollections()
		st.shrinkSubslices()

		// Pass 2: Coupled-draw passes (equal scalars, equal bytes/strings, paired-delta).
		st.shrinkCoupledEqual()
		st.shrinkPairedDelta()

		// Pass 3: Per-primitive value shrinking.
		st.shrinkPrimitives()

		if !st.improved {
			break
		}
	}
	return st.best, st.used
}

// path locates a node inside a tree by child-index path for clean cloning edits.
type nodePath []int

func getAt(root *Node, p nodePath) *Node {
	cur := root
	for _, idx := range p {
		if idx >= len(cur.Children) {
			return nil
		}
		cur = cur.Children[idx]
	}
	return cur
}

func setAt(root *Node, p nodePath, val *Node) {
	if len(p) == 0 {
		*root = *val
		return
	}
	parent := getAt(root, p[:len(p)-1])
	parent.Children[p[len(p)-1]] = val
}

func collectPaths(root *Node, pred func(*Node) bool) []nodePath {
	var out []nodePath
	var walk func(n *Node, cur nodePath)
	walk = func(n *Node, cur nodePath) {
		if pred(n) {
			out = append(out, slices.Clone(cur))
		}
		if n.IsSpan {
			for i, ch := range n.Children {
				walk(ch, append(cur, i))
			}
		}
	}
	walk(root, nil)
	return out
}

// --- Pass 1A: SpanRecursive Subtree Lifting ---

func (s *shrinkState) shrinkRecursiveLifting() {
	for s.used < s.budget {
		recPaths := collectPaths(s.best, func(n *Node) bool {
			return n.IsSpan && n.SpanKind == SpanRecursive
		})
		lifted := false
		for _, p := range recPaths {
			parent := getAt(s.best, p)
			if parent == nil {
				continue
			}
			// Find descendant SpanRecursive with matching SpanTag (prefer deeper/smaller first).
			subPaths := collectPaths(parent, func(n *Node) bool {
				return n != parent && n.IsSpan && n.SpanKind == SpanRecursive && n.SpanTag == parent.SpanTag
			})
			for i := len(subPaths) - 1; i >= 0; i-- {
				child := getAt(parent, subPaths[i])
				cand := s.best.Clone()
				setAt(cand, p, child.Clone())
				if s.tryCand(cand) {
					lifted = true
					break
				}
			}
			if lifted {
				break
			}
		}
		if !lifted {
			break
		}
	}
}

// --- Pass 1B: SpanCollection ddmin Chunk Deletion & Adjacent Swap ---

func (s *shrinkState) shrinkCollections() {
	for s.used < s.budget {
		colPaths := collectPaths(s.best, func(n *Node) bool {
			return n.IsSpan && n.SpanKind == SpanCollection
		})
		prog := false
		for _, p := range colPaths {
			col := getAt(s.best, p)
			if col == nil || len(col.Children) < 2 {
				continue
			}
			lenNode := col.Children[0]
			if lenNode.IsSpan || lenNode.Choice.Kind != KindInt {
				continue
			}
			minLen := int(lenNode.Choice.IntMin)
			elems := col.Children[1:]
			n := len(elems)
			if n <= minLen {
				continue
			}

			// Try empty / minLen prefix directly first.
			if minLen == 0 {
				cand := s.best.Clone()
				cCol := getAt(cand, p)
				cCol.Children[0].Choice.IntVal = 0
				cCol.Children = cCol.Children[:1]
				if s.tryCand(cand) {
					prog = true
					break
				}
			}

			// Zeller ddmin chunk deletion: chunkSize = n/2, n/4, ..., 1.
			for chunk := max(1, (n-minLen)/2); chunk >= 1; chunk /= 2 {
				for start := 0; start < n && s.used < s.budget; start += chunk {
					end := min(n, start+chunk)
					newN := n - (end - start)
					if newN < minLen {
						continue
					}
					cand := s.best.Clone()
					cCol := getAt(cand, p)
					cCol.Children[0].Choice.IntVal = int64(newN)
					cCol.Children = append(cCol.Children[:1+start], cCol.Children[1+end:]...)
					if s.tryCand(cand) {
						prog = true
						break
					}
				}
				if prog {
					break
				}
				if chunk == 1 {
					break
				}
			}
			if prog {
				break
			}
		}
		if !prog {
			break
		}
	}
}

// --- Pass 1C: SpanSubslice Index-Set ddmin + Leftward Shift + Canonical Knuth-S Re-Encode ---

func decodeSubsliceIndices(sp *Node) []int {
	n := sp.SubN
	var k, coinIdx int
	if sp.SubMin == sp.SubMax {
		k = sp.SubMin
		coinIdx = 0
	} else {
		if len(sp.Children) == 0 {
			return nil
		}
		k = int(sp.Children[0].Choice.IntVal)
		coinIdx = 1
	}
	out := make([]int, 0, k)
	rem := k
	for i := 0; i < n && rem > 0; i++ {
		avail := n - i
		if rem == avail {
			for j := i; j < n; j++ {
				out = append(out, j)
			}
			break
		}
		skip := false
		if coinIdx < len(sp.Children) {
			skip = sp.Children[coinIdx].Choice.BoolVal
			coinIdx++
		}
		if !skip {
			out = append(out, i)
			rem--
		}
	}
	return out
}

func encodeSubsliceCanonical(n, minLen, maxLen int, indices []int) *Node {
	sp := &Node{
		IsSpan:   true,
		SpanKind: SpanSubslice,
		SubN:     n,
		SubMin:   minLen,
		SubMax:   maxLen,
	}
	k := len(indices)
	if minLen < maxLen {
		tgt := defaultIntTarget(int64(minLen), int64(maxLen))
		sp.Children = append(sp.Children, &Node{
			Choice: Choice{
				Kind:      KindInt,
				IntVal:    int64(k),
				IntMin:    int64(minLen),
				IntMax:    int64(maxLen),
				IntTarget: tgt,
			},
		})
	}
	rem := k
	selPos := 0
	for i := 0; i < n && rem > 0; i++ {
		avail := n - i
		if rem == avail {
			break
		}
		take := selPos < k && indices[selPos] == i
		sp.Children = append(sp.Children, &Node{
			Choice: Choice{Kind: KindBool, BoolVal: !take},
		})
		if take {
			selPos++
			rem--
		}
	}
	return sp
}

func (s *shrinkState) shrinkSubslices() {
	for s.used < s.budget {
		paths := collectPaths(s.best, func(n *Node) bool {
			return n.IsSpan && n.SpanKind == SpanSubslice
		})
		prog := false
		for _, p := range paths {
			sp := getAt(s.best, p)
			if sp == nil || len(sp.Children) == 0 {
				continue
			}
			idxs := decodeSubsliceIndices(sp)
			k := len(idxs)
			// 1. Delete chunks (ddmin) down to SubMin.
			if k > sp.SubMin {
				for chunk := max(1, (k-sp.SubMin)/2); chunk >= 1; chunk /= 2 {
					for start := 0; start < k && s.used < s.budget; start += chunk {
						end := min(k, start+chunk)
						if k-(end-start) < sp.SubMin {
							continue
						}
						sub := append(slices.Clone(idxs[:start]), idxs[end:]...)
						cand := s.best.Clone()
						setAt(cand, p, encodeSubsliceCanonical(sp.SubN, sp.SubMin, sp.SubMax, sub))
						if s.tryCand(cand) {
							prog = true
							break
						}
					}
					if prog || chunk == 1 {
						break
					}
				}
				if prog {
					break
				}
			}
			// 2. Leftward index shift (binary search each idxs[j] toward minAllowed).
			for j := range k {
				lo := 0
				if j > 0 {
					lo = idxs[j-1] + 1
				}
				hi := idxs[j]
				for lo < hi && s.used < s.budget {
					mid := lo + (hi-lo)/2
					// Try lo directly first for fast convergence to 0.
					tryVal := lo
					if tryVal == hi {
						break
					}
					sub := slices.Clone(idxs)
					sub[j] = tryVal
					cand := s.best.Clone()
					setAt(cand, p, encodeSubsliceCanonical(sp.SubN, sp.SubMin, sp.SubMax, sub))
					if s.tryCand(cand) {
						prog = true
						break
					}
					if mid == lo {
						break
					}
					sub[j] = mid
					cand2 := s.best.Clone()
					setAt(cand2, p, encodeSubsliceCanonical(sp.SubN, sp.SubMin, sp.SubMax, sub))
					if s.tryCand(cand2) {
						prog = true
						break
					}
					lo = mid + 1
				}
				if prog {
					break
				}
			}
			if prog {
				break
			}
		}
		if !prog {
			break
		}
	}
}

// --- Pass 2A: Coupled Equal-Scalar and Equal-String/Bytes Shrinking ---

func midpointInt64(lo, hi int64) int64 {
	if hi >= lo {
		return lo + int64((uint64(hi)-uint64(lo))/2)
	}
	return lo - int64((uint64(lo)-uint64(hi))/2)
}

func (s *shrinkState) shrinkIntGroup(group []nodePath) {
	if len(group) < 2 {
		return
	}
	first := getAt(s.best, group[0])
	if first == nil || first.IsSpan || first.Choice.Kind != KindInt {
		return
	}
	cur := first.Choice.IntVal
	lo := int64(math.MinInt64)
	hi := int64(math.MaxInt64)
	for _, p := range group {
		nd := getAt(s.best, p)
		if nd == nil || nd.IsSpan || nd.Choice.Kind != KindInt || nd.Choice.IntVal != cur {
			return
		}
		if nd.Choice.IntMin > lo {
			lo = nd.Choice.IntMin
		}
		if nd.Choice.IntMax < hi {
			hi = nd.Choice.IntMax
		}
	}
	tgt := defaultIntTarget(lo, hi)
	if cur == tgt {
		return
	}
	// Try tgt directly first.
	if s.trySetIntGroup(group, tgt) {
		return
	}
	// If negative and positive mirror is legal, try positive mirror first.
	if cur < 0 && cur > math.MinInt64 && -cur >= lo && -cur <= hi {
		if s.trySetIntGroup(group, -cur) {
			cur = -cur
		}
	}
	loBound, hiBound := tgt, cur
	for s.used < s.budget {
		mid := midpointInt64(loBound, hiBound)
		if mid == loBound || mid == hiBound {
			break
		}
		if s.trySetIntGroup(group, mid) {
			hiBound = mid
		} else {
			loBound = mid
		}
	}
}

func (s *shrinkState) shrinkCoupledEqual() {
	// Group equal Int choices.
	intPaths := collectPaths(s.best, func(n *Node) bool {
		return !n.IsSpan && n.Choice.Kind == KindInt
	})
	byInt := make(map[int64][]nodePath)
	var intKeys []int64
	for _, p := range intPaths {
		nd := getAt(s.best, p)
		if _, exists := byInt[nd.Choice.IntVal]; !exists {
			intKeys = append(intKeys, nd.Choice.IntVal)
		}
		byInt[nd.Choice.IntVal] = append(byInt[nd.Choice.IntVal], p)
	}
	for _, val := range intKeys {
		group := byInt[val]
		if len(group) < 2 {
			continue
		}
		before := s.best
		s.shrinkIntGroup(group)
		// If full group didn't move and >2 members, try pairs so an unrelated 3rd equal value doesn't block a coupled pair.
		if s.best == before && len(group) > 2 && len(group) <= 8 {
			for i := 0; i < len(group) && s.used < s.budget; i++ {
				for j := i + 1; j < len(group) && s.used < s.budget; j++ {
					s.shrinkIntGroup([]nodePath{group[i], group[j]})
				}
			}
		}
	}

	// Group equal Runes (string) choices.
	strPaths := collectPaths(s.best, func(n *Node) bool {
		return !n.IsSpan && n.Choice.Kind == KindRunes
	})
	byStr := make(map[string][]nodePath)
	var strKeys []string
	for _, p := range strPaths {
		nd := getAt(s.best, p)
		k := string(nd.Choice.RunesVal)
		if _, exists := byStr[k]; !exists {
			strKeys = append(strKeys, k)
		}
		byStr[k] = append(byStr[k], p)
	}
	for _, str := range strKeys {
		group := byStr[str]
		if len(group) < 2 || len(str) == 0 {
			continue
		}
		// Re-verify all members still hold str in s.best (an earlier key may have mutated s.best).
		stillMatch := true
		for _, p := range group {
			nd := getAt(s.best, p)
			if nd == nil || nd.IsSpan || nd.Choice.Kind != KindRunes || string(nd.Choice.RunesVal) != str {
				stillMatch = false
				break
			}
		}
		if !stillMatch {
			continue
		}
		rs := []rune(str)
		minL := 0
		for _, p := range group {
			if nd := getAt(s.best, p); nd.Choice.RunesMin > minL {
				minL = nd.Choice.RunesMin
			}
		}
		// Simultaneously shrink length via ddmin across all occurrences!
		for len(rs) > minL && s.used < s.budget {
			shrunk := false
			for chunk := max(1, (len(rs)-minL)/2); chunk >= 1; chunk /= 2 {
				for start := 0; start < len(rs) && s.used < s.budget; start += chunk {
					end := min(len(rs), start+chunk)
					if len(rs)-(end-start) < minL {
						continue
					}
					sub := append(slices.Clone(rs[:start]), rs[end:]...)
					if s.trySetRuneGroup(group, sub) {
						rs = sub
						shrunk = true
						break
					}
				}
				if shrunk || chunk == 1 {
					break
				}
			}
			if !shrunk {
				break
			}
		}
		// Pick the first legal shrink-target rune in the intersection of all
		// non-empty alphabets across the group (preferring 'a' if unrestricted/shared).
		if tgtRune, ok := s.sharedTargetRune(group); ok {
			for i := range rs {
				if rs[i] != tgtRune && s.used < s.budget {
					sub := slices.Clone(rs)
					sub[i] = tgtRune
					if s.trySetRuneGroup(group, sub) {
						rs = sub
					}
				}
			}
		}
	}

	// Group equal Bytes choices.
	bytePaths := collectPaths(s.best, func(n *Node) bool {
		return !n.IsSpan && n.Choice.Kind == KindBytes
	})
	byBytes := make(map[string][]nodePath)
	var byteKeys []string
	for _, p := range bytePaths {
		nd := getAt(s.best, p)
		k := string(nd.Choice.BytesVal)
		if _, exists := byBytes[k]; !exists {
			byteKeys = append(byteKeys, k)
		}
		byBytes[k] = append(byBytes[k], p)
	}
	for _, k := range byteKeys {
		group := byBytes[k]
		if len(group) < 2 || len(k) == 0 {
			continue
		}
		stillMatch := true
		for _, p := range group {
			nd := getAt(s.best, p)
			if nd == nil || nd.IsSpan || nd.Choice.Kind != KindBytes || string(nd.Choice.BytesVal) != k {
				stillMatch = false
				break
			}
		}
		if !stillMatch {
			continue
		}
		b := []byte(k)
		minL := 0
		for _, p := range group {
			if nd := getAt(s.best, p); nd.Choice.BytesMin > minL {
				minL = nd.Choice.BytesMin
			}
		}
		for len(b) > minL && s.used < s.budget {
			shrunk := false
			for chunk := max(1, (len(b)-minL)/2); chunk >= 1; chunk /= 2 {
				for start := 0; start < len(b) && s.used < s.budget; start += chunk {
					end := min(len(b), start+chunk)
					if len(b)-(end-start) < minL {
						continue
					}
					sub := append(slices.Clone(b[:start]), b[end:]...)
					if s.trySetByteGroup(group, sub) {
						b = sub
						shrunk = true
						break
					}
				}
				if shrunk || chunk == 1 {
					break
				}
			}
			if !shrunk {
				break
			}
		}
		if tgtByte, ok := s.sharedTargetByte(group); ok {
			for i := range b {
				if b[i] != tgtByte && s.used < s.budget {
					sub := slices.Clone(b)
					sub[i] = tgtByte
					if s.trySetByteGroup(group, sub) {
						b = sub
					}
				}
			}
		}
	}
}

func (s *shrinkState) sharedTargetRune(group []nodePath) (rune, bool) {
	var restricted [][]rune
	for _, p := range group {
		nd := getAt(s.best, p)
		if nd == nil || nd.IsSpan || nd.Choice.Kind != KindRunes {
			return 0, false
		}
		if len(nd.Choice.RuneAlph) > 0 {
			restricted = append(restricted, nd.Choice.RuneAlph)
		}
	}
	if len(restricted) == 0 {
		return 'a', true
	}
	for _, cand := range restricted[0] {
		ok := true
		for _, other := range restricted[1:] {
			if !slices.Contains(other, cand) {
				ok = false
				break
			}
		}
		if ok {
			return cand, true
		}
	}
	return 0, false
}

func (s *shrinkState) sharedTargetByte(group []nodePath) (byte, bool) {
	var restricted [][]byte
	for _, p := range group {
		nd := getAt(s.best, p)
		if nd == nil || nd.IsSpan || nd.Choice.Kind != KindBytes {
			return 0, false
		}
		if len(nd.Choice.ByteAlph) > 0 {
			restricted = append(restricted, nd.Choice.ByteAlph)
		}
	}
	if len(restricted) == 0 {
		return 0, true
	}
	for _, cand := range restricted[0] {
		ok := true
		for _, other := range restricted[1:] {
			if !slices.Contains(other, cand) {
				ok = false
				break
			}
		}
		if ok {
			return cand, true
		}
	}
	return 0, false
}

func (s *shrinkState) trySetIntGroup(group []nodePath, v int64) bool {
	cand := s.best.Clone()
	for _, p := range group {
		nd := getAt(cand, p)
		if nd == nil || nd.IsSpan || nd.Choice.Kind != KindInt || v < nd.Choice.IntMin || v > nd.Choice.IntMax {
			return false
		}
		nd.Choice.IntVal = v
	}
	return s.tryCand(cand)
}

func (s *shrinkState) trySetRuneGroup(group []nodePath, rs []rune) bool {
	cand := s.best.Clone()
	for _, p := range group {
		nd := getAt(cand, p)
		if nd == nil || nd.IsSpan || nd.Choice.Kind != KindRunes || len(rs) < nd.Choice.RunesMin || len(rs) > nd.Choice.RunesMax {
			return false
		}
		if len(nd.Choice.RuneAlph) > 0 {
			for _, r := range rs {
				if !slices.Contains(nd.Choice.RuneAlph, r) {
					return false
				}
			}
		}
		nd.Choice.RunesVal = slices.Clone(rs)
	}
	return s.tryCand(cand)
}

func (s *shrinkState) trySetByteGroup(group []nodePath, b []byte) bool {
	cand := s.best.Clone()
	for _, p := range group {
		nd := getAt(cand, p)
		if nd == nil || nd.IsSpan || nd.Choice.Kind != KindBytes || len(b) < nd.Choice.BytesMin || len(b) > nd.Choice.BytesMax {
			return false
		}
		if len(nd.Choice.ByteAlph) > 0 {
			for _, v := range b {
				if !slices.Contains(nd.Choice.ByteAlph, v) {
					return false
				}
			}
		}
		nd.Choice.BytesVal = slices.Clone(b)
	}
	return s.tryCand(cand)
}

// --- Pass 2B: Window-Capped Paired-Delta Transfers (a-d, b-d) and (a-d, b+d) ---

func (s *shrinkState) shrinkPairedDelta() {
	intPaths := collectPaths(s.best, func(n *Node) bool {
		return !n.IsSpan && n.Choice.Kind == KindInt
	})
	const window = 6
	for i := 0; i < len(intPaths) && s.used < s.budget; i++ {
		for j := i + 1; j < len(intPaths) && j <= i+window && s.used < s.budget; j++ {
			// Both transfers strictly decrease (|a-ta|, |b-tb|) lexicographically,
			// preserving a well-founded acyclic shrink order:
			//   (a-d, b-d): preserves b-a while shrinking both toward target.
			//   (a-d, b+d): preserves a+b while moving mass strictly left-to-right.
			s.shrinkPairDirection(intPaths[i], intPaths[j], -1)
			s.shrinkPairDirection(intPaths[i], intPaths[j], +1)
		}
	}
}

// shrinkPairDirection moves pa toward its target by d while shifting pb by signB*d,
// clamping maxD to both choices' legal bounds in overflow-safe uint64 arithmetic.
func (s *shrinkState) shrinkPairDirection(pa, pb nodePath, signB int64) {
	na := getAt(s.best, pa)
	nb := getAt(s.best, pb)
	if na == nil || nb == nil || na.IsSpan || nb.IsSpan || na.Choice.Kind != KindInt || nb.Choice.Kind != KindInt {
		return
	}
	ca, cb := na.Choice, nb.Choice
	if ca.IntVal == ca.IntTarget {
		return
	}
	var dir int64 // +1 if decreasing a toward target, -1 if increasing a toward target
	var maxMag uint64
	if ca.IntVal > ca.IntTarget {
		dir = 1
		maxMag = uint64(ca.IntVal) - uint64(ca.IntTarget)
	} else {
		dir = -1
		maxMag = uint64(ca.IntTarget) - uint64(ca.IntVal)
	}
	// Limit maxMag so newB stays in [cb.IntMin, cb.IntMax].
	bDir := dir * signB // delta applied to b is bDir * mag
	var bHeadroom uint64
	if bDir > 0 {
		bHeadroom = uint64(cb.IntMax) - uint64(cb.IntVal)
	} else {
		bHeadroom = uint64(cb.IntVal) - uint64(cb.IntMin)
	}
	if bHeadroom < maxMag {
		maxMag = bHeadroom
	}
	if maxMag == 0 {
		return
	}

	tryMag := func(mag uint64) bool {
		cand := s.best.Clone()
		xa := getAt(cand, pa)
		xb := getAt(cand, pb)
		if xa == nil || xb == nil || xa.IsSpan || xb.IsSpan || xa.Choice.Kind != KindInt || xb.Choice.Kind != KindInt {
			return false
		}
		var newA, newB int64
		if dir > 0 {
			if mag > uint64(xa.Choice.IntVal)-uint64(xa.Choice.IntMin) {
				return false
			}
			newA = int64(uint64(xa.Choice.IntVal) - mag)
		} else {
			if mag > uint64(xa.Choice.IntMax)-uint64(xa.Choice.IntVal) {
				return false
			}
			newA = int64(uint64(xa.Choice.IntVal) + mag)
		}
		if bDir > 0 {
			if mag > uint64(xb.Choice.IntMax)-uint64(xb.Choice.IntVal) {
				return false
			}
			newB = int64(uint64(xb.Choice.IntVal) + mag)
		} else {
			if mag > uint64(xb.Choice.IntVal)-uint64(xb.Choice.IntMin) {
				return false
			}
			newB = int64(uint64(xb.Choice.IntVal) - mag)
		}
		xa.Choice.IntVal = newA
		xb.Choice.IntVal = newB
		return s.tryCand(cand)
	}

	if tryMag(maxMag) {
		return
	}
	// Invariant: hi is a known-failing shift magnitude from the current s.best.
	hi := maxMag
	for hi > 1 && s.used < s.budget {
		mid := hi / 2
		if tryMag(mid) {
			hi -= mid
		} else {
			hi = mid
		}
	}
}

// --- Pass 3: Per-Primitive Value Shrinking ---

func (s *shrinkState) shrinkPrimitives() {
	paths := collectPaths(s.best, func(n *Node) bool { return !n.IsSpan })
	for _, p := range paths {
		if s.used >= s.budget {
			break
		}
		nd := getAt(s.best, p)
		if nd == nil || nd.IsSpan {
			continue
		}
		switch nd.Choice.Kind {
		case KindBool:
			if nd.Choice.BoolVal {
				cand := s.best.Clone()
				getAt(cand, p).Choice.BoolVal = false
				s.tryCand(cand)
			}
		case KindChoice:
			c := nd.Choice
			switched := false
			for alt := 0; alt < c.ChoiceVal && s.used < s.budget; alt++ {
				if alt < len(c.ChoiceWeights) && c.ChoiceWeights[alt] == 0 {
					continue
				}
				cand := s.best.Clone()
				getAt(cand, p).Choice.ChoiceVal = alt
				if s.tryCand(cand) {
					switched = true
					break
				}
			}
			if switched {
				// Arm switch can alter downstream tree structure; let fixpoint loop re-collect.
				return
			}
		case KindInt:
			s.shrinkIntAt(p)
		case KindFloat:
			s.shrinkFloatAt(p)
		case KindBytes:
			s.shrinkBytesAt(p)
		case KindRunes:
			s.shrinkRunesAt(p)
		}
	}
}

func (s *shrinkState) shrinkIntAt(p nodePath) {
	nd := getAt(s.best, p)
	if nd == nil || nd.IsSpan || nd.Choice.Kind != KindInt {
		return
	}
	cur := nd.Choice.IntVal
	tgt := nd.Choice.IntTarget
	if cur == tgt {
		return
	}
	tryV := func(v int64) bool {
		cand := s.best.Clone()
		x := getAt(cand, p)
		if x == nil || x.IsSpan || x.Choice.Kind != KindInt {
			return false
		}
		x.Choice.IntVal = v
		return s.tryCand(cand)
	}
	if tryV(tgt) {
		return
	}
	// If negative and positive mirror is legal, try positive mirror first.
	if cur < 0 && cur > math.MinInt64 && -cur >= nd.Choice.IntMin && -cur <= nd.Choice.IntMax {
		if tryV(-cur) {
			cur = -cur
		}
	}
	lo, hi := tgt, cur
	for s.used < s.budget {
		mid := midpointInt64(lo, hi)
		if mid == lo || mid == hi {
			break
		}
		if tryV(mid) {
			hi = mid
		} else {
			lo = mid
		}
	}
}

func (s *shrinkState) shrinkFloatAt(p nodePath) {
	nd := getAt(s.best, p)
	if nd == nil {
		return
	}
	dom := nd.Choice.FloatDom
	curR := nd.Choice.FloatRank
	tgtR := dom.ShrinkTargetRank()
	if curR == tgtR {
		return
	}
	tryRank := func(r uint64) bool {
		if r < dom.MinRank || r > dom.MaxRank {
			return false
		}
		cand := s.best.Clone()
		getAt(cand, p).Choice.FloatRank = r
		return s.tryCand(cand)
	}
	if tryRank(tgtR) {
		return
	}
	// 1-2. Integer probes and integer binary search apply only to finite floats
	// (guarding NaN/Inf prevents NaN != NaN infinite loops).
	curF := dom.RankToFloat(curR)
	tgtF := dom.RankToFloat(tgtR)
	if !math.IsNaN(curF) && !math.IsInf(curF, 0) && !math.IsNaN(tgtF) && !math.IsInf(tgtF, 0) {
		for _, probe := range []float64{math.Trunc(curF), math.Round(curF), math.Ceil(curF), math.Floor(curF)} {
			if math.Abs(probe-tgtF) < math.Abs(curF-tgtF) || (probe == math.Trunc(curF) && probe != curF) {
				if r, ok := dom.FloatToRank(probe); ok && tryRank(r) {
					curR = r
					curF = probe
					break
				}
			}
		}
		if intLo, intHi := math.Trunc(tgtF), math.Trunc(curF); intLo != intHi {
			for s.used < s.budget {
				mid := math.Trunc(intLo + (intHi-intLo)/2)
				if mid == intLo || mid == intHi {
					break
				}
				if r, ok := dom.FloatToRank(mid); ok && tryRank(r) {
					intHi = mid
					curR = r
				} else {
					intLo = mid
				}
			}
		}
	}
	// 3. Dense legal-rank binary search toward tgtR.
	lo, hi := tgtR, curR
	for s.used < s.budget {
		var mid uint64
		if hi > lo {
			mid = lo + (hi-lo)/2
		} else {
			mid = hi + (lo-hi)/2
		}
		if mid == lo || mid == hi {
			break
		}
		if tryRank(mid) {
			hi = mid
		} else {
			lo = mid
		}
	}
}

func (s *shrinkState) shrinkBytesAt(p nodePath) {
	nd := getAt(s.best, p)
	if nd == nil {
		return
	}
	b := slices.Clone(nd.Choice.BytesVal)
	minL := nd.Choice.BytesMin
	// Chunk ddmin deletion on byte slice.
	for len(b) > minL && s.used < s.budget {
		prog := false
		for chunk := max(1, (len(b)-minL)/2); chunk >= 1; chunk /= 2 {
			for start := 0; start < len(b) && s.used < s.budget; start += chunk {
				end := min(len(b), start+chunk)
				if len(b)-(end-start) < minL {
					continue
				}
				sub := append(slices.Clone(b[:start]), b[end:]...)
				cand := s.best.Clone()
				getAt(cand, p).Choice.BytesVal = sub
				if s.tryCand(cand) {
					b = sub
					prog = true
					break
				}
			}
			if prog || chunk == 1 {
				break
			}
		}
		if !prog {
			break
		}
	}
	// Element byte shrink: binary search toward target (or alphabet index 0).
	alph := nd.Choice.ByteAlph
	for i := range b {
		if s.used >= s.budget {
			break
		}
		tryByte := func(v byte) bool {
			sub := slices.Clone(b)
			sub[i] = v
			cand := s.best.Clone()
			getAt(cand, p).Choice.BytesVal = sub
			if s.tryCand(cand) {
				b = sub
				return true
			}
			return false
		}
		if len(alph) > 0 {
			idx := slices.Index(alph, b[i])
			if idx <= 0 {
				continue
			}
			if tryByte(alph[0]) {
				continue
			}
			lo, hi := 0, idx
			for s.used < s.budget {
				mid := lo + (hi-lo)/2
				if mid == lo || mid == hi {
					break
				}
				if tryByte(alph[mid]) {
					hi = mid
				} else {
					lo = mid
				}
			}
		} else {
			if b[i] == 0 {
				continue
			}
			if tryByte(0) {
				continue
			}
			lo, hi := int(0), int(b[i])
			for s.used < s.budget {
				mid := lo + (hi-lo)/2
				if mid == lo || mid == hi {
					break
				}
				if tryByte(byte(mid)) {
					hi = mid
				} else {
					lo = mid
				}
			}
		}
	}
}

func (s *shrinkState) shrinkRunesAt(p nodePath) {
	nd := getAt(s.best, p)
	if nd == nil {
		return
	}
	rs := slices.Clone(nd.Choice.RunesVal)
	minL := nd.Choice.RunesMin
	for len(rs) > minL && s.used < s.budget {
		prog := false
		for chunk := max(1, (len(rs)-minL)/2); chunk >= 1; chunk /= 2 {
			for start := 0; start < len(rs) && s.used < s.budget; start += chunk {
				end := min(len(rs), start+chunk)
				if len(rs)-(end-start) < minL {
					continue
				}
				sub := append(slices.Clone(rs[:start]), rs[end:]...)
				cand := s.best.Clone()
				getAt(cand, p).Choice.RunesVal = sub
				if s.tryCand(cand) {
					rs = sub
					prog = true
					break
				}
			}
			if prog || chunk == 1 {
				break
			}
		}
		if !prog {
			break
		}
	}
	alph := nd.Choice.RuneAlph
	for i := range rs {
		if s.used >= s.budget {
			break
		}
		tryRune := func(r rune) bool {
			if !utf8.ValidRune(r) {
				return false
			}
			sub := slices.Clone(rs)
			sub[i] = r
			cand := s.best.Clone()
			getAt(cand, p).Choice.RunesVal = sub
			if s.tryCand(cand) {
				rs = sub
				return true
			}
			return false
		}
		if len(alph) > 0 {
			idx := slices.Index(alph, rs[i])
			if idx <= 0 {
				continue
			}
			if tryRune(alph[0]) {
				continue
			}
			lo, hi := 0, idx
			for s.used < s.budget {
				mid := lo + (hi-lo)/2
				if mid == lo || mid == hi {
					break
				}
				if tryRune(alph[mid]) {
					hi = mid
				} else {
					lo = mid
				}
			}
		} else {
			if rs[i] == 'a' {
				continue
			}
			if tryRune('a') {
				continue
			}
			// Binary search codepoint toward 'a' (shrinking non-ASCII down into ASCII too).
			lo, hi := int64('a'), int64(rs[i])
			for s.used < s.budget {
				mid := midpointInt64(lo, hi)
				if mid == lo || mid == hi {
					break
				}
				if tryRune(rune(mid)) {
					hi = mid
				} else {
					lo = mid
				}
			}
		}
	}
}

// --- Stateful Machine Spike Helper (Pre weight-zeroing + shrink-time precondition drop) ---

// StateOp is a minimal spike model of Assay's state.Op for shrink benchmarking.
type StateOp[M any] struct {
	Name   string
	Weight uint32
	Pre    func(*M) bool
	Run    func(*T, *M)
}

// RunStateMachine executes a stateful sequence of minSteps..maxSteps steps with
// generation-time Pre(&m) weight-zeroing and shrink-time precondition drop.
// If onStep != nil, it is invoked with each op's name right before execution so
// callers observe the full trace including the failing step.
func RunStateMachine[M any](t *T, initModel func() M, minSteps, maxSteps int, ops []StateOp[M], onStep func(string)) []string {
	m := initModel()
	colSpan := t.pushSpan(SpanCollection, "state")
	n := int(t.IntRange(int64(minSteps), int64(maxSteps)))
	dropped := 0
	actionOpen := false
	defer func() {
		if actionOpen {
			t.popSpan()
		}
		// Keep colSpan's length node canonical (n - dropped >= minSteps) even when
		// a step aborts early via t.Fatalf!
		if minSteps < maxSteps && len(colSpan.Children) > 0 && !colSpan.Children[0].IsSpan && colSpan.Children[0].Choice.Kind == KindInt {
			surviving := n - dropped
			if surviving < minSteps {
				surviving = minSteps
			}
			colSpan.Children[0].Choice.IntVal = int64(surviving)
		}
		t.popSpan()
	}()
	weights := make([]uint32, len(ops))
	var executed []string
	for i := range n {
		t.pushSpan(SpanAction, "")
		actionOpen = true
		if t.InShrink() {
			// During shrinking, replay the recorded op choice directly; if Pre(&m)
			// is false (e.g. a prerequisite step was deleted), drop this step instead
			// of re-rolling another op and prune the dead SpanAction from colSpan.
			for j, op := range ops {
				weights[j] = max(op.Weight, 1)
			}
			idx := t.Choice(weights)
			if ops[idx].Pre == nil || ops[idx].Pre(&m) {
				executed = append(executed, ops[idx].Name)
				if onStep != nil {
					onStep(ops[idx].Name)
				}
				ops[idx].Run(t, &m)
				actionOpen = false
				t.popSpan()
			} else {
				actionOpen = false
				t.popSpan()
				colSpan.Children = colSpan.Children[:len(colSpan.Children)-1]
				dropped++
				if n-dropped < minSteps {
					t.Discard("too few surviving steps after precondition drop")
				}
			}
			continue
		}
		var total uint64
		for j, op := range ops {
			w := max(op.Weight, 1)
			if op.Pre != nil && !op.Pre(&m) {
				w = 0
			}
			weights[j] = w
			total += uint64(w)
		}
		if total == 0 {
			actionOpen = false
			t.popSpan()
			colSpan.Children = colSpan.Children[:len(colSpan.Children)-1]
			dropped += n - i
			break
		}
		idx := t.Choice(weights)
		executed = append(executed, ops[idx].Name)
		if onStep != nil {
			onStep(ops[idx].Name)
		}
		ops[idx].Run(t, &m)
		actionOpen = false
		t.popSpan()
	}
	if len(executed) < minSteps {
		t.Discard("too few surviving steps after precondition drop")
	}
	return executed
}
