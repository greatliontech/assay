// Package choicetree spikes Assay's unified Patricia ChoiceTree, dense IEEE-754
// float legal-rank bijection, disjoint exhausted intervals, Bytes/Runes mixed-radix
// rank intervals, synchronized diagonal boundary phase, and Knuth-S Subslice.
package choicetree

import (
	"crypto/sha256"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
)

// --- 1. Dense IEEE-754 Float Legal-Rank Bijection ---

// FloatFlags controls opt-in IEEE-754 categories.
type FloatFlags uint8

const (
	FloatSubnormal FloatFlags = 1 << iota
	FloatInf
	FloatNaN
)

// FloatDomain represents a dense, hole-free bijection [MinRank, MaxRank] over
// all legal IEEE-754 float values for the given bit width, flags, and bounds.
type FloatDomain struct {
	Bits    uint8 // 32 or 64
	Flags   FloatFlags
	MinRank uint64
	MaxRank uint64
	HasNaN  bool
	NaNRank uint64
}

func rawTotalKey64(f float64) uint64 {
	b := math.Float64bits(f)
	if b&(1<<63) != 0 {
		return ^b
	}
	return b ^ (1 << 63)
}

func fromTotalKey64(k uint64) float64 {
	if k&(1<<63) == 0 {
		return math.Float64frombits(^k)
	}
	return math.Float64frombits(k ^ (1 << 63))
}

func rawTotalKey32(f float32) uint32 {
	b := math.Float32bits(f)
	if b&(1<<31) != 0 {
		return ^b
	}
	return b ^ (1 << 31)
}

func fromTotalKey32(k uint32) float32 {
	if k&(1<<31) == 0 {
		return math.Float32frombits(^k)
	}
	return math.Float32frombits(k ^ (1 << 31))
}

// Raw IEEE-754 total-order key boundaries for non-NaN floats (excluding NaN payloads):
// For 64-bit:
//   -Inf          : 0x000f_ffff_ffff_ffff
//   -MaxFloat64   : 0x0010_0000_0000_0000
//   -SmallNormal  : 0x7fef_ffff_ffff_ffff
//   -Subnormals   : [0x7ff0_0000_0000_0000 .. 0x7fff_ffff_ffff_fffe] (count = (1<<52)-1)
//   -0.0          : 0x7fff_ffff_ffff_ffff
//   +0.0          : 0x8000_0000_0000_0000
//   +Subnormals   : [0x8000_0000_0000_0001 .. 0x800f_ffff_ffff_ffff] (count = (1<<52)-1)
//   +SmallNormal  : 0x8010_0000_0000_0000
//   +MaxFloat64   : 0xffe0_... -> 0xffef_ffff_ffff_ffff
//   +Inf          : 0xfff0_0000_0000_0000

const (
	negInfKey64    uint64 = 0x000f_ffff_ffff_ffff
	negMaxKey64    uint64 = 0x0010_0000_0000_0000
	negNormMin64   uint64 = 0x7fef_ffff_ffff_ffff
	negZeroKey64   uint64 = 0x7fff_ffff_ffff_ffff
	posZeroKey64   uint64 = 0x8000_0000_0000_0000
	posNormMin64   uint64 = 0x8010_0000_0000_0000
	posMaxKey64    uint64 = 0xffef_ffff_ffff_ffff
	posInfKey64    uint64 = 0xfff0_0000_0000_0000
	subnormHole64  uint64 = (1 << 52) - 1

	negInfKey32   uint64 = 0x007f_ffff
	negMaxKey32   uint64 = 0x0080_0000
	negNormMin32  uint64 = 0x7f7f_ffff
	negZeroKey32  uint64 = 0x7fff_ffff
	posZeroKey32  uint64 = 0x8000_0000
	posNormMin32  uint64 = 0x8080_0000
	posMaxKey32   uint64 = 0xff7f_ffff
	posInfKey32   uint64 = 0xff80_0000
	subnormHole32 uint64 = (1 << 23) - 1
)

type floatGeom struct {
	negInf, negMax, negNormMin, negZero, posZero, posNormMin, posMax, posInf, hole uint64
}

func geomOf(bits uint8) floatGeom {
	if bits == 32 {
		return floatGeom{negInfKey32, negMaxKey32, negNormMin32, negZeroKey32, posZeroKey32, posNormMin32, posMaxKey32, posInfKey32, subnormHole32}
	}
	return floatGeom{negInfKey64, negMaxKey64, negNormMin64, negZeroKey64, posZeroKey64, posNormMin64, posMaxKey64, posInfKey64, subnormHole64}
}

func rawKey(v float64, bits uint8) uint64 {
	if bits == 32 {
		return uint64(rawTotalKey32(float32(v)))
	}
	return rawTotalKey64(v)
}

func fromRawKey(k uint64, bits uint8) float64 {
	if bits == 32 {
		return float64(fromTotalKey32(uint32(k)))
	}
	return fromTotalKey64(k)
}

// denseKeyToRank converts a legal non-NaN raw total-order key into a hole-free
// rank starting at baseKey (negInf if FloatInf else negMax).
func (d FloatDomain) rawToDense(k uint64) (uint64, bool) {
	g := geomOf(d.Bits)
	base := g.negMax
	top := g.posMax
	if d.Flags&FloatInf != 0 {
		base = g.negInf
		top = g.posInf
	}
	if k < base || k > top {
		return 0, false
	}
	if d.Flags&FloatSubnormal != 0 {
		return k - base, true
	}
	// Subnormals excluded: two holes (negNormMin, negZero) and (posZero, posNormMin).
	switch {
	case k <= g.negNormMin:
		return k - base, true
	case k < g.negZero:
		return 0, false // negative subnormal hole
	case k == g.negZero:
		return (k - base) - g.hole, true
	case k == g.posZero:
		return (k - base) - g.hole, true
	case k < g.posNormMin:
		return 0, false // positive subnormal hole
	default:
		return (k - base) - 2*g.hole, true
	}
}

func (d FloatDomain) denseToRaw(r uint64) uint64 {
	g := geomOf(d.Bits)
	base := g.negMax
	if d.Flags&FloatInf != 0 {
		base = g.negInf
	}
	if d.Flags&FloatSubnormal != 0 {
		return base + r
	}
	negNormEnd := g.negNormMin - base
	negZeroRank := negNormEnd + 1
	posZeroRank := negNormEnd + 2
	switch {
	case r <= negNormEnd:
		return base + r
	case r == negZeroRank:
		return g.negZero
	case r == posZeroRank:
		return g.posZero
	default:
		return base + r + 2*g.hole
	}
}

// NewFloatRangeDomain builds a dense legal-rank FloatDomain for [minVal, maxVal].
// Panics on NaN/Inf bounds, IEEE-754 total-order inversion (min > max, including
// +0.0 > -0.0), or an interval containing zero legal values (e.g. subnormal-only
// when FloatSubnormal is off).
func NewFloatRangeDomain(minVal, maxVal float64, bits uint8, flags FloatFlags) FloatDomain {
	if bits != 32 && bits != 64 {
		panic(fmt.Sprintf("invalid float bits %d", bits))
	}
	if flags&(FloatInf|FloatNaN) != 0 {
		panic("FloatRange forbids Inf/NaN flags")
	}
	if math.IsNaN(minVal) || math.IsNaN(maxVal) || math.IsInf(minVal, 0) || math.IsInf(maxVal, 0) {
		panic("FloatRange bounds must be finite")
	}
	if bits == 32 {
		minVal = float64(float32(minVal))
		maxVal = float64(float32(maxVal))
		if math.IsInf(minVal, 0) || math.IsInf(maxVal, 0) {
			panic("FloatRange float32 bounds overflowed to Inf")
		}
	}
	minK := rawKey(minVal, bits)
	maxK := rawKey(maxVal, bits)
	if minK > maxK {
		panic("FloatRange inverted bounds in IEEE-754 total order")
	}
	g := geomOf(bits)
	d := FloatDomain{Bits: bits, Flags: flags}

	// Clamp minK upward to smallest legal key >= minK, and maxK downward to largest legal key <= maxK.
	if flags&FloatSubnormal == 0 {
		if minK > g.negNormMin && minK < g.negZero {
			minK = g.negZero
		} else if minK > g.posZero && minK < g.posNormMin {
			minK = g.posNormMin
		}
		if maxK > g.negNormMin && maxK < g.negZero {
			maxK = g.negNormMin
		} else if maxK > g.posZero && maxK < g.posNormMin {
			maxK = g.posZero
		}
	}
	if minK > maxK {
		panic("FloatRange contains zero legal values under active flags")
	}
	minR, ok1 := d.rawToDense(minK)
	maxR, ok2 := d.rawToDense(maxK)
	if !ok1 || !ok2 || minR > maxR {
		panic("FloatRange rank conversion invariant violated")
	}
	d.MinRank = minR
	d.MaxRank = maxR
	return d
}

// NewFloatUnboundedDomain builds the full dense domain for Float[F](opts...).
func NewFloatUnboundedDomain(bits uint8, flags FloatFlags) FloatDomain {
	if bits != 32 && bits != 64 {
		panic(fmt.Sprintf("invalid float bits %d", bits))
	}
	g := geomOf(bits)
	d := FloatDomain{Bits: bits, Flags: flags}
	topKey := g.posMax
	if flags&FloatInf != 0 {
		topKey = g.posInf
	}
	maxR, ok := d.rawToDense(topKey)
	if !ok {
		panic("FloatUnboundedDomain invariant violated")
	}
	d.MinRank = 0
	d.MaxRank = maxR
	if flags&FloatNaN != 0 {
		d.HasNaN = true
		d.NaNRank = maxR + 1
		d.MaxRank = d.NaNRank
	}
	return d
}

// Count returns the exact number of legal values in the domain.
func (d FloatDomain) Count() uint64 {
	return d.MaxRank - d.MinRank + 1
}

// RankToFloat converts a dense legal rank in [MinRank, MaxRank] back to float64.
func (d FloatDomain) RankToFloat(r uint64) float64 {
	if r < d.MinRank || r > d.MaxRank {
		panic("rank out of FloatDomain range")
	}
	if d.HasNaN && r == d.NaNRank {
		return math.NaN()
	}
	return fromRawKey(d.denseToRaw(r), d.Bits)
}

// FloatToRank maps a legal float to its dense rank in [MinRank, MaxRank].
func (d FloatDomain) FloatToRank(v float64) (uint64, bool) {
	if math.IsNaN(v) {
		if d.HasNaN {
			return d.NaNRank, true
		}
		return 0, false
	}
	r, ok := d.rawToDense(rawKey(v, d.Bits))
	if !ok || r < d.MinRank || r > d.MaxRank {
		return 0, false
	}
	return r, true
}

// ShrinkTargetRank returns clampRank(rank(+0.0), MinRank, MaxRank).
func (d FloatDomain) ShrinkTargetRank() uint64 {
	g := geomOf(d.Bits)
	posZeroR, _ := d.rawToDense(g.posZero)
	if posZeroR < d.MinRank {
		return d.MinRank
	}
	if posZeroR > d.MaxRank {
		return d.MaxRank
	}
	return posZeroR
}

// --- 2. Disjoint Exhausted Intervals (O(log m) collision-free stepping) ---

type u64Interval struct {
	lo, hi uint64 // inclusive
}

// IntervalSet tracks exhausted disjoint inclusive [lo, hi] ranges in [domLo, domHi].
type IntervalSet struct {
	spans []u64Interval
}

func (s *IntervalSet) Contains(x uint64) bool {
	i, found := slices.BinarySearchFunc(s.spans, x, func(iv u64Interval, target uint64) int {
		if target < iv.lo {
			return 1
		}
		if target > iv.hi {
			return -1
		}
		return 0
	})
	_ = i
	return found
}

// Add inserts single value x into the interval set, merging adjacent spans.
func (s *IntervalSet) Add(x uint64) {
	n := len(s.spans)
	i, _ := slices.BinarySearchFunc(s.spans, x, func(iv u64Interval, target uint64) int {
		if target < iv.lo {
			return 1
		}
		if target > iv.hi {
			return -1
		}
		return 0
	})
	if i < n && x >= s.spans[i].lo && x <= s.spans[i].hi {
		return
	}
	mergePrev := i > 0 && s.spans[i-1].hi < math.MaxUint64 && s.spans[i-1].hi+1 == x
	mergeNext := i < n && s.spans[i].lo > 0 && x+1 == s.spans[i].lo
	switch {
	case mergePrev && mergeNext:
		s.spans[i-1].hi = s.spans[i].hi
		s.spans = slices.Delete(s.spans, i, i+1)
	case mergePrev:
		s.spans[i-1].hi = x
	case mergeNext:
		s.spans[i].lo = x
	default:
		s.spans = slices.Insert(s.spans, i, u64Interval{lo: x, hi: x})
	}
}

// Full reports whether the entire [domLo, domHi] interval is exhausted.
func (s *IntervalSet) Full(domLo, domHi uint64) bool {
	return len(s.spans) == 1 && s.spans[0].lo <= domLo && s.spans[0].hi >= domHi
}

// NearestUnexhausted returns x if unexhausted, else the nearest unexhausted
// value in [domLo, domHi] (O(log m)), or (0, false) if fully exhausted.
func (s *IntervalSet) NearestUnexhausted(x, domLo, domHi uint64) (uint64, bool) {
	if s.Full(domLo, domHi) {
		return 0, false
	}
	i, found := slices.BinarySearchFunc(s.spans, x, func(iv u64Interval, target uint64) int {
		if target < iv.lo {
			return 1
		}
		if target > iv.hi {
			return -1
		}
		return 0
	})
	if !found {
		return x, true
	}
	iv := s.spans[i]
	// Prefer stepping right if within domHi, else left within domLo.
	if iv.hi < domHi {
		return iv.hi + 1, true
	}
	if iv.lo > domLo {
		return iv.lo - 1, true
	}
	return 0, false
}

// --- 3. True Edge-Compressed Patricia ChoiceTree (Arena + Small-Edge Slice + 8B Key) ---

// ChoiceKey uniquely identifies one choice edge in ChoiceTree (compact 8 bytes).
// For >256B non-enumerable Bytes/Runes, SHA-256 digests are interned in a lazy
// side table on Tree, keeping ChoiceKey and all trie edges pointer-free & compact.
type ChoiceKey uint64

// SafeCard computes exact cardinality of [lo, hi] guarding MaxUint64 overflow.
func SafeCard(lo, hi uint64) (uint64, bool) {
	if hi < lo {
		return 0, true
	}
	diff := hi - lo
	if diff == math.MaxUint64 {
		return 0, false
	}
	return diff + 1, true
}

const (
	noNode       uint32 = math.MaxUint32
	smallEdgeCap        = 8
)

type childEdge struct {
	key   ChoiceKey
	child uint32
}

// prefixStep records one compressed choice along a node's incoming edge.
// Pure value type (zero pointers) stored in Tree.prefixSlab.
type prefixStep struct {
	key       ChoiceKey
	domLo     uint64
	domHi     uint64
	zeroOff   uint32 // offset into Tree.zeroSlab for zero-weight arms (if any)
	zeroLen   uint32
	finite    bool
	isHash    bool
	singleton bool // true iff cardinality of positive-weight legal values == 1
}

type trieNode struct {
	// True Patricia edge compression: every node (both leaf and internal!)
	// carries a compressed incoming prefix tree.prefixSlab[prefixOff:prefixOff+prefixLen].
	//   - If isLeaf: branchExh == true (leaf terminates after prefix).
	//   - If !isLeaf: node branches after prefix with fanout >= 2 (Guarantee: InternalNodes() <= N-1!).
	//   - `exhausted` == branchExh && allSingletons(prefix).
	isLeaf    bool
	branchExh bool
	exhausted bool
	finite    bool
	isHash    bool

	prefixOff uint32
	prefixLen uint32

	// Branch metadata (valid when !isLeaf):
	domLo, domHi  uint64
	smallEdges    []childEdge
	bigEdges      map[ChoiceKey]uint32
	exhaustedInts IntervalSet // overflow-safe across full [0, math.MaxUint64] when finite && !isHash
	exhaustedCnt  uint64      // incremented for EVERY exhausted child (finite or non-finite!)
}

func (n *trieNode) getChild(k ChoiceKey) uint32 {
	if n.bigEdges != nil {
		if id, ok := n.bigEdges[k]; ok {
			return id
		}
		return noNode
	}
	for _, e := range n.smallEdges {
		if e.key == k {
			return e.child
		}
	}
	return noNode
}

func (n *trieNode) setChild(k ChoiceKey, child uint32) {
	if n.bigEdges != nil {
		n.bigEdges[k] = child
		return
	}
	for i := range n.smallEdges {
		if n.smallEdges[i].key == k {
			n.smallEdges[i].child = child
			return
		}
	}
	if len(n.smallEdges) < smallEdgeCap {
		n.smallEdges = append(n.smallEdges, childEdge{key: k, child: child})
		return
	}
	m := make(map[ChoiceKey]uint32, smallEdgeCap*2)
	for _, e := range n.smallEdges {
		m[e.key] = e.child
	}
	m[k] = child
	n.smallEdges = nil
	n.bigEdges = m
}

func allSingletons(ts []prefixStep) bool {
	for _, s := range ts {
		if !s.singleton {
			return false
		}
	}
	return true
}

// Tree is the unified true Patricia ChoiceTree prefix trie backed by flat arenas.
type Tree struct {
	nodes         []trieNode
	prefixSlab    []prefixStep
	zeroSlab      []uint64
	root          uint32
	internalNodes int
	hashIntern    map[[32]byte]ChoiceKey // lazy; allocated only for >256B hashed bytes
	cursor        WalkCursor             // reused across trials to avoid per-trial allocs
}

// NewTree creates an empty ChoiceTree.
func NewTree() *Tree {
	return &Tree{root: noNode}
}

func (t *Tree) allocNode(nd trieNode) uint32 {
	id := uint32(len(t.nodes))
	t.nodes = append(t.nodes, nd)
	return id
}

func (t *Tree) internBytes(b []byte) ChoiceKey {
	h := sha256.Sum256(b)
	if t.hashIntern == nil {
		t.hashIntern = make(map[[32]byte]ChoiceKey, 8)
	}
	if id, ok := t.hashIntern[h]; ok {
		return id
	}
	id := ChoiceKey(len(t.hashIntern) + 1)
	t.hashIntern[h] = id
	return id
}

func (t *Tree) nodePrefix(nd *trieNode) []prefixStep {
	if nd.prefixLen == 0 {
		return nil
	}
	return t.prefixSlab[nd.prefixOff : nd.prefixOff+nd.prefixLen]
}

func (t *Tree) recomputeExhausted(nodeID uint32) {
	nd := &t.nodes[nodeID]
	nd.exhausted = nd.branchExh && allSingletons(t.nodePrefix(nd))
}

// Exhausted reports whether the entire choice space has been proved exhausted.
func (t *Tree) Exhausted() bool {
	return t.root != noNode && t.nodes[t.root].exhausted
}

// InternalNodes returns the count of non-leaf branching nodes (strict invariant: <= N-1).
func (t *Tree) InternalNodes() int {
	return t.internalNodes
}

// Mark snapshots the WalkCursor position before entering a Filter / UniqueSlice /
// MapOf local retry span so rejected attempts can be rewound cleanly.
type Mark struct {
	pathLen   int
	zeroLen   int
	nodeDepth int
}

// WalkCursor tracks the current position in ChoiceTree during a single trial.
type WalkCursor struct {
	tree      *Tree
	rng       *rand.Rand
	trialIdx  int
	boundCap  int
	mustExh   bool
	nodeDepth int

	path        []prefixStep
	zeroScratch []uint64 // per-trial scratch for zero-weight arms; copied to Tree.zeroSlab only on commit
	cur         uint32
	prefIdx     uint32 // offset into cur's compressed prefix
	diverged    bool
}

// StartTrial begins a new walk through ChoiceTree reusing the internal cursor buffer.
func (t *Tree) StartTrial(rng *rand.Rand, trialIdx, boundCap int, mustExh bool) *WalkCursor {
	w := &t.cursor
	w.tree = t
	w.rng = rng
	w.trialIdx = trialIdx
	w.boundCap = boundCap
	w.mustExh = mustExh
	w.nodeDepth = 0
	w.path = w.path[:0]
	w.zeroScratch = w.zeroScratch[:0]
	w.cur = t.root
	w.prefIdx = 0
	w.diverged = false
	return w
}

// Mark saves the cursor position prior to a local retry attempt.
func (w *WalkCursor) Mark() Mark {
	return Mark{pathLen: len(w.path), zeroLen: len(w.zeroScratch), nodeDepth: w.nodeDepth}
}

// RewindReject commits the rejected attempt's leaf path into ChoiceTree, rewinds
// the cursor back to mark m, and reports whether the local subtree rooted at m
// is now completely exhausted (allowing the retry loop to stop immediately).
func (w *WalkCursor) RewindReject(m Mark) (localExhausted bool) {
	if len(w.path) > m.pathLen {
		w.tree.commitPath(w.path, w.zeroScratch)
	}
	w.path = w.path[:m.pathLen]
	w.zeroScratch = w.zeroScratch[:m.zeroLen]
	w.nodeDepth = m.nodeDepth
	w.resyncFromRoot()
	return w.isCurrentSubtreeExhausted()
}

// Abort discards the cursor without marking the current prefix exhausted (used
// when a retry cap fires before the local subtree exhausts, preserving unexplored
// sibling branches under the parent prefix).
func (w *WalkCursor) Abort() {
	w.path = w.path[:0]
	w.zeroScratch = w.zeroScratch[:0]
	w.diverged = true
}

func (w *WalkCursor) resyncFromRoot() {
	w.cur = w.tree.root
	w.prefIdx = 0
	w.diverged = w.cur == noNode
	if w.diverged {
		return
	}
	for _, step := range w.path {
		nd := &w.tree.nodes[w.cur]
		if w.prefIdx < nd.prefixLen {
			if w.tree.prefixSlab[nd.prefixOff+w.prefIdx].key == step.key {
				w.prefIdx++
				continue
			}
			w.diverged = true
			return
		}
		if nd.isLeaf {
			w.diverged = true
			return
		}
		next := nd.getChild(step.key)
		if next == noNode {
			w.diverged = true
			return
		}
		w.cur = next
		w.prefIdx = 0
	}
}

func (w *WalkCursor) isCurrentSubtreeExhausted() bool {
	if w.diverged || w.cur == noNode {
		return false
	}
	nd := &w.tree.nodes[w.cur]
	if !nd.branchExh {
		return false
	}
	if w.prefIdx < nd.prefixLen {
		return allSingletons(w.tree.prefixSlab[nd.prefixOff+w.prefIdx : nd.prefixOff+nd.prefixLen])
	}
	return true
}

// ChooseU64 draws an unexhausted value in [domLo, domHi] using optional
// weights (if nil, uniform/boundary-biased), boundary list, and finite flag.
func (w *WalkCursor) ChooseU64(domLo, domHi uint64, finite bool, weights []uint32, boundaries []uint64) (uint64, bool) {
	if domHi < domLo {
		return 0, false
	}
	w.nodeDepth++

	var existingBranch *trieNode
	hasBlockedSingle := false
	var blockedSingle ChoiceKey
	var blockedSuffixExh bool

	if !w.diverged && w.cur != noNode {
		nd := &w.tree.nodes[w.cur]
		if w.prefIdx < nd.prefixLen {
			hasBlockedSingle = true
			blockedSingle = w.tree.prefixSlab[nd.prefixOff+w.prefIdx].key
			blockedSuffixExh = nd.branchExh && allSingletons(w.tree.prefixSlab[nd.prefixOff+w.prefIdx+1:nd.prefixOff+nd.prefixLen])
		} else if !nd.isLeaf {
			existingBranch = nd
		}
	}

	isExh := func(v uint64) bool {
		k := ChoiceKey(v)
		if hasBlockedSingle {
			return blockedSingle == k && blockedSuffixExh
		}
		if existingBranch != nil {
			if chID := existingBranch.getChild(k); chID != noNode && w.tree.nodes[chID].exhausted {
				return true
			}
		}
		return false
	}

	var chosen uint64
	picked := false

	// 1. Synchronized diagonal + off-diagonal boundary phase (AUTO mode).
	if !w.mustExh && w.trialIdx < w.boundCap && len(boundaries) > 0 {
		nb := len(boundaries)
		startIdx := w.trialIdx % nb
		if w.trialIdx >= nb {
			startIdx = (w.trialIdx + w.nodeDepth) % nb
		}
		for off := range nb {
			cand := boundaries[(startIdx+off)%nb]
			if cand >= domLo && cand <= domHi && !isExh(cand) {
				if len(weights) == 0 || weights[cand-domLo] > 0 {
					chosen = cand
					picked = true
					break
				}
			}
		}
	}

	// Count positive-weight arms (deferring zero-weight scratch append until a value
	// is actually chosen so failed/aborted/early-return walks never bloat zeroScratch).
	posArms := 0
	if len(weights) > 0 {
		for _, wt := range weights {
			if wt > 0 {
				posArms++
			}
		}
		if posArms == 0 {
			return 0, false
		}
	}

	// 2. Weighted categorical exact unexhausted sampling.
	card, cardOK := SafeCard(domLo, domHi)
	if !picked && len(weights) > 0 {
		var total uint64
		for i, wt := range weights {
			if wt == 0 {
				continue
			}
			v := domLo + uint64(i)
			if !isExh(v) {
				total += uint64(wt)
			}
		}
		if total == 0 {
			return 0, false
		}
		target := w.rng.Uint64N(total)
		var acc uint64
		for i, wt := range weights {
			if wt == 0 {
				continue
			}
			v := domLo + uint64(i)
			if isExh(v) {
				continue
			}
			acc += uint64(wt)
			if target < acc {
				chosen = v
				picked = true
				break
			}
		}
	}

	// Fast-path: when zero children at this node are exhausted yet (and no
	// blocked singleton suffix), unweighted uniform sampling is O(1).
	noExhausted := !hasBlockedSingle && (existingBranch == nil || existingBranch.exhaustedCnt == 0)
	if !picked && len(weights) == 0 && noExhausted {
		if cardOK {
			chosen = domLo + w.rng.Uint64N(card)
		} else {
			chosen = w.rng.Uint64()
		}
		picked = true
	}

	// 3. Small unweighted domain exact unexhausted sampling.
	if !picked && cardOK && card <= 256 {
		var avail uint64
		for v := domLo; ; v++ {
			if !isExh(v) {
				avail++
			}
			if v == domHi {
				break
			}
		}
		if avail == 0 {
			return 0, false
		}
		pickIdx := w.rng.Uint64N(avail)
		for v := domLo; ; v++ {
			if !isExh(v) {
				if pickIdx == 0 {
					chosen = v
					picked = true
					break
				}
				pickIdx--
			}
			if v == domHi {
				break
			}
		}
	}

	// 4. Large domain: draw randomly + O(log m) nearest-unexhausted stepping.
	if !picked {
		var cand uint64
		if cardOK {
			cand = domLo + w.rng.Uint64N(card)
		} else {
			cand = w.rng.Uint64()
		}
		if existingBranch != nil && existingBranch.finite {
			v, ok := existingBranch.exhaustedInts.NearestUnexhausted(cand, domLo, domHi)
			if !ok {
				return 0, false
			}
			chosen = v
			picked = true
		} else if !isExh(cand) {
			chosen = cand
			picked = true
		} else {
			// Step outward past exhausted keys without unsigned underflow/overflow
			// (domLo <= cand <= domHi guarantees domHi-cand and cand-domLo never underflow).
			found := false
			for step := uint64(1); step <= 1024; step++ {
				if domHi-cand >= step && !isExh(cand+step) {
					chosen = cand + step
					found = true
					break
				}
				if cand-domLo >= step && !isExh(cand-step) {
					chosen = cand - step
					found = true
					break
				}
			}
			if !found {
				return 0, false
			}
			picked = true
		}
	}

	var zeroOff, zeroLen uint32
	if finite && len(weights) > 0 && posArms < len(weights) {
		zeroOff = uint32(len(w.zeroScratch))
		for i, wt := range weights {
			if wt == 0 {
				w.zeroScratch = append(w.zeroScratch, domLo+uint64(i))
				zeroLen++
			}
		}
	}
	sing := finite && (domLo == domHi || (len(weights) > 0 && posArms == 1))
	w.advance(prefixStep{
		key:       ChoiceKey(chosen),
		domLo:     domLo,
		domHi:     domHi,
		zeroOff:   zeroOff,
		zeroLen:   zeroLen,
		finite:    finite,
		isHash:    false,
		singleton: sing,
	})
	return chosen, true
}

// ChooseBytesKey records a hashed (>256B) non-enumerable bytes choice.
func (w *WalkCursor) ChooseBytesKey(b []byte) {
	w.nodeDepth++
	w.advance(prefixStep{
		key:       w.tree.internBytes(b),
		finite:    false,
		isHash:    true,
		singleton: false,
	})
}

func (w *WalkCursor) advance(step prefixStep) {
	w.path = append(w.path, step)
	if w.diverged || w.cur == noNode {
		w.diverged = true
		return
	}
	nd := &w.tree.nodes[w.cur]
	if w.prefIdx < nd.prefixLen {
		if w.tree.prefixSlab[nd.prefixOff+w.prefIdx].key == step.key {
			w.prefIdx++
			return
		}
		w.diverged = true
		return
	}
	if nd.isLeaf {
		w.diverged = true
		return
	}
	next := nd.getChild(step.key)
	if next == noNode {
		w.diverged = true
		return
	}
	w.cur = next
	w.prefIdx = 0
}

func (t *Tree) appendPrefix(path []prefixStep, zeroScratch []uint64) (off, length uint32, allSing bool) {
	if len(path) == 0 {
		return 0, 0, true
	}
	off = uint32(len(t.prefixSlab))
	allSing = true
	for _, s := range path {
		if !s.singleton {
			allSing = false
		}
		if s.zeroLen > 0 {
			newZeroOff := uint32(len(t.zeroSlab))
			t.zeroSlab = append(t.zeroSlab, zeroScratch[s.zeroOff:s.zeroOff+s.zeroLen]...)
			s.zeroOff = newZeroOff
		}
		t.prefixSlab = append(t.prefixSlab, s)
	}
	return off, uint32(len(path)), allSing
}

// Commit marks the completed trial path as exhausted in the Patricia trie and
// propagates exhaustion bottom-up.
func (w *WalkCursor) Commit() {
	w.tree.commitPath(w.path, w.zeroScratch)
}

func (t *Tree) commitPath(path []prefixStep, zeroScratch []uint64) {
	if t.root == noNode {
		off, n, allSing := t.appendPrefix(path, zeroScratch)
		t.root = t.allocNode(trieNode{
			isLeaf:    true,
			branchExh: true,
			exhausted: allSing,
			prefixOff: off,
			prefixLen: n,
		})
		return
	}
	t.insert(t.root, path, 0, zeroScratch)
}

func (t *Tree) initBranchNode(nd *trieNode, step prefixStep, zeroSrc []uint64) {
	nd.isLeaf = false
	nd.branchExh = false
	nd.exhausted = false
	nd.finite = step.finite
	nd.isHash = step.isHash
	nd.domLo = step.domLo
	nd.domHi = step.domHi
	if step.finite && !step.isHash && step.zeroLen > 0 {
		for _, zv := range zeroSrc[step.zeroOff : step.zeroOff+step.zeroLen] {
			nd.exhaustedInts.Add(zv)
		}
	}
}

func (t *Tree) insert(nodeID uint32, path []prefixStep, idx int, zeroScratch []uint64) {
	nd := &t.nodes[nodeID]
	rem := len(path) - idx

	// Match as many steps as possible against nd's compressed incoming prefix.
	matchLen := 0
	maxMatch := min(int(nd.prefixLen), rem)
	for matchLen < maxMatch {
		if t.prefixSlab[nd.prefixOff+uint32(matchLen)].key != path[idx+matchLen].key {
			break
		}
		matchLen++
	}

	if matchLen < int(nd.prefixLen) {
		// Split nd's compressed prefix at matchLen so we NEVER create unary internal nodes!
		t.splitAtPrefix(nodeID, matchLen, path, idx+matchLen, zeroScratch)
		return
	}

	// Matched the entire compressed prefix of nd!
	idx += matchLen
	if idx == len(path) {
		t.nodes[nodeID].branchExh = true
		t.recomputeExhausted(nodeID)
		return
	}
	if t.nodes[nodeID].isLeaf {
		// Existing leaf terminated at idx while new path continues past idx.
		// Keep existing leaf's prefix on this node, convert into branch at idx.
		step := path[idx]
		oldOff, oldLen := t.nodes[nodeID].prefixOff, t.nodes[nodeID].prefixLen
		t.nodes[nodeID] = trieNode{prefixOff: oldOff, prefixLen: oldLen}
		t.initBranchNode(&t.nodes[nodeID], step, zeroScratch)
		t.internalNodes++
		// Insert new leaf under step.key.
		off, n, allSing := t.appendPrefix(path[idx+1:], zeroScratch)
		chID := t.allocNode(trieNode{
			isLeaf:    true,
			branchExh: true,
			exhausted: allSing,
			prefixOff: off,
			prefixLen: n,
		})
		t.nodes[nodeID].setChild(step.key, chID)
		if allSing {
			t.markChildExhausted(nodeID, step.key)
		}
		return
	}

	step := path[idx]
	chID := t.nodes[nodeID].getChild(step.key)
	if chID == noNode {
		off, n, allSing := t.appendPrefix(path[idx+1:], zeroScratch)
		chID = t.allocNode(trieNode{
			isLeaf:    true,
			branchExh: true,
			exhausted: allSing,
			prefixOff: off,
			prefixLen: n,
		})
		t.nodes[nodeID].setChild(step.key, chID)
		if allSing {
			t.markChildExhausted(nodeID, step.key)
		}
		return
	}
	wasExh := t.nodes[chID].exhausted
	t.insert(chID, path, idx+1, zeroScratch)
	if !wasExh && t.nodes[chID].exhausted {
		t.markChildExhausted(nodeID, step.key)
	}
}

// splitAtPrefix splits nodeID at offset matchLen inside its compressed prefix.
// The shared prefix [0:matchLen] stays on nodeID (now a branch node with fanout >= 2);
// the old node moves into a child carrying remaining prefix [matchLen+1:].
func (t *Tree) splitAtPrefix(nodeID uint32, matchLen int, path []prefixStep, idx int, zeroScratch []uint64) {
	oldNode := t.nodes[nodeID]
	branchStep := t.prefixSlab[oldNode.prefixOff+uint32(matchLen)]
	oldKey := branchStep.key

	// Move oldNode's remainder [matchLen+1:] into a new child node.
	moved := oldNode
	moved.prefixOff = oldNode.prefixOff + uint32(matchLen) + 1
	moved.prefixLen = oldNode.prefixLen - uint32(matchLen) - 1
	movedID := t.allocNode(moved)
	t.recomputeExhausted(movedID)
	movedExh := t.nodes[movedID].exhausted

	// Convert nodeID into a branch node keeping the shared prefix [0:matchLen].
	// branchStep came from t.prefixSlab, so its zeroOff/zeroLen index t.zeroSlab.
	t.nodes[nodeID] = trieNode{
		prefixOff: oldNode.prefixOff,
		prefixLen: uint32(matchLen),
	}
	t.initBranchNode(&t.nodes[nodeID], branchStep, t.zeroSlab)
	t.internalNodes++

	t.nodes[nodeID].setChild(oldKey, movedID)
	if movedExh {
		t.markChildExhausted(nodeID, oldKey)
	}

	// Insert the new diverging path (if it didn't end right at matchLen).
	if idx == len(path) {
		t.nodes[nodeID].branchExh = true
		t.recomputeExhausted(nodeID)
		return
	}
	newStep := path[idx]
	off, n, allSing := t.appendPrefix(path[idx+1:], zeroScratch)
	newChildID := t.allocNode(trieNode{
		isLeaf:    true,
		branchExh: true,
		exhausted: allSing,
		prefixOff: off,
		prefixLen: n,
	})
	t.nodes[nodeID].setChild(newStep.key, newChildID)
	if allSing {
		t.markChildExhausted(nodeID, newStep.key)
	}
}

func (t *Tree) markChildExhausted(nodeID uint32, key ChoiceKey) {
	nd := &t.nodes[nodeID]
	nd.exhaustedCnt++
	if !nd.finite || nd.isHash {
		return
	}
	v := uint64(key)
	if !nd.exhaustedInts.Contains(v) {
		nd.exhaustedInts.Add(v)
	}
	if nd.exhaustedInts.Full(nd.domLo, nd.domHi) {
		nd.branchExh = true
		t.recomputeExhausted(nodeID)
	}
}

// --- 4. Subslice via Knuth Algorithm S skip-coins (0 < rem && rem < avail) ---

// DrawSubslice draws an order-preserving combination of length [minLen, maxLen]
// using Knuth Algorithm S skip-coins strictly while 0 < rem && rem < avail.
func DrawSubslice[E any](w *WalkCursor, items []E, minLen, maxLen int) ([]E, bool) {
	n := len(items)
	if minLen < 0 || maxLen < minLen || maxLen > n {
		panic("Subslice: invalid bounds")
	}
	if n == 0 || (minLen == maxLen && (minLen == 0 || minLen == n)) {
		if minLen == 0 {
			return []E{}, true
		}
		return slices.Clone(items), true
	}
	k := minLen
	if maxLen > minLen {
		kv, ok := w.ChooseU64(uint64(minLen), uint64(maxLen), true, nil, []uint64{uint64(minLen), uint64(maxLen)})
		if !ok {
			return nil, false
		}
		k = int(kv)
	}
	out := make([]E, 0, k)
	rem := k
	for i := 0; i < n && rem > 0; i++ {
		avail := n - i
		if rem == avail {
			out = append(out, items[i:]...)
			break
		}
		// 0 < rem < avail: skip probability = (avail-rem)/avail, include = rem/avail.
		// Represent weights as [include=rem, skip=avail-rem] -> 0=include, 1=skip (shrinks 1->0!).
		choice, ok := w.ChooseU64(0, 1, true, []uint32{uint32(rem), uint32(avail - rem)}, []uint64{0, 1})
		if !ok {
			return nil, false
		}
		if choice == 0 {
			out = append(out, items[i])
			rem--
		}
	}
	return out, true
}

// --- 5. Bytes mixed-radix rank bijection for small finite byte/rune domains ---

// DrawSmallBytes draws a byte slice of length [minLen, maxLen] over alphabet
// using length node + bijective mixed-radix rank in ChoiceTree when |alphabet|^len fits uint64.
func DrawSmallBytes(w *WalkCursor, minLen, maxLen int, alphabet []byte) ([]byte, bool) {
	if len(alphabet) == 0 || minLen < 0 || maxLen < minLen {
		panic("DrawSmallBytes: invalid params")
	}
	l := minLen
	if maxLen > minLen {
		lv, ok := w.ChooseU64(uint64(minLen), uint64(maxLen), true, nil, []uint64{uint64(minLen), uint64(maxLen)})
		if !ok {
			return nil, false
		}
		l = int(lv)
	}
	if l == 0 {
		return []byte{}, true
	}
	base := uint64(len(alphabet))
	if base == 1 {
		out := make([]byte, l)
		for i := range out {
			out[i] = alphabet[0]
		}
		return out, true
	}
	// Check if base^l fits in uint64.
	total := uint64(1)
	fits := true
	for range l {
		if total > math.MaxUint64/base {
			fits = false
			break
		}
		total *= base
	}
	if fits {
		r, ok := w.ChooseU64(0, total-1, true, nil, []uint64{0, total - 1})
		if !ok {
			return nil, false
		}
		out := make([]byte, l)
		for i := l - 1; i >= 0; i-- {
			out[i] = alphabet[r%base]
			r /= base
		}
		return out, true
	}
	// Overflow: sample randomly + SHA-256 key if >256 bytes.
	out := make([]byte, l)
	for i := range out {
		out[i] = alphabet[w.rng.IntN(len(alphabet))]
	}
	w.ChooseBytesKey(out)
	return out, true
}
