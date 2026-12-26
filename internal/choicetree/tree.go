package choicetree

import (
	"crypto/sha256"
	"math"
	"math/rand/v2"
	"strings"

	"github.com/greatliontech/assay/internal/ir"
)

// RefusalError classifies deterministic ChoiceTree refusal conditions as
// constant error sentinels without package-level var declarations.
type RefusalError string

const (
	// ErrCardOverflow reports a uint64 cardinality overflow encountered under MustExhaust.
	ErrCardOverflow RefusalError = "cardinality overflows uint64 under MustExhaust"
	// ErrNonSingletonFloat reports a non-singleton Float/FloatRange draw under MustExhaust.
	ErrNonSingletonFloat RefusalError = "non-singleton float draw is forbidden under MustExhaust"
	// ErrDomainExhausted reports that no unexhausted legal choice remains at the current node.
	ErrDomainExhausted RefusalError = "choice domain exhausted"
)

// Error implements error for RefusalError sentinels.
func (e RefusalError) Error() string { return string(e) }

// ChoiceKey uniquely identifies one choice edge in ChoiceTree.
type ChoiceKey uint64

const (
	noNode             uint32 = math.MaxUint32
	smallEdgeCap              = 8
	largeChoiceMaxByte        = 256
	valueDedupRetries         = 16
)

type childEdge struct {
	key   ChoiceKey
	child uint32
}

// prefixStep records one compressed non-singleton choice along a node's incoming edge.
type prefixStep struct {
	key     ChoiceKey
	domLo   uint64
	domHi   uint64
	zeroOff uint32 // offset into Tree.zeroSlab for statically zero-weight / ineligible arms
	zeroLen uint32
	finite  bool
	isValue bool // true for non-enumerable value-set Bytes/Runes nodes
}

type trieNode struct {
	isLeaf    bool
	branchExh bool
	exhausted bool
	finite    bool
	isValue   bool

	prefixOff uint32
	prefixLen uint32

	domLo, domHi  uint64
	smallEdges    []childEdge
	bigEdges      map[ChoiceKey]uint32
	exhaustedInts IntervalSet
	hasExhausted  bool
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

type smallValueKey struct {
	kind ir.EventKind
	data string
}

// Tree is Assay's path-compressed Patricia ChoiceTree prefix trie backed by
// flat value arenas. Recording N distinct trials creates at most N - 1
// internal branching nodes regardless of draw depth.
type Tree struct {
	nodes         []trieNode
	prefixSlab    []prefixStep
	zeroSlab      []uint64
	root          uint32
	internalNodes int

	// Lazy intern tables for non-enumerable Bytes/Runes value-set deduplication.
	// <= 256B values key exactly; > 256B values key by domain-separated SHA-256
	// digest so memory stays bounded without false merges across leaf splits.
	nextValueKey ChoiceKey
	smallIntern  map[smallValueKey]ChoiceKey
	hashIntern   map[[sha256.Size]byte]ChoiceKey

	cursor WalkCursor
}

// NewTree constructs an empty ChoiceTree.
func NewTree() *Tree {
	return &Tree{root: noNode}
}

func (t *Tree) allocNode(nd trieNode) uint32 {
	id := uint32(len(t.nodes))
	t.nodes = append(t.nodes, nd)
	return id
}

func (t *Tree) internValue(kind ir.EventKind, payload []byte) ChoiceKey {
	if len(payload) > largeChoiceMaxByte {
		digest := ir.ChoiceDigest(kind, payload)
		if t.hashIntern == nil {
			t.hashIntern = make(map[[sha256.Size]byte]ChoiceKey, 8)
		}
		if id, ok := t.hashIntern[digest]; ok {
			return id
		}
		t.nextValueKey++
		id := t.nextValueKey
		t.hashIntern[digest] = id
		return id
	}
	k := smallValueKey{kind: kind, data: string(payload)}
	if t.smallIntern == nil {
		t.smallIntern = make(map[smallValueKey]ChoiceKey, 8)
	}
	if id, ok := t.smallIntern[k]; ok {
		return id
	}
	t.nextValueKey++
	id := t.nextValueKey
	t.smallIntern[k] = id
	return id
}

// DigestKeys returns the number of distinct >256B SHA-256 digest keys interned
// in t (for memory-bounding telemetry and tests).
func (t *Tree) DigestKeys() int {
	return len(t.hashIntern)
}

func (t *Tree) recomputeExhausted(nodeID uint32) {
	nd := &t.nodes[nodeID]
	nd.exhausted = nd.branchExh && nd.prefixLen == 0
}

// Exhausted reports whether the entire choice space tracked by t is exhausted.
func (t *Tree) Exhausted() bool {
	return t.root != noNode && t.nodes[t.root].exhausted
}

// InternalNodes returns the count of non-leaf branching nodes (always <= N - 1
// for N distinct committed trials).
func (t *Tree) InternalNodes() int {
	return t.internalNodes
}

// Mark snapshots the WalkCursor state before a Filter, UniqueSlice, or MapOf
// local retry attempt so rejected attempts can be rewound cleanly.
type Mark struct {
	pathLen   int
	zeroLen   int
	nodeDepth int
}

// WalkCursor tracks one trial's walk through Tree.
type WalkCursor struct {
	tree      *Tree
	rng       *rand.Rand
	trialIdx  int
	boundCap  int
	mustExh   bool
	nodeDepth int

	path        []prefixStep
	zeroScratch []uint64
	boundBuf    [20]uint64
	cur         uint32
	prefIdx     uint32
	diverged    bool
	aborted     bool
}

func (w *WalkCursor) inBoundaryPhase() bool {
	return !w.mustExh && w.trialIdx >= 0 && w.trialIdx < w.boundCap
}

// boundaryStartIdx implements REQ-eng-boundary-phase's synchronized diagonal
// index on early trials (trialIdx < nb) and off-diagonal index thereafter.
func boundaryStartIdx(trialIdx, nodeDepth, nb int) int {
	if trialIdx < nb {
		return trialIdx % nb
	}
	return (trialIdx + nodeDepth) % nb
}

// StartTrial initializes and returns the reusable trial WalkCursor on t.
// boundCap bounds the synchronized diagonal boundary phase in AUTO mode
// (typically checks / 4; ignored when mustExh is true).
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
	w.aborted = false
	return w
}

// Mark snapshots the cursor position prior to a local retry span.
func (w *WalkCursor) Mark() Mark {
	return Mark{
		pathLen:   len(w.path),
		zeroLen:   len(w.zeroScratch),
		nodeDepth: w.nodeDepth,
	}
}

// RewindReject commits the rejected attempt's path into Tree, rewinds the
// cursor back to m, and reports whether the local subtree rooted at m is now
// completely exhausted (including 0-choice singleton rejections at m).
func (w *WalkCursor) RewindReject(m Mark) (localExhausted bool) {
	w.tree.commitPath(w.path, w.zeroScratch)
	w.path = w.path[:m.pathLen]
	w.zeroScratch = w.zeroScratch[:m.zeroLen]
	w.nodeDepth = m.nodeDepth
	w.resyncFromRoot()
	return w.isCurrentSubtreeExhausted()
}

// Abort abandons the trial walk without marking the current parent prefix
// exhausted (used when a Filter/uniqueness retry cap fires before local
// subtree exhaustion so unexplored branches remain reachable). Subsequent
// Commit calls on an aborted cursor are no-ops.
func (w *WalkCursor) Abort() {
	w.path = w.path[:0]
	w.zeroScratch = w.zeroScratch[:0]
	w.diverged = true
	w.aborted = true
}

// Commit marks the completed trial path as exhausted in Tree and propagates
// exhaustion bottom-up. Calling Commit after Abort is a no-op.
func (w *WalkCursor) Commit() {
	if w.aborted {
		return
	}
	w.tree.commitPath(w.path, w.zeroScratch)
}

// resyncFromRoot repositions the cursor to the exact committed prefix w.path
// immediately following RewindReject's commitPath call.
func (w *WalkCursor) resyncFromRoot() {
	w.cur = w.tree.root
	w.prefIdx = 0
	w.diverged = false
	for _, step := range w.path {
		nd := &w.tree.nodes[w.cur]
		if w.prefIdx < nd.prefixLen {
			w.prefIdx++
			continue
		}
		w.cur = nd.getChild(step.key)
		w.prefIdx = 0
	}
}

func (w *WalkCursor) isCurrentSubtreeExhausted() bool {
	nd := &w.tree.nodes[w.cur]
	return nd.branchExh && w.prefIdx == nd.prefixLen
}

func (w *WalkCursor) nodeState() (existingBranch *trieNode, hasBlockedSingle bool, blockedSingle ChoiceKey, blockedSuffixExh bool) {
	if w.diverged || w.cur == noNode {
		return nil, false, 0, false
	}
	nd := &w.tree.nodes[w.cur]
	if w.prefIdx < nd.prefixLen {
		return nil, true, w.tree.prefixSlab[nd.prefixOff+w.prefIdx].key, nd.branchExh && w.prefIdx+1 == nd.prefixLen
	}
	if !nd.isLeaf {
		return nd, false, 0, false
	}
	return nil, false, 0, false
}

func (w *WalkCursor) isKeyExhausted(k ChoiceKey) bool {
	existingBranch, hasBlockedSingle, blockedSingle, blockedSuffixExh := w.nodeState()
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

// ChooseBool draws a boolean with probability p of true (p in [0, 1]).
// Deterministic endpoints p == 0 and p == 1 emit zero ChoiceTree steps.
func (w *WalkCursor) ChooseBool(p float64) (bool, error) {
	if p <= 0 {
		return false, nil
	}
	if p >= 1 {
		return true, nil
	}
	w.nodeDepth++
	exh0 := w.isKeyExhausted(0)
	exh1 := w.isKeyExhausted(1)
	if exh0 && exh1 {
		return false, ErrDomainExhausted
	}
	var chosen uint64
	switch {
	case exh0:
		chosen = 1
	case exh1:
		chosen = 0
	case w.inBoundaryPhase():
		chosen = uint64(boundaryStartIdx(w.trialIdx, w.nodeDepth, 2))
	default:
		if w.rng.Float64() < p {
			chosen = 1
		}
	}
	w.advance(prefixStep{
		key:    ChoiceKey(chosen),
		domLo:  0,
		domHi:  1,
		finite: true,
	})
	return chosen == 1, nil
}

// ChooseChoice selects a categorical arm index in [0, len(baseWeights)) using
// baseWeights for legal domain & exhaustion accounting and optional swarmEnabled
// (nil when inactive) strictly as a per-trial AUTO-mode sampling bias.
//
// Statically zero-weight arms (baseWeights[i] == 0) are pre-accounted so they
// never block exhaustion; Swarm-disabled arms are never marked exhausted and
// automatically serve as fallback if all Swarm-enabled arms at this node are
// already exhausted. Single positive-weight domains emit zero ChoiceTree steps.
func (w *WalkCursor) ChooseChoice(baseWeights []uint32, swarmEnabled []bool) (uint64, error) {
	posArms := 0
	onlyIdx := uint64(0)
	for i, wt := range baseWeights {
		if wt > 0 {
			posArms++
			onlyIdx = uint64(i)
		}
	}
	if posArms == 0 {
		return 0, ErrDomainExhausted
	}
	if posArms == 1 {
		return onlyIdx, nil
	}
	w.nodeDepth++
	domHi := uint64(len(baseWeights) - 1)

	pickWeighted := func(applySwarm bool) (uint64, bool) {
		var total uint64
		for i, wt := range baseWeights {
			if wt == 0 {
				continue
			}
			if applySwarm && !swarmEnabled[i] {
				continue
			}
			if !w.isKeyExhausted(ChoiceKey(i)) {
				total += uint64(wt)
			}
		}
		if total == 0 {
			return 0, false
		}
		target := w.rng.Uint64N(total)
		var acc, picked uint64
		for i, wt := range baseWeights {
			if wt == 0 || (applySwarm && !swarmEnabled[i]) || w.isKeyExhausted(ChoiceKey(i)) {
				continue
			}
			acc += uint64(wt)
			if target < acc {
				picked = uint64(i)
				break
			}
		}
		return picked, true
	}

	var chosen uint64
	picked := false

	// Synchronized diagonal boundary phase across positive-weight (and Swarm-allowed) arms.
	useSwarm := !w.mustExh && len(swarmEnabled) == len(baseWeights)
	if w.inBoundaryPhase() {
		// Build candidate boundary list of positive-weight arms respecting Swarm first,
		// falling back to all positive-weight arms if all Swarm-enabled arms are exhausted.
		tryBounds := func(applySwarm bool) (uint64, bool) {
			arms := w.boundBuf[:0]
			for i, wt := range baseWeights {
				if wt > 0 && (!applySwarm || swarmEnabled[i]) {
					arms = append(arms, uint64(i))
				}
			}
			if len(arms) == 0 {
				return 0, false
			}
			nb := len(arms)
			startIdx := boundaryStartIdx(w.trialIdx, w.nodeDepth, nb)
			for off := range nb {
				cand := arms[(startIdx+off)%nb]
				if !w.isKeyExhausted(ChoiceKey(cand)) {
					return cand, true
				}
			}
			return 0, false
		}
		if useSwarm {
			chosen, picked = tryBounds(true)
		}
		if !picked {
			chosen, picked = tryBounds(false)
		}
	}

	if !picked && useSwarm {
		chosen, picked = pickWeighted(true)
	}
	if !picked {
		chosen, picked = pickWeighted(false)
	}
	if !picked {
		return 0, ErrDomainExhausted
	}

	// Pre-account statically zero-weight arms ONLY (never Swarm-disabled arms).
	var zeroOff, zeroLen uint32
	if posArms < len(baseWeights) {
		zeroOff = uint32(len(w.zeroScratch))
		for i, wt := range baseWeights {
			if wt == 0 {
				w.zeroScratch = append(w.zeroScratch, uint64(i))
				zeroLen++
			}
		}
	}
	w.advance(prefixStep{
		key:     ChoiceKey(chosen),
		domLo:   0,
		domHi:   domHi,
		zeroOff: zeroOff,
		zeroLen: zeroLen,
		finite:  true,
	})
	return chosen, nil
}

// ChooseU64 draws an unexhausted uint64 in inclusive [domLo, domHi].
// If sampleFn is nil, sampling is uniform; otherwise sampleFn proposes biased
// candidates in [domLo, domHi] stepped collision-free via IntervalSet.
// Singleton ranges (domLo == domHi) emit zero ChoiceTree steps.
func (w *WalkCursor) ChooseU64(domLo, domHi uint64, sampleFn func(*rand.Rand) uint64, boundaries []uint64) (uint64, error) {
	if domHi < domLo {
		return 0, ErrDomainExhausted
	}
	if domLo == domHi {
		return domLo, nil
	}
	card, finite := ir.UintCard(domLo, domHi)
	if w.mustExh && !finite {
		return 0, ErrCardOverflow
	}
	w.nodeDepth++

	existingBranch, hasBlockedSingle, blockedSingle, blockedSuffixExh := w.nodeState()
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

	// 1. Synchronized diagonal + off-diagonal boundary phase in AUTO mode.
	if w.inBoundaryPhase() && len(boundaries) > 0 {
		nb := len(boundaries)
		startIdx := boundaryStartIdx(w.trialIdx, w.nodeDepth, nb)
		for off := range nb {
			cand := boundaries[(startIdx+off)%nb]
			if cand >= domLo && cand <= domHi && !isExh(cand) {
				chosen = cand
				picked = true
				break
			}
		}
	}

	// 2. Biased custom sampler (when not in MustExhaust).
	if !picked && !w.mustExh && sampleFn != nil {
		cand := sampleFn(w.rng)
		if cand < domLo {
			cand = domLo
		} else if cand > domHi {
			cand = domHi
		}
		if existingBranch != nil {
			v, ok := existingBranch.exhaustedInts.NearestUnexhausted(cand, domLo, domHi)
			if !ok {
				return 0, ErrDomainExhausted
			}
			chosen = v
			picked = true
		} else {
			chosen = stepAroundSingle(cand, domLo, domHi, isExh)
			picked = true
		}
	}

	// 3. Fast-path uniform when no child at this node is exhausted yet.
	noExhausted := !hasBlockedSingle && (existingBranch == nil || !existingBranch.hasExhausted)
	if !picked && noExhausted {
		chosen = SampleUniformU64(w.rng, domLo, domHi)
		picked = true
	}

	// 4. Small finite domain: exact uniform over remaining unexhausted values.
	if !picked && finite && card <= 256 {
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
			return 0, ErrDomainExhausted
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
		}
	}

	// 5. Large domain (including full 2^64 [0, MaxUint64]): random + O(log m) stepping.
	if !picked {
		cand := SampleUniformU64(w.rng, domLo, domHi)
		if existingBranch != nil {
			v, ok := existingBranch.exhaustedInts.NearestUnexhausted(cand, domLo, domHi)
			if !ok {
				return 0, ErrDomainExhausted
			}
			chosen = v
		} else {
			chosen = stepAroundSingle(cand, domLo, domHi, isExh)
		}
	}

	w.advance(prefixStep{
		key:    ChoiceKey(chosen),
		domLo:  domLo,
		domHi:  domHi,
		finite: finite,
	})
	return chosen, nil
}

// stepAroundSingle returns cand if unexhausted, else the guaranteed-free
// adjacent neighbor in [domLo, domHi] when at most one value is blocked.
func stepAroundSingle(cand, domLo, domHi uint64, isExh func(uint64) bool) uint64 {
	if !isExh(cand) {
		return cand
	}
	if cand < domHi {
		return cand + 1
	}
	return cand - 1
}

// ChooseInt draws an unexhausted signed int64 in [minV, maxV].
func (w *WalkCursor) ChooseInt(minV, maxV, target int64, dist NumDist) (int64, error) {
	if maxV < minV {
		return 0, ErrDomainExhausted
	}
	if minV == maxV {
		return minV, nil
	}
	lo := int64ToU64(minV)
	hi := int64ToU64(maxV)
	var sampleFn func(*rand.Rand) uint64
	var bounds []uint64
	if dist == DistBiased {
		tU := int64ToU64(target)
		sampleFn = func(r *rand.Rand) uint64 { return SampleBiasedU64(r, lo, hi, tU) }
		if w.inBoundaryPhase() {
			bounds = appendIntBoundaries(w.boundBuf[:0], minV, maxV, target)
		}
	}
	u, err := w.ChooseU64(lo, hi, sampleFn, bounds)
	if err != nil {
		return 0, err
	}
	return u64ToInt64(u), nil
}

// ChooseUint draws an unexhausted unsigned uint64 in [minV, maxV].
func (w *WalkCursor) ChooseUint(minV, maxV, target uint64, dist NumDist) (uint64, error) {
	if maxV < minV {
		return 0, ErrDomainExhausted
	}
	if minV == maxV {
		return minV, nil
	}
	var sampleFn func(*rand.Rand) uint64
	var bounds []uint64
	if dist == DistBiased {
		sampleFn = func(r *rand.Rand) uint64 { return SampleBiasedU64(r, minV, maxV, target) }
		if w.inBoundaryPhase() {
			bounds = appendUintBoundaries(w.boundBuf[:0], minV, maxV, target)
		}
	}
	return w.ChooseU64(minV, maxV, sampleFn, bounds)
}

// ChooseFloatRank draws an unexhausted dense legal float rank in [minRank, maxRank].
// Under MustExhaust, any non-singleton float domain (minRank < maxRank) refuses
// immediately with ErrNonSingletonFloat; singletons return minRank with zero choices.
func (w *WalkCursor) ChooseFloatRank(bits uint8, flags ir.FloatFlags, minRank, maxRank uint64, dist NumDist) (uint64, error) {
	target, ok := ir.FloatShrinkTargetRank(bits, flags, minRank, maxRank)
	if !ok {
		return 0, ErrDomainExhausted
	}
	if minRank == maxRank {
		return minRank, nil
	}
	if w.mustExh {
		return 0, ErrNonSingletonFloat
	}
	var sampleFn func(*rand.Rand) uint64
	var bounds []uint64
	if dist == DistBiased {
		sampleFn = func(r *rand.Rand) uint64 { return SampleBiasedU64(r, minRank, maxRank, target) }
		if w.inBoundaryPhase() {
			bounds = ir.FloatBoundaryRanks(bits, flags, minRank, maxRank)
		}
	}
	return w.ChooseU64(minRank, maxRank, sampleFn, bounds)
}

// ChooseLen draws a length in [minLen, maxLen] using dist.
func (w *WalkCursor) ChooseLen(minLen, maxLen int, dist LenDist) (int, error) {
	if minLen < 0 || maxLen < minLen {
		return 0, ErrDomainExhausted
	}
	if minLen == maxLen {
		return minLen, nil
	}
	var sampleFn func(*rand.Rand) uint64
	if dist != LenUniform {
		sampleFn = func(r *rand.Rand) uint64 { return uint64(SampleLen(r, minLen, maxLen, dist)) }
	}
	var bounds []uint64
	if w.inBoundaryPhase() {
		bounds = appendLenBoundaries(w.boundBuf[:0], minLen, maxLen, dist)
	}
	u, err := w.ChooseU64(uint64(minLen), uint64(maxLen), sampleFn, bounds)
	if err != nil {
		return 0, err
	}
	return int(u), nil
}

// ChooseBytes draws a legal byte slice of length [minBytes, maxBytes] over
// alpha. Under MustExhaust, full-domain cardinality overflow is refused
// deterministically before length sampling. Whenever |alpha|^l fits in uint64,
// draws via bijective mixed-radix rank intervals; otherwise falls back to
// value-set deduplication (exact for <=256B, SHA-256 digest keyed for >256B).
func (w *WalkCursor) ChooseBytes(minBytes, maxBytes int, dist LenDist, alpha ir.ByteAlphabet) ([]byte, error) {
	if minBytes < 0 || maxBytes < minBytes || alpha.Len() == 0 {
		return nil, ErrDomainExhausted
	}
	if w.mustExh {
		if _, ok := alpha.Card(minBytes, maxBytes); !ok {
			return nil, ErrCardOverflow
		}
	}
	l, err := w.ChooseLen(minBytes, maxBytes, dist)
	if err != nil {
		return nil, err
	}
	if l == 0 {
		return []byte{}, nil
	}
	if alpha.Len() == 1 {
		out := make([]byte, l)
		tgt := alpha.Target()
		for i := range out {
			out[i] = tgt
		}
		return out, nil
	}
	if card, ok := ir.PowCard(alpha.Len(), l); ok {
		var bounds []uint64
		if w.inBoundaryPhase() {
			bounds = w.boundBuf[:0]
			bounds = appendUniqueU64(bounds, 0, 0, card-1)
			bounds = appendUniqueU64(bounds, card-1, 0, card-1)
			bounds = appendUniqueU64(bounds, 1, 0, card-1)
			bounds = appendUniqueU64(bounds, card/2, 0, card-1)
		}
		r, err := w.ChooseU64(0, card-1, nil, bounds)
		if err != nil {
			return nil, err
		}
		out, _ := alpha.DecodeBytesRank(l, r)
		return out, nil
	}
	// Non-enumerable overflow domain (AUTO mode only): synchronized boundary phase
	// stepping across [all-target, all-max] on collision, then random value-set dedup.
	w.nodeDepth++
	var chosen []byte
	var chosenKey ChoiceKey
	picked := false
	if w.inBoundaryPhase() {
		fills := [2]byte{alpha.Target(), alpha.At(alpha.Len() - 1)}
		startIdx := boundaryStartIdx(w.trialIdx, w.nodeDepth, 2)
		for off := range 2 {
			fill := fills[(startIdx+off)%2]
			buf := make([]byte, l)
			for i := range buf {
				buf[i] = fill
			}
			k := w.tree.internValue(ir.EvBytes, buf)
			if !w.isKeyExhausted(k) {
				chosen = buf
				chosenKey = k
				picked = true
				break
			}
		}
	}
	if !picked {
		for range valueDedupRetries {
			buf := make([]byte, l)
			for i := range buf {
				buf[i] = SampleByte(w.rng, alpha)
			}
			k := w.tree.internValue(ir.EvBytes, buf)
			chosen = buf
			chosenKey = k
			if !w.isKeyExhausted(k) {
				break
			}
		}
	}
	w.advance(prefixStep{
		key:     chosenKey,
		finite:  false,
		isValue: true,
	})
	return chosen, nil
}

// ChooseRunes draws a valid UTF-8 string of length [minRunes, maxRunes] runes
// over alpha with exact MustExhaust pre-check, mixed-radix rank intervals when
// |alpha|^l fits in uint64, and value-set deduplication (SHA-256 keyed >256B) on overflow.
func (w *WalkCursor) ChooseRunes(minRunes, maxRunes int, dist LenDist, alpha ir.RuneAlphabet) (string, error) {
	if minRunes < 0 || maxRunes < minRunes || alpha.Len() == 0 {
		return "", ErrDomainExhausted
	}
	if w.mustExh {
		if _, ok := alpha.Card(minRunes, maxRunes); !ok {
			return "", ErrCardOverflow
		}
	}
	l, err := w.ChooseLen(minRunes, maxRunes, dist)
	if err != nil {
		return "", err
	}
	if l == 0 {
		return "", nil
	}
	if alpha.Len() == 1 {
		var b strings.Builder
		r := alpha.Target()
		for range l {
			b.WriteRune(r)
		}
		return b.String(), nil
	}
	if card, ok := ir.PowCard(alpha.Len(), l); ok {
		base := alpha.Len()
		var bounds []uint64
		if w.inBoundaryPhase() {
			tgtIdx, _ := alpha.IndexOf(alpha.Target())
			var allTgt uint64
			for range l {
				allTgt = allTgt*base + tgtIdx
			}
			bounds = w.boundBuf[:0]
			bounds = appendUniqueU64(bounds, allTgt, 0, card-1)
			bounds = appendUniqueU64(bounds, 0, 0, card-1)
			bounds = appendUniqueU64(bounds, card-1, 0, card-1)
			bounds = appendUniqueU64(bounds, (card-1)/2, 0, card-1)
		}

		var sampleFn func(*rand.Rand) uint64
		if !w.mustExh && (alpha.Mode == ir.RuneModeUTF8 || alpha.Mode == ir.RuneModeAdversarialUTF8 || alpha.Mode == ir.RuneModeASCII) {
			sampleFn = func(r *rand.Rand) uint64 {
				var rk uint64
				for range l {
					idx, _ := alpha.IndexOf(SampleRune(r, alpha))
					rk = rk*base + idx
				}
				return rk
			}
		}
		rk, err := w.ChooseU64(0, card-1, sampleFn, bounds)
		if err != nil {
			return "", err
		}
		s, _ := alpha.DecodeRunesRank(l, rk)
		return s, nil
	}
	// Non-enumerable overflow domain (AUTO mode only): synchronized boundary phase
	// stepping across deduplicated [target, At(0), At(len-1)] on collision, then random value-set dedup.
	w.nodeDepth++
	var chosen string
	var chosenKey ChoiceKey
	picked := false
	if w.inBoundaryPhase() {
		var fills [3]rune
		nb := 0
		addFill := func(r rune) {
			for i := range nb {
				if fills[i] == r {
					return
				}
			}
			fills[nb] = r
			nb++
		}
		addFill(alpha.Target())
		addFill(alpha.At(0))
		addFill(alpha.At(alpha.Len() - 1))
		startIdx := boundaryStartIdx(w.trialIdx, w.nodeDepth, nb)
		for off := range nb {
			r := fills[(startIdx+off)%nb]
			var b strings.Builder
			b.Grow(l)
			for range l {
				b.WriteRune(r)
			}
			s := b.String()
			k := w.tree.internValue(ir.EvRunes, []byte(s))
			if !w.isKeyExhausted(k) {
				chosen = s
				chosenKey = k
				picked = true
				break
			}
		}
	}
	if !picked {
		for range valueDedupRetries {
			var b strings.Builder
			b.Grow(l)
			for range l {
				b.WriteRune(SampleRune(w.rng, alpha))
			}
			s := b.String()
			k := w.tree.internValue(ir.EvRunes, []byte(s))
			chosen = s
			chosenKey = k
			if !w.isKeyExhausted(k) {
				break
			}
		}
	}
	w.advance(prefixStep{
		key:     chosenKey,
		finite:  false,
		isValue: true,
	})
	return chosen, nil
}

// ChooseRune draws a single legal rune from alpha.
func (w *WalkCursor) ChooseRune(alpha ir.RuneAlphabet) (rune, error) {
	if alpha.Len() == 0 {
		return 0, ErrDomainExhausted
	}
	if alpha.Len() == 1 {
		return alpha.Target(), nil
	}
	hi := alpha.Len() - 1
	var bounds []uint64
	if w.inBoundaryPhase() {
		tgtIdx, _ := alpha.IndexOf(alpha.Target())
		bounds = w.boundBuf[:0]
		bounds = appendUniqueU64(bounds, tgtIdx, 0, hi)
		bounds = appendUniqueU64(bounds, 0, 0, hi)
		bounds = appendUniqueU64(bounds, hi, 0, hi)
		bounds = appendUniqueU64(bounds, hi/2, 0, hi)
	}
	var sampleFn func(*rand.Rand) uint64
	if !w.mustExh && (alpha.Mode == ir.RuneModeUTF8 || alpha.Mode == ir.RuneModeAdversarialUTF8 || alpha.Mode == ir.RuneModeASCII) {
		sampleFn = func(r *rand.Rand) uint64 {
			idx, _ := alpha.IndexOf(SampleRune(r, alpha))
			return idx
		}
	}
	idx, err := w.ChooseU64(0, hi, sampleFn, bounds)
	if err != nil {
		return 0, err
	}
	return alpha.At(idx), nil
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
	next := nd.getChild(step.key)
	if next == noNode {
		w.diverged = true
		return
	}
	w.cur = next
	w.prefIdx = 0
}

func (t *Tree) appendPrefix(path []prefixStep, zeroScratch []uint64) (off, length uint32, isEmpty bool) {
	if len(path) == 0 {
		return 0, 0, true
	}
	off = uint32(len(t.prefixSlab))
	for _, s := range path {
		if s.zeroLen > 0 {
			newZeroOff := uint32(len(t.zeroSlab))
			t.zeroSlab = append(t.zeroSlab, zeroScratch[s.zeroOff:s.zeroOff+s.zeroLen]...)
			s.zeroOff = newZeroOff
		}
		t.prefixSlab = append(t.prefixSlab, s)
	}
	return off, uint32(len(path)), false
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
	nd.finite = step.finite
	nd.isValue = step.isValue
	nd.domLo = step.domLo
	nd.domHi = step.domHi
	if step.zeroLen > 0 {
		for _, zv := range zeroSrc[step.zeroOff : step.zeroOff+step.zeroLen] {
			nd.exhaustedInts.Add(zv)
		}
	}
}

func (t *Tree) insert(nodeID uint32, path []prefixStep, idx int, zeroScratch []uint64) {
	nd := &t.nodes[nodeID]
	rem := len(path) - idx

	matchLen := 0
	maxMatch := min(int(nd.prefixLen), rem)
	for matchLen < maxMatch {
		if t.prefixSlab[nd.prefixOff+uint32(matchLen)].key != path[idx+matchLen].key {
			break
		}
		matchLen++
	}

	if matchLen < int(nd.prefixLen) {
		t.splitAtPrefix(nodeID, matchLen, path, idx+matchLen, zeroScratch)
		return
	}

	idx += matchLen
	if idx == len(path) {
		t.nodes[nodeID].branchExh = true
		t.recomputeExhausted(nodeID)
		return
	}
	if t.nodes[nodeID].isLeaf {
		step := path[idx]
		oldOff, oldLen := t.nodes[nodeID].prefixOff, t.nodes[nodeID].prefixLen
		t.nodes[nodeID] = trieNode{prefixOff: oldOff, prefixLen: oldLen}
		t.initBranchNode(&t.nodes[nodeID], step, zeroScratch)
		t.internalNodes++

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

func (t *Tree) splitAtPrefix(nodeID uint32, matchLen int, path []prefixStep, idx int, zeroScratch []uint64) {
	oldNode := t.nodes[nodeID]
	branchStep := t.prefixSlab[oldNode.prefixOff+uint32(matchLen)]
	oldKey := branchStep.key

	moved := oldNode
	moved.prefixOff = oldNode.prefixOff + uint32(matchLen) + 1
	moved.prefixLen = oldNode.prefixLen - uint32(matchLen) - 1
	movedID := t.allocNode(moved)
	t.recomputeExhausted(movedID)
	movedExh := t.nodes[movedID].exhausted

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
	nd.hasExhausted = true
	if nd.isValue {
		return
	}
	nd.exhaustedInts.Add(uint64(key))
	if nd.finite && nd.exhaustedInts.Full(nd.domLo, nd.domHi) {
		nd.branchExh = true
		t.recomputeExhausted(nodeID)
	}
}
