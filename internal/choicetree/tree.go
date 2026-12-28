package choicetree

import (
	"crypto/sha256"
	"math"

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
	// Values <= 256B key exactly, and values > 256B key by domain-separated SHA-256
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
		ps := t.prefixSlab[nd.prefixOff+uint32(matchLen)]
		if ps.isValue != path[idx+matchLen].isValue || ps.key != path[idx+matchLen].key {
			break
		}
		matchLen++
	}

	if matchLen < int(nd.prefixLen) {
		if idx+matchLen < len(path) && t.prefixSlab[nd.prefixOff+uint32(matchLen)].isValue != path[idx+matchLen].isValue {
			return
		}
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
	if t.nodes[nodeID].isValue != step.isValue {
		return
	}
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
