package choicetree

import (
	"math/rand/v2"

	"github.com/greatliontech/assay/internal/ir"
)

// HintSource supplies candidate primitive choices (typically from a mutated
// elite tape during Target-guided AUTO search) to steer WalkCursor while
// preserving ChoiceTree deduplication and exhaustion invariants.
type HintSource interface {
	HintBool() (bool, bool)
	HintChoice(weights []uint32) (uint64, bool)
	HintInt(minV, maxV int64) (int64, bool)
	HintUint(minV, maxV uint64) (uint64, bool)
	HintFloatRank(bits uint8, flags ir.FloatFlags, minRank, maxRank uint64) (uint64, bool)
	HintBytes(minBytes, maxBytes int, alpha ir.ByteAlphabet) ([]byte, bool)
	HintRunes(minRunes, maxRunes int, alpha ir.RuneAlphabet) (string, bool)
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
	tree        *Tree
	rng         *rand.Rand
	trialIdx    int
	boundCap    int
	mustExh     bool
	nodeDepth   int
	hint        HintSource
	hintEnabled bool

	path        []prefixStep
	zeroScratch []uint64
	boundBuf    [20]uint64
	cur         uint32
	prefIdx     uint32
	diverged    bool
	aborted     bool
}

// SetHint attaches h to steer subsequent AUTO-mode draws on w (or clears any
// active hint when h == nil). Hints are ignored when MustExhaust is active.
func (w *WalkCursor) SetHint(h HintSource) {
	w.hint = h
	w.hintEnabled = h != nil
}

// SetHintEnabled temporarily suspends or resumes hint consumption on w (used
// during Filter and uniqueness retry attempts after attempt 0).
func (w *WalkCursor) SetHintEnabled(enabled bool) {
	w.hintEnabled = enabled && w.hint != nil
}

func (w *WalkCursor) hasActiveHint() bool {
	return !w.mustExh && w.hintEnabled
}

func (w *WalkCursor) inBoundaryPhase() bool {
	return !w.mustExh && w.trialIdx >= 0 && w.trialIdx < w.boundCap
}

// boundaryStartIdx implements REQ-eng-boundary-phase's synchronized diagonal
// index on early trials (trialIdx < nb) and off-diagonal index thereafter,
// summing in uint64 so large trialIdx values near math.MaxInt cannot overflow.
func boundaryStartIdx(trialIdx, nodeDepth, nb int) int {
	if trialIdx < nb {
		return trialIdx
	}
	return int((uint64(trialIdx) + uint64(nodeDepth)) % uint64(nb))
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
	w.hint = nil
	w.hintEnabled = false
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
		w.stepCursor(step)
	}
}

func (w *WalkCursor) isCurrentSubtreeExhausted() bool {
	if w.diverged || w.cur == noNode {
		return false
	}
	nd := &w.tree.nodes[w.cur]
	return nd.branchExh && w.prefIdx == nd.prefixLen
}

func (w *WalkCursor) nodeState(wantValue bool) (existingBranch *trieNode, hasBlockedSingle bool, blockedSingle ChoiceKey, blockedSuffixExh bool) {
	if w.diverged || w.cur == noNode {
		return nil, false, 0, false
	}
	nd := &w.tree.nodes[w.cur]
	if w.prefIdx < nd.prefixLen {
		ps := w.tree.prefixSlab[nd.prefixOff+w.prefIdx]
		if ps.isValue != wantValue {
			return nil, false, 0, false
		}
		return nil, true, ps.key, nd.branchExh && w.prefIdx+1 == nd.prefixLen
	}
	if !nd.isLeaf && nd.isValue == wantValue {
		return nd, false, 0, false
	}
	return nil, false, 0, false
}

func (w *WalkCursor) isKeyExhausted(k ChoiceKey, wantValue bool) bool {
	existingBranch, hasBlockedSingle, blockedSingle, blockedSuffixExh := w.nodeState(wantValue)
	if hasBlockedSingle {
		return blockedSingle == k && blockedSuffixExh
	}
	if existingBranch != nil {
		if !wantValue {
			return existingBranch.exhaustedInts.Contains(uint64(k))
		}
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
	exh0 := w.isKeyExhausted(0, false)
	exh1 := w.isKeyExhausted(1, false)
	if exh0 && exh1 {
		return false, ErrDomainExhausted
	}
	var hintVal, hasHint bool
	if w.hasActiveHint() {
		hintVal, hasHint = w.hint.HintBool()
	}
	var chosen uint64
	switch {
	case exh0:
		chosen = 1
	case exh1:
		chosen = 0
	case hasHint:
		if hintVal {
			chosen = 1
		}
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
// baseWeights for legal domain & exhaustion accounting, optional swarmEnabled
// (nil when inactive) strictly as a per-trial AUTO-mode sampling bias, and
// recDepth (the 1-based SpanRecursive depth for OneOf/Weighted, or 0 for leaf
// Sample and Driver draws).
//
// Inside SpanRecursive (recDepth >= 1), the lowest-index declared positive-weight
// arm is always kept Swarm-enabled, starting at recDepth >= 4 AUTO-mode sampling
// linearly increases bias toward that arm using exact integer weights while
// keeping every positive-weight arm strictly positive (>= 1), and at maximum
// recursion depth recDepth >= 16 that arm is forced deterministically (lifting
// any Swarm mask, consuming zero hints, and emitting zero ChoiceTree steps).
// Statically zero-weight arms (baseWeights[i] == 0) are pre-accounted so they
// never block exhaustion; Swarm-disabled arms are never marked exhausted and
// automatically serve as fallback if all Swarm-enabled arms at this node are
// already exhausted. Single positive-weight domains emit zero ChoiceTree steps.
func (w *WalkCursor) ChooseChoice(baseWeights []uint32, swarmEnabled []bool, recDepth int) (uint64, error) {
	posArms := 0
	firstPos := -1
	for i, wt := range baseWeights {
		if wt > 0 {
			if firstPos < 0 {
				firstPos = i
			}
			posArms++
		}
	}
	if posArms == 0 {
		return 0, ErrDomainExhausted
	}
	if posArms == 1 || recDepth >= 16 {
		return uint64(firstPos), nil
	}
	w.nodeDepth++
	domHi := uint64(len(baseWeights) - 1)

	var chosen uint64
	picked := false
	if w.hasActiveHint() {
		if hc, ok := w.hint.HintChoice(baseWeights); ok {
			cand := min(hc, domHi)
			if cand <= uint64(firstPos) {
				cand = uint64(firstPos)
			} else {
				for baseWeights[cand] == 0 {
					cand--
				}
			}
			if !w.isKeyExhausted(ChoiceKey(cand), false) {
				chosen = cand
				picked = true
			}
		}
	}

	useSwarm := !w.mustExh && len(swarmEnabled) == len(baseWeights)
	swarmAllows := func(i int) bool {
		return swarmEnabled[i] || (recDepth >= 1 && i == firstPos)
	}
	useDepthBias := !w.mustExh && recDepth >= 4

	pickWeighted := func(applySwarm bool) (uint64, bool) {
		var firstWt, otherTotal uint64
		for i, wt := range baseWeights {
			if wt == 0 || (applySwarm && !swarmAllows(i)) || w.isKeyExhausted(ChoiceKey(i), false) {
				continue
			}
			if i == firstPos {
				firstWt = uint64(wt)
			} else {
				otherTotal += uint64(wt)
			}
		}
		effFirst := firstWt
		otherScale := uint64(1)
		if useDepthBias && firstWt > 0 {
			d := uint64(recDepth)
			effFirst = 13*firstWt + (d-3)*otherTotal
			otherScale = 16 - d
		}
		total := effFirst + otherScale*otherTotal
		if total == 0 {
			return 0, false
		}
		target := w.rng.Uint64N(total)
		var acc, pickedArm uint64
		for i, wt := range baseWeights {
			if wt == 0 || (applySwarm && !swarmAllows(i)) || w.isKeyExhausted(ChoiceKey(i), false) {
				continue
			}
			var eff uint64
			if i == firstPos {
				eff = effFirst
			} else {
				eff = otherScale * uint64(wt)
			}
			acc += eff
			if target < acc {
				pickedArm = uint64(i)
				break
			}
		}
		return pickedArm, true
	}

	// Synchronized diagonal boundary phase across positive-weight (and Swarm-allowed) arms
	// below depth 4 (at recDepth >= 4, linear termination bias takes precedence).
	if !picked && w.inBoundaryPhase() && recDepth < 4 {
		tryBounds := func(applySwarm bool) (uint64, bool) {
			arms := w.boundBuf[:0]
			for i, wt := range baseWeights {
				if wt > 0 && (!applySwarm || swarmAllows(i)) {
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
				if !w.isKeyExhausted(ChoiceKey(cand), false) {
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
	return w.chooseU64(domLo, domHi, 0, false, sampleFn, boundaries)
}

func (w *WalkCursor) chooseU64(domLo, domHi, hintVal uint64, hasHint bool, sampleFn func(*rand.Rand) uint64, boundaries []uint64) (uint64, error) {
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

	existingBranch, hasBlockedSingle, blockedSingle, blockedSuffixExh := w.nodeState(false)
	if existingBranch != nil && existingBranch.exhaustedInts.Full(domLo, domHi) {
		return 0, ErrDomainExhausted
	}
	isExh := func(v uint64) bool {
		if hasBlockedSingle {
			return blockedSingle == ChoiceKey(v) && blockedSuffixExh
		}
		if existingBranch != nil {
			return existingBranch.exhaustedInts.Contains(v)
		}
		return false
	}
	stepCandidate := func(cand uint64) uint64 {
		if cand < domLo {
			cand = domLo
		} else if cand > domHi {
			cand = domHi
		}
		if existingBranch != nil {
			v, _ := existingBranch.exhaustedInts.NearestUnexhausted(cand, domLo, domHi)
			return v
		}
		return stepAroundSingle(cand, domLo, domHi, isExh)
	}

	var chosen uint64
	picked := false

	// 0. Target HintSource candidate steering (clamped and stepped collision-free).
	if hasHint {
		chosen = stepCandidate(hintVal)
		picked = true
	}

	// 1. Synchronized diagonal + off-diagonal boundary phase in AUTO mode.
	if !picked && w.inBoundaryPhase() && len(boundaries) > 0 {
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
		chosen = stepCandidate(sampleFn(w.rng))
		picked = true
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
		chosen = stepCandidate(SampleUniformU64(w.rng, domLo, domHi))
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
	var hintU uint64
	var hasHint bool
	if w.hasActiveHint() {
		if hv, ok := w.hint.HintInt(minV, maxV); ok {
			hintU = int64ToU64(hv)
			hasHint = true
		}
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
	u, err := w.chooseU64(lo, hi, hintU, hasHint, sampleFn, bounds)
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
	var hintU uint64
	var hasHint bool
	if w.hasActiveHint() {
		hintU, hasHint = w.hint.HintUint(minV, maxV)
	}
	var sampleFn func(*rand.Rand) uint64
	var bounds []uint64
	if dist == DistBiased {
		sampleFn = func(r *rand.Rand) uint64 { return SampleBiasedU64(r, minV, maxV, target) }
		if w.inBoundaryPhase() {
			bounds = appendUintBoundaries(w.boundBuf[:0], minV, maxV, target)
		}
	}
	return w.chooseU64(minV, maxV, hintU, hasHint, sampleFn, bounds)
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
	var hintU uint64
	var hasHint bool
	if w.hasActiveHint() {
		hintU, hasHint = w.hint.HintFloatRank(bits, flags, minRank, maxRank)
	}
	var sampleFn func(*rand.Rand) uint64
	var bounds []uint64
	if dist == DistBiased {
		sampleFn = func(r *rand.Rand) uint64 { return SampleBiasedU64(r, minRank, maxRank, target) }
		if w.inBoundaryPhase() {
			bounds = ir.FloatBoundaryRanks(bits, flags, minRank, maxRank)
		}
	}
	return w.chooseU64(minRank, maxRank, hintU, hasHint, sampleFn, bounds)
}

// ChooseLen draws an external collection, subslice, or driver length in
// [minLen, maxLen] using dist (consuming HintInt when a HintSource is active
// and minLen < maxLen).
func (w *WalkCursor) ChooseLen(minLen, maxLen int, dist LenDist) (int, error) {
	if minLen < 0 || maxLen < minLen {
		return 0, ErrDomainExhausted
	}
	if minLen == maxLen {
		return minLen, nil
	}
	var hintLen int64
	var hasHint bool
	if w.hasActiveHint() {
		hintLen, hasHint = w.hint.HintInt(int64(minLen), int64(maxLen))
	}
	return w.chooseLenWithHint(minLen, maxLen, dist, hintLen, hasHint)
}

func (w *WalkCursor) chooseLenWithHint(minLen, maxLen int, dist LenDist, hintLen int64, hasHint bool) (int, error) {
	if minLen == maxLen {
		return minLen, nil
	}
	var hintU uint64
	if hasHint && hintLen > 0 {
		hintU = uint64(hintLen)
	}
	var sampleFn func(*rand.Rand) uint64
	if dist != LenUniform {
		sampleFn = func(r *rand.Rand) uint64 { return uint64(SampleLen(r, minLen, maxLen, dist)) }
	}
	var bounds []uint64
	if w.inBoundaryPhase() {
		bounds = appendLenBoundaries(w.boundBuf[:0], minLen, maxLen, dist)
	}
	u, err := w.chooseU64(uint64(minLen), uint64(maxLen), hintU, hasHint, sampleFn, bounds)
	if err != nil {
		return 0, err
	}
	return int(u), nil
}

func (w *WalkCursor) stepCursor(step prefixStep) {
	if w.diverged || w.cur == noNode {
		w.diverged = true
		return
	}
	nd := &w.tree.nodes[w.cur]
	if w.prefIdx < nd.prefixLen {
		ps := w.tree.prefixSlab[nd.prefixOff+w.prefIdx]
		if ps.isValue == step.isValue && ps.key == step.key {
			w.prefIdx++
			return
		}
		w.diverged = true
		return
	}
	if nd.isLeaf || nd.isValue != step.isValue {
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

func (w *WalkCursor) advance(step prefixStep) {
	w.path = append(w.path, step)
	w.stepCursor(step)
}
