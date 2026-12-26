package shrink

import (
	"crypto/sha256"
	"math"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/ir"
)

const (
	dedupElemWindow   = 8
	pairedDeltaWindow = 6
)

// EvalResult reports the outcome of evaluating one shrink candidate tape.
type EvalResult struct {
	// Accepted is true iff the candidate reproduced the failure with the exact
	// latched verdict identity and was not discarded.
	Accepted bool
	// Recorded holds the canonical re-recorded tape produced by adaptive replay
	// of the candidate when Accepted is true. If Recorded.Events is nil, the
	// shrinker adopts the candidate tape directly.
	Recorded Tape
}

// Config configures the deterministic fixpoint shrinker.
type Config struct {
	// Budget is the maximum number of distinct candidate evaluations permitted.
	// Zero or negative disables shrinking cleanly.
	Budget int
}

// Result reports the minimized counterexample tape and exact distinct candidate
// evaluations consumed.
type Result struct {
	Best   Tape
	Trials int
}

type shrinkState struct {
	best           Tape
	bestDigest     [sha256.Size]byte
	lastCandDigest [sha256.Size]byte
	recDiverge     uint64
	spanEnds       []int
	budget         int
	used           int
	visited        map[[sha256.Size]byte]struct{}
	eval           func(Tape) EvalResult
	improved       bool
}

// Shrink minimizes initial using a deterministic step-budget fixpoint loop
// backed by a visited-candidate SHA-256 digest cache. Duplicate candidate tapes
// never consume Budget.
func Shrink(initial Tape, cfg Config, eval func(Tape) EvalResult) Result {
	best := initial.Clone()
	if cfg.Budget <= 0 || eval == nil {
		return Result{Best: best, Trials: 0}
	}
	dig := best.Digest()
	st := &shrinkState{
		best:       best,
		bestDigest: dig,
		budget:     cfg.Budget,
		visited:    map[[sha256.Size]byte]struct{}{dig: {}},
		eval:       eval,
	}

	for st.used < st.budget {
		st.improved = false

		// 1. Structural size/depth reduction (recursive lifting, collection lengths, subslices).
		st.shrinkRecursiveLifting()
		st.shrinkCollectionLengths()
		st.shrinkSubslices()

		// 2. Permutation Lehmer-code O(log k) identity, suffix, and prefix zeroing.
		st.shrinkPermSpans()

		// 3. Coupled equal-value groups (scalars and alphabet-intersection sequences).
		st.shrinkCoupledEqual()

		// 4. Per-primitive value shrinking (zeros unconstrained elements/digits in O(N)).
		st.shrinkPrimitives()

		// 5. Post-primitive ordering & dedup normalization (collection dedup/swaps, perm swaps).
		st.shrinkCollectionOrder()
		st.shrinkPermSwaps()

		// 6. Acyclic i < j paired-delta transfers (after unconstrained scalars are zeroed).
		st.shrinkPairedDelta()

		if !st.improved {
			break
		}
	}
	return Result{
		Best:   st.best,
		Trials: st.used,
	}
}

func (s *shrinkState) tryCand(cand Tape) bool {
	return s.tryCandCheck(cand, nil)
}

// tryCandCheck evaluates cand if unseen and commits next. Because callers
// verify cand's strict monotonicity before proposing it, acceptRec is invoked
// strictly when adaptive replay diverges (recDig != dig), avoiding span-tree
// overhead on exact matches while blocking post-replay clamping/padding
// regressions.
func (s *shrinkState) tryCandCheck(cand Tape, acceptRec func(rec Tape) bool) bool {
	if s.used >= s.budget {
		return false
	}
	dig := ir.TapeDigest(cand.Events)
	if _, seen := s.visited[dig]; seen {
		return false
	}
	s.visited[dig] = struct{}{}
	s.lastCandDigest = dig
	s.used++

	res := s.eval(cand)
	if !res.Accepted {
		return false
	}
	next := cand
	if res.Recorded.Events != nil {
		next = res.Recorded.Clone()
	}
	recDig := ir.TapeDigest(next.Events)
	if recDig != dig {
		// Reject snap-back to current best OR cycles back to any earlier superseded tape.
		if _, seen := s.visited[recDig]; seen {
			return false
		}
		if acceptRec != nil && !acceptRec(next) {
			return false
		}
		s.recDiverge++
		s.spanEnds = nil
	}
	s.visited[recDig] = struct{}{}
	s.best = next
	s.bestDigest = recDig
	s.improved = true
	return true
}

// getSpanEnds returns cached matching EvPopSpan indices for s.best.Events,
// recomputing them only after a structural pass commit or adaptive-replay
// layout divergence invalidates s.spanEnds.
func (s *shrinkState) getSpanEnds() []int {
	if s.spanEnds == nil {
		s.spanEnds = closedSpanEnds(s.best.Events)
	}
	return s.spanEnds
}

// proposeScalarGroup validates that buildEv(idx) is domain-legal and strictly
// smaller under compareEvents for every member of group, then evaluates the
// joint replacement candidate through the visited-digest fixpoint gate.
func (s *shrinkState) proposeScalarGroup(group []int, kind ir.EventKind, buildEv func(idx int) (ir.Event, bool)) bool {
	if !s.allKind(group, kind) {
		return false
	}
	cand := s.best.Clone()
	for _, idx := range group {
		evCand, ok := buildEv(idx)
		if !ok || compareEvents(evCand, s.best.Events[idx], s.best.MetaAt(idx)) >= 0 {
			return false
		}
		cand.Events[idx] = evCand
	}
	return s.tryCand(cand)
}

// --- Metadata accessors with safe fallbacks when Tape.Meta is absent ---

func intDomain(t Tape, idx int) (minV, maxV, tgt int64) {
	if t.HasMeta() && t.Meta[idx].hasBounds {
		mn, mx, tg := int64(t.Meta[idx].lo), int64(t.Meta[idx].hi), int64(t.Meta[idx].target)
		if mn <= mx {
			return mn, mx, clampInt64(tg, mn, mx)
		}
	}
	return math.MinInt64, math.MaxInt64, 0
}

func uintDomain(t Tape, idx int) (minV, maxV, tgt uint64) {
	if t.HasMeta() && t.Meta[idx].hasBounds {
		m := t.Meta[idx]
		if m.lo <= m.hi {
			return m.lo, m.hi, clampUint64(m.target, m.lo, m.hi)
		}
	}
	return 0, math.MaxUint64, 0
}

func floatDomain(t Tape, idx int, bits uint8) (flags ir.FloatFlags, minR, maxR uint64) {
	if t.HasMeta() && t.Meta[idx].hasBounds {
		m := t.Meta[idx]
		if spaceMax, ok := ir.FloatMaxRank(bits, m.flags); ok && m.lo <= m.hi && m.hi <= spaceMax {
			return m.flags, m.lo, m.hi
		}
	}
	all := ir.FloatSubnormal | ir.FloatInf | ir.FloatNaN
	spaceMax, _ := ir.FloatMaxRank(bits, all)
	return all, 0, spaceMax
}

func bytesDomain(t Tape, idx int) (minLen, maxLen int, alpha ir.ByteAlphabet) {
	curLen := len(t.Events[idx].BytesVal)
	if t.HasMeta() && t.Meta[idx].hasBounds {
		m := t.Meta[idx]
		if m.byteAlpha != nil && m.byteAlpha.Len() > 0 {
			alpha = *m.byteAlpha
		} else {
			alpha = ir.FullByteAlphabet()
		}
		minL := int(m.lo)
		maxL := max(minL, max(int(m.hi), curLen))
		return minL, maxL, alpha
	}
	return 0, curLen, ir.FullByteAlphabet()
}

func runesDomain(t Tape, idx int) (minLen, maxLen int, alpha ir.RuneAlphabet) {
	curLen := utf8.RuneCountInString(t.Events[idx].StrVal)
	if t.HasMeta() && t.Meta[idx].hasBounds {
		m := t.Meta[idx]
		if m.runeAlpha != nil && m.runeAlpha.Len() > 0 {
			alpha = *m.runeAlpha
		} else {
			alpha = ir.UTF8Alphabet()
		}
		minL := int(m.lo)
		maxL := max(minL, max(int(m.hi), curLen))
		return minL, maxL, alpha
	}
	return 0, curLen, ir.UTF8Alphabet()
}

func defaultIntTarget(minV, maxV int64) int64 {
	return clampInt64(0, minV, maxV)
}

func midpointInt64(lo, hi int64) int64 {
	if hi >= lo {
		return lo + int64((uint64(hi)-uint64(lo))/2)
	}
	return lo - int64((uint64(lo)-uint64(hi))/2)
}

func midpointUint64(lo, hi uint64) uint64 {
	if hi >= lo {
		return lo + (hi-lo)/2
	}
	return hi + (lo-hi)/2
}

func absDiffU64(a, b uint64) uint64 {
	if a >= b {
		return a - b
	}
	return b - a
}

func spanBodyEnd(nd ir.SpanNode) int {
	if nd.Open {
		return nd.End
	}
	return nd.End - 1
}

// isKind reports whether idx still points to an event of kind in s.best.
func (s *shrinkState) isKind(idx int, kind ir.EventKind) bool {
	return idx < len(s.best.Events) && s.best.Events[idx].Kind == kind
}

// allKind reports whether every index in group still points to kind in s.best.
func (s *shrinkState) allKind(group []int, kind ir.EventKind) bool {
	for _, idx := range group {
		if !s.isKind(idx, kind) {
			return false
		}
	}
	return true
}

// --- Shared Canonical Search & Span Kernels ---

// shrinkSliceLen is the single canonical length-reduction kernel shared across
// SpanCollection, SpanSubslice, Bytes, Runes, and coupled sequence passes:
// direct prefix/suffix minL, O(log N) prefix binary search preserving lo, and
// Zeller ddmin chunk deletion staying at chunk = min(chunk, len-minL) and
// continuing from start without restarting prefix search or resetting chunk.
//
// Callers MUST update *seq from s.best inside trySeq on every acceptance so
// subsequent probes slice the committed normalized sequence.
func shrinkSliceLen[E any](s *shrinkState, seq *[]E, minL int, trySeq func([]E) bool) {
	if len(*seq) <= minL || s.used >= s.budget {
		return
	}
	cur := *seq
	if trySeq(cur[:minL]) {
		return
	}
	if minL > 0 && trySeq(cur[len(cur)-minL:]) {
		return
	}

	// Stage 2: O(log N) prefix binary search preserving lo across exact acceptances.
	lo, hi := minL, len(*seq)
	for lo+1 < hi && len(*seq) > minL && s.used < s.budget {
		mid := lo + (hi-lo)/2
		prevLen := len(*seq)
		if trySeq((*seq)[:mid]) {
			if s.bestDigest == s.lastCandDigest {
				hi = mid
			} else {
				if len(*seq) >= prevLen {
					return
				}
				hi = len(*seq)
				if lo >= hi {
					lo = minL
				}
			}
		} else {
			lo = mid
		}
	}

	// Stage 3: Zeller ddmin chunk deletion without restarting prefix BS or chunk size.
	chunk := max(1, (len(*seq)-minL)/2)
	for len(*seq) > minL && s.used < s.budget {
		deleted := false
		for start := 0; start < len(*seq) && len(*seq) > minL && s.used < s.budget; {
			cur := *seq
			c := min(chunk, len(cur)-minL)
			end := min(len(cur), start+c)
			sub := make([]E, 0, len(cur)-(end-start))
			sub = append(sub, cur[:start]...)
			sub = append(sub, cur[end:]...)
			prevLen := len(cur)
			if trySeq(sub) {
				deleted = true
				if len(*seq) >= prevLen {
					return
				}
				continue
			}
			start += c
		}
		if chunk > 1 {
			chunk /= 2
		} else if !deleted {
			break
		}
	}
}

func findSpanInEventsByOrd(events []ir.Event, kind ir.SpanKind, ord int) ([]ir.SpanNode, int, bool) {
	nodes, balanced := ir.BuildSpanTree(events)
	if !balanced {
		return nil, -1, false
	}
	seen := 0
	for nIdx := 1; nIdx < len(nodes); nIdx++ {
		if nodes[nIdx].Kind == kind {
			if seen == ord {
				return nodes, nIdx, true
			}
			seen++
		}
	}
	return nodes, -1, false
}

func (s *shrinkState) findSpanByOrd(kind ir.SpanKind, ord int) ([]ir.SpanNode, int, bool) {
	return findSpanInEventsByOrd(s.best.Events, kind, ord)
}

// shrinkSpanKind walks spans of kind in pre-order using a cached span tree and
// monotonic ordinal cursor. It rebuilds the span tree strictly when s.best
// changes (O(N) with 1 BuildSpanTree on any no-progress pass), staying on ord
// when shrinkOne returns true and advancing ord++ once ord finishes.
func (s *shrinkState) shrinkSpanKind(kind ir.SpanKind, shrinkOne func(nodes []ir.SpanNode, idx, ord int) bool) {
	nodes, balanced := ir.BuildSpanTree(s.best.Events)
	if !balanced {
		return
	}
	ord := 0
	scanIdx := 1
	for s.used < s.budget {
		for scanIdx < len(nodes) && nodes[scanIdx].Kind != kind {
			scanIdx++
		}
		if scanIdx >= len(nodes) {
			return
		}
		before := s.bestDigest
		stay := shrinkOne(nodes, scanIdx, ord)
		if !stay {
			ord++
		}
		if s.bestDigest == before {
			scanIdx++
			continue
		}
		s.spanEnds = nil
		var ok bool
		nodes, scanIdx, ok = s.findSpanByOrd(kind, ord)
		if !ok {
			return
		}
	}
}

// indexSpanCloses populates dst (allocating len(events) when cap(dst) < len(events))
// with the matching EvPopSpan index (> 0) for every closed EvPushSpan in events,
// leaving unclosed EvPushSpan entries at 0 and reporting balanced == false iff
// any EvPopSpan occurred with no open EvPushSpan.
func indexSpanCloses(dst []int, events []ir.Event) (closeAt []int, balanced bool) {
	if cap(dst) >= len(events) {
		closeAt = dst[:len(events)]
		clear(closeAt)
	} else {
		closeAt = make([]int, len(events))
	}
	balanced = true
	var stackBuf [16]int
	stack := stackBuf[:0]
	for i := range events {
		switch events[i].Kind {
		case ir.EvPushSpan:
			stack = append(stack, i)
		case ir.EvPopSpan:
			if len(stack) == 0 {
				balanced = false
				continue
			}
			openIdx := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			closeAt[openIdx] = i
		}
	}
	return closeAt, balanced
}

// closedSpanEnds computes matching EvPopSpan indices for every closed
// EvPushSpan in one O(N) stack pass. Unclosed or non-PushSpan indices remain 0
// (since a matching EvPopSpan always has index > openIdx >= 0).
func closedSpanEnds(events []ir.Event) []int {
	ends, _ := indexSpanCloses(nil, events)
	return ends
}

func isStructuralLenEvent(t Tape, spanEnds []int, i int) bool {
	if i <= 0 || t.Events[i].Kind != ir.EvInt || t.Events[i-1].Kind != ir.EvPushSpan {
		return false
	}
	switch t.Events[i-1].SpanKind {
	case ir.SpanCollection:
		return spanEnds[i-1] > 0
	case ir.SpanSubslice:
		minL, maxL, subN := t.MetaAt(i - 1).Bounds()
		return subN > 0 && minL >= 0 && maxL >= minL && maxL <= subN
	default:
		return false
	}
}

// runeShrinkOrder defines a strict monotonic rank toward alpha.Target() for
// runes in alpha so rune deduplication and adjacent swaps stay acyclic.
func runeShrinkOrder(alpha ir.RuneAlphabet, r rune) (uint64, bool) {
	if alpha.Mode == ir.RuneModeCustom {
		return alpha.IndexOf(r)
	}
	if !alpha.Contains(r) {
		return 0, false
	}
	tgt := alpha.Target()
	if r == tgt {
		return 0, true
	}
	if r > tgt {
		return uint64(r-tgt)*2 - 1, true
	}
	return uint64(tgt-r) * 2, true
}

// binarySearchByteInAlpha shrinks a byte value toward live alpha.Target()
// (index 0), refreshing *alpha indexing after each acceptance so dynamic
// Recorded alphabet narrowing never proposes out-of-alphabet bytes.
func (s *shrinkState) binarySearchByteInAlpha(alpha *ir.ByteAlphabet, getCur func() (byte, bool), tryCh func(byte) bool) {
	cur, ok := getCur()
	if !ok || cur == alpha.Target() {
		return
	}
	if tryCh(alpha.Target()) {
		cur, ok = getCur()
		if !ok || cur == alpha.Target() {
			return
		}
	}
	curIdx, okC := alpha.IndexOf(cur)
	if !okC {
		return
	}
	lo, hi := uint64(0), curIdx
	for lo+1 < hi && s.used < s.budget {
		mid := lo + (hi-lo)/2
		if tryCh(alpha.At(mid)) {
			nextCur, okCur := getCur()
			if !okCur {
				break
			}
			nextIdx, okNext := alpha.IndexOf(nextCur)
			if !okNext || nextIdx == 0 {
				break
			}
			if nextIdx != mid {
				_ = tryCh(alpha.Target())
				nextCur, okCur = getCur()
				if !okCur {
					break
				}
				nextIdx, okNext = alpha.IndexOf(nextCur)
				if !okNext || nextIdx == 0 || nextIdx >= hi {
					break
				}
				lo, hi = 0, nextIdx
			} else {
				hi = mid
			}
		} else {
			lo = mid
		}
	}
}

// binarySearchRuneInAlpha shrinks a rune value toward live alpha.Target(),
// refreshing *alpha indexing after each acceptance so dynamic Recorded
// alphabet narrowing never proposes out-of-alphabet runes.
func (s *shrinkState) binarySearchRuneInAlpha(alpha *ir.RuneAlphabet, getCur func() (rune, bool), tryCh func(rune) bool) {
	cur, ok := getCur()
	if !ok || cur == alpha.Target() {
		return
	}
	if tryCh(alpha.Target()) {
		cur, ok = getCur()
		if !ok || cur == alpha.Target() {
			return
		}
	}
	tgtIdx, okT := alpha.IndexOf(alpha.Target())
	curIdx, okC := alpha.IndexOf(cur)
	if !okT || !okC {
		return
	}
	lo, hi := tgtIdx, curIdx
	for s.used < s.budget {
		mid := midpointUint64(lo, hi)
		if mid == lo || mid == hi {
			break
		}
		if tryCh(alpha.At(mid)) {
			nextCur, okCur := getCur()
			if !okCur {
				break
			}
			nextTgtIdx, okNT := alpha.IndexOf(alpha.Target())
			nextCurIdx, okNC := alpha.IndexOf(nextCur)
			if !okNT || !okNC || nextCurIdx == nextTgtIdx {
				break
			}
			if nextTgtIdx != tgtIdx || nextCurIdx != mid {
				prevDist := absDiffU64(hi, tgtIdx)
				_ = tryCh(alpha.Target())
				nextCur, okCur = getCur()
				if !okCur {
					break
				}
				nextTgtIdx, okNT = alpha.IndexOf(alpha.Target())
				nextCurIdx, okNC = alpha.IndexOf(nextCur)
				if !okNT || !okNC || nextCurIdx == nextTgtIdx || absDiffU64(nextCurIdx, nextTgtIdx) >= prevDist {
					break
				}
				tgtIdx = nextTgtIdx
				lo, hi = nextTgtIdx, nextCurIdx
			} else {
				hi = mid
			}
		} else {
			lo = mid
		}
	}
}
