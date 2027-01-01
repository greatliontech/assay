package shrink

import (
	"cmp"
	"crypto/sha256"
	"math"
	"slices"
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
	// latched verdict identity.
	Accepted bool
	// Recorded holds the canonical re-recorded tape produced by adaptive replay
	// of the candidate when Accepted is true. If both Recorded.Events and
	// Recorded.Meta are nil, the shrinker adopts the candidate tape directly.
	Recorded Tape
	// Realized optionally holds the post-replay realized Choice-IR events of a
	// rejected candidate (!Accepted), allowing the visited cache to memoize the
	// realized digest so subsequent candidates producing the same realized draw
	// stream skip re-evaluation without consuming shrink budget.
	Realized []ir.Event
	// Discarded reports whether the failing replay exited via t.Discard after
	// recording a non-fatal failure.
	Discarded bool
	// DiscardTaint identifies the discard source and reason when Discarded is true.
	DiscardTaint string
}

// Config configures the deterministic fixpoint shrinker.
type Config struct {
	// Budget is the maximum number of distinct candidate evaluations permitted.
	// Zero or negative disables shrinking cleanly.
	Budget int
	// InitialDiscarded reports whether the initial failing witness exited via
	// t.Discard after recording a non-fatal failure.
	InitialDiscarded bool
	// InitialDiscardTaint identifies the initial witness's discard source and
	// reason when InitialDiscarded is true.
	InitialDiscardTaint string
	// OnAccept, when non-nil, is invoked with a defensive clone of each newly
	// committed incumbent tape strictly after post-replay shrink-order, cycle,
	// and discard-taint guards succeed.
	OnAccept func(Tape)
}

// Result reports the minimized counterexample tape, exact distinct candidate
// evaluations consumed, and final discard state of Best.
type Result struct {
	Best         Tape
	Trials       int
	Discarded    bool
	DiscardTaint string
}

type proposalKind uint8

const (
	propDefault proposalKind = iota
	propRecursiveLift
	propOpenColSubset
	propOpenColLen
)

type shrinkTransition struct {
	prev          Tape
	cand          Tape
	next          Tape
	kind          proposalKind
	diverged      bool
	cached        bool
	prevDiscarded bool
	prevTaint     string
	nextDiscarded bool
	nextTaint     string
}

type shrinkState struct {
	best               Tape
	bestDigest         [sha256.Size]byte
	lastCandDigest     [sha256.Size]byte
	lastSnapBack       bool
	discarded          bool
	discardTaint       string
	indexValid         bool
	hasPermSlice       bool
	bestMetrics        tapeMetrics
	spanEnds           []int
	ownedSelEnd        []int
	bestSpanScratch    []spanMetric
	candCloseScratch   []int
	candSpanScratch    []spanMetric
	candEventsScratch  []ir.Event
	hasher             ir.TapeHasher
	budget             int
	used               int
	visited            map[[sha256.Size]byte]EvalResult
	acceptedIncumbents map[[sha256.Size]byte]struct{}
	eval               func(Tape) EvalResult
	onAccept           func(Tape)
	onCommit           func(shrinkTransition)
}

// Shrink minimizes initial using a deterministic step-budget fixpoint loop
// backed by a memoizing visited-candidate SHA-256 digest cache and canonical
// four-tier shrink comparator. Duplicate candidate tapes never consume Budget.
//
// Panics if initial or any accepted replay supplying an explicit Recorded tape
// violates 1-to-1 per-event slot metadata alignment.
func Shrink(initial Tape, cfg Config, eval func(Tape) EvalResult) Result {
	return shrinkWithObserver(initial, cfg, eval, nil)
}

func shrinkWithObserver(initial Tape, cfg Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
	if !isAlignedShrinkTape(initial) {
		panic("shrink: Shrink initial Tape Meta must align 1-to-1 with Events")
	}
	best := initial.Clone()
	initDisc := cfg.InitialDiscarded
	initTaint := ""
	if initDisc {
		initTaint = cfg.InitialDiscardTaint
	}
	if cfg.Budget <= 0 || eval == nil {
		return Result{
			Best:         best,
			Trials:       0,
			Discarded:    initDisc,
			DiscardTaint: initTaint,
		}
	}
	st := &shrinkState{
		best:         best,
		discarded:    initDisc,
		discardTaint: initTaint,
		budget:       cfg.Budget,
		eval:         eval,
		onAccept:     cfg.OnAccept,
		onCommit:     onCommit,
	}
	dig := st.hasher.Sum(best.Events)
	st.bestDigest = dig
	st.visited = map[[sha256.Size]byte]EvalResult{
		dig: {
			Accepted:     true,
			Discarded:    initDisc,
			DiscardTaint: initTaint,
		},
	}
	st.acceptedIncumbents = map[[sha256.Size]byte]struct{}{dig: {}}
	st.syncBestIndex()

	for st.used < st.budget {
		// Tier 1: Coarse structural, control, and whole-span target-reset fixpoint loop.
		for st.used < st.budget {
			coarseBefore := st.bestDigest
			st.shrinkRecursiveLifting()
			st.shrinkCollectionLengths()
			st.shrinkSubslicesCoarse()
			st.shrinkPermSlicesCoarse()
			st.shrinkPermSpans()
			st.shrinkWholeSpanTargets()
			st.shrinkPrimitivesCoarse()
			if st.bestDigest == coarseBefore {
				break
			}
		}
		if st.used >= st.budget {
			break
		}

		// Tier 2: Fine-grained coupled-equal and per-primitive bisection passes.
		fineBefore := st.bestDigest
		st.shrinkCoupledEqual()
		st.shrinkSubslicesFine()
		st.shrinkPermSlicesFine()
		st.shrinkPrimitivesFine()
		if st.bestDigest != fineBefore {
			continue
		}
		if st.used >= st.budget {
			break
		}

		// Tier 3: Normalization ordering, deduplication, and paired-delta transfer passes.
		normBefore := st.bestDigest
		st.shrinkCollectionOrder()
		st.shrinkPermSlicesOrder()
		st.shrinkPermSwaps()
		st.shrinkSequenceOrder()
		st.shrinkPairedDelta()
		if st.bestDigest == normBefore {
			break
		}
	}
	return Result{
		Best:         st.best,
		Trials:       st.used,
		Discarded:    st.discarded,
		DiscardTaint: st.discardTaint,
	}
}

func (s *shrinkState) tryCand(cand Tape) bool {
	return s.tryCandKind(cand, propDefault)
}

func (s *shrinkState) acceptDiscardState(res EvalResult) bool {
	if !res.Discarded {
		return true
	}
	return s.discarded && res.DiscardTaint == s.discardTaint
}

// tryCandKind enforces the canonical stateless four-tier shrink comparator and
// pass-scoped post-replay invariants on both candidate proposal and post-replay
// acceptance, memoizes evaluated EvalResults so duplicate candidates never
// re-invoke eval or consume Budget while still allowing later-incumbent
// promotion, blocks snap-back and replay cycles across all prior accepted
// incumbents, and permanently tightens discard-tainted state upon committing
// any non-discarded candidate.
func (s *shrinkState) tryCandKind(cand Tape, kind proposalKind) bool {
	s.lastSnapBack = false
	candM := s.computeCandMetrics(cand)
	if s.compareWithBest(cand, candM) >= 0 {
		return false
	}
	dig := s.hasher.Sum(cand.Events)
	res, cached := s.visited[dig]
	if !cached {
		if s.used >= s.budget {
			return false
		}
		s.used++
		res = s.eval(cand.Clone())
		if res.Accepted {
			res.Realized = nil
			if res.Recorded.Events != nil || res.Recorded.Meta != nil {
				if !isAlignedShrinkTape(res.Recorded) {
					panic("shrink: EvalResult.Recorded Meta must align 1-to-1 with Events")
				}
				res.Recorded = res.Recorded.Clone()
			}
			s.visited[dig] = res
		} else {
			realEvents := res.Realized
			res.Recorded = Tape{}
			res.Realized = nil
			s.visited[dig] = res
			if len(realEvents) > 0 {
				realDig := s.hasher.Sum(realEvents)
				if _, exists := s.visited[realDig]; !exists {
					s.visited[realDig] = EvalResult{}
				}
			}
		}
	}
	s.lastCandDigest = dig
	if !res.Accepted || !s.acceptDiscardState(res) {
		return false
	}
	hasRecorded := res.Recorded.Events != nil || res.Recorded.Meta != nil
	rawNext := cand
	recDig := dig
	nextM := candM
	if hasRecorded {
		rawNext = res.Recorded
		recDig = s.hasher.Sum(rawNext.Events)
	}
	if _, seen := s.acceptedIncumbents[recDig]; seen {
		s.lastSnapBack = recDig == s.bestDigest
		return false
	}
	if hasRecorded {
		nextM = s.computeCandMetrics(rawNext)
		if s.compareWithBest(rawNext, nextM) >= 0 {
			return false
		}
	}
	diverged := recDig != dig
	switch kind {
	case propRecursiveLift:
		if nextM.recCount >= s.bestMetrics.recCount || nextM.logicalComp > s.bestMetrics.logicalComp {
			return false
		}
	case propOpenColSubset:
		if len(rawNext.Events) >= len(s.best.Events) {
			return false
		}
	case propOpenColLen:
		if diverged && len(rawNext.Events) >= len(s.best.Events) {
			return false
		}
	}
	next := rawNext.Clone()
	prevBest := s.best
	prevDisc := s.discarded
	prevTaint := s.discardTaint
	nextDisc := res.Discarded
	nextTaint := ""
	if nextDisc {
		nextTaint = res.DiscardTaint
	}
	s.acceptedIncumbents[recDig] = struct{}{}
	s.best = next
	s.bestDigest = recDig
	s.indexValid = false
	s.syncBestIndex()
	s.discarded = nextDisc
	s.discardTaint = nextTaint
	if s.onAccept != nil {
		s.onAccept(next.Clone())
	}
	if s.onCommit != nil {
		s.onCommit(shrinkTransition{
			prev:          prevBest.Clone(),
			cand:          cand.Clone(),
			next:          next.Clone(),
			kind:          kind,
			diverged:      diverged,
			cached:        cached,
			prevDiscarded: prevDisc,
			prevTaint:     prevTaint,
			nextDiscarded: nextDisc,
			nextTaint:     nextTaint,
		})
	}
	return true
}

func (s *shrinkState) closedOrOpenEnd(p, n int) int {
	if endIdx := s.spanEnds[p]; endIdx > 0 {
		return endIdx
	}
	return n - 1
}

// syncBestIndex caches matching EvPopSpan indices, four-tier tapeMetrics,
// O(1) enclosing selection-span boundaries, and SpanPermSlice presence for
// s.best in one forward pass, reusing backing arrays across incumbent commits.
func (s *shrinkState) syncBestIndex() {
	if s.indexValid {
		return
	}
	evs := s.best.Events
	n := len(evs)
	s.spanEnds, _ = indexSpanCloses(s.spanEnds, evs)
	s.bestMetrics = computeTapeMetricsWithCloses(s.best, s.spanEnds, s.bestSpanScratch)
	s.bestSpanScratch = s.bestMetrics.spans
	if cap(s.ownedSelEnd) >= n {
		s.ownedSelEnd = s.ownedSelEnd[:n]
	} else {
		s.ownedSelEnd = make([]int, n)
	}
	hasPerm := false
	activeSelEnd := -1
	for i := range n {
		ev := evs[i]
		if ev.Kind == ir.EvPushSpan {
			isSel := false
			if ev.SpanKind == ir.SpanPermSlice {
				if _, _, _, ok := s.best.MetaAt(i).PermSliceBounds(); ok {
					hasPerm = true
					isSel = true
				}
			} else {
				_, isSel = subslicePushPoolLen(s.best, i)
			}
			if isSel && i > activeSelEnd {
				activeSelEnd = s.closedOrOpenEnd(i, n)
			}
		}
		if i <= activeSelEnd {
			s.ownedSelEnd[i] = activeSelEnd
		} else {
			s.ownedSelEnd[i] = -1
		}
	}
	s.hasPermSlice = hasPerm
	s.indexValid = true
}

func (s *shrinkState) computeCandMetrics(t Tape) tapeMetrics {
	closeAt, _ := indexSpanCloses(s.candCloseScratch, t.Events)
	s.candCloseScratch = closeAt
	m := computeTapeMetricsWithCloses(t, closeAt, s.candSpanScratch)
	s.candSpanScratch = m.spans
	return m
}

func (s *shrinkState) compareWithBest(cand Tape, candM tapeMetrics) int {
	s.syncBestIndex()
	return compareTapeMetricsAndEvents(cand, s.best, candM, s.bestMetrics, s.best.MetaAt)
}

// getSpanEnds returns cached matching EvPopSpan indices for s.best.Events.
func (s *shrinkState) getSpanEnds() []int {
	s.syncBestIndex()
	return s.spanEnds
}

// scratchCandFromBest prepares a candidate view over s.best whose Events slice
// reuses s.candEventsScratch and whose Meta aliases s.best.Meta. Callers may
// overwrite Event slots on the returned Tape (without mutating inner BytesVal
// slices in place) and pass it directly to tryCand or tryCandKind, which
// deep-clones before invoking s.eval, committing s.best, or notifying observers.
func (s *shrinkState) scratchCandFromBest() Tape {
	n := len(s.best.Events)
	if cap(s.candEventsScratch) >= n {
		s.candEventsScratch = s.candEventsScratch[:n]
	} else {
		s.candEventsScratch = make([]ir.Event, n)
	}
	copy(s.candEventsScratch, s.best.Events)
	return Tape{
		Events: s.candEventsScratch,
		Meta:   s.best.Meta,
	}
}

// proposeScalarGroup validates that buildEv(idx) is domain-legal and strictly
// smaller under compareEvents for every member of group, then evaluates the
// joint replacement candidate through the visited-digest fixpoint cache.
func (s *shrinkState) proposeScalarGroup(group []int, kind ir.EventKind, buildEv func(idx int) (ir.Event, bool)) bool {
	return s.proposeScalarGroupKind(group, kind, propDefault, buildEv)
}

func (s *shrinkState) proposeScalarGroupKind(group []int, kind ir.EventKind, propKind proposalKind, buildEv func(idx int) (ir.Event, bool)) bool {
	if !s.allKind(group, kind) {
		return false
	}
	cand := s.scratchCandFromBest()
	for _, idx := range group {
		evCand, ok := buildEv(idx)
		if !ok || compareEvents(evCand, s.best.Events[idx], s.best.MetaAt(idx)) >= 0 {
			return false
		}
		cand.Events[idx] = evCand
	}
	return s.tryCandKind(cand, propKind)
}

// --- Metadata accessors with safe fallbacks when Tape.Meta is absent ---

// enclosingPermSliceDigitMax reports the structural partial-Lehmer upper bound
// permN-1-dIdx (or 0 for trailing extra EvInt slots past wantDigits) whenever
// idx is a direct Lehmer-digit EvInt inside a PermSliceMeta-backed
// SpanPermSlice.
func enclosingPermSliceDigitMax(t Tape, idx int) (int64, bool) {
	if idx <= 0 || idx >= len(t.Events) || t.Events[idx].Kind != ir.EvInt {
		return 0, false
	}
	p := idx - 1
	for p > 0 && t.Events[p].Kind == ir.EvInt {
		p--
	}
	if t.Events[p].Kind != ir.EvPushSpan || t.Events[p].SpanKind != ir.SpanPermSlice {
		return 0, false
	}
	minL, maxL, permN, valid := t.MetaAt(p).PermSliceBounds()
	if !valid {
		return 0, false
	}
	pos := p + 1
	k := minL
	if minL < maxL {
		if idx == pos || t.Events[pos].IntVal < int64(minL) || t.Events[pos].IntVal > int64(maxL) {
			return 0, false
		}
		k = int(t.Events[pos].IntVal)
		pos++
	}
	dIdx := idx - pos
	if dIdx >= k {
		return 0, true
	}
	return int64(permN - 1 - dIdx), true
}

func intDomainWithPermCheck(t Tape, idx int, checkPermSlice bool) (minV, maxV, tgt int64) {
	mn, mx, tg, okMeta := intMetaBounds(t.MetaAt(idx))
	if !okMeta {
		mn, mx, tg = math.MinInt64, math.MaxInt64, 0
	}
	if checkPermSlice {
		if maxD, okPerm := enclosingPermSliceDigitMax(t, idx); okPerm {
			lo := max(int64(0), mn)
			hi := min(maxD, mx)
			if lo > hi {
				lo, hi = 0, maxD
			}
			return lo, hi, clampInt64(tg, lo, hi)
		}
	}
	return mn, mx, tg
}

func intDomain(t Tape, idx int) (minV, maxV, tgt int64) {
	return intDomainWithPermCheck(t, idx, true)
}

func (s *shrinkState) bestIntDomain(idx int) (minV, maxV, tgt int64) {
	s.syncBestIndex()
	return intDomainWithPermCheck(s.best, idx, s.hasPermSlice)
}

func uintDomain(t Tape, idx int) (minV, maxV, tgt uint64) {
	if mn, mx, tg, ok := uintMetaBounds(t.MetaAt(idx)); ok {
		return mn, mx, tg
	}
	return 0, math.MaxUint64, 0
}

func floatDomain(t Tape, idx int, bits uint8) (flags ir.FloatFlags, minR, maxR uint64) {
	if fl, mnR, mxR, ok := floatMetaBounds(t.MetaAt(idx), bits); ok {
		return fl, mnR, mxR
	}
	all := ir.FloatSubnormal | ir.FloatInf | ir.FloatNaN
	spaceMax, _ := ir.FloatMaxRank(bits, all)
	return all, 0, spaceMax
}

func bytesDomain(t Tape, idx int) (minLen, maxLen int, alpha ir.ByteAlphabet) {
	curLen := len(t.Events[idx].BytesVal)
	m := t.MetaAt(idx)
	if a := byteMetaAlpha(m); a != nil {
		alpha = *a
	} else {
		alpha = ir.FullByteAlphabet()
	}
	if mn, mx, ok := seqLengthBounds(m, metaBytes); ok {
		return mn, max(mx, curLen), alpha
	}
	return 0, curLen, alpha
}

func runesDomain(t Tape, idx int) (minLen, maxLen int, alpha ir.RuneAlphabet) {
	curLen := utf8.RuneCountInString(t.Events[idx].StrVal)
	m := t.MetaAt(idx)
	alpha = runeMetaAlpha(m)
	if mn, mx, ok := seqLengthBounds(m, metaRunes); ok {
		return mn, max(mx, curLen), alpha
	}
	return 0, curLen, alpha
}

func defaultIntTarget(minV, maxV int64) int64 {
	return clampInt64(0, minV, maxV)
}

func midpointUint64(lo, hi uint64) uint64 {
	if hi >= lo {
		return lo + (hi-lo)/2
	}
	return lo - (lo-hi)/2
}

func (s *shrinkState) bisectUint64(lo, hi uint64, tryMid func(uint64) bool) {
	for s.used < s.budget {
		mid := midpointUint64(lo, hi)
		if mid == lo || mid == hi {
			return
		}
		if tryMid(mid) {
			hi = mid
		} else {
			lo = mid
		}
	}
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
// Zeller ddmin block deletion clamping the window to len-minL and continuing
// from start without restarting prefix search or resetting the block width.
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

	// Stage 3: Zeller ddmin block deletion without restarting prefix BS or block width.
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

func findSpanInEventsWhere(events []ir.Event, match func(nodes []ir.SpanNode, idx int) bool, ord int) ([]ir.SpanNode, int, bool) {
	nodes, balanced := ir.BuildSpanTree(events)
	if !balanced {
		return nil, -1, false
	}
	seen := 0
	for nIdx := 1; nIdx < len(nodes); nIdx++ {
		if match(nodes, nIdx) {
			if seen == ord {
				return nodes, nIdx, true
			}
			seen++
		}
	}
	return nodes, -1, false
}

func (s *shrinkState) findSpanWhereByOrd(match func(nodes []ir.SpanNode, idx int) bool, ord int) ([]ir.SpanNode, int, bool) {
	return findSpanInEventsWhere(s.best.Events, match, ord)
}

func (s *shrinkState) findSpanByOrd(kind ir.SpanKind, ord int) ([]ir.SpanNode, int, bool) {
	return s.findSpanWhereByOrd(func(nodes []ir.SpanNode, idx int) bool {
		return nodes[idx].Kind == kind
	}, ord)
}

// shrinkSpansWhere walks spans matching match in pre-order using a cached span
// tree and monotonic ordinal cursor. It rebuilds the span tree strictly when
// s.best changes (O(N) with 1 BuildSpanTree on any no-progress pass), staying
// on ord when shrinkOne returns true and advancing ord++ once ord finishes.
func (s *shrinkState) shrinkSpansWhere(match func(nodes []ir.SpanNode, idx int) bool, shrinkOne func(nodes []ir.SpanNode, idx, ord int) bool) {
	nodes, balanced := ir.BuildSpanTree(s.best.Events)
	if !balanced {
		return
	}
	ord := 0
	scanIdx := 1
	for s.used < s.budget {
		for scanIdx < len(nodes) && !match(nodes, scanIdx) {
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
		var ok bool
		nodes, scanIdx, ok = s.findSpanWhereByOrd(match, ord)
		if !ok {
			return
		}
	}
}

func (s *shrinkState) shrinkSpanKind(kind ir.SpanKind, shrinkOne func(nodes []ir.SpanNode, idx, ord int) bool) {
	s.shrinkSpansWhere(func(nodes []ir.SpanNode, idx int) bool {
		return nodes[idx].Kind == kind
	}, shrinkOne)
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

func isStructuralLenEvent(t Tape, i int) bool {
	if i <= 0 || t.Events[i].Kind != ir.EvInt || t.Events[i-1].Kind != ir.EvPushSpan {
		return false
	}
	switch t.Events[i-1].SpanKind {
	case ir.SpanCollection:
		return true
	case ir.SpanSubslice:
		_, _, _, ok := t.MetaAt(i - 1).SubsliceBounds()
		return ok
	case ir.SpanPermSlice:
		minL, maxL, _, ok := t.MetaAt(i - 1).PermSliceBounds()
		return ok && minL < maxL
	default:
		return false
	}
}

// classifyPrimitiveIntAt reports in O(1) whether slot idx on live s.best is an
// EvInt eligible for standalone Tier 1 (Coarse) and Tier 2 (Fine) primitive
// shrinking (excluding closed SpanCollection and metadata-owned
// SpanSubslice/SpanPermSlice length headers) and whether it is currently an
// unclosed Open SpanCollection length header.
func (s *shrinkState) classifyPrimitiveIntAt(idx int) (canShrink, openColLen bool) {
	if !s.isKind(idx, ir.EvInt) {
		return false, false
	}
	if !isStructuralLenEvent(s.best, idx) {
		return true, false
	}
	if s.best.Events[idx-1].SpanKind == ir.SpanCollection && s.getSpanEnds()[idx-1] == 0 {
		return true, true
	}
	return false, false
}

func subslicePushPoolLen(t Tape, p int) (int, bool) {
	if t.Events[p].Kind != ir.EvPushSpan || t.Events[p].SpanKind != ir.SpanSubslice {
		return 0, false
	}
	_, _, subN, ok := t.MetaAt(p).SubsliceBounds()
	return subN, ok
}

// isBareSelectionHeaderInt reports whether slot i is the leading EvInt inside a
// wire-decoded SpanSubslice or SpanPermSlice that lacks selection EventMeta.
// Target mutations skip random perturbation on bare selection headers because
// the distinction between a length header and a fixed-length Lehmer digit (plus
// its pool bound) is unknown without SubsliceMeta or PermSliceMeta.
func isBareSelectionHeaderInt(t Tape, i int) bool {
	if i <= 0 || t.Events[i].Kind != ir.EvInt || t.Events[i-1].Kind != ir.EvPushSpan {
		return false
	}
	switch t.Events[i-1].SpanKind {
	case ir.SpanSubslice:
		_, _, _, ok := t.MetaAt(i - 1).SubsliceBounds()
		return !ok
	case ir.SpanPermSlice:
		_, _, _, ok := t.MetaAt(i - 1).PermSliceBounds()
		return !ok
	default:
		return false
	}
}

func isOwnedSelectionPush(t Tape, p int) bool {
	if _, ok := subslicePushPoolLen(t, p); ok {
		return true
	}
	if t.Events[p].Kind == ir.EvPushSpan && t.Events[p].SpanKind == ir.SpanPermSlice {
		_, _, _, ok := t.MetaAt(p).PermSliceBounds()
		return ok
	}
	return false
}

func (s *shrinkState) ownedSelectionEndAt(p int) (int, bool) {
	if !isOwnedSelectionPush(s.best, p) {
		return 0, false
	}
	s.syncBestIndex()
	return s.closedOrOpenEnd(p, len(s.best.Events)), true
}

func (s *shrinkState) enclosingOwnedSelectionEnd(idx int) (int, bool) {
	s.syncBestIndex()
	if idx < 0 || idx >= len(s.ownedSelEnd) || s.ownedSelEnd[idx] < 0 {
		return 0, false
	}
	return s.ownedSelEnd[idx], true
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
	s.binarySearchRuneToward(alpha, func(rune) rune { return alpha.Target() }, getCur, tryCh)
}

func (s *shrinkState) binarySearchRuneToward(alpha *ir.RuneAlphabet, tgtFn func(cur rune) rune, getCur func() (rune, bool), tryCh func(rune) bool) {
	cur, ok := getCur()
	if !ok {
		return
	}
	tgt := tgtFn(cur)
	if cur == tgt {
		return
	}
	if tryCh(tgt) {
		cur, ok = getCur()
		if !ok {
			return
		}
		tgt = tgtFn(cur)
		if cur == tgt {
			return
		}
	}
	tgtIdx, okT := alpha.IndexOf(tgt)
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
			nextTgt := tgtFn(nextCur)
			nextTgtIdx, okNT := alpha.IndexOf(nextTgt)
			nextCurIdx, okNC := alpha.IndexOf(nextCur)
			if !okNT || !okNC || nextCurIdx == nextTgtIdx {
				break
			}
			if nextTgtIdx != tgtIdx || nextCurIdx != mid {
				prevDist := absDiffU64(hi, tgtIdx)
				_ = tryCh(nextTgt)
				nextCur, okCur = getCur()
				if !okCur {
					break
				}
				nextTgt = tgtFn(nextCur)
				nextTgtIdx, okNT = alpha.IndexOf(nextTgt)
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

func reorderCustomRuneAlpha(alpha0, shared ir.RuneAlphabet) ir.RuneAlphabet {
	n := shared.Len()
	runes := make([]rune, n)
	for i := range n {
		runes[i] = shared.At(i)
	}
	slices.SortFunc(runes, func(a, b rune) int {
		return cmp.Compare(runeOrderKey(alpha0, a), runeOrderKey(alpha0, b))
	})
	return ir.CustomRuneAlphabet(string(runes))
}

func bestIntervalSharedRune(alpha0, shared ir.RuneAlphabet) rune {
	tgt0 := alpha0.Target()
	if shared.Contains(tgt0) {
		return tgt0
	}
	best := tgt0
	bestKey := uint64(math.MaxUint64)
	for _, sp := range shared.Spans() {
		for _, cand := range [2]rune{sp.Lo, sp.Hi} {
			if k := runeOrderKey(alpha0, cand); k < bestKey {
				best = cand
				bestKey = k
			}
		}
	}
	return best
}

// oppositeSideIntervalSharedMirror returns the furthest-from-target rune on the
// opposite side of alpha0.Target() from cur in interval shared that still has a
// strictly smaller runeOrderKey(alpha0, r) than cur.
func oppositeSideIntervalSharedMirror(alpha0, shared ir.RuneAlphabet, cur rune) (rune, bool) {
	tgt0 := alpha0.Target()
	if cur < tgt0 {
		maxPos := min(int64(utf8.MaxRune), int64(tgt0)+(int64(tgt0)-int64(cur)))
		var best rune
		found := false
		for _, sp := range shared.Spans() {
			if int64(sp.Lo) > maxPos {
				break
			}
			if sp.Hi < tgt0 {
				continue
			}
			best = rune(min(int64(sp.Hi), maxPos))
			found = true
		}
		return best, found
	}
	maxNeg := int64(tgt0) - 1
	minNeg := max(0, int64(tgt0)-(int64(cur)-int64(tgt0)-1))
	if minNeg > maxNeg {
		return 0, false
	}
	for _, sp := range shared.Spans() {
		if int64(sp.Lo) > maxNeg {
			break
		}
		if int64(sp.Hi) < minNeg {
			continue
		}
		return rune(max(int64(sp.Lo), minNeg)), true
	}
	return 0, false
}

// sameSideIntervalSharedRune returns the closest rune in interval shared to
// alpha0.Target() on cur's side of alpha0.Target() when alpha0.Target() is not
// itself in shared (for cur in shared).
func sameSideIntervalSharedRune(alpha0, shared ir.RuneAlphabet, cur rune) rune {
	tgt0 := alpha0.Target()
	if shared.Contains(tgt0) {
		return tgt0
	}
	best := cur
	spans := shared.Spans()
	if cur >= tgt0 {
		for _, sp := range spans {
			if sp.Hi >= tgt0 {
				best = max(sp.Lo, tgt0)
				break
			}
		}
		return best
	}
	for _, sp := range spans {
		if sp.Lo > tgt0 {
			break
		}
		best = min(sp.Hi, tgt0)
	}
	return best
}

// binarySearchRuneInSharedAlpha shrinks a coupled rune position strictly within
// *shared ordered by the first group member's alphabet (*alpha0) shrink-target
// order, re-dispatching cleanly if an accepted adaptive replay switches
// *shared between custom and interval modes.
func (s *shrinkState) binarySearchRuneInSharedAlpha(alpha0, shared *ir.RuneAlphabet, getCur func() (rune, bool), tryCh func(rune) bool) {
	for s.used < s.budget {
		startCur, ok := getCur()
		if !ok || shared.Len() == 0 {
			return
		}
		if shared.Mode == ir.RuneModeCustom {
			ordered := reorderCustomRuneAlpha(*alpha0, *shared)
			s.binarySearchRuneInAlpha(&ordered, func() (rune, bool) {
				if shared.Len() == 0 || shared.Mode != ir.RuneModeCustom {
					return 0, false
				}
				return getCur()
			}, func(r rune) bool {
				if tryCh(r) {
					if shared.Len() > 0 && shared.Mode == ir.RuneModeCustom {
						ordered = reorderCustomRuneAlpha(*alpha0, *shared)
					}
					return true
				}
				return false
			})
		} else {
			modeGetCur := func() (rune, bool) {
				if shared.Len() == 0 || shared.Mode == ir.RuneModeCustom {
					return 0, false
				}
				return getCur()
			}
			bestR := bestIntervalSharedRune(*alpha0, *shared)
			if startCur == bestR {
				return
			}
			if tryCh(bestR) {
				if cur, okCur := modeGetCur(); okCur && cur == bestIntervalSharedRune(*alpha0, *shared) {
					return
				}
			}
			for s.used < s.budget {
				prevCur, okCur := modeGetCur()
				if !okCur {
					break
				}
				s.binarySearchRuneToward(shared, func(c rune) rune {
					return sameSideIntervalSharedRune(*alpha0, *shared, c)
				}, modeGetCur, tryCh)
				cur, okCur := modeGetCur()
				if okCur && s.used < s.budget {
					if oppR, okOpp := oppositeSideIntervalSharedMirror(*alpha0, *shared, cur); okOpp {
						_ = tryCh(oppR)
						cur, okCur = modeGetCur()
					}
				}
				if !okCur || cur == prevCur {
					break
				}
			}
		}
		endCur, ok := getCur()
		if !ok || endCur == startCur {
			return
		}
	}
}
