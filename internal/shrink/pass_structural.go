package shrink

import (
	"slices"

	"github.com/greatliontech/assay/internal/ir"
)

// --- Tier 1 (Coarse): Two-Tier SpanRecursive Subtree Lifting ---

func (s *shrinkState) shrinkRecursiveLifting() {
	// Tier 1: exact in-memory *Gen[V] identity (GenID != 0).
	// Tier 2: process-stable SpanRecursive wire type tag (Tag != "").
	for _, tier1 := range [2]bool{true, false} {
		s.shrinkSpanKind(ir.SpanRecursive, func(nodes []ir.SpanNode, pIdx, _ int) bool {
			parent := nodes[pIdx]
			pGenID := s.best.MetaAt(parent.Start).GenID()
			if (tier1 && pGenID == 0) || (!tier1 && parent.Tag == "") {
				return false
			}
			// Descendants occupy the contiguous pre-order slice [pIdx+1, descEnd).
			if pIdx+1 >= len(nodes) || nodes[pIdx+1].Start >= parent.End {
				return false
			}
			lo, hi := pIdx+1, len(nodes)
			for lo < hi {
				mid := lo + (hi-lo)/2
				if nodes[mid].Start >= parent.End {
					hi = mid
				} else {
					lo = mid + 1
				}
			}
			for cIdx := lo - 1; cIdx > pIdx && s.used < s.budget; cIdx-- {
				child := nodes[cIdx]
				if child.Kind != ir.SpanRecursive {
					continue
				}
				cGenID := s.best.MetaAt(child.Start).GenID()
				matched := (tier1 && cGenID == pGenID) || (!tier1 && child.Tag == parent.Tag && (pGenID == 0 || cGenID != pGenID))
				if matched {
					cand := ReplaceSpan(s.best, parent, child)
					if s.tryCandKind(cand, propRecursiveLift) {
						return true
					}
				}
			}
			return false
		})
	}
}

// --- Tier 1 (Coarse) & Tier 3 (Normalization & Paired-Delta): SpanCollection Lengths and Order ---

func (s *shrinkState) shrinkCollectionLengths() {
	s.shrinkSpanKind(ir.SpanCollection, func(nodes []ir.SpanNode, idx, ord int) bool {
		s.shrinkOneCollectionLength(nodes, nodes[idx], ord)
		return false
	})
}

func (s *shrinkState) shrinkCollectionOrder() {
	s.shrinkSpanKind(ir.SpanCollection, func(nodes []ir.SpanNode, idx, ord int) bool {
		s.shrinkOneCollectionOrder(nodes, nodes[idx], ord)
		return false
	})
}

func extractCollectionElems(nodes []ir.SpanNode, col ir.SpanNode) []ir.SpanNode {
	elems := make([]ir.SpanNode, 0, len(col.Children))
	for _, chIdx := range col.Children {
		ch := nodes[chIdx]
		if ch.Kind == ir.SpanElement || ch.Kind == ir.SpanAction {
			elems = append(elems, ch)
		}
	}
	return elems
}

func (s *shrinkState) resyncCollectionNodeAndElems(ord int) (ir.SpanNode, []ir.SpanNode) {
	nodes, found, ok := s.findSpanByOrd(ir.SpanCollection, ord)
	if !ok {
		return ir.SpanNode{}, nil
	}
	col := nodes[found]
	return col, extractCollectionElems(nodes, col)
}

func (s *shrinkState) shrinkOneCollectionLength(nodes []ir.SpanNode, col ir.SpanNode, ord int) {
	bodyStart := col.Start + 1
	bodyEnd := spanBodyEnd(col)
	if bodyStart >= bodyEnd {
		return
	}

	lenIdx := -1
	if s.best.Events[bodyStart].Kind == ir.EvInt {
		lenIdx = bodyStart
	}

	elems := extractCollectionElems(nodes, col)
	n := len(elems)
	if n == 0 && (!col.Open || lenIdx < 0) {
		return
	}

	mn := int64(0)
	mx := int64(0)
	minLen := n
	if lenIdx >= 0 {
		mn, mx, _ = s.bestIntDomain(lenIdx)
		minLen = int(clampInt64(mn, 0, int64(n)))
	}
	effectiveMin := minLen
	if col.Open {
		effectiveMin = 0
	}

	// Variable-length (and aborted Open prefix) collection reduction updating length EvInt atomically,
	// resyncing element offsets in-place without rebuilding BuildSpanTree on exact acceptances.
	if (lenIdx >= 0 || col.Open) && n > effectiveMin {
		trySubset := func(keep []ir.SpanNode) bool {
			if !col.Open && (lenIdx < 0 || len(keep) < minLen) {
				return false
			}
			totalEv := 0
			if lenIdx >= 0 {
				totalEv = 1
			}
			for _, el := range keep {
				totalEv += el.End - el.Start
			}
			evs := make([]ir.Event, 0, totalEv)
			metas := make([]EventMeta, 0, totalEv)
			baseTargetLen := max(int64(len(keep)), mn)
			if lenIdx >= 0 {
				lenEv := s.best.Events[lenIdx]
				lenEv.IntVal = baseTargetLen
				evs = append(evs, lenEv)
				metas = append(metas, s.best.Meta[lenIdx])
			}
			for _, el := range keep {
				evs = append(evs, s.best.Events[el.Start:el.End]...)
				metas = append(metas, s.best.Meta[el.Start:el.End]...)
			}
			cand := Splice(s.best, bodyStart, bodyEnd, evs, metas)
			propKind := propDefault
			if col.Open {
				// Prevent non-aborting adaptive replay from padding an open prefix back out.
				propKind = propOpenColSubset
			}
			ok := s.tryCandKind(cand, propKind)
			if !ok && col.Open && lenIdx >= 0 && s.best.Events[lenIdx].IntVal > int64(len(elems)) {
				// When an open prefix aborted before pushing child #len(elems) (such as a Driver
				// Pre(&m) panic at step k < n after k closed SpanActions), probe len(keep)+1 so
				// replay still enters the next step's precondition after deleting setup actions.
				stepPastLen := int64(len(keep)) + 1
				if stepPastLen > baseTargetLen && stepPastLen <= mx {
					cand.Events[bodyStart].IntVal = stepPastLen
					ok = s.tryCandKind(cand, propOpenColSubset)
				}
			}
			if !ok {
				return false
			}
			if s.bestDigest == s.lastCandDigest {
				nextElems := make([]ir.SpanNode, len(keep))
				pos := bodyStart
				if lenIdx >= 0 {
					pos++
				}
				for i, el := range keep {
					spanLen := el.End - el.Start
					el.Start = pos
					el.End = pos + spanLen
					nextElems[i] = el
					pos += spanLen
				}
				bodyEnd = pos
				elems = nextElems
				if lenIdx >= 0 {
					mn, mx, _ = s.bestIntDomain(lenIdx)
					minLen = int(clampInt64(mn, 0, int64(len(elems))))
				}
				return true
			}
			nodes2, found, okFind := s.findSpanByOrd(ir.SpanCollection, ord)
			if !okFind {
				elems = nil
				lenIdx = -1
				return true
			}
			col = nodes2[found]
			bodyStart = col.Start + 1
			bodyEnd = spanBodyEnd(col)
			lenIdx = -1
			if bodyStart < bodyEnd && s.best.Events[bodyStart].Kind == ir.EvInt {
				lenIdx = bodyStart
			}
			elems = extractCollectionElems(nodes2, col)
			mn, mx = 0, 0
			minLen = len(elems)
			if lenIdx >= 0 {
				mn, mx, _ = s.bestIntDomain(lenIdx)
				minLen = int(clampInt64(mn, 0, int64(len(elems))))
			}
			return true
		}
		shrinkSliceLen(s, &elems, effectiveMin, trySubset)
	}

	// 1-probe stale-length clamp on Open prefix collections whose remaining recorded
	// elements are all required (or where failure occurred before pushing element #0).
	if col.Open && lenIdx >= 0 && s.used < s.budget && s.isKind(lenIdx, ir.EvInt) {
		mn, mx, _ = s.bestIntDomain(lenIdx)
		clampLen := clampInt64(max(int64(len(elems)), mn), mn, mx)
		if curLen := s.best.Events[lenIdx].IntVal; curLen > clampLen {
			group := [1]int{lenIdx}
			ok := s.proposeScalarGroupKind(group[:], ir.EvInt, propOpenColLen, func(int) (ir.Event, bool) {
				return ir.IntEvent(clampLen), true
			})
			stepPastLen := int64(len(elems)) + 1
			if !ok && s.used < s.budget && stepPastLen > clampLen && stepPastLen < curLen && stepPastLen <= mx {
				_ = s.proposeScalarGroupKind(group[:], ir.EvInt, propOpenColLen, func(int) (ir.Event, bool) {
					return ir.IntEvent(stepPastLen), true
				})
			}
		}
	}
}

func (s *shrinkState) shrinkOneCollectionOrder(nodes []ir.SpanNode, col ir.SpanNode, ord int) {
	elems := extractCollectionElems(nodes, col)
	if len(elems) < 2 {
		return
	}

	// 1. 1-trial strict-weak-order full-sort probe over contiguous closed prefix elements
	//    evaluated against elems[0]'s fixed reference EventMeta slice (never touching
	//    trailing Open elements and never violating strict weak order on heterogeneous DepSlice).
	closedCount := 0
	for closedCount < len(elems) && !elems[closedCount].Open {
		closedCount++
	}
	if closedCount >= 2 && s.used < s.budget {
		refMeta := s.best.Meta[elems[0].Start:elems[0].End]
		type indexedColElem struct {
			node    ir.SpanNode
			tape    Tape
			metrics tapeMetrics
		}
		indexed := make([]indexedColElem, closedCount)
		for i := range closedCount {
			el := elems[i]
			sub := Tape{
				Events: s.best.Events[el.Start:el.End],
				Meta:   s.best.Meta[el.Start:el.End],
			}
			indexed[i] = indexedColElem{
				node:    el,
				tape:    sub,
				metrics: computeTapeMetrics(sub),
			}
		}
		cmpElem := func(a, b indexedColElem) int {
			return compareSubtreeMetricsWithRefMeta(a.tape, b.tape, a.metrics, b.metrics, refMeta)
		}
		if !slices.IsSortedFunc(indexed, cmpElem) {
			sorted := slices.Clone(indexed)
			slices.SortStableFunc(sorted, cmpElem)
			spanStart := elems[0].Start
			spanEnd := elems[closedCount-1].End
			evs := make([]ir.Event, 0, spanEnd-spanStart)
			metas := make([]EventMeta, 0, spanEnd-spanStart)
			for i := range closedCount {
				src := sorted[i].node
				evs = append(evs, s.best.Events[src.Start:src.End]...)
				metas = append(metas, s.best.Meta[src.Start:src.End]...)
				if i+1 < closedCount && elems[i].End < elems[i+1].Start {
					evs = append(evs, s.best.Events[elems[i].End:elems[i+1].Start]...)
					metas = append(metas, s.best.Meta[elems[i].End:elems[i+1].Start]...)
				}
			}
			if s.tryCand(Splice(s.best, spanStart, spanEnd, evs, metas)) {
				col, elems = s.resyncCollectionNodeAndElems(ord)
			}
		}
	}

	// 2. Monotonic element deduplication evaluated against destination slot metadata
	//    via compareShrinkTapes (skipped on closed unique collections when !s.discarded,
	//    and never synthetically force-closing an open truncated source element into a
	//    closed earlier slot).
	canDedup := func() bool {
		return len(elems) >= 2 && (col.Open || !s.best.MetaAt(col.Start).IsUniqueCollection() || s.discarded)
	}
	for i := 0; canDedup() && i < len(elems) && s.used < s.budget; i++ {
		subI := Tape{Events: s.best.Events[elems[i].Start:elems[i].End], Meta: s.best.Meta[elems[i].Start:elems[i].End]}
		for j := i + 1; canDedup() && j < min(len(elems), i+1+dedupElemWindow) && s.used < s.budget; j++ {
			subJ := Tape{Events: s.best.Events[elems[j].Start:elems[j].End], Meta: s.best.Meta[elems[j].Start:elems[j].End]}
			replaced := compareShrinkTapes(subI, subJ) < 0 &&
				s.tryCand(ReplaceSpan(s.best, elems[j], elems[i]))
			if !replaced && s.used < s.budget && !elems[j].Open && compareShrinkTapes(subJ, subI) < 0 {
				replaced = s.tryCand(ReplaceSpan(s.best, elems[i], elems[j]))
			}
			if replaced {
				col, elems = s.resyncCollectionNodeAndElems(ord)
				if i < len(elems) {
					subI = Tape{Events: s.best.Events[elems[i].Start:elems[i].End], Meta: s.best.Meta[elems[i].Start:elems[i].End]}
				}
			}
		}
	}

	// 3. Monotonic adjacent element swaps moving a strictly smaller element
	//    under the left slot's metadata leftward (never swap an Open trailing element).
	for s.used < s.budget {
		swapped := false
		for i := 0; i+1 < len(elems) && s.used < s.budget; i++ {
			if elems[i].Open || elems[i+1].Open {
				continue
			}
			subI := Tape{Events: s.best.Events[elems[i].Start:elems[i].End], Meta: s.best.Meta[elems[i].Start:elems[i].End]}
			subNext := Tape{Events: s.best.Events[elems[i+1].Start:elems[i+1].End], Meta: s.best.Meta[elems[i+1].Start:elems[i+1].End]}
			if compareShrinkTapes(subNext, subI) < 0 {
				if s.tryCand(SwapRanges(s.best, elems[i].Start, elems[i].End, elems[i+1].Start, elems[i+1].End)) {
					swapped = true
					if s.bestDigest == s.lastCandDigest {
						lenA := elems[i].End - elems[i].Start
						gap := elems[i+1].Start - elems[i].End
						lenB := elems[i+1].End - elems[i+1].Start
						start := elems[i].Start
						a, b := elems[i], elems[i+1]
						b.Start, b.End = start, start+lenB
						a.Start, a.End = start+lenB+gap, start+lenB+gap+lenA
						elems[i], elems[i+1] = b, a
					} else {
						_, elems = s.resyncCollectionNodeAndElems(ord)
					}
				}
			}
		}
		if !swapped {
			break
		}
	}
}

// --- Tier 1 (Coarse) & Tier 2 (Fine): SpanSubslice Index-Set Shrinking + Canonical Knuth-S Re-Encoding ---

func validSubsliceIndices(indices []int, meta EventMeta) bool {
	minL, maxL, subN, ok := meta.SubsliceBounds()
	if !ok || len(indices) < minL || len(indices) > maxL {
		return false
	}
	for i, v := range indices {
		if v < 0 || v >= subN || (i > 0 && v <= indices[i-1]) {
			return false
		}
	}
	return true
}

func decodeSelectionHeader(events []ir.Event, sp ir.SpanNode, meta EventMeta, wantSpan ir.SpanKind, wantMeta metaKind) (k, selN, pos, end int, ok bool) {
	minL, maxL, n, valid := selectionMetaBounds(meta, wantMeta)
	if !valid || sp.Kind != wantSpan || sp.Start < 0 || sp.End > len(events) {
		return 0, 0, 0, 0, false
	}
	end = spanBodyEnd(sp)
	if sp.Start >= end || events[sp.Start].Kind != ir.EvPushSpan || events[sp.Start].SpanKind != wantSpan {
		return 0, 0, 0, 0, false
	}
	if !sp.Open && events[sp.End-1].Kind != ir.EvPopSpan {
		return 0, 0, 0, 0, false
	}
	pos = sp.Start + 1
	k = minL
	if minL < maxL {
		if pos >= end || events[pos].Kind != ir.EvInt {
			return 0, 0, 0, 0, false
		}
		kv := events[pos].IntVal
		if kv < int64(minL) || kv > int64(maxL) {
			return 0, 0, 0, 0, false
		}
		k = int(kv)
		pos++
	}
	return k, n, pos, end, true
}

func (s *shrinkState) makeSelectionTryFn(
	sp ir.SpanNode,
	ord int,
	seq *[]int,
	validFn func([]int, EventMeta) bool,
	encodeFn func(string, EventMeta, []int, bool) ([]ir.Event, []EventMeta),
	decodeFn func([]ir.Event, ir.SpanNode, EventMeta) ([]int, bool),
) func([]int) bool {
	kind := sp.Kind
	meta := s.best.MetaAt(sp.Start)
	return func(sub []int) bool {
		if !validFn(sub, meta) {
			return false
		}
		evs, metas := encodeFn(sp.Tag, meta, sub, true)
		cand := Splice(s.best, sp.Start, sp.End, evs, metas)
		if !s.tryCand(cand) {
			return false
		}
		if s.bestDigest == s.lastCandDigest {
			sp.End = sp.Start + len(evs)
			sp.Open = false
		} else {
			nodes, found, okFind := s.findSpanByOrd(kind, ord)
			if !okFind {
				*seq = nil
				return true
			}
			sp = nodes[found]
		}
		meta = s.best.MetaAt(sp.Start)
		if decoded, okDec := decodeFn(s.best.Events, sp, meta); okDec {
			*seq = decoded
		} else {
			*seq = nil
		}
		return true
	}
}

// DecodeSubsliceIndices decodes the sorted selected source indices [0..subN)
// from a SpanSubslice's recorded length and Knuth Algorithm S skip-coin events.
func DecodeSubsliceIndices(events []ir.Event, sp ir.SpanNode, meta EventMeta) ([]int, bool) {
	k, subN, pos, end, ok := decodeSelectionHeader(events, sp, meta, ir.SpanSubslice, metaSubslice)
	if !ok {
		return nil, false
	}
	idxs := make([]int, 0, k)
	rem := k
	for i := 0; i < subN && rem > 0; i++ {
		avail := subN - i
		if avail == rem {
			for j := i; j < subN; j++ {
				idxs = append(idxs, j)
			}
			break
		}
		take := true
		if pos < end {
			if events[pos].Kind != ir.EvBool {
				return nil, false
			}
			take = !events[pos].BoolVal
			pos++
		} else if !sp.Open {
			return nil, false
		}
		if take {
			idxs = append(idxs, i)
			rem--
		}
	}
	if pos != end {
		return nil, false
	}
	return idxs, true
}

// EncodeSubsliceSpan canonically re-encodes a sorted subset of source indices
// into a closed SpanSubslice event stream (and aligned EventMeta when withMeta
// is true) matching Knuth Algorithm S skip-coin draws (stopping coins once
// remaining == available or remaining == 0).
func EncodeSubsliceSpan(tag string, meta EventMeta, indices []int, withMeta bool) ([]ir.Event, []EventMeta) {
	if !validSubsliceIndices(indices, meta) {
		panic("shrink: EncodeSubsliceSpan invalid SubsliceMeta bounds or indices")
	}
	minL, maxL, subN, _ := meta.SubsliceBounds()
	k := len(indices)
	coins := 0
	if k > 0 && k < subN {
		tail := 0
		for tail < k && indices[k-1-tail] == subN-1-tail {
			tail++
		}
		if tail > 0 {
			coins = subN - tail
		} else {
			coins = indices[k-1] + 1
		}
	}
	capN := 2 + coins
	if minL < maxL {
		capN++
	}
	evs := make([]ir.Event, 0, capN)
	var metas []EventMeta
	if withMeta {
		metas = make([]EventMeta, 0, capN)
	}
	appendEv := func(ev ir.Event, m EventMeta) {
		evs = append(evs, ev)
		if withMeta {
			metas = append(metas, m)
		}
	}

	appendEv(ir.PushSpanEvent(ir.SpanSubslice, tag), meta)
	if minL < maxL {
		appendEv(ir.IntEvent(int64(k)), IntMeta(int64(minL), int64(maxL), defaultIntTarget(int64(minL), int64(maxL))))
	}
	rem := k
	selPos := 0
	for i := 0; i < subN && rem > 0; i++ {
		if subN-i == rem {
			break
		}
		take := selPos < k && indices[selPos] == i
		appendEv(ir.BoolEvent(!take), EventMeta{})
		if take {
			selPos++
			rem--
		}
	}
	appendEv(ir.PopSpanEvent(), EventMeta{})
	return evs, metas
}

func removeIndexAt(s []int, idx int) []int {
	out := make([]int, len(s)-1)
	copy(out[:idx], s[:idx])
	copy(out[idx:], s[idx+1:])
	return out
}

// unselectedSlot maps rank (0-indexed among non-negative integers absent from
// strictly increasing sorted) to its unselected value val and sorted insertion
// offset ins.
func unselectedSlot(sorted []int, rank int) (val, ins int) {
	val = rank
	for ins < len(sorted) && sorted[ins] <= val {
		val++
		ins++
	}
	return val, ins
}

// insertUnselectedAt maps rank (0-indexed among non-negative integers absent
// from strictly increasing sorted) to its unselected index u and returns a new
// strictly increasing slice of length len(sorted)+1 containing sorted U {u}.
func insertUnselectedAt(sorted []int, rank int) []int {
	u, ins := unselectedSlot(sorted, rank)
	out := make([]int, len(sorted)+1)
	copy(out[:ins], sorted[:ins])
	out[ins] = u
	copy(out[ins+1:], sorted[ins:])
	return out
}

func probeCanonicalPrefix(seq []int, tryFn func([]int) bool) bool {
	for i, v := range seq {
		if v != i {
			canon := make([]int, len(seq))
			for j := range canon {
				canon[j] = j
			}
			return tryFn(canon)
		}
	}
	return true
}

func (s *shrinkState) shrinkSubslicesCoarse() {
	s.shrinkSpanKind(ir.SpanSubslice, func(nodes []ir.SpanNode, idx, ord int) bool {
		s.shrinkOneSubsliceCoarse(nodes[idx], ord)
		return false
	})
}

func (s *shrinkState) shrinkSubslicesFine() {
	s.shrinkSpanKind(ir.SpanSubslice, func(nodes []ir.SpanNode, idx, ord int) bool {
		s.shrinkOneSubsliceFine(nodes[idx], ord)
		return false
	})
}

func (s *shrinkState) shrinkOneSubsliceCoarse(sp ir.SpanNode, ord int) {
	meta := s.best.MetaAt(sp.Start)
	idxs, ok := DecodeSubsliceIndices(s.best.Events, sp, meta)
	if !ok {
		return
	}
	minL, _, _, _ := meta.SubsliceBounds()
	tryIndices := s.makeSelectionTryFn(sp, ord, &idxs, validSubsliceIndices, EncodeSubsliceSpan, DecodeSubsliceIndices)

	if len(idxs) > minL {
		shrinkSliceLen(s, &idxs, minL, tryIndices)
	}
	if len(idxs) == 0 {
		return
	}
	_ = probeCanonicalPrefix(idxs, tryIndices)
}

func (s *shrinkState) shrinkOneSubsliceFine(sp ir.SpanNode, ord int) {
	meta := s.best.MetaAt(sp.Start)
	idxs, ok := DecodeSubsliceIndices(s.best.Events, sp, meta)
	if !ok || len(idxs) == 0 {
		return
	}
	tryIndices := s.makeSelectionTryFn(sp, ord, &idxs, validSubsliceIndices, EncodeSubsliceSpan, DecodeSubsliceIndices)
	if probeCanonicalPrefix(idxs, tryIndices) {
		return
	}
	// 1. Within-gap leftward binary search (preserving slot ordering and live lo).
	for j := 0; j < len(idxs) && s.used < s.budget; j++ {
		lo := 0
		if j > 0 {
			lo = idxs[j-1] + 1
		}
		hi := idxs[j]
		if lo >= hi {
			continue
		}
		sub := slices.Clone(idxs)
		sub[j] = lo
		if tryIndices(sub) {
			continue
		}
		for lo+1 < hi && j < len(idxs) && s.used < s.budget {
			mid := lo + (hi-lo)/2
			sub := slices.Clone(idxs)
			sub[j] = mid
			if tryIndices(sub) {
				if j < len(idxs) {
					hi = min(mid, idxs[j])
					if j > 0 && idxs[j-1]+1 > lo {
						lo = idxs[j-1] + 1
					}
				}
			} else {
				lo = mid
			}
		}
	}

	// 2. Cross-element leftward jump into unselected gaps < idxs[j-1] for
	//    elements blocked behind a required left neighbor.
	for j := 1; j < len(idxs) && s.used < s.budget; j++ {
		early := idxs[j-1] - (j - 1)
		if early <= 0 {
			continue
		}
		others := removeIndexAt(idxs, j)
		if tryIndices(insertUnselectedAt(others, 0)) {
			continue
		}
		loE, hiE := 0, early
		for loE+1 < hiE && s.used < s.budget {
			midE := loE + (hiE-loE)/2
			candSub := insertUnselectedAt(others, midE)
			if tryIndices(candSub) {
				if !slices.Equal(idxs, candSub) {
					break
				}
				hiE = midE
			} else {
				loE = midE
			}
		}
	}
}

// --- Tier 1 (Coarse), Tier 2 (Fine) & Tier 3 (Normalization & Paired-Delta): SpanPermSlice Shrinking + Canonical Partial-Lehmer Re-Encoding ---

// DecodePartialLehmer decodes partial Lehmer digits (0 <= digits[i] <= n-1-i)
// into a k-element ordered subsequence of distinct indices in [0..n-1],
// clamping k into [0, n], clamping out-of-range digits into [0, n-1-i], and
// defaulting missing trailing digits (including the deterministic n-th slot
// when k == n) to 0.
func DecodePartialLehmer(n, k int, digits []int) []int {
	if n <= 0 || k <= 0 {
		return []int{}
	}
	k = min(k, n)
	buf := make([]int, k, 2*k)
	seq := buf[:k:k]
	taken := buf[k : k : 2*k]
	for i := range k {
		d := 0
		if i < len(digits) {
			d = digits[i]
			if d < 0 {
				d = 0
			} else if maxD := n - 1 - i; d > maxD {
				d = maxD
			}
		}
		val, ins := unselectedSlot(taken, d)
		seq[i] = val
		taken = slices.Insert(taken, ins, val)
	}
	return seq
}

// EncodePartialLehmer encodes an ordered subsequence seq of distinct indices in
// [0..n-1] into its min(len(seq), max(0, n-1)) partial Lehmer digits.
func EncodePartialLehmer(n int, seq []int) []int {
	m := min(len(seq), max(0, n-1))
	if m <= 0 {
		return nil
	}
	d := make([]int, m)
	for i := range m {
		priorSmaller := 0
		si := seq[i]
		for j := range i {
			if seq[j] < si {
				priorSmaller++
			}
		}
		d[i] = si - priorSmaller
	}
	return d
}

func validPermSliceIndices(seq []int, meta EventMeta) bool {
	minL, maxL, permN, ok := meta.PermSliceBounds()
	if !ok || len(seq) < minL || len(seq) > maxL {
		return false
	}
	for i, v := range seq {
		if v < 0 || v >= permN {
			return false
		}
		for j := range i {
			if seq[j] == v {
				return false
			}
		}
	}
	return true
}

// DecodePermSliceIndices decodes the selected ordered subsequence of distinct
// source indices in [0..permN) from a SpanPermSlice's recorded optional length
// and partial Lehmer digit events.
func DecodePermSliceIndices(events []ir.Event, sp ir.SpanNode, meta EventMeta) ([]int, bool) {
	k, permN, pos, end, ok := decodeSelectionHeader(events, sp, meta, ir.SpanPermSlice, metaPermSlice)
	if !ok {
		return nil, false
	}
	wantDigits := min(k, max(0, permN-1))
	var digits []int
	if wantDigits > 0 {
		digits = make([]int, 0, min(wantDigits, end-pos))
	}
	for i := 0; i < wantDigits && pos < end; i++ {
		if events[pos].Kind != ir.EvInt {
			return nil, false
		}
		dv := events[pos].IntVal
		if dv < 0 || dv > int64(permN-1-i) {
			return nil, false
		}
		digits = append(digits, int(dv))
		pos++
	}
	if pos != end || (!sp.Open && len(digits) != wantDigits) {
		return nil, false
	}
	return DecodePartialLehmer(permN, k, digits), true
}

// EncodePermSliceSpan canonically re-encodes an ordered subsequence seq of
// distinct source indices in [0..permN) into a closed SpanPermSlice event
// stream (and aligned EventMeta when withMeta is true) using partial Lehmer
// digits.
func EncodePermSliceSpan(tag string, meta EventMeta, seq []int, withMeta bool) ([]ir.Event, []EventMeta) {
	if !validPermSliceIndices(seq, meta) {
		panic("shrink: EncodePermSliceSpan invalid PermSliceMeta bounds or indices")
	}
	minL, maxL, permN, _ := meta.PermSliceBounds()
	k := len(seq)
	digits := EncodePartialLehmer(permN, seq)
	capN := 2 + len(digits)
	if minL < maxL {
		capN++
	}
	evs := make([]ir.Event, 0, capN)
	var metas []EventMeta
	if withMeta {
		metas = make([]EventMeta, 0, capN)
	}
	appendEv := func(ev ir.Event, m EventMeta) {
		evs = append(evs, ev)
		if withMeta {
			metas = append(metas, m)
		}
	}

	appendEv(ir.PushSpanEvent(ir.SpanPermSlice, tag), meta)
	if minL < maxL {
		appendEv(ir.IntEvent(int64(k)), IntMeta(int64(minL), int64(maxL), defaultIntTarget(int64(minL), int64(maxL))))
	}
	for i, d := range digits {
		appendEv(ir.IntEvent(int64(d)), IntMeta(0, int64(permN-1-i), 0))
	}
	appendEv(ir.PopSpanEvent(), EventMeta{})
	return evs, metas
}

func takenPoolBelow(seq []int, j int) []int {
	target := seq[j]
	var taken []int
	for i, v := range seq {
		if i != j && v < target {
			taken = append(taken, v)
		}
	}
	slices.Sort(taken)
	return taken
}

func (s *shrinkState) shrinkPermSlicesCoarse() {
	s.shrinkSpanKind(ir.SpanPermSlice, func(nodes []ir.SpanNode, idx, ord int) bool {
		s.shrinkOnePermSliceCoarse(nodes[idx], ord)
		return false
	})
}

func (s *shrinkState) shrinkPermSlicesFine() {
	s.shrinkSpanKind(ir.SpanPermSlice, func(nodes []ir.SpanNode, idx, ord int) bool {
		s.shrinkOnePermSliceFine(nodes[idx], ord)
		return false
	})
}

func (s *shrinkState) shrinkPermSlicesOrder() {
	s.shrinkSpanKind(ir.SpanPermSlice, func(nodes []ir.SpanNode, idx, ord int) bool {
		s.shrinkOnePermSliceOrder(nodes[idx], ord)
		return false
	})
}

func (s *shrinkState) shrinkOnePermSliceCoarse(sp ir.SpanNode, ord int) {
	meta := s.best.MetaAt(sp.Start)
	seq, ok := DecodePermSliceIndices(s.best.Events, sp, meta)
	if !ok {
		return
	}
	minL, _, _, _ := meta.PermSliceBounds()
	trySeq := s.makeSelectionTryFn(sp, ord, &seq, validPermSliceIndices, EncodePermSliceSpan, DecodePermSliceIndices)

	if len(seq) > minL {
		shrinkSliceLen(s, &seq, minL, trySeq)
	}
	if len(seq) == 0 {
		return
	}
	_ = probeCanonicalPrefix(seq, trySeq)
}

func (s *shrinkState) shrinkOnePermSliceFine(sp ir.SpanNode, ord int) {
	meta := s.best.MetaAt(sp.Start)
	seq, ok := DecodePermSliceIndices(s.best.Events, sp, meta)
	if !ok || len(seq) == 0 {
		return
	}
	trySeq := s.makeSelectionTryFn(sp, ord, &seq, validPermSliceIndices, EncodePermSliceSpan, DecodePermSliceIndices)

	// Smaller unused pool-index binary search across elements in [0, seq[j]) \ seq.
	for j := 0; j < len(seq) && s.used < s.budget; j++ {
		takenBelow := takenPoolBelow(seq, j)
		hi := seq[j] - len(takenBelow)
		if hi <= 0 {
			continue
		}
		sub := slices.Clone(seq)
		sub[j], _ = unselectedSlot(takenBelow, 0)
		if trySeq(sub) {
			continue
		}
		lo := 0
		for lo+1 < hi && j < len(seq) && s.used < s.budget {
			mid := lo + (hi-lo)/2
			sub := slices.Clone(seq)
			sub[j], _ = unselectedSlot(takenBelow, mid)
			if trySeq(sub) {
				if !slices.Equal(seq, sub) {
					break
				}
				hi = mid
			} else {
				lo = mid
			}
		}
	}
}

func (s *shrinkState) shrinkOnePermSliceOrder(sp ir.SpanNode, ord int) {
	meta := s.best.MetaAt(sp.Start)
	seq, ok := DecodePermSliceIndices(s.best.Events, sp, meta)
	if !ok || len(seq) < 2 {
		return
	}
	trySeq := s.makeSelectionTryFn(sp, ord, &seq, validPermSliceIndices, EncodePermSliceSpan, DecodePermSliceIndices)

	// 1. 1-trial full-sort probe before adjacent inversion swaps.
	if !slices.IsSorted(seq) {
		sorted := slices.Clone(seq)
		slices.Sort(sorted)
		_ = trySeq(sorted)
	}

	// 2. Monotonic adjacent inversion swaps.
	for s.used < s.budget {
		swapped := false
		for j := 0; j+1 < len(seq) && s.used < s.budget; j++ {
			if seq[j] > seq[j+1] {
				sub := slices.Clone(seq)
				sub[j], sub[j+1] = sub[j+1], sub[j]
				if trySeq(sub) {
					swapped = true
				}
			}
		}
		if !swapped {
			break
		}
	}
}

// --- Tier 1 (Coarse) & Tier 3 (Normalization & Paired-Delta): Perm Lehmer-Code Inversion Reduction ---

// DecodeLehmer decodes n-1 Lehmer digits (0 <= d[i] <= n-1-i) into the
// corresponding permutation of [0..n-1].
func DecodeLehmer(digits []int) []int {
	n := len(digits) + 1
	return DecodePartialLehmer(n, n, digits)
}

// EncodeLehmer encodes a permutation of [0..n-1] into its n-1 Lehmer digits.
func EncodeLehmer(perm []int) []int {
	return EncodePartialLehmer(len(perm), perm)
}

func (s *shrinkState) nextPermRange(from int) (start, end int) {
	for i := from; i < len(s.best.Events); {
		if s.best.Events[i].Kind != ir.EvInt || s.best.Meta[i].permGroup() == 0 {
			i++
			continue
		}
		gid := s.best.Meta[i].permGroup()
		j := i + 1
		for j < len(s.best.Events) && s.best.Events[j].Kind == ir.EvInt && s.best.Meta[j].permGroup() == gid {
			j++
		}
		return i, j
	}
	return -1, -1
}

func (s *shrinkState) shrinkPermGroups(fn func(start, end int)) {
	ord := 0
	scanPos := 0
	for s.used < s.budget {
		start, end := s.nextPermRange(scanPos)
		if start < 0 {
			return
		}
		before := s.bestDigest
		fn(start, end)
		ord++
		if s.bestDigest == before {
			scanPos = end
			continue
		}
		scanPos = len(s.best.Events)
		pos := 0
		for seen := 0; ; seen++ {
			st, en := s.nextPermRange(pos)
			if st < 0 {
				return
			}
			if seen == ord {
				scanPos = st
				break
			}
			pos = en
		}
	}
}

func (s *shrinkState) syncPermDigits(start, end int, digits []int) (firstActive, activeLen int, ok bool) {
	if end > len(s.best.Events) {
		return 0, 0, false
	}
	gid := s.best.Meta[start].permGroup()
	if gid == 0 {
		return 0, 0, false
	}
	k := end - start
	firstActive = k
	activeLen = 0
	for i := range k {
		if s.best.Events[start+i].Kind != ir.EvInt || s.best.Meta[start+i].permGroup() != gid {
			return 0, 0, false
		}
		v := clampInt64(s.best.Events[start+i].IntVal, 0, int64(k-i))
		digits[i] = int(v)
		if v > 0 {
			if firstActive == k {
				firstActive = i
			}
			activeLen = i + 1
		}
	}
	return firstActive, activeLen, activeLen > 0
}

func (s *shrinkState) shrinkPermSpans() {
	s.shrinkPermGroups(s.shrinkOnePermSpans)
}

func (s *shrinkState) shrinkPermSwaps() {
	s.shrinkPermGroups(s.shrinkOnePermSwaps)
}

func (s *shrinkState) shrinkOnePermSpans(start, end int) {
	k := end - start
	digits := make([]int, k)
	firstActive, activeLen, ok := s.syncPermDigits(start, end, digits)
	if !ok {
		return
	}

	tryDigits := func(d []int) bool {
		cand := s.scratchCandFromBest()
		for i := range k {
			cand.Events[start+i].IntVal = int64(d[i])
		}
		return s.tryCand(cand)
	}

	// 1. Direct identity probe (all zeros).
	if tryDigits(make([]int, k)) {
		return
	}

	// 2. Suffix-identity binary search over [0, activeLen) preserving lo for O(log k).
	if activeLen >= 2 {
		lo, hi := 0, activeLen
		for lo+1 < hi && s.used < s.budget {
			mid := lo + (hi-lo)/2
			d := slices.Clone(digits)
			for j := mid; j < activeLen; j++ {
				d[j] = 0
			}
			if tryDigits(d) {
				firstActive, activeLen, ok = s.syncPermDigits(start, end, digits)
				if !ok {
					return
				}
				hi = min(mid, activeLen)
			} else {
				lo = mid
			}
		}
	}

	// 3. Prefix-identity binary search over [firstActive, activeLen) preserving hi for O(log k).
	if firstActive < activeLen-1 {
		lo, hi := firstActive, activeLen
		for lo+1 < hi && s.used < s.budget {
			mid := lo + (hi-lo)/2
			d := slices.Clone(digits)
			for j := firstActive; j < mid; j++ {
				d[j] = 0
			}
			if tryDigits(d) {
				firstActive, activeLen, ok = s.syncPermDigits(start, end, digits)
				if !ok {
					return
				}
				lo = max(mid, firstActive)
				hi = min(hi, activeLen)
			} else {
				hi = mid
			}
		}
	}
}

func (s *shrinkState) shrinkOnePermSwaps(start, end int) {
	k := end - start
	digits := make([]int, k)
	_, _, ok := s.syncPermDigits(start, end, digits)
	if !ok {
		return
	}

	tryDigits := func(d []int) bool {
		cand := s.scratchCandFromBest()
		for i := range k {
			cand.Events[start+i].IntVal = int64(d[i])
		}
		return s.tryCand(cand)
	}

	// Monotonic adjacent inversion-eliminating sweep directly in O(1) Lehmer digits
	// (perm[i] > perm[i+1] iff digits[i] > nextD, where swapping sets d'[i] = nextD
	// and d'[i+1] = digits[i] - 1, leaving all other Lehmer digits unchanged).
	for s.used < s.budget {
		swapped := false
		for i := 0; i < k && s.used < s.budget; i++ {
			nextD := 0
			if i+1 < k {
				nextD = digits[i+1]
			}
			if digits[i] > nextD {
				d := slices.Clone(digits)
				d[i] = nextD
				if i+1 < k {
					d[i+1] = digits[i] - 1
				}
				if tryDigits(d) {
					swapped = true
					if _, _, ok = s.syncPermDigits(start, end, digits); !ok {
						return
					}
				}
			}
		}
		if !swapped {
			break
		}
	}
}
