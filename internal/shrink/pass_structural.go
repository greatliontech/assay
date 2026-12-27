package shrink

import (
	"slices"

	"github.com/greatliontech/assay/internal/ir"
)

// --- Pass 1A: Two-Tier SpanRecursive Subtree Lifting ---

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
					prevLen := len(s.best.Events)
					cand := ReplaceSpan(s.best, parent, child)
					if len(cand.Events) < prevLen && s.tryCandCheck(cand, func(rec Tape) bool {
						return len(rec.Events) < prevLen
					}) {
						return true
					}
				}
			}
			return false
		})
	}
}

// --- Pass 1B & Pass 5A: SpanCollection (lengths in Pass 1B; dedup & swaps in Pass 5A) ---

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

func (s *shrinkState) extractCollectionElems(nodes []ir.SpanNode, col ir.SpanNode) []ir.SpanNode {
	var elems []ir.SpanNode
	for _, chIdx := range col.Children {
		ch := nodes[chIdx]
		if ch.Kind == ir.SpanElement || ch.Kind == ir.SpanAction {
			elems = append(elems, ch)
		}
	}
	return elems
}

func (s *shrinkState) resyncCollectionElems(ord int) []ir.SpanNode {
	nodes, found, ok := s.findSpanByOrd(ir.SpanCollection, ord)
	if !ok {
		return nil
	}
	return s.extractCollectionElems(nodes, nodes[found])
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

	elems := s.extractCollectionElems(nodes, col)
	n := len(elems)
	if n == 0 {
		return
	}

	mn := int64(0)
	mx := int64(0)
	minLen := n
	if lenIdx >= 0 {
		mn, mx, _ = intDomain(s.best, lenIdx)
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
			hasMeta := s.best.HasMeta()
			prevLen := len(s.best.Events)
			totalEv := 0
			if lenIdx >= 0 {
				totalEv = 1
			}
			for _, el := range keep {
				totalEv += el.End - el.Start
			}
			evs := make([]ir.Event, 0, totalEv)
			var metas []EventMeta
			if hasMeta {
				metas = make([]EventMeta, 0, totalEv)
			}
			baseTargetLen := max(int64(len(keep)), mn)
			if lenIdx >= 0 {
				lenEv := s.best.Events[lenIdx]
				lenEv.IntVal = baseTargetLen
				evs = append(evs, lenEv)
				if hasMeta {
					metas = append(metas, s.best.Meta[lenIdx])
				}
			}
			for _, el := range keep {
				evs = append(evs, s.best.Events[el.Start:el.End]...)
				if hasMeta {
					metas = append(metas, s.best.Meta[el.Start:el.End]...)
				}
			}
			cand := Splice(s.best, bodyStart, bodyEnd, evs, metas)
			acceptOpenPrefix := func(rec Tape) bool {
				return len(rec.Events) < prevLen
			}
			var ok bool
			if col.Open {
				// Prevent non-aborting adaptive replay from padding an open prefix back out.
				ok = s.tryCandCheck(cand, acceptOpenPrefix)
			} else {
				ok = s.tryCand(cand)
			}
			if !ok && col.Open && lenIdx >= 0 && s.best.Events[lenIdx].IntVal > int64(len(elems)) {
				// When an open prefix aborted before pushing child #len(elems) (such as a Driver
				// Pre(&m) panic at step k < n after k closed SpanActions), probe len(keep)+1 so
				// replay still enters the next step's precondition after deleting setup actions.
				stepPastLen := int64(len(keep)) + 1
				if stepPastLen > baseTargetLen && stepPastLen <= mx {
					cand.Events[bodyStart].IntVal = stepPastLen
					ok = s.tryCandCheck(cand, acceptOpenPrefix)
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
					mn, mx, _ = intDomain(s.best, lenIdx)
					minLen = int(clampInt64(mn, 0, int64(len(elems))))
				}
				return true
			}
			nodes2, found, okFind := s.findSpanByOrd(ir.SpanCollection, ord)
			if !okFind {
				elems = nil
				return true
			}
			col = nodes2[found]
			bodyStart = col.Start + 1
			bodyEnd = spanBodyEnd(col)
			lenIdx = -1
			if bodyStart < bodyEnd && s.best.Events[bodyStart].Kind == ir.EvInt {
				lenIdx = bodyStart
			}
			elems = s.extractCollectionElems(nodes2, col)
			mn, mx = 0, 0
			minLen = len(elems)
			if lenIdx >= 0 {
				mn, mx, _ = intDomain(s.best, lenIdx)
				minLen = int(clampInt64(mn, 0, int64(len(elems))))
			}
			return true
		}
		shrinkSliceLen(s, &elems, effectiveMin, trySubset)
	}
}

// acceptCollectionOrder verifies post-replay monotonicity for Pass 5A
// deduplication and adjacent swap moves whenever adaptive replay diverges
// (recDig != dig), ensuring padding/clamping/truncation never commits a
// regressed or equal-destination element.
func (s *shrinkState) acceptCollectionOrder(ord, dstIdx int, prevBest Tape, prevElems []ir.SpanNode) func(Tape) bool {
	return func(rec Tape) bool {
		recNodes, idx, ok := findSpanInEventsByOrd(rec.Events, ir.SpanCollection, ord)
		if !ok {
			return len(rec.Events) < len(prevBest.Events)
		}
		recElems := s.extractCollectionElems(recNodes, recNodes[idx])
		if len(recElems) != len(prevElems) {
			return len(recElems) < len(prevElems)
		}
		for k := 0; k <= dstIdx; k++ {
			recEv, _ := balanceSpanSlice(rec, recElems[k], true)
			prevEv, prevMeta := balanceSpanSlice(prevBest, prevElems[k], true)
			if c := compareEventSlices(recEv, prevEv, prevMeta); c != 0 {
				return c < 0
			}
		}
		return false
	}
}

func (s *shrinkState) shrinkOneCollectionOrder(nodes []ir.SpanNode, col ir.SpanNode, ord int) {
	elems := s.extractCollectionElems(nodes, col)
	if len(elems) < 2 {
		return
	}

	// 1. Monotonic element deduplication (replace destination element only when
	//    the incoming element is strictly smaller under the destination slot's
	//    own metadata AND post-replay Recorded strictly improves the slot).
	for i := 0; i < len(elems) && s.used < s.budget; i++ {
		ei, mi := balanceSpanSlice(s.best, elems[i], true)
		for j := i + 1; i < len(elems) && j < min(len(elems), i+1+dedupElemWindow) && s.used < s.budget; j++ {
			ej, mj := balanceSpanSlice(s.best, elems[j], true)
			replaced := compareEventSlices(ei, ej, mj) < 0 &&
				s.tryCandCheck(ReplaceSpan(s.best, elems[j], elems[i]), s.acceptCollectionOrder(ord, j, s.best, elems))
			if !replaced && s.used < s.budget && compareEventSlices(ej, ei, mi) < 0 {
				replaced = s.tryCandCheck(ReplaceSpan(s.best, elems[i], elems[j]), s.acceptCollectionOrder(ord, i, s.best, elems))
			}
			if replaced {
				elems = s.resyncCollectionElems(ord)
				if i < len(elems) {
					ei, mi = balanceSpanSlice(s.best, elems[i], true)
				}
			}
		}
	}

	// 2. Monotonic adjacent element swaps moving a strictly smaller element
	//    under the left slot's metadata leftward (strictly decreasing the
	//    lexicographic slot-target key post-replay; never swap an Open trailing element).
	for s.used < s.budget {
		swapped := false
		for i := 0; i+1 < len(elems) && s.used < s.budget; i++ {
			if elems[i].Open || elems[i+1].Open {
				continue
			}
			ei := s.best.Events[elems[i].Start:elems[i].End]
			ej := s.best.Events[elems[i+1].Start:elems[i+1].End]
			var mi []EventMeta
			if s.best.HasMeta() {
				mi = s.best.Meta[elems[i].Start:elems[i].End]
			}
			if compareEventSlices(ej, ei, mi) < 0 {
				if s.tryCandCheck(SwapRanges(s.best, elems[i].Start, elems[i].End, elems[i+1].Start, elems[i+1].End),
					s.acceptCollectionOrder(ord, i, s.best, elems)) {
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
						elems = s.resyncCollectionElems(ord)
					}
				}
			}
		}
		if !swapped {
			break
		}
	}
}

// --- Pass 1C: SpanSubslice Index-Set Shrinking + Canonical Knuth-S Re-Encoding ---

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

// DecodeSubsliceIndices decodes the sorted selected source indices [0..subN)
// from a SpanSubslice's recorded length and Knuth Algorithm S skip-coin events.
func DecodeSubsliceIndices(events []ir.Event, sp ir.SpanNode, meta EventMeta) ([]int, bool) {
	minL, maxL, subN, ok := meta.SubsliceBounds()
	if !ok || sp.Kind != ir.SpanSubslice || sp.Start < 0 || sp.End > len(events) {
		return nil, false
	}
	end := spanBodyEnd(sp)
	if sp.Start >= end || events[sp.Start].Kind != ir.EvPushSpan || events[sp.Start].SpanKind != ir.SpanSubslice {
		return nil, false
	}
	if !sp.Open && events[sp.End-1].Kind != ir.EvPopSpan {
		return nil, false
	}
	pos := sp.Start + 1
	k := minL
	if minL < maxL {
		if pos >= end || events[pos].Kind != ir.EvInt {
			return nil, false
		}
		kv := events[pos].IntVal
		if kv < int64(minL) || kv > int64(maxL) {
			return nil, false
		}
		k = int(kv)
		pos++
	}
	if k == 0 {
		return []int{}, true
	}
	idxs := make([]int, 0, k)
	rem := k
	for i := 0; i < subN && rem > 0; i++ {
		avail := subN - i
		if avail == rem {
			for j := i; j < subN; j++ {
				idxs = append(idxs, j)
			}
			rem = 0
			break
		}
		take := true
		if pos < end {
			if events[pos].Kind != ir.EvBool {
				return nil, false
			}
			take = !events[pos].BoolVal
			pos++
		}
		if take {
			idxs = append(idxs, i)
			rem--
		}
	}
	return idxs, rem == 0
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

// insertUnselectedAt maps rank (0-indexed among non-negative integers absent
// from strictly increasing sorted) to its unselected index u and returns a new
// strictly increasing slice of length len(sorted)+1 containing sorted U {u}.
func insertUnselectedAt(sorted []int, rank int) []int {
	u := rank
	ins := 0
	for ins < len(sorted) && sorted[ins] <= u {
		u++
		ins++
	}
	out := make([]int, len(sorted)+1)
	copy(out[:ins], sorted[:ins])
	out[ins] = u
	copy(out[ins+1:], sorted[ins:])
	return out
}

func (s *shrinkState) shrinkSubslices() {
	s.shrinkSpanKind(ir.SpanSubslice, func(nodes []ir.SpanNode, idx, ord int) bool {
		s.shrinkOneSubslice(nodes[idx], ord)
		return false
	})
}

func (s *shrinkState) shrinkOneSubslice(sp ir.SpanNode, ord int) {
	meta := s.best.MetaAt(sp.Start)
	idxs, ok := DecodeSubsliceIndices(s.best.Events, sp, meta)
	if !ok {
		return
	}
	minL, _, _, _ := meta.SubsliceBounds()
	tryIndices := func(sub []int) bool {
		if !validSubsliceIndices(sub, meta) {
			return false
		}
		evs, metas := EncodeSubsliceSpan(sp.Tag, meta, sub, s.best.HasMeta())
		cand := Splice(s.best, sp.Start, sp.End, evs, metas)
		if !s.tryCand(cand) {
			return false
		}
		if s.bestDigest == s.lastCandDigest {
			sp.End = sp.Start + len(evs)
		} else {
			nodes, found, okFind := s.findSpanByOrd(ir.SpanSubslice, ord)
			if !okFind {
				idxs = nil
				return true
			}
			sp = nodes[found]
		}
		meta = s.best.MetaAt(sp.Start)
		if decoded, okDec := DecodeSubsliceIndices(s.best.Events, sp, meta); okDec {
			idxs = decoded
		} else {
			idxs = nil
		}
		return true
	}

	// 1. Length reduction down to minL in-place.
	if len(idxs) > minL {
		shrinkSliceLen(s, &idxs, minL, tryIndices)
	}
	if len(idxs) == 0 {
		return
	}

	// 2. Monotonic leftward index shift toward 0..k-1 across all unselected
	//    indices < idxs[j] (jumping across required elements while preserving
	//    binary-search lo).
	if idxs[len(idxs)-1] != len(idxs)-1 {
		canon := make([]int, len(idxs))
		for i := range canon {
			canon[i] = i
		}
		if tryIndices(canon) {
			return
		}
	}
	// 2A. Within-gap leftward binary search (preserving slot ordering and live lo).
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

	// 2B. Cross-element leftward jump into unselected gaps < idxs[j-1] for
	//     elements blocked behind a required left neighbor.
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

// --- Pass 2 & Pass 5B: Perm Lehmer-Code Inversion Reduction ---

// DecodeLehmer decodes n-1 Lehmer digits (0 <= d[i] <= n-1-i) into the
// corresponding permutation of [0..n-1] matching REQ-gen-collections (perm).
func DecodeLehmer(digits []int) []int {
	n := len(digits) + 1
	pool := make([]int, n)
	for i := range n {
		pool[i] = i
	}
	perm := make([]int, n)
	for i, d := range digits {
		if d < 0 {
			d = 0
		}
		if d >= len(pool) {
			d = len(pool) - 1
		}
		perm[i] = pool[d]
		pool = slices.Delete(pool, d, d+1)
	}
	perm[n-1] = pool[0]
	return perm
}

// EncodeLehmer encodes a permutation of [0..n-1] into its n-1 Lehmer digits.
func EncodeLehmer(perm []int) []int {
	if len(perm) <= 1 {
		return nil
	}
	d := make([]int, len(perm)-1)
	for i := range d {
		inv := 0
		for j := i + 1; j < len(perm); j++ {
			if perm[j] < perm[i] {
				inv++
			}
		}
		d[i] = inv
	}
	return d
}

func (s *shrinkState) nextPermRange(from int) (start, end int) {
	for i := from; i < len(s.best.Events); {
		if s.best.Events[i].Kind != ir.EvInt || s.best.Meta[i].aux == 0 {
			i++
			continue
		}
		gid := s.best.Meta[i].aux
		j := i + 1
		for j < len(s.best.Events) && s.best.Events[j].Kind == ir.EvInt && s.best.Meta[j].aux == gid {
			j++
		}
		return i, j
	}
	return -1, -1
}

func (s *shrinkState) shrinkPermGroups(fn func(start, end int)) {
	ord := 0
	scanPos := 0
	for s.used < s.budget && s.best.HasMeta() {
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
		if !s.best.HasMeta() {
			return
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
	if !s.best.HasMeta() || end > len(s.best.Events) {
		return 0, 0, false
	}
	gid := s.best.Meta[start].aux
	if gid == 0 {
		return 0, 0, false
	}
	k := end - start
	firstActive = k
	activeLen = 0
	for i := range k {
		if s.best.Events[start+i].Kind != ir.EvInt || s.best.Meta[start+i].aux != gid {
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
		cand := s.best.Clone()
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
		cand := s.best.Clone()
		for i := range k {
			cand.Events[start+i].IntVal = int64(d[i])
		}
		return s.tryCand(cand)
	}

	// Monotonic adjacent inversion-eliminating sweep directly in O(1) Lehmer digits
	// (perm[i] > perm[i+1] iff digits[i] > nextD; swapping sets d'[i] = nextD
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
