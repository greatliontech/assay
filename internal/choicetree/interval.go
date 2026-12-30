// Package choicetree implements Assay's path-compressed Patricia ChoiceTree,
// disjoint uint64 interval tracking over [0, math.MaxUint64], synchronized
// diagonal boundary search, four-mode Filter/uniqueness rewind state, Swarm
// unexhausted fallback sampling, and MustExhaust contract refusal checks.
//
// All production code maintains zero init() functions and zero non-blank
// package-level variable declarations.
package choicetree

import "slices"

const maxBlockSpans = 128

// Interval represents an inclusive [Lo, Hi] range of exhausted uint64 values.
type Interval struct {
	Lo uint64
	Hi uint64
}

type intervalBlock struct {
	maxHi uint64
	spans []Interval
}

// IntervalSet tracks sorted, disjoint, non-adjacent inclusive uint64 intervals
// in segmented sorted blocks supporting O(log m) membership, insertion with
// cross-block coalescing, full-domain checks, and collision-free stepping
// across the full [0, math.MaxUint64] space without unsigned overflow,
// underflow, or O(m) full-set shifting.
type IntervalSet struct {
	blocks []intervalBlock
}

func (s *IntervalSet) locate(x uint64) (bi, si int, found bool) {
	lo, hi := 0, len(s.blocks)
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if s.blocks[mid].maxHi < x {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	if lo == len(s.blocks) {
		return lo, 0, false
	}
	spans := s.blocks[lo].spans
	slo, shi := 0, len(spans)
	for slo < shi {
		mid := int(uint(slo+shi) >> 1)
		if spans[mid].Hi < x {
			slo = mid + 1
		} else {
			shi = mid
		}
	}
	return lo, slo, x >= spans[slo].Lo
}

// Contains reports whether x is covered by any interval in s.
func (s *IntervalSet) Contains(x uint64) bool {
	_, _, found := s.locate(x)
	return found
}

// Add inserts single value x into s, coalescing adjacent intervals within and
// across block boundaries and splitting full blocks.
func (s *IntervalSet) Add(x uint64) {
	bi, si, found := s.locate(x)
	if found {
		return
	}
	nb := len(s.blocks)
	if nb == 0 {
		s.blocks = []intervalBlock{{
			maxHi: x,
			spans: []Interval{{Lo: x, Hi: x}},
		}}
		return
	}

	var pbi, psi int
	hasPrev := false
	if bi == nb {
		pbi = nb - 1
		psi = len(s.blocks[pbi].spans) - 1
		hasPrev = true
	} else if si > 0 {
		pbi = bi
		psi = si - 1
		hasPrev = true
	} else if bi > 0 {
		pbi = bi - 1
		psi = len(s.blocks[pbi].spans) - 1
		hasPrev = true
	}

	hasNext := bi < nb
	mergePrev := hasPrev && s.blocks[pbi].spans[psi].Hi+1 == x
	mergeNext := hasNext && x+1 == s.blocks[bi].spans[si].Lo

	switch {
	case mergePrev && mergeNext:
		newHi := s.blocks[bi].spans[si].Hi
		s.blocks[pbi].spans[psi].Hi = newHi
		if pbi != bi {
			s.blocks[pbi].maxHi = newHi
		}
		if len(s.blocks[bi].spans) == 1 {
			s.blocks = slices.Delete(s.blocks, bi, bi+1)
		} else {
			s.blocks[bi].spans = slices.Delete(s.blocks[bi].spans, si, si+1)
		}
	case mergePrev:
		s.blocks[pbi].spans[psi].Hi = x
		if psi == len(s.blocks[pbi].spans)-1 {
			s.blocks[pbi].maxHi = x
		}
	case mergeNext:
		s.blocks[bi].spans[si].Lo = x
	default:
		targetBi := bi
		if bi == nb {
			targetBi = nb - 1
			s.blocks[targetBi].spans = append(s.blocks[targetBi].spans, Interval{Lo: x, Hi: x})
			s.blocks[targetBi].maxHi = x
		} else {
			s.blocks[bi].spans = slices.Insert(s.blocks[bi].spans, si, Interval{Lo: x, Hi: x})
		}
		if len(s.blocks[targetBi].spans) > maxBlockSpans {
			spans := s.blocks[targetBi].spans
			mid := len(spans) / 2
			rightSpans := slices.Clone(spans[mid:])
			leftSpans := spans[:mid:mid]
			s.blocks[targetBi] = intervalBlock{
				maxHi: leftSpans[len(leftSpans)-1].Hi,
				spans: leftSpans,
			}
			s.blocks = slices.Insert(s.blocks, targetBi+1, intervalBlock{
				maxHi: rightSpans[len(rightSpans)-1].Hi,
				spans: rightSpans,
			})
		}
	}
}

// Full reports whether every value in inclusive [domLo, domHi] is covered by s.
// Returns false for inverted domains (domHi < domLo).
func (s *IntervalSet) Full(domLo, domHi uint64) bool {
	if domHi < domLo {
		return false
	}
	bi, si, found := s.locate(domLo)
	return found && s.blocks[bi].spans[si].Hi >= domHi
}

// NearestUnexhausted returns x if x is not in s, otherwise the adjacent
// unexhausted value in [domLo, domHi] in O(log m) (stepping right when within
// domHi, else left within domLo), or (0, false) if [domLo, domHi] is full or
// invalid.
func (s *IntervalSet) NearestUnexhausted(x, domLo, domHi uint64) (uint64, bool) {
	if domHi < domLo || x < domLo || x > domHi {
		return 0, false
	}
	bi, si, found := s.locate(x)
	if !found {
		return x, true
	}
	iv := s.blocks[bi].spans[si]
	if iv.Hi < domHi {
		return iv.Hi + 1, true
	}
	if iv.Lo > domLo {
		return iv.Lo - 1, true
	}
	return 0, false
}

// Spans returns a defensive clone of the coalesced disjoint intervals in s.
func (s *IntervalSet) Spans() []Interval {
	total := 0
	for i := range s.blocks {
		total += len(s.blocks[i].spans)
	}
	if total == 0 {
		return nil
	}
	out := make([]Interval, 0, total)
	for i := range s.blocks {
		out = append(out, s.blocks[i].spans...)
	}
	return out
}
