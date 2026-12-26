// Package choicetree implements Assay's path-compressed Patricia ChoiceTree,
// disjoint uint64 interval tracking over [0, math.MaxUint64], synchronized
// diagonal boundary search, four-mode Filter/uniqueness rewind state, Swarm
// unexhausted fallback sampling, and MustExhaust contract refusal checks.
//
// All production code maintains zero init() functions and zero non-blank
// package-level variable declarations.
package choicetree

import (
	"math"
	"slices"
)

// Interval represents an inclusive [Lo, Hi] range of exhausted uint64 values.
type Interval struct {
	Lo uint64
	Hi uint64
}

// IntervalSet tracks sorted, disjoint, non-adjacent inclusive uint64 intervals
// supporting O(log m) membership, insertion with coalescing, full-domain checks,
// and collision-free stepping across the full [0, math.MaxUint64] space without
// unsigned overflow or underflow.
type IntervalSet struct {
	spans []Interval
}

func (s *IntervalSet) search(x uint64) (int, bool) {
	return slices.BinarySearchFunc(s.spans, x, func(iv Interval, target uint64) int {
		if target < iv.Lo {
			return 1
		}
		if target > iv.Hi {
			return -1
		}
		return 0
	})
}

// Contains reports whether x is covered by any interval in s.
func (s *IntervalSet) Contains(x uint64) bool {
	_, found := s.search(x)
	return found
}

// Add inserts single value x into s, coalescing adjacent intervals.
func (s *IntervalSet) Add(x uint64) {
	i, found := s.search(x)
	if found {
		return
	}
	n := len(s.spans)
	mergePrev := i > 0 && s.spans[i-1].Hi < math.MaxUint64 && s.spans[i-1].Hi+1 == x
	mergeNext := i < n && s.spans[i].Lo > 0 && x+1 == s.spans[i].Lo
	switch {
	case mergePrev && mergeNext:
		s.spans[i-1].Hi = s.spans[i].Hi
		s.spans = slices.Delete(s.spans, i, i+1)
	case mergePrev:
		s.spans[i-1].Hi = x
	case mergeNext:
		s.spans[i].Lo = x
	default:
		s.spans = slices.Insert(s.spans, i, Interval{Lo: x, Hi: x})
	}
}

// Full reports whether every value in inclusive [domLo, domHi] is covered by s.
// Returns false for inverted domains (domHi < domLo).
func (s *IntervalSet) Full(domLo, domHi uint64) bool {
	if domHi < domLo {
		return false
	}
	i, found := s.search(domLo)
	return found && s.spans[i].Lo <= domLo && s.spans[i].Hi >= domHi
}

// NearestUnexhausted returns x if x is not in s, otherwise the adjacent
// unexhausted value in [domLo, domHi] in O(log m) (stepping right when within
// domHi, else left within domLo), or (0, false) if [domLo, domHi] is full or
// invalid.
func (s *IntervalSet) NearestUnexhausted(x, domLo, domHi uint64) (uint64, bool) {
	if domHi < domLo || x < domLo || x > domHi {
		return 0, false
	}
	i, found := s.search(x)
	if !found {
		return x, true
	}
	iv := s.spans[i]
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
	return slices.Clone(s.spans)
}
