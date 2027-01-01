package shrink

import (
	"math"
	"slices"

	"github.com/greatliontech/assay/internal/ir"
)

// --- Tier 2 (Fine): Coupled Equal Scalars and Alphabet-Intersection Sequences ---

func (s *shrinkState) shrinkCoupledEqual() {
	s.shrinkCoupledOrderedScalars(ir.EvInt)
	s.shrinkCoupledOrderedScalars(ir.EvUint)
	s.shrinkCoupledFloats(32)
	s.shrinkCoupledFloats(64)
	s.shrinkCoupledBytes()
	s.shrinkCoupledRunes()
}

func isCoupledScalarInt(t Tape, idx int) bool {
	return idx >= 0 &&
		idx < len(t.Events) &&
		t.Events[idx].Kind == ir.EvInt &&
		!isStructuralLenEvent(t, idx) &&
		t.MetaAt(idx).permGroup() == 0
}

func (s *shrinkState) isCoupledEligibleInt(idx int) bool {
	if !isCoupledScalarInt(s.best, idx) {
		return false
	}
	_, inSel := s.enclosingOwnedSelectionEnd(idx)
	return !inSel
}

func (s *shrinkState) scanNonSelectionEvents(visit func(idx int, ev ir.Event)) {
	for i := 0; i < len(s.best.Events); i++ {
		ev := s.best.Events[i]
		if ev.Kind == ir.EvPushSpan {
			if skipTo, ok := s.ownedSelectionEndAt(i); ok {
				i = skipTo
			}
			continue
		}
		visit(i, ev)
	}
}

func orderedScalarEvent(kind ir.EventKind, ordVal uint64) ir.Event {
	if kind == ir.EvInt {
		return ir.IntEvent(ir.OrderU64ToInt64(ordVal))
	}
	return ir.UintEvent(ordVal)
}

func (s *shrinkState) shrinkCoupledOrderedScalars(kind ir.EventKind) {
	byVal := make(map[uint64][]int)
	var keys []uint64
	s.scanNonSelectionEvents(func(i int, ev ir.Event) {
		if ev.Kind != kind || (kind == ir.EvInt && !isCoupledScalarInt(s.best, i)) {
			return
		}
		ordVal := ev.UintVal
		if kind == ir.EvInt {
			ordVal = ir.Int64ToOrderU64(ev.IntVal)
		}
		if _, ok := byVal[ordVal]; !ok {
			keys = append(keys, ordVal)
		}
		byVal[ordVal] = append(byVal[ordVal], i)
	})
	for _, val := range keys {
		group := byVal[val]
		if len(group) < 2 || s.used >= s.budget {
			continue
		}
		before := s.bestDigest
		s.shrinkOrderedScalarGroup(group, kind)
		if s.bestDigest == before && len(group) > 2 && len(group) <= 8 {
			for i := 0; i < len(group) && s.used < s.budget; i++ {
				for j := i + 1; j < len(group) && s.used < s.budget; j++ {
					s.shrinkOrderedScalarGroup([]int{group[i], group[j]}, kind)
				}
			}
		}
	}
}

func (s *shrinkState) shrinkOrderedScalarGroup(group []int, kind ir.EventKind) {
	cur, lo, hi, minTgt, ok0 := s.readOrderedU64(group[0], kind)
	if !ok0 {
		return
	}
	maxTgt := minTgt
	for _, idx := range group[1:] {
		v, mn, mx, tg, ok := s.readOrderedU64(idx, kind)
		if !ok || v != cur {
			return
		}
		lo = max(lo, mn)
		hi = min(hi, mx)
		minTgt = min(minTgt, tg)
		maxTgt = max(maxTgt, tg)
	}
	if lo > hi {
		return
	}
	minTgt = clampUint64(minTgt, lo, hi)
	maxTgt = clampUint64(maxTgt, lo, hi)
	// Move jointly only when every member moves strictly closer to its own target.
	var tgt uint64
	switch {
	case cur > maxTgt:
		tgt = maxTgt
	case cur < minTgt:
		tgt = minTgt
	default:
		return
	}
	tryAll := func(v uint64) bool {
		evV := orderedScalarEvent(kind, v)
		return s.proposeScalarGroup(group, kind, func(idx int) (ir.Event, bool) {
			_, mn, mx, _, ok := s.readOrderedU64(idx, kind)
			if !ok || v < mn || v > mx {
				return ir.Event{}, false
			}
			return evV, true
		})
	}
	if tryAll(tgt) {
		return
	}
	if kind == ir.EvInt {
		zeroOrd := ir.Int64ToOrderU64(0)
		if cur < zeroOrd && cur > 0 && minTgt == zeroOrd && maxTgt == zeroOrd {
			posOrd := ir.Int64ToOrderU64(-ir.OrderU64ToInt64(cur))
			if posOrd >= lo && posOrd <= hi && tryAll(posOrd) {
				cur = posOrd
			}
		}
	}
	s.bisectUint64(tgt, cur, tryAll)
}

func (s *shrinkState) shrinkCoupledFloats(bits uint8) {
	kind := ir.EvFloat64
	if bits == 32 {
		kind = ir.EvFloat32
	}
	byBits := make(map[uint64][]int)
	var keys []uint64
	s.scanNonSelectionEvents(func(i int, ev ir.Event) {
		if ev.Kind != kind {
			return
		}
		if _, ok := byBits[ev.UintVal]; !ok {
			keys = append(keys, ev.UintVal)
		}
		byBits[ev.UintVal] = append(byBits[ev.UintVal], i)
	})
	for _, rawBits := range keys {
		group := byBits[rawBits]
		if len(group) < 2 || s.used >= s.budget {
			continue
		}
		s.shrinkFloatGroup(group, bits, kind)
	}
}

// clampFloatBoundInward maps rawBits (from a possibly wider float flag set)
// inward into commonFlags so coupled-float intersections never widen outside
// any member's legal interval (matching internal/ir inward subnormal clamping).
func clampFloatBoundInward(bits uint8, commonFlags ir.FloatFlags, rawBits uint64, isMin bool) (uint64, bool) {
	if r, ok := ir.FloatBitsToRank(bits, rawBits, commonFlags); ok {
		return r, true
	}
	var f float64
	if bits == 32 {
		f = float64(math.Float32frombits(uint32(rawBits)))
	} else {
		f = math.Float64frombits(rawBits)
	}
	maxFiniteOrInf, _ := ir.FloatMaxRank(bits, commonFlags&^ir.FloatNaN)
	if math.IsNaN(f) {
		if isMin {
			return 0, false
		}
		return maxFiniteOrInf, true
	}
	if math.IsInf(f, -1) {
		if isMin {
			return 0, true
		}
		return 0, false
	}
	if math.IsInf(f, +1) {
		if isMin {
			return 0, false
		}
		return maxFiniteOrInf, true
	}
	// Subnormal excluded from commonFlags: clamp inward around subnormal hole.
	negZero, _ := ir.FloatNegZeroRank(bits, commonFlags)
	posZero, _ := ir.FloatPosZeroRank(bits, commonFlags)
	if isMin {
		if math.Signbit(f) {
			return negZero, true
		}
		return posZero + 1, true // +minNormal
	}
	if math.Signbit(f) {
		return negZero - 1, true // -minNormal
	}
	return posZero, true
}

func (s *shrinkState) shrinkFloatGroup(group []int, bits uint8, kind ir.EventKind) {
	if !s.allKind(group, kind) {
		return
	}
	rawBits := s.best.Events[group[0]].UintVal
	commonFlags := ir.FloatSubnormal | ir.FloatInf | ir.FloatNaN
	for _, idx := range group {
		if s.best.Events[idx].UintVal != rawBits {
			return
		}
		fl, _, _ := floatDomain(s.best, idx, bits)
		commonFlags &= fl
	}
	curR, ok := ir.FloatBitsToRank(bits, rawBits, commonFlags)
	if !ok {
		return
	}
	spaceMax, _ := ir.FloatMaxRank(bits, commonFlags)
	loR, hiR := uint64(0), spaceMax
	for _, idx := range group {
		fl, mnR, mxR := floatDomain(s.best, idx, bits)
		mnBits, _ := ir.RankToFloatBits(bits, mnR, fl)
		mxBits, _ := ir.RankToFloatBits(bits, mxR, fl)
		cMin, okMin := clampFloatBoundInward(bits, commonFlags, mnBits, true)
		cMax, okMax := clampFloatBoundInward(bits, commonFlags, mxBits, false)
		if !okMin || !okMax {
			return
		}
		loR = max(loR, cMin)
		hiR = min(hiR, cMax)
	}
	if loR > hiR {
		return
	}
	tgtR, _ := ir.FloatShrinkTargetRank(bits, commonFlags, loR, hiR)
	if curR == tgtR {
		return
	}
	tryRankAll := func(r uint64) bool {
		u, _ := ir.RankToFloatBits(bits, r, commonFlags)
		evU := ir.Event{Kind: kind, UintVal: u}
		return s.proposeScalarGroup(group, kind, func(idx int) (ir.Event, bool) {
			fl, mnR, mxR := floatDomain(s.best, idx, bits)
			mr, ok := ir.FloatBitsToRank(bits, u, fl)
			if !ok || mr < mnR || mr > mxR {
				return ir.Event{}, false
			}
			return evU, true
		})
	}
	if tryRankAll(tgtR) {
		return
	}
	s.bisectUint64(tgtR, curR, tryRankAll)
}

func coupledSeqDomain[A any](
	s *shrinkState,
	group []int,
	kind ir.EventKind,
	eventKey func(ir.Event) string,
	domainAt func(Tape, int) (int, A),
	intersect func(A, A) (A, bool),
) (minL int, alpha0, shared A, ok bool) {
	var zero A
	if !s.allKind(group, kind) {
		return 0, zero, zero, false
	}
	first := eventKey(s.best.Events[group[0]])
	minL, alpha0 = domainAt(s.best, group[0])
	shared = alpha0
	for _, idx := range group[1:] {
		if eventKey(s.best.Events[idx]) != first {
			return 0, zero, zero, false
		}
		mn, alpha := domainAt(s.best, idx)
		minL = max(minL, mn)
		if shared, ok = intersect(shared, alpha); !ok {
			return 0, zero, zero, false
		}
	}
	return minL, alpha0, shared, true
}

func shrinkCoupledSeqs[E comparable, A any](
	s *shrinkState,
	kind ir.EventKind,
	eventKey func(ir.Event) string,
	decodeKey func(string) []E,
	encodeEv func([]E) ir.Event,
	domainAt func(Tape, int) (int, A),
	intersect func(A, A) (A, bool),
	searchElem func(alpha0, shared *A, getCur func() (E, bool), tryCh func(E) bool),
) {
	byVal := make(map[string][]int)
	var keys []string
	s.scanNonSelectionEvents(func(i int, ev ir.Event) {
		if ev.Kind != kind {
			return
		}
		k := eventKey(ev)
		if k == "" {
			return
		}
		if _, ok := byVal[k]; !ok {
			keys = append(keys, k)
		}
		byVal[k] = append(byVal[k], i)
	})
	for _, key := range keys {
		group := byVal[key]
		if len(group) < 2 || s.used >= s.budget {
			continue
		}
		minL, alpha0, shared, ok := coupledSeqDomain(s, group, kind, eventKey, domainAt, intersect)
		if !ok || eventKey(s.best.Events[group[0]]) != key {
			continue
		}
		seq := decodeKey(key)
		tryAll := func(next []E) bool {
			if !s.allKind(group, kind) || len(next) < minL {
				return false
			}
			cand := s.scratchCandFromBest()
			for _, idx := range group {
				cand.Events[idx] = encodeEv(next)
			}
			if s.tryCand(cand) {
				minL, alpha0, shared, ok = coupledSeqDomain(s, group, kind, eventKey, domainAt, intersect)
				if ok {
					seq = decodeKey(eventKey(s.best.Events[group[0]]))
				} else {
					seq = nil
				}
				return true
			}
			return false
		}
		shrinkSliceLen(s, &seq, minL, tryAll)
		for i := 0; i < len(seq) && s.used < s.budget; i++ {
			pos := i
			searchElem(&alpha0, &shared,
				func() (E, bool) {
					var zero E
					if pos >= len(seq) {
						return zero, false
					}
					return seq[pos], true
				},
				func(next E) bool {
					sub := slices.Clone(seq)
					sub[pos] = next
					return tryAll(sub)
				},
			)
		}
	}
}

func (s *shrinkState) shrinkCoupledBytes() {
	shrinkCoupledSeqs(s, ir.EvBytes,
		func(ev ir.Event) string { return string(ev.BytesVal) },
		func(k string) []byte { return []byte(k) },
		ir.BytesEvent,
		func(t Tape, idx int) (int, ir.ByteAlphabet) {
			minL, _, alpha := bytesDomain(t, idx)
			return minL, alpha
		},
		(ir.ByteAlphabet).Intersect,
		func(_, shared *ir.ByteAlphabet, getCur func() (byte, bool), tryCh func(byte) bool) {
			s.binarySearchByteInAlpha(shared, getCur, tryCh)
		},
	)
}

func (s *shrinkState) shrinkCoupledRunes() {
	shrinkCoupledSeqs(s, ir.EvRunes,
		func(ev ir.Event) string { return ev.StrVal },
		func(k string) []rune { return []rune(k) },
		runesSliceEvent,
		func(t Tape, idx int) (int, ir.RuneAlphabet) {
			minL, _, alpha := runesDomain(t, idx)
			return minL, alpha
		},
		(ir.RuneAlphabet).Intersect,
		func(alpha0, shared *ir.RuneAlphabet, getCur func() (rune, bool), tryCh func(rune) bool) {
			s.binarySearchRuneInSharedAlpha(alpha0, shared, getCur, tryCh)
		},
	)
}

// --- Tier 3 (Normalization & Paired-Delta): Window-Capped Acyclic i < j Paired-Delta Transfers ---

func (s *shrinkState) shrinkPairedDelta() {
	var idxs [2][]int
	s.scanNonSelectionEvents(func(i int, ev ir.Event) {
		switch ev.Kind {
		case ir.EvInt:
			if isCoupledScalarInt(s.best, i) {
				idxs[0] = append(idxs[0], i)
			}
		case ir.EvUint:
			idxs[1] = append(idxs[1], i)
		}
	})
	for k, kind := range [2]ir.EventKind{ir.EvInt, ir.EvUint} {
		slots := idxs[k]
		for i := 0; i < len(slots) && s.used < s.budget; i++ {
			for j := i + 1; j < len(slots) && j <= i+pairedDeltaWindow && s.used < s.budget; j++ {
				s.shrinkPairDelta(slots[i], slots[j], kind, -1)
				s.shrinkPairDelta(slots[i], slots[j], kind, +1)
			}
		}
	}
}

func (s *shrinkState) readOrderedU64(idx int, kind ir.EventKind) (val, mn, mx, tgt uint64, ok bool) {
	if !s.isKind(idx, kind) {
		return 0, 0, 0, 0, false
	}
	if kind == ir.EvInt {
		if !s.isCoupledEligibleInt(idx) {
			return 0, 0, 0, 0, false
		}
		aMn, aMx, aTgt := s.bestIntDomain(idx)
		return ir.Int64ToOrderU64(s.best.Events[idx].IntVal), ir.Int64ToOrderU64(aMn), ir.Int64ToOrderU64(aMx), ir.Int64ToOrderU64(aTgt), true
	}
	uMn, uMx, uTgt := uintDomain(s.best, idx)
	return s.best.Events[idx].UintVal, uMn, uMx, uTgt, true
}

func stepOrderedU64(cur, mn, mx, mag uint64, dir int64) (uint64, bool) {
	if cur < mn || cur > mx {
		return 0, false
	}
	if dir > 0 {
		if mag > cur-mn {
			return 0, false
		}
		return cur - mag, true
	}
	if mag > mx-cur {
		return 0, false
	}
	return cur + mag, true
}

// shrinkPairDelta moves ordered draw ia strictly toward its shrink target by d
// while shifting ib by signB*d in overflow-safe order-preserving uint64 space.
func (s *shrinkState) shrinkPairDelta(ia, ib int, kind ir.EventKind, signB int64) {
	aVal, aMn, aMx, aTgt, okA := s.readOrderedU64(ia, kind)
	bVal, bMn, bMx, _, okB := s.readOrderedU64(ib, kind)
	if !okA || !okB || aVal == aTgt || aVal < aMn || aVal > aMx || bVal < bMn || bVal > bMx {
		return
	}
	var dir int64
	var maxMag uint64
	if aVal > aTgt {
		dir = 1
		maxMag = aVal - aTgt
	} else {
		dir = -1
		maxMag = aTgt - aVal
	}
	bDir := dir * signB
	var bHeadroom uint64
	if bDir > 0 {
		bHeadroom = bMx - bVal
	} else {
		bHeadroom = bVal - bMn
	}
	maxMag = min(maxMag, bHeadroom)
	if maxMag == 0 {
		return
	}

	tryMag := func(mag uint64) bool {
		curA, curAMn, curAMx, curATgt, ok1 := s.readOrderedU64(ia, kind)
		curB, curBMn, curBMx, _, ok2 := s.readOrderedU64(ib, kind)
		if !ok1 || !ok2 {
			return false
		}
		newA, fitA := stepOrderedU64(curA, curAMn, curAMx, mag, dir)
		newB, fitB := stepOrderedU64(curB, curBMn, curBMx, mag, -bDir)
		prevDistA := absDiffU64(curA, curATgt)
		if !fitA || !fitB || absDiffU64(newA, curATgt) >= prevDistA {
			return false
		}
		cand := s.scratchCandFromBest()
		if kind == ir.EvInt {
			cand.Events[ia].IntVal = ir.OrderU64ToInt64(newA)
			cand.Events[ib].IntVal = ir.OrderU64ToInt64(newB)
		} else {
			cand.Events[ia].UintVal = newA
			cand.Events[ib].UintVal = newB
		}
		return s.tryCand(cand)
	}

	if tryMag(maxMag) {
		return
	}
	hi := maxMag
	for hi > 1 && s.used < s.budget {
		mid := hi / 2
		if tryMag(mid) {
			hi -= mid
		} else {
			hi = mid
		}
	}
}
