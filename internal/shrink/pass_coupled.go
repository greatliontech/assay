package shrink

import (
	"math"
	"slices"

	"github.com/greatliontech/assay/internal/ir"
)

// --- Tier 2 (Fine): Coupled Equal Scalars and Alphabet-Intersection Sequences ---

func (s *shrinkState) shrinkCoupledEqual() {
	s.shrinkCoupledInts()
	s.shrinkCoupledUints()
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

func (s *shrinkState) shrinkCoupledInts() {
	byVal := make(map[int64][]int)
	var keys []int64
	s.scanNonSelectionEvents(func(i int, ev ir.Event) {
		if !isCoupledScalarInt(s.best, i) {
			return
		}
		if _, ok := byVal[ev.IntVal]; !ok {
			keys = append(keys, ev.IntVal)
		}
		byVal[ev.IntVal] = append(byVal[ev.IntVal], i)
	})
	for _, val := range keys {
		group := byVal[val]
		if len(group) < 2 || s.used >= s.budget {
			continue
		}
		before := s.bestDigest
		s.shrinkIntGroup(group)
		if s.bestDigest == before && len(group) > 2 && len(group) <= 8 {
			for i := 0; i < len(group) && s.used < s.budget; i++ {
				for j := i + 1; j < len(group) && s.used < s.budget; j++ {
					s.shrinkIntGroup([]int{group[i], group[j]})
				}
			}
		}
	}
}

func (s *shrinkState) shrinkIntGroup(group []int) {
	if !s.allKind(group, ir.EvInt) {
		return
	}
	cur := s.best.Events[group[0]].IntVal
	lo := int64(math.MinInt64)
	hi := int64(math.MaxInt64)
	minTgt := int64(math.MaxInt64)
	maxTgt := int64(math.MinInt64)
	for _, idx := range group {
		if s.best.Events[idx].IntVal != cur {
			return
		}
		mn, mx, tg := intDomain(s.best, idx)
		lo = max(lo, mn)
		hi = min(hi, mx)
		minTgt = min(minTgt, tg)
		maxTgt = max(maxTgt, tg)
	}
	if lo > hi {
		return
	}
	minTgt = clampInt64(minTgt, lo, hi)
	maxTgt = clampInt64(maxTgt, lo, hi)
	// Move jointly only when every member moves strictly closer to its own target.
	var tgt int64
	switch {
	case cur > maxTgt:
		tgt = maxTgt
	case cur < minTgt:
		tgt = minTgt
	default:
		return
	}
	tryAll := func(v int64) bool {
		evV := ir.IntEvent(v)
		return s.proposeScalarGroup(group, ir.EvInt, func(idx int) (ir.Event, bool) {
			if !s.isCoupledEligibleInt(idx) {
				return ir.Event{}, false
			}
			mn, mx, _ := intDomain(s.best, idx)
			if v < mn || v > mx {
				return ir.Event{}, false
			}
			return evV, true
		})
	}
	if tryAll(tgt) {
		return
	}
	if cur < 0 && cur > math.MinInt64 && minTgt == 0 && maxTgt == 0 && -cur >= lo && -cur <= hi {
		if tryAll(-cur) {
			cur = -cur
		}
	}
	loB, hiB := tgt, cur
	for s.used < s.budget {
		mid := midpointInt64(loB, hiB)
		if mid == loB || mid == hiB {
			break
		}
		if tryAll(mid) {
			hiB = mid
		} else {
			loB = mid
		}
	}
}

func (s *shrinkState) shrinkCoupledUints() {
	byVal := make(map[uint64][]int)
	var keys []uint64
	s.scanNonSelectionEvents(func(i int, ev ir.Event) {
		if ev.Kind != ir.EvUint {
			return
		}
		if _, ok := byVal[ev.UintVal]; !ok {
			keys = append(keys, ev.UintVal)
		}
		byVal[ev.UintVal] = append(byVal[ev.UintVal], i)
	})
	for _, val := range keys {
		group := byVal[val]
		if len(group) < 2 || s.used >= s.budget {
			continue
		}
		before := s.bestDigest
		s.shrinkUintGroup(group)
		if s.bestDigest == before && len(group) > 2 && len(group) <= 8 {
			for i := 0; i < len(group) && s.used < s.budget; i++ {
				for j := i + 1; j < len(group) && s.used < s.budget; j++ {
					s.shrinkUintGroup([]int{group[i], group[j]})
				}
			}
		}
	}
}

func (s *shrinkState) shrinkUintGroup(group []int) {
	if !s.allKind(group, ir.EvUint) {
		return
	}
	cur := s.best.Events[group[0]].UintVal
	lo := uint64(0)
	hi := uint64(math.MaxUint64)
	minTgt := uint64(math.MaxUint64)
	maxTgt := uint64(0)
	for _, idx := range group {
		if s.best.Events[idx].UintVal != cur {
			return
		}
		mn, mx, tg := uintDomain(s.best, idx)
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
		evV := ir.UintEvent(v)
		return s.proposeScalarGroup(group, ir.EvUint, func(idx int) (ir.Event, bool) {
			mn, mx, _ := uintDomain(s.best, idx)
			if v < mn || v > mx {
				return ir.Event{}, false
			}
			return evV, true
		})
	}
	if tryAll(tgt) {
		return
	}
	loB, hiB := tgt, cur
	for s.used < s.budget {
		mid := midpointUint64(loB, hiB)
		if mid == loB || mid == hiB {
			break
		}
		if tryAll(mid) {
			hiB = mid
		} else {
			loB = mid
		}
	}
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
	if r, ok := rawBitsToRank(bits, commonFlags, rawBits); ok {
		return r, true
	}
	var f float64
	if bits == 32 {
		f = float64(math.Float32frombits(uint32(rawBits)))
	} else {
		f = math.Float64frombits(rawBits)
	}
	if math.IsNaN(f) {
		if isMin {
			return 0, false
		}
		return maxNonNaNRank(bits, commonFlags), true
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
		return maxNonNaNRank(bits, commonFlags), true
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
	curR, ok := rawBitsToRank(bits, commonFlags, rawBits)
	if !ok {
		return
	}
	spaceMax, _ := ir.FloatMaxRank(bits, commonFlags)
	loR, hiR := uint64(0), spaceMax
	for _, idx := range group {
		fl, mnR, mxR := floatDomain(s.best, idx, bits)
		mnBits, _ := rankToRawBits(bits, fl, mnR)
		mxBits, _ := rankToRawBits(bits, fl, mxR)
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
		u, _ := rankToRawBits(bits, commonFlags, r)
		evU := ir.Event{Kind: kind, UintVal: u}
		return s.proposeScalarGroup(group, kind, func(idx int) (ir.Event, bool) {
			fl, mnR, mxR := floatDomain(s.best, idx, bits)
			mr, ok := rawBitsToRank(bits, fl, u)
			if !ok || mr < mnR || mr > mxR {
				return ir.Event{}, false
			}
			return evU, true
		})
	}
	if tryRankAll(tgtR) {
		return
	}
	loB, hiB := tgtR, curR
	for s.used < s.budget {
		mid := midpointUint64(loB, hiB)
		if mid == loB || mid == hiB {
			break
		}
		if tryRankAll(mid) {
			hiB = mid
		} else {
			loB = mid
		}
	}
}

func (s *shrinkState) coupledBytesDomain(group []int) (minL int, shared ir.ByteAlphabet, ok bool) {
	if !s.allKind(group, ir.EvBytes) {
		return 0, ir.ByteAlphabet{}, false
	}
	first := s.best.Events[group[0]].BytesVal
	minL, _, shared = bytesDomain(s.best, group[0])
	for _, idx := range group[1:] {
		if !slices.Equal(s.best.Events[idx].BytesVal, first) {
			return 0, ir.ByteAlphabet{}, false
		}
		mn, _, alpha := bytesDomain(s.best, idx)
		minL = max(minL, mn)
		var okInter bool
		shared, okInter = shared.Intersect(alpha)
		if !okInter {
			return 0, ir.ByteAlphabet{}, false
		}
	}
	return minL, shared, true
}

func (s *shrinkState) coupledRunesDomain(group []int) (minL int, alpha0, shared ir.RuneAlphabet, ok bool) {
	if !s.allKind(group, ir.EvRunes) {
		return 0, ir.RuneAlphabet{}, ir.RuneAlphabet{}, false
	}
	first := s.best.Events[group[0]].StrVal
	minL, _, alpha0 = runesDomain(s.best, group[0])
	shared = alpha0
	for _, idx := range group[1:] {
		if s.best.Events[idx].StrVal != first {
			return 0, ir.RuneAlphabet{}, ir.RuneAlphabet{}, false
		}
		mn, _, alpha := runesDomain(s.best, idx)
		minL = max(minL, mn)
		var okInter bool
		shared, okInter = shared.Intersect(alpha)
		if !okInter {
			return 0, ir.RuneAlphabet{}, ir.RuneAlphabet{}, false
		}
	}
	return minL, alpha0, shared, true
}

func (s *shrinkState) shrinkCoupledBytes() {
	byVal := make(map[string][]int)
	var keys []string
	s.scanNonSelectionEvents(func(i int, ev ir.Event) {
		if ev.Kind != ir.EvBytes || len(ev.BytesVal) == 0 {
			return
		}
		k := string(ev.BytesVal)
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
		minL, shared, ok := s.coupledBytesDomain(group)
		if !ok || !slices.Equal(s.best.Events[group[0]].BytesVal, []byte(key)) {
			continue
		}
		b := []byte(key)
		tryAll := func(next []byte) bool {
			if !s.allKind(group, ir.EvBytes) || len(next) < minL {
				return false
			}
			cand := s.best.Clone()
			for _, idx := range group {
				cand.Events[idx] = ir.BytesEvent(next)
			}
			if s.tryCand(cand) {
				minL, shared, ok = s.coupledBytesDomain(group)
				if ok {
					b = slices.Clone(s.best.Events[group[0]].BytesVal)
				} else {
					b = nil
				}
				return true
			}
			return false
		}
		shrinkSliceLen(s, &b, minL, tryAll)
		for i := 0; i < len(b) && s.used < s.budget; i++ {
			pos := i
			s.binarySearchByteInAlpha(&shared,
				func() (byte, bool) {
					if pos >= len(b) {
						return 0, false
					}
					return b[pos], true
				},
				func(next byte) bool {
					sub := slices.Clone(b)
					sub[pos] = next
					return tryAll(sub)
				},
			)
		}
	}
}

func (s *shrinkState) shrinkCoupledRunes() {
	byVal := make(map[string][]int)
	var keys []string
	s.scanNonSelectionEvents(func(i int, ev ir.Event) {
		if ev.Kind != ir.EvRunes || len(ev.StrVal) == 0 {
			return
		}
		k := ev.StrVal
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
		minL, alpha0, shared, ok := s.coupledRunesDomain(group)
		if !ok || s.best.Events[group[0]].StrVal != key {
			continue
		}
		rs := []rune(key)
		tryAll := func(next []rune) bool {
			if !s.allKind(group, ir.EvRunes) || len(next) < minL {
				return false
			}
			str := string(next)
			cand := s.best.Clone()
			for _, idx := range group {
				cand.Events[idx] = ir.RunesEvent(str)
			}
			if s.tryCand(cand) {
				minL, alpha0, shared, ok = s.coupledRunesDomain(group)
				if ok {
					rs = []rune(s.best.Events[group[0]].StrVal)
				} else {
					rs = nil
				}
				return true
			}
			return false
		}
		shrinkSliceLen(s, &rs, minL, tryAll)
		for i := 0; i < len(rs) && s.used < s.budget; i++ {
			pos := i
			s.binarySearchRuneInSharedAlpha(&alpha0, &shared,
				func() (rune, bool) {
					if pos >= len(rs) {
						return 0, false
					}
					return rs[pos], true
				},
				func(next rune) bool {
					sub := slices.Clone(rs)
					sub[pos] = next
					return tryAll(sub)
				},
			)
		}
	}
}

// --- Tier 3 (Normalization & Paired-Delta): Window-Capped Acyclic i < j Paired-Delta Transfers ---

func (s *shrinkState) shrinkPairedDelta() {
	var intIdxs []int
	var uintIdxs []int
	s.scanNonSelectionEvents(func(i int, ev ir.Event) {
		switch ev.Kind {
		case ir.EvInt:
			if isCoupledScalarInt(s.best, i) {
				intIdxs = append(intIdxs, i)
			}
		case ir.EvUint:
			uintIdxs = append(uintIdxs, i)
		}
	})
	for i := 0; i < len(intIdxs) && s.used < s.budget; i++ {
		for j := i + 1; j < len(intIdxs) && j <= i+pairedDeltaWindow && s.used < s.budget; j++ {
			s.shrinkPairDelta(intIdxs[i], intIdxs[j], ir.EvInt, -1)
			s.shrinkPairDelta(intIdxs[i], intIdxs[j], ir.EvInt, +1)
		}
	}
	for i := 0; i < len(uintIdxs) && s.used < s.budget; i++ {
		for j := i + 1; j < len(uintIdxs) && j <= i+pairedDeltaWindow && s.used < s.budget; j++ {
			s.shrinkPairDelta(uintIdxs[i], uintIdxs[j], ir.EvUint, -1)
			s.shrinkPairDelta(uintIdxs[i], uintIdxs[j], ir.EvUint, +1)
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
		aMn, aMx, aTgt := intDomain(s.best, idx)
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
		cand := s.best.Clone()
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
