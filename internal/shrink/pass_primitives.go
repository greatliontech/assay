package shrink

import (
	"cmp"
	"math"
	mathbits "math/bits"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/ir"
)

const choiceLinearThreshold = 12

func samePositiveChoiceArms(a, b []uint32) bool {
	if len(a) != len(b) {
		return false
	}
	for i, wa := range a {
		if (wa > 0) != (b[i] > 0) {
			return false
		}
	}
	return true
}

func lowestPositiveChoiceArm(weights []uint32) (uint64, bool) {
	if len(weights) == 0 {
		return 0, true
	}
	firstPos, count := ir.PositiveArms(weights)
	if count == 0 {
		return 0, false
	}
	return uint64(firstPos), true
}

func precedingPositiveArms(cur uint64, weights []uint32) (uint64, func(uint64) uint64) {
	if len(weights) == 0 {
		return cur, func(k uint64) uint64 { return k }
	}
	limit := min(cur, uint64(len(weights)))
	pos := make([]uint64, 0, limit)
	for alt := range limit {
		if weights[alt] > 0 {
			pos = append(pos, alt)
		}
	}
	return uint64(len(pos)), func(k uint64) uint64 { return pos[k] }
}

func deadBranchBodyRange(t Tape, closeAt []int, idx int, cur, alt uint64) (pruneStart, pruneEnd int, prune bool) {
	if alt == cur || idx < 0 || idx+1 >= len(t.Events) || t.MetaAt(idx).IsLeafChoice() {
		return 0, 0, false
	}
	next := t.Events[idx+1]
	if next.Kind != ir.EvPushSpan || next.SpanKind != ir.SpanBranch || next.Tag != strconv.FormatUint(cur, 10) {
		return 0, 0, false
	}
	bodyStart := idx + 2
	bodyEnd := len(t.Events)
	if closeIdx := closeAt[idx+1]; closeIdx > 0 {
		bodyEnd = closeIdx
	}
	if bodyStart >= bodyEnd {
		return 0, 0, false
	}
	return bodyStart, bodyEnd, true
}

func (s *shrinkState) buildChoiceCand(idx int, alt uint64) Tape {
	cur := s.best.Events[idx].UintVal
	var cand Tape
	if pStart, pEnd, ok := deadBranchBodyRange(s.best, s.getSpanEnds(), idx, cur, alt); ok {
		cand = DeleteRange(s.best, pStart, pEnd)
	} else {
		cand = s.scratchCandFromBest()
	}
	cand.Events[idx].UintVal = alt
	return cand
}

func isBytesAtTarget(b []byte, minL int, tgt byte) bool {
	if len(b) != minL {
		return false
	}
	for _, ch := range b {
		if ch != tgt {
			return false
		}
	}
	return true
}

func isRunesAtTarget(s string, minL int, tgt rune) bool {
	var buf [utf8.UTFMax]byte
	w := utf8.EncodeRune(buf[:], tgt)
	if len(s) != minL*w {
		return false
	}
	pat := string(buf[:w])
	for i := 0; i < len(s); i += w {
		if s[i:i+w] != pat {
			return false
		}
	}
	return true
}

// --- Coarse Step 4: In-Place Whole-Span Target Reset ---

func isWholeResetSpan(t Tape, nodes []ir.SpanNode, idx int) bool {
	nd := nodes[idx]
	switch nd.Kind {
	case ir.SpanDraw:
		return true
	case ir.SpanElement:
		return nd.Parent <= 0 ||
			nodes[nd.Parent].Kind != ir.SpanCollection ||
			!t.MetaAt(nodes[nd.Parent].Start).IsUniqueCollection()
	case ir.SpanBranch:
		return nd.Parent > 0 && nodes[nd.Parent].Kind == ir.SpanAction
	default:
		return false
	}
}

func (s *shrinkState) shrinkWholeSpanTargets() {
	s.shrinkSpansWhere(
		func(nodes []ir.SpanNode, idx int) bool {
			return isWholeResetSpan(s.best, nodes, idx)
		},
		func(nodes []ir.SpanNode, idx, _ int) bool {
			cand, ok := s.buildWholeSpanResetCand(nodes[idx])
			return ok && s.tryCand(cand)
		},
	)
}

func (s *shrinkState) buildWholeSpanResetCand(nd ir.SpanNode) (Tape, bool) {
	bodyStart := nd.Start + 1
	bodyEnd := spanBodyEnd(nd)
	if bodyStart >= bodyEnd {
		return Tape{}, false
	}
	closeAt := s.getSpanEnds()
	outEvs := make([]ir.Event, 0, bodyEnd-bodyStart)
	outMeta := make([]EventMeta, 0, bodyEnd-bodyStart)
	changedCount := 0

	for i := bodyStart; i < bodyEnd; i++ {
		ev := s.best.Events[i]
		meta := s.best.Meta[i]
		switch ev.Kind {
		case ir.EvPushSpan:
			if isOwnedSelectionPush(s.best, i) || (ev.SpanKind == ir.SpanCollection && meta.IsUniqueCollection()) {
				subEnd := bodyEnd
				if closeAt[i] > 0 {
					subEnd = closeAt[i] + 1
				}
				outEvs = append(outEvs, s.best.Events[i:subEnd]...)
				outMeta = append(outMeta, s.best.Meta[i:subEnd]...)
				i = subEnd - 1
				continue
			}
		case ir.EvBool:
			if ev.BoolVal {
				ev = ir.BoolEvent(false)
				changedCount++
			}
		case ir.EvInt:
			if !isStructuralLenEvent(s.best, i) && meta.permGroup() == 0 {
				_, _, tgt := s.bestIntDomain(i)
				resetEv := ir.IntEvent(tgt)
				if compareEvents(resetEv, ev, meta) < 0 {
					ev = resetEv
					changedCount++
				}
			}
		case ir.EvUint:
			_, _, tgt := uintDomain(s.best, i)
			resetEv := ir.UintEvent(tgt)
			if compareEvents(resetEv, ev, meta) < 0 {
				ev = resetEv
				changedCount++
			}
		case ir.EvFloat32, ir.EvFloat64:
			bits := uint8(64)
			if ev.Kind == ir.EvFloat32 {
				bits = 32
			}
			flags, _, _, curR, tgtR := floatCurAndTargetRank(s.best, i, bits)
			if curR != tgtR {
				tgtBits, _ := ir.RankToFloatBits(bits, tgtR, flags)
				resetEv := ir.Event{Kind: ev.Kind, UintVal: tgtBits}
				if compareEvents(resetEv, ev, meta) < 0 {
					ev = resetEv
					changedCount++
				}
			}
		case ir.EvBytes:
			minL, _, alpha := bytesDomain(s.best, i)
			tgtB := alpha.Target()
			if !isBytesAtTarget(ev.BytesVal, minL, tgtB) {
				buf := make([]byte, minL)
				for j := range buf {
					buf[j] = tgtB
				}
				resetEv := ir.BytesEvent(buf)
				if compareEvents(resetEv, ev, meta) < 0 {
					ev = resetEv
					changedCount++
				}
			}
		case ir.EvRunes:
			minL, _, alpha := runesDomain(s.best, i)
			tgtR := alpha.Target()
			if !isRunesAtTarget(ev.StrVal, minL, tgtR) {
				resetEv := ir.RunesEvent(strings.Repeat(string(tgtR), minL))
				if compareEvents(resetEv, ev, meta) < 0 {
					ev = resetEv
					changedCount++
				}
			}
		case ir.EvChoice:
			if firstPos, ok := lowestPositiveChoiceArm(meta.choiceWeights); ok {
				resetEv := ir.ChoiceEvent(firstPos)
				if compareEvents(resetEv, ev, meta) < 0 {
					cur := ev.UintVal
					outEvs = append(outEvs, resetEv)
					outMeta = append(outMeta, meta)
					changedCount++
					if _, pEnd, prune := deadBranchBodyRange(s.best, closeAt, i, cur, firstPos); prune {
						outEvs = append(outEvs, s.best.Events[i+1])
						outMeta = append(outMeta, s.best.Meta[i+1])
						if closeAt[i+1] > 0 {
							outEvs = append(outEvs, s.best.Events[pEnd])
							outMeta = append(outMeta, s.best.Meta[pEnd])
							i = pEnd
						} else {
							i = pEnd - 1
						}
					}
					continue
				}
			}
		}
		outEvs = append(outEvs, ev)
		outMeta = append(outMeta, meta)
	}

	if changedCount < 2 {
		return Tape{}, false
	}
	return Splice(s.best, bodyStart, bodyEnd, outEvs, outMeta), true
}

// --- Shared Forward Primitive Slot Walker ---

func (s *shrinkState) walkPrimitiveSlots(visit func(idx int, ev ir.Event)) {
	for i := 0; i < len(s.best.Events) && s.used < s.budget; i++ {
		before := s.bestDigest
		ev := s.best.Events[i]
		if ev.Kind == ir.EvPushSpan {
			if skipTo, ok := s.ownedSelectionEndAt(i); ok {
				i = skipTo
			}
			continue
		}
		visit(i, ev)
		if s.bestDigest != before && i < len(s.best.Events) {
			if skipTo, ok := s.enclosingOwnedSelectionEnd(i); ok {
				i = skipTo
			}
		}
	}
}

// --- Coarse Step 5: Control, Sequence-Length, and 1-Probe Scalar Target Sweep ---

func (s *shrinkState) shrinkPrimitivesCoarse() {
	s.walkPrimitiveSlots(func(i int, ev ir.Event) {
		switch ev.Kind {
		case ir.EvBool:
			if ev.BoolVal {
				cand := s.scratchCandFromBest()
				cand.Events[i].BoolVal = false
				s.tryCand(cand)
			}
		case ir.EvChoice:
			if ev.UintVal > 0 {
				if firstPos, ok := lowestPositiveChoiceArm(s.best.MetaAt(i).choiceWeights); ok && firstPos < ev.UintVal {
					s.tryCand(s.buildChoiceCand(i, firstPos))
				}
			}
		case ir.EvBytes:
			s.shrinkBytesCoarseAt(i)
		case ir.EvRunes:
			s.shrinkRunesCoarseAt(i)
		case ir.EvInt:
			canShrink, openColLen := s.classifyPrimitiveIntAt(i)
			if !canShrink || s.best.MetaAt(i).permGroup() != 0 {
				return
			}
			_, _, tgt := s.bestIntDomain(i)
			if ev.IntVal == tgt {
				return
			}
			propKind := propDefault
			if openColLen {
				propKind = propOpenColLen
			}
			group := [1]int{i}
			if !s.proposeScalarGroupKind(group[:], ir.EvInt, propKind, func(int) (ir.Event, bool) {
				return ir.IntEvent(tgt), true
			}) && s.lastSnapBack {
				s.shrinkIntAt(i)
			}
		case ir.EvUint:
			_, _, tgt := uintDomain(s.best, i)
			if ev.UintVal == tgt {
				return
			}
			group := [1]int{i}
			if !s.proposeScalarGroup(group[:], ir.EvUint, func(int) (ir.Event, bool) {
				return ir.UintEvent(tgt), true
			}) && s.lastSnapBack {
				s.shrinkUintAt(i)
			}
		case ir.EvFloat32:
			s.probeFloatTargetAt(i, 32)
		case ir.EvFloat64:
			s.probeFloatTargetAt(i, 64)
		}
	})
}

func (s *shrinkState) probeFloatTargetAt(idx int, bits uint8) {
	kind := ir.EvFloat64
	if bits == 32 {
		kind = ir.EvFloat32
	}
	flags, _, _, curR, tgtR := floatCurAndTargetRank(s.best, idx, bits)
	if curR == tgtR {
		return
	}
	u, _ := ir.RankToFloatBits(bits, tgtR, flags)
	group := [1]int{idx}
	if !s.proposeScalarGroup(group[:], kind, func(int) (ir.Event, bool) {
		return ir.Event{Kind: kind, UintVal: u}, true
	}) && s.lastSnapBack {
		s.shrinkFloatAt(idx, bits)
	}
}

// --- Fine Value Shrinking & Sequence Ordering Normalization ---

func (s *shrinkState) shrinkPrimitivesFine() {
	s.walkPrimitiveSlots(func(i int, ev ir.Event) {
		switch ev.Kind {
		case ir.EvChoice:
			s.shrinkChoiceAt(i)
		case ir.EvInt:
			s.shrinkIntAt(i)
		case ir.EvUint:
			s.shrinkUintAt(i)
		case ir.EvFloat32:
			s.shrinkFloatAt(i, 32)
		case ir.EvFloat64:
			s.shrinkFloatAt(i, 64)
		case ir.EvBytes:
			s.shrinkBytesFineAt(i)
		case ir.EvRunes:
			s.shrinkRunesFineAt(i)
		}
	})
}

func (s *shrinkState) shrinkSequenceOrder() {
	s.walkPrimitiveSlots(func(i int, ev ir.Event) {
		switch ev.Kind {
		case ir.EvBytes:
			s.shrinkBytesOrderAt(i)
		case ir.EvRunes:
			s.shrinkRunesOrderAt(i)
		}
	})
}

func (s *shrinkState) shrinkChoiceAt(idx int) {
	cur := s.best.Events[idx].UintVal
	if cur == 0 {
		return
	}
	weights := s.best.MetaAt(idx).choiceWeights
	count, armAt := precedingPositiveArms(cur, weights)
	if count == 0 {
		return
	}
	if count <= choiceLinearThreshold {
		for k := range count {
			if s.used >= s.budget {
				return
			}
			if s.tryCand(s.buildChoiceCand(idx, armAt(k))) {
				return
			}
		}
		return
	}
	if s.tryCand(s.buildChoiceCand(idx, armAt(0))) {
		return
	}
	lo, hi := uint64(0), count
	for lo+1 < hi && s.used < s.budget {
		mid := midpointUint64(lo, hi)
		wantArm := armAt(mid)
		if s.tryCand(s.buildChoiceCand(idx, wantArm)) {
			if !s.isKind(idx, ir.EvChoice) ||
				s.best.Events[idx].UintVal != wantArm ||
				!samePositiveChoiceArms(s.best.MetaAt(idx).choiceWeights, weights) {
				return
			}
			hi = mid
		} else {
			lo = mid
		}
	}
}

func (s *shrinkState) shrinkIntAt(idx int) {
	if canShrink, _ := s.classifyPrimitiveIntAt(idx); !canShrink {
		return
	}
	cur := s.best.Events[idx].IntVal
	minV, maxV, tgt := s.bestIntDomain(idx)
	if cur == tgt {
		return
	}
	group := [1]int{idx}
	tryOrd := func(ordV uint64) bool {
		canShrink, openColLen := s.classifyPrimitiveIntAt(idx)
		if !canShrink {
			return false
		}
		v := ir.OrderU64ToInt64(ordV)
		propKind := propDefault
		if openColLen {
			propKind = propOpenColLen
		}
		return s.proposeScalarGroupKind(group[:], ir.EvInt, propKind, func(i int) (ir.Event, bool) {
			mn, mx, _ := s.bestIntDomain(i)
			if v < mn || v > mx {
				return ir.Event{}, false
			}
			return ir.IntEvent(v), true
		})
	}
	tgtOrd := ir.Int64ToOrderU64(tgt)
	if tryOrd(tgtOrd) {
		return
	}
	curOrd := ir.Int64ToOrderU64(cur)
	if cur < 0 && cur > math.MinInt64 && tgt == 0 && -cur >= minV && -cur <= maxV {
		posOrd := ir.Int64ToOrderU64(-cur)
		if tryOrd(posOrd) {
			curOrd = posOrd
		}
	}
	s.bisectUint64(tgtOrd, curOrd, tryOrd)
}

func (s *shrinkState) shrinkUintAt(idx int) {
	cur := s.best.Events[idx].UintVal
	_, _, tgt := uintDomain(s.best, idx)
	if cur == tgt {
		return
	}
	group := [1]int{idx}
	tryV := func(v uint64) bool {
		return s.proposeScalarGroup(group[:], ir.EvUint, func(i int) (ir.Event, bool) {
			mn, mx, _ := uintDomain(s.best, i)
			if v < mn || v > mx {
				return ir.Event{}, false
			}
			return ir.UintEvent(v), true
		})
	}
	if tryV(tgt) {
		return
	}
	s.bisectUint64(tgt, cur, tryV)
}

func rankToFloat64Value(bits uint8, flags ir.FloatFlags, rank uint64) (float64, bool) {
	if bits == 32 {
		f, ok := ir.RankToFloat32(rank, flags)
		return float64(f), ok
	}
	return ir.RankToFloat64(rank, flags)
}

func float64ValueToRank(bits uint8, flags ir.FloatFlags, v float64) (uint64, bool) {
	if bits == 32 {
		return ir.Float32ToRank(float32(v), flags)
	}
	return ir.Float64ToRank(v, flags)
}

func floatCurAndTargetRank(t Tape, idx int, bits uint8) (flags ir.FloatFlags, minR, maxR, curR, tgtR uint64) {
	flags, minR, maxR = floatDomain(t, idx, bits)
	tgtR, _ = ir.FloatShrinkTargetRank(bits, flags, minR, maxR)
	var ok bool
	curR, ok = ir.FloatBitsToRank(bits, t.Events[idx].UintVal, flags)
	if !ok {
		curR, _ = ir.ClampFloatBitsToRank(bits, t.Events[idx].UintVal, minR, maxR, flags)
	}
	return flags, minR, maxR, curR, tgtR
}

func (s *shrinkState) shrinkFloatAt(idx int, bits uint8) {
	kind := ir.EvFloat64
	if bits == 32 {
		kind = ir.EvFloat32
	}
	flags, minR, maxR, curR, tgtR := floatCurAndTargetRank(s.best, idx, bits)
	if curR == tgtR {
		return
	}

	group := [1]int{idx}
	tryRank := func(r uint64) bool {
		u, _ := ir.RankToFloatBits(bits, r, flags)
		return s.proposeScalarGroup(group[:], kind, func(i int) (ir.Event, bool) {
			fl, mnR, mxR := floatDomain(s.best, i, bits)
			if fl != flags || r < mnR || r > mxR {
				return ir.Event{}, false
			}
			return ir.Event{Kind: kind, UintVal: u}, true
		})
	}

	// 1. Direct shrink target probe (+0.0 / -0.0 / nearest bound).
	if tryRank(tgtR) {
		return
	}

	// 2. Positive mirror, IEEE-754 exponent/mantissa precision halving, and exact
	//    integer probes (finite floats ONLY, explicitly skipping NaN and +/-Inf).
	curF, _ := rankToFloat64Value(bits, flags, curR)
	tgtF, _ := rankToFloat64Value(bits, flags, tgtR)
	if !math.IsNaN(curF) && !math.IsInf(curF, 0) && !math.IsNaN(tgtF) && !math.IsInf(tgtF, 0) {
		if curF < 0 && tgtF == 0 {
			if posR, valid := float64ValueToRank(bits, flags, -curF); valid && tryRank(posR) {
				curR = posR
				curF = -curF
			}
		}
		curR = s.shrinkFloatExponent(bits, flags, minR, maxR, tgtR, curR, tryRank)
		curF, _ = rankToFloat64Value(bits, flags, curR)
		for _, probe := range [...]float64{math.Trunc(curF), math.Round(curF), math.Ceil(curF), math.Floor(curF)} {
			if s.used >= s.budget {
				break
			}
			if r, valid := float64ValueToRank(bits, flags, probe); valid && r >= minR && r <= maxR && absDiffU64(r, tgtR) < absDiffU64(curR, tgtR) {
				if tryRank(r) {
					curR = r
					curF, _ = rankToFloat64Value(bits, flags, curR)
					break
				}
			}
		}
		curR = s.shrinkFloatMantissa(bits, flags, minR, maxR, tgtR, curR, tryRank)
		curF, _ = rankToFloat64Value(bits, flags, curR)
		maxExactInt := float64(uint64(1) << 53)
		if bits == 32 {
			maxExactInt = float64(uint64(1) << 24)
		}
		if math.Abs(curF) <= maxExactInt {
			if intLo, intHi := math.Trunc(tgtF), math.Trunc(curF); intLo != intHi {
				for s.used < s.budget {
					mid := math.Trunc(intLo + (intHi-intLo)/2)
					if mid == intLo || mid == intHi {
						break
					}
					if r, valid := float64ValueToRank(bits, flags, mid); valid && r >= minR && r <= maxR && tryRank(r) {
						intHi = mid
						curR = r
					} else {
						intLo = mid
					}
				}
			}
		}
	}

	// 3. Dense legal-rank binary search over full [tgtR, curR] (handles NaN, +/-Inf, subnormals, exact ULPs, and point-hole non-integer predicates).
	s.bisectUint64(tgtR, curR, tryRank)
}

func (s *shrinkState) shrinkFloatExponent(bits uint8, flags ir.FloatFlags, minR, maxR, tgtR, curR uint64, tryRank func(uint64) bool) uint64 {
	var expShift, expBias int
	var expMask, mantMask uint64
	if bits == 32 {
		expShift, expBias = 23, 127
		expMask, mantMask = 0x7f800000, 0x007fffff
	} else {
		expShift, expBias = 52, 1023
		expMask, mantMask = 0x7ff0000000000000, 0x000fffffffffffff
	}
	u, _ := ir.RankToFloatBits(bits, curR, flags)
	curExp := int((u & expMask) >> uint(expShift))
	if curExp == 0 {
		return curR
	}
	tgtBits, _ := ir.RankToFloatBits(bits, tgtR, flags)
	tgtExp := int((tgtBits & expMask) >> uint(expShift))
	if tgtExp == 0 {
		if curExp >= expBias {
			tgtExp = expBias
		} else {
			tgtExp = 1
		}
	}
	if curExp == tgtExp {
		return curR
	}
	sign := u &^ (expMask | mantMask)
	mant := u & mantMask
	tryExp := func(e int) (uint64, bool) {
		candBits := sign | (uint64(e) << uint(expShift)) | mant
		r, valid := ir.FloatBitsToRank(bits, candBits, flags)
		if !valid || r < minR || r > maxR || absDiffU64(r, tgtR) >= absDiffU64(curR, tgtR) {
			return curR, false
		}
		if tryRank(r) {
			return r, true
		}
		return curR, false
	}
	if r, ok := tryExp(tgtExp); ok {
		return r
	}
	lo, hi := tgtExp, curExp
	for s.used < s.budget {
		mid := lo + (hi-lo)/2
		if mid == lo || mid == hi {
			break
		}
		if r, ok := tryExp(mid); ok {
			curR = r
			hi = mid
		} else {
			lo = mid
		}
	}
	return curR
}

func (s *shrinkState) shrinkFloatMantissa(bits uint8, flags ir.FloatFlags, minR, maxR, tgtR, curR uint64, tryRank func(uint64) bool) uint64 {
	mantBits := 52
	var mantMask uint64 = 0x000fffffffffffff
	if bits == 32 {
		mantBits = 23
		mantMask = 0x007fffff
	}
	u, _ := ir.RankToFloatBits(bits, curR, flags)
	mant := u & mantMask
	if mant == 0 {
		return curR
	}
	tryKeep := func(keep int) (uint64, bool) {
		drop := mantBits - keep
		clearMask := (uint64(1) << uint(drop)) - 1
		candBits := u &^ clearMask
		r, valid := ir.FloatBitsToRank(bits, candBits, flags)
		if !valid || r < minR || r > maxR || absDiffU64(r, tgtR) >= absDiffU64(curR, tgtR) {
			return curR, false
		}
		if tryRank(r) {
			return r, true
		}
		return curR, false
	}
	if r, ok := tryKeep(0); ok {
		return r
	}
	lo, hi := 0, mantBits-mathbits.TrailingZeros64(mant)
	for lo+1 < hi && s.used < s.budget {
		mid := lo + (hi-lo)/2
		if r, ok := tryKeep(mid); ok {
			curR = r
			u, _ = ir.RankToFloatBits(bits, curR, flags)
			hi = min(mid, mantBits-mathbits.TrailingZeros64(u&mantMask))
		} else {
			lo = mid
		}
	}
	return curR
}

func readBytesAt(t Tape, idx int) (int, ir.ByteAlphabet, []byte) {
	minL, _, alpha := bytesDomain(t, idx)
	return minL, alpha, slices.Clone(t.Events[idx].BytesVal)
}

func readRunesAt(t Tape, idx int) (int, ir.RuneAlphabet, []rune) {
	minL, _, alpha := runesDomain(t, idx)
	return minL, alpha, []rune(t.Events[idx].StrVal)
}

func runesSliceEvent(rs []rune) ir.Event {
	return ir.RunesEvent(string(rs))
}

func makeTrySeqAt[E comparable, A any](
	s *shrinkState,
	idx int,
	kind ir.EventKind,
	minL *int,
	alpha *A,
	seq *[]E,
	buildEv func([]E) ir.Event,
	readCur func(Tape, int) (int, A, []E),
) func([]E) bool {
	return func(next []E) bool {
		if len(next) < *minL {
			return false
		}
		cand := s.scratchCandFromBest()
		cand.Events[idx] = buildEv(next)
		if s.tryCand(cand) {
			if s.isKind(idx, kind) {
				*minL, *alpha, *seq = readCur(s.best, idx)
			} else {
				*seq = nil
			}
			return true
		}
		return false
	}
}

func shrinkSeqFine[E comparable](
	s *shrinkState,
	seq *[]E,
	trySeq func([]E) bool,
	searchElem func(getCur func() (E, bool), tryCh func(E) bool),
) {
	// 1. Per-element monotonic shrink toward live alphabet target.
	for i := 0; i < len(*seq) && s.used < s.budget; i++ {
		pos := i
		searchElem(
			func() (E, bool) {
				var zero E
				if pos >= len(*seq) {
					return zero, false
				}
				return (*seq)[pos], true
			},
			func(next E) bool {
				sub := slices.Clone(*seq)
				sub[pos] = next
				return trySeq(sub)
			},
		)
	}

	// 2. Simultaneous equal-element shrink for repeated values.
	seenVal := make(map[E]int, len(*seq))
	var repVals []E
	for _, ch := range *seq {
		seenVal[ch]++
		if seenVal[ch] == 2 {
			repVals = append(repVals, ch)
		}
	}
	for rIdx := 0; rIdx < len(repVals) && s.used < s.budget; rIdx++ {
		curVal := repVals[rIdx]
		alive := true
		searchElem(
			func() (E, bool) {
				var zero E
				if !alive || len(*seq) == 0 {
					return zero, false
				}
				return curVal, true
			},
			func(next E) bool {
				sub := slices.Clone(*seq)
				firstPos := -1
				for i := range sub {
					if sub[i] == curVal {
						sub[i] = next
						if firstPos < 0 {
							firstPos = i
						}
					}
				}
				if firstPos < 0 {
					alive = false
					return false
				}
				if trySeq(sub) {
					if firstPos < len(*seq) {
						curVal = (*seq)[firstPos]
					} else {
						alive = false
					}
					return true
				}
				return false
			},
		)
	}
}

func shrinkSeqOrder[E comparable](
	s *shrinkState,
	seq *[]E,
	trySeq func([]E) bool,
	orderKey func(E) uint64,
	elemRank func(E) (uint64, bool),
) {
	// 1. 1-trial full-sort probe by orderKey.
	cmpElem := func(x, y E) int {
		return cmp.Compare(orderKey(x), orderKey(y))
	}
	if !slices.IsSortedFunc(*seq, cmpElem) {
		sorted := slices.Clone(*seq)
		slices.SortFunc(sorted, cmpElem)
		_ = trySeq(sorted)
	}

	// 2. Element deduplication replacing higher-rank element with lower-rank within window.
	for i := 0; i < len(*seq) && s.used < s.budget; i++ {
		rI, okI := elemRank((*seq)[i])
		if !okI {
			continue
		}
		for j := i + 1; i < len(*seq) && j < min(len(*seq), i+1+dedupElemWindow) && s.used < s.budget; j++ {
			rJ, okJ := elemRank((*seq)[j])
			if (*seq)[i] == (*seq)[j] || !okJ {
				continue
			}
			sub := slices.Clone(*seq)
			if rI < rJ {
				sub[j] = (*seq)[i]
			} else {
				sub[i] = (*seq)[j]
			}
			if trySeq(sub) && i < len(*seq) {
				if rI, okI = elemRank((*seq)[i]); !okI {
					break
				}
			}
		}
	}

	// 3. Monotonic adjacent swaps moving smaller shrink-rank element leftward.
	for s.used < s.budget {
		swapped := false
		for i := 0; i+1 < len(*seq) && s.used < s.budget; i++ {
			rA, okA := elemRank((*seq)[i])
			rB, okB := elemRank((*seq)[i+1])
			if okA && okB && rB < rA {
				sub := slices.Clone(*seq)
				sub[i], sub[i+1] = sub[i+1], sub[i]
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

func (s *shrinkState) shrinkBytesCoarseAt(idx int) {
	minL, _, alpha := bytesDomain(s.best, idx)
	if len(s.best.Events[idx].BytesVal) <= minL {
		return
	}
	b := slices.Clone(s.best.Events[idx].BytesVal)
	shrinkSliceLen(s, &b, minL, makeTrySeqAt(s, idx, ir.EvBytes, &minL, &alpha, &b, ir.BytesEvent, readBytesAt))
}

func (s *shrinkState) shrinkBytesFineAt(idx int) {
	if len(s.best.Events[idx].BytesVal) == 0 {
		return
	}
	minL, alpha, b := readBytesAt(s.best, idx)
	tryBytes := makeTrySeqAt(s, idx, ir.EvBytes, &minL, &alpha, &b, ir.BytesEvent, readBytesAt)
	shrinkSeqFine(s, &b, tryBytes, func(getCur func() (byte, bool), tryCh func(byte) bool) {
		s.binarySearchByteInAlpha(&alpha, getCur, tryCh)
	})
}

func (s *shrinkState) shrinkBytesOrderAt(idx int) {
	if len(s.best.Events[idx].BytesVal) < 2 {
		return
	}
	minL, alpha, b := readBytesAt(s.best, idx)
	tryBytes := makeTrySeqAt(s, idx, ir.EvBytes, &minL, &alpha, &b, ir.BytesEvent, readBytesAt)
	shrinkSeqOrder(s, &b, tryBytes,
		func(x byte) uint64 { return byteOrderKey(&alpha, x) },
		func(x byte) (uint64, bool) { return alpha.IndexOf(x) },
	)
}

func (s *shrinkState) shrinkRunesCoarseAt(idx int) {
	minL, _, alpha := runesDomain(s.best, idx)
	if utf8.RuneCountInString(s.best.Events[idx].StrVal) <= minL {
		return
	}
	rs := []rune(s.best.Events[idx].StrVal)
	shrinkSliceLen(s, &rs, minL, makeTrySeqAt(s, idx, ir.EvRunes, &minL, &alpha, &rs, runesSliceEvent, readRunesAt))
}

func (s *shrinkState) shrinkRunesFineAt(idx int) {
	if len(s.best.Events[idx].StrVal) == 0 {
		return
	}
	minL, alpha, rs := readRunesAt(s.best, idx)
	tryRunes := makeTrySeqAt(s, idx, ir.EvRunes, &minL, &alpha, &rs, runesSliceEvent, readRunesAt)
	shrinkSeqFine(s, &rs, tryRunes, func(getCur func() (rune, bool), tryCh func(rune) bool) {
		s.binarySearchRuneInAlpha(&alpha, getCur, tryCh)
	})
}

func (s *shrinkState) shrinkRunesOrderAt(idx int) {
	if utf8.RuneCountInString(s.best.Events[idx].StrVal) < 2 {
		return
	}
	minL, alpha, rs := readRunesAt(s.best, idx)
	tryRunes := makeTrySeqAt(s, idx, ir.EvRunes, &minL, &alpha, &rs, runesSliceEvent, readRunesAt)
	shrinkSeqOrder(s, &rs, tryRunes,
		func(x rune) uint64 { return runeOrderKey(alpha, x) },
		func(x rune) (uint64, bool) { return runeShrinkOrder(alpha, x) },
	)
}
