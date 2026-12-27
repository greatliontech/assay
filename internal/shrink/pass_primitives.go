package shrink

import (
	"math"
	mathbits "math/bits"
	"slices"

	"github.com/greatliontech/assay/internal/ir"
)

// --- Pass 4: Per-Primitive Monotonic Shrinking ---

func (s *shrinkState) shrinkPrimitives() {
	for i := 0; i < len(s.best.Events) && s.used < s.budget; i++ {
		ev := s.best.Events[i]
		switch ev.Kind {
		case ir.EvPushSpan:
			if ev.SpanKind == ir.SpanSubslice {
				if _, _, _, ok := s.best.MetaAt(i).SubsliceBounds(); ok {
					// Pass 1C (shrinkSubslices) already owns length & Knuth-S skip-coins.
					if endIdx := s.getSpanEnds()[i]; endIdx > 0 {
						i = endIdx
					} else {
						i = len(s.best.Events) - 1
					}
				}
			} else if ev.SpanKind == ir.SpanCollection && i+1 < len(s.best.Events) && s.best.Events[i+1].Kind == ir.EvInt {
				if s.getSpanEnds()[i] > 0 {
					// Pass 1B (shrinkCollectionLengths) already owns closed collection length headers.
					// Open prefix collections fall through so shrinkIntAt can canonicalize lenEv.
					i++
				}
			}
		case ir.EvBool:
			if ev.BoolVal {
				cand := s.best.Clone()
				cand.Events[i].BoolVal = false
				s.tryCand(cand)
			}
		case ir.EvChoice:
			s.shrinkChoiceAt(i)
		case ir.EvInt:
			openColLen := i > 0 && s.best.Events[i-1].Kind == ir.EvPushSpan &&
				s.best.Events[i-1].SpanKind == ir.SpanCollection && s.getSpanEnds()[i-1] == 0
			s.shrinkIntAt(i, openColLen)
		case ir.EvUint:
			s.shrinkUintAt(i)
		case ir.EvFloat32:
			s.shrinkFloatAt(i, 32)
		case ir.EvFloat64:
			s.shrinkFloatAt(i, 64)
		case ir.EvBytes:
			s.shrinkBytesAt(i)
		case ir.EvRunes:
			s.shrinkRunesAt(i)
		}
	}
}

func (s *shrinkState) shrinkChoiceAt(idx int) {
	cur := s.best.Events[idx].UintVal
	if cur == 0 {
		return
	}
	weights := s.best.MetaAt(idx).choiceWeights
	limit := cur
	if len(weights) > 0 && uint64(len(weights)) < limit {
		limit = uint64(len(weights))
	}
	for alt := uint64(0); alt < limit && s.used < s.budget; alt++ {
		if len(weights) > 0 && weights[alt] == 0 {
			continue
		}
		cand := s.best.Clone()
		cand.Events[idx].UintVal = alt
		if s.tryCand(cand) {
			return
		}
	}
}

func (s *shrinkState) shrinkIntAt(idx int, openColLen bool) {
	cur := s.best.Events[idx].IntVal
	minV, maxV, tgt := intDomain(s.best, idx)
	if cur == tgt {
		return
	}
	group := [1]int{idx}
	tryV := func(v int64) bool {
		var acceptRec func(Tape) bool
		if openColLen {
			prevLen := len(s.best.Events)
			acceptRec = func(rec Tape) bool {
				return len(rec.Events) < prevLen
			}
		}
		return s.proposeScalarGroupCheck(group[:], ir.EvInt, func(i int) (ir.Event, bool) {
			mn, mx, _ := intDomain(s.best, i)
			if v < mn || v > mx {
				return ir.Event{}, false
			}
			return ir.IntEvent(v), true
		}, acceptRec)
	}
	if tryV(tgt) {
		return
	}
	if cur < 0 && cur > math.MinInt64 && tgt == 0 && -cur >= minV && -cur <= maxV {
		if tryV(-cur) {
			cur = -cur
		}
	}
	lo, hi := tgt, cur
	for s.used < s.budget {
		mid := midpointInt64(lo, hi)
		if mid == lo || mid == hi {
			break
		}
		if tryV(mid) {
			hi = mid
		} else {
			lo = mid
		}
	}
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
	lo, hi := tgt, cur
	for s.used < s.budget {
		mid := midpointUint64(lo, hi)
		if mid == lo || mid == hi {
			break
		}
		if tryV(mid) {
			hi = mid
		} else {
			lo = mid
		}
	}
}

func rawBitsToRank(bits uint8, flags ir.FloatFlags, rawBits uint64) (uint64, bool) {
	if bits == 32 {
		return ir.Float32ToRank(math.Float32frombits(uint32(rawBits)), flags)
	}
	return ir.Float64ToRank(math.Float64frombits(rawBits), flags)
}

func rankToRawBits(bits uint8, flags ir.FloatFlags, rank uint64) (uint64, bool) {
	if bits == 32 {
		f, ok := ir.RankToFloat32(rank, flags)
		return uint64(ir.CanonicalFloat32Bits(f)), ok
	}
	f, ok := ir.RankToFloat64(rank, flags)
	return ir.CanonicalFloat64Bits(f), ok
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

func (s *shrinkState) shrinkFloatAt(idx int, bits uint8) {
	kind := ir.EvFloat64
	if bits == 32 {
		kind = ir.EvFloat32
	}
	flags, minR, maxR := floatDomain(s.best, idx, bits)
	tgtR, _ := ir.FloatShrinkTargetRank(bits, flags, minR, maxR)
	curR, ok := rawBitsToRank(bits, flags, s.best.Events[idx].UintVal)
	if !ok {
		curR = eventBitsToClampedRank(bits, flags, s.best.Events[idx].UintVal, minR, maxR, tgtR)
	}
	if curR == tgtR {
		return
	}

	group := [1]int{idx}
	tryRank := func(r uint64) bool {
		u, _ := rankToRawBits(bits, flags, r)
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
	//    integer probes (finite floats ONLY; explicitly skip on NaN and +/-Inf per
	//    REQ-eng-shrink-fixpoint).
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

	// 3. Dense legal-rank binary search toward tgtR (handles NaN, +/-Inf, subnormals, exact ULPs).
	lo, hi := tgtR, curR
	for s.used < s.budget {
		mid := midpointUint64(lo, hi)
		if mid == lo || mid == hi {
			break
		}
		if tryRank(mid) {
			hi = mid
		} else {
			lo = mid
		}
	}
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
	u, _ := rankToRawBits(bits, flags, curR)
	curExp := int((u & expMask) >> uint(expShift))
	if curExp == 0 {
		return curR
	}
	tgtBits, _ := rankToRawBits(bits, flags, tgtR)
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
		r, valid := rawBitsToRank(bits, flags, candBits)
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
	u, _ := rankToRawBits(bits, flags, curR)
	mant := u & mantMask
	if mant == 0 {
		return curR
	}
	tryKeep := func(keep int) (uint64, bool) {
		drop := mantBits - keep
		clearMask := (uint64(1) << uint(drop)) - 1
		candBits := u &^ clearMask
		r, valid := rawBitsToRank(bits, flags, candBits)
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
			u, _ = rankToRawBits(bits, flags, curR)
			hi = min(mid, mantBits-mathbits.TrailingZeros64(u&mantMask))
		} else {
			lo = mid
		}
	}
	return curR
}

func (s *shrinkState) shrinkBytesAt(idx int) {
	minL, _, alpha := bytesDomain(s.best, idx)
	b := slices.Clone(s.best.Events[idx].BytesVal)

	tryBytes := func(next []byte) bool {
		if len(next) < minL {
			return false
		}
		cand := s.best.Clone()
		cand.Events[idx] = ir.BytesEvent(next)
		if s.tryCand(cand) {
			if s.isKind(idx, ir.EvBytes) {
				minL, _, alpha = bytesDomain(s.best, idx)
				b = slices.Clone(s.best.Events[idx].BytesVal)
			} else {
				b = nil
			}
			return true
		}
		return false
	}

	// 1. Sequence length reduction.
	shrinkSliceLen(s, &b, minL, tryBytes)

	// 2. Per-element monotonic shrink toward live alpha.Target() (index 0).
	for i := 0; i < len(b) && s.used < s.budget; i++ {
		pos := i
		s.binarySearchByteInAlpha(&alpha,
			func() (byte, bool) {
				if pos >= len(b) {
					return 0, false
				}
				return b[pos], true
			},
			func(next byte) bool {
				sub := slices.Clone(b)
				sub[pos] = next
				return tryBytes(sub)
			},
		)
	}

	// 3. Element deduplication (replace higher-rank byte with lower-rank within window).
	for i := 0; i < len(b) && s.used < s.budget; i++ {
		idxI, okI := alpha.IndexOf(b[i])
		if !okI {
			continue
		}
		for j := i + 1; i < len(b) && j < min(len(b), i+1+dedupElemWindow) && s.used < s.budget; j++ {
			idxJ, okJ := alpha.IndexOf(b[j])
			if b[i] == b[j] || !okJ {
				continue
			}
			sub := slices.Clone(b)
			if idxI < idxJ {
				sub[j] = b[i]
			} else {
				sub[i] = b[j]
			}
			if tryBytes(sub) && i < len(b) {
				if idxI, okI = alpha.IndexOf(b[i]); !okI {
					break
				}
			}
		}
	}

	// 4. Simultaneous equal-element shrink for repeated byte values.
	seenVal := make(map[byte]int, len(b))
	var repVals []byte
	for _, ch := range b {
		seenVal[ch]++
		if seenVal[ch] == 2 {
			repVals = append(repVals, ch)
		}
	}
	for rIdx := 0; rIdx < len(repVals) && s.used < s.budget; rIdx++ {
		curVal := repVals[rIdx]
		alive := true
		s.binarySearchByteInAlpha(&alpha,
			func() (byte, bool) {
				if !alive || len(b) == 0 {
					return 0, false
				}
				return curVal, true
			},
			func(next byte) bool {
				sub := slices.Clone(b)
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
				if tryBytes(sub) {
					if firstPos < len(b) {
						curVal = b[firstPos]
					} else {
						alive = false
					}
					return true
				}
				return false
			},
		)
	}

	// 5. Monotonic adjacent swaps moving smaller alphabet-index byte leftward.
	for s.used < s.budget {
		swapped := false
		for i := 0; i+1 < len(b) && s.used < s.budget; i++ {
			idxA, okA := alpha.IndexOf(b[i])
			idxB, okB := alpha.IndexOf(b[i+1])
			if okA && okB && idxB < idxA {
				sub := slices.Clone(b)
				sub[i], sub[i+1] = sub[i+1], sub[i]
				if tryBytes(sub) {
					swapped = true
				}
			}
		}
		if !swapped {
			break
		}
	}
}

func (s *shrinkState) shrinkRunesAt(idx int) {
	minL, _, alpha := runesDomain(s.best, idx)
	rs := []rune(s.best.Events[idx].StrVal)

	tryRunes := func(next []rune) bool {
		if len(next) < minL {
			return false
		}
		cand := s.best.Clone()
		cand.Events[idx] = ir.RunesEvent(string(next))
		if s.tryCand(cand) {
			if s.isKind(idx, ir.EvRunes) {
				minL, _, alpha = runesDomain(s.best, idx)
				rs = []rune(s.best.Events[idx].StrVal)
			} else {
				rs = nil
			}
			return true
		}
		return false
	}

	// 1. Sequence length reduction.
	shrinkSliceLen(s, &rs, minL, tryRunes)

	// 2. Per-rune monotonic shrink toward live alpha.Target().
	for i := 0; i < len(rs) && s.used < s.budget; i++ {
		pos := i
		s.binarySearchRuneInAlpha(&alpha,
			func() (rune, bool) {
				if pos >= len(rs) {
					return 0, false
				}
				return rs[pos], true
			},
			func(next rune) bool {
				sub := slices.Clone(rs)
				sub[pos] = next
				return tryRunes(sub)
			},
		)
	}

	// 3. Element deduplication (replace higher-rank rune with lower-rank within window).
	for i := 0; i < len(rs) && s.used < s.budget; i++ {
		rI, okI := runeShrinkOrder(alpha, rs[i])
		if !okI {
			continue
		}
		for j := i + 1; i < len(rs) && j < min(len(rs), i+1+dedupElemWindow) && s.used < s.budget; j++ {
			rJ, okJ := runeShrinkOrder(alpha, rs[j])
			if rs[i] == rs[j] || !okJ {
				continue
			}
			sub := slices.Clone(rs)
			if rI < rJ {
				sub[j] = rs[i]
			} else {
				sub[i] = rs[j]
			}
			if tryRunes(sub) && i < len(rs) {
				if rI, okI = runeShrinkOrder(alpha, rs[i]); !okI {
					break
				}
			}
		}
	}

	// 4. Simultaneous equal-rune shrink for repeated rune values.
	seenRune := make(map[rune]int, len(rs))
	var repRunes []rune
	for _, ch := range rs {
		seenRune[ch]++
		if seenRune[ch] == 2 {
			repRunes = append(repRunes, ch)
		}
	}
	for rIdx := 0; rIdx < len(repRunes) && s.used < s.budget; rIdx++ {
		curR := repRunes[rIdx]
		alive := true
		s.binarySearchRuneInAlpha(&alpha,
			func() (rune, bool) {
				if !alive || len(rs) == 0 {
					return 0, false
				}
				return curR, true
			},
			func(next rune) bool {
				sub := slices.Clone(rs)
				firstPos := -1
				for i := range sub {
					if sub[i] == curR {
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
				if tryRunes(sub) {
					if firstPos < len(rs) {
						curR = rs[firstPos]
					} else {
						alive = false
					}
					return true
				}
				return false
			},
		)
	}

	// 5. Monotonic adjacent swaps moving smaller shrink-order rune leftward.
	for s.used < s.budget {
		swapped := false
		for i := 0; i+1 < len(rs) && s.used < s.budget; i++ {
			rA, okA := runeShrinkOrder(alpha, rs[i])
			rB, okB := runeShrinkOrder(alpha, rs[i+1])
			if okA && okB && rB < rA {
				sub := slices.Clone(rs)
				sub[i], sub[i+1] = sub[i+1], sub[i]
				if tryRunes(sub) {
					swapped = true
				}
			}
		}
		if !swapped {
			break
		}
	}
}
