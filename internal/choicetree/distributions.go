package choicetree

import (
	"math"
	"math/bits"
	"math/rand/v2"

	"github.com/greatliontech/assay/internal/ir"
)

// LenDist selects length sampling behavior over [minLen, maxLen].
type LenDist uint8

const (
	LenSmall LenDist = iota
	LenBoundary
	LenUniform
)

// NumDist selects numeric sampling behavior over [min, max].
type NumDist uint8

const (
	DistBiased NumDist = iota
	DistUniform
)

// int64ToU64 maps signed int64 order-preservingly into uint64.
func int64ToU64(v int64) uint64 {
	return uint64(v) ^ (uint64(1) << 63)
}

// u64ToInt64 is the exact inverse of int64ToU64.
func u64ToInt64(u uint64) int64 {
	return int64(u ^ (uint64(1) << 63))
}

func appendUniqueU64(dst []uint64, v, lo, hi uint64) []uint64 {
	if v < lo || v > hi {
		return dst
	}
	for _, prev := range dst {
		if prev == v {
			return dst
		}
	}
	return append(dst, v)
}

// IntBoundaryTable builds the ordered, deduplicated boundary table in order-
// preserving uint64 space for signed [minV, maxV] with shrink target target.
func IntBoundaryTable(minV, maxV, target int64) []uint64 {
	if maxV < minV {
		return nil
	}
	return appendIntBoundaries(make([]uint64, 0, 16), minV, maxV, target)
}

func appendIntBoundaries(out []uint64, minV, maxV, target int64) []uint64 {
	lo := int64ToU64(minV)
	hi := int64ToU64(maxV)
	out = appendUniqueU64(out, int64ToU64(target), lo, hi)
	out = appendUniqueU64(out, lo, lo, hi)
	out = appendUniqueU64(out, hi, lo, hi)
	for _, c := range [...]int64{
		0, 1, -1, 2, -2,
		math.MaxInt8, math.MinInt8,
		math.MaxInt16, math.MinInt16,
		math.MaxInt32, math.MinInt32,
	} {
		out = appendUniqueU64(out, int64ToU64(c), lo, hi)
	}
	mid := lo + (hi-lo)/2
	out = appendUniqueU64(out, mid, lo, hi)
	return out
}

// UintBoundaryTable builds the ordered, deduplicated boundary table for
// unsigned [minV, maxV] with shrink target target.
func UintBoundaryTable(minV, maxV, target uint64) []uint64 {
	if maxV < minV {
		return nil
	}
	return appendUintBoundaries(make([]uint64, 0, 14), minV, maxV, target)
}

func appendUintBoundaries(out []uint64, minV, maxV, target uint64) []uint64 {
	out = appendUniqueU64(out, target, minV, maxV)
	out = appendUniqueU64(out, minV, minV, maxV)
	out = appendUniqueU64(out, maxV, minV, maxV)
	for _, c := range [...]uint64{
		0, 1, 2,
		math.MaxUint8, math.MaxUint8 + 1,
		math.MaxUint16, math.MaxUint16 + 1,
		math.MaxUint32, math.MaxUint32 + 1,
	} {
		out = appendUniqueU64(out, c, minV, maxV)
	}
	mid := minV + (maxV-minV)/2
	out = appendUniqueU64(out, mid, minV, maxV)
	return out
}

// LenBoundaryTable builds the ordered, deduplicated length boundary table for
// [minLen, maxLen] according to dist.
func LenBoundaryTable(minLen, maxLen int, dist LenDist) []uint64 {
	if minLen < 0 || maxLen < minLen {
		return nil
	}
	return appendLenBoundaries(make([]uint64, 0, 5), minLen, maxLen, dist)
}

func appendLenBoundaries(out []uint64, minLen, maxLen int, dist LenDist) []uint64 {
	lo := uint64(minLen)
	hi := uint64(maxLen)
	mid := lo + (hi-lo)/2
	switch dist {
	case LenBoundary:
		out = appendUniqueU64(out, lo, lo, hi)
		out = appendUniqueU64(out, hi, lo, hi)
		if lo < hi {
			out = appendUniqueU64(out, lo+1, lo, hi)
			out = appendUniqueU64(out, hi-1, lo, hi)
		}
		out = appendUniqueU64(out, mid, lo, hi)
	case LenUniform:
		out = appendUniqueU64(out, lo, lo, hi)
		out = appendUniqueU64(out, hi, lo, hi)
		if lo < hi {
			out = appendUniqueU64(out, lo+1, lo, hi)
		}
		out = appendUniqueU64(out, mid, lo, hi)
	default: // LenSmall
		out = appendUniqueU64(out, lo, lo, hi)
		if lo < hi {
			out = appendUniqueU64(out, lo+1, lo, hi)
		}
		out = appendUniqueU64(out, hi, lo, hi)
		out = appendUniqueU64(out, mid, lo, hi)
	}
	return out
}

// SampleUniformU64 draws uniformly from inclusive [lo, hi] without overflow
// even when lo == 0 && hi == math.MaxUint64.
func SampleUniformU64(rng *rand.Rand, lo, hi uint64) uint64 {
	if hi <= lo {
		return lo
	}
	span := hi - lo
	if span == math.MaxUint64 {
		return rng.Uint64()
	}
	return lo + rng.Uint64N(span+1)
}

// SampleBiasedU64 draws from [lo, hi] with strong bias toward target, small
// distances from target (bit-width exponential decay), and boundary extremes
// while retaining strictly positive probability across every value in [lo, hi].
func SampleBiasedU64(rng *rand.Rand, lo, hi, target uint64) uint64 {
	if hi <= lo {
		return lo
	}
	if target < lo {
		target = lo
	} else if target > hi {
		target = hi
	}
	roll := rng.IntN(100)
	if roll < 25 {
		return SampleUniformU64(rng, lo, hi)
	}
	if roll < 35 {
		// Extremes and midpoint.
		switch rng.IntN(3) {
		case 0:
			return lo
		case 1:
			return hi
		default:
			return lo + (hi-lo)/2
		}
	}
	// Bit-width biased step away from target in either direction.
	upSpan := hi - target
	downSpan := target - lo
	goUp := false
	switch {
	case upSpan == 0:
		goUp = false
	case downSpan == 0:
		goUp = true
	default:
		goUp = rng.IntN(2) == 0
	}
	var maxDist uint64
	if goUp {
		maxDist = upSpan
	} else {
		maxDist = downSpan
	}
	dist := sampleSmallOffset(rng, maxDist)
	if goUp {
		return target + dist
	}
	return target - dist
}

// sampleSmallOffset draws an offset in [0, maxDist] favoring small bit widths
// while assigning positive probability to every value up to maxDist.
func sampleSmallOffset(rng *rand.Rand, maxDist uint64) uint64 {
	if maxDist == 0 {
		return 0
	}
	maxBits := bits.Len64(maxDist) // 1..64
	k := rng.IntN(maxBits + 1)     // 0..maxBits
	if k == 0 {
		return 0
	}
	var mask uint64
	if k == 64 {
		mask = math.MaxUint64
	} else {
		mask = (uint64(1) << uint(k)) - 1
	}
	if mask > maxDist {
		mask = maxDist
	}
	return SampleUniformU64(rng, 0, mask)
}

// SampleU64 draws a uint64 in [lo, hi] using uniform or target-biased sampling.
func SampleU64(rng *rand.Rand, lo, hi, target uint64, dist NumDist) uint64 {
	if dist == DistUniform {
		return SampleUniformU64(rng, lo, hi)
	}
	return SampleBiasedU64(rng, lo, hi, target)
}

// SampleUniformFloatRank draws a dense legal rank in [minRank, maxRank] whose
// floating-point value is uniformly distributed across the finite real interval
// [val(minRank), val(maxRank)], falling back to uniform rank sampling when
// endpoints are non-finite, out of domain, or equal in real value (such as [-0.0, +0.0]).
func SampleUniformFloatRank(rng *rand.Rand, bits uint8, flags ir.FloatFlags, minRank, maxRank uint64) uint64 {
	if maxRank <= minRank {
		return minRank
	}
	var lo, hi float64
	var ok bool
	switch bits {
	case 32:
		lo32, _ := ir.RankToFloat32(minRank, flags)
		var hi32 float32
		hi32, ok = ir.RankToFloat32(maxRank, flags)
		lo, hi = float64(lo32), float64(hi32)
	case 64:
		lo, _ = ir.RankToFloat64(minRank, flags)
		hi, ok = ir.RankToFloat64(maxRank, flags)
	}
	if !ok || math.IsNaN(hi) || math.IsInf(lo, -1) || math.IsInf(hi, 1) || lo == hi {
		return SampleUniformU64(rng, minRank, maxRank)
	}
	const invMax53 = 1.0 / float64((uint64(1)<<53)-1)
	u := float64(rng.Uint64()>>11) * invMax53
	x := interpolateUniformFloat(u, lo, hi)
	return nearestLegalFloatRank(bits, flags, x, minRank, maxRank)
}

func interpolateUniformFloat(u, lo, hi float64) float64 {
	if u == 0 {
		return lo
	}
	span := hi - lo
	if math.IsInf(span, 0) {
		return (1.0-u)*lo + u*hi
	}
	var x float64
	if u <= 0.5 {
		x = lo + u*span
	} else {
		x = hi - (1.0-u)*span
	}
	if x == 0 && u < (-lo)/span {
		return math.Copysign(0, -1)
	}
	return x
}

func nearestLegalFloatRank(bits uint8, flags ir.FloatFlags, x float64, minRank, maxRank uint64) uint64 {
	if bits == 32 {
		f32 := float32(x)
		r, ok := ir.Float32ToRank(f32, flags)
		if !ok {
			r = roundSubnormalGapRank(32, flags, float64(f32), 0x1p-127)
		}
		return min(max(r, minRank), maxRank)
	}
	r, ok := ir.Float64ToRank(x, flags)
	if !ok {
		r = roundSubnormalGapRank(64, flags, x, 0x1p-1023)
	}
	return min(max(r, minRank), maxRank)
}

func roundSubnormalGapRank(bits uint8, flags ir.FloatFlags, v, halfMinNorm float64) uint64 {
	negZero, _ := ir.FloatNegZeroRank(bits, flags)
	if v < 0 {
		if v <= -halfMinNorm {
			return negZero - 1
		}
		return negZero
	}
	if v >= halfMinNorm {
		return negZero + 2
	}
	return negZero + 1
}

// SampleFloatRank draws a dense legal float rank in [minRank, maxRank] using
// real-interval uniform sampling for DistUniform or target-biased rank sampling
// for DistBiased.
func SampleFloatRank(rng *rand.Rand, bits uint8, flags ir.FloatFlags, minRank, maxRank uint64, dist NumDist) uint64 {
	if dist == DistUniform {
		return SampleUniformFloatRank(rng, bits, flags, minRank, maxRank)
	}
	target, ok := ir.FloatShrinkTargetRank(bits, flags, minRank, maxRank)
	if !ok {
		return minRank
	}
	return SampleBiasedU64(rng, minRank, maxRank, target)
}

// SampleLen draws a length in [minLen, maxLen] obeying dist while guaranteeing
// strictly positive probability across the full [minLen, maxLen] range.
// Invalid bounds (minLen < 0 || maxLen < minLen) return 0 without panicking.
func SampleLen(rng *rand.Rand, minLen, maxLen int, dist LenDist) int {
	if minLen < 0 || maxLen < minLen {
		return 0
	}
	if maxLen == minLen {
		return minLen
	}
	span := uint64(maxLen - minLen)
	switch dist {
	case LenUniform:
		return minLen + int(SampleUniformU64(rng, 0, span))
	case LenBoundary:
		if rng.IntN(4) != 0 {
			// 75% boundary points: min, min+1, max-1, max, mid.
			var buf [5]uint64
			pts := appendLenBoundaries(buf[:0], minLen, maxLen, LenBoundary)
			return int(pts[rng.IntN(len(pts))])
		}
		return minLen + int(SampleUniformU64(rng, 0, span))
	default: // LenSmall
		roll := rng.IntN(100)
		if roll < 20 {
			return minLen + int(SampleUniformU64(rng, 0, span))
		}
		if roll < 30 {
			var buf [5]uint64
			pts := appendLenBoundaries(buf[:0], minLen, maxLen, LenSmall)
			return int(pts[rng.IntN(len(pts))])
		}
		// Bit-width geometric bias toward small lengths near minLen.
		return minLen + int(sampleSmallOffset(rng, span))
	}
}

// SampleRune draws one legal rune from alpha respecting its sampling profile
// (balanced UTF-8 scripts, adversarial Unicode pool, printable-biased ASCII,
// or uniform over Custom/Table).
func SampleRune(rng *rand.Rand, alpha ir.RuneAlphabet) rune {
	switch alpha.Mode {
	case ir.RuneModeAdversarialUTF8:
		if rng.IntN(10) < 7 {
			pool := ir.AdversarialRunes()
			return pool[rng.IntN(len(pool))]
		}
		return alpha.At(rng.Uint64N(alpha.Len()))
	case ir.RuneModeUTF8:
		roll := rng.IntN(100)
		switch {
		case roll < 45:
			// Printable ASCII 0x20..0x7E
			return rune(0x20 + rng.IntN(0x7F-0x20))
		case roll < 65:
			// Latin-1 / Greek / Cyrillic / general BMP 0x0080..0x07FF
			return rune(0x0080 + rng.IntN(0x0800-0x0080))
		case roll < 80:
			// Curated Unicode boundaries / controls / Cf / Mn / 4-byte scalars
			pool := ir.AdversarialRunes()
			return pool[rng.IntN(len(pool))]
		default:
			// Full uniform 1,112,064 scalar space
			return alpha.At(rng.Uint64N(alpha.Len()))
		}
	case ir.RuneModeASCII:
		roll := rng.IntN(100)
		if roll < 75 {
			// Printable ASCII 0x20..0x7E
			return rune(0x20 + rng.IntN(0x7F-0x20))
		}
		return alpha.At(rng.Uint64N(alpha.Len()))
	default:
		return alpha.At(rng.Uint64N(alpha.Len()))
	}
}

// SampleByte draws one legal byte from alpha.
func SampleByte(rng *rand.Rand, alpha ir.ByteAlphabet) byte {
	return alpha.At(rng.Uint64N(alpha.Len()))
}

// SampleWeightedChoice draws a positive-weight arm index from baseWeights
// filtered by allow (nil permits all positive-weight arms), applying the
// REQ-eng-spans linear termination bias toward firstPos at recursion depths
// 4 <= recDepth <= 15 (and forcing firstPos at recDepth >= 16) whenever
// firstPos itself is allowed and positive-weight. Returns (0, false) if zero
// positive-weight arms satisfy allow.
func SampleWeightedChoice(rng *rand.Rand, baseWeights []uint32, firstPos, recDepth int, allow func(int) bool) (uint64, bool) {
	var firstWt, otherTotal uint64
	for i, wt := range baseWeights {
		if wt == 0 || (allow != nil && !allow(i)) {
			continue
		}
		if i == firstPos {
			firstWt = uint64(wt)
		} else {
			otherTotal += uint64(wt)
		}
	}
	if firstWt > 0 && recDepth >= 16 {
		return uint64(firstPos), true
	}
	effFirst := firstWt
	otherScale := uint64(1)
	if recDepth >= 4 && firstWt > 0 {
		d := uint64(recDepth)
		effFirst = 13*firstWt + (d-3)*otherTotal
		otherScale = 16 - d
	}
	total := effFirst + otherScale*otherTotal
	if total == 0 {
		return 0, false
	}
	target := rng.Uint64N(total)
	var acc, pickedArm uint64
	for i, wt := range baseWeights {
		if wt == 0 || (allow != nil && !allow(i)) {
			continue
		}
		eff := otherScale * uint64(wt)
		if i == firstPos {
			eff = effFirst
		}
		acc += eff
		if target < acc {
			pickedArm = uint64(i)
			break
		}
	}
	return pickedArm, true
}
