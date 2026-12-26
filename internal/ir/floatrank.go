package ir

import "math"

// FloatFlags configures legal IEEE-754 special classes in a float rank space.
type FloatFlags uint8

const (
	FloatSubnormal FloatFlags = 1 << iota
	FloatInf
	FloatNaN
)

// Canonical IEEE-754 quiet NaN bit patterns for wire serialization and rank
// decoding.
const (
	CanonicalNaN32Bits uint32 = 0x7fc00000
	CanonicalNaN64Bits uint64 = 0x7ff8000000000000

	f32SignBit    uint32 = 1 << 31
	f32ExpMask    uint32 = 0x7f800000
	f32MantMask   uint32 = 0x007fffff
	f32MinNormal  uint32 = 0x00800000
	f32MaxFinite  uint32 = 0x7f7fffff
	f32PosInfBits uint32 = 0x7f800000
	f32NormalCnt  uint64 = 0x7f000000
	f32SubCnt     uint64 = 0x007fffff

	f64SignBit    uint64 = 1 << 63
	f64ExpMask    uint64 = 0x7ff0000000000000
	f64MantMask   uint64 = 0x000fffffffffffff
	f64MinNormal  uint64 = 0x0010000000000000
	f64MaxFinite  uint64 = 0x7fefffffffffffff
	f64PosInfBits uint64 = 0x7ff0000000000000
	f64NormalCnt  uint64 = 0x7fe0000000000000
	f64SubCnt     uint64 = 0x000fffffffffffff
)

// CanonicalFloat32Bits returns canonical IEEE-754 bits for v, normalizing every
// NaN payload to CanonicalNaN32Bits while preserving -0.0 vs +0.0.
func CanonicalFloat32Bits(v float32) uint32 {
	u := math.Float32bits(v)
	if isNaN32Bits(u) {
		return CanonicalNaN32Bits
	}
	return u
}

// CanonicalFloat64Bits returns canonical IEEE-754 bits for v, normalizing every
// NaN payload to CanonicalNaN64Bits while preserving -0.0 vs +0.0.
func CanonicalFloat64Bits(v float64) uint64 {
	u := math.Float64bits(v)
	if isNaN64Bits(u) {
		return CanonicalNaN64Bits
	}
	return u
}

// IsCanonicalFloat32Bits reports whether u is a valid canonical IEEE-754
// float32 bit pattern (rejecting non-canonical NaN encodings).
func IsCanonicalFloat32Bits(u uint32) bool {
	return !isNaN32Bits(u) || u == CanonicalNaN32Bits
}

// IsCanonicalFloat64Bits reports whether u is a valid canonical IEEE-754
// float64 bit pattern (rejecting non-canonical NaN encodings).
func IsCanonicalFloat64Bits(u uint64) bool {
	return !isNaN64Bits(u) || u == CanonicalNaN64Bits
}

func isNaN32Bits(u uint32) bool {
	return (u&f32ExpMask) == f32ExpMask && (u&f32MantMask) != 0
}

func isNaN64Bits(u uint64) bool {
	return (u&f64ExpMask) == f64ExpMask && (u&f64MantMask) != 0
}

type floatLayout struct {
	signBit    uint64
	expMask    uint64
	mantMask   uint64
	minNormal  uint64
	maxFinite  uint64
	posInfBits uint64
	canonNaN   uint64
	normalCnt  uint64
	subCnt     uint64
}

func layoutFor(bits uint8) (floatLayout, bool) {
	switch bits {
	case 32:
		return floatLayout{
			signBit:    uint64(f32SignBit),
			expMask:    uint64(f32ExpMask),
			mantMask:   uint64(f32MantMask),
			minNormal:  uint64(f32MinNormal),
			maxFinite:  uint64(f32MaxFinite),
			posInfBits: uint64(f32PosInfBits),
			canonNaN:   uint64(CanonicalNaN32Bits),
			normalCnt:  f32NormalCnt,
			subCnt:     f32SubCnt,
		}, true
	case 64:
		return floatLayout{
			signBit:    f64SignBit,
			expMask:    f64ExpMask,
			mantMask:   f64MantMask,
			minNormal:  f64MinNormal,
			maxFinite:  f64MaxFinite,
			posInfBits: f64PosInfBits,
			canonNaN:   CanonicalNaN64Bits,
			normalCnt:  f64NormalCnt,
			subCnt:     f64SubCnt,
		}, true
	default:
		return floatLayout{}, false
	}
}

func floatOffsets(l floatLayout, flags FloatFlags) (infOff, subCnt, negZero, posZero, maxFiniteOrInf, maxRank uint64) {
	if flags&FloatInf != 0 {
		infOff = 1
	}
	if flags&FloatSubnormal != 0 {
		subCnt = l.subCnt
	}
	negZero = infOff + l.normalCnt + subCnt
	posZero = negZero + 1
	maxFiniteOrInf = 2*infOff + 2*l.normalCnt + 2*subCnt + 1
	maxRank = maxFiniteOrInf
	if flags&FloatNaN != 0 {
		maxRank = maxFiniteOrInf + 1
	}
	return infOff, subCnt, negZero, posZero, maxFiniteOrInf, maxRank
}

// FloatMaxRank returns the highest valid dense legal rank for (bits, flags).
// Returns (0, false) for widths other than 32 or 64.
func FloatMaxRank(bits uint8, flags FloatFlags) (uint64, bool) {
	l, ok := layoutFor(bits)
	if !ok {
		return 0, false
	}
	_, _, _, _, _, maxRank := floatOffsets(l, flags)
	return maxRank, true
}

// FloatPosZeroRank returns the dense legal rank of +0.0 for (bits, flags).
func FloatPosZeroRank(bits uint8, flags FloatFlags) (uint64, bool) {
	l, ok := layoutFor(bits)
	if !ok {
		return 0, false
	}
	_, _, _, posZero, _, _ := floatOffsets(l, flags)
	return posZero, true
}

// FloatNegZeroRank returns the dense legal rank of -0.0 for (bits, flags).
func FloatNegZeroRank(bits uint8, flags FloatFlags) (uint64, bool) {
	l, ok := layoutFor(bits)
	if !ok {
		return 0, false
	}
	_, _, negZero, _, _, _ := floatOffsets(l, flags)
	return negZero, true
}

// FloatShrinkTargetRank returns clampRank(rank(+0.0), minRank, maxRank).
// Returns (0, false) if bits is invalid, minRank > maxRank, or maxRank exceeds
// the (bits, flags) space maximum.
func FloatShrinkTargetRank(bits uint8, flags FloatFlags, minRank, maxRank uint64) (uint64, bool) {
	l, ok := layoutFor(bits)
	if !ok || minRank > maxRank {
		return 0, false
	}
	_, _, _, posZero, _, spaceMax := floatOffsets(l, flags)
	if maxRank > spaceMax {
		return 0, false
	}
	if posZero < minRank {
		return minRank, true
	}
	if posZero > maxRank {
		return maxRank, true
	}
	return posZero, true
}

func bitsToRank(u uint64, l floatLayout, flags FloatFlags) (uint64, bool) {
	neg := (u & l.signBit) != 0
	mag := u &^ l.signBit
	infOff, subCnt, negZero, posZero, maxFiniteOrInf, maxRank := floatOffsets(l, flags)

	// NaN
	if (mag&l.expMask) == l.expMask && (mag&l.mantMask) != 0 {
		if flags&FloatNaN == 0 {
			return 0, false
		}
		return maxRank, true
	}
	// +/-Inf
	if mag == l.posInfBits {
		if flags&FloatInf == 0 {
			return 0, false
		}
		if neg {
			return 0, true
		}
		return maxFiniteOrInf, true
	}
	// +/-0.0
	if mag == 0 {
		if neg {
			return negZero, true
		}
		return posZero, true
	}
	// Subnormals
	if mag < l.minNormal {
		if flags&FloatSubnormal == 0 {
			return 0, false
		}
		if neg {
			return infOff + l.normalCnt + (l.subCnt - mag), true
		}
		return posZero + mag, true
	}
	// Normals
	if neg {
		return infOff + (l.maxFinite - mag), true
	}
	return posZero + subCnt + 1 + (mag - l.minNormal), true
}

func rankToBits(rank uint64, l floatLayout, flags FloatFlags) (uint64, bool) {
	infOff, subCnt, negZero, posZero, maxFiniteOrInf, maxRank := floatOffsets(l, flags)
	if rank > maxRank {
		return 0, false
	}
	if flags&FloatNaN != 0 && rank == maxRank {
		return l.canonNaN, true
	}
	if flags&FloatInf != 0 {
		if rank == 0 {
			return l.signBit | l.posInfBits, true
		}
		if rank == maxFiniteOrInf {
			return l.posInfBits, true
		}
	}
	if rank == negZero {
		return l.signBit, true
	}
	if rank == posZero {
		return 0, true
	}
	if rank < negZero {
		if rank < infOff+l.normalCnt {
			mag := l.maxFinite - (rank - infOff)
			return l.signBit | mag, true
		}
		// Negative subnormal
		mag := l.subCnt - (rank - (infOff + l.normalCnt))
		return l.signBit | mag, true
	}
	// Positive side (rank > posZero)
	posOff := rank - posZero
	if posOff <= subCnt {
		return posOff, true
	}
	mag := l.minNormal + (posOff - subCnt - 1)
	return mag, true
}

// Float32ToRank maps a legal float32 to its global dense legal rank for flags.
func Float32ToRank(v float32, flags FloatFlags) (uint64, bool) {
	l, _ := layoutFor(32)
	return bitsToRank(uint64(math.Float32bits(v)), l, flags)
}

// RankToFloat32 maps a dense legal rank back to its float32 value for flags.
func RankToFloat32(rank uint64, flags FloatFlags) (float32, bool) {
	l, _ := layoutFor(32)
	u, ok := rankToBits(rank, l, flags)
	if !ok {
		return 0, false
	}
	return math.Float32frombits(uint32(u)), true
}

// Float64ToRank maps a legal float64 to its global dense legal rank for flags.
func Float64ToRank(v float64, flags FloatFlags) (uint64, bool) {
	l, _ := layoutFor(64)
	return bitsToRank(math.Float64bits(v), l, flags)
}

// RankToFloat64 maps a dense legal rank back to its float64 value for flags.
func RankToFloat64(rank uint64, flags FloatFlags) (float64, bool) {
	l, _ := layoutFor(64)
	u, ok := rankToBits(rank, l, flags)
	if !ok {
		return 0, false
	}
	return math.Float64frombits(u), true
}

// ValidateFloat32WireBits validates canonical wire float32 bits against
// (flags, minRank, maxRank) in O(1), returning the float32 value and dense rank.
func ValidateFloat32WireBits(u uint32, flags FloatFlags, minRank, maxRank uint64) (float32, uint64, bool) {
	if !IsCanonicalFloat32Bits(u) || minRank > maxRank {
		return 0, 0, false
	}
	l, _ := layoutFor(32)
	r, ok := bitsToRank(uint64(u), l, flags)
	if !ok || r < minRank || r > maxRank {
		return 0, 0, false
	}
	return math.Float32frombits(u), r, true
}

// ValidateFloat64WireBits validates canonical wire float64 bits against
// (flags, minRank, maxRank) in O(1), returning the float64 value and dense rank.
func ValidateFloat64WireBits(u uint64, flags FloatFlags, minRank, maxRank uint64) (float64, uint64, bool) {
	if !IsCanonicalFloat64Bits(u) || minRank > maxRank {
		return 0, 0, false
	}
	l, _ := layoutFor(64)
	r, ok := bitsToRank(u, l, flags)
	if !ok || r < minRank || r > maxRank {
		return 0, 0, false
	}
	return math.Float64frombits(u), r, true
}

// Float32RangeBounds validates finite total-order [min, max] and clamps
// endpoints inward to the legal dense rank subinterval for flags (with
// FloatInf and FloatNaN cleared).
func Float32RangeBounds(minV, maxV float32, flags FloatFlags) (minRank, maxRank uint64, ok bool) {
	l, _ := layoutFor(32)
	return floatRangeBoundsBits(uint64(math.Float32bits(minV)), uint64(math.Float32bits(maxV)), l, flags)
}

// Float64RangeBounds validates finite total-order [min, max] and clamps
// endpoints inward to the legal dense rank subinterval for flags (with
// FloatInf and FloatNaN cleared).
func Float64RangeBounds(minV, maxV float64, flags FloatFlags) (minRank, maxRank uint64, ok bool) {
	l, _ := layoutFor(64)
	return floatRangeBoundsBits(math.Float64bits(minV), math.Float64bits(maxV), l, flags)
}

func floatRangeBoundsBits(minBits, maxBits uint64, l floatLayout, flags FloatFlags) (uint64, uint64, bool) {
	// FloatRange forbids Inf and NaN on both bounds and in flags.
	if (minBits&l.expMask) == l.expMask || (maxBits&l.expMask) == l.expMask {
		return 0, 0, false
	}
	rangeFlags := flags & FloatSubnormal
	// Check exact IEEE-754 total-order (including -0.0 < +0.0) in the full
	// finite+subnormal rank space before inward clamping.
	fullMin, _ := bitsToRank(minBits, l, FloatSubnormal)
	fullMax, _ := bitsToRank(maxBits, l, FloatSubnormal)
	if fullMin > fullMax {
		return 0, 0, false
	}
	if rangeFlags&FloatSubnormal != 0 {
		return fullMin, fullMax, true
	}
	// Clamp inward around the excluded subnormal holes.
	clampedMin := clampMinNoSubnormal(minBits, l)
	clampedMax := clampMaxNoSubnormal(maxBits, l)
	minR, okMin := bitsToRank(clampedMin, l, rangeFlags)
	maxR, okMax := bitsToRank(clampedMax, l, rangeFlags)
	if !okMin || !okMax || minR > maxR {
		return 0, 0, false
	}
	return minR, maxR, true
}

func clampMinNoSubnormal(u uint64, l floatLayout) uint64 {
	mag := u &^ l.signBit
	if mag > 0 && mag < l.minNormal {
		if (u & l.signBit) != 0 {
			// Negative subnormal clamps upward to -0.0.
			return l.signBit
		}
		// Positive subnormal clamps upward to +minNormal.
		return l.minNormal
	}
	return u
}

func clampMaxNoSubnormal(u uint64, l floatLayout) uint64 {
	mag := u &^ l.signBit
	if mag > 0 && mag < l.minNormal {
		if (u & l.signBit) != 0 {
			// Negative subnormal clamps downward to -minNormal.
			return l.signBit | l.minNormal
		}
		// Positive subnormal clamps downward to +0.0.
		return 0
	}
	return u
}

// FloatBoundaryRanks returns the ordered, deduplicated boundary rank table
// strictly within [minRank, maxRank] for (bits, flags).
func FloatBoundaryRanks(bits uint8, flags FloatFlags, minRank, maxRank uint64) []uint64 {
	l, ok := layoutFor(bits)
	if !ok || minRank > maxRank {
		return nil
	}
	_, _, negZero, posZero, _, spaceMax := floatOffsets(l, flags)
	if maxRank > spaceMax {
		maxRank = spaceMax
	}
	if minRank > maxRank {
		return nil
	}
	out := make([]uint64, 0, 16)
	add := func(r uint64) {
		if r < minRank || r > maxRank {
			return
		}
		for _, prev := range out {
			if prev == r {
				return
			}
		}
		out = append(out, r)
	}
	addVal := func(u uint64) {
		if r, valid := bitsToRank(u, l, flags); valid {
			add(r)
		}
	}
	// Target-first ordering for shrink/boundary exploration: +0.0, -0.0, extremes,
	// +/-1.0, +/-minNormal, +/-smallestSubnormal, +/-MaxFloat, +/-Inf, NaN, mid.
	add(posZero)
	add(negZero)
	add(minRank)
	add(maxRank)
	if bits == 32 {
		addVal(uint64(math.Float32bits(1)))
		addVal(uint64(math.Float32bits(-1)))
	} else {
		addVal(math.Float64bits(1))
		addVal(math.Float64bits(-1))
	}
	addVal(l.minNormal)
	addVal(l.signBit | l.minNormal)
	if flags&FloatSubnormal != 0 {
		addVal(1)
		addVal(l.signBit | 1)
	}
	addVal(l.maxFinite)
	addVal(l.signBit | l.maxFinite)
	if flags&FloatInf != 0 {
		addVal(l.posInfBits)
		addVal(l.signBit | l.posInfBits)
	}
	if flags&FloatNaN != 0 {
		addVal(l.canonNaN)
	}
	add(minRank + (maxRank-minRank)/2)
	return out
}
