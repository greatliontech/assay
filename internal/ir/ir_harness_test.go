package ir

import (
	"bytes"
	"compress/flate"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"math/bits"
	"math/rand/v2"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unicode"
	"unicode/utf8"
)

// Self-auditing verification wrappers and independent mathematical reference
// models for internal/ir, paired with fault-injection unit tests proving every
// auditor detects single-point defects.

func mustFromRuneTables(t *testing.T, tables ...*unicode.RangeTable) RuneAlphabet {
	t.Helper()
	alpha, errMsg := TryFromRuneTables(tables...)
	if errMsg != "" {
		t.Fatalf("TryFromRuneTables: %s", errMsg)
	}
	return alpha
}

type irFailReporter interface {
	Helper()
	Fatalf(format string, args ...any)
}

type irAuditAbort struct{}

type capturingIRReporter struct {
	failed bool
	msg    string
}

func (r *capturingIRReporter) Helper() {}

func (r *capturingIRReporter) Fatalf(format string, args ...any) {
	r.failed = true
	r.msg = fmt.Sprintf(format, args...)
	panic(irAuditAbort{})
}

func runIRAuditCapture(fn func(r irFailReporter)) (failed bool, msg string) {
	var rep capturingIRReporter
	defer func() {
		if rec := recover(); rec != nil {
			if _, ok := rec.(irAuditAbort); !ok {
				panic(rec)
			}
		}
		failed = rep.failed
		msg = rep.msg
	}()
	fn(&rep)
	return false, ""
}

// --- Float Dense Legal Rank Self-Auditing Wrapper ---

type floatRankHooks struct {
	maxRank      func(bits uint8, flags FloatFlags) (uint64, bool)
	negZeroRank  func(bits uint8, flags FloatFlags) (uint64, bool)
	posZeroRank  func(bits uint8, flags FloatFlags) (uint64, bool)
	rankToBits   func(bits uint8, rank uint64, flags FloatFlags) (uint64, bool)
	bitsToRank   func(bits uint8, u uint64, flags FloatFlags) (uint64, bool)
	validateWire func(bits uint8, u uint64, flags FloatFlags, minR, maxR uint64) (uint64, uint64, bool)
	uintCard     func(min, max uint64) (uint64, bool)
}

func prodFloatRankHooks() floatRankHooks {
	return floatRankHooks{
		maxRank:     FloatMaxRank,
		negZeroRank: FloatNegZeroRank,
		posZeroRank: FloatPosZeroRank,
		rankToBits: func(bits uint8, rank uint64, flags FloatFlags) (uint64, bool) {
			if bits == 32 {
				v, ok := RankToFloat32(rank, flags)
				if !ok {
					return 0, false
				}
				return uint64(math.Float32bits(v)), true
			}
			v, ok := RankToFloat64(rank, flags)
			if !ok {
				return 0, false
			}
			return math.Float64bits(v), true
		},
		bitsToRank: func(bits uint8, u uint64, flags FloatFlags) (uint64, bool) {
			if bits == 32 {
				return Float32ToRank(math.Float32frombits(uint32(u)), flags)
			}
			return Float64ToRank(math.Float64frombits(u), flags)
		},
		validateWire: func(bits uint8, u uint64, flags FloatFlags, minR, maxR uint64) (uint64, uint64, bool) {
			if bits == 32 {
				v, r, ok := ValidateFloat32WireBits(uint32(u), flags, minR, maxR)
				if !ok {
					return 0, 0, false
				}
				return uint64(math.Float32bits(v)), r, true
			}
			v, r, ok := ValidateFloat64WireBits(u, flags, minR, maxR)
			if !ok {
				return 0, 0, false
			}
			return math.Float64bits(v), r, true
		},
		uintCard: UintCard,
	}
}

func checkedFloatRank(t *testing.T, bits uint8, flags FloatFlags, extraProbes []uint64) {
	t.Helper()
	auditFloatRank(t, prodFloatRankHooks(), bits, flags, extraProbes)
}

func auditFloatRank(r irFailReporter, hooks floatRankHooks, width uint8, flags FloatFlags, extraProbes []uint64) {
	r.Helper()
	if width != 32 && width != 64 {
		r.Fatalf("auditFloatRank requires width 32 or 64, got %d", width)
	}

	var (
		normCnt    uint64
		subFullCnt uint64
		signMask   uint64
		minNormal  uint64
		maxFinite  uint64
		posInf     uint64
		canonNaN   uint64
	)
	if width == 32 {
		normCnt = uint64(0xfe) << 23
		subFullCnt = (uint64(1) << 23) - 1
		signMask = uint64(1) << 31
		minNormal = uint64(0x00800000)
		maxFinite = uint64(0x7f7fffff)
		posInf = uint64(0x7f800000)
		canonNaN = uint64(CanonicalNaN32Bits)
	} else {
		normCnt = uint64(0x7fe) << 52
		subFullCnt = (uint64(1) << 52) - 1
		signMask = uint64(1) << 63
		minNormal = uint64(0x0010000000000000)
		maxFinite = uint64(0x7fefffffffffffff)
		posInf = uint64(0x7ff0000000000000)
		canonNaN = CanonicalNaN64Bits
	}

	var infOff, subCnt, nanOff uint64
	if flags&FloatInf != 0 {
		infOff = 1
	}
	if flags&FloatSubnormal != 0 {
		subCnt = subFullCnt
	}
	if flags&FloatNaN != 0 {
		nanOff = 1
	}
	wantNegZ := infOff + normCnt + subCnt
	wantPosZ := wantNegZ + 1
	wantMaxR := 2*infOff + 2*normCnt + 2*subCnt + 1 + nanOff

	maxR, ok := hooks.maxRank(width, flags)
	if !ok || maxR != wantMaxR {
		r.Fatalf("float%d flags=%d: maxRank=(%d,%v), want (%d,true)", width, flags, maxR, ok, wantMaxR)
	}
	negZ, ok := hooks.negZeroRank(width, flags)
	if !ok || negZ != wantNegZ {
		r.Fatalf("float%d flags=%d: negZeroRank=(%d,%v), want (%d,true)", width, flags, negZ, ok, wantNegZ)
	}
	posZ, ok := hooks.posZeroRank(width, flags)
	if !ok || posZ != wantPosZ || posZ != negZ+1 {
		r.Fatalf("float%d flags=%d: posZeroRank=(%d,%v), want (%d,true)", width, flags, posZ, ok, wantPosZ)
	}

	// Verify Card() exactness over dense float rank spans and overflow agreement on [0, MaxUint64].
	if card, ok := hooks.uintCard(0, maxR); !ok || card != maxR+1 {
		r.Fatalf("float%d flags=%d: UintCard(0,%d)=(%d,%v), want (%d,true)", width, flags, maxR, card, ok, maxR+1)
	}
	if card, ok := hooks.uintCard(negZ, posZ); !ok || card != 2 {
		r.Fatalf("float%d flags=%d: UintCard(negZ,posZ)=(%d,%v), want (2,true)", width, flags, card, ok)
	}
	if _, ok := hooks.uintCard(0, math.MaxUint64); ok {
		r.Fatalf("float%d flags=%d: UintCard(0,MaxUint64) accepted 2^64 overflow", width, flags)
	}

	// Verify out-of-range rank exclusion and disabled IEEE-754 class exclusion.
	if _, ok := hooks.rankToBits(width, maxR+1, flags); ok {
		r.Fatalf("float%d flags=%d: rankToBits accepted out-of-bounds rank %d", width, flags, maxR+1)
	}
	if flags&FloatSubnormal == 0 {
		if _, ok := hooks.bitsToRank(width, 1, flags); ok {
			r.Fatalf("float%d flags=%d: bitsToRank accepted +subnormal when disabled", width, flags)
		}
		if _, ok := hooks.bitsToRank(width, signMask|1, flags); ok {
			r.Fatalf("float%d flags=%d: bitsToRank accepted -subnormal when disabled", width, flags)
		}
	}
	if flags&FloatInf == 0 {
		if _, ok := hooks.bitsToRank(width, posInf, flags); ok {
			r.Fatalf("float%d flags=%d: bitsToRank accepted +Inf when disabled", width, flags)
		}
		if _, ok := hooks.bitsToRank(width, signMask|posInf, flags); ok {
			r.Fatalf("float%d flags=%d: bitsToRank accepted -Inf when disabled", width, flags)
		}
	}
	if flags&FloatNaN == 0 {
		if _, ok := hooks.bitsToRank(width, canonNaN, flags); ok {
			r.Fatalf("float%d flags=%d: bitsToRank accepted NaN when disabled", width, flags)
		}
	}

	// Verify exact origin (rank 0), zero pair, and top (maxR) boundary values.
	wantOriginBits := signMask | maxFinite
	if flags&FloatInf != 0 {
		wantOriginBits = signMask | posInf
	}
	if got0, ok := hooks.rankToBits(width, 0, flags); !ok || got0 != wantOriginBits {
		r.Fatalf("float%d flags=%d: rank 0 bits=(%x,%v), want (%x,true)", width, flags, got0, ok, wantOriginBits)
	}
	if gotNZ, ok := hooks.rankToBits(width, negZ, flags); !ok || gotNZ != signMask {
		r.Fatalf("float%d flags=%d: negZero bits=(%x,%v), want (%x,true)", width, flags, gotNZ, ok, signMask)
	}
	if gotPZ, ok := hooks.rankToBits(width, posZ, flags); !ok || gotPZ != 0 {
		r.Fatalf("float%d flags=%d: posZero bits=(%x,%v), want (0,true)", width, flags, gotPZ, ok)
	}
	wantTopBits := maxFinite
	switch {
	case flags&FloatNaN != 0:
		wantTopBits = canonNaN
	case flags&FloatInf != 0:
		wantTopBits = posInf
	}
	if gotTop, ok := hooks.rankToBits(width, maxR, flags); !ok || gotTop != wantTopBits {
		r.Fatalf("float%d flags=%d: maxRank bits=(%x,%v), want (%x,true)", width, flags, gotTop, ok, wantTopBits)
	}

	probes := make([]uint64, 0, 24+len(extraProbes))
	probes = append(probes,
		0, 1, 2,
		negZ-2, negZ-1, negZ,
		posZ, posZ+1, posZ+2,
		maxR/2,
		maxR-2, maxR-1, maxR,
	)
	if flags&FloatSubnormal != 0 {
		negTrans := infOff + normCnt
		posTrans := posZ + subCnt
		probes = append(probes, negTrans-1, negTrans, posTrans, posTrans+1)

		rNegNorm, ok1 := hooks.bitsToRank(width, signMask|minNormal, flags)
		rNegSub, ok2 := hooks.bitsToRank(width, signMask|(minNormal-1), flags)
		rPosSub, ok3 := hooks.bitsToRank(width, minNormal-1, flags)
		rPosNorm, ok4 := hooks.bitsToRank(width, minNormal, flags)
		if !ok1 || !ok2 || !ok3 || !ok4 || rNegSub != rNegNorm+1 || rPosNorm != rPosSub+1 {
			r.Fatalf("float%d flags=%d: normal/subnormal boundary non-adjacent: (%d,%d,%d,%d)",
				width, flags, rNegNorm, rNegSub, rPosSub, rPosNorm)
		}
	}
	for _, p := range extraProbes {
		if p > maxR {
			r.Fatalf("float%d flags=%d: caller probe %d exceeds maxRank %d", width, flags, p, maxR)
		}
		probes = append(probes, p)
	}
	slices.Sort(probes)
	probes = slices.Compact(probes)

	var prevBits uint64
	hasPrev := false
	for _, rank := range probes {
		u, ok := hooks.rankToBits(width, rank, flags)
		if !ok {
			r.Fatalf("float%d flags=%d: rankToBits(%d) failed", width, flags, rank)
		}
		if width == 32 {
			if u > math.MaxUint32 || !IsCanonicalFloat32Bits(uint32(u)) {
				r.Fatalf("float32 flags=%d: rank %d produced non-canonical bits %x", flags, rank, u)
			}
		} else if !IsCanonicalFloat64Bits(u) {
			r.Fatalf("float64 flags=%d: rank %d produced non-canonical bits %x", flags, rank, u)
		}
		gotR, ok := hooks.bitsToRank(width, u, flags)
		if !ok || gotR != rank {
			r.Fatalf("float%d flags=%d: rank %d -> bits %x -> rank (%d,%v)", width, flags, rank, u, gotR, ok)
		}
		wu, wr, wok := hooks.validateWire(width, u, flags, 0, maxR)
		if !wok || wu != u || wr != rank {
			r.Fatalf("float%d flags=%d: validateWire(%x) -> (%x,%d,%v), want (%x,%d,true)",
				width, flags, u, wu, wr, wok, u, rank)
		}
		if hasPrev && !ieeeBitsTotalLess(width, prevBits, u) {
			r.Fatalf("float%d flags=%d: IEEE-754 total order violated at rank %d: prev=%x >= curr=%x",
				width, flags, rank, prevBits, u)
		}
		prevBits = u
		hasPrev = true
	}
}

func ieeeBitsTotalLess(width uint8, a, b uint64) bool {
	if width == 32 {
		aNaN := isNaN32Bits(uint32(a))
		bNaN := isNaN32Bits(uint32(b))
		if aNaN || bNaN {
			return !aNaN && bNaN
		}
		return ieee32TotalLess(uint32(a), uint32(b))
	}
	aNaN := isNaN64Bits(a)
	bNaN := isNaN64Bits(b)
	if aNaN || bNaN {
		return !aNaN && bNaN
	}
	return ieee64TotalLess(a, b)
}

func ieee32TotalLess(a, b uint32) bool {
	return ieee32OrderKey(a) < ieee32OrderKey(b)
}

func ieee32OrderKey(u uint32) uint32 {
	if u&f32SignBit != 0 {
		return ^u
	}
	return u | f32SignBit
}

func ieee64TotalLess(a, b uint64) bool {
	return ieee64OrderKey(a) < ieee64OrderKey(b)
}

func ieee64OrderKey(u uint64) uint64 {
	if u&f64SignBit != 0 {
		return ^u
	}
	return u | f64SignBit
}

// --- Mixed-Radix Byte & Rune Alphabet Self-Auditing Wrapper ---

type alphabetHooks[Elem comparable, Seq any] struct {
	name          string
	base          func() uint64
	target        func() Elem
	wantTarget    Elem
	contains      func(Elem) bool
	at            func(uint64) Elem
	indexOf       func(Elem) (uint64, bool)
	card          func(minLen, maxLen int) (uint64, bool)
	encodeRank    func(Seq) (uint64, bool)
	decodeRank    func(length int, rank uint64) (Seq, bool)
	seqElems      func(Seq) ([]Elem, bool)
	makeSeq       func([]Elem) Seq
	illegalProbes []Elem
}

func prodByteAlphabetHooks(alpha ByteAlphabet) alphabetHooks[byte, []byte] {
	var illegal []byte
	for b := range 256 {
		if !alpha.Contains(byte(b)) {
			illegal = append(illegal, byte(b))
			if len(illegal) >= 8 {
				break
			}
		}
	}
	var wantTarget byte
	if alpha.Len() > 0 {
		wantTarget = alpha.At(0)
	}
	return alphabetHooks[byte, []byte]{
		name:       "ByteAlphabet",
		base:       alpha.Len,
		target:     alpha.Target,
		wantTarget: wantTarget,
		contains:   alpha.Contains,
		at:         alpha.At,
		indexOf:    alpha.IndexOf,
		card:       alpha.Card,
		encodeRank: alpha.EncodeBytesRank,
		decodeRank: alpha.DecodeBytesRank,
		seqElems: func(b []byte) ([]byte, bool) {
			return slices.Clone(b), true
		},
		makeSeq: func(elems []byte) []byte {
			return slices.Clone(elems)
		},
		illegalProbes: illegal,
	}
}

func prodRuneAlphabetHooks(alpha RuneAlphabet) alphabetHooks[rune, string] {
	illegal := []rune{-1, surrogateLo, surrogateHi, maxScalar + 1}
	for _, cand := range []rune{0x00, '!', 'A', 'a', 'z', 'λ', 0x10000} {
		if !alpha.Contains(cand) {
			illegal = append(illegal, cand)
		}
	}
	var wantTarget rune
	if alpha.Len() > 0 {
		if alpha.Mode == RuneModeCustom {
			wantTarget = alpha.At(0)
		} else if alpha.Contains('a') {
			wantTarget = 'a'
		} else {
			wantTarget = alpha.At(0)
		}
	}
	return alphabetHooks[rune, string]{
		name:       fmt.Sprintf("RuneAlphabet(mode=%d)", alpha.Mode),
		base:       alpha.Len,
		target:     alpha.Target,
		wantTarget: wantTarget,
		contains:   alpha.Contains,
		at:         alpha.At,
		indexOf:    alpha.IndexOf,
		card:       alpha.Card,
		encodeRank: alpha.EncodeRunesRank,
		decodeRank: alpha.DecodeRunesRank,
		seqElems: func(s string) ([]rune, bool) {
			if !utf8.ValidString(s) {
				return nil, false
			}
			return []rune(s), true
		},
		makeSeq: func(elems []rune) string {
			var b strings.Builder
			for _, r := range elems {
				switch {
				case r < 0:
					b.WriteByte(0xff)
				case r >= surrogateLo && r <= surrogateHi:
					// Raw CESU-8 surrogate encoding (invalid UTF-8) rather than Go's U+FFFD replacement.
					b.WriteByte(byte(0xe0 | ((r >> 12) & 0x0f)))
					b.WriteByte(byte(0x80 | ((r >> 6) & 0x3f)))
					b.WriteByte(byte(0x80 | (r & 0x3f)))
				case r > maxScalar:
					b.Write([]byte{0xf4, 0x90, 0x80, 0x80})
				default:
					b.WriteRune(r)
				}
			}
			return b.String()
		},
		illegalProbes: illegal,
	}
}

func checkedByteAlphabetRank(t *testing.T, alpha ByteAlphabet, maxLen int, rng *rand.Rand) {
	t.Helper()
	checkedAlphabetRank(t, prodByteAlphabetHooks(alpha), maxLen, rng)
}

func checkedRuneAlphabetRank(t *testing.T, alpha RuneAlphabet, maxLen int, rng *rand.Rand) {
	t.Helper()
	checkedAlphabetRank(t, prodRuneAlphabetHooks(alpha), maxLen, rng)
}

func checkedAlphabetRank[Elem comparable, Seq any](t *testing.T, hooks alphabetHooks[Elem, Seq], maxLen int, rng *rand.Rand) {
	t.Helper()
	auditAlphabetRank(t, hooks, maxLen, rng)
}

func auditAlphabetRank[Elem comparable, Seq any](r irFailReporter, hooks alphabetHooks[Elem, Seq], maxLen int, rng *rand.Rand) {
	r.Helper()
	base := hooks.base()
	if base == 0 {
		r.Fatalf("%s: alphabet base must be > 0", hooks.name)
	}
	tgt := hooks.target()
	if tgt != hooks.wantTarget {
		r.Fatalf("%s: Target()=%v, want %v", hooks.name, tgt, hooks.wantTarget)
	}
	if !hooks.contains(tgt) {
		r.Fatalf("%s: Contains(Target()=%v) = false", hooks.name, tgt)
	}
	if idx, ok := hooks.indexOf(tgt); !ok || idx >= base || hooks.at(idx) != tgt {
		r.Fatalf("%s: Target() index bijection broken: idx=(%d,%v)", hooks.name, idx, ok)
	}

	// Verify element-level At <-> IndexOf bijection across full small alphabets or boundary+random samples.
	var elemProbes []uint64
	if base <= 512 {
		elemProbes = make([]uint64, base)
		for i := range base {
			elemProbes[i] = i
		}
	} else {
		elemProbes = append(elemProbes, 0, 1, 2, base/4, base/2, (3*base)/4, base-3, base-2, base-1)
		for range 128 {
			elemProbes = append(elemProbes, rng.Uint64N(base))
		}
		slices.Sort(elemProbes)
		elemProbes = slices.Compact(elemProbes)
	}
	seenElem := make(map[Elem]uint64, len(elemProbes))
	for _, idx := range elemProbes {
		e := hooks.at(idx)
		if !hooks.contains(e) {
			r.Fatalf("%s: Contains(At(%d)=%v) = false", hooks.name, idx, e)
		}
		gotIdx, ok := hooks.indexOf(e)
		if !ok || gotIdx != idx {
			r.Fatalf("%s: IndexOf(At(%d)=%v) = (%d,%v), want (%d,true)", hooks.name, idx, e, gotIdx, ok, idx)
		}
		if prevIdx, dup := seenElem[e]; dup && prevIdx != idx {
			r.Fatalf("%s: duplicate element %v at indices %d and %d", hooks.name, e, prevIdx, idx)
		}
		seenElem[e] = idx
	}
	for _, bad := range hooks.illegalProbes {
		if hooks.contains(bad) {
			r.Fatalf("%s: Contains(%v) = true for illegal element", hooks.name, bad)
		}
		if _, ok := hooks.indexOf(bad); ok {
			r.Fatalf("%s: IndexOf(%v) succeeded for illegal element", hooks.name, bad)
		}
		if _, ok := hooks.encodeRank(hooks.makeSeq([]Elem{bad})); ok {
			r.Fatalf("%s: encodeRank accepted illegal element %v", hooks.name, bad)
		}
	}

	// Verify Card(minLen, maxLen) exactness against an independent step-by-step reference sum
	// and verify exact uint64 overflow agreement at the alphabet's overflow cliff.
	if got, ok := hooks.card(-1, 2); !ok || got != 0 {
		r.Fatalf("%s: Card(-1,2)=(%d,%v), want (0,true)", hooks.name, got, ok)
	}
	if got, ok := hooks.card(3, 1); !ok || got != 0 {
		r.Fatalf("%s: Card(3,1)=(%d,%v), want (0,true)", hooks.name, got, ok)
	}
	cardBound := max(maxLen, 4)
	for minL := 0; minL <= cardBound; minL++ {
		for maxL := minL; maxL <= cardBound; maxL++ {
			wantCard, wantOK := refAlphabetCard(base, minL, maxL)
			gotCard, gotOK := hooks.card(minL, maxL)
			if gotOK != wantOK || (wantOK && gotCard != wantCard) {
				r.Fatalf("%s: Card(%d,%d)=(%d,%v), want (%d,%v)",
					hooks.name, minL, maxL, gotCard, gotOK, wantCard, wantOK)
			}
		}
	}
	if base >= 2 {
		overflowLen := 1
		for overflowLen <= 64 {
			if _, ok := refPowCard(base, overflowLen); !ok {
				break
			}
			overflowLen++
		}
		wantPre, wantPreOK := refAlphabetCard(base, 0, overflowLen-1)
		if gotPre, gotPreOK := hooks.card(0, overflowLen-1); gotPreOK != wantPreOK || (wantPreOK && gotPre != wantPre) {
			r.Fatalf("%s: pre-overflow Card(0,%d)=(%d,%v), want (%d,%v)",
				hooks.name, overflowLen-1, gotPre, gotPreOK, wantPre, wantPreOK)
		}
		if _, ok := hooks.card(overflowLen, overflowLen); ok {
			r.Fatalf("%s: Card(%d,%d) failed to report uint64 overflow", hooks.name, overflowLen, overflowLen)
		}
		if _, ok := hooks.card(0, overflowLen); ok {
			r.Fatalf("%s: Card(0,%d) failed to report uint64 overflow", hooks.name, overflowLen)
		}
		if _, ok := hooks.decodeRank(overflowLen, 0); ok {
			r.Fatalf("%s: decodeRank(%d,0) accepted overflowing length", hooks.name, overflowLen)
		}
		if _, ok := hooks.encodeRank(hooks.makeSeq(slices.Repeat([]Elem{tgt}, overflowLen))); ok {
			r.Fatalf("%s: encodeRank accepted overflowing length %d", hooks.name, overflowLen)
		}
	}

	if _, ok := hooks.decodeRank(-1, 0); ok {
		r.Fatalf("%s: decodeRank(-1,0) accepted negative length", hooks.name)
	}

	firstElem := hooks.at(0)
	lastElem := hooks.at(base - 1)
	for length := 0; length <= maxLen; length++ {
		card, ok := refPowCard(base, length)
		if !ok {
			if _, dok := hooks.decodeRank(length, 0); dok {
				r.Fatalf("%s: decodeRank(%d,0) accepted overflowing power", hooks.name, length)
			}
			continue
		}
		if _, dok := hooks.decodeRank(length, card); dok {
			r.Fatalf("%s: decodeRank(%d,%d) accepted out-of-range rank == card", hooks.name, length, card)
		}

		var probes []uint64
		if card <= 256 {
			probes = make([]uint64, card)
			for i := range card {
				probes[i] = i
			}
		} else {
			probes = append(probes, 0, 1, 2, card/4, card/2, (3*card)/4, card-3, card-2, card-1)
			for _, carry := range []uint64{base - 1, base, base + 1} {
				if carry < card {
					probes = append(probes, carry)
				}
			}
			if sq, sqOK := refPowCard(base, 2); sqOK && sq < card {
				probes = append(probes, sq-1, sq)
			}
			for range 128 {
				probes = append(probes, rng.Uint64N(card))
			}
			slices.Sort(probes)
			probes = slices.Compact(probes)
		}

		var prevIdxs []uint64
		for _, rank := range probes {
			seq, dok := hooks.decodeRank(length, rank)
			if !dok {
				r.Fatalf("%s: decodeRank(%d,%d) failed", hooks.name, length, rank)
			}
			elems, valid := hooks.seqElems(seq)
			if !valid || len(elems) != length {
				r.Fatalf("%s: decodeRank(%d,%d) produced invalid or wrong-length sequence (valid=%v len=%d)",
					hooks.name, length, rank, valid, len(elems))
			}
			if rank == 0 {
				for pos, e := range elems {
					if e != firstElem {
						r.Fatalf("%s: len=%d rank=0 elem[%d]=%v, want At(0)=%v", hooks.name, length, pos, e, firstElem)
					}
				}
			}
			if rank == card-1 {
				for pos, e := range elems {
					if e != lastElem {
						r.Fatalf("%s: len=%d rank=card-1 elem[%d]=%v, want At(base-1)=%v", hooks.name, length, pos, e, lastElem)
					}
				}
			}

			idxs := make([]uint64, length)
			for pos, e := range elems {
				idx, iok := hooks.indexOf(e)
				if !iok || idx >= base {
					r.Fatalf("%s: decoded elem[%d]=%v outside alphabet", hooks.name, pos, e)
				}
				idxs[pos] = idx
			}
			gotRank, eok := hooks.encodeRank(seq)
			if !eok || gotRank != rank {
				r.Fatalf("%s: len=%d rank=%d round-trip -> (%d,%v)", hooks.name, length, rank, gotRank, eok)
			}
			if prevIdxs != nil && !lexUint64Less(prevIdxs, idxs) {
				r.Fatalf("%s: len=%d lexicographic monotonicity violated at rank %d: prev=%v >= curr=%v",
					hooks.name, length, rank, prevIdxs, idxs)
			}
			prevIdxs = idxs
		}
	}
}

func refPowCard(base uint64, exp int) (uint64, bool) {
	if exp < 0 {
		return 0, true
	}
	if exp == 0 {
		return 1, true
	}
	if base == 0 {
		return 0, true
	}
	if base == 1 {
		return 1, true
	}
	acc := uint64(1)
	for range exp {
		hi, lo := bits.Mul64(acc, base)
		if hi != 0 {
			return 0, false
		}
		acc = lo
	}
	return acc, true
}

func refAlphabetCard(base uint64, minLen, maxLen int) (uint64, bool) {
	if minLen < 0 || maxLen < minLen {
		return 0, true
	}
	if base == 0 {
		if minLen == 0 {
			return 1, true
		}
		return 0, true
	}
	if base == 1 {
		return uint64(maxLen-minLen) + 1, true
	}
	var sum uint64
	for l := minLen; l <= maxLen; l++ {
		p, ok := refPowCard(base, l)
		if !ok {
			return 0, false
		}
		next, carry := bits.Add64(sum, p, 0)
		if carry != 0 {
			return 0, false
		}
		sum = next
	}
	return sum, true
}

func lexUint64Less(a, b []uint64) bool {
	for i := range a {
		if a[i] != b[i] {
			return a[i] < b[i]
		}
	}
	return false
}

// --- Wire Codec & Depth-0 SpanDraw / Driver SpanAction Summary Self-Auditing Wrapper ---

type wireCodecHooks struct {
	encodeToken   func(Token) string
	decodeToken   func(string) (Token, error)
	formatSummary func([]Event) string
	buildSpanTree func([]Event) ([]SpanNode, bool)
	tapeDigest    func([]Event) [sha256.Size]byte
}

func prodWireCodecHooks() wireCodecHooks {
	return wireCodecHooks{
		encodeToken:   EncodeToken,
		decodeToken:   DecodeToken,
		formatSummary: FormatTapeSummary,
		buildSpanTree: BuildSpanTree,
		tapeDigest:    TapeDigest,
	}
}

func checkedTokenCodec(t *testing.T, tok Token) Token {
	t.Helper()
	return auditTokenCodec(t, prodWireCodecHooks(), tok)
}

func checkedMalformedTokenRejected(
	t *testing.T,
	rawToken string,
	wantKind DecodeErrorKind,
	wantOffset int,
	wantOpcode byte,
	wantSpan SpanKind,
	wantDepth int,
) {
	t.Helper()
	auditMalformedTokenRejected(t, prodWireCodecHooks(), rawToken, wantKind, wantOffset, wantOpcode, wantSpan, wantDepth)
}

func auditTokenCodec(r irFailReporter, hooks wireCodecHooks, tok Token) Token {
	r.Helper()
	encoded := hooks.encodeToken(tok)
	if !strings.HasPrefix(encoded, TokenPrefix) {
		r.Fatalf("encoded token missing %q prefix: %q", TokenPrefix, encoded)
	}
	body := encoded[len(TokenPrefix):]
	if strings.ContainsAny(body, "=\r\n") {
		r.Fatalf("encoded token contains forbidden padding or CR/LF in base64url body: %q", body)
	}
	raw, err := base64.RawURLEncoding.Strict().DecodeString(body)
	if err != nil {
		r.Fatalf("encoded token failed strict unpadded base64url decode: %v", err)
	}
	if base64.RawURLEncoding.EncodeToString(raw) != body {
		r.Fatalf("encoded base64url body is not canonical")
	}
	if len(raw) < MinHeaderSize {
		r.Fatalf("encoded raw header length %d < MinHeaderSize (%d)", len(raw), MinHeaderSize)
	}

	flags := raw[0]
	if flags&flagReserved != 0 {
		r.Fatalf("encoded header has non-zero reserved flag bits: 0x%02x", flags)
	}
	if (flags&flagPrefix != 0) != tok.IsPrefix {
		r.Fatalf("encoded flagPrefix=%v != tok.IsPrefix=%v", flags&flagPrefix != 0, tok.IsPrefix)
	}
	if gotHash := binary.LittleEndian.Uint64(raw[1:9]); gotHash != tok.Target.EnclosingFuncHash {
		r.Fatalf("encoded EnclosingFuncHash=0x%x, want 0x%x", gotHash, tok.Target.EnclosingFuncHash)
	}
	nameLen, nVarint := binary.Uvarint(raw[9:])
	if nVarint <= 0 || (nVarint > 1 && raw[9+nVarint-1] == 0x00) {
		r.Fatalf("encoded TestName length varint at header[9:] is malformed or non-minimal (n=%d)", nVarint)
	}
	if nameLen != uint64(len(tok.Target.TestName)) {
		r.Fatalf("encoded TestName length=%d, want %d", nameLen, len(tok.Target.TestName))
	}
	hdrEnd := 9 + nVarint + int(nameLen)
	if hdrEnd > len(raw) {
		r.Fatalf("encoded TestName extends past token end: hdrEnd=%d len=%d", hdrEnd, len(raw))
	}
	if gotName := string(raw[9+nVarint : hdrEnd]); gotName != tok.Target.TestName {
		r.Fatalf("encoded TestName=%q, want %q", gotName, tok.Target.TestName)
	}

	wirePayload := raw[hdrEnd:]
	isDeflated := flags&flagDeflated != 0
	var uncompressed []byte
	if isDeflated {
		br := bytes.NewReader(wirePayload)
		fr := flate.NewReader(br)
		decomp, rerr := io.ReadAll(fr)
		_ = fr.Close()
		if rerr != nil {
			r.Fatalf("encoded deflated payload failed decompression: %v", rerr)
		}
		if br.Len() != 0 {
			r.Fatalf("encoded deflated payload left %d trailing bytes", br.Len())
		}
		if len(decomp) > MaxDecompressedBytes {
			r.Fatalf("encoded token set flagDeflated on %d-byte stream exceeding 1 MiB cap", len(decomp))
		}
		if len(wirePayload) >= len(decomp) {
			r.Fatalf("encoded token set flagDeflated without byte reduction: compressed=%d uncompressed=%d",
				len(wirePayload), len(decomp))
		}
		uncompressed = decomp
	} else {
		uncompressed = wirePayload
		if len(uncompressed) > 0 && len(uncompressed) <= MaxDecompressedBytes {
			var cbuf bytes.Buffer
			fw, _ := flate.NewWriter(&cbuf, flate.BestCompression)
			_, _ = fw.Write(uncompressed)
			_ = fw.Close()
			if cbuf.Len() < len(uncompressed) {
				r.Fatalf("encoded token omitted flagDeflated when <= 1 MiB payload compressed smaller (%d < %d)",
					cbuf.Len(), len(uncompressed))
			}
		}
	}

	auditCanonicalWireOpcodes(r, uncompressed, tok.IsPrefix)

	decoded, derr := hooks.decodeToken(encoded)
	if derr != nil {
		r.Fatalf("decodeToken rejected valid encoded token: %v", derr)
	}
	wantEvents := canonicalizeNaNEvents(tok.Events)
	if decoded.Target != tok.Target || decoded.IsPrefix != tok.IsPrefix || !EqualEvents(decoded.Events, wantEvents) {
		r.Fatalf("token round-trip mismatch: got=%+v wantTarget=%+v wantPrefix=%v",
			decoded, tok.Target, tok.IsPrefix)
	}
	if reencoded := hooks.encodeToken(decoded); reencoded != encoded {
		r.Fatalf("re-encoded token is not identical to initial encoding")
	}

	wantDigest := sha256.Sum256(uncompressed)
	if gotDigest := hooks.tapeDigest(decoded.Events); gotDigest != wantDigest || gotDigest != hooks.tapeDigest(tok.Events) {
		r.Fatalf("tapeDigest mismatch against canonical wire opcode bytes")
	}

	nodes, balanced := hooks.buildSpanTree(decoded.Events)
	if !balanced {
		r.Fatalf("buildSpanTree reported unbalanced on valid decoded token")
	}
	assertSpanTreeMatchesOracle(r, decoded.Events, nodes, tok.IsPrefix)

	gotSummary := hooks.formatSummary(decoded.Events)
	wantSummary := refFormatSummaryFromSpanTree(nodes, decoded.Events)
	if gotSummary != wantSummary {
		r.Fatalf("FormatTapeSummary mismatch against span-tree depth-0 oracle:\ngot:\n%s\nwant:\n%s",
			gotSummary, wantSummary)
	}
	return decoded
}

func auditCanonicalWireOpcodes(r irFailReporter, raw []byte, isPrefix bool) {
	r.Helper()
	readMinUvarint := func(pos int) (uint64, int) {
		v, n := binary.Uvarint(raw[pos:])
		if n <= 0 || (n > 1 && raw[pos+n-1] == 0x00) {
			r.Fatalf("non-minimal or malformed wire varint at opcode offset %d (n=%d)", pos, n)
		}
		return v, pos + n
	}

	pos := 0
	depth := 0
	for pos < len(raw) {
		op := raw[pos]
		pos++
		switch {
		case op >= 0x01 && op <= 0x08:
			depth++
		case op >= 0x11 && op <= 0x18:
			var l uint64
			l, pos = readMinUvarint(pos)
			if l == 0 || l > uint64(len(raw)-pos) || !utf8.Valid(raw[pos:pos+int(l)]) {
				r.Fatalf("invalid tagged PushSpan payload at offset %d (len=%d)", pos, l)
			}
			pos += int(l)
			depth++
		case op == opPopSpan:
			if depth == 0 {
				r.Fatalf("unbalanced PopSpan in encoded wire stream at offset %d", pos-1)
			}
			depth--
		case op == opBoolFalse || op == opBoolTrue:
		case op == opInt || op == opUint || op == opChoice:
			_, pos = readMinUvarint(pos)
		case op == opFloat32:
			if len(raw)-pos < 4 {
				r.Fatalf("truncated float32 in encoded wire stream at offset %d", pos-1)
			}
			u := binary.LittleEndian.Uint32(raw[pos : pos+4])
			if !IsCanonicalFloat32Bits(u) {
				r.Fatalf("non-canonical float32 NaN bits 0x%08x in encoded wire stream", u)
			}
			pos += 4
		case op == opFloat64:
			if len(raw)-pos < 8 {
				r.Fatalf("truncated float64 in encoded wire stream at offset %d", pos-1)
			}
			u := binary.LittleEndian.Uint64(raw[pos : pos+8])
			if !IsCanonicalFloat64Bits(u) {
				r.Fatalf("non-canonical float64 NaN bits 0x%016x in encoded wire stream", u)
			}
			pos += 8
		case op == opBytes:
			var l uint64
			l, pos = readMinUvarint(pos)
			if l > uint64(len(raw)-pos) {
				r.Fatalf("truncated bytes payload in encoded wire stream")
			}
			pos += int(l)
		case op == opRunes:
			var l uint64
			l, pos = readMinUvarint(pos)
			if l > uint64(len(raw)-pos) || !utf8.Valid(raw[pos:pos+int(l)]) {
				r.Fatalf("invalid runes payload in encoded wire stream")
			}
			pos += int(l)
		default:
			r.Fatalf("unknown or non-wire opcode 0x%02x at offset %d", op, pos-1)
		}
	}
	if !isPrefix && depth != 0 {
		r.Fatalf("complete encoded wire stream left %d unclosed spans", depth)
	}
}

func canonicalizeNaNEvents(events []Event) []Event {
	out := CloneEvents(events)
	for i := range out {
		switch out[i].Kind {
		case EvFloat32:
			u := uint32(out[i].UintVal)
			if isNaN32Bits(u) {
				u = CanonicalNaN32Bits
			}
			out[i].UintVal = uint64(u)
		case EvFloat64:
			if isNaN64Bits(out[i].UintVal) {
				out[i].UintVal = CanonicalNaN64Bits
			}
		}
	}
	return out
}

func assertSpanTreeOracle(t *testing.T, trial int, events []Event, nodes []SpanNode, isPrefix bool) {
	t.Helper()
	_ = trial
	assertSpanTreeMatchesOracle(t, events, nodes, isPrefix)
}

func assertSpanTreeMatchesOracle(r irFailReporter, events []Event, nodes []SpanNode, isPrefix bool) {
	r.Helper()
	want := []SpanNode{{
		Kind:   SpanRoot,
		Tag:    "",
		Parent: -1,
		Depth:  0,
		Start:  0,
		End:    len(events),
		Open:   false,
	}}
	stack := []int{0}
	for i, ev := range events {
		switch ev.Kind {
		case EvPushSpan:
			parent := stack[len(stack)-1]
			idx := len(want)
			want = append(want, SpanNode{
				Kind:   ev.SpanKind,
				Tag:    ev.Tag,
				Parent: parent,
				Depth:  len(stack),
				Start:  i,
				End:    len(events),
				Open:   true,
			})
			want[parent].Children = append(want[parent].Children, idx)
			stack = append(stack, idx)
		case EvPopSpan:
			if len(stack) <= 1 {
				r.Fatalf("unexpected unbalanced PopSpan at %d", i)
			}
			top := stack[len(stack)-1]
			want[top].End = i + 1
			want[top].Open = false
			stack = stack[:len(stack)-1]
		}
	}
	if !isPrefix && len(stack) != 1 {
		r.Fatalf("complete stream left %d unclosed spans", len(stack)-1)
	}
	if !reflect.DeepEqual(nodes, want) {
		r.Fatalf("BuildSpanTree mismatch:\ngot:  %+v\nwant: %+v", nodes, want)
	}
}

func refFormatPrimitive(ev Event) (string, bool) {
	switch ev.Kind {
	case EvPushSpan, EvPopSpan:
		return "", false
	case EvBool:
		return strconv.FormatBool(ev.BoolVal), true
	case EvInt:
		return strconv.FormatInt(ev.IntVal, 10), true
	case EvUint:
		return strconv.FormatUint(ev.UintVal, 10), true
	case EvFloat32:
		return strconv.FormatFloat(float64(math.Float32frombits(uint32(ev.UintVal))), 'g', -1, 32), true
	case EvFloat64:
		return strconv.FormatFloat(math.Float64frombits(ev.UintVal), 'g', -1, 64), true
	case EvChoice:
		return "arm#" + strconv.FormatUint(ev.UintVal, 10), true
	case EvBytes:
		return "0x" + hex.EncodeToString(ev.BytesVal), true
	case EvRunes:
		return strconv.Quote(ev.StrVal), true
	default:
		return "", false
	}
}

func refFormatSummaryFromSpanTree(nodes []SpanNode, events []Event) string {
	if len(nodes) == 0 {
		return ""
	}
	var lines []string
	drawIdx := 0
	for _, childIdx := range nodes[0].Children {
		n := nodes[childIdx]
		switch n.Kind {
		case SpanDraw:
			label := n.Tag
			if label == "" {
				label = "#" + strconv.Itoa(drawIdx)
			}
			drawIdx++

			var vals []string
			for i := n.Start + 1; i < n.End; i++ {
				if s, ok := refFormatPrimitive(events[i]); ok {
					vals = append(vals, s)
				}
			}
			rhs := strings.Join(vals, ", ")
			if len(vals) == 0 {
				if n.Open {
					rhs = "<in-progress>"
				} else {
					rhs = "<singleton>"
				}
			}
			lines = append(lines, "draw "+label+" = "+rhs)

		case SpanCollection:
			stepIdx := 0
			for _, colChildIdx := range n.Children {
				act := nodes[colChildIdx]
				if act.Kind != SpanAction {
					continue
				}
				contentEnd := act.End
				if !act.Open && contentEnd > act.Start {
					contentEnd--
				}
				branchStart := contentEnd
				branchTag := ""
				hasBranch := false
				for _, actChildIdx := range act.Children {
					ch := nodes[actChildIdx]
					if ch.Kind == SpanBranch {
						branchStart = ch.Start
						branchTag = ch.Tag
						hasBranch = true
						break
					}
				}
				opChoiceIdx := -1
				opStr := ""
				nextChildCursor := 0
				for i := act.Start + 1; i < branchStart; i++ {
					for nextChildCursor < len(act.Children) && nodes[act.Children[nextChildCursor]].End <= i {
						nextChildCursor++
					}
					if nextChildCursor < len(act.Children) {
						ch := nodes[act.Children[nextChildCursor]]
						if i >= ch.Start && i < ch.End {
							i = ch.End - 1
							continue
						}
					}
					if events[i].Kind == EvChoice {
						opChoiceIdx = i
						opStr = strconv.FormatUint(events[i].UintVal, 10)
						break
					}
				}
				if opStr == "" && hasBranch && branchTag != "" {
					opStr = branchTag
				}

				var vals []string
				for i := act.Start + 1; i < contentEnd; i++ {
					if i == opChoiceIdx {
						continue
					}
					if s, ok := refFormatPrimitive(events[i]); ok {
						vals = append(vals, s)
					}
				}

				prefix := "step #" + strconv.Itoa(stepIdx)
				if opStr != "" {
					prefix += " (op " + opStr + ")"
				}
				stepIdx++

				switch {
				case len(vals) > 0:
					lines = append(lines, prefix+" = "+strings.Join(vals, ", "))
				case act.Open:
					lines = append(lines, prefix+" = <in-progress>")
				default:
					lines = append(lines, prefix)
				}
			}
		}
	}
	return strings.Join(lines, "\n")
}

func auditMalformedTokenRejected(
	r irFailReporter,
	hooks wireCodecHooks,
	rawToken string,
	wantKind DecodeErrorKind,
	wantOffset int,
	wantOpcode byte,
	wantSpan SpanKind,
	wantDepth int,
) {
	r.Helper()
	_, derr := hooks.decodeToken(rawToken)
	if derr == nil {
		r.Fatalf("expected DecodeToken error %v, got nil", wantKind)
	}
	if !errors.Is(derr, wantKind) {
		r.Fatalf("errors.Is(%v, %v) = false", derr, wantKind)
	}
	otherKind := ErrBadPrefix
	if wantKind == ErrBadPrefix {
		otherKind = ErrUnknownOpcode
	}
	if errors.Is(derr, otherKind) {
		r.Fatalf("errors.Is(%v, %v) = true, want false", derr, otherKind)
	}
	var de *DecodeError
	if !errors.As(derr, &de) {
		r.Fatalf("error %T is not *DecodeError", derr)
	}
	if de.Kind != wantKind || de.Offset != wantOffset || de.Opcode != wantOpcode || de.Span != wantSpan || de.Depth != wantDepth {
		r.Fatalf("DecodeError = %+v, want Kind=%v Offset=%d Opcode=0x%02x Span=%v Depth=%d",
			de, wantKind, wantOffset, wantOpcode, wantSpan, wantDepth)
	}
}

func patternedBytes(n int) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = byte(1 + (i*37)%255)
	}
	return out
}

func patternedUTF8Bytes(n int) string {
	var b strings.Builder
	b.Grow(n)
	i := 0
	for b.Len() < n {
		rem := n - b.Len()
		switch {
		case rem >= 4 && i%5 == 0:
			b.WriteRune('\U0001F600')
		case rem >= 3 && i%3 == 0:
			b.WriteRune('\u200B')
		case rem >= 2 && i%2 == 0:
			b.WriteRune('α')
		default:
			b.WriteByte(byte('a' + (i % 26)))
		}
		i++
	}
	return b.String()
}

func genValidEventStream(rng *rand.Rand, allowOpen bool, maxOps int) []Event {
	var out []Event
	depth := 0
	n := rng.IntN(maxOps + 1)
	for range n {
		choice := rng.IntN(10)
		switch choice {
		case 0:
			sk := SpanKind(1 + rng.IntN(8))
			tag := ""
			if rng.IntN(8) == 0 {
				targetBytes := 126 + rng.IntN(135)
				var tb strings.Builder
				tb.Grow(targetBytes)
				for tb.Len() < targetBytes {
					rem := targetBytes - tb.Len()
					if rem >= 2 && rng.IntN(4) == 0 {
						tb.WriteRune('α')
					} else {
						tb.WriteByte(byte('a' + rng.IntN(26)))
					}
				}
				tag = tb.String()
			} else if rng.IntN(2) == 0 {
				tag = "tag_" + string(rune('a'+rng.IntN(26)))
			}
			out = append(out, PushSpanEvent(sk, tag))
			depth++
		case 1:
			if depth > 0 {
				out = append(out, PopSpanEvent())
				depth--
			}
		case 2:
			out = append(out, BoolEvent(rng.IntN(2) == 1))
		case 3:
			out = append(out, IntEvent(int64(rng.Uint64())))
		case 4:
			out = append(out, UintEvent(rng.Uint64()))
		case 5:
			f := math.Float32frombits(rng.Uint32())
			out = append(out, Float32Event(f))
		case 6:
			f := math.Float64frombits(rng.Uint64())
			out = append(out, Float64Event(f))
		case 7:
			out = append(out, ChoiceEvent(rng.Uint64N(64)))
		case 8:
			if rng.IntN(8) == 0 {
				bl := 126 + rng.IntN(135)
				buf := make([]byte, bl)
				for i := range buf {
					buf[i] = byte(1 + rng.IntN(255))
				}
				out = append(out, BytesEvent(buf))
				break
			}
			bl := rng.IntN(8)
			buf := make([]byte, bl)
			for i := range buf {
				buf[i] = byte(rng.Uint32())
			}
			out = append(out, BytesEvent(buf))
		case 9:
			if rng.IntN(8) == 0 {
				targetBytes := 129 + rng.IntN(132)
				var sb strings.Builder
				sb.Grow(targetBytes + 4)
				for sb.Len() < targetBytes {
					r := rune(rng.IntN(int(maxScalar) + 1))
					if r >= surrogateLo && r <= surrogateHi {
						r = 'a'
					}
					sb.WriteRune(r)
				}
				out = append(out, RunesEvent(sb.String()))
				break
			}
			rl := rng.IntN(6)
			rs := make([]rune, rl)
			for i := range rs {
				r := rune(rng.IntN(int(maxScalar) + 1))
				if r >= surrogateLo && r <= surrogateHi {
					r = 'a'
				}
				rs[i] = r
			}
			out = append(out, RunesEvent(string(rs)))
		}
	}
	if !allowOpen {
		for depth > 0 {
			out = append(out, PopSpanEvent())
			depth--
		}
	}
	return out
}

// --- Harness Fault-Injection Self-Tests ---

func TestIRHarnessAuditorsDetectInjectedFaults(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x51a71f10, 0x001e7e10))
	sampleTok := Token{
		Target: MakeTargetID("TestSelfAudit/sub", "pkg.TestSelfAudit.func1"),
		Events: []Event{
			PushSpanEvent(SpanDraw, "x"),
			PushSpanEvent(SpanPermSlice, ""),
			PushSpanEvent(SpanPermSlice, "P"),
			PopSpanEvent(),
			PopSpanEvent(),
			UintEvent(7),
			RunesEvent("ok"),
			PopSpanEvent(),
		},
	}
	driverTok := Token{
		Target: sampleTok.Target,
		Events: []Event{
			PushSpanEvent(SpanDraw, "x"),
			UintEvent(7),
			PopSpanEvent(),
			PushSpanEvent(SpanCollection, ""),
			IntEvent(1),
			PushSpanEvent(SpanAction, ""),
			ChoiceEvent(2),
			PushSpanEvent(SpanBranch, "2"),
			IntEvent(42),
			PopSpanEvent(),
			PopSpanEvent(),
			PopSpanEvent(),
		},
	}
	malformedTok := "assay2:bad"

	// Positive baseline controls: unmodified production hooks MUST pass every auditor cleanly.
	if failed, msg := runIRAuditCapture(func(r irFailReporter) {
		auditFloatRank(r, prodFloatRankHooks(), 32, FloatSubnormal|FloatInf|FloatNaN, nil)
		auditFloatRank(r, prodFloatRankHooks(), 64, FloatSubnormal|FloatInf|FloatNaN, nil)
		auditAlphabetRank(r, prodByteAlphabetHooks(ByteRangeAlphabet('a', 'd')), 3, rng)
		auditAlphabetRank(r, prodRuneAlphabetHooks(CustomRuneAlphabet("αβγ")), 3, rng)
		_ = auditTokenCodec(r, prodWireCodecHooks(), sampleTok)
		_ = auditTokenCodec(r, prodWireCodecHooks(), driverTok)
		auditMalformedTokenRejected(r, prodWireCodecHooks(), malformedTok, ErrBadPrefix, -1, 0, 0, 0)
	}); failed {
		t.Fatalf("positive baseline control unexpectedly failed IR harness auditor: %s", msg)
	}

	mustDetect := func(name string, fn func(r irFailReporter)) {
		t.Helper()
		failed, msg := runIRAuditCapture(fn)
		if !failed || msg == "" {
			t.Fatalf("%s: expected auditor to reject injected single-point fault loudly, got passed", name)
		}
	}

	// 1. Float rank: bijective swap of two interior ranks (invertible, but violates IEEE-754 total-order monotonicity).
	mustDetect("float_non_monotonic_rank_swap", func(r irFailReporter) {
		hooks := prodFloatRankHooks()
		origR2B := hooks.rankToBits
		origB2R := hooks.bitsToRank
		u1, _ := origR2B(32, 1, 0)
		u2, _ := origR2B(32, 2, 0)
		hooks.rankToBits = func(bits uint8, rank uint64, flags FloatFlags) (uint64, bool) {
			if bits == 32 && flags == 0 {
				if rank == 1 {
					return u2, true
				}
				if rank == 2 {
					return u1, true
				}
			}
			return origR2B(bits, rank, flags)
		}
		hooks.bitsToRank = func(bits uint8, u uint64, flags FloatFlags) (uint64, bool) {
			if bits == 32 && flags == 0 {
				if u == u2 {
					return 1, true
				}
				if u == u1 {
					return 2, true
				}
			}
			return origB2R(bits, u, flags)
		}
		hooks.validateWire = func(bits uint8, u uint64, flags FloatFlags, minR, maxR uint64) (uint64, uint64, bool) {
			rk, ok := hooks.bitsToRank(bits, u, flags)
			if !ok || rk < minR || rk > maxR {
				return 0, 0, false
			}
			return u, rk, true
		}
		auditFloatRank(r, hooks, 32, 0, nil)
	})

	// 2. Float rank: non-invertible bitsToRank mapping.
	mustDetect("float_non_invertible_round_trip", func(r irFailReporter) {
		hooks := prodFloatRankHooks()
		origB2R := hooks.bitsToRank
		hooks.bitsToRank = func(bits uint8, u uint64, flags FloatFlags) (uint64, bool) {
			rk, ok := origB2R(bits, u, flags)
			if ok && rk == 1 {
				return 2, true
			}
			return rk, ok
		}
		auditFloatRank(r, hooks, 64, 0, nil)
	})

	// 3. Float rank: out-of-bounds maxRank+1 acceptance or Card() overflow failure.
	mustDetect("float_endpoint_and_card_overflow", func(r irFailReporter) {
		hooks := prodFloatRankHooks()
		hooks.uintCard = func(min, max uint64) (uint64, bool) {
			return max - min + 1, true // wraps to (0, true) on [0, MaxUint64]
		}
		auditFloatRank(r, hooks, 32, 0, nil)
	})

	// 4. Byte alphabet: non-invertible DecodeBytesRank collision.
	mustDetect("byte_alphabet_non_invertible_decode", func(r irFailReporter) {
		hooks := prodByteAlphabetHooks(ByteRangeAlphabet('a', 'c'))
		origDec := hooks.decodeRank
		hooks.decodeRank = func(length int, rank uint64) ([]byte, bool) {
			if length == 1 && rank == 1 {
				return origDec(1, 0)
			}
			return origDec(length, rank)
		}
		auditAlphabetRank(r, hooks, 2, rng)
	})

	// 5. Rune alphabet: invertible swap violating fixed-length alphabet-index lexicographic monotonicity.
	mustDetect("rune_alphabet_non_monotonic_lex_order", func(r irFailReporter) {
		alpha := CustomRuneAlphabet("xyz")
		hooks := prodRuneAlphabetHooks(alpha)
		origDec := hooks.decodeRank
		origEnc := hooks.encodeRank
		s1, _ := origDec(2, 1)
		s2, _ := origDec(2, 2)
		hooks.decodeRank = func(length int, rank uint64) (string, bool) {
			if length == 2 && rank == 1 {
				return s2, true
			}
			if length == 2 && rank == 2 {
				return s1, true
			}
			return origDec(length, rank)
		}
		hooks.encodeRank = func(s string) (uint64, bool) {
			if s == s2 {
				return 1, true
			}
			if s == s1 {
				return 2, true
			}
			return origEnc(s)
		}
		auditAlphabetRank(r, hooks, 2, rng)
	})

	// 6. Alphabet Card() overflow disagreement at the uint64 power cliff.
	mustDetect("alphabet_card_overflow_disagreement", func(r irFailReporter) {
		hooks := prodByteAlphabetHooks(FullByteAlphabet())
		origCard := hooks.card
		hooks.card = func(minLen, maxLen int) (uint64, bool) {
			if minLen == 8 && maxLen == 8 {
				return math.MaxUint64, true
			}
			return origCard(minLen, maxLen)
		}
		auditAlphabetRank(r, hooks, 2, rng)
	})

	// 7. Wire codec: non-canonical padded base64url framing accepted by lenient decoder.
	mustDetect("wire_non_canonical_padded_base64url", func(r irFailReporter) {
		hooks := prodWireCodecHooks()
		hooks.encodeToken = func(tok Token) string {
			return EncodeToken(tok) + "="
		}
		hooks.decodeToken = func(s string) (Token, error) {
			return DecodeToken(strings.TrimRight(s, "="))
		}
		_ = auditTokenCodec(r, hooks, sampleTok)
	})

	// 8. Wire codec: non-minimal overlong header TestName length varint (even if decoder leniently accepts it).
	mustDetect("wire_non_minimal_header_varint", func(r irFailReporter) {
		hooks := prodWireCodecHooks()
		hooks.encodeToken = func(tok Token) string {
			payload := encodeEvents(tok.Events)
			overlongLen := []byte{byte(len(tok.Target.TestName)) | 0x80, 0x00}
			return rawWireHeaderAndPayload(0, tok.Target.EnclosingFuncHash, overlongLen, []byte(tok.Target.TestName), payload)
		}
		hooks.decodeToken = func(string) (Token, error) {
			return sampleTok, nil
		}
		_ = auditTokenCodec(r, hooks, sampleTok)
	})

	// 9. Wire codec: non-minimal overlong opcode varint inside payload (even if decoder and digest collude).
	mustDetect("wire_non_minimal_opcode_varint", func(r irFailReporter) {
		uintTok := Token{
			Target: sampleTok.Target,
			Events: []Event{UintEvent(7)},
		}
		overlongOps := []byte{opUint, 0x87, 0x00}
		hooks := prodWireCodecHooks()
		hooks.encodeToken = func(tok Token) string {
			return rawWireToken(0, tok.Target, overlongOps)
		}
		hooks.decodeToken = func(string) (Token, error) {
			return uintTok, nil
		}
		hooks.tapeDigest = func([]Event) [sha256.Size]byte {
			return sha256.Sum256(overlongOps)
		}
		_ = auditTokenCodec(r, hooks, uintTok)
	})

	// 10a. Wire codec: compression gating violation (deflating when compressed >= uncompressed).
	mustDetect("wire_compression_gate_expanding_deflate", func(r irFailReporter) {
		hooks := prodWireCodecHooks()
		hooks.encodeToken = func(tok Token) string {
			return rawWireToken(flagDeflated, tok.Target, deflateBytes(encodeEvents(tok.Events)))
		}
		_ = auditTokenCodec(r, hooks, Token{
			Target: sampleTok.Target,
			Events: []Event{BoolEvent(true)},
		})
	})

	// 10b. Wire codec: compression gating violation (omitting deflate when <= 1 MiB payload compresses strictly smaller).
	mustDetect("wire_compression_gate_missing_deflate", func(r irFailReporter) {
		hooks := prodWireCodecHooks()
		hooks.encodeToken = func(tok Token) string {
			return rawWireToken(0, tok.Target, encodeEvents(tok.Events))
		}
		_ = auditTokenCodec(r, hooks, Token{
			Target: sampleTok.Target,
			Events: slices.Repeat([]Event{BoolEvent(true)}, 64),
		})
	})

	// 11. Wire codec: depth-0 SpanDraw and Driver SpanAction text-rendering fidelity mismatch.
	mustDetect("wire_depth0_spandraw_summary_mismatch", func(r irFailReporter) {
		hooks := prodWireCodecHooks()
		hooks.formatSummary = func([]Event) string {
			return "draw wrong = 0"
		}
		_ = auditTokenCodec(r, hooks, sampleTok)
	})
	mustDetect("wire_depth0_driver_spanaction_summary_dropped", func(r irFailReporter) {
		hooks := prodWireCodecHooks()
		hooks.formatSummary = func([]Event) string {
			return "draw x = 7"
		}
		_ = auditTokenCodec(r, hooks, driverTok)
	})

	// 12. Wire codec: malformed token silently accepted instead of rejected with structured DecodeError.
	mustDetect("wire_malformed_token_accepted", func(r irFailReporter) {
		hooks := prodWireCodecHooks()
		hooks.decodeToken = func(string) (Token, error) {
			return sampleTok, nil
		}
		auditMalformedTokenRejected(r, hooks, malformedTok, ErrBadPrefix, -1, 0, 0, 0)
	})

	// 13. Wire codec: out-of-range untagged (0x09) and tagged (0x19) span opcodes rejected by canonical wire auditor.
	for _, badCase := range []struct {
		name string
		ops  []byte
	}{
		{"wire_out_of_range_untagged_span_0x09", []byte{0x09, opPopSpan}},
		{"wire_out_of_range_tagged_span_0x19", []byte{0x19, 0x01, 'a', opPopSpan}},
	} {
		mustDetect(badCase.name, func(r irFailReporter) {
			stubTok := Token{
				Target: sampleTok.Target,
				Events: []Event{PushSpanEvent(SpanPermSlice, ""), PopSpanEvent()},
			}
			hooks := prodWireCodecHooks()
			hooks.encodeToken = func(tok Token) string {
				return rawWireToken(0, tok.Target, badCase.ops)
			}
			hooks.decodeToken = func(string) (Token, error) {
				return stubTok, nil
			}
			hooks.tapeDigest = func([]Event) [sha256.Size]byte {
				return sha256.Sum256(badCase.ops)
			}
			_ = auditTokenCodec(r, hooks, stubTok)
		})
	}
}
