package assay

import (
	"math"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/ir"
)

// fuzzDecoder implements split-from-both-ends deterministic []byte decoding
// for MakeFuzz: structural and control choices consume right-to-left from tail
// while payload values consume left-to-right from head, maintaining
// 0 <= head <= tail <= len(buf) with zero escape framing.
type fuzzDecoder struct {
	buf  []byte
	head int
	tail int
}

func newFuzzDecoder(data []byte) *fuzzDecoder {
	return &fuzzDecoder{
		buf:  data,
		head: 0,
		tail: len(data),
	}
}

func minByteWidth(span uint64) int {
	switch {
	case span <= 0xFF:
		return 1
	case span <= 0xFFFF:
		return 2
	case span <= 0xFFFFFF:
		return 3
	case span <= 0xFFFFFFFF:
		return 4
	case span <= 0xFFFFFFFFFF:
		return 5
	case span <= 0xFFFFFFFFFFFF:
		return 6
	case span <= 0xFFFFFFFFFFFFFF:
		return 7
	default:
		return 8
	}
}

func readLEWidth(b []byte) uint64 {
	var v uint64
	for i, by := range b {
		v |= uint64(by) << (8 * uint(i))
	}
	return v
}

func (f *fuzzDecoder) drawTailRaw(width int) (uint64, bool) {
	rem := f.tail - f.head
	if rem <= 0 {
		return 0, false
	}
	take := min(width, rem)
	f.tail -= take
	return readLEWidth(f.buf[f.tail : f.tail+take]), true
}

func (f *fuzzDecoder) drawHeadRaw(width int) (uint64, bool) {
	rem := f.tail - f.head
	if rem <= 0 {
		return 0, false
	}
	take := min(width, rem)
	v := readLEWidth(f.buf[f.head : f.head+take])
	f.head += take
	return v, true
}

func (f *fuzzDecoder) chooseBool(p float64) bool {
	if p <= 0 {
		return false
	}
	if p >= 1 {
		return true
	}
	raw, ok := f.drawTailRaw(1)
	if !ok {
		return false
	}
	return (raw & 1) == 1
}

func (f *fuzzDecoder) chooseChoice(weights []uint32) uint64 {
	var pos []uint64
	for i, w := range weights {
		if w > 0 {
			pos = append(pos, uint64(i))
		}
	}
	if len(pos) == 0 {
		return 0
	}
	if len(pos) == 1 {
		return pos[0]
	}
	span := uint64(len(pos) - 1)
	raw, ok := f.drawTailRaw(minByteWidth(span))
	if !ok {
		return pos[0]
	}
	return pos[int(raw%uint64(len(pos)))]
}

func (f *fuzzDecoder) choosePermDigit(maxDigit int64) int64 {
	if maxDigit <= 0 {
		return 0
	}
	span := uint64(maxDigit)
	raw, ok := f.drawTailRaw(minByteWidth(span))
	if !ok {
		return 0
	}
	return int64(raw % (span + 1))
}

// chooseLen decodes a variable length in [minLen, maxLen] from tail using a
// fixed modulus (span + 1) decoupled from remaining byte count and clamps the
// result to min(L, tail - head).
func (f *fuzzDecoder) chooseLen(minLen, maxLen int) int {
	if minLen >= maxLen {
		return minLen
	}
	span := uint64(maxLen - minLen)
	lenWidth := minByteWidth(span)
	rem := f.tail - f.head
	if rem <= lenWidth || rem-lenWidth <= minLen {
		return minLen
	}
	f.tail -= lenWidth
	raw := readLEWidth(f.buf[f.tail : f.tail+lenWidth])
	l := minLen + int(raw%(span+1))
	return min(l, f.tail-f.head)
}

func (f *fuzzDecoder) chooseU64Payload(lo, hi, target uint64) uint64 {
	if lo >= hi {
		return lo
	}
	span := hi - lo
	raw, ok := f.drawHeadRaw(minByteWidth(span))
	if !ok {
		return target
	}
	if span == math.MaxUint64 {
		return raw
	}
	return lo + (raw % (span + 1))
}

func (f *fuzzDecoder) chooseInt(minV, maxV, target int64) int64 {
	if minV >= maxV {
		return minV
	}
	const signBit = uint64(1) << 63
	lo := uint64(minV) ^ signBit
	hi := uint64(maxV) ^ signBit
	tgt := uint64(target) ^ signBit
	u := f.chooseU64Payload(lo, hi, tgt)
	return int64(u ^ signBit)
}

func (f *fuzzDecoder) chooseBytes(minBytes, maxBytes int, alpha ir.ByteAlphabet) []byte {
	if minBytes == maxBytes && (minBytes == 0 || alpha.Len() == 1) {
		out := make([]byte, minBytes)
		if minBytes > 0 {
			tgt := alpha.Target()
			for i := range out {
				out[i] = tgt
			}
		}
		return out
	}
	n := f.chooseLen(minBytes, maxBytes)
	out := make([]byte, n)
	tgt := alpha.Target()
	aLen := alpha.Len()
	for i := range n {
		if f.head < f.tail {
			b := f.buf[f.head]
			f.head++
			if alpha.Contains(b) {
				out[i] = b
			} else {
				out[i] = alpha.At(uint64(b) % aLen)
			}
		} else {
			out[i] = tgt
		}
	}
	return out
}

func (f *fuzzDecoder) chooseSingleRuneFromHead(alpha ir.RuneAlphabet, elemW int) rune {
	if f.head >= f.tail {
		return alpha.Target()
	}
	r, width := utf8.DecodeRune(f.buf[f.head:f.tail])
	if !(r == utf8.RuneError && width == 1) && alpha.Contains(r) {
		f.head += width
		return r
	}
	take := min(elemW, f.tail-f.head)
	raw := readLEWidth(f.buf[f.head : f.head+take])
	f.head += take
	return alpha.At(raw % alpha.Len())
}

func (f *fuzzDecoder) chooseRunes(minRunes, maxRunes int, alpha ir.RuneAlphabet) string {
	if minRunes == maxRunes && (minRunes == 0 || alpha.Len() == 1) {
		if minRunes == 0 {
			return ""
		}
		return strings.Repeat(string(alpha.Target()), minRunes)
	}
	n := f.chooseLen(minRunes, maxRunes)
	if n == 0 {
		return ""
	}
	elemW := minByteWidth(alpha.Len() - 1)
	var b strings.Builder
	b.Grow(n)
	for range n {
		b.WriteRune(f.chooseSingleRuneFromHead(alpha, elemW))
	}
	return b.String()
}

func (f *fuzzDecoder) chooseRune(alpha ir.RuneAlphabet) rune {
	if alpha.Len() <= 1 {
		return alpha.Target()
	}
	elemW := minByteWidth(alpha.Len() - 1)
	return f.chooseSingleRuneFromHead(alpha, elemW)
}

// MakeFuzz bridges an Assay property prop into a native [*testing.F] fuzz
// target callback func(*[testing.T], []byte) using deterministic
// split-from-both-ends decoding. Panics if prop == nil, and the returned
// callback panics if called with a nil *[testing.T].
func MakeFuzz(prop func(*T)) func(*testing.T, []byte) {
	if prop == nil {
		panic("assay: MakeFuzz requires non-nil property")
	}
	return func(t *testing.T, data []byte) {
		if t == nil {
			panic("assay: MakeFuzz target called with nil *testing.T")
		}
		t.Helper()
		runMakeFuzzTarget(t, prop, data)
	}
}

func runMakeFuzzTarget(tb TB, prop func(*T), data []byte) {
	tb.Helper()
	env := newRunnerEnv(tb, resolvedConfig{})
	tr := env.runOneTrial(trialSpec{
		mode: modeMakeFuzz,
		fuzz: newFuzzDecoder(data),
	}, prop)
	if tr.outcome == outcomeFail || tr.outcome == outcomeUnexpectedGoexit {
		cbOutputs := invokeOnFailureCallbacks(tr.onFailure)
		tb.Errorf("%s", renderFuzzFailure(tr, cbOutputs))
	}
}
