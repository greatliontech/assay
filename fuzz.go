package assay

import (
	"math"
	"math/bits"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/choicetree"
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

func newFuzzDecoder(data []byte) fuzzDecoder {
	return fuzzDecoder{
		buf:  data,
		head: 0,
		tail: len(data),
	}
}

func minByteWidth(span uint64) int {
	return (max(1, bits.Len64(span)) + 7) / 8
}

func singletonBytes(n int, b byte) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = b
	}
	return out
}

func singletonRunes(n int, r rune) string {
	if n == 0 {
		return ""
	}
	return strings.Repeat(string(r), n)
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

func (f *fuzzDecoder) chooseChoice(weights []uint32, recDepth, maxRecDepth int) uint64 {
	arm, _ := choicetree.SelectWeightedChoiceArm(weights, recDepth, maxRecDepth, nil, func(total uint64) uint64 {
		raw, ok := f.drawTailRaw(minByteWidth(total - 1))
		if !ok {
			return 0
		}
		return raw % total
	})
	return uint64(arm)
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
	u := f.chooseU64Payload(ir.Int64ToOrderU64(minV), ir.Int64ToOrderU64(maxV), ir.Int64ToOrderU64(target))
	return ir.OrderU64ToInt64(u)
}

func (f *fuzzDecoder) chooseBytes(minBytes, maxBytes int, alpha ir.ByteAlphabet) []byte {
	if minBytes == maxBytes && (minBytes == 0 || alpha.Len() == 1) {
		return singletonBytes(minBytes, alpha.Target())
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
		return singletonRunes(minRunes, alpha.Target())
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
	fd := newFuzzDecoder(data)
	tr := env.runOneTrial(trialSpec{
		mode: modeMakeFuzz,
		fuzz: &fd,
	}, prop)
	if tr.outcome == outcomeFail || tr.outcome == outcomeUnexpectedGoexit {
		capFD := newFuzzDecoder(data)
		capTr := env.runOneTrial(trialSpec{
			mode:         modeMakeFuzz,
			fuzz:         &capFD,
			captureDraws: true,
		}, prop)
		if capTr.outcome == outcomeFail || capTr.outcome == outcomeUnexpectedGoexit {
			tr = capTr
		}
		cbOutputs := invokeOnFailureCallbacks(tr.onFailure)
		tb.Errorf("%s", renderFuzzFailure(tr, cbOutputs))
	}
}
