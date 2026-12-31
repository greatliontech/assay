package choicetree

import (
	"bytes"
	"math/rand/v2"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/ir"
)

func (w *WalkCursor) chooseOverflowValue(
	kind ir.EventKind,
	hint []byte,
	hasHint bool,
	numBounds int,
	makeBound func(idx int) []byte,
	makeRand func(*rand.Rand) []byte,
) []byte {
	w.nodeDepth++
	var chosen []byte
	var chosenKey ChoiceKey
	picked := false
	if hasHint {
		k := w.tree.internValue(kind, hint)
		if !w.isKeyExhausted(k, true) {
			chosen = hint
			chosenKey = k
			picked = true
		}
	}
	if !picked && w.inBoundaryPhase() {
		startIdx := boundaryStartIdx(w.trialIdx, w.nodeDepth, numBounds)
		for off := range numBounds {
			buf := makeBound((startIdx + off) % numBounds)
			k := w.tree.internValue(kind, buf)
			if !w.isKeyExhausted(k, true) {
				chosen = buf
				chosenKey = k
				picked = true
				break
			}
		}
	}
	if !picked {
		for range valueDedupRetries {
			buf := makeRand(w.rng)
			k := w.tree.internValue(kind, buf)
			chosen = buf
			chosenKey = k
			if !w.isKeyExhausted(k, true) {
				break
			}
		}
	}
	w.advance(prefixStep{
		key:     chosenKey,
		finite:  false,
		isValue: true,
	})
	return chosen
}

// ChooseBytes draws a legal byte slice of length [minBytes, maxBytes] over
// alpha. Under MustExhaust, full-domain cardinality overflow is refused
// deterministically before length sampling. Whenever |alpha|^l fits in uint64,
// ChooseBytes draws via bijective mixed-radix rank intervals, and otherwise falls
// back to value-set deduplication (exact for <=256B, SHA-256 digest keyed for >256B).
func (w *WalkCursor) ChooseBytes(minBytes, maxBytes int, dist LenDist, alpha ir.ByteAlphabet) ([]byte, error) {
	if minBytes < 0 || maxBytes < minBytes || alpha.Len() == 0 {
		return nil, ErrDomainExhausted
	}
	if w.mustExh {
		if _, ok := alpha.Card(minBytes, maxBytes); !ok {
			return nil, ErrCardOverflow
		}
	}
	isSingleton := minBytes == maxBytes && (minBytes == 0 || alpha.Len() == 1)
	var rawHint []byte
	var hasHint bool
	if !isSingleton && w.hasActiveHint() {
		rawHint, hasHint = w.hint.HintBytes(minBytes, maxBytes, alpha)
	}
	l, err := w.chooseLenWithHint(minBytes, maxBytes, dist, int64(len(rawHint)), hasHint)
	if err != nil {
		return nil, err
	}
	if l == 0 {
		return []byte{}, nil
	}
	if alpha.Len() == 1 {
		return alpha.ProjectBytes(nil, l, l), nil
	}
	var hintBytes []byte
	if hasHint {
		hintBytes = alpha.ProjectBytes(rawHint, l, l)
	}
	if card, ok := ir.PowCard(alpha.Len(), l); ok {
		var bounds []uint64
		if w.inBoundaryPhase() {
			bounds = w.boundBuf[:0]
			bounds = appendUniqueU64(bounds, 0, 0, card-1)
			bounds = appendUniqueU64(bounds, card-1, 0, card-1)
			bounds = appendUniqueU64(bounds, 1, 0, card-1)
			bounds = appendUniqueU64(bounds, card/2, 0, card-1)
		}
		var hintRank uint64
		if hasHint {
			hintRank, _ = alpha.EncodeBytesRank(hintBytes)
		}
		r, err := w.chooseU64(0, card-1, hintRank, hasHint, nil, bounds)
		if err != nil {
			return nil, err
		}
		out, _ := alpha.DecodeBytesRank(l, r)
		return out, nil
	}
	fills := [2]byte{alpha.Target(), alpha.At(alpha.Len() - 1)}
	chosen := w.chooseOverflowValue(
		ir.EvBytes,
		hintBytes,
		hasHint,
		len(fills),
		func(idx int) []byte {
			return bytes.Repeat([]byte{fills[idx]}, l)
		},
		func(r *rand.Rand) []byte {
			buf := make([]byte, l)
			for i := range buf {
				buf[i] = SampleByte(r, alpha)
			}
			return buf
		},
	)
	return chosen, nil
}

// ChooseRunes draws a valid UTF-8 string of length [minRunes, maxRunes] runes
// over alpha with exact MustExhaust pre-check, mixed-radix rank intervals when
// |alpha|^l fits in uint64, and value-set deduplication (SHA-256 keyed >256B) on overflow.
func (w *WalkCursor) ChooseRunes(minRunes, maxRunes int, dist LenDist, alpha ir.RuneAlphabet) (string, error) {
	if minRunes < 0 || maxRunes < minRunes || alpha.Len() == 0 {
		return "", ErrDomainExhausted
	}
	if w.mustExh {
		if _, ok := alpha.Card(minRunes, maxRunes); !ok {
			return "", ErrCardOverflow
		}
	}
	isSingleton := minRunes == maxRunes && (minRunes == 0 || alpha.Len() == 1)
	var projHint string
	var hintRuneLen int
	var hasHint bool
	if !isSingleton && w.hasActiveHint() {
		if hs, ok := w.hint.HintRunes(minRunes, maxRunes, alpha); ok {
			projHint = alpha.ProjectString(hs, minRunes, maxRunes)
			hintRuneLen = utf8.RuneCountInString(projHint)
			hasHint = true
		}
	}
	l, err := w.chooseLenWithHint(minRunes, maxRunes, dist, int64(hintRuneLen), hasHint)
	if err != nil {
		return "", err
	}
	if l == 0 {
		return "", nil
	}
	if alpha.Len() == 1 {
		return alpha.ProjectString("", l, l), nil
	}
	var hintStr string
	if hasHint {
		if l == hintRuneLen {
			hintStr = projHint
		} else {
			hintStr = alpha.ProjectString(projHint, l, l)
		}
	}
	if card, ok := ir.PowCard(alpha.Len(), l); ok {
		base := alpha.Len()
		var bounds []uint64
		if w.inBoundaryPhase() {
			tgtIdx, _ := alpha.IndexOf(alpha.Target())
			var allTgt uint64
			for range l {
				allTgt = allTgt*base + tgtIdx
			}
			bounds = w.boundBuf[:0]
			bounds = appendUniqueU64(bounds, allTgt, 0, card-1)
			bounds = appendUniqueU64(bounds, 0, 0, card-1)
			bounds = appendUniqueU64(bounds, card-1, 0, card-1)
			bounds = appendUniqueU64(bounds, (card-1)/2, 0, card-1)
		}

		var sampleFn func(*rand.Rand) uint64
		if !w.mustExh && (alpha.Mode == ir.RuneModeUTF8 || alpha.Mode == ir.RuneModeAdversarialUTF8 || alpha.Mode == ir.RuneModeASCII) {
			sampleFn = func(r *rand.Rand) uint64 {
				var rk uint64
				for range l {
					idx, _ := alpha.IndexOf(SampleRune(r, alpha))
					rk = rk*base + idx
				}
				return rk
			}
		}
		var hintRank uint64
		if hasHint {
			hintRank, _ = alpha.EncodeRunesRank(hintStr)
		}
		rk, err := w.chooseU64(0, card-1, hintRank, hasHint, sampleFn, bounds)
		if err != nil {
			return "", err
		}
		s, _ := alpha.DecodeRunesRank(l, rk)
		return s, nil
	}
	var fills [3]rune
	nb := 0
	for _, r := range [3]rune{alpha.Target(), alpha.At(0), alpha.At(alpha.Len() - 1)} {
		dup := false
		for i := range nb {
			if fills[i] == r {
				dup = true
				break
			}
		}
		if !dup {
			fills[nb] = r
			nb++
		}
	}
	var hintRaw []byte
	if hasHint {
		hintRaw = []byte(hintStr)
	}
	chosen := w.chooseOverflowValue(
		ir.EvRunes,
		hintRaw,
		hasHint,
		nb,
		func(idx int) []byte {
			var enc [utf8.UTFMax]byte
			n := utf8.EncodeRune(enc[:], fills[idx])
			return bytes.Repeat(enc[:n], l)
		},
		func(r *rand.Rand) []byte {
			buf := make([]byte, 0, l)
			for range l {
				buf = utf8.AppendRune(buf, SampleRune(r, alpha))
			}
			return buf
		},
	)
	return string(chosen), nil
}

// ChooseRune draws a single legal rune from alpha.
func (w *WalkCursor) ChooseRune(alpha ir.RuneAlphabet) (rune, error) {
	if alpha.Len() == 0 {
		return 0, ErrDomainExhausted
	}
	if alpha.Len() == 1 {
		return alpha.Target(), nil
	}
	var hintIdx uint64
	var hasHint bool
	if w.hasActiveHint() {
		if hs, ok := w.hint.HintRunes(1, 1, alpha); ok {
			r, _ := utf8.DecodeRuneInString(alpha.ProjectString(hs, 1, 1))
			hintIdx, _ = alpha.IndexOf(r)
			hasHint = true
		}
	}
	hi := alpha.Len() - 1
	var bounds []uint64
	if w.inBoundaryPhase() {
		tgtIdx, _ := alpha.IndexOf(alpha.Target())
		bounds = w.boundBuf[:0]
		bounds = appendUniqueU64(bounds, tgtIdx, 0, hi)
		bounds = appendUniqueU64(bounds, 0, 0, hi)
		bounds = appendUniqueU64(bounds, hi, 0, hi)
		bounds = appendUniqueU64(bounds, hi/2, 0, hi)
	}
	var sampleFn func(*rand.Rand) uint64
	if !w.mustExh && (alpha.Mode == ir.RuneModeUTF8 || alpha.Mode == ir.RuneModeAdversarialUTF8 || alpha.Mode == ir.RuneModeASCII) {
		sampleFn = func(r *rand.Rand) uint64 {
			idx, _ := alpha.IndexOf(SampleRune(r, alpha))
			return idx
		}
	}
	idx, err := w.chooseU64(0, hi, hintIdx, hasHint, sampleFn, bounds)
	if err != nil {
		return 0, err
	}
	return alpha.At(idx), nil
}
