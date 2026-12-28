package choicetree

import (
	"math/rand/v2"
	"strings"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/ir"
)

func fitBytesHint(b []byte, l int, alpha ir.ByteAlphabet) []byte {
	tgt := alpha.Target()
	out := make([]byte, l)
	n := min(len(b), l)
	for i := range n {
		c := b[i]
		if !alpha.Contains(c) {
			c = tgt
		}
		out[i] = c
	}
	for i := n; i < l; i++ {
		out[i] = tgt
	}
	return out
}

func decodeHintRunes(s string, maxRunes int, alpha ir.RuneAlphabet) []rune {
	tgt := alpha.Target()
	out := make([]rune, 0, min(maxRunes, len(s)))
	for i := 0; i < len(s) && len(out) < maxRunes; {
		r, width := utf8.DecodeRuneInString(s[i:])
		i += width
		if (r == utf8.RuneError && width == 1) || !alpha.Contains(r) {
			r = tgt
		}
		out = append(out, r)
	}
	return out
}

func padOrTrimRunes(rs []rune, l int, tgt rune) []rune {
	if l <= len(rs) {
		return rs[:l]
	}
	for len(rs) < l {
		rs = append(rs, tgt)
	}
	return rs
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
		out := make([]byte, l)
		tgt := alpha.Target()
		for i := range out {
			out[i] = tgt
		}
		return out, nil
	}
	var hintBytes []byte
	if hasHint {
		hintBytes = fitBytesHint(rawHint, l, alpha)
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
	// Non-enumerable overflow domain (AUTO mode only): try unexhausted hint first,
	// then synchronized boundary phase across [all-target, all-max], then random value-set dedup.
	w.nodeDepth++
	var chosen []byte
	var chosenKey ChoiceKey
	picked := false
	if hasHint {
		k := w.tree.internValue(ir.EvBytes, hintBytes)
		if !w.isKeyExhausted(k, true) {
			chosen = hintBytes
			chosenKey = k
			picked = true
		}
	}
	if !picked && w.inBoundaryPhase() {
		fills := [2]byte{alpha.Target(), alpha.At(alpha.Len() - 1)}
		startIdx := boundaryStartIdx(w.trialIdx, w.nodeDepth, 2)
		for off := range 2 {
			fill := fills[(startIdx+off)%2]
			buf := make([]byte, l)
			for i := range buf {
				buf[i] = fill
			}
			k := w.tree.internValue(ir.EvBytes, buf)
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
			buf := make([]byte, l)
			for i := range buf {
				buf[i] = SampleByte(w.rng, alpha)
			}
			k := w.tree.internValue(ir.EvBytes, buf)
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
	var rawRunes []rune
	var hasHint bool
	if !isSingleton && w.hasActiveHint() {
		if hs, ok := w.hint.HintRunes(minRunes, maxRunes, alpha); ok {
			rawRunes = decodeHintRunes(hs, maxRunes, alpha)
			hasHint = true
		}
	}
	l, err := w.chooseLenWithHint(minRunes, maxRunes, dist, int64(len(rawRunes)), hasHint)
	if err != nil {
		return "", err
	}
	if l == 0 {
		return "", nil
	}
	if alpha.Len() == 1 {
		var b strings.Builder
		r := alpha.Target()
		for range l {
			b.WriteRune(r)
		}
		return b.String(), nil
	}
	var hintRunes []rune
	if hasHint {
		hintRunes = padOrTrimRunes(rawRunes, l, alpha.Target())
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
			hintRank, _ = alpha.EncodeRunesRank(string(hintRunes))
		}
		rk, err := w.chooseU64(0, card-1, hintRank, hasHint, sampleFn, bounds)
		if err != nil {
			return "", err
		}
		s, _ := alpha.DecodeRunesRank(l, rk)
		return s, nil
	}
	// Non-enumerable overflow domain (AUTO mode only): try unexhausted hint first,
	// then synchronized boundary phase across deduplicated [target, At(0), At(len-1)], then random value-set dedup.
	w.nodeDepth++
	var chosen string
	var chosenKey ChoiceKey
	picked := false
	if hasHint {
		s := string(hintRunes)
		k := w.tree.internValue(ir.EvRunes, []byte(s))
		if !w.isKeyExhausted(k, true) {
			chosen = s
			chosenKey = k
			picked = true
		}
	}
	if !picked && w.inBoundaryPhase() {
		var fills [3]rune
		nb := 0
		addFill := func(r rune) {
			for i := range nb {
				if fills[i] == r {
					return
				}
			}
			fills[nb] = r
			nb++
		}
		addFill(alpha.Target())
		addFill(alpha.At(0))
		addFill(alpha.At(alpha.Len() - 1))
		startIdx := boundaryStartIdx(w.trialIdx, w.nodeDepth, nb)
		for off := range nb {
			r := fills[(startIdx+off)%nb]
			var b strings.Builder
			b.Grow(l)
			for range l {
				b.WriteRune(r)
			}
			s := b.String()
			k := w.tree.internValue(ir.EvRunes, []byte(s))
			if !w.isKeyExhausted(k, true) {
				chosen = s
				chosenKey = k
				picked = true
				break
			}
		}
	}
	if !picked {
		for range valueDedupRetries {
			var b strings.Builder
			b.Grow(l)
			for range l {
				b.WriteRune(SampleRune(w.rng, alpha))
			}
			s := b.String()
			k := w.tree.internValue(ir.EvRunes, []byte(s))
			chosen = s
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
	return chosen, nil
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
			rs := padOrTrimRunes(decodeHintRunes(hs, 1, alpha), 1, alpha.Target())
			hintIdx, _ = alpha.IndexOf(rs[0])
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
