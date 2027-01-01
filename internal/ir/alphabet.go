package ir

import (
	"math/bits"
	"slices"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

const (
	surrogateLo rune = 0xD800
	surrogateHi rune = 0xDFFF
	maxScalar   rune = unicode.MaxRune                            // 0x10FFFF
	utf8Count        = uint64(0xD800) + uint64(0x10FFFF-0xE000+1) // 1,112,064
)

// ByteAlphabet defines a non-empty legal byte domain for Bytes generators,
// mixed-radix rank encoding, and coupled alphabet-intersection shrinking.
// Index 0 is always the shrink target.
type ByteAlphabet struct {
	isRange bool
	lo      byte
	hi      byte
	custom  []byte
	mask    [4]uint64
	inv     [256]uint8
}

// FullByteAlphabet returns the full 0x00..0xFF byte domain (target 0x00).
func FullByteAlphabet() ByteAlphabet {
	return ByteRangeAlphabet(0x00, 0xFF)
}

// ByteRangeAlphabet returns the contiguous inclusive byte domain [lo, hi]
// (target lo). Panics if lo > hi.
func ByteRangeAlphabet(lo, hi byte) ByteAlphabet {
	if lo > hi {
		panic("assay/ir: ByteRange requires lo <= hi")
	}
	a := ByteAlphabet{isRange: true, lo: lo, hi: hi}
	for b := int(lo); b <= int(hi); b++ {
		a.mask[b>>6] |= 1 << uint(b&63)
		a.inv[b] = uint8(b - int(lo))
	}
	return a
}

// CustomByteAlphabet defensively clones and deduplicates src in first-occurrence
// order (target alphabet[0]). Panics if src is empty.
func CustomByteAlphabet(src []byte) ByteAlphabet {
	if len(src) == 0 {
		panic("assay/ir: ByteAlphabet requires non-empty input")
	}
	a := ByteAlphabet{}
	dedup := make([]byte, 0, min(len(src), 256))
	for _, b := range src {
		if (a.mask[b>>6] & (1 << uint(b&63))) != 0 {
			continue
		}
		a.mask[b>>6] |= 1 << uint(b&63)
		a.inv[b] = uint8(len(dedup))
		dedup = append(dedup, b)
	}
	a.custom = dedup
	return a
}

// Len returns the number of distinct legal bytes in a (1..256).
func (a ByteAlphabet) Len() uint64 {
	if a.isRange {
		return uint64(a.hi) - uint64(a.lo) + 1
	}
	return uint64(len(a.custom))
}

// Target returns the shrink target byte (always At(0)).
func (a ByteAlphabet) Target() byte {
	if a.isRange {
		return a.lo
	}
	return a.custom[0]
}

// Contains reports whether b is in a.
func (a ByteAlphabet) Contains(b byte) bool {
	return (a.mask[b>>6] & (1 << uint(b&63))) != 0
}

// At returns the idx-th legal byte in a (0 <= idx < a.Len()).
func (a ByteAlphabet) At(idx uint64) byte {
	if a.isRange {
		return byte(uint64(a.lo) + idx)
	}
	return a.custom[idx]
}

// IndexOf returns the canonical index of b in a.
func (a ByteAlphabet) IndexOf(b byte) (uint64, bool) {
	if !a.Contains(b) {
		return 0, false
	}
	return uint64(a.inv[b]), true
}

// Intersect returns the non-empty intersection of a and b, preserving a's order.
func (a ByteAlphabet) Intersect(b ByteAlphabet) (ByteAlphabet, bool) {
	var common [4]uint64
	var anySet uint64
	for i := range 4 {
		common[i] = a.mask[i] & b.mask[i]
		anySet |= common[i]
	}
	if anySet == 0 {
		return ByteAlphabet{}, false
	}
	out := make([]byte, 0, 256)
	n := a.Len()
	for i := range n {
		v := a.At(i)
		if (common[v>>6] & (1 << uint(v&63))) != 0 {
			out = append(out, v)
		}
	}
	return CustomByteAlphabet(out), true
}

func normalizeProjectLenBounds(minLen, maxLen int) (int, int) {
	if minLen < 0 {
		minLen = 0
	}
	if maxLen < minLen {
		maxLen = minLen
	}
	return minLen, maxLen
}

// ProjectBytes returns a fresh non-nil byte slice of length
// clamp(len(src), minLen, maxLen) (after normalizing negative minLen to 0 and
// maxLen < minLen to minLen), replacing any byte outside a with a.Target() and
// padding short inputs up to minLen with a.Target() (using 0x00 when a is zero).
func (a ByteAlphabet) ProjectBytes(src []byte, minLen, maxLen int) []byte {
	minLen, maxLen = normalizeProjectLenBounds(minLen, maxLen)
	var tgt byte
	hasAlpha := a.Len() > 0
	if hasAlpha {
		tgt = a.Target()
	}
	n := min(len(src), maxLen)
	outLen := max(n, minLen)
	out := make([]byte, outLen)
	for i := range n {
		b := src[i]
		if hasAlpha && !a.Contains(b) {
			b = tgt
		}
		out[i] = b
	}
	for i := n; i < outLen; i++ {
		out[i] = tgt
	}
	return out
}

// Card returns the exact full-domain Bytes cardinality sum_{l=min..max} |a|^l.
func (a ByteAlphabet) Card(minLen, maxLen int) (uint64, bool) {
	return SeqCard(a.Len(), minLen, maxLen)
}

// EncodeBytesRank encodes b into its big-endian mixed-radix rank over a.
// Returns (0, false) if any byte is illegal or |a|^len(b) overflows uint64.
func (a ByteAlphabet) EncodeBytesRank(b []byte) (uint64, bool) {
	base := a.Len()
	if base == 0 {
		return 0, false
	}
	if _, ok := PowCard(base, len(b)); !ok {
		return 0, false
	}
	var rank uint64
	for _, v := range b {
		idx, ok := a.IndexOf(v)
		if !ok {
			return 0, false
		}
		rank = rank*base + idx
	}
	return rank, true
}

// DecodeBytesRank decodes a big-endian mixed-radix rank into a length-byte slice.
// Returns (nil, false) if length < 0, |a|^length overflows uint64, or rank >= |a|^length.
func (a ByteAlphabet) DecodeBytesRank(length int, rank uint64) ([]byte, bool) {
	base := a.Len()
	if length < 0 || base == 0 {
		return nil, false
	}
	card, ok := PowCard(base, length)
	if !ok || rank >= card {
		return nil, false
	}
	out := make([]byte, length)
	for i := length - 1; i >= 0; i-- {
		out[i] = a.At(rank % base)
		rank /= base
	}
	return out, true
}

// RuneSpan is a coalesced, stride-1, disjoint inclusive range of legal Unicode
// scalar values with its cumulative count prefix for O(log R) rank indexing.
type RuneSpan struct {
	Lo    rune
	Hi    rune
	Cumul uint64
}

type runeIdx struct {
	r   rune
	idx uint32
}

// RuneAlphabetMode distinguishes standard sampling profiles sharing a rune domain.
type RuneAlphabetMode uint8

const (
	RuneModeUTF8 RuneAlphabetMode = iota
	RuneModeAdversarialUTF8
	RuneModeASCII
	RuneModeCustom
	RuneModeTable
)

// RuneAlphabet defines a non-empty legal Unicode scalar domain for String and
// Rune generators, mixed-radix rank encoding, and coupled shrinking.
type RuneAlphabet struct {
	Mode   RuneAlphabetMode
	target rune
	total  uint64
	spans  []RuneSpan // sorted disjoint scalar ranges (used for interval modes)
	custom []rune     // first-occurrence deduplicated runes (used for RuneModeCustom)
	sorted []runeIdx  // sorted index table for O(log n) lookup in RuneModeCustom
}

// UTF8Alphabet returns the full 1,112,064-rune valid Unicode scalar domain
// (target 'a').
func UTF8Alphabet() RuneAlphabet {
	return RuneAlphabet{
		Mode:   RuneModeUTF8,
		target: 'a',
		total:  utf8Count,
		spans: []RuneSpan{
			{Lo: 0x0000, Hi: 0xD7FF, Cumul: 0},
			{Lo: 0xE000, Hi: maxScalar, Cumul: 0xD800},
		},
	}
}

// AdversarialUTF8Alphabet returns the same 1,112,064-rune legal domain and 'a'
// shrink target as UTF8Alphabet, tagged for adversarial Unicode sampling bias.
func AdversarialUTF8Alphabet() RuneAlphabet {
	a := UTF8Alphabet()
	a.Mode = RuneModeAdversarialUTF8
	return a
}

// ASCIIAlphabet returns all 128 7-bit ASCII runes 0x00..0x7F (target 'a').
func ASCIIAlphabet() RuneAlphabet {
	return RuneAlphabet{
		Mode:   RuneModeASCII,
		target: 'a',
		total:  128,
		spans: []RuneSpan{
			{Lo: 0x00, Hi: 0x7F, Cumul: 0},
		},
	}
}

// RuneRangeAlphabet returns the contiguous legal Unicode scalar domain in
// [lo, hi] (splitting around UTF-16 surrogates 0xD800..0xDFFF when lo < 0xD800
// and hi > 0xDFFF), with shrink target 'a' when 'a' is in [lo, hi] else lo.
// Panics if lo or hi is not a valid Unicode scalar value or lo > hi.
func RuneRangeAlphabet(lo, hi rune) RuneAlphabet {
	if !utf8.ValidRune(lo) || !utf8.ValidRune(hi) || lo > hi {
		panic("assay/ir: RuneRange requires valid Unicode scalar bounds lo <= hi")
	}
	spans := appendScalarInterval(make([]RuneSpan, 0, 2), uint32(lo), uint32(hi))
	return buildIntervalRuneAlphabet(RuneModeTable, spans)
}

// CustomRuneAlphabet deduplicates valid UTF-8 chars in first-occurrence order
// (target alphabet[0]). Panics if chars is empty or invalid UTF-8.
func CustomRuneAlphabet(chars string) RuneAlphabet {
	if chars == "" || !utf8.ValidString(chars) {
		panic("assay/ir: Alphabet requires non-empty valid UTF-8")
	}
	if len(chars) <= 32 {
		var seenBuf [32]rune
		nSeen := 0
		for _, r := range chars {
			if !slices.Contains(seenBuf[:nSeen], r) {
				seenBuf[nSeen] = r
				nSeen++
			}
		}
		return buildCustomRuneAlphabet(slices.Clone(seenBuf[:nSeen]))
	}
	seen := make(map[rune]struct{}, len(chars))
	dedup := make([]rune, 0, len(chars))
	for _, r := range chars {
		if _, ok := seen[r]; ok {
			continue
		}
		seen[r] = struct{}{}
		dedup = append(dedup, r)
	}
	return buildCustomRuneAlphabet(dedup)
}

func buildCustomRuneAlphabet(dedup []rune) RuneAlphabet {
	sorted := make([]runeIdx, len(dedup))
	for i, r := range dedup {
		sorted[i] = runeIdx{r: r, idx: uint32(i)}
	}
	slices.SortFunc(sorted, func(a, b runeIdx) int {
		return int(a.r) - int(b.r)
	})
	return RuneAlphabet{
		Mode:   RuneModeCustom,
		target: dedup[0],
		total:  uint64(len(dedup)),
		custom: dedup,
		sorted: sorted,
	}
}

// TryFromRuneTables builds a RuneAlphabet from the union of tables and returns
// (alpha, "") on success. On invalid input it returns (RuneAlphabet{}, reason)
// without panicking or allocating an error value.
func TryFromRuneTables(tables ...*unicode.RangeTable) (RuneAlphabet, string) {
	if len(tables) == 0 {
		return RuneAlphabet{}, "RuneTable requires at least one RangeTable"
	}
	hasStrideGT1 := false
	for _, rt := range tables {
		if rt == nil {
			return RuneAlphabet{}, "RuneTable received nil RangeTable"
		}
		for _, r16 := range rt.R16 {
			if r16.Stride == 0 {
				return RuneAlphabet{}, "RuneTable received Range16 with Stride == 0"
			}
			if r16.Stride > 1 && r16.Lo <= r16.Hi {
				hasStrideGT1 = true
			}
		}
		for _, r32 := range rt.R32 {
			if r32.Stride == 0 {
				return RuneAlphabet{}, "RuneTable received Range32 with Stride == 0"
			}
			if r32.Stride > 1 && r32.Lo <= r32.Hi {
				hasStrideGT1 = true
			}
		}
	}

	var spans []RuneSpan
	if hasStrideGT1 {
		spans = buildSpansViaBitset(tables)
	} else {
		spans = buildSpansViaIntervals(tables)
	}
	if len(spans) == 0 {
		return RuneAlphabet{}, "RuneTable produced empty legal scalar union"
	}
	return buildIntervalRuneAlphabet(RuneModeTable, spans), ""
}

func appendScalarInterval(raw []RuneSpan, lo, hi uint32) []RuneSpan {
	if lo > hi || lo > uint32(maxScalar) {
		return raw
	}
	if hi > uint32(maxScalar) {
		hi = uint32(maxScalar)
	}
	// Strip surrogate hole [0xD800, 0xDFFF].
	if hi < uint32(surrogateLo) || lo > uint32(surrogateHi) {
		return append(raw, RuneSpan{Lo: rune(lo), Hi: rune(hi)})
	}
	if lo < uint32(surrogateLo) {
		raw = append(raw, RuneSpan{Lo: rune(lo), Hi: surrogateLo - 1})
	}
	if hi > uint32(surrogateHi) {
		raw = append(raw, RuneSpan{Lo: surrogateHi + 1, Hi: rune(hi)})
	}
	return raw
}

func buildSpansViaIntervals(tables []*unicode.RangeTable) []RuneSpan {
	raw := make([]RuneSpan, 0, 16)
	for _, rt := range tables {
		for _, r16 := range rt.R16 {
			raw = appendScalarInterval(raw, uint32(r16.Lo), uint32(r16.Hi))
		}
		for _, r32 := range rt.R32 {
			raw = appendScalarInterval(raw, r32.Lo, r32.Hi)
		}
	}
	if len(raw) == 0 {
		return nil
	}
	slices.SortFunc(raw, func(a, b RuneSpan) int {
		if a.Lo != b.Lo {
			return int(a.Lo) - int(b.Lo)
		}
		return int(a.Hi) - int(b.Hi)
	})
	merged := raw[:0]
	cur := raw[0]
	for _, s := range raw[1:] {
		if s.Lo <= cur.Hi+1 {
			if s.Hi > cur.Hi {
				cur.Hi = s.Hi
			}
		} else {
			merged = append(merged, cur)
			cur = s
		}
	}
	merged = append(merged, cur)
	return merged
}

func buildSpansViaBitset(tables []*unicode.RangeTable) []RuneSpan {
	// 0x110000 bits = 17408 uint64 words (139 KiB local buffer, zero globals).
	const words = (int(maxScalar) + 1) / 64
	var bs [words]uint64
	markRange := func(lo, hi, stride uint32) {
		if lo > hi || lo > uint32(maxScalar) {
			return
		}
		if hi > uint32(maxScalar) {
			hi = uint32(maxScalar)
		}
		if stride == 1 {
			wLo := lo >> 6
			wHi := hi >> 6
			if wLo == wHi {
				width := hi - lo + 1
				var mask uint64
				if width == 64 {
					mask = ^uint64(0)
				} else {
					mask = ((uint64(1) << width) - 1) << (lo & 63)
				}
				bs[wLo] |= mask
				return
			}
			bs[wLo] |= ^uint64(0) << (lo & 63)
			for w := wLo + 1; w < wHi; w++ {
				bs[w] = ^uint64(0)
			}
			bs[wHi] |= ^uint64(0) >> (63 - (hi & 63))
			return
		}
		for cp := uint64(lo); cp <= uint64(hi); cp += uint64(stride) {
			bs[cp>>6] |= 1 << (cp & 63)
		}
	}
	for _, rt := range tables {
		for _, r16 := range rt.R16 {
			markRange(uint32(r16.Lo), uint32(r16.Hi), uint32(r16.Stride))
		}
		for _, r32 := range rt.R32 {
			markRange(r32.Lo, r32.Hi, r32.Stride)
		}
	}
	// Clear surrogate block 0xD800..0xDFFF (exact word boundaries 0xD800/64..0xE000/64).
	for w := int(surrogateLo) >> 6; w <= int(surrogateHi)>>6; w++ {
		bs[w] = 0
	}

	var spans []RuneSpan
	inRun := false
	var runLo, runHi rune
	for w := range words {
		word := bs[w]
		if word == 0 {
			if inRun {
				spans = append(spans, RuneSpan{Lo: runLo, Hi: runHi})
				inRun = false
			}
			continue
		}
		base := rune(w << 6)
		if word == ^uint64(0) {
			if inRun && base == runHi+1 {
				runHi = base + 63
			} else {
				if inRun {
					spans = append(spans, RuneSpan{Lo: runLo, Hi: runHi})
				}
				runLo = base
				runHi = base + 63
				inRun = true
			}
			continue
		}
		for word != 0 {
			tz := bits.TrailingZeros64(word)
			// Count consecutive 1-bits starting at tz.
			shifted := word >> uint(tz)
			ones := bits.TrailingZeros64(^shifted)
			lo := base + rune(tz)
			hi := lo + rune(ones) - 1
			if inRun && lo == runHi+1 {
				runHi = hi
			} else {
				if inRun {
					spans = append(spans, RuneSpan{Lo: runLo, Hi: runHi})
				}
				runLo = lo
				runHi = hi
				inRun = true
			}
			if tz+ones >= 64 {
				break
			}
			word &^= ((uint64(1) << uint(ones)) - 1) << uint(tz)
		}
	}
	if inRun {
		spans = append(spans, RuneSpan{Lo: runLo, Hi: runHi})
	}
	return spans
}

func buildIntervalRuneAlphabet(mode RuneAlphabetMode, spans []RuneSpan) RuneAlphabet {
	var total uint64
	for i := range spans {
		spans[i].Cumul = total
		total += uint64(spans[i].Hi-spans[i].Lo) + 1
	}
	a := RuneAlphabet{
		Mode:  mode,
		total: total,
		spans: spans,
	}
	if a.Contains('a') {
		a.target = 'a'
	} else {
		a.target = spans[0].Lo
	}
	return a
}

// Len returns the number of distinct legal Unicode scalar values in a.
func (a RuneAlphabet) Len() uint64 {
	return a.total
}

// Target returns the shrink target rune for a.
func (a RuneAlphabet) Target() rune {
	return a.target
}

// Contains reports whether r is a legal Unicode scalar value in a.
func (a RuneAlphabet) Contains(r rune) bool {
	if r < 0 || r > maxScalar || (r >= surrogateLo && r <= surrogateHi) {
		return false
	}
	if a.Mode == RuneModeCustom {
		_, ok := slices.BinarySearchFunc(a.sorted, r, func(e runeIdx, target rune) int {
			return int(e.r) - int(target)
		})
		return ok
	}
	i := sort.Search(len(a.spans), func(i int) bool {
		return a.spans[i].Hi >= r
	})
	return i < len(a.spans) && a.spans[i].Lo <= r
}

// At returns the idx-th legal rune in a (0 <= idx < a.Len()).
func (a RuneAlphabet) At(idx uint64) rune {
	if a.Mode == RuneModeCustom {
		return a.custom[idx]
	}
	// Find the last span whose Cumul <= idx.
	i := sort.Search(len(a.spans), func(i int) bool {
		return a.spans[i].Cumul > idx
	}) - 1
	return a.spans[i].Lo + rune(idx-a.spans[i].Cumul)
}

// IndexOf returns the canonical rank index of r in a.
func (a RuneAlphabet) IndexOf(r rune) (uint64, bool) {
	if r < 0 || r > maxScalar || (r >= surrogateLo && r <= surrogateHi) {
		return 0, false
	}
	if a.Mode == RuneModeCustom {
		pos, ok := slices.BinarySearchFunc(a.sorted, r, func(e runeIdx, target rune) int {
			return int(e.r) - int(target)
		})
		if !ok {
			return 0, false
		}
		return uint64(a.sorted[pos].idx), true
	}
	i := sort.Search(len(a.spans), func(i int) bool {
		return a.spans[i].Hi >= r
	})
	if i >= len(a.spans) || a.spans[i].Lo > r {
		return 0, false
	}
	return a.spans[i].Cumul + uint64(r-a.spans[i].Lo), true
}

// Spans returns a defensive copy of the underlying coalesced scalar intervals
// for non-custom alphabets, or nil for RuneModeCustom.
func (a RuneAlphabet) Spans() []RuneSpan {
	if a.Mode == RuneModeCustom {
		return nil
	}
	return slices.Clone(a.spans)
}

func intersectCustomRunes(custom []rune, other RuneAlphabet) (RuneAlphabet, bool) {
	out := make([]rune, 0, len(custom))
	for _, r := range custom {
		if other.Contains(r) {
			out = append(out, r)
		}
	}
	if len(out) == 0 {
		return RuneAlphabet{}, false
	}
	return buildCustomRuneAlphabet(out), true
}

// Intersect returns the non-empty intersection of a and b.
func (a RuneAlphabet) Intersect(b RuneAlphabet) (RuneAlphabet, bool) {
	if a.Mode == RuneModeCustom {
		return intersectCustomRunes(a.custom, b)
	}
	if b.Mode == RuneModeCustom {
		return intersectCustomRunes(b.custom, a)
	}
	// Two-pointer interval intersection over sorted disjoint spans.
	var out []RuneSpan
	i, j := 0, 0
	for i < len(a.spans) && j < len(b.spans) {
		lo := max(a.spans[i].Lo, b.spans[j].Lo)
		hi := min(a.spans[i].Hi, b.spans[j].Hi)
		if lo <= hi {
			out = append(out, RuneSpan{Lo: lo, Hi: hi})
		}
		if a.spans[i].Hi < b.spans[j].Hi {
			i++
		} else {
			j++
		}
	}
	if len(out) == 0 {
		return RuneAlphabet{}, false
	}
	return buildIntervalRuneAlphabet(RuneModeTable, out), true
}

// ProjectString decodes UTF-8 runes from src up to maxLen runes (after
// normalizing negative minLen to 0 and maxLen < minLen to minLen), mapping any
// invalid 1-byte UTF-8 sequence or rune outside a to a.Target() (using 'a' when
// a is zero) and padding short inputs up to minLen runes with that target.
func (a RuneAlphabet) ProjectString(src string, minLen, maxLen int) string {
	minLen, maxLen = normalizeProjectLenBounds(minLen, maxLen)
	if maxLen == 0 {
		return ""
	}
	tgt := 'a'
	hasAlpha := a.Len() > 0
	if hasAlpha {
		tgt = a.Target()
	}
	var b strings.Builder
	count := 0
	for i := 0; i < len(src) && count < maxLen; {
		r, width := utf8.DecodeRuneInString(src[i:])
		i += width
		if (r == utf8.RuneError && width == 1) || (hasAlpha && !a.Contains(r)) {
			r = tgt
		}
		b.WriteRune(r)
		count++
	}
	for count < minLen {
		b.WriteRune(tgt)
		count++
	}
	return b.String()
}

// Card returns the exact full-domain String cardinality sum_{l=min..max} |a|^l.
func (a RuneAlphabet) Card(minRunes, maxRunes int) (uint64, bool) {
	return SeqCard(a.Len(), minRunes, maxRunes)
}

// EncodeRunesRank encodes a valid UTF-8 string into its big-endian mixed-radix
// rank over a. Returns (0, false) if s is invalid UTF-8, contains an illegal
// rune, or |a|^runeCount overflows uint64.
func (a RuneAlphabet) EncodeRunesRank(s string) (uint64, bool) {
	base := a.Len()
	if base == 0 || !utf8.ValidString(s) {
		return 0, false
	}
	runeLen := utf8.RuneCountInString(s)
	if _, ok := PowCard(base, runeLen); !ok {
		return 0, false
	}
	var rank uint64
	for _, r := range s {
		idx, ok := a.IndexOf(r)
		if !ok {
			return 0, false
		}
		rank = rank*base + idx
	}
	return rank, true
}

// DecodeRunesRank decodes a big-endian mixed-radix rank into a runeLen-rune
// UTF-8 string. Returns ("", false) if runeLen < 0, |a|^runeLen overflows
// uint64, or rank >= |a|^runeLen.
func (a RuneAlphabet) DecodeRunesRank(runeLen int, rank uint64) (string, bool) {
	base := a.Len()
	if runeLen < 0 || base == 0 {
		return "", false
	}
	card, ok := PowCard(base, runeLen)
	if !ok || rank >= card {
		return "", false
	}
	if runeLen == 0 {
		return "", true
	}
	var runeBuf [64]rune
	var runes []rune
	if runeLen <= len(runeBuf) {
		runes = runeBuf[:runeLen]
	} else {
		runes = make([]rune, runeLen)
	}
	byteLen := 0
	for i := runeLen - 1; i >= 0; i-- {
		r := a.At(rank % base)
		runes[i] = r
		byteLen += utf8.RuneLen(r)
		rank /= base
	}
	var b strings.Builder
	b.Grow(byteLen)
	for _, r := range runes {
		b.WriteRune(r)
	}
	return b.String(), true
}

// AdversarialRuneCount is the number of curated boundary and adversarial
// Unicode scalar values in the AdversarialUTF8 sampling pool.
const AdversarialRuneCount = 41

// AdversarialRuneAt returns the idx-th rune (0 <= idx < AdversarialRuneCount)
// from the curated boundary and adversarial Unicode scalar pool without heap
// allocation or package-level variable state.
func AdversarialRuneAt(idx int) rune {
	return [AdversarialRuneCount]rune{
		0x0000,   // NUL
		0x0001,   // SOH
		0x0007,   // BEL
		0x0008,   // BS
		0x0009,   // TAB
		0x000A,   // LF
		0x000D,   // CR
		0x001B,   // ESC
		0x001F,   // US
		0x007F,   // DEL
		0x0080,   // C1 PAD
		0x0085,   // NEL
		0x009F,   // C1 APC
		0x00A0,   // NBSP
		0x00AD,   // Soft hyphen (Cf)
		0x0300,   // Combining grave accent (Mn)
		0x0301,   // Combining acute accent (Mn)
		0x034F,   // Combining grapheme joiner (Mn)
		0x061C,   // Arabic letter mark (Cf)
		0x200B,   // Zero-width space (Cf)
		0x200C,   // ZWNJ (Cf)
		0x200D,   // ZWJ (Cf)
		0x200E,   // LRM (Cf)
		0x200F,   // RLM (Cf)
		0x2028,   // Line separator (Zl)
		0x2029,   // Paragraph separator (Zp)
		0x202A,   // LRE (Cf)
		0x202D,   // LRO (Cf)
		0x202E,   // RLO (Cf)
		0x2066,   // LRI (Cf)
		0x2069,   // PDI (Cf)
		0xFE0F,   // Variation selector-16 (Mn)
		0xFEFF,   // BOM / ZWNBSP (Cf)
		0xFFFD,   // Replacement character
		0xFFFE,   // Noncharacter
		0xFFFF,   // Noncharacter
		0x10000,  // First 4-byte supplementary scalar
		0x1F600,  // Emoji 4-byte
		0x1F469,  // Emoji ZWJ base
		0xE0001,  // Language tag (Cf)
		0x10FFFF, // Max Unicode scalar
	}[idx]
}
