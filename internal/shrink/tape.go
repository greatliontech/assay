// Package shrink implements Assay's adaptive choice-tape replay, deterministic
// step-budget fixpoint counterexample shrinker, and deterministic Target
// Metropolis scheduler with structural span mutations.
//
// All production code in internal/shrink maintains zero init() functions and
// zero non-blank package-level variable declarations.
package shrink

import (
	"cmp"
	"crypto/sha256"
	"math"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/ir"
)

type metaKind uint8

const (
	metaNone metaKind = iota
	metaRecursive
	metaCollection
	metaSubslice
	metaPermSlice
	metaInt
	metaUint
	metaFloat
	metaChoice
	metaBytes
	metaRunes
)

// EventMeta carries compact in-memory generator bounds, alphabets, targets,
// and structural metadata aligned 1-to-1 with Tape.Events. Alphabets are
// referenced via immutable pointers so cloning and splicing avoid copying
// 256-byte lookup tables on non-alphabet events.
type EventMeta struct {
	lo            uint64
	hi            uint64
	target        uint64
	aux           uint32
	flags         ir.FloatFlags
	kind          metaKind
	choiceWeights []uint32
	byteAlpha     *ir.ByteAlphabet
	runeAlpha     *ir.RuneAlphabet
}

// RecursiveMeta constructs EventMeta for a SpanRecursive PushSpan carrying
// in-memory *Gen[V] identity genID (0 if absent).
func RecursiveMeta(genID uintptr) EventMeta {
	return EventMeta{lo: uint64(genID), kind: metaRecursive}
}

// CollectionMeta constructs EventMeta for a SpanCollection PushSpan, recording
// whether child elements enforce unique keys.
func CollectionMeta(uniqueElems bool) EventMeta {
	var aux uint32
	if uniqueElems {
		aux = 1
	}
	return EventMeta{aux: aux, kind: metaCollection}
}

// SubsliceMeta constructs EventMeta for a SpanSubslice PushSpan over a source
// slice of length subN with bounds [minLen, maxLen].
func SubsliceMeta(subN, minLen, maxLen int) EventMeta {
	return EventMeta{
		lo:     uint64(minLen),
		hi:     uint64(maxLen),
		target: uint64(subN),
		kind:   metaSubslice,
	}
}

// PermSliceMeta constructs EventMeta for a SpanPermSlice PushSpan over a source
// slice of length permN with bounds [minLen, maxLen].
func PermSliceMeta(permN, minLen, maxLen int) EventMeta {
	return EventMeta{
		lo:     uint64(minLen),
		hi:     uint64(maxLen),
		target: uint64(permN),
		kind:   metaPermSlice,
	}
}

// IntMeta constructs EventMeta for an EvInt event.
func IntMeta(minV, maxV, target int64) EventMeta {
	return EventMeta{
		lo:     uint64(minV),
		hi:     uint64(maxV),
		target: uint64(target),
		kind:   metaInt,
	}
}

// PermMeta constructs EventMeta for one Lehmer-digit EvInt belonging to permGroup.
func PermMeta(maxDigit int64, permGroup uint32) EventMeta {
	return EventMeta{
		lo:     0,
		hi:     uint64(maxDigit),
		target: 0,
		aux:    permGroup,
		kind:   metaInt,
	}
}

// UintMeta constructs EventMeta for an EvUint event.
func UintMeta(minV, maxV, target uint64) EventMeta {
	return EventMeta{
		lo:     minV,
		hi:     maxV,
		target: target,
		kind:   metaUint,
	}
}

// FloatMeta constructs EventMeta for an EvFloat32 or EvFloat64 event.
func FloatMeta(flags ir.FloatFlags, minRank, maxRank uint64) EventMeta {
	return EventMeta{
		lo:    minRank,
		hi:    maxRank,
		flags: flags,
		kind:  metaFloat,
	}
}

// ChoiceMeta constructs EventMeta for a branch-capable EvChoice event,
// defensively cloning weights so caller scratch buffers never alias recorded
// metadata.
func ChoiceMeta(weights []uint32) EventMeta {
	return EventMeta{
		choiceWeights: slices.Clone(weights),
		kind:          metaChoice,
	}
}

// LeafChoiceMeta constructs EventMeta for a terminal leaf EvChoice event that
// has no paired SpanBranch, defensively cloning weights so caller scratch
// buffers never alias recorded metadata.
func LeafChoiceMeta(weights []uint32) EventMeta {
	return EventMeta{
		choiceWeights: slices.Clone(weights),
		aux:           1,
		kind:          metaChoice,
	}
}

// BytesMeta constructs EventMeta for an EvBytes event. A nil alpha defaults to
// ir.FullByteAlphabet().
func BytesMeta(minLen, maxLen int, alpha *ir.ByteAlphabet) EventMeta {
	return EventMeta{
		lo:        uint64(minLen),
		hi:        uint64(maxLen),
		byteAlpha: alpha,
		kind:      metaBytes,
	}
}

// RunesMeta constructs EventMeta for an EvRunes event. A nil alpha defaults to
// ir.UTF8Alphabet().
func RunesMeta(minLen, maxLen int, alpha *ir.RuneAlphabet) EventMeta {
	return EventMeta{
		lo:        uint64(minLen),
		hi:        uint64(maxLen),
		runeAlpha: alpha,
		kind:      metaRunes,
	}
}

// GenID returns the in-memory *Gen[V] identity recorded on a SpanRecursive EventMeta.
func (m EventMeta) GenID() uintptr {
	if m.kind != metaRecursive {
		return 0
	}
	return uintptr(m.lo)
}

// IsUniqueCollection reports whether m marks a SpanCollection whose elements
// enforce key uniqueness.
func (m EventMeta) IsUniqueCollection() bool {
	return m.kind == metaCollection && m.aux != 0
}

// IsLeafChoice reports whether m marks a terminal leaf EvChoice event with no
// paired SpanBranch.
func (m EventMeta) IsLeafChoice() bool {
	return m.kind == metaChoice && m.aux != 0
}

func (m EventMeta) permGroup() uint32 {
	if m.kind != metaInt {
		return 0
	}
	return m.aux
}

func selectionMetaBounds(m EventMeta, want metaKind) (minLen, maxLen, n int, ok bool) {
	if m.kind != want || m.target == 0 || m.target > uint64(math.MaxInt) || m.hi > m.target || m.lo > m.hi {
		return 0, 0, 0, false
	}
	return int(m.lo), int(m.hi), int(m.target), true
}

// SubsliceBounds validates that m is a well-formed SubsliceMeta with
// 0 <= minLen <= maxLen <= subN and subN > 0 fitting in non-negative int on
// the active architecture.
func (m EventMeta) SubsliceBounds() (minLen, maxLen, subN int, ok bool) {
	return selectionMetaBounds(m, metaSubslice)
}

// PermSliceBounds validates that m is a well-formed PermSliceMeta with
// 0 <= minLen <= maxLen <= permN and permN > 0 fitting in non-negative int on
// the active architecture.
func (m EventMeta) PermSliceBounds() (minLen, maxLen, permN int, ok bool) {
	return selectionMetaBounds(m, metaPermSlice)
}

func seqLengthBounds(m EventMeta, want metaKind) (minLen, maxLen int, ok bool) {
	if m.kind != want || m.hi > uint64(math.MaxInt) || m.lo > m.hi {
		return 0, 0, false
	}
	return int(m.lo), int(m.hi), true
}

func byteMetaAlpha(m EventMeta) *ir.ByteAlphabet {
	if m.byteAlpha != nil && m.byteAlpha.Len() > 0 {
		return m.byteAlpha
	}
	return nil
}

func runeMetaAlpha(m EventMeta) ir.RuneAlphabet {
	if m.runeAlpha != nil && m.runeAlpha.Len() > 0 {
		return *m.runeAlpha
	}
	return ir.UTF8Alphabet()
}

func intMetaBounds(m EventMeta) (minV, maxV, tgt int64, ok bool) {
	mn, mx := int64(m.lo), int64(m.hi)
	if m.kind != metaInt || mn > mx {
		return 0, 0, 0, false
	}
	return mn, mx, clampInt64(int64(m.target), mn, mx), true
}

func uintMetaBounds(m EventMeta) (minV, maxV, tgt uint64, ok bool) {
	if m.kind != metaUint || m.lo > m.hi {
		return 0, 0, 0, false
	}
	return m.lo, m.hi, clampUint64(m.target, m.lo, m.hi), true
}

func floatMetaBounds(m EventMeta, bits uint8) (flags ir.FloatFlags, minR, maxR uint64, ok bool) {
	if m.kind != metaFloat {
		return 0, 0, 0, false
	}
	spaceMax, valid := ir.FloatMaxRank(bits, m.flags)
	if !valid || m.lo > m.hi || m.hi > spaceMax {
		return 0, 0, 0, false
	}
	return m.flags, m.lo, m.hi, true
}

// Tape pairs a wire-canonical Choice-IR event stream with optional aligned
// in-memory EventMeta. Whenever Meta is non-nil, len(Meta) == len(Events).
type Tape struct {
	Events []ir.Event
	Meta   []EventMeta
}

// Clone returns a deep copy of t whose event byte slices and slices do not
// alias t.
func (t Tape) Clone() Tape {
	cp := Tape{
		Events: ir.CloneEvents(t.Events),
	}
	if t.Meta != nil {
		cp.Meta = slices.Clone(t.Meta)
	}
	return cp
}

// Digest returns the canonical SHA-256 digest of t.Events.
func (t Tape) Digest() [sha256.Size]byte {
	return ir.TapeDigest(t.Events)
}

// HasMeta reports whether t carries aligned EventMeta for every event.
func (t Tape) HasMeta() bool {
	return len(t.Meta) == len(t.Events) && len(t.Meta) > 0
}

// isAlignedShrinkTape reports whether t carries 1-to-1 per-event slot metadata
// alignment (either a zero Tape{} with both slices nil, or non-nil Events and
// Meta slices of identical length).
func isAlignedShrinkTape(t Tape) bool {
	return len(t.Meta) == len(t.Events) && (t.Events == nil) == (t.Meta == nil)
}

// MetaAt returns the EventMeta at index i, or a zero EventMeta if t.Meta is
// absent or out of range.
func (t Tape) MetaAt(i int) EventMeta {
	if i >= 0 && i < len(t.Meta) {
		return t.Meta[i]
	}
	return EventMeta{}
}

// Len returns the number of recorded events on t.
func (t *Tape) Len() int {
	return len(t.Events)
}

// Record appends ev and aligned meta to t in lockstep, defensively cloning
// EvBytes payloads and backfilling zero EventMeta if earlier events were
// appended without metadata.
func (t *Tape) Record(ev ir.Event, meta EventMeta) {
	t.record(ev, meta, true)
}

// RecordBare appends ev without allocating or extending Meta when Meta is nil
// (extending Meta with a zero EventMeta if Meta is already active so alignment
// is preserved).
func (t *Tape) RecordBare(ev ir.Event) {
	t.record(ev, EventMeta{}, t.Meta != nil)
}

func (t *Tape) record(ev ir.Event, meta EventMeta, withMeta bool) {
	if ev.Kind == ir.EvBytes {
		cp := make([]byte, len(ev.BytesVal))
		copy(cp, ev.BytesVal)
		ev.BytesVal = cp
	}
	if withMeta {
		if len(t.Meta) < len(t.Events) {
			padded := make([]EventMeta, len(t.Events), len(t.Events)+1)
			copy(padded, t.Meta)
			t.Meta = padded
		} else if len(t.Meta) > len(t.Events) {
			clear(t.Meta[len(t.Events):])
			t.Meta = t.Meta[:len(t.Events)]
		}
		t.Meta = append(t.Meta, meta)
	}
	t.Events = append(t.Events, ev)
}

// Truncate rewinds t to mark events (clamped into [0, len(t.Events)]),
// clearing truncated elements in both Events and Meta so dropped references
// remain eligible for garbage collection.
func (t *Tape) Truncate(mark int) {
	if mark < 0 {
		mark = 0
	}
	if mark < len(t.Events) {
		clear(t.Events[mark:])
		t.Events = t.Events[:mark]
	}
	if t.Meta != nil && mark < len(t.Meta) {
		clear(t.Meta[mark:])
		t.Meta = t.Meta[:mark]
	}
}

// Splice replaces [start, end) in t with replEvents (and aligned replMeta when
// t.Meta != nil), returning a freshly allocated Tape without aliasing t.
// Invalid bounds are clamped into [0, len(t.Events)].
func Splice(t Tape, start, end int, replEvents []ir.Event, replMeta []EventMeta) Tape {
	n := len(t.Events)
	if start < 0 {
		start = 0
	} else if start > n {
		start = n
	}
	if end < start {
		end = start
	} else if end > n {
		end = n
	}
	newLen := start + len(replEvents) + (n - end)
	outEv := make([]ir.Event, 0, newLen)
	outEv = appendClonedEvents(outEv, t.Events[:start])
	outEv = appendClonedEvents(outEv, replEvents)
	outEv = appendClonedEvents(outEv, t.Events[end:])

	out := Tape{Events: outEv}
	if t.Meta != nil && len(t.Meta) == n {
		outMeta := make([]EventMeta, 0, newLen)
		outMeta = append(outMeta, t.Meta[:start]...)
		if len(replMeta) == len(replEvents) {
			outMeta = append(outMeta, replMeta...)
		} else {
			for i := range replEvents {
				if i < len(replMeta) {
					outMeta = append(outMeta, replMeta[i])
				} else {
					outMeta = append(outMeta, EventMeta{})
				}
			}
		}
		outMeta = append(outMeta, t.Meta[end:]...)
		out.Meta = outMeta
	}
	return out
}

// DeleteRange returns a cloned Tape with [start, end) removed.
func DeleteRange(t Tape, start, end int) Tape {
	return Splice(t, start, end, nil, nil)
}

// SwapRanges returns a cloned Tape with two non-overlapping ranges
// [aStart, aEnd) and [bStart, bEnd) (with 0 <= aStart <= aEnd <= bStart <= bEnd <= len)
// swapped in place. If bounds are invalid or overlapping, returns t.Clone().
func SwapRanges(t Tape, aStart, aEnd, bStart, bEnd int) Tape {
	n := len(t.Events)
	if aStart < 0 || aEnd < aStart || bStart < aEnd || bEnd < bStart || bEnd > n {
		return t.Clone()
	}
	outEv := make([]ir.Event, 0, n)
	outEv = appendClonedEvents(outEv, t.Events[:aStart])
	outEv = appendClonedEvents(outEv, t.Events[bStart:bEnd])
	outEv = appendClonedEvents(outEv, t.Events[aEnd:bStart])
	outEv = appendClonedEvents(outEv, t.Events[aStart:aEnd])
	outEv = appendClonedEvents(outEv, t.Events[bEnd:])

	out := Tape{Events: outEv}
	if t.Meta != nil && len(t.Meta) == n {
		outMeta := make([]EventMeta, 0, n)
		outMeta = append(outMeta, t.Meta[:aStart]...)
		outMeta = append(outMeta, t.Meta[bStart:bEnd]...)
		outMeta = append(outMeta, t.Meta[aEnd:bStart]...)
		outMeta = append(outMeta, t.Meta[aStart:aEnd]...)
		outMeta = append(outMeta, t.Meta[bEnd:]...)
		out.Meta = outMeta
	}
	return out
}

// balanceSpanSlice extracts src from t, appending balancing PopSpan events
// whenever balanceOpen is true and src is an unclosed Open span from an
// aborted prefix trace.
func balanceSpanSlice(t Tape, src ir.SpanNode, balanceOpen bool) ([]ir.Event, []EventMeta) {
	srcSlice := t.Events[src.Start:src.End]
	var srcMeta []EventMeta
	if t.Meta != nil && len(t.Meta) == len(t.Events) {
		srcMeta = t.Meta[src.Start:src.End]
	}
	if balanceOpen && src.Open {
		openDepth := 0
		for _, ev := range srcSlice {
			switch ev.Kind {
			case ir.EvPushSpan:
				openDepth++
			case ir.EvPopSpan:
				if openDepth > 0 {
					openDepth--
				}
			}
		}
		if openDepth > 0 {
			balEv := make([]ir.Event, 0, len(srcSlice)+openDepth)
			balEv = append(balEv, srcSlice...)
			var balMeta []EventMeta
			if srcMeta != nil {
				balMeta = make([]EventMeta, 0, len(srcMeta)+openDepth)
				balMeta = append(balMeta, srcMeta...)
			}
			for range openDepth {
				balEv = append(balEv, ir.PopSpanEvent())
				if balMeta != nil {
					balMeta = append(balMeta, EventMeta{})
				}
			}
			return balEv, balMeta
		}
	}
	return srcSlice, srcMeta
}

// ReplaceSpan returns a cloned Tape with dst replaced by src. If dst is closed
// and src is open (from a prefix trace), balancing PopSpan events are appended
// so the resulting tape stays balanced.
func ReplaceSpan(t Tape, dst, src ir.SpanNode) Tape {
	ev, meta := balanceSpanSlice(t, src, !dst.Open)
	return Splice(t, dst.Start, dst.End, ev, meta)
}

func appendClonedEvents(dst, src []ir.Event) []ir.Event {
	for _, ev := range src {
		if ev.Kind == ir.EvBytes {
			cp := make([]byte, len(ev.BytesVal))
			copy(cp, ev.BytesVal)
			ev.BytesVal = cp
		}
		dst = append(dst, ev)
	}
	return dst
}

type spanMetric struct {
	recCount    int
	logicalComp int
	colChildren int
}

type tapeMetrics struct {
	recCount    int
	logicalComp int
	spans       []spanMetric
}

func isBranchChoice(t Tape, i int) bool {
	return i >= 0 &&
		i+1 < len(t.Events) &&
		t.Events[i].Kind == ir.EvChoice &&
		!t.MetaAt(i).IsLeafChoice() &&
		t.Events[i+1].Kind == ir.EvPushSpan &&
		t.Events[i+1].SpanKind == ir.SpanBranch
}

func isOwnedSubsliceSpan(t Tape, i, bodyEnd int) bool {
	subN, ok := subslicePushPoolLen(t, i)
	if !ok {
		return false
	}
	pos := i + 1
	if pos < bodyEnd && t.Events[pos].Kind == ir.EvInt {
		pos++
	}
	coins := 0
	for pos < bodyEnd && t.Events[pos].Kind == ir.EvBool && coins < subN {
		coins++
		pos++
	}
	return pos == bodyEnd
}

func computeTapeMetrics(t Tape) tapeMetrics {
	return computeTapeMetricsInto(t, nil, nil)
}

func computeTapeMetricsInto(t Tape, closeBuf []int, spanBuf []spanMetric) tapeMetrics {
	closeAt, _ := indexSpanCloses(closeBuf, t.Events)
	return computeTapeMetricsWithCloses(t, closeAt, spanBuf)
}

func computeTapeMetricsWithCloses(t Tape, closeAt []int, spanBuf []spanMetric) tapeMetrics {
	n := len(t.Events)
	if n == 0 {
		return tapeMetrics{}
	}
	var spans []spanMetric
	if cap(spanBuf) >= n {
		spans = spanBuf[:n]
		clear(spans)
	} else {
		spans = make([]spanMetric, n)
	}
	var stackBuf [16]int
	stack := stackBuf[:0]
	var totalRec, totalComp int

	for i := 0; i < n; i++ {
		ev := t.Events[i]
		switch ev.Kind {
		case ir.EvPushSpan:
			if len(stack) > 0 {
				parentIdx := stack[len(stack)-1]
				if t.Events[parentIdx].SpanKind == ir.SpanCollection {
					spans[parentIdx].colChildren++
				}
			}
			bodyEnd := n
			spanEnd := n
			if closeAt[i] > 0 {
				bodyEnd = closeAt[i]
				spanEnd = closeAt[i] + 1
			}
			if isOwnedSubsliceSpan(t, i, bodyEnd) {
				spans[i] = spanMetric{logicalComp: 1}
				totalComp++
				if len(stack) > 0 {
					spans[stack[len(stack)-1]].logicalComp++
				}
				i = spanEnd - 1
				continue
			}
			rec := 0
			if ev.SpanKind == ir.SpanRecursive {
				rec = 1
			}
			spans[i] = spanMetric{recCount: rec, logicalComp: 1}
			totalRec += rec
			totalComp++
			stack = append(stack, i)
		case ir.EvPopSpan:
			if len(stack) > 0 {
				childIdx := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				if len(stack) > 0 {
					parentIdx := stack[len(stack)-1]
					spans[parentIdx].recCount += spans[childIdx].recCount
					spans[parentIdx].logicalComp += spans[childIdx].logicalComp
				}
			}
		default:
			if ev.Kind == ir.EvChoice && isBranchChoice(t, i) {
				continue
			}
			totalComp++
			if len(stack) > 0 {
				spans[stack[len(stack)-1]].logicalComp++
			}
		}
	}
	for len(stack) > 1 {
		childIdx := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		parentIdx := stack[len(stack)-1]
		spans[parentIdx].recCount += spans[childIdx].recCount
		spans[parentIdx].logicalComp += spans[childIdx].logicalComp
	}
	return tapeMetrics{
		recCount:    totalRec,
		logicalComp: totalComp,
		spans:       spans,
	}
}

func eventKindOrderRank(k ir.EventKind) uint8 {
	switch k {
	case ir.EvPopSpan:
		return 1
	case ir.EvPushSpan:
		return 2
	default:
		return uint8(k)
	}
}

// compareShrinkTapes evaluates the canonical stateless four-tier shrink order
// of candidate a against incumbent b (evaluated against b's slot metadata):
//  1. Total SpanRecursive count.
//  2. Logical choice-tape complexity (non-PopSpan events, treating non-leaf
//     EvChoice immediately preceding PushSpan(SpanBranch) as 0 added complexity
//     and each metadata-owned SpanSubslice subtree as 1).
//  3. Left-to-right shared-prefix event and subtree order under incumbent b.Meta
//     (PopSpan < PushSpan < Bool < Int < Uint < Float32 < Float64 < Choice < Bytes < Runes,
//     shortlex (SpanKind, len(Tag), Tag) PushSpan tags, and matching PushSpan
//     nodes ordered by subtree SpanRecursive count, subtree logical complexity,
//     and SpanCollection direct child count).
//  4. Raw event length on ties.
func compareShrinkTapes(a, b Tape) int {
	var closeA, closeB [32]int
	var spansA, spansB [32]spanMetric
	mA := computeTapeMetricsInto(a, closeA[:0], spansA[:0])
	mB := computeTapeMetricsInto(b, closeB[:0], spansB[:0])
	return compareTapeMetricsAndEvents(a, b, mA, mB, b.MetaAt)
}

func refMetaAt(refMeta []EventMeta, i int) EventMeta {
	if i >= 0 && i < len(refMeta) {
		return refMeta[i]
	}
	return EventMeta{}
}

// compareSubtreeMetricsWithRefMeta evaluates the four-tier subtree order of a
// against b from precomputed tapeMetrics using a single fixed reference
// EventMeta slice (falling back to zero EventMeta out of range), forming a
// strict weak order safe for full-sort probes even when collection elements
// carry heterogeneous slot targets.
func compareSubtreeMetricsWithRefMeta(a, b Tape, mA, mB tapeMetrics, refMeta []EventMeta) int {
	return compareTapeMetricsAndEvents(a, b, mA, mB, func(i int) EventMeta {
		return refMetaAt(refMeta, i)
	})
}

func compareTapeMetricsAndEvents(a, b Tape, mA, mB tapeMetrics, metaAt func(int) EventMeta) int {
	if c := cmp.Or(
		cmp.Compare(mA.recCount, mB.recCount),
		cmp.Compare(mA.logicalComp, mB.logicalComp),
	); c != 0 {
		return c
	}
	limit := min(len(a.Events), len(b.Events))
	for i := range limit {
		if c := compareEvents(a.Events[i], b.Events[i], metaAt(i)); c != 0 {
			return c
		}
		if a.Events[i].Kind == ir.EvPushSpan {
			sA, sB := mA.spans[i], mB.spans[i]
			if c := cmp.Or(
				cmp.Compare(sA.recCount, sB.recCount),
				cmp.Compare(sA.logicalComp, sB.logicalComp),
				cmp.Compare(sA.colChildren, sB.colChildren),
			); c != 0 {
				return c
			}
		}
	}
	return cmp.Compare(len(a.Events), len(b.Events))
}

func compareEvents(a, b ir.Event, dstMeta EventMeta) int {
	if c := cmp.Compare(eventKindOrderRank(a.Kind), eventKindOrderRank(b.Kind)); c != 0 {
		return c
	}
	switch a.Kind {
	case ir.EvPushSpan:
		return cmp.Or(
			cmp.Compare(a.SpanKind, b.SpanKind),
			cmp.Compare(len(a.Tag), len(b.Tag)),
			strings.Compare(a.Tag, b.Tag),
		)
	case ir.EvPopSpan:
		return 0
	case ir.EvBool:
		if a.BoolVal == b.BoolVal {
			return 0
		}
		if !a.BoolVal {
			return -1
		}
		return 1
	case ir.EvInt:
		dA, sA := intOrderKey(a.IntVal, dstMeta)
		dB, sB := intOrderKey(b.IntVal, dstMeta)
		return cmp.Or(cmp.Compare(dA, dB), cmp.Compare(sA, sB), cmp.Compare(a.IntVal, b.IntVal))
	case ir.EvUint:
		dA, sA := uintOrderKey(a.UintVal, dstMeta)
		dB, sB := uintOrderKey(b.UintVal, dstMeta)
		return cmp.Or(cmp.Compare(dA, dB), cmp.Compare(sA, sB), cmp.Compare(a.UintVal, b.UintVal))
	case ir.EvChoice:
		illA, armA := choiceOrderKey(a.UintVal, dstMeta)
		illB, armB := choiceOrderKey(b.UintVal, dstMeta)
		return cmp.Or(cmp.Compare(illA, illB), cmp.Compare(armA, armB))
	case ir.EvFloat32:
		return compareFloatEvents(32, a.UintVal, b.UintVal, dstMeta)
	case ir.EvFloat64:
		return compareFloatEvents(64, a.UintVal, b.UintVal, dstMeta)
	case ir.EvBytes:
		minL := 0
		if mn, _, ok := seqLengthBounds(dstMeta, metaBytes); ok {
			minL = mn
		}
		effA, effB := max(len(a.BytesVal), minL), max(len(b.BytesVal), minL)
		if c := cmp.Compare(effA, effB); c != 0 {
			return c
		}
		alpha := byteMetaAlpha(dstMeta)
		tgt := byte(0)
		if alpha != nil {
			tgt = alpha.Target()
		}
		limit := max(len(a.BytesVal), len(b.BytesVal))
		for i := range limit {
			ba, bb := tgt, tgt
			if i < len(a.BytesVal) {
				ba = a.BytesVal[i]
			}
			if i < len(b.BytesVal) {
				bb = b.BytesVal[i]
			}
			if c := cmp.Compare(byteOrderKey(alpha, ba), byteOrderKey(alpha, bb)); c != 0 {
				return c
			}
		}
		shortA, shortB := 0, 0
		if len(a.BytesVal) < minL {
			shortA = 1
		}
		if len(b.BytesVal) < minL {
			shortB = 1
		}
		return cmp.Or(cmp.Compare(shortA, shortB), cmp.Compare(len(a.BytesVal), len(b.BytesVal)))
	case ir.EvRunes:
		minL := 0
		if mn, _, ok := seqLengthBounds(dstMeta, metaRunes); ok {
			minL = mn
		}
		lenA, lenB := utf8.RuneCountInString(a.StrVal), utf8.RuneCountInString(b.StrVal)
		effA, effB := max(lenA, minL), max(lenB, minL)
		if c := cmp.Compare(effA, effB); c != 0 {
			return c
		}
		alpha := runeMetaAlpha(dstMeta)
		tgt := alpha.Target()
		sa, sb := a.StrVal, b.StrVal
		for len(sa) > 0 || len(sb) > 0 {
			rA, rB := tgt, tgt
			if len(sa) > 0 {
				var wA int
				rA, wA = utf8.DecodeRuneInString(sa)
				sa = sa[wA:]
			}
			if len(sb) > 0 {
				var wB int
				rB, wB = utf8.DecodeRuneInString(sb)
				sb = sb[wB:]
			}
			if c := cmp.Compare(runeOrderKey(alpha, rA), runeOrderKey(alpha, rB)); c != 0 {
				return c
			}
		}
		shortA, shortB := 0, 0
		if lenA < minL {
			shortA = 1
		}
		if lenB < minL {
			shortB = 1
		}
		return cmp.Or(cmp.Compare(shortA, shortB), cmp.Compare(lenA, lenB), strings.Compare(a.StrVal, b.StrVal))
	default:
		return 0
	}
}

func intOrderKey(v int64, m EventMeta) (dist uint64, side int) {
	tgt := int64(0)
	if _, _, tg, ok := intMetaBounds(m); ok {
		tgt = tg
	}
	if v < tgt {
		side = 1
	}
	return absDiffU64(ir.Int64ToOrderU64(v), ir.Int64ToOrderU64(tgt)), side
}

func uintOrderKey(v uint64, m EventMeta) (dist uint64, side int) {
	tgt := uint64(0)
	if _, _, tg, ok := uintMetaBounds(m); ok {
		tgt = tg
	}
	if v < tgt {
		side = 1
	}
	return absDiffU64(v, tgt), side
}

func floatOrderKey(bits uint8, raw uint64, m EventMeta) (class uint8, dist uint64, side uint8) {
	var mag uint64
	var sign uint8
	var isNaN bool
	if bits == 32 {
		u := uint32(raw)
		mag = uint64(u &^ (1 << 31))
		sign = uint8(u >> 31)
		isNaN = mag > 0x7f800000
	} else {
		mag = raw &^ (uint64(1) << 63)
		sign = uint8(raw >> 63)
		isNaN = mag > 0x7ff0000000000000
	}
	if fl, mnR, mxR, ok := floatMetaBounds(m, bits); ok {
		if r, okR := ir.FloatBitsToRank(bits, raw, fl); okR {
			if isNaN {
				return 1, mag, sign
			}
			tgtR, _ := ir.FloatShrinkTargetRank(bits, fl, mnR, mxR)
			if r < tgtR {
				side = 1
			}
			return 0, absDiffU64(r, tgtR), side
		}
		return 2, mag, sign
	}
	return 0, mag, sign
}

func compareFloatEvents(bits uint8, rawA, rawB uint64, dstMeta EventMeta) int {
	cA, dA, sA := floatOrderKey(bits, rawA, dstMeta)
	cB, dB, sB := floatOrderKey(bits, rawB, dstMeta)
	return cmp.Or(
		cmp.Compare(cA, cB),
		cmp.Compare(dA, dB),
		cmp.Compare(sA, sB),
		cmp.Compare(rawA, rawB),
	)
}

func choiceOrderKey(v uint64, m EventMeta) (illegal uint8, arm uint64) {
	if len(m.choiceWeights) > 0 && (v >= uint64(len(m.choiceWeights)) || m.choiceWeights[v] == 0) {
		return 1, v
	}
	return 0, v
}

func byteOrderKey(alpha *ir.ByteAlphabet, b byte) uint64 {
	if alpha != nil {
		if idx, ok := alpha.IndexOf(b); ok {
			return idx
		}
		return 256 + uint64(b)
	}
	return uint64(b)
}

func runeOrderKey(alpha ir.RuneAlphabet, r rune) uint64 {
	if ord, ok := runeShrinkOrder(alpha, r); ok {
		return ord
	}
	return math.MaxUint64 - uint64(utf8.MaxRune) + uint64(r)
}

func clampInt64(v, minV, maxV int64) int64 {
	if v < minV {
		return minV
	}
	if v > maxV {
		return maxV
	}
	return v
}

func clampUint64(v, minV, maxV uint64) uint64 {
	if v < minV {
		return minV
	}
	if v > maxV {
		return maxV
	}
	return v
}
