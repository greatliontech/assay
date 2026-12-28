package shrink

import (
	"math"
	"strings"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/ir"
)

// --- Span-Isolated Adaptive Replay ---

type replayFrame struct {
	active  bool
	pos     int
	bodyEnd int
}

// ReplayCursor drives span-isolated adaptive replay over a Choice-IR tape
// during shrinking and Target mutation trials:
//   - Switching a SpanBranch arm discards the replaced arm's subtree and
//     defaults draws inside the new arm to shrink targets.
//   - Narrowed integer and dense float rank bounds clamp monotonically.
//   - Choice clamps onto the highest index j <= idx with weights[j] > 0, else
//     the first positive-weight arm.
//   - Surplus choices inside a span are trimmed and missing choices default to
//     shrink targets without desynchronizing sibling spans.
type ReplayCursor struct {
	events   []ir.Event
	closeAt  []int
	closeBuf [32]int
	stackBuf [16]replayFrame
	stack    []replayFrame
}

// NewReplayCursor constructs a ReplayCursor positioned at the implicit SpanRoot
// of events. If events contain an unbalanced PopSpan, the cursor operates in
// empty-default mode (yielding shrink targets cleanly without panicking).
func NewReplayCursor(events []ir.Event) *ReplayCursor {
	c := &ReplayCursor{events: events}
	c.stack = c.stackBuf[:1]
	closeAt, balanced := indexSpanCloses(c.closeBuf[:0], events)
	if !balanced {
		return c
	}
	c.closeAt = closeAt
	c.stack[0] = replayFrame{
		active:  true,
		pos:     0,
		bodyEnd: len(events),
	}
	return c
}

func (c *ReplayCursor) spanBounds(pushIdx int) (bodyEnd, spanEnd int) {
	if popIdx := c.closeAt[pushIdx]; popIdx > 0 {
		return popIdx, popIdx + 1
	}
	return len(c.events), len(c.events)
}

func (c *ReplayCursor) findDirectChildSpan(kind ir.SpanKind, tag string) (pushIdx, bodyEnd, spanEnd int, found, tagMatched bool) {
	top := &c.stack[len(c.stack)-1]
	if !top.active {
		return 0, 0, 0, false, false
	}
	for scan := top.pos; scan < top.bodyEnd; {
		ev := c.events[scan]
		if ev.Kind == ir.EvPushSpan {
			bEnd, sEnd := c.spanBounds(scan)
			if ev.SpanKind == kind {
				if ev.Tag == tag {
					return scan, bEnd, sEnd, true, true
				}
				if kind == ir.SpanBranch {
					return scan, bEnd, sEnd, true, false
				}
			}
			scan = sEnd
			continue
		}
		scan++
	}
	return 0, 0, 0, false, false
}

// EnterSpan enters the next matching direct child span of the current replay
// frame. When entering SpanBranch, a mismatched SpanBranch tag at the current
// position consumes that replaced arm's subtree and enters an inactive frame
// (so draws inside the new arm default to shrink targets while subsequent
// siblings remain aligned).
func (c *ReplayCursor) EnterSpan(kind ir.SpanKind, tag string) {
	pushIdx, bodyEnd, spanEnd, found, tagMatched := c.findDirectChildSpan(kind, tag)
	if found {
		c.stack[len(c.stack)-1].pos = spanEnd
		if tagMatched {
			c.stack = append(c.stack, replayFrame{
				active:  true,
				pos:     pushIdx + 1,
				bodyEnd: bodyEnd,
			})
			return
		}
	}
	c.stack = append(c.stack, replayFrame{active: false})
}

// IsActive reports whether the current replay frame matched a recorded span in
// the replay stream (as opposed to an inactive frame entered on a missing or
// switched branch whose draws default to shrink targets).
func (c *ReplayCursor) IsActive() bool {
	return c.stack[len(c.stack)-1].active
}

// PopSpan exits the active replay span frame pushed by EnterSpan.
func (c *ReplayCursor) PopSpan() {
	if len(c.stack) > 1 {
		c.stack = c.stack[:len(c.stack)-1]
	}
}

func parseCanonicalUintTag(tag string) (uint64, bool) {
	if len(tag) == 0 {
		return 0, false
	}
	if tag == "0" {
		return 0, true
	}
	if tag[0] == '0' {
		return 0, false
	}
	var v uint64
	for i := 0; i < len(tag); i++ {
		ch := tag[i]
		if ch < '0' || ch > '9' {
			return 0, false
		}
		d := uint64(ch - '0')
		if v > (math.MaxUint64-d)/10 {
			return 0, false
		}
		v = v*10 + d
	}
	return v, true
}

// scanChoiceOrBranchTag scans [start, bodyEnd) (skipping non-SpanBranch child
// spans) for either a direct EvChoice or an unconsumed direct-child SpanBranch
// carrying a canonical decimal arm tag. When EvChoice is found first, nextPos
// advances to scan+1. When SpanBranch is found first, nextPos stays at start so
// the SpanBranch remains unconsumed for the subsequent EnterSpan(SpanBranch, ...),
// stopping immediately without scanning past a malformed SpanBranch tag.
func (c *ReplayCursor) scanChoiceOrBranchTag(start, bodyEnd int) (rawIdx uint64, nextPos int, ok bool) {
	for scan := start; scan < bodyEnd; {
		ev := c.events[scan]
		if ev.Kind == ir.EvPushSpan {
			if ev.SpanKind == ir.SpanBranch {
				idx, valid := parseCanonicalUintTag(ev.Tag)
				return idx, start, valid
			}
			_, childEnd := c.spanBounds(scan)
			scan = childEnd
			continue
		}
		if ev.Kind == ir.EvChoice {
			return ev.UintVal, scan + 1, true
		}
		scan++
	}
	return 0, start, false
}

// PeekNextActionOp inspects the next direct SpanAction child inside the active
// replay frame (typically a Driver's SpanCollection) without advancing the
// cursor, reading recordedOpIdx from SpanAction's direct EvChoice event when
// present and falling back to parsing its direct SpanBranch tag when EvChoice
// was omitted for a single-eligible-op step.
//
// Returns (0, false, false) when no SpanAction remains in the current frame,
// returns (0, false, true) when a SpanAction exists whose operation index is
// missing or unparseable, and otherwise returns (opIdx, true, true).
func (c *ReplayCursor) PeekNextActionOp() (opIdx uint64, validOp bool, hasAction bool) {
	actionPos, bodyEnd, _, ok, _ := c.findDirectChildSpan(ir.SpanAction, "")
	if !ok {
		return 0, false, false
	}
	idx, _, valid := c.scanChoiceOrBranchTag(actionPos+1, bodyEnd)
	return idx, valid, true
}

// SkipNextActionSpan advances past the next direct SpanAction child inside the
// active replay frame (used during shrink-time precondition drop).
func (c *ReplayCursor) SkipNextActionSpan() bool {
	_, _, spanEnd, ok, _ := c.findDirectChildSpan(ir.SpanAction, "")
	if !ok {
		return false
	}
	c.stack[len(c.stack)-1].pos = spanEnd
	return true
}

// nextPrimitive scans forward in the active frame (skipping over child spans
// without descending into them) for the next non-Choice primitive event
// matching kind.
func (c *ReplayCursor) nextPrimitive(kind ir.EventKind) (ir.Event, bool) {
	top := &c.stack[len(c.stack)-1]
	if !top.active {
		return ir.Event{}, false
	}
	scan := top.pos
	for scan < top.bodyEnd {
		ev := c.events[scan]
		if ev.Kind == ir.EvPushSpan {
			_, spanEnd := c.spanBounds(scan)
			scan = spanEnd
			continue
		}
		if ev.Kind == kind {
			top.pos = scan + 1
			return ev, true
		}
		scan++
	}
	return ir.Event{}, false
}

// HintBool returns the next recorded boolean in the active span frame if present.
func (c *ReplayCursor) HintBool() (bool, bool) {
	ev, ok := c.nextPrimitive(ir.EvBool)
	if !ok {
		return false, false
	}
	return ev.BoolVal, true
}

// Bool replays a boolean draw (defaulting to false when missing).
func (c *ReplayCursor) Bool() bool {
	v, _ := c.HintBool()
	return v
}

// HintInt returns the next recorded signed integer in the active span frame
// clamped into [minV, maxV] if present (consuming zero events on singletons).
func (c *ReplayCursor) HintInt(minV, maxV int64) (int64, bool) {
	if maxV <= minV {
		return minV, false
	}
	ev, ok := c.nextPrimitive(ir.EvInt)
	if !ok {
		return 0, false
	}
	return clampInt64(ev.IntVal, minV, maxV), true
}

// Int replays a signed integer draw clamped monotonically into [minV, maxV],
// defaulting to clamped target when missing.
func (c *ReplayCursor) Int(minV, maxV, target int64) int64 {
	if maxV <= minV {
		return minV
	}
	if v, ok := c.HintInt(minV, maxV); ok {
		return v
	}
	return clampInt64(target, minV, maxV)
}

// HintUint returns the next recorded unsigned integer in the active span frame
// clamped into [minV, maxV] if present (consuming zero events on singletons).
func (c *ReplayCursor) HintUint(minV, maxV uint64) (uint64, bool) {
	if maxV <= minV {
		return minV, false
	}
	ev, ok := c.nextPrimitive(ir.EvUint)
	if !ok {
		return 0, false
	}
	return clampUint64(ev.UintVal, minV, maxV), true
}

// Uint replays an unsigned integer draw clamped monotonically into [minV, maxV],
// defaulting to clamped target when missing.
func (c *ReplayCursor) Uint(minV, maxV, target uint64) uint64 {
	if maxV <= minV {
		return minV
	}
	if v, ok := c.HintUint(minV, maxV); ok {
		return v
	}
	return clampUint64(target, minV, maxV)
}

// HintFloatRank returns the next recorded float at width 32 or 64 in the active
// span frame converted and clamped into [minRank, maxRank] if present
// (consuming zero events on singletons).
func (c *ReplayCursor) HintFloatRank(bits uint8, flags ir.FloatFlags, minRank, maxRank uint64) (uint64, bool) {
	tgt, ok := ir.FloatShrinkTargetRank(bits, flags, minRank, maxRank)
	if !ok || minRank == maxRank {
		return minRank, false
	}
	kind := ir.EvFloat64
	if bits == 32 {
		kind = ir.EvFloat32
	}
	ev, found := c.nextPrimitive(kind)
	if !found {
		return 0, false
	}
	return eventBitsToClampedRank(bits, flags, ev.UintVal, minRank, maxRank, tgt), true
}

// FloatRank replays a float draw at width 32 or 64 into dense legal rank
// clamped monotonically into [minRank, maxRank], defaulting to the shrink
// target rank when missing.
func (c *ReplayCursor) FloatRank(bits uint8, flags ir.FloatFlags, minRank, maxRank uint64) uint64 {
	tgt, ok := ir.FloatShrinkTargetRank(bits, flags, minRank, maxRank)
	if !ok {
		return minRank
	}
	if minRank == maxRank {
		return minRank
	}
	if r, found := c.HintFloatRank(bits, flags, minRank, maxRank); found {
		return r
	}
	return tgt
}

// maxNonNaNRank returns the highest non-NaN legal rank under (bits, flags)
// (+Inf if FloatInf is enabled, otherwise +MaxFloat).
func maxNonNaNRank(bits uint8, flags ir.FloatFlags) uint64 {
	spaceMax, _ := ir.FloatMaxRank(bits, flags)
	if flags&ir.FloatNaN != 0 && spaceMax > 0 {
		return spaceMax - 1
	}
	return spaceMax
}

func eventBitsToClampedRank(bits uint8, flags ir.FloatFlags, rawBits uint64, minRank, maxRank, tgt uint64) uint64 {
	var r uint64
	var ok bool
	if bits == 32 {
		f := math.Float32frombits(uint32(rawBits))
		r, ok = ir.Float32ToRank(f, flags)
		if !ok {
			if math.IsNaN(float64(f)) {
				return tgt
			}
			if math.IsInf(float64(f), -1) {
				return minRank
			}
			if math.IsInf(float64(f), +1) {
				return clampUint64(maxNonNaNRank(32, flags), minRank, maxRank)
			}
			if math.Signbit(float64(f)) {
				r, _ = ir.FloatNegZeroRank(32, flags)
			} else {
				r, _ = ir.FloatPosZeroRank(32, flags)
			}
		}
	} else {
		f := math.Float64frombits(rawBits)
		r, ok = ir.Float64ToRank(f, flags)
		if !ok {
			if math.IsNaN(f) {
				return tgt
			}
			if math.IsInf(f, -1) {
				return minRank
			}
			if math.IsInf(f, +1) {
				return clampUint64(maxNonNaNRank(64, flags), minRank, maxRank)
			}
			if math.Signbit(f) {
				r, _ = ir.FloatNegZeroRank(64, flags)
			} else {
				r, _ = ir.FloatPosZeroRank(64, flags)
			}
		}
	}
	return clampUint64(r, minRank, maxRank)
}

func countPositiveArms(weights []uint32) (firstPos, count int) {
	firstPos = -1
	for i, w := range weights {
		if w > 0 {
			if firstPos < 0 {
				firstPos = i
			}
			count++
		}
	}
	return firstPos, count
}

func clampChoiceArm(raw uint64, weights []uint32, firstPos int) uint64 {
	cand := min(raw, uint64(len(weights)-1))
	if cand <= uint64(firstPos) {
		return uint64(firstPos)
	}
	for weights[cand] == 0 {
		cand--
	}
	return cand
}

// HintChoice returns the next recorded categorical choice in the active span
// frame (or recovers idx from an unconsumed direct-child SpanBranch canonical
// decimal tag without consuming that SpanBranch whenever EvChoice was omitted
// on the recorded tape) clamped onto the highest index j <= idx with
// weights[j] > 0 (else the first positive-weight arm), consuming zero events
// when weights has <= 1 positive arm.
func (c *ReplayCursor) HintChoice(weights []uint32) (uint64, bool) {
	firstPos, posArms := countPositiveArms(weights)
	if posArms <= 1 {
		if posArms == 1 {
			return uint64(firstPos), false
		}
		return 0, false
	}
	top := &c.stack[len(c.stack)-1]
	if !top.active {
		return 0, false
	}
	raw, nextPos, ok := c.scanChoiceOrBranchTag(top.pos, top.bodyEnd)
	if !ok {
		return 0, false
	}
	top.pos = nextPos
	return clampChoiceArm(raw, weights, firstPos), true
}

// Choice replays a categorical arm choice clamping onto the highest index
// j <= idx with weights[j] > 0, else the first positive-weight arm. Returns
// (0, false) if weights contains no positive arm, and consumes zero events when
// exactly one arm has positive weight.
func (c *ReplayCursor) Choice(weights []uint32) (uint64, bool) {
	firstPos, posArms := countPositiveArms(weights)
	if posArms == 0 {
		return 0, false
	}
	if posArms == 1 {
		return uint64(firstPos), true
	}
	if chosen, ok := c.HintChoice(weights); ok {
		return chosen, true
	}
	return uint64(firstPos), true
}

func normalizeLenBounds(minLen, maxLen int) (int, int) {
	if minLen < 0 {
		minLen = 0
	}
	if maxLen < minLen {
		maxLen = minLen
	}
	return minLen, maxLen
}

// HintBytes returns the next recorded byte slice in the active span frame
// clamped to [minLen, maxLen] and projected into alpha if present, consuming
// zero events on singleton domains.
func (c *ReplayCursor) HintBytes(minLen, maxLen int, alpha ir.ByteAlphabet) ([]byte, bool) {
	minLen, maxLen = normalizeLenBounds(minLen, maxLen)
	if minLen == maxLen && (maxLen == 0 || alpha.Len() == 1) {
		return nil, false
	}
	ev, ok := c.nextPrimitive(ir.EvBytes)
	if !ok {
		return nil, false
	}
	tgt := byte(0)
	if alpha.Len() > 0 {
		tgt = alpha.Target()
	}
	n := min(len(ev.BytesVal), maxLen)
	outLen := max(n, minLen)
	out := make([]byte, outLen)
	for i := range n {
		b := ev.BytesVal[i]
		if alpha.Len() > 0 && !alpha.Contains(b) {
			b = tgt
		}
		out[i] = b
	}
	for i := n; i < outLen; i++ {
		out[i] = tgt
	}
	return out, true
}

// Bytes replays a byte slice draw clamped to [minLen, maxLen] with any byte
// outside alpha projected to alpha.Target() and short slices padded with
// alpha.Target(). Always returns a non-nil slice and consumes zero events on
// singleton domains.
func (c *ReplayCursor) Bytes(minLen, maxLen int, alpha ir.ByteAlphabet) []byte {
	minLen, maxLen = normalizeLenBounds(minLen, maxLen)
	if out, ok := c.HintBytes(minLen, maxLen, alpha); ok {
		return out
	}
	tgt := byte(0)
	if alpha.Len() > 0 {
		tgt = alpha.Target()
	}
	out := make([]byte, minLen)
	for i := range out {
		out[i] = tgt
	}
	return out
}

// HintRunes returns the next recorded UTF-8 string in the active span frame
// clamped to [minLen, maxLen] runes and projected into alpha if present,
// consuming zero events on singleton domains.
func (c *ReplayCursor) HintRunes(minLen, maxLen int, alpha ir.RuneAlphabet) (string, bool) {
	minLen, maxLen = normalizeLenBounds(minLen, maxLen)
	if minLen == maxLen && (maxLen == 0 || alpha.Len() == 1) {
		return "", false
	}
	ev, ok := c.nextPrimitive(ir.EvRunes)
	if !ok {
		return "", false
	}
	tgt := 'a'
	if alpha.Len() > 0 {
		tgt = alpha.Target()
	}
	var b strings.Builder
	count := 0
	for _, r := range ev.StrVal {
		if count >= maxLen {
			break
		}
		if alpha.Len() > 0 && !alpha.Contains(r) {
			r = tgt
		}
		b.WriteRune(r)
		count++
	}
	for count < minLen {
		b.WriteRune(tgt)
		count++
	}
	return b.String(), true
}

// Runes replays a UTF-8 string draw clamped to [minLen, maxLen] runes with any
// rune outside alpha projected to alpha.Target() and short strings padded with
// alpha.Target(), consuming zero events on singleton domains.
func (c *ReplayCursor) Runes(minLen, maxLen int, alpha ir.RuneAlphabet) string {
	minLen, maxLen = normalizeLenBounds(minLen, maxLen)
	if s, ok := c.HintRunes(minLen, maxLen, alpha); ok {
		return s
	}
	if minLen == 0 {
		return ""
	}
	tgt := 'a'
	if alpha.Len() > 0 {
		tgt = alpha.Target()
	}
	return strings.Repeat(string(tgt), minLen)
}

// Rune replays a single rune draw from alpha.
func (c *ReplayCursor) Rune(alpha ir.RuneAlphabet) rune {
	s := c.Runes(1, 1, alpha)
	r, _ := utf8.DecodeRuneInString(s)
	return r
}
