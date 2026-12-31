package assay

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
	"github.com/greatliontech/assay/internal/shrink"
)

type strictReplayCursor struct {
	events            []ir.Event
	pos               int
	allowContinuation bool
	isFlakyCheck      bool
}

func newStrictReplayCursor(events []ir.Event, allowContinuation, isFlakyCheck bool) *strictReplayCursor {
	return &strictReplayCursor{
		events:            events,
		allowContinuation: allowContinuation,
		isFlakyCheck:      isFlakyCheck,
	}
}

func (sc *strictReplayCursor) inContinuation() bool {
	return sc.allowContinuation && sc.pos >= len(sc.events)
}

func (t *T) checkDrawAllowed() bool {
	return t.execGuardDepth.Load() == 0
}

func (t *T) closePrologue() {
	if !t.prologueClosed.Load() {
		t.mu.Lock()
		t.prologueClosed.Store(true)
		t.mu.Unlock()
	}
}

func (t *T) noteDrawCall() {
	t.closePrologue()
	t.drawCalls++
}

func (t *T) rejectShrinkCandidate() {
	t.markShrinkRejected()
	t.exitIntentional(false)
}

func (t *T) trackTelemetry() bool {
	if t.standalone || t.mode == modeMakeFuzz || t.mode == modeAdaptiveReplay || t.skipTelemetry {
		return false
	}
	return !(t.mode == modeStrictReplay && t.strict != nil && t.strict.isFlakyCheck)
}

func (t *T) noteDriverPhase(siteHint string, layers []driverLayerID, maxSteps int) int {
	return t.noteDriverPhaseWithOps(siteHint, layers, maxSteps, false, nil)
}

func (t *T) noteDriverPhaseWithOps(siteHint string, layers []driverLayerID, maxSteps int, requireOpsReached bool, opSpecs []driverOpSpec) int {
	t.closePrologue()
	if !t.trackPhases {
		return -1
	}
	idx := len(t.driverPhases)
	var specs []driverOpSpec
	if requireOpsReached {
		specs = opSpecs
	}
	t.driverPhases = append(t.driverPhases, rawDriverPhase{
		layers:            layers,
		siteHint:          siteHint,
		invokeStack:       t.env.captureTrialInvokeStack(),
		maxSteps:          maxSteps,
		requireOpsReached: requireOpsReached,
		opSpecs:           specs,
	})
	return idx
}

func (t *T) recordDriverTelemetry(ev driverTelemetryEvent) {
	if t.trackTelemetry() {
		t.driverEvents = append(t.driverEvents, ev)
	}
}

func (t *T) noteDriverStepExecuted(phaseIdx int, opName string) {
	if phaseIdx >= 0 {
		t.driverPhases[phaseIdx].executed++
	}
	t.recordDriverTelemetry(driverTelemetryEvent{
		kind:     driverEvExecuted,
		phaseIdx: phaseIdx,
		opName:   opName,
	})
}

func (t *T) noteDriverOpIneligible(phaseIdx int, opName string) {
	t.recordDriverTelemetry(driverTelemetryEvent{
		kind:     driverEvIneligible,
		phaseIdx: phaseIdx,
		opName:   opName,
	})
}

func (t *T) noteDriverEarlyStop(phaseIdx int) {
	t.recordDriverTelemetry(driverTelemetryEvent{
		kind:     driverEvEarlyStop,
		phaseIdx: phaseIdx,
	})
}

func (t *T) rewindDriverTelemetry(phaseMark, eventMark int) {
	t.driverPhases = t.driverPhases[:phaseMark]
	t.driverEvents = t.driverEvents[:eventMark]
}

func (t *T) recordEvent(ev ir.Event, meta shrink.EventMeta) {
	t.mu.Lock()
	if t.recordMeta {
		t.tape.Record(ev, meta)
	} else {
		t.tape.RecordBare(ev)
	}
	t.mu.Unlock()
}

func (t *T) recordChoiceEvent(chosen uint64, weights []uint32) {
	t.recordChoiceEventWithMeta(chosen, weights, false)
}

func (t *T) recordChoiceEventWithMeta(chosen uint64, weights []uint32, isLeaf bool) {
	var meta shrink.EventMeta
	if t.recordMeta {
		if isLeaf {
			meta = shrink.LeafChoiceMeta(weights)
		} else {
			meta = shrink.ChoiceMeta(weights)
		}
	}
	t.recordEvent(ir.ChoiceEvent(chosen), meta)
}

func (t *T) setTapeIntAt(idx int, v int64) {
	t.mu.Lock()
	if idx >= 0 && idx < len(t.tape.Events) && t.tape.Events[idx].Kind == ir.EvInt {
		t.tape.Events[idx].IntVal = v
	}
	t.mu.Unlock()
}

func (t *T) tapeLen() int {
	t.mu.Lock()
	n := t.tape.Len()
	t.mu.Unlock()
	return n
}

func (t *T) truncateTape(n int) {
	t.mu.Lock()
	t.tape.Truncate(n)
	t.mu.Unlock()
}

func (t *T) setWalkHintEnabled(enabled bool) {
	t.hintEnabled = enabled
	t.walk.SetHintEnabled(enabled)
}

func (t *T) pushRecCeiling(ownMaxDepth int) {
	parent := recCeiling{ceil: math.MaxInt, branchCeil: math.MaxInt}
	if n := len(t.recCeilStack); n > 0 {
		parent = t.recCeilStack[n-1]
	}
	t.recSpanDepth++
	d := t.recSpanDepth
	ceil := parent.ceil
	origin := parent.origin
	if ownCeil := d + ownMaxDepth - 1; ownCeil < ceil {
		ceil = ownCeil
		origin = d - 1
	}
	t.recCeilStack = append(t.recCeilStack, recCeiling{
		origin:       origin,
		ceil:         ceil,
		branchOrigin: origin,
		branchCeil:   ceil,
	})
}

func (t *T) suspendRecOwnBranchCeiling() {
	topIdx := t.recSpanDepth - 1
	parentBranchOrigin := 0
	parentBranchCeil := math.MaxInt
	if topIdx > 0 {
		prev := t.recCeilStack[topIdx-1]
		parentBranchOrigin = prev.branchOrigin
		parentBranchCeil = prev.branchCeil
	}
	t.recCeilStack[topIdx].branchOrigin = parentBranchOrigin
	t.recCeilStack[topIdx].branchCeil = parentBranchCeil
}

func (t *T) pushSpan(kind ir.SpanKind, tag string, meta shrink.EventMeta) {
	t.pushSpanWithMaxDepth(kind, tag, meta, choicetree.DefaultMaxRecDepth)
}

func (t *T) pushRecursiveSpan(tag string, meta shrink.EventMeta, maxDepth int) {
	t.pushSpanWithMaxDepth(ir.SpanRecursive, tag, meta, maxDepth)
}

func (t *T) pushSpanWithMaxDepth(kind ir.SpanKind, tag string, meta shrink.EventMeta, maxDepth int) {
	t.closePrologue()
	switch t.mode {
	case modeMakeFuzz:
	case modeAdaptiveReplay:
		t.adaptive.EnterSpan(kind, tag)
	case modeAuto:
		if t.hintCursor != nil && t.hintEnabled {
			t.hintCursor.EnterSpan(kind, tag)
			t.hintSpanDepth++
		}
	case modeStrictReplay:
		sc := t.strict
		if !sc.inContinuation() {
			if sc.pos >= len(sc.events) {
				t.abortReplayDivergence(fmt.Sprintf("unexpected PushSpan(%s, %q) past replay EOF (pos %d)", kind, tag, sc.pos))
			}
			ev := sc.events[sc.pos]
			if ev.Kind != ir.EvPushSpan || ev.SpanKind != kind || ev.Tag != tag {
				t.abortReplayDivergence(fmt.Sprintf("replay span mismatch at event #%d: got PushSpan(%s, %q), recorded %s",
					sc.pos, kind, tag, describeEvent(ev)))
			}
			sc.pos++
		}
	}
	if kind == ir.SpanRecursive {
		t.pushRecCeiling(maxDepth)
	}
	t.spanKindStack = append(t.spanKindStack, kind)
	if t.mode != modeMakeFuzz {
		t.recordEvent(ir.PushSpanEvent(kind, tag), meta)
	}
}

func (t *T) popSpan() {
	var poppedKind ir.SpanKind
	if n := len(t.spanKindStack); n > 0 {
		poppedKind = t.spanKindStack[n-1]
		t.spanKindStack = t.spanKindStack[:n-1]
		if poppedKind == ir.SpanRecursive && t.recSpanDepth > 0 {
			t.recSpanDepth--
			t.recCeilStack = t.recCeilStack[:t.recSpanDepth]
		}
	}
	switch t.mode {
	case modeMakeFuzz:
		return
	case modeAdaptiveReplay:
		t.adaptive.PopSpan()
	case modeAuto:
		if t.hintCursor != nil && t.hintEnabled && t.hintSpanDepth > 0 {
			t.hintCursor.PopSpan()
			t.hintSpanDepth--
		}
	case modeStrictReplay:
		sc := t.strict
		if !sc.inContinuation() {
			if sc.pos >= len(sc.events) {
				t.abortReplayDivergence(fmt.Sprintf("unexpected PopSpan(%s) past replay EOF (pos %d)", poppedKind, sc.pos))
			}
			ev := sc.events[sc.pos]
			if ev.Kind != ir.EvPopSpan {
				t.abortReplayDivergence(fmt.Sprintf("replay span mismatch at event #%d: expected PopSpan(%s), recorded %s",
					sc.pos, poppedKind, describeEvent(ev)))
			}
			sc.pos++
		}
	}
	t.recordEvent(ir.PopSpanEvent(), shrink.EventMeta{})
}

func (t *T) rewindHintSpans(depthMark int) {
	for t.hintSpanDepth > depthMark {
		t.hintCursor.PopSpan()
		t.hintSpanDepth--
	}
}

type filterCheckpoint struct {
	hintDepth          int
	spanLen            int
	recDepth           int
	drawDepth          int
	drawCalls          int
	captured           int
	logLen             int
	explicitVerdict    string
	hasExplicitVerdict bool
	labelUndoLen       int
	targetUndoLen      int
	onFailure          int
	permSeq            uint32
	drvPhases          int
	drvEvents          int
}

func (t *T) saveFilterCheckpoint() filterCheckpoint {
	t.mu.Lock()
	logLen := t.logBuf.Len()
	expVerdict := t.explicitVerdict
	hasExpVerdict := t.hasExplicitVerdict
	labelUndoLen := len(t.labelUndoLog)
	targetUndoLen := len(t.targetUndoLog)
	onFailLen := len(t.onFailure)
	t.mu.Unlock()
	return filterCheckpoint{
		hintDepth:          t.hintSpanDepth,
		spanLen:            len(t.spanKindStack),
		recDepth:           t.recSpanDepth,
		drawDepth:          t.drawDepth,
		drawCalls:          t.drawCalls,
		captured:           len(t.capturedDraws),
		logLen:             logLen,
		explicitVerdict:    expVerdict,
		hasExplicitVerdict: hasExpVerdict,
		labelUndoLen:       labelUndoLen,
		targetUndoLen:      targetUndoLen,
		onFailure:          onFailLen,
		permSeq:            t.permGroupSeq,
		drvPhases:          len(t.driverPhases),
		drvEvents:          len(t.driverEvents),
	}
}

func (t *T) rewindFilterTelemetry(cp filterCheckpoint) {
	t.drawCalls = cp.drawCalls
	clear(t.capturedDraws[cp.captured:])
	t.capturedDraws = t.capturedDraws[:cp.captured]
	t.rewindDriverTelemetry(cp.drvPhases, cp.drvEvents)

	t.mu.Lock()
	t.logBuf.Truncate(cp.logLen)
	t.explicitVerdict = cp.explicitVerdict
	t.hasExplicitVerdict = cp.hasExplicitVerdict
	for i := len(t.labelUndoLog) - 1; i >= cp.labelUndoLen; i-- {
		delete(t.trialLabels, t.labelUndoLog[i])
		t.labelUndoLog[i] = ""
	}
	t.labelUndoLog = t.labelUndoLog[:cp.labelUndoLen]
	for i := len(t.targetUndoLog) - 1; i >= cp.targetUndoLen; i-- {
		ent := t.targetUndoLog[i]
		if ent.hadPrev {
			t.trialTargets[ent.label] = ent.prevScore
		} else {
			delete(t.trialTargets, ent.label)
		}
		t.targetUndoLog[i] = targetUndoEntry{}
	}
	t.targetUndoLog = t.targetUndoLog[:cp.targetUndoLen]
	if len(t.trialTargets) == 0 {
		t.trialTargets = nil
	}
	clear(t.onFailure[cp.onFailure:])
	t.onFailure = t.onFailure[:cp.onFailure]
	t.mu.Unlock()
}

func (t *T) rewindFilterRetryState(cp filterCheckpoint, tMark int) {
	t.truncateTape(tMark)
	t.rewindHintSpans(cp.hintDepth)
	t.spanKindStack = t.spanKindStack[:cp.spanLen]
	t.recSpanDepth = cp.recDepth
	t.recCeilStack = t.recCeilStack[:cp.recDepth]
	t.drawDepth = cp.drawDepth
	t.permGroupSeq = cp.permSeq
	t.rewindFilterTelemetry(cp)
}

// filterRetry is the single canonical four-mode local retry and exhaustion
// kernel shared across Filter, UniqueSlice, UniqueSliceBy, and MapOf. Every
// unaccepted attempt that records no new failure,
// panic, or unexpected runtime.Goexit() rolls back speculative logs, Verdict
// overrides, labels, targets, OnFailure callbacks, draw captures/counts, and
// Driver phases/telemetry (retaining Cleanup callbacks and retaining strictly
// the final unaccepted attempt's Choice-IR events upon Discard so pre-attempt
// non-fatal failures replay verbatim under Fail > Discard), while preserving
// the failing attempt's diagnostics, OnFailure callbacks, and telemetry
// whenever a new failure, panic, or unexpected runtime.Goexit() occurs inside
// the attempt.
//
//go:noinline
func (t *T) filterRetry(origin discardOrigin, tryOnce func() bool) {
	t.closePrologue()
	t.enterUnwindScope(filterRetryFunc)
	t.mu.Lock()
	t.filterDepth++
	t.mu.Unlock()
	cp := t.saveFilterCheckpoint()
	keepAttempt := false
	inAttempt := false
	mark := t.markScope()
	defer func() {
		if !keepAttempt && !t.scopeFailed(mark, inAttempt, filterRetryFunc) {
			t.rewindFilterTelemetry(cp)
		}
		t.mu.Lock()
		t.filterDepth--
		if t.filterDepth == 0 {
			clear(t.labelUndoLog)
			t.labelUndoLog = t.labelUndoLog[:0]
			clear(t.targetUndoLog)
			t.targetUndoLog = t.targetUndoLog[:0]
		}
		t.mu.Unlock()
	}()

	switch {
	case t.mode == modeAuto:
		wasHint := t.hintEnabled
		for attempt := range maxFilterRetries {
			if attempt == 1 && wasHint {
				t.setWalkHintEnabled(false)
			}
			wMark := t.walk.Mark()
			tMark := t.tapeLen()
			mark = t.markScope()
			inAttempt = true
			ok := tryOnce()
			inAttempt = false
			if ok {
				keepAttempt = true
				if wasHint && !t.hintEnabled {
					t.setWalkHintEnabled(true)
				}
				return
			}
			if t.scopeFailed(mark, false, filterRetryFunc) {
				keepAttempt = true
				t.discardWithOrigin(origin)
			}
			if t.walk.RewindReject(wMark) {
				t.discardWithOrigin(origin)
			}
			if attempt+1 == maxFilterRetries {
				t.mu.Lock()
				t.filterCapDiscard = true
				t.mu.Unlock()
				t.discardWithOrigin(origin)
			}
			t.rewindFilterRetryState(cp, tMark)
		}

	case t.mode == modeStrictReplay && t.strict.inContinuation():
		for attempt := range maxFilterRetries {
			tMark := t.tapeLen()
			mark = t.markScope()
			inAttempt = true
			ok := tryOnce()
			inAttempt = false
			if ok {
				keepAttempt = true
				return
			}
			if t.scopeFailed(mark, false, filterRetryFunc) {
				keepAttempt = true
				t.discardWithOrigin(origin)
			}
			if attempt+1 == maxFilterRetries {
				t.discardWithOrigin(origin)
			}
			t.rewindFilterRetryState(cp, tMark)
		}

	default:
		mark = t.markScope()
		inAttempt = true
		ok := tryOnce()
		inAttempt = false
		if ok {
			keepAttempt = true
			return
		}
		if t.scopeFailed(mark, false, filterRetryFunc) {
			keepAttempt = true
		}
		t.discardWithOrigin(origin)
	}
}

func (t *T) drawSwarmMask(weights []uint32) []bool {
	mask := make([]bool, len(weights))
	var posIdxs []int
	enabled := 0
	for i, w := range weights {
		if w > 0 {
			posIdxs = append(posIdxs, i)
			if (t.rng.Uint64() & 1) == 1 {
				mask[i] = true
				enabled++
			}
		}
	}
	if enabled == 0 && len(posIdxs) > 0 {
		mask[posIdxs[t.rng.IntN(len(posIdxs))]] = true
	}
	return mask
}

func (t *T) getOrDrawSwarmMaskFor(inst *swarmInst, weights []uint32, forceSwarm bool) []bool {
	if t.mode != modeAuto || t.standalone || (!t.swarmEnabled && !forceSwarm) || inst == nil {
		return nil
	}
	if inst.trialCtorHash != 0 {
		key := swarmSiteKey{ctorHash: inst.trialCtorHash, arity: len(weights)}
		if m, ok := t.swarmSiteMasks[key]; ok {
			return m
		}
		mask := t.drawSwarmMask(weights)
		if t.swarmSiteMasks == nil {
			t.swarmSiteMasks = make(map[swarmSiteKey][]bool, 4)
		}
		t.swarmSiteMasks[key] = mask
		return mask
	}
	if m, ok := t.swarmMasks[inst]; ok && len(m) == len(weights) {
		return m
	}
	mask := t.drawSwarmMask(weights)
	if t.swarmMasks == nil {
		t.swarmMasks = make(map[*swarmInst][]bool, 4)
	}
	t.swarmMasks[inst] = mask
	return mask
}

func overlayPinnedSwarmMask(baseMask []bool, weights []uint32, pinned []bool, scratch []bool) []bool {
	if len(baseMask) == 0 || len(pinned) == 0 {
		return baseMask
	}
	var eff []bool
	if len(baseMask) <= len(scratch) {
		eff = scratch[:len(baseMask)]
	} else {
		eff = make([]bool, len(baseMask))
	}
	copy(eff, baseMask)
	nPin := min(len(baseMask), len(weights), len(pinned))
	for i := range nPin {
		if pinned[i] && weights[i] > 0 {
			eff[i] = true
		}
	}
	return eff
}

func (t *T) handleWalkErr(err error) {
	if err == nil {
		return
	}
	switch err {
	case choicetree.ErrCardOverflow, choicetree.ErrNonSingletonFloat:
		t.failContract(err.Error())
	default:
		t.Discard("domain-exhausted")
	}
}

func (t *T) consumeStrictEvent(want ir.EventKind) ir.Event {
	sc := t.strict
	if sc.pos >= len(sc.events) {
		t.abortReplayDivergence(fmt.Sprintf("unexpected %s draw past replay EOF (pos %d)", want, sc.pos))
	}
	ev := sc.events[sc.pos]
	if ev.Kind != want {
		t.abortReplayDivergence(fmt.Sprintf("replay draw mismatch at event #%d: expected %s, recorded %s",
			sc.pos, want, describeEvent(ev)))
	}
	sc.pos++
	return ev
}

func describeEvent(ev ir.Event) string {
	if ev.Kind == ir.EvPushSpan {
		return fmt.Sprintf("PushSpan(%s, %q)", ev.SpanKind, ev.Tag)
	}
	return ev.Kind.String()
}

// --- The Seven Choice-IR Primitive Operations on *T ---

func (t *T) chooseBool(p float64) bool {
	t.closePrologue()
	if p <= 0 {
		return false
	}
	if p >= 1 {
		return true
	}
	var v bool
	switch t.mode {
	case modeAuto, modeMustExhaust:
		var err error
		v, err = t.walk.ChooseBool(p)
		t.handleWalkErr(err)
	case modeAdaptiveReplay:
		v = t.adaptive.Bool()
	case modeStrictReplay:
		if t.strict.inContinuation() {
			v = t.rng.Float64() < p
		} else {
			v = t.consumeStrictEvent(ir.EvBool).BoolVal
		}
	case modeMakeFuzz:
		return t.fuzz.chooseBool(p)
	}
	t.recordEvent(ir.BoolEvent(v), shrink.EventMeta{})
	return v
}

func (t *T) chooseInt(minV, maxV, target int64, dist choicetree.NumDist) int64 {
	return t.chooseIntWithMeta(minV, maxV, target, dist, shrink.IntMeta(minV, maxV, target), false)
}

func (t *T) choosePermDigit(maxDigit int64, permGroup uint32) int64 {
	return t.chooseIntWithMeta(0, maxDigit, 0, choicetree.DistUniform, shrink.PermMeta(maxDigit, permGroup), true)
}

func (t *T) chooseIntWithMeta(minV, maxV, target int64, dist choicetree.NumDist, meta shrink.EventMeta, isPerm bool) int64 {
	t.closePrologue()
	if minV == maxV {
		return minV
	}
	var v int64
	switch t.mode {
	case modeAuto, modeMustExhaust:
		var err error
		v, err = t.walk.ChooseInt(minV, maxV, target, dist)
		t.handleWalkErr(err)
	case modeAdaptiveReplay:
		v = t.adaptive.Int(minV, maxV, target)
	case modeStrictReplay:
		if t.strict.inContinuation() {
			u := choicetree.SampleU64(t.rng, ir.Int64ToOrderU64(minV), ir.Int64ToOrderU64(maxV), ir.Int64ToOrderU64(target), dist)
			v = ir.OrderU64ToInt64(u)
		} else {
			ev := t.consumeStrictEvent(ir.EvInt)
			if ev.IntVal < minV || ev.IntVal > maxV {
				t.abortReplayDivergence(fmt.Sprintf("replay Int(%d) outside legal range [%d, %d]", ev.IntVal, minV, maxV))
			}
			v = ev.IntVal
		}
	case modeMakeFuzz:
		if isPerm {
			return t.fuzz.choosePermDigit(maxV)
		}
		return t.fuzz.chooseInt(minV, maxV, target)
	}
	t.recordEvent(ir.IntEvent(v), meta)
	return v
}

func (t *T) chooseLen(minLen, maxLen int, dist choicetree.LenDist) int {
	t.closePrologue()
	if minLen == maxLen {
		return minLen
	}
	tgt := int64(0)
	if minLen > 0 {
		tgt = int64(minLen)
	}
	meta := shrink.IntMeta(int64(minLen), int64(maxLen), tgt)
	var n int
	switch t.mode {
	case modeAuto, modeMustExhaust:
		var err error
		n, err = t.walk.ChooseLen(minLen, maxLen, dist)
		t.handleWalkErr(err)
	case modeAdaptiveReplay:
		n = int(t.adaptive.Int(int64(minLen), int64(maxLen), tgt))
	case modeStrictReplay:
		if t.strict.inContinuation() {
			n = choicetree.SampleLen(t.rng, minLen, maxLen, dist)
		} else {
			ev := t.consumeStrictEvent(ir.EvInt)
			if ev.IntVal < int64(minLen) || ev.IntVal > int64(maxLen) {
				t.abortReplayDivergence(fmt.Sprintf("replay length(%d) outside legal range [%d, %d]", ev.IntVal, minLen, maxLen))
			}
			n = int(ev.IntVal)
		}
	case modeMakeFuzz:
		return t.fuzz.chooseLen(minLen, maxLen)
	}
	t.recordEvent(ir.IntEvent(int64(n)), meta)
	return n
}

func (t *T) chooseUint(minV, maxV, target uint64, dist choicetree.NumDist) uint64 {
	t.closePrologue()
	if minV == maxV {
		return minV
	}
	var v uint64
	switch t.mode {
	case modeAuto, modeMustExhaust:
		var err error
		v, err = t.walk.ChooseUint(minV, maxV, target, dist)
		t.handleWalkErr(err)
	case modeAdaptiveReplay:
		v = t.adaptive.Uint(minV, maxV, target)
	case modeStrictReplay:
		if t.strict.inContinuation() {
			v = choicetree.SampleU64(t.rng, minV, maxV, target, dist)
		} else {
			ev := t.consumeStrictEvent(ir.EvUint)
			if ev.UintVal < minV || ev.UintVal > maxV {
				t.abortReplayDivergence(fmt.Sprintf("replay Uint(%d) outside legal range [%d, %d]", ev.UintVal, minV, maxV))
			}
			v = ev.UintVal
		}
	case modeMakeFuzz:
		return t.fuzz.chooseU64Payload(minV, maxV, target)
	}
	t.recordEvent(ir.UintEvent(v), shrink.UintMeta(minV, maxV, target))
	return v
}

func (t *T) chooseFloatRank(bits uint8, flags ir.FloatFlags, minRank, maxRank uint64, dist choicetree.NumDist) uint64 {
	t.closePrologue()
	if minRank == maxRank {
		return minRank
	}
	var r uint64
	switch t.mode {
	case modeAuto, modeMustExhaust:
		var err error
		r, err = t.walk.ChooseFloatRank(bits, flags, minRank, maxRank, dist)
		t.handleWalkErr(err)
	case modeAdaptiveReplay:
		r = t.adaptive.FloatRank(bits, flags, minRank, maxRank)
	case modeStrictReplay:
		if t.strict.inContinuation() {
			r = choicetree.SampleFloatRank(t.rng, bits, flags, minRank, maxRank, dist)
		} else if bits == 32 {
			ev := t.consumeStrictEvent(ir.EvFloat32)
			var ok bool
			_, r, ok = ir.ValidateFloat32WireBits(uint32(ev.UintVal), flags, minRank, maxRank)
			if !ok {
				t.abortReplayDivergence(fmt.Sprintf("replay Float32(0x%08x) illegal for flags=%d range=[%d, %d]",
					uint32(ev.UintVal), flags, minRank, maxRank))
			}
		} else {
			ev := t.consumeStrictEvent(ir.EvFloat64)
			var ok bool
			_, r, ok = ir.ValidateFloat64WireBits(ev.UintVal, flags, minRank, maxRank)
			if !ok {
				t.abortReplayDivergence(fmt.Sprintf("replay Float64(0x%016x) illegal for flags=%d range=[%d, %d]",
					ev.UintVal, flags, minRank, maxRank))
			}
		}
	case modeMakeFuzz:
		tgt, _ := ir.FloatShrinkTargetRank(bits, flags, minRank, maxRank)
		return t.fuzz.chooseU64Payload(minRank, maxRank, tgt)
	}
	if bits == 32 {
		v, _ := ir.RankToFloat32(r, flags)
		t.recordEvent(ir.Float32Event(v), shrink.FloatMeta(flags, minRank, maxRank))
	} else {
		v, _ := ir.RankToFloat64(r, flags)
		t.recordEvent(ir.Float64Event(v), shrink.FloatMeta(flags, minRank, maxRank))
	}
	return r
}

func (t *T) chooseFloat32(flags ir.FloatFlags, minRank, maxRank uint64, dist choicetree.NumDist) float32 {
	r := t.chooseFloatRank(32, flags, minRank, maxRank, dist)
	v, _ := ir.RankToFloat32(r, flags)
	return v
}

func (t *T) chooseFloat64(flags ir.FloatFlags, minRank, maxRank uint64, dist choicetree.NumDist) float64 {
	r := t.chooseFloatRank(64, flags, minRank, maxRank, dist)
	v, _ := ir.RankToFloat64(r, flags)
	return v
}

func (t *T) walkChooseChoice(weights []uint32, mask []bool, recDepth, maxRecDepth int) (uint64, error) {
	t.choiceScratch = append(t.choiceScratch[:0], weights...)
	return t.walk.ChooseChoice(t.choiceScratch, mask, recDepth, maxRecDepth)
}

func (t *T) chooseLeafChoice(weights []uint32, inst *swarmInst) uint64 {
	return t.chooseChoiceCore(weights, weights, weights, nil, inst, false, false, true)
}

func (t *T) chooseChoice(weights []uint32, pinned []bool, inst *swarmInst, isRecursiveBranch bool) uint64 {
	return t.chooseChoiceCore(weights, weights, weights, pinned, inst, false, isRecursiveBranch, false)
}

func (t *T) chooseChoiceWithBiasAndSwarm(weights, walkWeights, swarmWeights []uint32, pinned []bool, inst *swarmInst, forceSwarm, isRecursiveBranch bool) uint64 {
	return t.chooseChoiceCore(weights, walkWeights, swarmWeights, pinned, inst, forceSwarm, isRecursiveBranch, false)
}

func (t *T) chooseChoiceCore(weights, walkWeights, swarmWeights []uint32, pinned []bool, inst *swarmInst, forceSwarm, isRecursiveBranch, isLeaf bool) uint64 {
	t.closePrologue()
	firstPos, posArms := ir.PositiveArms(weights)
	if posArms == 0 {
		panic("assay: Choice requires at least one positive weight")
	}
	if posArms == 1 {
		return uint64(firstPos)
	}
	effRecDepth := 0
	effMaxDepth := choicetree.DefaultMaxRecDepth
	if isRecursiveBranch && t.recSpanDepth > 0 {
		top := t.recCeilStack[t.recSpanDepth-1]
		if top.branchCeil < math.MaxInt {
			effRecDepth = t.recSpanDepth - top.branchOrigin
			effMaxDepth = top.branchCeil - top.branchOrigin
			if effRecDepth >= effMaxDepth {
				return uint64(firstPos)
			}
		}
	}

	var chosen uint64
	switch t.mode {
	case modeAuto:
		var maskBuf [16]bool
		baseMask := t.getOrDrawSwarmMaskFor(inst, swarmWeights, forceSwarm)
		mask := overlayPinnedSwarmMask(baseMask, swarmWeights, pinned, maskBuf[:])
		var err error
		chosen, err = t.walkChooseChoice(walkWeights, mask, effRecDepth, effMaxDepth)
		t.handleWalkErr(err)
	case modeMustExhaust:
		var err error
		chosen, err = t.walkChooseChoice(weights, nil, effRecDepth, effMaxDepth)
		t.handleWalkErr(err)
	case modeAdaptiveReplay:
		chosen, _ = t.adaptive.Choice(weights)
	case modeStrictReplay:
		if t.strict.inContinuation() {
			chosen, _ = choicetree.SampleWeightedChoice(t.rng, weights, effRecDepth, effMaxDepth, nil)
		} else {
			ev := t.consumeStrictEvent(ir.EvChoice)
			if ev.UintVal >= uint64(len(weights)) || weights[ev.UintVal] == 0 {
				t.abortReplayDivergence(fmt.Sprintf("replay Choice(%d) selects zero-weight or out-of-range arm (len=%d)",
					ev.UintVal, len(weights)))
			}
			chosen = ev.UintVal
		}
	case modeMakeFuzz:
		return t.fuzz.chooseChoice(weights, effRecDepth, effMaxDepth)
	}
	t.recordChoiceEventWithMeta(chosen, weights, isLeaf)
	return chosen
}

func resolveRuneAlphabet(alpha *ir.RuneAlphabet) ir.RuneAlphabet {
	if alpha != nil {
		return *alpha
	}
	return ir.UTF8Alphabet()
}

func (t *T) chooseBytes(minBytes, maxBytes int, dist choicetree.LenDist, alpha *ir.ByteAlphabet) []byte {
	t.closePrologue()
	a := ir.FullByteAlphabet()
	if alpha != nil {
		a = *alpha
	}
	if minBytes == maxBytes && (minBytes == 0 || a.Len() == 1) {
		return singletonBytes(minBytes, a.Target())
	}
	var out []byte
	switch t.mode {
	case modeAuto, modeMustExhaust:
		var err error
		out, err = t.walk.ChooseBytes(minBytes, maxBytes, dist, a)
		t.handleWalkErr(err)
	case modeAdaptiveReplay:
		out = t.adaptive.Bytes(minBytes, maxBytes, a)
	case modeStrictReplay:
		if t.strict.inContinuation() {
			l := choicetree.SampleLen(t.rng, minBytes, maxBytes, dist)
			out = make([]byte, l)
			for i := range out {
				out[i] = choicetree.SampleByte(t.rng, a)
			}
		} else {
			ev := t.consumeStrictEvent(ir.EvBytes)
			if len(ev.BytesVal) < minBytes || len(ev.BytesVal) > maxBytes {
				t.abortReplayDivergence(fmt.Sprintf("replay Bytes length %d outside [%d, %d]",
					len(ev.BytesVal), minBytes, maxBytes))
			}
			for i, b := range ev.BytesVal {
				if !a.Contains(b) {
					t.abortReplayDivergence(fmt.Sprintf("replay Bytes[%d]=0x%02x outside byte alphabet", i, b))
				}
			}
			out = slices.Clone(ev.BytesVal)
		}
	case modeMakeFuzz:
		return t.fuzz.chooseBytes(minBytes, maxBytes, a)
	}
	t.recordEvent(ir.Event{Kind: ir.EvBytes, BytesVal: out}, shrink.BytesMeta(minBytes, maxBytes, alpha))
	return out
}

func (t *T) chooseRunes(minRunes, maxRunes int, dist choicetree.LenDist, alpha *ir.RuneAlphabet) string {
	t.closePrologue()
	a := resolveRuneAlphabet(alpha)
	if minRunes == maxRunes && (minRunes == 0 || a.Len() == 1) {
		return singletonRunes(minRunes, a.Target())
	}
	var s string
	switch t.mode {
	case modeAuto, modeMustExhaust:
		var err error
		s, err = t.walk.ChooseRunes(minRunes, maxRunes, dist, a)
		t.handleWalkErr(err)
	case modeAdaptiveReplay:
		s = t.adaptive.Runes(minRunes, maxRunes, a)
	case modeStrictReplay:
		if t.strict.inContinuation() {
			l := choicetree.SampleLen(t.rng, minRunes, maxRunes, dist)
			var b strings.Builder
			b.Grow(l)
			for range l {
				b.WriteRune(choicetree.SampleRune(t.rng, a))
			}
			s = b.String()
		} else {
			ev := t.consumeStrictEvent(ir.EvRunes)
			rc := utf8.RuneCountInString(ev.StrVal)
			if rc < minRunes || rc > maxRunes {
				t.abortReplayDivergence(fmt.Sprintf("replay Runes length %d outside [%d, %d]", rc, minRunes, maxRunes))
			}
			for _, r := range ev.StrVal {
				if !a.Contains(r) {
					t.abortReplayDivergence(fmt.Sprintf("replay Runes rune %U outside rune alphabet", r))
				}
			}
			s = ev.StrVal
		}
	case modeMakeFuzz:
		return t.fuzz.chooseRunes(minRunes, maxRunes, a)
	}
	t.recordEvent(ir.RunesEvent(s), shrink.RunesMeta(minRunes, maxRunes, alpha))
	return s
}

func (t *T) chooseRune(alpha *ir.RuneAlphabet) rune {
	t.closePrologue()
	a := resolveRuneAlphabet(alpha)
	if a.Len() == 1 {
		return a.Target()
	}
	var r rune
	switch t.mode {
	case modeAuto, modeMustExhaust:
		var err error
		r, err = t.walk.ChooseRune(a)
		t.handleWalkErr(err)
	case modeAdaptiveReplay:
		r = t.adaptive.Rune(a)
	case modeStrictReplay:
		if t.strict.inContinuation() {
			r = choicetree.SampleRune(t.rng, a)
		} else {
			ev := t.consumeStrictEvent(ir.EvRunes)
			decoded, width := utf8.DecodeRuneInString(ev.StrVal)
			if width == 0 || width != len(ev.StrVal) || (decoded == utf8.RuneError && !utf8.ValidString(ev.StrVal)) {
				t.abortReplayDivergence("replay Rune payload is not a single valid UTF-8 rune")
			}
			if !a.Contains(decoded) {
				t.abortReplayDivergence(fmt.Sprintf("replay Rune %U outside rune alphabet", decoded))
			}
			r = decoded
		}
	case modeMakeFuzz:
		return t.fuzz.chooseRune(a)
	}
	t.recordEvent(ir.RunesEvent(string(r)), shrink.RunesMeta(1, 1, alpha))
	return r
}

func (t *T) nextPermGroup() uint32 {
	t.permGroupSeq++
	if t.permGroupSeq == 0 {
		t.permGroupSeq = 1
	}
	return t.permGroupSeq
}

// itoaArm formats an arm index without allocation on common small indices.
func itoaArm(idx uint64) string {
	return strconv.FormatUint(idx, 10)
}
