package shrink

import (
	"crypto/sha256"
	"fmt"
	"math"
	"strconv"
	"strings"
	"testing"
	"unicode"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/ir"
)

func mustFromRuneTables(t *testing.T, tables ...*unicode.RangeTable) ir.RuneAlphabet {
	t.Helper()
	alpha, errMsg := ir.TryFromRuneTables(tables...)
	if errMsg != "" {
		t.Fatalf("TryFromRuneTables: %s", errMsg)
	}
	return alpha
}

// Universal candidate, span-tree, four-tier shrink-order, discard-taint,
// budget, determinism, and fixpoint auditor plus Choice-IR ReplayCursor fixture
// builders and single-point fault-injection unit tests for internal/shrink.

type shrinkFailReporter interface {
	Helper()
	Fatalf(format string, args ...any)
}

type shrinkAuditAbort struct{}

type capturingShrinkReporter struct {
	failed bool
	msg    string
}

func (r *capturingShrinkReporter) Helper() {}

func (r *capturingShrinkReporter) Fatalf(format string, args ...any) {
	r.failed = true
	r.msg = fmt.Sprintf(format, args...)
	panic(shrinkAuditAbort{})
}

func runShrinkAuditCapture(fn func(r shrinkFailReporter)) (failed bool, msg string) {
	var rep capturingShrinkReporter
	defer func() {
		if rec := recover(); rec != nil {
			if _, ok := rec.(shrinkAuditAbort); !ok {
				panic(rec)
			}
		}
		failed = rep.failed
		msg = rep.msg
	}()
	fn(&rep)
	return false, ""
}

// --- Shared Choice-IR ReplayProgram & Tape Fixture Builders ---

// ReplayProgram evaluates a Choice-IR generator/property model over a
// ReplayCursor while recording aligned Event and EventMeta streams.
type ReplayProgram func(*recReplay) bool

type recReplay struct {
	cur  *ReplayCursor
	out  Tape
	pSeq uint32
}

func newRecReplay(cand Tape) *recReplay {
	return &recReplay{
		cur: NewReplayCursor(cand.Events),
		out: Tape{
			Events: []ir.Event{},
			Meta:   []EventMeta{},
		},
	}
}

func (r *recReplay) emit(ev ir.Event, meta EventMeta) {
	r.out.Events = append(r.out.Events, ev)
	r.out.Meta = append(r.out.Meta, meta)
}

func (r *recReplay) push(kind ir.SpanKind, tag string, meta EventMeta) {
	r.cur.EnterSpan(kind, tag)
	r.emit(ir.PushSpanEvent(kind, tag), meta)
}

func (r *recReplay) pop() {
	r.cur.PopSpan()
	r.emit(ir.PopSpanEvent(), EventMeta{})
}

func (r *recReplay) Bool() bool {
	v := r.cur.Bool()
	r.emit(ir.BoolEvent(v), EventMeta{})
	return v
}

func (r *recReplay) Int(minV, maxV, target int64) int64 {
	v := r.cur.Int(minV, maxV, target)
	r.emit(ir.IntEvent(v), IntMeta(minV, maxV, target))
	return v
}

func (r *recReplay) Uint(minV, maxV, target uint64) uint64 {
	v := r.cur.Uint(minV, maxV, target)
	r.emit(ir.UintEvent(v), UintMeta(minV, maxV, target))
	return v
}

func (r *recReplay) Float32(flags ir.FloatFlags, minR, maxR uint64) float32 {
	rk := r.cur.FloatRank(32, flags, minR, maxR)
	f, _ := ir.RankToFloat32(rk, flags)
	r.emit(ir.Float32Event(f), FloatMeta(flags, minR, maxR))
	return f
}

func (r *recReplay) Float64(flags ir.FloatFlags, minR, maxR uint64) float64 {
	rk := r.cur.FloatRank(64, flags, minR, maxR)
	f, _ := ir.RankToFloat64(rk, flags)
	r.emit(ir.Float64Event(f), FloatMeta(flags, minR, maxR))
	return f
}

func (r *recReplay) Choice(weights []uint32) int {
	idx, _ := r.cur.Choice(weights)
	r.emit(ir.ChoiceEvent(idx), ChoiceMeta(weights))
	return int(idx)
}

func (r *recReplay) LeafChoice(weights []uint32) int {
	idx, _ := r.cur.Choice(weights)
	r.emit(ir.ChoiceEvent(idx), LeafChoiceMeta(weights))
	return int(idx)
}

func (r *recReplay) Bytes(minL, maxL int, alpha *ir.ByteAlphabet) []byte {
	var a ir.ByteAlphabet
	if alpha != nil {
		a = *alpha
	}
	b := r.cur.Bytes(minL, maxL, a)
	r.emit(ir.BytesEvent(b), BytesMeta(minL, maxL, alpha))
	return b
}

func (r *recReplay) Runes(minL, maxL int, alpha *ir.RuneAlphabet) string {
	var a ir.RuneAlphabet
	if alpha != nil {
		a = *alpha
	}
	s := r.cur.Runes(minL, maxL, a)
	r.emit(ir.RunesEvent(s), RunesMeta(minL, maxL, alpha))
	return s
}

func (r *recReplay) SliceInt(minL, maxL int, elemMin, elemMax int64) []int64 {
	r.push(ir.SpanCollection, "", EventMeta{})
	n := minL
	if minL < maxL {
		n = int(r.Int(int64(minL), int64(maxL), int64(minL)))
	}
	vals := make([]int64, n)
	for i := range n {
		r.push(ir.SpanElement, "", EventMeta{})
		vals[i] = r.Int(elemMin, elemMax, defaultIntTarget(elemMin, elemMax))
		r.pop()
	}
	r.pop()
	return vals
}

func (r *recReplay) Subslice(n, minL, maxL int) []int {
	r.push(ir.SpanSubslice, "", SubsliceMeta(n, minL, maxL))
	k := minL
	if minL < maxL {
		k = int(r.Int(int64(minL), int64(maxL), int64(minL)))
	}
	out := make([]int, 0, k)
	rem := k
	for i := 0; i < n && rem > 0; i++ {
		avail := n - i
		if rem == avail {
			for j := i; j < n; j++ {
				out = append(out, j)
			}
			break
		}
		if !r.Bool() {
			out = append(out, i)
			rem--
		}
	}
	r.pop()
	return out
}

func (r *recReplay) PermSlice(n, minL, maxL int) []int {
	if maxL == 0 {
		return []int{}
	}
	if n == 1 && minL == 1 && maxL == 1 {
		return []int{0}
	}
	r.push(ir.SpanPermSlice, "", PermSliceMeta(n, minL, maxL))
	k := minL
	if minL < maxL {
		k = int(r.Int(int64(minL), int64(maxL), int64(minL)))
	}
	m := min(k, max(0, n-1))
	var digits []int
	if m > 0 {
		digits = make([]int, m)
		for i := range m {
			digits[i] = int(r.Int(0, int64(n-1-i), 0))
		}
	}
	r.pop()
	return DecodePartialLehmer(n, k, digits)
}

func (r *recReplay) Perm(n int) []int {
	r.pSeq++
	gid := r.pSeq
	digits := make([]int, n-1)
	for i := range n - 1 {
		v := r.cur.Int(0, int64(n-1-i), 0)
		r.emit(ir.IntEvent(v), PermMeta(int64(n-1-i), gid))
		digits[i] = int(v)
	}
	return DecodeLehmer(digits)
}

func (r *recReplay) Rune(alpha *ir.RuneAlphabet) rune {
	a := ir.UTF8Alphabet()
	if alpha != nil {
		a = *alpha
	}
	rn := r.cur.Rune(a)
	r.emit(ir.RunesEvent(string(rn)), RunesMeta(1, 1, &a))
	return rn
}

func recordTape(prog func(*recReplay), seedEvents ...ir.Event) Tape {
	r := newRecReplay(Tape{Events: seedEvents})
	prog(r)
	return r.out
}

func bareAlignedTape(events ...ir.Event) Tape {
	if len(events) == 0 {
		return Tape{
			Events: []ir.Event{},
			Meta:   []EventMeta{},
		}
	}
	return Tape{
		Events: ir.CloneEvents(events),
		Meta:   make([]EventMeta, len(events)),
	}
}

func buildSliceTape(minL, maxL int, vals []int64, elemMin, elemMax int64) Tape {
	var seed []ir.Event
	seed = append(seed, ir.PushSpanEvent(ir.SpanCollection, ""))
	if minL < maxL {
		seed = append(seed, ir.IntEvent(int64(len(vals))))
	}
	for _, v := range vals {
		seed = append(seed, ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(v), ir.PopSpanEvent())
	}
	seed = append(seed, ir.PopSpanEvent())
	return recordTape(func(r *recReplay) {
		_ = r.SliceInt(minL, maxL, elemMin, elemMax)
	}, seed...)
}

func buildOpenSliceTape(elemKind ir.SpanKind, minL, maxL int, plannedLen int64, vals []int64, elemMin, elemMax int64, openLastElem bool) Tape {
	evs := []ir.Event{ir.PushSpanEvent(ir.SpanCollection, "")}
	meta := []EventMeta{{}}
	if minL < maxL {
		evs = append(evs, ir.IntEvent(plannedLen))
		meta = append(meta, IntMeta(int64(minL), int64(maxL), defaultIntTarget(int64(minL), int64(maxL))))
	}
	elemMeta := IntMeta(elemMin, elemMax, defaultIntTarget(elemMin, elemMax))
	for i, v := range vals {
		evs = append(evs, ir.PushSpanEvent(elemKind, ""), ir.IntEvent(v))
		meta = append(meta, EventMeta{}, elemMeta)
		if !openLastElem || i+1 < len(vals) {
			evs = append(evs, ir.PopSpanEvent())
			meta = append(meta, EventMeta{})
		}
	}
	return Tape{Events: evs, Meta: meta}
}

func buildTwoElemColTape(drawElem func(*recReplay), ev0, ev1 ir.Event) Tape {
	return recordTape(func(r *recReplay) {
		r.push(ir.SpanCollection, "", EventMeta{})
		r.push(ir.SpanElement, "", EventMeta{})
		drawElem(r)
		r.pop()
		r.push(ir.SpanElement, "", EventMeta{})
		drawElem(r)
		r.pop()
		r.pop()
	},
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.PushSpanEvent(ir.SpanElement, ""), ev0, ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanElement, ""), ev1, ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	)
}

func reversedPerm(n int) []int {
	p := make([]int, n)
	for i := range n {
		p[i] = n - 1 - i
	}
	return p
}

func buildPermGroupTape(perm []int, gid uint32) Tape {
	digits := EncodeLehmer(perm)
	evs := make([]ir.Event, len(digits))
	meta := make([]EventMeta, len(digits))
	n := len(perm)
	for i, d := range digits {
		evs[i] = ir.IntEvent(int64(d))
		meta[i] = PermMeta(int64(n-1-i), gid)
	}
	return Tape{Events: evs, Meta: meta}
}

func buildPermTape(perm []int) Tape {
	return buildPermGroupTape(perm, 1)
}

type seqTestAdapter struct {
	name      string
	kind      ir.EventKind
	mkEv      func(string) ir.Event
	readStr   func(ir.Event) string
	rangeMeta func(minL, maxL int, lo, hi byte) EventMeta
}

func seqTestAdapters() [2]seqTestAdapter {
	return [2]seqTestAdapter{
		{
			name:    "Bytes",
			kind:    ir.EvBytes,
			mkEv:    func(s string) ir.Event { return ir.BytesEvent([]byte(s)) },
			readStr: func(ev ir.Event) string { return string(ev.BytesVal) },
			rangeMeta: func(minL, maxL int, lo, hi byte) EventMeta {
				a := ir.ByteRangeAlphabet(lo, hi)
				return BytesMeta(minL, maxL, &a)
			},
		},
		{
			name:    "Runes",
			kind:    ir.EvRunes,
			mkEv:    ir.RunesEvent,
			readStr: func(ev ir.Event) string { return ev.StrVal },
			rangeMeta: func(minL, maxL int, lo, hi byte) EventMeta {
				buf := make([]byte, int(hi-lo)+1)
				for i := range buf {
					buf[i] = lo + byte(i)
				}
				a := ir.CustomRuneAlphabet(string(buf))
				return RunesMeta(minL, maxL, &a)
			},
		},
	}
}

type ordScalarTestAdapter struct {
	name   string
	kind   ir.EventKind
	mkEv   func(int64) ir.Event
	readV  func(ir.Event) int64
	mkMeta func(mn, mx, tgt int64) EventMeta
}

func ordScalarTestAdapters() [2]ordScalarTestAdapter {
	return [2]ordScalarTestAdapter{
		{
			name:   "Int",
			kind:   ir.EvInt,
			mkEv:   ir.IntEvent,
			readV:  func(ev ir.Event) int64 { return ev.IntVal },
			mkMeta: IntMeta,
		},
		{
			name:   "Uint",
			kind:   ir.EvUint,
			mkEv:   func(v int64) ir.Event { return ir.UintEvent(uint64(v)) },
			readV:  func(ev ir.Event) int64 { return int64(ev.UintVal) },
			mkMeta: func(mn, mx, tgt int64) EventMeta { return UintMeta(uint64(mn), uint64(mx), uint64(tgt)) },
		},
	}
}

func buildMemoPromotionFixture(tgt0 int64, corruptScratch bool, extra func(a, b int64) (EvalResult, bool)) (Tape, *int, func(Tape) EvalResult) {
	seed := Tape{
		Events: []ir.Event{ir.IntEvent(6), ir.IntEvent(7)},
		Meta:   []EventMeta{IntMeta(0, 20, tgt0), IntMeta(0, 20, 5)},
	}
	scratchRec := Tape{
		Events: []ir.Event{ir.IntEvent(1), ir.IntEvent(7)},
		Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 7)},
	}
	calls57 := new(int)
	eval := func(cand Tape) EvalResult {
		a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
		if corruptScratch {
			cand.Events[0].IntVal = 19
		}
		if a == 5 && b == 7 {
			*calls57++
			scratchRec.Events[0].IntVal = 1
			scratchRec.Events[1].IntVal = 7
			return EvalResult{Accepted: true, Recorded: scratchRec}
		}
		if a == 6 && b == 6 {
			if corruptScratch {
				scratchRec.Events[0].IntVal = 18
				scratchRec.Events[1].IntVal = 19
			}
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.IntEvent(6), ir.IntEvent(6)},
					Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 7)},
				},
			}
		}
		if extra != nil {
			if res, ok := extra(a, b); ok {
				return res
			}
		}
		return EvalResult{}
	}
	return seed, calls57, eval
}

type heavyMultiDrawWitness struct {
	hdrSum int64
	items  [][3]int64
	pick   int
	flag   bool
	arm    int
}

func buildHeavyMultiDrawFixture() (Tape, func(*recReplay) heavyMultiDrawWitness) {
	loF, hiF, _ := ir.Float64RangeBounds(-1000, 1000, 0)
	azAlpha := ir.CustomRuneAlphabet("abcdefghijklmnopqrstuvwxyz")
	byAlpha := ir.ByteRangeAlphabet('a', 'z')
	sample500 := make([]uint32, 500)
	for i := range sample500 {
		sample500[i] = 1
	}

	draw := func(r *recReplay) heavyMultiDrawWitness {
		var w heavyMultiDrawWitness
		r.push(ir.SpanDraw, "header", EventMeta{})
		i1 := r.Int(0, 10000, 0)
		u1 := r.Uint(0, 10000, 0)
		f1 := r.Float64(0, loF, hiF)
		b1 := r.Bytes(0, 24, &byAlpha)
		s1 := r.Runes(0, 24, &azAlpha)
		r.pop()
		w.hdrSum = i1 + int64(u1) + int64(f1) + int64(len(b1)) + int64(len(s1))

		r.push(ir.SpanDraw, "items", EventMeta{})
		r.push(ir.SpanCollection, "", EventMeta{})
		n := int(r.Int(1, 16, 1))
		w.items = make([][3]int64, n)
		for idx := range n {
			r.push(ir.SpanElement, "", EventMeta{})
			w.items[idx] = [3]int64{
				r.Int(0, 500, 0),
				r.Int(0, 500, 0),
				r.Int(0, 500, 0),
			}
			r.pop()
		}
		r.pop()
		r.pop()

		r.push(ir.SpanDraw, "pick", EventMeta{})
		w.pick = r.LeafChoice(sample500)
		r.pop()

		r.push(ir.SpanDraw, "tail", EventMeta{})
		w.flag = r.Bool()
		w.arm = r.Choice([]uint32{1, 1, 1})
		r.push(ir.SpanBranch, strconv.Itoa(w.arm), EventMeta{})
		if w.arm > 0 {
			_ = r.Runes(0, 20, &azAlpha)
			_ = r.Float64(0, loF, hiF)
		}
		r.pop()
		r.pop()
		return w
	}

	var seed []ir.Event
	seed = append(seed,
		ir.PushSpanEvent(ir.SpanDraw, "header"),
		ir.IntEvent(8421),
		ir.UintEvent(9137),
		ir.Float64Event(731.875),
		ir.BytesEvent([]byte("zyxwvutsrqponmlkjihg")),
		ir.RunesEvent("wvutsrqponmlkjihgfed"),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanDraw, "items"),
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.IntEvent(12),
	)
	for idx := range 12 {
		v := int64(50 + idx*10)
		seed = append(seed,
			ir.PushSpanEvent(ir.SpanElement, ""),
			ir.IntEvent(v),
			ir.IntEvent(v+3),
			ir.IntEvent(v+7),
			ir.PopSpanEvent(),
		)
	}
	seed = append(seed,
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanDraw, "pick"),
		ir.ChoiceEvent(473),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanDraw, "tail"),
		ir.BoolEvent(true),
		ir.ChoiceEvent(2),
		ir.PushSpanEvent(ir.SpanBranch, "2"),
		ir.RunesEvent("zzzzzzzzzzzzzzzz"),
		ir.Float64Event(-419.375),
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
	)
	return recordTape(func(r *recReplay) { _ = draw(r) }, seed...), draw
}

// --- Universal Shrink Auditor ---

type shrinkAuditOpts struct {
	allowMalformedSeed     bool
	allowMalformedRecorded bool
	nonCausalOrStateful    bool
}

type shrinkHooks struct {
	run func(initial Tape, cfg Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result
}

func prodShrinkHooks() shrinkHooks {
	return shrinkHooks{
		run: func(initial Tape, cfg Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
			if onCommit == nil {
				return Shrink(initial, cfg, eval)
			}
			return shrinkWithObserver(initial, cfg, eval, onCommit)
		},
	}
}

func checkedShrink(t *testing.T, initial Tape, cfg Config, eval func(Tape) EvalResult) Result {
	t.Helper()
	return auditShrink(t, prodShrinkHooks(), initial, cfg, shrinkAuditOpts{}, eval)
}

func checkedShrinkOpts(t *testing.T, initial Tape, cfg Config, opts shrinkAuditOpts, eval func(Tape) EvalResult) Result {
	t.Helper()
	return auditShrink(t, prodShrinkHooks(), initial, cfg, opts, eval)
}

func auditShrink(
	r shrinkFailReporter,
	hooks shrinkHooks,
	initial Tape,
	cfg Config,
	opts shrinkAuditOpts,
	eval func(Tape) EvalResult,
) Result {
	r.Helper()
	auditTapeAlignment(r, "initial seed", initial)
	if !opts.allowMalformedSeed {
		auditTape(r, "initial seed", initial)
	}

	maxBudget := max(0, cfg.Budget)
	liveIncumbent := initial.Clone()
	liveDiscarded := cfg.InitialDiscarded
	liveTaint := ""
	if liveDiscarded {
		liveTaint = cfg.InitialDiscardTaint
	}

	seenCands := make(map[[sha256.Size]byte]int)
	seenRejectedRealized := make(map[[sha256.Size]byte]struct{})
	var lastEvalDig [sha256.Size]byte
	hasLastEval := false
	evalCalls := 0

	var wrappedEval func(Tape) EvalResult
	if eval != nil {
		wrappedEval = func(cand Tape) EvalResult {
			evalCalls++
			if evalCalls > maxBudget {
				r.Fatalf("shrink budget overrun: evaluation #%d exceeds budget %d", evalCalls, maxBudget)
			}
			if !opts.allowMalformedSeed && !opts.allowMalformedRecorded {
				auditTape(r, "proposed candidate", cand)
			} else {
				auditTapeAlignment(r, "proposed candidate", cand)
			}
			dig := cand.Digest()
			seenCands[dig]++
			if seenCands[dig] > 1 {
				r.Fatalf("duplicate candidate evaluation: digest %x evaluated %d times", dig, seenCands[dig])
			}
			if _, seenReal := seenRejectedRealized[dig]; seenReal {
				r.Fatalf("duplicate realized-tape evaluation: candidate digest %x matches already-rejected realized tape", dig)
			}
			if cmp := compareShrinkTapes(cand, liveIncumbent); cmp >= 0 {
				r.Fatalf("proposed candidate shrink-order regression: compareShrinkTapes(cand, incumbent) = %d >= 0", cmp)
			}
			lastEvalDig = dig
			hasLastEval = true
			res := eval(cand)
			if !res.Accepted && len(res.Realized) > 0 {
				seenRejectedRealized[ir.TapeDigest(res.Realized)] = struct{}{}
			}
			return res
		}
	}

	onCommit := func(tr shrinkTransition) {
		if !opts.allowMalformedSeed && !opts.allowMalformedRecorded {
			auditTape(r, "committed incumbent", tr.next)
			auditTape(r, "committed proposal", tr.cand)
		} else {
			auditTapeAlignment(r, "committed incumbent", tr.next)
			auditTapeAlignment(r, "committed proposal", tr.cand)
		}
		if tr.prev.Digest() != liveIncumbent.Digest() {
			r.Fatalf("incumbent tracking desynced: transition prev %x != tracked incumbent %x",
				tr.prev.Digest(), liveIncumbent.Digest())
		}
		if tr.prevDiscarded != liveDiscarded || tr.prevTaint != liveTaint {
			r.Fatalf("incumbent discard tracking desynced: transition prev (%v, %q) != tracked (%v, %q)",
				tr.prevDiscarded, tr.prevTaint, liveDiscarded, liveTaint)
		}
		candDig := tr.cand.Digest()
		if seenCands[candDig] != 1 {
			r.Fatalf("committed unevaluated candidate: digest %x evaluation count = %d", candDig, seenCands[candDig])
		}
		if !tr.cached && (!hasLastEval || candDig != lastEvalDig) {
			r.Fatalf("uncached transition candidate %x does not match most recent evaluation %x", candDig, lastEvalDig)
		}
		if cmp := compareShrinkTapes(tr.cand, tr.prev); cmp >= 0 {
			r.Fatalf("committed proposal shrink-order regression: compareShrinkTapes(cand, prev) = %d >= 0", cmp)
		}
		wantDiverged := tr.next.Digest() != candDig
		if tr.diverged != wantDiverged {
			r.Fatalf("transition diverged flag mismatch: tr.diverged=%v != (next != cand)=%v", tr.diverged, wantDiverged)
		}

		prevM := computeTapeMetrics(tr.prev)
		nextM := computeTapeMetrics(tr.next)
		if nextM.recCount > prevM.recCount {
			r.Fatalf("committed shrink-order regression: SpanRecursive count increased %d -> %d",
				prevM.recCount, nextM.recCount)
		}
		if cmp := compareShrinkTapes(tr.next, tr.prev); cmp >= 0 {
			r.Fatalf("committed shrink-order regression: compareShrinkTapes(next, prev) = %d >= 0", cmp)
		}
		switch tr.kind {
		case propRecursiveLift:
			if nextM.recCount >= prevM.recCount || nextM.logicalComp > prevM.logicalComp {
				r.Fatalf("recursive-lifting regression: (recCount, logicalComp) went (%d, %d) -> (%d, %d)",
					prevM.recCount, prevM.logicalComp, nextM.recCount, nextM.logicalComp)
			}
		case propOpenColSubset:
			if len(tr.next.Events) >= len(tr.prev.Events) {
				r.Fatalf("bloated open-prefix divergence: open SpanCollection shrink produced len(next)=%d >= len(prev)=%d",
					len(tr.next.Events), len(tr.prev.Events))
			}
		case propOpenColLen:
			if tr.diverged && len(tr.next.Events) >= len(tr.prev.Events) {
				r.Fatalf("bloated open-prefix divergence: open SpanCollection shrink produced len(next)=%d >= len(prev)=%d",
					len(tr.next.Events), len(tr.prev.Events))
			}
		}

		if !liveDiscarded && tr.nextDiscarded {
			r.Fatalf("discard-tainted incumbent regression: non-discarded incumbent regressed to discarded (taint=%q)",
				tr.nextTaint)
		}
		if liveDiscarded && tr.nextDiscarded && tr.nextTaint != liveTaint {
			r.Fatalf("discard-tainted incumbent regression: discard taint changed %q -> %q",
				liveTaint, tr.nextTaint)
		}
		if !tr.nextDiscarded && tr.nextTaint != "" {
			r.Fatalf("discard-tainted incumbent regression: non-discarded incumbent carries non-empty taint %q",
				tr.nextTaint)
		}

		liveIncumbent = tr.next.Clone()
		liveDiscarded = tr.nextDiscarded
		liveTaint = tr.nextTaint
	}

	res := hooks.run(initial, cfg, wrappedEval, onCommit)
	if res.Trials != evalCalls {
		r.Fatalf("shrink trial count mismatch: Result.Trials=%d != actual evaluations=%d", res.Trials, evalCalls)
	}
	if !opts.allowMalformedSeed && !opts.allowMalformedRecorded {
		auditTape(r, "final minimized tape", res.Best)
	} else {
		auditTapeAlignment(r, "final minimized tape", res.Best)
	}
	if res.Best.Digest() != liveIncumbent.Digest() {
		r.Fatalf("final Best digest %x != tracked incumbent digest %x", res.Best.Digest(), liveIncumbent.Digest())
	}
	if res.Discarded != liveDiscarded || res.DiscardTaint != liveTaint {
		r.Fatalf("final discard state (%v, %q) != tracked incumbent discard state (%v, %q)",
			res.Discarded, res.DiscardTaint, liveDiscarded, liveTaint)
	}

	if !opts.nonCausalOrStateful && cfg.Budget > 0 && eval != nil {
		detCfg := cfg
		detCfg.OnAccept = nil
		res2 := hooks.run(initial, detCfg, eval, nil)
		if res2.Trials != res.Trials ||
			res2.Best.Digest() != res.Best.Digest() ||
			res2.Discarded != res.Discarded ||
			res2.DiscardTaint != res.DiscardTaint {
			r.Fatalf("non-deterministic shrink run: run1=(trials=%d, digest=%x, disc=%v/%q) vs run2=(trials=%d, digest=%x, disc=%v/%q)",
				res.Trials, res.Best.Digest(), res.Discarded, res.DiscardTaint,
				res2.Trials, res2.Best.Digest(), res2.Discarded, res2.DiscardTaint)
		}
		if res.Trials < cfg.Budget {
			fixCfg := Config{
				Budget:              cfg.Budget,
				InitialDiscarded:    res.Discarded,
				InitialDiscardTaint: res.DiscardTaint,
			}
			fixRes := hooks.run(res.Best, fixCfg, eval, nil)
			if fixRes.Best.Digest() != res.Best.Digest() {
				r.Fatalf("non-fixpoint early termination: finished at %d/%d trials, but re-run improved %x -> %x",
					res.Trials, cfg.Budget, res.Best.Digest(), fixRes.Best.Digest())
			}
		}
	}

	return res
}

func auditTapeAlignment(r shrinkFailReporter, label string, t Tape) {
	r.Helper()
	if len(t.Meta) != len(t.Events) {
		r.Fatalf("%s: metadata length %d != events length %d", label, len(t.Meta), len(t.Events))
	}
	if (t.Events == nil) != (t.Meta == nil) {
		r.Fatalf("%s: half-nil empty tape metadata (eventsNil=%v, metaNil=%v)",
			label, t.Events == nil, t.Meta == nil)
	}
}

func auditTape(r shrinkFailReporter, label string, t Tape) {
	r.Helper()
	auditTapeAlignment(r, label, t)
	for i, ev := range t.Events {
		m := t.Meta[i]
		switch ev.Kind {
		case ir.EvPushSpan:
			if ev.SpanKind < ir.SpanDraw || ev.SpanKind > ir.SpanPermSlice {
				r.Fatalf("%s: EvPushSpan[%d] illegal SpanKind %d", label, i, ev.SpanKind)
			}
			if !utf8.ValidString(ev.Tag) {
				r.Fatalf("%s: EvPushSpan[%d] invalid UTF-8 tag", label, i)
			}
			switch ev.SpanKind {
			case ir.SpanRecursive:
				if m.kind != metaNone && m.kind != metaRecursive {
					r.Fatalf("%s: SpanRecursive[%d] unexpected metadata kind %d", label, i, m.kind)
				}
			case ir.SpanCollection:
				if m.kind != metaNone && m.kind != metaCollection {
					r.Fatalf("%s: SpanCollection[%d] unexpected metadata kind %d", label, i, m.kind)
				}
			case ir.SpanSubslice:
				if m.kind != metaNone {
					if _, _, _, ok := m.SubsliceBounds(); !ok {
						r.Fatalf("%s: SpanSubslice[%d] invalid SubsliceMeta bounds", label, i)
					}
				}
			case ir.SpanPermSlice:
				if m.kind != metaNone {
					if m.kind != metaPermSlice {
						r.Fatalf("%s: SpanPermSlice[%d] unexpected metadata kind %d", label, i, m.kind)
					}
					if _, _, _, ok := m.PermSliceBounds(); !ok {
						r.Fatalf("%s: SpanPermSlice[%d] invalid PermSliceMeta bounds", label, i)
					}
				}
			default:
				if m.kind != metaNone {
					r.Fatalf("%s: EvPushSpan[%d] (%v) unexpected metadata kind %d", label, i, ev.SpanKind, m.kind)
				}
			}
		case ir.EvPopSpan, ir.EvBool:
			if m.kind != metaNone {
				r.Fatalf("%s: event[%d] (%v) unexpected metadata kind %d", label, i, ev.Kind, m.kind)
			}
		case ir.EvInt:
			if m.kind != metaNone {
				mn, mx, _, ok := intMetaBounds(m)
				if !ok {
					r.Fatalf("%s: EvInt[%d] invalid IntMeta", label, i)
				}
				if ev.IntVal < mn || ev.IntVal > mx {
					r.Fatalf("%s: EvInt[%d]=%d out of metadata bounds [%d, %d]", label, i, ev.IntVal, mn, mx)
				}
			}
		case ir.EvUint:
			if m.kind != metaNone {
				mn, mx, _, ok := uintMetaBounds(m)
				if !ok {
					r.Fatalf("%s: EvUint[%d] invalid UintMeta", label, i)
				}
				if ev.UintVal < mn || ev.UintVal > mx {
					r.Fatalf("%s: EvUint[%d]=%d out of metadata bounds [%d, %d]", label, i, ev.UintVal, mn, mx)
				}
			}
		case ir.EvFloat32:
			if ev.UintVal > math.MaxUint32 || ir.CanonicalFloat32Bits(math.Float32frombits(uint32(ev.UintVal))) != uint32(ev.UintVal) {
				r.Fatalf("%s: EvFloat32[%d]=0x%x non-canonical IEEE-754 bits", label, i, ev.UintVal)
			}
			if m.kind != metaNone {
				fl, mnR, mxR, ok := floatMetaBounds(m, 32)
				if !ok {
					r.Fatalf("%s: EvFloat32[%d] invalid FloatMeta", label, i)
				}
				rk, okR := ir.FloatBitsToRank(32, ev.UintVal, fl)
				if !okR || rk < mnR || rk > mxR {
					r.Fatalf("%s: EvFloat32[%d] out of metadata rank bounds [%d, %d] (ok=%v rank=%d)",
						label, i, mnR, mxR, okR, rk)
				}
			}
		case ir.EvFloat64:
			if ir.CanonicalFloat64Bits(math.Float64frombits(ev.UintVal)) != ev.UintVal {
				r.Fatalf("%s: EvFloat64[%d]=0x%x non-canonical IEEE-754 bits", label, i, ev.UintVal)
			}
			if m.kind != metaNone {
				fl, mnR, mxR, ok := floatMetaBounds(m, 64)
				if !ok {
					r.Fatalf("%s: EvFloat64[%d] invalid FloatMeta", label, i)
				}
				rk, okR := ir.FloatBitsToRank(64, ev.UintVal, fl)
				if !okR || rk < mnR || rk > mxR {
					r.Fatalf("%s: EvFloat64[%d] out of metadata rank bounds [%d, %d] (ok=%v rank=%d)",
						label, i, mnR, mxR, okR, rk)
				}
			}
		case ir.EvChoice:
			if m.kind != metaNone {
				if m.kind != metaChoice || len(m.choiceWeights) == 0 {
					r.Fatalf("%s: EvChoice[%d] invalid ChoiceMeta", label, i)
				}
				if ev.UintVal >= uint64(len(m.choiceWeights)) || m.choiceWeights[ev.UintVal] == 0 {
					r.Fatalf("%s: EvChoice[%d]=%d out of positive-weight domain", label, i, ev.UintVal)
				}
			}
		case ir.EvBytes:
			if m.kind != metaNone {
				mn, mx, ok := seqLengthBounds(m, metaBytes)
				if !ok {
					r.Fatalf("%s: EvBytes[%d] invalid BytesMeta", label, i)
				}
				if len(ev.BytesVal) < mn || len(ev.BytesVal) > mx {
					r.Fatalf("%s: EvBytes[%d] len=%d out of metadata bounds [%d, %d]", label, i, len(ev.BytesVal), mn, mx)
				}
				if m.byteAlpha != nil {
					if m.byteAlpha.Len() == 0 {
						r.Fatalf("%s: EvBytes[%d] empty ByteAlphabet", label, i)
					}
					for _, ch := range ev.BytesVal {
						if !m.byteAlpha.Contains(ch) {
							r.Fatalf("%s: EvBytes[%d] byte 0x%02x outside ByteAlphabet", label, i, ch)
						}
					}
				}
			}
		case ir.EvRunes:
			if !utf8.ValidString(ev.StrVal) {
				r.Fatalf("%s: EvRunes[%d] invalid UTF-8 string", label, i)
			}
			if m.kind != metaNone {
				mn, mx, ok := seqLengthBounds(m, metaRunes)
				if !ok {
					r.Fatalf("%s: EvRunes[%d] invalid RunesMeta", label, i)
				}
				rc := utf8.RuneCountInString(ev.StrVal)
				if rc < mn || rc > mx {
					r.Fatalf("%s: EvRunes[%d] rune count %d out of metadata bounds [%d, %d]", label, i, rc, mn, mx)
				}
				if m.runeAlpha != nil && m.runeAlpha.Len() == 0 {
					r.Fatalf("%s: EvRunes[%d] empty RuneAlphabet", label, i)
				}
				alpha := runeMetaAlpha(m)
				for _, rn := range ev.StrVal {
					if !alpha.Contains(rn) {
						r.Fatalf("%s: EvRunes[%d] rune %U outside RuneAlphabet", label, i, rn)
					}
				}
			}
		default:
			r.Fatalf("%s: unknown EventKind %d at %d", label, ev.Kind, i)
		}
	}

	nodes, balanced := ir.BuildSpanTree(t.Events)
	if !balanced {
		r.Fatalf("%s: unbalanced PopSpan in span tree", label)
	}
	for idx := 1; idx < len(nodes); idx++ {
		nd := nodes[idx]
		if nd.Open {
			continue
		}
		switch nd.Kind {
		case ir.SpanCollection:
			bodyStart := nd.Start + 1
			bodyEnd := nd.End - 1
			if bodyStart < bodyEnd && t.Events[bodyStart].Kind == ir.EvInt {
				gotLen := t.Events[bodyStart].IntVal
				wantLen := int64(len(nd.Children))
				if gotLen != wantLen {
					r.Fatalf("%s: closed SpanCollection at %d length header %d != direct child count %d",
						label, nd.Start, gotLen, wantLen)
				}
			}
		case ir.SpanSubslice:
			minL, maxL, subN, ok := t.Meta[nd.Start].SubsliceBounds()
			if !ok {
				continue
			}
			if len(nd.Children) != 0 {
				r.Fatalf("%s: closed SpanSubslice at %d contains %d nested child spans", label, nd.Start, len(nd.Children))
			}
			bodyStart := nd.Start + 1
			bodyEnd := nd.End - 1
			pos := bodyStart
			k := minL
			if minL < maxL {
				if pos >= bodyEnd || t.Events[pos].Kind != ir.EvInt {
					r.Fatalf("%s: closed variable SpanSubslice at %d missing EvInt length header", label, nd.Start)
				}
				kv := t.Events[pos].IntVal
				if kv < int64(minL) || kv > int64(maxL) {
					r.Fatalf("%s: closed SpanSubslice at %d length %d outside [%d, %d]", label, nd.Start, kv, minL, maxL)
				}
				k = int(kv)
				pos++
			}
			rem := k
			for srcIdx := 0; srcIdx < subN && rem > 0; srcIdx++ {
				avail := subN - srcIdx
				if avail == rem {
					rem = 0
					break
				}
				if pos >= bodyEnd {
					r.Fatalf("%s: closed SpanSubslice at %d truncated missing skip-coin (rem=%d avail=%d)",
						label, nd.Start, rem, avail)
				}
				if t.Events[pos].Kind != ir.EvBool {
					r.Fatalf("%s: closed SpanSubslice at %d non-Bool coin %v at %d",
						label, nd.Start, t.Events[pos].Kind, pos)
				}
				take := !t.Events[pos].BoolVal
				pos++
				if take {
					rem--
				}
			}
			if pos != bodyEnd {
				r.Fatalf("%s: closed SpanSubslice at %d has %d trailing extra events after Knuth-S termination",
					label, nd.Start, bodyEnd-pos)
			}
		case ir.SpanPermSlice:
			minL, maxL, permN, ok := t.Meta[nd.Start].PermSliceBounds()
			if !ok {
				continue
			}
			if len(nd.Children) != 0 {
				r.Fatalf("%s: closed SpanPermSlice at %d contains %d nested child spans", label, nd.Start, len(nd.Children))
			}
			bodyStart := nd.Start + 1
			bodyEnd := nd.End - 1
			pos := bodyStart
			k := minL
			if minL < maxL {
				if pos >= bodyEnd || t.Events[pos].Kind != ir.EvInt {
					r.Fatalf("%s: closed variable SpanPermSlice at %d missing EvInt length header", label, nd.Start)
				}
				kv := t.Events[pos].IntVal
				if kv < int64(minL) || kv > int64(maxL) {
					r.Fatalf("%s: closed SpanPermSlice at %d length %d outside [%d, %d]", label, nd.Start, kv, minL, maxL)
				}
				k = int(kv)
				pos++
			}
			wantDigits := min(k, max(0, permN-1))
			for dIdx := range wantDigits {
				if pos >= bodyEnd {
					r.Fatalf("%s: closed SpanPermSlice at %d truncated missing Lehmer digit %d/%d",
						label, nd.Start, dIdx, wantDigits)
				}
				if t.Events[pos].Kind != ir.EvInt {
					r.Fatalf("%s: closed SpanPermSlice at %d non-Int Lehmer digit %v at %d",
						label, nd.Start, t.Events[pos].Kind, pos)
				}
				maxD := int64(permN - 1 - dIdx)
				dv := t.Events[pos].IntVal
				if dv < 0 || dv > maxD {
					r.Fatalf("%s: closed SpanPermSlice at %d Lehmer digit[%d]=%d outside [0, %d]",
						label, nd.Start, dIdx, dv, maxD)
				}
				pos++
			}
			if pos != bodyEnd {
				r.Fatalf("%s: closed SpanPermSlice at %d has %d trailing extra events after %d Lehmer digits",
					label, nd.Start, bodyEnd-pos, wantDigits)
			}
		}
	}
}

// --- Fault-Injection Self-Tests ---

func TestShrinkHarnessAuditorDetectsInjectedFaults(t *testing.T) {
	mustPass := func(name string, fn func(r shrinkFailReporter)) {
		t.Helper()
		if failed, msg := runShrinkAuditCapture(fn); failed {
			t.Fatalf("%s: expected clean audit pass, got failure: %s", name, msg)
		}
	}
	mustDetect := func(name, wantSubstr string, fn func(r shrinkFailReporter)) {
		t.Helper()
		failed, msg := runShrinkAuditCapture(fn)
		if !failed {
			t.Fatalf("%s: expected auditor to detect fault (%q), but it passed", name, wantSubstr)
		}
		if !strings.Contains(msg, wantSubstr) {
			t.Fatalf("%s: auditor failed with %q, want substring %q", name, msg, wantSubstr)
		}
	}

	baseSeed := Tape{
		Events: []ir.Event{ir.IntEvent(10)},
		Meta:   []EventMeta{IntMeta(0, 20, 0)},
	}
	acceptGe5 := func(cand Tape) EvalResult {
		if cand.Events[0].IntVal >= 5 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	}

	// 0. Positive baseline controls (normal run, discard-taint tightening, and memoized cache promotion).
	mustPass("valid_prod_shrink", func(r shrinkFailReporter) {
		res := auditShrink(r, prodShrinkHooks(), baseSeed, Config{Budget: 20}, shrinkAuditOpts{}, acceptGe5)
		if res.Best.Events[0].IntVal != 5 {
			t.Fatalf("valid_prod_shrink got %d, want 5", res.Best.Events[0].IntVal)
		}
	})
	mustPass("valid_discard_tightening", func(r shrinkFailReporter) {
		res := auditShrink(r, prodShrinkHooks(), baseSeed, Config{
			Budget:              20,
			InitialDiscarded:    true,
			InitialDiscardTaint: "filter@a.go:12",
		}, shrinkAuditOpts{}, func(cand Tape) EvalResult {
			v := cand.Events[0].IntVal
			if v >= 8 {
				return EvalResult{Accepted: true, Recorded: cand, Discarded: true, DiscardTaint: "filter@a.go:12"}
			}
			if v == 5 {
				return EvalResult{Accepted: true, Recorded: cand, Discarded: false}
			}
			return EvalResult{}
		})
		if res.Discarded || res.DiscardTaint != "" || res.Best.Events[0].IntVal != 5 {
			t.Fatalf("valid_discard_tightening = (%v, %q, %d), want (false, \"\", 5)",
				res.Discarded, res.DiscardTaint, res.Best.Events[0].IntVal)
		}
	})
	mustPass("valid_memoized_cache_promotion", func(r shrinkFailReporter) {
		seed, calls57, eval := buildMemoPromotionFixture(4, false, nil)
		res := auditShrink(r, prodShrinkHooks(), seed, Config{Budget: 40}, shrinkAuditOpts{nonCausalOrStateful: true}, eval)
		if *calls57 != 1 || res.Best.Events[0].IntVal != 1 || res.Best.Events[1].IntVal != 7 {
			t.Fatalf("valid_memoized_cache_promotion = (calls=%d, %d, %d), want (1, 1, 7)",
				*calls57, res.Best.Events[0].IntVal, res.Best.Events[1].IntVal)
		}
	})
	mustPass("valid_recursive_lifting_equal_complexity", func(r shrinkFailReporter) {
		eqSeed := Tape{
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanRecursive, "eq"),
				ir.IntEvent(1),
				ir.PushSpanEvent(ir.SpanRecursive, "eq"),
				ir.IntEvent(5),
				ir.PopSpanEvent(),
				ir.PopSpanEvent(),
			},
			Meta: []EventMeta{RecursiveMeta(0x7), IntMeta(0, 10, 0), RecursiveMeta(0x7), IntMeta(0, 10, 0), {}, {}},
		}
		res := auditShrink(r, prodShrinkHooks(), eqSeed, Config{Budget: 20}, shrinkAuditOpts{nonCausalOrStateful: true}, func(cand Tape) EvalResult {
			if len(cand.Events) == 3 && cand.Events[0].Kind == ir.EvPushSpan && cand.Events[1].IntVal == 5 {
				return EvalResult{
					Accepted: true,
					Recorded: Tape{
						Events: []ir.Event{
							ir.PushSpanEvent(ir.SpanRecursive, "eq"),
							ir.IntEvent(5),
							ir.IntEvent(0),
							ir.IntEvent(0),
							ir.PopSpanEvent(),
						},
						Meta: []EventMeta{RecursiveMeta(0x7), IntMeta(0, 10, 0), IntMeta(0, 10, 0), IntMeta(0, 10, 0), {}},
					},
				}
			}
			return EvalResult{}
		})
		if len(res.Best.Events) != 5 || res.Best.Events[1].IntVal != 5 {
			t.Fatalf("valid_recursive_lifting_equal_complexity got %+v", res.Best.Events)
		}
	})

	// 1. Metadata misalignment (initial seed, half-nil 0-length tapes, proposed candidate, committed incumbent, final minimized tape, and opt-out mode).
	mustDetect("half_nil_empty_initial_events", "initial seed: half-nil empty tape metadata", func(r shrinkFailReporter) {
		auditShrink(r, prodShrinkHooks(), Tape{Events: []ir.Event{}}, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("half_nil_empty_initial_meta", "initial seed: half-nil empty tape metadata", func(r shrinkFailReporter) {
		auditShrink(r, prodShrinkHooks(), Tape{Meta: []EventMeta{}}, Config{Budget: 5}, shrinkAuditOpts{allowMalformedSeed: true}, acceptGe5)
	})
	mustDetect("half_nil_empty_proposed_candidate", "proposed candidate: half-nil empty tape metadata", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, _ func(shrinkTransition)) Result {
				_ = eval(Tape{Events: []ir.Event{}})
				return Result{Best: initial, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("half_nil_empty_committed_incumbent", "committed incumbent: half-nil empty tape metadata", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, _ func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				badNext := Tape{Meta: []EventMeta{}}
				onCommit(shrinkTransition{prev: initial, cand: badNext, next: badNext})
				return Result{Best: badNext}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{allowMalformedRecorded: true}, acceptGe5)
	})
	mustDetect("misaligned_initial_seed", "initial seed: metadata length 0 != events length 1", func(r shrinkFailReporter) {
		auditShrink(r, prodShrinkHooks(), Tape{Events: []ir.Event{ir.IntEvent(10)}}, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("misaligned_proposed_candidate", "proposed candidate: metadata length 0 != events length 1", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, _ func(shrinkTransition)) Result {
				_ = eval(Tape{Events: []ir.Event{ir.IntEvent(5)}})
				return Result{Best: initial, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("misaligned_proposed_candidate_malformed_seed_opt", "proposed candidate: metadata length 0 != events length 1", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, _ func(shrinkTransition)) Result {
				_ = eval(Tape{Events: []ir.Event{ir.IntEvent(5)}})
				return Result{Best: initial, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{allowMalformedSeed: true}, acceptGe5)
	})
	mustDetect("misaligned_committed_incumbent", "committed incumbent: metadata length 0 != events length 1", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, _ func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				badNext := Tape{Events: []ir.Event{ir.IntEvent(5)}}
				onCommit(shrinkTransition{prev: initial, cand: badNext, next: badNext})
				return Result{Best: badNext}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{allowMalformedRecorded: true}, acceptGe5)
	})
	mustDetect("misaligned_final_best", "final minimized tape: metadata length 0 != events length 1", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, _ func(Tape) EvalResult, _ func(shrinkTransition)) Result {
				return Result{Best: Tape{Events: initial.Events}, Trials: 0}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{allowMalformedSeed: true, nonCausalOrStateful: true}, acceptGe5)
	})
	mustDetect("domain_malformed_initial_seed", "initial seed: EvInt[0]=99 out of metadata bounds [0, 20]", func(r shrinkFailReporter) {
		auditShrink(r, prodShrinkHooks(), Tape{
			Events: []ir.Event{ir.IntEvent(99)},
			Meta:   []EventMeta{IntMeta(0, 20, 0)},
		}, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("domain_malformed_committed_incumbent", "committed incumbent: EvInt[0]=99 out of metadata bounds [0, 20]", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				cand5 := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand5)
				badNext := Tape{Events: []ir.Event{ir.IntEvent(99)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				onCommit(shrinkTransition{prev: initial, cand: cand5, next: badNext, diverged: true})
				return Result{Best: badNext, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("domain_malformed_committed_proposal", "committed proposal: EvInt[0]=99 out of metadata bounds [0, 20]", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				cand5 := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand5)
				badCand := Tape{Events: []ir.Event{ir.IntEvent(99)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				onCommit(shrinkTransition{prev: initial, cand: badCand, next: cand5, diverged: true})
				return Result{Best: cand5, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("misaligned_committed_proposal", "committed proposal: metadata length 0 != events length 1", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, _ func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				cand5 := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				badCand := Tape{Events: []ir.Event{ir.IntEvent(5)}}
				onCommit(shrinkTransition{prev: initial, cand: badCand, next: cand5})
				return Result{Best: cand5}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{allowMalformedRecorded: true}, acceptGe5)
	})
	mustDetect("domain_malformed_final_best", "final minimized tape: EvInt[0]=10 out of metadata bounds [0, 5]", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, _ func(Tape) EvalResult, _ func(shrinkTransition)) Result {
				return Result{
					Best: Tape{
						Events: initial.Clone().Events,
						Meta:   []EventMeta{IntMeta(0, 5, 0)},
					},
					Trials: 0,
				}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{nonCausalOrStateful: true}, acceptGe5)
	})

	// 2. Out-of-bounds primitive proposals & corrupted metadata kinds across all Choice-IR primitives.
	loF32, hiF32, _ := ir.Float32RangeBounds(1.0, 10.0, 0)
	loF64, hiF64, _ := ir.Float64RangeBounds(1.0, 10.0, 0)
	abBytes := ir.ByteRangeAlphabet('a', 'b')
	abRunes := ir.CustomRuneAlphabet("ab")
	var emptyBytes ir.ByteAlphabet
	var emptyRunes ir.RuneAlphabet

	badTapeCases := []struct {
		name       string
		tape       Tape
		wantSubstr string
	}{
		{
			name:       "push_illegal_spankind",
			tape:       Tape{Events: []ir.Event{{Kind: ir.EvPushSpan, SpanKind: ir.SpanRoot}}, Meta: []EventMeta{{}}},
			wantSubstr: "illegal SpanKind",
		},
		{
			name:       "push_invalid_utf8_tag",
			tape:       Tape{Events: []ir.Event{{Kind: ir.EvPushSpan, SpanKind: ir.SpanDraw, Tag: "\xff"}, ir.PopSpanEvent()}, Meta: []EventMeta{{}, {}}},
			wantSubstr: "invalid UTF-8 tag",
		},
		{
			name:       "push_recursive_wrong_meta",
			tape:       Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanRecursive, "R"), ir.PopSpanEvent()}, Meta: []EventMeta{IntMeta(0, 1, 0), {}}},
			wantSubstr: "SpanRecursive[0] unexpected metadata kind",
		},
		{
			name:       "push_collection_wrong_meta",
			tape:       Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanCollection, ""), ir.PopSpanEvent()}, Meta: []EventMeta{IntMeta(0, 1, 0), {}}},
			wantSubstr: "SpanCollection[0] unexpected metadata kind",
		},
		{
			name:       "push_draw_collection_meta",
			tape:       Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "x"), ir.PopSpanEvent()}, Meta: []EventMeta{CollectionMeta(true), {}}},
			wantSubstr: "unexpected metadata kind",
		},
		{
			name:       "push_subslice_invalid_bounds",
			tape:       Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()}, Meta: []EventMeta{SubsliceMeta(0, 0, 0), {}}},
			wantSubstr: "invalid SubsliceMeta bounds",
		},
		{
			name:       "push_draw_unexpected_meta",
			tape:       Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanDraw, "x"), ir.PopSpanEvent()}, Meta: []EventMeta{RecursiveMeta(1), {}}},
			wantSubstr: "unexpected metadata kind",
		},
		{
			name:       "bool_unexpected_meta",
			tape:       Tape{Events: []ir.Event{ir.BoolEvent(false)}, Meta: []EventMeta{IntMeta(0, 1, 0)}},
			wantSubstr: "unexpected metadata kind",
		},
		{
			name:       "int_invalid_meta",
			tape:       Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(10, 2, 5)}},
			wantSubstr: "invalid IntMeta",
		},
		{
			name:       "int_below_min",
			tape:       Tape{Events: []ir.Event{ir.IntEvent(4)}, Meta: []EventMeta{IntMeta(5, 10, 5)}},
			wantSubstr: "out of metadata bounds [5, 10]",
		},
		{
			name:       "int_above_max",
			tape:       Tape{Events: []ir.Event{ir.IntEvent(11)}, Meta: []EventMeta{IntMeta(5, 10, 5)}},
			wantSubstr: "out of metadata bounds [5, 10]",
		},
		{
			name:       "uint_invalid_meta",
			tape:       Tape{Events: []ir.Event{ir.UintEvent(5)}, Meta: []EventMeta{UintMeta(10, 2, 5)}},
			wantSubstr: "invalid UintMeta",
		},
		{
			name:       "uint_below_min",
			tape:       Tape{Events: []ir.Event{ir.UintEvent(4)}, Meta: []EventMeta{UintMeta(5, 10, 5)}},
			wantSubstr: "out of metadata bounds [5, 10]",
		},
		{
			name:       "uint_above_max",
			tape:       Tape{Events: []ir.Event{ir.UintEvent(11)}, Meta: []EventMeta{UintMeta(5, 10, 5)}},
			wantSubstr: "out of metadata bounds [5, 10]",
		},
		{
			name:       "f32_noncanonical_nan",
			tape:       Tape{Events: []ir.Event{{Kind: ir.EvFloat32, UintVal: 0x7fc00001}}, Meta: []EventMeta{{}}},
			wantSubstr: "EvFloat32[0]=0x7fc00001 non-canonical IEEE-754 bits",
		},
		{
			name:       "f32_high_word_dirty",
			tape:       Tape{Events: []ir.Event{{Kind: ir.EvFloat32, UintVal: uint64(1) << 32}}, Meta: []EventMeta{{}}},
			wantSubstr: "non-canonical IEEE-754 bits",
		},
		{
			name:       "f32_invalid_meta",
			tape:       Tape{Events: []ir.Event{ir.Float32Event(2.0)}, Meta: []EventMeta{FloatMeta(0, 10, 5)}},
			wantSubstr: "EvFloat32[0] invalid FloatMeta",
		},
		{
			name:       "f32_below_min_rank",
			tape:       Tape{Events: []ir.Event{ir.Float32Event(0.5)}, Meta: []EventMeta{FloatMeta(0, loF32, hiF32)}},
			wantSubstr: "EvFloat32[0] out of metadata rank bounds",
		},
		{
			name:       "f32_above_max_rank",
			tape:       Tape{Events: []ir.Event{ir.Float32Event(20.0)}, Meta: []EventMeta{FloatMeta(0, loF32, hiF32)}},
			wantSubstr: "EvFloat32[0] out of metadata rank bounds",
		},
		{
			name:       "f32_disallowed_nan",
			tape:       Tape{Events: []ir.Event{ir.Float32Event(float32(math.NaN()))}, Meta: []EventMeta{FloatMeta(0, loF32, hiF32)}},
			wantSubstr: "EvFloat32[0] out of metadata rank bounds",
		},
		{
			name:       "f64_noncanonical_nan",
			tape:       Tape{Events: []ir.Event{{Kind: ir.EvFloat64, UintVal: 0x7ff8000000000001}}, Meta: []EventMeta{{}}},
			wantSubstr: "EvFloat64[0]=0x7ff8000000000001 non-canonical IEEE-754 bits",
		},
		{
			name:       "f64_invalid_meta",
			tape:       Tape{Events: []ir.Event{ir.Float64Event(2.0)}, Meta: []EventMeta{FloatMeta(0, 10, 5)}},
			wantSubstr: "EvFloat64[0] invalid FloatMeta",
		},
		{
			name:       "f64_below_min_rank",
			tape:       Tape{Events: []ir.Event{ir.Float64Event(0.5)}, Meta: []EventMeta{FloatMeta(0, loF64, hiF64)}},
			wantSubstr: "EvFloat64[0] out of metadata rank bounds",
		},
		{
			name:       "f64_above_max_rank",
			tape:       Tape{Events: []ir.Event{ir.Float64Event(20.0)}, Meta: []EventMeta{FloatMeta(0, loF64, hiF64)}},
			wantSubstr: "EvFloat64[0] out of metadata rank bounds",
		},
		{
			name:       "f64_disallowed_nan",
			tape:       Tape{Events: []ir.Event{ir.Float64Event(math.NaN())}, Meta: []EventMeta{FloatMeta(0, loF64, hiF64)}},
			wantSubstr: "EvFloat64[0] out of metadata rank bounds",
		},
		{
			name:       "choice_invalid_meta",
			tape:       Tape{Events: []ir.Event{ir.ChoiceEvent(0)}, Meta: []EventMeta{ChoiceMeta(nil)}},
			wantSubstr: "EvChoice[0] invalid ChoiceMeta",
		},
		{
			name:       "choice_out_of_range",
			tape:       Tape{Events: []ir.Event{ir.ChoiceEvent(2)}, Meta: []EventMeta{ChoiceMeta([]uint32{1, 1})}},
			wantSubstr: "EvChoice[0]=2 out of positive-weight domain",
		},
		{
			name:       "choice_zero_weight_arm",
			tape:       Tape{Events: []ir.Event{ir.ChoiceEvent(0)}, Meta: []EventMeta{ChoiceMeta([]uint32{0, 1})}},
			wantSubstr: "EvChoice[0]=0 out of positive-weight domain",
		},
		{
			name:       "bytes_invalid_meta",
			tape:       Tape{Events: []ir.Event{ir.BytesEvent([]byte("a"))}, Meta: []EventMeta{BytesMeta(4, 2, &abBytes)}},
			wantSubstr: "EvBytes[0] invalid BytesMeta",
		},
		{
			name:       "bytes_short_len",
			tape:       Tape{Events: []ir.Event{ir.BytesEvent([]byte("a"))}, Meta: []EventMeta{BytesMeta(2, 4, &abBytes)}},
			wantSubstr: "EvBytes[0] len=1 out of metadata bounds [2, 4]",
		},
		{
			name:       "bytes_long_len",
			tape:       Tape{Events: []ir.Event{ir.BytesEvent([]byte("aaaaa"))}, Meta: []EventMeta{BytesMeta(2, 4, &abBytes)}},
			wantSubstr: "EvBytes[0] len=5 out of metadata bounds [2, 4]",
		},
		{
			name:       "bytes_empty_alphabet",
			tape:       Tape{Events: []ir.Event{ir.BytesEvent([]byte("a"))}, Meta: []EventMeta{BytesMeta(1, 2, &emptyBytes)}},
			wantSubstr: "EvBytes[0] empty ByteAlphabet",
		},
		{
			name:       "bytes_out_of_alphabet",
			tape:       Tape{Events: []ir.Event{ir.BytesEvent([]byte("az"))}, Meta: []EventMeta{BytesMeta(1, 4, &abBytes)}},
			wantSubstr: "byte 0x7a outside ByteAlphabet",
		},
		{
			name:       "runes_invalid_utf8",
			tape:       Tape{Events: []ir.Event{{Kind: ir.EvRunes, StrVal: "\xff"}}, Meta: []EventMeta{{}}},
			wantSubstr: "EvRunes[0] invalid UTF-8 string",
		},
		{
			name:       "runes_invalid_meta",
			tape:       Tape{Events: []ir.Event{ir.RunesEvent("a")}, Meta: []EventMeta{RunesMeta(4, 2, &abRunes)}},
			wantSubstr: "EvRunes[0] invalid RunesMeta",
		},
		{
			name:       "runes_short_len",
			tape:       Tape{Events: []ir.Event{ir.RunesEvent("a")}, Meta: []EventMeta{RunesMeta(2, 4, &abRunes)}},
			wantSubstr: "EvRunes[0] rune count 1 out of metadata bounds [2, 4]",
		},
		{
			name:       "runes_long_len",
			tape:       Tape{Events: []ir.Event{ir.RunesEvent("aaaaa")}, Meta: []EventMeta{RunesMeta(2, 4, &abRunes)}},
			wantSubstr: "EvRunes[0] rune count 5 out of metadata bounds [2, 4]",
		},
		{
			name:       "runes_empty_alphabet",
			tape:       Tape{Events: []ir.Event{ir.RunesEvent("a")}, Meta: []EventMeta{RunesMeta(1, 2, &emptyRunes)}},
			wantSubstr: "EvRunes[0] empty RuneAlphabet",
		},
		{
			name:       "runes_out_of_alphabet",
			tape:       Tape{Events: []ir.Event{ir.RunesEvent("az")}, Meta: []EventMeta{RunesMeta(1, 4, &abRunes)}},
			wantSubstr: "rune U+007A outside RuneAlphabet",
		},
		{
			name:       "unknown_event_kind",
			tape:       Tape{Events: []ir.Event{{Kind: ir.EventKind(99)}}, Meta: []EventMeta{{}}},
			wantSubstr: "unknown EventKind 99 at 0",
		},
		// 3. Unbalanced PopSpan.
		{
			name:       "unbalanced_popspan",
			tape:       Tape{Events: []ir.Event{ir.PopSpanEvent()}, Meta: []EventMeta{{}}},
			wantSubstr: "unbalanced PopSpan in span tree",
		},
		// 4. Desynced closed SpanCollection length header.
		{
			name: "desynced_closed_collection_len_high",
			tape: Tape{
				Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanCollection, ""),
					ir.IntEvent(2),
					ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.PopSpanEvent(),
					ir.PopSpanEvent(),
				},
				Meta: []EventMeta{{}, IntMeta(0, 5, 0), {}, IntMeta(0, 5, 0), {}, {}},
			},
			wantSubstr: "closed SpanCollection at 0 length header 2 != direct child count 1",
		},
		{
			name: "desynced_closed_collection_len_low",
			tape: Tape{
				Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanCollection, ""),
					ir.IntEvent(0),
					ir.PushSpanEvent(ir.SpanElement, ""), ir.IntEvent(1), ir.PopSpanEvent(),
					ir.PopSpanEvent(),
				},
				Meta: []EventMeta{{}, IntMeta(0, 5, 0), {}, IntMeta(0, 5, 0), {}, {}},
			},
			wantSubstr: "closed SpanCollection at 0 length header 0 != direct child count 1",
		},
		// 5. Non-canonical closed SpanSubslice Knuth Algorithm S coin framing.
		{
			name: "subslice_nested_child_span",
			tape: Tape{
				Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanSubslice, ""),
					ir.PushSpanEvent(ir.SpanDraw, "x"), ir.PopSpanEvent(),
					ir.PopSpanEvent(),
				},
				Meta: []EventMeta{SubsliceMeta(2, 0, 0), {}, {}, {}},
			},
			wantSubstr: "contains 1 nested child spans",
		},
		{
			name: "subslice_missing_var_len_header",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.BoolEvent(false), ir.PopSpanEvent()},
				Meta:   []EventMeta{SubsliceMeta(3, 0, 2), {}, {}},
			},
			wantSubstr: "missing EvInt length header",
		},
		{
			name: "subslice_len_header_out_of_bounds",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(3), ir.PopSpanEvent()},
				Meta:   []EventMeta{SubsliceMeta(4, 1, 2), IntMeta(1, 4, 1), {}},
			},
			wantSubstr: "length 3 outside [1, 2]",
		},
		{
			name: "subslice_spurious_fixed_len_header",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.IntEvent(1), ir.BoolEvent(false), ir.PopSpanEvent()},
				Meta:   []EventMeta{SubsliceMeta(3, 1, 1), IntMeta(1, 1, 1), {}, {}},
			},
			wantSubstr: "non-Bool coin Int at 1",
		},
		{
			name: "subslice_missing_skip_coin",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanSubslice, ""), ir.PopSpanEvent()},
				Meta:   []EventMeta{SubsliceMeta(3, 1, 1), {}},
			},
			wantSubstr: "truncated missing skip-coin",
		},
		{
			name: "subslice_trailing_coin_after_rem_zero",
			tape: Tape{
				Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanSubslice, ""),
					ir.BoolEvent(false), // take 0 -> rem=0, Knuth-S terminates!
					ir.BoolEvent(true),  // illegal trailing coin after rem==0!
					ir.PopSpanEvent(),
				},
				Meta: []EventMeta{SubsliceMeta(3, 1, 1), {}, {}, {}},
			},
			wantSubstr: "1 trailing extra events after Knuth-S termination",
		},
		{
			name: "subslice_trailing_coin_after_avail_eq_rem",
			tape: Tape{
				Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanSubslice, ""),
					ir.BoolEvent(true),  // skip 0 -> avail=2 == rem=2, Knuth-S MUST stop here!
					ir.BoolEvent(false), // illegal trailing coin when avail==rem!
					ir.PopSpanEvent(),
				},
				Meta: []EventMeta{SubsliceMeta(3, 2, 2), {}, {}, {}},
			},
			wantSubstr: "1 trailing extra events after Knuth-S termination",
		},
		// 5B. Non-canonical closed SpanPermSlice partial-Lehmer framing and metadata faults.
		{
			name:       "push_permslice_invalid_bounds",
			tape:       Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.PopSpanEvent()}, Meta: []EventMeta{PermSliceMeta(0, 0, 0), {}}},
			wantSubstr: "SpanPermSlice[0] invalid PermSliceMeta bounds",
		},
		{
			name:       "push_permslice_unexpected_meta",
			tape:       Tape{Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.PopSpanEvent()}, Meta: []EventMeta{SubsliceMeta(3, 1, 2), {}}},
			wantSubstr: "SpanPermSlice[0] unexpected metadata kind",
		},
		{
			name: "permslice_nested_child_span",
			tape: Tape{
				Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanPermSlice, ""),
					ir.PushSpanEvent(ir.SpanDraw, "x"), ir.PopSpanEvent(),
					ir.PopSpanEvent(),
				},
				Meta: []EventMeta{PermSliceMeta(2, 0, 0), {}, {}, {}},
			},
			wantSubstr: "closed SpanPermSlice at 0 contains 1 nested child spans",
		},
		{
			name: "permslice_missing_var_len_header",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.PopSpanEvent()},
				Meta:   []EventMeta{PermSliceMeta(3, 0, 2), {}},
			},
			wantSubstr: "closed variable SpanPermSlice at 0 missing EvInt length header",
		},
		{
			name: "permslice_len_header_out_of_bounds",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(3), ir.IntEvent(0), ir.IntEvent(0), ir.PopSpanEvent()},
				Meta:   []EventMeta{PermSliceMeta(4, 1, 2), IntMeta(0, 4, 0), {}, {}, {}},
			},
			wantSubstr: "closed SpanPermSlice at 0 length 3 outside [1, 2]",
		},
		{
			name: "permslice_unexpected_fixed_zero_len_header",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(0), ir.PopSpanEvent()},
				Meta:   []EventMeta{PermSliceMeta(3, 0, 0), IntMeta(0, 0, 0), {}},
			},
			wantSubstr: "closed SpanPermSlice at 0 has 1 trailing extra events after 0 Lehmer digits",
		},
		{
			name: "permslice_missing_lehmer_digit",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(0), ir.PopSpanEvent()},
				Meta:   []EventMeta{PermSliceMeta(4, 2, 2), IntMeta(0, 3, 0), {}},
			},
			wantSubstr: "closed SpanPermSlice at 0 truncated missing Lehmer digit 1/2",
		},
		{
			name: "permslice_non_int_lehmer_digit",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.BoolEvent(false), ir.PopSpanEvent()},
				Meta:   []EventMeta{PermSliceMeta(3, 1, 1), {}, {}},
			},
			wantSubstr: "closed SpanPermSlice at 0 non-Int Lehmer digit Bool at 1",
		},
		{
			name: "permslice_lehmer_digit_above_max",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(0), ir.IntEvent(3), ir.PopSpanEvent()},
				Meta:   []EventMeta{PermSliceMeta(4, 2, 2), IntMeta(0, 3, 0), {}, {}},
			},
			wantSubstr: "closed SpanPermSlice at 0 Lehmer digit[1]=3 outside [0, 2]",
		},
		{
			name: "permslice_lehmer_digit_negative",
			tape: Tape{
				Events: []ir.Event{ir.PushSpanEvent(ir.SpanPermSlice, ""), ir.IntEvent(-1), ir.PopSpanEvent()},
				Meta:   []EventMeta{PermSliceMeta(4, 1, 1), {}, {}},
			},
			wantSubstr: "closed SpanPermSlice at 0 Lehmer digit[0]=-1 outside [0, 3]",
		},
		{
			name: "permslice_trailing_extra_event",
			tape: Tape{
				Events: []ir.Event{
					ir.PushSpanEvent(ir.SpanPermSlice, ""),
					ir.IntEvent(0),
					ir.IntEvent(0),
					ir.IntEvent(0),
					ir.PopSpanEvent(),
				},
				Meta: []EventMeta{PermSliceMeta(3, 3, 3), IntMeta(0, 2, 0), IntMeta(0, 1, 0), IntMeta(0, 0, 0), {}},
			},
			wantSubstr: "closed SpanPermSlice at 0 has 1 trailing extra events after 2 Lehmer digits",
		},
	}

	for _, tc := range badTapeCases {
		// Verify candidate proposal rejects each single-point fault when proposed against a larger valid seed.
		mustDetect("cand_"+tc.name, tc.wantSubstr, func(r shrinkFailReporter) {
			badHooks := shrinkHooks{
				run: func(_ Tape, _ Config, eval func(Tape) EvalResult, _ func(shrinkTransition)) Result {
					_ = eval(tc.tape)
					return Result{Best: tc.tape, Trials: 1}
				},
			}
			validBigSeed := buildExprTape(2, 50, 1, "wrap")
			auditShrink(r, badHooks, validBigSeed, Config{Budget: 5}, shrinkAuditOpts{}, func(Tape) EvalResult { return EvalResult{} })
		})
	}

	// 6. Proposed & committed shrink-order regressions (including SpanRecursive count increase & incumbent desync).
	mustDetect("proposed_equal_regression", "proposed candidate shrink-order regression", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, _ func(shrinkTransition)) Result {
				_ = eval(initial.Clone())
				return Result{Best: initial, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("proposed_worse_regression", "proposed candidate shrink-order regression", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, _ func(shrinkTransition)) Result {
				_ = eval(Tape{Events: []ir.Event{ir.IntEvent(15)}, Meta: []EventMeta{IntMeta(0, 20, 0)}})
				return Result{Best: initial, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("committed_post_replay_regression", "committed shrink-order regression: compareShrinkTapes(next, prev)", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				cand := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand)
				worseNext := Tape{Events: []ir.Event{ir.IntEvent(12)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				onCommit(shrinkTransition{prev: initial, cand: cand, next: worseNext, diverged: true})
				return Result{Best: worseNext, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("committed_recursive_count_increase", "SpanRecursive count increased 0 -> 1", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				cand := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand)
				recNext := Tape{
					Events: []ir.Event{ir.PushSpanEvent(ir.SpanRecursive, "R"), ir.PopSpanEvent()},
					Meta:   []EventMeta{RecursiveMeta(1), {}},
				}
				onCommit(shrinkTransition{prev: initial, cand: cand, next: recNext, diverged: true})
				return Result{Best: recNext, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("recursive_lifting_complexity_expansion", "recursive-lifting regression", func(r shrinkFailReporter) {
		// Seed: outer SpanRecursive("R") + Int(1) + inner SpanRecursive("R") containing absorbed SpanSubslice(5,2,2) (logicalComp=4).
		subEvs, subMeta := EncodeSubsliceSpan("", SubsliceMeta(5, 2, 2), []int{3, 4}, true)
		evs := []ir.Event{ir.PushSpanEvent(ir.SpanRecursive, "R"), ir.IntEvent(1), ir.PushSpanEvent(ir.SpanRecursive, "R")}
		evs = append(evs, subEvs...)
		evs = append(evs, ir.PopSpanEvent(), ir.PopSpanEvent())
		meta := []EventMeta{RecursiveMeta(1), IntMeta(0, 10, 0), RecursiveMeta(1)}
		meta = append(meta, subMeta...)
		meta = append(meta, EventMeta{}, EventMeta{})
		recSeed := Tape{Events: evs, Meta: meta}
		nodes, _ := ir.BuildSpanTree(recSeed.Events)
		liftedCand := ReplaceSpan(recSeed, nodes[1], nodes[2])
		// Strip SubsliceMeta on Recorded while keeping identical Events (recCount 2 -> 1, logicalComp 4 -> 7 > 4).
		expandedNext := liftedCand.Clone()
		expandedNext.Meta[1] = EventMeta{}
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				_ = eval(liftedCand)
				onCommit(shrinkTransition{prev: initial, cand: liftedCand, next: expandedNext, kind: propRecursiveLift})
				return Result{Best: expandedNext, Trials: 1}
			},
		}
		auditShrink(r, badHooks, recSeed, Config{Budget: 5}, shrinkAuditOpts{}, func(Tape) EvalResult { return EvalResult{} })
	})
	mustDetect("recursive_lifting_equal_reccount", "recursive-lifting regression", func(r shrinkFailReporter) {
		// Seed: recCount=2, logicalComp=5, while next has recCount=2 (equal!) and logicalComp=3 < 5
		// so compareShrinkTapes(next, prev) < 0 passes, isolating nextM.recCount >= prevM.recCount!
		recSeed := Tape{
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanRecursive, "R"),
				ir.IntEvent(1),
				ir.IntEvent(2),
				ir.PushSpanEvent(ir.SpanRecursive, "R"),
				ir.IntEvent(3),
				ir.PopSpanEvent(),
				ir.PopSpanEvent(),
			},
			Meta: []EventMeta{RecursiveMeta(1), IntMeta(0, 10, 0), IntMeta(0, 10, 0), RecursiveMeta(1), IntMeta(0, 10, 0), {}, {}},
		}
		nodes, _ := ir.BuildSpanTree(recSeed.Events)
		liftedCand := ReplaceSpan(recSeed, nodes[1], nodes[2])
		sameRecNext := Tape{
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanRecursive, "R"),
				ir.PushSpanEvent(ir.SpanRecursive, "R"),
				ir.IntEvent(0),
				ir.PopSpanEvent(),
				ir.PopSpanEvent(),
			},
			Meta: []EventMeta{RecursiveMeta(1), RecursiveMeta(1), IntMeta(0, 10, 0), {}, {}},
		}
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				_ = eval(liftedCand)
				onCommit(shrinkTransition{prev: initial, cand: liftedCand, next: sameRecNext, kind: propRecursiveLift, diverged: true})
				return Result{Best: sameRecNext, Trials: 1}
			},
		}
		auditShrink(r, badHooks, recSeed, Config{Budget: 5}, shrinkAuditOpts{}, func(Tape) EvalResult { return EvalResult{} })
	})
	mustDetect("cached_promotion_proposal_regression", "committed proposal shrink-order regression", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				// Step 1: evaluate cand7 (< 10) once (say memoized), then commit incumbent 5 (< 7).
				cand7 := Tape{Events: []ir.Event{ir.IntEvent(7)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand7)
				cand5 := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand5)
				onCommit(shrinkTransition{prev: initial, cand: cand5, next: cand5})
				// Step 2: illegally re-propose cached cand7 (>= incumbent 5!) whose diverged Recorded is 2 (< 5).
				rec2 := Tape{Events: []ir.Event{ir.IntEvent(2)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				onCommit(shrinkTransition{prev: cand5, cand: cand7, next: rec2, cached: true, diverged: true})
				return Result{Best: rec2, Trials: 2}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("committed_unevaluated_candidate", "committed unevaluated candidate", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, _ func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				cand5 := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				onCommit(shrinkTransition{prev: initial, cand: cand5, next: cand5, cached: true})
				return Result{Best: cand5, Trials: 0}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("uncached_last_eval_mismatch", "uncached transition candidate", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				cand6 := Tape{Events: []ir.Event{ir.IntEvent(6)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				cand5 := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand6)
				_ = eval(cand5)
				onCommit(shrinkTransition{prev: initial, cand: cand6, next: cand6, cached: false})
				return Result{Best: cand6, Trials: 2}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("transition_diverged_flag_mismatch", "transition diverged flag mismatch", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				cand5 := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand5)
				onCommit(shrinkTransition{prev: initial, cand: cand5, next: cand5, diverged: true})
				return Result{Best: cand5, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("prev_discard_tracking_desync", "incumbent discard tracking desynced", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				cand5 := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand5)
				onCommit(shrinkTransition{prev: initial, cand: cand5, next: cand5, prevDiscarded: true, prevTaint: "phantom"})
				return Result{Best: cand5, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("incumbent_tracking_desync", "incumbent tracking desynced", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(_ Tape, _ Config, _ func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				wrongPrev := Tape{Events: []ir.Event{ir.IntEvent(9)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				next := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				onCommit(shrinkTransition{prev: wrongPrev, cand: next, next: next})
				return Result{Best: next}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})

	// 7. Discard-tainted incumbent regressions (non-discarded -> discarded, taint mismatch, dirty taint, final state mismatch).
	mustDetect("discard_regression_from_clean", "non-discarded incumbent regressed to discarded", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				cand := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand)
				onCommit(shrinkTransition{
					prev:          initial,
					cand:          cand,
					next:          cand,
					prevDiscarded: false,
					nextDiscarded: true,
					nextTaint:     "filter@x.go:1",
				})
				return Result{Best: cand, Trials: 1, Discarded: true, DiscardTaint: "filter@x.go:1"}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("discard_taint_mismatch", "discard taint changed \"taint-a\" -> \"taint-b\"", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				cand := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand)
				onCommit(shrinkTransition{
					prev:          initial,
					cand:          cand,
					next:          cand,
					prevDiscarded: true,
					prevTaint:     "taint-a",
					nextDiscarded: true,
					nextTaint:     "taint-b",
				})
				return Result{Best: cand, Trials: 1, Discarded: true, DiscardTaint: "taint-b"}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{
			Budget:              5,
			InitialDiscarded:    true,
			InitialDiscardTaint: "taint-a",
		}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("non_discarded_nonempty_taint", "non-discarded incumbent carries non-empty taint", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				cand := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand)
				onCommit(shrinkTransition{
					prev:          initial,
					cand:          cand,
					next:          cand,
					nextDiscarded: false,
					nextTaint:     "leaked",
				})
				return Result{Best: cand, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("final_discard_state_mismatch", "final discard state", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, _ func(Tape) EvalResult, _ func(shrinkTransition)) Result {
				return Result{Best: initial, Trials: 0, Discarded: true, DiscardTaint: "stale"}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{nonCausalOrStateful: true}, acceptGe5)
	})

	// 8. Bloated open-prefix divergence (both open child-subset deletion and diverged open length-header reduction).
	openSeed := buildOpenSliceTape(ir.SpanAction, 1, 5, 3, []int64{10, 20}, 0, 50, true)
	mustDetect("bloated_open_subset_deletion", "bloated open-prefix divergence", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				// Delete first SpanAction (4 events < 7 events).
				cand := Tape{
					Events: []ir.Event{
						ir.PushSpanEvent(ir.SpanCollection, ""),
						ir.IntEvent(1),
						ir.PushSpanEvent(ir.SpanAction, ""), ir.IntEvent(20),
					},
					Meta: []EventMeta{{}, IntMeta(1, 5, 1), {}, IntMeta(0, 50, 0)},
				}
				_ = eval(cand)
				// Diverged replay closes SpanCollection with fewer logical events (logicalComp=4 < 6),
				// so compareShrinkTapes(paddedNext, initial) < 0 PASSES, while raw len == 7 == len(initial)!
				paddedNext := Tape{
					Events: []ir.Event{
						ir.PushSpanEvent(ir.SpanCollection, ""),
						ir.IntEvent(1),
						ir.PushSpanEvent(ir.SpanAction, ""),
						ir.PushSpanEvent(ir.SpanDraw, "d"),
						ir.PopSpanEvent(),
						ir.PopSpanEvent(),
						ir.PopSpanEvent(),
					},
					Meta: make([]EventMeta, 7),
				}
				paddedNext.Meta[1] = IntMeta(1, 5, 1)
				onCommit(shrinkTransition{prev: initial, cand: cand, next: paddedNext, kind: propOpenColSubset, diverged: true})
				return Result{Best: paddedNext, Trials: 1}
			},
		}
		auditShrink(r, badHooks, openSeed, Config{Budget: 5}, shrinkAuditOpts{}, func(Tape) EvalResult { return EvalResult{} })
	})
	mustDetect("bloated_open_len_header_divergence", "bloated open-prefix divergence", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				// Reduce open SpanCollection length header 3 -> 2 without deleting existing child spans.
				cand := initial.Clone()
				cand.Events[1].IntVal = 2
				_ = eval(cand)
				// Diverged replay has smaller logicalComp (4 < 6) so compareShrinkTapes < 0, but raw len == 7 == len(initial)!
				paddedNext := Tape{
					Events: []ir.Event{
						ir.PushSpanEvent(ir.SpanCollection, ""),
						ir.IntEvent(1),
						ir.PushSpanEvent(ir.SpanAction, ""),
						ir.PushSpanEvent(ir.SpanDraw, "d"),
						ir.PopSpanEvent(),
						ir.PopSpanEvent(),
						ir.PopSpanEvent(),
					},
					Meta: make([]EventMeta, 7),
				}
				paddedNext.Meta[1] = IntMeta(1, 5, 1)
				onCommit(shrinkTransition{prev: initial, cand: cand, next: paddedNext, kind: propOpenColLen, diverged: true})
				return Result{Best: paddedNext, Trials: 1}
			},
		}
		auditShrink(r, badHooks, openSeed, Config{Budget: 5}, shrinkAuditOpts{}, func(Tape) EvalResult { return EvalResult{} })
	})

	// 9. Duplicate candidate and duplicate realized-tape evaluation.
	mustDetect("duplicate_candidate_eval", "duplicate candidate evaluation", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, _ func(shrinkTransition)) Result {
				cand := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand)
				_ = eval(cand)
				return Result{Best: initial, Trials: 2}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("duplicate_realized_tape_eval", "duplicate realized-tape evaluation", func(r shrinkFailReporter) {
		pairSeed := Tape{
			Events: []ir.Event{ir.IntEvent(10), ir.IntEvent(10)},
			Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 0)},
		}
		realizedTarget := []ir.Event{ir.IntEvent(0), ir.IntEvent(10)}
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, _ func(shrinkTransition)) Result {
				firstCand := Tape{
					Events: []ir.Event{ir.IntEvent(5), ir.IntEvent(10)},
					Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 0)},
				}
				_ = eval(firstCand)
				dupRealizedCand := Tape{
					Events: ir.CloneEvents(realizedTarget),
					Meta:   []EventMeta{IntMeta(0, 20, 0), IntMeta(0, 20, 0)},
				}
				_ = eval(dupRealizedCand)
				return Result{Best: initial, Trials: 2}
			},
		}
		auditShrink(r, badHooks, pairSeed, Config{Budget: 10}, shrinkAuditOpts{}, func(cand Tape) EvalResult {
			if cand.Events[0].IntVal == 5 {
				return EvalResult{Accepted: false, Realized: ir.CloneEvents(realizedTarget)}
			}
			return EvalResult{}
		})
	})

	// 10. Budget overrun & trial-count mismatch & Best-digest mismatch.
	mustDetect("budget_overrun_during_eval", "shrink budget overrun: evaluation #2 exceeds budget 1", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, _ func(shrinkTransition)) Result {
				_ = eval(Tape{Events: []ir.Event{ir.IntEvent(0)}, Meta: []EventMeta{IntMeta(0, 20, 0)}})
				_ = eval(Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}})
				return Result{Best: initial, Trials: 2}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 1}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("trial_count_mismatch", "shrink trial count mismatch: Result.Trials=2 != actual evaluations=1", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, _ func(shrinkTransition)) Result {
				_ = eval(Tape{Events: []ir.Event{ir.IntEvent(0)}, Meta: []EventMeta{IntMeta(0, 20, 0)}})
				return Result{Best: initial, Trials: 2}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("final_best_digest_mismatch", "final Best digest", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(_ Tape, _ Config, _ func(Tape) EvalResult, _ func(shrinkTransition)) Result {
				other := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				return Result{Best: other, Trials: 0}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})

	// 11. Non-deterministic replay result/trial count across repeated identical runs.
	mustDetect("non_deterministic_trials", "non-deterministic shrink run", func(r shrinkFailReporter) {
		runs := 0
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, _ func(shrinkTransition)) Result {
				runs++
				_ = eval(Tape{Events: []ir.Event{ir.IntEvent(0)}, Meta: []EventMeta{IntMeta(0, 20, 0)}})
				if runs == 2 {
					_ = eval(Tape{Events: []ir.Event{ir.IntEvent(1)}, Meta: []EventMeta{IntMeta(0, 20, 0)}})
					return Result{Best: initial, Trials: 2}
				}
				return Result{Best: initial, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, func(Tape) EvalResult { return EvalResult{} })
	})
	mustDetect("non_deterministic_best_digest", "non-deterministic shrink run", func(r shrinkFailReporter) {
		runs := 0
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				runs++
				v := int64(6)
				if runs == 2 {
					v = 5
				}
				cand := Tape{Events: []ir.Event{ir.IntEvent(v)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand)
				if onCommit != nil {
					onCommit(shrinkTransition{prev: initial, cand: cand, next: cand})
				}
				return Result{Best: cand, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("non_deterministic_discarded_flag", "non-deterministic shrink run", func(r shrinkFailReporter) {
		runs := 0
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				runs++
				cand := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand)
				disc := runs == 1
				taint := ""
				if disc {
					taint = "t1"
				}
				if onCommit != nil {
					onCommit(shrinkTransition{
						prev:          initial,
						cand:          cand,
						next:          cand,
						prevDiscarded: true,
						prevTaint:     "t1",
						nextDiscarded: disc,
						nextTaint:     taint,
					})
				}
				return Result{Best: cand, Trials: 1, Discarded: disc, DiscardTaint: taint}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5, InitialDiscarded: true, InitialDiscardTaint: "t1"}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("non_deterministic_discard_taint", "non-deterministic shrink run", func(r shrinkFailReporter) {
		runs := 0
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				runs++
				cand := Tape{Events: []ir.Event{ir.IntEvent(5)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				_ = eval(cand)
				taint := "t1"
				if runs == 2 {
					taint = "t2"
				}
				if onCommit != nil {
					onCommit(shrinkTransition{
						prev:          initial,
						cand:          cand,
						next:          cand,
						prevDiscarded: true,
						prevTaint:     "t1",
						nextDiscarded: true,
						nextTaint:     taint,
					})
				}
				return Result{Best: cand, Trials: 1, Discarded: true, DiscardTaint: taint}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 5, InitialDiscarded: true, InitialDiscardTaint: "t1"}, shrinkAuditOpts{}, acceptGe5)
	})

	// 12. Non-fixpoint early termination (both clean and discard-tainted incumbents stopping below budget).
	mustDetect("non_fixpoint_early_stop", "non-fixpoint early termination", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, _ Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				cur := initial.Events[0].IntVal
				if cur <= 5 {
					return Result{Best: initial, Trials: 0}
				}
				// Shrink by only 1 step per Shrink invocation and stop early at 1 < Budget=10!
				next := Tape{Events: []ir.Event{ir.IntEvent(cur - 1)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				res := eval(next)
				if res.Accepted {
					if onCommit != nil {
						onCommit(shrinkTransition{prev: initial, cand: next, next: next})
					}
					return Result{Best: next, Trials: 1}
				}
				return Result{Best: initial, Trials: 1}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{Budget: 10}, shrinkAuditOpts{}, acceptGe5)
	})
	mustDetect("non_fixpoint_early_stop_discard_tainted", "non-fixpoint early termination", func(r shrinkFailReporter) {
		badHooks := shrinkHooks{
			run: func(initial Tape, cfg Config, eval func(Tape) EvalResult, onCommit func(shrinkTransition)) Result {
				cur := initial.Events[0].IntVal
				if cur <= 5 {
					return Result{Best: initial, Trials: 0, Discarded: cfg.InitialDiscarded, DiscardTaint: cfg.InitialDiscardTaint}
				}
				next := Tape{Events: []ir.Event{ir.IntEvent(cur - 1)}, Meta: []EventMeta{IntMeta(0, 20, 0)}}
				res := eval(next)
				if res.Accepted && (!res.Discarded || (cfg.InitialDiscarded && res.DiscardTaint == cfg.InitialDiscardTaint)) {
					if onCommit != nil {
						onCommit(shrinkTransition{
							prev:          initial,
							cand:          next,
							next:          next,
							prevDiscarded: cfg.InitialDiscarded,
							prevTaint:     cfg.InitialDiscardTaint,
							nextDiscarded: res.Discarded,
							nextTaint:     res.DiscardTaint,
						})
					}
					return Result{Best: next, Trials: 1, Discarded: res.Discarded, DiscardTaint: res.DiscardTaint}
				}
				return Result{Best: initial, Trials: 1, Discarded: cfg.InitialDiscarded, DiscardTaint: cfg.InitialDiscardTaint}
			},
		}
		auditShrink(r, badHooks, baseSeed, Config{
			Budget:              10,
			InitialDiscarded:    true,
			InitialDiscardTaint: "filter@a:1",
		}, shrinkAuditOpts{}, func(cand Tape) EvalResult {
			if cand.Events[0].IntVal >= 5 {
				return EvalResult{Accepted: true, Recorded: cand, Discarded: true, DiscardTaint: "filter@a:1"}
			}
			return EvalResult{}
		})
	})
}
