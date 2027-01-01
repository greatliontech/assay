package shrink

import (
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

func BenchmarkReplayCursorSmall(b *testing.B) {
	events := []ir.Event{
		ir.PushSpanEvent(ir.SpanDraw, "x"),
		ir.IntEvent(42),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanDraw, "y"),
		ir.BoolEvent(true),
		ir.PopSpanEvent(),
	}
	b.ReportAllocs()
	var sink int64
	for b.Loop() {
		c := NewReplayCursor(events)
		c.EnterSpan(ir.SpanDraw, "x")
		sink ^= c.Int(0, 100, 0)
		c.PopSpan()
		c.EnterSpan(ir.SpanDraw, "y")
		if c.Bool() {
			sink ^= 1
		}
		c.PopSpan()
	}
	runtime.KeepAlive(sink)
}

func BenchmarkReplayCursorDeep(b *testing.B) {
	vals := make([]int64, 128)
	for i := range vals {
		vals[i] = int64(i)
	}
	tape := buildSliceTape(0, 128, vals, 0, 200)
	b.ReportAllocs()
	var sink int64
	for b.Loop() {
		c := NewReplayCursor(tape.Events)
		c.EnterSpan(ir.SpanCollection, "")
		n := int(c.Int(0, 128, 0))
		for range n {
			c.EnterSpan(ir.SpanElement, "")
			sink ^= c.Int(0, 200, 0)
			c.PopSpan()
		}
		c.PopSpan()
	}
	runtime.KeepAlive(sink)
}

func BenchmarkReplayCursorResetReuse(b *testing.B) {
	b.Run("Small", func(b *testing.B) {
		events := []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "x"),
			ir.IntEvent(42),
			ir.PopSpanEvent(),
			ir.PushSpanEvent(ir.SpanDraw, "y"),
			ir.BoolEvent(true),
			ir.PopSpanEvent(),
		}
		var c ReplayCursor
		c.Reset(events)
		b.ReportAllocs()
		var sink int64
		for b.Loop() {
			c.Reset(events)
			c.EnterSpan(ir.SpanDraw, "x")
			sink ^= c.Int(0, 100, 0)
			c.PopSpan()
			c.EnterSpan(ir.SpanDraw, "y")
			if c.Bool() {
				sink ^= 1
			}
			c.PopSpan()
		}
		runtime.KeepAlive(sink)
	})
	b.Run("Deep", func(b *testing.B) {
		vals := make([]int64, 128)
		for i := range vals {
			vals[i] = int64(i)
		}
		tape := buildSliceTape(0, 128, vals, 0, 200)
		var c ReplayCursor
		c.Reset(tape.Events)
		b.ReportAllocs()
		var sink int64
		for b.Loop() {
			c.Reset(tape.Events)
			c.EnterSpan(ir.SpanCollection, "")
			n := int(c.Int(0, 128, 0))
			for range n {
				c.EnterSpan(ir.SpanElement, "")
				sink ^= c.Int(0, 200, 0)
				c.PopSpan()
			}
			c.PopSpan()
		}
		runtime.KeepAlive(sink)
	})
}

func benchmarkShrinkCollectionN(b *testing.B, count int) {
	vals := make([]int64, count)
	for i := range vals {
		vals[i] = int64((i % 50) + 1)
	}
	vals[count/4] = 70
	vals[(3*count)/4] = 90
	tape := buildSliceTape(0, count, vals, 0, 100)
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		res := Shrink(tape, Config{Budget: 500}, func(cand Tape) EvalResult {
			r := newRecReplay(cand)
			xs := r.SliceInt(0, count, 0, 100)
			hasA, hasB := false, false
			for _, v := range xs {
				if v >= 13 && !hasA {
					hasA = true
				} else if v >= 7 {
					hasB = true
				}
			}
			if hasA && hasB {
				return EvalResult{Accepted: true, Recorded: r.out}
			}
			return EvalResult{}
		})
		sink ^= res.Trials
	}
	runtime.KeepAlive(sink)
}

func BenchmarkShrinkCollection50(b *testing.B) {
	benchmarkShrinkCollectionN(b, 50)
}

func BenchmarkShrinkCollectionScaling(b *testing.B) {
	for _, n := range []int{10, 50, 200} {
		b.Run(fmt.Sprintf("N=%d", n), func(b *testing.B) {
			benchmarkShrinkCollectionN(b, n)
		})
	}
}

func buildCompositeTargetSeedTape() Tape {
	const recGenID = uintptr(0xCAFE)
	weights := []uint32{1, 2}
	lo64, hi64, _ := ir.Float64RangeBounds(-100, 100, 0)
	byteAlpha := ir.ByteRangeAlphabet('a', 'z')
	runeAlpha := ir.CustomRuneAlphabet("αβγδεζηθ")

	subEv, subMe := EncodeSubsliceSpan("", SubsliceMeta(12, 1, 8), []int{1, 4, 7, 10}, true)
	permEv, permMe := EncodePermSliceSpan("", PermSliceMeta(10, 2, 6), []int{8, 3, 6, 1}, true)

	var evs []ir.Event
	var meta []EventMeta
	emit := func(ev ir.Event, m EventMeta) {
		evs = append(evs, ev)
		meta = append(meta, m)
	}
	emit(ir.PushSpanEvent(ir.SpanCollection, ""), CollectionMeta(false))
	emit(ir.IntEvent(4), IntMeta(1, 8, 1))
	for i := range 4 {
		emit(ir.PushSpanEvent(ir.SpanElement, ""), EventMeta{})
		emit(ir.IntEvent(int64(10*(i+1))), IntMeta(0, 100, 0))
		emit(ir.Float64Event(float64(i)*3.5), FloatMeta(0, lo64, hi64))
		emit(ir.PopSpanEvent(), EventMeta{})
	}
	emit(ir.PopSpanEvent(), EventMeta{})

	evs = append(evs, subEv...)
	meta = append(meta, subMe...)
	evs = append(evs, permEv...)
	meta = append(meta, permMe...)

	emit(ir.PushSpanEvent(ir.SpanRecursive, "expr"), RecursiveMeta(recGenID))
	emit(ir.ChoiceEvent(1), ChoiceMeta(weights))
	emit(ir.PushSpanEvent(ir.SpanBranch, "1"), EventMeta{})
	emit(ir.PushSpanEvent(ir.SpanRecursive, "expr"), RecursiveMeta(recGenID))
	emit(ir.ChoiceEvent(0), ChoiceMeta(weights))
	emit(ir.PushSpanEvent(ir.SpanBranch, "0"), EventMeta{})
	emit(ir.IntEvent(25), IntMeta(0, 100, 0))
	emit(ir.PopSpanEvent(), EventMeta{})
	emit(ir.PopSpanEvent(), EventMeta{})
	emit(ir.PushSpanEvent(ir.SpanRecursive, "expr"), RecursiveMeta(recGenID))
	emit(ir.ChoiceEvent(0), ChoiceMeta(weights))
	emit(ir.PushSpanEvent(ir.SpanBranch, "0"), EventMeta{})
	emit(ir.IntEvent(40), IntMeta(0, 100, 0))
	emit(ir.PopSpanEvent(), EventMeta{})
	emit(ir.PopSpanEvent(), EventMeta{})
	emit(ir.PopSpanEvent(), EventMeta{})
	emit(ir.PopSpanEvent(), EventMeta{})

	emit(ir.BytesEvent([]byte(" targetbytes")), BytesMeta(2, 16, &byteAlpha))
	emit(ir.RunesEvent("αβγδε"), RunesMeta(1, 12, &runeAlpha))
	return Tape{Events: evs, Meta: meta}
}

func scoreCompositeTargetTape(t Tape) (float64, float64) {
	var intSum int64
	var floatSum float64
	for _, ev := range t.Events {
		switch ev.Kind {
		case ir.EvInt:
			intSum += ev.IntVal
		case ir.EvFloat64:
			f := math.Float64frombits(ev.UintVal)
			if !math.IsNaN(f) && !math.IsInf(f, 0) {
				floatSum += f
			}
		case ir.EvBytes:
			intSum += int64(len(ev.BytesVal))
		case ir.EvRunes:
			intSum += int64(len(ev.StrVal))
		}
	}
	return float64(intSum), floatSum - float64(len(t.Events))
}

func BenchmarkTargetMutateAndPropose(b *testing.B) {
	const totalTrials = 100
	seedTape := buildCompositeTargetSeedTape()
	pcg := rand.NewPCG(101, 202)
	rng := rand.New(pcg)
	scores := make(map[string]float64, 2)
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		pcg.Seed(101, 202)
		ts := NewTargetScheduler(TargetConfig{ArchiveK: 4})
		for trial := range totalTrials {
			cand, _, ok := ts.NextCandidate(rng)
			if !ok {
				if trial == 0 {
					cand = seedTape
				} else {
					cand = MutateTape(rng, seedTape)
				}
			}
			s1, s2 := scoreCompositeTargetTape(cand)
			scores["primary"] = s1
			scores["secondary"] = s2
			ts.RecordTrial(rng, trial, totalTrials, cand, scores)
			sink ^= len(cand.Events)
		}
	}
	runtime.KeepAlive(sink)
}

func BenchmarkShrinkSubsliceAndPermSlice(b *testing.B) {
	b.Run("Subslice", func(b *testing.B) {
		ev, me := EncodeSubsliceSpan("", SubsliceMeta(40, 2, 20), []int{3, 7, 11, 15, 19, 24, 29, 35, 38}, true)
		tape := Tape{Events: ev, Meta: me}
		b.ReportAllocs()
		var sink int
		for b.Loop() {
			res := Shrink(tape, Config{Budget: 250}, func(cand Tape) EvalResult {
				r := newRecReplay(cand)
				idxs := r.Subslice(40, 2, 20)
				hasA, hasB := false, false
				for _, idx := range idxs {
					if idx >= 18 {
						hasA = true
					} else if idx >= 9 {
						hasB = true
					}
				}
				if hasA && hasB {
					return EvalResult{Accepted: true, Recorded: r.out}
				}
				return EvalResult{}
			})
			sink ^= res.Trials
		}
		runtime.KeepAlive(sink)
	})
	b.Run("PermSlice", func(b *testing.B) {
		ev, me := EncodePermSliceSpan("", PermSliceMeta(24, 2, 12), []int{21, 14, 19, 8, 17, 5, 12, 3}, true)
		tape := Tape{Events: ev, Meta: me}
		b.ReportAllocs()
		var sink int
		for b.Loop() {
			res := Shrink(tape, Config{Budget: 250}, func(cand Tape) EvalResult {
				r := newRecReplay(cand)
				seq := r.PermSlice(24, 2, 12)
				if len(seq) >= 2 && seq[0] > seq[len(seq)-1] && seq[0] >= 10 {
					return EvalResult{Accepted: true, Recorded: r.out}
				}
				return EvalResult{}
			})
			sink ^= res.Trials
		}
		runtime.KeepAlive(sink)
	})
}

func BenchmarkShrinkCoupledAndPairedDelta(b *testing.B) {
	b.Run("CoupledEqual", func(b *testing.B) {
		runeAlpha := ir.CustomRuneAlphabet("αβγδεζηθλμ")
		tape := recordTape(func(r *recReplay) {
			_ = r.Int(0, 1000, 0)
			_ = r.Int(0, 1000, 0)
			_ = r.Uint(0, 1000, 0)
			_ = r.Uint(0, 1000, 0)
			_ = r.Runes(1, 12, &runeAlpha)
			_ = r.Runes(1, 12, &runeAlpha)
		},
			ir.IntEvent(640),
			ir.IntEvent(640),
			ir.UintEvent(512),
			ir.UintEvent(512),
			ir.RunesEvent("θλμζεδ"),
			ir.RunesEvent("θλμζεδ"),
		)
		b.ReportAllocs()
		var sink int
		for b.Loop() {
			res := Shrink(tape, Config{Budget: 250}, func(cand Tape) EvalResult {
				r := newRecReplay(cand)
				a1 := r.Int(0, 1000, 0)
				a2 := r.Int(0, 1000, 0)
				u1 := r.Uint(0, 1000, 0)
				u2 := r.Uint(0, 1000, 0)
				s1 := r.Runes(1, 12, &runeAlpha)
				s2 := r.Runes(1, 12, &runeAlpha)
				if a1 == a2 && a1 >= 25 && u1 == u2 && u1 >= 15 && s1 == s2 && len(s1) >= 4 {
					return EvalResult{Accepted: true, Recorded: r.out}
				}
				return EvalResult{}
			})
			sink ^= res.Trials
		}
		runtime.KeepAlive(sink)
	})
	b.Run("PairedDelta", func(b *testing.B) {
		tape := recordTape(func(r *recReplay) {
			for range 6 {
				_ = r.Int(0, 500, 0)
			}
		},
			ir.IntEvent(180),
			ir.IntEvent(140),
			ir.IntEvent(190),
			ir.IntEvent(110),
			ir.IntEvent(160),
			ir.IntEvent(120),
		)
		b.ReportAllocs()
		var sink int
		for b.Loop() {
			res := Shrink(tape, Config{Budget: 250}, func(cand Tape) EvalResult {
				r := newRecReplay(cand)
				var sum int64
				for range 6 {
					sum += r.Int(0, 500, 0)
				}
				if sum >= 900 {
					return EvalResult{Accepted: true, Recorded: r.out}
				}
				return EvalResult{}
			})
			sink ^= res.Trials
		}
		runtime.KeepAlive(sink)
	})
}

func BenchmarkShrinkHeavyMultiDrawWitness(b *testing.B) {
	tape, draw := buildHeavyMultiDrawFixture()
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		res := Shrink(tape, Config{Budget: 200}, func(cand Tape) EvalResult {
			r := newRecReplay(cand)
			w := draw(r)
			if w.flag && len(w.items) > 0 && w.items[0][0] >= 10 {
				return EvalResult{Accepted: true, Recorded: r.out}
			}
			return EvalResult{}
		})
		sink ^= res.Trials
	}
	runtime.KeepAlive(sink)
}

func BenchmarkShrinkRecursiveLifting(b *testing.B) {
	const recGenID = uintptr(0xBEEF)
	weights := []uint32{1, 1}
	type treeNode struct {
		leaf  int64
		left  *treeNode
		right *treeNode
	}
	var drawTree func(r *recReplay, depth int) *treeNode
	drawTree = func(r *recReplay, depth int) *treeNode {
		r.push(ir.SpanRecursive, "", RecursiveMeta(recGenID))
		defer r.pop()
		arm := 0
		if depth < 6 {
			arm = r.Choice(weights)
		}
		r.push(ir.SpanBranch, "", EventMeta{})
		defer r.pop()
		if arm == 0 {
			return &treeNode{leaf: r.Int(0, 1000, 0)}
		}
		return &treeNode{
			left:  drawTree(r, depth+1),
			right: drawTree(r, depth+1),
		}
	}
	var hasBadLeaf func(n *treeNode) bool
	hasBadLeaf = func(n *treeNode) bool {
		if n == nil {
			return false
		}
		if n.left == nil && n.right == nil {
			return n.leaf >= 42
		}
		return hasBadLeaf(n.left) || hasBadLeaf(n.right)
	}
	var emitFull func(depth int, base int64) []ir.Event
	emitFull = func(depth int, base int64) []ir.Event {
		var evs []ir.Event
		evs = append(evs, ir.PushSpanEvent(ir.SpanRecursive, ""))
		if depth >= 4 {
			evs = append(evs,
				ir.ChoiceEvent(0),
				ir.PushSpanEvent(ir.SpanBranch, ""),
				ir.IntEvent(base),
				ir.PopSpanEvent(),
				ir.PopSpanEvent(),
			)
			return evs
		}
		evs = append(evs,
			ir.ChoiceEvent(1),
			ir.PushSpanEvent(ir.SpanBranch, ""),
		)
		evs = append(evs, emitFull(depth+1, base-5)...)
		evs = append(evs, emitFull(depth+1, base+17)...)
		evs = append(evs, ir.PopSpanEvent(), ir.PopSpanEvent())
		return evs
	}
	tape := recordTape(func(r *recReplay) { _ = drawTree(r, 0) }, emitFull(0, 50)...)
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		res := Shrink(tape, Config{Budget: 200}, func(cand Tape) EvalResult {
			r := newRecReplay(cand)
			root := drawTree(r, 0)
			if hasBadLeaf(root) {
				return EvalResult{Accepted: true, Recorded: r.out}
			}
			return EvalResult{Realized: r.out.Events}
		})
		sink ^= res.Trials
	}
	runtime.KeepAlive(sink)
}

func BenchmarkShrinkRealizedTapeMemo(b *testing.B) {
	vals := make([]int64, 24)
	for i := range vals {
		vals[i] = int64(24 - i)
	}
	tape := recordTape(func(r *recReplay) {
		r.push(ir.SpanCollection, "", CollectionMeta(false))
		n := int(r.Int(2, 24, 2))
		for range n {
			r.push(ir.SpanElement, "", EventMeta{})
			hi := r.Int(10, 100, 10)
			_ = r.Int(0, hi, 0)
			r.pop()
		}
		r.pop()
	}, func() []ir.Event {
		evs := []ir.Event{ir.PushSpanEvent(ir.SpanCollection, ""), ir.IntEvent(24)}
		for _, v := range vals {
			evs = append(evs,
				ir.PushSpanEvent(ir.SpanElement, ""),
				ir.IntEvent(50+v),
				ir.IntEvent(40+v),
				ir.PopSpanEvent(),
			)
		}
		evs = append(evs, ir.PopSpanEvent())
		return evs
	}()...)
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		res := Shrink(tape, Config{Budget: 250}, func(cand Tape) EvalResult {
			r := newRecReplay(cand)
			r.push(ir.SpanCollection, "", CollectionMeta(false))
			n := int(r.Int(2, 24, 2))
			var maxLo int64
			for range n {
				r.push(ir.SpanElement, "", EventMeta{})
				hi := r.Int(10, 100, 10)
				lo := r.Int(0, hi, 0)
				if lo > maxLo {
					maxLo = lo
				}
				r.pop()
			}
			r.pop()
			if n >= 2 && maxLo >= 35 {
				return EvalResult{Accepted: true, Recorded: r.out}
			}
			return EvalResult{Realized: r.out.Events}
		})
		sink ^= res.Trials
	}
	runtime.KeepAlive(sink)
}
