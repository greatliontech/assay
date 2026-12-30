package shrink

import (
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

func BenchmarkShrinkCollection50(b *testing.B) {
	vals := make([]int64, 50)
	for i := range vals {
		vals[i] = int64(i + 1)
	}
	vals[12] = 70
	vals[37] = 90
	tape := buildSliceTape(0, 50, vals, 0, 100)
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		res := Shrink(tape, Config{Budget: 500}, func(cand Tape) EvalResult {
			r := newRecReplay(cand)
			xs := r.SliceInt(0, 50, 0, 100)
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

func BenchmarkTargetMutateAndPropose(b *testing.B) {
	rng := rand.New(rand.NewPCG(101, 202))
	ts := NewTargetScheduler(TargetConfig{ArchiveK: 4})
	tape := buildSliceTape(1, 16, []int64{10, 20, 30, 40}, 0, 100)
	ts.RecordTrial(rng, 0, 100, tape, map[string]float64{"s": 10.0})
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		cand, _, _ := ts.Propose(rng)
		sink ^= len(cand.Events)
	}
	runtime.KeepAlive(sink)
}

func BenchmarkShrinkHeavyMultiDrawWitness(b *testing.B) {
	loF, hiF, _ := ir.Float64RangeBounds(-1000, 1000, 0)
	azAlpha := ir.CustomRuneAlphabet("abcdefghijklmnopqrstuvwxyz")
	byAlpha := ir.ByteRangeAlphabet('a', 'z')
	sample500 := make([]uint32, 500)
	for i := range sample500 {
		sample500[i] = 1
	}

	draw := func(r *recReplay) ([][3]int64, bool) {
		r.push(ir.SpanDraw, "hdr", EventMeta{})
		_ = r.Int(0, 10000, 0)
		_ = r.Uint(0, 10000, 0)
		_ = r.Float64(0, loF, hiF)
		_ = r.Bytes(0, 20, &byAlpha)
		_ = r.Runes(0, 20, &azAlpha)
		r.pop()

		r.push(ir.SpanDraw, "items", EventMeta{})
		r.push(ir.SpanCollection, "", EventMeta{})
		n := int(r.Int(1, 16, 1))
		items := make([][3]int64, n)
		for idx := range n {
			r.push(ir.SpanElement, "", EventMeta{})
			items[idx] = [3]int64{r.Int(0, 500, 0), r.Int(0, 500, 0), r.Int(0, 500, 0)}
			r.pop()
		}
		r.pop()
		r.pop()

		r.push(ir.SpanDraw, "pick", EventMeta{})
		_ = r.LeafChoice(sample500)
		r.pop()

		r.push(ir.SpanDraw, "gate", EventMeta{})
		gate := r.Bool()
		r.pop()
		return items, gate
	}

	var seed []ir.Event
	seed = append(seed,
		ir.PushSpanEvent(ir.SpanDraw, "hdr"),
		ir.IntEvent(8421),
		ir.UintEvent(9137),
		ir.Float64Event(731.875),
		ir.BytesEvent([]byte("zyxwvutsrqponmlk")),
		ir.RunesEvent("wvutsrqponmlkjih"),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanDraw, "items"),
		ir.PushSpanEvent(ir.SpanCollection, ""),
		ir.IntEvent(10),
	)
	for idx := range 10 {
		v := int64(40 + idx*10)
		seed = append(seed,
			ir.PushSpanEvent(ir.SpanElement, ""),
			ir.IntEvent(v), ir.IntEvent(v+3), ir.IntEvent(v+7),
			ir.PopSpanEvent(),
		)
	}
	seed = append(seed,
		ir.PopSpanEvent(),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanDraw, "pick"),
		ir.ChoiceEvent(473),
		ir.PopSpanEvent(),
		ir.PushSpanEvent(ir.SpanDraw, "gate"),
		ir.BoolEvent(true),
		ir.PopSpanEvent(),
	)
	tape := recordTape(func(r *recReplay) { _, _ = draw(r) }, seed...)

	b.ReportAllocs()
	var sink int
	for b.Loop() {
		res := Shrink(tape, Config{Budget: 200}, func(cand Tape) EvalResult {
			r := newRecReplay(cand)
			items, gate := draw(r)
			if gate && len(items) > 0 && items[0][0] >= 10 {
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
