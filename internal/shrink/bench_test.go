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
