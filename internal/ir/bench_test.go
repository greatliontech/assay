package ir

import (
	"math"
	"runtime"
	"testing"
)

func BenchmarkFloat64RankRoundTrip(b *testing.B) {
	flags := FloatSubnormal | FloatInf | FloatNaN
	vals := []float64{-math.MaxFloat64, -1.5, -0.0, 0.0, math.SmallestNonzeroFloat64, 1.0, math.Pi, math.MaxFloat64}
	b.ReportAllocs()
	var sink uint64
	for i := 0; b.Loop(); i++ {
		v := vals[i&7]
		r, _ := Float64ToRank(v, flags)
		f, _ := RankToFloat64(r, flags)
		sink ^= math.Float64bits(f)
	}
	runtime.KeepAlive(sink)
}

func BenchmarkWireEncodeDecodeSmall(b *testing.B) {
	benchmarkWire(b, 8)
}

func BenchmarkWireEncodeDecodeMedium(b *testing.B) {
	benchmarkWire(b, 128)
}

func BenchmarkWireEncodeDecodeLarge(b *testing.B) {
	benchmarkWire(b, 2048)
}

func benchmarkWire(b *testing.B, count int) {
	target := MakeTargetID("BenchmarkWire", "pkg.BenchmarkWire")
	events := make([]Event, 0, count*4)
	for i := range count {
		events = append(events,
			PushSpanEvent(SpanElement, ""),
			IntEvent(int64(i*37-1000)),
			Float64Event(float64(i)*0.25),
			PopSpanEvent(),
		)
	}
	tok := Token{Target: target, Events: events}
	encoded := EncodeToken(tok)
	b.SetBytes(int64(len(encoded)))
	b.ReportAllocs()
	for b.Loop() {
		s := EncodeToken(tok)
		dec, err := DecodeToken(s)
		if err != nil || len(dec.Events) != len(events) {
			b.Fatalf("decode failed: %v", err)
		}
	}
}

func BenchmarkBuildSpanTree(b *testing.B) {
	events := make([]Event, 0, 3000)
	for i := range 1000 {
		events = append(events,
			PushSpanEvent(SpanElement, ""),
			IntEvent(int64(i)),
			PopSpanEvent(),
		)
	}
	b.ReportAllocs()
	for b.Loop() {
		nodes, ok := BuildSpanTree(events)
		if !ok || len(nodes) != 1001 {
			b.Fatal("unexpected span tree")
		}
	}
}

func BenchmarkRuneAlphabetRankRoundTrip(b *testing.B) {
	alpha := UTF8Alphabet()
	b.ReportAllocs()
	var sink uint64
	for i := 0; b.Loop(); i++ {
		r := rune(i & 0x7fff)
		idx, _ := alpha.IndexOf(r)
		got := alpha.At(idx)
		sink ^= uint64(got)
	}
	runtime.KeepAlive(sink)
}

func BenchmarkRuneRangeAlphabetRankRoundTrip(b *testing.B) {
	alpha := RuneRangeAlphabet(0x0020, 0xFFFD)
	n := alpha.Len()
	b.ReportAllocs()
	var sink uint64
	for i := 0; b.Loop(); i++ {
		got := alpha.At(uint64(i) % n)
		idx, _ := alpha.IndexOf(got)
		sink ^= idx
	}
	runtime.KeepAlive(sink)
}

func BenchmarkFormatTapeSummaryDriver(b *testing.B) {
	events := make([]Event, 0, 140)
	events = append(events,
		PushSpanEvent(SpanDraw, "seedCfg"),
		IntEvent(42),
		PopSpanEvent(),
		PushSpanEvent(SpanCollection, ""),
		IntEvent(16),
	)
	for step := range 16 {
		events = append(events,
			PushSpanEvent(SpanAction, ""),
			ChoiceEvent(uint64(step&3)),
			PushSpanEvent(SpanDraw, "key"),
			RunesEvent("alpha"),
			PopSpanEvent(),
			PushSpanEvent(SpanDraw, "val"),
			IntEvent(int64(step*10)),
			PopSpanEvent(),
			PopSpanEvent(),
		)
	}
	events = append(events, PopSpanEvent())
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		s := FormatTapeSummary(events)
		sink ^= len(s)
	}
	runtime.KeepAlive(sink)
}
