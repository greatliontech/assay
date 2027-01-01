package ir

import (
	"math"
	"runtime"
	"strings"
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

func buildBenchmarkEvents(count int) []Event {
	events := make([]Event, 0, count*5)
	for i := range count {
		tag := ""
		if i&3 == 0 {
			tag = "elem"
		}
		events = append(events,
			PushSpanEvent(SpanElement, tag),
			IntEvent(int64(i*37-1000)),
			Float64Event(float64(i)*0.25),
			RunesEvent("αβγ"),
			PopSpanEvent(),
		)
	}
	return events
}

func BenchmarkTapeDigest(b *testing.B) {
	cases := []struct {
		name   string
		events []Event
	}{
		{"Small", buildBenchmarkEvents(8)},
		{"Medium", buildBenchmarkEvents(128)},
		{"Large", buildBenchmarkEvents(2048)},
	}
	for _, tc := range cases {
		b.Run("OneShot/"+tc.name, func(b *testing.B) {
			b.ReportAllocs()
			var sink byte
			for b.Loop() {
				sum := TapeDigest(tc.events)
				sink ^= sum[0]
			}
			runtime.KeepAlive(sink)
		})
		b.Run("TapeHasher/"+tc.name, func(b *testing.B) {
			var th TapeHasher
			_ = th.Sum(tc.events)
			b.ReportAllocs()
			var sink byte
			for b.Loop() {
				sum := th.Sum(tc.events)
				sink ^= sum[0]
			}
			runtime.KeepAlive(sink)
		})
	}
}

func buildBenchmarkTokens() []struct {
	name string
	tok  Token
	wire string
} {
	target := MakeTargetID("BenchmarkWire", "pkg.BenchmarkWire")
	rawSmall := Token{
		Target: target,
		Events: []Event{
			PushSpanEvent(SpanDraw, "x"),
			IntEvent(-42),
			UintEvent(99),
			BoolEvent(true),
			PopSpanEvent(),
		},
	}
	deflatedMedium := Token{Target: target, Events: buildBenchmarkEvents(128)}
	large := Token{Target: target, Events: buildBenchmarkEvents(2048)}
	return []struct {
		name string
		tok  Token
		wire string
	}{
		{"RawSmall", rawSmall, EncodeToken(rawSmall)},
		{"DeflatedMedium", deflatedMedium, EncodeToken(deflatedMedium)},
		{"Large", large, EncodeToken(large)},
	}
}

func BenchmarkEncodeToken(b *testing.B) {
	for _, tc := range buildBenchmarkTokens() {
		b.Run(tc.name, func(b *testing.B) {
			b.SetBytes(int64(len(tc.wire)))
			b.ReportAllocs()
			var sink int
			for b.Loop() {
				s := EncodeToken(tc.tok)
				sink ^= len(s)
			}
			runtime.KeepAlive(sink)
		})
	}
}

func BenchmarkDecodeToken(b *testing.B) {
	for _, tc := range buildBenchmarkTokens() {
		b.Run(tc.name, func(b *testing.B) {
			b.SetBytes(int64(len(tc.wire)))
			b.ReportAllocs()
			var sink int
			for b.Loop() {
				dec, err := DecodeToken(tc.wire)
				if err != nil || len(dec.Events) != len(tc.tok.Events) {
					b.Fatalf("decode failed: %v", err)
				}
				sink ^= len(dec.Events)
			}
			runtime.KeepAlive(sink)
		})
	}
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

func BenchmarkDecodeRunesRank(b *testing.B) {
	b.Run("ASCII", func(b *testing.B) {
		alpha := ASCIIAlphabet()
		const runeLen = 8
		card, _ := PowCard(alpha.Len(), runeLen)
		rank, _ := alpha.EncodeRunesRank("assay123")
		b.ReportAllocs()
		var sink int
		for i := 0; b.Loop(); i++ {
			s, ok := alpha.DecodeRunesRank(runeLen, (rank+uint64(i))%card)
			if !ok {
				b.Fatal("DecodeRunesRank ASCII failed")
			}
			sink ^= len(s)
		}
		runtime.KeepAlive(sink)
	})
	b.Run("MultiByteUTF8", func(b *testing.B) {
		alpha := CustomRuneAlphabet("αβγδεζηθλμ" + "\u200B\uFEFF\U0001F600\U0001F469")
		const runeLen = 16
		card, _ := PowCard(alpha.Len(), runeLen)
		rank, _ := alpha.EncodeRunesRank(strings.Repeat("α\u200B\U0001F600\U0001F469", 4))
		b.ReportAllocs()
		var sink int
		for i := 0; b.Loop(); i++ {
			s, ok := alpha.DecodeRunesRank(runeLen, (rank+uint64(i))%card)
			if !ok {
				b.Fatal("DecodeRunesRank MultiByteUTF8 failed")
			}
			sink ^= len(s)
		}
		runtime.KeepAlive(sink)
	})
}

func BenchmarkBuildSpanTree(b *testing.B) {
	makeFlat := func(n int) []Event {
		evs := make([]Event, 0, n*3)
		for i := range n {
			evs = append(evs,
				PushSpanEvent(SpanElement, ""),
				IntEvent(int64(i)),
				PopSpanEvent(),
			)
		}
		return evs
	}
	makeLargeDeep := func() ([]Event, int) {
		evs := make([]Event, 0, 5000)
		spans := 0
		for branch := range 32 {
			evs = append(evs, PushSpanEvent(SpanCollection, ""))
			spans++
			for d := range 32 {
				evs = append(evs, PushSpanEvent(SpanRecursive, "node"), IntEvent(int64(branch*32+d)))
				spans++
			}
			for range 32 {
				evs = append(evs, PopSpanEvent())
			}
			evs = append(evs, PopSpanEvent())
		}
		return evs, spans + 1
	}
	deepEvs, deepWant := makeLargeDeep()
	cases := []struct {
		name      string
		events    []Event
		wantNodes int
	}{
		{"Small", makeFlat(16), 17},
		{"Medium", makeFlat(256), 257},
		{"LargeDeep", deepEvs, deepWant},
	}
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				nodes, ok := BuildSpanTree(tc.events)
				if !ok || len(nodes) != tc.wantNodes {
					b.Fatalf("unexpected span tree: ok=%v len=%d want=%d", ok, len(nodes), tc.wantNodes)
				}
			}
		})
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
