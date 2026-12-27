package ir

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"unicode"
)

// Universal algebraic laws and stdlib testing.F fuzz totality.

func TestFloatRankBijectionLaws(t *testing.T) {
	allFlags := []FloatFlags{
		0,
		FloatSubnormal,
		FloatInf,
		FloatNaN,
		FloatSubnormal | FloatInf,
		FloatSubnormal | FloatNaN,
		FloatInf | FloatNaN,
		FloatSubnormal | FloatInf | FloatNaN,
	}
	rng := rand.New(rand.NewPCG(0x12345678, 0x9abcdef0))

	for _, flags := range allFlags {
		maxR32, ok := FloatMaxRank(32, flags)
		if !ok {
			t.Fatalf("FloatMaxRank(32, %d) failed", flags)
		}
		probes32 := make([]uint64, 512)
		for i := range probes32 {
			probes32[i] = rng.Uint64N(maxR32 + 1)
		}
		checkedFloatRank(t, 32, flags, probes32)

		maxR64, ok := FloatMaxRank(64, flags)
		if !ok {
			t.Fatalf("FloatMaxRank(64, %d) failed", flags)
		}
		probes64 := make([]uint64, 512)
		for i := range probes64 {
			probes64[i] = rng.Uint64N(maxR64 + 1)
		}
		checkedFloatRank(t, 64, flags, probes64)
	}
}

func TestAlphabetMixedRadixBijectionLaws(t *testing.T) {
	rng := rand.New(rand.NewPCG(0xa1fabe70, 0x99887766))

	byteAlphas := []ByteAlphabet{
		FullByteAlphabet(),
		ByteRangeAlphabet('a', 'f'),
		ByteRangeAlphabet(0x42, 0x42),
		CustomByteAlphabet([]byte{'z', 'a', 'z', 'm', 0x00, 0xFF}),
	}
	for _, alpha := range byteAlphas {
		checkedByteAlphabetRank(t, alpha, 3, rng)
	}

	runeAlphas := []RuneAlphabet{
		UTF8Alphabet(),
		AdversarialUTF8Alphabet(),
		ASCIIAlphabet(),
		CustomRuneAlphabet("αβγaβ"),
		CustomRuneAlphabet("x"),
		FromRuneTables(&unicode.RangeTable{
			R16: []unicode.Range16{{Lo: 'x', Hi: 'z', Stride: 1}},
		}),
	}
	for _, alpha := range runeAlphas {
		checkedRuneAlphabetRank(t, alpha, 2, rng)
	}
}

func TestWireRoundTripAndSpanPartitionLaws(t *testing.T) {
	rng := rand.New(rand.NewPCG(0xdeadbeef, 0xcafebabe))
	targets := []TargetID{
		MakeTargetID("", "pkg.TestEmpty"),
		MakeTargetID("TestLaws/sub_λ", "pkg.TestLaws.func1"),
		MakeTargetID(string(slices.Repeat([]byte("LongSubtestName_"), 10)), "pkg.TestLong-range1"),
	}

	for trial := range 200 {
		target := targets[trial%len(targets)]
		isPrefix := trial%3 == 0
		events := genValidEventStream(rng, isPrefix, 24)
		tok := Token{Target: target, IsPrefix: isPrefix, Events: events}
		decoded := checkedTokenCodec(t, tok)

		// Verify mutated Choice-IR event streams preserve canonical round-trip,
		// digest separation, and depth-0 SpanDraw rendering fidelity.
		mutatedEvents := make([]Event, 0, len(decoded.Events)+3)
		mutatedEvents = append(mutatedEvents,
			PushSpanEvent(SpanDraw, "mut"),
			IntEvent(int64(trial)-100),
			PopSpanEvent(),
		)
		mutatedEvents = append(mutatedEvents, CloneEvents(decoded.Events)...)
		mutatedTok := Token{Target: target, IsPrefix: isPrefix, Events: mutatedEvents}
		mutatedDecoded := checkedTokenCodec(t, mutatedTok)
		if TapeDigest(mutatedDecoded.Events) == TapeDigest(decoded.Events) {
			t.Fatalf("trial %d: prepending depth-0 SpanDraw failed to change TapeDigest", trial)
		}
	}
}

func FuzzDecodeToken(f *testing.F) {
	tID := MakeTargetID("TestFuzz/sub", "pkg.TestFuzz.func1")
	emptyNameID := MakeTargetID("", "pkg.TestEmpty")
	seeds := []string{
		"",
		"assay1:",
		EncodeToken(Token{Target: emptyNameID}),
		EncodeToken(Token{Target: tID}),
		EncodeToken(Token{
			Target:   tID,
			IsPrefix: true,
			Events: []Event{
				PushSpanEvent(SpanDraw, "x"),
				BoolEvent(true),
				IntEvent(-42),
				UintEvent(1 << 63),
				Float32Event(float32(math.NaN())),
				Float64Event(math.Copysign(0, -1)),
				ChoiceEvent(3),
				BytesEvent([]byte{0x00, 0xff}),
				RunesEvent("hello-λ"),
			},
		}),
		EncodeToken(Token{
			Target: tID,
			Events: slices.Repeat([]Event{BoolEvent(true), IntEvent(7)}, 64),
		}),
	}
	for _, s := range seeds {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, input string) {
		tok, err := DecodeToken(input)
		if err != nil {
			return
		}
		// Every accepted token must pass the full canonical wire, span-tree, and summary auditor.
		_ = checkedTokenCodec(t, tok)
	})
}
