package ir

import (
	"crypto/sha256"
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"strings"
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
		mustFromRuneTables(t, &unicode.RangeTable{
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
	var reusedHasher TapeHasher

	for trial := range 200 {
		target := targets[trial%len(targets)]
		isPrefix := trial%3 == 0
		events := genValidEventStream(rng, isPrefix, 24)
		tok := Token{Target: target, IsPrefix: isPrefix, Events: events}
		decoded := checkedTokenCodec(t, tok)
		wantDig := TapeDigest(events)
		if gotHash := reusedHasher.Sum(events); gotHash != wantDig {
			t.Fatalf("trial %d: reusedHasher.Sum(events) = %x, want %x", trial, gotHash, wantDig)
		}
		if gotDecHash := reusedHasher.Sum(decoded.Events); gotDecHash != wantDig {
			t.Fatalf("trial %d: reusedHasher.Sum(decoded.Events) = %x, want %x", trial, gotDecHash, wantDig)
		}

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
		mutDig := TapeDigest(mutatedDecoded.Events)
		if mutDig == wantDig {
			t.Fatalf("trial %d: prepending depth-0 SpanDraw failed to change TapeDigest", trial)
		}
		if gotMutHash := reusedHasher.Sum(mutatedEvents); gotMutHash != mutDig {
			t.Fatalf("trial %d: reusedHasher.Sum(mutatedEvents) = %x, want %x", trial, gotMutHash, mutDig)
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

func TestPrimitiveHelperCrossAPILaws(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x51a9e6a1, 0x0f1e2d3c))

	// 1. Int64ToOrderU64 and OrderU64ToInt64 form a strict order-preserving bijection.
	intSamples := []int64{
		math.MinInt64,
		math.MinInt64 + 1,
		-1 << 32,
		-2,
		-1,
		0,
		1,
		2,
		1 << 32,
		math.MaxInt64 - 1,
		math.MaxInt64,
	}
	for range 256 {
		intSamples = append(intSamples, int64(rng.Uint64()))
	}
	for i, a := range intSamples {
		ua := Int64ToOrderU64(a)
		if got := OrderU64ToInt64(ua); got != a {
			t.Fatalf("OrderU64ToInt64(Int64ToOrderU64(%d)) = %d", a, got)
		}
		for _, b := range intSamples[i:] {
			ub := Int64ToOrderU64(b)
			if (a < b) != (ua < ub) || (a == b) != (ua == ub) || (a > b) != (ua > ub) {
				t.Fatalf("order violation for (%d, %d): mapped to (%d, %d)", a, b, ua, ub)
			}
		}
	}
	for range 256 {
		u := rng.Uint64()
		if got := Int64ToOrderU64(OrderU64ToInt64(u)); got != u {
			t.Fatalf("Int64ToOrderU64(OrderU64ToInt64(%d)) = %d", u, got)
		}
	}

	// 2. PositiveArms, ChoiceCard, and ClampChoiceArm cross-API consistency laws.
	for trial := range 200 {
		n := rng.IntN(12)
		var weights []uint32
		if n > 0 || trial%2 == 1 {
			weights = make([]uint32, n)
			for i := range weights {
				if rng.IntN(3) == 0 {
					weights[i] = uint32(1 + rng.IntN(100))
				}
			}
		}
		firstPos, count := PositiveArms(weights)
		card, ok := ChoiceCard(weights)
		if !ok || card != uint64(count) {
			t.Fatalf("trial %d: ChoiceCard(%v) = (%d, %v), want (%d, true)", trial, weights, card, ok, count)
		}
		rawProbes := make([]uint64, 0, len(weights)+5)
		for raw := uint64(0); raw <= uint64(len(weights)+2); raw++ {
			rawProbes = append(rawProbes, raw)
		}
		rawProbes = append(rawProbes, uint64(1)<<32, math.MaxUint64)
		if count == 0 {
			if firstPos != -1 {
				t.Fatalf("trial %d: PositiveArms(%v) firstPos = %d, want -1", trial, weights, firstPos)
			}
			for _, raw := range rawProbes {
				if clamped, clampOK := ClampChoiceArm(raw, weights); clampOK || clamped != 0 {
					t.Fatalf("trial %d: ClampChoiceArm(%d, %v) = (%d, %v), want (0, false)", trial, raw, weights, clamped, clampOK)
				}
			}
			continue
		}
		if firstPos < 0 || firstPos >= len(weights) || weights[firstPos] == 0 {
			t.Fatalf("trial %d: invalid firstPos %d for weights %v", trial, firstPos, weights)
		}
		for j := 0; j < firstPos; j++ {
			if weights[j] != 0 {
				t.Fatalf("trial %d: earlier positive arm %d before firstPos %d in %v", trial, j, firstPos, weights)
			}
		}
		for _, raw := range rawProbes {
			clamped, clampOK := ClampChoiceArm(raw, weights)
			if !clampOK || clamped >= uint64(len(weights)) || weights[clamped] == 0 {
				t.Fatalf("trial %d: ClampChoiceArm(%d, %v) = (%d, %v) (invalid arm)", trial, raw, weights, clamped, clampOK)
			}
			cand := min(raw, uint64(len(weights)-1))
			if cand <= uint64(firstPos) {
				if clamped != uint64(firstPos) {
					t.Fatalf("trial %d: ClampChoiceArm(%d, %v) = (%d, true), want firstPos %d", trial, raw, weights, clamped, firstPos)
				}
			} else {
				if clamped > cand {
					t.Fatalf("trial %d: ClampChoiceArm(%d, %v) = (%d, true) > cand %d", trial, raw, weights, clamped, cand)
				}
				for j := clamped + 1; j <= cand; j++ {
					if weights[j] != 0 {
						t.Fatalf("trial %d: skipped positive arm %d in (%d, %d] for %v", trial, j, clamped, cand, weights)
					}
				}
			}
		}
	}

	// 3. ParseASCIIUint64 round-trip law with and without leading zeros.
	uSamples := []uint64{0, 1, 9, 10, math.MaxUint32, 1 << 63, math.MaxUint64 - 1, math.MaxUint64}
	for range 256 {
		uSamples = append(uSamples, rng.Uint64())
	}
	for _, u := range uSamples {
		dec := strconv.FormatUint(u, 10)
		if got, ok := ParseASCIIUint64(dec); !ok || got != u {
			t.Fatalf("ParseASCIIUint64(%q) = (%d, %v), want (%d, true)", dec, got, ok, u)
		}
		padded := "000" + dec
		if got, ok := ParseASCIIUint64(padded); !ok || got != u {
			t.Fatalf("ParseASCIIUint64(%q) = (%d, %v), want (%d, true)", padded, got, ok, u)
		}
	}

	// 4. StripClosureSuffix and EnclosingFuncHash universal idempotence and
	// multi-segment inlined-closure resolution laws across random symbols.
	assertSymbolIdempotence := func(sym string) {
		stripped := StripClosureSuffix(sym)
		if twice := StripClosureSuffix(stripped); twice != stripped {
			t.Fatalf("StripClosureSuffix not idempotent on %q: once=%q twice=%q", sym, stripped, twice)
		}
		h1 := EnclosingFuncHash(sym)
		h2 := EnclosingFuncHash(stripped)
		if h1 != h2 || h1 != HashIdentity(stripped) {
			t.Fatalf("EnclosingFuncHash mismatch on %q (stripped %q): h1=%x h2=%x want=%x",
				sym, stripped, h1, h2, HashIdentity(stripped))
		}
	}

	pkgs := []string{"p", "main", "example.com/a/b", "gopkg.in/yaml%2ev3"}
	outerSyms := []string{
		"TestOuter",
		"glob.",
		"(*Suite).TestOuter",
		"(*Box[a/b]).Run",
		"GenOuter[other.com/q.Type]",
		"Elided[...]/[...]",
	}
	midSyms := []string{
		"helperA",
		"(*Helper[int]).func1",
		"(*Suite).Method-fm",
		"genMid[struct{ X int \"a)b\" }]",
		"midElided[...]/[...]",
	}
	suffixAtoms := []string{"", ".func1", ".func0", ".1", ".29", "-range1", ".deferwrap2", ".gowrap3"}
	for range 512 {
		pkg := pkgs[rng.IntN(len(pkgs))]
		outer := outerSyms[rng.IntN(len(outerSyms))]
		outerSuf := suffixAtoms[rng.IntN(len(suffixAtoms))]
		if outer == "glob." && outerSuf == "" {
			outerSuf = ".func1"
		}
		chain := pkg + "." + outer + outerSuf
		depth := rng.IntN(4)
		wantInner := outer
		for range depth {
			mid := midSyms[rng.IntN(len(midSyms))]
			midSuf := suffixAtoms[rng.IntN(len(suffixAtoms))]
			chain += "." + mid + midSuf
			wantInner = mid
		}
		finalSuf := suffixAtoms[1+rng.IntN(len(suffixAtoms)-1)]
		composed := chain + finalSuf
		want := pkg + "." + wantInner
		if got := StripClosureSuffix(composed); got != want {
			t.Fatalf("StripClosureSuffix(%q) = %q, want %q", composed, got, want)
		}
		assertSymbolIdempotence(composed)
	}

	fragments := []string{
		"p", "a/b", ".", "..", "/", ":", "-", "(", ")", "[", "]", "/[",
		`"a)b"`, `"a\"b"`, "glob.", "func", "func1", ".func2", ".1",
		"-range1", "-fm", ".deferwrap1", ".gowrap1", "(*S)", "Gen[T]",
	}
	for range 512 {
		parts := 1 + rng.IntN(10)
		var b []byte
		for range parts {
			b = append(b, fragments[rng.IntN(len(fragments))]...)
		}
		assertSymbolIdempotence(string(b))
	}

	// 5. Streaming TapeHasher reuse equivalence with TapeDigest, sha256(encodeEvents),
	// and EncodeToken -> DecodeToken bit-exact round-trip across empty, stage-boundary
	// (117/118/125/126/127/128/129/300 bytes), preceded buffered, and multi-chunk payloads.
	var reusedHasher TapeHasher
	stageTarget := MakeTargetID("TestStageCrossover/sub", "pkg.TestStageCrossover")
	stageCases := [][]Event{
		nil,
		{},
		{BoolEvent(false)},
		append(slices.Repeat([]Event{BoolEvent(true)}, 117), UintEvent(math.MaxUint64)),
		append(slices.Repeat([]Event{BoolEvent(true)}, 118), UintEvent(math.MaxUint64)),
		append(slices.Repeat([]Event{BoolEvent(false)}, 128), IntEvent(math.MinInt64)),
		{
			PushSpanEvent(SpanDraw, strings.Repeat("αβγδ", 45)),
			RunesEvent(strings.Repeat("x\u200B\U0001F600", 50)),
			BytesEvent(patternedBytes(300)),
			BytesEvent(bytesRepeat(0x5A, 129)),
			BytesEvent([]byte("fit")),
			PopSpanEvent(),
		},
		{
			IntEvent(-42),
			UintEvent(99),
			BoolEvent(true),
			BytesEvent(patternedBytes(300)),
			BytesEvent([]byte("tail")),
		},
		{
			IntEvent(-42),
			UintEvent(99),
			BoolEvent(true),
			RunesEvent(patternedUTF8Bytes(300)),
			BoolEvent(false),
		},
		{
			IntEvent(-42),
			UintEvent(99),
			PushSpanEvent(SpanDraw, patternedUTF8Bytes(300)),
			IntEvent(7),
			PopSpanEvent(),
			BoolEvent(true),
		},
	}
	for _, sz := range []int{125, 126, 127, 128, 129, 300} {
		stageCases = append(stageCases,
			[]Event{BytesEvent(patternedBytes(sz))},
			[]Event{BytesEvent(patternedBytes(sz)), BoolEvent(true)},
			[]Event{RunesEvent(patternedUTF8Bytes(sz))},
			[]Event{RunesEvent(patternedUTF8Bytes(sz)), BoolEvent(true)},
			[]Event{PushSpanEvent(SpanDraw, patternedUTF8Bytes(sz)), PopSpanEvent()},
			[]Event{PushSpanEvent(SpanDraw, patternedUTF8Bytes(sz)), BoolEvent(true), PopSpanEvent()},
		)
	}
	for ci, evs := range stageCases {
		want := sha256.Sum256(encodeEvents(evs))
		if gotOne := TapeDigest(evs); gotOne != want {
			t.Fatalf("case %d: TapeDigest = %x, want %x", ci, gotOne, want)
		}
		if gotReuse := reusedHasher.Sum(evs); gotReuse != want {
			t.Fatalf("case %d: TapeHasher.Sum = %x, want %x", ci, gotReuse, want)
		}
		tok := Token{Target: stageTarget, Events: evs}
		decoded := checkedTokenCodec(t, tok)
		if !EqualEvents(decoded.Events, canonicalizeNaNEvents(evs)) {
			t.Fatalf("case %d: DecodeToken(EncodeToken) event mismatch", ci)
		}
	}
}
