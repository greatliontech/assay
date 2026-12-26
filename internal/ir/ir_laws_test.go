package ir

import (
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"
	"unicode/utf8"
)

// Pillar 1: Universal algebraic laws & stdlib testing.F fuzz totality.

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
		// Float32 bijection, order preservation, and boundary contiguity.
		maxR32, ok := FloatMaxRank(32, flags)
		if !ok {
			t.Fatalf("FloatMaxRank(32, %d) failed", flags)
		}
		negZ32, _ := FloatNegZeroRank(32, flags)
		posZ32, _ := FloatPosZeroRank(32, flags)
		if posZ32 != negZ32+1 {
			t.Fatalf("flags=%d: posZero(%d) != negZero(%d)+1", flags, posZ32, negZ32)
		}
		if f, ok := RankToFloat32(negZ32, flags); !ok || math.Float32bits(f) != f32SignBit {
			t.Fatalf("flags=%d: negZero rank decoded to %x (ok=%v)", flags, math.Float32bits(f), ok)
		}
		if f, ok := RankToFloat32(posZ32, flags); !ok || math.Float32bits(f) != 0 {
			t.Fatalf("flags=%d: posZero rank decoded to %x (ok=%v)", flags, math.Float32bits(f), ok)
		}
		if _, ok := RankToFloat32(maxR32+1, flags); ok {
			t.Fatalf("flags=%d: rank max+1 unexpectedly succeeded", flags)
		}

		// Verify strict total order and exact round-trip across critical neighborhoods + random samples,
		// including the normal <-> subnormal transition ranks when FloatSubnormal is enabled.
		probes32 := []uint64{0, 1, 2, negZ32 - 2, negZ32 - 1, negZ32, posZ32, posZ32 + 1, posZ32 + 2, maxR32 - 2, maxR32 - 1, maxR32}
		if flags&FloatSubnormal != 0 {
			var infOff uint64
			if flags&FloatInf != 0 {
				infOff = 1
			}
			negTrans := infOff + f32NormalCnt
			posTrans := posZ32 + f32SubCnt
			probes32 = append(probes32, negTrans-1, negTrans, posTrans, posTrans+1)
		}
		for range 512 {
			probes32 = append(probes32, rng.Uint64N(maxR32+1))
		}
		slices.Sort(probes32)
		probes32 = slices.Compact(probes32)

		var prevBits uint32
		var hasPrev bool
		for _, r := range probes32 {
			v, ok := RankToFloat32(r, flags)
			if !ok {
				t.Fatalf("f32 flags=%d rank=%d decode failed", flags, r)
			}
			gotR, ok := Float32ToRank(v, flags)
			if !ok || gotR != r {
				t.Fatalf("f32 flags=%d rank=%d -> %v (%08x) -> rank=%d ok=%v", flags, r, v, math.Float32bits(v), gotR, ok)
			}
			u := math.Float32bits(v)
			if !IsCanonicalFloat32Bits(u) {
				t.Fatalf("f32 flags=%d rank=%d produced non-canonical bits %08x", flags, r, u)
			}
			if _, wr, wok := ValidateFloat32WireBits(u, flags, 0, maxR32); !wok || wr != r {
				t.Fatalf("f32 ValidateFloat32WireBits failed for rank %d", r)
			}
			if hasPrev && !math.IsNaN(float64(v)) {
				if !ieee32TotalLess(prevBits, u) {
					t.Fatalf("f32 total order violated for flags=%d: %08x >= %08x at rank %d", flags, prevBits, u, r)
				}
			}
			prevBits = u
			hasPrev = true
		}

		// Float64 bijection, order preservation, and boundary contiguity.
		maxR64, ok := FloatMaxRank(64, flags)
		if !ok {
			t.Fatalf("FloatMaxRank(64, %d) failed", flags)
		}
		negZ64, _ := FloatNegZeroRank(64, flags)
		posZ64, _ := FloatPosZeroRank(64, flags)
		if posZ64 != negZ64+1 {
			t.Fatalf("f64 flags=%d: posZero(%d) != negZero(%d)+1", flags, posZ64, negZ64)
		}
		if f, ok := RankToFloat64(negZ64, flags); !ok || math.Float64bits(f) != f64SignBit {
			t.Fatalf("f64 flags=%d: negZero rank decoded to %x", flags, math.Float64bits(f))
		}
		if f, ok := RankToFloat64(posZ64, flags); !ok || math.Float64bits(f) != 0 {
			t.Fatalf("f64 flags=%d: posZero rank decoded to %x", flags, math.Float64bits(f))
		}
		if _, ok := RankToFloat64(maxR64+1, flags); ok {
			t.Fatalf("f64 flags=%d: rank max+1 unexpectedly succeeded", flags)
		}

		probes64 := []uint64{0, 1, 2, negZ64 - 2, negZ64 - 1, negZ64, posZ64, posZ64 + 1, posZ64 + 2, maxR64 - 2, maxR64 - 1, maxR64}
		if flags&FloatSubnormal != 0 {
			var infOff uint64
			if flags&FloatInf != 0 {
				infOff = 1
			}
			negTrans := infOff + f64NormalCnt
			posTrans := posZ64 + f64SubCnt
			probes64 = append(probes64, negTrans-1, negTrans, posTrans, posTrans+1)
		}
		for range 512 {
			probes64 = append(probes64, rng.Uint64N(maxR64+1))
		}
		slices.Sort(probes64)
		probes64 = slices.Compact(probes64)

		var prev64 uint64
		hasPrev = false
		for _, r := range probes64 {
			v, ok := RankToFloat64(r, flags)
			if !ok {
				t.Fatalf("f64 flags=%d rank=%d decode failed", flags, r)
			}
			gotR, ok := Float64ToRank(v, flags)
			if !ok || gotR != r {
				t.Fatalf("f64 flags=%d rank=%d -> %v (%016x) -> rank=%d ok=%v", flags, r, v, math.Float64bits(v), gotR, ok)
			}
			u := math.Float64bits(v)
			if !IsCanonicalFloat64Bits(u) {
				t.Fatalf("f64 flags=%d rank=%d produced non-canonical bits %016x", flags, r, u)
			}
			if _, wr, wok := ValidateFloat64WireBits(u, flags, 0, maxR64); !wok || wr != r {
				t.Fatalf("f64 ValidateFloat64WireBits failed for rank %d", r)
			}
			if hasPrev && !math.IsNaN(v) {
				if !ieee64TotalLess(prev64, u) {
					t.Fatalf("f64 total order violated for flags=%d: %016x >= %016x at rank %d", flags, prev64, u, r)
				}
			}
			prev64 = u
			hasPrev = true
		}
	}
}

func ieee32TotalLess(a, b uint32) bool {
	return ieee32OrderKey(a) < ieee32OrderKey(b)
}

func ieee32OrderKey(u uint32) uint32 {
	if u&f32SignBit != 0 {
		return ^u
	}
	return u | f32SignBit
}

func ieee64TotalLess(a, b uint64) bool {
	return ieee64OrderKey(a) < ieee64OrderKey(b)
}

func ieee64OrderKey(u uint64) uint64 {
	if u&f64SignBit != 0 {
		return ^u
	}
	return u | f64SignBit
}

func TestAlphabetMixedRadixBijectionLaws(t *testing.T) {
	byteAlphas := []ByteAlphabet{
		FullByteAlphabet(),
		ByteRangeAlphabet('a', 'f'),
		ByteRangeAlphabet(0x42, 0x42),
		CustomByteAlphabet([]byte{'z', 'a', 'z', 'm', 0x00, 0xFF}),
	}
	for _, alpha := range byteAlphas {
		base := alpha.Len()
		if got := alpha.At(0); got != alpha.Target() {
			t.Fatalf("At(0)=%x != Target()=%x", got, alpha.Target())
		}
		for i := range base {
			b := alpha.At(i)
			if !alpha.Contains(b) {
				t.Fatalf("Contains(%x) false", b)
			}
			idx, ok := alpha.IndexOf(b)
			if !ok || idx != i {
				t.Fatalf("IndexOf(%x)=(%d,%v), want (%d,true)", b, idx, ok, i)
			}
		}
		for length := 0; length <= 3; length++ {
			card, ok := PowCard(base, length)
			if !ok {
				continue
			}
			step := uint64(1)
			if card > 257 {
				step = card / 257
			}
			for r := uint64(0); r < card; r += step {
				bs, ok := alpha.DecodeBytesRank(length, r)
				if !ok || len(bs) != length {
					t.Fatalf("DecodeBytesRank(%d,%d) failed", length, r)
				}
				gotR, ok := alpha.EncodeBytesRank(bs)
				if !ok || gotR != r {
					t.Fatalf("EncodeBytesRank round-trip mismatch: got (%d,%v) want (%d,true)", gotR, ok, r)
				}
			}
			if _, ok := alpha.DecodeBytesRank(length, card); ok {
				t.Fatalf("DecodeBytesRank accepted out-of-range rank %d", card)
			}
		}
	}

	runeAlphas := []RuneAlphabet{
		UTF8Alphabet(),
		AdversarialUTF8Alphabet(),
		ASCIIAlphabet(),
		CustomRuneAlphabet("αβγaβ"),
		CustomRuneAlphabet("x"),
	}
	for _, alpha := range runeAlphas {
		base := alpha.Len()
		if !alpha.Contains(alpha.Target()) {
			t.Fatalf("rune alphabet missing its own target %U", alpha.Target())
		}
		// Negative Contains controls: surrogates and out-of-domain runes must return false.
		if alpha.Contains(0xD800) || alpha.Contains(-1) || alpha.Contains(0x110000) {
			t.Fatalf("rune alphabet mode=%d accepted illegal scalar", alpha.Mode)
		}
		if alpha.Mode == RuneModeASCII && alpha.Contains('λ') {
			t.Fatalf("ASCII alphabet accepted non-ASCII rune")
		}
		if alpha.Mode == RuneModeCustom && alpha.Contains('!') {
			t.Fatalf("custom rune alphabet accepted non-member rune")
		}
		// Spot-check At <-> IndexOf across boundaries.
		idxs := []uint64{0, base / 2, base - 1}
		if base > 3 {
			idxs = append(idxs, 1, base-2)
		}
		for _, i := range idxs {
			r := alpha.At(i)
			if !alpha.Contains(r) || !utf8.ValidRune(r) {
				t.Fatalf("At(%d)=%U invalid or not contained", i, r)
			}
			gotI, ok := alpha.IndexOf(r)
			if !ok || gotI != i {
				t.Fatalf("IndexOf(%U)=(%d,%v), want (%d,true)", r, gotI, ok, i)
			}
		}
		for length := 0; length <= 2; length++ {
			card, ok := PowCard(base, length)
			if !ok {
				continue
			}
			step := uint64(1)
			if card > 128 {
				step = card / 128
			}
			for r := uint64(0); r < card; r += step {
				s, ok := alpha.DecodeRunesRank(length, r)
				if !ok || utf8.RuneCountInString(s) != length || !utf8.ValidString(s) {
					t.Fatalf("DecodeRunesRank(%d,%d) invalid", length, r)
				}
				gotR, ok := alpha.EncodeRunesRank(s)
				if !ok || gotR != r {
					t.Fatalf("EncodeRunesRank round-trip mismatch: got (%d,%v) want (%d,true)", gotR, ok, r)
				}
			}
			if _, ok := alpha.DecodeRunesRank(length, card); ok {
				t.Fatalf("DecodeRunesRank accepted out-of-range rank %d", card)
			}
		}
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

		nodes, balanced := BuildSpanTree(events)
		if !balanced {
			t.Fatalf("trial %d: generated valid stream had unbalanced span tree", trial)
		}
		assertSpanTreeOracle(t, trial, events, nodes, isPrefix)

		tok := Token{Target: target, IsPrefix: isPrefix, Events: events}
		encoded := EncodeToken(tok)
		decoded, err := DecodeToken(encoded)
		if err != nil {
			t.Fatalf("trial %d: DecodeToken failed: %v", trial, err)
		}
		if decoded.Target != tok.Target || decoded.IsPrefix != tok.IsPrefix || !EqualEvents(decoded.Events, tok.Events) {
			t.Fatalf("trial %d: token round-trip mismatch", trial)
		}
		// Encoding is deterministic and canonical across re-encode.
		if reencoded := EncodeToken(decoded); reencoded != encoded {
			t.Fatalf("trial %d: re-encoded token differed", trial)
		}
		if TapeDigest(decoded.Events) != TapeDigest(tok.Events) {
			t.Fatalf("trial %d: TapeDigest mismatch after round-trip", trial)
		}
	}
}

func assertSpanTreeOracle(t *testing.T, trial int, events []Event, nodes []SpanNode, isPrefix bool) {
	t.Helper()
	// Independent reference stack-walk oracle producing exact expected []SpanNode.
	want := []SpanNode{{
		Kind:   SpanRoot,
		Tag:    "",
		Parent: -1,
		Depth:  0,
		Start:  0,
		End:    len(events),
		Open:   false,
	}}
	stack := []int{0}
	for i, ev := range events {
		switch ev.Kind {
		case EvPushSpan:
			parent := stack[len(stack)-1]
			idx := len(want)
			want = append(want, SpanNode{
				Kind:   ev.SpanKind,
				Tag:    ev.Tag,
				Parent: parent,
				Depth:  len(stack),
				Start:  i,
				End:    len(events),
				Open:   true,
			})
			want[parent].Children = append(want[parent].Children, idx)
			stack = append(stack, idx)
		case EvPopSpan:
			if len(stack) <= 1 {
				t.Fatalf("trial %d: unexpected unbalanced PopSpan at %d", trial, i)
			}
			top := stack[len(stack)-1]
			want[top].End = i + 1
			want[top].Open = false
			stack = stack[:len(stack)-1]
		}
	}
	if !isPrefix && len(stack) != 1 {
		t.Fatalf("trial %d: complete stream left %d unclosed spans", trial, len(stack)-1)
	}
	if !reflect.DeepEqual(nodes, want) {
		t.Fatalf("trial %d: BuildSpanTree mismatch:\ngot:  %+v\nwant: %+v", trial, nodes, want)
	}
}

func genValidEventStream(rng *rand.Rand, allowOpen bool, maxOps int) []Event {
	var out []Event
	depth := 0
	n := rng.IntN(maxOps + 1)
	for range n {
		choice := rng.IntN(10)
		switch choice {
		case 0:
			sk := SpanKind(1 + rng.IntN(7))
			tag := ""
			if rng.IntN(2) == 0 {
				tag = "tag_" + string(rune('a'+rng.IntN(26)))
			}
			out = append(out, PushSpanEvent(sk, tag))
			depth++
		case 1:
			if depth > 0 {
				out = append(out, PopSpanEvent())
				depth--
			}
		case 2:
			out = append(out, BoolEvent(rng.IntN(2) == 1))
		case 3:
			out = append(out, IntEvent(int64(rng.Uint64())))
		case 4:
			out = append(out, UintEvent(rng.Uint64()))
		case 5:
			f := math.Float32frombits(rng.Uint32())
			out = append(out, Float32Event(f))
		case 6:
			f := math.Float64frombits(rng.Uint64())
			out = append(out, Float64Event(f))
		case 7:
			out = append(out, ChoiceEvent(rng.Uint64N(64)))
		case 8:
			bl := rng.IntN(8)
			buf := make([]byte, bl)
			for i := range buf {
				buf[i] = byte(rng.Uint32())
			}
			out = append(out, BytesEvent(buf))
		case 9:
			rl := rng.IntN(6)
			rs := make([]rune, rl)
			for i := range rs {
				r := rune(rng.IntN(int(maxScalar) + 1))
				if r >= surrogateLo && r <= surrogateHi {
					r = 'a'
				}
				rs[i] = r
			}
			out = append(out, RunesEvent(string(rs)))
		}
	}
	if !allowOpen {
		for depth > 0 {
			out = append(out, PopSpanEvent())
			depth--
		}
	}
	return out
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
		// Any accepted token must re-encode cleanly and round-trip identically.
		reenc := EncodeToken(tok)
		tok2, err := DecodeToken(reenc)
		if err != nil {
			t.Fatalf("re-encoded accepted token failed decode: %v", err)
		}
		if tok2.Target != tok.Target || tok2.IsPrefix != tok.IsPrefix || !EqualEvents(tok2.Events, tok.Events) {
			t.Fatalf("round-trip mismatch after DecodeToken -> EncodeToken -> DecodeToken")
		}
		if _, balanced := BuildSpanTree(tok.Events); !balanced {
			t.Fatalf("DecodeToken accepted unbalanced span stream")
		}
	})
}
