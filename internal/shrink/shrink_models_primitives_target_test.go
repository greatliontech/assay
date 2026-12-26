package shrink

import (
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

func TestShrinkPrimitivesAndFloatPrecisionHalving(t *testing.T) {
	// 1. Choice skips zero-weight arms and handles branch arm switch cleanly.
	choiceTape := Tape{
		Events: []ir.Event{
			ir.ChoiceEvent(3),
			ir.PushSpanEvent(ir.SpanBranch, "3"),
			ir.IntEvent(99),
			ir.PopSpanEvent(),
		},
		Meta: []EventMeta{ChoiceMeta([]uint32{0, 1, 0, 1}), {}, IntMeta(0, 100, 0), {}},
	}
	resChoice := Shrink(choiceTape, Config{Budget: 100}, func(cand Tape) EvalResult {
		if cand.Events[0].UintVal == 0 || cand.Events[0].UintVal == 2 {
			t.Fatalf("Choice shrink tried zero-weight arm %d", cand.Events[0].UintVal)
		}
		r := newRecReplay(cand)
		arm := r.Choice([]uint32{0, 1, 0, 1})
		r.push(ir.SpanBranch, strconv.Itoa(arm), EventMeta{})
		_ = r.Int(0, 100, 0)
		r.pop()
		return EvalResult{Accepted: true, Recorded: r.out}
	})
	if resChoice.Best.Events[0].UintVal != 1 {
		t.Fatalf("Choice shrunk to %d, want 1", resChoice.Best.Events[0].UintVal)
	}

	// 2. Float64 & Float32 precision halving, exponent halving, subnormal, negative, NaN & +/-Inf.
	flagsAll := ir.FloatSubnormal | ir.FloatInf | ir.FloatNaN
	max64, _ := ir.FloatMaxRank(64, flagsAll)
	fMant := Tape{
		Events: []ir.Event{ir.Float64Event(1.734567890123456)},
		Meta:   []EventMeta{FloatMeta(flagsAll, 0, max64)},
	}
	resMant := Shrink(fMant, Config{Budget: 20}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		if !math.IsNaN(x) && x >= 1.5 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float64frombits(resMant.Best.Events[0].UintVal); got != 1.5 {
		t.Fatalf("Float64 mantissa halving produced %g (trials=%d), want 1.5", got, resMant.Trials)
	}

	resULP := Shrink(fMant, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		if x > 1.0 && x < 2.0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got, want := math.Float64frombits(resULP.Best.Events[0].UintVal), math.Nextafter(1.0, 2.0); got != want {
		t.Fatalf("Float64 open-interval shrink produced %g, want %g", got, want)
	}

	fExp := Tape{
		Events: []ir.Event{ir.Float64Event(-1e200)},
		Meta:   []EventMeta{FloatMeta(flagsAll, 0, max64)},
	}
	resExp := Shrink(fExp, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		if !math.IsNaN(x) && math.Abs(x) >= 10.0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float64frombits(resExp.Best.Events[0].UintVal); got != 10.0 {
		t.Fatalf("Float64 exponent+mirror+int shrink produced %g, want 10", got)
	}

	fExpOnly := Tape{
		Events: []ir.Event{ir.Float64Event(math.Ldexp(1.5, 500))},
		Meta:   []EventMeta{FloatMeta(flagsAll, 0, max64)},
	}
	resExpOnly := Shrink(fExpOnly, Config{Budget: 30}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		if !math.IsNaN(x) && x >= 1.5 && (x != math.Trunc(x) || x >= math.Ldexp(1, 500)) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float64frombits(resExpOnly.Best.Events[0].UintVal); got != 1.5 {
		t.Fatalf("Float64 exponent halving produced %g (trials=%d), want 1.5", got, resExpOnly.Trials)
	}
	// Tight-budget shrinkFloatExponent binary-search mutant killer: Ldexp(1.5, 500) -> Ldexp(1.5, 100) in Budget=16.
	resExpBS := Shrink(fExpOnly, Config{Budget: 16}, func(cand Tape) EvalResult {
		x := math.Float64frombits(cand.Events[0].UintVal)
		const mantMask uint64 = 0x000fffffffffffff
		if !math.IsNaN(x) && x >= math.Ldexp(1.5, 100) && (math.Float64bits(x)&mantMask) == 0x0008000000000000 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if got := math.Float64frombits(resExpBS.Best.Events[0].UintVal); got != math.Ldexp(1.5, 100) {
		t.Fatalf("tight-budget Float64 exponent binary search produced %g (trials=%d), want %g",
			got, resExpBS.Trials, math.Ldexp(1.5, 100))
	}
	// Trailing-zero active mantissa width halving (float64 1.75, 1.625+2^-52, and float32 1.75):
	// under tight budget with non-integer predicate, ONLY active-width shrinkFloatMantissa reaches 1.5!
	for _, startF := range []float64{1.75, 1.625 + math.Ldexp(1, -52)} {
		resTZ := Shrink(Tape{
			Events: []ir.Event{ir.Float64Event(startF)},
			Meta:   []EventMeta{FloatMeta(flagsAll, 0, max64)},
		}, Config{Budget: 8}, func(cand Tape) EvalResult {
			x := math.Float64frombits(cand.Events[0].UintVal)
			return EvalResult{Accepted: !math.IsNaN(x) && x >= 1.5 && x != math.Trunc(x)}
		})
		if got := math.Float64frombits(resTZ.Best.Events[0].UintVal); got != 1.5 {
			t.Fatalf("Float64 active mantissa halving(%g) produced %g (trials=%d), want 1.5", startF, got, resTZ.Trials)
		}
	}
	max32All, _ := ir.FloatMaxRank(32, flagsAll)
	for _, startF32 := range []float32{1.75, float32(1.625 + math.Ldexp(1, -23))} {
		resTZ32 := Shrink(Tape{
			Events: []ir.Event{ir.Float32Event(startF32)},
			Meta:   []EventMeta{FloatMeta(flagsAll, 0, max32All)},
		}, Config{Budget: 8}, func(cand Tape) EvalResult {
			x := math.Float32frombits(uint32(cand.Events[0].UintVal))
			return EvalResult{Accepted: !math.IsNaN(float64(x)) && x >= 1.5 && x != float32(math.Trunc(float64(x)))}
		})
		if got := math.Float32frombits(uint32(resTZ32.Best.Events[0].UintVal)); got != 1.5 {
			t.Fatalf("Float32 active mantissa halving(%g) produced %g (trials=%d), want 1.5", startF32, got, resTZ32.Trials)
		}
	}
	resExpBS32 := Shrink(Tape{
		Events: []ir.Event{ir.Float32Event(float32(math.Ldexp(1.5, 100)))},
		Meta:   []EventMeta{FloatMeta(flagsAll, 0, max32All)},
	}, Config{Budget: 16}, func(cand Tape) EvalResult {
		x := math.Float32frombits(uint32(cand.Events[0].UintVal))
		if !math.IsNaN(float64(x)) && x >= float32(math.Ldexp(1.5, 20)) && (math.Float32bits(x)&0x007fffff) == 0x00400000 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if got := math.Float32frombits(uint32(resExpBS32.Best.Events[0].UintVal)); got != float32(math.Ldexp(1.5, 20)) {
		t.Fatalf("tight-budget Float32 exponent binary search produced %g (trials=%d), want %g",
			got, resExpBS32.Trials, float32(math.Ldexp(1.5, 20)))
	}
	// Sub-1.0 float (curExp <= expBias) and subnormal float (curExp == 0) + negative range (curR < tgtR).
	fSmall := Tape{
		Events: []ir.Event{ir.Float64Event(0.75)},
		Meta:   []EventMeta{FloatMeta(flagsAll, 0, max64)},
	}
	resSmall := Shrink(fSmall, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		if !math.IsNaN(x) && x >= 0.125 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float64frombits(resSmall.Best.Events[0].UintVal); got != 0.125 {
		t.Fatalf("Float64 sub-1.0 shrink produced %g, want 0.125", got)
	}
	// Subnormal float shrink (curExp == 0).
	fSub := Tape{
		Events: []ir.Event{ir.Float64Event(math.Float64frombits(100))},
		Meta:   []EventMeta{FloatMeta(flagsAll, 0, max64)},
	}
	resSub := Shrink(fSub, Config{Budget: 50}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		if x > 0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float64bits(math.Float64frombits(resSub.Best.Events[0].UintVal)); got != 1 {
		t.Fatalf("Float64 subnormal shrink bits = %d, want 1", got)
	}
	// Negative range [-100, -1] (tgtF = -1.0, curF = -50.5 -> positive mirror skipped, shrinks toward -1.0).
	loNeg, hiNeg, _ := ir.Float64RangeBounds(-100.0, -1.0, 0)
	fNegRng := Tape{
		Events: []ir.Event{ir.Float64Event(-50.5)},
		Meta:   []EventMeta{FloatMeta(0, loNeg, hiNeg)},
	}
	resNegRng := Shrink(fNegRng, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(0, loNeg, hiNeg)
		if x <= -5.0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float64frombits(resNegRng.Best.Events[0].UintVal); got != -5.0 {
		t.Fatalf("Float64 negative range shrink produced %g, want -5.0", got)
	}

	max32, _ := ir.FloatMaxRank(32, flagsAll)
	f32 := Tape{
		Events: []ir.Event{ir.Float32Event(float32(1.734567))},
		Meta:   []EventMeta{FloatMeta(flagsAll, 0, max32)},
	}
	res32 := Shrink(f32, Config{Budget: 20}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float32(flagsAll, 0, max32)
		if !math.IsNaN(float64(x)) && x >= 1.5 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if got := math.Float32frombits(uint32(res32.Best.Events[0].UintVal)); got != 1.5 {
		t.Fatalf("Float32 mantissa halving produced %g (trials=%d), want 1.5", got, res32.Trials)
	}

	fNaN := Tape{
		Events: []ir.Event{ir.Float64Event(math.NaN())},
		Meta:   []EventMeta{FloatMeta(flagsAll, 0, max64)},
	}
	// Verify NaN skips integer/exponent/mantissa probes: trial 1 is tgt (+0.0) and trial 2 MUST be exact
	// dense-rank midpoint (NOT exponent-halved 1.5 from mutating NaN bits!).
	posZ64, _ := ir.FloatPosZeroRank(64, flagsAll)
	wantMidNaN, _ := ir.RankToFloat64(midpointUint64(posZ64, max64), flagsAll)
	var nanProbes []float64
	resNaN := Shrink(fNaN, Config{Budget: 100}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		nanProbes = append(nanProbes, x)
		if math.IsNaN(x) {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if !math.IsNaN(math.Float64frombits(resNaN.Best.Events[0].UintVal)) {
		t.Fatalf("NaN-only predicate did not preserve NaN")
	}
	if len(nanProbes) < 2 || nanProbes[0] != 0 || nanProbes[1] != wantMidNaN {
		t.Fatalf("NaN did not skip precision-halving probes: probes[:2]=%v, want [0 %v]", nanProbes[:min(2, len(nanProbes))], wantMidNaN)
	}

	fInf := Tape{
		Events: []ir.Event{ir.Float64Event(math.Inf(+1))},
		Meta:   []EventMeta{FloatMeta(flagsAll, 0, max64)},
	}
	infRank, _ := ir.Float64ToRank(math.Inf(+1), flagsAll)
	wantMidInf, _ := ir.RankToFloat64(midpointUint64(posZ64, infRank), flagsAll)
	var infProbes []float64
	resInf := Shrink(fInf, Config{Budget: 300}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(flagsAll, 0, max64)
		infProbes = append(infProbes, x)
		if !math.IsNaN(x) && x >= 100.0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if len(infProbes) < 2 || infProbes[0] != 0 || infProbes[1] != wantMidInf {
		t.Fatalf("+Inf did not skip precision-halving probes: probes[:2]=%v, want [0 %v]", infProbes[:min(2, len(infProbes))], wantMidInf)
	}
	if got := math.Float64frombits(resInf.Best.Events[0].UintVal); got != 100.0 {
		t.Fatalf("+Inf shrink produced %g, want 100", got)
	}

	// Tight-budget shrinkFloatAt mutant killers:
	// (a) Trunc probe: [64.0, 127.0] has curExp == tgtExp so exponent halving skips; Trunc(100.75)=100.0 hits on trial 2!
	loT, hiT, _ := ir.Float64RangeBounds(64.0, 127.0, 0)
	resTrunc := Shrink(Tape{
		Events: []ir.Event{ir.Float64Event(100.75)},
		Meta:   []EventMeta{FloatMeta(0, loT, hiT)},
	}, Config{Budget: 4}, func(cand Tape) EvalResult {
		x := math.Float64frombits(cand.Events[0].UintVal)
		return EvalResult{Accepted: x == 100.75 || (x >= 100.0 && x == math.Trunc(x))}
	})
	if got := math.Float64frombits(resTrunc.Best.Events[0].UintVal); got != 100.0 {
		t.Fatalf("tight-budget Float Trunc probe produced %g (trials=%d), want 100.0", got, resTrunc.Trials)
	}

	// (b) Exact integer binary search: 1000000.0 failing x >= 12345 && x == Trunc(x) -> 12345.0 in Budget=45.
	loIB, hiIB, _ := ir.Float64RangeBounds(0.0, 2000000.0, 0)
	resIntBS := Shrink(Tape{
		Events: []ir.Event{ir.Float64Event(1000000.0)},
		Meta:   []EventMeta{FloatMeta(0, loIB, hiIB)},
	}, Config{Budget: 45}, func(cand Tape) EvalResult {
		x := math.Float64frombits(cand.Events[0].UintVal)
		return EvalResult{Accepted: x >= 12345.0 && x == math.Trunc(x)}
	})
	if got := math.Float64frombits(resIntBS.Best.Events[0].UintVal); got != 12345.0 {
		t.Fatalf("tight-budget Float exact integer binary search produced %g (trials=%d), want 12345.0", got, resIntBS.Trials)
	}

	// 3. Bytes sequence shrinking: length, element, dedup (both directions), simultaneous equal-byte, adjacent swap.
	bAlpha := ir.ByteRangeAlphabet('a', 'z')
	bTape := Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("xxxxxxxxzy"))},
		Meta:   []EventMeta{BytesMeta(2, 20, &bAlpha)},
	}
	resB := Shrink(bTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		b := r.Bytes(2, 20, &bAlpha)
		hasF, hasD := false, false
		for _, ch := range b {
			if ch >= 'f' && !hasF {
				hasF = true
			} else if ch >= 'd' {
				hasD = true
			}
		}
		if hasF && hasD {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if string(resB.Best.Events[0].BytesVal) != "df" {
		t.Fatalf("Bytes sequence shrink produced %q, want \"df\"", resB.Best.Events[0].BytesVal)
	}
	for _, start := range []string{"ed", "de"} {
		bDed := Tape{
			Events: []ir.Event{ir.BytesEvent([]byte(start))},
			Meta:   []EventMeta{BytesMeta(2, 2, &bAlpha)},
		}
		resBDed := Shrink(bDed, Config{Budget: 200}, func(cand Tape) EvalResult {
			r := newRecReplay(cand)
			b := r.Bytes(2, 2, &bAlpha)
			if string(b) == start || (len(b) == 2 && b[0] == b[1] && b[0] >= 'c') {
				return EvalResult{Accepted: true, Recorded: r.out}
			}
			return EvalResult{}
		})
		if string(resBDed.Best.Events[0].BytesVal) != "cc" {
			t.Fatalf("Bytes dedup(%q) produced %q, want \"cc\"", start, resBDed.Best.Events[0].BytesVal)
		}
	}
	// Bytes equal-byte direct to target: "zz" failing iff b[0]==b[1] -> "aa".
	resBAll := Shrink(Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("zz"))},
		Meta:   []EventMeta{BytesMeta(2, 2, &bAlpha)},
	}, Config{Budget: 100}, func(cand Tape) EvalResult {
		b := cand.Events[0].BytesVal
		return EvalResult{Accepted: len(b) == 2 && b[0] == b[1]}
	})
	if string(resBAll.Best.Events[0].BytesVal) != "aa" {
		t.Fatalf("Bytes equal-byte direct target produced %q, want \"aa\"", resBAll.Best.Events[0].BytesVal)
	}
	// Bytes swap-only mutant killer: "za" -> "az" when only {"za","az"} fail.
	resBSwap := Shrink(Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("za"))},
		Meta:   []EventMeta{BytesMeta(2, 2, &bAlpha)},
	}, Config{Budget: 100}, func(cand Tape) EvalResult {
		s := string(cand.Events[0].BytesVal)
		return EvalResult{Accepted: s == "za" || s == "az"}
	})
	if string(resBSwap.Best.Events[0].BytesVal) != "az" {
		t.Fatalf("Bytes adjacent swap-only produced %q, want \"az\"", resBSwap.Best.Events[0].BytesVal)
	}
	// shrinkSliceLen resync from normalized Recorded: once Recorded shortens "abcdefgh" to "xx" (len 2),
	// shrinkSliceLen MUST NOT keep slicing stale pre-normalization length-3/4/5/6 prefixes!
	seenNorm := false
	resNormLen := Shrink(Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("abcdefgh"))},
	}, Config{Budget: 30}, func(cand Tape) EvalResult {
		b := cand.Events[0].BytesVal
		if seenNorm && len(b) > 2 {
			t.Fatalf("shrinkSliceLen sliced stale pre-normalization sequence after Recorded shortened to len 2: %q", b)
		}
		if len(b) == 4 {
			seenNorm = true
			return EvalResult{
				Accepted: true,
				Recorded: Tape{Events: []ir.Event{ir.BytesEvent([]byte("xx"))}},
			}
		}
		return EvalResult{}
	})
	if !seenNorm || string(resNormLen.Best.Events[0].BytesVal) != "xx" {
		t.Fatalf("shrinkSliceLen normalization resync failed: seen=%v best=%q", seenNorm, resNormLen.Best.Events[0].BytesVal)
	}
	// shrinkSliceLen break guard when Recorded preserves length (no spin when adaptive replay pads back).
	resPadBreak := Shrink(Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("zzzz"))},
	}, Config{Budget: 30}, func(cand Tape) EvalResult {
		b := cand.Events[0].BytesVal
		if len(b) == 2 {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{Events: []ir.Event{ir.BytesEvent([]byte("yyyy"))}},
			}
		}
		return EvalResult{}
	})
	if string(resPadBreak.Best.Events[0].BytesVal) != "yyyy" {
		t.Fatalf("shrinkSliceLen same-length Recorded normalization got %q, want \"yyyy\"", resPadBreak.Best.Events[0].BytesVal)
	}

	// 4. Runes sequence shrinking (UTF8 multi-byte & <'a' runes, Custom alphabet, dedup, simultaneous equal-rune, swap).
	u8 := ir.UTF8Alphabet()
	rTape := Tape{
		Events: []ir.Event{ir.RunesEvent("😀😀😀😀Ωβ")},
		Meta:   []EventMeta{RunesMeta(2, 20, &u8)},
	}
	resR := Shrink(rTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		s := r.Runes(2, 20, &u8)
		rs := []rune(s)
		hasF, hasC := false, false
		for _, ch := range rs {
			if ch >= 'f' && !hasF {
				hasF = true
			} else if ch >= 'c' {
				hasC = true
			}
		}
		if hasF && hasC {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resR.Best.Events[0].StrVal != "cf" {
		t.Fatalf("Runes UTF8 shrink produced %q, want \"cf\"", resR.Best.Events[0].StrVal)
	}
	// Runes with codepoints < 'a' (e.g. "AB" -> runeShrinkOrder(r < tgt)) & swap "aA" vs "Aa".
	resRLow := Shrink(Tape{
		Events: []ir.Event{ir.RunesEvent("AB")},
		Meta:   []EventMeta{RunesMeta(2, 2, &u8)},
	}, Config{Budget: 200}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		s := r.Runes(2, 2, &u8)
		rs := []rune(s)
		if len(rs) == 2 && (rs[0] < 'a' || rs[1] < 'a') {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resRLow.Best.Events[0].StrVal != "a`" {
		t.Fatalf("Runes <'a' shrink produced %q, want \"a`\"", resRLow.Best.Events[0].StrVal)
	}
	// Custom RuneAlphabet dedup (both directions) + simultaneous equal-rune + direct-to-target.
	rCust := ir.CustomRuneAlphabet("zyxwv")
	for _, start := range []string{"vw", "wv"} {
		rDed := Tape{
			Events: []ir.Event{ir.RunesEvent(start)},
			Meta:   []EventMeta{RunesMeta(2, 2, &rCust)},
		}
		resRDed := Shrink(rDed, Config{Budget: 200}, func(cand Tape) EvalResult {
			r := newRecReplay(cand)
			s := r.Runes(2, 2, &rCust)
			rs := []rune(s)
			if s == start || (len(rs) == 2 && rs[0] == rs[1] && rs[0] != 'z') {
				return EvalResult{Accepted: true, Recorded: r.out}
			}
			return EvalResult{}
		})
		if resRDed.Best.Events[0].StrVal != "yy" {
			t.Fatalf("Runes dedup(%q) produced %q, want \"yy\"", start, resRDed.Best.Events[0].StrVal)
		}
	}
	resRAll := Shrink(Tape{
		Events: []ir.Event{ir.RunesEvent("vv")},
		Meta:   []EventMeta{RunesMeta(2, 2, &rCust)},
	}, Config{Budget: 100}, func(cand Tape) EvalResult {
		rs := []rune(cand.Events[0].StrVal)
		return EvalResult{Accepted: len(rs) == 2 && rs[0] == rs[1]}
	})
	if resRAll.Best.Events[0].StrVal != "zz" {
		t.Fatalf("Runes equal-rune direct target produced %q, want \"zz\"", resRAll.Best.Events[0].StrVal)
	}
	// Runes swap-only mutant killer: "za" -> "az" when only {"za","az"} fail.
	resRSwap := Shrink(Tape{
		Events: []ir.Event{ir.RunesEvent("za")},
		Meta:   []EventMeta{RunesMeta(2, 2, &u8)},
	}, Config{Budget: 100}, func(cand Tape) EvalResult {
		s := cand.Events[0].StrVal
		return EvalResult{Accepted: s == "za" || s == "az"}
	})
	if resRSwap.Best.Events[0].StrVal != "az" {
		t.Fatalf("Runes adjacent swap-only produced %q, want \"az\"", resRSwap.Best.Events[0].StrVal)
	}
}

func TestTargetSchedulerAnnealingRoundRobinAndStructuralMutations(t *testing.T) {
	rng := rand.New(rand.NewPCG(4242, 8484))
	ts := NewTargetScheduler(TargetConfig{ArchiveK: 3})

	var sc map[string]float64
	sc = RecordTrialScore(sc, "ignored", math.NaN())
	if sc != nil {
		t.Fatalf("RecordTrialScore(NaN) allocated map")
	}
	sc = RecordTrialScore(sc, "a", 10.0)
	sc = RecordTrialScore(sc, "a", 5.0)
	sc = RecordTrialScore(sc, "a", 25.0)
	sc = RecordTrialScore(sc, "a", math.NaN())
	sc = RecordTrialScore(sc, "neg", math.Inf(-1))
	negZero := math.Copysign(0, -1)
	sc = RecordTrialScore(sc, "z1", negZero)
	sc = RecordTrialScore(sc, "z2", negZero)
	sc = RecordTrialScore(sc, "z2", 0.0)
	if sc["a"] != 25.0 || !math.IsInf(sc["neg"], -1) || math.Signbit(sc["z1"]) || math.Signbit(sc["z2"]) {
		t.Fatalf("RecordTrialScore aggregation = %+v", sc)
	}

	t0 := Tape{Events: []ir.Event{ir.IntEvent(10), ir.IntEvent(10)}, Meta: []EventMeta{IntMeta(0, 1000, 0), IntMeta(0, 1000, 0)}}
	t1 := Tape{Events: []ir.Event{ir.IntEvent(20)}, Meta: []EventMeta{IntMeta(0, 1000, 0)}}
	t2 := Tape{Events: []ir.Event{ir.IntEvent(30), ir.IntEvent(30), ir.IntEvent(30)}, Meta: []EventMeta{IntMeta(0, 1000, 0), IntMeta(0, 1000, 0), IntMeta(0, 1000, 0)}}
	ts.RecordTrial(rng, 0, 100, t0, map[string]float64{"beta": 1.0, "": 5.0})
	ts.RecordTrial(rng, 1, 100, t1, map[string]float64{"alpha": 3.0, "": 5.0}) // same score 5.0, shorter tape -> sorts ahead of t0!
	ts.RecordTrial(rng, 2, 100, t2, map[string]float64{"": 5.0, "alpha": 3.0}) // same score 5.0, longer tape -> sorts after t0!
	if !slices.Equal(ts.Labels(), []string{"", "alpha", "beta"}) {
		t.Fatalf("Labels() = %v, want [\"\" alpha beta]", ts.Labels())
	}
	elites := ts.Elites("")
	if len(elites) != 3 || len(elites[0].Tape.Events) != 1 || len(elites[1].Tape.Events) != 2 || len(elites[2].Tape.Events) != 3 {
		t.Fatalf("equal-score tie-break did not order shorter tapes first: %+v", elites)
	}
	if ts.Elites("unknown") != nil {
		t.Fatalf("Elites(unknown) != nil")
	}
	best := ts.BestTargets()
	best[""] = -999
	if ts.BestTargets()[""] != 5.0 {
		t.Fatalf("BestTargets aliased internal archive")
	}
	// ArchiveK cap = 3 & same-digest score update.
	t3 := Tape{Events: []ir.Event{ir.IntEvent(40)}, Meta: []EventMeta{IntMeta(0, 1000, 0)}}
	ts.RecordTrial(rng, 3, 100, t3, map[string]float64{"": 9.0})
	ts.RecordTrial(rng, 4, 100, t3, map[string]float64{"": 12.0})
	if el := ts.Elites(""); len(el) != 3 || el[0].Score != 12.0 || el[1].Score != 5.0 {
		t.Fatalf("ArchiveK cap / same-digest update failed: %+v", el)
	}

	// Strict round-robin label selection across 6 consecutive Propose calls.
	wantRR := []string{"", "alpha", "beta", "", "alpha", "beta"}
	for i, want := range wantRR {
		cand, lbl, ok := ts.Propose(rng)
		if !ok || lbl != want || len(cand.Events) == 0 {
			t.Fatalf("Propose #%d = (lbl=%q, ok=%v), want (%q, true)", i, lbl, ok, want)
		}
	}

	// Simulated annealing hill-climbing test on [0, 1000]^2.
	sa := NewTargetScheduler(TargetConfig{ArchiveK: 4})
	saRng := rand.New(rand.NewPCG(7777, 9999))
	const totalTrials = 300
	for trial := range totalTrials {
		var cand Tape
		if next, _, ok := sa.NextCandidate(saRng); ok {
			cand = next
		} else {
			cand = Tape{
				Events: []ir.Event{
					ir.IntEvent(int64(saRng.IntN(1001))),
					ir.IntEvent(int64(saRng.IntN(1001))),
				},
				Meta: []EventMeta{IntMeta(0, 1000, 0), IntMeta(0, 1000, 0)},
			}
		}
		x := cand.Events[0].IntVal
		y := cand.Events[1].IntVal
		dist := math.Abs(float64(x-700)) + math.Abs(float64(y-300))
		sa.RecordTrial(saRng, trial, totalTrials, cand, map[string]float64{"peak": -dist})
	}
	if peak := sa.BestTargets()["peak"]; peak < -20.0 {
		t.Fatalf("Target SA failed to hill-climb close to optimum (0): peak = %v", peak)
	}

	// Neighborhood exhaustion fallback on 1-bit Bool tape.
	tiny := NewTargetScheduler(TargetConfig{})
	tiny.RecordTrial(rng, 0, 10, Tape{Events: []ir.Event{ir.BoolEvent(false)}}, map[string]float64{"b": 1})
	tiny.RecordTrial(rng, 1, 10, Tape{Events: []ir.Event{ir.BoolEvent(true)}}, map[string]float64{"b": 2})
	if _, _, ok := tiny.Propose(rng); ok {
		t.Fatalf("exhausted 1-bit Bool neighborhood should signal fallback (ok=false)")
	}

	// Metropolis uphill transition check inside RecordTrial: at temp=1.0 (trial 0 of 100),
	// a small downhill move (10.0 -> 9.9, p ~= 0.99) updates arch.current while BestTargets stays 10.0.
	tsMet := NewTargetScheduler(TargetConfig{ArchiveK: 1})
	metRng := rand.New(rand.NewPCG(1, 2))
	tsMet.RecordTrial(metRng, 0, 100, Tape{Events: []ir.Event{ir.IntEvent(1)}}, map[string]float64{"m": 10.0})
	acceptedUphill := false
	for step := range 20 {
		tsMet.RecordTrial(metRng, 0, 100, Tape{Events: []ir.Event{ir.IntEvent(int64(step + 2))}}, map[string]float64{"m": 9.9})
		if tsMet.archives["m"].current.Score == 9.9 {
			acceptedUphill = true
			break
		}
	}
	if !acceptedUphill || tsMet.BestTargets()["m"] != 10.0 {
		t.Fatalf("RecordTrial did not perform Metropolis AcceptAnneal transition: accepted=%v best=%v", acceptedUphill, tsMet.BestTargets()["m"])
	}
}
