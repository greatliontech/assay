package shrink

import (
	"bytes"
	"math"
	"strings"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

func TestShrinkCoupledDrawsPasses(t *testing.T) {
	// 1. Equal Int group with 3 members separated beyond pairedDeltaWindow (8 intervening draws)
	//    so ONLY shrinkCoupledInts' pairwise fallback (not paired-delta!) can shrink (a, b) together!
	farTape := Tape{
		Events: []ir.Event{
			ir.IntEvent(-200),
			ir.IntEvent(0), ir.IntEvent(0), ir.IntEvent(0), ir.IntEvent(0),
			ir.IntEvent(0), ir.IntEvent(0), ir.IntEvent(0), ir.IntEvent(0),
			ir.IntEvent(-200),
			ir.IntEvent(-200),
		},
	}
	farTape.Meta = make([]EventMeta, len(farTape.Events))
	for i := range farTape.Meta {
		farTape.Meta[i] = IntMeta(-1000, 1000, 0)
	}
	resInt := Shrink(farTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.Int(-1000, 1000, 0)
		for range 8 {
			_ = r.Int(-1000, 1000, 0)
		}
		b := r.Int(-1000, 1000, 0)
		c := r.Int(-1000, 1000, 0)
		if a == b && (a >= 50 || a <= -50) && c == -200 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resInt.Best.Events[0].IntVal != 50 || resInt.Best.Events[9].IntVal != 50 || resInt.Best.Events[10].IntVal != -200 {
		t.Fatalf("coupled Int far pairwise + mirror failed: got (%d,%d,%d), want (50,50,-200)",
			resInt.Best.Events[0].IntVal, resInt.Best.Events[9].IntVal, resInt.Best.Events[10].IntVal)
	}
	// Coupled Int direct-to-target probe (a == b -> (0,0)).
	resInt0 := Shrink(Tape{
		Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(100)},
		Meta:   []EventMeta{IntMeta(0, 200, 0), IntMeta(0, 200, 0)},
	}, Config{Budget: 50}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: cand.Events[0].IntVal == cand.Events[1].IntVal}
	})
	if resInt0.Best.Events[0].IntVal != 0 {
		t.Fatalf("coupled Int direct target got %d, want 0", resInt0.Best.Events[0].IntVal)
	}

	// 2. Equal Uint group (3-way pairwise fallback + direct-to-target).
	uintTape := Tape{
		Events: []ir.Event{ir.UintEvent(500), ir.UintEvent(500), ir.UintEvent(500)},
		Meta:   []EventMeta{UintMeta(0, 1000, 0), UintMeta(0, 1000, 0), UintMeta(0, 1000, 0)},
	}
	resUint := Shrink(uintTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.Uint(0, 1000, 0)
		b := r.Uint(0, 1000, 0)
		c := r.Uint(0, 1000, 0)
		if a == b && a >= 75 && c == 500 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resUint.Best.Events[0].UintVal != 75 || resUint.Best.Events[1].UintVal != 75 {
		t.Fatalf("coupled Uint pairwise failed: got (%d,%d), want (75,75)",
			resUint.Best.Events[0].UintVal, resUint.Best.Events[1].UintVal)
	}
	resUint0 := Shrink(Tape{
		Events: []ir.Event{ir.UintEvent(50), ir.UintEvent(50)},
		Meta:   []EventMeta{UintMeta(0, 100, 0), UintMeta(0, 100, 0)},
	}, Config{Budget: 50}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: cand.Events[0].UintVal == cand.Events[1].UintVal}
	})
	if resUint0.Best.Events[0].UintVal != 0 {
		t.Fatalf("coupled Uint direct target got %d, want 0", resUint0.Best.Events[0].UintVal)
	}

	// 3. Equal Float64 and Float32 groups (with differing member flags intersected, plus direct-to-target & disjoint skip).
	max64, _ := ir.FloatMaxRank(64, 0)
	max64Inf, _ := ir.FloatMaxRank(64, ir.FloatInf)
	f64Tape := Tape{
		Events: []ir.Event{ir.Float64Event(250.5), ir.Float64Event(250.5)},
		Meta:   []EventMeta{FloatMeta(0, 0, max64), FloatMeta(ir.FloatInf, 0, max64Inf)},
	}
	resF64 := Shrink(f64Tape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(0, 0, max64)
		y := r.Float64(ir.FloatInf, 0, max64Inf)
		if x == y && x >= 10.0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if rx := math.Float64frombits(resF64.Best.Events[0].UintVal); rx != 10.0 {
		t.Fatalf("coupled Float64 failed: got %v, want 10", rx)
	}
	// Coupled Float direct target (x == y -> 0.0) & negative float binary search (midpointUint64 hi < lo).
	resF64Neg := Shrink(Tape{
		Events: []ir.Event{ir.Float64Event(-20.0), ir.Float64Event(-20.0)},
		Meta:   []EventMeta{FloatMeta(0, 0, max64), FloatMeta(0, 0, max64)},
	}, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float64(0, 0, max64)
		y := r.Float64(0, 0, max64)
		if x == y && x <= -5.0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if rx := math.Float64frombits(resF64Neg.Best.Events[0].UintVal); rx != -5.0 {
		t.Fatalf("coupled negative Float64 failed: got %v, want -5.0", rx)
	}
	resF64Zero := Shrink(Tape{
		Events: []ir.Event{ir.Float64Event(5.0), ir.Float64Event(5.0)},
		Meta:   []EventMeta{FloatMeta(0, 0, max64), FloatMeta(0, 0, max64)},
	}, Config{Budget: 50}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: cand.Events[0].UintVal == cand.Events[1].UintVal}
	})
	if rx := math.Float64frombits(resF64Zero.Best.Events[0].UintVal); rx != 0 {
		t.Fatalf("coupled Float64 direct zero got %v, want 0", rx)
	}

	max32, _ := ir.FloatMaxRank(32, 0)
	f32Tape := Tape{
		Events: []ir.Event{ir.Float32Event(80.25), ir.Float32Event(80.25)},
		Meta:   []EventMeta{FloatMeta(0, 0, max32), FloatMeta(0, 0, max32)},
	}
	resF32 := Shrink(f32Tape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		x := r.Float32(0, 0, max32)
		y := r.Float32(0, 0, max32)
		if x == y && x >= 4.0 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if math.Float32frombits(uint32(resF32.Best.Events[0].UintVal)) != 4.0 {
		t.Fatalf("coupled Float32 failed: got %v, want 4.0", math.Float32frombits(uint32(resF32.Best.Events[0].UintVal)))
	}

	// 4. Equal Bytes group strictly within alphabet intersection (exercises ddmin + element binary search).
	alpha1 := ir.ByteRangeAlphabet(0x00, 0x7F)
	alpha2 := ir.ByteRangeAlphabet('A', 'Z')
	bTape := Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("BBBBZZ")), ir.BytesEvent([]byte("BBBBZZ"))},
		Meta:   []EventMeta{BytesMeta(1, 20, &alpha1), BytesMeta(2, 20, &alpha2)},
	}
	resB := Shrink(bTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		for _, ch := range cand.Events[1].BytesVal {
			if !alpha2.Contains(ch) {
				t.Fatalf("coupled Bytes proposed illegal byte 0x%02x outside alpha2", ch)
			}
		}
		r := newRecReplay(cand)
		x := r.Bytes(1, 20, &alpha1)
		y := r.Bytes(2, 20, &alpha2)
		if bytes.Equal(x, y) && len(x) >= 2 && x[len(x)-1] >= 'D' {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if string(resB.Best.Events[0].BytesVal) != "AD" || string(resB.Best.Events[1].BytesVal) != "AD" {
		t.Fatalf("coupled Bytes shrunk to (%q,%q), want (\"AD\",\"AD\")", resB.Best.Events[0].BytesVal, resB.Best.Events[1].BytesVal)
	}

	// 5. Equal Runes group strictly within alphabet intersection.
	rAlpha1 := ir.ASCIIAlphabet()
	rAlpha2 := ir.CustomRuneAlphabet("xyz")
	rTape := Tape{
		Events: []ir.Event{ir.RunesEvent("zzzzzz"), ir.RunesEvent("zzzzzz")},
		Meta:   []EventMeta{RunesMeta(1, 20, &rAlpha1), RunesMeta(2, 20, &rAlpha2)},
	}
	resR := Shrink(rTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		for _, ch := range cand.Events[1].StrVal {
			if !rAlpha2.Contains(ch) {
				t.Fatalf("coupled Runes proposed illegal rune %U outside rAlpha2", ch)
			}
		}
		r := newRecReplay(cand)
		x := r.Runes(1, 20, &rAlpha1)
		y := r.Runes(2, 20, &rAlpha2)
		if x == y && len(x) >= 2 && (strings.ContainsRune(x, 'y') || x == "zzzzzz") {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resR.Best.Events[0].StrVal != "yx" && resR.Best.Events[0].StrVal != "xy" {
		t.Fatalf("coupled Runes shrunk to %q, want \"xy\" or \"yx\"", resR.Best.Events[0].StrVal)
	}

	// 6. Acyclic i < j paired-delta transfers (Int diff/sum/negative, Uint diff/sum/upward).
	diffTape := Tape{
		Events: []ir.Event{ir.IntEvent(1000), ir.IntEvent(1050)},
		Meta:   []EventMeta{IntMeta(-10000, 10000, 0), IntMeta(-10000, 10000, 0)},
	}
	resDiff := Shrink(diffTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.Int(-10000, 10000, 0)
		b := r.Int(-10000, 10000, 0)
		if b-a == 50 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resDiff.Best.Events[0].IntVal != 0 || resDiff.Best.Events[1].IntVal != 50 {
		t.Fatalf("Int paired-delta (a-d,b-d) shrunk to (%d,%d), want (0,50)",
			resDiff.Best.Events[0].IntVal, resDiff.Best.Events[1].IntVal)
	}

	// Partial binary-search paired-delta (can only shift down to a>=30, exercising hi/2 loop!).
	resPartial := Shrink(diffTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.Int(-10000, 10000, 0)
		b := r.Int(-10000, 10000, 0)
		if a >= 30 && b-a == 50 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resPartial.Best.Events[0].IntVal != 30 || resPartial.Best.Events[1].IntVal != 80 {
		t.Fatalf("Int partial paired-delta shrunk to (%d,%d), want (30,80)",
			resPartial.Best.Events[0].IntVal, resPartial.Best.Events[1].IntVal)
	}

	negDiffTape := Tape{
		Events: []ir.Event{ir.IntEvent(-1000), ir.IntEvent(-950)},
		Meta:   []EventMeta{IntMeta(math.MinInt64, math.MaxInt64, 0), IntMeta(math.MinInt64, math.MaxInt64, 0)},
	}
	resNegDiff := Shrink(negDiffTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.Int(math.MinInt64, math.MaxInt64, 0)
		b := r.Int(math.MinInt64, math.MaxInt64, 0)
		if b-a == 50 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resNegDiff.Best.Events[0].IntVal != 0 || resNegDiff.Best.Events[1].IntVal != 50 {
		t.Fatalf("negative Int paired-delta shrunk to (%d,%d), want (0,50)",
			resNegDiff.Best.Events[0].IntVal, resNegDiff.Best.Events[1].IntVal)
	}

	uSumTape := Tape{
		Events: []ir.Event{ir.UintEvent(80), ir.UintEvent(40)},
		Meta:   []EventMeta{UintMeta(0, 500, 0), UintMeta(0, 500, 0)},
	}
	resUSum := Shrink(uSumTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.Uint(0, 500, 0)
		b := r.Uint(0, 500, 0)
		if a+b == 120 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resUSum.Best.Events[0].UintVal != 0 || resUSum.Best.Events[1].UintVal != 120 {
		t.Fatalf("Uint paired-delta (a-d,b+d) shrunk to (%d,%d), want (0,120)",
			resUSum.Best.Events[0].UintVal, resUSum.Best.Events[1].UintVal)
	}
	// Upward Uint paired-delta with bHeadroom == 0 edge + partial shift.
	uUpTape := Tape{
		Events: []ir.Event{ir.UintEvent(10), ir.UintEvent(20)},
		Meta:   []EventMeta{UintMeta(0, 500, 100), UintMeta(0, 500, 0)},
	}
	resUUp := Shrink(uUpTape, Config{Budget: 500}, func(cand Tape) EvalResult {
		r := newRecReplay(cand)
		a := r.Uint(0, 500, 100)
		b := r.Uint(0, 500, 0)
		if b-a == 10 {
			return EvalResult{Accepted: true, Recorded: r.out}
		}
		return EvalResult{}
	})
	if resUUp.Best.Events[0].UintVal != 100 || resUUp.Best.Events[1].UintVal != 110 {
		t.Fatalf("Uint upward paired-delta shrunk to (%d,%d), want (100,110)",
			resUUp.Best.Events[0].UintVal, resUUp.Best.Events[1].UintVal)
	}

	// 7. Custom ShrinkTo targets in shrinkIntGroup / shrinkUintGroup (separated beyond
	//    pairedDeltaWindow so shrinkIntGroup/shrinkUintGroup are verified directly, never
	//    drifting away from any member's ShrinkTo target).
	for _, tc := range []struct {
		name              string
		cur, t0, t1, want int64
	}{
		{"same_at_target", 50, 50, 50, 50},
		{"same_above", 80, 50, 50, 50},
		{"same_below", 20, 50, 50, 50},
		{"mixed_between", 50, 20, 80, 50},
		{"mixed_above", 90, 20, 80, 80},
		{"mixed_below", 10, 20, 80, 20},
	} {
		intEvs := make([]ir.Event, 10)
		intMeta := make([]EventMeta, 10)
		uintEvs := make([]ir.Event, 10)
		uintMeta := make([]EventMeta, 10)
		for i := range 10 {
			intEvs[i] = ir.IntEvent(0)
			intMeta[i] = IntMeta(0, 100, 0)
			uintEvs[i] = ir.UintEvent(0)
			uintMeta[i] = UintMeta(0, 100, 0)
		}
		intEvs[0], intEvs[9] = ir.IntEvent(tc.cur), ir.IntEvent(tc.cur)
		intMeta[0], intMeta[9] = IntMeta(0, 100, tc.t0), IntMeta(0, 100, tc.t1)
		resIT := Shrink(Tape{Events: intEvs, Meta: intMeta}, Config{Budget: 100}, func(cand Tape) EvalResult {
			return EvalResult{Accepted: cand.Events[0].IntVal == cand.Events[9].IntVal}
		})
		if resIT.Best.Events[0].IntVal != tc.want || resIT.Best.Events[9].IntVal != tc.want {
			t.Fatalf("coupled Int ShrinkTo %s: got (%d,%d), want (%d,%d)",
				tc.name, resIT.Best.Events[0].IntVal, resIT.Best.Events[9].IntVal, tc.want, tc.want)
		}

		uintEvs[0], uintEvs[9] = ir.UintEvent(uint64(tc.cur)), ir.UintEvent(uint64(tc.cur))
		uintMeta[0], uintMeta[9] = UintMeta(0, 100, uint64(tc.t0)), UintMeta(0, 100, uint64(tc.t1))
		resUT := Shrink(Tape{Events: uintEvs, Meta: uintMeta}, Config{Budget: 100}, func(cand Tape) EvalResult {
			return EvalResult{Accepted: cand.Events[0].UintVal == cand.Events[9].UintVal}
		})
		if resUT.Best.Events[0].UintVal != uint64(tc.want) || resUT.Best.Events[9].UintVal != uint64(tc.want) {
			t.Fatalf("coupled Uint ShrinkTo %s: got (%d,%d), want (%d,%d)",
				tc.name, resUT.Best.Events[0].UintVal, resUT.Best.Events[9].UintVal, tc.want, tc.want)
		}
	}

	// 8. Custom ByteAlphabet shrink order preserved across shrinkCoupledBytes.
	revAlpha := ir.CustomByteAlphabet([]byte{'z', 'y', 'x'})
	resRevB := Shrink(Tape{
		Events: []ir.Event{ir.BytesEvent([]byte("xx")), ir.BytesEvent([]byte("xx"))},
		Meta:   []EventMeta{BytesMeta(2, 2, &revAlpha), BytesMeta(2, 2, &revAlpha)},
	}, Config{Budget: 100}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: bytes.Equal(cand.Events[0].BytesVal, cand.Events[1].BytesVal)}
	})
	if string(resRevB.Best.Events[0].BytesVal) != "zz" || string(resRevB.Best.Events[1].BytesVal) != "zz" {
		t.Fatalf("coupled custom ByteAlphabet shrunk to (%q,%q), want (\"zz\",\"zz\")",
			resRevB.Best.Events[0].BytesVal, resRevB.Best.Events[1].BytesVal)
	}

	// 9. Wire-decoded (Meta == nil) paired-delta MUST NOT accept worse Recorded when adaptive replay clamps a back.
	resClampInt := Shrink(Tape{
		Events: []ir.Event{ir.IntEvent(5), ir.IntEvent(10)},
	}, Config{Budget: 200}, func(cand Tape) EvalResult {
		c := NewReplayCursor(cand.Events)
		a := c.Int(5, 100, 5) // clamps a >= 5!
		b := c.Int(0, 100, 0)
		if b >= 10 {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{Events: []ir.Event{ir.IntEvent(a), ir.IntEvent(b)}},
			}
		}
		return EvalResult{}
	})
	if resClampInt.Best.Events[0].IntVal != 5 || resClampInt.Best.Events[1].IntVal != 10 {
		t.Fatalf("wire-decoded Int paired-delta regressed clamped tape to (%d,%d), want (5,10)",
			resClampInt.Best.Events[0].IntVal, resClampInt.Best.Events[1].IntVal)
	}
	resClampUint := Shrink(Tape{
		Events: []ir.Event{ir.UintEvent(5), ir.UintEvent(10)},
	}, Config{Budget: 200}, func(cand Tape) EvalResult {
		c := NewReplayCursor(cand.Events)
		a := c.Uint(5, 100, 5) // clamps a >= 5!
		b := c.Uint(0, 100, 0)
		if b >= 10 {
			return EvalResult{
				Accepted: true,
				Recorded: Tape{Events: []ir.Event{ir.UintEvent(a), ir.UintEvent(b)}},
			}
		}
		return EvalResult{}
	})
	if resClampUint.Best.Events[0].UintVal != 5 || resClampUint.Best.Events[1].UintVal != 10 {
		t.Fatalf("wire-decoded Uint paired-delta regressed clamped tape to (%d,%d), want (5,10)",
			resClampUint.Best.Events[0].UintVal, resClampUint.Best.Events[1].UintVal)
	}

	// 10. Coupled Float inward subnormal clamping: never widens outside member domain!
	posSub := math.Float64frombits(10)
	negSub := math.Float64frombits(0x800000000000000a)
	minNorm64 := math.Float64frombits(0x0010000000000000)
	loSubPos, hiSubPos, _ := ir.Float64RangeBounds(posSub, 10.0, ir.FloatSubnormal)
	loNormAll, hiNormAll, _ := ir.Float64RangeBounds(-10.0, 10.0, 0)
	resSubPos := Shrink(Tape{
		Events: []ir.Event{ir.Float64Event(5.0), ir.Float64Event(5.0)},
		Meta:   []EventMeta{FloatMeta(ir.FloatSubnormal, loSubPos, hiSubPos), FloatMeta(0, loNormAll, hiNormAll)},
	}, Config{Budget: 200}, func(cand Tape) EvalResult {
		x0 := math.Float64frombits(cand.Events[0].UintVal)
		x1 := math.Float64frombits(cand.Events[1].UintVal)
		if x0 < posSub {
			t.Fatalf("coupled Float proposed %g below member 0 min %g", x0, posSub)
		}
		if _, ok := ir.Float64ToRank(x1, 0); !ok {
			t.Fatalf("coupled Float proposed non-normal %g for member 1 (flags=0)", x1)
		}
		if cand.Events[0].UintVal == cand.Events[1].UintVal && x0 < minNorm64 {
			t.Fatalf("coupled Float widened joint proposal below +minNormal: %g", x0)
		}
		return EvalResult{Accepted: cand.Events[0].UintVal == cand.Events[1].UintVal}
	})
	if got := math.Float64frombits(resSubPos.Best.Events[0].UintVal); got != minNorm64 {
		t.Fatalf("coupled Float positive subnormal inward clamp shrunk to %g, want +minNormal (%g)", got, minNorm64)
	}

	loSubNeg, hiSubNeg, _ := ir.Float64RangeBounds(-10.0, negSub, ir.FloatSubnormal)
	resSubNeg := Shrink(Tape{
		Events: []ir.Event{ir.Float64Event(-5.0), ir.Float64Event(-5.0)},
		Meta:   []EventMeta{FloatMeta(ir.FloatSubnormal, loSubNeg, hiSubNeg), FloatMeta(0, loNormAll, hiNormAll)},
	}, Config{Budget: 200}, func(cand Tape) EvalResult {
		x0 := math.Float64frombits(cand.Events[0].UintVal)
		x1 := math.Float64frombits(cand.Events[1].UintVal)
		if x0 > negSub {
			t.Fatalf("coupled Float proposed %g above member 0 max %g", x0, negSub)
		}
		if _, ok := ir.Float64ToRank(x1, 0); !ok {
			t.Fatalf("coupled Float proposed non-normal %g for member 1 (flags=0)", x1)
		}
		if cand.Events[0].UintVal == cand.Events[1].UintVal && x0 > -minNorm64 {
			t.Fatalf("coupled Float widened joint proposal above -minNormal: %g", x0)
		}
		return EvalResult{Accepted: cand.Events[0].UintVal == cand.Events[1].UintVal}
	})
	if got := math.Float64frombits(resSubNeg.Best.Events[0].UintVal); got != -minNorm64 {
		t.Fatalf("coupled Float negative subnormal inward clamp shrunk to %g, want -minNormal (%g)", got, -minNorm64)
	}

	// 11. shrinkPairDelta mid-loop adaptive jump to target: once adaptive replay moves ia to its
	//     target (0), shrinkPairDelta MUST NOT propose candidates stepping ia past target (< 0).
	resJump := Shrink(Tape{
		Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(150)},
		Meta:   []EventMeta{IntMeta(-200, 200, 0), IntMeta(-200, 200, 0)},
	}, Config{Budget: 40}, func(cand Tape) EvalResult {
		a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
		if a < 0 {
			t.Fatalf("shrinkPairDelta proposed candidate moving ia past target 0: (%d,%d)", a, b)
		}
		if a == 50 && b == 100 {
			// Adaptive replay jumps a directly to target 0 while keeping b = 100!
			return EvalResult{
				Accepted: true,
				Recorded: Tape{
					Events: []ir.Event{ir.IntEvent(0), ir.IntEvent(100)},
					Meta:   []EventMeta{IntMeta(-200, 200, 0), IntMeta(-200, 200, 0)},
				},
			}
		}
		return EvalResult{}
	})
	if resJump.Best.Events[0].IntVal != 0 || resJump.Best.Events[1].IntVal != 100 {
		t.Fatalf("shrinkPairDelta adaptive jump got (%d,%d), want (0,100)",
			resJump.Best.Events[0].IntVal, resJump.Best.Events[1].IntVal)
	}

	// Asymmetric bHeadroom: b=110 in [0,120] has 110 downward headroom vs only 10 upward headroom;
	// shrinking b-a==10 from (100,110) must jump directly to (0,10) once Pass 6 runs (Budget=20).
	resAsym := Shrink(Tape{
		Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(110)},
		Meta:   []EventMeta{IntMeta(0, 120, 0), IntMeta(0, 120, 0)},
	}, Config{Budget: 20}, func(cand Tape) EvalResult {
		return EvalResult{Accepted: cand.Events[1].IntVal-cand.Events[0].IntVal == 10}
	})
	if resAsym.Best.Events[0].IntVal != 0 || resAsym.Best.Events[1].IntVal != 10 {
		t.Fatalf("asymmetric bHeadroom paired-delta got (%d,%d) in %d trials, want (0,10)",
			resAsym.Best.Events[0].IntVal, resAsym.Best.Events[1].IntVal, resAsym.Trials)
	}

	// acceptRec rejection on tryMag(maxMag) MUST return false so shrinkPairDelta falls through to hi/2 binary search!
	resAcceptRecFallthrough := Shrink(Tape{
		Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(150)},
		Meta:   []EventMeta{IntMeta(0, 200, 0), IntMeta(0, 200, 0)},
	}, Config{Budget: 25}, func(cand Tape) EvalResult {
		a, b := cand.Events[0].IntVal, cand.Events[1].IntVal
		if a == 0 && b == 50 {
			// Adaptive replay clamps a back to 100 while b shifts to 50 -> acceptRec rejects!
			return EvalResult{
				Accepted: true,
				Recorded: Tape{Events: []ir.Event{ir.IntEvent(100), ir.IntEvent(50)}, Meta: []EventMeta{IntMeta(0, 200, 0), IntMeta(0, 200, 0)}},
			}
		}
		if a == 50 && b == 100 {
			return EvalResult{Accepted: true, Recorded: cand}
		}
		return EvalResult{}
	})
	if resAcceptRecFallthrough.Best.Events[0].IntVal != 50 || resAcceptRecFallthrough.Best.Events[1].IntVal != 100 {
		t.Fatalf("acceptRec rejection did not continue to binary search: got (%d,%d), want (50,100)",
			resAcceptRecFallthrough.Best.Events[0].IntVal, resAcceptRecFallthrough.Best.Events[1].IntVal)
	}
}
