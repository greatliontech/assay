package choicetree

import (
	"bytes"
	"fmt"
	"math/rand/v2"
	"testing"
	"unicode"

	"github.com/greatliontech/assay/internal/ir"
)

func TestLargeChoiceSHA256DigestKeyingAndValueSetDedup(t *testing.T) {
	// Non-enumerable Bytes(300, 300) (>256B -> SHA-256 digest keying) + Bool(0.5) child.
	// Also test <=256B non-enumerable Bytes(10, 10) over full 256-byte alphabet (256^10 overflows uint64).
	tree := NewTree()
	rng := rand.New(rand.NewPCG(505, 606))
	fullAlpha := ir.FullByteAlphabet()

	// Run 10 trials with 300-byte payloads (forcing leaf splits into internal value-set nodes)
	// and verify DigestKeys tracks distinct >256B choices without false merges or duplicate pairs.
	seenBytes := make(map[string]bool)
	seenPairs := make(map[string]bool)
	for trial := range 10 {
		w := tree.StartTrial(rng, trial, 4, false)
		b, err := w.ChooseBytes(300, 300, LenSmall, fullAlpha)
		if err != nil || len(b) != 300 {
			t.Fatalf("trial %d ChooseBytes(300): len=%d err=%v", trial, len(b), err)
		}
		flag, err := w.ChooseBool(0.5)
		if err != nil {
			t.Fatalf("trial %d ChooseBool: %v", trial, err)
		}
		w.Commit()
		seenBytes[string(b)] = true
		pairKey := fmt.Sprintf("%x:%v", b, flag)
		if seenPairs[pairKey] {
			t.Fatalf("trial %d produced duplicate (300B, Bool) pair", trial)
		}
		seenPairs[pairKey] = true
	}
	if tree.DigestKeys() != len(seenBytes) {
		t.Fatalf("DigestKeys()=%d, want %d distinct 300B values", tree.DigestKeys(), len(seenBytes))
	}
	if tree.Exhausted() {
		t.Fatalf("non-enumerable 300B Bytes tree unexpectedly marked Exhausted")
	}
	// Verify root internal value-set node never allocates exhaustedInts on isValue nodes.
	if len(tree.nodes[tree.root].exhaustedInts.Spans()) != 0 {
		t.Fatalf("isValue branch node polluted exhaustedInts: %+v", tree.nodes[tree.root].exhaustedInts.Spans())
	}

	// Exact 256B vs 257B digest-keying threshold boundary (<=256B exact, >256B SHA-256).
	threshTree := NewTree()
	w256 := threshTree.StartTrial(rng, 0, 0, false)
	if _, err := w256.ChooseBytes(256, 256, LenSmall, fullAlpha); err != nil {
		t.Fatalf("ChooseBytes(256): %v", err)
	}
	w256.Commit()
	if threshTree.DigestKeys() != 0 {
		t.Fatalf("256B payload used hashIntern: DigestKeys=%d", threshTree.DigestKeys())
	}
	w257 := threshTree.StartTrial(rng, 1, 0, false)
	if _, err := w257.ChooseBytes(257, 257, LenSmall, fullAlpha); err != nil {
		t.Fatalf("ChooseBytes(257): %v", err)
	}
	w257.Commit()
	if threshTree.DigestKeys() != 1 {
		t.Fatalf("257B payload did not use hashIntern: DigestKeys=%d", threshTree.DigestKeys())
	}

	// Verify <=256B overflowing Bytes(10, 10) uses exact smallIntern (0 DigestKeys) and deduplicates!
	smallTree := NewTree()
	seenSmallB := make(map[string]bool)
	for trial := range 6 {
		w := smallTree.StartTrial(rng, trial, 4, false)
		b, err := w.ChooseBytes(10, 10, LenSmall, fullAlpha)
		if err != nil || len(b) != 10 {
			t.Fatalf("trial %d ChooseBytes(10): len=%d err=%v", trial, len(b), err)
		}
		w.Commit()
		if seenSmallB[string(b)] {
			t.Fatalf("trial %d ChooseBytes(10) produced duplicate <=256B value %x", trial, b)
		}
		seenSmallB[string(b)] = true
	}
	if smallTree.DigestKeys() != 0 {
		t.Fatalf("10B Bytes unexpectedly used hashIntern: DigestKeys=%d", smallTree.DigestKeys())
	}
	// Cloned-PCG collision retry on <=256B smallIntern ChooseBytes(10, 10).
	smallDedupB := NewTree()
	wsb0 := smallDedupB.StartTrial(rand.New(rand.NewPCG(808, 909)), 0, 0, false)
	sb0, err := wsb0.ChooseBytes(10, 10, LenSmall, fullAlpha)
	if err != nil {
		t.Fatalf("smallDedupB trial 0: %v", err)
	}
	wsb0.Commit()
	wsb1 := smallDedupB.StartTrial(rand.New(rand.NewPCG(808, 909)), 1, 0, false)
	sb1, err := wsb1.ChooseBytes(10, 10, LenSmall, fullAlpha)
	if err != nil {
		t.Fatalf("smallDedupB trial 1: %v", err)
	}
	if bytes.Equal(sb1, sb0) {
		t.Fatalf("<=256B smallIntern ChooseBytes(10) failed to deduplicate colliding random draw")
	}

	// Verify <=256B overflowing Runes(5, 5) over UTF8 (1112064^5 overflows uint64, <=256B exact keying)
	// uses smallIntern (0 DigestKeys) and deduplicates both boundary and cloned-PCG random collisions.
	smallRTree := NewTree()
	seenSmallR := make(map[string]bool)
	for trial := range 6 {
		w := smallRTree.StartTrial(rng, trial, 4, false)
		s, err := w.ChooseRunes(5, 5, LenSmall, ir.UTF8Alphabet())
		if err != nil || len([]rune(s)) != 5 {
			t.Fatalf("trial %d ChooseRunes(5): runes=%d err=%v", trial, len([]rune(s)), err)
		}
		w.Commit()
		if seenSmallR[s] {
			t.Fatalf("trial %d ChooseRunes(5) produced duplicate <=256B value %q", trial, s)
		}
		seenSmallR[s] = true
	}
	if smallRTree.DigestKeys() != 0 {
		t.Fatalf("5-rune UTF8 unexpectedly used hashIntern: DigestKeys=%d", smallRTree.DigestKeys())
	}
	smallDedupR := NewTree()
	wsr0 := smallDedupR.StartTrial(rand.New(rand.NewPCG(818, 919)), 0, 0, false)
	sr0, err := wsr0.ChooseRunes(5, 5, LenSmall, ir.UTF8Alphabet())
	if err != nil {
		t.Fatalf("smallDedupR trial 0: %v", err)
	}
	wsr0.Commit()
	wsr1 := smallDedupR.StartTrial(rand.New(rand.NewPCG(818, 919)), 1, 0, false)
	sr1, err := wsr1.ChooseRunes(5, 5, LenSmall, ir.UTF8Alphabet())
	if err != nil {
		t.Fatalf("smallDedupR trial 1: %v", err)
	}
	if sr1 == sr0 {
		t.Fatalf("<=256B smallIntern ChooseRunes(5) failed to deduplicate colliding random draw")
	}

	// Verify non-enumerable Runes(300, 300) over UTF8 (>256B -> SHA-256 digest keying) and
	// Runes(5, 5) over UTF8 (1112064^5 overflows uint64, <=256B exact keying).
	rTree := NewTree()
	for trial := range 6 {
		w := rTree.StartTrial(rng, trial, 4, false)
		s, err := w.ChooseRunes(300, 300, LenSmall, ir.UTF8Alphabet())
		if err != nil || len([]rune(s)) != 300 {
			t.Fatalf("trial %d ChooseRunes(300): runes=%d err=%v", trial, len([]rune(s)), err)
		}
		w.Commit()
	}
	if rTree.DigestKeys() == 0 {
		t.Fatalf("300-rune UTF8 did not use SHA-256 digest keying")
	}

	// Deterministic valueDedupRetries verification: clone identical PCG state across trial 0 and
	// trial 1 (boundCap=0) so trial 1's first random draw collides byte-for-byte with trial 0's
	// committed overflow value; both ChooseBytes and ChooseRunes MUST retry and return a distinct value.
	dedupBTree := NewTree()
	wb0 := dedupBTree.StartTrial(rand.New(rand.NewPCG(909, 1010)), 0, 0, false)
	b0, err := wb0.ChooseBytes(300, 300, LenSmall, fullAlpha)
	if err != nil {
		t.Fatalf("dedup Bytes trial 0: %v", err)
	}
	wb0.Commit()
	wb1 := dedupBTree.StartTrial(rand.New(rand.NewPCG(909, 1010)), 1, 0, false)
	b1, err := wb1.ChooseBytes(300, 300, LenSmall, fullAlpha)
	if err != nil {
		t.Fatalf("dedup Bytes trial 1: %v", err)
	}
	if bytes.Equal(b1, b0) {
		t.Fatalf("overflow ChooseBytes failed to retry past colliding first random draw")
	}

	dedupRTree := NewTree()
	wr0 := dedupRTree.StartTrial(rand.New(rand.NewPCG(919, 1020)), 0, 0, false)
	s0, err := wr0.ChooseRunes(300, 300, LenSmall, ir.UTF8Alphabet())
	if err != nil {
		t.Fatalf("dedup Runes trial 0: %v", err)
	}
	wr0.Commit()
	wr1 := dedupRTree.StartTrial(rand.New(rand.NewPCG(919, 1020)), 1, 0, false)
	s1, err := wr1.ChooseRunes(300, 300, LenSmall, ir.UTF8Alphabet())
	if err != nil {
		t.Fatalf("dedup Runes trial 1: %v", err)
	}
	if s1 == s0 {
		t.Fatalf("overflow ChooseRunes failed to retry past colliding first random draw")
	}
	// Verify AdversarialUTF8 + ASCII + UTF8 mixed-radix (l=2) sampling profiles execute cleanly.
	for _, alpha := range []ir.RuneAlphabet{ir.UTF8Alphabet(), ir.AdversarialUTF8Alphabet(), ir.ASCIIAlphabet()} {
		pTree := NewTree()
		for trial := range 12 {
			w := pTree.StartTrial(rng, trial, 2, false)
			s, err := w.ChooseRunes(1, 2, LenSmall, alpha)
			if err != nil {
				t.Fatalf("ChooseRunes mode=%d: %v", alpha.Mode, err)
			}
			for _, r := range s {
				if !alpha.Contains(r) {
					t.Fatalf("ChooseRunes emitted illegal rune %U for mode %d", r, alpha.Mode)
				}
			}
			r1, err := w.ChooseRune(alpha)
			if err != nil || !alpha.Contains(r1) {
				t.Fatalf("ChooseRune mode=%d: (%U, %v)", alpha.Mode, r1, err)
			}
			w.Commit()
		}
	}
}

func TestSamplingDistributionsCoverage(t *testing.T) {
	rng := rand.New(rand.NewPCG(707, 808))

	// LenSmall biases toward small lengths while still reaching maxLen.
	var smallSum, unifSum, boundHits int
	const samples = 400
	for range samples {
		lSmall := SampleLen(rng, 0, 100, LenSmall)
		lUnif := SampleLen(rng, 0, 100, LenUniform)
		lBound := SampleLen(rng, 0, 100, LenBoundary)
		if lSmall < 0 || lSmall > 100 || lUnif < 0 || lUnif > 100 || lBound < 0 || lBound > 100 {
			t.Fatalf("SampleLen out of bounds: %d %d %d", lSmall, lUnif, lBound)
		}
		smallSum += lSmall
		unifSum += lUnif
		if lBound == 0 || lBound == 1 || lBound == 50 || lBound == 99 || lBound == 100 {
			boundHits++
		}
	}
	if smallSum >= unifSum {
		t.Fatalf("LenSmall mean (%d) not smaller than LenUniform mean (%d)", smallSum, unifSum)
	}
	if boundHits < samples/2 {
		t.Fatalf("LenBoundary hit boundary points only %d/%d times", boundHits, samples)
	}

	// AdversarialUTF8 hits adversarial pool frequently; UTF8 produces printable ASCII & BMP & adversarial.
	advSet := make(map[rune]bool)
	for _, r := range ir.AdversarialRunes() {
		advSet[r] = true
	}
	advHits := 0
	for range 200 {
		r := SampleRune(rng, ir.AdversarialUTF8Alphabet())
		if advSet[r] {
			advHits++
		}
	}
	if advHits < 100 {
		t.Fatalf("AdversarialUTF8 hit adversarial pool only %d/200 times", advHits)
	}

	// Verify UTF8, ASCII, Custom, Table SampleRune stay strictly in domain.
	tbl := ir.FromRuneTables(&unicode.RangeTable{R16: []unicode.Range16{{Lo: '0', Hi: '9', Stride: 1}}})
	for _, a := range []ir.RuneAlphabet{ir.UTF8Alphabet(), ir.ASCIIAlphabet(), ir.CustomRuneAlphabet("xyz"), tbl} {
		for range 50 {
			r := SampleRune(rng, a)
			if !a.Contains(r) {
				t.Fatalf("SampleRune mode=%d produced illegal rune %U", a.Mode, r)
			}
		}
	}

	// Verify SampleBiasedU64 and all biased WalkCursor Choose* samplers (boundCap=0)
	// concentrate strongly near shrink targets / small lengths / adversarial pools vs uniform.
	nearBiased := 0
	for range 400 {
		v := SampleBiasedU64(rng, 0, 1_000_000_000, 500_000_000)
		var d uint64
		if v >= 500_000_000 {
			d = v - 500_000_000
		} else {
			d = 500_000_000 - v
		}
		if d <= 1000 {
			nearBiased++
		}
	}
	if nearBiased < 40 {
		t.Fatalf("SampleBiasedU64 landed within 1000 of target only %d/400 times", nearBiased)
	}

	const walkTrials = 200
	intTree := NewTree()
	intNear := 0
	for trial := range walkTrials {
		w := intTree.StartTrial(rng, trial, 0, false)
		v, err := w.ChooseInt(-1_000_000_000, 1_000_000_000, 0, DistBiased)
		if err != nil {
			t.Fatalf("biased ChooseInt trial %d: %v", trial, err)
		}
		w.Commit()
		if v >= -1000 && v <= 1000 {
			intNear++
		}
	}
	if intNear < 20 {
		t.Fatalf("ChooseInt(DistBiased) landed in [-1000,1000] only %d/%d times", intNear, walkTrials)
	}

	uintTree := NewTree()
	uintNear := 0
	for trial := range walkTrials {
		w := uintTree.StartTrial(rng, trial, 0, false)
		v, err := w.ChooseUint(0, 1_000_000_000, 0, DistBiased)
		if err != nil {
			t.Fatalf("biased ChooseUint trial %d: %v", trial, err)
		}
		w.Commit()
		if v <= 1000 {
			uintNear++
		}
	}
	if uintNear < 20 {
		t.Fatalf("ChooseUint(DistBiased) landed in [0,1000] only %d/%d times", uintNear, walkTrials)
	}

	loF, hiF, _ := ir.Float64RangeBounds(-1e6, 1e6, 0)
	tgtF, _ := ir.FloatShrinkTargetRank(64, 0, loF, hiF)
	fTree := NewTree()
	fNear := 0
	for trial := range walkTrials {
		w := fTree.StartTrial(rng, trial, 0, false)
		rk, err := w.ChooseFloatRank(64, 0, loF, hiF, DistBiased)
		if err != nil {
			t.Fatalf("biased ChooseFloatRank trial %d: %v", trial, err)
		}
		w.Commit()
		var d uint64
		if rk >= tgtF {
			d = rk - tgtF
		} else {
			d = tgtF - rk
		}
		if d <= 1<<40 {
			fNear++
		}
	}
	if fNear < 20 {
		t.Fatalf("ChooseFloatRank(DistBiased) landed near target rank only %d/%d times", fNear, walkTrials)
	}

	lenTree := NewTree()
	lenSum := 0
	for trial := range walkTrials {
		w := lenTree.StartTrial(rng, trial, 0, false)
		l, err := w.ChooseLen(0, 1000, LenSmall)
		if err != nil {
			t.Fatalf("ChooseLen(LenSmall) trial %d: %v", trial, err)
		}
		w.Commit()
		lenSum += l
	}
	if lenSum/walkTrials >= 250 {
		t.Fatalf("ChooseLen(LenSmall) mean = %d, want strongly below uniform 500", lenSum/walkTrials)
	}

	advAlpha := ir.AdversarialUTF8Alphabet()
	mrRuneTree := NewTree()
	mrAdvHits := 0
	for trial := range walkTrials {
		w := mrRuneTree.StartTrial(rng, trial, 0, false)
		s, err := w.ChooseRunes(1, 1, LenSmall, advAlpha)
		if err != nil {
			t.Fatalf("ChooseRunes(AdversarialUTF8) trial %d: %v", trial, err)
		}
		w.Commit()
		for _, r := range s {
			if advSet[r] {
				mrAdvHits++
			}
		}
	}
	// Because ChoiceTree deduplicates each rune across trials, the maximum possible
	// distinct adversarial hits on length-1 strings is len(advSet) (~41); under
	// uniform sampling across 1,112,064 scalars the expected count in 200 trials is <0.01.
	if mrAdvHits < len(advSet)/2 {
		t.Fatalf("ChooseRunes(AdversarialUTF8) hit adversarial pool only %d/%d times (pool=%d)", mrAdvHits, walkTrials, len(advSet))
	}

	singleRuneTree := NewTree()
	srAdvHits := 0
	for trial := range walkTrials {
		w := singleRuneTree.StartTrial(rng, trial, 0, false)
		r, err := w.ChooseRune(advAlpha)
		if err != nil {
			t.Fatalf("ChooseRune(AdversarialUTF8) trial %d: %v", trial, err)
		}
		w.Commit()
		if advSet[r] {
			srAdvHits++
		}
	}
	if srAdvHits < len(advSet)/2 {
		t.Fatalf("ChooseRune(AdversarialUTF8) hit adversarial pool only %d/%d times (pool=%d)", srAdvHits, walkTrials, len(advSet))
	}

	// Paired distribution fidelity & uniform-vs-biased controls:
	// 1. ChooseBool(p) honors interior probability p (0.9 vs 0.1).
	var hiTrues, loTrues int
	for range 200 {
		if b, err := NewTree().StartTrial(rng, 0, 0, false).ChooseBool(0.9); err != nil {
			t.Fatalf("ChooseBool(0.9): %v", err)
		} else if b {
			hiTrues++
		}
		if b, err := NewTree().StartTrial(rng, 0, 0, false).ChooseBool(0.1); err != nil {
			t.Fatalf("ChooseBool(0.1): %v", err)
		} else if b {
			loTrues++
		}
	}
	if hiTrues < 150 || loTrues > 50 {
		t.Fatalf("ChooseBool(0.9)=%d/200 ChooseBool(0.1)=%d/200, expected strong probability separation", hiTrues, loTrues)
	}

	// 2. Paired DistUniform / LenUniform controls stay spread (do NOT exhibit biased target concentration).
	uIntTree := NewTree()
	uIntNear := 0
	for trial := range walkTrials {
		w := uIntTree.StartTrial(rng, trial, 0, false)
		v, err := w.ChooseInt(-1_000_000_000, 1_000_000_000, 0, DistUniform)
		if err != nil {
			t.Fatalf("uniform ChooseInt trial %d: %v", trial, err)
		}
		w.Commit()
		if v >= -1000 && v <= 1000 {
			uIntNear++
		}
	}
	if uIntNear > 5 {
		t.Fatalf("ChooseInt(DistUniform) over-concentrated in [-1000,1000]: %d/%d", uIntNear, walkTrials)
	}

	uUintTree := NewTree()
	uUintNear := 0
	for trial := range walkTrials {
		w := uUintTree.StartTrial(rng, trial, 0, false)
		v, err := w.ChooseUint(0, 1_000_000_000, 0, DistUniform)
		if err != nil {
			t.Fatalf("uniform ChooseUint trial %d: %v", trial, err)
		}
		w.Commit()
		if v <= 1000 {
			uUintNear++
		}
	}
	if uUintNear > 5 {
		t.Fatalf("ChooseUint(DistUniform) over-concentrated in [0,1000]: %d/%d", uUintNear, walkTrials)
	}

	uFTree := NewTree()
	uFNear := 0
	for trial := range walkTrials {
		w := uFTree.StartTrial(rng, trial, 0, false)
		rk, err := w.ChooseFloatRank(64, 0, loF, hiF, DistUniform)
		if err != nil {
			t.Fatalf("uniform ChooseFloatRank trial %d: %v", trial, err)
		}
		w.Commit()
		var d uint64
		if rk >= tgtF {
			d = rk - tgtF
		} else {
			d = tgtF - rk
		}
		if d <= 1<<40 {
			uFNear++
		}
	}
	if uFNear > 5 {
		t.Fatalf("ChooseFloatRank(DistUniform) over-concentrated near target rank: %d/%d", uFNear, walkTrials)
	}

	uLenTree := NewTree()
	uLenSum := 0
	for trial := range walkTrials {
		w := uLenTree.StartTrial(rng, trial, 0, false)
		l, err := w.ChooseLen(0, 1000, LenUniform)
		if err != nil {
			t.Fatalf("ChooseLen(LenUniform) trial %d: %v", trial, err)
		}
		w.Commit()
		uLenSum += l
	}
	if uLenSum/walkTrials < 350 || uLenSum/walkTrials > 650 {
		t.Fatalf("ChooseLen(LenUniform) mean = %d, want near uniform 500", uLenSum/walkTrials)
	}

	// 3. Small-arity Step 4 exact uniformity over remaining unexhausted values:
	//    exhaust [0..199] in [0..255], then probe 200 times via Abort() (leaving [200..255] remaining).
	//    Exact uniform yields ~3.6 hits on edge 200; Step 5 NearestUnexhausted fallback would pile ~156 hits on 200!
	tSmallStep4 := NewTree()
	for v := range uint64(200) {
		w := tSmallStep4.StartTrial(rng, int(v), 0, false)
		w.advance(prefixStep{key: ChoiceKey(v), domLo: 0, domHi: 255, finite: true})
		w.Commit()
	}
	edge200Hits := 0
	for range 200 {
		w := tSmallStep4.StartTrial(rng, 200, 0, false)
		v, err := w.ChooseU64(0, 255, nil, nil)
		w.Abort()
		if err != nil || v < 200 || v > 255 {
			t.Fatalf("small-arity Step 4 probe = (%d,%v), want [200,255]", v, err)
		}
		if v == 200 {
			edge200Hits++
		}
	}
	if edge200Hits > 25 {
		t.Fatalf("small-arity Step 4 piled %d/200 draws on boundary edge 200 (non-uniform fallback)", edge200Hits)
	}

	// 4. SampleRune profile concentration for UTF8 (printable ASCII + BMP + adversarial + full-space tail)
	//    and ASCII (printable-ASCII bias + non-printable tail).
	var u8Print, u8BMP, u8Adv, u8High int
	u8Alpha := ir.UTF8Alphabet()
	for range 500 {
		r := SampleRune(rng, u8Alpha)
		switch {
		case r >= 0x20 && r <= 0x7E:
			u8Print++
		case r >= 0x0080 && r <= 0x07FF:
			u8BMP++
		case advSet[r]:
			u8Adv++
		case r >= 0x0800:
			u8High++
		}
	}
	if u8Print < 140 || u8BMP < 40 || u8Adv < 25 || u8High < 40 {
		t.Fatalf("SampleRune(UTF8) profile skew: print=%d bmp=%d adv=%d high=%d (of 500)", u8Print, u8BMP, u8Adv, u8High)
	}

	var asciiPrint, asciiCtrl int
	ascAlpha := ir.ASCIIAlphabet()
	for range 400 {
		r := SampleRune(rng, ascAlpha)
		if r >= 0x20 && r <= 0x7E {
			asciiPrint++
		} else {
			asciiCtrl++
		}
	}
	if asciiPrint < 345 || asciiCtrl < 5 {
		t.Fatalf("SampleRune(ASCII) profile skew: printable=%d ctrl=%d (of 400)", asciiPrint, asciiCtrl)
	}

	// 5. Full-domain positive-probability tails: LenBoundary interior, LenSmall upper half,
	//    and SampleBiasedU64 uniform tail & extremes.
	boundInterior := 0
	for range 400 {
		l := SampleLen(rng, 0, 1000, LenBoundary)
		if l != 0 && l != 1 && l != 500 && l != 999 && l != 1000 {
			boundInterior++
		}
	}
	if boundInterior < 40 {
		t.Fatalf("SampleLen(LenBoundary) hit interior lengths only %d/400 times", boundInterior)
	}

	smallUpper := 0
	for range 1000 {
		l := SampleLen(rng, 0, 1_000_000, LenSmall)
		if l > 500_000 && l < 1_000_000 {
			smallUpper++
		}
	}
	if smallUpper < 60 {
		t.Fatalf("SampleLen(LenSmall) uniform upper-half tail hit only %d/1000 times", smallUpper)
	}

	const bigHi uint64 = 1 << 40
	var biasedFarTail, biasedExtremes int
	for range 1000 {
		v := SampleBiasedU64(rng, 0, bigHi, 0)
		if v > bigHi/2 && v < bigHi {
			biasedFarTail++
		}
		if v == 0 || v == bigHi || v == bigHi/2 {
			biasedExtremes++
		}
	}
	if biasedFarTail < 60 || biasedExtremes < 50 {
		t.Fatalf("SampleBiasedU64 tail=%d extremes=%d (of 1000)", biasedFarTail, biasedExtremes)
	}
}
