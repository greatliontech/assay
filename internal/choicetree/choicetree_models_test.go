package choicetree

import (
	"bytes"
	"fmt"
	"math"
	"math/bits"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"unicode"

	"github.com/greatliontech/assay/internal/ir"
)

// Independent brute-force recursive enumerator ground-truth oracles,
// synchronized diagonal boundary phase, Swarm fallback, Filter rewind/abort,
// and >256B SHA-256 digest keying across leaf splits.

func TestBruteForceExhaustionOracleDependentTree(t *testing.T) {
	// Dependent choice grammar:
	//   arm := Choice([0, 2, 0, 3, 1])  -> legal arms {1, 3, 4}
	//   if arm == 1: x := Int(-1, 1)          -> 3 leaves
	//   if arm == 3: b := Bool(0.3), y := Uint(10, 11) -> 4 leaves
	//   if arm == 4: singleton (0 choices)    -> 1 leaf
	// Independent recursive ground truth: exact 8 distinct leaves.
	want := map[string]bool{
		"1:-1": true, "1:0": true, "1:1": true,
		"3:false:10": true, "3:false:11": true, "3:true:10": true, "3:true:11": true,
		"4:unit": true,
	}

	for _, mustExh := range []bool{true, false} {
		mode := "AUTO"
		if mustExh {
			mode = "MustExhaust"
		}
		t.Run(mode, func(t *testing.T) {
			tree := newCheckedTree(t)
			rng := rand.New(rand.NewPCG(0x1001, 0x2002))
			got := make(map[string]bool)
			trials := 0
			for !tree.Exhausted() {
				if trials > 32 {
					t.Fatalf("failed to exhaust 8-leaf tree in 32 trials")
				}
				w := tree.StartTrial(rng, trials, 2, mustExh)
				arm, err := w.ChooseChoice([]uint32{0, 2, 0, 3, 1}, nil, 0, DefaultMaxRecDepth)
				if err != nil {
					t.Fatalf("trial %d ChooseChoice: %v", trials, err)
				}
				var key string
				switch arm {
				case 1:
					x, err := w.ChooseInt(-1, 1, 0, DistBiased)
					if err != nil {
						t.Fatalf("trial %d ChooseInt: %v", trials, err)
					}
					key = fmt.Sprintf("1:%d", x)
				case 3:
					b, err := w.ChooseBool(0.3)
					if err != nil {
						t.Fatalf("trial %d ChooseBool: %v", trials, err)
					}
					y, err := w.ChooseUint(10, 11, 10, DistUniform)
					if err != nil {
						t.Fatalf("trial %d ChooseUint: %v", trials, err)
					}
					key = fmt.Sprintf("3:%v:%d", b, y)
				case 4:
					key = "4:unit"
				default:
					t.Fatalf("trial %d chose illegal zero-weight arm %d", trials, arm)
				}
				w.Commit()
				if got[key] {
					t.Fatalf("trial %d produced duplicate leaf %q", trials, key)
				}
				got[key] = true
				trials++
			}
			if len(got) != len(want) || trials != len(want) {
				t.Fatalf("trials=%d len(got)=%d, want %d; got=%v", trials, len(got), len(want), got)
			}
			for k := range want {
				if !got[k] {
					t.Fatalf("missing ground-truth leaf %q", k)
				}
			}
			if tree.InternalNodes() > len(want)-1 {
				t.Fatalf("InternalNodes()=%d > %d", tree.InternalNodes(), len(want)-1)
			}
		})
	}
}

func TestBruteForceExhaustionBytesRunesPermSubslice(t *testing.T) {
	// 1. Bytes(0, 3) over 2-byte alphabet {'a','b'}: exact sum 1 + 2 + 4 + 8 = 15 leaves.
	t.Run("Bytes_mixed_radix", func(t *testing.T) {
		alpha := ir.CustomByteAlphabet([]byte{'a', 'b'})
		tree := newCheckedTree(t)
		rng := rand.New(rand.NewPCG(1, 2))
		got := make(map[string]bool)
		for trials := 0; !tree.Exhausted(); trials++ {
			if trials > 30 {
				t.Fatalf("Bytes failed to exhaust")
			}
			w := tree.StartTrial(rng, trials, 4, true)
			b, err := w.ChooseBytes(0, 3, LenSmall, alpha)
			if err != nil {
				t.Fatalf("ChooseBytes: %v", err)
			}
			if b == nil {
				t.Fatalf("ChooseBytes returned nil slice")
			}
			w.Commit()
			s := string(b)
			if got[s] {
				t.Fatalf("duplicate Bytes %q", s)
			}
			got[s] = true
		}
		if len(got) != 15 {
			t.Fatalf("exhausted %d Bytes values, want 15", len(got))
		}
	})

	// 2. Runes(0, 2) over 3-rune custom alphabet "αβγ": exact sum 1 + 3 + 9 = 13 leaves.
	t.Run("Runes_mixed_radix", func(t *testing.T) {
		alpha := ir.CustomRuneAlphabet("αβγ")
		tree := newCheckedTree(t)
		rng := rand.New(rand.NewPCG(3, 4))
		got := make(map[string]bool)
		for trials := 0; !tree.Exhausted(); trials++ {
			if trials > 30 {
				t.Fatalf("Runes failed to exhaust")
			}
			w := tree.StartTrial(rng, trials, 4, true)
			s, err := w.ChooseRunes(0, 2, LenBoundary, alpha)
			if err != nil {
				t.Fatalf("ChooseRunes: %v", err)
			}
			w.Commit()
			if got[s] {
				t.Fatalf("duplicate Runes %q", s)
			}
			got[s] = true
		}
		if len(got) != 13 {
			t.Fatalf("exhausted %d Runes values, want 13", len(got))
		}
	})

	// 3. Rune over small RuneTable ('a'..'e'): exact 5 leaves.
	t.Run("Rune_table", func(t *testing.T) {
		alpha := mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{{Lo: 'a', Hi: 'e', Stride: 1}}})
		tree := newCheckedTree(t)
		rng := rand.New(rand.NewPCG(5, 6))
		got := make(map[rune]bool)
		for trials := 0; !tree.Exhausted(); trials++ {
			if trials > 10 {
				t.Fatalf("Rune failed to exhaust")
			}
			w := tree.StartTrial(rng, trials, 0, true)
			r, err := w.ChooseRune(alpha)
			if err != nil {
				t.Fatalf("ChooseRune: %v", err)
			}
			w.Commit()
			if got[r] {
				t.Fatalf("duplicate Rune %U", r)
			}
			got[r] = true
		}
		if len(got) != 5 {
			t.Fatalf("exhausted %d runes, want 5", len(got))
		}
	})

	// 4. Perm(4 items) via Lehmer digits: exact 4! = 24 unique permutations.
	t.Run("Perm_Lehmer_24", func(t *testing.T) {
		items := []byte{'A', 'B', 'C', 'D'}
		tree := newCheckedTree(t)
		rng := rand.New(rand.NewPCG(7, 8))
		got := make(map[string]bool)
		for trials := 0; !tree.Exhausted(); trials++ {
			if trials > 40 {
				t.Fatalf("Perm failed to exhaust")
			}
			w := tree.StartTrial(rng, trials, 0, true)
			rem := slices.Clone(items)
			perm := make([]byte, 0, len(items))
			for i := 0; i < len(items)-1; i++ {
				d, err := w.ChooseInt(0, int64(len(rem)-1), 0, DistUniform)
				if err != nil {
					t.Fatalf("Lehmer digit: %v", err)
				}
				perm = append(perm, rem[d])
				rem = slices.Delete(rem, int(d), int(d)+1)
			}
			perm = append(perm, rem[0])
			w.Commit()
			k := string(perm)
			if got[k] {
				t.Fatalf("duplicate perm %q", k)
			}
			got[k] = true
		}
		if len(got) != 24 {
			t.Fatalf("exhausted %d perms, want 24", len(got))
		}
	})

	// 5. Subslice(5 items, 1, 3) via Knuth Algorithm S skip-coins: exact C(5,1)+C(5,2)+C(5,3) = 5+10+10 = 25.
	t.Run("Subslice_KnuthS_25", func(t *testing.T) {
		items := []byte{'0', '1', '2', '3', '4'}
		tree := newCheckedTree(t)
		rng := rand.New(rand.NewPCG(9, 10))
		got := make(map[string]bool)
		for trials := 0; !tree.Exhausted(); trials++ {
			if trials > 40 {
				t.Fatalf("Subslice failed to exhaust")
			}
			w := tree.StartTrial(rng, trials, 0, true)
			k, err := w.ChooseLen(1, 3, LenUniform)
			if err != nil {
				t.Fatalf("ChooseLen: %v", err)
			}
			rem := k
			var sub []byte
			for i := 0; i < len(items) && rem > 0; i++ {
				avail := len(items) - i
				if rem == avail {
					sub = append(sub, items[i:]...)
					break
				}
				skip, err := w.ChooseBool(float64(avail-rem) / float64(avail))
				if err != nil {
					t.Fatalf("ChooseBool skip: %v", err)
				}
				if !skip {
					sub = append(sub, items[i])
					rem--
				}
			}
			w.Commit()
			s := string(sub)
			if got[s] {
				t.Fatalf("duplicate subslice %q", s)
			}
			got[s] = true
		}
		if len(got) != 25 {
			t.Fatalf("exhausted %d subslices, want 25", len(got))
		}
	})

	// 6. Singleton domains (Bytes(0,0), Bytes(3,3) over 1-byte alpha, Runes(2,2) over 1-rune alpha,
	//    FloatRange singleton, Bool(0), Bool(1), Choice([0,5,0])) exhaust in exact 1 trial.
	t.Run("Singletons_1_trial", func(t *testing.T) {
		tree := newCheckedTree(t)
		rng := rand.New(rand.NewPCG(11, 12))
		w := tree.StartTrial(rng, 0, 0, true)
		b0, err := w.ChooseBool(0)
		if err != nil || b0 {
			t.Fatalf("Bool(0) = (%v,%v)", b0, err)
		}
		b1, err := w.ChooseBool(1)
		if err != nil || !b1 {
			t.Fatalf("Bool(1) = (%v,%v)", b1, err)
		}
		arm, err := w.ChooseChoice([]uint32{0, 5, 0}, nil, 0, DefaultMaxRecDepth)
		if err != nil || arm != 1 {
			t.Fatalf("Choice([0,5,0]) = (%d,%v)", arm, err)
		}
		iv, err := w.ChooseInt(7, 7, 7, DistBiased)
		if err != nil || iv != 7 {
			t.Fatalf("Int(7,7) = (%d,%v)", iv, err)
		}
		uv, err := w.ChooseUint(9, 9, 9, DistBiased)
		if err != nil || uv != 9 {
			t.Fatalf("Uint(9,9) = (%d,%v)", uv, err)
		}
		rZero, _ := ir.FloatPosZeroRank(64, 0)
		fr, err := w.ChooseFloatRank(64, 0, rZero, rZero, DistBiased)
		if err != nil || fr != rZero {
			t.Fatalf("singleton FloatRank = (%d,%v)", fr, err)
		}
		bs0, err := w.ChooseBytes(0, 0, LenSmall, ir.FullByteAlphabet())
		if err != nil || bs0 == nil || len(bs0) != 0 {
			t.Fatalf("Bytes(0,0) = (%v,%v)", bs0, err)
		}
		bs1, err := w.ChooseBytes(3, 3, LenSmall, ir.ByteRangeAlphabet('x', 'x'))
		if err != nil || string(bs1) != "xxx" {
			t.Fatalf("Bytes(3,3,'x') = (%q,%v)", bs1, err)
		}
		rs0, err := w.ChooseRunes(0, 0, LenSmall, ir.UTF8Alphabet())
		if err != nil || rs0 != "" {
			t.Fatalf("Runes(0,0) = (%q,%v)", rs0, err)
		}
		rs1, err := w.ChooseRunes(2, 2, LenSmall, ir.CustomRuneAlphabet("λ"))
		if err != nil || rs1 != "λλ" {
			t.Fatalf("Runes(2,2,'λ') = (%q,%v)", rs1, err)
		}
		r1, err := w.ChooseRune(ir.CustomRuneAlphabet("z"))
		if err != nil || r1 != 'z' {
			t.Fatalf("Rune('z') = (%U,%v)", r1, err)
		}
		w.Commit()
		if !tree.Exhausted() {
			t.Fatalf("singleton trial did not exhaust tree in 1 trial")
		}
	})
}

func TestSynchronizedDiagonalAndOffDiagonalBoundaryPhase(t *testing.T) {
	// Two identical draws over [0, 1000] with boundaries B = [0, 1000, 500].
	// Diagonal trials 0, 1, 2 MUST produce (0,0), (1000,1000), (500,500) simultaneously!
	// Off-diagonal trials 3..5 use (trialIdx + nodeDepth) % 3 (nodeDepth=1 vs nodeDepth=2),
	// producing distinct off-diagonal pairs (1000,500), (500,0), (0,1000) without collisions!
	tree := newCheckedTree(t)
	rng := rand.New(rand.NewPCG(42, 43))
	bounds := []uint64{0, 1000, 500}

	wantPairs := [][2]uint64{
		{0, 0},
		{1000, 1000},
		{500, 500},
		{1000, 500}, // trial 3: (3+1)%3=1 -> 1000, (3+2)%3=2 -> 500
		{500, 0},    // trial 4: (4+1)%3=2 -> 500,  (4+2)%3=0 -> 0
		{0, 1000},   // trial 5: (5+1)%3=0 -> 0,    (5+2)%3=1 -> 1000
	}
	for trial, want := range wantPairs {
		w := tree.StartTrial(rng, trial, 10, false)
		a, err := w.ChooseU64(0, 1000, nil, bounds)
		if err != nil {
			t.Fatalf("trial %d draw a: %v", trial, err)
		}
		b, err := w.ChooseU64(0, 1000, nil, bounds)
		if err != nil {
			t.Fatalf("trial %d draw b: %v", trial, err)
		}
		w.Commit()
		if a != want[0] || b != want[1] {
			t.Fatalf("trial %d: got (%d,%d), want (%d,%d)", trial, a, b, want[0], want[1])
		}
	}

	// Verify ChooseBool diagonal (trials 0..1) and exact off-diagonal (trial 2: (true, false))
	// plus full 4-state exhaustion across 4 trials.
	bTree := newCheckedTree(t)
	wantB := [][2]bool{
		{false, false}, // trial 0: (0%2, 0%2)
		{true, true},   // trial 1: (1%2, 1%2)
		{true, false},  // trial 2: ((2+1)%2=1, (2+2)%2=0)
		{false, true},  // trial 3: ((3+1)%2=0, (3+2)%2=1)
	}
	for trial, want := range wantB {
		w := bTree.StartTrial(rng, trial, 4, false)
		a, err := w.ChooseBool(0.5)
		if err != nil {
			t.Fatalf("bool trial %d a: %v", trial, err)
		}
		b, err := w.ChooseBool(0.5)
		if err != nil {
			t.Fatalf("bool trial %d b: %v", trial, err)
		}
		w.Commit()
		if a != want[0] || b != want[1] {
			t.Fatalf("bool trial %d: got (%v,%v), want (%v,%v)", trial, a, b, want[0], want[1])
		}
	}
	if !bTree.Exhausted() {
		t.Fatalf("2-bool diagonal+off-diagonal phase did not exhaust")
	}

	// Verify ChooseChoice diagonal (trials 0..2), off-diagonal (trial 3: (1,2)), and collision stepping.
	cBoundsTree := newCheckedTree(t)
	cWeights := []uint32{1, 1, 1}
	wantCPairs := [][2]uint64{
		{0, 0},
		{1, 1},
		{2, 2},
		{1, 2}, // trial 3: ((3+1)%3=1, (3+2)%3=2)
	}
	for trial, want := range wantCPairs {
		w := cBoundsTree.StartTrial(rng, trial, 10, false)
		a, err := w.ChooseChoice(cWeights, nil, 0, DefaultMaxRecDepth)
		if err != nil {
			t.Fatalf("choice bounds trial %d a: %v", trial, err)
		}
		b, err := w.ChooseChoice(cWeights, nil, 0, DefaultMaxRecDepth)
		if err != nil {
			t.Fatalf("choice bounds trial %d b: %v", trial, err)
		}
		w.Commit()
		if a != want[0] || b != want[1] {
			t.Fatalf("choice bounds trial %d: got (%d,%d), want (%d,%d)", trial, a, b, want[0], want[1])
		}
	}
	cCollTree := newCheckedTree(t)
	wcc0 := cCollTree.StartTrial(rng, 0, 10, false)
	if a, err := wcc0.ChooseChoice(cWeights, nil, 0, DefaultMaxRecDepth); err != nil || a != 0 {
		t.Fatalf("cColl trial 0 = (%d,%v), want (0,nil)", a, err)
	}
	wcc0.Commit()
	wcc1 := cCollTree.StartTrial(rng, 0, 10, false) // same trialIdx=0 collides on arm 0 -> steps to arm 1!
	if a, err := wcc1.ChooseChoice(cWeights, nil, 0, DefaultMaxRecDepth); err != nil || a != 1 {
		t.Fatalf("cColl collision step = (%d,%v), want (1,nil)", a, err)
	}
	wcc1.Commit()

	// Verify ChooseU64 boundary collision stepping:
	// First exhaust B[0]=0 on single-draw [0, 1000] via trial 0, then draw again at trial 0
	// (same startIdx=0 -> collides with 0 -> MUST step to B[1]=1000, not fall through to random!).
	collTree := newCheckedTree(t)
	wc0 := collTree.StartTrial(rng, 0, 10, false)
	v0, err := wc0.ChooseU64(0, 1000, nil, bounds)
	if err != nil || v0 != 0 {
		t.Fatalf("collTree trial 0: got (%d,%v), want (0,nil)", v0, err)
	}
	wc0.Commit()
	wc1 := collTree.StartTrial(rng, 0, 10, false) // same trialIdx=0 collides on B[0]=0!
	v1, err := wc1.ChooseU64(0, 1000, nil, bounds)
	if err != nil || v1 != 1000 {
		t.Fatalf("collTree collision step: got (%d,%v), want (1000,nil)", v1, err)
	}
	wc1.Commit()

	// Verify overflow ChooseBytes(300,300) and ChooseRunes(300,300) hit synchronized diagonal
	// simultaneous extremes (all-target, all-target) on trial 0 and (all-max, all-max) on trial 1,
	// and step to the next unexhausted boundary pattern on collision.
	bAlpha := ir.FullByteAlphabet()
	all0 := bytes.Repeat([]byte{0x00}, 300)
	allFF := bytes.Repeat([]byte{0xFF}, 300)
	obTree := newCheckedTree(t)
	// Trial 0: diagonal -> (all0, all0)
	wob0 := obTree.StartTrial(rng, 0, 10, false)
	ba0, _ := wob0.ChooseBytes(300, 300, LenSmall, bAlpha)
	bb0, _ := wob0.ChooseBytes(300, 300, LenSmall, bAlpha)
	wob0.Commit()
	if !bytes.Equal(ba0, all0) || !bytes.Equal(bb0, all0) {
		t.Fatalf("overflow Bytes trial 0 did not hit simultaneous (all0, all0)")
	}
	// Trial 1: diagonal -> (allFF, allFF)
	wob1 := obTree.StartTrial(rng, 1, 10, false)
	ba1, _ := wob1.ChooseBytes(300, 300, LenSmall, bAlpha)
	bb1, _ := wob1.ChooseBytes(300, 300, LenSmall, bAlpha)
	wob1.Commit()
	if !bytes.Equal(ba1, allFF) || !bytes.Equal(bb1, allFF) {
		t.Fatalf("overflow Bytes trial 1 did not hit simultaneous (allFF, allFF)")
	}
	// Trial 2: off-diagonal -> ((2+1)%2=1 -> allFF, (2+2)%2=0 -> all0)
	wob2 := obTree.StartTrial(rng, 2, 10, false)
	ba2, _ := wob2.ChooseBytes(300, 300, LenSmall, bAlpha)
	bb2, _ := wob2.ChooseBytes(300, 300, LenSmall, bAlpha)
	wob2.Commit()
	if !bytes.Equal(ba2, allFF) || !bytes.Equal(bb2, all0) {
		t.Fatalf("overflow Bytes trial 2 did not hit off-diagonal (allFF, all0)")
	}
	// Single-draw overflow Bytes collision step: trial 0 hits all0, replay trial 0 collides -> steps to allFF.
	obSingle := newCheckedTree(t)
	ws0 := obSingle.StartTrial(rng, 0, 10, false)
	sb0, _ := ws0.ChooseBytes(300, 300, LenSmall, bAlpha)
	ws0.Commit()
	if !bytes.Equal(sb0, all0) {
		t.Fatalf("single overflow Bytes trial 0 != all0")
	}
	ws1 := obSingle.StartTrial(rng, 0, 10, false)
	sb1, _ := ws1.ChooseBytes(300, 300, LenSmall, bAlpha)
	ws1.Commit()
	if !bytes.Equal(sb1, allFF) {
		t.Fatalf("single overflow Bytes collision did not step to allFF")
	}
	// Overflow Runes(300,300) over UTF8 has 3 deduplicated boundary fills [Target='a', At(0)=NUL, At(len-1)=MaxRune]:
	// diagonal trials 0..2 hit ('a','a'), (NUL,NUL), (MaxRune,MaxRune), and off-diagonal trial 3 hits (NUL, MaxRune).
	u8 := ir.UTF8Alphabet()
	allA := strings.Repeat("a", 300)
	allNUL := strings.Repeat("\x00", 300)
	allMaxR := strings.Repeat(string(rune(0x10FFFF)), 300)
	orTree := newCheckedTree(t)
	wantRunePairs := [][2]string{
		{allA, allA},
		{allNUL, allNUL},
		{allMaxR, allMaxR},
		{allNUL, allMaxR}, // trial 3: ((3+1)%3=1 -> NUL, (3+2)%3=2 -> MaxRune)
	}
	for trial, want := range wantRunePairs {
		wor := orTree.StartTrial(rng, trial, 10, false)
		ra, _ := wor.ChooseRunes(300, 300, LenSmall, u8)
		rb, _ := wor.ChooseRunes(300, 300, LenSmall, u8)
		wor.Commit()
		if ra != want[0] || rb != want[1] {
			t.Fatalf("overflow Runes trial %d mismatch (len a=%d b=%d)", trial, len(ra), len(rb))
		}
	}
	// Single-draw overflow Runes collision step: trial 0 hits allA, repeat trial 0 collides -> steps to allNUL.
	orSingle := newCheckedTree(t)
	wrs0 := orSingle.StartTrial(rng, 0, 10, false)
	sr0, _ := wrs0.ChooseRunes(300, 300, LenSmall, u8)
	wrs0.Commit()
	if sr0 != allA {
		t.Fatalf("single overflow Runes trial 0 != allA")
	}
	wrs1 := orSingle.StartTrial(rng, 0, 10, false)
	sr1, _ := wrs1.ChooseRunes(300, 300, LenSmall, u8)
	wrs1.Commit()
	if sr1 != allNUL {
		t.Fatalf("single overflow Runes collision did not step to allNUL")
	}
	// RuneTable ending at 'a' ('A'..'a'): Target() == At(len-1) == 'a', so deduplicated fills MUST be ['a', 'A'] (nb=2),
	// so trials 0..2 hit ('a','a'), ('A','A'), and off-diagonal ('A','a') (never duplicating 'a' at fills[2]).
	rtEndA := mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{{Lo: 'A', Hi: 'a', Stride: 1}}})
	endATree := newCheckedTree(t)
	wantEndA := [][2]string{
		{strings.Repeat("a", 20), strings.Repeat("a", 20)},
		{strings.Repeat("A", 20), strings.Repeat("A", 20)},
		{strings.Repeat("A", 20), strings.Repeat("a", 20)}, // trial 2: nb=2 -> ((2+1)%2=1 -> 'A', (2+2)%2=0 -> 'a')
	}
	for trial, want := range wantEndA {
		wea := endATree.StartTrial(rng, trial, 10, false)
		ea, _ := wea.ChooseRunes(20, 20, LenSmall, rtEndA)
		eb, _ := wea.ChooseRunes(20, 20, LenSmall, rtEndA)
		wea.Commit()
		if ea != want[0] || eb != want[1] {
			t.Fatalf("RuneTable('A'..'a') trial %d = (%q,%q), want (%q,%q)", trial, ea, eb, want[0], want[1])
		}
	}
	// RuneTable starting at 'a' ('a'..'z'): Target() == At(0) == 'a', so deduplicated fills MUST be ['a', 'z'] (nb=2),
	// so trial 0 hits ('a','a') and trial 1 hits ('z','z') (never duplicating 'a' at fills[1]).
	rtStartA := mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{{Lo: 'a', Hi: 'z', Stride: 1}}})
	startATree := newCheckedTree(t)
	for trial, wantCh := range []string{"a", "z"} {
		wsa := startATree.StartTrial(rng, trial, 10, false)
		sa, _ := wsa.ChooseRunes(20, 20, LenSmall, rtStartA)
		sb, _ := wsa.ChooseRunes(20, 20, LenSmall, rtStartA)
		wsa.Commit()
		wantS := strings.Repeat(wantCh, 20)
		if sa != wantS || sb != wantS {
			t.Fatalf("RuneTable('a'..'z') trial %d = (%q,%q), want (%q,%q)", trial, sa, sb, wantS, wantS)
		}
	}

	// Typed Choose* boundary-phase wiring: verify ChooseInt(DistBiased), ChooseUint(DistBiased),
	// ChooseFloatRank(DistBiased), ChooseLen(LenSmall & LenBoundary), mixed-radix ChooseRunes,
	// and ChooseRune hit exact synchronized diagonal (and off-diagonal) boundary values.
	intTree := newCheckedTree(t)
	for trial, want := range []int64{0, -1000, 1000} {
		wi := intTree.StartTrial(rng, trial, 10, false)
		a, err := wi.ChooseInt(-1000, 1000, 0, DistBiased)
		if err != nil {
			t.Fatalf("ChooseInt boundary trial %d a: %v", trial, err)
		}
		b, err := wi.ChooseInt(-1000, 1000, 0, DistBiased)
		if err != nil {
			t.Fatalf("ChooseInt boundary trial %d b: %v", trial, err)
		}
		wi.Commit()
		if a != want || b != want {
			t.Fatalf("ChooseInt(DistBiased) trial %d = (%d,%d), want (%d,%d)", trial, a, b, want, want)
		}
	}

	uintTree := newCheckedTree(t)
	for trial, want := range []uint64{10, 10000, 255} {
		wu := uintTree.StartTrial(rng, trial, 10, false)
		a, err := wu.ChooseUint(10, 10000, 10, DistBiased)
		if err != nil {
			t.Fatalf("ChooseUint boundary trial %d a: %v", trial, err)
		}
		b, err := wu.ChooseUint(10, 10000, 10, DistBiased)
		if err != nil {
			t.Fatalf("ChooseUint boundary trial %d b: %v", trial, err)
		}
		wu.Commit()
		if a != want || b != want {
			t.Fatalf("ChooseUint(DistBiased) trial %d = (%d,%d), want (%d,%d)", trial, a, b, want, want)
		}
	}

	loF, hiF, _ := ir.Float64RangeBounds(-10.0, 10.0, 0)
	fBounds := ir.FloatBoundaryRanks(64, 0, loF, hiF)
	fTree := newCheckedTree(t)
	for trial := range 3 {
		wf := fTree.StartTrial(rng, trial, 10, false)
		a, err := wf.ChooseFloatRank(64, 0, loF, hiF, DistBiased)
		if err != nil {
			t.Fatalf("ChooseFloatRank boundary trial %d a: %v", trial, err)
		}
		b, err := wf.ChooseFloatRank(64, 0, loF, hiF, DistBiased)
		if err != nil {
			t.Fatalf("ChooseFloatRank boundary trial %d b: %v", trial, err)
		}
		wf.Commit()
		if a != fBounds[trial] || b != fBounds[trial] {
			t.Fatalf("ChooseFloatRank(DistBiased) trial %d = (%d,%d), want (%d,%d)", trial, a, b, fBounds[trial], fBounds[trial])
		}
	}

	loF32B, hiF32B, _ := ir.Float32RangeBounds(-10.0, 10.0, ir.FloatSubnormal)
	f32Bounds := ir.FloatBoundaryRanks(32, ir.FloatSubnormal, loF32B, hiF32B)
	f32Tree := newCheckedTree(t)
	for trial := range 3 {
		wf32 := f32Tree.StartTrial(rng, trial, 10, false)
		a, err := wf32.ChooseFloatRank(32, ir.FloatSubnormal, loF32B, hiF32B, DistBiased)
		if err != nil {
			t.Fatalf("ChooseFloatRank32(FloatSubnormal) boundary trial %d: %v", trial, err)
		}
		wf32.Commit()
		if a != f32Bounds[trial] {
			t.Fatalf("ChooseFloatRank32(FloatSubnormal, DistBiased) trial %d = %d, want %d", trial, a, f32Bounds[trial])
		}
	}

	lenSmallTree := newCheckedTree(t)
	for trial, want := range []int{0, 1, 100, 50} {
		wl := lenSmallTree.StartTrial(rng, trial, 10, false)
		a, err := wl.ChooseLen(0, 100, LenSmall)
		if err != nil {
			t.Fatalf("ChooseLen(LenSmall) trial %d a: %v", trial, err)
		}
		b, err := wl.ChooseLen(0, 100, LenSmall)
		if err != nil {
			t.Fatalf("ChooseLen(LenSmall) trial %d b: %v", trial, err)
		}
		wl.Commit()
		if a != want || b != want {
			t.Fatalf("ChooseLen(LenSmall) trial %d = (%d,%d), want (%d,%d)", trial, a, b, want, want)
		}
	}
	lenBoundTree := newCheckedTree(t)
	for trial, want := range []int{0, 100, 1, 99, 50} {
		wl := lenBoundTree.StartTrial(rng, trial, 10, false)
		a, err := wl.ChooseLen(0, 100, LenBoundary)
		if err != nil {
			t.Fatalf("ChooseLen(LenBoundary) trial %d a: %v", trial, err)
		}
		b, err := wl.ChooseLen(0, 100, LenBoundary)
		if err != nil {
			t.Fatalf("ChooseLen(LenBoundary) trial %d b: %v", trial, err)
		}
		wl.Commit()
		if a != want || b != want {
			t.Fatalf("ChooseLen(LenBoundary) trial %d = (%d,%d), want (%d,%d)", trial, a, b, want, want)
		}
	}

	// Mixed-radix ChooseRunes(2,2) over "abc" (card=9 -> bounds [0="aa", 8="cc", 4="bb"]).
	mrAlpha := ir.CustomRuneAlphabet("abc")
	mrTree := newCheckedTree(t)
	wantMR := [][2]string{
		{"aa", "aa"},
		{"cc", "cc"},
		{"bb", "bb"},
		{"cc", "bb"}, // trial 3 off-diagonal: ((3+1)%3=1 -> "cc", (3+2)%3=2 -> "bb")
	}
	for trial, want := range wantMR {
		wmr := mrTree.StartTrial(rng, trial, 10, false)
		a, err := wmr.ChooseRunes(2, 2, LenSmall, mrAlpha)
		if err != nil {
			t.Fatalf("mixed-radix ChooseRunes trial %d a: %v", trial, err)
		}
		b, err := wmr.ChooseRunes(2, 2, LenSmall, mrAlpha)
		if err != nil {
			t.Fatalf("mixed-radix ChooseRunes trial %d b: %v", trial, err)
		}
		wmr.Commit()
		if a != want[0] || b != want[1] {
			t.Fatalf("mixed-radix ChooseRunes trial %d = (%q,%q), want (%q,%q)", trial, a, b, want[0], want[1])
		}
	}

	// Mixed-radix ChooseRunes(2,2) over ASCII (tgtIdx=97 != 0 -> allTgt="aa", min="\x00\x00", max="\x7f\x7f").
	ascii := ir.ASCIIAlphabet()
	mrASCIITree := newCheckedTree(t)
	for trial, want := range []string{"aa", "\x00\x00", "\x7f\x7f"} {
		wma := mrASCIITree.StartTrial(rng, trial, 10, false)
		a, err := wma.ChooseRunes(2, 2, LenSmall, ascii)
		if err != nil {
			t.Fatalf("mixed-radix ASCII ChooseRunes trial %d a: %v", trial, err)
		}
		b, err := wma.ChooseRunes(2, 2, LenSmall, ascii)
		if err != nil {
			t.Fatalf("mixed-radix ASCII ChooseRunes trial %d b: %v", trial, err)
		}
		wma.Commit()
		if a != want || b != want {
			t.Fatalf("mixed-radix ASCII ChooseRunes trial %d = (%q,%q), want (%q,%q)", trial, a, b, want, want)
		}
	}

	// Mixed-radix ChooseBytes(2,2) over 'a'..'b' (card=4 -> bounds [0="aa", 3="bb", 1="ab", 2="ba"]).
	mrBAlpha := ir.ByteRangeAlphabet('a', 'b')
	mrBTree := newCheckedTree(t)
	for trial, want := range []string{"aa", "bb", "ab", "ba"} {
		wmb := mrBTree.StartTrial(rng, trial, 10, false)
		a, err := wmb.ChooseBytes(2, 2, LenSmall, mrBAlpha)
		if err != nil {
			t.Fatalf("mixed-radix ChooseBytes(card=4) trial %d a: %v", trial, err)
		}
		b, err := wmb.ChooseBytes(2, 2, LenSmall, mrBAlpha)
		if err != nil {
			t.Fatalf("mixed-radix ChooseBytes(card=4) trial %d b: %v", trial, err)
		}
		wmb.Commit()
		if string(a) != want || string(b) != want {
			t.Fatalf("mixed-radix ChooseBytes(card=4) trial %d = (%q,%q), want (%q,%q)", trial, a, b, want, want)
		}
	}

	// ChooseRune over ASCII: bounds [Target='a', At(0)=0, At(127)=0x7f, At(63)='?'].
	srTree := newCheckedTree(t)
	for trial, want := range []rune{'a', 0x00, 0x7f, '?'} {
		wsr := srTree.StartTrial(rng, trial, 10, false)
		a, err := wsr.ChooseRune(ascii)
		if err != nil {
			t.Fatalf("ChooseRune boundary trial %d a: %v", trial, err)
		}
		b, err := wsr.ChooseRune(ascii)
		if err != nil {
			t.Fatalf("ChooseRune boundary trial %d b: %v", trial, err)
		}
		wsr.Commit()
		if a != want || b != want {
			t.Fatalf("ChooseRune(ASCII) trial %d = (%U,%U), want (%U,%U)", trial, a, b, want, want)
		}
	}
}

func TestSwarmMaskingAndExhaustionFallback(t *testing.T) {
	// Declared weights: [0, 1, 1, 1] -> legal arms {1, 2, 3}.
	// Swarm enables ONLY arm 2 (NOT the first positive arm 1!) on every trial (`[false, false, true, false]`).
	// Trial 0 must pick Swarm-enabled arm 2 in both random (boundCap=0) and boundary (boundCap=10) modes.
	// Once arm 2 is exhausted, Trials 1 and 2 MUST fall back to Swarm-disabled arms {1, 3},
	// never prematurely marking the tree exhausted after arm 2 alone!
	baseWeights := []uint32{0, 1, 1, 1}
	swarmOnlyArm2 := []bool{false, false, true, false}

	for _, boundCap := range []int{0, 10} {
		tree := newCheckedTree(t)
		rng := rand.New(rand.NewPCG(77, 88))
		var order []uint64
		for trial := range 3 {
			w := tree.StartTrial(rng, trial, boundCap, false)
			arm, err := w.ChooseChoice(baseWeights, swarmOnlyArm2, 0, DefaultMaxRecDepth)
			if err != nil {
				t.Fatalf("boundCap=%d trial %d: ChooseChoice failed: %v", boundCap, trial, err)
			}
			w.Commit()
			order = append(order, arm)
			if trial < 2 && tree.Exhausted() {
				t.Fatalf("boundCap=%d trial %d: Swarm prematurely exhausted tree after arms %v", boundCap, trial, order)
			}
		}
		if order[0] != 2 {
			t.Fatalf("boundCap=%d: first trial picked %d, want Swarm-enabled arm 2", boundCap, order[0])
		}
		if !tree.Exhausted() {
			t.Fatalf("boundCap=%d: tree not exhausted after all 3 legal arms %v", boundCap, order)
		}
		slices.Sort(order)
		if !slices.Equal(order, []uint64{1, 2, 3}) {
			t.Fatalf("boundCap=%d: arms = %v, want [1 2 3]", boundCap, order)
		}
	}

	// Verify ChooseChoice weighted proportions in both directions ([100, 1] favors arm 0,
	// [0, 1, 100] with Swarm [false, true, true] favors arm 2, catching broken accumulation/break/skip).
	wRng := rand.New(rand.NewPCG(79, 89))
	var arm0Wins, arm2Wins int
	for range 100 {
		if a, err := newCheckedTree(t).StartTrial(wRng, 0, 0, false).ChooseChoice([]uint32{100, 1}, nil, 0, DefaultMaxRecDepth); err != nil {
			t.Fatalf("ChooseChoice([100,1]): %v", err)
		} else if a == 0 {
			arm0Wins++
		}
		if a, err := newCheckedTree(t).StartTrial(wRng, 0, 0, false).ChooseChoice([]uint32{0, 1, 100}, []bool{false, true, true}, 0, DefaultMaxRecDepth); err != nil {
			t.Fatalf("ChooseChoice([0,1,100]): %v", err)
		} else if a == 2 {
			arm2Wins++
		}
	}
	if arm0Wins < 85 || arm2Wins < 85 {
		t.Fatalf("ChooseChoice weighted skew failed: arm0=%d/100 arm2=%d/100", arm0Wins, arm2Wins)
	}

	// Verify deterministic Swarm boundary-phase fallback selects the exact unmasked boundary arm
	// (trial 1 -> index 1%3=1 -> arm 2) even when arm 3 has 1,000,000x higher random weight.
	swarmOnlyArm1 := []bool{false, true, false, false}
	heavyWeights := []uint32{0, 1, 1, 1_000_000}
	tDet := newCheckedTree(t)
	rngDet := rand.New(rand.NewPCG(93, 94))
	wd0 := tDet.StartTrial(rngDet, 0, 10, false)
	if arm, err := wd0.ChooseChoice(heavyWeights, swarmOnlyArm1, 0, DefaultMaxRecDepth); err != nil || arm != 1 {
		t.Fatalf("det swarm trial 0 = (%d,%v), want 1", arm, err)
	}
	wd0.Commit()
	wd1 := tDet.StartTrial(rngDet, 1, 10, false)
	if arm, err := wd1.ChooseChoice(heavyWeights, swarmOnlyArm1, 0, DefaultMaxRecDepth); err != nil || arm != 2 {
		t.Fatalf("det swarm boundary fallback trial 1 = (%d,%v), want exact boundary arm 2", arm, err)
	}
	wd1.Commit()

	// Verify MustExhaust ignores non-nil swarmEnabled (does not restrict selection to Swarm-enabled arm).
	tMust := newCheckedTree(t)
	rngMust := rand.New(rand.NewPCG(95, 96))
	// Give arm 3 overwhelming weight (1_000_000 vs 1) while Swarm enables ONLY arm 1.
	// Under MustExhaust, Swarm is inactive so weighted sampling picks arm 3 with ~99.9999% probability.
	wm := tMust.StartTrial(rngMust, 0, 0, true)
	if arm, err := wm.ChooseChoice(heavyWeights, swarmOnlyArm1, 0, DefaultMaxRecDepth); err != nil || arm != 3 {
		t.Fatalf("MustExhaust honored Swarm mask: got (%d,%v), want arm 3", arm, err)
	}

	// Verify Swarm boundary fallback when Swarm enables zero positive-weight arms
	// and weighted selection when Swarm enables 2 arms (1 exhausted, 1 remaining).
	tFallback := newCheckedTree(t)
	rng := rand.New(rand.NewPCG(91, 92))
	wEmpty := tFallback.StartTrial(rng, 0, 5, false)
	if arm, err := wEmpty.ChooseChoice(baseWeights, []bool{true, false, false, false}, 0, DefaultMaxRecDepth); err != nil || arm == 0 {
		t.Fatalf("all-disabled-positive-arms Swarm fallback failed: (%d,%v)", arm, err)
	}
	wEmpty.Commit()

	tTwo := newCheckedTree(t)
	swarmTwo := []bool{false, true, true, false}
	for trial := range 3 {
		w := tTwo.StartTrial(rng, trial, 0, false)
		arm, err := w.ChooseChoice(baseWeights, swarmTwo, 0, DefaultMaxRecDepth)
		if err != nil {
			t.Fatalf("two-arm swarm trial %d: %v", trial, err)
		}
		if trial < 2 && arm != 1 && arm != 2 {
			t.Fatalf("trial %d picked %d outside Swarm {1,2} while enabled arms unexhausted", trial, arm)
		}
		if trial == 2 && arm != 3 {
			t.Fatalf("trial 2 did not fall back to arm 3, got %d", arm)
		}
		w.Commit()
	}
	if !tTwo.Exhausted() {
		t.Fatalf("two-arm Swarm tree did not exhaust after all 3 arms")
	}

	// Compressed multi-step leaf (prefixLen == 2): Trial 0 commits (arm=0, false).
	// On Trial 1, arm=0 still has unexplored child (arm=0, true), so nodeState MUST NOT report
	// arm=0 exhausted (w.prefIdx+1 != nd.prefixLen), and Swarm enabling only arm=0 MUST stay on arm=0!
	tMulti := newCheckedTree(t)
	swarmArm0 := []bool{true, false}
	wm0 := tMulti.StartTrial(rng, 0, 0, false)
	a0, err := wm0.ChooseChoice([]uint32{1, 1}, swarmArm0, 0, DefaultMaxRecDepth)
	if err != nil || a0 != 0 {
		t.Fatalf("multi-step Swarm trial 0 arm = (%d,%v), want 0", a0, err)
	}
	b0, err := wm0.ChooseBool(0.5)
	if err != nil {
		t.Fatalf("multi-step Swarm trial 0 bool: %v", err)
	}
	wm0.Commit()

	wm1 := tMulti.StartTrial(rng, 1, 0, false)
	a1, err := wm1.ChooseChoice([]uint32{1, 1}, swarmArm0, 0, DefaultMaxRecDepth)
	if err != nil || a1 != 0 {
		t.Fatalf("multi-step Swarm trial 1 prematurely abandoned unexhausted arm 0 for arm %d", a1)
	}
	b1, err := wm1.ChooseBool(0.5)
	if err != nil || b1 == b0 {
		t.Fatalf("multi-step Swarm trial 1 bool = (%v,%v), want opposite of %v", b1, err, b0)
	}
	wm1.Commit()

	// Compressed internal branch node with prefixLen == 1 and branchExh == false:
	// arm in {0, 1} followed by 3-way child b in {0, 1, 2} under Swarm [true, false].
	// Committing (0, b0) and (0, b1) splits root into an internal node with prefix=[0],
	// prefixLen=1, isLeaf=false, branchExh=false (b2 still unexhausted).
	// Trial 2 at prefIdx==0 has prefIdx+1 == prefixLen (1 == 1) with branchExh == false,
	// so nodeState MUST report arm 0 unexhausted and keep Swarm on arm 0 until b2 commits.
	tInt := newCheckedTree(t)
	var seenB [3]bool
	for trial := range 3 {
		wi := tInt.StartTrial(rng, trial, 0, false)
		arm, err := wi.ChooseChoice([]uint32{1, 1}, swarmArm0, 0, DefaultMaxRecDepth)
		if err != nil || arm != 0 {
			t.Fatalf("internal-prefix Swarm trial %d arm = (%d,%v), want 0", trial, arm, err)
		}
		bv, err := wi.ChooseUint(0, 2, 0, DistUniform)
		if err != nil || seenB[bv] {
			t.Fatalf("internal-prefix Swarm trial %d child = (%d,%v), seen=%v", trial, bv, err, seenB)
		}
		seenB[bv] = true
		wi.Commit()
		if trial == 1 {
			root := &tInt.raw.nodes[tInt.raw.root]
			if root.isLeaf || root.prefixLen != 1 || root.branchExh {
				t.Fatalf("expected internal root with prefixLen=1 branchExh=false, got isLeaf=%v prefixLen=%d branchExh=%v",
					root.isLeaf, root.prefixLen, root.branchExh)
			}
		}
	}
	// Now all 3 children under arm 0 are exhausted -> trial 3 falls back to arm 1.
	wi3 := tInt.StartTrial(rng, 3, 0, false)
	if arm, err := wi3.ChooseChoice([]uint32{1, 1}, swarmArm0, 0, DefaultMaxRecDepth); err != nil || arm != 1 {
		t.Fatalf("internal-prefix Swarm trial 3 after exhausting arm 0 = (%d,%v), want 1", arm, err)
	}
	wi3.Abort()
}

func TestFilterMarkRewindRejectAndAbortSoundness(t *testing.T) {
	// Case 1: Local subtree exhaustion exits immediately and marks parent edge exhausted.
	// Outer x in {0, 1}, inside Filter y in {0, 1}, predicate accepts iff x == 1 && y == 1.
	tree := newCheckedTree(t)
	rng := rand.New(rand.NewPCG(101, 202))
	var accepted [][2]int64
	discards := 0
	for trial := 0; !tree.Exhausted(); trial++ {
		if trial > 20 {
			t.Fatalf("Filter rewind test failed to exhaust")
		}
		w := tree.StartTrial(rng, trial, 0, false)
		x, err := w.ChooseInt(0, 1, 0, DistUniform)
		if err != nil {
			t.Fatalf("trial %d x: %v", trial, err)
		}
		m := w.Mark()
		found := false
		for retry := 0; retry < 10; retry++ {
			y, err := w.ChooseInt(0, 1, 0, DistUniform)
			if err != nil {
				t.Fatalf("trial %d retry %d y: %v", trial, retry, err)
			}
			if x == 1 && y == 1 {
				accepted = append(accepted, [2]int64{x, y})
				found = true
				break
			}
			if w.RewindReject(m) {
				// Local subtree under x completely exhausted -> stop retrying immediately!
				if x == 0 && retry != 1 {
					t.Fatalf("x=0 expected local exhaustion on retry 1 (after 2 values), got retry %d", retry)
				}
				break
			}
		}
		if found {
			w.Commit()
		} else {
			// Local exhaustion already marked x's leaves, so do NOT re-commit aborted cursor.
			w.Abort()
			discards++
		}
	}
	if len(accepted) != 1 || accepted[0] != [2]int64{1, 1} {
		t.Fatalf("accepted = %v, want [[1 1]]", accepted)
	}
	if discards == 0 {
		t.Fatalf("expected at least 1 discard for x=0")
	}

	// Case 2: Retry cap firing BEFORE local subtree exhaustion leaves parent prefix UNMARKED
	// so future trials still explore remaining legal branches under that parent!
	tree2 := newCheckedTree(t)
	rng2 := rand.New(rand.NewPCG(303, 404))
	// Outer x in {0, 1}, inner y in [0, 20], cap = 2 retries, accept iff x == 0 && y == 17.
	foundTarget := false
	for trial := range 200 {
		if tree2.Exhausted() {
			t.Fatalf("trial %d: tree2 prematurely exhausted before finding (0,17)", trial)
		}
		w := tree2.StartTrial(rng2, trial, 0, false)
		x, err := w.ChooseInt(0, 1, 0, DistUniform)
		if err != nil {
			t.Fatalf("trial %d x: %v", trial, err)
		}
		m := w.Mark()
		ok := false
		for range 2 {
			y, err := w.ChooseInt(0, 20, 0, DistUniform)
			if err != nil {
				t.Fatalf("trial %d y: %v", trial, err)
			}
			if x == 0 && y == 17 {
				foundTarget = true
				ok = true
				break
			}
			if w.RewindReject(m) {
				break
			}
		}
		if ok {
			w.Commit()
			break
		}
		w.Abort()
	}
	if !foundTarget {
		t.Fatalf("parent prefix was prematurely pruned after retry cap; never reached (0,17)")
	}

	// Case 3: Singleton rejection inside Filter (0 choices since Mark) commits prefix
	// and reports localExhausted == true immediately on attempt 1.
	tree3 := newCheckedTree(t)
	w3 := tree3.StartTrial(rng2, 0, 0, false)
	m3 := w3.Mark()
	if !w3.RewindReject(m3) {
		t.Fatalf("RewindReject on 0-choice singleton did not return localExhausted=true")
	}
	if !tree3.Exhausted() {
		t.Fatalf("0-choice singleton RewindReject did not exhaust root")
	}

	// Case 4: Abort() followed by Commit() MUST be a no-op: neither committing the aborted
	// path (which would exhaust a 2-value [0,1] domain) nor committing an empty root path.
	tree4 := newCheckedTree(t)
	wa0 := tree4.StartTrial(rng2, 0, 0, false)
	v0, _ := wa0.ChooseInt(0, 1, 0, DistUniform)
	wa0.Commit()
	wa1 := tree4.StartTrial(rng2, 1, 0, false)
	v1, _ := wa1.ChooseInt(0, 1, 0, DistUniform)
	if v1 == v0 {
		t.Fatalf("expected distinct second value over [0,1]")
	}
	wa1.Abort()
	if len(wa1.raw.path) != 0 || len(wa1.raw.zeroScratch) != 0 || !wa1.raw.diverged || !wa1.raw.aborted {
		t.Fatalf("Abort() did not clear cursor state: path=%d zero=%d diverged=%v aborted=%v",
			len(wa1.raw.path), len(wa1.raw.zeroScratch), wa1.raw.diverged, wa1.raw.aborted)
	}
	wa1.Commit() // MUST be a no-op!
	if tree4.Exhausted() {
		t.Fatalf("Abort() followed by Commit() falsely exhausted 2-value tree")
	}
	// Trial 2 must still be able to draw v1 (proving v1 was not committed by Abort+Commit).
	wa2 := tree4.StartTrial(rng2, 2, 0, false)
	v2, err := wa2.ChooseInt(0, 1, 0, DistUniform)
	if err != nil || v2 != v1 {
		t.Fatalf("after Abort+Commit, expected v1=%d to remain unexhausted, got (%d,%v)", v1, v2, err)
	}
	wa2.Commit()
	if !tree4.Exhausted() {
		t.Fatalf("tree4 should exhaust after committing v0 and v1")
	}

	// Case 5: RewindReject properly rewinds both zeroScratch (zero-weight Choice inside Filter)
	// and nodeDepth (during boundary phase boundCap > 0), including nested Filter marks.
	tree5 := newCheckedTree(t)
	w5 := tree5.StartTrial(rng2, 3, 10, false) // trialIdx=3 >= nb=3 -> off-diagonal uses nodeDepth!
	mOuter := w5.Mark()
	// Draw a zero-weight Choice inside Filter and reject -> zeroScratch and nodeDepth must rewind!
	if _, err := w5.ChooseChoice([]uint32{0, 1, 1}, nil, 0, DefaultMaxRecDepth); err != nil {
		t.Fatalf("tree5 ChooseChoice: %v", err)
	}
	if len(w5.raw.zeroScratch) != 1 || w5.raw.nodeDepth != 1 {
		t.Fatalf("expected zeroScratch=1 nodeDepth=1 before rewind, got %d %d", len(w5.raw.zeroScratch), w5.raw.nodeDepth)
	}
	if w5.RewindReject(mOuter) {
		t.Fatalf("tree5 prematurely reported local exhaustion after 1 of 2 arms")
	}
	if len(w5.raw.zeroScratch) != 0 || w5.raw.nodeDepth != 0 {
		t.Fatalf("RewindReject failed to restore zeroScratch=%d nodeDepth=%d", len(w5.raw.zeroScratch), w5.raw.nodeDepth)
	}
	// Nested Mark: second arm succeeds outer filter, inner Mark rejects and rewinds inner only.
	if _, err := w5.ChooseChoice([]uint32{0, 1, 1}, nil, 0, DefaultMaxRecDepth); err != nil {
		t.Fatalf("tree5 outer retry: %v", err)
	}
	mInner := w5.Mark()
	if _, err := w5.ChooseChoice([]uint32{0, 0, 1, 1}, nil, 0, DefaultMaxRecDepth); err != nil {
		t.Fatalf("tree5 inner draw: %v", err)
	}
	if len(w5.raw.zeroScratch) != 3 || w5.raw.nodeDepth != 2 {
		t.Fatalf("expected zeroScratch=3 nodeDepth=2 inside nested mark, got %d %d", len(w5.raw.zeroScratch), w5.raw.nodeDepth)
	}
	if w5.RewindReject(mInner) {
		t.Fatalf("nested RewindReject prematurely exhausted 2-arm inner choice")
	}
	if len(w5.raw.zeroScratch) != 1 || w5.raw.nodeDepth != 1 {
		t.Fatalf("nested RewindReject failed to restore outer mark state: zeroScratch=%d nodeDepth=%d", len(w5.raw.zeroScratch), w5.raw.nodeDepth)
	}
	w5.Abort()

	// Case 6: Multi-level resyncFromRoot traversal across a non-empty root prefix (prefIdx>0),
	// internal branch transition (resetting prefIdx=0), and child prefix.
	tree6 := newCheckedTree(t)
	w6a := tree6.StartTrial(rng2, 0, 0, false)
	w6a.advance(prefixStep{key: 9, domLo: 0, domHi: 10, finite: true})
	w6a.advance(prefixStep{key: 1, domLo: 0, domHi: 10, finite: true})
	w6a.advance(prefixStep{key: 0, domLo: 0, domHi: 10, finite: true})
	w6a.advance(prefixStep{key: 0, domLo: 0, domHi: 1, finite: true})
	w6a.Commit()
	w6b := tree6.StartTrial(rng2, 1, 0, false)
	w6b.advance(prefixStep{key: 9, domLo: 0, domHi: 10, finite: true})
	w6b.advance(prefixStep{key: 0, domLo: 0, domHi: 10, finite: true})
	w6b.advance(prefixStep{key: 1, domLo: 0, domHi: 10, finite: true})
	w6b.advance(prefixStep{key: 0, domLo: 0, domHi: 1, finite: true})
	w6b.Commit()
	// Now root has prefix=[9] (prefixLen=1 -> prefIdx reaches 1 before descending via getChild(0)
	// which MUST reset prefIdx=0 for child's prefix!).
	w6c := tree6.StartTrial(rng2, 2, 0, false)
	w6c.advance(prefixStep{key: 9, domLo: 0, domHi: 10, finite: true})
	w6c.advance(prefixStep{key: 0, domLo: 0, domHi: 10, finite: true})
	w6c.advance(prefixStep{key: 0, domLo: 0, domHi: 10, finite: true})
	m6 := w6c.Mark()
	c0, err := w6c.ChooseU64(0, 1, func(*rand.Rand) uint64 { return 0 }, nil)
	if err != nil || c0 != 0 {
		t.Fatalf("tree6 retry 0 c = (%d,%v), want 0", c0, err)
	}
	if w6c.RewindReject(m6) {
		t.Fatalf("tree6 prematurely exhausted after rejecting c=0 alone")
	}
	c1, err := w6c.ChooseU64(0, 1, func(*rand.Rand) uint64 { return 0 }, nil)
	if err != nil || c1 != 1 {
		t.Fatalf("tree6 retry 1 after multi-level resyncFromRoot = (%d,%v), want 1", c1, err)
	}
	if !w6c.RewindReject(m6) {
		t.Fatalf("tree6 failed to detect local exhaustion after rejecting both c=0 and c=1")
	}
	w6c.Abort()

	// Case 7: resyncFromRoot with a compressed 2-step root prefix (prefIdx increments twice before Mark).
	tree7 := newCheckedTree(t)
	w7 := tree7.StartTrial(rng2, 0, 0, false)
	w7.advance(prefixStep{key: 5, domLo: 0, domHi: 10, finite: true})
	w7.advance(prefixStep{key: 6, domLo: 0, domHi: 10, finite: true})
	m7 := w7.Mark()
	if c, err := w7.ChooseU64(0, 1, func(*rand.Rand) uint64 { return 0 }, nil); err != nil || c != 0 {
		t.Fatalf("tree7 retry 0 = (%d,%v), want 0", c, err)
	}
	if w7.RewindReject(m7) {
		t.Fatalf("tree7 prematurely exhausted after c=0")
	}
	if c, err := w7.ChooseU64(0, 1, func(*rand.Rand) uint64 { return 0 }, nil); err != nil || c != 1 {
		t.Fatalf("tree7 retry 1 after prefix resyncFromRoot = (%d,%v), want 1", c, err)
	}
	if !w7.RewindReject(m7) {
		t.Fatalf("tree7 failed to exhaust after c=1")
	}
	w7.Abort()

	// Case 8: Non-committing Rewind(m) for nested retry-cap unwinds:
	// (a) Outer Filter over OneOf(hardFilteredArm, easyArm): when inner Filter on arm 0 hits
	//     its local retry cap (2 attempts over [0..4] rejecting < 4), inner RewindReject commits
	//     the 2 attempted inner leaves [0, v0] and [0, v1], while outer Rewind(mOuter) rewinds
	//     [0] back to root WITHOUT marking arm 0 exhausted, allowing the outer retry to explore
	//     arm 1 immediately and subsequent trials to finish exhausting all remaining leaves under arm 0.
	tree8 := newCheckedTree(t)
	rng8 := rand.New(rand.NewPCG(707, 808))
	seen8 := make(map[string]bool)
	sawOuterRetryToEasy := false
	for trial := 0; !tree8.Exhausted(); trial++ {
		if trial > 20 {
			t.Fatalf("nested retry-cap Rewind tree8 failed to exhaust")
		}
		w8 := tree8.StartTrial(rng8, trial, 0, false)
		if trial == 0 {
			// Force outerTry=0 onto arm 0 (tries {0, 1} -> hits inner retry cap -> Rewind(mOuter8)),
			// then outerTry=1 onto arm 1 -> proves arm 0 stayed unmarked AND outer retry immediately succeeds!
			w8.SetHint(&stubHintSource{choices: []uint64{0, 1}, uints: []uint64{0, 1}})
		}
		acceptedTrial := false
		for outerTry := range 4 {
			mOuter8 := w8.Mark()
			arm, err := w8.ChooseChoice([]uint32{1, 1}, nil, 0, DefaultMaxRecDepth)
			if err != nil {
				t.Fatalf("tree8 trial %d outerTry %d ChooseChoice: %v", trial, outerTry, err)
			}
			if arm == 1 {
				if outerTry > 0 {
					sawOuterRetryToEasy = true
				}
				seen8["arm1"] = true
				acceptedTrial = true
				break
			}
			// Arm 0: inner Filter with retryCap = 2 accepting only interior non-boundary v == 3 over [0..4]
			// (so boundary trial 0 attempts {0, 4} and hits the inner retry cap!).
			innerOK := false
			innerExh := false
			for range 2 {
				mInner8 := w8.Mark()
				v, err := w8.ChooseUint(0, 4, 0, DistBiased)
				if err != nil {
					t.Fatalf("tree8 trial %d arm0 ChooseUint: %v", trial, err)
				}
				if v == 3 {
					seen8["arm0:3"] = true
					innerOK = true
					break
				}
				seen8[fmt.Sprintf("arm0:%d:rej", v)] = true
				if w8.RewindReject(mInner8) {
					innerExh = true
					break
				}
			}
			if innerOK {
				acceptedTrial = true
				break
			}
			if innerExh {
				if w8.RewindReject(mOuter8) {
					break
				}
				continue
			}
			// Inner retry cap fired before arm 0 exhausted: unwind to mOuter8 WITHOUT committing [0]!
			if w8.Rewind(mOuter8) {
				t.Fatalf("tree8 Rewind(mOuter8) falsely reported root exhausted after partial arm 0")
			}
		}
		if acceptedTrial {
			w8.Commit()
		} else {
			w8.Abort()
		}
	}
	if !sawOuterRetryToEasy {
		t.Fatalf("tree8 never exercised outer retry after inner retry-cap Rewind")
	}
	want8 := []string{"arm1", "arm0:0:rej", "arm0:1:rej", "arm0:2:rej", "arm0:3", "arm0:4:rej"}
	for _, k := range want8 {
		if !seen8[k] {
			t.Fatalf("tree8 missing expected leaf %q (seen=%v)", k, seen8)
		}
	}

	// (b) Non-zero outer Mark preservation across Rewind: preserves outer pathLen, outer zeroScratch
	//     (so post-rewind zero-weight Choice does not overwrite outer zeroOff), and outer nodeDepth
	//     (so off-diagonal boundary-phase draws after Rewind use restored nodeDepth), and reports
	//     localExhausted == true when inner RewindRejects already exhausted the marked subtree.
	tree8b := newCheckedTree(t)
	w8b := tree8b.StartTrial(rng8, 3, 10, false) // trialIdx=3 >= nb=3 -> off-diagonal boundaryStartIdx(3, nodeDepth, 3)!
	outerArm, err := w8b.ChooseChoice([]uint32{0, 1, 1}, nil, 0, DefaultMaxRecDepth)
	if err != nil || outerArm != 1 {
		t.Fatalf("tree8b outer ChooseChoice = (%d,%v), want 1", outerArm, err)
	}
	mMid := w8b.Mark() // pathLen=1, zeroLen=1 ([0]), nodeDepth=1
	if _, err := w8b.ChooseChoice([]uint32{1, 0, 1}, nil, 0, DefaultMaxRecDepth); err != nil {
		t.Fatalf("tree8b inner discarded ChooseChoice: %v", err)
	}
	if w8b.Rewind(mMid) {
		t.Fatalf("tree8b Rewind(mMid) on uncommitted subtree returned localExhausted=true")
	}
	// Post-rewind ChooseChoice runs at restored nodeDepth=2 ((3+2)%2 == 1 -> arms[1] == 1),
	// and off-diagonal 3-arm ChooseChoice([1,1,1]) runs at nodeDepth=3 ((3+3)%3 == 0 -> arm 0,
	// whereas stale nodeDepth=4 gives arm 1 and zeroed nodeDepth=2 gives arm 2).
	if postArm, err := w8b.ChooseChoice([]uint32{1, 1, 0}, nil, 0, DefaultMaxRecDepth); err != nil || postArm != 1 {
		t.Fatalf("tree8b post-rewind ChooseChoice = (%d,%v), want 1", postArm, err)
	}
	if bArm, err := w8b.ChooseChoice([]uint32{1, 1, 1}, nil, 0, DefaultMaxRecDepth); err != nil || bArm != 0 {
		t.Fatalf("tree8b post-rewind 3-arm boundary ChooseChoice = (%d,%v), want 0 (restored nodeDepth)", bArm, err)
	}
	w8b.Commit()

	// Verify outer zeroScratch integrity directly by exhausting all 4 legal leaves (outer in {1,2} x inner in {0,1}):
	// if Rewind truncated zeroScratch to 0 instead of m.zeroLen, post-rewind ChooseChoice([1,1,0]) would overwrite
	// outer zeroScratch[0] from 0 to 2, leaving outer arm 0 unexhausted!
	tree8z := newCheckedTree(t)
	wz0 := tree8z.StartTrial(rng8, 0, 0, false)
	_, _ = wz0.ChooseChoice([]uint32{0, 1, 1}, nil, 0, DefaultMaxRecDepth) // outer zeroScratch=[0], boundary off -> picks 1 or 2
	mZ := wz0.Mark()
	_, _ = wz0.ChooseChoice([]uint32{1, 0, 1}, nil, 0, DefaultMaxRecDepth) // appends 1 at zeroScratch[1]
	if wz0.Rewind(mZ) {
		t.Fatalf("tree8z Rewind(mZ) = true, want false")
	}
	_, _ = wz0.ChooseChoice([]uint32{1, 1, 0}, nil, 0, DefaultMaxRecDepth) // appends 2 at zeroScratch[1] (would overwrite [0] if zeroLen zeroed!)
	wz0.Commit()
	for step := range 3 {
		if tree8z.Exhausted() {
			t.Fatalf("tree8z exhausted too early at step %d", step)
		}
		wz := tree8z.StartTrial(rng8, step+1, 0, true)
		armZ, err := wz.ChooseChoice([]uint32{0, 1, 1}, nil, 0, DefaultMaxRecDepth)
		if err != nil {
			t.Fatalf("tree8z step %d outer ChooseChoice: %v", step, err)
		}
		if _, err := wz.ChooseChoice([]uint32{1, 1, 0}, nil, 0, DefaultMaxRecDepth); err != nil {
			t.Fatalf("tree8z step %d inner ChooseChoice (arm=%d): %v", step, armZ, err)
		}
		wz.Commit()
	}
	if !tree8z.Exhausted() {
		t.Fatalf("tree8z failed to exhaust after all 4 legal (outer in {1,2} x inner in {0,1}) leaves — outer zeroScratch corrupted!")
	}

	// Verify Rewind(m) returns localExhausted == true once inner RewindRejects have exhausted m's subtree.
	tree8e := newCheckedTree(t)
	we := tree8e.StartTrial(rng8, 0, 0, false)
	_, _ = we.ChooseBool(0.5)
	mSub := we.Mark()
	for range 2 {
		mLeaf := we.Mark()
		_, _ = we.ChooseBool(0.5)
		_ = we.RewindReject(mLeaf)
	}
	if !we.Rewind(mSub) {
		t.Fatalf("Rewind(mSub) = false after inner RewindRejects exhausted mSub's subtree, want true")
	}
	we.Abort()

	// (c) Direct mid-prefix unsplit-leaf Rewind after a diverged draw (0 < prefIdx < nd.prefixLen,
	//     w.diverged: true -> false): Trial 0 commits 2-step compressed leaf [U(0), B(false)],
	//     Trial 1 steps U(0) (prefIdx == 1 < prefixLen == 2), marks m, draws B(true) (diverged == true),
	//     calls Rewind(m) (restoring prefIdx == 1 and diverged == false without splitting the leaf),
	//     and verifies a subsequent hinted ChooseBool(0.5) (HintBool -> false) avoids exhausted B(false).
	tree8m := newCheckedTree(t)
	wm80 := tree8m.StartTrial(rng8, 0, 0, false)
	wm80.SetHint(&stubHintSource{uints: []uint64{0}, bools: []bool{false}})
	_, _ = wm80.ChooseUint(0, 3, 0, DistUniform)
	_, _ = wm80.ChooseBool(0.5)
	wm80.Commit()

	wm81 := tree8m.StartTrial(rng8, 1, 0, false)
	wm81.SetHint(&stubHintSource{uints: []uint64{0}, bools: []bool{true, false}})
	if u, err := wm81.ChooseUint(0, 3, 0, DistUniform); err != nil || u != 0 {
		t.Fatalf("tree8m ChooseUint = (%d,%v), want 0", u, err)
	}
	if wm81.raw.prefIdx != 1 || wm81.raw.diverged {
		t.Fatalf("tree8m before diverged Bool: prefIdx=%d diverged=%v, want 1 false", wm81.raw.prefIdx, wm81.raw.diverged)
	}
	mPref := wm81.Mark()
	if b, err := wm81.ChooseBool(0.5); err != nil || !b || !wm81.raw.diverged {
		t.Fatalf("tree8m diverged ChooseBool = (%v,%v) diverged=%v, want true nil true", b, err, wm81.raw.diverged)
	}
	if wm81.Rewind(mPref) {
		t.Fatalf("tree8m mid-prefix Rewind returned localExhausted=true, want false")
	}
	if wm81.raw.prefIdx != 1 || wm81.raw.diverged {
		t.Fatalf("tree8m after mid-prefix Rewind: prefIdx=%d diverged=%v, want 1 false", wm81.raw.prefIdx, wm81.raw.diverged)
	}
	if bAfter, err := wm81.ChooseBool(0.5); err != nil || !bAfter {
		t.Fatalf("tree8m post-Rewind ChooseBool with false hint chose exhausted B(false): (%v,%v)", bAfter, err)
	}
	wm81.Commit()
}

func TestLargeChoiceSHA256DigestKeyingAndValueSetDedup(t *testing.T) {
	// Non-enumerable Bytes(300, 300) (>256B -> SHA-256 digest keying) + Bool(0.5) child.
	// Also test <=256B non-enumerable Bytes(10, 10) over full 256-byte alphabet (256^10 overflows uint64).
	tree := newCheckedTree(t)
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
	if len(tree.raw.nodes[tree.raw.root].exhaustedInts.Spans()) != 0 {
		t.Fatalf("isValue branch node polluted exhaustedInts: %+v", tree.raw.nodes[tree.raw.root].exhaustedInts.Spans())
	}

	// Exact 256B vs 257B digest-keying threshold boundary (<=256B exact, >256B SHA-256).
	threshTree := newCheckedTree(t)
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
	smallTree := newCheckedTree(t)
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
	smallDedupB := newCheckedTree(t)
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
	smallRTree := newCheckedTree(t)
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
	smallDedupR := newCheckedTree(t)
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
	rTree := newCheckedTree(t)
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
	// committed overflow value, so both ChooseBytes and ChooseRunes MUST retry and return a distinct value.
	dedupBTree := newCheckedTree(t)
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

	dedupRTree := newCheckedTree(t)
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
		pTree := newCheckedTree(t)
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

	// AdversarialUTF8 hits adversarial pool frequently, whereas UTF8 produces printable ASCII & BMP & adversarial.
	advSet := make(map[rune]bool, ir.AdversarialRuneCount)
	for i := range ir.AdversarialRuneCount {
		advSet[ir.AdversarialRuneAt(i)] = true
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
	tbl := mustFromRuneTables(t, &unicode.RangeTable{R16: []unicode.Range16{{Lo: '0', Hi: '9', Stride: 1}}})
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
	intTree := newCheckedTree(t)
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

	uintTree := newCheckedTree(t)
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
	fTree := newCheckedTree(t)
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

	loF32Bias, hiF32Bias, _ := ir.Float32RangeBounds(-1e6, 1e6, ir.FloatSubnormal)
	tgtF32Bias, _ := ir.FloatShrinkTargetRank(32, ir.FloatSubnormal, loF32Bias, hiF32Bias)
	f32BiasTree := newCheckedTree(t)
	f32Near := 0
	for trial := range walkTrials {
		w := f32BiasTree.StartTrial(rng, trial, 0, false)
		rk, err := w.ChooseFloatRank(32, ir.FloatSubnormal, loF32Bias, hiF32Bias, DistBiased)
		if err != nil {
			t.Fatalf("biased 32-bit ChooseFloatRank trial %d: %v", trial, err)
		}
		w.Commit()
		var d uint64
		if rk >= tgtF32Bias {
			d = rk - tgtF32Bias
		} else {
			d = tgtF32Bias - rk
		}
		if d <= 1<<18 {
			f32Near++
		}
	}
	if f32Near < 20 {
		t.Fatalf("ChooseFloatRank(32, FloatSubnormal, DistBiased) landed near target rank only %d/%d times",
			f32Near, walkTrials)
	}

	lenTree := newCheckedTree(t)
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
	mrRuneTree := newCheckedTree(t)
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
	// distinct adversarial hits on length-1 strings is len(advSet) (~41), whereas under
	// uniform sampling across 1,112,064 scalars the expected count in 200 trials is <0.01.
	if mrAdvHits < len(advSet)/2 {
		t.Fatalf("ChooseRunes(AdversarialUTF8) hit adversarial pool only %d/%d times (pool=%d)", mrAdvHits, walkTrials, len(advSet))
	}

	singleRuneTree := newCheckedTree(t)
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
		if b, err := newCheckedTree(t).StartTrial(rng, 0, 0, false).ChooseBool(0.9); err != nil {
			t.Fatalf("ChooseBool(0.9): %v", err)
		} else if b {
			hiTrues++
		}
		if b, err := newCheckedTree(t).StartTrial(rng, 0, 0, false).ChooseBool(0.1); err != nil {
			t.Fatalf("ChooseBool(0.1): %v", err)
		} else if b {
			loTrues++
		}
	}
	if hiTrues < 150 || loTrues > 50 {
		t.Fatalf("ChooseBool(0.9)=%d/200 ChooseBool(0.1)=%d/200, expected strong probability separation", hiTrues, loTrues)
	}

	// 2. Paired DistUniform / LenUniform controls stay spread (do NOT exhibit biased target concentration).
	uIntTree := newCheckedTree(t)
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

	uUintTree := newCheckedTree(t)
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

	uFTree := newCheckedTree(t)
	uFNear := 0
	var uFQ [4]int
	for trial := range walkTrials {
		// Use non-zero boundaryTrials (walkTrials/4) to verify DistUniform suppresses
		// FloatBoundaryRanks even when w.inBoundaryPhase() is true.
		w := uFTree.StartTrial(rng, trial, walkTrials/4, false)
		rk, err := w.ChooseFloatRank(64, 0, loF, hiF, DistUniform)
		if err != nil {
			t.Fatalf("uniform ChooseFloatRank trial %d: %v", trial, err)
		}
		w.Commit()
		fv, _ := ir.RankToFloat64(rk, 0)
		switch {
		case fv < -5e5:
			uFQ[0]++
		case fv < 0:
			uFQ[1]++
		case fv < 5e5:
			uFQ[2]++
		default:
			uFQ[3]++
		}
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
	if uFNear != 0 {
		t.Fatalf("ChooseFloatRank(DistUniform) leaked boundary/target bias near +0.0: %d/%d", uFNear, walkTrials)
	}
	for qi, c := range uFQ {
		if c < walkTrials/8 || c > (3*walkTrials)/8 {
			t.Fatalf("ChooseFloatRank(DistUniform) [-1e6,1e6] quartile %d count = %d/%d (quartiles=%v), want real-interval uniform",
				qi, c, walkTrials, uFQ)
		}
	}

	// Verify 32-bit + non-zero FloatSubnormal flags pass through ChooseFloatRank(..., DistUniform)
	// across a multi-exponent zero-straddling interval [-1000, +1000] (where bits->64 collapses outer
	// quartiles to ~0 and flags->0 skews positive ranks to ~80%).
	loMulti32, hiMulti32, _ := ir.Float32RangeBounds(-1000.0, 1000.0, ir.FloatSubnormal)
	uF32Tree := newCheckedTree(t)
	var uF32Q [4]int
	for trial := range walkTrials {
		w := uF32Tree.StartTrial(rng, trial, walkTrials/4, false)
		rk, err := w.ChooseFloatRank(32, ir.FloatSubnormal, loMulti32, hiMulti32, DistUniform)
		if err != nil {
			t.Fatalf("uniform 32-bit subnormal ChooseFloatRank trial %d: %v", trial, err)
		}
		w.Commit()
		fv, ok := ir.RankToFloat32(rk, ir.FloatSubnormal)
		if !ok || fv < -1000.0 || fv > 1000.0 {
			t.Fatalf("32-bit subnormal ChooseFloatRank rank %d decoded to (%v,%v)", rk, fv, ok)
		}
		switch {
		case fv < -500.0:
			uF32Q[0]++
		case fv < 0:
			uF32Q[1]++
		case fv < 500.0:
			uF32Q[2]++
		default:
			uF32Q[3]++
		}
	}
	for qi, c := range uF32Q {
		if c < 30 || c > 75 {
			t.Fatalf("ChooseFloatRank(32, FloatSubnormal, DistUniform) [-1000,1000] quartile %d = %d/%d (quartiles=%v)",
				qi, c, walkTrials, uF32Q)
		}
	}

	uLenTree := newCheckedTree(t)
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
	//    Exact uniform yields ~3.6 hits on edge 200, whereas Step 5 NearestUnexhausted fallback would pile ~156 hits on 200!
	tSmallStep4 := newCheckedTree(t)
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

func TestRecursiveDepthLinearBiasAndSwarmFirstPos(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x7777, 0x8888))

	// 1. Inside SpanRecursive (recDepth >= 1), firstPos (2 for [0, 0, 1, 1]) MUST always remain
	//    Swarm-enabled, while at recDepth == 0 Swarm strictly masks arm 2 out.
	weightsWithLeadingZeros := []uint32{0, 0, 1, 1}
	swarmOnlyArm3 := []bool{false, false, false, true}

	for trial := range 20 {
		w := newCheckedTree(t).StartTrial(rng, trial, 5, false)
		arm, err := w.ChooseChoice(weightsWithLeadingZeros, swarmOnlyArm3, 0, DefaultMaxRecDepth)
		if err != nil || arm != 3 {
			t.Fatalf("recDepth=0 Swarm trial %d picked (%d,%v), want arm 3", trial, arm, err)
		}
	}

	wb1 := newCheckedTree(t).StartTrial(rng, 0, 10, false)
	if arm, err := wb1.ChooseChoice(weightsWithLeadingZeros, swarmOnlyArm3, 1, DefaultMaxRecDepth); err != nil || arm != 2 {
		t.Fatalf("recDepth=1 boundary trial 0 with Swarm [F,F,F,T] picked (%d,%v), want firstPos=2", arm, err)
	}
	var saw2, saw3 bool
	for range 64 {
		w := newCheckedTree(t).StartTrial(rng, 0, 0, false)
		arm, err := w.ChooseChoice(weightsWithLeadingZeros, swarmOnlyArm3, 1, DefaultMaxRecDepth)
		if err != nil || (arm != 2 && arm != 3) {
			t.Fatalf("recDepth=1 weighted Swarm picked (%d,%v)", arm, err)
		}
		if arm == 2 {
			saw2 = true
		} else {
			saw3 = true
		}
	}
	if !saw2 || !saw3 {
		t.Fatalf("recDepth=1 weighted Swarm failed to sample both firstPos=2 and arm 3: saw2=%v saw3=%v", saw2, saw3)
	}

	// 1b. Joint (1 <= recDepth <= 15) x Swarm with a Swarm-disabled non-firstPos positive arm:
	//     baseWeights = [0, 1, 100, 12], swarmEnabled = [false, false, false, true]:
	//     firstPos = 1 (forced enabled by recDepth >= 1), arm 2 (weight 100) MUST remain Swarm-masked
	//     while {1, 3} are unexhausted, and at recDepth = 15 linear bias favors firstPos = 1 over arm 3!
	jointWts := []uint32{0, 1, 100, 12}
	jointSwarm := []bool{false, false, false, true}
	for trial := range 40 {
		w := newCheckedTree(t).StartTrial(rng, trial, 5, false)
		arm, err := w.ChooseChoice(jointWts, jointSwarm, 1, DefaultMaxRecDepth)
		if err != nil || (arm != 1 && arm != 3) {
			t.Fatalf("recDepth=1 joint Swarm leaked masked arm 2: got (%d,%v)", arm, err)
		}
	}
	// Once {1, 3} are exhausted in a single Tree at recDepth = 1, trial 2 MUST fall back to masked arm 2.
	jointTree := newCheckedTree(t)
	for trial := range 2 {
		wj := jointTree.StartTrial(rng, trial, 10, false)
		arm, err := wj.ChooseChoice(jointWts, jointSwarm, 1, DefaultMaxRecDepth)
		if err != nil || (arm != 1 && arm != 3) {
			t.Fatalf("jointTree trial %d = (%d,%v)", trial, arm, err)
		}
		wj.Commit()
	}
	wjFallback := jointTree.StartTrial(rng, 2, 10, false)
	if arm, err := wjFallback.ChooseChoice(jointWts, jointSwarm, 1, DefaultMaxRecDepth); err != nil || arm != 2 {
		t.Fatalf("jointTree fallback after exhausting {1,3} = (%d,%v), want 2", arm, err)
	}
	wjFallback.Commit()

	// At recDepth = 16 under jointSwarm (DefaultMaxRecDepth = 17), arm 2 MUST remain masked (0 hits) while linear bias
	// favors firstPos = 1 (effFirst = 14*1 + 13*12 = 170) over arm 3 (eff3 = 1*12 = 12 -> ~93.4% arm 1!).
	var joint16Hits1, joint16Hits3 int
	for range 200 {
		arm, err := newCheckedTree(t).StartTrial(rng, 0, 0, false).ChooseChoice(jointWts, jointSwarm, DefaultMaxRecDepth-1, DefaultMaxRecDepth)
		if err != nil || (arm != 1 && arm != 3) {
			t.Fatalf("recDepth=16 joint Swarm picked (%d,%v), expected only {1,3}", arm, err)
		}
		if arm == 1 {
			joint16Hits1++
		} else {
			joint16Hits3++
		}
	}
	if joint16Hits1 < 165 || joint16Hits3 == 0 {
		t.Fatalf("recDepth=16 joint Swarm failed linear bias: arm1=%d arm3=%d", joint16Hits1, joint16Hits3)
	}

	// Mismatched-length swarmEnabled slices (shorter or longer than baseWeights) MUST be ignored cleanly without panic.
	if arm, err := newCheckedTree(t).StartTrial(rng, 1, 10, false).ChooseChoice([]uint32{1, 1}, []bool{false}, 0, DefaultMaxRecDepth); err != nil || arm != 1 {
		t.Fatalf("short swarmEnabled ChooseChoice = (%d,%v), want boundary arm 1", arm, err)
	}
	// Over-long []bool{false, true, false} on trialIdx=0, boundCap=10: if honored via >=, picks arm 1,
	// ignoring mismatched-length Swarm picks boundary arm 0!
	if arm, err := newCheckedTree(t).StartTrial(rng, 0, 10, false).ChooseChoice([]uint32{1, 1}, []bool{false, true, false}, 0, DefaultMaxRecDepth); err != nil || arm != 0 {
		t.Fatalf("long swarmEnabled ChooseChoice = (%d,%v), want boundary arm 0", arm, err)
	}

	// 2. Boundary phase cutoff at recDepth == 4:
	for range 20 {
		w3 := newCheckedTree(t).StartTrial(rng, 1, 10, false)
		if arm, err := w3.ChooseChoice([]uint32{1, 1}, nil, 3, DefaultMaxRecDepth); err != nil || arm != 1 {
			t.Fatalf("recDepth=3 boundary trial 1 picked (%d,%v), want deterministic arm 1", arm, err)
		}
	}
	arm0AtDepth4BoundaryTrial := 0
	for range 100 {
		w4 := newCheckedTree(t).StartTrial(rng, 1, 10, false)
		arm, err := w4.ChooseChoice([]uint32{1, 1}, nil, 4, DefaultMaxRecDepth)
		if err != nil {
			t.Fatal(err)
		}
		if arm == 0 {
			arm0AtDepth4BoundaryTrial++
		}
	}
	if arm0AtDepth4BoundaryTrial < 30 || arm0AtDepth4BoundaryTrial > 80 {
		t.Fatalf("recDepth=4 during trialIdx<boundCap did not switch to linear bias: arm0=%d/100", arm0AtDepth4BoundaryTrial)
	}

	// 3. Maximum recursion depth recDepth >= DefaultMaxRecDepth (17):
	//    Forces firstPos deterministically across AUTO (lifting Swarm mask and ignoring HintChoice) and
	//    MustExhaust, emitting zero ChoiceTree steps and consuming zero HintSource calls.
	for _, depth := range []int{DefaultMaxRecDepth, DefaultMaxRecDepth + 1, 32} {
		for _, mustExh := range []bool{false, true} {
			tr := newCheckedTree(t)
			h := &stubHintSource{choices: []uint64{3}}
			wd := tr.StartTrial(rng, 1, 10, mustExh)
			wd.SetHint(h)
			arm, err := wd.ChooseChoice([]uint32{0, 0, 1, 1_000_000}, swarmOnlyArm3, depth, DefaultMaxRecDepth)
			if err != nil || arm != 2 {
				t.Fatalf("depth=%d mustExh=%v ChooseChoice = (%d,%v), want forced firstPos=2", depth, mustExh, arm, err)
			}
			if h.calls != 0 || len(wd.raw.path) != 0 || wd.raw.nodeDepth != 0 {
				t.Fatalf("depth=%d mustExh=%v emitted hintCalls=%d pathLen=%d nodeDepth=%d, want 0/0/0",
					depth, mustExh, h.calls, len(wd.raw.path), wd.raw.nodeDepth)
			}
			wd.Commit()
			if !tr.Exhausted() {
				t.Fatalf("depth=%d forced ChooseChoice did not behave as 0-choice singleton", depth)
			}
		}
	}

	// 4. Verify uint32 MaxUint32 weights never overflow 64-bit arithmetic at recDepth = DefaultMaxRecDepth - 1 (16).
	maxWts := []uint32{0, math.MaxUint32, math.MaxUint32, math.MaxUint32}
	var maxHits1 int
	for range 200 {
		arm, err := newCheckedTree(t).StartTrial(rng, 0, 0, false).ChooseChoice(maxWts, nil, DefaultMaxRecDepth-1, DefaultMaxRecDepth)
		if err != nil || arm == 0 {
			t.Fatalf("MaxUint32 depth 16 = (%d,%v)", arm, err)
		}
		if arm == 1 {
			maxHits1++
		}
	}
	if maxHits1 < 170 {
		t.Fatalf("MaxUint32 depth 16 overflowed weight bias: hits=%d/200", maxHits1)
	}

	// 5. When firstPos is already exhausted at a ChoiceTree node, recDepth >= 4 MUST preserve
	//    remaining unexhausted arms' relative weights (firstWt == 0 guard).
	exhFirstTree := newCheckedTree(t)
	wf0 := exhFirstTree.StartTrial(rng, 0, 0, false)
	wf0.SetHint(&stubHintSource{choices: []uint64{0}})
	if a, err := wf0.ChooseChoice([]uint32{1, 1, 100}, nil, DefaultMaxRecDepth-1, DefaultMaxRecDepth); err != nil || a != 0 {
		t.Fatalf("exhaust firstPos setup = (%d,%v)", a, err)
	}
	wf0.Commit()

	arm2Hits := 0
	for range 100 {
		wf := exhFirstTree.StartTrial(rng, 1, 0, false)
		a, err := wf.ChooseChoice([]uint32{1, 1, 100}, nil, DefaultMaxRecDepth-1, DefaultMaxRecDepth)
		if err != nil || a == 0 {
			t.Fatalf("exhausted firstPos draw = (%d,%v)", a, err)
		}
		if a == 2 {
			arm2Hits++
		}
		wf.Abort()
	}
	if arm2Hits < 85 {
		t.Fatalf("exhausted firstPos lost relative weights [1, 100] at recDepth=16: arm2Hits=%d/100", arm2Hits)
	}

	// 6. MustExhaust MUST NOT apply recDepth = 16 linear bias (arm 1 with weight 1,000,000 wins on trial 0).
	wm := newCheckedTree(t).StartTrial(rng, 0, 0, true)
	if arm, err := wm.ChooseChoice([]uint32{1, 1_000_000}, nil, DefaultMaxRecDepth-1, DefaultMaxRecDepth); err != nil || arm != 1 {
		t.Fatalf("MustExhaust applied recDepth=16 bias: got (%d,%v), want arm 1", arm, err)
	}
}

func TestHintSourceSteeringAndDeduplication(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x5151, 0x6262))

	// 1. Exact steering and domain-argument forwarding across all 7 primitives during boundary phase
	//    (hints override boundary phase!), verifying ChooseBytes and ChooseRunes do NOT steal HintInt
	//    from subsequent ChooseLen/ChooseInt, and singletons consume ZERO hints.
	t.Run("all_primitives_forwarding_and_singleton_alignment", func(t *testing.T) {
		tree := newCheckedTree(t)
		flFlags := ir.FloatSubnormal
		loF, hiF, _ := ir.Float32RangeBounds(-50.0, 100.0, flFlags)
		wantFloatRank, _ := ir.Float32ToRank(12.5, flFlags)
		bAlpha := ir.ByteRangeAlphabet('a', 'f')
		rAlpha := ir.ASCIIAlphabet()

		hint := &stubHintSource{
			bools:   []bool{true},
			choices: []uint64{2},
			ints:    []int64{-42, 4}, // -42 for ChooseInt, 4 for external ChooseLen!
			uints:   []uint64{777},
			floats:  []uint64{wantFloatRank},
			bytesV:  [][]byte{[]byte("cafe")},
			runesV:  []string{"hi!", "Z"}, // "hi!" for ChooseRunes, "Z" for ChooseRune!
		}

		// trialIdx=0 < boundCap=10: without hints, boundary phase would pick false, arm 0, target 0, etc.
		w := tree.StartTrial(rng, 0, 10, false)
		w.SetHint(hint)

		// Singletons across every primitive (including recDepth >= DefaultMaxRecDepth on ChooseChoice) must consume ZERO hints.
		if b, err := w.ChooseBool(0); err != nil || b {
			t.Fatalf("Bool(0) = (%v,%v)", b, err)
		}
		if b, err := w.ChooseBool(1); err != nil || !b {
			t.Fatalf("Bool(1) = (%v,%v)", b, err)
		}
		if c, err := w.ChooseChoice([]uint32{0, 5, 0}, nil, 0, DefaultMaxRecDepth); err != nil || c != 1 {
			t.Fatalf("singleton Choice = (%d,%v)", c, err)
		}
		if c, err := w.ChooseChoice([]uint32{0, 2, 7}, []bool{false, false, true}, DefaultMaxRecDepth, DefaultMaxRecDepth); err != nil || c != 1 {
			t.Fatalf("depth-17 forced Choice = (%d,%v), want firstPos=1", c, err)
		}
		if iv, err := w.ChooseInt(9, 9, 9, DistBiased); err != nil || iv != 9 {
			t.Fatalf("singleton Int = (%d,%v)", iv, err)
		}
		if uv, err := w.ChooseUint(9, 9, 9, DistBiased); err != nil || uv != 9 {
			t.Fatalf("singleton Uint = (%d,%v)", uv, err)
		}
		if fr, err := w.ChooseFloatRank(32, flFlags, loF, loF, DistBiased); err != nil || fr != loF {
			t.Fatalf("singleton FloatRank = (%d,%v)", fr, err)
		}
		if ln, err := w.ChooseLen(3, 3, LenSmall); err != nil || ln != 3 {
			t.Fatalf("singleton Len = (%d,%v)", ln, err)
		}
		if bs, err := w.ChooseBytes(0, 0, LenSmall, bAlpha); err != nil || len(bs) != 0 {
			t.Fatalf("singleton Bytes(0,0) = (%q,%v)", bs, err)
		}
		if bs, err := w.ChooseBytes(2, 2, LenSmall, ir.ByteRangeAlphabet('x', 'x')); err != nil || string(bs) != "xx" {
			t.Fatalf("singleton Bytes(2,2,1B) = (%q,%v)", bs, err)
		}
		if rs, err := w.ChooseRunes(0, 0, LenSmall, rAlpha); err != nil || rs != "" {
			t.Fatalf("singleton Runes(0,0) = (%q,%v)", rs, err)
		}
		if rs, err := w.ChooseRunes(2, 2, LenSmall, ir.CustomRuneAlphabet("x")); err != nil || rs != "xx" {
			t.Fatalf("singleton Runes(2,2,1R) = (%q,%v)", rs, err)
		}
		if rn, err := w.ChooseRune(ir.CustomRuneAlphabet("x")); err != nil || rn != 'x' {
			t.Fatalf("singleton Rune(1R) = (%q,%v)", rn, err)
		}
		if hint.calls != 0 || len(w.raw.path) != 0 {
			t.Fatalf("singleton/forced draws consumed %d hints or %d steps, want 0/0", hint.calls, len(w.raw.path))
		}

		// Non-singleton draws consume their exact matching typed hints in lockstep and forward exact domains.
		// Also test HintBool=(false, true) on trialIdx=1, boundCap=10 with p=0.99 (where boundary phase
		// and p=0.99 both pick true) to verify false hints actively steer ChooseBool!
		wBoolFalse := newCheckedTree(t).StartTrial(rng, 1, 10, false)
		wBoolFalse.SetHint(&stubHintSource{bools: []bool{false}})
		if bf, err := wBoolFalse.ChooseBool(0.99); err != nil || bf {
			t.Fatalf("hinted false ChooseBool(0.99) on boundary trial 1 = (%v,%v), want false", bf, err)
		}

		choiceWts := []uint32{1, 2, 3}
		if b, err := w.ChooseBool(0.5); err != nil || !b {
			t.Fatalf("hinted ChooseBool = (%v,%v), want true", b, err)
		}
		if c, err := w.ChooseChoice(choiceWts, []bool{true, false, false}, 0, DefaultMaxRecDepth); err != nil || c != 2 {
			t.Fatalf("hinted ChooseChoice = (%d,%v), want 2", c, err)
		}
		if bs, err := w.ChooseBytes(1, 6, LenSmall, bAlpha); err != nil || string(bs) != "cafe" {
			t.Fatalf("hinted ChooseBytes = (%q,%v), want \"cafe\"", bs, err)
		}
		if rs, err := w.ChooseRunes(2, 7, LenSmall, rAlpha); err != nil || rs != "hi!" {
			t.Fatalf("hinted ChooseRunes = (%q,%v), want \"hi!\"", rs, err)
		}
		if iv, err := w.ChooseInt(-120, 80, 0, DistBiased); err != nil || iv != -42 {
			t.Fatalf("hinted ChooseInt = (%d,%v), want -42", iv, err)
		}
		if ln, err := w.ChooseLen(1, 9, LenSmall); err != nil || ln != 4 {
			t.Fatalf("hinted ChooseLen = (%d,%v), want 4", ln, err)
		}
		if uv, err := w.ChooseUint(15, 1000, 15, DistBiased); err != nil || uv != 777 {
			t.Fatalf("hinted ChooseUint = (%d,%v), want 777", uv, err)
		}
		if fr, err := w.ChooseFloatRank(32, flFlags, loF, hiF, DistBiased); err != nil || fr != wantFloatRank {
			t.Fatalf("hinted ChooseFloatRank = (%d,%v), want %d", fr, err, wantFloatRank)
		}
		if rn, err := w.ChooseRune(rAlpha); err != nil || rn != 'Z' {
			t.Fatalf("hinted ChooseRune = (%q,%v), want 'Z'", rn, err)
		}
		w.Commit()

		// Verify exact forwarded domain coordinates across every HintSource method.
		if len(hint.choiceArgs) != 1 || !slices.Equal(hint.choiceArgs[0], choiceWts) {
			t.Fatalf("HintChoice args = %v, want [%v]", hint.choiceArgs, choiceWts)
		}
		wantIntArgs := [][2]int64{{-120, 80}, {1, 9}}
		if !slices.Equal(hint.intArgs, wantIntArgs) {
			t.Fatalf("HintInt args = %v, want %v", hint.intArgs, wantIntArgs)
		}
		if !slices.Equal(hint.uintArgs, [][2]uint64{{15, 1000}}) {
			t.Fatalf("HintUint args = %v, want [[15 1000]]", hint.uintArgs)
		}
		wantFloatArgs := []floatHintCall{{bits: 32, flags: flFlags, minRank: loF, maxRank: hiF}}
		if !slices.Equal(hint.floatArgs, wantFloatArgs) {
			t.Fatalf("HintFloatRank args = %+v, want %+v", hint.floatArgs, wantFloatArgs)
		}
		wantBytesArgs := []bytesHintCall{{minBytes: 1, maxBytes: 6, alphaLen: bAlpha.Len(), alphaTarget: bAlpha.Target()}}
		if !slices.Equal(hint.bytesArgs, wantBytesArgs) {
			t.Fatalf("HintBytes args = %+v, want %+v", hint.bytesArgs, wantBytesArgs)
		}
		wantRunesArgs := []runesHintCall{
			{minRunes: 2, maxRunes: 7, alphaMode: rAlpha.Mode, alphaLen: rAlpha.Len()},
			{minRunes: 1, maxRunes: 1, alphaMode: rAlpha.Mode, alphaLen: rAlpha.Len()},
		}
		if !slices.Equal(hint.runesArgs, wantRunesArgs) {
			t.Fatalf("HintRunes args = %+v, want %+v", hint.runesArgs, wantRunesArgs)
		}

		// Starting a fresh trial MUST automatically clear any prior HintSource.
		staleCheck := &stubHintSource{bools: []bool{true}}
		w.SetHint(staleCheck)
		wNext := tree.StartTrial(rng, 1, 0, false)
		wNext.SetHintEnabled(true) // must remain false because StartTrial cleared w.hint = nil
		_, _ = wNext.ChooseBool(0.5)
		if staleCheck.calls != 0 {
			t.Fatalf("StartTrial leaked prior HintSource: calls=%d", staleCheck.calls)
		}
		wNext.Abort()
	})

	// 2. Unified 9-method lifecycle matrix:
	//    (a) Active empty HintSource returning (_, false) on boundary trial 1 (boundCap=10) falls through
	//        to non-zero/non-target boundary values (never pinning zero/target!), incrementing calls by 1 per draw,
	//    (b) SetHintEnabled(false) suppresses HintSource across ALL 9 methods (calls == 0),
	//    (c) SetHint(nil) followed directly by draws across ALL 9 methods (before SetHintEnabled(true))
	//        suppresses HintSource without nil dereference, and SetHintEnabled(true) after SetHint(nil) stays off,
	//    (d) MustExhaust suppresses HintSource across all enumerable methods (calls == 0).
	t.Run("nine_method_empty_hint_disable_clear_and_must_exhaust_matrix", func(t *testing.T) {
		loFM, hiFM, _ := ir.Float64RangeBounds(1.0, 100.0, 0)
		bAlphaM := ir.ByteRangeAlphabet('a', 'f')
		rAlphaM := ir.CustomRuneAlphabet("abcdef")

		// (a) Active empty HintSource returning (_, false) on trialIdx=1, boundCap=10:
		//     At trialIdx=1, synchronized diagonal index 1 picks B[1] (true, arm 1, max/upper boundary),
		//     distinct from zero/target (false, arm 0, min/target) across every one of the 9 methods!
		emptyH := &stubHintSource{}
		we := newCheckedTree(t).StartTrial(rng, 1, 10, false)
		we.SetHint(emptyH)

		if b, err := we.ChooseBool(0.01); err != nil || !b {
			t.Fatalf("empty-hint ChooseBool fell back to (%v,%v), want boundary true", b, err)
		}
		if c, err := we.ChooseChoice([]uint32{1, 1, 1}, nil, 0, DefaultMaxRecDepth); err != nil || c != 1 {
			t.Fatalf("empty-hint ChooseChoice fell back to (%d,%v), want boundary arm 1", c, err)
		}
		if iv, err := we.ChooseInt(10, 50, 10, DistBiased); err != nil || iv != 50 {
			t.Fatalf("empty-hint ChooseInt fell back to (%d,%v), want boundary 50", iv, err)
		}
		if uv, err := we.ChooseUint(10, 50, 10, DistBiased); err != nil || uv != 50 {
			t.Fatalf("empty-hint ChooseUint fell back to (%d,%v), want boundary 50", uv, err)
		}
		if fr, err := we.ChooseFloatRank(64, 0, loFM, hiFM, DistBiased); err != nil || fr == loFM {
			t.Fatalf("empty-hint ChooseFloatRank fell back to loFM (%d,%v)", fr, err)
		}
		if ln, err := we.ChooseLen(2, 8, LenBoundary); err != nil || ln != 8 {
			t.Fatalf("empty-hint ChooseLen fell back to (%d,%v), want boundary 8", ln, err)
		}
		if bs, err := we.ChooseBytes(2, 4, LenBoundary, bAlphaM); err != nil || string(bs) == "aa" {
			t.Fatalf("empty-hint ChooseBytes pinned target \"aa\": got (%q,%v)", bs, err)
		}
		if rs, err := we.ChooseRunes(2, 4, LenBoundary, rAlphaM); err != nil || rs == "aa" {
			t.Fatalf("empty-hint ChooseRunes pinned target \"aa\": got (%q,%v)", rs, err)
		}
		if rn, err := we.ChooseRune(rAlphaM); err != nil || rn == 'a' {
			t.Fatalf("empty-hint ChooseRune pinned target 'a': got (%q,%v)", rn, err)
		}
		if emptyH.calls != 9 {
			t.Fatalf("empty-hint calls = %d, want 9 (1 per Choose* entrypoint)", emptyH.calls)
		}
		we.Abort()

		runAllNine := func(w *checkedCursor, includeNonSingFloat bool) {
			if _, err := w.ChooseBool(0.5); err != nil {
				t.Fatal(err)
			}
			if _, err := w.ChooseChoice([]uint32{1, 1}, nil, 0, DefaultMaxRecDepth); err != nil {
				t.Fatal(err)
			}
			if _, err := w.ChooseInt(0, 10, 0, DistBiased); err != nil {
				t.Fatal(err)
			}
			if _, err := w.ChooseUint(0, 10, 0, DistBiased); err != nil {
				t.Fatal(err)
			}
			if includeNonSingFloat {
				if _, err := w.ChooseFloatRank(64, 0, loFM, hiFM, DistBiased); err != nil {
					t.Fatal(err)
				}
			}
			if _, err := w.ChooseLen(1, 3, LenSmall); err != nil {
				t.Fatal(err)
			}
			if _, err := w.ChooseBytes(1, 2, LenSmall, bAlphaM); err != nil {
				t.Fatal(err)
			}
			if _, err := w.ChooseRunes(1, 2, LenSmall, rAlphaM); err != nil {
				t.Fatal(err)
			}
			if _, err := w.ChooseRune(rAlphaM); err != nil {
				t.Fatal(err)
			}
		}

		fullHint := func() *stubHintSource {
			return &stubHintSource{
				bools:   []bool{true, true},
				choices: []uint64{1, 1},
				ints:    []int64{7, 2, 7, 2},
				uints:   []uint64{7, 7},
				floats:  []uint64{hiFM, hiFM},
				bytesV:  [][]byte{[]byte("ff"), []byte("ff")},
				runesV:  []string{"ff", "f", "ff", "f"},
			}
		}

		// (b) SetHintEnabled(false) across ALL 9 methods -> 0 calls, and re-enabling -> works!
		hd := fullHint()
		wd := newCheckedTree(t).StartTrial(rng, 0, 0, false)
		wd.SetHint(hd)
		wd.SetHintEnabled(false)
		runAllNine(wd, true)
		if hd.calls != 0 {
			t.Fatalf("SetHintEnabled(false) allowed %d HintSource calls across 9 methods", hd.calls)
		}
		wd.SetHintEnabled(true)
		if v, err := wd.ChooseInt(0, 10, 0, DistBiased); err != nil || v != 7 || hd.calls != 1 {
			t.Fatalf("SetHintEnabled(true) resume = (%d,%v) calls=%d", v, err, hd.calls)
		}

		// (c) SetHint(nil) followed DIRECTLY by all 9 draws (before SetHintEnabled(true)) -> 0 calls, no panic!
		wd.SetHint(nil)
		runAllNine(wd, true)
		wd.SetHintEnabled(true)
		runAllNine(wd, true)
		if hd.calls != 1 {
			t.Fatalf("SetHint(nil) allowed extra calls: calls=%d", hd.calls)
		}
		wd.Abort()

		// (d) MustExhaust across all 8 enumerable methods -> 0 HintSource calls.
		hm := fullHint()
		wm := newCheckedTree(t).StartTrial(rng, 0, 0, true)
		wm.SetHint(hm)
		runAllNine(wm, false)
		if hm.calls != 0 {
			t.Fatalf("MustExhaust invoked HintSource %d times", hm.calls)
		}
	})

	// 3. Collision stepping (including single-leaf hasBlockedSingle), adaptive-replay Choice clamping,
	//    numeric clamping, and Bool stream synchronization when one arm is already exhausted.
	t.Run("collision_stepping_choice_clamping_and_stream_sync", func(t *testing.T) {
		bTree := newCheckedTree(t)
		w0 := bTree.StartTrial(rng, 0, 0, false)
		m := w0.Mark()
		w0.SetHint(&stubHintSource{bools: []bool{false}})
		if b, _ := w0.ChooseBool(0.5); b {
			t.Fatal("expected false")
		}
		w0.RewindReject(m) // marks false (0) completely exhausted at root!

		hSync := &stubHintSource{bools: []bool{false, false}, ints: []int64{42}}
		w0.SetHint(hSync)
		bGot, err := w0.ChooseBool(0.5)
		if err != nil || !bGot {
			t.Fatalf("exhausted-false ChooseBool = (%v,%v), want true", bGot, err)
		}
		iGot, err := w0.ChooseInt(0, 100, 0, DistUniform)
		if err != nil || iGot != 42 || len(hSync.bools) != 1 {
			t.Fatalf("post-Bool stream desynced: iGot=%d err=%v remBools=%d", iGot, err, len(hSync.bools))
		}
		w0.Commit()

		bTree2 := newCheckedTree(t)
		wt := bTree2.StartTrial(rng, 0, 0, false)
		mt := wt.Mark()
		wt.SetHint(&stubHintSource{bools: []bool{true}})
		_, _ = wt.ChooseBool(0.5)
		wt.RewindReject(mt)
		hTrue := &stubHintSource{bools: []bool{true}}
		wt.SetHint(hTrue)
		if b2, err := wt.ChooseBool(0.5); err != nil || b2 || len(hTrue.bools) != 0 {
			t.Fatalf("exhausted-true ChooseBool = (%v,%v), rem=%d", b2, err, len(hTrue.bools))
		}
		wt.Abort()

		// Single-leaf (existingBranch == nil, hasBlockedSingle == true) scalar hint collision stepping:
		// Commit 50 on [0, 100] (1-step leaf -> blockedSingle=50, blockedSuffixExh=true), then hint 50
		// on Trial 1 and verify stepAroundSingle steps to 51 (and at upper bound 100 steps to 99).
		for _, tc := range []struct{ blocked, want int64 }{{50, 51}, {100, 99}} {
			sTree := newCheckedTree(t)
			ws0 := sTree.StartTrial(rng, 0, 0, false)
			ws0.SetHint(&stubHintSource{ints: []int64{tc.blocked}})
			if v, err := ws0.ChooseInt(0, 100, 0, DistBiased); err != nil || v != tc.blocked {
				t.Fatalf("single-leaf setup(%d) = (%d,%v)", tc.blocked, v, err)
			}
			ws0.Commit()

			ws1 := sTree.StartTrial(rng, 1, 0, false)
			ws1.SetHint(&stubHintSource{ints: []int64{tc.blocked}})
			if v, err := ws1.ChooseInt(0, 100, 0, DistBiased); err != nil || v != tc.want {
				t.Fatalf("single-leaf hint collision(%d) = (%d,%v), want %d", tc.blocked, v, err, tc.want)
			}
			ws1.Commit()
		}

		// Int/Uint/Len/FloatRank clamping & ChooseLen(0, 5) hintLen==0 and hintLen==1 boundary controls:
		loFC, hiFC, _ := ir.Float64RangeBounds(-1.0, 1.0, 0)
		cTree := newCheckedTree(t)
		wc0 := cTree.StartTrial(rng, 1, 10, false)
		wc0.SetHint(&stubHintSource{
			ints:   []int64{-999, 999, -50, 50, 0, 1},
			uints:  []uint64{5, 999},
			floats: []uint64{0, hiFC + 100},
		})
		if v, _ := wc0.ChooseInt(-10, 10, 0, DistBiased); v != -10 {
			t.Fatalf("ChooseInt clamp low = %d, want -10", v)
		}
		if v, _ := wc0.ChooseInt(-10, 10, 0, DistBiased); v != 10 {
			t.Fatalf("ChooseInt clamp high = %d, want 10", v)
		}
		if l, _ := wc0.ChooseLen(2, 6, LenSmall); l != 2 {
			t.Fatalf("ChooseLen negative hint clamp = %d, want 2", l)
		}
		if l, _ := wc0.ChooseLen(2, 6, LenSmall); l != 6 {
			t.Fatalf("ChooseLen high hint clamp = %d, want 6", l)
		}
		if l0, _ := wc0.ChooseLen(0, 5, LenSmall); l0 != 0 {
			t.Fatalf("ChooseLen(0,5) hint=0 = %d, want 0", l0)
		}
		if l1, _ := wc0.ChooseLen(0, 5, LenSmall); l1 != 1 {
			t.Fatalf("ChooseLen(0,5) hint=1 = %d, want 1", l1)
		}
		if u, _ := wc0.ChooseUint(10, 20, 10, DistBiased); u != 10 {
			t.Fatalf("ChooseUint clamp low = %d, want 10", u)
		}
		if u, _ := wc0.ChooseUint(10, 20, 10, DistBiased); u != 20 {
			t.Fatalf("ChooseUint clamp high = %d, want 20", u)
		}
		if fr, _ := wc0.ChooseFloatRank(64, 0, loFC, hiFC, DistBiased); fr != loFC {
			t.Fatalf("ChooseFloatRank clamp low = %d, want %d", fr, loFC)
		}
		if fr, _ := wc0.ChooseFloatRank(64, 0, loFC, hiFC, DistBiased); fr != hiFC {
			t.Fatalf("ChooseFloatRank clamp high = %d, want %d", fr, hiFC)
		}
		wc0.Abort()

		// Choice adaptive-replay clamping:
		// Highest index j <= idx with weights[j] > 0, else firstPos, verified against contrary
		// boundary phase (trialIdx=0, boundCap=10) AND contrary Swarm masks!
		// Weights: [0, 1, 0, 1, 0] (domHi=4, firstPos=1, positive arms={1, 3}):
		// - hint 0 -> no j <= 0 positive -> clamps to firstPos = 1 (even under Swarm [F,F,F,T,F])!
		// - hint 2 -> highest j <= 2 positive -> clamps to 1 (even under Swarm [F,F,F,T,F])!
		// - hint 4 -> highest j <= 4 positive -> clamps to 3 (even on boundary trial 0 under Swarm [F,T,F,F,F])!
		// - hint 99 -> min(99, 4)=4 -> clamps to 3 (even on boundary trial 0 under Swarm [F,T,F,F,F])!
		sparseWts := []uint32{0, 1, 0, 1, 0}
		clampCases := []struct {
			hint  uint64
			swarm []bool
			want  uint64
		}{
			{0, []bool{false, false, false, true, false}, 1},
			{2, []bool{false, false, false, true, false}, 1},
			{4, []bool{false, true, false, false, false}, 3},
			{99, []bool{false, true, false, false, false}, 3},
		}
		for _, cc := range clampCases {
			wcl := newCheckedTree(t).StartTrial(rng, 0, 10, false)
			wcl.SetHint(&stubHintSource{choices: []uint64{cc.hint}})
			got, err := wcl.ChooseChoice(sparseWts, cc.swarm, 0, DefaultMaxRecDepth)
			if err != nil || got != cc.want {
				t.Fatalf("Choice clamp(hint=%d) = (%d,%v), want %d", cc.hint, got, err, cc.want)
			}
		}
		// Multi-zero gap above firstPos ([1, 1, 0, 0, 1], firstPos=0): hint=3 MUST step back
		// across BOTH zeros to arm 1 (not fall back to firstPos=0!).
		wMultiZero := newCheckedTree(t).StartTrial(rng, 0, 10, false)
		wMultiZero.SetHint(&stubHintSource{choices: []uint64{3}})
		if got, err := wMultiZero.ChooseChoice([]uint32{1, 1, 0, 0, 1}, []bool{true, false, false, false, false}, 0, DefaultMaxRecDepth); err != nil || got != 1 {
			t.Fatalf("multi-zero gap Choice clamp(hint=3) = (%d,%v), want 1", got, err)
		}
		// When the clamped arm (1) is already exhausted in ChoiceTree, ChooseChoice falls back to arm 3.
		exhClampTree := newCheckedTree(t)
		wec0 := exhClampTree.StartTrial(rng, 0, 0, false)
		wec0.SetHint(&stubHintSource{choices: []uint64{1}})
		_, _ = wec0.ChooseChoice(sparseWts, nil, 0, DefaultMaxRecDepth)
		wec0.Commit() // arm 1 exhausted!
		wec1 := exhClampTree.StartTrial(rng, 1, 0, false)
		wec1.SetHint(&stubHintSource{choices: []uint64{0}}) // clamps to 1 (exhausted) -> falls back to 3!
		if got, err := wec1.ChooseChoice(sparseWts, nil, 0, DefaultMaxRecDepth); err != nil || got != 3 {
			t.Fatalf("exhausted clamped Choice fallback = (%d,%v), want 3", got, err)
		}
	})

	// 4. Sequence normalization, 1-char variable-length alphabets, length-collision padding & truncation,
	//    and cross-path non-enumerable (<=256B smallIntern and >256B SHA-256 hashIntern) value-set dedup.
	t.Run("sequence_normalization_resize_and_cross_path_overflow_dedup", func(t *testing.T) {
		oneB := ir.ByteRangeAlphabet('x', 'x')
		oneR := ir.CustomRuneAlphabet("y")
		w1 := newCheckedTree(t).StartTrial(rng, 0, 0, false)
		h1 := &stubHintSource{
			bytesV: [][]byte{[]byte("abc")},
			runesV: []string{"abcd"},
		}
		w1.SetHint(h1)
		if bs, err := w1.ChooseBytes(0, 5, LenSmall, oneB); err != nil || string(bs) != "xxx" {
			t.Fatalf("1-byte var-len ChooseBytes = (%q,%v), want \"xxx\"", bs, err)
		}
		if rs, err := w1.ChooseRunes(0, 5, LenSmall, oneR); err != nil || rs != "yyyy" {
			t.Fatalf("1-rune var-len ChooseRunes = (%q,%v), want \"yyyy\"", rs, err)
		}

		// Multi-element (>= 3 elements) padding over non-zero targets ('b'..'f' / "bcdef", target='b')
		// plus invalid UTF-8 vs valid U+FFFD and over-max truncation.
		bfAlpha := ir.ByteRangeAlphabet('b', 'f')
		bfRunes := ir.CustomRuneAlphabet("bcdef")
		asciiAlpha := ir.ASCIIAlphabet()
		utf8Alpha := ir.UTF8Alphabet()
		wn := newCheckedTree(t).StartTrial(rng, 0, 0, false)
		callerBuf := []byte{'f'}
		wn.SetHint(&stubHintSource{
			bytesV: [][]byte{
				callerBuf,             // len 1 padded by 3 elements with target 'b' -> "fbbb"
				[]byte{'f', 'z', '!'}, // out-of-alphabet 'z','!' -> 'b', padded by 2 -> "fbbbb"
				[]byte("fedcb9876"),   // truncated to max=3 -> "fed"
			},
			runesV: []string{
				"f",           // len 1 padded by 3 elements with target 'b' -> "fbbb"
				"Zλ\xff",      // 'λ' and invalid 0xff -> target 'a', padded by 2 -> "Zaaaa"
				"BCDEFG",      // truncated to max=2 -> "BC"
				"x\uFFFD\xff", // valid U+FFFD preserved on UTF8Alphabet, invalid 0xff -> 'a' -> "x\uFFFDa"
				"\xff",        // ChooseRune invalid UTF-8 -> target 'a'
			},
		})
		bGot0, err := wn.ChooseBytes(4, 6, LenSmall, bfAlpha)
		if err != nil || string(bGot0) != "fbbb" {
			t.Fatalf("fitBytesHint 3-byte pad = (%q,%v), want \"fbbb\"", bGot0, err)
		}
		callerBuf[0] = 'c'
		if string(bGot0) != "fbbb" {
			t.Fatalf("ChooseBytes aliased caller hint buffer")
		}
		if bGot1, err := wn.ChooseBytes(5, 6, LenSmall, bfAlpha); err != nil || string(bGot1) != "fbbbb" {
			t.Fatalf("fitBytesHint filter + 2-byte pad = (%q,%v), want \"fbbbb\"", bGot1, err)
		}
		if bGot2, err := wn.ChooseBytes(1, 3, LenSmall, bfAlpha); err != nil || string(bGot2) != "fed" {
			t.Fatalf("fitBytesHint truncate = (%q,%v), want \"fed\"", bGot2, err)
		}
		if rGot0, err := wn.ChooseRunes(4, 6, LenSmall, bfRunes); err != nil || rGot0 != "fbbb" {
			t.Fatalf("padOrTrimRunes 3-rune pad = (%q,%v), want \"fbbb\"", rGot0, err)
		}
		if rGot1, err := wn.ChooseRunes(5, 6, LenSmall, asciiAlpha); err != nil || rGot1 != "Zaaaa" {
			t.Fatalf("padOrTrimRunes filter + 2-rune pad = (%q,%v), want \"Zaaaa\"", rGot1, err)
		}
		if rGot2, err := wn.ChooseRunes(1, 2, LenSmall, asciiAlpha); err != nil || rGot2 != "BC" {
			t.Fatalf("normalizeRunesHint truncate = (%q,%v), want \"BC\"", rGot2, err)
		}
		if rGot3, err := wn.ChooseRunes(3, 3, LenSmall, utf8Alpha); err != nil || rGot3 != "x\uFFFDa" {
			t.Fatalf("normalizeRunesHint U+FFFD vs invalid 0xff = (%q,%v), want \"x\\uFFFDa\"", rGot3, err)
		}
		if rnGot, err := wn.ChooseRune(asciiAlpha); err != nil || rnGot != 'a' {
			t.Fatalf("ChooseRune invalid UTF-8 normalize = (%q,%v), want 'a'", rnGot, err)
		}

		// ChooseRune with empty string ("", true), multi-rune ("Zbc", true), and valid-UTF-8
		// out-of-alphabet ("λ", true) on trialIdx=1, boundCap=10 (where unhinted boundary picks 0x00, not 'a'!).
		wRuneEdge := newCheckedTree(t).StartTrial(rng, 1, 10, false)
		wRuneEdge.SetHint(&stubHintSource{runesV: []string{"", "Zbc", "λ"}})
		if r0, err := wRuneEdge.ChooseRune(asciiAlpha); err != nil || r0 != 'a' {
			t.Fatalf("ChooseRune empty hint = (%q,%v), want 'a'", r0, err)
		}
		if r1, err := wRuneEdge.ChooseRune(asciiAlpha); err != nil || r1 != 'Z' {
			t.Fatalf("ChooseRune multi-rune hint = (%q,%v), want 'Z'", r1, err)
		}
		if r2, err := wRuneEdge.ChooseRune(asciiAlpha); err != nil || r2 != 'a' {
			t.Fatalf("ChooseRune out-of-alphabet UTF-8 hint = (%q,%v), want 'a'", r2, err)
		}
		wRuneEdge.Abort()

		// Length-collision stepping: exhaust lengths 1 and 3 on {'a','b'}, leaving only length 2.
		abBytes := ir.ByteRangeAlphabet('a', 'b')
		abRunes := ir.CustomRuneAlphabet("ab")
		bResizeTree := newCheckedTree(t)
		rResizeTree := newCheckedTree(t)
		for _, s := range []string{"a", "b", "aaa", "aab", "aba", "abb", "baa", "bab", "bba", "bbb"} {
			wb := bResizeTree.StartTrial(rng, 0, 0, false)
			wb.SetHint(&stubHintSource{bytesV: [][]byte{[]byte(s)}})
			_, _ = wb.ChooseBytes(1, 3, LenSmall, abBytes)
			wb.Commit()

			wr := rResizeTree.StartTrial(rng, 0, 0, false)
			wr.SetHint(&stubHintSource{runesV: []string{s}})
			_, _ = wr.ChooseRunes(1, 3, LenSmall, abRunes)
			wr.Commit()
		}
		wbPad := bResizeTree.StartTrial(rng, 0, 0, false)
		wbPad.SetHint(&stubHintSource{bytesV: [][]byte{[]byte("b")}})
		if got, err := wbPad.ChooseBytes(1, 3, LenSmall, abBytes); err != nil || string(got) != "ba" {
			t.Fatalf("resizeBytesToLen pad: got (%q,%v), want \"ba\"", got, err)
		}
		wbPad.Commit()
		wbTrunc := bResizeTree.StartTrial(rng, 0, 0, false)
		wbTrunc.SetHint(&stubHintSource{bytesV: [][]byte{[]byte("bbb")}})
		if got, err := wbTrunc.ChooseBytes(1, 3, LenSmall, abBytes); err != nil || string(got) != "bb" {
			t.Fatalf("resizeBytesToLen trunc: got (%q,%v), want \"bb\"", got, err)
		}
		wbTrunc.Commit()

		wrPad := rResizeTree.StartTrial(rng, 0, 0, false)
		wrPad.SetHint(&stubHintSource{runesV: []string{"b"}})
		if got, err := wrPad.ChooseRunes(1, 3, LenSmall, abRunes); err != nil || got != "ba" {
			t.Fatalf("resizeRunesToLen pad: got (%q,%v), want \"ba\"", got, err)
		}
		wrPad.Commit()
		wrTrunc := rResizeTree.StartTrial(rng, 0, 0, false)
		wrTrunc.SetHint(&stubHintSource{runesV: []string{"bbb"}})
		if got, err := wrTrunc.ChooseRunes(1, 3, LenSmall, abRunes); err != nil || got != "bb" {
			t.Fatalf("resizeRunesToLen trunc: got (%q,%v), want \"bb\"", got, err)
		}
		wrTrunc.Commit()

		// Cross-path overflow value-set deduplication for BOTH <=256B (smallIntern) and >256B (SHA-256 hashIntern):
		// Trial 0 is UNHINTED (interned via normal ChooseBytes/ChooseRunes), and Trial 1 hints Trial 0's exact value
		// and MUST recognize the exhausted key (verifying EvBytes vs EvRunes domain separation across both paths!),
		// while Trial 2 hints a fresh value and gets it verbatim.
		for _, sz := range []int{16, 300} {
			bTreeOv := newCheckedTree(t)
			wbUn := bTreeOv.StartTrial(rng, 0, 0, false)
			unhintedB, err := wbUn.ChooseBytes(sz, sz, LenSmall, ir.FullByteAlphabet())
			if err != nil || len(unhintedB) != sz {
				t.Fatalf("sz=%d unhinted ChooseBytes: err=%v len=%d", sz, err, len(unhintedB))
			}
			wbUn.Commit()

			wbColl := bTreeOv.StartTrial(rng, 1, 0, false)
			wbColl.SetHint(&stubHintSource{bytesV: [][]byte{slices.Clone(unhintedB)}})
			dedupB, err := wbColl.ChooseBytes(sz, sz, LenSmall, ir.FullByteAlphabet())
			if err != nil || bytes.Equal(dedupB, unhintedB) {
				t.Fatalf("sz=%d hinted ChooseBytes failed to deduplicate against unhinted commit", sz)
			}
			wbColl.Commit()

			freshB := bytes.Repeat([]byte{0x5a}, sz)
			// Use trialIdx=0, boundCap=10 (inBoundaryPhase()==true!) to verify unexhausted overflow
			// hints take precedence over boundary fills!
			wbFresh := bTreeOv.StartTrial(rng, 0, 10, false)
			wbFresh.SetHint(&stubHintSource{bytesV: [][]byte{freshB}})
			if gotB, err := wbFresh.ChooseBytes(sz, sz, LenSmall, ir.FullByteAlphabet()); err != nil || !bytes.Equal(gotB, freshB) {
				t.Fatalf("sz=%d fresh hinted ChooseBytes in boundary phase mismatch", sz)
			}
			wbFresh.Commit()

			rTreeOv := newCheckedTree(t)
			wrUn := rTreeOv.StartTrial(rng, 0, 0, false)
			unhintedR, err := wrUn.ChooseRunes(sz, sz, LenSmall, utf8Alpha)
			if err != nil {
				t.Fatalf("sz=%d unhinted ChooseRunes: %v", sz, err)
			}
			wrUn.Commit()

			wrColl := rTreeOv.StartTrial(rng, 1, 0, false)
			wrColl.SetHint(&stubHintSource{runesV: []string{unhintedR}})
			dedupR, err := wrColl.ChooseRunes(sz, sz, LenSmall, utf8Alpha)
			if err != nil || dedupR == unhintedR {
				t.Fatalf("sz=%d hinted ChooseRunes failed to deduplicate against unhinted commit", sz)
			}
			wrColl.Commit()

			freshR := string(slices.Repeat([]rune{'λ'}, sz))
			wrFresh := rTreeOv.StartTrial(rng, 0, 10, false)
			wrFresh.SetHint(&stubHintSource{runesV: []string{freshR}})
			if gotR, err := wrFresh.ChooseRunes(sz, sz, LenSmall, utf8Alpha); err != nil || gotR != freshR {
				t.Fatalf("sz=%d fresh hinted ChooseRunes in boundary phase mismatch", sz)
			}
			wrFresh.Commit()
		}
	})
}

// TestGenerativeDependentGrammarExhaustionOracle synthesizes randomized finite
// dependent Choice-IR grammars across all 7 primitives, zero-weight Choice arms,
// Filter Mark/RewindReject/Abort retries, Swarm masks, HintSource steering, and
// >256B SHA-256 digest-keyed nodes, verifying exact leaf-set equivalence, zero
// duplicates, tight trial bounds, and <= N-1 internal Patricia nodes against an
// independent recursive brute-force enumerator.
func TestGenerativeDependentGrammarExhaustionOracle(t *testing.T) {
	synthRNG := rand.New(rand.NewPCG(0x20261226, 0xa55a1))

	cfgs := []grammarExecConfig{
		{name: "MustExhaust", mustExh: true, retryCap: 1},
		{name: "AUTO_full_retries", mustExh: false, retryCap: 64},
		{name: "AUTO_retry_cap_2", mustExh: false, retryCap: 2},
		{name: "AUTO_swarm_and_hints", mustExh: false, retryCap: 8, swarm: true, hints: true},
	}

	for gIdx := range 28 {
		g, _ := synthDependentGrammar(synthRNG, 3, 48)
		bf := enumerateBruteForceTree(t, g)
		for _, cfg := range cfgs {
			runCfg := cfg
			runCfg.name = fmt.Sprintf("grammar#%d/%s", gIdx, cfg.name)
			runCfg.seed = uint64(gIdx)
			checkedExhaustGrammar(t, g, bf, runCfg)
		}
	}

	// Generative >256B digest-keyed dependent AUTO grammar: interleaved >256B Bytes and >256B Runes
	// followed by dependent finite Choice/Bool suffixes, deterministically forcing BOTH Bytes and Runes
	// leaf splits (both Bool children under the same >256B digest) and post-exhaustion digest collision stepping.
	digestTree := newCheckedTree(t)
	dRNG := rand.New(rand.NewPCG(0x9001, 0x9002))
	fullB := ir.FullByteAlphabet()
	utf8R := ir.UTF8Alphabet()
	distinctBig := make(map[string]bool)
	distinctFull := make(map[string]bool)
	var seenBigBytes [][]byte
	var seenBigRunes []string
	bytesSplitCount, runesSplitCount := 0, 0
	for trial := range 24 {
		w := digestTree.StartTrial(dRNG, trial, 4, false)
		switch {
		case len(seenBigBytes) > 0 && bytesSplitCount < 2:
			// First hit splits seenBigBytes[0]'s Bool child, and second hit collides on the now-exhausted >256B Bytes digest!
			w.SetHint(&stubHintSource{choices: []uint64{1}, bytesV: [][]byte{slices.Clone(seenBigBytes[0])}})
			bytesSplitCount++
		case len(seenBigRunes) > 0 && runesSplitCount < 2:
			// First hit splits seenBigRunes[0]'s Bool child, and second hit collides on the now-exhausted >256B Runes digest!
			w.SetHint(&stubHintSource{choices: []uint64{2}, runesV: []string{seenBigRunes[0]}})
			runesSplitCount++
		}
		arm, err := w.ChooseChoice([]uint32{0, 2, 2}, nil, 0, DefaultMaxRecDepth)
		if err != nil {
			t.Fatalf("digest grammar trial %d ChooseChoice: %v", trial, err)
		}
		var headKey string
		if arm == 1 {
			bs, err := w.ChooseBytes(260, 264, LenSmall, fullB)
			if err != nil || len(bs) < 260 {
				t.Fatalf("digest grammar trial %d ChooseBytes: len=%d err=%v", trial, len(bs), err)
			}
			headKey = "B:" + string(bs)
			if !distinctBig[headKey] {
				seenBigBytes = append(seenBigBytes, slices.Clone(bs))
			}
		} else {
			rs, err := w.ChooseRunes(260, 264, LenSmall, utf8R)
			if err != nil || len(rs) < 260 {
				t.Fatalf("digest grammar trial %d ChooseRunes: len=%d err=%v", trial, len(rs), err)
			}
			headKey = "R:" + rs
			if !distinctBig[headKey] {
				seenBigRunes = append(seenBigRunes, rs)
			}
		}
		tailB, err := w.ChooseBool(0.5)
		if err != nil {
			t.Fatalf("digest grammar trial %d ChooseBool: %v", trial, err)
		}
		w.Commit()
		distinctBig[headKey] = true
		fullKey := fmt.Sprintf("%d|%s|%v", arm, headKey, tailB)
		if distinctFull[fullKey] {
			t.Fatalf("digest grammar trial %d produced duplicate leaf", trial)
		}
		distinctFull[fullKey] = true
	}
	if digestTree.Exhausted() {
		t.Fatalf("non-enumerable >256B digest grammar falsely marked Exhausted")
	}
	if bytesSplitCount != 2 || runesSplitCount != 2 || len(distinctFull) < len(distinctBig)+2 {
		t.Fatalf("digest grammar did not split both Bytes and Runes >256B leaves: bSplit=%d rSplit=%d full=%d big=%d",
			bytesSplitCount, runesSplitCount, len(distinctFull), len(distinctBig))
	}
	if digestTree.DigestKeys() != len(distinctBig) {
		t.Fatalf("digest grammar DigestKeys()=%d, want exact %d distinct >256B payloads",
			digestTree.DigestKeys(), len(distinctBig))
	}
	if digestTree.InternalNodes() > 23 {
		t.Fatalf("digest grammar InternalNodes()=%d > 23", digestTree.InternalNodes())
	}
}

type flatIntervalOracle struct {
	spans []Interval
}

func (f *flatIntervalOracle) search(x uint64) (int, bool) {
	return slices.BinarySearchFunc(f.spans, x, func(iv Interval, target uint64) int {
		if target < iv.Lo {
			return 1
		}
		if target > iv.Hi {
			return -1
		}
		return 0
	})
}

func (f *flatIntervalOracle) Contains(x uint64) bool {
	_, found := f.search(x)
	return found
}

func (f *flatIntervalOracle) Add(x uint64) {
	i, found := f.search(x)
	if found {
		return
	}
	n := len(f.spans)
	mergePrev := i > 0 && f.spans[i-1].Hi < math.MaxUint64 && f.spans[i-1].Hi+1 == x
	mergeNext := i < n && f.spans[i].Lo > 0 && x+1 == f.spans[i].Lo
	switch {
	case mergePrev && mergeNext:
		f.spans[i-1].Hi = f.spans[i].Hi
		f.spans = slices.Delete(f.spans, i, i+1)
	case mergePrev:
		f.spans[i-1].Hi = x
	case mergeNext:
		f.spans[i].Lo = x
	default:
		f.spans = slices.Insert(f.spans, i, Interval{Lo: x, Hi: x})
	}
}

func (f *flatIntervalOracle) Full(domLo, domHi uint64) bool {
	if domHi < domLo {
		return false
	}
	i, found := f.search(domLo)
	return found && f.spans[i].Lo <= domLo && f.spans[i].Hi >= domHi
}

func (f *flatIntervalOracle) NearestUnexhausted(x, domLo, domHi uint64) (uint64, bool) {
	if domHi < domLo || x < domLo || x > domHi {
		return 0, false
	}
	i, found := f.search(x)
	if !found {
		return x, true
	}
	iv := f.spans[i]
	if iv.Hi < domHi {
		return iv.Hi + 1, true
	}
	if iv.Lo > domLo {
		return iv.Lo - 1, true
	}
	return 0, false
}

func TestSegmentedIntervalSetDifferentialOracle(t *testing.T) {
	assertMatchesOracle := func(t *testing.T, label string, seg *IntervalSet, ref *flatIntervalOracle, probes []uint64) {
		t.Helper()
		assertIntervalInvariants(t, seg)
		if gotSpans := seg.Spans(); !slices.Equal(gotSpans, ref.spans) {
			t.Fatalf("%s: Spans mismatch:\ngot(len=%d)\nwant(len=%d)", label, len(gotSpans), len(ref.spans))
		}
		for _, p := range probes {
			if seg.Contains(p) != ref.Contains(p) {
				t.Fatalf("%s: Contains(%d) = %v, want %v", label, p, seg.Contains(p), ref.Contains(p))
			}
			gotV, gotOK := seg.NearestUnexhausted(p, 0, math.MaxUint64)
			wantV, wantOK := ref.NearestUnexhausted(p, 0, math.MaxUint64)
			if gotV != wantV || gotOK != wantOK {
				t.Fatalf("%s: NearestUnexhausted(%d, full) = (%d,%v), want (%d,%v)",
					label, p, gotV, gotOK, wantV, wantOK)
			}
			lo := p
			if lo > 4 {
				lo -= 4
			}
			hi := p
			if hi < math.MaxUint64-4 {
				hi += 4
			} else {
				hi = math.MaxUint64
			}
			if seg.Full(lo, hi) != ref.Full(lo, hi) {
				t.Fatalf("%s: Full(%d,%d) = %v, want %v", label, lo, hi, seg.Full(lo, hi), ref.Full(lo, hi))
			}
			gv2, gok2 := seg.NearestUnexhausted(p, lo, hi)
			wv2, wok2 := ref.NearestUnexhausted(p, lo, hi)
			if gv2 != wv2 || gok2 != wok2 {
				t.Fatalf("%s: NearestUnexhausted(%d, [%d,%d]) = (%d,%v), want (%d,%v)",
					label, p, lo, hi, gv2, gok2, wv2, wok2)
			}
		}
	}

	// 1. Cross-block split, boundary extension (mergePrev at block tail, mergeNext at block head),
	//    and cross-block bridge coalescing collapsing both 1-element middle and 1-element tail blocks.
	var seg IntervalSet
	var ref flatIntervalOracle
	const strideCount = maxBlockSpans*3 + 10 // produces >= 3 blocks of non-adjacent evens
	for i := range strideCount {
		x := uint64(10 + i*4)
		seg.Add(x)
		ref.Add(x)
	}
	if len(seg.blocks) < 3 {
		t.Fatalf("expected >= 3 blocks before cross-block coalescing, got %d", len(seg.blocks))
	}

	// Coalesce all intervals inside middle block 1 into a SINGLE 1-element span [b1Lo, b1Hi].
	b1First := seg.blocks[1].spans[0].Lo
	b1Last := seg.blocks[1].spans[len(seg.blocks[1].spans)-1].Hi
	for v := b1First; v <= b1Last; v++ {
		seg.Add(v)
		ref.Add(v)
	}
	if len(seg.blocks[1].spans) != 1 {
		t.Fatalf("expected middle block 1 to coalesce down to 1 span, got %d", len(seg.blocks[1].spans))
	}

	// Extend block 0's tail span rightward via mergePrev (b1First - 3, b1First - 2) without bridging yet,
	// verifying block 0's maxHi updates on interior-block tail mergePrev, then bridge (b1First - 1) to
	// absorb and delete the 1-element middle block 1!
	for _, x := range []uint64{b1First - 3, b1First - 2, b1First - 1} {
		seg.Add(x)
		ref.Add(x)
		assertMatchesOracle(t, "collapse_middle_1elem_block", &seg, &ref,
			[]uint64{0, 10, b1First - 4, b1First - 2, b1First, b1Last, b1Last + 1, math.MaxUint64})
	}

	// Now coalesce the tail block down to 1 span, extend its head leftward via mergeNext,
	// and bridge across the previous block's tail to delete the 1-element tail block!
	lastBi := len(seg.blocks) - 1
	tailFirst := seg.blocks[lastBi].spans[0].Lo
	tailLast := seg.blocks[lastBi].spans[len(seg.blocks[lastBi].spans)-1].Hi
	for v := tailFirst; v <= tailLast; v++ {
		seg.Add(v)
		ref.Add(v)
	}
	if len(seg.blocks[len(seg.blocks)-1].spans) != 1 {
		t.Fatalf("expected tail block to coalesce down to 1 span, got %d", len(seg.blocks[len(seg.blocks)-1].spans))
	}
	for _, x := range []uint64{tailFirst - 1, tailFirst - 2, tailFirst - 3} {
		seg.Add(x)
		ref.Add(x)
		assertMatchesOracle(t, "collapse_tail_1elem_block", &seg, &ref,
			[]uint64{0, tailFirst - 4, tailFirst - 2, tailFirst, tailLast, tailLast + 1, math.MaxUint64})
	}

	// Also exercise cross-block bridge coalescing where successor block has > 1 spans (deletes spans[0] without deleting block).
	if len(seg.blocks) >= 2 && len(seg.blocks[1].spans) > 1 {
		prevHi := seg.blocks[0].maxHi
		nextLo := seg.blocks[1].spans[0].Lo
		for v := prevHi + 1; v < nextLo; v++ {
			seg.Add(v)
			ref.Add(v)
		}
		assertMatchesOracle(t, "cross_block_bridge_multi_span_successor", &seg, &ref,
			[]uint64{prevHi, nextLo, nextLo + 1})
	}

	// 2. Random multi-regime differential sequence across [0, math.MaxUint64] including 0 and MaxUint64 endpoints.
	rng := rand.New(rand.NewPCG(0x13572468, 0xfdb97531))
	var rSeg IntervalSet
	var rRef flatIntervalOracle
	edgePool := []uint64{
		0, 1, 2, 3,
		math.MaxUint64 - 3, math.MaxUint64 - 2, math.MaxUint64 - 1, math.MaxUint64,
	}
	var probes []uint64
	probes = append(probes, edgePool...)
	for step := range 900 {
		var x uint64
		switch step % 5 {
		case 0:
			x = uint64(rng.IntN(1600)) // dense multi-block coalescing cluster
		case 1:
			x = uint64(rng.IntN(700)) * 2 // non-adjacent multi-block splits
		case 2:
			x = edgePool[rng.IntN(len(edgePool))]
		default:
			x = rng.Uint64()
		}
		rSeg.Add(x)
		rRef.Add(x)
		if step%30 == 0 {
			probes = append(probes[:len(edgePool)], x)
			for range 12 {
				probes = append(probes, uint64(rng.IntN(1605)), rng.Uint64())
			}
			assertMatchesOracle(t, "random_differential", &rSeg, &rRef, probes)
		}
	}
	assertMatchesOracle(t, "random_differential_final", &rSeg, &rRef, probes)
}

// refRecursionEffectiveWeightsLimb16 computes exact 96-bit reference weights
// using base-65536 schoolbook limbs independent of math/bits Mul64 and Div64.
func refRecursionEffectiveWeightsLimb16(firstWt, otherTotal uint64, recDepth, maxRecDepth int) (uint64, uint64) {
	effMax := 17
	if maxRecDepth > 0 {
		effMax = min(maxRecDepth, 65)
	}
	biasStart := max(2, effMax/4)
	if firstWt == 0 || recDepth < biasStart || recDepth >= effMax {
		return firstWt, 1
	}
	linearComb := func(m1, x, m2, y uint64) [6]uint64 {
		var out [6]uint64
		var carry uint64
		for i := range 6 {
			var xi, yi uint64
			if i < 4 {
				xi = (x >> (16 * i)) & 0xFFFF
				yi = (y >> (16 * i)) & 0xFFFF
			}
			v := m1*xi + m2*yi + carry
			out[i] = v & 0xFFFF
			carry = v >> 16
		}
		return out
	}
	packU64 := func(limbs [6]uint64) (uint64, bool) {
		if limbs[4] != 0 || limbs[5] != 0 {
			return 0, false
		}
		return limbs[0] | (limbs[1] << 16) | (limbs[2] << 32) | (limbs[3] << 48), true
	}

	if _, ok := packU64(linearComb(1, firstWt, 1, otherTotal)); !ok {
		return firstWt, 1
	}
	span := uint64(effMax - biasStart + 1)
	k := uint64(recDepth - biasStart + 1)
	rem := uint64(effMax - recDepth)
	numLimbs := linearComb(span, firstWt, k, otherTotal)
	if _, fits := packU64(linearComb(span, firstWt, span, otherTotal)); fits {
		num, _ := packU64(numLimbs)
		return num, rem
	}
	var qLimbs [6]uint64
	var remAcc uint64
	for i := 5; i >= 0; i-- {
		cur := (remAcc << 16) | numLimbs[i]
		qLimbs[i] = cur / rem
		remAcc = cur % rem
	}
	maxFirst := math.MaxUint64 - otherTotal
	q, fits := packU64(qLimbs)
	if !fits || q > maxFirst {
		return maxFirst, 1
	}
	if q < firstWt {
		return firstWt, 1
	}
	return q, 1
}

func TestParameterizedMaxRecDepthModels(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x2468, 0xace0))

	if DefaultMaxRecExpansions != 16 || MaxRecExpansions != 64 || DefaultMaxRecDepth != 17 || MaxRecDepth != 65 {
		t.Fatalf("DefaultMaxRecExpansions=%d MaxRecExpansions=%d DefaultMaxRecDepth=%d MaxRecDepth=%d, want 16, 64, 17, 65",
			DefaultMaxRecExpansions, MaxRecExpansions, DefaultMaxRecDepth, MaxRecDepth)
	}

	overMaxDepths := []int{66, 1_431_655_764, math.MaxInt}
	if bits.UintSize == 64 {
		v64 := int64(5_726_623_060)
		overMaxDepths = append(overMaxDepths, int(v64))
	}

	// 1. Exact closed-form table for RecursionBiasStart and RecursionEffectiveWeights.
	biasTable := []struct {
		maxDepth int
		want     int
	}{
		{-5, 4},
		{0, 4},
		{1, 2},
		{2, 2},
		{3, 2},
		{4, 2},
		{5, 2},
		{6, 2},
		{7, 2},
		{8, 2},
		{11, 2},
		{12, 3},
		{16, 4},
		{17, 4},
		{19, 4},
		{20, 5},
		{32, 8},
		{64, 16},
		{65, 16},
		{66, 16},
		{1_431_655_764, 16},
		{math.MaxInt, 16},
	}
	for _, tc := range biasTable {
		if got := RecursionBiasStart(tc.maxDepth); got != tc.want {
			t.Fatalf("RecursionBiasStart(%d) = %d, want %d", tc.maxDepth, got, tc.want)
		}
	}
	for _, overD := range overMaxDepths {
		if got := RecursionBiasStart(overD); got != RecursionBiasStart(MaxRecDepth) {
			t.Fatalf("RecursionBiasStart(%d) = %d, want %d", overD, got, RecursionBiasStart(MaxRecDepth))
		}
	}

	assertEffWeights := func(firstWt, otherTotal uint64, recD, maxD int, wantFirst, wantScale uint64) {
		t.Helper()
		gotFirst, gotScale := RecursionEffectiveWeights(firstWt, otherTotal, recD, maxD)
		if gotFirst != wantFirst || gotScale != wantScale {
			t.Fatalf("RecursionEffectiveWeights(%d, %d, rec=%d, max=%d) = (%d, %d), want (%d, %d)",
				firstWt, otherTotal, recD, maxD, gotFirst, gotScale, wantFirst, wantScale)
		}
		refFirst, refScale := refRecursionEffectiveWeightsLimb16(firstWt, otherTotal, recD, maxD)
		if gotFirst != refFirst || gotScale != refScale {
			t.Fatalf("RecursionEffectiveWeights(%d, %d, rec=%d, max=%d) = (%d, %d), limb oracle (%d, %d)",
				firstWt, otherTotal, recD, maxD, gotFirst, gotScale, refFirst, refScale)
		}
		if _, sumCarry := bits.Add64(firstWt, otherTotal, 0); sumCarry == 0 {
			hiProd, loProd := bits.Mul64(gotScale, otherTotal)
			if hiProd != 0 {
				t.Fatalf("otherScale*otherTotal overflowed uint64: scale=%d other=%d", gotScale, otherTotal)
			}
			if _, totCarry := bits.Add64(gotFirst, loProd, 0); totCarry != 0 {
				t.Fatalf("effFirst + otherScale*otherTotal overflowed uint64: effFirst=%d prod=%d", gotFirst, loProd)
			}
		}
	}

	// Verify exact effective weights across maxRecDepth regimes, firstWt == 0, recDepth <= 0,
	// recDepth >= maxRecDepth, and all 128-bit large-uint64 branches.
	weightCases := []struct {
		firstWt, otherTotal uint64
		recD, maxD          int
		wantFirst           uint64
		wantScale           uint64
	}{
		{2, 10, 0, 1, 2, 1},
		{2, 10, 1, 1, 2, 1},
		{2, 10, 0, 2, 2, 1},
		{2, 10, 1, 2, 2, 1},
		{2, 10, 2, 2, 2, 1},
		{2, 10, 1, 3, 2, 1},
		{2, 10, 2, 3, 2*2 + 1*10, 1},
		{2, 10, 1, 4, 2, 1},
		{2, 10, 2, 4, 3*2 + 1*10, 2},
		{2, 10, 3, 4, 3*2 + 2*10, 1},
		{2, 10, 1, 7, 2, 1},
		{2, 10, 2, 7, 6*2 + 1*10, 5},
		{2, 10, 6, 7, 6*2 + 5*10, 1},
		{2, 10, 1, 8, 2, 1},
		{2, 10, 2, 8, 7*2 + 1*10, 6},
		{2, 10, 7, 8, 7*2 + 6*10, 1},
		{1, 12, 4, 0, 14*1 + 1*12, 13},   // maxD == 0 normalizes to 17
		{1, 12, 16, -3, 14*1 + 13*12, 1}, // maxD < 0 normalizes to 17
		{1, 12, 15, 65, 1, 1},            // below biasStart == 16 at maxD == 65
		{1, 12, 16, 65, 50*1 + 1*12, 49},
		{1, 12, 64, 65, 50*1 + 49*12, 1},
		{1, 12, 65, 66, 1, 1},            // maxD > 65 clamps to 65 and forces at recD == 65
		{1, 12, 64, 66, 50*1 + 49*12, 1}, // maxD > 65 matches maxD == 65 at recD == 64
		{0, 12, 5, 16, 0, 1},             // disallowed/exhausted firstPos preserves relative weights of other arms
		// Fast path exact MaxUint64 ceiling (span == 3, sum == 0x5555555555555555 -> span*sum == MaxUint64, hi == 0)
		{0x5555555555555550, 5, 2, 4, math.MaxUint64 - 10, 2},
		// Minimal +1 overflow into 128-bit Div64 exact-ratio path (span*sum == 2^64 + 2, hi == 1, hiN == 0 < rem == 2)
		{0x5555555555555550, 6, 2, 4, 0x7ffffffffffffffb, 1},
		// 128-bit Div64 exact-ratio path with hiA == 0, hiB == 0, hi == 1, hiN == 0 < rem == 12
		{1, 1 << 61, 4, 16, ((1 << 61) + 13) / 12, 1},
		// 128-bit Div64 exact-ratio path with hiA == 1, hiB == 0, cN == 0, hiN == 1 < rem == 12
		{1 << 61, 1 << 61, 4, 16, (14 * (uint64(1) << 60)) / 6, 1},
		// 128-bit Div64 exact-ratio path with hiA == 1, hiB == 1, cN == 1, hiN == 3 < rem == 9 and firstWt < q < maxFirst
		{(1 << 61) - 1, (1 << 62) + (1 << 61) - 1, 7, 16, 0x58e38e38e38e38e1, 1},
		// 128-bit Div64 quotient saturation path with hiN == 2 < rem == 3 and q > maxFirst
		{1, 1 << 62, 13, 16, math.MaxUint64 - (1 << 62), 1},
		// 128-bit hiN == rem exact boundary (rem == 2, hiN == 2) preventing bits.Div64 overflow panic
		{1, 1 << 62, 14, 16, math.MaxUint64 - (1 << 62), 1},
		{math.MaxUint64, 0, 4, 16, math.MaxUint64, 1},
		// 128-bit hiN > rem saturation path (rem == 2, hiN == 4 and rem == 1, hiN == 12)
		{1, (1 << 62) + (1 << 61), 14, 16, math.MaxUint64 - ((1 << 62) + (1 << 61)), 1},
		{math.MaxUint64, 0, 15, 16, math.MaxUint64, 1},
		// sumCarry != 0 guard (both when wrapped span*sum would fit uint64 and when wrapped span*sum would overflow)
		{math.MaxUint64 - 5, 100, 8, 16, math.MaxUint64 - 5, 1},
		{(1 << 63) + (1 << 62), 1 << 63, 8, 16, (1 << 63) + (1 << 62), 1},
		{math.MaxUint64, math.MaxUint64, 63, 64, math.MaxUint64, 1},
	}
	for _, wc := range weightCases {
		assertEffWeights(wc.firstWt, wc.otherTotal, wc.recD, wc.maxD, wc.wantFirst, wc.wantScale)
	}

	// Exhaustive boundary grid over large uint64 weights against the independent base-65536 limb oracle.
	u64BoundaryPool := []uint64{
		0, 1, 2, 12,
		1 << 31, (1 << 31) * 7,
		0x5555555555555550, 0x5555555555555555,
		(1 << 61) - 1, 1 << 61, (1 << 62) - 1, 1 << 62, (1 << 62) + (1 << 61),
		1 << 63, math.MaxUint64 - 5, math.MaxUint64,
	}
	for _, fw := range u64BoundaryPool {
		for _, ot := range u64BoundaryPool {
			for _, maxD := range []int{0, 2, 3, 16, 17, 64, 65, 66, math.MaxInt} {
				for _, recD := range []int{0, 1, 2, 4, 7, 13, 14, 15, 16, 17, 63, 64, 65, 66} {
					wantF, wantS := refRecursionEffectiveWeightsLimb16(fw, ot, recD, maxD)
					assertEffWeights(fw, ot, recD, maxD, wantF, wantS)
				}
			}
		}
	}

	// Verify maxRecDepth > MaxRecDepth clamps identically to MaxRecDepth across RecursionEffectiveWeights,
	// SampleWeightedChoice, and WalkCursor.ChooseChoice (including 2x 1<<31, 8x 1<<31, and [0, 1, 2, 2]).
	twoHalfMax := []uint32{1 << 31, 1 << 31}
	eightHalfMax := []uint32{1 << 31, 1 << 31, 1 << 31, 1 << 31, 1 << 31, 1 << 31, 1 << 31, 1 << 31}
	leadingZeroWts := []uint32{0, 1, 2, 2}
	swarmMaskFirst := []bool{false, false, true, true}

	for _, overD := range overMaxDepths {
		for _, recD := range []int{0, 1, 15, 16, 17, 32, 63, 64, 65, 66, 1000, overD} {
			for _, pair := range [][2]uint64{
				{1, 12},
				{1 << 31, 1 << 31},
				{1 << 31, 7 * (1 << 31)},
				{1 << 61, 1 << 62},
			} {
				wantF, wantS := RecursionEffectiveWeights(pair[0], pair[1], recD, MaxRecDepth)
				assertEffWeights(pair[0], pair[1], recD, overD, wantF, wantS)
			}
		}

		// For recDepth < MaxRecDepth, SampleWeightedChoice and WalkCursor.ChooseChoice match MaxRecDepth identically.
		for _, wts := range [][]uint32{twoHalfMax, eightHalfMax, leadingZeroWts} {
			firstPos, posCount := ir.PositiveArms(wts)
			for _, recD := range []int{0, 1, 15, 16, 17, 32, 64} {
				rClamp := rand.New(rand.NewPCG(0x5150, uint64(recD)+1))
				rRef := rand.New(rand.NewPCG(0x5150, uint64(recD)+1))
				for range 16 {
					gotArm, gotOK := SampleWeightedChoice(rClamp, wts, recD, overD, nil)
					wantArm, wantOK := SampleWeightedChoice(rRef, wts, recD, MaxRecDepth, nil)
					if !gotOK || gotOK != wantOK || gotArm != wantArm {
						t.Fatalf("overD=%d recD=%d SampleWeightedChoice(%v) = (%d,%v), want (%d,%v)",
							overD, recD, wts, gotArm, gotOK, wantArm, wantOK)
					}
				}

				for _, boundCap := range []int{0, 10} {
					tClamp := newCheckedTree(t)
					tRef := newCheckedTree(t)
					rcTree := rand.New(rand.NewPCG(0x7788, uint64(recD*17+boundCap)))
					rrTree := rand.New(rand.NewPCG(0x7788, uint64(recD*17+boundCap)))
					for trial := range posCount {
						wc := tClamp.StartTrial(rcTree, trial, boundCap, false)
						wr := tRef.StartTrial(rrTree, trial, boundCap, false)
						ac, errC := wc.ChooseChoice(wts, nil, recD, overD)
						ar, errR := wr.ChooseChoice(wts, nil, recD, MaxRecDepth)
						if errC != nil || errR != nil || ac != ar {
							t.Fatalf("overD=%d recD=%d boundCap=%d trial=%d ChooseChoice = (%d,%v) vs ref (%d,%v)",
								overD, recD, boundCap, trial, ac, errC, ar, errR)
						}
						wc.Commit()
						wr.Commit()
					}
					if !tClamp.Exhausted() || !tRef.Exhausted() {
						t.Fatalf("overD=%d recD=%d boundCap=%d failed to exhaust %d positive arms",
							overD, recD, boundCap, posCount)
					}
				}
			}

			// For recDepth >= MaxRecDepth, both ChooseChoice and SampleWeightedChoice force firstPos deterministically.
			for _, forceD := range []int{MaxRecDepth, MaxRecDepth + 1, 10_000, overD} {
				var mask []bool
				if len(wts) == len(swarmMaskFirst) {
					mask = swarmMaskFirst
				}
				tr := newCheckedTree(t)
				h := &stubHintSource{choices: []uint64{uint64(len(wts) - 1)}}
				wf := tr.StartTrial(rng, 1, 10, false)
				wf.SetHint(h)
				arm, err := wf.ChooseChoice(wts, mask, forceD, overD)
				if err != nil || arm != uint64(firstPos) || h.calls != 0 || len(wf.raw.path) != 0 {
					t.Fatalf("overD=%d forceD=%d ChooseChoice(%v) = (%d,%v) hints=%d path=%d, want forced %d",
						overD, forceD, wts, arm, err, h.calls, len(wf.raw.path), firstPos)
				}
				wf.Commit()
				if !tr.Exhausted() {
					t.Fatalf("overD=%d forceD=%d forced ChooseChoice did not exhaust in 1 trial", overD, forceD)
				}
				if swArm, ok := SampleWeightedChoice(rng, wts, forceD, overD, nil); !ok || swArm != uint64(firstPos) {
					t.Fatalf("overD=%d forceD=%d SampleWeightedChoice(%v) = (%d,%v), want forced %d",
						overD, forceD, wts, swArm, ok, firstPos)
				}
				if fbArm, ok := SampleWeightedChoice(rng, wts, forceD, overD, func(i int) bool { return i != firstPos }); !ok || fbArm == uint64(firstPos) {
					t.Fatalf("overD=%d forceD=%d disallowed-firstPos fallback = (%d,%v)", overD, forceD, fbArm, ok)
				}
			}
		}
	}

	// 2. Non-forcing when recDepth == 0 even at maxRecDepth == 1:
	//    Boundary trial 1 picks arm 1, weighted draws sample both arms, and MustExhaust exhausts all 3 positive arms!
	wZeroAtMax1 := newCheckedTree(t).StartTrial(rng, 1, 10, false)
	if arm, err := wZeroAtMax1.ChooseChoice([]uint32{0, 1, 1}, nil, 0, 1); err != nil || arm != 2 {
		t.Fatalf("recDepth=0 maxRecDepth=1 boundary trial 1 = (%d,%v), want arm 2", arm, err)
	}
	exhMax1 := newCheckedTree(t)
	var seenMax1 [4]bool
	for trial := range 3 {
		w := exhMax1.StartTrial(rng, trial, 0, true)
		arm, err := w.ChooseChoice([]uint32{0, 1, 2, 3}, nil, 0, 1)
		if err != nil {
			t.Fatalf("recDepth=0 maxRecDepth=1 MustExhaust trial %d: %v", trial, err)
		}
		seenMax1[arm] = true
		w.Commit()
	}
	if !exhMax1.Exhausted() || !seenMax1[1] || !seenMax1[2] || !seenMax1[3] {
		t.Fatalf("recDepth=0 maxRecDepth=1 failed to exhaust all 3 positive arms: exh=%v seen=%v",
			exhMax1.Exhausted(), seenMax1)
	}
	var swSaw1, swSaw2 bool
	for range 40 {
		arm, ok := SampleWeightedChoice(rng, []uint32{0, 1, 1}, 0, 1, nil)
		if !ok || (arm != 1 && arm != 2) {
			t.Fatalf("SampleWeightedChoice(rec=0, max=1) = (%d,%v)", arm, ok)
		}
		if arm == 1 {
			swSaw1 = true
		} else {
			swSaw2 = true
		}
	}
	if !swSaw1 || !swSaw2 {
		t.Fatalf("SampleWeightedChoice(rec=0, max=1) failed to sample both arms")
	}

	// 3. Full maxRecDepth matrix (including values > MaxRecDepth):
	//    - deterministic forcing (0 ChoiceTree steps, 0 hints, Swarm lifted) at recDepth >= effMax,
	//    - boundary phase active at recDepth == biasStart - 1 and disabled (linear bias active) at recDepth == biasStart
	//      whenever biasStart < effMax,
	//    - MustExhaust suppresses linear bias at recDepth == effMax - 1 when effMax >= 2,
	//    - SampleWeightedChoice disallowed-firstPos fallback at recDepth >= effMax.
	swarmOnlyLast := []bool{false, false, true}
	for _, maxD := range append([]int{0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 32, 64, 65}, overMaxDepths...) {
		effMax := DefaultMaxRecDepth
		if maxD > 0 {
			effMax = min(maxD, MaxRecDepth)
		}
		biasStart := RecursionBiasStart(maxD)

		for _, forceD := range []int{effMax, effMax + 1} {
			tr := newCheckedTree(t)
			h := &stubHintSource{choices: []uint64{2}}
			wf := tr.StartTrial(rng, 1, 10, false)
			wf.SetHint(h)
			arm, err := wf.ChooseChoice([]uint32{0, 1, 1_000_000}, swarmOnlyLast, forceD, maxD)
			if err != nil || arm != 1 || h.calls != 0 || len(wf.raw.path) != 0 {
				t.Fatalf("maxD=%d forceD=%d ChooseChoice = (%d,%v) hints=%d path=%d, want forced arm 1 with 0 steps",
					maxD, forceD, arm, err, h.calls, len(wf.raw.path))
			}
			wf.Commit()
			if !tr.Exhausted() {
				t.Fatalf("maxD=%d forceD=%d forced ChooseChoice did not exhaust as 0-step singleton", maxD, forceD)
			}

			if swArm, ok := SampleWeightedChoice(rng, []uint32{0, 1, 1_000_000}, forceD, maxD, nil); !ok || swArm != 1 {
				t.Fatalf("maxD=%d forceD=%d SampleWeightedChoice = (%d,%v), want forced 1", maxD, forceD, swArm, ok)
			}
			if fbArm, ok := SampleWeightedChoice(rng, []uint32{0, 1, 500}, forceD, maxD, func(i int) bool { return i != 1 }); !ok || fbArm != 2 {
				t.Fatalf("maxD=%d forceD=%d disallowed-firstPos fallback = (%d,%v), want (2,true)", maxD, forceD, fbArm, ok)
			}
		}

		// Boundary-phase gate: for every recDepth < min(biasStart, effMax) (which includes root draw
		// recDepth == 1 across all effMax >= 2), trialIdx=1 deterministically picks arm 1 on [1, 1],
		// whereas at recDepth = biasStart (< effMax when effMax >= 3), linear bias samples arm 0 > 50%
		// while still sampling arm 1 > 0%!
		lastBoundDepth := min(biasStart, effMax) - 1
		wbBelow := newCheckedTree(t).StartTrial(rng, 1, 10, false)
		if arm, err := wbBelow.ChooseChoice([]uint32{1, 1}, nil, lastBoundDepth, maxD); err != nil || arm != 1 {
			t.Fatalf("maxD=%d below biasStart (rec=%d) boundary trial 1 = (%d,%v), want deterministic arm 1",
				maxD, lastBoundDepth, arm, err)
		}
		if effMax >= 3 {
			arm0Hits := 0
			arm1Hits := 0
			for range 120 {
				wbAt := newCheckedTree(t).StartTrial(rng, 1, 10, false)
				arm, err := wbAt.ChooseChoice([]uint32{1, 1}, nil, biasStart, maxD)
				if err != nil {
					t.Fatal(err)
				}
				if arm == 0 {
					arm0Hits++
				} else {
					arm1Hits++
				}
			}
			if arm0Hits < 55 || arm1Hits == 0 {
				t.Fatalf("maxD=%d at biasStart=%d unexpected arm distribution (arm0=%d/120 arm1=%d/120)",
					maxD, biasStart, arm0Hits, arm1Hits)
			}
		}
		if effMax >= 2 {
			// MustExhaust at recDepth = effMax - 1 suppresses linear bias so arm 1 (weight 1,000,000) wins trial 0.
			wm := newCheckedTree(t).StartTrial(rng, 0, 0, true)
			if arm, err := wm.ChooseChoice([]uint32{1, 1_000_000}, nil, effMax-1, maxD); err != nil || arm != 1 {
				t.Fatalf("maxD=%d MustExhaust at rec=%d applied linear bias: got (%d,%v), want arm 1",
					maxD, effMax-1, arm, err)
			}
		}
	}

	// 4. Direct SelectWeightedChoiceArm and SampleWeightedChoice deterministic contracts:
	//    - nil/empty/all-zero/all-disallowed weights return (0, false) without invoking drawTarget,
	//    - allow is never invoked on zero-weight arms,
	//    - 1-allowed-arm and recDepth >= maxRecDepth forced selections return without invoking drawTarget,
	//    - nil drawTarget defaults target to 0 and selects the lowest-index allowed positive-weight arm,
	//    - disallowed firstPos preserves remaining arms' unscaled relative weights and falls back at recDepth >= maxRecDepth,
	//    - exact cumulative acc interval boundaries across [0, total) and out-of-range target >= total clamping.
	neverDraw := func(total uint64) uint64 {
		t.Fatalf("SelectWeightedChoiceArm unexpectedly invoked drawTarget(total=%d)", total)
		return 0
	}
	for _, zeroW := range [][]uint32{nil, {}, {0}, {0, 0, 0}} {
		for _, drawFn := range []func(uint64) uint64{neverDraw, nil} {
			if arm, ok := SelectWeightedChoiceArm(zeroW, 0, DefaultMaxRecDepth, nil, drawFn); ok || arm != 0 {
				t.Fatalf("SelectWeightedChoiceArm(%v) = (%d, %v), want (0, false)", zeroW, arm, ok)
			}
		}
		if arm, ok := SampleWeightedChoice(rng, zeroW, 0, DefaultMaxRecDepth, nil); ok || arm != 0 {
			t.Fatalf("SampleWeightedChoice(%v) = (%d, %v), want (0, false)", zeroW, arm, ok)
		}
	}
	for _, drawFn := range []func(uint64) uint64{neverDraw, nil} {
		if arm, ok := SelectWeightedChoiceArm([]uint32{0, 3, 5}, 0, DefaultMaxRecDepth, func(int) bool { return false }, drawFn); ok || arm != 0 {
			t.Fatalf("SelectWeightedChoiceArm(all disallowed) = (%d, %v), want (0, false)", arm, ok)
		}
		if arm, ok := SelectWeightedChoiceArm([]uint32{0, 0, 7, 0}, 0, DefaultMaxRecDepth, nil, drawFn); !ok || arm != 2 {
			t.Fatalf("SelectWeightedChoiceArm(single positive) = (%d, %v), want (2, true)", arm, ok)
		}
		if arm, ok := SelectWeightedChoiceArm([]uint32{0, 2, 7, 0}, 5, DefaultMaxRecDepth, func(i int) bool { return i == 2 }, drawFn); !ok || arm != 2 {
			t.Fatalf("SelectWeightedChoiceArm(single allowed non-firstPos) = (%d, %v), want (2, true)", arm, ok)
		}
		if arm, ok := SelectWeightedChoiceArm([]uint32{0, 2, 99999}, DefaultMaxRecDepth, 0, nil, drawFn); !ok || arm != 1 {
			t.Fatalf("SelectWeightedChoiceArm(forced recDepth=17, maxRecDepth=0) = (%d, %v), want (1, true)", arm, ok)
		}
	}

	// Sparse weights: allow must never be called on zero-weight indices, and exact target sweep
	// at recDepth=5 (maxRecDepth=16: biasStart=4, span=13, k=2, rem=11) over [0, 1, 0, 6, 6, 0]
	// yields effFirst = 13*1 + 2*12 = 37, eff3 = 11*6 = 66, eff4 = 11*6 = 66, total = 169.
	sparseW := []uint32{0, 1, 0, 6, 6, 0}
	checkNoZeroAllow := func(i int) bool {
		if sparseW[i] == 0 {
			t.Fatalf("allow invoked on zero-weight arm %d", i)
		}
		return true
	}
	for _, recD := range []int{0, 5} {
		if arm, ok := SelectWeightedChoiceArm(sparseW, recD, 16, checkNoZeroAllow, nil); !ok || arm != 1 {
			t.Fatalf("nil drawTarget recD=%d SelectWeightedChoiceArm = (%d, %v), want (1, true)", recD, arm, ok)
		}
		if arm, ok := SelectWeightedChoiceArm(sparseW, recD, 16, func(i int) bool {
			checkNoZeroAllow(i)
			return i != 1
		}, nil); !ok || arm != 3 {
			t.Fatalf("nil drawTarget disallowed-firstPos recD=%d SelectWeightedChoiceArm = (%d, %v), want (3, true)", recD, arm, ok)
		}
	}
	if arm, ok := SelectWeightedChoiceArm(sparseW, 16, 16, func(i int) bool {
		checkNoZeroAllow(i)
		return i != 1
	}, nil); !ok || arm != 3 {
		t.Fatalf("nil drawTarget disallowed-firstPos recD=16 SelectWeightedChoiceArm = (%d, %v), want (3, true)", arm, ok)
	}
	for target := uint64(0); target <= 175; target++ {
		var gotTotal uint64
		gotArm, ok := SelectWeightedChoiceArm(sparseW, 5, 16, checkNoZeroAllow, func(tot uint64) uint64 {
			gotTotal = tot
			return target
		})
		if !ok || gotTotal != 169 {
			t.Fatalf("target=%d SelectWeightedChoiceArm total=%d ok=%v, want total=169 ok=true", target, gotTotal, ok)
		}
		wantArm := 4
		switch {
		case target < 37:
			wantArm = 1
		case target < 37+66:
			wantArm = 3
		}
		if gotArm != wantArm {
			t.Fatalf("target=%d SelectWeightedChoiceArm = %d, want %d", target, gotArm, wantArm)
		}
	}

	// When firstPos (arm 1) is disallowed by allow, remaining positive arms [3, 4] keep
	// unscaled weights (6 and 6, total = 12) even at recDepth >= maxRecDepth!
	for _, recD := range []int{5, 16, 25} {
		for _, tc := range []struct {
			target  uint64
			wantArm int
		}{
			{0, 3},
			{5, 3},
			{6, 4},
			{11, 4},
			{12, 4},
			{math.MaxUint64, 4},
		} {
			var gotTot uint64
			gotArm, ok := SelectWeightedChoiceArm(sparseW, recD, 16, func(i int) bool {
				checkNoZeroAllow(i)
				return i != 1
			}, func(tot uint64) uint64 {
				gotTot = tot
				return tc.target
			})
			if !ok || gotTot != 12 || gotArm != tc.wantArm {
				t.Fatalf("disallowed-firstPos recD=%d target=%d: got (arm=%d, tot=%d, ok=%v), want (arm=%d, tot=12, ok=true)",
					recD, tc.target, gotArm, gotTot, ok, tc.wantArm)
			}
		}
	}
}
