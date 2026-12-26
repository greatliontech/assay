package choicetree

import (
	"bytes"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"unicode"

	"github.com/greatliontech/assay/internal/ir"
)

// Pillar 2: Independent brute-force recursive enumerator ground-truth oracles,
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
			tree := NewTree()
			rng := rand.New(rand.NewPCG(0x1001, 0x2002))
			got := make(map[string]bool)
			trials := 0
			for !tree.Exhausted() {
				if trials > 32 {
					t.Fatalf("failed to exhaust 8-leaf tree in 32 trials")
				}
				w := tree.StartTrial(rng, trials, 2, mustExh)
				arm, err := w.ChooseChoice([]uint32{0, 2, 0, 3, 1}, nil, 0)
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
		tree := NewTree()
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
		tree := NewTree()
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
		alpha := ir.FromRuneTables(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 'a', Hi: 'e', Stride: 1}}})
		tree := NewTree()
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
		tree := NewTree()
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
		tree := NewTree()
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
		tree := NewTree()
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
		arm, err := w.ChooseChoice([]uint32{0, 5, 0}, nil, 0)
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
	tree := NewTree()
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
	bTree := NewTree()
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
	cBoundsTree := NewTree()
	cWeights := []uint32{1, 1, 1}
	wantCPairs := [][2]uint64{
		{0, 0},
		{1, 1},
		{2, 2},
		{1, 2}, // trial 3: ((3+1)%3=1, (3+2)%3=2)
	}
	for trial, want := range wantCPairs {
		w := cBoundsTree.StartTrial(rng, trial, 10, false)
		a, err := w.ChooseChoice(cWeights, nil, 0)
		if err != nil {
			t.Fatalf("choice bounds trial %d a: %v", trial, err)
		}
		b, err := w.ChooseChoice(cWeights, nil, 0)
		if err != nil {
			t.Fatalf("choice bounds trial %d b: %v", trial, err)
		}
		w.Commit()
		if a != want[0] || b != want[1] {
			t.Fatalf("choice bounds trial %d: got (%d,%d), want (%d,%d)", trial, a, b, want[0], want[1])
		}
	}
	cCollTree := NewTree()
	wcc0 := cCollTree.StartTrial(rng, 0, 10, false)
	if a, err := wcc0.ChooseChoice(cWeights, nil, 0); err != nil || a != 0 {
		t.Fatalf("cColl trial 0 = (%d,%v), want (0,nil)", a, err)
	}
	wcc0.Commit()
	wcc1 := cCollTree.StartTrial(rng, 0, 10, false) // same trialIdx=0 collides on arm 0 -> steps to arm 1!
	if a, err := wcc1.ChooseChoice(cWeights, nil, 0); err != nil || a != 1 {
		t.Fatalf("cColl collision step = (%d,%v), want (1,nil)", a, err)
	}
	wcc1.Commit()

	// Verify ChooseU64 boundary collision stepping:
	// First exhaust B[0]=0 on single-draw [0, 1000] via trial 0, then draw again at trial 0
	// (same startIdx=0 -> collides with 0 -> MUST step to B[1]=1000, not fall through to random!).
	collTree := NewTree()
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
	obTree := NewTree()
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
	obSingle := NewTree()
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
	// diagonal trials 0..2 hit ('a','a'), (NUL,NUL), (MaxRune,MaxRune); off-diagonal trial 3 hits (NUL, MaxRune).
	u8 := ir.UTF8Alphabet()
	allA := strings.Repeat("a", 300)
	allNUL := strings.Repeat("\x00", 300)
	allMaxR := strings.Repeat(string(rune(0x10FFFF)), 300)
	orTree := NewTree()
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
	orSingle := NewTree()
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
	// RuneTable ending at 'a' ('A'..'a'): Target() == At(len-1) == 'a'; deduplicated fills MUST be ['a', 'A'] (nb=2),
	// so trials 0..2 hit ('a','a'), ('A','A'), and off-diagonal ('A','a') (never duplicating 'a' at fills[2]).
	rtEndA := ir.FromRuneTables(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 'A', Hi: 'a', Stride: 1}}})
	endATree := NewTree()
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
	// RuneTable starting at 'a' ('a'..'z'): Target() == At(0) == 'a'; deduplicated fills MUST be ['a', 'z'] (nb=2),
	// so trial 0 hits ('a','a') and trial 1 hits ('z','z') (never duplicating 'a' at fills[1]).
	rtStartA := ir.FromRuneTables(&unicode.RangeTable{R16: []unicode.Range16{{Lo: 'a', Hi: 'z', Stride: 1}}})
	startATree := NewTree()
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
	intTree := NewTree()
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

	uintTree := NewTree()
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
	fTree := NewTree()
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

	lenSmallTree := NewTree()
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
	lenBoundTree := NewTree()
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
	mrTree := NewTree()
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
	mrASCIITree := NewTree()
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
	mrBTree := NewTree()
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
	srTree := NewTree()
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
