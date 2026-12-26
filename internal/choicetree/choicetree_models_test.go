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

func TestSwarmMaskingAndExhaustionFallback(t *testing.T) {
	// Declared weights: [0, 1, 1, 1] -> legal arms {1, 2, 3}.
	// Swarm enables ONLY arm 2 (NOT the first positive arm 1!) on every trial (`[false, false, true, false]`).
	// Trial 0 must pick Swarm-enabled arm 2 in both random (boundCap=0) and boundary (boundCap=10) modes.
	// Once arm 2 is exhausted, Trials 1 and 2 MUST fall back to Swarm-disabled arms {1, 3},
	// never prematurely marking the tree exhausted after arm 2 alone!
	baseWeights := []uint32{0, 1, 1, 1}
	swarmOnlyArm2 := []bool{false, false, true, false}

	for _, boundCap := range []int{0, 10} {
		tree := NewTree()
		rng := rand.New(rand.NewPCG(77, 88))
		var order []uint64
		for trial := range 3 {
			w := tree.StartTrial(rng, trial, boundCap, false)
			arm, err := w.ChooseChoice(baseWeights, swarmOnlyArm2, 0)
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
	// [0, 1, 100] with Swarm [false, true, true] favors arm 2 — catching broken accumulation/break/skip).
	wRng := rand.New(rand.NewPCG(79, 89))
	var arm0Wins, arm2Wins int
	for range 100 {
		if a, err := NewTree().StartTrial(wRng, 0, 0, false).ChooseChoice([]uint32{100, 1}, nil, 0); err != nil {
			t.Fatalf("ChooseChoice([100,1]): %v", err)
		} else if a == 0 {
			arm0Wins++
		}
		if a, err := NewTree().StartTrial(wRng, 0, 0, false).ChooseChoice([]uint32{0, 1, 100}, []bool{false, true, true}, 0); err != nil {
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
	tDet := NewTree()
	rngDet := rand.New(rand.NewPCG(93, 94))
	wd0 := tDet.StartTrial(rngDet, 0, 10, false)
	if arm, err := wd0.ChooseChoice(heavyWeights, swarmOnlyArm1, 0); err != nil || arm != 1 {
		t.Fatalf("det swarm trial 0 = (%d,%v), want 1", arm, err)
	}
	wd0.Commit()
	wd1 := tDet.StartTrial(rngDet, 1, 10, false)
	if arm, err := wd1.ChooseChoice(heavyWeights, swarmOnlyArm1, 0); err != nil || arm != 2 {
		t.Fatalf("det swarm boundary fallback trial 1 = (%d,%v), want exact boundary arm 2", arm, err)
	}
	wd1.Commit()

	// Verify MustExhaust ignores non-nil swarmEnabled (does not restrict selection to Swarm-enabled arm).
	tMust := NewTree()
	rngMust := rand.New(rand.NewPCG(95, 96))
	// Give arm 3 overwhelming weight (1_000_000 vs 1) while Swarm enables ONLY arm 1.
	// Under MustExhaust, Swarm is inactive so weighted sampling picks arm 3 with ~99.9999% probability.
	wm := tMust.StartTrial(rngMust, 0, 0, true)
	if arm, err := wm.ChooseChoice(heavyWeights, swarmOnlyArm1, 0); err != nil || arm != 3 {
		t.Fatalf("MustExhaust honored Swarm mask: got (%d,%v), want arm 3", arm, err)
	}

	// Verify Swarm boundary fallback when Swarm enables zero positive-weight arms
	// and weighted selection when Swarm enables 2 arms (1 exhausted, 1 remaining).
	tFallback := NewTree()
	rng := rand.New(rand.NewPCG(91, 92))
	wEmpty := tFallback.StartTrial(rng, 0, 5, false)
	if arm, err := wEmpty.ChooseChoice(baseWeights, []bool{true, false, false, false}, 0); err != nil || arm == 0 {
		t.Fatalf("all-disabled-positive-arms Swarm fallback failed: (%d,%v)", arm, err)
	}
	wEmpty.Commit()

	tTwo := NewTree()
	swarmTwo := []bool{false, true, true, false}
	for trial := range 3 {
		w := tTwo.StartTrial(rng, trial, 0, false)
		arm, err := w.ChooseChoice(baseWeights, swarmTwo, 0)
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
	// arm=0 exhausted (w.prefIdx+1 != nd.prefixLen); Swarm enabling only arm=0 MUST stay on arm=0!
	tMulti := NewTree()
	swarmArm0 := []bool{true, false}
	wm0 := tMulti.StartTrial(rng, 0, 0, false)
	a0, err := wm0.ChooseChoice([]uint32{1, 1}, swarmArm0, 0)
	if err != nil || a0 != 0 {
		t.Fatalf("multi-step Swarm trial 0 arm = (%d,%v), want 0", a0, err)
	}
	b0, err := wm0.ChooseBool(0.5)
	if err != nil {
		t.Fatalf("multi-step Swarm trial 0 bool: %v", err)
	}
	wm0.Commit()

	wm1 := tMulti.StartTrial(rng, 1, 0, false)
	a1, err := wm1.ChooseChoice([]uint32{1, 1}, swarmArm0, 0)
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
	tInt := NewTree()
	var seenB [3]bool
	for trial := range 3 {
		wi := tInt.StartTrial(rng, trial, 0, false)
		arm, err := wi.ChooseChoice([]uint32{1, 1}, swarmArm0, 0)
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
			root := &tInt.nodes[tInt.root]
			if root.isLeaf || root.prefixLen != 1 || root.branchExh {
				t.Fatalf("expected internal root with prefixLen=1 branchExh=false, got isLeaf=%v prefixLen=%d branchExh=%v",
					root.isLeaf, root.prefixLen, root.branchExh)
			}
		}
	}
	// Now all 3 children under arm 0 are exhausted -> trial 3 falls back to arm 1.
	wi3 := tInt.StartTrial(rng, 3, 0, false)
	if arm, err := wi3.ChooseChoice([]uint32{1, 1}, swarmArm0, 0); err != nil || arm != 1 {
		t.Fatalf("internal-prefix Swarm trial 3 after exhausting arm 0 = (%d,%v), want 1", arm, err)
	}
	wi3.Abort()
}

func TestFilterMarkRewindRejectAndAbortSoundness(t *testing.T) {
	// Case 1: Local subtree exhaustion exits immediately and marks parent edge exhausted.
	// Outer x in {0, 1}; inside Filter, y in {0, 1}; predicate accepts iff x == 1 && y == 1.
	tree := NewTree()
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
			// Local exhaustion already marked x's leaves; do NOT re-commit aborted cursor.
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
	tree2 := NewTree()
	rng2 := rand.New(rand.NewPCG(303, 404))
	// Outer x in {0, 1}; inner y in [0, 20]; cap = 2 retries; accept iff x == 0 && y == 17.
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
	tree3 := NewTree()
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
	tree4 := NewTree()
	wa0 := tree4.StartTrial(rng2, 0, 0, false)
	v0, _ := wa0.ChooseInt(0, 1, 0, DistUniform)
	wa0.Commit()
	wa1 := tree4.StartTrial(rng2, 1, 0, false)
	v1, _ := wa1.ChooseInt(0, 1, 0, DistUniform)
	if v1 == v0 {
		t.Fatalf("expected distinct second value over [0,1]")
	}
	wa1.Abort()
	if len(wa1.path) != 0 || len(wa1.zeroScratch) != 0 || !wa1.diverged || !wa1.aborted {
		t.Fatalf("Abort() did not clear cursor state: path=%d zero=%d diverged=%v aborted=%v",
			len(wa1.path), len(wa1.zeroScratch), wa1.diverged, wa1.aborted)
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
	tree5 := NewTree()
	w5 := tree5.StartTrial(rng2, 3, 10, false) // trialIdx=3 >= nb=3 -> off-diagonal uses nodeDepth!
	mOuter := w5.Mark()
	// Draw a zero-weight Choice inside Filter and reject -> zeroScratch and nodeDepth must rewind!
	if _, err := w5.ChooseChoice([]uint32{0, 1, 1}, nil, 0); err != nil {
		t.Fatalf("tree5 ChooseChoice: %v", err)
	}
	if len(w5.zeroScratch) != 1 || w5.nodeDepth != 1 {
		t.Fatalf("expected zeroScratch=1 nodeDepth=1 before rewind, got %d %d", len(w5.zeroScratch), w5.nodeDepth)
	}
	if w5.RewindReject(mOuter) {
		t.Fatalf("tree5 prematurely reported local exhaustion after 1 of 2 arms")
	}
	if len(w5.zeroScratch) != 0 || w5.nodeDepth != 0 {
		t.Fatalf("RewindReject failed to restore zeroScratch=%d nodeDepth=%d", len(w5.zeroScratch), w5.nodeDepth)
	}
	// Nested Mark: second arm succeeds outer filter, inner Mark rejects and rewinds inner only.
	if _, err := w5.ChooseChoice([]uint32{0, 1, 1}, nil, 0); err != nil {
		t.Fatalf("tree5 outer retry: %v", err)
	}
	mInner := w5.Mark()
	if _, err := w5.ChooseChoice([]uint32{0, 0, 1, 1}, nil, 0); err != nil {
		t.Fatalf("tree5 inner draw: %v", err)
	}
	if len(w5.zeroScratch) != 3 || w5.nodeDepth != 2 {
		t.Fatalf("expected zeroScratch=3 nodeDepth=2 inside nested mark, got %d %d", len(w5.zeroScratch), w5.nodeDepth)
	}
	if w5.RewindReject(mInner) {
		t.Fatalf("nested RewindReject prematurely exhausted 2-arm inner choice")
	}
	if len(w5.zeroScratch) != 1 || w5.nodeDepth != 1 {
		t.Fatalf("nested RewindReject failed to restore outer mark state: zeroScratch=%d nodeDepth=%d", len(w5.zeroScratch), w5.nodeDepth)
	}
	w5.Abort()

	// Case 6: Multi-level resyncFromRoot traversal across a non-empty root prefix (prefIdx>0),
	// internal branch transition (resetting prefIdx=0), and child prefix.
	tree6 := NewTree()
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
	tree7 := NewTree()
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
}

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
