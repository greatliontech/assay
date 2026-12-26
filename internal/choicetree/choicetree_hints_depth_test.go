package choicetree

import (
	"bytes"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

type floatHintCall struct {
	bits             uint8
	flags            ir.FloatFlags
	minRank, maxRank uint64
}

type bytesHintCall struct {
	minBytes, maxBytes int
	alphaLen           uint64
	alphaTarget        byte
}

type runesHintCall struct {
	minRunes, maxRunes int
	alphaMode          ir.RuneAlphabetMode
	alphaLen           uint64
}

type stubHintSource struct {
	bools   []bool
	choices []uint64
	ints    []int64
	uints   []uint64
	floats  []uint64
	bytesV  [][]byte
	runesV  []string

	calls       int
	choiceArgs  [][]uint32
	intArgs     [][2]int64
	uintArgs    [][2]uint64
	floatArgs   []floatHintCall
	bytesArgs   []bytesHintCall
	runesArgs   []runesHintCall
}

func (s *stubHintSource) HintBool() (bool, bool) {
	s.calls++
	if len(s.bools) == 0 {
		return false, false
	}
	v := s.bools[0]
	s.bools = s.bools[1:]
	return v, true
}

func (s *stubHintSource) HintChoice(weights []uint32) (uint64, bool) {
	s.calls++
	s.choiceArgs = append(s.choiceArgs, slices.Clone(weights))
	if len(s.choices) == 0 {
		return 0, false
	}
	v := s.choices[0]
	s.choices = s.choices[1:]
	return v, true
}

func (s *stubHintSource) HintInt(minV, maxV int64) (int64, bool) {
	s.calls++
	s.intArgs = append(s.intArgs, [2]int64{minV, maxV})
	if len(s.ints) == 0 {
		return 0, false
	}
	v := s.ints[0]
	s.ints = s.ints[1:]
	return v, true
}

func (s *stubHintSource) HintUint(minV, maxV uint64) (uint64, bool) {
	s.calls++
	s.uintArgs = append(s.uintArgs, [2]uint64{minV, maxV})
	if len(s.uints) == 0 {
		return 0, false
	}
	v := s.uints[0]
	s.uints = s.uints[1:]
	return v, true
}

func (s *stubHintSource) HintFloatRank(bits uint8, flags ir.FloatFlags, minRank, maxRank uint64) (uint64, bool) {
	s.calls++
	s.floatArgs = append(s.floatArgs, floatHintCall{bits: bits, flags: flags, minRank: minRank, maxRank: maxRank})
	if len(s.floats) == 0 {
		return 0, false
	}
	v := s.floats[0]
	s.floats = s.floats[1:]
	return v, true
}

func (s *stubHintSource) HintBytes(minBytes, maxBytes int, alpha ir.ByteAlphabet) ([]byte, bool) {
	s.calls++
	s.bytesArgs = append(s.bytesArgs, bytesHintCall{minBytes: minBytes, maxBytes: maxBytes, alphaLen: alpha.Len(), alphaTarget: alpha.Target()})
	if len(s.bytesV) == 0 {
		return nil, false
	}
	v := s.bytesV[0]
	s.bytesV = s.bytesV[1:]
	return v, true
}

func (s *stubHintSource) HintRunes(minRunes, maxRunes int, alpha ir.RuneAlphabet) (string, bool) {
	s.calls++
	s.runesArgs = append(s.runesArgs, runesHintCall{minRunes: minRunes, maxRunes: maxRunes, alphaMode: alpha.Mode, alphaLen: alpha.Len()})
	if len(s.runesV) == 0 {
		return "", false
	}
	v := s.runesV[0]
	s.runesV = s.runesV[1:]
	return v, true
}

func TestHintSourceSteeringAndDeduplication(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x5151, 0x6262))

	// 1. Exact steering and domain-argument forwarding across all 7 primitives during boundary phase
	//    (hints override boundary phase!), verifying ChooseBytes and ChooseRunes do NOT steal HintInt
	//    from subsequent ChooseLen/ChooseInt, and singletons consume ZERO hints.
	t.Run("all_primitives_forwarding_and_singleton_alignment", func(t *testing.T) {
		tree := NewTree()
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

		// Singletons across every primitive (including recDepth >= 16 on ChooseChoice) must consume ZERO hints.
		if b, err := w.ChooseBool(0); err != nil || b {
			t.Fatalf("Bool(0) = (%v,%v)", b, err)
		}
		if b, err := w.ChooseBool(1); err != nil || !b {
			t.Fatalf("Bool(1) = (%v,%v)", b, err)
		}
		if c, err := w.ChooseChoice([]uint32{0, 5, 0}, nil, 0); err != nil || c != 1 {
			t.Fatalf("singleton Choice = (%d,%v)", c, err)
		}
		if c, err := w.ChooseChoice([]uint32{0, 2, 7}, []bool{false, false, true}, 16); err != nil || c != 1 {
			t.Fatalf("depth-16 forced Choice = (%d,%v), want firstPos=1", c, err)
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
		if hint.calls != 0 || len(w.path) != 0 {
			t.Fatalf("singleton/forced draws consumed %d hints or %d steps, want 0/0", hint.calls, len(w.path))
		}

		// Non-singleton draws consume their exact matching typed hints in lockstep and forward exact domains.
		// Also test HintBool=(false, true) on trialIdx=1, boundCap=10 with p=0.99 (where boundary phase
		// and p=0.99 both pick true) to verify false hints actively steer ChooseBool!
		wBoolFalse := NewTree().StartTrial(rng, 1, 10, false)
		wBoolFalse.SetHint(&stubHintSource{bools: []bool{false}})
		if bf, err := wBoolFalse.ChooseBool(0.99); err != nil || bf {
			t.Fatalf("hinted false ChooseBool(0.99) on boundary trial 1 = (%v,%v), want false", bf, err)
		}

		choiceWts := []uint32{1, 2, 3}
		if b, err := w.ChooseBool(0.5); err != nil || !b {
			t.Fatalf("hinted ChooseBool = (%v,%v), want true", b, err)
		}
		if c, err := w.ChooseChoice(choiceWts, []bool{true, false, false}, 0); err != nil || c != 2 {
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
	//        to non-zero/non-target boundary values (never pinning zero/target!), incrementing calls by 1 per draw;
	//    (b) SetHintEnabled(false) suppresses HintSource across ALL 9 methods (calls == 0);
	//    (c) SetHint(nil) followed directly by draws across ALL 9 methods (before SetHintEnabled(true))
	//        suppresses HintSource without nil dereference, and SetHintEnabled(true) after SetHint(nil) stays off;
	//    (d) MustExhaust suppresses HintSource across all enumerable methods (calls == 0).
	t.Run("nine_method_empty_hint_disable_clear_and_must_exhaust_matrix", func(t *testing.T) {
		loFM, hiFM, _ := ir.Float64RangeBounds(1.0, 100.0, 0)
		bAlphaM := ir.ByteRangeAlphabet('a', 'f')
		rAlphaM := ir.CustomRuneAlphabet("abcdef")

		// (a) Active empty HintSource returning (_, false) on trialIdx=1, boundCap=10:
		//     At trialIdx=1, synchronized diagonal index 1 picks B[1] (true, arm 1, max/upper boundary),
		//     distinct from zero/target (false, arm 0, min/target) across every one of the 9 methods!
		emptyH := &stubHintSource{}
		we := NewTree().StartTrial(rng, 1, 10, false)
		we.SetHint(emptyH)

		if b, err := we.ChooseBool(0.01); err != nil || !b {
			t.Fatalf("empty-hint ChooseBool fell back to (%v,%v), want boundary true", b, err)
		}
		if c, err := we.ChooseChoice([]uint32{1, 1, 1}, nil, 0); err != nil || c != 1 {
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

		runAllNine := func(w *WalkCursor, includeNonSingFloat bool) {
			if _, err := w.ChooseBool(0.5); err != nil {
				t.Fatal(err)
			}
			if _, err := w.ChooseChoice([]uint32{1, 1}, nil, 0); err != nil {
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

		// (b) SetHintEnabled(false) across ALL 9 methods -> 0 calls; re-enabling -> works!
		hd := fullHint()
		wd := NewTree().StartTrial(rng, 0, 0, false)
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
		wm := NewTree().StartTrial(rng, 0, 0, true)
		wm.SetHint(hm)
		runAllNine(wm, false)
		if hm.calls != 0 {
			t.Fatalf("MustExhaust invoked HintSource %d times", hm.calls)
		}
	})

	// 3. Collision stepping (including single-leaf hasBlockedSingle), adaptive-replay Choice clamping,
	//    numeric clamping, and Bool stream synchronization when one arm is already exhausted.
	t.Run("collision_stepping_choice_clamping_and_stream_sync", func(t *testing.T) {
		bTree := NewTree()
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

		bTree2 := NewTree()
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
			sTree := NewTree()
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
		cTree := NewTree()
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

		// Choice adaptive-replay clamping (REQ-eng-spans: adaptive-replay):
		// Highest index j <= idx with weights[j] > 0, else firstPos — verified against contrary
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
			wcl := NewTree().StartTrial(rng, 0, 10, false)
			wcl.SetHint(&stubHintSource{choices: []uint64{cc.hint}})
			got, err := wcl.ChooseChoice(sparseWts, cc.swarm, 0)
			if err != nil || got != cc.want {
				t.Fatalf("Choice clamp(hint=%d) = (%d,%v), want %d", cc.hint, got, err, cc.want)
			}
		}
		// Multi-zero gap above firstPos ([1, 1, 0, 0, 1], firstPos=0): hint=3 MUST step back
		// across BOTH zeros to arm 1 (not fall back to firstPos=0!).
		wMultiZero := NewTree().StartTrial(rng, 0, 10, false)
		wMultiZero.SetHint(&stubHintSource{choices: []uint64{3}})
		if got, err := wMultiZero.ChooseChoice([]uint32{1, 1, 0, 0, 1}, []bool{true, false, false, false, false}, 0); err != nil || got != 1 {
			t.Fatalf("multi-zero gap Choice clamp(hint=3) = (%d,%v), want 1", got, err)
		}
		// When the clamped arm (1) is already exhausted in ChoiceTree, ChooseChoice falls back to arm 3.
		exhClampTree := NewTree()
		wec0 := exhClampTree.StartTrial(rng, 0, 0, false)
		wec0.SetHint(&stubHintSource{choices: []uint64{1}})
		_, _ = wec0.ChooseChoice(sparseWts, nil, 0)
		wec0.Commit() // arm 1 exhausted!
		wec1 := exhClampTree.StartTrial(rng, 1, 0, false)
		wec1.SetHint(&stubHintSource{choices: []uint64{0}}) // clamps to 1 (exhausted) -> falls back to 3!
		if got, err := wec1.ChooseChoice(sparseWts, nil, 0); err != nil || got != 3 {
			t.Fatalf("exhausted clamped Choice fallback = (%d,%v), want 3", got, err)
		}
	})

	// 4. Sequence normalization, 1-char variable-length alphabets, length-collision padding & truncation,
	//    and cross-path non-enumerable (<=256B smallIntern and >256B SHA-256 hashIntern) value-set dedup.
	t.Run("sequence_normalization_resize_and_cross_path_overflow_dedup", func(t *testing.T) {
		oneB := ir.ByteRangeAlphabet('x', 'x')
		oneR := ir.CustomRuneAlphabet("y")
		w1 := NewTree().StartTrial(rng, 0, 0, false)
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
		wn := NewTree().StartTrial(rng, 0, 0, false)
		callerBuf := []byte{'f'}
		wn.SetHint(&stubHintSource{
			bytesV: [][]byte{
				callerBuf,            // len 1 padded by 3 elements with target 'b' -> "fbbb"
				[]byte{'f', 'z', '!'}, // out-of-alphabet 'z','!' -> 'b', padded by 2 -> "fbbbb"
				[]byte("fedcb9876"),  // truncated to max=3 -> "fed"
			},
			runesV: []string{
				"f",                // len 1 padded by 3 elements with target 'b' -> "fbbb"
				"Zλ\xff",           // 'λ' and invalid 0xff -> target 'a', padded by 2 -> "Zaaaa"
				"BCDEFG",           // truncated to max=2 -> "BC"
				"x\uFFFD\xff",      // valid U+FFFD preserved on UTF8Alphabet, invalid 0xff -> 'a' -> "x\uFFFDa"
				"\xff",             // ChooseRune invalid UTF-8 -> target 'a'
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
		wRuneEdge := NewTree().StartTrial(rng, 1, 10, false)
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
		bResizeTree := NewTree()
		rResizeTree := NewTree()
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
		// Trial 0 is UNHINTED (interned via normal ChooseBytes/ChooseRunes); Trial 1 hints Trial 0's exact value
		// and MUST recognize the exhausted key (verifying EvBytes vs EvRunes domain separation across both paths!),
		// while Trial 2 hints a fresh value and gets it verbatim.
		for _, sz := range []int{16, 300} {
			bTreeOv := NewTree()
			unhintedB, err := bTreeOv.StartTrial(rng, 0, 0, false).ChooseBytes(sz, sz, LenSmall, ir.FullByteAlphabet())
			if err != nil || len(unhintedB) != sz {
				t.Fatalf("sz=%d unhinted ChooseBytes: err=%v len=%d", sz, err, len(unhintedB))
			}
			bTreeOv.cursor.Commit()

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

			rTreeOv := NewTree()
			unhintedR, err := rTreeOv.StartTrial(rng, 0, 0, false).ChooseRunes(sz, sz, LenSmall, utf8Alpha)
			if err != nil {
				t.Fatalf("sz=%d unhinted ChooseRunes: %v", sz, err)
			}
			rTreeOv.cursor.Commit()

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

func TestRecursiveDepthLinearBiasAndSwarmFirstPos(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x7777, 0x8888))

	// 1. Inside SpanRecursive (recDepth >= 1), firstPos (2 for [0, 0, 1, 1]) MUST always remain
	//    Swarm-enabled, while at recDepth == 0 Swarm strictly masks arm 2 out.
	weightsWithLeadingZeros := []uint32{0, 0, 1, 1}
	swarmOnlyArm3 := []bool{false, false, false, true}

	for trial := range 20 {
		w := NewTree().StartTrial(rng, trial, 5, false)
		arm, err := w.ChooseChoice(weightsWithLeadingZeros, swarmOnlyArm3, 0)
		if err != nil || arm != 3 {
			t.Fatalf("recDepth=0 Swarm trial %d picked (%d,%v), want arm 3", trial, arm, err)
		}
	}

	wb1 := NewTree().StartTrial(rng, 0, 10, false)
	if arm, err := wb1.ChooseChoice(weightsWithLeadingZeros, swarmOnlyArm3, 1); err != nil || arm != 2 {
		t.Fatalf("recDepth=1 boundary trial 0 with Swarm [F,F,F,T] picked (%d,%v), want firstPos=2", arm, err)
	}
	var saw2, saw3 bool
	for range 64 {
		w := NewTree().StartTrial(rng, 0, 0, false)
		arm, err := w.ChooseChoice(weightsWithLeadingZeros, swarmOnlyArm3, 1)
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
		w := NewTree().StartTrial(rng, trial, 5, false)
		arm, err := w.ChooseChoice(jointWts, jointSwarm, 1)
		if err != nil || (arm != 1 && arm != 3) {
			t.Fatalf("recDepth=1 joint Swarm leaked masked arm 2: got (%d,%v)", arm, err)
		}
	}
	// Once {1, 3} are exhausted in a single Tree at recDepth = 1, trial 2 MUST fall back to masked arm 2.
	jointTree := NewTree()
	for trial := range 2 {
		wj := jointTree.StartTrial(rng, trial, 10, false)
		arm, err := wj.ChooseChoice(jointWts, jointSwarm, 1)
		if err != nil || (arm != 1 && arm != 3) {
			t.Fatalf("jointTree trial %d = (%d,%v)", trial, arm, err)
		}
		wj.Commit()
	}
	wjFallback := jointTree.StartTrial(rng, 2, 10, false)
	if arm, err := wjFallback.ChooseChoice(jointWts, jointSwarm, 1); err != nil || arm != 2 {
		t.Fatalf("jointTree fallback after exhausting {1,3} = (%d,%v), want 2", arm, err)
	}
	wjFallback.Commit()

	// At recDepth = 15 under jointSwarm, arm 2 MUST remain masked (0 hits) while linear bias
	// favors firstPos = 1 (effFirst = 13*1 + 12*12 = 157) over arm 3 (eff3 = 1*12 = 12 -> ~92.9% arm 1!).
	var joint15Hits1, joint15Hits3 int
	for range 200 {
		arm, err := NewTree().StartTrial(rng, 0, 0, false).ChooseChoice(jointWts, jointSwarm, 15)
		if err != nil || (arm != 1 && arm != 3) {
			t.Fatalf("recDepth=15 joint Swarm picked (%d,%v), expected only {1,3}", arm, err)
		}
		if arm == 1 {
			joint15Hits1++
		} else {
			joint15Hits3++
		}
	}
	if joint15Hits1 < 165 || joint15Hits3 == 0 {
		t.Fatalf("recDepth=15 joint Swarm failed linear bias: arm1=%d arm3=%d", joint15Hits1, joint15Hits3)
	}

	// Mismatched-length swarmEnabled slices (shorter or longer than baseWeights) MUST be ignored cleanly without panic.
	if arm, err := NewTree().StartTrial(rng, 1, 10, false).ChooseChoice([]uint32{1, 1}, []bool{false}, 0); err != nil || arm != 1 {
		t.Fatalf("short swarmEnabled ChooseChoice = (%d,%v), want boundary arm 1", arm, err)
	}
	// Over-long []bool{false, true, false} on trialIdx=0, boundCap=10: if honored via >=, picks arm 1;
	// ignoring mismatched-length Swarm picks boundary arm 0!
	if arm, err := NewTree().StartTrial(rng, 0, 10, false).ChooseChoice([]uint32{1, 1}, []bool{false, true, false}, 0); err != nil || arm != 0 {
		t.Fatalf("long swarmEnabled ChooseChoice = (%d,%v), want boundary arm 0", arm, err)
	}

	// 2. Boundary phase cutoff at recDepth == 4:
	for range 20 {
		w3 := NewTree().StartTrial(rng, 1, 10, false)
		if arm, err := w3.ChooseChoice([]uint32{1, 1}, nil, 3); err != nil || arm != 1 {
			t.Fatalf("recDepth=3 boundary trial 1 picked (%d,%v), want deterministic arm 1", arm, err)
		}
	}
	arm0AtDepth4BoundaryTrial := 0
	for range 100 {
		w4 := NewTree().StartTrial(rng, 1, 10, false)
		arm, err := w4.ChooseChoice([]uint32{1, 1}, nil, 4)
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

	// 3. Maximum recursion depth recDepth >= 16 (REQ-eng-spans: recursive-depth & combinator-framing):
	//    Forces firstPos deterministically across AUTO (lifting Swarm mask and ignoring HintChoice) and
	//    MustExhaust, emitting zero ChoiceTree steps and consuming zero HintSource calls.
	for _, depth := range []int{16, 17, 32} {
		for _, mustExh := range []bool{false, true} {
			tr := NewTree()
			h := &stubHintSource{choices: []uint64{3}}
			wd := tr.StartTrial(rng, 1, 10, mustExh)
			wd.SetHint(h)
			arm, err := wd.ChooseChoice([]uint32{0, 0, 1, 1_000_000}, swarmOnlyArm3, depth)
			if err != nil || arm != 2 {
				t.Fatalf("depth=%d mustExh=%v ChooseChoice = (%d,%v), want forced firstPos=2", depth, mustExh, arm, err)
			}
			if h.calls != 0 || len(wd.path) != 0 || wd.nodeDepth != 0 {
				t.Fatalf("depth=%d mustExh=%v emitted hintCalls=%d pathLen=%d nodeDepth=%d, want 0/0/0",
					depth, mustExh, h.calls, len(wd.path), wd.nodeDepth)
			}
			wd.Commit()
			if !tr.Exhausted() {
				t.Fatalf("depth=%d forced ChooseChoice did not behave as 0-choice singleton", depth)
			}
		}
	}

	// 4. Exact skewed 3-positive-arm linear interpolation across recDepth = 0, 3, 4, 9, 15:
	//    Using skewed weights [0, 1, 6, 6] (firstPos = 1 with firstWt = 1, arms 2 & 3 with otherTotal = 12,
	//    total base W = 13 -> denominator 13*13 = 169):
	//    - d = 0 and d = 3: P(1) = 13/169 (~1300/16900), P(2) = 78/169 (~7800), P(3) = 78/169 (~7800)
	//    - d = 4:           P(1) = (13*1 + 1*12)/169 = 25/169 (~2500),  P(2) = 72/169 (~7200), P(3) = 72/169 (~7200)
	//    - d = 9:           P(1) = (13*1 + 6*12)/169 = 85/169 (~8500),  P(2) = 42/169 (~4200), P(3) = 42/169 (~4200)
	//    - d = 15:          P(1) = (13*1 + 12*12)/169 = 157/169 (~15700), P(2) = 6/169 (~600),  P(3) = 6/169 (~600)
	//    This simultaneously pins otherTotal += wt across >=3 positive arms, firstWt != otherTotal asymmetry,
	//    and exact constants 13, (d - 3), and (16 - d).
	skewWeights := []uint32{0, 1, 6, 6}
	const skewSamples = 16900
	sampleSkew := func(depth int) [4]int {
		var counts [4]int
		localRng := rand.New(rand.NewPCG(0x4321, uint64(200+depth)))
		for range skewSamples {
			arm, err := NewTree().StartTrial(localRng, 0, 0, false).ChooseChoice(skewWeights, nil, depth)
			if err != nil {
				t.Fatalf("skew depth %d: %v", depth, err)
			}
			counts[arm]++
		}
		if counts[0] != 0 {
			t.Fatalf("skew depth %d picked zero-weight arm 0", depth)
		}
		return counts
	}
	checkArm := func(depth, arm, got, want, tol int) {
		t.Helper()
		if got < want-tol || got > want+tol {
			t.Fatalf("depth %d arm %d: hits = %d/%d, want %d ± %d", depth, arm, got, skewSamples, want, tol)
		}
	}

	for _, d := range []int{0, 1, 2, 3} {
		cd := sampleSkew(d)
		checkArm(d, 1, cd[1], 1300, 160)
		checkArm(d, 2, cd[2], 7800, 260)
		checkArm(d, 3, cd[3], 7800, 260)
	}

	c4 := sampleSkew(4)
	c9 := sampleSkew(9)
	c15 := sampleSkew(15)

	checkArm(4, 1, c4[1], 2500, 200)
	checkArm(4, 2, c4[2], 7200, 260)
	checkArm(4, 3, c4[3], 7200, 260)

	checkArm(9, 1, c9[1], 8500, 260)
	checkArm(9, 2, c9[2], 4200, 240)
	checkArm(9, 3, c9[3], 4200, 240)

	checkArm(15, 1, c15[1], 15700, 150)
	checkArm(15, 2, c15[2], 600, 110)
	checkArm(15, 3, c15[3], 600, 110)

	// Equal-weight [1, 1] at d = 4 over 26,000 draws: exact P(0) = 14/26 (14,000 ± 220),
	// whereas 12*firstWt yields 13/25 = 0.5200 (13,520) and 14*firstWt yields 15/27 = 0.5556 (14,444).
	eqRng := rand.New(rand.NewPCG(0x9999, 0xaaaa))
	eq0Hits := 0
	const eqSamples = 26000
	for range eqSamples {
		arm, err := NewTree().StartTrial(eqRng, 0, 0, false).ChooseChoice([]uint32{1, 1}, nil, 4)
		if err != nil {
			t.Fatal(err)
		}
		if arm == 0 {
			eq0Hits++
		}
	}
	if eq0Hits < 14000-220 || eq0Hits > 14000+220 {
		t.Fatalf("equal [1,1] depth 4: arm 0 hits = %d/%d, want 14000 ± 220", eq0Hits, eqSamples)
	}

	// Verify uint32 MaxUint32 weights never overflow 64-bit arithmetic at recDepth = 15.
	maxWts := []uint32{0, math.MaxUint32, math.MaxUint32, math.MaxUint32}
	var maxHits1 int
	for range 200 {
		arm, err := NewTree().StartTrial(rng, 0, 0, false).ChooseChoice(maxWts, nil, 15)
		if err != nil || arm == 0 {
			t.Fatalf("MaxUint32 depth 15 = (%d,%v)", arm, err)
		}
		if arm == 1 {
			maxHits1++
		}
	}
	if maxHits1 < 170 {
		t.Fatalf("MaxUint32 depth 15 overflowed weight bias: hits=%d/200", maxHits1)
	}

	// 5. When firstPos is already exhausted at a ChoiceTree node, recDepth >= 4 MUST preserve
	//    remaining unexhausted arms' relative weights (firstWt == 0 guard).
	exhFirstTree := NewTree()
	wf0 := exhFirstTree.StartTrial(rng, 0, 0, false)
	wf0.SetHint(&stubHintSource{choices: []uint64{0}})
	if a, err := wf0.ChooseChoice([]uint32{1, 1, 100}, nil, 15); err != nil || a != 0 {
		t.Fatalf("exhaust firstPos setup = (%d,%v)", a, err)
	}
	wf0.Commit()

	arm2Hits := 0
	for range 100 {
		wf := exhFirstTree.StartTrial(rng, 1, 0, false)
		a, err := wf.ChooseChoice([]uint32{1, 1, 100}, nil, 15)
		if err != nil || a == 0 {
			t.Fatalf("exhausted firstPos draw = (%d,%v)", a, err)
		}
		if a == 2 {
			arm2Hits++
		}
		wf.Abort()
	}
	if arm2Hits < 85 {
		t.Fatalf("exhausted firstPos lost relative weights [1, 100] at recDepth=15: arm2Hits=%d/100", arm2Hits)
	}

	// 6. MustExhaust MUST NOT apply recDepth = 15 linear bias (arm 1 with weight 1,000,000 wins on trial 0).
	wm := NewTree().StartTrial(rng, 0, 0, true)
	if arm, err := wm.ChooseChoice([]uint32{1, 1_000_000}, nil, 15); err != nil || arm != 1 {
		t.Fatalf("MustExhaust applied recDepth=15 bias: got (%d,%v), want arm 1", arm, err)
	}
}
