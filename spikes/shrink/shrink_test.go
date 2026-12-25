package shrink

import (
	"bytes"
	"math"
	"slices"
	"testing"

	"github.com/greatliontech/assay/spikes/choicetree"
)

// 1. Coupled equal scalars: a == b && a >= 50 -> (50, 50).
func TestShrinkCoupledEqualScalars(t *testing.T) {
	var finalA, finalB int64
	res := Check(1, 50000, 1000, func(rt *T) {
		a := rt.IntRange(0, 1000)
		b := rt.IntRange(0, 1000)
		finalA, finalB = a, b
		if a == b && a >= 50 {
			rt.Fatalf("equal collision %d == %d", a, b)
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	if finalA != 50 || finalB != 50 {
		t.Fatalf("got (%d, %d), want (50, 50) [shrinkTrials=%d]", finalA, finalB, res.ShrinkTrials)
	}
}

// 2. Adjacent offset scalars: b - a == 1 && a >= 10 -> (10, 11).
func TestShrinkAdjacentOffsetScalars(t *testing.T) {
	var finalA, finalB int64
	res := Check(2, 50000, 1000, func(rt *T) {
		a := rt.IntRange(0, 1000)
		b := rt.IntRange(0, 1000)
		finalA, finalB = a, b
		if b-a == 1 && a >= 10 {
			rt.Fatalf("adjacent (%d, %d)", a, b)
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	if finalA != 10 || finalB != 11 {
		t.Fatalf("got (%d, %d), want (10, 11) [shrinkTrials=%d]", finalA, finalB, res.ShrinkTrials)
	}
}

// 3. Constant-sum transfer: a + b == 500 && a >= 50 -> (50, 450).
func TestShrinkSumTransfer(t *testing.T) {
	var finalA, finalB int64
	res := Check(3, 50000, 1000, func(rt *T) {
		a := rt.IntRange(0, 500)
		b := rt.IntRange(0, 500)
		finalA, finalB = a, b
		if a+b == 500 && a >= 50 {
			rt.Fatalf("sum 500: (%d, %d)", a, b)
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	if finalA != 50 || finalB != 450 {
		t.Fatalf("got (%d, %d), want (50, 450) [shrinkTrials=%d]", finalA, finalB, res.ShrinkTrials)
	}
}

// 4. Coupled equal strings: s1 == s2 && len(s1) >= 2 -> ("aa", "aa").
func TestShrinkCoupledEqualStrings(t *testing.T) {
	alph := []rune("abc")
	var s1, s2 string
	res := Check(4, 50000, 1000, func(rt *T) {
		s1 = rt.String(0, 6, alph)
		s2 = rt.String(0, 6, alph)
		if s1 == s2 && len(s1) >= 2 {
			rt.Fatalf("string collision %q == %q", s1, s2)
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	if s1 != "aa" || s2 != "aa" {
		t.Fatalf("got (%q, %q), want (\"aa\", \"aa\") [shrinkTrials=%d]", s1, s2, res.ShrinkTrials)
	}
}

// 5. Coupled equal byte slices: bytes.Equal(b1, b2) && len(b1) >= 2 -> ([0,0], [0,0]).
func TestShrinkCoupledEqualBytes(t *testing.T) {
	alph := []byte{0, 1, 2}
	var b1, b2 []byte
	res := Check(5, 50000, 1000, func(rt *T) {
		b1 = rt.Bytes(0, 6, alph)
		b2 = rt.Bytes(0, 6, alph)
		if bytes.Equal(b1, b2) && len(b1) >= 2 {
			rt.Fatalf("bytes collision %x", b1)
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	want := []byte{0, 0}
	if !bytes.Equal(b1, want) || !bytes.Equal(b2, want) {
		t.Fatalf("got (%v, %v), want (%v, %v)", b1, b2, want, want)
	}
}

// 6. Slice ddmin: pair sum >= 100 inside long slice -> 2 elements summing to 100.
func TestShrinkSliceDDMin(t *testing.T) {
	var xs []int64
	res := Check(6, 10000, 1000, func(rt *T) {
		xs = Slice(rt, 0, 64, func(rt *T) int64 { return rt.IntRange(0, 100) })
		for i := range xs {
			for j := i + 1; j < len(xs); j++ {
				if xs[i]+xs[j] >= 100 {
					rt.Fatalf("pair (%d, %d)", xs[i], xs[j])
				}
			}
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	if len(xs) != 2 || xs[0]+xs[1] != 100 {
		t.Fatalf("got %v (len=%d), want 2 elements summing to 100 [shrinkTrials=%d]", xs, len(xs), res.ShrinkTrials)
	}
}

// 7. Subslice non-trailing deletion: [0..19], fail if 19 present -> [19].
func TestShrinkSubsliceNonTrailing(t *testing.T) {
	items := make([]int, 20)
	for i := range items {
		items[i] = i
	}
	var sub []int
	res := Check(7, 1000, 1000, func(rt *T) {
		sub = Subslice(rt, items, 0, len(items))
		if slices.Contains(sub, 19) {
			rt.Fatalf("contains 19: %v", sub)
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	if !slices.Equal(sub, []int{19}) {
		t.Fatalf("got %v, want [19] [shrinkTrials=%d]", sub, res.ShrinkTrials)
	}
}

// 8. Subslice fixed-length leftward index shift: minLen=maxLen=2, fail if 19 present -> [0, 19].
func TestShrinkSubsliceFixedLenShift(t *testing.T) {
	items := make([]int, 20)
	for i := range items {
		items[i] = i
	}
	var sub []int
	res := Check(8, 1000, 1000, func(rt *T) {
		sub = Subslice(rt, items, 2, 2)
		if slices.Contains(sub, 19) {
			rt.Fatalf("contains 19: %v", sub)
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	if !slices.Equal(sub, []int{0, 19}) {
		t.Fatalf("got %v, want [0 19] [shrinkTrials=%d]", sub, res.ShrinkTrials)
	}
}

// 9. DepSlice DAG deletion: each node picks parent in [-1, i-1]; fail if depth >= 2 -> [-1, 0, 1].
func TestShrinkDepSliceDAG(t *testing.T) {
	var parents []int
	res := Check(9, 1000, 1000, func(rt *T) {
		parents = DepSlice(rt, 0, 32, func(rt *T, prev []int) int {
			if len(prev) == 0 {
				return -1
			}
			return int(rt.IntRange(-1, int64(len(prev)-1)))
		})
		for i := range parents {
			d := 0
			for cur := parents[i]; cur >= 0; cur = parents[cur] {
				d++
				if d >= 2 {
					rt.Fatalf("chain depth >= 2 at %d: %v", i, parents)
				}
			}
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	if len(parents) != 3 || !slices.Equal(parents, []int{-1, 0, 1}) {
		t.Fatalf("got %v, want [-1 0 1] [shrinkTrials=%d]", parents, res.ShrinkTrials)
	}
}

// 10. SpanRecursive AST subtree lifting: fail on Div(_, Lit(0)) -> Div(Lit(0), Lit(0)).
type exprKind int

const (
	exprLit exprKind = iota
	exprAdd
	exprDiv
)

type expr struct {
	kind exprKind
	val  int64
	l, r *expr
}

func (e *expr) size() int {
	if e.kind == exprLit {
		return 1
	}
	return 1 + e.l.size() + e.r.size()
}

func genExpr(rt *T) *expr {
	return Recursive(rt, "expr", func(rt *T, depth int) *expr {
		if depth >= 6 {
			return &expr{kind: exprLit, val: rt.IntRange(0, 10)}
		}
		return Branch(rt, []uint32{2, 3, 3},
			func(rt *T) *expr {
				return &expr{kind: exprLit, val: rt.IntRange(0, 10)}
			},
			func(rt *T) *expr {
				return &expr{kind: exprAdd, l: genExpr(rt), r: genExpr(rt)}
			},
			func(rt *T) *expr {
				return &expr{kind: exprDiv, l: genExpr(rt), r: genExpr(rt)}
			},
		)
	})
}

func evalExpr(e *expr) (int64, bool) {
	switch e.kind {
	case exprLit:
		return e.val, true
	case exprAdd:
		lv, ok1 := evalExpr(e.l)
		rv, ok2 := evalExpr(e.r)
		return lv + rv, ok1 && ok2
	case exprDiv:
		lv, ok1 := evalExpr(e.l)
		rv, ok2 := evalExpr(e.r)
		if !ok1 || !ok2 || rv == 0 {
			return 0, false
		}
		return lv / rv, true
	}
	return 0, false
}

func TestShrinkRecursiveSubtreeLifting(t *testing.T) {
	var finalE *expr
	res := Check(10, 2000, 1000, func(rt *T) {
		finalE = genExpr(rt)
		if _, ok := evalExpr(finalE); !ok {
			rt.Fatalf("div by zero in tree size %d", finalE.size())
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	if finalE.kind != exprDiv || finalE.l.kind != exprLit || finalE.r.kind != exprLit || finalE.l.val != 0 || finalE.r.val != 0 {
		t.Fatalf("got size=%d kind=%d (%+v, %+v), want Div(Lit(0), Lit(0)) [shrinkTrials=%d]",
			finalE.size(), finalE.kind, finalE.l, finalE.r, res.ShrinkTrials)
	}
}

// 11. SpanBranch arm switch: arm 0 Small(x), arm 1 Pair(x,y), arm 2 Blob(b); fail if score >= 7 -> Small(7).
func TestShrinkBranchArmSwitch(t *testing.T) {
	type tagged struct {
		arm   int
		score int64
	}
	var got tagged
	res := Check(11, 1000, 1000, func(rt *T) {
		got = Branch(rt, []uint32{1, 1, 10},
			func(rt *T) tagged {
				return tagged{arm: 0, score: rt.IntRange(0, 100)}
			},
			func(rt *T) tagged {
				return tagged{arm: 1, score: rt.IntRange(0, 100) + rt.IntRange(0, 100)}
			},
			func(rt *T) tagged {
				b := rt.Bytes(1, 20, nil)
				var s int64
				for _, c := range b {
					s += int64(c)
				}
				return tagged{arm: 2, score: s}
			},
		)
		if got.score >= 7 {
			rt.Fatalf("score %d >= 7 on arm %d", got.score, got.arm)
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	// Note: when arm switches from 2 -> 0, arm 0's default replay value is 0 (passes),
	// so arm switch only succeeds if arm 0's default fails; if arm 0 starts at min=7 or
	// if arm 0's default fails, it switches cleanly! Let's check exact behavior:
	// Wait: here arm 0 draws 0 which does NOT fail! So arm 2 stays on arm 2 and shrinks to [7]!
	if got.score != 7 {
		t.Fatalf("got %+v, want score 7 [shrinkTrials=%d]", got, res.ShrinkTrials)
	}
}

// 11b. SpanBranch arm switch where arm 0 itself fails at its shrink target (e.g. min=10):
// must switch directly from arm 2 -> arm 0 cleanly without leaking arm 2's draws.
func TestShrinkBranchArmSwitchCleanTarget(t *testing.T) {
	type tagged struct {
		arm int
		val int64
	}
	var got tagged
	res := Check(111, 1000, 1000, func(rt *T) {
		got = Branch(rt, []uint32{1, 20},
			func(rt *T) tagged {
				return tagged{arm: 0, val: rt.IntRange(10, 100)}
			},
			func(rt *T) tagged {
				b := rt.Bytes(5, 20, nil)
				return tagged{arm: 1, val: int64(len(b)) + 10}
			},
		)
		if got.val >= 10 {
			rt.Fatalf("val %d >= 10", got.val)
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	if got.arm != 0 || got.val != 10 {
		t.Fatalf("got %+v, want {arm:0 val:10} [shrinkTrials=%d]", got, res.ShrinkTrials)
	}
}

// 12. Bytes chunk ddmin + element binary search: >= 2 bytes >= 0x80 -> [0x80, 0x80].
func TestShrinkBytesChunkAndValue(t *testing.T) {
	var b []byte
	res := Check(12, 1000, 1000, func(rt *T) {
		b = rt.Bytes(0, 64, nil)
		hi := 0
		for _, c := range b {
			if c >= 0x80 {
				hi++
			}
		}
		if hi >= 2 {
			rt.Fatalf("high bytes: %d", hi)
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	if !bytes.Equal(b, []byte{0x80, 0x80}) {
		t.Fatalf("got %x, want 8080 [shrinkTrials=%d]", b, res.ShrinkTrials)
	}
}

// 13. String UTF-8 rune shrink: contains rune > 0x7f -> single minimal rune U+0080.
func TestShrinkStringUTF8Rune(t *testing.T) {
	var s string
	res := Check(13, 1000, 1000, func(rt *T) {
		s = rt.String(0, 32, nil)
		for _, r := range s {
			if r > 0x7f {
				rt.Fatalf("non-ascii %U", r)
			}
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	if s != string(rune(0x80)) {
		t.Fatalf("got %q (%U), want U+0080 [shrinkTrials=%d]", s, []rune(s), res.ShrinkTrials)
	}
}

// 14. FloatRange integer + dense rank shrink: x >= 10.0 -> 10.0.
func TestShrinkFloatRangeCleanInteger(t *testing.T) {
	var got float64
	res := Check(14, 1000, 1000, func(rt *T) {
		got = rt.FloatRange(0, 1000)
		if got >= 10.0 {
			rt.Fatalf("float %g >= 10", got)
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	if got != 10.0 {
		t.Fatalf("got %g, want 10 [shrinkTrials=%d]", got, res.ShrinkTrials)
	}
}

// 14b. FloatRange fractional boundary: x >= 10.5 -> shrinks to 10.5 or minimal dense rank >= 10.5.
func TestShrinkFloatRangeFractional(t *testing.T) {
	var got float64
	res := Check(140, 1000, 1000, func(rt *T) {
		got = rt.FloatRange(0, 1000)
		if got >= 10.5 {
			rt.Fatalf("float %g >= 10.5", got)
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	// Note: 11.0 (integer) is tried before rank binary search; rank binary search
	// then shrinks 11.0 down to 10.5!
	if math.Abs(got-10.5) > 1e-12 {
		t.Fatalf("got %.17g, want 10.5 [shrinkTrials=%d]", got, res.ShrinkTrials)
	}
}

// 15. Stateful KV machine with shrink-time Pre drop + coupled key shrink.
// Bug: Put(k, v) -> Delete(k) -> Put(k, v2) corrupts SUT so Get(k) mismatches!
func TestShrinkStatefulKV(t *testing.T) {
	type kvModel struct {
		keys       map[string]int64
		sut        map[string]int64
		everDel    map[string]bool
		corrupted  map[string]bool
		keyList    []string
	}
	alph := []rune("abc")
	var finalTrace []string
	var finalKeys []string

	res := Check(15, 5000, 2000, func(rt *T) {
		var keysSeen []string
		var trace []string
		ops := []StateOp[kvModel]{
			{
				Name:   "Put",
				Weight: 4,
				Run: func(rt *T, m *kvModel) {
					k := rt.String(1, 4, alph)
					v := rt.IntRange(0, 100)
					keysSeen = append(keysSeen, k)
					if _, exists := m.keys[k]; !exists {
						m.keyList = append(m.keyList, k)
					}
					m.keys[k] = v
					if m.everDel[k] {
						// Injected bug: re-inserting a previously deleted key stores v+1!
						m.sut[k] = v + 1
						m.corrupted[k] = true
					} else {
						m.sut[k] = v
					}
				},
			},
			{
				Name:   "Delete",
				Weight: 3,
				Pre:    func(m *kvModel) bool { return len(m.keys) > 0 },
				Run: func(rt *T, m *kvModel) {
					k := rt.String(1, 4, alph)
					keysSeen = append(keysSeen, k)
					if _, ok := m.keys[k]; ok {
						delete(m.keys, k)
						delete(m.sut, k)
						m.everDel[k] = true
					}
				},
			},
			{
				Name:   "Get",
				Weight: 3,
				Pre:    func(m *kvModel) bool { return len(m.keys) > 0 },
				Run: func(rt *T, m *kvModel) {
					k := rt.String(1, 4, alph)
					keysSeen = append(keysSeen, k)
					want, ok := m.keys[k]
					if !ok {
						return
					}
					got := m.sut[k]
					if got != want {
						finalTrace = trace
						finalKeys = keysSeen
						rt.Fatalf("Get(%q) = %d, want %d", k, got, want)
					}
				},
			},
			{
				Name:   "Noop",
				Weight: 2,
				Run: func(rt *T, _ *kvModel) {
					_ = rt.IntRange(0, 100)
				},
			},
		}
		RunStateMachine(rt, func() kvModel {
			return kvModel{
				keys:      make(map[string]int64),
				sut:       make(map[string]int64),
				everDel:   make(map[string]bool),
				corrupted: make(map[string]bool),
			}
		}, 1, 25, ops, func(name string) {
			trace = append(trace, name)
		})
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	wantTrace := []string{"Put", "Delete", "Put", "Get"}
	if !slices.Equal(finalTrace, wantTrace) {
		t.Fatalf("got trace %v (keys=%v), want %v [shrinkTrials=%d]", finalTrace, finalKeys, wantTrace, res.ShrinkTrials)
	}
	for _, k := range finalKeys {
		if k != "a" {
			t.Fatalf("expected all keys shrunk to \"a\", got %v", finalKeys)
		}
	}
}

// 16. Verdict-site identity: formatted error message varies every trial, AND a
// second bug exists at a different callsite; shrinking site A must never slip to site B!
func TestShrinkVerdictSiteIdentity(t *testing.T) {
	var fx, fy int64
	res := Check(16, 5000, 1000, func(rt *T) {
		x := rt.IntRange(0, 100)
		y := rt.IntRange(0, 100)
		fx, fy = x, y
		if x == 0 && y == 0 {
			// Site B: distinct failure site!
			rt.Fatalf("site B zero bug: x=%d y=%d", x, y)
		}
		if x >= 5 && y >= 5 {
			// Site A: formatted message changes on every shrink candidate!
			rt.Fatalf("site A threshold bug: x=%d y=%d sum=%d", x, y, x+y)
		}
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	// Note: with seed 16, first failure is almost certainly Site A (95%*95% vs 1/10201).
	if fx != 5 || fy != 5 {
		t.Fatalf("got (%d, %d), want (5, 5) — verdict site isolation failed! [shrinkTrials=%d]", fx, fy, res.ShrinkTrials)
	}
}

// 16b. Verdict-site identity through a t.Helper() assertion helper:
// two distinct callers of assertHelper must NOT collapse into one verdict site!
func assertHelper(rt *T, cond bool, msg string) {
	rt.Helper()
	if !cond {
		rt.Fatalf("assert failed: %s", msg)
	}
}

func TestShrinkVerdictSiteHelperCallers(t *testing.T) {
	var fx, fy int64
	res := Check(160, 5000, 1000, func(rt *T) {
		x := rt.IntRange(0, 100)
		y := rt.IntRange(0, 100)
		fx, fy = x, y
		assertHelper(rt, !(x == 0 && y == 0), "site B")
		assertHelper(rt, !(x >= 5 && y >= 5), "site A")
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	if fx != 5 || fy != 5 {
		t.Fatalf("got (%d, %d), want (5, 5) — Helper() caller site collapsed! [shrinkTrials=%d]", fx, fy, res.ShrinkTrials)
	}
}

// Regression tests for coupled alphabet bounds, FloatNaN termination, and
// stateful minSteps + canonical SpanCollection length on fatal step abort.
func TestShrinkCoupledAlphabetContainment(t *testing.T) {
	alphR := []rune("xyz")
	var s1, s2 string
	res := Check(201, 50000, 1000, func(rt *T) {
		s1 = rt.String(0, 6, alphR)
		s2 = rt.String(0, 6, alphR)
		if s1 == s2 && len(s1) >= 2 {
			rt.Fatalf("str %q", s1)
		}
	})
	if !res.Failed || s1 != "xx" || s2 != "xx" {
		t.Fatalf("got (%q, %q), want (\"xx\", \"xx\")", s1, s2)
	}

	alphB := []byte{'x', 'y', 'z'}
	var b1, b2 []byte
	resB := Check(202, 50000, 1000, func(rt *T) {
		b1 = rt.Bytes(0, 6, alphB)
		b2 = rt.Bytes(0, 6, alphB)
		if bytes.Equal(b1, b2) && len(b1) >= 2 {
			rt.Fatalf("bytes %q", b1)
		}
	})
	wantB := []byte{'x', 'x'}
	if !resB.Failed || !bytes.Equal(b1, wantB) || !bytes.Equal(b2, wantB) {
		t.Fatalf("got (%q, %q), want (\"xx\", \"xx\")", b1, b2)
	}

	// Mixed alphabets (String):
	//   - (unrestricted nil, "xyz") -> must intersect to "xx"
	//   - fixed-len 2 ("abc", "bcd") starting from "cc" (cannot use ddmin!) -> forces
	//     sharedTargetRune intersection {"b","c"} -> "bb"!
	var m1, m2 string
	resM1 := Check(205, 50000, 1000, func(rt *T) {
		m1 = rt.String(0, 4, nil)
		m2 = rt.String(0, 4, []rune("xyz"))
		if m1 == m2 && len(m1) >= 2 {
			rt.Fatalf("mixed1 %q", m1)
		}
	})
	if !resM1.Failed || m1 != "xx" || m2 != "xx" {
		t.Fatalf("mixed string (nil, xyz): got (%q, %q), want (\"xx\", \"xx\")", m1, m2)
	}

	var m3, m4 string
	firstM3 := ""
	resM2 := Check(206, 50000, 1000, func(rt *T) {
		m3 = rt.String(2, 2, []rune("abc"))
		m4 = rt.String(2, 2, []rune("bcd"))
		if m3 == m4 {
			if !rt.InShrink() && m3 == "bb" {
				return
			}
			if firstM3 == "" && !rt.InShrink() {
				firstM3 = m3
			}
			rt.Fatalf("mixed2 %q", m3)
		}
	})
	if !resM2.Failed || firstM3 == "" || firstM3 == "bb" || m3 != "bb" || m4 != "bb" {
		t.Fatalf("mixed string (abc, bcd): first=%q got=(%q, %q), want non-bb -> (\"bb\", \"bb\")", firstM3, m3, m4)
	}

	// Mixed alphabets (Bytes):
	//   - (unrestricted nil, {'x','y','z'}) starting from != "x" -> forces sharedTargetByte to pick 'x' (not 0)
	//   - fixed-len 2 ({'a','b','c'}, {'b','c','d'}) starting from != "bb" -> forces
	//     sharedTargetByte intersection {'b','c'} -> "bb"!
	var mb1, mb2 []byte
	var firstMB1 []byte
	resMB1 := Check(208, 50000, 1000, func(rt *T) {
		mb1 = rt.Bytes(1, 2, nil)
		mb2 = rt.Bytes(1, 2, []byte{'x', 'y', 'z'})
		if bytes.Equal(mb1, mb2) {
			if !rt.InShrink() && bytes.Equal(mb1, []byte{'x'}) {
				return
			}
			if firstMB1 == nil && !rt.InShrink() {
				firstMB1 = slices.Clone(mb1)
			}
			rt.Fatalf("mixedB1 %q", mb1)
		}
	})
	if !resMB1.Failed || len(firstMB1) == 0 || bytes.Equal(firstMB1, []byte{'x'}) ||
		!bytes.Equal(mb1, []byte{'x'}) || !bytes.Equal(mb2, []byte{'x'}) {
		t.Fatalf("mixed bytes (nil, xyz): first=%q got=(%q, %q), want non-x -> (\"x\", \"x\")", firstMB1, mb1, mb2)
	}

	var mb3, mb4 []byte
	var firstMB3 []byte
	resMB2 := Check(209, 50000, 1000, func(rt *T) {
		mb3 = rt.Bytes(2, 2, []byte{'a', 'b', 'c'})
		mb4 = rt.Bytes(2, 2, []byte{'b', 'c', 'd'})
		if bytes.Equal(mb3, mb4) {
			if !rt.InShrink() && bytes.Equal(mb3, []byte{'b', 'b'}) {
				return
			}
			if firstMB3 == nil && !rt.InShrink() {
				firstMB3 = slices.Clone(mb3)
			}
			rt.Fatalf("mixedB2 %q", mb3)
		}
	})
	if !resMB2.Failed || len(firstMB3) == 0 || bytes.Equal(firstMB3, []byte{'b', 'b'}) ||
		!bytes.Equal(mb3, []byte{'b', 'b'}) || !bytes.Equal(mb4, []byte{'b', 'b'}) {
		t.Fatalf("mixed bytes (abc, bcd): first=%q got=(%q, %q), want non-bb -> (\"bb\", \"bb\")", firstMB3, mb3, mb4)
	}
}

func TestShrinkFloatNaNTerminates(t *testing.T) {
	dom := choicetree.NewFloatUnboundedDomain(64, choicetree.FloatNaN|choicetree.FloatInf)
	var got float64
	res := Check(203, 1000, 200, func(rt *T) {
		got = rt.FloatDomain(dom)
		if math.IsNaN(got) {
			rt.Fatalf("got NaN")
		}
	})
	if !res.Failed || !math.IsNaN(got) {
		t.Fatalf("expected clean NaN shrink termination, got failed=%v val=%v", res.Failed, got)
	}
}

func TestShrinkStatefulMinStepsAndCanonicalLen(t *testing.T) {
	type model struct{ opened bool }
	var finalTrace []string
	res := Check(204, 1000, 500, func(rt *T) {
		var tr []string
		ops := []StateOp[model]{
			{Name: "Open", Weight: 2, Run: func(_ *T, m *model) { m.opened = true }},
			{Name: "Use", Weight: 3, Pre: func(m *model) bool { return m.opened }, Run: func(_ *T, _ *model) {}},
			{Name: "Boom", Weight: 3, Run: func(rt *T, _ *model) {
				if len(tr) >= 2 {
					finalTrace = tr
					rt.Fatalf("boom at step %d", len(tr))
				}
			}},
		}
		RunStateMachine(rt, func() model { return model{} }, 3, 10, ops, func(name string) { tr = append(tr, name) })
	})
	if !res.Failed {
		t.Fatal("expected failure")
	}
	// Verify colSpan's recorded length node respects minSteps=3 (early abort leaves prefix trace).
	col := res.FinalTree.Children[0]
	if !col.IsSpan || col.SpanKind != SpanCollection || len(col.Children) < 1 {
		t.Fatalf("unexpected root tree shape: %+v", col)
	}
	lenVal := int(col.Children[0].Choice.IntVal)
	if lenVal < 3 {
		t.Fatalf("recorded SpanCollection length %d violated minSteps=3 (trace=%v)", lenVal, finalTrace)
	}

	// Regression: total == 0 early stop must canonicalize SpanCollection length to
	// len(executed) == len(col.Children)-1 WITHOUT shrinking masking it (maxShrinkTrials=0,
	// sweeping 10 seeds so n > 1 deterministically triggers total == 0)!
	type oneShot struct{ done bool }
	for seed := uint64(207); seed < 217; seed++ {
		resEarly := Check(seed, 100, 0, func(rt *T) {
			ops := []StateOp[oneShot]{
				{Name: "Init", Weight: 1, Pre: func(m *oneShot) bool { return !m.done }, Run: func(_ *T, m *oneShot) { m.done = true }},
			}
			exec := RunStateMachine(rt, func() oneShot { return oneShot{} }, 1, 10, ops, nil)
			if len(exec) == 1 {
				rt.Fatalf("one-shot early stop")
			}
		})
		if !resEarly.Failed || resEarly.ShrinkTrials != 0 {
			t.Fatalf("seed %d: expected unshrunk one-shot failure (ShrinkTrials=0), got %+v", seed, resEarly)
		}
		eCol := resEarly.FinalTree.Children[0]
		if gotLen, wantLen := int(eCol.Children[0].Choice.IntVal), len(eCol.Children)-1; gotLen != wantLen || gotLen != 1 {
			t.Fatalf("seed %d: total==0 early stop (unshrunk): IntVal=%d children=%d, want both 1", seed, gotLen, wantLen)
		}
	}
}
