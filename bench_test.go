package assay

import (
	"runtime"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

func BenchmarkCheckAutoSmall(b *testing.B) {
	intG := Range(-1000, 1000)
	boolG := Bool()
	spy := newSpyTB(b, "BenchAuto")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			_ = intG.Draw(at, "x")
			_ = boolG.Draw(at, "b")
		}, WithChecks(50), WithSeed(1), WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkCheckMustExhaust(b *testing.B) {
	g1 := Range(0, 7)
	g2 := Range(0, 7)
	spy := newSpyTB(b, "BenchExh")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			_ = g1.Draw(at, "a")
			_ = g2.Draw(at, "b")
		}, MustExhaust(100), WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkCheckShrinkCounterexample(b *testing.B) {
	slG := Slice(Range(0, 100), 0, 20)
	spy := newSpyTB(b, "BenchShrink")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		spy.resetForBench()
		st := Check(spy, func(at *T) {
			xs := slG.Draw(at, "xs")
			sum := 0
			for _, v := range xs {
				sum += v
			}
			if len(xs) >= 2 && sum >= 30 {
				at.FailNow()
			}
		}, WithChecks(50), WithSeed(77), WithShrinkTrials(200), WithEnv(nil))
		sink ^= st.ShrinkTrials
	}
	runtime.KeepAlive(sink)
}

func BenchmarkMakeFuzzDecode(b *testing.B) {
	asciiB := ir.ByteRangeAlphabet('a', 'z')
	seed := []byte("benchmark fuzz payload bytes 0123456789")
	b.ReportAllocs()
	b.SetBytes(int64(len(seed)))
	var sink int
	for b.Loop() {
		fd := newFuzzDecoder(seed)
		bs := fd.chooseBytes(2, 16, asciiB)
		iv := fd.chooseInt(-100, 100, 0)
		sink ^= len(bs) ^ int(iv)
	}
	runtime.KeepAlive(sink)
}

func BenchmarkGeneratorsCompositeAuto(b *testing.B) {
	largeBenchPool := make([]int, 1000)
	for i := range largeBenchPool {
		largeBenchPool[i] = i
	}
	strG := String(2, 16, AdversarialUTF8())
	subG := Subslice([]int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, 2, 6)
	permG := Perm([]int{1, 2, 3, 4, 5, 6})
	psG := PermSlice(largeBenchPool, 2, 5)
	mapG := MapOf(Range(0, 63), FloatRange(-100.0, 100.0), 1, 6)
	spy := newSpyTB(b, "BenchGenerators")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			s := strG.Draw(at, "s")
			sub := subG.Draw(at, "sub")
			p := permG.Draw(at, "p")
			ps := psG.Draw(at, "ps")
			m := mapG.Draw(at, "m")
			sink ^= len(s) ^ len(sub) ^ len(p) ^ len(ps) ^ len(m)
		}, WithChecks(25), WithSeed(42), WithSwarm(), WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkDriverRun(b *testing.B) {
	fix := buildKVParityFixture(WithSteps(5, 15))
	prop := fix.drv.Property(newKVParityModel, func(*T) *kvParitySUT {
		return newKVParitySUT()
	})
	spy := newSpyTB(b, "BenchDriverRun")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, prop, WithChecks(25), WithSeed(77), WithSwarm(), WithEnv(nil))
		sink ^= st.Checks ^ len(st.Driver.Executed)
	}
	runtime.KeepAlive(sink)
}

func BenchmarkDriverGenPlan(b *testing.B) {
	fix := buildKVParityFixture(WithSteps(5, 15))
	planG := fix.drv.GenPlan(newKVParityModel)
	spy := newSpyTB(b, "BenchDriverGenPlan")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			p := planG.Draw(at, "plan")
			s := newKVParitySUT()
			p.Run(at, s)
			sink ^= len(s.trace)
		}, WithChecks(25), WithSeed(77), WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkFilterRetryUndoLogSoak(b *testing.B) {
	valGen := Range(0, 63)
	evenGen := Custom(func(at *T) int {
		v := valGen.Draw(at, "v")
		at.Classify("cand-drawn", true)
		at.Target("cand-mag", float64(v))
		return v
	}).Filter(func(v int) bool {
		return v%2 == 0
	})
	uniqGen := UniqueSlice(evenGen, 4, 8)
	spy := newSpyTB(b, "BenchFilterUndoSoak")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			at.Classify("outer-start", true)
			at.Target("outer-score", 1.0)
			xs := uniqGen.Draw(at, "xs")
			sink ^= len(xs)
		}, WithChecks(100), WithSeed(19), WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkDriverVacuityAndStackCacheSoak(b *testing.B) {
	outerFix := buildKVParityFixture(WithSteps(2, 5))
	spy := newSpyTB(b, "BenchDriverVacuitySoak")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			m1 := newKVParityModel()
			s1 := newKVParitySUT()
			outerFix.drv.Run(at, &m1, s1)

			trialFix := buildKVParityFixture(WithSteps(1, 3))
			m2 := newKVParityModel()
			s2 := newKVParitySUT()
			trialFix.drv.Run(at, &m2, s2)
			sink ^= len(s1.trace) ^ len(s2.trace)
		}, WithChecks(100), WithSeed(88), WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkRecursiveWithMaxDepth(b *testing.B) {
	treeGen := Recursive(
		Range(1, 16),
		func(self *Gen[int]) *Gen[int] {
			return Custom(func(at *T) int {
				return self.Draw(at, "l") + self.Draw(at, "r")
			})
		},
		WithMaxDepth(5),
	)
	spy := newSpyTB(b, "BenchRecursiveDepth")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			sink ^= treeGen.Draw(at, "tree")
		}, WithChecks(50), WithSeed(31), WithEnv(nil))
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkMakeFuzzWeightedRecursiveTarget(b *testing.B) {
	treeGen := Recursive(
		Range(1, 32),
		func(self *Gen[int]) *Gen[int] {
			return Custom(func(at *T) int {
				return self.Draw(at, "l") + self.Draw(at, "r")
			})
		},
		WithMaxDepth(5),
	)
	strGen := String(1, 12, RuneRange('a', 'z'))
	seed := []byte("fuzz-recursive-seed-payload-0123456789abcdef")
	spy := newSpyTB(b, "BenchMakeFuzzTarget")
	b.ReportAllocs()
	b.SetBytes(int64(len(seed)))
	var sink int
	prop := func(at *T) {
		n := treeGen.Draw(at, "tree")
		s := strGen.Draw(at, "ident")
		sink ^= n ^ len(s)
	}
	for b.Loop() {
		runMakeFuzzTarget(spy, prop, seed)
	}
	runtime.KeepAlive(sink)
}

type benchASTNode struct {
	Name  string
	Tag   *int
	Attrs map[string]*int
	Left  *benchASTNode
	Right *benchASTNode
}

func buildBenchASTTree(depth, id int) *benchASTNode {
	v := id
	vAttr := id * 3
	n := &benchASTNode{
		Name:  "node",
		Tag:   &v,
		Attrs: map[string]*int{"k0": &vAttr, "k1": nil},
	}
	if depth > 0 {
		n.Left = buildBenchASTTree(depth-1, id*2+1)
		n.Right = buildBenchASTTree(depth-1, id*2+2)
	}
	return n
}

func BenchmarkFormatValueDeepAST(b *testing.B) {
	root := buildBenchASTTree(4, 1)
	sample := FormatValue(root)
	b.ReportAllocs()
	b.SetBytes(int64(len(sample)))
	var sink int
	for b.Loop() {
		out := FormatValue(root)
		sink ^= len(out)
	}
	runtime.KeepAlive(sink)
}

func BenchmarkDriverReplayPassingZeroFormatAlloc(b *testing.B) {
	type replayBenchPair struct {
		Key string
		Val int
	}
	openOp := Op("Open", func(m *int) { *m = 1 }, func(_ *T, s *int) { *s = 1 }).
		Pre(func(m *int) bool { return *m == 0 })
	addFmtOp := OpIn("AddFmt",
		func(*int) *Gen[replayBenchPair] {
			return Just(replayBenchPair{Key: "alpha", Val: 10})
		},
		func(m *int, in replayBenchPair) { *m += in.Val },
		func(_ *T, s *int, in replayBenchPair) { *s += in.Val },
	).Pre(func(m *int) bool { return *m > 0 }).Format(func(in replayBenchPair) string {
		panic("unreachable on passing Replay: lazy Call must not invoke Format")
	})
	addRawOp := OpIn("AddRaw",
		func(*int) *Gen[int] { return Just(5) },
		func(m *int, v int) { *m += v },
		func(_ *T, s *int, v int) { *s += v },
	).Pre(func(m *int) bool { return *m > 0 })
	closeOp := Op("Close", func(m *int) { *m = 0 }, func(_ *T, s *int) { *s = 0 }).
		Pre(func(m *int) bool { return *m > 0 })

	drv := WithInvariant(
		NewDriver([]Operation[int, *int]{openOp, addFmtOp, addRawOp, closeOp}),
		func(m *int) int { return *m },
		func(et *T, s *int, want int) {
			if *s != want {
				et.Fatalf("got %d, want %d", *s, want)
			}
		},
	)
	spy := newSpyTB(b, "BenchDriverReplayZeroFmt")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		m, s := 0, 0
		drv.Replay(spy, &m, &s,
			openOp.Call(),
			addFmtOp.Call(replayBenchPair{Key: "alpha", Val: 10}),
			addRawOp.Call(5),
			closeOp.Call(),
		)
		sink ^= s ^ m
	}
	runtime.KeepAlive(sink)
}

func BenchmarkDriverWithRequireOpsReached(b *testing.B) {
	const opCount = 24
	ops := make([]Operation[int, *int], 0, opCount)
	for i := range opCount {
		w := uint32(1)
		if i == 0 {
			w = 20
		}
		name := "BenchOp" + itoaArm(uint64(i))
		ops = append(ops, Op(name, func(m *int) { *m++ }, func(_ *T, s *int) { *s++ }).Weight(w))
	}
	drv := NewDriver(ops, WithSteps(4, 10), WithRequireOpsReached())
	prop := drv.Property(
		func() int { return 0 },
		func(*T) *int { v := 0; return &v },
	)
	spy := newSpyTB(b, "BenchDriverWithRequireOpsReached")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, prop, WithChecks(40), WithSeed(77), WithEnv(nil))
		sink ^= st.Checks ^ len(st.Driver.Executed)
	}
	runtime.KeepAlive(sink)
}

func BenchmarkBytesAndUTF8Crossover(b *testing.B) {
	const checks = 20
	for _, size := range []struct {
		label string
		bytes int
		runes int
	}{
		{"64B", 64, 16},
		{"512B", 512, 132},
		{"4KiB", 4096, 1050},
	} {
		b.Run("Bytes/"+size.label, func(b *testing.B) {
			gen := Bytes(size.bytes, size.bytes)
			spy := newSpyTB(b, "BenchBytes_"+size.label)
			b.ReportAllocs()
			b.SetBytes(int64(checks * size.bytes))
			var sink int
			for b.Loop() {
				st := Check(spy, func(at *T) {
					buf := gen.Draw(at, "buf")
					sink ^= len(buf) ^ int(buf[0])
				}, WithChecks(checks), WithSeed(13), WithEnv(nil))
				sink ^= st.Checks
			}
			runtime.KeepAlive(sink)
		})
		b.Run("UTF8/"+size.label, func(b *testing.B) {
			gen := String(size.runes, size.runes)
			setupSpy := newSpyTB(b, "BenchUTF8_"+size.label)
			var totalBytes int64
			Check(setupSpy, func(at *T) {
				s := gen.Draw(at, "s")
				totalBytes += int64(len(s))
			}, WithChecks(checks), WithSeed(13), WithEnv(nil))
			spy := newSpyTB(b, "BenchUTF8_"+size.label)
			b.ReportAllocs()
			b.SetBytes(totalBytes)
			var sink int
			for b.Loop() {
				st := Check(spy, func(at *T) {
					s := gen.Draw(at, "s")
					sink ^= len(s) ^ int(s[0])
				}, WithChecks(checks), WithSeed(13), WithEnv(nil))
				sink ^= st.Checks
			}
			runtime.KeepAlive(sink)
		})
	}
}

func BenchmarkCheckTargetedSearch(b *testing.B) {
	xsGen := Slice(Range(-500, 500), 2, 12)
	yGen := Range(0, 1000)
	spy := newSpyTB(b, "BenchTargetedSearch")
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		st := Check(spy, func(at *T) {
			xs := xsGen.Draw(at, "xs")
			y := yGen.Draw(at, "y")
			sum := 0
			for _, v := range xs {
				sum += v
			}
			at.Target("sum", float64(sum))
			at.Target("spread", float64(len(xs)*y))
			sink ^= sum ^ y
		}, WithChecks(60), WithSeed(23), WithEnv(nil))
		sink ^= st.Checks ^ len(st.Targets)
	}
	runtime.KeepAlive(sink)
}

func BenchmarkShrinkWorkloads(b *testing.B) {
	b.Run("Slice64", func(b *testing.B) {
		slG := Slice(Range(0, 1000), 0, 64)
		spy := newSpyTB(b, "BenchShrinkSlice64")
		b.ReportAllocs()
		var sink int
		for b.Loop() {
			spy.resetForBench()
			st := Check(spy, func(at *T) {
				xs := slG.Draw(at, "xs")
				sum := 0
				for _, v := range xs {
					sum += v
				}
				if len(xs) >= 4 && sum >= 200 {
					at.FailNow()
				}
			}, WithChecks(60), WithSeed(77), WithShrinkTrials(250), WithEnv(nil))
			sink ^= st.ShrinkTrials
		}
		runtime.KeepAlive(sink)
	})

	b.Run("RecursiveAST", func(b *testing.B) {
		type shrinkTree struct {
			val   int
			left  *shrinkTree
			right *shrinkTree
		}
		var evalTree func(*shrinkTree) (sum, internals int)
		evalTree = func(n *shrinkTree) (int, int) {
			if n == nil {
				return 0, 0
			}
			if n.left == nil && n.right == nil {
				return n.val, 0
			}
			ls, li := evalTree(n.left)
			rs, ri := evalTree(n.right)
			return ls + rs, 1 + li + ri
		}
		treeGen := Recursive(
			Map(Range(0, 50), func(v int) *shrinkTree { return &shrinkTree{val: v} }),
			func(self *Gen[*shrinkTree]) *Gen[*shrinkTree] {
				return Custom(func(at *T) *shrinkTree {
					return &shrinkTree{
						left:  self.Draw(at, "l"),
						right: self.Draw(at, "r"),
					}
				})
			},
			WithMaxDepth(5),
		)
		spy := newSpyTB(b, "BenchShrinkRecursiveAST")
		b.ReportAllocs()
		var sink int
		for b.Loop() {
			spy.resetForBench()
			st := Check(spy, func(at *T) {
				tr := treeGen.Draw(at, "tree")
				sum, internals := evalTree(tr)
				if internals >= 1 && sum >= 35 {
					at.FailNow()
				}
			}, WithChecks(60), WithSeed(19), WithShrinkTrials(250), WithEnv(nil))
			sink ^= st.ShrinkTrials
		}
		runtime.KeepAlive(sink)
	})

	b.Run("Driver30Steps", func(b *testing.B) {
		fix := buildKVParityFixture(WithSteps(10, 30))
		spy := newSpyTB(b, "BenchShrinkDriver30Steps")
		b.ReportAllocs()
		var sink int
		for b.Loop() {
			spy.resetForBench()
			st := Check(spy, func(at *T) {
				m := newKVParityModel()
				s := newKVParitySUT()
				fix.drv.Run(at, &m, s)
				if len(s.store) >= 2 {
					total := 0
					for _, v := range s.store {
						total += v
					}
					if total >= 25 {
						at.FailNow()
					}
				}
			}, WithChecks(40), WithSeed(29), WithShrinkTrials(250), WithEnv(nil))
			sink ^= st.ShrinkTrials
		}
		runtime.KeepAlive(sink)
	})
}

func BenchmarkCheckAssayReplay(b *testing.B) {
	intG := Range(0, 1000)
	strG := String(2, 12, RuneRange('a', 'z'))
	slG := Slice(Range(-50, 50), 1, 8)
	prop := func(at *T) {
		x := intG.Draw(at, "x")
		s := strG.Draw(at, "s")
		xs := slG.Draw(at, "xs")
		if x >= 40 && len(s) >= 2 && len(xs) >= 1 {
			at.FailNow()
		}
	}
	const benchName = "BenchCheckAssayReplay"
	setupSpy := newSpyTB(b, benchName)
	Check(setupSpy, prop, WithChecks(50), WithSeed(7), WithShrinkTrials(100), WithEnv(nil))
	replayTok, ok := extractReplayToken(setupSpy.joinedErrors())
	if !ok {
		b.Fatalf("failed to capture setup replay token from %q", setupSpy.joinedErrors())
	}
	replayEnv := mapEnv(map[string]string{"ASSAY_REPLAY": replayTok})
	spy := newSpyTB(b, benchName)
	b.ReportAllocs()
	var sink int
	for b.Loop() {
		spy.resetForBench()
		st := Check(spy, prop, replayEnv)
		sink ^= st.Checks
	}
	runtime.KeepAlive(sink)
}

func BenchmarkCollectionCombinatorsScaling(b *testing.B) {
	pool32 := make([]int, 32)
	for i := range pool32 {
		pool32[i] = i
	}
	pool128 := make([]int, 128)
	for i := range pool128 {
		pool128[i] = i
	}
	pool256 := make([]int, 256)
	for i := range pool256 {
		pool256[i] = i
	}

	b.Run("Perm", func(b *testing.B) {
		gen := Perm(pool32)
		spy := newSpyTB(b, "BenchColPerm")
		b.ReportAllocs()
		var sink int
		for b.Loop() {
			st := Check(spy, func(at *T) {
				xs := gen.Draw(at, "p")
				sink ^= len(xs) ^ xs[0]
			}, WithChecks(25), WithSeed(11), WithEnv(nil))
			sink ^= st.Checks
		}
		runtime.KeepAlive(sink)
	})

	b.Run("PermSlice", func(b *testing.B) {
		gen := PermSlice(pool256, 8, 24)
		spy := newSpyTB(b, "BenchColPermSlice")
		b.ReportAllocs()
		var sink int
		for b.Loop() {
			st := Check(spy, func(at *T) {
				xs := gen.Draw(at, "ps")
				sink ^= len(xs) ^ xs[0]
			}, WithChecks(25), WithSeed(11), WithEnv(nil))
			sink ^= st.Checks
		}
		runtime.KeepAlive(sink)
	})

	b.Run("Subslice", func(b *testing.B) {
		gen := Subslice(pool128, 8, 32)
		spy := newSpyTB(b, "BenchColSubslice")
		b.ReportAllocs()
		var sink int
		for b.Loop() {
			st := Check(spy, func(at *T) {
				xs := gen.Draw(at, "sub")
				sink ^= len(xs) ^ xs[0]
			}, WithChecks(25), WithSeed(11), WithEnv(nil))
			sink ^= st.Checks
		}
		runtime.KeepAlive(sink)
	})

	b.Run("UniqueSlice", func(b *testing.B) {
		gen := UniqueSlice(Range(0, 255), 16, 32)
		spy := newSpyTB(b, "BenchColUniqueSlice")
		b.ReportAllocs()
		var sink int
		for b.Loop() {
			st := Check(spy, func(at *T) {
				xs := gen.Draw(at, "uniq")
				sink ^= len(xs) ^ xs[0]
			}, WithChecks(25), WithSeed(11), WithEnv(nil))
			sink ^= st.Checks
		}
		runtime.KeepAlive(sink)
	})
}

type benchNestedGoStringer struct {
	Label string
	Child any
}

func (n *benchNestedGoStringer) GoString() string {
	return "benchGS(" + FormatValue(n.Label) + ", " + FormatValue(n.Child) + ")"
}

func BenchmarkFormatValue(b *testing.B) {
	b.Run("DeepAST", BenchmarkFormatValueDeepAST)

	b.Run("WideMap", func(b *testing.B) {
		wide := make(map[string]int, 64)
		for i := range 64 {
			wide["key_"+itoaArm(uint64(i))] = i * 7
		}
		sample := FormatValue(wide)
		b.ReportAllocs()
		b.SetBytes(int64(len(sample)))
		var sink int
		for b.Loop() {
			sink ^= len(FormatValue(wide))
		}
		runtime.KeepAlive(sink)
	})

	b.Run("NestedGoStringer", func(b *testing.B) {
		leaf := &benchNestedGoStringer{Label: "leaf", Child: []int{1, 2, 3}}
		mid := &benchNestedGoStringer{Label: "mid", Child: leaf}
		root := &benchNestedGoStringer{Label: "root", Child: mid}
		sample := FormatValue(root)
		b.ReportAllocs()
		b.SetBytes(int64(len(sample)))
		var sink int
		for b.Loop() {
			sink ^= len(FormatValue(root))
		}
		runtime.KeepAlive(sink)
	})

	b.Run("LargePayloadTruncation", func(b *testing.B) {
		huge := make([]string, 1500)
		for i := range huge {
			huge[i] = "truncation_bench_segment_0123456789abcdef"
		}
		sample := FormatValue(huge)
		b.ReportAllocs()
		b.SetBytes(int64(len(sample)))
		var sink int
		for b.Loop() {
			sink ^= len(FormatValue(huge))
		}
		runtime.KeepAlive(sink)
	})
}

func BenchmarkMakeFuzzEndToEnd(b *testing.B) {
	for _, tc := range []struct {
		name string
		size int
	}{
		{"32B", 32},
		{"512B", 512},
		{"4KiB", 4096},
	} {
		b.Run(tc.name, func(b *testing.B) {
			half := max(4, tc.size/2)
			bytesGen := Bytes(half, tc.size-tc.size/4)
			strGen := String(2, max(8, tc.size/16))
			intsGen := Slice(Range(-1000, 1000), 1, max(4, tc.size/64))
			var sink int
			prop := func(at *T) {
				raw := bytesGen.Draw(at, "raw")
				s := strGen.Draw(at, "str")
				xs := intsGen.Draw(at, "xs")
				sink ^= len(raw) ^ len(s) ^ len(xs)
			}
			seed := make([]byte, tc.size)
			for i := range seed {
				seed[i] = byte(i*37 + 13)
			}
			spy := newSpyTB(b, "BenchMakeFuzz_"+tc.name)
			b.ReportAllocs()
			b.SetBytes(int64(len(seed)))
			for b.Loop() {
				runMakeFuzzTarget(spy, prop, seed)
			}
			runtime.KeepAlive(sink)
		})
	}
}
