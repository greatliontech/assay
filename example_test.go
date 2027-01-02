package assay_test

import (
	"context"
	"fmt"
	"io"
	"os"
	"runtime"
	"slices"
	"sync"

	"github.com/greatliontech/assay"
)

type exampleDiscardWriter struct{}

func (exampleDiscardWriter) Write(p []byte) (int, error) {
	return len(p), nil
}

type exampleTB struct {
	name     string
	mu       sync.Mutex
	failed   bool
	messages []string
	tempDirs []string
	cleanups []func()
}

func newExampleTB(name string) *exampleTB {
	return &exampleTB{name: name}
}

func (e *exampleTB) Helper() {}

func (e *exampleTB) Name() string {
	return e.name
}

func (e *exampleTB) Context() context.Context {
	return context.Background()
}

func (e *exampleTB) TempDir() string {
	dir, err := os.MkdirTemp("", "assay-example-*")
	if err != nil {
		panic(err)
	}
	e.mu.Lock()
	e.tempDirs = append(e.tempDirs, dir)
	e.mu.Unlock()
	return dir
}

func (e *exampleTB) Cleanup(fn func()) {
	if fn == nil {
		panic("nil cleanup")
	}
	e.mu.Lock()
	e.cleanups = append(e.cleanups, fn)
	e.mu.Unlock()
}

func (e *exampleTB) Output() io.Writer {
	return exampleDiscardWriter{}
}

func (e *exampleTB) Log(args ...any) {
	_ = args
}

func (e *exampleTB) Logf(format string, args ...any) {
	_, _ = format, args
}

func (e *exampleTB) Error(args ...any) {
	e.mu.Lock()
	e.failed = true
	e.messages = append(e.messages, fmt.Sprint(args...))
	e.mu.Unlock()
}

func (e *exampleTB) Errorf(format string, args ...any) {
	e.mu.Lock()
	e.failed = true
	e.messages = append(e.messages, fmt.Sprintf(format, args...))
	e.mu.Unlock()
}

func (e *exampleTB) Fail() {
	e.mu.Lock()
	e.failed = true
	e.mu.Unlock()
}

func (e *exampleTB) Failed() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.failed
}

func (e *exampleTB) Fatal(args ...any) {
	e.Error(args...)
	runtime.Goexit()
}

func (e *exampleTB) Fatalf(format string, args ...any) {
	e.Errorf(format, args...)
	runtime.Goexit()
}

func (e *exampleTB) FailNow() {
	e.Fail()
	runtime.Goexit()
}

func (e *exampleTB) close() {
	for {
		e.mu.Lock()
		n := len(e.cleanups)
		if n == 0 {
			dirs := slices.Clone(e.tempDirs)
			e.tempDirs = nil
			e.mu.Unlock()
			for _, dir := range dirs {
				_ = os.RemoveAll(dir)
			}
			return
		}
		fn := e.cleanups[n-1]
		e.cleanups[n-1] = nil
		e.cleanups = e.cleanups[:n-1]
		e.mu.Unlock()
		fn()
	}
}

func ExampleCheck() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleCheck")
	defer tb.close()

	stats := assay.Check(tb, func(at *assay.T) {
		xs := assay.Slice(assay.Range(-100, 100), 0, 16).Draw(at, "xs")
		at.Classify("empty", len(xs) == 0)

		got := slices.Clone(xs)
		slices.Reverse(got)
		slices.Reverse(got)
		if !slices.Equal(got, xs) {
			at.Fatalf("double reverse changed %v to %v", xs, got)
		}
	}, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil), assay.RequireReached("empty"))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks, "reached empty:", stats.Labels["empty"] > 0)
	// Output:
	// failed: false checks: 50 reached empty: true
}

func ExampleMustExhaust() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleMustExhaust")
	defer tb.close()

	seen := 0
	stats := assay.Check(tb, func(at *assay.T) {
		a := assay.Bool().Draw(at, "a")
		b := assay.Range(0, 2).Draw(at, "b")
		if b < 0 || b > 2 {
			at.Fatalf("out of range: a=%v b=%d", a, b)
		}
		seen++
	}, assay.MustExhaust(10), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "exhausted:", stats.Exhausted, "checks:", stats.Checks, "seen:", seen)
	// Output:
	// failed: false exhausted: true checks: 6 seen: 6
}

func ExampleOneOf() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleOneOf")
	defer tb.close()

	treeGen := assay.Recursive(
		assay.Just(1),
		func(self *assay.Gen[int]) *assay.Gen[int] {
			return assay.OneOf(
				assay.Map(self, func(v int) int { return v }),
				assay.Custom(func(at *assay.T) int {
					return self.Draw(at, "left") + self.Draw(at, "right")
				}),
			)
		},
	)

	stats := assay.Check(tb, func(at *assay.T) {
		leaves := treeGen.Draw(at, "tree")
		if leaves < 1 {
			at.Fatalf("invalid leaf count %d", leaves)
		}
	}, assay.WithChecks(25), assay.WithSeed(7), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 25
}

func ExampleWithWeights() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleWithWeights")
	defer tb.close()

	type intTree struct {
		leaf  int
		left  *intTree
		right *intTree
	}
	treeGen := assay.Recursive(
		assay.Map(assay.Range(1, 100), func(v int) *intTree {
			return &intTree{leaf: v}
		}),
		func(self *assay.Gen[*intTree]) *assay.Gen[*intTree] {
			return assay.Custom(func(at *assay.T) *intTree {
				return &intTree{
					left:  self.Draw(at, "left"),
					right: self.Draw(at, "right"),
				}
			})
		},
		assay.WithWeights(1, 3),
		assay.WithMaxDepth(4),
	)

	containers := 0
	stats := assay.Check(tb, func(at *assay.T) {
		root := treeGen.Draw(at, "tree")
		if root == nil {
			at.Fatal("nil tree")
		}
		if root.left != nil {
			containers++
		}
	}, assay.WithChecks(40), assay.WithSeed(5), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks, "containers > 20:", containers > 20)
	// Output:
	// failed: false checks: 40 containers > 20: true
}

func ExampleWeightedAlt_Pinned() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleWeightedAlt_Pinned")
	defer tb.close()

	tag := func(kind string) *assay.Gen[string] {
		return assay.Map(assay.Range(1, 999), func(int) string { return kind })
	}
	opGen := assay.Weighted(
		assay.Alt(2, tag("commit")).Pinned(),
		assay.Alt(2, tag("insert")),
		assay.Alt(2, tag("update")),
		assay.Alt(2, tag("delete")),
	)

	stats := assay.Check(tb, func(at *assay.T) {
		batch := assay.Slice(opGen, 24, 24).Draw(at, "batch")
		at.Classify("committed", slices.Contains(batch, "commit"))
		at.Classify("omitted_delete", !slices.Contains(batch, "delete"))
	}, assay.WithChecks(40), assay.WithSeed(3), assay.WithSwarm(), assay.WithEnv(nil),
		assay.RequireReached("committed", "omitted_delete"))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks, "committed >= 35:", stats.Labels["committed"] >= 35)
	// Output:
	// failed: false checks: 40 committed >= 35: true
}

func ExampleFraction_Index() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleFraction_Index")
	defer tb.close()

	small := []string{"alpha", "beta"}
	large := []string{"alpha", "beta", "gamma", "delta"}

	stats := assay.Check(tb, func(at *assay.T) {
		f := assay.Frac().Draw(at, "f")
		iSmall := f.Index(len(small))
		iLarge := f.Index(len(large))
		if iSmall > iLarge {
			at.Fatalf("non-monotonic index projection: %d > %d", iSmall, iLarge)
		}
	}, assay.WithChecks(20), assay.WithSeed(1), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks, "zero:", assay.Fraction(0).Index(len(large)))
	// Output:
	// failed: false checks: 20 zero: 0
}

func ExamplePermSlice() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExamplePermSlice")
	defer tb.close()

	seen := make(map[string]bool)
	gen := assay.PermSlice([]string{"a", "b", "c"}, 2, 2)
	stats := assay.Check(tb, func(at *assay.T) {
		pair := gen.Draw(at, "pair")
		if len(pair) != 2 || pair[0] == pair[1] {
			at.Fatalf("expected 2 distinct elements, got %v", pair)
		}
		seen[pair[0]+pair[1]] = true
	}, assay.MustExhaust(10), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "exhausted:", stats.Exhausted, "checks:", stats.Checks, "distinct:", len(seen))
	// Output:
	// failed: false exhausted: true checks: 6 distinct: 6
}

type stackSUT struct {
	items []int
}

func buildStackDriver() (*assay.Driver[[]int, *stackSUT], *assay.InputOp[[]int, *stackSUT, int], *assay.UnitOp[[]int, *stackSUT]) {
	pushOp := assay.OpIn(
		"Push",
		func(*[]int) *assay.Gen[int] { return assay.Range(1, 9) },
		func(m *[]int, v int) { *m = append(*m, v) },
		func(_ *assay.T, s *stackSUT, v int) { s.items = append(s.items, v) },
	)
	popOp := assay.OpOut(
		"Pop",
		func(m *[]int) int {
			top := (*m)[len(*m)-1]
			*m = (*m)[:len(*m)-1]
			return top
		},
		func(at *assay.T, s *stackSUT, want int) {
			got := s.items[len(s.items)-1]
			s.items = s.items[:len(s.items)-1]
			if got != want {
				at.Fatalf("Pop() = %d, want %d", got, want)
			}
		},
	).Pre(func(m *[]int) bool { return len(*m) > 0 })

	drv := assay.NewDriver(
		[]assay.Operation[[]int, *stackSUT]{pushOp, popOp},
		assay.WithSteps(1, 10),
		assay.WithRequireOpsReached(),
	)
	drv = assay.WithInvariant(drv,
		func(m *[]int) int { return len(*m) },
		func(at *assay.T, s *stackSUT, wantLen int) {
			if len(s.items) != wantLen {
				at.Fatalf("len = %d, want %d", len(s.items), wantLen)
			}
		},
	)
	return drv, pushOp, popOp
}

func ExampleNewDriver() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleNewDriver")
	defer tb.close()

	drv, pushOp, popOp := buildStackDriver()
	prop := drv.Property(
		func() []int { return nil },
		func(*assay.T) *stackSUT { return &stackSUT{} },
	)
	stats := assay.Check(tb, prop, assay.WithChecks(30), assay.WithSeed(1), assay.WithEnv(nil))

	var m []int
	sut := &stackSUT{}
	drv.Replay(tb, &m, sut, pushOp.Call(4), pushOp.Call(7), popOp.Call())

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks, "after replay:", sut.items)
	// Output:
	// failed: false checks: 30 after replay: [4]
}

func ExampleDriver_GenPlan() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleDriver_GenPlan")
	defer tb.close()

	drv, _, _ := buildStackDriver()
	planGen := drv.GenPlan(func() []int { return nil })

	stats := assay.Check(tb, func(at *assay.T) {
		plan := planGen.Draw(at, "plan")
		sut := &stackSUT{}
		plan.Run(at, sut)
	}, assay.WithChecks(20), assay.WithSeed(3), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 20
}

type exampleNode struct {
	Name  string
	Value *int
	Next  *exampleNode
}

func ExampleFormatValue() {
	v := 7
	n := &exampleNode{Name: "head", Value: &v}
	fmt.Println(assay.FormatValue(n))

	n.Next = n
	fmt.Println(assay.FormatValue(n))
	// Output:
	// &assay_test.exampleNode{Name: "head", Value: &[]int{7}[0], Next: (*assay_test.exampleNode)(nil)}
	// &assay_test.exampleNode{Name: "head", Value: &[]int{7}[0], Next: <cycle>}
}

type exampleTempFixtureTB interface {
	Helper()
	TempDir() string
	Fatalf(string, ...any)
}

func makeExampleTempFixture(tb exampleTempFixtureTB, name string) string {
	tb.Helper()
	dir := tb.TempDir()
	if dir == "" || name == "" {
		tb.Fatalf("invalid fixture %q in %q", name, dir)
	}
	return dir
}

func ExampleT_TestingTB() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleT_TestingTB")
	defer tb.close()

	distinct := true
	seen := make(map[string]bool)
	stats := assay.Check(tb, func(at *assay.T) {
		name := assay.String(1, 8, assay.ASCII()).Draw(at, "name")
		dir := makeExampleTempFixture(at.TestingTB(), name)
		if seen[dir] {
			distinct = false
		}
		seen[dir] = true
	}, assay.WithChecks(3), assay.WithSeed(1), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks, "distinct:", distinct)
	// Output:
	// failed: false checks: 3 distinct: true
}
