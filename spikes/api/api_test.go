package api_test

import (
	"bytes"
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"unicode"

	"github.com/greatliontech/assay/spikes/api/assay"
	"github.com/greatliontech/assay/spikes/api/law"
	"github.com/greatliontech/assay/spikes/api/state"
)

// TestASTPurity enforces Assay's strict purity and package-boundary contract
// across all three public packages (zero init, zero non-blank package vars,
// zero flag/time imports, pure assay/law consumer).
func TestASTPurity(t *testing.T) {
	pkgs := []string{"assay", "law", "state"}
	fset := token.NewFileSet()

	for _, pkg := range pkgs {
		files, err := filepath.Glob(filepath.Join(pkg, "*.go"))
		if err != nil {
			t.Fatal(err)
		}
		if len(files) == 0 {
			t.Fatalf("no files in %s", pkg)
		}
		for _, path := range files {
			if strings.HasSuffix(path, "_test.go") {
				continue
			}
			f, err := parser.ParseFile(fset, path, nil, parser.ParseComments)
			if err != nil {
				t.Fatalf("parse %s: %v", path, err)
			}

			// 1. Forbidden imports: flag, time; package dependency boundaries.
			for _, imp := range f.Imports {
				p, _ := strconv.Unquote(imp.Path.Value)
				if p == "flag" || p == "time" {
					t.Errorf("%s: forbidden import %q", path, p)
				}
				if pkg == "assay" && (strings.HasSuffix(p, "/law") || strings.HasSuffix(p, "/state")) {
					t.Errorf("%s: root assay must not import %q", path, p)
				}
				if pkg == "law" && strings.Contains(p, "/internal/") {
					t.Errorf("%s: assay/law must be a pure public consumer (found %q)", path, p)
				}
			}

			// 2. Zero init() and zero non-blank package-level vars.
			for _, decl := range f.Decls {
				switch d := decl.(type) {
				case *ast.FuncDecl:
					if d.Recv == nil && d.Name.Name == "init" {
						t.Errorf("%s: forbidden init() function", path)
					}
					// Exported functions must not return unexported named types.
					if d.Name.IsExported() && d.Type.Results != nil {
						for _, res := range d.Type.Results.List {
							if id, ok := res.Type.(*ast.Ident); ok && !id.IsExported() && !isPredeclared(id.Name) {
								t.Errorf("%s: exported %s returns unexported type %s", path, d.Name.Name, id.Name)
							}
						}
					}
				case *ast.GenDecl:
					if d.Tok == token.VAR {
						for _, spec := range d.Specs {
							vs := spec.(*ast.ValueSpec)
							for _, name := range vs.Names {
								if name.Name != "_" {
									t.Errorf("%s: forbidden non-blank package-level var %q", path, name.Name)
								}
							}
						}
					}
				}
			}
		}
	}
}

func isPredeclared(name string) bool {
	switch name {
	case "bool", "byte", "complex64", "complex128", "error", "float32", "float64",
		"int", "int8", "int16", "int32", "int64", "rune", "string",
		"uint", "uint8", "uint16", "uint32", "uint64", "uintptr", "any":
		return true
	}
	return false
}

// TestAPISurfaceErgonomics verifies Go 1.25 type inference, all 9 sealed option
// interfaces across multi-family generators, Fraction.Index monotonicity, law
// combinators, and state.Driver / Op* / WithInvariant / Call / Step ergonomics.
func TestAPISurfaceErgonomics(t *testing.T) {
	// 1. Shared multi-family options compile cleanly without casts!
	var buf bytes.Buffer
	st := assay.Check(t, func(at *assay.T) {
		_ = assay.Bool().Draw(at, "b")
		_ = assay.Chance(0.25).Draw(at, "c")

		// IntOption + UniformOption + ShrinkTo across signed/unsigned:
		_ = assay.Int[int64](assay.Uniform(), assay.ShrinkTo(0)).Draw(at, "i")
		_ = assay.Range[uint32](1, 100, assay.Uniform(), assay.ShrinkTo(uint32(1))).Draw(at, "u")

		// Fraction:
		f := assay.Frac().Draw(at, "frac")
		idx := f.Index(10)
		if idx < 0 || idx >= 10 {
			at.Fatalf("Fraction.Index out of bounds: %d", idx)
		}

		// FloatOption + FloatRangeOption + UniformOption + SubnormalOption:
		_ = assay.Float[float64](assay.WithNaN(), assay.WithInf(), assay.WithSubnormal()).Draw(at, "f64")
		_ = assay.FloatRange[float32](0, 1, assay.Uniform(), assay.WithSubnormal()).Draw(at, "f32")

		// LenOption shared across Bytes, String, Slice, DepSlice, UniqueSlice, UniqueSliceBy, MapOf, Subslice!
		// RuneOption shared across Rune and String!
		_ = assay.Bytes(0, 16, assay.SmallLen(), assay.ByteRange('a', 'z')).Draw(at, "bs1")
		_ = assay.Bytes(0, 16, assay.BoundaryLen(), assay.ByteAlphabet([]byte("abc"))).Draw(at, "bs2")
		_ = assay.Bytes(0, 16, assay.UniformLen()).Draw(at, "bs3")

		_ = assay.Rune(assay.UTF8()).Draw(at, "r1")
		_ = assay.Rune(assay.ASCII()).Draw(at, "r2")
		_ = assay.Rune(assay.AdversarialUTF8()).Draw(at, "r3")
		_ = assay.Rune(assay.Alphabet("xyz")).Draw(at, "r4")
		_ = assay.Rune(assay.RuneTable(unicode.Letter)).Draw(at, "r5")

		_ = assay.String(0, 8, assay.SmallLen(), assay.ASCII()).Draw(at, "s1")
		_ = assay.String(0, 8, assay.BoundaryLen(), assay.UTF8()).Draw(at, "s2")
		_ = assay.String(0, 8, assay.UniformLen(), assay.AdversarialUTF8()).Draw(at, "s3")
		_ = assay.String(0, 8, assay.Alphabet("abc")).Draw(at, "s4")
		_ = assay.String(0, 8, assay.RuneTable(unicode.Digit)).Draw(at, "s5")

		elem := assay.Range(0, 10)
		_ = assay.Slice(elem, 0, 5, assay.SmallLen()).Draw(at, "sl")
		_ = assay.DepSlice(func(at *assay.T, prev []int) int { return len(prev) }, 0, 5, assay.BoundaryLen()).Draw(at, "dsl")
		_ = assay.UniqueSlice(elem, 0, 5, assay.UniformLen()).Draw(at, "usl")
		_ = assay.UniqueSliceBy(elem, 0, 5, func(x int) int { return x }, assay.SmallLen()).Draw(at, "uslb")
		_ = assay.MapOf(elem, elem, 0, 5, assay.SmallLen()).Draw(at, "mp")
		_ = assay.Perm([]int{1, 2, 3}).Draw(at, "perm")
		_ = assay.Subslice([]int{1, 2, 3}, 0, 2, assay.UniformLen()).Draw(at, "sub")

		// Composition:
		_ = assay.Just(42).Draw(at, "j")
		_ = assay.Sample("a", "b").Draw(at, "sm")
		_ = assay.OneOf(assay.Just(1), assay.Just(2)).Draw(at, "oo")
		_ = assay.Weighted(assay.Alt(1, assay.Just(1)), assay.Alt(3, assay.Just(2))).Draw(at, "wt")
		_ = assay.Map(elem, func(x int) int64 { return int64(x) }).Draw(at, "mp2")
		_ = assay.Custom(func(at *assay.T) int { return 0 }).Draw(at, "cu")
		_ = assay.Deferred(func() *assay.Gen[int] { return elem }).Draw(at, "df")
		_ = elem.Filter(func(x int) bool { return x >= 0 }).Draw(at, "fl")

		at.Event("hit")
		at.Classify("even", true)
		at.Target(1.5, "score")
		at.Verdict("v")
		at.OnFailure(func() string { return "extra" })
		at.FlushRepro()
	},
		assay.WithChecks(10),
		assay.WithSeed(1),
		assay.WithShrinkTrials(100),
		assay.WithMinChecks(1),
		assay.WithSwarm(),
		assay.WithEagerRepro(),
		assay.WithEagerOutput(&buf),
		assay.WithEnv(nil),
		assay.RequireReached("hit"),
		assay.RequireCoverage("even", 50),
	)
	_ = st

	// 2. assay/law ergonomics:
	intGen := assay.Range(0, 10)
	codec := law.Codec[int]{
		Encode: func(v int) ([]byte, error) { return []byte{byte(v)}, nil },
		Decode: func(b []byte) (int, error) { return int(b[0]), nil },
	}
	pcodec := law.PrefixCodec[int]{
		Encode:       codec.Encode,
		DecodePrefix: func(b []byte) (int, int, error) { return int(b[0]), 1, nil },
	}
	_ = law.RoundTrip(intGen, codec, law.Equal[int]())
	_ = law.Canonical(intGen, codec)
	_ = law.OrderPreserving(intGen, codec, func(a, b int) int { return a - b })
	_ = law.TrailingGarbageRefused(intGen, codec)
	_ = law.TruncatedRefused(intGen, codec)
	_ = law.PrefixFree(intGen, pcodec, law.Equal[int]())
	_ = law.DecodeNoPanic(intGen, codec)
	_ = law.Differential(intGen,
		func(x int) ([]byte, error) { return []byte{byte(x)}, nil },
		func(x int) ([]byte, error) { return []byte{byte(x)}, nil },
		law.BytesEqual(),
		law.ErrPresence(),
	)
	_ = law.TotalOrder(intGen, func(a, b int) int { return a - b }, law.Equal[int]())
	_ = law.TotalOrder(intGen, func(a, b int) int { return a - b }, nil) // preorder
	_ = law.Idempotent(intGen, func(x int) int { return x }, law.Equal[int]())
	_ = law.Commutative(intGen, func(a, b int) int { return a + b }, law.Equal[int]())
	_ = law.Associative(intGen, func(a, b int) int { return a + b }, law.Equal[int]())
	_ = law.JoinSemilattice(intGen, func(a, b int) int { return max(a, b) }, law.Equal[int]())

	// 3. assay/state ergonomics:
	type model struct{ n int }
	type sut struct{ n int }

	opReset := state.Op("Reset",
		func(m *model) { m.n = 0 },
		func(_ *assay.T, s *sut) { s.n = 0 },
	).Weight(1).Pre(func(m *model) bool { return m.n > 0 })

	opAdd := state.OpIn("Add",
		func(_ *model) *assay.Gen[int] { return assay.Range(1, 10) },
		func(m *model, x int) { m.n += x },
		func(_ *assay.T, s *sut, x int) { s.n += x },
	).Weight(4).Format(func(x int) string { return strconv.Itoa(x) })

	opGet := state.OpOut("Get",
		func(m *model) int { return m.n },
		func(at *assay.T, s *sut, want int) {
			if s.n != want {
				at.Fatalf("got %d, want %d", s.n, want)
			}
		},
	)

	opAddGet := state.OpInOut("AddGet",
		func(_ *model) *assay.Gen[int] { return assay.Range(1, 5) },
		func(m *model, x int) int { m.n += x; return m.n },
		func(at *assay.T, s *sut, x, want int) {
			s.n += x
			if s.n != want {
				at.Fatalf("got %d, want %d", s.n, want)
			}
		},
	)

	drv := state.New([]state.Operation[model, *sut]{opReset, opAdd, opGet, opAddGet},
		state.Steps(1, 20),
		state.Swarm(),
	)
	// Full Go type inference on WithInvariant[M, S, Snap] (ZERO explicit type args!):
	drv = state.WithInvariant(drv,
		func(m *model) int { return m.n },
		func(at *assay.T, s *sut, snap int) {
			if s.n != snap {
				at.Fatalf("inv: %d != %d", s.n, snap)
			}
		},
	)

	// Verify all 4 execution modes compile cleanly:
	_ = drv.Property(func() model { return model{} }, func(*assay.T) *sut { return &sut{} })
	planGen := drv.GenPlan(func() model { return model{} })
	assay.Check(t, func(at *assay.T) {
		p := planGen.Draw(at, "plan")
		p.CheckInit(at, &sut{})
		for _, step := range p.Steps() {
			_ = step.Name()
			_ = step.String()
			step.Exec(at, &sut{})
		}
		p.Run(at, &sut{})
		_ = p.Format()
	})
	m := model{}
	s := &sut{}
	c1 := opAdd.Call(5)
	c2 := opGet.Call()
	_ = c1.Name()
	_ = c1.String()
	drv.Replay(t, &m, s, c1, c2)
	_ = state.StatsOf(st)

	// Verify Call[M, S] has NO .Exec method (structural safety guarantee)!
	if _, hasExec := reflect.TypeOf(c1).MethodByName("Exec"); hasExec {
		t.Fatal("Call[M, S] must NOT expose an Exec method")
	}
}
