// Package assay spikes the complete Go 1.25 public API surface of the root
// github.com/greatliontech/assay package (compile-only + purity proof).
package assay

import (
	"context"
	"io"
	"math/bits"
	"testing"
	"unicode"
)

// TB is the minimal testing contract satisfied natively by *testing.T,
// *testing.B, *testing.F, and *assay.T.
type TB interface {
	Helper()
	Name() string
	Context() context.Context
	TempDir() string
	Cleanup(func())
	Output() io.Writer
	Log(args ...any)
	Logf(format string, args ...any)
	Error(args ...any)
	Errorf(format string, args ...any)
	Fatal(args ...any)
	Fatalf(format string, args ...any)
	Fail()
	FailNow()
	Failed() bool
}

// Compile-time assertions (blank identifier only — zero non-blank package vars).
var (
	_ TB = (*testing.T)(nil)
	_ TB = (*testing.B)(nil)
	_ TB = (*testing.F)(nil)
	_ TB = (*T)(nil)
)

// T is the property trial context passed to prop functions. It deliberately
// does NOT embed testing.TB and omits Skip/Skipf/SkipNow/Setenv/Chdir/Parallel.
type T struct {
	tb TB
}

func (t *T) Helper()                      { t.tb.Helper() }
func (t *T) Name() string                 { return t.tb.Name() }
func (t *T) Context() context.Context     { return t.tb.Context() }
func (t *T) TempDir() string              { return t.tb.TempDir() }
func (t *T) Cleanup(fn func())            { t.tb.Cleanup(fn) }
func (t *T) Output() io.Writer            { return t.tb.Output() }
func (t *T) Log(args ...any)              { t.tb.Log(args...) }
func (t *T) Logf(f string, args ...any)   { t.tb.Logf(f, args...) }
func (t *T) Error(args ...any)            { t.tb.Error(args...) }
func (t *T) Errorf(f string, args ...any) { t.tb.Errorf(f, args...) }
func (t *T) Fatal(args ...any)            { t.tb.Fatal(args...) }
func (t *T) Fatalf(f string, args ...any) { t.tb.Fatalf(f, args...) }
func (t *T) Fail()                        { t.tb.Fail() }
func (t *T) FailNow()                     { t.tb.FailNow() }
func (t *T) Failed() bool                 { return t.tb.Failed() }

func (t *T) Verdict(_ string)           {}
func (t *T) Discard(_ string)           {}
func (t *T) Classify(_ string, _ bool)  {}
func (t *T) Event(_ string)             {}
func (t *T) Target(_ float64, _ string) {}
func (t *T) OnFailure(_ func() string)  {}
func (t *T) FlushRepro()                {}

// Stats reports the outcome of a Check run.
type Stats struct {
	Checks       int
	Discards     int
	Exhausted    bool
	Seed         uint64
	ShrinkTrials int
	Labels       map[string]int
	Targets      map[string]float64
	extra        any // opaque attachment for assay/state.StatsOf via internal seam
}

// Option configures a Check or AssertShrinks invocation.
type Option interface {
	applyCheck(*checkConfig)
}

type checkConfig struct{}

type checkOptionFunc func(*checkConfig)

func (f checkOptionFunc) applyCheck(c *checkConfig) { f(c) }

func WithChecks(_ int) Option                      { return checkOptionFunc(func(*checkConfig) {}) }
func WithSeed(_ uint64) Option                     { return checkOptionFunc(func(*checkConfig) {}) }
func WithShrinkTrials(_ int) Option                { return checkOptionFunc(func(*checkConfig) {}) }
func WithMinChecks(_ int) Option                   { return checkOptionFunc(func(*checkConfig) {}) }
func MustExhaust(_ int) Option                     { return checkOptionFunc(func(*checkConfig) {}) }
func WithSwarm() Option                            { return checkOptionFunc(func(*checkConfig) {}) }
func WithEagerRepro() Option                       { return checkOptionFunc(func(*checkConfig) {}) }
func WithEagerOutput(_ io.Writer) Option           { return checkOptionFunc(func(*checkConfig) {}) }
func WithEnv(_ func(string) (string, bool)) Option { return checkOptionFunc(func(*checkConfig) {}) }
func RequireReached(_ string) Option               { return checkOptionFunc(func(*checkConfig) {}) }
func RequireCoverage(_ string, _ float64) Option   { return checkOptionFunc(func(*checkConfig) {}) }

func Check(t TB, prop func(*T), _ ...Option) Stats {
	prop(&T{tb: t})
	return Stats{Checks: 1}
}

func MakeFuzz(prop func(*T)) func(*testing.T, []byte) {
	return func(t *testing.T, _ []byte) {
		prop(&T{tb: t})
	}
}

func AssertShrinks[V any](t TB, gen *Gen[V], fault func(V) bool, minimal func(V) bool, _ ...Option) {
	v := gen.Draw(&T{tb: t}, "v")
	_ = fault(v) && minimal(v)
}

// --- Generators & 9 Sealed Exported Option Interfaces ---

type Gen[V any] struct {
	fn func(*T) V
}

func (g *Gen[V]) Draw(t *T, _ string) V {
	if g == nil || g.fn == nil {
		var zero V
		return zero
	}
	return g.fn(t)
}

func (g *Gen[V]) Filter(pred func(V) bool) *Gen[V] {
	return &Gen[V]{fn: func(t *T) V {
		v := g.Draw(t, "")
		_ = pred(v)
		return v
	}}
}

type Integer interface {
	~int | ~int8 | ~int16 | ~int32 | ~int64 |
		~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~uintptr
}

// 9 compile-time sealed exported option interfaces (zero unexported return types).
// Shared-option subtyping:
//   - LenOption embeds BytesOption & StringOption (SmallLen/BoundaryLen/UniformLen work everywhere lengths apply, while ByteAlphabet cannot pass to Slice/String).
//   - RuneOption embeds StringOption (ASCII/UTF8/AdversarialUTF8/Alphabet/RuneTable work in Rune and String, while SmallLen cannot pass to Rune).
//   - UniformOption embeds IntOption & FloatRangeOption.
//   - SubnormalOption embeds FloatOption & FloatRangeOption.
type IntOption interface{ sealInt() }
type FloatOption interface{ sealFloat() }
type FloatRangeOption interface{ sealFloatRange() }
type BytesOption interface{ sealBytes() }
type StringOption interface{ sealString() }

type LenOption interface {
	BytesOption
	StringOption
	sealLen()
}

type RuneOption interface {
	StringOption
	sealRune()
}

type UniformOption interface {
	IntOption
	FloatRangeOption
}

type SubnormalOption interface {
	FloatOption
	FloatRangeOption
}

type intOpt struct{}
func (intOpt) sealInt() {}

type floatOpt struct{}
func (floatOpt) sealFloat() {}

type uniformOpt struct{}
func (uniformOpt) sealInt()        {}
func (uniformOpt) sealFloatRange() {}

type subnormalOpt struct{}
func (subnormalOpt) sealFloat()      {}
func (subnormalOpt) sealFloatRange() {}

type lenOpt struct{}
func (lenOpt) sealLen()    {}
func (lenOpt) sealBytes()  {}
func (lenOpt) sealString() {}

type bytesOnlyOpt struct{}
func (bytesOnlyOpt) sealBytes() {}

type runeOpt struct{}
func (runeOpt) sealRune()   {}
func (runeOpt) sealString() {}

// Shared option constructors returning exported sealed interfaces:
func Uniform() UniformOption              { return uniformOpt{} }
func WithSubnormal() SubnormalOption      { return subnormalOpt{} }
func ShrinkTo[I Integer](_ I) IntOption   { return intOpt{} }
func WithNaN() FloatOption                { return floatOpt{} }
func WithInf() FloatOption                { return floatOpt{} }
func SmallLen() LenOption                 { return lenOpt{} }
func BoundaryLen() LenOption              { return lenOpt{} }
func UniformLen() LenOption               { return lenOpt{} }
func ByteAlphabet(_ []byte) BytesOption   { return bytesOnlyOpt{} }
func ByteRange(_, _ byte) BytesOption     { return bytesOnlyOpt{} }
func UTF8() RuneOption                    { return runeOpt{} }
func ASCII() RuneOption                   { return runeOpt{} }
func AdversarialUTF8() RuneOption         { return runeOpt{} }
func Alphabet(_ string) RuneOption        { return runeOpt{} }
func RuneTable(_ ...*unicode.RangeTable) RuneOption { return runeOpt{} }

// Note on shared sealed-option subtyping:
//   - LenOption embeds BytesOption & StringOption, so SmallLen/BoundaryLen/UniformLen
//     pass to Slice, Bytes, and String while ByteAlphabet cannot pass to Slice/String.
//   - RuneOption embeds StringOption, so ASCII/UTF8/Alphabet/RuneTable pass to Rune
//     and String while SmallLen cannot pass to Rune.

// --- Fraction ---

type Fraction uint64

func Frac() *Gen[Fraction] { return &Gen[Fraction]{} }

func (f Fraction) Index(n int) int {
	if n <= 0 {
		panic("assay: Fraction.Index requires n > 0")
	}
	hi, _ := bits.Mul64(uint64(f), uint64(n))
	return int(hi)
}

// --- Primitive & Composite Generators ---

func Bool() *Gen[bool]                                    { return &Gen[bool]{} }
func Chance(_ float64) *Gen[bool]                         { return &Gen[bool]{} }
func Int[I Integer](_ ...IntOption) *Gen[I]               { return &Gen[I]{} }
func Range[I Integer](_, _ I, _ ...IntOption) *Gen[I]     { return &Gen[I]{} }
func Float[F ~float32 | ~float64](_ ...FloatOption) *Gen[F] { return &Gen[F]{} }
func FloatRange[F ~float32 | ~float64](_, _ F, _ ...FloatRangeOption) *Gen[F] { return &Gen[F]{} }
func Bytes(_, _ int, _ ...BytesOption) *Gen[[]byte]       { return &Gen[[]byte]{} }
func String(_, _ int, _ ...StringOption) *Gen[string]     { return &Gen[string]{} }
func Rune(_ ...RuneOption) *Gen[rune]                     { return &Gen[rune]{} }

func Slice[E any](_ *Gen[E], _, _ int, _ ...LenOption) *Gen[[]E]                   { return &Gen[[]E]{} }
func DepSlice[E any](_ func(*T, []E) E, _, _ int, _ ...LenOption) *Gen[[]E]        { return &Gen[[]E]{} }
func UniqueSlice[E comparable](_ *Gen[E], _, _ int, _ ...LenOption) *Gen[[]E]      { return &Gen[[]E]{} }
func UniqueSliceBy[E any, K comparable](_ *Gen[E], _, _ int, _ func(E) K, _ ...LenOption) *Gen[[]E] {
	return &Gen[[]E]{}
}
func MapOf[K comparable, V any](_ *Gen[K], _ *Gen[V], _, _ int, _ ...LenOption) *Gen[map[K]V] {
	return &Gen[map[K]V]{}
}
func Perm[E any](_ []E) *Gen[[]E]                                     { return &Gen[[]E]{} }
func Subslice[E any](_ []E, _, _ int, _ ...LenOption) *Gen[[]E]       { return &Gen[[]E]{} }

type WeightedAlt[V any] struct {
	weight uint32
	gen    *Gen[V]
}

func Alt[V any](weight uint32, gen *Gen[V]) WeightedAlt[V] { return WeightedAlt[V]{weight: weight, gen: gen} }
func Just[V any](v V) *Gen[V]                              { return &Gen[V]{fn: func(*T) V { return v }} }
func Sample[V any](vals ...V) *Gen[V]                      { return &Gen[V]{fn: func(*T) V { return vals[0] }} }
func OneOf[V any](gens ...*Gen[V]) *Gen[V]                 { return gens[0] }
func Weighted[V any](alts ...WeightedAlt[V]) *Gen[V]       { return alts[0].gen }
func Map[A, B any](gen *Gen[A], fn func(A) B) *Gen[B] {
	return &Gen[B]{fn: func(t *T) B { return fn(gen.Draw(t, "")) }}
}
func Custom[V any](fn func(*T) V) *Gen[V]          { return &Gen[V]{fn: fn} }
func Deferred[V any](fn func() *Gen[V]) *Gen[V]    { return &Gen[V]{fn: func(t *T) V { return fn().Draw(t, "") }} }
