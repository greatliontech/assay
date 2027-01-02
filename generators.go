package assay

import (
	"math"
	"math/bits"
	"reflect"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"unicode"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
	"github.com/greatliontech/assay/internal/shrink"
)

// Integer constrains all built-in Go signed and unsigned integer types and
// their named derivatives.
type Integer interface {
	~int | ~int8 | ~int16 | ~int32 | ~int64 |
		~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~uintptr
}

// --- Twelve-Interface Compile-Time Sealed Generator Option Hierarchy ---

// IntOption configures Int and Range. IntOption is a sealed interface.
type IntOption interface {
	applyIntOption(*intConfig)
}

// FloatOption configures Float. FloatOption is a sealed interface.
type FloatOption interface {
	applyFloatOption(*floatConfig)
}

// FloatRangeOption configures FloatRange. FloatRangeOption is a sealed interface.
type FloatRangeOption interface {
	applyFloatRangeOption(*floatRangeConfig)
}

// BytesOption configures Bytes. BytesOption is a sealed interface.
type BytesOption interface {
	applyBytesOption(*bytesConfig)
}

// StringOption configures String. StringOption is a sealed interface.
type StringOption interface {
	applyStringOption(*stringConfig)
}

// DeferredOption configures [Deferred]. DeferredOption is a sealed interface.
type DeferredOption interface {
	applyDeferredOption(*deferredConfig)
}

// RecursiveOption configures [Recursive]. RecursiveOption is a sealed
// interface.
type RecursiveOption interface {
	applyRecursiveOption(*recursiveConfig)
}

// MaxDepthOption sets the maximum recursion depth on [Deferred] and
// [Recursive]. MaxDepthOption is a sealed interface.
type MaxDepthOption interface {
	DeferredOption
	RecursiveOption
	sealMaxDepthOption()
}

// LenOption configures length distributions on Bytes, String, Slice, DepSlice,
// UniqueSlice, UniqueSliceBy, MapOf, Subslice, PermSlice, and NewDriver.
// LenOption is a sealed interface.
type LenOption interface {
	BytesOption
	StringOption
	DriverOption
	applyLenOption(*choicetree.LenDist)
}

// RuneOption configures character domains on Rune and String. RuneOption is a
// sealed interface.
type RuneOption interface {
	StringOption
	applyRuneOption(*ir.RuneAlphabet)
}

// UniformOption enables uniform sampling on Int, Range, and FloatRange.
// UniformOption is a sealed interface.
type UniformOption interface {
	IntOption
	FloatRangeOption
	sealUniformOption()
}

// SubnormalOption enables IEEE-754 subnormal values on Float and FloatRange.
// SubnormalOption is a sealed interface.
type SubnormalOption interface {
	FloatOption
	FloatRangeOption
	sealSubnormalOption()
}

type shrinkTargetSpec struct {
	isNeg bool
	sval  int64
	uval  uint64
}

type intConfig struct {
	dist    choicetree.NumDist
	targets []shrinkTargetSpec
}

type floatConfig struct {
	flags ir.FloatFlags
}

type floatRangeConfig struct {
	flags ir.FloatFlags
	dist  choicetree.NumDist
}

type bytesConfig struct {
	lenDist  choicetree.LenDist
	hasAlpha bool
	alpha    ir.ByteAlphabet
}

type stringConfig struct {
	lenDist  choicetree.LenDist
	hasAlpha bool
	alpha    ir.RuneAlphabet
}

type deferredConfig struct {
	maxDepth int
}

type recursiveConfig struct {
	maxDepth   int
	baseWeight uint32
	stepWeight uint32
}

type shrinkToOpt struct {
	spec shrinkTargetSpec
}

func (o shrinkToOpt) applyIntOption(cfg *intConfig) {
	cfg.targets = append(cfg.targets, o.spec)
}

type uniformOpt struct{}

func (uniformOpt) applyIntOption(cfg *intConfig)               { cfg.dist = choicetree.DistUniform }
func (uniformOpt) applyFloatRangeOption(cfg *floatRangeConfig) { cfg.dist = choicetree.DistUniform }
func (uniformOpt) sealUniformOption()                          {}

type floatFlagOpt ir.FloatFlags

func (f floatFlagOpt) applyFloatOption(cfg *floatConfig) { cfg.flags |= ir.FloatFlags(f) }

type subnormalOpt struct{}

func (subnormalOpt) applyFloatOption(cfg *floatConfig)           { cfg.flags |= ir.FloatSubnormal }
func (subnormalOpt) applyFloatRangeOption(cfg *floatRangeConfig) { cfg.flags |= ir.FloatSubnormal }
func (subnormalOpt) sealSubnormalOption()                        {}

type lenDistOpt choicetree.LenDist

func (d lenDistOpt) applyLenOption(dst *choicetree.LenDist) { *dst = choicetree.LenDist(d) }
func (d lenDistOpt) applyBytesOption(cfg *bytesConfig)      { cfg.lenDist = choicetree.LenDist(d) }
func (d lenDistOpt) applyStringOption(cfg *stringConfig)    { cfg.lenDist = choicetree.LenDist(d) }
func (d lenDistOpt) applyDriverOption(cfg *driverConfig)    { cfg.lenDist = choicetree.LenDist(d) }

type byteAlphaOpt struct {
	alpha ir.ByteAlphabet
}

func (o byteAlphaOpt) applyBytesOption(cfg *bytesConfig) {
	cfg.hasAlpha = true
	cfg.alpha = o.alpha
}

type runeAlphaOpt struct {
	alpha ir.RuneAlphabet
}

func (o runeAlphaOpt) applyRuneOption(dst *ir.RuneAlphabet) {
	*dst = o.alpha
}

func (o runeAlphaOpt) applyStringOption(cfg *stringConfig) {
	cfg.hasAlpha = true
	cfg.alpha = o.alpha
}

type maxDepthOpt int

func (d maxDepthOpt) applyDeferredOption(cfg *deferredConfig)   { cfg.maxDepth = int(d) }
func (d maxDepthOpt) applyRecursiveOption(cfg *recursiveConfig) { cfg.maxDepth = int(d) }
func (maxDepthOpt) sealMaxDepthOption()                         {}

type weightsOpt struct {
	baseWeight uint32
	stepWeight uint32
}

func (o weightsOpt) applyRecursiveOption(cfg *recursiveConfig) {
	cfg.baseWeight = o.baseWeight
	cfg.stepWeight = o.stepWeight
}

var (
	_ IntOption       = shrinkToOpt{}
	_ FloatOption     = floatFlagOpt(0)
	_ BytesOption     = byteAlphaOpt{}
	_ DeferredOption  = maxDepthOpt(0)
	_ RecursiveOption = weightsOpt{}
	_ RecursiveOption = maxDepthOpt(0)
	_ MaxDepthOption  = maxDepthOpt(0)
	_ LenOption       = lenDistOpt(0)
	_ RuneOption      = runeAlphaOpt{}
	_ UniformOption   = uniformOpt{}
	_ SubnormalOption = subnormalOpt{}
)

// ShrinkTo sets the shrink target for Int or Range. Every supplied ShrinkTo
// target is validated numerically against [min, max] at generator construction.
func ShrinkTo[I Integer](target I) IntOption {
	if target < 0 {
		return shrinkToOpt{spec: shrinkTargetSpec{isNeg: true, sval: int64(target)}}
	}
	return shrinkToOpt{spec: shrinkTargetSpec{uval: uint64(target)}}
}

// Uniform selects uniform sampling across the legal domain of Int, Range, or
// FloatRange instead of biased boundary-aware sampling.
func Uniform() UniformOption {
	return uniformOpt{}
}

// WithNaN enables canonical quiet NaN generation on Float.
func WithNaN() FloatOption {
	return floatFlagOpt(ir.FloatNaN)
}

// WithInf enables +Inf and -Inf generation on Float.
func WithInf() FloatOption {
	return floatFlagOpt(ir.FloatInf)
}

// WithSubnormal enables positive and negative IEEE-754 subnormal generation on
// Float and FloatRange.
func WithSubnormal() SubnormalOption {
	return subnormalOpt{}
}

// SmallLen biases variable lengths toward min and small sizes while preserving
// positive probability across [min, max] (the default length distribution).
func SmallLen() LenOption {
	return lenDistOpt(choicetree.LenSmall)
}

// BoundaryLen biases variable lengths strongly toward min, min+1, midpoint,
// max-1, and max.
func BoundaryLen() LenOption {
	return lenDistOpt(choicetree.LenBoundary)
}

// UniformLen samples variable lengths uniformly across [min, max].
func UniformLen() LenOption {
	return lenDistOpt(choicetree.LenUniform)
}

// ByteAlphabet restricts Bytes to the non-empty byte set bytes, defensively
// cloning and deduplicating bytes in first-occurrence order with shrink target
// bytes[0]. Panics if bytes is empty.
func ByteAlphabet(bytes []byte) BytesOption {
	if len(bytes) == 0 {
		panic("assay: ByteAlphabet requires non-empty byte slice")
	}
	return byteAlphaOpt{alpha: ir.CustomByteAlphabet(bytes)}
}

// ByteRange restricts Bytes to the inclusive byte range [lo, hi] with shrink
// target lo. Panics if lo > hi.
func ByteRange(lo, hi byte) BytesOption {
	if lo > hi {
		panic("assay: ByteRange requires lo <= hi")
	}
	return byteAlphaOpt{alpha: ir.ByteRangeAlphabet(lo, hi)}
}

// UTF8 configures Rune or String over all 1,112,064 valid Unicode scalar
// values with balanced script/boundary sampling and shrink target 'a'.
func UTF8() RuneOption {
	return runeAlphaOpt{alpha: ir.UTF8Alphabet()}
}

// AdversarialUTF8 configures Rune or String over all 1,112,064 valid Unicode
// scalar values (shrink target 'a') while biasing strongly toward BOM,
// zero-width/bidi format (Cf), combining marks (Mn), C0/C1 controls,
// U+FFFD/U+FFFE/U+FFFF, line/paragraph separators, NUL, and supplementary runes.
func AdversarialUTF8() RuneOption {
	return runeAlphaOpt{alpha: ir.AdversarialUTF8Alphabet()}
}

// ASCII configures Rune or String over all 128 7-bit ASCII runes 0x00..0x7F
// with shrink target 'a'.
func ASCII() RuneOption {
	return runeAlphaOpt{alpha: ir.ASCIIAlphabet()}
}

// Alphabet restricts Rune or String to the non-empty valid UTF-8 characters in
// chars, deduplicated in first-occurrence order with shrink target chars[0].
// Panics if chars is empty or invalid UTF-8.
func Alphabet(chars string) RuneOption {
	if chars == "" || !utf8.ValidString(chars) {
		panic("assay: Alphabet requires non-empty valid UTF-8 string")
	}
	return runeAlphaOpt{alpha: ir.CustomRuneAlphabet(chars)}
}

// RuneRange restricts [Rune] or [String] to all valid Unicode scalar values in
// the inclusive range [lo, hi] (automatically excluding UTF-16 surrogates
// 0xD800..0xDFFF when the range spans across them), shrinking toward 'a' when
// 'a' lies in [lo, hi] and toward lo otherwise. Panics if lo or hi is not a
// valid Unicode scalar value or if lo > hi.
func RuneRange(lo, hi rune) RuneOption {
	if !utf8.ValidRune(lo) || !utf8.ValidRune(hi) || lo > hi {
		panic("assay: RuneRange requires valid Unicode scalar bounds lo <= hi")
	}
	return runeAlphaOpt{alpha: ir.RuneRangeAlphabet(lo, hi)}
}

// RuneTable restricts Rune or String to the union of valid Unicode scalar
// values across tables, defensively cloning table contents, ignoring Lo > Hi
// entries, stripping UTF-16 surrogates (0xD800..0xDFFF) and code points above
// 0x10FFFF, and shrinking toward 'a' if present else the smallest legal rune.
// Panics on empty tables, any nil table, any Stride == 0 entry, or an empty
// legal scalar union.
func RuneTable(tables ...*unicode.RangeTable) RuneOption {
	alpha, errMsg := ir.TryFromRuneTables(tables...)
	if errMsg != "" {
		panic("assay: " + errMsg)
	}
	return runeAlphaOpt{alpha: alpha}
}

// WithMaxDepth sets the maximum number of recursive expansions (1 <= maxDepth
// <= 64, default 16) along any root-to-leaf path for [Deferred] or
// [Recursive], allowing up to maxDepth recursive step or self-referential
// expansions plus the terminal base leaf (so WithMaxDepth(1) allows up to 1
// container level and WithMaxDepth(2) allows up to 2 nested container levels)
// before deterministically forcing the base generator of [Recursive] and the
// lowest-index positive-weight arm of multi-arm [OneOf] and [Weighted]
// branches inside [Deferred]. Panics if maxDepth < 1 or maxDepth > 64.
func WithMaxDepth(maxDepth int) MaxDepthOption {
	if maxDepth < 1 || maxDepth > choicetree.MaxRecExpansions {
		panic("assay: WithMaxDepth requires 1 <= maxDepth <= 64")
	}
	return maxDepthOpt(maxDepth)
}

// WithWeights sets the relative base-versus-step choice weights on [Recursive]
// (default 1 and 1). Because baseWeight and stepWeight set the outer
// leaf-versus-container ratio independently of how many variants base or step
// contain, callers should keep 1 and 1 or tune against step's child fan-out
// rather than summing inner leaf-variant weights. Repeated WithWeights options
// evaluate left-to-right with last-wins precedence. Panics if baseWeight == 0
// or stepWeight == 0.
func WithWeights(baseWeight, stepWeight uint32) RecursiveOption {
	if baseWeight == 0 || stepWeight == 0 {
		panic("assay: WithWeights requires positive baseWeight and stepWeight")
	}
	return weightsOpt{baseWeight: baseWeight, stepWeight: stepWeight}
}

func resolveDeferredOptions(opts []DeferredOption) deferredConfig {
	cfg := deferredConfig{maxDepth: choicetree.DefaultMaxRecExpansions}
	for _, opt := range opts {
		if opt == nil {
			panic("assay: Deferred received nil DeferredOption")
		}
		opt.applyDeferredOption(&cfg)
	}
	return cfg
}

func resolveRecursiveOptions(opts []RecursiveOption) recursiveConfig {
	cfg := recursiveConfig{
		maxDepth:   choicetree.DefaultMaxRecExpansions,
		baseWeight: 1,
		stepWeight: 1,
	}
	for _, opt := range opts {
		if opt == nil {
			panic("assay: Recursive received nil RecursiveOption")
		}
		opt.applyRecursiveOption(&cfg)
	}
	return cfg
}

func resolveLenOptions(caller string, opts []LenOption) choicetree.LenDist {
	dist := choicetree.LenSmall
	for _, opt := range opts {
		if opt == nil {
			panic("assay: " + caller + " received nil LenOption")
		}
		opt.applyLenOption(&dist)
	}
	return dist
}

func resolveCollectionBounds(caller string, minLen, maxLen int, opts []LenOption) choicetree.LenDist {
	dist := resolveLenOptions(caller, opts)
	if minLen < 0 || maxLen < minLen {
		panic("assay: " + caller + " requires 0 <= min <= max")
	}
	return dist
}

func resolveSubpoolBounds(caller string, poolLen, minLen, maxLen int, opts []LenOption) choicetree.LenDist {
	dist := resolveLenOptions(caller, opts)
	if minLen < 0 || maxLen < minLen || maxLen > poolLen {
		panic("assay: " + caller + " requires 0 <= min <= max <= len(items)")
	}
	return dist
}

// --- Booleans, Integers, Fractions, and Floats ---

// Bool returns a boolean generator equivalent to Chance(0.5), shrinking true
// toward false.
func Bool() *Gen[bool] {
	return Chance(0.5)
}

// Chance returns a boolean generator drawing true with probability p in [0, 1],
// shrinking true toward false for 0 < p < 1 and acting as a zero-choice
// singleton at p == 0 (false) or p == 1 (true). Panics if p is NaN or outside [0, 1].
func Chance(p float64) *Gen[bool] {
	if math.IsNaN(p) || p < 0 || p > 1 {
		panic("assay: Chance requires 0 <= p <= 1")
	}
	return newGen(func(t *T) bool {
		return t.chooseBool(p)
	})
}

// Int returns a generator covering the full domain of integer type I.
// Panics on any nil option or out-of-domain ShrinkTo target.
func Int[I Integer](opts ...IntOption) *Gen[I] {
	var zero I
	if ^zero < zero {
		bitWidth := reflect.TypeFor[I]().Bits()
		maxS := int64((uint64(1) << uint(bitWidth-1)) - 1)
		minS := -maxS - 1
		return buildIntRangeGen("Int", I(minS), I(maxS), opts)
	}
	return buildIntRangeGen("Int", 0, ^zero, opts)
}

// Range returns a generator covering the inclusive integer interval [min, max].
// Panics if min > max, on any nil option, or if any ShrinkTo target lies
// numerically outside [min, max].
func Range[I Integer](min, max I, opts ...IntOption) *Gen[I] {
	return buildIntRangeGen("Range", min, max, opts)
}

func buildIntRangeGen[I Integer](caller string, minV, maxV I, opts []IntOption) *Gen[I] {
	var cfg intConfig
	for _, opt := range opts {
		if opt == nil {
			panic("assay: " + caller + " received nil IntOption")
		}
		opt.applyIntOption(&cfg)
	}
	if minV > maxV {
		panic("assay: " + caller + " requires min <= max")
	}

	var zero I
	if ^zero < zero {
		minS, maxS := int64(minV), int64(maxV)
		targetS := int64(0)
		if targetS < minS {
			targetS = minS
		} else if targetS > maxS {
			targetS = maxS
		}
		for _, sp := range cfg.targets {
			var s int64
			if sp.isNeg {
				s = sp.sval
			} else {
				if sp.uval > math.MaxInt64 {
					panic("assay: " + caller + " ShrinkTo target outside [min, max]")
				}
				s = int64(sp.uval)
			}
			if s < minS || s > maxS {
				panic("assay: " + caller + " ShrinkTo target outside [min, max]")
			}
			targetS = s
		}
		dist := cfg.dist
		return newGen(func(t *T) I {
			return I(t.chooseInt(minS, maxS, targetS, dist))
		})
	}

	minU, maxU := uint64(minV), uint64(maxV)
	targetU := minU
	for _, sp := range cfg.targets {
		if sp.isNeg || sp.uval < minU || sp.uval > maxU {
			panic("assay: " + caller + " ShrinkTo target outside [min, max]")
		}
		targetU = sp.uval
	}
	dist := cfg.dist
	return newGen(func(t *T) I {
		return I(t.chooseUint(minU, maxU, targetU, dist))
	})
}

// Fraction represents a uniform binary fixed-point proportion in [0, 1) backed
// by uint64, mapping monotonically onto dynamic slice indices via Index.
type Fraction uint64

// Frac returns a uniform Fraction generator over [0, math.MaxUint64] shrinking
// toward 0.
func Frac() *Gen[Fraction] {
	return Range[Fraction](0, math.MaxUint64, Uniform())
}

// Index projects f onto [0, n) using the upper 64 bits of uint64(f) * uint64(n),
// remaining monotonically non-decreasing in both f and n. Panics if n <= 0.
func (f Fraction) Index(n int) int {
	if n <= 0 {
		panic("assay: Fraction.Index requires n > 0")
	}
	hi, _ := bits.Mul64(uint64(f), uint64(n))
	return int(hi)
}

// Float returns an IEEE-754 floating-point generator at F's native 32-bit or
// 64-bit width (finite and non-subnormal by default, configurable via
// [WithSubnormal], [WithInf], and [WithNaN]). Panics on any nil option.
func Float[F ~float32 | ~float64](opts ...FloatOption) *Gen[F] {
	var cfg floatConfig
	for _, opt := range opts {
		if opt == nil {
			panic("assay: Float received nil FloatOption")
		}
		opt.applyFloatOption(&cfg)
	}
	flags := cfg.flags
	bitWidth := uint8(reflect.TypeFor[F]().Bits())
	maxRank, _ := ir.FloatMaxRank(bitWidth, flags)
	if bitWidth == 32 {
		return newGen(func(t *T) F {
			return F(t.chooseFloat32(flags, 0, maxRank, choicetree.DistBiased))
		})
	}
	return newGen(func(t *T) F {
		return F(t.chooseFloat64(flags, 0, maxRank, choicetree.DistBiased))
	})
}

// FloatRange returns an IEEE-754 floating-point generator over the finite
// interval [min, max] at F's native 32-bit or 64-bit width (non-subnormal and
// biased by default, configurable via [WithSubnormal] and [Uniform]). Panics on
// any nil option, non-finite min or max (NaN or +/-Inf), IEEE-754 total-order
// inversion (including +0.0 > -0.0), or an interval containing zero legal
// values under active flags.
func FloatRange[F ~float32 | ~float64](min, max F, opts ...FloatRangeOption) *Gen[F] {
	var cfg floatRangeConfig
	for _, opt := range opts {
		if opt == nil {
			panic("assay: FloatRange received nil FloatRangeOption")
		}
		opt.applyFloatRangeOption(&cfg)
	}
	flags := cfg.flags & ir.FloatSubnormal
	dist := cfg.dist
	bitWidth := uint8(reflect.TypeFor[F]().Bits())
	if bitWidth == 32 {
		minRank, maxRank, ok := ir.Float32RangeBounds(float32(min), float32(max), flags)
		if !ok {
			panic("assay: FloatRange requires finite ordered [min, max] containing at least one legal float32 value")
		}
		return newGen(func(t *T) F {
			return F(t.chooseFloat32(flags, minRank, maxRank, dist))
		})
	}
	minRank, maxRank, ok := ir.Float64RangeBounds(float64(min), float64(max), flags)
	if !ok {
		panic("assay: FloatRange requires finite ordered [min, max] containing at least one legal float64 value")
	}
	return newGen(func(t *T) F {
		return F(t.chooseFloat64(flags, minRank, maxRank, dist))
	})
}

// --- Bytes, Strings, and Runes ---

// Bytes returns a byte-slice generator with byte length in [minBytes, maxBytes]
// (default SmallLen over 0x00..0xFF shrinking toward 0x00, returning a non-nil
// empty slice at length 0). Panics if minBytes < 0 || maxBytes < minBytes or on
// any nil option.
func Bytes(minBytes, maxBytes int, opts ...BytesOption) *Gen[[]byte] {
	cfg := bytesConfig{lenDist: choicetree.LenSmall}
	for _, opt := range opts {
		if opt == nil {
			panic("assay: Bytes received nil BytesOption")
		}
		opt.applyBytesOption(&cfg)
	}
	if minBytes < 0 || maxBytes < minBytes {
		panic("assay: Bytes requires 0 <= minBytes <= maxBytes")
	}
	var alphaPtr *ir.ByteAlphabet
	if cfg.hasAlpha {
		a := cfg.alpha
		alphaPtr = &a
	}
	dist := cfg.lenDist
	return newGen(func(t *T) []byte {
		return t.chooseBytes(minBytes, maxBytes, dist, alphaPtr)
	})
}

// String returns a valid UTF-8 string generator with rune length in
// [minRunes, maxRunes] (default SmallLen + UTF8). Panics if
// minRunes < 0 || maxRunes < minRunes or on any nil option.
func String(minRunes, maxRunes int, opts ...StringOption) *Gen[string] {
	cfg := stringConfig{lenDist: choicetree.LenSmall}
	for _, opt := range opts {
		if opt == nil {
			panic("assay: String received nil StringOption")
		}
		opt.applyStringOption(&cfg)
	}
	if minRunes < 0 || maxRunes < minRunes {
		panic("assay: String requires 0 <= minRunes <= maxRunes")
	}
	alpha := ir.UTF8Alphabet()
	if cfg.hasAlpha {
		alpha = cfg.alpha
	}
	dist := cfg.lenDist
	return newGen(func(t *T) string {
		return t.chooseRunes(minRunes, maxRunes, dist, &alpha)
	})
}

// Rune returns a valid Unicode scalar value generator (default UTF8). Panics on
// any nil option.
func Rune(opts ...RuneOption) *Gen[rune] {
	alpha := ir.UTF8Alphabet()
	for _, opt := range opts {
		if opt == nil {
			panic("assay: Rune received nil RuneOption")
		}
		opt.applyRuneOption(&alpha)
	}
	return newGen(func(t *T) rune {
		return t.chooseRune(&alpha)
	})
}

// --- Collections ---

// Slice returns a slice generator with length in [min, max] (default SmallLen,
// non-nil empty slice at length 0). Panics if elem is nil or uninitialized,
// min < 0 || max < min, or on any nil option.
func Slice[E any](elem *Gen[E], min, max int, opts ...LenOption) *Gen[[]E] {
	if !elem.valid() {
		panic("assay: Slice requires non-nil element *Gen")
	}
	dist := resolveCollectionBounds("Slice", min, max, opts)
	if max == 0 {
		return newGen(func(*T) []E { return []E{} })
	}
	return newGen(func(t *T) []E {
		t.pushSpan(ir.SpanCollection, "", shrink.CollectionMeta(false))
		n := t.chooseLen(min, max, dist)
		out := make([]E, n)
		for i := range n {
			t.pushSpan(ir.SpanElement, "", shrink.EventMeta{})
			out[i] = elem.draw(t)
			t.popSpan()
		}
		t.popSpan()
		return out
	})
}

// DepSlice returns a dependent slice generator with length in [min, max] where
// each element is drawn by elemFn(at, prefix) given the capacity-clamped prefix
// of previously drawn elements. Placing unconditional draws before
// len(prefix) > 0 conditional draws inside elemFn and giving each [Gen.Draw]
// call a distinct label keeps per-element draw frames aligned when shrinking
// deletes earlier elements. Panics if elemFn == nil, min < 0 || max < min, or
// on any nil option.
func DepSlice[E any](elemFn func(*T, []E) E, min, max int, opts ...LenOption) *Gen[[]E] {
	if elemFn == nil {
		panic("assay: DepSlice requires non-nil element callback")
	}
	dist := resolveCollectionBounds("DepSlice", min, max, opts)
	if max == 0 {
		return newGen(func(*T) []E { return []E{} })
	}
	return newGen(func(t *T) []E {
		t.pushSpan(ir.SpanCollection, "", shrink.CollectionMeta(false))
		n := t.chooseLen(min, max, dist)
		out := make([]E, 0, n)
		for i := range n {
			t.pushSpan(ir.SpanElement, "", shrink.EventMeta{})
			v := elemFn(t, out[:i:i])
			t.popSpan()
			out = append(out, v)
		}
		t.popSpan()
		return out
	})
}

// UniqueSlice returns a slice generator of distinct comparable elements with
// length in [min, max] under mode-sound retry and exhaustion rules. Panics if
// elem is nil or uninitialized, min < 0 || max < min, or on any nil option.
func UniqueSlice[E comparable](elem *Gen[E], min, max int, opts ...LenOption) *Gen[[]E] {
	return buildUniqueSliceGen("UniqueSlice", captureDiscardOrigin("unique"), elem, min, max, func(e E) E { return e }, opts)
}

// UniqueSliceBy returns a slice generator whose elements have distinct keys
// under keyFn with length in [min, max] under mode-sound retry and exhaustion
// rules. Panics if elem is nil or uninitialized, keyFn == nil,
// min < 0 || max < min, or on any nil option.
func UniqueSliceBy[E any, K comparable](elem *Gen[E], min, max int, keyFn func(E) K, opts ...LenOption) *Gen[[]E] {
	if keyFn == nil {
		panic("assay: UniqueSliceBy requires non-nil key callback")
	}
	return buildUniqueSliceGen("UniqueSliceBy", captureDiscardOrigin("uniqueby"), elem, min, max, keyFn, opts)
}

func buildUniqueSliceGen[E any, K comparable](
	caller string,
	origin discardOrigin,
	elem *Gen[E],
	min, max int,
	keyFn func(E) K,
	opts []LenOption,
) *Gen[[]E] {
	if !elem.valid() {
		panic("assay: " + caller + " requires non-nil element *Gen")
	}
	dist := resolveCollectionBounds(caller, min, max, opts)
	if max == 0 {
		return newGen(func(*T) []E { return []E{} })
	}
	origin.uniqueCollision = true
	return newGen(func(t *T) []E {
		t.pushSpan(ir.SpanCollection, "", shrink.CollectionMeta(true))
		n := t.chooseLen(min, max, dist)
		out := make([]E, 0, n)
		seen := make(map[K]struct{}, n)
		for range n {
			t.pushSpan(ir.SpanElement, "", shrink.EventMeta{})
			t.filterRetry(origin, func() bool {
				cand := elem.draw(t)
				key := keyFn(cand)
				if _, exists := seen[key]; exists {
					return false
				}
				seen[key] = struct{}{}
				out = append(out, cand)
				return true
			})
			t.popSpan()
		}
		t.popSpan()
		return out
	})
}

// MapOf returns a map generator with entry count in [min, max] checking key
// uniqueness before drawing each entry's value so colliding keys never consume
// value draws or multiply finite exhaustion counts by value cardinality.
// Panics if k or v is nil or uninitialized, min < 0 || max < min, or on any
// nil option.
func MapOf[K comparable, V any](k *Gen[K], v *Gen[V], min, max int, opts ...LenOption) *Gen[map[K]V] {
	if !k.valid() {
		panic("assay: MapOf requires non-nil key *Gen")
	}
	if !v.valid() {
		panic("assay: MapOf requires non-nil value *Gen")
	}
	dist := resolveCollectionBounds("MapOf", min, max, opts)
	if max == 0 {
		return newGen(func(*T) map[K]V { return make(map[K]V) })
	}
	origin := captureDiscardOrigin("mapof")
	return newGen(func(t *T) map[K]V {
		t.pushSpan(ir.SpanCollection, "", shrink.CollectionMeta(true))
		n := t.chooseLen(min, max, dist)
		out := make(map[K]V, n)
		for range n {
			t.pushSpan(ir.SpanElement, "", shrink.EventMeta{})
			var key K
			t.filterRetry(origin, func() bool {
				candK := k.draw(t)
				if _, exists := out[candK]; exists {
					return false
				}
				key = candK
				return true
			})
			val := v.draw(t)
			out[key] = val
			t.popSpan()
		}
		t.popSpan()
		return out
	})
}

// Perm returns a uniform permutation generator over a defensive clone of items
// via Lehmer-code digits shrinking toward the identity order items (acting as a
// zero-choice singleton returning a non-nil clone when len(items) <= 1).
func Perm[E any](items []E) *Gen[[]E] {
	base := slices.Clone(items)
	n := len(base)
	if n <= 1 {
		return newGen(func(*T) []E {
			out := make([]E, n)
			copy(out, base)
			return out
		})
	}
	return newGen(func(t *T) []E {
		return drawPartialPermFromBase(t, base, n, t.nextPermGroup())
	})
}

func drawPartialPermFromBase[E any](t *T, base []E, k int, permGroup uint32) []E {
	if k == 0 {
		return []E{}
	}
	n := len(base)
	digitCount := min(k, n-1)
	digits := make([]int, digitCount)
	for i := range digitCount {
		digits[i] = int(t.choosePermDigit(int64(n-1-i), permGroup))
	}
	idxs := shrink.DecodePartialLehmer(n, k, digits)
	out := make([]E, k)
	for i, idx := range idxs {
		out[i] = base[idx]
	}
	return out
}

// PermSlice returns a generator of variable-length ordered k-permutations
// without replacement (min <= k <= max, default [SmallLen], non-nil empty slice
// at length 0) over a defensive clone of items, shrinking toward items[:min].
// Acts as a zero-choice singleton when max == 0 or when len(items) == 1 and
// min == 1. Panics if min < 0 || max < min || max > len(items) or on any nil
// option.
func PermSlice[E any](items []E, min, max int, opts ...LenOption) *Gen[[]E] {
	dist := resolveSubpoolBounds("PermSlice", len(items), min, max, opts)
	base := slices.Clone(items)
	n := len(base)
	if max == 0 {
		return newGen(func(*T) []E { return []E{} })
	}
	if n == 1 && min == 1 {
		only := base[0]
		return newGen(func(*T) []E { return []E{only} })
	}
	meta := shrink.PermSliceMeta(n, min, max)
	return newGen(func(t *T) []E {
		t.pushSpan(ir.SpanPermSlice, "", meta)
		k := t.chooseLen(min, max, dist)
		out := drawPartialPermFromBase(t, base, k, 0)
		t.popSpan()
		return out
	})
}

// Subslice returns an order-preserving combination generator selecting k
// elements (min <= k <= max) from a defensive clone of items, shrinking toward
// items[:min]. Panics if min < 0 || max < min || max > len(items) or on any nil
// option.
func Subslice[E any](items []E, min, max int, opts ...LenOption) *Gen[[]E] {
	dist := resolveSubpoolBounds("Subslice", len(items), min, max, opts)
	base := slices.Clone(items)
	n := len(base)
	if max == 0 {
		return newGen(func(*T) []E { return []E{} })
	}
	if min == n {
		return newGen(func(*T) []E { return slices.Clone(base) })
	}
	meta := shrink.SubsliceMeta(n, min, max)
	return newGen(func(t *T) []E {
		t.pushSpan(ir.SpanSubslice, "", meta)
		k := t.chooseLen(min, max, dist)
		out := make([]E, 0, k)
		rem := k
		for i := 0; rem > 0; i++ {
			avail := n - i
			if avail == rem {
				out = append(out, base[i:]...)
				break
			}
			if !t.chooseBool(subsliceSkipProb(uint64(avail), uint64(rem))) {
				out = append(out, base[i])
				rem--
			}
		}
		t.popSpan()
		return out
	})
}

func subsliceSkipProb(avail, rem uint64) float64 {
	p := float64(avail-rem) / float64(avail)
	if p >= 1 {
		return math.Nextafter(1, 0)
	}
	return p
}

// --- Composition, Choice Combinators, Transforms, and Recursion ---

// Just returns a zero-choice singleton generator always yielding v.
func Just[V any](v V) *Gen[V] {
	return newGen(func(*T) V { return v })
}

// Sample returns a generator selecting uniformly from a defensive clone of
// vals, shrinking toward vals[0]. Multi-element Sample participates in
// runner-level [WithSwarm] without recursion-depth forcing, and single-element
// Sample acts as a zero-choice singleton. Panics if len(vals) == 0.
func Sample[V any](vals ...V) *Gen[V] {
	if len(vals) == 0 {
		panic("assay: Sample requires at least one value")
	}
	items := slices.Clone(vals)
	if len(items) == 1 {
		only := items[0]
		return newGen(func(*T) V { return only })
	}
	weights := make([]uint32, len(items))
	for i := range weights {
		weights[i] = 1
	}
	inst := &swarmInst{trialCtorHash: captureTrialLocalCtorHash()}
	return newGen(func(t *T) V {
		idx := t.chooseLeafChoice(weights, inst)
		return items[idx]
	})
}

// WeightedAlt pairs a relative sampling weight with a branch generator for
// [Weighted].
type WeightedAlt[V any] struct {
	weight uint32
	gen    *Gen[V]
	pinned bool
}

// Alt constructs a [WeightedAlt] with relative weight and branch generator gen.
// Panics if gen is nil or uninitialized.
func Alt[V any](weight uint32, gen *Gen[V]) WeightedAlt[V] {
	if !gen.valid() {
		panic("assay: Alt requires non-nil *Gen")
	}
	return WeightedAlt[V]{weight: weight, gen: gen}
}

// Pinned returns a copy of a exempt from [WithSwarm] arm-omission masking
// without mutating the receiver. Zero-weight alternatives remain excluded even
// when marked Pinned.
func (a WeightedAlt[V]) Pinned() WeightedAlt[V] {
	a.pinned = true
	return a
}

// OneOf returns a generator selecting uniformly among gens, shrinking toward
// gens[0] (delegating directly to gens[0] when len(gens) == 1). Panics if
// len(gens) == 0 or any element is nil or uninitialized.
func OneOf[V any](gens ...*Gen[V]) *Gen[V] {
	if len(gens) == 0 {
		panic("assay: OneOf requires at least one *Gen")
	}
	alts := make([]WeightedAlt[V], len(gens))
	for i, g := range gens {
		alts[i] = WeightedAlt[V]{weight: 1, gen: g}
	}
	return buildBranchGen("OneOf", alts)
}

// Weighted returns a generator selecting among alts proportionally to their
// weights, shrinking toward the lowest-index positive-weight arm (delegating
// directly to alts[0] when len(alts) == 1). Panics if len(alts) == 0, any alt
// has a nil or uninitialized generator, or total weight summed in uint64 is
// zero.
func Weighted[V any](alts ...WeightedAlt[V]) *Gen[V] {
	if len(alts) == 0 {
		panic("assay: Weighted requires at least one alternative")
	}
	return buildBranchGen("Weighted", alts)
}

func buildBranchGen[V any](caller string, alts []WeightedAlt[V]) *Gen[V] {
	weights := make([]uint32, len(alts))
	arms := make([]*Gen[V], len(alts))
	hasPos := false
	hasPinned := false
	for i, a := range alts {
		if !a.gen.valid() {
			panic("assay: " + caller + " received nil *Gen")
		}
		weights[i] = a.weight
		arms[i] = a.gen
		if a.weight > 0 {
			hasPos = true
			if a.pinned {
				hasPinned = true
			}
		}
	}
	if !hasPos {
		panic("assay: " + caller + " requires positive total weight")
	}
	if len(alts) == 1 {
		return newGen(arms[0].draw)
	}
	var pinned []bool
	if hasPinned {
		pinned = make([]bool, len(alts))
		for i, a := range alts {
			if a.pinned && a.weight > 0 {
				pinned[i] = true
			}
		}
	}
	inst := &swarmInst{trialCtorHash: captureTrialLocalCtorHash()}
	return newGen(func(t *T) V {
		idx := t.chooseChoice(weights, pinned, inst, true)
		t.pushSpan(ir.SpanBranch, itoaArm(idx), shrink.EventMeta{})
		v := arms[idx].draw(t)
		t.popSpan()
		return v
	})
}

// Map transforms values drawn from gen via fn without recording an extra
// top-level [Gen.Draw] frame. Panics if gen is nil or uninitialized or
// fn == nil.
func Map[A, B any](gen *Gen[A], fn func(A) B) *Gen[B] {
	if !gen.valid() {
		panic("assay: Map requires non-nil *Gen")
	}
	if fn == nil {
		panic("assay: Map requires non-nil transform callback")
	}
	return newGen(func(t *T) B {
		return fn(gen.draw(t))
	})
}

// Deferred constructs a recursive generator that lazily resolves fn once on
// first successful draw via panic-safe per-instance synchronization (so a
// panicking or nil-returning fn never poisons subsequent calls) and bounds the
// number of recursive expansions along any root-to-leaf path during generation
// and shrinking (default 16 recursive expansions plus the terminal base leaf,
// so WithMaxDepth(1) allows up to 1 container level and WithMaxDepth(2) allows
// up to 2 nested container levels, configurable via [WithMaxDepth]). Panics if
// fn == nil, on any nil [DeferredOption], or if fn() returns a nil or
// uninitialized generator at draw time.
func Deferred[V any](fn func() *Gen[V], opts ...DeferredOption) *Gen[V] {
	if fn == nil {
		panic("assay: Deferred requires non-nil callback")
	}
	return newDeferredGen("Deferred", fn, opts)
}

func prepareRecursiveIdentity[V any]() (
	tag string,
	id *byte,
	meta shrink.EventMeta,
	defOrigin layerOrigin,
	defStackHash uint64,
) {
	_, defOrigin = captureLayerOrigin("")
	if defOrigin.ctorTrialAnchor != 0 {
		defStackHash = hashLayerStack(defOrigin.ctorTrialStack)
	} else {
		defStackHash = captureTrialLocalCtorHash()
	}
	tag = ir.CanonicalTypeTag(reflect.TypeFor[V]())
	id = new(byte)
	genID := reflect.ValueOf(id).Pointer()
	meta = shrink.RecursiveMeta(genID)
	return tag, id, meta, defOrigin, defStackHash
}

func makeLazyGenResolver[V any](caller string, defOrigin layerOrigin, defStackHash uint64, fn func() *Gen[V]) func() *Gen[V] {
	var initMu sync.Mutex
	var resolvedPtr atomic.Pointer[Gen[V]]
	return func() *Gen[V] {
		if r := resolvedPtr.Load(); r != nil {
			return r
		}
		initMu.Lock()
		defer initMu.Unlock()
		if r := resolvedPtr.Load(); r != nil {
			return r
		}
		var cand *Gen[V]
		runWithDeferredAnchor(defOrigin.ctorTrialAnchor, defStackHash, func() {
			cand = fn()
		})
		if !cand.valid() {
			panic("assay: " + caller + " callback returned nil *Gen")
		}
		resolvedPtr.Store(cand)
		return cand
	}
}

func newDeferredGen[V any](caller string, fn func() *Gen[V], opts []DeferredOption) *Gen[V] {
	cfg := resolveDeferredOptions(opts)
	tag, id, meta, defOrigin, defStackHash := prepareRecursiveIdentity[V]()
	resolve := makeLazyGenResolver(caller, defOrigin, defStackHash, fn)
	maxDepth := cfg.maxDepth
	return newGen(func(t *T) V {
		resolved := resolve()
		t.pushRecursiveSpan(tag, meta, maxDepth)
		v := resolved.draw(t)
		t.popSpan()
		runtime.KeepAlive(id)
		return v
	})
}

// Recursive constructs a fixed-point recursive generator over non-recursive
// base leaves and self-referential step branches, lazily resolving step(self)
// once on first draw via panic-safe per-instance memoization and bounding the
// number of recursive step expansions along any root-to-leaf path (default 16
// recursive expansions plus the terminal base leaf, so WithMaxDepth(1) allows
// up to 1 container level and WithMaxDepth(2) allows up to 2 nested container
// levels, configured via [WithMaxDepth] and [WithWeights]). Base leaves and
// recursive branches share one recursive generator identity for subtree
// shrinking while scoping recursion-depth termination forcing to the
// base-versus-step choice so multi-arm [OneOf] and [Weighted] choices inside
// base or step are never clamped or biased by this Recursive frame. Panics if
// base is nil or uninitialized, step == nil, on any nil [RecursiveOption], or
// if step(self) returns a nil or uninitialized generator at draw time.
func Recursive[V any](base *Gen[V], step func(self *Gen[V]) *Gen[V], opts ...RecursiveOption) *Gen[V] {
	if !base.valid() {
		panic("assay: Recursive requires non-nil base *Gen")
	}
	if step == nil {
		panic("assay: Recursive requires non-nil step callback")
	}
	cfg := resolveRecursiveOptions(opts)
	tag, id, meta, defOrigin, defStackHash := prepareRecursiveIdentity[V]()
	var self *Gen[V]
	resolveStep := makeLazyGenResolver("Recursive step", defOrigin, defStackHash, func() *Gen[V] {
		return step(self)
	})
	weights := []uint32{cfg.baseWeight, cfg.stepWeight}
	maxDepth := cfg.maxDepth
	self = newGen(func(t *T) V {
		stepGen := resolveStep()
		t.pushRecursiveSpan(tag, meta, maxDepth)
		idx := t.chooseChoice(weights, nil, nil, true)
		t.suspendRecOwnBranchCeiling()
		t.pushSpan(ir.SpanBranch, itoaArm(idx), shrink.EventMeta{})
		var v V
		if idx == 0 {
			v = base.draw(t)
		} else {
			v = stepGen.draw(t)
		}
		t.popSpan()
		t.popSpan()
		runtime.KeepAlive(id)
		return v
	})
	return self
}
