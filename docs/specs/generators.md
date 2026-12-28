# Assay: Root Generators, Domains, and Compile-Time Option Hierarchy

Root `assay` provides immutable, explicitly bounded, type-safe generators (`*Gen[V]`) evaluated via `gen.Draw(t, label)` with compile-time option subtyping that makes cross-family option misuse unrepresentable.

**singleton generator** (term): A generator whose legal domain contains exactly one value, emitting zero primitive choices and exhausting in one trial.

## Compile-Time Sealed Option Hierarchy and Resolution

**REQ-gen-options-sealing** (structural): Generator option types MUST form an exact nine-interface compile-time sealed hierarchy with zero unexported return types on any exported option constructor:

| Option interface | Embeds | Returned by constructors | Accepted by |
| :--- | :--- | :--- | :--- |
| `IntOption` | None | `ShrinkTo[I Integer](target I)` | `Int`, `Range` |
| `FloatOption` | None | `WithNaN()`, `WithInf()` | `Float` |
| `FloatRangeOption` | None | None | `FloatRange` |
| `BytesOption` | None | `ByteAlphabet([]byte)`, `ByteRange(lo, hi byte)` | `Bytes` |
| `StringOption` | None | None | `String` |
| `LenOption` | `BytesOption`, `StringOption`, `DriverOption` | `SmallLen()`, `BoundaryLen()`, `UniformLen()` | `Bytes`, `String`, `Slice`, `DepSlice`, `UniqueSlice`, `UniqueSliceBy`, `MapOf`, `Subslice`, `NewDriver` |
| `RuneOption` | `StringOption` | `UTF8()`, `ASCII()`, `AdversarialUTF8()`, `Alphabet(string)`, `RuneTable(...*unicode.RangeTable)` | `Rune`, `String` |
| `UniformOption` | `IntOption`, `FloatRangeOption` | `Uniform()` | `Int`, `Range`, `FloatRange` |
| `SubnormalOption` | `FloatOption`, `FloatRangeOption` | `WithSubnormal()` | `Float`, `FloatRange` |

**REQ-gen-option-resolution** (behavior): Generator option evaluation and length distributions MUST apply uniform panic validation and deterministic precedence across every generator accepting variadic options:

- **nil-and-precedence**: Any `nil` option element in `opts` panics loudly at construction. Non-nil options evaluate left-to-right with last-wins semantics per independent mutually exclusive dimension (`length distribution`, `byte/rune alphabet`, `numeric sampling distribution`, `integer shrink target`, validating every supplied `ShrinkTo` target against `[min, max]`), while float special flags (`WithNaN()`, `WithInf()`, `WithSubnormal()`) combine additively and are idempotent when repeated.
- **len-distributions**: `SmallLen()` (default) biases length selection toward `min` and small lengths while preserving positive probability up to `max` and including `min`, `min+1`, and `max` in the boundary table. `BoundaryLen()` biases strongly toward `min`, `min+1`, `max-1`, `max`, and midpoint. `UniformLen()` samples lengths uniformly over `[min, max]`.

## Booleans, Integers, Fractions, and Floats

**REQ-gen-bool-int-frac** (behavior): Boolean, integer, and fraction generators MUST enforce exact domains, shrink targets, and fail-loud construction panics:

- **booleans**: `Bool()` is equivalent to `Chance(0.5)`. `Chance(p)` panics on `NaN` or `p < 0 || p > 1`, shrinks `true` to `false` when `0 < p < 1`, and returns a singleton generator yielding `false` at `p == 0` or `true` at `p == 1`.
- **integers**: `Int[I Integer](opts ...IntOption)` and `Range[I Integer](min, max I, opts ...IntOption)` accept all Go signed and unsigned integer types (`~int | ~int8 | ~int16 | ~int32 | ~int64 | ~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~uintptr`), panic on `min > max` or any `ShrinkTo` target numerically outside `[min, max]` (validating signed/unsigned numeric value compatibility at construction), default to biased boundary-aware sampling (`Uniform()` selects uniform sampling), shrink toward `clamp(0, min, max)` for signed types or `min` for unsigned types unless overridden by `ShrinkTo`, and behave as a singleton generator when `min == max`.
- **fraction**: `Fraction` (`uint64`) with `Frac()` wraps `Range[uint64](0, math.MaxUint64, Uniform())` and exposes `(f Fraction) Index(n int) int` computing the upper 64 bits of `uint64(f) * uint64(n)` (`bits.Mul64`), monotonically non-decreasing in both `f` and `n` and panicking on `n <= 0`.

**REQ-gen-float** (behavior): `Float[F ~float32 | ~float64](opts ...FloatOption)` and `FloatRange[F ~float32 | ~float64](min, max F, opts ...FloatRangeOption)` MUST generate values strictly over their global dense legal rank domain at the active 32-bit or 64-bit IEEE-754 width as specified in [engine.md](engine.md):

- **defaults-and-flags**: Finite and non-subnormal by default. `WithSubnormal()` enables subnormals on both, `WithNaN()` and `WithInf()` apply to `Float` only, and `Uniform()` applies to `FloatRange`.
- **range-preconditions**: `FloatRange` panics on non-finite bounds (`NaN` or `±Inf`), IEEE-754 total-order inversion (`minRank > maxRank`, including `+0.0 > -0.0`), or an interval containing zero legal values under active flags (such as a subnormal-only range without `WithSubnormal()`), obeys IEEE-754 total order for `-0.0` inclusion and shrink target clamping, and behaves as a singleton generator emitting zero primitive choices when `minRank == maxRank`.

## Bytes, Strings, and Runes

**REQ-gen-bytes-string-rune** (behavior): Byte, string, and rune generators MUST enforce explicit non-negative bounds, exact legal domains, defensive alphabet cloning, and strict UTF-8 separation:

- **bytes**: `Bytes(minBytes, maxBytes int, opts ...BytesOption)` generates arbitrary `[]byte` values (length in bytes, default `SmallLen()`, non-nil empty slice at length `0`, full byte domain `0x00..0xFF` shrinking toward `0`), panicking on `minBytes < 0 || maxBytes < minBytes`. `ByteAlphabet(bytes)` panics at option construction on empty input and defensively clones and deduplicates bytes in first-occurrence order with shrink target `alphabet[0]`. `ByteRange(lo, hi)` panics at option construction on `lo > hi` and covers `[lo, hi]` with shrink target `lo`. `Bytes(0, 0)` or fixed-length `Bytes(k, k)` over a 1-byte alphabet acts as a singleton generator.
- **rune-domains**: `String(minRunes, maxRunes int, opts ...StringOption)` (length in runes, default `SmallLen()` + `UTF8()`, panicking on `minRunes < 0 || maxRunes < minRunes`) and `Rune(opts ...RuneOption)` (default `UTF8()`, emitting a 1-rune `Runes` choice) produce strictly valid UTF-8 non-surrogate Unicode scalar values. `UTF8()` covers all `1,112,064` valid Unicode scalar values (`0x0000..0xD7FF`, `0xE000..0x10FFFF`) with balanced script/boundary sampling and shrink target `'a'`. `AdversarialUTF8()` shares the exact same `1,112,064`-rune legal domain and `'a'` shrink target while biasing heavily toward BOM, zero-width/bidi format (`Cf`), combining marks (`Mn`), C0/C1 controls, `U+FFFD`/`U+FFFE`/`U+FFFF`, line/paragraph separators, NUL, and 4-byte supplementary runes. `ASCII()` covers all 128 7-bit ASCII runes `0x00..0x7F` (biasing printable characters and control boundaries) with shrink target `'a'`. `Alphabet(chars)` deduplicates runes in first-occurrence order with shrink target `alphabet[0]` (panicking on empty or invalid UTF-8). `RuneTable(tables...)` defensively clones non-nil tables (panicking on empty `tables`, any `nil` table, any `Range16`/`Range32` entry with `Stride == 0`, or an empty legal scalar union), ignores empty `Lo > Hi` entries, strips all non-scalar code points (both UTF-16 surrogates `0xD800..0xDFFF` and values `> 0x10FFFF`), and shrinks toward `'a'` if present else the smallest legal rune in the union. `String(0, 0)`, fixed-length `String(k, k)` over a 1-rune alphabet, and `Rune` over a 1-rune alphabet act as singleton generators.

## Collections

**REQ-gen-collections** (behavior): Collection generators MUST require explicit `[min, max]` bounds (panicking on `min < 0 || max < min`), default to `SmallLen()`, return non-nil empty collections at length `0`, and preserve exact structural shrinking and exhaustion semantics:

- **slices-and-maps**: `Slice[E any](elem *Gen[E], min, max int, opts ...LenOption)`, `DepSlice[E any](elemFn func(*T, []E) E, min, max int, opts ...LenOption)`, `UniqueSlice[E comparable](elem *Gen[E], min, max int, opts ...LenOption)`, `UniqueSliceBy[E any, K comparable](elem *Gen[E], min, max int, keyFn func(E) K, opts ...LenOption)`, and `MapOf[K comparable, V any](k *Gen[K], v *Gen[V], min, max int, opts ...LenOption)` panic on nil generator or callback arguments, wrap draws in `SpanCollection`/`SpanElement`, and enforce four-mode uniqueness and retry soundness as specified in [engine.md](engine.md).
- **perm**: `Perm[E any](items []E)` defensively clones `items`, treats `len(items) <= 1` as a valid singleton generator returning a non-nil clone without panicking, generates uniform permutations by drawing `len(items)-1` uniform `Int` Lehmer digits (`d_i` in `[0, n-1-i]` shrinking toward `0`, with no extra wrapping span as specified in [engine.md](engine.md)) and extracting index `d_i` from the remaining ordered slice so `0..0` is identity and decrementing a digit performs an adjacent transposition, and exhausts in exact `n!` trials.
- **subslice**: `Subslice[E any](items []E, min, max int, opts ...LenOption)` defensively clones `items`, panics on `min < 0 || max < min || max > len(items)`, behaves as a singleton generator when `len(items) == 0` or `min == max && (min == 0 || min == len(items))`, samples order-preserving combinations uniformly inside `SpanSubslice` via Knuth Algorithm S skip-coins `Bool(float64(avail-rem)/float64(avail))` emitted strictly while `0 < rem && rem < avail` (zero rejection, exact $\sum_{k=\min}^{\max}\binom{n}{k}$ `MustExhaust` cardinality), and shrinks the selected index set toward `items[:min]` as specified in [engine.md](engine.md).

## Composition, Filtering, and Recursion

**REQ-gen-composition** (behavior): Composite combinators and `Draw` MUST validate arguments loudly with panics, clone caller slices defensively, and establish proper span boundaries:

- **draw-and-filter**: `(*Gen[V]).Draw(t *T, label string) V` panics if the receiver `gen == nil`, `t == nil`, or `!utf8.ValidString(label)`, emitting `SpanDraw` (tagged when `label != ""`, untagged when `label == ""`, while failure rendering displays only depth-0 `SpanDraw` scopes). `(*Gen[V]).Filter(pred func(V) bool) *Gen[V]` panics on nil receiver or `pred == nil`, records its construction call site `(file:line)` for discard attribution in [runner.md](runner.md), and executes under four-mode retry and exhaustion soundness as specified in [engine.md](engine.md).
- **choice-combinators**: `Just[V any](v V)` returns a singleton generator. `Sample[V any](vals ...V)`, `OneOf[V any](gens ...*Gen[V])`, and `Weighted[V any](alts ...WeightedAlt[V])` (using `Alt[V any](weight uint32, gen *Gen[V]) WeightedAlt[V]`, which panics on `gen == nil`) defensively clone inputs and panic on empty inputs, any nil generator (including zero-value `WeightedAlt[V]{}`), or zero total weight summed in `uint64` (preventing `uint32` wraparound). `Sample` emits `Choice` with uniform weight `1` (participating in runner-level `WithSwarm()` without `SpanBranch` or recursion-depth forcing as specified in [engine.md](engine.md)) when `len(vals) > 1`. Statically 1-arm `Sample`, `OneOf`, and 1-positive-weight `Weighted` delegate directly with neither `Choice` nor `SpanBranch`. Multi-arm (`>= 2` declared positive-weight arms) `OneOf`/`Weighted` draws wrap selected arms in arm-tagged `SpanBranch` shrinking toward index `0` under the four-tier shrink order and span-framing rules in [engine.md](engine.md).
- **transforms-and-recursion**: `Map[A, B any](gen *Gen[A], fn func(A) B)`, `Custom[V any](fn func(*T) V)`, and `Deferred[V any](fn func() *Gen[V])` panic on nil generator or callback arguments. `Custom` emits no extra `SpanDraw` beyond its enclosing `Draw` or combinator span. `Deferred` lazily resolves its inner generator via per-instance `sync.Once` (panicking at draw time if `fn()` returns `nil`) and wraps draws in `SpanRecursive` as specified in [engine.md](engine.md).
