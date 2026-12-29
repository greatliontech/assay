# Assay: Algebraic, Differential, and Codec Law Kits

Package `assay/law` is a pure public consumer of root `assay` providing zero-dependency comparison seams and reusable property constructors (`func(*assay.T)`) for codecs, differential oracles, algebraic laws, and paired single-fault negative attribution.

## Comparison Seams

**REQ-law-diffs** (behavior): Package `assay/law` MUST define value comparison `Diff[V any] func(got, want V) string` and error comparison `ErrDiff func(got, want error) string` (returning `""` for equality and a non-empty diagnostic message on mismatch) with zero-dependency built-in constructors:

- **value-diffs**: `Equal[V comparable]()`, `Equaler[V interface{ Equal(V) bool }]()`, `BytesEqual()`, and `SlicesEqual[E comparable]()`.
- **error-diffs**: `ErrPresence()` (nilness agreement), `ErrIs(sentinels...)` (defensively cloning `sentinels` at construction, matching `errors.Is` agreement across every supplied sentinel plus nilness agreement, and behaving identically to `ErrPresence()` when zero sentinels are supplied), and `ErrClass[K comparable](classify func(error) K)` (panicking on nil `classify`, enforcing nilness agreement first so `got == nil && want == nil` returns `""` and `(got == nil) != (want == nil)` returns a non-empty mismatch without invoking `classify(nil)`, and comparing `classify(got) == classify(want)` strictly when both errors are non-nil).

## Codec, Prefix-Codec, and Typed Bijection Laws

**REQ-law-codecs** (behavior): Over struct types `Codec[V any]` (fields `Encode func(V) ([]byte, error)` and `Decode func([]byte) (V, error)`), `PrefixCodec[V any]` (fields `Encode func(V) ([]byte, error)` and `DecodePrefix func([]byte) (V, int, error)`), and `Bijection[A, B any]` (fields `Forward func(A) (B, error)` and `Reverse func(B) (A, error)`), `assay/law` MUST provide property constructors panicking at construction on nil generator, nil codec or bijection function field, or nil required comparator/diff, requiring `Encode(x)` or `Forward(x)` to succeed (`err == nil`, failing the trial otherwise) in every law that maps drawn values forward, and verifying each codec or bijection contract:

- **round-trip**: `RoundTrip[V any](gen *assay.Gen[V], c Codec[V], diff Diff[V])` verifies `Encode(x)` succeeds, `Decode(enc)` succeeds, and `diff(got, x) == ""`.
- **bijection-round-trip**: `BijectionRoundTrip[A, B any](gen *assay.Gen[A], b Bijection[A, B], diff Diff[A])` verifies `Forward(x)` succeeds, `Reverse(y)` succeeds, and `diff(got, x) == ""`.
- **canonical**: `Canonical[V any](gen *assay.Gen[V], c Codec[V])` verifies encode determinism (`Encode(x)` succeeds twice and produces identical bytes), round-trip re-encode byte stability (`Decode(enc)` and `Encode(v)` both succeed and match `enc` verbatim), and non-canonical decoder strictness over arbitrary raw bytes and mutated valid encodings `raw` (whenever `Decode(raw)` returns `(v, nil)`, `Encode(v)` succeeds with `err == nil` and equals `raw` verbatim).
- **order-preserving**: `OrderPreserving[V any](gen *assay.Gen[V], c Codec[V], cmp func(V, V) int)` verifies `Encode(a)` and `Encode(b)` succeed and `bytes.Compare(encA, encB)` matches the normalized sign (`-1`, `0`, `+1`) of `cmp(a, b)`.
- **trailing-garbage-refused**: `TrailingGarbageRefused[V any](gen *assay.Gen[V], c Codec[V])` verifies `Encode(x)` succeeds and non-aliasing concatenation of `enc` with any non-empty byte suffix causes `Decode` to return a non-nil error.
- **truncated-refused**: `TruncatedRefused[V any](gen *assay.Gen[V], c Codec[V])` verifies `Encode(x)` succeeds, calls `t.Discard` when `len(enc) == 0`, and otherwise verifies decoding any strict prefix `enc[:k]` (`0 <= k < len(enc)`) returns a non-nil error.
- **prefix-free**: `PrefixFree[V any](gen *assay.Gen[V], c PrefixCodec[V], diff Diff[V])` verifies `Encode(x)` succeeds and `DecodePrefix` on a non-aliasing concatenation of `enc` with an arbitrary byte suffix succeeds with `consumed == len(enc)` and `diff(got, x) == ""`.
- **decode-no-panic**: `DecodeNoPanic[V any](gen *assay.Gen[V], c Codec[V])` verifies `Encode(x)` succeeds when building mutated encodings, neither arbitrary raw bytes nor mutated valid encodings cause `Decode` to panic, and whenever `Decode` returns `(v, nil)`, re-encoding `v` via `Encode(v)` does not panic.

## Differential Oracle

**REQ-law-differential** (behavior): `Differential[In, Out any](gen *assay.Gen[In], sut func(In) (Out, error), ref func(In) (Out, error), valDiff Diff[Out], errDiff ErrDiff)` MUST panic on nil `gen`, `sut`, `ref`, `valDiff`, or `errDiff`, draw inputs from `gen`, evaluate both `sut(in)` and `ref(in)`, fail if `errDiff(gotErr, wantErr)` is non-empty, and whenever both return `err == nil`, fail if `valDiff(gotOut, wantOut)` is non-empty.

## Algebraic Laws

**REQ-law-algebraic** (behavior): Algebraic law constructors MUST panic on nil required arguments and return `func(*assay.T)` properties verifying exact mathematical axioms:

- **total-order**: `TotalOrder[V any](gen *assay.Gen[V], cmp func(V, V) int, diff Diff[V])` verifies reflexivity (`cmp(a, a) == 0`), sign-normalized skew-symmetry (`sign(cmp(a, b)) == -sign(cmp(b, a))` without negating `math.MinInt`), full weak-order transitivity over drawn triples `(a, b, c)` (both `<=` transitivity and mixed `<`/`<=` transitivity), and antisymmetry (`cmp(a, b) == 0` implies `diff(a, b) == ""`) whenever `diff != nil` (treating `diff == nil` as a total preorder / strict weak order).
- **idempotent**: `Idempotent[V any](gen *assay.Gen[V], fn func(V) V, diff Diff[V])` verifies `diff(fn(fn(x)), fn(x)) == ""`.
- **commutative**: `Commutative[V, R any](gen *assay.Gen[V], op func(V, V) R, diff Diff[R])` verifies `diff(op(a, b), op(b, a)) == ""`.
- **associative**: `Associative[V any](gen *assay.Gen[V], op func(V, V) V, diff Diff[V])` verifies `diff(op(op(a, b), c), op(a, op(b, c))) == ""`.
- **join-semilattice**: `JoinSemilattice[V any](gen *assay.Gen[V], join func(V, V) V, diff Diff[V])` verifies binary idempotence (`join(a, a) == a`), commutativity (`join(a, b) == join(b, a)`), and associativity over drawn triples (`join(join(a, b), c) == join(a, join(b, c))`).

## Paired Single-Fault Negative Attribution

**REQ-law-faults** (behavior): Over struct `Fault[V any]` (fields `Name string`, `Pre func(V) bool`, `Apply func(*assay.T, V) V`, and `Want error`), `assay/law` MUST provide `SingleFault[V any](gen *assay.Gen[V], validate func(V) error, errDiff ErrDiff, faults ...Fault[V]) func(*assay.T)` enforcing fail-loud construction preconditions and paired valid-baseline plus single-fault attribution:

- **construction-and-preconditions**: Defensively clones `faults` at construction and panics on nil `gen`, nil `validate`, nil `errDiff`, empty `faults`, any `Fault` with `Name == ""` or invalid UTF-8 `Name`, duplicate `Fault.Name`, nil `Fault.Apply`, or nil `Fault.Want`.
- **baseline-and-single-fault**: Registers every declared `Fault.Name` via `t.RequireReached` in the pre-draw trial prologue (so passing non-replay `Check` runs require every declared fault arm to be exercised at least once), draws `v` from `gen`, requires `validate(v) == nil` first (failing the trial if the valid baseline fails), evaluates eligibility across `faults` where `Pre == nil || Pre(v)` (calling `t.Discard` when zero faults are eligible), selects and applies one eligible fault `fault.Apply(t, v)` over fixed full-slice arm indices with zero-weight masking on ineligible faults (preserving `MustExhaust` exactness, `WithSwarm` masking, and branch-isolated fault and fault-parameter shrinking across eligibility changes), records `t.Event(fault.Name)`, evaluates `gotErr := validate(faulted)`, and fails the trial if `gotErr == nil` or `errDiff(gotErr, fault.Want) != ""`.
