// Package law provides zero-dependency comparison seams and reusable property
// constructors for codecs, differential oracles, algebraic laws, and paired
// single-fault negative attribution over [github.com/greatliontech/assay].
//
// No function in this package accepts *testing.T or creates t.Run subtests
// internally. [Codec], [PrefixCodec], [Bijection], and [Fault] are value
// descriptors, and every law constructor validates its required arguments at
// construction and returns a single func(*assay.T) property for [assay.Check]
// and [assay.MakeFuzz]. Whenever a test function groups multiple [assay.Check]
// calls, wrap each [assay.Check] call in its own t.Run subtest so each property
// owns a distinct test scope and replay target. Returned properties and
// comparison functions hold no mutable trial state and are safe for concurrent
// reuse across goroutines.
//
// # Comparison Seams
//
// Laws compare outcomes through [Diff] and its error type alias [ErrDiff]
// (defined as Diff[error]). Both return the empty string when got and want
// match and a non-empty diagnostic message when they differ. Non-error Go
// values across built-in value [Diff] constructors, [ErrClass] classifier keys,
// and property failure messages are formatted via [assay.FormatValue], while
// error values in built-in [ErrDiff] constructors render via Error():
//
//   - Value comparisons: [Equal] for comparable types, [Equaler] for types
//     implementing Equal(V) bool, [BytesEqual] for byte slices, [SlicesEqual]
//     for slices of comparable elements, [SliceDiff] for element-by-element
//     slice comparison under an element [Diff], [MapsEqual] for maps with
//     comparable keys and values, [MapDiff] for key-by-key map comparison
//     under a value [Diff] with deterministic mismatch selection, and
//     [AllDiff] for short-circuiting sequential composition of one or more
//     [Diff] (or [ErrDiff]) comparators.
//   - Error comparisons: [ErrPresence] for symmetric nilness agreement, [ErrIs]
//     for symmetric nilness plus fail-closed [errors.Is] agreement across
//     non-nil target sentinels, [ErrTarget] for directional target matching
//     across sentinels, [TargetAs] typed structured-error descriptors, and
//     [errors.Join] conjunctions, [ErrAs] for fail-closed structured target
//     extraction from both got and want via [errors.As] under a typed [Diff],
//     and [ErrClass] for symmetric nilness plus equivalence under a classifier
//     function.
//
// Symmetric equivalence comparisons ([Equal], [BytesEqual], [SlicesEqual],
// [MapsEqual], [ErrPresence], [ErrIs], [ErrClass], and symmetric [Equaler],
// [SliceDiff], [MapDiff], [AllDiff], or [ErrAs] instances) are suitable for all
// laws including algebraic laws ([TotalOrder], [Commutative], [Associative],
// and [JoinSemilattice]). Directional matchers such as [ErrTarget] (including
// [TargetAs] targets) or [ErrAs] and [AllDiff] wrapping a directional [Diff]
// check got against target specification want and are designed for
// [SingleFault], [Differential], and [DifferentialErr].
//
// # Codec and Bijection Laws
//
// [Codec] pairs complete-frame encode and decode functions. [PrefixCodec] pairs
// an encoder with a self-delimiting prefix decoder returning the decoded value
// and consumed byte count. [Bijection] pairs typed forward and reverse domain
// mappings without intermediate byte-slice framing, with [Bijection.Inverse]
// swapping forward and reverse directions. Codec laws pass non-aliasing
// tight-capacity byte slices to decoders so backing-array reuse cannot mask
// framing bugs:
//
//   - [RoundTrip] checks that encoding and decoding preserve values under a
//     [Diff].
//   - [BijectionRoundTrip] checks that typed forward and reverse mappings
//     preserve values under a [Diff].
//   - [BijectionCanonical] checks forward determinism, round-trip stability,
//     and non-canonical reverse strictness over probe values drawn from the
//     codomain generator.
//   - [Canonical] checks deterministic encoding, round-trip byte stability, and
//     rejection of non-canonical raw or mutated byte probes.
//   - [OrderPreserving] checks that lexicographic byte order matches a value
//     comparator.
//   - [TrailingGarbageRefused] and [TruncatedRefused] check that complete-frame
//     decoders reject trailing bytes and strict prefixes.
//   - [PrefixFree] checks that prefix decoders recover the encoded value and
//     exact encoded length regardless of trailing bytes.
//   - [DecodeNoPanic] checks that raw and mutated byte probes never panic
//     during decoding or subsequent re-encoding and reports the active phase
//     and concrete probe bytes via [assay.T.OnFailure] upon crash.
//
// Codec laws that sample variable-length raw or trailing byte slices
// ([Canonical], [DecodeNoPanic], [TrailingGarbageRefused], and [PrefixFree])
// are search and fuzz properties rather than finite [assay.MustExhaust]
// properties.
//
// # Differential and Algebraic Laws
//
// [Differential], [DifferentialErr], [Idempotent], [Commutative],
// [Associative], and [JoinSemilattice] pass the trial-scoped [*assay.T] to
// evaluator and operator callbacks inside [assay.T.WithoutDraws] so effectful
// callbacks can use per-trial [assay.T.TempDir], [assay.T.Context],
// [assay.T.Cleanup], [assay.T.FlushRepro], and [assay.T.Fatalf] without
// permitting accidental draws or discards. [Pure], [Pure2], and [PureErr] adapt
// stateless callbacks with full Go type inference:
//
//   - [Differential] compares a single-return function under test against a
//     reference implementation under a [Diff] (including error-only functions
//     compared with an [ErrDiff]).
//   - [DifferentialErr] compares an error-returning function under test against
//     a reference implementation using an [ErrDiff] and, when both return nil
//     errors, a value [Diff].
//   - [TotalOrder] checks reflexivity, sign-normalized skew-symmetry,
//     weak-order transitivity, and optional antisymmetry across all drawn pairs
//     under a [Diff].
//   - [Idempotent], [Commutative], and [Associative] check unary and binary
//     operation identities.
//   - [JoinSemilattice] checks idempotence across all three drawn elements,
//     commutativity across all three drawn pairs, and associativity for a
//     binary join operation.
//
// # Paired Single-Fault Attribution
//
// [SingleFault] pairs valid-baseline agreement with targeted single-fault
// attribution over a slice of [Fault] specifications (constructed directly or
// via [PureFault] or [PureFaultFn] and refined with [Fault.When] and
// [Fault.Check]) for a draw-locked trial-scoped evaluation function returning
// any outcome type R compared against a clean baseline outcome under a [Diff].
// Each trial registers every declared fault name via [assay.T.RequireReached]
// in the pre-draw prologue, verifies that a drawn baseline value matches the
// clean outcome, discards via [assay.T.Discard] when no fault is eligible,
// biases search selection 32:1 toward unreached fault arms via
// [assay.T.HasReached] while exempting unreached arms from [assay.WithSwarm]
// omission via [assay.WeightedAlt.Pinned], runs the chosen fault mutation
// (which may draw fault parameters), records its name via [assay.T.Event],
// resolves the expected target outcome from static [Fault.Want] or dynamic
// [Fault.WantFn] inside [assay.T.WithoutDraws] (failing immediately if
// diff(clean, want) == "" on a dynamic [Fault.WantFn] target), evaluates
// got := eval(t, faulted) inside [assay.T.WithoutDraws], and checks with
// distinct failure verdicts that diff(got, want) == "" first (attributing
// mismatches where diff(got, clean) == "" to the clean-baseline match verdict
// and other mismatches to outcome mismatch) followed by optional [Fault.Post]
// invariants inside [assay.T.WithoutDraws]. Because each trial
// runs two eval calls (one clean baseline and one chosen fault) with 32:1
// unreached-arm bias, expensive compiler or workspace evaluators can group all
// fault arms of one eval into a single [SingleFault] table or pass
// [assay.WithChecks] sized modestly above len(faults) rather than running 100
// default checks per small sub-table.
package law
