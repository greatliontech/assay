// Package law provides zero-dependency comparison seams and reusable property
// constructors for codecs, differential oracles, algebraic laws, and paired
// single-fault negative attribution over [github.com/greatliontech/assay].
//
// No function in this package accepts *testing.T or creates t.Run subtests
// internally. [Codec], [PrefixCodec], and [Bijection] are descriptor structs,
// and every law constructor validates its required arguments at construction
// and returns a single func(*assay.T) property for [assay.Check] and
// [assay.MakeFuzz]. Whenever a test function groups multiple [assay.Check]
// calls, wrap each [assay.Check] call in its own t.Run subtest so each property
// owns a distinct test scope and replay target. Returned properties and
// comparison functions hold no mutable trial state and are safe for concurrent
// reuse across goroutines.
//
// # Comparison Seams
//
// Laws compare outcomes through [Diff] and its error type alias [ErrDiff]
// (defined as Diff[error]). Both return the empty string when got and want
// match and a non-empty diagnostic message when they differ:
//
//   - Value comparisons: [Equal] for comparable types, [Equaler] for types
//     implementing Equal(V) bool, [BytesEqual] for byte slices, [SlicesEqual]
//     for slices of comparable elements, and [SliceDiff] for element-by-element
//     slice comparison under an element [Diff].
//   - Error comparisons: [ErrPresence] for nilness agreement, [ErrIs] for
//     nilness plus [errors.Is] agreement across target sentinels, and
//     [ErrClass] for nilness plus equivalence under a classifier function.
//
// # Codec and Bijection Laws
//
// [Codec] pairs complete-frame encode and decode functions. [PrefixCodec] pairs
// an encoder with a self-delimiting prefix decoder returning the decoded value
// and consumed byte count. [Bijection] pairs typed forward and reverse domain
// mappings without intermediate byte-slice framing. Codec laws pass
// non-aliasing tight-capacity byte slices to decoders so backing-array reuse
// cannot mask framing bugs:
//
//   - [RoundTrip] checks that encoding and decoding preserve values under a
//     [Diff].
//   - [BijectionRoundTrip] checks that typed forward and reverse mappings
//     preserve values under a [Diff].
//   - [Canonical] checks deterministic encoding, round-trip byte stability, and
//     rejection of non-canonical raw or mutated byte sequences.
//   - [OrderPreserving] checks that lexicographic byte order matches a value
//     comparator.
//   - [TrailingGarbageRefused] and [TruncatedRefused] check that complete-frame
//     decoders reject trailing bytes and strict prefixes.
//   - [PrefixFree] checks that prefix decoders recover the encoded value and
//     exact encoded length regardless of trailing bytes.
//   - [DecodeNoPanic] checks that raw and mutated byte sequences never panic
//     during decoding or subsequent re-encoding.
//
// # Differential and Algebraic Laws
//
// [Differential] compares a single-return function under test func(In) Out
// (including error-only functions func(In) error compared with an [ErrDiff])
// against a reference implementation under a [Diff]. [DifferentialErr] compares
// an error-returning function func(In) (Out, error) against a reference
// implementation using an [ErrDiff] and, when both return nil errors, a value
// [Diff].
//
// Algebraic constructors check standard axioms over values drawn from an
// [assay.Gen]:
//
//   - [TotalOrder] checks reflexivity, sign-normalized skew-symmetry,
//     weak-order transitivity, and optional antisymmetry under a [Diff].
//   - [Idempotent], [Commutative], and [Associative] check unary and binary
//     operation identities.
//   - [JoinSemilattice] checks idempotence, commutativity, and associativity
//     for a binary join operation.
//
// # Paired Single-Fault Attribution
//
// [SingleFault] pairs valid-baseline agreement with targeted single-fault
// attribution over a slice of [Fault] specifications for an evaluation function
// returning any outcome type R (such as error, a diagnostic slice, or bool)
// compared against a clean baseline outcome under a [Diff]. Each trial
// registers every declared fault name via [assay.T.RequireReached] in the
// pre-draw prologue, verifies that a drawn baseline value matches the clean
// outcome, discards via [assay.T.Discard] when no fault is eligible, selects
// one eligible fault, records its name via [assay.T.Event], and checks both
// that the faulted evaluation no longer matches the clean baseline and that it
// matches Fault.Want.
package law
