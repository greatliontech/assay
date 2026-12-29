// Package law provides zero-dependency comparison seams and reusable property
// constructors for codecs, differential oracles, algebraic laws, and paired
// single-fault negative attribution over [github.com/greatliontech/assay].
//
// Every law constructor validates its required arguments at construction and
// returns a func(*assay.T) property for [assay.Check] and [assay.MakeFuzz].
// When checking multiple laws in one test function, isolate each [assay.Check]
// call inside its own t.Run subtest so replay tokens target a unique test name.
// Returned properties and comparison functions hold no mutable trial state and
// are safe for concurrent reuse across goroutines.
//
// # Comparison Seams
//
// Laws compare values through [Diff] and errors through [ErrDiff]. Both return
// the empty string when got and want match and a non-empty diagnostic message
// when they differ:
//
//   - Value comparisons: [Equal] for comparable types, [Equaler] for types
//     implementing Equal(V) bool, [BytesEqual] for byte slices, and
//     [SlicesEqual] for slices of comparable elements.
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
// [Differential] compares a function under test against a reference
// implementation using an [ErrDiff] and, when both succeed, a value [Diff].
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
// [SingleFault] pairs valid-baseline acceptance with targeted single-fault
// rejection over a slice of [Fault] specifications. Each trial registers every
// declared fault name via [assay.T.RequireReached] in the pre-draw prologue
// and verifies that a drawn baseline value passes validation before selecting
// one eligible fault, recording its name via [assay.T.Event], and checking that
// validation rejects the faulted value with an error matching Fault.Want under
// an [ErrDiff].
package law
