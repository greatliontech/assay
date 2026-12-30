// Package assay provides zero-dependency property-based testing, finite domain
// exhaustion, deterministic counterexample shrinking, targeted score
// maximization, native fuzzing integration, and typed model-based
// state-machine verification for Go.
//
// Companion package [github.com/greatliontech/assay/law] layers reusable codec,
// differential, and algebraic property constructors on top of assay. Every
// production package in the module uses only the Go standard library, declares
// no init functions or cross-test persistent global state, performs no ambient
// wall-clock or unsolicited filesystem reads, and executes safely inside
// [testing/synctest] bubbles.
//
// # Running Properties
//
// [Check] runs a property function receiving *[T] across generated, exhausted,
// or replayed trials against any [TB] (such as [*testing.T], [*testing.B], or
// [*testing.F]) and returns a [Stats] summary. Each [Check] call owns one
// t.Name() target scope (isolate multiple [Check] calls within one test
// function in distinct [testing.T.Run] subtests so ASSAY_REPLAY targets a
// single property), panicking on nil or typed-nil t and if called more than
// once on the same live [*testing.T] or on a tearing-down or completed
// [*testing.T]. Each trial executes on its own isolated goroutine with a
// trial-scoped [T.Context], isolated [T.TempDir] directories, LIFO [T.Cleanup]
// hooks, buffered logs, and panic or unexpected [runtime.Goexit] recovery.
//
// When a trial fails, [Check] verifies determinism before and after shrinking
// to a minimal counterexample sharing the initial failure verdict (customizable
// via [T.Verdict]), formats top-level [Gen.Draw] values and [T.OnFailure]
// diagnostics, and prints a copy-pasteable ASSAY_REPLAY reproduction command.
//
// [AssertShrinks] tests generator and custom combinator shrinking directly by
// finding a witness satisfying a fault predicate and verifying that shrinking
// reaches a minimal predicate (panicking on nil or typed-nil t). [MakeFuzz]
// bridges any *[T] property into a native [*testing.F] target callback
// accepting *[testing.T] and []byte.
//
// # Generators and Combinators
//
// A [Gen] is an immutable, concurrency-safe value generator evaluated inside a
// trial with [Gen.Draw] or filtered locally with [Gen.Filter]:
//
//   - Scalars: [Bool], [Chance], [Int] and [Range] over any [Integer] type
//     (configured by [ShrinkTo] and [Uniform]), monotonic [Frac] ([Fraction]
//     with [Fraction.Index]), and IEEE-754 [Float] and [FloatRange] (configured
//     by [WithSubnormal], [WithInf], [WithNaN], and [Uniform]).
//   - Bytes, runes, and strings: [Bytes] (with [ByteAlphabet] and [ByteRange]),
//     [Rune], and [String] (with [UTF8], [AdversarialUTF8], [ASCII],
//     [Alphabet], and [RuneTable]).
//   - Collections: [Slice], prefix-dependent [DepSlice], [UniqueSlice],
//     [UniqueSliceBy], [MapOf], [Perm], order-preserving [Subslice], and
//     ordered k-permutation [PermSlice], with length distributions controlled
//     by [SmallLen], [BoundaryLen], and [UniformLen].
//   - Composition and recursion: [Just], [Sample], [OneOf], [Weighted] with
//     [Alt], [Map], [Custom], and lazy recursive [Deferred].
//
// # Configuration, Exhaustion, and Coverage
//
// [Check] and [AssertShrinks] accept sealed [Option] values:
//
//   - Trial budgets and seeds: [WithChecks], [WithMinChecks], [WithSeed], and
//     [WithShrinkTrials].
//   - Finite exhaustion: [MustExhaust] explores an entire finite choice space
//     without replacement and fails if the space exceeds the caller's bound or
//     leaves zero non-discarded checks.
//   - Diversity and objectives: [WithSwarm] enables per-trial subset masking
//     across multi-arm [Sample], [OneOf], [Weighted], and [Driver] choices.
//     [T.Target] guides default search toward higher non-NaN scores.
//   - Preconditions and coverage gates: [T.Discard] skips inapplicable inputs,
//     [T.Classify] and [T.Event] record per-trial labels enforced by
//     [RequireReached], pre-draw trial-prologue [T.RequireReached], and
//     [RequireCoverage], and [WithEagerRepro], [WithEagerOutput], and
//     [T.FlushRepro] emit live reproduction commands before deadlock-prone or
//     crashing calls.
//
// # Model-Based State Machines
//
// [NewDriver] builds an immutable [Driver] over typed operations ([Op],
// [OpOut], [OpIn], [OpInOut] returning [UnitOp] or [InputOp] values with
// copy-on-modify [UnitOp.Weight], [UnitOp.Pre], [InputOp.Weight],
// [InputOp.Pre], and [InputOp.Format]), configured via [WithSteps],
// [WithSwarm], [LenOption] distributions, and [WithInvariant]. Executors and
// invariant checks never receive access to the model pointer.
//
// A [Driver] executes inline via [Driver.Run] or [Driver.Property], generates
// pre-evaluated [Plan] and [Step] values via [Driver.GenPlan] for concurrent
// or multi-actor interleaving, and deterministically replays explicit [Call]
// traces via [Driver.Replay], reporting aggregated counts in [DriverStats].
//
// # Environment Variables
//
// Operator overrides are read via [os.LookupEnv] by default or a custom lookup
// supplied to [WithEnv] (proof contracts such as [MustExhaust],
// [WithMinChecks], [RequireReached], and [RequireCoverage] are never weakened
// during multi-trial runs):
//
//   - ASSAY_SEED: unsigned base-10 uint64 seed or "random" (overridden by
//     [WithSeed]).
//   - ASSAY_CHECKS: unsigned base-10 trial count >= 1 in default search mode.
//   - ASSAY_SHRINK_TRIALS: unsigned base-10 shrink budget >= 0 (0 disables
//     shrinking).
//   - ASSAY_REPLAY: "assay1:..." token replaying a single recorded trial in
//     [Check].
//   - ASSAY_EAGER_REPRO: "0" or "1" toggling per-trial seed headers.
//   - ASSAY_VERBOSE: "0" or "1" enabling trial, shrink, and label progress logs.
package assay
