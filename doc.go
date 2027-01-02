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
// [Check] runs a property function func(at *[T]) across generated, exhausted,
// or replayed trials against any [TB] (such as [*testing.T], [*testing.B], or
// [*testing.F]) and returns a [Stats] summary, naming the trial context at so
// per-trial calls remain distinct from outer t *[testing.T] subtests. Each
// [Check] or [AssertShrinks] call claims its live [*testing.T] scope for the lifetime of that test or
// subtest, panicking on nil or typed-nil t and if called more than once on the
// same live [*testing.T] or on a tearing-down or completed [*testing.T]. When
// grouping multiple properties in one test function, wrap every [Check] or
// [AssertShrinks] call in its own [testing.T.Run] subtest (rather than mixing a
// direct parent [Check] call with sibling calls on that parent [*testing.T]) so
// each property owns an isolated deterministic seed and ASSAY_REPLAY target.
//
// Each trial executes on its own isolated goroutine with a trial-scoped
// [T.Context], isolated [T.TempDir] directories, LIFO [T.Cleanup] hooks,
// draw-locked execution scopes via [T.WithoutDraws], a fail-closed
// [T.TestingTB] adapter for helpers expecting [testing.TB], buffered logs, and
// panic or unexpected [runtime.Goexit] recovery.
//
// When a trial fails, [Check] verifies determinism before and after shrinking
// to a minimal counterexample sharing the initial failure verdict (customizable
// via [T.Verdict]), formats top-level [Gen.Draw] values via cycle-safe
// pointer-dereferencing [FormatValue] alongside [T.OnFailure] diagnostics, and
// prints a copy-pasteable ASSAY_REPLAY reproduction command.
//
// [AssertShrinks] tests generator and custom combinator shrinking directly by
// finding a non-minimal witness satisfying a fault predicate and verifying that
// shrinking reaches a minimal predicate (formatting counterexamples via
// [FormatValue]). [MakeFuzz] bridges any *[T] property into a native
// [*testing.F] target callback accepting [*testing.T] and []byte.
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
//     [Alphabet], [RuneRange], and [RuneTable]).
//   - Collections: [Slice], prefix-dependent [DepSlice], [UniqueSlice],
//     [UniqueSliceBy], [MapOf], [Perm], order-preserving [Subslice], and
//     ordered k-permutation [PermSlice], with length distributions controlled
//     by [SmallLen], [BoundaryLen], and [UniformLen].
//   - Composition and recursion: [Just], [Sample], [OneOf], [Weighted] with
//     [Alt] and [WeightedAlt.Pinned], [Map], [Custom], and bounded lazy
//     recursive [Deferred] (configured by [WithMaxDepth]) and [Recursive]
//     (configured by [WithMaxDepth] and [WithWeights]).
//
// # Configuration, Exhaustion, and Coverage
//
// [Check] and [AssertShrinks] accept sealed [Option] values:
//
//   - Trial budgets and seeds: [WithChecks], [WithMinChecks], [WithMaxChecks],
//     [WithSeed], and [WithShrinkTrials].
//   - Finite exhaustion: [MustExhaust] explores an entire finite choice space
//     without replacement and fails if the space exceeds the caller's bound or
//     leaves zero non-discarded checks.
//   - Diversity and objectives: [WithSwarm] enables per-trial subset masking
//     across multi-arm [Sample], [OneOf], [Weighted], and [Driver] choices.
//     [T.Target] guides default search toward higher non-NaN scores, and
//     [T.HasReached] reports during default search whether a label has already
//     been hit on a prior completed non-discarded trial.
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
// [WithRequireOpsReached], [WithSwarm], [LenOption] distributions, and
// [WithInvariant]. Executors and invariant checks never receive access to the
// model pointer.
//
// A [Driver] executes inline via [Driver.Run] or [Driver.Property], generates
// pre-evaluated [Plan] and [Step] values via [Driver.GenPlan] for concurrent
// or multi-actor interleaving, and deterministically replays explicit [Call]
// traces via [Driver.Replay] (with Go-valid [Call.GoString] and
// [FormatValue]-backed default [Step.GoString]), attributing executor and
// invariant failures to the failing initial invariant or indexed step and
// reporting aggregated counts in [DriverStats].
//
// # Environment Variables
//
// Operator overrides are read via [os.LookupEnv] by default or a custom lookup
// supplied to [WithEnv] (proof and bound contracts such as [MustExhaust],
// [WithMinChecks], [WithMaxChecks], [RequireReached], and [RequireCoverage] are
// never weakened during multi-trial runs):
//
//   - ASSAY_SEED: unsigned base-10 uint64 seed or "random" (overridden by
//     [WithSeed], pass -count=1 as in ASSAY_SEED=random go test -count=1 ./...
//     to bypass Go's test cache across repeated random-seed runs).
//   - ASSAY_CHECKS: unsigned base-10 trial count >= 1 in default search mode
//     (clamped by [WithMaxChecks]).
//   - ASSAY_SHRINK_TRIALS: unsigned base-10 shrink budget >= 0 (0 disables
//     shrinking).
//   - ASSAY_REPLAY: "assay1:..." token replaying a single recorded trial in
//     [Check].
//   - ASSAY_EAGER_REPRO: "0" or "1" toggling per-trial seed headers.
//   - ASSAY_VERBOSE: "0" or "1" enabling trial, shrink, label, and driver
//     progress logs.
package assay
