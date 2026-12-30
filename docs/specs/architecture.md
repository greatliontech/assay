# Assay: Module Architecture, Purity, and Execution Model

`github.com/greatliontech/assay` is a single-module, standard-library-only Go property-based testing library owning counterexample generation, stateful actuation, judgment, deterministic minimization, finite exhaustion, coverage and health diagnostics, and explicit reproduction.

**production package** (term): Any non-test public or internal Go package compiled into consumers of `github.com/greatliontech/assay`.

**trial goroutine** (term): The dedicated goroutine executing one property trial body and its registered per-trial cleanups.

## Module Boundaries and Dependency Graph

**REQ-arch-packages** (structural): The module `github.com/greatliontech/assay` MUST require Go 1.25 or newer under Apache License 2.0 with zero non-standard-library dependencies and expose exactly two public packages forming a strict directed acyclic graph with zero unexported return types on any exported function or method:

- **root**: Root package `assay` owns the runner (`Check`, `MakeFuzz`, `AssertShrinks`), trial context (`TB`, `T`), `Stats`, `FormatValue`, generators, options, `Fraction`, and the typed model-based state-machine driver (`Driver`, `NewDriver`, `Op*`, `WithInvariant`, `Plan`, `Step`, `Call`, `DriverStats`), exporting zero law types.
- **law**: Package `assay/law` imports only root `assay` and the Go standard library (zero `internal/` imports), acting as a pure public consumer of root `assay`.

## Static and Runtime Purity

**REQ-arch-purity** (structural): Every production package MUST maintain strict static and runtime purity across all exported and internal code paths:

- **no-init-or-vars**: Contains zero `init()` functions and zero non-blank (`name != "_"`) package-level `var` declarations across `assay/law` and all `internal/` packages, and in root `assay` permits solely the unexported `(*testing.T).Cleanup`-evicted active-`*testing.T` scope guard enforcing at most one `Check` or `AssertShrinks` invocation per live `*testing.T` scope, using constants, value-returning helpers, and typed errors everywhere else.
- **no-ambient-runtime**: Imports neither `flag`, `time`, `CGO`, nor `unsafe`, performs zero wall-clock reads, performs zero `testing.Short()` reads, holds zero cross-test persistent global state or global `sync.Once` caches (tracking only non-teardown live `*testing.T` scopes with `t.Context() != nil && t.Context().Err() == nil` and evicting each tracked scope upon `t.Cleanup` so zero entries outlive active tests and seed derivation, choice generation, shrinking, and `testing/synctest` execution remain stateless), and performs zero unsolicited filesystem reads or writes (never writing or scanning ambient failfiles or cache databases).

## Concurrency and Bubble Isolation

**REQ-arch-concurrency** (invariant): Every constructed `*Gen[V]`, `*Driver[M, S]`, `*UnitOp[M, S]`, `*InputOp[M, S, In]`, `assay/law` comparison function (`Diff`, `ErrDiff`), and `assay/law` property function MUST remain immutable after construction (defensively cloning caller-owned slices at construction time and lazily memoizing `Deferred` via panic-safe per-instance atomic pointer and mutex synchronization so panicking or nil-returning callbacks never poison subsequent calls) and execute safely without data races under `-race` when shared concurrently across parallel tests and concurrent `Check` calls.

**REQ-arch-synctest** (invariant): Every `Check` invocation MUST execute safely inside a `testing/synctest.Test` bubble without deadlocking fake-clock advancement or leaking goroutines past bubble teardown:

- **tb-calls**: Invokes neither `t.Run`, `t.Parallel`, nor `t.Deadline()` on `assay.TB`.
- **durable-join**: Synchronizes each trial goroutine solely through bubbled channel operations that block durably, joining every trial worker goroutine to completion before `Check` returns.

## Scope Discipline

**REQ-arch-scope** (structural): The public API MUST remain confined strictly to counterexample generation, stateful actuation, judgment, deterministic shrinking, finite exhaustion, coverage and health diagnostics, and explicit replay, omitting reflection-based auto-generation, output-value custom shrinkers, regex-to-generator DFA compilers, ambient failfile databases, exported replay-token Go functions, imperative branch-local coverage gates evaluated after draws or driver execution (confining `(*T).RequireReached` strictly to the deterministic pre-draw, pre-driver trial prologue for composable `func(*T)` constructors), serialization-framework adapters, assertion DSLs, and fake async schedulers.
