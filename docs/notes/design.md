# Assay — Design & Architecture Notes

> Free-form living design notebook capturing the first-principles architecture,
> settled design decisions, API surface, and open items before authoring the
> canonical stipulator specification.
>
> **Brand note:** Primary name is `assay` (`github.com/greatliontech/assay`,
> env prefix `ASSAY_*`). Secondary candidate `refute` is kept open until first
> public push / module publication.

---

## 1. Guiding Principles

1. **Counterexample Lifecycle Only:** Own generation, actuation/driving,
   judgment, minimization, and reproduction — nothing else. No assertion DSLs,
   no AST/structural linters (`anneal` / `stipulate/structural`), no runtime
   DST fault/schedule exploration (`godst` L4), no process/GC/trace harnesses
   (`toolcore/testkit`), no async fake schedulers, no benchmarks or mutation
   engines.
2. **First for `greatliontech`, Second General-Purpose Go:** Every invariant
   demanded by serious verification — zero dependencies, zero `init()` side
   effects, zero mutable globals, zero unsolicited disk writes, deterministic
   verification, fail-closed verdicts — is equally a win for general-purpose
   Go adoption. Downstream verification tools (`stipulator`, `phage`, `anneal`)
   recognize a minimal frozen runner surface without leaking tool-specific
   hooks into `assay`'s public API.
3. **Minimal API, Zero Footguns:** Collapse redundant runners and pre-generics
   API sprawl wherever unified physics makes the surface simpler, while
   refusing shortcuts that introduce compile-time, state-aliasing, fail-open,
   or lexical-capture traps (such as `nil`-overloaded generators, mutable
   template pointers, imperative coverage assertions behind branches, `Skip`
   vs. `Discard` confusion, or mutable model capture inside SUT executors).
4. **Zero-Global Purity:**
   - Zero `init()` functions.
   - Zero `flag.CommandLine` registrations (never breaks `go test ./...` in
     mixed repos; opt-in `flags := assay.RegisterFlags(fs)` returns an
     explicit `*FlagConfig` handle passed via `flags.Option()` so zero package
     globals exist).
   - Zero mutable package globals or lazy `sync.Once` global caches.
   - Runtime configuration read lazily inside execution via `ASSAY_*`
     environment variables and explicit per-call options.
5. **100% Pure Stock Go, Zero-Dep Core:**
   - Toolchain floor: `go 1.25` (provides `testing/synctest`, `t.Context()`,
     `t.Output()`, `math/rand/v2`, `iter`).
   - Root module `github.com/greatliontech/assay` depends strictly on the Go
     standard library (zero `require` lines).
   - License: Apache License 2.0 (clean-room implementation).

---

## 2. Engine Architecture

### 2.1 Typed Choice-Sequence + Span-Tree IR
Clean-room engine built on a **typed Choice-Sequence + Span-Tree IR** rather
than an untyped flat bitstream:

- **Six typed primitive choice operations**, each carrying its exact legal
  domain, branching factor, distribution mode, and shrink target:
  1. `Bool(p float64)` — draws `true` with probability `p`, always shrinks
     `true → false` (structurally eliminating inverted-shrink integer gates).
  2. `Int(min, max, target int64, dist)` — explicit `Biased` (boundaries,
     zero, extremes, small values) vs. `Uniform` distribution and explicit
     shrink target.
  3. `Uint(min, max, target uint64, dist)` — full unsigned 64-bit range plus
     `Frac()` (`[0, 1)` uniform fixed-point shrinking toward `0`) and
     `ScaleFrac(frac, n)`.
  4. `Float(min, max float64, flags)` — finite by default; opt-in subnormals,
     plus opt-in NaN / Inf on unbounded floats, shrinking directly on IEEE-754
     float semantics.
  5. `Bytes(minLen, maxLen int, alphabet, lenDist)` — atomic byte/rune-slice
     choice with `SmallLen`, `BoundaryLen` (`0, 1, 15, 16, 63, 64, 255, 256,
     4096, max`), and `UniformLen` distributions, shrinking lengths, chunks,
     and elements directly without per-byte tape bloat.
  6. `Choice(weights []uint32)` — weighted categorical index `[0, n)` that
     always shrinks toward index `0`.
- **Hierarchical `Span` tree nodes:**
  - `SpanCollection` / `SpanElement` / `SpanAction`: structural chunk-first
    `ddmin` deletion, binary-search length reduction, prefix/suffix trim,
    element dedup, and adjacent swap without offset misalignment.
  - `SpanRecursive` (`Deferred` ASTs, trees, protos, DAGs): **subtree
    lifting** (replacing a parent recursive node directly with a type-compatible
    child subtree in one shrink step).

### 2.2 Unified `ChoiceTree` Prefix Trie
One search and exhaustion kernel powers every `assay.Check` run:
- Tracks executed choice sequences in a bounded prefix trie: completed trial
  leaves are marked `exhausted`, and an internal finite node propagates
  `exhausted` bottom-up whenever all $k$ of its children are themselves
  `exhausted`.
- **Default `AUTO` mode (`assay.Check(t, prop)`):** runs boundary phase +
  deduped deterministic biased-random walks sampling only unexhausted
  branches. Guarantees zero duplicate trials, automatically completes tiny
  finite spaces early (`Stats.Exhausted = true`), prunes already-proven
  trivial subtrees (e.g., an empty-input arm) so remaining budget explores
  unexplored subtrees, and avoids DFS corner-trapping on medium finite spaces.
- **Strict fail-loud proof mode (`assay.Check(t, prop, assay.MustExhaust(maxCases))`):**
  runs the exact same `ChoiceTree` until `root.exhausted == true`, failing
  loud on any unbounded choice or if the tree has not exhausted at `maxCases`.
- **Coverage-gate semantics under `ChoiceTree`:**
  - Because `ChoiceTree` never repeats an exhausted finite subtree (e.g., a
    single-state `"empty"` arm drops to `1/N` share), finite/prunable regimes
    are asserted with `assay.RequireReached(label)` (at least 1 hit), while
    `assay.RequireCoverage(label, pct)` targets large unexhausted regimes
    (evaluating over the exact finite space when `Stats.Exhausted == true` and
    enforcing minimum passing-trial thresholds otherwise).
  - Coverage gates are declarative `Check` options (registered upfront before
    trial 1), never imperative methods on `*assay.T` that could silently fail
    open behind an unreached `if` branch or early `Discard`.

### 2.3 Deterministic Shrinking, Swarm, Targeted PBT & `HealthCheck`
- **Deterministic step-budget shrinking:** bounded by `WithShrinkTrials(n)`
  with zero `time.Now()` checks inside the shrink loop — bit-for-bit
  reproducible across host speeds, `-race`, CI load, and `testing/synctest`
  bubbles.
- **Verdict-site failure identity:** anchored to call-site `(file, line)` of
  the first `Error`/`Fatal` (respecting `t.Helper()`) or panic `(func, line,
  type)`, or an explicit `t.Verdict(class)` tag — never formatted error text,
  so idiomatic `t.Fatalf("got %v, want %v", got, want)` shrinks cleanly.
  Replay determinism is verified once at shrink convergence rather than
  doubling every accepted shrink trial.
- **Swarm testing (`WithSwarm()` on `Check` / `DriverConfig.Swarm`):**
  per-trial enabled-subset bitmask drawn inside the Choice IR for `Driver`,
  `OneOf`, and `Weighted` so large grammars and state machines explore focused
  operation subsets cleanly and shrink the active subset alongside the
  workload.
- **Targeted / hill-climbing PBT (`t.Target(score, label)`):** deterministic
  Choice-IR hill-climbing mutating high-scoring sequences to push scalar
  metrics (tree height, conflicts, nesting depth, cache pressure) to extremes,
  at zero cost when unused.
- **Runtime `HealthCheck`:** fails loud on excessive `Filter`/`Discard`
  rejection rates, degenerate constant diversity under non-trivial sampling,
  or non-deterministic counterexample replay.

### 2.4 Lifecycle, Seeding & Counterexample Replay
- **Deterministic by default:** `seed = hash(callerFunc, t.Name())` (package +
  function + subtest identity, line-number-independent), preceded by a
  structured boundary phase covering each generator's documented boundary set.
- **Explicit exploration regime:** `ASSAY_SEED=random`, `ASSAY_CHECKS=N`, and
  `MakeFuzz` (`go test -fuzz`, decoding `[]byte` directly into typed choices).
- **Fail-closed lifecycle:**
  - Never silently passes early when `t.Deadline()` approaches; runs all
    requested trials or fails closed if an explicit time-budgeted sweep misses
    its minimum trial floor (`WithTimeBudget` + `WithMinChecks`).
  - Per-trial `t.Cleanup` runs LIFO **before** the trial's pass/fail verdict is
    judged (in both search and shrink phases); nonfatal `t.Error` inside
    `Cleanup` falsifies the trial.
  - Native `testing/synctest` compatibility: never calls or type-asserts
    `t.Run`, `t.Parallel`, or `t.Deadline()` on the passed `assay.TB` /
    `*testing.T`, and makes zero `time.Now()`/`time.Since()` calls during
    default runs or shrinking (consulting the clock only when an explicit
    time-budgeted sweep is opted into).
  - General stock-Go eager reproducer flush (`WithEagerRepro` /
    `ASSAY_EAGER_REPRO=1`) emits the active trial's replay token and drawn
    summary before risky process-fatal execution (`godst` wedges, `unsafe`,
    `mmap`, `cgo`).
- **Zero disk failfiles & clean replay split:**
  - Never writes or scans ambient `testdata/` failfiles.
  - **Ephemeral 1-trial local debugging:** strictly via env-only
    `ASSAY_REPLAY="assay1:..."` printed on failure (re-runs only the single
    minimized case in milliseconds, failing loud on version or choice-shape
    mismatch). Deliberately **no** exported `assay.Replay(...)` Go function so
    fragile choice-sequence tokens cannot be committed as fake unit tests.
  - **Durable regression pins:** plain named Go unit tests or draw-free typed
    `driver.Replay(t, &m, s, ...)` command lists copy-pasted from failure
    output. *(An opt-in external local failure DB outside the repo tree is
    deferred until concrete demand emerges; the versioned token format does not
    foreclose it.)*

---

## 3. Public API Surface & Package Layout

### 3.1 Package Layout
- **`github.com/greatliontech/assay`** *(root module, stdlib-only, zero
  `require` lines)*: runner, trial context, generators, stateful driver,
  equality seam.
- **`github.com/greatliontech/assay/law`** *(subpackage in root module)*:
  composable algebraic and differential property builders returning
  `func(*assay.T)`.
- **`github.com/greatliontech/assay/assayproto`** *(nested submodule
  `assayproto/go.mod`, requiring `google.golang.org/protobuf` — distinct
  package name avoiding collision with `google.golang.org/protobuf/proto`)*:
  `protoreflect`-driven opaque-API Edition 2023/2024 message generator
  (`assayproto.Message[M](opts...)`) with bounded recursion and per-field
  overrides, plus `proto.Equal`-backed `assayproto.Diff[M]()`.
- **Head-to-head benchmark submodule (`bench/go.mod`):** isolated internal
  submodule depending on `assay` and `pgregory.net/rapid@v1.3.0` so the
  differential shrink benchmark suite never pulls third-party dependencies
  into root `assay/go.mod`.

### 3.2 Runners, Options & `Stats` (Root `assay`)
- **`assay.Check(t assay.TB, prop func(*assay.T), opts...) Stats`** — the sole
  universal property runner, returning structured `Stats` (ignored when unused;
  carries `Checks`, `Discards`, `Exhausted`, `Events`, and aggregated
  per-command `Driver` execution/rejection/fallback counts across all
  `driver.Run` phases in the property).
  - Core options: `WithChecks(n)`, `WithSeed(s)`, `WithShrinkTrials(n)`,
    `MustExhaust(maxCases)`, `WithSwarm()`, `WithEagerRepro()`,
    `WithTimeBudget(d)`, `WithMinChecks(n)`, `RequireReached(label)`,
    `RequireCoverage(label, pct)`, and `flags.Option()`.
- **`assay.MakeFuzz(prop)`** — Go native `(*testing.F).Fuzz` bridge.
- **`assay.AssertShrinks(t, gen, faultPred, isMinimal, opts...)`** — concise
  generator shrink-monotonicity meta-test.
- **`assay.RegisterFlags(fs *flag.FlagSet) *FlagConfig`** — strictly opt-in
  flag binding returning an explicit handle (`flags.Option()`) with zero
  package globals.

### 3.3 Trial Context (`*assay.T` & `assay.TB`)
- **`assay.TB`:** common interface satisfied natively by `*testing.T`,
  `*testing.B`, `*testing.F`, and `*assay.T` (`Helper`, `Name`, `Context`,
  `TempDir`, `Cleanup`, `Output`, `Log`, `Logf`, `Error`, `Errorf`, `Fatal`,
  `Fatalf`, `Fail`, `FailNow`, `Failed`). `*assay.T` does **not** embed
  `*testing.T` and deliberately omits `Skip`/`Skipf`/`SkipNow`.
- **Property-specific methods on `*assay.T`:** `Verdict(class)`,
  `Discard(reason)`, `Event(name)`, `Classify(label, hit)`, `Target(score,
  label)`, `OnFailure(fn func() string)`.

### 3.4 Generators (`*assay.Gen[V]` & `gen.Draw(t, label)`)
- **Drawing:** single method `gen.Draw(t *T, label string) V` (`""`
  auto-numbers inside helper combinators).
- **Integers & fractions:** `Int[I]()`, `Range(min, max, opts...)`
  (`Uniform()`, `ShrinkTo(target)`), `Frac()`, `ScaleFrac(frac, n)`. Supports
  signed, unsigned, and user-defined integer types via `~` type constraints;
  `IntOption`, `FloatOption`, and `FloatRangeOption` are distinct non-generic
  option interfaces so shared options (`Uniform()`, `WithSubnormal()`) return
  concrete types implementing only their valid target interfaces without
  explicit type arguments while keeping `ShrinkTo`, `WithNaN`, and `WithInf`
  compile-time isolated (`ShrinkTo` validates sign/range compatibility with
  `[min, max]` loudly at generator construction).
- **Booleans:** `Bool()`, `Chance(p)` (always shrinks `true → false`).
- **Floats:** `Float[F](opts...)` (finite by default; opt-in `WithNaN()`,
  `WithInf()`, `WithSubnormal()`) and `FloatRange(min, max, opts...)`
  (strictly finite values within `[min, max]`, supporting `Uniform()` and
  `WithSubnormal()`).
- **Bytes & strings:** `Bytes(minLen, maxLen, opts...)` (`SmallLen()`,
  `BoundaryLen()`, `UniformLen()`), `String(minLen, maxLen, opts...)`
  (`UTF8()`, `ASCII()`, `AdversarialUTF8()`).
- **Collections:** `Slice(elem, min, max)`, `UniqueSlice(elem, min, max)`,
  `UniqueSliceBy(elem, min, max, keyFn)`, `MapOf(k, v, min, max)`,
  `Perm(items)`. Explicit bounds required everywhere.
- **Composition & recursion:** `Just(v)`, `Sample(vals...)`, `OneOf(gens...)`,
  `Weighted(Alt(w, g)...)` (all shrinking toward index `0`), `Map(gen, fn)`,
  `Custom(fn)`, `Deferred(fn)`, `gen.Filter(pred)`.

### 3.5 Stateful `Driver[M, S]` & Typed Commands
- **Explicit 4-constructor split** (strictly non-nil `genFn` — no `nil`
  overloading; airtight lexical isolation keeping `*M` out of `execFn` scope;
  zero `struct{}` boilerplate):
  - `Command(name, modelFn, execFn)` — no input, void; chainable
    `.Weight(w).Pre(fn)`; literal replay via `cmd.Call()`.
  - `ResultCommand(name, modelFn, execFn)` — no input, typed outcome `Out`
    passed directly into `execFn(t, s, want)` (so `execFn` performs any
    outcome check via `DiffFunc` or domain logic — `Driver` never runs
    `reflect.DeepEqual` on `Out`); chainable `.Weight(w).Pre(fn)`; literal
    replay via `cmd.Call()`.
  - `InputCommand(name, genFn, modelFn, execFn)` — drawn input `In`, void;
    chainable `.Weight(w).Pre(fn).Format(fn)`; literal replay via
    `cmd.Call(in)`.
  - `InputResultCommand(name, genFn, modelFn, execFn)` — drawn input `In`,
    typed outcome `Out` passed directly into `execFn(t, s, in, want)` (no
    implicit `reflect.DeepEqual`); chainable `.Weight(w).Pre(fn).Format(fn)`;
    literal replay via `cmd.Call(in)`.
- **Shrink-stable mechanics:** model-only preconditions, full-grammar weighted
  `Choice(weights)` + bounded rejection + deterministic draw-free
  declaration-order fallback inside atomic `SpanAction` nodes, optional
  `Swarm: true`, per-command execution/rejection/fallback counts aggregated
  into `Stats`.
- **Unified execution over one grammar:**
  - `driver.Run(t, &m, s)` inside `assay.Check` (supports drawn initial config,
    joint config+sequence shrinking, multi-phase crash/reopen tests, and
    bounded exhaustive model checking under `MustExhaust`).
  - `driver.Property(newModel, newSUT)` returning `func(*assay.T)` for
    one-line zero-config state machines inside `assay.Check`.
  - `driver.GenSteps(newModel, maxSteps)` taking a fresh model constructor
    `func() M` and returning `*assay.Gen[[]Step[M, S]]` (zero cross-trial
    state aliasing) for pre-drawn shrinkable workloads (e.g., passed into
    `godst` `simulation.RunWith`/`ExploreWith`).
  - `driver.Replay(t, &m, s, steps...)` for draw-free, copy-pasteable literal
    regression tests (`cmd.Call(...)`).

### 3.6 Equality Seam & `assay/law`
- **Equality seam (root `assay`):**
  ```go
  type DiffFunc[V any] func(got, want V) string // "" means equal
  ```
  with zero-dep built-ins `Equal[V comparable]()`, `Equaler[V interface{
  Equal(V) bool }]()`, `BytesEqual()`, `SlicesEqual[E comparable]()`, and no
  implicit `reflect.DeepEqual` default. Callers using `go-cmp` adapt `cmp.Diff`
  with a one-line closure (`func(got, want V) string { return cmp.Diff(want,
  got) }`).
- **`assay/law` composable builders (`func(*assay.T)`):**
  - Codec laws: `RoundTrip`, `Canonical`, `OrderPreserving`,
    `TrailingGarbageRefused` (whole-buffer `Decode`), `PrefixFree`
    (self-delimiting `DecodePrefix`), `MalformedRefusal`.
  - Differential oracle: `Differential` (compares both values via `DiffFunc`
    and error classes).
  - Algebraic laws: `TotalOrder`, `Idempotent`.

---

## 4. Explicitly Rejected Patterns

- Reflection / type-based auto-generation (`testing/quick`, `Make[V]`,
  `Arbitrary` typeclasses).
- Output-value custom shrinkers (`QuickCheck` / `gopter` `Shrinker`).
- Regex-to-generator DFA compilers in core (`StringMatching`).
- Ambient disk failfile databases and `init()` global flag registration.
- Exported token-replay Go APIs (`assay.Replay(t, token, prop)`).
- Imperative coverage-gate registration inside property bodies (fail-open if
  placed behind an unreached branch).
- Method-reflection state machines (`StateMachineActions`, decorator magic).
- Built-in assertion DSLs and fake async schedulers.

---

## 5. Testing, Verification Boundaries & Adoption Gate

### 5.1 Four-Tier Non-Circular Bootstrapping Strategy (Zero `testing/quick`)
1. **Tier 1 — Vanilla `go test` ground-truth oracles & spy `assay.TB`:**
   - **Spy `assay.TB` harness:** exercises `assay.Check` with paired positive
     and negative controls (verifying exact verdict-site identity, LIFO
     `Cleanup`-before-verdict ordering, `ASSAY_REPLAY` token emission and
     fail-loud mismatch rejection, and shrink bounds).
   - **`ChoiceTree` brute-force oracle:** compares `ChoiceTree` (`AUTO` and
     `MustExhaust`) against an independent recursive enumerator over small
     branching/dependent/discarding trees for exact leaf-set equality, zero
     duplicates, exact `Stats.Exhausted`, and fail-loud budget overflow.
   - **Distribution, boundary & structural gates:** deterministic
     `math/rand/v2`-checked boundary hits (`MinInt64`/`MaxInt64`/`MaxUint64`,
     `-0.0`/`NaN`/`Inf`/subnormals, `BoundaryLen`), chi-squared checks on
     `Chance(p)`/`Weighted`/`Uniform`, monotonic shrink proofs (`ScaleFrac`,
     `Bytes`, `SpanRecursive` subtree lifting), an AST purity gate proving
     zero `init()` functions, zero `flag.CommandLine` references and zero
     top-level `flag.*` global-registration/parse calls (allowing only
     explicit `*flag.FlagSet` receiver methods inside `RegisterFlags`), zero
     mutable package globals, zero filesystem writes, and zero
     `time.Now()`/`time.Since()` calls in default search/shrink paths
     (confining clock reads to the explicit `WithTimeBudget` path), plus
     `testing/synctest.Test` proofs of zero `t.Deadline()`/`t.Run()`/`t.Parallel()`
     panics and zero goroutine leaks or bubble-clock deadlocks.
   - **Stdlib `testing.F` fuzzing:** fuzzes the `"assay1:..."` token decoder
     and `MakeFuzz`'s byte-to-choice decoder for crash-freedom and bounded
     memory.
2. **Tier 2 — Self-hosted `assay.Check`:** once Tier 1 proves the Choice IR,
   `ChoiceTree`, and shrinker, higher layers (`Driver`, `Swarm`, `t.Target`,
   `assay/law`, `UniqueSlice`, `MapOf`, `Perm`) are tested with `assay.Check`
   itself, always paired with negative controls via the spy `TB` harness.
3. **Tier 3 — Isolated `bench/go.mod` head-to-head gate vs. `pgregory.net/rapid@v1.3.0`:**
   before adopting `assay` in any consumer repository, the shrinker must match
   or beat `pgregory.net/rapid@v1.3.0` on both minimized counterexample size
   and shrink latency across 15–20 real fault-injected properties lifted from
   `protoc-go`, `dns`, `spinedns`, `yaml-go`, and `phage`.
4. **Tier 4 — Mutation probing (`phage` / `gomutant`):** mutate `ChoiceTree`
   propagation, shrink passes, `Cleanup` ordering, `HealthCheck`, and `Driver`
   arm stability to confirm every testable invariant kills real faults and
   eliminate self-hosting blind spots.

### 5.2 Ecosystem Boundaries
- **`stipulator`:** adopt `stipulator` in this repo from Day 1 when authoring
  the canonical spec; upstream `stipulator` needs only one selector
  recognition entry (`assay.Check`, plus `*testing.F` via `MakeFuzz`).
- **`godst` L4 (`testing/simulation`):** owns runtime fault orchestration and
  `(Faults, schedule)` shrinking; `assay` stays 100% stock Go.
- **Freshness (`phage/fresh`) & static hygiene (`anneal`):** designed cleanly
  downstream after `assay`'s own first-principles contract settles.

---

## 6. Remaining Open Items

1. **Final brand lock (`assay` vs. `refute`):** lock before publishing remote
   or freezing module import paths.
2. **Canonical spec authoring:** translate these notes into a stipulator
   specification under `docs/specs/` (with `.stipulator/manifest.textproto`)
   once ready to begin implementation.
