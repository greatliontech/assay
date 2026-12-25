# Assay — First-Principles Design & Architecture Notes

> Settled first-principles architecture and complete public API surface for
> `github.com/greatliontech/assay` (env prefix `ASSAY_*`, replay token prefix
> `"assay1:"`) prior to authoring the canonical specification under
> `docs/specs/`.

---

## 1. Guiding Principles

1. **Counterexample Lifecycle Only:** Own generation, stateful actuation,
   judgment, minimization, and reproduction — nothing else. No assertion DSLs,
   no AST/static linters, no runtime fault/schedule simulators, no async fake
   schedulers, no serialization-framework adapters, no benchmarks, and no
   mutation engines.
2. **Full Surface Upfront, Zero Consumer Leakage:** Design the complete,
   general-purpose Go verification surface from first principles. Every
   invariant required for serious verification — zero dependencies, strict
   zero-`var` purity, zero wall-clock dependence, zero unsolicited disk I/O,
   deterministic verification by default, fail-closed verdicts, and a minimal
   frozen runner surface (`assay.Check` + `assay.MakeFuzz`) — stands on its own
   merits with zero downstream tool hooks or consumer-specific adapters.
3. **Minimal Orthogonal Surface, Zero Footguns:** Split cleanly into three
   orthogonal packages (`assay`, `assay/law`, `assay/state`) with compile-time
   option safety and zero silent-weakening or state-aliasing traps (no `nil`
   generator overloading, no mutable model capture in SUT executors, no
   imperative coverage assertions behind branches, no `Skip` vs. `Discard`
   confusion, and no silent `testing.Short()` trial reduction).
4. **Strict Purity (Zero Globals, Zero `init`, Zero `flag`, Zero `time`):**
   - Zero `init()` functions across the repository.
   - Zero non-blank (`name != "_"`) package-level `var` declarations across all
     production packages (use `const`, value-returning array helpers, and
     typed/const errors).
   - Zero `flag` imports and zero `testing.Short()` reads; runtime
     configuration enters exclusively via lazy `os.LookupEnv` (`ASSAY_*`,
     injectable via `WithEnv`) and explicit per-call options.
   - Zero `time` imports and zero `time.Now()`/`time.Since()` calls anywhere in
     production code.
   - Zero mutable globals, zero `sync.Once` global caches, and zero unsolicited
     filesystem reads or writes.
5. **100% Pure Stock Go, Single Zero-Dep Module:**
   - Toolchain floor: `go 1.25` (provides `testing/synctest`, `t.Context()`,
     `t.Output()`, `math/rand/v2`, `iter`).
   - Single module `github.com/greatliontech/assay` depending strictly on the
     Go standard library (zero `require` lines).
   - License: Apache License 2.0 (clean-room implementation).

---

## 2. Engine Architecture

### 2.1 Typed Choice-Sequence + Span-Tree IR
Clean-room engine over a **typed Choice-Sequence + Span-Tree IR** rather than
an untyped flat bitstream:

- **Six typed primitive choice operations**, each exposing exact legal domain,
  distribution mode, shrink target, ordered boundary table, and exact
  cardinality `Card() (uint64, bool)` (`ok == false` on `uint64` overflow —
  explicitly guarding `uint64(max) - uint64(min) == math.MaxUint64` before
  `+1` — or on continuous `Float` under `MustExhaust`):
  1. `Bool(p float64)` — draws `true` with probability `p` (`0 <= p <= 1`).
     For `0 < p < 1`, legal domain is `{false, true}` (`Card() == 2`), always
     shrinking `true → false` (structurally eliminating inverted-shrink integer
     gates). Degenerate endpoints `Bool(0)` and `Bool(1)` are deterministic
     singletons `{false}` and `{true}` (`Card() == 1`, shrink target equal to
     the sole legal value; `Chance(0)`/`Chance(1)` emit `0` primitive choices,
     matching `Choice(weights)`'s zero-weight exclusion so neither `ChoiceTree`
     nor shrinking nor `MakeFuzz` ever emits a probability-0 outcome).
  2. `Int(min, max, target int64, dist)` — explicit `Biased` (boundaries,
     zero, extremes, small values) vs. `Uniform` distribution; default shrink
     target `clamp(0, min, max)`.
  3. `Uint(min, max, target uint64, dist)` — full unsigned 64-bit range;
     default shrink target `min`.
  4. `Float(min, max float64, bits uint8, flags)` — explicit IEEE-754 width
     (`bits` is `32` or `64` so `float32` subnormals and ULP spacing are exact
     without `float64` duplicate collisions); finite by default; opt-in
     subnormals (`Float` and `FloatRange`), plus opt-in NaN / Inf (`Float`
     only). Maps the active legal domain via an $O(1)$ order-preserving **dense
     legal-rank bijection** `[0, legalCount)` — collapsing both
     `(1<<mantissaBits)-1` subnormal holes when `WithSubnormal()` is off,
     clamping `FloatRange` endpoints inward to the legal subset, and packing
     enabled finite values (with `-0.0` distinct from `+0.0`) plus enabled
     `±Inf` and one canonical `NaN` contiguously with zero holes. All bound
     validation (`minRank > maxRank`), `-0.0 → +0.0` and `NaN → 0.0` probes,
     exact-integer and exponent/mantissa precision-halving probes at the active
     `bits` width, and shrink binary search operate strictly within the dense
     legal-rank interval `[minRank, maxRank]` toward target
     `clampRank(rank(+0.0), minRank, maxRank)` (resolving to `-0.0` when
     `max == -0.0`, and skipping any candidate outside `[minRank, maxRank]`).
  5. `Bytes` / `Runes` — split raw byte sequences (`[]byte`, length in bytes,
     covering arbitrary and malformed UTF-8) vs. valid-UTF-8 rune sequences
     (`string`, length in runes, strict `utf8.ValidString` invariant), sharing
     one generic sequence-shrinking engine (length binary search, chunk `ddmin`
     deletion, element shrink toward target `alphabet[0]` / `'a'` / `0`,
     element dedup, adjacent swap) and shared length distributions (`SmallLen`
     default, `BoundaryLen`, `UniformLen`) without per-element tape bloat or
     UTF-8 corruption.
  6. `Choice(weights []uint32)` — weighted categorical index `[0, n)` that
     always shrinks toward index `0`; zero-weight arms are never selected while
     preserving fixed full-grammar indices.
- **Hierarchical `Span` tree nodes:**
  - `SpanDraw`: wraps each top-level `Draw` / `Custom` scope for hierarchical
    failure rendering and isolated span boundaries.
  - `SpanBranch`: wraps the chosen arm of `OneOf` / `Weighted` so switching an
    arm during shrinking discards the old arm's isolated choice subtree and
    defaults the new arm's choices without shifting sibling spans.
  - `SpanCollection` / `SpanElement` / `SpanAction`: stores explicit collection
    length `n` updated atomically on `ddmin` chunk deletion, binary-search
    length reduction, prefix/suffix trim, element dedup, and adjacent swap
    (backing `Slice`, `DepSlice`, `UniqueSlice`, `UniqueSliceBy`, `MapOf`, and
    `assay/state` sequences).
  - `SpanSubslice`: wraps `Subslice`'s `(len, Knuth-S skip_coins...)` choices
    so the shrinker operates directly on the selected index set
    $S \subseteq [0, n)$ (`ddmin` chunk deletion, binary-search length
    reduction, prefix/suffix trim down to $|S'| \ge \min$, and leftward index
    shift toward `0..k-1`) and deterministically re-encodes each shrunk subset
    $S'$ into its canonical Knuth Algorithm S choice tape.
  - `SpanRecursive` (`Deferred` ASTs, trees, DAGs): automatic nesting-depth
    tracking (biasing `OneOf`/`Weighted` toward its lowest-index
    positive-weight arm — normally index `0` — as depth increases so
    fixed-point grammars do not blow the stack) and two-tier **subtree
    lifting** matching same `*Gen[V]` identity first, then same Go type `V`
    (handling both fixed-point and explicit-`depth` generators in one shrink
    step).
- **Two distinct replay semantics over the Span-Tree IR:**
  1. **Strict fail-loud replay (`ASSAY_REPLAY`):** every recorded choice op,
     type, domain containment, and span structure must match verbatim; any
     divergence fails loud immediately. Tokens carry a `complete` vs. `prefix`
     flag:
     - `complete` tokens (trial ran to normal completion, e.g., non-fatal
       `Error`) fail loud on any mismatch, any draw past EOF, any non-failing
       premature exit leaving unconsumed surplus choices, or any `t.Discard`
       (if a failure/panic aborts early, report that failure directly).
     - `prefix` tokens (recorded on early `Fatal`/`FailNow`/`Discard`/`panic`
       abort — including a `t.Discard` after an earlier non-fatal
       `t.Error`/`t.Fail`, whether in the test body, inside
       `Filter`/`UniqueSlice`/`UniqueSliceBy`/`MapOf`/`state.Driver`, or in
       `t.Cleanup` — or on `t.FlushRepro()`) enforce verbatim choice and span
       matching up to prefix EOF, failing loud on any mismatch, any `t.Discard`
       while recorded prefix events remain unconsumed (unless a prior failure
       already occurred, which is reported directly), or any non-failing
       premature return before consuming the recorded prefix (while reporting
       any failure/panic before EOF directly). Once the recorded prefix is
       consumed verbatim without replay divergence (at or after prefix EOF,
       regardless of any non-fatal `t.Error`/`t.Fail` already recorded), strict
       span-structure matching ends so still-open enclosing spans at prefix EOF
       can close normally, and execution past EOF continues deterministically
       via seeded-PRNG draws (seeded from the deterministic test seed, with
       bounded span-rewinding local retries for
       `Filter`/`UniqueSlice`/`UniqueSliceBy`/`MapOf` without `ChoiceTree`
       marking/exhaustion); a `t.Discard` at or after prefix EOF returns
       cleanly without failing the fixed replay (while still preserving any
       prior `t.Error`/`t.Fail` under `Fail/Panic > Discard > Pass`).
  2. **Span-isolated adaptive replay (shrinking & `t.Target` mutations):** each
     Span holds its own self-contained choice subtree; when a `SpanBranch` arm
     switches or a deleted `DepSlice` element narrows a downstream bound,
     replaced spans discard their old subtree and default new draws to shrink
     targets, narrowed integer/float dense-rank bounds clamp monotonically into
     the legal interval, `Choice(weights)` clamps onto a non-zero-weight arm
     (highest `j <= idx` with `weights[j] > 0`, else first non-zero arm —
     except during `assay/state` `SpanAction` shrink replay, which intercepts
     ineligible recorded ops with `weights[idx] == 0` to skip and prune the
     step and decrement the enclosing `SpanCollection` length `n` per §2.3 #5
     so the shrunk tape stays canonical for strict `ASSAY_REPLAY`), surplus
     choices within a span are trimmed, and missing choices default to shrink
     targets — never desynchronizing sibling spans.

### 2.2 Unified `ChoiceTree` Patricia Prefix Trie
One search and exhaustion kernel powers every `assay.Check` run:
- **Path-compressed (Patricia) prefix trie:** collapses single-child linear
  choice tails into one leaf slice, splitting only at branch points ($\le N - 1$
  internal nodes for $N$ trials regardless of draw depth). In `AUTO` mode, any
  individual non-enumerable `Bytes`/`String` choice exceeding `256` bytes is
  keyed by its collision-resistant SHA-256 digest (persisting as the key when a
  leaf splits into an internal `value-set` node) so memory stays bounded under
  high `ASSAY_CHECKS` sweeps without false merges. Completed leaves (both
  passing and discarded) are marked `exhausted`; internal finite nodes
  propagate `exhausted` bottom-up when all finite children are `exhausted`.
- **Exact unexhausted sampling across all 6 primitives:**
  - Small-arity nodes (`Bool`, `Choice`, small `Int`/`Uint` ranges): sample
    directly over remaining unexhausted weight.
  - Large `Int`/`Uint` ranges and dense `Float` legal-rank ranges: track
    disjoint exhausted intervals over `[minRank, maxRank]` for $O(\log m)$
    collision-free stepping without rejection spin (making excluded subnormals
    unrepresentable and exhausting narrow ranges like `[+0.0, +SmallestNormal]`
    in exact `2` trials in `AUTO` with zero duplicates).
  - `Bytes`/`Runes`: modeled in `ChoiceTree` as a length node (`minLen..maxLen`)
    followed by bijective mixed-radix rank intervals whenever $|\Sigma|^\ell$
    fits in `uint64` (exhausting small finite byte/rune spaces exactly and
    eliminating collision spin on `len == 0` under `SmallLen()`), or value-set
    deduplication when $|\Sigma|^\ell$ overflows `uint64`.
- **Default `AUTO` mode (`assay.Check(t, prop)`):**
  - Runs a bounded **synchronized diagonal boundary phase** ($\le \text{checks}/4$
    trials) driven through `ChoiceTree`: early boundary trials synchronize
    `idx = trialIdx % len(B)` across draw sites (guaranteeing simultaneous
    extremes like `(MaxInt64, MaxInt64)` and `(MinInt64, MinInt64)`), followed
    by off-diagonal boundary mixes `(trialIdx + nodeDepth) % len(B)`, always
    falling back to the next unexhausted boundary value in `ChoiceTree` on
    collision; remaining trials run deduped deterministic biased-random walks
    over unexhausted branches.
  - Guarantees zero duplicate trials, automatically completes small finite
    spaces early (`Stats.Exhausted = true`), and prunes already-proven trivial
    subtrees (e.g., an empty-input arm).
- **Strict fail-loud proof mode (`assay.MustExhaust(maxCases)`):**
  - Runs the same `ChoiceTree` until `root.exhausted == true`, failing loud if
    the tree has not exhausted at `maxCases`.
  - Refuses `WithSwarm()` at setup time, and aborts immediately as a
    non-shrinkable runtime contract error (bypassing flaky-replay verification
    and shrinking) if execution hits `t.Target(...)`, `state.Swarm()`, a
    continuous `Float` primitive (non-enumerable by policy), or a `Card()`
    overflow that cannot exhaust.
- **`Filter` / `UniqueSlice` / `UniqueSliceBy` / `MapOf` four-mode soundness:**
  - `AUTO`: bounded local retries with **span rewind** on predicate rejection
    or key collision, marking each rejected attempt's leaf exhausted in
    `ChoiceTree` and exiting the local retry loop immediately (calling
    `t.Discard`) if the local subtree exhausts before the retry cap. When the
    retry cap fires before the local subtree exhausts, trial teardown marks
    only the individual attempted leaves exhausted — never the rewound parent
    prefix node — so unexplored legal branches are never prematurely pruned.
  - `MustExhaust`, shrink replay, `ASSAY_REPLAY` (during recorded prefix /
    `complete` token replay; post-EOF continuation of a `prefix` token uses
    seeded-PRNG draws with bounded span-rewinding local retries without
    `ChoiceTree` marking/exhaustion, calling `t.Discard` if the retry cap
    fires, per §2.1), and `MakeFuzz`: immediate `t.Discard`
    on rejection/collision (never running out-of-band retries that would
    duplicate finite leaves or desynchronize replayed choice tapes).
  - `MapOf` checks key uniqueness **before** drawing the entry's value so
    colliding keys never waste value draws or multiply `MustExhaust` trials by
    $|V|$.
- **Declarative coverage gates:**
  - Registered upfront as `Check` options (never imperative methods behind
    branches): `RequireReached(label)` (`Labels[label] >= 1`, suited to
    prunable finite arms) and `RequireCoverage(label, pct)` (`Labels[label] /
    Checks >= pct/100`, suited to large regimes; evaluated over the exact
    finite space when `Stats.Exhausted == true`). Any coverage-gate failure
    renders the full sorted `Stats.Labels` distribution table (`label:
    count/checks (pct%)`) so missing or starved regimes are immediately visible.

### 2.3 Deterministic Shrinking, Coupled Passes, Swarm, Targeted PBT & `HealthCheck`
- **Deterministic step-budget fixpoint shrinking:** bounded strictly by
  `WithShrinkTrials(n)` with zero wall-clock reads — bit-for-bit reproducible
  across host speeds, `-race`, CI load, and `testing/synctest` bubbles. Passes
  run in an outer fixpoint loop (re-running earlier passes whenever a later
  pass makes progress, until a full round yields zero improvement or budget
  exhausts) with a visited-candidate hash cache so duplicate candidate tapes
  never burn shrink trials:
  1. Span-level `ddmin` chunk deletion, binary-search length reduction,
     prefix/suffix trim, element dedup, and adjacent swap on `SpanCollection`,
     plus subset `ddmin` / trim / leftward index shift with canonical Knuth-S
     re-encoding on `SpanSubslice`.
  2. Two-tier `SpanRecursive` subtree lifting.
  3. Per-primitive value shrinking (toward target; IEEE-754 integers/halving at
     active 32/64-bit width; sequence chunk/element shrinking; `Perm` Lehmer-code
     inversion decrement toward identity).
  4. **Coupled-draw passes:** simultaneous shrinking of equal scalar groups
     (`(417, 417) → (1, 1)`), simultaneous sequence chunk/element shrinking of
     equal `Bytes`/`String` groups (`("xyz", "xyz") → ("a", "a")`), and
     window-capped paired-delta transfers `(a-d, b-d)` / `(a-d, b+d)` for
     ordered draw pairs `i < j` (`(417, 418) → (0, 1)`, strictly decreasing in
     lexicographic target-distance order so transfers are acyclic and never
     oscillate, with bounded window avoiding $O(M^2)$ blowup).
  5. **Stateful shrink-time precondition drop:** in `assay/state`, a preserved
     `SpanAction` whose precondition becomes false after deleting earlier steps
     is skipped and pruned during shrink replay (updating the enclosing
     `SpanCollection` length `n` so the recorded trace stays canonical, and
     rejecting the shrink via `t.Discard` if executed steps would fall below
     `minSteps`).
- **Verdict-site failure identity (distinct from display site):**
  - Display site skips `t.Helper()` frames (standard Go behavior).
  - Shrink verdict identity latches on the **first** failure in a trial and
    uses `(innermostReportPC, firstNonHelperPC)` across `Error`, `Errorf`,
    `Fatal`, `Fatalf`, `Fail`, and `FailNow` (distinguishing both multiple
    assertions inside a `t.Helper()` helper and multiple call sites of a shared
    helper without comparing formatted message strings), `(panicFramePC,
    panicTypeName)` for panics (skipping `runtime.*` panic-helper frames such
    as `runtime.gopanic`, `runtime.panicIndex`, and `runtime.sigpanic`), or an
    explicit `t.Verdict(class)` override.
- **Swarm testing (`WithSwarm()` / `state.Swarm()`):** draws **one**
  enabled-subset bitmask per trial per grammar/driver inside the Choice IR
  (guaranteeing at least one positive-weight arm is enabled), zeroing weights
  of disabled arms without renumbering indices so arm stability holds during
  shrinking. Inside `SpanRecursive`, the lowest-index positive-weight arm
  (normally index `0`, the terminal base case) is always pinned enabled (and
  the mask lifts at the auto-depth limit) so Swarm cannot cause unbounded
  recursion; in `state.Swarm()`, if all Swarm-enabled ops have
  `Pre(&m) == false` at a state while at least one Swarm-disabled op is
  eligible, that step falls back to the unmasked eligible set so Swarm never
  causes artificial dead-end cascades.
- **Targeted PBT (`t.Target(score, label)`):** deterministic simulated
  annealing routing mutated candidates through `ChoiceTree` deduplication (with
  bounded collision retries falling back to standard unexhausted `ChoiceTree`
  walks if a neighborhood is locally exhausted) with independent top-`K` elite
  archives per distinct `label` (round-robin multi-objective selection) and
  structural Span mutations (elements, collection lengths, scalars, choice
  arms) at zero cost when unused. Discarded trials never update elite archives
  or `Stats.Targets`; repeated calls with the same `label` in one trial
  aggregate via `max`; `NaN` scores are ignored, `±Inf` deltas are ordered
  safely without `(+Inf) - (+Inf) = NaN`, and `t.Target` is a no-op during
  shrink/replay.
- **Exact observable `HealthCheck` rules:**
  1. **Zero-draw vacuity:** fail loud if a passing `Check` executes `0` `.Draw`
     calls (and `0` `state.Driver` steps). Permit `drawCalls >= 1` on singleton
     domains (`Just`, `Chance(0)`/`Chance(1)`, `Range(k, k)`, 1-element
     `Sample`, `Perm` len $\le 1$, singleton `Subslice`) → passes with
     `Checks: 1, Exhausted: true`. Never mask a real failure before the first
     draw.
  2. **Discard exhaustion / excessive rejection (with causal attribution):**
     fail loud if `Checks == 0` on exhaustion (100% discarded) or if discard
     ratio exceeds threshold in unexhausted `AUTO` mode (`MustExhaust` permits
     any discard ratio provided `Checks > 0`). `gen.Filter(pred)` records its
     construction call site `(file:line)` as its discard reason alongside
     explicit `t.Discard(reason)` strings; discard failures print the sorted
     discard-reason histogram so the exact culprit `Filter` or `Discard` is
     immediately identified.
  3. **Flaky replay detection (before + after shrink):** verify failing replay
     once immediately upon initial failure (catching flakiness in 1 trial
     before spending shrink budget) and once at shrink convergence (2 extra
     trials total).
  4. **Stateful driver vacuity:** fail loud if a `state.Driver` (via `Run` or
     `GenPlan`) with `MaxSteps > 0` executes `0` applicable ops across all
     trials.

### 2.4 Lifecycle, Config Precedence, Seeding & Zero-Failfile Replay
- **Deterministic by default:** `seed = hash(t.Name(), propFuncName,
  callerFuncName)` (zero globals; line-number-independent; note that generic
  functions sharing a GCShape or loop-invoked `Check`s should use `t.Run`
  subtests for distinct `t.Name()` identities).
- **Explicit exploration regime:** `ASSAY_SEED=random`, `ASSAY_CHECKS=N`, and
  `MakeFuzz` (`go test -fuzz`, using `FuzzedDataProvider` split-from-both-ends
  decoding: **tail right-to-left** for control decisions — `Bool`, `Choice`,
  collection/byte/string lengths — and **head left-to-right** for payload
  values — `Bytes`/`String` contents, `Int`, `Uint`, `Float` — capping
  variable lengths above `minLen` proportionally to remaining fuzz bytes so
  tiny fuzz inputs cannot trigger OOM allocations, falling back cleanly to
  shrink targets when head and tail meet; skips `ChoiceTree`, internal
  shrinking, and `HealthCheck`, and returns cleanly without failure on
  `t.Discard`).
- **Two-class config precedence (highest to lowest, zero `testing.Short()`
  scaling):**
  1. `ASSAY_REPLAY` — single-trial exact replay; skips `ChoiceTree`, internal
     shrinking, `HealthCheck`, and multi-trial gates (`MustExhaust`,
     `WithMinChecks`, `RequireReached`, `RequireCoverage`), enforcing §2.1's
     strict fail-loud replay and `t.Discard` semantics so fixed bugs pass
     cleanly.
  2. **Class 1 proof contracts** (never silently weakened by env):
     `MustExhaust` ignores `ASSAY_CHECKS`; explicit `WithSeed(s)` beats ambient
     `ASSAY_SEED`; `WithMinChecks(m)` (panicking on `m <= 0`; multiple calls
     take `max`) floors the *configured* check budget (failing loud if
     configured checks `< m`, while never failing when a finite space exhausts
     legitimately at `Checks < m, Exhausted: true`).
  3. **Operator env** (`ASSAY_CHECKS`, `ASSAY_SEED`, `ASSAY_SHRINK_TRIALS`,
     `ASSAY_EAGER_REPRO` taking strictly `"0"` or `"1"` when set, where `"0"`
     overrides `WithEagerRepro()` off, and `ASSAY_VERBOSE` taking strictly
     `"0"` or `"1"` when set to stream trial summaries, label histograms, and
     shrink steps to `tb.Logf`/`tb.Output()` at zero cost when unset; malformed
     values always fail loud).
  4. **Test-author effort options** (`WithChecks`, `WithShrinkTrials`,
     `WithEagerRepro`).
  5. **Built-in defaults** (`100` checks, deterministic derived seed,
     deterministic shrink trial budget).
  - **Orthogonal test-harness seams:** `WithEnv(lookup func(string) (string,
    bool))` defaults to `os.LookupEnv` (with an explicit `envSet` bit so
    `WithEnv(nil)` evaluates an empty environment for parallel meta-tests);
    `WithEagerOutput(w io.Writer)` overrides the eager-repro sink (default
    `os.Stderr`, panicking loudly on `nil`, mutex-serialized writes) without
    implicitly enabling per-trial eager headers.
- **Fail-closed trial lifecycle & `testing/synctest` purity:**
  - Never calls `t.Run`, `t.Parallel`, or `t.Deadline()` on `assay.TB`; zero
    `time` calls anywhere.
  - Each trial executes in a per-trial goroutine joined via a per-trial bubbled
    `chan struct{}` (durable blocking inside `testing/synctest.Test` bubbles so
    `synctest.Wait()` and fake-clock advancement inside `prop(at)` never
    deadlock; multiple trials within one `synctest.Test` share that bubble's
    monotonic fake clock). `Fatal`/`Fatalf`/`FailNow`/`Discard` must be called
    on the trial goroutine (matching `testing.T`) and unwind via
    `runtime.Goexit()` (immune to SUT `defer recover()` handlers). An explicit
    `finished` sentinel catches any unexpected `runtime.Goexit()` (such as an
    accidental call to outer `t.Skipf`/`t.Fatalf` or SUT `runtime.Goexit()`),
    failing loud rather than silently classifying the trial as pass.
    Non-exiting `TB` methods on `*assay.T` (`Helper`, `Log`, `Logf`, `Output`,
    `Error`, `Errorf`, `Fail`, `Failed`, `Cleanup`, `TempDir`, `Context`) are
    mutex-protected for child goroutines spawned inside a trial.
  - Per-trial `t.TempDir()` lazily creates an isolated temp directory removed
    in per-trial `t.Cleanup`.
  - Per-trial `t.Context()` lazily derives a child `context.WithCancel`
    cancelled just before per-trial `t.Cleanup` runs.
  - Per-trial `t.Cleanup` runs LIFO via recursive `defer` unwinding (so a
    `Fatal`/`Discard`/`panic` in one cleanup never skips remaining cleanups or
    leaks `t.TempDir()`) **before** the verdict under strict precedence
    `Fail/Panic > Discard > Pass`.
  - Buffered per-trial `Log`/`Logf`/`Output` emitted only for the final
    minimized counterexample (unless eagerly flushed).
  - Accidental nested `assay.Check(at, ...)` fails loud / panics.
- **Crash-surviving eager repro (`WithEagerRepro` + `t.FlushRepro()`):**
  - Writes directly to `os.Stderr` (or the `WithEagerOutput` sink, bypassing
    `testing`'s in-memory buffer which drops all bytes on SIGSEGV/SIGABRT/OOM
    under default non-`-v` `go test`).
  - `WithEagerRepro` / `ASSAY_EAGER_REPRO=1` flushes the deterministic
    `(seed, trialIndex)` header (`ASSAY_SEED=<seed>`) before each trial starts.
  - `t.FlushRepro()` flushes the `"assay1:..."` Choice-IR prefix token recorded
    so far together with a drawn summary rendered directly from `SpanDraw`
    labels and primitive Choice-IR values (preserving zero Go-value capture or
    boxing overhead on normal trials) immediately before process-fatal
    execution (e.g., `unsafe`, `mmap`, `cgo`, or simulation entry), regardless
    of whether per-trial headers are enabled.
- **Zero ambient failfiles & Span-hierarchical failure rendering:**
  - Never writes or scans in-tree `testdata/` failfiles or ambient
    `$XDG_CACHE_HOME` failure DBs.
  - **Ephemeral local debug replay:** shell-safe base64url
    `ASSAY_REPLAY="assay1:..."` carrying `(testNameHash, propFuncHash,
    callerFuncHash)`, a `complete` vs. `prefix` flag, and typed Choice IR.
    Fails loud immediately on version mismatch, target mismatch (distinct
    `Check`s in one test should use `t.Run` subtests), or choice-shape mismatch
    (per §2.1 `complete`/`prefix` EOF semantics) — preserving strict zero-`var`
    purity with zero cross-`Check` state. No exported `assay.Replay(...)` Go
    function.
  - **Durable regression pins:** drawn values are captured only on the single
    final verified failing replay (zero cost on passing or rejected trials);
    failure output renders verdict site + message, buffered trial log,
    `OnFailure` callbacks (including `state.Driver`'s typed `drv.Replay(...)`),
    top-level labeled property draws (`draw <label> = %#v`, suppressing nested
    internal helper draws), shrink summary (`failed on check #k, shrunk in m
    trials`), and copy-pasteable `ASSAY_REPLAY="assay1:..." go test -run
    '^TestFoo$'` (plus `ASSAY_SEED=<seed>` when random-seeded).

---

## 3. Public API Surface & Three-Package Layout

### 3.1 Package Layout (Single Stdlib-Only Module)
- **`github.com/greatliontech/assay`** *(root)*: runner, trial context,
  `Stats`, generators, options, and `Fraction`. Zero stateful-driver or `law`
  types exported. All `*Gen[V]` values are immutable and safe for concurrent
  use across `t.Parallel()` tests (`Deferred` memoizes lazily via a per-instance
  `sync.Once` struct field).
- **`github.com/greatliontech/assay/law`** *(pure public consumer of root)*:
  `Diff[V]` & `ErrDiff` seams, codec laws, differential oracle, and algebraic
  laws returning `func(*assay.T)`.
- **`github.com/greatliontech/assay/state`** *(shares `internal/` IR seam with
  root)*: typed model-based state-machine `Driver`, `Op*` constructors,
  `WithInvariant`, `Call`, `Plan`, `Step`, and `StatsOf`.

### 3.2 Root `assay` — Runner, Options, `Stats`, & Trial Context
- **Entrypoints:**
  - `Check(t TB, prop func(*T), opts ...Option) Stats` — sole universal property
    runner.
  - `MakeFuzz(prop func(*T)) func(*testing.T, []byte)` — Go native `testing.F`
    bridge.
  - `AssertShrinks[V any](t TB, gen *Gen[V], fault func(V) bool, minimal func(V) bool, opts ...Option)` — non-vacuous generator shrink meta-test (fails loud if `fault` never triggers or only triggers on already-minimal values).
- **Options:** `WithChecks(n)`, `WithSeed(s)`, `WithShrinkTrials(n)`,
  `WithMinChecks(n)`, `MustExhaust(maxCases)`, `WithSwarm()`,
  `WithEagerRepro()`, `WithEagerOutput(w io.Writer)`, `WithEnv(lookup)`,
  `RequireReached(label)`, `RequireCoverage(label, pct)`.
- **`Stats`:** `Checks int`, `Discards int`, `Exhausted bool`, `Seed uint64`,
  `ShrinkTrials int`, `Labels map[string]int` (always `0 <= Labels[k] <=
  Checks`; discarded trials never increment `Labels`), `Targets
  map[string]float64` (peak non-`NaN` score per label across passing trials;
  `nil` when unused), plus opaque internal attachment for `state.StatsOf`.
- **`TB` interface:** satisfied natively by `*testing.T`, `*testing.B`,
  `*testing.F`, and `*assay.T` (`Helper`, `Name`, `Context`, `TempDir`,
  `Cleanup`, `Output`, `Log`, `Logf`, `Error`, `Errorf`, `Fatal`, `Fatalf`,
  `Fail`, `FailNow`, `Failed`). `*assay.T` does **not** embed `testing.TB` and
  deliberately omits `Skip`/`Skipf`/`SkipNow`/`Setenv`/`Chdir`/`Parallel`.
- **Property-specific methods on `*T`:** `Verdict(class)`, `Discard(reason)`,
  `Classify(label, hit)`, `Event(label)` (exact shorthand for
  `Classify(label, true)`, deduplicated per trial into `Stats.Labels`),
  `Target(score, label)`, `OnFailure(fn func() string)`, `FlushRepro()`.

### 3.3 Root `assay` — Generators (`*Gen[V]` & `gen.Draw(t, label)`)
- **Booleans:** `Bool()`, `Chance(p)` (panics outside `[0, 1]` or `NaN`;
  shrinks `true → false` for `0 < p < 1`; `Chance(0)`/`Chance(1)` are
  singletons `{false}`/`{true}` making `0` primitive choices).
- **Integers & fractions:**
  - `type Integer interface { ~int | ~int8 | ~int16 | ~int32 | ~int64 | ~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~uintptr }`
  - `Int[I Integer](opts ...IntOption)`,
    `Range[I Integer](min, max I, opts ...IntOption)` (panics on `min > max`;
    `Uniform()`, `ShrinkTo[I Integer](target I)` validating numeric value
    compatibility across signed/unsigned types at construction; note Go untyped
    constants $> \text{MaxInt64}$ require an explicit `uint64(...)` conversion).
  - Nominal helper **`type Fraction uint64`** with **`Frac() *Gen[Fraction]`**
    (wrapping `Range[uint64](0, math.MaxUint64, Uniform())`) and
    **`(f Fraction) Index(n int) int`** (`hi, _ := bits.Mul64(uint64(f),
    uint64(n))`, monotonically non-decreasing in both `f` and `n`, panicking on
    `n <= 0`), for pre-drawn / runtime-sized selection; `Sample`/`Range` remain
    preferred whenever `n` is known at draw time so `MustExhaust` stays exact.
- **Floats:**
  - `Float[F ~float32 | ~float64](opts ...FloatOption)` (`WithNaN()`,
    `WithInf()`, `WithSubnormal()`).
  - `FloatRange[F ~float32 | ~float64](min, max F, opts ...FloatRangeOption)`
    (`Uniform()`, `WithSubnormal()`): panics loudly on IEEE-754 total-order
    bound inversion (`minRank > maxRank`, including `FloatRange(0.0,
    math.Copysign(0, -1))`), non-finite bounds (`NaN`/`±Inf`), or an interval
    containing zero legal values under active flags (e.g., subnormal-only range
    without `WithSubnormal()`); `-0.0` inclusion and shrink clamping follow
    IEEE-754 total order strictly within `[minRank, maxRank]`
    (`FloatRange(0.0, 1.0)` excludes `-0.0`; `FloatRange(-1.0, 1.0)` and
    `FloatRange(math.Copysign(0, -1), 1.0)` include `-0.0`, while
    `FloatRange(-1.0, math.Copysign(0, -1))` excludes `+0.0` and shrinks toward
    `-0.0` — note Go's untyped constant `-0.0` evaluates to `+0.0`).
- **Bytes, strings, & runes:**
  - `Bytes(minBytes, maxBytes int, opts ...BytesOption)` (default `SmallLen()`;
    `BoundaryLen()`, `UniformLen()`, `ByteAlphabet([]byte)` deduplicated in
    first-occurrence order, `ByteRange(lo, hi byte)`; panics on invalid bounds
    or empty alphabet).
  - `String(minRunes, maxRunes int, opts ...StringOption)` (default
    `SmallLen()` + `UTF8()`; `BoundaryLen()`, `UniformLen()`, `ASCII()`,
    `AdversarialUTF8()`, `Alphabet(chars string)` deduplicated in
    first-occurrence order, `RuneTable(...*unicode.RangeTable)` stripping
    surrogates; panics on invalid bounds or empty alphabet).
  - `Rune(opts ...RuneOption)` (`UTF8()`, `ASCII()`, `AdversarialUTF8()`,
    `Alphabet(chars string)`, `RuneTable(...*unicode.RangeTable)`).
- **Collections (explicit bounds, default `SmallLen()`, non-nil empty at len 0, optional `...LenOption`):**
  - `Slice(elem, min, max, opts...)`
  - `DepSlice(elemFn func(*T, []E) E, min, max, opts...)` (backed by
    `SpanCollection`/`SpanElement` for full `ddmin` element shrinking)
  - `UniqueSlice(elem, min, max, opts...)`
  - `UniqueSliceBy(elem, min, max, keyFn, opts...)`
  - `MapOf(k, v, min, max, opts...)`
  - `Perm(items []E)` (defensive clone; `len <= 1` makes `0` primitive choices
    and is a valid singleton with `Exhausted: true` — does **not** panic on
    empty slice; Lehmer-code IR shrinking toward identity via adjacent
    transpositions).
  - `Subslice(items []E, min, max int, opts ...LenOption)` (order-preserving
    combinations of length `[min, max]`; defensive clone; panics loudly if
    `min < 0 || max < min || max > len(items)`; `0` primitive choices when
    `len(items) == 0` or `min == max && (min == 0 || min == len(items))`;
    encoded inside `SpanSubslice` via Knuth Algorithm S skip-coins
    `skip := Bool(float64(avail-rem)/float64(avail))` emitted strictly while
    `0 < rem && rem < avail` (stopping with `0` further choices at `rem == 0`
    and taking `items[i:]` with `0` further choices at `rem == avail`, so
    `0 < p < 1` holds on every coin), giving exact uniform sampling across all
    $\binom{n}{k}$ combinations with zero rejection and exact
    $\sum_{k=\min}^{\max}\binom{n}{k}$ `MustExhaust` cardinality, while
    `SpanSubslice` shrinks the selected index set directly via `ddmin`/trim/
    leftward index shift toward `items[:min]` and re-encodes canonically).
- **Composition & recursion:** `Just(v)`, `Sample(vals ...V)`,
  `OneOf(gens ...*Gen[V])`, `Weighted(alts ...WeightedAlt[V])` with
  `Alt[V](weight uint32, gen *Gen[V]) WeightedAlt[V]` (defensive clones; panic
  loudly on empty or zero total weight; `0` primitive choices at cardinality
  `1`; shrink toward index `0`), `Map(gen, fn)`, `Custom(fn)`, `Deferred(fn)`,
  `gen.Filter(pred)`.
- **Option interfaces:** compile-time sealed exported interfaces (`IntOption`,
  `FloatOption`, `FloatRangeOption`, `LenOption`, `RuneOption`, `BytesOption`,
  `StringOption`, `UniformOption`, `SubnormalOption`) with zero unexported
  return types.

### 3.4 `assay/law` — Equality Seams & Algebraic / Codec Laws
- **Value & error comparison seams:**
  - `type Diff[V any] func(got, want V) string` (`""` means equal) with zero-dep
    built-ins `Equal[V comparable]()`, `Equaler[V interface{ Equal(V) bool }]()`,
    `BytesEqual()`, `SlicesEqual[E comparable]()`.
  - `type ErrDiff func(got, want error) string` with built-ins `ErrPresence()`,
    `ErrIs(sentinels...)`, `ErrClass[K comparable](classify func(error) K)`.
- **Codec specs & laws:**
  - `type Codec[V any] struct { Encode func(V) ([]byte, error); Decode func([]byte) (V, error) }`
  - `type PrefixCodec[V any] struct { Encode func(V) ([]byte, error); DecodePrefix func([]byte) (V, int, error) }`
  - `RoundTrip`: `Decode(Encode(x))` succeeds and equals `x` via `Diff[V]`.
  - `Canonical`: for strict canonical codecs (not alias-accepting formats),
    verifies (1) `Encode` determinism (`bytes.Equal(Encode(x), Encode(x))`),
    (2) round-trip re-encode stability (`bytes.Equal(Encode(Decode(Encode(x))),
    Encode(x))`), and (3) non-canonical decoder strictness (over arbitrary and
    mutated valid encodings `raw`, whenever `Decode(raw)` returns `(v, nil)`,
    `Encode(v)` must succeed with `err == nil` and equal `raw` verbatim).
  - `OrderPreserving`: `bytes.Compare(Encode(a), Encode(b))` matches sign of
    `cmp(a, b)`.
  - `TrailingGarbageRefused`: `Decode(append(Encode(x), nonEmptySuffix...))`
    must return a non-nil error.
  - `TruncatedRefused`: `Decode(enc[:k])` for strict prefix `0 <= k < len(enc)`
    must return a non-nil error (calls `t.Discard` when `len(enc) == 0`).
  - `PrefixFree`: `DecodePrefix(append(Encode(x), arbitrarySuffix...))`
    succeeds with `consumed == len(Encode(x))` and value matching `x`.
  - `DecodeNoPanic`: over arbitrary raw bytes and mutated valid encodings,
    `Decode` never panics; if it returns `err == nil`, re-encoding the decoded
    value never panics.
- **Differential oracle:** `Differential[In, Out](gen, sut, ref, valDiff, errDiff)`.
- **Algebraic laws:**
  - `TotalOrder[V any](gen *assay.Gen[V], cmp func(V, V) int, diff Diff[V]) func(*assay.T)` —
    verifies reflexivity (`cmp(a, a) == 0`), sign-normalized skew-symmetry
    (`sign(cmp(a, b)) == -sign(cmp(b, a))`, avoiding `-math.MinInt` overflow),
    full weak-order transitivity (`<=` transitivity plus mixed `<`/`<=`
    transitivity, catching `NaN`-like broken comparators), and antisymmetry
    (`cmp(a, b) == 0 ⇒ diff(a, b) == ""` when `diff != nil`; passing `nil` for
    `diff` checks a total preorder / strict weak order).
  - `Idempotent[V any](gen *assay.Gen[V], fn func(V) V, diff Diff[V]) func(*assay.T)` —
    unary idempotence (`fn(fn(x)) == fn(x)`).
  - `Commutative[V, R any](gen *assay.Gen[V], op func(V, V) R, diff Diff[R]) func(*assay.T)` —
    `op(a, b) == op(b, a)`.
  - `Associative[V any](gen *assay.Gen[V], op func(V, V) V, diff Diff[V]) func(*assay.T)` —
    `op(op(a, b), c) == op(a, op(b, c))`.
  - `JoinSemilattice[V any](gen *assay.Gen[V], join func(V, V) V, diff Diff[V]) func(*assay.T)` —
    binary idempotence (`join(x, x) == x`), commutativity, and associativity.

### 3.5 `assay/state` — Typed Model-Based State-Machine Driver
- **4 symmetric, fully type-inferred op constructors** (returning `*UnitOp[M, S]`
  with `Call() Call[M, S]` or `*InputOp[M, S, In]` with `Call(in In)
  Call[M, S]`; both implement `Operation[M, S]`; chainable `.Weight(w).Pre(fn)`
  and `.Format(fn)` on input ops; airtight `*M` lexical isolation keeping `*M`
  out of `execFn`; `Call[M, S]` exposes `Name() string` and `String() string`
  with no `.Exec` method so unevaluated calls cannot be executed outside
  `drv.Replay`):
  - `Op[M, S](name, modelFn func(*M), execFn func(*assay.T, S)) *UnitOp[M, S]`
  - `OpIn[M, S, In](name, genFn func(*M) *assay.Gen[In], modelFn func(*M, In), execFn func(*assay.T, S, In)) *InputOp[M, S, In]`
  - `OpOut[M, S, Out](name, modelFn func(*M) Out, execFn func(*assay.T, S, Out)) *UnitOp[M, S]`
  - `OpInOut[M, S, In, Out](name, genFn func(*M) *assay.Gen[In], modelFn func(*M, In) Out, execFn func(*assay.T, S, In, Out)) *InputOp[M, S, In]`
- **Driver construction, options, & invariants (compile-time `(M, S)` safe):**
  - `New[M, S](ops []Operation[M, S], opts ...Option) *Driver[M, S]` with
    non-generic `Option`s `Steps(min, max)` and `Swarm()`.
  - `WithInvariant[M, S, Snap](drv *Driver[M, S], snapFn func(*M) Snap, checkFn func(*assay.T, S, Snap)) *Driver[M, S]` —
    immutable transformer composing one or more post-step invariants (checked
    before step `0` and after every executed step across all four execution
    modes) with full Go type inference and strict compile-time `(M, S, Snap)`
    enforcement, never exposing `*M` to `checkFn`.
  - **Snapshot independence:** `snapFn` and `modelFn` returning `Snap`/`Out`
    must return independent value snapshots (no aliased mutable references to
    `*M`), since `GenPlan` evaluates the entire model trace before executing
    steps against `S`.
- **Generation-time selection:** at each step, evaluate `op.Pre(&m)` across
  all declared ops and zero weights of ineligible ops inside `Choice(weights)`
  (preserving fixed full-grammar arm indices and exact `MustExhaust`
  enumeration with zero duplicate fallback transitions). If no op is eligible
  at step `k`: terminate the sequence early if `k >= minSteps`, or call
  `t.Discard` if `k < minSteps`.
- **Four unified execution modes over one grammar (distinct `Call[M, S]` vs.
  pre-evaluated `Step[M, S]` types):**
  - `drv.Run(t *assay.T, m *M, s S)` — inline inside `assay.Check` (supports
    drawn initial config, joint config+sequence shrinking, multi-phase reopen
    tests, and bounded exhaustive model checking under `assay.MustExhaust`).
  - `drv.Property(newModel func() M, newSUT func(*assay.T) S) func(*assay.T)` —
    one-line state-machine property.
  - `drv.GenPlan(newModel func() M) *assay.Gen[Plan[M, S]]` — pre-drawn
    shrinkable workload carrying pre-computed `Out` values and invariant
    snapshots with `plan.CheckInit(t assay.TB, s S)`, `plan.Steps()
    []Step[M, S]` (each bound `Step[M, S]` exposing `step.Exec(t assay.TB, s
    S)`, `step.Name() string`, and `step.String() string`),
    `plan.Run(t assay.TB, s S)`, and `plan.Format() string`.
  - `drv.Replay(t assay.TB, m *M, s S, calls ...Call[M, S])` — draw-free typed
    literal regression execution (`op.Call(...)`), validating `.Pre(&m)` loudly
    before each step and running all registered invariants.
  - **Uniform draw-free / discard-free executor guard & `assay.TB` bridge:**
    Across **all four** execution modes (`drv.Run`, `drv.Property`,
    `plan.CheckInit`/`plan.Run`/`step.Exec`, and `drv.Replay`), every `execFn`
    and invariant `checkFn` runs under a draw-free / discard-free guard that
    fails loud if `execFn` or `checkFn` attempts `Draw` or `Discard` (ensuring
    every failing `drv.Run` reproduces identically in `drv.Replay` without
    corrupting `SpanAction` or masking failures via SUT-driven discards). When
    `drv.Replay`, `plan.CheckInit`, `plan.Run`, or `step.Exec` receives a
    non-`*assay.T` `assay.TB` (such as `*testing.T` in standalone regression
    tests), it bridges `tb` into a draw-free `*assay.T` forwarding all
    `assay.TB` methods, firing registered `OnFailure` callbacks on failure, and
    no-oping `Event`/`Classify`/`Target`/`Verdict`/`FlushRepro` (when `tb` is
    an active `*assay.T`, reporting, verdict identity, and `OnFailure` flow
    directly into `assay.Check`).
- **Telemetry:** `StatsOf(assay.Stats) Stats` returning aggregated per-op
  `Executed` / `Ineligible` counts and `EarlyStops` across all `Run` and
  `GenPlan` phases.

---

## 4. Explicitly Rejected Patterns

- Reflection / type-based auto-generation (`testing/quick`, `Make[V]`,
  `Arbitrary` typeclasses).
- Output-value custom shrinkers (`QuickCheck` / `gopter` `Shrinker`).
- Regex-to-generator DFA compilers in core (`StringMatching`).
- Ambient failfiles (in-tree `testdata/` or auto-scanned `$XDG_CACHE_HOME` DBs).
- Exported token-replay Go APIs (`assay.Replay(t, token, prop)`).
- Package `flag` registration, `init()`, non-blank package-level `var`s, `time`
  imports, and silent `testing.Short()` trial reduction.
- Imperative coverage-gate registration inside property bodies.
- Method-reflection state machines (`StateMachineActions`) and `*M`-aliasing
  executor closures.
- Serialization/protobuf adapters, assertion DSLs, and fake async schedulers.

---

## 5. Non-Circular Four-Tier Verification Strategy

1. **Tier 1 — Vanilla `go test` ground-truth oracles & spy `assay.TB`:**
   - Spy `assay.TB` harness with paired positive and negative controls (verdict
     identity with `t.Helper()`, `runtime.Goexit()` unwinding across
     `defer recover()`, LIFO `Cleanup` under `Fail > Discard > Pass`,
     per-trial `TempDir`/`Context`, `ASSAY_REPLAY` target/shape refusal,
     `HealthCheck`, shrink bounds, eager repro to custom `io.Writer` /
     `FlushRepro`).
   - `ChoiceTree` brute-force oracle comparing Patricia `ChoiceTree` (`AUTO`
     and `MustExhaust`) against an independent recursive enumerator for exact
     leaf-set equality, zero duplicates, exact `Exhausted`, dense float
     legal-rank interval exhaustion, byte/rune rank exhaustion, `Subslice`
     exact $\binom{n}{k}$ exhaustion, and fail-loud overflow / non-enumerable
     refusal.
   - Distribution, boundary (including synchronized diagonal extremes),
     shrink-monotonicity, Lehmer-code permutation, `Subslice` uniformity &
     shrinking, causal discard-reason histogram & label-table diagnostics, and
     AST purity gates (proving zero `init()`, zero non-blank package-level
     `var`s, zero `flag` or `time` imports, zero unsolicited disk I/O, and
     `testing/synctest.Test` safety).
   - Stdlib `testing.F` fuzzing of the `"assay1:..."` token decoder and
     split-from-both-ends `MakeFuzz` byte decoder (including OOM length cap).
2. **Tier 2 — Self-hosted `assay.Check`:** once Tier 1 proves the Choice IR,
   `ChoiceTree`, and shrinker, verify higher layers (`assay/state`, `Swarm`,
   `t.Target`, `assay/law`, `DepSlice`, `UniqueSlice`, `MapOf`, `Perm`,
   `Subslice`) using `assay.Check` paired with spy-`TB` negative controls.
3. **Tier 3 — Isolated head-to-head shrink benchmark gate (outside root `go.mod`
   and outside `docs/specs/`):** verify minimized counterexample size and
   shrink latency match or beat existing Go PBT engines across representative
   fault-injected codec, parser, AST, and state-machine properties before broad
   adoption.
4. **Tier 4 — Mutation probing:** mutate `ChoiceTree` propagation, coupled and
   structural shrink passes, `Cleanup` ordering, `HealthCheck`, and `state` arm
   stability to confirm zero non-equivalent survivors.

---

## 6. Next Step

Translate this settled design into standalone, zero-leakage canonical
specifications under `docs/specs/`.
