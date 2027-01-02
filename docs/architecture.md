# Technical Design and Internals

This document explains how `assay` works under the hood: its dependency graph,
typed choice tape, three-tier coarse-first fixpoint shrinker, Patricia choice
tree, dense IEEE-754 float ranking, and self-contained replay wire format.

## 1. Module DAG and Stateless Purity

`github.com/greatliontech/assay` exposes two public packages backed by three
internal engine packages, using only the Go 1.25+ standard library:

```mermaid
flowchart TD
    law["assay/law (codecs, oracles, algebraic laws, SingleFault)"]
    root["assay (Check, MakeFuzz, AssertShrinks, Gen, NewDriver)"]
    ct["internal/choicetree (Patricia prefix trie, IntervalSet, distributions)"]
    sh["internal/shrink (three-tier fixpoint shrinker, adaptive replay, Target)"]
    ir["internal/ir (7 typed primitives, span tree, float rank, assay1 wire codec)"]

    law --> root
    root --> ct
    root --> sh
    root --> ir
    ct --> ir
    sh --> ir
```

Notice that `assay/law` imports only the public `assay` package and zero
`internal/` packages. Every law in `assay/law` is built out of the same public
`Gen`, `T.WithoutDraws`, `T.RequireReached`, `T.HasReached`, and
`WeightedAlt.Pinned` primitives available to user code.

Across all five packages, production code enforces strict static and runtime
purity:

- **Zero external dependencies and zero `init()` functions**: Importing `assay`
  triggers no background registration, global flag mutation, or startup work.
- **Zero ambient clock or filesystem reads**: Production packages do not import
  `time`, `flag`, `unsafe`, or `CGO`, never query `testing.Short()`, and never
  read or write hidden failfile directories on disk.
- **Zero persistent cross-test state**: The only package-level state in the
  entire module is an unexported mutex-guarded set of currently active
  `*testing.T` pointers in root `assay`. Each entry registers when `Check` or
  `AssertShrinks` starts and evicts automatically via `t.Cleanup`, enforcing
  one `Check` per `t.Name()` so deterministic SHA-256 seeds
  (`SHA-256(testName + "\x00" + propFuncName + "\x00" + callerFuncName)`) and
  `ASSAY_REPLAY` targets stay one-to-one without retaining state across tests.

## 2. Typed Choice Tape and Hierarchical Span Tree

Property-based testing engines traditionally pick one of two representations:

1. **Output-value shrinkers** (`Shrink(V) []V`): break down as soon as a user
   transforms a generator with `Map`, binds dependent draws inside `Custom`, or
   filters values with `Filter`, because the inverse mapping back to the source
   type does not exist.
2. **Flat untyped byte streams**: compose across `Map` and `Custom`, but
   deleting or shrinking an early value shifts byte offsets for every
   downstream draw and scrambles collection boundaries.

`assay` avoids both tradeoffs by recording a **typed choice tape** structured
by **hierarchical spans**. Every generator lowers to seven typed primitive
operations in `internal/ir`:

| Primitive | Payload and shrink target | Zero-choice singleton rule |
| :--- | :--- | :--- |
| `Bool(p)` | Boolean with `true` probability `p`, shrinking `true -> false` | `p == 0` or `p == 1` emits zero tape events |
| `Int(min, max, target)` | Signed 64-bit integer, shrinking toward `clamp(0, min, max)` or `ShrinkTo` | `min == max` emits zero tape events |
| `Uint(min, max, target)` | Unsigned 64-bit integer, shrinking toward `min` or `ShrinkTo` | `min == max` emits zero tape events |
| `Float(minRank, maxRank)` | 32-bit or 64-bit IEEE-754 value via dense legal rank, shrinking toward `+0.0` | `minRank == maxRank` emits zero tape events |
| `Bytes` | Raw `[]byte` over byte alphabet, shrinking length and bytes toward `alphabet[0]` | Cardinality `1` emits zero tape events |
| `Runes` | Valid UTF-8 scalar sequence over rune alphabet, shrinking toward `'a'` or `alphabet[0]` | Cardinality `1` emits zero tape events |
| `Choice(weights)` | Categorical arm index over positive weights, shrinking toward lowest positive index | Single eligible positive arm emits zero tape events |

Combinators bracket these primitives inside eight wire-visible span kinds:

| Span kind | Emitted by | Structural role during shrinking and replay |
| :--- | :--- | :--- |
| `SpanDraw` | Public `(*Gen[V]).Draw(at, label)` | Isolates one draw unit and tags depth-0 draws for failure rendering |
| `SpanBranch` | Multi-arm `OneOf`, `Weighted`, `Recursive`, `Driver` step | Tags chosen arm index so arm switches prune the replaced arm's subtree cleanly |
| `SpanCollection` | `Slice`, `DepSlice`, `UniqueSlice*`, `MapOf`, `Driver` | Groups optional length header `n` with `n` child element or action spans |
| `SpanElement` | Collection element draws | Marks self-contained element boundaries for `ddmin` chunk deletion and sorting |
| `SpanAction` | Each eligible `Driver` step | Wraps operation choice and input draw before `modelFn` and `execFn` execute |
| `SpanSubslice` | Non-singleton `Subslice` | Frames length `k` and Knuth Algorithm S `Bool` skip-coins |
| `SpanRecursive` | `Recursive` and `Deferred` | Tags canonical Go type identity and bounds mutual/self recursion depth |
| `SpanPermSlice` | Non-singleton `PermSlice` | Frames length `k` and partial Lehmer factoradic digits |

`PopSpan` records strictly on normal scope exit rather than inside `defer`, so
a trial that aborts early via `at.Fatalf`, `at.Discard`, or a panic produces a
clean open prefix tape without synthetic closing events.

Two additional mechanisms keep dependent draws stable across edits:

- **Shared `SpanRecursive` identity without leaf clamping**:
  `assay.Recursive(base, step)` wraps both `base` leaves and `step(self)`
  containers in one shared `SpanRecursive` identity and chooses between arm `0`
  (`base`) and arm `1` (`step`) at the frame entry. Once that `[base, step]`
  selection completes, `Recursive` suspends its own termination forcing while
  evaluating the chosen arm. Multi-arm `OneOf` or `Sample` choices inside
  `base` never clamp to index `0` at maximum depth, while deep trees still
  terminate via `base` and allow any inner `SpanRecursive` node to lift into an
  outer ancestor in a single probe.
- **Scale-free proportional indexing (`Fraction.Index`)**: `assay.Frac()` draws
  a uniform `uint64` value `f` and computes `Index(n)` as the upper 64 bits of
  `f * uint64(n)` via `bits.Mul64`. Because `f` does not depend on `n`,
  removing elements from an earlier slice smoothly rescales the chosen slot
  instead of invalidating a dependent `Range(0, len-1)` draw.

## 3. Three-Tier Coarse-First Fixpoint Shrinking, Digest Cache, and Verdict Identity

When a trial fails, `Check` first runs a strict verification replay with Swarm
masking and out-of-band filter retries disabled. If the failure does not
reproduce with the exact same verdict identity, `Check` reports a flaky
property immediately rather than shrinking nondeterministic noise.

Deterministic failures enter `internal/shrink`, which minimizes the tape under
one four-tier global comparator:

1. Fewer total `SpanRecursive` frames.
2. Lower logical choice complexity (counting non-`PopSpan` events while
   scoring branch-paired `Choice` headers as `0` and flat `SpanSubslice` masks
   as `1`).
3. Smaller values left-to-right along the shared tape prefix relative to each
   slot's shrink target.
4. Shorter raw event length on ties.

### Three-Tier Coarse-First Fixpoint Loop

Running scalar binary search before structural deletion wastes hundreds of
trials bisecting numbers inside tree branches or `Driver` steps that could be
deleted in one shot. `assay` therefore runs an outer loop (`for used < budget`)
across three ordered tiers until a complete outer round yields zero improvement
or the trial budget exhausts:

1. **Tier 1 (Coarse structural fixpoint loop)**: Repeats to fixpoint before
   entering Tier 2:
   - **Two-tier recursive subtree lifting**: lifts an inner `SpanRecursive`
     descendant over an outer ancestor matching identical `*Gen` pointer
     identity first, or identical canonical Go type tag second.
   - **Delta debugging (`ddmin`) and length reductions**: removes chunks of
     `SpanElement` or `SpanAction` children (automatically pruning downstream
     `Driver` steps whose `.Pre(&m)` becomes false on adaptive replay), shrinks
     `SpanSubslice` index sets and re-encodes Knuth skip-coins, shrinks
     `SpanPermSlice` subsequences and re-encodes partial Lehmer digits, and
     reduces `Perm` Lehmer digits.
   - **Whole-span primitive target reset**: resets all primitives inside a
     `SpanDraw`, non-unique `SpanElement`, or `SpanAction` body to their shrink
     targets in one probe.
   - **Coarse 1-probe primitive jumps**: probes `false` on booleans, lowest
     positive arm on `Choice` (pruning the old `SpanBranch` body), minimum
     length on byte and rune sequences, and direct target jumps on scalars.
2. **Tier 2 (Fine-grained coupled-equal and bisection passes)**: Runs
   **coupled-equal scalar, `Bytes`, and `Runes` draw-group shrinking first** so
   `a == b` preconditions survive before single-draw bisection attempts to
   break them, followed by fine `Subslice` index bisection, `PermSlice` unused
   pool-index bisection, and primitive bisection (integer interval bisection
   and IEEE-754 exponent/mantissa precision halving followed by dense rank
   bisection). Any Tier-2 commit loops immediately back to Tier 1 to exploit
   newly unlocked structural deletions.
3. **Tier 3 (Normalization ordering, deduplication, and paired-delta
   transfers)**: Runs 1-trial strict-weak-order full-sort probes on
   collections, `PermSlice`, and sequences, byte/rune deduplication and
   adjacent element or Lehmer swaps, and acyclic paired-delta transfers moving
   `a` toward its target while shifting `b` by `+/- d`. Any Tier-3 commit
   continues the outer loop back to Tier 1 and Tier 2.

### Digest Cache and Inlining-Aware Verdict Identity

Shrinking is bounded strictly by candidate trial budget (default `2000`, zero
wall-clock reads) so workstations and busy CI machines always produce the same
counterexample. A visited-tape SHA-256 cache records both proposed candidate
digests and post-replay realized tape digests, skipping duplicate SUT calls
whenever adaptive clamping or `Driver` precondition drops collapse distinct
proposals onto an already-tested execution trace.

Every accepted shrink candidate must preserve the initial failure's **verdict
identity**. Unless overridden by `at.Verdict("class")`, `assay` expands
`runtime.CallersFrames` across Go inlined frames and latches
`(innermostReportSite, firstNonHelperSite)` for `Error`/`Fatal` reports,
`(panicFrameSite, panicTypeName)` for recovered panics, or `UnexpectedGoexit`
when user code calls raw `runtime.Goexit()` or an outer `testing.T.Fatal`.

## 4. Path-Compressed Patricia `ChoiceTree`, `MustExhaust`, and Zero-Rejection Combinatorics

Both default search (`AUTO` mode) and `MustExhaust` track explored choice paths
in a path-compressed Patricia prefix trie in `internal/choicetree`:

```mermaid
flowchart LR
    start["Trial k"] --> phase{"k < checks / 4?"}
    phase -->|"Yes"| diag["Synchronized diagonal boundary probe"]
    phase -->|"No"| walk["Biased or Swarm-masked distribution sample"]
    diag --> step["Step to nearest unexhausted slot in ChoiceTree"]
    walk --> step
    step --> filt{"Filter or Unique collision?"}
    filt -->|"AUTO retry"| mark["Mark rejected leaf exhausted and rewind span"]
    mark --> walk
    filt -->|"Accepted or terminal"| done["Mark trial leaf exhausted and propagate bottom-up"]
```

Core guarantees of `ChoiceTree` and mode-aware filtering:

- **At most $N - 1$ internal nodes**: Shared choice-prefix slices live directly
  on compressed trie edges, bounding internal node count by $N - 1$ for $N$
  recorded trials regardless of draw depth. Non-enumerable `Bytes` and `Runes`
  values over 256 bytes key by SHA-256 digest.
- **Synchronized diagonal boundary probing**: The first `checks / 4` trials
  align boundary-table indices across draw sites so simultaneous extremes such
  as `(0, 0)` or `(max, max)` run early before mixing off-diagonal indices.
- **$O(\log m)$ `IntervalSet` stepping**: Exhausted integers and dense float
  ranks coalesce inside sorted-block interval sets, stepping collisions
  directly to the nearest unexhausted value in $O(\log m)$ without spin loops.
- **Four-mode filter soundness**: `Gen.Filter`, `UniqueSlice*`, and `MapOf`
  behave according to execution mode so `ChoiceTree` never prunes legal paths
  prematurely and replay stays deterministic:

| Execution mode | On predicate rejection or duplicate key collision |
| :--- | :--- |
| `AUTO` search | Marks rejected leaf exhausted, rewinds speculative events/logs/telemetry, and retries locally up to cap |
| `MustExhaust`, shrink, flaky check, `MakeFuzz`, `complete` replay, and `prefix` replay before prefix EOF | Calls `Discard` immediately with zero out-of-band retries |
| `prefix` replay after recorded prefix EOF | Runs bounded PRNG-seeded local span-rewinding retries without `ChoiceTree` mutation |

- **Zero-rejection finite combinatorics**: `Subslice` samples combinations via
  Knuth Algorithm S skip-coins (`Bool((avail - rem) / avail)`), while `Perm`
  and `PermSlice` sample permutations via mixed-radix Lehmer factoradic digits
  (`Int(0, n - 1 - i)`). Every path yields a distinct subset or ordered
  `k`-permutation, exhausting exact $\binom{n}{k}$ and $\frac{n!}{(n-k)!}$
  domains with zero collision discards.

## 5. Dense IEEE-754 Legal-Rank Bijection, Swarm Masking, Target Annealing, and `MakeFuzz` Split-Ends Decoding

### Dense IEEE-754 Float Ranks

Raw IEEE-754 bit patterns contain gaps whenever subnormals, infinities, or
duplicate `NaN` payloads are excluded. `internal/ir` maps every legal `float32`
or `float64` value under active flags (`WithSubnormal`, `WithInf`, `WithNaN`)
in $O(1)$ time onto a contiguous integer rank `[0, maxLegalRank]` ordered from
`-Inf` (or `-MaxFloat`) through `-0.0`, `+0.0`, `+MaxFloat`, `+Inf`, and one
canonical quiet `NaN`. Boundary tables, `IntervalSet` tracking, and rank
bisection operate directly on these hole-free ranks.

### Swarm Subset Masking and `Target` Simulated Annealing

Under `WithSwarm()`, each `AUTO` search trial flips a per-arm coin mask (with
at least one positive arm enabled) for every multi-arm `Sample`, `OneOf`,
`Weighted`, and `Driver`. Hoisted instances key masks by pointer identity,
whereas inline combinators constructed dynamically on the trial goroutine key
by `(trialCtorStack, armCount)` so loop iterations share one consistent subset
per trial. `WeightedAlt.Pinned()` arms, unreached `Driver` operations under
`WithRequireOpsReached()`, and unreached `SingleFault` arms stay enabled so
coverage gates remain reachable.

When a trial calls `at.Target(label, score)`, `internal/shrink` maintains
independent top-`K` elite archives per label, mutating elite tapes round-robin
and routing candidates through `ChoiceTree` deduplication.

### `MakeFuzz` Split-From-Both-Ends Decoding

`assay.MakeFuzz(prop)` maps `testing.F` `[]byte` seeds onto the choice stream
without escape delimiters by consuming from both ends while `head <= tail`:

- **Right-to-left from `tail` (structure and lengths)**: `Bool`, weighted
  `Choice` (honoring `SpanRecursive` depth termination bias), Lehmer digits,
  and variable lengths draw minimal little-endian bytes from `tail`. Variable
  lengths return `minLen` (padding missing elements with shrink targets) when
  `tail - head <= minLen + lenWidth` and clamp `min(L, tail - head)` above
  `minLen`, so tiny fuzz inputs cannot trigger huge allocations.
- **Left-to-right from `head` (payloads)**: `Int`, `Uint`, `Float` dense legal
  ranks, `Bytes`, and `Runes` project minimal bytes from `head` into each
  generator's legal domain, defaulting to shrink targets once `head == tail`.
  Mutating payload bytes near `head` therefore preserves control framing stored
  at `tail`.

## 6. Self-Contained `assay1` Replay Wire Format and `testing/synctest` Safety

Every `ASSAY_REPLAY="assay1:..."` token is a self-contained binary payload
encoded in strict unpadded `base64url`:

| Wire segment | Encoding | Purpose |
| :--- | :--- | :--- |
| Flag byte | Bit `0` = prefix token, bit `1` = raw `flate`, bits `2..7` = `0` | Distinguishes complete runs from aborted/flushed prefixes and flags compression |
| `EnclosingFuncHash` | 8-byte little-endian `SHA-256` prefix | Matches compiler-suffix-stripped enclosing function independent of line numbers |
| `TestName` | Minimal LEB128 byte length + valid UTF-8 `t.Name()` | Verifies replay targets the exact test or subtest scope (prints `-run` hint on mismatch) |
| Span opcodes | `0x01..0x08` untagged `PushSpan`, `0x11..0x18` tagged `PushSpan`, `0x20` `PopSpan` | Reconstructs the exact 8-kind hierarchical span tree |
| Choice opcodes | `0x21..0x22` `Bool`, `0x23` zigzag `Int`, `0x24` LEB128 `Uint`, `0x25` `Float32`, `0x26` `Choice`, `0x27` `Bytes`, `0x28` UTF-8 `Runes`, `0x29` `Float64` | Validates every recorded choice against active generator bounds and alphabets |

Strict replay distinguishes the two token lifetimes:

- **Complete tokens** (normal trial return, including `at.Errorf` failures):
  require verbatim opcode, domain, and span agreement through EOF and reject
  unconsumed trailing events, premature draws past EOF, or `at.Discard`.
- **Prefix tokens** (`at.Fatalf`, `at.Discard`, panics, or mid-trial
  `at.FlushRepro()`): enforce verbatim matching up to prefix EOF, then drop
  strict span-close checks and continue deterministically from the active seed.
- **Bomb-protected decoding**: Raw `compress/flate` engages only when the raw
  stream is at most `1 MiB` and shrinks under compression. Decoding enforces a
  hard `1 MiB` decompressed ceiling and rejects non-canonical varints or
  non-canonical `NaN` bit patterns.

Finally, `Check` executes deterministically inside Go 1.25's
`testing/synctest.Test` fake-clock bubbles. It never calls `t.Run`,
`t.Parallel`, or `t.Deadline()` on `assay.TB`, and joins every per-trial worker
goroutine strictly over durably blocking channels before `Check` returns.
