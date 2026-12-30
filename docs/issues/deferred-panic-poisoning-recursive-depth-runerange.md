# `Deferred` `sync.Once` Panic Poisoning, `WithMaxDepth` / `Recursive`, and `RuneRange`

Lands: Chunk 4

## Demonstrated Faults and Ergonomic Traps

1. **`Deferred` `sync.Once` panic poisoning (`generators.go:942-972`, `runner.go:604-661`)**:
   - `Deferred` initializes `resolved` inside `once.Do(...)`. If `fn()` panics (for example `Range(10, 5)` or a setup bug), Go's `sync.Once` marks `done = 1` with `resolved = nil`.
   - `handleSearchFailure` immediately runs `verifyFlakyReplay`, where `once.Do` is now a no-op and line 964 panics at a different site with `"assay: Deferred callback returned nil *Gen"`. Verdict mismatch causes `Check` to report `"flaky-replay failed with a different verdict identity"`, erasing the actual panic message and call stack.
2. **Hardcoded recursion depth cap and `Deferred` placement trap (`generators.go:942-972`, `choice_modes.go:694`, `README.md:108-118`, `example_test.go:185-194`)**:
   - `Deferred` hardcodes `maxDepth = 16`, forcing callers with branching trees (`b >= 3`) to unroll `maxDepth + 1` separate `Deferred` closures (breaking single-`GenID` Tier-1 subtree lifting).
   - Writing a forward-declared `g` assigned to `Weighted(leaf, Deferred(branch))` (as `README.md` and `ExampleOneOf` currently do) omits `SpanRecursive` around leaf draws, preventing Pass 1A `shrinkRecursiveLifting` from ever lifting a leaf out of an internal node when `Slice` has `min >= 1`.
3. **Missing `RuneRange(lo, hi rune) RuneOption` opposite `ByteRange(lo, hi byte) BytesOption` (`generators.go:238-289`)**:
   - Callers needing contiguous Unicode scalar ranges (`'a'..'z'`, `'0'..'9'`, `0x0100..0x017F`) must construct verbose `*unicode.RangeTable` struct literals with manual `R16`/`R32` and `Stride: 1` boilerplate.

## Causal Fix

1. **Panic-safe atomic lazy memoization in `Deferred` (`generators.go`)**:
   - Replace `sync.Once` with per-instance `atomic.Pointer[Gen[V]]` + `sync.Mutex`.
   - Fast path checks `resolvedPtr.Load() != nil` (single lock-free atomic load).
   - Slow path under `mu.Lock()` (`defer mu.Unlock()`): double-check `resolvedPtr.Load()`, run `r := fn()`, validate `if !r.valid() { panic("assay: Deferred callback returned nil *Gen") }`, and call `resolvedPtr.Store(r)` strictly after `r` is validated. If `fn()` panics or returns `nil`, `resolvedPtr` remains `nil`, so `verifyFlakyReplay` reproduces the exact original panic site and message deterministically.
2. **Sealed `DeferredOption`, `WithMaxDepth(maxDepth int)`, and `Recursive` (`assay.go`, `generators.go`, `choice_modes.go`, `trial.go`)**:
   - Add sealed `DeferredOption` interface (forming a 10-interface generator option hierarchy) and `WithMaxDepth(maxDepth int) DeferredOption` (panicking on `maxDepth < 1 || maxDepth > 64`, left-to-right last-wins, default `16`).
   - Update `Deferred[V any](fn func() *Gen[V], opts ...DeferredOption) *Gen[V]` (panicking on any `nil` option). Maintain a remaining-budget ceiling stack `(originDepth, ceilDepth)` on `*T` across `SpanRecursive` `pushSpan`/`popSpan` (starting from `(0, math.MaxInt)` at top level: on entering `SpanRecursive` with configured `ownMaxDepth` at 1-based global `SpanRecursive` depth `d` under `(parentOrigin, parentCeil)`, push `ceil = min(parentCeil, d + ownMaxDepth - 1)` and `origin = d - 1` when `ceil < parentCeil` else `parentOrigin`, passing `(effRecDepth = d - origin, effMaxDepth = ceil - origin)` into `WalkCursor.ChooseChoice`, `SampleWeightedChoice`, and `fuzzDecoder.chooseChoice`, and saving/restoring the stack depth alongside `recSpanDepth` in `saveFilterCheckpoint` / `rewindFilterRetryState` in `choice_modes.go`). This preserves bit-identical `(d, 16)` behavior at default depth, enforces the tighter ceiling across mutual recursion, and grants sequentially nested `Deferred` field generators their configured budget within any outer remaining ceiling.
   - Add `Recursive[V any](fn func(self *Gen[V]) *Gen[V], opts ...DeferredOption) *Gen[V]` implemented directly over `Deferred` (binding `self` to `Deferred(func() *Gen[V] { return fn(self) }, opts...)` and panicking upfront if `fn == nil`), eliminating forward-declaration boilerplate and wrapping the entire recursive sum in `SpanRecursive` by construction.
   - Update `ExampleOneOf` (`example_test.go`) and `Deferred` / `Recursive` Godoc (and `README.md` in Chunk 6) so every recursive example wraps the sum and lifts leaves in 1 step.
3. **`RuneRange(lo, hi rune) RuneOption` (`generators.go`)**:
   - Panic at construction if `!utf8.ValidRune(lo) || !utf8.ValidRune(hi) || lo > hi` (rejecting negative values, values `> utf8.MaxRune`, UTF-16 surrogate endpoints `0xD800..0xDFFF`, and inverted ranges).
   - Construct the exact contiguous scalar alphabet over `[lo, hi]` (automatically splitting around `0xD800..0xDFFF` when `lo < 0xD800 && hi > 0xDFFF`), shrinking toward `'a'` when `'a'` is in `[lo, hi]` else `lo`.

## Verification

- Tests in `assay_faults_test.go` (panicking `Deferred` callback preserving exact panic message/verdict without false `flaky-replay` error, `WithMaxDepth` and `RuneRange` preconditions), `assay_laws_test.go` and `assay_models_test.go` (`Recursive` 1-step leaf lifting from `Slice(self, 1, 2)`, `WithMaxDepth(1..64)` enforcement across direct, mutually-recursive, and sequentially-nested grammars including `Filter` retry rollback and Tier-1 `GenID` lifting, `RuneRange` spanning surrogate gap), `assay_contracts_test.go` (13-interface total `13x13` sealed option subtyping matrix covering the 10 generator option interfaces plus `Option`, `DriverOption`, and `SwarmOption`), `-race`, `100.0%` coverage, `GOARCH=386`, mutation probes, and `stipulator` bindings.
