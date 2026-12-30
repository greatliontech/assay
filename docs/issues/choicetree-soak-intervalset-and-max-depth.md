# Flat `IntervalSet` $O(N^2)$ Soak-Run `memmove` and Hardcoded Recursion Depth `16`

Lands: Chunk 2

## Demonstrated Faults and Reachable Paths

1. **`IntervalSet.Add` $O(N^2)$ slice shifting (`internal/choicetree/interval.go:47-67`)**:
   - `IntervalSet` stores disjoint `[Lo, Hi]` intervals in a single flat `[]Interval` mutated via `slices.Insert` and `slices.Delete`.
   - On large soak runs (`ASSAY_CHECKS=50000` or `100000`) whose leading draw samples a wide 64-bit numeric or float rank space (`Int[int64]()`, `Frac()`, `Float[float64]()`), non-adjacent draws insert into the middle of the root node's `IntervalSet`, shifting $O(k)$ intervals on trial $k$ (~20 GB of `memmove` at $N = 50,000$).
2. **Hardcoded recursion depth cap `16` and boundary cutoff `4` (`internal/choicetree/cursor.go:271, 290, 298, 305`, `internal/choicetree/distributions.go:404-432`)**:
   - `WalkCursor.ChooseChoice` and `SampleWeightedChoice` hardcode boundary-phase recursion gating to `recDepth < 4`, linear termination bias to `recDepth >= 4`, and base-arm forcing to `recDepth >= 16`.
   - High-branching recursive AST or structured-document grammars (`b >= 3`, such as JSON, XML, or expression trees) need configurable depth bounds (such as `maxDepth = 3..6`, or `maxDepth = 24..32` for linear chains) without unrolling `maxDepth + 1` separate `Deferred` closures that forfeit single-`GenID` Tier-1 subtree lifting during shrinking.

## Causal Fix

1. **Segmented sorted-block `IntervalSet` (`internal/choicetree/interval.go`)**:
   - Structure `IntervalSet` over fixed-capacity sorted blocks (for example 32-interval leaf blocks with per-block `maxHi` summary keys, keeping small sets allocation-lean) so `Add` (including adjacent and overlapping interval coalescing across block boundaries), `Contains`, `Full`, and `NearestUnexhausted` run in sublinear / $O(\log m)$ operations with bounded local shifts and zero external dependencies.
   - Add a `bench_test.go` benchmark and scaling contract test inserting 50,000 pseudo-random non-adjacent `uint64` singletons into `IntervalSet` and verifying linear total time and exact equivalence against a flat reference model.
2. **Parameterized `maxRecDepth` in `ChooseChoice` and `SampleWeightedChoice` (`internal/choicetree/cursor.go`, `distributions.go`, `choice_modes.go`)**:
   - Export `const DefaultMaxRecDepth = 16` in `internal/choicetree` and thread `maxRecDepth int` into `WalkCursor.ChooseChoice` and `SampleWeightedChoice` (updating the two root callers in `choice_modes.go:675, 714` to pass `choicetree.DefaultMaxRecDepth` in Chunk 2 so `go test ./...` stays green at every commit before Chunk 4 threads per-`Deferred` depth bounds):
     - Force `firstPos` deterministically when `maxRecDepth > 0 && recDepth >= maxRecDepth` (emitting zero `ChoiceTree` steps).
     - Compute proportional integer linear bias onset `biasStart = max(1, maxRecDepth/4)` when `maxRecDepth >= 4` (or `biasStart = 1` when `2 <= maxRecDepth <= 3`). Gate `ChooseChoice`'s boundary phase (`cursor.go:305`) on `recDepth == 0 || recDepth < biasStart` (which equals `recDepth < 4` at `DefaultMaxRecDepth = 16`).
     - For `recDepth >= biasStart && recDepth < maxRecDepth`, set `span = uint64(maxRecDepth - biasStart + 1)`, `effFirst = span*firstWt + uint64(recDepth-biasStart+1)*otherTotal`, and `otherScale = uint64(maxRecDepth - recDepth)`.
     - Verify exact algebraic identity at `DefaultMaxRecDepth = 16` (`biasStart = 4`, `span = 13`, `effFirst = 13*firstWt + (d-3)*otherTotal`, `otherScale = 16 - d`) so all existing default-depth seeds remain bit-for-bit identical.

## Verification

- Ground-truth differential property tests in `internal/choicetree/choicetree_models_test.go` comparing the segmented `IntervalSet` against a flat reference model across random insertions, cross-block coalescing merges, boundary `0`/`math.MaxUint64`, `Full`, and `NearestUnexhausted` queries, plus `maxRecDepth` tests across `1, 2, 3, 4, 16, 32, 64`, `bench_test.go` profiling, `100.0%` coverage, `GOARCH=386`, and mutation probes.
