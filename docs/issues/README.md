# Active Issue Queue (`v0.4.0`)

Tracked defects, vacuity hazards, scaling bottlenecks, and ergonomic consolidations scheduled in [../plans/plan.md](../plans/plan.md). Retire each issue file and its index row in the commit where its `Lands:` chunk completes.

| Issue | Summary | Lands |
| :--- | :--- | :--- |
| [flush-repro-driver-summary.md](flush-repro-driver-summary.md) | `FormatTapeSummary` omits `Driver` `SpanAction` traces on `t.FlushRepro()` | Chunk 2 |
| [choicetree-soak-intervalset-and-max-depth.md](choicetree-soak-intervalset-and-max-depth.md) | Flat `IntervalSet` $O(N^2)$ soak-run `memmove` and hardcoded recursion depth `16` in `choicetree` | Chunk 2 |
| [shrinker-pass-order-and-dedup.md](shrinker-pass-order-and-dedup.md) | Two-tier coarse-first shrinker schedule, rejected realized-tape memoization, full-sort probes, and metadata guards | Chunk 3 |
| [runner-check-bounds-assertshrinks-hasreached.md](runner-check-bounds-assertshrinks-hasreached.md) | `WithMaxChecks`, `WithMinChecks` floor, `MustExhaust`+`WithChecks` refusal, `AssertShrinks` hardening, `(*T).HasReached`, and `(*T).WithoutDraws` | Chunk 4 |
| [deferred-panic-poisoning-recursive-depth-runerange.md](deferred-panic-poisoning-recursive-depth-runerange.md) | `Deferred` `sync.Once` panic poisoning, `WithMaxDepth` / `Recursive`, and `RuneRange` | Chunk 4 |
| [makefuzz-diagnostics-and-weighted-recursion.md](makefuzz-diagnostics-and-weighted-recursion.md) | `MakeFuzz` zero drawn-value capture on failure and unweighted recursive choice blowup | Chunk 4 |
| [filter-checkpoint-and-driver-phase-scaling.md](filter-checkpoint-and-driver-phase-scaling.md) | Eager map cloning in `saveFilterCheckpoint` and per-trial symbolication/retention in `Driver` vacuity tracking | Chunk 4 |
| [counterexample-pointer-and-driver-rendering.md](counterexample-pointer-and-driver-rendering.md) | Exported pointer-safe `FormatValue`, `WithRequireOpsReached`, pre-mutation `Driver` replay, `InputOp.Format` decoupling, and step attribution | Chunk 5 |
| [law-erris-vacuity-and-errtarget.md](law-erris-vacuity-and-errtarget.md) | `law.ErrIs` unclassified-error vacuous pass and missing directional `law.ErrTarget` | Chunk 6 |
| [law-equaler-promotion-and-map-diffs.md](law-equaler-promotion-and-map-diffs.md) | `law.Equaler` value-addressability panic, nil-`want` false mismatch, sibling-field vacuity, `FormatValue` adoption, and `MapsEqual`/`MapDiff` | Chunk 6 |
| [law-trial-t-lifecycle-and-pure-adapters.md](law-trial-t-lifecycle-and-pure-adapters.md) | Trial-scoped draw-locked `*assay.T` across `SingleFault`, `Differential`, `DifferentialErr`, and algebraic laws with `Pure` / `Pure2` / `PureErr` | Chunk 6 |
| [law-purefault-builder-and-large-table-coverage.md](law-purefault-builder-and-large-table-coverage.md) | `law.PureFault` / `Fault.When` / `Fault.Check` builders and `SingleFault` unreached-arm search bias | Chunk 6 |
| [law-codec-probes-bijection-and-algebraic-completeness.md](law-codec-probes-bijection-and-algebraic-completeness.md) | Single-draw shrinkable codec probes with `DecodeNoPanic` attribution, `BijectionCanonical`/`Inverse`, and 3-way `TotalOrder`/`JoinSemilattice` checks | Chunk 6 |
