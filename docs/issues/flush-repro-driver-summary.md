# `FormatTapeSummary` Omits `Driver` `SpanAction` Traces on `t.FlushRepro()`

Lands: Chunk 2

## Demonstrated Fault and Reachable Path

- **Location**: `internal/ir/wire.go:463-546` (`FormatTapeSummary`), invoked by `(*runnerEnv).writeFlushRepro` (`render.go:46-64`) via `(*T).FlushRepro` (`trial.go:585-598`) when a property or state-machine executor calls `t.FlushRepro()` before a hang or crash.
- **Reachable Path**: `FormatTapeSummary` only inspects depth-0 `SpanDraw` frames (`drawDepth == 1`). Inside `Driver.Run` or `Driver.Property`, the state-machine loop emits a depth-0 `SpanCollection` containing `SpanAction` -> `SpanBranch(strconv.Itoa(opIdx))` subtrees (wrapping optional `InputOp` primitive draws) with zero `SpanDraw` frames at depth 0. Calling `t.FlushRepro()` inside a `Driver` operation executor or invariant prints the `ASSAY_REPLAY` command followed by an empty summary string `""`, hiding every executed operation index and input draw leading up to the crash or deadlock.

## Causal Fix

1. Extend `FormatTapeSummary` in `internal/ir/wire.go` to render depth-0 `SpanCollection` -> `SpanAction` sequences alongside depth-0 `SpanDraw` frames:
   - For each depth-0 `SpanAction`, extract the chosen operation index from its direct `EvChoice` event or direct `SpanBranch` tag and format its nested primitive draws (for example `step #0 (op 2) = ...` or `step #0 (op 1)`), handling open/prefix tapes cleanly when `FlushRepro()` runs mid-step or inside an executor after `PopSpan(SpanAction)`.
2. Preserve existing depth-0 `SpanDraw` formatting (`draw <label> = ...` / `draw #<idx> = ...`) verbatim while keeping nested `SpanDraw` scopes at depth `> 0` suppressed.

## Verification

- Update `internal/ir/ir_harness_test.go` (`FormatTapeSummary` oracle) and add unit and property tests in `internal/ir/ir_models_test.go` and root `assay_models_test.go` covering `FlushRepro` inside `Driver.Run` (both unit ops and input ops, complete and mid-run prefix tapes), `100.0%` statement coverage, and mutation probes.
