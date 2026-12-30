# Eager Map Cloning in `saveFilterCheckpoint` and Per-Trial Symbolication/Retention in `Driver` Vacuity Tracking

Lands: Chunk 4

## Demonstrated Bottlenecks and Reachable Paths

1. **Eager `maps.Clone` on every element of `UniqueSlice`, `UniqueSliceBy`, and `MapOf` (`choice_modes.go:242-303`, `generators.go:647, 691`)**:
   - Each element `0..n-1` of `UniqueSlice`, `UniqueSliceBy`, and `MapOf` executes inside `t.filterRetry`, which calls `saveFilterCheckpoint()`.
   - `saveFilterCheckpoint()` unconditionally runs `maps.Clone(t.trialLabels)` and `maps.Clone(t.trialTargets)` before attempt 0 even when zero rejections occur and the generator never calls `Classify`/`Event`/`Target`, causing $O(N \cdot L)$ map allocations per collection draw.
2. **Per-trial `runtime.CallersFrames` symbolication and `O(Checks)` slice retention in `Driver` vacuity tracking (`choice_modes.go:63-74`, `config.go:423-435`, `runner.go:440, 480-495, 519`)**:
   - Every `Driver` phase invocation calls `captureTrialInvokeStack()` (`runtime.Callers` + heap slice copy + `runtime.CallersFrames` symbolication + string building), and `executeSearch` appends every trial's `recordedTrialPhases` onto `searchDriverTrials` (`O(Checks)` retained memory on 50,000-trial soak runs).

## Causal Fix

1. **Undo-log checkpointing for `trialLabels` and `trialTargets` (`trial.go`, `choice_modes.go`)**:
   - Record an append-only undo log of newly added label keys and newly inserted or overwritten target entries on `*T` strictly when `Classify`, `Event`, or `Target` mutates `trialLabels`/`trialTargets` while `filterDepth > 0`, so `saveFilterCheckpoint()` and `rewindFilterRetryState()` perform zero map allocations whenever an attempt does not mutate `trialLabels` or `trialTargets`.
2. **Per-`runnerEnv` PC-stack symbolication cache and `O(distinct phases)` incremental vacuity aggregation (`config.go`, `runner.go`)**:
   - Cache symbolized invoke-stack strings keyed by caller PC digest/slice on `runnerEnv` (mutex-guarded) so repeated `Driver` trials from the same call site perform zero `runtime.CallersFrames` symbolications and zero string allocations after trial 1.
   - Aggregate stateful-vacuity phase observations incrementally in `executeSearch` in `O(distinct Driver phases)` memory rather than retaining `O(Checks)` per-trial phase slices, while preserving exact multi-trial vs single-trial layer-identity disambiguation required by `REQ-run-healthcheck` (`stateful-vacuity`).

## Verification

- Existing and extended `TestFilterModesAndOutcomeInteractionMatrix` (verifying exact `Classify`/`Event`/`Target` rollback on rejected attempts vs preservation on failing attempts when nested inside `UniqueSlice`/`Filter`), stateful-vacuity multi-trial vs loop/branch disambiguation tests, `50,000`-trial soak allocation/memory budget assertion in `assay_contracts_test.go`, `-race`, `100.0%` coverage, and mutation probes.
