# `MakeFuzz` Zero Drawn-Value Capture on Failure and Unweighted Recursive Choice Blowup

Lands: Chunk 4

## Demonstrated Faults and Reachable Paths

1. **`MakeFuzz` prints zero `draw <label> = ...` lines on failure (`fuzz.go:260-271`, `state.go:983`)**:
   - `runMakeFuzzTarget` executes `runOneTrial` with `captureDraws: false` and passes the resulting `trialResult` straight to `renderFuzzFailure(tr, cbOutputs)`. Because `t.captureDraws` is `false`, `tr.capturedDraws` is always empty and failing `go test -fuzz` runs never display the decoded `draw <label> = ...` values.
   - Meanwhile `state.go:983` (`captureReplay := t.captureDraws || t.mode == modeMakeFuzz`) allocates `executedSteps` and step-recording closures on every *passing* `Driver.Run` fuzz iteration.
2. **`fuzzDecoder.chooseChoice` ignores `Weighted` weights and recursion bias (`fuzz.go:93-113`, `choice_modes.go:723-724`)**:
   - `fuzzDecoder.chooseChoice` heap-allocates `var pos []uint64` on every choice and picks uniformly `pos[int(raw % uint64(len(pos)))]`, turning `Weighted(Alt(4, leaf), Alt(1, Slice(self, 1, 4)))` into a 50%/50% supercritical branching process (`E[children] = 1.25 > 1`) with zero intermediate termination bias until the hard cutoff at maximum recursion depth.
   - When `go test -fuzz`'s built-in `bytes.Repeat` mutator supplies repeated non-zero bytes, a single fuzz call can expand $2^{16}$ to $10^6$ AST nodes.

## Causal Fix

1. **Zero-overhead hot path + failing-seed capture replay in `runMakeFuzzTarget` (`fuzz.go`, `state.go`)**:
   - Keep `captureDraws: false` on the `MakeFuzz` execution hot path and simplify `state.go:983` to `captureReplay := t.captureDraws` (zero replay allocations on passing fuzz iterations).
   - When `tr.outcome == outcomeFail || tr.outcome == outcomeUnexpectedGoexit`, re-run `env.runOneTrial(trialSpec{mode: modeMakeFuzz, fuzz: newFuzzDecoder(data), captureDraws: true}, prop)` once to capture top-level `draw <label> = ...` values and `Driver` `OnFailure` replay traces (falling back to `tr` if a non-deterministic target does not fail on re-run).
2. **Weight-proportional, recursion-biased, zero-alloc `fuzzDecoder.chooseChoice` (`fuzz.go`, `choice_modes.go`)**:
   - Pass `(weights, firstPos, recDepth, maxRecDepth)` to `t.fuzz.chooseChoice`, compute exact integer effective weights `(effFirst, otherScale * uint64(wt))` using the shared proportional termination-bias formula from `choicetree` (with zero heap allocations), draw minimal little-endian tail bytes covering `totalWeight - 1`, and map `raw % totalWeight` into the cumulative effective-weight intervals. Every positive-weight arm remains reachable while recursive grammars stay subcritical on arbitrary fuzz byte streams.

## Verification

- Tests in `assay_models_test.go` and `assay_contracts_test.go` verifying `MakeFuzz` failure output includes `draw <label> = ...` and `drv.Replay(...)`, fallback behavior on non-deterministic fuzz callbacks, bounded node expansion on `bytes.Repeat([]byte{0xff}, 4096)` over recursive `Weighted` trees, `100.0%` coverage, `GOARCH=386`, and mutation probes.
