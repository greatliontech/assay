# `WithMaxChecks`, `WithMinChecks` Floor, `MustExhaust` Option Strictness, `AssertShrinks` Hardening, `(*T).HasReached`, and `(*T).WithoutDraws`

Lands: Chunk 4

## Demonstrated Faults and Friction

1. **Missing `WithMaxChecks(n int)` ceiling for `ASSAY_CHECKS` CI sweeps (`config.go:685-698`)**:
   - `ASSAY_CHECKS=500` unconditionally overrides `assay.WithChecks(40)`, forcing heavy subprocess, sandbox, or compiler properties to run 500 trials unless CI splits `go test ./...` into separate invocations.
2. **`WithMinChecks(m)` fails against implicit `defaultChecks = 100`, while `MustExhaust` silently ignores `WithChecks(n)` (`config.go:675-698`)**:
   - Passing `assay.WithMinChecks(200)` without also repeating `assay.WithChecks(200)` resolves `checks = 100` and immediately fails with `"configured checks (100) is smaller than WithMinChecks(200)"`, forcing `WithChecks(N), WithMinChecks(N)` stutter at every call site.
   - Conversely, passing `assay.MustExhaust(480), assay.WithChecks(200)` silently discards `WithChecks(200)` instead of failing closed on contradictory runner options (unlike `MustExhaust` + `WithSwarm()`, which already fails closed).
3. **`AssertShrinks` bypasses `claimTestingTScope`, ignores coverage-gate `Option`s, and drops panic details (`runner.go:722-883`)**:
   - `AssertShrinks` derives its deterministic seed from `(t.Name(), faultPC)` via `extractRunIdentity` without calling `claimTestingTScope(t)`, allowing multiple `AssertShrinks` (or `Check` + `AssertShrinks`) calls on the same live `*testing.T` to share `(t.Name(), funcPC)` scopes silently.
   - Passing `RequireReached` or `RequireCoverage` to `AssertShrinks` is silently ignored instead of failing loud as an unsupported option contract error.
   - When `gen`, `fault`, or `minimal` panics or calls `at.Error(...)`, `AssertShrinks` discards `tr.errors` / `vr.errors`, hiding the panic message and stack site.
4. **Missing exported draw-lock guard `(*T).WithoutDraws` and read-only `(*T).HasReached` on `*assay.T` (`trial.go:1085-1105`, `render.go:216-217`)**:
   - Root `assay` already locks out `Gen.Draw`, `Driver.Run`, `Driver.Property`, `Discard`, and `RequireReached` inside `Driver` executors and invariants via `execGuardDepth`, yet `assay/law` (a pure public consumer importing zero `internal/` packages) cannot enforce that same draw-free invariant around evaluator callbacks (`SingleFault`, `Differential`, `DifferentialErr`, `Idempotent`, `Commutative`, `Associative`, `JoinSemilattice`) unless `*T` exports a draw-lock scope method.
   - Composable property constructors like `law.SingleFault` also need a pure, deterministic, replay-safe query `(*T).HasReached(label string) bool` to bias `AUTO` search toward unreached arms without mutating closure state across concurrent `Check` calls.
   - `RequireReached` failures when total required labels exceed `stats.Checks` lack a `WithMinChecks(N)` hint, and `RequireCoverage` fixed `%.2f%%` formatting (`render.go:216-217`) prints contradictory `RequireCoverage("x", 10.00%): 1999/20000 (10.00%)` and `0.00%` for `< 0.005%`.

*(Purity note: `var activeCheckScopes checkScopeGuard` in `runner.go` remains the sole non-blank package-level variable in production, synchronized under `g.mu`, evicted on `t.Cleanup`, and reset to `nil` when empty because Go 1.25 stdlib `testing.T` exposes no `unsafe`-free per-instance user attribute map.)*

## Causal Fix

1. **`WithMaxChecks(n int) Option`, `WithMinChecks(m int)` default floor, and `MustExhaust` + `WithChecks` refusal (`assay.go`, `config.go`)**:
   - `WithMaxChecks(n)` panics on `n <= 0`, and repeated `WithMaxChecks` options take `min` (symmetric to `WithMinChecks` taking `max`).
   - In `resolveRunConfig` (non-replay):
     - Reject `raw.mustExhaust && raw.hasChecks` (`"MustExhaust cannot be combined with WithChecks()"`), `raw.hasMinChecks && raw.hasMaxChecks && raw.minChecks > raw.maxChecks`, `raw.mustExhaust && raw.hasMaxChecks && raw.maxCases > raw.maxChecks`, and `raw.hasChecks && raw.hasMaxChecks && raw.checks > raw.maxChecks`.
     - When `raw.hasChecks` is false, initialize unset default checks to `checks = max(defaultChecks, raw.minChecks)`, clamped down to `min(checks, raw.maxChecks)` when `raw.hasMaxChecks` is true.
     - When `hasEnvChecks` is true, clamp `envChecks` via `if raw.hasMaxChecks && envChecks > raw.maxChecks { envChecks = raw.maxChecks }` before checking `checks < raw.minChecks`.
2. **`AssertShrinks` hardening and `EvalResult.Realized` wiring (`runner.go`, `assay_contracts_test.go`)**:
   - Call `claimTestingTScope(t)` in `AssertShrinks` right after stateless preconditions (`validateOuterTB`, nil `gen`/`fault`/`minimal`, `applyRunOptions(opts)`) and before `extractRunIdentity` / `resolveRunConfig`, updating `assay_contracts_test.go` to enforce the exact prologue order on both `Check` and `AssertShrinks` (permitting `claimTestingTScope` strictly inside `Check` and `AssertShrinks` in `runner.go`).
   - Fail `t` immediately if `len(cfg.gates) > 0` (`"AssertShrinks does not support RequireReached or RequireCoverage options"`).
   - Include formatted `tr.errors` / `vr.errors` in `AssertShrinks` unexpected-failure diagnostics, and wire `EvalResult.Realized` (on rejected non-`shrinkRejected` non-`contractErr` replays) plus initial discard taint into `shrink.Shrink` across both `Check` and `AssertShrinks`.
3. **`(*T).WithoutDraws(fn func(*T))`, `(*T).HasReached(label string) bool`, and coverage-gate diagnostics (`trial.go`, `runner.go`, `render.go`)**:
   - `(*T).WithoutDraws(fn func(*T))` panics if `t == nil` or inactive or `fn == nil`, closes the trial prologue, increments `t.execGuardDepth` for the dynamic extent of `fn(t)` (inheriting the guard into any `Cleanup` callback registered while active, sharing the single `execGuardDepth` mechanism with `runWithExecutorTB`), and fails `TB` immediately as a non-shrinkable contract error if `Draw`, `Driver.Run`, `Driver.Property`, `Discard`, or `RequireReached` is invoked inside `fn`.
   - `(*T).HasReached(label string) bool` panics on `label == ""` or inactive `*T`, returns `true` strictly during top-level `modeAuto` search trials when `label` already has `count >= 1` in the current `Check` run's committed non-discarded label map from prior completed trials, and returns `false` across `MustExhaust`, shrinking, flaky-replay verification, `ASSAY_REPLAY`, `AssertShrinks`, `MakeFuzz`, and standalone `Driver` bridges.
   - Format `RequireCoverage` percentages without rounding collisions and include a `WithMinChecks` hint on `RequireReached` failures when total required labels exceed `stats.Checks`.

## Verification

- Full closed fault matrix in `assay_faults_test.go`, `assay_models_test.go`, and `assay_contracts_test.go` (updating `wantAssayExports` and `*T` method closure for `WithMaxChecks`, `HasReached`, and `WithoutDraws`), `-race`, `100.0%` statement coverage, `GOARCH=386`, mutation probes, and `stipulator` bindings.
