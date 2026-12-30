# Trial-Scoped Draw-Locked `*assay.T` Across `SingleFault`, `Differential`, `DifferentialErr`, and Algebraic Laws with `Pure` / `Pure2` / `PureErr`

Lands: Chunk 6

## Demonstrated Fault and Friction

- **Location**: `law/law.go:683-743` (`Differential`, `DifferentialErr`), `law/law.go:799-880` (`Idempotent`, `Commutative`, `Associative`, `JoinSemilattice`), `law/law.go:906-978` (`SingleFault`).
- **Empirical Failure Modes**:
  1. `assay.Check` executes every trial in a dedicated child goroutine (`runTrialGoroutine`). Whenever an effectful or fallible SUT, reference oracle, or formatter/operator needs `TempDir()`, `Context()`, `Cleanup()`, `FlushRepro()`, or `Fatalf()` on unexpected fixture/setup errors, callbacks lacking `*assay.T` are forced either to call the outer `*testing.T`'s `Fatalf`/`TempDir` from `assay`'s child goroutine (violating Go's `testing.T.FailNow` goroutine contract and breaking `assay` shrinking/replay) or to reconstruct `law.SingleFault(...)(at)` inside every trial body (re-running slice cloning, map allocation, UTF-8 checks, and `diff(f.Want, clean)` validation ~2,100 times per test).
  2. Conversely, if an evaluator callback receives `*assay.T` without locking out `Gen.Draw`, `Driver.Run`, and `Discard`, an accidental `Gen.Draw` or `t.Discard` inside `eval`, `sut`, `ref`, `fn`, `op`, or `join` consumes different choice events across paired evaluations or silently discards a failing fault evaluation.

## Causal Fix (Zero `*T` Combinator Proliferation, Enforced via `(*assay.T).WithoutDraws`)

1. **Pass `*assay.T` directly to evaluator and operation callbacks and wrap invocations in `t.WithoutDraws` (`law/law.go`)**:
   - `Differential[In, Out any](gen *assay.Gen[In], sut func(*assay.T, In) Out, ref func(*assay.T, In) Out, diff Diff[Out]) func(*assay.T)`
   - `DifferentialErr[In, Out any](gen *assay.Gen[In], sut func(*assay.T, In) (Out, error), ref func(*assay.T, In) (Out, error), valDiff Diff[Out], errDiff ErrDiff) func(*assay.T)`
   - `SingleFault[V, R any](gen *assay.Gen[V], eval func(*assay.T, V) R, clean R, diff Diff[R], faults []Fault[V, R]) func(*assay.T)`
   - `Idempotent[V any](gen *assay.Gen[V], fn func(*assay.T, V) V, diff Diff[V]) func(*assay.T)`
   - `Commutative[V, R any](gen *assay.Gen[V], op func(*assay.T, V, V) R, diff Diff[R]) func(*assay.T)`
   - `Associative[V any](gen *assay.Gen[V], op func(*assay.T, V, V) V, diff Diff[V]) func(*assay.T)`
   - `JoinSemilattice[V any](gen *assay.Gen[V], join func(*assay.T, V, V) V, diff Diff[V]) func(*assay.T)`
   - Execute every `sut`, `ref`, `eval`, `fn`, `op`, and `join` invocation (as well as optional `Fault.Post` post-checks configured via struct literal or `Fault.Check`, guarding any ambient `*assay.T` closure capture) inside `t.WithoutDraws(...)`, while leaving `Fault.Apply(t, v)` outside `t.WithoutDraws` so `Fault.Apply` remains free to draw fault parameters. Any `Gen.Draw`, `Driver.Run`, `Driver.Property`, `Discard`, or `RequireReached` call inside an evaluator fails closed immediately as a non-shrinkable contract error.
   - Keep `Codec[V]`, `PrefixCodec[V]`, `Bijection[A, B]`, `OrderPreserving`/`TotalOrder` comparators `cmp func(V, V) int`, `Fault.Pre`, `Fault.Post`, and `Diff[V]` free of `*assay.T` parameters in their signatures.
2. **Add full-type-inference pure adapters (`law/law.go`)**:
   - `Pure[In, Out any](fn func(In) Out) func(*assay.T, In) Out` (panics if `fn == nil`)
   - `Pure2[A, B, Out any](fn func(A, B) Out) func(*assay.T, A, B) Out` (panics if `fn == nil`)
   - `PureErr[In, Out any](fn func(In) (Out, error)) func(*assay.T, In) (Out, error)` (panics if `fn == nil`)

## Verification

- Duality, nil-panic precondition, `WithoutDraws` contract-refusal (verifying `Draw`, `Discard`, and `Driver.Run` inside `eval`/`sut`/`ref`/`fn`/`op`/`join` fail closed as contract errors while `Fault.Apply` draws succeed), and effectful `t.TempDir()` / `t.Context()` / `t.Cleanup()` isolation tests across `SingleFault`, `Differential`, `DifferentialErr`, `Idempotent`, `Commutative`, `Associative`, and `JoinSemilattice` in `law/law_{faults,laws,models,contracts}_test.go`, updated examples in `law/example_test.go` and `README.md`, `100.0%` coverage, and mutation probes.
