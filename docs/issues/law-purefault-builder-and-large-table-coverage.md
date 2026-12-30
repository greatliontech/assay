# `law.PureFault`, `Fault.When`, `Fault.Check`, and `SingleFault` Unreached-Arm Search Bias

Lands: Chunk 6

## Demonstrated Friction and Scaling Flake

1. **`law.Fault[V, R]` struct-literal boilerplate**:
   - Over 90% of real fault arms are deterministic `func(V) V` mutations requiring zero `*assay.T` draws. Spelling `law.Fault[MySpec, error]{Name: "...", Apply: func(_ *assay.T, s MySpec) MySpec { ... }, Want: ...}` repeats `[V, R]` and `_ *assay.T` across dozens of arms, forcing callers to invent local `mkFault` wrappers in every test file.
2. **Dynamic baseline-dependent error/diagnostic coordinates in `SingleFault`**:
   - Because `Fault.Want` is static (validated against `clean` at construction time), whenever a structured error or diagnostic carries coordinates derived from the drawn baseline `v` or faulted input `faulted` (such as `Path: base.TargetPath` or byte `Span` at `faulted.InjectOffset`), callers are forced to strip `Path`/`Span` into a coarse static code projection to use `SingleFault`.
3. **Coupon-collector `RequireReached` failures on large `SingleFault` tables (`law/law.go:938-971`)**:
   - `SingleFault` registers `t.RequireReached(faultNames...)` for all `N` arms and assigns uniform weight `1` to every eligible arm. Because each distinct drawn baseline `v` visits a fresh `ChoiceTree` node after the 25-trial boundary phase, trials `25..99` sample eligible arms uniformly at random with replacement (`E[trials] = N * H_N`). For `N = 20..80`, default or moderate check counts frequently miss 1-2 arms by coupon-collector probability even when every arm is eligible.

## Causal Fix

1. **`PureFault` constructor, `Fault.Post` field, and `(Fault[V, R]).When` / `(Fault[V, R]).Check` fluent modifiers (`law/law.go`)**:
   - Add optional field `Post func(base, faulted V, got R) string` to `Fault[V, R]` (`""` on match, non-empty diagnostic message on coordinate/detail mismatch, symmetric to `Pre func(V) bool` and disjoint from the fluent `Check` method name).
   - `PureFault[V, R any](name string, want R, apply func(V) V) Fault[V, R]`: panics immediately at construction if `name == ""` or `!utf8.ValidString(name)` or `apply == nil` (preventing a nil `apply` from hiding inside a non-nil closure wrapper), and returns `Fault[V, R]{Name: name, Want: want, Apply: func(_ *assay.T, v V) V { return apply(v) }}` with full Go type inference on `[V, R]`.
   - `(f Fault[V, R]) When(pre func(V) bool) Fault[V, R]`: value-receiver fluent copy modifier setting `f.Pre = pre` (`When(nil)` clears any prior precondition) without mutating the receiver.
   - `(f Fault[V, R]) Check(post func(base, faulted V, got R) string) Fault[V, R]`: value-receiver fluent copy modifier setting `f.Post = post` (`Check(nil)` clears any prior post-check) without mutating the receiver. In `SingleFault`, after `diff(got, clean) != ""` and `diff(got, f.Want) == ""` both succeed, if `f.Post != nil`, evaluate `f.Post(v, faulted, got)` and fail at a dedicated verdict site (`t.Fatalf("SingleFault (%s): Post(%s) failed: %s", f.Name, assay.FormatValue(faulted), cd)`) whenever `cd != ""`.
2. **Replay-safe unreached-arm search bias in `SingleFault` (`law/law.go`)**:
   - When building eligible arm weights in `SingleFault`, assign weight `32` when `!t.HasReached(fs[i].Name)` and weight `1` when `t.HasReached(fs[i].Name)` (and `0` when ineligible).
   - Because `(*assay.T).HasReached` is deterministic from prior completed trials in `AUTO` search and returns `false` across `MustExhaust`, shrinking, flaky-replay, `ASSAY_REPLAY`, and `MakeFuzz` (where `Choice` membership depends strictly on `w > 0` vs `w == 0`), unreached arms sweep deterministically in ~$1.1 N$ trials while replay, shrinking, and exhaustion remain 100% invariant.

## Verification

- Tests in `law/law_faults_test.go` (`PureFault` empty/invalid-UTF8 name and nil `apply` panics, `Fault.When` and `Fault.Check` immutability and `nil` clearing), `law/law_models_test.go` & `law_laws_test.go` (`Fault.Check` dynamic coordinate verification and distinct verdict shrinking, plus 60-arm `SingleFault` table converging 100% reliably across seeds within `80` checks under both default search and `WithSwarm()`, plus `ASSAY_REPLAY` and shrinking parity), `assay_contracts_test.go` (`Fault` struct fields and exported method set `["Check", "When"]`), `100.0%` coverage, and mutation probes.
