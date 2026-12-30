# `law.ErrIs` Unclassified-Error Vacuous Pass and Missing Directional `law.ErrTarget`

Lands: Chunk 6

## Demonstrated Fault and Reachable Path

- **Location**: `law/law.go:294-310` (`ErrIs`), `law/law.go:950-976` (`SingleFault`), `law/example_test.go:453-489`.
- **Reachable Fault**:
  1. In `law.SingleFault(gen, eval, nil, law.ErrIs(s1, ..., sN), faults)` with `N > 0`, adding a new fault arm `Fault{Name: "new-arm", Want: ErrNew}` while forgetting to add `ErrNew` to `law.ErrIs(s1, ..., sN)` passes construction because `ErrIs(s1, ..., sN)(ErrNew, nil)` returns `"error presence mismatch..." != ""`.
  2. At trial time, if `eval(t, faulted)` has a bug returning *any* unrelated non-nil error `gotWrong` that also matches none of `s1..sN`, `errors.Is(gotWrong, si) == false == errors.Is(ErrNew, si)` holds for all `1 <= i <= N`, so `ErrIs` returns `""` (match) and **silently passes a broken SUT returning the wrong error**.
  3. The identical silent degeneration to `ErrPresence()` occurs in `DifferentialErr` whenever `ref` and `sut` return two completely unrelated non-nil errors outside `{s1, ..., sN}`, and passing a `nil` sentinel element in `ErrIs(s1, nil)` silently ignores the broken `nil` argument.
  4. Furthermore, when a SUT returns a structured domain error matching both a category sentinel (`ErrSyntax`) and a cause sentinel (`ErrInvalidType`) while sibling arms expect bare `ErrSyntax`, symmetric `ErrIs(ErrSyntax, ErrInvalidType, ...)` forces authors to wrap every cause `Want` in a synthetic domain error wrapper and maintain a duplicated multi-sentinel list above every `SingleFault` table.

## Causal Fix

1. **Fail-closed `law.ErrIs(sentinels ...error)` (`law/law.go`)**:
   - Panic at construction if any element of `sentinels` is `nil` (`"law: ErrIs requires non-nil sentinel targets"`).
   - Keep `len(sentinels) == 0` identical to `ErrPresence()`.
   - When `len(sentinels) > 0` and `got != nil && want != nil`: after verifying `errors.Is(got, target) == errors.Is(want, target)` across all `target` in `sentinels`, if **zero** configured sentinels matched `want` (and therefore zero matched `got`), return a non-empty unclassified-error diagnostic (`fmt.Sprintf("unclassified error: want %v (got %v) matches none of %d configured ErrIs sentinels", want, got, len(targets))`).
2. **Directional `law.ErrTarget() ErrDiff` (`law/law.go`)**:
   - Check nilness agreement first (`(got == nil) == (want == nil)` returns `""` when both are `nil` and `"error presence mismatch..."` when nilness differs).
   - When both `got` and `want` are non-nil: if `errors.Is(got, want)` is `true`, return `""` immediately. Otherwise, if `want` does not implement a custom `Is(error) bool` method and implements `Unwrap() []error` containing at least one non-nil child (such as `errors.Join(ErrSyntax, ErrInvalidType)`), recursively require every **non-nil** child target in `Unwrap()` to match `got` (skipping any `nil` slice entries so `errors.Is(got, nil)` is never queried), and fail with a diagnostic naming the first unmatched target when any target misses.
   - Document clearly in `law/doc.go` and function Godoc which `Diff` constructors are symmetric equivalence relations (valid for `TotalOrder`, `Commutative`, `Associative`, `JoinSemilattice`, `Differential`, and `SingleFault`) versus directional `got`-against-`want` matchers (`ErrTarget`, designed for `SingleFault`, `Differential`, and `DifferentialErr`).

## Verification

- Paired positive and negative duality tests in `law/law_models_test.go`, `law_faults_test.go`, and `law_laws_test.go` covering `ErrIs(nil)` panic, `ErrIs` unclassified non-nil error rejection (both distinct `(e1, e2)` and identical unclassified `(e1, e1)`), `SingleFault` forgotten-sentinel immediate failure under `ErrIs`, `ErrTarget` single sentinel + `errors.Join` multi-sentinel conjunction + custom `Is(error) bool` + mixed-nil and empty-slice `Unwrap() []error` edge cases, `100.0%` coverage, and mutation probes.
