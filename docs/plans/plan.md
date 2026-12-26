# Assay Implementation Plan

Derived from [docs/specs/README.md](../specs/README.md) (`47` requirements across `architecture.md`, `engine.md`, `runner.md`, `generators.md`, `law.md`, and `state.md`).

## Chunk 0: Module Scaffold, License, and Tooling Policy

- [x] Initialize root `go.mod` (`module github.com/greatliontech/assay`, `go 1.25`, zero `require`), Apache License 2.0 `LICENSE`, `.semrel.yaml`, and `.stipulator/policy.textproto` via `stipulator policy init` (`REQ-arch-packages`)
- [x] Verify `stipulator compile` and `stipulator verify --no-test` pass cleanly

## Chunk 1: `internal/ir` — Choice-IR, Dense Float Rank, Alphabets, Span Tree, and `"assay1:..."` Wire Codec

- [x] Implement the 7 Choice-IR primitives, exact `Card() (uint64, bool)`, `SpanKind` (`SpanRoot` plus wire `1..7`), span tree indexing, canonical recursive `reflect.Type` stringification, and SHA-256 identity/choice digests (`REQ-eng-primitives`, `REQ-eng-spans`, `REQ-run-seeding`, `REQ-arch-purity`)
- [x] Implement the $O(1)$ global dense legal rank bijection and boundary tables for `float32` and `float64` across all `(bits, flags)` combinations (`REQ-eng-float-rank`)
- [x] Implement `ByteAlphabet` and `RuneAlphabet` (`UTF8`, `AdversarialUTF8`, `ASCII`, `Alphabet`, `RuneTable`) with non-scalar stripping, full-domain `Card()` overflow checks, and bijective mixed-radix rank encoding (`REQ-eng-primitives`, `REQ-gen-bytes-string-rune`)
- [x] Implement canonical `"assay1:..."` wire encoder/decoder (`EncodeToken`/`DecodeToken`, strict unpadded base64url + CR/LF refusal, canonical minimal LEB128/zigzag varints, canonical IEEE-754 float bits, `<= 1 MiB` flate gate & decompression cap, trailing-byte refusal) and depth-0 `SpanDraw` `FlushRepro` text renderer (`REQ-run-replay-wire`, `REQ-run-eager-and-rendering`)
- [x] Update `"assay1:..."` wire target header to `1B flags + 8B EnclosingFuncHash + uvarint UTF-8 TestName`, closure-suffix stripping, and `-run` filter formatting (`REQ-run-replay-wire`, `REQ-run-seeding`, `REQ-run-eager-and-rendering`)
- [x] Verify with Four-Pillar Tier-1 tests, stdlib `testing.F` fuzzing of `DecodeToken`, `~100%` `-coverprofile` audit, `GOARCH=386` vet/test, `gomutant ephemeral`, vanilla `bench_test.go` + `pprof`/escape analysis, and `stipulator` witness bindings

## Chunk 2: `internal/choicetree` — Path-Compressed Patricia `ChoiceTree`, Exhaustion, and Boundary Search

- [x] Implement disjoint `uint64` `IntervalSet` ($O(\log m)$ stepping across `[0, math.MaxUint64]`), path-compressed Patricia prefix trie (`<= N - 1` internal nodes), `>256B` SHA-256 digest keying persisting across leaf splits, pre-accounted zero-weight/ineligible arms, and bottom-up exhaustion propagation (`REQ-eng-choicetree-patricia`, `REQ-eng-choicetree-sampling`, `REQ-arch-purity`)
- [x] Implement length distributions (`SmallLen`, `BoundaryLen`, `UniformLen`), synchronized diagonal boundary phase (`<= checks / 4`), `Mark`/`RewindReject`/`Abort` for four-mode filter/uniqueness soundness, Swarm unexhausted fallback without marking masked arms exhausted, and `MustExhaust` overflow/non-enumerable refusal checks (`REQ-eng-boundary-phase`, `REQ-eng-must-exhaust`, `REQ-eng-filter-modes`, `REQ-eng-swarm`, `REQ-gen-option-resolution`)
- [x] Add `HintSource` candidate steering and exact integer recursion-depth `4..15` linear bias plus depth-`16` forcing to `WalkCursor` (`REQ-eng-target`, `REQ-eng-spans`)
- [x] Verify with Four-Pillar Tier-1 tests including an independent brute-force recursive enumerator ground-truth oracle, `~100%` `-coverprofile` audit, `GOARCH=386` vet/test, `gomutant ephemeral`, vanilla `bench_test.go` + `pprof`/escape analysis, and `stipulator` witness bindings

## Chunk 3: `internal/shrink` — Deterministic Fixpoint Shrinker and `Target` Simulated Annealing

- [x] Implement deterministic step-budget fixpoint loop with visited-candidate SHA-256 digest cache and adaptive replay metadata (`REQ-eng-shrink-fixpoint`, `REQ-eng-spans`, `REQ-arch-purity`)
- [x] Implement structural and primitive shrink passes: `SpanCollection` (`ddmin`, binary-search length reduction, trim, dedup, adjacent swap with atomic length update), `SpanSubslice` (index-set shrinking + canonical Knuth-S skip-coin re-encoding), two-tier `SpanRecursive` lifting, monotonic primitive & IEEE-754 precision-halving probes, `Bytes`/`Runes` sequence shrinking, `Perm` Lehmer-code inversion decrements, coupled equal-scalar & alphabet-intersection sequence shrinking, and window-capped acyclic `i < j` paired-delta transfers (`REQ-eng-shrink-fixpoint`)
- [x] Implement `Target` simulated annealing scheduler with per-label top-`K` elite archives, round-robin selection, `NaN`/`±Inf` ordering, and structural span mutations sharing tape splice primitives (`REQ-eng-target`)
- [x] Verify with Four-Pillar Tier-1 tests, `~100%` `-coverprofile` audit, `GOARCH=386` vet/test, `gomutant ephemeral`, vanilla `bench_test.go` + `pprof`/escape analysis, and `stipulator` witness bindings

## Chunk 4: Cross-Package Tier-1 Deep Audit and Engine Hardening

- [x] Run read-only cross-package audit across `internal/ir`, `internal/choicetree`, and `internal/shrink` covering complexity/`pprof`, escape analysis, downstream root-`assay` consumer sufficiency, structured error purity, and coverage completeness
- [x] Land any hardening fixes and verify all Tier-1 suites and `stipulator` bindings remain green

## Chunk 5: Root `assay` — Runner, Trial Lifecycle, Config, `HealthCheck`, `ASSAY_REPLAY`, `MakeFuzz`, and `AssertShrinks`

- [x] Implement `TB`, `*T`, `Stats`, `DriverStats`, sealed `Option`, sealed `DriverOption`, and sealed `SwarmOption`, all 11 runner option constructors, core `*Gen[V]`/`Draw`/`Filter`/`Custom`, and internal 7-primitive Choice-IR draw/span methods on `*T` with normal-exit-only `PopSpan` and four-mode `Filter` soundness (`REQ-run-entrypoints`, `REQ-run-tb-surface`, `REQ-run-trial-methods`, `REQ-gen-composition`, `REQ-eng-spans`, `REQ-eng-filter-modes`, `REQ-arch-purity`)
- [x] Implement trial goroutine isolation (`runtime.Goexit()` unwinding + unexpected-`Goexit` sentinel, lazy per-trial `TempDir`/`Context` cancelled before recursive-`defer` LIFO `Cleanup`, `Fail/Panic > UnexpectedGoexit > Discard > Pass` outcome lattice, mutex-safe child-goroutine `TB` methods, `testing/synctest.Test` bubble safety) and `CallersFrames` inlining-aware `VerdictKey` (`REQ-run-trial-lifecycle`, `REQ-eng-verdict-identity`, `REQ-arch-synctest`, `REQ-arch-concurrency`)
- [x] Wire `Check` and `AssertShrinks` to `internal/choicetree` and `internal/shrink`: `AUTO` boundary phase and deduped walk with early `Stats.Exhausted` completion, `MustExhaust` loop and non-shrinkable contract refusals (`maxCases`, `WithSwarm()` conflict, `t.Target`, `Card()`/non-enumerable refusals), fixpoint shrinking with adaptive replay, `Target` simulated annealing routed through `ChoiceTree` (top-level non-discarded archive/`Stats.Targets` updates, shrink/replay no-op), and runner-level `WithSwarm()` trial-PRNG activation/inactivity gating (`REQ-eng-choicetree-sampling`, `REQ-eng-boundary-phase`, `REQ-eng-must-exhaust`, `REQ-eng-shrink-fixpoint`, `REQ-eng-swarm`, `REQ-eng-target`, `REQ-eng-spans`)
- [x] Implement deterministic seeding, two-class config precedence + strict ASCII env validation (`WithEnv`), non-driver `HealthCheck` checks (`zero-draw-vacuity` for `.Draw`, `discard-exhaustion`, `flaky-replay`), declarative coverage gates, eager output + `FlushRepro` + depth-0 `SpanDraw` failure rendering, strict `complete`/`prefix` `ASSAY_REPLAY`, split-from-both-ends `MakeFuzz`, and `AssertShrinks` (`REQ-run-seeding`, `REQ-run-config-precedence`, `REQ-run-healthcheck`, `REQ-run-coverage-gates`, `REQ-run-eager-and-rendering`, `REQ-run-makefuzz`, `REQ-run-replay-strict`)
- [x] Verify with Four-Pillar Tier-1 spy-`TB` positive/negative controls, `-race`, `testing/synctest.Test`, stdlib `testing.F` fuzzing of `MakeFuzz`, `~100%` `-coverprofile` audit, `GOARCH=386` vet/test, `gomutant ephemeral`, vanilla `bench_test.go` + `pprof`, and `stipulator` witness bindings

## Chunk 6: Retroactive Tier-1 Consolidation, Hygiene, and Generative Closed-Loop Oracles

- [x] Consolidate `internal/ir` test shards (`ir_models_wire_test.go` -> `ir_models_test.go`) into the four canonical Four-Pillar files (`ir_{laws,models,faults,contracts}_test.go` + `bench_test.go`), remove leaked consumer-tool rationale (`"freshness analyzers"`) from `internal/ir/ir.go`, and strip `Pillar 1..4` process labels
- [ ] Consolidate `internal/choicetree` test shards (`choicetree_{models_modes,models_sequences,depth,hints}_test.go` -> `choicetree_models_test.go`) into the four canonical Four-Pillar files, strip `Pillar 1..4` process labels, and add a generative finite dependent-grammar oracle verifying Patricia `ChoiceTree` (`AUTO` and `MustExhaust`, with `Mark`/`RewindReject`/`Abort`, `Swarm` masks, `HintSource` steering, and `>256B` digest nodes) against the independent recursive brute-force enumerator across randomized grammars (`REQ-eng-choicetree-patricia`, `REQ-eng-choicetree-sampling`, `REQ-eng-filter-modes`, `REQ-eng-swarm`, `REQ-eng-target`)
- [ ] Consolidate `internal/shrink` test shards (`shrink_models_{structural,primitives_target,coupled}_test.go` -> `shrink_models_test.go`; `shrink_contracts_{adaptive,scaling,target}_test.go` -> `shrink_contracts_test.go`), remove leaked consumer-tool rationale (`"freshness analyzers"`) from `internal/shrink/tape.go`, strip `Pillar 1..4` process labels, unify repetitive raw `Tape` fixtures onto a Choice-IR `ReplayCursor` program runner, and add a generative closed-loop `Shrink <-> ReplayCursor` oracle verifying determinism, fixpoint idempotency, domain/span legality, and analytical minimality (`REQ-eng-shrink-fixpoint`, `REQ-eng-spans`)

## Chunk 7: Root `assay` — Complete Generator Surface, Sealed Option Hierarchy, and Swarm

- [ ] Build the unified 6-mode generator contract harness (`AUTO`, `MustExhaust`, raw Choice-IR/Span framing audit, `AssertShrinks` + sibling-isolation adaptive replay, `ASSAY_REPLAY` + `MakeFuzz` totality, concurrent `-race` sharing) and deterministic distribution/anti-collapse + adversarial meta-shrinking harnesses first
- [ ] Implement the 9 compile-time sealed generator option interfaces (with `LenOption` embedding `BytesOption`, `StringOption`, and `DriverOption`) and left-to-right option resolution with panic validation (`REQ-gen-options-sealing`, `REQ-gen-option-resolution`)
- [ ] Implement `Bool`, `Chance`, `Int`, `Range`, `Fraction`/`Frac`, `Float`, `FloatRange`, `Bytes`, `String`, `Rune`, `Slice`, `DepSlice`, `UniqueSlice`, `UniqueSliceBy`, `MapOf`, `Perm`, `Subslice`, `Just`, `Sample`, `OneOf`, `Weighted`/`Alt`/`WeightedAlt`, `Map`, and `Deferred` with exact span framing, recursion depth `4..16` bias/forcing, four-mode filter/uniqueness soundness, and arbitrary-arity trial-PRNG Swarm masking (`REQ-gen-bool-int-frac`, `REQ-gen-float`, `REQ-gen-bytes-string-rune`, `REQ-gen-collections`, `REQ-gen-composition`, `REQ-eng-spans`, `REQ-eng-filter-modes`, `REQ-eng-swarm`, `REQ-arch-concurrency`)
- [ ] Verify with the 6-mode generator, distribution, and meta-shrinking harnesses, `-race`, `~100%` `-coverprofile` audit, `GOARCH=386` vet/test, `gomutant ephemeral`, vanilla `bench_test.go` + `pprof`, and `stipulator` witness bindings

## Chunk 8: Root `assay` — Typed Model-Based State-Machine Driver

- [ ] Build the 4-mode state-machine parity (`Run`, `Property`, `GenPlan`, `Replay`) and precondition-coupled `shrink-pre-drop` adversary harness first
- [ ] Implement `Operation`, `*UnitOp`, `*InputOp`, `Op`/`OpIn`/`OpOut`/`OpInOut` with unique immutable op identity, `Call`, `Step`, `Plan`, `WithSteps` and `DriverOption` (`WithSteps`/`LenOption`/`SwarmOption`) resolution in `NewDriver`, `Driver`, and `WithInvariant` (`REQ-state-ops`, `REQ-state-op-behavior`, `REQ-state-driver-invariants`, `REQ-arch-concurrency`)
- [ ] Implement generation-time eligibility masking, `shrink-pre-drop` (`SpanAction`+`SpanBranch`), all four execution modes (`Run`, `Property`, `GenPlan`, `Replay`), uniform draw-free/discard-free `*T` executor guard (including standalone `TB` wrapping), `MustExhaust` non-shrinkable refusal on a `Driver` constructed with `WithSwarm()`, `HealthCheck` `stateful-vacuity` and `Driver` `Run`/`GenPlan`/`Replay` `zero-draw-vacuity` accounting, and `Stats.Driver` (`DriverStats`) aggregation (`REQ-state-selection-and-shrink`, `REQ-state-modes`, `REQ-state-guard-and-bridge`, `REQ-state-stats`, `REQ-eng-must-exhaust`, `REQ-eng-swarm`, `REQ-run-healthcheck`)
- [ ] Verify with the 4-mode parity and `shrink-pre-drop` harness, `-race`, `~100%` `-coverprofile` audit, `GOARCH=386` vet/test, `gomutant ephemeral`, vanilla `bench_test.go` + `pprof`, and `stipulator` witness bindings

## Chunk 9: `assay/law` — Pure Public Consumer (`Diff`, Codecs, Differential, and Algebraic Laws)

- [ ] Build the pure black-box (`package law_test`, zero `internal/` imports) single-axiom `<==>` soundness and completeness harness first
- [ ] Implement `Diff`/`ErrDiff` built-ins (`Equal`, `Equaler`, `BytesEqual`, `SlicesEqual`, `ErrPresence`, `ErrIs`, `ErrClass`), `Codec`/`PrefixCodec` + all 7 codec laws, `Differential`, and all 5 algebraic laws importing strictly root `assay` and the Go standard library (`REQ-law-diffs`, `REQ-law-codecs`, `REQ-law-differential`, `REQ-law-algebraic`, `REQ-arch-packages`, `REQ-arch-concurrency`, `REQ-arch-purity`)
- [ ] Verify with the single-axiom `<==>` passing and fault-injected negative controls for every axiom, `-race`, `~100%` `-coverprofile` audit, `GOARCH=386` vet/test, `gomutant ephemeral`, and `stipulator` witness bindings

## Chunk 10: Module Purity Gate, Full `stipulator`/`gomutant` Verification, Benchmarks, and Cleanup

- [ ] Add cross-package AST purity and dependency-DAG test verifying zero external dependencies, exact two public packages (`assay`, `assay/law`), zero `internal/` imports in `assay/law`, zero unexported return types on exported functions/methods, zero `init()`, zero non-blank package-level `var`s, zero `flag`/`time`/`CGO`/`unsafe` imports, and zero `testing.Short()` reads (`REQ-arch-packages`, `REQ-arch-purity`, `REQ-arch-scope`)
- [ ] Bind all remaining requirements and pass `stipulator check --full` and `stipulator gate` across all 47 requirements with zero open gaps
- [ ] Run `gomutant` mutation verification across all production packages and resolve or attest any equivalent survivors
- [ ] Retarget local gitignored `spikes/vsrapid/` to production `github.com/greatliontech/assay` and run exclusive `mlock quiet` benchmark verification plus Tier-3 head-to-head acceptance verification
- [ ] Delete superseded `spikes/` (and its stale `.gitignore` entry), `docs/notes/design.md`, and completed `docs/plans/plan.md`, verifying `README.md` and `docs/specs/` stand alone cleanly
