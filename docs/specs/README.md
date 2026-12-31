# Assay Specifications

Canonical specifications for `github.com/greatliontech/assay` (environment prefix `ASSAY_*`, replay token prefix `"assay1:"`).

- [architecture.md](architecture.md): Two-package dependency graph, stdlib-only purity, immutability and concurrency guarantees, `testing/synctest` compatibility, and scope boundaries.
- [engine.md](engine.md): Typed Choice-Sequence and Span-Tree IR, dense IEEE-754 float legal-rank bijection, path-compressed Patricia `ChoiceTree`, synchronized diagonal boundary search, `MustExhaust`, four-mode filter/uniqueness semantics, deterministic fixpoint and coupled shrinking, verdict identity, Swarm masking, and `Target` simulated annealing.
- [runner.md](runner.md): `Check`, `MakeFuzz`, `AssertShrinks`, `TB` and `T` trial lifecycle, two-class configuration precedence, `HealthCheck`, declarative coverage gates, crash-surviving eager reproduction, failure rendering, and the `"assay1:..."` replay wire format and strict replay state machine.
- [generators.md](generators.md): Complete root generator surface, domains, shrink targets, preconditions, `Fraction`, and the twelve-interface compile-time sealed option hierarchy.
- [law.md](law.md): `assay/law` comparison seams (`Diff`, `ErrDiff`), codec, prefix-codec, and typed bijection laws, differential oracles, algebraic laws, and paired single-fault negative attribution.
- [state.md](state.md): Root `assay` typed model-based state-machine driver (`NewDriver`, `Op*` constructors), model isolation, `WithInvariant`, generation-time masking and shrink-time precondition drop, all four execution modes, uniform draw-free/discard-free executor guard, and `DriverStats`.
- [harness.md](harness.md): Four-level acyclic verification stratification, Level 0 harness fault-injection self-tests, Level 1 self-auditing kernel wrappers, Level 2 hermetic `TB` spy and compositional meta-property AST oracle, and Level 3 single-axiom law duality.
