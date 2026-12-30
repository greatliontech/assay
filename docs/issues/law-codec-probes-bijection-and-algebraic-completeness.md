# Single-Draw Shrinkable Codec Probes with `DecodeNoPanic` Attribution, `BijectionCanonical`/`Inverse`, and 3-Way `TotalOrder`/`JoinSemilattice` Checks

Lands: Chunk 6

## Demonstrated Gaps and Blind Spots

1. **`DecodeNoPanic` crash blindness and `drawEncodingProbes` 7-draw shrinking ceiling (`law/law.go:415-440, 513-544, 583-675`)**:
   - When `c.Decode(probe)` or re-`c.Encode(v)` panics in `DecodeNoPanic`, failure output prints 8 internal recipe draws (`x`, `raw`, `ins_pos`, `ins_bytes`, `flip_idx`, `flip_delta`, `del_pos`, `del_len`) without ever printing *which* probe panicked, *what byte slice* `probe` was passed to `Decode`, or whether `Decode` vs re-`Encode` panicked.
   - Because all 4 probes are drawn sequentially rather than through a single fixed-arity 4-arm `Weighted` `probe` generator with raw `Bytes` at arm `0` (and zero-weight masking on arms `1..3` when `len(refEnc) == 0`), failure reports always clutter output with 7 internal recipe draws instead of capturing the concrete `probe` `[]byte`, mutated-frame failures cannot switch to `[]byte{}` when empty input reproduces the fault, and `Bytes(0, 64)` caps raw probes at 64 bytes even when `len(refEnc) > 64`.
   - `TrailingGarbageRefused` and `PrefixFree` draw `trailing` / `suffix` *before* calling `c.Encode(x)`, printing irrelevant suffix draws when `Encode(x)` itself fails.
2. **One-sided `BijectionRoundTrip` (`law/law.go:478-496`)**:
   - `BijectionRoundTrip` checks only `Reverse(Forward(a)) == a` over `genA`. A buggy non-injective `Reverse` accepting non-canonical `B` values passes undetected unless callers construct a duplicate `[]byte`-wrapping `Codec[A]` just to call `Canonical`, and `Bijection[A, B]` lacks `.Inverse() Bijection[B, A]` and `BijectionCanonical`.
3. **1-of-3 pair checks in `TotalOrder` and `JoinSemilattice` (`law/law.go:787-791, 867-872`)**:
   - `TotalOrder` draws `(a, b, c)` and computes `ab, bc, ac` via `checkSkew`, yet checks antisymmetry `diff(u, v) == ""` only when `ab == 0` (ignoring `bc == 0` and `ac == 0`).
   - `JoinSemilattice` draws `(a, b, c)` yet checks idempotence only on `a` (ignoring `b, c`) and commutativity only on `(a, b)` (ignoring `(b, c)` and `(a, c)`).

## Causal Fix

1. **Unified single-draw `probe` generator + `DecodeNoPanic` `OnFailure` attribution + post-`Encode` suffix draws (`law/law.go`)**:
   - Replace `drawEncodingProbes(t, refEnc)` with `drawEncodingProbe(t, refEnc) []byte` drawing a single top-level `"probe"` byte slice via a fixed 4-arm `assay.Weighted` over stable full-grammar arm indices `0..3` (preserving `SpanBranch("0")` framing across `len(refEnc) > 0 -> len(refEnc) == 0` transitions so baseline `x` shrinks cleanly to empty-encoding targets even on non-empty raw-probe failures):
     - Arm 0 (weight `1`): `assay.Bytes(0, max(64, len(refEnc)+16))` (shrink target `[]byte{}`, shrinking raw-arm failures directly via `EvBytes` `ddmin`/length/alphabet to a minimal raw `[]byte`, and allowing mutated-arm failures to switch across to Arm `0` `[]byte{}` whenever empty input reproduces the fault while otherwise shrinking `x` and the active mutation arm).
     - Arms 1..3 (weight `1` when `len(refEnc) > 0`, weight `0` with inert `assay.Just([]byte(nil))` placeholders when `len(refEnc) == 0`): `deleted` (strict substring removal), `flipped` (1-byte XOR delta), and `inserted` (1..4 inserted bytes), each returning a tight-capacity non-aliasing `[]byte`.
   - In `DecodeNoPanic`, track active phase (`"Decode"` vs `"re-Encode"` + probe bytes / decoded value) in trial-local variables and register `t.OnFailure` formatting the exact crashing phase and byte slice `%x` (`[]byte{...}`).
   - In `TrailingGarbageRefused` and `PrefixFree`, call `c.Encode(x)` and check `err != nil` **before** drawing `"trailing"` / `"suffix"`.
   - Document in `law/doc.go` and codec-law Godoc that laws sampling raw/trailing byte frames (`Canonical`, `DecodeNoPanic`, `TrailingGarbageRefused`, `PrefixFree`) are search/fuzz properties rather than `MustExhaust` properties.
2. **`(Bijection[A, B]).Inverse()` and `BijectionCanonical` (`law/law.go`)**:
   - Add `(b Bijection[A, B]) Inverse() Bijection[B, A]` returning `Bijection[B, A]{Forward: b.Reverse, Reverse: b.Forward}`.
   - Add `BijectionCanonical[A, B any](genA *assay.Gen[A], genB *assay.Gen[B], b Bijection[A, B], diffA Diff[A], diffB Diff[B]) func(*assay.T)` panicking on nil `genA`, `genB`, `b.Forward`, `b.Reverse`, `diffA`, or `diffB`, verifying `Forward(a)` determinism (`diffB(b1, b2) == ""`), round-trip `Reverse(b1)` -> `diffA(gotA, a) == ""` and `Forward(gotA)` -> `diffB(reB, b1) == ""`, and canonical `Reverse(probeB)` strictness over `probeB` drawn from `genB` (whenever `Reverse(probeB)` returns `(v, nil)`, `Forward(v)` must succeed with `err == nil` and satisfy `diffB(reProbeB, probeB) == ""`).
3. **Full 3-element / 3-pair checks in `TotalOrder` and `JoinSemilattice` (`law/law.go`)**:
   - In `TotalOrder` when `diff != nil`, check antisymmetry across all three compared pairs `(a, b)` (`ab == 0`), `(b, c)` (`bc == 0`), and `(a, c)` (`ac == 0`).
   - In `JoinSemilattice`, check idempotence across all three drawn values `a, b, c` and commutativity across all three pairs `(a, b)`, `(b, c)`, and `(a, c)` before associativity.

## Verification

- Updated and new single-axiom duality matrices in `law/law_laws_test.go`, shrinking tests in `law/law_contracts_test.go` (verifying `draw probe = []byte{...}` concrete slice rendering without dead recipe draws, Arm `0` raw `EvBytes` shrinking including baseline `x` shrinking from `len(refEnc) > 0` down to an empty-encoding `len(refEnc) == 0` target on non-empty raw-probe failures, Arm `1..3 -> Arm 0` empty-input cross-arm shrinking, mutated-arm baseline+offset shrinking with `DecodeNoPanic` `OnFailure` crash attribution, and single-trial detection of antisymmetry/idempotence/commutativity breaches on `(b, c)` and `(a, c)`), `assay_contracts_test.go` (`Bijection` exported method set `["Inverse"]` and `BijectionCanonical` export), `100.0%` coverage, and mutation probes.
