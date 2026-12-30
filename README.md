# assay

[![Go Reference](https://pkg.go.dev/badge/github.com/greatliontech/assay.svg)](https://pkg.go.dev/github.com/greatliontech/assay)
[![CI](https://github.com/greatliontech/assay/actions/workflows/ci.yaml/badge.svg)](https://github.com/greatliontech/assay/actions/workflows/ci.yaml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`assay` provides zero-dependency property-based testing, exact finite domain exhaustion, integrated counterexample shrinking, native Go fuzzing integration, and typed model-based state-machine testing for Go. Companion package `github.com/greatliontech/assay/law` layers reusable comparison seams and property constructors for codecs, differential oracles, algebraic laws, and paired single-fault negative attribution on top of `assay`.

> [!WARNING]
> `assay` is in active pre-v1 (`v0.x`) development. Exported APIs and replay token internals may change between `v0.x` minor releases before `v1.0.0`.

## Core Capabilities

- **Zero external dependencies (`Go 1.25+`)**: Pure Go standard library across `assay` and `assay/law`, with no `init` functions and no cross-test persistent global state.
- **Integrated structural and coupled counterexample shrinking**: Shrinks scalars, Unicode strings, byte slices, collections, recursive structures, and state-machine traces directly over the recorded choice hierarchy while preserving failure verdict identity and relationships across dependent draws.
- **Deterministic seeding by default with opt-in exploration**: Derives a stable seed from test and caller identity on every `go test` run, with opt-in randomized exploration via `ASSAY_SEED=random` and explicit seed pinning via `WithSeed` or `ASSAY_SEED=<uint64>`.
- **Exact finite exhaustion (`MustExhaust`)**: Explores an entire finite choice space without replacement over a path-compressed choice tree and fails if the space exceeds the caller's bound or yields zero non-discarded checks.
- **Targeted score maximization and Swarm subset masking**: Guides search toward higher non-`NaN` objective scores via `T.Target` and varies active branch and operation subsets per trial via `WithSwarm`.
- **Native `testing.F` fuzzing bridge (`MakeFuzz`)**: Adapts any `func(*assay.T)` property into a deterministic `func(*testing.T, []byte)` fuzz target for `go test -fuzz`.
- **Typed model-isolated state-machine testing (`NewDriver`)**: Constructs immutable state-machine drivers over `Op`, `OpOut`, `OpIn`, and `OpInOut` where executors and `WithInvariant` checks never receive access to the mutable model pointer `*M`.
- **Reusable codec, bijection, differential, algebraic, and single-fault law kits (`assay/law`)**: Verifies complete-frame and prefix-delimited codecs, typed in-memory domain bijections, implementation-versus-reference equivalence, total orders, algebraic identities, and paired single-fault negative attribution (`Fault`, `SingleFault`).
- **`testing/synctest` bubble compatibility**: Performs zero ambient wall-clock reads and zero unsolicited filesystem reads, executing deterministically inside `testing/synctest` bubbles.

## Installation

Requires `Go 1.25` or newer:

```sh
go get github.com/greatliontech/assay
```

## Quick Start

Run any property inside a standard `func Test...(t *testing.T)` function with `assay.Check`:

```go
package sliceutil_test

import (
	"slices"
	"testing"

	"github.com/greatliontech/assay"
)

func TestDoubleReverse(t *testing.T) {
	assay.Check(t, func(t *assay.T) {
		xs := assay.Slice(assay.Range(-1000, 1000), 0, 32).Draw(t, "xs")
		t.Classify("empty", len(xs) == 0)
		t.Classify("non_empty", len(xs) > 0)

		got := slices.Clone(xs)
		slices.Reverse(got)
		slices.Reverse(got)
		if !slices.Equal(got, xs) {
			t.Fatalf("double reverse changed %v to %v", xs, got)
		}
	}, assay.RequireReached("empty", "non_empty"))
}
```

When a property fails, `assay.Check` verifies determinism, shrinks to a minimal counterexample sharing the initial failure verdict, formats top-level drawn values, and prints a copy-pasteable `ASSAY_REPLAY` command including the tested package's import path so it runs verbatim from any directory in a multi-package module:

```sh
ASSAY_REPLAY="assay1:..." go test github.com/acme/sliceutil -run '^TestDoubleReverse$'
```

Each `assay.Check` call owns one `t.Name()` target scope for deterministic seed derivation and `ASSAY_REPLAY` target verification. Calling `assay.Check` more than once on the same live `*testing.T` panics immediately with guidance to wrap each `assay.Check` call in its own `t.Run` subtest.

## Guides and Recipes

### Generators, Combinators, and Compile-Time Options

`*assay.Gen[V]` values are immutable and safe for concurrent reuse across goroutines:

- **Primitives**: `Bool`, `Chance`, `Int`, `Range`, `Frac` (`Fraction.Index`), `Float`, `FloatRange`, `Bytes` (`ByteAlphabet`, `ByteRange`), `Rune`, and `String` (`UTF8`, `AdversarialUTF8`, `ASCII`, `Alphabet`, `RuneTable`).
- **Collections**: `Slice`, prefix-dependent `DepSlice`, `UniqueSlice`, `UniqueSliceBy`, `MapOf`, `Perm`, `PermSlice`, and order-preserving `Subslice`.
- **Composition and recursion**: `Just`, `Sample`, `OneOf`, `Weighted` with `Alt`, `Map`, `Custom`, lazy recursive `Deferred`, and mode-sound `Gen.Filter`.
- **Compile-time sealed option subtyping**: Shared option constructors implement only the sealed interfaces where they apply. For example, `Uniform()` is accepted by `Int`, `Range`, and `FloatRange`, `WithSubnormal()` is accepted by `Float` and `FloatRange`, `WithNaN()` and `WithInf()` are accepted only by `Float`, length distributions (`SmallLen`, `BoundaryLen`, `UniformLen`) apply across `Bytes`, `String`, collection constructors, and `NewDriver`, rune alphabets (`UTF8`, `AdversarialUTF8`, `ASCII`, `Alphabet`, `RuneTable`) apply to `Rune` and `String`, and `WithSwarm()` applies to `Check`, `AssertShrinks`, and `NewDriver`.

```go
package catalog_test

import (
	"testing"

	"github.com/greatliontech/assay"
)

type account struct {
	id   int
	name string
}

type expr struct {
	lit      int
	children []expr
}

func TestGeneratorsAndCombinators(t *testing.T) {
	accountGen := assay.Custom(func(t *assay.T) account {
		return account{
			id:   assay.Range(1, 1000, assay.ShrinkTo(1), assay.Uniform()).Draw(t, "id"),
			name: assay.String(1, 16, assay.ASCII(), assay.SmallLen()).Draw(t, "name"),
		}
	})

	var exprGen *assay.Gen[expr]
	exprGen = assay.Weighted(
		assay.Alt(4, assay.Map(assay.Range(0, 10), func(v int) expr {
			return expr{lit: v}
		})),
		assay.Alt(1, assay.Deferred(func() *assay.Gen[expr] {
			return assay.Map(assay.Slice(exprGen, 1, 2), func(ch []expr) expr {
				return expr{children: ch}
			})
		})),
	)

	evenGen := assay.Int[int32]().Filter(func(n int32) bool {
		return n%2 == 0
	})

	roles := []string{"viewer", "editor", "admin"}

	assay.Check(t, func(t *assay.T) {
		enabled := assay.Bool().Draw(t, "enabled")
		sampled := assay.Chance(0.25).Draw(t, "sampled")
		even := evenGen.Draw(t, "even")
		ratio := assay.Frac().Draw(t, "ratio")
		anyFloat := assay.Float[float64](assay.WithSubnormal(), assay.WithInf(), assay.WithNaN()).Draw(t, "any_float")
		unitFloat := assay.FloatRange(-1.0, 1.0, assay.WithSubnormal(), assay.Uniform()).Draw(t, "unit_float")
		token := assay.Bytes(1, 16, assay.ByteRange('a', 'z'), assay.BoundaryLen()).Draw(t, "token")
		delim := assay.Rune(assay.ASCII()).Draw(t, "delim")
		label := assay.String(0, 24, assay.AdversarialUTF8(), assay.UniformLen()).Draw(t, "label")

		increasing := assay.DepSlice(func(t *assay.T, prefix []int) int {
			base := 0
			if len(prefix) > 0 {
				base = prefix[len(prefix)-1] + 1
			}
			return assay.Range(base, base+10).Draw(t, "next")
		}, 1, 5).Draw(t, "increasing")

		uniqueIDs := assay.UniqueSlice(assay.Range(1, 50), 1, 5).Draw(t, "unique_ids")
		t.Target("unique_ids", float64(len(uniqueIDs)))

		accounts := assay.UniqueSliceBy(accountGen, 0, 4, func(a account) int {
			return a.id
		}).Draw(t, "accounts")
		tags := assay.MapOf(assay.String(1, 8, assay.ASCII()), assay.Range(0, 9), 0, 4).Draw(t, "tags")
		orderedRoles := assay.Perm(roles).Draw(t, "ordered_roles")
		rankedRoles := assay.PermSlice(roles, 1, 2).Draw(t, "ranked_roles")
		chosenRoles := assay.Subslice(roles, 1, len(roles)).Draw(t, "chosen_roles")
		tier := assay.OneOf(assay.Just("free"), assay.Sample("pro", "enterprise")).Draw(t, "tier")
		tree := exprGen.Draw(t, "tree")

		pick := roles[ratio.Index(len(roles))]
		if pick == "" || tier == "" || len(token) == 0 || len(orderedRoles) != len(roles) || len(rankedRoles) == 0 || len(chosenRoles) == 0 {
			t.Fatalf("unexpected empty selection")
		}
		if even%2 != 0 || unitFloat < -1.0 || unitFloat > 1.0 || len(increasing) == 0 || len(uniqueIDs) == 0 {
			t.Fatalf("domain violation: enabled=%v sampled=%v float=%v delim=%q label=%q accounts=%d tags=%d tree=%v",
				enabled, sampled, anyFloat, delim, label, len(accounts), len(tags), tree)
		}
	})
}
```

### Exact Finite Exhaustion

Pass `assay.MustExhaust(maxCases)` to explore every reachable path in a finite domain without replacement. `Check` fails if the space is still unexhausted after `maxCases` executed trials or if every path discards:

```go
package access_test

import (
	"testing"

	"github.com/greatliontech/assay"
)

func TestAccessMatrixExhaustive(t *testing.T) {
	stats := assay.Check(t, func(t *assay.T) {
		role := assay.Sample("viewer", "editor", "owner").Draw(t, "role")
		archived := assay.Bool().Draw(t, "archived")
		override := assay.Bool().Draw(t, "override")

		writable := (role == "editor" && !archived) || (role == "owner" && (!archived || override))
		if archived && role == "editor" && writable {
			t.Fatalf("archived document must not be writable by editor")
		}
	}, assay.MustExhaust(32))

	if !stats.Exhausted || stats.Checks != 12 {
		t.Fatalf("got exhausted=%v checks=%d, want true and 12", stats.Exhausted, stats.Checks)
	}
}
```

### Model-Based State Machines

`assay.NewDriver` verifies stateful systems against a pure reference model `M` using typed operations (`Op`, `OpOut`, `OpIn`, `OpInOut`) and post-step invariants (`WithInvariant`). Model transitions compute independent value expectations or snapshots before execution, and SUT executors and invariant callbacks never receive `*M` in their lexical signatures. Modifiers `.Weight`, `.Pre`, and `.Format` return a new immutable operation identity, so bind modified operations before passing them to `NewDriver` and constructing `.Call` steps:

```go
package kv_test

import (
	"testing"

	"github.com/greatliontech/assay"
)

type kvStore struct {
	entries map[string]int
}

type putInput struct {
	key string
	val int
}

func buildKVDriver() (
	*assay.Driver[map[string]int, *kvStore],
	*assay.InputOp[map[string]int, *kvStore, putInput],
	*assay.InputOp[map[string]int, *kvStore, string],
	*assay.UnitOp[map[string]int, *kvStore],
	*assay.UnitOp[map[string]int, *kvStore],
) {
	keyGen := assay.String(1, 4, assay.Alphabet("abcd"))

	putOp := assay.OpInOut(
		"Put",
		func(*map[string]int) *assay.Gen[putInput] {
			return assay.Custom(func(t *assay.T) putInput {
				return putInput{
					key: keyGen.Draw(t, "key"),
					val: assay.Range(1, 100).Draw(t, "val"),
				}
			})
		},
		func(m *map[string]int, in putInput) bool {
			_, existed := (*m)[in.key]
			(*m)[in.key] = in.val
			return existed
		},
		func(t *assay.T, s *kvStore, in putInput, wantExisted bool) {
			_, gotExisted := s.entries[in.key]
			s.entries[in.key] = in.val
			if gotExisted != wantExisted {
				t.Fatalf("Put(%q) existed=%v, want %v", in.key, gotExisted, wantExisted)
			}
		},
	).Weight(4)

	delOp := assay.OpIn(
		"Delete",
		func(*map[string]int) *assay.Gen[string] { return keyGen },
		func(m *map[string]int, key string) { delete(*m, key) },
		func(_ *assay.T, s *kvStore, key string) { delete(s.entries, key) },
	).Weight(2)

	lenOp := assay.OpOut(
		"Len",
		func(m *map[string]int) int { return len(*m) },
		func(t *assay.T, s *kvStore, wantLen int) {
			if len(s.entries) != wantLen {
				t.Fatalf("Len() = %d, want %d", len(s.entries), wantLen)
			}
		},
	)

	resetOp := assay.Op(
		"Reset",
		func(m *map[string]int) { clear(*m) },
		func(_ *assay.T, s *kvStore) { clear(s.entries) },
	).Pre(func(m *map[string]int) bool { return len(*m) > 0 })

	drv := assay.NewDriver(
		[]assay.Operation[map[string]int, *kvStore]{putOp, delOp, lenOp, resetOp},
		assay.WithSteps(1, 20),
		assay.WithSwarm(),
	)
	drv = assay.WithInvariant(
		drv,
		func(m *map[string]int) int { return len(*m) },
		func(t *assay.T, s *kvStore, wantLen int) {
			if len(s.entries) != wantLen {
				t.Fatalf("entry count = %d, want %d", len(s.entries), wantLen)
			}
		},
	)
	return drv, putOp, delOp, lenOp, resetOp
}

func TestKVStoreStateMachine(t *testing.T) {
	drv, putOp, delOp, lenOp, resetOp := buildKVDriver()
	newModel := func() map[string]int { return make(map[string]int) }
	newSUT := func(*assay.T) *kvStore { return &kvStore{entries: make(map[string]int)} }

	// 1. Inline property execution across generated operation sequences.
	t.Run("Property", func(t *testing.T) {
		assay.Check(t, drv.Property(newModel, newSUT))
	})

	// 2. Pre-evaluated plans for custom setup or step-by-step orchestration.
	t.Run("GenPlan", func(t *testing.T) {
		planGen := drv.GenPlan(newModel)
		assay.Check(t, func(t *assay.T) {
			plan := planGen.Draw(t, "plan")
			plan.Run(t, newSUT(t))
		})
	})

	// 3. Deterministic zero-draw regression replay via typed .Call(...) values.
	t.Run("Replay", func(t *testing.T) {
		m := newModel()
		sut := &kvStore{entries: make(map[string]int)}
		drv.Replay(t, &m, sut,
			putOp.Call(putInput{key: "a", val: 7}),
			lenOp.Call(),
			delOp.Call("b"),
			resetOp.Call(),
		)
	})
}
```

### Native Go Fuzzing Bridge

`assay.MakeFuzz` turns any `func(*assay.T)` property into a `func(*testing.T, []byte)` target for `testing.F`:

```go
package netutil_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/greatliontech/assay"
)

func FuzzSplitHostPort(f *testing.F) {
	f.Add([]byte("seed"))
	f.Fuzz(assay.MakeFuzz(func(t *assay.T) {
		host := assay.String(1, 16, assay.Alphabet("abc123.-")).Draw(t, "host")
		port := assay.Range(1, 65535).Draw(t, "port")

		joined := fmt.Sprintf("%s:%d", host, port)
		gotHost, gotPort, ok := strings.Cut(joined, ":")
		if !ok || gotHost != host || gotPort == "" {
			t.Fatalf("unexpected cut on %q", joined)
		}
	}))
}
```

### Codec, Bijection, Differential, Algebraic, and Single-Fault Laws

Companion package `github.com/greatliontech/assay/law` provides ready-to-run `func(*assay.T)` properties backed by typed `Diff` (`ErrDiff = Diff[error]`, `SliceDiff`) comparison seams, covering byte codecs, typed in-memory bijections, single-return and error-returning differential equivalence (`Differential`, `DifferentialErr`), order and algebraic identities, and paired single-fault negative attribution (`Fault`, `SingleFault`, which automatically requires every declared fault arm to be reached via pre-draw `(*assay.T).RequireReached`). No function in `assay/law` accepts `*testing.T` or creates `t.Run` subtests internally, so wrap each `assay.Check` call in its own `t.Run` subtest when grouping multiple laws in one test:

```go
package wire_test

import (
	"cmp"
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"testing"

	"github.com/greatliontech/assay"
	"github.com/greatliontech/assay/law"
)

type taggedSpan struct {
	label string
	tags  []string
}

func (a taggedSpan) Equal(b taggedSpan) bool {
	return a.label == b.label && slices.Equal(a.tags, b.tags)
}

func TestCodecDifferentialAndAlgebraicLaws(t *testing.T) {
	u32Gen := assay.Int[uint32]()
	u32Codec := law.Codec[uint32]{
		Encode: func(v uint32) ([]byte, error) {
			return binary.BigEndian.AppendUint32(nil, v), nil
		},
		Decode: func(b []byte) (uint32, error) {
			if len(b) != 4 {
				return 0, errors.New("invalid uint32 frame length")
			}
			return binary.BigEndian.Uint32(b), nil
		},
	}

	t.Run("RoundTrip", func(t *testing.T) {
		assay.Check(t, law.RoundTrip(u32Gen, u32Codec, law.Equal[uint32]()))
	})
	t.Run("Canonical", func(t *testing.T) {
		assay.Check(t, law.Canonical(u32Gen, u32Codec))
	})
	t.Run("TrailingGarbage", func(t *testing.T) {
		assay.Check(t, law.TrailingGarbageRefused(u32Gen, u32Codec))
	})
	t.Run("Truncated", func(t *testing.T) {
		assay.Check(t, law.TruncatedRefused(u32Gen, u32Codec))
	})

	uvarintCodec := law.PrefixCodec[uint64]{
		Encode: func(v uint64) ([]byte, error) {
			return binary.AppendUvarint(nil, v), nil
		},
		DecodePrefix: func(b []byte) (uint64, int, error) {
			v, n := binary.Uvarint(b)
			if n <= 0 {
				return 0, 0, errors.New("invalid uvarint prefix")
			}
			return v, n, nil
		},
	}
	t.Run("PrefixFree", func(t *testing.T) {
		assay.Check(t, law.PrefixFree(assay.Int[uint64](), uvarintCodec, law.Equal[uint64]()))
	})

	type gridPos struct {
		Row int
		Col int
	}
	gridBijection := law.Bijection[int, gridPos]{
		Forward: func(idx int) (gridPos, error) {
			return gridPos{Row: idx / 16, Col: idx % 16}, nil
		},
		Reverse: func(p gridPos) (int, error) {
			return p.Row*16 + p.Col, nil
		},
	}
	t.Run("BijectionRoundTrip", func(t *testing.T) {
		assay.Check(t, law.BijectionRoundTrip(assay.Range(0, 255), gridBijection, law.Equal[int]()))
	})

	spanGen := assay.Custom(func(t *assay.T) taggedSpan {
		return taggedSpan{
			label: assay.String(1, 6, assay.ASCII()).Draw(t, "label"),
			tags:  assay.Slice(assay.String(1, 4, assay.ASCII()), 0, 4).Draw(t, "tags"),
		}
	})
	normalizeFast := func(in []taggedSpan) []taggedSpan {
		out := make([]taggedSpan, len(in))
		for i, sp := range in {
			tags := slices.Clone(sp.tags)
			slices.Sort(tags)
			out[i] = taggedSpan{label: sp.label, tags: slices.Compact(tags)}
		}
		return out
	}
	normalizeRef := func(in []taggedSpan) []taggedSpan {
		out := make([]taggedSpan, 0, len(in))
		for _, sp := range in {
			var uniq []string
			for _, tag := range sp.tags {
				if !slices.Contains(uniq, tag) {
					uniq = append(uniq, tag)
				}
			}
			slices.Sort(uniq)
			out = append(out, taggedSpan{label: sp.label, tags: uniq})
		}
		return out
	}
	t.Run("Differential", func(t *testing.T) {
		assay.Check(t, law.Differential(
			assay.Slice(spanGen, 0, 5),
			normalizeFast,
			normalizeRef,
			law.SliceDiff(law.Equaler[taggedSpan]()),
		))
	})

	errNegative := errors.New("negative input")
	fastIsqrt := func(n int) (int, error) {
		if n < 0 {
			return 0, fmt.Errorf("isqrt(%d): %w", n, errNegative)
		}
		if n < 2 {
			return n, nil
		}
		lo, hi := 1, n/2
		for lo < hi {
			mid := lo + (hi-lo+1)/2
			if mid <= n/mid {
				lo = mid
			} else {
				hi = mid - 1
			}
		}
		return lo, nil
	}
	refIsqrt := func(n int) (int, error) {
		if n < 0 {
			return 0, errNegative
		}
		r := 0
		for r+1 <= n/(r+1) {
			r++
		}
		return r, nil
	}
	t.Run("DifferentialErr", func(t *testing.T) {
		assay.Check(t, law.DifferentialErr(
			assay.Range(-20, 1000),
			fastIsqrt,
			refIsqrt,
			law.Equal[int](),
			law.ErrIs(errNegative),
		))
	})

	t.Run("TotalOrder", func(t *testing.T) {
		assay.Check(t, law.TotalOrder(assay.Int[int64](), cmp.Compare[int64], law.Equal[int64]()))
	})
	t.Run("JoinSemilattice", func(t *testing.T) {
		assay.Check(t, law.JoinSemilattice(
			assay.Range(-100, 100),
			func(a, b int) int { return max(a, b) },
			law.Equal[int](),
		))
	})

	t.Run("SingleFault", func(t *testing.T) {
		type endpoint struct {
			host    string
			port    int
			retries int
		}
		errEmptyHost := errors.New("empty host")
		errInvalidPort := errors.New("invalid port")
		errNegativeRetries := errors.New("negative retries")

		validateEndpoint := func(ep endpoint) error {
			if ep.host == "" {
				return errEmptyHost
			}
			if ep.port < 1 || ep.port > 65535 {
				return errInvalidPort
			}
			if ep.retries < 0 {
				return errNegativeRetries
			}
			return nil
		}
		endpointGen := assay.Custom(func(t *assay.T) endpoint {
			return endpoint{
				host:    assay.String(1, 12, assay.ASCII()).Draw(t, "host"),
				port:    assay.Range(1, 65535).Draw(t, "port"),
				retries: assay.Range(0, 5).Draw(t, "retries"),
			}
		})

		assay.Check(
			t,
			law.SingleFault(
				endpointGen,
				validateEndpoint,
				nil,
				law.ErrIs(errEmptyHost, errInvalidPort, errNegativeRetries),
				[]law.Fault[endpoint, error]{
					{
						Name: "empty-host",
						Apply: func(_ *assay.T, ep endpoint) endpoint {
							ep.host = ""
							return ep
						},
						Want: errEmptyHost,
					},
					{
						Name: "port-out-of-range",
						Apply: func(t *assay.T, ep endpoint) endpoint {
							ep.port = assay.OneOf(
								assay.Range(-100, 0),
								assay.Range(65536, 70000),
							).Draw(t, "bad_port")
							return ep
						},
						Want: errInvalidPort,
					},
					{
						Name: "negative-retries",
						Pre:  func(ep endpoint) bool { return ep.retries > 0 },
						Apply: func(_ *assay.T, ep endpoint) endpoint {
							ep.retries = -ep.retries
							return ep
						},
						Want: errNegativeRetries,
					},
				},
			),
			assay.WithSwarm(),
		)
	})
}
```

## Environment Variables

`assay` reads operator overrides from the environment via `os.LookupEnv` by default (or a custom lookup passed to `WithEnv`):

| Variable | Accepted Values | Effect |
| :--- | :--- | :--- |
| `ASSAY_REPLAY` | `"assay1:..."` | Replays a single recorded counterexample or prefix token in `Check` |
| `ASSAY_SEED` | Unsigned base-10 `uint64` or `"random"` | Overrides the default derived root seed when `WithSeed` is not set |
| `ASSAY_CHECKS` | Unsigned base-10 `int >= 1` | Overrides the target passing trial count in default search mode (default `100`) |
| `ASSAY_SHRINK_TRIALS` | Unsigned base-10 `int >= 0` | Overrides the shrink candidate trial budget (`0` disables shrinking, default `2000`) |
| `ASSAY_EAGER_REPRO` | `"0"` or `"1"` | Emits or suppresses per-trial `ASSAY_SEED` headers before each top-level trial |
| `ASSAY_VERBOSE` | `"0"` or `"1"` | Logs completion summaries and label hit distributions |

Code-level proof contracts (`MustExhaust`, `WithSeed`, `WithMinChecks`, `RequireReached`, and `RequireCoverage`) take precedence over environment overrides: `WithSeed` always wins over `ASSAY_SEED`, `MustExhaust` ignores `ASSAY_CHECKS`, and lowering `ASSAY_CHECKS` below `WithMinChecks` fails the run rather than weakening verification (`ASSAY_REPLAY` executes a single recorded trial and skips multi-trial checks). Malformed values for any set `ASSAY_*` variable fail immediately.

## Specifications

Canonical architecture and behavior specifications live in [docs/specs/README.md](docs/specs/README.md).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
