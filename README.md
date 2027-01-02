# assay

[![Go Reference](https://pkg.go.dev/badge/github.com/greatliontech/assay.svg)](https://pkg.go.dev/github.com/greatliontech/assay)
[![CI](https://github.com/greatliontech/assay/actions/workflows/ci.yaml/badge.svg)](https://github.com/greatliontech/assay/actions/workflows/ci.yaml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`assay` is a zero-dependency Go testing library for property-based testing, exact finite truth-table exhaustion, automatic counterexample shrinking, native `go test -fuzz` bridging, and model-based state-machine tests. Companion package `github.com/greatliontech/assay/law` provides ready-to-run checks for wire codecs, reference oracles, sort/merge laws, and single-fault error validation.

> [!WARNING]
> `assay` is in active pre-v1 (`v0.x`) development. Exported APIs and replay token internals may change between `v0.x` minor releases before `v1.0.0`.

## Installation

Requires Go 1.25 or newer:

```sh
go get github.com/greatliontech/assay
```

## First Test and Shrinking

Write a standard `Test...` function, pass `t` to `assay.Check`, and draw inputs inside `func(at *assay.T)`. You do not write custom shrinkers:

```go
package netutil_test

import (
	"errors"
	"fmt"
	"net"
	"strconv"
	"strings"
	"testing"

	"github.com/greatliontech/assay"
)

func splitHostPort(addr string) (string, int, error) {
	idx := strings.LastIndexByte(addr, ':')
	if idx <= 0 {
		return "", 0, errors.New("missing port")
	}
	host := strings.TrimSuffix(strings.TrimPrefix(addr[:idx], "["), "]")
	port, err := strconv.Atoi(addr[idx+1:])
	return host, port, err
}

func TestSplitHostPort(t *testing.T) {
	ipv4Gen := assay.Map(assay.Range(1, 254), func(n int) string {
		return fmt.Sprintf("192.0.2.%d", n)
	})
	hostGen := assay.OneOf(ipv4Gen, assay.Sample("::", "::1", "2001:db8::1"))

	assay.Check(t, func(at *assay.T) {
		host := hostGen.Draw(at, "host")
		port := assay.Range(1, 65535).Draw(at, "port")
		at.Classify("ipv6", strings.Contains(host, ":"))

		joined := net.JoinHostPort(host, strconv.Itoa(port))
		gotHost, gotPort, err := splitHostPort(joined)
		if err != nil || gotHost != host || gotPort != port {
			at.Fatalf("splitHostPort(%q) = (%q, %d, %v)", joined, gotHost, gotPort, err)
		}
	}, assay.RequireReached("ipv6"))
}
```

If `splitHostPort` naively splits on the first colon with `strings.Cut(addr, ":")`, `assay.Check` verifies that the failure is deterministic, shrinks the inputs to the smallest failing IPv6 host and port, and prints a self-contained replay command with zero failfiles written to disk:

```text
assay: property failed (failed on check #3, shrunk in 9 trials, seed=10847529018471029384) at hostport_test.go:38
  failure: splitHostPort("[::]:1") = ("", 0, strconv.Atoi: parsing ":]:1": invalid syntax)
  draw host = "::"
  draw port = 1
  reproduce: ASSAY_REPLAY="assay1:..." go test example.com/netutil -run '^TestSplitHostPort$'
```

## Two Ground Rules

1. **`t *testing.T` outside, `at *assay.T` inside**: Inside `func(at *assay.T)`, always report failures and allocate resources on `at` (`at.Fatalf`, `at.TempDir()`, `at.Context()`, `at.Cleanup(...)`, and `at.TestingTB()` for helpers expecting `testing.TB`). Never call outer `t` methods from inside a trial.
2. **One `assay.Check` per `t.Name()`**: Each `assay.Check` call claims its `*testing.T` scope so deterministic seeds and `ASSAY_REPLAY` tokens map to one unambiguous property. Wrap multiple checks in `t.Run` subtests.

## Four Ways to Test

### 1. Exact Finite Truth Tables (`assay.MustExhaust`)

Check every combination of a small finite input space without nested loops ([guide](docs/mental-model.md#choosing-an-execution-mode)):

```go
func canWrite(role string, archived, override bool) bool {
	if role == "owner" {
		return !archived || override
	}
	return role == "editor" && !archived
}

func TestCanWriteExhaustive(t *testing.T) {
	stats := assay.Check(t, func(at *assay.T) {
		role := assay.Sample("viewer", "editor", "owner").Draw(at, "role")
		archived := assay.Bool().Draw(at, "archived")
		override := assay.Bool().Draw(at, "override")

		got := canWrite(role, archived, override)
		if archived && (got != (role == "owner" && override)) {
			at.Fatalf("canWrite(%q, archived=true, override=%v) = %v", role, override, got)
		}
	}, assay.MustExhaust(32))

	if !stats.Exhausted || stats.Checks != 12 {
		t.Fatalf("got exhausted=%v checks=%d, want true and 12", stats.Exhausted, stats.Checks)
	}
}
```

### 2. Codecs, Oracles, and Error Validation (`assay/law`)

Test wire framing and validation error paths with reusable `func(*assay.T)` laws ([guide](docs/laws.md)):

```go
var (
	errEmptyHost = errors.New("empty host")
	errBadPort   = errors.New("port out of range")
)

type endpoint struct {
	host string
	port int
}

func validateEndpoint(ep endpoint) error {
	if ep.host == "" {
		return errEmptyHost
	}
	if ep.port < 1 || ep.port > 65535 {
		return errBadPort
	}
	return nil
}

func TestCodecAndValidationLaws(t *testing.T) {
	u32Codec := law.Codec[uint32]{
		Encode: func(v uint32) ([]byte, error) { return binary.BigEndian.AppendUint32(nil, v), nil },
		Decode: func(b []byte) (uint32, error) {
			if len(b) != 4 {
				return 0, errors.New("bad frame length")
			}
			return binary.BigEndian.Uint32(b), nil
		},
	}
	t.Run("RoundTrip", func(t *testing.T) {
		assay.Check(t, law.RoundTrip(assay.Int[uint32](), u32Codec, law.Equal[uint32]()))
	})

	epGen := assay.Custom(func(at *assay.T) endpoint {
		return endpoint{
			host: assay.String(1, 12, assay.RuneRange('a', 'z')).Draw(at, "host"),
			port: assay.Range(1, 65535).Draw(at, "port"),
		}
	})
	t.Run("ValidateEndpoint", func(t *testing.T) {
		assay.Check(t, law.SingleFault(epGen, law.Pure(validateEndpoint), nil, law.ErrTarget(),
			[]law.Fault[endpoint, error]{
				law.PureFault("empty-host", errEmptyHost, func(ep endpoint) endpoint {
					ep.host = ""
					return ep
				}),
				law.PureFault("zero-port", errBadPort, func(ep endpoint) endpoint {
					ep.port = 0
					return ep
				}),
			},
		))
	})
}
```

### 3. Stateful Systems (`assay.NewDriver`)

Drive a real stateful type alongside a small Go map or struct model ([guide](docs/state-machines.md)):

```go
type kvStore struct{ data map[string]string }
type putArgs struct{ key, val string }

func TestKVStoreDriver(t *testing.T) {
	keyGen := assay.Sample("a", "b", "c")
	putOp := assay.OpIn("Put",
		func(*map[string]string) *assay.Gen[putArgs] {
			return assay.Custom(func(at *assay.T) putArgs {
				return putArgs{
					key: keyGen.Draw(at, "key"),
					val: assay.String(1, 6, assay.RuneRange('a', 'z')).Draw(at, "val"),
				}
			})
		},
		func(m *map[string]string, in putArgs) { (*m)[in.key] = in.val },
		func(_ *assay.T, s *kvStore, in putArgs) { s.data[in.key] = in.val },
	)
	getOp := assay.OpInOut("Get",
		func(*map[string]string) *assay.Gen[string] { return keyGen },
		func(m *map[string]string, key string) string { return (*m)[key] },
		func(at *assay.T, s *kvStore, key, want string) {
			if s.data[key] != want {
				at.Fatalf("Get(%q) = %q, want %q", key, s.data[key], want)
			}
		},
	)

	drv := assay.NewDriver([]assay.Operation[map[string]string, *kvStore]{putOp, getOp})
	assay.Check(t, drv.Property(
		func() map[string]string { return make(map[string]string) },
		func(*assay.T) *kvStore { return &kvStore{data: make(map[string]string)} },
	))
}
```

### 4. Native Go Fuzzing (`assay.MakeFuzz`)

Reuse any `func(at *assay.T)` property directly as a `testing.F` fuzz target ([guide](docs/mental-model.md#choosing-an-execution-mode)):

```go
func FuzzSplitHostPort(f *testing.F) {
	f.Add([]byte("seed"))
	f.Fuzz(assay.MakeFuzz(func(at *assay.T) {
		host := assay.String(1, 16, assay.Alphabet("abc123.-")).Draw(at, "host")
		port := assay.Range(1, 65535).Draw(at, "port")
		joined := net.JoinHostPort(host, strconv.Itoa(port))
		gotHost, gotPort, err := splitHostPort(joined)
		if err != nil || gotHost != host || gotPort != port {
			at.Fatalf("splitHostPort(%q) = (%q, %d, %v)", joined, gotHost, gotPort, err)
		}
	}))
}
```

## Running in Development and CI

```sh
go test ./...                                                          # Deterministic derived seed
ASSAY_SEED=random go test -count=1 ./...                               # Randomized exploration (-count=1 skips test cache)
ASSAY_CHECKS=500 go test -count=1 ./...                                # Deeper CI sweep
ASSAY_REPLAY="assay1:..." go test example.com/netutil -run '^TestSplitHostPort$'
```

| Variable | Accepted Values | Effect |
| :--- | :--- | :--- |
| `ASSAY_REPLAY` | `"assay1:..."` | Replays one recorded counterexample or prefix token in `Check` |
| `ASSAY_SEED` | Unsigned base-10 `uint64` or `"random"` | Overrides the derived root seed when `WithSeed` is not set |
| `ASSAY_CHECKS` | Unsigned base-10 `int >= 1` | Overrides the target trial count in default search mode (default `100`) |
| `ASSAY_SHRINK_TRIALS` | Unsigned base-10 `int >= 0` | Overrides the shrink candidate budget (`0` disables shrinking, default `2000`) |
| `ASSAY_EAGER_REPRO` | `"0"` or `"1"` | Prints or suppresses per-trial `ASSAY_SEED` headers before each trial |
| `ASSAY_VERBOSE` | `"0"` or `"1"` | Logs trial counts, label hit rates, shrink progress, and Driver operation stats |

Code-level proof and bound options take precedence over environment overrides: `WithSeed` overrides `ASSAY_SEED`, `MustExhaust` ignores `ASSAY_CHECKS`, `WithMaxChecks` caps `ASSAY_CHECKS` sweeps on slow integration tests, and lowering `ASSAY_CHECKS` below `WithMinChecks` fails loudly rather than silently weakening coverage. Malformed `ASSAY_*` values fail the test immediately.

## Documentation

| Guide | What it covers |
| :--- | :--- |
| [Core Concepts and Running Properties](docs/mental-model.md) | Execution modes, `t` vs `at` lifecycle, coverage gates, budgets, and debugging hard failures |
| [Choosing and Composing Generators](docs/generators.md) | Scalars, `Frac`, UTF-8 strings, structs, finite subsets/permutations, and recursive trees |
| [Reusable Laws and Error Validation](docs/laws.md) | `Diff` and `ErrDiff`, wire codecs, reference oracles, sort/merge laws, and `SingleFault` tables |
| [Stateful Testing with NewDriver](docs/state-machines.md) | Model-isolated `Op*` constructors, invariants, `Replay` unit tests, and `GenPlan` interleaving |
| [Technical Design and Internals](docs/architecture.md) | Choice-sequence IR, three-tier fixpoint shrinking, Patricia `ChoiceTree`, and the `assay1` wire format |
| [Go Package Reference](https://pkg.go.dev/github.com/greatliontech/assay) | Exported API reference for `assay` and `assay/law` on `pkg.go.dev` |
| [Formal Specifications](docs/specs/README.md) | Canonical specification contracts maintained for `assay` contributors |

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
