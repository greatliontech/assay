# Reusable Laws and Error Validation (assay/law)

Package `github.com/greatliontech/assay/law` provides ready-to-run properties for wire codecs, reference oracles, sort/merge functions, and negative error-path validation.

## Three Rules of `assay/law`

1. **Every law returns `func(*assay.T)`**: Pass any law directly to `assay.Check(t, ...)` or `assay.MakeFuzz(...)`. Because `assay/law` never accepts `*testing.T` or creates subtests internally, wrap each `assay.Check` call in `t.Run` when grouping multiple laws.
2. **Evaluators run with draws locked**: Callbacks in `Differential`, `DifferentialErr`, algebraic laws, and `SingleFault` receive `at *assay.T` inside `at.WithoutDraws(...)`. Per-evaluation `at.TempDir()`, `at.Context()`, and `at.Cleanup()` work normally, while accidental `Draw` or `Discard` calls fail immediately. Wrap stateless functions with `law.Pure`, `law.Pure2`, or `law.PureErr`.
3. **Outcomes compare through `law.Diff[V]`**: A `Diff[V]` (`func(got, want V) string`) returns `""` when `got` and `want` match and a non-empty explanation when they differ.

## Choosing a `Diff` or `ErrDiff`

### Value Comparators (`law.Diff[V]`)

| Constructor | Compares | Notes |
| :--- | :--- | :--- |
| `law.Equal[V]()` | Any `comparable` type via `==` | Formats mismatches deterministically with `assay.FormatValue` |
| `law.Equaler[V]()` | Types with `Equal(V) bool` (`time.Time`, `netip.Addr`, domain types) | Handles nil interfaces and promoted value methods safely |
| `law.BytesEqual()` | `[]byte` via `bytes.Equal` | Treats `nil` and `[]byte{}` as equal |
| `law.SlicesEqual[E]()` | `[]E` of `comparable` elements | Treats `nil` and `[]E{}` as equal |
| `law.SliceDiff(elemDiff)` | `[]E` element-by-element under `elemDiff` | Reports length mismatch or first mismatching index |
| `law.MapsEqual[K, V]()` | `map[K]V` with `comparable` keys and values | Treats `nil` and empty maps as equal |
| `law.MapDiff[K, V](valDiff)` | `map[K]V` key-by-key under `valDiff` | Reports deterministic smallest key on mismatch |
| `law.AllDiff(d1, d2, ...)` | Sequential conjunction of comparators | Returns the first non-empty mismatch |

### Error Comparators (`law.ErrDiff`)

| Constructor | Symmetry | Best for | Behavior and pitfalls |
| :--- | :--- | :--- | :--- |
| `law.ErrPresence()` | Symmetric | Laws where only nil vs non-nil matters | Checks `(got == nil) == (want == nil)` |
| `law.ErrIs(s1, s2, ...)` | Symmetric | `DifferentialErr` over sentinel categories | Requires agreement on `errors.Is` across all listed sentinels and rejects unlisted errors |
| `law.ErrAs[E](diff)` | Symmetric (if `diff` is) | Comparing structured error fields across two implementations | Fails closed if either non-nil error does not match `E` via `errors.As` |
| `law.ErrClass(fn)` | Symmetric | Custom error bucketing when `got` and `want` are non-nil | **Trap**: if `fn` keeps only an error kind and drops fields like `Host` or `Port`, field bugs go unnoticed |
| `law.ErrTarget()` | Directional (`got` vs target `want`) | `SingleFault` and target specifications | Matches `nil`, sentinels via `errors.Is`, `law.TargetAs[E](want, diff)` structs, and `errors.Join(...)` conjunctions |

## Wire Codecs, Streaming Prefixes, and Typed Bijections

| Type | Signatures | Laws |
| :--- | :--- | :--- |
| `law.Codec[V]` | `Encode(V) ([]byte, error)` and `Decode([]byte) (V, error)` | `RoundTrip`, `Canonical`, `TruncatedRefused`, `TrailingGarbageRefused`, `OrderPreserving`, `DecodeNoPanic` |
| `law.PrefixCodec[V]` | `Encode(V) ([]byte, error)` and `DecodePrefix([]byte) (V, int, error)` | `PrefixFree` |
| `law.Bijection[A, B]` | `Forward(A) (B, error)`, `Reverse(B) (A, error)`, `.Inverse()` | `BijectionRoundTrip`, `BijectionCanonical` |

Run a standard framing suite against a complete-frame binary `Codec` in one `t.Run` loop:

```go
package frame_test

import (
	"cmp"
	"encoding/binary"
	"errors"
	"testing"

	"github.com/greatliontech/assay"
	"github.com/greatliontech/assay/law"
)

type packetKey struct{ epoch uint16 }

func comparePacketKey(a, b packetKey) int { return cmp.Compare(a.epoch, b.epoch) }

func TestPacketKeyCodecLaws(t *testing.T) {
	keyGen := assay.Map(assay.Int[uint16](), func(e uint16) packetKey { return packetKey{epoch: e} })
	codec := law.Codec[packetKey]{
		Encode: func(k packetKey) ([]byte, error) { return binary.BigEndian.AppendUint16(nil, k.epoch), nil },
		Decode: func(b []byte) (packetKey, error) {
			if len(b) != 2 {
				return packetKey{}, errors.New("expected 2-byte packet key")
			}
			return packetKey{epoch: binary.BigEndian.Uint16(b)}, nil
		},
	}

	for _, tc := range []struct {
		name string
		prop func(*assay.T)
	}{
		{"RoundTrip", law.RoundTrip(keyGen, codec, law.Equal[packetKey]())},
		{"Canonical", law.Canonical(keyGen, codec)},
		{"TruncatedRefused", law.TruncatedRefused(keyGen, codec)},
		{"TrailingGarbageRefused", law.TrailingGarbageRefused(keyGen, codec)},
		{"OrderPreserving", law.OrderPreserving(keyGen, codec, comparePacketKey)},
		{"DecodeNoPanic", law.DecodeNoPanic(keyGen, codec)},
	} {
		t.Run(tc.name, func(t *testing.T) { assay.Check(t, tc.prop) })
	}
}
```

For streaming frames where a buffer can hold trailing bytes from the next message, test `law.PrefixCodec` with `law.PrefixFree`:

```go
func TestLengthPrefixedFramePrefixFree(t *testing.T) {
	prefixCodec := law.PrefixCodec[[]byte]{
		Encode: func(payload []byte) ([]byte, error) {
			return append(binary.AppendUvarint(nil, uint64(len(payload))), payload...), nil
		},
		DecodePrefix: func(buf []byte) ([]byte, int, error) {
			n, hdrLen := binary.Uvarint(buf)
			if hdrLen <= 0 || uint64(len(buf)-hdrLen) < n {
				return nil, 0, errors.New("incomplete frame")
			}
			end := hdrLen + int(n)
			return slices.Clone(buf[hdrLen:end]), end, nil
		},
	}
	assay.Check(t, law.PrefixFree(assay.Bytes(0, 64), prefixCodec, law.BytesEqual()))
}
```

For typed in-memory conversions such as `"row:col"` coordinates, test `law.Bijection` without converting through `[]byte`:

```go
type gridCell struct{ row, col int }

func parseAxis(s string) (int, error) {
	if s == "" || (len(s) > 1 && s[0] == '0') || strings.TrimLeft(s, "0123456789") != "" {
		return 0, errors.New("non-canonical axis")
	}
	v, err := strconv.Atoi(s)
	if err != nil || v > 999 {
		return 0, errors.New("out of range")
	}
	return v, nil
}

func TestGridCellBijection(t *testing.T) {
	cellGen := assay.Custom(func(at *assay.T) gridCell {
		return gridCell{row: assay.Range(0, 999).Draw(at, "row"), col: assay.Range(0, 999).Draw(at, "col")}
	})
	bij := law.Bijection[gridCell, string]{
		Forward: func(c gridCell) (string, error) { return fmt.Sprintf("%d:%d", c.row, c.col), nil },
		Reverse: func(s string) (gridCell, error) {
			left, right, ok := strings.Cut(s, ":")
			if !ok {
				return gridCell{}, errors.New("missing colon")
			}
			r, rErr := parseAxis(left)
			c, cErr := parseAxis(right)
			if rErr != nil || cErr != nil {
				return gridCell{}, errors.New("invalid coordinate")
			}
			return gridCell{row: r, col: c}, nil
		},
	}

	probeGen := assay.OneOf(assay.String(0, 9, assay.Alphabet("0123456789:+")), assay.Just("01:2"))
	t.Run("Canonical", func(t *testing.T) {
		assay.Check(t, law.BijectionCanonical(cellGen, probeGen, bij, law.Equal[gridCell](), law.Equal[string]()))
	})
	t.Run("InverseRoundTrip", func(t *testing.T) {
		textGen := assay.Map(cellGen, func(c gridCell) string { return fmt.Sprintf("%d:%d", c.row, c.col) })
		assay.Check(t, law.BijectionRoundTrip(textGen, bij.Inverse(), law.Equal[string]()))
	})
}
```

## Differential Oracles (`Differential`, `DifferentialErr`)

Compare an optimized routine against an obviously-correct reference implementation. Use `law.Pure` or `law.PureErr` for stateless functions, or accept `at *assay.T` directly when each side needs an isolated `at.TempDir()`:

```go
var errNotFound = errors.New("key not found")

type searchQuery struct {
	sorted []int
	target int
}

func fastLookup(q searchQuery) (int, error) {
	idx, ok := slices.BinarySearch(q.sorted, q.target)
	if !ok {
		return -1, errNotFound
	}
	return idx, nil
}

func linearLookup(q searchQuery) (int, error) {
	idx := slices.Index(q.sorted, q.target)
	if idx < 0 {
		return -1, errNotFound
	}
	return idx, nil
}

func TestDifferentialOracles(t *testing.T) {
	t.Run("PureLookup", func(t *testing.T) {
		queryGen := assay.Custom(func(at *assay.T) searchQuery {
			xs := assay.UniqueSlice(assay.Range(-50, 50), 0, 16).Draw(at, "xs")
			slices.Sort(xs)
			return searchQuery{sorted: xs, target: assay.Range(-50, 50).Draw(at, "target")}
		})
		assay.Check(t, law.DifferentialErr(
			queryGen, law.PureErr(fastLookup), law.PureErr(linearLookup),
			law.Equal[int](), law.ErrIs(errNotFound),
		))
	})

	t.Run("EffectfulTempDir", func(t *testing.T) {
		linesGen := assay.Slice(assay.String(1, 12, assay.RuneRange('a', 'z')), 0, 8)
		diskJoin := func(at *assay.T, lines []string) string {
			p := at.TempDir() + "/manifest.txt"
			_ = os.WriteFile(p, []byte(strings.Join(lines, "\n")), 0o600)
			raw, _ := os.ReadFile(p)
			return string(raw)
		}
		memJoin := func(_ *assay.T, lines []string) string { return strings.Join(lines, "\n") }
		assay.Check(t, law.Differential(linesGen, diskJoin, memJoin, law.Equal[string]()), assay.WithMaxChecks(40))
	})
}
```

## Order and Algebraic Laws

- `law.TotalOrder(gen, cmp, diff)`: checks reflexivity, skew-symmetry, transitivity, and antisymmetry (`diff == nil` checks a total preorder).
- `law.Idempotent(gen, fn, diff)`: checks `fn(fn(x)) == fn(x)` for normalizers and canonicalizers.
- `law.Commutative(gen, op, diff)` and `law.Associative(gen, op, diff)`: check order and grouping invariance separately.
- `law.JoinSemilattice(gen, join, diff)`: checks idempotence, commutativity, and associativity together for set/tag merges.

```go
type semver struct{ major, minor, patch int }

func compareSemver(a, b semver) int {
	return cmp.Or(cmp.Compare(a.major, b.major), cmp.Compare(a.minor, b.minor), cmp.Compare(a.patch, b.patch))
}

func mergeTagSets(a, b []string) []string {
	out := append(slices.Clone(a), b...)
	slices.Sort(out)
	return slices.Compact(out)
}

func TestOrderAndMergeLaws(t *testing.T) {
	verGen := assay.Custom(func(at *assay.T) semver {
		return semver{
			major: assay.Range(0, 10).Draw(at, "major"),
			minor: assay.Range(0, 20).Draw(at, "minor"),
			patch: assay.Range(0, 50).Draw(at, "patch"),
		}
	})
	t.Run("SemverTotalOrder", func(t *testing.T) {
		assay.Check(t, law.TotalOrder(verGen, compareSemver, law.Equal[semver]()))
	})
	t.Run("CleanPathIdempotent", func(t *testing.T) {
		rawPathGen := assay.Map(assay.Slice(assay.Sample("api", "v1", ".", "..", ""), 1, 6),
			func(segs []string) string { return "/" + strings.Join(segs, "/") })
		assay.Check(t, law.Idempotent(rawPathGen, law.Pure(path.Clean), law.Equal[string]()))
	})
	t.Run("TagMergeJoinSemilattice", func(t *testing.T) {
		tagSetGen := assay.Subslice([]string{"admin", "audit", "billing", "read", "write"}, 0, 5)
		assay.Check(t, law.JoinSemilattice(tagSetGen, law.Pure2(mergeTagSets), law.SlicesEqual[string]()))
	})
}
```

## Testing Validation and Error Paths (`SingleFault`)

`law.SingleFault` tests negative error paths without letting broken baseline inputs pass by coincidence. On every trial, it first verifies that a drawn baseline input produces `clean` (`nil` for `error`), then applies one eligible `law.Fault` mutation and checks that the evaluator produces that fault's expected outcome. It also requires every declared fault arm to be reached and biases search 32:1 toward unreached arms.

### Step 1: Sentinel Errors with `PureFault` and `When`

```go
var (
	errMissingRoute = errors.New("missing route")
	errBadTimeout   = errors.New("invalid timeout")
)

type routeConfig struct {
	path      string
	timeoutMS int
}

func validateRoute(cfg routeConfig) error {
	if !strings.HasPrefix(cfg.path, "/") {
		return errMissingRoute
	}
	if cfg.timeoutMS < 1 || cfg.timeoutMS > 60000 {
		return errBadTimeout
	}
	return nil
}

func routeConfigGen(maxTimeout int) *assay.Gen[routeConfig] {
	return assay.Custom(func(at *assay.T) routeConfig {
		return routeConfig{
			path:      "/" + assay.String(1, 10, assay.RuneRange('a', 'z')).Draw(at, "slug"),
			timeoutMS: assay.Range(100, maxTimeout).Draw(at, "timeout_ms"),
		}
	})
}

func TestValidateRouteSentinels(t *testing.T) {
	assay.Check(t, law.SingleFault(routeConfigGen(60000), law.Pure(validateRoute), nil, law.ErrTarget(),
		[]law.Fault[routeConfig, error]{
			law.PureFault("missing-slash", errMissingRoute, func(c routeConfig) routeConfig {
				c.path = strings.TrimPrefix(c.path, "/")
				return c
			}),
			law.PureFault("negated-timeout", errBadTimeout, func(c routeConfig) routeConfig {
				c.timeoutMS = -c.timeoutMS
				return c
			}).When(func(c routeConfig) bool { return c.timeoutMS > 0 }),
		},
	))
}
```

### Step 2: Structured Error Fields and Drawn Fault Parameters

When an error struct carries fields from both `base` and `faulted`, combine `law.PureFaultFn` (or a `law.Fault` whose `Apply` draws a bad parameter from `at`) with `errors.Join(sentinel, law.TargetAs(wantStruct, diff))`:

```go
var errPortRange = errors.New("port out of range")

type portError struct {
	host string
	port int
}

func (e *portError) Error() string        { return fmt.Sprintf("%s: bad port %d", e.host, e.port) }
func (e *portError) Is(target error) bool { return target == errPortRange }

type dialTarget struct {
	host string
	port int
}

func validateDialTarget(d dialTarget) error {
	if d.port < 1 || d.port > 65535 {
		return &portError{host: d.host, port: d.port}
	}
	return nil
}

func TestValidateDialTargetStructuredErrors(t *testing.T) {
	dialGen := assay.Custom(func(at *assay.T) dialTarget {
		return dialTarget{
			host: assay.String(1, 10, assay.RuneRange('a', 'z')).Draw(at, "host"),
			port: assay.Range(1, 65535).Draw(at, "port"),
		}
	})
	portDiff := func(got, want *portError) string {
		if *got == *want {
			return ""
		}
		return fmt.Sprintf("got %+v, want %+v", *got, *want)
	}
	wantErr := func(base, faulted dialTarget) error {
		return errors.Join(errPortRange, law.TargetAs(&portError{host: base.host, port: faulted.port}, portDiff))
	}
	assay.Check(t, law.SingleFault(dialGen, law.Pure(validateDialTarget), nil, law.ErrTarget(),
		[]law.Fault[dialTarget, error]{
			law.PureFaultFn("zero-port", func(d dialTarget) dialTarget {
				d.port = 0
				return d
			}, wantErr),
			{
				Name:   "high-port",
				WantFn: wantErr,
				Apply: func(at *assay.T, d dialTarget) dialTarget {
					d.port = assay.Range(65536, 99999).Draw(at, "p")
					return d
				},
			},
		},
	))
}
```

### Step 3: Non-Error Diagnostic Lists and Grouping Expensive Evaluators

`SingleFault` works over any outcome type `R`, such as a linter returning diagnostic codes (`clean = nil`). When your evaluator is expensive, put all fault arms into one `SingleFault` table and size `assay.WithChecks` modestly above `len(faults)`:

```go
func lintServiceSpec(cfg routeConfig) []string {
	var codes []string
	if !strings.HasPrefix(cfg.path, "/") {
		codes = append(codes, "E_RELATIVE_PATH")
	}
	if cfg.timeoutMS > 30000 {
		codes = append(codes, "W_HIGH_TIMEOUT")
	}
	return codes
}

func TestLintServiceSpecDiagnostics(t *testing.T) {
	assay.Check(t, law.SingleFault(routeConfigGen(30000), law.Pure(lintServiceSpec), nil, law.SlicesEqual[string](),
		[]law.Fault[routeConfig, []string]{
			law.PureFault("relative-path", []string{"E_RELATIVE_PATH"}, func(c routeConfig) routeConfig {
				c.path = "v1/items"
				return c
			}),
			law.PureFault("slow-timeout", []string{"W_HIGH_TIMEOUT"}, func(c routeConfig) routeConfig {
				c.timeoutMS = 45000
				return c
			}),
		},
	), assay.WithChecks(16))
}
```
