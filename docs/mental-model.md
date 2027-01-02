# Core Concepts and Running Properties

`assay` runs ordinary Go test assertions across generated, exhausted, or replayed inputs. Every failure verifies determinism, shrinks automatically to a small counterexample, and prints a copy-pasteable `ASSAY_REPLAY` command without writing failfiles to your repository.

## How Draws, Shrinking, and Replay Work

Inside `assay.Check`, call `.Draw(at, "label")` on any `*assay.Gen[V]` to produce a value for the current trial. When a trial fails, `assay` replays the recorded choice stream once to confirm the failure is deterministic, shrinks the underlying choices toward simpler values while keeping the failure site stable, and prints only top-level `Draw` values:

```go
package mathutil_test

import (
	"testing"

	"github.com/greatliontech/assay"
)

func clamp(val, lo, hi int) int {
	if val < lo {
		return lo
	}
	if val > hi {
		return hi
	}
	return val
}

func TestClampBoundsAndIdempotence(t *testing.T) {
	assay.Check(t, func(at *assay.T) {
		a := assay.Int[int]().Draw(at, "a")
		b := assay.Int[int]().Draw(at, "b")
		lo, hi := min(a, b), max(a, b)
		val := assay.Int[int]().Draw(at, "val")

		got := clamp(val, lo, hi)
		if got < lo || got > hi {
			at.Fatalf("clamp(%d, %d, %d) = %d escaped [%d, %d]", val, lo, hi, got, lo, hi)
		}
		if clamp(got, lo, hi) != got {
			at.Fatalf("clamp(%d, %d, %d) was not idempotent", got, lo, hi)
		}
	})
}
```

## Choosing an Execution Mode

| Mode | When to use | Trial budget / stopping rule |
| :--- | :--- | :--- |
| `assay.Check(t, prop)` | Everyday unit and integration properties | Runs `100` non-discarded trials by default (stops early if the input space finishes sooner) |
| `assay.Check(t, prop, assay.WithSwarm())` | Parsers, ASTs, or drivers with many branches where uniform mixes drown out combinations | Same trial budget, varying which subset of multi-arm choices is active on each trial |
| `at.Target(label, score)` | Guiding search toward deep nesting, hash collisions, or queue fullness | Same trial budget, mutating high-scoring trials toward larger non-`NaN` `score` values |
| `assay.Check(t, prop, assay.MustExhaust(max))` | Small truth tables, state transitions, and flag combinations | Explores every reachable path without replacement and fails if the space exceeds `max` |
| `assay.MakeFuzz(prop)` | Feeding coverage-guided `go test -fuzz` bytes into the same property | Driven by Go's native `testing.F` corpus and fuzzing loop |
| `assay.AssertShrinks(t, gen, fault, minimal)` | Testing that a custom generator shrinks failing values cleanly | Searches for a non-minimal `fault` witness and asserts shrinking lands inside `minimal` |

Combine `WithSwarm()` and `at.Target` when bugs hide behind specific feature combinations or deep nesting:

```go
func maxBracketDepth(s string) int {
	depth, peak := 0, 0
	for _, r := range s {
		switch r {
		case '[':
			depth++
			peak = max(peak, depth)
		case ']':
			if depth > 0 {
				depth--
			}
		}
	}
	return peak
}

func TestBracketDepthTargeted(t *testing.T) {
	tokGen := assay.Sample("[", "]", "x", ",")
	assay.Check(t, func(at *assay.T) {
		tokens := assay.Slice(tokGen, 0, 32).Draw(at, "tokens")
		var buf []byte
		for _, tok := range tokens {
			buf = append(buf, tok...)
		}
		peak := maxBracketDepth(string(buf))
		at.Target("peak_depth", float64(peak))
		if peak > len(tokens) {
			at.Fatalf("peak depth %d exceeded token count %d", peak, len(tokens))
		}
	}, assay.WithSwarm())
}
```

Share a `func(at *assay.T)` property directly between `assay.Check` and `testing.F`, and verify custom generator shrinking with `assay.AssertShrinks`:

```go
func propClampOrder(at *assay.T) {
	lo := assay.Range(-500, 500).Draw(at, "lo")
	hi := assay.Range(lo, 1000).Draw(at, "hi")
	val := assay.Range(-1000, 1500).Draw(at, "val")
	got := clamp(val, lo, hi)
	if got < lo || got > hi {
		at.Fatalf("clamp(%d, %d, %d) = %d", val, lo, hi, got)
	}
}

func FuzzClampOrder(f *testing.F) {
	f.Add([]byte("seed"))
	f.Fuzz(assay.MakeFuzz(propClampOrder))
}

func TestEvenGeneratorShrinksToBoundary(t *testing.T) {
	evenGen := assay.Map(assay.Range(0, 500), func(n int) int {
		return n * 2
	})
	assay.AssertShrinks(
		t,
		evenGen,
		func(n int) bool { return n >= 20 },
		func(n int) bool { return n == 20 },
	)
}
```

## Trial Lifecycle and Subtests (`t` vs `at`)

Calling `assay.Check` or `assay.AssertShrinks` twice on the same `*testing.T` panics immediately because both calls would share one `t.Name()` seed and replay target. Whenever one `Test...` function checks multiple properties, wrap each call in `t.Run`.

Inside `func(at *assay.T)`, every trial runs on its own goroutine with isolated lifecycle hooks:

- `at.TempDir()` creates a fresh directory deleted automatically at the end of that trial, not at the end of the outer `go test` function.
- `at.Context()` cancels right before per-trial `at.Cleanup(...)` callbacks run in LIFO order.
- `at.TestingTB()` adapts `at` for existing test helpers accepting `testing.TB` while failing closed if a helper calls outer-process mutators like `Setenv` or `Chdir`.

```go
func mustReadText(tb testing.TB, path string) string {
	tb.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		tb.Fatalf("read %s: %v", path, err)
	}
	return string(raw)
}

func TestAtomicFileWriteLifecycle(t *testing.T) {
	t.Run("RoundTrip", func(t *testing.T) {
		assay.Check(t, func(at *assay.T) {
			dir := at.TempDir()
			body := assay.String(0, 64, assay.ASCII()).Draw(at, "body")

			tmpPath := filepath.Join(dir, "config.tmp")
			dstPath := filepath.Join(dir, "config.txt")
			at.Cleanup(func() {
				_ = os.Remove(tmpPath)
			})
			if at.Context().Err() != nil {
				at.Fatalf("trial context already cancelled")
			}
			err := os.WriteFile(tmpPath, []byte(body), 0o600)
			if err != nil {
				at.Fatalf("write temp: %v", err)
			}
			err = os.Rename(tmpPath, dstPath)
			if err != nil {
				at.Fatalf("rename: %v", err)
			}

			got := mustReadText(at.TestingTB(), dstPath)
			if got != body {
				at.Fatalf("got %q, want %q", got, body)
			}
		}, assay.WithMaxChecks(50))
	})
}
```

## Preconditions and Coverage Gates

Construct valid inputs directly whenever possible (`assay.Range(1, 1000)` rather than drawing any `int` and discarding non-positive values). Reserve `at.Discard("reason")` for sparse cross-field preconditions that are awkward to express directly. If a property discards every path or exceeds `max(100, 10*checks)` discards in search mode, `assay` fails loudly with a discard-reason breakdown so a broken generator never passes silently.

Use `at.Classify` (or `at.Event(label)` as shorthand for `at.Classify(label, true)`) with `assay.RequireReached` and `assay.RequireCoverage` to ensure important regimes actually execute:

```go
func TestRatioFormattingCoverage(t *testing.T) {
	assay.Check(t, func(at *assay.T) {
		num := assay.Range(0, 200).Draw(at, "num")
		den := assay.Range(0, 100).Draw(at, "den")
		if den == 0 {
			at.Discard("zero denominator")
		}

		at.Classify("zero_num", num == 0)
		at.Classify("improper", num >= den)

		pct := (num * 100) / den
		if pct < 0 {
			at.Fatalf("negative percentage %d", pct)
		}
	},
		assay.RequireReached("zero_num", "improper"),
		assay.RequireCoverage("improper", 20),
	)
}
```

> [!TIP]
> `WithSwarm()` omits roughly half of unpinned multi-arm choices on each trial. When combining `WithSwarm()` with `RequireReached` on rare branches, mark mandatory `Weighted` arms with `.Pinned()` (see [Choosing and Composing Generators](generators.md#choices-structs-and-transforms)) or size `WithChecks` with headroom.

## Budgets, Seeds, and Debugging Hard Failures

| Option | Precedence vs `ASSAY_*` environment overrides |
| :--- | :--- |
| `assay.WithChecks(n)` | Sets default trial count to `n`, overridden by `ASSAY_CHECKS` |
| `assay.WithMinChecks(min)` | Raises default checks to `max(100, min)` and fails if `ASSAY_CHECKS < min` |
| `assay.WithMaxChecks(max)` | Clamps repo-wide `ASSAY_CHECKS` sweeps down to `max` on slow disk or network properties |
| `assay.WithSeed(seed)` | Pins the root seed in code and overrides `ASSAY_SEED` |
| `assay.MustExhaust(max)` | Exhausts finite space up to `max` total trials and ignores `ASSAY_CHECKS` |

Three hooks help isolate tricky failures without cluttering passing runs:

- `at.OnFailure(fn)` computes and prints extra state dumps only on the final shrunk counterexample.
- `at.Verdict("class")` pins failure identity so shrinking cannot drift from one bug class onto a shallower unrelated bug.
- `assay.WithEagerRepro()` prints each trial's seed before running, and `at.FlushRepro()` immediately flushes a copy-pasteable `ASSAY_REPLAY` prefix command before a call that might deadlock or crash the process.

```go
func TestParserDiagnosticsHooks(t *testing.T) {
	var eagerBuf bytes.Buffer
	assay.Check(t, func(at *assay.T) {
		raw := assay.String(0, 24, assay.ASCII()).Draw(at, "raw")
		trimmed := strings.TrimSpace(raw)

		at.OnFailure(func() string {
			return fmt.Sprintf("len(raw)=%d trimmed=%q", len(raw), trimmed)
		})
		at.FlushRepro()

		if len(trimmed) > len(raw) {
			at.Verdict("trim-grew-input")
			at.Fatalf("trimmed length %d exceeded raw length %d", len(trimmed), len(raw))
		}
	},
		assay.WithChecks(10),
		assay.WithEagerRepro(),
		assay.WithEagerOutput(&eagerBuf),
	)
}
```
