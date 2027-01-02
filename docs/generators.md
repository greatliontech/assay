# Choosing and Composing Generators

Every `*assay.Gen[V]` is an immutable, concurrency-safe recipe for producing values of type `V`. Define generators once, share them freely across tests and goroutines, and draw concrete values inside `func(at *assay.T)`.

## Hoist Generators, Draw Inside Trials

Hoisting composite generators outside `assay.Check` avoids rebuilding allocations on every trial and gives `assay.WithSwarm()` one stable identity across trials. Only top-level `.Draw(at, "label")` calls inside the property body appear in failure reports, while inner draws inside `Custom` or collection elements stay hidden:

```go
package slug_test

import (
	"strings"
	"testing"

	"github.com/greatliontech/assay"
)

var (
	wordGen = assay.String(1, 10, assay.RuneRange('a', 'z'))
	slugGen = assay.Map(assay.Slice(wordGen, 1, 4), func(parts []string) string {
		return strings.Join(parts, "-")
	})
)

func TestSlugHasNoEmptySegments(t *testing.T) {
	assay.Check(t, func(at *assay.T) {
		slug := slugGen.Draw(at, "slug")
		for _, seg := range strings.Split(slug, "-") {
			if seg == "" {
				at.Fatalf("empty segment in %q", slug)
			}
		}
	})
}
```

## Scalars and Proportional Indexing (`Frac`)

| Constructor | Domain and defaults | Accepted options |
| :--- | :--- | :--- |
| `assay.Bool()` | `false` or `true` with `0.5` probability, shrinks toward `false` | None |
| `assay.Chance(p)` | `true` with probability `p` in `[0, 1]` (`0` and `1` are constants) | None |
| `assay.Int[I](opts...)` | Full range of any signed or unsigned integer type `I`, biased toward `0` and boundaries | `ShrinkTo(target)`, `Uniform()` |
| `assay.Range(min, max, opts...)` | Inclusive `[min, max]` over any integer type `I`, shrinks toward `0` clamped into `[min, max]` (signed) or `min` (unsigned) | `ShrinkTo(target)`, `Uniform()` |
| `assay.Float[F](opts...)` | Finite non-subnormal `float32` or `float64` values by default, shrinks toward `+0.0` | `WithSubnormal()`, `WithInf()`, `WithNaN()` |
| `assay.FloatRange(min, max, opts...)` | Inclusive finite `[min, max]` in IEEE-754 order (`-0.0 < +0.0`) | `WithSubnormal()`, `Uniform()` |
| `assay.Frac()` | Uniform `assay.Fraction` in `[0, 1)` with `.Index(n)` mapping into `[0, n)` | None |

When you need to pick an element from a variable-length slice drawn earlier in the same trial, draw `assay.Frac()` instead of `assay.Range(0, len(items)-1)`. `Fraction.Index(len(items))` scales proportionally as `items` shrinks, keeping the selected position aligned without out-of-range clamping:

```go
func TestRemoveSelectedHost(t *testing.T) {
	hostGen := assay.String(3, 12, assay.RuneRange('a', 'z'))
	assay.Check(t, func(at *assay.T) {
		hosts := assay.UniqueSlice(hostGen, 1, 10).Draw(at, "hosts")
		pick := assay.Frac().Draw(at, "pick").Index(len(hosts))
		target := hosts[pick]

		remaining := append([]string(nil), hosts[:pick]...)
		remaining = append(remaining, hosts[pick+1:]...)
		for _, h := range remaining {
			if h == target {
				at.Fatalf("removed host %q still present in %v", target, remaining)
			}
		}
	})
}
```

## Strings, Runes, and Bytes

`assay.String(minRunes, maxRunes, opts...)` and `assay.Rune(opts...)` always produce valid UTF-8 scalar values (never half-surrogates). Use `assay.Bytes(minBytes, maxBytes, opts...)` when testing arbitrary binary payloads or invalid UTF-8 handling.

| Option | Applies to | Character / length behavior |
| :--- | :--- | :--- |
| `assay.UTF8()` | `String`, `Rune` | Default: all `1,112,064` valid Unicode scalar values, shrinking toward `'a'` |
| `assay.AdversarialUTF8()` | `String`, `Rune` | Same full Unicode domain, biased toward BOM, zero-width/bidi format runes, combining marks, controls, NUL, and 4-byte runes |
| `assay.ASCII()` | `String`, `Rune` | 7-bit ASCII `0x00..0x7F`, shrinking toward `'a'` |
| `assay.Alphabet(chars)` | `String`, `Rune` | Runes from `chars` in first-seen order, shrinking toward the first rune |
| `assay.RuneRange(lo, hi)` | `String`, `Rune` | Valid scalar values in `[lo, hi]` (skipping UTF-16 surrogates automatically) |
| `assay.RuneTable(tables...)` | `String`, `Rune` | Union of `*unicode.RangeTable` tables (such as `unicode.Letter`, `unicode.Digit`) |
| `assay.ByteAlphabet(b)` / `ByteRange(lo, hi)` | `Bytes` | Restricts raw bytes from default `0x00..0xFF` to `b` or `[lo, hi]` |
| `SmallLen()` / `BoundaryLen()` / `UniformLen()` | `String`, `Bytes`, collections, `NewDriver` | Biases lengths toward `min` (default), `[min, min+1, mid, max-1, max]`, or uniform |

```go
func isIdent(s string) bool {
	if s == "" || (s[0] < 'a' || s[0] > 'z') {
		return false
	}
	for i := range len(s) {
		c := s[i]
		ok := (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'
		if !ok {
			return false
		}
	}
	return true
}

func TestIdentifierLexer(t *testing.T) {
	headGen := assay.Rune(assay.RuneRange('a', 'z'))
	tailGen := assay.String(0, 15, assay.Alphabet("abcdefghijklmnopqrstuvwxyz0123456789_"), assay.BoundaryLen())

	assay.Check(t, func(at *assay.T) {
		ident := string(headGen.Draw(at, "head")) + tailGen.Draw(at, "tail")
		if !isIdent(ident) {
			at.Fatalf("valid identifier %q rejected", ident)
		}
	})
}
```

## Choices, Structs, and Transforms

| Combinator | When to use | Shrinking behavior |
| :--- | :--- | :--- |
| `assay.Just(v)` | Constant fallback or fixed arm inside `OneOf` / `Weighted` | Emits zero choices |
| `assay.Sample(v1, v2, ...)` | Pick uniformly from concrete Go values | Shrinks toward `v1` |
| `assay.OneOf(g1, g2, ...)` | Pick uniformly among generators (put simplest arm first) | Shrinks toward `g1` |
| `assay.Weighted(Alt(w, g), ...)` | Skew frequencies across arms, with optional `Alt(w, g).Pinned()` | Shrinks toward lowest-index positive-weight arm |
| `assay.Map(gen, fn)` | Transform one generator's output deterministically | Shrinks `gen`'s underlying choices |
| `assay.Custom(func(at *assay.T) V)` | Build multi-field structs or dependent values cleanly | Shrinks inner draws as one unit |
| `gen.Filter(pred)` | Drop rare invalid values from `gen` | Retries locally in search mode, discards on collision in `MustExhaust` |

Mark rare `Weighted` arms with `.Pinned()` when `RequireReached` requires them under `WithSwarm()`, so Swarm subset masking never disables that arm for an entire trial:

```go
type journalEntry struct {
	kind string
	key  string
}

func TestJournalBatchGenerator(t *testing.T) {
	keyGen := assay.String(1, 8, assay.RuneRange('a', 'z'))
	writeGen := assay.Custom(func(at *assay.T) journalEntry {
		return journalEntry{
			kind: assay.Sample("put", "delete").Draw(at, "kind"),
			key:  keyGen.Draw(at, "key"),
		}
	})
	commitGen := assay.Just(journalEntry{kind: "commit"})

	entryGen := assay.Weighted(
		assay.Alt(8, writeGen),
		assay.Alt(1, commitGen).Pinned(),
	)

	assay.Check(t, func(at *assay.T) {
		batch := assay.Slice(entryGen, 1, 12).Draw(at, "batch")
		for _, e := range batch {
			at.Classify("commit", e.kind == "commit")
			if e.kind != "commit" && e.key == "" {
				at.Fatalf("non-commit entry missing key: %+v", e)
			}
		}
	}, assay.WithSwarm(), assay.RequireReached("commit"))
}
```

## Collections and Picking Without Replacement

| Generator | Input source | Duplicates allowed? | Element order | Works cleanly with `MustExhaust`? | Best for |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Slice(elem, min, max)` | `*Gen[E]` | Yes | Drawn order | Yes (if `elem` is small) | General lists, payloads, token streams |
| `UniqueSlice(elem, min, max)` | `*Gen[E]` (`comparable`) | No | Drawn order | Avoid on tight pools (discards collisions) | Distinct IDs or hosts from a large generator |
| `UniqueSliceBy(elem, min, max, keyFn)` | `*Gen[E]` | No duplicate `keyFn(e)` | Drawn order | Avoid on tight pools (discards collisions) | Distinct structs keyed by ID or email |
| `Subslice(items, min, max)` | Fixed `[]E` pool | No | Preserves `items` order | Yes (zero collision discards) | Feature-flag subsets, column projections |
| `PermSlice(items, min, max)` | Fixed `[]E` pool | No | Any `k`-element ordering | Yes (zero collision discards) | Failover chains, priority lists of `k` items |
| `Perm(items)` | Fixed `[]E` pool | No | Full `n!` permutation | Yes (exact `n!` trials) | Event arrival orders, sort stability |
| `DepSlice(elemFn, min, max)` | `func(*T, []E) E` | Caller-defined | Prefix-dependent | Yes (if finite) | Monotonic timestamps, causal log chains |
| `MapOf(kGen, vGen, min, max)` | `*Gen[K]`, `*Gen[V]` | Unique keys | Go `map[K]V` | Avoid on tight key pools | Headers, tags, config maps |

Use `UniqueSliceBy` when drawing structs from an open generator where IDs must not collide:

```go
type account struct {
	id   int
	tier string
}

func TestUniqueAccountsByID(t *testing.T) {
	acctGen := assay.Custom(func(at *assay.T) account {
		return account{
			id:   assay.Range(1, 10000).Draw(at, "id"),
			tier: assay.Sample("free", "pro").Draw(at, "tier"),
		}
	})
	batchGen := assay.UniqueSliceBy(acctGen, 0, 8, func(a account) int {
		return a.id
	})

	assay.Check(t, func(at *assay.T) {
		batch := batchGen.Draw(at, "batch")
		seen := make(map[int]bool, len(batch))
		for _, a := range batch {
			if seen[a.id] {
				at.Fatalf("duplicate account id %d", a.id)
			}
			seen[a.id] = true
		}
	})
}
```

When selecting distinct items from a known finite slice `items`, prefer `Subslice`, `PermSlice`, or `Perm` over `UniqueSlice(assay.Sample(items...))`. They sample directly without replacement and exhaust every combination under `MustExhaust` with zero duplicate-collision discards:

```go
func TestFailoverChainsExhaustive(t *testing.T) {
	regions := []string{"us-east", "eu-west", "ap-south"}

	t.Run("OrderedFailover", func(t *testing.T) {
		stats := assay.Check(t, func(at *assay.T) {
			chain := assay.PermSlice(regions, 1, 2).Draw(at, "chain")
			if len(chain) == 2 && chain[0] == chain[1] {
				at.Fatalf("duplicate failover region in %v", chain)
			}
		}, assay.MustExhaust(16))

		if stats.Checks != 9 || stats.Discards != 0 {
			t.Fatalf("got checks=%d discards=%d, want 9 and 0", stats.Checks, stats.Discards)
		}
	})

	t.Run("OrderPreservingFlags", func(t *testing.T) {
		stats := assay.Check(t, func(at *assay.T) {
			enabled := assay.Subslice(regions, 0, len(regions)).Draw(at, "enabled")
			if len(enabled) > len(regions) {
				at.Fatalf("unexpected subset %v", enabled)
			}
		}, assay.MustExhaust(16))

		if stats.Checks != 8 || stats.Discards != 0 {
			t.Fatalf("got checks=%d discards=%d, want 8 and 0", stats.Checks, stats.Discards)
		}
	})
}
```

In `DepSlice`, keep the draw calls inside `elemFn` unconditional across element positions (draw `delta` first, then add it to `prefix[len(prefix)-1]`) so removing elements during shrinking keeps later draws aligned:

```go
func TestMonotonicTimestamps(t *testing.T) {
	tsGen := assay.DepSlice(func(at *assay.T, prefix []int64) int64 {
		delta := assay.Range[int64](1, 300).Draw(at, "delta")
		if len(prefix) == 0 {
			return 1700000000 + delta
		}
		return prefix[len(prefix)-1] + delta
	}, 1, 10)

	assay.Check(t, func(at *assay.T) {
		stamps := tsGen.Draw(at, "stamps")
		for i := range len(stamps) - 1 {
			if stamps[i] >= stamps[i+1] {
				at.Fatalf("non-increasing timestamps %v", stamps)
			}
		}
	})
}
```

## Recursive Trees (`Recursive` vs `Deferred`)

Use `assay.Recursive(base, step, opts...)` for self-recursive trees such as ASTs, JSON values, or filter expressions. `WithMaxDepth(3)` allows up to 3 nested `step` container levels above terminal `base` leaves. `WithWeights(baseWeight, stepWeight)` sets the outer leaf-vs-container ratio (do not multiply `baseWeight` by the number of scalar variants inside `base`). When a deep subtree triggers a bug, shrinking can lift that failing child subtree straight to the root in one step:

```go
type filterExpr struct {
	op       string
	tag      string
	children []filterExpr
}

func evalFilter(e filterExpr, tags map[string]bool) bool {
	switch e.op {
	case "tag":
		return tags[e.tag]
	case "and":
		for _, ch := range e.children {
			if !evalFilter(ch, tags) {
				return false
			}
		}
		return true
	default:
		for _, ch := range e.children {
			if evalFilter(ch, tags) {
				return true
			}
		}
		return false
	}
}

func TestRecursiveFilterTree(t *testing.T) {
	leafGen := assay.Map(assay.Sample("prod", "canary", "gpu"), func(tag string) filterExpr {
		return filterExpr{op: "tag", tag: tag}
	})
	exprGen := assay.Recursive(
		leafGen,
		func(self *assay.Gen[filterExpr]) *assay.Gen[filterExpr] {
			return assay.Custom(func(at *assay.T) filterExpr {
				return filterExpr{
					op:       assay.Sample("and", "or").Draw(at, "op"),
					children: assay.Slice(self, 1, 3).Draw(at, "children"),
				}
			})
		},
		assay.WithMaxDepth(3),
		assay.WithWeights(1, 2),
	)

	assay.Check(t, func(at *assay.T) {
		tree := exprGen.Draw(at, "tree")
		allTrue := map[string]bool{"prod": true, "canary": true, "gpu": true}
		if !evalFilter(tree, allTrue) {
			at.Fatalf("positive tree evaluated false when all tags present: %+v", tree)
		}
	})
}
```

Use `assay.Deferred` when two distinct types reference each other in mutual recursion. Always place the non-recursive base case at index `0` of `OneOf` or `Weighted` inside `Deferred` so depth clamping terminates cleanly:

```go
type queryNode struct {
	term  string
	group *groupNode
}

type groupNode struct {
	items []queryNode
}

func TestMutuallyRecursiveQuery(t *testing.T) {
	var queryGen *assay.Gen[queryNode]
	groupGen := assay.Deferred(func() *assay.Gen[groupNode] {
		return assay.Map(assay.Slice(queryGen, 1, 2), func(items []queryNode) groupNode {
			return groupNode{items: items}
		})
	}, assay.WithMaxDepth(3))

	queryGen = assay.OneOf(
		assay.Map(assay.Sample("status:200", "env:prod"), func(s string) queryNode {
			return queryNode{term: s}
		}),
		assay.Map(groupGen, func(g groupNode) queryNode {
			return queryNode{group: &g}
		}),
	)

	assay.Check(t, func(at *assay.T) {
		q := queryGen.Draw(at, "q")
		if q.term == "" && (q.group == nil || len(q.group.items) == 0) {
			at.Fatalf("empty query node: %+v", q)
		}
	})
}
```

## Compile-Time Option Summary

Option constructors implement sealed interfaces so invalid combinations fail at compile time rather than silently doing nothing at runtime:

| Option constructors | Accepted by |
| :--- | :--- |
| `ShrinkTo(target)` | `Int`, `Range` |
| `Uniform()` | `Int`, `Range`, `FloatRange` |
| `WithSubnormal()` | `Float`, `FloatRange` |
| `WithInf()`, `WithNaN()` | `Float` |
| `ByteAlphabet(bytes)`, `ByteRange(lo, hi)` | `Bytes` |
| `UTF8()`, `AdversarialUTF8()`, `ASCII()`, `Alphabet(s)`, `RuneRange(lo, hi)`, `RuneTable(t...)` | `Rune`, `String` |
| `SmallLen()`, `BoundaryLen()`, `UniformLen()` | `Bytes`, `String`, `Slice`, `DepSlice`, `UniqueSlice`, `UniqueSliceBy`, `MapOf`, `Subslice`, `PermSlice`, `NewDriver` |
| `WithMaxDepth(d)` (`1..64`, default `16`) | `Recursive`, `Deferred` |
| `WithWeights(baseWeight, stepWeight)` | `Recursive` |
