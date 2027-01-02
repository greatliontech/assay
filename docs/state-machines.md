# Stateful Testing with NewDriver

`assay.NewDriver[M, S]` tests stateful systems by running sequences of operations against a tiny, obviously-correct Go model `M` and your real implementation `S` side by side. On every step, the model callback computes expected return values and invariant snapshots before the real system executes. Executors and invariant checks never receive `*M`, so test code cannot accidentally mutate the model or share backing memory between `M` and `S`.

## Choosing an Operation Constructor

| Constructor | Draws input? | Passes expected output to executor? | Typical operations |
| :--- | :--- | :--- | :--- |
| `assay.Op(name, modelFn, execFn)` | No | No | `Flush()`, `Reset()`, `Compact()`, `Close()` |
| `assay.OpOut(name, modelFn, execFn)` | No | Yes (`Out`) | `Len()`, `Snapshot()`, `Stats()`, `PopMin()` |
| `assay.OpIn(name, genFn, modelFn, execFn)` | Yes (`In`) | No | `Put(k, v)`, `Delete(k)`, `Grant(role)` |
| `assay.OpInOut(name, genFn, modelFn, execFn)` | Yes (`In`) | Yes (`Out`) | `Get(k) (v, ok)`, `CAS(k, old, new) bool`, `Acquire(id) err` |

Here is a complete driver for a capacity-bounded FIFO cache paired with a flat slice model:

```go
package cache_test

import "github.com/greatliontech/assay"

type boundedCache struct {
	cap   int
	order []string
	vals  map[string]int
}

func newBoundedCache(capacity int) *boundedCache {
	return &boundedCache{
		cap:  capacity,
		vals: make(map[string]int),
	}
}

func (c *boundedCache) Put(key string, val int) {
	_, exists := c.vals[key]
	if !exists {
		if len(c.order) == c.cap {
			oldest := c.order[0]
			c.order = c.order[1:]
			delete(c.vals, oldest)
		}
		c.order = append(c.order, key)
	}
	c.vals[key] = val
}

func (c *boundedCache) Get(key string) (int, bool) {
	v, ok := c.vals[key]
	return v, ok
}

func (c *boundedCache) Len() int { return len(c.vals) }

func (c *boundedCache) Flush() {
	c.order = nil
	clear(c.vals)
}

type putInput struct {
	key string
	val int
}

type getResult struct {
	val int
	ok  bool
}

type cacheModel struct {
	cap   int
	items []putInput
}

func buildCacheDriver() (
	*assay.Driver[cacheModel, *boundedCache],
	*assay.InputOp[cacheModel, *boundedCache, putInput],
	*assay.InputOp[cacheModel, *boundedCache, string],
	*assay.UnitOp[cacheModel, *boundedCache],
	*assay.UnitOp[cacheModel, *boundedCache],
) {
	keyGen := assay.Sample("a", "b", "c", "d")

	putOp := assay.OpIn(
		"Put",
		func(*cacheModel) *assay.Gen[putInput] {
			return assay.Custom(func(at *assay.T) putInput {
				return putInput{
					key: keyGen.Draw(at, "key"),
					val: assay.Range(1, 99).Draw(at, "val"),
				}
			})
		},
		func(m *cacheModel, in putInput) {
			for i := range m.items {
				if m.items[i].key == in.key {
					m.items[i].val = in.val
					return
				}
			}
			if len(m.items) == m.cap {
				m.items = m.items[1:]
			}
			m.items = append(m.items, in)
		},
		func(_ *assay.T, s *boundedCache, in putInput) {
			s.Put(in.key, in.val)
		},
	).Weight(4)

	getOp := assay.OpInOut(
		"Get",
		func(*cacheModel) *assay.Gen[string] { return keyGen },
		func(m *cacheModel, key string) getResult {
			for _, it := range m.items {
				if it.key == key {
					return getResult{val: it.val, ok: true}
				}
			}
			return getResult{}
		},
		func(at *assay.T, s *boundedCache, key string, want getResult) {
			gotVal, gotOK := s.Get(key)
			if gotOK != want.ok || gotVal != want.val {
				at.Fatalf("Get(%q) = (%d, %v), want (%d, %v)", key, gotVal, gotOK, want.val, want.ok)
			}
		},
	).Weight(3)

	lenOp := assay.OpOut(
		"Len",
		func(m *cacheModel) int { return len(m.items) },
		func(at *assay.T, s *boundedCache, want int) {
			if s.Len() != want {
				at.Fatalf("Len() = %d, want %d", s.Len(), want)
			}
		},
	)

	flushOp := assay.Op(
		"Flush",
		func(m *cacheModel) { m.items = nil },
		func(_ *assay.T, s *boundedCache) { s.Flush() },
	).Pre(func(m *cacheModel) bool {
		return len(m.items) > 0
	})

	drv := assay.NewDriver(
		[]assay.Operation[cacheModel, *boundedCache]{putOp, getOp, lenOp, flushOp},
		assay.WithSteps(1, 25),
		assay.WithSwarm(),
		assay.WithRequireOpsReached(),
	)
	drv = assay.WithInvariant(
		drv,
		func(m *cacheModel) int { return len(m.items) },
		func(at *assay.T, s *boundedCache, wantLen int) {
			if s.Len() != wantLen {
				at.Fatalf("cache size = %d, want %d", s.Len(), wantLen)
			}
		},
	)
	return drv, putOp, getOp, lenOp, flushOp
}
```

## Preconditions, Operation Identity, and Invariants

### Bind Modified Operations Before `NewDriver`

Modifiers `.Weight(w)`, `.Pre(fn)`, and `.Format(fn)` do not mutate an operation in place. Each modifier returns a new immutable operation with a fresh identity. Bind the final modified operation to a variable before passing it to `NewDriver` so `.Call(...)` steps in `drv.Replay` match the registered operation:

```go
func TestBindModifiedOpBeforeNewDriver(t *testing.T) {
	flushOp := assay.Op(
		"Flush",
		func(m *cacheModel) { m.items = nil },
		func(_ *assay.T, s *boundedCache) { s.Flush() },
	).Weight(2)

	// Pass flushOp directly so flushOp.Call() matches the registered identity
	drv := assay.NewDriver([]assay.Operation[cacheModel, *boundedCache]{flushOp})
	m := cacheModel{cap: 2}
	drv.Replay(t, &m, newBoundedCache(2), flushOp.Call())
}
```

### Layering Multiple `WithInvariant` Snapshots

`assay.WithInvariant(drv, snapFn, checkFn)` is a top-level generic function so each invariant can choose its own snapshot type `Snap`. Always return an independent value or cloned slice/map from `snapFn` so subsequent model transitions cannot mutate an earlier snapshot:

```go
func addKeyOrderInvariant(
	drv *assay.Driver[cacheModel, *boundedCache],
) *assay.Driver[cacheModel, *boundedCache] {
	return assay.WithInvariant(
		drv,
		func(m *cacheModel) []string {
			keys := make([]string, len(m.items))
			for i, it := range m.items {
				keys[i] = it.key
			}
			return keys
		},
		func(at *assay.T, s *boundedCache, wantOrder []string) {
			if !slices.Equal(s.order, wantOrder) {
				at.Fatalf("order = %v, want %v", s.order, wantOrder)
			}
		},
	)
}
```

### Catching Dead Operations with `WithRequireOpsReached`

Passing `assay.WithRequireOpsReached()` to `NewDriver` does two things during `assay.Check`:

1. Steers search 32:1 toward any positive-weight operation that has not executed yet (and exempts it from `WithSwarm()` omission until reached once).
2. Fails the test with a per-operation execution and precondition-rejection summary if any positive-weight operation still has `0` executions when search finishes, immediately exposing impossible `.Pre(...)` predicates.

## Running, Replaying, and Interleaving (`Property`, `Replay`, `GenPlan`)

| Entry point | Signature | Best for |
| :--- | :--- | :--- |
| `drv.Property(newModel, newSUT)` | `func(*assay.T)` | Standard stateless-setup `assay.Check` and `assay.MakeFuzz` tests |
| `drv.Run(at, &m, sut)` | Inline trial execution | Drawing config parameters (such as cache capacity) before running steps, or testing reopen cycles |
| `drv.Replay(tb, &m, sut, calls...)` | Deterministic zero-draw run | Turning shrunk failure traces into fast, permanent regression unit tests |
| `drv.GenPlan(newModel)` | `*assay.Gen[assay.Plan[M, S]]` | Pre-evaluating steps to drive inside `testing/synctest` or custom actor harnesses |

### 1. Property Search and Failure Output

Run `drv.Property` directly inside `assay.Check`:

```go
func TestBoundedCacheProperty(t *testing.T) {
	drv, _, _, _, _ := buildCacheDriver()
	drv = addKeyOrderInvariant(drv)

	assay.Check(t, drv.Property(
		func() cacheModel { return cacheModel{cap: 2} },
		func(*assay.T) *boundedCache { return newBoundedCache(2) },
	))
}
```

Suppose `Put` mistakenly slices `c.order = c.order[1:]` before `delete(c.vals, c.order[0])` during eviction, deleting the second key while keeping both `len(c.vals)` and `c.order` aligned with capacity. `assay` shrinks the operation sequence (automatically dropping steps whose `.Pre(...)` becomes false as earlier steps disappear), prefixes the failure with the failing step index, and prints a ready-to-paste `drv.Replay` call sequence:

```text
assay: property failed (failed on check #7, shrunk in 18 trials, seed=6219403817264519283) at cache_test.go:116
  failure: [step #3: Get(a)] Get("a") = (1, true), want (0, false)
  on-failure:
    drv.Replay(t, &m, s,
      Put.Call(cache_test.putInput{key: "a", val: 1}), // #0
      Put.Call(cache_test.putInput{key: "b", val: 1}), // #1
      Put.Call(cache_test.putInput{key: "c", val: 1}), // #2
      Get.Call("a"), // #3
    )
  reproduce: ASSAY_REPLAY="assay1:..." go test example.com/cache -run '^TestBoundedCacheProperty$'
```

### 2. Permanent Regression Tests with `drv.Replay`

Bind the returned operations to matching local names (`Put`, `Get`, `Len`, `Flush`, or rename the operation prefix) and paste the printed `drv.Replay` block straight into an ordinary `Test...` function (dropping the self-package `cache_test.` prefix on `putInput{...}` when pasting inside `package cache_test`). `Replay` runs zero generator draws, checks all registered `.Pre(...)` predicates and `WithInvariant` assertions on every step, and finishes in microseconds:

```go
func TestBoundedCacheEvictionRegression(t *testing.T) {
	drv, Put, Get, Len, Flush := buildCacheDriver()
	drv = addKeyOrderInvariant(drv)

	m := cacheModel{cap: 2}
	sut := newBoundedCache(2)
	drv.Replay(t, &m, sut,
		Put.Call(putInput{key: "a", val: 10}),
		Put.Call(putInput{key: "b", val: 20}),
		Put.Call(putInput{key: "c", val: 30}),
		Get.Call("a"),
		Len.Call(),
		Flush.Call(),
	)
}
```

### 3. Drawn Setup and `testing/synctest` Stepping (`Run` and `GenPlan`)

Use `drv.Run` when initial setup parameters (such as cache capacity) should shrink together with the operation trace, or draw a pre-evaluated `Plan` via `drv.GenPlan` to step operations inside a `testing/synctest.Test` bubble:

```go
func TestBoundedCacheDynamicCapacityAndSynctest(t *testing.T) {
	drv, _, _, _, _ := buildCacheDriver()

	t.Run("JointCapacityAndTraceShrink", func(t *testing.T) {
		assay.Check(t, func(at *assay.T) {
			capacity := assay.Range(1, 5).Draw(at, "capacity")
			m := cacheModel{cap: capacity}
			sut := newBoundedCache(capacity)
			drv.Run(at, &m, sut)
		})
	})

	t.Run("SynctestBubblePlan", func(t *testing.T) {
		planGen := drv.GenPlan(func() cacheModel {
			return cacheModel{cap: 3}
		})
		synctest.Test(t, func(t *testing.T) {
			assay.Check(t, func(at *assay.T) {
				plan := planGen.Draw(at, "plan")
				sut := newBoundedCache(3)
				plan.CheckInit(at, sut)
				for _, step := range plan.Steps() {
					step.Exec(at, sut)
				}
			}, assay.WithChecks(25))
		})
	})
}
```
