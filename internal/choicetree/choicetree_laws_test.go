package choicetree

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/greatliontech/assay/internal/ir"
)

// Universal structural and algebraic laws for IntervalSet and Patricia ChoiceTree.

func TestIntervalSetAlgebraicLaws(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x11112222, 0x33334444))

	// Law 1: Exact set equivalence against a ground-truth map on small dense domains,
	// checking coalescing (strictly non-adjacent sorted disjoint spans), idempotence,
	// Full, and NearestUnexhausted completeness.
	for trial := range 64 {
		domLo := uint64(rng.IntN(10))
		domHi := domLo + uint64(rng.IntN(40))
		var is IntervalSet
		ref := make(map[uint64]bool)

		nOps := int(domHi-domLo+1) * 2
		for range nOps {
			x := SampleUniformU64(rng, domLo, domHi)
			is.Add(x)
			ref[x] = true
			// Idempotence: second Add must not change Spans.
			before := is.Spans()
			is.Add(x)
			after := is.Spans()
			if len(before) != len(after) {
				t.Fatalf("trial %d: Add(%d) not idempotent", trial, x)
			}
			assertIntervalInvariants(t, &is)

			// Membership law across entire domain.
			for v := domLo; v <= domHi; v++ {
				if is.Contains(v) != ref[v] {
					t.Fatalf("trial %d: Contains(%d)=%v want %v", trial, v, is.Contains(v), ref[v])
				}
			}
			wantFull := uint64(len(ref)) == (domHi - domLo + 1)
			if is.Full(domLo, domHi) != wantFull {
				t.Fatalf("trial %d: Full(%d,%d)=%v want %v", trial, domLo, domHi, is.Full(domLo, domHi), wantFull)
			}

			probe := SampleUniformU64(rng, domLo, domHi)
			got, ok := is.NearestUnexhausted(probe, domLo, domHi)
			if ok == wantFull {
				t.Fatalf("trial %d: NearestUnexhausted ok=%v while wantFull=%v", trial, ok, wantFull)
			}
			if ok {
				if got < domLo || got > domHi || ref[got] {
					t.Fatalf("trial %d: NearestUnexhausted(%d)=%d invalid/exhausted", trial, probe, got)
				}
				if !ref[probe] && got != probe {
					t.Fatalf("trial %d: unexhausted probe %d stepped to %d", trial, probe, got)
				}
			}
		}
	}

	// Law 2: Extreme 64-bit endpoints (0 and math.MaxUint64) without overflow/underflow.
	var ext IntervalSet
	ext.Add(0)
	ext.Add(math.MaxUint64)
	ext.Add(1)
	ext.Add(math.MaxUint64 - 1)
	assertIntervalInvariants(t, &ext)
	spans := ext.Spans()
	if len(spans) != 2 || spans[0] != (Interval{Lo: 0, Hi: 1}) || spans[1] != (Interval{Lo: math.MaxUint64 - 1, Hi: math.MaxUint64}) {
		t.Fatalf("extreme endpoint spans = %+v", spans)
	}
	if ext.Full(0, math.MaxUint64) {
		t.Fatalf("ext unexpectedly full")
	}
	if v, ok := ext.NearestUnexhausted(0, 0, math.MaxUint64); !ok || v != 2 {
		t.Fatalf("NearestUnexhausted(0) = (%d,%v), want (2,true)", v, ok)
	}
	if v, ok := ext.NearestUnexhausted(math.MaxUint64, 0, math.MaxUint64); !ok || v != math.MaxUint64-2 {
		t.Fatalf("NearestUnexhausted(MaxUint64) = (%d,%v), want (MaxUint64-2,true)", v, ok)
	}
	// Singleton [MaxUint64, MaxUint64] is full and [0, 0] is full.
	if !ext.Full(0, 0) || !ext.Full(math.MaxUint64, math.MaxUint64) || !ext.Full(0, 1) {
		t.Fatalf("Full on covered sub-ranges failed")
	}
	if _, ok := ext.NearestUnexhausted(math.MaxUint64, math.MaxUint64, math.MaxUint64); ok {
		t.Fatalf("NearestUnexhausted succeeded on full [MaxUint64, MaxUint64]")
	}

	// Law 3: Multi-block splitting and cross-block bridge coalescing preserve all segmented block invariants.
	var multi IntervalSet
	const count = maxBlockSpans*4 + 17
	for i := range count {
		multi.Add(uint64(i * 2))
	}
	assertIntervalInvariants(t, &multi)
	if len(multi.blocks) < 4 {
		t.Fatalf("expected >= 4 blocks after %d non-adjacent inserts, got %d", count, len(multi.blocks))
	}
	for i := range count - 1 {
		multi.Add(uint64(i*2 + 1))
		if i%37 == 0 {
			assertIntervalInvariants(t, &multi)
		}
	}
	assertIntervalInvariants(t, &multi)
	if len(multi.blocks) != 1 || len(multi.Spans()) != 1 || !multi.Full(0, uint64((count-1)*2)) {
		t.Fatalf("full cross-block coalesce left blocks=%d spans=%+v", len(multi.blocks), multi.Spans())
	}
}

func assertIntervalInvariants(t *testing.T, is *IntervalSet) {
	t.Helper()
	var prev Interval
	hasPrev := false
	total := 0
	for bi, blk := range is.blocks {
		if len(blk.spans) == 0 || len(blk.spans) > maxBlockSpans {
			t.Fatalf("block %d span count %d outside [1, %d]", bi, len(blk.spans), maxBlockSpans)
		}
		if blk.maxHi != blk.spans[len(blk.spans)-1].Hi {
			t.Fatalf("block %d maxHi = %d, want %d", bi, blk.maxHi, blk.spans[len(blk.spans)-1].Hi)
		}
		for si, iv := range blk.spans {
			if iv.Hi < iv.Lo {
				t.Fatalf("block %d span %d inverted interval %+v", bi, si, iv)
			}
			if hasPrev && (prev.Hi == math.MaxUint64 || prev.Hi+1 >= iv.Lo) {
				t.Fatalf("intervals not strictly non-adjacent/sorted at (%d,%d): %+v then %+v", bi, si, prev, iv)
			}
			prev = iv
			hasPrev = true
			total++
		}
	}
	spans := is.Spans()
	if total == 0 && spans != nil {
		t.Fatalf("empty IntervalSet.Spans() = %v, want nil", spans)
	}
	if len(spans) != total {
		t.Fatalf("len(Spans()) = %d, want %d", len(spans), total)
	}
}

func TestPatriciaNodeBoundAndZeroDuplicatesLaw(t *testing.T) {
	// Recording N distinct trials of arbitrary depth MUST produce <= N-1 internal nodes
	// and ZERO duplicate trial paths.
	rng := rand.New(rand.NewPCG(0xabcdef01, 0x23456789))
	tree := newCheckedTree(t)
	seen := make(map[[32]byte]bool)

	const trials = 300
	const depth = 64
	for trial := range trials {
		w := tree.StartTrial(rng, trial, trials/4, false)
		var sig [depth]byte
		for d := range depth {
			b, err := w.ChooseBool(0.5)
			if err != nil {
				t.Fatalf("trial %d depth %d: unexpected err %v", trial, d, err)
			}
			if b {
				sig[d] = 1
			}
		}
		w.Commit()

		// Verify strict Patricia node bound after EVERY trial.
		n := trial + 1
		if got := tree.InternalNodes(); got > n-1 {
			t.Fatalf("after %d trials: InternalNodes()=%d > %d (violates Patricia N-1 bound)", n, got, n-1)
		}
		// Compress 64 bools into first 8 bytes of key for exact duplicate check.
		var k [32]byte
		for d := range depth {
			if sig[d] == 1 {
				k[d/8] |= 1 << uint(d%8)
			}
		}
		if seen[k] {
			t.Fatalf("trial %d produced duplicate choice path", trial)
		}
		seen[k] = true
	}
}

func TestInt64OrderPreservingBijectionLaw(t *testing.T) {
	vals := []int64{math.MinInt64, math.MinInt64 + 1, -1000, -2, -1, 0, 1, 2, 1000, math.MaxInt64 - 1, math.MaxInt64}
	for i, v := range vals {
		u := ir.Int64ToOrderU64(v)
		if back := ir.OrderU64ToInt64(u); back != v {
			t.Fatalf("round-trip failed for %d: got %d", v, back)
		}
		if i > 0 && !(ir.Int64ToOrderU64(vals[i-1]) < u) {
			t.Fatalf("order violation: %d (%x) !< %d (%x)", vals[i-1], ir.Int64ToOrderU64(vals[i-1]), v, u)
		}
	}
}
