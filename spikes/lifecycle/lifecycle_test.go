package lifecycle

import (
	"context"
	"os"
	"runtime"
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

type runner struct {
	name string
	run  func(context.Context, int, func(*TrialT)) []TrialResult
}

func runners() [2]runner {
	return [2]runner{
		{name: "fresh", run: RunFresh},
		{name: "reusable", run: RunReusableExact},
	}
}

func TestLifecycleSemanticsMatrix(t *testing.T) {
	for _, r := range runners() {
		t.Run(r.name, func(t *testing.T) {
			t.Run("GoexitImmuneToDeferRecover", func(t *testing.T) {
				res := r.run(t.Context(), 3, func(at *TrialT) {
					defer func() { _ = recover() }()
					at.Fatalf("boom inside recover")
				})
				for i, got := range res {
					if got.Outcome != OutcomeFail {
						t.Fatalf("trial %d: got %v, want FAIL", i, got.Outcome)
					}
				}
			})

			t.Run("DiscardImmuneToDeferRecover", func(t *testing.T) {
				res := r.run(t.Context(), 3, func(at *TrialT) {
					defer func() { _ = recover() }()
					at.Discard("filtered")
				})
				for i, got := range res {
					if got.Outcome != OutcomeDiscard || got.DiscardMsg != "filtered" {
						t.Fatalf("trial %d: got %+v, want DISCARD(filtered)", i, got)
					}
				}
			})

			t.Run("UnexpectedGoexitCaughtBySentinel", func(t *testing.T) {
				res := r.run(t.Context(), 2, func(at *TrialT) {
					runtime.Goexit()
				})
				for i, got := range res {
					if got.Outcome != OutcomeUnexpectedGoexit {
						t.Fatalf("trial %d: got %v, want UNEXPECTED_GOEXIT", i, got.Outcome)
					}
				}
			})

			t.Run("RecursiveLIFOCleanupAfterCleanupFatalAndPanic", func(t *testing.T) {
				var order []int
				var dir string
				res := r.run(t.Context(), 1, func(at *TrialT) {
					dir = at.TempDir()
					at.Cleanup(func() { order = append(order, 1) })
					at.Cleanup(func() {
						order = append(order, 2)
						panic("cleanup2 panic")
					})
					at.Cleanup(func() {
						order = append(order, 3)
						at.Fatalf("cleanup3 fatal")
					})
					at.Discard("body discard")
				})
				if res[0].Outcome != OutcomeFail {
					t.Fatalf("got %v, want FAIL (Fail > Panic > Discard)", res[0].Outcome)
				}
				if len(order) != 3 || order[0] != 3 || order[1] != 2 || order[2] != 1 {
					t.Fatalf("cleanup LIFO order = %v, want [3 2 1]", order)
				}
				if _, err := os.Stat(dir); !os.IsNotExist(err) {
					t.Fatalf("TempDir %q was not removed after failing cleanups: %v", dir, err)
				}
			})

			t.Run("BodyFailNotMaskedByCleanupDiscard", func(t *testing.T) {
				res := r.run(t.Context(), 1, func(at *TrialT) {
					at.Cleanup(func() { at.Discard("cleanup discard") })
					at.Errorf("body nonfatal error")
				})
				if res[0].Outcome != OutcomeFail {
					t.Fatalf("got %v, want FAIL", res[0].Outcome)
				}
			})

			t.Run("ContextCancelledBeforeCleanup", func(t *testing.T) {
				var ctxDoneInCleanup bool
				res := r.run(t.Context(), 1, func(at *TrialT) {
					ctx := at.Context()
					at.Cleanup(func() {
						select {
						case <-ctx.Done():
							ctxDoneInCleanup = true
						default:
						}
					})
				})
				if res[0].Outcome != OutcomePass || !ctxDoneInCleanup {
					t.Fatalf("outcome=%v ctxDoneInCleanup=%v, want PASS+true", res[0].Outcome, ctxDoneInCleanup)
				}
			})

			t.Run("ConcurrentChildGoroutineError", func(t *testing.T) {
				res := r.run(t.Context(), 5, func(at *TrialT) {
					var wg sync.WaitGroup
					for range 4 {
						wg.Add(1)
						go func() {
							defer wg.Done()
							at.Errorf("child err")
						}()
					}
					wg.Wait()
				})
				for i, got := range res {
					if got.Outcome != OutcomeFail || len(got.Errors) != 4 {
						t.Fatalf("trial %d: got %+v, want FAIL with 4 errors", i, got)
					}
				}
			})
		})
	}
}

func TestSynctestBubbleCompatibility(t *testing.T) {
	for _, r := range runners() {
		t.Run(r.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				res := r.run(t.Context(), 10, func(at *TrialT) {
					ctx := at.Context()
					ch := make(chan struct{})
					go func() {
						time.Sleep(10 * time.Second)
						close(ch)
					}()
					synctest.Wait()
					<-ch
					at.Cleanup(func() {
						if ctx.Err() == nil {
							at.Errorf("ctx not cancelled before cleanup")
						}
					})
				})
				for i, got := range res {
					if got.Outcome != OutcomePass {
						t.Fatalf("trial %d: got %v, want PASS", i, got.Outcome)
					}
				}
			})
		})
	}
}

func TestSynctestBubbleWithGoexitAbort(t *testing.T) {
	for _, r := range runners() {
		t.Run(r.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				res := r.run(t.Context(), 5, func(at *TrialT) {
					ctx := at.Context()
					done := make(chan struct{})
					go func() {
						<-ctx.Done()
						close(done)
					}()
					at.Cleanup(func() { <-done })
					time.Sleep(time.Second)
					at.Fatalf("abort mid-bubble")
				})
				for i, got := range res {
					if got.Outcome != OutcomeFail {
						t.Fatalf("trial %d: got %v, want FAIL", i, got.Outcome)
					}
				}
			})
		})
	}
}

// TestCleanupUnexpectedGoexitAndLazyContext verifies:
//  1. Unexpected raw runtime.Goexit() inside Cleanup (after normal return OR after
//     body Discard) is caught as OutcomeUnexpectedGoexit while still running earlier cleanups.
//  2. Lazy TrialT.Context() first called inside Cleanup returns an already-cancelled context.
func TestCleanupUnexpectedGoexitAndLazyContext(t *testing.T) {
	runners := []struct {
		name string
		run  func(context.Context, int, func(*TrialT)) []TrialResult
	}{
		{"Fresh", RunFresh},
		{"Reusable", RunReusableExact},
	}

	for _, r := range runners {
		t.Run(r.name+"/goexit_after_pass", func(t *testing.T) {
			earlierRan := false
			res := r.run(t.Context(), 1, func(at *TrialT) {
				at.Cleanup(func() { earlierRan = true })
				at.Cleanup(func() { runtime.Goexit() })
			})
			if res[0].Outcome != OutcomeUnexpectedGoexit {
				t.Fatalf("got %v, want UNEXPECTED_GOEXIT", res[0].Outcome)
			}
			if !earlierRan {
				t.Fatal("earlier cleanup was skipped after unexpected Goexit in cleanup")
			}
		})

		t.Run(r.name+"/goexit_after_discard", func(t *testing.T) {
			res := r.run(t.Context(), 1, func(at *TrialT) {
				at.Cleanup(func() { runtime.Goexit() })
				at.Discard("skip body")
			})
			if res[0].Outcome != OutcomeUnexpectedGoexit {
				t.Fatalf("got %v, want UNEXPECTED_GOEXIT", res[0].Outcome)
			}
		})

		t.Run(r.name+"/lazy_context_in_cleanup", func(t *testing.T) {
			var ctxErr error
			res := r.run(t.Context(), 1, func(at *TrialT) {
				at.Cleanup(func() {
					// First call to at.Context() happens inside Cleanup!
					ctxErr = at.Context().Err()
				})
			})
			if res[0].Outcome != OutcomePass {
				t.Fatalf("got %v, want PASS", res[0].Outcome)
			}
			if ctxErr != context.Canceled {
				t.Fatalf("lazy Context() inside Cleanup had Err=%v, want context.Canceled", ctxErr)
			}
		})
	}
}

func BenchmarkLifecycle100Trials_Fresh(b *testing.B) {
	ctx := b.Context()
	for b.Loop() {
		RunFresh(ctx, 100, func(at *TrialT) {})
	}
}

func BenchmarkLifecycle100Trials_Reusable(b *testing.B) {
	ctx := b.Context()
	for b.Loop() {
		RunReusableExact(ctx, 100, func(at *TrialT) {})
	}
}

func BenchmarkLifecycle10kTrials_Fresh(b *testing.B) {
	ctx := b.Context()
	for b.Loop() {
		RunFresh(ctx, 10000, func(at *TrialT) {})
	}
}

func BenchmarkLifecycle10kTrials_Reusable(b *testing.B) {
	ctx := b.Context()
	for b.Loop() {
		RunReusableExact(ctx, 10000, func(at *TrialT) {})
	}
}
