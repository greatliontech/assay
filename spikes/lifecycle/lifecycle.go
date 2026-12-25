// Package lifecycle spikes Assay's per-trial goroutine execution model,
// runtime.Goexit() unwinding, recursive LIFO cleanup, outcome precedence
// (Fail/Panic > Discard > Pass), finished sentinel, testing/synctest bubble
// safety, and fresh-goroutine vs. reusable-worker performance under -race.
package lifecycle

import (
	"context"
	"fmt"
	"os"
	"runtime"
	"slices"
	"sync"
)

// Outcome classifies a single trial's final verdict after all cleanups run.
type Outcome uint8

const (
	OutcomePass Outcome = iota
	OutcomeDiscard
	OutcomeFail
	OutcomePanic
	OutcomeUnexpectedGoexit
)

func (o Outcome) String() string {
	switch o {
	case OutcomePass:
		return "PASS"
	case OutcomeDiscard:
		return "DISCARD"
	case OutcomeFail:
		return "FAIL"
	case OutcomePanic:
		return "PANIC"
	case OutcomeUnexpectedGoexit:
		return "UNEXPECTED_GOEXIT"
	default:
		return fmt.Sprintf("Outcome(%d)", o)
	}
}

// TrialResult summarizes one completed trial.
type TrialResult struct {
	Outcome    Outcome
	PanicVal   any
	DiscardMsg string
	Errors     []string
}

// TrialT models *assay.T's minimal lifecycle surface for the spike.
type TrialT struct {
	parentCtx context.Context

	mu           sync.Mutex
	failed       bool
	discarded    bool
	discardMsg   string
	errors       []string
	cleanups     []func()
	ctx              context.Context
	cancel           context.CancelFunc
	ctxCancelled     bool
	inCleanup        bool
	cleanupAbort     bool
	unexpectedGoexit bool
}

// Context lazily derives a per-trial context cancelled right before Cleanups run.
func (t *TrialT) Context() context.Context {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.ctx == nil {
		base := t.parentCtx
		if base == nil {
			base = context.Background()
		}
		t.ctx, t.cancel = context.WithCancel(base)
		if t.ctxCancelled {
			t.cancel()
		}
	}
	return t.ctx
}

// TempDir lazily creates a per-trial temp directory removed in per-trial Cleanup.
func (t *TrialT) TempDir() string {
	dir, err := os.MkdirTemp("", "assay-spike-*")
	if err != nil {
		t.Fatalf("TempDir: %v", err)
	}
	t.Cleanup(func() {
		_ = os.RemoveAll(dir)
	})
	return dir
}

// Cleanup registers a LIFO per-trial cleanup callback.
func (t *TrialT) Cleanup(fn func()) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.cleanups = append(t.cleanups, fn)
}

func (t *TrialT) Errorf(format string, args ...any) {
	t.mu.Lock()
	t.failed = true
	t.errors = append(t.errors, fmt.Sprintf(format, args...))
	t.mu.Unlock()
}

func (t *TrialT) Fatalf(format string, args ...any) {
	t.mu.Lock()
	t.failed = true
	t.errors = append(t.errors, fmt.Sprintf(format, args...))
	if t.inCleanup {
		t.cleanupAbort = true
	}
	t.mu.Unlock()
	runtime.Goexit()
}

func (t *TrialT) FailNow() {
	t.mu.Lock()
	t.failed = true
	if t.inCleanup {
		t.cleanupAbort = true
	}
	t.mu.Unlock()
	runtime.Goexit()
}

func (t *TrialT) Discard(reason string) {
	t.mu.Lock()
	if !t.discarded {
		t.discarded = true
		t.discardMsg = reason
	}
	if t.inCleanup {
		t.cleanupAbort = true
	}
	t.mu.Unlock()
	runtime.Goexit()
}

func (t *TrialT) Failed() bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.failed
}

func (t *TrialT) cancelContext() {
	t.mu.Lock()
	t.ctxCancelled = true
	cancel := t.cancel
	t.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func (t *TrialT) popCleanup() (func(), bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	n := len(t.cleanups)
	if n == 0 {
		return nil, false
	}
	fn := t.cleanups[n-1]
	t.cleanups[n-1] = nil
	t.cleanups = t.cleanups[:n-1]
	return fn, true
}

// runCleanups runs all registered cleanups LIFO via recursive defer unwinding so
// that Fatal/Discard/panic inside one cleanup still executes all earlier cleanups,
// while detecting any raw unexpected runtime.Goexit() inside a cleanup callback.
func (t *TrialT) runCleanups(firstPanic *any, hasPanic *bool) {
	t.mu.Lock()
	t.inCleanup = true
	t.mu.Unlock()

	for {
		fn, ok := t.popCleanup()
		if !ok {
			return
		}
		t.runOneCleanup(fn, firstPanic, hasPanic)
	}
}

func (t *TrialT) runOneCleanup(fn func(), firstPanic *any, hasPanic *bool) {
	t.mu.Lock()
	t.cleanupAbort = false
	t.mu.Unlock()

	done := false
	defer func() {
		r := recover()
		if r != nil {
			if !*hasPanic {
				*hasPanic = true
				*firstPanic = r
			}
		} else if !done {
			t.mu.Lock()
			expected := t.cleanupAbort
			if !expected {
				t.unexpectedGoexit = true
			}
			t.mu.Unlock()
		}
		// If unwinding via Goexit (expected or unexpected), drain remaining cleanups
		// before letting Goexit propagate to the outer trial defer.
		if !done && r == nil {
			t.runCleanups(firstPanic, hasPanic)
		}
	}()
	fn()
	done = true
}

func (t *TrialT) finalize(finished, hasPanic bool, panicVal any) TrialResult {
	t.mu.Lock()
	defer t.mu.Unlock()

	res := TrialResult{
		PanicVal:   panicVal,
		DiscardMsg: t.discardMsg,
		Errors:     slices.Clone(t.errors),
	}
	// Strict outcome lattice: Fail/Panic > UnexpectedGoexit > Discard > Pass.
	switch {
	case t.failed:
		res.Outcome = OutcomeFail
	case hasPanic:
		res.Outcome = OutcomePanic
	case t.unexpectedGoexit:
		res.Outcome = OutcomeUnexpectedGoexit
	case !finished && !t.discarded:
		res.Outcome = OutcomeUnexpectedGoexit
	case t.discarded:
		res.Outcome = OutcomeDiscard
	default:
		res.Outcome = OutcomePass
	}
	return res
}

// RunFresh runs N trials, each in a fresh per-trial goroutine joined via a
// bubbled chan struct{}.
func RunFresh(parentCtx context.Context, n int, prop func(*TrialT)) []TrialResult {
	results := make([]TrialResult, n)
	for i := range n {
		results[i] = runOneFresh(parentCtx, prop)
	}
	return results
}

func runOneFresh(parentCtx context.Context, prop func(*TrialT)) TrialResult {
	done := make(chan struct{})
	var res TrialResult
	go func() {
		t := &TrialT{parentCtx: parentCtx}
		var (
			finished bool
			hasPanic bool
			panicVal any
		)
		// Outermost defer runs AFTER all body and cleanup unwinds (including
		// runtime.Goexit() triggered inside a Cleanup callback).
		defer func() {
			res = t.finalize(finished, hasPanic, panicVal)
			close(done)
		}()
		defer func() {
			if r := recover(); r != nil {
				hasPanic = true
				panicVal = r
			}
			// Cancel per-trial context BEFORE running cleanups (Go 1.24+ semantics).
			t.cancelContext()
			t.runCleanups(&panicVal, &hasPanic)
		}()
		prop(t)
		finished = true
	}()
	<-done
	return res
}

// RunReusableExact runs N trials reusing a single worker goroutine across
// passing trials, respawning only when a trial unwinds via runtime.Goexit().
// The worker is created inside RunReusableExact and exits cleanly before
// returning, keeping it 100% enclosed inside any active testing/synctest bubble.
func RunReusableExact(parentCtx context.Context, n int, prop func(*TrialT)) []TrialResult {
	results := make([]TrialResult, n)
	if n <= 0 {
		return results
	}

	type reply struct {
		res    TrialResult
		exited bool
	}
	var (
		workCh     chan func(*TrialT)
		repCh      chan reply
		workerDone chan struct{}
		alive      bool
	)

	spawn := func() {
		workCh = make(chan func(*TrialT))
		repCh = make(chan reply)
		workerDone = make(chan struct{})
		alive = true
		go func() {
			var (
				curT     *TrialT
				finished bool
				hasPanic bool
				panicVal any
				inTrial  bool
			)
			// Outermost defer: always signals workerDone and delivers final
			// reply even if a cleanup inside the inner Goexit handler also calls Goexit!
			defer func() {
				if inTrial {
					repCh <- reply{res: curT.finalize(finished, hasPanic, panicVal), exited: true}
				}
				close(workerDone)
			}()
			// Second defer: drains any remaining cleanups if a cleanup itself exited via Goexit.
			defer func() {
				if inTrial {
					curT.cancelContext()
					curT.runCleanups(&panicVal, &hasPanic)
				}
			}()

			for fn := range workCh {
				curT = &TrialT{parentCtx: parentCtx}
				finished = false
				hasPanic = false
				panicVal = nil
				inTrial = true

				func() {
					defer func() {
						if r := recover(); r != nil {
							hasPanic = true
							panicVal = r
						}
						curT.cancelContext()
						curT.runCleanups(&panicVal, &hasPanic)
					}()
					fn(curT)
					finished = true
				}()

				inTrial = false
				repCh <- reply{res: curT.finalize(finished, hasPanic, panicVal), exited: false}
			}
		}()
	}

	defer func() {
		if alive {
			close(workCh)
			<-workerDone
		}
	}()

	for i := range n {
		if !alive {
			spawn()
		}
		workCh <- prop
		rep := <-repCh
		results[i] = rep.res
		if rep.exited {
			<-workerDone
			alive = false
		}
	}
	return results
}
