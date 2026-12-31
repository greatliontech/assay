package assay

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"io"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strconv"
	"strings"
)

type verdictKind uint8

const (
	verdictNone verdictKind = iota
	verdictExplicit
	verdictReport
	verdictPanic
	verdictUnexpectedGoexit
)

type verdictKey struct {
	kind      verdictKind
	explicit  string
	innermost string
	nonHelper string
	panicSite string
	panicType string
}

func formatFrameSite(fr runtime.Frame) string {
	file := filepath.Base(fr.File)
	if file == "" || file == "." {
		file = "unknown"
	}
	return fr.Function + "@" + file + ":" + strconv.Itoa(fr.Line)
}

func formatDisplaySite(fr runtime.Frame) string {
	file := filepath.Base(fr.File)
	if file == "" || file == "." {
		return ""
	}
	return file + ":" + strconv.Itoa(fr.Line)
}

// helperFuncFromPCs returns the expanded logical function name of the first
// non-runtime caller outside production package assay, accurately handling
// mid-stack inlining.
func helperFuncFromPCs(pcs []uintptr) string {
	if fr, ok := resolveFirstExternalFrame(pcs); ok {
		return fr.Function
	}
	return ""
}

// captureReportSites resolves (innermostSite, firstNonHelperSite, displaySite)
// via runtime.CallersFrames expansion so inlined helper and call frames latch
// distinct logical sites while displaySite skips Helper()-marked functions.
func captureReportSites(helpers map[string]struct{}) (innermost, nonHelper, display string) {
	var pcs [64]uintptr
	n := runtime.Callers(2, pcs[:])
	return resolveReportSitesFromPCs(pcs[:n], helpers)
}

func resolveExternalFramesFromPCs(pcs []uintptr, helpers map[string]struct{}) (innermost, nonHelper runtime.Frame, ok bool) {
	if len(pcs) == 0 {
		return runtime.Frame{}, runtime.Frame{}, false
	}
	frames := runtime.CallersFrames(pcs)
	haveFirst := false
	for {
		fr, more := frames.Next()
		if strings.HasPrefix(fr.Function, "runtime.") || isAssayProdFrame(fr) {
			if !more {
				break
			}
			continue
		}
		if !haveFirst {
			haveFirst = true
			innermost = fr
		}
		if _, isHelper := helpers[fr.Function]; !isHelper {
			return innermost, fr, true
		}
		if !more {
			break
		}
	}
	if haveFirst {
		return innermost, innermost, true
	}
	return runtime.Frame{}, runtime.Frame{}, false
}

func resolveExternalSitesFromPCs(pcs []uintptr, helpers map[string]struct{}, emptyFallback string) (innermost, nonHelper, display string) {
	inFr, nhFr, ok := resolveExternalFramesFromPCs(pcs, helpers)
	if !ok {
		return emptyFallback, emptyFallback, ""
	}
	return formatFrameSite(inFr), formatFrameSite(nhFr), formatDisplaySite(nhFr)
}

func captureDiscardCallSites(helpers map[string]struct{}) (callTaint, displaySite string) {
	var pcs [64]uintptr
	n := runtime.Callers(2, pcs[:])
	inFr, nhFr, ok := resolveExternalFramesFromPCs(pcs[:n], helpers)
	return formatFullFrameIdentity(inFr, ok) + "\x00" + formatFullFrameIdentity(nhFr, ok), formatCallerFileLine(nhFr, ok)
}

func resolveReportSitesFromPCs(pcs []uintptr, helpers map[string]struct{}) (innermost, nonHelper, display string) {
	return resolveExternalSitesFromPCs(pcs, helpers, "unknown")
}

func capturePanicIdentity(panicVal any, pcs []uintptr, helpers map[string]struct{}) (site, typeName, display string) {
	if panicVal == nil {
		typeName = "<nil>"
	} else {
		typeName = reflect.TypeOf(panicVal).String()
	}
	site, _, display = resolveExternalSitesFromPCs(pcs, helpers, "runtime")
	return site, typeName, display
}

func formatPanicMessage(val any) string {
	return fmt.Sprintf("panic: %v", val)
}

const (
	observeStepFunc      = "github.com/greatliontech/assay.observeStep"
	filterRetryFunc      = "github.com/greatliontech/assay.(*T).filterRetry"
	adaptiveStepLoopFunc = "github.com/greatliontech/assay.(*T).runAdaptiveStepLoop"
	exitIntentionalFunc  = "github.com/greatliontech/assay.(*T).exitIntentional"
)

// inspectScopeUnwind inspects the active call stack down to the caller's own
// scopeFunc frame (skipping any inner scopeFunc frames already recorded in
// *unwoundDepths during an unpopped Goexit unwind) and reports:
//   - topIsPanic: whether the innermost runtime unwinder invoking the caller's
//     defer is runtime.gopanic (an active unrecovered panic, rather than an
//     already-recovered panic superseded by a newer runtime.Goexit).
//   - sawUnexpectedGoexit: whether any runtime.Goexit frame inside the caller's
//     scope was invoked by a frame other than (*T).exitIntentional.
func inspectScopeUnwind(unwoundDepths *[]int, scopeFunc string) (topIsPanic, sawUnexpectedGoexit bool) {
	funcs := make([]string, 0, 32)
	walkStackFramesFrom(3, func(fr runtime.Frame) bool {
		funcs = append(funcs, fr.Function)
		return true
	})
	seenUnwinder := false
	for i, fn := range funcs {
		if fn == "runtime.gopanic" {
			if !seenUnwinder {
				seenUnwinder = true
				topIsPanic = true
			}
			continue
		}
		if fn == "runtime.Goexit" {
			seenUnwinder = true
			if i+1 < len(funcs) && funcs[i+1] != exitIntentionalFunc {
				sawUnexpectedGoexit = true
			}
			continue
		}
		if fn == scopeFunc {
			depth := len(funcs) - i
			if unwoundDepths != nil {
				if slices.Contains(*unwoundDepths, depth) {
					continue
				}
				*unwoundDepths = append(*unwoundDepths, depth)
			}
			break
		}
	}
	return topIsPanic, sawUnexpectedGoexit
}

func activePanicStackSig() ([32]byte, bool) {
	var pcs [64]uintptr
	n := runtime.Callers(2, pcs[:])
	if n < len(pcs) {
		return panicStackSigFromPCs(pcs[:n])
	}
	return panicStackSigFromPCs(collectOverflowCallerPCs(3, len(pcs)*2))
}

func panicStackSigFromPCs(pcs []uintptr) ([32]byte, bool) {
	if len(pcs) == 0 {
		return [32]byte{}, false
	}
	frames := runtime.CallersFrames(pcs)
	h := sha256.New()
	var pcBuf [9]byte
	hashing := false
	hashedFrames := 0
	for {
		fr, more := frames.Next()
		if !hashing {
			switch fr.Function {
			case "runtime.gopanic":
				hashing = true
			case "runtime.Goexit", observeStepFunc:
				return [32]byte{}, false
			}
		} else {
			if fr.Function == observeStepFunc {
				break
			}
			_, _ = io.WriteString(h, fr.Function)
			pcBuf[0] = 0
			binary.LittleEndian.PutUint64(pcBuf[1:], uint64(fr.PC))
			_, _ = h.Write(pcBuf[:])
			hashedFrames++
		}
		if !more {
			break
		}
	}
	if !hashing || hashedFrames == 0 {
		return [32]byte{}, false
	}
	var out [32]byte
	h.Sum(out[:0])
	return out, true
}

// observeStep executes fn and records normal completion, any recovered panic
// (including panic(nil) under any GODEBUG setting and panics raised inside user
// defers while runtime.Goexit() is unwinding), and any unexpected
// runtime.Goexit() into out-parameters before Goexit can resume unwinding past
// the caller.
//
//go:noinline
func observeStep(fn func(), completedNormally, panicked, unexpectedGoexit *bool, panicVal *any, panicPCs *[]uintptr) {
	normal := false
	defer func() {
		if !normal {
			sawPanic, sawUnexp := inspectScopeUnwind(nil, observeStepFunc)
			if sawPanic {
				var pcs [64]uintptr
				var out []uintptr
				nPC := runtime.Callers(2, pcs[:])
				if nPC < len(pcs) {
					out = make([]uintptr, nPC)
					copy(out, pcs[:nPC])
				} else {
					out = collectOverflowCallerPCs(3, len(pcs)*2)
				}
				*panicked = true
				*panicVal = recover()
				*panicPCs = out
				return
			}
			*unexpectedGoexit = sawUnexp
		}
	}()
	fn()
	normal = true
	*completedNormally = true
}
