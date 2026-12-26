package assay

import (
	"fmt"
	"path/filepath"
	"reflect"
	"runtime"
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

func resolveExternalSitesFromPCs(pcs []uintptr, helpers map[string]struct{}, emptyFallback string) (innermost, nonHelper, display string) {
	if len(pcs) == 0 {
		return emptyFallback, emptyFallback, ""
	}
	frames := runtime.CallersFrames(pcs)
	var firstExternal runtime.Frame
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
			firstExternal = fr
			haveFirst = true
			innermost = formatFrameSite(fr)
		}
		if _, isHelper := helpers[fr.Function]; !isHelper {
			nonHelper = formatFrameSite(fr)
			display = formatDisplaySite(fr)
			return innermost, nonHelper, display
		}
		if !more {
			break
		}
	}
	if haveFirst {
		return innermost, innermost, formatDisplaySite(firstExternal)
	}
	return emptyFallback, emptyFallback, ""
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

// runStepCatchingPanic executes fn and distinguishes normal return, panic
// (including panic(nil) under any GODEBUG setting), and runtime.Goexit().
// On runtime.Goexit(), execution unwinds past this function without returning.
func runStepCatchingPanic(fn func()) (panicked bool, panicVal any, panicPCs []uintptr) {
	normal := false
	var pcs [64]uintptr
	var nPC int
	func() {
		defer func() {
			if !normal {
				panicVal = recover()
				nPC = runtime.Callers(2, pcs[:])
			}
		}()
		fn()
		normal = true
	}()
	if !normal {
		out := make([]uintptr, nPC)
		copy(out, pcs[:nPC])
		return true, panicVal, out
	}
	return false, nil, nil
}
