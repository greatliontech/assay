package assay

import (
	crand "crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strconv"
	"strings"

	"github.com/greatliontech/assay/internal/ir"
)

const (
	defaultChecks          = 100
	defaultShrinkTrials    = 2000
	maxFilterRetries       = 64
	assayPkgPrefix         = "github.com/greatliontech/assay."
	assayInternalPkgPrefix = "github.com/greatliontech/assay/internal/"
)

type coverageGate struct {
	label       string
	pct         float64
	reachedOnly bool
}

type runConfig struct {
	checks          int
	hasChecks       bool
	seed            uint64
	hasSeed         bool
	shrinkTrials    int
	hasShrinkTrials bool
	minChecks       int
	hasMinChecks    bool
	mustExhaust     bool
	maxCases        int
	swarm           bool
	eagerRepro      bool
	eagerOut        io.Writer
	envLookup       func(string) (string, bool)
	hasEnvLookup    bool
	gates           []coverageGate
}

type resolvedConfig struct {
	checks       int
	seed         uint64
	randomSeeded bool
	shrinkTrials int
	minChecks    int
	hasMinChecks bool
	mustExhaust  bool
	swarm        bool
	eagerRepro   bool
	eagerOut     io.Writer
	verbose      bool
	hasReplay    bool
	replayRaw    string
	gates        []coverageGate
}

type runIdentity struct {
	testName       string
	testedPkgArg   string
	propFuncName   string
	callerFuncName string
	targetID       ir.TargetID
	defaultSeed    uint64
}

// isAssayProdFrame reports whether fr belongs to production code in root
// package github.com/greatliontech/assay or github.com/greatliontech/assay/internal/*
// (excluding white-box *_test.go files, external assay_test, and subpackages
// like assay/law).
func isAssayProdFrame(fr runtime.Frame) bool {
	if !strings.HasPrefix(fr.Function, assayPkgPrefix) && !strings.HasPrefix(fr.Function, assayInternalPkgPrefix) {
		return false
	}
	return !strings.HasSuffix(fr.File, "_test.go")
}

func funcNameForPC(pc uintptr) string {
	fn := runtime.FuncForPC(pc)
	if fn == nil {
		return ""
	}
	return fn.Name()
}

func resolveFirstExternalFrame(pcs []uintptr) (runtime.Frame, bool) {
	if len(pcs) == 0 {
		return runtime.Frame{}, false
	}
	frames := runtime.CallersFrames(pcs)
	for {
		fr, more := frames.Next()
		if !strings.HasPrefix(fr.Function, "runtime.") && !isAssayProdFrame(fr) {
			return fr, true
		}
		if !more {
			break
		}
	}
	return runtime.Frame{}, false
}

func firstExternalCallerFrame() (runtime.Frame, bool) {
	var pcs [64]uintptr
	n := runtime.Callers(2, pcs[:])
	return resolveFirstExternalFrame(pcs[:n])
}

type discardOrigin struct {
	reason  string
	taintID string
}

func formatCallerFileLine(fr runtime.Frame, ok bool) string {
	if !ok || fr.File == "" {
		return "unknown:0"
	}
	return filepath.Base(fr.File) + ":" + strconv.Itoa(fr.Line)
}

func formatFullFrameIdentity(fr runtime.Frame, ok bool) string {
	if !ok {
		return "unknown:0"
	}
	var b strings.Builder
	appendStackFrameIdentity(&b, fr)
	return b.String()
}

func buildDiscardOrigin(kind string, fr runtime.Frame, ok bool) discardOrigin {
	return discardOrigin{
		reason:  kind + "@" + formatCallerFileLine(fr, ok),
		taintID: kind + "@" + formatFullFrameIdentity(fr, ok),
	}
}

func captureDiscardOrigin(kind string) discardOrigin {
	fr, ok := firstExternalCallerFrame()
	return buildDiscardOrigin(kind, fr, ok)
}

const (
	trialAnchorBoundaryFunc    = "github.com/greatliontech/assay.runTrialAnchorBoundary"
	deferredAnchorBoundaryFunc = "github.com/greatliontech/assay.runDeferredAnchorBoundary"
	deferredStackSepFunc       = "github.com/greatliontech/assay.runDeferredStackSep"
	runWithTrialAnchorFunc     = "github.com/greatliontech/assay.runWithTrialAnchor"
	runWithDeferredAnchorFunc  = "github.com/greatliontech/assay.runWithDeferredAnchor"
	trialAnchorQ0Func          = "github.com/greatliontech/assay.runTrialAnchorQ0"
	trialAnchorQ1Func          = "github.com/greatliontech/assay.runTrialAnchorQ1"
	trialAnchorQ2Func          = "github.com/greatliontech/assay.runTrialAnchorQ2"
	trialAnchorQ3Func          = "github.com/greatliontech/assay.runTrialAnchorQ3"
)

type layerOrigin struct {
	ctorTrialAnchor uint64
	ctorTrialStack  string
}

func deriveTrialAnchor(runNonce, seq uint64) uint64 {
	var buf [16]byte
	binary.LittleEndian.PutUint64(buf[:8], runNonce)
	binary.LittleEndian.PutUint64(buf[8:], seq)
	sum := sha256.Sum256(buf[:])
	return binary.LittleEndian.Uint64(sum[:8]) | 1
}

func hashLayerStack(stack string) uint64 {
	sum := sha256.Sum256([]byte(stack))
	return binary.LittleEndian.Uint64(sum[:8]) | 1
}

func appendStackFrameIdentity(b *strings.Builder, fr runtime.Frame) {
	if b.Len() > 0 {
		b.WriteByte('|')
	}
	b.WriteString(fr.Function)
	b.WriteByte('@')
	b.WriteString(fr.File)
	b.WriteByte(':')
	b.WriteString(strconv.Itoa(fr.Line))
	b.WriteString("#0x")
	b.WriteString(strconv.FormatUint(uint64(fr.PC), 16))
}

//go:noinline
func runTrialAnchorBoundary(fn func()) {
	fn()
}

//go:noinline
func runDeferredAnchorBoundary(fn func()) {
	fn()
}

//go:noinline
func runDeferredStackSep(fn func()) {
	fn()
}

//go:noinline
func runTrialAnchorQ0(val uint64, proRem int, pro uint64, fn func()) {
	pushTrialAnchorQuads(val, proRem, pro, fn)
}

//go:noinline
func runTrialAnchorQ1(val uint64, proRem int, pro uint64, fn func()) {
	pushTrialAnchorQuads(val, proRem, pro, fn)
}

//go:noinline
func runTrialAnchorQ2(val uint64, proRem int, pro uint64, fn func()) {
	pushTrialAnchorQuads(val, proRem, pro, fn)
}

//go:noinline
func runTrialAnchorQ3(val uint64, proRem int, pro uint64, fn func()) {
	pushTrialAnchorQuads(val, proRem, pro, fn)
}

func pushTrialAnchorQuads(val uint64, proRem int, pro uint64, fn func()) {
	var digit uint64
	if val != 0 {
		digit = val & 3
		val >>= 2
	} else if proRem > 0 {
		digit = pro & 3
		pro >>= 2
		proRem--
	} else {
		fn()
		return
	}
	switch digit {
	case 0:
		runTrialAnchorQ0(val, proRem, pro, fn)
	case 1:
		runTrialAnchorQ1(val, proRem, pro, fn)
	case 2:
		runTrialAnchorQ2(val, proRem, pro, fn)
	default:
		runTrialAnchorQ3(val, proRem, pro, fn)
	}
}

func runWithTrialAnchor(anchor uint64, fn func()) {
	pushTrialAnchorQuads(anchor, 4, 0xe4, func() {
		runTrialAnchorBoundary(fn)
	})
}

func runWithDeferredAnchor(anchor, stackHash uint64, fn func()) {
	if anchor == 0 {
		runDeferredAnchorBoundary(fn)
		return
	}
	pushTrialAnchorQuads(anchor, 0, 0, func() {
		runDeferredStackSep(func() {
			pushTrialAnchorQuads(stackHash, 0, 0, func() {
				runDeferredAnchorBoundary(fn)
			})
		})
	})
}

func collectCallerPCs(skip int, stackBuf *[64]uintptr) []uintptr {
	n := runtime.Callers(skip, stackBuf[:])
	if n < len(stackBuf) {
		return stackBuf[:n]
	}
	size := len(stackBuf) * 2
	for {
		buf := make([]uintptr, size)
		n = runtime.Callers(skip, buf)
		if n < len(buf) {
			return buf[:n]
		}
		size *= 2
	}
}

func walkStackFrames(visit func(runtime.Frame) bool) {
	var stackBuf [64]uintptr
	pcs := collectCallerPCs(3, &stackBuf)
	frames := runtime.CallersFrames(pcs)
	for {
		fr, more := frames.Next()
		if !visit(fr) {
			return
		}
		if !more {
			return
		}
	}
}

func collectExpandedFrames(skip int) []runtime.Frame {
	var stackBuf [64]uintptr
	pcs := collectCallerPCs(skip+1, &stackBuf)
	out := make([]runtime.Frame, 0, len(pcs))
	frames := runtime.CallersFrames(pcs)
	for {
		fr, more := frames.Next()
		out = append(out, fr)
		if !more {
			return out
		}
	}
}

func isOnTrialGoroutine() bool {
	found := false
	walkStackFrames(func(fr runtime.Frame) bool {
		if fr.Function == trialGoroutineEntryFunc {
			found = true
			return false
		}
		return true
	})
	return found
}

func captureLayerOrigin(discardKind string) (disc discardOrigin, origin layerOrigin) {
	var stackBuilder strings.Builder
	var firstFrame runtime.Frame
	haveFirst := false
	boundary := ""
	readingQuads := false
	skipPrologue := 0
	var curVal uint64
	var deferredStackHash uint64
	var anchor uint64
	appendQuad := func(d uint64) {
		if skipPrologue > 0 {
			skipPrologue--
			return
		}
		curVal = (curVal << 2) | d
	}
	walkStackFrames(func(fr runtime.Frame) bool {
		if readingQuads {
			switch fr.Function {
			case trialAnchorQ0Func:
				appendQuad(0)
				return true
			case trialAnchorQ1Func:
				appendQuad(1)
				return true
			case trialAnchorQ2Func:
				appendQuad(2)
				return true
			case trialAnchorQ3Func:
				appendQuad(3)
				return true
			case deferredStackSepFunc:
				deferredStackHash = curVal
				curVal = 0
				return true
			case runWithTrialAnchorFunc, runWithDeferredAnchorFunc:
				anchor = curVal
				return false
			default:
				return true
			}
		}
		switch fr.Function {
		case trialAnchorBoundaryFunc:
			boundary = fr.Function
			readingQuads = true
			skipPrologue = 4
			return true
		case deferredAnchorBoundaryFunc:
			boundary = fr.Function
			readingQuads = true
			return true
		}
		if !strings.HasPrefix(fr.Function, "runtime.") && !isAssayProdFrame(fr) {
			if !haveFirst {
				firstFrame = fr
				haveFirst = true
			}
			appendStackFrameIdentity(&stackBuilder, fr)
		}
		return true
	})
	disc = buildDiscardOrigin(discardKind, firstFrame, haveFirst)
	if boundary == "" || anchor == 0 {
		return disc, layerOrigin{}
	}
	if deferredStackHash != 0 {
		stackBuilder.WriteString("|def#0x")
		stackBuilder.WriteString(strconv.FormatUint(deferredStackHash, 16))
	}
	return disc, layerOrigin{
		ctorTrialAnchor: anchor,
		ctorTrialStack:  stackBuilder.String(),
	}
}

func captureTrialInvokeStack() string {
	var stackBuilder strings.Builder
	walkStackFrames(func(fr runtime.Frame) bool {
		if fr.Function == trialAnchorBoundaryFunc {
			return false
		}
		if !strings.HasPrefix(fr.Function, "runtime.") && !isAssayProdFrame(fr) {
			appendStackFrameIdentity(&stackBuilder, fr)
		}
		return true
	})
	return stackBuilder.String()
}

func extractRunIdentity(outerTB TB, propPC uintptr) runIdentity {
	testName := outerTB.Name()
	propFunc := funcNameForPC(propPC)
	callerFunc := ""
	if fr, ok := firstExternalCallerFrame(); ok {
		callerFunc = fr.Function
	}
	return runIdentity{
		testName:       testName,
		testedPkgArg:   currentTestedPkgArg(),
		propFuncName:   propFunc,
		callerFuncName: callerFunc,
		targetID:       ir.MakeTargetID(testName, callerFunc),
		defaultSeed:    ir.DefaultSeed(testName, propFunc, callerFunc),
	}
}

func currentTestedPkgArg() string {
	bi, ok := debug.ReadBuildInfo()
	return formatTestedPkgArg(bi, ok)
}

func formatTestedPkgArg(bi *debug.BuildInfo, ok bool) string {
	if !ok || bi == nil {
		return ""
	}
	pkg, hasTestSuffix := strings.CutSuffix(bi.Path, ".test")
	if !hasTestSuffix || !isValidLiteralGoImportPath(pkg) {
		return ""
	}
	if pkg[0] == '~' {
		return "'" + pkg + "'"
	}
	return pkg
}

func isValidLiteralGoImportPath(pkg string) bool {
	switch pkg {
	case "", "command-line-arguments", "all", "std", "cmd", "tool", "work":
		return false
	}
	if pkg[0] == '-' || strings.HasPrefix(pkg, "_/") || strings.Contains(pkg, "...") {
		return false
	}
	segStart := 0
	for i := 0; i <= len(pkg); i++ {
		if i == len(pkg) || pkg[i] == '/' {
			seg := pkg[segStart:i]
			if seg == "" || seg == "." || seg == ".." {
				return false
			}
			segStart = i + 1
			continue
		}
		if !isGoImportPathByte(pkg[i]) {
			return false
		}
	}
	return true
}

func isGoImportPathByte(c byte) bool {
	return ('A' <= c && c <= 'Z') ||
		('a' <= c && c <= 'z') ||
		('0' <= c && c <= '9') ||
		c == '.' || c == '_' || c == '~' || c == '+' || c == '-'
}

func drawRandomSeed() uint64 {
	var buf [8]byte
	_, _ = crand.Read(buf[:])
	return binary.LittleEndian.Uint64(buf[:])
}

func parseStrictASCIIU64(s string) (uint64, bool) {
	if len(s) == 0 {
		return 0, false
	}
	var v uint64
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if ch < '0' || ch > '9' {
			return 0, false
		}
		d := uint64(ch - '0')
		if v > (math.MaxUint64-d)/10 {
			return 0, false
		}
		v = v*10 + d
	}
	return v, true
}

func parseStrictASCIIInt(s string, minVal int) (int, bool) {
	u, ok := parseStrictASCIIU64(s)
	if !ok || u > uint64(math.MaxInt) {
		return 0, false
	}
	n := int(u)
	if n < minVal {
		return 0, false
	}
	return n, true
}

func applyRunOptions(opts []Option) runConfig {
	var cfg runConfig
	for _, opt := range opts {
		if opt == nil {
			panic("assay: nil Option")
		}
		opt.applyRunOption(&cfg)
	}
	return cfg
}

// resolveRunConfig validates all set ASSAY_* environment variables and resolves
// the two-class configuration hierarchy. Returns a non-empty errMsg when an
// environment variable or Class 1 proof contract is violated.
func resolveRunConfig(raw runConfig, id runIdentity, ignoreReplayEnv bool) (resolvedConfig, string) {
	lookup := os.LookupEnv
	if raw.hasEnvLookup {
		if raw.envLookup != nil {
			lookup = raw.envLookup
		} else {
			lookup = func(string) (string, bool) { return "", false }
		}
	}

	var envChecks int
	var hasEnvChecks bool
	if val, ok := lookup("ASSAY_CHECKS"); ok {
		n, valid := parseStrictASCIIInt(val, 1)
		if !valid {
			return resolvedConfig{}, "invalid ASSAY_CHECKS=" + strconv.Quote(val) + ": expected unsigned base-10 integer >= 1"
		}
		envChecks = n
		hasEnvChecks = true
	}

	var envSeed uint64
	var hasEnvSeed, envSeedRandom bool
	if val, ok := lookup("ASSAY_SEED"); ok {
		if val == "random" {
			hasEnvSeed = true
			envSeedRandom = true
		} else {
			u, valid := parseStrictASCIIU64(val)
			if !valid {
				return resolvedConfig{}, "invalid ASSAY_SEED=" + strconv.Quote(val) + ": expected \"random\" or unsigned base-10 uint64"
			}
			envSeed = u
			hasEnvSeed = true
		}
	}

	var envShrink int
	var hasEnvShrink bool
	if val, ok := lookup("ASSAY_SHRINK_TRIALS"); ok {
		n, valid := parseStrictASCIIInt(val, 0)
		if !valid {
			return resolvedConfig{}, "invalid ASSAY_SHRINK_TRIALS=" + strconv.Quote(val) + ": expected unsigned base-10 integer >= 0"
		}
		envShrink = n
		hasEnvShrink = true
	}

	var envEager, hasEnvEager bool
	if val, ok := lookup("ASSAY_EAGER_REPRO"); ok {
		switch val {
		case "0":
			envEager = false
			hasEnvEager = true
		case "1":
			envEager = true
			hasEnvEager = true
		default:
			return resolvedConfig{}, "invalid ASSAY_EAGER_REPRO=" + strconv.Quote(val) + ": expected \"0\" or \"1\""
		}
	}

	var verbose bool
	if val, ok := lookup("ASSAY_VERBOSE"); ok {
		switch val {
		case "0":
			verbose = false
		case "1":
			verbose = true
		default:
			return resolvedConfig{}, "invalid ASSAY_VERBOSE=" + strconv.Quote(val) + ": expected \"0\" or \"1\""
		}
	}

	var replayRaw string
	var hasReplay bool
	if !ignoreReplayEnv {
		if val, ok := lookup("ASSAY_REPLAY"); ok {
			if val == "" {
				return resolvedConfig{}, "invalid ASSAY_REPLAY=\"\": expected \"assay1:...\" replay token"
			}
			replayRaw = val
			hasReplay = true
		}
	}

	eagerOut := raw.eagerOut
	if eagerOut == nil {
		eagerOut = os.Stderr
	}
	eagerRepro := raw.eagerRepro
	if hasEnvEager {
		eagerRepro = envEager
	}

	seed := id.defaultSeed
	randomSeeded := false
	switch {
	case raw.hasSeed:
		seed = raw.seed
	case hasEnvSeed && envSeedRandom:
		seed = drawRandomSeed()
		randomSeeded = true
	case hasEnvSeed:
		seed = envSeed
	}

	shrinkTrials := defaultShrinkTrials
	if raw.hasShrinkTrials {
		shrinkTrials = raw.shrinkTrials
	}
	if hasEnvShrink {
		shrinkTrials = envShrink
	}

	res := resolvedConfig{
		seed:         seed,
		randomSeeded: randomSeeded,
		shrinkTrials: shrinkTrials,
		minChecks:    raw.minChecks,
		hasMinChecks: raw.hasMinChecks,
		mustExhaust:  raw.mustExhaust,
		swarm:        raw.swarm,
		eagerRepro:   eagerRepro,
		eagerOut:     eagerOut,
		verbose:      verbose,
		hasReplay:    hasReplay,
		replayRaw:    replayRaw,
		gates:        raw.gates,
	}

	// ASSAY_REPLAY skips multi-trial gates MustExhaust, WithMinChecks, RequireReached, and RequireCoverage.
	if hasReplay {
		res.checks = 1
		res.mustExhaust = false
		res.swarm = false
		return res, ""
	}

	// Class 1 proof contracts never weaken from environment overrides.
	if raw.mustExhaust {
		if raw.swarm {
			return resolvedConfig{}, "MustExhaust cannot be combined with WithSwarm()"
		}
		if raw.hasMinChecks && raw.maxCases < raw.minChecks {
			return resolvedConfig{}, "MustExhaust(" + strconv.Itoa(raw.maxCases) + ") is smaller than WithMinChecks(" + strconv.Itoa(raw.minChecks) + ")"
		}
		res.checks = raw.maxCases
		return res, ""
	}

	checks := defaultChecks
	if raw.hasChecks {
		checks = raw.checks
	}
	if hasEnvChecks {
		checks = envChecks
	}
	if raw.hasMinChecks && checks < raw.minChecks {
		return resolvedConfig{}, "configured checks (" + strconv.Itoa(checks) + ") is smaller than WithMinChecks(" + strconv.Itoa(raw.minChecks) + ")"
	}
	res.checks = checks
	return res, ""
}
