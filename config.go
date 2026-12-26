package assay

import (
	crand "crypto/rand"
	"encoding/binary"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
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

func formatCallerFileLine(fr runtime.Frame, ok bool) string {
	if !ok || fr.File == "" {
		return "unknown:0"
	}
	return filepath.Base(fr.File) + ":" + strconv.Itoa(fr.Line)
}

func callerFileLine() string {
	fr, ok := firstExternalCallerFrame()
	return formatCallerFileLine(fr, ok)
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
		propFuncName:   propFunc,
		callerFuncName: callerFunc,
		targetID:       ir.MakeTargetID(testName, callerFunc),
		defaultSeed:    ir.DefaultSeed(testName, propFunc, callerFunc),
	}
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

	// Level 1: ASSAY_REPLAY skips multi-trial gates MustExhaust, WithMinChecks, RequireReached, RequireCoverage.
	if hasReplay {
		res.checks = 1
		res.mustExhaust = false
		res.swarm = false
		return res, ""
	}

	// Level 2: Class 1 proof contracts never weaken from environment.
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
