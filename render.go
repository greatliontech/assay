package assay

import (
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
	"reflect"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/ir"
)

const subtestIsolationHint = "hint: if multiple Check calls share one t.Name() scope, isolate each Check inside its own t.Run subtest"

func (env *runnerEnv) formatReproCommand(token string) string {
	return formatReproCommandString(token, env.id.testedPkgArg, env.id.testName, env.cfg.seed, env.cfg.randomSeeded)
}

func formatReproCommandString(token, testedPkgArg, testName string, seed uint64, randomSeeded bool) string {
	var b strings.Builder
	if randomSeeded {
		b.WriteString("ASSAY_SEED=")
		b.WriteString(strconv.FormatUint(seed, 10))
		b.WriteByte(' ')
	}
	b.WriteString("ASSAY_REPLAY=\"")
	b.WriteString(token)
	b.WriteString("\" go test")
	if testedPkgArg != "" {
		b.WriteByte(' ')
		b.WriteString(testedPkgArg)
	}
	if runFlag := ir.FormatGoTestRunFlag(testName); runFlag != "" {
		b.WriteByte(' ')
		b.WriteString(runFlag)
	}
	return b.String()
}

func (env *runnerEnv) writeEagerHeader(trialIdx int) {
	line := fmt.Sprintf("assay: trial #%d ASSAY_SEED=%d\n", trialIdx+1, env.cfg.seed)
	env.eagerMu.Lock()
	_, _ = env.cfg.eagerOut.Write([]byte(line))
	env.eagerMu.Unlock()
}

func (env *runnerEnv) writeFlushRepro(events []ir.Event) {
	tok := ir.EncodeToken(ir.Token{
		IsPrefix: true,
		Target:   env.id.targetID,
		Events:   events,
	})
	var b strings.Builder
	b.WriteString("assay: flush repro: ")
	b.WriteString(env.formatReproCommand(tok))
	b.WriteByte('\n')
	if summary := ir.FormatTapeSummary(events); summary != "" {
		b.WriteString(summary)
		if !strings.HasSuffix(summary, "\n") {
			b.WriteByte('\n')
		}
	}
	env.eagerMu.Lock()
	_, _ = env.cfg.eagerOut.Write([]byte(b.String()))
	env.eagerMu.Unlock()
}

func renderReplayTargetMismatch(want, got ir.TargetID) string {
	var b strings.Builder
	b.WriteString("assay: ASSAY_REPLAY target mismatch: ")
	if want.TestName != got.TestName {
		b.WriteString("token was recorded for test ")
		b.WriteString(strconv.Quote(want.TestName))
		b.WriteString(" (current test ")
		b.WriteString(strconv.Quote(got.TestName))
		if want.EnclosingFuncHash != got.EnclosingFuncHash {
			fmt.Fprintf(&b, ", enclosing hash 0x%016x != 0x%016x", want.EnclosingFuncHash, got.EnclosingFuncHash)
		}
		b.WriteByte(')')
	} else {
		fmt.Fprintf(&b, "token enclosing function hash 0x%016x != current 0x%016x",
			want.EnclosingFuncHash, got.EnclosingFuncHash)
		if want.TestName != "" {
			b.WriteString(" (test ")
			b.WriteString(strconv.Quote(want.TestName))
			b.WriteByte(')')
		}
	}
	if runFlag := ir.FormatGoTestRunFlag(want.TestName); runFlag != "" {
		b.WriteString("; run with: go test ")
		b.WriteString(runFlag)
	}
	if want.TestName == got.TestName {
		b.WriteString("\n  ")
		b.WriteString(subtestIsolationHint)
	}
	return b.String()
}

func renderReplayDivergence(detail string) string {
	return "assay: ASSAY_REPLAY divergence: " + detail + "\n  " + subtestIsolationHint
}

func writeIndentedContinuation(b *strings.Builder, s, indent string) {
	s = strings.TrimSuffix(s, "\n")
	nl := strings.IndexByte(s, '\n')
	if nl < 0 {
		b.WriteString(s)
		return
	}
	b.WriteString(s[:nl])
	rest := s[nl+1:]
	for {
		b.WriteByte('\n')
		b.WriteString(indent)
		next := strings.IndexByte(rest, '\n')
		if next < 0 {
			b.WriteString(rest)
			return
		}
		b.WriteString(rest[:next])
		rest = rest[next+1:]
	}
}

func writeRecordedDiag(b *strings.Builder, d recordedDiag, omitSite string) {
	b.WriteString("  failure: ")
	if d.site != "" && d.site != omitSite {
		b.WriteString(d.site)
		b.WriteString(": ")
	}
	writeIndentedContinuation(b, d.msg, "    ")
}

func writeTrialDiagnostics(b *strings.Builder, tr trialResult, onFailureOutputs []string) {
	if tr.contractErr != "" {
		b.WriteString("  failure: contract error: ")
		writeIndentedContinuation(b, tr.contractErr, "    ")
		b.WriteByte('\n')
	}
	for _, d := range tr.errors {
		writeRecordedDiag(b, d, tr.displaySite)
		b.WriteByte('\n')
	}

	for i, dr := range tr.capturedDraws {
		if dr.label != "" {
			b.WriteString("  draw ")
			b.WriteString(dr.label)
			b.WriteString(" = ")
		} else {
			fmt.Fprintf(b, "  draw #%d = ", i)
		}
		writeIndentedContinuation(b, dr.value, "    ")
		b.WriteByte('\n')
	}

	if tr.logs != "" {
		b.WriteString("  logs:\n")
		for _, line := range strings.Split(strings.TrimSuffix(tr.logs, "\n"), "\n") {
			b.WriteString("    ")
			b.WriteString(line)
			b.WriteByte('\n')
		}
	}

	for _, extra := range onFailureOutputs {
		b.WriteString("  on-failure:\n")
		for _, line := range strings.Split(strings.TrimSuffix(extra, "\n"), "\n") {
			b.WriteString("    ")
			b.WriteString(line)
			b.WriteByte('\n')
		}
	}
}

func (env *runnerEnv) renderFinalFailure(tr trialResult, onFailureOutputs []string, reproToken string, checkNum, shrinkTrials int, isReplay bool) string {
	var b strings.Builder
	b.WriteString("assay: property failed")
	if !isReplay {
		fmt.Fprintf(&b, " (failed on check #%d, shrunk in %d trials; seed=%d)", checkNum, shrinkTrials, env.cfg.seed)
	}
	if tr.displaySite != "" {
		b.WriteString(" at ")
		b.WriteString(tr.displaySite)
	}
	b.WriteByte('\n')
	writeTrialDiagnostics(&b, tr, onFailureOutputs)
	b.WriteString("  reproduce: ")
	b.WriteString(env.formatReproCommand(reproToken))
	return b.String()
}

func renderFuzzFailure(tr trialResult, onFailureOutputs []string) string {
	var b strings.Builder
	b.WriteString("assay: MakeFuzz property failed")
	if tr.displaySite != "" {
		b.WriteString(" at ")
		b.WriteString(tr.displaySite)
	}
	b.WriteByte('\n')
	writeTrialDiagnostics(&b, tr, onFailureOutputs)
	return strings.TrimSuffix(b.String(), "\n")
}

const uniqueSliceExhaustHint = "hint: UniqueSlice and UniqueSliceBy sample with replacement and discard duplicate collisions under MustExhaust, consider PermSlice or Subslice over a finite slice for zero-discard exhaustion"

func writeSortedDiscardReasons(b *strings.Builder, reasons map[string]int) {
	keys := make([]string, 0, len(reasons))
	for k := range reasons {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		fmt.Fprintf(b, "  discard %s: %d\n", k, reasons[k])
	}
}

func renderDiscardExhaustion(checks, discards int, exhausted bool, reasons map[string]int) string {
	var b strings.Builder
	if exhausted {
		fmt.Fprintf(&b, "assay: healthcheck discard-exhaustion failed: domain exhausted with 0 passing checks (%d discards)\n", discards)
	} else {
		fmt.Fprintf(&b, "assay: healthcheck discard-exhaustion failed: %d discards exceeded limit (%d passing checks)\n", discards, checks)
	}
	writeSortedDiscardReasons(&b, reasons)
	return strings.TrimSuffix(b.String(), "\n")
}

func renderMustExhaustLimit(maxCases, checks, discards int, reasons map[string]int, sawUniqueCollision bool) string {
	var b strings.Builder
	fmt.Fprintf(&b, "assay: MustExhaust(%d) reached trial limit (%d checks, %d discards) before exhausting domain",
		maxCases, checks, discards)
	if len(reasons) > 0 {
		b.WriteByte('\n')
		writeSortedDiscardReasons(&b, reasons)
		if sawUniqueCollision {
			b.WriteString("  ")
			b.WriteString(uniqueSliceExhaustHint)
		}
	}
	return strings.TrimSuffix(b.String(), "\n")
}

func formatAssertShrinksUnexpectedErrors(prefix string, diags []recordedDiag) string {
	var b strings.Builder
	b.WriteString(prefix)
	for _, d := range diags {
		b.WriteByte('\n')
		writeRecordedDiag(&b, d, "")
	}
	return b.String()
}

func isZeroFormattedPct(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] != '0' && s[i] != '.' {
			return false
		}
	}
	return true
}

func minPositiveFixedPrec(v float64) int {
	if v > 0 {
		if p := int(-math.Log10(v)); p > 2 {
			return p
		}
	}
	return 2
}

// scaledHitBelowPct reports whether 100*hit < pct*checks over exact real
// numbers for 1 <= hit < checks and finite IEEE-754 pct in (0, 100].
func scaledHitBelowPct(hit, checks uint64, pct float64) bool {
	b := math.Float64bits(pct)
	exp := int((b >> 52) & 0x7ff)
	shift := 1075 - exp
	hiL, loL := bits.Mul64(hit, 100)
	bitLenL := bits.Len64(loL)
	if hiL != 0 {
		bitLenL = 64 + bits.Len64(hiL)
	}
	if bitLenL+shift > 117 {
		return false
	}
	mant := (uint64(1) << 52) | (b & ((1 << 52) - 1))
	hiR, loR := bits.Mul64(checks, mant)
	if shift >= 64 {
		hiL = loL << (shift - 64)
		loL = 0
	} else {
		hiL = (hiL << shift) | (loL >> (64 - shift))
		loL <<= shift
	}
	return hiL < hiR || (hiL == hiR && loL < loR)
}

func coverageRatioBelow(hit, checks int, pct float64) bool {
	if checks <= 0 || hit <= 0 {
		return true
	}
	if hit >= checks {
		return false
	}
	return scaledHitBelowPct(uint64(hit), uint64(checks), pct)
}

func minNonZeroPctPrec(pct float64) int {
	prec := minPositiveFixedPrec(pct)
	for pct > 0 && isZeroFormattedPct(strconv.FormatFloat(pct, 'f', prec, 64)) {
		prec++
	}
	return prec
}

func formatMinPositivePct(pct float64) string {
	return strconv.FormatFloat(pct, 'f', minNonZeroPctPrec(pct), 64)
}

func formatCoveragePcts(hit, checks int, wantPct float64) (wantStr, gotStr string) {
	gotPct := 0.0
	if hit > 0 && checks > 0 {
		gotPct = (float64(hit) * 100.0) / float64(checks)
		if gotPct >= wantPct {
			gotPct = math.Nextafter(wantPct, 0)
		}
	}
	scaleRef := gotPct
	if scaleRef == 0 {
		scaleRef = wantPct
	}
	for prec := minNonZeroPctPrec(scaleRef); ; prec++ {
		wantStr = strconv.FormatFloat(wantPct, 'f', prec, 64)
		gotStr = strconv.FormatFloat(gotPct, 'f', prec, 64)
		if wantStr != gotStr {
			return wantStr, gotStr
		}
	}
}

func formatTablePct(hit, checks int) string {
	pct := 0.0
	if hit > 0 && checks > 0 {
		pct = (float64(hit) * 100.0) / float64(checks)
	}
	return formatMinPositivePct(pct)
}

func evaluateCoverageGates(gates []coverageGate, checks int, labels map[string]int) string {
	var failures []string
	var seenReached map[string]struct{}
	reachedFailed := false
	for _, g := range gates {
		hit := labels[g.label]
		if g.reachedOnly {
			if _, dup := seenReached[g.label]; dup {
				continue
			}
			if seenReached == nil {
				seenReached = make(map[string]struct{}, len(gates))
			}
			seenReached[g.label] = struct{}{}
			if hit < 1 {
				reachedFailed = true
				failures = append(failures, fmt.Sprintf("RequireReached(%q): 0/%d hits", g.label, checks))
			}
			continue
		}
		if coverageRatioBelow(hit, checks, g.pct) {
			wantStr, gotStr := formatCoveragePcts(hit, checks, g.pct)
			failures = append(failures, fmt.Sprintf("RequireCoverage(%q, %s%%): %d/%d (%s%%)",
				g.label, wantStr, hit, checks, gotStr))
		}
	}
	if len(failures) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("assay: coverage gate failed:\n")
	for _, f := range failures {
		b.WriteString("  ")
		b.WriteString(f)
		b.WriteByte('\n')
	}
	if reachedFailed && len(seenReached) > checks {
		fmt.Fprintf(&b, "  hint: %d distinct RequireReached labels exceed %d executed checks, consider WithMinChecks(%d)\n",
			len(seenReached), checks, len(seenReached))
	}
	b.WriteString("  labels:\n")
	b.WriteString(formatSortedLabelTable(checks, labels, "    "))
	return strings.TrimSuffix(b.String(), "\n")
}

func formatSortedLabelTable(checks int, labels map[string]int, indent string) string {
	if len(labels) == 0 {
		return indent + "(none)\n"
	}
	keys := make([]string, 0, len(labels))
	for k := range labels {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	var b strings.Builder
	for _, k := range keys {
		c := labels[k]
		fmt.Fprintf(&b, "%s%s: %d/%d (%s%%)\n", indent, k, c, checks, formatTablePct(c, checks))
	}
	return b.String()
}

func formatSortedDriverStatsTable(drv DriverStats, indent string) string {
	seen := make(map[string]struct{}, len(drv.Executed)+len(drv.Ineligible))
	for k := range drv.Executed {
		seen[k] = struct{}{}
	}
	for k := range drv.Ineligible {
		seen[k] = struct{}{}
	}
	keys := make([]string, 0, len(seen))
	for k := range seen {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	var b strings.Builder
	for _, k := range keys {
		fmt.Fprintf(&b, "%s%s: executed=%d ineligible=%d\n", indent, k, drv.Executed[k], drv.Ineligible[k])
	}
	return b.String()
}

func (env *runnerEnv) logVerboseSummary(stats Stats) {
	env.outerTB.Helper()
	env.outerTB.Logf("assay: completed checks=%d discards=%d exhausted=%v shrink_trials=%d seed=%d",
		stats.Checks, stats.Discards, stats.Exhausted, stats.ShrinkTrials, stats.Seed)
	if len(stats.Labels) > 0 {
		env.outerTB.Logf("assay: labels:\n%s", strings.TrimSuffix(formatSortedLabelTable(stats.Checks, stats.Labels, "  "), "\n"))
	}
	if body := strings.TrimSuffix(formatSortedDriverStatsTable(stats.Driver, "  "), "\n"); body != "" {
		env.outerTB.Logf("assay: driver (early_stops=%d):\n%s", stats.Driver.EarlyStops, body)
	}
}

type unreachedDriverReport struct {
	unreached     []string
	opSpecs       []driverOpSpec
	executedOps   map[string]int
	ineligibleOps map[string]int
	earlyStops    int
}

func renderUnreachedDriverOps(checks int, reports []unreachedDriverReport) string {
	var b strings.Builder
	b.WriteString("assay: WithRequireOpsReached failed:")
	for i, rep := range reports {
		fmt.Fprintf(&b, "\n  Driver #%d unreached positive-weight operations across %d checks: %s\n",
			i+1, checks, strings.Join(rep.unreached, ", "))
		b.WriteString("  operations:\n")
		sorted := slices.Clone(rep.opSpecs)
		slices.SortFunc(sorted, func(a, c driverOpSpec) int {
			return cmp.Compare(a.name, c.name)
		})
		for _, sp := range sorted {
			cnt := rep.executedOps[sp.name]
			if sp.weight == 0 {
				fmt.Fprintf(&b, "    %s: %d executed (weight=0)\n", sp.name, cnt)
			} else {
				fmt.Fprintf(&b, "    %s: %d executed, %d ineligible\n", sp.name, cnt, rep.ineligibleOps[sp.name])
			}
		}
		if rep.earlyStops > 0 {
			fmt.Fprintf(&b, "  early stops: %d\n", rep.earlyStops)
		}
	}
	return strings.TrimSuffix(b.String(), "\n")
}

const (
	maxFormatValueBytes     = 16384
	maxGoStringReentryDepth = 8
	safeInvokeGoStringFunc  = "github.com/greatliontech/assay.safeInvokeGoString"
)

type activeRef struct {
	kind reflect.Kind
	ptr  uintptr
	len  int
	typ  reflect.Type
}

type valueFormatter struct {
	buf              strings.Builder
	truncated        bool
	goStringDepth    int
	inheritedDigests []uint64
	stackBuf         [16]activeRef
	stack            []activeRef
}

// FormatValue formats v deterministically in Go 1.25 syntax without raw heap
// pointer addresses, honoring callable panic-guarded [fmt.GoStringer] methods,
// dereferencing non-nil pointers (using composite literal address syntax for
// structs, arrays, and non-nil slices or maps, and single-element slice-index
// address syntax for other pointer targets), sorting map keys
// deterministically, bounding total output length, and rendering cyclic
// references as "<cycle>" while expanding shared acyclic references in full.
func FormatValue(v any) string {
	if v == nil {
		return "nil"
	}
	var f valueFormatter
	f.stack = f.stackBuf[:0]
	f.collectInheritedGoStringDigests()
	f.formatValue(reflect.ValueOf(v))
	return f.buf.String()
}

func (f *valueFormatter) collectInheritedGoStringDigests() {
	var pcs [34]uintptr
	n := runtime.Callers(2, pcs[:])
	if n < len(pcs) {
		return
	}
	reading := false
	var curVal uint64
	walkStackFramesFrom(3, func(fr runtime.Frame) bool {
		if reading {
			switch fr.Function {
			case trialAnchorQ0Func:
				curVal = (curVal << 2) | 0
				return true
			case trialAnchorQ1Func:
				curVal = (curVal << 2) | 1
				return true
			case trialAnchorQ2Func:
				curVal = (curVal << 2) | 2
				return true
			case trialAnchorQ3Func:
				curVal = (curVal << 2) | 3
				return true
			case goStringDigestStartFunc:
				f.inheritedDigests = append(f.inheritedDigests, curVal)
				reading = false
				return true
			}
		}
		switch fr.Function {
		case safeInvokeGoStringFunc:
			reading = false
			f.goStringDepth++
		case goStringDigestBoundaryFunc:
			reading = true
			curVal = 0
		}
		return true
	})
}

func hashActiveRef(r activeRef) uint64 {
	var buf [24]byte
	buf[0] = byte(r.kind)
	binary.LittleEndian.PutUint64(buf[8:16], uint64(r.ptr))
	binary.LittleEndian.PutUint64(buf[16:24], uint64(r.len))
	h := sha256.New()
	_, _ = h.Write(buf[:])
	_, _ = h.Write([]byte(formatReflectType(r.typ)))
	var sum [32]byte
	_ = h.Sum(sum[:0])
	return binary.LittleEndian.Uint64(sum[:8]) | (uint64(1) << 63)
}

func runGoStringDigestChain(digests []uint64, fn func()) {
	if len(digests) == 0 {
		runGoStringDigestBoundary(fn)
		return
	}
	nextFn := fn
	if len(digests) > 1 {
		rest := digests[1:]
		nextFn = func() {
			runGoStringDigestChain(rest, fn)
		}
	}
	tw := trialAnchorTower{
		kind: towerGoString,
		fn:   nextFn,
	}
	tw.pushQuads(digests[0])
	runGoStringDigestStart(&tw)
}

//go:noinline
func safeInvokeGoString(digests []uint64, gs fmt.GoStringer) (out string, ok bool) {
	defer func() {
		if recover() != nil {
			out = ""
			ok = false
		}
	}()
	runGoStringDigestChain(digests, func() {
		out = gs.GoString()
		ok = true
	})
	return out, ok
}

func (f *valueFormatter) writeStr(s string) {
	if f.truncated || len(s) == 0 {
		return
	}
	rem := maxFormatValueBytes - f.buf.Len()
	if len(s) <= rem {
		f.buf.WriteString(s)
		return
	}
	cut := rem
	for cut > 0 && rem-cut < utf8.UTFMax && !utf8.RuneStart(s[cut]) {
		cut--
	}
	f.buf.WriteString(s[:cut])
	f.buf.WriteString("...")
	f.truncated = true
}

func (f *valueFormatter) hasActiveRef(r activeRef) bool {
	for i := len(f.stack) - 1; i >= 0; i-- {
		if f.stack[i] == r {
			return true
		}
	}
	if len(f.inheritedDigests) > 0 {
		return slices.Contains(f.inheritedDigests, hashActiveRef(r))
	}
	return false
}

func (f *valueFormatter) pushRef(r activeRef) {
	f.stack = append(f.stack, r)
}

func (f *valueFormatter) popRef() {
	f.stack = f.stack[:len(f.stack)-1]
}

func (f *valueFormatter) tryGoString(rv reflect.Value) (string, bool) {
	if !rv.CanInterface() || f.goStringDepth >= maxGoStringReentryDepth {
		return "", false
	}
	gsType := reflect.TypeFor[fmt.GoStringer]()
	if !rv.Type().Implements(gsType) {
		return "", false
	}
	if rv.Kind() == reflect.Pointer && rv.IsNil() && rv.Type().Elem().Implements(gsType) {
		return "", false
	}
	var digestBuf [16]uint64
	digests := digestBuf[:0]
	for _, ref := range f.stack {
		digests = append(digests, hashActiveRef(ref))
	}
	return safeInvokeGoString(digests, rv.Interface().(fmt.GoStringer))
}

const goFieldSep = "\x3b "

func formatReflectFuncSig(t reflect.Type) string {
	var b strings.Builder
	b.WriteByte('(')
	numIn := t.NumIn()
	isVar := t.IsVariadic()
	for i := range numIn {
		if i > 0 {
			b.WriteString(", ")
		}
		if isVar && i == numIn-1 {
			b.WriteString("...")
			b.WriteString(formatReflectType(t.In(i).Elem()))
		} else {
			b.WriteString(formatReflectType(t.In(i)))
		}
	}
	b.WriteByte(')')
	switch numOut := t.NumOut(); numOut {
	case 0:
	case 1:
		b.WriteByte(' ')
		b.WriteString(formatReflectType(t.Out(0)))
	default:
		b.WriteString(" (")
		for i := range numOut {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteString(formatReflectType(t.Out(i)))
		}
		b.WriteByte(')')
	}
	return b.String()
}

func formatReflectStructType(t reflect.Type) string {
	numField := t.NumField()
	if numField == 0 {
		return "struct {}"
	}
	var b strings.Builder
	b.WriteString("struct { ")
	for i := range numField {
		if i > 0 {
			b.WriteString(goFieldSep)
		}
		sf := t.Field(i)
		if !sf.Anonymous {
			b.WriteString(sf.Name)
			b.WriteByte(' ')
		}
		b.WriteString(formatReflectType(sf.Type))
		if sf.Tag != "" {
			b.WriteByte(' ')
			b.WriteString(strconv.Quote(string(sf.Tag)))
		}
	}
	b.WriteString(" }")
	return b.String()
}

func formatReflectInterfaceType(t reflect.Type) string {
	numMethod := t.NumMethod()
	if numMethod == 0 {
		return "any"
	}
	var b strings.Builder
	b.WriteString("interface { ")
	for i := range numMethod {
		if i > 0 {
			b.WriteString(goFieldSep)
		}
		m := t.Method(i)
		b.WriteString(m.Name)
		b.WriteString(formatReflectFuncSig(m.Type))
	}
	b.WriteString(" }")
	return b.String()
}

func formatReflectType(t reflect.Type) string {
	if t.Name() != "" {
		return t.String()
	}
	switch t.Kind() {
	case reflect.Interface:
		return formatReflectInterfaceType(t)
	case reflect.Slice:
		if t.Elem().PkgPath() == "" && t.Elem().Name() == "uint8" {
			return "[]byte"
		}
		return "[]" + formatReflectType(t.Elem())
	case reflect.Array:
		return "[" + strconv.Itoa(t.Len()) + "]" + formatReflectType(t.Elem())
	case reflect.Pointer:
		return "*" + formatReflectType(t.Elem())
	case reflect.Map:
		return "map[" + formatReflectType(t.Key()) + "]" + formatReflectType(t.Elem())
	case reflect.Chan:
		elemStr := formatReflectType(t.Elem())
		switch t.ChanDir() {
		case reflect.RecvDir:
			return "<-chan " + elemStr
		case reflect.SendDir:
			return "chan<- " + elemStr
		default:
			if t.Elem().Name() == "" && t.Elem().Kind() == reflect.Chan && t.Elem().ChanDir() == reflect.RecvDir {
				return "chan (" + elemStr + ")"
			}
			return "chan " + elemStr
		}
	case reflect.Func:
		return "func" + formatReflectFuncSig(t)
	default:
		// All named types returned above, leaving reflect.Struct as the
		// remaining unnamed composite kind.
		return formatReflectStructType(t)
	}
}

func typeEndsWithResultlessFunc(t reflect.Type) bool {
	for t.Name() == "" {
		switch t.Kind() {
		case reflect.Func:
			switch t.NumOut() {
			case 0:
				return true
			case 1:
				t = t.Out(0)
			default:
				return false
			}
		case reflect.Slice, reflect.Array, reflect.Map, reflect.Pointer:
			t = t.Elem()
		case reflect.Chan:
			if t.ChanDir() == reflect.BothDir && t.Elem().Name() == "" && t.Elem().Kind() == reflect.Chan && t.Elem().ChanDir() == reflect.RecvDir {
				return false
			}
			t = t.Elem()
		default:
			return false
		}
	}
	return false
}

func (f *valueFormatter) formatNilSliceOrMap(t reflect.Type) {
	if typeEndsWithResultlessFunc(t) {
		f.writeStr("(")
		f.writeStr(formatReflectType(t))
		f.writeStr(")(nil)")
		return
	}
	f.writeStr(formatReflectType(t))
	f.writeStr("(nil)")
}

func isAddressableCompositeElem(elem reflect.Value) bool {
	switch elem.Kind() {
	case reflect.Struct, reflect.Array:
		return true
	case reflect.Slice, reflect.Map:
		return !elem.IsNil()
	default:
		return false
	}
}

func (f *valueFormatter) formatValue(rv reflect.Value) {
	if f.truncated {
		return
	}
	switch rv.Kind() {
	case reflect.Interface:
		if rv.IsNil() {
			f.writeStr("nil")
			return
		}
		f.formatValue(rv.Elem())
	case reflect.Pointer:
		if rv.IsNil() {
			if s, ok := f.tryGoString(rv); ok {
				f.writeStr(s)
				return
			}
			f.writeStr("(")
			f.writeStr(formatReflectType(rv.Type()))
			f.writeStr(")(nil)")
			return
		}
		ref := activeRef{kind: reflect.Pointer, ptr: rv.Pointer(), typ: rv.Type()}
		if f.hasActiveRef(ref) {
			f.writeStr("<cycle>")
			return
		}
		f.pushRef(ref)
		defer f.popRef()
		if s, ok := f.tryGoString(rv); ok {
			f.writeStr(s)
			return
		}
		elem := rv.Elem()
		if isAddressableCompositeElem(elem) {
			f.writeStr("&")
			f.formatCompositeElem(elem)
			return
		}
		f.writeStr("&[]")
		f.writeStr(formatReflectType(elem.Type()))
		f.writeStr("{")
		f.formatValue(elem)
		f.writeStr("}[0]")
	case reflect.Slice:
		if rv.IsNil() {
			if s, ok := f.tryGoString(rv); ok {
				f.writeStr(s)
				return
			}
			f.formatNilSliceOrMap(rv.Type())
			return
		}
		f.formatNonNilSlice(rv, true)
	case reflect.Map:
		if rv.IsNil() {
			if s, ok := f.tryGoString(rv); ok {
				f.writeStr(s)
				return
			}
			f.formatNilSliceOrMap(rv.Type())
			return
		}
		f.formatNonNilMap(rv, true)
	case reflect.Struct:
		if s, ok := f.tryGoString(rv); ok {
			f.writeStr(s)
			return
		}
		f.formatStructBody(rv)
	case reflect.Array:
		if s, ok := f.tryGoString(rv); ok {
			f.writeStr(s)
			return
		}
		f.formatArrayBody(rv)
	default:
		if s, ok := f.tryGoString(rv); ok {
			f.writeStr(s)
			return
		}
		f.formatScalarOrOpaque(rv)
	}
}

func (f *valueFormatter) formatCompositeElem(elem reflect.Value) {
	switch elem.Kind() {
	case reflect.Struct:
		f.formatStructBody(elem)
	case reflect.Array:
		f.formatArrayBody(elem)
	case reflect.Slice:
		f.formatNonNilSlice(elem, false)
	default:
		f.formatNonNilMap(elem, false)
	}
}

func (f *valueFormatter) formatNonNilSlice(rv reflect.Value, checkGoString bool) {
	track := rv.Len() > 0 && (rv.Type().Elem().Size() > 0 || (checkGoString && rv.CanInterface() && rv.Type().Implements(reflect.TypeFor[fmt.GoStringer]())))
	if track {
		ref := activeRef{kind: reflect.Slice, ptr: rv.Pointer(), len: rv.Len(), typ: rv.Type()}
		if f.hasActiveRef(ref) {
			f.writeStr("<cycle>")
			return
		}
		f.pushRef(ref)
		defer f.popRef()
	}
	if checkGoString {
		if s, ok := f.tryGoString(rv); ok {
			f.writeStr(s)
			return
		}
	}
	f.writeStr(formatReflectType(rv.Type()))
	f.writeStr("{")
	n := rv.Len()
	for i := 0; i < n && !f.truncated; i++ {
		if i > 0 {
			f.writeStr(", ")
		}
		f.formatValue(rv.Index(i))
	}
	f.writeStr("}")
}

type formattedMapEntry struct {
	keyStr  string
	keyType string
	val     reflect.Value
	valStr  string
	hasVal  bool
}

func dynamicKeyTypeString(k reflect.Value) string {
	if k.Kind() == reflect.Interface && !k.IsNil() {
		return formatReflectType(k.Elem().Type())
	}
	return formatReflectType(k.Type())
}

func (f *valueFormatter) formatSubValue(sub reflect.Value) string {
	savedBuf := f.buf
	savedTrunc := f.truncated
	f.buf = strings.Builder{}
	f.truncated = false
	f.formatValue(sub)
	out := f.buf.String()
	f.buf = savedBuf
	f.truncated = savedTrunc
	return out
}

func (f *valueFormatter) formatNonNilMap(rv reflect.Value, checkGoString bool) {
	ref := activeRef{kind: reflect.Map, ptr: rv.Pointer(), typ: rv.Type()}
	if f.hasActiveRef(ref) {
		f.writeStr("<cycle>")
		return
	}
	f.pushRef(ref)
	defer f.popRef()
	if checkGoString {
		if s, ok := f.tryGoString(rv); ok {
			f.writeStr(s)
			return
		}
	}
	typStr := formatReflectType(rv.Type())
	if rv.Len() == 0 {
		f.writeStr(typStr)
		f.writeStr("{}")
		return
	}
	entries := make([]formattedMapEntry, 0, rv.Len())
	iter := rv.MapRange()
	for iter.Next() {
		k := iter.Key()
		entries = append(entries, formattedMapEntry{
			keyStr:  f.formatSubValue(k),
			keyType: dynamicKeyTypeString(k),
			val:     iter.Value(),
		})
	}
	slices.SortFunc(entries, func(a, b formattedMapEntry) int {
		return cmp.Or(cmp.Compare(a.keyStr, b.keyStr), cmp.Compare(a.keyType, b.keyType))
	})
	for i := 0; i < len(entries); {
		j := i + 1
		for j < len(entries) && entries[j].keyStr == entries[i].keyStr && entries[j].keyType == entries[i].keyType {
			j++
		}
		if j-i > 1 {
			for k := i; k < j; k++ {
				entries[k].valStr = f.formatSubValue(entries[k].val)
				entries[k].hasVal = true
			}
			slices.SortFunc(entries[i:j], func(a, b formattedMapEntry) int {
				return cmp.Compare(a.valStr, b.valStr)
			})
		}
		i = j
	}
	f.writeStr(typStr)
	f.writeStr("{")
	for i, e := range entries {
		if f.truncated {
			return
		}
		if i > 0 {
			f.writeStr(", ")
		}
		f.writeStr(e.keyStr)
		f.writeStr(": ")
		if e.hasVal {
			f.writeStr(e.valStr)
		} else {
			f.formatValue(e.val)
		}
	}
	f.writeStr("}")
}

func (f *valueFormatter) formatStructBody(rv reflect.Value) {
	typ := rv.Type()
	f.writeStr(formatReflectType(typ))
	f.writeStr("{")
	n := rv.NumField()
	for i := 0; i < n && !f.truncated; i++ {
		if i > 0 {
			f.writeStr(", ")
		}
		f.writeStr(typ.Field(i).Name)
		f.writeStr(": ")
		f.formatValue(rv.Field(i))
	}
	f.writeStr("}")
}

func (f *valueFormatter) formatArrayBody(rv reflect.Value) {
	f.writeStr(formatReflectType(rv.Type()))
	f.writeStr("{")
	n := rv.Len()
	for i := 0; i < n && !f.truncated; i++ {
		if i > 0 {
			f.writeStr(", ")
		}
		f.formatValue(rv.Index(i))
	}
	f.writeStr("}")
}

func formatFloatSpecial(v float64, typStr string, isPlainFloat64 bool) string {
	var expr string
	switch {
	case math.IsNaN(v):
		expr = "math.NaN()"
	case math.IsInf(v, 1):
		expr = "math.Inf(1)"
	default:
		expr = "math.Inf(-1)"
	}
	if isPlainFloat64 {
		return expr
	}
	return typStr + "(" + expr + ")"
}

func formatFiniteFloat(v float64, bitSize int) string {
	return strconv.FormatFloat(v, 'g', -1, bitSize)
}

func (f *valueFormatter) formatScalarOrOpaque(rv reflect.Value) {
	switch rv.Kind() {
	case reflect.Bool:
		f.writeStr(strconv.FormatBool(rv.Bool()))
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		f.writeStr(strconv.FormatInt(rv.Int(), 10))
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		f.writeStr("0x" + strconv.FormatUint(rv.Uint(), 16))
	case reflect.Float32, reflect.Float64:
		bitSize := 64
		if rv.Kind() == reflect.Float32 {
			bitSize = 32
		}
		val := rv.Float()
		if math.IsNaN(val) || math.IsInf(val, 0) {
			t := rv.Type()
			isPlain64 := t.PkgPath() == "" && t.Name() == "float64"
			f.writeStr(formatFloatSpecial(val, formatReflectType(t), isPlain64))
			return
		}
		f.writeStr(formatFiniteFloat(val, bitSize))
	case reflect.Complex64, reflect.Complex128:
		bitSize := 64
		compPlain64 := true
		if rv.Kind() == reflect.Complex64 {
			bitSize = 32
			compPlain64 = false
		}
		c := rv.Complex()
		re, im := real(c), imag(c)
		if math.IsNaN(re) || math.IsInf(re, 0) || math.IsNaN(im) || math.IsInf(im, 0) {
			compTyp := "float64"
			if !compPlain64 {
				compTyp = "float32"
			}
			var reStr, imStr string
			if math.IsNaN(re) || math.IsInf(re, 0) {
				reStr = formatFloatSpecial(re, compTyp, compPlain64)
			} else {
				reStr = formatFiniteFloat(re, bitSize)
			}
			if math.IsNaN(im) || math.IsInf(im, 0) {
				imStr = formatFloatSpecial(im, compTyp, compPlain64)
			} else {
				imStr = formatFiniteFloat(im, bitSize)
			}
			t := rv.Type()
			expr := "complex(" + reStr + ", " + imStr + ")"
			if t.PkgPath() == "" && (t.Name() == "complex128" || t.Name() == "complex64") {
				f.writeStr(expr)
				return
			}
			f.writeStr(formatReflectType(t) + "(" + expr + ")")
			return
		}
		reStr := formatFiniteFloat(re, bitSize)
		imStr := formatFiniteFloat(im, bitSize)
		if imStr[0] == '-' {
			f.writeStr("(" + reStr + imStr + "i)")
			return
		}
		f.writeStr("(" + reStr + "+" + imStr + "i)")
	case reflect.String:
		f.writeStr(strconv.Quote(rv.String()))
	default:
		typStr := formatReflectType(rv.Type())
		if rv.IsNil() {
			f.writeStr("(")
			f.writeStr(typStr)
			f.writeStr(")(nil)")
			return
		}
		f.writeStr("<")
		f.writeStr(typStr)
		f.writeStr(">")
	}
}
