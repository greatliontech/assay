package assay

import (
	"fmt"
	"math"
	"math/bits"
	"slices"
	"strconv"
	"strings"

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

func writeTrialDiagnostics(b *strings.Builder, tr trialResult, onFailureOutputs []string) {
	if tr.contractErr != "" {
		b.WriteString("  failure: contract error: ")
		b.WriteString(tr.contractErr)
		b.WriteByte('\n')
	}
	for _, d := range tr.errors {
		b.WriteString("  failure: ")
		if d.site != "" && d.site != tr.displaySite {
			b.WriteString(d.site)
			b.WriteString(": ")
		}
		b.WriteString(d.msg)
		b.WriteByte('\n')
	}

	for i, dr := range tr.capturedDraws {
		if dr.label != "" {
			fmt.Fprintf(b, "  draw %s = %s\n", dr.label, dr.value)
		} else {
			fmt.Fprintf(b, "  draw #%d = %s\n", i, dr.value)
		}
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

func renderDiscardExhaustion(checks, discards int, exhausted bool, reasons map[string]int) string {
	var b strings.Builder
	if exhausted {
		fmt.Fprintf(&b, "assay: healthcheck discard-exhaustion failed: domain exhausted with 0 passing checks (%d discards)\n", discards)
	} else {
		fmt.Fprintf(&b, "assay: healthcheck discard-exhaustion failed: %d discards exceeded limit (%d passing checks)\n", discards, checks)
	}
	keys := make([]string, 0, len(reasons))
	for k := range reasons {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		fmt.Fprintf(&b, "  discard %s: %d\n", k, reasons[k])
	}
	return strings.TrimSuffix(b.String(), "\n")
}

func formatAssertShrinksUnexpectedErrors(prefix string, diags []recordedDiag) string {
	var b strings.Builder
	b.WriteString(prefix)
	for _, d := range diags {
		b.WriteString("\n  failure: ")
		if d.site != "" {
			b.WriteString(d.site)
			b.WriteString(": ")
		}
		b.WriteString(d.msg)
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
	prec := minPositiveFixedPrec(scaleRef)
	for {
		wantStr = strconv.FormatFloat(wantPct, 'f', prec, 64)
		gotStr = strconv.FormatFloat(gotPct, 'f', prec, 64)
		if wantStr != gotStr && (gotPct == 0 || !isZeroFormattedPct(gotStr)) {
			return wantStr, gotStr
		}
		prec++
	}
}

func formatTablePct(hit, checks int) string {
	pct := 0.0
	if hit > 0 && checks > 0 {
		pct = (float64(hit) * 100.0) / float64(checks)
	}
	prec := minPositiveFixedPrec(pct)
	for {
		s := strconv.FormatFloat(pct, 'f', prec, 64)
		if pct == 0 || !isZeroFormattedPct(s) {
			return s
		}
		prec++
	}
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

func (env *runnerEnv) logVerboseSummary(stats Stats) {
	env.outerTB.Helper()
	env.outerTB.Logf("assay: completed checks=%d discards=%d exhausted=%v shrink_trials=%d seed=%d",
		stats.Checks, stats.Discards, stats.Exhausted, stats.ShrinkTrials, stats.Seed)
	if len(stats.Labels) > 0 {
		env.outerTB.Logf("assay: labels:\n%s", strings.TrimSuffix(formatSortedLabelTable(stats.Checks, stats.Labels, "  "), "\n"))
	}
}
