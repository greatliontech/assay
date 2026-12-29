package assay

import (
	"fmt"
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

func evaluateCoverageGates(gates []coverageGate, checks int, labels map[string]int) string {
	var failures []string
	var seenReached map[string]struct{}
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
				failures = append(failures, fmt.Sprintf("RequireReached(%q): 0/%d hits", g.label, checks))
			}
			continue
		}
		if checks == 0 || float64(hit)/float64(checks) < g.pct/100.0 {
			gotPct := 0.0
			if checks > 0 {
				gotPct = (float64(hit) * 100.0) / float64(checks)
			}
			failures = append(failures, fmt.Sprintf("RequireCoverage(%q, %.2f%%): %d/%d (%.2f%%)",
				g.label, g.pct, hit, checks, gotPct))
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
		pct := 0.0
		if checks > 0 {
			pct = (float64(c) * 100.0) / float64(checks)
		}
		fmt.Fprintf(&b, "%s%s: %d/%d (%.1f%%)\n", indent, k, c, checks, pct)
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
