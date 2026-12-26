package assay

import (
	"math"
	"math/rand/v2"
	"reflect"
	"runtime"
	"slices"
	"testing"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
	"github.com/greatliontech/assay/internal/shrink"
)

// Exact TB / *T / Stats / DriverStats structural reflection contracts,
// direct white-box totality checks on internal frame/width/cap helpers, and linear scaling.

func TestTBSurfaceAndTMethodExclusionContract(t *testing.T) {
	tbType := reflect.TypeFor[TB]()
	var tbMethods []string
	for i := range tbType.NumMethod() {
		tbMethods = append(tbMethods, tbType.Method(i).Name)
	}
	wantTB := []string{
		"Cleanup", "Context", "Error", "Errorf", "Fail", "FailNow", "Failed",
		"Fatal", "Fatalf", "Helper", "Log", "Logf", "Name", "Output", "TempDir",
	}
	slices.Sort(tbMethods)
	if !slices.Equal(tbMethods, wantTB) {
		t.Fatalf("TB methods = %v, want exact 15 %v", tbMethods, wantTB)
	}

	// Verify *testing.T, *testing.B, *testing.F, and *assay.T all satisfy assay.TB.
	var (
		_ TB = (*testing.T)(nil)
		_ TB = (*testing.B)(nil)
		_ TB = (*testing.F)(nil)
		_ TB = (*T)(nil)
	)

	tPtrType := reflect.TypeFor[*T]()
	var tMethods []string
	for i := range tPtrType.NumMethod() {
		tMethods = append(tMethods, tPtrType.Method(i).Name)
	}
	slices.Sort(tMethods)
	wantT := []string{
		"Classify", "Cleanup", "Context", "Discard", "Error", "Errorf", "Event",
		"Fail", "FailNow", "Failed", "Fatal", "Fatalf", "FlushRepro", "Helper",
		"Log", "Logf", "Name", "OnFailure", "Output", "Target", "TempDir", "Verdict",
	}
	if !slices.Equal(tMethods, wantT) {
		t.Fatalf("*T exported methods = %v, want exact %v", tMethods, wantT)
	}
	for _, forbidden := range []string{"Skip", "Skipf", "SkipNow", "Setenv", "Chdir", "Parallel"} {
		if _, exists := tPtrType.MethodByName(forbidden); exists {
			t.Fatalf("*T MUST omit %s", forbidden)
		}
	}

	// Verify Stats and DriverStats exact exported field names & types.
	statsType := reflect.TypeFor[Stats]()
	wantStats := []string{"Checks", "Discards", "Exhausted", "Seed", "ShrinkTrials", "Labels", "Targets", "Driver"}
	if statsType.NumField() != len(wantStats) {
		t.Fatalf("Stats field count = %d, want %d", statsType.NumField(), len(wantStats))
	}
	for i, name := range wantStats {
		if statsType.Field(i).Name != name {
			t.Fatalf("Stats field #%d = %q, want %q", i, statsType.Field(i).Name, name)
		}
	}

	drvStatsType := reflect.TypeFor[DriverStats]()
	wantDrvStats := []string{"Executed", "Ineligible", "EarlyStops"}
	if drvStatsType.NumField() != len(wantDrvStats) {
		t.Fatalf("DriverStats field count = %d, want %d", drvStatsType.NumField(), len(wantDrvStats))
	}
	for i, name := range wantDrvStats {
		if drvStatsType.Field(i).Name != name {
			t.Fatalf("DriverStats field #%d = %q, want %q", i, drvStatsType.Field(i).Name, name)
		}
	}

	// Verify SwarmOption embeds both Option and DriverOption.
	var sw SwarmOption = WithSwarm()
	var _ Option = sw
	var _ DriverOption = sw
	var dCfg driverConfig
	sw.applyDriverOption(&dCfg)
	sw.sealSwarmOption()
	if !dCfg.swarm {
		t.Fatalf("WithSwarm().applyDriverOption did not set swarm=true")
	}
}

func TestInternalHelperTotalityAndEdgeContracts(t *testing.T) {
	// 1. Frame/PC/site helper totality on zero/empty/all-helper inputs.
	if got := funcNameForPC(0); got != "" {
		t.Fatalf("funcNameForPC(0) = %q, want \"\"", got)
	}
	if s := formatFrameSite(runtime.Frame{Function: "pkg.Fn", File: "", Line: 9}); s != "pkg.Fn@unknown:9" {
		t.Fatalf("formatFrameSite empty file = %q", s)
	}
	if d := formatDisplaySite(runtime.Frame{Function: "pkg.Fn", File: "", Line: 9}); d != "" {
		t.Fatalf("formatDisplaySite empty file = %q, want \"\"", d)
	}
	if in, nh, disp := resolveReportSitesFromPCs(nil, nil); in != "unknown" || nh != "unknown" || disp != "" {
		t.Fatalf("resolveReportSitesFromPCs(nil) = (%q,%q,%q)", in, nh, disp)
	}
	if site, typ, disp := capturePanicIdentity(nil, nil, nil); site != "runtime" || typ != "<nil>" || disp != "" {
		t.Fatalf("capturePanicIdentity(nil, nil) = (%q,%q,%q)", site, typ, disp)
	}
	if _, ok := resolveFirstExternalFrame(nil); ok {
		t.Fatalf("resolveFirstExternalFrame(nil) returned ok=true")
	}
	if got := formatCallerFileLine(runtime.Frame{}, false); got != "unknown:0" {
		t.Fatalf("formatCallerFileLine(empty, false) = %q, want unknown:0", got)
	}
	if got := helperFuncFromPCs(nil); got != "" {
		t.Fatalf("helperFuncFromPCs(nil) = %q, want \"\"", got)
	}
	atEmpty := &T{}
	atEmpty.recordHelperFromPCs(nil)
	if len(atEmpty.helpers) != 0 {
		t.Fatalf("recordHelperFromPCs(nil) recorded helper: %v", atEmpty.helpers)
	}

	// Capture live stack PCs and mark EVERY external function on stack in helpers map to exercise all-helper fallback!
	var pcs [32]uintptr
	n := runtime.Callers(1, pcs[:])
	allHelpers := make(map[string]struct{})
	frames := runtime.CallersFrames(pcs[:n])
	for {
		fr, more := frames.Next()
		allHelpers[fr.Function] = struct{}{}
		if !more {
			break
		}
	}
	inAll, nhAll, dispAll := resolveReportSitesFromPCs(pcs[:n], allHelpers)
	if inAll == "unknown" || inAll != nhAll || dispAll == "" {
		t.Fatalf("all-helper resolveReportSitesFromPCs = (%q,%q,%q)", inAll, nhAll, dispAll)
	}
	pSiteAll, pTypAll, pDispAll := capturePanicIdentity("boom", pcs[:n], allHelpers)
	if pSiteAll == "runtime" || pTypAll != "string" || pDispAll == "" {
		t.Fatalf("all-helper capturePanicIdentity = (%q,%q,%q)", pSiteAll, pTypAll, pDispAll)
	}
	// Single-frame helper slice exercises `!more` termination on an external helper frame.
	if in1, nh1, d1 := resolveReportSitesFromPCs(pcs[:1], allHelpers); in1 == "unknown" || in1 != nh1 || d1 == "" {
		t.Fatalf("1-frame all-helper resolveReportSitesFromPCs = (%q,%q,%q)", in1, nh1, d1)
	}
	if s1, _, d1 := capturePanicIdentity("boom", pcs[:1], allHelpers); s1 == "runtime" || d1 == "" {
		t.Fatalf("1-frame all-helper capturePanicIdentity = (%q,%q)", s1, d1)
	}
	// Stack containing strictly runtime.* PCs exercises no-external-frame fallback.
	var rtOnlyPCs []uintptr
	frames2 := runtime.CallersFrames(pcs[:n])
	for {
		fr, more := frames2.Next()
		if len(fr.Function) >= 8 && fr.Function[:8] == "runtime." && fr.PC != 0 {
			rtOnlyPCs = append(rtOnlyPCs, fr.PC)
		}
		if !more {
			break
		}
	}
	if len(rtOnlyPCs) > 0 {
		if _, ok := resolveFirstExternalFrame(rtOnlyPCs); ok {
			t.Fatalf("runtime-only resolveFirstExternalFrame returned ok=true")
		}
		if inR, nhR, dR := resolveReportSitesFromPCs(rtOnlyPCs, nil); inR != "unknown" || nhR != "unknown" || dR != "" {
			t.Fatalf("runtime-only resolveReportSitesFromPCs = (%q,%q,%q)", inR, nhR, dR)
		}
		if sR, _, dR := capturePanicIdentity(123, rtOnlyPCs, nil); sR != "runtime" || dR != "" {
			t.Fatalf("runtime-only capturePanicIdentity = (%q,%q)", sR, dR)
		}
	}

	// WalkCursor ErrDomainExhausted maps to trial Discard("domain-exhausted").
	envExh := newRunnerEnv(newSpyTB(t, "DomainExh"), resolvedConfig{})
	trExh := envExh.runOneTrial(trialSpec{mode: modeAuto}, func(at *T) {
		at.handleWalkErr(choicetree.ErrDomainExhausted)
	})
	if trExh.outcome != outcomeDiscard || trExh.discardReason != "domain-exhausted" {
		t.Fatalf("ErrDomainExhausted outcome=%d reason=%q", trExh.outcome, trExh.discardReason)
	}

	// 2. minByteWidth across all 8 byte-width tiers (1..8) and fuzzDecoder edge clamps.
	widthCases := [][2]uint64{
		{0x00, 1}, {0xFF, 1},
		{0x100, 2}, {0xFFFF, 2},
		{0x10000, 3}, {0xFFFFFF, 3},
		{0x1000000, 4}, {0xFFFFFFFF, 4},
		{0x100000000, 5}, {0xFFFFFFFFFF, 5},
		{0x10000000000, 6}, {0xFFFFFFFFFFFF, 6},
		{0x1000000000000, 7}, {0xFFFFFFFFFFFFFF, 7},
		{0x100000000000000, 8}, {math.MaxUint64, 8},
	}
	for _, tc := range widthCases {
		if got := minByteWidth(tc[0]); got != int(tc[1]) {
			t.Fatalf("minByteWidth(0x%x) = %d, want %d", tc[0], got, tc[1])
		}
	}
	fdEmpty := newFuzzDecoder(nil)
	if fdEmpty.chooseChoice(nil) != 0 || fdEmpty.chooseChoice([]uint32{0, 5}) != 1 {
		t.Fatalf("fuzzDecoder chooseChoice 0/1-arm edge failed")
	}
	if fdEmpty.choosePermDigit(0) != 0 || fdEmpty.choosePermDigit(5) != 0 {
		t.Fatalf("fuzzDecoder choosePermDigit empty/0 edge failed")
	}
	if fdEmpty.chooseLen(3, 3) != 3 || fdEmpty.chooseU64Payload(9, 9, 9) != 9 || fdEmpty.chooseInt(4, 4, 4) != 4 {
		t.Fatalf("fuzzDecoder singleton edges failed")
	}
	oneR := ir.CustomRuneAlphabet("q")
	if fdEmpty.chooseBytes(0, 5, ir.FullByteAlphabet()) == nil || fdEmpty.chooseRunes(0, 5, ir.UTF8Alphabet()) != "" || fdEmpty.chooseRune(oneR) != 'q' {
		t.Fatalf("fuzzDecoder empty bytes/runes/1-rune edges failed")
	}

	// 3. nextPermGroup uint32 wraparound skips 0 cleanly, and computeDiscardCap saturates without overflow.
	atWrap := &T{permGroupSeq: math.MaxUint32}
	if g := atWrap.nextPermGroup(); g != 1 {
		t.Fatalf("nextPermGroup wraparound = %d, want 1", g)
	}
	if got := computeDiscardCap(1); got != 100 {
		t.Fatalf("computeDiscardCap(1) = %d, want 100", got)
	}
	if got := computeDiscardCap(10); got != 100 {
		t.Fatalf("computeDiscardCap(10) = %d, want 100", got)
	}
	if got := computeDiscardCap(11); got != 110 {
		t.Fatalf("computeDiscardCap(11) = %d, want 110", got)
	}
	if got := computeDiscardCap(math.MaxInt / 10); got != 10*(math.MaxInt/10) {
		t.Fatalf("computeDiscardCap(MaxInt/10) = %d, want %d", got, 10*(math.MaxInt/10))
	}
	if got := computeDiscardCap(math.MaxInt/10 + 1); got != math.MaxInt {
		t.Fatalf("computeDiscardCap(MaxInt/10+1) = %d, want MaxInt", got)
	}
	if got := computeDiscardCap(math.MaxInt); got != math.MaxInt {
		t.Fatalf("computeDiscardCap(MaxInt) = %d, want MaxInt", got)
	}

	// Swarm mask non-emptiness & gating invariants: nil when !swarmEnabled or instID == nil,
	// >= 1 positive-weight arm enabled, 0 zero-weight arms enabled, and per-instance caching.
	atNoSw := &T{swarmEnabled: false, rng: rand.New(rand.NewPCG(1, 2))}
	if atNoSw.getOrDrawSwarmMask(new(byte), []uint32{1, 1}) != nil {
		t.Fatalf("getOrDrawSwarmMask returned non-nil when swarmEnabled=false")
	}
	atNilInst := &T{swarmEnabled: true, rng: rand.New(rand.NewPCG(1, 2))}
	if atNilInst.getOrDrawSwarmMask(nil, []uint32{1, 1}) != nil {
		t.Fatalf("getOrDrawSwarmMask returned non-nil when instID=nil")
	}
	// Direct recordEvent meta vs bare invariant, and nested SpanDraw inside SpanRecursive popSpan invariant.
	atMeta := &T{recordMeta: true}
	atMeta.pushSpan(ir.SpanRecursive, "R", shrink.EventMeta{})
	atMeta.pushSpan(ir.SpanDraw, "inner", shrink.EventMeta{})
	atMeta.popSpan()
	if atMeta.recSpanDepth != 1 || !atMeta.tape.HasMeta() {
		t.Fatalf("popSpan(SpanDraw) decremented recSpanDepth=%d or dropped Meta", atMeta.recSpanDepth)
	}
	atMeta.popSpan()
	if atMeta.recSpanDepth != 0 {
		t.Fatalf("popSpan(SpanRecursive) left recSpanDepth=%d", atMeta.recSpanDepth)
	}
	atBare := &T{recordMeta: false}
	atBare.recordEvent(ir.BoolEvent(true), shrink.EventMeta{})
	if atBare.tape.HasMeta() || len(atBare.tape.Events) != 1 {
		t.Fatalf("recordMeta=false allocated Meta: hasMeta=%v len=%d", atBare.tape.HasMeta(), len(atBare.tape.Events))
	}
	if (&T{}).Name() != "" {
		t.Fatalf("zero-value (*T).Name() != \"\"")
	}
	for seed := range uint64(64) {
		for _, weights := range [][]uint32{{0, 5, 0}, {0, 3, 4, 0}} {
			atSw := &T{
				swarmEnabled: true,
				rng:          rand.New(rand.NewPCG(seed+1, 99)),
			}
			inst := new(byte)
			m1 := atSw.getOrDrawSwarmMask(inst, weights)
			m2 := atSw.getOrDrawSwarmMask(inst, weights)
			if len(m1) != len(weights) || !slices.Equal(m1, m2) {
				t.Fatalf("seed=%d getOrDrawSwarmMask cache/len mismatch: m1=%v m2=%v", seed, m1, m2)
			}
			posEnabled := 0
			for i, w := range weights {
				if w == 0 && m1[i] {
					t.Fatalf("seed=%d getOrDrawSwarmMask enabled zero-weight arm %d: %v", seed, i, m1)
				}
				if w > 0 && m1[i] {
					posEnabled++
				}
			}
			if posEnabled < 1 {
				t.Fatalf("seed=%d getOrDrawSwarmMask enabled 0 positive-weight arms for weights=%v: %v", seed, weights, m1)
			}
		}
	}

	// 4. Linear scaling check across 500 search trials with collection draws.
	spyScale := newSpyTB(t, "TestScale500")
	slGen := testSliceIntGen(0, 12, testIntGen(-1000, 1000, 0))
	stScale := Check(spyScale, func(at *T) {
		xs := slGen.Draw(at, "xs")
		if len(xs) > 12 {
			at.Fatalf("len=%d", len(xs))
		}
	}, WithChecks(500), WithSeed(31415), WithEnv(nil))
	if spyScale.Failed() || stScale.Checks != 500 {
		t.Fatalf("500-trial scaling check failed: stats=%+v err=%s", stScale, spyScale.joinedErrors())
	}
}
