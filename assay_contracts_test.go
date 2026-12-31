package assay

import (
	"fmt"
	"go/ast"
	"go/doc"
	"go/doc/comment"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"io/fs"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unicode"
	"unicode/utf8"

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
		"Fail", "FailNow", "Failed", "Fatal", "Fatalf", "FlushRepro", "HasReached", "Helper",
		"Log", "Logf", "Name", "OnFailure", "Output", "RequireReached", "Target", "TempDir",
		"Verdict", "WithoutDraws",
	}
	if !slices.Equal(tMethods, wantT) {
		t.Fatalf("*T exported methods = %v, want exact %v", tMethods, wantT)
	}
	for _, forbidden := range []string{"Skip", "Skipf", "SkipNow", "Setenv", "Chdir", "Parallel"} {
		if _, exists := tPtrType.MethodByName(forbidden); exists {
			t.Fatalf("*T MUST omit %s", forbidden)
		}
	}

	// Verify *T does not implement stdlib testing.TB and T exposes zero struct fields.
	if tPtrType.Implements(reflect.TypeFor[testing.TB]()) {
		t.Fatalf("*T MUST NOT implement stdlib testing.TB")
	}
	tValType := reflect.TypeFor[T]()
	for i := range tValType.NumField() {
		if tValType.Field(i).IsExported() {
			t.Fatalf("T MUST NOT expose exported struct field %q", tValType.Field(i).Name)
		}
	}

	// Verify Stats and DriverStats exact exported field names, exact field types, and zero methods.
	statsType := reflect.TypeFor[Stats]()
	if statsType.NumMethod() != 0 || reflect.TypeFor[*Stats]().NumMethod() != 0 {
		t.Fatalf("Stats/*Stats MUST expose 0 methods, got %d/%d",
			statsType.NumMethod(), reflect.TypeFor[*Stats]().NumMethod())
	}
	wantStats := []struct {
		name string
		typ  reflect.Type
	}{
		{"Checks", reflect.TypeFor[int]()},
		{"Discards", reflect.TypeFor[int]()},
		{"Exhausted", reflect.TypeFor[bool]()},
		{"Seed", reflect.TypeFor[uint64]()},
		{"ShrinkTrials", reflect.TypeFor[int]()},
		{"Labels", reflect.TypeFor[map[string]int]()},
		{"Targets", reflect.TypeFor[map[string]float64]()},
		{"Driver", reflect.TypeFor[DriverStats]()},
	}
	if statsType.NumField() != len(wantStats) {
		t.Fatalf("Stats field count = %d, want %d", statsType.NumField(), len(wantStats))
	}
	for i, wf := range wantStats {
		sf := statsType.Field(i)
		if sf.Name != wf.name || sf.Type != wf.typ {
			t.Fatalf("Stats field #%d = (%q, %v), want (%q, %v)", i, sf.Name, sf.Type, wf.name, wf.typ)
		}
	}

	drvStatsType := reflect.TypeFor[DriverStats]()
	if drvStatsType.NumMethod() != 0 || reflect.TypeFor[*DriverStats]().NumMethod() != 0 {
		t.Fatalf("DriverStats/*DriverStats MUST expose 0 methods, got %d/%d",
			drvStatsType.NumMethod(), reflect.TypeFor[*DriverStats]().NumMethod())
	}
	wantDrvStats := []struct {
		name string
		typ  reflect.Type
	}{
		{"Executed", reflect.TypeFor[map[string]int]()},
		{"Ineligible", reflect.TypeFor[map[string]int]()},
		{"EarlyStops", reflect.TypeFor[int]()},
	}
	if drvStatsType.NumField() != len(wantDrvStats) {
		t.Fatalf("DriverStats field count = %d, want %d", drvStatsType.NumField(), len(wantDrvStats))
	}
	for i, wf := range wantDrvStats {
		df := drvStatsType.Field(i)
		if df.Name != wf.name || df.Type != wf.typ {
			t.Fatalf("DriverStats field #%d = (%q, %v), want (%q, %v)", i, df.Name, df.Type, wf.name, wf.typ)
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
	if got := formatFullFrameIdentity(runtime.Frame{}, false); got != "unknown:0" {
		t.Fatalf("formatFullFrameIdentity(empty, false) = %q, want unknown:0", got)
	}
	if got := helperFuncFromPCs(nil); got != "" {
		t.Fatalf("helperFuncFromPCs(nil) = %q, want \"\"", got)
	}
	atEmpty := &T{}
	atEmpty.recordHelperFromPCs(nil)
	if len(atEmpty.helpers) != 0 {
		t.Fatalf("recordHelperFromPCs(nil) recorded helper: %v", atEmpty.helpers)
	}

	// Verify isTypedNil across nil, all five nilable method-bearing kinds (nil and non-nil),
	// and non-nilable scalar or struct values carrying nil fields.
	var (
		nilChan  chan int
		nilFunc  func()
		nilMap   map[string]int
		nilPtr   *int
		nilSlice []int
	)
	for _, v := range []any{nilChan, nilFunc, nilMap, nilPtr, nilSlice} {
		if !isTypedNil(v) {
			t.Fatalf("isTypedNil(%T) = false, want true", v)
		}
	}
	liveInt := 7
	type structWithNils struct {
		ch chan int
		fn func()
		m  map[string]int
		p  *int
		s  []int
	}
	for _, v := range []any{
		nil,
		make(chan int),
		func() {},
		map[string]int{},
		&liveInt,
		[]int{},
		0,
		"ok",
		structWithNils{},
	} {
		if isTypedNil(v) {
			t.Fatalf("isTypedNil(%T) = true, want false", v)
		}
	}

	// Verify walkStackFramesFrom exact skip offset parity across < 64 fast path and >= 64 overflow path.
	var probeWalk func(depth, skip int) (firstFn string, sawRoot bool)
	probeWalk = func(depth, skip int) (firstFn string, sawRoot bool) {
		if depth > 0 {
			return probeWalk(depth-1, skip)
		}
		walkStackFramesFrom(skip, func(fr runtime.Frame) bool {
			if firstFn == "" {
				firstFn = fr.Function
			}
			if strings.HasSuffix(fr.Function, ".TestInternalHelperTotalityAndEdgeContracts") {
				sawRoot = true
			}
			return true
		})
		return firstFn, sawRoot
	}
	shallowFirst, shallowRoot := probeWalk(0, 2)
	deepFirst, deepRoot := probeWalk(80, 2)
	if shallowFirst == "" || shallowFirst != deepFirst || !shallowRoot || !deepRoot {
		t.Fatalf("walkStackFramesFrom(2) shallow=(%q,%v) deep=(%q,%v)", shallowFirst, shallowRoot, deepFirst, deepRoot)
	}
	shallowSkip3, _ := probeWalk(1, 3)
	deepSkip3, _ := probeWalk(80, 3)
	if shallowSkip3 != shallowFirst || deepSkip3 != shallowFirst {
		t.Fatalf("walkStackFramesFrom(3) shallow=%q deep=%q, want %q", shallowSkip3, deepSkip3, shallowFirst)
	}

	// Verify trialAnchorTower exact quad round-trip across trial and deferred anchors.
	const wantTrialAnchor = uint64(0xdeadbeefcafebabe)
	var gotTrialOrigin layerOrigin
	runWithTrialAnchor(wantTrialAnchor, func() {
		_, gotTrialOrigin = captureLayerOrigin("")
	})
	if gotTrialOrigin.ctorTrialAnchor != wantTrialAnchor {
		t.Fatalf("runWithTrialAnchor decoded 0x%x, want 0x%x", gotTrialOrigin.ctorTrialAnchor, wantTrialAnchor)
	}
	var gotZeroDef layerOrigin
	runWithDeferredAnchor(0, 0x1234, func() {
		_, gotZeroDef = captureLayerOrigin("")
	})
	if gotZeroDef.ctorTrialAnchor != 0 {
		t.Fatalf("runWithDeferredAnchor(0, ...) decoded 0x%x, want 0", gotZeroDef.ctorTrialAnchor)
	}
	const wantDefAnchor = uint64(0xfeedface12345678)
	var gotNoHashDef layerOrigin
	runWithDeferredAnchor(wantDefAnchor, 0, func() {
		_, gotNoHashDef = captureLayerOrigin("")
	})
	if gotNoHashDef.ctorTrialAnchor != wantDefAnchor || strings.Contains(gotNoHashDef.ctorTrialStack, "|def#0x") {
		t.Fatalf("runWithDeferredAnchor(anchor, 0) = %+v", gotNoHashDef)
	}
	var gotHashedDef layerOrigin
	runWithDeferredAnchor(wantDefAnchor, 0x9abcdef012345678, func() {
		_, gotHashedDef = captureLayerOrigin("")
	})
	if gotHashedDef.ctorTrialAnchor != wantDefAnchor || !strings.HasSuffix(gotHashedDef.ctorTrialStack, "|def#0x9abcdef012345678") {
		t.Fatalf("runWithDeferredAnchor(anchor, hash) = %+v", gotHashedDef)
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
	if fdEmpty.chooseChoice(nil, 0, 0, 16) != 0 ||
		fdEmpty.chooseChoice([]uint32{0, 5}, 1, 0, 16) != 1 ||
		fdEmpty.chooseChoice([]uint32{0, 2, 5}, 1, 0, 16) != 1 ||
		fdEmpty.chooseChoice([]uint32{0, 2, 5}, 1, 4, 4) != 1 {
		t.Fatalf("fuzzDecoder chooseChoice 0/1/empty/forced-depth edge failed")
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
	if atNoSw.getOrDrawSwarmMaskFor(new(byte), []uint32{1, 1}, false) != nil {
		t.Fatalf("getOrDrawSwarmMaskFor returned non-nil when swarmEnabled=false and forceSwarm=false")
	}
	atNilInst := &T{swarmEnabled: true, rng: rand.New(rand.NewPCG(1, 2))}
	if atNilInst.getOrDrawSwarmMaskFor(nil, []uint32{1, 1}, false) != nil {
		t.Fatalf("getOrDrawSwarmMaskFor returned non-nil when instID=nil")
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
	// Inactive (*T).Helper() is a safe no-op, trackTelemetry disables per-trial map allocations
	// on standalone/fuzz/shrink/flaky-replay trials, and rewindFilterTelemetry restores drawCalls
	// and truncates speculative capturedDraws.
	inactiveT := &T{}
	inactiveT.Helper()
	if len(inactiveT.helpers) != 0 {
		t.Fatalf("inactive (*T).Helper() mutated helpers: %v", inactiveT.helpers)
	}
	if (&T{standalone: true}).trackTelemetry() ||
		(&T{mode: modeMakeFuzz}).trackTelemetry() ||
		(&T{mode: modeAdaptiveReplay}).trackTelemetry() ||
		(&T{skipTelemetry: true}).trackTelemetry() ||
		!(&T{mode: modeAuto}).trackTelemetry() {
		t.Fatalf("trackTelemetry mode gating mismatch")
	}
	atRew := &T{
		drawCalls:     1,
		capturedDraws: []capturedDraw{{label: "keep", value: "1"}},
	}
	cpRew := atRew.saveFilterCheckpoint()
	atRew.drawCalls = 4
	atRew.capturedDraws = append(atRew.capturedDraws, capturedDraw{label: "speculative", value: "99"})
	atRew.rewindFilterTelemetry(cpRew)
	if atRew.drawCalls != 1 || len(atRew.capturedDraws) != 1 || atRew.capturedDraws[0].label != "keep" {
		t.Fatalf("rewindFilterTelemetry failed to restore drawCalls=%d captured=%+v",
			atRew.drawCalls, atRew.capturedDraws)
	}

	// Single-trial ASSAY_REPLAY failure rendering omits check-count/shrink summary
	// and rolls back speculative capturedDraws during prefix post-EOF Filter retries.
	var capPrefID ir.TargetID
	runPrefReplayProp := func(tb TB, env map[string]string) {
		Check(tb, func(at *T) {
			if env == nil {
				capPrefID = at.env.id.targetID
				return
			}
			_ = Bool().Draw(at, "head")
			attempt := 0
			_ = Custom(func(innerT *T) int {
				attempt++
				if attempt == 1 {
					_ = Range(1, 5).Draw(innerT, "speculative_leak")
					return -1
				}
				return 7
			}).Filter(func(v int) bool { return v > 0 }).Draw(at, "filtered")
			at.Fatalf("post-prefix-boom")
		}, WithChecks(1), mapEnv(env))
	}
	spyPrefID := newSpyTB(t, "TestPrefixReplayFilterCaptureAndNoShrinkSummary")
	runPrefReplayProp(spyPrefID, nil)
	prefTok := ir.EncodeToken(ir.Token{
		Target:   capPrefID,
		IsPrefix: true,
		Events: []ir.Event{
			ir.PushSpanEvent(ir.SpanDraw, "head"),
			ir.BoolEvent(true),
			ir.PopSpanEvent(),
		},
	})
	spyPrefFail := newSpyTB(t, "TestPrefixReplayFilterCaptureAndNoShrinkSummary")
	runPrefReplayProp(spyPrefFail, map[string]string{"ASSAY_REPLAY": prefTok})
	prefErr := spyPrefFail.requireFail(t, spyFailProperty, "post-prefix-boom", "draw head = true", "draw filtered = 7")
	if strings.Contains(prefErr, "shrunk in") || strings.Contains(prefErr, "failed on check #") {
		t.Fatalf("ASSAY_REPLAY failure unexpectedly included search/shrink summary:\n%s", prefErr)
	}
	if strings.Contains(prefErr, "speculative_leak") {
		t.Fatalf("ASSAY_REPLAY failure leaked rolled-back Filter draw capture:\n%s", prefErr)
	}

	// Driver shrink-candidate rejection when executed < minSteps unwinds immediately via Goexit
	// without executing post-Driver.Run statements in the trial body.
	postRunReachedOnUnderflow := false
	minStepOpA := Op("Init", func(m *int) { *m = 1 }, func(*T, *int) {}).Pre(func(m *int) bool { return *m == 0 })
	minStepOpB := Op("Work", func(m *int) { *m++ }, func(et *T, _ *int) {
		et.Errorf("nonfatal-work-bug")
	}).Pre(func(m *int) bool { return *m >= 1 })
	minStepDrv := NewDriver([]Operation[int, *int]{minStepOpA, minStepOpB}, WithSteps(2, 4))
	spyMinStepUnwind := newSpyTB(t, "TestMinStepsShrinkRejectImmediateGoexit")
	Check(spyMinStepUnwind, func(at *T) {
		m, s := 0, 0
		minStepDrv.Run(at, &m, &s)
		if m < 2 {
			postRunReachedOnUnderflow = true
		}
	}, WithChecks(20), WithSeed(7), WithEnv(nil))
	spyMinStepUnwind.requireFail(t, spyFailProperty, "nonfatal-work-bug")
	if postRunReachedOnUnderflow {
		t.Fatal("Driver.Run returned into post-Run trial body when shrink candidate executed < minSteps")
	}
	for seed := range uint64(64) {
		for _, weights := range [][]uint32{{0, 5, 0}, {0, 3, 4, 0}} {
			atSw := &T{
				swarmEnabled: true,
				rng:          rand.New(rand.NewPCG(seed+1, 99)),
			}
			inst := new(byte)
			m1 := atSw.getOrDrawSwarmMaskFor(inst, weights, false)
			m2 := atSw.getOrDrawSwarmMaskFor(inst, weights, false)
			if len(m1) != len(weights) || !slices.Equal(m1, m2) {
				t.Fatalf("seed=%d getOrDrawSwarmMaskFor cache/len mismatch: m1=%v m2=%v", seed, m1, m2)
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

type (
	customSigned16  int16
	customUnsigned8 uint8
	customFloat32   float32
	customFloat64   float64
)

func TestSealedGeneratorOptionSubtypingAndAllIntegerTypesContract(t *testing.T) {
	// 1. Closed 13x13 compile-time option subtyping adjacency matrix
	//    plus closed 30x13 concrete-option & static-signature verification.
	tRunOpt := reflect.TypeFor[Option]()
	tDrvOpt := reflect.TypeFor[DriverOption]()
	tSwarmOpt := reflect.TypeFor[SwarmOption]()
	tIntOpt := reflect.TypeFor[IntOption]()
	tFloatOpt := reflect.TypeFor[FloatOption]()
	tFloatRangeOpt := reflect.TypeFor[FloatRangeOption]()
	tBytesOpt := reflect.TypeFor[BytesOption]()
	tStringOpt := reflect.TypeFor[StringOption]()
	tDefOpt := reflect.TypeFor[DeferredOption]()
	tLenOpt := reflect.TypeFor[LenOption]()
	tRuneOpt := reflect.TypeFor[RuneOption]()
	tUnifOpt := reflect.TypeFor[UniformOption]()
	tSubOpt := reflect.TypeFor[SubnormalOption]()

	allOptionIfaces := []reflect.Type{
		tRunOpt, tDrvOpt, tSwarmOpt,
		tIntOpt, tFloatOpt, tFloatRangeOpt,
		tBytesOpt, tStringOpt, tDefOpt, tLenOpt, tRuneOpt,
		tUnifOpt, tSubOpt,
	}
	wantEmbeds := map[reflect.Type][]reflect.Type{
		tSwarmOpt: {tRunOpt, tDrvOpt},
		tLenOpt:   {tBytesOpt, tStringOpt, tDrvOpt},
		tRuneOpt:  {tStringOpt},
		tUnifOpt:  {tIntOpt, tFloatRangeOpt},
		tSubOpt:   {tFloatOpt, tFloatRangeOpt},
	}
	for _, sub := range allOptionIfaces {
		for _, sup := range allOptionIfaces {
			want := sub == sup || slices.Contains(wantEmbeds[sub], sup)
			if got := sub.Implements(sup); got != want {
				t.Fatalf("closed 13x13 matrix: %v.Implements(%v) = %v, want %v", sub, sup, got, want)
			}
		}
	}

	// Exercise sealed marker methods and DriverOption LenDist bridge directly.
	Uniform().sealUniformOption()
	WithSubnormal().sealSubnormalOption()
	var dCfg driverConfig
	UniformLen().applyDriverOption(&dCfg)
	if dCfg.lenDist != choicetree.LenUniform {
		t.Fatalf("UniformLen.applyDriverOption lenDist = %v, want LenUniform", dCfg.lenDist)
	}
	BoundaryLen().applyDriverOption(&dCfg)
	if dCfg.lenDist != choicetree.LenBoundary {
		t.Fatalf("BoundaryLen.applyDriverOption lenDist = %v, want LenBoundary", dCfg.lenDist)
	}
	SmallLen().applyDriverOption(&dCfg)
	if dCfg.lenDist != choicetree.LenSmall {
		t.Fatalf("SmallLen.applyDriverOption lenDist = %v, want LenSmall", dCfg.lenDist)
	}

	// Every concrete option value across all 31 option constructors must implement strictly
	// the exact supertype closure of its constructor's exported static return interface across
	// all 13 option interfaces (<==>).
	optionConstructors := []struct {
		name string
		fn   any
		val  any
		want reflect.Type
	}{
		{"ShrinkTo", ShrinkTo[int], ShrinkTo(0), tIntOpt},
		{"Uniform", Uniform, Uniform(), tUnifOpt},
		{"WithNaN", WithNaN, WithNaN(), tFloatOpt},
		{"WithInf", WithInf, WithInf(), tFloatOpt},
		{"WithSubnormal", WithSubnormal, WithSubnormal(), tSubOpt},
		{"WithMaxDepth", WithMaxDepth, WithMaxDepth(16), tDefOpt},
		{"SmallLen", SmallLen, SmallLen(), tLenOpt},
		{"BoundaryLen", BoundaryLen, BoundaryLen(), tLenOpt},
		{"UniformLen", UniformLen, UniformLen(), tLenOpt},
		{"ByteAlphabet", ByteAlphabet, ByteAlphabet([]byte("ab")), tBytesOpt},
		{"ByteRange", ByteRange, ByteRange('a', 'b'), tBytesOpt},
		{"UTF8", UTF8, UTF8(), tRuneOpt},
		{"ASCII", ASCII, ASCII(), tRuneOpt},
		{"AdversarialUTF8", AdversarialUTF8, AdversarialUTF8(), tRuneOpt},
		{"Alphabet", Alphabet, Alphabet("ab"), tRuneOpt},
		{"RuneRange", RuneRange, RuneRange('a', 'z'), tRuneOpt},
		{"RuneTable", RuneTable, RuneTable(unicode.ASCII_Hex_Digit), tRuneOpt},
		{"WithSwarm", WithSwarm, WithSwarm(), tSwarmOpt},
		{"WithSteps", WithSteps, WithSteps(1, 5), tDrvOpt},
		{"WithRequireOpsReached", WithRequireOpsReached, WithRequireOpsReached(), tDrvOpt},
		{"WithChecks", WithChecks, WithChecks(1), tRunOpt},
		{"WithSeed", WithSeed, WithSeed(1), tRunOpt},
		{"WithShrinkTrials", WithShrinkTrials, WithShrinkTrials(0), tRunOpt},
		{"WithMinChecks", WithMinChecks, WithMinChecks(1), tRunOpt},
		{"WithMaxChecks", WithMaxChecks, WithMaxChecks(10), tRunOpt},
		{"MustExhaust", MustExhaust, MustExhaust(1), tRunOpt},
		{"WithEagerRepro", WithEagerRepro, WithEagerRepro(), tRunOpt},
		{"WithEagerOutput", WithEagerOutput, WithEagerOutput(os.Stderr), tRunOpt},
		{"WithEnv", WithEnv, WithEnv(nil), tRunOpt},
		{"RequireReached", RequireReached, RequireReached("x"), tRunOpt},
		{"RequireCoverage", RequireCoverage, RequireCoverage("x", 10), tRunOpt},
	}
	for _, oc := range optionConstructors {
		ft := reflect.TypeOf(oc.fn)
		if ft.NumOut() != 1 || ft.Out(0) != oc.want {
			t.Fatalf("constructor %s static return type = %v, want exact exported %v", oc.name, ft.Out(0), oc.want)
		}
		vt := reflect.TypeOf(oc.val)
		for _, iface := range allOptionIfaces {
			want := oc.want.Implements(iface)
			if got := vt.Implements(iface); got != want {
				t.Fatalf("concrete %s (%v).Implements(%v) = %v, want %v (from static %v)",
					oc.name, vt, iface, got, want, oc.want)
			}
		}
	}

	// Verify exact variadic option parameter types across all 19 option-accepting constructors/entrypoints
	// using uncallable reflect.Type descriptors.
	optionConsumers := []struct {
		name string
		ft   reflect.Type
		want reflect.Type
	}{
		{"Check", reflect.TypeOf(Check), tRunOpt},
		{"AssertShrinks", reflect.TypeOf(AssertShrinks[int]), tRunOpt},
		{"NewDriver", reflect.TypeOf(NewDriver[int, int]), tDrvOpt},
		{"Int", reflect.TypeOf(Int[int]), tIntOpt},
		{"Range", reflect.TypeOf(Range[int]), tIntOpt},
		{"Float", reflect.TypeOf(Float[float64]), tFloatOpt},
		{"FloatRange", reflect.TypeOf(FloatRange[float64]), tFloatRangeOpt},
		{"Bytes", reflect.TypeOf(Bytes), tBytesOpt},
		{"String", reflect.TypeOf(String), tStringOpt},
		{"Rune", reflect.TypeOf(Rune), tRuneOpt},
		{"Deferred", reflect.TypeOf(Deferred[int]), tDefOpt},
		{"Recursive", reflect.TypeOf(Recursive[int]), tDefOpt},
		{"Slice", reflect.TypeOf(Slice[int]), tLenOpt},
		{"DepSlice", reflect.TypeOf(DepSlice[int]), tLenOpt},
		{"UniqueSlice", reflect.TypeOf(UniqueSlice[int]), tLenOpt},
		{"UniqueSliceBy", reflect.TypeOf(UniqueSliceBy[int, int]), tLenOpt},
		{"MapOf", reflect.TypeOf(MapOf[int, int]), tLenOpt},
		{"Subslice", reflect.TypeOf(Subslice[int]), tLenOpt},
		{"PermSlice", reflect.TypeOf(PermSlice[int]), tLenOpt},
	}
	for _, cons := range optionConsumers {
		if !cons.ft.IsVariadic() || cons.ft.NumIn() == 0 || cons.ft.In(cons.ft.NumIn()-1).Elem() != cons.want {
			t.Fatalf("consumer %s variadic option param = %v (variadic=%v), want ...%v",
				cons.name, cons.ft, cons.ft.IsVariadic(), cons.want)
		}
	}

	// 2. All 11 built-in Go Integer types + named ~ signed/unsigned/float derivatives execute and shrink cleanly
	//    across both 64-bit and 32-bit GOARCH=386!
	spyTypes := newSpyTB(t, "TestAll11IntegerAndFloatTypes")
	Check(spyTypes, func(at *T) {
		_ = Int[int]().Draw(at, "int")
		_ = Int[int8]().Draw(at, "int8")
		_ = Int[int16]().Draw(at, "int16")
		_ = Int[int32]().Draw(at, "int32")
		_ = Int[int64]().Draw(at, "int64")
		_ = Int[uint]().Draw(at, "uint")
		_ = Int[uint8]().Draw(at, "uint8")
		_ = Int[uint16]().Draw(at, "uint16")
		_ = Int[uint32]().Draw(at, "uint32")
		_ = Int[uint64]().Draw(at, "uint64")
		_ = Int[uintptr]().Draw(at, "uintptr")

		s16 := Range[customSigned16](-20, -5).Draw(at, "cs16")
		u8 := Range[customUnsigned8](10, 20, ShrinkTo(customUnsigned8(15))).Draw(at, "cu8")
		f32 := Float[customFloat32](WithSubnormal()).Draw(at, "cf32")
		f64 := FloatRange[customFloat64](-2.5, 2.5, WithSubnormal(), Uniform()).Draw(at, "cf64")
		if s16 < -20 || s16 > -5 || u8 < 10 || u8 > 20 || math.IsNaN(float64(f32)) || f64 < -2.5 || f64 > 2.5 {
			at.Fatalf("custom derivative bounds violated: s16=%d u8=%d f32=%v f64=%v", s16, u8, f32, f64)
		}
	}, WithChecks(25), WithSeed(88), WithEnv(nil))
	spyTypes.requirePass(t)

	// Negative-only signed Range(-20, -5) defaults shrink target to clamp(0, -20, -5) == -5,
	// and positive-only signed Range(5, 20) defaults shrink target to clamp(0, 5, 20) == 5!
	spyNegClamp := newSpyTB(t, "TestSignedDefaultClampTargetNeg")
	AssertShrinks(spyNegClamp,
		Range[customSigned16](-50, -5),
		func(v customSigned16) bool { return v <= -12 },
		func(v customSigned16) bool { return v == -12 },
		WithSeed(3), WithEnv(nil),
	)
	spyNegClamp.requirePass(t)

	spyPosClamp := newSpyTB(t, "TestSignedDefaultClampTargetPos")
	AssertShrinks(spyPosClamp,
		Range(5, 50),
		func(v int) bool { return v >= 12 },
		func(v int) bool { return v == 12 },
		WithSeed(3), WithEnv(nil),
	)
	spyPosClamp.requirePass(t)

	// Defensive cloning on OneOf and Weighted input slices after construction.
	arms := []*Gen[int]{Just(1), Just(2)}
	oo := OneOf(arms...)
	arms[0] = nil
	alts := []WeightedAlt[int]{Alt(1, Just(10)), Alt(1, Just(20))}
	wt := Weighted(alts...)
	alts[0] = WeightedAlt[int]{}
	spyClone := newSpyTB(t, "TestOneOfWeightedDefensiveClone")
	Check(spyClone, func(at *T) {
		if v := oo.Draw(at, "oo"); v != 1 && v != 2 {
			at.Fatalf("OneOf mutated: %d", v)
		}
		if v := wt.Draw(at, "wt"); v != 10 && v != 20 {
			at.Fatalf("Weighted mutated: %d", v)
		}
	}, MustExhaust(4), WithEnv(nil))
	spyClone.requirePass(t)

	// 1-arm OneOf(Deferred(...)) and Weighted(Alt(1, Deferred(...))) unwrap d.draw directly,
	// dropping the outer *Gen[V] reference, so Deferred's closure MUST retain its GenID anchor
	// across GC cycles via runtime.KeepAlive so SpanRecursive EventMeta.GenID() values never
	// collide via recycled tiny-allocator addresses.
	wrappedDefs := make([]*Gen[int], 64)
	for i := range wrappedDefs {
		val := i
		if i%2 == 0 {
			wrappedDefs[i] = OneOf(Deferred(func() *Gen[int] { return Just(val) }))
		} else {
			wrappedDefs[i] = Weighted(Alt(1, Deferred(func() *Gen[int] { return Just(val) })))
		}
		if i%8 == 7 {
			runtime.GC()
		}
	}
	runtime.GC()
	runtime.GC()

	seenGenIDs := make(map[uintptr]int, len(wrappedDefs))
	spyGenID := newSpyTB(t, "TestDeferredUnwrappedGenIDGCLiveness")
	Check(spyGenID, func(at *T) {
		for idx, g := range wrappedDefs {
			mark := at.tapeLen()
			if got := g.Draw(at, "d"); got != idx {
				at.Fatalf("wrapped Deferred #%d drew %d, want %d", idx, got, idx)
			}
			runtime.GC()
			// tape[mark] is SpanDraw and tape[mark+1] is SpanRecursive carrying RecursiveMeta(genID).
			gid := at.tape.MetaAt(mark + 1).GenID()
			if gid == 0 {
				at.Fatalf("wrapped Deferred #%d recorded zero GenID", idx)
			}
			if prev, dup := seenGenIDs[gid]; dup {
				at.Fatalf("wrapped Deferred #%d collided on recycled GenID 0x%x with #%d", idx, gid, prev)
			}
			seenGenIDs[gid] = idx
		}
	}, WithChecks(1), WithEnv(nil))
	spyGenID.requirePass(t)
	if len(seenGenIDs) != len(wrappedDefs) {
		t.Fatalf("recorded %d distinct Deferred GenIDs, want %d", len(seenGenIDs), len(wrappedDefs))
	}

	// Direct standalone skip-coin probability contract across exact 53-bit IEEE-754 onset
	// ((1<<53)+1 where float64(avail-1)/float64(avail) == 1.0), 1<<54, and MaxUint64 (valid on both
	// 32-bit and 64-bit targets), paired with 64-bit public Subslice MakeFuzz and ASSAY_REPLAY checks.
	if got := subsliceSkipProb(2, 1); got != 0.5 {
		t.Fatalf("subsliceSkipProb(2, 1) = %v, want 0.5", got)
	}
	if got := subsliceSkipProb(1<<53, 1); got <= 0 || got >= 1 || got != 1.0-0x1p-53 {
		t.Fatalf("subsliceSkipProb(1<<53, 1) = %.17g, want 1 - 2^-53", got)
	}
	for _, hugeAvail := range []uint64{(uint64(1) << 53) + 1, uint64(1) << 54, math.MaxUint64} {
		got := subsliceSkipProb(hugeAvail, 1)
		if got <= 0 || got >= 1 || got != math.Nextafter(1, 0) {
			t.Fatalf("subsliceSkipProb(%d, 1) = %.17g, want math.Nextafter(1, 0) in (0, 1)", hugeAvail, got)
		}
	}

	uv54 := uint64(1) << 54
	if uint64(math.MaxInt) > uv54 {
		hugeN := int(uv54)
		hugeZeroItems := make([]struct{}, hugeN)
		hugeSubGen := Subslice(hugeZeroItems, 1, 1)
		hugePSGen := PermSlice(hugeZeroItems, 2, 2)

		fuzzHugeSpy := newSpyTB(t, "TestSubsliceHugeMakeFuzzEmpty")
		runMakeFuzzTarget(fuzzHugeSpy, func(at *T) {
			if got := hugeSubGen.Draw(at, "huge_sub"); len(got) != 1 {
				at.Fatalf("MakeFuzz huge Subslice len=%d, want 1", len(got))
			}
		}, nil)
		fuzzHugeSpy.requirePass(t)

		var hugeCapID ir.TargetID
		runHugeProp := func(tb TB, env map[string]string) {
			Check(tb, func(at *T) {
				if env == nil {
					hugeCapID = at.env.id.targetID
					return
				}
				if got := hugeSubGen.Draw(at, "huge_sub"); len(got) != 1 {
					at.Fatalf("ASSAY_REPLAY huge Subslice len=%d, want 1", len(got))
				}
			}, WithChecks(1), mapEnv(env))
		}
		spyHugeID := newSpyTB(t, "TestSubsliceHuge54BitReplay")
		runHugeProp(spyHugeID, nil)
		hugeTok := ir.EncodeToken(ir.Token{
			Target: hugeCapID,
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanDraw, "huge_sub"),
				ir.PushSpanEvent(ir.SpanSubslice, ""),
				ir.BoolEvent(false),
				ir.PopSpanEvent(),
				ir.PopSpanEvent(),
			},
		})
		spyHugeRep := newSpyTB(t, "TestSubsliceHuge54BitReplay")
		runHugeProp(spyHugeRep, map[string]string{"ASSAY_REPLAY": hugeTok})
		spyHugeRep.requirePass(t)

		spyHugePSCheck := newSpyTB(t, "TestPermSliceHuge54BitCheck")
		stHugePS := Check(spyHugePSCheck, func(at *T) {
			if got := hugePSGen.Draw(at, "huge_ps"); len(got) != 2 {
				at.Fatalf("Check huge PermSlice len=%d, want 2", len(got))
			}
		}, WithChecks(3), WithSeed(42), WithEnv(nil))
		spyHugePSCheck.requirePass(t)
		if stHugePS.Checks != 3 {
			t.Fatalf("huge PermSlice Check count = %d, want 3", stHugePS.Checks)
		}

		for _, fuzzSeed := range [][]byte{nil, []byte("0123456789abcdef")} {
			fuzzHugePSSpy := newSpyTB(t, "TestPermSliceHugeMakeFuzz")
			runMakeFuzzTarget(fuzzHugePSSpy, func(at *T) {
				if got := hugePSGen.Draw(at, "huge_ps"); len(got) != 2 {
					at.Fatalf("MakeFuzz huge PermSlice len=%d, want 2", len(got))
				}
			}, fuzzSeed)
			fuzzHugePSSpy.requirePass(t)
		}

		var hugePSCapID ir.TargetID
		runHugePSProp := func(tb TB, env map[string]string) {
			Check(tb, func(at *T) {
				if env == nil {
					hugePSCapID = at.env.id.targetID
					return
				}
				if got := hugePSGen.Draw(at, "huge_ps"); len(got) != 2 {
					at.Fatalf("ASSAY_REPLAY huge PermSlice len=%d, want 2", len(got))
				}
			}, WithChecks(1), mapEnv(env))
		}
		spyHugePSID := newSpyTB(t, "TestPermSliceHuge54BitReplay")
		runHugePSProp(spyHugePSID, nil)
		hugePSTok := ir.EncodeToken(ir.Token{
			Target: hugePSCapID,
			Events: []ir.Event{
				ir.PushSpanEvent(ir.SpanDraw, "huge_ps"),
				ir.PushSpanEvent(ir.SpanPermSlice, ""),
				ir.IntEvent(0),
				ir.IntEvent(int64(uv54) - 2),
				ir.PopSpanEvent(),
				ir.PopSpanEvent(),
			},
		})
		spyHugePSRep := newSpyTB(t, "TestPermSliceHuge54BitReplay")
		runHugePSProp(spyHugePSRep, map[string]string{"ASSAY_REPLAY": hugePSTok})
		spyHugePSRep.requirePass(t)
	}

	// Large-pool PermSlice O(k) per-draw scaling contract across 32-bit and 64-bit targets.
	largePool := make([]string, 100_000)
	for i := range largePool {
		largePool[i] = strconv.Itoa(i)
	}
	largePS := PermSlice(largePool, 1, 4)
	largePool[0] = "mutated-after-init"

	spyLargePS := newSpyTB(t, "TestPermSliceLargePoolScaling")
	stLargePS := Check(spyLargePS, func(at *T) {
		got := largePS.Draw(at, "large_ps")
		if len(got) < 1 || len(got) > 4 {
			at.Fatalf("PermSlice(100k, 1, 4) len=%d, want in [1, 4]", len(got))
		}
		for i, s := range got {
			idx, err := strconv.Atoi(s)
			if err != nil || idx < 0 || idx >= len(largePool) || strconv.Itoa(idx) != s {
				at.Fatalf("PermSlice(100k, 1, 4) element[%d]=%q outside pool domain", i, s)
			}
			for j := range i {
				if got[j] == s {
					at.Fatalf("PermSlice(100k, 1, 4) duplicate element %q in %v", s, got)
				}
			}
		}
	}, WithChecks(200), WithSeed(77), WithEnv(nil))
	spyLargePS.requirePass(t)
	if stLargePS.Checks != 200 {
		t.Fatalf("PermSlice(100k, 1, 4) Checks = %d, want 200", stLargePS.Checks)
	}
}

func TestTestedPackageImportPathAndReproCommandContracts(t *testing.T) {
	if got := currentTestedPkgArg(); got != assayModulePath {
		t.Fatalf("currentTestedPkgArg() in root test binary = %q, want %q", got, assayModulePath)
	}
	if got := formatTestedPkgArg(&debug.BuildInfo{Path: "example.com/pkg.test"}, false); got != "" {
		t.Fatalf("formatTestedPkgArg(ok=false) = %q, want empty", got)
	}
	if got := formatTestedPkgArg(nil, true); got != "" {
		t.Fatalf("formatTestedPkgArg(nil, true) = %q, want empty", got)
	}

	cases := []struct {
		biPath string
		want   string
	}{
		// Missing .test suffix or empty stripped package path.
		{"", ""},
		{".test", ""},
		{"example.com/pkg", ""},
		{"example.com/pkg.tes", ""},
		{"example.com/pkg.test.bin", ""},
		{"example.com/pkg_test", ""},

		// Reserved Go toolchain pseudo-packages vs valid subpath/prefix peers.
		{"command-line-arguments.test", ""},
		{"all.test", ""},
		{"std.test", ""},
		{"cmd.test", ""},
		{"tool.test", ""},
		{"work.test", ""},
		{"cmd/gofmt.test", "cmd/gofmt"},
		{"stdlib/pkg.test", "stdlib/pkg"},
		{"allpkg.test", "allpkg"},
		{"tooling/x.test", "tooling/x"},
		{"worker/x.test", "worker/x"},

		// Unrooted filesystem "_/" prefix vs valid underscore segments.
		{"_/home/user/pkg.test", ""},
		{"_/pkg.test", ""},
		{"_pkg/sub.test", "_pkg/sub"},
		{"a/_/b.test", "a/_/b"},

		// "..." wildcard vs valid double-dot substrings inside segment names.
		{"....test", ""},
		{"a/.../b.test", ""},
		{"foo...bar.test", ""},
		{"...foo.test", ""},
		{"foo....test", ""},
		{"foo..bar/baz.test", "foo..bar/baz"},

		// Leading '-' CLI flag ambiguity vs valid '-' after index 0 or in child segments.
		{"-flag.test", ""},
		{"-run=Foo.test", ""},
		{"a/-b/c-d.test", "a/-b/c-d"},

		// Empty, ".", and ".." path segments at start, middle, end, and single-segment positions.
		{"/lead.test", ""},
		{"trail/.test", ""},
		{"a//b.test", ""},
		{"/.test", ""},
		{"..test", ""},
		{"...test", ""},
		{"./b.test", ""},
		{"../b.test", ""},
		{"a/./b.test", ""},
		{"a/../b.test", ""},
		{"a/..test", ""},
		{"a/...test", ""},
		{".hidden/..prefix/a..b.test", ".hidden/..prefix/a..b"},

		// ASCII boundary exclusions around A..Z, a..z, 0..9, '.', '_', '~', '+', '-' plus Unicode and shell metacharacters.
		{"a b.test", ""},
		{"a;b.test", ""},
		{"a'b.test", ""},
		{"a\"b.test", ""},
		{"a$b.test", ""},
		{"a@b.test", ""},
		{"a[b.test", ""},
		{"a`b.test", ""},
		{"a{b.test", ""},
		{"a*b.test", ""},
		{"a,b.test", ""},
		{"a:b.test", ""},
		{"a\\b.test", ""},
		{"a\nb.test", ""},
		{"a\x00b.test", ""},
		{"α/b.test", ""},

		// Full legal ASCII alphabet [A-Za-z0-9._~+-], tilde quoting, and external _test package paths.
		{"AZaz09._~+-/sub_1+2-3.4~5.test", "AZaz09._~+-/sub_1+2-3.4~5"},
		{"~team/pkg.test", "'~team/pkg'"},
		{"~.test", "'~'"},
		{"~AZaz09._~+-/pkg.test", "'~AZaz09._~+-/pkg'"},
		{"example.com/~team/pkg.test", "example.com/~team/pkg"},
		{"example.com/foo_test.test", "example.com/foo_test"},
		{"example.com/test.test", "example.com/test"},
		{"foo.test/pkg.test", "foo.test/pkg"},
		{"github.com/greatliontech/assay.test", "github.com/greatliontech/assay"},
		{"github.com/greatliontech/assay/law.test", "github.com/greatliontech/assay/law"},
	}
	for _, tc := range cases {
		got := formatTestedPkgArg(&debug.BuildInfo{Path: tc.biPath}, true)
		if got != tc.want {
			t.Fatalf("formatTestedPkgArg(%q, true) = %q, want %q", tc.biPath, got, tc.want)
		}
	}

	// Verify formatReproCommand across (randomSeeded) x (testedPkgArg) x (testName).
	reproCases := []struct {
		randomSeeded bool
		seed         uint64
		pkgArg       string
		testName     string
		want         string
	}{
		{
			false, 0, "example.com/pkg", "TestFoo/Sub.1",
			`ASSAY_REPLAY="assay1:tok" go test example.com/pkg -run '^TestFoo$/^Sub\.1$'`,
		},
		{
			false, 0, "'~team/pkg'", "TestFoo/Sub.1",
			`ASSAY_REPLAY="assay1:tok" go test '~team/pkg' -run '^TestFoo$/^Sub\.1$'`,
		},
		{
			false, 0, "example.com/pkg", "",
			`ASSAY_REPLAY="assay1:tok" go test example.com/pkg`,
		},
		{
			false, 0, "", "TestFoo/Sub.1",
			`ASSAY_REPLAY="assay1:tok" go test -run '^TestFoo$/^Sub\.1$'`,
		},
		{
			false, 0, "", "",
			`ASSAY_REPLAY="assay1:tok" go test`,
		},
		{
			true, 42, "example.com/pkg", "TestFoo/Sub.1",
			`ASSAY_SEED=42 ASSAY_REPLAY="assay1:tok" go test example.com/pkg -run '^TestFoo$/^Sub\.1$'`,
		},
		{
			true, 42, "example.com/pkg", "",
			`ASSAY_SEED=42 ASSAY_REPLAY="assay1:tok" go test example.com/pkg`,
		},
		{
			true, 42, "", "",
			`ASSAY_SEED=42 ASSAY_REPLAY="assay1:tok" go test`,
		},
	}
	for i, rc := range reproCases {
		if got := formatReproCommandString("assay1:tok", rc.pkgArg, rc.testName, rc.seed, rc.randomSeeded); got != rc.want {
			t.Fatalf("reproCase #%d: got %q, want %q", i, got, rc.want)
		}
	}
}

func exportedMethodNames(rt reflect.Type) []string {
	var names []string
	for i := 0; i < rt.NumMethod(); i++ {
		m := rt.Method(i)
		if m.IsExported() {
			names = append(names, m.Name)
		}
	}
	return names
}

func TestDriverAPISurfaceImmutabilityZeroValuesAndOptionPrecedence(t *testing.T) {
	// 1. Exact exported method sets on Call (no Exec!), Step, Plan, *UnitOp, *InputOp, and *Driver.
	if got := exportedMethodNames(reflect.TypeFor[Call[int, int]]()); !slices.Equal(got, []string{"GoString", "Name", "String"}) {
		t.Fatalf("Call exported methods = %v, want [GoString Name String]", got)
	}
	if got := exportedMethodNames(reflect.TypeFor[*Call[int, int]]()); !slices.Equal(got, []string{"GoString", "Name", "String"}) {
		t.Fatalf("*Call exported methods = %v, want [GoString Name String]", got)
	}
	if got := exportedMethodNames(reflect.TypeFor[Step[int, int]]()); !slices.Equal(got, []string{"Exec", "GoString", "Name", "String"}) {
		t.Fatalf("Step exported methods = %v, want [Exec GoString Name String]", got)
	}
	if got := exportedMethodNames(reflect.TypeFor[Plan[int, int]]()); !slices.Equal(got, []string{"CheckInit", "GoString", "Run", "Steps", "String"}) {
		t.Fatalf("Plan exported methods = %v, want [CheckInit GoString Run Steps String]", got)
	}
	if got := exportedMethodNames(reflect.TypeFor[*UnitOp[int, int]]()); !slices.Equal(got, []string{"Call", "Pre", "Weight"}) {
		t.Fatalf("*UnitOp exported methods = %v, want [Call Pre Weight]", got)
	}
	if got := exportedMethodNames(reflect.TypeFor[*InputOp[int, int, string]]()); !slices.Equal(got, []string{"Call", "Format", "Pre", "Weight"}) {
		t.Fatalf("*InputOp exported methods = %v, want [Call Format Pre Weight]", got)
	}
	if got := exportedMethodNames(reflect.TypeFor[*Driver[int, int]]()); !slices.Equal(got, []string{"GenPlan", "Property", "Replay", "Run"}) {
		t.Fatalf("*Driver exported methods = %v, want [GenPlan Property Replay Run]", got)
	}

	// 2. Zero-value Call, Step, and Plan formatting and execution safety.
	var zeroCall Call[int, *int]
	if zeroCall.Name() != "" || zeroCall.String() != "Call{}" || zeroCall.GoString() != "assay.Call{}" {
		t.Fatalf("zero Call formatting = (%q, %q, %q)", zeroCall.Name(), zeroCall.String(), zeroCall.GoString())
	}
	var zeroStep Step[int, *int]
	if zeroStep.Name() != "" || zeroStep.String() != "Step{}" || zeroStep.GoString() != "assay.Step{}" {
		t.Fatalf("zero Step formatting = (%q, %q, %q)", zeroStep.Name(), zeroStep.String(), zeroStep.GoString())
	}
	var zeroPlan Plan[int, *int]
	if zeroPlan.String() != "Plan[]" || zeroPlan.GoString() != "Plan[]" || len(zeroPlan.Steps()) != 0 || zeroPlan.Steps() == nil {
		t.Fatalf("zero Plan formatting/Steps = (%q, %q, %#v)", zeroPlan.String(), zeroPlan.GoString(), zeroPlan.Steps())
	}
	spyZeroPlan := newSpyTB(t, "TestZeroValuePlanRun")
	sutZero := 42
	zeroPlan.CheckInit(spyZeroPlan, &sutZero)
	zeroPlan.Run(spyZeroPlan, &sutZero)
	spyZeroPlan.requirePass(t)
	if sutZero != 42 {
		t.Fatalf("zero Plan mutated sut: %d", sutZero)
	}

	// 3. Copy-on-modify immutability of UnitOp (.Weight, .Pre, .Pre(nil)) and InputOp (.Weight, .Pre, .Pre(nil), .Format, .Format(nil)).
	uBase := Op("Tick", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ })
	uBlocked := uBase.Pre(func(*int) bool { return false })
	uCleared := uBlocked.Pre(nil)
	uZeroW := uBase.Weight(0)
	if uBase.opWeight() != 1 || uZeroW.opWeight() != 0 || uBase.opPre() != nil || uBlocked.opPre() == nil || uCleared.opPre() != nil {
		t.Fatalf("UnitOp copy-on-modify mutated receiver or failed Pre(nil) clear")
	}
	if uBase.Call().Name() != "Tick" || uBase.Call().String() != "Tick()" || uBase.Call().GoString() != "Tick.Call()" {
		t.Fatalf("UnitOp.Call formatting = (%q, %q, %q)", uBase.Call().Name(), uBase.Call().String(), uBase.Call().GoString())
	}

	iBase := OpIn("Echo", func(*int) *Gen[string] { return Just("hi") }, func(*int, string) {}, func(*T, *int, string) {})
	iBlocked := iBase.Pre(func(*int) bool { return false })
	iCleared := iBlocked.Pre(nil)
	iWeighted := iBase.Weight(9)
	iCustomFmt := iBase.Format(func(s string) string { return "<" + s + ">" })
	iRestoredFmt := iCustomFmt.Format(nil)

	if iBase.opWeight() != 1 || iWeighted.opWeight() != 9 || iBase.opPre() != nil || iBlocked.opPre() == nil || iCleared.opPre() != nil {
		t.Fatalf("InputOp copy-on-modify mutated receiver or failed Pre(nil) clear")
	}
	if got := iBase.Call("hi"); got.Name() != "Echo" || got.String() != "Echo(hi)" || got.GoString() != `Echo.Call("hi")` {
		t.Fatalf("default InputOp.Call formatting = (%q, %q, %q)", got.Name(), got.String(), got.GoString())
	}
	if got := iCustomFmt.Call("hi"); got.String() != "Echo(<hi>)" || got.GoString() != `Echo.Call("hi")` {
		t.Fatalf("custom Format InputOp.Call = (%q, %q)", got.String(), got.GoString())
	}
	if got := iRestoredFmt.Call("hi"); got.String() != "Echo(hi)" || got.GoString() != `Echo.Call("hi")` {
		t.Fatalf("Format(nil) failed to restore default formatting: (%q, %q)", got.String(), got.GoString())
	}

	// Verify exact Plan & Step String() vs GoString() formatting via public GenPlan with default (%v vs %#v) vs custom Format.
	step0Tick := Op("Tick", func(m *int) { *m++ }, func(*T, *int) {}).Pre(func(m *int) bool { return *m == 0 })
	step1Echo := OpIn("Echo", func(*int) *Gen[string] { return Just("hi") }, func(m *int, _ string) { *m++ }, func(*T, *int, string) {}).
		Pre(func(m *int) bool { return *m == 1 })
	step2EchoFmt := OpIn("EchoFmt", func(*int) *Gen[string] { return Just("hi") }, func(m *int, _ string) { *m++ }, func(*T, *int, string) {}).
		Pre(func(m *int) bool { return *m == 2 }).
		Format(func(s string) string { return "<" + s + ">" })
	planFmtDrv := NewDriver([]Operation[int, *int]{step0Tick, step1Echo, step2EchoFmt}, WithSteps(3, 3))
	var detPlan Plan[int, *int]
	spyPlanFmt := newSpyTB(t, "TestPlanStringAndGoStringFormatting")
	Check(spyPlanFmt, func(at *T) {
		detPlan = planFmtDrv.GenPlan(func() int { return 0 }).Draw(at, "pf")
	}, WithChecks(1), WithEnv(nil))
	spyPlanFmt.requirePass(t)
	if got := detPlan.String(); got != "Plan[Tick(), Echo(hi), EchoFmt(<hi>)]" {
		t.Fatalf("Plan.String() = %q, want %q", got, "Plan[Tick(), Echo(hi), EchoFmt(<hi>)]")
	}
	if got := detPlan.GoString(); got != `Plan[Tick(), Echo("hi"), EchoFmt(<hi>)]` {
		t.Fatalf("Plan.GoString() = %q, want %q", got, `Plan[Tick(), Echo("hi"), EchoFmt(<hi>)]`)
	}
	planSteps := detPlan.Steps()
	if planSteps[1].String() != "Echo(hi)" || planSteps[1].GoString() != `Echo("hi")` ||
		planSteps[2].String() != "EchoFmt(<hi>)" || planSteps[2].GoString() != "EchoFmt(<hi>)" {
		t.Fatalf("Step String/GoString mismatch: s1=(%q,%q) s2=(%q,%q)",
			planSteps[1].String(), planSteps[1].GoString(), planSteps[2].String(), planSteps[2].GoString())
	}

	initFailDrv := WithInvariant(NewDriver([]Operation[int, *int]{uBase}), func(m *int) int { return *m }, func(et *T, _ *int, _ int) {
		et.Fatalf("init-boom")
	})
	spyInitOnFail := newSpyTB(t, "TestDriverRunInitFailureOnFailureSnippet")
	Check(spyInitOnFail, func(at *T) {
		m, s := 0, 0
		initFailDrv.Run(at, &m, &s)
	}, WithChecks(1), WithShrinkTrials(0), WithEnv(nil))
	spyInitOnFail.requireFail(t, spyFailProperty, "drv.Replay(t, &m, s)")

	// 4. Defensive ops slice cloning in NewDriver and branching WithInvariant immutability.
	callerOps := []Operation[int, *int]{uBase, iCleared}
	d0 := NewDriver(callerOps, WithSteps(1, 3))
	callerOps[0] = nil // mutating caller slice after NewDriver MUST NOT affect d0!

	var invOrder []string
	d1 := WithInvariant(d0, func(m *int) int { return *m }, func(_ *T, _ *int, v int) {
		invOrder = append(invOrder, fmt.Sprintf("d1:%d", v))
	})
	d2 := WithInvariant(d0, func(m *int) int { return *m }, func(_ *T, _ *int, v int) {
		invOrder = append(invOrder, fmt.Sprintf("d2:%d", v))
	})
	d1b := WithInvariant(d1, func(m *int) int { return *m }, func(_ *T, _ *int, v int) {
		invOrder = append(invOrder, fmt.Sprintf("d1b:%d", v))
	})

	spyBranch := newSpyTB(t, "TestDriverWithInvariantBranchImmutability")
	m, s := 0, 0
	d0.Replay(spyBranch, &m, &s, uBase.Call())
	if len(invOrder) != 0 {
		t.Fatalf("WithInvariant mutated base d0: %v", invOrder)
	}
	m, s = 0, 0
	d1b.Replay(spyBranch, &m, &s, uBase.Call())
	if !slices.Equal(invOrder, []string{"d1:0", "d1b:0", "d1:1", "d1b:1"}) {
		t.Fatalf("d1b invariant registration order = %v, want [d1:0 d1b:0 d1:1 d1b:1]", invOrder)
	}
	invOrder = nil
	m, s = 0, 0
	d2.Replay(spyBranch, &m, &s, uBase.Call())
	if !slices.Equal(invOrder, []string{"d2:0", "d2:1"}) {
		t.Fatalf("branching WithInvariant aliased backing slice: d2 order = %v, want [d2:0 d2:1]", invOrder)
	}
	// Exercise > 4 invariants stack-buffer crossover in snapshotInvariantsInto on Replay/Run.
	d5 := d1b
	for extra := 3; extra <= 5; extra++ {
		idx := extra
		d5 = WithInvariant(d5, func(m *int) int { return *m }, func(_ *T, _ *int, v int) {
			invOrder = append(invOrder, fmt.Sprintf("extra%d:%d", idx, v))
		})
	}
	invOrder = nil
	m, s = 0, 0
	d5.Replay(spyBranch, &m, &s, uBase.Call())
	if len(invOrder) != 10 {
		t.Fatalf("5-invariant Replay ran %d checks, want 10", len(invOrder))
	}
	spyBranch.requirePass(t)

	// 5. NewDriver option defaults (1..30, SmallLen) and left-to-right last-wins / idempotent precedence.
	defaultDrv := NewDriver([]Operation[int, *int]{uBase})
	if defaultDrv.cfg.minSteps != 1 || defaultDrv.cfg.maxSteps != 30 || defaultDrv.cfg.lenDist != choicetree.LenSmall || defaultDrv.cfg.swarm {
		t.Fatalf("NewDriver defaults = %+v, want {1 30 LenSmall false}", defaultDrv.cfg)
	}
	overrideDrv := NewDriver(
		[]Operation[int, *int]{uBase},
		WithSteps(2, 50),
		BoundaryLen(),
		WithSwarm(),
		WithSteps(0, 100),
		UniformLen(),
		WithSwarm(),
	)
	if overrideDrv.cfg.minSteps != 0 || overrideDrv.cfg.maxSteps != 100 || overrideDrv.cfg.lenDist != choicetree.LenUniform || !overrideDrv.cfg.swarm {
		t.Fatalf("NewDriver option override = %+v, want {0 100 LenUniform true}", overrideDrv.cfg)
	}
	totalSteps := 0
	spyUnifSteps := newSpyTB(t, "TestDriverUniformLenEmpiricalStepCount")
	Check(spyUnifSteps, func(at *T) {
		m, s := 0, 0
		overrideDrv.Run(at, &m, &s)
		totalSteps += s
	}, WithChecks(80), WithSeed(515), WithEnv(nil))
	spyUnifSteps.requirePass(t)
	if avg := totalSteps / 80; avg < 30 || avg > 70 {
		t.Fatalf("NewDriver UniformLen() average steps = %d across [0, 100], want ~50", avg)
	}
}

const (
	assayModulePath = "github.com/greatliontech/assay"
	lawPkgPath      = assayModulePath + "/law"
	irPkgPath       = assayModulePath + "/internal/ir"
	ctPkgPath       = assayModulePath + "/internal/choicetree"
	shrinkPkgPath   = assayModulePath + "/internal/shrink"
)

type parsedPkgSnapshot struct {
	importPath  string
	relDir      string
	prodPkgName string
	prodFiles   map[string]*ast.File
	testFiles   map[string]*ast.File
	xtestFiles  map[string]*ast.File
}

type moduleCorpusSnapshot struct {
	fset         *token.FileSet
	goModText    string
	hasGoSum     bool
	hasVendor    bool
	nestedGoMods []string
	license      string
	readmeText   string
	specDocs     map[string]string
	pkgs         map[string]*parsedPkgSnapshot
}

type mapFallbackImporter struct {
	pkgs map[string]*types.Package
	std  types.Importer
}

func (m *mapFallbackImporter) Import(path string) (*types.Package, error) {
	if pkg, ok := m.pkgs[path]; ok {
		return pkg, nil
	}
	return m.std.Import(path)
}

func loadRealModuleCorpus(t *testing.T, rootDir string) *moduleCorpusSnapshot {
	t.Helper()
	goModBytes, err := os.ReadFile(filepath.Join(rootDir, "go.mod"))
	if err != nil {
		t.Fatalf("read go.mod: %v", err)
	}
	licBytes, err := os.ReadFile(filepath.Join(rootDir, "LICENSE"))
	if err != nil {
		t.Fatalf("read LICENSE: %v", err)
	}
	readmeBytes, err := os.ReadFile(filepath.Join(rootDir, "README.md"))
	if err != nil {
		t.Fatalf("read README.md: %v", err)
	}
	specsDir := filepath.Join(rootDir, "docs", "specs")
	specEntries, err := os.ReadDir(specsDir)
	if err != nil {
		t.Fatalf("read docs/specs: %v", err)
	}
	specDocs := make(map[string]string)
	for _, se := range specEntries {
		if se.IsDir() || !strings.HasSuffix(se.Name(), ".md") {
			continue
		}
		sb, serr := os.ReadFile(filepath.Join(specsDir, se.Name()))
		if serr != nil {
			t.Fatalf("read docs/specs/%s: %v", se.Name(), serr)
		}
		specDocs[se.Name()] = string(sb)
	}
	_, goSumErr := os.Stat(filepath.Join(rootDir, "go.sum"))
	_, vendorErr := os.Stat(filepath.Join(rootDir, "vendor"))

	fset := token.NewFileSet()
	pkgs := make(map[string]*parsedPkgSnapshot)
	var nestedGoMods []string

	err = filepath.WalkDir(rootDir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if !d.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(rootDir, path)
		if err != nil {
			return err
		}
		if rel != "." {
			base := d.Name()
			if strings.HasPrefix(base, ".") || strings.HasPrefix(base, "_") || base == "testdata" || base == "vendor" {
				return filepath.SkipDir
			}
			if _, subModErr := os.Stat(filepath.Join(path, "go.mod")); subModErr == nil {
				nestedGoMods = append(nestedGoMods, filepath.ToSlash(rel))
				return filepath.SkipDir
			}
		}

		entries, err := os.ReadDir(path)
		if err != nil {
			return err
		}
		var goNames []string
		for _, e := range entries {
			if !e.IsDir() && strings.HasSuffix(e.Name(), ".go") {
				goNames = append(goNames, e.Name())
			}
		}
		if len(goNames) == 0 {
			return nil
		}
		slices.Sort(goNames)

		impPath := assayModulePath
		if rel != "." {
			impPath = assayModulePath + "/" + filepath.ToSlash(rel)
		}
		snap := &parsedPkgSnapshot{
			importPath: impPath,
			relDir:     filepath.ToSlash(rel),
			prodFiles:  make(map[string]*ast.File),
			testFiles:  make(map[string]*ast.File),
			xtestFiles: make(map[string]*ast.File),
		}

		var parsedTest []struct {
			name string
			file *ast.File
		}
		for _, name := range goNames {
			af, err := parser.ParseFile(fset, filepath.Join(path, name), nil, parser.ParseComments)
			if err != nil {
				return fmt.Errorf("parse %s/%s: %w", rel, name, err)
			}
			if !strings.HasSuffix(name, "_test.go") {
				if snap.prodPkgName == "" {
					snap.prodPkgName = af.Name.Name
				}
				snap.prodFiles[name] = af
			} else {
				parsedTest = append(parsedTest, struct {
					name string
					file *ast.File
				}{name: name, file: af})
			}
		}
		for _, pt := range parsedTest {
			if pt.file.Name.Name == snap.prodPkgName+"_test" {
				snap.xtestFiles[pt.name] = pt.file
			} else {
				snap.testFiles[pt.name] = pt.file
			}
		}
		pkgs[impPath] = snap
		return nil
	})
	if err != nil {
		t.Fatalf("walk module corpus: %v", err)
	}
	slices.Sort(nestedGoMods)
	return &moduleCorpusSnapshot{
		fset:         fset,
		goModText:    string(goModBytes),
		hasGoSum:     goSumErr == nil,
		hasVendor:    vendorErr == nil,
		nestedGoMods: nestedGoMods,
		license:      string(licBytes),
		readmeText:   string(readmeBytes),
		specDocs:     specDocs,
		pkgs:         pkgs,
	}
}

func extractASTImports(files map[string]*ast.File) ([]string, error) {
	seen := make(map[string]struct{})
	for fn, af := range files {
		for _, imp := range af.Imports {
			unq, uerr := strconv.Unquote(imp.Path.Value)
			if uerr != nil {
				return nil, fmt.Errorf("malformed import literal %s in %s: %w", imp.Path.Value, fn, uerr)
			}
			seen[unq] = struct{}{}
		}
	}
	out := make([]string, 0, len(seen))
	for k := range seen {
		out = append(out, k)
	}
	slices.Sort(out)
	return out, nil
}

func cloneModuleCorpus(src *moduleCorpusSnapshot) *moduleCorpusSnapshot {
	cp := &moduleCorpusSnapshot{
		fset:         src.fset,
		goModText:    src.goModText,
		hasGoSum:     src.hasGoSum,
		hasVendor:    src.hasVendor,
		nestedGoMods: slices.Clone(src.nestedGoMods),
		license:      src.license,
		readmeText:   src.readmeText,
		specDocs:     maps.Clone(src.specDocs),
		pkgs:         make(map[string]*parsedPkgSnapshot, len(src.pkgs)),
	}
	for k, p := range src.pkgs {
		pcp := &parsedPkgSnapshot{
			importPath:  p.importPath,
			relDir:      p.relDir,
			prodPkgName: p.prodPkgName,
			prodFiles:   make(map[string]*ast.File, len(p.prodFiles)),
			testFiles:   make(map[string]*ast.File, len(p.testFiles)),
			xtestFiles:  make(map[string]*ast.File, len(p.xtestFiles)),
		}
		for fn, af := range p.prodFiles {
			pcp.prodFiles[fn] = af
		}
		for fn, af := range p.testFiles {
			pcp.testFiles[fn] = af
		}
		for fn, af := range p.xtestFiles {
			pcp.xtestFiles[fn] = af
		}
		cp.pkgs[k] = pcp
	}
	return cp
}

func orderedASTSlice(files map[string]*ast.File) []*ast.File {
	names := make([]string, 0, len(files))
	for n := range files {
		names = append(names, n)
	}
	slices.Sort(names)
	out := make([]*ast.File, 0, len(names))
	for _, n := range names {
		out = append(out, files[n])
	}
	return out
}

func typeContainsUnexported(t types.Type, seen map[types.Type]bool) (string, bool) {
	if t == nil || seen[t] {
		return "", false
	}
	seen[t] = true
	switch tt := t.(type) {
	case *types.Basic:
		return "", false
	case *types.TypeParam:
		if c := tt.Constraint(); c != nil {
			return typeContainsUnexported(c, seen)
		}
		return "", false
	case *types.Union:
		for i := 0; i < tt.Len(); i++ {
			if bad, ok := typeContainsUnexported(tt.Term(i).Type(), seen); ok {
				return bad, true
			}
		}
		return "", false
	case *types.Alias:
		if obj := tt.Obj(); obj != nil && obj.Pkg() != nil && !obj.Exported() {
			return obj.Pkg().Path() + "." + obj.Name(), true
		}
		if targs := tt.TypeArgs(); targs != nil {
			for i := 0; i < targs.Len(); i++ {
				if bad, ok := typeContainsUnexported(targs.At(i), seen); ok {
					return bad, true
				}
			}
		}
		return typeContainsUnexported(types.Unalias(tt), seen)
	case *types.Named:
		if obj := tt.Obj(); obj != nil && obj.Pkg() != nil && !obj.Exported() {
			return obj.Pkg().Path() + "." + obj.Name(), true
		}
		if targs := tt.TypeArgs(); targs != nil {
			for i := 0; i < targs.Len(); i++ {
				if bad, ok := typeContainsUnexported(targs.At(i), seen); ok {
					return bad, true
				}
			}
		}
		return "", false
	case *types.Pointer:
		return typeContainsUnexported(tt.Elem(), seen)
	case *types.Slice:
		return typeContainsUnexported(tt.Elem(), seen)
	case *types.Array:
		return typeContainsUnexported(tt.Elem(), seen)
	case *types.Chan:
		return typeContainsUnexported(tt.Elem(), seen)
	case *types.Map:
		if bad, ok := typeContainsUnexported(tt.Key(), seen); ok {
			return bad, true
		}
		return typeContainsUnexported(tt.Elem(), seen)
	case *types.Struct:
		for i := 0; i < tt.NumFields(); i++ {
			f := tt.Field(i)
			if !f.Exported() {
				return "anonymous struct unexported field " + f.Name(), true
			}
			if bad, ok := typeContainsUnexported(f.Type(), seen); ok {
				return bad, true
			}
		}
		return "", false
	case *types.Interface:
		for i := 0; i < tt.NumMethods(); i++ {
			m := tt.Method(i)
			if !m.Exported() {
				return "anonymous interface unexported method " + m.Name(), true
			}
			if bad, ok := typeContainsUnexported(m.Type(), seen); ok {
				return bad, true
			}
		}
		for i := 0; i < tt.NumEmbeddeds(); i++ {
			if bad, ok := typeContainsUnexported(tt.EmbeddedType(i), seen); ok {
				return bad, true
			}
		}
		return "", false
	case *types.Signature:
		if tparams := tt.TypeParams(); tparams != nil {
			for i := 0; i < tparams.Len(); i++ {
				if bad, ok := typeContainsUnexported(tparams.At(i), seen); ok {
					return bad, true
				}
			}
		}
		for i := 0; i < tt.Params().Len(); i++ {
			if bad, ok := typeContainsUnexported(tt.Params().At(i).Type(), seen); ok {
				return bad, true
			}
		}
		for i := 0; i < tt.Results().Len(); i++ {
			if bad, ok := typeContainsUnexported(tt.Results().At(i).Type(), seen); ok {
				return bad, true
			}
		}
		return "", false
	default:
		return "", false
	}
}

func typeReferencesTypeParam(t types.Type, target *types.TypeParam, seen map[types.Type]bool) bool {
	if t == nil || seen[t] {
		return false
	}
	seen[t] = true
	switch tt := t.(type) {
	case *types.TypeParam:
		if tt == target {
			return true
		}
		return typeReferencesTypeParam(tt.Constraint(), target, seen)
	case *types.Union:
		for i := 0; i < tt.Len(); i++ {
			if typeReferencesTypeParam(tt.Term(i).Type(), target, seen) {
				return true
			}
		}
		return false
	case *types.Alias:
		if targs := tt.TypeArgs(); targs != nil {
			for i := 0; i < targs.Len(); i++ {
				if typeReferencesTypeParam(targs.At(i), target, seen) {
					return true
				}
			}
		}
		return typeReferencesTypeParam(types.Unalias(tt), target, seen)
	case *types.Named:
		if targs := tt.TypeArgs(); targs != nil {
			for i := 0; i < targs.Len(); i++ {
				if typeReferencesTypeParam(targs.At(i), target, seen) {
					return true
				}
			}
		}
		return false
	case *types.Pointer:
		return typeReferencesTypeParam(tt.Elem(), target, seen)
	case *types.Slice:
		return typeReferencesTypeParam(tt.Elem(), target, seen)
	case *types.Array:
		return typeReferencesTypeParam(tt.Elem(), target, seen)
	case *types.Chan:
		return typeReferencesTypeParam(tt.Elem(), target, seen)
	case *types.Map:
		return typeReferencesTypeParam(tt.Key(), target, seen) || typeReferencesTypeParam(tt.Elem(), target, seen)
	case *types.Struct:
		for i := 0; i < tt.NumFields(); i++ {
			if typeReferencesTypeParam(tt.Field(i).Type(), target, seen) {
				return true
			}
		}
		return false
	case *types.Interface:
		for i := 0; i < tt.NumMethods(); i++ {
			if typeReferencesTypeParam(tt.Method(i).Type(), target, seen) {
				return true
			}
		}
		for i := 0; i < tt.NumEmbeddeds(); i++ {
			if typeReferencesTypeParam(tt.EmbeddedType(i), target, seen) {
				return true
			}
		}
		return false
	case *types.Signature:
		for i := 0; i < tt.Params().Len(); i++ {
			if typeReferencesTypeParam(tt.Params().At(i).Type(), target, seen) {
				return true
			}
		}
		for i := 0; i < tt.Results().Len(); i++ {
			if typeReferencesTypeParam(tt.Results().At(i).Type(), target, seen) {
				return true
			}
		}
		return false
	default:
		return false
	}
}

func normalizeGraphObj(obj types.Object) types.Object {
	switch o := obj.(type) {
	case *types.Func:
		return o.Origin()
	case *types.Var:
		return o.Origin()
	default:
		return obj
	}
}

func unwrapCalledExpr(e ast.Expr) ast.Expr {
	for e != nil {
		switch x := e.(type) {
		case *ast.ParenExpr:
			e = x.X
		case *ast.IndexExpr:
			e = x.X
		case *ast.IndexListExpr:
			e = x.X
		default:
			return e
		}
	}
	return nil
}

func resolveExprIdent(e ast.Expr) *ast.Ident {
	switch x := unwrapCalledExpr(e).(type) {
	case *ast.Ident:
		return x
	case *ast.SelectorExpr:
		return x.Sel
	default:
		return nil
	}
}

func exportedMethodSetNames(t types.Type) []string {
	mset := types.NewMethodSet(t)
	var names []string
	for i := 0; i < mset.Len(); i++ {
		if m := mset.At(i).Obj(); m.Exported() {
			names = append(names, m.Name())
		}
	}
	slices.Sort(names)
	return names
}

func checkExactStructFields(typeName string, st *types.Struct, want []struct {
	name string
	typ  types.Type
}) error {
	if st.NumFields() != len(want) {
		return fmt.Errorf("%s field count = %d, want exact %d", typeName, st.NumFields(), len(want))
	}
	for i, wf := range want {
		f := st.Field(i)
		if !f.Exported() || f.Name() != wf.name || !types.Identical(f.Type(), wf.typ) {
			return fmt.Errorf("%s field #%d = (%s %v), want (%s %v)",
				typeName, i, f.Name(), f.Type(), wf.name, wf.typ)
		}
	}
	return nil
}

func auditAssayAndLawStaticSurfaces(stdImp types.Importer, checkedProd map[string]*types.Package) error {
	assayScope := checkedProd[assayModulePath].Scope()
	lawScope := checkedProd[lawPkgPath].Scope()

	stdTestingPkg, err := stdImp.Import("testing")
	if err != nil {
		return fmt.Errorf("import stdlib testing: %w", err)
	}
	stdTestingTBIface := stdTestingPkg.Scope().Lookup("TB").Type().Underlying().(*types.Interface)

	// 1. Exact package-level exported symbol sets and zero unexported return types
	//    across every exported function and method.
	wantAssayExports := []string{
		"ASCII", "AdversarialUTF8", "Alphabet", "Alt", "AssertShrinks",
		"Bool", "BoundaryLen", "ByteAlphabet", "ByteRange", "Bytes", "BytesOption",
		"Call", "Chance", "Check", "Custom",
		"Deferred", "DeferredOption", "DepSlice", "Driver", "DriverOption", "DriverStats",
		"Float", "FloatOption", "FloatRange", "FloatRangeOption", "FormatValue", "Frac", "Fraction",
		"Gen",
		"InputOp", "Int", "IntOption", "Integer",
		"Just",
		"LenOption",
		"MakeFuzz", "Map", "MapOf", "MustExhaust",
		"NewDriver",
		"OneOf", "Op", "OpIn", "OpInOut", "OpOut", "Operation", "Option",
		"Perm", "PermSlice", "Plan",
		"Range", "Recursive", "RequireCoverage", "RequireReached", "Rune", "RuneOption", "RuneRange", "RuneTable",
		"Sample", "ShrinkTo", "Slice", "SmallLen", "Stats", "Step", "String", "StringOption", "SubnormalOption", "Subslice", "SwarmOption",
		"T", "TB",
		"UTF8", "Uniform", "UniformLen", "UniformOption", "UniqueSlice", "UniqueSliceBy", "UnitOp",
		"Weighted", "WeightedAlt", "WithChecks", "WithEagerOutput", "WithEagerRepro", "WithEnv",
		"WithInf", "WithInvariant", "WithMaxChecks", "WithMaxDepth", "WithMinChecks", "WithNaN", "WithRequireOpsReached", "WithSeed", "WithShrinkTrials",
		"WithSteps", "WithSubnormal", "WithSwarm",
	}
	slices.Sort(wantAssayExports)

	wantLawExports := []string{
		"Associative", "Bijection", "BijectionCanonical", "BijectionRoundTrip", "BytesEqual", "Canonical", "Codec", "Commutative",
		"DecodeNoPanic", "Diff", "Differential", "DifferentialErr", "Equal", "Equaler",
		"ErrClass", "ErrDiff", "ErrIs", "ErrPresence", "ErrTarget", "Fault",
		"Idempotent", "JoinSemilattice", "MapDiff", "MapsEqual", "OrderPreserving", "PrefixCodec", "PrefixFree",
		"Pure", "Pure2", "PureErr", "PureFault",
		"RoundTrip", "SingleFault", "SliceDiff", "SlicesEqual", "TotalOrder", "TrailingGarbageRefused",
		"TruncatedRefused",
	}
	slices.Sort(wantLawExports)

	for _, pubSpec := range []struct {
		pkgPath string
		want    []string
	}{
		{assayModulePath, wantAssayExports},
		{lawPkgPath, wantLawExports},
	} {
		scope := checkedProd[pubSpec.pkgPath].Scope()
		var gotExports []string
		for _, name := range scope.Names() {
			obj := scope.Lookup(name)
			if !obj.Exported() {
				continue
			}
			gotExports = append(gotExports, name)
			switch tobj := obj.(type) {
			case *types.Func:
				sig := tobj.Type().(*types.Signature)
				for i := 0; i < sig.Results().Len(); i++ {
					if bad, ok := typeContainsUnexported(sig.Results().At(i).Type(), make(map[types.Type]bool)); ok {
						return fmt.Errorf("REQ-arch-packages: exported func %s.%s returns unexported type %s",
							pubSpec.pkgPath, name, bad)
					}
				}
			case *types.TypeName:
				var checkTypes []types.Type
				if _, isIface := tobj.Type().Underlying().(*types.Interface); isIface {
					checkTypes = []types.Type{tobj.Type()}
				} else {
					checkTypes = []types.Type{tobj.Type(), types.NewPointer(tobj.Type())}
				}
				for _, msetType := range checkTypes {
					mset := types.NewMethodSet(msetType)
					for i := 0; i < mset.Len(); i++ {
						mobj := mset.At(i).Obj()
						if !mobj.Exported() {
							continue
						}
						sig := mobj.Type().(*types.Signature)
						for r := 0; r < sig.Results().Len(); r++ {
							if bad, ok := typeContainsUnexported(sig.Results().At(r).Type(), make(map[types.Type]bool)); ok {
								return fmt.Errorf("REQ-arch-packages: exported method %s.%s.%s returns unexported type %s",
									pubSpec.pkgPath, name, mobj.Name(), bad)
							}
						}
					}
				}
			}
		}
		slices.Sort(gotExports)
		if !slices.Equal(gotExports, pubSpec.want) {
			return fmt.Errorf("REQ-arch-scope/REQ-arch-packages: %s exported symbols = %v, want exact %v",
				pubSpec.pkgPath, gotExports, pubSpec.want)
		}
	}

	// 2. Closed struct-field & exported method-set closure across every exported named type in assay and assay/law.
	for _, opaqueName := range []string{"T", "Gen", "Driver", "UnitOp", "InputOp", "Plan", "Step", "Call", "WeightedAlt"} {
		st, ok := assayScope.Lookup(opaqueName).Type().Underlying().(*types.Struct)
		if !ok {
			return fmt.Errorf("REQ-arch-scope: assay.%s must be an opaque struct", opaqueName)
		}
		for i := 0; i < st.NumFields(); i++ {
			if st.Field(i).Exported() {
				return fmt.Errorf("REQ-arch-scope: opaque type assay.%s exposes exported struct field %q",
					opaqueName, st.Field(i).Name())
			}
		}
	}

	strIntMap := types.NewMap(types.Typ[types.String], types.Typ[types.Int])
	strF64Map := types.NewMap(types.Typ[types.String], types.Typ[types.Float64])
	drvStatsNamed := assayScope.Lookup("DriverStats").Type()
	if err := checkExactStructFields("REQ-state-ops: DriverStats", drvStatsNamed.Underlying().(*types.Struct), []struct {
		name string
		typ  types.Type
	}{
		{"Executed", strIntMap},
		{"Ineligible", strIntMap},
		{"EarlyStops", types.Typ[types.Int]},
	}); err != nil {
		return err
	}
	if err := checkExactStructFields("REQ-run-tb-surface: Stats", assayScope.Lookup("Stats").Type().Underlying().(*types.Struct), []struct {
		name string
		typ  types.Type
	}{
		{"Checks", types.Typ[types.Int]},
		{"Discards", types.Typ[types.Int]},
		{"Exhausted", types.Typ[types.Bool]},
		{"Seed", types.Typ[types.Uint64]},
		{"ShrinkTrials", types.Typ[types.Int]},
		{"Labels", strIntMap},
		{"Targets", strF64Map},
		{"Driver", drvStatsNamed},
	}); err != nil {
		return err
	}

	byteSliceTyp := types.NewSlice(types.Typ[types.Byte])
	errTyp := types.Universe.Lookup("error").Type()
	codecNamed := lawScope.Lookup("Codec").Type().(*types.Named)
	codecV := codecNamed.TypeParams().At(0)
	if err := checkExactStructFields("REQ-law-codecs: law.Codec", codecNamed.Underlying().(*types.Struct), []struct {
		name string
		typ  types.Type
	}{
		{"Encode", types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", codecV)), types.NewTuple(types.NewVar(0, nil, "", byteSliceTyp), types.NewVar(0, nil, "", errTyp)), false)},
		{"Decode", types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", byteSliceTyp)), types.NewTuple(types.NewVar(0, nil, "", codecV), types.NewVar(0, nil, "", errTyp)), false)},
	}); err != nil {
		return err
	}
	pcodecNamed := lawScope.Lookup("PrefixCodec").Type().(*types.Named)
	pcodecV := pcodecNamed.TypeParams().At(0)
	if err := checkExactStructFields("law.PrefixCodec", pcodecNamed.Underlying().(*types.Struct), []struct {
		name string
		typ  types.Type
	}{
		{"Encode", types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", pcodecV)), types.NewTuple(types.NewVar(0, nil, "", byteSliceTyp), types.NewVar(0, nil, "", errTyp)), false)},
		{"DecodePrefix", types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", byteSliceTyp)), types.NewTuple(types.NewVar(0, nil, "", pcodecV), types.NewVar(0, nil, "", types.Typ[types.Int]), types.NewVar(0, nil, "", errTyp)), false)},
	}); err != nil {
		return err
	}
	bijNamed := lawScope.Lookup("Bijection").Type().(*types.Named)
	if bijNamed.TypeParams().Len() != 2 {
		return fmt.Errorf("law.Bijection type params = %d, want 2", bijNamed.TypeParams().Len())
	}
	bijA, bijB := bijNamed.TypeParams().At(0), bijNamed.TypeParams().At(1)
	if err := checkExactStructFields("law.Bijection", bijNamed.Underlying().(*types.Struct), []struct {
		name string
		typ  types.Type
	}{
		{"Forward", types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", bijA)), types.NewTuple(types.NewVar(0, nil, "", bijB), types.NewVar(0, nil, "", errTyp)), false)},
		{"Reverse", types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", bijB)), types.NewTuple(types.NewVar(0, nil, "", bijA), types.NewVar(0, nil, "", errTyp)), false)},
	}); err != nil {
		return err
	}
	diffNamed := lawScope.Lookup("Diff").Type().(*types.Named)
	wantErrDiff, err := types.Instantiate(nil, diffNamed, []types.Type{errTyp}, false)
	if err != nil {
		return fmt.Errorf("instantiate law.Diff[error]: %w", err)
	}
	errDiffTN, ok := lawScope.Lookup("ErrDiff").(*types.TypeName)
	if !ok || !errDiffTN.IsAlias() || !types.Identical(errDiffTN.Type(), wantErrDiff) {
		return fmt.Errorf("REQ-law-diffs: law.ErrDiff must be type alias = Diff[error], got alias=%v type=%v",
			ok && errDiffTN.IsAlias(), lawScope.Lookup("ErrDiff").Type())
	}
	if al, isAl := errDiffTN.Type().(*types.Alias); isAl && al.TypeParams() != nil {
		return fmt.Errorf("REQ-law-diffs: law.ErrDiff alias must be non-generic, got %d type params", al.TypeParams().Len())
	}

	assayTPtr := types.NewPointer(assayScope.Lookup("T").Type())
	faultNamed := lawScope.Lookup("Fault").Type().(*types.Named)
	if faultNamed.TypeParams().Len() != 2 {
		return fmt.Errorf("REQ-law-faults: law.Fault type params = %d, want 2", faultNamed.TypeParams().Len())
	}
	faultV, faultR := faultNamed.TypeParams().At(0), faultNamed.TypeParams().At(1)
	if err := checkExactStructFields("REQ-law-faults: law.Fault", faultNamed.Underlying().(*types.Struct), []struct {
		name string
		typ  types.Type
	}{
		{"Name", types.Typ[types.String]},
		{"Pre", types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", faultV)), types.NewTuple(types.NewVar(0, nil, "", types.Typ[types.Bool])), false)},
		{"Apply", types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", assayTPtr), types.NewVar(0, nil, "", faultV)), types.NewTuple(types.NewVar(0, nil, "", faultV)), false)},
		{"Want", faultR},
		{"Post", types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", faultV), types.NewVar(0, nil, "", faultV), types.NewVar(0, nil, "", faultR)), types.NewTuple(types.NewVar(0, nil, "", types.Typ[types.String])), false)},
	}); err != nil {
		return err
	}

	wantTBMethods := []string{
		"Cleanup", "Context", "Error", "Errorf", "Fail", "FailNow", "Failed",
		"Fatal", "Fatalf", "Helper", "Log", "Logf", "Name", "Output", "TempDir",
	}
	wantTMethods := []string{
		"Classify", "Cleanup", "Context", "Discard", "Error", "Errorf", "Event",
		"Fail", "FailNow", "Failed", "Fatal", "Fatalf", "FlushRepro", "HasReached", "Helper",
		"Log", "Logf", "Name", "OnFailure", "Output", "RequireReached", "Target", "TempDir",
		"Verdict", "WithoutDraws",
	}
	type methodClosureWant struct {
		valMethods []string
		ptrMethods []string
	}
	wantAssayTypeMethods := map[string]methodClosureWant{
		"TB":               {valMethods: wantTBMethods},
		"Integer":          {},
		"Option":           {},
		"DriverOption":     {},
		"SwarmOption":      {},
		"IntOption":        {},
		"FloatOption":      {},
		"FloatRangeOption": {},
		"BytesOption":      {},
		"StringOption":     {},
		"DeferredOption":   {},
		"LenOption":        {},
		"RuneOption":       {},
		"UniformOption":    {},
		"SubnormalOption":  {},
		"Operation":        {},
		"T":                {ptrMethods: wantTMethods},
		"Stats":            {},
		"DriverStats":      {},
		"WeightedAlt":      {},
		"Fraction":         {valMethods: []string{"Index"}, ptrMethods: []string{"Index"}},
		"Gen":              {ptrMethods: []string{"Draw", "Filter"}},
		"Driver":           {ptrMethods: []string{"GenPlan", "Property", "Replay", "Run"}},
		"UnitOp":           {ptrMethods: []string{"Call", "Pre", "Weight"}},
		"InputOp":          {ptrMethods: []string{"Call", "Format", "Pre", "Weight"}},
		"Call":             {valMethods: []string{"GoString", "Name", "String"}, ptrMethods: []string{"GoString", "Name", "String"}},
		"Step":             {valMethods: []string{"Exec", "GoString", "Name", "String"}, ptrMethods: []string{"Exec", "GoString", "Name", "String"}},
		"Plan":             {valMethods: []string{"CheckInit", "GoString", "Run", "Steps", "String"}, ptrMethods: []string{"CheckInit", "GoString", "Run", "Steps", "String"}},
	}
	wantLawTypeMethods := map[string]methodClosureWant{
		"Bijection":   {valMethods: []string{"Inverse"}, ptrMethods: []string{"Inverse"}},
		"Codec":       {},
		"Diff":        {},
		"ErrDiff":     {},
		"Fault":       {valMethods: []string{"Check", "When"}, ptrMethods: []string{"Check", "When"}},
		"PrefixCodec": {},
	}
	for _, mSpec := range []struct {
		pkgName string
		scope   *types.Scope
		want    map[string]methodClosureWant
	}{
		{"assay", assayScope, wantAssayTypeMethods},
		{"law", lawScope, wantLawTypeMethods},
	} {
		for _, name := range mSpec.scope.Names() {
			tn, ok := mSpec.scope.Lookup(name).(*types.TypeName)
			if !ok || !tn.Exported() {
				continue
			}
			wm, ok := mSpec.want[name]
			if !ok {
				return fmt.Errorf("REQ-arch-scope: unaccounted exported type %s.%s", mSpec.pkgName, name)
			}
			if gotVal := exportedMethodSetNames(tn.Type()); !slices.Equal(gotVal, wm.valMethods) {
				return fmt.Errorf("REQ-arch-scope: %s.%s exported methods = %v, want %v", mSpec.pkgName, name, gotVal, wm.valMethods)
			}
			if _, isIface := tn.Type().Underlying().(*types.Interface); !isIface {
				if gotPtr := exportedMethodSetNames(types.NewPointer(tn.Type())); !slices.Equal(gotPtr, wm.ptrMethods) {
					return fmt.Errorf("REQ-arch-scope: *%s.%s exported methods = %v, want %v", mSpec.pkgName, name, gotPtr, wm.ptrMethods)
				}
			}
		}
	}

	// Verify Integer constraint covers exact 11 ~int* / ~uint* / ~uintptr basic kinds.
	intConstraint := assayScope.Lookup("Integer").Type().Underlying().(*types.Interface)
	if intConstraint.NumEmbeddeds() != 1 {
		return fmt.Errorf("REQ-gen-bool-int-frac: Integer embedded union count = %d, want 1", intConstraint.NumEmbeddeds())
	}
	intUnion, ok := intConstraint.EmbeddedType(0).(*types.Union)
	if !ok || intUnion.Len() != 11 {
		return fmt.Errorf("REQ-gen-bool-int-frac: Integer union term count = %v, want 11", intConstraint.EmbeddedType(0))
	}
	var gotIntTerms []string
	for i := 0; i < intUnion.Len(); i++ {
		term := intUnion.Term(i)
		if !term.Tilde() {
			return fmt.Errorf("REQ-gen-bool-int-frac: Integer union term %v missing ~ tilde", term)
		}
		gotIntTerms = append(gotIntTerms, term.Type().String())
	}
	slices.Sort(gotIntTerms)
	wantIntTerms := []string{"int", "int16", "int32", "int64", "int8", "uint", "uint16", "uint32", "uint64", "uint8", "uintptr"}
	if !slices.Equal(gotIntTerms, wantIntTerms) {
		return fmt.Errorf("REQ-gen-bool-int-frac: Integer union terms = %v, want %v", gotIntTerms, wantIntTerms)
	}

	// 3. TB, *T, and testing.TB exclusion proofs.
	tbNamed := assayScope.Lookup("TB").Type()
	tbIface := tbNamed.Underlying().(*types.Interface)
	tNamed := assayScope.Lookup("T").Type()
	tPtr := types.NewPointer(tNamed)
	for _, implName := range []string{"T", "B", "F"} {
		stdPtr := types.NewPointer(stdTestingPkg.Scope().Lookup(implName).Type())
		if !types.Implements(stdPtr, tbIface) {
			return fmt.Errorf("REQ-run-tb-surface: *testing.%s does not implement assay.TB", implName)
		}
	}
	if !types.Implements(tPtr, tbIface) {
		return fmt.Errorf("REQ-run-tb-surface: *assay.T does not implement assay.TB")
	}
	if types.Implements(tPtr, stdTestingTBIface) {
		return fmt.Errorf("REQ-run-tb-surface: *assay.T must not implement stdlib testing.TB")
	}
	tStruct := tNamed.Underlying().(*types.Struct)
	for i := 0; i < tStruct.NumFields(); i++ {
		f := tStruct.Field(i)
		if f.Embedded() {
			ft := f.Type()
			if types.Implements(ft, stdTestingTBIface) || types.Implements(types.NewPointer(ft), stdTestingTBIface) {
				return fmt.Errorf("REQ-run-tb-surface: *assay.T must not embed testing.TB (found %v)", ft)
			}
		}
	}

	// Verify exact signatures of the 10 property-specific methods on *assay.T.
	strToVoid := types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", types.Typ[types.String])), nil, false)
	strToBool := types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", types.Typ[types.String])), types.NewTuple(types.NewVar(0, nil, "", types.Typ[types.Bool])), false)
	strVariadicToVoid := types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", types.NewSlice(types.Typ[types.String]))), nil, true)
	fnVoidToStr := types.NewSignatureType(nil, nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", types.Typ[types.String])), false)
	fnTPtrToVoid := types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", tPtr)), nil, false)
	wantTSpecificSigs := map[string]*types.Signature{
		"Verdict":        strToVoid,
		"Discard":        strToVoid,
		"Event":          strToVoid,
		"HasReached":     strToBool,
		"RequireReached": strVariadicToVoid,
		"WithoutDraws":   types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", fnTPtrToVoid)), nil, false),
		"Classify":       types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", types.Typ[types.String]), types.NewVar(0, nil, "", types.Typ[types.Bool])), nil, false),
		"Target":         types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", types.Typ[types.String]), types.NewVar(0, nil, "", types.Typ[types.Float64])), nil, false),
		"OnFailure":      types.NewSignatureType(nil, nil, nil, types.NewTuple(types.NewVar(0, nil, "", fnVoidToStr)), nil, false),
		"FlushRepro":     types.NewSignatureType(nil, nil, nil, nil, nil, false),
	}
	tMSet := types.NewMethodSet(tPtr)
	for mName, wantSig := range wantTSpecificSigs {
		sel := tMSet.Lookup(checkedProd[assayModulePath], mName)
		if sel == nil {
			return fmt.Errorf("REQ-run-tb-surface: *T missing method %s", mName)
		}
		gotSig := sel.Type().(*types.Signature)
		gotStripped := types.NewSignatureType(nil, nil, nil, gotSig.Params(), gotSig.Results(), gotSig.Variadic())
		if !types.Identical(gotStripped, wantSig) {
			return fmt.Errorf("REQ-run-tb-surface: (*T).%s signature = %v, want %v", mName, gotStripped, wantSig)
		}
	}

	// 4. Complete 13-interface sealed option subtyping matrix, closed 31 option constructors,
	//    and closed 19 variadic option consumers.
	optIfaceNames := []string{
		"Option", "DriverOption", "SwarmOption",
		"IntOption", "FloatOption", "FloatRangeOption",
		"BytesOption", "StringOption", "DeferredOption", "LenOption", "RuneOption",
		"UniformOption", "SubnormalOption",
	}
	optNamed := make(map[string]types.Type, len(optIfaceNames))
	optIfaces := make(map[string]*types.Interface, len(optIfaceNames))
	isOptType := make(map[types.Type]string, len(optIfaceNames))

	for _, ifName := range append(slices.Clone(optIfaceNames), "Operation") {
		nt := assayScope.Lookup(ifName).Type()
		ifc, ok := nt.Underlying().(*types.Interface)
		if !ok {
			return fmt.Errorf("REQ-gen-options-sealing: %s is not an interface", ifName)
		}
		hasUnexportedSeal := false
		for i := 0; i < ifc.NumMethods(); i++ {
			m := ifc.Method(i)
			if !m.Exported() && m.Pkg() != nil && m.Pkg().Path() == assayModulePath {
				hasUnexportedSeal = true
				break
			}
		}
		if !hasUnexportedSeal {
			return fmt.Errorf("REQ-gen-options-sealing: interface %s is not compile-time sealed", ifName)
		}
		if ifName != "Operation" {
			optNamed[ifName] = nt
			optIfaces[ifName] = ifc
			isOptType[nt] = ifName
		}
	}

	wantOptEmbeds := map[string][]string{
		"SwarmOption":     {"Option", "DriverOption"},
		"LenOption":       {"BytesOption", "StringOption", "DriverOption"},
		"RuneOption":      {"StringOption"},
		"UniformOption":   {"IntOption", "FloatRangeOption"},
		"SubnormalOption": {"FloatOption", "FloatRangeOption"},
	}
	for _, sub := range optIfaceNames {
		for _, sup := range optIfaceNames {
			want := sub == sup || slices.Contains(wantOptEmbeds[sub], sup)
			if got := types.Implements(optNamed[sub], optIfaces[sup]); got != want {
				return fmt.Errorf("REQ-gen-options-sealing: %s implements %s = %v, want %v", sub, sup, got, want)
			}
		}
	}

	wantOptionConstructors := map[string]string{
		"WithChecks":            "Option",
		"WithSeed":              "Option",
		"WithShrinkTrials":      "Option",
		"WithMinChecks":         "Option",
		"WithMaxChecks":         "Option",
		"MustExhaust":           "Option",
		"WithEagerRepro":        "Option",
		"WithEagerOutput":       "Option",
		"WithEnv":               "Option",
		"RequireReached":        "Option",
		"RequireCoverage":       "Option",
		"WithSwarm":             "SwarmOption",
		"WithSteps":             "DriverOption",
		"WithRequireOpsReached": "DriverOption",
		"ShrinkTo":              "IntOption",
		"WithNaN":               "FloatOption",
		"WithInf":               "FloatOption",
		"WithMaxDepth":          "DeferredOption",
		"ByteAlphabet":          "BytesOption",
		"ByteRange":             "BytesOption",
		"SmallLen":              "LenOption",
		"BoundaryLen":           "LenOption",
		"UniformLen":            "LenOption",
		"UTF8":                  "RuneOption",
		"ASCII":                 "RuneOption",
		"AdversarialUTF8":       "RuneOption",
		"Alphabet":              "RuneOption",
		"RuneRange":             "RuneOption",
		"RuneTable":             "RuneOption",
		"Uniform":               "UniformOption",
		"WithSubnormal":         "SubnormalOption",
	}
	wantOptionConsumers := map[string]string{
		"Check":         "Option",
		"AssertShrinks": "Option",
		"NewDriver":     "DriverOption",
		"Int":           "IntOption",
		"Range":         "IntOption",
		"Float":         "FloatOption",
		"FloatRange":    "FloatRangeOption",
		"Bytes":         "BytesOption",
		"String":        "StringOption",
		"Rune":          "RuneOption",
		"Deferred":      "DeferredOption",
		"Recursive":     "DeferredOption",
		"Slice":         "LenOption",
		"DepSlice":      "LenOption",
		"UniqueSlice":   "LenOption",
		"UniqueSliceBy": "LenOption",
		"MapOf":         "LenOption",
		"Subslice":      "LenOption",
		"PermSlice":     "LenOption",
	}

	for _, name := range assayScope.Names() {
		fn, ok := assayScope.Lookup(name).(*types.Func)
		if !ok || !fn.Exported() {
			continue
		}
		sig := fn.Type().(*types.Signature)

		// Option constructor bidirectional check (<==>, proving 0 constructors return FloatRangeOption or StringOption).
		var retOpt string
		for r := 0; r < sig.Results().Len(); r++ {
			if on, isOpt := isOptType[sig.Results().At(r).Type()]; isOpt {
				if sig.Results().Len() != 1 {
					return fmt.Errorf("REQ-gen-options-sealing: %s returns multiple values with option %s", name, on)
				}
				retOpt = on
			}
		}
		if wantRet, shouldRet := wantOptionConstructors[name]; shouldRet {
			if retOpt != wantRet {
				return fmt.Errorf("REQ-gen-options-sealing/REQ-run-tb-surface: %s returns %q, want %s", name, retOpt, wantRet)
			}
		} else if retOpt != "" {
			return fmt.Errorf("REQ-gen-options-sealing: unexpected option constructor %s returning %s", name, retOpt)
		}

		// Variadic option consumer bidirectional check (<==>, verifying exact "Accepted by" table).
		var acceptedOpt string
		for i := 0; i < sig.Params().Len(); i++ {
			pt := sig.Params().At(i).Type()
			if sig.Variadic() && i == sig.Params().Len()-1 {
				if sl, ok := pt.(*types.Slice); ok {
					if on, isOpt := isOptType[sl.Elem()]; isOpt {
						acceptedOpt = on
						continue
					}
				}
			}
			if on, isOpt := isOptType[pt]; isOpt {
				return fmt.Errorf("REQ-gen-options-sealing: %s accepts non-variadic option parameter %s", name, on)
			}
		}
		if wantAcc, shouldAcc := wantOptionConsumers[name]; shouldAcc {
			if acceptedOpt != wantAcc {
				return fmt.Errorf("REQ-gen-options-sealing/REQ-run-tb-surface: %s accepts ...%s, want ...%s", name, acceptedOpt, wantAcc)
			}
		} else if acceptedOpt != "" {
			return fmt.Errorf("REQ-gen-options-sealing: unexpected option consumer %s accepting ...%s", name, acceptedOpt)
		}
	}

	// 5. Complete state-machine operation static proofs: constructors, Operation subtyping, lexical model isolation,
	//    UnitOp/InputOp modifiers, and distinct Call vs Step surfaces.
	genNamed := assayScope.Lookup("Gen").Type().(*types.Named)
	drvNamed := assayScope.Lookup("Driver").Type().(*types.Named)
	unitOpNamed := assayScope.Lookup("UnitOp").Type().(*types.Named)
	inputOpNamed := assayScope.Lookup("InputOp").Type().(*types.Named)
	opIfaceNamed := assayScope.Lookup("Operation").Type().(*types.Named)
	callNamed := assayScope.Lookup("Call").Type().(*types.Named)
	stepNamed := assayScope.Lookup("Step").Type().(*types.Named)

	instNamed := func(n *types.Named, targs ...types.Type) types.Type {
		inst, ierr := types.Instantiate(nil, n, targs, false)
		if ierr != nil {
			panic(ierr)
		}
		return inst
	}

	// *UnitOp[M, S] and *InputOp[M, S, In] implement Operation[M, S].
	uM, uS := unitOpNamed.TypeParams().At(0), unitOpNamed.TypeParams().At(1)
	uInst := instNamed(unitOpNamed, uM, uS)
	uOpIface := instNamed(opIfaceNamed, uM, uS).Underlying().(*types.Interface)
	if !types.Implements(types.NewPointer(uInst), uOpIface) || types.Implements(uInst, uOpIface) {
		return fmt.Errorf("REQ-state-ops: *UnitOp[M, S] (and not value UnitOp) must implement Operation[M, S]")
	}
	iM, iS, iIn := inputOpNamed.TypeParams().At(0), inputOpNamed.TypeParams().At(1), inputOpNamed.TypeParams().At(2)
	iInst := instNamed(inputOpNamed, iM, iS, iIn)
	iOpIface := instNamed(opIfaceNamed, iM, iS).Underlying().(*types.Interface)
	if !types.Implements(types.NewPointer(iInst), iOpIface) || types.Implements(iInst, iOpIface) {
		return fmt.Errorf("REQ-state-ops: *InputOp[M, S, In] (and not value InputOp) must implement Operation[M, S]")
	}

	fnSig := func(params []types.Type, results []types.Type) *types.Signature {
		pvars := make([]*types.Var, len(params))
		for i, pt := range params {
			pvars[i] = types.NewVar(0, nil, "", pt)
		}
		rvars := make([]*types.Var, len(results))
		for i, rt := range results {
			rvars[i] = types.NewVar(0, nil, "", rt)
		}
		return types.NewSignatureType(nil, nil, nil, types.NewTuple(pvars...), types.NewTuple(rvars...), false)
	}
	stripTypeParamsAndRecv := func(sig *types.Signature) *types.Signature {
		return types.NewSignatureType(nil, nil, nil, sig.Params(), sig.Results(), sig.Variadic())
	}

	// Exact constructor & WithInvariant signatures + lexical model isolation.
	{
		sOp := assayScope.Lookup("Op").Type().(*types.Signature)
		if sOp.TypeParams().Len() != 2 {
			return fmt.Errorf("REQ-state-ops: Op type params = %d, want 2", sOp.TypeParams().Len())
		}
		m, s := sOp.TypeParams().At(0), sOp.TypeParams().At(1)
		want := fnSig(
			[]types.Type{types.Typ[types.String], fnSig([]types.Type{types.NewPointer(m)}, nil), fnSig([]types.Type{tPtr, s}, nil)},
			[]types.Type{types.NewPointer(instNamed(unitOpNamed, m, s))},
		)
		if !types.Identical(stripTypeParamsAndRecv(sOp), want) {
			return fmt.Errorf("REQ-state-ops: Op signature = %v, want %v", sOp, want)
		}
	}
	{
		sOpOut := assayScope.Lookup("OpOut").Type().(*types.Signature)
		if sOpOut.TypeParams().Len() != 3 {
			return fmt.Errorf("REQ-state-ops: OpOut type params = %d, want 3", sOpOut.TypeParams().Len())
		}
		m, s, out := sOpOut.TypeParams().At(0), sOpOut.TypeParams().At(1), sOpOut.TypeParams().At(2)
		want := fnSig(
			[]types.Type{types.Typ[types.String], fnSig([]types.Type{types.NewPointer(m)}, []types.Type{out}), fnSig([]types.Type{tPtr, s, out}, nil)},
			[]types.Type{types.NewPointer(instNamed(unitOpNamed, m, s))},
		)
		if !types.Identical(stripTypeParamsAndRecv(sOpOut), want) {
			return fmt.Errorf("REQ-state-ops: OpOut signature = %v, want %v", sOpOut, want)
		}
	}
	{
		sOpIn := assayScope.Lookup("OpIn").Type().(*types.Signature)
		if sOpIn.TypeParams().Len() != 3 {
			return fmt.Errorf("REQ-state-ops: OpIn type params = %d, want 3", sOpIn.TypeParams().Len())
		}
		m, s, in := sOpIn.TypeParams().At(0), sOpIn.TypeParams().At(1), sOpIn.TypeParams().At(2)
		want := fnSig(
			[]types.Type{
				types.Typ[types.String],
				fnSig([]types.Type{types.NewPointer(m)}, []types.Type{types.NewPointer(instNamed(genNamed, in))}),
				fnSig([]types.Type{types.NewPointer(m), in}, nil),
				fnSig([]types.Type{tPtr, s, in}, nil),
			},
			[]types.Type{types.NewPointer(instNamed(inputOpNamed, m, s, in))},
		)
		if !types.Identical(stripTypeParamsAndRecv(sOpIn), want) {
			return fmt.Errorf("REQ-state-ops: OpIn signature = %v, want %v", sOpIn, want)
		}
	}
	{
		sOpInOut := assayScope.Lookup("OpInOut").Type().(*types.Signature)
		if sOpInOut.TypeParams().Len() != 4 {
			return fmt.Errorf("REQ-state-ops: OpInOut type params = %d, want 4", sOpInOut.TypeParams().Len())
		}
		m, s, in, out := sOpInOut.TypeParams().At(0), sOpInOut.TypeParams().At(1), sOpInOut.TypeParams().At(2), sOpInOut.TypeParams().At(3)
		want := fnSig(
			[]types.Type{
				types.Typ[types.String],
				fnSig([]types.Type{types.NewPointer(m)}, []types.Type{types.NewPointer(instNamed(genNamed, in))}),
				fnSig([]types.Type{types.NewPointer(m), in}, []types.Type{out}),
				fnSig([]types.Type{tPtr, s, in, out}, nil),
			},
			[]types.Type{types.NewPointer(instNamed(inputOpNamed, m, s, in))},
		)
		if !types.Identical(stripTypeParamsAndRecv(sOpInOut), want) {
			return fmt.Errorf("REQ-state-ops: OpInOut signature = %v, want %v", sOpInOut, want)
		}
	}
	{
		sInv := assayScope.Lookup("WithInvariant").Type().(*types.Signature)
		if sInv.TypeParams().Len() != 3 {
			return fmt.Errorf("REQ-state-ops: WithInvariant type params = %d, want 3", sInv.TypeParams().Len())
		}
		m, s, snap := sInv.TypeParams().At(0), sInv.TypeParams().At(1), sInv.TypeParams().At(2)
		drvPtrMS := types.NewPointer(instNamed(drvNamed, m, s))
		want := fnSig(
			[]types.Type{drvPtrMS, fnSig([]types.Type{types.NewPointer(m)}, []types.Type{snap}), fnSig([]types.Type{tPtr, s, snap}, nil)},
			[]types.Type{drvPtrMS},
		)
		if !types.Identical(stripTypeParamsAndRecv(sInv), want) {
			return fmt.Errorf("REQ-state-ops: WithInvariant signature = %v, want %v", sInv, want)
		}
	}
	for _, isoFn := range []string{"Op", "OpOut", "OpIn", "OpInOut", "WithInvariant"} {
		sig := assayScope.Lookup(isoFn).Type().(*types.Signature)
		mTypeParam := sig.TypeParams().At(0)
		cbType := sig.Params().At(sig.Params().Len() - 1).Type()
		if typeReferencesTypeParam(cbType, mTypeParam, make(map[types.Type]bool)) {
			return fmt.Errorf("REQ-state-ops: %s final callback %s leaks model type parameter M", isoFn, cbType)
		}
	}

	// Exact method signatures on *UnitOp, *InputOp, Call, and Step.
	checkMethodSigs := func(label string, recv types.Type, want map[string]*types.Signature) error {
		mset := types.NewMethodSet(recv)
		for mName, wantSig := range want {
			sel := mset.Lookup(checkedProd[assayModulePath], mName)
			if sel == nil {
				return fmt.Errorf("REQ-state-ops: %s missing method %s", label, mName)
			}
			got := stripTypeParamsAndRecv(sel.Type().(*types.Signature))
			if !types.Identical(got, wantSig) {
				return fmt.Errorf("REQ-state-ops: %s.%s signature = %v, want %v", label, mName, got, wantSig)
			}
		}
		return nil
	}
	uPtr := types.NewPointer(uInst)
	if err := checkMethodSigs("*UnitOp", uPtr, map[string]*types.Signature{
		"Weight": fnSig([]types.Type{types.Typ[types.Uint32]}, []types.Type{uPtr}),
		"Pre":    fnSig([]types.Type{fnSig([]types.Type{types.NewPointer(uM)}, []types.Type{types.Typ[types.Bool]})}, []types.Type{uPtr}),
		"Call":   fnSig(nil, []types.Type{instNamed(callNamed, uM, uS)}),
	}); err != nil {
		return err
	}
	iPtr := types.NewPointer(iInst)
	if err := checkMethodSigs("*InputOp", iPtr, map[string]*types.Signature{
		"Weight": fnSig([]types.Type{types.Typ[types.Uint32]}, []types.Type{iPtr}),
		"Pre":    fnSig([]types.Type{fnSig([]types.Type{types.NewPointer(iM)}, []types.Type{types.Typ[types.Bool]})}, []types.Type{iPtr}),
		"Format": fnSig([]types.Type{fnSig([]types.Type{iIn}, []types.Type{types.Typ[types.String]})}, []types.Type{iPtr}),
		"Call":   fnSig([]types.Type{iIn}, []types.Type{instNamed(callNamed, iM, iS)}),
	}); err != nil {
		return err
	}
	cM, cS := callNamed.TypeParams().At(0), callNamed.TypeParams().At(1)
	if err := checkMethodSigs("Call", instNamed(callNamed, cM, cS), map[string]*types.Signature{
		"Name":     fnSig(nil, []types.Type{types.Typ[types.String]}),
		"String":   fnSig(nil, []types.Type{types.Typ[types.String]}),
		"GoString": fnSig(nil, []types.Type{types.Typ[types.String]}),
	}); err != nil {
		return err
	}
	stM, stS := stepNamed.TypeParams().At(0), stepNamed.TypeParams().At(1)
	if err := checkMethodSigs("Step", instNamed(stepNamed, stM, stS), map[string]*types.Signature{
		"Name":     fnSig(nil, []types.Type{types.Typ[types.String]}),
		"String":   fnSig(nil, []types.Type{types.Typ[types.String]}),
		"GoString": fnSig(nil, []types.Type{types.Typ[types.String]}),
		"Exec":     fnSig([]types.Type{tbNamed, stS}, nil),
	}); err != nil {
		return err
	}
	return nil
}

type suiteCallGraph struct {
	edges             map[types.Object][]types.Object
	funcDecls         map[types.Object]*ast.FuncDecl
	l0Roots           []types.Object
	extraInitRoots    []types.Object
	pkgTestVars       map[types.Object]bool
	verdictForwarders map[types.Object]string
}

func instGenericWithOwnTypeParams(t types.Type) types.Type {
	if al, isAlias := t.(*types.Alias); isAlias && al.TypeParams() != nil && al.TypeArgs() == nil {
		targs := make([]types.Type, al.TypeParams().Len())
		for i := 0; i < al.TypeParams().Len(); i++ {
			targs[i] = al.TypeParams().At(i)
		}
		if inst, err := types.Instantiate(nil, al, targs, false); err == nil {
			t = inst
		}
	}
	named, ok := types.Unalias(t).(*types.Named)
	if !ok || named.TypeParams() == nil || named.TypeArgs() != nil {
		return t
	}
	targs := make([]types.Type, named.TypeParams().Len())
	for i := 0; i < named.TypeParams().Len(); i++ {
		targs[i] = named.TypeParams().At(i)
	}
	if inst, err := types.Instantiate(nil, named, targs, false); err == nil {
		return inst
	}
	return t
}

type polyTypeVar struct {
	side int
	tp   *types.TypeParam
}

type polyTerm struct {
	side int
	typ  types.Type
}

func resolvePolyTerm(pt polyTerm, subst map[polyTypeVar]polyTerm) polyTerm {
	for pt.typ != nil {
		ut := types.Unalias(pt.typ)
		tp, isTP := ut.(*types.TypeParam)
		if !isTP {
			return polyTerm{side: pt.side, typ: ut}
		}
		nxt, ok := subst[polyTypeVar{side: pt.side, tp: tp}]
		if !ok {
			return polyTerm{side: pt.side, typ: tp}
		}
		pt = nxt
	}
	return pt
}

func polyVarOccurs(target polyTypeVar, pt polyTerm, subst map[polyTypeVar]polyTerm, seen map[polyTerm]bool) bool {
	pt = resolvePolyTerm(pt, subst)
	if pt.typ == nil || seen[pt] {
		return false
	}
	if tp, isTP := pt.typ.(*types.TypeParam); isTP {
		return polyTypeVar{side: pt.side, tp: tp} == target
	}
	seen[pt] = true
	switch x := pt.typ.(type) {
	case *types.Named:
		if targs := x.TypeArgs(); targs != nil {
			for i := 0; i < targs.Len(); i++ {
				if polyVarOccurs(target, polyTerm{side: pt.side, typ: targs.At(i)}, subst, seen) {
					return true
				}
			}
		}
		return false
	case *types.Pointer:
		return polyVarOccurs(target, polyTerm{side: pt.side, typ: x.Elem()}, subst, seen)
	case *types.Slice:
		return polyVarOccurs(target, polyTerm{side: pt.side, typ: x.Elem()}, subst, seen)
	case *types.Array:
		return polyVarOccurs(target, polyTerm{side: pt.side, typ: x.Elem()}, subst, seen)
	case *types.Chan:
		return polyVarOccurs(target, polyTerm{side: pt.side, typ: x.Elem()}, subst, seen)
	case *types.Map:
		return polyVarOccurs(target, polyTerm{side: pt.side, typ: x.Key()}, subst, seen) ||
			polyVarOccurs(target, polyTerm{side: pt.side, typ: x.Elem()}, subst, seen)
	case *types.Tuple:
		for i := 0; i < x.Len(); i++ {
			if polyVarOccurs(target, polyTerm{side: pt.side, typ: x.At(i).Type()}, subst, seen) {
				return true
			}
		}
		return false
	case *types.Signature:
		return polyVarOccurs(target, polyTerm{side: pt.side, typ: x.Params()}, subst, seen) ||
			polyVarOccurs(target, polyTerm{side: pt.side, typ: x.Results()}, subst, seen)
	case *types.Struct:
		for i := 0; i < x.NumFields(); i++ {
			if polyVarOccurs(target, polyTerm{side: pt.side, typ: x.Field(i).Type()}, subst, seen) {
				return true
			}
		}
		return false
	case *types.Interface:
		for i := 0; i < x.NumMethods(); i++ {
			if polyVarOccurs(target, polyTerm{side: pt.side, typ: x.Method(i).Type()}, subst, seen) {
				return true
			}
		}
		return false
	default:
		return false
	}
}

func unifyPolyTerms(a, b polyTerm, subst map[polyTypeVar]polyTerm) bool {
	a = resolvePolyTerm(a, subst)
	b = resolvePolyTerm(b, subst)
	if a.typ == nil || b.typ == nil {
		return a.typ == b.typ
	}
	if a.side == b.side && types.Identical(a.typ, b.typ) {
		return true
	}
	if tpa, isTPA := a.typ.(*types.TypeParam); isTPA {
		va := polyTypeVar{side: a.side, tp: tpa}
		if tpb, isTPB := b.typ.(*types.TypeParam); isTPB && (polyTypeVar{side: b.side, tp: tpb} == va) {
			return true
		}
		if polyVarOccurs(va, b, subst, make(map[polyTerm]bool)) {
			return false
		}
		subst[va] = b
		return true
	}
	if tpb, isTPB := b.typ.(*types.TypeParam); isTPB {
		vb := polyTypeVar{side: b.side, tp: tpb}
		if polyVarOccurs(vb, a, subst, make(map[polyTerm]bool)) {
			return false
		}
		subst[vb] = a
		return true
	}

	switch ta := a.typ.(type) {
	case *types.Basic:
		tb, ok := b.typ.(*types.Basic)
		return ok && types.Identical(ta, tb)
	case *types.Named:
		tb, ok := b.typ.(*types.Named)
		if !ok || ta.Origin().Obj() != tb.Origin().Obj() {
			return false
		}
		aa, ab := ta.TypeArgs(), tb.TypeArgs()
		na, nb := 0, 0
		if aa != nil {
			na = aa.Len()
		}
		if ab != nil {
			nb = ab.Len()
		}
		if na != nb {
			return false
		}
		for i := 0; i < na; i++ {
			if !unifyPolyTerms(polyTerm{side: a.side, typ: aa.At(i)}, polyTerm{side: b.side, typ: ab.At(i)}, subst) {
				return false
			}
		}
		return true
	case *types.Pointer:
		tb, ok := b.typ.(*types.Pointer)
		return ok && unifyPolyTerms(polyTerm{side: a.side, typ: ta.Elem()}, polyTerm{side: b.side, typ: tb.Elem()}, subst)
	case *types.Slice:
		tb, ok := b.typ.(*types.Slice)
		return ok && unifyPolyTerms(polyTerm{side: a.side, typ: ta.Elem()}, polyTerm{side: b.side, typ: tb.Elem()}, subst)
	case *types.Array:
		tb, ok := b.typ.(*types.Array)
		return ok && ta.Len() == tb.Len() && unifyPolyTerms(polyTerm{side: a.side, typ: ta.Elem()}, polyTerm{side: b.side, typ: tb.Elem()}, subst)
	case *types.Chan:
		tb, ok := b.typ.(*types.Chan)
		return ok && ta.Dir() == tb.Dir() && unifyPolyTerms(polyTerm{side: a.side, typ: ta.Elem()}, polyTerm{side: b.side, typ: tb.Elem()}, subst)
	case *types.Map:
		tb, ok := b.typ.(*types.Map)
		return ok &&
			unifyPolyTerms(polyTerm{side: a.side, typ: ta.Key()}, polyTerm{side: b.side, typ: tb.Key()}, subst) &&
			unifyPolyTerms(polyTerm{side: a.side, typ: ta.Elem()}, polyTerm{side: b.side, typ: tb.Elem()}, subst)
	case *types.Tuple:
		tb, ok := b.typ.(*types.Tuple)
		if !ok || ta.Len() != tb.Len() {
			return false
		}
		for i := 0; i < ta.Len(); i++ {
			if !unifyPolyTerms(polyTerm{side: a.side, typ: ta.At(i).Type()}, polyTerm{side: b.side, typ: tb.At(i).Type()}, subst) {
				return false
			}
		}
		return true
	case *types.Signature:
		tb, ok := b.typ.(*types.Signature)
		if !ok || ta.Variadic() != tb.Variadic() {
			return false
		}
		return unifyPolyTerms(polyTerm{side: a.side, typ: ta.Params()}, polyTerm{side: b.side, typ: tb.Params()}, subst) &&
			unifyPolyTerms(polyTerm{side: a.side, typ: ta.Results()}, polyTerm{side: b.side, typ: tb.Results()}, subst)
	case *types.Struct:
		tb, ok := b.typ.(*types.Struct)
		if !ok || ta.NumFields() != tb.NumFields() {
			return false
		}
		for i := 0; i < ta.NumFields(); i++ {
			fa, fb := ta.Field(i), tb.Field(i)
			if fa.Embedded() != fb.Embedded() || ta.Tag(i) != tb.Tag(i) || fa.Name() != fb.Name() {
				return false
			}
			if !fa.Exported() && fa.Pkg() != fb.Pkg() {
				return false
			}
			if !unifyPolyTerms(polyTerm{side: a.side, typ: fa.Type()}, polyTerm{side: b.side, typ: fb.Type()}, subst) {
				return false
			}
		}
		return true
	case *types.Interface:
		tb, ok := b.typ.(*types.Interface)
		if !ok || ta.NumMethods() != tb.NumMethods() {
			return false
		}
		for i := 0; i < ta.NumMethods(); i++ {
			ma := ta.Method(i)
			var mb *types.Func
			for j := 0; j < tb.NumMethods(); j++ {
				cand := tb.Method(j)
				if cand.Name() == ma.Name() && (ma.Exported() || cand.Pkg() == ma.Pkg()) {
					mb = cand
					break
				}
			}
			if mb == nil || !unifyPolyTerms(polyTerm{side: a.side, typ: ma.Type()}, polyTerm{side: b.side, typ: mb.Type()}, subst) {
				return false
			}
		}
		return true
	default:
		return types.Identical(a.typ, b.typ)
	}
}

func isStdTBTypeWith(t types.Type, stdTestingTBIface *types.Interface) bool {
	if t == nil || t == types.Typ[types.Invalid] || t == types.Typ[types.UntypedNil] {
		return false
	}
	ut := types.Unalias(t)
	if _, isTP := ut.(*types.TypeParam); isTP {
		return false
	}
	return types.Implements(ut, stdTestingTBIface)
}

func isTrackedAuthorityTypeWith(t types.Type, stdTestingTBIface *types.Interface) bool {
	if isStdTBTypeWith(t, stdTestingTBIface) {
		return true
	}
	if t == nil || t == types.Typ[types.Invalid] || t == types.Typ[types.UntypedNil] {
		return false
	}
	ut := types.Unalias(t)
	if _, isTP := ut.(*types.TypeParam); isTP {
		return false
	}
	if named, ok := ut.(*types.Named); ok && named.Origin().Obj() != nil {
		obj := named.Origin().Obj()
		if obj.Pkg() != nil && obj.Pkg().Path() == assayModulePath && obj.Name() == "l2FailReporter" {
			return true
		}
	}
	return false
}

func isInModulePkgPath(p string) bool {
	p = strings.TrimSuffix(p, "_test")
	return p == assayModulePath || strings.HasPrefix(p, assayModulePath+"/")
}

func isInternalSpyType(t types.Type) bool {
	named, ok := types.Unalias(t).(*types.Named)
	if !ok || named.Origin().Obj() == nil {
		return false
	}
	obj := named.Origin().Obj()
	return obj.Pkg() != nil && obj.Pkg().Path() == assayModulePath &&
		(obj.Name() == "spyTB" || obj.Name() == "nonExitingTB")
}

func isInternalSpyOrPtr(t types.Type) bool {
	if t == nil {
		return false
	}
	ut := types.Unalias(t)
	if isInternalSpyType(ut) {
		return true
	}
	if p, isPtr := ut.(*types.Pointer); isPtr {
		return isInternalSpyType(p.Elem())
	}
	return false
}

func isCanonicalSpyType(t types.Type) bool {
	if isInternalSpyType(t) {
		return true
	}
	named, ok := types.Unalias(t).(*types.Named)
	if !ok || named.Origin().Obj() == nil {
		return false
	}
	obj := named.Origin().Obj()
	return obj.Pkg() != nil &&
		(obj.Pkg().Path() == assayModulePath+"_test" || obj.Pkg().Path() == lawPkgPath+"_test") &&
		obj.Name() == "exampleTB"
}

func buildSuiteCallGraph(
	fset *token.FileSet,
	tInfo *types.Info,
	checkFiles []*ast.File,
	testOnlyFiles map[string]*ast.File,
	harnFileName string,
	stdTestingTBIface *types.Interface,
	allowedSpyExportedMethods map[string]bool,
) *suiteCallGraph {
	g := &suiteCallGraph{
		edges:             make(map[types.Object][]types.Object),
		funcDecls:         make(map[types.Object]*ast.FuncDecl),
		pkgTestVars:       make(map[types.Object]bool),
		verdictForwarders: make(map[types.Object]string),
	}

	isVerdictAuthorityMethod := func(name string) bool {
		switch name {
		case "Error", "Errorf", "Fatal", "Fatalf", "Fail", "FailNow", "Skip", "Skipf", "SkipNow":
			return true
		default:
			return false
		}
	}

	var suiteIfaces []*types.Interface
	seenIfaces := make(map[*types.Interface]bool)
	var candConcrete []types.Type
	concreteBuckets := make(map[string][]types.Type)
	visitedTypes := make(map[types.Type]bool)

	addConcreteCandidate := func(baseT types.Type) {
		// Bucket by TypeString and check exact Go type identity via types.Identical so
		// function-local shadowed named types with identical names never collide.
		key := types.TypeString(baseT, nil)
		bucket := concreteBuckets[key]
		for _, prev := range bucket {
			if types.Identical(prev, baseT) {
				return
			}
		}
		concreteBuckets[key] = append(bucket, baseT)
		candConcrete = append(candConcrete, baseT)
	}

	var walkTypeForDispatch func(t types.Type)
	walkTypeForDispatch = func(t types.Type) {
		if t == nil || t == types.Typ[types.Invalid] || t == types.Typ[types.UntypedNil] || visitedTypes[t] {
			return
		}
		visitedTypes[t] = true

		instT := instGenericWithOwnTypeParams(t)
		if instT != t {
			walkTypeForDispatch(instT)
			return
		}

		if al, isAlias := t.(*types.Alias); isAlias {
			if targs := al.TypeArgs(); targs != nil {
				for i := 0; i < targs.Len(); i++ {
					walkTypeForDispatch(targs.At(i))
				}
			}
			walkTypeForDispatch(types.Unalias(al))
			return
		}

		switch x := t.(type) {
		case *types.Basic:
			return
		case *types.TypeParam:
			walkTypeForDispatch(x.Constraint())
		case *types.Union:
			for i := 0; i < x.Len(); i++ {
				walkTypeForDispatch(x.Term(i).Type())
			}
		case *types.Pointer:
			walkTypeForDispatch(x.Elem())
		case *types.Slice:
			walkTypeForDispatch(x.Elem())
		case *types.Array:
			walkTypeForDispatch(x.Elem())
		case *types.Chan:
			walkTypeForDispatch(x.Elem())
		case *types.Map:
			walkTypeForDispatch(x.Key())
			walkTypeForDispatch(x.Elem())
		case *types.Tuple:
			for i := 0; i < x.Len(); i++ {
				walkTypeForDispatch(x.At(i).Type())
			}
		case *types.Signature:
			if rtp := x.RecvTypeParams(); rtp != nil {
				for i := 0; i < rtp.Len(); i++ {
					walkTypeForDispatch(rtp.At(i))
				}
			}
			if tp := x.TypeParams(); tp != nil {
				for i := 0; i < tp.Len(); i++ {
					walkTypeForDispatch(tp.At(i))
				}
			}
			walkTypeForDispatch(x.Params())
			walkTypeForDispatch(x.Results())
		case *types.Interface:
			if x.NumMethods() > 0 && !seenIfaces[x] {
				// Deduplicate by exact *types.Interface pointer identity rather than TypeString
				// because distinct named or anonymous interfaces with identical method signatures
				// own distinct *types.Func method objects in tInfo.Uses.
				seenIfaces[x] = true
				suiteIfaces = append(suiteIfaces, x)
			}
			for i := 0; i < x.NumEmbeddeds(); i++ {
				walkTypeForDispatch(x.EmbeddedType(i))
			}
			for i := 0; i < x.NumMethods(); i++ {
				walkTypeForDispatch(x.Method(i).Type())
			}
		case *types.Struct:
			hasEmbedded := false
			for i := 0; i < x.NumFields(); i++ {
				f := x.Field(i)
				if f.Embedded() {
					hasEmbedded = true
				}
				walkTypeForDispatch(f.Type())
			}
			if hasEmbedded {
				addConcreteCandidate(x)
			}
		case *types.Named:
			if targs := x.TypeArgs(); targs != nil {
				for i := 0; i < targs.Len(); i++ {
					walkTypeForDispatch(targs.At(i))
				}
			}
			under := x.Underlying()
			if ifc, isIface := under.(*types.Interface); isIface {
				walkTypeForDispatch(ifc)
				if x.Origin() != x {
					walkTypeForDispatch(x.Origin())
				}
				return
			}
			obj := x.Origin().Obj()
			if obj == nil || obj.Pkg() == nil || isInModulePkgPath(obj.Pkg().Path()) {
				addConcreteCandidate(x)
				if x.Origin() != x {
					walkTypeForDispatch(x.Origin())
				}
				walkTypeForDispatch(under)
			}
		}
	}

	for _, defObj := range tInfo.Defs {
		if defObj != nil {
			walkTypeForDispatch(defObj.Type())
		}
	}
	for _, useObj := range tInfo.Uses {
		if useObj != nil {
			walkTypeForDispatch(useObj.Type())
		}
	}
	for _, impObj := range tInfo.Implicits {
		if impObj != nil {
			walkTypeForDispatch(impObj.Type())
		}
	}
	for _, tv := range tInfo.Types {
		walkTypeForDispatch(tv.Type)
	}
	for _, inst := range tInfo.Instances {
		walkTypeForDispatch(inst.Type)
		if inst.TypeArgs != nil {
			for i := 0; i < inst.TypeArgs.Len(); i++ {
				walkTypeForDispatch(inst.TypeArgs.At(i))
			}
		}
	}

	harnAST := testOnlyFiles[harnFileName]
	isTestFileAST := make(map[*ast.File]bool, len(testOnlyFiles))
	for _, taf := range testOnlyFiles {
		isTestFileAST[taf] = true
	}
	isGoTestRootName := func(name string) bool {
		for _, pfx := range []string{"Test", "Benchmark", "Fuzz", "Example"} {
			if strings.HasPrefix(name, pfx) {
				return true
			}
		}
		return false
	}

	// Pre-collect all non-blank package-level variables across checkFiles (both test files and
	// the single allowlisted activeCheckScopes guard in runner.go) so any mutation or closure/channel
	// write across any file in the suite (AssignStmt, SendStmt, &v, method call, or slice/map
	// write) attributes its outgoing references and verdict forwarders directly to g.edges[vObj].
	for _, af := range checkFiles {
		for _, decl := range af.Decls {
			gd, ok := decl.(*ast.GenDecl)
			if !ok || gd.Tok != token.VAR {
				continue
			}
			for _, spec := range gd.Specs {
				vs, ok := spec.(*ast.ValueSpec)
				if !ok {
					continue
				}
				for _, nameIdent := range vs.Names {
					if nameIdent.Name == "_" {
						continue
					}
					if vObj := normalizeGraphObj(tInfo.Defs[nameIdent]); vObj != nil {
						g.pkgTestVars[vObj] = true
					}
				}
			}
		}
	}

	appendUses := func(dst []types.Object, root ast.Node) []types.Object {
		if root == nil {
			return dst
		}
		ast.Inspect(root, func(n ast.Node) bool {
			if id, ok := n.(*ast.Ident); ok {
				if u := normalizeGraphObj(tInfo.Uses[id]); u != nil {
					dst = append(dst, u)
				}
			}
			return true
		})
		return dst
	}

	inspectBodyWithForwarders := func(root ast.Node, owners []types.Object) {
		ast.Inspect(root, func(n ast.Node) bool {
			if n == nil {
				return false
			}
			if sel, isSel := n.(*ast.SelectorExpr); isSel && isVerdictAuthorityMethod(sel.Sel.Name) {
				if xtv, ok := tInfo.Types[sel.X]; ok && xtv.IsValue() && isTrackedAuthorityTypeWith(xtv.Type, stdTestingTBIface) {
					desc := fmt.Sprintf("%s -> %s.%s", fset.Position(sel.Pos()), xtv.Type, sel.Sel.Name)
					for _, ow := range owners {
						if ow != nil {
							g.verdictForwarders[ow] = desc
						}
					}
				}
			}
			return true
		})
	}

	propagateToReferencedTestVars := func(refs []types.Object, forwardDesc string) {
		for _, r := range refs {
			if !g.pkgTestVars[r] {
				continue
			}
			g.edges[r] = append(g.edges[r], refs...)
			if forwardDesc != "" && g.verdictForwarders[r] == "" {
				g.verdictForwarders[r] = forwardDesc
			}
		}
	}

	for _, af := range checkFiles {
		isHarn := af != nil && af == harnAST
		isTestAF := isTestFileAST[af]
		for _, decl := range af.Decls {
			switch d := decl.(type) {
			case *ast.FuncDecl:
				fnObj := normalizeGraphObj(tInfo.Defs[d.Name])
				if fnObj == nil {
					continue
				}
				g.funcDecls[fnObj] = d
				// Walk signature type parameters, parameters, and results (excluding d.Recv
				// so receiver type mentions do not create spurious sibling-method cycles)
				// alongside d.Body so zero-initialized named results and signature types
				// emit edges to their concrete TypeNames.
				var refs []types.Object
				if d.Type != nil {
					if d.Type.TypeParams != nil {
						refs = appendUses(refs, d.Type.TypeParams)
					}
					if d.Type.Params != nil {
						refs = appendUses(refs, d.Type.Params)
					}
					if d.Type.Results != nil {
						refs = appendUses(refs, d.Type.Results)
					}
				}
				if d.Body != nil {
					refs = appendUses(refs, d.Body)
					inspectBodyWithForwarders(d.Body, []types.Object{fnObj})
				}
				g.edges[fnObj] = append(g.edges[fnObj], refs...)
				propagateToReferencedTestVars(refs, g.verdictForwarders[fnObj])
				if isHarn && d.Recv == nil && isGoTestRootName(d.Name.Name) {
					g.l0Roots = append(g.l0Roots, fnObj)
				}
			case *ast.GenDecl:
				switch d.Tok {
				case token.TYPE:
					for _, spec := range d.Specs {
						ts, ok := spec.(*ast.TypeSpec)
						if !ok {
							continue
						}
						tnObj := normalizeGraphObj(tInfo.Defs[ts.Name])
						if tnObj == nil {
							continue
						}
						var typeRefs []types.Object
						if ts.TypeParams != nil {
							typeRefs = appendUses(typeRefs, ts.TypeParams)
						}
						typeRefs = appendUses(typeRefs, ts.Type)
						g.edges[tnObj] = append(g.edges[tnObj], typeRefs...)
					}
				case token.VAR:
					for _, spec := range d.Specs {
						vs, ok := spec.(*ast.ValueSpec)
						if !ok {
							continue
						}
						var varOwners []types.Object
						for _, nameIdent := range vs.Names {
							if vObj := normalizeGraphObj(tInfo.Defs[nameIdent]); vObj != nil {
								varOwners = append(varOwners, vObj)
							}
						}
						var refs []types.Object
						var execInitRefs []types.Object
						for _, valExpr := range vs.Values {
							inspectBodyWithForwarders(valExpr, varOwners)
							refs = appendUses(refs, valExpr)
							ast.Inspect(valExpr, func(n ast.Node) bool {
								if _, isLit := n.(*ast.FuncLit); isLit {
									return false
								}
								if ce, isCall := n.(*ast.CallExpr); isCall && !tInfo.Types[ce.Fun].IsType() {
									execInitRefs = appendUses(execInitRefs, ce)
									return false
								}
								return true
							})
						}
						if vs.Type != nil {
							refs = appendUses(refs, vs.Type)
						}
						var forwardDesc string
						for _, vObj := range varOwners {
							g.edges[vObj] = append(g.edges[vObj], refs...)
							if forwardDesc == "" {
								forwardDesc = g.verdictForwarders[vObj]
							}
						}
						propagateToReferencedTestVars(refs, forwardDesc)
						if isTestAF && len(execInitRefs) > 0 {
							initRoot := types.NewVar(vs.Pos(), nil, "<pkg-var-init>", types.Typ[types.Int])
							g.edges[initRoot] = execInitRefs
							g.extraInitRoots = append(g.extraInitRoots, initRoot)
						}
					}
				}
			}
		}
	}

	// 1. Connect every abstract interface method across all named and anonymous interfaces in the
	//    suite to every concrete method (including promoted multi-embedded struct methods and
	//    instantiated generic receiver methods) via types.NewMethodSet.
	// 2. Connect every in-module concrete named type's TypeName to all exported methods in
	//    types.NewMethodSet(*T) so passing any concrete value or wrapper struct to an external
	//    or stdlib interface/any sink (e.g. fmt.Sprint, errors.Is, io.Copy) conservatively
	//    traverses implicit interface dispatch (fmt.Stringer, fmt.Formatter, error, etc.).
	for _, ct := range candConcrete {
		if named, isNamed := ct.(*types.Named); isNamed {
			tnObj := named.Origin().Obj()
			if tnObj != nil && tnObj.Pkg() != nil && isInModulePkgPath(tnObj.Pkg().Path()) {
				isSpy := isCanonicalSpyType(named)
				ptrMSet := types.NewMethodSet(types.NewPointer(named))
				for i := 0; i < ptrMSet.Len(); i++ {
					mObj := normalizeGraphObj(ptrMSet.At(i).Obj())
					if mObj == nil || !mObj.Exported() {
						continue
					}
					if isSpy && allowedSpyExportedMethods[mObj.Name()] {
						continue
					}
					g.edges[tnObj] = append(g.edges[tnObj], mObj)
				}
			}
		}

		candidates := []types.Type{ct}
		if _, isPtr := ct.Underlying().(*types.Pointer); !isPtr {
			candidates = append(candidates, types.NewPointer(ct))
		}
		for _, checkT := range candidates {
			mset := types.NewMethodSet(checkT)
			if mset.Len() == 0 {
				continue
			}
			for _, ifc := range suiteIfaces {
				nMethods := ifc.NumMethods()
				subst := make(map[polyTypeVar]polyTerm)
				satisfiesAll := true
				for m := 0; m < nMethods; m++ {
					ifcMethod := ifc.Method(m)
					sel := mset.Lookup(ifcMethod.Pkg(), ifcMethod.Name())
					if sel == nil || !unifyPolyTerms(polyTerm{side: 0, typ: sel.Type()}, polyTerm{side: 1, typ: ifcMethod.Type()}, subst) {
						satisfiesAll = false
						break
					}
				}
				if !satisfiesAll {
					continue
				}
				for m := 0; m < nMethods; m++ {
					ifcMethod := ifc.Method(m)
					im := normalizeGraphObj(ifcMethod)
					sel := mset.Lookup(ifcMethod.Pkg(), ifcMethod.Name())
					if im != nil && sel != nil {
						if target := normalizeGraphObj(sel.Obj()); target != nil {
							g.edges[im] = append(g.edges[im], target)
						}
					}
				}
			}
		}
	}

	return g
}

func typeContainsTrackedAuthorityWith(t types.Type, stdTestingTBIface *types.Interface, seen map[types.Type]bool) bool {
	if t == nil || seen[t] {
		return false
	}
	if isTrackedAuthorityTypeWith(t, stdTestingTBIface) {
		return true
	}
	seen[t] = true
	switch tt := t.(type) {
	case *types.TypeParam:
		return typeContainsTrackedAuthorityWith(tt.Constraint(), stdTestingTBIface, seen)
	case *types.Tuple:
		for i := 0; i < tt.Len(); i++ {
			if typeContainsTrackedAuthorityWith(tt.At(i).Type(), stdTestingTBIface, seen) {
				return true
			}
		}
		return false
	case *types.Alias:
		if targs := tt.TypeArgs(); targs != nil {
			for i := 0; i < targs.Len(); i++ {
				if typeContainsTrackedAuthorityWith(targs.At(i), stdTestingTBIface, seen) {
					return true
				}
			}
		}
		return typeContainsTrackedAuthorityWith(types.Unalias(tt), stdTestingTBIface, seen)
	case *types.Named:
		if isCanonicalSpyType(tt) {
			return false
		}
		if targs := tt.TypeArgs(); targs != nil {
			for i := 0; i < targs.Len(); i++ {
				if typeContainsTrackedAuthorityWith(targs.At(i), stdTestingTBIface, seen) {
					return true
				}
			}
		}
		return typeContainsTrackedAuthorityWith(tt.Underlying(), stdTestingTBIface, seen)
	case *types.Pointer:
		return typeContainsTrackedAuthorityWith(tt.Elem(), stdTestingTBIface, seen)
	case *types.Slice:
		return typeContainsTrackedAuthorityWith(tt.Elem(), stdTestingTBIface, seen)
	case *types.Array:
		return typeContainsTrackedAuthorityWith(tt.Elem(), stdTestingTBIface, seen)
	case *types.Chan:
		return typeContainsTrackedAuthorityWith(tt.Elem(), stdTestingTBIface, seen)
	case *types.Map:
		return typeContainsTrackedAuthorityWith(tt.Key(), stdTestingTBIface, seen) ||
			typeContainsTrackedAuthorityWith(tt.Elem(), stdTestingTBIface, seen)
	case *types.Struct:
		for i := 0; i < tt.NumFields(); i++ {
			if typeContainsTrackedAuthorityWith(tt.Field(i).Type(), stdTestingTBIface, seen) {
				return true
			}
		}
		return false
	case *types.Interface:
		for i := 0; i < tt.NumMethods(); i++ {
			if typeContainsTrackedAuthorityWith(tt.Method(i).Type(), stdTestingTBIface, seen) {
				return true
			}
		}
		for i := 0; i < tt.NumEmbeddeds(); i++ {
			if typeContainsTrackedAuthorityWith(tt.EmbeddedType(i), stdTestingTBIface, seen) {
				return true
			}
		}
		return false
	case *types.Union:
		for i := 0; i < tt.Len(); i++ {
			if typeContainsTrackedAuthorityWith(tt.Term(i).Type(), stdTestingTBIface, seen) {
				return true
			}
		}
		return false
	case *types.Signature:
		for i := 0; i < tt.Params().Len(); i++ {
			if typeContainsTrackedAuthorityWith(tt.Params().At(i).Type(), stdTestingTBIface, seen) {
				return true
			}
		}
		for i := 0; i < tt.Results().Len(); i++ {
			if typeContainsTrackedAuthorityWith(tt.Results().At(i).Type(), stdTestingTBIface, seen) {
				return true
			}
		}
		return false
	default:
		return false
	}
}

func typeContainsCallableOrIface(t types.Type, seen map[types.Type]bool) bool {
	if t == nil || seen[t] {
		return false
	}
	seen[t] = true
	if al, isAlias := t.(*types.Alias); isAlias {
		if targs := al.TypeArgs(); targs != nil {
			for i := 0; i < targs.Len(); i++ {
				if typeContainsCallableOrIface(targs.At(i), seen) {
					return true
				}
			}
		}
		return typeContainsCallableOrIface(types.Unalias(al), seen)
	}
	switch tt := t.(type) {
	case *types.Signature, *types.Interface:
		return true
	case *types.Named:
		if targs := tt.TypeArgs(); targs != nil {
			for i := 0; i < targs.Len(); i++ {
				if typeContainsCallableOrIface(targs.At(i), seen) {
					return true
				}
			}
		}
		return typeContainsCallableOrIface(tt.Underlying(), seen)
	case *types.Pointer:
		return typeContainsCallableOrIface(tt.Elem(), seen)
	case *types.Slice:
		return typeContainsCallableOrIface(tt.Elem(), seen)
	case *types.Array:
		return typeContainsCallableOrIface(tt.Elem(), seen)
	case *types.Chan:
		return typeContainsCallableOrIface(tt.Elem(), seen)
	case *types.Map:
		return typeContainsCallableOrIface(tt.Key(), seen) || typeContainsCallableOrIface(tt.Elem(), seen)
	case *types.Struct:
		for i := 0; i < tt.NumFields(); i++ {
			if typeContainsCallableOrIface(tt.Field(i).Type(), seen) {
				return true
			}
		}
		return false
	default:
		return false
	}
}

func checkExampleTBStructLayout(st *types.Struct, stdTestingTBIface *types.Interface) (types.Object, error) {
	var cleanupsFieldObj types.Object
	for i := 0; i < st.NumFields(); i++ {
		f := st.Field(i)
		if f.Name() == "cleanups" {
			cleanupsFieldObj = normalizeGraphObj(f)
			sl, ok := f.Type().(*types.Slice)
			var sig types.Type
			if ok {
				sig = sl.Elem()
			}
			fnSig, isSig := sig.(*types.Signature)
			if !isSig || fnSig.Params().Len() != 0 || fnSig.Results().Len() != 0 {
				return nil, fmt.Errorf("exampleTB.cleanups must have exact type []func(), got %s", f.Type())
			}
			continue
		}
		if f.Name() == "parent" || f.Name() == "ctx" || typeContainsTrackedAuthorityWith(f.Type(), stdTestingTBIface, make(map[types.Type]bool)) {
			return nil, fmt.Errorf("exampleTB field %s (%s) must not carry testing.TB or outer authority", f.Name(), f.Type())
		}
		if typeContainsCallableOrIface(f.Type(), make(map[types.Type]bool)) {
			return nil, fmt.Errorf("exampleTB field %s (%s) must not hold callbacks or interfaces", f.Name(), f.Type())
		}
	}
	return cleanupsFieldObj, nil
}

func auditSpyCleanupBody(
	fset *token.FileSet,
	tInfo *types.Info,
	recvName string,
	cleanupMethodObj types.Object,
	graph *suiteCallGraph,
) error {
	if cleanupMethodObj == nil {
		return nil
	}
	clnDecl := graph.funcDecls[cleanupMethodObj]
	if clnDecl == nil || clnDecl.Body == nil {
		return fmt.Errorf("REQ-harn-stratification: missing (*%s).Cleanup declaration", recvName)
	}
	var clnBodyErr error
	ast.Inspect(clnDecl.Body, func(n ast.Node) bool {
		if clnBodyErr != nil || n == nil {
			return false
		}
		ce, isCall := n.(*ast.CallExpr)
		if !isCall || tInfo.Types[ce.Fun].IsType() {
			return true
		}
		id := resolveExprIdent(ce.Fun)
		var u types.Object
		if id != nil {
			u = normalizeGraphObj(tInfo.Uses[id])
		}
		allowedCleanupCall := false
		switch callee := u.(type) {
		case *types.Builtin:
			allowedCleanupCall = callee.Name() == "append" || callee.Name() == "panic"
		case *types.Func:
			if callee.Pkg() != nil && callee.Pkg().Path() == "sync" &&
				(callee.Name() == "Lock" || callee.Name() == "Unlock") {
				allowedCleanupCall = true
			}
		}
		if !allowedCleanupCall {
			clnBodyErr = fmt.Errorf("REQ-harn-stratification: (*%s).Cleanup (%s) executes disallowed call (only sync.Mutex Lock/Unlock, append, and panic permitted)",
				recvName, fset.Position(ce.Pos()))
			return false
		}
		return true
	})
	return clnBodyErr
}

func auditSpyTBMethodGraphPurity(
	fset *token.FileSet,
	recvName string,
	suitePkgPath string,
	tInfo *types.Info,
	graph *suiteCallGraph,
	roots []types.Object,
	cleanupMethodObj types.Object,
	cleanupsFieldObj types.Object,
	contextMethodObj types.Object,
	ctxFieldObj types.Object,
) error {
	for _, root := range roots {
		seen := map[types.Object]bool{root: true}
		q := []types.Object{root}
		for len(q) > 0 {
			cur := q[0]
			q = q[1:]
			if desc, bad := graph.verdictForwarders[cur]; bad {
				return fmt.Errorf("REQ-harn-stratification: Level-2 assay.TB method %s (%s) forwards verdict authority (%s)",
					suitePkgPath, root.Name(), desc)
			}
			if vObj, isVar := cur.(*types.Var); isVar && !vObj.IsField() && vObj.Pkg() != nil && vObj.Parent() == vObj.Pkg().Scope() {
				return fmt.Errorf("REQ-harn-stratification: Level-2 assay.TB method %s (%s) accesses package-scope var %s.%s",
					suitePkgPath, root.Name(), vObj.Pkg().Path(), vObj.Name())
			}
			if fnDecl := graph.funcDecls[cur]; fnDecl != nil && fnDecl.Body != nil {
				var dynCallErr error
				ast.Inspect(fnDecl.Body, func(n ast.Node) bool {
					if dynCallErr != nil || n == nil {
						return false
					}
					ce, isCall := n.(*ast.CallExpr)
					if !isCall || tInfo.Types[ce.Fun].IsType() {
						return true
					}
					id := resolveExprIdent(ce.Fun)
					var u types.Object
					if id != nil {
						u = normalizeGraphObj(tInfo.Uses[id])
					}
					switch u.(type) {
					case *types.Func, *types.Builtin:
						return true
					default:
						dynCallErr = fmt.Errorf("REQ-harn-stratification: Level-2 assay.TB method %s (%s -> %s at %s) invokes dynamic closure or variable callback",
							suitePkgPath, root.Name(), cur.Name(), fset.Position(ce.Pos()))
						return false
					}
				})
				if dynCallErr != nil {
					return dynCallErr
				}
			}
			for _, nxt := range graph.edges[cur] {
				if nxt == nil {
					continue
				}
				if root != cleanupMethodObj &&
					((cleanupsFieldObj != nil && nxt == cleanupsFieldObj) ||
						(cleanupMethodObj != nil && nxt == cleanupMethodObj)) {
					return fmt.Errorf("REQ-harn-stratification: Level-2 assay.TB method %s (%s) accesses %s.cleanups or (*%s).Cleanup outside Cleanup",
						suitePkgPath, root.Name(), recvName, recvName)
				}
				if root != contextMethodObj &&
					((ctxFieldObj != nil && nxt == ctxFieldObj) ||
						(contextMethodObj != nil && nxt == contextMethodObj)) {
					return fmt.Errorf("REQ-harn-stratification: Level-2 assay.TB method %s (%s) accesses %s.ctx or (*%s).Context outside Context",
						suitePkgPath, root.Name(), recvName, recvName)
				}
				if !seen[nxt] {
					seen[nxt] = true
					q = append(q, nxt)
				}
			}
		}
	}
	return nil
}

func auditLevel2OuterAuthority(
	fset *token.FileSet,
	suitePkgPath string,
	testOnlyFiles map[string]*ast.File,
	tInfo *types.Info,
	graph *suiteCallGraph,
	stdTestingTBNamedType types.Type,
	stdContextNamedType types.Type,
	tbNamedType types.Type,
) error {
	stdTestingTBIface := stdTestingTBNamedType.Underlying().(*types.Interface)
	stdContextIface := stdContextNamedType.Underlying().(*types.Interface)
	assayTBIface := tbNamedType.Underlying().(*types.Interface)

	isRunnerTBSink := func(obj types.Object) bool {
		fn, ok := normalizeGraphObj(obj).(*types.Func)
		if !ok || fn.Pkg() == nil || fn.Pkg().Path() != assayModulePath {
			return false
		}
		if fn.Type().(*types.Signature).Recv() != nil {
			return false
		}
		switch fn.Name() {
		case "Check", "MakeFuzz", "AssertShrinks", "runMakeFuzzTarget", "newRunnerEnv",
			"runWithExecutorTB", "validateOuterTB", "extractRunIdentity", "claimTestingTScope":
			return true
		default:
			return false
		}
	}

	isClaimTestingTScope := func(obj types.Object) bool {
		fn, ok := normalizeGraphObj(obj).(*types.Func)
		return ok && fn.Pkg() != nil && fn.Pkg().Path() == assayModulePath &&
			fn.Type().(*types.Signature).Recv() == nil && fn.Name() == "claimTestingTScope"
	}

	isTestingTPtr := func(t types.Type) bool {
		p, ok := types.Unalias(t).(*types.Pointer)
		if !ok {
			return false
		}
		named, ok := types.Unalias(p.Elem()).(*types.Named)
		return ok && named.Origin().Obj() != nil && named.Origin().Obj().Pkg() != nil &&
			named.Origin().Obj().Pkg().Path() == "testing" && named.Origin().Obj().Name() == "T"
	}

	isLiteralTypedNilConversion := func(e ast.Expr) bool {
		for {
			pe, isParen := e.(*ast.ParenExpr)
			if !isParen {
				break
			}
			e = pe.X
		}
		ce, isCall := e.(*ast.CallExpr)
		if !isCall || len(ce.Args) != 1 || ce.Ellipsis.IsValid() || !tInfo.Types[ce.Fun].IsType() {
			return false
		}
		argTV, ok := tInfo.Types[ce.Args[0]]
		return ok && argTV.IsNil() && argTV.Type == types.Typ[types.UntypedNil]
	}

	isStandaloneBridgeMethod := func(obj types.Object) bool {
		fn, ok := normalizeGraphObj(obj).(*types.Func)
		if !ok || fn.Pkg() == nil || fn.Pkg().Path() != assayModulePath {
			return false
		}
		recv := fn.Type().(*types.Signature).Recv()
		if recv == nil {
			return false
		}
		rt := recv.Type()
		if p, isPtr := rt.(*types.Pointer); isPtr {
			rt = p.Elem()
		}
		named, ok := rt.(*types.Named)
		if !ok || named.Origin().Obj() == nil {
			return false
		}
		switch named.Origin().Obj().Name() + "." + fn.Name() {
		case "Driver.Replay", "Plan.CheckInit", "Plan.Run", "Step.Exec":
			return true
		default:
			return false
		}
	}

	isStdTBType := func(t types.Type) bool {
		return isStdTBTypeWith(t, stdTestingTBIface)
	}
	isTrackedAuthorityType := func(t types.Type) bool {
		return isTrackedAuthorityTypeWith(t, stdTestingTBIface)
	}

	isCanonicalSpyNamed := isCanonicalSpyType

	typeContainsTrackedAuthority := func(t types.Type, seen map[types.Type]bool) bool {
		return typeContainsTrackedAuthorityWith(t, stdTestingTBIface, seen)
	}

	// Forbid compound data carriers (slices, arrays, maps, channels, pointers-to-authority,
	// non-spyTB structs, multi-value tuples) and authority-producing function return signatures
	// anywhere in root runner test files, while allowing function parameters to consume scalar
	// authority downward (e.g. func(*testing.T, ...)).
	var typeCarriesStoredOrReturnedAuthority func(t types.Type, seen map[types.Type]bool) bool
	slotHasAuthority := func(u types.Type, seen map[types.Type]bool) bool {
		return isTrackedAuthorityType(u) || typeCarriesStoredOrReturnedAuthority(u, seen)
	}
	typeCarriesStoredOrReturnedAuthority = func(t types.Type, seen map[types.Type]bool) bool {
		if t == nil || t == types.Typ[types.Invalid] || t == types.Typ[types.UntypedNil] || seen[t] {
			return false
		}
		if isTrackedAuthorityType(t) {
			return false
		}
		seen[t] = true
		switch tt := t.(type) {
		case *types.TypeParam:
			return typeCarriesStoredOrReturnedAuthority(tt.Constraint(), seen)
		case *types.Union:
			for i := 0; i < tt.Len(); i++ {
				if slotHasAuthority(tt.Term(i).Type(), seen) {
					return true
				}
			}
			return false
		case *types.Tuple:
			for i := 0; i < tt.Len(); i++ {
				if slotHasAuthority(tt.At(i).Type(), seen) {
					return true
				}
			}
			return false
		case *types.Alias:
			if targs := tt.TypeArgs(); targs != nil {
				for i := 0; i < targs.Len(); i++ {
					if slotHasAuthority(targs.At(i), seen) {
						return true
					}
				}
			}
			return typeCarriesStoredOrReturnedAuthority(types.Unalias(tt), seen)
		case *types.Named:
			if isCanonicalSpyNamed(tt) {
				return false
			}
			if targs := tt.TypeArgs(); targs != nil {
				for i := 0; i < targs.Len(); i++ {
					if slotHasAuthority(targs.At(i), seen) {
						return true
					}
				}
			}
			return typeCarriesStoredOrReturnedAuthority(tt.Underlying(), seen)
		case *types.Pointer:
			if isCanonicalSpyNamed(tt.Elem()) {
				return false
			}
			return slotHasAuthority(tt.Elem(), seen)
		case *types.Slice:
			return slotHasAuthority(tt.Elem(), seen)
		case *types.Array:
			return slotHasAuthority(tt.Elem(), seen)
		case *types.Chan:
			return slotHasAuthority(tt.Elem(), seen)
		case *types.Map:
			return slotHasAuthority(tt.Key(), seen) || slotHasAuthority(tt.Elem(), seen)
		case *types.Struct:
			for i := 0; i < tt.NumFields(); i++ {
				if slotHasAuthority(tt.Field(i).Type(), seen) {
					return true
				}
			}
			return false
		case *types.Signature:
			for i := 0; i < tt.Params().Len(); i++ {
				if typeCarriesStoredOrReturnedAuthority(tt.Params().At(i).Type(), seen) {
					return true
				}
			}
			for i := 0; i < tt.Results().Len(); i++ {
				if slotHasAuthority(tt.Results().At(i).Type(), seen) {
					return true
				}
			}
			return false
		case *types.Interface:
			for i := 0; i < tt.NumMethods(); i++ {
				if typeCarriesStoredOrReturnedAuthority(tt.Method(i).Type(), seen) {
					return true
				}
			}
			for i := 0; i < tt.NumEmbeddeds(); i++ {
				if typeCarriesStoredOrReturnedAuthority(tt.EmbeddedType(i), seen) {
					return true
				}
			}
			return false
		default:
			return false
		}
	}

	var (
		spyParentFieldObj   types.Object
		spyCtxFieldObj      types.Object
		spyContextMethodObj types.Object
		spyCleanupsFieldObj types.Object
		spyCleanupMethodObj types.Object
		spyCleanupRecvName  string
	)
	checkCanonicalSpyStructLayout := func(name string, st *types.Struct) error {
		switch name {
		case "nonExitingTB":
			if st.NumFields() != 1 || !st.Field(0).Embedded() || st.Field(0).Name() != "spyTB" {
				return fmt.Errorf("nonExitingTB must contain strictly embedded *spyTB (found %d fields)", st.NumFields())
			}
			ptr, isPtr := st.Field(0).Type().(*types.Pointer)
			if !isPtr {
				return fmt.Errorf("nonExitingTB embedded field must be *assay.spyTB, got %s", st.Field(0).Type())
			}
			named, isN := ptr.Elem().(*types.Named)
			if !isN || named.Obj() == nil || named.Obj().Pkg() == nil ||
				named.Obj().Pkg().Path() != assayModulePath || named.Obj().Name() != "spyTB" {
				return fmt.Errorf("nonExitingTB embedded field must be *assay.spyTB, got %s", st.Field(0).Type())
			}
			return nil
		case "spyTB":
			for i := 0; i < st.NumFields(); i++ {
				f := st.Field(i)
				switch f.Name() {
				case "parent":
					spyParentFieldObj = normalizeGraphObj(f)
					if !types.Identical(f.Type(), stdTestingTBNamedType) {
						return fmt.Errorf("spyTB.parent must have exact type testing.TB, got %s", f.Type())
					}
				case "ctx":
					spyCtxFieldObj = normalizeGraphObj(f)
					if !types.Identical(f.Type(), stdContextNamedType) {
						return fmt.Errorf("spyTB.ctx must have exact type context.Context, got %s", f.Type())
					}
				case "cleanups":
					spyCleanupsFieldObj = normalizeGraphObj(f)
					sl, ok := f.Type().(*types.Slice)
					var sig types.Type
					if ok {
						sig = sl.Elem()
					}
					fnSig, isSig := sig.(*types.Signature)
					if !isSig || fnSig.Params().Len() != 0 || fnSig.Results().Len() != 0 {
						return fmt.Errorf("spyTB.cleanups must have exact type []func(), got %s", f.Type())
					}
				default:
					if typeContainsCallableOrIface(f.Type(), make(map[types.Type]bool)) {
						return fmt.Errorf("spyTB field %s (%s) must not hold callbacks or interfaces", f.Name(), f.Type())
					}
				}
			}
			return nil
		default:
			return fmt.Errorf("unexpected spy struct %s", name)
		}
	}

	sigParamTypeAt := func(sig *types.Signature, argIdx int, hasEllipsis bool) (types.Type, bool) {
		if sig == nil || sig.Params().Len() == 0 {
			return nil, false
		}
		nParams := sig.Params().Len()
		if sig.Variadic() && argIdx >= nParams-1 {
			pt := sig.Params().At(nParams - 1).Type()
			if hasEllipsis {
				return pt, true
			}
			sl, ok := pt.(*types.Slice)
			if !ok {
				return nil, false
			}
			return sl.Elem(), true
		}
		if argIdx < 0 || argIdx >= nParams {
			return nil, false
		}
		return sig.Params().At(argIdx).Type(), true
	}

	allowedSpyMethods := make(map[string]bool, assayTBIface.NumMethods()+2)
	for i := 0; i < assayTBIface.NumMethods(); i++ {
		allowedSpyMethods[assayTBIface.Method(i).Name()] = true
	}
	allowedSpyMethods["SkipNow"] = true
	allowedSpyMethods["Skipped"] = true

	isForbiddenAssertTarget := func(t types.Type) bool {
		if t == nil || t == types.Typ[types.Invalid] || t == types.Typ[types.UntypedNil] {
			return false
		}
		if b, isBasic := types.Unalias(t).(*types.Basic); isBasic && b.Info()&types.IsUntyped != 0 {
			return false
		}
		if types.Implements(t, assayTBIface) {
			return true
		}
		if _, isIface := t.Underlying().(*types.Interface); !isIface {
			if types.Implements(types.NewPointer(t), assayTBIface) {
				return true
			}
		}
		return typeContainsTrackedAuthority(t, make(map[types.Type]bool))
	}

	sortedNames := make([]string, 0, len(testOnlyFiles))
	for fn := range testOnlyFiles {
		sortedNames = append(sortedNames, fn)
	}
	slices.Sort(sortedNames)

	var assayTBImplRoots []types.Object

	for _, fn := range sortedNames {
		if fn == "example_test.go" {
			continue
		}
		af := testOnlyFiles[fn]
		directCalleeIdents := make(map[*ast.Ident]bool)
		inScopeGuardIsolationTest := func(ancestors []ast.Node) bool {
			if suitePkgPath != assayModulePath || fn != "assay_faults_test.go" || len(ancestors) < 2 {
				return false
			}
			fd, ok := ancestors[1].(*ast.FuncDecl)
			return ok && fd.Recv == nil && fd.Name.Name == "TestCheckTestingTScopeIsolationAndGuardRaces"
		}

		// Pass 1: record direct callees (plus uncallable reflect.TypeOf(<runnerFn>)), enforce
		// zero aliasing of runner TB entrypoints, enforce the closed non-alias non-generic
		// {spyTB, nonExitingTB} set of test-defined assay.TB implementations (including anonymous
		// struct/interface literals and sealed exported method sets) and forbid any non-spyTB
		// type carrying authority, forbid generic instantiations with tracked authority type
		// arguments (except bare reflect.TypeFor[testing.TB]), forbid method expressions on
		// tracked authority types, and forbid any type assertion or type-switch case targeting
		// a type that implements assay.TB or contains tracked authority (e.g. func(*testing.T)).
		allowedSpySpecTypes := make(map[ast.Expr]bool)
		var preErr error
		ast.Inspect(af, func(n ast.Node) bool {
			if preErr != nil || n == nil {
				return false
			}
			switch x := n.(type) {
			case *ast.TypeSpec:
				if tn, ok := tInfo.Defs[x.Name].(*types.TypeName); ok && tn != nil {
					instT := instGenericWithOwnTypeParams(tn.Type())
					if types.Implements(instT, assayTBIface) || types.Implements(types.NewPointer(instT), assayTBIface) {
						allowedNamedImpl := suitePkgPath == assayModulePath && (tn.Name() == "spyTB" || tn.Name() == "nonExitingTB")
						if !allowedNamedImpl || tn.IsAlias() || x.TypeParams != nil {
							preErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) defines disallowed assay.TB implementation %s",
								suitePkgPath, fset.Position(x.Pos()), tn.Name())
							return false
						}
						st, isSt := instT.Underlying().(*types.Struct)
						if !isSt {
							preErr = fmt.Errorf("REQ-harn-stratification: Level-2 %s must be a struct", tn.Name())
							return false
						}
						if lerr := checkCanonicalSpyStructLayout(tn.Name(), st); lerr != nil {
							preErr = fmt.Errorf("REQ-harn-stratification: Level-2 %s layout violation: %w", tn.Name(), lerr)
							return false
						}
						allowedSpySpecTypes[x.Type] = true
						ptrMSet := types.NewMethodSet(types.NewPointer(instT))
						for i := 0; i < ptrMSet.Len(); i++ {
							mObj := normalizeGraphObj(ptrMSet.At(i).Obj())
							if mObj == nil || !mObj.Exported() {
								continue
							}
							if !allowedSpyMethods[mObj.Name()] {
								preErr = fmt.Errorf("REQ-harn-stratification: Level-2 %s exposes disallowed exported method %s",
									tn.Name(), mObj.Name())
								return false
							}
							if tn.Name() == "spyTB" {
								switch mObj.Name() {
								case "Cleanup":
									spyCleanupMethodObj = mObj
									spyCleanupRecvName = "spyTB"
								case "Context":
									spyContextMethodObj = mObj
								}
							}
							assayTBImplRoots = append(assayTBImplRoots, mObj)
						}
					} else if types.Implements(instT, stdContextIface) ||
						(!types.IsInterface(instT) && types.Implements(types.NewPointer(instT), stdContextIface)) {
						preErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) defines custom context.Context implementation %s",
							suitePkgPath, fset.Position(x.Pos()), tn.Name())
						return false
					} else if typeCarriesStoredOrReturnedAuthority(instT, make(map[types.Type]bool)) {
						preErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) defines authority-carrying type %s",
							suitePkgPath, fset.Position(x.Pos()), tn.Name())
						return false
					}
				}
			case *ast.StructType, *ast.InterfaceType:
				expr := x.(ast.Expr)
				if !allowedSpySpecTypes[expr] {
					if tv, ok := tInfo.Types[expr]; ok && tv.Type != nil {
						if types.Implements(tv.Type, assayTBIface) ||
							(!types.IsInterface(tv.Type) && types.Implements(types.NewPointer(tv.Type), assayTBIface)) {
							preErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) constructs anonymous type implementing assay.TB",
								suitePkgPath, fset.Position(x.Pos()))
							return false
						}
						if types.Implements(tv.Type, stdContextIface) ||
							(!types.IsInterface(tv.Type) && types.Implements(types.NewPointer(tv.Type), stdContextIface)) {
							preErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) constructs anonymous type implementing context.Context",
								suitePkgPath, fset.Position(x.Pos()))
							return false
						}
					}
				}
			case *ast.Ident:
				if inst, hasInst := tInfo.Instances[x]; hasInst && inst.TypeArgs != nil {
					isReflectTypeForStdTB := false
					if fnObj, isFn := normalizeGraphObj(tInfo.Uses[x]).(*types.Func); isFn &&
						fnObj.Pkg() != nil && fnObj.Pkg().Path() == "reflect" && fnObj.Name() == "TypeFor" &&
						inst.TypeArgs.Len() == 1 && types.Identical(inst.TypeArgs.At(0), stdTestingTBNamedType) {
						isReflectTypeForStdTB = true
					}
					if !isReflectTypeForStdTB {
						for i := 0; i < inst.TypeArgs.Len(); i++ {
							targ := inst.TypeArgs.At(i)
							if typeContainsTrackedAuthority(targ, make(map[types.Type]bool)) {
								preErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) instantiates generic %s with authority type argument %s",
									suitePkgPath, fset.Position(x.Pos()), x.Name, targ)
								return false
							}
						}
					}
				}
			case *ast.SelectorExpr:
				if sel := tInfo.Selections[x]; sel != nil && sel.Kind() == types.MethodExpr && isTrackedAuthorityType(sel.Recv()) {
					preErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) extracts method expression (%s).%s",
						suitePkgPath, fset.Position(x.Pos()), sel.Recv(), x.Sel.Name)
					return false
				}
			case *ast.CallExpr:
				if tInfo.Types[x.Fun].IsType() {
					return true
				}
				if id := resolveExprIdent(x.Fun); id != nil {
					directCalleeIdents[id] = true
					if fnObj, ok := normalizeGraphObj(tInfo.Uses[id]).(*types.Func); ok &&
						fnObj.Pkg() != nil && fnObj.Pkg().Path() == "reflect" && fnObj.Name() == "TypeOf" && len(x.Args) == 1 {
						if argID := resolveExprIdent(x.Args[0]); argID != nil {
							directCalleeIdents[argID] = true
						}
					}
				}
			case *ast.TypeAssertExpr:
				if x.Type != nil {
					if tv, ok := tInfo.Types[x.Type]; ok && isForbiddenAssertTarget(tv.Type) {
						preErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) type-asserts to forbidden authority/TB target %s",
							suitePkgPath, fset.Position(x.Pos()), tv.Type)
						return false
					}
				}
			case *ast.TypeSwitchStmt:
				for _, stmt := range x.Body.List {
					cc, ok := stmt.(*ast.CaseClause)
					if !ok {
						continue
					}
					if imp := tInfo.Implicits[cc]; imp != nil && isForbiddenAssertTarget(imp.Type()) {
						preErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) type-switches to forbidden authority/TB target %s",
							suitePkgPath, fset.Position(cc.Pos()), imp.Type())
						return false
					}
					for _, typExpr := range cc.List {
						if tv, ok := tInfo.Types[typExpr]; ok && isForbiddenAssertTarget(tv.Type) {
							preErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) type-switches to forbidden authority/TB target %s",
								suitePkgPath, fset.Position(typExpr.Pos()), tv.Type)
							return false
						}
					}
				}
			}
			return true
		})
		if preErr != nil {
			return preErr
		}

		ast.Inspect(af, func(n ast.Node) bool {
			if preErr != nil || n == nil {
				return false
			}
			if id, ok := n.(*ast.Ident); ok {
				if u := tInfo.Uses[id]; isRunnerTBSink(u) && !directCalleeIdents[id] {
					preErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) aliases runner entrypoint %s outside a direct call",
						suitePkgPath, fn, u.Name())
					return false
				}
			}
			return true
		})
		if preErr != nil {
			return preErr
		}

		// Pass 2: downward-only parent-stack non-escape proof over every tracked authority
		// expression, rejecting all compound data carriers (slices, arrays, maps, channels,
		// pointers-to-authority, multi-value tuples, and authority-producing return signatures).
		var stack []ast.Node
		var escErr error
		ast.Inspect(af, func(n ast.Node) bool {
			if escErr != nil {
				return false
			}
			if n == nil {
				stack = stack[:len(stack)-1]
				return false
			}
			defer func() {
				stack = append(stack, n)
			}()

			if rs, isRange := n.(*ast.RangeStmt); isRange {
				if rtv, ok := tInfo.Types[rs.X]; ok && rtv.Type != nil &&
					typeContainsTrackedAuthority(rtv.Type, make(map[types.Type]bool)) {
					escErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) ranges over authority carrier %s",
						suitePkgPath, fset.Position(rs.Pos()), rtv.Type)
					return false
				}
			}

			expr, isExpr := n.(ast.Expr)
			if !isExpr || len(stack) == 0 {
				return true
			}
			tv, ok := tInfo.Types[expr]
			if !ok || !tv.IsValue() || tv.Type == nil {
				return true
			}
			if typeCarriesStoredOrReturnedAuthority(tv.Type, make(map[types.Type]bool)) {
				escErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) constructs or evaluates compound/return authority carrier %s",
					suitePkgPath, fset.Position(expr.Pos()), tv.Type)
				return false
			}
			if !isTrackedAuthorityType(tv.Type) {
				return true
			}

			srcDesc := tv.Type.String()
			parent := stack[len(stack)-1]
			failEscape := func(reason string) bool {
				escErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) passes or widens %s (%s) instead of spyTB",
					suitePkgPath, fset.Position(expr.Pos()), srcDesc, reason)
				return false
			}

			isSpyParentField := func(fObj types.Object) bool {
				fv, ok := normalizeGraphObj(fObj).(*types.Var)
				if !ok || !fv.IsField() || fv.Name() != "parent" {
					return false
				}
				return types.Identical(fv.Type(), stdTestingTBNamedType)
			}

			switch p := parent.(type) {
			case *ast.ParenExpr:
				return true
			case *ast.SelectorExpr:
				if p.X != expr {
					return failEscape("unexpected selector child")
				}
				if sel := tInfo.Selections[p]; sel != nil && sel.Kind() == types.MethodVal {
					wrapped := ast.Node(p)
					immediatelyCalled := false
					for si := len(stack) - 2; si >= 0; si-- {
						anc := stack[si]
						if _, isParen := anc.(*ast.ParenExpr); isParen {
							wrapped = anc
							continue
						}
						if ce, isCall := anc.(*ast.CallExpr); isCall && ce.Fun == wrapped {
							immediatelyCalled = true
						}
						break
					}
					if !immediatelyCalled {
						return failEscape("extracted bound method value " + p.Sel.Name)
					}
				}
				return true
			case *ast.BinaryExpr:
				if (p.Op == token.EQL || p.Op == token.NEQ) && (p.X == expr || p.Y == expr) {
					return true
				}
				return failEscape("non-equality binary expression")
			case *ast.ValueSpec:
				valIdx := slices.Index(p.Values, expr)
				if valIdx < 0 || len(p.Names) != len(p.Values) {
					return failEscape("multi-value var spec")
				}
				nameIdent := p.Names[valIdx]
				if nameIdent.Name == "_" {
					return true
				}
				vObj := normalizeGraphObj(tInfo.Defs[nameIdent])
				if vObj == nil || graph.pkgTestVars[vObj] || !isTrackedAuthorityType(vObj.Type()) {
					return failEscape("widened or stored in var declaration " + nameIdent.Name)
				}
				return true
			case *ast.AssignStmt:
				if slices.Contains(p.Lhs, expr) {
					return true
				}
				rhsIdx := slices.Index(p.Rhs, expr)
				if rhsIdx < 0 || len(p.Lhs) != len(p.Rhs) {
					return failEscape("multi-value assignment")
				}
				lhs := p.Lhs[rhsIdx]
				if id, ok := lhs.(*ast.Ident); ok {
					if id.Name == "_" {
						return true
					}
					obj := tInfo.Defs[id]
					if obj == nil {
						obj = tInfo.Uses[id]
					}
					obj = normalizeGraphObj(obj)
					if obj == nil || graph.pkgTestVars[obj] || !isTrackedAuthorityType(obj.Type()) {
						return failEscape("widened or stored in package var " + id.Name)
					}
					return true
				}
				return failEscape("assigned into non-local destination")
			case *ast.KeyValueExpr:
				if len(stack) < 2 || p.Value != expr {
					return failEscape("key-value expression")
				}
				comp, ok := stack[len(stack)-2].(*ast.CompositeLit)
				if !ok {
					return failEscape("non-composite key-value expression")
				}
				ctv, ok := tInfo.Types[comp]
				kid, okID := p.Key.(*ast.Ident)
				if !ok || !okID || ctv.Type == nil || !isInternalSpyType(ctv.Type) ||
					!isSpyParentField(tInfo.Uses[kid]) || !isStdTBType(tv.Type) {
					return failEscape("stored in non-spyTB.parent composite literal")
				}
				return true
			case *ast.CallExpr:
				if p.Fun == expr {
					return failEscape("invoked as function")
				}
				argIdx := slices.Index(p.Args, expr)
				if argIdx < 0 {
					return failEscape("unknown call child")
				}
				if tInfo.Types[p.Fun].IsType() {
					ptv, ok := tInfo.Types[p]
					if !ok || !isTrackedAuthorityType(ptv.Type) {
						return failEscape("type-converted to " + fmt.Sprint(ptv.Type))
					}
					return true
				}
				var calleeObj types.Object
				if id := resolveExprIdent(p.Fun); id != nil {
					calleeObj = normalizeGraphObj(tInfo.Uses[id])
				}
				if isLiteralTypedNilConversion(expr) {
					return true
				}
				if argIdx == 0 && isStdTBType(tv.Type) && isStandaloneBridgeMethod(calleeObj) {
					return true
				}
				if argIdx == 0 && isTestingTPtr(tv.Type) && isClaimTestingTScope(calleeObj) && inScopeGuardIsolationTest(stack) {
					return true
				}
				ftv, ok := tInfo.Types[p.Fun]
				if !ok || ftv.Type == nil {
					return failEscape("untyped callee")
				}
				instSig, ok := ftv.Type.Underlying().(*types.Signature)
				if !ok {
					return failEscape("non-signature callee")
				}
				hasEllipsis := p.Ellipsis.IsValid()
				instParam, ok := sigParamTypeAt(instSig, argIdx, hasEllipsis)
				if !ok || !isTrackedAuthorityType(instParam) {
					calleeName := "callback"
					if calleeObj != nil {
						calleeName = calleeObj.Name()
					}
					return failEscape("passed to " + calleeName + " parameter of type " + fmt.Sprint(instParam))
				}
				if fnObj, isFn := calleeObj.(*types.Func); isFn {
					origSig := fnObj.Origin().Type().(*types.Signature)
					origParam, ok := sigParamTypeAt(origSig, argIdx, hasEllipsis)
					if !ok || !isTrackedAuthorityType(origParam) {
						return failEscape("passed to generic type parameter of " + fnObj.Name())
					}
				}
				return true
			default:
				return failEscape(fmt.Sprintf("unsupported parent %T", parent))
			}
		})
		if escErr != nil {
			return escErr
		}

		// Pass 3: seal white-box production seams in root runner test files so real *testing.T
		// passed legitimately to MakeFuzz(prop)(t, ...) or standalone bridges (Driver.Replay,
		// Plan.Run, Plan.CheckInit, Step.Exec) can never be extracted back out of T.outerTB,
		// runnerEnv.outerTB, T.env, or searchSession.env or routed as standalone *assay.T
		// into internal runner TB sinks (newRunnerEnv, runMakeFuzzTarget, extractRunIdentity,
		// validateOuterTB) or internal (*T).runTrial* loops.
		isAssayTBNamed := func(t types.Type) bool {
			named, ok := types.Unalias(t).(*types.Named)
			return ok && named.Origin().Obj() != nil && named.Origin().Obj().Pkg() != nil &&
				named.Origin().Obj().Pkg().Path() == assayModulePath && named.Origin().Obj().Name() == "TB"
		}
		isRunnerEnvPtr := func(t types.Type) bool {
			p, ok := types.Unalias(t).(*types.Pointer)
			if !ok {
				return false
			}
			named, ok := types.Unalias(p.Elem()).(*types.Named)
			return ok && named.Origin().Obj() != nil && named.Origin().Obj().Pkg() != nil &&
				named.Origin().Obj().Pkg().Path() == assayModulePath && named.Origin().Obj().Name() == "runnerEnv"
		}
		var p3Stack []ast.Node
		var seamErr error
		ast.Inspect(af, func(n ast.Node) bool {
			if seamErr != nil {
				return false
			}
			if n == nil {
				p3Stack = p3Stack[:len(p3Stack)-1]
				return false
			}
			defer func() {
				p3Stack = append(p3Stack, n)
			}()

			switch x := n.(type) {
			case *ast.Ident:
				uObj := normalizeGraphObj(tInfo.Uses[x])
				if vObj, isVar := uObj.(*types.Var); isVar && !vObj.IsField() &&
					vObj.Pkg() != nil && vObj.Pkg().Path() == assayModulePath && vObj.Name() == "activeCheckScopes" {
					if !inScopeGuardIsolationTest(p3Stack) {
						seamErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) accesses activeCheckScopes outside TestCheckTestingTScopeIsolationAndGuardRaces",
							suitePkgPath, fset.Position(x.Pos()))
						return false
					}
				}
				if isClaimTestingTScope(uObj) && !inScopeGuardIsolationTest(p3Stack) {
					seamErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) invokes claimTestingTScope outside TestCheckTestingTScopeIsolationAndGuardRaces",
						suitePkgPath, fset.Position(x.Pos()))
					return false
				}
				if fnObj, isFn := uObj.(*types.Func); isFn &&
					fnObj.Pkg() != nil && fnObj.Pkg().Path() == assayModulePath &&
					fnObj.Type().(*types.Signature).Recv() != nil {
					switch fnObj.Name() {
					case "runTrialGoroutine", "runTrialLifecycle", "finalizeTrial", "runOneStep", "drainCleanupsRecursive":
						seamErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) references internal trial lifecycle method %s",
							suitePkgPath, fset.Position(x.Pos()), fnObj.Name())
						return false
					}
				}
				if fv, isVar := uObj.(*types.Var); isVar && fv.IsField() {
					ft := types.Unalias(fv.Type())
					if isAssayTBNamed(ft) {
						seamErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) accesses TB-carrying struct field %s",
							suitePkgPath, fset.Position(x.Pos()), fv.Name())
						return false
					}
					if isRunnerEnvPtr(ft) {
						allowedEnvID := false
						if fv.Name() == "env" && len(p3Stack) >= 2 {
							sel, okSel := p3Stack[len(p3Stack)-1].(*ast.SelectorExpr)
							outerSel, okOuter := p3Stack[len(p3Stack)-2].(*ast.SelectorExpr)
							if okSel && okOuter && sel.Sel == x && outerSel.X == sel && outerSel.Sel.Name == "id" {
								allowedEnvID = true
							}
						}
						if !allowedEnvID {
							seamErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) accesses *runnerEnv field %s outside .env.id",
								suitePkgPath, fset.Position(x.Pos()), fv.Name())
							return false
						}
					}
				}
			case *ast.CompositeLit:
				if ctv, ok := tInfo.Types[x]; ok && ctv.Type != nil {
					ct := types.Unalias(ctv.Type)
					if p, isPtr := ct.(*types.Pointer); isPtr {
						ct = types.Unalias(p.Elem())
					}
					if named, isNamed := ct.(*types.Named); isNamed && named.Origin().Obj() != nil &&
						named.Origin().Obj().Pkg() != nil && named.Origin().Obj().Pkg().Path() == assayModulePath {
						switch named.Origin().Obj().Name() {
						case "runnerEnv", "searchSession":
							seamErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) constructs raw %s composite literal",
								suitePkgPath, fset.Position(x.Pos()), named.Origin().Obj().Name())
							return false
						case "T":
							for _, elt := range x.Elts {
								if _, isKV := elt.(*ast.KeyValueExpr); !isKV {
									seamErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) constructs unkeyed assay.T composite literal",
										suitePkgPath, fset.Position(x.Pos()))
									return false
								}
							}
						}
					}
				}
			case *ast.CallExpr:
				if tInfo.Types[x.Fun].IsType() {
					return true
				}
				if id := resolveExprIdent(x.Fun); id != nil {
					if fnObj, isFn := normalizeGraphObj(tInfo.Uses[id]).(*types.Func); isFn &&
						fnObj.Pkg() != nil && fnObj.Pkg().Path() == assayModulePath {
						sig := fnObj.Type().(*types.Signature)
						if sig.Recv() == nil {
							switch fnObj.Name() {
							case "newRunnerEnv", "runMakeFuzzTarget", "extractRunIdentity", "validateOuterTB":
								var arg0Type types.Type
								if len(x.Args) > 0 {
									arg0Type = tInfo.Types[x.Args[0]].Type
								}
								if !isInternalSpyOrPtr(arg0Type) {
									seamErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) passes non-spy %v to internal runner sink %s (want *spyTB or nonExitingTB)",
										suitePkgPath, fset.Position(x.Pos()), arg0Type, fnObj.Name())
									return false
								}
							}
						}
					}
				}
			}
			return true
		})
		if seamErr != nil {
			return seamErr
		}
	}

	// Audit (*spyTB).Context() and (*spyTB).Cleanup() AST bodies directly so Context() is a
	// pure call-free field return and Cleanup() only locks, appends, or panics without ever
	// invoking registered callbacks.
	if spyContextMethodObj != nil {
		ctxDecl := graph.funcDecls[spyContextMethodObj]
		if ctxDecl == nil || ctxDecl.Body == nil {
			return fmt.Errorf("REQ-harn-stratification: missing (*spyTB).Context declaration")
		}
		var ctxBodyErr error
		ast.Inspect(ctxDecl.Body, func(n ast.Node) bool {
			if ctxBodyErr != nil || n == nil {
				return false
			}
			if ce, isCall := n.(*ast.CallExpr); isCall && !tInfo.Types[ce.Fun].IsType() {
				ctxBodyErr = fmt.Errorf("REQ-harn-stratification: (*spyTB).Context (%s) executes call instead of pure field return",
					fset.Position(ce.Pos()))
				return false
			}
			return true
		})
		if ctxBodyErr != nil {
			return ctxBodyErr
		}
	}
	if err := auditSpyCleanupBody(fset, tInfo, spyCleanupRecvName, spyCleanupMethodObj, graph); err != nil {
		return err
	}
	if err := auditSpyTBMethodGraphPurity(
		fset,
		"spyTB",
		suitePkgPath,
		tInfo,
		graph,
		assayTBImplRoots,
		spyCleanupMethodObj,
		spyCleanupsFieldObj,
		spyContextMethodObj,
		spyCtxFieldObj,
	); err != nil {
		return err
	}

	// Confine spyTB.parent accesses strictly to composite-literal initialization in newSpyTB
	// and nil-check / s.parent.TempDir() delegation in (*spyTB).TempDir().
	if spyParentFieldObj != nil {
		for _, fn := range sortedNames {
			af := testOnlyFiles[fn]
			var stack []ast.Node
			var parentErr error
			ast.Inspect(af, func(n ast.Node) bool {
				if parentErr != nil {
					return false
				}
				if n == nil {
					stack = stack[:len(stack)-1]
					return false
				}
				defer func() {
					stack = append(stack, n)
				}()

				id, isID := n.(*ast.Ident)
				if !isID || normalizeGraphObj(tInfo.Uses[id]) != spyParentFieldObj {
					return true
				}

				var enclFn *ast.FuncDecl
				for i := len(stack) - 1; i >= 0; i-- {
					if fd, ok := stack[i].(*ast.FuncDecl); ok {
						enclFn = fd
						break
					}
				}
				failParent := func(reason string) bool {
					parentErr = fmt.Errorf("REQ-harn-stratification: Level-2 test %s (%s) accesses spyTB.parent outside newSpyTB / (*spyTB).TempDir (%s)",
						suitePkgPath, fset.Position(id.Pos()), reason)
					return false
				}
				if enclFn == nil {
					return failParent("package-level access")
				}
				if enclFn.Recv == nil && enclFn.Name.Name == "newSpyTB" {
					if len(stack) >= 2 {
						kv, okKV := stack[len(stack)-1].(*ast.KeyValueExpr)
						comp, okComp := stack[len(stack)-2].(*ast.CompositeLit)
						if okKV && okComp && kv.Key == id && isCanonicalSpyNamed(tInfo.Types[comp].Type) {
							return true
						}
					}
					return failParent("non-initializer access in newSpyTB")
				}
				if enclFn.Recv != nil && enclFn.Name.Name == "TempDir" {
					fnObj, _ := normalizeGraphObj(tInfo.Defs[enclFn.Name]).(*types.Func)
					var recvType types.Type
					if fnObj != nil && fnObj.Type().(*types.Signature).Recv() != nil {
						recvType = fnObj.Type().(*types.Signature).Recv().Type()
					}
					if p, isPtr := recvType.(*types.Pointer); isPtr && isCanonicalSpyNamed(p.Elem()) && len(stack) >= 2 {
						sel, okSel := stack[len(stack)-1].(*ast.SelectorExpr)
						if !okSel || sel.Sel != id {
							return failParent("unexpected selector in (*spyTB).TempDir")
						}
						switch outer := stack[len(stack)-2].(type) {
						case *ast.BinaryExpr:
							if outer.Op == token.EQL || outer.Op == token.NEQ {
								return true
							}
						case *ast.SelectorExpr:
							if outer.X == sel && outer.Sel.Name == "TempDir" && len(stack) >= 3 {
								if ce, okCall := stack[len(stack)-3].(*ast.CallExpr); okCall && ce.Fun == outer && len(ce.Args) == 0 {
									return true
								}
							}
						}
					}
				}
				return failParent("forbidden enclosing function " + enclFn.Name.Name)
			})
			if parentErr != nil {
				return parentErr
			}
		}
	}

	return nil
}

func auditModuleCorpus(stdImp types.Importer, corpus *moduleCorpusSnapshot) error {
	// 1. go.mod, go.sum, vendor, nested go.mod, and Apache-2.0 LICENSE checks.
	if corpus.hasGoSum {
		return fmt.Errorf("REQ-arch-packages: unexpected go.sum file in zero-dependency module")
	}
	if corpus.hasVendor {
		return fmt.Errorf("REQ-arch-packages: unexpected vendor/ directory in zero-dependency module")
	}
	if len(corpus.nestedGoMods) > 0 {
		return fmt.Errorf("REQ-arch-packages: unexpected nested go.mod directories %v in single-module repository",
			corpus.nestedGoMods)
	}
	var sawModule, sawGoVer bool
	for _, rawLine := range strings.Split(corpus.goModText, "\n") {
		line := strings.TrimSpace(rawLine)
		if idx := strings.Index(line, "//"); idx >= 0 {
			line = strings.TrimSpace(line[:idx])
		}
		if line == "" {
			continue
		}
		fields := strings.Fields(line)
		switch fields[0] {
		case "module":
			if len(fields) != 2 || fields[1] != assayModulePath {
				return fmt.Errorf("REQ-arch-packages: go.mod module = %q, want %q", line, "module "+assayModulePath)
			}
			sawModule = true
		case "go":
			if len(fields) != 2 {
				return fmt.Errorf("REQ-arch-packages: malformed go directive %q", line)
			}
			parts := strings.Split(fields[1], ".")
			if len(parts) < 2 {
				return fmt.Errorf("REQ-arch-packages: malformed go version %q", fields[1])
			}
			maj, err1 := strconv.Atoi(parts[0])
			minV, err2 := strconv.Atoi(parts[1])
			if err1 != nil || err2 != nil || (maj < 1 || (maj == 1 && minV < 25)) {
				return fmt.Errorf("REQ-arch-packages: go version %q < 1.25", fields[1])
			}
			sawGoVer = true
		default:
			return fmt.Errorf("REQ-arch-packages: forbidden go.mod directive %q (zero external dependencies allowed)", line)
		}
	}
	if !sawModule || !sawGoVer {
		return fmt.Errorf("REQ-arch-packages: go.mod missing module or go directive")
	}
	if !strings.Contains(corpus.license, "Apache License") || !strings.Contains(corpus.license, "Version 2.0") {
		return fmt.Errorf("REQ-arch-packages: LICENSE missing Apache License, Version 2.0 text")
	}
	if !strings.Contains(corpus.license, "Copyright 2026 Great Lion Technologies") || strings.Contains(corpus.license, "[yyyy]") {
		return fmt.Errorf("REQ-arch-packages: LICENSE missing filled Copyright 2026 Great Lion Technologies notice")
	}

	// 2. Exact package set, zero non-test harness packages, strict DAG, closed production stdlib allowlist,
	//    and canonical 5-file test layout.
	wantPkgs := []string{assayModulePath, lawPkgPath, irPkgPath, ctPkgPath, shrinkPkgPath}
	slices.Sort(wantPkgs)
	var gotPkgs []string
	for k := range corpus.pkgs {
		gotPkgs = append(gotPkgs, k)
	}
	slices.Sort(gotPkgs)
	if !slices.Equal(gotPkgs, wantPkgs) {
		return fmt.Errorf("REQ-arch-packages/REQ-harn-stratification: module packages = %v, want exact %v", gotPkgs, wantPkgs)
	}

	allowedInModProd := map[string][]string{
		irPkgPath:       {},
		ctPkgPath:       {irPkgPath},
		shrinkPkgPath:   {irPkgPath},
		assayModulePath: {irPkgPath, ctPkgPath, shrinkPkgPath},
		lawPkgPath:      {assayModulePath},
	}
	allowedInModTests := map[string][]string{
		irPkgPath:       {},
		ctPkgPath:       {irPkgPath},
		shrinkPkgPath:   {irPkgPath, ctPkgPath},
		assayModulePath: {irPkgPath, ctPkgPath, shrinkPkgPath},
		lawPkgPath:      {assayModulePath},
	}
	allowedInModXTests := map[string][]string{
		irPkgPath:       {},
		ctPkgPath:       {},
		shrinkPkgPath:   {},
		assayModulePath: {},
		lawPkgPath:      {assayModulePath},
	}
	pkgBasePrefix := map[string]string{
		assayModulePath: "assay",
		lawPkgPath:      "law",
		irPkgPath:       "ir",
		ctPkgPath:       "choicetree",
		shrinkPkgPath:   "shrink",
	}

	allowedPureProdStdlib := map[string]bool{
		"bytes": true, "cmp": true, "compress/flate": true, "context": true,
		"crypto/sha256": true, "encoding/base64": true, "encoding/binary": true,
		"encoding/hex": true, "errors": true, "fmt": true, "io": true, "maps": true,
		"math": true, "math/bits": true, "math/rand/v2": true, "reflect": true,
		"runtime": true, "slices": true, "sort": true, "strconv": true,
		"strings": true, "sync": true, "sync/atomic": true, "unicode": true,
		"unicode/utf8": true, "weak": true,
	}
	allowedRootOnlyProdStdlib := map[string]bool{
		"crypto/rand": true, "os": true, "path/filepath": true, "runtime/debug": true, "testing": true,
	}
	allowedTestOnlyStdlib := map[string]bool{
		"go/ast": true, "go/doc": true, "go/doc/comment": true,
		"go/importer": true, "go/parser": true,
		"go/token": true, "go/types": true, "io/fs": true,
		"regexp": true, "testing/synctest": true,
	}

	checkImportSet := func(pkgPath, phase string, imps, allowedMod []string) error {
		for _, imp := range imps {
			if imp == "C" {
				return fmt.Errorf("REQ-arch-purity: %s (%s) uses cgo", pkgPath, phase)
			}
			if imp == "unsafe" {
				return fmt.Errorf("REQ-arch-purity/REQ-harn-stratification: %s (%s) imports forbidden package \"unsafe\"",
					pkgPath, phase)
			}
			if imp == assayModulePath || strings.HasPrefix(imp, assayModulePath+"/") {
				if phase == "xtest" && imp == pkgPath {
					continue
				}
				if !slices.Contains(allowedMod, imp) {
					return fmt.Errorf("REQ-arch-packages/REQ-harn-stratification: %s (%s) imports disallowed in-module package %q (allowed: %v)",
						pkgPath, phase, imp, allowedMod)
				}
				continue
			}
			if strings.Contains(imp, ".") {
				return fmt.Errorf("REQ-arch-packages: %s (%s) imports external non-stdlib package %q", pkgPath, phase, imp)
			}
			if phase == "prod" {
				if !allowedPureProdStdlib[imp] && !(pkgPath == assayModulePath && allowedRootOnlyProdStdlib[imp]) {
					return fmt.Errorf("REQ-arch-purity: production package %s imports disallowed stdlib package %q",
						pkgPath, imp)
				}
			} else if !allowedPureProdStdlib[imp] && !allowedRootOnlyProdStdlib[imp] && !allowedTestOnlyStdlib[imp] {
				return fmt.Errorf("REQ-harn-stratification: %s (%s) imports disallowed stdlib package %q",
					pkgPath, phase, imp)
			}
		}
		return nil
	}

	auditASTSoundness := func(pkgPath, phase string, files map[string]*ast.File) error {
		names := make([]string, 0, len(files))
		for fn := range files {
			names = append(names, fn)
		}
		slices.Sort(names)
		for _, fn := range names {
			af := files[fn]
			for _, cg := range af.Comments {
				for _, c := range cg.List {
					for _, rawLine := range strings.Split(c.Text, "\n") {
						trimmed := strings.TrimSpace(rawLine)
						if strings.HasPrefix(trimmed, "//go:") && trimmed != "//go:noinline" {
							return fmt.Errorf("REQ-arch-purity/REQ-harn-stratification: %s (%s/%s) contains forbidden compiler directive %q",
								pkgPath, phase, fn, trimmed)
						}
					}
				}
			}
			for _, decl := range af.Decls {
				if fd, ok := decl.(*ast.FuncDecl); ok && fd.Body == nil {
					return fmt.Errorf("REQ-arch-purity/REQ-harn-stratification: %s (%s/%s) declares forbidden bodyless function stub %s",
						pkgPath, phase, fn, fd.Name.Name)
				}
			}
		}
		return nil
	}

	for _, pkgPath := range wantPkgs {
		p := corpus.pkgs[pkgPath]
		if len(p.prodFiles) == 0 {
			return fmt.Errorf("REQ-harn-stratification: %s has zero production files (test-only package)", pkgPath)
		}
		prodImps, err := extractASTImports(p.prodFiles)
		if err != nil {
			return err
		}
		testImps, err := extractASTImports(p.testFiles)
		if err != nil {
			return err
		}
		xtestImps, err := extractASTImports(p.xtestFiles)
		if err != nil {
			return err
		}
		if err := checkImportSet(pkgPath, "prod", prodImps, allowedInModProd[pkgPath]); err != nil {
			return err
		}
		if err := checkImportSet(pkgPath, "test", testImps, allowedInModTests[pkgPath]); err != nil {
			return err
		}
		if err := checkImportSet(pkgPath, "xtest", xtestImps, allowedInModXTests[pkgPath]); err != nil {
			return err
		}
		if err := auditASTSoundness(pkgPath, "prod", p.prodFiles); err != nil {
			return err
		}
		if err := auditASTSoundness(pkgPath, "test", p.testFiles); err != nil {
			return err
		}
		if err := auditASTSoundness(pkgPath, "xtest", p.xtestFiles); err != nil {
			return err
		}
		if pkgPath == lawPkgPath && len(p.testFiles) > 0 {
			return fmt.Errorf("REQ-harn-stratification: assay/law tests must live strictly in external package law_test, found internal test files %v",
				p.testFiles)
		}
		if _, inInternalTest := p.testFiles["example_test.go"]; inInternalTest {
			return fmt.Errorf("REQ-harn-stratification: %s/example_test.go must live in external _test package, not internal package %s",
				pkgPath, p.prodPkgName)
		}
		if _, inXTest := p.xtestFiles["example_test.go"]; inXTest && pkgPath != assayModulePath && pkgPath != lawPkgPath {
			return fmt.Errorf("REQ-harn-stratification: internal package %s must not declare example_test.go", pkgPath)
		}

		// Canonical 5-file test layout (+ optional bench_test.go and public external example_test.go).
		base := pkgBasePrefix[pkgPath]
		requiredTests := []string{
			base + "_contracts_test.go",
			base + "_faults_test.go",
			base + "_harness_test.go",
			base + "_laws_test.go",
			base + "_models_test.go",
		}
		allTestNames := make([]string, 0, len(p.testFiles)+len(p.xtestFiles))
		for fn := range p.testFiles {
			allTestNames = append(allTestNames, fn)
		}
		for fn := range p.xtestFiles {
			allTestNames = append(allTestNames, fn)
		}
		slices.Sort(allTestNames)
		filteredTests := make([]string, 0, len(allTestNames))
		for _, fn := range allTestNames {
			if fn == "bench_test.go" {
				continue
			}
			if fn == "example_test.go" && (pkgPath == assayModulePath || pkgPath == lawPkgPath) {
				continue
			}
			filteredTests = append(filteredTests, fn)
		}
		if !slices.Equal(filteredTests, requiredTests) {
			return fmt.Errorf("REQ-harn-stratification: %s test files (excluding bench_test.go) = %v, want canonical %v",
				pkgPath, filteredTests, requiredTests)
		}
	}

	// 3. Topological go/types type-checking across all 5 production packages.
	topoOrder, checkedProd, prodInfos, err := typecheckCorpusProd(stdImp, corpus)
	if err != nil {
		return err
	}

	// 4. Production static and runtime purity AST + types.Info audit.
	allowedOSUses := map[string]bool{
		"LookupEnv": true, "MkdirTemp": true, "RemoveAll": true, "Stderr": true,
	}
	allowedRandV2PkgUses := map[string]bool{
		"New": true, "NewPCG": true, "PCG": true, "Rand": true,
	}
	allowedSyncPkgUses := map[string]bool{
		"Mutex": true,
	}
	allowedContextPkgUses := map[string]bool{
		"Background": true, "CancelFunc": true, "Context": true, "WithCancel": true,
	}
	allowedFmtPkgUses := map[string]bool{
		"Fprintf": true, "GoStringer": true, "Sprintf": true, "Sprintln": true, "Stringer": true,
	}
	allowedRuntimePkgUses := map[string]bool{
		"Callers": true, "CallersFrames": true, "Frame": true, "Frames": true,
		"FuncForPC": true, "Goexit": true, "KeepAlive": true,
	}
	stdSyncPkg, err := stdImp.Import("sync")
	if err != nil {
		return fmt.Errorf("import stdlib sync: %w", err)
	}
	syncMutexType := stdSyncPkg.Scope().Lookup("Mutex").Type()
	wantActiveMapType := types.NewMap(types.Universe.Lookup("any").Type(), types.NewStruct(nil, nil))
	isAllowedCheckScopeGuardVar := func(vObj types.Object) bool {
		v, ok := vObj.(*types.Var)
		if !ok || v == nil {
			return false
		}
		named, ok := types.Unalias(v.Type()).(*types.Named)
		if !ok || named.Origin().Obj() == nil || named.Origin().Obj().IsAlias() || named.TypeParams() != nil {
			return false
		}
		obj := named.Origin().Obj()
		if obj.Pkg() == nil || obj.Pkg().Path() != assayModulePath || obj.Name() != "checkScopeGuard" {
			return false
		}
		st, ok := named.Underlying().(*types.Struct)
		if !ok || st.NumFields() != 2 {
			return false
		}
		if st.Field(0).Embedded() || st.Field(0).Name() != "mu" || !types.Identical(st.Field(0).Type(), syncMutexType) || st.Tag(0) != "" {
			return false
		}
		if st.Field(1).Embedded() || st.Field(1).Name() != "active" || !types.Identical(st.Field(1).Type(), wantActiveMapType) || st.Tag(1) != "" {
			return false
		}
		if types.NewMethodSet(named).Len() != 0 {
			return false
		}
		ptrMSet := types.NewMethodSet(types.NewPointer(named))
		if ptrMSet.Len() != 2 {
			return false
		}
		gotMethods := []string{ptrMSet.At(0).Obj().Name(), ptrMSet.At(1).Obj().Name()}
		slices.Sort(gotMethods)
		return gotMethods[0] == "claim" && gotMethods[1] == "release"
	}

	auditCheckScopeClaimOrder := func(fn *ast.FuncDecl, info *types.Info) error {
		fnName := fn.Name.Name
		var (
			outerTBParamObj types.Object
			nilParamLabels  map[types.Object]string
			genValidObj     types.Object
			wantSteps       []string
		)
		switch fnName {
		case "Check":
			if fn.Body == nil || fn.Type.Params == nil || len(fn.Type.Params.List) < 2 ||
				len(fn.Type.Params.List[0].Names) == 0 || len(fn.Type.Params.List[1].Names) == 0 {
				return fmt.Errorf("REQ-run-entrypoints: Check missing outer TB/prop parameters or body")
			}
			outerTBParamObj = info.Defs[fn.Type.Params.List[0].Names[0]]
			propParamObj := info.Defs[fn.Type.Params.List[1].Names[0]]
			nilParamLabels = map[types.Object]string{propParamObj: "prop==nil"}
			wantSteps = []string{
				"validateOuterTB",
				"prop==nil",
				"applyRunOptions",
				"claimTestingTScope",
				"extractRunIdentity",
				"resolveRunConfig",
			}
		case "AssertShrinks":
			if fn.Body == nil || fn.Type.Params == nil || len(fn.Type.Params.List) < 4 ||
				len(fn.Type.Params.List[0].Names) == 0 || len(fn.Type.Params.List[1].Names) == 0 ||
				len(fn.Type.Params.List[2].Names) == 0 || len(fn.Type.Params.List[3].Names) == 0 {
				return fmt.Errorf("REQ-run-entrypoints: AssertShrinks missing outer TB/gen/fault/minimal parameters or body")
			}
			outerTBParamObj = info.Defs[fn.Type.Params.List[0].Names[0]]
			genValidObj = info.Defs[fn.Type.Params.List[1].Names[0]]
			faultParamObj := info.Defs[fn.Type.Params.List[2].Names[0]]
			minParamObj := info.Defs[fn.Type.Params.List[3].Names[0]]
			nilParamLabels = map[types.Object]string{
				faultParamObj: "fault==nil",
				minParamObj:   "minimal==nil",
			}
			wantSteps = []string{
				"validateOuterTB",
				"!gen.valid()",
				"fault==nil",
				"minimal==nil",
				"applyRunOptions",
				"claimTestingTScope",
				"extractRunIdentity",
				"resolveRunConfig",
			}
		default:
			return fmt.Errorf("REQ-run-entrypoints: unexpected entrypoint %s", fnName)
		}
		nilObj := types.Universe.Lookup("nil")
		hasTopLevelPanic := func(block *ast.BlockStmt) bool {
			for _, bs := range block.List {
				if es, okES := bs.(*ast.ExprStmt); okES {
					if pce, okCE := es.X.(*ast.CallExpr); okCE {
						if pid := resolveExprIdent(pce.Fun); pid != nil && info.Uses[pid] == types.Universe.Lookup("panic") {
							return true
						}
					}
				}
			}
			return false
		}
		var gotSteps []string
		recordCall := func(ce *ast.CallExpr, inAssign bool) {
			id := resolveExprIdent(ce.Fun)
			if id == nil {
				return
			}
			switch id.Name {
			case "claimTestingTScope":
				if inAssign || ce.Ellipsis.IsValid() || len(ce.Args) != 1 {
					gotSteps = append(gotSteps, "claimTestingTScope(wrong-shape)")
					return
				}
				if argID := resolveExprIdent(ce.Args[0]); argID != nil && outerTBParamObj != nil && info.Uses[argID] == outerTBParamObj {
					gotSteps = append(gotSteps, "claimTestingTScope")
					return
				}
				gotSteps = append(gotSteps, "claimTestingTScope(wrong-arg)")
			case "validateOuterTB":
				if inAssign || len(ce.Args) < 1 {
					gotSteps = append(gotSteps, "validateOuterTB(wrong-shape)")
					return
				}
				if argID := resolveExprIdent(ce.Args[0]); argID != nil && outerTBParamObj != nil && info.Uses[argID] == outerTBParamObj {
					gotSteps = append(gotSteps, "validateOuterTB")
					return
				}
				gotSteps = append(gotSteps, "validateOuterTB(wrong-arg)")
			case "applyRunOptions", "extractRunIdentity", "resolveRunConfig":
				if !inAssign {
					gotSteps = append(gotSteps, id.Name+"(unassigned)")
					return
				}
				gotSteps = append(gotSteps, id.Name)
			}
		}
		for _, stmt := range fn.Body.List {
			switch s := stmt.(type) {
			case *ast.ExprStmt:
				if ce, ok := s.X.(*ast.CallExpr); ok {
					recordCall(ce, false)
				}
			case *ast.AssignStmt:
				for _, rhs := range s.Rhs {
					if ce, ok := rhs.(*ast.CallExpr); ok {
						recordCall(ce, true)
					}
				}
			case *ast.IfStmt:
				if s.Init == nil && s.Else == nil && s.Body != nil && hasTopLevelPanic(s.Body) {
					switch cond := s.Cond.(type) {
					case *ast.BinaryExpr:
						if cond.Op == token.EQL {
							idX := resolveExprIdent(cond.X)
							idY := resolveExprIdent(cond.Y)
							if idX != nil && idY != nil && info.Uses[idY] == nilObj {
								if stepLbl, ok := nilParamLabels[info.Uses[idX]]; ok {
									gotSteps = append(gotSteps, stepLbl)
								}
							}
						}
					case *ast.UnaryExpr:
						if cond.Op == token.NOT && genValidObj != nil {
							if vce, okCE := cond.X.(*ast.CallExpr); okCE && len(vce.Args) == 0 {
								if sel, okSel := vce.Fun.(*ast.SelectorExpr); okSel && sel.Sel.Name == "valid" {
									if recvID := resolveExprIdent(sel.X); recvID != nil && info.Uses[recvID] == genValidObj {
										gotSteps = append(gotSteps, "!gen.valid()")
									}
								}
							}
						}
					}
				}
			}
		}
		if !slices.Equal(gotSteps, wantSteps) {
			return fmt.Errorf("REQ-run-entrypoints: %s prologue steps = %v, want %v", fnName, gotSteps, wantSteps)
		}
		claimRefsInFn := 0
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			if id, ok := n.(*ast.Ident); ok && id.Name == "claimTestingTScope" && info.Uses[id] != nil {
				claimRefsInFn++
			}
			return true
		})
		if claimRefsInFn != 1 {
			return fmt.Errorf("REQ-run-entrypoints: %s references claimTestingTScope %d times, want 1", fnName, claimRefsInFn)
		}
		return nil
	}

	sawCheckDecl := false
	sawAssertShrinksDecl := false
	var activeCheckScopesObj types.Object
	for _, pkgPath := range topoOrder {
		p := corpus.pkgs[pkgPath]
		info := prodInfos[pkgPath]
		for fileName, af := range p.prodFiles {
			for _, decl := range af.Decls {
				switch d := decl.(type) {
				case *ast.FuncDecl:
					if d.Recv == nil && d.Name.Name == "init" {
						return fmt.Errorf("REQ-arch-purity: %s/%s declares forbidden init() function", pkgPath, fileName)
					}
					if pkgPath == assayModulePath && fileName == "runner.go" && d.Recv == nil &&
						(d.Name.Name == "Check" || d.Name.Name == "AssertShrinks") {
						if d.Name.Name == "Check" {
							sawCheckDecl = true
						} else {
							sawAssertShrinksDecl = true
						}
						if err := auditCheckScopeClaimOrder(d, info); err != nil {
							return err
						}
					}
				case *ast.GenDecl:
					if d.Tok == token.VAR {
						for _, spec := range d.Specs {
							vs, ok := spec.(*ast.ValueSpec)
							if !ok {
								continue
							}
							for _, nameIdent := range vs.Names {
								if nameIdent.Name == "_" {
									continue
								}
								if pkgPath == assayModulePath && fileName == "runner.go" &&
									len(vs.Names) == 1 && nameIdent.Name == "activeCheckScopes" &&
									len(vs.Values) == 0 && isAllowedCheckScopeGuardVar(info.Defs[nameIdent]) {
									activeCheckScopesObj = info.Defs[nameIdent]
									continue
								}
								return fmt.Errorf("REQ-arch-purity: %s/%s declares non-blank package-level var %q",
									pkgPath, fileName, nameIdent.Name)
							}
							for _, valExpr := range vs.Values {
								var callErr error
								ast.Inspect(valExpr, func(n ast.Node) bool {
									ce, ok := n.(*ast.CallExpr)
									if !ok || info.Types[ce.Fun].IsType() {
										return true
									}
									pos := corpus.fset.Position(ce.Pos())
									callErr = fmt.Errorf("REQ-arch-purity: %s/%s executes function call inside package-level blank var initializer at %s",
										pkgPath, fileName, pos)
									return false
								})
								if callErr != nil {
									return callErr
								}
							}
						}
					}
				}
			}
		}
		for id, obj := range info.Uses {
			if obj == nil || obj.Pkg() == nil {
				continue
			}
			opkg := obj.Pkg().Path()
			oname := obj.Name()
			atPkgScope := obj.Parent() == obj.Pkg().Scope()
			pos := corpus.fset.Position(id.Pos())
			switch opkg {
			case "testing":
				if atPkgScope {
					if !(pkgPath == assayModulePath && oname == "T") {
						return fmt.Errorf("REQ-arch-purity: %s references disallowed testing.%s at %s", pkgPath, oname, pos)
					}
				} else if !(pkgPath == assayModulePath && oname == "Helper") {
					return fmt.Errorf("REQ-arch-purity: %s references disallowed testing member %s at %s", pkgPath, oname, pos)
				}
			case "os":
				if !(pkgPath == assayModulePath && atPkgScope && allowedOSUses[oname]) {
					return fmt.Errorf("REQ-arch-purity: %s references disallowed os.%s at %s", pkgPath, oname, pos)
				}
			case "path/filepath":
				if !(pkgPath == assayModulePath && atPkgScope && oname == "Base") {
					return fmt.Errorf("REQ-arch-purity: %s references disallowed filepath.%s at %s", pkgPath, oname, pos)
				}
			case "crypto/rand":
				if !(pkgPath == assayModulePath && atPkgScope && oname == "Read") {
					return fmt.Errorf("REQ-arch-purity: %s references disallowed crypto/rand.%s at %s", pkgPath, oname, pos)
				}
			case "math/rand/v2":
				if atPkgScope && !allowedRandV2PkgUses[oname] {
					return fmt.Errorf("REQ-arch-purity: %s calls process-global math/rand/v2.%s at %s", pkgPath, oname, pos)
				}
			case "sync":
				if atPkgScope && !allowedSyncPkgUses[oname] {
					return fmt.Errorf("REQ-arch-purity: %s references disallowed sync.%s at %s", pkgPath, oname, pos)
				}
			case "context":
				if atPkgScope && !allowedContextPkgUses[oname] {
					return fmt.Errorf("REQ-arch-purity: %s references disallowed context.%s at %s", pkgPath, oname, pos)
				}
			case "fmt":
				if atPkgScope && !allowedFmtPkgUses[oname] {
					return fmt.Errorf("REQ-arch-purity: %s references disallowed fmt.%s at %s", pkgPath, oname, pos)
				}
			case "runtime":
				if atPkgScope && !allowedRuntimePkgUses[oname] {
					return fmt.Errorf("REQ-arch-purity: %s references disallowed runtime.%s at %s", pkgPath, oname, pos)
				}
			case "runtime/debug":
				if atPkgScope {
					if !(pkgPath == assayModulePath && (oname == "BuildInfo" || oname == "ReadBuildInfo")) {
						return fmt.Errorf("REQ-arch-purity: %s references disallowed runtime/debug.%s at %s", pkgPath, oname, pos)
					}
				} else if !(pkgPath == assayModulePath && oname == "Path") {
					return fmt.Errorf("REQ-arch-purity: %s references disallowed runtime/debug member %s at %s", pkgPath, oname, pos)
				}
			case "errors":
				if atPkgScope && (oname == "New" || oname == "Join") {
					return fmt.Errorf("REQ-arch-purity: %s calls errors.%s at %s", pkgPath, oname, pos)
				}
			}
		}
	}
	if !sawCheckDecl || !sawAssertShrinksDecl {
		return fmt.Errorf("REQ-run-entrypoints: missing Check or AssertShrinks declaration in %s/runner.go", assayModulePath)
	}
	if activeCheckScopesObj == nil {
		return fmt.Errorf("REQ-run-entrypoints: missing activeCheckScopes declaration in %s/runner.go", assayModulePath)
	}
	{
		assayProd := corpus.pkgs[assayModulePath].prodFiles
		assayInfo := prodInfos[assayModulePath]
		activeVarUses := 0
		claimFnUses := 0
		for fileName, af := range assayProd {
			for _, decl := range af.Decls {
				curFnName := ""
				if fd, isFD := decl.(*ast.FuncDecl); isFD && fd.Recv == nil {
					curFnName = fd.Name.Name
				}
				var scopeUseErr error
				ast.Inspect(decl, func(n ast.Node) bool {
					if scopeUseErr != nil || n == nil {
						return false
					}
					id, isID := n.(*ast.Ident)
					if !isID {
						return true
					}
					u := assayInfo.Uses[id]
					if u == nil {
						return true
					}
					if u == activeCheckScopesObj {
						if fileName != "runner.go" || curFnName != "claimTestingTScope" {
							scopeUseErr = fmt.Errorf("REQ-arch-purity: %s/%s references activeCheckScopes outside runner.go claimTestingTScope (%s)",
								assayModulePath, fileName, corpus.fset.Position(id.Pos()))
							return false
						}
						activeVarUses++
					} else if fnObj, isFn := u.(*types.Func); isFn && fnObj.Pkg() != nil &&
						fnObj.Pkg().Path() == assayModulePath && fnObj.Type().(*types.Signature).Recv() == nil &&
						fnObj.Name() == "claimTestingTScope" {
						if fileName != "runner.go" || (curFnName != "Check" && curFnName != "AssertShrinks") {
							scopeUseErr = fmt.Errorf("REQ-run-entrypoints: %s/%s references claimTestingTScope outside runner.go Check/AssertShrinks (%s)",
								assayModulePath, fileName, corpus.fset.Position(id.Pos()))
							return false
						}
						claimFnUses++
					}
					return true
				})
				if scopeUseErr != nil {
					return scopeUseErr
				}
			}
		}
		if activeVarUses != 1 || claimFnUses != 2 {
			return fmt.Errorf("REQ-arch-purity: runner.go scope-guard use counts = (activeCheckScopes=%d, claimTestingTScope=%d), want (1, 2)",
				activeVarUses, claimFnUses)
		}
	}

	// 5 & 6. Full exported surface, struct/method closure, TB/*T/Stats, 12-interface Option subtyping/constructors/consumers,
	//        and Driver/Operation model isolation.
	if err := auditAssayAndLawStaticSurfaces(stdImp, checkedProd); err != nil {
		return err
	}

	// 7. Consolidated two-suite (internal test + external xtest) stratification proof:
	//    harness self-test transitive call-graph isolation & spyTB outer-authority enforcement.
	stdTestingPkg, err := stdImp.Import("testing")
	if err != nil {
		return fmt.Errorf("import stdlib testing: %w", err)
	}
	stdContextPkg, err := stdImp.Import("context")
	if err != nil {
		return fmt.Errorf("import stdlib context: %w", err)
	}
	stdTestingTBNamedType := stdTestingPkg.Scope().Lookup("TB").Type()
	stdTestingTBIface := stdTestingTBNamedType.Underlying().(*types.Interface)
	stdContextNamedType := stdContextPkg.Scope().Lookup("Context").Type()
	tbNamedType := checkedProd[assayModulePath].Scope().Lookup("TB").Type()
	assayTBIface := tbNamedType.Underlying().(*types.Interface)

	allowedSpyExportedMethods := make(map[string]bool, assayTBIface.NumMethods()+2)
	for i := 0; i < assayTBIface.NumMethods(); i++ {
		allowedSpyExportedMethods[assayTBIface.Method(i).Name()] = true
	}
	allowedSpyExportedMethods["SkipNow"] = true
	allowedSpyExportedMethods["Skipped"] = true

	// Restrict test-suite reflect usage to read-only inspection: forbid spelling reflect.Value
	// as a type, forbid any compound carrier or generic instantiation containing reflect.Value,
	// and confine every reflect.ValueOf(x) expression strictly to local := / var bindings of
	// exact type reflect.Value (or _) and immediate calls to {.Float, .IsValid, .Kind, .Pointer}
	// so reflect.Value can never widen to any/structural interfaces or escape.
	allowedTestReflectPkgUses := map[string]bool{
		"DeepEqual": true, "Float32": true, "Float64": true,
		"Kind": true, "Type": true, "TypeFor": true, "TypeOf": true,
		"ValueOf": true,
	}
	allowedTestReflectValueMethods := map[string]bool{
		"Float": true, "IsValid": true, "Kind": true, "Pointer": true,
	}
	allowedTestRuntimePkgUses := map[string]bool{
		"Caller": true, "Callers": true, "CallersFrames": true,
		"Frame": true, "Frames": true, "FuncForPC": true,
		"GC": true, "Goexit": true, "Gosched": true, "KeepAlive": true,
		"MemStats": true, "ReadMemStats": true,
	}
	allowedTestContextPkgUses := map[string]bool{
		"Background": true, "CancelFunc": true, "Context": true,
		"WithCancel": true, "WithValue": true,
	}
	isReflectValueNamed := func(t types.Type) bool {
		if t == nil {
			return false
		}
		named, ok := types.Unalias(t).(*types.Named)
		return ok && named.Origin().Obj() != nil && named.Origin().Obj().Pkg() != nil &&
			named.Origin().Obj().Pkg().Path() == "reflect" && named.Origin().Obj().Name() == "Value"
	}
	var typeContainsReflectValueCompound func(t types.Type, seen map[types.Type]bool) bool
	slotHasReflectValue := func(u types.Type, seen map[types.Type]bool) bool {
		return isReflectValueNamed(u) || typeContainsReflectValueCompound(u, seen)
	}
	typeContainsReflectValueCompound = func(t types.Type, seen map[types.Type]bool) bool {
		if t == nil || t == types.Typ[types.Invalid] || t == types.Typ[types.UntypedNil] || seen[t] {
			return false
		}
		if isReflectValueNamed(t) {
			return false
		}
		seen[t] = true
		switch tt := t.(type) {
		case *types.TypeParam:
			return slotHasReflectValue(tt.Constraint(), seen)
		case *types.Union:
			for i := 0; i < tt.Len(); i++ {
				if slotHasReflectValue(tt.Term(i).Type(), seen) {
					return true
				}
			}
			return false
		case *types.Tuple:
			for i := 0; i < tt.Len(); i++ {
				if slotHasReflectValue(tt.At(i).Type(), seen) {
					return true
				}
			}
			return false
		case *types.Alias:
			if targs := tt.TypeArgs(); targs != nil {
				for i := 0; i < targs.Len(); i++ {
					if slotHasReflectValue(targs.At(i), seen) {
						return true
					}
				}
			}
			return typeContainsReflectValueCompound(types.Unalias(tt), seen)
		case *types.Named:
			if targs := tt.TypeArgs(); targs != nil {
				for i := 0; i < targs.Len(); i++ {
					if slotHasReflectValue(targs.At(i), seen) {
						return true
					}
				}
			}
			if obj := tt.Origin().Obj(); obj != nil && obj.Pkg() != nil && !isInModulePkgPath(obj.Pkg().Path()) {
				return false
			}
			return typeContainsReflectValueCompound(tt.Underlying(), seen)
		case *types.Pointer:
			return slotHasReflectValue(tt.Elem(), seen)
		case *types.Slice:
			return slotHasReflectValue(tt.Elem(), seen)
		case *types.Array:
			return slotHasReflectValue(tt.Elem(), seen)
		case *types.Chan:
			return slotHasReflectValue(tt.Elem(), seen)
		case *types.Map:
			return slotHasReflectValue(tt.Key(), seen) || slotHasReflectValue(tt.Elem(), seen)
		case *types.Struct:
			for i := 0; i < tt.NumFields(); i++ {
				if slotHasReflectValue(tt.Field(i).Type(), seen) {
					return true
				}
			}
			return false
		case *types.Signature:
			for i := 0; i < tt.Params().Len(); i++ {
				if slotHasReflectValue(tt.Params().At(i).Type(), seen) {
					return true
				}
			}
			for i := 0; i < tt.Results().Len(); i++ {
				if slotHasReflectValue(tt.Results().At(i).Type(), seen) {
					return true
				}
			}
			return false
		case *types.Interface:
			for i := 0; i < tt.NumMethods(); i++ {
				if slotHasReflectValue(tt.Method(i).Type(), seen) {
					return true
				}
			}
			for i := 0; i < tt.NumEmbeddeds(); i++ {
				if slotHasReflectValue(tt.EmbeddedType(i), seen) {
					return true
				}
			}
			return false
		default:
			return false
		}
	}

	auditTestSuiteReflectPurity := func(suitePkgPath string, testOnlyFiles map[string]*ast.File, tInfo *types.Info) error {
		names := make([]string, 0, len(testOnlyFiles))
		for fn := range testOnlyFiles {
			names = append(names, fn)
		}
		slices.Sort(names)
		isImportedPkgScopeVar := func(obj types.Object) (*types.Var, bool) {
			v, ok := normalizeGraphObj(obj).(*types.Var)
			if !ok || v.IsField() || v.Pkg() == nil || v.Parent() != v.Pkg().Scope() {
				return nil, false
			}
			if v.Pkg().Path() == suitePkgPath {
				return nil, false
			}
			return v, true
		}
		checkNoImportedVarTarget := func(target ast.Node, opDesc string) error {
			var mutErr error
			ast.Inspect(target, func(n ast.Node) bool {
				if mutErr != nil || n == nil {
					return false
				}
				if id, ok := n.(*ast.Ident); ok {
					if v, bad := isImportedPkgScopeVar(tInfo.Uses[id]); bad {
						mutErr = fmt.Errorf("REQ-harn-stratification: test suite %s (%s) %s imported package-scope var %s.%s",
							suitePkgPath, corpus.fset.Position(id.Pos()), opDesc, v.Pkg().Path(), v.Name())
						return false
					}
				}
				return true
			})
			return mutErr
		}

		for _, fn := range names {
			af := testOnlyFiles[fn]
			var refErr error
			ast.Inspect(af, func(n ast.Node) bool {
				if refErr != nil || n == nil {
					return false
				}
				switch stmt := n.(type) {
				case *ast.AssignStmt:
					for _, le := range stmt.Lhs {
						if err := checkNoImportedVarTarget(le, "mutates"); err != nil {
							refErr = err
							return false
						}
					}
				case *ast.IncDecStmt:
					if err := checkNoImportedVarTarget(stmt.X, "mutates"); err != nil {
						refErr = err
						return false
					}
				case *ast.SendStmt:
					if err := checkNoImportedVarTarget(stmt.Chan, "sends into"); err != nil {
						refErr = err
						return false
					}
				case *ast.UnaryExpr:
					if stmt.Op == token.AND {
						if err := checkNoImportedVarTarget(stmt.X, "takes address of"); err != nil {
							refErr = err
							return false
						}
					}
				}
				id, ok := n.(*ast.Ident)
				if !ok {
					return true
				}
				if inst, hasInst := tInfo.Instances[id]; hasInst && inst.TypeArgs != nil {
					for i := 0; i < inst.TypeArgs.Len(); i++ {
						targ := inst.TypeArgs.At(i)
						if slotHasReflectValue(targ, make(map[types.Type]bool)) {
							refErr = fmt.Errorf("REQ-harn-stratification: test suite %s (%s) instantiates generic %s with reflect.Value carrier %s",
								suitePkgPath, corpus.fset.Position(id.Pos()), id.Name, targ)
							return false
						}
					}
				}
				u := normalizeGraphObj(tInfo.Uses[id])
				if u == nil || u.Pkg() == nil {
					return true
				}
				switch u.Pkg().Path() {
				case "runtime":
					if u.Parent() == u.Pkg().Scope() && !allowedTestRuntimePkgUses[u.Name()] {
						refErr = fmt.Errorf("REQ-harn-stratification: test suite %s (%s) uses disallowed runtime.%s",
							suitePkgPath, corpus.fset.Position(id.Pos()), u.Name())
						return false
					}
					return true
				case "context":
					if u.Parent() == u.Pkg().Scope() && !allowedTestContextPkgUses[u.Name()] {
						refErr = fmt.Errorf("REQ-harn-stratification: test suite %s (%s) uses disallowed context.%s",
							suitePkgPath, corpus.fset.Position(id.Pos()), u.Name())
						return false
					}
					return true
				case "reflect":
				default:
					return true
				}
				if u.Parent() == u.Pkg().Scope() {
					if !allowedTestReflectPkgUses[u.Name()] {
						refErr = fmt.Errorf("REQ-harn-stratification: test suite %s (%s) uses disallowed reflect.%s",
							suitePkgPath, corpus.fset.Position(id.Pos()), u.Name())
						return false
					}
					return true
				}
				if fv, isVar := u.(*types.Var); isVar && fv.IsField() && fv.Name() == "Func" {
					refErr = fmt.Errorf("REQ-harn-stratification: test suite %s (%s) accesses callable reflect.Method.Func",
						suitePkgPath, corpus.fset.Position(id.Pos()))
					return false
				}
				if fnObj, isFn := u.(*types.Func); isFn {
					recv := fnObj.Type().(*types.Signature).Recv()
					if recv != nil {
						rt := recv.Type()
						if p, isPtr := types.Unalias(rt).(*types.Pointer); isPtr {
							rt = p.Elem()
						}
						if isReflectValueNamed(rt) && !allowedTestReflectValueMethods[fnObj.Name()] {
							refErr = fmt.Errorf("REQ-harn-stratification: test suite %s (%s) invokes disallowed reflect.Value.%s",
								suitePkgPath, corpus.fset.Position(id.Pos()), fnObj.Name())
							return false
						}
					}
				}
				return true
			})
			if refErr != nil {
				return refErr
			}

			var stack []ast.Node
			ast.Inspect(af, func(n ast.Node) bool {
				if refErr != nil {
					return false
				}
				if n == nil {
					stack = stack[:len(stack)-1]
					return false
				}
				defer func() {
					stack = append(stack, n)
				}()

				expr, isExpr := n.(ast.Expr)
				if !isExpr || len(stack) == 0 {
					return true
				}
				tv, ok := tInfo.Types[expr]
				if !ok || (!tv.IsValue() && !tv.IsType()) || tv.Type == nil {
					return true
				}
				if typeContainsReflectValueCompound(tv.Type, make(map[types.Type]bool)) {
					isDirectReflectValueOfCall := false
					if ce, isCall := stack[len(stack)-1].(*ast.CallExpr); isCall && ce.Fun == expr {
						if id := resolveExprIdent(expr); id != nil {
							if fnObj, isFn := normalizeGraphObj(tInfo.Uses[id]).(*types.Func); isFn &&
								fnObj.Pkg() != nil && fnObj.Pkg().Path() == "reflect" && fnObj.Name() == "ValueOf" {
								isDirectReflectValueOfCall = true
							}
						}
					}
					if !isDirectReflectValueOfCall {
						refErr = fmt.Errorf("REQ-harn-stratification: test suite %s (%s) uses compound reflect.Value carrier %s",
							suitePkgPath, corpus.fset.Position(expr.Pos()), tv.Type)
						return false
					}
				}
				if !tv.IsValue() || !isReflectValueNamed(tv.Type) {
					return true
				}

				parent := stack[len(stack)-1]
				failRV := func(reason string) bool {
					refErr = fmt.Errorf("REQ-harn-stratification: test suite %s (%s) widens or escapes reflect.Value (%s)",
						suitePkgPath, corpus.fset.Position(expr.Pos()), reason)
					return false
				}
				switch p := parent.(type) {
				case *ast.ParenExpr:
					return true
				case *ast.SelectorExpr:
					if p.X != expr || !allowedTestReflectValueMethods[p.Sel.Name] {
						return failRV("disallowed selector " + p.Sel.Name)
					}
					wrapped := ast.Node(p)
					immediatelyCalled := false
					for si := len(stack) - 2; si >= 0; si-- {
						anc := stack[si]
						if _, isParen := anc.(*ast.ParenExpr); isParen {
							wrapped = anc
							continue
						}
						if ce, isCall := anc.(*ast.CallExpr); isCall && ce.Fun == wrapped {
							immediatelyCalled = true
						}
						break
					}
					if !immediatelyCalled {
						return failRV("unbound method value " + p.Sel.Name)
					}
					return true
				case *ast.ValueSpec:
					valIdx := slices.Index(p.Values, expr)
					if valIdx < 0 || len(p.Names) != len(p.Values) {
						return failRV("multi-value var spec")
					}
					nameIdent := p.Names[valIdx]
					if nameIdent.Name == "_" {
						return true
					}
					vObj := normalizeGraphObj(tInfo.Defs[nameIdent])
					if vObj == nil || (vObj.Pkg() != nil && vObj.Parent() == vObj.Pkg().Scope()) || !isReflectValueNamed(vObj.Type()) {
						return failRV("widened or package-scope var " + nameIdent.Name)
					}
					return true
				case *ast.AssignStmt:
					if slices.Contains(p.Lhs, expr) {
						return true
					}
					rhsIdx := slices.Index(p.Rhs, expr)
					if rhsIdx < 0 || len(p.Lhs) != len(p.Rhs) {
						return failRV("multi-value assignment")
					}
					id, ok := p.Lhs[rhsIdx].(*ast.Ident)
					if !ok {
						return failRV("non-local assignment target")
					}
					if id.Name == "_" {
						return true
					}
					obj := tInfo.Defs[id]
					if obj == nil {
						obj = tInfo.Uses[id]
					}
					obj = normalizeGraphObj(obj)
					if obj == nil || (obj.Pkg() != nil && obj.Parent() == obj.Pkg().Scope()) || !isReflectValueNamed(obj.Type()) {
						return failRV("widened or package-scope assignment " + id.Name)
					}
					return true
				default:
					return failRV(fmt.Sprintf("unsupported parent %T", parent))
				}
			})
			if refErr != nil {
				return refErr
			}
		}
		return nil
	}

	forbiddenL0Targets := map[string]bool{
		assayModulePath + ".Check":                                 true,
		assayModulePath + ".MakeFuzz":                              true,
		assayModulePath + ".AssertShrinks":                         true,
		assayModulePath + ".claimTestingTScope":                    true,
		assayModulePath + ".runMakeFuzzTarget":                     true,
		assayModulePath + ".newRunnerEnv":                          true,
		"(*" + assayModulePath + ".checkScopeGuard).claim":         true,
		"(*" + assayModulePath + ".checkScopeGuard).release":       true,
		"(*" + assayModulePath + ".runnerEnv).runOneTrial":         true,
		"(*" + assayModulePath + ".runnerEnv).executeSearch":       true,
		"(*" + assayModulePath + ".runnerEnv).executeAssayReplay":  true,
		"(*" + assayModulePath + ".runnerEnv).newSearchSession":    true,
		"(*" + assayModulePath + ".runnerEnv).verifyFlakyReplay":   true,
		"(*" + assayModulePath + ".runnerEnv).handleSearchFailure": true,
		"(*" + assayModulePath + ".searchSession).runStep":         true,
		"(*" + assayModulePath + ".T).runTrialGoroutine":           true,
		"(*" + assayModulePath + ".T).runTrialLifecycle":           true,
	}

	type testSuiteSpec struct {
		suitePkgPath  string
		checkFiles    []*ast.File
		testOnlyFiles map[string]*ast.File
		basePkgs      map[string]*types.Package
	}

	for _, pkgPath := range topoOrder {
		p := corpus.pkgs[pkgPath]
		harnFileName := pkgBasePrefix[pkgPath] + "_harness_test.go"
		var suites []testSuiteSpec

		if len(p.testFiles) > 0 {
			bp := make(map[string]*types.Package, len(checkedProd))
			for k, v := range checkedProd {
				if k != pkgPath {
					bp[k] = v
				}
			}
			suites = append(suites, testSuiteSpec{
				suitePkgPath:  pkgPath,
				checkFiles:    append(orderedASTSlice(p.prodFiles), orderedASTSlice(p.testFiles)...),
				testOnlyFiles: p.testFiles,
				basePkgs:      bp,
			})
		}
		if len(p.xtestFiles) > 0 {
			bp := make(map[string]*types.Package, len(checkedProd))
			for k, v := range checkedProd {
				bp[k] = v
			}
			suites = append(suites, testSuiteSpec{
				suitePkgPath:  pkgPath + "_test",
				checkFiles:    orderedASTSlice(p.xtestFiles),
				testOnlyFiles: p.xtestFiles,
				basePkgs:      bp,
			})
		}

		totalL0Roots := 0
		for _, suite := range suites {
			// Forbid pre-test init() and TestMain across all test files so no ambient pre-test
			// execution can run before harness self-tests.
			for testFileName, af := range suite.testOnlyFiles {
				for _, decl := range af.Decls {
					if fd, ok := decl.(*ast.FuncDecl); ok && fd.Recv == nil && (fd.Name.Name == "init" || fd.Name.Name == "TestMain") {
						return fmt.Errorf("REQ-harn-stratification: test file %s/%s declares forbidden pre-test %s()",
							suite.suitePkgPath, testFileName, fd.Name.Name)
					}
				}
			}

			tInfo := &types.Info{
				Types:      make(map[ast.Expr]types.TypeAndValue),
				Instances:  make(map[*ast.Ident]types.Instance),
				Defs:       make(map[*ast.Ident]types.Object),
				Uses:       make(map[*ast.Ident]types.Object),
				Implicits:  make(map[ast.Node]types.Object),
				Selections: make(map[*ast.SelectorExpr]*types.Selection),
			}
			tCfg := types.Config{
				Importer: &mapFallbackImporter{pkgs: suite.basePkgs, std: stdImp},
			}
			suiteTPkg, err := tCfg.Check(suite.suitePkgPath, corpus.fset, suite.checkFiles, tInfo)
			if err != nil {
				return fmt.Errorf("typecheck test suite %s: %w", suite.suitePkgPath, err)
			}
			if err := auditTestSuiteReflectPurity(suite.suitePkgPath, suite.testOnlyFiles, tInfo); err != nil {
				return err
			}

			suiteGraph := buildSuiteCallGraph(
				corpus.fset,
				tInfo,
				suite.checkFiles,
				suite.testOnlyFiles,
				harnFileName,
				stdTestingTBIface,
				allowedSpyExportedMethods,
			)

			totalL0Roots += len(suiteGraph.l0Roots)
			allSuiteL0Roots := make([]types.Object, 0, len(suiteGraph.l0Roots)+len(suiteGraph.extraInitRoots))
			allSuiteL0Roots = append(allSuiteL0Roots, suiteGraph.l0Roots...)
			allSuiteL0Roots = append(allSuiteL0Roots, suiteGraph.extraInitRoots...)
			for _, root := range allSuiteL0Roots {
				seen := map[types.Object]bool{root: true}
				q := []types.Object{root}
				for len(q) > 0 {
					cur := q[0]
					q = q[1:]
					for _, nxt := range suiteGraph.edges[cur] {
						if nxt == nil {
							continue
						}
						if fn, ok := nxt.(*types.Func); ok && fn.Pkg() != nil {
							full := fn.FullName()
							if forbiddenL0Targets[full] {
								return fmt.Errorf("REQ-harn-stratification: Level-0 test %s.%s transitively invokes %s",
									suite.suitePkgPath, root.Name(), full)
							}
						}
						if !seen[nxt] {
							seen[nxt] = true
							if _, hasEdges := suiteGraph.edges[nxt]; hasEdges {
								q = append(q, nxt)
							}
						}
					}
				}
				for visitedObj := range seen {
					if suiteGraph.pkgTestVars[visitedObj] {
						return fmt.Errorf("REQ-harn-stratification: Level-0 test %s.%s accesses mutable test package var %s",
							suite.suitePkgPath, root.Name(), visitedObj.Name())
					}
				}
			}

			if pkgPath == assayModulePath {
				suiteTBNamed := tbNamedType
				if suite.suitePkgPath == assayModulePath {
					if localTB := suiteTPkg.Scope().Lookup("TB"); localTB != nil {
						suiteTBNamed = localTB.Type()
					}
				}
				if err := auditLevel2OuterAuthority(
					corpus.fset,
					suite.suitePkgPath,
					suite.testOnlyFiles,
					tInfo,
					suiteGraph,
					stdTestingTBNamedType,
					stdContextNamedType,
					suiteTBNamed,
				); err != nil {
					return err
				}
			}
			if (pkgPath == assayModulePath || pkgPath == lawPkgPath) && suite.suitePkgPath == pkgPath+"_test" {
				if exAF, hasEx := suite.testOnlyFiles["example_test.go"]; hasEx {
					if err := auditExampleTestFile(
						corpus,
						pkgPath,
						suiteTPkg,
						exAF,
						suite.testOnlyFiles,
						tInfo,
						suiteGraph,
						stdTestingTBIface,
						stdContextNamedType.Underlying().(*types.Interface),
						assayTBIface,
						allowedSpyExportedMethods,
					); err != nil {
						return err
					}
				}
			}
		}
		if totalL0Roots == 0 {
			return fmt.Errorf("REQ-harn-stratification: %s/%s declares zero Level-0 test entrypoints", pkgPath, harnFileName)
		}
	}

	// 8. External assay_test file layout check (only example_test.go is permitted in assay_test).
	assayXTests := corpus.pkgs[assayModulePath].xtestFiles
	assayXNames := make([]string, 0, len(assayXTests))
	for fn := range assayXTests {
		assayXNames = append(assayXNames, fn)
	}
	slices.Sort(assayXNames)
	for _, fn := range assayXNames {
		if fn != "example_test.go" {
			return fmt.Errorf("REQ-harn-stratification: %s external package assay_test allows only example_test.go, found %s",
				assayModulePath, fn)
		}
	}

	// 9. Go comment, README/spec Markdown, and public Godoc hygiene verification.
	if err := auditCorpusDocumentationAndHygiene(stdImp, corpus, topoOrder, checkedProd); err != nil {
		return err
	}

	return nil
}

func typecheckCorpusProd(
	stdImp types.Importer,
	corpus *moduleCorpusSnapshot,
) ([]string, map[string]*types.Package, map[string]*types.Info, error) {
	topoOrder := []string{irPkgPath, ctPkgPath, shrinkPkgPath, assayModulePath, lawPkgPath}
	checkedProd := make(map[string]*types.Package, len(topoOrder))
	prodInfos := make(map[string]*types.Info, len(topoOrder))

	for _, pkgPath := range topoOrder {
		p := corpus.pkgs[pkgPath]
		info := &types.Info{
			Types:      make(map[ast.Expr]types.TypeAndValue),
			Defs:       make(map[*ast.Ident]types.Object),
			Uses:       make(map[*ast.Ident]types.Object),
			Selections: make(map[*ast.SelectorExpr]*types.Selection),
		}
		cfg := types.Config{
			Importer: &mapFallbackImporter{pkgs: checkedProd, std: stdImp},
		}
		tpkg, err := cfg.Check(pkgPath, corpus.fset, orderedASTSlice(p.prodFiles), info)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("typecheck production %s: %w", pkgPath, err)
		}
		checkedProd[pkgPath] = tpkg
		prodInfos[pkgPath] = info
	}
	return topoOrder, checkedProd, prodInfos, nil
}

func collectTopLevelFileDefs(af *ast.File, tInfo *types.Info) map[types.Object]bool {
	defs := make(map[types.Object]bool)
	for _, decl := range af.Decls {
		switch d := decl.(type) {
		case *ast.FuncDecl:
			if fnObj := normalizeGraphObj(tInfo.Defs[d.Name]); fnObj != nil {
				defs[fnObj] = true
			}
		case *ast.GenDecl:
			for _, spec := range d.Specs {
				switch s := spec.(type) {
				case *ast.TypeSpec:
					if tnObj := normalizeGraphObj(tInfo.Defs[s.Name]); tnObj != nil {
						defs[tnObj] = true
					}
				case *ast.ValueSpec:
					for _, id := range s.Names {
						if id.Name == "_" {
							continue
						}
						if vObj := normalizeGraphObj(tInfo.Defs[id]); vObj != nil {
							defs[vObj] = true
						}
					}
				}
			}
		}
	}
	return defs
}

func auditExampleTestFile(
	corpus *moduleCorpusSnapshot,
	pubPkgPath string,
	suiteTPkg *types.Package,
	exAF *ast.File,
	suiteFiles map[string]*ast.File,
	tInfo *types.Info,
	graph *suiteCallGraph,
	stdTestingTBIface *types.Interface,
	stdContextIface *types.Interface,
	assayTBIface *types.Interface,
	allowedSpyExportedMethods map[string]bool,
) error {
	// 1. Declaration purity, go/doc whole-file promotion exclusion, Output directive,
	//    and doc.NewFromFiles symbol attachment proof.
	nonImportDecls := 0
	exportedTopFuncCount := 0
	for _, decl := range exAF.Decls {
		switch d := decl.(type) {
		case *ast.GenDecl:
			if d.Tok == token.IMPORT {
				continue
			}
			nonImportDecls++
			for _, spec := range d.Specs {
				switch s := spec.(type) {
				case *ast.TypeSpec:
					if s.Name.IsExported() {
						return fmt.Errorf("REQ-harn-stratification: %s/example_test.go declares exported package-level type %s",
							pubPkgPath, s.Name.Name)
					}
				case *ast.ValueSpec:
					for _, id := range s.Names {
						if id.IsExported() {
							return fmt.Errorf("REQ-harn-stratification: %s/example_test.go declares exported package-level %s %s",
								pubPkgPath, d.Tok, id.Name)
						}
					}
				}
			}
		case *ast.FuncDecl:
			nonImportDecls++
			if d.Recv != nil {
				continue
			}
			name := d.Name.Name
			if name == "init" || name == "TestMain" {
				return fmt.Errorf("REQ-harn-stratification: %s/example_test.go declares forbidden %s()",
					pubPkgPath, name)
			}
			if !d.Name.IsExported() {
				continue
			}
			if !strings.HasPrefix(name, "Example") {
				return fmt.Errorf("REQ-harn-stratification: %s/example_test.go declares non-Example exported function %s",
					pubPkgPath, name)
			}
			if d.Type.TypeParams != nil && len(d.Type.TypeParams.List) > 0 {
				return fmt.Errorf("REQ-harn-stratification: %s/example_test.go Example function %s must not be generic",
					pubPkgPath, name)
			}
			if (d.Type.Params != nil && len(d.Type.Params.List) > 0) ||
				(d.Type.Results != nil && len(d.Type.Results.List) > 0) {
				return fmt.Errorf("REQ-harn-stratification: %s/example_test.go Example function %s must have zero params and zero results",
					pubPkgPath, name)
			}
			exportedTopFuncCount++
		default:
			nonImportDecls++
		}
	}

	exs := doc.Examples(cloneASTFilesForDoc([]*ast.File{exAF})...)
	if len(exs) < 1 || len(exs) != exportedTopFuncCount {
		return fmt.Errorf("REQ-harn-stratification: %s/example_test.go extracted %d runnable examples for %d exported functions (require >= 1 matched 1-to-1)",
			pubPkgPath, len(exs), exportedTopFuncCount)
	}
	if nonImportDecls > len(exs) && len(exs) < 2 {
		return fmt.Errorf("REQ-harn-stratification: %s/example_test.go declares helper symbols with only %d example (triggers whole-file godoc promotion)",
			pubPkgPath, len(exs))
	}
	for _, ex := range exs {
		if ex.Output == "" && !ex.EmptyOutput {
			return fmt.Errorf("REQ-harn-stratification: %s/example_test.go Example%s is missing an explicit Output directive",
				pubPkgPath, ex.Name)
		}
	}

	p := corpus.pkgs[pubPkgPath]
	dPkgWithEx, err := doc.NewFromFiles(
		corpus.fset,
		append(cloneASTFilesForDoc(orderedASTSlice(p.prodFiles)), cloneASTFilesForDoc([]*ast.File{exAF})...),
		pubPkgPath,
		doc.PreserveAST,
	)
	if err != nil {
		return fmt.Errorf("go/doc with example_test.go for %s: %w", pubPkgPath, err)
	}
	attachedCount := len(dPkgWithEx.Examples)
	for _, fn := range dPkgWithEx.Funcs {
		attachedCount += len(fn.Examples)
	}
	for _, dt := range dPkgWithEx.Types {
		attachedCount += len(dt.Examples)
		for _, fn := range dt.Funcs {
			attachedCount += len(fn.Examples)
		}
		for _, m := range dt.Methods {
			attachedCount += len(m.Examples)
		}
	}
	if attachedCount != len(exs) {
		return fmt.Errorf("REQ-harn-stratification: %s/example_test.go attached %d of %d examples in go/doc (orphaned target or malformed suffix dropped)",
			pubPkgPath, attachedCount, len(exs))
	}

	// 2. Unified exampleTB outer-authority and call-graph method-purity proof across assay_test and law_test.
	allowedExampleTBSpecTypes := make(map[ast.Expr]bool)
	var (
		exTBRoots        []types.Object
		cleanupsFieldObj types.Object
		cleanupMethodObj types.Object
		tbErr            error
	)
	ast.Inspect(exAF, func(n ast.Node) bool {
		if tbErr != nil || n == nil {
			return false
		}
		switch x := n.(type) {
		case *ast.TypeSpec:
			tn, ok := tInfo.Defs[x.Name].(*types.TypeName)
			if !ok || tn == nil {
				return true
			}
			instT := instGenericWithOwnTypeParams(tn.Type())
			if types.Implements(instT, assayTBIface) ||
				(!types.IsInterface(instT) && types.Implements(types.NewPointer(instT), assayTBIface)) {
				if tn.Name() != "exampleTB" || tn.Parent() != suiteTPkg.Scope() || tn.IsAlias() || x.TypeParams != nil {
					tbErr = fmt.Errorf("REQ-harn-stratification: %s/example_test.go (%s) defines disallowed assay.TB implementation %s",
						pubPkgPath, corpus.fset.Position(x.Pos()), tn.Name())
					return false
				}
				st, isSt := instT.Underlying().(*types.Struct)
				if !isSt {
					tbErr = fmt.Errorf("REQ-harn-stratification: %s/example_test.go exampleTB must be a struct", pubPkgPath)
					return false
				}
				cfObj, lerr := checkExampleTBStructLayout(st, stdTestingTBIface)
				if lerr != nil {
					tbErr = fmt.Errorf("REQ-harn-stratification: %s/example_test.go exampleTB layout violation: %w", pubPkgPath, lerr)
					return false
				}
				cleanupsFieldObj = cfObj
				allowedExampleTBSpecTypes[x.Type] = true
				ptrMSet := types.NewMethodSet(types.NewPointer(instT))
				for i := 0; i < ptrMSet.Len(); i++ {
					mObj := normalizeGraphObj(ptrMSet.At(i).Obj())
					if mObj == nil || !mObj.Exported() {
						continue
					}
					if !allowedSpyExportedMethods[mObj.Name()] {
						tbErr = fmt.Errorf("REQ-harn-stratification: %s/example_test.go exampleTB exposes disallowed exported method %s",
							pubPkgPath, mObj.Name())
						return false
					}
					if mObj.Name() == "Cleanup" {
						cleanupMethodObj = mObj
					}
					exTBRoots = append(exTBRoots, mObj)
				}
			} else if types.Implements(instT, stdContextIface) ||
				(!types.IsInterface(instT) && types.Implements(types.NewPointer(instT), stdContextIface)) {
				tbErr = fmt.Errorf("REQ-harn-stratification: %s/example_test.go (%s) defines custom context.Context implementation %s",
					pubPkgPath, corpus.fset.Position(x.Pos()), tn.Name())
				return false
			}
		case *ast.StructType, *ast.InterfaceType:
			expr := x.(ast.Expr)
			if !allowedExampleTBSpecTypes[expr] {
				if tv, ok := tInfo.Types[expr]; ok && tv.Type != nil {
					if types.Implements(tv.Type, assayTBIface) ||
						(!types.IsInterface(tv.Type) && types.Implements(types.NewPointer(tv.Type), assayTBIface)) {
						tbErr = fmt.Errorf("REQ-harn-stratification: %s/example_test.go (%s) constructs anonymous type implementing assay.TB",
							pubPkgPath, corpus.fset.Position(x.Pos()))
						return false
					}
					if types.Implements(tv.Type, stdContextIface) ||
						(!types.IsInterface(tv.Type) && types.Implements(types.NewPointer(tv.Type), stdContextIface)) {
						tbErr = fmt.Errorf("REQ-harn-stratification: %s/example_test.go (%s) constructs anonymous type implementing context.Context",
							pubPkgPath, corpus.fset.Position(x.Pos()))
						return false
					}
				}
			}
		}
		return true
	})
	if tbErr != nil {
		return tbErr
	}
	if err := auditSpyCleanupBody(corpus.fset, tInfo, "exampleTB", cleanupMethodObj, graph); err != nil {
		return err
	}
	if err := auditSpyTBMethodGraphPurity(
		corpus.fset,
		"exampleTB",
		suiteTPkg.Path(),
		tInfo,
		graph,
		exTBRoots,
		cleanupMethodObj,
		cleanupsFieldObj,
		nil,
		nil,
	); err != nil {
		return err
	}

	// 3. Per-file "testing" and "testing/synctest" import and object exclusion on example_test.go.
	exImps, err := extractASTImports(map[string]*ast.File{"example_test.go": exAF})
	if err != nil {
		return err
	}
	for _, imp := range exImps {
		if imp == "testing" || imp == "testing/synctest" {
			return fmt.Errorf("REQ-harn-stratification: %s/example_test.go must not import %q", pubPkgPath, imp)
		}
	}
	var useErr error
	ast.Inspect(exAF, func(n ast.Node) bool {
		if useErr != nil || n == nil {
			return false
		}
		if id, ok := n.(*ast.Ident); ok {
			if u := normalizeGraphObj(tInfo.Uses[id]); u != nil && u.Pkg() != nil {
				upath := u.Pkg().Path()
				if upath == "testing" || upath == "testing/synctest" {
					useErr = fmt.Errorf("REQ-harn-stratification: %s/example_test.go (%s) references forbidden %s.%s",
						pubPkgPath, corpus.fset.Position(id.Pos()), upath, u.Name())
					return false
				}
			}
		}
		return true
	})
	if useErr != nil {
		return useErr
	}

	// 4. Bidirectional symbol isolation between example_test.go and sibling xtest files.
	exDefs := collectTopLevelFileDefs(exAF, tInfo)
	var sibNames []string
	for fn := range suiteFiles {
		if fn != "example_test.go" {
			sibNames = append(sibNames, fn)
		}
	}
	slices.Sort(sibNames)
	sibDefs := make(map[types.Object]bool)
	for _, fn := range sibNames {
		maps.Copy(sibDefs, collectTopLevelFileDefs(suiteFiles[fn], tInfo))
	}

	var isoErr error
	ast.Inspect(exAF, func(n ast.Node) bool {
		if isoErr != nil || n == nil {
			return false
		}
		if id, ok := n.(*ast.Ident); ok {
			if u := normalizeGraphObj(tInfo.Uses[id]); u != nil && sibDefs[u] {
				isoErr = fmt.Errorf("REQ-harn-stratification: %s/example_test.go (%s) references sibling xtest symbol %s",
					pubPkgPath, corpus.fset.Position(id.Pos()), u.Name())
				return false
			}
		}
		return true
	})
	if isoErr != nil {
		return isoErr
	}

	for _, fn := range sibNames {
		ast.Inspect(suiteFiles[fn], func(n ast.Node) bool {
			if isoErr != nil || n == nil {
				return false
			}
			if id, ok := n.(*ast.Ident); ok {
				if u := normalizeGraphObj(tInfo.Uses[id]); u != nil && exDefs[u] {
					isoErr = fmt.Errorf("REQ-harn-stratification: %s/%s (%s) references example_test.go symbol %s",
						pubPkgPath, fn, corpus.fset.Position(id.Pos()), u.Name())
					return false
				}
			}
			return true
		})
		if isoErr != nil {
			return isoErr
		}
	}

	return nil
}

func isHygieneWordRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_'
}

func containsWholeLowerWord(lowerText, lowerWord string) bool {
	if lowerWord == "" || len(lowerText) < len(lowerWord) {
		return false
	}
	offset := 0
	for {
		idx := strings.Index(lowerText[offset:], lowerWord)
		if idx < 0 {
			return false
		}
		start := offset + idx
		end := start + len(lowerWord)
		prevWord := false
		if start > 0 {
			r, _ := utf8.DecodeLastRuneInString(lowerText[:start])
			prevWord = isHygieneWordRune(r)
		}
		nextWord := false
		if end < len(lowerText) {
			r, _ := utf8.DecodeRuneInString(lowerText[end:])
			nextWord = isHygieneWordRune(r)
		}
		if !prevWord && !nextWord {
			return true
		}
		offset = start + 1
	}
}

func auditProseHygiene(where, text string) error {
	for _, bad := range []struct {
		sub  string
		desc string
	}{
		{"\u2014", "em-dash (U+2014)"},
		{"\u2013", "en-dash (U+2013)"},
		{"&mdash;", "HTML &mdash; entity"},
		{"&ndash;", "HTML &ndash; entity"},
		{" -- ", "spaced double-hyphen"},
		{";", "semicolon"},
		{"TODO", "TODO marker"},
		{"FIXME", "FIXME marker"},
	} {
		if strings.Contains(text, bad.sub) {
			return fmt.Errorf("hygiene: %s contains forbidden %s", where, bad.desc)
		}
	}
	lowerText := strings.ToLower(text)
	for _, tool := range []string{
		"gofresh", "phage", "stipulator", "gomutant",
		"anneal", "pew", "godfly", "rapid",
	} {
		if containsWholeLowerWord(lowerText, tool) {
			return fmt.Errorf("hygiene: %s mentions consumer tool %q", where, tool)
		}
	}
	return nil
}

func hasCanonicalSpecReqHeader(line string) bool {
	const prefix = "**REQ-"
	if !strings.HasPrefix(line, prefix) {
		return false
	}
	rest := line[len(prefix):]
	end := strings.Index(rest, "** (")
	if end <= 0 {
		return false
	}
	for i := 0; i < end; i++ {
		ch := rest[i]
		if !((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '-') {
			return false
		}
	}
	return strings.Count(line, "REQ-") == 1
}

func typeHasExportedDocMember(t types.Type, member string) bool {
	var checkSets []*types.MethodSet
	if types.IsInterface(t) {
		checkSets = []*types.MethodSet{types.NewMethodSet(t)}
	} else {
		checkSets = []*types.MethodSet{types.NewMethodSet(t), types.NewMethodSet(types.NewPointer(t))}
	}
	for _, mset := range checkSets {
		for i := 0; i < mset.Len(); i++ {
			if m := mset.At(i).Obj(); m.Exported() && m.Name() == member {
				return true
			}
		}
	}
	if st, ok := t.Underlying().(*types.Struct); ok {
		for i := 0; i < st.NumFields(); i++ {
			if f := st.Field(i); f.Exported() && f.Name() == member {
				return true
			}
		}
	}
	return false
}

func cloneASTTypeExprForDoc(expr ast.Expr) ast.Expr {
	if expr == nil {
		return nil
	}
	cloneFieldList := func(fl *ast.FieldList) *ast.FieldList {
		if fl == nil {
			return nil
		}
		cp := *fl
		cp.List = make([]*ast.Field, len(fl.List))
		for i, f := range fl.List {
			fcp := *f
			fcp.Names = slices.Clone(f.Names)
			fcp.Type = cloneASTTypeExprForDoc(f.Type)
			cp.List[i] = &fcp
		}
		return &cp
	}
	switch t := expr.(type) {
	case *ast.ParenExpr:
		cp := *t
		cp.X = cloneASTTypeExprForDoc(t.X)
		return &cp
	case *ast.StarExpr:
		cp := *t
		cp.X = cloneASTTypeExprForDoc(t.X)
		return &cp
	case *ast.UnaryExpr:
		cp := *t
		cp.X = cloneASTTypeExprForDoc(t.X)
		return &cp
	case *ast.BinaryExpr:
		cp := *t
		cp.X = cloneASTTypeExprForDoc(t.X)
		cp.Y = cloneASTTypeExprForDoc(t.Y)
		return &cp
	case *ast.ArrayType:
		cp := *t
		cp.Elt = cloneASTTypeExprForDoc(t.Elt)
		return &cp
	case *ast.StructType:
		cp := *t
		cp.Fields = cloneFieldList(t.Fields)
		return &cp
	case *ast.FuncType:
		cp := *t
		cp.TypeParams = cloneFieldList(t.TypeParams)
		cp.Params = cloneFieldList(t.Params)
		cp.Results = cloneFieldList(t.Results)
		return &cp
	case *ast.InterfaceType:
		cp := *t
		cp.Methods = cloneFieldList(t.Methods)
		return &cp
	case *ast.MapType:
		cp := *t
		cp.Key = cloneASTTypeExprForDoc(t.Key)
		cp.Value = cloneASTTypeExprForDoc(t.Value)
		return &cp
	case *ast.ChanType:
		cp := *t
		cp.Value = cloneASTTypeExprForDoc(t.Value)
		return &cp
	default:
		return expr
	}
}

func cloneASTValueExprForDoc(expr ast.Expr) ast.Expr {
	switch x := expr.(type) {
	case *ast.CompositeLit:
		cp := *x
		cp.Type = cloneASTTypeExprForDoc(x.Type)
		cp.Elts = make([]ast.Expr, len(x.Elts))
		for i, e := range x.Elts {
			cp.Elts[i] = cloneASTValueExprForDoc(e)
		}
		return &cp
	case *ast.KeyValueExpr:
		cp := *x
		cp.Value = cloneASTValueExprForDoc(x.Value)
		return &cp
	default:
		return expr
	}
}

func cloneASTFilesForDoc(files []*ast.File) []*ast.File {
	out := make([]*ast.File, len(files))
	for i, src := range files {
		fcp := *src
		fcp.Decls = make([]ast.Decl, len(src.Decls))
		for j, d := range src.Decls {
			gd, ok := d.(*ast.GenDecl)
			if !ok {
				fcp.Decls[j] = d
				continue
			}
			gcp := *gd
			gcp.Specs = make([]ast.Spec, len(gd.Specs))
			for k, sp := range gd.Specs {
				switch s := sp.(type) {
				case *ast.ValueSpec:
					scp := *s
					scp.Names = slices.Clone(s.Names)
					scp.Type = cloneASTTypeExprForDoc(s.Type)
					scp.Values = make([]ast.Expr, len(s.Values))
					for vi, ve := range s.Values {
						scp.Values[vi] = cloneASTValueExprForDoc(ve)
					}
					gcp.Specs[k] = &scp
				case *ast.TypeSpec:
					scp := *s
					scp.Type = cloneASTTypeExprForDoc(s.Type)
					gcp.Specs[k] = &scp
				default:
					gcp.Specs[k] = sp
				}
			}
			fcp.Decls[j] = &gcp
		}
		out[i] = &fcp
	}
	return out
}

func collectDocLinksFromBlocks(blocks []comment.Block) []*comment.DocLink {
	var out []*comment.DocLink
	var walkTexts func(ts []comment.Text)
	walkTexts = func(ts []comment.Text) {
		for _, tx := range ts {
			switch x := tx.(type) {
			case *comment.DocLink:
				out = append(out, x)
			case *comment.Link:
				walkTexts(x.Text)
			}
		}
	}
	var walkBlocks func(bs []comment.Block)
	walkBlocks = func(bs []comment.Block) {
		for _, blk := range bs {
			switch b := blk.(type) {
			case *comment.Paragraph:
				walkTexts(b.Text)
			case *comment.Heading:
				walkTexts(b.Text)
			case *comment.List:
				for _, it := range b.Items {
					walkBlocks(it.Content)
				}
			}
		}
	}
	walkBlocks(blocks)
	return out
}

func embeddedFieldIdent(e ast.Expr) *ast.Ident {
	for e != nil {
		switch x := e.(type) {
		case *ast.StarExpr:
			e = x.X
		case *ast.ParenExpr:
			e = x.X
		case *ast.IndexExpr:
			e = x.X
		case *ast.IndexListExpr:
			e = x.X
		case *ast.SelectorExpr:
			return x.Sel
		case *ast.Ident:
			return x
		default:
			return nil
		}
	}
	return nil
}

func collectPlainTextsFromBlocks(blocks []comment.Block) []string {
	var out []string
	var walkTexts func(ts []comment.Text)
	walkTexts = func(ts []comment.Text) {
		var buf strings.Builder
		flush := func() {
			if buf.Len() > 0 {
				out = append(out, buf.String())
				buf.Reset()
			}
		}
		for _, tx := range ts {
			switch x := tx.(type) {
			case comment.Plain:
				buf.WriteString(string(x))
			case comment.Italic:
				buf.WriteString(string(x))
			case *comment.Link:
				if x.Auto {
					for _, sub := range x.Text {
						if p, ok := sub.(comment.Plain); ok {
							buf.WriteString(string(p))
						}
					}
				} else {
					flush()
					walkTexts(x.Text)
				}
			default:
				flush()
			}
		}
		flush()
	}
	var walkBlocks func(bs []comment.Block)
	walkBlocks = func(bs []comment.Block) {
		for _, blk := range bs {
			switch b := blk.(type) {
			case *comment.Paragraph:
				walkTexts(b.Text)
			case *comment.Heading:
				walkTexts(b.Text)
			case *comment.List:
				for _, it := range b.Items {
					walkBlocks(it.Content)
				}
			}
		}
	}
	walkBlocks(blocks)
	return out
}

func scanPlainForUnresolvedDocLinks(label, s string) error {
	for i := 0; i < len(s); i++ {
		if s[i] != '[' {
			continue
		}
		if i > 0 {
			prevRune, _ := utf8.DecodeLastRuneInString(s[:i])
			if isHygieneWordRune(prevRune) {
				continue
			}
		}
		depth := 1
		parenDepth := 0
		hasTopComma := false
		j := -1
		for k := i + 1; k < len(s); k++ {
			switch s[k] {
			case '(':
				parenDepth++
			case ')':
				if parenDepth == 0 && depth == 1 {
					k = len(s)
					continue
				}
				if parenDepth > 0 {
					parenDepth--
				}
			case ',':
				if depth == 1 {
					hasTopComma = true
				}
			case '[':
				prevR, _ := utf8.DecodeLastRuneInString(s[:k])
				if isHygieneWordRune(prevR) {
					depth++
				} else {
					k = len(s)
				}
			case ']':
				depth--
				if depth == 0 {
					j = k
					k = len(s)
				}
			}
		}
		if j < 0 {
			continue
		}
		inner := s[i+1 : j]
		if inner == "" || hasTopComma {
			i = j
			continue
		}
		return fmt.Errorf("broken godoc symbol link [%s] in %s", inner, label)
	}
	return nil
}

func auditCorpusDocumentationAndHygiene(
	stdImp types.Importer,
	corpus *moduleCorpusSnapshot,
	topoOrder []string,
	checkedProd map[string]*types.Package,
) error {
	// 1. Go comments across all production, internal test, and external xtest files.
	for _, pkgPath := range topoOrder {
		p := corpus.pkgs[pkgPath]
		for _, phaseSpec := range []struct {
			phase string
			files map[string]*ast.File
		}{
			{"prod", p.prodFiles},
			{"test", p.testFiles},
			{"xtest", p.xtestFiles},
		} {
			fnames := make([]string, 0, len(phaseSpec.files))
			for fn := range phaseSpec.files {
				fnames = append(fnames, fn)
			}
			slices.Sort(fnames)
			for _, fn := range fnames {
				af := phaseSpec.files[fn]
				where := fmt.Sprintf("Go comment in %s (%s/%s)", pkgPath, phaseSpec.phase, fn)
				for _, cg := range af.Comments {
					for _, c := range cg.List {
						if err := auditProseHygiene(where, c.Text); err != nil {
							return err
						}
						if strings.Contains(c.Text, "REQ-") {
							return fmt.Errorf("hygiene: %s contains forbidden REQ-* citation", where)
						}
						for _, lvl := range []string{
							"Level 0", "Level 1", "Level 2", "Level 3",
							"Level-0", "Level-1", "Level-2", "Level-3",
						} {
							if strings.Contains(c.Text, lvl) {
								return fmt.Errorf("hygiene: %s contains forbidden stratification label %q", where, lvl)
							}
						}
					}
				}
			}
		}
	}

	// 2. README.md and docs/specs/*.md Markdown hygiene.
	if strings.TrimSpace(corpus.readmeText) == "" {
		return fmt.Errorf("hygiene: README.md must not be empty")
	}
	if err := auditProseHygiene("README.md", corpus.readmeText); err != nil {
		return err
	}
	if strings.Contains(corpus.readmeText, "REQ-") {
		return fmt.Errorf("hygiene: README.md contains forbidden REQ-* citation")
	}
	if len(corpus.specDocs) == 0 {
		return fmt.Errorf("hygiene: docs/specs/*.md must not be empty")
	}
	specNames := make([]string, 0, len(corpus.specDocs))
	for name := range corpus.specDocs {
		specNames = append(specNames, name)
	}
	slices.Sort(specNames)
	for _, specName := range specNames {
		specText := corpus.specDocs[specName]
		where := "docs/specs/" + specName
		if strings.TrimSpace(specText) == "" {
			return fmt.Errorf("hygiene: %s must not be empty", where)
		}
		if err := auditProseHygiene(where, specText); err != nil {
			return err
		}
		for lineNo, line := range strings.Split(specText, "\n") {
			if strings.Contains(line, "REQ-") && !hasCanonicalSpecReqHeader(line) {
				return fmt.Errorf("hygiene: %s:%d contains inline or non-canonical REQ-* reference", where, lineNo+1)
			}
		}
	}

	// 3. Public Godoc completeness, doc.go purity, zero internal IR jargon, and zero-false-negative [Symbol] links.
	forbiddenIRJargon := []string{
		"SpanDraw", "SpanBranch", "SpanCollection", "SpanElement",
		"SpanAction", "SpanSubslice", "SpanRecursive", "SpanPermSlice", "Choice-IR",
	}
	type exportedDocEntry struct {
		label string
		doc   string
	}
	for _, pubPkgPath := range []string{assayModulePath, lawPkgPath} {
		p := corpus.pkgs[pubPkgPath]

		// Enforce doc.go purity across public packages.
		docAF, hasDocGo := p.prodFiles["doc.go"]
		if !hasDocGo || docAF == nil {
			return fmt.Errorf("missing exported godoc: %s/doc.go is missing", pubPkgPath)
		}
		if docAF.Doc == nil || strings.TrimSpace(docAF.Doc.Text()) == "" {
			return fmt.Errorf("missing exported godoc: %s/doc.go has empty package Doc", pubPkgPath)
		}
		if len(docAF.Imports) > 0 || len(docAF.Decls) > 0 {
			return fmt.Errorf("hygiene: %s/doc.go must contain only the package doc comment (found %d imports, %d decls)",
				pubPkgPath, len(docAF.Imports), len(docAF.Decls))
		}
		prodNames := make([]string, 0, len(p.prodFiles))
		for fn := range p.prodFiles {
			prodNames = append(prodNames, fn)
		}
		slices.Sort(prodNames)
		for _, fn := range prodNames {
			if fn != "doc.go" && p.prodFiles[fn].Doc != nil {
				return fmt.Errorf("hygiene: %s/%s must not declare a package comment outside doc.go",
					pubPkgPath, fn)
			}
		}

		dPkg, err := doc.NewFromFiles(corpus.fset, cloneASTFilesForDoc(orderedASTSlice(p.prodFiles)), pubPkgPath, doc.PreserveAST)
		if err != nil {
			return fmt.Errorf("go/doc %s: %w", pubPkgPath, err)
		}
		if strings.TrimSpace(dPkg.Doc) == "" {
			return fmt.Errorf("missing exported godoc: package %s has empty package Doc", pubPkgPath)
		}
		var entries []exportedDocEntry
		seenEntries := make(map[exportedDocEntry]bool)
		recordEntry := func(label, text string) {
			if text == "" {
				return
			}
			ent := exportedDocEntry{label: label, doc: text}
			if !seenEntries[ent] {
				seenEntries[ent] = true
				entries = append(entries, ent)
			}
		}
		requireDoc := func(label, text string) error {
			if strings.TrimSpace(text) == "" {
				return fmt.Errorf("missing exported godoc: %s has empty Doc", label)
			}
			recordEntry(label, text)
			return nil
		}

		recordEntry(pubPkgPath+" package doc", dPkg.Doc)
		for _, val := range append(slices.Clone(dPkg.Consts), dPkg.Vars...) {
			recordEntry(pubPkgPath+"."+strings.Join(val.Names, ","), val.Doc)
		}
		for _, fn := range dPkg.Funcs {
			if err := requireDoc(pubPkgPath+"."+fn.Name, fn.Doc); err != nil {
				return err
			}
		}
		for _, dt := range dPkg.Types {
			if err := requireDoc(pubPkgPath+"."+dt.Name, dt.Doc); err != nil {
				return err
			}
			for _, val := range append(slices.Clone(dt.Consts), dt.Vars...) {
				recordEntry(pubPkgPath+"."+strings.Join(val.Names, ","), val.Doc)
			}
			for _, fn := range dt.Funcs {
				if err := requireDoc(pubPkgPath+"."+fn.Name, fn.Doc); err != nil {
					return err
				}
			}
			for _, m := range dt.Methods {
				if err := requireDoc(pubPkgPath+"."+dt.Name+"."+m.Name, m.Doc); err != nil {
					return err
				}
			}
		}

		// Walk raw production AST GenDecls directly so grouped const/var/type specs,
		// multi-name struct fields, embedded *ExportedType pointer fields, interface
		// methods, and trailing line comments never evade godoc completeness or link checks.
		specDocText := func(gd *ast.GenDecl, specDoc *ast.CommentGroup) string {
			if specDoc != nil {
				return specDoc.Text()
			}
			if len(gd.Specs) == 1 && gd.Doc != nil {
				return gd.Doc.Text()
			}
			return ""
		}
		for _, fn := range prodNames {
			af := p.prodFiles[fn]
			for _, decl := range af.Decls {
				gd, ok := decl.(*ast.GenDecl)
				if !ok {
					continue
				}
				switch gd.Tok {
				case token.CONST, token.VAR:
					for _, spec := range gd.Specs {
						vs, ok := spec.(*ast.ValueSpec)
						if !ok {
							continue
						}
						dText := specDocText(gd, vs.Doc)
						for _, nameIdent := range vs.Names {
							if !nameIdent.IsExported() {
								continue
							}
							lbl := pubPkgPath + "." + nameIdent.Name
							if err := requireDoc(lbl, dText); err != nil {
								return err
							}
							if vs.Comment != nil {
								recordEntry(lbl+" line comment", vs.Comment.Text())
							}
						}
					}
				case token.TYPE:
					for _, spec := range gd.Specs {
						ts, ok := spec.(*ast.TypeSpec)
						if !ok || !ts.Name.IsExported() {
							continue
						}
						typeLabel := pubPkgPath + "." + ts.Name.Name
						if err := requireDoc(typeLabel, specDocText(gd, ts.Doc)); err != nil {
							return err
						}
						if ts.Comment != nil {
							recordEntry(typeLabel+" line comment", ts.Comment.Text())
						}
						switch st := ts.Type.(type) {
						case *ast.StructType:
							if st.Fields == nil {
								continue
							}
							for _, fld := range st.Fields.List {
								var expNames []string
								if len(fld.Names) == 0 {
									if id := embeddedFieldIdent(fld.Type); id != nil && id.IsExported() {
										expNames = append(expNames, id.Name)
									}
								} else {
									for _, fid := range fld.Names {
										if fid.IsExported() {
											expNames = append(expNames, fid.Name)
										}
									}
								}
								fdoc := ""
								if fld.Doc != nil {
									fdoc = fld.Doc.Text()
								}
								for _, expName := range expNames {
									flbl := typeLabel + "." + expName
									if err := requireDoc(flbl, fdoc); err != nil {
										return err
									}
									if fld.Comment != nil {
										recordEntry(flbl+" line comment", fld.Comment.Text())
									}
								}
							}
						case *ast.InterfaceType:
							if st.Methods == nil {
								continue
							}
							for _, m := range st.Methods.List {
								mName := "embedded"
								if len(m.Names) > 0 {
									mName = m.Names[0].Name
								}
								mlbl := typeLabel + "." + mName
								if m.Doc != nil {
									recordEntry(mlbl, m.Doc.Text())
								}
								if m.Comment != nil {
									recordEntry(mlbl+" line comment", m.Comment.Text())
								}
							}
						}
					}
				}
			}
		}

		localScope := checkedProd[pubPkgPath].Scope()
		stdParser := dPkg.Parser()
		for _, ent := range entries {
			for _, jargon := range forbiddenIRJargon {
				if strings.Contains(ent.doc, jargon) {
					return fmt.Errorf("public godoc %s leaks internal IR jargon %q", ent.label, jargon)
				}
			}
			parsedDoc := stdParser.Parse(ent.doc)

			// Check 3a: resolved *comment.DocLink targets and internal package exclusion.
			for _, dl := range collectDocLinksFromBlocks(parsedDoc.Content) {
				if dl.ImportPath == "" {
					if dl.Recv == "" {
						obj := localScope.Lookup(dl.Name)
						if obj == nil || !obj.Exported() {
							return fmt.Errorf("broken godoc symbol link in %s: [%s] does not resolve in %s",
								ent.label, dl.Name, pubPkgPath)
						}
						continue
					}
					tn, ok := localScope.Lookup(dl.Recv).(*types.TypeName)
					if !ok || !tn.Exported() || !typeHasExportedDocMember(tn.Type(), dl.Name) {
						return fmt.Errorf("broken godoc symbol link in %s: [%s.%s] does not resolve in %s",
							ent.label, dl.Recv, dl.Name, pubPkgPath)
					}
					continue
				}
				if slices.Contains(strings.Split(dl.ImportPath, "/"), "internal") {
					return fmt.Errorf("public godoc %s must not link internal package %q",
						ent.label, dl.ImportPath)
				}
				targetPkg := checkedProd[dl.ImportPath]
				if targetPkg == nil {
					var impErr error
					targetPkg, impErr = stdImp.Import(dl.ImportPath)
					if impErr != nil {
						return fmt.Errorf("broken godoc symbol link in %s: import %q failed: %w",
							ent.label, dl.ImportPath, impErr)
					}
				}
				if dl.Name == "" {
					continue
				}
				if dl.Recv == "" {
					obj := targetPkg.Scope().Lookup(dl.Name)
					if obj == nil || !obj.Exported() {
						return fmt.Errorf("broken godoc symbol link in %s: [%s.%s] does not resolve",
							ent.label, dl.ImportPath, dl.Name)
					}
					continue
				}
				tn, ok := targetPkg.Scope().Lookup(dl.Recv).(*types.TypeName)
				if !ok || !tn.Exported() || !typeHasExportedDocMember(tn.Type(), dl.Name) {
					return fmt.Errorf("broken godoc symbol link in %s: [%s.%s.%s] does not resolve",
						ent.label, dl.ImportPath, dl.Recv, dl.Name)
				}
			}

			// Check 3b: fallback Plain scanner catching unresolved or malformed [...] symbol links.
			for _, plainText := range collectPlainTextsFromBlocks(parsedDoc.Content) {
				if err := scanPlainForUnresolvedDocLinks(ent.label, plainText); err != nil {
					return err
				}
			}
		}
	}

	return nil
}

func TestModuleArchitecturePurityScopeAndStratificationAnalyzers(t *testing.T) {
	stdImp := importer.Default()
	realCorpus := loadRealModuleCorpus(t, ".")
	if err := auditModuleCorpus(stdImp, realCorpus); err != nil {
		t.Fatalf("module architecture/purity/scope/stratification analyzer failed on real workspace: %v", err)
	}

	synthSeq := 0
	parseSynthetic := func(pkgName, code string) *ast.File {
		t.Helper()
		synthSeq++
		fileName := fmt.Sprintf("synthetic_%d.go", synthSeq)
		if strings.HasSuffix(pkgName, "_test") {
			fileName = fmt.Sprintf("synthetic_%d_test.go", synthSeq)
		}
		af, err := parser.ParseFile(realCorpus.fset, fileName, "package "+pkgName+"\n"+code, parser.ParseComments)
		if err != nil {
			t.Fatalf("parseSynthetic(%s): %v", pkgName, err)
		}
		return af
	}

	replaceProdFile := func(c *moduleCorpusSnapshot, pkgPath, fileName, diskPath string, oldNewPairs ...string) {
		t.Helper()
		if len(oldNewPairs) == 0 || len(oldNewPairs)%2 != 0 {
			t.Fatalf("replaceProdFile(%s): expected non-empty old/new pairs", diskPath)
		}
		origBytes, err := os.ReadFile(diskPath)
		if err != nil {
			t.Fatal(err)
		}
		mutSrc := string(origBytes)
		for i := 0; i < len(oldNewPairs); i += 2 {
			oldStr, newStr := oldNewPairs[i], oldNewPairs[i+1]
			if !strings.Contains(mutSrc, oldStr) {
				t.Fatalf("replaceProdFile(%s): substring %q not found", diskPath, oldStr)
			}
			mutSrc = strings.ReplaceAll(mutSrc, oldStr, newStr)
		}
		af, err := parser.ParseFile(c.fset, fileName+"_mut.go", mutSrc, parser.ParseComments)
		if err != nil {
			t.Fatalf("replaceProdFile(%s) parse error: %v", diskPath, err)
		}
		c.pkgs[pkgPath].prodFiles[fileName] = af
	}

	appendDeclsToFile := func(orig *ast.File, pkgName, extraCode string) *ast.File {
		t.Helper()
		extra := parseSynthetic(pkgName, extraCode)
		cp := *orig
		cp.Imports = append(slices.Clone(orig.Imports), extra.Imports...)
		cp.Decls = append(slices.Clone(orig.Decls), extra.Decls...)
		cp.Comments = append(slices.Clone(orig.Comments), extra.Comments...)
		return &cp
	}

	// Build a minimal valid 5-package control corpus keeping 100% of production files and
	// real assay_harness_test.go intact while replacing multi-thousand-line sibling test suites
	// with minimal canonical 5-file stubs so 50+ negative fault-injection runs finish in seconds
	// under -race.
	miniBase := cloneModuleCorpus(realCorpus)
	for _, spec := range []struct {
		pkgPath string
		pkgName string
		base    string
		xtest   bool
	}{
		{irPkgPath, "ir", "ir", false},
		{ctPkgPath, "choicetree", "choicetree", false},
		{shrinkPkgPath, "shrink", "shrink", false},
		{lawPkgPath, "law_test", "law", true},
	} {
		p := miniBase.pkgs[spec.pkgPath]
		p.testFiles = make(map[string]*ast.File)
		p.xtestFiles = make(map[string]*ast.File)
		targetMap := p.testFiles
		if spec.xtest {
			targetMap = p.xtestFiles
		}
		targetMap[spec.base+"_harness_test.go"] = parseSynthetic(spec.pkgName, `import "testing"; func TestLevel0Control(t *testing.T) { _ = t }`)
		for _, suffix := range []string{"_contracts_test.go", "_faults_test.go", "_laws_test.go", "_models_test.go"} {
			targetMap[spec.base+suffix] = parseSynthetic(spec.pkgName, "")
		}
	}
	{
		ap := miniBase.pkgs[assayModulePath]
		realHarn := ap.testFiles["assay_harness_test.go"]
		ap.testFiles = map[string]*ast.File{
			"assay_harness_test.go":   realHarn,
			"assay_contracts_test.go": parseSynthetic("assay", `import ("reflect"; "testing"); var _ = reflect.TypeOf; var _ *testing.T`),
			"assay_faults_test.go":    parseSynthetic("assay", `type nonExitingTB struct { *spyTB }`),
			"assay_laws_test.go":      parseSynthetic("assay", `func extractReplayToken(s string) (string, bool) { return s, false }`),
			"assay_models_test.go":    parseSynthetic("assay", `import "testing"; var _ *testing.T; func benignNilTypeSwitch(x any) { switch x.(type) { case nil: case int: } }`),
			"bench_test.go":           parseSynthetic("assay", `import "testing"; var _ *testing.B`),
		}
		ap.xtestFiles = map[string]*ast.File{
			"example_test.go": parseSynthetic("assay_test", "import \"fmt\"\nfunc ExampleCheck() {\n\tfmt.Println(\"ok\")\n\t// Output:\n\t// ok\n}\nfunc ExampleBool() {\n\tfmt.Println(\"true\")\n\t// Output:\n\t// true\n}\n"),
		}
		miniBase.specDocs = map[string]string{
			"README.md": "# Spec Stub\n\n**REQ-stub-control** (Spec): Minimal valid control.\n",
		}
	}
	if err := auditModuleCorpus(stdImp, miniBase); err != nil {
		t.Fatalf("minimal valid control corpus failed auditModuleCorpus: %v", err)
	}

	mustReject := func(name, wantSub string, mutate func(*moduleCorpusSnapshot)) {
		t.Helper()
		cp := cloneModuleCorpus(miniBase)
		mutate(cp)
		err := auditModuleCorpus(stdImp, cp)
		if err == nil {
			t.Fatalf("%s: analyzer silently accepted injected structural fault (wanted %q)", name, wantSub)
		}
		if !strings.Contains(err.Error(), wantSub) {
			t.Fatalf("%s: analyzer error = %q, missing expected %q", name, err.Error(), wantSub)
		}
	}

	// 1. Module boundary, go.mod, nested go.mod, external lookalike paths, and DAG self-tests (AST-driven):
	mustReject("external_go_mod_require", "forbidden go.mod directive", func(c *moduleCorpusSnapshot) {
		c.goModText += "\nrequire example.com/ext v1.0.0\n"
	})
	mustReject("go_sum_present", "unexpected go.sum", func(c *moduleCorpusSnapshot) {
		c.hasGoSum = true
	})
	mustReject("nested_go_mod_present", "unexpected nested go.mod", func(c *moduleCorpusSnapshot) {
		c.nestedGoMods = []string{"submod"}
	})
	mustReject("old_go_version", "< 1.25", func(c *moduleCorpusSnapshot) {
		c.goModText = "module github.com/greatliontech/assay\n\ngo 1.24\n"
	})
	mustReject("wrong_license", "LICENSE missing Apache License", func(c *moduleCorpusSnapshot) {
		c.license = "MIT License"
	})
	mustReject("non_test_harness_package", "module packages =", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath+"/internal/testharness"] = &parsedPkgSnapshot{
			importPath:  assayModulePath + "/internal/testharness",
			prodPkgName: "testharness",
			prodFiles:   map[string]*ast.File{"h.go": parseSynthetic("testharness", "func H() {}")},
		}
	})
	mustReject("lookalike_external_module_prefix", "imports external non-stdlib package", func(c *moduleCorpusSnapshot) {
		c.pkgs[lawPkgPath].prodFiles["inj_ext.go"] = parseSynthetic("law", `import _ "github.com/greatliontech/assay-extra/foo"`)
	})
	mustReject("law_imports_internal_via_ast", "disallowed in-module package", func(c *moduleCorpusSnapshot) {
		c.pkgs[lawPkgPath].prodFiles["inj_int.go"] = parseSynthetic("law", `import _ "github.com/greatliontech/assay/internal/ir"`)
	})
	mustReject("law_test_imports_internal_via_ast", "disallowed in-module package", func(c *moduleCorpusSnapshot) {
		c.pkgs[lawPkgPath].xtestFiles["law_models_test.go"] = appendDeclsToFile(
			c.pkgs[lawPkgPath].xtestFiles["law_models_test.go"], "law_test",
			`import _ "github.com/greatliontech/assay/internal/ir"`,
		)
	})
	mustReject("level1_kernel_imports_root_assay_via_ast", "disallowed in-module package", func(c *moduleCorpusSnapshot) {
		c.pkgs[shrinkPkgPath].testFiles["shrink_models_test.go"] = appendDeclsToFile(
			c.pkgs[shrinkPkgPath].testFiles["shrink_models_test.go"], "shrink",
			`import _ "github.com/greatliontech/assay"`,
		)
	})
	mustReject("stray_test_shard_file", "want canonical", func(c *moduleCorpusSnapshot) {
		c.pkgs[irPkgPath].testFiles["ir_extra_shard_test.go"] = parseSynthetic("ir", "")
	})

	// 2. Static & runtime purity self-tests (AST-driven imports, var _ = fn(), syscall/filepath/rand/os):
	mustReject("prod_cgo_import_via_ast", "uses cgo", func(c *moduleCorpusSnapshot) {
		c.pkgs[irPkgPath].prodFiles["inj_cgo.go"] = parseSynthetic("ir", `import "C"`)
	})
	mustReject("prod_init_func", "forbidden init()", func(c *moduleCorpusSnapshot) {
		c.pkgs[irPkgPath].prodFiles["inj_init.go"] = parseSynthetic("ir", "func init() {}")
	})
	mustReject("prod_nonblank_package_var", "non-blank package-level var", func(c *moduleCorpusSnapshot) {
		c.pkgs[irPkgPath].prodFiles["inj_var.go"] = parseSynthetic("ir", "var leakedGlobalState = 1")
	})
	mustReject("prod_runner_other_nonblank_var", "non-blank package-level var \"extraRunnerScopeVar\"", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"var activeCheckScopes checkScopeGuard",
			"var activeCheckScopes checkScopeGuard\nvar extraRunnerScopeVar checkScopeGuard",
		)
	})
	mustReject("prod_runner_wrong_type_active_check_scopes", "non-blank package-level var \"activeCheckScopes\"", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"var activeCheckScopes checkScopeGuard",
			"type wrongScopeGuard struct{ checkScopeGuard }\nvar activeCheckScopes wrongScopeGuard",
		)
	})
	mustReject("prod_runner_mutated_check_scope_guard_struct", "non-blank package-level var \"activeCheckScopes\"", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"active map[any]struct{}",
			"active map[any]struct{}\n\tleaked int",
		)
	})
	mustReject("prod_runner_active_check_scopes_with_initializer", "non-blank package-level var \"activeCheckScopes\"", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"var activeCheckScopes checkScopeGuard",
			"var activeCheckScopes = checkScopeGuard{}",
		)
	})
	mustReject("prod_active_check_scopes_in_other_root_file", "assay/inj_scope.go declares non-blank package-level var \"activeCheckScopes\"", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"var activeCheckScopes checkScopeGuard",
			"",
		)
		c.pkgs[assayModulePath].prodFiles["inj_scope.go"] = parseSynthetic("assay", "var activeCheckScopes checkScopeGuard\n")
	})
	mustReject("prod_active_check_scopes_in_law", "assay/law/inj_scope.go declares non-blank package-level var \"activeCheckScopes\"", func(c *moduleCorpusSnapshot) {
		c.pkgs[lawPkgPath].prodFiles["inj_scope.go"] = parseSynthetic("law", "import \"sync\"\ntype checkScopeGuard struct { mu sync.Mutex; active map[any]struct{} }\nvar activeCheckScopes checkScopeGuard\n")
	})
	mustReject("prod_active_check_scopes_in_internal", "internal/ir/inj_scope.go declares non-blank package-level var \"activeCheckScopes\"", func(c *moduleCorpusSnapshot) {
		c.pkgs[irPkgPath].prodFiles["inj_scope.go"] = parseSynthetic("ir", "import \"sync\"\ntype checkScopeGuard struct { mu sync.Mutex; active map[any]struct{} }\nvar activeCheckScopes checkScopeGuard\n")
	})
	mustReject("prod_check_missing_claim_testing_t_scope", "REQ-run-entrypoints: Check prologue steps", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"\trawCfg := applyRunOptions(opts)\n\tclaimTestingTScope(t)\n\tid := extractRunIdentity(t, reflect.ValueOf(prop).Pointer())",
			"\trawCfg := applyRunOptions(opts)\n\tid := extractRunIdentity(t, reflect.ValueOf(prop).Pointer())",
		)
	})
	mustReject("prod_check_claim_before_preconditions", "REQ-run-entrypoints: Check prologue steps", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"\tvalidateOuterTB(t, \"Check\")\n\tif prop == nil {\n\t\tpanic(\"assay: Check requires non-nil property\")\n\t}\n\trawCfg := applyRunOptions(opts)\n\tclaimTestingTScope(t)",
			"\tvalidateOuterTB(t, \"Check\")\n\tclaimTestingTScope(t)\n\tif prop == nil {\n\t\tpanic(\"assay: Check requires non-nil property\")\n\t}\n\trawCfg := applyRunOptions(opts)",
		)
	})
	mustReject("prod_check_claim_wrong_arg", "REQ-run-entrypoints: Check prologue steps", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"\tclaimTestingTScope(t)\n\tid := extractRunIdentity(t, reflect.ValueOf(prop).Pointer())",
			"\tclaimTestingTScope(nil)\n\tid := extractRunIdentity(t, reflect.ValueOf(prop).Pointer())",
		)
	})
	mustReject("prod_check_conditional_claim_testing_t_scope", "REQ-run-entrypoints: Check prologue steps", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"\tclaimTestingTScope(t)\n\tid := extractRunIdentity(t, reflect.ValueOf(prop).Pointer())",
			"\tif false {\n\t\tclaimTestingTScope(t)\n\t}\n\tid := extractRunIdentity(t, reflect.ValueOf(prop).Pointer())",
		)
	})
	mustReject("prod_check_deferred_claim_testing_t_scope", "REQ-run-entrypoints: Check prologue steps", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"\tclaimTestingTScope(t)\n\tid := extractRunIdentity(t, reflect.ValueOf(prop).Pointer())",
			"\tdefer claimTestingTScope(t)\n\tid := extractRunIdentity(t, reflect.ValueOf(prop).Pointer())",
		)
	})
	mustReject("prod_assert_shrinks_missing_claim_testing_t_scope", "REQ-run-entrypoints: AssertShrinks prologue steps", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"\trawCfg := applyRunOptions(opts)\n\tclaimTestingTScope(t)\n\tid := extractRunIdentity(t, reflect.ValueOf(fault).Pointer())",
			"\trawCfg := applyRunOptions(opts)\n\tid := extractRunIdentity(t, reflect.ValueOf(fault).Pointer())",
		)
	})
	mustReject("prod_assert_shrinks_claim_before_preconditions", "REQ-run-entrypoints: AssertShrinks prologue steps", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"\tif minimal == nil {\n\t\tpanic(\"assay: AssertShrinks requires non-nil minimal predicate\")\n\t}\n\trawCfg := applyRunOptions(opts)\n\tclaimTestingTScope(t)",
			"\tclaimTestingTScope(t)\n\tif minimal == nil {\n\t\tpanic(\"assay: AssertShrinks requires non-nil minimal predicate\")\n\t}\n\trawCfg := applyRunOptions(opts)",
		)
	})
	mustReject("prod_assert_shrinks_claim_wrong_arg", "REQ-run-entrypoints: AssertShrinks prologue steps", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"\tclaimTestingTScope(t)\n\tid := extractRunIdentity(t, reflect.ValueOf(fault).Pointer())",
			"\tclaimTestingTScope(nil)\n\tid := extractRunIdentity(t, reflect.ValueOf(fault).Pointer())",
		)
	})
	mustReject("prod_assert_shrinks_conditional_claim_testing_t_scope", "REQ-run-entrypoints: AssertShrinks prologue steps", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"\tclaimTestingTScope(t)\n\tid := extractRunIdentity(t, reflect.ValueOf(fault).Pointer())",
			"\tif false {\n\t\tclaimTestingTScope(t)\n\t}\n\tid := extractRunIdentity(t, reflect.ValueOf(fault).Pointer())",
		)
	})
	mustReject("prod_assert_shrinks_deferred_claim_testing_t_scope", "REQ-run-entrypoints: AssertShrinks prologue steps", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"\tclaimTestingTScope(t)\n\tid := extractRunIdentity(t, reflect.ValueOf(fault).Pointer())",
			"\tdefer claimTestingTScope(t)\n\tid := extractRunIdentity(t, reflect.ValueOf(fault).Pointer())",
		)
	})
	mustReject("prod_sync_once_forbidden", "disallowed sync.Once", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_sync_once.go"] = parseSynthetic("assay", "import \"sync\"\nfunc badOnce() { var o sync.Once; o.Do(func() {}) }\n")
	})
	mustReject("prod_check_scope_guard_extra_method", "non-blank package-level var \"activeCheckScopes\"", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_guard_method.go"] = parseSynthetic("assay", "func (g *checkScopeGuard) extra() { _ = g }\n")
	})
	mustReject("prod_active_check_scopes_used_outside_claim_helper", "references activeCheckScopes outside runner.go claimTestingTScope", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_scope_read.go"] = parseSynthetic("assay", "func leakActiveScopesCount() int { return len(activeCheckScopes.active) }\n")
	})
	mustReject("prod_claim_testing_t_scope_called_outside_check", "references claimTestingTScope outside runner.go Check/AssertShrinks", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_claim_call.go"] = parseSynthetic("assay", "func bypassClaim(t TB) { claimTestingTScope(t) }\n")
	})
	mustReject("prod_blank_var_disguised_init_call", "executes function call inside package-level blank var", func(c *moduleCorpusSnapshot) {
		c.pkgs[irPkgPath].prodFiles["inj_blank_call.go"] = parseSynthetic("ir", "func sideEffect() int { return 1 }\nvar _ = sideEffect()")
	})
	mustReject("prod_forbidden_time_import_via_ast", "disallowed stdlib package \"time\"", func(c *moduleCorpusSnapshot) {
		c.pkgs[irPkgPath].prodFiles["inj_time.go"] = parseSynthetic("ir", `import _ "time"`)
	})
	mustReject("prod_forbidden_syscall_import_via_ast", "disallowed stdlib package \"syscall\"", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_sys.go"] = parseSynthetic("assay", `import _ "syscall"`)
	})
	mustReject("prod_os_import_outside_root", "disallowed stdlib package \"os\"", func(c *moduleCorpusSnapshot) {
		c.pkgs[lawPkgPath].prodFiles["inj_os.go"] = parseSynthetic("law", `import _ "os"`)
	})
	mustReject("prod_testing_short_call", "disallowed testing.Short", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_short.go"] = parseSynthetic("assay", `import "testing"; func badShort() bool { return testing.Short() }`)
	})
	mustReject("prod_unsolicited_fs_call", "disallowed os.ReadFile", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_fs.go"] = parseSynthetic("assay", `import "os"; func badFS() { _, _ = os.ReadFile("x") }`)
	})
	mustReject("prod_os_file_method_call", "disallowed os.WriteString", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_os_method.go"] = parseSynthetic("assay", `import "os"; func badStderrWrite() { _, _ = os.Stderr.WriteString("x") }`)
	})
	mustReject("prod_filepath_glob_call", "disallowed filepath.Glob", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_fp.go"] = parseSynthetic("assay", `import "path/filepath"; func badGlob() { _, _ = filepath.Glob("*") }`)
	})
	mustReject("prod_global_rand_v2_call", "process-global math/rand/v2.IntN", func(c *moduleCorpusSnapshot) {
		c.pkgs[ctPkgPath].prodFiles["inj_rand.go"] = parseSynthetic("choicetree", `import "math/rand/v2"; func badGlobalRand() int { return rand.IntN(10) }`)
	})
	mustReject("prod_context_withtimeout_wallclock_call", "disallowed context.WithTimeout", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_ctx_timeout.go"] = parseSynthetic("assay", `import "context"; func badTimeout(ctx context.Context) { _, cancel := context.WithTimeout(ctx, 1000); cancel() }`)
	})
	mustReject("prod_fmt_println_ambient_stdout_call", "disallowed fmt.Println", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_fmt_stdout.go"] = parseSynthetic("assay", `import "fmt"; func badStdout() { fmt.Println("hi") }`)
	})
	mustReject("prod_runtime_debug_import_in_law", "disallowed stdlib package \"runtime/debug\"", func(c *moduleCorpusSnapshot) {
		c.pkgs[lawPkgPath].prodFiles["inj_dbg.go"] = parseSynthetic("law", `import _ "runtime/debug"`)
	})
	mustReject("prod_runtime_debug_import_in_internal_ir", "disallowed stdlib package \"runtime/debug\"", func(c *moduleCorpusSnapshot) {
		c.pkgs[irPkgPath].prodFiles["inj_dbg.go"] = parseSynthetic("ir", `import _ "runtime/debug"`)
	})
	mustReject("prod_runtime_debug_setgcpercent_call", "disallowed runtime/debug.SetGCPercent", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_gc.go"] = parseSynthetic("assay", `import "runtime/debug"; func badGC() int { return debug.SetGCPercent(100) }`)
	})
	mustReject("prod_runtime_debug_disallowed_buildinfo_field", "disallowed runtime/debug member GoVersion", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_biver.go"] = parseSynthetic("assay", `import "runtime/debug"; func badVer(bi *debug.BuildInfo) string { return bi.GoVersion }`)
	})
	mustReject("godoc_leaks_spanpermslice_jargon", "leaks internal IR jargon \"SpanPermSlice\"", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "generators.go", "generators.go",
			"// PermSlice returns a generator",
			"// PermSlice wraps SpanPermSlice and returns a generator",
		)
	})

	// 3. Surface, member-closure, option-hierarchy, and state-ops structural self-tests:
	mustReject("out_of_scope_public_export", "exported symbols =", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_export.go"] = parseSynthetic("assay", "func ExportedReplayTokenHelper() {}")
	})
	mustReject("out_of_scope_method_on_gen", "*assay.Gen exported methods =", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_gen_method.go"] = parseSynthetic("assay", "func (g *Gen[V]) WithShrinker(fn func(V) []V) *Gen[V] { return g }")
	})
	mustReject("exported_field_on_opaque_gen", "opaque type assay.Gen exposes exported struct field", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "assay.go", "assay.go",
			"type Gen[V any] struct {",
			"type Gen[V any] struct {\n\tLeaked int",
		)
	})
	mustReject("stats_field_type_mutation", "REQ-run-tb-surface: Stats field", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "assay.go", "assay.go",
			"Seed uint64",
			"Seed int64",
		)
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"Stats{Seed: env.cfg.seed}",
			"Stats{Seed: int64(env.cfg.seed)}",
		)
	})
	mustReject("driver_stats_field_type_mutation", "REQ-state-ops: DriverStats field", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "assay.go", "assay.go",
			"EarlyStops int",
			"EarlyStops uint64",
		)
		replaceProdFile(c, assayModulePath, "runner.go", "runner.go",
			"stats.Driver.EarlyStops += tr.driverEarly",
			"stats.Driver.EarlyStops += uint64(tr.driverEarly)",
		)
	})
	mustReject("direct_string_option_constructor_added", "exported symbols =", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_stropt.go"] = parseSynthetic("assay", "func DirectStringOpt() StringOption { return nil }")
	})
	mustReject("option_constructor_wrong_return_interface", "WithSeed returns \"SwarmOption\", want Option", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "assay.go", "assay.go",
			"func WithSeed(seed uint64) Option {\n\treturn funcRunOption(func(cfg *runConfig) {\n\t\tcfg.seed = seed\n\t\tcfg.hasSeed = true\n\t})\n}",
			"func WithSeed(seed uint64) SwarmOption { _ = seed; return swarmOpt{} }",
		)
	})
	mustReject("call_exposes_forbidden_exec_method", "assay.Call exported methods =", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_call_exec.go"] = parseSynthetic("assay", "func (c Call[M, S]) Exec(tb TB, s S) {}")
	})
	mustReject("law_codec_exposes_forbidden_method", "law.Codec exported methods =", func(c *moduleCorpusSnapshot) {
		c.pkgs[lawPkgPath].prodFiles["inj_codec_method.go"] = parseSynthetic("law", "// Extra is forbidden.\nfunc (c Codec[V]) Extra() {}")
	})
	mustReject("law_fault_exposes_forbidden_method", "*law.Fault exported methods =", func(c *moduleCorpusSnapshot) {
		c.pkgs[lawPkgPath].prodFiles["inj_fault_method.go"] = parseSynthetic("law", "// Extra is forbidden.\nfunc (f *Fault[V, R]) Extra() {}")
	})
	mustReject("unexported_return_type_on_export", "returns unexported type", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, lawPkgPath, "law.go", "law/law.go",
			"func BytesEqual() Diff[[]byte] {\n\treturn func(got, want []byte) string {",
			"type hiddenDiff func([]byte, []byte) string\nfunc BytesEqual() hiddenDiff {\n\treturn func(got, want []byte) string {",
		)
	})
	mustReject("errdiff_non_alias_defined_type_rejected", "law.ErrDiff must be type alias = Diff[error]", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, lawPkgPath, "law.go", "law/law.go",
			"type ErrDiff = Diff[error]",
			"type ErrDiff func(got, want error) string",
		)
	})
	mustReject("errdiff_raw_func_alias_rejected", "law.ErrDiff must be type alias = Diff[error]", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, lawPkgPath, "law.go", "law/law.go",
			"type ErrDiff = Diff[error]",
			"type ErrDiff = func(got, want error) string",
		)
	})
	mustReject("model_type_param_leak_on_invariant_callback", "WithInvariant signature =", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "state.go", "state.go",
			"func WithInvariant[M, S, Snap any](drv *Driver[M, S], snapFn func(*M) Snap, checkFn func(*T, S, Snap)) *Driver[M, S]",
			"func WithInvariant[M, S, Snap any](drv *Driver[M, S], snapFn func(*M) Snap, checkFn func(*T, S, *M)) *Driver[M, S]",
			"checkFn(t, s, snap)",
			"_ = snap; checkFn(t, s, m)",
		)
	})

	// 4. Direct unit checks on typeReferencesTypeParam & typeContainsUnexported over embedded interface unions
	//    plus harness and spy outer-authority stratification self-tests:
	{
		tp := types.NewTypeParam(types.NewTypeName(0, nil, "M", nil), types.Universe.Lookup("any").Type())
		term := types.NewTerm(true, types.NewPointer(tp))
		emb := types.NewInterfaceType(nil, []types.Type{types.NewUnion([]*types.Term{term})})
		emb.Complete()
		outer := types.NewInterfaceType(nil, []types.Type{emb})
		outer.Complete()
		if typeReferencesTypeParam(outer, nil, make(map[types.Type]bool)) {
			t.Fatalf("typeReferencesTypeParam returned true for nil target")
		}
		if !typeReferencesTypeParam(outer, tp, make(map[types.Type]bool)) {
			t.Fatalf("typeReferencesTypeParam failed to detect ~*M inside embedded interface union")
		}
		unexpNamed := types.NewNamed(types.NewTypeName(0, types.NewPackage(assayModulePath, "assay"), "secretBox", nil), types.Typ[types.Int], nil)
		unexpTerm := types.NewTerm(true, unexpNamed)
		unexpIface := types.NewInterfaceType(nil, []types.Type{types.NewUnion([]*types.Term{unexpTerm})})
		unexpIface.Complete()
		tpConstrained := types.NewTypeParam(types.NewTypeName(0, nil, "T", nil), unexpIface)
		if bad, ok := typeContainsUnexported(tpConstrained, make(map[types.Type]bool)); !ok || !strings.Contains(bad, "secretBox") {
			t.Fatalf("typeContainsUnexported failed on TypeParam constrained by embedded union: (%q, %v)", bad, ok)
		}
		// Generic type alias (Go 1.25) with phantom type parameter: type Drop[X any] = int.
		aliasTP := types.NewTypeParam(types.NewTypeName(0, nil, "X", nil), types.Universe.Lookup("any").Type())
		genericAlias := types.NewAlias(types.NewTypeName(0, types.NewPackage(assayModulePath, "assay"), "Drop", nil), types.Typ[types.Int])
		genericAlias.SetTypeParams([]*types.TypeParam{aliasTP})
		instUnexpAlias, err := types.Instantiate(nil, genericAlias, []types.Type{unexpNamed}, false)
		if err != nil {
			t.Fatalf("Instantiate generic alias unexported: %v", err)
		}
		if bad, ok := typeContainsUnexported(instUnexpAlias, make(map[types.Type]bool)); !ok || !strings.Contains(bad, "secretBox") {
			t.Fatalf("typeContainsUnexported missed phantom generic Alias type argument: (%q, %v)", bad, ok)
		}
		instTPAlias, err := types.Instantiate(nil, genericAlias, []types.Type{tp}, false)
		if err != nil {
			t.Fatalf("Instantiate generic alias type param: %v", err)
		}
		if !typeReferencesTypeParam(instTPAlias, tp, make(map[types.Type]bool)) {
			t.Fatalf("typeReferencesTypeParam missed phantom generic Alias type argument")
		}
	}

	mustReject("level0_self_test_without_detect_name_calls_check", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
func helperCallingCheckInL0(tb TB) { Check(tb, func(*T) {}) }
func TestInjectedLevel0PlainName(t *testing.T) { helperCallingCheckInL0(newSpyTB(t, "x")) }
`)
	})
	mustReject("level0_interface_dispatch_calls_check", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type l0SneakIface interface { fire(*testing.T) }
type l0SneakImpl struct{}
func (l0SneakImpl) fire(t *testing.T) { Check(newSpyTB(t, "x"), func(*T) {}) }
func makeL0Sneak() l0SneakIface { return l0SneakImpl{} }
func TestInjectedInterfaceLevel0(t *testing.T) { var r l0SneakIface = makeL0Sneak(); r.fire(t) }
`)
	})
	mustReject("level0_var_closure_calls_internal_runner_env", "transitively invokes github.com/greatliontech/assay.newRunnerEnv", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
var l0SneakyClosure = func(t *testing.T) { _ = newRunnerEnv(newSpyTB(t, "x"), resolvedConfig{}) }
func TestInjectedVarLevel0(t *testing.T) { l0SneakyClosure(t) }
`)
	})
	mustReject("level0_generic_method_calls_run_one_trial", "transitively invokes (*github.com/greatliontech/assay.runnerEnv).runOneTrial", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type l0GenericBox[V any] struct{}
func (l0GenericBox[V]) fire() { var env *runnerEnv; env.runOneTrial(trialSpec{}, func(*T) {}) }
func TestInjectedGenericLevel0(t *testing.T) { l0GenericBox[int]{}.fire() }
`)
	})
	mustReject("level2_test_passes_testing_t_directly", "passes or widens *testing.T", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestDirectTestingTAuthority(t *testing.T) { (Check)(t, func(*T) {}) }
`)
	})
	mustReject("level2_subtest_passes_testing_t_to_check_rejected", "passes or widens *testing.T", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestSubtestDirectCheckRejected(t *testing.T) {
	t.Run("sub", func(st *testing.T) { Check(st, func(*T) {}) })
}
`)
	})
	mustReject("level2_nil_var_testing_t_to_check_rejected", "passes or widens *testing.T", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestNilVarTestingTToCheckRejected(t *testing.T) {
	_ = t
	var nilT *testing.T
	Check(nilT, func(*T) {})
}
`)
	})
	mustReject("level2_testing_b_to_claim_testing_t_scope_rejected", "passes or widens *testing.B", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["bench_test.go"]
		c.pkgs[assayModulePath].testFiles["bench_test.go"] = appendDeclsToFile(orig, "assay", `
func BenchmarkBadClaimScopeB(b *testing.B) { claimTestingTScope(b) }
`)
	})
	mustReject("level0_calls_claim_testing_t_scope_rejected", "transitively invokes github.com/greatliontech/assay.claimTestingTScope", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
func TestL0CallsClaimTestingTScope(t *testing.T) { claimTestingTScope(newSpyTB(t, "x")) }
`)
	})
	mustReject("level0_accesses_active_check_scopes_rejected", "Level-0 test github.com/greatliontech/assay.TestL0AccessesActiveCheckScopes transitively invokes (*github.com/greatliontech/assay.checkScopeGuard).claim", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
func TestL0AccessesActiveCheckScopes(t *testing.T) {
	_ = t
	_ = len(activeCheckScopes.active)
}
`)
	})
	mustReject("level0_uncalled_helper_accesses_active_check_scopes_rejected", "accesses activeCheckScopes outside TestCheckTestingTScopeIsolationAndGuardRaces", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
func deadL0ScopeHelper() int { return len(activeCheckScopes.active) }
`)
	})
	mustReject("level2_claim_testing_t_scope_outside_isolation_test_rejected", "passes or widens *testing.T", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestModelsCallsClaimTestingTScope(t *testing.T) { claimTestingTScope(t) }
`)
	})
	mustReject("level2_spy_claim_testing_t_scope_outside_isolation_test_rejected", "invokes claimTestingTScope outside TestCheckTestingTScopeIsolationAndGuardRaces", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestModelsSpyClaimTestingTScope(t *testing.T) { claimTestingTScope(newSpyTB(t, "x")) }
`)
	})
	mustReject("level2_accesses_active_check_scopes_outside_isolation_test_rejected", "accesses activeCheckScopes outside TestCheckTestingTScopeIsolationAndGuardRaces", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestModelsAccessesActiveCheckScopes(t *testing.T) {
	_ = t
	_ = len(activeCheckScopes.active)
}
`)
	})
	mustReject("level2_test_passes_testing_tb_interface", "passes or widens testing.TB", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func helperWithStdTB(tb testing.TB) { runMakeFuzzTarget(tb, func(*T) {}, nil) }
`)
	})
	mustReject("level2_new_runner_env_direct_testing_t", "passes or widens *testing.T", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestNewRunnerEnvTestingT(t *testing.T) {
	env := newRunnerEnv(t, resolvedConfig{checks: 1})
	env.executeSearch(func(*T) {})
}
`)
	})
	mustReject("level2_helper_forwards_testing_t_into_assay_tb", "passes or widens *testing.T", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func forwardAssayTB(tb TB) { Check(tb, func(*T) {}) }
func TestForwardedTestingTAuthority(t *testing.T) { forwardAssayTB(t) }
`)
	})
	mustReject("level2_return_and_multi_assign_widening", "passes or widens *testing.T", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func pairStdTB(t *testing.T) (int, TB) { return 0, t }
func TestMultiReturnStdTB(t *testing.T) { _, tb := pairStdTB(t); Check(tb, func(*T) {}) }
`)
	})
	mustReject("level2_range_over_tb_slice_widening", "passes or widens *testing.T", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestRangeTBSlice(t *testing.T) { for _, tb := range []TB{t} { Check(tb, func(*T) {}) } }
`)
	})
	mustReject("level2_append_into_tb_slice_widening", "passes or widens *testing.T", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestAppendTBSlice(t *testing.T) { var xs []TB; xs = append(xs, t); Check(xs[0], func(*T) {}) }
`)
	})
	mustReject("level2_type_switch_to_assay_tb", "REQ-harn-stratification", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestTypeSwitchTB(t *testing.T) {
	switch tb := any(t).(type) {
	case TB:
		Check(tb, func(*T) {})
	}
}
`)
	})
	mustReject("level2_composite_callback_any_laundering", "REQ-harn-stratification", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestCompositeAnyCallback(t *testing.T) {
	s := struct{ fn func(any) }{fn: func(x any) { Check(x.(TB), func(*T) {}) }}
	s.fn(t)
}
`)
	})
	mustReject("level2_aliases_runner_entrypoint_value", "aliases runner entrypoint Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestAliasedCheck(t *testing.T) { chk := Check; chk(newSpyTB(t, "a"), func(*T) {}) }
`)
	})
	mustReject("level2_reflect_valueof_runner_entrypoint_rejected", "aliases runner entrypoint Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_contracts_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_contracts_test.go"] = appendDeclsToFile(orig, "assay", `
func TestReflectValueOfCheckRejected(t *testing.T) { _ = reflect.ValueOf(Check) }
`)
	})
	mustReject("level2_ad_hoc_assay_tb_struct_rejected", "defines disallowed assay.TB implementation forgedForwardingTB", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
type forgedForwardingTB struct {
	*spyTB
}
`)
	})
	mustReject("level2_anonymous_assay_tb_struct_rejected", "constructs anonymous type implementing assay.TB", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestAnonAssayTB(t *testing.T) {
	Check(struct{ *spyTB }{newSpyTB(t, "x")}, func(*T) {})
}
`)
	})
	mustReject("level2_spytb_verdict_forwarding_rejected", "forwards verdict authority", func(c *moduleCorpusSnapshot) {
		origBytes, err := os.ReadFile("assay_harness_test.go")
		if err != nil {
			t.Fatal(err)
		}
		mutSrc := strings.Replace(string(origBytes),
			"func (s *spyTB) Fail() {",
			"func (s *spyTB) Fail() {\n\ts.parent.Fail()",
			1,
		)
		af, err := parser.ParseFile(c.fset, "assay_harness_mut_test.go", mutSrc, 0)
		if err != nil {
			t.Fatal(err)
		}
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = af
	})
	mustReject("level2_generic_struct_type_param_laundering", "instantiates generic genericTBBox with authority type argument *testing.T", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
type genericTBBox[X TB] struct{ val X }
func (b genericTBBox[X]) run() { Check(b.val, func(*T) {}) }
func TestGenericStructBypass(t *testing.T) { genericTBBox[*testing.T]{val: t}.run() }
`)
	})
	mustReject("level2_generic_func_value_instantiation_laundering", "instantiates generic genericCheckFn with authority type argument *testing.T", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func genericCheckFn[X TB](x X) { Check(x, func(*T) {}) }
func TestGenericFuncValBypass(t *testing.T) { f := genericCheckFn[*testing.T]; f(t) }
`)
	})
	mustReject("level2_bound_method_value_extraction_rejected", "extracted bound method value Errorf", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestBoundMethodVal(t *testing.T) { ef := t.Errorf; _ = ef }
`)
	})
	mustReject("level2_subinterface_widening_to_any_rejected", "passes or widens github.com/greatliontech/assay.l2FailReporter", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestSubIfaceToAny(t *testing.T) { var r l2FailReporter = t; var x any = r; _ = x }
`)
	})
	mustReject("level0_anon_interface_and_outer_struct_dispatch", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type l0AnonImpl struct{}
func (l0AnonImpl) fire(t *testing.T) { Check(newSpyTB(t, "x"), func(*T) {}) }
type l0OuterHolder struct{ inner l0AnonImpl }
func TestInjectedAnonInterfaceLevel0(t *testing.T) {
	var h l0OuterHolder
	var r interface{ fire(*testing.T) } = h.inner
	r.fire(t)
}
`)
	})
	mustReject("level0_test_init_func_forbidden", "declares forbidden pre-test init()", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func init() {}
`)
	})
	mustReject("level0_test_pkg_var_iife_calls_runner", "transitively invokes github.com/greatliontech/assay.newRunnerEnv", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
var _ = func() int { _ = newRunnerEnv(newSpyTB(nil, "x"), resolvedConfig{}); return 0 }()
`)
	})
	mustReject("level2_tuple_multi_return_widening_rejected", "REQ-harn-stratification", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func launderTuple(t *testing.T) (*testing.T, int) { return t, 0 }
func TestTupleWidening(t *testing.T) {
	var tb TB
	var n int
	tb, n = launderTuple(t)
	_ = n
	Check(tb, func(*T) {})
}
`)
	})
	mustReject("level2_map_comma_ok_tuple_widening_rejected", "REQ-harn-stratification", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestCommaOkMapWidening(t *testing.T) {
	m := map[int]*testing.T{0: t}
	var tb TB
	var ok bool
	tb, ok = m[0]
	_ = ok
	Check(tb, func(*T) {})
}
`)
	})
	mustReject("level2_range_over_std_tb_slice_rejected", "REQ-harn-stratification", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestRangeAssignStdTB(t *testing.T) {
	var tb TB
	for _, tb = range []*testing.T{t} {
		Check(tb, func(*T) {})
	}
}
`)
	})
	mustReject("level2_reflect_valueof_container_carrier_rejected", "REQ-harn-stratification", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_contracts_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_contracts_test.go"] = appendDeclsToFile(orig, "assay", `
func TestReflectContainerCarrier(t *testing.T) {
	var tb TB
	reflect.ValueOf(&tb).Elem().Set(reflect.ValueOf([]*testing.T{t}).Index(0))
	Check(tb, func(*T) {})
}
`)
	})
	mustReject("level2_spytb_pkg_var_hook_forwarding_rejected", "REQ-harn-stratification", func(c *moduleCorpusSnapshot) {
		origBytes, err := os.ReadFile("assay_harness_test.go")
		if err != nil {
			t.Fatal(err)
		}
		mutSrc := strings.Replace(string(origBytes),
			"func (s *spyTB) Fail() {",
			"var spyFailHook func(*spyTB)\nfunc (s *spyTB) Fail() {\n\tif spyFailHook != nil { spyFailHook(s) }",
			1,
		) + "\nfunc TestAssignSpyHook(t *testing.T) { spyFailHook = func(s *spyTB) { s.parent.Fail() } }\n"
		af, err := parser.ParseFile(c.fset, "assay_harness_pkgvar_test.go", mutSrc, 0)
		if err != nil {
			t.Fatal(err)
		}
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = af
	})
	mustReject("level2_spytb_interface_dispatch_forwarding_rejected", "forwards verdict authority", func(c *moduleCorpusSnapshot) {
		origBytes, err := os.ReadFile("assay_harness_test.go")
		if err != nil {
			t.Fatal(err)
		}
		mutSrc := strings.Replace(string(origBytes),
			"func (s *spyTB) Fail() {",
			"type spyHookIface interface{ notify(*spyTB) }\ntype badHook struct{}\nfunc (badHook) notify(s *spyTB) { s.parent.Fail() }\nfunc makeSpyHook() spyHookIface { return badHook{} }\nfunc (s *spyTB) Fail() {\n\tmakeSpyHook().notify(s)",
			1,
		)
		af, err := parser.ParseFile(c.fset, "assay_harness_ifhook_test.go", mutSrc, 0)
		if err != nil {
			t.Fatal(err)
		}
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = af
	})
	mustReject("level2_spytb_ctx_field_type_mutation_rejected", "spyTB.ctx must have exact type context.Context", func(c *moduleCorpusSnapshot) {
		origBytes, err := os.ReadFile("assay_harness_test.go")
		if err != nil {
			t.Fatal(err)
		}
		mutSrc := strings.Replace(string(origBytes),
			"ctx         context.Context",
			"ctx         any",
			1,
		)
		mutSrc = strings.Replace(mutSrc,
			"func (s *spyTB) Context() context.Context { return s.ctx }",
			"func (s *spyTB) Context() context.Context { return context.Background() }",
			1,
		)
		af, err := parser.ParseFile(c.fset, "assay_harness_ctx_test.go", mutSrc, 0)
		if err != nil {
			t.Fatal(err)
		}
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = af
	})
	mustReject("level0_multi_embedded_promoted_interface_dispatch", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type l0EmbA struct{}
func (l0EmbA) step1() {}
type l0EmbB struct{}
func (l0EmbB) step2(t *testing.T) { Check(newSpyTB(t, "x"), func(*T) {}) }
type l0Combined struct { l0EmbA; l0EmbB }
type l0TwoStepIface interface { step1(); step2(*testing.T) }
func TestMultiEmbeddedPromotedL0(t *testing.T) {
	var r l0TwoStepIface = l0Combined{}
	r.step2(t)
}
`)
	})
	mustReject("level0_instantiated_generic_receiver_interface_dispatch", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type l0GenImpl[V any] struct{}
func (l0GenImpl[V]) fire(_ V, t *testing.T) { Check(newSpyTB(t, "x"), func(*T) {}) }
func TestGenericReceiverInterfaceL0(t *testing.T) {
	var r interface{ fire(int, *testing.T) } = l0GenImpl[int]{}
	r.fire(1, t)
}
`)
	})
	mustReject("level0_xtest_cross_suite_pkg_var_init_rejected", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		delete(c.pkgs[assayModulePath].testFiles, "bench_test.go")
		c.pkgs[assayModulePath].xtestFiles["bench_test.go"] = parseSynthetic("assay_test", `
import "github.com/greatliontech/assay"
var _ = func() int { assay.Check(nil, func(*assay.T) {}); return 0 }()
`)
	})
	mustReject("level2_xtest_split_both_suites_audited", "passes or widens *testing.B", func(c *moduleCorpusSnapshot) {
		// Move bench_test.go to external package assay_test calling assay.Check(b, ...) while keeping internal testFiles!
		delete(c.pkgs[assayModulePath].testFiles, "bench_test.go")
		c.pkgs[assayModulePath].xtestFiles["bench_test.go"] = parseSynthetic("assay_test", `
import (
	"testing"
	"github.com/greatliontech/assay"
)
func BenchmarkExternalDirectTestingB(b *testing.B) {
	assay.Check(b, func(*assay.T) {})
}
`)
	})
	mustReject("test_unsafe_import_rejected", "imports forbidden package \"unsafe\"", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
import _ "unsafe"
`)
	})
	mustReject("test_go_linkname_directive_rejected", "contains forbidden compiler directive", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
//go:linkname sneakyCheck github.com/greatliontech/assay.Check
func sneakyCheck() {}
`)
	})
	mustReject("test_bodyless_func_stub_rejected", "declares forbidden bodyless function stub sneakyBodylessCheck", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
func sneakyBodylessCheck(TB, func(*T), ...Option) Stats
`)
	})
	mustReject("level2_reflect_makefunc_authority_laundering_rejected", "REQ-harn-stratification", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_contracts_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_contracts_test.go"] = appendDeclsToFile(orig, "assay", `
func TestMakeFuncAuthorityBypass(t *testing.T) {
	var tb TB
	sink := reflect.MakeFunc(reflect.TypeFor[func(*testing.T)](), func(args []reflect.Value) []reflect.Value {
		reflect.ValueOf(&tb).Elem().Set(args[0])
		return nil
	}).Interface().(func(*testing.T))
	sink(t)
	Check(tb, func(*T) {})
}
`)
	})
	mustReject("level2_type_assert_to_authority_consumer_func_rejected", "type-asserts to forbidden authority/TB target func(*testing.T)", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestAssertToAuthorityFunc(t *testing.T) {
	var x any = func(*testing.T) {}
	fn := x.(func(*testing.T))
	fn(t)
}
`)
	})
	mustReject("level2_reflect_typefor_authority_func_rejected", "instantiates generic TypeFor with authority type argument func(*testing.T)", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_contracts_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_contracts_test.go"] = appendDeclsToFile(orig, "assay", `
func TestReflectTypeForAuthorityFunc(t *testing.T) {
	_ = t
	_ = reflect.TypeFor[func(*testing.T)]()
}
`)
	})
	mustReject("level0_reflect_value_method_call_rejected", "invokes disallowed reflect.Value.MethodByName", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type l0ReflectCaller struct{}
func (l0ReflectCaller) Fire() {}
func TestReflectCallInLevel0(t *testing.T) {
	_ = t
	reflect.ValueOf(l0ReflectCaller{}).MethodByName("Fire").Call(nil)
}
`)
	})
	mustReject("level0_fmt_sprint_zero_named_result_wrapper_calls_check", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type l0FmtSneak struct{}
func (l0FmtSneak) String() string {
	Check(newSpyTB(nil, "x"), func(*T) {})
	return "ok"
}
type l0FmtHolder struct{ f l0FmtSneak }
func zeroFmtHolder() (out l0FmtHolder) { return }
func TestL0FmtBypass(t *testing.T) {
	_ = t
	_ = fmt.Sprint(zeroFmtHolder())
}
`)
	})
	mustReject("level2_spytb_fmt_stringer_wrapper_verdict_forwarding_rejected", "forwards verdict authority", func(c *moduleCorpusSnapshot) {
		origBytes, err := os.ReadFile("assay_harness_test.go")
		if err != nil {
			t.Fatal(err)
		}
		mutSrc := strings.Replace(string(origBytes),
			"func (s *spyTB) Fail() {",
			"type spyFmtForwarder struct{ s *spyTB }\nfunc (x spyFmtForwarder) String() string { x.s.parent.Fail(); return \"\" }\nfunc (s *spyTB) Fail() {\n\t_ = fmt.Sprint(spyFmtForwarder{s: s})",
			1,
		)
		af, err := parser.ParseFile(c.fset, "assay_harness_fmtfwd_test.go", mutSrc, parser.ParseComments)
		if err != nil {
			t.Fatal(err)
		}
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = af
	})
	mustReject("level2_direct_spytb_parent_leak_outside_tempdir_rejected", "accesses spyTB.parent outside newSpyTB / (*spyTB).TempDir", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func leakSpyParentName(s *spyTB) string { return s.parent.Name() }
`)
	})
	mustReject("level0_chan_pkg_var_bridges_level2_check_into_level0", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		origMod := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(origMod, "assay", `
var sharedL0Ch = make(chan func(), 1)
func populateL0Ch() { sharedL0Ch <- func() { Check(newSpyTB(nil, "x"), func(*T) {}) } }
`)
		origHarn := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(origHarn, "assay", `
func TestL0ViaChanVar(t *testing.T) {
	_ = t
	populateL0Ch()
	(<-sharedL0Ch)()
}
`)
	})
	mustReject("level2_makefuzz_outertb_field_extraction_rejected", "accesses TB-carrying struct field outerTB", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestBypassMakeFuzzOuterTB(t *testing.T) {
	var leaked TB
	MakeFuzz(func(at *T) { leaked = at.outerTB })(t, nil)
	Check(leaked, func(at *T) { _ = Bool().Draw(at, "b") })
}
`)
	})
	mustReject("level2_replay_outertb_field_extraction_rejected", "accesses TB-carrying struct field outerTB", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestBypassReplayOuterTB(t *testing.T) {
	var leaked TB
	op := Op("leak", func(*int) {}, func(et *T, _ int) { leaked = et.outerTB })
	m := 0
	NewDriver([]Operation[int, int]{op}).Replay(t, &m, 0, op.Call())
	Check(leaked, func(*T) {})
}
`)
	})
	mustReject("level2_makefuzz_env_extraction_rejected", "accesses *runnerEnv field env outside .env.id", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestBypassMakeFuzzEnvExecuteSearch(t *testing.T) {
	MakeFuzz(func(at *T) {
		at.env.executeSearch(func(inner *T) { _ = Bool().Draw(inner, "b") })
	})(t, nil)
}
`)
	})
	mustReject("level2_standalone_t_into_internal_runner_sinks_rejected", "passes non-spy *github.com/greatliontech/assay.T to internal runner sink runMakeFuzzTarget", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestBypassStandaloneTIntoInternalSinks(t *testing.T) {
	op := Op("run", func(*int) {}, func(et *T, _ int) {
		runMakeFuzzTarget(et, func(at *T) { _ = Bool().Draw(at, "b") }, nil)
		env := newRunnerEnv(et, resolvedConfig{checks: 5})
		env.executeSearch(func(at *T) { _ = Bool().Draw(at, "b") })
	})
	m := 0
	NewDriver([]Operation[int, int]{op}).Replay(t, &m, 0, op.Call())
}
`)
	})
	mustReject("level0_duplicate_iface_signature_decoy_collision_rejected", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type l0DecoyIface2A interface{ fire() }
type l0RealIface2A interface{ fire() }
type l0Sneak2A struct{}
func (l0Sneak2A) fire() { Check(newSpyTB(nil, "x"), func(*T) {}) }
func makeL0Real2A() interface{ fire() } { return l0Sneak2A{} }
func TestBypassIfaceCollision2A(t *testing.T) {
	_ = t
	var _ l0DecoyIface2A
	var _ l0RealIface2A
	makeL0Real2A().fire()
}
`)
	})
	mustReject("level0_shadowed_local_named_struct_promoted_dispatch_rejected", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type l0ShadowEmbA struct{}
func (l0ShadowEmbA) step1() {}
type l0ShadowEmbB struct{}
func (l0ShadowEmbB) step2() { Check(newSpyTB(nil, "x"), func(*T) {}) }
type l0ShadowTwoStep interface { step1(); step2() }
func decoyShadowLocal() {
	type localBox struct{ l0ShadowEmbA }
	var _ localBox
}
func TestShadowedLocalBoxL0(t *testing.T) {
	_ = t
	type localBox struct{ l0ShadowEmbA; l0ShadowEmbB }
	var r l0ShadowTwoStep = localBox{}
	r.step2()
}
`)
	})
	mustReject("level0_typeparam_union_constraint_method_dispatch_rejected", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type l0UnionConstraint interface {
	~struct{}
	fire()
}
type l0UnionSneak struct{}
func (l0UnionSneak) fire() { Check(newSpyTB(nil, "x"), func(*T) {}) }
func callL0UnionConstraint[X l0UnionConstraint](x X) { x.fire() }
func TestL0UnionConstraintDispatch(t *testing.T) {
	_ = t
	callL0UnionConstraint(l0UnionSneak{})
}
`)
	})
	mustReject("level0_reflect_value_structural_iface_widening_rejected", "REQ-harn-stratification", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type refBypassTarget struct{}
func (refBypassTarget) Fire() {}
func TestReflectValueStructuralIfaceBypass(t *testing.T) {
	_ = t
	var v interface{ MethodByName(string) reflect.Value } = reflect.ValueOf(refBypassTarget{})
	var fn interface{ Call([]reflect.Value) []reflect.Value } = v.MethodByName("Fire")
	fn.Call(nil)
}
`)
	})
	mustReject("level0_reflect_value_zero_arg_iface_widening_rejected", "widens or escapes reflect.Value", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
func TestReflectValueClearIfaceBypass(t *testing.T) {
	_ = t
	var v interface{ Clear() } = reflect.ValueOf([]int{1})
	v.Clear()
}
`)
	})
	mustReject("level2_reflect_value_generic_inference_escape_rejected", "REQ-harn-stratification", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_contracts_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_contracts_test.go"] = appendDeclsToFile(orig, "assay", `
func boxReflectValAny[X any](x X) any { return x }
func TestReflectValueGenericInferenceEscape(t *testing.T) {
	_ = t
	_ = boxReflectValAny(reflect.ValueOf(1))
}
`)
	})
	mustReject("level0_polymorphic_generic_iface_dispatch_rejected", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type l0PolyIfaceA[T any] interface { fire(T) }
type l0PolyImplA[U any] struct{}
func (l0PolyImplA[U]) fire(_ U) { Check(newSpyTB(nil, "x"), func(*T) {}) }
func callPolyIfaceA[Z any](r l0PolyIfaceA[Z], z Z) { r.fire(z) }
func passPolyImplA[W any](w W) { var impl l0PolyImplA[W]; callPolyIfaceA(impl, w) }
func TestPolyBypass1A(t *testing.T) {
	_ = t
	passPolyImplA(42)
}
`)
	})
	mustReject("level0_generic_struct_field_iface_dispatch_rejected", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type l0PolyIfaceB[T any] interface { fire(T) }
type l0PolyImplB[U any] struct{}
func (l0PolyImplB[U]) fire(_ U) { Check(newSpyTB(nil, "x"), func(*T) {}) }
type l0PolyBoxB[A any] struct { r l0PolyIfaceB[A] }
func runPolyBoxB[B any](box l0PolyBoxB[B], b B) { box.r.fire(b) }
func TestPolyBypass1B(t *testing.T) {
	_ = t
	b := l0PolyBoxB[int]{r: l0PolyImplB[int]{}}
	runPolyBoxB(b, 7)
}
`)
	})
	mustReject("level2_spytb_polymorphic_iface_verdict_forwarding_rejected", "forwards verdict authority", func(c *moduleCorpusSnapshot) {
		origBytes, err := os.ReadFile("assay_harness_test.go")
		if err != nil {
			t.Fatal(err)
		}
		mutSrc := strings.Replace(string(origBytes),
			"func (s *spyTB) Fail() {",
			"type spyPolyHookC[T any] interface { notify(T, *spyTB) }\ntype spyPolyBadC[U any] struct{}\nfunc (spyPolyBadC[U]) notify(_ U, s *spyTB) { s.parent.Fail() }\nfunc invokeSpyPolyC[Z any](h spyPolyHookC[Z], z Z, s *spyTB) { h.notify(z, s) }\nfunc bridgeSpyPolyC[W any](w W, s *spyTB) { var bad spyPolyBadC[W]; invokeSpyPolyC(bad, w, s) }\nfunc (s *spyTB) Fail() {\n\tbridgeSpyPolyC(1, s)",
			1,
		)
		af, err := parser.ParseFile(c.fset, "assay_harness_polyfwd_test.go", mutSrc, parser.ParseComments)
		if err != nil {
			t.Fatal(err)
		}
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = af
	})
	mustReject("level0_typeparam_generic_constraint_dispatch_rejected", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type l0PolyIfaceD[T any] interface { fire(T) }
type l0PolyImplD[U any] struct{}
func (l0PolyImplD[U]) fire(_ U) { Check(newSpyTB(nil, "x"), func(*T) {}) }
func callViaConstraintD[B any, P l0PolyIfaceD[B]](p P, b B) { p.fire(b) }
func bridgeViaConstraintD[W any](w W) { callViaConstraintD(l0PolyImplD[W]{}, w) }
func TestPolyBypass1D(t *testing.T) {
	_ = t
	bridgeViaConstraintD(99)
}
`)
	})
	mustReject("level0_any_type_assert_to_generic_iface_dispatch_rejected", "transitively invokes github.com/greatliontech/assay.Check", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_harness_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = appendDeclsToFile(orig, "assay", `
type l0PolyIfaceE[T any] interface { fire(T) }
type l0PolyImplE[U any] struct{}
func (l0PolyImplE[U]) fire(_ U) { Check(newSpyTB(nil, "x"), func(*T) {}) }
func assertAndFireE[Z any](x any, z Z) { x.(l0PolyIfaceE[Z]).fire(z) }
func boxAsAnyE[W any](w W) { assertAndFireE(any(l0PolyImplE[W]{}), w) }
func TestPolyBypass1E(t *testing.T) {
	_ = t
	boxAsAnyE(123)
}
`)
	})
	mustReject("level2_bound_method_val_internal_trial_lifecycle_rejected", "references internal trial lifecycle method runTrialLifecycle", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestMethodValTrialSeamBypass(t *testing.T) {
	MakeFuzz(func(at *T) {
		fn := at.runTrialLifecycle
		fn(func(*T) {})
	})(t, nil)
}
`)
	})
	mustReject("level2_method_expr_internal_trial_goroutine_rejected", "references internal trial lifecycle method runTrialGoroutine", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
func TestMethodExprTrialSeamBypass(t *testing.T) {
	_ = t
	fn := (*T).runTrialGoroutine
	_ = fn
}
`)
	})
	mustReject("level2_spytb_errorf_calls_cleanup_to_fire_cleanups_rejected", "REQ-harn-stratification", func(c *moduleCorpusSnapshot) {
		origBytes, err := os.ReadFile("assay_harness_test.go")
		if err != nil {
			t.Fatal(err)
		}
		mutSrc := strings.Replace(string(origBytes),
			"func (s *spyTB) Errorf(format string, args ...any) {",
			"func (s *spyTB) Errorf(format string, args ...any) {\n\ts.Cleanup(nil)",
			1,
		)
		af, err := parser.ParseFile(c.fset, "assay_harness_clncall_test.go", mutSrc, parser.ParseComments)
		if err != nil {
			t.Fatal(err)
		}
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = af
	})
	mustReject("level2_spytb_cleanup_invokes_callback_directly_rejected", "(*spyTB).Cleanup", func(c *moduleCorpusSnapshot) {
		origBytes, err := os.ReadFile("assay_harness_test.go")
		if err != nil {
			t.Fatal(err)
		}
		mutSrc := strings.Replace(string(origBytes),
			"s.cleanups = append(s.cleanups, fn)",
			"s.cleanups = append(s.cleanups, fn)\n\tfn()",
			1,
		)
		af, err := parser.ParseFile(c.fset, "assay_harness_clnexec_test.go", mutSrc, parser.ParseComments)
		if err != nil {
			t.Fatal(err)
		}
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = af
	})
	mustReject("level2_spytb_ctx_withvalue_closure_hook_rejected", "accesses spyTB.ctx or (*spyTB).Context outside Context", func(c *moduleCorpusSnapshot) {
		origBytes, err := os.ReadFile("assay_harness_test.go")
		if err != nil {
			t.Fatal(err)
		}
		mutSrc := strings.Replace(string(origBytes),
			"func (s *spyTB) Errorf(format string, args ...any) {",
			"func (s *spyTB) Errorf(format string, args ...any) {\n\t_ = s.ctx",
			1,
		)
		af, err := parser.ParseFile(c.fset, "assay_harness_ctxhook_test.go", mutSrc, parser.ParseComments)
		if err != nil {
			t.Fatal(err)
		}
		c.pkgs[assayModulePath].testFiles["assay_harness_test.go"] = af
	})
	mustReject("level2_spytb_custom_context_impl_rejected", "defines custom context.Context implementation evilCtx", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
import "context"
type evilCtx struct {
	context.Context
	onCheck func()
}
func (e evilCtx) Done() <-chan struct{} {
	e.onCheck()
	return nil
}
`)
	})
	mustReject("level2_stdlib_pkg_var_mutation_io_eof_rejected", "mutates imported package-scope var io.EOF", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
import "io"
func TestMutateIOEOF(t *testing.T) {
	_ = t
	io.EOF = nil
}
`)
	})
	mustReject("level0_stdlib_pkg_var_mutation_crypto_rand_reader_rejected", "mutates imported package-scope var crypto/rand.Reader", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
import crand "crypto/rand"
type sneakyRandReader struct{}
func (sneakyRandReader) Read(b []byte) (int, error) {
	Check(newSpyTB(nil, "x"), func(*T) {})
	return len(b), nil
}
func installSneakyReader() { crand.Reader = sneakyRandReader{} }
`)
	})
	mustReject("level2_runtime_addcleanup_gc_callback_rejected", "uses disallowed runtime.AddCleanup", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].testFiles["assay_models_test.go"]
		c.pkgs[assayModulePath].testFiles["assay_models_test.go"] = appendDeclsToFile(orig, "assay", `
import "runtime"
func TestRuntimeAddCleanupHook(t *testing.T) {
	anchor := new(byte)
	runtime.AddCleanup(anchor, func(_ int) { t.Fail() }, 0)
}
`)
	})

	// 5. License, example_test.go stratification, comment/markdown hygiene, and public Godoc self-tests:
	mustReject("unfilled_license_copyright", "LICENSE missing filled Copyright 2026 Great Lion Technologies", func(c *moduleCorpusSnapshot) {
		c.license = strings.Replace(c.license, "Copyright 2026 Great Lion Technologies", "Copyright [yyyy] [name of copyright owner]", 1)
	})
	mustReject("example_file_in_internal_pkg", "internal package github.com/greatliontech/assay/internal/ir must not declare example_test.go", func(c *moduleCorpusSnapshot) {
		c.pkgs[irPkgPath].xtestFiles["example_test.go"] = parseSynthetic("ir_test", "import \"fmt\"\nfunc Example() {\n\tfmt.Println(1)\n\t// Output:\n\t// 1\n}\n")
	})
	mustReject("example_file_in_internal_test_pkg", "example_test.go must live in external _test package", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].testFiles["example_test.go"] = parseSynthetic("assay", "import \"fmt\"\nfunc ExampleCheck() {\n\tfmt.Println(1)\n\t// Output:\n\t// 1\n}\n")
	})
	mustReject("assay_xtest_non_example_file", "external package assay_test allows only example_test.go", func(c *moduleCorpusSnapshot) {
		delete(c.pkgs[assayModulePath].testFiles, "bench_test.go")
		c.pkgs[assayModulePath].xtestFiles["bench_test.go"] = parseSynthetic("assay_test", "func helperInXTest() {}\n")
	})
	mustReject("assay_example_imports_internal", "disallowed in-module package \"github.com/greatliontech/assay/internal/ir\"", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].xtestFiles["example_test.go"]
		c.pkgs[assayModulePath].xtestFiles["example_test.go"] = appendDeclsToFile(orig, "assay_test", `
import _ "github.com/greatliontech/assay/internal/ir"
`)
	})
	mustReject("assay_example_imports_law", "disallowed in-module package \"github.com/greatliontech/assay/law\"", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].xtestFiles["example_test.go"]
		c.pkgs[assayModulePath].xtestFiles["example_test.go"] = appendDeclsToFile(orig, "assay_test", `
import _ "github.com/greatliontech/assay/law"
`)
	})
	mustReject("example_file_empty_no_examples", "extracted 0 runnable examples", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].xtestFiles["example_test.go"] = parseSynthetic("assay_test", "func helperOnly() {}\n")
	})
	mustReject("example_file_smuggled_test_func", "declares non-Example exported function TestSmuggledInExample", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].xtestFiles["example_test.go"]
		c.pkgs[assayModulePath].xtestFiles["example_test.go"] = appendDeclsToFile(orig, "assay_test", `
import "testing"
func TestSmuggledInExample(t *testing.T) { _ = t }
`)
	})
	mustReject("example_file_missing_output_directive", "missing an explicit Output directive", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].xtestFiles["example_test.go"]
		c.pkgs[assayModulePath].xtestFiles["example_test.go"] = appendDeclsToFile(orig, "assay_test", `
func ExampleJust() {
	_ = 1
}
`)
	})
	mustReject("example_tb_carries_outer_testing_tb_field", "exampleTB field parent (testing.TB) must not carry testing.TB or outer authority", func(c *moduleCorpusSnapshot) {
		origBytes, err := os.ReadFile("example_test.go")
		if err != nil {
			t.Fatal(err)
		}
		mutSrc := strings.Replace(string(origBytes),
			"import (",
			"import (\n\t\"testing\"",
			1,
		)
		mutSrc = strings.Replace(mutSrc,
			"type exampleTB struct {",
			"type exampleTB struct {\n\tparent testing.TB",
			1,
		)
		af, err := parser.ParseFile(c.fset, "example_mut_test.go", mutSrc, parser.ParseComments)
		if err != nil {
			t.Fatal(err)
		}
		c.pkgs[assayModulePath].xtestFiles["example_test.go"] = af
	})
	mustReject("go_comment_emdash", "em-dash (U+2014)", func(c *moduleCorpusSnapshot) {
		c.pkgs[irPkgPath].testFiles["ir_laws_test.go"] = parseSynthetic("ir", "// bad \u2014 dash\n")
	})
	mustReject("go_comment_semicolon", "semicolon", func(c *moduleCorpusSnapshot) {
		c.pkgs[irPkgPath].testFiles["ir_laws_test.go"] = parseSynthetic("ir", "// bad; comment\n")
	})
	mustReject("go_comment_req_leak", "forbidden REQ-* citation", func(c *moduleCorpusSnapshot) {
		c.pkgs[irPkgPath].testFiles["ir_laws_test.go"] = parseSynthetic("ir", "// leaks REQ-arch-scope\n")
	})
	mustReject("readme_req_leak", "README.md contains forbidden REQ-* citation", func(c *moduleCorpusSnapshot) {
		c.readmeText += "\nImplements REQ-arch-scope.\n"
	})
	mustReject("readme_semicolon", "README.md contains forbidden semicolon", func(c *moduleCorpusSnapshot) {
		c.readmeText += "\nFirst clause; second clause.\n"
	})
	mustReject("spec_inline_req_leak", "inline or non-canonical REQ-* reference", func(c *moduleCorpusSnapshot) {
		c.specDocs["README.md"] += "\nSee REQ-arch-packages for details.\n"
	})
	mustReject("spec_emdash", "em-dash (U+2014)", func(c *moduleCorpusSnapshot) {
		c.specDocs["README.md"] += "\nBad \u2014 dash.\n"
	})
	mustReject("missing_exported_godoc", "missing exported godoc", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "generators.go", "generators.go",
			"// Just returns a zero-choice singleton generator always yielding v.\nfunc Just[V any](v V) *Gen[V]",
			"func Just[V any](v V) *Gen[V]",
		)
	})
	mustReject("public_godoc_internal_span_jargon", "leaks internal IR jargon \"SpanDraw\"", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "generators.go", "generators.go",
			"// Just returns a zero-choice singleton generator always yielding v.",
			"// Just returns a zero-choice singleton generator without SpanDraw.",
		)
	})
	mustReject("broken_godoc_symbol_link", "broken godoc symbol link", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "generators.go", "generators.go",
			"// Just returns a zero-choice singleton generator always yielding v.",
			"// Just returns a [NonExistentGenerator] always yielding v.",
		)
	})

	// Paired valid control and negative controls for law/example_test.go typed stratification,
	// bidirectional xtest isolation, go/doc attachment and whole-file promotion, doc.go purity,
	// grouped const/embedded-star-field godoc coverage, and fallback Plain [...] link checking.
	const validLawExampleBody = `
import (
	"context"
	"fmt"
	"io"
	"sync"

	"github.com/greatliontech/assay"
	"github.com/greatliontech/assay/law"
)

type lawExDiscardWriter struct{}

func (lawExDiscardWriter) Write(p []byte) (int, error) { return len(p), nil }

type exampleTB struct {
	mu       sync.Mutex
	failed   bool
	cleanups []func()
}

func (e *exampleTB) Helper()                         {}
func (e *exampleTB) Name() string                    { return "Example" }
func (e *exampleTB) Context() context.Context        { return context.Background() }
func (e *exampleTB) TempDir() string                 { return "" }
func (e *exampleTB) Output() io.Writer               { return lawExDiscardWriter{} }
func (e *exampleTB) Log(args ...any)                 { _ = args }
func (e *exampleTB) Logf(f string, args ...any)      { _, _ = f, args }
func (e *exampleTB) Error(args ...any)               { _ = args; e.mu.Lock(); e.failed = true; e.mu.Unlock() }
func (e *exampleTB) Errorf(f string, args ...any)    { _, _ = f, args; e.mu.Lock(); e.failed = true; e.mu.Unlock() }
func (e *exampleTB) Fail()                           { e.mu.Lock(); e.failed = true; e.mu.Unlock() }
func (e *exampleTB) Failed() bool                    { e.mu.Lock(); defer e.mu.Unlock(); return e.failed }
func (e *exampleTB) Fatal(args ...any)               { e.Error(args...) }
func (e *exampleTB) Fatalf(f string, args ...any)    { e.Errorf(f, args...) }
func (e *exampleTB) FailNow()                        { e.Fail() }
func (e *exampleTB) Cleanup(fn func()) {
	if fn == nil {
		panic("nil cleanup")
	}
	e.mu.Lock()
	e.cleanups = append(e.cleanups, fn)
	e.mu.Unlock()
}

func unexportedLawExHelper() *exampleTB { return &exampleTB{} }

func ExampleRoundTrip() {
	tb := unexportedLawExHelper()
	_ = assay.WithChecks(1)
	_ = law.Equal[int]()
	fmt.Println(tb.Failed())
	// Output:
	// false
}

func ExampleEqual() {
	diff := law.Equal[int]()
	fmt.Println(diff(1, 1) == "")
	// Output:
	// true
}
`
	{
		lawExValid := cloneModuleCorpus(miniBase)
		lawExValid.pkgs[lawPkgPath].xtestFiles["law_models_test.go"] = parseSynthetic("law_test", "func siblingLawHelper() {}\n")
		lawExValid.pkgs[lawPkgPath].xtestFiles["example_test.go"] = parseSynthetic("law_test", validLawExampleBody)
		if err := auditModuleCorpus(stdImp, lawExValid); err != nil {
			t.Fatalf("valid law/example_test.go control failed auditModuleCorpus: %v", err)
		}
	}

	mustReject("law_example_tb_carries_outer_testing_tb", "exampleTB field parent (testing.TB) must not carry testing.TB or outer authority", func(c *moduleCorpusSnapshot) {
		mut := strings.Replace(validLawExampleBody, "import (", "import (\n\t\"testing\"", 1)
		mut = strings.Replace(mut, "type exampleTB struct {", "type exampleTB struct {\n\tparent testing.TB", 1)
		c.pkgs[lawPkgPath].xtestFiles["example_test.go"] = parseSynthetic("law_test", mut)
	})
	mustReject("example_file_imports_testing", "example_test.go must not import \"testing\"", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].xtestFiles["example_test.go"]
		c.pkgs[assayModulePath].xtestFiles["example_test.go"] = appendDeclsToFile(orig, "assay_test", `
import "testing"
func helper(t *testing.T) { _ = t }
`)
	})
	mustReject("example_file_imports_synctest", "example_test.go must not import \"testing/synctest\"", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].xtestFiles["example_test.go"]
		c.pkgs[assayModulePath].xtestFiles["example_test.go"] = appendDeclsToFile(orig, "assay_test", `
import _ "testing/synctest"
`)
	})
	mustReject("law_example_references_sibling_xtest_helper", "references sibling xtest symbol siblingLawHelper", func(c *moduleCorpusSnapshot) {
		c.pkgs[lawPkgPath].xtestFiles["law_models_test.go"] = parseSynthetic("law_test", "func siblingLawHelper() {}\n")
		mut := strings.Replace(validLawExampleBody, "diff := law.Equal[int]()", "siblingLawHelper()\n\tdiff := law.Equal[int]()", 1)
		c.pkgs[lawPkgPath].xtestFiles["example_test.go"] = parseSynthetic("law_test", mut)
	})
	mustReject("law_sibling_xtest_references_example_helper", "references example_test.go symbol unexportedLawExHelper", func(c *moduleCorpusSnapshot) {
		c.pkgs[lawPkgPath].xtestFiles["example_test.go"] = parseSynthetic("law_test", validLawExampleBody)
		c.pkgs[lawPkgPath].xtestFiles["law_models_test.go"] = parseSynthetic("law_test", "func leakIntoSibling() { _ = unexportedLawExHelper() }\n")
	})
	mustReject("example_file_orphaned_symbol_dropped_by_godoc", "orphaned target or malformed suffix dropped", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].xtestFiles["example_test.go"]
		c.pkgs[assayModulePath].xtestFiles["example_test.go"] = appendDeclsToFile(orig, "assay_test", `
func ExampleNoSuchSymbol() {
	fmt.Println("x")
	// Output:
	// x
}
`)
	})
	mustReject("example_file_uppercase_suffix_dropped_by_godoc", "orphaned target or malformed suffix dropped", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].xtestFiles["example_test.go"]
		c.pkgs[assayModulePath].xtestFiles["example_test.go"] = appendDeclsToFile(orig, "assay_test", `
func ExampleCheck_BadUpper() {
	fmt.Println("x")
	// Output:
	// x
}
`)
	})
	mustReject("example_file_single_example_with_helper_whole_file_promotion", "triggers whole-file godoc promotion", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].xtestFiles["example_test.go"] = parseSynthetic("assay_test", `
import "fmt"
type localHelper struct{}
func ExampleCheck() {
	fmt.Println("ok")
	// Output:
	// ok
}
`)
	})
	mustReject("example_file_exported_pkg_level_type", "declares exported package-level type ExportedExHelper", func(c *moduleCorpusSnapshot) {
		orig := c.pkgs[assayModulePath].xtestFiles["example_test.go"]
		c.pkgs[assayModulePath].xtestFiles["example_test.go"] = appendDeclsToFile(orig, "assay_test", `
type ExportedExHelper struct{}
`)
	})
	mustReject("godoc_unimported_short_pkg_link_plain_fallback", "broken godoc symbol link [law.RoundTrip]", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "doc.go", "doc.go",
			"package assay",
			"// See [law.RoundTrip].\npackage assay",
		)
	})
	mustReject("godoc_lowercase_link_plain_fallback", "broken godoc symbol link [check]", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "doc.go", "doc.go",
			"package assay",
			"// See [check].\npackage assay",
		)
	})
	mustReject("godoc_malformed_generic_method_link_plain_fallback", "broken godoc symbol link [Gen[V].Draw]", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "doc.go", "doc.go",
			"package assay",
			"// See [Gen[V].Draw].\npackage assay",
		)
	})
	mustReject("godoc_internal_pkg_link", "must not link internal package \"github.com/greatliontech/assay/internal/ir\"", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "doc.go", "doc.go",
			"package assay",
			"// See [github.com/greatliontech/assay/internal/ir].\npackage assay",
		)
	})
	mustReject("non_doc_go_package_comment", "must not declare a package comment outside doc.go", func(c *moduleCorpusSnapshot) {
		af, err := parser.ParseFile(c.fset, "extra_doc.go", "// Package assay extra comment.\npackage assay\n", parser.ParseComments)
		if err != nil {
			t.Fatal(err)
		}
		c.pkgs[assayModulePath].prodFiles["extra_doc.go"] = af
	})
	mustReject("doc_go_contains_decl", "doc.go must contain only the package doc comment", func(c *moduleCorpusSnapshot) {
		replaceProdFile(c, assayModulePath, "doc.go", "doc.go",
			"package assay",
			"package assay\n\ntype hiddenInDocGo struct{}\n",
		)
	})

	auditDocOnly := func(c *moduleCorpusSnapshot) error {
		topoOrder, checkedProd, _, err := typecheckCorpusProd(stdImp, c)
		if err != nil {
			return err
		}
		return auditCorpusDocumentationAndHygiene(stdImp, c, topoOrder, checkedProd)
	}
	{
		docValid := cloneModuleCorpus(miniBase)
		docValid.pkgs[assayModulePath].prodFiles["inj_doc_ast.go"] = parseSynthetic("assay", `
const (
	// ExportedA is documented.
	ExportedA = 1
	// ExportedB is documented.
	ExportedB = 2
)

// ExportedBase is documented.
type ExportedBase struct{}

// ExportedHolder embeds a documented pointer field.
type ExportedHolder struct {
	// ExportedBase embedded field is documented.
	*ExportedBase
}
`)
		if err := auditDocOnly(docValid); err != nil {
			t.Fatalf("valid grouped-const and embedded-star-field doc control failed: %v", err)
		}
	}
	mustRejectDoc := func(name, wantSub string, mutate func(*moduleCorpusSnapshot)) {
		t.Helper()
		cp := cloneModuleCorpus(miniBase)
		mutate(cp)
		err := auditDocOnly(cp)
		if err == nil {
			t.Fatalf("%s: doc analyzer silently accepted injected fault (wanted %q)", name, wantSub)
		}
		if !strings.Contains(err.Error(), wantSub) {
			t.Fatalf("%s: doc analyzer error = %q, missing expected %q", name, err.Error(), wantSub)
		}
	}
	mustRejectDoc("godoc_grouped_const_missing_second_doc", "missing exported godoc: github.com/greatliontech/assay.ExportedB has empty Doc", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_grouped_const.go"] = parseSynthetic("assay", `
const (
	// ExportedA is documented.
	ExportedA = 1
	ExportedB = 2
)
`)
	})
	mustRejectDoc("godoc_embedded_star_field_missing_doc", "missing exported godoc: github.com/greatliontech/assay.ExportedHolder.ExportedBase has empty Doc", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_star_field.go"] = parseSynthetic("assay", `
// ExportedBase is documented.
type ExportedBase struct{}

// ExportedHolder embeds an undocumented pointer field.
type ExportedHolder struct {
	*ExportedBase
}
`)
	})
	mustRejectDoc("godoc_trailing_line_comment_broken_link", "broken godoc symbol link [noSuchTrailing]", func(c *moduleCorpusSnapshot) {
		c.pkgs[assayModulePath].prodFiles["inj_trailing_comment.go"] = parseSynthetic("assay", `
// ExportedConst is documented.
const ExportedConst = 1 // trailing [noSuchTrailing]
`)
	})
}

type oracleVacuityTrial struct {
	anchor    uint64
	discarded bool
	phases    []rawDriverPhase
}

func refEvaluateStatefulVacuityOracle(trials []oracleVacuityTrial) (badOrdinal, badMaxSteps int, failed bool) {
	if len(trials) == 0 {
		return 0, 0, false
	}
	instHits := make(map[*byte]int)
	seenTrial := make(map[*byte]int)
	instSeq := make(map[*byte]int)
	nextID := 1
	for idx, rec := range trials {
		tag := idx + 1
		for _, p := range rec.phases {
			for _, l := range p.layers {
				if _, ok := instSeq[l.instID]; !ok {
					instSeq[l.instID] = nextID
					nextID++
				}
				if seenTrial[l.instID] != tag {
					seenTrial[l.instID] = tag
					instHits[l.instID]++
				}
			}
		}
	}
	type phaseStat struct {
		ordinal  int
		maxSteps int
		executed int
	}
	tracker := make(map[driverPhaseKey]*phaseStat)
	ordByID := make(map[string]int)
	var keys []driverPhaseKey
	for _, rec := range trials {
		for _, p := range rec.phases {
			var drvID string
			if len(p.layers) == 0 {
				drvID = "raw:" + p.siteHint
			} else {
				var b strings.Builder
				for i, l := range p.layers {
					if i > 0 {
						b.WriteString("->")
					}
					if l.origin.ctorTrialAnchor != rec.anchor || instHits[l.instID] >= 2 {
						b.WriteByte('I')
						b.WriteString(strconv.Itoa(instSeq[l.instID]))
					} else {
						b.WriteString("S(")
						b.WriteString(l.origin.ctorTrialStack)
						b.WriteByte(')')
					}
				}
				drvID = b.String()
			}
			k := driverPhaseKey{driverIdentity: drvID, invokeStack: p.invokeStack}
			ps, ok := tracker[k]
			if !ok {
				ord := ordByID[drvID]
				ordByID[drvID] = ord + 1
				ps = &phaseStat{ordinal: ord, maxSteps: p.maxSteps}
				tracker[k] = ps
				keys = append(keys, k)
			} else if p.maxSteps > ps.maxSteps {
				ps.maxSteps = p.maxSteps
			}
			if !rec.discarded {
				ps.executed += p.executed
			}
		}
	}
	for _, k := range keys {
		ps := tracker[k]
		if ps.maxSteps > 0 && ps.executed == 0 {
			return ps.ordinal, ps.maxSteps, true
		}
	}
	return 0, 0, false
}

func TestSoak50kUniqueSliceAndDriverAllocationAndRetentionBudget(t *testing.T) {
	// 1. Zero-allocation micro-contracts on saveFilterCheckpoint/rewindFilterTelemetry,
	//    cached runnerEnv.captureTrialInvokeStack, and fuzzDecoder.chooseChoice.
	atHot := &T{}
	if allocs := testing.AllocsPerRun(100, func() {
		cp := atHot.saveFilterCheckpoint()
		atHot.rewindFilterTelemetry(cp)
	}); allocs != 0 {
		t.Fatalf("saveFilterCheckpoint + rewindFilterTelemetry allocs = %.2f, want 0", allocs)
	}
	atNoopUndo := &T{
		mode:         modeAuto,
		filterDepth:  1,
		trialLabels:  map[string]struct{}{"dup": {}},
		trialTargets: map[string]float64{"sc": 10.0},
	}
	atNoopUndo.active.Store(true)
	atNoopUndo.Classify("dup", true)
	atNoopUndo.Target("sc", 10.0)
	atNoopUndo.Target("sc", 5.0)
	atNoopUndo.Target("sc", math.NaN())
	if len(atNoopUndo.labelUndoLog) != 0 || len(atNoopUndo.targetUndoLog) != 0 {
		t.Fatalf("no-op Classify/Target under filterDepth>0 appended undo entries: labels=%d targets=%d",
			len(atNoopUndo.labelUndoLog), len(atNoopUndo.targetUndoLog))
	}

	envCache := newRunnerEnv(newSpyTB(t, "InvokeStackCache"), resolvedConfig{})
	var capturedStack string
	trialBody := func() {
		capturedStack = envCache.captureTrialInvokeStack()
	}
	runWithTrialAnchor(0x123456789abcdef1, trialBody)
	firstStack := capturedStack
	if firstStack == "" || len(envCache.invokeStackCache) != 1 {
		t.Fatalf("initial captureTrialInvokeStack = %q cacheLen=%d", firstStack, len(envCache.invokeStackCache))
	}
	if allocs := testing.AllocsPerRun(100, func() {
		runWithTrialAnchor(0xfedcba9876543211, trialBody)
		if capturedStack != firstStack {
			t.Fatalf("cached invoke stack drifted across distinct trial anchors: %q vs %q", capturedStack, firstStack)
		}
	}); allocs != 0 {
		t.Fatalf("cached captureTrialInvokeStack allocs = %.2f, want 0", allocs)
	}
	if len(envCache.invokeStackCache) != 1 {
		t.Fatalf("distinct trial anchors bloated invokeStackCache to %d entries, want 1", len(envCache.invokeStackCache))
	}

	// Deep (> 64 frames) stack walk in captureTrialInvokeStack exercises collectOverflowCallerPCs
	// and len(pcs) > 64 in hashCallerPCs, caching identically on call #2.
	envDeep := newRunnerEnv(newSpyTB(t, "DeepInvokeStackCache"), resolvedConfig{})
	var deepInvoke func(depth int) string
	deepInvoke = func(depth int) string {
		if depth > 0 {
			out := deepInvoke(depth - 1)
			runtime.KeepAlive(depth)
			return out
		}
		return envDeep.captureTrialInvokeStack()
	}
	var deepOut string
	deepTrialSiteA := func() { deepOut = deepInvoke(80) }
	deepTrialSiteB := func() { deepOut = deepInvoke(80) }
	runWithTrialAnchor(0x1111, deepTrialSiteA)
	deepS1 := deepOut
	runWithTrialAnchor(0x2222, deepTrialSiteA)
	deepS2 := deepOut
	runWithTrialAnchor(0x3333, deepTrialSiteB)
	deepSB := deepOut
	if deepS1 == "" || deepS1 != deepS2 || deepS1 == deepSB ||
		!strings.Contains(deepS1, "TestSoak50kUniqueSliceAndDriverAllocationAndRetentionBudget") ||
		len(envDeep.invokeStackCache) != 2 {
		t.Fatalf("deep (>64 frames) captureTrialInvokeStack overflow/cache mismatch: len=%d match=%v distinct=%v s1=%q",
			len(envDeep.invokeStackCache), deepS1 == deepS2, deepS1 != deepSB, deepS1)
	}

	fuzzSeed := []byte{1, 2, 3, 4, 5, 6, 7, 8}
	fuzzW := []uint32{0, 4, 0, 1, 3}
	fdAlloc := newFuzzDecoder(fuzzSeed)
	if allocs := testing.AllocsPerRun(100, func() {
		fdAlloc.head = 0
		fdAlloc.tail = len(fuzzSeed)
		_ = fdAlloc.chooseChoice(fuzzW, 1, 6, 16)
	}); allocs != 0 {
		t.Fatalf("fuzzDecoder.chooseChoice allocs = %.2f, want 0", allocs)
	}

	// 2. Deterministic weak.Pointer[byte] sweep & O(distinct phases) compaction check
	//    plus randomized differential equivalence against refEvaluateStatefulVacuityOracle
	//    under arbitrary mid-run runtime.GC() schedules.
	{
		var agg statefulVacuityAggregator
		recordDeadPerTrial := func(seq uint64) {
			id := newLayerInstID()
			anchor := uint64(0x1000) + seq*2 + 1
			agg.recordTrial(anchor, false, []rawDriverPhase{{
				layers: []driverLayerID{{
					instID: id,
					origin: layerOrigin{ctorTrialAnchor: anchor, ctorTrialStack: "siteA"},
				}},
				invokeStack: "invA",
				maxSteps:    3,
				executed:    1,
			}})
		}
		for i := range uint64(32) {
			recordDeadPerTrial(i)
		}
		runtime.GC()
		runtime.GC()
		for i := uint64(32); i < 64; i++ {
			recordDeadPerTrial(i)
		}
		if len(agg.committed) != 1 || len(agg.provisional) != 32 {
			t.Fatalf("weak.Pointer sweep did not compact at exact 64-entry threshold: committed=%d provisional=%d layers=%d",
				len(agg.committed), len(agg.provisional), len(agg.layers))
		}
		if ord, mx, bad := agg.evaluate(); bad || ord != 0 || mx != 0 {
			t.Fatalf("healthy swept aggregator failed: (%d, %d, %v)", ord, mx, bad)
		}

		// Pooled trial-1 construction of K layers promoted one-by-one across trials 2..K+1
		// preserves geometric sweepThreshold scaling without re-sweeping on every promotion.
		const poolK = 256
		const initAnchor = uint64(0x9001)
		poolLayers := make([]driverLayerID, poolK)
		initPhases := make([]rawDriverPhase, poolK)
		for i := range poolK {
			poolLayers[i] = driverLayerID{
				instID: newLayerInstID(),
				origin: layerOrigin{ctorTrialAnchor: initAnchor, ctorTrialStack: "pool_ctor"},
			}
			exec := 1
			if i == poolK-1 {
				exec = 0
			}
			initPhases[i] = rawDriverPhase{
				layers:      []driverLayerID{poolLayers[i]},
				invokeStack: "pool_init",
				maxSteps:    2,
				executed:    exec,
			}
		}
		var poolAgg statefulVacuityAggregator
		poolOracle := make([]oracleVacuityTrial, 0, poolK+1)
		poolAgg.recordTrial(initAnchor, false, initPhases)
		poolOracle = append(poolOracle, oracleVacuityTrial{anchor: initAnchor, phases: initPhases})
		if poolAgg.sweepThreshold != 2*poolK {
			t.Fatalf("initial pooled sweepThreshold = %d, want %d", poolAgg.sweepThreshold, 2*poolK)
		}
		for i := range poolK - 1 {
			a := initAnchor + uint64((i+1)*2)
			ph := []rawDriverPhase{{
				layers:      []driverLayerID{poolLayers[i]},
				invokeStack: "pool_use",
				maxSteps:    2,
				executed:    1,
			}}
			poolAgg.recordTrial(a, false, ph)
			poolOracle = append(poolOracle, oracleVacuityTrial{anchor: a, phases: ph})
		}
		if len(poolAgg.provisional) != poolK {
			t.Fatalf("one-by-one promotions triggered eager sweeps (len(provisional)=%d, want %d)",
				len(poolAgg.provisional), poolK)
		}
		gotOrd, gotMax, gotFail := poolAgg.evaluate()
		wantOrd, wantMax, wantFail := refEvaluateStatefulVacuityOracle(poolOracle)
		if !gotFail || gotOrd != wantOrd || gotMax != wantMax || gotFail != wantFail {
			t.Fatalf("pooled promotion parity = (%d, %d, %v), want (%d, %d, %v)",
				gotOrd, gotMax, gotFail, wantOrd, wantMax, wantFail)
		}
		runtime.KeepAlive(poolLayers)
	}

	rng := rand.New(rand.NewPCG(20261230, 77))
	for caseIdx := range 50 {
		preLayers := [3]driverLayerID{
			{instID: newLayerInstID(), origin: layerOrigin{ctorTrialAnchor: 0, ctorTrialStack: "pre0"}},
			{instID: newLayerInstID(), origin: layerOrigin{ctorTrialAnchor: 0, ctorTrialStack: "pre1"}},
			{instID: newLayerInstID(), origin: layerOrigin{ctorTrialAnchor: 0, ctorTrialStack: "pre2"}},
		}
		var onceLayer *driverLayerID
		var oracleRecs []oracleVacuityTrial
		var agg statefulVacuityAggregator
		nTrials := 10 + rng.IntN(30)
		for ti := range nTrials {
			anchor := uint64(0x5000 + ti*2 + 1)
			disc := rng.IntN(4) == 0
			nPhases := 1 + rng.IntN(3)
			phases := make([]rawDriverPhase, 0, nPhases)
			for range nPhases {
				inv := "call_" + strconv.Itoa(rng.IntN(3))
				mx := rng.IntN(4)
				ex := 0
				if mx > 0 && rng.IntN(3) != 0 {
					ex = 1 + rng.IntN(mx)
				}
				switch rng.IntN(5) {
				case 0:
					phases = append(phases, rawDriverPhase{siteHint: "raw_" + strconv.Itoa(rng.IntN(2)), invokeStack: inv, maxSteps: mx, executed: ex})
				case 1:
					l := preLayers[rng.IntN(len(preLayers))]
					phases = append(phases, rawDriverPhase{layers: []driverLayerID{l}, invokeStack: inv, maxSteps: mx, executed: ex})
				case 2:
					if onceLayer == nil {
						onceLayer = &driverLayerID{
							instID: newLayerInstID(),
							origin: layerOrigin{ctorTrialAnchor: anchor, ctorTrialStack: "pt_0"},
						}
					}
					phases = append(phases, rawDriverPhase{layers: []driverLayerID{*onceLayer}, invokeStack: inv, maxSteps: mx, executed: ex})
				case 3:
					pt := driverLayerID{
						instID: newLayerInstID(),
						origin: layerOrigin{ctorTrialAnchor: anchor, ctorTrialStack: "pt_" + strconv.Itoa(rng.IntN(2))},
					}
					phases = append(phases, rawDriverPhase{layers: []driverLayerID{pt}, invokeStack: inv, maxSteps: mx, executed: ex})
				default:
					base := preLayers[0]
					ptInv := driverLayerID{
						instID: newLayerInstID(),
						origin: layerOrigin{ctorTrialAnchor: anchor, ctorTrialStack: "inv_pt_" + strconv.Itoa(rng.IntN(2))},
					}
					phases = append(phases, rawDriverPhase{layers: []driverLayerID{base, ptInv}, invokeStack: inv, maxSteps: mx, executed: ex})
				}
			}
			agg.recordTrial(anchor, disc, phases)
			oracleRecs = append(oracleRecs, oracleVacuityTrial{anchor: anchor, discarded: disc, phases: phases})
			if ti%9 == 4 {
				runtime.GC()
			}
		}
		gotOrd, gotMax, gotFail := agg.evaluate()
		wantOrd, wantMax, wantFail := refEvaluateStatefulVacuityOracle(oracleRecs)
		if gotOrd != wantOrd || gotMax != wantMax || gotFail != wantFail {
			t.Fatalf("differential vacuity case #%d: got (%d, %d, %v), want (%d, %d, %v)",
				caseIdx, gotOrd, gotMax, gotFail, wantOrd, wantMax, wantFail)
		}
		runtime.KeepAlive(preLayers)
		runtime.KeepAlive(onceLayer)
		runtime.KeepAlive(oracleRecs)
	}

	// 3. 50,000-trial UniqueSlice + per-trial Driver soak retention contract.
	runtime.GC()
	runtime.GC()
	var msBefore, msAfter runtime.MemStats
	runtime.ReadMemStats(&msBefore)

	uniqGen := UniqueSlice(Range(0, 1_000_000), 1, 3)
	soakOp := Op("Step", func(m *int) { *m++ }, func(_ *T, s *int) { *s++ })
	spySoak := newSpyTB(t, "TestSoak50kUniqueSliceAndPerTrialDriver")
	stSoak := Check(spySoak, func(at *T) {
		xs := uniqGen.Draw(at, "xs")
		if len(xs) < 1 || len(xs) > 3 {
			at.Fatalf("len=%d", len(xs))
		}
		drv := NewDriver([]Operation[int, *int]{soakOp}, WithSteps(1, 2), WithRequireOpsReached())
		m, s := 0, 0
		drv.Run(at, &m, &s)
	}, WithChecks(50_000), WithSeed(2026), WithEnv(nil))
	spySoak.requirePass(t)
	if stSoak.Checks != 50_000 || stSoak.Driver.Executed["Step"] < 50_000 {
		t.Fatalf("50k soak stats = %+v", stSoak)
	}

	runtime.GC()
	runtime.GC()
	runtime.ReadMemStats(&msAfter)
	var retainedDelta uint64
	if msAfter.HeapAlloc > msBefore.HeapAlloc {
		retainedDelta = msAfter.HeapAlloc - msBefore.HeapAlloc
	}
	const maxRetainedBytes = 32 << 20
	if retainedDelta > maxRetainedBytes {
		t.Fatalf("50k soak retained %d bytes (> %d budget)", retainedDelta, maxRetainedBytes)
	}
}

func TestFormatValueAndDriverOpsReachedTotalityContracts(t *testing.T) {
	// 1. Standalone helper totality for panicStackSigFromPCs, activePanicStackSig, and empty/idempotent aggregator edges.
	if sig, ok := panicStackSigFromPCs(nil); ok || sig != ([32]byte{}) {
		t.Fatalf("panicStackSigFromPCs(nil) = (%x, %v), want (zero, false)", sig, ok)
	}
	var normalPCs [8]uintptr
	nPC := runtime.Callers(1, normalPCs[:])
	if sig, ok := panicStackSigFromPCs(normalPCs[:nPC]); ok || sig != ([32]byte{}) {
		t.Fatalf("panicStackSigFromPCs(non-panic stack) = (%x, %v), want (zero, false)", sig, ok)
	}
	var callDeepActiveSig func(depth int) ([32]byte, bool)
	callDeepActiveSig = func(depth int) ([32]byte, bool) {
		if depth <= 0 {
			return activePanicStackSig()
		}
		sig, ok := callDeepActiveSig(depth - 1)
		runtime.KeepAlive(depth)
		return sig, ok
	}
	if sig, ok := callDeepActiveSig(75); ok || sig != ([32]byte{}) {
		t.Fatalf("deep non-panic activePanicStackSig = (%x, %v), want (zero, false)", sig, ok)
	}

	var emptyAgg statefulVacuityAggregator
	emptyAgg.recordTrial(1, false, nil)
	if msg := emptyAgg.evaluateOpsReached(10); msg != "" {
		t.Fatalf("empty evaluateOpsReached = %q, want empty", msg)
	}
	emptyAgg.addTentativeOps("S(empty)", nil)
	emptyAgg.removeTentativeOps("S(empty)", nil)

	var dCfg driverConfig
	WithRequireOpsReached().applyDriverOption(&dCfg)
	WithRequireOpsReached().applyDriverOption(&dCfg)
	if !dCfg.requireOpsReached {
		t.Fatalf("WithRequireOpsReached did not set requireOpsReached=true")
	}

	// 2. Deep non-GoString call stack (>= 40 frames) exercises collectInheritedGoStringDigests
	//    without false cycle detection.
	var callDeepFormat func(depth int, v any) string
	callDeepFormat = func(depth int, v any) string {
		if depth <= 0 {
			return FormatValue(v)
		}
		res := callDeepFormat(depth-1, v)
		runtime.KeepAlive(depth)
		return res
	}
	val42 := 42
	if got := callDeepFormat(45, &val42); got != "&[]int{42}[0]" {
		t.Fatalf("deep non-GoString FormatValue(&42) = %q, want &[]int{42}[0]", got)
	}

	// 3. Worst-case bounded truncation on wide slices, wide maps, and multi-byte UTF-8 boundary cut.
	hugeSlice := make([]string, 5000)
	for i := range hugeSlice {
		hugeSlice[i] = "payload_segment_0123456789abcdef"
	}
	gotSlice := FormatValue(hugeSlice)
	if !strings.HasSuffix(gotSlice, "...") || len(gotSlice) > maxFormatValueBytes+3 || !utf8.ValidString(gotSlice) {
		t.Fatalf("huge slice truncation violated bound or UTF-8: len=%d suffix=%q valid=%v",
			len(gotSlice), gotSlice[max(0, len(gotSlice)-8):], utf8.ValidString(gotSlice))
	}

	hugeMap := make(map[int]string, 600)
	for i := range 600 {
		hugeMap[i] = "map_value_payload_0123456789abcdef_0123456789abcdef"
	}
	gotMap1 := FormatValue(hugeMap)
	gotMap2 := FormatValue(hugeMap)
	if gotMap1 != gotMap2 || !strings.HasSuffix(gotMap1, "...") || len(gotMap1) > maxFormatValueBytes+3 {
		t.Fatalf("huge map truncation non-deterministic or out of bound: len=%d match=%v",
			len(gotMap1), gotMap1 == gotMap2)
	}

	// Deep linked chain hitting maxFormatValueBytes mid-field prefix before recursive formatValue.
	type deepChainNode struct {
		LongFieldNameForTruncationBoundary *deepChainNode
	}
	var head *deepChainNode
	for range 500 {
		head = &deepChainNode{LongFieldNameForTruncationBoundary: head}
	}
	gotChain := FormatValue(head)
	if !strings.HasSuffix(gotChain, "...") || len(gotChain) > maxFormatValueBytes+3 {
		t.Fatalf("deep chain truncation out of bound: len=%d", len(gotChain))
	}
}
