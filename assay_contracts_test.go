package assay

import (
	"fmt"
	"math"
	"math/rand/v2"
	"reflect"
	"runtime"
	"slices"
	"testing"
	"unicode"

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
	// 1. Closed 12x12 compile-time option subtyping adjacency matrix (REQ-gen-options-sealing, REQ-run-tb-surface)
	//    plus closed 17x12 concrete-option & static-signature verification (REQ-arch-packages).
	tRunOpt := reflect.TypeFor[Option]()
	tDrvOpt := reflect.TypeFor[DriverOption]()
	tSwarmOpt := reflect.TypeFor[SwarmOption]()
	tIntOpt := reflect.TypeFor[IntOption]()
	tFloatOpt := reflect.TypeFor[FloatOption]()
	tFloatRangeOpt := reflect.TypeFor[FloatRangeOption]()
	tBytesOpt := reflect.TypeFor[BytesOption]()
	tStringOpt := reflect.TypeFor[StringOption]()
	tLenOpt := reflect.TypeFor[LenOption]()
	tRuneOpt := reflect.TypeFor[RuneOption]()
	tUnifOpt := reflect.TypeFor[UniformOption]()
	tSubOpt := reflect.TypeFor[SubnormalOption]()

	allOptionIfaces := []reflect.Type{
		tRunOpt, tDrvOpt, tSwarmOpt,
		tIntOpt, tFloatOpt, tFloatRangeOpt,
		tBytesOpt, tStringOpt, tLenOpt, tRuneOpt,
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
				t.Fatalf("closed 12x12 matrix: %v.Implements(%v) = %v, want %v", sub, sup, got, want)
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

	// Every concrete option value must implement strictly the exact supertype closure of its
	// constructor's exported static return interface across all 12 option interfaces (<==>).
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
		{"SmallLen", SmallLen, SmallLen(), tLenOpt},
		{"BoundaryLen", BoundaryLen, BoundaryLen(), tLenOpt},
		{"UniformLen", UniformLen, UniformLen(), tLenOpt},
		{"ByteAlphabet", ByteAlphabet, ByteAlphabet([]byte("ab")), tBytesOpt},
		{"ByteRange", ByteRange, ByteRange('a', 'b'), tBytesOpt},
		{"UTF8", UTF8, UTF8(), tRuneOpt},
		{"ASCII", ASCII, ASCII(), tRuneOpt},
		{"AdversarialUTF8", AdversarialUTF8, AdversarialUTF8(), tRuneOpt},
		{"Alphabet", Alphabet, Alphabet("ab"), tRuneOpt},
		{"RuneTable", RuneTable, RuneTable(unicode.ASCII_Hex_Digit), tRuneOpt},
		{"WithSwarm", WithSwarm, WithSwarm(), tSwarmOpt},
		{"WithChecks", WithChecks, WithChecks(1), tRunOpt},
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
	// dropping the outer *Gen[V] reference; Deferred's closure MUST retain its GenID anchor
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
			// tape[mark] is SpanDraw; tape[mark+1] is SpanRecursive carrying RecursiveMeta(genID).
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
	if got := iCustomFmt.Call("hi"); got.String() != "Echo(<hi>)" || got.GoString() != "Echo.Call(<hi>)" {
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
