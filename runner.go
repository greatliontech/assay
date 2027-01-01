package assay

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"weak"

	"github.com/greatliontech/assay/internal/choicetree"
	"github.com/greatliontech/assay/internal/ir"
	"github.com/greatliontech/assay/internal/shrink"
)

func computeDiscardCap(checks int) int {
	if checks > math.MaxInt/10 {
		return math.MaxInt
	}
	return max(100, 10*checks)
}

const maxRetainedScratchTapeCap = 4096

type runnerEnv struct {
	outerTB      TB
	parentCtx    context.Context
	cfg          resolvedConfig
	id           runIdentity
	runNonce     uint64
	nextTrialSeq atomic.Uint64

	eagerMu          sync.Mutex
	tempMu           sync.Mutex
	baseTempDir      string
	labelMu          sync.Mutex
	committedLabels  map[string]struct{}
	vacuityMu        sync.Mutex
	vacuityAgg       statefulVacuityAggregator
	stackMu          sync.Mutex
	invokeStackCache map[[32]byte]string
	boundaryReturnPC atomic.Uintptr
	scratchMu        sync.Mutex
	scratchEvents    []ir.Event
	scratchMeta      []shrink.EventMeta
}

func (env *runnerEnv) takeScratchTape(recordMeta bool) shrink.Tape {
	env.scratchMu.Lock()
	evs := env.scratchEvents
	env.scratchEvents = nil
	var meta []shrink.EventMeta
	if recordMeta {
		meta = env.scratchMeta
		env.scratchMeta = nil
	}
	env.scratchMu.Unlock()
	if evs == nil {
		evs = make([]ir.Event, 0, 16)
	}
	if recordMeta && meta == nil {
		meta = make([]shrink.EventMeta, 0, 16)
	}
	return shrink.Tape{Events: evs, Meta: meta}
}

func (env *runnerEnv) putScratchTape(t *shrink.Tape) {
	evs := t.Events
	meta := t.Meta
	*t = shrink.Tape{}
	clear(evs)
	clear(meta)
	env.scratchMu.Lock()
	if evs != nil && cap(evs) <= maxRetainedScratchTapeCap {
		env.scratchEvents = evs[:0]
	}
	if meta != nil && cap(meta) <= maxRetainedScratchTapeCap {
		env.scratchMeta = meta[:0]
	}
	env.scratchMu.Unlock()
}

func (env *runnerEnv) hasCommittedLabel(label string) bool {
	env.labelMu.Lock()
	_, ok := env.committedLabels[label]
	env.labelMu.Unlock()
	return ok
}

func (env *runnerEnv) recordDriverTrial(trialAnchor uint64, isDiscarded bool, phases []rawDriverPhase) {
	if len(phases) == 0 {
		return
	}
	env.vacuityMu.Lock()
	env.vacuityAgg.recordTrial(trialAnchor, isDiscarded, phases)
	env.vacuityMu.Unlock()
}

func (env *runnerEnv) snapshotReachedOps(trialAnchor uint64, layers []driverLayerID, opSpecs []driverOpSpec, dst []bool) {
	env.vacuityMu.Lock()
	env.vacuityAgg.snapshotReachedOps(trialAnchor, layers, opSpecs, dst)
	env.vacuityMu.Unlock()
}

func (env *runnerEnv) evaluateDriverHealth(checks int) (badOrd, badMax int, vacFailed bool, opsReachedMsg string) {
	env.vacuityMu.Lock()
	defer env.vacuityMu.Unlock()
	badOrd, badMax, vacFailed = env.vacuityAgg.evaluate()
	if !vacFailed {
		opsReachedMsg = env.vacuityAgg.evaluateOpsReached(checks)
	}
	return badOrd, badMax, vacFailed, opsReachedMsg
}

func newRunnerEnv(outerTB TB, cfg resolvedConfig) *runnerEnv {
	return &runnerEnv{
		outerTB:   outerTB,
		parentCtx: outerTB.Context(),
		cfg:       cfg,
	}
}

func (env *runnerEnv) lazyBaseTempDir() string {
	env.tempMu.Lock()
	defer env.tempMu.Unlock()
	if env.baseTempDir == "" {
		env.baseTempDir = env.outerTB.TempDir()
	}
	return env.baseTempDir
}

func isTypedNil(v any) bool {
	switch rv := reflect.ValueOf(v); rv.Kind() {
	case reflect.Chan, reflect.Func, reflect.Map, reflect.Pointer, reflect.Slice:
		return rv.IsNil()
	default:
		return false
	}
}

func unwrapAssayT(tb TB) (*T, bool) {
	switch v := tb.(type) {
	case *T:
		return v, true
	case testingTBBridge:
		return v.at, true
	case *testingTBBridge:
		if v == nil {
			return nil, true
		}
		return v.at, true
	default:
		return nil, false
	}
}

func validateOuterTB(tb TB, caller string) {
	if tb == nil || isTypedNil(tb) {
		panic("assay: " + caller + " requires non-nil TB")
	}
	if _, ok := unwrapAssayT(tb); ok {
		panic("assay: nested or leaked *assay.T passed as outer TB to " + caller)
	}
}

type checkScopeGuard struct {
	mu     sync.Mutex
	active map[any]struct{}
}

var activeCheckScopes checkScopeGuard

func claimTestingTScope(tb TB) {
	if _, ok := tb.(*testing.T); !ok {
		return
	}
	ctx := tb.Context()
	if ctx == nil {
		return
	}
	activeCheckScopes.claim(tb, tb.Name(), ctx, tb.Cleanup)
}

func (g *checkScopeGuard) claim(key any, name string, ctx context.Context, registerCleanup func(func())) {
	if ctx.Err() != nil {
		panic(fmt.Sprintf("assay: Check called on completed or tearing-down *testing.T %q", name))
	}
	g.mu.Lock()
	if _, dup := g.active[key]; dup {
		g.mu.Unlock()
		panic(fmt.Sprintf(
			"assay: Check called more than once on %q: each Check binds its deterministic seed and ASSAY_REPLAY target to t.Name(), so wrap each Check in its own t.Run subtest",
			name,
		))
	}
	if g.active == nil {
		g.active = make(map[any]struct{})
	}
	g.active[key] = struct{}{}
	g.mu.Unlock()

	registerCleanup(func() {
		g.release(key)
	})
	if ctx.Err() != nil {
		g.release(key)
		panic(fmt.Sprintf("assay: Check called on completed or tearing-down *testing.T %q", name))
	}
}

func (g *checkScopeGuard) release(key any) {
	g.mu.Lock()
	delete(g.active, key)
	if len(g.active) == 0 {
		g.active = nil
	}
	g.mu.Unlock()
}

// Check executes prop across generated, exhausted, or replayed trials according
// to opts and ASSAY_* environment configuration. Each Check call owns one
// t.Name() target scope, so multiple Check calls inside one test function
// must run in distinct [testing.T.Run] subtests for single-target
// ASSAY_REPLAY reproduction. Panics on nil or typed-nil t, nil prop, any nil
// [Option], *[T] or [T.TestingTB] passed as outer [TB], or when called more
// than once on the same live [*testing.T] or on a tearing-down or completed
// [*testing.T].
func Check(t TB, prop func(*T), opts ...Option) Stats {
	validateOuterTB(t, "Check")
	if prop == nil {
		panic("assay: Check requires non-nil property")
	}
	rawCfg := applyRunOptions(opts)
	claimTestingTScope(t)
	id := extractRunIdentity(t, reflect.ValueOf(prop).Pointer())

	t.Helper()
	cfg, cfgErr := resolveRunConfig(rawCfg, id, false)
	if cfgErr != "" {
		t.Errorf("assay: %s", cfgErr)
		return Stats{}
	}

	env := newRunnerEnv(t, cfg)
	env.id = id

	if cfg.hasReplay {
		return env.executeAssayReplay(prop)
	}
	return env.executeSearch(prop)
}

func (env *runnerEnv) executeAssayReplay(prop func(*T)) Stats {
	env.outerTB.Helper()
	stats := Stats{Seed: env.cfg.seed}

	tok, err := ir.DecodeToken(env.cfg.replayRaw)
	if err != nil {
		env.outerTB.Errorf("assay: invalid ASSAY_REPLAY token: %s", err.Error())
		return stats
	}
	if tok.Target != env.id.targetID {
		env.outerTB.Errorf("%s", renderReplayTargetMismatch(tok.Target, env.id.targetID))
		return stats
	}

	if env.cfg.eagerRepro {
		env.writeEagerHeader(0)
	}

	trialRNG := rand.New(rand.NewPCG(env.cfg.seed, 0))
	sc := newStrictReplayCursor(tok.Events, tok.IsPrefix, false)
	tr := env.runOneTrial(trialSpec{
		mode:         modeStrictReplay,
		rng:          trialRNG,
		strict:       sc,
		recordMeta:   false,
		swarmEnabled: false,
		captureDraws: true,
	}, prop)

	if tr.contractErr != "" {
		stats.Checks = 1
		env.outerTB.Errorf("assay: contract error: %s", tr.contractErr)
		return stats
	}

	if tr.replayDivergeMsg != "" {
		stats.Checks = 1
		env.outerTB.Errorf("%s", renderReplayDivergence(tr.replayDivergeMsg))
		return stats
	}

	if tr.outcome == outcomeFail || tr.outcome == outcomeUnexpectedGoexit {
		stats.Checks = 1
		env.accumulateTrialTelemetry(&stats, tr)
		env.reportFinalFailure(tr, 0, 0, true)
		return stats
	}

	if tr.outcome == outcomeDiscard {
		stats.Discards = 1
		if !tok.IsPrefix || sc.pos < len(tok.Events) {
			env.outerTB.Errorf("%s", renderReplayDivergence("property discarded during recorded replay events"))
			return stats
		}
		if env.cfg.verbose {
			env.outerTB.Logf("assay: replay prefix trial discarded cleanly after prefix EOF")
		}
		return stats
	}

	stats.Checks = 1
	if sc.pos < len(tok.Events) {
		env.outerTB.Errorf("%s", renderReplayDivergence(
			"property returned before consuming all recorded replay events ("+
				strconv.Itoa(sc.pos)+"/"+strconv.Itoa(len(tok.Events))+")"))
		return stats
	}

	env.accumulateTrialTelemetry(&stats, tr)
	if env.cfg.verbose {
		env.logVerboseSummary(stats)
	}
	return stats
}

type aggPhaseStat struct {
	firstSeq uint64
	maxSteps int
	executed int
}

type aggDriverOpsStat struct {
	firstSeq      uint64
	opSpecs       []driverOpSpec
	executedOps   map[string]int
	ineligibleOps map[string]int
	earlyStops    int
}

type provisionalLayerRef struct {
	wp     weak.Pointer[byte]
	origin layerOrigin
	cross  int
}

type provisionalObs struct {
	firstSeq          uint64
	layers            []provisionalLayerRef
	invokeStack       string
	maxSteps          int
	executed          int
	requireOpsReached bool
	opSpecs           []driverOpSpec
	executedOps       map[string]int
	ineligibleOps     map[string]int
	earlyStops        int
	tentativeID       string
}

type statefulVacuityAggregator struct {
	nextObsSeq       uint64
	nextCrossID      int
	sweepThreshold   int
	layers           map[weak.Pointer[byte]]int
	provisional      []provisionalObs
	committed        map[driverPhaseKey]aggPhaseStat
	committedDrivers map[string]*aggDriverOpsStat
	tentativeOps     map[string]map[string]int
}

func (agg *statefulVacuityAggregator) commit(k driverPhaseKey, seq uint64, maxSteps, executed int) {
	if agg.committed == nil {
		agg.committed = make(map[driverPhaseKey]aggPhaseStat, 4)
	}
	if cur, exists := agg.committed[k]; exists {
		if seq < cur.firstSeq {
			cur.firstSeq = seq
		}
		if maxSteps > cur.maxSteps {
			cur.maxSteps = maxSteps
		}
		cur.executed += executed
		agg.committed[k] = cur
		return
	}
	agg.committed[k] = aggPhaseStat{
		firstSeq: seq,
		maxSteps: maxSteps,
		executed: executed,
	}
}

func mergeDriverOpSpecs(dst, src []driverOpSpec) []driverOpSpec {
	for _, sp := range src {
		merged := false
		for i := range dst {
			if dst[i].name == sp.name {
				if sp.weight > dst[i].weight {
					dst[i].weight = sp.weight
				}
				merged = true
				break
			}
		}
		if !merged {
			dst = append(dst, sp)
		}
	}
	return dst
}

func (agg *statefulVacuityAggregator) commitOps(
	driverIdentity string,
	seq uint64,
	opSpecs []driverOpSpec,
	executedOps map[string]int,
	ineligibleOps map[string]int,
	earlyStops int,
) {
	if agg.committedDrivers == nil {
		agg.committedDrivers = make(map[string]*aggDriverOpsStat, 4)
	}
	st, exists := agg.committedDrivers[driverIdentity]
	if !exists {
		st = &aggDriverOpsStat{
			firstSeq: seq,
			opSpecs:  slices.Clone(opSpecs),
		}
		agg.committedDrivers[driverIdentity] = st
	} else {
		if seq < st.firstSeq {
			st.firstSeq = seq
		}
		st.opSpecs = mergeDriverOpSpecs(st.opSpecs, opSpecs)
	}
	for opName, cnt := range executedOps {
		if st.executedOps == nil {
			st.executedOps = make(map[string]int, len(st.opSpecs))
		}
		st.executedOps[opName] += cnt
	}
	for opName, cnt := range ineligibleOps {
		if st.ineligibleOps == nil {
			st.ineligibleOps = make(map[string]int, len(st.opSpecs))
		}
		st.ineligibleOps[opName] += cnt
	}
	st.earlyStops += earlyStops
}

func (agg *statefulVacuityAggregator) addTentativeOps(tentID string, executedOps map[string]int) {
	if len(executedOps) == 0 {
		return
	}
	if agg.tentativeOps == nil {
		agg.tentativeOps = make(map[string]map[string]int, 4)
	}
	m := agg.tentativeOps[tentID]
	if m == nil {
		m = make(map[string]int, len(executedOps))
		agg.tentativeOps[tentID] = m
	}
	for opName, cnt := range executedOps {
		m[opName] += cnt
	}
}

func (agg *statefulVacuityAggregator) removeTentativeOps(tentID string, executedOps map[string]int) {
	if len(executedOps) == 0 {
		return
	}
	m := agg.tentativeOps[tentID]
	for opName, cnt := range executedOps {
		next := m[opName] - cnt
		if next <= 0 {
			delete(m, opName)
		} else {
			m[opName] = next
		}
	}
	if len(m) == 0 {
		delete(agg.tentativeOps, tentID)
	}
}

func formatDriverLineageID(n int, layerAt func(int) (cross int, ctorTrialStack string)) string {
	var b strings.Builder
	for i := range n {
		if i > 0 {
			b.WriteString("->")
		}
		cross, stack := layerAt(i)
		if cross > 0 {
			b.WriteByte('I')
			b.WriteString(strconv.Itoa(cross))
		} else {
			b.WriteString("S(")
			b.WriteString(stack)
			b.WriteByte(')')
		}
	}
	return b.String()
}

func (agg *statefulVacuityAggregator) formatLiveLayersID(layers []driverLayerID) string {
	return formatDriverLineageID(len(layers), func(i int) (int, string) {
		l := layers[i]
		return agg.layers[weak.Make(l.instID)], l.origin.ctorTrialStack
	})
}

func (agg *statefulVacuityAggregator) formatProvisionalLayersID(refs []provisionalLayerRef) string {
	return formatDriverLineageID(len(refs), func(i int) (int, string) {
		ref := refs[i]
		cross := ref.cross
		if cross == 0 {
			cross = agg.layers[ref.wp]
		}
		return cross, ref.origin.ctorTrialStack
	})
}

func (agg *statefulVacuityAggregator) refreshTentativeIdentities() {
	for i := range agg.provisional {
		obs := &agg.provisional[i]
		if !obs.requireOpsReached || len(obs.executedOps) == 0 {
			continue
		}
		nextID := agg.formatProvisionalLayersID(obs.layers)
		if nextID != obs.tentativeID {
			agg.removeTentativeOps(obs.tentativeID, obs.executedOps)
			obs.tentativeID = nextID
			agg.addTentativeOps(nextID, obs.executedOps)
		}
	}
}

func (agg *statefulVacuityAggregator) recordTrial(trialAnchor uint64, isDiscarded bool, phases []rawDriverPhase) {
	if len(phases) == 0 {
		return
	}
	if agg.sweepThreshold == 0 {
		agg.sweepThreshold = 64
	}
	promoted := false
	for _, p := range phases {
		agg.nextObsSeq++
		seq := agg.nextObsSeq
		exec := p.executed
		var execOps map[string]int
		var ineligOps map[string]int
		early := 0
		if isDiscarded {
			exec = 0
		} else {
			execOps = p.executedOps
			ineligOps = p.ineligibleOps
			early = p.earlyStops
		}
		trackOpsReached := !isDiscarded && p.requireOpsReached && p.maxSteps > 0
		if len(p.layers) == 0 {
			agg.commit(driverPhaseKey{
				driverIdentity: "raw:" + p.siteHint,
				invokeStack:    p.invokeStack,
			}, seq, p.maxSteps, exec)
			continue
		}
		if agg.layers == nil {
			agg.layers = make(map[weak.Pointer[byte]]int, 8)
		}
		allCross := true
		for _, l := range p.layers {
			wp := weak.Make(l.instID)
			cross, ok := agg.layers[wp]
			if !ok {
				if l.origin.ctorTrialAnchor != trialAnchor {
					agg.nextCrossID++
					cross = agg.nextCrossID
				}
				agg.layers[wp] = cross
			} else if cross == 0 && l.origin.ctorTrialAnchor != trialAnchor {
				agg.nextCrossID++
				cross = agg.nextCrossID
				agg.layers[wp] = cross
				promoted = true
			}
			if cross == 0 {
				allCross = false
			}
		}
		if allCross {
			drvID := agg.formatLiveLayersID(p.layers)
			agg.commit(driverPhaseKey{
				driverIdentity: drvID,
				invokeStack:    p.invokeStack,
			}, seq, p.maxSteps, exec)
			if trackOpsReached {
				agg.commitOps(drvID, seq, p.opSpecs, execOps, ineligOps, early)
			}
			continue
		}
		refs := make([]provisionalLayerRef, len(p.layers))
		for i, l := range p.layers {
			wp := weak.Make(l.instID)
			refs[i] = provisionalLayerRef{
				wp:     wp,
				origin: l.origin,
				cross:  agg.layers[wp],
			}
		}
		var obsSpecs []driverOpSpec
		var obsExecOps map[string]int
		var obsIneligOps map[string]int
		obsEarly := 0
		var tentID string
		if trackOpsReached {
			obsSpecs = p.opSpecs
			obsExecOps = execOps
			obsIneligOps = ineligOps
			obsEarly = early
			if len(obsExecOps) > 0 {
				tentID = agg.formatProvisionalLayersID(refs)
				agg.addTentativeOps(tentID, obsExecOps)
			}
		}
		agg.provisional = append(agg.provisional, provisionalObs{
			firstSeq:          seq,
			layers:            refs,
			invokeStack:       p.invokeStack,
			maxSteps:          p.maxSteps,
			executed:          exec,
			requireOpsReached: trackOpsReached,
			opSpecs:           obsSpecs,
			executedOps:       obsExecOps,
			ineligibleOps:     obsIneligOps,
			earlyStops:        obsEarly,
			tentativeID:       tentID,
		})
	}
	if promoted && len(agg.provisional) > 0 {
		agg.refreshTentativeIdentities()
	}
	if len(agg.provisional) >= agg.sweepThreshold {
		agg.sweep(false)
	}
}

func (agg *statefulVacuityAggregator) sweep(final bool) {
	dst := agg.provisional[:0]
	for _, obs := range agg.provisional {
		resolved := true
		for i := range obs.layers {
			ref := &obs.layers[i]
			if ref.cross != 0 {
				continue
			}
			if cross := agg.layers[ref.wp]; cross > 0 {
				ref.cross = cross
				continue
			}
			if final || ref.wp.Value() == nil {
				ref.cross = -1
				continue
			}
			resolved = false
		}
		if resolved {
			drvID := agg.formatProvisionalLayersID(obs.layers)
			agg.commit(driverPhaseKey{
				driverIdentity: drvID,
				invokeStack:    obs.invokeStack,
			}, obs.firstSeq, obs.maxSteps, obs.executed)
			if obs.requireOpsReached {
				agg.removeTentativeOps(obs.tentativeID, obs.executedOps)
				agg.commitOps(drvID, obs.firstSeq, obs.opSpecs, obs.executedOps, obs.ineligibleOps, obs.earlyStops)
			}
		} else {
			dst = append(dst, obs)
		}
	}
	clear(agg.provisional[len(dst):])
	agg.provisional = dst
	if !final {
		for wp := range agg.layers {
			if wp.Value() == nil {
				delete(agg.layers, wp)
			}
		}
		agg.sweepThreshold = max(64, 2*len(agg.provisional))
	}
}

func matchesProvisionalPromotionLayers(
	trialAnchor uint64,
	layers []driverLayerID,
	obsLayers []provisionalLayerRef,
	aggLayers map[weak.Pointer[byte]]int,
) bool {
	for j, l := range layers {
		ref := obsLayers[j]
		if l.origin.ctorTrialAnchor != trialAnchor {
			if ref.wp != weak.Make(l.instID) {
				return false
			}
		} else if ref.cross > 0 || aggLayers[ref.wp] > 0 || ref.origin.ctorTrialStack != l.origin.ctorTrialStack {
			return false
		}
	}
	return true
}

func (agg *statefulVacuityAggregator) snapshotReachedOps(trialAnchor uint64, layers []driverLayerID, opSpecs []driverOpSpec, dst []bool) {
	clear(dst)
	if len(agg.committedDrivers) == 0 && len(agg.tentativeOps) == 0 {
		return
	}
	needsProvisionalPromotionScan := false
	for _, l := range layers {
		if l.origin.ctorTrialAnchor == trialAnchor {
			continue
		}
		cross, seen := agg.layers[weak.Make(l.instID)]
		if !seen {
			return
		}
		if cross == 0 {
			needsProvisionalPromotionScan = true
		}
	}
	if !needsProvisionalPromotionScan {
		id := agg.formatLiveLayersID(layers)
		if st, ok := agg.committedDrivers[id]; ok && len(st.executedOps) > 0 {
			for i, sp := range opSpecs {
				if st.executedOps[sp.name] > 0 {
					dst[i] = true
				}
			}
		}
		if tent, ok := agg.tentativeOps[id]; ok {
			for i, sp := range opSpecs {
				if tent[sp.name] > 0 {
					dst[i] = true
				}
			}
		}
		return
	}
	for idx := range agg.provisional {
		obs := &agg.provisional[idx]
		if !obs.requireOpsReached || len(obs.executedOps) == 0 || len(obs.layers) != len(layers) {
			continue
		}
		if !matchesProvisionalPromotionLayers(trialAnchor, layers, obs.layers, agg.layers) {
			continue
		}
		for i, sp := range opSpecs {
			if obs.executedOps[sp.name] > 0 {
				dst[i] = true
			}
		}
	}
}

func (agg *statefulVacuityAggregator) evaluate() (badOrdinal, badMaxSteps int, failed bool) {
	agg.sweep(true)
	if len(agg.committed) == 0 {
		return 0, 0, false
	}
	type keyedPhase struct {
		key  driverPhaseKey
		stat aggPhaseStat
	}
	ordered := make([]keyedPhase, 0, len(agg.committed))
	for k, st := range agg.committed {
		ordered = append(ordered, keyedPhase{key: k, stat: st})
	}
	slices.SortFunc(ordered, func(a, b keyedPhase) int {
		return cmp.Compare(a.stat.firstSeq, b.stat.firstSeq)
	})
	ordByIdentity := make(map[string]int, len(ordered))
	for _, item := range ordered {
		ord := ordByIdentity[item.key.driverIdentity]
		ordByIdentity[item.key.driverIdentity] = ord + 1
		if item.stat.maxSteps > 0 && item.stat.executed == 0 {
			return ord, item.stat.maxSteps, true
		}
	}
	return 0, 0, false
}

func (agg *statefulVacuityAggregator) evaluateOpsReached(checks int) string {
	agg.sweep(true)
	if len(agg.committedDrivers) == 0 {
		return ""
	}
	ordered := make([]*aggDriverOpsStat, 0, len(agg.committedDrivers))
	for _, st := range agg.committedDrivers {
		ordered = append(ordered, st)
	}
	slices.SortFunc(ordered, func(a, b *aggDriverOpsStat) int {
		return cmp.Compare(a.firstSeq, b.firstSeq)
	})
	var reports []unreachedDriverReport
	for _, st := range ordered {
		var unreached []string
		for _, sp := range st.opSpecs {
			if sp.weight > 0 && st.executedOps[sp.name] == 0 {
				unreached = append(unreached, sp.name)
			}
		}
		if len(unreached) > 0 {
			slices.Sort(unreached)
			reports = append(reports, unreachedDriverReport{
				unreached:     unreached,
				opSpecs:       st.opSpecs,
				executedOps:   st.executedOps,
				ineligibleOps: st.ineligibleOps,
				earlyStops:    st.earlyStops,
			})
		}
	}
	if len(reports) == 0 {
		return ""
	}
	return renderUnreachedDriverOps(checks, reports)
}

type searchStepStatus uint8

const (
	searchStepReady searchStepStatus = iota
	searchStepDone
	searchStepMustExhaustLimit
)

type searchSession struct {
	env           *runnerEnv
	tree          *choicetree.Tree
	mode          execMode
	boundCap      int
	discardCap    int
	trialIdx      int
	trackPhases   bool
	skipTelemetry bool
}

func (env *runnerEnv) newSearchSession(trackPhases bool) searchSession {
	mode := modeAuto
	boundCap := env.cfg.checks / 4
	if env.cfg.mustExhaust {
		mode = modeMustExhaust
		boundCap = 0
	}
	return searchSession{
		env:           env,
		tree:          choicetree.NewTree(),
		mode:          mode,
		boundCap:      boundCap,
		discardCap:    computeDiscardCap(env.cfg.checks),
		trackPhases:   trackPhases,
		skipTelemetry: !trackPhases,
	}
}

func (s *searchSession) checkNext(checks, discards int) searchStepStatus {
	if s.tree.Exhausted() {
		return searchStepDone
	}
	if s.env.cfg.mustExhaust {
		if checks+discards >= s.env.cfg.checks {
			return searchStepMustExhaustLimit
		}
	} else if checks >= s.env.cfg.checks {
		return searchStepDone
	}
	return searchStepReady
}

func (s *searchSession) runStep(hintCur *shrink.ReplayCursor, prop func(*T)) *trialResult {
	idx := s.trialIdx
	s.trialIdx++
	if s.env.cfg.eagerRepro {
		s.env.writeEagerHeader(idx)
	}
	trialRNG := rand.New(rand.NewPCG(s.env.cfg.seed, uint64(idx)+1))
	walk := s.tree.StartTrial(trialRNG, idx, s.boundCap, s.env.cfg.mustExhaust)
	if hintCur != nil {
		walk.SetHint(hintCur)
	}
	tr := s.env.runOneTrial(trialSpec{
		mode:          s.mode,
		rng:           trialRNG,
		walk:          walk,
		hintCursor:    hintCur,
		recordMeta:    true,
		swarmEnabled:  s.mode == modeAuto && s.env.cfg.swarm,
		captureDraws:  false,
		trackPhases:   s.trackPhases,
		skipTelemetry: s.skipTelemetry,
	}, prop)
	if tr.contractErr != "" {
		walk.Abort()
		return tr
	}
	switch tr.outcome {
	case outcomePass:
		walk.Commit()
	case outcomeDiscard:
		if tr.filterCapDiscard {
			walk.Abort()
		} else {
			walk.Commit()
		}
	default:
		walk.Abort()
	}
	return tr
}

func (env *runnerEnv) executeSearch(prop func(*T)) (stats Stats) {
	env.outerTB.Helper()
	env.runNonce = drawRandomSeed()
	stats = Stats{Seed: env.cfg.seed}
	sess := env.newSearchSession(true)
	targetSched := shrink.NewTargetScheduler(shrink.TargetConfig{})
	targetRNG := rand.New(rand.NewPCG(env.cfg.seed^0x9e3779b97f4a7c15, 0xa55a7))

	discardReasons := make(map[string]int)
	sawUniqueCollision := false
	var trialReachedGates []coverageGate
	var seenTrialReached map[string]struct{}
	passingDrawCalls := 0
	passingDriverPhases := 0
	var sharedHintCur *shrink.ReplayCursor

	defer func() {
		if sess.mode == modeAuto {
			stats.Targets = targetSched.BestTargets()
		}
	}()

	for {
		step := sess.checkNext(stats.Checks, stats.Discards)
		if step == searchStepDone {
			stats.Exhausted = sess.tree.Exhausted()
			break
		}
		if step == searchStepMustExhaustLimit {
			env.outerTB.Errorf("%s", renderMustExhaustLimit(env.cfg.checks, stats.Checks, stats.Discards, discardReasons, sawUniqueCollision))
			return stats
		}

		var hintCur *shrink.ReplayCursor
		if sess.mode == modeAuto && targetSched.HasTargets() {
			if cand, _, ok := targetSched.NextCandidate(targetRNG); ok {
				if sharedHintCur == nil {
					sharedHintCur = new(shrink.ReplayCursor)
				}
				sharedHintCur.Reset(cand.Events)
				hintCur = sharedHintCur
			}
		}

		trialNum := sess.trialIdx + 1
		tr := sess.runStep(hintCur, prop)
		if tr.contractErr != "" {
			env.outerTB.Errorf("assay: contract error: %s", tr.contractErr)
			return stats
		}

		switch tr.outcome {
		case outcomePass:
			stats.Checks++
			passingDrawCalls += tr.drawCalls
			passingDriverPhases += len(tr.driverPhases)
			env.recordDriverTrial(tr.trialAnchor, false, tr.driverPhases)
			env.accumulateTrialTelemetry(&stats, tr)
			for _, lbl := range tr.reqReached {
				if _, ok := seenTrialReached[lbl]; ok {
					continue
				}
				if seenTrialReached == nil {
					seenTrialReached = make(map[string]struct{}, len(tr.reqReached))
				}
				seenTrialReached[lbl] = struct{}{}
				trialReachedGates = append(trialReachedGates, coverageGate{label: lbl, reachedOnly: true})
			}
			if sess.mode == modeAuto && len(tr.targets) > 0 {
				targetSched.RecordTrial(targetRNG, stats.Checks-1, env.cfg.checks, tr.tape, tr.targets)
			}
			env.putScratchTape(&tr.tape)
			if env.cfg.verbose {
				env.outerTB.Logf("assay: trial #%d passed (checks=%d discards=%d)", trialNum, stats.Checks, stats.Discards)
			}
			if sess.tree.Exhausted() {
				stats.Exhausted = true
			}

		case outcomeDiscard:
			stats.Discards++
			env.recordDriverTrial(tr.trialAnchor, true, tr.driverPhases)
			discardReasons[tr.discardReason]++
			if tr.discardUniqueCollided {
				sawUniqueCollision = true
			}
			env.putScratchTape(&tr.tape)
			if sess.tree.Exhausted() {
				stats.Exhausted = true
				break
			}
			if !env.cfg.mustExhaust && stats.Discards > sess.discardCap {
				env.outerTB.Errorf("%s", renderDiscardExhaustion(stats.Checks, stats.Discards, false, discardReasons))
				return stats
			}

		case outcomeFail, outcomeUnexpectedGoexit:
			stats.Checks++
			env.accumulateTrialTelemetry(&stats, tr)
			if sess.mode == modeAuto && len(tr.targets) > 0 {
				targetSched.RecordTrial(targetRNG, stats.Checks-1, env.cfg.checks, tr.tape, tr.targets)
			}
			env.handleSearchFailure(&stats, tr, prop)
			return stats
		}
	}

	// Post-search health checks.
	if stats.Exhausted && stats.Checks == 0 {
		env.outerTB.Errorf("%s", renderDiscardExhaustion(0, stats.Discards, true, discardReasons))
		return stats
	}
	if passingDrawCalls == 0 && passingDriverPhases == 0 {
		env.outerTB.Errorf("assay: healthcheck zero-draw-vacuity failed: property passed %d checks with zero Draw calls and zero Driver phases",
			stats.Checks)
		return stats
	}
	badOrd, badMax, vacFailed, opsReachedMsg := env.evaluateDriverHealth(stats.Checks)
	if vacFailed {
		env.outerTB.Errorf("assay: healthcheck stateful-vacuity failed: Driver phase #%d (MaxSteps=%d) executed zero applicable operations across %d checks",
			badOrd+1, badMax, stats.Checks)
		return stats
	}
	if opsReachedMsg != "" {
		env.outerTB.Errorf("%s", opsReachedMsg)
		return stats
	}

	// Declarative coverage gates.
	if len(env.cfg.gates) > 0 || len(trialReachedGates) > 0 {
		gates := env.cfg.gates
		if len(trialReachedGates) > 0 {
			gates = make([]coverageGate, 0, len(env.cfg.gates)+len(trialReachedGates))
			gates = append(gates, env.cfg.gates...)
			gates = append(gates, trialReachedGates...)
		}
		if gateMsg := evaluateCoverageGates(gates, stats.Checks, stats.Labels); gateMsg != "" {
			env.outerTB.Errorf("%s", gateMsg)
			return stats
		}
	}

	if env.cfg.verbose {
		env.logVerboseSummary(stats)
	}
	return stats
}

func (env *runnerEnv) accumulateTrialTelemetry(stats *Stats, tr *trialResult) {
	if len(tr.labels) > 0 {
		if stats.Labels == nil {
			stats.Labels = make(map[string]int, len(tr.labels))
		}
		env.labelMu.Lock()
		if env.committedLabels == nil {
			env.committedLabels = make(map[string]struct{}, len(tr.labels))
		}
		for _, lbl := range tr.labels {
			stats.Labels[lbl]++
			env.committedLabels[lbl] = struct{}{}
		}
		env.labelMu.Unlock()
	}
	for _, ev := range tr.driverEvents {
		switch ev.kind {
		case driverEvExecuted:
			if stats.Driver.Executed == nil {
				stats.Driver.Executed = make(map[string]int, 4)
			}
			stats.Driver.Executed[ev.opName]++
		case driverEvIneligible:
			if stats.Driver.Ineligible == nil {
				stats.Driver.Ineligible = make(map[string]int, 4)
			}
			stats.Driver.Ineligible[ev.opName]++
		case driverEvEarlyStop:
			stats.Driver.EarlyStops++
		}
	}
}

func (env *runnerEnv) verifyFlakyReplay(events []ir.Event, wantVerdict verdictKey, captureDraws bool, prop func(*T)) (*trialResult, string) {
	sc := newStrictReplayCursor(events, false, true)
	vr := env.runOneTrial(trialSpec{
		mode:         modeStrictReplay,
		strict:       sc,
		recordMeta:   false,
		swarmEnabled: false,
		captureDraws: captureDraws,
	}, prop)

	if vr.contractErr != "" {
		return vr, "flaky-replay hit contract error: " + vr.contractErr
	}
	if vr.replayDivergeMsg != "" {
		return vr, "flaky-replay diverged in choice/span sequence: " + vr.replayDivergeMsg
	}
	switch vr.outcome {
	case outcomePass:
		return vr, "flaky-replay passed instead of reproducing failure"
	case outcomeDiscard:
		return vr, "flaky-replay discarded instead of reproducing failure"
	}
	if sc.pos < len(events) {
		return vr, "flaky-replay left unconsumed recorded events"
	}
	if vr.verdict != wantVerdict {
		return vr, "flaky-replay failed with a different verdict identity"
	}
	return vr, ""
}

func (env *runnerEnv) reportFinalFailure(tr *trialResult, checkNum, shrinkTrials int, isReplay bool) {
	env.outerTB.Helper()
	cbOutputs := invokeOnFailureCallbacks(tr.onFailure)
	reproTok := ir.EncodeToken(ir.Token{
		IsPrefix: tr.isPrefix,
		Target:   env.id.targetID,
		Events:   tr.tape.Events,
	})
	env.outerTB.Errorf("%s", env.renderFinalFailure(tr, cbOutputs, reproTok, checkNum, shrinkTrials, isReplay))
}

func (env *runnerEnv) runAdaptiveShrink(initial shrink.Tape, cfg shrink.Config, wantVerdict verdictKey, prop func(*T)) shrink.Result {
	adaptiveCur := new(shrink.ReplayCursor)
	var prevTape shrink.Tape
	defer env.putScratchTape(&prevTape)
	return shrink.Shrink(initial, cfg, func(cand shrink.Tape) shrink.EvalResult {
		env.putScratchTape(&prevTape)
		adaptiveCur.Reset(cand.Events)
		sr := env.runOneTrial(trialSpec{
			mode:       modeAdaptiveReplay,
			adaptive:   adaptiveCur,
			recordMeta: true,
		}, prop)
		prevTape = sr.tape
		if sr.shrinkRejected || sr.contractErr != "" {
			return shrink.EvalResult{}
		}
		if (sr.outcome != outcomeFail && sr.outcome != outcomeUnexpectedGoexit) || sr.verdict != wantVerdict {
			return shrink.EvalResult{Realized: sr.tape.Events}
		}
		return shrink.EvalResult{
			Accepted:     true,
			Recorded:     sr.tape,
			Discarded:    sr.wasDiscarded,
			DiscardTaint: sr.discardTaint,
		}
	})
}

func (env *runnerEnv) handleSearchFailure(stats *Stats, orig *trialResult, prop func(*T)) {
	env.outerTB.Helper()
	checkNum := stats.Checks
	shrinkBudget := env.cfg.shrinkTrials

	if shrinkBudget <= 0 {
		vr, flakyMsg := env.verifyFlakyReplay(orig.tape.Events, orig.verdict, true, prop)
		if flakyMsg != "" {
			env.outerTB.Errorf("assay: healthcheck flaky-replay failed: %s", flakyMsg)
			return
		}
		env.reportFinalFailure(vr, checkNum, 0, false)
		return
	}

	// Pre-shrink verification replay (zero Go value capture).
	if _, flakyMsg := env.verifyFlakyReplay(orig.tape.Events, orig.verdict, false, prop); flakyMsg != "" {
		env.outerTB.Errorf("assay: healthcheck flaky-replay failed: %s", flakyMsg)
		return
	}

	shrinkCfg := shrink.Config{
		Budget:              shrinkBudget,
		InitialDiscarded:    orig.wasDiscarded,
		InitialDiscardTaint: orig.discardTaint,
	}
	if env.cfg.verbose {
		shrinkCfg.OnAccept = func(best shrink.Tape) {
			_, _ = fmt.Fprintf(env.outerTB.Output(), "assay: shrink accepted candidate (%d events, digest=%x)\n", len(best.Events), best.Digest())
		}
	}
	shrinkRes := env.runAdaptiveShrink(orig.tape, shrinkCfg, orig.verdict, prop)
	stats.ShrinkTrials = shrinkRes.Trials

	// Post-shrink verification replay combined with final Go drawn-value capture.
	vr, flakyMsg := env.verifyFlakyReplay(shrinkRes.Best.Events, orig.verdict, true, prop)
	if flakyMsg != "" {
		env.outerTB.Errorf("assay: healthcheck flaky-replay failed after shrinking: %s", flakyMsg)
		return
	}
	env.reportFinalFailure(vr, checkNum, shrinkRes.Trials, false)
}

// AssertShrinks searches for a non-minimal counterexample drawn from gen
// satisfying fault(v) && !minimal(v), shrinks it under fault(v), and verifies
// that the minimized counterexample satisfies minimal(v). AssertShrinks fails
// t if RequireReached or RequireCoverage options are supplied, if fault never
// triggers, if fault triggers only on values already satisfying minimal, or if
// the minimized counterexample does not satisfy minimal. It honors other opts
// and [WithEnv] while ignoring ASSAY_REPLAY. Panics on nil or typed-nil t, nil
// or uninitialized gen, nil fault, nil minimal, any nil [Option], *[T] or
// [T.TestingTB] passed as outer [TB], or when called on an already-claimed,
// tearing-down, or completed [*testing.T].
func AssertShrinks[V any](t TB, gen *Gen[V], fault func(V) bool, minimal func(V) bool, opts ...Option) {
	validateOuterTB(t, "AssertShrinks")
	if !gen.valid() {
		panic("assay: AssertShrinks requires non-nil *Gen")
	}
	if fault == nil {
		panic("assay: AssertShrinks requires non-nil fault predicate")
	}
	if minimal == nil {
		panic("assay: AssertShrinks requires non-nil minimal predicate")
	}
	rawCfg := applyRunOptions(opts)
	claimTestingTScope(t)
	id := extractRunIdentity(t, reflect.ValueOf(fault).Pointer())

	t.Helper()
	cfg, cfgErr := resolveRunConfig(rawCfg, id, true)
	if cfgErr != "" {
		t.Errorf("assay: %s", cfgErr)
		return
	}
	if len(cfg.gates) > 0 {
		t.Errorf("assay: AssertShrinks does not support RequireReached or RequireCoverage options")
		return
	}

	env := newRunnerEnv(t, cfg)
	env.id = id
	sess := env.newSearchSession(false)

	const witnessVerdict = "assert-shrinks-fault"
	wantVerdict := verdictKey{kind: verdictExplicit, explicit: witnessVerdict}

	sawMinimalFault := false
	checks := 0
	discards := 0
	var witnessTape shrink.Tape
	witnessDiscarded := false
	witnessDiscardTaint := ""
	foundWitness := false

	for !foundWitness {
		step := sess.checkNext(checks, discards)
		if step == searchStepDone {
			break
		}
		if step == searchStepMustExhaustLimit {
			t.Errorf("assay: AssertShrinks MustExhaust(%d) reached trial limit before exhausting domain", cfg.checks)
			return
		}

		trialNum := sess.trialIdx + 1
		trialSawMinimal := false
		tr := sess.runStep(nil, func(at *T) {
			v := gen.Draw(at, "value")
			if at.Failed() {
				return
			}
			if fault(v) {
				if minimal(v) {
					trialSawMinimal = true
					return
				}
				at.Verdict(witnessVerdict)
				at.FailNow()
			}
		})

		if tr.contractErr != "" {
			t.Errorf("assay: contract error: %s", tr.contractErr)
			return
		}
		switch tr.outcome {
		case outcomePass, outcomeDiscard:
			env.putScratchTape(&tr.tape)
			if tr.outcome == outcomePass || trialSawMinimal {
				checks++
				if trialSawMinimal {
					sawMinimalFault = true
				}
				if cfg.verbose {
					t.Logf("assay: AssertShrinks trial #%d passed (checks=%d discards=%d)", trialNum, checks, discards)
				}
				break
			}
			discards++
			if !cfg.mustExhaust && !sess.tree.Exhausted() && discards > sess.discardCap {
				t.Errorf("assay: AssertShrinks exceeded discard cap (%d discards)", discards)
				return
			}
		case outcomeFail, outcomeUnexpectedGoexit:
			if tr.verdict != wantVerdict {
				t.Errorf("%s", formatAssertShrinksUnexpectedErrors(
					"assay: AssertShrinks property raised unexpected failure before fault predicate",
					tr.errors,
				))
				return
			}
			witnessTape = tr.tape
			witnessDiscarded = tr.wasDiscarded
			witnessDiscardTaint = tr.discardTaint
			foundWitness = true
		}
	}

	if !foundWitness {
		if sawMinimalFault {
			t.Errorf("assay: AssertShrinks triggered fault only on values already satisfying minimal")
		} else {
			t.Errorf("assay: AssertShrinks never triggered fault across %d checks (%d discards)", checks, discards)
		}
		return
	}

	asShrinkCfg := shrink.Config{
		Budget:              cfg.shrinkTrials,
		InitialDiscarded:    witnessDiscarded,
		InitialDiscardTaint: witnessDiscardTaint,
	}
	if cfg.verbose {
		asShrinkCfg.OnAccept = func(best shrink.Tape) {
			_, _ = fmt.Fprintf(t.Output(), "assay: AssertShrinks accepted shrink candidate (%d events)\n", len(best.Events))
		}
	}
	shrinkRes := env.runAdaptiveShrink(witnessTape, asShrinkCfg, wantVerdict, func(at *T) {
		v := gen.Draw(at, "value")
		if !at.Failed() && fault(v) {
			at.Verdict(witnessVerdict)
			at.FailNow()
		}
	})

	var finalVal V
	var finalFaulted, finalMinimal bool
	strictCur := newStrictReplayCursor(shrinkRes.Best.Events, false, true)
	vr := env.runOneTrial(trialSpec{
		mode:   modeStrictReplay,
		strict: strictCur,
	}, func(at *T) {
		finalVal = gen.Draw(at, "value")
		if at.Failed() {
			return
		}
		finalFaulted = fault(finalVal)
		if finalFaulted {
			finalMinimal = minimal(finalVal)
		}
	})
	if vr.contractErr != "" || vr.replayDivergeMsg != "" || strictCur.pos != len(shrinkRes.Best.Events) {
		t.Errorf("assay: AssertShrinks shrunk witness failed to reproduce fault deterministically")
		return
	}
	if vr.outcome == outcomeFail || vr.outcome == outcomeUnexpectedGoexit {
		t.Errorf("%s", formatAssertShrinksUnexpectedErrors(
			"assay: AssertShrinks property raised unexpected failure during final verification",
			vr.errors,
		))
		return
	}
	validFinalOutcome := vr.outcome == outcomePass ||
		(vr.outcome == outcomeDiscard && vr.discardTaint == shrinkRes.DiscardTaint)
	if !validFinalOutcome || !finalFaulted {
		t.Errorf("assay: AssertShrinks shrunk witness failed to reproduce fault deterministically")
		return
	}
	if !finalMinimal {
		t.Errorf("assay: AssertShrinks counterexample %s did not satisfy minimal predicate after %d shrink trials",
			FormatValue(finalVal), shrinkRes.Trials)
		return
	}
	if cfg.verbose {
		t.Logf("assay: AssertShrinks verified minimal counterexample %s in %d shrink trials",
			FormatValue(finalVal), shrinkRes.Trials)
	}
}

func invokeOnFailureCallbacks(cbs []func() string) []string {
	var out []string
	for _, fn := range cbs {
		var (
			text     string
			panicked bool
			unexp    bool
			pVal     any
			pPCs     []uintptr
			finished bool
		)
		done := make(chan struct{})
		go func() {
			defer close(done)
			observeStep(func() {
				text = fn()
			}, &finished, &panicked, &unexp, &pVal, &pPCs)
		}()
		<-done
		switch {
		case panicked:
			out = append(out, formatPanicMessage(pVal))
		case !finished:
			out = append(out, "on-failure callback exited via runtime.Goexit()")
		case text != "":
			out = append(out, text)
		}
	}
	return out
}
