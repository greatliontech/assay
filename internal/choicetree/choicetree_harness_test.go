package choicetree

import (
	"bytes"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"unicode"
	"unicode/utf8"

	"github.com/greatliontech/assay/internal/ir"
)

func mustFromRuneTables(t *testing.T, tables ...*unicode.RangeTable) ir.RuneAlphabet {
	t.Helper()
	alpha, errMsg := ir.TryFromRuneTables(tables...)
	if errMsg != "" {
		t.Fatalf("TryFromRuneTables: %s", errMsg)
	}
	return alpha
}

// Self-auditing Patricia ChoiceTree execution wrapper, independent brute-force
// recursive Choice-IR grammar enumerator, and single-point fault-injection unit
// tests for internal/choicetree.

type ctFailReporter interface {
	Helper()
	Fatalf(format string, args ...any)
}

type ctAuditAbort struct{}

type capturingCTReporter struct {
	failed bool
	msg    string
}

func (r *capturingCTReporter) Helper() {}

func (r *capturingCTReporter) Fatalf(format string, args ...any) {
	r.failed = true
	r.msg = fmt.Sprintf(format, args...)
	panic(ctAuditAbort{})
}

func runCTAuditCapture(fn func(r ctFailReporter)) (failed bool, msg string) {
	var rep capturingCTReporter
	defer func() {
		if rec := recover(); rec != nil {
			if _, ok := rec.(ctAuditAbort); !ok {
				panic(rec)
			}
		}
		failed = rep.failed
		msg = rep.msg
	}()
	fn(&rep)
	return false, ""
}

// --- Shared HintSource Test Double ---

type floatHintCall struct {
	bits             uint8
	flags            ir.FloatFlags
	minRank, maxRank uint64
}

type bytesHintCall struct {
	minBytes, maxBytes int
	alphaLen           uint64
	alphaTarget        byte
}

type runesHintCall struct {
	minRunes, maxRunes int
	alphaMode          ir.RuneAlphabetMode
	alphaLen           uint64
}

type stubHintSource struct {
	bools   []bool
	choices []uint64
	ints    []int64
	uints   []uint64
	floats  []uint64
	bytesV  [][]byte
	runesV  []string

	calls      int
	choiceArgs [][]uint32
	intArgs    [][2]int64
	uintArgs   [][2]uint64
	floatArgs  []floatHintCall
	bytesArgs  []bytesHintCall
	runesArgs  []runesHintCall
}

func (s *stubHintSource) HintBool() (bool, bool) {
	s.calls++
	if len(s.bools) == 0 {
		return false, false
	}
	v := s.bools[0]
	s.bools = s.bools[1:]
	return v, true
}

func (s *stubHintSource) HintChoice(weights []uint32) (uint64, bool) {
	s.calls++
	s.choiceArgs = append(s.choiceArgs, slices.Clone(weights))
	if len(s.choices) == 0 {
		return 0, false
	}
	v := s.choices[0]
	s.choices = s.choices[1:]
	return v, true
}

func (s *stubHintSource) HintInt(minV, maxV int64) (int64, bool) {
	s.calls++
	s.intArgs = append(s.intArgs, [2]int64{minV, maxV})
	if len(s.ints) == 0 {
		return 0, false
	}
	v := s.ints[0]
	s.ints = s.ints[1:]
	return v, true
}

func (s *stubHintSource) HintUint(minV, maxV uint64) (uint64, bool) {
	s.calls++
	s.uintArgs = append(s.uintArgs, [2]uint64{minV, maxV})
	if len(s.uints) == 0 {
		return 0, false
	}
	v := s.uints[0]
	s.uints = s.uints[1:]
	return v, true
}

func (s *stubHintSource) HintFloatRank(bits uint8, flags ir.FloatFlags, minRank, maxRank uint64) (uint64, bool) {
	s.calls++
	s.floatArgs = append(s.floatArgs, floatHintCall{bits: bits, flags: flags, minRank: minRank, maxRank: maxRank})
	if len(s.floats) == 0 {
		return 0, false
	}
	v := s.floats[0]
	s.floats = s.floats[1:]
	return v, true
}

func (s *stubHintSource) HintBytes(minBytes, maxBytes int, alpha ir.ByteAlphabet) ([]byte, bool) {
	s.calls++
	s.bytesArgs = append(s.bytesArgs, bytesHintCall{minBytes: minBytes, maxBytes: maxBytes, alphaLen: alpha.Len(), alphaTarget: alpha.Target()})
	if len(s.bytesV) == 0 {
		return nil, false
	}
	v := s.bytesV[0]
	s.bytesV = s.bytesV[1:]
	return v, true
}

func (s *stubHintSource) HintRunes(minRunes, maxRunes int, alpha ir.RuneAlphabet) (string, bool) {
	s.calls++
	s.runesArgs = append(s.runesArgs, runesHintCall{minRunes: minRunes, maxRunes: maxRunes, alphaMode: alpha.Mode, alphaLen: alpha.Len()})
	if len(s.runesV) == 0 {
		return "", false
	}
	v := s.runesV[0]
	s.runesV = s.runesV[1:]
	return v, true
}

// --- Self-Auditing ChoiceTree & WalkCursor Wrappers ---

type choiceTreeHooks struct {
	startTrial    func(rng *rand.Rand, trialIdx, boundCap int, mustExh bool) *WalkCursor
	exhausted     func() bool
	internalNodes func() int
	digestKeys    func() int

	mark         func(w *WalkCursor) Mark
	rewind       func(w *WalkCursor, m Mark) bool
	rewindReject func(w *WalkCursor, m Mark) bool
	abort        func(w *WalkCursor)
	commit       func(w *WalkCursor)

	chooseBool      func(w *WalkCursor, p float64) (bool, error)
	chooseChoice    func(w *WalkCursor, baseWeights []uint32, swarmEnabled []bool, recDepth, maxRecDepth int) (uint64, error)
	chooseU64       func(w *WalkCursor, domLo, domHi uint64, sampleFn func(*rand.Rand) uint64, boundaries []uint64) (uint64, error)
	chooseInt       func(w *WalkCursor, minV, maxV, target int64, dist NumDist) (int64, error)
	chooseUint      func(w *WalkCursor, minV, maxV, target uint64, dist NumDist) (uint64, error)
	chooseFloatRank func(w *WalkCursor, bits uint8, flags ir.FloatFlags, minRank, maxRank uint64, dist NumDist) (uint64, error)
	chooseLen       func(w *WalkCursor, minLen, maxLen int, dist LenDist) (int, error)
	chooseBytes     func(w *WalkCursor, minBytes, maxBytes int, dist LenDist, alpha ir.ByteAlphabet) ([]byte, error)
	chooseRunes     func(w *WalkCursor, minRunes, maxRunes int, dist LenDist, alpha ir.RuneAlphabet) (string, error)
	chooseRune      func(w *WalkCursor, alpha ir.RuneAlphabet) (rune, error)

	checkRawPathLen bool
}

func prodChoiceTreeHooks(raw *Tree) choiceTreeHooks {
	return choiceTreeHooks{
		startTrial:    raw.StartTrial,
		exhausted:     raw.Exhausted,
		internalNodes: raw.InternalNodes,
		digestKeys:    raw.DigestKeys,
		mark:          func(w *WalkCursor) Mark { return w.Mark() },
		rewind:        func(w *WalkCursor, m Mark) bool { return w.Rewind(m) },
		rewindReject:  func(w *WalkCursor, m Mark) bool { return w.RewindReject(m) },
		abort:         func(w *WalkCursor) { w.Abort() },
		commit:        func(w *WalkCursor) { w.Commit() },
		chooseBool:    func(w *WalkCursor, p float64) (bool, error) { return w.ChooseBool(p) },
		chooseChoice: func(w *WalkCursor, bw []uint32, sw []bool, rd, md int) (uint64, error) {
			return w.ChooseChoice(bw, sw, rd, md)
		},
		chooseU64: func(w *WalkCursor, lo, hi uint64, sf func(*rand.Rand) uint64, b []uint64) (uint64, error) {
			return w.ChooseU64(lo, hi, sf, b)
		},
		chooseInt: func(w *WalkCursor, lo, hi, tgt int64, d NumDist) (int64, error) { return w.ChooseInt(lo, hi, tgt, d) },
		chooseUint: func(w *WalkCursor, lo, hi, tgt uint64, d NumDist) (uint64, error) {
			return w.ChooseUint(lo, hi, tgt, d)
		},
		chooseFloatRank: func(w *WalkCursor, bits uint8, fl ir.FloatFlags, lo, hi uint64, d NumDist) (uint64, error) {
			return w.ChooseFloatRank(bits, fl, lo, hi, d)
		},
		chooseLen: func(w *WalkCursor, lo, hi int, d LenDist) (int, error) { return w.ChooseLen(lo, hi, d) },
		chooseBytes: func(w *WalkCursor, lo, hi int, d LenDist, a ir.ByteAlphabet) ([]byte, error) {
			return w.ChooseBytes(lo, hi, d, a)
		},
		chooseRunes: func(w *WalkCursor, lo, hi int, d LenDist, a ir.RuneAlphabet) (string, error) {
			return w.ChooseRunes(lo, hi, d, a)
		},
		chooseRune:      func(w *WalkCursor, a ir.RuneAlphabet) (rune, error) { return w.ChooseRune(a) },
		checkRawPathLen: true,
	}
}

type choicePrefixObs struct {
	depth    int
	posArms  []uint64
	visited  map[uint64]bool
	masked   map[uint64]bool
	diverged bool
}

type pendingChoiceStep struct {
	depth     int
	prefixKey string
	posArms   []uint64
	chosen    uint64
	maskedSet []uint64
}

type checkedMark struct {
	raw        Mark
	stepLen    int
	choicesLen int
}

type checkedTree struct {
	r             ctFailReporter
	raw           *Tree
	hooks         choiceTreeHooks
	wasExhausted  bool
	distinctPaths map[string]bool
	choiceNodes   map[string]*choicePrefixObs
	activeCursor  *checkedCursor
}

func newCheckedTree(t *testing.T) *checkedTree {
	t.Helper()
	return newCheckedTreeWithReporter(t)
}

func newCheckedTreeWithReporter(r ctFailReporter) *checkedTree {
	raw := NewTree()
	return newCheckedTreeWithHooks(r, raw, prodChoiceTreeHooks(raw))
}

func newCheckedTreeWithHooks(r ctFailReporter, raw *Tree, hooks choiceTreeHooks) *checkedTree {
	ct := &checkedTree{
		r:             r,
		raw:           raw,
		hooks:         hooks,
		distinctPaths: make(map[string]bool),
		choiceNodes:   make(map[string]*choicePrefixObs),
	}
	ct.auditTreeState("init")
	return ct
}

func (ct *checkedTree) Exhausted() bool {
	ct.r.Helper()
	return ct.auditExhausted("Exhausted")
}

func (ct *checkedTree) InternalNodes() int {
	ct.r.Helper()
	ct.auditTreeState("InternalNodes")
	return ct.hooks.internalNodes()
}

func (ct *checkedTree) DigestKeys() int {
	ct.r.Helper()
	ct.auditTreeState("DigestKeys")
	return ct.hooks.digestKeys()
}

func (ct *checkedTree) StartTrial(rng *rand.Rand, trialIdx, boundCap int, mustExh bool) *checkedCursor {
	ct.r.Helper()
	ct.auditTreeState("StartTrial:pre")
	rawW := ct.hooks.startTrial(rng, trialIdx, boundCap, mustExh)
	ct.auditTreeState("StartTrial:post")
	cc := &checkedCursor{
		ct:      ct,
		raw:     rawW,
		mustExh: mustExh,
	}
	ct.activeCursor = cc
	return cc
}

func (ct *checkedTree) auditExhausted(where string) bool {
	ct.r.Helper()
	exh := ct.hooks.exhausted()
	if ct.wasExhausted && !exh {
		ct.r.Fatalf("%s: non-monotonic exhaustion regression (true -> false)", where)
	}
	if exh {
		ct.wasExhausted = true
		// Verify no committed multi-arm Choice node (including Swarm-masked arms) has any
		// unvisited positive-weight arm when Exhausted() reports true.
		for pref, obs := range ct.choiceNodes {
			if obs.diverged {
				continue
			}
			for _, arm := range obs.posArms {
				if !obs.visited[arm] {
					ct.r.Fatalf("%s: premature exhaustion at prefix %q: positive-weight arm %d (swarmMasked=%v) was never visited",
						where, pref, arm, obs.masked[arm])
				}
			}
		}
	}
	return exh
}

func (ct *checkedTree) auditTreeState(where string) {
	ct.r.Helper()
	_ = ct.auditExhausted(where)
	gotInternal := ct.hooks.internalNodes()
	if gotInternal < 0 {
		ct.r.Fatalf("%s: negative InternalNodes()=%d", where, gotInternal)
	}
	maxInternal := max(0, len(ct.distinctPaths)-1)
	if gotInternal > maxInternal {
		ct.r.Fatalf("%s: InternalNodes()=%d exceeds Patricia bound max(0, N-1)=%d for N=%d distinct recorded paths",
			where, gotInternal, maxInternal, len(ct.distinctPaths))
	}
}

func (ct *checkedTree) recordCommittedPath(steps []string, pending []pendingChoiceStep, where string) {
	ct.r.Helper()
	ct.distinctPaths[strings.Join(steps, "|")] = true
	for _, pc := range pending {
		obs, exists := ct.choiceNodes[pc.prefixKey]
		if !exists {
			obs = &choicePrefixObs{
				depth:   pc.depth,
				posArms: slices.Clone(pc.posArms),
				visited: make(map[uint64]bool, len(pc.posArms)),
				masked:  make(map[uint64]bool),
			}
			ct.choiceNodes[pc.prefixKey] = obs
		} else if !slices.Equal(obs.posArms, pc.posArms) {
			obs.diverged = true
		}
		obs.visited[pc.chosen] = true
		for _, m := range pc.maskedSet {
			obs.masked[m] = true
		}
	}
	for prefKey, obs := range ct.choiceNodes {
		if obs.diverged || len(steps) < obs.depth {
			continue
		}
		if strings.Join(steps[:obs.depth], "|") != prefKey {
			continue
		}
		if len(steps) == obs.depth || !strings.HasPrefix(steps[obs.depth], "C(") {
			obs.diverged = true
		}
	}
	ct.auditTreeState(where)
}

type checkedCursor struct {
	ct             *checkedTree
	raw            *WalkCursor
	mustExh        bool
	aborted        bool
	abortSnap      trieStateSnap
	steps          []string
	pendingChoices []pendingChoiceStep
}

func (w *checkedCursor) assertActiveCursor(where string) {
	w.ct.r.Helper()
	if w.ct.activeCursor != w {
		w.ct.r.Fatalf("%s: operation on stale WalkCursor superseded by a newer StartTrial", where)
	}
}

func (w *checkedCursor) SetHint(h HintSource) {
	w.ct.r.Helper()
	w.assertActiveCursor("SetHint")
	w.raw.SetHint(h)
}

func (w *checkedCursor) SetHintEnabled(enabled bool) {
	w.ct.r.Helper()
	w.assertActiveCursor("SetHintEnabled")
	w.raw.SetHintEnabled(enabled)
}

func (w *checkedCursor) hasActiveHint() bool {
	return w.raw.hasActiveHint()
}

func (w *checkedCursor) advance(step prefixStep) {
	w.ct.r.Helper()
	w.assertActiveCursor("advance")
	w.raw.advance(step)
	w.steps = append(w.steps, fmt.Sprintf("Raw(%v:%d)", step.isValue, step.key))
	w.assertStepAlignment("advance")
}

func (w *checkedCursor) assertStepAlignment(where string) {
	w.ct.r.Helper()
	if w.ct.hooks.checkRawPathLen && w.raw != nil && len(w.steps) != len(w.raw.path) {
		w.ct.r.Fatalf("%s: recorded step count %d != WalkCursor.path length %d", where, len(w.steps), len(w.raw.path))
	}
}

func (w *checkedCursor) Mark() checkedMark {
	w.ct.r.Helper()
	w.assertActiveCursor("Mark")
	w.ct.auditTreeState("Mark")
	return checkedMark{
		raw:        w.ct.hooks.mark(w.raw),
		stepLen:    len(w.steps),
		choicesLen: len(w.pendingChoices),
	}
}

func (w *checkedCursor) validateMarkBounds(where string, m checkedMark) {
	w.ct.r.Helper()
	if m.stepLen > len(w.steps) || m.choicesLen > len(w.pendingChoices) {
		w.ct.r.Fatalf("%s mark (%d,%d) exceeds current cursor lengths (%d,%d)",
			where, m.stepLen, m.choicesLen, len(w.steps), len(w.pendingChoices))
	}
}

func (w *checkedCursor) verifyLocalExhausted(where string, localExh, rootExh bool) {
	w.ct.r.Helper()
	if len(w.steps) == 0 && localExh != rootExh {
		w.ct.r.Fatalf("%s at root reported localExhausted=%v while Exhausted()=%v",
			where, localExh, rootExh)
	}
	if !localExh {
		return
	}
	pref := strings.Join(w.steps, "|")
	hasCommitted := false
	for p := range w.ct.distinctPaths {
		if pref == "" || p == pref || strings.HasPrefix(p, pref+"|") {
			hasCommitted = true
			break
		}
	}
	if !hasCommitted {
		w.ct.r.Fatalf("%s at prefix %q reported localExhausted=true with zero committed paths in subtree",
			where, pref)
	}
	for childPref, obs := range w.ct.choiceNodes {
		if obs.diverged {
			continue
		}
		inSubtree := pref == "" || childPref == pref || strings.HasPrefix(childPref, pref+"|")
		if !inSubtree {
			continue
		}
		for _, arm := range obs.posArms {
			if !obs.visited[arm] {
				w.ct.r.Fatalf("%s at prefix %q reported localExhausted=true while descendant %q positive-weight arm %d (swarmMasked=%v) remains unvisited",
					where, pref, childPref, arm, obs.masked[arm])
			}
		}
	}
}

func mixTrieU64(h, x uint64) uint64 {
	h ^= x
	h *= 1099511628211
	return h ^ (h >> 32)
}

func mixTrieBool(h uint64, b bool) uint64 {
	if b {
		return mixTrieU64(h, 1)
	}
	return mixTrieU64(h, 0)
}

func rawTrieDigest(t *Tree) uint64 {
	if t == nil {
		return 0
	}
	h := mixTrieU64(14695981039346656037, uint64(t.root))
	h = mixTrieU64(h, uint64(len(t.nodes)))
	h = mixTrieU64(h, uint64(len(t.prefixSlab)))
	h = mixTrieU64(h, uint64(len(t.zeroSlab)))
	for _, s := range t.prefixSlab {
		h = mixTrieU64(h, uint64(s.key))
		h = mixTrieU64(h, s.domLo)
		h = mixTrieU64(h, s.domHi)
		h = mixTrieU64(h, uint64(s.zeroOff))
		h = mixTrieU64(h, uint64(s.zeroLen))
		h = mixTrieBool(h, s.finite)
		h = mixTrieBool(h, s.isValue)
	}
	for _, z := range t.zeroSlab {
		h = mixTrieU64(h, z)
	}
	for i := range t.nodes {
		nd := &t.nodes[i]
		h = mixTrieBool(h, nd.isLeaf)
		h = mixTrieBool(h, nd.branchExh)
		h = mixTrieBool(h, nd.exhausted)
		h = mixTrieBool(h, nd.finite)
		h = mixTrieBool(h, nd.isValue)
		h = mixTrieBool(h, nd.hasExhausted)
		h = mixTrieU64(h, uint64(nd.prefixOff))
		h = mixTrieU64(h, uint64(nd.prefixLen))
		h = mixTrieU64(h, nd.domLo)
		h = mixTrieU64(h, nd.domHi)
		for _, e := range nd.smallEdges {
			h = mixTrieU64(h, uint64(e.key))
			h = mixTrieU64(h, uint64(e.child))
		}
		var bigMix uint64
		for k, ch := range nd.bigEdges {
			bigMix ^= mixTrieU64(uint64(k)+0x9e3779b97f4a7c15, uint64(ch))
		}
		h = mixTrieU64(h, uint64(len(nd.bigEdges)))
		h = mixTrieU64(h, bigMix)
		for _, blk := range nd.exhaustedInts.blocks {
			for _, iv := range blk.spans {
				h = mixTrieU64(h, iv.Lo)
				h = mixTrieU64(h, iv.Hi)
			}
		}
	}
	return h
}

type trieStateSnap struct {
	exhausted     bool
	internalNodes int
	digestKeys    int
	rawDigest     uint64
}

func (ct *checkedTree) snapshotTrie(where string) trieStateSnap {
	ct.r.Helper()
	return trieStateSnap{
		exhausted:     ct.auditExhausted(where),
		internalNodes: ct.hooks.internalNodes(),
		digestKeys:    ct.hooks.digestKeys(),
		rawDigest:     rawTrieDigest(ct.raw),
	}
}

func (w *checkedCursor) Rewind(m checkedMark) bool {
	w.ct.r.Helper()
	w.assertActiveCursor("Rewind")
	w.validateMarkBounds("Rewind", m)
	snapBefore := w.ct.snapshotTrie("Rewind:pre")
	localExh := w.ct.hooks.rewind(w.raw, m.raw)
	w.steps = w.steps[:m.stepLen]
	w.pendingChoices = w.pendingChoices[:m.choicesLen]
	w.assertStepAlignment("Rewind")
	snapAfter := w.ct.snapshotTrie("Rewind:post")
	if snapAfter != snapBefore {
		w.ct.r.Fatalf("Rewind mutated trie state: %+v -> %+v", snapBefore, snapAfter)
	}
	w.verifyLocalExhausted("Rewind", localExh, snapAfter.exhausted)
	return localExh
}

func (w *checkedCursor) RewindReject(m checkedMark) bool {
	w.ct.r.Helper()
	w.assertActiveCursor("RewindReject")
	w.validateMarkBounds("RewindReject", m)
	rejectedSteps := slices.Clone(w.steps)
	rejectedChoices := slices.Clone(w.pendingChoices)
	localExh := w.ct.hooks.rewindReject(w.raw, m.raw)
	w.steps = w.steps[:m.stepLen]
	w.pendingChoices = w.pendingChoices[:m.choicesLen]
	w.assertStepAlignment("RewindReject")
	w.ct.recordCommittedPath(rejectedSteps, rejectedChoices, "RewindReject")
	rootExh := w.ct.auditExhausted("RewindReject:post")
	w.verifyLocalExhausted("RewindReject", localExh, rootExh)
	return localExh
}

func (w *checkedCursor) Abort() {
	w.ct.r.Helper()
	w.assertActiveCursor("Abort")
	snapBefore := w.ct.snapshotTrie("Abort:pre")
	w.ct.hooks.abort(w.raw)
	w.aborted = true
	w.abortSnap = snapBefore
	w.steps = w.steps[:0]
	w.pendingChoices = w.pendingChoices[:0]
	w.assertStepAlignment("Abort")
	snapAfter := w.ct.snapshotTrie("Abort:post")
	if snapAfter != snapBefore {
		w.ct.r.Fatalf("Abort mutated trie state: %+v -> %+v", snapBefore, snapAfter)
	}
}

func (w *checkedCursor) Commit() {
	w.ct.r.Helper()
	w.assertActiveCursor("Commit")
	if w.aborted {
		w.ct.hooks.commit(w.raw)
		snapAfter := w.ct.snapshotTrie("Commit(after Abort)")
		if snapAfter != w.abortSnap {
			w.ct.r.Fatalf("Commit after Abort mutated trie state: %+v -> %+v", w.abortSnap, snapAfter)
		}
		return
	}
	w.ct.hooks.commit(w.raw)
	w.ct.recordCommittedPath(w.steps, w.pendingChoices, "Commit")
}

func (w *checkedCursor) ChooseBool(p float64) (bool, error) {
	w.ct.r.Helper()
	w.assertActiveCursor("ChooseBool")
	v, err := w.ct.hooks.chooseBool(w.raw, p)
	w.ct.auditTreeState("ChooseBool")
	if err != nil {
		w.assertStepAlignment("ChooseBool(err)")
		return v, err
	}
	if p <= 0 && v {
		w.ct.r.Fatalf("ChooseBool(%v) = true, want deterministic false", p)
	}
	if p >= 1 && !v {
		w.ct.r.Fatalf("ChooseBool(%v) = false, want deterministic true", p)
	}
	if !(p <= 0 || p >= 1) {
		w.steps = append(w.steps, fmt.Sprintf("B(%v)", v))
	}
	w.assertStepAlignment("ChooseBool")
	return v, nil
}

func (w *checkedCursor) ChooseChoice(baseWeights []uint32, swarmEnabled []bool, recDepth, maxRecDepth int) (uint64, error) {
	w.ct.r.Helper()
	w.assertActiveCursor("ChooseChoice")
	effMax := DefaultMaxRecDepth
	if maxRecDepth > 0 {
		effMax = min(maxRecDepth, MaxRecDepth)
	}
	var posArms []uint64
	for i, wt := range baseWeights {
		if wt > 0 {
			posArms = append(posArms, uint64(i))
		}
	}
	depthBefore := len(w.steps)
	prefBefore := strings.Join(w.steps, "|")
	arm, err := w.ct.hooks.chooseChoice(w.raw, baseWeights, swarmEnabled, recDepth, maxRecDepth)
	w.ct.auditTreeState("ChooseChoice")
	if err != nil {
		w.assertStepAlignment("ChooseChoice(err)")
		if err != ErrDomainExhausted {
			w.ct.r.Fatalf("ChooseChoice(%v) returned unexpected error %v", baseWeights, err)
		}
		if len(posArms) == 1 || (len(posArms) >= 1 && recDepth >= effMax) {
			w.ct.r.Fatalf("ChooseChoice(%v, recDepth=%d, maxRecDepth=%d) returned ErrDomainExhausted on deterministic 0-choice draw",
				baseWeights, recDepth, maxRecDepth)
		}
		if len(posArms) >= 2 && recDepth < effMax {
			obs, ok := w.ct.choiceNodes[prefBefore]
			if !ok {
				w.ct.r.Fatalf("ChooseChoice at unvisited prefix %q returned ErrDomainExhausted with positive-weight arms %v",
					prefBefore, posArms)
			}
			if !obs.diverged {
				for _, pa := range obs.posArms {
					if !obs.visited[pa] {
						w.ct.r.Fatalf("ChooseChoice at prefix %q returned ErrDomainExhausted while positive-weight arm %d (swarmMasked=%v) was never visited",
							prefBefore, pa, obs.masked[pa])
					}
				}
			}
		}
		return arm, err
	}
	if len(posArms) == 0 {
		w.ct.r.Fatalf("ChooseChoice(%v) succeeded with arm %d on all-zero weights", baseWeights, arm)
	}
	if arm >= uint64(len(baseWeights)) {
		w.ct.r.Fatalf("ChooseChoice(%v) returned out-of-range arm %d (len=%d)", baseWeights, arm, len(baseWeights))
	}
	if baseWeights[arm] == 0 {
		w.ct.r.Fatalf("ChooseChoice(%v) selected zero-weight arm %d", baseWeights, arm)
	}
	if len(posArms) == 1 || recDepth >= effMax {
		if arm != posArms[0] {
			w.ct.r.Fatalf("ChooseChoice(%v, recDepth=%d, maxRecDepth=%d) selected arm %d, want deterministic firstPos=%d",
				baseWeights, recDepth, maxRecDepth, arm, posArms[0])
		}
	} else {
		var masked []uint64
		if !w.mustExh && len(swarmEnabled) == len(baseWeights) {
			for _, pa := range posArms {
				allowed := swarmEnabled[pa] || (recDepth >= 1 && pa == posArms[0])
				if !allowed {
					masked = append(masked, pa)
				}
			}
		}
		w.pendingChoices = append(w.pendingChoices, pendingChoiceStep{
			depth:     depthBefore,
			prefixKey: prefBefore,
			posArms:   posArms,
			chosen:    arm,
			maskedSet: masked,
		})
		w.steps = append(w.steps, fmt.Sprintf("C(%d)", arm))
	}
	w.assertStepAlignment("ChooseChoice")
	return arm, nil
}

func (w *checkedCursor) ChooseU64(domLo, domHi uint64, sampleFn func(*rand.Rand) uint64, boundaries []uint64) (uint64, error) {
	w.ct.r.Helper()
	w.assertActiveCursor("ChooseU64")
	v, err := w.ct.hooks.chooseU64(w.raw, domLo, domHi, sampleFn, boundaries)
	w.ct.auditTreeState("ChooseU64")
	if err != nil {
		w.assertStepAlignment("ChooseU64(err)")
		return v, err
	}
	if domHi < domLo || v < domLo || v > domHi {
		w.ct.r.Fatalf("ChooseU64([%d,%d]) returned out-of-domain value %d", domLo, domHi, v)
	}
	if w.mustExh && domLo < domHi {
		if _, finite := ir.UintCard(domLo, domHi); !finite {
			w.ct.r.Fatalf("ChooseU64([%d,%d]) succeeded under MustExhaust despite uint64 Card() overflow", domLo, domHi)
		}
	}
	if domLo < domHi {
		w.steps = append(w.steps, fmt.Sprintf("U64(%d)", v))
	}
	w.assertStepAlignment("ChooseU64")
	return v, nil
}

func (w *checkedCursor) ChooseInt(minV, maxV, target int64, dist NumDist) (int64, error) {
	w.ct.r.Helper()
	w.assertActiveCursor("ChooseInt")
	v, err := w.ct.hooks.chooseInt(w.raw, minV, maxV, target, dist)
	w.ct.auditTreeState("ChooseInt")
	if err != nil {
		w.assertStepAlignment("ChooseInt(err)")
		return v, err
	}
	if maxV < minV || v < minV || v > maxV {
		w.ct.r.Fatalf("ChooseInt([%d,%d]) returned out-of-domain value %d", minV, maxV, v)
	}
	if w.mustExh && minV < maxV {
		if _, finite := ir.IntCard(minV, maxV); !finite {
			w.ct.r.Fatalf("ChooseInt([%d,%d]) succeeded under MustExhaust despite uint64 Card() overflow", minV, maxV)
		}
	}
	if minV < maxV {
		w.steps = append(w.steps, fmt.Sprintf("I(%d)", v))
	}
	w.assertStepAlignment("ChooseInt")
	return v, nil
}

func (w *checkedCursor) ChooseUint(minV, maxV, target uint64, dist NumDist) (uint64, error) {
	w.ct.r.Helper()
	w.assertActiveCursor("ChooseUint")
	v, err := w.ct.hooks.chooseUint(w.raw, minV, maxV, target, dist)
	w.ct.auditTreeState("ChooseUint")
	if err != nil {
		w.assertStepAlignment("ChooseUint(err)")
		return v, err
	}
	if maxV < minV || v < minV || v > maxV {
		w.ct.r.Fatalf("ChooseUint([%d,%d]) returned out-of-domain value %d", minV, maxV, v)
	}
	if w.mustExh && minV < maxV {
		if _, finite := ir.UintCard(minV, maxV); !finite {
			w.ct.r.Fatalf("ChooseUint([%d,%d]) succeeded under MustExhaust despite uint64 Card() overflow", minV, maxV)
		}
	}
	if minV < maxV {
		w.steps = append(w.steps, fmt.Sprintf("U(%d)", v))
	}
	w.assertStepAlignment("ChooseUint")
	return v, nil
}

func (w *checkedCursor) ChooseFloatRank(bits uint8, flags ir.FloatFlags, minRank, maxRank uint64, dist NumDist) (uint64, error) {
	w.ct.r.Helper()
	w.assertActiveCursor("ChooseFloatRank")
	v, err := w.ct.hooks.chooseFloatRank(w.raw, bits, flags, minRank, maxRank, dist)
	w.ct.auditTreeState("ChooseFloatRank")
	if err != nil {
		w.assertStepAlignment("ChooseFloatRank(err)")
		return v, err
	}
	spaceMax, ok := ir.FloatMaxRank(bits, flags)
	if !ok || maxRank < minRank || maxRank > spaceMax || v < minRank || v > maxRank {
		w.ct.r.Fatalf("ChooseFloatRank(bits=%d, flags=%d, [%d,%d]) returned illegal rank %d (spaceMax=%d ok=%v)",
			bits, flags, minRank, maxRank, v, spaceMax, ok)
	}
	if w.mustExh && minRank < maxRank {
		w.ct.r.Fatalf("ChooseFloatRank([%d,%d]) succeeded on non-singleton domain under MustExhaust", minRank, maxRank)
	}
	if minRank < maxRank {
		w.steps = append(w.steps, fmt.Sprintf("F(%d)", v))
	}
	w.assertStepAlignment("ChooseFloatRank")
	return v, nil
}

func (w *checkedCursor) ChooseLen(minLen, maxLen int, dist LenDist) (int, error) {
	w.ct.r.Helper()
	w.assertActiveCursor("ChooseLen")
	v, err := w.ct.hooks.chooseLen(w.raw, minLen, maxLen, dist)
	w.ct.auditTreeState("ChooseLen")
	if err != nil {
		w.assertStepAlignment("ChooseLen(err)")
		return v, err
	}
	if minLen < 0 || maxLen < minLen || v < minLen || v > maxLen {
		w.ct.r.Fatalf("ChooseLen([%d,%d]) returned out-of-domain length %d", minLen, maxLen, v)
	}
	if minLen < maxLen {
		w.steps = append(w.steps, fmt.Sprintf("L(%d)", v))
	}
	w.assertStepAlignment("ChooseLen")
	return v, nil
}

func (w *checkedCursor) ChooseBytes(minBytes, maxBytes int, dist LenDist, alpha ir.ByteAlphabet) ([]byte, error) {
	w.ct.r.Helper()
	w.assertActiveCursor("ChooseBytes")
	b, err := w.ct.hooks.chooseBytes(w.raw, minBytes, maxBytes, dist, alpha)
	w.ct.auditTreeState("ChooseBytes")
	if err != nil {
		w.assertStepAlignment("ChooseBytes(err)")
		return b, err
	}
	if b == nil || minBytes < 0 || maxBytes < minBytes || len(b) < minBytes || len(b) > maxBytes {
		w.ct.r.Fatalf("ChooseBytes([%d,%d]) returned invalid slice (nil=%v len=%d)", minBytes, maxBytes, b == nil, len(b))
	}
	for i, c := range b {
		if !alpha.Contains(c) {
			w.ct.r.Fatalf("ChooseBytes([%d,%d]) byte[%d]=0x%02x outside alphabet", minBytes, maxBytes, i, c)
		}
	}
	if w.mustExh {
		if _, ok := alpha.Card(minBytes, maxBytes); !ok {
			w.ct.r.Fatalf("ChooseBytes([%d,%d]) succeeded under MustExhaust despite Card() overflow", minBytes, maxBytes)
		}
	}
	if minBytes < maxBytes {
		w.steps = append(w.steps, fmt.Sprintf("BL(%d)", len(b)))
	}
	if len(b) > 0 && alpha.Len() > 1 {
		w.steps = append(w.steps, fmt.Sprintf("B(%x)", b))
	}
	w.assertStepAlignment("ChooseBytes")
	return b, nil
}

func (w *checkedCursor) ChooseRunes(minRunes, maxRunes int, dist LenDist, alpha ir.RuneAlphabet) (string, error) {
	w.ct.r.Helper()
	w.assertActiveCursor("ChooseRunes")
	s, err := w.ct.hooks.chooseRunes(w.raw, minRunes, maxRunes, dist, alpha)
	w.ct.auditTreeState("ChooseRunes")
	if err != nil {
		w.assertStepAlignment("ChooseRunes(err)")
		return s, err
	}
	if !utf8.ValidString(s) {
		w.ct.r.Fatalf("ChooseRunes([%d,%d]) returned invalid UTF-8 string %x", minRunes, maxRunes, s)
	}
	rc := utf8.RuneCountInString(s)
	if minRunes < 0 || maxRunes < minRunes || rc < minRunes || rc > maxRunes {
		w.ct.r.Fatalf("ChooseRunes([%d,%d]) returned out-of-domain rune count %d", minRunes, maxRunes, rc)
	}
	for _, rv := range s {
		if !alpha.Contains(rv) {
			w.ct.r.Fatalf("ChooseRunes([%d,%d]) rune %U outside alphabet", minRunes, maxRunes, rv)
		}
	}
	if w.mustExh {
		if _, ok := alpha.Card(minRunes, maxRunes); !ok {
			w.ct.r.Fatalf("ChooseRunes([%d,%d]) succeeded under MustExhaust despite Card() overflow", minRunes, maxRunes)
		}
	}
	if minRunes < maxRunes {
		w.steps = append(w.steps, fmt.Sprintf("RL(%d)", rc))
	}
	if rc > 0 && alpha.Len() > 1 {
		w.steps = append(w.steps, fmt.Sprintf("R(%q)", s))
	}
	w.assertStepAlignment("ChooseRunes")
	return s, nil
}

func (w *checkedCursor) ChooseRune(alpha ir.RuneAlphabet) (rune, error) {
	w.ct.r.Helper()
	w.assertActiveCursor("ChooseRune")
	rv, err := w.ct.hooks.chooseRune(w.raw, alpha)
	w.ct.auditTreeState("ChooseRune")
	if err != nil {
		w.assertStepAlignment("ChooseRune(err)")
		return rv, err
	}
	if !utf8.ValidRune(rv) || !alpha.Contains(rv) {
		w.ct.r.Fatalf("ChooseRune returned illegal rune %U outside alphabet", rv)
	}
	if alpha.Len() > 1 {
		w.steps = append(w.steps, fmt.Sprintf("Rn(%U)", rv))
	}
	w.assertStepAlignment("ChooseRune")
	return rv, nil
}

// --- Independent Brute-Force Recursive Choice-IR Grammar Enumerator ---

type genGrammarKind uint8

const (
	ggBool genGrammarKind = iota
	ggInt
	ggUint
	ggFloatSing
	ggBytes
	ggRunes
	ggRune
	ggChoice
	ggFilter
	ggDepSeq
)

type genGrammarNode struct {
	kind genGrammarKind

	boolP               float64
	intLo, intHi, intTg int64
	uintLo, uintHi      uint64
	floatBits           uint8
	floatFlags          ir.FloatFlags
	floatRank           uint64
	minSeq, maxSeq      int
	byteAlpha           ir.ByteAlphabet
	runeAlpha           ir.RuneAlphabet
	numDist             NumDist
	lenDist             LenDist

	weights     []uint32
	recDepth    int
	maxRecDepth int
	arms        []*genGrammarNode

	child      *genGrammarNode
	rejectMod  int
	rejectRem  int
	depA, depB *genGrammarNode
}

type BruteForceLeaf struct {
	Trace    string
	Accepted bool
}

type BruteForceTree struct {
	All      []BruteForceLeaf
	Accepted map[string]bool
	Rejected map[string]bool
}

func enumerateBruteForceTree(r ctFailReporter, g *genGrammarNode) BruteForceTree {
	r.Helper()
	leaves := enumFiniteGrammar(g)
	if len(leaves) == 0 {
		r.Fatalf("BruteForceTree enumerated 0 leaves")
	}
	acc := make(map[string]bool)
	rej := make(map[string]bool)
	for _, lf := range leaves {
		if acc[lf.Trace] || rej[lf.Trace] {
			r.Fatalf("BruteForceTree produced duplicate leaf trace %q", lf.Trace)
		}
		if lf.Accepted {
			acc[lf.Trace] = true
		} else {
			rej[lf.Trace] = true
		}
	}
	return BruteForceTree{
		All:      leaves,
		Accepted: acc,
		Rejected: rej,
	}
}

func synthDependentGrammar(rng *rand.Rand, depth int, maxBudget int) (*genGrammarNode, int) {
	bAlpha := ir.CustomByteAlphabet([]byte{'a', 'b'})
	rAlpha := ir.CustomRuneAlphabet("αβ")
	if depth <= 0 || maxBudget <= 3 {
		switch rng.IntN(7) {
		case 0:
			ps := []float64{0, 0.5, 1}
			p := ps[rng.IntN(len(ps))]
			card := 2
			if p == 0 || p == 1 {
				card = 1
			}
			return &genGrammarNode{kind: ggBool, boolP: p}, card
		case 1:
			lo := int64(rng.IntN(5)) - 2
			span := int64(rng.IntN(min(3, maxBudget)))
			hi := lo + span
			tgt := min(max(0, lo), hi)
			dist := DistBiased
			if rng.IntN(2) == 0 {
				dist = DistUniform
			}
			return &genGrammarNode{kind: ggInt, intLo: lo, intHi: hi, intTg: tgt, numDist: dist}, int(span + 1)
		case 2:
			lo := uint64(rng.IntN(4))
			span := uint64(rng.IntN(min(3, maxBudget)))
			return &genGrammarNode{kind: ggUint, uintLo: lo, uintHi: lo + span, numDist: DistBiased}, int(span + 1)
		case 3:
			rk, _ := ir.Float32ToRank(1.5, 0)
			return &genGrammarNode{kind: ggFloatSing, floatBits: 32, floatFlags: 0, floatRank: rk}, 1
		case 4:
			maxL := 1
			if maxBudget >= 7 && rng.IntN(2) == 0 {
				maxL = 2
			}
			minL := rng.IntN(maxL + 1)
			c, _ := bAlpha.Card(minL, maxL)
			return &genGrammarNode{kind: ggBytes, minSeq: minL, maxSeq: maxL, byteAlpha: bAlpha, lenDist: LenSmall}, int(c)
		case 5:
			maxL := 1
			if maxBudget >= 7 && rng.IntN(2) == 0 {
				maxL = 2
			}
			minL := rng.IntN(maxL + 1)
			c, _ := rAlpha.Card(minL, maxL)
			return &genGrammarNode{kind: ggRunes, minSeq: minL, maxSeq: maxL, runeAlpha: rAlpha, lenDist: LenBoundary}, int(c)
		default:
			return &genGrammarNode{kind: ggRune, runeAlpha: rAlpha}, int(rAlpha.Len())
		}
	}

	switch rng.IntN(3) {
	case 0:
		nArms := 2 + rng.IntN(3)
		weights := make([]uint32, nArms)
		arms := make([]*genGrammarNode, nArms)
		posCount := 0
		for i := range nArms {
			if rng.IntN(3) == 0 && i+1 < nArms {
				weights[i] = 0
				continue
			}
			weights[i] = uint32(1 + rng.IntN(4))
			posCount++
		}
		if posCount == 0 {
			weights[nArms-1] = 2
			posCount = 1
		}
		maxPool := [...]int{0, 1, 2, 3, 4, 8, 16, 32}
		maxD := maxPool[rng.IntN(len(maxPool))]
		effMax := normalizeMaxRecDepth(maxD)
		biasStart := RecursionBiasStart(effMax)
		recD := 0
		switch rng.IntN(8) {
		case 0:
			if biasStart > 1 {
				recD = 1 + rng.IntN(biasStart-1)
			}
		case 1, 2:
			if effMax > biasStart {
				recD = biasStart + rng.IntN(effMax-biasStart)
			}
		case 3:
			recD = effMax + rng.IntN(3)
		}
		firstPos := -1
		for i, w := range weights {
			if w > 0 {
				firstPos = i
				break
			}
		}
		perArm := max(2, maxBudget/posCount)
		if recD >= effMax {
			perArm = max(2, maxBudget)
		}
		totalCard := 0
		for i, w := range weights {
			if w == 0 {
				arms[i] = &genGrammarNode{kind: ggBool, boolP: 0.5}
				continue
			}
			var c int
			arms[i], c = synthDependentGrammar(rng, depth-1, perArm)
			if recD < effMax || i == firstPos {
				totalCard += c
			}
		}
		return &genGrammarNode{kind: ggChoice, weights: weights, recDepth: recD, maxRecDepth: maxD, arms: arms}, max(1, totalCard)

	case 1:
		ch, c := synthDependentGrammar(rng, depth-1, min(maxBudget, 12))
		mod := 2 + rng.IntN(3)
		rem := rng.IntN(mod)
		return &genGrammarNode{kind: ggFilter, child: ch, rejectMod: mod, rejectRem: rem}, c

	default:
		leftB := max(2, min(4, maxBudget/3))
		left, lc := synthDependentGrammar(rng, depth-1, leftB)
		rightB := max(2, maxBudget/max(1, lc))
		depA, ca := synthDependentGrammar(rng, depth-1, rightB)
		depB, cb := synthDependentGrammar(rng, depth-1, rightB)
		return &genGrammarNode{kind: ggDepSeq, child: left, depA: depA, depB: depB}, lc * max(ca, cb)
	}
}

func traceHashParity(s string) uint64 {
	var h uint64 = 14695981039346656037
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 1099511628211
	}
	return h
}

func enumFiniteGrammar(g *genGrammarNode) []BruteForceLeaf {
	switch g.kind {
	case ggBool:
		if g.boolP <= 0 {
			return []BruteForceLeaf{{Trace: "B(false)", Accepted: true}}
		}
		if g.boolP >= 1 {
			return []BruteForceLeaf{{Trace: "B(true)", Accepted: true}}
		}
		return []BruteForceLeaf{{Trace: "B(false)", Accepted: true}, {Trace: "B(true)", Accepted: true}}
	case ggInt:
		var out []BruteForceLeaf
		if g.intLo <= g.intHi {
			for v := g.intLo; ; v++ {
				out = append(out, BruteForceLeaf{Trace: fmt.Sprintf("I(%d)", v), Accepted: true})
				if v == g.intHi {
					break
				}
			}
		}
		return out
	case ggUint:
		var out []BruteForceLeaf
		if g.uintLo <= g.uintHi {
			for v := g.uintLo; ; v++ {
				out = append(out, BruteForceLeaf{Trace: fmt.Sprintf("U(%d)", v), Accepted: true})
				if v == g.uintHi {
					break
				}
			}
		}
		return out
	case ggFloatSing:
		return []BruteForceLeaf{{Trace: fmt.Sprintf("F(%d)", g.floatRank), Accepted: true}}
	case ggBytes:
		var out []BruteForceLeaf
		base := g.byteAlpha.Len()
		for l := g.minSeq; l <= g.maxSeq; l++ {
			cnt := uint64(1)
			for range l {
				cnt *= base
			}
			for r := range cnt {
				b := make([]byte, l)
				rem := r
				for pos := l - 1; pos >= 0; pos-- {
					b[pos] = g.byteAlpha.At(rem % base)
					rem /= base
				}
				out = append(out, BruteForceLeaf{Trace: fmt.Sprintf("By(%x)", b), Accepted: true})
			}
		}
		return out
	case ggRunes:
		var out []BruteForceLeaf
		base := g.runeAlpha.Len()
		for l := g.minSeq; l <= g.maxSeq; l++ {
			cnt := uint64(1)
			for range l {
				cnt *= base
			}
			for r := range cnt {
				rs := make([]rune, l)
				rem := r
				for pos := l - 1; pos >= 0; pos-- {
					rs[pos] = g.runeAlpha.At(rem % base)
					rem /= base
				}
				out = append(out, BruteForceLeaf{Trace: fmt.Sprintf("Rs(%q)", string(rs)), Accepted: true})
			}
		}
		return out
	case ggRune:
		var out []BruteForceLeaf
		for i := range g.runeAlpha.Len() {
			out = append(out, BruteForceLeaf{Trace: fmt.Sprintf("Rn(%U)", g.runeAlpha.At(i)), Accepted: true})
		}
		return out
	case ggChoice:
		var out []BruteForceLeaf
		firstPos := -1
		for i, wt := range g.weights {
			if wt > 0 {
				firstPos = i
				break
			}
		}
		effMax := normalizeMaxRecDepth(g.maxRecDepth)
		for i, wt := range g.weights {
			if wt == 0 {
				continue
			}
			if g.recDepth >= effMax && i != firstPos {
				continue
			}
			for _, cl := range enumFiniteGrammar(g.arms[i]) {
				out = append(out, BruteForceLeaf{
					Trace:    fmt.Sprintf("C(%d)->{%s}", i, cl.Trace),
					Accepted: cl.Accepted,
				})
			}
		}
		return out
	case ggFilter:
		var out []BruteForceLeaf
		for _, cl := range enumFiniteGrammar(g.child) {
			if !cl.Accepted {
				out = append(out, BruteForceLeaf{Trace: fmt.Sprintf("Fl(%s)", cl.Trace), Accepted: false})
				continue
			}
			keep := int(traceHashParity(cl.Trace)%uint64(g.rejectMod)) != g.rejectRem
			if !keep {
				out = append(out, BruteForceLeaf{Trace: fmt.Sprintf("Fl(%s)/REJ", cl.Trace), Accepted: false})
			} else {
				out = append(out, BruteForceLeaf{Trace: fmt.Sprintf("Fl(%s)/OK", cl.Trace), Accepted: true})
			}
		}
		return out
	case ggDepSeq:
		var out []BruteForceLeaf
		for _, ll := range enumFiniteGrammar(g.child) {
			if !ll.Accepted {
				out = append(out, BruteForceLeaf{Trace: fmt.Sprintf("S(%s)", ll.Trace), Accepted: false})
				continue
			}
			next := g.depA
			tag := "A"
			if (traceHashParity(ll.Trace) & 1) == 1 {
				next = g.depB
				tag = "B"
			}
			for _, rl := range enumFiniteGrammar(next) {
				out = append(out, BruteForceLeaf{
					Trace:    fmt.Sprintf("S(%s;%s:%s)", ll.Trace, tag, rl.Trace),
					Accepted: rl.Accepted,
				})
			}
		}
		return out
	default:
		panic("unknown genGrammarKind")
	}
}

type grammarExecConfig struct {
	name     string
	mustExh  bool
	retryCap int
	swarm    bool
	hints    bool
	seed     uint64
}

func randomAdversarialHint(rng *rand.Rand) *stubHintSource {
	return &stubHintSource{
		bools:   []bool{(rng.Uint64() & 1) == 1, (rng.Uint64() & 1) == 1},
		choices: []uint64{uint64(rng.IntN(6)), uint64(rng.IntN(6))},
		ints:    []int64{int64(rng.IntN(11)) - 5, int64(rng.IntN(5))},
		uints:   []uint64{uint64(rng.IntN(8)), uint64(rng.IntN(8))},
		bytesV:  [][]byte{[]byte("ab!"), []byte("")},
		runesV:  []string{"β!", "α", ""},
	}
}

func checkedExhaustGrammar(t *testing.T, g *genGrammarNode, bf BruteForceTree, cfg grammarExecConfig) {
	t.Helper()
	ct := newCheckedTree(t)
	auditExhaustGrammar(t, ct, g, bf, cfg)
}

func auditExhaustGrammar(r ctFailReporter, ct *checkedTree, g *genGrammarNode, bf BruteForceTree, cfg grammarExecConfig) {
	r.Helper()
	totalLeaves := len(bf.All)
	if totalLeaves == 0 {
		r.Fatalf("%s: BruteForceTree has 0 leaves", cfg.name)
	}
	walkRNG := rand.New(rand.NewPCG(1000+cfg.seed, 777))
	swarmRNG := rand.New(rand.NewPCG(2000+cfg.seed, 888))
	hintRNG := rand.New(rand.NewPCG(3000+cfg.seed, 999))

	gotAccepted := make(map[string]bool)
	gotRejected := make(map[string]bool)
	boundCap := max(1, totalLeaves/4)
	if cfg.mustExh {
		boundCap = 0
	}

	trials := 0
	for !ct.Exhausted() {
		if trials >= totalLeaves {
			r.Fatalf("%s: exceeded tight leaf bound %d without exhausting (accepted=%d/%d)",
				cfg.name, totalLeaves, len(gotAccepted), len(bf.Accepted))
		}
		w := ct.StartTrial(walkRNG, trials, boundCap, cfg.mustExh)
		if cfg.hints && (trials%2 == 0) {
			w.SetHint(randomAdversarialHint(hintRNG))
		}
		tr, ok, _ := evalGrammarOnCheckedCursor(r, g, w, cfg.mustExh, cfg.retryCap, cfg.swarm, swarmRNG)
		if ok {
			w.Commit()
			if gotAccepted[tr] {
				r.Fatalf("%s trial %d: duplicate accepted leaf %q", cfg.name, trials, tr)
			}
			if !bf.Accepted[tr] {
				r.Fatalf("%s trial %d: accepted leaf %q absent from BruteForceTree", cfg.name, trials, tr)
			}
			gotAccepted[tr] = true
		} else if cfg.mustExh {
			w.Commit()
			if gotRejected[tr] {
				r.Fatalf("%s (MustExhaust) trial %d: duplicate rejected leaf %q", cfg.name, trials, tr)
			}
			if !bf.Rejected[tr] {
				r.Fatalf("%s (MustExhaust) trial %d: rejected leaf %q absent from BruteForceTree", cfg.name, trials, tr)
			}
			gotRejected[tr] = true
		} else {
			w.Abort()
		}
		trials++
	}

	for wantLeaf := range bf.Accepted {
		if !gotAccepted[wantLeaf] {
			r.Fatalf("%s: missing accepted BruteForceTree leaf %q upon exhaustion (got %d/%d)",
				cfg.name, wantLeaf, len(gotAccepted), len(bf.Accepted))
		}
	}
	if cfg.mustExh {
		for wantRej := range bf.Rejected {
			if !gotRejected[wantRej] {
				r.Fatalf("%s (MustExhaust): missing rejected BruteForceTree leaf %q upon exhaustion",
					cfg.name, wantRej)
			}
		}
		if trials != totalLeaves {
			r.Fatalf("%s (MustExhaust): trials=%d, want exact totalLeaves=%d", cfg.name, trials, totalLeaves)
		}
	}
	maxInternal := max(0, totalLeaves-1)
	if ct.InternalNodes() > maxInternal {
		r.Fatalf("%s: InternalNodes()=%d exceeded Patricia bound %d (totalLeaves=%d)",
			cfg.name, ct.InternalNodes(), maxInternal, totalLeaves)
	}
}

func evalGrammarOnCheckedCursor(
	r ctFailReporter,
	g *genGrammarNode,
	w *checkedCursor,
	mustExh bool,
	retryCap int,
	useSwarm bool,
	swarmRNG *rand.Rand,
) (trace string, accepted bool, abortedByCap bool) {
	r.Helper()
	switch g.kind {
	case ggBool:
		v, err := w.ChooseBool(g.boolP)
		if err != nil {
			r.Fatalf("ChooseBool(%v): %v", g.boolP, err)
		}
		return fmt.Sprintf("B(%v)", v), true, false
	case ggInt:
		v, err := w.ChooseInt(g.intLo, g.intHi, g.intTg, g.numDist)
		if err != nil {
			r.Fatalf("ChooseInt([%d,%d]): %v", g.intLo, g.intHi, err)
		}
		return fmt.Sprintf("I(%d)", v), true, false
	case ggUint:
		v, err := w.ChooseUint(g.uintLo, g.uintHi, g.uintLo, g.numDist)
		if err != nil {
			r.Fatalf("ChooseUint([%d,%d]): %v", g.uintLo, g.uintHi, err)
		}
		return fmt.Sprintf("U(%d)", v), true, false
	case ggFloatSing:
		v, err := w.ChooseFloatRank(g.floatBits, g.floatFlags, g.floatRank, g.floatRank, DistBiased)
		if err != nil {
			r.Fatalf("ChooseFloatRank singleton: %v", err)
		}
		return fmt.Sprintf("F(%d)", v), true, false
	case ggBytes:
		v, err := w.ChooseBytes(g.minSeq, g.maxSeq, g.lenDist, g.byteAlpha)
		if err != nil {
			r.Fatalf("ChooseBytes: %v", err)
		}
		return fmt.Sprintf("By(%x)", v), true, false
	case ggRunes:
		v, err := w.ChooseRunes(g.minSeq, g.maxSeq, g.lenDist, g.runeAlpha)
		if err != nil {
			r.Fatalf("ChooseRunes: %v", err)
		}
		return fmt.Sprintf("Rs(%q)", v), true, false
	case ggRune:
		v, err := w.ChooseRune(g.runeAlpha)
		if err != nil {
			r.Fatalf("ChooseRune: %v", err)
		}
		return fmt.Sprintf("Rn(%U)", v), true, false
	case ggChoice:
		var mask []bool
		if useSwarm && !mustExh {
			mask = make([]bool, len(g.weights))
			var pos []int
			en := 0
			for i, wt := range g.weights {
				if wt > 0 {
					pos = append(pos, i)
					if (swarmRNG.Uint64() & 1) == 1 {
						mask[i] = true
						en++
					}
				}
			}
			if en == 0 && len(pos) > 0 && (swarmRNG.Uint64()&3) != 0 {
				mask[pos[swarmRNG.IntN(len(pos))]] = true
			}
		}
		arm, err := w.ChooseChoice(g.weights, mask, g.recDepth, g.maxRecDepth)
		if err != nil {
			r.Fatalf("ChooseChoice(%v): %v", g.weights, err)
		}
		ct, ok, capAb := evalGrammarOnCheckedCursor(r, g.arms[arm], w, mustExh, retryCap, useSwarm, swarmRNG)
		return fmt.Sprintf("C(%d)->{%s}", arm, ct), ok, capAb

	case ggFilter:
		if mustExh {
			ct, ok, _ := evalGrammarOnCheckedCursor(r, g.child, w, true, 1, false, swarmRNG)
			if !ok {
				return fmt.Sprintf("Fl(%s)", ct), false, false
			}
			keep := int(traceHashParity(ct)%uint64(g.rejectMod)) != g.rejectRem
			if !keep {
				return fmt.Sprintf("Fl(%s)/REJ", ct), false, false
			}
			return fmt.Sprintf("Fl(%s)/OK", ct), true, false
		}
		wasHint := w.hasActiveHint()
		for attempt := range retryCap {
			if attempt == 1 && wasHint {
				w.SetHintEnabled(false)
			}
			mark := w.Mark()
			ct, ok, capAb := evalGrammarOnCheckedCursor(r, g.child, w, false, retryCap, useSwarm, swarmRNG)
			if capAb {
				if w.Rewind(mark) {
					r.Fatalf("Rewind after inner retry-cap unwind unexpectedly reported localExhausted=true")
				}
				if attempt+1 == retryCap {
					if wasHint {
						w.SetHintEnabled(true)
					}
					return fmt.Sprintf("Fl(%s)/CAP", ct), false, true
				}
				continue
			}
			if ok && int(traceHashParity(ct)%uint64(g.rejectMod)) != g.rejectRem {
				if wasHint {
					w.SetHintEnabled(true)
				}
				return fmt.Sprintf("Fl(%s)/OK", ct), true, false
			}
			if w.RewindReject(mark) {
				if wasHint {
					w.SetHintEnabled(true)
				}
				if !ok {
					return fmt.Sprintf("Fl(%s)", ct), false, false
				}
				return fmt.Sprintf("Fl(%s)/REJ", ct), false, false
			}
			if attempt+1 == retryCap {
				if wasHint {
					w.SetHintEnabled(true)
				}
				return fmt.Sprintf("Fl(%s)/CAP", ct), false, true
			}
		}
		panic("unreachable")

	case ggDepSeq:
		lt, lok, lcap := evalGrammarOnCheckedCursor(r, g.child, w, mustExh, retryCap, useSwarm, swarmRNG)
		if !lok {
			return fmt.Sprintf("S(%s)", lt), false, lcap
		}
		next := g.depA
		tag := "A"
		if (traceHashParity(lt) & 1) == 1 {
			next = g.depB
			tag = "B"
		}
		rt, rok, rcap := evalGrammarOnCheckedCursor(r, next, w, mustExh, retryCap, useSwarm, swarmRNG)
		return fmt.Sprintf("S(%s;%s:%s)", lt, tag, rt), rok, rcap
	default:
		panic("unknown genGrammarKind")
	}
}

// --- Harness Fault-Injection Self-Tests ---

func TestChoiceTreeHarnessAuditorsDetectInjectedFaults(t *testing.T) {
	rng := rand.New(rand.NewPCG(0xc70001, 0xc70002))
	intGrammar := &genGrammarNode{
		kind:    ggInt,
		intLo:   0,
		intHi:   2,
		intTg:   0,
		numDist: DistUniform,
	}

	// Positive baseline control: unmodified production hooks pass all step, trie,
	// Swarm, rewind/abort, digest-keying, and brute-force enumeration checks cleanly.
	if failed, msg := runCTAuditCapture(func(r ctFailReporter) {
		ct := newCheckedTreeWithReporter(r)
		w0 := ct.StartTrial(rng, 0, 2, false)
		m := w0.Mark()
		_, _ = w0.ChooseBool(0.5)
		if w0.Rewind(m) {
			r.Fatalf("baseline Rewind on uncommitted tree reported localExhausted=true")
		}
		_, _ = w0.ChooseBool(0.5)
		_ = w0.RewindReject(m)
		_, _ = w0.ChooseChoice([]uint32{0, 1, 1}, []bool{false, true, false}, 0, DefaultMaxRecDepth)
		if forcedArm, ferr := w0.ChooseChoice([]uint32{0, 1, 5}, []bool{false, false, true}, 3, 3); ferr != nil || forcedArm != 1 {
			r.Fatalf("baseline forced ChooseChoice at recDepth=3, maxRecDepth=3 = (%d, %v), want (1, nil)", forcedArm, ferr)
		}
		_, _ = w0.ChooseBytes(260, 260, LenSmall, ir.FullByteAlphabet())
		w0.Commit()

		w1 := ct.StartTrial(rng, 1, 2, false)
		_, _ = w1.ChooseInt(-2, 2, 0, DistBiased)
		w1.Abort()
		w1.Commit()

		// Positive root & exact-leaf Rewind baseline controls:
		// 1. Exhausted 2-leaf Bool tree reports Rewind(rootMark) == true.
		// 2. Exact leaf path ("U(0)") committed without child steps reports Rewind(mAtU0) == true.
		ctBool := newCheckedTreeWithReporter(r)
		for i := range 2 {
			wb := ctBool.StartTrial(rng, i, 2, true)
			_, _ = wb.ChooseBool(0.5)
			wb.Commit()
		}
		wbRoot := ctBool.StartTrial(rng, 2, 0, false)
		if !wbRoot.Rewind(wbRoot.Mark()) {
			r.Fatalf("baseline Rewind at exhausted root returned false")
		}
		wbRoot.Abort()

		ctExact := newCheckedTreeWithReporter(r)
		we0 := ctExact.StartTrial(rng, 0, 10, false)
		_, _ = we0.ChooseUint(0, 1, 0, DistBiased) // commits exact "U(0)"
		we0.Commit()
		we1 := ctExact.StartTrial(rng, 1, 10, false)
		we1.SetHint(&stubHintSource{uints: []uint64{0}})
		// Step manually onto "U(0)" via advance so we sit at exact committed leaf "U(0)" and Rewind(m) == true.
		we1.raw.advance(prefixStep{key: 0, domLo: 0, domHi: 1, finite: true})
		we1.steps = append(we1.steps, "U(0)")
		if !we1.Rewind(we1.Mark()) {
			r.Fatalf("baseline Rewind at exact committed leaf \"U(0)\" returned false")
		}
		we1.Abort()

		bf := enumerateBruteForceTree(r, intGrammar)
		ctExh := newCheckedTreeWithReporter(r)
		auditExhaustGrammar(r, ctExh, intGrammar, bf, grammarExecConfig{
			name:     "baseline_AUTO",
			mustExh:  false,
			retryCap: 8,
			seed:     1,
		})

		// Verify 64-bit upper-endpoint overflow safety (MaxInt64 / MaxUint64) and recDepth >= DefaultMaxRecDepth forcing
		// in BruteForceTree against checkedTree.
		extGrammar := &genGrammarNode{
			kind:     ggChoice,
			weights:  []uint32{0, 2, 5},
			recDepth: DefaultMaxRecDepth,
			arms: []*genGrammarNode{
				{kind: ggBool, boolP: 0.5},
				{
					kind:  ggDepSeq,
					child: &genGrammarNode{kind: ggInt, intLo: 9223372036854775806, intHi: 9223372036854775807, intTg: 9223372036854775806, numDist: DistUniform},
					depA:  &genGrammarNode{kind: ggUint, uintLo: 18446744073709551614, uintHi: 18446744073709551615, numDist: DistUniform},
					depB:  &genGrammarNode{kind: ggUint, uintLo: 18446744073709551615, uintHi: 18446744073709551615, numDist: DistUniform},
				},
				{kind: ggBool, boolP: 0.5}, // skipped at recDepth >= DefaultMaxRecDepth
			},
		}
		bfExt := enumerateBruteForceTree(r, extGrammar)
		auditExhaustGrammar(r, newCheckedTreeWithReporter(r), extGrammar, bfExt, grammarExecConfig{
			name:     "baseline_extreme_depth16",
			mustExh:  true,
			retryCap: 1,
			seed:     2,
		})
	}); failed {
		t.Fatalf("positive baseline control unexpectedly failed ChoiceTree auditor: %s", msg)
	}

	mustDetect := func(name, wantSubstr string, fn func(r ctFailReporter)) {
		t.Helper()
		failed, msg := runCTAuditCapture(fn)
		if !failed || msg == "" {
			t.Fatalf("%s: expected ChoiceTree auditor to reject injected single-point fault loudly, got passed", name)
		}
		if !strings.Contains(msg, wantSubstr) {
			t.Fatalf("%s: auditor diagnostic %q did not contain expected %q", name, msg, wantSubstr)
		}
	}

	// 1. Out-of-domain scalar sample.
	mustDetect("out_of_domain_int_sample", "ChooseInt([-5,5]) returned out-of-domain value 6", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.checkRawPathLen = false
		hooks.chooseInt = func(_ *WalkCursor, _, maxV, _ int64, _ NumDist) (int64, error) {
			return maxV + 1, nil
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 0, false)
		_, _ = w.ChooseInt(-5, 5, 0, DistBiased)
	})

	// 2. Out-of-domain sequence / alphabet sample.
	mustDetect("out_of_domain_bytes_alphabet_sample", "outside alphabet", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.checkRawPathLen = false
		hooks.chooseBytes = func(_ *WalkCursor, _, _ int, _ LenDist, _ ir.ByteAlphabet) ([]byte, error) {
			return bytes.Repeat([]byte{'z'}, 2), nil
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 0, false)
		_, _ = w.ChooseBytes(1, 3, LenSmall, ir.ByteRangeAlphabet('a', 'c'))
	})

	// 3a. Statically zero-weight arm selected by ChooseChoice.
	mustDetect("zero_weight_arm_selected", "selected zero-weight arm 0", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.checkRawPathLen = false
		hooks.chooseChoice = func(_ *WalkCursor, _ []uint32, _ []bool, _, _ int) (uint64, error) {
			return 0, nil // weight[0] == 0
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 0, false)
		_, _ = w.ChooseChoice([]uint32{0, 2, 3}, nil, 0, DefaultMaxRecDepth)
	})

	// 3b. Non-firstPos arm selected at recDepth >= effMax under parameterized maxRecDepth.
	mustDetect("forced_rec_depth_non_firstpos_arm", "ChooseChoice([0 1 5], recDepth=3, maxRecDepth=3) selected arm 2, want deterministic firstPos=1", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.chooseChoice = func(_ *WalkCursor, _ []uint32, _ []bool, _, _ int) (uint64, error) {
			return 2, nil
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 0, false)
		_, _ = w.ChooseChoice([]uint32{0, 1, 5}, nil, 3, 3)
	})

	// 3c. Spurious ErrDomainExhausted on forced 0-choice draw at recDepth >= effMax under parameterized maxRecDepth.
	mustDetect("forced_rec_depth_err_domain_exhausted", "ChooseChoice([0 1 5], recDepth=3, maxRecDepth=3) returned ErrDomainExhausted on deterministic 0-choice draw", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.chooseChoice = func(_ *WalkCursor, _ []uint32, _ []bool, _, _ int) (uint64, error) {
			return 0, ErrDomainExhausted
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 0, false)
		_, _ = w.ChooseChoice([]uint32{0, 1, 5}, nil, 3, 3)
	})

	// 4. Patricia internal-node bound violation (> max(0, N - 1) for N distinct recorded paths).
	mustDetect("patricia_node_bound_violation", "exceeds Patricia bound", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		inflated := false
		hooks.internalNodes = func() int {
			if inflated {
				return 2 // N == 2 distinct paths allows at most 1 internal node
			}
			return raw.InternalNodes()
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		for i := range 2 {
			w := ct.StartTrial(rng, i, 2, true)
			_, _ = w.ChooseBool(0.5)
			if i == 1 {
				inflated = true
			}
			w.Commit()
		}
	})

	// 5. Non-monotonic exhaustion regression (true -> false) across Commit -> Exhausted.
	mustDetect("non_monotonic_exhaustion_regression", "Exhausted: non-monotonic exhaustion regression", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		exhState := false
		hooks.commit = func(w *WalkCursor) {
			w.Commit()
			exhState = true
		}
		hooks.exhausted = func() bool {
			return exhState
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 0, false)
		_, _ = w.ChooseInt(0, 10, 0, DistUniform)
		w.Commit()
		exhState = false
		_ = ct.Exhausted()
	})

	// 6a. Premature global exhaustion when Swarm masks out an unvisited positive-weight arm.
	mustDetect("premature_swarm_masked_arm_exhaustion", "premature exhaustion at prefix", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		committedOnce := false
		hooks.commit = func(w *WalkCursor) {
			w.Commit()
			committedOnce = true
		}
		hooks.exhausted = func() bool {
			return committedOnce
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 0, false)
		// Arm 2 has positive weight 1 but is Swarm-masked, so exhausting after only arm 1 must fail!
		_, _ = w.ChooseChoice([]uint32{0, 1, 1}, []bool{false, true, false}, 0, DefaultMaxRecDepth)
		w.Commit()
	})

	// 6b. Premature local subtree exhaustion on non-root RewindReject when a descendant Swarm Choice has an unvisited arm.
	mustDetect("premature_descendant_swarm_rewind_exhaustion", "RewindReject at prefix \"U(0)\" reported localExhausted=true while descendant \"U(0)|B(false)\"", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.rewindReject = func(w *WalkCursor, m Mark) bool {
			_ = w.RewindReject(m)
			return true // falsely claims subtree under U(0) is exhausted while U(0)|B(false) only visited arm 1!
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 10, false)
		_, _ = w.ChooseUint(0, 3, 0, DistBiased) // U(0), keeping sibling root values 1..3 unexhausted
		m := w.Mark()
		_, _ = w.ChooseBool(0.5) // B(false) on boundary trial 0
		_, _ = w.ChooseChoice([]uint32{0, 1, 1}, []bool{false, true, false}, 0, DefaultMaxRecDepth)
		_ = w.RewindReject(m)
	})

	// 6c. First-visit ChooseChoice returning ErrDomainExhausted instead of falling back when Swarm disables all positive arms.
	mustDetect("first_visit_swarm_err_domain_exhausted", "ChooseChoice at unvisited prefix", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.chooseChoice = func(_ *WalkCursor, _ []uint32, _ []bool, _, _ int) (uint64, error) {
			return 0, ErrDomainExhausted
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 0, false)
		_, _ = w.ChooseChoice([]uint32{0, 1, 1}, []bool{true, false, false}, 0, DefaultMaxRecDepth)
	})

	// 6d. Partial WalkCursor.path mutation prior to error return (e.g., length sampled before MustExhaust Card() refusal).
	mustDetect("error_path_cursor_step_leak", "ChooseBytes(err): recorded step count 0 != WalkCursor.path length 1", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.chooseBytes = func(w *WalkCursor, _, _ int, _ LenDist, _ ir.ByteAlphabet) ([]byte, error) {
			w.advance(prefixStep{key: 0, domLo: 0, domHi: 8, finite: true})
			return nil, ErrCardOverflow
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 0, true)
		_, _ = w.ChooseBytes(0, 8, LenSmall, ir.FullByteAlphabet())
	})

	// 6e. Stale WalkCursor operation after StartTrial reuses Tree's cursor for a new trial.
	mustDetect("stale_superseded_cursor_use", "operation on stale WalkCursor superseded by a newer StartTrial", func(r ctFailReporter) {
		ct := newCheckedTreeWithReporter(r)
		wOld := ct.StartTrial(rng, 0, 0, false)
		_ = ct.StartTrial(rng, 1, 0, false)
		_, _ = wOld.ChooseBool(0.5)
	})

	// 6f. Invalid mark bounds passed to Rewind (stepLen or choicesLen exceeding current cursor depth).
	mustDetect("invalid_rewind_mark_step_bounds", "Rewind mark (2,0) exceeds current cursor lengths (1,0)", func(r ctFailReporter) {
		ct := newCheckedTreeWithReporter(r)
		w := ct.StartTrial(rng, 0, 0, false)
		_, _ = w.ChooseBool(0.5)
		_ = w.Rewind(checkedMark{stepLen: 2})
	})
	mustDetect("invalid_rewind_mark_choice_bounds", "Rewind mark (0,2) exceeds current cursor lengths (1,1)", func(r ctFailReporter) {
		ct := newCheckedTreeWithReporter(r)
		w := ct.StartTrial(rng, 0, 0, false)
		_, _ = w.ChooseChoice([]uint32{1, 1}, nil, 0, DefaultMaxRecDepth)
		_ = w.Rewind(checkedMark{choicesLen: 2})
	})

	// 6g. Non-committing Rewind illegally mutating Tree state (exhausted, internalNodes, leaf allocation on an already-split branch, or in-place branchExh).
	mustDetect("rewind_illegal_trie_exhaustion_mutation", "Rewind mutated trie state", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		rewound := false
		hooks.rewind = func(w *WalkCursor, m Mark) bool {
			res := w.Rewind(m)
			rewound = true
			return res
		}
		hooks.exhausted = func() bool {
			return rewound
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 0, false)
		m := w.Mark()
		_ = w.Rewind(m)
	})
	mustDetect("rewind_illegal_trie_internal_node_mutation", "Rewind mutated trie state", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		rewound := false
		hooks.rewind = func(w *WalkCursor, m Mark) bool {
			rewound = true
			return w.Rewind(m)
		}
		hooks.internalNodes = func() int {
			if rewound {
				return raw.InternalNodes() + 1
			}
			return raw.InternalNodes()
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 0, false)
		_, _ = w.ChooseBool(0.5)
		w.Commit()
		w2 := ct.StartTrial(rng, 1, 0, false)
		m := w2.Mark()
		_, _ = w2.ChooseBool(0.5)
		_ = w2.Rewind(m)
	})
	mustDetect("rewind_illegal_existing_branch_leaf_commit", "Rewind mutated trie state", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.rewind = func(w *WalkCursor, m Mark) bool {
			return w.RewindReject(m) // commits C(2) under already-split 4-arm root (exhausted=false, internalNodes=1, nodesLen 3->4)!
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		for i := range 2 {
			wi := ct.StartTrial(rng, i, 10, false)
			_, _ = wi.ChooseChoice([]uint32{1, 1, 1, 1}, nil, 0, DefaultMaxRecDepth)
			wi.Commit()
		}
		w2 := ct.StartTrial(rng, 2, 10, false)
		m := w2.Mark()
		_, _ = w2.ChooseChoice([]uint32{1, 1, 1, 1}, nil, 0, DefaultMaxRecDepth)
		_ = w2.Rewind(m)
	})
	mustDetect("rewind_illegal_inplace_branchExh_flip", "Rewind mutated trie state", func(r ctFailReporter) {
		// Build an internal root with prefixLen == 1 ([U(0)]) and 3 children (2 committed, 1 open -> branchExh == false):
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.rewind = func(w *WalkCursor, m Mark) bool {
			res := w.Rewind(m)
			raw.nodes[raw.root].branchExh = true // prefixLen==1 so Exhausted() stays false and nodesLen/internalNodes stay unchanged!
			return res
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		for i := range 2 {
			wi := ct.StartTrial(rng, i, 0, false)
			wi.SetHint(&stubHintSource{uints: []uint64{0, uint64(i)}})
			_, _ = wi.ChooseUint(0, 3, 0, DistUniform)
			_, _ = wi.ChooseUint(0, 2, 0, DistUniform)
			wi.Commit()
		}
		w3 := ct.StartTrial(rng, 2, 0, false)
		w3.SetHint(&stubHintSource{uints: []uint64{0, 2}})
		_, _ = w3.ChooseUint(0, 3, 0, DistUniform)
		m := w3.Mark()
		_, _ = w3.ChooseUint(0, 2, 0, DistUniform)
		_ = w3.Rewind(m)
	})
	mustDetect("rewind_illegal_digest_keys_mutation", "Rewind mutated trie state", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		rewound := false
		hooks.rewind = func(w *WalkCursor, m Mark) bool {
			rewound = true
			return w.Rewind(m)
		}
		hooks.digestKeys = func() int {
			if rewound {
				return raw.DigestKeys() + 1
			}
			return raw.DigestKeys()
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 0, false)
		m := w.Mark()
		_ = w.Rewind(m)
	})
	mustDetect("rewind_illegal_inplace_interval_edge_exhaustion", "Rewind mutated trie state", func(r ctFailReporter) {
		// 4-way branch [0..3] with {0, 1} committed and {2, 3} open (exhausted=false, internalNodes=1, branchExh=false):
		// illegally marking edge 2 in root.exhaustedInts during Rewind leaves 3 open so branchExh stays false,
		// and MUST be caught by rawTrieDigest!
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.rewind = func(w *WalkCursor, m Mark) bool {
			res := w.Rewind(m)
			raw.markChildExhausted(raw.root, 2)
			return res
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		for i := range 2 {
			wi := ct.StartTrial(rng, i, 0, false)
			wi.SetHint(&stubHintSource{uints: []uint64{uint64(i)}})
			_, _ = wi.ChooseUint(0, 3, 0, DistUniform)
			wi.Commit()
		}
		w2 := ct.StartTrial(rng, 2, 0, false)
		w2.SetHint(&stubHintSource{uints: []uint64{2}})
		m := w2.Mark()
		_, _ = w2.ChooseUint(0, 3, 0, DistUniform)
		_ = w2.Rewind(m)
	})

	// 6h. Premature localExhausted=true from Rewind when zero paths in the rewound subtree were ever committed
	// (even when a sibling subtree "U(1)|B(false)" is already committed in distinctPaths!).
	mustDetect("rewind_premature_uncommitted_exhaustion", "Rewind at prefix \"U(0)\" reported localExhausted=true with zero committed paths in subtree", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.rewind = func(w *WalkCursor, m Mark) bool {
			_ = w.Rewind(m)
			return true
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		wSib := ct.StartTrial(rng, 0, 0, false)
		wSib.SetHint(&stubHintSource{uints: []uint64{1}, bools: []bool{false}})
		_, _ = wSib.ChooseUint(0, 3, 0, DistUniform)
		_, _ = wSib.ChooseBool(0.5)
		wSib.Commit()

		w := ct.StartTrial(rng, 1, 0, false)
		w.SetHint(&stubHintSource{uints: []uint64{0}})
		_, _ = w.ChooseUint(0, 3, 0, DistUniform)
		m := w.Mark()
		_, _ = w.ChooseBool(0.5)
		_ = w.Rewind(m)
	})

	// 6i. Premature localExhausted=true from Rewind when a committed descendant Choice node still has an unvisited positive-weight arm.
	mustDetect("rewind_premature_partial_subtree_exhaustion", "Rewind at prefix \"U(0)\" reported localExhausted=true while descendant \"U(0)|B(false)\"", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.rewind = func(w *WalkCursor, m Mark) bool {
			_ = w.Rewind(m)
			return true
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 10, false)
		_, _ = w.ChooseUint(0, 3, 0, DistBiased) // U(0)
		mOuter := w.Mark()
		_, _ = w.ChooseBool(0.5) // B(false)
		mInner := w.Mark()
		_, _ = w.ChooseChoice([]uint32{0, 1, 1}, []bool{false, true, false}, 0, DefaultMaxRecDepth)
		_ = w.RewindReject(mInner) // commits U(0)|B(false)|C(1), leaving arm 2 unvisited!
		_ = w.Rewind(mOuter)
	})

	// 6j. Root localExhausted != Exhausted() mismatch (both false-positive on non-Choice tree with 1 of 4 leaves committed,
	//     and false-negative at exhausted root) plus pendingChoices rollback across Rewind.
	mustDetect("rewind_root_false_positive_local_exhausted", "Rewind at root reported localExhausted=true while Exhausted()=false", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.rewind = func(w *WalkCursor, m Mark) bool {
			_ = w.Rewind(m)
			return true
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w0 := ct.StartTrial(rng, 0, 10, false)
		_, _ = w0.ChooseUint(0, 3, 0, DistBiased) // commits "U(0)", non-empty distinctPaths, zero Choice nodes, Exhausted()==false
		w0.Commit()
		w1 := ct.StartTrial(rng, 1, 10, false)
		mRoot := w1.Mark()
		_, _ = w1.ChooseUint(0, 3, 0, DistBiased)
		_ = w1.Rewind(mRoot)
	})
	mustDetect("rewind_root_false_negative_local_exhausted", "Rewind at root reported localExhausted=false while Exhausted()=true", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.rewind = func(w *WalkCursor, m Mark) bool {
			_ = w.Rewind(m)
			return false
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		for i := range 2 {
			wi := ct.StartTrial(rng, i, 2, true)
			_, _ = wi.ChooseBool(0.5)
			wi.Commit()
		}
		w2 := ct.StartTrial(rng, 2, 0, false)
		_ = w2.Rewind(w2.Mark())
	})
	mustDetect("rewind_rolls_back_pending_choices", "premature exhaustion at prefix \"\": positive-weight arm 1", func(r ctFailReporter) {
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		committed := false
		hooks.commit = func(w *WalkCursor) {
			w.Commit()
			committed = true
		}
		hooks.exhausted = func() bool {
			return committed
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		w := ct.StartTrial(rng, 0, 0, false)
		w.SetHint(&stubHintSource{choices: []uint64{1}})
		m := w.Mark()
		_, _ = w.ChooseChoice([]uint32{1, 1}, nil, 0, DefaultMaxRecDepth) // tentatively draws arm 1
		_ = w.Rewind(m)                                                   // rolls back uncommitted arm 1 from pendingChoices!
		w.SetHint(nil)
		_, _ = w.ChooseChoice([]uint32{1, 1}, []bool{true, false}, 0, DefaultMaxRecDepth) // commits only arm 0
		w.Commit()                                                                        // premature Exhausted()==true MUST detect unvisited arm 1!
	})

	// 7. Missing enumerated leaf upon finite exhaustion against BruteForceTree (AUTO mode so trial-count check does not mask set-equality check).
	mustDetect("missing_enumerated_leaf_on_exhaustion", "missing accepted BruteForceTree leaf", func(r ctFailReporter) {
		bf := enumerateBruteForceTree(r, intGrammar) // expects I(0), I(1), I(2)
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.checkRawPathLen = false
		commits := 0
		hooks.chooseInt = func(_ *WalkCursor, _, _, _ int64, _ NumDist) (int64, error) {
			return int64(commits), nil
		}
		hooks.commit = func(_ *WalkCursor) {
			commits++
		}
		hooks.exhausted = func() bool {
			return commits >= 2 // stops after {I(0), I(1)}, missing I(2)!
		}
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		auditExhaustGrammar(r, ct, intGrammar, bf, grammarExecConfig{
			name:     "missing_leaf",
			mustExh:  false,
			retryCap: 4,
		})
	})

	// 8. Duplicate enumerated leaf emitted before exhaustion (filtered 4-leaf AUTO grammar where all accepted leaves
	//    still appear within <= totalLeaves trials, isolating duplicate detection from trial-bound and missing-leaf checks).
	mustDetect("duplicate_enumerated_leaf", "duplicate accepted leaf", func(r ctFailReporter) {
		filtGrammar := &genGrammarNode{
			kind:      ggFilter,
			child:     &genGrammarNode{kind: ggInt, intLo: 0, intHi: 3, intTg: 0, numDist: DistUniform},
			rejectMod: 2,
			rejectRem: 0,
		}
		bf := enumerateBruteForceTree(r, filtGrammar)
		var acceptedVals []int64
		for v := int64(0); v <= 3; v++ {
			tr := fmt.Sprintf("I(%d)", v)
			if int(traceHashParity(tr)%2) != 0 {
				acceptedVals = append(acceptedVals, v)
			}
		}
		seq := []int64{acceptedVals[0], acceptedVals[0], acceptedVals[1]}
		raw := NewTree()
		hooks := prodChoiceTreeHooks(raw)
		hooks.checkRawPathLen = false
		idx := 0
		hooks.chooseInt = func(_ *WalkCursor, _, _, _ int64, _ NumDist) (int64, error) {
			v := seq[min(idx, len(seq)-1)]
			idx++
			return v, nil
		}
		hooks.commit = func(_ *WalkCursor) {}
		hooks.exhausted = func() bool { return idx >= len(seq) }
		ct := newCheckedTreeWithHooks(r, raw, hooks)
		auditExhaustGrammar(r, ct, filtGrammar, bf, grammarExecConfig{
			name:     "duplicate_leaf",
			mustExh:  false,
			retryCap: 4,
		})
	})
}
