package shrink

import (
	"crypto/sha256"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/greatliontech/assay/internal/ir"
)

const (
	defaultArchiveK   = 4
	maxMutateAttempts = 8
)

// TargetConfig configures deterministic Metropolis target-guided search.
type TargetConfig struct {
	// ArchiveK is the maximum number of elite tapes retained per distinct label.
	// Values <= 0 default to 4.
	ArchiveK int
}

// TargetElite stores one archived high-scoring tape for a label.
type TargetElite struct {
	Score float64
	Tape  Tape
}

type archivedElite struct {
	TargetElite
	digest [sha256.Size]byte
}

type labelArchive struct {
	bestScore float64
	current   archivedElite
	elites    []archivedElite
}

// TargetScheduler implements deterministic Metropolis target-guided search with
// independent top-K elite archives per distinct non-empty label, round-robin
// label selection, NaN-free +/-Inf delta ordering, and structural span
// mutations sharing Tape splice primitives.
//
// A zero-value TargetScheduler allocates nothing and has zero overhead until
// RecordTrial observes at least one non-NaN score.
type TargetScheduler struct {
	archiveK int
	labels   []string
	archives map[string]*labelArchive
	rrIdx    uint64
	seen     map[[sha256.Size]byte]struct{}
}

// NewTargetScheduler constructs a lazy TargetScheduler.
func NewTargetScheduler(cfg TargetConfig) *TargetScheduler {
	k := cfg.ArchiveK
	if k <= 0 {
		k = defaultArchiveK
	}
	return &TargetScheduler{archiveK: k}
}

func (ts *TargetScheduler) effectiveK() int {
	if ts.archiveK <= 0 {
		return defaultArchiveK
	}
	return ts.archiveK
}

// HasTargets reports whether at least one non-NaN score has been archived.
func (ts *TargetScheduler) HasTargets() bool {
	return ts != nil && len(ts.labels) > 0
}

func canonicalTargetScore(score float64) float64 {
	if score == 0 {
		return 0
	}
	return score
}

// RecordTrialScore aggregates one t.Target(label, score) observation into a
// per-trial score map via max, ignoring NaN scores and canonicalizing -0.0 to
// +0.0 regardless of observation order.
func RecordTrialScore(scores map[string]float64, label string, score float64) map[string]float64 {
	if math.IsNaN(score) {
		return scores
	}
	score = canonicalTargetScore(score)
	if scores == nil {
		scores = make(map[string]float64, 4)
	}
	if cur, ok := scores[label]; !ok {
		scores[label] = score
	} else {
		scores[label] = max(cur, score)
	}
	return scores
}

// ScoreDelta computes the NaN-free ordered score difference cand - cur across
// all finite and +/-Inf values. Returns (0, false, true) when cand == cur
// (including +Inf vs +Inf and -Inf vs -Inf), (+Inf, true, false) when
// increasing to +Inf or from -Inf, and (-Inf, false, false) when decreasing
// from +Inf or to -Inf.
func ScoreDelta(cand, cur float64) (delta float64, improving bool, equal bool) {
	if cand == cur {
		return 0, false, true
	}
	if cand > cur {
		if math.IsInf(cand, +1) || math.IsInf(cur, -1) {
			return math.Inf(+1), true, false
		}
		return cand - cur, true, false
	}
	if math.IsInf(cand, -1) || math.IsInf(cur, +1) {
		return math.Inf(-1), false, false
	}
	return cand - cur, false, false
}

// Temperature computes the deterministic Metropolis cooling temperature in
// [0.01, 1.0] purely from trial progress (zero wall-clock reads).
func Temperature(trialIdx, totalBudget int) float64 {
	if totalBudget <= 1 || trialIdx <= 0 {
		return 1.0
	}
	if trialIdx >= totalBudget {
		return 0.01
	}
	frac := float64(trialIdx) / float64(totalBudget)
	return math.Pow(0.01, frac)
}

// AcceptAnneal evaluates the deterministic Metropolis acceptance rule without
// ever producing NaN on +/-Inf scores.
func AcceptAnneal(rng *rand.Rand, candScore, curScore, temp float64) bool {
	if math.IsNaN(candScore) {
		return false
	}
	if math.IsNaN(curScore) {
		return true
	}
	delta, improving, equal := ScoreDelta(candScore, curScore)
	if improving || equal {
		return true
	}
	if temp <= 0 || math.IsInf(delta, -1) {
		return false
	}
	scale := max(1.0, math.Abs(curScore))
	prob := math.Exp((delta / scale) / temp)
	return rng.Float64() < prob
}

// RecordTrial updates per-label peak scores, top-K elite archives, and
// Metropolis current states from one non-discarded top-level search
// trial. Discarded, shrink, and flaky-replay trials MUST NOT call RecordTrial.
func (ts *TargetScheduler) RecordTrial(rng *rand.Rand, trialIdx, totalBudget int, tape Tape, trialScores map[string]float64) {
	if len(trialScores) == 0 {
		return
	}
	sortedLabels := make([]string, 0, len(trialScores))
	for lbl, sc := range trialScores {
		if !math.IsNaN(sc) {
			sortedLabels = append(sortedLabels, lbl)
		}
	}
	if len(sortedLabels) == 0 {
		return
	}
	slices.Sort(sortedLabels)

	if ts.archives == nil {
		ts.archives = make(map[string]*labelArchive, len(sortedLabels))
	}
	if ts.seen == nil {
		ts.seen = make(map[[sha256.Size]byte]struct{}, 32)
	}
	dig := tape.Digest()
	ts.seen[dig] = struct{}{}
	cloned := tape.Clone()
	temp := Temperature(trialIdx, totalBudget)
	k := ts.effectiveK()

	for _, lbl := range sortedLabels {
		sc := canonicalTargetScore(trialScores[lbl])
		arch, exists := ts.archives[lbl]
		if !exists {
			arch = &labelArchive{
				bestScore: sc,
				current:   archivedElite{TargetElite: TargetElite{Score: sc, Tape: cloned}, digest: dig},
			}
			ts.archives[lbl] = arch
			pos, _ := slices.BinarySearch(ts.labels, lbl)
			ts.labels = slices.Insert(ts.labels, pos, lbl)
		} else {
			arch.bestScore = max(arch.bestScore, sc)
			if AcceptAnneal(rng, sc, arch.current.Score, temp) {
				arch.current = archivedElite{TargetElite: TargetElite{Score: sc, Tape: cloned}, digest: dig}
			}
		}

		replaced := false
		for i := range arch.elites {
			if arch.elites[i].digest == dig {
				arch.elites[i].Score = max(arch.elites[i].Score, sc)
				replaced = true
				break
			}
		}
		if !replaced {
			arch.elites = append(arch.elites, archivedElite{TargetElite: TargetElite{Score: sc, Tape: cloned}, digest: dig})
		}
		slices.SortFunc(arch.elites, func(a, b archivedElite) int {
			if a.Score > b.Score {
				return -1
			}
			if a.Score < b.Score {
				return 1
			}
			if len(a.Tape.Events) < len(b.Tape.Events) {
				return -1
			}
			if len(a.Tape.Events) > len(b.Tape.Events) {
				return 1
			}
			return 0
		})
		if len(arch.elites) > k {
			arch.elites = arch.elites[:k]
		}
	}
}

// BestTargets returns a freshly cloned map of peak non-NaN scores per label
// for Stats.Targets, or nil when no target scores were ever recorded.
func (ts *TargetScheduler) BestTargets() map[string]float64 {
	if !ts.HasTargets() {
		return nil
	}
	out := make(map[string]float64, len(ts.labels))
	for _, lbl := range ts.labels {
		out[lbl] = ts.archives[lbl].bestScore
	}
	return out
}

// Labels returns the deterministic sorted list of observed target labels.
func (ts *TargetScheduler) Labels() []string {
	if !ts.HasTargets() {
		return nil
	}
	return slices.Clone(ts.labels)
}

// Elites returns a defensive copy of the top-K archive entries for label.
func (ts *TargetScheduler) Elites(label string) []TargetElite {
	if !ts.HasTargets() {
		return nil
	}
	arch, ok := ts.archives[label]
	if !ok {
		return nil
	}
	out := make([]TargetElite, len(arch.elites))
	for i, el := range arch.elites {
		out[i] = TargetElite{Score: el.Score, Tape: el.Tape.Clone()}
	}
	return out
}

// Propose selects the next label strictly round-robin across sorted labels,
// picks a parent from its Metropolis current state or top-K elite
// archive, and returns a mutated non-duplicate candidate Tape. Returns
// (Tape{}, "", false) if no targets are archived, or (Tape{}, label, false) if
// the selected label's parent is empty or all local mutation attempts collide
// (signaling fallback to a standard ChoiceTree walk).
func (ts *TargetScheduler) Propose(rng *rand.Rand) (Tape, string, bool) {
	if !ts.HasTargets() {
		return Tape{}, "", false
	}
	lbl := ts.labels[int(ts.rrIdx%uint64(len(ts.labels)))]
	ts.rrIdx++

	arch := ts.archives[lbl]
	parent := arch.current.Tape
	if len(arch.elites) > 0 && rng.IntN(2) == 0 {
		parent = arch.elites[rng.IntN(len(arch.elites))].Tape
	}
	if len(parent.Events) == 0 {
		return Tape{}, lbl, false
	}

	for range maxMutateAttempts {
		cand := MutateTape(rng, parent)
		dig := cand.Digest()
		if _, dup := ts.seen[dig]; !dup {
			ts.seen[dig] = struct{}{}
			return cand, lbl, true
		}
	}
	return Tape{}, lbl, false
}

// NextCandidate interleaves 25% fresh ChoiceTree exploration (returning ok == false)
// with 75% round-robin Metropolis target mutations via Propose.
func (ts *TargetScheduler) NextCandidate(rng *rand.Rand) (Tape, string, bool) {
	if !ts.HasTargets() || rng.IntN(4) == 0 {
		return Tape{}, "", false
	}
	return ts.Propose(rng)
}

// MutateTape applies 1 or 2 deterministic local or structural span mutations
// to base using the shared Tape splice primitives (Splice, DeleteRange,
// SwapRanges, ReplaceSpan).
func MutateTape(rng *rand.Rand, base Tape) Tape {
	cur := base.Clone()
	if len(cur.Events) == 0 {
		return cur
	}
	nMut := 1 + rng.IntN(2)
	for range nMut {
		if rng.IntN(3) == 0 {
			if mutated, ok := mutateStructuralSpan(rng, cur); ok {
				cur = mutated
				continue
			}
		}
		cur = mutatePrimitiveEvent(rng, cur)
	}
	return cur
}

func mutateStructuralSpan(rng *rand.Rand, t Tape) (Tape, bool) {
	nodes, balanced := ir.BuildSpanTree(t.Events)
	if !balanced || len(nodes) <= 1 {
		return t, false
	}
	var candidates []int
	for i := 1; i < len(nodes); i++ {
		switch nodes[i].Kind {
		case ir.SpanCollection, ir.SpanSubslice, ir.SpanPermSlice, ir.SpanRecursive:
			candidates = append(candidates, i)
		}
	}
	if len(candidates) == 0 {
		return t, false
	}
	pick := nodes[candidates[rng.IntN(len(candidates))]]
	switch pick.Kind {
	case ir.SpanCollection:
		return mutateCollectionSpan(rng, t, nodes, pick)
	case ir.SpanSubslice:
		return mutateSubsliceSpan(rng, t, pick)
	case ir.SpanPermSlice:
		return mutatePermSliceSpan(rng, t, pick)
	default: // ir.SpanRecursive
		return mutateRecursiveSpan(rng, t, nodes, pick)
	}
}

func mutateCollectionSpan(rng *rand.Rand, t Tape, nodes []ir.SpanNode, col ir.SpanNode) (Tape, bool) {
	bodyStart := col.Start + 1
	bodyEnd := spanBodyEnd(col)
	if bodyStart >= bodyEnd {
		return t, false
	}
	lenIdx := -1
	if t.Events[bodyStart].Kind == ir.EvInt {
		lenIdx = bodyStart
	}
	var elems []ir.SpanNode
	for _, chIdx := range col.Children {
		ch := nodes[chIdx]
		if ch.Kind == ir.SpanElement || ch.Kind == ir.SpanAction {
			elems = append(elems, ch)
		}
	}
	n := len(elems)
	if n == 0 {
		return t, false
	}
	minLen, maxLen := n, n
	if lenIdx >= 0 {
		if mn, mx, _, ok := intMetaBounds(t.MetaAt(lenIdx)); ok {
			const maxInt = int64(math.MaxInt)
			minLen = int(clampInt64(mn, 0, maxInt))
			maxLen = max(minLen, int(clampInt64(mx, 0, maxInt)))
		}
	}

	// Count leading closed elements (in an aborted prefix trace, elems[n-1] may be Open).
	closedN := n
	for closedN > 0 && elems[closedN-1].Open {
		closedN--
	}

	switch rng.IntN(3) {
	case 0: // Swap two closed element spans via SwapRanges (never move an Open span leftward).
		if closedN < 2 {
			return t, false
		}
		i := rng.IntN(closedN - 1)
		j := i + 1 + rng.IntN(closedN-1-i)
		return SwapRanges(t, elems[i].Start, elems[i].End, elems[j].Start, elems[j].End), true
	case 1: // Delete one element span via DeleteRange and decrement length atomically.
		if lenIdx < 0 || n <= minLen {
			return t, false
		}
		drop := elems[rng.IntN(n)]
		out := DeleteRange(t, drop.Start, drop.End)
		out.Events[lenIdx].IntVal = int64(n - 1)
		return out, true
	default: // Duplicate one element span via Splice (balancing Open src and inserting before any Open tail).
		if lenIdx < 0 || n >= maxLen {
			return t, false
		}
		src := elems[rng.IntN(n)]
		dupEv, dupMeta := balanceSpanSlice(t, src, true)
		insPos := elems[rng.IntN(n)].Start
		out := Splice(t, insPos, insPos, dupEv, dupMeta)
		out.Events[lenIdx].IntVal = int64(n + 1)
		return out, true
	}
}

func mutateSubsliceSpan(rng *rand.Rand, t Tape, sp ir.SpanNode) (Tape, bool) {
	meta := t.MetaAt(sp.Start)
	idxs, ok := DecodeSubsliceIndices(t.Events, sp, meta)
	if !ok {
		return t, false
	}
	minL, maxL, subN, _ := meta.SubsliceBounds()
	k := len(idxs)
	hasMeta := t.HasMeta()

	switch rng.IntN(3) {
	case 0: // Drop an index if k > minL.
		if k <= minL {
			return t, false
		}
		sub := removeIndexAt(idxs, rng.IntN(k))
		evs, metas := EncodeSubsliceSpan(sp.Tag, meta, sub, hasMeta)
		return Splice(t, sp.Start, sp.End, evs, metas), true
	case 1: // Add an unselected index uniformly in O(k) time.
		if k >= maxL {
			return t, false
		}
		sub := insertUnselectedAt(idxs, rng.IntN(subN-k))
		evs, metas := EncodeSubsliceSpan(sp.Tag, meta, sub, hasMeta)
		return Splice(t, sp.Start, sp.End, evs, metas), true
	default: // Replace one selected index uniformly with any unselected index in [0, subN) \ idxs.
		if k == 0 || k >= subN {
			return t, false
		}
		j := rng.IntN(k)
		r := rng.IntN(subN - k)
		if r >= idxs[j]-j {
			r++
		}
		sub := insertUnselectedAt(removeIndexAt(idxs, j), r)
		evs, metas := EncodeSubsliceSpan(sp.Tag, meta, sub, hasMeta)
		return Splice(t, sp.Start, sp.End, evs, metas), true
	}
}

func mutatePermSliceSpan(rng *rand.Rand, t Tape, sp ir.SpanNode) (Tape, bool) {
	meta := t.MetaAt(sp.Start)
	seq, ok := DecodePermSliceIndices(t.Events, sp, meta)
	if !ok {
		return t, false
	}
	minL, maxL, permN, _ := meta.PermSliceBounds()
	k := len(seq)
	hasMeta := t.HasMeta()

	switch rng.IntN(4) {
	case 0: // Drop an element if k > minL.
		if k <= minL {
			return t, false
		}
		sub := removeIndexAt(seq, rng.IntN(k))
		evs, metas := EncodePermSliceSpan(sp.Tag, meta, sub, hasMeta)
		return Splice(t, sp.Start, sp.End, evs, metas), true
	case 1: // Insert a uniformly chosen unused pool element at a uniformly chosen slot 0..k.
		if k >= maxL {
			return t, false
		}
		sorted := slices.Clone(seq)
		slices.Sort(sorted)
		u, _ := unselectedSlot(sorted, rng.IntN(permN-k))
		slot := rng.IntN(k + 1)
		sub := make([]int, k+1)
		copy(sub[:slot], seq[:slot])
		sub[slot] = u
		copy(sub[slot+1:], seq[slot:])
		evs, metas := EncodePermSliceSpan(sp.Tag, meta, sub, hasMeta)
		return Splice(t, sp.Start, sp.End, evs, metas), true
	case 2: // Replace a uniformly chosen slot with a uniformly chosen unused pool element.
		if k == 0 || k >= permN {
			return t, false
		}
		sorted := slices.Clone(seq)
		slices.Sort(sorted)
		u, _ := unselectedSlot(sorted, rng.IntN(permN-k))
		sub := slices.Clone(seq)
		sub[rng.IntN(k)] = u
		evs, metas := EncodePermSliceSpan(sp.Tag, meta, sub, hasMeta)
		return Splice(t, sp.Start, sp.End, evs, metas), true
	default: // Swap two distinct slots if k >= 2.
		if k < 2 {
			return t, false
		}
		i := rng.IntN(k)
		j := rng.IntN(k - 1)
		if j >= i {
			j++
		}
		sub := slices.Clone(seq)
		sub[i], sub[j] = sub[j], sub[i]
		evs, metas := EncodePermSliceSpan(sp.Tag, meta, sub, hasMeta)
		return Splice(t, sp.Start, sp.End, evs, metas), true
	}
}

func mutateRecursiveSpan(rng *rand.Rand, t Tape, nodes []ir.SpanNode, target ir.SpanNode) (Tape, bool) {
	tGen := t.MetaAt(target.Start).GenID()
	var peers []ir.SpanNode
	for i := 1; i < len(nodes); i++ {
		cand := nodes[i]
		if cand.Kind != ir.SpanRecursive || cand.Start == target.Start {
			continue
		}
		if cand.Start < target.Start && cand.End >= target.End {
			continue
		}
		cGen := t.MetaAt(cand.Start).GenID()
		if (tGen != 0 && cGen == tGen) || (target.Tag != "" && cand.Tag == target.Tag) {
			peers = append(peers, cand)
		}
	}
	if len(peers) == 0 {
		return t, false
	}
	src := peers[rng.IntN(len(peers))]
	return ReplaceSpan(t, target, src), true
}

func mutatePrimitiveEvent(rng *rand.Rand, t Tape) Tape {
	var closeBuf [32]int
	closeAt, _ := indexSpanCloses(closeBuf[:0], t.Events)
	var prims []int
	for i := 0; i < len(t.Events); i++ {
		ev := t.Events[i]
		if ev.Kind == ir.EvPushSpan {
			if ev.SpanKind == ir.SpanSubslice {
				if _, _, _, ok := t.MetaAt(i).SubsliceBounds(); ok {
					if closeAt[i] > 0 {
						i = closeAt[i]
						continue
					}
					break
				}
			}
			continue
		}
		if ev.Kind == ir.EvPopSpan {
			continue
		}
		if ev.Kind == ir.EvInt && i > 0 && t.Events[i-1].Kind == ir.EvPushSpan {
			switch t.Events[i-1].SpanKind {
			case ir.SpanCollection, ir.SpanSubslice:
				continue
			case ir.SpanPermSlice:
				if minL, maxL, _, ok := t.MetaAt(i - 1).PermSliceBounds(); !ok || minL < maxL {
					continue
				}
			}
		}
		prims = append(prims, i)
	}
	if len(prims) == 0 {
		return t
	}
	idx := prims[rng.IntN(len(prims))]
	ev := &t.Events[idx]
	switch ev.Kind {
	case ir.EvBool:
		ev.BoolVal = !ev.BoolVal
	case ir.EvChoice:
		weights := t.MetaAt(idx).choiceWeights
		if len(weights) >= 2 {
			var pos []uint64
			for i, w := range weights {
				if w > 0 && uint64(i) != ev.UintVal {
					pos = append(pos, uint64(i))
				}
			}
			if len(pos) > 0 {
				ev.UintVal = pos[rng.IntN(len(pos))]
			}
		} else if ev.UintVal > 0 {
			ev.UintVal--
		} else {
			ev.UintVal = 1
		}
	case ir.EvInt:
		mn, mx, _ := intDomain(t, idx)
		ev.IntVal = perturbInt64(rng, ev.IntVal, mn, mx)
	case ir.EvUint:
		mn, mx, _ := uintDomain(t, idx)
		ev.UintVal = perturbUint64(rng, ev.UintVal, mn, mx)
	case ir.EvFloat32:
		fl, mnR, mxR := floatDomain(t, idx, 32)
		curR := eventBitsToClampedRank(32, fl, ev.UintVal, mnR, mxR, mnR)
		nextR := perturbUint64(rng, curR, mnR, mxR)
		u, _ := rankToRawBits(32, fl, nextR)
		ev.UintVal = u
	case ir.EvFloat64:
		fl, mnR, mxR := floatDomain(t, idx, 64)
		curR := eventBitsToClampedRank(64, fl, ev.UintVal, mnR, mxR, mnR)
		nextR := perturbUint64(rng, curR, mnR, mxR)
		u, _ := rankToRawBits(64, fl, nextR)
		ev.UintVal = u
	case ir.EvBytes:
		minL, maxL, alpha := bytesDomain(t, idx)
		t.Events[idx] = ir.BytesEvent(mutateByteSlice(rng, ev.BytesVal, minL, maxL, alpha))
	case ir.EvRunes:
		minL, maxL, alpha := runesDomain(t, idx)
		t.Events[idx] = ir.RunesEvent(mutateRuneString(rng, ev.StrVal, minL, maxL, alpha))
	}
	return t
}

func perturbInt64(rng *rand.Rand, val, minV, maxV int64) int64 {
	if maxV <= minV {
		return minV
	}
	return u64ToInt64(perturbUint64(rng, int64ToU64(val), int64ToU64(minV), int64ToU64(maxV)))
}

func perturbUint64(rng *rand.Rand, val, minV, maxV uint64) uint64 {
	if maxV <= minV {
		return minV
	}
	val = clampUint64(val, minV, maxV)
	span := maxV - minV
	if rng.IntN(4) == 0 {
		if span == math.MaxUint64 {
			return rng.Uint64()
		}
		return minV + rng.Uint64N(span+1)
	}
	maxStep := max(uint64(1), min(span/8, uint64(64)))
	mag := 1 + rng.Uint64N(maxStep)
	upHead := maxV - val
	downHead := val - minV
	goUp := false
	switch {
	case upHead == 0:
		goUp = false
	case downHead == 0:
		goUp = true
	default:
		goUp = rng.IntN(2) == 0
	}
	if goUp {
		return val + min(mag, upHead)
	}
	return val - min(mag, downHead)
}

func mutateByteSlice(rng *rand.Rand, b []byte, minL, maxL int, alpha ir.ByteAlphabet) []byte {
	out := slices.Clone(b)
	if alpha.Len() == 0 {
		alpha = ir.FullByteAlphabet()
	}
	switch rng.IntN(3) {
	case 0:
		if len(out) < maxL {
			pos := rng.IntN(len(out) + 1)
			return slices.Insert(out, pos, alpha.At(rng.Uint64N(alpha.Len())))
		}
	case 1:
		if len(out) > minL {
			pos := rng.IntN(len(out))
			return slices.Delete(out, pos, pos+1)
		}
	}
	if len(out) > 0 {
		pos := rng.IntN(len(out))
		out[pos] = alpha.At(rng.Uint64N(alpha.Len()))
	} else if maxL > 0 {
		out = append(out, alpha.At(rng.Uint64N(alpha.Len())))
	}
	return out
}

func mutateRuneString(rng *rand.Rand, s string, minL, maxL int, alpha ir.RuneAlphabet) string {
	rs := []rune(s)
	if alpha.Len() == 0 {
		alpha = ir.UTF8Alphabet()
	}
	switch rng.IntN(3) {
	case 0:
		if len(rs) < maxL {
			pos := rng.IntN(len(rs) + 1)
			return string(slices.Insert(rs, pos, alpha.At(rng.Uint64N(alpha.Len()))))
		}
	case 1:
		if len(rs) > minL {
			pos := rng.IntN(len(rs))
			return string(slices.Delete(rs, pos, pos+1))
		}
	}
	if len(rs) > 0 {
		pos := rng.IntN(len(rs))
		rs[pos] = alpha.At(rng.Uint64N(alpha.Len()))
	} else if maxL > 0 {
		rs = append(rs, alpha.At(rng.Uint64N(alpha.Len())))
	}
	return string(rs)
}
