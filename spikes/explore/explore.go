// Package explore spikes two Assay exploration theses:
//  1. MakeFuzz split-from-both-ends (FuzzedDataProvider: head payloads, tail
//     control/structural choices, remaining-byte OOM cap) vs naive sequential
//     decoding under byte-level mutations (insert/delete/flip/splice).
//  2. Deterministic t.Target hill-climbing / simulated annealing over Choice-IR
//     Spans with per-label elite archives + dedup, and WithSwarm() per-trial
//     op-subset masking vs uniform random search.
package explore

import (
	"crypto/sha256"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
)

// --- 1. MakeFuzz Split-From-Both-Ends vs Naive Sequential ---

// SplitFuzzStream implements FuzzedDataProvider:
//   - Structural/control draws consume from the TAIL (hi moves down).
//   - Variable-length payloads consume from the HEAD (lo moves up).
//   - lo <= hi invariant guarantees zero overlap and O(len(buf)) memory cap.
type SplitFuzzStream struct {
	buf []byte
	lo  int
	hi  int
}

func NewSplitFuzzStream(data []byte) *SplitFuzzStream {
	return &SplitFuzzStream{buf: data, lo: 0, hi: len(data)}
}

func (s *SplitFuzzStream) Remaining() int { return s.hi - s.lo }

func (s *SplitFuzzStream) tailBytes(n int) uint64 {
	rem := s.hi - s.lo
	if rem <= 0 {
		return 0
	}
	if n > rem {
		n = rem
	}
	var v uint64
	for i := range n {
		s.hi--
		v |= uint64(s.buf[s.hi]) << (8 * i)
	}
	return v
}

func (s *SplitFuzzStream) Bool() bool {
	return s.tailBytes(1)&1 == 1
}

func (s *SplitFuzzStream) IntRange(minV, maxV int64) int64 {
	if minV >= maxV {
		return minV
	}
	span := uint64(maxV) - uint64(minV)
	need := 1
	for tmp := span; tmp > 0xff && need < 8; tmp >>= 8 {
		need++
	}
	raw := s.tailBytes(need)
	if span == math.MaxUint64 {
		return int64(raw)
	}
	return int64(uint64(minV) + raw%(span+1))
}

func (s *SplitFuzzStream) Bytes(minLen, maxLen int) []byte {
	rem := s.hi - s.lo
	if minLen == maxLen || rem <= minLen {
		out := make([]byte, minLen)
		n := copy(out, s.buf[s.lo:s.hi])
		s.lo += n
		return out
	}
	// Length is drawn from TAIL using a fixed range modulus independent of `rem`
	// (capped at min(maxLen, minLen+255) so huge maxLen like 1<<30 never eats 8
	// tail bytes or couples length to total buffer size), then clamped to `rem`
	// for OOM safety while always honoring minLen!
	effMax := min(maxLen, minLen+255)
	n := int(s.IntRange(int64(minLen), int64(effMax)))
	avail := s.hi - s.lo
	if avail < minLen {
		out := make([]byte, minLen)
		copied := copy(out, s.buf[s.lo:s.hi])
		s.lo += copied
		return out
	}
	if n > avail {
		n = avail
	}
	out := slices.Clone(s.buf[s.lo : s.lo+n])
	s.lo += n
	return out
}

// SplitCompactFuzzStream refines SplitFuzzStream by encoding short payload lengths
// compactly (bit 7 == 0 -> 0..7 bytes, bit 7 == 1 -> 0..127 bytes, clamped to
// [minLen, min(maxLen, rem)]) so early variable-length payloads on short fuzz
// seeds don't starve downstream tail control draws.
type SplitCompactFuzzStream struct {
	SplitFuzzStream
}

func NewSplitCompactFuzzStream(data []byte) *SplitCompactFuzzStream {
	return &SplitCompactFuzzStream{SplitFuzzStream: SplitFuzzStream{buf: data, lo: 0, hi: len(data)}}
}

func (s *SplitCompactFuzzStream) Bytes(minLen, maxLen int) []byte {
	rem := s.hi - s.lo
	if minLen == maxLen || rem <= minLen {
		out := make([]byte, minLen)
		n := copy(out, s.buf[s.lo:s.hi])
		s.lo += n
		return out
	}
	raw := byte(s.tailBytes(1))
	var want int
	if raw&0x80 == 0 {
		want = minLen + int(raw&0x07)
	} else {
		want = minLen + int(raw&0x7f)
	}
	if want > maxLen {
		want = minLen + (want-minLen)%(maxLen-minLen+1)
	}
	avail := s.hi - s.lo
	if avail < minLen {
		out := make([]byte, minLen)
		copied := copy(out, s.buf[s.lo:s.hi])
		s.lo += copied
		return out
	}
	if want > avail {
		want = avail
	}
	out := slices.Clone(s.buf[s.lo : s.lo+want])
	s.lo += want
	return out
}

// SplitDelimFuzzStream implements LLVM FuzzedDataProvider's exact head-delimiter
// encoding:
//   - Structural/control draws consume from the TAIL (hi moves down).
//   - Variable-length payloads consume from the HEAD using `\` escape/delimiter
//     (`\\` -> literal `\`, `\` + non-`\` ends the payload and preserves the next
//     byte). Inserting a byte inside Key grows Key without shifting Body OR tail!
type SplitDelimFuzzStream struct {
	SplitFuzzStream
}

func NewSplitDelimFuzzStream(data []byte) *SplitDelimFuzzStream {
	return &SplitDelimFuzzStream{SplitFuzzStream: SplitFuzzStream{buf: data, lo: 0, hi: len(data)}}
}

func (s *SplitDelimFuzzStream) Bytes(minLen, maxLen int) []byte {
	out := make([]byte, 0, min(maxLen, max(minLen, s.hi-s.lo)))
	for s.lo < s.hi && len(out) < maxLen {
		b := s.buf[s.lo]
		s.lo++
		if b == '\\' && s.lo < s.hi {
			next := s.buf[s.lo]
			s.lo++
			if next == '\\' {
				out = append(out, '\\')
				continue
			}
			// Terminator reached! Put `next` back only if we already met minLen.
			if len(out) >= minLen {
				s.lo--
				break
			}
			out = append(out, next)
			continue
		}
		out = append(out, b)
	}
	for len(out) < minLen {
		out = append(out, 0)
	}
	return out
}

// SeqFuzzStream is the naive sequential baseline (everything consumes from head).
type SeqFuzzStream struct {
	buf []byte
	pos int
}

func NewSeqFuzzStream(data []byte) *SeqFuzzStream {
	return &SeqFuzzStream{buf: data}
}

func (s *SeqFuzzStream) headBytes(n int) uint64 {
	rem := len(s.buf) - s.pos
	if rem <= 0 {
		return 0
	}
	if n > rem {
		n = rem
	}
	var v uint64
	for i := range n {
		v |= uint64(s.buf[s.pos]) << (8 * i)
		s.pos++
	}
	return v
}

func (s *SeqFuzzStream) Bool() bool {
	return s.headBytes(1)&1 == 1
}

func (s *SeqFuzzStream) IntRange(minV, maxV int64) int64 {
	if minV >= maxV {
		return minV
	}
	span := uint64(maxV) - uint64(minV)
	need := 1
	for tmp := span; tmp > 0xff && need < 8; tmp >>= 8 {
		need++
	}
	raw := s.headBytes(need)
	if span == math.MaxUint64 {
		return int64(raw)
	}
	return int64(uint64(minV) + raw%(span+1))
}

func (s *SeqFuzzStream) Bytes(minLen, maxLen int) []byte {
	rem := len(s.buf) - s.pos
	if rem < minLen {
		out := make([]byte, minLen)
		copy(out, s.buf[s.pos:])
		s.pos = len(s.buf)
		return out
	}
	capMax := min(maxLen, rem)
	n := int(s.IntRange(int64(minLen), int64(capMax)))
	if n > len(s.buf)-s.pos {
		n = len(s.buf) - s.pos
	}
	out := slices.Clone(s.buf[s.pos : s.pos+n])
	s.pos += n
	return out
}

type FuzzStream interface {
	Bool() bool
	IntRange(minV, maxV int64) int64
	Bytes(minLen, maxLen int) []byte
}

// Packet models a realistic structured input: header tag, payload1, mode, payload2, footer flags.
type Packet struct {
	Version int64
	Key     []byte
	Mode    int64
	Body    []byte
	FlagA   bool
	FlagB   bool
	Check   int64
}

func DecodePacket(s FuzzStream) Packet {
	return Packet{
		Version: s.IntRange(0, 7),
		Key:     s.Bytes(0, 32),
		Mode:    s.IntRange(0, 15),
		Body:    s.Bytes(0, 64),
		FlagA:   s.Bool(),
		FlagB:   s.Bool(),
		Check:   s.IntRange(0, 255),
	}
}

// MutateBytes applies one standard libFuzzer-style byte mutation (insert, delete, flip, overwrite).
func MutateBytes(rng *rand.Rand, in []byte) []byte {
	out := slices.Clone(in)
	if len(out) == 0 {
		return []byte{byte(rng.IntN(256))}
	}
	switch rng.IntN(5) {
	case 0: // bit flip
		idx := rng.IntN(len(out))
		out[idx] ^= 1 << uint(rng.IntN(8))
	case 1: // byte overwrite
		idx := rng.IntN(len(out))
		out[idx] = byte(rng.IntN(256))
	case 2: // insert 1 byte (classic length-shift mutation!)
		if len(out) < 128 {
			idx := rng.IntN(len(out) + 1)
			b := byte(rng.IntN(256))
			out = append(out[:idx], append([]byte{b}, out[idx:]...)...)
		}
	case 3: // delete 1 byte
		if len(out) > 1 {
			idx := rng.IntN(len(out))
			out = append(out[:idx], out[idx+1:]...)
		}
	case 4: // small delta on a byte
		idx := rng.IntN(len(out))
		out[idx] += byte(rng.IntN(7) - 3)
	}
	return out
}

// --- 2. Deterministic t.Target Targeted Exploration (Elite Archives + Structural Span Mutation) ---

type ChoiceStep struct {
	Min, Max int64
	Val      int64
}

type Trace []ChoiceStep

func (tr Trace) Digest() [32]byte {
	h := sha256.New()
	var buf [8]byte
	for _, s := range tr {
		binary.LittleEndian.PutUint64(buf[:], uint64(s.Val))
		_, _ = h.Write(buf[:])
	}
	var out [32]byte
	h.Sum(out[:0])
	return out
}

// TargetT supports random generation, mutated trace replay, and multi-label t.Target scoring.
type TargetT struct {
	rng     *rand.Rand
	replay  Trace
	pos     int
	rec     Trace
	targets map[string]float64
	failed  bool
}

func (t *TargetT) IntRange(minV, maxV int64) int64 {
	var v int64
	if t.pos < len(t.replay) {
		v = t.replay[t.pos].Val
		t.pos++
		if v < minV {
			v = minV
		} else if v > maxV {
			v = maxV
		}
	} else {
		span := uint64(maxV) - uint64(minV)
		if span == math.MaxUint64 {
			v = int64(t.rng.Uint64())
		} else {
			v = int64(uint64(minV) + t.rng.Uint64N(span+1))
		}
	}
	t.rec = append(t.rec, ChoiceStep{Min: minV, Max: maxV, Val: v})
	return v
}

func (t *TargetT) Target(score float64, label string) {
	if math.IsNaN(score) {
		return
	}
	if t.targets == nil {
		t.targets = make(map[string]float64)
	}
	if cur, ok := t.targets[label]; !ok || score > cur {
		t.targets[label] = score
	}
}

func (t *TargetT) Fail() { t.failed = true }

type elite struct {
	score float64
	trace Trace
}

// mutateTrace applies structural/local mutations to an elite choice trace:
// single-choice perturbation, delta step, slice insert/delete, or suffix re-roll.
func mutateTrace(rng *rand.Rand, base Trace) Trace {
	if len(base) == 0 {
		return nil
	}
	cp := slices.Clone(base)
	nMut := 1 + rng.IntN(2)
	for range nMut {
		if len(cp) == 0 {
			break
		}
		switch rng.IntN(4) {
		case 0: // local +/- delta on one choice (overflow-safe across full int64)
			idx := rng.IntN(len(cp))
			c := &cp[idx]
			span := uint64(c.Max) - uint64(c.Min)
			step := max(uint64(1), min(span/16, uint64(32)))
			mag := rng.Uint64N(step + 1)
			if rng.IntN(2) == 0 {
				// Decrease toward c.Min without signed underflow.
				headroom := uint64(c.Val) - uint64(c.Min)
				if mag > headroom {
					mag = headroom
				}
				c.Val = int64(uint64(c.Val) - mag)
			} else {
				// Increase toward c.Max without signed overflow.
				headroom := uint64(c.Max) - uint64(c.Val)
				if mag > headroom {
					mag = headroom
				}
				c.Val = int64(uint64(c.Val) + mag)
			}
		case 1: // random resample one choice (overflow-safe for span == MaxUint64)
			idx := rng.IntN(len(cp))
			c := &cp[idx]
			span := uint64(c.Max) - uint64(c.Min)
			if span == math.MaxUint64 {
				c.Val = int64(rng.Uint64())
			} else {
				c.Val = int64(uint64(c.Min) + rng.Uint64N(span+1))
			}
		case 2: // splice / truncate suffix (forces fresh exploration from a midpoint)
			idx := rng.IntN(len(cp))
			cp = cp[:idx]
		case 3: // delete one element (structural shrink-like move)
			if len(cp) > 1 {
				idx := rng.IntN(len(cp))
				cp = append(cp[:idx], cp[idx+1:]...)
			}
		}
	}
	return cp
}

type ExploreResult struct {
	Found     bool
	Trials    int
	BestScore map[string]float64
	Final     Trace
}

// RunRandom runs pure random trials (baseline) without using t.Target feedback.
func RunRandom(seed uint64, maxTrials int, prop func(*TargetT)) ExploreResult {
	rng := rand.New(rand.NewPCG(seed, seed^0x517cc1b727220a95))
	best := make(map[string]float64)
	for i := range maxTrials {
		tt := &TargetT{rng: rng}
		prop(tt)
		for k, v := range tt.targets {
			if cur, ok := best[k]; !ok || v > cur {
				best[k] = v
			}
		}
		if tt.failed {
			return ExploreResult{Found: true, Trials: i + 1, BestScore: best, Final: tt.rec}
		}
	}
	return ExploreResult{Found: false, Trials: maxTrials, BestScore: best}
}

// RunTargeted runs deterministic target-guided exploration:
//   - Maintains a per-label elite archive (top-K traces per label) so competing
//     objectives never starve each other.
//   - Interleaves fresh random draws (25%) with elite mutations (75%) + dedup
//     set so it escapes local optima and never wastes trials on duplicate traces.
func RunTargeted(seed uint64, maxTrials int, prop func(*TargetT)) ExploreResult {
	rng := rand.New(rand.NewPCG(seed, seed^0x517cc1b727220a95))
	const archiveK = 4
	archives := make(map[string][]elite)
	var labels []string
	seen := make(map[[32]byte]struct{})
	best := make(map[string]float64)

	updateArchive := func(label string, score float64, tr Trace) {
		if _, ok := archives[label]; !ok {
			labels = append(labels, label)
			slices.Sort(labels)
		}
		list := archives[label]
		list = append(list, elite{score: score, trace: slices.Clone(tr)})
		slices.SortFunc(list, func(a, b elite) int {
			if a.score > b.score {
				return -1
			}
			if a.score < b.score {
				return 1
			}
			return 0
		})
		if len(list) > archiveK {
			list = list[:archiveK]
		}
		archives[label] = list
		if cur, ok := best[label]; !ok || score > cur {
			best[label] = score
		}
	}

	for i := range maxTrials {
		var replay Trace
		if len(labels) > 0 && rng.IntN(4) != 0 {
			// Pick a label round-robin/uniformly from sorted labels (100% deterministic!).
			lbl := labels[rng.IntN(len(labels))]
			pool := archives[lbl]
			parent := pool[rng.IntN(len(pool))].trace
			// Try up to 4 mutations to avoid duplicates.
			for range 4 {
				cand := mutateTrace(rng, parent)
				if _, dup := seen[cand.Digest()]; !dup {
					replay = cand
					break
				}
			}
		}
		tt := &TargetT{rng: rng, replay: replay}
		prop(tt)
		seen[tt.rec.Digest()] = struct{}{}
		for k, v := range tt.targets {
			updateArchive(k, v, tt.rec)
		}
		if tt.failed {
			return ExploreResult{Found: true, Trials: i + 1, BestScore: best, Final: tt.rec}
		}
	}
	return ExploreResult{Found: false, Trials: maxTrials, BestScore: best}
}

// --- 3. WithSwarm() Per-Trial Subset Masking vs Uniform All-Ops ---

// RunSwarmSearch simulates a stateful op machine with N ops (many distractors)
// comparing swarm=true (per-trial random active subset of >= minActive ops) vs
// swarm=false (all ops always active).
func RunSwarmSearch(seed uint64, maxTrials, stepsPerTrial, numOps int, swarm bool, check func(ops []int) bool) (found bool, trials int) {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	active := make([]int, 0, numOps)
	seq := make([]int, stepsPerTrial)
	for i := range maxTrials {
		active = active[:0]
		if swarm && i > 0 {
			// Swarm testing (Groce et al.): pick a random non-empty subset (p=0.35 each)
			// so distractor ops get omitted on many trials!
			for op := range numOps {
				if rng.Float64() < 0.35 {
					active = append(active, op)
				}
			}
			if len(active) == 0 {
				active = append(active, rng.IntN(numOps))
			}
		} else {
			for op := range numOps {
				active = append(active, op)
			}
		}
		for s := range stepsPerTrial {
			seq[s] = active[rng.IntN(len(active))]
		}
		if check(seq) {
			return true, i + 1
		}
	}
	return false, maxTrials
}
