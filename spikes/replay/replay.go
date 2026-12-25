// Package replay spikes Assay's "assay1:..." ASSAY_REPLAY wire codec,
// conditional flate compression + decompression-bomb cap, SpanDraw FlushRepro
// IR rendering, and the complete vs. prefix strict replay state machine.
package replay

import (
	"bytes"
	"compress/flate"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"unicode/utf8"
)

const (
	TokenPrefix     = "assay1:"
	flagPrefix      = 1 << 0
	flagDeflated    = 1 << 1
	flagReserved    = ^byte(flagPrefix | flagDeflated)
	maxDecodedBytes = 1 << 20 // 1 MiB decompression-bomb cap
)

// TargetID binds an ASSAY_REPLAY token to (testNameHash, propFuncHash, callerFuncHash).
type TargetID struct {
	TestNameHash   uint64
	PropFuncHash   uint64
	CallerFuncHash uint64
}

func MakeTargetID(testName, propFunc, callerFunc string) TargetID {
	h := func(s string) uint64 {
		sum := sha256.Sum256([]byte(s))
		return binary.LittleEndian.Uint64(sum[:8])
	}
	return TargetID{
		TestNameHash:   h(testName),
		PropFuncHash:   h(propFunc),
		CallerFuncHash: h(callerFunc),
	}
}

// EventKind identifies each flat opcode in the Span-Tree Choice-IR stream.
type EventKind uint8

const (
	EvPushSpan EventKind = iota + 1
	EvPopSpan
	EvBool
	EvInt
	EvUint
	EvFloatRank
	EvChoice
	EvBytes
	EvRunes
)

type SpanKind uint8

const (
	SpanRoot SpanKind = iota + 1
	SpanDraw
	SpanBranch
	SpanCollection
	SpanElement
	SpanAction
	SpanSubslice
	SpanRecursive
)

// Event is one flat IR opcode in a recorded trial trace.
type Event struct {
	Kind     EventKind
	SpanKind SpanKind
	Tag      string
	BoolVal  bool
	IntVal   int64
	UintVal  uint64
	BytesVal []byte
	StrVal   string
}

// Token is the decoded form of an "assay1:..." replay token.
type Token struct {
	Target   TargetID
	IsPrefix bool
	Events   []Event
}

// Opcodes on the wire:
//   0x01..0x0F: PushSpan without tag (low 4 bits = SpanKind)
//   0x11..0x1F: PushSpan with tag (low 4 bits = SpanKind, followed by uvarint len + UTF-8 bytes)
//   0x20:       PopSpan
//   0x21:       Bool(false)
//   0x22:       Bool(true)
//   0x23:       Int (zigzag varint)
//   0x24:       Uint (uvarint)
//   0x25:       FloatRank (zigzag delta from 1<<63 so small floats are 2-3 bytes!)
//   0x26:       Choice (uvarint)
//   0x27:       Bytes (uvarint len + bytes)
//   0x28:       Runes (uvarint len + UTF-8 bytes)
const (
	opPopSpan    byte = 0x20
	opBoolFalse  byte = 0x21
	opBoolTrue   byte = 0x22
	opInt        byte = 0x23
	opUint       byte = 0x24
	opFloatRank  byte = 0x25
	opChoice     byte = 0x26
	opBytes      byte = 0x27
	opRunes      byte = 0x28
	floatZeroRef      = uint64(1) << 63
)

func encodeEvents(events []Event) []byte {
	var out []byte
	var tmp [10]byte
	for _, ev := range events {
		switch ev.Kind {
		case EvPushSpan:
			if ev.Tag == "" {
				out = append(out, byte(ev.SpanKind)&0x0f)
			} else {
				out = append(out, 0x10|(byte(ev.SpanKind)&0x0f))
				n := binary.PutUvarint(tmp[:], uint64(len(ev.Tag)))
				out = append(out, tmp[:n]...)
				out = append(out, ev.Tag...)
			}
		case EvPopSpan:
			out = append(out, opPopSpan)
		case EvBool:
			if ev.BoolVal {
				out = append(out, opBoolTrue)
			} else {
				out = append(out, opBoolFalse)
			}
		case EvInt:
			out = append(out, opInt)
			n := binary.PutVarint(tmp[:], ev.IntVal)
			out = append(out, tmp[:n]...)
		case EvUint:
			out = append(out, opUint)
			n := binary.PutUvarint(tmp[:], ev.UintVal)
			out = append(out, tmp[:n]...)
		case EvFloatRank:
			out = append(out, opFloatRank)
			// Encode signed delta from floatZeroRef so ranks near +/-0.0 stay small.
			delta := int64(ev.UintVal - floatZeroRef)
			n := binary.PutVarint(tmp[:], delta)
			out = append(out, tmp[:n]...)
		case EvChoice:
			out = append(out, opChoice)
			n := binary.PutUvarint(tmp[:], ev.UintVal)
			out = append(out, tmp[:n]...)
		case EvBytes:
			out = append(out, opBytes)
			n := binary.PutUvarint(tmp[:], uint64(len(ev.BytesVal)))
			out = append(out, tmp[:n]...)
			out = append(out, ev.BytesVal...)
		case EvRunes:
			out = append(out, opRunes)
			n := binary.PutUvarint(tmp[:], uint64(len(ev.StrVal)))
			out = append(out, tmp[:n]...)
			out = append(out, ev.StrVal...)
		}
	}
	return out
}

func decodeEvents(raw []byte, isPrefix bool) ([]Event, error) {
	var events []Event
	pos := 0
	depth := 0
	readUvarint := func() (uint64, error) {
		v, n := binary.Uvarint(raw[pos:])
		if n <= 0 {
			return 0, errors.New("assay replay: malformed uvarint")
		}
		pos += n
		return v, nil
	}
	readVarint := func() (int64, error) {
		v, n := binary.Varint(raw[pos:])
		if n <= 0 {
			return 0, errors.New("assay replay: malformed varint")
		}
		pos += n
		return v, nil
	}

	for pos < len(raw) {
		op := raw[pos]
		pos++
		switch {
		case op >= 0x01 && op <= 0x0f:
			sk := SpanKind(op)
			if sk < SpanRoot || sk > SpanRecursive {
				return nil, fmt.Errorf("assay replay: invalid span kind %d", sk)
			}
			depth++
			events = append(events, Event{Kind: EvPushSpan, SpanKind: sk})
		case op >= 0x11 && op <= 0x1f:
			sk := SpanKind(op & 0x0f)
			if sk < SpanRoot || sk > SpanRecursive {
				return nil, fmt.Errorf("assay replay: invalid span kind %d", sk)
			}
			l, err := readUvarint()
			if err != nil || l > uint64(len(raw)-pos) {
				return nil, errors.New("assay replay: truncated span tag")
			}
			tag := string(raw[pos : pos+int(l)])
			pos += int(l)
			if !utf8.ValidString(tag) {
				return nil, errors.New("assay replay: invalid UTF-8 in span tag")
			}
			depth++
			events = append(events, Event{Kind: EvPushSpan, SpanKind: sk, Tag: tag})
		case op == opPopSpan:
			if depth == 0 {
				return nil, errors.New("assay replay: unbalanced PopSpan")
			}
			depth--
			events = append(events, Event{Kind: EvPopSpan})
		case op == opBoolFalse:
			events = append(events, Event{Kind: EvBool, BoolVal: false})
		case op == opBoolTrue:
			events = append(events, Event{Kind: EvBool, BoolVal: true})
		case op == opInt:
			v, err := readVarint()
			if err != nil {
				return nil, err
			}
			events = append(events, Event{Kind: EvInt, IntVal: v})
		case op == opUint:
			v, err := readUvarint()
			if err != nil {
				return nil, err
			}
			events = append(events, Event{Kind: EvUint, UintVal: v})
		case op == opFloatRank:
			d, err := readVarint()
			if err != nil {
				return nil, err
			}
			events = append(events, Event{Kind: EvFloatRank, UintVal: floatZeroRef + uint64(d)})
		case op == opChoice:
			v, err := readUvarint()
			if err != nil {
				return nil, err
			}
			events = append(events, Event{Kind: EvChoice, UintVal: v})
		case op == opBytes:
			l, err := readUvarint()
			if err != nil || l > uint64(len(raw)-pos) {
				return nil, errors.New("assay replay: truncated bytes payload")
			}
			b := slices.Clone(raw[pos : pos+int(l)])
			pos += int(l)
			events = append(events, Event{Kind: EvBytes, BytesVal: b})
		case op == opRunes:
			l, err := readUvarint()
			if err != nil || l > uint64(len(raw)-pos) {
				return nil, errors.New("assay replay: truncated string payload")
			}
			s := string(raw[pos : pos+int(l)])
			pos += int(l)
			if !utf8.ValidString(s) {
				return nil, errors.New("assay replay: invalid UTF-8 in string payload")
			}
			events = append(events, Event{Kind: EvRunes, StrVal: s})
		default:
			return nil, fmt.Errorf("assay replay: unknown opcode 0x%02x", op)
		}
	}
	if !isPrefix && depth != 0 {
		return nil, fmt.Errorf("assay replay: complete token has %d unclosed spans", depth)
	}
	return events, nil
}

// EncodeToken encodes tok as "assay1:<base64url>". If allowFlate is true,
// flate compression is enabled strictly when it reduces payload byte length.
func EncodeToken(tok Token, allowFlate bool) string {
	payload := encodeEvents(tok.Events)
	var flags byte
	if tok.IsPrefix {
		flags |= flagPrefix
	}
	if allowFlate && len(payload) > 0 {
		var buf bytes.Buffer
		fw, err := flate.NewWriter(&buf, flate.BestCompression)
		if err == nil {
			_, werr := fw.Write(payload)
			cerr := fw.Close()
			if werr == nil && cerr == nil && buf.Len() < len(payload) {
				payload = buf.Bytes()
				flags |= flagDeflated
			}
		}
	}

	// Header: 1B flags + 3*8B target hashes = 25B.
	// (We also measure 3*4B = 12B compact hashes in tests!)
	frame := make([]byte, 25+len(payload))
	frame[0] = flags
	binary.LittleEndian.PutUint64(frame[1:9], tok.Target.TestNameHash)
	binary.LittleEndian.PutUint64(frame[9:17], tok.Target.PropFuncHash)
	binary.LittleEndian.PutUint64(frame[17:25], tok.Target.CallerFuncHash)
	copy(frame[25:], payload)

	return TokenPrefix + base64.RawURLEncoding.EncodeToString(frame)
}

// DecodeToken parses and validates an "assay1:..." replay token with strict
// version, reserved-bit, decompression-bomb, and UTF-8 checks.
func DecodeToken(s string) (Token, error) {
	if !strings.HasPrefix(s, TokenPrefix) {
		return Token{}, fmt.Errorf("assay replay: missing %q prefix", TokenPrefix)
	}
	frame, err := base64.RawURLEncoding.Strict().DecodeString(s[len(TokenPrefix):])
	if err != nil {
		return Token{}, fmt.Errorf("assay replay: invalid base64url: %w", err)
	}
	if len(frame) < 25 {
		return Token{}, errors.New("assay replay: truncated header")
	}
	flags := frame[0]
	if flags&flagReserved != 0 {
		return Token{}, fmt.Errorf("assay replay: unsupported flag bits 0x%02x", flags&flagReserved)
	}
	tok := Token{
		IsPrefix: flags&flagPrefix != 0,
		Target: TargetID{
			TestNameHash:   binary.LittleEndian.Uint64(frame[1:9]),
			PropFuncHash:   binary.LittleEndian.Uint64(frame[9:17]),
			CallerFuncHash: binary.LittleEndian.Uint64(frame[17:25]),
		},
	}
	payload := frame[25:]
	if flags&flagDeflated != 0 {
		// bytes.NewReader implements io.ByteReader, so flate.NewReader does not
		// over-read; br.Len() > 0 after EOF catches trailing garbage cleanly!
		br := bytes.NewReader(payload)
		fr := flate.NewReader(br)
		defer fr.Close()
		limited := io.LimitReader(fr, maxDecodedBytes+1)
		dec, err := io.ReadAll(limited)
		if err != nil {
			return Token{}, fmt.Errorf("assay replay: flate decode error: %w", err)
		}
		if len(dec) > maxDecodedBytes {
			return Token{}, errors.New("assay replay: decoded token exceeds safety cap")
		}
		if br.Len() != 0 {
			return Token{}, fmt.Errorf("assay replay: %d trailing bytes after flate stream", br.Len())
		}
		payload = dec
	}
	evs, err := decodeEvents(payload, tok.IsPrefix)
	if err != nil {
		return Token{}, err
	}
	tok.Events = evs
	return tok, nil
}

// RenderFlushSummary renders a human-readable summary directly from SpanDraw
// and Choice-IR primitives (zero Go-value capture or boxing on normal trials).
func RenderFlushSummary(events []Event) string {
	var sb strings.Builder
	depth := 0
	inTopDraw := false
	drawLabel := ""
	var drawVals []string

	flushDraw := func() {
		if !inTopDraw {
			return
		}
		fmt.Fprintf(&sb, "draw %s = %s\n", drawLabel, strings.Join(drawVals, ", "))
		inTopDraw = false
		drawLabel = ""
		drawVals = nil
	}

	for _, ev := range events {
		switch ev.Kind {
		case EvPushSpan:
			if depth == 0 && ev.SpanKind == SpanDraw {
				inTopDraw = true
				drawLabel = ev.Tag
				drawVals = nil
			}
			depth++
		case EvPopSpan:
			depth--
			if depth == 0 && inTopDraw {
				flushDraw()
			}
		case EvBool:
			if inTopDraw {
				drawVals = append(drawVals, fmt.Sprintf("%t", ev.BoolVal))
			}
		case EvInt:
			if inTopDraw {
				drawVals = append(drawVals, fmt.Sprintf("%d", ev.IntVal))
			}
		case EvUint:
			if inTopDraw {
				drawVals = append(drawVals, fmt.Sprintf("%d", ev.UintVal))
			}
		case EvFloatRank:
			if inTopDraw {
				drawVals = append(drawVals, fmt.Sprintf("floatRank#%d", ev.UintVal))
			}
		case EvChoice:
			if inTopDraw {
				drawVals = append(drawVals, fmt.Sprintf("arm#%d", ev.UintVal))
			}
		case EvBytes:
			if inTopDraw {
				drawVals = append(drawVals, fmt.Sprintf("%x", ev.BytesVal))
			}
		case EvRunes:
			if inTopDraw {
				drawVals = append(drawVals, fmt.Sprintf("%q", ev.StrVal))
			}
		}
	}
	// If FlushRepro fired mid-draw, flush partial draw cleanly.
	flushDraw()
	return sb.String()
}

// --- Complete vs. Prefix Strict Replay State Machine ---

type Outcome uint8

const (
	OutcomePass Outcome = iota
	OutcomeFail
	OutcomeReplayError // strict divergence / target mismatch / premature exit
)

func (o Outcome) String() string {
	switch o {
	case OutcomePass:
		return "PASS"
	case OutcomeFail:
		return "FAIL"
	case OutcomeReplayError:
		return "REPLAY_ERROR"
	default:
		return "UNKNOWN"
	}
}

type RunResult struct {
	Outcome     Outcome
	Message     string
	Recorded    []Event
	IsPrefix    bool
	FlushOutput string
}

type abortFatal struct{}
type abortDiscard struct{ reason string }
type abortReplayErr struct{ msg string }

// T spikes recording + strict ASSAY_REPLAY (complete & prefix) + FlushRepro.
type T struct {
	target TargetID
	rng    *rand.Rand

	// Recording:
	rec []Event

	// Replay mode:
	replaying bool
	isPrefix  bool
	tape      []Event
	cursor    int
	pastEOF   bool // true once prefix tape has been consumed verbatim!

	// Status:
	failed    bool
	failMsg   string
	discarded bool
	cleanups  []func()

	flushBuf strings.Builder
}

func (t *T) checkPrefixEOF() {
	if t.replaying && t.isPrefix && !t.pastEOF && t.cursor == len(t.tape) {
		t.pastEOF = true
	}
}

func (t *T) PushSpan(kind SpanKind, tag string) {
	if t.replaying {
		t.checkPrefixEOF()
		if !t.pastEOF {
			if t.cursor >= len(t.tape) {
				panic(abortReplayErr{"draw/span past complete token EOF"})
			}
			ev := t.tape[t.cursor]
			if ev.Kind != EvPushSpan || ev.SpanKind != kind || ev.Tag != tag {
				panic(abortReplayErr{fmt.Sprintf("span mismatch at %d: tape=(%v,%v,%q) got=(PushSpan,%v,%q)",
					t.cursor, ev.Kind, ev.SpanKind, ev.Tag, kind, tag)})
			}
			t.cursor++
			t.checkPrefixEOF()
		}
	}
	t.rec = append(t.rec, Event{Kind: EvPushSpan, SpanKind: kind, Tag: tag})
}

func (t *T) PopSpan() {
	if t.replaying {
		t.checkPrefixEOF()
		if !t.pastEOF {
			if t.cursor >= len(t.tape) {
				panic(abortReplayErr{"PopSpan past complete token EOF"})
			}
			ev := t.tape[t.cursor]
			if ev.Kind != EvPopSpan {
				panic(abortReplayErr{fmt.Sprintf("expected PopSpan at %d, got %v", t.cursor, ev.Kind)})
			}
			t.cursor++
			t.checkPrefixEOF()
		}
	}
	t.rec = append(t.rec, Event{Kind: EvPopSpan})
}

// DrawInt records PushSpan/PopSpan strictly on normal completion (NEVER via defer),
// so Fatal/Discard/panic unwinding never emits synthetic trailing PopSpan events into
// prefix tokens.
func (t *T) DrawInt(label string, minV, maxV int64) int64 {
	if label != "" {
		t.PushSpan(SpanDraw, label)
	}
	var v int64
	if t.replaying {
		t.checkPrefixEOF()
		if !t.pastEOF {
			if t.cursor >= len(t.tape) {
				panic(abortReplayErr{"Int draw past complete token EOF"})
			}
			ev := t.tape[t.cursor]
			if ev.Kind != EvInt {
				panic(abortReplayErr{fmt.Sprintf("type mismatch at %d: tape=%v want=Int", t.cursor, ev.Kind)})
			}
			if ev.IntVal < minV || ev.IntVal > maxV {
				panic(abortReplayErr{fmt.Sprintf("domain mismatch at %d: %d outside [%d,%d]", t.cursor, ev.IntVal, minV, maxV)})
			}
			v = ev.IntVal
			t.cursor++
			t.checkPrefixEOF()
		} else {
			// Post-EOF prefix continuation: seeded PRNG (no ChoiceTree!).
			span := uint64(maxV) - uint64(minV)
			if span == math.MaxUint64 {
				v = int64(t.rng.Uint64())
			} else {
				v = int64(uint64(minV) + t.rng.Uint64N(span+1))
			}
		}
	} else {
		span := uint64(maxV) - uint64(minV)
		if span == math.MaxUint64 {
			v = int64(t.rng.Uint64())
		} else {
			v = int64(uint64(minV) + t.rng.Uint64N(span+1))
		}
	}
	t.rec = append(t.rec, Event{Kind: EvInt, IntVal: v})
	if label != "" {
		t.PopSpan()
	}
	return v
}

func (t *T) DrawString(label string, minLen, maxLen int, alph []rune) string {
	if label != "" {
		t.PushSpan(SpanDraw, label)
	}
	var s string
	if t.replaying {
		t.checkPrefixEOF()
		if !t.pastEOF {
			if t.cursor >= len(t.tape) {
				panic(abortReplayErr{"String draw past complete token EOF"})
			}
			ev := t.tape[t.cursor]
			if ev.Kind != EvRunes {
				panic(abortReplayErr{fmt.Sprintf("type mismatch at %d: tape=%v want=Runes", t.cursor, ev.Kind)})
			}
			n := utf8.RuneCountInString(ev.StrVal)
			if n < minLen || n > maxLen {
				panic(abortReplayErr{fmt.Sprintf("string len %d outside [%d,%d]", n, minLen, maxLen)})
			}
			if len(alph) > 0 {
				for _, r := range ev.StrVal {
					if !slices.Contains(alph, r) {
						panic(abortReplayErr{fmt.Sprintf("rune %U outside configured alphabet", r)})
					}
				}
			}
			s = ev.StrVal
			t.cursor++
			t.checkPrefixEOF()
		} else {
			s = t.randString(minLen, maxLen, alph)
		}
	} else {
		s = t.randString(minLen, maxLen, alph)
	}
	t.rec = append(t.rec, Event{Kind: EvRunes, StrVal: s})
	if label != "" {
		t.PopSpan()
	}
	return s
}

func (t *T) randString(minLen, maxLen int, alph []rune) string {
	n := minLen
	if maxLen > minLen {
		n = minLen + t.rng.IntN(maxLen-minLen+1)
	}
	rs := make([]rune, n)
	for i := range rs {
		if len(alph) > 0 {
			rs[i] = alph[t.rng.IntN(len(alph))]
		} else {
			rs[i] = rune('a' + t.rng.IntN(26))
		}
	}
	return string(rs)
}

// DrawFilteredInt models Filter four-mode behavior:
//   - Recording or prefix post-EOF: bounded span-rewinding local retries (no ChoiceTree in replay!).
//   - Strict replay during recorded prefix / complete tape: immediate t.Discard on rejection!
func (t *T) DrawFilteredInt(label string, minV, maxV int64, pred func(int64) bool) int64 {
	if label != "" {
		t.PushSpan(SpanDraw, label)
	}
	t.checkPrefixEOF()
	if t.replaying && !t.pastEOF {
		v := t.DrawInt("", minV, maxV)
		if !pred(v) {
			t.Discard("filter rejected during strict replay")
		}
		if label != "" {
			t.PopSpan()
		}
		return v
	}
	const retryCap = 16
	for range retryCap {
		mark := len(t.rec)
		v := t.DrawInt("", minV, maxV)
		if pred(v) {
			if label != "" {
				t.PopSpan()
			}
			return v
		}
		t.rec = t.rec[:mark] // span rewind!
	}
	t.Discard("filter retry cap exceeded")
	return 0
}

func (t *T) Errorf(f string, args ...any) {
	if !t.failed {
		t.failed = true
		t.failMsg = fmt.Sprintf(f, args...)
	}
}

func (t *T) Fatalf(f string, args ...any) {
	t.Errorf(f, args...)
	panic(abortFatal{})
}

func (t *T) Discard(reason string) {
	t.discarded = true
	panic(abortDiscard{reason: reason})
}

func (t *T) Cleanup(fn func()) {
	t.cleanups = append(t.cleanups, fn)
}

func (t *T) FlushRepro() {
	tok := EncodeToken(Token{
		Target:   t.target,
		IsPrefix: true,
		Events:   t.rec,
	}, true)
	fmt.Fprintf(&t.flushBuf, "ASSAY_REPLAY=%q\n%s", tok, RenderFlushSummary(t.rec))
}

func (t *T) runCleanups() (earlyAbort bool, replayErr string) {
	for len(t.cleanups) > 0 {
		fn := t.cleanups[len(t.cleanups)-1]
		t.cleanups = t.cleanups[:len(t.cleanups)-1]
		func() {
			defer func() {
				if r := recover(); r != nil {
					switch e := r.(type) {
					case abortFatal:
						earlyAbort = true
					case abortDiscard:
						earlyAbort = true
					case abortReplayErr:
						replayErr = e.msg
					default:
						t.Errorf("panic in cleanup: %v", r)
						earlyAbort = true
					}
				}
			}()
			fn()
		}()
	}
	return earlyAbort, replayErr
}

// RecordTrial runs one trial from seed and returns its recorded token (complete vs. prefix).
func RecordTrial(target TargetID, seed uint64, prop func(*T)) (RunResult, string) {
	tt := &T{
		target: target,
		rng:    rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15)),
	}
	earlyAbort := false
	func() {
		defer func() {
			if r := recover(); r != nil {
				switch r.(type) {
				case abortFatal:
					earlyAbort = true
				case abortDiscard:
					earlyAbort = true
				default:
					tt.Errorf("panic: %v", r)
					earlyAbort = true
				}
			}
			cAbort, _ := tt.runCleanups()
			if cAbort {
				earlyAbort = true
			}
		}()
		prop(tt)
	}()

	// Any early abort (Fatal, Discard, panic, or cleanup abort) emits a prefix
	// token; normal completion (even with non-fatal Errorf) emits a complete token.
	res := RunResult{
		Recorded:    tt.rec,
		IsPrefix:    earlyAbort,
		FlushOutput: tt.flushBuf.String(),
	}
	if tt.failed {
		res.Outcome = OutcomeFail
		res.Message = tt.failMsg
	} else {
		res.Outcome = OutcomePass
	}
	tok := EncodeToken(Token{
		Target:   target,
		IsPrefix: earlyAbort,
		Events:   tt.rec,
	}, true)
	return res, tok
}

// ReplayToken runs strict ASSAY_REPLAY enforcing complete and prefix EOF rules.
func ReplayToken(target TargetID, postEOFSeed uint64, tokenStr string, prop func(*T)) RunResult {
	tok, err := DecodeToken(tokenStr)
	if err != nil {
		return RunResult{Outcome: OutcomeReplayError, Message: err.Error()}
	}
	if tok.Target != target {
		return RunResult{Outcome: OutcomeReplayError, Message: "assay replay: token target mismatch (use t.Run for distinct Checks)"}
	}

	tt := &T{
		target:    target,
		rng:       rand.New(rand.NewPCG(postEOFSeed, postEOFSeed^0x517cc1b727220a95)),
		replaying: true,
		isPrefix:  tok.IsPrefix,
		tape:      tok.Events,
	}
	// If prefix tape is empty (0 events before abort/FlushRepro), we are already at EOF!
	tt.checkPrefixEOF()

	var replayErr string
	abortedDiscard := false
	func() {
		defer func() {
			if r := recover(); r != nil {
				switch e := r.(type) {
				case abortFatal:
					// Failure recorded in tt.failed.
				case abortDiscard:
					abortedDiscard = true
				case abortReplayErr:
					replayErr = e.msg
				default:
					tt.Errorf("panic: %v", r)
				}
			}
			_, cRepErr := tt.runCleanups()
			if replayErr == "" && cRepErr != "" {
				replayErr = cRepErr
			}
		}()
		prop(tt)
	}()

	// 1. Strict replay divergence always fails loud.
	if replayErr != "" {
		return RunResult{Outcome: OutcomeReplayError, Message: replayErr}
	}
	// 2. Any failure/panic recorded takes precedence over discard/EOF (Fail/Panic > Discard > Pass).
	if tt.failed {
		return RunResult{Outcome: OutcomeFail, Message: tt.failMsg}
	}
	// 3. Check Discard semantics!
	if abortedDiscard || tt.discarded {
		if !tok.IsPrefix {
			return RunResult{Outcome: OutcomeReplayError, Message: "assay replay: complete token hit t.Discard"}
		}
		// For prefix tokens, t.Discard fails loud only while recorded prefix events
		// remain unconsumed; at or after prefix EOF it returns cleanly as PASS.
		if tt.cursor < len(tt.tape) {
			return RunResult{Outcome: OutcomeReplayError, Message: fmt.Sprintf("assay replay: prefix token discarded early at %d/%d", tt.cursor, len(tt.tape))}
		}
		return RunResult{Outcome: OutcomePass}
	}
	// 4. Normal non-failing return: check for unconsumed surplus events!
	if tt.cursor < len(tt.tape) {
		return RunResult{
			Outcome: OutcomeReplayError,
			Message: fmt.Sprintf("assay replay: non-failing premature exit with %d unconsumed events", len(tt.tape)-tt.cursor),
		}
	}
	return RunResult{Outcome: OutcomePass}
}
