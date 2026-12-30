package ir

import (
	"bytes"
	"compress/flate"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"io"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Replay wire protocol constants ("assay1:...").
const (
	TokenPrefix          = "assay1:"
	MinHeaderSize        = 10      // 1B flags + 8B EnclosingFuncHash + >=1B TestName length uvarint
	MaxDecompressedBytes = 1 << 20 // 1 MiB compression threshold and bomb cap

	flagPrefix   byte = 1 << 0
	flagDeflated byte = 1 << 1
	flagReserved byte = ^byte(flagPrefix | flagDeflated)

	opPopSpan   byte = 0x20
	opBoolFalse byte = 0x21
	opBoolTrue  byte = 0x22
	opInt       byte = 0x23
	opUint      byte = 0x24
	opFloat32   byte = 0x25
	opChoice    byte = 0x26
	opBytes     byte = 0x27
	opRunes     byte = 0x28
	opFloat64   byte = 0x29
)

// DecodeErrorKind classifies replay token decoding failures as constant
// sentinel values without requiring package-level var declarations.
type DecodeErrorKind string

const (
	ErrBadPrefix        DecodeErrorKind = "missing assay1: prefix"
	ErrBadBase64        DecodeErrorKind = "invalid unpadded base64url encoding"
	ErrTruncatedHeader  DecodeErrorKind = "truncated token header"
	ErrReservedFlags    DecodeErrorKind = "non-zero reserved header flags"
	ErrDecompress       DecodeErrorKind = "invalid flate payload"
	ErrDecompressLimit  DecodeErrorKind = "decompressed payload exceeds 1 MiB limit"
	ErrTrailingBytes    DecodeErrorKind = "trailing bytes after flate stream"
	ErrUnknownOpcode    DecodeErrorKind = "unknown choice opcode"
	ErrInvalidSpanKind  DecodeErrorKind = "invalid wire span kind"
	ErrEmptySpanTag     DecodeErrorKind = "zero-length tagged span"
	ErrInvalidVarint    DecodeErrorKind = "malformed or non-canonical varint"
	ErrTruncatedPayload DecodeErrorKind = "truncated opcode payload"
	ErrNonCanonicalNaN  DecodeErrorKind = "non-canonical IEEE-754 NaN payload"
	ErrInvalidUTF8      DecodeErrorKind = "invalid UTF-8 payload"
	ErrUnbalancedPop    DecodeErrorKind = "unbalanced PopSpan"
	ErrUnclosedSpans    DecodeErrorKind = "complete token has unclosed spans"
)

// Error implements error for constant DecodeErrorKind sentinels.
func (k DecodeErrorKind) Error() string { return string(k) }

// DecodeError carries structured coordinates for an "assay1:..." wire decode failure.
type DecodeError struct {
	Kind   DecodeErrorKind
	Offset int      // byte offset inside decoded opcode stream, or -1 for framing/header errors
	Opcode byte     // offending opcode byte when relevant
	Span   SpanKind // offending span kind when relevant
	Depth  int      // remaining unclosed span count for ErrUnclosedSpans
}

// Error projects Kind and structured coordinates deterministically.
func (e *DecodeError) Error() string {
	var b strings.Builder
	b.WriteString("assay replay: ")
	b.WriteString(string(e.Kind))
	if e.Offset >= 0 {
		b.WriteString(" at offset ")
		b.WriteString(strconv.Itoa(e.Offset))
	}
	switch e.Kind {
	case ErrUnknownOpcode:
		b.WriteString(" (opcode 0x")
		if e.Opcode < 0x10 {
			b.WriteByte('0')
		}
		b.WriteString(strconv.FormatUint(uint64(e.Opcode), 16))
		b.WriteByte(')')
	case ErrInvalidSpanKind:
		b.WriteString(" (span ")
		b.WriteString(strconv.Itoa(int(e.Span)))
		b.WriteByte(')')
	case ErrUnclosedSpans:
		b.WriteString(" (")
		b.WriteString(strconv.Itoa(e.Depth))
		b.WriteString(" open)")
	}
	return b.String()
}

// Is supports errors.Is(err, Err...) matching against DecodeErrorKind sentinels.
func (e *DecodeError) Is(target error) bool {
	return target == e.Kind
}

// Token is the decoded form of an "assay1:..." replay token.
type Token struct {
	Target   TargetID
	IsPrefix bool
	Events   []Event
}

func encodeEvents(events []Event) []byte {
	out := make([]byte, 0, len(events)*4)
	var tmp [binary.MaxVarintLen64]byte
	for _, ev := range events {
		switch ev.Kind {
		case EvPushSpan:
			if !ev.SpanKind.IsWire() {
				panic("assay/ir: cannot encode non-wire span kind")
			}
			if ev.Tag == "" {
				out = append(out, byte(ev.SpanKind))
			} else {
				if !utf8.ValidString(ev.Tag) {
					panic("assay/ir: cannot encode invalid UTF-8 span tag")
				}
				out = append(out, 0x10|byte(ev.SpanKind))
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
		case EvFloat32:
			out = append(out, opFloat32)
			u := uint32(ev.UintVal)
			if isNaN32Bits(u) {
				u = CanonicalNaN32Bits
			}
			out = binary.LittleEndian.AppendUint32(out, u)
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
			if !utf8.ValidString(ev.StrVal) {
				panic("assay/ir: cannot encode invalid UTF-8 runes payload")
			}
			out = append(out, opRunes)
			n := binary.PutUvarint(tmp[:], uint64(len(ev.StrVal)))
			out = append(out, tmp[:n]...)
			out = append(out, ev.StrVal...)
		case EvFloat64:
			out = append(out, opFloat64)
			u := ev.UintVal
			if isNaN64Bits(u) {
				u = CanonicalNaN64Bits
			}
			out = binary.LittleEndian.AppendUint64(out, u)
		default:
			panic("assay/ir: cannot encode unknown event kind")
		}
	}
	return out
}

func decodeCanonicalUvarint(raw []byte, pos int) (val uint64, next int, truncated bool, ok bool) {
	v, n := binary.Uvarint(raw[pos:])
	if n == 0 {
		return 0, pos, true, false
	}
	if n < 0 || (n > 1 && raw[pos+n-1] == 0x00) {
		return 0, pos, false, false
	}
	return v, pos + n, false, true
}

func readCanonicalUvarint(raw []byte, pos int) (uint64, int, error) {
	v, next, _, ok := decodeCanonicalUvarint(raw, pos)
	if !ok {
		return 0, pos, &DecodeError{Kind: ErrInvalidVarint, Offset: pos}
	}
	return v, next, nil
}

func readCanonicalVarint(raw []byte, pos int) (int64, int, error) {
	ux, next, err := readCanonicalUvarint(raw, pos)
	if err != nil {
		return 0, pos, err
	}
	x := int64(ux >> 1)
	if ux&1 != 0 {
		x = ^x
	}
	return x, next, nil
}

func decodeEvents(raw []byte, isPrefix bool) ([]Event, error) {
	events := make([]Event, 0, min(len(raw)/2, 1024))
	pos := 0
	depth := 0

	for pos < len(raw) {
		opOff := pos
		op := raw[pos]
		pos++
		switch {
		case op >= 0x01 && op <= 0x0f:
			sk := SpanKind(op)
			if !sk.IsWire() {
				return nil, &DecodeError{Kind: ErrInvalidSpanKind, Offset: opOff, Opcode: op, Span: sk}
			}
			depth++
			events = append(events, Event{Kind: EvPushSpan, SpanKind: sk})
		case op >= 0x10 && op <= 0x1f:
			sk := SpanKind(op & 0x0f)
			if !sk.IsWire() {
				return nil, &DecodeError{Kind: ErrInvalidSpanKind, Offset: opOff, Opcode: op, Span: sk}
			}
			l, next, err := readCanonicalUvarint(raw, pos)
			if err != nil {
				return nil, err
			}
			pos = next
			if l == 0 {
				return nil, &DecodeError{Kind: ErrEmptySpanTag, Offset: opOff, Opcode: op, Span: sk}
			}
			if l > uint64(len(raw)-pos) {
				return nil, &DecodeError{Kind: ErrTruncatedPayload, Offset: opOff, Opcode: op}
			}
			tagBytes := raw[pos : pos+int(l)]
			if !utf8.Valid(tagBytes) {
				return nil, &DecodeError{Kind: ErrInvalidUTF8, Offset: pos, Opcode: op}
			}
			pos += int(l)
			depth++
			events = append(events, Event{Kind: EvPushSpan, SpanKind: sk, Tag: string(tagBytes)})
		case op == opPopSpan:
			if depth == 0 {
				return nil, &DecodeError{Kind: ErrUnbalancedPop, Offset: opOff, Opcode: op}
			}
			depth--
			events = append(events, Event{Kind: EvPopSpan})
		case op == opBoolFalse:
			events = append(events, Event{Kind: EvBool, BoolVal: false})
		case op == opBoolTrue:
			events = append(events, Event{Kind: EvBool, BoolVal: true})
		case op == opInt:
			v, next, err := readCanonicalVarint(raw, pos)
			if err != nil {
				return nil, err
			}
			pos = next
			events = append(events, Event{Kind: EvInt, IntVal: v})
		case op == opUint:
			v, next, err := readCanonicalUvarint(raw, pos)
			if err != nil {
				return nil, err
			}
			pos = next
			events = append(events, Event{Kind: EvUint, UintVal: v})
		case op == opFloat32:
			if len(raw)-pos < 4 {
				return nil, &DecodeError{Kind: ErrTruncatedPayload, Offset: opOff, Opcode: op}
			}
			u := binary.LittleEndian.Uint32(raw[pos : pos+4])
			if !IsCanonicalFloat32Bits(u) {
				return nil, &DecodeError{Kind: ErrNonCanonicalNaN, Offset: opOff, Opcode: op}
			}
			pos += 4
			events = append(events, Event{Kind: EvFloat32, UintVal: uint64(u)})
		case op == opChoice:
			v, next, err := readCanonicalUvarint(raw, pos)
			if err != nil {
				return nil, err
			}
			pos = next
			events = append(events, Event{Kind: EvChoice, UintVal: v})
		case op == opBytes:
			l, next, err := readCanonicalUvarint(raw, pos)
			if err != nil {
				return nil, err
			}
			pos = next
			if l > uint64(len(raw)-pos) {
				return nil, &DecodeError{Kind: ErrTruncatedPayload, Offset: opOff, Opcode: op}
			}
			b := slices.Clone(raw[pos : pos+int(l)])
			pos += int(l)
			events = append(events, Event{Kind: EvBytes, BytesVal: b})
		case op == opRunes:
			l, next, err := readCanonicalUvarint(raw, pos)
			if err != nil {
				return nil, err
			}
			pos = next
			if l > uint64(len(raw)-pos) {
				return nil, &DecodeError{Kind: ErrTruncatedPayload, Offset: opOff, Opcode: op}
			}
			strBytes := raw[pos : pos+int(l)]
			if !utf8.Valid(strBytes) {
				return nil, &DecodeError{Kind: ErrInvalidUTF8, Offset: pos, Opcode: op}
			}
			pos += int(l)
			events = append(events, Event{Kind: EvRunes, StrVal: string(strBytes)})
		case op == opFloat64:
			if len(raw)-pos < 8 {
				return nil, &DecodeError{Kind: ErrTruncatedPayload, Offset: opOff, Opcode: op}
			}
			u := binary.LittleEndian.Uint64(raw[pos : pos+8])
			if !IsCanonicalFloat64Bits(u) {
				return nil, &DecodeError{Kind: ErrNonCanonicalNaN, Offset: opOff, Opcode: op}
			}
			pos += 8
			events = append(events, Event{Kind: EvFloat64, UintVal: u})
		default:
			return nil, &DecodeError{Kind: ErrUnknownOpcode, Offset: opOff, Opcode: op}
		}
	}
	if !isPrefix && depth != 0 {
		return nil, &DecodeError{Kind: ErrUnclosedSpans, Offset: len(raw), Depth: depth}
	}
	return events, nil
}

// EncodeToken encodes tok into its canonical "assay1:<base64url>" wire form.
// Raw compress/flate is enabled strictly when the uncompressed opcode stream
// is at most 1 MiB and compression strictly reduces payload byte length.
func EncodeToken(tok Token) string {
	if !utf8.ValidString(tok.Target.TestName) {
		panic("assay/ir: cannot encode invalid UTF-8 test name")
	}
	payload := encodeEvents(tok.Events)
	var flags byte
	if tok.IsPrefix {
		flags |= flagPrefix
	}
	wirePayload := payload
	if len(payload) > 0 && len(payload) <= MaxDecompressedBytes {
		var buf bytes.Buffer
		fw, _ := flate.NewWriter(&buf, flate.BestCompression)
		_, _ = fw.Write(payload)
		_ = fw.Close()
		if buf.Len() < len(payload) {
			flags |= flagDeflated
			wirePayload = buf.Bytes()
		}
	}

	var lenBuf [binary.MaxVarintLen64]byte
	lenN := binary.PutUvarint(lenBuf[:], uint64(len(tok.Target.TestName)))
	hdrLen := 9 + lenN + len(tok.Target.TestName)
	raw := make([]byte, hdrLen+len(wirePayload))
	raw[0] = flags
	binary.LittleEndian.PutUint64(raw[1:9], tok.Target.EnclosingFuncHash)
	copy(raw[9:9+lenN], lenBuf[:lenN])
	copy(raw[9+lenN:hdrLen], tok.Target.TestName)
	copy(raw[hdrLen:], wirePayload)

	var out strings.Builder
	out.Grow(len(TokenPrefix) + base64.RawURLEncoding.EncodedLen(len(raw)))
	out.WriteString(TokenPrefix)
	out.WriteString(base64.RawURLEncoding.EncodeToString(raw))
	return out.String()
}

// DecodeToken strictly parses and validates an "assay1:<base64url>" replay token.
func DecodeToken(s string) (Token, error) {
	if !strings.HasPrefix(s, TokenPrefix) {
		return Token{}, &DecodeError{Kind: ErrBadPrefix, Offset: -1}
	}
	body := s[len(TokenPrefix):]
	// base64.RawURLEncoding.Strict() still ignores CR and LF, so refuse them explicitly.
	if strings.ContainsAny(body, "\r\n") {
		return Token{}, &DecodeError{Kind: ErrBadBase64, Offset: -1}
	}
	raw, err := base64.RawURLEncoding.Strict().DecodeString(body)
	if err != nil {
		return Token{}, &DecodeError{Kind: ErrBadBase64, Offset: -1}
	}
	if len(raw) < MinHeaderSize {
		return Token{}, &DecodeError{Kind: ErrTruncatedHeader, Offset: -1}
	}
	flags := raw[0]
	if flags&flagReserved != 0 {
		return Token{}, &DecodeError{Kind: ErrReservedFlags, Offset: -1}
	}
	enclosingHash := binary.LittleEndian.Uint64(raw[1:9])
	nameLen, nameStart, truncatedVarint, ok := decodeCanonicalUvarint(raw, 9)
	if !ok {
		if truncatedVarint {
			return Token{}, &DecodeError{Kind: ErrTruncatedHeader, Offset: -1}
		}
		return Token{}, &DecodeError{Kind: ErrInvalidVarint, Offset: -1}
	}
	if nameLen > uint64(len(raw)-nameStart) {
		return Token{}, &DecodeError{Kind: ErrTruncatedHeader, Offset: -1}
	}
	nameEnd := nameStart + int(nameLen)
	nameBytes := raw[nameStart:nameEnd]
	if !utf8.Valid(nameBytes) {
		return Token{}, &DecodeError{Kind: ErrInvalidUTF8, Offset: -1}
	}
	tok := Token{
		Target: TargetID{
			EnclosingFuncHash: enclosingHash,
			TestName:          string(nameBytes),
		},
		IsPrefix: flags&flagPrefix != 0,
	}
	payload := raw[nameEnd:]
	if flags&flagDeflated != 0 {
		br := bytes.NewReader(payload)
		fr := flate.NewReader(br)
		decompressed, rerr := io.ReadAll(io.LimitReader(fr, MaxDecompressedBytes+1))
		if rerr != nil {
			_ = fr.Close()
			return Token{}, &DecodeError{Kind: ErrDecompress, Offset: -1}
		}
		if len(decompressed) > MaxDecompressedBytes {
			_ = fr.Close()
			return Token{}, &DecodeError{Kind: ErrDecompressLimit, Offset: -1}
		}
		// io.ReadAll already confirmed io.EOF on fr, so Close cannot fail here.
		_ = fr.Close()
		if br.Len() != 0 {
			return Token{}, &DecodeError{Kind: ErrTrailingBytes, Offset: -1}
		}
		payload = decompressed
	}
	events, derr := decodeEvents(payload, tok.IsPrefix)
	if derr != nil {
		return Token{}, derr
	}
	tok.Events = events
	return tok, nil
}

func scanActionOp(events []Event, actionPushIdx int) (string, int) {
	relDepth := 2
	for j := actionPushIdx + 1; j < len(events); j++ {
		ev := events[j]
		switch ev.Kind {
		case EvPushSpan:
			if relDepth == 2 && ev.SpanKind == SpanBranch {
				return ev.Tag, -1
			}
			relDepth++
		case EvPopSpan:
			relDepth--
			if relDepth < 2 {
				return "", -1
			}
		case EvChoice:
			if relDepth == 2 {
				return strconv.FormatUint(ev.UintVal, 10), j
			}
		}
	}
	return "", -1
}

// FormatTapeSummary renders depth-0 SpanDraw frames and depth-0 SpanCollection
// Driver SpanAction step frames directly from the Choice-IR stream for
// crash-surviving FlushRepro output without requiring Go value capture.
func FormatTapeSummary(events []Event) string {
	var b strings.Builder
	depth := 0
	drawDepth := -1
	inRootCol := false
	actionDepth := -1
	opChoiceIdx := -1
	drawIdx := 0
	stepIdx := 0
	valCount := 0
	wroteLine := false

	startDraw := func(tag string) {
		if wroteLine {
			b.WriteByte('\n')
		}
		wroteLine = true
		b.WriteString("draw ")
		if tag != "" {
			b.WriteString(tag)
		} else {
			b.WriteByte('#')
			b.WriteString(strconv.Itoa(drawIdx))
		}
		b.WriteString(" = ")
		drawIdx++
		valCount = 0
	}

	startAction := func(opStr string) {
		if wroteLine {
			b.WriteByte('\n')
		}
		wroteLine = true
		b.WriteString("step #")
		b.WriteString(strconv.Itoa(stepIdx))
		if opStr != "" {
			b.WriteString(" (op ")
			b.WriteString(opStr)
			b.WriteByte(')')
		}
		stepIdx++
		valCount = 0
	}

	writePrimitive := func(idx int, ev Event) {
		if (drawDepth < 0 && actionDepth < 0) || ev.Kind < EvBool || ev.Kind > EvRunes {
			return
		}
		if actionDepth > 0 {
			if idx == opChoiceIdx {
				return
			}
			if valCount == 0 {
				b.WriteString(" = ")
			} else {
				b.WriteString(", ")
			}
		} else if valCount > 0 {
			b.WriteString(", ")
		}
		valCount++
		switch ev.Kind {
		case EvBool:
			b.WriteString(strconv.FormatBool(ev.BoolVal))
		case EvInt:
			b.WriteString(strconv.FormatInt(ev.IntVal, 10))
		case EvUint:
			b.WriteString(strconv.FormatUint(ev.UintVal, 10))
		case EvFloat32:
			f := math.Float32frombits(uint32(ev.UintVal))
			b.WriteString(strconv.FormatFloat(float64(f), 'g', -1, 32))
		case EvFloat64:
			f := math.Float64frombits(ev.UintVal)
			b.WriteString(strconv.FormatFloat(f, 'g', -1, 64))
		case EvChoice:
			b.WriteString("arm#")
			b.WriteString(strconv.FormatUint(ev.UintVal, 10))
		case EvBytes:
			b.WriteString("0x")
			b.WriteString(hex.EncodeToString(ev.BytesVal))
		case EvRunes:
			b.WriteString(strconv.Quote(ev.StrVal))
		}
	}

	for i, ev := range events {
		switch ev.Kind {
		case EvPushSpan:
			if depth == 0 {
				switch ev.SpanKind {
				case SpanDraw:
					drawDepth = 1
					startDraw(ev.Tag)
				case SpanCollection:
					inRootCol = true
					stepIdx = 0
				}
			} else if depth == 1 && inRootCol && ev.SpanKind == SpanAction {
				var opStr string
				opStr, opChoiceIdx = scanActionOp(events, i)
				actionDepth = 2
				startAction(opStr)
			}
			depth++
		case EvPopSpan:
			if depth > 0 {
				switch {
				case depth == drawDepth:
					if valCount == 0 {
						b.WriteString("<singleton>")
					}
					drawDepth = -1
				case depth == actionDepth:
					actionDepth = -1
				case depth == 1 && inRootCol:
					inRootCol = false
				}
				depth--
			}
		default:
			writePrimitive(i, ev)
		}
	}
	if drawDepth > 0 && valCount == 0 {
		b.WriteString("<in-progress>")
	} else if actionDepth > 0 && valCount == 0 {
		b.WriteString(" = <in-progress>")
	}
	return b.String()
}
