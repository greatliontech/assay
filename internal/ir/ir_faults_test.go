package ir

import (
	"bytes"
	"compress/flate"
	"encoding/base64"
	"encoding/binary"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"
	"unicode"
	"unicode/utf8"
)

// Closed 1-to-1 per-emitter fault matrix for DecodeToken and wire codec.

func rawWireHeaderAndPayload(flags byte, enclosingHash uint64, lenVarint []byte, testName []byte, payload []byte) string {
	raw := make([]byte, 0, 9+len(lenVarint)+len(testName)+len(payload))
	raw = append(raw, flags)
	raw = binary.LittleEndian.AppendUint64(raw, enclosingHash)
	raw = append(raw, lenVarint...)
	raw = append(raw, testName...)
	raw = append(raw, payload...)
	return TokenPrefix + base64.RawURLEncoding.EncodeToString(raw)
}

func rawWireToken(flags byte, target TargetID, payload []byte) string {
	var lenBuf [binary.MaxVarintLen64]byte
	n := binary.PutUvarint(lenBuf[:], uint64(len(target.TestName)))
	return rawWireHeaderAndPayload(flags, target.EnclosingFuncHash, lenBuf[:n], []byte(target.TestName), payload)
}

func deflateBytes(src []byte) []byte {
	var buf bytes.Buffer
	fw, err := flate.NewWriter(&buf, flate.BestCompression)
	if err != nil {
		panic(err)
	}
	_, _ = fw.Write(src)
	_ = fw.Close()
	return buf.Bytes()
}

func TestDecodeTokenFaultMatrix(t *testing.T) {
	target := MakeTargetID("TestFaults/sub", "pkg.TestFaults.func1")
	validTok := Token{
		Target: target,
		Events: []Event{
			PushSpanEvent(SpanDraw, "a"),
			BoolEvent(true),
			PopSpanEvent(),
		},
	}
	validEncoded := EncodeToken(validTok)
	_ = checkedTokenCodec(t, validTok)

	// Paired positive header boundary controls:
	// 1. Minimal 10-byte token (empty TestName == "", 0 events) MUST succeed.
	emptyNameTok := Token{Target: MakeTargetID("", "pkg.TestMin")}
	if dec := checkedTokenCodec(t, emptyNameTok); dec.Target != emptyNameTok.Target || len(dec.Events) != 0 {
		t.Fatalf("minimal 10-byte empty-TestName control failed: dec=%+v", dec)
	}
	// 2. Multi-byte canonical uvarint TestName length (128 bytes -> [0x80, 0x01]) MUST succeed.
	longNameTok := Token{Target: MakeTargetID(strings.Repeat("x", 128), "pkg.TestLong")}
	if dec := checkedTokenCodec(t, longNameTok); dec.Target != longNameTok.Target {
		t.Fatalf("128-byte TestName multi-byte uvarint control failed: dec=%+v", dec)
	}

	// 3. Upper wire SpanKind boundary (SpanPermSlice = 8): both untagged 0x08 and tagged 0x18 MUST succeed.
	permBoundaryEvents := []Event{
		PushSpanEvent(SpanPermSlice, ""),
		PopSpanEvent(),
		PushSpanEvent(SpanPermSlice, "P"),
		PopSpanEvent(),
	}
	permRawTok := rawWireToken(0, target, []byte{0x08, opPopSpan, 0x18, 0x01, 'P', opPopSpan})
	if decPerm, err := DecodeToken(permRawTok); err != nil || !EqualEvents(decPerm.Events, permBoundaryEvents) {
		t.Fatalf("SpanPermSlice (0x08/0x18) positive boundary control failed: err=%v dec=%+v", err, decPerm)
	}
	_ = checkedTokenCodec(t, Token{Target: target, Events: permBoundaryEvents})

	// Build a valid deflated stream for trailing-byte and bomb controls.
	smallDeflated := deflateBytes([]byte{opBoolTrue, opBoolFalse})
	validDeflatedTok := rawWireToken(flagDeflated, target, smallDeflated)
	if _, err := DecodeToken(validDeflatedTok); err != nil {
		t.Fatalf("valid deflated control failed: %v", err)
	}

	// Bomb payload: MaxDecompressedBytes + 1 bytes of Bool(true) compresses tiny (< 2 KiB).
	bombSrc := bytes.Repeat([]byte{opBoolTrue}, MaxDecompressedBytes+1)
	bombDeflated := deflateBytes(bombSrc)
	// Exact 1 MiB deflated payload must PASS (paired positive boundary control).
	exact1MiBSrc := bytes.Repeat([]byte{opBoolTrue}, MaxDecompressedBytes)
	exact1MiBDeflated := deflateBytes(exact1MiBSrc)
	if got, err := DecodeToken(rawWireToken(flagDeflated, target, exact1MiBDeflated)); err != nil || len(got.Events) != MaxDecompressedBytes {
		t.Fatalf("exact 1 MiB deflated control failed: err=%v len=%d", err, len(got.Events))
	}

	cases := []struct {
		name       string
		token      string
		wantKind   DecodeErrorKind
		wantOffset int
		wantOpcode byte
		wantSpan   SpanKind
		wantDepth  int
	}{
		{
			name:       "bad_prefix",
			token:      "assay2:" + validEncoded[len(TokenPrefix):],
			wantKind:   ErrBadPrefix,
			wantOffset: -1,
		},
		{
			name:       "bad_base64_padded",
			token:      validEncoded + "=",
			wantKind:   ErrBadBase64,
			wantOffset: -1,
		},
		{
			// 10-byte minimal raw header encodes to 14 base64url chars (14*6=84 bits, 4 trailing pad bits).
			// Setting low pad bits non-zero ('B' = 1 instead of 'A' = 0) MUST be refused by Strict().
			name:       "bad_base64_noncanonical_pad_bits",
			token:      TokenPrefix + strings.Repeat("A", 13) + "B",
			wantKind:   ErrBadBase64,
			wantOffset: -1,
		},
		{
			name:       "bad_base64_embedded_LF",
			token:      validEncoded[:12] + "\n" + validEncoded[12:],
			wantKind:   ErrBadBase64,
			wantOffset: -1,
		},
		{
			name:       "bad_base64_embedded_CR",
			token:      validEncoded[:12] + "\r" + validEncoded[12:],
			wantKind:   ErrBadBase64,
			wantOffset: -1,
		},
		{
			name:       "truncated_header_below_10_bytes",
			token:      TokenPrefix + base64.RawURLEncoding.EncodeToString(make([]byte, MinHeaderSize-1)),
			wantKind:   ErrTruncatedHeader,
			wantOffset: -1,
		},
		{
			// 9-byte header with reserved flag bit set must still report ErrTruncatedHeader before flag check.
			name: "truncated_header_9_bytes_precedes_reserved_flags",
			token: func() string {
				b := make([]byte, MinHeaderSize-1)
				b[0] = 0x04
				return TokenPrefix + base64.RawURLEncoding.EncodeToString(b)
			}(),
			wantKind:   ErrTruncatedHeader,
			wantOffset: -1,
		},
		{
			name:       "truncated_header_unterminated_name_varint",
			token:      rawWireHeaderAndPayload(0, target.EnclosingFuncHash, []byte{0x80}, nil, nil),
			wantKind:   ErrTruncatedHeader,
			wantOffset: -1,
		},
		{
			name:       "header_overlong_zero_name_varint",
			token:      rawWireHeaderAndPayload(0, target.EnclosingFuncHash, []byte{0x80, 0x00}, nil, nil),
			wantKind:   ErrInvalidVarint,
			wantOffset: -1,
		},
		{
			name:       "header_overlong_nonzero_name_varint",
			token:      rawWireHeaderAndPayload(0, target.EnclosingFuncHash, []byte{0x81, 0x00}, []byte{'a'}, nil),
			wantKind:   ErrInvalidVarint,
			wantOffset: -1,
		},
		{
			name:       "header_overlong_3byte_name_varint",
			token:      rawWireHeaderAndPayload(0, target.EnclosingFuncHash, []byte{0x81, 0x80, 0x00}, []byte{'a'}, nil),
			wantKind:   ErrInvalidVarint,
			wantOffset: -1,
		},
		{
			name:       "header_overflow_10byte_b2_name_varint",
			token:      rawWireHeaderAndPayload(0, target.EnclosingFuncHash, []byte{0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02}, nil, nil),
			wantKind:   ErrInvalidVarint,
			wantOffset: -1,
		},
		{
			name:       "header_overflow_11byte_name_varint",
			token:      rawWireHeaderAndPayload(0, target.EnclosingFuncHash, []byte{0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01}, nil, nil),
			wantKind:   ErrInvalidVarint,
			wantOffset: -1,
		},
		{
			name:       "truncated_header_name_bytes_short_by_1",
			token:      rawWireHeaderAndPayload(0, target.EnclosingFuncHash, []byte{0x05}, []byte("abcd"), nil),
			wantKind:   ErrTruncatedHeader,
			wantOffset: -1,
		},
		{
			// 32-bit GOARCH=386 truncation guard: nameLen = (1<<32) + 1 must NOT wrap int(nameLen) to 1.
			name: "truncated_header_name_32bit_overflow_len",
			token: func() string {
				var lb [binary.MaxVarintLen64]byte
				n := binary.PutUvarint(lb[:], (uint64(1)<<32)+1)
				return rawWireHeaderAndPayload(0, target.EnclosingFuncHash, lb[:n], []byte("a"), nil)
			}(),
			wantKind:   ErrTruncatedHeader,
			wantOffset: -1,
		},
		{
			name:       "header_invalid_utf8_test_name",
			token:      rawWireHeaderAndPayload(0, target.EnclosingFuncHash, []byte{0x02}, []byte{0xff, 0xfe}, nil),
			wantKind:   ErrInvalidUTF8,
			wantOffset: -1,
		},
		{
			name:       "reserved_flags_bit2",
			token:      rawWireToken(1<<2, target, nil),
			wantKind:   ErrReservedFlags,
			wantOffset: -1,
		},
		{
			name:       "reserved_flags_bit3",
			token:      rawWireToken(1<<3, target, nil),
			wantKind:   ErrReservedFlags,
			wantOffset: -1,
		},
		{
			name:       "reserved_flags_bit4",
			token:      rawWireToken(1<<4, target, nil),
			wantKind:   ErrReservedFlags,
			wantOffset: -1,
		},
		{
			name:       "reserved_flags_bit5",
			token:      rawWireToken(1<<5, target, nil),
			wantKind:   ErrReservedFlags,
			wantOffset: -1,
		},
		{
			name:       "reserved_flags_bit6",
			token:      rawWireToken(1<<6, target, nil),
			wantKind:   ErrReservedFlags,
			wantOffset: -1,
		},
		{
			name:       "reserved_flags_bit7",
			token:      rawWireToken(1<<7, target, nil),
			wantKind:   ErrReservedFlags,
			wantOffset: -1,
		},
		{
			name:       "corrupt_flate",
			token:      rawWireToken(flagDeflated, target, []byte{0xff, 0xff, 0xff}),
			wantKind:   ErrDecompress,
			wantOffset: -1,
		},
		{
			name:       "flate_bomb_over_1MiB",
			token:      rawWireToken(flagDeflated, target, bombDeflated),
			wantKind:   ErrDecompressLimit,
			wantOffset: -1,
		},
		{
			name:       "flate_trailing_1_byte",
			token:      rawWireToken(flagDeflated, target, append(slices.Clone(smallDeflated), 0x00)),
			wantKind:   ErrTrailingBytes,
			wantOffset: -1,
		},
		{
			name:       "flate_trailing_many_bytes",
			token:      rawWireToken(flagDeflated, target, append(slices.Clone(smallDeflated), 0xde, 0xad, 0xbe, 0xef)),
			wantKind:   ErrTrailingBytes,
			wantOffset: -1,
		},
		{
			name:       "unknown_opcode_0x00",
			token:      rawWireToken(0, target, []byte{0x00}),
			wantKind:   ErrUnknownOpcode,
			wantOffset: 0,
			wantOpcode: 0x00,
		},
		{
			name:       "unknown_opcode_0x2a",
			token:      rawWireToken(0, target, []byte{opBoolTrue, 0x2a}),
			wantKind:   ErrUnknownOpcode,
			wantOffset: 1,
			wantOpcode: 0x2a,
		},
		{
			name:       "invalid_untagged_span_kind_9",
			token:      rawWireToken(0, target, []byte{0x09}),
			wantKind:   ErrInvalidSpanKind,
			wantOffset: 0,
			wantOpcode: 0x09,
			wantSpan:   SpanKind(9),
		},
		{
			name:       "invalid_untagged_span_kind_15",
			token:      rawWireToken(0, target, []byte{0x0f}),
			wantKind:   ErrInvalidSpanKind,
			wantOffset: 0,
			wantOpcode: 0x0f,
			wantSpan:   SpanKind(15),
		},
		{
			name:       "invalid_tagged_span_kind_0",
			token:      rawWireToken(0, target, []byte{0x10, 0x01, 'a'}),
			wantKind:   ErrInvalidSpanKind,
			wantOffset: 0,
			wantOpcode: 0x10,
			wantSpan:   SpanRoot,
		},
		{
			name:       "invalid_tagged_span_kind_9",
			token:      rawWireToken(0, target, []byte{0x19, 0x01, 'a'}),
			wantKind:   ErrInvalidSpanKind,
			wantOffset: 0,
			wantOpcode: 0x19,
			wantSpan:   SpanKind(9),
		},
		{
			name:       "invalid_tagged_span_kind_15",
			token:      rawWireToken(0, target, []byte{0x1f, 0x01, 'a'}),
			wantKind:   ErrInvalidSpanKind,
			wantOffset: 0,
			wantOpcode: 0x1f,
			wantSpan:   SpanKind(15),
		},
		{
			name:       "empty_tagged_span",
			token:      rawWireToken(0, target, []byte{0x11, 0x00}),
			wantKind:   ErrEmptySpanTag,
			wantOffset: 0,
			wantOpcode: 0x11,
			wantSpan:   SpanDraw,
		},
		{
			name:       "empty_tagged_span_perm_slice",
			token:      rawWireToken(0, target, []byte{0x18, 0x00}),
			wantKind:   ErrEmptySpanTag,
			wantOffset: 0,
			wantOpcode: 0x18,
			wantSpan:   SpanPermSlice,
		},
		{
			name:       "overlong_uvarint_uint",
			token:      rawWireToken(0, target, []byte{opUint, 0x80, 0x00}),
			wantKind:   ErrInvalidVarint,
			wantOffset: 1,
		},
		{
			name:       "overlong_3byte_uvarint_uint_offset2",
			token:      rawWireToken(0, target, []byte{opBoolTrue, opUint, 0x81, 0x80, 0x00}),
			wantKind:   ErrInvalidVarint,
			wantOffset: 2,
		},
		{
			name:       "overlong_varint_int",
			token:      rawWireToken(0, target, []byte{opInt, 0x80, 0x00}),
			wantKind:   ErrInvalidVarint,
			wantOffset: 1,
		},
		{
			name:       "overlong_3byte_varint_int_offset2",
			token:      rawWireToken(0, target, []byte{opBoolTrue, opInt, 0x82, 0x80, 0x00}),
			wantKind:   ErrInvalidVarint,
			wantOffset: 2,
		},
		{
			name:       "overflow_10byte_b2_uvarint",
			token:      rawWireToken(0, target, []byte{opChoice, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02}),
			wantKind:   ErrInvalidVarint,
			wantOffset: 1,
		},
		{
			name:       "overflow_11byte_uvarint",
			token:      rawWireToken(0, target, []byte{opChoice, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01}),
			wantKind:   ErrInvalidVarint,
			wantOffset: 1,
		},
		{
			name:       "truncated_varint_tag",
			token:      rawWireToken(0, target, []byte{0x11, 0x80}),
			wantKind:   ErrInvalidVarint,
			wantOffset: 1,
		},
		{
			name:       "truncated_varint_bytes_len",
			token:      rawWireToken(0, target, []byte{opBytes, 0x80}),
			wantKind:   ErrInvalidVarint,
			wantOffset: 1,
		},
		{
			name:       "truncated_varint_runes_len",
			token:      rawWireToken(0, target, []byte{opRunes, 0x80}),
			wantKind:   ErrInvalidVarint,
			wantOffset: 1,
		},
		{
			name:       "truncated_span_tag_payload",
			token:      rawWireToken(0, target, []byte{0x11, 0x05, 'a', 'b'}),
			wantKind:   ErrTruncatedPayload,
			wantOffset: 0,
			wantOpcode: 0x11,
		},
		{
			name:       "truncated_float32",
			token:      rawWireToken(0, target, []byte{opFloat32, 0x01, 0x02, 0x03}),
			wantKind:   ErrTruncatedPayload,
			wantOffset: 0,
			wantOpcode: opFloat32,
		},
		{
			name:       "truncated_float64",
			token:      rawWireToken(0, target, []byte{opFloat64, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07}),
			wantKind:   ErrTruncatedPayload,
			wantOffset: 0,
			wantOpcode: opFloat64,
		},
		{
			name:       "truncated_bytes_payload",
			token:      rawWireToken(0, target, []byte{opBytes, 0x03, 0xaa}),
			wantKind:   ErrTruncatedPayload,
			wantOffset: 0,
			wantOpcode: opBytes,
		},
		{
			name:       "truncated_runes_payload",
			token:      rawWireToken(0, target, []byte{opRunes, 0x03, 'a'}),
			wantKind:   ErrTruncatedPayload,
			wantOffset: 0,
			wantOpcode: opRunes,
		},
		{
			name:       "non_canonical_nan_float32",
			token:      rawWireToken(0, target, []byte{opFloat32, 0x01, 0x00, 0xc0, 0x7f}),
			wantKind:   ErrNonCanonicalNaN,
			wantOffset: 0,
			wantOpcode: opFloat32,
		},
		{
			name:       "non_canonical_neg_nan_float64",
			token:      rawWireToken(0, target, []byte{opFloat64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf8, 0xff}),
			wantKind:   ErrNonCanonicalNaN,
			wantOffset: 0,
			wantOpcode: opFloat64,
		},
		{
			name:       "invalid_utf8_span_tag",
			token:      rawWireToken(0, target, []byte{0x11, 0x02, 0xff, 0xfe}),
			wantKind:   ErrInvalidUTF8,
			wantOffset: 2,
			wantOpcode: 0x11,
		},
		{
			name:       "invalid_utf8_runes_payload",
			token:      rawWireToken(0, target, []byte{opRunes, 0x02, 0xc0, 0xaf}),
			wantKind:   ErrInvalidUTF8,
			wantOffset: 2,
			wantOpcode: opRunes,
		},
		{
			name:       "unbalanced_pop",
			token:      rawWireToken(0, target, []byte{opPopSpan}),
			wantKind:   ErrUnbalancedPop,
			wantOffset: 0,
			wantOpcode: opPopSpan,
		},
		{
			name:       "complete_token_unclosed_1_span",
			token:      rawWireToken(0, target, []byte{0x01}),
			wantKind:   ErrUnclosedSpans,
			wantOffset: 1,
			wantDepth:  1,
		},
		{
			name:       "complete_token_unclosed_spans",
			token:      rawWireToken(0, target, []byte{0x01, 0x02}),
			wantKind:   ErrUnclosedSpans,
			wantOffset: 2,
			wantDepth:  2,
		},
	}

	emptyHdrRaw, err := base64.RawURLEncoding.Strict().DecodeString(rawWireToken(0, target, nil)[len(TokenPrefix):])
	if err != nil {
		t.Fatalf("emptyHdrRaw decode failed: %v", err)
	}
	hdrLen := len(emptyHdrRaw)

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			checkedMalformedTokenRejected(t, tc.token, tc.wantKind, tc.wantOffset, tc.wantOpcode, tc.wantSpan, tc.wantDepth)

			// For every opcode-stream fault (wantOffset >= 0), prepend a 1-byte valid opcode
			// (opBoolTrue) so non-zero Offset propagation is verified across every emitter.
			if tc.wantOffset >= 0 {
				origRaw, rerr := base64.RawURLEncoding.Strict().DecodeString(tc.token[len(TokenPrefix):])
				if rerr != nil {
					t.Fatalf("origRaw base64 decode failed: %v", rerr)
				}
				shiftedPayload := append([]byte{opBoolTrue}, origRaw[hdrLen:]...)
				shiftedTok := rawWireToken(0, target, shiftedPayload)
				checkedMalformedTokenRejected(t, shiftedTok, tc.wantKind, tc.wantOffset+1, tc.wantOpcode, tc.wantSpan, tc.wantDepth)
			}
		})
	}
}

func TestEncodeTokenFlateGateOver1MiB(t *testing.T) {
	// Raw flate is enabled strictly when uncompressed opcode stream <= 1 MiB
	// AND compressed < uncompressed.
	target := MakeTargetID("TestBig", "pkg.TestBig")

	// Exact 1 MiB compressible stream MUST set bit 1 and round-trip cleanly.
	exactEvents := slices.Repeat([]Event{BoolEvent(true)}, MaxDecompressedBytes)
	exactTok := Token{Target: target, Events: exactEvents}
	exactEnc := EncodeToken(exactTok)
	exactRaw, err := base64.RawURLEncoding.Strict().DecodeString(exactEnc[len(TokenPrefix):])
	if err != nil {
		t.Fatalf("exact 1 MiB base64 decode failed: %v", err)
	}
	if exactRaw[0]&flagDeflated == 0 {
		t.Fatalf("EncodeToken failed to deflate exact 1 MiB compressible payload")
	}
	if dec := checkedTokenCodec(t, exactTok); len(dec.Events) != MaxDecompressedBytes {
		t.Fatalf("DecodeToken rejected exact 1 MiB token: len=%d", len(dec.Events))
	}

	// Exact 1 MiB + 1 byte compressible stream MUST NOT set bit 1 so DecodeToken accepts it.
	overEvents := slices.Repeat([]Event{BoolEvent(true)}, MaxDecompressedBytes+1)
	overTok := Token{Target: target, Events: overEvents}
	overEnc := EncodeToken(overTok)
	overRaw, err := base64.RawURLEncoding.Strict().DecodeString(overEnc[len(TokenPrefix):])
	if err != nil {
		t.Fatalf("1 MiB + 1 base64 decode failed: %v", err)
	}
	if overRaw[0]&flagDeflated != 0 {
		t.Fatalf("EncodeToken set flagDeflated on 1 MiB + 1 payload")
	}
	if dec := checkedTokenCodec(t, overTok); len(dec.Events) != len(overEvents) {
		t.Fatalf("DecodeToken rejected 1 MiB + 1 uncompressed token: len=%d", len(dec.Events))
	}

	// Strict `<` compression boundary: construct a payload whose flate.BestCompression
	// output length equals its raw encoded opcode stream length verbatim, verifying
	// EncodeToken leaves flagDeflated clear.
	var tieEvents []Event
	var tiePayload []byte
	for rep := 1; rep <= 16 && tieEvents == nil; rep++ {
		for distinct := 4; distinct <= 16; distinct++ {
			buf := make([]byte, 0, distinct+rep)
			for i := range distinct {
				buf = append(buf, byte('A'+i))
			}
			for range rep {
				buf = append(buf, 'Z')
			}
			evs := []Event{BytesEvent(buf)}
			rawEv := encodeEvents(evs)
			if len(deflateBytes(rawEv)) == len(rawEv) {
				tieEvents = evs
				tiePayload = rawEv
				break
			}
		}
	}
	if tieEvents == nil {
		t.Fatalf("failed to find equal-length flate tie control")
	}
	tieTok := Token{Target: target, Events: tieEvents}
	tieEnc := EncodeToken(tieTok)
	tieRaw, err := base64.RawURLEncoding.Strict().DecodeString(tieEnc[len(TokenPrefix):])
	if err != nil {
		t.Fatalf("tie base64 decode failed: %v", err)
	}
	if tieRaw[0]&flagDeflated != 0 {
		t.Fatalf("EncodeToken set flagDeflated when len(compressed) == len(raw) (%d bytes)", len(tiePayload))
	}
	if decTie := checkedTokenCodec(t, tieTok); !EqualEvents(decTie.Events, tieEvents) {
		t.Fatalf("DecodeToken failed on tie control")
	}
}

func TestDecodeErrorFormatting(t *testing.T) {
	// Dedicated unit test for DecodeError.Error() and DecodeErrorKind.Error().
	if got := ErrBadPrefix.Error(); got != "missing assay1: prefix" {
		t.Fatalf("ErrBadPrefix.Error() = %q", got)
	}
	cases := []struct {
		err  *DecodeError
		want string
	}{
		{
			err:  &DecodeError{Kind: ErrBadPrefix, Offset: -1},
			want: "assay replay: missing assay1: prefix",
		},
		{
			err:  &DecodeError{Kind: ErrUnknownOpcode, Offset: 0, Opcode: 0x0f},
			want: "assay replay: unknown choice opcode at offset 0 (opcode 0x0f)",
		},
		{
			err:  &DecodeError{Kind: ErrUnknownOpcode, Offset: 0, Opcode: 0x10},
			want: "assay replay: unknown choice opcode at offset 0 (opcode 0x10)",
		},
		{
			err:  &DecodeError{Kind: ErrUnknownOpcode, Offset: 3, Opcode: 0x09},
			want: "assay replay: unknown choice opcode at offset 3 (opcode 0x09)",
		},
		{
			err:  &DecodeError{Kind: ErrUnknownOpcode, Offset: 5, Opcode: 0x2a},
			want: "assay replay: unknown choice opcode at offset 5 (opcode 0x2a)",
		},
		{
			err:  &DecodeError{Kind: ErrInvalidSpanKind, Offset: 1, Span: SpanKind(9)},
			want: "assay replay: invalid wire span kind at offset 1 (span 9)",
		},
		{
			err:  &DecodeError{Kind: ErrUnclosedSpans, Offset: 4, Depth: 2},
			want: "assay replay: complete token has unclosed spans at offset 4 (2 open)",
		},
	}
	for _, tc := range cases {
		if got := tc.err.Error(); got != tc.want {
			t.Errorf("Error() = %q, want %q", got, tc.want)
		}
		if !strings.HasPrefix(tc.err.Error(), "assay replay: ") {
			t.Errorf("unexpected prefix: %q", tc.err.Error())
		}
	}
}

func TestTryFromRuneTablesAndParseASCIIUint64FaultMatrix(t *testing.T) {
	// Paired valid control for TryFromRuneTables.
	validRT := &unicode.RangeTable{R16: []unicode.Range16{{Lo: 'a', Hi: 'c', Stride: 1}}}
	if alpha, errMsg := TryFromRuneTables(validRT); errMsg != "" || alpha.Len() != 3 {
		t.Fatalf("valid TryFromRuneTables control failed: len=%d errMsg=%q", alpha.Len(), errMsg)
	}

	runeFaults := []struct {
		name       string
		tables     []*unicode.RangeTable
		wantSuffix string
	}{
		{
			name:       "no_tables",
			tables:     nil,
			wantSuffix: "RuneTable requires at least one RangeTable",
		},
		{
			name:       "nil_first_table",
			tables:     []*unicode.RangeTable{nil},
			wantSuffix: "RuneTable received nil RangeTable",
		},
		{
			name:       "nil_second_table",
			tables:     []*unicode.RangeTable{validRT, nil},
			wantSuffix: "RuneTable received nil RangeTable",
		},
		{
			name:       "r16_stride_zero",
			tables:     []*unicode.RangeTable{{R16: []unicode.Range16{{Lo: 'a', Hi: 'z', Stride: 0}}}},
			wantSuffix: "RuneTable received Range16 with Stride == 0",
		},
		{
			name:       "r16_inverted_stride_zero",
			tables:     []*unicode.RangeTable{{R16: []unicode.Range16{{Lo: 'z', Hi: 'a', Stride: 0}}}},
			wantSuffix: "RuneTable received Range16 with Stride == 0",
		},
		{
			name:       "r32_stride_zero",
			tables:     []*unicode.RangeTable{{R32: []unicode.Range32{{Lo: 0x10000, Hi: 0x10010, Stride: 0}}}},
			wantSuffix: "RuneTable received Range32 with Stride == 0",
		},
		{
			name:       "r32_inverted_stride_zero",
			tables:     []*unicode.RangeTable{{R32: []unicode.Range32{{Lo: 0x10010, Hi: 0x10000, Stride: 0}}}},
			wantSuffix: "RuneTable received Range32 with Stride == 0",
		},
		{
			name:       "empty_table_struct",
			tables:     []*unicode.RangeTable{{}},
			wantSuffix: "RuneTable produced empty legal scalar union",
		},
		{
			name:       "empty_union_surrogates_interval",
			tables:     []*unicode.RangeTable{{R16: []unicode.Range16{{Lo: 0xD800, Hi: 0xDFFF, Stride: 1}}}},
			wantSuffix: "RuneTable produced empty legal scalar union",
		},
		{
			name:       "empty_union_above_max_scalar",
			tables:     []*unicode.RangeTable{{R32: []unicode.Range32{{Lo: 0x110000, Hi: 0x110010, Stride: 1}}}},
			wantSuffix: "RuneTable produced empty legal scalar union",
		},
		{
			name:       "empty_union_surrogates_bitset",
			tables:     []*unicode.RangeTable{{R16: []unicode.Range16{{Lo: 0xD801, Hi: 0xE000, Stride: 4}}}},
			wantSuffix: "RuneTable produced empty legal scalar union",
		},
	}
	for _, tc := range runeFaults {
		t.Run(tc.name, func(t *testing.T) {
			alpha, errMsg := TryFromRuneTables(tc.tables...)
			if errMsg != tc.wantSuffix {
				t.Fatalf("TryFromRuneTables errMsg = %q, want %q", errMsg, tc.wantSuffix)
			}
			if !reflect.DeepEqual(alpha, RuneAlphabet{}) {
				t.Fatalf("TryFromRuneTables returned non-zero alphabet on error: %+v", alpha)
			}
		})
	}

	// Paired valid control for ParseASCIIUint64.
	if got, ok := ParseASCIIUint64("18446744073709551615"); !ok || got != ^uint64(0) {
		t.Fatalf("valid ParseASCIIUint64 control failed: (%d, %v)", got, ok)
	}

	badUintInputs := []string{
		"",
		"/0",
		"0/",
		":0",
		"9:",
		"+1",
		"-1",
		"+0",
		"-0",
		" 1",
		"1 ",
		"\t1",
		"\n1",
		"1_000",
		"0x10",
		"1a",
		"١",
		"18446744073709551616",
		"18446744073709551619",
		"18446744073709551620",
		"184467440737095516150",
		"99999999999999999999",
	}
	for _, bad := range badUintInputs {
		if got, ok := ParseASCIIUint64(bad); ok || got != 0 {
			t.Fatalf("ParseASCIIUint64(%q) = (%d, %v), want (0, false)", bad, got, ok)
		}
	}
}

func TestRuneRangeAlphabetFaultMatrix(t *testing.T) {
	// Paired valid boundary controls across Unicode scalar endpoints and surrogate seam.
	for _, vc := range []struct {
		lo      rune
		hi      rune
		wantLen uint64
	}{
		{lo: 0x0000, hi: 0x0000, wantLen: 1},
		{lo: 0xD7FF, hi: 0xD7FF, wantLen: 1},
		{lo: 0xE000, hi: 0xE000, wantLen: 1},
		{lo: 0xD7FF, hi: 0xE000, wantLen: 2},
		{lo: utf8.MaxRune, hi: utf8.MaxRune, wantLen: 1},
	} {
		if alpha := RuneRangeAlphabet(vc.lo, vc.hi); alpha.Len() != vc.wantLen {
			t.Fatalf("valid RuneRangeAlphabet(%U, %U).Len() = %d, want %d", vc.lo, vc.hi, alpha.Len(), vc.wantLen)
		}
	}

	const wantPanic = "assay/ir: RuneRange requires valid Unicode scalar bounds lo <= hi"
	faults := []struct {
		name string
		lo   rune
		hi   rune
	}{
		{name: "negative_lo_minus_one", lo: -1, hi: 'z'},
		{name: "negative_lo_min_int32", lo: math.MinInt32, hi: 0},
		{name: "negative_both", lo: -5, hi: -1},
		{name: "hi_above_max_rune", lo: 'a', hi: utf8.MaxRune + 1},
		{name: "hi_max_int32", lo: 0, hi: math.MaxInt32},
		{name: "both_above_max_rune", lo: utf8.MaxRune + 1, hi: utf8.MaxRune + 2},
		{name: "surrogate_lo_low_edge", lo: 0xD800, hi: 0xE000},
		{name: "surrogate_lo_mid", lo: 0xDBFF, hi: 0xE000},
		{name: "surrogate_lo_high_edge", lo: 0xDFFF, hi: 0xE000},
		{name: "surrogate_hi_low_edge", lo: 0xD7FF, hi: 0xD800},
		{name: "surrogate_hi_mid", lo: 0xD7FF, hi: 0xDC00},
		{name: "surrogate_hi_high_edge", lo: 0xD7FF, hi: 0xDFFF},
		{name: "surrogate_singleton", lo: 0xD800, hi: 0xD800},
		{name: "surrogate_span", lo: 0xD800, hi: 0xDFFF},
		{name: "inverted_ascii", lo: 'b', hi: 'a'},
		{name: "inverted_across_surrogates", lo: 0xE000, hi: 0xD7FF},
		{name: "inverted_extremes", lo: utf8.MaxRune, hi: 0x0000},
	}
	for _, tc := range faults {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				rec := recover()
				if rec != wantPanic {
					t.Fatalf("RuneRangeAlphabet(0x%x, 0x%x) panic = %v, want %q", tc.lo, tc.hi, rec, wantPanic)
				}
			}()
			_ = RuneRangeAlphabet(tc.lo, tc.hi)
		})
	}
}

func TestFloatBitsRankAndClampFaultMatrix(t *testing.T) {
	// Paired valid controls across 32-bit and 64-bit widths.
	max32, _ := FloatMaxRank(32, 0)
	max64, _ := FloatMaxRank(64, 0)
	posZ32, _ := FloatPosZeroRank(32, 0)
	posZ64, _ := FloatPosZeroRank(64, 0)
	if r, ok := FloatBitsToRank(32, 0, 0); !ok || r != posZ32 {
		t.Fatalf("valid FloatBitsToRank(32, 0, 0) = (%d, %v), want (%d, true)", r, ok, posZ32)
	}
	if r, ok := FloatBitsToRank(64, 0, 0); !ok || r != posZ64 {
		t.Fatalf("valid FloatBitsToRank(64, 0, 0) = (%d, %v), want (%d, true)", r, ok, posZ64)
	}
	if u, ok := RankToFloatBits(32, max32, 0); !ok || u != uint64(f32MaxFinite) {
		t.Fatalf("valid RankToFloatBits(32, max32, 0) = (0x%x, %v), want (0x%x, true)", u, ok, f32MaxFinite)
	}
	if u, ok := RankToFloatBits(64, max64, 0); !ok || u != f64MaxFinite {
		t.Fatalf("valid RankToFloatBits(64, max64, 0) = (0x%x, %v), want (0x%x, true)", u, ok, f64MaxFinite)
	}
	if r, ok := ClampFloatBitsToRank(32, 0, 0, max32, 0); !ok || r != posZ32 {
		t.Fatalf("valid ClampFloatBitsToRank(32) = (%d, %v), want (%d, true)", r, ok, posZ32)
	}
	if r, ok := ClampFloatBitsToRank(64, 0, 0, max64, 0); !ok || r != posZ64 {
		t.Fatalf("valid ClampFloatBitsToRank(64) = (%d, %v), want (%d, true)", r, ok, posZ64)
	}

	// Unsupported widths rejected across all three width-unified helpers.
	for _, badBits := range []uint8{0, 8, 16, 31, 33, 63, 65, 128, 255} {
		if r, ok := FloatBitsToRank(badBits, 0, 0); ok || r != 0 {
			t.Fatalf("FloatBitsToRank(bits=%d) = (%d, %v), want (0, false)", badBits, r, ok)
		}
		if u, ok := RankToFloatBits(badBits, 0, 0); ok || u != 0 {
			t.Fatalf("RankToFloatBits(bits=%d) = (0x%x, %v), want (0, false)", badBits, u, ok)
		}
		if r, ok := ClampFloatBitsToRank(badBits, 0, 0, 0, 0); ok || r != 0 {
			t.Fatalf("ClampFloatBitsToRank(bits=%d) = (%d, %v), want (0, false)", badBits, r, ok)
		}
	}

	// Disallowed IEEE-754 classes rejected by FloatBitsToRank at both widths.
	disallowedBits := []struct {
		name  string
		bits  uint8
		raw   uint64
		flags FloatFlags
	}{
		{"f32_nan_no_flag", 32, uint64(CanonicalNaN32Bits), FloatSubnormal | FloatInf},
		{"f32_snan_no_flag", 32, 0x7f800001, 0},
		{"f32_pos_inf_no_flag", 32, uint64(f32PosInfBits), FloatSubnormal | FloatNaN},
		{"f32_neg_inf_no_flag", 32, uint64(f32SignBit | f32PosInfBits), FloatSubnormal | FloatNaN},
		{"f32_pos_sub_no_flag", 32, 1, FloatInf | FloatNaN},
		{"f32_neg_sub_no_flag", 32, uint64(f32SignBit | f32MantMask), FloatInf | FloatNaN},
		{"f64_nan_no_flag", 64, CanonicalNaN64Bits, FloatSubnormal | FloatInf},
		{"f64_snan_no_flag", 64, 0x7ff0000000000001, 0},
		{"f64_pos_inf_no_flag", 64, f64PosInfBits, FloatSubnormal | FloatNaN},
		{"f64_neg_inf_no_flag", 64, f64SignBit | f64PosInfBits, FloatSubnormal | FloatNaN},
		{"f64_pos_sub_no_flag", 64, 1, FloatInf | FloatNaN},
		{"f64_neg_sub_no_flag", 64, f64SignBit | f64MantMask, FloatInf | FloatNaN},
	}
	for _, tc := range disallowedBits {
		if r, ok := FloatBitsToRank(tc.bits, tc.raw, tc.flags); ok || r != 0 {
			t.Fatalf("%s: FloatBitsToRank(%d, 0x%x, %d) = (%d, %v), want (0, false)",
				tc.name, tc.bits, tc.raw, tc.flags, r, ok)
		}
	}

	// Out-of-domain ranks and ClampFloatBitsToRank domain faults rejected across all flag sets.
	for _, bits := range []uint8{32, 64} {
		for _, flags := range []FloatFlags{0, FloatSubnormal, FloatInf, FloatNaN, FloatSubnormal | FloatInf | FloatNaN} {
			spaceMax, _ := FloatMaxRank(bits, flags)
			for _, badRank := range []uint64{spaceMax + 1, spaceMax + 100, math.MaxUint64} {
				if u, ok := RankToFloatBits(bits, badRank, flags); ok || u != 0 {
					t.Fatalf("RankToFloatBits(%d, %d, %d) = (0x%x, %v), want (0, false)",
						bits, badRank, flags, u, ok)
				}
			}
			if r, ok := ClampFloatBitsToRank(bits, 0, 10, 9, flags); ok || r != 0 {
				t.Fatalf("ClampFloatBitsToRank(%d, inverted [10,9], %d) = (%d, %v), want (0, false)",
					bits, flags, r, ok)
			}
			if r, ok := ClampFloatBitsToRank(bits, 0, 0, spaceMax+1, flags); ok || r != 0 {
				t.Fatalf("ClampFloatBitsToRank(%d, maxRank=spaceMax+1, %d) = (%d, %v), want (0, false)",
					bits, flags, r, ok)
			}
			if r, ok := ClampFloatBitsToRank(bits, 0, spaceMax+1, spaceMax+1, flags); ok || r != 0 {
				t.Fatalf("ClampFloatBitsToRank(%d, [spaceMax+1,spaceMax+1], %d) = (%d, %v), want (0, false)",
					bits, flags, r, ok)
			}
		}
	}
}
