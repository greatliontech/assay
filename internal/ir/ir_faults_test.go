package ir

import (
	"bytes"
	"compress/flate"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"slices"
	"strings"
	"testing"
)

// Pillar 3: Closed 1-to-1 per-emitter fault matrix for DecodeToken + wire codec.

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
	if _, err := DecodeToken(validEncoded); err != nil {
		t.Fatalf("validControl failed: %v", err)
	}

	// Paired positive header boundary controls:
	// 1. Minimal 10-byte token (empty TestName == "", 0 events) MUST succeed.
	emptyNameTok := Token{Target: MakeTargetID("", "pkg.TestMin")}
	if dec, err := DecodeToken(EncodeToken(emptyNameTok)); err != nil || dec.Target != emptyNameTok.Target || len(dec.Events) != 0 {
		t.Fatalf("minimal 10-byte empty-TestName control failed: err=%v dec=%+v", err, dec)
	}
	// 2. Multi-byte canonical uvarint TestName length (128 bytes -> [0x80, 0x01]) MUST succeed.
	longNameTok := Token{Target: MakeTargetID(strings.Repeat("x", 128), "pkg.TestLong")}
	if dec, err := DecodeToken(EncodeToken(longNameTok)); err != nil || dec.Target != longNameTok.Target {
		t.Fatalf("128-byte TestName multi-byte uvarint control failed: err=%v dec=%+v", err, dec)
	}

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
			name:       "invalid_untagged_span_kind_8",
			token:      rawWireToken(0, target, []byte{0x08}),
			wantKind:   ErrInvalidSpanKind,
			wantOffset: 0,
			wantOpcode: 0x08,
			wantSpan:   SpanKind(8),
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
			name:       "invalid_tagged_span_kind_8",
			token:      rawWireToken(0, target, []byte{0x18, 0x01, 'a'}),
			wantKind:   ErrInvalidSpanKind,
			wantOffset: 0,
			wantOpcode: 0x18,
			wantSpan:   SpanKind(8),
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

	checkDecodeErr := func(t *testing.T, tokStr string, wantKind DecodeErrorKind, wantOffset int, wantOpcode byte, wantSpan SpanKind, wantDepth int) {
		t.Helper()
		_, derr := DecodeToken(tokStr)
		if derr == nil {
			t.Fatalf("expected error %v, got nil", wantKind)
		}
		if !errors.Is(derr, wantKind) {
			t.Fatalf("errors.Is(%v, %v) = false", derr, wantKind)
		}
		otherKind := ErrBadPrefix
		if wantKind == ErrBadPrefix {
			otherKind = ErrUnknownOpcode
		}
		if errors.Is(derr, otherKind) {
			t.Fatalf("errors.Is(%v, %v) = true, want false", derr, otherKind)
		}
		var de *DecodeError
		if !errors.As(derr, &de) {
			t.Fatalf("error %T is not *DecodeError", derr)
		}
		if de.Kind != wantKind || de.Offset != wantOffset || de.Opcode != wantOpcode || de.Span != wantSpan || de.Depth != wantDepth {
			t.Fatalf("DecodeError = %+v, want Kind=%v Offset=%d Opcode=0x%02x Span=%v Depth=%d",
				de, wantKind, wantOffset, wantOpcode, wantSpan, wantDepth)
		}
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			checkDecodeErr(t, tc.token, tc.wantKind, tc.wantOffset, tc.wantOpcode, tc.wantSpan, tc.wantDepth)

			// For every opcode-stream fault (wantOffset >= 0), prepend a 1-byte valid opcode
			// (opBoolTrue) so non-zero Offset propagation is verified across every emitter.
			if tc.wantOffset >= 0 {
				origRaw, rerr := base64.RawURLEncoding.Strict().DecodeString(tc.token[len(TokenPrefix):])
				if rerr != nil {
					t.Fatalf("origRaw base64 decode failed: %v", rerr)
				}
				shiftedPayload := append([]byte{opBoolTrue}, origRaw[hdrLen:]...)
				shiftedTok := rawWireToken(0, target, shiftedPayload)
				checkDecodeErr(t, shiftedTok, tc.wantKind, tc.wantOffset+1, tc.wantOpcode, tc.wantSpan, tc.wantDepth)
			}
		})
	}
}

func TestEncodeTokenFlateGateOver1MiB(t *testing.T) {
	// Per REQ-run-replay-wire: raw flate is enabled strictly when uncompressed
	// opcode stream <= 1 MiB AND compressed < uncompressed.
	target := MakeTargetID("TestBig", "pkg.TestBig")

	// Exact 1 MiB compressible stream MUST set bit 1 and round-trip cleanly.
	exactEvents := slices.Repeat([]Event{BoolEvent(true)}, MaxDecompressedBytes)
	exactEnc := EncodeToken(Token{Target: target, Events: exactEvents})
	exactRaw, err := base64.RawURLEncoding.Strict().DecodeString(exactEnc[len(TokenPrefix):])
	if err != nil {
		t.Fatalf("exact 1 MiB base64 decode failed: %v", err)
	}
	if exactRaw[0]&flagDeflated == 0 {
		t.Fatalf("EncodeToken failed to deflate exact 1 MiB compressible payload")
	}
	if dec, err := DecodeToken(exactEnc); err != nil || len(dec.Events) != MaxDecompressedBytes {
		t.Fatalf("DecodeToken rejected exact 1 MiB token: err=%v len=%d", err, len(dec.Events))
	}

	// Exact 1 MiB + 1 byte compressible stream MUST NOT set bit 1 so DecodeToken accepts it.
	overEvents := slices.Repeat([]Event{BoolEvent(true)}, MaxDecompressedBytes+1)
	overEnc := EncodeToken(Token{Target: target, Events: overEvents})
	overRaw, err := base64.RawURLEncoding.Strict().DecodeString(overEnc[len(TokenPrefix):])
	if err != nil {
		t.Fatalf("1 MiB + 1 base64 decode failed: %v", err)
	}
	if overRaw[0]&flagDeflated != 0 {
		t.Fatalf("EncodeToken set flagDeflated on 1 MiB + 1 payload")
	}
	dec, err := DecodeToken(overEnc)
	if err != nil || len(dec.Events) != len(overEvents) {
		t.Fatalf("DecodeToken rejected 1 MiB + 1 uncompressed token: err=%v len=%d", err, len(dec.Events))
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
	tieEnc := EncodeToken(Token{Target: target, Events: tieEvents})
	tieRaw, err := base64.RawURLEncoding.Strict().DecodeString(tieEnc[len(TokenPrefix):])
	if err != nil {
		t.Fatalf("tie base64 decode failed: %v", err)
	}
	if tieRaw[0]&flagDeflated != 0 {
		t.Fatalf("EncodeToken set flagDeflated when len(compressed) == len(raw) (%d bytes)", len(tiePayload))
	}
	if decTie, err := DecodeToken(tieEnc); err != nil || !EqualEvents(decTie.Events, tieEvents) {
		t.Fatalf("DecodeToken failed on tie control: err=%v", err)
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
