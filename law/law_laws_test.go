package law_test

import (
	"encoding/binary"
	"errors"
	"slices"
	"testing"

	"github.com/greatliontech/assay"
	"github.com/greatliontech/assay/law"
)

var (
	errTestEncode  = errors.New("encode failed")
	errTestDecode  = errors.New("decode failed")
	errTestDomain  = errors.New("domain failure")
	errTestDomainB = errors.New("secondary domain failure")
)

// Canonical big-endian uint16 codec with a 1-byte header tag 0xA5 (3 bytes total:
// non-empty, canonical, strictly length-checked, order-preserving over uint16).
func validTaggedU16Codec() law.Codec[uint16] {
	return law.Codec[uint16]{
		Encode: func(v uint16) ([]byte, error) {
			return []byte{0xA5, byte(v >> 8), byte(v)}, nil
		},
		Decode: func(b []byte) (uint16, error) {
			if len(b) != 3 || b[0] != 0xA5 {
				return 0, errTestDecode
			}
			return binary.BigEndian.Uint16(b[1:3]), nil
		},
	}
}

func validTaggedU16PrefixCodec() law.PrefixCodec[uint16] {
	return law.PrefixCodec[uint16]{
		Encode: func(v uint16) ([]byte, error) {
			return []byte{0xA5, byte(v >> 8), byte(v)}, nil
		},
		DecodePrefix: func(b []byte) (uint16, int, error) {
			if len(b) < 3 || b[0] != 0xA5 {
				return 0, 0, errTestDecode
			}
			return binary.BigEndian.Uint16(b[1:3]), 3, nil
		},
	}
}

func cmpU16(a, b uint16) int {
	if a < b {
		return -1
	}
	if a > b {
		return 1
	}
	return 0
}

func TestCodecLawsPositiveAndSingleAxiomNegativeDuality(t *testing.T) {
	u16Gen := assay.Map(assay.Range(0, 65535), func(v int) uint16 { return uint16(v) })
	goodCodec := validTaggedU16Codec()
	goodPrefix := validTaggedU16PrefixCodec()
	u16Diff := law.Equal[uint16]()

	// 1. RoundTrip: valid + 3 single-axiom negative controls.
	verifyLawDuality(t, "RoundTrip",
		law.RoundTrip(u16Gen, goodCodec, u16Diff),
		[]lawAxiomFault{
			{
				axiom: "encode-succeeds",
				prop: law.RoundTrip(u16Gen, law.Codec[uint16]{
					Encode: func(v uint16) ([]byte, error) {
						if v >= 10 {
							return nil, errTestEncode
						}
						return goodCodec.Encode(v)
					},
					Decode: goodCodec.Decode,
				}, u16Diff),
				wantSubstring: "RoundTrip: Encode",
			},
			{
				axiom: "decode-succeeds",
				prop: law.RoundTrip(u16Gen, law.Codec[uint16]{
					Encode: goodCodec.Encode,
					Decode: func(b []byte) (uint16, error) {
						v, err := goodCodec.Decode(b)
						if err != nil {
							return 0, err
						}
						if v >= 10 {
							return 0, errTestDecode
						}
						return v, nil
					},
				}, u16Diff),
				wantSubstring: "RoundTrip: Decode",
			},
			{
				axiom: "value-preserved",
				prop: law.RoundTrip(u16Gen, law.Codec[uint16]{
					Encode: goodCodec.Encode,
					Decode: func(b []byte) (uint16, error) {
						v, err := goodCodec.Decode(b)
						if err != nil {
							return 0, err
						}
						return v ^ 1, nil
					},
				}, u16Diff),
				wantSubstring: "RoundTrip: decoded value mismatch",
			},
		},
	)

	// 1b. BijectionRoundTrip: valid typed A <-> B bijection + 3 single-axiom negative controls.
	type splitU16 struct {
		Hi byte
		Lo byte
	}
	goodBij := law.Bijection[uint16, splitU16]{
		Forward: func(v uint16) (splitU16, error) {
			return splitU16{Hi: byte(v >> 8), Lo: byte(v)}, nil
		},
		Reverse: func(s splitU16) (uint16, error) {
			return (uint16(s.Hi) << 8) | uint16(s.Lo), nil
		},
	}
	verifyLawDuality(t, "BijectionRoundTrip",
		law.BijectionRoundTrip(u16Gen, goodBij, u16Diff),
		[]lawAxiomFault{
			{
				axiom: "forward-succeeds",
				prop: law.BijectionRoundTrip(u16Gen, law.Bijection[uint16, splitU16]{
					Forward: func(v uint16) (splitU16, error) {
						if v >= 10 {
							return splitU16{}, errTestEncode
						}
						return goodBij.Forward(v)
					},
					Reverse: goodBij.Reverse,
				}, u16Diff),
				wantSubstring: "BijectionRoundTrip: Forward",
			},
			{
				axiom: "reverse-succeeds",
				prop: law.BijectionRoundTrip(u16Gen, law.Bijection[uint16, splitU16]{
					Forward: goodBij.Forward,
					Reverse: func(s splitU16) (uint16, error) {
						v, _ := goodBij.Reverse(s)
						if v >= 10 {
							return 0, errTestDecode
						}
						return v, nil
					},
				}, u16Diff),
				wantSubstring: "BijectionRoundTrip: Reverse",
			},
			{
				axiom: "value-preserved",
				prop: law.BijectionRoundTrip(u16Gen, law.Bijection[uint16, splitU16]{
					Forward: goodBij.Forward,
					Reverse: func(s splitU16) (uint16, error) {
						v, _ := goodBij.Reverse(s)
						return v ^ 1, nil
					},
				}, u16Diff),
				wantSubstring: "BijectionRoundTrip: reversed value mismatch",
			},
		},
	)

	// 2. Canonical: valid + 16 single-axiom negative controls isolating every check.
	type altByte struct {
		Val byte
		Alt bool
	}
	altGen := assay.Map(assay.Range(0, 127), func(v int) altByte {
		return altByte{Val: byte(v), Alt: false}
	})
	var parityToggle byte
	boundedGen := assay.Range(0, 100)

	verifyLawDuality(t, "Canonical",
		law.Canonical(u16Gen, goodCodec),
		[]lawAxiomFault{
			{
				axiom: "first-encode-succeeds",
				prop: law.Canonical(u16Gen, law.Codec[uint16]{
					Encode: func(uint16) ([]byte, error) { return nil, errTestEncode },
					Decode: goodCodec.Decode,
				}),
				wantSubstring: "Canonical: first Encode",
			},
			{
				axiom: "second-encode-succeeds",
				prop: func() func(*assay.T) {
					var secondToggle int
					return law.Canonical(u16Gen, law.Codec[uint16]{
						Encode: func(v uint16) ([]byte, error) {
							secondToggle++
							if secondToggle%2 == 0 {
								return nil, errTestEncode
							}
							return goodCodec.Encode(v)
						},
						Decode: goodCodec.Decode,
					})
				}(),
				wantSubstring: "Canonical: second Encode",
			},
			{
				axiom: "encode-determinism",
				prop: law.Canonical(u16Gen, law.Codec[uint16]{
					Encode: func(v uint16) ([]byte, error) {
						parityToggle ^= 1
						return []byte{parityToggle, byte(v >> 8), byte(v)}, nil
					},
					Decode: func(b []byte) (uint16, error) {
						if len(b) != 3 {
							return 0, errTestDecode
						}
						return binary.BigEndian.Uint16(b[1:3]), nil
					},
				}),
				wantSubstring: "Canonical: non-deterministic Encode",
			},
			{
				axiom: "round-trip-decode-succeeds",
				prop: law.Canonical(u16Gen, law.Codec[uint16]{
					Encode: goodCodec.Encode,
					Decode: func([]byte) (uint16, error) { return 0, errTestDecode },
				}),
				wantSubstring: "Canonical: Decode",
			},
			{
				axiom: "round-trip-reencode-succeeds",
				prop: law.Canonical(boundedGen, law.Codec[int]{
					Encode: func(v int) ([]byte, error) {
						if v < 0 || v > 100 {
							return nil, errTestEncode
						}
						return []byte{byte(v)}, nil
					},
					Decode: func(b []byte) (int, error) {
						if len(b) != 1 || b[0] > 100 {
							return 0, errTestDecode
						}
						return int(b[0]) + 200, nil
					},
				}),
				wantSubstring: "Canonical: re-encode Encode",
			},
			{
				axiom: "round-trip-byte-stability",
				prop: law.Canonical(altGen, law.Codec[altByte]{
					Encode: func(v altByte) ([]byte, error) {
						if v.Alt {
							return []byte{1, v.Val}, nil
						}
						return []byte{0, v.Val}, nil
					},
					Decode: func(b []byte) (altByte, error) {
						if len(b) == 2 && b[0] == 0 && b[1] <= 127 {
							return altByte{Val: b[1], Alt: true}, nil
						}
						return altByte{}, errTestDecode
					},
				}),
				wantSubstring: "Canonical: round-trip re-encode mismatch",
			},
			{
				axiom: "non-canonical-raw-bytes-strictness",
				prop: law.Canonical(u16Gen, law.Codec[uint16]{
					Encode: goodCodec.Encode,
					Decode: func(b []byte) (uint16, error) {
						// Canonical encoding is 3 bytes (mutated probes have len <= 7), so len >= 8 is
						// reachable strictly via arbitrary raw bytes.
						if len(b) >= 8 {
							return 0, nil
						}
						return goodCodec.Decode(b)
					},
				}),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-leading-inserted-strictness",
				prop: law.Canonical(u16Gen, law.Codec[uint16]{
					Encode: func(v uint16) ([]byte, error) {
						return []byte{'C', 'A', 'N', 'O', 'N', '[', byte(v >> 8), byte(v), ']', 'E', 'N', 'D'}, nil
					},
					Decode: func(b []byte) (uint16, error) {
						if len(b) == 12 && string(b[:6]) == "CANON[" && string(b[8:12]) == "]END" {
							return binary.BigEndian.Uint16(b[6:8]), nil
						}
						// Accepts strictly a single non-zero byte prefix prepended at insPos == 0 (len == 13) before intact 12-byte frame!
						if len(b) == 13 && b[0] != 0 && string(b[1:7]) == "CANON[" && string(b[9:13]) == "]END" {
							return binary.BigEndian.Uint16(b[7:9]), nil
						}
						return 0, errTestDecode
					},
				}),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-trailing-inserted-strictness",
				prop: law.Canonical(u16Gen, law.Codec[uint16]{
					Encode: func(v uint16) ([]byte, error) {
						return []byte{'C', 'A', 'N', 'O', 'N', '[', byte(v >> 8), byte(v), ']', 'E', 'N', 'D'}, nil
					},
					Decode: func(b []byte) (uint16, error) {
						// Accepts extra bytes appended strictly at insPos == len(refEnc) == 12 after intact 12-byte frame!
						if len(b) >= 12 && string(b[:6]) == "CANON[" && string(b[8:12]) == "]END" {
							return binary.BigEndian.Uint16(b[6:8]), nil
						}
						return 0, errTestDecode
					},
				}),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-flipped-first-byte-strictness",
				prop: law.Canonical(u16Gen, law.Codec[uint16]{
					Encode: func(v uint16) ([]byte, error) {
						return []byte{'C', 'A', 'N', 'O', 'N', '[', byte(v >> 8), byte(v), ']', 'E', 'N', 'D'}, nil
					},
					Decode: func(b []byte) (uint16, error) {
						// Accepts corrupted first byte b[0] != 'C' at exact length 12 (strictly flipIdx == 0!).
						if len(b) == 12 && string(b[1:6]) == "ANON[" && string(b[8:12]) == "]END" {
							return binary.BigEndian.Uint16(b[6:8]), nil
						}
						return 0, errTestDecode
					},
				}),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-flipped-zero-alias-strictness",
				prop: law.Canonical(u16Gen, law.Codec[uint16]{
					Encode: func(v uint16) ([]byte, error) {
						return []byte{0x01, 'A', 'N', 'O', 'N', '[', byte(v >> 8), byte(v), ']', 'E', 'N', 'D'}, nil
					},
					Decode: func(b []byte) (uint16, error) {
						// Accepts strictly b[0] == 0x00 as a non-canonical alias for 0x01 (reachable via 0x01 ^ 0x01 == 0x00!).
						if len(b) == 12 && (b[0] == 0x01 || b[0] == 0x00) && string(b[1:6]) == "ANON[" && string(b[8:12]) == "]END" {
							return binary.BigEndian.Uint16(b[6:8]), nil
						}
						return 0, errTestDecode
					},
				}),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-flipped-last-byte-strictness",
				prop: law.Canonical(u16Gen, law.Codec[uint16]{
					Encode: func(v uint16) ([]byte, error) {
						return []byte{'C', 'A', 'N', 'O', 'N', '[', byte(v >> 8), byte(v), ']', 'E', 'N', 'D'}, nil
					},
					Decode: func(b []byte) (uint16, error) {
						// Accepts corrupted final byte b[11] != 'D' at exact length 12 (strictly flipIdx == len(refEnc)-1!).
						if len(b) == 12 && string(b[:6]) == "CANON[" && string(b[8:11]) == "]EN" {
							return binary.BigEndian.Uint16(b[6:8]), nil
						}
						return 0, errTestDecode
					},
				}),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-deleted-prefix-strictness",
				prop: law.Canonical(u16Gen, law.Codec[uint16]{
					Encode: func(v uint16) ([]byte, error) {
						return []byte{'C', 'A', 'N', 'O', 'N', '[', byte(v >> 8), byte(v), ']', 'E', 'N', 'D'}, nil
					},
					Decode: func(b []byte) (uint16, error) {
						if len(b) == 12 && string(b[:6]) == "CANON[" && string(b[8:12]) == "]END" {
							return binary.BigEndian.Uint16(b[6:8]), nil
						}
						// Accepts missing leading 'C' (strictly delPos == 0, delLen == 1!).
						if len(b) == 11 && string(b[:5]) == "ANON[" && string(b[7:11]) == "]END" {
							return binary.BigEndian.Uint16(b[5:7]), nil
						}
						return 0, errTestDecode
					},
				}),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-deleted-multibyte-trailer-strictness",
				prop: law.Canonical(u16Gen, law.Codec[uint16]{
					Encode: func(v uint16) ([]byte, error) {
						return []byte{'C', 'A', 'N', 'O', 'N', '[', byte(v >> 8), byte(v), ']', 'E', 'N', 'D'}, nil
					},
					Decode: func(b []byte) (uint16, error) {
						if len(b) == 12 && string(b[:6]) == "CANON[" && string(b[8:12]) == "]END" {
							return binary.BigEndian.Uint16(b[6:8]), nil
						}
						// Accepts missing multi-byte trailer (delPos == 8, delLen >= 2, len(b) <= 10!).
						if len(b) >= 8 && len(b) <= 10 && string(b[:6]) == "CANON[" {
							return binary.BigEndian.Uint16(b[6:8]), nil
						}
						return 0, errTestDecode
					},
				}),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-deleted-last-byte-strictness",
				prop: law.Canonical(u16Gen, law.Codec[uint16]{
					Encode: func(v uint16) ([]byte, error) {
						return []byte{'C', 'A', 'N', 'O', 'N', '[', byte(v >> 8), byte(v), ']', 'E', 'N', 'D'}, nil
					},
					Decode: func(b []byte) (uint16, error) {
						if len(b) == 12 && string(b[:6]) == "CANON[" && string(b[8:12]) == "]END" {
							return binary.BigEndian.Uint16(b[6:8]), nil
						}
						// Accepts missing final 'D' (strictly delPos == 11 == len(refEnc)-1, delLen == 1!).
						if len(b) == 11 && string(b[:6]) == "CANON[" && string(b[8:11]) == "]EN" {
							return binary.BigEndian.Uint16(b[6:8]), nil
						}
						return 0, errTestDecode
					},
				}),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-decoded-value-reencodable",
				prop: law.Canonical(boundedGen, law.Codec[int]{
					Encode: func(v int) ([]byte, error) {
						if v < 0 || v > 100 {
							// Returns matching bytes alongside non-nil error so Canonical MUST check encErr != nil!
							return []byte{byte(v)}, errTestEncode
						}
						return []byte{byte(v)}, nil
					},
					Decode: func(b []byte) (int, error) {
						if len(b) != 1 {
							return 0, errTestDecode
						}
						// Accepts 101..255 even though Encode refuses > 100.
						return int(b[0]), nil
					},
				}),
				wantSubstring: "but Encode(",
			},
		},
	)

	// 3. OrderPreserving: valid (with non-unit comparator difference magnitudes) + 3 single-axiom negative controls.
	rawDiffU16Cmp := func(a, b uint16) int {
		return int(a) - int(b)
	}
	verifyLawDuality(t, "OrderPreserving",
		law.OrderPreserving(u16Gen, goodCodec, rawDiffU16Cmp),
		[]lawAxiomFault{
			{
				axiom: "encode-first-succeeds",
				prop: law.OrderPreserving(u16Gen, law.Codec[uint16]{
					Encode: func(v uint16) ([]byte, error) {
						enc, _ := goodCodec.Encode(v)
						if v >= 10 {
							return enc, errTestEncode
						}
						return enc, nil
					},
					Decode: goodCodec.Decode,
				}, cmpU16),
				wantSubstring: "OrderPreserving: first Encode",
			},
			{
				axiom: "encode-second-succeeds",
				prop: func() func(*assay.T) {
					var calls int
					return law.OrderPreserving(u16Gen, law.Codec[uint16]{
						Encode: func(v uint16) ([]byte, error) {
							calls++
							if calls%2 == 0 {
								return nil, errTestEncode
							}
							return goodCodec.Encode(v)
						},
						Decode: goodCodec.Decode,
					}, cmpU16)
				}(),
				wantSubstring: "OrderPreserving: second Encode",
			},
			{
				axiom: "order-sign-agreement",
				prop: law.OrderPreserving(u16Gen, law.Codec[uint16]{
					// Valid canonical round-trip codec using little-endian bytes, violating big-endian lexical order!
					Encode: func(v uint16) ([]byte, error) {
						return []byte{0xA5, byte(v), byte(v >> 8)}, nil
					},
					Decode: func(b []byte) (uint16, error) {
						if len(b) != 3 || b[0] != 0xA5 {
							return 0, errTestDecode
						}
						return binary.LittleEndian.Uint16(b[1:3]), nil
					},
				}, cmpU16),
				wantSubstring: "OrderPreserving: bytes.Compare",
			},
		},
	)

	// 4. TrailingGarbageRefused: valid + 3 single-axiom negative controls.
	verifyLawDuality(t, "TrailingGarbageRefused",
		law.TrailingGarbageRefused(u16Gen, goodCodec),
		[]lawAxiomFault{
			{
				axiom: "encode-succeeds",
				prop: law.TrailingGarbageRefused(u16Gen, law.Codec[uint16]{
					Encode: func(uint16) ([]byte, error) { return nil, errTestEncode },
					Decode: goodCodec.Decode,
				}),
				wantSubstring: "TrailingGarbageRefused: Encode",
			},
			{
				axiom: "trailing-bytes-refused",
				prop: law.TrailingGarbageRefused(u16Gen, law.Codec[uint16]{
					Encode: goodCodec.Encode,
					Decode: func(b []byte) (uint16, error) {
						if len(b) < 3 || b[0] != 0xA5 {
							return 0, errTestDecode
						}
						return binary.BigEndian.Uint16(b[1:3]), nil
					},
				}),
				wantSubstring: "TrailingGarbageRefused: Decode",
			},
			{
				axiom: "single-trailing-byte-refused",
				prop: law.TrailingGarbageRefused(u16Gen, law.Codec[uint16]{
					Encode: goodCodec.Encode,
					Decode: func(b []byte) (uint16, error) {
						// Tolerates strictly 1 trailing non-zero byte (len == 4, b[3] != 0) while refusing 0x00 and >= 2 trailing bytes!
						if len(b) == 4 && b[0] == 0xA5 && b[3] != 0 {
							return binary.BigEndian.Uint16(b[1:3]), nil
						}
						return goodCodec.Decode(b)
					},
				}),
				wantSubstring: "TrailingGarbageRefused: Decode",
			},
		},
	)

	// 5. TruncatedRefused: valid + 2 single-axiom negative controls.
	verifyLawDuality(t, "TruncatedRefused",
		law.TruncatedRefused(u16Gen, goodCodec),
		[]lawAxiomFault{
			{
				axiom: "encode-succeeds",
				prop: law.TruncatedRefused(u16Gen, law.Codec[uint16]{
					Encode: func(uint16) ([]byte, error) { return nil, errTestEncode },
					Decode: goodCodec.Decode,
				}),
				wantSubstring: "TruncatedRefused: Encode",
			},
			{
				axiom: "strict-prefix-refused",
				prop: law.TruncatedRefused(u16Gen, law.Codec[uint16]{
					Encode: goodCodec.Encode,
					Decode: func(b []byte) (uint16, error) {
						// Buggy decoder defaults missing final byte to 0 instead of refusing len==2!
						if len(b) == 2 && b[0] == 0xA5 {
							return uint16(b[1]) << 8, nil
						}
						return goodCodec.Decode(b)
					},
				}),
				wantSubstring: "TruncatedRefused: Decode",
			},
		},
	)

	// 6. PrefixFree: valid + 6 single-axiom negative controls.
	verifyLawDuality(t, "PrefixFree",
		law.PrefixFree(u16Gen, goodPrefix, u16Diff),
		[]lawAxiomFault{
			{
				axiom: "encode-succeeds",
				prop: law.PrefixFree(u16Gen, law.PrefixCodec[uint16]{
					Encode:       func(uint16) ([]byte, error) { return nil, errTestEncode },
					DecodePrefix: goodPrefix.DecodePrefix,
				}, u16Diff),
				wantSubstring: "PrefixFree: Encode",
			},
			{
				axiom: "decode-prefix-succeeds",
				prop: law.PrefixFree(u16Gen, law.PrefixCodec[uint16]{
					Encode: goodPrefix.Encode,
					DecodePrefix: func(b []byte) (uint16, int, error) {
						// Fails whenever non-empty suffix is present.
						if len(b) != 3 || b[0] != 0xA5 {
							return 0, 0, errTestDecode
						}
						return binary.BigEndian.Uint16(b[1:3]), 3, nil
					},
				}, u16Diff),
				wantSubstring: "PrefixFree: DecodePrefix",
			},
			{
				axiom: "exact-frame-boundary-without-lookahead",
				prop: law.PrefixFree(u16Gen, law.PrefixCodec[uint16]{
					Encode: goodPrefix.Encode,
					DecodePrefix: func(b []byte) (uint16, int, error) {
						// Buggy prefix decoder demands >= 1 trailing lookahead byte past the 3-byte frame!
						if len(b) <= 3 {
							return 0, 0, errTestDecode
						}
						return goodPrefix.DecodePrefix(b)
					},
				}, u16Diff),
				wantSubstring: "PrefixFree: DecodePrefix",
			},
			{
				axiom: "exact-consumed-count-over",
				prop: law.PrefixFree(u16Gen, law.PrefixCodec[uint16]{
					Encode: goodPrefix.Encode,
					DecodePrefix: func(b []byte) (uint16, int, error) {
						v, _, err := goodPrefix.DecodePrefix(b)
						if err != nil {
							return 0, 0, err
						}
						// Over-reports consumed count as len(b) when trailing bytes exist.
						return v, len(b), nil
					},
				}, u16Diff),
				wantSubstring: "PrefixFree: consumed=",
			},
			{
				axiom: "exact-consumed-count-under",
				prop: law.PrefixFree(u16Gen, law.PrefixCodec[uint16]{
					Encode: goodPrefix.Encode,
					DecodePrefix: func(b []byte) (uint16, int, error) {
						v, n, err := goodPrefix.DecodePrefix(b)
						if err != nil {
							return 0, 0, err
						}
						// Under-reports consumed count as n-1 < len(enc).
						return v, n - 1, nil
					},
				}, u16Diff),
				wantSubstring: "PrefixFree: consumed=",
			},
			{
				axiom: "value-preserved",
				prop: law.PrefixFree(u16Gen, law.PrefixCodec[uint16]{
					Encode: goodPrefix.Encode,
					DecodePrefix: func(b []byte) (uint16, int, error) {
						v, n, err := goodPrefix.DecodePrefix(b)
						if err != nil {
							return 0, 0, err
						}
						return v ^ 0x0001, n, nil
					},
				}, u16Diff),
				wantSubstring: "PrefixFree: decoded value mismatch",
			},
		},
	)

	// 7. DecodeNoPanic: valid + 6 single-axiom negative controls.
	type reencState struct {
		Val            uint16
		PoisonReencode bool
	}
	reencGen := assay.Map(u16Gen, func(v uint16) reencState {
		return reencState{Val: v, PoisonReencode: false}
	})
	verifyLawDuality(t, "DecodeNoPanic",
		law.DecodeNoPanic(u16Gen, goodCodec),
		[]lawAxiomFault{
			{
				axiom: "encode-drawn-succeeds",
				prop: law.DecodeNoPanic(u16Gen, law.Codec[uint16]{
					Encode: func(uint16) ([]byte, error) { return nil, errTestEncode },
					Decode: goodCodec.Decode,
				}),
				wantSubstring: "DecodeNoPanic: Encode",
			},
			{
				axiom: "decode-raw-no-panic",
				prop: law.DecodeNoPanic(u16Gen, law.Codec[uint16]{
					Encode: goodCodec.Encode,
					Decode: func(b []byte) (uint16, error) {
						// Canonical encoding is 3 bytes (mutated probes have len <= 7), so len >= 8 panics strictly on raw bytes.
						if len(b) >= 8 {
							panic("oversized-raw-frame-boom")
						}
						return goodCodec.Decode(b)
					},
				}),
				wantSubstring: "oversized-raw-frame-boom",
			},
			{
				axiom: "decode-mutated-inserted-no-panic",
				prop: law.DecodeNoPanic(u16Gen, law.Codec[uint16]{
					Encode: func(v uint16) ([]byte, error) {
						return []byte{'D', 'N', 'P', 'M', 'G', 'C', '!', 0x00, byte(v >> 8), byte(v)}, nil
					},
					Decode: func(b []byte) (uint16, error) {
						if len(b) > 10 && string(b[:7]) == "DNPMGC!" {
							panic("mutated-inserted-boom")
						}
						if len(b) == 10 && string(b[:7]) == "DNPMGC!" && b[7] == 0x00 {
							return binary.BigEndian.Uint16(b[8:10]), nil
						}
						return 0, errTestDecode
					},
				}),
				wantSubstring: "mutated-inserted-boom",
			},
			{
				axiom: "decode-mutated-flipped-no-panic",
				prop: law.DecodeNoPanic(u16Gen, law.Codec[uint16]{
					Encode: func(v uint16) ([]byte, error) {
						return []byte{'D', 'N', 'P', 'M', 'G', 'C', '!', 0x00, byte(v >> 8), byte(v)}, nil
					},
					Decode: func(b []byte) (uint16, error) {
						if len(b) == 10 && string(b[:7]) == "DNPMGC!" {
							if b[7] != 0x00 {
								panic("mutated-flipped-flag-boom")
							}
							return binary.BigEndian.Uint16(b[8:10]), nil
						}
						return 0, errTestDecode
					},
				}),
				wantSubstring: "mutated-flipped-flag-boom",
			},
			{
				axiom: "decode-mutated-deleted-no-panic",
				prop: law.DecodeNoPanic(u16Gen, law.Codec[uint16]{
					Encode: func(v uint16) ([]byte, error) {
						return []byte{'D', 'N', 'P', 'M', 'G', 'C', '!', 0x00, byte(v >> 8), byte(v)}, nil
					},
					Decode: func(b []byte) (uint16, error) {
						if len(b) < 10 && len(b) >= 7 && string(b[:7]) == "DNPMGC!" {
							panic("mutated-deleted-truncated-boom")
						}
						if len(b) == 10 && string(b[:7]) == "DNPMGC!" && b[7] == 0x00 {
							return binary.BigEndian.Uint16(b[8:10]), nil
						}
						return 0, errTestDecode
					},
				}),
				wantSubstring: "mutated-deleted-truncated-boom",
			},
			{
				axiom: "reencode-decoded-no-panic",
				prop: law.DecodeNoPanic(reencGen, law.Codec[reencState]{
					Encode: func(s reencState) ([]byte, error) {
						if s.PoisonReencode {
							panic("reencode-poisoned-value-boom")
						}
						return goodCodec.Encode(s.Val)
					},
					Decode: func(b []byte) (reencState, error) {
						v, err := goodCodec.Decode(b)
						if err == nil {
							return reencState{Val: v}, nil
						}
						// Accepts malformed bytes without panicking, returning a poisoned state that panics on Encode!
						return reencState{PoisonReencode: true}, nil
					},
				}),
				wantSubstring: "reencode-poisoned-value-boom",
			},
		},
	)
}

func TestDifferentialAndAlgebraicLawsPositiveAndSingleAxiomNegativeDuality(t *testing.T) {
	// 1a. Differential (single-return pure value and error-only functions via ErrDiff = Diff[error]).
	inGen := assay.Range(-20, 20)
	refFloorHalf := func(x int) int {
		if x >= 0 {
			return x / 2
		}
		return (x - 1) / 2
	}
	verifyLawDuality(t, "Differential_Value",
		law.Differential(inGen, func(x int) int {
			return x >> 1
		}, refFloorHalf, law.Equal[int]()),
		[]lawAxiomFault{
			{
				axiom: "output-agreement",
				prop: law.Differential(inGen, func(x int) int {
					return x / 2
				}, refFloorHalf, law.Equal[int]()),
				wantSubstring: "Differential: output mismatch",
			},
		},
	)

	refCheckNonNeg := func(x int) error {
		if x < 0 {
			return errTestDomain
		}
		return nil
	}
	verifyLawDuality(t, "Differential_ErrorOnly",
		law.Differential(inGen, func(x int) error {
			if x < 0 {
				return errTestDomain
			}
			return nil
		}, refCheckNonNeg, law.ErrIs(errTestDomain, errTestDomainB)),
		[]lawAxiomFault{
			{
				axiom: "error-output-agreement",
				prop: law.Differential(inGen, func(x int) error {
					if x < 0 {
						return errTestDomainB
					}
					return nil
				}, refCheckNonNeg, law.ErrIs(errTestDomain, errTestDomainB)),
				wantSubstring: "Differential: output mismatch",
			},
		},
	)

	// 1b. DifferentialErr: valid + 2 single-axiom negative controls (error-agreement vs value-agreement).
	refDiv2 := func(x int) (int, error) {
		if x < 0 {
			return 0, errTestDomain
		}
		return x / 2, nil
	}
	verifyLawDuality(t, "DifferentialErr",
		law.DifferentialErr(inGen, func(x int) (int, error) {
			if x < 0 {
				return -999, errTestDomain
			}
			return x >> 1, nil
		}, refDiv2, law.Equal[int](), law.ErrIs(errTestDomain, errTestDomainB)),
		[]lawAxiomFault{
			{
				axiom: "error-agreement",
				prop: law.DifferentialErr(inGen, func(x int) (int, error) {
					if x < 0 {
						return 0, errTestDomainB
					}
					return x / 2, nil
				}, refDiv2, law.Equal[int](), law.ErrIs(errTestDomain, errTestDomainB)),
				wantSubstring: "DifferentialErr: error mismatch",
			},
			{
				axiom: "value-agreement",
				prop: law.DifferentialErr(inGen, func(x int) (int, error) {
					if x < 0 {
						return 0, errTestDomain
					}
					if x == 10 {
						return 99, nil
					}
					return x / 2, nil
				}, refDiv2, law.Equal[int](), law.ErrIs(errTestDomain, errTestDomainB)),
				wantSubstring: "DifferentialErr: value mismatch",
			},
		},
	)

	// 2. TotalOrder (with diff != nil) and TotalOrder preorder (with diff == nil):
	//    Verify every single-axiom fault violates strictly its target axiom while satisfying
	//    all non-entailed sibling axioms.
	smallDom := assay.Sample(0, 1, 2)
	stdIntCmp := func(a, b int) int {
		if a < b {
			return -1
		}
		if a > b {
			return 1
		}
		return 0
	}

	// Semiorder / broken incomparability equivalence: 0 < 1, 1 ~ 2, 0 ~ 2.
	mixedIncompCmp := func(a, b int) int {
		if a == 0 && b == 1 {
			return -1
		}
		if a == 1 && b == 0 {
			return 1
		}
		return 0
	}

	// Rock-Paper-Scissors cycle: 0 < 1 < 2 < 0 (reflexive, skew-symmetric, antisymmetric!).
	rpsOrderCmp := func(a, b int) int {
		if a == b {
			return 0
		}
		if (a == 0 && b == 1) || (a == 1 && b == 2) || (a == 2 && b == 0) {
			return -1
		}
		return 1
	}

	type keyedPayload struct {
		Key     int
		Payload int
	}
	kpGen := assay.Custom(func(at *assay.T) keyedPayload {
		return keyedPayload{
			Key:     assay.Range(0, 1).Draw(at, "key"),
			Payload: assay.Range(0, 1).Draw(at, "payload"),
		}
	})
	kpKeyOnlyCmp := func(a, b keyedPayload) int {
		return stdIntCmp(a.Key, b.Key)
	}

	// Key-only preorder is a VALID strict weak order when diff == nil!
	verifyLawDuality(t, "TotalOrder_PreorderDiffNil",
		law.TotalOrder(kpGen, kpKeyOnlyCmp, nil),
		[]lawAxiomFault{
			{
				axiom:         "mixed-transitivity-preorder",
				prop:          law.TotalOrder(smallDom, mixedIncompCmp, nil),
				wantSubstring: "TotalOrder: transitivity violated",
			},
		},
		assay.MustExhaust(64),
	)

	// Full TotalOrder (diff != nil): valid + 4 single-axiom negative controls
	// covering reflexivity, skew-symmetry, transitivity, and antisymmetry
	// (kpKeyOnlyCmp already proved above that it satisfies the first three).
	twoElemDom := assay.Sample(0, 1)
	verifyLawDuality(t, "TotalOrder",
		law.TotalOrder(smallDom, stdIntCmp, law.Equal[int]()),
		[]lawAxiomFault{
			{
				axiom: "reflexivity",
				prop: law.TotalOrder(smallDom, func(a, b int) int {
					if a == 1 && b == 1 {
						return 1
					}
					return stdIntCmp(a, b)
				}, law.Equal[int]()),
				wantSubstring: "TotalOrder: reflexivity violated",
			},
			{
				axiom: "skew-symmetry",
				prop: law.TotalOrder(twoElemDom, func(a, b int) int {
					if a == b {
						return 0
					}
					// Reflexive and antisymmetric on {0, 1}, violating skew-symmetry!
					return -1
				}, law.Equal[int]()),
				wantSubstring: "TotalOrder: skew-symmetry violated",
			},
			{
				axiom:         "transitivity",
				prop:          law.TotalOrder(smallDom, rpsOrderCmp, law.Equal[int]()),
				wantSubstring: "TotalOrder: transitivity violated",
			},
			{
				axiom:         "antisymmetry",
				prop:          law.TotalOrder(kpGen, kpKeyOnlyCmp, law.Equal[keyedPayload]()),
				wantSubstring: "TotalOrder: antisymmetry violated",
			},
		},
		assay.MustExhaust(100),
	)

	// 3. Idempotent: valid + negative control.
	intDom := assay.Range(-20, 20)
	clamp0To5 := func(x int) int {
		if x < 0 {
			return 0
		}
		if x > 5 {
			return 5
		}
		return x
	}
	verifyLawDuality(t, "Idempotent",
		law.Idempotent(intDom, clamp0To5, law.Equal[int]()),
		[]lawAxiomFault{
			{
				axiom:         "idempotence",
				prop:          law.Idempotent(intDom, func(x int) int { return x + 1 }, law.Equal[int]()),
				wantSubstring: "Idempotent:",
			},
		},
	)

	// 4. Commutative (including distinct input V and result R types): valid + negative control.
	verifyLawDuality(t, "Commutative",
		law.Commutative(intDom, func(a, b int) [2]int {
			if a <= b {
				return [2]int{a, b}
			}
			return [2]int{b, a}
		}, law.Equal[[2]int]()),
		[]lawAxiomFault{
			{
				axiom:         "commutativity",
				prop:          law.Commutative(intDom, func(a, b int) int { return a - b }, law.Equal[int]()),
				wantSubstring: "Commutative:",
			},
		},
	)

	// 5. Associative (using non-commutative, non-idempotent string concatenation as valid control!):
	strDom := assay.String(0, 5, assay.ASCII())
	verifyLawDuality(t, "Associative",
		law.Associative(strDom, func(a, b string) string { return a + b }, law.Equal[string]()),
		[]lawAxiomFault{
			{
				axiom:         "associativity",
				prop:          law.Associative(intDom, func(a, b int) int { return a - b }, law.Equal[int]()),
				wantSubstring: "Associative:",
			},
		},
	)

	// 6. JoinSemilattice: valid max(a, b) + 3 independent single-axiom negative controls,
	//    explicitly verifying each negative control satisfies its 2 sibling axioms!
	u8Dom := assay.Map(assay.Range(0, 3), func(v int) uint8 { return uint8(v) })
	u8Diff := law.Equal[uint8]()

	// (a) Modular addition a+b is Commutative AND Associative, violating ONLY Idempotence:
	addU8 := func(a, b uint8) uint8 { return a + b }
	// (b) Left-zero band join(a, b)=a is Idempotent AND Associative, violating ONLY Commutativity:
	leftBandU8 := func(a, _ uint8) uint8 { return a }
	// (c) Symmetric RPS tournament winner on {0, 1, 2} is Idempotent AND Commutative, violating ONLY Associativity:
	rpsDom := assay.Sample[uint8](0, 1, 2)
	rpsJoin := func(a, b uint8) uint8 {
		if a == b {
			return a
		}
		if (a == 0 && b == 1) || (a == 1 && b == 0) {
			return 1
		}
		if (a == 1 && b == 2) || (a == 2 && b == 1) {
			return 2
		}
		return 0
	}

	// Prove sibling-axiom satisfaction directly before running JoinSemilattice duality:
	baseTemp := t.TempDir()
	for _, sibCheck := range []struct {
		name string
		prop func(*assay.T)
	}{
		{"addU8_is_Commutative", law.Commutative(u8Dom, addU8, u8Diff)},
		{"addU8_is_Associative", law.Associative(u8Dom, addU8, u8Diff)},
		{"leftBandU8_is_Idempotent", law.Idempotent(u8Dom, func(x uint8) uint8 { return leftBandU8(x, x) }, u8Diff)},
		{"leftBandU8_is_Associative", law.Associative(u8Dom, leftBandU8, u8Diff)},
		{"rpsJoin_is_Idempotent", law.Idempotent(rpsDom, func(x uint8) uint8 { return rpsJoin(x, x) }, u8Diff)},
		{"rpsJoin_is_Commutative", law.Commutative(rpsDom, rpsJoin, u8Diff)},
	} {
		failed, panicked, diag := runIsolatedCheck(baseTemp, sibCheck.name, sibCheck.prop, []assay.Option{assay.MustExhaust(128)})
		if failed || panicked {
			t.Fatalf("sibling-axiom independence proof %s unexpectedly failed (panicked=%v): %s",
				sibCheck.name, panicked, diag)
		}
	}

	maxU8 := func(a, b uint8) uint8 {
		if a >= b {
			return a
		}
		return b
	}
	verifyLawDuality(t, "JoinSemilattice",
		law.JoinSemilattice(rpsDom, maxU8, u8Diff),
		[]lawAxiomFault{
			{
				axiom:         "idempotence",
				prop:          law.JoinSemilattice(u8Dom, addU8, u8Diff),
				wantSubstring: "JoinSemilattice: idempotence violated",
			},
			{
				axiom:         "commutativity",
				prop:          law.JoinSemilattice(u8Dom, leftBandU8, u8Diff),
				wantSubstring: "JoinSemilattice: commutativity violated",
			},
			{
				axiom:         "associativity",
				prop:          law.JoinSemilattice(rpsDom, rpsJoin, u8Diff),
				wantSubstring: "JoinSemilattice: associativity violated",
			},
		},
		assay.MustExhaust(128),
	)

	// 7a. SingleFault over R = error: valid multi-fault validator + 4 single-axiom negative controls.
	type boundedWindow struct {
		Lo    int
		Hi    int
		Limit int
	}
	errWinNegative := errors.New("window lo < 0")
	errWinInverted := errors.New("window lo > hi")
	errWinZeroLim := errors.New("window limit <= 0")
	errWinWrong := errors.New("unrelated window error")

	winGen := assay.Custom(func(at *assay.T) boundedWindow {
		lo := assay.Range(0, 10).Draw(at, "lo")
		span := assay.Range(0, 10).Draw(at, "span")
		lim := assay.Range(1, 5).Draw(at, "limit")
		return boundedWindow{Lo: lo, Hi: lo + span, Limit: lim}
	})
	validWindow := func(w boundedWindow) error {
		if w.Lo < 0 {
			return errWinNegative
		}
		if w.Lo > w.Hi {
			return errWinInverted
		}
		if w.Limit <= 0 {
			return errWinZeroLim
		}
		return nil
	}
	winFaults := []law.Fault[boundedWindow, error]{
		{
			Name: "negative-lo",
			Apply: func(at *assay.T, w boundedWindow) boundedWindow {
				w.Lo = -assay.Range(1, 10).Draw(at, "neg_lo")
				return w
			},
			Want: errWinNegative,
		},
		{
			Name: "inverted-bounds",
			Pre:  func(w boundedWindow) bool { return w.Hi > 0 },
			Apply: func(at *assay.T, w boundedWindow) boundedWindow {
				w.Lo = w.Hi + assay.Range(1, 5).Draw(at, "over")
				return w
			},
			Want: errWinInverted,
		},
		{
			Name: "non-positive-limit",
			Apply: func(at *assay.T, w boundedWindow) boundedWindow {
				w.Limit = -assay.Range(0, 4).Draw(at, "neg_lim")
				return w
			},
			Want: errWinZeroLim,
		},
	}
	winErrDiff := law.ErrIs(errWinNegative, errWinInverted, errWinZeroLim, errWinWrong)

	verifyLawDuality(t, "SingleFault_Error",
		law.SingleFault(winGen, validWindow, nil, winErrDiff, winFaults),
		[]lawAxiomFault{
			{
				axiom: "baseline-valid",
				prop: law.SingleFault(winGen, func(w boundedWindow) error {
					if err := validWindow(w); err != nil {
						return err
					}
					if w.Hi >= 2 {
						return errWinWrong
					}
					return nil
				}, nil, winErrDiff, winFaults),
				wantSubstring: "SingleFault: baseline eval",
			},
			{
				axiom: "fault-refused",
				prop: law.SingleFault(winGen, func(w boundedWindow) error {
					if w.Lo < 0 {
						return errWinNegative
					}
					if w.Lo > w.Hi {
						return errWinInverted
					}
					return nil
				}, nil, winErrDiff, winFaults),
				wantSubstring: "matched clean baseline",
			},
			{
				axiom: "fault-outcome-matches",
				prop: law.SingleFault(winGen, func(w boundedWindow) error {
					if w.Lo < 0 {
						return errWinNegative
					}
					if w.Lo > w.Hi {
						return errWinWrong
					}
					if w.Limit <= 0 {
						return errWinZeroLim
					}
					return nil
				}, nil, winErrDiff, winFaults),
				wantSubstring: "outcome mismatch",
			},
			{
				axiom: "every-declared-fault-arm-reached",
				prop: law.SingleFault(winGen, validWindow, nil, winErrDiff, []law.Fault[boundedWindow, error]{
					winFaults[0],
					{
						Name:  "unreachable-arm",
						Pre:   func(boundedWindow) bool { return false },
						Apply: winFaults[1].Apply,
						Want:  errWinInverted,
					},
				}),
				wantSubstring: `RequireReached("unreachable-arm")`,
			},
		},
		assay.WithChecks(60),
		assay.WithSeed(19),
	)

	// 7b. SingleFault over R = []string diagnostic codes (with nil clean baseline matching both nil and []string{}).
	lintWindowCodes := func(w boundedWindow) []string {
		var codes []string
		if w.Lo < 0 {
			codes = append(codes, "E_NEG_LO")
		}
		if w.Lo > w.Hi {
			codes = append(codes, "E_INVERTED")
		}
		if w.Limit <= 0 {
			codes = append(codes, "E_BAD_LIMIT")
		}
		if len(codes) == 0 && w.Lo%2 == 0 {
			return []string{}
		}
		return codes
	}
	codeFaults := []law.Fault[boundedWindow, []string]{
		{
			Name: "negative-lo",
			Apply: func(at *assay.T, w boundedWindow) boundedWindow {
				w.Lo = -assay.Range(1, 10).Draw(at, "neg_lo")
				w.Hi = max(0, w.Hi)
				return w
			},
			Want: []string{"E_NEG_LO"},
		},
		{
			Name: "inverted-bounds",
			Pre:  func(w boundedWindow) bool { return w.Hi > 0 },
			Apply: func(at *assay.T, w boundedWindow) boundedWindow {
				w.Lo = w.Hi + assay.Range(1, 5).Draw(at, "over")
				return w
			},
			Want: []string{"E_INVERTED"},
		},
		{
			Name: "non-positive-limit",
			Apply: func(at *assay.T, w boundedWindow) boundedWindow {
				w.Limit = -assay.Range(0, 4).Draw(at, "neg_lim")
				return w
			},
			Want: []string{"E_BAD_LIMIT"},
		},
	}
	verifyLawDuality(t, "SingleFault_DiagnosticCodes",
		law.SingleFault(winGen, lintWindowCodes, nil, law.SlicesEqual[string](), codeFaults),
		[]lawAxiomFault{
			{
				axiom: "baseline-clean",
				prop: law.SingleFault(winGen, func(w boundedWindow) []string {
					if out := lintWindowCodes(w); len(out) > 0 {
						return out
					}
					if w.Limit >= 2 {
						return []string{"E_SPURIOUS"}
					}
					return nil
				}, nil, law.SlicesEqual[string](), codeFaults),
				wantSubstring: "SingleFault: baseline eval",
			},
			{
				axiom: "fault-not-clean",
				prop: law.SingleFault(winGen, func(w boundedWindow) []string {
					if w.Limit <= 0 {
						return []string{}
					}
					return lintWindowCodes(w)
				}, nil, law.SlicesEqual[string](), codeFaults),
				wantSubstring: "matched clean baseline",
			},
			{
				axiom: "fault-codes-match",
				prop: law.SingleFault(winGen, func(w boundedWindow) []string {
					if w.Limit <= 0 {
						return []string{"E_WRONG_CODE"}
					}
					return lintWindowCodes(w)
				}, nil, law.SlicesEqual[string](), codeFaults),
				wantSubstring: "outcome mismatch",
			},
		},
		assay.WithChecks(60),
		assay.WithSeed(19),
	)

	// 7c. SingleFault over non-comparable struct slices R = []lawDiagFinding using SliceDiff(Equaler[lawDiagFinding]()).
	lintFindings := func(w boundedWindow) []lawDiagFinding {
		var out []lawDiagFinding
		if w.Lo < 0 {
			out = append(out, lawDiagFinding{code: "E_NEG_LO", fields: []string{"lo"}})
		}
		if w.Limit <= 0 {
			out = append(out, lawDiagFinding{code: "E_BAD_LIMIT", fields: []string{"limit"}})
		}
		return out
	}
	findingDiff := law.SliceDiff(law.Equaler[lawDiagFinding]())
	findingFaults := []law.Fault[boundedWindow, []lawDiagFinding]{
		{
			Name: "negative-lo",
			Apply: func(at *assay.T, w boundedWindow) boundedWindow {
				w.Lo = -assay.Range(1, 10).Draw(at, "neg_lo")
				w.Hi = max(0, w.Hi)
				return w
			},
			Want: []lawDiagFinding{{code: "E_NEG_LO", fields: []string{"lo"}}},
		},
		{
			Name: "non-positive-limit",
			Apply: func(at *assay.T, w boundedWindow) boundedWindow {
				w.Limit = -assay.Range(0, 4).Draw(at, "neg_lim")
				return w
			},
			Want: []lawDiagFinding{{code: "E_BAD_LIMIT", fields: []string{"limit"}}},
		},
	}
	verifyLawDuality(t, "SingleFault_NonComparableStructSlice",
		law.SingleFault(winGen, lintFindings, nil, findingDiff, findingFaults),
		[]lawAxiomFault{
			{
				axiom: "baseline-clean",
				prop: law.SingleFault(winGen, func(w boundedWindow) []lawDiagFinding {
					if w.Hi >= 2 {
						return []lawDiagFinding{{code: "E_BASE", fields: []string{"hi"}}}
					}
					return lintFindings(w)
				}, nil, findingDiff, findingFaults),
				wantSubstring: "SingleFault: baseline eval",
			},
			{
				axiom: "fault-not-clean",
				prop: law.SingleFault(winGen, func(w boundedWindow) []lawDiagFinding {
					if w.Limit <= 0 {
						return nil
					}
					return lintFindings(w)
				}, nil, findingDiff, findingFaults),
				wantSubstring: "matched clean baseline",
			},
			{
				axiom: "fault-element-matches",
				prop: law.SingleFault(winGen, func(w boundedWindow) []lawDiagFinding {
					if w.Limit <= 0 {
						return []lawDiagFinding{{code: "E_BAD_LIMIT", fields: []string{"wrong_field"}}}
					}
					return lintFindings(w)
				}, nil, findingDiff, findingFaults),
				wantSubstring: "index 0 mismatch",
			},
		},
		assay.WithChecks(50),
		assay.WithSeed(19),
	)

	// 7d. SingleFault over boolean predicate R = bool (clean = true, Want = false).
	isValidWindow := func(w boundedWindow) bool {
		return validWindow(w) == nil
	}
	boolFaults := []law.Fault[boundedWindow, bool]{
		{
			Name:  "negative-lo",
			Apply: winFaults[0].Apply,
			Want:  false,
		},
		{
			Name:  "non-positive-limit",
			Apply: winFaults[2].Apply,
			Want:  false,
		},
	}
	verifyLawDuality(t, "SingleFault_BoolPredicate",
		law.SingleFault(winGen, isValidWindow, true, law.Equal[bool](), boolFaults),
		[]lawAxiomFault{
			{
				axiom: "baseline-true",
				prop: law.SingleFault(winGen, func(w boundedWindow) bool {
					return w.Hi < 2 && isValidWindow(w)
				}, true, law.Equal[bool](), boolFaults),
				wantSubstring: "SingleFault: baseline eval",
			},
			{
				axiom: "fault-false",
				prop: law.SingleFault(winGen, func(w boundedWindow) bool {
					return w.Lo >= 0
				}, true, law.Equal[bool](), boolFaults),
				wantSubstring: "matched clean baseline true, want false",
			},
		},
		assay.WithChecks(50),
		assay.WithSeed(19),
	)
}

type lawDiagFinding struct {
	code   string
	fields []string
}

func (a lawDiagFinding) Equal(b lawDiagFinding) bool {
	return a.code == b.code && slices.Equal(a.fields, b.fields)
}
