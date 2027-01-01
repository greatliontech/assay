package law_test

import (
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"sync"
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

	// 1b. BijectionRoundTrip + Bijection.Inverse: valid typed A <-> B bijection + 3 single-axiom negative controls.
	type splitU16 struct {
		Hi byte
		Lo byte
	}
	splitGen := assay.Custom(func(at *assay.T) splitU16 {
		return splitU16{
			Hi: assay.Int[byte]().Draw(at, "hi"),
			Lo: assay.Int[byte]().Draw(at, "lo"),
		}
	})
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

	// Bijection.Inverse swaps Forward and Reverse cleanly (and Inverse().Inverse() restores A <-> B).
	verifyLawDuality(t, "BijectionInverseRoundTrip",
		law.BijectionRoundTrip(splitGen, goodBij.Inverse(), law.Equal[splitU16]()),
		[]lawAxiomFault{
			{
				axiom: "inverse-forward-was-reverse",
				prop: law.BijectionRoundTrip(splitGen, (law.Bijection[uint16, splitU16]{
					Forward: goodBij.Forward,
					Reverse: func(splitU16) (uint16, error) { return 0, errTestDecode },
				}).Inverse(), law.Equal[splitU16]()),
				wantSubstring: "BijectionRoundTrip: Forward",
			},
			{
				axiom: "double-inverse-restores",
				prop: law.BijectionRoundTrip(u16Gen, (law.Bijection[uint16, splitU16]{
					Forward: goodBij.Forward,
					Reverse: func(s splitU16) (uint16, error) {
						v, _ := goodBij.Reverse(s)
						return v ^ 1, nil
					},
				}).Inverse().Inverse(), u16Diff),
				wantSubstring: "BijectionRoundTrip: reversed value mismatch",
			},
		},
	)

	// 1c. BijectionCanonical: valid canonical int <-> decimal string bijection + 9 single-axiom negative controls.
	decRangeGen := assay.Range(0, 999)
	decProbeGen := assay.OneOf(
		assay.String(0, 5, assay.Alphabet("0123456789+- ")),
		assay.Just("007"),
		assay.Just("+5"),
	)
	strictDecBij := law.Bijection[int, string]{
		Forward: func(n int) (string, error) {
			if n < 0 || n > 999 {
				return "", errTestEncode
			}
			return strconv.Itoa(n), nil
		},
		Reverse: func(s string) (int, error) {
			if s == "" || (len(s) > 1 && s[0] == '0') {
				return 0, errTestDecode
			}
			for i := range len(s) {
				if s[i] < '0' || s[i] > '9' {
					return 0, errTestDecode
				}
			}
			n, err := strconv.Atoi(s)
			if err != nil || n < 0 || n > 999 {
				return 0, errTestDecode
			}
			return n, nil
		},
	}
	type altInt struct {
		N   int
		Alt bool
	}
	altIntGen := assay.Map(decRangeGen, func(n int) altInt { return altInt{N: n} })

	verifyLawDuality(t, "BijectionCanonical",
		law.BijectionCanonical(decRangeGen, decProbeGen, strictDecBij, law.Equal[int](), law.Equal[string]()),
		[]lawAxiomFault{
			{
				axiom: "first-forward-succeeds",
				prop: law.BijectionCanonical(decRangeGen, decProbeGen, law.Bijection[int, string]{
					Forward: func(int) (string, error) { return "", errTestEncode },
					Reverse: strictDecBij.Reverse,
				}, law.Equal[int](), law.Equal[string]()),
				wantSubstring: "BijectionCanonical: first Forward",
			},
			{
				axiom: "second-forward-succeeds",
				prop: func() func(*assay.T) {
					var calls int
					return law.BijectionCanonical(decRangeGen, decProbeGen, law.Bijection[int, string]{
						Forward: func(n int) (string, error) {
							calls++
							if calls%2 == 0 {
								return "", errTestEncode
							}
							return strictDecBij.Forward(n)
						},
						Reverse: strictDecBij.Reverse,
					}, law.Equal[int](), law.Equal[string]())
				}(),
				wantSubstring: "BijectionCanonical: second Forward",
			},
			{
				axiom: "forward-determinism",
				prop: func() func(*assay.T) {
					var toggle bool
					return law.BijectionCanonical(decRangeGen, decProbeGen, law.Bijection[int, string]{
						Forward: func(n int) (string, error) {
							toggle = !toggle
							if toggle {
								return strconv.Itoa(n), nil
							}
							return "0" + strconv.Itoa(n), nil
						},
						Reverse: strconv.Atoi,
					}, law.Equal[int](), law.Equal[string]())
				}(),
				wantSubstring: "BijectionCanonical: non-deterministic Forward",
			},
			{
				axiom: "round-trip-reverse-succeeds",
				prop: law.BijectionCanonical(decRangeGen, decProbeGen, law.Bijection[int, string]{
					Forward: strictDecBij.Forward,
					Reverse: func(string) (int, error) { return 0, errTestDecode },
				}, law.Equal[int](), law.Equal[string]()),
				wantSubstring: "BijectionCanonical: Reverse(",
			},
			{
				axiom: "round-trip-value-preserved",
				prop: law.BijectionCanonical(decRangeGen, decProbeGen, law.Bijection[int, string]{
					Forward: strictDecBij.Forward,
					Reverse: func(s string) (int, error) {
						v, err := strictDecBij.Reverse(s)
						if err != nil {
							return 0, err
						}
						return (v + 1) % 1000, nil
					},
				}, law.Equal[int](), law.Equal[string]()),
				wantSubstring: "BijectionCanonical: reversed value mismatch",
			},
			{
				axiom: "round-trip-reforward-succeeds",
				prop: law.BijectionCanonical(altIntGen, decProbeGen, law.Bijection[altInt, string]{
					Forward: func(a altInt) (string, error) {
						if a.Alt {
							return "", errTestEncode
						}
						return strictDecBij.Forward(a.N)
					},
					Reverse: func(s string) (altInt, error) {
						n, err := strictDecBij.Reverse(s)
						if err != nil {
							return altInt{}, err
						}
						return altInt{N: n, Alt: true}, nil
					},
				}, law.Diff[altInt](func(got, want altInt) string {
					if got.N == want.N {
						return ""
					}
					return "n mismatch"
				}), law.Equal[string]()),
				wantSubstring: "BijectionCanonical: re-forward Forward",
			},
			{
				axiom: "round-trip-forward-stability",
				prop: law.BijectionCanonical(altIntGen, decProbeGen, law.Bijection[altInt, string]{
					Forward: func(a altInt) (string, error) {
						if a.Alt {
							return "alt:" + strconv.Itoa(a.N), nil
						}
						return strconv.Itoa(a.N), nil
					},
					Reverse: func(s string) (altInt, error) {
						n, err := strictDecBij.Reverse(s)
						if err != nil {
							return altInt{}, err
						}
						return altInt{N: n, Alt: true}, nil
					},
				}, law.Diff[altInt](func(got, want altInt) string {
					if got.N == want.N {
						return ""
					}
					return "n mismatch"
				}), law.Equal[string]()),
				wantSubstring: "BijectionCanonical: round-trip Forward mismatch",
			},
			{
				axiom: "non-canonical-reverse-strictness",
				prop: law.BijectionCanonical(decRangeGen, decProbeGen, law.Bijection[int, string]{
					Forward: strictDecBij.Forward,
					// strconv.Atoi accepts leading zeros ("007") and leading "+" ("+5")!
					Reverse: func(s string) (int, error) {
						n, err := strconv.Atoi(s)
						if err != nil || n < 0 || n > 999 {
							return 0, errTestDecode
						}
						return n, nil
					},
				}, law.Equal[int](), law.Equal[string]()),
				wantSubstring: "BijectionCanonical: Reverse accepted non-canonical",
			},
			{
				axiom: "non-canonical-reversed-value-forwardable",
				prop: law.BijectionCanonical(decRangeGen, assay.Sample("500", "2500"), law.Bijection[int, string]{
					Forward: strictDecBij.Forward,
					Reverse: func(s string) (int, error) {
						// Accepts "2500" > 999 even though Forward rejects > 999!
						return strconv.Atoi(s)
					},
				}, law.Equal[int](), law.Equal[string]()),
				wantSubstring: "but Forward(",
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
	canon12FaultCodec := func(lead byte, acceptExtra func([]byte) (uint16, bool)) law.Codec[uint16] {
		return law.Codec[uint16]{
			Encode: func(v uint16) ([]byte, error) {
				return []byte{lead, 'A', 'N', 'O', 'N', '[', byte(v >> 8), byte(v), ']', 'E', 'N', 'D'}, nil
			},
			Decode: func(b []byte) (uint16, error) {
				if len(b) == 12 && b[0] == lead && string(b[1:6]) == "ANON[" && string(b[8:12]) == "]END" {
					return binary.BigEndian.Uint16(b[6:8]), nil
				}
				if v, ok := acceptExtra(b); ok {
					return v, nil
				}
				return 0, errTestDecode
			},
		}
	}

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
				prop: law.Canonical(u16Gen, canon12FaultCodec('C', func(b []byte) (uint16, bool) {
					if len(b) == 13 && string(b[1:7]) == "CANON[" && string(b[9:13]) == "]END" {
						return binary.BigEndian.Uint16(b[7:9]), true
					}
					return 0, false
				})),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-trailing-inserted-strictness",
				prop: law.Canonical(u16Gen, canon12FaultCodec('C', func(b []byte) (uint16, bool) {
					if len(b) > 12 && string(b[:6]) == "CANON[" && string(b[8:12]) == "]END" {
						return binary.BigEndian.Uint16(b[6:8]), true
					}
					return 0, false
				})),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-flipped-first-byte-strictness",
				prop: law.Canonical(u16Gen, canon12FaultCodec('C', func(b []byte) (uint16, bool) {
					if len(b) == 12 && string(b[1:6]) == "ANON[" && string(b[8:12]) == "]END" {
						return binary.BigEndian.Uint16(b[6:8]), true
					}
					return 0, false
				})),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-flipped-zero-alias-strictness",
				prop: law.Canonical(u16Gen, canon12FaultCodec(0x01, func(b []byte) (uint16, bool) {
					if len(b) == 12 && b[0] == 0x00 && string(b[1:6]) == "ANON[" && string(b[8:12]) == "]END" {
						return binary.BigEndian.Uint16(b[6:8]), true
					}
					return 0, false
				})),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-flipped-last-byte-strictness",
				prop: law.Canonical(u16Gen, canon12FaultCodec('C', func(b []byte) (uint16, bool) {
					if len(b) == 12 && string(b[:6]) == "CANON[" && string(b[8:11]) == "]EN" {
						return binary.BigEndian.Uint16(b[6:8]), true
					}
					return 0, false
				})),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-deleted-prefix-strictness",
				prop: law.Canonical(u16Gen, canon12FaultCodec('C', func(b []byte) (uint16, bool) {
					if len(b) == 11 && string(b[:5]) == "ANON[" && string(b[7:11]) == "]END" {
						return binary.BigEndian.Uint16(b[5:7]), true
					}
					return 0, false
				})),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-deleted-multibyte-trailer-strictness",
				prop: law.Canonical(u16Gen, canon12FaultCodec('C', func(b []byte) (uint16, bool) {
					if len(b) >= 8 && len(b) <= 10 && string(b[:6]) == "CANON[" {
						return binary.BigEndian.Uint16(b[6:8]), true
					}
					return 0, false
				})),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
			{
				axiom: "non-canonical-mutated-deleted-last-byte-strictness",
				prop: law.Canonical(u16Gen, canon12FaultCodec('C', func(b []byte) (uint16, bool) {
					if len(b) == 11 && string(b[:6]) == "CANON[" && string(b[8:11]) == "]EN" {
						return binary.BigEndian.Uint16(b[6:8]), true
					}
					return 0, false
				})),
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
		assay.WithChecks(200),
		assay.WithSeed(19),
	)

	// 2b. Oversized len(refEnc)+16 > 64 raw-probe boundary in Canonical:
	//     49-byte canonical frame: mutated arms 1..3 have len(b) <= 49+4 = 53, and
	//     default 64-byte raw probes have len(b) <= 64, so len(b) == 65 is reachable
	//     strictly via Arm 0 Bytes(0, max(64, 49+16)) = Bytes(0, 65)!
	magic47 := []byte("ASSAY_CANONICAL_49B_FRAME_HEADER_0123456789ABCD")
	frame49Codec := law.Codec[uint16]{
		Encode: func(v uint16) ([]byte, error) {
			out := make([]byte, 49)
			copy(out, magic47)
			binary.BigEndian.PutUint16(out[47:49], v)
			return out, nil
		},
		Decode: func(b []byte) (uint16, error) {
			if len(b) != 49 || string(b[:47]) != string(magic47) {
				return 0, errTestDecode
			}
			return binary.BigEndian.Uint16(b[47:49]), nil
		},
	}
	verifyLawDuality(t, "Canonical_LargeFrameRawOver64",
		law.Canonical(u16Gen, frame49Codec),
		[]lawAxiomFault{
			{
				axiom: "raw-probe-exceeding-64-bytes",
				prop: law.Canonical(u16Gen, law.Codec[uint16]{
					Encode: frame49Codec.Encode,
					Decode: func(b []byte) (uint16, error) {
						if len(b) == 65 {
							return 0, nil
						}
						return frame49Codec.Decode(b)
					},
				}),
				wantSubstring: "Canonical: Decode accepted non-canonical bytes",
			},
		},
		assay.WithChecks(300),
		assay.WithSeed(7),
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

	// 7. DecodeNoPanic: valid + 7 single-axiom negative controls (including >64-byte raw probe).
	type reencState struct {
		Val            uint16
		PoisonReencode bool
	}
	reencGen := assay.Map(u16Gen, func(v uint16) reencState {
		return reencState{Val: v, PoisonReencode: false}
	})
	dnp10FaultCodec := func(onProbe func([]byte)) law.Codec[uint16] {
		return law.Codec[uint16]{
			Encode: func(v uint16) ([]byte, error) {
				return []byte{'D', 'N', 'P', 'M', 'G', 'C', '!', 0x00, byte(v >> 8), byte(v)}, nil
			},
			Decode: func(b []byte) (uint16, error) {
				onProbe(b)
				if len(b) == 10 && string(b[:7]) == "DNPMGC!" && b[7] == 0x00 {
					return binary.BigEndian.Uint16(b[8:10]), nil
				}
				return 0, errTestDecode
			},
		}
	}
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
				axiom: "decode-raw-over-64-bytes-no-panic",
				prop: law.DecodeNoPanic(u16Gen, law.Codec[uint16]{
					Encode: frame49Codec.Encode,
					Decode: func(b []byte) (uint16, error) {
						if len(b) == 65 {
							panic("raw-over-64-boom")
						}
						return frame49Codec.Decode(b)
					},
				}),
				wantSubstring: "raw-over-64-boom",
			},
			{
				axiom: "decode-mutated-inserted-no-panic",
				prop: law.DecodeNoPanic(u16Gen, dnp10FaultCodec(func(b []byte) {
					if len(b) > 10 && string(b[:7]) == "DNPMGC!" {
						panic("mutated-inserted-boom")
					}
				})),
				wantSubstring: "mutated-inserted-boom",
			},
			{
				axiom: "decode-mutated-flipped-no-panic",
				prop: law.DecodeNoPanic(u16Gen, dnp10FaultCodec(func(b []byte) {
					if len(b) == 10 && string(b[:7]) == "DNPMGC!" && b[7] != 0x00 {
						panic("mutated-flipped-flag-boom")
					}
				})),
				wantSubstring: "mutated-flipped-flag-boom",
			},
			{
				axiom: "decode-mutated-deleted-no-panic",
				prop: law.DecodeNoPanic(u16Gen, dnp10FaultCodec(func(b []byte) {
					if len(b) < 10 && len(b) >= 7 && string(b[:7]) == "DNPMGC!" {
						panic("mutated-deleted-truncated-boom")
					}
				})),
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
		assay.WithChecks(300),
		assay.WithSeed(19),
	)
}

func TestDifferentialAndAlgebraicLawsPositiveAndSingleAxiomNegativeDuality(t *testing.T) {
	// 1a. Differential (single-return pure value and error-only functions via ErrDiff = Diff[error]).
	inGen := assay.Range(-20, 20)
	refFloorHalf := law.Pure(func(x int) int {
		if x >= 0 {
			return x / 2
		}
		return (x - 1) / 2
	})
	verifyLawDuality(t, "Differential_Value",
		law.Differential(inGen, law.Pure(func(x int) int {
			return x >> 1
		}), refFloorHalf, law.Equal[int]()),
		[]lawAxiomFault{
			{
				axiom: "output-agreement",
				prop: law.Differential(inGen, law.Pure(func(x int) int {
					return x / 2
				}), refFloorHalf, law.Equal[int]()),
				wantSubstring: "Differential: output mismatch",
			},
		},
	)

	refCheckNonNeg := law.Pure(func(x int) error {
		if x < 0 {
			return errTestDomain
		}
		return nil
	})
	verifyLawDuality(t, "Differential_ErrorOnly",
		law.Differential(inGen, law.Pure(func(x int) error {
			if x < 0 {
				return errTestDomain
			}
			return nil
		}), refCheckNonNeg, law.ErrIs(errTestDomain, errTestDomainB)),
		[]lawAxiomFault{
			{
				axiom: "error-output-agreement",
				prop: law.Differential(inGen, law.Pure(func(x int) error {
					if x < 0 {
						return errTestDomainB
					}
					return nil
				}), refCheckNonNeg, law.ErrIs(errTestDomain, errTestDomainB)),
				wantSubstring: "Differential: output mismatch",
			},
		},
	)

	// 1b. DifferentialErr: valid + 3 single-axiom negative controls (error-agreement, unclassified-error under ErrIs, value-agreement).
	refDiv2 := law.PureErr(func(x int) (int, error) {
		if x < 0 {
			return 0, errTestDomain
		}
		return x / 2, nil
	})
	errUnclassifiedSUT := errors.New("unclassified sut error")
	errUnclassifiedRef := errors.New("unclassified ref error")
	verifyLawDuality(t, "DifferentialErr",
		law.DifferentialErr(inGen, law.PureErr(func(x int) (int, error) {
			if x < 0 {
				return -999, errTestDomain
			}
			return x >> 1, nil
		}), refDiv2, law.Equal[int](), law.ErrIs(errTestDomain, errTestDomainB)),
		[]lawAxiomFault{
			{
				axiom: "error-agreement",
				prop: law.DifferentialErr(inGen, law.PureErr(func(x int) (int, error) {
					if x < 0 {
						return 0, errTestDomainB
					}
					return x / 2, nil
				}), refDiv2, law.Equal[int](), law.ErrIs(errTestDomain, errTestDomainB)),
				wantSubstring: "DifferentialErr: error mismatch",
			},
			{
				axiom: "unclassified-error-rejected",
				prop: law.DifferentialErr(inGen, law.PureErr(func(x int) (int, error) {
					if x < 0 {
						return 0, errUnclassifiedSUT
					}
					return x / 2, nil
				}), law.PureErr(func(x int) (int, error) {
					if x < 0 {
						return 0, errUnclassifiedRef
					}
					return x / 2, nil
				}), law.Equal[int](), law.ErrIs(errTestDomain, errTestDomainB)),
				wantSubstring: "unclassified error:",
			},
			{
				axiom: "value-agreement",
				prop: law.DifferentialErr(inGen, law.PureErr(func(x int) (int, error) {
					if x < 0 {
						return 0, errTestDomain
					}
					if x == 10 {
						return 99, nil
					}
					return x / 2, nil
				}), refDiv2, law.Equal[int](), law.ErrIs(errTestDomain, errTestDomainB)),
				wantSubstring: "DifferentialErr: value mismatch",
			},
		},
	)

	// 1c. DifferentialErr with ErrAs[*testCoordErr]: valid structured error coordinate agreement
	//     + 5 single-axiom negative controls (coordinate mismatch, SUT non-matching error,
	//     both SUT and Ref non-matching error failing closed, and typed-nil pointer failing closed).
	refCoordOracle := law.PureErr(func(x int) (int, error) {
		if x < 0 {
			return 0, &testCoordErr{Kind: "neg", Path: "/num", Offset: x}
		}
		return x * 2, nil
	})
	verifyLawDuality(t, "DifferentialErr_ErrAs",
		law.DifferentialErr(inGen, law.PureErr(func(x int) (int, error) {
			if x < 0 {
				return -1, fmt.Errorf("sut wrap: %w", &testCoordErr{Kind: "neg", Path: "/num", Offset: x})
			}
			return x + x, nil
		}), refCoordOracle, law.Equal[int](), testCoordErrDiff()),
		[]lawAxiomFault{
			{
				axiom: "error-presence-agreement",
				prop: law.DifferentialErr(inGen, law.PureErr(func(x int) (int, error) {
					return x * 2, nil
				}), refCoordOracle, law.Equal[int](), testCoordErrDiff()),
				wantSubstring: "error presence mismatch:",
			},
			{
				axiom: "structured-coordinate-agreement",
				prop: law.DifferentialErr(inGen, law.PureErr(func(x int) (int, error) {
					if x < 0 {
						return 0, &testCoordErr{Kind: "neg", Path: "/num", Offset: x - 1}
					}
					return x * 2, nil
				}), refCoordOracle, law.Equal[int](), testCoordErrDiff()),
				wantSubstring: "DifferentialErr: error mismatch",
			},
			{
				axiom: "sut-error-type-matches-target",
				prop: law.DifferentialErr(inGen, law.PureErr(func(x int) (int, error) {
					if x < 0 {
						return 0, errUnclassifiedSUT
					}
					return x * 2, nil
				}), refCoordOracle, law.Equal[int](), testCoordErrDiff()),
				wantSubstring: "does not match target type",
			},
			{
				axiom: "both-unmatched-errors-fail-closed",
				prop: law.DifferentialErr(inGen, law.PureErr(func(x int) (int, error) {
					if x < 0 {
						return 0, errUnclassifiedSUT
					}
					return x * 2, nil
				}), law.PureErr(func(x int) (int, error) {
					if x < 0 {
						return 0, errUnclassifiedSUT
					}
					return x * 2, nil
				}), law.Equal[int](), testCoordErrDiff()),
				wantSubstring: "does not match target type",
			},
			{
				axiom: "typed-nil-target-fails-closed",
				prop: law.DifferentialErr(inGen, law.PureErr(func(x int) (int, error) {
					if x < 0 {
						return 0, error((*testCoordErr)(nil))
					}
					return x * 2, nil
				}), refCoordOracle, law.Equal[int](), testCoordErrDiff()),
				wantSubstring: "nil target:",
			},
		},
	)

	// 2. TotalOrder (with diff != nil) and TotalOrder preorder (with diff == nil):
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
	mixedIncompCmp := func(a, b int) int {
		if a == 0 && b == 1 {
			return -1
		}
		if a == 1 && b == 0 {
			return 1
		}
		return 0
	}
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
	clamp0To5 := law.Pure(func(x int) int {
		if x < 0 {
			return 0
		}
		if x > 5 {
			return 5
		}
		return x
	})
	verifyLawDuality(t, "Idempotent",
		law.Idempotent(intDom, clamp0To5, law.Equal[int]()),
		[]lawAxiomFault{
			{
				axiom:         "idempotence",
				prop:          law.Idempotent(intDom, law.Pure(func(x int) int { return x + 1 }), law.Equal[int]()),
				wantSubstring: "Idempotent:",
			},
		},
	)

	// 4. Commutative (including distinct input V and result R types): valid + negative control.
	verifyLawDuality(t, "Commutative",
		law.Commutative(intDom, law.Pure2(func(a, b int) [2]int {
			if a <= b {
				return [2]int{a, b}
			}
			return [2]int{b, a}
		}), law.Equal[[2]int]()),
		[]lawAxiomFault{
			{
				axiom:         "commutativity",
				prop:          law.Commutative(intDom, law.Pure2(func(a, b int) int { return a - b }), law.Equal[int]()),
				wantSubstring: "Commutative:",
			},
		},
	)

	// 5. Associative (using non-commutative, non-idempotent string concatenation as valid control!):
	strDom := assay.String(0, 5, assay.ASCII())
	verifyLawDuality(t, "Associative",
		law.Associative(strDom, law.Pure2(func(a, b string) string { return a + b }), law.Equal[string]()),
		[]lawAxiomFault{
			{
				axiom:         "associativity",
				prop:          law.Associative(intDom, law.Pure2(func(a, b int) int { return a - b }), law.Equal[int]()),
				wantSubstring: "Associative:",
			},
		},
	)

	// 6. JoinSemilattice: valid max(a, b) + 3 independent single-axiom negative controls,
	//    explicitly verifying each negative control satisfies its 2 sibling axioms!
	u8Dom := assay.Map(assay.Range(0, 3), func(v int) uint8 { return uint8(v) })
	u8Diff := law.Equal[uint8]()

	addU8 := func(a, b uint8) uint8 { return a + b }
	leftBandU8 := func(a, _ uint8) uint8 { return a }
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

	baseTemp := t.TempDir()
	for _, sibCheck := range []struct {
		name string
		prop func(*assay.T)
	}{
		{"addU8_is_Commutative", law.Commutative(u8Dom, law.Pure2(addU8), u8Diff)},
		{"addU8_is_Associative", law.Associative(u8Dom, law.Pure2(addU8), u8Diff)},
		{"leftBandU8_is_Idempotent", law.Idempotent(u8Dom, law.Pure(func(x uint8) uint8 { return leftBandU8(x, x) }), u8Diff)},
		{"leftBandU8_is_Associative", law.Associative(u8Dom, law.Pure2(leftBandU8), u8Diff)},
		{"rpsJoin_is_Idempotent", law.Idempotent(rpsDom, law.Pure(func(x uint8) uint8 { return rpsJoin(x, x) }), u8Diff)},
		{"rpsJoin_is_Commutative", law.Commutative(rpsDom, law.Pure2(rpsJoin), u8Diff)},
	} {
		expectCheckPass(t, baseTemp, sibCheck.name, sibCheck.prop, assay.MustExhaust(128))
	}

	maxU8 := law.Pure2(func(a, b uint8) uint8 {
		if a >= b {
			return a
		}
		return b
	})
	verifyLawDuality(t, "JoinSemilattice",
		law.JoinSemilattice(rpsDom, maxU8, u8Diff),
		[]lawAxiomFault{
			{
				axiom:         "idempotence",
				prop:          law.JoinSemilattice(u8Dom, law.Pure2(addU8), u8Diff),
				wantSubstring: "JoinSemilattice: idempotence violated",
			},
			{
				axiom:         "commutativity",
				prop:          law.JoinSemilattice(u8Dom, law.Pure2(leftBandU8), u8Diff),
				wantSubstring: "JoinSemilattice: commutativity violated",
			},
			{
				axiom:         "associativity",
				prop:          law.JoinSemilattice(rpsDom, law.Pure2(rpsJoin), u8Diff),
				wantSubstring: "JoinSemilattice: associativity violated",
			},
		},
		assay.MustExhaust(128),
	)

	// 7a. SingleFault over R = error: valid multi-fault validator + 5 single-axiom negative controls
	//     (including forgotten-sentinel unclassified error rejection under fail-closed ErrIs).
	type boundedWindow struct {
		Lo    int
		Hi    int
		Limit int
	}
	errWinNegative := errors.New("window lo < 0")
	errWinInverted := errors.New("window lo > hi")
	errWinZeroLim := errors.New("window limit <= 0")
	errWinWrong := errors.New("unrelated window error")
	errWinForgotten := errors.New("forgotten sentinel")

	winGen := assay.Custom(func(at *assay.T) boundedWindow {
		lo := assay.Range(0, 10).Draw(at, "lo")
		span := assay.Range(0, 10).Draw(at, "span")
		lim := assay.Range(1, 5).Draw(at, "limit")
		return boundedWindow{Lo: lo, Hi: lo + span, Limit: lim}
	})
	validWindowFn := func(w boundedWindow) error {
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
	validWindow := law.Pure(validWindowFn)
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
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if err := validWindowFn(w); err != nil {
						return err
					}
					if w.Hi >= 2 {
						return errWinWrong
					}
					return nil
				}), nil, winErrDiff, winFaults),
				wantSubstring: "SingleFault: baseline eval",
			},
			{
				axiom: "fault-refused",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Lo < 0 {
						return errWinNegative
					}
					if w.Lo > w.Hi {
						return errWinInverted
					}
					return nil
				}), nil, winErrDiff, winFaults),
				wantSubstring: "matched clean baseline",
			},
			{
				axiom: "fault-outcome-matches",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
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
				}), nil, winErrDiff, winFaults),
				wantSubstring: "outcome mismatch",
			},
			{
				axiom: "forgotten-sentinel-fails-closed-under-erris",
				prop: law.SingleFault(
					winGen,
					law.Pure(func(w boundedWindow) error {
						if w.Limit <= 0 {
							return errors.New("completely wrong unlisted error")
						}
						return validWindowFn(w)
					}),
					nil,
					// Omits errWinForgotten!
					law.ErrIs(errWinNegative, errWinInverted),
					[]law.Fault[boundedWindow, error]{
						winFaults[0],
						law.PureFault("forgotten-limit-arm", errWinForgotten, func(w boundedWindow) boundedWindow {
							w.Limit = 0
							return w
						}),
					},
				),
				wantSubstring: "unclassified error:",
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

	// 7a2. SingleFault with ErrTarget, errors.Join multi-sentinel conjunctions, PureFault, When, and Check (Fault.Post).
	errCategory := errors.New("window validation error")
	evalStructured := func(badField string) func(*assay.T, boundedWindow) error {
		return law.Pure(func(w boundedWindow) error {
			if w.Lo < 0 {
				f := "lo"
				if badField != "" {
					f = badField
				}
				return &lawDomainErr{field: f, lo: w.Lo, hi: w.Hi, category: errCategory, cause: errWinNegative}
			}
			if w.Lo > w.Hi {
				return &lawDomainErr{field: "bounds", lo: w.Lo, hi: w.Hi, category: errCategory, cause: errWinInverted}
			}
			return nil
		})
	}
	structuredFaults := []law.Fault[boundedWindow, error]{
		law.PureFault("neg-lo", errors.Join(errCategory, errWinNegative), func(w boundedWindow) boundedWindow {
			w.Lo = -1 - w.Limit
			return w
		}).Check(func(base, faulted boundedWindow, got error) string {
			var de *lawDomainErr
			if !errors.As(got, &de) || de.field != "lo" || de.lo != faulted.Lo || de.hi != base.Hi {
				return fmt.Sprintf("got domain coords %+v, want field=lo lo=%d hi=%d", de, faulted.Lo, base.Hi)
			}
			return ""
		}),
		law.PureFault("inverted", errors.Join(errCategory, errWinInverted), func(w boundedWindow) boundedWindow {
			w.Lo = w.Hi + 1
			return w
		}).When(func(w boundedWindow) bool {
			return w.Hi >= 0
		}),
	}
	verifyLawDuality(t, "SingleFault_ErrTargetAndPost",
		law.SingleFault(winGen, evalStructured(""), nil, law.ErrTarget(), structuredFaults),
		[]lawAxiomFault{
			{
				axiom: "missing-joined-cause-target",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Lo < 0 {
						// Matches errCategory, missing errWinNegative!
						return &lawDomainErr{field: "lo", lo: w.Lo, hi: w.Hi, category: errCategory, cause: errWinWrong}
					}
					if w.Lo > w.Hi {
						return &lawDomainErr{field: "bounds", lo: w.Lo, hi: w.Hi, category: errCategory, cause: errWinInverted}
					}
					return nil
				}), nil, law.ErrTarget(), structuredFaults),
				wantSubstring: "error target mismatch:",
			},
			{
				axiom:         "dynamic-post-coordinate-check",
				prop:          law.SingleFault(winGen, evalStructured("wrong_field"), nil, law.ErrTarget(), structuredFaults),
				wantSubstring: "Post(",
			},
		},
		assay.WithChecks(50),
		assay.WithSeed(19),
	)

	// 7a3. SingleFault with ErrAs[*testCoordErr] and PureFaultFn + static PureFault:
	//      baseline-derived dynamic target coordinates, dynamic WantFn clean-baseline refusal,
	//      formatted dynamic want on clean match, ErrAs fail-closed non-matching and typed-nil checks,
	//      and optional Post invariant check.
	var errZeroLimitCoord error = &testCoordErr{Kind: "non-positive-limit", Path: "window.limit", Offset: 0}
	evalWindowCoord := law.Pure(func(w boundedWindow) error {
		if w.Lo < 0 {
			return fmt.Errorf("window: %w", &testCoordErr{Kind: "negative-lo", Path: "window.lo", Offset: w.Lo})
		}
		if w.Lo > w.Hi {
			return fmt.Errorf("window: %w", &testCoordErr{Kind: "inverted-bounds", Path: fmt.Sprintf("hi=%d", w.Hi), Offset: w.Lo})
		}
		if w.Limit <= 0 {
			return fmt.Errorf("window: %w", errZeroLimitCoord)
		}
		return nil
	})
	windowCoordFaults := []law.Fault[boundedWindow, error]{
		law.PureFaultFn(
			"neg-lo",
			func(w boundedWindow) boundedWindow {
				w.Lo = -1 - w.Limit
				return w
			},
			func(_, faulted boundedWindow) error {
				return &testCoordErr{Kind: "negative-lo", Path: "window.lo", Offset: faulted.Lo}
			},
		),
		law.PureFaultFn(
			"inverted",
			func(w boundedWindow) boundedWindow {
				w.Lo = w.Hi + 1
				return w
			},
			func(base, faulted boundedWindow) error {
				return &testCoordErr{Kind: "inverted-bounds", Path: fmt.Sprintf("hi=%d", base.Hi), Offset: faulted.Lo}
			},
		).When(func(w boundedWindow) bool {
			return w.Hi >= 0
		}).Check(func(base, faulted boundedWindow, _ error) string {
			if faulted.Lo != base.Hi+1 {
				return "unexpected faulted lo"
			}
			return ""
		}),
		law.PureFault("zero-limit", errZeroLimitCoord, func(w boundedWindow) boundedWindow {
			w.Limit = 0
			return w
		}),
	}
	verifyLawDuality(t, "SingleFault_ErrAsAndPureFaultFn",
		law.SingleFault(winGen, evalWindowCoord, nil, testCoordErrDiff(), windowCoordFaults),
		[]lawAxiomFault{
			{
				axiom: "baseline-clean",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Hi >= 2 {
						return errZeroLimitCoord
					}
					return evalWindowCoord(nil, w)
				}), nil, testCoordErrDiff(), windowCoordFaults),
				wantSubstring: "SingleFault: baseline eval",
			},
			{
				axiom: "dynamic-wantfn-distinct-from-clean",
				prop: law.SingleFault(winGen, evalWindowCoord, nil, testCoordErrDiff(), []law.Fault[boundedWindow, error]{
					windowCoordFaults[0],
					law.PureFaultFn(
						"clean-returning-wantfn",
						func(w boundedWindow) boundedWindow {
							w.Lo = -99
							return w
						},
						func(_, _ boundedWindow) error {
							return nil
						},
					),
				}),
				wantSubstring: "WantFn(",
			},
			{
				axiom: "fault-refused-formats-dynamic-want",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Lo < 0 {
						return nil
					}
					return evalWindowCoord(nil, w)
				}), nil, testCoordErrDiff(), windowCoordFaults),
				wantSubstring: `matched clean baseline nil, want &law_test.testCoordErr{Kind: "negative-lo"`,
			},
			{
				axiom: "dynamic-coordinate-agreement",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Lo > w.Hi {
						return &testCoordErr{Kind: "inverted-bounds", Path: fmt.Sprintf("hi=%d", w.Hi), Offset: w.Hi}
					}
					return evalWindowCoord(nil, w)
				}), nil, testCoordErrDiff(), windowCoordFaults),
				wantSubstring: "outcome mismatch:",
			},
			{
				axiom: "erras-rejects-unrelated-sentinel",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Lo < 0 {
						return errWinNegative
					}
					return evalWindowCoord(nil, w)
				}), nil, testCoordErrDiff(), windowCoordFaults),
				wantSubstring: "does not match target type",
			},
			{
				axiom: "erras-rejects-typed-nil-pointer",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Lo < 0 {
						return error((*testCoordErr)(nil))
					}
					return evalWindowCoord(nil, w)
				}), nil, testCoordErrDiff(), windowCoordFaults),
				wantSubstring: "nil target:",
			},
			{
				axiom: "post-invariant-after-wantfn",
				prop: law.SingleFault(winGen, evalWindowCoord, nil, testCoordErrDiff(), []law.Fault[boundedWindow, error]{
					windowCoordFaults[0],
					windowCoordFaults[1].Check(func(_, _ boundedWindow, _ error) string {
						return "post-hook-rejected"
					}),
					windowCoordFaults[2],
				}),
				wantSubstring: "Post(",
			},
		},
		assay.WithChecks(50),
		assay.WithSeed(19),
	)

	// 7a4. Heterogeneous SingleFault table under ErrTarget() + TargetAs + AllDiff:
	//      mixes a bare sentinel arm, two distinct *Error struct types (*testCoordErr and *lawDomainErr),
	//      errors.Join(errCategory, law.TargetAs(...)), PureFaultFn dynamic coordinates,
	//      wildcard got.Is immunity, typed-nil got fail-closed guard, and exact diff mismatch text propagation.
	errHeteroEmpty := errors.New("empty window limit")
	heteroCoordDiff := law.AllDiff(
		func(got, want *testCoordErr) string {
			if got == nil || want == nil {
				panic("TargetAs leaked nil *testCoordErr")
			}
			if got.Kind != want.Kind {
				return fmt.Sprintf("coord.Kind: got %q, want %q", got.Kind, want.Kind)
			}
			return ""
		},
		func(got, want *testCoordErr) string {
			if got.Path != want.Path || got.Offset != want.Offset {
				return fmt.Sprintf("coord.Location: got %s@%d, want %s@%d", got.Path, got.Offset, want.Path, want.Offset)
			}
			return ""
		},
	)
	heteroDomainDiff := func(got, want *lawDomainErr) string {
		if got == nil || want == nil {
			panic("TargetAs leaked nil *lawDomainErr")
		}
		if got.field != want.field || got.lo != want.lo || got.hi != want.hi {
			return fmt.Sprintf("domain.Bounds: got %s[%d,%d], want %s[%d,%d]",
				got.field, got.lo, got.hi, want.field, want.lo, want.hi)
		}
		return ""
	}
	evalHeteroWindow := law.Pure(func(w boundedWindow) error {
		if w.Limit == 0 {
			return errHeteroEmpty
		}
		if w.Lo < 0 {
			return fmt.Errorf("window: %w: %w", errCategory, &testCoordErr{
				Kind:   "negative-lo",
				Path:   "window.lo",
				Offset: w.Lo,
			})
		}
		if w.Lo > w.Hi {
			return &lawDomainErr{
				field:    "window.bounds",
				lo:       w.Lo,
				hi:       w.Hi,
				category: errCategory,
				cause:    errWinInverted,
			}
		}
		return nil
	})
	heteroFaults := []law.Fault[boundedWindow, error]{
		law.PureFault("bare-sentinel-zero-limit", errHeteroEmpty, func(w boundedWindow) boundedWindow {
			w.Limit = 0
			return w
		}),
		law.PureFault(
			"joined-coord-fixed-neg-lo",
			errors.Join(
				errCategory,
				law.TargetAs(&testCoordErr{Kind: "negative-lo", Path: "window.lo", Offset: -42}, heteroCoordDiff),
			),
			func(w boundedWindow) boundedWindow {
				w.Lo = -42
				w.Hi = max(0, w.Hi)
				return w
			},
		),
		law.PureFaultFn(
			"dynamic-domain-inverted-bounds",
			func(w boundedWindow) boundedWindow {
				w.Lo = w.Hi + 1
				return w
			},
			func(base, faulted boundedWindow) error {
				return errors.Join(
					errCategory,
					errWinInverted,
					law.TargetAs(&lawDomainErr{
						field: "window.bounds",
						lo:    faulted.Lo,
						hi:    base.Hi,
					}, heteroDomainDiff),
				)
			},
		).When(func(w boundedWindow) bool {
			return w.Hi >= 0
		}),
	}
	verifyLawDuality(t, "SingleFault_HeterogeneousErrTargetAndTargetAs",
		law.SingleFault(winGen, evalHeteroWindow, nil, law.ErrTarget(), heteroFaults),
		[]lawAxiomFault{
			{
				axiom: "bare-sentinel-arm-mismatch",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Limit == 0 {
						return errWinWrong
					}
					return evalHeteroWindow(nil, w)
				}), nil, law.ErrTarget(), heteroFaults),
				wantSubstring: "does not match target empty window limit",
			},
			{
				axiom: "coord-diff-field-text-propagated",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Lo < 0 {
						return fmt.Errorf("window: %w: %w", errCategory, &testCoordErr{
							Kind:   "negative-lo",
							Path:   "window.lo",
							Offset: -99,
						})
					}
					return evalHeteroWindow(nil, w)
				}), nil, law.ErrTarget(), heteroFaults),
				wantSubstring: "error target mismatch: coord.Location: got window.lo@-99, want window.lo@-42",
			},
			{
				axiom: "second-struct-dynamic-bounds-propagated",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Lo > w.Hi {
						return &lawDomainErr{
							field:    "window.bounds",
							lo:       w.Hi,
							hi:       w.Hi,
							category: errCategory,
							cause:    errWinInverted,
						}
					}
					return evalHeteroWindow(nil, w)
				}), nil, law.ErrTarget(), heteroFaults),
				wantSubstring: "error target mismatch: domain.Bounds: got window.bounds[",
			},
			{
				axiom: "missing-joined-category-rejected",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Lo < 0 {
						return &testCoordErr{Kind: "negative-lo", Path: "window.lo", Offset: -42}
					}
					return evalHeteroWindow(nil, w)
				}), nil, law.ErrTarget(), heteroFaults),
				wantSubstring: "does not match target window validation error",
			},
			{
				axiom: "wildcard-is-cannot-bypass-joined-targetas",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Lo < 0 {
						return wildcardIsErr{cause: errCategory}
					}
					return evalHeteroWindow(nil, w)
				}), nil, law.ErrTarget(), heteroFaults),
				wantSubstring: "errors.As(*law_test.testCoordErr) mismatch: got law_test.wildcardIsErr",
			},
			{
				axiom: "wildcard-is-cannot-bypass-root-targetas",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Lo < 0 {
						return wildcardIsErr{cause: errCategory}
					}
					return evalHeteroWindow(nil, w)
				}), nil, law.ErrTarget(), []law.Fault[boundedWindow, error]{
					heteroFaults[0],
					law.PureFault(
						"root-targetas-neg-lo",
						law.TargetAs(&testCoordErr{Kind: "negative-lo", Path: "window.lo", Offset: -42}, heteroCoordDiff),
						func(w boundedWindow) boundedWindow {
							w.Lo = -42
							w.Hi = max(0, w.Hi)
							return w
						},
					),
					heteroFaults[2],
				}),
				wantSubstring: "errors.As(*law_test.testCoordErr) mismatch: got law_test.wildcardIsErr",
			},
			{
				axiom: "typed-nil-struct-fails-closed",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Lo < 0 {
						return errors.Join(errCategory, error((*testCoordErr)(nil)))
					}
					return evalHeteroWindow(nil, w)
				}), nil, law.ErrTarget(), heteroFaults),
				wantSubstring: "nil target: got *errors.joinError resolved to nil *law_test.testCoordErr",
			},
			{
				axiom: "root-targetas-noop-sut-matched-clean-formats-targetas",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) error {
					if w.Lo < 0 {
						return nil
					}
					return evalHeteroWindow(nil, w)
				}), nil, law.ErrTarget(), []law.Fault[boundedWindow, error]{
					heteroFaults[0],
					law.PureFault(
						"root-targetas-neg-lo",
						law.TargetAs(&testCoordErr{Kind: "negative-lo", Path: "window.lo", Offset: -42}, heteroCoordDiff),
						func(w boundedWindow) boundedWindow {
							w.Lo = -42
							w.Hi = max(0, w.Hi)
							return w
						},
					),
					heteroFaults[2],
				}),
				wantSubstring: `matched clean baseline nil, want TargetAs[*law_test.testCoordErr](&law_test.testCoordErr{Kind: "negative-lo", Path: "window.lo", Offset: -42})`,
			},
		},
		assay.WithChecks(50),
		assay.WithSeed(19),
	)

	// 7b. SingleFault over non-comparable struct slices R = []richDiag using SliceDiff(Equaler[richDiag]()).
	lintFindingsFn := func(w boundedWindow) []richDiag {
		var out []richDiag
		if w.Lo < 0 {
			out = append(out, richDiag{code: "E_NEG_LO", label: "Lo", tags: []string{"lo"}})
		}
		if w.Lo > w.Hi {
			out = append(out, richDiag{code: "E_INVERTED", label: "Bounds", tags: []string{"lo", "hi"}})
		}
		if w.Limit <= 0 {
			out = append(out, richDiag{code: "E_BAD_LIMIT", label: "Limit", tags: []string{"limit"}})
		}
		if len(out) == 0 && w.Lo%2 == 0 {
			return []richDiag{}
		}
		return out
	}
	findingDiff := law.SliceDiff(law.Equaler[richDiag]())
	findingFaults := []law.Fault[boundedWindow, []richDiag]{
		{
			Name: "negative-lo",
			Apply: func(at *assay.T, w boundedWindow) boundedWindow {
				w.Lo = -assay.Range(1, 10).Draw(at, "neg_lo")
				w.Hi = max(0, w.Hi)
				return w
			},
			Want: []richDiag{{code: "E_NEG_LO", label: "lo", tags: []string{"lo"}}},
		},
		{
			Name: "inverted-bounds",
			Pre:  func(w boundedWindow) bool { return w.Hi > 0 },
			Apply: func(at *assay.T, w boundedWindow) boundedWindow {
				w.Lo = w.Hi + assay.Range(1, 5).Draw(at, "over")
				return w
			},
			Want: []richDiag{{code: "E_INVERTED", label: "bounds", tags: []string{"lo", "hi"}}},
		},
		{
			Name: "non-positive-limit",
			Apply: func(at *assay.T, w boundedWindow) boundedWindow {
				w.Limit = -assay.Range(0, 4).Draw(at, "neg_lim")
				return w
			},
			Want: []richDiag{{code: "E_BAD_LIMIT", label: "limit", tags: []string{"limit"}}},
		},
	}
	verifyLawDuality(t, "SingleFault_NonComparableStructSlice",
		law.SingleFault(winGen, law.Pure(lintFindingsFn), nil, findingDiff, findingFaults),
		[]lawAxiomFault{
			{
				axiom: "baseline-clean",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) []richDiag {
					if out := lintFindingsFn(w); len(out) > 0 {
						return out
					}
					if w.Hi >= 2 {
						return []richDiag{{code: "E_BASE", label: "hi", tags: []string{"hi"}}}
					}
					return nil
				}), nil, findingDiff, findingFaults),
				wantSubstring: "SingleFault: baseline eval",
			},
			{
				axiom: "fault-not-clean",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) []richDiag {
					if w.Limit <= 0 {
						return []richDiag{}
					}
					return lintFindingsFn(w)
				}), nil, findingDiff, findingFaults),
				wantSubstring: "matched clean baseline",
			},
			{
				axiom: "fault-element-matches",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) []richDiag {
					if w.Limit <= 0 {
						return []richDiag{{code: "E_BAD_LIMIT", label: "limit", tags: []string{"wrong_field"}}}
					}
					return lintFindingsFn(w)
				}), nil, findingDiff, findingFaults),
				wantSubstring: "index 0 mismatch",
			},
		},
		assay.WithChecks(60),
		assay.WithSeed(19),
	)

	// 7d. SingleFault over boolean predicate R = bool (clean = true, Want = false).
	isValidWindow := law.Pure(func(w boundedWindow) bool {
		return validWindowFn(w) == nil
	})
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
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) bool {
					return w.Hi < 2 && validWindowFn(w) == nil
				}), true, law.Equal[bool](), boolFaults),
				wantSubstring: "SingleFault: baseline eval",
			},
			{
				axiom: "fault-false",
				prop: law.SingleFault(winGen, law.Pure(func(w boundedWindow) bool {
					return w.Lo >= 0
				}), true, law.Equal[bool](), boolFaults),
				wantSubstring: "matched clean baseline true, want false",
			},
		},
		assay.WithChecks(50),
		assay.WithSeed(19),
	)
}

func TestTrialScopedLifecycleIsolationAcrossEvaluatorLaws(t *testing.T) {
	baseTemp := t.TempDir()
	intGen := assay.Range(1, 20)
	intDiff := law.Equal[int]()
	wantErr := errors.New("negative input")
	errDiff := law.ErrIs(wantErr)

	var mu sync.Mutex
	seenDirs := make(map[string]struct{})
	cleanedDirs := 0
	cancelledInCleanup := 0

	touchEffect := func(at *assay.T, payload string) {
		ctx := at.Context()
		if ctx.Err() != nil {
			at.Fatalf("trial context already cancelled during evaluation: %v", ctx.Err())
		}
		dir := at.TempDir()
		mu.Lock()
		if _, dup := seenDirs[dir]; dup {
			mu.Unlock()
			at.Fatalf("duplicate TempDir across callback invocations: %s", dir)
		}
		seenDirs[dir] = struct{}{}
		mu.Unlock()

		fp := filepath.Join(dir, "fixture.txt")
		if err := os.WriteFile(fp, []byte(payload), 0o600); err != nil {
			at.Fatalf("WriteFile failed: %v", err)
		}
		raw, err := os.ReadFile(fp)
		if err != nil || string(raw) != payload {
			at.Fatalf("ReadFile = (%q, %v), want %q", string(raw), err, payload)
		}
		at.Cleanup(func() {
			mu.Lock()
			cleanedDirs++
			if ctx.Err() != nil {
				cancelledInCleanup++
			}
			mu.Unlock()
		})
	}

	laws := []struct {
		name string
		prop func(*assay.T)
	}{
		{
			name: "Differential",
			prop: law.Differential(intGen,
				func(at *assay.T, x int) int {
					touchEffect(at, strconv.Itoa(x))
					return x * 2
				},
				func(at *assay.T, x int) int {
					touchEffect(at, strconv.Itoa(x))
					return x + x
				},
				intDiff,
			),
		},
		{
			name: "DifferentialErr",
			prop: law.DifferentialErr(assay.Range(-5, 10),
				func(at *assay.T, x int) (int, error) {
					touchEffect(at, strconv.Itoa(x))
					if x < 0 {
						return 0, wantErr
					}
					return x, nil
				},
				func(at *assay.T, x int) (int, error) {
					touchEffect(at, strconv.Itoa(x))
					if x < 0 {
						return 0, wantErr
					}
					return x, nil
				},
				intDiff,
				errDiff,
			),
		},
		{
			name: "Idempotent",
			prop: law.Idempotent(intGen,
				func(at *assay.T, x int) int {
					touchEffect(at, strconv.Itoa(x))
					return min(x, 5)
				},
				intDiff,
			),
		},
		{
			name: "Commutative",
			prop: law.Commutative(intGen,
				func(at *assay.T, a, b int) int {
					touchEffect(at, fmt.Sprintf("%d+%d", a, b))
					return a + b
				},
				intDiff,
			),
		},
		{
			name: "Associative",
			prop: law.Associative(intGen,
				func(at *assay.T, a, b int) int {
					touchEffect(at, fmt.Sprintf("%d*%d", a, b))
					return a + b
				},
				intDiff,
			),
		},
		{
			name: "JoinSemilattice",
			prop: law.JoinSemilattice(intGen,
				func(at *assay.T, a, b int) int {
					touchEffect(at, fmt.Sprintf("max(%d,%d)", a, b))
					return max(a, b)
				},
				intDiff,
			),
		},
		{
			name: "SingleFault",
			prop: law.SingleFault(intGen,
				func(at *assay.T, v int) error {
					touchEffect(at, strconv.Itoa(v))
					if v < 0 {
						return wantErr
					}
					return nil
				},
				nil,
				errDiff,
				[]law.Fault[int, error]{
					law.PureFault("negate", wantErr, func(v int) int { return -v }),
				},
			),
		},
	}

	for _, lc := range laws {
		expectCheckPass(t, baseTemp, "Effectful_"+lc.name, lc.prop, assay.WithChecks(8), assay.WithSeed(11))
	}

	mu.Lock()
	totalDirs := len(seenDirs)
	gotCleaned := cleanedDirs
	gotCancelled := cancelledInCleanup
	var lingering []string
	for dir := range seenDirs {
		if _, err := os.Stat(dir); !os.IsNotExist(err) {
			lingering = append(lingering, dir)
		}
	}
	mu.Unlock()

	if totalDirs == 0 || gotCleaned != totalDirs || gotCancelled != totalDirs || len(lingering) > 0 {
		t.Fatalf("trial lifecycle cleanup mismatch: totalDirs=%d cleaned=%d cancelled=%d lingering=%v",
			totalDirs, gotCleaned, gotCancelled, lingering)
	}

	// Verify trial-scoped at.Fatalf inside an evaluator reports a shrinkable assay trial failure cleanly.
	expectCheckFail(t, baseTemp, "Effectful_TrialFatalfShrinking",
		law.Idempotent(assay.Range(0, 50), func(at *assay.T, x int) int {
			if x >= 17 {
				at.Fatalf("fixture setup failed at x=%d", x)
			}
			return x
		}, intDiff),
		[]assay.Option{assay.WithChecks(50), assay.WithSeed(77)},
		"fixture setup failed at x=17",
		"draw x = 17",
	)
}

type lawDomainErr struct {
	field    string
	lo       int
	hi       int
	category error
	cause    error
}

func (e *lawDomainErr) Error() string {
	return fmt.Sprintf("%s [%d..%d]: %v: %v", e.field, e.lo, e.hi, e.category, e.cause)
}

func (e *lawDomainErr) Is(target error) bool {
	return target == e.category
}

func (e *lawDomainErr) Unwrap() error {
	return e.cause
}
