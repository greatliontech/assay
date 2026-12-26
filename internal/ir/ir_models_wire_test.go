package ir

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"math"
	"reflect"
	"regexp"
	"runtime"
	"strings"
	"testing"
)

type sampleNamed struct {
	Exported   int    `json:"exp"`
	unexported string //nolint:unused
}

type sampleEmbed struct{}

type SampleExportedEmbed struct{}

type sampleIface interface {
	Alpha(int, ...string) (bool, error)
	beta()
}

func TestCanonicalTypeTagMatrix(t *testing.T) {
	pkg := reflect.TypeFor[sampleNamed]().PkgPath()
	cases := []struct {
		name string
		typ  reflect.Type
		want string
	}{
		{"nil", nil, "<nil>"},
		{"predeclared_int", reflect.TypeFor[int](), "int"},
		{"predeclared_error", reflect.TypeFor[error](), "error"},
		{"named_struct", reflect.TypeFor[sampleNamed](), pkg + ".sampleNamed"},
		{"pointer", reflect.TypeFor[*int](), "*int"},
		{"slice", reflect.TypeFor[[]string](), "[]string"},
		{"array", reflect.TypeFor[[3]byte](), "[3]uint8"},
		{"map", reflect.TypeFor[map[string]*sampleNamed](), "map[string]*" + pkg + ".sampleNamed"},
		{"chan_both", reflect.TypeFor[chan int](), "chan int"},
		{"chan_recv", reflect.TypeFor[<-chan int](), "<-chan int"},
		{"chan_send", reflect.TypeFor[chan<- int](), "chan<- int"},
		{"func_0_0", reflect.TypeFor[func()](), "func()"},
		{"func_1_1", reflect.TypeFor[func(int) string](), "func(int) string"},
		{"func_variadic_multi", reflect.TypeFor[func(int, ...string) (bool, error)](), "func(int,...string) (bool,error)"},
		{
			"anon_struct_all_field_forms",
			reflect.TypeFor[struct {
				sampleEmbed
				SampleExportedEmbed
				A int `k:"v"`
				b string
			}](),
			"struct{" + pkg + "." + pkg + ".sampleEmbed;" + pkg + ".SampleExportedEmbed;A int \"k:\\\"v\\\"\";" + pkg + ".b string}",
		},
		{"empty_iface", reflect.TypeFor[any](), "interface{}"},
		{
			"anon_iface_methods",
			reflect.TypeFor[interface {
				Alpha(int, ...string) (bool, error)
				beta()
			}](),
			"interface{Alpha(int,...string) (bool,error);" + pkg + ".beta()}",
		},
	}
	for _, tc := range cases {
		if got := CanonicalTypeTag(tc.typ); got != tc.want {
			t.Errorf("%s: CanonicalTypeTag = %q, want %q", tc.name, got, tc.want)
		}
	}
	// Named interface uses package-qualified name.
	if got, want := CanonicalTypeTag(reflect.TypeFor[sampleIface]()), pkg+".sampleIface"; got != want {
		t.Errorf("named interface = %q, want %q", got, want)
	}
}

func TestFormatTapeSummaryDepthZeroOnly(t *testing.T) {
	negZero64 := math.Copysign(0, -1)
	negZero32 := float32(math.Copysign(0, -1))
	events := []Event{
		// Depth-0 labeled draw with nested SpanDraw (nested SpanDraw must not create a new top-level line).
		PushSpanEvent(SpanDraw, "outer"),
		BoolEvent(true),
		PushSpanEvent(SpanDraw, "nested"),
		IntEvent(-7),
		UintEvent(42),
		PopSpanEvent(),
		Float32Event(negZero32),
		Float32Event(-1.5),
		Float32Event(1.5),
		Float32Event(float32(math.Inf(-1))),
		Float32Event(float32(math.NaN())),
		Float64Event(negZero64),
		Float64Event(-2.25),
		Float64Event(2.25),
		Float64Event(math.Inf(1)),
		Float64Event(math.NaN()),
		ChoiceEvent(3),
		BytesEvent([]byte{0xde, 0xad}),
		RunesEvent("hi"),
		PopSpanEvent(),
		// Depth-0 unlabeled singleton draw.
		PushSpanEvent(SpanDraw, ""),
		PopSpanEvent(),
		// Primitive outside any SpanDraw is ignored by summary.
		BoolEvent(false),
		// Depth-0 non-SpanDraw span (e.g., Driver SpanCollection) must NOT render a draw line.
		PushSpanEvent(SpanCollection, "steps"),
		IntEvent(1),
		PushSpanEvent(SpanAction, ""),
		ChoiceEvent(0),
		PopSpanEvent(),
		PopSpanEvent(),
		// Unclosed in-progress depth-0 draw (FlushRepro mid-draw).
		PushSpanEvent(SpanDraw, "pending"),
	}
	got := FormatTapeSummary(events)
	want := "draw outer = true, -7, 42, -0, -1.5, 1.5, -Inf, NaN, -0, -2.25, 2.25, +Inf, NaN, arm#3, 0xdead, \"hi\"\n" +
		"draw #1 = <singleton>\n" +
		"draw pending = <in-progress>"
	if got != want {
		t.Fatalf("FormatTapeSummary:\ngot:\n%s\nwant:\n%s", got, want)
	}

	// Unclosed depth-0 SpanDraw with primitives already emitted must NOT append "<in-progress>".
	partialWithVals := []Event{
		PushSpanEvent(SpanDraw, "partial"),
		IntEvent(9),
		BoolEvent(false),
	}
	if got := FormatTapeSummary(partialWithVals); got != "draw partial = 9, false" {
		t.Fatalf("FormatTapeSummary(partialWithVals) = %q, want %q", got, "draw partial = 9, false")
	}

	// Stray leading unbalanced PopSpan must not drive depth negative and suppress later depth-0 draws.
	strayPop := []Event{
		PopSpanEvent(),
		PushSpanEvent(SpanDraw, "after"),
		BoolEvent(true),
		PopSpanEvent(),
	}
	if got := FormatTapeSummary(strayPop); got != "draw after = true" {
		t.Fatalf("FormatTapeSummary(strayPop) = %q, want %q", got, "draw after = true")
	}
}

func TestWireFormatGoldenBytesAndSeedingOracle(t *testing.T) {
	// Independent SHA-256 oracle for TargetID and DefaultSeed (REQ-run-seeding, REQ-run-replay-wire).
	const (
		testName   = "TestGolden/sub"
		propFunc   = "example.com/p.Prop"
		callerBase = "example.com/p.TestGolden"
		callerFunc = "example.com/p.TestGolden.func1.2-range1"
	)
	shaLE := func(s string) uint64 {
		sum := sha256.Sum256([]byte(s))
		return binary.LittleEndian.Uint64(sum[:8])
	}
	wantTarget := TargetID{
		EnclosingFuncHash: shaLE(callerBase),
		TestName:          testName,
	}
	gotTarget := MakeTargetID(testName, callerFunc)
	if gotTarget != wantTarget {
		t.Fatalf("MakeTargetID = %+v, want %+v", gotTarget, wantTarget)
	}
	// MakeTargetID sanitizes invalid UTF-8 bytes from custom TB implementations.
	sanitized := MakeTargetID("Test\xffBad", callerFunc)
	if sanitized.TestName != "Test\uFFFDBad" || sanitized.EnclosingFuncHash != wantTarget.EnclosingFuncHash {
		t.Fatalf("MakeTargetID invalid UTF-8 sanitization = %+v", sanitized)
	}
	wantSeed := shaLE(testName + "\x00" + propFunc + "\x00" + callerFunc)
	if gotSeed := DefaultSeed(testName, propFunc, callerFunc); gotSeed != wantSeed {
		t.Fatalf("DefaultSeed = %016x, want %016x", gotSeed, wantSeed)
	}
	// Single-field perturbation sensitivity across all three identity components (including closure suffix).
	if DefaultSeed(testName+"x", propFunc, callerFunc) == wantSeed {
		t.Fatalf("DefaultSeed insensitive to testName")
	}
	if DefaultSeed(testName, propFunc+"x", callerFunc) == wantSeed {
		t.Fatalf("DefaultSeed insensitive to propFunc")
	}
	if DefaultSeed(testName, propFunc, callerBase) == wantSeed {
		t.Fatalf("DefaultSeed insensitive to closure suffix in callerFunc")
	}

	// Build exact literal spec wire payload covering EVERY opcode and wire SpanKind (1..7)
	// without using any internal op* constants, verifying both EncodeToken and DecodeToken.
	negZero32 := float32(math.Copysign(0, -1))
	negZero64 := math.Copysign(0, -1)
	events := []Event{
		PushSpanEvent(SpanDraw, "x"),      // 0x11, 0x01, 'x'
		PushSpanEvent(SpanBranch, ""),     // 0x02
		PushSpanEvent(SpanCollection, ""), // 0x03
		PushSpanEvent(SpanElement, ""),    // 0x04
		PushSpanEvent(SpanAction, ""),     // 0x05
		PushSpanEvent(SpanSubslice, ""),   // 0x06
		PushSpanEvent(SpanRecursive, "T"), // 0x17, 0x01, 'T'
		BoolEvent(false),                  // 0x21
		BoolEvent(true),                   // 0x22
		IntEvent(0),                       // 0x23, 0x00
		IntEvent(-1),                      // 0x23, 0x01
		IntEvent(1),                       // 0x23, 0x02
		IntEvent(math.MinInt64),           // 0x23, 10-byte zigzag MaxUint64
		IntEvent(math.MaxInt64),           // 0x23, 10-byte zigzag MaxUint64-1
		UintEvent(0),                      // 0x24, 0x00
		UintEvent(math.MaxUint64),         // 0x24, 10-byte LEB128 MaxUint64
		Float32Event(negZero32),           // 0x25, 00 00 00 80
		Float32Event(float32(math.NaN())), // 0x25, 00 00 c0 7f
		ChoiceEvent(5),                    // 0x26, 0x05
		BytesEvent([]byte{0xab, 0xcd}),    // 0x27, 0x02, 0xab, 0xcd
		RunesEvent("λ"),                   // 0x28, 0x02, 0xce, 0xbb
		Float64Event(negZero64),           // 0x29, 00 00 00 00 00 00 00 80
		Float64Event(math.NaN()),          // 0x29, 00 00 00 00 00 00 f8 7f
		PopSpanEvent(), PopSpanEvent(), PopSpanEvent(), PopSpanEvent(), PopSpanEvent(), PopSpanEvent(), PopSpanEvent(),
	}

	var wantPayload []byte
	wantPayload = append(wantPayload,
		0x11, 0x01, 'x',
		0x02, 0x03, 0x04, 0x05, 0x06,
		0x17, 0x01, 'T',
		0x21,
		0x22,
		0x23, 0x00,
		0x23, 0x01,
		0x23, 0x02,
		0x23, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
		0x23, 0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
		0x24, 0x00,
		0x24, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
		0x25, 0x00, 0x00, 0x00, 0x80,
		0x25, 0x00, 0x00, 0xc0, 0x7f,
		0x26, 0x05,
		0x27, 0x02, 0xab, 0xcd,
		0x28, 0x02, 0xce, 0xbb,
		0x29, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80,
		0x29, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf8, 0x7f,
		0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
	)

	// Verify TapeDigest against independent sha256(wantPayload) golden oracle + perturbation sensitivity.
	if gotTD, wantTD := TapeDigest(events), sha256.Sum256(wantPayload); gotTD != wantTD {
		t.Fatalf("TapeDigest = %x, want %x", gotTD, wantTD)
	}
	if TapeDigest(events) == TapeDigest(events[:len(events)-1]) {
		t.Fatalf("TapeDigest insensitive to event perturbation")
	}
	if TapeDigest(nil) == TapeDigest([]Event{BoolEvent(false)}) {
		t.Fatalf("TapeDigest collapsed empty and non-empty tapes")
	}

	// Verify ChoiceDigest against independent sha256(kind || LE64(len) || payload) oracle +
	// kind, length, and payload perturbation sensitivity.
	choiceOracle := func(k EventKind, p []byte) [sha256.Size]byte {
		var buf []byte
		buf = append(buf, byte(k))
		buf = binary.LittleEndian.AppendUint64(buf, uint64(len(p)))
		buf = append(buf, p...)
		return sha256.Sum256(buf)
	}
	payloadA := []byte("abc")
	payloadB := []byte("abd")
	if gotCD, wantCD := ChoiceDigest(EvBytes, payloadA), choiceOracle(EvBytes, payloadA); gotCD != wantCD {
		t.Fatalf("ChoiceDigest(EvBytes, abc) = %x, want %x", gotCD, wantCD)
	}
	if gotCD, wantCD := ChoiceDigest(EvRunes, payloadA), choiceOracle(EvRunes, payloadA); gotCD != wantCD {
		t.Fatalf("ChoiceDigest(EvRunes, abc) = %x, want %x", gotCD, wantCD)
	}
	if ChoiceDigest(EvBytes, payloadA) == ChoiceDigest(EvBytes, payloadB) {
		t.Fatalf("ChoiceDigest insensitive to payload contents")
	}
	if ChoiceDigest(EvBytes, nil) == ChoiceDigest(EvBytes, []byte{0}) {
		t.Fatalf("ChoiceDigest insensitive to payload length")
	}
	if ChoiceDigest(EvBytes, payloadA) == ChoiceDigest(EvRunes, payloadA) {
		t.Fatalf("ChoiceDigest insensitive to EventKind")
	}

	// Build exact uncompressed target header (1B flags + 8B EnclosingFuncHash + uvarint len + UTF-8 TestName)
	// + payload and decode it independently.
	var raw []byte
	raw = append(raw, 0x00) // complete, uncompressed
	raw = binary.LittleEndian.AppendUint64(raw, wantTarget.EnclosingFuncHash)
	raw = append(raw, byte(len(testName))) // 14 < 128 -> single-byte uvarint 0x0e
	raw = append(raw, testName...)
	raw = append(raw, wantPayload...)
	goldenToken := "assay1:" + base64.RawURLEncoding.EncodeToString(raw)

	dec, err := DecodeToken(goldenToken)
	if err != nil {
		t.Fatalf("DecodeToken(goldenToken) failed: %v", err)
	}
	if dec.Target != wantTarget || dec.IsPrefix || !EqualEvents(dec.Events, events) {
		t.Fatalf("DecodeToken(goldenToken) mismatch:\ngot:  %+v\nwant: %+v", dec, Token{Target: wantTarget, Events: events})
	}

	// Verify EncodeToken emits exact header byte positions and exact uncompressed payload
	// on an incompressible single-event token (where flate would expand).
	tinyTok := Token{Target: wantTarget, IsPrefix: true, Events: []Event{IntEvent(-1), UintEvent(7)}}
	tinyEnc := EncodeToken(tinyTok)
	tinyRaw, err := base64.RawURLEncoding.Strict().DecodeString(tinyEnc[len("assay1:"):])
	if err != nil {
		t.Fatalf("base64 decode of tinyEnc failed: %v", err)
	}
	var wantTinyRaw []byte
	wantTinyRaw = append(wantTinyRaw, 0x01) // prefix=1, deflated=0
	wantTinyRaw = binary.LittleEndian.AppendUint64(wantTinyRaw, wantTarget.EnclosingFuncHash)
	wantTinyRaw = append(wantTinyRaw, byte(len(testName)))
	wantTinyRaw = append(wantTinyRaw, testName...)
	wantTinyRaw = append(wantTinyRaw, 0x23, 0x01, 0x24, 0x07)
	if !bytes.Equal(tinyRaw, wantTinyRaw) {
		t.Fatalf("EncodeToken literal bytes:\ngot:  %x\nwant: %x", tinyRaw, wantTinyRaw)
	}
}

func TestStripClosureSuffixAndRunFlagModels(t *testing.T) {
	closureCases := []struct {
		in   string
		want string
	}{
		{"", ""},
		{"123", "123"},
		{"TestNoPkg", "TestNoPkg"},
		{"TestNoPkg-range1", "TestNoPkg-range1"},
		{"example.com/TestNoPkg-range1", "example.com/TestNoPkg-range1"},
		// A single-dot identifier <pkg>.func1 has no symbol after <pkg> if .func1 were stripped,
		// so <pkg>.<symbol> preservation retains it unchanged, whereas main.TestMain.func1 and 1-char symbols strip.
		{"NoPkg.func1", "NoPkg.func1"},
		{"main.TestMain.func1", "main.TestMain"},
		{"example.com/pkg.F.func1", "example.com/pkg.F"},
		{"p.F.func1", "p.F"},
		// Top-level function literally named func1 must NOT lose its symbol name, while closures (.func1, .2) inside it strip.
		{"pkg.func1", "pkg.func1"},
		{"pkg.0", "pkg.0"},
		{"example.com/a/b.func1", "example.com/a/b.func1"},
		{"example.com/a/b.func1.2", "example.com/a/b.func1"},
		{"example.com/a/b.func1.func1", "example.com/a/b.func1"},
		{"example.com/a/b.func1.func2.3", "example.com/a/b.func1"},
		// Standard compiler closure & wrapper suffix forms (including standalone inlined .<digits> and digit boundaries 0 and 9).
		{"example.com/p.TestA.func0", "example.com/p.TestA"},
		{"example.com/p.TestA.func19", "example.com/p.TestA"},
		{"example.com/p.TestA.func1.2.3", "example.com/p.TestA"},
		{"example.com/p.checkCodecLaws.1", "example.com/p.checkCodecLaws"},
		{"example.com/p.checkCodecLaws.1.2", "example.com/p.checkCodecLaws"},
		{"example.com/p.TestA-range1", "example.com/p.TestA"},
		{"example.com/p.TestA-range1.2", "example.com/p.TestA"},
		{"example.com/p.TestA.deferwrap1", "example.com/p.TestA"},
		{"example.com/p.TestA.gowrap9", "example.com/p.TestA"},
		{"example.com/p.TestA.func1-range2.deferwrap3.gowrap4.5", "example.com/p.TestA"},
		// Receiver methods (preserving method names matching closure keywords!), %2e-escaped dotted import paths,
		// init.0 blocks, and Go 1.25 generic shape/elision names.
		{"example.com/p.(*Suite).TestA.func1", "example.com/p.(*Suite).TestA"},
		{"example.com/p.(*Suite).TestA.1", "example.com/p.(*Suite).TestA"},
		{"example.com/p.(*Suite).F.func1", "example.com/p.(*Suite).F"},
		{"example.com/p.(*Suite).func1", "example.com/p.(*Suite).func1"},
		{"example.com/p.(*Suite).func1.2", "example.com/p.(*Suite).func1"},
		{"example.com/p.(*Suite).func1.func1", "example.com/p.(*Suite).func1"},
		{"example.com/p.(*Suite).deferwrap1", "example.com/p.(*Suite).deferwrap1"},
		{"example.com/p.(*Suite).gowrap1", "example.com/p.(*Suite).gowrap1"},
		{"example.com/p.(*Suite[[2]int]).TestA.func1", "example.com/p.(*Suite[[2]int]).TestA"},
		{"example.com/p.(*Suite[a/b]).TestA.func1", "example.com/p.(*Suite[a/b]).TestA"},
		{"example.com/p.(*Suite[...]/[...]).func1", "example.com/p.(*Suite[...]/[...]).func1"},
		{"example.com/p.(*Suite[...]/[...]).func1.func1", "example.com/p.(*Suite[...]/[...]).func1"},
		{"example.com/p.(*Box[func(int) (bool, error)]).TestA.func1", "example.com/p.(*Box[func(int) (bool, error)]).TestA"},
		{"example.com/p.(*Box[func(int)]).func1", "example.com/p.(*Box[func(int)]).func1"},
		{"example.com/p.(*Box[struct{ X int \"a)b\" }]).TestA.func1", "example.com/p.(*Box[struct{ X int \"a)b\" }]).TestA"},
		{"example.com/p.(*Box[struct{ X int \"a\\\")b\" }]).TestA.func1", "example.com/p.(*Box[struct{ X int \"a\\\")b\" }]).TestA"},
		{"example.com/p.(*Box[struct{ X int \"a\\\")b\" }]).func1", "example.com/p.(*Box[struct{ X int \"a\\\")b\" }]).func1"},
		{"example.com/p.(*Box[struct{ X int \"a)\\\\\" }]).TestA.func1", "example.com/p.(*Box[struct{ X int \"a)\\\\\" }]).TestA"},
		{"example.com/p.(*Box[struct{ X int \"a)\\\\\" }]).func1", "example.com/p.(*Box[struct{ X int \"a)\\\\\" }]).func1"},
		{"example.com/p.(*Box[struct{ X int \"a)\\\"\" }]).TestA.func1", "example.com/p.(*Box[struct{ X int \"a)\\\"\" }]).TestA"},
		{"example.com/p.(*Box[struct{ X int \"a\" }]).TestA.func1", "example.com/p.(*Box[struct{ X int \"a\" }]).TestA"},
		{"gopkg.in/yaml%2ev3.func1", "gopkg.in/yaml%2ev3.func1"},
		{"gopkg.in/yaml%2ev3.TestA.func1", "gopkg.in/yaml%2ev3.TestA"},
		{"gopkg.in/yaml%2ev3.TestA.1", "gopkg.in/yaml%2ev3.TestA"},
		{"example.com/p.init.0", "example.com/p.init"},
		{"example.com/p.init.0.func1", "example.com/p.init"},
		{"example.com/p.init.0.func2.1", "example.com/p.init"},
		{"example.com/p.check[other.com/q.Type].func1.2", "example.com/p.check[other.com/q.Type]"},
		{"example.com/p.check[other.com/q.Type].1", "example.com/p.check[other.com/q.Type]"},
		{"example.com/p.check[other.com/q.Type]", "example.com/p.check[other.com/q.Type]"},
		{"example.com/p.TestA[struct{X int \"a/b\"}].func1", "example.com/p.TestA[struct{X int \"a/b\"}]"},
		{"example.com/p.GenFn[go.shape.struct { X [2]int \"tag:\\\"]/\\\"\" }].func1", "example.com/p.GenFn[go.shape.struct { X [2]int \"tag:\\\"]/\\\"\" }]"},
		{"example.com/p.GenFn[...]/[...].func1", "example.com/p.GenFn[...]/[...]"},
		{"example.com/p.GenFn[...]/[...].1", "example.com/p.GenFn[...]/[...]"},
		{"example.com/p.Fn(int).func1", "example.com/p.Fn(int)"},
		{"example.com/p.[a/b].func1", "example.com/p.[a/b]"},
		{"a.b/c.func1", "a.b/c.func1"},
		{"func1[other.com/q.Type].func1", "func1[other.com/q.Type].func1"},
		{"[other.com/q.Type].func1", "[other.com/q.Type].func1"},
		{"(*Suite).func1", "(*Suite).func1"},
		{"(*Suite).TestA.func1", "(*Suite).TestA.func1"},
		{".a/p.(*Suite.func1", ".a/p.(*Suite.func1"},
		{"example.com/p.(*Suite)xy.func1", "example.com/p.(*Suite)xy.func1"},
		{"example.com/p.(*Suite)..func1", "example.com/p.(*Suite)..func1"},
		// Non-closure suffixes, zero-digit keywords/dots, and boundary characters around '0'..'9' ('/' and ':') must remain intact.
		{"example.com/p.TestA2", "example.com/p.TestA2"},
		{"example.com/p.TestA.func", "example.com/p.TestA.func"},
		{"example.com/p.TestA-range", "example.com/p.TestA-range"},
		{"example.com/p.(*Suite).deferwrap", "example.com/p.(*Suite).deferwrap"},
		{"example.com/p.(*Suite).gowrap", "example.com/p.(*Suite).gowrap"},
		{"example.com/p.TestA.", "example.com/p.TestA."},
		{"example.com/p.glob..func1", "example.com/p.glob."},
		{"example.com/p.TestA.func/", "example.com/p.TestA.func/"},
		{"example.com/p.TestA.func:", "example.com/p.TestA.func:"},
		{"example.com/p.TestA.func1/", "example.com/p.TestA.func1/"},
		{"example.com/p.TestA.func1:", "example.com/p.TestA.func1:"},
		{"example.com/p.(*Suite).TestA.func/", "example.com/p.(*Suite).TestA.func/"},
		{"example.com/p.(*Suite).TestA.func1/", "example.com/p.(*Suite).TestA.func1/"},
		// Malformed / degenerate prefixes preserve <pkg>.<symbol> totality.
		{".func1", ".func1"},
		{".func1.func2", ".func1.func2"},
		{"a/.func1.func2", "a/.func1.func2"},
		{"pkg..func1", "pkg..func1"},
	}
	for _, tc := range closureCases {
		if got := StripClosureSuffix(tc.in); got != tc.want {
			t.Fatalf("StripClosureSuffix(%q) = %q, want %q", tc.in, got, tc.want)
		}
		if gotHash, wantHash := EnclosingFuncHash(tc.in), HashIdentity(tc.want); gotHash != wantHash {
			t.Fatalf("EnclosingFuncHash(%q) = %x, want %x", tc.in, gotHash, wantHash)
		}
	}

	// Exact golden output assertions for FormatGoTestRunFlag before constructive model sweep.
	goldenFlags := []struct {
		in   string
		want string
	}{
		{"", ""},
		{"TestSimple", "-run '^TestSimple$'"},
		{"TestParent/sub_1/leaf#02", "-run '^TestParent$/^sub_1$/^leaf#02$'"},
		{"TestQuotes/it's", `-run '^TestQuotes$/^it'\''s$'`},
	}
	for _, gf := range goldenFlags {
		if got := FormatGoTestRunFlag(gf.in); got != gf.want {
			t.Fatalf("FormatGoTestRunFlag(%q) = %q, want %q", gf.in, got, gf.want)
		}
	}

	// Constructive ground-truth equivalence against stdlib regexp.QuoteMeta + canonical
	// single-quote escaping across every ASCII byte, regex metacharacters, slashes, quotes, and UTF-8.
	var allASCII strings.Builder
	for b := range 128 {
		if b != '/' {
			allASCII.WriteByte(byte(b))
		}
	}
	runNames := []string{
		"TestSimple",
		"TestParent/sub_1/leaf#02",
		"TestMeta/a+b*(c)?|[d]{1,2}^$.\\",
		"TestQuotes/it's_'quoted'/end'",
		"TestEmptySeg//tail",
		"TestUnicode/λ_🔥_العربية",
		"TestAllASCII/" + allASCII.String(),
	}

	for _, name := range runNames {
		segs := strings.Split(name, "/")
		wantParts := make([]string, len(segs))
		for i, seg := range segs {
			wantParts[i] = "^" + regexp.QuoteMeta(seg) + "$"
		}
		wantPattern := strings.Join(wantParts, "/")
		wantFlag := "-run '" + strings.ReplaceAll(wantPattern, "'", `'\''`) + "'"

		flagStr := FormatGoTestRunFlag(name)
		if flagStr != wantFlag {
			t.Fatalf("FormatGoTestRunFlag(%q) = %q, want %q", name, flagStr, wantFlag)
		}
		// Compile each anchored segment regex and verify exact match + sibling non-match.
		for i, part := range wantParts {
			re, err := regexp.Compile(part)
			if err != nil {
				t.Fatalf("invalid segment regex %q for %q: %v", part, name, err)
			}
			if !re.MatchString(segs[i]) {
				t.Fatalf("segment regex %q failed to match %q", part, segs[i])
			}
			if re.MatchString(segs[i] + "Extra") {
				t.Fatalf("segment regex %q unexpectedly matched suffix %q", part, segs[i]+"Extra")
			}
		}
	}

	// End-to-end real Go 1.25 runtime.CallersFrames verification across direct calls,
	// top-level closures, inlined-into-closure helpers (which emit standalone .<digits>
	// without .func!), range-over-func bodies, and pointer-receiver methods named func1.
	wantHelper := "github.com/greatliontech/assay/internal/ir.inlinedClosureProbeHelper"
	directClosureFrame := inlinedClosureProbeHelper()
	var inlinedIntoOuterClosureFrame string
	func() {
		inlinedIntoOuterClosureFrame = inlinedClosureProbeHelper()
	}()
	if StripClosureSuffix(directClosureFrame) != wantHelper {
		t.Fatalf("direct helper closure frame %q stripped to %q, want %q",
			directClosureFrame, StripClosureSuffix(directClosureFrame), wantHelper)
	}
	if StripClosureSuffix(inlinedIntoOuterClosureFrame) != wantHelper {
		t.Fatalf("inlined-into-closure helper frame %q stripped to %q, want %q",
			inlinedIntoOuterClosureFrame, StripClosureSuffix(inlinedIntoOuterClosureFrame), wantHelper)
	}
	if EnclosingFuncHash(directClosureFrame) != EnclosingFuncHash(inlinedIntoOuterClosureFrame) {
		t.Fatalf("EnclosingFuncHash differed between direct (%q) and inlined-into-closure (%q)",
			directClosureFrame, inlinedIntoOuterClosureFrame)
	}

	var ps probeReceiverSuite
	wantRecvFunc1 := "github.com/greatliontech/assay/internal/ir.(*probeReceiverSuite).func1"
	if got := StripClosureSuffix(ps.func1(false)); got != wantRecvFunc1 {
		t.Fatalf("pointer-receiver method func1 frame %q stripped to %q, want %q", ps.func1(false), got, wantRecvFunc1)
	}
	if got := StripClosureSuffix(ps.func1(true)); got != wantRecvFunc1 {
		t.Fatalf("closure inside pointer-receiver method func1 frame %q stripped to %q, want %q", ps.func1(true), got, wantRecvFunc1)
	}

	var rangeBodyFrame string
	iterOnce := func(yield func(int) bool) { _ = yield(1) }
	for range iterOnce {
		rangeBodyFrame = captureImmediateCallerFunction()
	}
	wantSelf := "github.com/greatliontech/assay/internal/ir.TestStripClosureSuffixAndRunFlagModels"
	if got := StripClosureSuffix(rangeBodyFrame); got != wantSelf {
		t.Fatalf("range-over-func frame %q stripped to %q, want %q", rangeBodyFrame, got, wantSelf)
	}
}

func captureImmediateCallerFunction() string {
	var pcs [4]uintptr
	n := runtime.Callers(2, pcs[:])
	frames := runtime.CallersFrames(pcs[:n])
	f, _ := frames.Next()
	return f.Function
}

func inlinedClosureProbeHelper() string {
	return func() string {
		return captureImmediateCallerFunction()
	}()
}

type probeReceiverSuite struct{}

func (s *probeReceiverSuite) func1(inClosure bool) string {
	if !inClosure {
		return captureImmediateCallerFunction()
	}
	return func() string {
		return captureImmediateCallerFunction()
	}()
}
