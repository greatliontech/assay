// Package ir defines Assay's typed Choice-Sequence and Span-Tree intermediate
// representation, global dense IEEE-754 float rank bijection, byte and rune
// alphabets with mixed-radix rank encoding, canonical recursive type tags,
// and the "assay1:..." replay wire codec.
//
// All production code in internal/ir maintains zero init() functions and zero
// non-blank package-level variable declarations.
package ir

import (
	"crypto/sha256"
	"encoding/binary"
	"math"
	"math/bits"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

// SpanKind identifies a hierarchical span boundary in a choice tape.
// SpanRoot is an implicit in-memory root only and is never emitted on the wire.
// Wire span kinds occupy strictly 1..8.
type SpanKind uint8

const (
	SpanRoot       SpanKind = 0
	SpanDraw       SpanKind = 1
	SpanBranch     SpanKind = 2
	SpanCollection SpanKind = 3
	SpanElement    SpanKind = 4
	SpanAction     SpanKind = 5
	SpanSubslice   SpanKind = 6
	SpanRecursive  SpanKind = 7
	SpanPermSlice  SpanKind = 8
)

// IsWire reports whether k is a valid wire-emitted span kind (1..8).
func (k SpanKind) IsWire() bool {
	return k >= SpanDraw && k <= SpanPermSlice
}

// String returns the canonical human-readable name of k.
func (k SpanKind) String() string {
	switch k {
	case SpanRoot:
		return "SpanRoot"
	case SpanDraw:
		return "SpanDraw"
	case SpanBranch:
		return "SpanBranch"
	case SpanCollection:
		return "SpanCollection"
	case SpanElement:
		return "SpanElement"
	case SpanAction:
		return "SpanAction"
	case SpanSubslice:
		return "SpanSubslice"
	case SpanRecursive:
		return "SpanRecursive"
	case SpanPermSlice:
		return "SpanPermSlice"
	default:
		return "SpanKind(" + strconv.Itoa(int(k)) + ")"
	}
}

// EventKind identifies one flat Choice-IR opcode in a recorded trial trace.
type EventKind uint8

const (
	EvPushSpan EventKind = iota + 1
	EvPopSpan
	EvBool
	EvInt
	EvUint
	EvFloat32
	EvFloat64
	EvChoice
	EvBytes
	EvRunes
)

// String returns the canonical human-readable name of k.
func (k EventKind) String() string {
	switch k {
	case EvPushSpan:
		return "PushSpan"
	case EvPopSpan:
		return "PopSpan"
	case EvBool:
		return "Bool"
	case EvInt:
		return "Int"
	case EvUint:
		return "Uint"
	case EvFloat32:
		return "Float32"
	case EvFloat64:
		return "Float64"
	case EvChoice:
		return "Choice"
	case EvBytes:
		return "Bytes"
	case EvRunes:
		return "Runes"
	default:
		return "EventKind(" + strconv.Itoa(int(k)) + ")"
	}
}

// Event is one flat Choice-IR event recorded on a choice tape.
//
// Payload conventions by Kind:
//   - EvPushSpan: SpanKind (1..8) and optional valid UTF-8 Tag
//   - EvPopSpan:  no payload
//   - EvBool:     BoolVal
//   - EvInt:      IntVal
//   - EvUint:     UintVal
//   - EvFloat32:  canonical IEEE-754 float32 bits in low 32 bits of UintVal
//   - EvFloat64:  canonical IEEE-754 float64 bits in UintVal
//   - EvChoice:   arm index in UintVal
//   - EvBytes:    BytesVal (owned raw byte slice)
//   - EvRunes:    StrVal (valid UTF-8 string)
type Event struct {
	Kind     EventKind
	SpanKind SpanKind
	BoolVal  bool
	Tag      string
	IntVal   int64
	UintVal  uint64
	BytesVal []byte
	StrVal   string
}

// PushSpanEvent constructs a wire-valid PushSpan event.
func PushSpanEvent(kind SpanKind, tag string) Event {
	if !kind.IsWire() {
		panic("assay/ir: non-wire span kind")
	}
	if !utf8.ValidString(tag) {
		panic("assay/ir: invalid UTF-8 span tag")
	}
	return Event{Kind: EvPushSpan, SpanKind: kind, Tag: tag}
}

// PopSpanEvent constructs a PopSpan event.
func PopSpanEvent() Event {
	return Event{Kind: EvPopSpan}
}

// BoolEvent constructs a Bool choice event.
func BoolEvent(v bool) Event {
	return Event{Kind: EvBool, BoolVal: v}
}

// IntEvent constructs an Int choice event.
func IntEvent(v int64) Event {
	return Event{Kind: EvInt, IntVal: v}
}

// UintEvent constructs a Uint choice event.
func UintEvent(v uint64) Event {
	return Event{Kind: EvUint, UintVal: v}
}

// Float32Event constructs a canonical Float32 choice event.
func Float32Event(v float32) Event {
	return Event{Kind: EvFloat32, UintVal: uint64(CanonicalFloat32Bits(v))}
}

// Float64Event constructs a canonical Float64 choice event.
func Float64Event(v float64) Event {
	return Event{Kind: EvFloat64, UintVal: CanonicalFloat64Bits(v)}
}

// ChoiceEvent constructs a categorical Choice event.
func ChoiceEvent(idx uint64) Event {
	return Event{Kind: EvChoice, UintVal: idx}
}

// BytesEvent constructs a Bytes choice event with a defensively cloned payload.
func BytesEvent(b []byte) Event {
	cp := make([]byte, len(b))
	copy(cp, b)
	return Event{Kind: EvBytes, BytesVal: cp}
}

// RunesEvent constructs a Runes choice event from a valid UTF-8 string.
func RunesEvent(s string) Event {
	if !utf8.ValidString(s) {
		panic("assay/ir: invalid UTF-8 runes payload")
	}
	return Event{Kind: EvRunes, StrVal: s}
}

// CloneEvents returns a deep copy of events so BytesVal slices never alias.
func CloneEvents(events []Event) []Event {
	if events == nil {
		return nil
	}
	out := make([]Event, len(events))
	for i, ev := range events {
		if ev.Kind == EvBytes {
			cp := make([]byte, len(ev.BytesVal))
			copy(cp, ev.BytesVal)
			ev.BytesVal = cp
		}
		out[i] = ev
	}
	return out
}

// EqualEvents reports whether a and b contain identical Choice-IR event streams.
func EqualEvents(a, b []Event) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].Kind != b[i].Kind ||
			a[i].SpanKind != b[i].SpanKind ||
			a[i].Tag != b[i].Tag ||
			a[i].BoolVal != b[i].BoolVal ||
			a[i].IntVal != b[i].IntVal ||
			a[i].UintVal != b[i].UintVal ||
			a[i].StrVal != b[i].StrVal ||
			!slices.Equal(a[i].BytesVal, b[i].BytesVal) {
			return false
		}
	}
	return true
}

// SpanNode partitions a choice tape into hierarchical subtrees rooted at nodes[0]
// (the implicit SpanRoot). For non-root spans, Start is the index of EvPushSpan
// and End is the exclusive index immediately following its matching EvPopSpan
// (or len(events) when Open is true in an aborted prefix trace).
type SpanNode struct {
	Kind     SpanKind
	Tag      string
	Parent   int
	Depth    int
	Start    int
	End      int
	Open     bool
	Children []int
}

// BuildSpanTree constructs the hierarchical SpanNode table for events.
// It returns balanced == false when an unbalanced EvPopSpan occurs at depth 0.
// Unclosed spans (as in aborted prefix traces) are permitted and marked Open.
func BuildSpanTree(events []Event) (nodes []SpanNode, balanced bool) {
	nPush := 0
	for i := range events {
		if events[i].Kind == EvPushSpan {
			nPush++
		}
	}
	nodes = make([]SpanNode, 1, 1+nPush)
	nodes[0] = SpanNode{
		Kind:   SpanRoot,
		Parent: -1,
		Depth:  0,
		Start:  0,
		End:    len(events),
	}
	if nPush == 0 {
		for i := range events {
			if events[i].Kind == EvPopSpan {
				return nil, false
			}
		}
		return nodes, true
	}

	counts := make([]int, 1+nPush)
	stack := make([]int, 1, 16)
	stack[0] = 0

	for i, ev := range events {
		switch ev.Kind {
		case EvPushSpan:
			parentIdx := stack[len(stack)-1]
			idx := len(nodes)
			nodes = append(nodes, SpanNode{
				Kind:   ev.SpanKind,
				Tag:    ev.Tag,
				Parent: parentIdx,
				Depth:  len(stack),
				Start:  i,
				End:    len(events),
				Open:   true,
			})
			counts[parentIdx]++
			stack = append(stack, idx)
		case EvPopSpan:
			if len(stack) == 1 {
				return nil, false
			}
			topIdx := stack[len(stack)-1]
			nodes[topIdx].End = i + 1
			nodes[topIdx].Open = false
			stack = stack[:len(stack)-1]
		}
	}

	childPool := make([]int, nPush)
	off := 0
	for i := range nodes {
		c := counts[i]
		if c > 0 {
			nodes[i].Children = childPool[off : off : off+c]
			off += c
		}
	}
	for i := 1; i < len(nodes); i++ {
		p := nodes[i].Parent
		nodes[p].Children = append(nodes[p].Children, i)
	}
	return nodes, true
}

// TargetID binds a replay token to its enclosing caller function hash and test name.
type TargetID struct {
	EnclosingFuncHash uint64
	TestName          string
}

// HashIdentity returns the little-endian uint64 of the first 8 bytes of SHA-256(s).
func HashIdentity(s string) uint64 {
	sum := sha256.Sum256([]byte(s))
	return binary.LittleEndian.Uint64(sum[:8])
}

// StripClosureSuffix resolves a runtime Frame.Function name to its innermost
// enclosing <pkg>.<symbol> in O(N) time by stripping trailing Go compiler
// closure and wrapper suffixes (.func<digits>, .<digits>, -range<digits>,
// .deferwrap<digits>, .gowrap<digits>) together with any outer caller symbol
// and closure segments prepended onto closures inside inlined functions.
func StripClosureSuffix(funcName string) string {
	pkgDot := findPkgSymbolDot(funcName)
	if pkgDot == -1 {
		return funcName
	}
	firstSegStart := pkgDot + 1
	pos := firstSegStart
	lastStart := 0
	lastEnd := 0
	lastHadSuffix := false
	for {
		segStart := pos
		symEnd, ok := scanFuncSymbol(funcName, segStart, segStart == firstSegStart)
		if !ok {
			return funcName
		}
		afterPos, hadSuffix := skipClosureSuffixes(funcName, symEnd)
		lastStart = segStart
		lastEnd = symEnd
		lastHadSuffix = hadSuffix
		if afterPos == len(funcName) {
			break
		}
		if funcName[afterPos] != '.' {
			return funcName
		}
		pos = afterPos + 1
	}
	if !lastHadSuffix {
		return funcName
	}
	if lastStart == firstSegStart {
		return funcName[:lastEnd]
	}
	return funcName[:firstSegStart] + funcName[lastStart:lastEnd]
}

// findPkgSymbolDot returns the byte index of the '.' separating <pkg> from the
// first symbol after the final '/' in the package import path, or -1 if absent.
// In Go runtime symbol names, '[' and '(' only appear inside receiver or
// generic type-parameter syntax after <pkg>., so stopping at '[' or '('
// prevents generic type arguments, quoted struct tags, and runtime "[...]/[...]"
// elisions from resetting firstDot.
func findPkgSymbolDot(s string) int {
	segStart := 0
	firstDot := -1
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '[', '(':
			return firstDot
		case '/':
			segStart = i + 1
			firstDot = -1
		case '.':
			if firstDot == -1 && i != segStart {
				firstDot = i
			}
		}
	}
	return firstDot
}

func scanFuncSymbol(s string, pos int, allowGlob bool) (int, bool) {
	if pos >= len(s) {
		return 0, false
	}
	if s[pos] == '(' {
		closeIdx := matchPairedDelimiter(s, pos, '(', ')')
		if closeIdx <= pos+1 || closeIdx+1 >= len(s) || s[closeIdx+1] != '.' {
			return 0, false
		}
		return scanSymbolIdent(s, closeIdx+2)
	}
	if allowGlob && (strings.HasPrefix(s[pos:], "glob..") || strings.HasPrefix(s[pos:], "glob.-")) {
		return pos + len("glob."), true
	}
	return scanSymbolIdent(s, pos)
}

func scanSymbolIdent(s string, start int) (int, bool) {
	pos := start
	for pos < len(s) {
		switch s[pos] {
		case '[':
			closeIdx := matchPairedDelimiter(s, pos, '[', ']')
			if closeIdx == -1 {
				return 0, false
			}
			pos = closeIdx + 1
			if strings.HasPrefix(s[pos:], "/[") {
				closeIdx2 := matchPairedDelimiter(s, pos+1, '[', ']')
				if closeIdx2 == -1 {
					return 0, false
				}
				pos = closeIdx2 + 1
			}
		case '(':
			if pos == start {
				return 0, false
			}
			closeIdx := matchPairedDelimiter(s, pos, '(', ')')
			if closeIdx == -1 {
				return 0, false
			}
			pos = closeIdx + 1
		case '.', ')', ']', '/', ':':
			return pos, pos != start
		case '-':
			if hasClosureSuffixAt(s, pos) != 0 {
				return pos, pos != start
			}
			pos++
		default:
			pos++
		}
	}
	return pos, pos != start
}

func skipClosureSuffixes(s string, pos int) (int, bool) {
	cur := pos
	for {
		next := hasClosureSuffixAt(s, cur)
		if next == 0 {
			return cur, cur != pos
		}
		cur = next
	}
}

func hasClosureSuffixAt(s string, pos int) int {
	tail := s[pos:]
	kwLen := 0
	for _, kw := range [...]string{".func", "-range", ".deferwrap", ".gowrap", "."} {
		if strings.HasPrefix(tail, kw) {
			kwLen = len(kw)
			break
		}
	}
	if kwLen == 0 {
		return 0
	}
	dStart := pos + kwLen
	dEnd := dStart
	for dEnd < len(s) && s[dEnd] >= '0' && s[dEnd] <= '9' {
		dEnd++
	}
	if dEnd == dStart {
		return 0
	}
	if dEnd == len(s) || s[dEnd] == '.' || s[dEnd] == '-' {
		return dEnd
	}
	return 0
}

func matchPairedDelimiter(s string, openIdx int, openCh, closeCh byte) int {
	depth := 0
	inQuote := false
	for j := openIdx; j < len(s); j++ {
		c := s[j]
		if inQuote {
			if c == '\\' {
				j++
				continue
			}
			if c == '"' {
				inQuote = false
			}
			continue
		}
		switch c {
		case '"':
			inQuote = true
		case openCh:
			depth++
		case closeCh:
			depth--
			if depth == 0 {
				return j
			}
		}
	}
	return -1
}

// EnclosingFuncHash returns the target hash for callerFunc after resolving its
// innermost enclosing <pkg>.<symbol> via StripClosureSuffix.
func EnclosingFuncHash(callerFunc string) uint64 {
	return HashIdentity(StripClosureSuffix(callerFunc))
}

// MakeTargetID constructs a TargetID from testName (replacing any invalid UTF-8
// bytes from custom TB implementations with U+FFFD) and callerFunc.
func MakeTargetID(testName, callerFunc string) TargetID {
	return TargetID{
		EnclosingFuncHash: EnclosingFuncHash(callerFunc),
		TestName:          strings.ToValidUTF8(testName, "\uFFFD"),
	}
}

// FormatGoTestRunFlag formats a shell-quoted, per-'/'-segment regex-escaped and
// anchored `go test -run` flag matching testName, or "" when testName == "".
func FormatGoTestRunFlag(testName string) string {
	if testName == "" {
		return ""
	}
	var b strings.Builder
	b.Grow(len(testName) + 16)
	b.WriteString("-run '^")
	for i := 0; i < len(testName); i++ {
		c := testName[i]
		switch c {
		case '/':
			b.WriteString("$/^")
		case '\'':
			b.WriteString(`'\''`)
		case '\\', '.', '+', '*', '?', '(', ')', '|', '[', ']', '{', '}', '^', '$':
			b.WriteByte('\\')
			b.WriteByte(c)
		default:
			b.WriteByte(c)
		}
	}
	b.WriteString("$'")
	return b.String()
}

// DefaultSeed derives the deterministic seed for (testName, propFunc, callerFunc)
// as the little-endian uint64 of the first 8 bytes of
// SHA-256(testName + "\x00" + propFunc + "\x00" + callerFunc).
func DefaultSeed(testName, propFunc, callerFunc string) uint64 {
	h := sha256.New()
	_, _ = h.Write([]byte(testName))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(propFunc))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(callerFunc))
	var sum [sha256.Size]byte
	h.Sum(sum[:0])
	return binary.LittleEndian.Uint64(sum[:8])
}

// TapeDigest returns a deterministic SHA-256 digest of the canonical opcode
// encoding of events.
func TapeDigest(events []Event) [sha256.Size]byte {
	return sha256.Sum256(encodeEvents(events))
}

// ChoiceDigest returns a domain-separated SHA-256 digest for keying individual
// large (>256B) Bytes or Runes choices in ChoiceTree.
func ChoiceDigest(kind EventKind, payload []byte) [sha256.Size]byte {
	h := sha256.New()
	var hdr [9]byte
	hdr[0] = byte(kind)
	binary.LittleEndian.PutUint64(hdr[1:], uint64(len(payload)))
	_, _ = h.Write(hdr[:])
	_, _ = h.Write(payload)
	var sum [sha256.Size]byte
	h.Sum(sum[:0])
	return sum
}

// BoolCard returns the exact cardinality of Bool(p) for p in [0, 1].
// Endpoints 0 and 1 are deterministic singletons (card 1), whereas interior p has card 2.
func BoolCard(p float64) (uint64, bool) {
	if math.IsNaN(p) || p < 0 || p > 1 {
		return 0, true
	}
	if p == 0 || p == 1 {
		return 1, true
	}
	return 2, true
}

// IntCard returns the exact cardinality of signed inclusive range [min, max].
// It returns (0, false) strictly when the cardinality (2^64) overflows uint64.
func IntCard(min, max int64) (uint64, bool) {
	if min > max {
		return 0, true
	}
	span := uint64(max) - uint64(min)
	if span == math.MaxUint64 {
		return 0, false
	}
	return span + 1, true
}

// UintCard returns the exact cardinality of unsigned inclusive range [min, max].
// It returns (0, false) strictly when the cardinality (2^64) overflows uint64.
func UintCard(min, max uint64) (uint64, bool) {
	if min > max {
		return 0, true
	}
	span := max - min
	if span == math.MaxUint64 {
		return 0, false
	}
	return span + 1, true
}

// Int64ToOrderU64 maps signed int64 values bijectively onto uint64 while
// preserving total numerical order (MinInt64 -> 0 and MaxInt64 -> MaxUint64).
func Int64ToOrderU64(v int64) uint64 {
	return uint64(v) ^ (uint64(1) << 63)
}

// OrderU64ToInt64 inverts Int64ToOrderU64, mapping order-preserving uint64
// keys back to signed int64 values.
func OrderU64ToInt64(u uint64) int64 {
	return int64(u ^ (uint64(1) << 63))
}

// PositiveArms scans weights once and returns the index of the lowest
// positive-weight arm alongside the total count of positive-weight arms,
// or (-1, 0) when no arm has positive weight.
func PositiveArms(weights []uint32) (firstPos, count int) {
	firstPos = -1
	for i, w := range weights {
		if w > 0 {
			if firstPos < 0 {
				firstPos = i
			}
			count++
		}
	}
	return firstPos, count
}

// ClampChoiceArm clamps raw onto the highest index j <= raw with weights[j] > 0,
// falling back to the lowest positive-weight index in weights when no positive
// weight exists at or below raw, or returning (0, false) when weights contains
// no positive weight.
func ClampChoiceArm(raw uint64, weights []uint32) (uint64, bool) {
	if len(weights) == 0 {
		return 0, false
	}
	hi := int(min(raw, uint64(len(weights)-1)))
	for j := hi; j >= 0; j-- {
		if weights[j] > 0 {
			return uint64(j), true
		}
	}
	for j := hi + 1; j < len(weights); j++ {
		if weights[j] > 0 {
			return uint64(j), true
		}
	}
	return 0, false
}

// ParseASCIIUint64 parses a non-empty string of ASCII base-10 digits ('0'..'9')
// into a uint64, permitting leading zeros while rejecting empty strings, signs,
// whitespace, non-digits, and values exceeding math.MaxUint64.
func ParseASCIIUint64(s string) (uint64, bool) {
	if len(s) == 0 {
		return 0, false
	}
	var v uint64
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if ch < '0' || ch > '9' {
			return 0, false
		}
		d := uint64(ch - '0')
		if v > (math.MaxUint64-d)/10 {
			return 0, false
		}
		v = v*10 + d
	}
	return v, true
}

// ChoiceCard returns the count of positive-weight arms in weights.
func ChoiceCard(weights []uint32) (uint64, bool) {
	_, count := PositiveArms(weights)
	return uint64(count), true
}

// PowCard computes alphaSize^length in exact uint64 arithmetic, returning
// (0, false) strictly on uint64 overflow. Negative length returns (0, true).
func PowCard(alphaSize uint64, length int) (uint64, bool) {
	if length < 0 {
		return 0, true
	}
	if length == 0 {
		return 1, true
	}
	if alphaSize == 0 {
		return 0, true
	}
	if alphaSize == 1 {
		return 1, true
	}
	if length >= 64 {
		return 0, false
	}
	res := uint64(1)
	base := alphaSize
	exp := uint64(length)
	for exp > 0 {
		if exp&1 != 0 {
			hi, lo := bits.Mul64(res, base)
			if hi != 0 {
				return 0, false
			}
			res = lo
		}
		exp >>= 1
		if exp > 0 {
			hi, lo := bits.Mul64(base, base)
			if hi != 0 {
				return 0, false
			}
			base = lo
		}
	}
	return res, true
}

// SeqCard computes the exact full-domain sequence cardinality
// sum_{l=minLen}^{maxLen} alphaSize^l, returning (0, false) strictly on uint64
// overflow. Invalid bounds (minLen < 0 || maxLen < minLen) return (0, true).
func SeqCard(alphaSize uint64, minLen, maxLen int) (uint64, bool) {
	if minLen < 0 || maxLen < minLen {
		return 0, true
	}
	if alphaSize == 0 {
		if minLen == 0 {
			return 1, true
		}
		return 0, true
	}
	if alphaSize == 1 {
		return uint64(maxLen-minLen) + 1, true
	}
	// For alphaSize >= 2, alphaSize^64 >= 2^64 overflows uint64.
	if maxLen >= 64 {
		return 0, false
	}
	pow, ok := PowCard(alphaSize, minLen)
	if !ok {
		return 0, false
	}
	total := pow
	for l := minLen + 1; l <= maxLen; l++ {
		hi, next := bits.Mul64(pow, alphaSize)
		if hi != 0 {
			return 0, false
		}
		sum, carry := bits.Add64(total, next, 0)
		if carry != 0 {
			return 0, false
		}
		pow = next
		total = sum
	}
	return total, true
}

// CanonicalTypeTag returns the process-stable, zero-ellipsis canonical string
// identity of t for SpanRecursive wire tags.
func CanonicalTypeTag(t reflect.Type) string {
	if t == nil {
		return "<nil>"
	}
	var b strings.Builder
	writeCanonicalType(&b, t)
	return b.String()
}

func writeCanonicalType(b *strings.Builder, t reflect.Type) {
	if name := t.Name(); name != "" {
		if pkg := t.PkgPath(); pkg != "" {
			b.WriteString(pkg)
			b.WriteByte('.')
		}
		b.WriteString(name)
		return
	}
	switch t.Kind() {
	case reflect.Pointer:
		b.WriteByte('*')
		writeCanonicalType(b, t.Elem())
	case reflect.Slice:
		b.WriteString("[]")
		writeCanonicalType(b, t.Elem())
	case reflect.Array:
		b.WriteByte('[')
		b.WriteString(strconv.Itoa(t.Len()))
		b.WriteByte(']')
		writeCanonicalType(b, t.Elem())
	case reflect.Map:
		b.WriteString("map[")
		writeCanonicalType(b, t.Key())
		b.WriteByte(']')
		writeCanonicalType(b, t.Elem())
	case reflect.Chan:
		switch t.ChanDir() {
		case reflect.RecvDir:
			b.WriteString("<-chan ")
		case reflect.SendDir:
			b.WriteString("chan<- ")
		default:
			b.WriteString("chan ")
		}
		writeCanonicalType(b, t.Elem())
	case reflect.Func:
		b.WriteString("func")
		writeFuncSig(b, t)
	case reflect.Struct:
		b.WriteString("struct{")
		n := t.NumField()
		for i := range n {
			if i > 0 {
				b.WriteByte(';')
			}
			f := t.Field(i)
			if f.PkgPath != "" {
				b.WriteString(f.PkgPath)
				b.WriteByte('.')
			}
			if !f.Anonymous {
				b.WriteString(f.Name)
				b.WriteByte(' ')
			}
			writeCanonicalType(b, f.Type)
			if f.Tag != "" {
				b.WriteByte(' ')
				b.WriteString(strconv.Quote(string(f.Tag)))
			}
		}
		b.WriteByte('}')
	case reflect.Interface:
		b.WriteString("interface{")
		n := t.NumMethod()
		for i := range n {
			if i > 0 {
				b.WriteByte(';')
			}
			m := t.Method(i)
			if m.PkgPath != "" {
				b.WriteString(m.PkgPath)
				b.WriteByte('.')
			}
			b.WriteString(m.Name)
			writeFuncSig(b, m.Type)
		}
		b.WriteByte('}')
	}
}

func writeFuncSig(b *strings.Builder, t reflect.Type) {
	b.WriteByte('(')
	numIn := t.NumIn()
	variadic := t.IsVariadic()
	for i := range numIn {
		if i > 0 {
			b.WriteByte(',')
		}
		if variadic && i == numIn-1 {
			b.WriteString("...")
			writeCanonicalType(b, t.In(i).Elem())
		} else {
			writeCanonicalType(b, t.In(i))
		}
	}
	b.WriteByte(')')
	numOut := t.NumOut()
	if numOut == 1 {
		b.WriteByte(' ')
		writeCanonicalType(b, t.Out(0))
	} else if numOut > 1 {
		b.WriteString(" (")
		for i := range numOut {
			if i > 0 {
				b.WriteByte(',')
			}
			writeCanonicalType(b, t.Out(i))
		}
		b.WriteByte(')')
	}
}
