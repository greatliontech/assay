package law_test

import (
	"cmp"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/greatliontech/assay"
	"github.com/greatliontech/assay/law"
)

type exampleDiscardWriter struct{}

func (exampleDiscardWriter) Write(p []byte) (int, error) {
	return len(p), nil
}

type exampleTB struct {
	name     string
	mu       sync.Mutex
	failed   bool
	messages []string
	tempDirs []string
	cleanups []func()
}

func newExampleTB(name string) *exampleTB {
	return &exampleTB{name: name}
}

func (e *exampleTB) Helper() {}

func (e *exampleTB) Name() string {
	return e.name
}

func (e *exampleTB) Context() context.Context {
	return context.Background()
}

func (e *exampleTB) TempDir() string {
	dir, err := os.MkdirTemp("", "assay-law-example-*")
	if err != nil {
		panic(err)
	}
	e.mu.Lock()
	e.tempDirs = append(e.tempDirs, dir)
	e.mu.Unlock()
	return dir
}

func (e *exampleTB) Cleanup(fn func()) {
	if fn == nil {
		panic("nil cleanup")
	}
	e.mu.Lock()
	e.cleanups = append(e.cleanups, fn)
	e.mu.Unlock()
}

func (e *exampleTB) Output() io.Writer {
	return exampleDiscardWriter{}
}

func (e *exampleTB) Log(args ...any) {
	_ = args
}

func (e *exampleTB) Logf(format string, args ...any) {
	_, _ = format, args
}

func (e *exampleTB) Error(args ...any) {
	e.mu.Lock()
	e.failed = true
	e.messages = append(e.messages, fmt.Sprint(args...))
	e.mu.Unlock()
}

func (e *exampleTB) Errorf(format string, args ...any) {
	e.mu.Lock()
	e.failed = true
	e.messages = append(e.messages, fmt.Sprintf(format, args...))
	e.mu.Unlock()
}

func (e *exampleTB) Fail() {
	e.mu.Lock()
	e.failed = true
	e.mu.Unlock()
}

func (e *exampleTB) Failed() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.failed
}

func (e *exampleTB) Fatal(args ...any) {
	e.Error(args...)
	runtime.Goexit()
}

func (e *exampleTB) Fatalf(format string, args ...any) {
	e.Errorf(format, args...)
	runtime.Goexit()
}

func (e *exampleTB) FailNow() {
	e.Fail()
	runtime.Goexit()
}

func (e *exampleTB) close() {
	for {
		e.mu.Lock()
		n := len(e.cleanups)
		if n == 0 {
			dirs := slices.Clone(e.tempDirs)
			e.tempDirs = nil
			e.mu.Unlock()
			for _, dir := range dirs {
				_ = os.RemoveAll(dir)
			}
			return
		}
		fn := e.cleanups[n-1]
		e.cleanups[n-1] = nil
		e.cleanups = e.cleanups[:n-1]
		e.mu.Unlock()
		fn()
	}
}

type exampleSpan struct {
	name string
	tags []string
}

func (a exampleSpan) Equal(b exampleSpan) bool {
	return a.name == b.name && slices.Equal(a.tags, b.tags)
}

type exampleFieldError struct {
	field string
	kind  error
	cause error
}

func (e *exampleFieldError) Error() string {
	return fmt.Sprintf("field %s: %v (%v)", e.field, e.kind, e.cause)
}

func (e *exampleFieldError) Is(target error) bool {
	return target == e.kind
}

func (e *exampleFieldError) Unwrap() error {
	return e.cause
}

type examplePortError struct {
	Host string
	Port int
}

func (e *examplePortError) Error() string {
	return fmt.Sprintf("host %s: invalid port %d", e.Host, e.Port)
}

func ExampleSliceDiff() {
	diff := law.SliceDiff(law.Equaler[exampleSpan]())

	sameEmpty := diff(nil, []exampleSpan{})
	sameItems := diff(
		[]exampleSpan{{name: "auth", tags: []string{"v1", "prod"}}},
		[]exampleSpan{{name: "auth", tags: []string{"v1", "prod"}}},
	)
	diffItem := diff(
		[]exampleSpan{{name: "auth", tags: []string{"v1"}}, {name: "db", tags: []string{"ro"}}},
		[]exampleSpan{{name: "auth", tags: []string{"v1"}}, {name: "db", tags: []string{"rw"}}},
	)

	fmt.Println(sameEmpty == "", sameItems == "", diffItem != "")
	// Output:
	// true true true
}

func ExampleMapDiff() {
	diff := law.MapDiff[string](law.Equaler[exampleSpan]())

	sameEmpty := diff(nil, map[string]exampleSpan{})
	sameEntries := diff(
		map[string]exampleSpan{"primary": {name: "auth", tags: []string{"v1"}}},
		map[string]exampleSpan{"primary": {name: "auth", tags: []string{"v1"}}},
	)
	diffEntry := diff(
		map[string]exampleSpan{
			"zeta":  {name: "cache", tags: []string{"ro"}},
			"alpha": {name: "db", tags: []string{"ro"}},
		},
		map[string]exampleSpan{
			"zeta":  {name: "cache", tags: []string{"rw"}},
			"alpha": {name: "db", tags: []string{"rw"}},
		},
	)

	fmt.Println(sameEmpty == "", sameEntries == "", strings.HasPrefix(diffEntry, `key "alpha" mismatch:`))
	// Output:
	// true true true
}

func ExampleAllDiff() {
	nameDiff := func(got, want exampleSpan) string {
		if got.name == want.name {
			return ""
		}
		return fmt.Sprintf("name: got %q, want %q", got.name, want.name)
	}
	tagsDiff := func(got, want exampleSpan) string {
		return law.SlicesEqual[string]()(got.tags, want.tags)
	}
	diff := law.AllDiff(nameDiff, tagsDiff)

	okMatch := diff(
		exampleSpan{name: "auth", tags: []string{"v1"}},
		exampleSpan{name: "auth", tags: []string{"v1"}},
	) == ""
	firstMis := diff(
		exampleSpan{name: "db", tags: []string{"ro"}},
		exampleSpan{name: "auth", tags: []string{"rw"}},
	)
	secondMis := diff(
		exampleSpan{name: "auth", tags: []string{"ro"}},
		exampleSpan{name: "auth", tags: []string{"rw"}},
	)

	fmt.Println(okMatch, firstMis, secondMis != "")
	// Output:
	// true name: got "db", want "auth" true
}

func ExampleTargetAs() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleTargetAs")
	defer tb.close()

	type endpoint struct {
		Host string
		Port int
	}
	errEmptyHost := errors.New("empty host")
	errInvalidEndpoint := errors.New("invalid endpoint")
	validate := func(ep endpoint) error {
		if ep.Host == "" {
			return errEmptyHost
		}
		if ep.Port < 1 || ep.Port > 65535 {
			return fmt.Errorf("%w: %w", errInvalidEndpoint, &examplePortError{Host: ep.Host, Port: ep.Port})
		}
		return nil
	}
	epGen := assay.Custom(func(at *assay.T) endpoint {
		return endpoint{
			Host: assay.String(1, 10, assay.RuneRange('a', 'z')).Draw(at, "host"),
			Port: assay.Range(1, 65535).Draw(at, "port"),
		}
	})
	portDiff := func(got, want *examplePortError) string {
		if *got == *want {
			return ""
		}
		return fmt.Sprintf("got %+v, want %+v", *got, *want)
	}

	prop := law.SingleFault(
		epGen,
		law.Pure(validate),
		nil,
		law.ErrTarget(),
		[]law.Fault[endpoint, error]{
			law.PureFault("empty-host", errEmptyHost, func(ep endpoint) endpoint {
				ep.Host = ""
				return ep
			}),
			law.PureFaultFn(
				"negated-port",
				func(ep endpoint) endpoint {
					ep.Port = -ep.Port
					return ep
				},
				func(base, faulted endpoint) error {
					return errors.Join(
						errInvalidEndpoint,
						law.TargetAs(&examplePortError{Host: base.Host, Port: faulted.Port}, portDiff),
					)
				},
			),
		},
	)
	stats := assay.Check(tb, prop, assay.WithChecks(20), assay.WithSeed(1), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 20
}

func ExampleErrTarget() {
	errSyntax := errors.New("syntax error")
	errRange := errors.New("out of range")
	errOther := errors.New("other failure")

	got := &exampleFieldError{field: "port", kind: errSyntax, cause: errRange}
	match := law.ErrTarget()

	okSingle := match(got, errSyntax) == ""
	okBoth := match(got, errors.Join(errSyntax, errRange)) == ""
	missOther := match(got, errors.Join(errSyntax, errOther)) != ""

	fmt.Println(okSingle, okBoth, missOther)
	// Output:
	// true true true
}

func ExampleErrAs() {
	diff := law.ErrAs(func(got, want *examplePortError) string {
		if *got == *want {
			return ""
		}
		return fmt.Sprintf("got %+v, want %+v", *got, *want)
	})

	wrapped := fmt.Errorf("dial: %w", &examplePortError{Host: "api.internal", Port: -1})
	want := &examplePortError{Host: "api.internal", Port: -1}
	wrongCoord := &examplePortError{Host: "api.internal", Port: 70000}
	unrelated := errors.New("connection refused")

	okNil := diff(nil, nil) == ""
	okWrapped := diff(wrapped, want) == ""
	missCoord := diff(wrapped, wrongCoord) != ""
	missUnrelated := diff(unrelated, unrelated) != ""

	fmt.Println(okNil, okWrapped, missCoord, missUnrelated)
	// Output:
	// true true true true
}

func ExampleRoundTrip() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleRoundTrip")
	defer tb.close()

	u32Codec := law.Codec[uint32]{
		Encode: func(v uint32) ([]byte, error) {
			return binary.BigEndian.AppendUint32(nil, v), nil
		},
		Decode: func(b []byte) (uint32, error) {
			if len(b) != 4 {
				return 0, errors.New("invalid uint32 frame length")
			}
			return binary.BigEndian.Uint32(b), nil
		},
	}

	prop := law.RoundTrip(assay.Int[uint32](), u32Codec, law.Equal[uint32]())
	stats := assay.Check(tb, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 50
}

func ExampleBijectionRoundTrip() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleBijectionRoundTrip")
	defer tb.close()

	type coord struct {
		Row int
		Col int
	}
	const cols = 16
	indexBijection := law.Bijection[int, coord]{
		Forward: func(idx int) (coord, error) {
			if idx < 0 {
				return coord{}, errors.New("negative index")
			}
			return coord{Row: idx / cols, Col: idx % cols}, nil
		},
		Reverse: func(c coord) (int, error) {
			if c.Row < 0 || c.Col < 0 || c.Col >= cols {
				return 0, errors.New("invalid coordinate")
			}
			return c.Row*cols + c.Col, nil
		},
	}

	prop := law.BijectionRoundTrip(assay.Range(0, 255), indexBijection, law.Equal[int]())
	stats := assay.Check(tb, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 50
}

func ExampleBijectionCanonical() {
	type coord struct {
		Row int
		Col int
	}
	parseStrictNonNeg := func(s string) (int, bool) {
		if s == "" || (len(s) > 1 && s[0] == '0') {
			return 0, false
		}
		for i := range len(s) {
			if s[i] < '0' || s[i] > '9' {
				return 0, false
			}
		}
		n, err := strconv.Atoi(s)
		return n, err == nil && n >= 0 && n <= 99
	}
	coordBijection := law.Bijection[coord, string]{
		Forward: func(c coord) (string, error) {
			if c.Row < 0 || c.Row > 99 || c.Col < 0 || c.Col > 99 {
				return "", errors.New("coordinate out of bounds")
			}
			return strconv.Itoa(c.Row) + ":" + strconv.Itoa(c.Col), nil
		},
		Reverse: func(s string) (coord, error) {
			rStr, cStr, ok := strings.Cut(s, ":")
			if !ok {
				return coord{}, errors.New("missing separator")
			}
			r, okR := parseStrictNonNeg(rStr)
			c, okC := parseStrictNonNeg(cStr)
			if !okR || !okC {
				return coord{}, errors.New("non-canonical coordinate")
			}
			return coord{Row: r, Col: c}, nil
		},
	}
	coordGen := assay.Custom(func(at *assay.T) coord {
		return coord{
			Row: assay.Range(0, 99).Draw(at, "row"),
			Col: assay.Range(0, 99).Draw(at, "col"),
		}
	})
	probeGen := assay.OneOf(
		assay.String(0, 8, assay.Alphabet("0123456789:")),
		assay.Just("00:1"),
	)

	opts := []assay.Option{assay.WithChecks(40), assay.WithSeed(1), assay.WithEnv(nil)}
	tbFwd := newExampleTB("ExampleBijectionCanonical/forward")
	defer tbFwd.close()
	s1 := assay.Check(tbFwd, law.BijectionCanonical(
		coordGen, probeGen, coordBijection, law.Equal[coord](), law.Equal[string](),
	), opts...)

	canonicalStrGen := assay.Map(coordGen, func(c coord) string {
		return strconv.Itoa(c.Row) + ":" + strconv.Itoa(c.Col)
	})
	tbInv := newExampleTB("ExampleBijectionCanonical/inverse")
	defer tbInv.close()
	s2 := assay.Check(tbInv, law.BijectionRoundTrip(
		canonicalStrGen, coordBijection.Inverse(), law.Equal[string](),
	), opts...)

	fmt.Println("failed:", tbFwd.Failed() || tbInv.Failed(), "checks:", s1.Checks+s2.Checks)
	// Output:
	// failed: false checks: 80
}

func ExampleCanonical() {
	const frameVersion = 0x01
	gen := assay.Int[uint16]()
	frameCodec := law.Codec[uint16]{
		Encode: func(v uint16) ([]byte, error) {
			return binary.BigEndian.AppendUint16([]byte{frameVersion}, v), nil
		},
		Decode: func(b []byte) (uint16, error) {
			if len(b) != 3 || b[0] != frameVersion {
				return 0, errors.New("non-canonical frame")
			}
			return binary.BigEndian.Uint16(b[1:3]), nil
		},
	}

	opts := []assay.Option{assay.WithChecks(30), assay.WithSeed(1), assay.WithEnv(nil)}
	failed := false
	// In a real test with *testing.T, isolate each assay.Check call in t.Run.
	runSub := func(sub string, prop func(*assay.T)) assay.Stats {
		subTB := newExampleTB("ExampleCanonical/" + sub)
		defer subTB.close()
		st := assay.Check(subTB, prop, opts...)
		failed = failed || subTB.Failed()
		return st
	}
	s1 := runSub("canonical", law.Canonical(gen, frameCodec))
	s2 := runSub("trailing", law.TrailingGarbageRefused(gen, frameCodec))
	s3 := runSub("truncated", law.TruncatedRefused(gen, frameCodec))

	fmt.Println("failed:", failed, "checks:", s1.Checks+s2.Checks+s3.Checks)
	// Output:
	// failed: false checks: 90
}

func ExamplePrefixFree() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExamplePrefixFree")
	defer tb.close()

	uvarintCodec := law.PrefixCodec[uint64]{
		Encode: func(v uint64) ([]byte, error) {
			return binary.AppendUvarint(nil, v), nil
		},
		DecodePrefix: func(b []byte) (uint64, int, error) {
			v, n := binary.Uvarint(b)
			if n <= 0 {
				return 0, 0, errors.New("invalid uvarint prefix")
			}
			return v, n, nil
		},
	}

	prop := law.PrefixFree(assay.Int[uint64](), uvarintCodec, law.Equal[uint64]())
	stats := assay.Check(tb, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 50
}

func exampleFastIsqrt(n int) int {
	if n < 2 {
		return n
	}
	lo, hi := 1, n/2
	for lo < hi {
		mid := lo + (hi-lo+1)/2
		if mid <= n/mid {
			lo = mid
		} else {
			hi = mid - 1
		}
	}
	return lo
}

func exampleRefIsqrt(n int) int {
	r := 0
	for r+1 <= n/(r+1) {
		r++
	}
	return r
}

func ExampleDifferential() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleDifferential")
	defer tb.close()

	prop := law.Differential(
		assay.Range(0, 1000),
		law.Pure(exampleFastIsqrt),
		law.Pure(exampleRefIsqrt),
		law.Equal[int](),
	)
	stats := assay.Check(tb, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 50
}

func ExampleDifferentialErr() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleDifferentialErr")
	defer tb.close()

	errNegative := errors.New("negative input")
	fastIsqrt := func(n int) (int, error) {
		if n < 0 {
			return 0, fmt.Errorf("isqrt(%d): %w", n, errNegative)
		}
		return exampleFastIsqrt(n), nil
	}
	refIsqrt := func(n int) (int, error) {
		if n < 0 {
			return 0, errNegative
		}
		return exampleRefIsqrt(n), nil
	}

	prop := law.DifferentialErr(
		assay.Range(-20, 1000),
		law.PureErr(fastIsqrt),
		law.PureErr(refIsqrt),
		law.Equal[int](),
		law.ErrIs(errNegative),
	)
	stats := assay.Check(tb, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 50
}

func ExampleTotalOrder() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleTotalOrder")
	defer tb.close()

	type version struct {
		major int
		minor int
	}
	verGen := assay.Custom(func(at *assay.T) version {
		return version{
			major: assay.Range(0, 5).Draw(at, "major"),
			minor: assay.Range(0, 5).Draw(at, "minor"),
		}
	})
	cmpVersion := func(a, b version) int {
		return cmp.Or(cmp.Compare(a.major, b.major), cmp.Compare(a.minor, b.minor))
	}

	prop := law.TotalOrder(verGen, cmpVersion, law.Equal[version]())
	stats := assay.Check(tb, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 50
}

func ExampleJoinSemilattice() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleJoinSemilattice")
	defer tb.close()

	joinMax := func(a, b int) int {
		return max(a, b)
	}
	prop := law.JoinSemilattice(assay.Range(-100, 100), law.Pure2(joinMax), law.Equal[int]())
	stats := assay.Check(tb, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 50
}

func ExamplePureFault() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExamplePureFault")
	defer tb.close()

	type routeRule struct {
		Path    string
		Retries int
	}
	errInvalidRule := errors.New("invalid route rule")
	errEmptyPath := errors.New("empty path")
	errNegativeRetries := errors.New("negative retries")

	validateRule := func(r routeRule) error {
		if r.Path == "" {
			return &exampleFieldError{field: "path", kind: errInvalidRule, cause: errEmptyPath}
		}
		if r.Retries < 0 {
			return &exampleFieldError{field: r.Path, kind: errInvalidRule, cause: errNegativeRetries}
		}
		return nil
	}
	ruleGen := assay.Custom(func(at *assay.T) routeRule {
		return routeRule{
			Path:    "/" + assay.String(1, 8, assay.RuneRange('a', 'z')).Draw(at, "seg"),
			Retries: assay.Range(0, 5).Draw(at, "retries"),
		}
	})

	prop := law.SingleFault(
		ruleGen,
		law.Pure(validateRule),
		nil,
		law.ErrTarget(),
		[]law.Fault[routeRule, error]{
			law.PureFault("empty-path", errors.Join(errInvalidRule, errEmptyPath), func(r routeRule) routeRule {
				r.Path = ""
				return r
			}),
			law.PureFault("negative-retries", errors.Join(errInvalidRule, errNegativeRetries), func(r routeRule) routeRule {
				r.Retries = -r.Retries
				return r
			}).When(func(r routeRule) bool {
				return r.Retries > 0
			}).Check(func(base, _ routeRule, got error) string {
				var fe *exampleFieldError
				if !errors.As(got, &fe) || fe.field != base.Path {
					return fmt.Sprintf("got error %v, want field %q", got, base.Path)
				}
				return ""
			}),
		},
	)
	stats := assay.Check(tb, prop, assay.WithChecks(40), assay.WithSeed(1), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 40
}

func ExamplePureFaultFn() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExamplePureFaultFn")
	defer tb.close()

	type endpoint struct {
		Host string
		Port int
	}
	var errEmptyHost error = &examplePortError{Host: "", Port: 0}
	validate := func(ep endpoint) error {
		if ep.Host == "" {
			return errEmptyHost
		}
		if ep.Port < 1 || ep.Port > 65535 {
			return &examplePortError{Host: ep.Host, Port: ep.Port}
		}
		return nil
	}
	epGen := assay.Custom(func(at *assay.T) endpoint {
		return endpoint{
			Host: assay.String(1, 10, assay.RuneRange('a', 'z')).Draw(at, "host"),
			Port: assay.Range(1, 65535).Draw(at, "port"),
		}
	})
	portErrDiff := law.ErrAs(func(got, want *examplePortError) string {
		if *got == *want {
			return ""
		}
		return fmt.Sprintf("got %+v, want %+v", *got, *want)
	})

	prop := law.SingleFault(
		epGen,
		law.Pure(validate),
		nil,
		portErrDiff,
		[]law.Fault[endpoint, error]{
			law.PureFault("empty-host", errEmptyHost, func(ep endpoint) endpoint {
				ep.Host = ""
				return ep
			}),
			law.PureFaultFn(
				"negated-port",
				func(ep endpoint) endpoint {
					ep.Port = -ep.Port
					return ep
				},
				func(base, faulted endpoint) error {
					return &examplePortError{Host: base.Host, Port: faulted.Port}
				},
			),
		},
	)
	stats := assay.Check(tb, prop, assay.WithChecks(20), assay.WithSeed(1), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 20
}

func ExampleSingleFault() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleSingleFault")
	defer tb.close()

	type endpointConfig struct {
		Host       string
		Port       int
		MaxRetries int
	}
	errEmptyHost := errors.New("empty host")
	errInvalidPort := errors.New("port out of range")
	errNegativeRetries := errors.New("negative max retries")

	validateEndpoint := func(cfg endpointConfig) error {
		if cfg.Host == "" {
			return errEmptyHost
		}
		if cfg.Port < 1 || cfg.Port > 65535 {
			return errInvalidPort
		}
		if cfg.MaxRetries < 0 {
			return errNegativeRetries
		}
		return nil
	}
	cfgGen := assay.Custom(func(at *assay.T) endpointConfig {
		return endpointConfig{
			Host:       assay.String(1, 12, assay.ASCII()).Draw(at, "host"),
			Port:       assay.Range(1, 65535).Draw(at, "port"),
			MaxRetries: assay.Range(0, 5).Draw(at, "max_retries"),
		}
	})

	prop := law.SingleFault(
		cfgGen,
		law.Pure(validateEndpoint),
		nil,
		law.ErrIs(errEmptyHost, errInvalidPort, errNegativeRetries),
		[]law.Fault[endpointConfig, error]{
			law.PureFault("empty-host", errEmptyHost, func(cfg endpointConfig) endpointConfig {
				cfg.Host = ""
				return cfg
			}),
			{
				Name: "port-out-of-range",
				Apply: func(at *assay.T, cfg endpointConfig) endpointConfig {
					cfg.Port = assay.OneOf(
						assay.Range(-100, 0),
						assay.Range(65536, 70000),
					).Draw(at, "bad_port")
					return cfg
				},
				Want: errInvalidPort,
			},
			law.PureFault("negative-retries", errNegativeRetries, func(cfg endpointConfig) endpointConfig {
				cfg.MaxRetries = -cfg.MaxRetries
				return cfg
			}).When(func(cfg endpointConfig) bool {
				return cfg.MaxRetries > 0
			}),
		},
	)
	stats := assay.Check(
		tb,
		prop,
		assay.WithChecks(60),
		assay.WithSeed(1),
		assay.WithSwarm(),
		assay.WithEnv(nil),
	)

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 60
}

func ExampleSingleFault_diagnosticCodes() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleSingleFault_diagnosticCodes")
	defer tb.close()

	type ruleSpec struct {
		Name   string
		Weight int
	}
	lintRule := func(r ruleSpec) []string {
		var codes []string
		if r.Name == "" {
			codes = append(codes, "E_EMPTY_NAME")
		}
		if r.Weight <= 0 {
			codes = append(codes, "E_NON_POSITIVE_WEIGHT")
		}
		return codes
	}
	ruleGen := assay.Custom(func(at *assay.T) ruleSpec {
		return ruleSpec{
			Name:   assay.String(1, 10, assay.ASCII()).Draw(at, "name"),
			Weight: assay.Range(1, 100).Draw(at, "weight"),
		}
	})

	prop := law.SingleFault(
		ruleGen,
		law.Pure(lintRule),
		nil,
		law.SlicesEqual[string](),
		[]law.Fault[ruleSpec, []string]{
			law.PureFault("empty-name", []string{"E_EMPTY_NAME"}, func(r ruleSpec) ruleSpec {
				r.Name = ""
				return r
			}),
			{
				Name: "non-positive-weight",
				Apply: func(at *assay.T, r ruleSpec) ruleSpec {
					r.Weight = assay.Range(-20, 0).Draw(at, "bad_weight")
					return r
				},
				Want: []string{"E_NON_POSITIVE_WEIGHT"},
			},
		},
	)
	stats := assay.Check(tb, prop, assay.WithChecks(40), assay.WithSeed(1), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 40
}
