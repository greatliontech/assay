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

func ExampleDifferential() {
	// In a real test, pass t (*testing.T).
	tb := newExampleTB("ExampleDifferential")
	defer tb.close()

	fastIsqrt := func(n int) int {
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
	refIsqrt := func(n int) int {
		r := 0
		for r+1 <= n/(r+1) {
			r++
		}
		return r
	}

	prop := law.Differential(
		assay.Range(0, 1000),
		fastIsqrt,
		refIsqrt,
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
		if n < 2 {
			return n, nil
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
		return lo, nil
	}
	refIsqrt := func(n int) (int, error) {
		if n < 0 {
			return 0, errNegative
		}
		r := 0
		for r+1 <= n/(r+1) {
			r++
		}
		return r, nil
	}

	prop := law.DifferentialErr(
		assay.Range(-20, 1000),
		fastIsqrt,
		refIsqrt,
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
	verGen := assay.Custom(func(t *assay.T) version {
		return version{
			major: assay.Range(0, 5).Draw(t, "major"),
			minor: assay.Range(0, 5).Draw(t, "minor"),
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
	prop := law.JoinSemilattice(assay.Range(-100, 100), joinMax, law.Equal[int]())
	stats := assay.Check(tb, prop, assay.WithChecks(50), assay.WithSeed(1), assay.WithEnv(nil))

	fmt.Println("failed:", tb.Failed(), "checks:", stats.Checks)
	// Output:
	// failed: false checks: 50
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
	cfgGen := assay.Custom(func(t *assay.T) endpointConfig {
		return endpointConfig{
			Host:       assay.String(1, 12, assay.ASCII()).Draw(t, "host"),
			Port:       assay.Range(1, 65535).Draw(t, "port"),
			MaxRetries: assay.Range(0, 5).Draw(t, "max_retries"),
		}
	})

	prop := law.SingleFault(
		cfgGen,
		validateEndpoint,
		nil,
		law.ErrIs(errEmptyHost, errInvalidPort, errNegativeRetries),
		[]law.Fault[endpointConfig, error]{
			{
				Name: "empty-host",
				Apply: func(_ *assay.T, cfg endpointConfig) endpointConfig {
					cfg.Host = ""
					return cfg
				},
				Want: errEmptyHost,
			},
			{
				Name: "port-out-of-range",
				Apply: func(t *assay.T, cfg endpointConfig) endpointConfig {
					cfg.Port = assay.OneOf(
						assay.Range(-100, 0),
						assay.Range(65536, 70000),
					).Draw(t, "bad_port")
					return cfg
				},
				Want: errInvalidPort,
			},
			{
				Name: "negative-retries",
				Pre:  func(cfg endpointConfig) bool { return cfg.MaxRetries > 0 },
				Apply: func(_ *assay.T, cfg endpointConfig) endpointConfig {
					cfg.MaxRetries = -cfg.MaxRetries
					return cfg
				},
				Want: errNegativeRetries,
			},
		},
	)
	stats := assay.Check(
		tb,
		prop,
		assay.WithChecks(60),
		assay.WithSeed(1),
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
	ruleGen := assay.Custom(func(t *assay.T) ruleSpec {
		return ruleSpec{
			Name:   assay.String(1, 10, assay.ASCII()).Draw(t, "name"),
			Weight: assay.Range(1, 100).Draw(t, "weight"),
		}
	})

	prop := law.SingleFault(
		ruleGen,
		lintRule,
		nil,
		law.SlicesEqual[string](),
		[]law.Fault[ruleSpec, []string]{
			{
				Name: "empty-name",
				Apply: func(_ *assay.T, r ruleSpec) ruleSpec {
					r.Name = ""
					return r
				},
				Want: []string{"E_EMPTY_NAME"},
			},
			{
				Name: "non-positive-weight",
				Apply: func(t *assay.T, r ruleSpec) ruleSpec {
					r.Weight = assay.Range(-20, 0).Draw(t, "bad_weight")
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
