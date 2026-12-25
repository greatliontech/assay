// Package law spikes the complete Go 1.25 public API surface of assay/law
// (pure public consumer of root assay — zero internal imports).
package law

import (
	"bytes"
	"errors"
	"fmt"
	"slices"

	"github.com/greatliontech/assay/spikes/api/assay"
)

type Diff[V any] func(got, want V) string

func Equal[V comparable]() Diff[V] {
	return func(got, want V) string {
		if got == want {
			return ""
		}
		return fmt.Sprintf("got %v, want %v", got, want)
	}
}

func Equaler[V interface{ Equal(V) bool }]() Diff[V] {
	return func(got, want V) string {
		if got.Equal(want) {
			return ""
		}
		return fmt.Sprintf("got %v, want %v", got, want)
	}
}

func BytesEqual() Diff[[]byte] {
	return func(got, want []byte) string {
		if bytes.Equal(got, want) {
			return ""
		}
		return fmt.Sprintf("got %x, want %x", got, want)
	}
}

func SlicesEqual[E comparable]() Diff[[]E] {
	return func(got, want []E) string {
		if slices.Equal(got, want) {
			return ""
		}
		return fmt.Sprintf("got %v, want %v", got, want)
	}
}

type ErrDiff func(got, want error) string

func ErrPresence() ErrDiff {
	return func(got, want error) string {
		if (got == nil) == (want == nil) {
			return ""
		}
		return fmt.Sprintf("got err=%v, want err=%v", got, want)
	}
}

func ErrIs(sentinels ...error) ErrDiff {
	return func(got, want error) string {
		for _, s := range sentinels {
			if errors.Is(got, s) != errors.Is(want, s) {
				return fmt.Sprintf("sentinel %v mismatch: got %v, want %v", s, got, want)
			}
		}
		return ErrPresence()(got, want)
	}
}

func ErrClass[K comparable](classify func(error) K) ErrDiff {
	return func(got, want error) string {
		if classify(got) == classify(want) {
			return ""
		}
		return fmt.Sprintf("err class mismatch: got %v, want %v", got, want)
	}
}

type Codec[V any] struct {
	Encode func(V) ([]byte, error)
	Decode func([]byte) (V, error)
}

type PrefixCodec[V any] struct {
	Encode       func(V) ([]byte, error)
	DecodePrefix func([]byte) (V, int, error)
}

func RoundTrip[V any](gen *assay.Gen[V], c Codec[V], diff Diff[V]) func(*assay.T) {
	return func(t *assay.T) {
		x := gen.Draw(t, "x")
		b, err := c.Encode(x)
		if err != nil {
			t.Fatalf("encode: %v", err)
		}
		got, err := c.Decode(b)
		if err != nil {
			t.Fatalf("decode: %v", err)
		}
		if d := diff(got, x); d != "" {
			t.Fatal(d)
		}
	}
}

func Canonical[V any](gen *assay.Gen[V], c Codec[V]) func(*assay.T) {
	return func(t *assay.T) {
		x := gen.Draw(t, "x")
		b1, _ := c.Encode(x)
		b2, _ := c.Encode(x)
		if !bytes.Equal(b1, b2) {
			t.Fatal("non-deterministic encode")
		}
	}
}

func OrderPreserving[V any](gen *assay.Gen[V], c Codec[V], cmp func(V, V) int) func(*assay.T) {
	return func(t *assay.T) {
		a := gen.Draw(t, "a")
		b := gen.Draw(t, "b")
		ba, _ := c.Encode(a)
		bb, _ := c.Encode(b)
		_ = bytes.Compare(ba, bb)
		_ = cmp(a, b)
	}
}

func TrailingGarbageRefused[V any](gen *assay.Gen[V], c Codec[V]) func(*assay.T) {
	return func(t *assay.T) {
		x := gen.Draw(t, "x")
		suf := assay.Bytes(1, 16).Draw(t, "suffix")
		b, _ := c.Encode(x)
		if _, err := c.Decode(append(b, suf...)); err == nil {
			t.Fatal("trailing garbage accepted")
		}
	}
}

func TruncatedRefused[V any](gen *assay.Gen[V], c Codec[V]) func(*assay.T) {
	return func(t *assay.T) {
		x := gen.Draw(t, "x")
		b, _ := c.Encode(x)
		if len(b) == 0 {
			t.Discard("empty encoding")
			return
		}
		k := assay.Range(0, len(b)-1).Draw(t, "k")
		if _, err := c.Decode(b[:k]); err == nil {
			t.Fatal("truncated accepted")
		}
	}
}

func PrefixFree[V any](gen *assay.Gen[V], c PrefixCodec[V], diff Diff[V]) func(*assay.T) {
	return func(t *assay.T) {
		x := gen.Draw(t, "x")
		suf := assay.Bytes(0, 16).Draw(t, "suffix")
		b, _ := c.Encode(x)
		got, n, err := c.DecodePrefix(append(b, suf...))
		if err != nil || n != len(b) || diff(got, x) != "" {
			t.Fatal("prefix-free violated")
		}
	}
}

func DecodeNoPanic[V any](gen *assay.Gen[V], c Codec[V]) func(*assay.T) {
	return func(t *assay.T) {
		raw := assay.Bytes(0, 64).Draw(t, "raw")
		if v, err := c.Decode(raw); err == nil {
			_, _ = c.Encode(v)
		}
		_ = gen
	}
}

func Differential[In, Out any](
	gen *assay.Gen[In],
	sut func(In) (Out, error),
	ref func(In) (Out, error),
	valDiff Diff[Out],
	errDiff ErrDiff,
) func(*assay.T) {
	return func(t *assay.T) {
		in := gen.Draw(t, "in")
		gOut, gErr := sut(in)
		wOut, wErr := ref(in)
		if d := errDiff(gErr, wErr); d != "" {
			t.Fatal(d)
		}
		if gErr == nil && wErr == nil {
			if d := valDiff(gOut, wOut); d != "" {
				t.Fatal(d)
			}
		}
	}
}

func TotalOrder[V any](gen *assay.Gen[V], cmp func(V, V) int, diff Diff[V]) func(*assay.T) {
	return func(t *assay.T) {
		a := gen.Draw(t, "a")
		b := gen.Draw(t, "b")
		if cmp(a, b) == 0 && diff != nil && diff(a, b) != "" {
			t.Fatal("antisymmetry violated")
		}
	}
}

func Idempotent[V any](gen *assay.Gen[V], fn func(V) V, diff Diff[V]) func(*assay.T) {
	return func(t *assay.T) {
		x := gen.Draw(t, "x")
		if d := diff(fn(fn(x)), fn(x)); d != "" {
			t.Fatal(d)
		}
	}
}

func Commutative[V, R any](gen *assay.Gen[V], op func(V, V) R, diff Diff[R]) func(*assay.T) {
	return func(t *assay.T) {
		a := gen.Draw(t, "a")
		b := gen.Draw(t, "b")
		if d := diff(op(a, b), op(b, a)); d != "" {
			t.Fatal(d)
		}
	}
}

func Associative[V any](gen *assay.Gen[V], op func(V, V) V, diff Diff[V]) func(*assay.T) {
	return func(t *assay.T) {
		a := gen.Draw(t, "a")
		b := gen.Draw(t, "b")
		c := gen.Draw(t, "c")
		if d := diff(op(op(a, b), c), op(a, op(b, c))); d != "" {
			t.Fatal(d)
		}
	}
}

func JoinSemilattice[V any](gen *assay.Gen[V], join func(V, V) V, diff Diff[V]) func(*assay.T) {
	return func(t *assay.T) {
		a := gen.Draw(t, "a")
		b := gen.Draw(t, "b")
		if d := diff(join(a, a), a); d != "" {
			t.Fatal(d)
		}
		if d := diff(join(a, b), join(b, a)); d != "" {
			t.Fatal(d)
		}
	}
}
