# Security Policy

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues, discussions, or pull requests.**

Report vulnerabilities privately through GitHub's [Private Vulnerability Reporting](https://github.com/greatliontech/assay/security/advisories/new) for this repository, especially issues involving untrusted input decoding boundaries:

- **`"assay1:..."` replay token decoding**: Bypassing the `1 MiB` (`1 << 20` bytes) `compress/flate` decompression ceiling, strict base64url or header/opcode framing validation, or triggering panics or unbounded memory/CPU consumption on malformed `ASSAY_REPLAY` inputs.
- **`MakeFuzz` byte decoding**: Panics, out-of-bounds reads, or unbounded resource amplification when decoding arbitrary `[]byte` fuzz inputs across generators or state-machine drivers.

Please include:

- Affected `assay` version or commit SHA, Go toolchain version (`go version`), and OS/architecture (`GOOS`/`GOARCH`).
- Minimal reproduction test case, `ASSAY_REPLAY` token, or raw `[]byte` fuzz input.
- Observed behavior versus the relevant specification in [`docs/specs/`](docs/specs/README.md) and estimated impact.

We aim to acknowledge reports promptly, coordinate a fix and regression test, and arrange disclosure timing in the private GitHub Security Advisory thread before public release.

## Supported Versions

During pre-`v1.0` (`v0.x`) development, security fixes land on `main` and ship in the next `v0.x` release.
