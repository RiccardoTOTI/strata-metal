# Security Policy

## Reporting a Vulnerability

Please report security issues privately through GitHub's **Security → Report a vulnerability** tab:
https://github.com/RiccardoTOTI/strata-metal/security/advisories/new

Include steps to reproduce, the release tag or commit SHA, and the affected component (Metal engine, HTTP server `terminal/serve/server.py`, or setup/packaging scripts).

For non-sensitive hardening ideas or bugs, open an [issue](https://github.com/RiccardoTOTI/strata-metal/issues).

## Local Server Defaults

- The HTTP server (`terminal/serve/server.py`) binds to **`127.0.0.1`** by default.
- Do not expose `--host 0.0.0.0` to an untrusted network without setting an API key (`"api_key"` in config or `STRATA_API_KEY`).
- Release archives published by [`.github/workflows/metal-release.yml`](workflows/metal-release.yml) include a `.sha256` checksum file; always verify downloads with `shasum -a 256 -c` before running prebuilt binaries.
