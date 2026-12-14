# Contributing to Strata-Metal

Thanks for helping improve **Strata-Metal** — an Apple Silicon **Metal 4** fork of [`qoder3/Strata`](https://github.com/qoder3/Strata) (upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata)) focused on high-throughput, lossless `Qwen4-35B-A3B` inference on Apple Silicon Macs (macOS 26+).

Whether you're reporting a bug on an M1/M2/M3/M4/M5 chip, sharing a benchmark, or submitting a kernel or preset PR, these guidelines keep changes fast to review and safe to merge.

---

## Reporting Bugs & Hardware Issues

1. **Search [existing issues](https://github.com/RiccardoTOTI/strata-metal/issues)** first and add your evidence to an existing thread if one already tracks the problem.
2. **Use the [Bug report](https://github.com/RiccardoTOTI/strata-metal/issues/new?template=bug_report.yml) form** and include:
   - Exact Apple Silicon chip, unified memory size, and macOS version (`sysctl -n machdep.cpu.brand_string hw.memsize && sw_vers -productVersion`).
   - Exact release tag (`VERSION.txt`) or commit SHA (`git rev-parse --short HEAD`).
   - Model quant, PLE table (`PLE-Q4` vs Unsloth `BF16`/`Q8_0`), and `"env"` block from `config-t1.json` / `config-t3.json`.
   - Startup lines + the exact error from `models/qwen4-gsq-iq3xxs/logs/gsq-iq3xxs-*.log` (e.g., whether a `#879` non-finite error occurred in a `prompt` or `first decode` window).
3. **Only report what you directly observed.** If a finding is from reading code rather than running it, label it as *unconfirmed static analysis*.

### Sharing Community Benchmarks

Reports from Apple Silicon hardware we don't own locally (M1/M2/M3/M4 Max/Ultra, M5, 16–192 GB) are very welcome! Use the **[Community benchmark](https://github.com/RiccardoTOTI/strata-metal/issues/new?template=benchmark.yml)** form and include:
- Same-day baseline vs. optimized comparison (same commit/binary, greedy `--temp 0`).
- Exact command and `STRATA_METAL_*` env vars.
- Both speed (`tok/s`, `STRATA_METAL_STEPPROF=8`) and quality verification (`bench/repro_metal.py` `PASS` / `EXEC_OK`, `STRATA_METAL_NFCHECK=1`).

---

## Submitting a Pull Request

### 1. Title & Scope
- Start every PR title with its area tag: `[Metal]`, `[Preset]`, `[Server]`, `[CI]`, `[Benchmark]`, or `[Docs]` (for example: `[Metal] guard gdn_scanf_8 threadgroup size on M2`).
- **One problem per pull request.** Open an issue first to align on scope before a large refactor or default change.
- **New kernel/runtime optimizations must be opt-in** behind a `STRATA_METAL_*` environment variable so the default path stays byte-identical unless a default change is explicitly agreed and measured faster across hardware.

### 2. Local Build & Verification

Run the host verification script before opening a PR (no GPU weights required):

```bash
./scripts/verify_metal.sh
```

This checks:
1. `moe_tile_grid_test` (C++ Metal host unit tests)
2. Python HTTP & loop-control unit tests (`serve.test_loop_controls`)
3. Preset shell syntax & `--dry-run` checks
4. Path hygiene (no hardcoded `/Users/` paths in tracked files)

When modifying **Metal kernels** (`engine/metal/kernels/*.metal`, `engine/metal/src/engine/`), also build and run the relevant GPU parity tests against double-precision CPU references on your Apple Silicon Mac:

```bash
cmake --build build-q4-metal \
  --target strata moe_tile_grid_test gr_parity mma_parity expert_parity cvec_parity \
  -j "$(sysctl -n hw.ncpu)"

# Hyper-Connection simdgroup_matrix parity
GR_Q8=1 GR_MMA=4 ./build-q4-metal/gr_parity

# Dense simdgroup_matrix parity (standard + fast/wide)
./build-q4-metal/mma_parity
./build-q4-metal/mma_parity --fast

# Routed IQ MoE FP16 parity (all 6 GSQ-RCO IQ formats)
EXPERT_F16=1 QUANT_CTAB=1 ./build-q4-metal/expert_parity
```

For end-to-end changes, verify with `STRATA_METAL_NFCHECK=1` (zero NaN/Inf across logits) and `bench/repro_metal.py` (3/3 `PASS` + `EXEC_OK`), and include before/after numbers with your hardware spec in the PR description.

### 3. CI Checks

Every PR targeting `main` automatically runs [`.github/workflows/metal-ci.yml`](workflows/metal-ci.yml) on GitHub's Apple Silicon `macos-26` runner (compiling `strata` + all parity targets, running host C++/Python/preset checks, and smoke-testing `scripts/package_release.sh`).

### 4. Documentation & Licensing
- Keep docs concise and backed by real measurements (always state the chip, RAM, quant, and flags).
- Do not commit model weights, local logs, or machine-specific paths.
- Contributions are licensed under the repository's [MIT License](../LICENSE).
