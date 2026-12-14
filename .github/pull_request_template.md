<!--
Start the PR title with its area: [Metal], [Preset], [Server], [CI], [Benchmark], or [Docs]
Example: [Metal] guard gdn_scanf_8 threadgroup size on M2 Pro
-->

## Problem & Result
<!-- What triggered this change, and the measured before/after result (with chip, RAM, and flags). -->

## Related Issue
<!-- Link to the issue (e.g. Fixes #12), or "none". -->

## Approach & Compatibility
<!-- Why this approach? Name any new opt-in `STRATA_METAL_*` env var and confirm whether the default path stays unchanged. -->

## Validation
<!-- Replace placeholders with exact commands and observed outputs on your machine. -->

**Passed:**
- [ ] `./scripts/verify_metal.sh`
- [ ] Relevant GPU parity tests (`gr_parity` / `mma_parity` / `expert_parity` / `STRATA_METAL_NFCHECK=1`)
- [ ] End-to-end check (`bench/repro_metal.py` or server smoke test)

**Hardware & environment tested:**
<!-- e.g. Apple M4 Pro 24 GB · macOS 26.x · Qwen4-35B-A3B GSQ-RCO-IQ3_XXS -->

**Not run / limits:**
<!-- List any checks or Apple Silicon families (e.g. M1/M2/M3/M5) not tested. -->
