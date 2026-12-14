# Third-Party Notices & Credits

This project is a specialized Apple Silicon (Metal 4) fork of **[Strata](https://github.com/Niko1221/Strata)**, distributed under the MIT License (see [LICENSE](LICENSE)).

## Core Codebase & Libraries

- **Strata** (`https://github.com/Niko1221/Strata`)
  - Copyright (c) 2026 Niko1221 and the Strata contributors
  - License: MIT License
  - Base engine, GDN/QSA/MoE Metal foundations, conversation cache/spill infrastructure (including PRs `#9663`, `#9668`, `#9670`, `#9703`), OpenAI/Anthropic HTTP server.
- **qoder3/Strata** (`https://github.com/qoder3/Strata`)
  - License: MIT License
  - Apple Silicon Metal fork contributions ported and calibrated here (`gr_down_q8_4_2_r2`, `gr_up_q8_l1`, SROA `gemv16` unroll, `BF16` `gemv16`, `STRATA_METAL_ROUTER_BF16`, `STRATA_METAL_CUT_SKIP`, and Phase 4d QSA split top-k / `qsa_score_t` adaptations).
- **ggml / llama.cpp quant layouts** (`third_party/ggml`, `third_party/strata-ggml`)
  - Copyright (c) The ggml authors
  - License: MIT License
- **Apple `metal-cpp`** (`https://developer.apple.com/metal/cpp/`)
  - Downloaded at build time (pinned SHA-256); subject to Apple's Apache-2.0 / Apple Metal C++ license terms.

## Model Weights, Quantizations, Adapters & Research Credits

Model files are downloaded separately at setup time and retain their respective licenses:

- **Qwen4-35B-A3B** — Alibaba Qwen Team (Apache-2.0 / Qwen License)
- **GSQ-RCO Quantizations** — [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- **Looped-Qwen4-35B-A3B (`v2.2` Open-Channel Pure-Recurrence adapter)** — [sliderforthewin](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)
- **DFlash 2 Speculative Drafter** — [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **PLE-Q4 Per-Layer Embedding Table** — [Strata Engine](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)
- **GSQ-RCO Bundle & Opt-in `cvec-nht` Control Vector** — [alesha-pro](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)
- **UD-IQ4_XS Quantization** — [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- **GDN Checkpoint Compression Inspiration** — [incoai/splash](https://github.com/incoai/splash) (adapted and extended here to IEEE FP16 with automatic FP32 fallback and bidirectional spill compatibility)
