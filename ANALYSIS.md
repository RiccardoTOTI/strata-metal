# Analisi Strata → inference engine Metal 4 per Qwen4 (M4, 24/36 GB unified)

Obiettivo: fork leggero e velocissimo, solo Metal, solo Qwen4-35B-A3B, target 24/36 GB RAM unificata.

## 0. Fatto chiave

Il branch upstream **`feat/looped-v4-t3-metal`** (HEAD `cd5cb24fe`, 28 commit avanti su `main`) È già un fork
"Strata-Metal" mirato a Qwen4 su Apple Silicon **24 GB, macOS 26+ Metal 4**, con benchmark pubblicati
su **M4 Pro 24 GB / macOS 27.2.1** — esattamente la nostra macchina. `main` invece è il prodotto
multi-piattaforma generale (CUDA/HIP/SYCL/Metal, Tauri app, installer Windows/Linux).

**Decisione consigliata: base del fork = `feat/looped-v4-t3-metal`, non `main`.**

## 1. Cosa contiene il repo (v0.2.28, engine 0.1.74/0.1.75)

| Componente | Size | Verdetto per il nostro obiettivo |
|---|---|---|
| `engine/metal/` (3.5M) | runtime Metal + 32 kernel MSL + `window.cpp` (4.153 righe) | **CENTRALE — tenere tutto** |
| `engine/src/` (33M, 181 file .cu) | CUDA engine + host shared | Solo parte: il Metal engine riusa gli host source di `src/` via `metal_compat/` (header che danno ai sorgenti i nomi API CUDA su Metal). **Non cancellare a occhio: prunare con il linker** |
| `engine/sycl/` (9.2M) | Intel Arc | **Butta** |
| `engine/include/` (3.6M, 414 header) | geometrie, quant, q4_lite, qwen35 | Tenere solo q4_lite/q4lite, quant, core, metal_compat |
| `engine/third_party/strata-ggml` (7.1M) | ggml vendored | Serve al reader GGUF e alla vision (ggml Metal backend); prunare i backend ggml non usati |
| `engine/tests/` (9.8M) | parity/gates, incl. `tests/qwen4/` (harness Q4-REF) | Tenere i gate Qwen4 (q4_drift.py, q4_exact.py); il resto filtrare |
| `terminal/` (30M) | CLI `strata`, server Python OpenAI/Anthropic-compatible | **Tenere**: è l'unico layer di serving; il fork lo usa per API e preset |
| `app/` (17M) | Tauri desktop + host Node | **Butta** (non serve a un engine) |
| `docs/` (49M) | documentazione (incl. PDF paper) | Tenere solo MAC.md, QWEN4_35B.md, DETAILS.md, GDN_CONTRACT.md; il resto via |
| `tools/` | packaging, docker, nix, dgx-spark, release grid | **Butta** tranne `tools/research` e gli harness bench |
| Modelli non-Qwen4 | Hy4-Flash (Tencent), Inkling2, Gyro trellis, Flash-Next, Ling32, Qwen3.6 | **Butta i path**: kernel `gr*.metal`, `gdn*` sono però usati dal trunk Qwen4 (GDN = gated delta net, Qwen4 lo usa) — verificare dipendenze prima di tagliare |

## 2. Le cose migliori di Strata (da conservare)

1. **Quant custom S_K / "Ling-style"** (`sk_codes.metal`): superblock 256 pesi, 8 codici (58→262 B),
   tabella E8P per S2_E8P, FWHT-128 sulle attivazioni degli expert. Decodifica con simdgroup row-dot.
   Questo è ciò che rende il pack GSQ-RCO/Q4_K_M veloce: densità alta + arithmetic semplice.
2. **MoE routed con expert streaming + arena** (`stream.cpp`, `arena_budget.h`): arena "wired" (`mlock`)
   dentro la quota Metal, read-ahead degli expert probabili del layer successivo, file expert
   ri-pacchettizzati (`STRX`, 3 matrici contigue per expert → 1 richiesta SSD). Su M4 32 GB: +17% decode,
   +30% prefill vs file non ri-pacchettato.
3. **Drafting speculativo**: MTP in-model (output identico token-per-token), DFlash2 (+45–100% decode),
   suffix drafter. Sul branch: DFlash2 con vocabolario draft zero-CJK da 85k (`--spec 8`).
4. **Pipeline Qwen4 completa su Metal**: formato `.strata` v1.1/v1.2 dentro GGUF (`qwen4exp.strata_experts`),
   dense in GGUF, expert S_K dal file owner; kernel `q4m_mm/q4m_moe/q4m_act_rot/q4m_swiglu_rot`;
   harness di exactness (top-1/KL vs BF16, gate `q4_drift.py`).
5. **KV compatto**: Qwen4 ha solo 10 layer full-attn (2 KV head × 256) → KV minuscolo; sul branch
   `STRATA_METAL_KV_K4` (FWHT-256 + int8 K / 4-bit V per 32) + indexer FP16 + **MFlashKV** (pool hot RAM
   64K celle + spill NVMe tiered, bit-exact, 6 thread I/O). Contesto nativo 1M senza YaRN.
6. **Determinismo e parity test**: ogni kernel ha un riferimento in double-precision nei test.
7. **Server Python già pronto**: OpenAI + Anthropic API, chat web, MCP, parallel slots.

## 3. Cosa NON serve (da rimuovere nel fork)

- Backends CUDA (181 .cu), HIP, SYCL/Intel, DGX Spark, multi-GPU (`mgpu`), layer-split.
- Installer/packaging Windows e Linux, MSVC PDB, AVX-512 CPU kernels, build "portable".
- Tauri desktop app (`app/`), update feed, branding/supporter files, README tradotti (8 lingue).
- Model family: Hy4-Flash (opt-in CMake già pronto: `STRATA_BUILD_HY4_FLASH_METAL=OFF`), Inkling2,
  Gyro trellis, Qwen3.6/Flash-Next *solo se* il path Qwen4 non li condivide (verificare: il Looped adapter
  e parte del serving Flash-Next potrebbero essere condivisi col trunk Qwen4).
- `--loop-adapter` per Flash-Next → sul branch diventa l'adapter **Qwen4 Looped v2.2**, tenerlo (è il
  moltiplicatore di qualità/velocità del branch), ma il path Flash-Next no.
- docs 49M → ~5 file.

Attenzione: `engine/metal` riusa `engine/src` via `metal_compat` (header che mappano i nomi CUDA su Metal).
Il pruning va fatto per-target CMake, tenendo i file host che `window.cpp`/`stream.cpp` compilano.

## 4. Dove si ottengono prestazioni migliori (M4 Pro 24GB, macOS 26+)

Misurate sul branch, M4 Pro 24GB (da `bench/results/m4-pro-24gb.json` e preset README):

| Modalità | Decode | Prefill | Note |
|---|---|---|---|
| t1 (lossless 40 layer, arena 10.4 GB wired, 256K) | **93 tok/s** (think) | — | 10/10 gate, KL 0 |
| t1 1M + MFlashKV | 44.6 tok/s @40K ctx | 455.8 tok/s | 3/3 NIAH |
| t3 Looped (T=3 phase-adaptive, arena 7.5 GB) | **83.4 tok/s** | 464 tok/s @65K (2.77×) | 0 swap a 512K |
| t3 1M | 61.5 tok/s | — | swap 0 |

Levo residui (dove siamo ancora sotto il tetto di banda M4 Pro ≈ 273 GB/s):

1. **Arena più grande / resident-first**: con IQ3_XXS (14.5 GB GGUF + 10.7 GB PLE) su 24 GB serve lo
   streaming, ma il PLE table (n-gram/PLE, letto a poche righe) e gli expert caldi REAP possono stare
   quasi tutti in RAM: alzare l'arena wired verso 12–14 GB quando lo swap è ~0 (il benchmark mostra
   13.8 GB di swap usato in default — reducing swap = decode più stabile).
2. **AOT metallib invece di kernel compilati a runtime**: i kernel MSL sono compilati a runtime
   (prima richiesta lenta: fino a 9.2 s su M2 Ultra). Pre-compilare `.metallib` per la geometria
   q4_lite toglie il cold start e permette `fast math` mirato per chip.
3. **simdgroup_matrix per i GEMM densi e per i batch MoE**: `mma.metal` esiste (235 righe) ma il path
   pair-wise `q4m_moe` è row-dot simdgroup. Con topk expert raggruppati in "matmul2d GEMM" (esiste come
   `sxmm` per il prompt) il decode benefit su M4 (poche GPU core vs M5 Max) è il punto più promettente.
4. **Prefill via MetalPerformancePrimitives**: già attivo su macOS 26+ (noi siamo su 27.2 → ok).
   Tail-Looped prefill T=1 dà già 2.77×; resta da estendere a chunk >2K e a prompt agentici cached.
5. **KV**: K4V4 + indexer FP16 già misurati near-lossless (KL 6e-6). Su 24 GB ogni GiB è tok/s:
   tenere KV hot ≤ 512K (64K celle pool) e il resto su NVMe (M4 Pro SSD ~7 GB/s).
6. **Drafting**: `--spec 8` DFlash2 con vocab 85k = +50–100% decode. Tunare `--draft-conf` e il numero
   di draft per il carico agentico (i numeri JSON/code beneficiano di più).
7. **REAP routing profile + mask**: riducono expert toccati per token → meno banda letta → decode più
   veloce a parità di qualità (profilo già in repo, 40 KB, calibrato EN/Code/Math/RU).
8. **Parallelismo di dispatch**: su M4 Pro le dispatch Metal dominano nei decode corti; coalescere
   le dispatch per layer (già parzialmente fatto con "5 interleaved pairs") e usare
   `MTLDispatchThreadgroupsWithIndirectBuffer`/parallel comandi per sovrapposizione expert/router.

## 4b. Cosa rubare da DwarfStar (antirez/ds4) — détail in COMPARE_DS4.md

Confronto fatto il 2026-12-09: ds4 vince solo su DeepSeek V4/GLM (64–128 GB); per
Qwen4 su M4 Pro 24GB il tetto di banda del loro stesso modello (~5.54 GB/token a
273 GB/s → ~43–49 tok/s, con Q4_K da 22.71 GiB costretto in SSD streaming) è la metà
dei 96–100 tok/s misurati dal nostro fork. Restano 3 idee da adottare:

1. **Budget di banda per token (GB/token)**: ilsoro modello (trunk 5.25 + vocab 1.02 +
   expert 0.57 + stato/KV ≈ 5.54 GB/token) è la méthodologia migliore per definire il
   tetto e misurare l'efficienza reale dei kernel. Da adottare nei nostri benchmark:
   calcolare GB/token effettivi per run e rapportarli ai 273 GB/s dell'M4 Pro.
   (Riferimento: il nostro decode a 96–100 tok/s implica ~2.7–2.8 GB/token con DFlash2.)
2. **Launch grouping dei layer ricorrenti**: ds4 su CUDA raggruppa ogni layer GDN in un
   solo launch (CUDA graph replay). Equivalente Metal: un dispatch per layer GDN invece
   di tre — fusione con l'ottimizzazione §4.8 (dispatch coalescing).
3. **Vocab troncato del drafter**: ds4 tronca il vocabolario MTP a 98.304 entry
   (salta ~600 MB di lettura per guess). Abbiamo già l'equivalente più piccolo
   (DFlash2 vocab 85k zero-CJK); resta da verificare che il draft scoring non legga
   mai il vocab completo sui prompt con token fuori dal vocabolario draft.

Da NON adottare: l'architettura single-file (ds4 non ha parity test/gate di exactness
per Qwen4, noi sì) e il percorso Qwen4 di ds4 (Q4_K 60.86 GiB, n-gram BF16 38 GiB su disco).

## 5. Roadmap proposta

1. **Base**: checkout di `upstream/feat/looped-v4-t3-metal` come `main` del nostro fork (o rebase).
2. **Pruning** (CMake target-level, non delete a mano): togliere sycl/, CUDA/HIP build, app/, packaging;
   verificare dipendenze di `src/` via `metal_compat`; target unico `strata-metal`.
3. **Build e gate**: `cmake -S engine/metal` + parity `q4_drift.py` sui probe (K=256, gate GATE).
4. **Benchmark**: `bench/repro_metal.py` del branch (riproduce `m4-pro-24gb.json`) come linea base.
5. **Ottimizzazione** nell'ordine: arena wired tuning → AOT metallib → GEMM MoE (sxmm esteso al decode)
   → dispatch coalescing → REAP/mask default-on.

## 6. Riferimenti rapidi

- `docs/MAC.md` — misurazioni Mac, streaming, limiti macOS 15 vs 26.
- `docs/QWEN4_35B.md` — path q4_lite (CUDA, ma definisce geometria, KV, MTP sidecar).
- `engine/tests/qwen4/README.md` — harness di exactness Q4-REF.
- `presets/qwen4-gsq-iq3xxs-metal/` (sul branch) — preset turnkey 24 GB, setup.sh/run.sh, benchmark.
- `engine/metal/kernels/sk_codes.metal`, `q4m_moe.metal`, `q4m_mm.metal` — quant S_K + MoE Metal.
- `engine/metal/src/engine/stream.cpp`, `arena_budget.h` — expert streaming/arena.
