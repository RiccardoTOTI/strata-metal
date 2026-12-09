# Confronto: Strata-Metal fork vs DwarfStar (antirez/ds4) per Qwen4 su M4 Pro 24GB

Data: 2026-12-09. ds4 analizzato a commit 807d81a (clone shallow).

## Che cos'è ds4 (DwarfStar)

Engine C auto-contenuto di Salvatore Sanfilippo (antirez), target primario
**DeepSeek V4 Flash / V4.1 / GLM 5.2-5.3**, con **Qwen4-35B-A3B come modello
minore "text only"** su Metal/CUDA/ROCm. Non è un runner GGUF generale: usa solo
i GGUF che il progetto produce. Metal è il target primario ma la documentazione
partizia a **64 GB** di RAM; per modelli più grandi c'è `--ssd-streaming`.

- Codice: `ds4.c` (4 MB), `ds4_metal.m` (2.5 MB), `metal/qwen4.metal` (5.860 righe),
  `metal/moe.metal` (9.928 righe), `ds4_qwen4_cuda.cuh` (2.543 righe).
- Qwen4 in ds4 = quant **Q4_K routed**: file da 60.86 GiB, di cui **22.71 GiB di
  pesi** + tabella n-gram BF16 da 38.15 GiB letta da disco (con page cache OS).
- Speculative: MTP built-in (`--mtp`), vocabolario draft troncato a 98.304 entry
  (salta ~600 MB di lettura per guess).

## Numeri ds4 (dai loro docs, Qwen4 Q4_K, greedy)

| Macchina | Prefill 8K | Decode | Decode + MTP |
|---|---|---|---|
| M5 Max (614 GB/s) | 1.832 tok/s | 69.2 | 79.3 |
| DGX Spark (273 GB/s) | 2.300 tok/s | 35.7 | 40.5 |
| Gorgon Halo (273 GB/s) | 1.445 tok/s | 25.5 | 30.1 |

Modello di banda proprio: **~5.54 GB di traffico per token** (trunk 5.25 + vocab
1.02 + expert 0.57 + stato/KV). A 273 GB/s (come M4 Pro) il tetto teorico è
**~49 tok/s**, a banda misurata ~43 tok/s — e questo è da modello *residente*.

## Numeri nostri (Strata-Metal fork, misurati su questa M4 Pro 24GB)

| Metrica | Valore |
|---|---|
| Decode contesto corto (DFlash2 `--spec 8`) | **96–100 tok/s** |
| Decode a 120K contesto | **66 tok/s** (stabile) |
| Prefill 13.7K–112K | **655–691 tok/s** |
| Prefill 3.5K | 484 tok/s (overhead chunk) |
| TTFT a caldo (prefix cache) | 0.06–0.08 s |
| Swap/RSS | stabili, nessun drift |

## Verdetto per M4 Pro 24GB + Qwen4

**Strata-Metal fork vince nettamente.** Motivi:

1. **Fit in memoria**: il pack GSQ-RCO IQ3_XXS (14.5 GB) + PLE (10.7 GB, streamato)
   sta nell'arena 9.5 GB wired con expert caldi REAP. Il Q4_K di ds4 pesa 22.71 GiB
   > tetto di residency Metal (~18 GB su 24 GB) → ds4 sarebbe **costretto in
   SSD streaming** per i pesi, e i docs ds4 non prevedono nemmeno 24 GB per Qwen4
   (la tabella memoria parte da 64 GB).
2. **Banda**: il modello di banda di ds4 stesso dà ~43–49 tok/s di tetto su M4 Pro
   con Q4_K *residente*; streaming peggiore. Noi misuriamo 96–100 tok/s reali
   (quant più denso + drafting DFlash2 con vocab 85k).
3. **Contesto lungo**: ds4 non dokumenta KV compresso per Qwen4; il fork ha K4V4 +
   FP16 indexer + MFlashKV fino a 512K–1M, testati.
4. **N-gram**: ds4 tiene una tabella BF16 da 38 GiB su disco; il fork ha PLE Q4
   (10.7 GB) con reader a righe e cache.

## Cosa Rubare da ds4 (idee valide)

1. **Budget di banda per token (GB/token)**: méthodologia eccellente per definire
   il tetto e misurare l'efficienza dei kernel. Da adottare nei nostri benchmark:
   calcolare GB/token effettivi e confrontare con 273 GB/s.
2. **Launch grouping dei layer ricorrenti** (CUDA graph replay): equivalente della
   nostra ottimizzazione "dispatch coalescing" — su Metal, un dispatch per layer
   GDN invece di tre.
3. **Vocab troncato del drafter**: già abbiamo l'equivalente (85k zero-CJK, ancora
   più piccolo dei loro 98k).
4. **Architettura single-file** come riferimento di leggibilità; non da adottare
   (il fork Strata ha parity test e gate di exactness che ds4 non ha per Qwen4).

## Opzione di confronto diretto

Buildare ds4 e misurarlo su questa macchina richiederebbe ~61 GB di download
(Q4_K 60.86 GiB) e l'esecuzione in SSD streaming. Sconsigliato come investimento:
il tetto di banda e il fit in RAM dicono già in anticipo che perde. Se serve una
prova empirica, si può fare con `--ssd-streaming-cache-experts` minimo.
