# Round 14 — long context (128K kept)

Source audit only; no runs. Context stays 131 072; no sliding window, no
pruning, no KV quantization.

## 1. How attention works in this model (from the sources)

- 40 blocks, full attention every 4th (`FULL_ATTENTION_INTERVAL = 4`) →
  **10 attention layers**; the other 30 are DeltaNet (recurrent, constant
  cost per token, independent of context).
- The attention layers use the model's own **indexer** (sparse attention
  that is part of the trained model, not an approximation we add): keys are
  pooled in groups of 4 tokens (`INDEXER_POOL_WIDTH`), the indexer scores
  every pool and the top 512 pools (`INDEXER_TOKEN_BUDGET = 2048` tokens)
  plus the open trailing pool are attended (`select_rows`). Up to 2 048
  tokens of context every token attends to everything.
- KV cache: f32, in RAM (`attention.rs` `State.keys/values`), 4 KiB per
  token per layer (512 floats K + 512 V).
- GPU decode attention (`nova_cuda_attention`): for each layer and token
  the selected rows (≤ 2 051) are packed on the CPU and **uploaded** with the
  query (`cudaMemcpyAsync(scratch, packed, 2*rows*512*4)`), then scores and
  weighted values run on the GPU.

## 2. What grows with context (computed from the code, not measured)

| part | cost per decoded token | grows with context? |
|------|------------------------|---------------------|
| indexer scoring | 10 layers × (tokens/4 pools) × 8 heads × 128 dot | yes, linear (CPU, parallel over pools) |
| top-k selection | `select_nth_unstable` over tokens/4 | yes, linear |
| K/V gather + upload | 10 × ≤2 051 rows × 4 KiB = **≤ 84 MB H2D per token** | up to 2K context, then constant |
| attention math | ≤2 051 rows | constant above 2K |
| DeltaNet | constant | no |

At 8 GB VRAM the full f32 KV cache cannot live on the GPU: 128K × 4 KiB ×
10 layers = 5 GiB (2.5 GiB even at f16, which would also be a precision
change). So a resident GPU KV cache is not an option without changing
precision.

## 3. Ideas evaluated

| idea | verdict |
|------|---------|
| Flash-decoding / split-KV for GPU attention | the GPU kernel attends ≤2 051 rows over 16 heads (one block per head for the value pass). Splitting the value pass over row chunks would raise SM occupancy (16 blocks on 24 SMs), but the kernel time at 2K rows is small next to the 84 MB upload. **DEFERRED** until NOVA_PASS_PROFILE shows attention time. |
| **Pool-granular GPU row cache** (keep the pools selected last step on the GPU, upload only pools that newly entered the top-512) | the indexer selection changes slowly between neighbouring tokens, so most of the 84 MB is the same rows as the step before. VRAM: 10 × 2 051 × 4 KiB ≈ 84 MB — affordable. Exact (same rows, same f32 values, same order). **DEFERRED — design only**: needs a new CUDA gather path; must be validated on the GPU against the current path (bit-identical logits) before it can be enabled. Best candidate for the next round. |
| Parallel / SIMD indexer scoring | already parallel over pools (`rank`, `PARALLEL_ROWS`), packed queries (`NOVA_PACKED_QSA`). No change. |
| KV in pinned memory for faster upload | the packed buffer is copied into `host_input`-style staging? (gather is on the CPU into `packed`; whether that buffer is pinned decides PCIe speed). **To check in the profile**: if `AttentionUpload` dominates at 64K+, pinning the packed buffer is the cheap first step. |
| Sliding window, pruning, KV quantization, smaller context | **not allowed** (rules) — not done. |

## 4. What changed in code

Nothing in the attention path (no untested CUDA changes). Long-context
measurement is in `Nova-R15-Benchmark.cmd ctx` (4K / 16K / 64K / 128K,
r10.3 vs r15, `NOVA_PASS_PROFILE=1` gives per-phase times incl.
`AttentionRank`).

## 5. Needs real testing

Per-phase profile at 16K / 64K / 128K: indexer rank ms, attention ms
(upload + kernel), experts ms. That decides between the row cache (upload
bound) and indexer work (CPU bound).
