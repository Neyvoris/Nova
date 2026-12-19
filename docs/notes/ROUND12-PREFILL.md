# Round 12 — prefill

Engine `r15`. Real numbers below are from `chat\logs\request_metrics.jsonl`
(Round 10.3 engine, sessions up to 2026-12-19, 198 requests), produced by
`bench\r15\r15_diag.py`. No new measurements were taken (no model runs).

## 1. What the log shows

Prefill by number of **new** tokens (median):

| new tokens | n | median ms | median tok/s | path |
|-----------:|--:|----------:|-------------:|------|
| 9–64 | 24 | 1 903 | 21 | incremental 23, grouped 1 |
| 65–256 | 34 | 6 078 | 26 | incremental 27, grouped 7 |
| 257–1024 | 84 | 8 704 | 60 | grouped |
| 1025–4096 | 40 | 12 393 | 103 | grouped |
| 4097+ | 16 | 74 455 | 243 | grouped |

Linear fit on the same records:

- incremental (small-batch) path: ≈ **1.5 s + 33 ms per token**
- grouped (tile) path, ≤2048 tokens: ≈ **11 s + 3 ms per token**

So the grouped path has a large fixed cost per prompt (every routed expert
of every layer is swept once: weights stream from RAM/SSD regardless of the
tile length), and the cross-over between the two paths is ~250–320 new
tokens. The 258 tok/s of the incident is the grouped path at 21K tokens;
the "500–800 tok/s" goal is only reachable for long prompts by lowering the
per-tile expert sweep, which on 8 GB VRAM is bounded by RAM→GPU transfer
of Q8 expert weights (not measured separately yet; NOVA_PASS_PROFILE output
of the benchmark will show it).

## 2. What changed

| # | Change | Files | Status |
|---|--------|-------|--------|
| 12.1 | **Per-piece short path** (`NOVA_PREFILL_PIECEWISE`, default on): a prompt is now prefilled in pieces (cut at the prompt-end checkpoint of Round 11). Each piece chooses the path by its own length: a piece up to the incremental limit goes through the small-batch path even when the whole prompt is longer. Typical case: 2 000-token system turn already cached, a 40-token user turn → incremental, not a tile. | examples/nova_serve.rs (`piecewise_prefill`, prefill loop) | IMPLEMENTED · COMPILED · GPU UNTESTED |
| 12.2 | **Prefill path telemetry** (`PrefillPaths`): done line adds `prefill_pieces`, `prefill_small_tokens/ms`, `prefill_tile_tokens/ms`, `prefill_media_tokens/ms`, `prefill_mode=incremental/grouped/mixed`; bridge keeps every `prefill_*` and `prompt_ckpt*` field in the request record. | nova_serve.rs, chat/nova_chat.py | IMPLEMENTED · COMPILED |
| 12.3 | **Adaptive cross-over** (`NOVA_INCREMENTAL_PREFILL=auto`, from r10.4, now the default in the r15 launcher modes): the threshold = EMA(tile ms) / EMA(small ms per token), clamped 32–1024; starts at 8000/33 ≈ 242 tokens, which matches the fit above. | nova_serve.rs (`Reuse::incremental_limit/observe_prefill`) | existed (r10.4) · now used by r15 modes · GPU UNTESTED in r15 |
| 12.4 | **Request-size buckets** in diagnostics: 1–8, 9–64, 65–256, 257–1024, 1025–4096, 4097+ new tokens with path counts (`bench\r15\r15_diag.py`, `Nova-R15-Diagnostics.cmd`). | bench/r15/r15_diag.py | IMPLEMENTED · run on the real log (read-only) |

Strategy per bucket (what the engine now does):

| new tokens | path |
|-----------:|------|
| 1–8 | incremental (advance_small); a ≤16-token tail after the prompt checkpoint is always incremental |
| 9–64 | incremental |
| 65–256 | incremental below the measured cross-over (~240), else tile |
| 257–1024 | tile (one sweep) |
| 1025–4096 | tiles |
| 4097+ | tiles; the prompt-end checkpoint makes a re-sent reply cost only that reply |

## 3. Disable

`NOVA_PREFILL_PIECEWISE=0` (whole prompt one path, as r10.3),
`NOVA_INCREMENTAL_PREFILL=256` (fixed threshold as in r10.3 launchers) or `0`
(never incremental).

## 4. DEFERRED (not done, reasons)

- **Lower the fixed tile cost** (expert sweep for short tiles: skip experts
  no token of the tile routes to). Needs the router outputs of all tokens of
  the tile before the expert phase, which the grouped prefill already has per
  layer — but changing which experts are swept touches the CUDA tile path and
  can only be validated on the GPU. Deferred to after tomorrow's numbers:
  if `prefill_tile_ms` for 257–1024 tokens stays ~8–9 s, this is the next
  step (expected gain is in the fixed 11 s, not a promise).
- **Overlap of SSD/RAM expert reads with tile compute** for long prompts:
  NOVA_PREFILL_PREFETCH exists; its effect at 16K–128K is part of the
  `ctx` benchmark part.

## 5. Needs real testing

`Nova-R15-Benchmark.cmd engines` (r15-off vs r15-off-nopiece vs r103-off):
compare `prefill_ms` of turns with 9–256 new tokens on top of a long cached
prefix; check greedy outputs identical (`--diag`).
