# Round 15 — decode, speculation, first visible word, controller

Engine `r15`, bridge `chat\nova_chat.py`. No model runs today: every engine
item is COMPILED at most, GPU UNTESTED.

## 15 — decode (audit of what exists, what changed)

Measured decode from the request log (r10.3, real use): 21.9 tok/s median
at 0–4K context, 17.4 at 16–32K, 15.9 at 32–64K (`bench\r15\r15_diag.py`).

Already in the engine (audited, unchanged):

| feature | where | note |
|---------|-------|------|
| Q8 GEMV, one warp per row, fused gate+up for experts | native/nova_cuda.cu `q8_gemv`, `expert_gate_up`, `expert_down` | memory-bound by design; gate and up already read in one pass |
| CUDA graphs for decode calls | nova_cuda.cu (`graphs`, keyed by all arguments) | replay instead of launches |
| Lane kernels (several tokens per weight read) for speculation verify | `expert_gate_up_lanes`, `q8_gemm_lanes` | used by DFlash / lookup verify |
| CPU Q8 path: AVX2 + FMA + F16C with runtime detection | src/q8.rs | **no AVX-512 assumed** (the i7-12700KF has none); scalar fallback kept |
| Hot experts on GPU, RAM cache, SSD reads, prefetch | experts.rs, cuda.rs | see ROUND13 |
| Fused mixer kernels (norm/activate/combine), DeltaNet conv/l2/recur kernels | nova_cuda.cu | `NOVA_NO_FUSED_MIXER=1` disables |

Changed in this round:

| # | Change | Status |
|---|--------|--------|
| 15.0 | `NOVA_PIN_ATTENTION=1` (experimental, **off by default**): page-lock the packed K/V rows uploaded for decode attention (up to 8.4 MB per attention layer per token at > 2K context, see ROUND14). Same bytes and kernel; only the copy path changes. Log line at start: "cuda attention: packed rows page-locked". | IMPLEMENTED · COMPILED · GPU UNTESTED · EXPERIMENTAL |

DEFERRED, with reasons:

- **int8 activations + AVX-VNNI (Alder Lake has 256-bit VNNI)** for the CPU
  expert path: would quantize activations → different numerics; not
  allowed without proof of equal quality. Not done.
- **Wider Q8 loads in `q8_gemv`** (lane reads 1 byte; a warp reads a 32-byte
  block per step): already one coalesced transaction per block; gain
  unclear without Nsight numbers. Not changed blind.
- **Pool-granular GPU row cache for attention** (ROUND14): best decode
  candidate at long context; needs GPU validation.

## 15.1 — speculative decoding (DFlash 2)

Audited, unchanged: `NOVA_SPEC_MODE=off|lookup|dflash|auto`, DFlash 2 model
`G:\ai\Models\Qwen4-35B-A3B-Dflash2`, adaptive length, batch verify. It is
**not** the default (`Start-Nova.cmd` default stays `off`; r15 launcher
default `r15-off`). Earlier rounds' benchmarks did not show a consistent win
over plain decoding on this machine, so the default stays off until
`Nova-R15-Benchmark.cmd engines` shows `r15-dflash` / `r15-auto` faster in
effective tok/s *and* identical greedy output. Launcher modes `r15-dflash`
and `r15-auto` exist for that A/B.

## 15.2 — first visible word

| # | Change | Files | Status |
|---|--------|-------|--------|
| 15.2.1 | **Response modes FAST / BALANCED / DEEP**: `fast` = no hidden reasoning unless the client asks for it, `balanced` = the bridge default (NOVA_API_THINKING), `deep` = reasoning on unless the client turns it off. The client's explicit `enable_thinking` / `reasoning_effort` always wins. Same model, sampling and context. Kept across restarts in `chat\states\meta\response-mode.json`; `GET/POST /nova/mode` (`{"mode":"fast"}`), per request `nova_mode` or header `X-Nova-Mode`. Thinking is **not** disabled globally. | chat/nova_chat.py (`apply_mode`, `load_mode`, `save_mode`) | IMPLEMENTED · UNIT TESTED (fake engine) |
| 15.2.2 | **Stage telemetry** per request: `reasoning_end_ms` (+ `_after_first_ms`, `reasoning_tokens`) when `</think>` is generated, `tool_call_start_ms` (+ tokens before it), `response_mode`, `thinking`; together with the existing `first_token_ms`, `first_visible_token_ms`, `first_sse_content_ms`. The monitor already shows "thinking / writing a tool call / writing the answer" without showing the reasoning text. | chat/nova_chat.py (`ChatMetrics.stage`) | IMPLEMENTED · UNIT TESTED (fields present with fake engine) |

From the log: the first visible word comes a median **12.3 s** after the
first token (p95 207 s, max 386 s, n = 36): hidden reasoning, not prefill,
is the largest part of "time to first word" in agent use. FAST mode is the
user's switch for that; DEEP is unchanged behaviour with reasoning forced on.

## 15.3 — performance controller / restore after model swaps

| # | Change | Status |
|---|--------|--------|
| 15.3.1 | **Engine profile** written at every engine start to `chat\states\meta\engine-profile.json`: engine path + version, model path, context, every `NOVA_*` switch, spec mode, DFlash, checkpoints, snapshot points, response mode. On the next start (after a Wan / Qwen Image swap or a restart) the bridge logs exactly what differs ("engine profile changed since the last start: …"). | IMPLEMENTED · UNIT TESTED |
| 15.3.2 | Conversation state after a swap: unchanged mechanism (snapshot of the open chat on release, restore + warm-up on `/nova/prepare`); with r15 the snapshot also carries its points. | existed · GPU UNTESTED with r15 |

No change to the media controller, Wan or Qwen Image code.

## Disable / roll back

`NOVA_PIN_ATTENTION` unset (default). Mode: `POST /nova/mode {"mode":"balanced"}`
or delete `chat\states\meta\response-mode.json`. Whole round: `Start-Nova.cmd off`
(r10.3 engine) — the bridge stays compatible with it.
