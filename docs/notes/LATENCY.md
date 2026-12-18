# Latency round (2026-12-18): first visible word

Goal: "Hello" through Hermes should show its first word in a second or two
instead of 20-40 s, without changing Q8, the 131072 context or decode speed.
Nothing here was run on the real model; Mark runs the real tests with
`Nova-Latency-Benchmark.cmd`. All numbers below that are not from the old
logs come from the fake engine and only show that the logic works.

## Why "Hello" took 20-40 s (from chat\nova_chat.log and the Hermes code)

1. **Blocking warm-up.** After the engine loaded, the bridge read 3000 tokens
   of the last chat (`NOVA_CHAT_WARMUP=3000`) while holding the engine lock:
   one prompt tile that sweeps every expert, 12-16 s, uninterruptible. A
   greeting sent in that window waited for it. The engine already reads its
   hot experts into RAM in the background, so the warm-up was mostly
   redundant (and could push the hot set out).
2. **Hermes' background self-review** (`agent/background_review.py`, prompts
   start with "Review the conversation above") runs after a turn on the same
   model with the full conversation. It extended the engine's sequence, so the
   main chat's head was gone. The next real message then fell back to the
   saved system prompt (21204 tokens) and re-read everything after it: 80 s
   at 23:06:53 on 2026-12-17.
3. **Side requests** (title generation etc., ~376 tokens, other system
   prompt) reset the engine; the main chat came back only if it had been
   saved, otherwise a full re-read.
4. **An identical retry** (same prompt twice) forced a full reset in the
   engine (it cannot reuse the last prompt token).
5. **A request during loading failed** at once (`engine is loading`), so the
   client retried later or showed an error.
6. **Short prompts** (26-129 new tokens) cost 1-4.4 s, and 100-2000 tokens
   ~7-9 s (one tile, every expert swept). That is physics of the tile path;
   the short path (~33 ms/token) wins below ~210-270 tokens, so
   `NOVA_INCREMENTAL_PREFILL=256` was about right.

Not changed, recommendations only (Hermes config, Mark's call):
`nova-local` has `context_length: 65536` with compression at 50 % (~32K):
each compression rewrites the history and costs one full re-read. A larger
value (Nova runs 131072) means fewer rewrites.

## What changed

### Engine r10.4 (`target\engine-r10-4`, modes `r104-off`, `r104-dflash`, `r104-auto`)
Built, never started. Same decode path as Round 10.3.
* **In-memory checkpoints** (`NOVA_CHECKPOINTS`, default 4, up to 32;
  `NOVA_CHECKPOINT_MIN` 256 tokens): at every turn boundary the engine keeps
  the DeltaNet states (~64 MiB) and a mark into the attention caches. A request
  that leaves the sequence (background fork, retry, edited message, new chat
  with the same system prompt) goes back to the latest checkpoint it shares
  instead of starting over. Keeps the earliest (system prompt) and newest.
* **Commit after a stopped reply** (`NOVA_COMMIT_STOP`, default on): feeds
  `<|im_end|>\n` right after the reply, so the next request starts on a turn
  boundary that gets a checkpoint. Not after one-token requests.
* **Identical retry** rewinds to a checkpoint instead of resetting.
* **`NOVA_INCREMENTAL_PREFILL=auto`**: the short-prompt threshold follows
  the measured cost of a tile and of a short-path token (starts at ~242).
* Commands `checkpoint`, `ckpts`, `rewind <pos>`; lines `ckpts ...` and
  `load_phases model_open_ms= forward_init_ms= dflash_ms= total_ms=`;
  `prefill_start` and `done` carry `rewind= restore_ms= checkpoint_ms=`.
* Backup of the sources before the round: `backup-engine-pre-latency-2026-12-18`.

### Chat bridge (`chat\nova_chat.py`, works with r10.3 and r10.4)
Backup: `chat\nova_chat.pre-latency-2026-12-18.py`.
* **Priority lock**: interactive requests first, then background, then
  maintenance. A waiting interactive request cancels a running background or
  maintenance generation (at its next prompt chunk or token). Background =
  `X-Nova-Priority: background`, body `"nova_priority": "background"`, or the
  last user message containing `NOVA_BACKGROUND_PATTERNS` (default "Review
  the conversation above") near its start. A preempted streaming request ends
  without `[DONE]`; a non-streaming one gets 503.
* **Non-blocking prepare** replaces the warm-up (`NOVA_CHAT_WARMUP_MODE`):
  `auto` (default) restores the most recent interactive chat snapshot (not
  older than `NOVA_PREPARE_MAX_AGE_H`, 24) and runs a few-token probe that is
  rewound; `legacy` = the old 3000-token warm-up, now interruptible; `off`.
  It runs at maintenance priority, so a request goes first.
  `/health` keeps `status` and adds `phase` (loading, restoring, warming,
  ready, error), `inference_ready`, `busy`, `waiting`, `load_ms`.
  `POST /nova/prepare` runs it again (the media controller calls it after a
  restore; a second call after an automatic prepare is a no-op).
* **Waiting instead of failing**: a request that arrives while the engine
  loads waits up to `NOVA_WAIT_READY_S` (300 s); streams get keep-alives.
* **Checkpoint reuse**: the bridge maps the engine's checkpoints to text and
  picks, for each request: continue the sequence, go back to a checkpoint,
  load a disk snapshot (only if it reuses more than `NOVA_CKPT_MARGIN`, 16
  tokens; a load takes ~0.3-0.7 s), or read everything.
* **Main chat protection**: after a background request the engine goes back
  to the main chat's checkpoint and saves it once idle for
  `NOVA_FG_RETURN_DELAY` (20 s); `/nova/stop` and the idle saver save the main
  chat, never the background branch. Leaving a chat for another one that
  shares only its system prompt saves the old one first when at least
  `NOVA_SAVE_ABANDONED_MIN` (256) of its tokens would have to be re-read.
  Snapshots record `"origin"`.
* **Prompt fingerprints** in the log (system, tools, tool order hashes) show
  when Hermes changes its system prompt or tool list (each change = one full
  re-read). `NOVA_STABLE_TOOL_ORDER=1` sorts tools by name (off by default).

### Telemetry (request records, `/metrics`, Nova Monitor)
Every record (`chat\logs\request_metrics.jsonl`) now has, measured from the
moment the request arrived (before the lock):
`request_received_ms` (wall clock), `request_queue_wait_ms`, `wait_ready_ms`,
`worker_startup_ms`, `model_load_ms`, `cuda_initialization_ms`, `warmup_ms`,
`prepare_ms` (first request after a start), `snapshot_search_ms`,
`snapshot_save_ms`, `snapshot_restore_ms`, `engine_restore_ms` (checkpoint
rewind), `prompt_render_ms`, `tokenization_ms`, `prefix_match_ms`,
`prefill_ms`, `first_decode_ms`, `first_token_ms`, `first_visible_token_ms`
(first answer text, not reasoning or a held-back tool call),
`first_sse_content_ms` (written to the socket), `model_swap_ms` and
`background_restore_ms` (when a launcher sets `NOVA_RESTORE_STARTED`, unix
seconds), `total_request_ms`, plus `reuse`, `priority`, `cold`.
Nova Monitor has a "First-token latency" card (breakdown bars, reuse, engine
load phases, prepare, checkpoints, what the engine holds) and a link to the
media dashboard (127.0.0.1:18800). History table: Reuse and First word.

## Multimodal plan integration
* Media jobs: the controller releases Qwen4 (`POST /nova/stop`, which saves
  the main chat), runs the job, delivers it, then restores Qwen4 in the
  background and calls `POST /nova/prepare`; the bridge restores the main
  chat and probes while the first message waits at most for one snapshot load.
* If the controller sets `NOVA_RESTORE_STARTED=<unix seconds>` in the
  environment of the start command, the first request reports
  `model_swap_ms` and `background_restore_ms` (the launcher passes it through).
* A message that arrives during the restore waits for the engine instead of
  failing (bridge side), and goes before the prepare step.

## Tests (no model)
* `bench\latency\Run-Latency-Tests.cmd`: the real bridge against
  `fake_engine_r104.py` (port 18797, temp folder): lock order and
  preemption, background detection, checkpoint mapping, cold-start wait,
  telemetry fields, extend / checkpoint / snapshot reuse, preemption of a
  running background request, identical retry, idle return to the main chat,
  side request, restart with restore, interruptible legacy warm-up,
  `/nova/prepare`, an r10.3-style engine without checkpoints. 36 checks pass.
* `bench\r10fix\bridge_test.py` (Round 10 bridge tests): all pass.

## Manual benchmark (Mark)
`Nova-Latency-Benchmark.cmd` (see its header). Default mode `r104-auto`;
`--mode auto` runs the old engine with the new bridge for comparison.
Scenarios: cold, second, short, long, review, prefix, restore, swap, media.
It restarts Nova itself; afterwards Nova keeps running in the mode it used.

To make r10.4 the default after the benchmark: in `tools\nova-start.ps1`
point the `off`, `dflash`, `auto` modes at `engine-r10-4` with
`NOVA_INCREMENTAL_PREFILL = 'auto'` (or keep 256). To go back from the
bridge changes: copy `chat\nova_chat.pre-latency-2026-12-18.py` over
`chat\nova_chat.py`, or set `NOVA_CHAT_WARMUP_MODE=legacy`,
`NOVA_PREEMPT_BACKGROUND=0`, `NOVA_CHECKPOINTS=0` to switch parts off.
