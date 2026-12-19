# Round 11 — exact context cache (Hermes)

Build: `target\engine-r15` (engine version `r15`), bridge `chat\nova_chat.py`.
Stable fallback: `target\engine-r10-3` (untouched) + backup
`backup-engine-r10-3-stable-2026-12-19\`. Nothing here ran on the real model
yet (rule of 2026-12-19: no model runs). Statuses: IMPLEMENTED / COMPILED /
UNIT TESTED / GPU UNTESTED / BENCHMARKED / EXPERIMENTAL / DEFERRED.

## 1. The incident of 2026-12-19 (from the logs, not a guess)

Request at 12:45 (chat\logs\request_metrics.jsonl, nova_chat.log):
prompt 41 706 tokens, cached 20 532, re-read 21 174 tokens in 82 042 ms
(258 tok/s), first token 82.6 s, first visible word 114.2 s.

What happened, step by step:

1. 12:44:47 the agent chat was 40 546 prompt + 245 reply tokens. A 419-token
   side request arrived (Nova vision QA: other system prompt, one image of
   312 tokens). The bridge saved the agent chat as a snapshot of
   **40 792 tokens** and served the side request.
2. Hermes then sent the agent chat back. Its last assistant turn was rendered
   as `<think></think>Правки на месте...`, while the engine had sampled
   `<think>Bullet points...</think>Правки на месте...`. The bridge's exact-reply
   map (`raw_turns`) missed this turn (the client's copy of the turn was not
   the same message the bridge had stored), so the rendered prompt differed
   from the snapshot at the start of that reply.
3. A Round 10.3 snapshot holds only the **full** state (KV + DeltaNet + conv
   + positions at token 40 792). A recurrent state cannot be cut back, so the
   40 792-token snapshot was unusable even though 40 546 tokens matched. The
   only usable prefix was the 20 532-token system snapshot → 21 174 tokens
   re-read.

The 419–437-token requests in the log are these side requests (title
generator "You name chat sessions", "security reviewer for an AI coding
agent", context-checkpoint summariser, Nova vision QA). They are correctly
served on their own; the damage was only that leaving the main chat lost
every point inside it except its end.

## 2. What changed

| # | Change | Files | Status |
|---|--------|-------|--------|
| 11.1 | **Prompt-end checkpoint**: while a new prompt is prefilled, the engine takes an in-memory checkpoint at the last turn boundary inside it (the end of the last user / tool turn, i.e. right before the new assistant turn). A reply that comes back in another form then costs only the reply, not the whole history since the previous checkpoint. | examples/nova_serve.rs (`prompt_boundary`, prefill loop split) | IMPLEMENTED · COMPILED · UNIT TESTED (boundary finder) · GPU UNTESTED |
| 11.2 | **Multi-point snapshots**: `save` writes the snapshot as before (NOVAKEYS…) and then a `NOVAPTS1` section with up to `NOVA_SNAPSHOT_POINTS` (default 4: the earliest + the newest) checkpoint records (position, n-gram, RoPE cursor, attention marks per layer, DeltaNet/conv light copies, PLE state). `load <path> <pos>` loads the snapshot and rewinds **exactly** to a stored point. | forward.rs (`Checkpoint::write_to/read_from`, `NOVACKP1`), attention.rs (`Mark::write/read`, `State::fits`), nova_serve.rs (save/load) | IMPLEMENTED · COMPILED · UNIT TESTED (round-trip, damage rejection) · GPU UNTESTED |
| 11.3 | **Point validation**: a record is used only if every attention mark fits inside the loaded cache, layer kinds and counts match, and the record parses completely; otherwise the point is ignored (the whole snapshot is still usable). Old snapshot files (no points section) load as before. | forward.rs `read_checkpoint`, nova_serve.rs `load_snapshot` | IMPLEMENTED · UNIT TESTED |
| 11.4 | **Bridge point selection**: each snapshot record (`chat\states\*.json`) lists its points with the exact text/token prefix they stand for (`points: [{pos, chars, n}]`, only points that map exactly onto the bridge's own checkpoints). `_plan` takes the longest candidate among whole snapshots and stored points whose text is an exact prefix of the new prompt, and sends `load <file> <pos>`. A failed point is dropped from the record; the request falls back to the next candidate. Log: `reuse=snapshot_point`, "(point X of N saved tokens)". | chat/nova_chat.py (`_snapshot_points`, `_snapshot_candidates`, `_plan`, `can_load_points`) | IMPLEMENTED · UNIT TESTED (fake engine) |
| 11.5 | **Miss diagnostics**: when a snapshot is not usable the bridge logs where the prompt diverges (`_explain_snapshot_miss`); when an assistant turn whose visible text equals a sampled reply does not match it, it logs why once (tool-call names/arguments differ, client fields such as `reasoning_content`) (`_explain_turn_miss`). Render stats `assistant_turns / assistant_raw_hits / client_reasoning_turns` go into the request record. The prompt is never changed to get a hit. | chat/nova_chat.py | IMPLEMENTED · UNIT TESTED |
| 11.6 | Engine `ready` line: `snap_points=N prompt_ckpt=0/1`; `done` line: `prompt_ckpt_at=<pos>`; `save` answers `points=`; `done load ... points=`. | nova_serve.rs | IMPLEMENTED · COMPILED |

Already present before this round and kept: per-conversation snapshots
(`chat\states`, keyed by the conversation's text), background priority lock
(a background request never takes the engine from an interactive one and
is pre-empted), atomic snapshot writes, bounded snapshot count with
eviction, r10.4 in-memory checkpoints (earliest + newest, NOVA_CHECKPOINTS).

## 3. Safety rules (how they are kept)

- **Never reuse state for mismatched tokens**: a point is used only when its
  text *and* token ids are an exact prefix (bridge), and the engine then
  compares the history ids with the prompt (`rewind_exact`) before decoding.
- **Recurrent state is never truncated**: points are full DeltaNet + conv
  copies taken at that position; attention caches are only truncated to the
  mark lengths (append-only, so truncation is exact).
- **Dialogs never mix**: points live inside their own conversation's
  snapshot file; a load replaces the whole state.
- **Nearest valid checkpoint**: candidates are ordered by length; a failed
  load drops just that point and the next one is tried.

## 4. Disable / roll back

| Switch | Effect |
|--------|--------|
| `NOVA_PROMPT_CHECKPOINT=0` | no prompt-end checkpoint |
| `NOVA_PROMPT_CHECKPOINT_MIN=<n>` | only for boundaries at position ≥ n (default 256) |
| `NOVA_SNAPSHOT_POINTS=0` | snapshots without points (bridge then uses whole snapshots only) |
| `NOVA_CHECKPOINTS=0` | all in-memory checkpoints off (also turns 11.1 off) |
| `Start-Nova.cmd off` | back to the Round 10.3 engine; the new bridge works with it (it sees `snap_points` missing and never sends a position) |
| bridge rollback | `backup-engine-r10-3-stable-2026-12-19\current-pre-r11\chat\nova_chat.py` |

Cost: one checkpoint per prompt (~64 MiB RAM for the DeltaNet copies, a
memcpy, no GPU work); a snapshot grows by up to 4 × ~64 MiB.

## 5. Tests (model-free)

- `bench\test_r15_cpu.cmd`: 56 lib tests + 3 nova_serve tests pass
  (checkpoint record round trip, damaged record rejection, mark fits, prompt
  boundary, load arguments).
- `bench\latency\r15_cache_test.py` (fake engine `fake_engine_r15.py` +
  real bridge on port 18796): ALL PASS — exact prefix extend, prompt
  checkpoint, side request saves points, **incident replay** (re-rendered
  last reply → `snapshot_point`, 62 new tokens instead of the history),
  changed system prompt / changed tools re-read the system turn, A/B/A
  switching, background isolation, corrupt point rejected → fallback,
  r10.3 engine without points, response mode, engine profile, no traceback.
- `bench\latency\latency_test.py` (36 checks) and
  `bench\r10fix\bridge_test.py`: ALL PASS (no regression).

## 6. Needs real testing (tomorrow)

- `Nova-R15-Quick-Test.cmd` → scenario `resend` (incident replay): expect
  `reuse=snapshot_point` and prefill of only the last reply + new turn.
- Same greedy output r15 vs r10.3 (`serve_bench --diag`).
- Snapshot size and load time with points (log: `done load ... ms=`).
- Not covered: whether Hermes's real re-rendering always lands after the
  prompt-end checkpoint (it should: the checkpoint is at the end of the
  last user/tool turn; anything before it that changes is still a miss and
  is now named in the log).
