# Nova r10.5: prompt prefill fallback when VRAM runs low

Date: 2026-12-18. I only built and ran unit tests on this; the model itself hasn't been run yet. Mark runs that test himself (see the end of this note).

## What went wrong (16:23:12, chat\nova_chat.log)

Hermes sent a prompt of about 28k tokens with 35 tools. The desktop was using most of the VRAM, so when the GPU prompt tile reached
block 36 (a DeltaNet block), it needed to upload that block's 25.5 MiB weight for the first time. The driver
had 1039 MiB free and the engine keeps 1024 MiB in reserve, so `nova_cuda_allocate` refused the upload.
`ensure()` returned false, and `gpu_inputs` turned that into "the GPU prompt path became unavailable
mid-tile". The request failed and the state was reset.

There was a second bug: **every later request failed too**, including the 1.4k-token title prompts. After a refusal
the backend pauses new allocations (`accepting_weights = false`). Only `check_room` turns them back on,
and it never runs while a prompt is open (`prefill_open`). Only the first decode step closes a prompt
(`end_prefill`), and a failed request never gets to a decode step. So the engine stayed stuck until it was restarted.

## What r10.5 does

1. **A failed request now cleans up after itself.** `Forward::reset()` calls the new `abort_prefill()`: the prompt is closed,
   its scratch goes back to the driver, and allocations are allowed again (the driver-side reserve check still guards each one).
   `begin_prefill()` also checks for room again before each prompt.
2. **Preflight.** Before each GPU prompt tile, every fixed matrix the tile needs, in all 40 blocks, is made resident
   (`Reader::preflight_prefill_gpu`). A refusal is therefore caught before the tile changes any state.
3. **Rescue inside the call.** If a fixed weight is refused during a prompt, `Backend::rescue_allocation`
   frees spare buffers and the coldest routed experts, and the prompt scratch if it is not in use. It then retries the
   allocation once. The kernels, tile and math are the same. There are at most 8 rescues per prompt.
4. **Tile ladder with rewind** (`Forward::ladder_prompt`, `prefill::TileLadder`). Before a tile starts, its starting point is
   saved: a reset if the sequence is empty, otherwise an in-memory `checkpoint()` (KV marks plus DeltaNet states, about 64 MiB).
   If the tile runs out of VRAM part-way through (`ErrorKind::OutOfMemory`), it is rewound to that point and retried, one rung at a time:
   1. **Relieve**: free routed experts and the prompt scratch, then run the same tile again. The math is identical.
   2. **Smaller**: halve the tile, down to `NOVA_PREFILL_MIN_TILE` (default 256).
   3. **Floor**: run the minimum tile with the reserve lowered to `NOVA_PREFILL_RESERVE_FLOOR_MIB` (default 512) for that tile only.
      The math is identical.
   4. **CPU**: finish the prompt on the existing CPU prompt path. This only happens when no DeltaNet state of the sequence lives on the
      GPU yet (an empty or CPU-backed sequence), because GPU DeltaNet state cannot move back to the CPU.
   5. **Fail**: the request fails cleanly, and the engine stays usable for the next request (see 1).
   When a preflight refusal happens, the tile is not halved, because tile size does not change the weights.
   The smaller tile size stays in place for the rest of the prompt. It doubles back after the next prompt that has no VRAM trouble.
5. **GPU stays on after scratch OOM.** Before r10.5, a scratch allocation failure inside a tile call (`NO_CAPACITY`) set
   `reader.cuda = None`, so the engine ran on the CPU at about 0.5 tok/s until it was restarted. With the fallback on, an
   `OutOfMemory` error from a prompt tile call leaves CUDA in place, and the ladder takes over. Any other CUDA error still turns
   the GPU off, as before.
6. Every rung writes one `prefill fallback:` or `cuda vram: prompt fallback:` line to the engine stderr, which ends up in chat\nova_chat.log.

## Are the tokens identical?

- Relieve, rescue and floor run the same kernels on the same tile, so the math is identical.
- Smaller tiles: the GPU tile GEMMs compute each token's output row on its own. Once a tile is at least 96 tokens
  (64 for the Q8 tensor-core path), the same kernel class is used whatever the tile size. That is why the minimum is 256.
  Normal prompts already end in a tile of arbitrary length (28k = 6 x 4096 + rest).
  The GPU test `prompt_tile_rows_do_not_depend_on_tile_size` checks this bit for bit for tiles of 256, 128, 64, 32 and 8 tokens
  (on the small fixture, `tiled_gemm` path).
  Not proven on the real model's BF16 `tiled_gemm_big` and tensor-core paths; the end-to-end token comparison below covers it.
  One known exception: if the tensor-core path cannot allocate its own digits buffer, it silently uses the tiled kernel,
  whose rounding may differ. That was already true before r10.5.
- CPU rung: different kernels (CPU Q8 dot products instead of GPU GEMMs), so **rounding can differ and the answer may differ
  slightly**. It is used only as a last resort, and only for a fresh sequence. Decode then keeps those DeltaNet blocks on the CPU,
  which is slower.
- A rewind via a checkpoint also clears the DFlash 2 drafter's context rows (as a turn-boundary restore does). That only affects draft
  quality, not the output.

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `NOVA_PREFILL_FALLBACK` | on | `0` gives the old behaviour (no ladder, no rescue, CUDA dropped on tile OOM). The cleanup in step 1 stays on. |
| `NOVA_PREFILL_MIN_TILE` | 256 | Smallest tile the ladder halves to. |
| `NOVA_PREFILL_RESERVE_FLOOR_MIB` | 512 | Reserve used by the Floor rung (never above the normal 1024 MiB). |
| `NOVA_PREFILL_CPU_FALLBACK` | on | `0` skips the CPU rung (the request fails instead). |
| `NOVA_PREFILL_CHECKPOINT_MIN` | 256 | Smaller tiles are not checkpointed (so they cannot be rewound) unless less than 1.5 GiB is free above the reserve. |
| `NOVA_TEST_TILE_OOM_ABOVE` | unset | **Test hook**: every GPU tile of more than N tokens reports "out of VRAM" at block `NOVA_TEST_TILE_OOM_BLOCK` (default 36). |
| `NOVA_TEST_WEIGHT_REFUSALS` | unset | **Test hook**: the first N fixed-weight uploads during prompts are refused. |

New per-request metric fields (request_metrics.jsonl, on the `done` line): `prefill_vram_mode=normal|degraded|cpu`,
`prefill_vram_retries`, `prefill_vram_halvings`, `prefill_vram_floor_tiles`, `prefill_cpu_fallbacks`,
`prefill_vram_failures`, `prefill_preflight_misses`, `prefill_weight_rescues`, `prefill_weight_rescued`, `prefill_tile_cap`.

## Files

- `src/qwen4/forward.rs`: `advance_prompt` now runs the ladder (`ladder_prompt`, `cpu_prompt_ok`, `TileMark`, `PrefillFallback`, `rung_text`), and `reset()` calls `abort_prefill`.
- `src/qwen4/forward/prefill.rs`: `Rung`, `Attempt`, `TileLadder` plus unit tests.
- `src/qwen4/forward/prefill/grouped.rs`: OOM-kind errors (`vram_unavailable`), `force_cpu`, the `NOVA_TEST_TILE_OOM_*` hook, and a halved-tile unit test.
- `src/qwen4/forward/reader.rs`: tile calls keep CUDA on OOM, plus `abort_prefill`, `preflight_prefill_gpu`, `prefill_relieve`, `prefill_floor` and `vram_above_reserve`.
- `src/qwen4/forward/cuda.rs`: rescue, floor, scratch release, `abort_prefill`, re-arm in `begin_prefill`, stage tracking, new CudaStats fields, the `NOVA_TEST_WEIGHT_REFUSALS` hook and 2 GPU tests.
- `native/nova_cuda.cu`: `nova_cuda_set_reserve`.
- `src/qwen4.rs`: re-exports `PrefillFallback`. `examples/nova_serve.rs`: version r10.5 and the metric fields.
- `bench/build_r10_5.cmd` and `bench/test_r10_5.cmd`, which are new.
- `tools/nova-start.ps1` and `Start-Nova.cmd`: new modes `r105-off`, `r105-dflash` and `r105-auto` pointing to engine-r10-5. The old copies are `tools/nova-start.pre-r105.ps1` and `Start-Nova.pre-r105.cmd`.
  The default modes (off/dflash/auto) still use engine-r10-3.

Backup of the source and the r10-4 exes from before the change: `G:\ai\Nova\backup-engine-pre-vram-fallback-2026-12-18`.
New binary: `G:\ai\Nova\target\engine-r10-5\release\examples\nova_serve.exe`. engine-r10-4 is untouched.

## Test results

- `bench\build_r10_5.cmd`: the release build compiles (exit 0, only the 8 warnings that were already there). Output is `target\engine-r10-5` (version r10.5), log in
  `target\engine-r10-5-build.log`.
- `bench\test_r10_5.cmd` (needs no weights): lib **53 passed, 0 failed, 15 ignored**; nova_serve **1 passed**. Log in
  `target\engine-r10-5-tests.log`. New tests that ran and passed:
  `ladder_relieves_then_halves_to_the_minimum_then_floor_then_cpu`, `ladder_without_cpu_fails_and_preflight_never_shrinks`,
  `disabled_ladder_keeps_the_batch` and `halved_tiles_give_the_same_expert_rows` (CPU grouped experts give the same bits for 1, 2 and 4 tiles).
- The 2 new **GPU** tests (`vram_fallback_rescue_floor_and_abort_reopen_allocations`,
  `prompt_tile_rows_do_not_depend_on_tile_size`) compile but have **not run yet**. While I was working, nova_serve was running
  (PID 22016, only 956 MiB VRAM free), and these tests allocate VRAM on the same card. Run them with Nova stopped, in a "x64 Native Tools" shell or after `bench\build_r10_5.cmd`'s vcvars/CUDA_PATH lines:
  `set CARGO_TARGET_DIR=G:\AI\Nova\target\engine-r10-5-tests` and then
  `cargo test --release --features cuda --offline --lib vram_fallback_rescue -- --ignored` and
  `cargo test --release --features cuda --offline --lib prompt_tile_rows -- --ignored`.
- No run with model weights (that one is Mark's test, below).

## How Mark can test it (in this order)

All commands are run from `G:\ai\Nova`, with chat\NOVA_OFF out of the way, as for earlier rounds.

1. **Normal run, no pressure.** Run `Start-Nova.cmd r105-off` and use Hermes as usual. The `done` lines should show
   `prefill_vram_mode=normal`, and speed should match r10.4.
2. **Simulated mid-tile refusal (deterministic, no VRAM hog needed).** Stop Nova, then in PowerShell:
   `$env:NOVA_TEST_TILE_OOM_ABOVE='1000'; .\Start-Nova.cmd r105-off`.
   Send the long Hermes prompt again. The log should show `prefill fallback: tile at position 0 ran out of VRAM ...` with
   the next rungs (same tile, then 2048, then 1024, then 512 tokens), and the answer should arrive.
   For token identity: ask the same question with `temperature 0` once with the hook and once without (restart in between, and
   `Remove-Item Env:NOVA_TEST_TILE_OOM_ABOVE`). The answers should be identical.
3. **Last rungs.** `$env:NOVA_TEST_TILE_OOM_ABOVE='1'` makes every tile fail: expect floor, then CPU on a fresh chat
   (`prefill_vram_mode=cpu`, a slower answer), or a clean `err` on a continuing chat, and the **next** request must work.
4. **Weight refusals.** `$env:NOVA_TEST_WEIGHT_REFUSALS='3'` on a freshly started engine. Expect `test hook: refused ...`
   then `prompt fallback: ... fits` or a Relieve retry, and a normal answer.
5. **Real low VRAM.** Start Nova (`r105-off`), then fill VRAM with something else (for example run an image job in Nova
   multimodal or another GPU app) until `nvidia-smi` shows about 1 GB free. Then send the 28k Hermes prompt. Expect `cuda vram:
   prompt fallback` and `prefill fallback` lines instead of "became unavailable mid-tile", and an answer.
   Before r10.5, every request failed from that point on.

To turn it all off: `$env:NOVA_PREFILL_FALLBACK='0'`. To go back to r10.4: `.\Start-Nova.cmd r104-off`.
