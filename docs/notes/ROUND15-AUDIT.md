# Nova text engine — Round 11–15 audit (2026-12-19/20)

Model unchanged: Qwen4-35B-A3B **Q8**, all experts / top-k, context
131 072, Hermes tools on, long-term memory untouched. Hardware: RTX 4060
8 GB, i7-12700KF, 32 GB RAM, Windows 11.

Rule for this night: no model runs, no video, no heavy GPU tests. Everything
below is source analysis, code, compilation and model-free tests. **No
performance number here is a new measurement**; the numbers quoted are from
the existing logs of the Round 10.3 engine.

## Builds and backups

| what | where |
|------|-------|
| stable Round 10.3 engine (untouched) | `target\engine-r10-3` — `Start-Nova.cmd off / dflash / auto` |
| backup of it, no weights (12 MB) | `backup-engine-r10-3-stable-2026-12-19\` (`bin-r10-3`, `sources-r10-3`, `current-pre-r11` = sources + bridge + launchers before this round, README.txt) |
| new engine | `target\engine-r15` (version `r15`), built 2026-12-20 00:15 by `bench\build_r15.cmd` |
| launcher backup | `tools\nova-start.pre-r15.ps1` |

## Status of every item

| Round | item | status |
|-------|------|--------|
| 11 | prompt-end checkpoint (`NOVA_PROMPT_CHECKPOINT`) | IMPLEMENTED · COMPILED · UNIT TESTED · GPU UNTESTED |
| 11 | multi-point snapshots (`NOVA_SNAPSHOT_POINTS`, `load <file> <pos>`) | IMPLEMENTED · COMPILED · UNIT TESTED · GPU UNTESTED |
| 11 | checkpoint record validation (marks fit, layer kinds, damage) | IMPLEMENTED · UNIT TESTED |
| 11 | bridge: point selection, fallback, miss diagnostics | IMPLEMENTED · UNIT TESTED (fake engine) |
| 12 | per-piece short path (`NOVA_PREFILL_PIECEWISE`) | IMPLEMENTED · COMPILED · GPU UNTESTED |
| 12 | prefill path telemetry, bucket diagnostics | IMPLEMENTED · COMPILED |
| 12 | lower fixed tile cost (skip unrouted experts) | DEFERRED |
| 13 | VRAM refusal analysis | done (log analysis) |
| 13 | refusal counter + log rate limit, `vram_refusals`, `ssd_kib_per_token` | IMPLEMENTED · COMPILED · GPU UNTESTED |
| 13 | reserve following other apps' VRAM | DEFERRED |
| 14 | long-context audit (indexer, 84 MB/token K/V upload) | done (source analysis) |
| 14 | pool-granular GPU row cache | DEFERRED (design) |
| 15 | `NOVA_PIN_ATTENTION` page-locked K/V upload | IMPLEMENTED · COMPILED · GPU UNTESTED · EXPERIMENTAL (off) |
| 15 | int8/VNNI CPU path | DEFERRED (changes numerics) |
| 15.1 | DFlash 2 as default | not changed (stays off until proven) |
| 15.2 | FAST / BALANCED / DEEP response modes | IMPLEMENTED · UNIT TESTED |
| 15.2 | reasoning / tool-call stage telemetry | IMPLEMENTED · UNIT TESTED |
| 15.3 | engine profile file + change log on restart | IMPLEMENTED · UNIT TESTED |

Nothing is BENCHMARKED yet.

## Tests run tonight (all model-free)

| test | result |
|------|--------|
| `bench\build_r15.cmd` (release, cuda) | OK, engine-r15 built |
| `bench\test_r15_cpu.cmd` | 56 lib tests + 3 nova_serve tests pass (3 ignored need the model) |
| `bench\latency\r15_cache_test.py` (fake engine + real bridge) | ALL PASS |
| `bench\latency\latency_test.py` (36 checks, earlier rounds) | ALL PASS |
| `bench\r10fix\bridge_test.py` | ALL PASS |
| `tools\nova-start.ps1` parse check | 0 errors |
| `bench\r15\r15_diag.py` on the real request log (read-only) | works; numbers in ROUND12/13/15 |

Requested test list → where it is covered:

| requested | covered by |
|-----------|-----------|
| exact prefix reuse | r15_cache_test "exact prefix" |
| snapshot compatibility | r15_cache_test "r10.3 engine without points"; old snapshot files load (no points section) |
| changed assistant message / thinking representation | r15_cache_test incident replay, turn-miss diagnostics |
| changed system prompt / tools | r15_cache_test "changed system prompt", "changed tools" |
| conversation switching | r15_cache_test A/B/A |
| background isolation | r15_cache_test background; latency_test |
| model swapping | engine profile test; latency_test swap path (fake) |
| DeltaNet state restore / KV rollback | `checkpoint_record_round_trips`, `mark_fits_only_inside_the_cache` |
| invalid snapshot rejection | `checkpoint_record_rejects_damage`; r15_cache_test corrupt point |
| expert cache eviction / CUDA buffer lifetime / memory budget | existing lib tests (cuda module tests need the GPU: `bench\test_r15.cmd`, **not run**) |

## Tomorrow (Mark runs these; nothing was started tonight)

1. `Nova-R15-Quick-Test.cmd` (~10–15 min): model-free checks, r15 vs r10.3
   greedy outputs + tok/s, latency scenarios incl. the incident replay.
2. `Nova-R15-Benchmark.cmd engines` → `ctx` → `latency` → `switch`
   (or no argument for all; 1–3 h).
3. `Nova-R15-Diagnostics.cmd` any time (read-only).
4. Daily use: `Start-Nova-R15.cmd` (r15-off). Back: `Start-Nova.cmd off`.
5. Optional A/B: `--env NOVA_PIN_ATTENTION=1` with `serve_bench.py` on
   ctx16k/ctx64k.

Details per round: ROUND11-CACHE.md, ROUND12-PREFILL.md,
ROUND13-EXPERT-RESIDENCY.md, ROUND14-LONG-CONTEXT.md, ROUND15-DECODE.md.
