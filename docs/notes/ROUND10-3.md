# Nova Round 10.3: speculation controller, telemetry, cache pollution

Date: 2026-12-18. Build: `target\engine-r10-3` (version `r10.3`, `bench\build_r10_3.cmd`, tests `bench\test_r10_3.cmd`).
Backup of Round 10.2: `backup-engine-round10-2-final-2026-12-17` (sources, scripts, r10-2 exes).
Nothing in this round was run on the real model. All numbers below come from the
1217-232510 benchmark logs, unit tests and the offline controller simulator.

## 1. Benchmark 1217-232510 (checked)

Medians tok/s, 512 tokens, temp 0, 3 reps:

| scenario | fix-off | fix-dflash | fix-auto |
|---|---|---|---|
| code (Rust) | 16.59 | 19.60 | 19.86 |
| chat | 23.63 | 14.54 | 14.55 |
| cpp | 19.03 | 21.88 | 22.11 |
| all, token-weighted | 19.74 | 18.24 | 18.25 |

Cost per committed token: code DFlash ~50 ms vs plain ~60; chat 67-70 vs 42-45; cpp ~45 vs ~52.
Chat: ~273 passes x 1.86 tokens, pass ~107 ms + draft ~19.4 ms. Acceptance by position
0.50 / 0.45 / 0.41 / 0.56 (conditional).

## 2. Why ctl_single_ms was 117 while spec_single_ms was 45 (confirmed in code)

* The first plain sample of the controller was the cold step right after the bench
  warm-up (stall ~316 ms) and became the EMA start directly.
* EMA rate 0.1, and the controller drafted after only 2 plain samples, then sampled a
  plain step once per 64 passes: 1-3 samples per request. 155.6 -> 117 after 3-4 chat
  samples of ~45 ms reproduces the logged value exactly.
* The EMA was carried over between requests (begin_request did not touch it).
* With baseline 117 the pass ratio collapsed to its floor 1.00, so a 107 ms pass looked
  as cheap as a plain step and settle() always saw a gain (1.86 - 125/117 > 0). Positive
  feedback: the trial never switched off.

Hypotheses: stale carry-over, cold-step pollution, SSD stall at start, too few plain
samples, positive feedback: confirmed. Lane normalisation, draft-cost measurement,
double counting: correct / not found. Confidence buckets: reasonably calibrated.
Code -> chat transfer of rate buckets: present but minor.

## 3. New controller (src/spec.rs)

Online cost model, per committed token, no task detection:

* plain cost = lower median of the 5 most recent plain steps of this request
  (padded with earlier requests if fewer than 3). At least 3 local plain samples before
  any draft; re-measured every 48 tokens, when samples are unstable (>1.35x spread) or
  when the local minimum is >1.5x the earlier-request median (stall recovery).
* pass cost = plain x learned ratio(width) x width correction; ratio learning only after
  3 plain samples, faster (0.3) for the first 4 passes of a request, clamped to 1/3..3x.
* acceptance: rate buckets by confidence with an optimistic bonus (exploration), plus
  request-local calibration of expected vs got.
* k chosen to maximise expected tokens / predicted cost; probes force k>=1 early.
* per-source (lookup, DFlash) verdict on a 24-pass window: off when measured cost >
  plain x (1.02 + 0.5/sqrt(tokens)) after 8 passes, or > 1.4x after 4 (early cut).
  Clear loss -> exponential back-off 16..512 tokens, marginal -> shorter back-off;
  sources retry after the wait. Unused drafts are booked as cost.

Simulator (8 seeds, `cargo test` / standalone rustc --test of spec.rs), tok/s:

| scenario | off | always k=4 | controller |
|---|---|---|---|
| A code | 17.25 | 19.46 | 19.08 |
| B chat | 22.23 | 14.15 | 21.57 |
| C code/chat/cpp/chat | rust 19.08, chat 21.63 (off 22.22), cpp 20.49 (off 19.24) |
| D SSD stall | code 18.50 (off 16.39), chat 20.29 (off 20.81) |
| E mixed request | 20.56 (always 20.56, off 17.70) |

Simulated, not measured: the real chat loss should drop from -38% to about -3%.

## 4. GPU expert % and cache pollution

* `gpu_expert_pct` mixed per-lane GPU hits with per-union RAM/SSD uses, so it is not
  comparable between OFF and speculation. New `gpu_expert_lane_pct` uses lanes on both sides:
  chat DFlash ~15.6% vs OFF 51.6%, code ~8.5% vs 24.4%.
* Causes: DFlash takes ~400 MiB of VRAM for routed experts (-16% capacity); rejected draft
  lanes updated hot-placement frequency, advanced the decay clock 5x per pass and
  polluted the saved hot-expert list.
* Fix (default on, `NOVA_SPEC_COMMIT_STATS=0` = old behaviour): statistics only for
  committed lanes, decay clock advanced by committed tokens, upload budget scaled by lanes.
  Unverified on the model; ablation config `r103-auto-oldstats`.
* Counters spec_union/lane/rollbacks were engine totals; now per request.

## 5. Determinism

Rust answers split into two variants independent of mode, diverging at token 326 on a
near-tie inside a code comment. Hypothesis: CPU vs GPU expert arithmetic differs and
placement varies run to run. Check with `--diag` (`NOVA_DIAG_MARGIN_FILE`): top-2 margin
per token, summary reports first divergence and its margin.

## 6. Snapshots / prefix cache (chat\nova_chat.py)

The 80 s TTFT case: the request text was not a prefix of the 41.5K snapshot (last
assistant turn re-rendered differently), so the bridge fell back to the 21K system
checkpoint. The engine cannot truncate DeltaNet state, so only exact prefixes are reused
(kept). Fixed: whitespace-insensitive key for assistant turns, the pin flag was dropped
when snapshots were rewritten on load, the prefix-miss log printed an empty excerpt,
new log line "snapshot not usable: ..." showing where the best snapshot diverges.
Not done: an engine "prompt-end rewind" checkpoint (proper fix, needs real testing).

## 7. Telemetry (done line)

spec_verify_ms_total, spec_draft_ms_total, spec_tap_ms_total, spec_committed,
spec_coverage, spec_meas_ms_tok, spec_pred_ms_tok, spec_plain_ms_tok, spec_speedup,
spec_draft_overhead_pct, spec_verify_overhead_pct, spec_forced_plain, spec_skipped_drafts,
spec_flips, spec_rolled_back_tokens, spec_dropped_lane_uses, gpu_expert_lane_pct,
hot_uploads, hot_evictions, prefetch_wasted, ctl_* (single_ms/samples/local/age, recal,
pass_ratio, lookup_q, dflash_q, draft_ms, dflash_on/gain/cost_ms/calib/pauses,
lookup_on/gain/cost_ms, switches, pred_ms_tok, decision, reason), diag_min_margin,
diag_low_margin.

## 8. How to test (Mark runs these)

```powershell
cd <Nova folder>
.\Nova-Benchmark.cmd "r103-off,r103-dflash,r103-auto" "code,chat,cpp" 3 512 --order rotate --diag
.\Nova-Benchmark.cmd "r103-off,r103-auto" "code,chat,cpp" 2 512 --fresh
.\Nova-Benchmark.cmd "r103-auto,r103-auto-oldstats,fix-auto" "code,chat" 2 512
.\Start-Nova.cmd auto
```

Results go to bench\r10fix\runs\<time>-mark\ with summary.txt (medians, token-weighted
totals, identity groups, first divergence). Start-Nova modes off/dflash/auto now use
engine-r10-3; r102-off/r102-dflash/r102-auto keep Round 10.2.
