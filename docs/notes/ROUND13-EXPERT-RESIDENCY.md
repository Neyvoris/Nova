# Round 13 — expert residency and VRAM

Engine `r15`. Analysis from `chat\nova_chat.log` (engine stderr) and the
request log; nothing ran on the GPU today.

## 1. What the VRAM refusals are (log analysis)

- `chat\nova_chat.log` has **162** lines "cuda vram: allocation … refused"
  and 23 "room again". Every refusal happens with driver free memory at
  **1 024–1 092 MiB**, i.e. just above the 1 024 MiB reserve
  (`nova_cuda_allocate` refuses when free − size < reserve).
- Typical line (12:47:14): resident output 515 / fixed 2 217 / routed
  2 630 MiB (limits 515 / 2 556 / 3 008). The routed-expert cache grows in
  32 MiB slab chunks until the driver's free memory reaches the reserve,
  then pauses; `check_room` resumes at reserve + 64 MiB after 2 checks.
- ~1.4 GB of VRAM is used by other programs even with Nova off
  (`nvidia-smi`: 1 405 MiB on 2026-12-19 evening), so Nova's cache tops
  out at ~5.2 GB instead of the 6.4 GB budget.

Conclusion: the refusals are the cache **filling free VRAM up to the
safety reserve**, not a failure; they cost nothing except log noise and
a pause of new uploads (the GPU keeps the experts it has). The reserve was
**not** reduced (the rule: don't blindly reduce the reserve; the reserve is
what keeps the desktop, the browser and the media workers from OOM).

## 2. What changed

| # | Change | Files | Status |
|---|--------|-------|--------|
| 13.1 | **Refusal counter + log rate limit**: refusals are counted (`CudaStats::vram_refusals`); the log line is printed for refusal 1, 2, 4, 8, … and every 64th, with `refusal #n`; "room again" follows the same rule. | src/qwen4/forward/cuda.rs | IMPLEMENTED · COMPILED · UNIT TESTED (lib tests still pass) · GPU UNTESTED |
| 13.2 | **Telemetry per request** (done line → request record): `vram_refusals` (this request), `ssd_kib_per_token` (expert bytes read from SSD per generated token), alongside the existing `gpu_expert_pct / ram_expert_pct / ssd_expert_pct / ssd_read_mib / prefetch_useful_pct / prefetch_wasted / hot_uploads / hot_evictions / vram_reserved_mib / ram_shadows`. | examples/nova_serve.rs | IMPLEMENTED · COMPILED |
| 13.3 | **Diagnostics**: `bench\r15\r15_diag.py` prints decode tok/s, p95 step, GPU/SSD expert % by context size, VRAM refusals and SSD KiB/token. | bench/r15/r15_diag.py | IMPLEMENTED |

From the existing log (r10.3), decode by context:

| context | n | median tok/s | p95 step ms | GPU experts % | SSD experts % |
|--------:|--:|-------------:|------------:|--------------:|--------------:|
| 0–4K | 56 | 21.9 | 51 | 40.2 | 1.1 |
| 16–32K | 69 | 17.4 | 79 | 32.7 | 2.0 |
| 32–64K | 64 | 15.9 | 96 | 27.9 | 3.0 |

GPU expert hit rate falls with context in these sessions (40 → 28 %). This
is a correlation in real use (long contexts were agent sessions with other
topics), not a controlled measurement; the `ctx` part of the benchmark
measures it on fixed prompts.

## 3. Already present (audited, unchanged)

- Hot expert placement (`NOVA_GPU_HOT`, decayed frequency, hysteresis,
  `NOVA_HOT_EXPERTS` persisted hot list), VRAM lending to the prompt
  (`NOVA_VRAM_LENDING`, opt-in), adaptive cache / prefetch
  (`NOVA_ADAPTIVE_CACHE`, `NOVA_ADAPTIVE_PREFETCH`, `NOVA_PREFETCH_AHEAD`),
  RAM shadows (`NOVA_RAM_SHADOW_POLICY`), victim selection (`NOVA_VRAM_VICTIM`).
- Prefetch only preloads: routing and top-k are always computed from the
  real router output (checked: `experts.rs` uses the router result; prefetch
  only warms the cache). Nothing changes the routing.

## 4. DEFERRED

- **Reserve that follows other programs' VRAM** (lower the reserve while
  nothing else is running, raise it when Wan / Qwen Image start): needs
  real measurements of desktop VRAM spikes; risk of OOM in other apps.
  Not done.
- **Second-tier pinned-RAM expert cache sizing**: needs the SSD/RAM split
  from tomorrow's runs (`ssd_kib_per_token`).
- `r15-lend` launcher mode exists to A/B VRAM lending (experimental, off by
  default).

## 5. Disable

13.1/13.2 are telemetry only (no behaviour change). Back to r10.3:
`Start-Nova.cmd off`.
