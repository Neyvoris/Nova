# Nova multimodal

One controller owns the RTX 4060 (8 GB) and gives it to one model at a time:

| Role  | Model (only these) | Where |
|-------|--------------------|-------|
| Text  | Qwen4-35B-A3B Uncensored Q8_0, Round 10.3 engine | `chat\nova_chat.py` :18790 (unchanged) |
| Image | Qwen Image 2.1 Uncensored Omni BF16 (+ chatrlabs Turbo 4-step LoRA) | `workers\image_worker.py` |
| Video | Wan 2.2 I2V A14B Uncensored, rzgar `Wan2.2_I2V_High_R1` + `Low_R1` (+ optional rzgar LightX2V 4-step LoRAs) | `workers\video_worker.py` → `tools\wan_video.py` |

Text-to-video has no separate model: Qwen4 splits the request into a first-frame scene and a motion
prompt, Qwen Image paints the first frame, Wan animates it.

## Use

* `Start-Nova-Multimodal.cmd [off|dflash|auto]` starts Qwen4 (same modes as Start-Nova), the Nova
  Monitor and the controller, installs the Hermes plugins if missing, and opens the media dashboard
  http://127.0.0.1:18800/.
* Talk to Hermes as usual, in Russian or English: "нарисуй…", "отредактируй последнее изображение…",
  "оживи эту картинку…", "сделай видео, где…". Hermes' `image_generate` / `video_generate` tools use the
  `nova-local` providers; `nova_media` lists earlier results (img-0003, vid-0001, "last") and job status.
* `Stop-Nova-Multimodal.cmd` cancels jobs, ends workers, stops Qwen4 (chat saved). Monitor stays on.
* `Nova-Multimodal-Diagnostics.cmd [-Tests]` checks every piece without loading a model.
* `multimodal\Install-Nova-Hermes.cmd [--check|--remove]` installs or removes the Hermes plugins
  (config.yaml backup `config.yaml.before-nova-multimodal-<time>`).

## Qwen4 on demand (idle unload)

Hermes chats with Qwen4 through the controller (`http://127.0.0.1:18800/v1`, set by the installer). The
controller passes every request to the bridge unchanged (streaming included). After
`idle_unload_seconds` (default 60) with no chat request, no answer in progress and no media job, it stops
Qwen4 through `/nova/stop` (chat snapshot saved), which frees its VRAM and RAM. The next chat request
starts Qwen4 again in the same mode, waits until it is ready, then answers; parallel requests share one
start. `/v1/models` answers without waking it. Set `idle_unload_seconds` to 0 in `multimodal\config.json`
to keep Qwen4 loaded. Every wake costs one Qwen4 load, so the first reply after a pause is slower.

## What happens on a request

1. Hermes calls the provider → `POST /v1/jobs` on the controller.
2. While Qwen4 is still loaded the controller asks it for generation prompts (always for
   text-to-video; for Russian prompts too when `enhance_prompts` is `all`).
3. The controller stops Qwen4 through the bridge's `POST /nova/stop` (the bridge saves the chat
   snapshot), and starts the worker for the job (separate uv process).
4. The worker reports stages and steps; cancel = a cancel file checked every step, then a kill after
   `cancel_grace` seconds. OOM / crash → one retry in a fresh process (images retry with sequential
   offload).
5. The result goes to `outputs\multimodal\media\<day>\` and the media index (`media.jsonl`); the job is
   done at once (dashboard, API). With nothing else queued the worker exits (all its RAM/VRAM back to
   Windows) and Qwen4 starts again in the same mode on a background thread; it then reloads the saved
   chat snapshot. The Hermes provider returns once Qwen4 is back, so the next turn works.
6. Several queued media jobs run back to back with one Qwen4 swap; a worker is reused when the next
   job needs the same one.
7. If the controller dies mid-job, on restart it kills the orphaned worker, requeues the job and gives
   Qwen4 back.

## Memory plan

* **Qwen Image (staged, default):** Qwen3-VL text encoder (17 GB) streams to the GPU two blocks at a time,
  encodes prompt and condition images, and is freed; then the 14 GB transformer streams block by block on
  a side CUDA stream, VAE on the GPU with tiling. Fallback `sequential`: the proven `test_omni.py` path.
* **Wan:** umT5 encoder streamed then freed; only one expert in RAM at a time (High for the high-noise
  steps, then freed and Low loaded), each streamed block by block; FP8 weights stay exactly as published
  (no requantisation), dequantised to BF16 per layer; VAE tiled. Target peak RAM ≈ one expert (14.5 GB);
  until Round V11 the high expert actually stayed in RAM until the end (31.6/31.8 GB measured), fixed by
  `--expert-release gc|eager` (see VIDEO-ENGINE-V11-V15.md).
* **Speed profiles (Round V11):** `video.speed_profile` in config.json or the job field `speed_profile`:
  `quality` (default, exact, unchanged), `balanced` (custom weight streaming + cuDNN attention, exact
  algorithms), `turbo-fp8` (+ FP8 tensor-core matmul, approximate), `auto` (controller, bounded by
  `quality_pref`). Hermes models `...-balanced`, `...-turbo-fp8`, `...-auto`; the monitor has a selector.

## API (127.0.0.1:18800)

`GET /v1/health /v1/status /v1/jobs /v1/jobs/<id> /v1/media /v1/media/<id> /v1/media/<id>/file`,
`POST /v1/jobs {"kind": "image|edit|video|chain", "prompt", "images": [path|img-0001|last|data:|http],
"aspect", "resolution", "frames", "fps", "seed", "quality": "turbo|full", "negative",
"speed_profile": "quality|balanced|turbo-fp8|auto", "quality_pref": "exact|balanced|fast"}`,
`POST /v1/jobs/<id>/cancel`, `POST /v1/text/restore|release`, `POST /v1/shutdown`.
POSTs from browsers are accepted only from the dashboard and the Nova Monitor origins.

## Tests (no model, no GPU)

`python -m unittest discover -s multimodal\tests -v` — a fake Qwen4 bridge (`tests\fake_bridge.py`) and a
mock worker stand in for the engines: swap cycle and snapshot reload, queue, chain via Qwen4, cancel,
hung worker kill, OOM retry, crash recovery, timeouts, HTTP API, Hermes providers. `tools\wan_selftest.py`
runs the real Wan loading code on tiny random weights in the exact checkpoint layout.
`tests\demo_controller.py` shows the dashboard with mock jobs on port 18899.

## Files

`controller.py` (scheduler, workers, HTTP), `textmgr.py` (Qwen4 stop/start through the bridge),
`media.py` (media index), `prompts.py` (Qwen4 prompt writing), `common.py` (config defaults; override in
`multimodal\config.json`), `workers\protocol.py`, `monitor.html`, `hermes\` (plugins + installer),
`run-controller.cmd` (restart loop), `tools\nova-multimodal.ps1` (start/stop/diag).
