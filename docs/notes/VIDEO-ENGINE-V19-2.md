# Nova Video Engine V19.2 — experimental release notes

V19.1 remains selectable. No GPU measurements are included with this change.
The 98.8 s result was V19.1 at 720x320x49. Avoid comparing it directly
with another geometry, cache state, precision or profiling level.

## First run

1. Close other GPU-heavy jobs. Start Nova-Video-Quick-V19-2.cmd and type YES.
   Check the output MP4, warnings and per-job JSON in outputs\wan\bench.
2. Run Nova-Video-Attention-Test.cmd for synthetic CUDA kernels without Wan.
   The 75,600-token case can take significant time. Results go in outputs\wan\attention.
3. Nova-Video-Compare-V19-2.cmd compares V19.1 and Native at 720x320x49 with both
   content caches disabled. Driver and file-system warmup can still affect results.
   Nova-Video-Bench-V19-2.cmd runs Native once with caches enabled.
4. Nova-Video-Sparse-Test.cmd compares native and sparse on 17 frames.
   Check movement, faces, first/last frames and scene continuity manually.
   A short test cannot establish quality on a long sequence.
5. Nova-Video-HighRes-Planner.cmd --width 960 --height 960 --frames 81 --factor 2
   calculates geometry, VAE tiles and a dense reference estimate without loading weights.
   The default budget of 6.44 GiB is an assumption. Pass --budget to override.
   Estimates exclude RIFE, expert loading and VAE time.
6. Nova-Video-960-Native.cmd and Nova-Video-960-Sparse.cmd generate 81 native frames.
   Nova-Video-960-RIFE.cmd and Nova-Video-960-Turbo.cmd generate 41 native frames
   then interpolate to 81. All four outputs use 960x960 and 16 fps.
   At 81 frames the presentation duration is 5.0625 s and endpoint spacing spans 5 s.

## Profiles and implementation

Use --speed-profile with tools\wan_video.py or speed_profile in the controller.
Hermes exposes corresponding local model IDs and the 960x960 resolution.
Restart the multimodal controller after existing jobs finish to reload Python code.

- v19.2-native uses V19.1 FP8 and dense attention. A single query span can reuse K/V and normalized activations.
- v19.2-highres additionally caps automatic query chunks at 16,384. A manual --chunk takes precedence.
- v19.2-sparse selects contiguous latent frames plus the first frame when space permits.
  --temporal window uses local views only. Cross-attention stays dense.
  --density 0.5 and --dense-every 5 are defaults. --low-density overrides low-noise density.
  The target is rounded to whole temporal planes and always includes the query group.
  Check temporal_stats.selected_pairs / full_pairs for realized density.
  Selection is static temporal sparsity, without motion estimation, learned routing or a custom CUDA kernel.
  Dense attention handles rejected sparse calls. Nonfinite step latents stop the job.
- v19.2-interpolation enables RIFE. v19.2-turbo enables both sparsity and RIFE.
- v19.2-auto retains the existing quality preference policy and excludes interpolated and sparse
  results from dense performance selection. Default quality preference is exact.

Native and HighRes can select an exact alternative to cuDNN from the latest matching
synthetic benchmark table when the GPU, PyTorch version, key and query lengths match.
The threshold requires at least three repeats, cosine >= 0.999 and >5% faster median.
An explicit --attention overrides this. Synthetic chunk speed does not predict end-to-end speed.

VAE remains FP32 by default. Per-stage compatible measured layouts are reused only
when current headroom permits, two timings exist on each layout and the improvement
exceeds 5%. Failed geometries are excluded where possible. GPU postprocessing converts
eight frames at a time. Nova-Video-VAE-Test-V19-2.cmd compares FP32 and BF16 using the
saved 720x320x49 latent file. Nova-Video-Cache-Test.cmd repeats the same case twice.
The first run can already be warm.

The shared-memory guard records initial and post-staging readings. It credits at most
1.10 GiB of staging and flags >0.5 GiB further growth as suspected spill. This is a
heuristic. Older logs without a baseline retain legacy behavior. Prior files stay intact.
Two-slot streaming, zero resident blocks, early VAE release and optional expert prefetch
remain in place. No new GPU residency policy or custom fused kernel is enabled.

## Optional RIFE setup

Use the Windows distribution from https://github.com/nihui/rife-ncnn-vulkan/releases .
Extract the executable and bundled model directories into tools\rife, or set
NOVA_RIFE_DIR to their parent and NOVA_RIFE_MODEL to the bundled model folder name.
Nova-Video-RIFE-Setup.cmd checks these files without downloading or executing the model.
Nova-Video-RIFE-Test.cmd accepts a constant-frame-rate video path or uses the old quick test.
It doubles FPS and pads the last frame to preserve duration. Audio is remuxed with AAC encoding.

For Wan, --frames is the output count. Native count is 1+(output-1)/factor and must be 4k+1.
--interpolate 2 and --interpolate 4 are supported. Each midpoint uses a separate NCNN process
and temporary RGB PNGs. The final stream uses x264. Repeated process startup can be expensive.
Cuts use a simple mean-difference heuristic. Fast movements and occlusions can create artifacts.
Generating fewer frames can change motion. No automatic substitution if RIFE is unavailable.

## Verification

Run the CPU tests with CUDA_VISIBLE_DEVICES=-1 in the Wan Python environment.
Use python -m unittest tools.selftest.test_video_v11_v15 tools.selftest.test_video_v16_v18 tools.selftest.test_video_v19_1 tools.selftest.test_video_v19_2 tools.selftest.test_wan_stream_cleanup .
The GPU tests and short/full visual comparisons still require manual validation.

