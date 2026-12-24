"""Round V11: speed profiles for the Nova video engine (Wan 2.2 I2V A14B, LightX2V 4 steps).

A profile is a named set of wan_video.py flags. Flags given explicitly on the command line (or in
the controller's engine_args) always win over the profile. Nothing approximate is enabled unless the
profile itself is the explicit approximate choice (turbo-fp8) or --allow-approximate is passed.

  quality    the existing exact optimized implementation, unchanged defaults:
             --engine optimized, diffusers block streaming, --attention auto (memory-efficient SDPA),
             BF16 compute from the FP8 checkpoint (dequantised per matmul). DEFAULT.
  balanced   custom weight streamer (bit-identical video to quality in the 832x480x49 test of
             2026-12-19), cuDNN SDPA when this GPU/PyTorch supports it (exact algorithm, different
             summation order), BF16 compute, eager release of the high-noise expert at the swap.
  turbo-fp8  balanced + FP8 tensor-core matmul (activations quantised to FP8 per tensor).
             APPROXIMATE; selecting this profile is the explicit approximate choice.
  auto       wan_autotune.py picks the knobs from this GPU/RAM state and from measured history at
             the same resolution/frames; --quality-pref (exact | balanced | fast) bounds it. Only
             exact knobs unless --quality-pref fast. EXPERIMENTAL until benchmarked.

  v19.1      Round V19.1 (2026-12-20) performance profile for 8 GB cards, tuned for 720x320 but valid for any size:
             custom streamer (0 resident blocks, 2 slots: the V18.1 safe start), cuDNN SDPA, FP8 tensor-core matmul
             with the single-pass activation scale (APPROXIMATE: same FP8 math as the measured-fastest V15/V18 Auto
             Fast runs), eager expert release, VAE in FP32 with MEASURED-memory tile selection, hard VRAM cap at the
             physically free VRAM, conditioning-latent cache. Selecting it is the explicit approximate choice.
  v19.1-exact  the same without FP8 matmul (BF16 compute, exact checkpoint values).

Fallbacks (automatic, logged, counted in the job meta under "fallbacks"):
  cuDNN attention unavailable or refusing a shape -> memory-efficient SDPA (exact)
  custom streamer cannot start (no CUDA / pinned memory refused) -> diffusers block streaming
  FP8 matmul on a GPU below SM 8.9 or a layer that does not qualify -> BF16 dequant matmul (exact)
"""
from __future__ import annotations

PROFILES: dict[str, dict] = {
    "quality": {},
    "balanced": {"engine": "optimized", "weight_stream": "custom", "attention": "cudnn", "fp8_matmul": False,
                 "expert_release": "eager"},
    "turbo-fp8": {"engine": "optimized", "weight_stream": "custom", "attention": "cudnn", "fp8_matmul": True,
                  "allow_approximate": True, "expert_release": "eager"},
    "auto": {"engine": "optimized"},
    "v19.1": {"engine": "optimized", "weight_stream": "custom", "attention": "cudnn", "fp8_matmul": True,
              "allow_approximate": True, "expert_release": "eager", "chunk": "auto-max", "resident_blocks": 0,
              "residency": "off", "stream_slots": 2, "vae_tiling": "measured", "vae_dtype": "fp32",
              "memory_aware_vae": "on", "physical_cap": "on", "fp8_amax": "fast", "cond_cache": "on",
              "frame_convert": "gpu"},
    "v19.1-exact": {"engine": "optimized", "weight_stream": "custom", "attention": "cudnn", "fp8_matmul": False,
                    "expert_release": "eager", "chunk": "auto-max", "resident_blocks": 0, "residency": "off",
                    "stream_slots": 2, "vae_tiling": "measured", "vae_dtype": "fp32", "memory_aware_vae": "on",
                    "physical_cap": "on", "cond_cache": "on", "frame_convert": "gpu"},
}
ALIASES = {"turbo": "turbo-fp8", "turbo_fp8": "turbo-fp8", "fp8": "turbo-fp8", "exact": "quality",
           "default": "quality", "": "quality", None: "quality", "v19": "v19.1", "v19-1": "v19.1",
           "v19_1": "v19.1", "v19.1-fp8": "v19.1", "v19-1-exact": "v19.1-exact"}
APPROXIMATE = {"turbo-fp8", "v19.1"}
DESCRIPTIONS = {
    "quality": "exact optimized engine (existing defaults)",
    "balanced": "custom streaming + cuDNN attention + BF16 (exact math)",
    "turbo-fp8": "custom streaming + cuDNN attention + FP8 matmul (APPROXIMATE)",
    "auto": "auto performance controller (EXPERIMENTAL)",
    "v19.1": "V19.1: custom streaming (0 resident, 2 slots) + cuDNN + FP8 matmul (APPROXIMATE) + measured VAE tiles "
             "+ physical VRAM cap + conditioning cache",
    "v19.1-exact": "V19.1 without FP8: custom streaming + cuDNN + BF16 (exact math) + measured VAE tiles + physical cap "
                   "+ conditioning cache",
}


V192 = ("native", "highres", "sparse", "interpolation", "turbo", "auto")
for suffix in V192:
    name = "v19.2-" + suffix
    if suffix == "auto":
        PROFILES[name] = dict(PROFILES["auto"])
        DESCRIPTIONS[name] = "V19.2 dense auto, respects quality preference"
        continue
    temporal = "sparse" if suffix in ("sparse", "turbo") else "dense"
    factor = 2 if suffix in ("interpolation", "turbo") else 1
    PROFILES[name] = dict(PROFILES["v19.1"], temporal=temporal, interpolate=factor)
    DESCRIPTIONS[name] = f"V19.2 FP8 (approximate), {temporal}, frame multiplier {factor}"
    APPROXIMATE.add(name)
PROFILES["v19.3-balanced"] = dict(PROFILES["v19.2-turbo"], attention="sage", interpolate=4,
                                  density=.5, dense_every=5, attention_fallback=False)
DESCRIPTIONS["v19.3-balanced"] = "Experimental Sage INT8 + temporal sparse + RIFE 4x"
APPROXIMATE.add("v19.3-balanced")
for name, factor in (("v19.4-control",4),("v19.4-restore",2)):
    PROFILES[name] = dict(PROFILES["v19.1-exact"], attention="efficient", attention_fallback=False,
                          temporal="dense", interpolate=factor, chunk="10800" if factor==4 else "8192")
    DESCRIPTIONS[name] = f"BF16 dense efficient attention, RIFE {factor}x"
# Round V19.5: three independent quality-recovery presets. Temporal sparse attention is off in all of them (it
# replaced the person between two latent frames in the 2026-12-20 comparison). V19.1-V19.4 stay as they were.
_V195 = dict(PROFILES["v19.1-exact"], attention="cudnn", attention_fallback=True, temporal="dense", chunk="auto-safe",
             cross_attention="auto", dense_layers="", dense_steps="", sigma_schedule="beta", low_sampler="euler",
             latent_precision="fp32", cond_encode="fixed", image_fit="aspect",
             denoise_guard="on", video_crf=17, save_native="on", interpolate=2, allow_approximate=False)
PROFILES["v19.5-quality"] = dict(_V195)
PROFILES["v19.5-balanced"] = dict(_V195, attention="hybrid", allow_approximate=True)
PROFILES["v19.5-fast"] = dict(_V195, attention="sage", fp8_matmul=True, fp8_amax="fast", allow_approximate=True,
                              interpolate=4)
DESCRIPTIONS["v19.5-quality"] = ("BF16 + exact dense cuDNN attention, half of the frames generated, RIFE 2x "
                                 "(--interpolate 1 generates every frame)")
DESCRIPTIONS["v19.5-balanced"] = "BF16 + INT8 self-attention, exact cross-attention, dense in time, RIFE 2x"
DESCRIPTIONS["v19.5-fast"] = ("REDUCED QUALITY: INT8 attention + FP8 matmul, only a quarter of the frames generated, "
                              "RIFE 4x (--temporal sparse is optional and may change the person)")
APPROXIMATE |= {"v19.5-balanced", "v19.5-fast"}
ALIASES["v19.5"] = "v19.5-quality"
ALIASES["v19.2"] = "v19.2-native"


def normalize(name) -> str:
    key = ALIASES.get(name, name)
    key = str(key).strip().lower() if key is not None else "quality"
    key = ALIASES.get(key, key)
    if key not in PROFILES:
        raise ValueError(f"unknown speed profile {name!r}; choose from {sorted(PROFILES)}")
    return key


def explicit_dests(parser, argv) -> set[str]:
    """dest names of options that appear literally in argv (so a profile does not override them)."""
    table = getattr(parser, "_option_string_actions", {})
    out = set()
    for tok in argv or []:
        if not isinstance(tok, str) or not tok.startswith("-"):
            continue
        action = table.get(tok.split("=", 1)[0])
        if action is not None:
            out.add(action.dest)
    return out


def apply(args, explicit: set[str] | None = None, log=print) -> dict:
    """Apply args.speed_profile to args in place; explicit flags win. Returns what was set."""
    explicit = explicit or set()
    name = normalize(getattr(args, "speed_profile", "quality"))
    args.speed_profile = name
    applied = {}
    for key, value in PROFILES[name].items():
        if key in explicit:
            continue
        if getattr(args, key, None) != value:
            applied[key] = value
        setattr(args, key, value)
    if getattr(args, "fp8_matmul", False) and not getattr(args, "allow_approximate", False) and \
            "fp8_matmul" not in explicit:
        args.fp8_matmul = False           # never approximate without an explicit choice
    args._profile_applied = applied
    if log and name != "quality":
        log(f"Speed profile {name}: {DESCRIPTIONS[name]}; set {applied or 'nothing (explicit flags win)'}")
    return applied


def active_optimizations(args, resolved: dict | None = None) -> list[str]:
    """Human-readable list for the heartbeat / UI."""
    r = resolved or {}
    out = []
    if getattr(args, "engine", "optimized") == "optimized":
        out.append(f"chunked exact blocks (chunk {r.get('chunk', getattr(args, 'chunk', 'auto'))})")
        out.append("VRAM governor (hard cap)" if getattr(args, "hard_cap", True) else "VRAM governor (soft)")
    ws = r.get("weight_stream", getattr(args, "weight_stream", "diffusers"))
    if ws == "custom":
        out.append(f"custom weight streaming ({r.get('stream_slots', getattr(args, 'stream_slots', 2))} slots, "
                   f"{r.get('resident_blocks', getattr(args, 'resident_blocks', 0))} resident)")
    else:
        out.append("diffusers block streaming")
    out.append(f"attention {r.get('attention', getattr(args, 'attention', 'auto'))}")
    if r.get("fp8_matmul", getattr(args, "fp8_matmul", False)):
        out.append("FP8 matmul (approximate)")
    else:
        out.append("BF16 compute")
    er = getattr(args, "expert_release", "gc")
    if er != "legacy":
        out.append(f"expert release {er}")
    vt = getattr(args, "vae_tiling", "default")
    if vt != "default":
        out.append(f"VAE tiling {vt}")
    if getattr(args, "vae_dtype", "fp32") != "fp32":
        out.append(f"VAE {args.vae_dtype} (approximate)")
    if getattr(args, "embed_cache", "on") == "on":
        out.append("prompt embedding cache")
    if getattr(args, "cond_cache", "off") == "on":
        out.append("conditioning-latent cache")
    if getattr(args, "physical_cap", "off") == "on":
        out.append("hard cap at physical VRAM")
    if r.get("fp8_fast_amax"):
        out.append("FP8 single-pass amax")
    if getattr(args, "expert_prefetch", "off") == "on":
        out.append("expert file prefetch (EXPERIMENTAL)")
    return out
