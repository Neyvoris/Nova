"""Nova local video backend for Hermes: Wan 2.2 I2V A14B Uncensored (rzgar) on this PC.

image_url given  -> image-to-video with the selected Wan checkpoint.
no image         -> text-to-video as a chain: Qwen4 splits the request into a
                    first-frame scene and a motion prompt, Qwen Image paints the
                    first frame, Wan animates it. (The selected checkpoint is
                    image-to-video only; no other video model is used.)
The call blocks until the clip is ready and Qwen4 is loaded again.
"""
from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Any, Optional

from agent.video_gen_provider import error_response, success_response, VideoGenProvider

logger = logging.getLogger(__name__)
_spec = importlib.util.spec_from_file_location("nova_mm_client_vid", Path(__file__).with_name("nova_client.py"))
nova = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nova)

V192 = ("v19.5-quality","v19.5-balanced","v19.5-fast","v19.3-balanced","v19.4-restore","v19.4-control") + tuple("v19.2-" + s for s in ("native","highres","sparse","interpolation","turbo","auto"))
ASPECTS = ["16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9"]
MODELS = [
    {"id": "wan2.2-i2v-a14b-uncensored-lightx2v", "display": "Wan 2.2 I2V A14B Uncensored + LightX2V 4-step (local)",
     "speed": "~10-25 min incl. model swap", "strengths": "Image-to-video; text-to-video via Qwen Image first frame",
     "price": "local", "modalities": ["text", "image"]},
    # Round V11 speed profiles (same checkpoints, same 4 LightX2V steps, same resolution and frames)
    {"id": "wan2.2-i2v-a14b-uncensored-lightx2v-balanced",
     "display": "Wan 2.2 I2V A14B + LightX2V, Balanced profile (custom streaming + cuDNN, exact math)",
     "speed": "faster than default (measured -12 % at 832x480x49)", "strengths": "Same quality class as default",
     "price": "local", "modalities": ["text", "image"]},
    {"id": "wan2.2-i2v-a14b-uncensored-lightx2v-turbo-fp8",
     "display": "Wan 2.2 I2V A14B + LightX2V, Turbo FP8 profile (approximate FP8 matmul)",
     "speed": "fastest (measured -23 % at 832x480x49)", "strengths": "SSIM 0.978 vs default in one test",
     "price": "local", "modalities": ["text", "image"]},
    {"id": "wan2.2-i2v-a14b-uncensored-lightx2v-auto",
     "display": "Wan 2.2 I2V A14B + LightX2V, Auto profile (controller picks exact knobs; experimental)",
     "speed": "depends on measured history", "strengths": "Adapts to free VRAM/RAM",
     "price": "local", "modalities": ["text", "image"]},
    *[dict(MODELS_BASE, id=MODELS_BASE["id"]+"-"+s, display="Wan "+s+" (experimental)",
           speed="unmeasured", strengths="RIFE required" if s.endswith(("turbo","interpolation","v19.3-balanced","v19.4-restore","v19.4-control","v19.5-quality","v19.5-balanced","v19.5-fast")) else "Native frames")
      for MODELS_BASE in [dict(id="wan2.2-i2v-a14b-uncensored-lightx2v",price="local",modalities=["text","image"])]
      for s in V192],
    {"id": "wan2.2-i2v-a14b-uncensored-base", "display": "Wan 2.2 I2V A14B Uncensored, 40 steps CFG (local)",
     "speed": "1-2 h", "strengths": "No speed adapter", "price": "local", "modalities": ["text", "image"]},
]


class NovaLocalVideoProvider(VideoGenProvider):
    @property
    def name(self) -> str:
        return "nova-local"

    @property
    def display_name(self) -> str:
        return "Nova local (Wan 2.2 I2V A14B Uncensored)"

    def list_models(self) -> list[dict[str, Any]]:
        return MODELS

    def default_model(self) -> Optional[str]:
        return MODELS[0]["id"]

    def capabilities(self) -> dict[str, Any]:
        return {"modalities": ["text", "image"], "aspect_ratios": ASPECTS, "resolutions": ["480p", "720p", "960x960"],
                "max_duration": 8, "min_duration": 1, "supports_audio": False, "supports_negative_prompt": True,
                "supports_seed": True, "supports_upscale": False, "max_reference_images": 0}

    def get_setup_schema(self) -> dict[str, Any]:
        return {"name": self.display_name, "badge": "local", "env_vars": [],
                "tag": "Runs on this PC through the Nova multimodal controller (Start-Nova-Multimodal.cmd)"}

    def generate(self, prompt: str, *, model: Optional[str] = None, image_url: Optional[str] = None,
                 reference_image_urls: Optional[list[str]] = None, duration: Optional[int] = None,
                 aspect_ratio: str = "16:9", resolution: str = "480p", negative_prompt: Optional[str] = None,
                 audio: Optional[bool] = None, seed: Optional[int] = None, **kwargs: Any) -> dict[str, Any]:
        model = model or self.default_model()
        aspect = aspect_ratio if aspect_ratio in ASPECTS else "16:9"
        if not isinstance(prompt, str) or not prompt.strip():
            return error_response(error="prompt is required", error_type="invalid_request", provider=self.name)
        fps = 16
        frames = 81 if not duration else max(5, min(int(duration) * fps, 128)) // 4 * 4 + 1
        req = {"kind": "video" if image_url else "chain", "prompt": prompt.strip(),
               "images": [image_url] if image_url else [], "aspect": aspect,
               "resolution": "720p" if resolution in ("720p", "768p", "1080p") else "480p",
               "frames": frames, "fps": fps, "negative": negative_prompt, "source": "hermes",
               "quality": "full" if str(model).endswith("-base") else "turbo"}
        profile = kwargs.get("speed_profile")
        if resolution == "960x960":
            req.update(width=960, height=960, aspect="1:1", resolution="960x960")
        for suffix in V192 + ("balanced", "turbo-fp8", "auto"):
            if str(model).endswith("-" + suffix):
                profile = profile or suffix
        if profile:
            req["speed_profile"] = profile           # Round V11; otherwise the controller config decides
        if seed is not None:
            req["seed"] = seed
        try:
            job = nova.run(req)
        except nova.NovaError as error:
            return error_response(error=str(error), error_type=error.kind, provider=self.name, model=model,
                                  prompt=prompt, aspect_ratio=aspect)
        if job["status"] != "done" or not job.get("outputs"):
            return error_response(error=job.get("error") or f"job {job['id']} {job['status']}",
                                  error_type="cancelled" if job["status"] == "cancelled" else "job_failed",
                                  provider=self.name, model=model, prompt=prompt, aspect_ratio=aspect)
        return success_response(
            video=job["outputs"][0], model=model, prompt=prompt, modality="image" if image_url else "text",
            aspect_ratio=aspect, duration=round(job.get("frames", 81) / fps), provider=self.name,
            extra={"media_id": (job.get("media") or [None])[0], "first_frame_media_id": job.get("frame"),
                   "job_id": job["id"], "seed": job.get("seed"), "seconds": job.get("seconds"),
                   "scene_prompt": job.get("frame_prompt"), "motion_prompt": job.get("motion_prompt"),
                   "text_model_restored": job.get("text_restored")})


def register(ctx) -> None:
    ctx.register_video_gen_provider(NovaLocalVideoProvider())
