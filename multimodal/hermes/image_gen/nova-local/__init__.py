"""Nova local image backend for Hermes: Qwen Image 2.1 Uncensored Omni on this PC.

Text-to-image, editing (``image_url``) and extra reference images go to the Nova
multimodal controller, which unloads Qwen4, runs Qwen Image, and loads Qwen4
again before this call returns, so the conversation continues normally.
Also registers ``nova_media`` (list earlier results, job status, cancel).
"""
from __future__ import annotations

import importlib.util
import json
import logging
from pathlib import Path
from typing import Any, Optional

from agent.image_gen_provider import ImageGenProvider, error_response, success_response

logger = logging.getLogger(__name__)
_spec = importlib.util.spec_from_file_location("nova_mm_client_img", Path(__file__).with_name("nova_client.py"))
nova = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nova)

ASPECTS = {"landscape": "16:9", "portrait": "9:16", "square": "1:1"}
MODELS = [
    {"id": "qwen-image-2.1-uncensored-turbo", "display": "Qwen Image 2.1 Uncensored Omni — Turbo 4 steps (local)",
     "speed": "~1-3 min incl. model swap", "strengths": "Generation, editing, up to 3 reference images",
     "price": "local"},
    {"id": "qwen-image-2.1-uncensored-full", "display": "Qwen Image 2.1 Uncensored Omni — full 40 steps (local)",
     "speed": "~10-20 min", "strengths": "Highest quality, true CFG", "price": "local"},
]


class NovaLocalImageProvider(ImageGenProvider):
    @property
    def name(self) -> str:
        return "nova-local"

    @property
    def display_name(self) -> str:
        return "Nova local (Qwen Image 2.1 Uncensored)"

    def list_models(self) -> list[dict[str, Any]]:
        return MODELS

    def default_model(self) -> Optional[str]:
        return MODELS[0]["id"]

    def capabilities(self) -> dict[str, Any]:
        return {"modalities": ["text", "image"], "max_reference_images": 3}

    def get_setup_schema(self) -> dict[str, Any]:
        return {"name": self.display_name, "badge": "local", "env_vars": [],
                "tag": "Runs on this PC through the Nova multimodal controller (Start-Nova-Multimodal.cmd)"}

    def generate(self, prompt: str, aspect_ratio: str = "landscape", *, image_url: Optional[str] = None,
                 reference_image_urls: Optional[list[str]] = None, **kwargs: Any) -> dict[str, Any]:
        aspect = aspect_ratio if aspect_ratio in ASPECTS else "landscape"
        if not isinstance(prompt, str) or not prompt.strip():
            return error_response(error="Prompt is required", error_type="invalid_argument",
                                  provider=self.name, aspect_ratio=aspect)
        images = [x for x in [image_url, *(reference_image_urls or [])] if isinstance(x, str) and x.strip()]
        model = kwargs.get("model") or self.default_model()
        req = {"kind": "edit" if images else "image", "prompt": prompt.strip(), "images": images[:4],
               "aspect": ASPECTS[aspect], "source": "hermes",
               "quality": "full" if str(model).endswith("-full") else "turbo"}
        if kwargs.get("seed") is not None:
            req["seed"] = kwargs["seed"]
        if kwargs.get("num_inference_steps"):
            req["steps"] = int(kwargs["num_inference_steps"])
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
            image=job["outputs"][0], model=model, prompt=prompt, aspect_ratio=aspect, provider=self.name,
            modality="image" if images else "text",
            extra={"media_id": (job.get("media") or [None])[0], "job_id": job["id"], "seed": job.get("seed"),
                   "seconds": job.get("seconds"), "text_model_restored": job.get("text_restored"),
                   "note": "Refer to this result later by its media_id or as 'last'."})


MEDIA_SCHEMA = {
    "name": "nova_media",
    "description": (
        "Local Nova media library and job control. action=list shows earlier generated images/videos with their "
        "media ids (img-0003, vid-0001) and file paths; pass an id, a path or 'last' as image_url to "
        "image_generate (edit) or video_generate (animate) to build on an earlier result. action=status shows the "
        "running and queued generation jobs with progress; action=cancel stops a job by job_id."),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["list", "status", "cancel"]},
            "kind": {"type": "string", "enum": ["image", "video"], "description": "list: filter by kind"},
            "limit": {"type": "integer", "description": "list: how many (default 10)"},
            "job_id": {"type": "string", "description": "cancel: the job to stop"},
        },
        "required": ["action"],
    },
}


def handle_media(args: dict, **_kw) -> str:
    try:
        action = (args or {}).get("action", "list")
        if action == "list":
            items = nova.media(args.get("kind"), args.get("limit") or 10)
            return json.dumps([{k: m.get(k) for k in ("id", "kind", "path", "prompt", "parents", "created")}
                               for m in items], ensure_ascii=False)
        if action == "status":
            s = nova.status()
            return json.dumps({"owner": s.get("owner"), "current": s.get("current"), "queue": s.get("queue"),
                               "text": s.get("text")}, ensure_ascii=False)
        if action == "cancel":
            return json.dumps(nova.cancel(args["job_id"]), ensure_ascii=False)
        return json.dumps({"error": f"unknown action {action}"})
    except (nova.NovaError, KeyError) as error:
        return json.dumps({"error": str(error)})


def register(ctx) -> None:
    ctx.register_image_gen_provider(NovaLocalImageProvider())
    try:
        ctx.register_tool(name="nova_media", toolset="image_gen", schema=MEDIA_SCHEMA, handler=handle_media,
                          check_fn=lambda: True, description=MEDIA_SCHEMA["description"], emoji="🗂️")
    except Exception as error:  # older Hermes without register_tool
        logger.debug("nova_media tool not registered: %s", error)
