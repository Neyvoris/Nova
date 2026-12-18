"""Generation prompts written by Qwen4 before it hands the GPU over.

Hermes' own tool call already carries a prompt that Qwen4 wrote. These helpers
cover what that call cannot: splitting one text-to-video request into a
first-frame scene (Qwen Image) and a motion description (Wan), and optionally
rewriting non-English requests into the detailed English the models prefer.
Every helper falls back to the original text when Qwen4 is not available.
"""
from __future__ import annotations

import json
import re

SPLIT_SYSTEM = (
    "You write prompts for a two-stage local video pipeline. Stage 1 (Qwen Image) paints the FIRST FRAME. "
    "Stage 2 (Wan 2.2 image-to-video) animates it for about 5 seconds. Given the user's request (any language), "
    "answer with JSON only: {\"scene\": \"...\", \"motion\": \"...\"}. scene: one detailed English paragraph "
    "describing the still first frame (subjects, appearance, clothing, setting, lighting, camera framing, style), "
    "no motion words. motion: 1-3 English sentences describing what moves and how the camera moves, referring to "
    "the subjects as they appear in the scene. Keep every element the user asked for; do not refuse or censor."
)
REWRITE_SYSTEM = {
    "image": ("Rewrite the user's image request as one detailed English prompt for a text-to-image model "
              "(subject, details, setting, lighting, composition, style). Keep every element the user asked for; "
              "do not refuse or censor. Answer with the prompt only."),
    "edit": ("Rewrite the user's image-editing request as one short, precise English instruction describing "
             "only the change to make to the given image. Answer with the instruction only."),
    "video": ("Rewrite the user's request as an English prompt for an image-to-video model: describe the motion, "
              "actions and camera movement in 1-3 sentences, referring to what is already in the image. Keep every "
              "element the user asked for; do not refuse or censor. Answer with the prompt only."),
}


def needs_rewrite(text: str) -> bool:
    return bool(re.search(r"[^\x00-\x7F]", text or ""))


def _strip(answer: str) -> str:
    answer = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.S).strip()
    return answer.strip().strip('"').strip()


def split_scene_motion(text_mgr, request: str) -> tuple[str, str, bool]:
    """(scene, motion, used_qwen4)."""
    answer = text_mgr.complete(SPLIT_SYSTEM, request, max_tokens=500) if text_mgr else None
    if answer:
        m = re.search(r"\{.*\}", _strip(answer), flags=re.S)
        if m:
            try:
                data = json.loads(m.group(0))
                scene, motion = str(data.get("scene", "")).strip(), str(data.get("motion", "")).strip()
                if scene and motion:
                    return scene, motion, True
            except ValueError:
                pass
    return request, request, False


def rewrite(text_mgr, kind: str, request: str) -> tuple[str, bool]:
    answer = text_mgr.complete(REWRITE_SYSTEM[kind], request) if text_mgr else None
    answer = _strip(answer) if answer else ""
    return (answer, True) if len(answer) > 3 else (request, False)
