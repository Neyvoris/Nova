"""Persistent index of generated media, so later requests can say "the last image",
"img-0007" or pass a path, and Hermes/Qwen4 can refer back to earlier results."""
from __future__ import annotations

import base64
import json
import re
import shutil
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXT = {".mp4", ".webm", ".mov", ".mkv"}
LAST_WORDS = {
    "image": {"last", "last_image", "last-image", "previous", "previous image", "latest image", "последнее",
              "последнее изображение", "предыдущее", "предыдущее изображение", "последняя картинка"},
    "video": {"last_video", "last-video", "previous video", "latest video", "последнее видео", "предыдущее видео"},
}


class MediaStore:
    def __init__(self, root: Path):
        self.root = root
        self.index_path = root / "media.jsonl"
        self.inputs = root / "inputs"
        self.lock = threading.Lock()
        self.items: list[dict] = []
        root.mkdir(parents=True, exist_ok=True)
        if self.index_path.is_file():
            for line in self.index_path.read_text(encoding="utf-8").splitlines():
                try:
                    self.items.append(json.loads(line))
                except ValueError:
                    pass

    def _next_id(self, kind: str) -> str:
        prefix = "img" if kind == "image" else "vid"
        n = sum(1 for m in self.items if m["id"].startswith(prefix)) + 1
        return f"{prefix}-{n:04d}"

    def add(self, path: str, kind: str, *, prompt: str = "", job: str = "", parents=(), meta=None) -> dict:
        with self.lock:
            item = {"id": self._next_id(kind), "kind": kind, "path": str(Path(path).resolve()),
                    "prompt": prompt, "job": job, "parents": list(parents), "created": time.time(),
                    "meta": meta or {}}
            self.items.append(item)
            with self.index_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            return item

    def get(self, media_id: str) -> dict | None:
        for m in reversed(self.items):
            if m["id"] == media_id:
                return m
        return None

    def latest(self, kind: str | None = None) -> dict | None:
        for m in reversed(self.items):
            if (kind is None or m["kind"] == kind) and Path(m["path"]).is_file():
                return m
        return None

    def list(self, kind: str | None = None, limit: int = 20) -> list[dict]:
        found = [m for m in reversed(self.items) if kind in (None, m["kind"])]
        return found[:limit]

    def resolve(self, ref: str, want: str = "image") -> tuple[str, str | None]:
        """Turn a reference into a local file path. Returns (path, media_id or None).
        Accepts: media ids (img-0003), 'last' words, local paths, file:// URLs, data: URIs, http(s) URLs."""
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError("empty media reference")
        r = ref.strip()
        low = r.lower()
        if low.startswith("nova:"):
            r = r[5:]
            low = r.lower()
        if low in LAST_WORDS["image"] or low in LAST_WORDS["video"]:
            kind = "video" if low in LAST_WORDS["video"] else want
            m = self.latest(kind)
            if not m:
                raise ValueError(f"no earlier {kind} to use")
            return m["path"], m["id"]
        if re.fullmatch(r"(img|vid)-\d{4,}", low):
            m = self.get(low)
            if not m:
                raise ValueError(f"unknown media id {r}")
            return m["path"], m["id"]
        if low.startswith("file://"):
            r = urllib.parse.unquote(urllib.parse.urlparse(r).path.lstrip("/"))
        if low.startswith("data:"):
            header, data = r.split(",", 1)
            ext = ".png" if "png" in header else ".jpg"
            return self._save_input(base64.b64decode(data), ext), None
        if low.startswith(("http://", "https://")):
            with urllib.request.urlopen(r, timeout=60) as resp:
                raw = resp.read(50 * 2 ** 20 + 1)
            if len(raw) > 50 * 2 ** 20:
                raise ValueError("input file larger than 50 MB")
            ext = Path(urllib.parse.urlparse(r).path).suffix.lower() or ".png"
            return self._save_input(raw, ext), None
        p = Path(r).expanduser()
        if not p.is_file():
            raise ValueError(f"file not found: {r}")
        for m in reversed(self.items):
            if Path(m["path"]) == p.resolve():
                return str(p.resolve()), m["id"]
        return str(p.resolve()), None

    def _save_input(self, raw: bytes, ext: str) -> str:
        self.inputs.mkdir(parents=True, exist_ok=True)
        path = self.inputs / f"input-{time.strftime('%Y%m%d-%H%M%S')}-{len(raw) % 99991:05d}{ext}"
        path.write_bytes(raw)
        return str(path)

    def import_file(self, src: str, kind: str, dest_dir: Path, **kw) -> dict:
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / Path(src).name
        if Path(src).resolve() != dest.resolve():
            shutil.copy2(src, dest)
        return self.add(str(dest), kind, **kw)
