"""Install (or remove) the Nova local media plugins in Hermes.

  python install_hermes.py            install / update
  python install_hermes.py --check    show what is installed and configured, change nothing
  python install_hermes.py --remove   remove the plugins and the config entries it added

Copies image_gen/nova-local and video_gen/nova-local (each with nova_client.py) into
%LOCALAPPDATA%\\hermes\\plugins, and edits config.yaml with ruamel round-trip (comments kept),
after saving a copy as config.yaml.before-nova-multimodal-<time>:
  plugins.enabled    += image_gen/nova-local, video_gen/nova-local
  image_gen.provider  = nova-local         video_gen.provider = nova-local
  timeouts.tools.sequential_call / concurrent_batch >= 7200 s (video jobs incl. model swaps)
  chat model          = Qwen4 via the controller http://127.0.0.1:18800/v1 (loads Qwen4 on demand and
                        unloads it after idle_unload_seconds); --keep-chat-model leaves it alone
Run with Hermes' own Python (Install-Nova-Hermes.cmd finds it), which has ruamel.yaml.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = Path(os.environ.get("HERMES_HOME") or Path(os.environ.get("LOCALAPPDATA", "")) / "hermes")
KEYS = ["image_gen/nova-local", "video_gen/nova-local"]
TOOL_TIMEOUT = 7200
CHAT_URL = "http://127.0.0.1:18800/v1"   # controller pass-through: loads Qwen4 on demand, unloads it when idle
CHAT_MODEL = "qwen4-35b-a3b-q8"


def load(path: Path):
    from ruamel.yaml import YAML

    y = YAML()
    y.preserve_quotes = True
    y.width = 4096
    y.indent(mapping=2, sequence=4, offset=2)  # Hermes' own list style, so only our keys change
    with path.open(encoding="utf-8") as f:
        return y, y.load(f)


def section(doc, key):
    from ruamel.yaml.comments import CommentedMap

    if not isinstance(doc.get(key), dict):
        doc[key] = CommentedMap()
    return doc[key]


def configure_chat(doc) -> list[str]:
    """Hermes' chat model -> Qwen4 through the controller (same Nova provider entry, new URL)."""
    changes = []
    prov = section(section(doc, "providers"), "nova-local")
    wanted = {"name": "Nova Qwen4-35B-A3B Q8 (local)", "base_url": CHAT_URL, "model": CHAT_MODEL,
              "api_mode": "chat_completions", "context_length": 65536}
    for k, v in wanted.items():
        if prov.get(k) != v:
            changes.append(f"providers.nova-local.{k}: {prov.get(k)!r} -> {v!r}")
            prov[k] = v
    model = section(doc, "model")
    for k, v in {"provider": "nova-local", "default": CHAT_MODEL, "base_url": CHAT_URL,
                 "context_length": 65536}.items():
        if model.get(k) != v:
            changes.append(f"model.{k}: {model.get(k)!r} -> {v!r}")
            model[k] = v
    return changes


def configure(doc, remove=False) -> list[str]:
    changes = []
    plugins = section(doc, "plugins")
    enabled = plugins.get("enabled")
    if enabled is None:
        from ruamel.yaml.comments import CommentedSeq

        enabled = plugins["enabled"] = CommentedSeq()
    for key in KEYS:
        if remove and key in enabled:
            enabled.remove(key)
            changes.append(f"plugins.enabled -= {key}")
        elif not remove and key not in enabled:
            enabled.append(key)
            changes.append(f"plugins.enabled += {key}")
    for kind in ("image_gen", "video_gen"):
        sec = section(doc, kind)
        if remove:
            if sec.get("provider") == "nova-local":
                del sec["provider"]
                changes.append(f"{kind}.provider removed")
            if not sec:
                del doc[kind]
        elif sec.get("provider") != "nova-local":
            changes.append(f"{kind}.provider: {sec.get('provider')!r} -> 'nova-local'")
            sec["provider"] = "nova-local"
    if remove and not enabled:
        del plugins["enabled"]
    if not remove:
        tools = section(section(doc, "timeouts"), "tools")
        for key in ("sequential_call", "concurrent_batch"):
            cur = tools.get(key)
            if not isinstance(cur, (int, float)) or 0 < cur < TOOL_TIMEOUT:
                tools[key] = TOOL_TIMEOUT
                changes.append(f"timeouts.tools.{key}: {cur!r} -> {TOOL_TIMEOUT}")
    return changes


def copy_plugins(remove=False) -> list[str]:
    done = []
    for key in KEYS:
        dest = HOME / "plugins" / key
        if remove:
            if dest.exists():
                shutil.rmtree(dest)
                done.append(f"removed {dest}")
            continue
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("__init__.py", "plugin.yaml"):
            shutil.copy2(HERE / key / name, dest / name)
        shutil.copy2(HERE / "nova_client.py", dest / "nova_client.py")
        done.append(f"copied {dest}")
    return done


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--remove", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--keep-chat-model", action="store_true",
                    help="leave Hermes' chat model as it is (default: Qwen4 through the controller)")
    ap.add_argument("--config", default=str(HOME / "config.yaml"))
    a = ap.parse_args(argv)
    cfg = Path(a.config)
    if not cfg.is_file():
        sys.exit(f"Hermes config not found: {cfg}")
    y, doc = load(cfg)
    if a.check:
        for key in KEYS:
            print(f"{key}: files {'present' if (HOME / 'plugins' / key / '__init__.py').is_file() else 'missing'}, "
                  f"enabled {key in ((doc.get('plugins') or {}).get('enabled') or [])}")
        for kind in ("image_gen", "video_gen"):
            print(f"{kind}.provider = {(doc.get(kind) or {}).get('provider')!r}")
        print("timeouts.tools =", dict(((doc.get("timeouts") or {}).get("tools") or {})))
        m = doc.get("model") or {}
        print(f"chat model = {m.get('provider')!r} {m.get('default')!r} at {m.get('base_url')!r}")
        return 0
    changes = configure(doc, remove=a.remove)
    if not a.remove and not a.keep_chat_model:
        changes += configure_chat(doc)
    if changes:
        backup = cfg.with_name(f"config.yaml.before-nova-multimodal-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(cfg, backup)
        tmp = cfg.with_suffix(".yaml.nova-tmp")
        with tmp.open("w", encoding="utf-8") as f:
            y.dump(doc, f)
        load(tmp)  # must parse again before it replaces the real file
        try:
            os.replace(tmp, cfg)
        except PermissionError:
            tmp.unlink(missing_ok=True)
            sys.exit("Hermes has config.yaml open. Close Hermes completely (also from the tray), then run this "
                     "again. Nothing was changed.")
        print(f"Backup: {backup}")
    for line in copy_plugins(remove=a.remove) + changes:
        print(" ", line)
    print("Done. Restart Hermes so it loads the plugins." if not a.remove else "Removed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
