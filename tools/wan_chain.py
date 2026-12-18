"""Text -> Qwen Image first frame -> Wan 2.2 I2V A14B Uncensored video.

Stdlib only: each model stage runs in its own uv process, so Qwen Image's
memory is fully returned to Windows before the Wan experts are loaded.

  uv run --no-project --python 3.12 tools/wan_chain.py            (asks for prompts)
  uv run --no-project --python 3.12 tools/wan_chain.py --pick      (animate an existing image)
  ... --scene "..." --motion "..." --seed 7 --frames 49 -- [extra wan_video.py flags]
"""
from prompt_input import ask, write_temp
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

NOVA = Path(__file__).resolve().parents[1]
TOOLS = NOVA / "tools"
UV = ["uv", "run", "--no-project", "--python", "3.12", "--script"]


def pick_image() -> str:
    return subprocess.check_output([
        "powershell.exe", "-NoProfile", "-STA", "-Command",
        r"""
        Add-Type -AssemblyName System.Windows.Forms
        $d = New-Object System.Windows.Forms.OpenFileDialog
        $d.Filter = 'Images|*.jpg;*.jpeg;*.png;*.webp'
        if ($d.ShowDialog() -eq 'OK') { [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); [Console]::Write($d.FileName) }
        """], encoding="utf-8").strip()


def nova_running() -> bool:
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq nova_serve.exe"], capture_output=True, text=True).stdout
    return "nova_serve.exe" in out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pick", action="store_true", help="choose an existing image instead of Qwen Image")
    p.add_argument("--image")
    p.add_argument("--scene", help="Qwen Image prompt for the first frame")
    p.add_argument("--motion", help="Wan prompt (what happens in the clip)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--frames", type=int, default=81)
    a, extra = p.parse_known_args()
    extra = [x for x in extra if x != "--"]

    if nova_running():
        sys.exit("Stop Nova first: the chat model and Wan cannot share 8 GB VRAM / 24 GB RAM.")
    env = dict(os.environ, UV_CACHE_DIR=os.environ.get("UV_CACHE_DIR", str(NOVA / ".omni-cache")), WAN_NO_OPEN="")
    image = a.image or (pick_image() if a.pick else None)
    if a.pick and not image:
        return
    if not image:
        scene = a.scene or ask("First frame (Qwen Image prompt)")
        if not scene:
            return
        motion = a.motion or ask("Motion (Wan prompt, Enter = same as scene)") or scene
        image = str(NOVA / "outputs" / "wan" / f"frame-{time.strftime('%Y%m%d-%H%M%S')}-s{a.seed}.png")
        print("\n=== Stage 1/2: Qwen Image first frame ===", flush=True)
        scene_file = write_temp(scene, NOVA / "outputs" / "wan" / "prompts", Path(image).stem + "-scene.txt")
        subprocess.run([*UV, str(TOOLS / "qwen_frame.py"), "--prompt-file", str(scene_file), "--width", str(a.width),
                        "--height", str(a.height), "--seed", str(a.seed), "--out", image], check=True, env=env)
    else:
        motion = a.motion or ask("Motion (Wan prompt)")
    print("\n=== Stage 2/2: Wan 2.2 I2V A14B Uncensored ===", flush=True)
    motion_file = write_temp(motion, NOVA / "outputs" / "wan" / "prompts", Path(image).stem + "-motion.txt")
    subprocess.run([*UV, str(TOOLS / "wan_video.py"), "--image", image, "--prompt-file", str(motion_file),
                    "--width", str(a.width), "--height", str(a.height), "--frames", str(a.frames),
                    "--seed", str(a.seed), *extra], check=True, env=env)


if __name__ == "__main__":
    main()
