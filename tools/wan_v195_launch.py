"""Start one V19.5 run from the Nova-Video-V19.5-*.cmd files: checks RIFE, asks for picture/prompt when needed, asks
YES, runs tools/wan_bench.py (live dashboard: stage, elapsed, ETA, memory) and then the visual diagnostics.

  python tools\\wan_v195_launch.py quality|balanced|fast|compare [picture] [-- extra wan_video flags]

Default picture and prompt come from outputs/wan/inputs/default-image.txt and default-prompt.txt (private, local).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
NOVA = TOOLS.parent
INPUTS = NOVA / "outputs" / "wan" / "inputs"
ABOUT = {
    "quality": "QUALITY: exact dense attention, BF16, 65 generated frames, RIFE 2x to 129.\n"
               "The model generates 4 s of motion and RIFE stretches it to 8 s, so movement is at half speed.\n"
               "Type NATIVE instead of YES to generate all 129 frames: normal speed, no RIFE, about 3 times longer.",
    "balanced": "BALANCED: INT8 self-attention, exact cross-attention, BF16, 65 generated frames, RIFE 2x to 129.\n"
                "4 s of motion stretched to 8 s: movement is at half speed.",
    "fast": "FAST, REDUCED QUALITY: INT8 attention and FP8, only 33 generated frames, RIFE 4x to 129.\n"
            "Hands and quick motion can smear; the motion covers about 2 s of action stretched to 8 s.",
}
SETS = {
    "1": ("Short check 480x480x33, one change at a time (8 runs)", "12",
          "v19.5-ref,v19.5-ref-efficient,v19.5-only-fp8,v19.5-only-sage,v19.5-only-hybrid,v19.5-only-sparse,"
          "v19.5-only-distill,v19.5-audit"),
    "2": ("Frame study 640x640x129: 129 generated, 65 + RIFE 2x, 33 + RIFE 4x (3 runs)", "13",
          "v19.5-native,v19.5-rife2,v19.5-rife4"),
    "3": ("Full size 960x960x129: Quality, Balanced and Fast (3 long runs)", "11",
          "v19.5-quality,v19.5-balanced,v19.5-fast"),
    "4": ("Every frame generated, 720x720x129, no RIFE (1 long run)", "15", "v19.5-native"),
    "5": ("Second pass 480x480x33: latent precision and the checkpoint author's sampler (3 runs)", "12",
          "v19.5-ref,v19.5-only-bf16-latents,v19.5-only-sde"),
    "6": ("Does 960x960 fit right now, and how long is a step? (a few blocks, no video)", "", "probe"),
}


def rife_ready() -> bool:
    sys.path.insert(0, str(TOOLS))
    if (TOOLS / "rife" / "rife-ncnn-vulkan.exe").is_file():
        os.environ.setdefault("NOVA_RIFE_DIR", str(TOOLS / "rife"))
        os.environ.setdefault("NOVA_RIFE_MODEL", "rife-v4.6")
    import wan_interpolation

    try:
        wan_interpolation.runtime()
        return True
    except (FileNotFoundError, ValueError) as error:
        print(f"RIFE is not ready: {error}\nRun Nova-Video-RIFE-Setup.cmd first, then start this file again.")
        return False


def read(name: str) -> str:
    try:
        return (INPUTS / name).read_text(encoding="utf-8-sig").strip()
    except OSError:
        return ""


def main() -> int:
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    mode = argv[0] if argv else ""
    if mode not in (*ABOUT, "compare"):
        print(__doc__)
        return 1
    if mode == "compare":
        for key, (text, _, _) in SETS.items():
            print(f"  {key} = {text}")
        choice = input("Which comparison (Enter = quit): ").strip()
        if choice not in SETS:
            return 1
        text, case, engines = SETS[choice]
        if engines == "probe":
            return subprocess.call([sys.executable, str(TOOLS / "wan_fit_probe.py")], cwd=NOVA)
    else:
        text, case, engines = ABOUT[mode], "11", "v19.5-" + mode
    if not rife_ready():
        return 1
    given = argv[1] if len(argv) > 1 else ""
    image = given or read("default-image.txt") or input("Picture (drag it here): ").strip().strip('"')
    image = (NOVA / image).resolve()
    if not image.is_file():
        print(f"Picture not found: {image}")
        return 1
    prompt = "" if given else read("default-prompt.txt")
    while not prompt:
        prompt = input("Describe the motion: ").strip()
    print(f"\n{text}\nPicture: {image}\nPrompt: {prompt}\nThis is a long GPU run. Close games and other AI programs.")
    answer = input("Type YES to start: ").strip().upper()
    if mode == "quality" and answer == "NATIVE":
        answer, extra = "YES", ["--interpolate", "1", *extra]
    if answer != "YES":
        print("Cancelled.")
        return 1
    bench = NOVA / "outputs" / "wan" / "bench"
    started = time.time()
    code = subprocess.call([sys.executable, str(TOOLS / "wan_bench.py"), "--python", sys.executable, "--run",
                            "--cases", case, "--engines", engines, "--fps", "16", "--profile", "light",
                            "--seed", "2063618450", "--image", str(image), "--prompt", prompt, *extra], cwd=NOVA)
    done = [p for p in bench.glob("2*") if (p / "results.jsonl").is_file() and p.stat().st_ctime >= started - 5]
    if done:
        folder = max(done, key=lambda p: p.stat().st_ctime)
        subprocess.call([sys.executable, str(TOOLS / "wan_quality_report.py"), str(folder),
                         *(["--rife"] if mode != "compare" or choice == "2" else [])], cwd=NOVA)
        print(f"\nVideos, REPORT.md, QUALITY.md and picture sheets: {folder}")
    return code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        raise SystemExit(1)
