"""Long prompts for the console launchers (stdlib only).

A CMD window takes one typed line; a pasted multi-line prompt (e.g. from ChatGPT) gets split at
the first line break. ask() therefore also accepts:
  C or V         -> the whole clipboard, any length, line breaks kept
  a .txt path    -> that file's text (drag the file into the window, it pastes its path)
  anything else  -> the typed line itself
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def clipboard() -> str:
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                          "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-Clipboard -Raw"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    return (out.stdout or "").strip()


def from_answer(answer: str) -> str:
    a = answer.strip()
    if a.lower() in ("c", "v", "с", "в"):  # Latin or Cyrillic keyboard layout
        text = clipboard()
        if not text:
            print("The clipboard has no text.")
        return text
    path = Path(a.strip('"'))
    if a and path.suffix.lower() in (".txt", ".md") and path.is_file():
        return path.read_text(encoding="utf-8-sig").strip()
    return a


def ask(label: str) -> str:
    print(f"{label}\n  Type it, or press C + Enter to use the clipboard (long ChatGPT prompts),"
          f"\n  or drag a .txt file here and press Enter.")
    text = from_answer(input("> "))
    if text:
        words = len(text.split())
        preview = text if len(text) <= 160 else text[:157] + "..."
        print(f"Prompt ({len(text)} characters, {words} words): {preview}")
    return text


def write_temp(text: str, folder: Path, name: str) -> Path:
    """Hand a long prompt to another process as a file instead of a command-line argument."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


if __name__ == "__main__":
    print(repr(ask(sys.argv[1] if len(sys.argv) > 1 else "Prompt")))
