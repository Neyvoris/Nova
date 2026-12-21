"""Install the pinned official portable distribution into a new local directory."""
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from wan_interpolation import runtime

url = "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-windows.zip"
dest = Path(__file__).resolve().parent/"rife"

def install():
    if dest.exists():
        raise ValueError(f"Existing directory left unchanged: {dest}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp)/"rife.zip"
        if len(sys.argv)>1:
            path=Path(sys.argv[1])
        else:
            print("Downloading",url,flush=True)
            with urllib.request.urlopen(url,timeout=30) as src,path.open("wb") as out:
                shutil.copyfileobj(src,out)
        with zipfile.ZipFile(path) as z:
            folder=Path(tmp)/"extracted"
            if sum(i.file_size for i in z.infolist())>1024**3:
                raise ValueError("Unexpected archive size")
            z.extractall(folder)
        exe, = folder.rglob("rife-ncnn-vulkan.exe")
        if not any(list(d.glob("*.param")) and list(d.glob("*.bin")) for d in exe.parent.glob("rife-*") if d.is_dir()):
            raise ValueError("Model missing")
        # Create files under tools so they inherit project access, not private temp ACLs.
        shutil.copytree(exe.parent,dest,copy_function=shutil.copyfile)
        print(runtime())

if __name__=="__main__":
    try:
        install()
    except Exception as e:
        sys.exit(f"{e}\nDownload manually: {url}\nPass the ZIP to Nova-Video-960-Sage-RIFE.cmd")
