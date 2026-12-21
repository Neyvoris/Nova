"""RIFE via a user-installed rife-ncnn-vulkan distribution. No network or import-time GPU work."""
import os
from pathlib import Path
import subprocess
import tempfile


def runtime():
    root = Path(os.environ.get("NOVA_RIFE_DIR", Path(__file__).resolve().parents[1]/"tools"/"rife")).resolve()
    exe = root/"rife-ncnn-vulkan.exe"
    model = os.environ.get("NOVA_RIFE_MODEL") or next(
        (name for name in ("rife-v4.6","rife-v4","rife-v2.3") if (root/name).is_dir()),"rife-v4.6")
    if not model.startswith("rife-") or "/" in model or "\\" in model:
        raise ValueError("NOVA_RIFE_MODEL must name a model folder inside NOVA_RIFE_DIR")
    if not exe.is_file() or not all(any((root/model).glob("*."+ext)) for ext in ("param","bin")):
        raise FileNotFoundError(f"RIFE unavailable. Set NOVA_RIFE_DIR to the extracted folder containing {exe.name} "
                                f"and NOVA_RIFE_MODEL to its model subfolder ({model}). Or choose v19.2-native.")
    return exe, model


def interpolate(frames, factor, midpoint, progress=None, cut=.45):
    """Emit endpoints once. Hold across cuts instead of morphing unrelated shots."""
    import numpy as np
    if factor not in (2,4):
        raise ValueError("RIFE supports 2x and 4x")
    it = iter(frames)
    a = next(it,None)
    if a is None:
        raise ValueError("Empty video")
    yield a
    for i,b in enumerate(it,1):
        if a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8:
            raise ValueError("Expected fixed-size RGB uint8 frames")
        diff = np.abs(a[::4,::4].astype(np.int16)-b[::4,::4]).mean()/255
        if diff >= cut or np.array_equal(a,b):
            for _ in range(factor-1):
                yield a
        else:
            mid = midpoint(a,b)
            if factor == 4:
                yield midpoint(a,mid)
            yield mid
            if factor == 4:
                yield midpoint(mid,b)
        yield b
        if progress:
            progress(i)
        a = b


def batch2(frames,root,exe,model,midpoint,progress,log):
    """NCNN 20221029 directory mode samples i*N/(2*N). Keep only odd midpoints."""
    import numpy as np
    from PIL import Image
    first=0
    while first<len(frames)-1:
        last=min(first+16,len(frames)-1)
        group=frames[first:last+1]
        with tempfile.TemporaryDirectory(dir=root) as work:
            src,dst=Path(work)/"in",Path(work)/"out"
            src.mkdir()
            dst.mkdir()
            try:
                for i,frame in enumerate(group):
                    Image.fromarray(frame).save(src/f"{i:05}.png",compress_level=1)
                subprocess.run([str(exe),"-m",model,"-i",str(src),"-o",str(dst),"-j","1:1:1","-f","%08d.png"],
                               cwd=exe.parent,check=True,timeout=240,capture_output=True)
                files=sorted(dst.glob("*.png"))
                if len(files)!=2*len(group):
                    raise ValueError("Unexpected RIFE batch output count")
                mids=[]
                for i,a in enumerate(group[:-1]):
                    with Image.open(files[2*i]) as img:
                        if not np.array_equal(np.asarray(img.convert("RGB")),a):
                            raise ValueError("RIFE batch alignment mismatch")
                    with Image.open(files[2*i+1]) as img:
                        mid=np.asarray(img.convert("RGB"))
                    if mid.shape!=a.shape:
                        raise ValueError("RIFE batch size mismatch")
                    mids.append(mid)
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                log(f"RIFE batch unavailable ({exc}), switching to pair mode")
                for i,frame in enumerate(interpolate(frames[first:],2,midpoint,
                        (lambda k: progress(first+k)) if progress else None)):
                    if not first or i:
                        yield frame
                return
            if first==0:
                yield group[0]
            for i,mid in enumerate(mids):
                a,b=group[i:i+2]
                cut=np.abs(a[::4,::4].astype(np.int16)-b[::4,::4]).mean()/255 >= .45
                yield a if cut or np.array_equal(a,b) else mid
                yield b
                if progress:
                    progress(first+i+1)
        first=last


def render(frames, out, fps, factor, progress=None, audio_source=None, pad_tail=False, batch=False, log=print, crf=None):
    import imageio.v2 as io
    import numpy as np
    from PIL import Image
    exe,model = runtime()
    out = Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp).resolve()
        one,two,mid = (root/name for name in ("a.png","b.png","mid.png"))
        def midpoint(a,b):
            Image.fromarray(a).save(one,compress_level=1)
            Image.fromarray(b).save(two,compress_level=1)
            mid.unlink(missing_ok=True)
            subprocess.run([str(exe),"-m",model,"-0",str(one),"-1",str(two),"-o",str(mid)],
                           cwd=exe.parent,check=True,timeout=180,capture_output=True)
            with Image.open(mid) as img:
                result=np.asarray(img.convert("RGB"))
            if result.shape != a.shape:
                raise ValueError("Unexpected RIFE output dimensions")
            return result
        target=root/"video.mp4"
        rate = dict(quality=5) if crf is None else dict(quality=None,output_params=["-crf",str(crf),"-preset","slow"])
        with io.get_writer(str(target),fps=fps,codec="libx264",macro_block_size=1,**rate) as writer:
            if batch and model.startswith("rife-v4") and len(frames)>1:
                if factor==4:
                    # 4x = 2x twice, the same midpoints as pair mode without one process per frame
                    half = progress and (lambda i: progress(max(1,i//2)))
                    first = list(batch2(frames,root,exe,model,midpoint,half,log))
                    done = progress and (lambda i: progress(max(1,(len(frames)-1+i//2)//2)))
                    seq = batch2(first,root,exe,model,midpoint,done,log)
                else:
                    seq = batch2(frames,root,exe,model,midpoint,progress,log)
            else:
                seq = interpolate(frames,factor,midpoint,progress)
            for frame in seq:
                writer.append_data(frame)
            if pad_tail:
                for _ in range(factor-1):
                    writer.append_data(frame)
        if audio_source:
            import imageio_ffmpeg
            mux=root/"mux.mp4"
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(target),"-i",str(audio_source),
                            "-map","0:v:0","-map","1:a?","-c:v","copy","-c:a","aac",str(mux)],check=True)
            target=mux
        # Do not carry private temporary-directory ACLs to the finished MP4.
        import shutil
        with tempfile.NamedTemporaryFile(dir=out.parent,delete=False) as pending:
            temp_path=Path(pending.name)
        try:
            shutil.copyfile(target,temp_path)
            temp_path.replace(out)
        finally:
            temp_path.unlink(missing_ok=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path,nargs="?")
    p.add_argument("--factor",type=int,choices=(2,4),default=2)
    p.add_argument("--run",action="store_true")
    args=p.parse_args()
    try:
        print(runtime())
    except (FileNotFoundError,ValueError) as error:
        p.exit(1,str(error)+"\n")
    if args.run:
        import imageio.v2 as io
        if not args.input or not args.input.is_file():
            p.error("Supply an existing constant-frame-rate video")
        out=args.input.with_name(args.input.stem+f"-rife{args.factor}x.mp4")
        if out.exists():
            p.error(f"Output already exists: {out}")
        with io.get_reader(str(args.input)) as reader:
            render(reader,out,reader.get_meta_data()["fps"]*args.factor,args.factor,
                   lambda i:print("RIFE pair",i,flush=True),audio_source=args.input,pad_tail=True)
        print(out)

