"""V19.2 model-free planning and opt-in temporal block attention."""
import argparse
import math


def native_frames(output, factor):
    if factor not in (1, 2, 4) or output < 1 or (output-1) % (4*factor):
        raise ValueError(f"Output frames must be {4*factor}k+1 for {factor}x (e.g. 81)")
    return (output-1)//factor + 1


def plan(w, h, output, factor=1, budget=6.44, fps=16):
    import wan_bench
    import wan_vram
    import wan_vae
    if min(w,h) < 16 or w%16 or h%16 or fps <= 0 or not 0 < budget <= 8:
        raise ValueError("Use positive multiples of 16, positive FPS and 0 < budget <= 8 GiB")
    f = native_frames(output, factor)
    vp = wan_vram.plan(w,h,f,budget_gb=budget)
    cost = wan_bench.estimate(w,h,f)
    tiles = {k:wan_vae.tile_plan(w,h,"measured",max(.1,budget-margin),kind=k).as_dict()
             for k,margin in (("encode",1.6),("decode",.5))}
    return dict(width=w,height=h,native_frames=f,output_frames=output,fps=fps,
                duration_s=round(output/fps,3),latent_grid=[(f-1)//4+1,h//16,w//16],
                vram=vp.as_dict(),headroom_gib=round(budget-vp.est_peak_gb,2),
                dense_cost=cost,vae=tiles)


def choose_backend(rows, tokens, queries, gpu, version):
    """Require matching geometry and a repeatable advantage over the cuDNN control."""
    times = {}
    for r in rows:
        mode = r.get("requested")
        if (mode not in ("cudnn","flash","efficient") or r.get("resolved") != mode or
                r.get("tokens") != tokens or r.get("queries") != queries or r.get("gpu") != gpu or
                r.get("torch_version") != version or r.get("reference") != "cudnn" or
                r.get("repeats",0)<3 or not r.get("cosine",0)>=.999 or
                not r.get("median_ms",0)>0 or (r.get("stats") or {}).get("fallback_calls")):
            continue
        times[mode] = r["median_ms"]
    if "cudnn" not in times:
        return None
    fastest = min(times,key=times.get)
    return fastest if times[fastest]<.95*times["cudnn"] else None


def bounds(start, end, total, plane, density, mode):
    """Contiguous whole latent frames, with an optional first-frame anchor.
    Query slices fit inside the selected window. No L x L matrix or mask.
    """
    if total%plane or not 0 <= start < end <= total or not 0 < density <= 1:
        raise ValueError("Invalid temporal window")
    count = total//plane
    first, last = start//plane, (end-1)//plane
    size = max(last-first+1,math.ceil(count*density))
    if size >= count:
        return [(0,total)]
    left = min(count-size,max(0,(first+last+1-size)//2))
    if mode == "sparse" and left and size > last-first+1:
        size -= 1
        left = min(count-size,max(1,(first+last+1-size)//2))
        return [(0,plane),(left*plane,(left+size)*plane)]
    return [(left*plane,(left+size)*plane)]


class Temporal:
    def __init__(self, mode, plane, density, log=print, dense_every=0):
        self.mode, self.plane, self.density = mode, plane, density
        self.log, self.dense_every = log, dense_every
        self.disabled = False
        self.stats = dict(mode=mode, target=density, selected_pairs=0, full_pairs=0, fallback=None)

    def call(self, attn, q, k, v, s, layer):
        n = k.shape[1]
        rows = q.shape[1]
        self.stats["full_pairs"] += rows*n
        if not self.disabled and not (self.dense_every and layer % self.dense_every == 0):
            try:
                ranges = bounds(s.start,s.stop,n,self.plane,self.density,self.mode)
                length = sum(b-a for a,b in ranges)
                if length < n:
                    out = self._run(attn,q,k,v,ranges)
                    if out.shape != q.shape:
                        raise ValueError("Invalid attention output shape")
                    self.stats["selected_pairs"] += rows*length
                    return out
            except (ValueError,RuntimeError) as exc:
                self.disabled = True
                self.stats["fallback"] = str(exc)[:240]
                self.log(f"Temporal attention disabled, retrying dense: {exc}")
        self.stats["selected_pairs"] += rows*n
        return attn(q,k,v)

    @staticmethod
    def _run(attn,q,k,v,ranges):
        import torch
        def select(x):
            parts = [x[:,a:b] for a,b in ranges]
            return parts[0] if len(parts)==1 else torch.cat(parts,dim=1)
        return attn(q,select(k),select(v))


if __name__ == "__main__":
    import json
    p=argparse.ArgumentParser()
    for name,value in (("width",960),("height",960),("frames",81),("fps",16),("factor",1)):
        p.add_argument("--"+name,type=int,default=value)
    p.add_argument("--budget",type=float,default=6.44)
    a=p.parse_args()
    print("ESTIMATE ONLY: 4 dense steps, denoise excludes loading, VAE and RIFE. No GPU probe.")
    print(json.dumps(plan(a.width,a.height,a.frames,a.factor,a.budget,a.fps),indent=2))

