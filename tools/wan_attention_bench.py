"""V19.2 diagnostic. Only --run creates CUDA tensors. No Wan weights."""
import argparse
import json
from pathlib import Path
import statistics
import time


def measure(n, chunk, modes, repeats):
    import torch
    import wan_attention
    rows=[]
    # Only one reference chunk and one candidate output are held on device.
    kv = [torch.randn((1,n,40,128),device="cuda",dtype=torch.bfloat16) for _ in range(2)]
    q = torch.randn((1,min(chunk,n),40,128),device="cuda",dtype=torch.bfloat16)
    ref = None
    for mode in modes:
        result = dict(tokens=n, queries=q.shape[1], requested=mode, repeats=repeats,
                      gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__))
        try:
            attention = wan_attention.Attention(mode,allow_approximate=True,fallback=False)
            attention.setup(q.device)
            times=[]
            for i in range(repeats+1):
                torch.cuda.reset_peak_memory_stats()
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                out=attention(q,*kv)
                end.record()
                end.synchronize()
                if i:
                    times.append(start.elapsed_time(end))
                peak=torch.cuda.max_memory_allocated()/2**30
                if i < repeats:
                    del out
            if not torch.isfinite(out).all():
                raise ValueError("Nonfinite output")
            sample=out[:,::16].float().flatten().cpu()
            if ref is None:
                ref=(mode,sample)
            result.update(resolved=attention.resolved,median_ms=statistics.median(times),
                          reference=ref[0],cosine=float(torch.nn.functional.cosine_similarity(sample,ref[1],dim=0)),
                          peak_alloc_gib=peak,stats=attention.stats)
            del out
        except (RuntimeError,ValueError,ImportError,NotImplementedError) as exc:
            result["error"]=str(exc)[:350]
        rows.append(result)
        print(json.dumps(result,default=str),flush=True)
        torch.cuda.empty_cache()
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens",nargs="+",type=int,default=[11700,20280,32000,39600,48000,75600])
    p.add_argument("--chunk",type=int,default=16384)
    p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--modes",nargs="+",choices=["cudnn","efficient","sage","flash"],default=["cudnn","efficient","sage","flash"])
    p.add_argument("--run",action="store_true")
    a=p.parse_args()
    if not 1<=a.chunk<=16384 or min(a.tokens)<1 or max(a.tokens)>75600 or a.repeat<1:
        p.error("Invalid chunk, sequence length or repeat count")
    print("Chunk microbenchmark; no full attention matrix.",vars(a))
    if a.run:
        import torch
        torch.manual_seed(42)
        target=Path(__file__).resolve().parents[1]/"outputs/wan/attention"/(time.strftime("%Y%m%d-%H%M%S")+".json")
        target.parent.mkdir(parents=True,exist_ok=True)
        rows=[]
        with torch.inference_mode():
            for n in a.tokens:
                if torch.cuda.mem_get_info()[0] < 2**30*2 + (n*2+a.chunk*4)*40*128*2:
                    rows.append(dict(tokens=n,error="insufficient physical headroom"))
                else:
                    rows.extend(measure(n,a.chunk,a.modes,a.repeat))
                target.write_text(json.dumps(rows,indent=2,default=str),encoding="utf-8")
        print(target)
        if not any("median_ms" in row for row in rows):
            raise SystemExit("No backend completed")

