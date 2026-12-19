"""Drives nova_serve.exe directly (same env as chat/nova_chat.py) and records the
engine's own numbers plus wall-clock token times. One engine at a time.
usage: serve_bench.py <config[,config]> <scenario[,scenario]> [--reps N] [--new N] [--tag T] [--exe path] [--env K=V]
       [--order fixed|rotate|reverse|"a,b,c/c,b,a"] [--fresh] [--diag]
       serve_bench.py --cmd [configs] [scenarios] [reps] [new] [options]   (Nova-Benchmark.cmd)
Round 10.3: --order changes the scenario order per repetition (rotate: rep r starts at scenario r),
--fresh starts a clean engine for every scenario, --diag writes the top-2 logit margin of every
token (NOVA_DIAG_MARGIN_FILE) and reports where answers of the same scenario part ways.
A summary (medians, token-weighted speed, controller and memory fields, identity) goes to summary.txt."""
import sys, os, json, time, subprocess, threading, argparse, ctypes, hashlib, shutil
from pathlib import Path
N = Path(__file__).resolve().parents[2]; D = N/"bench"/"data"; H = Path(__file__).resolve().parent
def _nova_models_dir():
    """Models folder: NOVA_MODELS_DIR, else "models_dir" in nova.config.json
    (written by Install-Nova.cmd), else <repo>\\models."""
    import json as _json, os as _os
    from pathlib import Path as _Path
    env = _os.environ.get("NOVA_MODELS_DIR")
    if env:
        return _Path(env)
    repo = _Path(__file__).resolve().parents[2]
    try:
        cfg = _json.loads((repo / "nova.config.json").read_text(encoding="utf-8-sig"))
        if cfg.get("models_dir"):
            return _Path(cfg["models_dir"])
    except (OSError, ValueError):
        pass
    return repo / "models"

MODEL = os.environ.get("NOVA_MODEL") or str(_nova_models_dir() / "Qwen4-35B-A3B-Uncensored" / "Qwen4-35B-A3B-Uncensored-Q8_0.gguf")
EX = r"release\examples\nova_serve.exe"
R9 = dict(NOVA_R9="1", NOVA_ADAPTIVE_CACHE="1", NOVA_VRAM_LENDING="1", NOVA_ADAPTIVE_PREFETCH="1", NOVA_PREFETCH_AHEAD="2")
R10 = dict(R9, NOVA_RAM_SHADOW_POLICY="auto", NOVA_INCREMENTAL_PREFILL="256", NOVA_BATCH_VERIFY="1", NOVA_SMALL_BATCH="1",
           NOVA_DFLASH_MODEL=os.environ.get("NOVA_DFLASH_MODEL") or str(_nova_models_dir() / "Qwen4-35B-A3B-Dflash2" / "model.safetensors"))
DF = dict(NOVA_SPECULATIVE="1", NOVA_SPEC_MODE="dflash", NOVA_SPEC_LENGTH="7", NOVA_SPEC_ADAPTIVE="1", NOVA_DFLASH_Q8="1")
AU = dict(DF, NOVA_SPEC_MODE="auto", NOVA_PROMPT_LOOKUP="1")
CFG = {
  # Public build (tools\build-engine.ps1 -> target\engine): current source = Round 11-15.
  "off": ("engine", dict(R10, NOVA_SPEC_MODE="off", NOVA_INCREMENTAL_PREFILL="auto")),
  "dflash": ("engine", dict(R10, **DF, NOVA_INCREMENTAL_PREFILL="auto")),
  "auto": ("engine", dict(R10, **AU, NOVA_INCREMENTAL_PREFILL="auto")),
  # Historical configs below need their own target\engine-* builds.
  "r9": ("engine-r9", R9),
  "r10-off": ("engine-r10-1", dict(R10, NOVA_SPEC_MODE="off")),
  "r10-dflash": ("engine-r10-1", dict(R10, **DF)),
  "r10-auto": ("engine-r10-1", dict(R10, **AU)),
  "fix-off": ("engine-r10-2", dict(R10, NOVA_SPEC_MODE="off")),
  "fix-dflash": ("engine-r10-2", dict(R10, **DF)),
  "fix-auto": ("engine-r10-2", dict(R10, **AU)),
  # Round 10.3: new controller, committed-lane expert statistics, telemetry.
  "r103-off": ("engine-r10-3", dict(R10, NOVA_SPEC_MODE="off")),
  "r103-dflash": ("engine-r10-3", dict(R10, **DF)),
  "r103-auto": ("engine-r10-3", dict(R10, **AU)),
  # Ablation: the Round 10.3 controller with Round 10.2 expert statistics.
  "r103-auto-oldstats": ("engine-r10-3", dict(R10, **AU, NOVA_SPEC_COMMIT_STATS="0")),
  # Round 11-15 (engine-r15): prompt checkpoints, multi-point snapshots,
  # per-piece short-path prefill, adaptive short-prompt threshold.
  "r15-off": ("engine", dict(R10, NOVA_SPEC_MODE="off", NOVA_INCREMENTAL_PREFILL="auto")),
  "r15-dflash": ("engine", dict(R10, **DF, NOVA_INCREMENTAL_PREFILL="auto")),
  "r15-auto": ("engine", dict(R10, **AU, NOVA_INCREMENTAL_PREFILL="auto")),
  # Ablations: Round 11/12 switches off (should match r103-off within noise).
  "r15-off-nopiece": ("engine", dict(R10, NOVA_SPEC_MODE="off", NOVA_INCREMENTAL_PREFILL="auto",
                                         NOVA_PREFILL_PIECEWISE="0", NOVA_PROMPT_CHECKPOINT="0")),
}
TEXT = {
  "chat": "Привет! Расскажи простыми словами, как работает холодильник и почему его нельзя ставить рядом с плитой.",
  "code": "Write a complete Rust implementation of an LRU cache with generic keys and values, using a HashMap and an index-based doubly linked list. Include get, put, remove, len, an iterator, and unit tests. Only code.",
  "cpp": "Write a C++20 thread pool class with a bounded queue, futures, exceptions propagated to the caller, graceful shutdown, and a small main() that demonstrates it. Only code.",
  "reason": "Three friends split a bill. Anna paid twice as much as Boris, Boris paid 15 less than Clara, and together they paid 285. Work through the solution step by step, verify it, then generalise to arbitrary total T and difference d, and discuss when the answer is non-negative and integral.",
}
def tok():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(N/"chat"/"tokenizer.json"))
def ids_text(t, s, system="You are Nova, a local assistant."):
    return t.encode(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think></think>", add_special_tokens=False).ids
def ids_file(name): return [int(x) for x in (D/name).read_text("utf-8-sig").split()]
def free_mb():
    class M(ctypes.Structure): _fields_=[("l",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in "tp ap tf af tv av ae".split()]
    m=M(); m.l=ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.ap>>20
def vram_mb():
    try: return int(subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout)
    except Exception: return -1
class Eng:
    def __init__(s, exe, env, log, context=131072):
        e={k:v for k,v in os.environ.items() if not k.startswith("NOVA_")}
        e.update(NOVA_CUDA_BUDGET_MIB="6400",NOVA_VRAM_VICTIM="4",NOVA_RELEASE_PREFILL_VRAM="1",NOVA_PARALLEL_ATTENTION="1",NOVA_PARALLEL_OUTPUT="1",NOVA_GROUPED_PREFILL="1",NOVA_BATCHED_PREFILL="1")
        hot=log.with_suffix(".hot.bin"); shutil.copy(D/"hot-experts.copy.bin",hot); e["NOVA_HOT_EXPERTS"]=str(hot)
        e.update(env); e["PATH"]=r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin;"+e["PATH"]
        s.err=open(log,"w",encoding="utf-8"); s.hot=hot
        s.p=subprocess.Popen([str(exe),MODEL,str(context),"512"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=s.err,env=e,cwd=str(N),text=True,bufsize=1,creationflags=0x08000000)
        s.ready=None
        for l in s.p.stdout:
            if l.startswith("ready"): s.ready=l.strip(); break
        if not s.ready: raise RuntimeError("engine did not start, see "+str(log))
    def cmd(s, line):
        s.p.stdin.write(line+"\n"); s.p.stdin.flush(); toks=[]; tt=[]; pf=None
        for l in s.p.stdout:
            l=l.strip()
            if l.startswith("tok "): toks.append(int(l[4:])); tt.append(time.perf_counter())
            elif l.startswith(("done","err")): return l,toks,tt
        raise RuntimeError(f"engine exited code {s.p.wait()}")
    def gen(s, ids, n, temp=0):
        t0=time.perf_counter(); l,toks,tt=s.cmd(f"gen {n} {temp} "+" ".join(map(str,ids)))
        if l.startswith("err"): raise RuntimeError(l)
        f=dict(p.split("=",1) for p in l.split()[2:] if "=" in p); f["reason"]=l.split()[1]
        f["ttft_ms"]=(tt[0]-t0)*1e3 if tt else -1; f["toks"]=toks
        gaps=sorted((b-a)*1e3 for a,b in zip(tt,tt[1:])); f["gap"]=[gaps[min(len(gaps)-1,int(len(gaps)*q))] if gaps else 0 for q in (.5,.95,.99)]
        return f
    def quit(s):
        try: s.p.stdin.write("quit\n"); s.p.stdin.flush(); s.p.wait(60)
        except Exception: s.p.kill()
        s.err.close(); s.hot.unlink(missing_ok=True); return s.p.returncode
def show(cfg,sc,f):
    g=int(f["generated"]); ms=float(f["decode_ms"]); tps=(g-1)*1000/ms if ms else 0
    new=int(f["prompt"])-int(f["reused"]); pf=float(f["prefill_ms"])
    k=lambda a,d="-":f.get(a,d)
    print(f"{cfg:11} {sc:8} n={g:4} {tps:6.2f} tok/s | prefill {new:6} tok {new*1000/pf if pf else 0:7.1f}/s ttft {f['ttft_ms']:7.0f} | gap p50/95/99 {f['gap'][0]:.0f}/{f['gap'][1]:.0f}/{f['gap'][2]:.0f} | gpu/ram/ssd {k('gpu_expert_pct')}/{k('ram_expert_pct')}/{k('ssd_expert_pct')} rd {k('ssd_read_mib')}M | spec p={k('spec_passes')} acc={k('spec_accept_rate')} t/p={k('spec_tokens_per_pass')} pass={k('spec_pass_ms')} single={k('spec_single_ms')} draft={k('spec_dflash_draft_ms')} hist={k('spec_lanes_hist')} | {hashlib.md5(str(f['toks']).encode()).hexdigest()[:6]}",flush=True)
    return tps
def orders(scs, mode, reps):
    """Scenario order of each repetition."""
    if "/" in mode or "," in mode:
        lists=[m.split(",") for m in mode.split("/")]
        return [lists[r%len(lists)] for r in range(reps)]
    out=[]
    for r in range(reps):
        if mode=="rotate": out.append(scs[r%len(scs):]+scs[:r%len(scs)])
        elif mode=="reverse": out.append(scs[::-1] if r%2 else list(scs))
        else: out.append(list(scs))
    return out
def last_json_line(path):
    try:
        with open(path,encoding="utf-8") as f: lines=[l for l in f if l.strip()]
        return json.loads(lines[-1]) if lines else None
    except (OSError, ValueError): return None
def summary(rows, run):
    import statistics as st
    out=[]
    def p(*a): out.append(" ".join(str(x) for x in a))
    p("run", run.name, "rows", len(rows))
    p("== tok/s: median (min..max) per scenario and config; ms/token = decode_ms/(generated-1)")
    for sc in dict.fromkeys(r["sc"] for r in rows):
        for c in dict.fromkeys(r["cfg"] for r in rows):
            v=[r["tps"] for r in rows if r["sc"]==sc and r["cfg"]==c]
            if v: p(f"  {sc:8} {c:20} {st.median(v):6.2f}  ({min(v):.2f}..{max(v):.2f}) n={len(v)}")
    p("== whole run per config (all tokens / all decode time)")
    for c in dict.fromkeys(r["cfg"] for r in rows):
        R=[r for r in rows if r["cfg"]==c]; tok=sum(int(r["generated"])-1 for r in R); ms=sum(float(r["decode_ms"]) for r in R)
        p(f"  {c:20} {tok*1000/ms if ms else 0:6.2f} tok/s over {len(R)} requests")
    keys=["spec_coverage","spec_meas_ms_tok","spec_plain_ms_tok","spec_pred_ms_tok","spec_speedup","spec_tokens_per_pass","spec_accept_rate",
          "spec_forced_plain","spec_skipped_drafts","spec_flips","ctl_single_ms","ctl_single_local","ctl_dflash_on","ctl_dflash_pauses","ctl_switches",
          "ctl_decision","ctl_reason","gpu_expert_pct","gpu_expert_lane_pct","ssd_expert_pct","hot_uploads","hot_evictions","spec_dropped_lane_uses",
          "prefetch_useful_pct","diag_min_margin","diag_low_margin"]
    p("== per request (fields missing in older engines show -)")
    for r in rows:
        p(f"  {r['cfg']:20} {r['sc']:8} rep{r['rep']} {r['tps']:6.2f} tok/s  "+" ".join(f"{k}={r.get(k,'-')}" for k in keys))
    p("== answers: identical token sequences per scenario")
    for sc in dict.fromkeys(r["sc"] for r in rows):
        R=[r for r in rows if r["sc"]==sc]; groups={}
        for r in R: groups.setdefault(tuple(r["toks"]),[]).append(f"{r['cfg']}-{r['rep']}")
        p(f"  {sc}: {len(groups)} variant(s)")
        g=list(groups)
        for i,t in enumerate(g): p(f"    v{i}: {len(t)} tokens: {', '.join(groups[t])}")
        for i in range(1,len(g)):
            a,b=g[0],g[i]; n=min(len(a),len(b)); d=next((k for k in range(n) if a[k]!=b[k]),n)
            line=f"    v0 vs v{i}: first difference at token {d}"
            for t,name in ((a,"v0"),(b,f"v{i}")):
                r=next(r for r in R if tuple(r["toks"])==t)
                m=r.get("margin")
                if m and d<len(m): line+=f"; {name} margin there {m[d]:.4f} (runner-up {r['second'][d]})"
            p(line)
    text="\n".join(out); (run/"summary.txt").write_text(text+"\n",encoding="utf-8"); print(text)
def cmd_args(argv):
    """Nova-Benchmark.cmd: [configs] [scenarios] [reps] [new] then options."""
    pos=[]
    while argv and not argv[0].startswith("--") and len(pos)<4: pos.append(argv.pop(0))
    d=["r103-off,r103-dflash,r103-auto","code,chat,cpp","3","512"]
    pos+=d[len(pos):]
    if "--order" not in argv: argv=argv+["--order","rotate"]
    return [pos[0],pos[1],"--reps",pos[2],"--new",pos[3],"--tag","mark"]+argv
def main():
    argv=sys.argv[1:]
    if argv and argv[0]=="--cmd": argv=cmd_args(argv[1:])
    a=argparse.ArgumentParser(); a.add_argument("cfgs"); a.add_argument("scs"); a.add_argument("--reps",type=int,default=1); a.add_argument("--new",type=int,default=256)
    a.add_argument("--tag",default=""); a.add_argument("--env",action="append",default=[]); a.add_argument("--exe"); a.add_argument("--temp",type=int,default=0)
    a.add_argument("--order",default="fixed"); a.add_argument("--fresh",action="store_true"); a.add_argument("--diag",action="store_true")
    o=a.parse_args(argv)
    for c in o.cfgs.split(","):
        if c not in CFG: sys.exit(f"unknown config {c}; known: {', '.join(CFG)}")
        exe=Path(o.exe) if o.exe else N/"target"/CFG[c][0]/EX
        if not exe.exists(): sys.exit(f"{c}: {exe} is not built")
    scs=o.scs.split(","); t=tok(); run=H/"runs"/(time.strftime("%m%d-%H%M%S")+("-"+o.tag if o.tag else "")); run.mkdir(parents=True)
    extra=dict(x.split("=",1) for x in o.env); warm=ids_file("ctx4k_prompt.ids")[:1500]; rows=[]
    plan=orders(scs,o.order,o.reps)
    (run/"plan.json").write_text(json.dumps({"argv":sys.argv[1:],"configs":o.cfgs.split(","),"orders":plan,"fresh":o.fresh,"diag":o.diag,"new":o.new,"env":extra},indent=1),encoding="utf-8")
    for rep in range(o.reps):
        for c in o.cfgs.split(","):
            d,env=CFG[c]; exe=Path(o.exe) if o.exe else N/"target"/d/EX
            groups=[[sc] for sc in plan[rep]] if o.fresh else [plan[rep]]
            for gi,group in enumerate(groups):
                name=f"{c}-{rep}"+(f"-{group[0]}" if o.fresh else "")
                env2=dict(env,**extra)
                if o.diag: env2["NOVA_DIAG_MARGIN_FILE"]=str(run/(name+".margins.jsonl"))
                print(f"== rep {rep+1} {c} {'/'.join(group)} free RAM {free_mb()} MB, VRAM used {vram_mb()} MB",flush=True)
                t0=time.time(); E=Eng(exe,env2,run/f"{name}.log"); print(E.ready, f"load {time.time()-t0:.1f}s",flush=True)
                try:
                    E.gen(warm,8)
                    for pos,sc in enumerate(group):
                        n=o.new
                        ids=ids_file(sc+"_prompt.ids") if (D/(sc+"_prompt.ids")).exists() else ids_text(t,TEXT[sc])
                        f=E.gen(ids,n,o.temp); f["cfg"]=c; f["sc"]=sc; f["rep"]=rep; f["order"]=",".join(plan[rep]); f["position"]=pos if not o.fresh else 0
                        f["fresh"]=o.fresh; f["free_mb"]=free_mb(); f["vram_mb"]=vram_mb(); f["tps"]=show(c,sc,f)
                        if o.diag:
                            m=last_json_line(env2["NOVA_DIAG_MARGIN_FILE"])
                            if m: f["margin"]=m.get("margin"); f["second"]=m.get("second")
                        rows.append(f)
                        with open(run/"rows.jsonl","a",encoding="utf-8") as w: w.write(json.dumps(f)+"\n")
                finally: print("exit",E.quit(),flush=True)
    summary(rows, run)
    print(run)
if __name__=="__main__": main()
