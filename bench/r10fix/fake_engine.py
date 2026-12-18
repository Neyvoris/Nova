"""Stand-in for nova_serve.exe (no model): tests the chat bridge only."""
import sys, threading, queue, time, os
q=queue.Queue(); st={"read":0,"cancel":0}
def rd():
    for l in sys.stdin:
        l=l.strip()
        if l=="cancel": st["cancel"]=st["read"]; print("fake: cancel received",file=sys.stderr,flush=True); continue
        n=0
        if l.startswith("gen "): st["read"]+=1; n=st["read"]
        q.put((l,n))
    q.put(("quit",0))
threading.Thread(target=rd,daemon=True).start()
def out(s): sys.stdout.write(s+"\n"); sys.stdout.flush()
out("ready cuda=false context=8192 engine=fake cancel=1 spec=off")
while True:
    l,n=q.get()
    if l=="quit": print("fake: quit",file=sys.stderr,flush=True); sys.exit(0)
    if l.startswith("save "): open(l[5:],"w").write("x"); out("done save tokens=1 bytes=1 ms=1"); continue
    if not l.startswith("gen "): out("err ?"); continue
    p=l.split(); new=int(p[1]); ids=p[3:]
    if new==77: print("fake: crash",file=sys.stderr,flush=True); os._exit(5)
    out(f"prefill_start prompt={len(ids)} reused=0"); out("prefill_end prefill_ms=5"); g=0; why="length"
    while g<new:
        if st["cancel"]>=n: why="cancel"; break
        out(f"tok {1000+g%50}"); g+=1; time.sleep(0.02)
    out(f"done {why} prompt={len(ids)} reused=0 prefill_ms=5 generated={g} decode_ms={g*20}")
