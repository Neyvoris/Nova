"""Bridge tests against fake_engine.py: no model, no GPU."""
import subprocess,sys,os,time,json,socket,urllib.request,tempfile,pathlib,threading,struct
N=pathlib.Path(__file__).resolve().parents[2]; T=pathlib.Path(tempfile.mkdtemp(prefix="nova-bridge-")); P=18799
PY=os.environ.get("NOVA_PYTHON") or sys.executable
fake=T/"fake.cmd"; fake.write_text(f'@"{PY}" -u "{N}\\bench\\r10fix\\fake_engine.py"\n')
env=dict(os.environ,NOVA_ENGINE=str(fake),NOVA_CHAT_PORT=str(P),NOVA_OPEN_MONITOR="0",NOVA_CHAT_STATES=str(T/"states"),NOVA_LIFECYCLE_LOG=str(T/"life.log"),NOVA_METRICS_LOG=str(T/"m.jsonl"),NOVA_CHAT_WARMUP="0")
def start():
    f=open(T/"bridge.log","ab"); p=subprocess.Popen([PY,"-I","-u",str(N/"chat/nova_chat.py")],stdout=f,stderr=f,env=env,creationflags=0x08000000)
    for _ in range(100):
        try:
            if get("/health")["status"]=="ready": return p
        except OSError: pass
        time.sleep(.1)
    raise SystemExit("not ready "+(T/"bridge.log").read_text("utf-8"))
def get(u): return json.load(urllib.request.urlopen(f"http://127.0.0.1:{P}{u}",timeout=5))
def post(u,b,h={}): return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}{u}",json.dumps(b).encode(),{"Content-Type":"application/json",**h}),timeout=30)
def msg(n,**k): return dict(messages=[{"role":"user","content":"hi"}],max_tokens=n,**k)
def drop(path,b,rst):
    s=socket.create_connection(("127.0.0.1",P)); d=json.dumps(b).encode()
    s.sendall(f"POST {path} HTTP/1.0\r\nContent-Length: {len(d)}\r\n\r\n".encode()+d); time.sleep(.6)
    if rst: s.setsockopt(socket.SOL_SOCKET,socket.SO_LINGER,struct.pack("hh",1,0))
    s.close()
log=lambda:(T/"bridge.log").read_text("utf-8"); life=lambda:(T/"life.log").read_text("utf-8")
ok=True
def check(name,v):
    global ok; ok&=bool(v); print("PASS" if v else "FAIL",name,flush=True)
p=start()
check("plain answer",json.load(post("/v1/chat/completions",msg(20)))["usage"]["completion_tokens"]==20)
for i,(path,b,rst) in enumerate([("/v1/chat/completions",msg(3000,stream=True),1),("/v1/chat/completions",msg(3000),1),("/v1/chat/completions",msg(3000,stream=True),0),("/nova/chat",msg(3000),1)]):
    drop(path,b,rst); t=time.time(); r=json.load(post("/v1/chat/completions",msg(10)))
    check(f"disconnect {i}: cancelled, next request correct in {time.time()-t:.1f}s",time.time()-t<5 and r["usage"]["completion_tokens"]==10)
check("one cancel per disconnect",log().count("fake: cancel received")==4)
for _ in range(20):
    s=socket.create_connection(("127.0.0.1",P)); s.sendall(b"GET /metrics HTTP/1.0\r\n\r\n"); s.setsockopt(socket.SOL_SOCKET,socket.SO_LINGER,struct.pack("hh",1,0)); s.close()
time.sleep(.5); check("no traceback after aborted GETs","Traceback" not in log())
r=[None]*4
def w(i): r[i]=json.load(post("/v1/chat/completions",msg(10+i)))["usage"]["completion_tokens"]
ts=[threading.Thread(target=w,args=(i,)) for i in range(4)]; [t.start() for t in ts]; [t.join() for t in ts]
check("4 parallel requests, no mixing",r==[10,11,12,13])
q=subprocess.run([PY,"-I",str(N/"chat/nova_chat.py")],env=env,capture_output=True,text=True,encoding="utf-8",timeout=20)
check("second bridge refused",q.returncode==1)
try: post("/v1/chat/completions",msg(77))
except Exception as e: check("engine crash gives HTTP error, bridge lives",getattr(e,"code",0)==503)
check("exit code logged","code 5" in life())
for _ in range(100):
    if get("/health")["status"]=="ready": break
    time.sleep(.1)
check("engine restarted",json.load(post("/v1/chat/completions",msg(5)))["usage"]["completion_tokens"]==5)
try: post("/nova/stop",{}, {"Origin":"http://x"}); check("stop from a web page refused",0)
except Exception as e: check("stop from a web page refused",getattr(e,"code",0)==403)
post("/nova/stop",{}).read(); check("ordered stop, code 0",p.wait(15)==0 and "shutdown: stop request" in life())
p=start(); check("clean stop not reported as kill","WITHOUT" not in life()); p.kill(); p.wait(); time.sleep(1)
p=start(); check("killed bridge reported at next start","WITHOUT a shutdown record" in life()); post("/nova/stop",{}).read(); p.wait(15)
print("ALL PASS" if ok else "FAILED"); print(life()); ok or print(log()[-3000:])
