"""Closes the console window of a bridge (fake engine) and shows what its log says."""
import subprocess,sys,os,time,ctypes,tempfile,pathlib,urllib.request
from ctypes import wintypes as w
PY=os.environ.get("NOVA_PYTHON") or sys.executable; N=str(pathlib.Path(__file__).resolve().parents[2])
u=ctypes.windll.user32; CB=ctypes.WINFUNCTYPE(ctypes.c_int,w.HWND,w.LPARAM)
for name,script,port in (("OLD",r"chat\nova_chat.pre-audit-2026-12-17.py",18801),("NEW",r"chat\nova_chat.py",18802)):
    T=pathlib.Path(tempfile.mkdtemp(prefix="nova-close-")); title=f"novaclose{port}"
    (T/"fake.cmd").write_text(f'@"{PY}" -u "{N}\\bench\\r10fix\\fake_engine.py"\n')
    (T/"run.cmd").write_text(f'@title {title}\n@"{PY}" -I -u "{N}\\{script}" >> "{T}\\b.log" 2>&1\n')
    env=dict(os.environ,NOVA_ENGINE=str(T/"fake.cmd"),NOVA_CHAT_PORT=str(port),NOVA_OPEN_MONITOR="0",NOVA_CHAT_STATES=str(T/"s"),NOVA_LIFECYCLE_LOG=str(T/"life.log"),NOVA_METRICS_LOG=str(T/"m"),NOVA_CHAT_WARMUP="0")
    si=subprocess.STARTUPINFO(); si.dwFlags=1; si.wShowWindow=7
    p=subprocess.Popen(["conhost.exe","cmd.exe","/c",str(T/"run.cmd")],env=env,startupinfo=si)
    time.sleep(4); hit=[]
    def f(h,_):
        b=ctypes.create_unicode_buffer(200); u.GetWindowTextW(h,b,200)
        if title in b.value: hit.append(h)
        return 1
    u.EnumWindows(CB(f),0); [u.PostMessageW(h,0x10,0,0) for h in hit]; time.sleep(3)
    print("==",name,"windows closed:",len(hit)); print((T/"b.log").read_text("utf-8","replace"))
