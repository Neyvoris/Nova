"""Latency round: bridge tests against fake_engine_r104.py (no model, no GPU).

Run: bench\\latency\\Run-Latency-Tests.cmd   (or python -I latency_test.py)
Starts the real chat\\nova_chat.py on port 18797 with a fake engine and a
temporary state folder; never touches chat\\states or a running Nova."""
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

N = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
PY = sys.executable
P = 18797
T = pathlib.Path(tempfile.mkdtemp(prefix="nova-latency-"))
ok = True
results = []


def check(name, value, detail=""):
    global ok
    ok &= bool(value)
    line = f"{'PASS' if value else 'FAIL'} {name}" + (f"  ({detail})" if detail else "")
    results.append(line)
    print(line, flush=True)


# ------------------------------------------------------------ unit tests
sys.path.insert(0, str(N / "chat"))
os.environ.setdefault("NOVA_CHAT_STATES", str(T / "unit-states"))
os.environ.setdefault("NOVA_METRICS_LOG", str(T / "unit-m.jsonl"))
os.environ.setdefault("NOVA_LIFECYCLE_LOG", str(T / "unit-life.log"))
import nova_chat as nc  # noqa: E402

lock = nc.EngineLock()
calls, order = [], []
lock.on_preempt = lambda waiter, holder: calls.append((waiter, holder))
lock.acquire(priority=nc.BACKGROUND)


def waiter(name, prio):
    lock.acquire(priority=prio)
    order.append(name)
    time.sleep(0.05)
    lock.release()


threads = [threading.Thread(target=waiter, args=("maint", nc.MAINTENANCE)),
           threading.Thread(target=waiter, args=("bg2", nc.BACKGROUND))]
for t in threads:
    t.start()
    time.sleep(0.05)
fg = threading.Thread(target=waiter, args=("fg", nc.INTERACTIVE))
fg.start()
time.sleep(0.4)
check("lock: an interactive waiter preempts a background holder once",
      calls == [(nc.INTERACTIVE, nc.BACKGROUND)], str(calls))
lock.release()
for t in threads + [fg]:
    t.join(5)
check("lock: interactive first, then background, then maintenance", order == ["fg", "bg2", "maint"], str(order))
check("lock: non-blocking acquire fails while held",
      lock.acquire(blocking=False) and not lock.acquire(blocking=False))
lock.release()
gone = False
lock.acquire()
try:
    lock.acquire(alive=lambda: False)
except nc.ClientGone:
    gone = True
lock.release()
check("lock: a waiter whose client left gives up", gone)

hermes_review = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"},
                 {"role": "assistant", "content": "hello"},
                 {"role": "user", "content": "Review the conversation above and consider saving to memory"},
                 {"role": "assistant", "content": "", "tool_calls": []}, {"role": "tool", "content": "ok"}]
check("priority: Hermes self-review is background (also after its tool calls)",
      nc.request_priority({}, {}, hermes_review) == nc.BACKGROUND)
check("priority: a normal message is interactive",
      nc.request_priority({}, {}, [{"role": "user", "content": "Hello"}]) == nc.INTERACTIVE)
check("priority: header and body override",
      nc.request_priority({"X-Nova-Priority": "background"}, {}, [{"role": "user", "content": "x"}]) == nc.BACKGROUND
      and nc.request_priority({}, {"nova_priority": "interactive"}, hermes_review) == nc.INTERACTIVE)

e = nc.Engine.__new__(nc.Engine)
e.im_end, e.newline = 248046, [198]
e.ckpts, e.ckpt_info = [], {}
text = "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
ids = [248045, 1, 2, 248046, 198, 248045, 3, 4, 248046, 198, 248045, 5]
e._on_ckpts("ckpts list=5:1,10:2,7:1 mib=128 taken=3 restored=0 failed=0 incremental_limit=242", text, ids)
check("checkpoints: positions map to turn ends; a mismatching one is dropped",
      [c["pos"] for c in e.ckpts] == [5, 10]
      and e.ckpts[0]["text"] == "<|im_start|>system\nS<|im_end|>\n" and e.ckpts[1]["ids"] == ids[:10],
      str([(c["pos"], c["text"][-12:]) for c in e.ckpts]))
check("checkpoints: best prefix of a new request",
      e._best_ckpt(text[:31] + "<|im_start|>user\nother") is not None
      and e._best_ckpt(text[:31] + "<|im_start|>user\nother")["pos"] == 5)

# ------------------------------------------------------------ bridge tests
fake = T / "fake.cmd"
fake.write_text(f'@"{PY}" -u "{HERE / "fake_engine_r104.py"}"\n')
hot = T / "hot-experts.bin"
hot.write_bytes(b"x")
base_env = dict(os.environ, NOVA_ENGINE=str(fake), NOVA_CHAT_PORT=str(P), NOVA_OPEN_MONITOR="0",
                NOVA_CHAT_STATES=str(T / "states"), NOVA_LIFECYCLE_LOG=str(T / "life.log"),
                NOVA_METRICS_LOG=str(T / "m.jsonl"), NOVA_HOT_EXPERTS=str(hot),
                NOVA_CHAT_SNAP_MIN="16", NOVA_CHECKPOINT_MIN="8", NOVA_FG_RETURN_DELAY="1.5",
                NOVA_CHAT_SNAP_IDLE="1000", NOVA_CHAT_WARMUP_MODE="auto", FAKE_LOAD_S="1.5")
for k in ("NOVA_CHAT_WARMUP",):
    base_env.pop(k, None)


def start(**extra):
    env = dict(base_env, **extra)
    f = open(T / "bridge.log", "ab")
    return subprocess.Popen([PY, "-I", "-u", str(N / "chat" / "nova_chat.py")], stdout=f, stderr=f, env=env,
                            creationflags=0x08000000)


def get(u):
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:{P}{u}", timeout=5))


def wait_port():
    for _ in range(200):
        try:
            socket.create_connection(("127.0.0.1", P), 0.2).close()
            return
        except OSError:
            time.sleep(0.05)
    raise SystemExit("bridge did not open its port:\n" + log()[-3000:])


def wait_phase(phase, timeout=20):
    seen = []
    end = time.time() + timeout
    while time.time() < end:
        try:
            h = get("/health")
            if not seen or seen[-1] != h.get("phase"):
                seen.append(h.get("phase"))
            if h.get("phase") == phase:
                return seen
        except OSError:
            pass
        time.sleep(0.02)
    return seen


def log():
    return (T / "bridge.log").read_text("utf-8", "replace")


def records():
    path = T / "m.jsonl"
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()] if path.exists() else []


def chat(messages, stream=True, max_tokens=64, temperature=0.7, headers=None, result=None):
    """-> dict(content, done, t_first_content, total); timings from send."""
    body = {"model": "x", "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "stream": stream}
    req = urllib.request.Request(f"http://127.0.0.1:{P}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", **(headers or {})})
    t0 = time.perf_counter()
    out = {"content": "", "done": False, "first": None, "status": 200}
    try:
        r = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as error:
        out.update(status=error.code, total=time.perf_counter() - t0)
        if result is not None:
            result.update(out)
        return out
    if not stream:
        data = json.load(r)
        out.update(content=data["choices"][0]["message"]["content"] or "", done=True,
                   total=time.perf_counter() - t0)
    else:
        try:
            for raw in r:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    out["done"] = True
                    break
                delta = json.loads(line[6:])["choices"][0]["delta"] if json.loads(line[6:])["choices"] else {}
                if delta.get("content"):
                    if out["first"] is None:
                        out["first"] = time.perf_counter() - t0
                    out["content"] += delta["content"]
        except (OSError, ValueError):
            pass
        out["total"] = time.perf_counter() - t0
    if result is not None:
        result.update(out)
    return out


SYSTEM = "You are Hermes, a helpful local agent. " + " ".join(f"Rule {i}: be precise and brief." for i in range(60))
main = [{"role": "system", "content": SYSTEM}]


def say(text, **kw):
    main.append({"role": "user", "content": text})
    r = chat(main, **kw)
    main.append({"role": "assistant", "content": r["content"]})
    return r, records()[-1] if records() else {}


# 1. cold start: the first greeting arrives while the engine still loads.
p = start()
wait_port()
h = get("/health")
check("cold: /health answers while loading, with a phase", h["status"] == "loading" and "phase" in h, str(h))
r, rec = say("Hello")
check("cold: first greeting waits for the engine instead of failing", r["done"] and r["content"] != "",
      f"{r['total']:.2f} s")
check("cold: record has wait_ready_ms and startup numbers",
      rec.get("cold") is True and rec.get("wait_ready_ms", 0) > 0 and "worker_startup_ms" in rec
      and "model_load_ms" in rec, json.dumps({k: rec.get(k) for k in (
          "cold", "wait_ready_ms", "worker_startup_ms", "model_load_ms", "cuda_initialization_ms")}))
need = ["request_received_ms", "request_queue_wait_ms", "prompt_render_ms", "tokenization_ms", "prefix_match_ms",
        "prefill_ms", "first_decode_ms", "first_token_ms", "first_visible_token_ms", "first_sse_content_ms",
        "total_request_ms"]
check("telemetry: latency fields in the request record", all(k in rec for k in need),
      "missing " + str([k for k in need if k not in rec]))
check("telemetry: first visible <= first SSE content <= total",
      rec.get("first_visible_token_ms", 1e9) <= rec.get("first_sse_content_ms", 0) <= rec.get("total_request_ms", 0))
wait_phase("ready")

# 2. second greeting: extends the cached chat, short prefill.
r, rec = say("How are you?")
check("second greeting: continues the cached chat", rec.get("reuse") == "extend" and rec.get("prefill_ms", 1e9) < 200,
      f"reuse={rec.get('reuse')} prefill_ms={rec.get('prefill_ms')}")

# 3. Hermes background review extends the chat; the next message comes back
# to the main chat through the in-engine checkpoint (no full re-read).
review = main + [{"role": "user", "content": "Review the conversation above and consider saving to memory."}]
r = chat(review)
rec = records()[-1]
check("background: self-review classified as background", rec.get("priority") == "background", rec.get("priority"))
r, rec = say("Tell me more.")
check("after background: back to the main chat via checkpoint, short prefill",
      rec.get("reuse") == "checkpoint" and rec.get("rewind", 0) > 0 and rec.get("prefill_ms", 1e9) < 300,
      f"reuse={rec.get('reuse')} rewind={rec.get('rewind')} prefill_ms={rec.get('prefill_ms')}")

# 4. preemption: a long background generation gives way to a user message.
bg = {}
th = threading.Thread(target=chat, args=(main + [{"role": "user", "content": "Review the conversation above."}],),
                      kwargs={"max_tokens": 400, "temperature": 0.701, "result": bg})
th.start()
time.sleep(0.8)
t0 = time.perf_counter()
r, rec = say("Quick question!")
fg_total = time.perf_counter() - t0
th.join(30)
check("preempt: the interactive request did not wait for the background one",
      r["done"] and fg_total < 2.0, f"{fg_total:.2f} s (background alone would take ~4 s)")
check("preempt: the background stream ended without [DONE]", bg.get("done") is False, str(bg.get("done")))
check("preempt: logged", "cancelling the background generation" in log())
check("preempt: record reason", any(x.get("reason") == "preempted" for x in records()))
check("preempt: the interactive request reused the main chat",
      rec.get("reuse") in ("extend", "checkpoint") and rec.get("prefill_ms", 1e9) < 300,
      f"reuse={rec.get('reuse')} prefill_ms={rec.get('prefill_ms')}")

# 5. identical retry of the last request: back to its checkpoint, not a reset.
main.pop()
r = chat(main)
rec = records()[-1]
main.append({"role": "assistant", "content": r["content"]})
check("retry: identical prompt goes back to a checkpoint",
      rec.get("reuse") == "checkpoint" and rec.get("prefill_ms", 1e9) < 300,
      f"reuse={rec.get('reuse')} prefill_ms={rec.get('prefill_ms')}")

# 6. after a background request, idle: the engine returns to the main chat and saves it.
chat(main + [{"role": "user", "content": "Review the conversation above."}])
time.sleep(4.5)
snaps = [json.loads(x.read_text("utf-8")) for x in (T / "states").glob("*.json")
         if x.name not in ("replies.json", "turns.json")]
mains = [s for s in snaps if not s.get("pin")]
check("idle: main chat saved (not the background branch)",
      "rewound to the checkpoint" in log() and mains and all(s.get("origin") == "interactive" for s in mains)
      and not any("Review the conversation above" in s["text"] for s in mains),
      f"{len(mains)} chat snapshots")

# 7. an unrelated short request resets the engine; the main chat comes back from disk.
chat([{"role": "system", "content": "Title generator."}, {"role": "user", "content": "Make a title"}],
     stream=False, max_tokens=4)
r, rec = say("Back to our chat.")
check("side request: main chat restored from its snapshot",
      rec.get("reuse") == "snapshot" and "snapshot_restore_ms" in rec,
      f"reuse={rec.get('reuse')} restore={rec.get('snapshot_restore_ms')}")

m = get("/metrics")
check("monitor: /metrics has timings, prepare, checkpoints, sequence",
      all(k in m for k in ("timings", "prepare", "checkpoints", "sequence")) and m["sequence"]["origin"] == "interactive")

# 8. restart: prepare restores the last chat in the background.
urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/nova/stop", b"{}"), timeout=10).read()
p.wait(20)
p = start(FAKE_LOAD_S="0.5")
wait_port()
phases = wait_phase("ready")
check("restart: phases loading -> restoring -> warming -> ready",
      phases[-1] == "ready" and "restoring" in phases or "warming" in phases, str(phases))
m = get("/metrics")
check("restart: prepare restored the most recent chat",
      m["prepare"].get("restore") == "ok" and m["prepare"].get("probe") in ("length", "stop"), json.dumps(m["prepare"]))
r, rec = say("Hi again")
check("restart: first message continues the restored chat (short prefill)",
      rec.get("reuse") == "extend" and rec.get("prefill_ms", 1e9) < 300,
      f"reuse={rec.get('reuse')} prefill_ms={rec.get('prefill_ms')} first_token_ms={rec.get('first_token_ms')}")
check("restart: first request carries startup numbers",
      rec.get("first_after_start") is True and "prepare_ms" in rec)

# 9. a request during the prepare step goes first.
urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/nova/stop", b"{}"), timeout=10).read()
p.wait(20)
p = start(FAKE_LOAD_S="0.3", NOVA_CHAT_WARMUP_MODE="legacy", NOVA_CHAT_WARMUP="600",
          NOVA_HOT_EXPERTS=str(T / "none.bin"), FAKE_TILE_S="1.0")
wait_port()
wait_phase("warming", 10)
t0 = time.perf_counter()
r = chat([{"role": "user", "content": "Hello"}])
during = time.perf_counter() - t0
check("prepare: a greeting during warm-up is answered at the next chunk, not after the warm-up",
      r["done"] and during < 4.0, f"{during:.2f} s: at most one 1 s chunk of waiting + its own 1 s prompt tile; the whole warm-up is ~10 s")
check("prepare: warm-up cancelled for the request", "interactive request waiting: cancelling the maintenance" in log())
r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/nova/prepare", b"{}"), timeout=5)
check("POST /nova/prepare accepted", json.load(r)["started"] is True)
time.sleep(0.5)
urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/nova/stop", b"{}"), timeout=10).read()
p.wait(20)

# 10. an r10.3 engine (no checkpoints): still correct.
p = start(FAKE_NO_CKPT="1", FAKE_LOAD_S="0.3")
wait_port()
wait_phase("ready", 10)
main[:] = [{"role": "system", "content": SYSTEM}]
for text in ("Hello", "Second"):
    r, rec = say(text)
chat(main + [{"role": "user", "content": "Review the conversation above."}])
r, rec = say("Third")
check("r10.3 engine: bridge works without checkpoints", r["done"] and rec.get("reuse") in ("snapshot", "none", "extend"),
      f"reuse={rec.get('reuse')}")
urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/nova/stop", b"{}"), timeout=10).read()
check("ordered stop", p.wait(20) == 0)
check("no traceback in the bridge log", "Traceback" not in log())

print("ALL PASS" if ok else "FAILED")
(HERE / "last-test-result.txt").write_text("\n".join(results + ["ALL PASS" if ok else "FAILED", f"log: {T}"]) + "\n",
                                          "utf-8")
if not ok:
    print(log()[-6000:])
sys.exit(0 if ok else 1)
