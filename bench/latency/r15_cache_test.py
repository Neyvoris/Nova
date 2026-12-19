"""Round 11 (exact context cache): bridge tests against fake_engine_r15.py.
No model, no GPU. Starts the real chat\\nova_chat.py on port 18796 with a fake
engine and a temporary state folder; never touches chat\\states or a running Nova.

Run: bench\\latency\\Run-R15-Cache-Tests.cmd   (or python -I r15_cache_test.py)

Covered: exact prefix reuse, the 2026-12-19 incident (a side request between
two Hermes turns, then the last assistant turn sent back in another form),
multi-point snapshot load, changed system prompt, changed tools, conversation
switching A/B/A, background isolation, invalid snapshot rejection, an engine
without points (r10.3/r10.4 behaviour), assistant-turn miss diagnostics."""
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

N = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
PY = sys.executable
P = 18796
T = pathlib.Path(tempfile.mkdtemp(prefix="nova-r15-cache-"))
ok = True
results = []


def check(name, value, detail=""):
    global ok
    ok &= bool(value)
    line = f"{'PASS' if value else 'FAIL'} {name}" + (f"  ({detail})" if detail else "")
    results.append(line)
    print(line, flush=True)


# ------------------------------------------------------------ unit tests (no engine)
sys.path.insert(0, str(N / "chat"))
os.environ.setdefault("NOVA_CHAT_STATES", str(T / "unit-states"))
os.environ.setdefault("NOVA_METRICS_LOG", str(T / "unit-m.jsonl"))
os.environ.setdefault("NOVA_LIFECYCLE_LOG", str(T / "unit-life.log"))
import nova_chat as nc  # noqa: E402

e = nc.Engine.__new__(nc.Engine)
e.engine_info = {"snap_points": "4", "ckpt": "1"}
e.snaps = {
    "a": {"text": "SYS|U1|A1|U2|A2-sampled", "ids": list(range(24)),
          "points": [{"pos": 4, "chars": 4, "n": 4}, {"pos": 13, "chars": 13, "n": 13}]},
    "b": {"text": "SYS|", "ids": list(range(4))},
    "c": {"text": "OTHER", "ids": list(range(5)), "points": [{"pos": 2, "chars": 2, "n": 2}]},
}
req = "SYS|U1|A1|U2|A2-client|U3"
cands = e._snapshot_candidates(req)
best = max(cands, key=lambda c: (c[0], c[2] is None))
check("candidates: longest exact point wins over a shorter whole snapshot",
      best[1] == "a" and best[2] == 13 and best[3] == 13, str(sorted(cands)))
check("candidates: points that are not a prefix are never offered",
      all(req.startswith(e.snaps[c[1]]["text"][:c[3]]) for c in cands) and not any(c[1] == "c" for c in cands))
e.engine_info = {"snap_points": "0", "ckpt": "1"}
check("candidates: an engine without points gets whole snapshots only",
      all(c[2] is None for c in e._snapshot_candidates(req)))
e.engine_info = {"snap_points": "4", "ckpt": "1"}
e.last_text, e.last_ids = "SYS|U1|A1|", list(range(10))
e.ckpts = [{"pos": 4, "text": "SYS|", "ids": list(range(4))},
           {"pos": 7, "text": "SYS|U1|", "ids": [0, 1, 2, 3, 4, 5, 99]}]   # ids do not match: dropped
check("save: only points that map exactly are recorded",
      e._snapshot_points("4,7,9") == [{"pos": 4, "chars": 4, "n": 4}], str(e._snapshot_points("4,7,9")))

# assistant-turn miss diagnostics
logged = []
nc_log = nc.log
nc.log = lambda *a: logged.append(" ".join(map(str, a)))
e.raw_turns = {}
call = {"type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "a.txt", "body": "x y"})}}
key_loose = nc.loose_turn_key("Done. Opening the file", [call])
e.raw_turns[key_loose] = "</think>Done. Opening the file<tool_call>..."
changed = {"type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "a.txt", "body": "[omitted]"})}}
e._explain_turn_miss("Done. Opening the file", [changed], {"role": "assistant", "content": "x", "tool_calls": [changed],
                                                           "reasoning_content": "r"})
nc.log = nc_log
check("diagnostics: a re-serialised tool call is named in the log",
      logged and "write_file.body" in logged[0] and "reasoning_content" in logged[0], logged[:1])

# Round 15.2 response modes and Round 15.3 engine profile (units)
check("modes: an explicit client choice always wins",
      nc.apply_mode("fast", True, True) is True and nc.apply_mode("deep", False, True) is False)
check("modes: fast = no hidden reasoning, deep = reasoning, balanced = bridge default",
      nc.apply_mode("fast", True, False) is False and nc.apply_mode("deep", False, False) is True
      and nc.apply_mode("balanced", False, False) is False)
nc.MODE_FILE = T / "unit-mode.json"
nc.save_mode("deep")
check("modes: the user's choice is kept on disk", nc.load_mode() == "deep")
try:
    nc.save_mode("turbo")
    bad_mode = False
except ValueError:
    bad_mode = True
check("modes: unknown modes are refused", bad_mode and nc.load_mode() == "deep")
nc.PROFILE_FILE = T / "unit-profile.json"
logged.clear()
nc.log = lambda *a: logged.append(" ".join(map(str, a)))
nc.record_engine_profile({"engine": "r15", "spec_mode": "off"}, {"NOVA_CHECKPOINTS": "4"})
nc.record_engine_profile({"engine": "r15", "spec_mode": "off"}, {"NOVA_CHECKPOINTS": "4"})
same = list(logged)
nc.record_engine_profile({"engine": "r10.3", "spec_mode": "auto"}, {"NOVA_CHECKPOINTS": "0"})
nc.log = nc_log
check("profile: a restart with the same build and switches is quiet; a change is logged",
      not same and logged and "engine_version" in logged[-1] and "NOVA_CHECKPOINTS=4->0" in logged[-1], logged[-1:])

# ------------------------------------------------------------ bridge tests
fake = T / "fake.cmd"
fake.write_text(f'@"{PY}" -u "{HERE / "fake_engine_r15.py"}"\n')
hot = T / "hot-experts.bin"
hot.write_bytes(b"x")
base_env = dict(os.environ, NOVA_ENGINE=str(fake), NOVA_CHAT_PORT=str(P), NOVA_OPEN_MONITOR="0",
                NOVA_CHAT_STATES=str(T / "states"), NOVA_LIFECYCLE_LOG=str(T / "life.log"),
                NOVA_METRICS_LOG=str(T / "m.jsonl"), NOVA_HOT_EXPERTS=str(hot),
                NOVA_CHAT_SNAP_MIN="16", NOVA_CHECKPOINT_MIN="8", NOVA_PROMPT_CHECKPOINT_MIN="8",
                NOVA_FG_RETURN_DELAY="1000", NOVA_CHAT_SNAP_IDLE="1000", NOVA_CHAT_WARMUP_MODE="off",
                FAKE_LOAD_S="0.3", FAKE_CHUNK="64", FAKE_TILE_S="0.05")
base_env.pop("NOVA_CHAT_WARMUP", None)


def start(**extra):
    env = dict(base_env, **extra)
    f = open(T / "bridge.log", "ab")
    return subprocess.Popen([PY, "-I", "-u", str(N / "chat" / "nova_chat.py")], stdout=f, stderr=f, env=env,
                            creationflags=0x08000000)


def get(u):
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:{P}{u}", timeout=5))


def wait_ready(timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        try:
            socket.create_connection(("127.0.0.1", P), 0.2).close()
            if get("/health").get("phase") == "ready":
                return True
        except OSError:
            pass
        time.sleep(0.05)
    raise SystemExit("bridge not ready:\n" + log()[-3000:])


def stop(p):
    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/nova/stop", b"{}"), timeout=10).read()
    return p.wait(20)


def log():
    path = T / "bridge.log"
    return path.read_text("utf-8", "replace") if path.exists() else ""


def records():
    path = T / "m.jsonl"
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()] if path.exists() else []


def chat(messages, tools=None, max_tokens=8):
    body = {"model": "x", "messages": messages, "max_tokens": max_tokens, "temperature": 0.7, "stream": False}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(f"http://127.0.0.1:{P}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    data = json.load(urllib.request.urlopen(req, timeout=60))
    return data["choices"][0]["message"], records()[-1]


HERMES = "You are Hermes Agent. " + " ".join(f"Rule {i}: think, then act with tools." for i in range(80))
TOOLS = [{"type": "function", "function": {"name": n, "description": f"tool {n}",
                                           "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}}
         for n in ("read_file", "write_file", "terminal")]
chat_a = [{"role": "system", "content": HERMES}]


def turn(history, text, tools=TOOLS):
    history.append({"role": "user", "content": text})
    msg, rec = chat(history, tools)
    history.append({"role": "assistant", "content": msg.get("content") or ""})
    return rec


p = start()
wait_ready()
# 1. a long agent chat, turn by turn: each turn continues the cached prefix.
for i in range(4):
    rec = turn(chat_a, f"Step {i}: " + "context " * 120)
check("exact prefix: later turns extend the cached chat", rec.get("reuse") == "extend",
      f"reuse={rec.get('reuse')} new={rec.get('tokens_new_bridge')}")
check("prompt checkpoint: the engine keeps a checkpoint at the end of the last user turn",
      rec.get("assistant_turns", 0) >= 3, json.dumps({k: rec.get(k) for k in ("assistant_turns", "assistant_raw_hits")}))

# Round 15.2: the response mode is a stored user choice, applied per request.
r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/nova/mode", json.dumps({"mode": "fast"}).encode(),
                                                  {"Content-Type": "application/json"}), timeout=5)
check("mode: POST /nova/mode stores it", json.load(r)["mode"] == "fast" and get("/nova/mode")["mode"] == "fast")
probe, rec = chat([{"role": "system", "content": "Short."}, {"role": "user", "content": "Hi"}])
check("mode: fast requests run without hidden reasoning and say so in the record",
      rec.get("response_mode") == "fast" and rec.get("thinking") is False, f"{rec.get('response_mode')} {rec.get('thinking')}")
urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/nova/mode", json.dumps({"mode": "balanced"}).encode(),
                                              {"Content-Type": "application/json"}), timeout=5).read()
rec = turn(chat_a, "One more step: " + "context " * 20)

# 2. the incident: a side request with another system prompt (Nova vision),
# then Hermes sends the last assistant turn back in another form.
chat([{"role": "system", "content": "Ты Nova, локальный ассистент."}, {"role": "user", "content": "Опиши картинку"}])
saved = [json.loads(x.read_text("utf-8")) for x in (T / "states").glob("*.json")
         if x.name not in ("replies.json", "turns.json")]
big = max(saved, key=lambda s: len(s["ids"])) if saved else {}
check("side request: the agent chat was saved with points", bool(big.get("points")),
      f"points={[pt['pos'] for pt in big.get('points', [])]} tokens={len(big.get('ids', []))}")
chat_a[-1]["content"] = chat_a[-1]["content"] + " (edited by the client)"
rec = turn(chat_a, "Next step: " + "more " * 30)
check("incident: the re-rendered last reply costs only that reply, not a re-read from the system prompt",
      rec.get("reuse") == "snapshot_point" and rec.get("tokens_new_bridge", 1e9) < 120,
      f"reuse={rec.get('reuse')} new={rec.get('tokens_new_bridge')} prompt={rec.get('prompt_tokens')} "
      f"cached={rec.get('cached_tokens')}")
check("incident: the point load is logged", "(point " in log())

# 3. changed system prompt: the new system turn is read in full (then kept
# as its own checkpoint); nothing of the other chat is reused.
before = log().count("system checkpoint:")
other = [{"role": "system", "content": HERMES + " Extra rule."}]
rec = turn(other, "Hello")
check("changed system prompt: its system turn is read in full, nothing else reused",
      log().count("system checkpoint:") == before + 1 and rec.get("reuse") == "none",
      f"reuse={rec.get('reuse')} cached={rec.get('cached_tokens')} (= its own fresh system turn)")

# 4. changed tools (same system text): the tool block is part of the system turn.
before = log().count("system checkpoint:")
rec = turn([{"role": "system", "content": HERMES}], "Hi", tools=TOOLS[:2])
check("changed tools: the system turn is read again (exact prefixes only)",
      log().count("system checkpoint:") == before + 1 and "tool_count" in log(),
      f"cached={rec.get('cached_tokens')} prompt={rec.get('prompt_tokens')}")

# 5. conversation switching A -> B -> A: A comes back from its snapshot (or a point).
chat_b = [{"role": "system", "content": HERMES}]
for i in range(2):
    turn(chat_b, f"B{i}: " + "other words " * 60)
rec = turn(chat_a, "Back in A")
check("switch: chat A continues from its saved state, not from the system prompt",
      rec.get("reuse") in ("snapshot", "snapshot_point", "checkpoint") and rec.get("tokens_new_bridge", 1e9) < 60,
      f"reuse={rec.get('reuse')} new={rec.get('tokens_new_bridge')}")

# 6. background isolation: Hermes self-review never becomes the saved main chat.
chat(chat_a + [{"role": "user", "content": "Review the conversation above and save memories."}], TOOLS)
rec = turn(chat_a, "Continue A")
check("background: the main chat continues through its checkpoint",
      rec.get("reuse") in ("checkpoint", "snapshot", "snapshot_point") and rec.get("tokens_new_bridge", 1e9) < 60,
      f"reuse={rec.get('reuse')} new={rec.get('tokens_new_bridge')}")
check("background: no snapshot holds the self-review",
      not any("Review the conversation above" in json.loads(x.read_text("utf-8")).get("text", "")
              for x in (T / "states").glob("*.json") if x.name not in ("replies.json", "turns.json")))
code = stop(p)
check("ordered stop", code == 0)

# 7. invalid snapshot rejection: a damaged file is refused and dropped, the request is still answered.
p = start(FAKE_CORRUPT_LOAD=".state")
wait_ready()
rec = turn(chat_a, "After a restart")
check("invalid snapshot: refused, dropped, full read instead",
      rec.get("reuse") == "none" and "snapshot load failed" in log(), f"reuse={rec.get('reuse')}")
stop(p)

# 8. an engine without points or checkpoints (r10.3): whole snapshots only, still correct.
p = start(FAKE_NO_CKPT="1")
wait_ready()
side = [{"role": "system", "content": "Title generator."}, {"role": "user", "content": "Title?"}]
chat_c = [{"role": "system", "content": HERMES}]
for i in range(2):
    turn(chat_c, f"C{i}: " + "words " * 80)
chat(side)
rec = turn(chat_c, "C again")
check("r10.3 engine: the chat comes back from its whole snapshot",
      rec.get("reuse") == "snapshot", f"reuse={rec.get('reuse')}")
stop(p)
check("no traceback in the bridge log", "Traceback" not in log())

print("ALL PASS" if ok else "FAILED")
(HERE / "last-r15-cache-result.txt").write_text("\n".join(results + ["ALL PASS" if ok else "FAILED", f"log: {T}"])
                                               + "\n", "utf-8")
if not ok:
    print(log()[-6000:])
sys.exit(0 if ok else 1)
