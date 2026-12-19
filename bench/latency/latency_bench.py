"""Nova first-token latency benchmark (manual, real model). Run it with
Nova-Latency-Benchmark.cmd in the Nova folder; it starts, stops and restarts
Nova itself through tools\\nova-start.ps1 and POST /nova/stop.

Scenarios (all by default; pick with --only a,b,...):
  cold      cold start: the launcher starts Nova, the first greeting is sent as
            soon as the bridge port is open (it waits for the engine)
  second    second greeting in the same chat
  short     short conversation: 5 short turns
  long      long conversation: a ~20K-token agent system prompt (new chat,
            full prefill), then 4 turns on top of it
  review    an agent's background self-review between two turns (Hermes
            pattern): the next turn must come back without a full re-read;
            then a user turn while a review runs (the review gives way)
  prefix    system prefix reuse: a new chat with the same long system prompt
  resend    Round 11 incident replay: a long chat, a side request with another
            system prompt (saves and leaves it), then the chat comes back with its
            last assistant turn in another form (as Hermes sent it on 2026-12-19);
            r15 should load the stored point before that turn (reuse=snapshot_point)
  restore   snapshot restoration: stop Nova, start it again, continue the chat
  swap      model swapping through the media controller (127.0.0.1:18800):
            release the text model, restore it, continue the chat
  media     first message after a real image job (needs the controller and
            --media; generates one small picture)

Each request reports client-side time to the first visible word and the
bridge's own record (queue, restore, prefill, first token...). Results:
bench\\latency\\runs\\latency-<time>.json and .md."""
import argparse
import json
import os
import pathlib
import socket
import subprocess
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNS = pathlib.Path(__file__).resolve().parent / "runs"
BRIDGE = os.environ.get("NOVA_BENCH_URL", "http://127.0.0.1:18790")  # a dry run against a test bridge
MEDIA = "http://127.0.0.1:18800"
ALL = ["cold", "second", "short", "long", "review", "prefix", "resend", "restore", "swap", "media"]
results = []


def http(method, url, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"}, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        return json.loads(raw) if raw else {}


def health():
    try:
        return http("GET", BRIDGE + "/health", timeout=3)
    except (OSError, ValueError):
        return None


def port_open(port=None):
    port = port or int(BRIDGE.rsplit(":", 1)[1])
    try:
        socket.create_connection(("127.0.0.1", port), 0.3).close()
        return True
    except OSError:
        return False


def wait(cond, timeout, step=0.2):
    end = time.time() + timeout
    while time.time() < end:
        v = cond()
        if v:
            return v
        time.sleep(step)
    return None


def stop_nova():
    if not port_open():
        return
    print("  stopping Nova (POST /nova/stop, the open chat is saved)...")
    try:
        http("POST", BRIDGE + "/nova/stop", {})
    except (OSError, ValueError):
        pass
    wait(lambda: not port_open(), 120)
    time.sleep(2)


def start_nova(mode, wait_ready=True):
    """Starts the launcher; returns (process, spawn time)."""
    env = dict(os.environ, NOVA_NO_PAUSE="1")
    t0 = time.perf_counter()
    p = subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                          str(ROOT / "tools" / "nova-start.ps1"), mode], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace")
    if wait_ready:
        out, _ = p.communicate(timeout=600)
        if p.returncode != 0:
            raise SystemExit("Nova did not start:\n" + out[-2000:])
    return p, t0


def wait_phase_ready(timeout=300):
    return wait(lambda: (h := health()) and h.get("status") == "ready" and h.get("phase", "ready") == "ready", timeout)


def last_record(after):
    try:
        recs = http("GET", BRIDGE + "/metrics/history?limit=20")["records"]
    except (OSError, ValueError, KeyError):
        return {}
    recs = [r for r in recs if r.get("finished_at", 0) >= after - 1 and r.get("source") != "system prompt"]
    return recs[-1] if recs else {}


def ask(scenario, label, messages, max_tokens=60, t_origin=None, background=False):
    """One streamed request like Hermes sends. Returns the reply text."""
    body = {"model": "qwen4-35b-a3b-q8", "messages": messages, "max_tokens": max_tokens, "temperature": 0.7,
            "stream": True, "stream_options": {"include_usage": True}}
    headers = {"Content-Type": "application/json"}
    if background:
        headers["X-Nova-Priority"] = "background"
    req = urllib.request.Request(BRIDGE + "/v1/chat/completions", json.dumps(body).encode("utf-8"), headers)
    wall = time.time()
    t0 = time.perf_counter()
    origin = t_origin if t_origin is not None else t0
    first = None
    text = ""
    error = None
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                for choice in chunk.get("choices", []):
                    piece = choice.get("delta", {}).get("content")
                    if piece:
                        if first is None and piece.strip():
                            first = time.perf_counter()
                        text += piece
    except (OSError, ValueError) as e:
        error = str(e)
    if text.lstrip().startswith("[error:") or "\n[error:" in text:
        error, first = text.strip()[:200], None
    end = time.perf_counter()
    time.sleep(0.3)
    rec = last_record(wall)
    row = {"scenario": scenario, "label": label,
           "client_first_word_s": round(first - origin, 3) if first else None,
           "client_total_s": round(end - origin, 3), "error": error, "reply_chars": len(text)}
    for k in ("reuse", "priority", "prompt_tokens", "cached_tokens", "prefill_tokens", "rewind", "wait_ready_ms",
              "request_queue_wait_ms", "snapshot_search_ms", "snapshot_save_ms", "snapshot_restore_ms",
              "engine_restore_ms", "prompt_render_ms", "tokenization_ms", "prefix_match_ms", "prefill_ms",
              "first_decode_ms", "first_token_ms", "first_visible_token_ms", "first_sse_content_ms",
              "total_request_ms", "decode_tps", "worker_startup_ms", "model_load_ms", "cuda_initialization_ms",
              "prepare_ms", "model_swap_ms", "background_restore_ms", "engine", "prefill_mode"):
        if k in rec:
            row[k] = rec[k]
    results.append(row)
    fw = row["client_first_word_s"]
    print(f"  {label:<38} first word {fw if fw is not None else '—':>7} s · total {row['client_total_s']:.1f} s"
          f" · reuse {row.get('reuse', '—')} · prefill {row.get('prefill_ms', '—')} ms"
          f" · {row.get('cached_tokens', '—')}/{row.get('prompt_tokens', '—')} cached"
          + (f" · ERROR {error}" if error else ""), flush=True)
    return text


def long_system():
    """~20K tokens of agent-style instructions and tool schemas (synthetic)."""
    parts = ["You are Hermes, a capable local agent running on the user's Windows PC. Follow the rules below."]
    for i in range(280):
        parts.append(f"## Skill {i}: workflow note\nWhen the user asks about topic {i}, check the relevant files first, "
                     f"prefer small reversible steps, report results plainly, and never invent file contents. "
                     f"Example command for topic {i}: `tool_{i % 17} --path C:/work/item_{i} --verbose`.")
    tools = [{"type": "function", "function": {"name": f"tool_{i}", "description": f"Tool number {i}: does task {i} "
              "on local files and returns JSON.", "parameters": {"type": "object", "properties": {
                  "path": {"type": "string", "description": "file or folder"}, "verbose": {"type": "boolean"}},
                  "required": ["path"]}}} for i in range(17)]
    return "\n\n".join(parts) + "\n\n# Tools\n" + json.dumps(tools)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="r104-auto", help="tools\\nova-start.ps1 mode (default r104-auto)")
    ap.add_argument("--only", default=",".join(a for a in ALL if a != "media"),
                    help=f"comma list of scenarios ({', '.join(ALL)})")
    ap.add_argument("--media", action="store_true", help="also run the media scenario (one small image job)")
    ap.add_argument("--yes", action="store_true", help="do not ask before restarting a running Nova")
    args = ap.parse_args()
    todo = [s.strip() for s in args.only.split(",") if s.strip()]
    if args.media and "media" not in todo:
        todo.append("media")
    RUNS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    print(f"Nova latency benchmark · mode {args.mode} · scenarios {', '.join(todo)}")
    h = health()
    if h and ("cold" in todo or "restore" in todo) and not args.yes:
        if input(f"Nova is running ({h.get('status')}). Restart it for the cold-start test? [y/N] ").strip().lower() != "y":
            todo = [s for s in todo if s not in ("cold", "restore")]

    chat = [{"role": "system", "content": "You are Nova, a friendly local assistant. Answer briefly."}]

    def turn(scenario, label, text, msgs=None, **kw):
        msgs = chat if msgs is None else msgs
        msgs.append({"role": "user", "content": text})
        reply = ask(scenario, label, msgs, **kw)
        msgs.append({"role": "assistant", "content": reply})
        return reply

    if "cold" in todo:
        print("[cold] cold start + first greeting")
        stop_nova()
        p, t0 = start_nova(args.mode, wait_ready=False)
        if not wait(port_open, 120, 0.05):
            raise SystemExit("the bridge port did not open")
        print(f"  bridge port open after {time.perf_counter() - t0:.1f} s; sending the greeting now")
        turn("cold", "first greeting (from launcher start)", "Hello", t_origin=t0)
        p.wait(600)
    elif not health():
        print("starting Nova...")
        start_nova(args.mode)
    wait_phase_ready()
    if "second" in todo:
        print("[second] second greeting")
        turn("second", "second greeting", "Hi again, how are you?")
    if "short" in todo:
        print("[short] short conversation")
        for i, text in enumerate(["What is 2+2?", "And times 3?", "Name a colour.", "Thanks!", "One more: capital of France?"]):
            turn("short", f"short turn {i + 1}", text)
    long_chat = [{"role": "system", "content": long_system()}]
    if "long" in todo:
        print("[long] long system prompt (new chat: full prefill once)")
        turn("long", "new chat, ~20K system prompt", "Hello, what can you do?", msgs=long_chat)
        for i, text in enumerate(["Summarise skill 12 in one line.", "Which tool would you use for topic 40?",
                                  "Give me a short checklist.", "Thanks."]):
            turn("long", f"long turn {i + 2}", text, msgs=long_chat)
    if "review" in todo:
        print("[review] background self-review between turns (Hermes pattern)")
        base = long_chat if len(long_chat) > 1 else chat
        review = base + [{"role": "user", "content": "Review the conversation above and consider saving to memory if appropriate."}]
        ask("review", "background review (extends the chat)", review, max_tokens=80, background=True)
        turn("review", "next turn after the review", "Back to our chat: one more tip?", msgs=base)
        print("  review again, and a user turn while it runs (preemption)")
        import threading
        th = threading.Thread(target=ask, args=("review", "background review (preempted)",
                                                base + [{"role": "user", "content": "Review the conversation above and update the skill library."}]),
                              kwargs={"max_tokens": 400, "background": True})
        th.start()
        time.sleep(3)
        turn("review", "user turn during a background review", "Stop, quick question: what time zone am I in?", msgs=base)
        th.join(600)
    if "prefix" in todo:
        print("[prefix] new chat with the same system prompt")
        other = [{"role": "system", "content": long_system()}]
        turn("prefix", "new chat, same system prompt", "Hi! Quick question about skill 3.", msgs=other)
    if "resend" in todo:
        print("[resend] side request, then the last reply comes back in another form (Round 11)")
        base = long_chat if len(long_chat) > 1 else chat
        if base is long_chat and len(long_chat) == 1:
            turn("resend", "new chat, ~20K system prompt", "Hello, what can you do?", msgs=long_chat)
        turn("resend", "a turn to build on", "Give me three short tips about skill 5.", msgs=base)
        ask("resend", "side request (other system prompt)",
            [{"role": "system", "content": "You name chat sessions. Reply with a short title."},
             {"role": "user", "content": "Tips about skills"}], max_tokens=12)
        base[-1]["content"] = (base[-1]["content"] or "").strip() + "\n"   # the client re-renders the reply
        base[-1]["content"] = base[-1]["content"].replace("\n", " ").strip() + " (as stored by the client)"
        turn("resend", "back to the chat, last reply re-rendered", "Thanks, and one more tip?", msgs=base)
    if "restore" in todo:
        print("[restore] stop and start again, continue the chat")
        stop_nova()
        p, t0 = start_nova(args.mode, wait_ready=False)
        wait(port_open, 120, 0.05)
        wait(lambda: (h := health()) and h.get("status") == "ready", 300)
        ready_s = time.perf_counter() - t0
        phases = []
        wait(lambda: (h := health()) and (phases.append(h.get("phase")) or h.get("phase") == "ready"), 300, 0.1)
        print(f"  engine ready after {ready_s:.1f} s; prepare phases {list(dict.fromkeys(phases))}")
        p.wait(600)
        turn("restore", "first message after restart", "I'm back. Where were we?")
    if "swap" in todo:
        try:
            http("GET", MEDIA + "/v1/health", timeout=3)
        except (OSError, ValueError):
            print("[swap] skipped: the media controller (127.0.0.1:18800) is not running")
        else:
            print("[swap] release the text model and restore it through the media controller")
            http("POST", MEDIA + "/v1/text/release", {}, timeout=200)
            t0 = time.perf_counter()
            http("POST", MEDIA + "/v1/text/restore", {})
            wait(lambda: (h := health()) and h.get("status") == "ready", 600)
            wait_phase_ready(300)
            print(f"  text model back after {time.perf_counter() - t0:.1f} s")
            turn("swap", "first message after the swap (from restore)", "Hello again after the swap.", t_origin=t0)
    if "media" in todo:
        try:
            job = http("POST", MEDIA + "/v1/jobs", {"kind": "image", "prompt": "a small red cube on a white table",
                                                    "width": 512, "height": 512}, timeout=30)
        except (OSError, ValueError) as error:
            print(f"[media] skipped: {error}")
        else:
            print(f"[media] image job {job.get('id')} submitted; waiting for it")
            done = wait(lambda: (j := http("GET", f"{MEDIA}/v1/jobs/{job['id']}")).get("status") in ("done", "failed", "cancelled") and j, 1800, 2)
            print(f"  job {done.get('status') if done else 'timeout'}; sending a message right away")
            t0 = time.perf_counter()
            turn("media", "first message after an image job", "Nice picture. Now a text question: what is 7*6?", t_origin=t0)

    out = {"mode": args.mode, "stamp": stamp, "results": results}
    try:
        out["metrics"] = {k: v for k, v in http("GET", BRIDGE + "/metrics").items()
                          if k in ("engine_info", "timings", "prepare", "checkpoints", "sequence")}
    except (OSError, ValueError):
        pass
    (RUNS / f"latency-{stamp}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), "utf-8")
    cols = ["scenario", "label", "client_first_word_s", "client_total_s", "reuse", "prompt_tokens", "cached_tokens",
            "prefill_ms", "first_token_ms", "first_visible_token_ms", "request_queue_wait_ms", "wait_ready_ms",
            "snapshot_restore_ms", "engine_restore_ms"]
    md = [f"# Nova latency benchmark {stamp} ({args.mode})", "", "| " + " | ".join(cols) + " |",
          "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in results]
    (RUNS / f"latency-{stamp}.md").write_text("\n".join(md) + "\n", "utf-8")
    print(f"\nSaved: {RUNS / f'latency-{stamp}.md'} (and .json)")


if __name__ == "__main__":
    main()
