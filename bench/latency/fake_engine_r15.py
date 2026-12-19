"""Round 11 (r15) fake engine, derived from fake_engine_r104.py: adds the
prompt-boundary checkpoint (NOVA_PROMPT_CHECKPOINT) and multi-point
snapshots (`save` stores the checkpoints, `load <path> [<pos>]`).
FAKE_CORRUPT_LOAD=<substring>: a load of a path containing it fails.

Stand-in for nova_serve.exe r10.4 (no model, no GPU): the latency round's
protocol for bridge tests. Keeps a token history like the engine, in-memory
checkpoints at turn boundaries, rewind instead of reset, commit of
"<|im_end|>\\n" after a stopped reply, save/load of the history, cancel
between prompt chunks and between tokens.

Timing model (seconds, scaled down; env):
  FAKE_LOAD_S      time before `ready`                       (default 0.5)
  FAKE_TILE_S      one prompt chunk of FAKE_CHUNK tokens       (0.25)
  FAKE_CHUNK       prompt chunk size                          (64)
  FAKE_SMALL_S     one token on the short path                (0.004)
  FAKE_TOKEN_S     one decode step                            (0.01)
  FAKE_NO_CKPT=1   behave like an r10.3 engine (no checkpoints, no commit)
Reply: temperature (x1000) odd -> runs to max_tokens ("length"); even ->
5 tokens and <|im_end|> ("stop")."""
import json
import os
import queue
import sys
import threading
import time

IM_END, NL = 248046, 198
LOAD_S = float(os.environ.get("FAKE_LOAD_S", "0.5"))
TILE_S = float(os.environ.get("FAKE_TILE_S", "0.25"))
CHUNK = int(os.environ.get("FAKE_CHUNK", "64"))
SMALL_S = float(os.environ.get("FAKE_SMALL_S", "0.004"))
TOKEN_S = float(os.environ.get("FAKE_TOKEN_S", "0.01"))
CKPT = os.environ.get("FAKE_NO_CKPT") != "1"
LIMIT = int(os.environ.get("NOVA_CHECKPOINTS", "4")) if CKPT else 0
MIN_POS = int(os.environ.get("NOVA_CHECKPOINT_MIN", "256"))
INCREMENTAL = 32
PROMPT_CKPT = CKPT and os.environ.get("NOVA_PROMPT_CHECKPOINT", "1") != "0"
PROMPT_CKPT_MIN = int(os.environ.get("NOVA_PROMPT_CHECKPOINT_MIN", "256"))
POINTS = int(os.environ.get("NOVA_SNAPSHOT_POINTS", "4")) if CKPT else 0

q = queue.Queue()
st = {"read": 0, "cancel": 0}


def reader():
    for line in sys.stdin:
        line = line.strip()
        if line == "cancel":
            st["cancel"] = st["read"]
            print("fake: cancel received", file=sys.stderr, flush=True)
            continue
        n = 0
        if line.startswith("gen "):
            st["read"] += 1
            n = st["read"]
        q.put((line, n))
    st["cancel"] = 1 << 60
    q.put(("quit", 0))


def out(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()


history: list = []
ckpts: list = []  # positions (the fake keeps no state: history is enough)
counters = {"taken": 0, "restored": 0, "failed": 0}


def ckpts_line():
    items = ",".join(f"{p}:{history[:p].count(IM_END)}" for p in ckpts) or "-"
    return (f"ckpts list={items} mib={len(ckpts) * 64} taken={counters['taken']} "
            f"restored={counters['restored']} failed=0 incremental_limit={INCREMENTAL}")


def take(pos):
    if not LIMIT or pos < MIN_POS or pos in ckpts:
        return
    ckpts.append(pos)
    ckpts.sort()
    counters["taken"] += 1
    while len(ckpts) > LIMIT:
        ckpts.pop(1 if len(ckpts) > 1 else 0)


def rewind(limit):
    good = [p for p in ckpts if p <= limit]
    if not good:
        return None
    pos = good[-1]
    counters["restored"] += 1
    del ckpts[ckpts.index(pos) + 1:]
    return pos


def at_boundary(h):
    return len(h) >= 2 and h[-2] == IM_END and h[-1] == NL


def parse_ids(parts):
    ids = []
    for p in parts:
        ids.append(p if p.startswith("m") else int(p))
    return ids


def gen(line, number):
    global history
    cancelled = lambda: st["cancel"] >= number  # noqa: E731
    p = line.split()
    max_new, temp, ids = int(p[1]), int(p[2]), parse_ids(p[3:])
    if max_new == 77:
        print("fake: crash", file=sys.stderr, flush=True)
        os._exit(5)
    t0 = time.perf_counter()
    common = 0
    for a, b in zip(history, ids):
        if a != b:
            break
        common += 1
    matched, rewound, restore_ms = common, 0, 0.0
    if common < len(history) or common >= len(ids):
        r0 = time.perf_counter()
        pos = rewind(min(common, len(ids) - 1))
        if pos is None:
            history, common = [], 0
            ckpts.clear()
        else:
            history = history[:pos]
            common = rewound = pos
            time.sleep(0.02)
        restore_ms = (time.perf_counter() - r0) * 1000
    if common == len(history) and common < len(ids) and at_boundary(history):
        take(common)
    out(f"prefill_start prompt={len(ids)} reused={common} matched={matched} rewind={rewound} "
        f"restore_ms={restore_ms:.1f} checkpoint_ms=0.1 prefix_match_ms={(time.perf_counter() - t0) * 1000:.1f} "
        f"new={len(ids) - common}")
    boundary = None
    if PROMPT_CKPT:
        b = len(ids) - 1
        while b >= 2 and b > common and not (ids[b - 2] == IM_END and ids[b - 1] == NL):
            b -= 1
        if b > common and b >= 2 and ids[b - 2] == IM_END and ids[b - 1] == NL \
                and b - common >= max(1, PROMPT_CKPT_MIN) and b >= MIN_POS:
            boundary = b
    started = time.perf_counter()
    prefix, last = ids[common:-1], ids[-1]
    small = common > 0 and len(prefix) <= INCREMENTAL
    at = 0
    while at < len(prefix):
        if cancelled():
            out(ckpts_line())
            out(f"done cancel prompt={len(ids)} reused={common} prefill_ms={int((time.perf_counter() - started) * 1000)} "
                f"generated=0 decode_ms=0 engine=fake104")
            return
        run = CHUNK
        if boundary is not None and common + at < boundary < common + at + run:
            run = boundary - (common + at)
        part = prefix[at:at + run]
        tail = boundary is not None and common + at >= boundary and len(part) <= 16
        time.sleep(SMALL_S * len(part) if (small or tail) else TILE_S)
        history += part
        at += len(part)
        if boundary is not None and len(history) == boundary and at_boundary(history):
            take(boundary)
        out(f"prefill_progress done={at} ms={int((time.perf_counter() - started) * 1000)}")
    history.append(last)
    prefill_ms = int((time.perf_counter() - started) * 1000)
    out(f"prefill_end prefill_ms={prefill_ms}")
    d0 = time.perf_counter()
    generated, reason, stop_token = 0, "length", 0
    stop_after = None if temp % 2 else min(max_new - 1, 5)
    while True:
        if cancelled():
            reason = "cancel"
            break
        token = IM_END if stop_after is not None and generated == stop_after else 9707 + generated % 7
        generated += 1
        time.sleep(TOKEN_S)
        out(f"tok {token}")
        if token == IM_END:
            reason, stop_token = "stop", token
            break
        if generated >= max_new:
            break
        history.append(token)
    out(ckpts_line())
    out(f"done {reason} prompt={len(ids)} reused={common} prefill_ms={prefill_ms} generated={generated} "
        f"decode_ms={int((time.perf_counter() - d0) * 1000)} engine=fake104 rewind={rewound} "
        f"restore_ms={restore_ms:.1f} checkpoint_ms=0.1 incremental_limit={INCREMENTAL}")
    if CKPT and max_new > 1 and reason == "stop" and stop_token == IM_END and not cancelled():
        history += [IM_END, NL]


def main():
    global history
    threading.Thread(target=reader, daemon=True).start()
    time.sleep(LOAD_S)
    out(f"load_phases model_open_ms={int(LOAD_S * 600)} forward_init_ms={int(LOAD_S * 300)} dflash_ms=0 "
        f"total_ms={int(LOAD_S * 1000)}")
    out(f"ready cuda=false context=8192 engine={'fake15' if CKPT else 'fake103'} cancel=1 spec=off "
        f"spec_mode=off spec_len=0 dflash=off ckpt={int(CKPT)} ckpt_limit={LIMIT} commit_stop={int(CKPT)} "
        f"snap_points={POINTS} prompt_ckpt={int(PROMPT_CKPT)} load_ms={int(LOAD_S * 1000)}")
    while True:
        line, number = q.get()
        if line == "quit":
            print("fake: quit", file=sys.stderr, flush=True)
            sys.exit(0)
        if line.startswith("gen "):
            gen(line, number)
        elif line.startswith("save "):
            inside = [p for p in ckpts if p < len(history)]
            if POINTS and len(inside) > POINTS:
                inside = [inside[0]] + inside[-(POINTS - 1):] if POINTS > 1 else inside[:1]
            points = inside if POINTS else []
            with open(line[5:], "w", encoding="utf-8") as f:
                json.dump({"history": history, "points": points}, f)
            time.sleep(0.05)
            out(f"done save tokens={len(history)} bytes={len(history) * 1000} ms=50 "
                f"points={','.join(map(str, points)) or '-'}")
        elif line.startswith("load "):
            rest = line[5:].strip()
            path, target = rest, None
            head, _, last_word = rest.rpartition(" ")
            if head and last_word.isdigit():
                path, target = head, int(last_word)
            try:
                if os.environ.get("FAKE_CORRUPT_LOAD") and os.environ["FAKE_CORRUPT_LOAD"] in path:
                    raise ValueError("snapshot: not a Nova snapshot")
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    data = {"history": data, "points": []}
                full, pts = data["history"], (data.get("points") or []) if POINTS else []
                if target is not None and target != len(full) and target not in pts:
                    raise ValueError(f"point {target}: no checkpoint at {target}")
            except (OSError, ValueError, KeyError) as error:
                history = []
                ckpts.clear()
                out(f"err load: {error}")
                continue
            ckpts.clear()
            ckpts.extend(p for p in pts if target is None or p <= target)
            history = full[:target] if target is not None else full
            time.sleep(0.1)
            out(ckpts_line())
            out(f"done load tokens={len(history)} ms=100 points={','.join(map(str, ckpts)) or '-'}")
        elif line == "reset":
            history = []
            ckpts.clear()
            out("done reset")
        elif line.startswith("media "):
            out("done media 1 tokens=1 ms=1")
        elif CKPT and (line in ("checkpoint", "ckpts") or line.startswith("rewind ")):
            if line == "checkpoint":
                take(len(history))
                ok = len(history) in ckpts
                result = len(history) if ok else None
            elif line == "ckpts":
                result = len(history)
            else:
                pos = int(line.split()[1])
                if pos in ckpts:
                    counters["restored"] += 1
                    del ckpts[ckpts.index(pos) + 1:]
                    history = history[:pos]
                    result = pos
                else:
                    result = None
            out(ckpts_line())
            word = line.split()[0]
            out(f"done {word} pos={result} tokens={len(history)} ms=1" if result is not None
                else f"err {word}: no checkpoint")
        else:
            out("err unknown command")


if __name__ == "__main__":
    main()
