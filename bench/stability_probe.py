#!/usr/bin/env python3
"""Stability probe: memory/swap drift and decode-speed drift under sustained load.

Watches the running strata-metal server (engine PID auto-detected from the listening
socket's child), fills context to a target, then runs sustained decodes while sampling
vm.swapusage and process RSS every N seconds.

Usage: python3 bench/stability_probe.py [--url http://127.0.0.1:8080] [--fill-to 100000] [--runs 8]
"""
import argparse, json, os, re, subprocess, sys, threading, time, urllib.request, random, string
from datetime import datetime

def http_json(url, payload=None, timeout=10):
    if payload is None:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def find_pids():
    """(engine_pid, wrapper_pid) — engine is the `strata --serve` child of the listening python."""
    out = subprocess.run(["ps", "-ax", "-o", "pid=,ppid=,command="], capture_output=True, text=True).stdout
    engine = wrapper = None
    for line in out.splitlines():
        m = re.match(r"\s*(\d+)\s+(\d+)\s+(.*)", line)
        if not m: continue
        pid, ppid, cmd = m.groups()
        if "strata --serve" in cmd or ("strata" in cmd and "--serve" in cmd and "build-q4-metal" in cmd):
            engine = int(pid); wrapper = int(ppid)
    return engine, wrapper

def rss_mb(pid):
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return round(int(out) / 1024, 1) if out else None
    except Exception:
        return None

def swap_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([0-9.]+)M", out)
    return float(m.group(1)) if m else None

def pad(n, nonce):
    base = ("The quick brown fox jumps over the lazy dog. Systems design notes: "
            "measure before optimizing; profile the hot loop; keep the arena wired. ")
    out = []; c = 0
    while c < n: out.append(base); c += len(base) // 4
    return f"[{nonce}] Summarize in one sentence. Document:\n" + " ".join(out)

def chat(url, model, messages, max_tokens, temperature=0.0, timeout=900):
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens,
               "temperature": temperature, "stream": True,
               "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = None; usage = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            o = json.loads(d)
            if o.get("usage"): usage = o["usage"]
            for ch in o.get("choices", []):
                dl = ch.get("delta", {})
                if (dl.get("content") or dl.get("reasoning_content")) and first is None:
                    first = time.perf_counter()
    t_end = time.perf_counter()
    comp = usage.get("completion_tokens", 0) if usage else 0
    dec_s = (t_end - first) if first else 0.001
    return {"ttft_s": round((first - t0) if first else t_end - t0, 3),
            "decode_tok_s": round(comp / dec_s, 1), "comp": comp,
            "prompt_tokens": usage.get("prompt_tokens") if usage else None}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--fill-to", type=int, default=100000, help="target context tokens via growing conversation")
    ap.add_argument("--runs", type=int, default=8, help="sustained decode runs")
    ap.add_argument("--run-tokens", type=int, default=200)
    ap.add_argument("--sample-s", type=float, default=5.0)
    ap.add_argument("--out", default="bench/results/stability.json")
    args = ap.parse_args()

    model = http_json(args.url + "/v1/models")["data"][0]["id"]
    engine_pid, wrapper_pid = find_pids()
    print(f"model: {model}  engine pid: {engine_pid}  wrapper pid: {wrapper_pid}")

    samples = []
    stop = threading.Event()
    def sampler():
        while not stop.is_set():
            samples.append({"t": round(time.time() - T0, 1), "swap_mb": swap_mb(),
                            "engine_rss_mb": rss_mb(engine_pid), "wrapper_rss_mb": rss_mb(wrapper_pid)})
            stop.wait(args.sample_s)
    T0 = time.time()
    th = threading.Thread(target=sampler, daemon=True); th.start()

    # idle baseline 20s
    print("idle 20s..."); time.sleep(20)

    # context fill: one growing conversation
    conv = []
    filled = 0
    turn = 0
    print(f"filling context to ~{args.fill_to} tokens...")
    while filled < args.fill_to:
        turn += 1
        nonce = ''.join(random.choices(string.ascii_letters, k=8))
        conv.append({"role": "user", "content": pad(28000, nonce)})
        r = chat(args.url, model, conv, 16)
        filled = r["prompt_tokens"] or 0
        print(f"  turn {turn}: ctx={filled} tok  ttft={r['ttft_s']}s")
        if filled == 0: break
        conv.append({"role": "assistant", "content": "Ok."})
        if turn >= 8: break  # safety

    # sustained decode
    print(f"sustained decode: {args.runs} x {args.run_tokens} tokens...")
    decodes = []
    nonce0 = ''.join(random.choices(string.ascii_letters, k=8))
    msgs = [{"role": "user", "content": f"[{nonce0}] Explain in detail how CPU-GPU unified memory works on Apple Silicon."}]
    for i in range(args.runs):
        r = chat(args.url, model, msgs, args.run_tokens)
        decodes.append(r)
        print(f"  run {i+1}: {r['decode_tok_s']} tok/s (ttft {r['ttft_s']}s)")
    stop.set(); th.join(timeout=2)

    swaps = [s["swap_mb"] for s in samples if s["swap_mb"] is not None]
    engs = [s["engine_rss_mb"] for s in samples if s["engine_rss_mb"] is not None]
    out = {"when": datetime.now().isoformat(timespec="seconds"), "model": model,
           "engine_pid": engine_pid, "fill_to_tokens": filled,
           "idle_sample": samples[0] if samples else None,
           "swap_mb": {"start": swaps[0] if swaps else None, "end": swaps[-1] if swaps else None,
                       "max": max(swaps) if swaps else None},
           "engine_rss_mb": {"start": engs[0] if engs else None, "end": engs[-1] if engs else None,
                             "max": max(engs) if engs else None},
           "decodes": decodes, "samples": samples}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nswap: {swaps[0] if swaps else '?'} -> {swaps[-1] if swaps else '?'} MB (max {max(swaps) if swaps else '?'})")
    print(f"engine RSS: {engs[0] if engs else '?'} -> {engs[-1] if engs else '?'} MB (max {max(engs) if engs else '?'})")
    speeds = [d["decode_tok_s"] for d in decodes]
    print(f"decode: first={speeds[0]} last={speeds[-1]} min={min(speeds)} max={max(speeds)} tok/s")
    print(f"saved: {args.out}")

if __name__ == "__main__":
    main()
