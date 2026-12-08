#!/usr/bin/env python3
"""API baseline benchmark against a running strata-metal server (OpenAI-compatible).

Measures TTFT (time to first token), decode tok/s, and prefill tok/s over HTTP
with streaming. No tokens needed from the tokenizer: prompt sizes are estimated
(1 token ~= 4 bytes for English/code text) and usage is read from the response.

Usage:
  python3 bench/api_baseline.py [--url http://127.0.0.1:8080] [--model auto] [--passes 2] [--out bench/results/api-baseline.json]
"""
import argparse, json, time, urllib.request, sys, statistics
from datetime import datetime

def post(url, payload, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def stream_chat(url, model, messages, max_tokens, temperature=0.0):
    """One streaming completion. Returns dict with ttft_s, decode_s, tok/s, usage."""
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens,
               "temperature": temperature, "stream": True,
               "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first_tok = None
    n_tok = 0
    usage = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    if first_tok is None:
                        first_tok = time.perf_counter()
                    n_tok += 1
                fin = ch.get("finish_reason")
                if fin:
                    pass
    t_end = time.perf_counter()
    ttft = (first_tok - t0) if first_tok else (t_end - t0)
    decode_s = (t_end - first_tok) if first_tok else 0.0
    comp = usage.get("completion_tokens") if usage else n_tok
    prompt = usage.get("prompt_tokens") if usage else None
    return {"ttft_s": round(ttft, 3), "decode_s": round(decode_s, 3),
            "wall_s": round(t_end - t0, 3), "toks": comp,
            "decode_tok_s": round(comp / decode_s, 1) if decode_s > 0 else 0,
            "prompt_tokens": prompt}

def pad_prompt(target_tokens):
    """Synthetic English-ish prompt of ~target_tokens tokens (4 chars/token estimate)."""
    base = ("The quick brown fox jumps over the lazy dog. Systems design notes: "
            "measure before optimizing; profile the hot loop; keep the arena wired. ")
    out = []
    n = 0
    while n < target_tokens:
        out.append(base)
        n += len(base) // 4
    text = " ".join(out)
    return ("Summarize in one sentence what this document says about performance engineering. "
            "Document:\n" + text)

CASES = []

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--out", default="bench/results/api-baseline.json")
    ap.add_argument("--skip-prefill", action="store_true")
    args = ap.parse_args()

    models = post(args.url + "/v1/models", {}).get("data", []) if False else None
    with urllib.request.urlopen(args.url + "/v1/models", timeout=10) as r:
        models = json.loads(r.read())["data"]
    model = args.model if args.model != "auto" else models[0]["id"]
    print(f"server: {args.url}  model: {model}  ctx: {models[0].get('context_length')}")

    cases = [
        ("short_question", [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}], 60),
        ("math_reasoning", [{"role": "user", "content":
            "A train leaves at 9:00 at 60 km/h, another at 10:00 at 90 km/h on the same track. "
            "When do they meet and where? Show the reasoning step by step."}], 400),
        ("code_edit", [{"role": "user", "content":
            "Write a Python function merge_intervals(intervals) that merges overlapping intervals. "
            "Include a short docstring and two test assertions."}], 250),
    ]
    if not args.skip_prefill:
        cases += [
            ("prefill_2k",  [{"role": "user", "content": pad_prompt(2000)}], 8),
            ("prefill_8k",  [{"role": "user", "content": pad_prompt(8000)}], 8),
            ("prefill_32k", [{"role": "user", "content": pad_prompt(32000)}], 8),
        ]

    results = {}
    for name, msgs, mx in cases:
        runs = []
        for p in range(args.passes):
            r = stream_chat(args.url + "/v1/chat/completions", model, msgs, mx)
            runs.append(r)
            print(f"  {name} pass{p+1}: ttft={r['ttft_s']}s decode={r['decode_tok_s']} tok/s "
                  f"(prompt={r['prompt_tokens']}, comp={r['toks']})")
        best = max(runs, key=lambda r: r["decode_tok_s"])
        results[name] = {"runs": runs, "best": best}

    # conversation cache: same multi-turn prompt twice, second should hit the cache
    conv = [{"role": "user", "content": "Explain what unified memory means on Apple Silicon in three sentences."},
            {"role": "assistant", "content": "Unified memory lets CPU and GPU share one physical RAM pool."},
            {"role": "user", "content": "Now list its two main advantages for local LLM inference."}]
    c1 = stream_chat(args.url + "/v1/chat/completions", model, conv, 120)
    c2 = stream_chat(args.url + "/v1/chat/completions", model, conv, 120)
    results["conversation_cold"] = c1
    results["conversation_warm"] = c2
    print(f"  conversation cold: ttft={c1['ttft_s']}s | warm: ttft={c2['ttft_s']}s "
          f"(cached={c2['prompt_tokens']})")

    out = {"when": datetime.now().isoformat(timespec="seconds"), "url": args.url, "model": model,
           "host_note": "M4 Pro 24GB, macOS 27.2", "cases": results}
    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"saved: {args.out}")

if __name__ == "__main__":
    main()
