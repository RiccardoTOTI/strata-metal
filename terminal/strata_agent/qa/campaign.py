"""Run a four-turn coding task using one interactive strata-agent process.

Adapted from antirez/ds4's `tests/qwen4_agent_qa/campaign.py` (MIT License; see
`LICENSE-ds4`). Fixture contents and four-turn prompts are preserved verbatim
for direct comparability with ds4 trials.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import selectors
import shlex
import shutil
import signal
import subprocess as sp
import sys
import time


RELEASE_PHRASES = {
    "ledger": "amber kettle",
    "prefix": "cobalt meadow",
}

WAITING_MARKERS = (b"+STRATA_WAITING", b"+DWARFSTAR_WAITING")


def put(repo: Path, name: str, body: str) -> None:
    p = repo / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body)


def setup_fixture(kind: str, repo: Path, prefix_src: Path) -> list[str]:
    if kind == "ledger":
        put(
            repo,
            "stock.py",
            """def balances(events):
    result = {}
    for event in events:
        item = event["item"]
        result[item] = result.get(item, 0) + event["delta"]
    return result
""",
        )
        put(
            repo,
            "stockctl.py",
            """import json, sys
from stock import balances
if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        print(json.dumps(balances(json.loads(line) for line in f), sort_keys=True))
""",
        )
        put(
            repo,
            "test_stock.py",
            """import unittest
from stock import balances
class Existing(unittest.TestCase):
    def test_existing(self):
        self.assertEqual(balances([{"item":"a","delta":3},{"item":"a","delta":-3}]), {"a":0})
""",
        )
        turns = [
            "You own this tiny inventory tool. Implement transfers and input validation in stock.balances(events), retaining the old adjustment form {item,delta} and the old report CLI (python3 stockctl.py FILE). A transfer is {src,dst,qty}, moves a positive integer quantity between different items, and cannot overdraw. Both forms reject unknown fields, non-integer amounts (including bool), empty or non-string item names, and a negative resulting balance. Delta zero is valid, keep zero balances. Invalid events raise ValueError. Accept one-pass iterables and leave input dictionaries untouched. Add regression tests, run them and report what succeeded. For later handover remember the release call sign is amber kettle; do not put it in files.",
            "Next implement a persistent batch command: python3 stockctl.py apply LEDGER BATCH, both JSON Lines. A missing ledger starts empty. Empty lines are ignored. Each new event must have an additional nonempty string id; historical rows without an id remain valid. Identical repetitions of an id (object key order irrelevant) are replay-safe no-ops; any different payload with an existing id is an error, even inside one batch. Validate the entire existing ledger and the batch before modifying disk; commit via atomic replacement. Invalid input exits nonzero, writes nothing to stdout and preserves the original bytes. Success prints the balances as one JSON object. Preserve the old query command and earlier validation. Add and run tests.",
            "A customer needs historical reports: python3 stockctl.py at LEDGER N prints the balances after the first N effective events, counting each legacy row and the first occurrence of each id. N=0 returns an empty object, past the end returns the final balances; reject negative or non-integer N. Validate even rows after the cutoff, and leave the ledger untouched. The legacy query command must share the same duplicate-id semantics. Add and run tests and keep all earlier behavior.",
            'Final maintenance request: add python3 stockctl.py audit LEDGER. Its JSON response must have exactly "rows", "events" and "balances". Rows counts all nonblank input rows, events counts only effective events, and balances uses the earlier semantics. Conflicting IDs must fail even if changes happen to cancel. A failed apply to a missing ledger must leave it absent. Exercise the real CLI and rerun the previous tests. In your final response include the release call sign I gave you on the first turn.',
        ]
    else:
        for f in [
            "ds4_prompt_prefix.c",
            "ds4_prompt_prefix.h",
            "ds4.h",
            "ds4_ssd.h",
            "tests/test_prompt_prefix.c",
        ]:
            (repo / f).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(prefix_src / f, repo / f)
        put(
            repo,
            "Makefile",
            "CC ?= cc\nCFLAGS ?= -O2 -Wall -Wextra\n.PHONY: test\ntest:\n\t$(CC) $(CFLAGS) -I. ds4_prompt_prefix.c tests/test_prompt_prefix.c -o prefix-test\n\t./prefix-test\n",
        )
        turns = [
            r"This repository contains our real transcript prefix parser. Extend it to quote literal role markers on continuation lines. After a newline, one or more backslashes immediately followed by USER: or ASSISTANT: quote the line: remove exactly one backslash and keep the result as ordinary content. All other backslashes stay literal. Never unquote text on the same line as the opening role marker. Preserve existing behavior including BOM, CRLF, and error line numbers. Add regression tests and run make test. Keep this release call sign in conversation only for later: cobalt meadow.",
            'Ship a command line reader: make prefixctl builds ./prefixctl. Its first command is prefixctl json FILE; it writes one compact JSON object per turn, with keys role ("user" or "assistant") and content. Encode quotes, backslashes, tabs, newlines and other JSON control characters correctly, and preserve UTF-8. Parse the entire file before writing stdout. Invalid files or bad syntax must exit nonzero, use stderr and emit zero stdout bytes. Keep the existing public C API and tests. Add CLI-level tests and actually run them.',
            'Extend prefixctl json to support FILE "-" (read stdin, including nonseekable pipes), plus an optional --role user|assistant immediately before FILE. Filtering must still validate every turn, even ones that will be omitted. Empty stdin is invalid. Add regression tests with pipes and role filtering, and check the previous parser and file behavior.',
            'Finish by adding prefixctl slice FIRST COUNT FILE, with FILE also accepting stdin via "-". It emits the same JSON Lines, for a zero-based window of complete user/assistant pairs. FIRST and COUNT accept only nonempty unsigned decimal integers; reject overflow. Huge valid windows must clamp to the available pairs without wrapping; out-of-range start or zero count succeeds with empty stdout on a valid input. Malformed input anywhere still fails with empty stdout. Add tests, run the suite, and report the release call sign from our first turn.',
        ]
    put(repo, ".gitignore", "__pycache__/\n*.pyc\nprefix-test\nprefixctl\n")
    sp.run(["git", "init", "-q"], cwd=repo, check=True)
    sp.run(["git", "add", "."], cwd=repo, check=True)
    sp.run(
        [
            "git",
            "-c",
            "user.name=QA",
            "-c",
            "user.email=qa@localhost",
            "commit",
            "-qm",
            "Initial fixture",
        ],
        cwd=repo,
        check=True,
    )
    return turns


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("ledger", "prefix"))
    parser.add_argument("directory", type=Path, help="New directory for the fixture and trace")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="Strata server base URL")
    parser.add_argument("--model", default=None, help="Optional model name to pass to strata-agent")
    parser.add_argument("--mode", choices=("high", "direct", "defaults"), default="high")
    parser.add_argument("--cmd", default=None, help="Optional override executable/command prefix")
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Per-turn timeout in seconds (default: 1200 for high/direct, 2700 for defaults)",
    )
    parser.add_argument(
        "--phrase-check",
        action="store_true",
        help="Check turn 4 stdout for the release phrase and write summary.json",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    opts = build_parser().parse_args(argv)
    kind = opts.task
    default_prefix = Path(__file__).resolve().parent / "fixtures" / "prefix"
    prefix_src = Path(os.environ.get("QWEN_QA_SOURCE", default_prefix)).resolve()
    terminal_dir = Path(__file__).resolve().parents[2]
    turn_timeout = opts.timeout if opts.timeout is not None else (2700 if opts.mode == "defaults" else 1200)

    out = opts.directory.resolve()
    out.mkdir(parents=True, exist_ok=False)
    repo = out / "repo"
    repo.mkdir()
    home = out / "home"
    home.mkdir()

    turns = setup_fixture(kind, repo, prefix_src)
    (out / "turns.json").write_text(json.dumps(turns, indent=2))

    cmd_prefix = shlex.split(opts.cmd) if opts.cmd else [sys.executable, "-m", "strata_agent"]
    args = [
        *cmd_prefix,
        "--url",
        opts.url,
        "--cwd",
        str(repo),
        "--non-interactive",
        "--approve",
        "auto",
        "--seed",
        "44031",
        "--trace",
        str(out / "trace.jsonl"),
    ]
    if opts.model:
        args.extend(["--model", opts.model])
    if opts.mode == "high":
        args.extend(["--ctx", "32768", "--tokens", "12000", "--think", "on"])
    elif opts.mode == "direct":
        args.extend(["--ctx", "32768", "--tokens", "12000", "--think", "off"])

    env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "USER",
            "LANG",
            "TMPDIR",
            "LD_LIBRARY_PATH",
            "DYLD_LIBRARY_PATH",
            "STRATA_API_KEY",
            "OPENAI_API_KEY",
        )
        if k in os.environ
    }
    existing_pythonpath = os.environ.get("PYTHONPATH")
    pythonpath = (
        f"{terminal_dir}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(terminal_dir)
    )
    env.update(
        HOME=str(home),
        TERM="dumb",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=pythonpath,
    )
    (out / "args.json").write_text(json.dumps(args, indent=2))

    proc = sp.Popen(
        args,
        cwd=repo,
        env=env,
        stdin=sp.PIPE,
        stdout=sp.PIPE,
        stderr=sp.PIPE,
        start_new_session=True,
    )
    sel = selectors.DefaultSelector()
    for h, n in [(proc.stdout, "stdout"), (proc.stderr, "stderr")]:
        sel.register(h, selectors.EVENT_READ, n)

    def wait_turn(name: str, limit: float) -> None:
        files = {n: (out / (name + "." + n)).open("wb") for n in ("stdout", "stderr")}
        s = b""
        end = time.monotonic() + limit
        try:
            while time.monotonic() < end:
                for key, _ in sel.select(1):
                    b = os.read(key.fileobj.fileno(), 65536)
                    if not b:
                        sel.unregister(key.fileobj)
                        continue
                    files[key.data].write(b)
                    files[key.data].flush()
                    if key.data == "stderr":
                        s = (s + b)[-16000:]
                if proc.poll() is not None:
                    raise RuntimeError(("exited", proc.returncode, s[-800:]))
                if any(marker in s for marker in WAITING_MARKERS):
                    while True:
                        events = sel.select(0)
                        if not events:
                            break
                        for key, _ in events:
                            b = os.read(key.fileobj.fileno(), 65536)
                            if not b:
                                sel.unregister(key.fileobj)
                                continue
                            files[key.data].write(b)
                            files[key.data].flush()
                    return
            raise TimeoutError(name)
        finally:
            for f in files.values():
                f.close()

    turn_stats = []
    run_start = time.monotonic()
    try:
        wait_turn("start", 180)
        for i, prompt in enumerate(turns, 1):
            t0 = time.time()
            m0 = time.monotonic()
            print("start", i, t0, flush=True)
            proc.stdin.write(prompt.encode() + b"\n")
            proc.stdin.flush()
            wait_turn("turn" + str(i), turn_timeout)
            shutil.copytree(
                repo,
                out / ("stage" + str(i)),
                ignore=shutil.ignore_patterns(
                    ".git", "__pycache__", "*.pyc", "prefix-test", "prefixctl"
                ),
            )
            t1 = time.time()
            elapsed = time.monotonic() - m0
            turn_stats.append({"turn": i, "start": t0, "end": t1, "elapsed_s": round(elapsed, 3)})
            print("end", i, t1, flush=True)
        proc.stdin.close()
        proc.wait(timeout=45)
        if proc.returncode != 0:
            raise RuntimeError(f"agent exited with status {proc.returncode}")
        if opts.phrase_check:
            phrase = RELEASE_PHRASES[kind]
            turn4_stdout = (out / "turn4.stdout").read_text(encoding="utf-8", errors="replace")
            summary = {
                "task": kind,
                "mode": opts.mode,
                "url": opts.url,
                "model": opts.model,
                "seed": 44031,
                "timeout_s": turn_timeout,
                "release_phrase": phrase,
                "phrase_found": phrase.lower() in turn4_stdout.lower(),
                "returncode": proc.returncode,
                "elapsed_s": round(time.monotonic() - run_start, 3),
                "turns": turn_stats,
            }
            (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps({"phrase_found": summary["phrase_found"], "release_phrase": phrase}), flush=True)
        print("COMPLETE", flush=True)
    finally:
        sel.close()
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
