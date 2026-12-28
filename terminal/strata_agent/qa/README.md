# Four-turn coding QA suite

This directory adapts the `qwen4_agent_qa` four-turn coding benchmark from
`antirez/ds4` (MIT License; see [`LICENSE-ds4`](LICENSE-ds4)) to run against
`strata-agent` and a running `strata` HTTP server.

- **`ledger`**: starts from a small Python inventory tool (`stock.py`,
  `stockctl.py`, `test_stock.py`) and adds transfers/validation, atomic
  idempotent batches, historical point-in-time queries, and auditing.
- **`prefix`**: starts from the vendored C transcript parser under
  `fixtures/prefix/` and adds backslash escaping, a `prefixctl` JSON CLI,
  stdin/role filtering, and pair window slicing.

The fixture files, four-turn prompts, and grader assertions are kept exact for
comparability with upstream `ds4` trials. The agent executes shell commands in
the fixture repository; run trials in an account and directory appropriate for
model-generated code.

## Running a trial

Start a `strata` server (default `http://127.0.0.1:8080`), then launch a trial
into a new directory outside the checkout:

```sh
python3 terminal/strata_agent/qa/campaign.py ledger /tmp/ledger-trial \
    --url http://127.0.0.1:8080 --mode defaults --phrase-check

python3 terminal/strata_agent/qa/campaign.py prefix /tmp/prefix-trial \
    --url http://127.0.0.1:8080 --mode direct --phrase-check
```

### Options

- `--url URL`: Strata server base URL (default `http://127.0.0.1:8080`).
- `--model NAME`: Optional model name forwarded to `strata-agent`.
- `--mode {high,direct,defaults}`:
  - `high` (default): `--ctx 32768 --tokens 12000 --think on`
  - `direct`: `--ctx 32768 --tokens 12000 --think off`
  - `defaults`: leaves context, output token, and thinking settings at agent defaults.
- `--cmd CMD`: Override the agent executable/command prefix (default:
  `python3 -m strata_agent`).
- `--timeout SECONDS`: Per-turn timeout (default: `1200` for `high`/`direct`,
  `2700` for `defaults`).
- `--phrase-check`: Checks `turn4.stdout` (case-insensitively) for the release
  call sign (`amber kettle` for `ledger`, `cobalt meadow` for `prefix`) and
  writes `summary.json` with timing and `phrase_found` status. The runner still
  exits `0` if the phrase is absent so grading can proceed normally.

Every trial passes `--seed 44031`, `--non-interactive`, `--approve auto`, and
`--trace <dir>/trace.jsonl`, adds `terminal/` to `PYTHONPATH`, and waits on
stderr for `+STRATA_WAITING` (or `+DWARFSTAR_WAITING` for compatibility).
After each turn it saves a snapshot in `<dir>/stage1` through `<dir>/stage4`.

## Grading snapshots

Grade each saved stage in isolation. Each stage includes all requirements from
earlier turns, prints a JSON report, and exits nonzero if any check fails:

```sh
for stage in 1 2 3 4; do
    python3 terminal/strata_agent/qa/grade.py /tmp/ledger-trial "$stage" ledger
done
```

For `prefix`, `grade.py` locates the baseline tests under `fixtures/prefix`
unless `QWEN_QA_SOURCE` is set in the environment.

Run the supplementary ledger replay/conflict/overdraft check against stage 4:

```sh
python3 terminal/strata_agent/qa/recheck_ledger.py /tmp/ledger-trial/stage4
```

## Smoke tests

Run the local offline smoke tests (no LLM server required):

```sh
python3 -m pytest terminal/tests/agent/test_qa_smoke.py
```

## Attribution

Adapted from [`antirez/ds4`](https://github.com/antirez/ds4)
(`tests/qwen4_agent_qa`), copyright (c) 2026 The ds4.c authors,
copyright (c) 2023-2026 The ggml authors, copyright (c) 2023 DeepSeek.
Licensed under the MIT License; see [`LICENSE-ds4`](LICENSE-ds4).
