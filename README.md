# local-llm

One headless CLI for every local inference engine on this Mac. It lists what is
cached, starts and stops engines, points OpenCode at the right model, benches
prefill and decode against a running engine, and supervises an engine so a
crashed server comes back on its own. The `local-llm` script is the whole
control surface: everything is terminal-only, no GUI is ever opened.

> **Personal tool.** This is a personal control surface for one specific
> machine and workflow, published as-is. Defaults, routing rules, memory
> guards, and every threshold in here encode that machine's constraints —
> treat them as config, not product policy. It is not packaged, supported,
> or tested beyond the machine below.

**Specs this was built and tuned for:**

- MacBook Pro — Apple **M1 Max**, **64 GB** unified memory
- ~1 TB SSD
- macOS on Apple Silicon (MLX is the whole point)
- Python 3.12 (verified 3.12.9); the `local-llm` script is stdlib-only,
  `textual` is the single optional dependency (for `tui`)
- Daily engines: **oMLX** (:8790, primary — multi-model LRU) and **MTPLX**
  (:8007 — verified MTP packs). oMLX's memory guard is pinned at a 52 GB
  ceiling so two heavyweights (~42 GB of weights) stay resident under the
  64 GB cap; the other four engines exist for inventory completeness

Requirement: **macOS on Apple Silicon** (MLX is the whole point). Every engine
is local and optional — installing a model is not required to list, print
health checks, or inspect the inventory. The default engine is MTPLX; the
rest are present so a checked-in config can always be rebuilt.

## Install

Python 3.12 (verified 3.12.9). Place the repo anywhere, then:

```sh
# place the repo at ~/development/local-llm, then:
cd ~/development/local-llm
chmod +x local-llm
ln -s "$PWD/local-llm" ~/.local/bin/local-llm
local-llm --version                    # e.g. local-llm 1.3.0
```

The `~/.local/bin` directory must be on your `PATH`. Optional, for `local-llm tui`:

```sh
uv pip install --python ~/.local/bin/python3 --break-system-packages textual
```

That is the only third-party dependency; the script itself is stdlib-only.

## Quick start

```sh
local-llm list            # cached models by optimal engine
local-llm up mtplx        # start MTPLX (defaults to the optimized Qwen 3.8 pack)
local-llm use inkling     # persist Inkling 2 Mini as the default model
local-llm code            # start the engine, sync OpenCode, attach it
local-llm status          # which engines are up, on what port, serving what
local-llm down            # stop everything
```

`code` attaches OpenCode at the persisted default (or `--model`) unless the
selected engine is already live with that model, in which case it just attaches.
Running `code` with a task starts `opencode run`; without a task it opens the
OpenCode TUI.

## Command reference

`list` (aliases `ls`, `models`) — list cached models by optimal engine.
`local-llm list` · `local-llm list --json`

`up` — start an engine headlessly. `up <engine> [model] [--ctx CTX] [--keep-app]`.
Engine: `mtplx | rapid-mlx | omlx | mlx | lmstudio | ollama`. Model is a name,
repo id or path (default: the engine's default model). `--ctx` (alias
`--context`) sets the context window; default 65536, or `$LOCAL_LLM_CTX`.
`--keep-app` leaves MTPLX.app open and never quits it (MTPLX only).
`local-llm up mtplx` · `local-llm up mtplx inkling --ctx 131072`

`down` — stop engines. `down [engine] [--force]`. Engine defaults to `all`.
`--force` leaves MTPLX.app running (it will report this stop as a crash).
`local-llm down mtplx` · `local-llm down`

`status` — engines, ports and served models. No flags. `local-llm status`

`tui` — live dashboard (Textual; needs `textual`). No flags. `local-llm tui`

`sync` — rebuild `~/.config/opencode/opencode.json` providers from the cache
and live engines. No flags. `local-llm sync`

`use` — persist the default model for `sync` and `code`. `use <model>`.
Alias (`qwen`, `inkling`, `flint`, `gemma`, `raon`), substring, path, or
`<engine>/<model>`. Writes `~/.local/state/local-llm/default.json`.
`local-llm use inkling`

`code` — start the engine and attach OpenCode. `code [--model MODEL] [--keep] [--dry-run] [task ...]`.
`--model` is an alias or `<engine>/<model>` (default: the persisted default).
`--keep` leaves MTPLX.app open (MTPLX only). `--dry-run` prints
engine/model/sync/argv and exits. `--` separates the task from flags.
`local-llm code --dry-run` · `local-llm code -- git status`

`openui` — install the OpenUI Lang skill for generative UI. Subcommands:
`status` (default), `install`, `remove`, `prompt`, `render`. `install` takes
`--force` to overwrite a hand-written skill. `render` takes `--file`/`-f`
(OpenUI Lang file, default stdin) and `--out`/`-o` (HTML output path).
`local-llm openui status` · `local-llm openui install`

`bench` — time prefill + decode on a running engine. `bench <engine> [model] [--runs N] [--max-tokens N] [--tokens N] [--timeout S] [--json-out PATH] [--prompt-file PATH]`.
Model is a served id or substring (default: the only one). Defaults: 3 runs,
64 max tokens, 8192 prompt tokens, 900 s timeout. `--json-out` defaults to
`evals/results/<YYYY-MM-DD>.json`. Refuses a stopped engine and refuses a
model name that does not match exactly one served id.
`local-llm bench omlx qwen3-coder --runs 3`

`stats` — aggregate the MTPLX request log. `stats [--since WHEN] [--json]`.
`--since` accepts `7d`, `24h` or a date (`2026-12-01`); the default is
everything in the log. Reports request count, median/p95/min/max for decode,
prefill, TTFT and elapsed time, plus errors, memory stops, MTP acceptance, tool
parse, thermal pressure and context caps. Reads
`~/.mtplx/logs/request-log-8007.jsonl` by `seek` with a byte cap and tolerates a
torn final line; falls back to `~/.mtplx/metrics/flight-8007.jsonl`. `--json`
prints one object. `local-llm stats --since 30d` · `local-llm stats --json`

`eval` — run a task suite against one local model. `eval [--model ALIAS] [--suite DIR] [--runs N] [--json]`.
`--model` is an alias/substring/`<engine>/<model>` (default: the persisted
default). `--suite` defaults to `evals/suite` beside the script. For each task
and run it copies the task fixture into a throwaway workspace under
`~/.local/state/local-llm/eval/`, runs
`opencode run --standalone --auto --model <engine>/<id> <prompt>`, then runs the
task's `verify` command in that workspace. It never starts or switches engines,
and it refuses a stopped engine, a serving-id mismatch, and a malformed suite
before running anything. Results go to
`evals/results/<YYYY-MM-DD>-<model-slug>/` (a `-2`, `-3` suffix avoids
clobbering) as `results.json` and `summary.md`, with one transcript per run.
`--json` prints only the results object. **Runner and tests are in place; the
suite has not been run against a real model yet, so these are not model
results.** `local-llm eval --model inkling --runs 1`

`logs` — show an engine log. `logs <engine> [-n LINES] [-f]`. `-n` defaults to
40 lines; `-f`/`--follow` tails. `local-llm logs mtplx -f`

`doctor` — check binaries, ports and versions. `doctor [--strict]`. Default
prints the full report (engine binaries, ports, rapid-mlx/mtplx versions and
opencode config state, tui dependency). `--strict` prints only required and
optional failures plus a summary and is meant for health checks.
`local-llm doctor` · `local-llm doctor --strict`

`env` — print local endpoint URLs. No flags. `local-llm env`

`supervise` — install a launchd supervisor that restarts the engine on crash.
`supervise [--engine ENGINE] [--model MODEL] [--dry-run] [--run]`.
`--engine` is an engine alias; `--model` is a name, repo id or path.
`--dry-run` prints the plist and exits. `--run` runs the supervisor loop in
the foreground instead of installing. Default target is the persisted default,
or `--engine`'s default model.
`local-llm supervise --dry-run` · `local-llm supervise --engine mtplx`

`unsupervise` — remove the launchd supervisor. Never stops a model. No flags.
`local-llm unsupervise`

## Engine and port table

| Engine | Port | Role |
|---|---|---|
| MTPLX (`mtplx`) | 8007 | verified MTP packs (MLX only), one chat model per server |
| Rapid-MLX (`rapid-mlx`) | 8000 | Nemotron 3.5 (dormant; no checkpoint cached) |
| oMLX (`omlx`) | 8790 | general MLX, multi-model LRU, headless |
| MLX-LM (`mlx`) | 8080 | stock `mlx_lm.server`, single model |
| LM Studio (`lmstudio`) | 1234 | headless `lms` server |
| Ollama (`ollama`) | 11434 | GGUF (importable) |

Routing (`local-llm list` shows the routed set):

- `mtplx` owns verified MTP packs (draft head + signed runtime contract) — the
  only engine allowed to run them — and also serves any MLX checkpoint in an
  MTPLX model folder as plain autoregressive when it has no MTP weights.
  MTPLX is MLX-only and **never GGUF**.
- `rapid-mlx` owns rapid-mlx-source checkpoints and anything with a
  `nemotron_h` architecture.
- `omlx` is the optimal engine for every other MLX checkpoint (multi-model
  LRU, headless); `mlx` is the single-model stock server and `lmstudio` the
  LM Studio path, both single-model-ish; GGUF goes to `lmstudio`/`ollama`.

The one **heavy** rule: one model >= 15 GB at a time (Qwen 3.8 27B, 19.3 GB,
is the heavy coding pack; Inkling 2 Mini at 14.9 GB sits just under that
threshold and is the heavy/agent model of the two). Both fit in RAM together
only if nothing else is resident.
oMLX snapshots its `--model-dir` at startup, so a newly linked model is
invisible until the server is restarted. LM Studio unloads the current model
before loading a different one, rather than stack two residents.

## Default-model behaviour

`use <model>` writes `~/.local/state/local-llm/default.json` as
`{"model": "<engine>/<provider-id>"}` and `code` runs that model by default.
`sync` rebuilds the OpenCode config and prefers that persisted default — but a
different live MTPLX model wins, because MTPLX serves exactly one chat model
and cannot hot-swap: `sync` names the running MTPLX model as primary rather
than advertise one the server cannot serve. A live MTPLX model always outranks
`default.json`.

## Telemetry provenance

Every number a dashboard or bench prints carries provenance, because the
engines publish different things. Unavailable is `—`, never a fabricated zero.

- `[flight]` — MTPLX per-token flight recorder
  (`~/.mtplx/metrics/flight-<port>.jsonl`); `decode_tok_s` on the `end` event
  is the authoritative rate. Also readable in the bench via the
  `~/.mtplx/logs/request-log-<port>.jsonl` recorder.
- `[log]` — oMLX per-request `Chat completion:` line in
  `~/.omlx/logs/server.log` (exact per-request tok/s and TTFT). Rapid-MLX and
  MLX-LM also surface a `tok/s` log line.
- `[stats]` — oMLX derived average from `~/.omlx/stats.json`
  (`total_completion_tokens / total_generation_duration`); weaker, kept as a
  fallback when no per-request line exists.
- `[—]` — LM Studio and Ollama publish no aggregate; those engines show `—`.

`bench` reads the same per-engine records with byte offsets, never a whole
file, and the provenance JSON's `rows[].source` says which record the figure
came from. `bench` refuses a stopped engine rather than printing a number it
could not measure.

`stats` collapses the MTPLX request log into one sample (`--since` filters by
time): per-metric count, median, p95, min and max, plus error count, MTP
acceptance, tool-parse success and thermal pressure. Measured live 2026-12-03
over 30 days: 541 requests, decode median 22.6 tok/s, acceptance 65.1%.
`bench` measures on demand; `stats` reports what the server actually served.

## Troubleshooting

**Stale oMLX model list after adding a link.** oMLX snapshots `--model-dir`
at startup; a symlink added afterwards is invisible until the server is
restarted. `local-llm logs omlx` will show the old set. Restart it
(`local-llm down omlx && local-llm up omlx`) — that is the intended path, not
a bug.

**MTPLX.app shows a headless server as "Stopped".** The app only mirrors the
daemon it launched, so a server started from the CLI reads as stopped there.
`up`/`down` close the app unless `--keep-app` (up) or `--force` (down) are
passed — but passing them leaves a disagreement in the app. If the app shows a
server as stopped, press Play in the app or let `up`/`down` take the port.

**Port already in use.** Check first:

```sh
local-llm status
lsof -nP -iTCP:<port> -sTCP:LISTEN
```

Usually the owner is by another engine or a stale daemon. `down <engine>`
targets only engines local-llm owns; a foreign owner on the port is printed
and nothing is killed. Stop the owner or the engine itself.

**OpenCode config cache / `sync`.** `code` and `sync` rebuild
`~/.config/opencode/opencode.json` from the cache and live engines. The first
`sync` copies the pre-local-llm config to `~/.config/opencode/opencode.json.bak`
and never overwrites it, so the pristine config survives. If OpenCode shows a
stale model, run `local-llm sync`; a runtime cache in the OpenCode process
itself may still need an OpenCode restart.

**Memory guard refusing a warmup.** If a heavy pack fails to start or its
warmup is refused with insufficient free memory, the machine does not have
enough headroom for another resident model. Start one heavy model at a time
(`down` everything you do not need, then `up` the one model), and let the small
utility models run in oMLX rather than stacking a 20 GB pack next to a 15 GB
model. `local-llm doctor --strict` is the quick health check; the guard
itself is the engine's own. Do not work around it with `--keep-app`
or by shrinking `--ctx`: the warmup wants ~20+ GB and there is no flag that
still lets it succeed.

## Local-agent delegation

Local agents run inside OpenCode, not a separate stack: `opencode run` pointed
at a local model. The verified shape is a bounded task in an isolated
worktree, with a local model:

```sh
opencode run --standalone --auto --worktree=local-task \
  -m mtplx/mtplx-inkling-2-mini-bare-speed-fp16 \
  "Run the tests, fix only the failing import in lltui/status.py. Report the diff."
```

The file reads and retries happen in the local agent's context, not in the
cloud session's. The local model is weaker than the cloud one: delegate the
labour, keep the judgement, and still review the diff. One model per server,
and do not run a local agent against an engine while something else is
switching or benchmarking it. See `docs/DELEGATION.md` for the full pattern
and its limits.

## Tests

```sh
~/.local/bin/python3 -m pytest -q
```

Stdlib-only, no network: the suite stubs the binaries and ports. The
suite prints the current count (Python 3.12.9).
