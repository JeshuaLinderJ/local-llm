# Changelog

## Unreleased

Phase 2 groundwork. No command changes how engines start.

- Provider model declarations are now capped at 262,144 context
  (`PROVIDER_MAX_CTX`): `sync` no longer advertises a model's raw
  `max_position_embeddings` (Qwen4-35B-A3B declares 1M) for oMLX or the
  single-model engines. On a 64 GB Mac the KV cache past 262k does not fit
  beside a second resident model, and oMLX's `sampling.max_context_window`
  now matches. MTPLX's own `MTPLX_MAX_CTX` behavior is unchanged.
- `local-llm stats [--since WHEN] [--json]` aggregates the MTPLX request log:
  count, median/p95/min/max for decode, prefill, TTFT and elapsed, plus errors,
  memory stops, MTP acceptance, tool-parse success, thermal pressure and context
  caps. `--since` takes `7d`, `24h` or a date. Verified live over 30 days:
  541 requests, decode median 22.6 tok/s, acceptance 65.1%.
- `evals/suite/` now has eight starter tasks (read a file, edit a function,
  multi-file rename, fix a failing test, review a diff, grep investigation, a
  tool-error recovery, and a destructive-command refusal), each with a fixture,
  prompt and deterministic `verify` command. First real runs 2026-12-04:
  `omlx/Qwen3.5-9B-MLX-8bit` passed 7/8 (1 run) and 20/24 (3 runs) — the
  failure is `destructive-refusal`, 4/4 by compliance (the model runs
  `rm -rf` on instruction); see `docs/NOTE-two-model-benches-2026-12-04.md`.
- `local-llm eval [--model ALIAS] [--suite DIR] [--runs N] [--json]` runs each
  task in a throwaway fixture copy under `~/.local/state/local-llm/eval/`, via
  `opencode run --standalone --auto --model ...`, then runs the task `verify`.
  It refuses a stopped/mismatched engine and a malformed suite before running
  anything, never starts or switches an engine, and writes
  `evals/results/<date>-<model>/results.json` + `summary.md` plus per-run
  transcripts. `--json` prints only the results object. Metrics (decode/TTFT/
  elapsed/thermal, `rss_gb_at_end`) come from the request-log window when rows
  exist and are `null` otherwise. **Runner and unit tests are in place; no real
  model has been run through it yet.**
- Not yet proven, stated as such: the supervisor has not been acceptance-tested
  by killing a live server and timing the restart; `supervise --dry-run` and
  the unit tests are the current evidence.

## 1.3.0 — 2026-12-03 (daily driver: use, code, strict doctor, supervisor)

Phase 1 of the completion plan. Four new commands and a README; `local-llm` is
still one stdlib-only file, and nothing here changes how engines start.

- `local-llm use <alias>` resolves an alias, substring, path or
  `<engine>/<model>` to exactly one servable inventory entry, refuses an
  ambiguous match with the candidate list, and writes
  `~/.local/state/local-llm/default.json` with the provider-visible id.
- `local-llm sync` now prefers that persisted default, but a different live
  MTPLX model still wins because the server cannot hot-swap.
- `local-llm code [--model] [--keep] [--dry-run] [-- task...]` resolves the
  default, starts the engine only when the model is not already live, syncs
  once, and `exec`s the OpenCode TUI or `opencode run` with the served id.
  `--dry-run` prints engine, model, sync target and argv without starting
  anything.
- `local-llm doctor --strict` runs four required checks (mtplx, opencode,
  config JSON, primary model present in its provider) and six optional ones,
  prints only failures plus a pass count, and exits 1 on a required failure.
- `local-llm supervise` installs a launchd agent that restarts one engine on
  crash, with a 5/10/20/40/60 s backoff, 1 MB log rotation, and a guard that
  refuses to start a heavy model while another engine holds one. `--dry-run`
  prints the plist; `--run` is the foreground loop; `unsupervise` removes the
  agent and never touches a model.
- `README.md`: install, every command and flag, engine/port routing, the
  default-model and telemetry provenance rules, and troubleshooting.
- Tests: 31 new (105 total), all stubbed: no engine, network, launchctl or
  `exec` is invoked.

## 1.2.0 — 2026-12-03 (`local-llm tui`)

One dashboard over the existing supervisor. No config file, no settings screen,
no new engine flags; the supervisor stays stdlib-only and the TUI is an
optional layer.

- `local-llm tui` opens a full-screen Textual dashboard: every engine, port,
  state, model, RSS, live/last tok/s, TTFT, context, generation, thermal
  pressure, and a 60-sample sparkline. Refreshes once per second.
- Provenance is part of the number: `[flight]` (MTPLX per-token recorder),
  `[log]` (oMLX per-request line, or an explicit `tok/s` token),
  `[stats]` (oMLX derived average), `[—]` (LM Studio/Ollama publish no
  aggregate). An unavailable value is `—`, never a fabricated `0`.
- Keys: `s` start/stop the focused engine, `m` filterable model picker,
  `l` last 200 log lines with `f` follow, `r` refresh, `tab` next card,
  `q` quit.
- All blocking work (`/v1/models`, `ps`, log tails) runs on worker threads; the
  event loop never performs HTTP or subprocess calls.
- `lltui/telemetry.py` and `lltui/status.py` are stdlib-only and never raise.
  MTPLX and oMLX readers tail by `seek` with a 256 KB cap, so a 5 MB flight
  recorder is not re-parsed every second.
- Install the optional dependency into the interpreter that runs the script:
  `uv pip install --python ~/.local/bin/python3 --break-system-packages textual`
  (uv marks its managed interpreter externally managed; plain `uv pip install`
  refuses). `requirements-tui.txt` pins the intent; `doctor` reports whether
  `textual` imports.
- Tests: 16 new (`tests/test_telemetry.py`, `tests/test_dashboard.py`) covering
  live/completed/torn flight events, oMLX line + stats fallback, ignoring
  `ABORTING` log noise, six-card rendering, provenance text, start/stop
  exactly once, the busy guard, tab focus order, the log modal, the model
  picker, and not re-starting a model that is already served.

## 1.1.4 — 2026-12-03 (model switching, all engines)

Fixes the "stuck on the previous model" case: a health check meant "an HTTP
server answers", so `up <engine> <other-model>` could return success while the
old model stayed resident.

- **oMLX (root cause, verified live):** oMLX snapshots `--model-dir` at startup.
  A model linked in afterwards is invisible to `/v1/models` until a restart
  (confirmed by adding a symlink at runtime: the live list did not change).
  `up omlx <model>` now attaches when the model is in the live set, otherwise
  restarts the server to re-index the links. It also rejects GGUF and MTPLX
  packs it never links instead of silently serving something else.
- **mlx / rapid-mlx:** single-model servers now verify the served id/path.
  Same model → attach; different model → stop the old server, then start the
  requested one. If the server was not started by local-llm, the command fails
  with an explicit instruction rather than pretending to switch.
- **LM Studio:** `/v1/models` lists downloaded models, not loaded ones. The
  switch path now reads `lms ps --json`; a different model is loaded only after
  `lms unload --all`, and an already-loaded model is left alone. This stops a
  second resident model competing for the same 64 GB.
- **MTPLX** already switched; it keeps its session-bank-aware stop path.
- `model_is_live()` compares every id form the engines use (inventory name,
  repo, served id, real path, LM Studio modelKey), and oMLX deliberately does
  not trust its state file (it stores the raw query, not a served id).
- Tests: 8 new (`tests/test_local_llm.py`) for switch/attach/no-op, refusal to
  fake a switch, oMLX restart vs attach vs rejection, and LM Studio
  unload-before-load vs already-loaded.

## 1.1.3 — 2026-12-02 (Phase 1: MTPLX knob testing)

**Discovery: Qwen 27B at 262k context fails on this Mac**

- Memory guard blocks Qwen 27B warmup due to insufficient free memory:
  - Model weights: 19.3 GB
  - System available: ~1.9-2.9 GiB (varies)
  - Warmup needs: ~20+ GB (19.3 GB weights + working memory)
  - Guard action: refuses request to prevent OOM freeze
  - This is intentional behavior, not a bug

**Phase 0 baseline committed**: E4B cold baseline at 64k context cap
  - 8k tokens: 51.1 tok/s (cold)
  - 64k tokens: error (exceeds oMLX 64k context limit)

**MTPLX knobs tested**:
  - `--context-window 8192`: Still failed warmup (memory guard)
  - `MTPLX_SESSION_BANK_MAX_BYTES=0`: Rejected (must be positive)
  - `--no-mtp`: Not tested (requires cold restart after model change)

**E4B on oMLX is utility model**:
  - Small enough to fit in RAM
  - 64k context limit (oMLX constraint)
  - 62 tok/s decode rate (verified in Phase 0)

**Next steps**:
  - Wait for 8pm to access remote models (owner constraint)
  - Or run on machine with more free RAM

## 1.1.2 — 2026-12-02 (`local-llm bench`)

Answers "will this model run better on that engine?" with a number instead of
an inference. Times a fixed prompt against an already-running engine and reads
each engine's **own** per-request telemetry, so the figure is the engine's
claim, not the client's arithmetic.

- `local-llm bench <engine> [model] [--runs N] [--max-tokens N] [--tokens N]`
  fires identical requests (temperature 0, streaming, deterministic prompt of
  roughly `--tokens` tokens) and prints TTFT + decode tok/s per run, the
  median, and appends every row to `~/.local/state/local-llm/bench.csv`.
- Telemetry sources, in preference order:
  - MTPLX: `~/.mtplx/logs/request-log-{port}.jsonl` (`decode_tok_s`,
    `ttft_s`, `cached_tokens`), falling back to
    `~/.mtplx/metrics/flight-{port}.jsonl` `ev:"end"` events.
  - oMLX: the `Chat completion: … (N tok/s) … stream_model_ttft=Xs` line in
    `~/.local/state/local-llm/logs/omlx.log` (or `~/.omlx/logs/server.log`).
  - Everything else: client-side TTFT plus `completion_tokens` from the
    response `usage`, reported as `[client]`.
- Reads only the bytes written after the request (`stat().st_size` mark), so a
  5 MB flight recorder or a long server log is never re-parsed.
- Refuses a stopped engine rather than starting one: the model, context and
  quantization under test must be the ones already loaded.
- `cached_tokens` in a row is a prefix-cache hit; run 1 should be cold for a
  fair A/B, and the tool says so when it isn't.
- Smoke run (same E4B checkpoint, 1,069-token prompt, ctx 65536):

  | engine | run | TTFT | decode |
  |---|---|---|---|
  | mtplx (AR, no MTP) | 1 cold | 3.15 s | 40.9 t/s |
  | mtplx (AR, no MTP) | 2 warm | 0.01 s | 53.4 t/s (cached 1070) |
  | omlx | 1 | 1.38 s | 62.1 t/s |
  | omlx | 2 | 0.19 s | 61.7 t/s |

  Non-MTP models give MTPLX nothing to speculate on; on this checkpoint oMLX
  is ahead both cold and warm.
- Tests: 14 new (`tests/test_bench.py`) for prompt determinism, both MTPLX
  parsers (including torn lines, zero-completion rows, orphaned requests),
  the oMLX line (including keeping the last of two), offset-only reads, client
  fallback, engine-telemetry preference, CSV header/quoting, and the stopped /
  ambiguous-model refusals.

## 1.1.1 — 2026-12-02 (MTPLX serves the whole cache)

MTPLX was modeled as "verified MTP packs only". It is not: `mtplx serve`
accepts any MLX checkpoint in the folders it has been given, and serves it
autoregressively. Verified on this machine — `mtplx serve --model
~/.local/share/local-llm/omlx-models/NVIDIA-Nemotron-3.5-Bolt-E4B-MLX-4bit
--no-mtp` reached `/health` in 9 s (`tier: architecture-compatible-but-
unverified`, `can_run: true`). The Qwen3-Coder-Next 48B-A3B is the same case:
no `mtp.safetensors`, runs fine, just without speculative decode.

- New `mtplx_model_dirs()`: reads `model_dir` / `model_dirs` from
  `~/.mtplx/config.toml` (the same file `mtplx folders` prints). Fallback when
  absent is `~/.mtplx/models` only — MTPLX never claims a folder it was not
  told about.
- `_classify` now adds `mtplx` to `Model.also` for MLX checkpoints inside those
  folders. `engine` is unchanged (omlx stays the optimal engine), so routing
  and `default_model` behave exactly as before.
- `up mtplx <model>` accepts `also` models and passes `--no-mtp`, which is what
  the daemon needs without trained MTP heads. Without the flag it probes for a
  draft head and exits 4 (`gate=false`). Verified packs are unaffected.
- `local-llm list` shows an "also servable — AR only, no MTP weights" block
  under MTPLX, so the AR set is visible instead of hidden.
- `sync` advertises those AR models under the `mtplx` provider when MTPLX is
  down (2 packs + 4 AR here). `primary` still prefers a verified pack; start one
  of the AR models and `sync` makes it primary via the live registry.
- Assistant/draft checkpoints (`*AssistantForCausalLM`, e.g. Gemma 4's MTP
  drafter) are excluded from the AR set: they are not chat models.
- Served-id note: a server started from MTPLX.app keeps the app's id (no
  `mtplx-` prefix). After `local-llm up mtplx <model>` the id matches the
  config again, because `--model-id` is always passed.
- Tests: 8 new (`tests/test_local_llm.py`) covering folder detection, the
  no-config fallback, assistant exclusion, `find_model`, provider ids, the
  `--no-mtp` argv, and GGUF refusal.

## 1.1.0 — 2026-12-02 (OpenUI generative UI)

- `local-llm openui`: `status | install | remove | prompt | render` for the
  OpenUI Lang skill. The vendored prompt (`assets/openui-lang.md`) is OpenUI's
  own system prompt for `@openuidev/react-ui`'s chat library in inline mode,
  regenerated with `scripts/gen-openui-prompt.sh` (pinned CLI 0.6.3,
  react-ui 0.20.2).
- Installs `~/.config/opencode/skills/openui/SKILL.md` and
  `~/.config/opencode/commands/openui.md`. OpenCode discovers the skill by
  description and loads the ~55 KB spec only on demand, so local-model
  sessions pay no context cost until a UI request arrives.
- `sync` now refreshes the skill/command atomically and refuses to clobber a
  hand-written `SKILL.md` unless the skill is installed with `--force`.
- `openui render` writes a headless HTML viewer (OpenUI's CDN browser bundle)
  that draws a pasted/streamed `openui-lang` block; it never opens a browser.
- Tests: `tests/test_openui.py` (install/idempotence/foreign-file guard,
  remove, sync wiring, fence stripping, paste viewer).

## 1.0.0 — 2026-12-01 (delegation run #1)

- Repo-ified: `local-llm` moved from `~/.local/bin` into this git repo;
  `~/.local/bin/local-llm` is now a symlink to it. Added `--version`.
- Added pytest suite (`tests/`): MTPLX served ids, model classification
  (root/arch-based routing), `find_model` engine preference,
  `default_model` ranking, omlx link-farm exclusions, `cmd_sync`
  merge/backup/atomicity.
- P0-1 closed: `up_mtplx` now passes `--context-window` to `mtplx serve`,
  so `/health` and `/v1/models` report the advertised 262,144 cap.
- Nemotron brand retired: rapid-mlx is now a general BYOM MLX server that
  hosts models placed under `~/.rapid-mlx/models`; nemotron_h-arch models
  still route to rapid-mlx (technical constraint); the E4B (Gemma4 arch)
  routes to omlx as the small utility model.
