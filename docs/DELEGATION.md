# Delegating work to a local agent

Date: 2026-12-03. Status: **verified working** on this machine.

## The short answer

Yes. The harness already exists: **OpenCode itself**, pointed at a local model.
No Hermes install is required. Hermes is just one of the agent CLIs Sushi can
launch (`sushi launch hermes`); OpenCode and Codex are on the same list, and
OpenCode is already installed.

Verified call (MTPLX was serving Inkling at the time):

```sh
opencode run --standalone --auto \
  -m mtplx/mtplx-inkling-2-mini-bare-speed-fp16 \
  "Reply with exactly: LOCAL_OK"
# -> LOCAL_OK
```

## The pattern that actually saves cloud context

Run the local agent in an isolated worktree, give it a bounded task, and read
only its final summary and diff. The file reads, test runs and retries happen in
the local agent's context, not in this session's.

```sh
# 1. isolate: a worktree, not the live tree
opencode run --standalone --auto --worktree=local-task \
  -m mtplx/mtplx-inkling-2-mini-bare-speed-fp16 \
  "Run the test suite, then fix only the failing import in lltui/status.py. \
   Do not touch other files. Report the diff and the test result."

# 2. read the result, not the transcript
git -C <worktree> diff
```

`--format json` gives machine-readable output if the result needs parsing.
`--archived` keeps scripted runs out of the session list.

## What it is good for, and what it is not

Good:

- bounded, verifiable work: run tests, apply a mechanical refactor, summarize a
  file, write a fixture, reproduce a bug with a failing test;
- reading a large tree and returning a short answer;
- anything where the local model can be checked by a diff or a test.

Not good:

- open-ended design or judgement;
- work that needs the cloud model's reasoning quality;
- tasks with no verifiable stopping condition.

The local model is weaker than the cloud one. Delegate the *labour*, keep the
*judgement*. And still review the diff; a local agent that "passes" can be
wrong in ways the tests do not cover.

## Engine and memory rules

- One model per server. MTPLX/omlx/rapid-mlx serve one model at a time; do not
  point a local agent at an engine while switching it for something else.
- Sushi is the exception in size, not in rule: `sushi serve` loads on demand,
  and `sushi launch opencode` points OpenCode at it.
- Do not run a local agent and a benchmark against the same engine at once;
  the rates will be wrong and the second load may OOM.
- Prefer a worktree. The live tree has uncommitted handoff notes; a local agent
  with `--auto` should not be editing it while this session is also working.

## Why not the `subagent` tool

`subagent` spawns a child session in the cloud, with a fresh context. It saves
*this* session's context, but it still uses the cloud model and its limits. It
is not a local agent. Use `subagent` for parallel cloud research; use
`opencode run -m <local>` for local labour.

## If a dispatcher is wanted

A `local-llm delegate <model> <task>` wrapper is small: resolve the engine and
served id, start it if needed, create a worktree, run `opencode run`, then print
the diff, the test result and the log path. That is the "agent control harness"
— a thin wrapper, not a new system. Build it only if the shell pattern becomes
tedious; the pattern above already works today.
