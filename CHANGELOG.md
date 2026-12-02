# Changelog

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
