# Changelog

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
