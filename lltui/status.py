"""Engine status probing for the dashboard.

This is the old `local-llm status` body, moved behind a `Ctx` of callables so
the TUI never imports the supervisor script (which is symlinked and stdlib-only).
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .telemetry import Rate, read_rate


@dataclass
class EngineStatus:
    engine: str
    label: str
    port: int
    up: bool
    pid: int | None = None
    rss_gb: float | None = None
    models: list[str] = field(default_factory=list)
    owned_by_app: bool = False
    rate: Rate = field(default_factory=lambda: Rate(engine=""))


@dataclass
class Ctx:
    engines: dict[str, dict]
    home: Path
    logs_dir: Path
    models: Callable[[], list]
    healthy: Callable[[str], bool]
    served: Callable[[str], list[dict]]
    state: Callable[[str], dict | None]
    start: Callable[[str, str | None, int | None], int]
    stop: Callable[[str], bool]
    app_owned: Callable[[str], bool] | None = None
    tick: float = 1.0


def _rss_gb(pid: int | None) -> float | None:
    if not pid:
        return None
    try:
        r = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)],
                           capture_output=True, text=True, timeout=5)
        kb = int((r.stdout or "").strip().splitlines()[0])
        return round(kb / 1048576, 1)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def _inventory(models: list, engine: str) -> list[str]:
    names = []
    for m in models:
        if getattr(m, "engine", None) == engine or engine in (getattr(m, "also", None) or []):
            names.append(getattr(m, "name", ""))
    return [n for n in names if n]


def probe(ctx: Ctx, engine: str, inventory: list | None = None) -> EngineStatus:
    meta = ctx.engines.get(engine) or {}
    up = False
    try:
        up = bool(ctx.healthy(engine))
    except Exception:
        up = False
    st = {}
    try:
        st = ctx.state(engine) or {}
    except Exception:
        st = {}
    pid = st.get("pid")
    served: list[dict] = []
    if up:
        try:
            served = list(ctx.served(engine) or [])
        except Exception:
            served = []
    names = [str(m.get("id")) for m in served if m.get("id")]
    if not names and st.get("model"):
        names = [str(st["model"])]
    if inventory is None:
        try:
            inventory = list(ctx.models() or [])
        except Exception:
            inventory = []
    owned = False
    try:
        owned = bool(ctx.app_owned(engine)) if ctx.app_owned else bool(st.get("owned_by_app"))
    except Exception:
        owned = False
    return EngineStatus(
        engine=engine,
        label=str(meta.get("label") or engine),
        port=int(meta.get("port") or 0),
        up=up,
        pid=int(pid) if pid else None,
        rss_gb=_rss_gb(int(pid) if pid else None),
        models=names or _inventory(inventory, engine),
        owned_by_app=owned,
        rate=read_rate(engine, ctx.home, int(meta.get("port") or 0),
                       ctx.logs_dir / f"{engine}.log"),
    )


def probe_all(ctx: Ctx, inventory: list | None = None) -> list[EngineStatus]:
    if inventory is None:
        try:
            inventory = list(ctx.models() or [])
        except Exception:
            inventory = []
    return [probe(ctx, engine, inventory) for engine in ctx.engines]
