"""Per-engine telemetry adapters. Stdlib only, and no adapter may raise.

Every number carries provenance (`source` + `confidence`) because the engines
do not agree on what they publish: MTPLX has a per-token flight recorder, oMLX
logs finished requests, rapid-mlx/mlx only sometimes print a rate, and LM
Studio/Ollama publish no aggregate at all. An unavailable number is `None`
(the UI renders `—`), never a fabricated 0.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

CONF = ("exact", "derived", "none")

# Never read a whole log: these files grow without bound (the MTPLX flight
# recorder was 5.2 MB / 10k ticks when this was written).
TAIL_BYTES = 256 * 1024

_OMLX_LINE = re.compile(
    r"Chat completion: model=([^,\s]+), (\d+) tokens in ([\d.]+)s "
    r"\(([\d.]+) tok/s\), prompt: (\d+)[^\n]*?stream_model_ttft=([\d.]+)s")
_LOG_TPS = re.compile(r"(\d+(?:\.\d+)?)\s*tok/s", re.I)


@dataclass
class Rate:
    engine: str
    source: str = "none"           # "flight" | "stats" | "log" | "http" | "none"
    live_tps: float | None = None  # current request, live sample
    last_tps: float | None = None  # last completed request
    ttft: float | None = None      # seconds, last completed request
    ctx: int | None = None         # prompt/context tokens
    gen: int | None = None         # tokens generated
    thermal: str | None = None
    in_flight: bool = False
    confidence: str = "none"       # one of CONF
    history: list[tuple[float, float]] = field(default_factory=list)


def _tail_bytes(path: Path, cap: int = TAIL_BYTES) -> bytes:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - cap))
            data = fh.read()
        if size > cap:
            # drop the partial first line created by seeking into the middle
            nl = data.find(b"\n")
            data = data[nl + 1:] if nl >= 0 else b""
        return data
    except OSError:
        return b""


def _tail_jsonl(path: Path, cap: int = TAIL_BYTES) -> list[dict]:
    out: list[dict] = []
    for raw in _tail_bytes(path, cap).decode("utf-8", "replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            # a torn final write is normal while the engine is appending
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _log_lines(log: Path, cap: int = TAIL_BYTES) -> list[str]:
    return _tail_bytes(log, cap).decode("utf-8", "replace").splitlines()


def _mtplx_flight(home: Path, port: int, log: Path) -> Rate:
    rate = Rate(engine="mtplx")
    events = _tail_jsonl(home / ".mtplx" / "metrics" / f"flight-{port}.jsonl")
    if not events:
        return rate

    last_end = -1
    for i, ev in enumerate(events):
        if ev.get("ev") == "end":
            last_end = i
    tail = events[last_end + 1:]

    # A request is live when a begin has samples after the last end.
    rid = None
    samples: list[dict] = []
    for ev in tail:
        if ev.get("ev") == "begin":
            rid, samples = ev.get("rid"), []
        elif ev.get("ev") == "s":
            if rid is None:
                rid = ev.get("rid")
            samples.append(ev)

    if rid is not None and samples:
        s = samples[-1]
        rate.in_flight = True
        rate.live_tps = _f(s.get("tps"))
        rate.ctx = _i(s.get("ctx"))
        rate.gen = _i(s.get("gen"))
        rate.thermal = _s(s.get("thermal"))
        rate.history = [(_f(i), _f(s2.get("tps")))
                        for i, s2 in enumerate(samples[-60:])
                        if _f(s2.get("tps")) is not None]

    if last_end >= 0:
        end = events[last_end]
        rate.last_tps = _f(end.get("decode_tok_s"))
        if rate.last_tps is None:
            rate.last_tps = _f(end.get("tps_avg"))
        rate.ttft = _f(end.get("ttft_s"))
        rate.gen = _i(end.get("completion_tokens")) or rate.gen
        rate.ctx = _i(end.get("prompt_tokens")) or rate.ctx
        rate.thermal = _s(end.get("thermal_pressure")) or rate.thermal

    if rate.live_tps is not None or rate.last_tps is not None:
        rate.source = "flight"
        rate.confidence = "exact"
    return rate


def _omlx_stats(home: Path, port: int, log: Path) -> Rate:
    rate = Rate(engine="omlx")
    line = None
    for candidate in (log, home / ".omlx" / "logs" / "server.log"):
        for text in reversed(_log_lines(candidate)):
            if "Chat completion:" in text and _OMLX_LINE.search(text):
                line = _OMLX_LINE.search(text)
                break
        if line:
            break
    if line:
        rate.gen = _i(line.group(2))
        rate.last_tps = _f(line.group(4))
        rate.ttft = _f(line.group(6))
        rate.ctx = _i(line.group(5))
        rate.source = "log"
        rate.confidence = "exact"
        return rate

    try:
        stats = json.loads((home / ".omlx" / "stats.json").read_text())
    except (OSError, json.JSONDecodeError):
        return rate
    tokens = _f(stats.get("total_completion_tokens"))
    dur = _f(stats.get("total_generation_duration"))
    if tokens is not None and dur and dur > 0:
        rate.last_tps = round(tokens / dur, 1)
        rate.source = "stats"
        rate.confidence = "derived"
    return rate


def _log_rate(home: Path, port: int, log: Path) -> Rate:
    rate = Rate(engine="")
    line = None
    for text in reversed(_log_lines(log)):
        if "ABORTING" in text:
            continue
        m = _LOG_TPS.search(text)
        if m:
            line = m
            break
    if line:
        rate.last_tps = _f(line.group(1))
        rate.source = "log"
        rate.confidence = "exact"
    return rate


def _none(home: Path, port: int, log: Path) -> Rate:
    return Rate(engine="")


TELEMETRY = {
    "mtplx": _mtplx_flight,
    "omlx": _omlx_stats,
    "rapid-mlx": _log_rate,
    "mlx": _log_rate,
    "lmstudio": _none,
    "ollama": _none,
}


def read_rate(engine: str, home: Path, port: int, log: Path) -> Rate:
    fn = TELEMETRY.get(engine, _none)
    try:
        rate = fn(Path(home), int(port), Path(log))
        rate.engine = engine
        return rate
    except Exception:
        return Rate(engine=engine)


def _f(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _i(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _s(value) -> str | None:
    return str(value) if value not in (None, "") else None
