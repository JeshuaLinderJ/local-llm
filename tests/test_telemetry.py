"""Telemetry adapters: real fixture shapes, no engine required."""
import json

from lltui.telemetry import read_rate


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_mtplx_live_sample(tmp_path):
    rows = [
        {"ev": "begin", "rid": "r1", "model": "m", "prompt_tokens": 10},
        {"ev": "s", "rid": "r1", "gen": 3, "tps": 9.5, "ctx": 13, "thermal": "nominal"},
        {"ev": "s", "rid": "r1", "gen": 4, "tps": 9.0, "ctx": 14, "thermal": "fair"},
    ]
    _write(tmp_path / ".mtplx/metrics/flight-8007.jsonl", rows)
    rate = read_rate("mtplx", tmp_path, 8007, tmp_path / "x.log")
    assert rate.source == "flight" and rate.confidence == "exact"
    assert rate.in_flight is True
    assert rate.live_tps == 9.0
    assert rate.ctx == 14 and rate.gen == 4
    assert rate.thermal == "fair"
    assert [t for _, t in rate.history] == [9.5, 9.0]


def test_mtplx_completed_request(tmp_path):
    rows = [
        {"ev": "begin", "rid": "r1", "prompt_tokens": 12},
        {"ev": "s", "rid": "r1", "tps": 40.0, "gen": 1},
        {"ev": "end", "rid": "r1", "decode_tok_s": 16.6, "ttft_s": 44.0,
         "completion_tokens": 18, "prompt_tokens": 8453, "thermal_pressure": "nominal"},
    ]
    _write(tmp_path / ".mtplx/metrics/flight-8007.jsonl", rows)
    rate = read_rate("mtplx", tmp_path, 8007, tmp_path / "x.log")
    assert rate.in_flight is False
    assert rate.last_tps == 16.6
    assert rate.ttft == 44.0
    assert rate.ctx == 8453 and rate.gen == 18
    assert rate.thermal == "nominal"


def test_mtplx_torn_final_line_keeps_prior(tmp_path):
    p = tmp_path / ".mtplx/metrics/flight-8007.jsonl"
    p.parent.mkdir(parents=True)
    good = json.dumps({"ev": "end", "rid": "r1", "decode_tok_s": 5.0})
    p.write_text(good + "\n" + '{"ev":"s","rid":"r2"')
    rate = read_rate("mtplx", tmp_path, 8007, p)
    assert rate.last_tps == 5.0


def test_missing_and_unknown_never_raise(tmp_path):
    assert read_rate("mtplx", tmp_path, 8007, tmp_path / "x.log").source == "none"
    rate = read_rate("nope", tmp_path, 1, tmp_path / "x.log")
    assert rate.source == "none" and rate.engine == "nope"


def test_log_rate_ignores_aborting_line(tmp_path):
    log = tmp_path / "rapid-mlx.log"
    log.write_text("ABORTING orphaned request (1 tokens generated in 28.0s)\n")
    rate = read_rate("rapid-mlx", tmp_path, 8000, log)
    assert rate.last_tps is None and rate.source == "none"


def test_log_rate_reads_explicit_tps(tmp_path):
    log = tmp_path / "mlx.log"
    log.write_text("first 12.5 tok/s\nlater 33.0 tok/s\n")
    rate = read_rate("mlx", tmp_path, 8080, log)
    assert rate.last_tps == 33.0
    assert rate.source == "log" and rate.confidence == "exact"


def test_omlx_reads_the_last_per_request_line(tmp_path):
    log = tmp_path / "omlx.log"
    log.write_text(
        "Chat completion: model=a, 10 tokens in 1.0s (10.0 tok/s), prompt: 5, "
        "finish_reason=stop, max_tokens=1, request_max_tokens=None, "
        "stream_model_ttft=0.5s\n"
        "Chat completion: model=b, 117 tokens in 4.83s (60.1 tok/s), prompt: 473, "
        "finish_reason=stop, max_tokens=32768, request_max_tokens=None, "
        "stream_model_ttft=2.88s\n")
    rate = read_rate("omlx", tmp_path, 8790, log)
    assert rate.last_tps == 60.1
    assert rate.ttft == 2.88
    assert rate.gen == 117 and rate.ctx == 473
    assert rate.source == "log" and rate.confidence == "exact"


def test_omlx_falls_back_to_stats_average(tmp_path):
    home = tmp_path
    (home / ".omlx").mkdir()
    (home / ".omlx/stats.json").write_text(json.dumps({
        "total_completion_tokens": 200, "total_generation_duration": 4.0}))
    rate = read_rate("omlx", home, 8790, tmp_path / "missing.log")
    assert rate.last_tps == 50.0
    assert rate.source == "stats" and rate.confidence == "derived"


def test_lmstudio_and_ollama_publish_nothing(tmp_path):
    for engine in ("lmstudio", "ollama"):
        rate = read_rate(engine, tmp_path, 1234, tmp_path / "x.log")
        assert rate.source == "none" and rate.last_tps is None
