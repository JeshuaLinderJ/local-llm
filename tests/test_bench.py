"""Bench telemetry: parse each engine's own per-request record. No network."""
import json

import pytest


# ------------------------------------------------------------------ prompt
def test_bench_prompt_is_deterministic_and_sized(llm):
    a = llm.bench_prompt(1024)
    assert a == llm.bench_prompt(1024)
    # ~4 chars per token, so 1024 tokens lands near 4096 chars (+ the wrapper)
    assert 3500 < len(a) < 5000
    assert a.count("\n") >= 10


# ------------------------------------------------------- mtplx request log
MTPLX_ROW = {
    "logged_at_s": 1796190490.0, "prompt_tokens": 8437, "cached_tokens": 0,
    "new_prefill_tokens": 8437, "completion_tokens": 64, "ttft_s": 21.5,
    "prompt_tps": 392.0, "decode_tok_s": 0.72, "request_client_hint": None,
}


def test_parse_mtplx_request_log_takes_the_completed_row(llm):
    txt = (json.dumps({"completion_tokens": 1, "decode_tok_s": 0.0}) + "\n"
           + json.dumps(MTPLX_ROW) + "\n"
           + '{"torn": ')  # a half-written tail must not break the parse
    got = llm._parse_mtplx(txt, "request-log")
    assert got["tps"] == 0.72 and got["ttft"] == 21.5
    assert got["prompt"] == 8437 and got["gen"] == 64
    assert got["source"] == "request-log"


def test_parse_mtplx_skips_zero_completion_rows(llm):
    assert llm._parse_mtplx(json.dumps({"completion_tokens": 0, "decode_tok_s": 0.0}), "request-log") == {}


def test_parse_mtplx_flight_end_event(llm):
    end = {"ev": "end", "reason": "stop", "gen": 26, "prompt_tokens": 12962,
           "cached_tokens": 2048, "decode_tok_s": 16.56, "ttft_s": 43.9}
    txt = (json.dumps({"ev": "s", "gen": 5, "tps": 0.8}) + "\n"
           + json.dumps(end) + "\n")
    got = llm._parse_mtplx(txt, "flight")
    assert got["tps"] == 16.56 and got["cached"] == 2048
    assert got["note"] == "stop" and got["source"] == "flight"


def test_parse_mtplx_flight_ignores_orphaned_without_rate(llm):
    txt = json.dumps({"ev": "end", "reason": "orphaned", "cancelled": True, "gen": 38})
    assert llm._parse_mtplx(txt, "flight") == {}


# ------------------------------------------------------------------- omlx
OMLX_LINE = (
    "2026-12-02 01:58:39,119 - omlx.server - INFO - Chat completion: "
    "model=NVIDIA-Nemotron-3.5-Bolt-E4B-MLX-4bit, 117 tokens in 4.83s "
    "(60.1 tok/s), prompt: 473, finish_reason=stop, max_tokens=32768, "
    "request_max_tokens=None, stream_model_ttft=2.88s, stream_visible_ttft=2.91s\n"
)


def test_parse_omlx_two_requests_keeps_the_last(llm):
    txt = OMLX_LINE + OMLX_LINE.replace("473", "900").replace("60.1", "55.5")
    got = llm._parse_omlx(txt)
    assert got["tps"] == 55.5 and got["ttft"] == 2.88
    assert got["prompt"] == 900 and got["gen"] == 117
    assert got["source"] == "omlx-log"


def test_parse_omlx_ignores_other_lines(llm):
    assert llm._parse_omlx("INFO: 127.0.0.1 - GET /v1/models 200\n") == {}


# -------------------------------------------------------------- mechanics
def test_bench_mark_only_reads_new_bytes(llm, tmp_path, monkeypatch):
    log = tmp_path / "server.log"
    log.write_text("old line\n")
    monkeypatch.setattr(llm, "bench_paths", lambda engine: {"server-log": log})
    mark = llm.bench_mark("omlx")
    assert mark == {"server-log": 9}

    with log.open("a") as fh:
        fh.write(OMLX_LINE)
    assert llm.bench_telemetry("omlx", mark)["tps"] == 60.1


def test_bench_telemetry_absent_is_empty(llm, monkeypatch):
    monkeypatch.setattr(llm, "bench_paths", lambda engine: {})
    assert llm.bench_telemetry("mlx", {}) == {}


def test_bench_row_falls_back_to_client_measurements(llm):
    client = {"ttft": 2.0, "elapsed": 6.0, "chunks": 40,
              "usage": {"prompt_tokens": 100, "completion_tokens": 40}}
    row = llm._bench_row("mlx", "m", 1, 32768, client, {})
    assert row["source"] == "client"
    assert row["tps"] == pytest.approx(10.0)  # 40 tokens over 4s of decode
    assert row["prompt_tokens"] == 100


def test_bench_row_prefers_engine_telemetry(llm):
    client = {"ttft": 9.9, "elapsed": 20.0, "chunks": 1, "usage": {}}
    tel = {"tps": 0.72, "ttft": 21.5, "prompt": 8437, "gen": 64,
           "cached": 0, "source": "request-log", "note": ""}
    row = llm._bench_row("mtplx", "m", 1, 262144, client, tel)
    assert row["tps"] == 0.72 and row["source"] == "request-log"
    assert row["prompt_tokens"] == 8437


def test_bench_csv_header_once(llm, tmp_path, monkeypatch):
    csv = tmp_path / "bench.csv"
    monkeypatch.setattr(llm, "BENCH_CSV", csv)
    llm._bench_csv({"engine": "omlx", "tps": 1.5, "note": "a,b"})
    llm._bench_csv({"engine": "omlx", "tps": 2.5})
    lines = csv.read_text().splitlines()
    assert lines[0].startswith("ts,engine,model,run,ctx,ttft_s,tps")
    assert len(lines) == 3
    assert '"a,b"' in lines[1]  # commas in a note stay inside one field


def test_cmd_bench_refuses_a_stopped_engine(llm, monkeypatch):
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: False)
    args = llm.argparse.Namespace(engine="mtplx", model=None, runs=1,
                                  max_tokens=8, tokens=64, timeout=10)
    assert llm.cmd_bench(args) == 1


def test_cmd_bench_needs_one_matching_model(llm, monkeypatch):
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: True)
    monkeypatch.setattr(llm, "served_models", lambda engine: [
        {"id": "a"}, {"id": "b"}])
    args = llm.argparse.Namespace(engine="omlx", model=None, runs=1,
                                  max_tokens=8, tokens=64, timeout=10)
    assert llm.cmd_bench(args) == 2


# --------------------------------------------------------- provenance JSON
def test_bench_provenance_reads_the_last_request(llm, tmp_path, monkeypatch):
    log = tmp_path / "request-log.jsonl"
    log.write_text(json.dumps({
        "completion_tokens": 10, "decode_tok_s": 5.0,
        "paged_kv_quant_mode": "q8", "peak_memory_bytes": 123,
        "finish_reason": None, "finish_stop_origin": "stop",
        "session_cache_hit": True, "accepted_drafts": 6, "drafted_tokens": 10,
    }) + "\n")
    monkeypatch.setattr(llm, "bench_paths", lambda engine: {"request-log": log})
    got = llm._bench_provenance("mtplx", {"request-log": 0})
    assert got["paged_kv_quant_mode"] == "q8"
    assert got["peak_memory_bytes"] == 123
    assert got["finish_reason"] == "stop"
    assert got["session_cache_hit"] is True
    assert got["mtp_acceptance"] == pytest.approx(0.6)


def test_bench_provenance_missing_fields_stay_null(llm, tmp_path, monkeypatch):
    log = tmp_path / "request-log.jsonl"
    log.write_text(json.dumps({"completion_tokens": 1, "decode_tok_s": 1.0}) + "\n")
    monkeypatch.setattr(llm, "bench_paths", lambda engine: {"request-log": log})
    got = llm._bench_provenance("mtplx", {"request-log": 0})
    assert got == {k: None for k in llm._PROV_KEYS}


def test_bench_json_writes_provenance(llm, tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "read_state", lambda engine: {"cmd": ["x"], "model": "m"})
    monkeypatch.setattr(llm, "_git_provenance", lambda root: {"sha": "abc", "dirty": True})
    rows = [{"tps": 10.0, "ttft_s": 1.0}, {"tps": 20.0, "ttft_s": 3.0}]
    provs = [{"paged_kv_quant_mode": None}]
    args = llm.argparse.Namespace(runs=2, tokens=64, max_tokens=8,
                                  json_out=str(tmp_path / "out.json"))
    path = llm._bench_json("mtplx", "m", 4096, rows, provs, None, args)
    doc = json.loads(path.read_text())
    assert doc["schema_version"] == 1
    assert doc["served_model_id"] == "m"
    assert doc["launch"]["cmd"] == ["x"]
    assert doc["git"] == {"sha": "abc", "dirty": True}
    assert doc["median_decode_tok_s"] == 15.0
    assert doc["median_ttft_s"] == 2.0
    assert doc["provenance"] == {"paged_kv_quant_mode": None}
    assert doc["error"] is None


def test_bench_json_path_defaults_to_evals_results(llm, tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_REPO_ROOT", tmp_path)
    path = llm._bench_json_path(None)
    assert path.parent == tmp_path / "evals/results"
    assert path.suffix == ".json"


def test_cmd_bench_writes_json_on_failure(llm, tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: True)
    monkeypatch.setattr(llm, "served_models", lambda engine: [{"id": "m"}])
    monkeypatch.setattr(llm, "bench_mark", lambda engine: {})
    monkeypatch.setattr(llm, "bench_client",
                        lambda url, payload, timeout: {"error": "boom"})
    monkeypatch.setattr(llm, "read_state", lambda engine: {"cmd": ["x"]})
    out = tmp_path / "fail.json"
    args = llm.argparse.Namespace(engine="mtplx", model=None, runs=1,
                                  max_tokens=8, tokens=64, timeout=10,
                                  json_out=str(out))
    assert llm.cmd_bench(args) == 1
    doc = json.loads(out.read_text())
    assert doc["error"] == "boom"
    assert doc["rows"] == []
