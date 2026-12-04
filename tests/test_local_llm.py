"""Behavioral tests for local-llm. No server, no real HOME: see conftest."""
import json
import os
import re
import shlex
import time
import types

import pytest


def mkmod(mod, name, arch="Gemma4ForCausalLM", ctx=65536, pack=False, gguf=False,
          root="lmstudio", org="Acme"):
    """Create a minimal model tree under the module's tmp HOME."""
    if root == "hf":
        d = mod.HOME / ".cache/huggingface/hub" / f"models--{org}--{name}" / "snapshots" / "snap"
    elif root == "rapid-mlx":
        d = mod.HOME / ".rapid-mlx/models" / org / name
    else:
        d = mod.HOME / ".lmstudio/models" / org / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(
        {"architectures": [arch], "max_position_embeddings": ctx}))
    (d / ("x.gguf" if gguf else "weights.safetensors")).write_bytes(b"0")
    if pack:
        (d / "mtp.safetensors").write_bytes(b"0")
        (d / "mtplx_runtime.json").write_text("{}")
    return d


def M(mod, repo, name, path, source, fmt="mlx", size=1, ctx=4096, arch="Gemma4ForCausalLM",
      engine=None, also=None):
    kw = {}
    if engine is not None:
        kw["engine"] = engine
    if also is not None:
        kw["also"] = also
    return mod.Model(repo=repo, name=name, path=path, source=source, fmt=fmt,
                     size=size, ctx=ctx, arch=arch, **kw)


# ------------------------------------------------------- _mtplx_served_id
def test_mtplx_served_id(llm):
    assert llm._mtplx_served_id("Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed-FP16") == \
        "mtplx-qwen38-27b-optimized-speed-fp16"
    assert llm._mtplx_served_id("Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed-FP16") == \
        "mtplx-inkling-2-mini-bare-speed-fp16"


# ------------------------------------------------------------- _classify
def test_classify_plain_mlx(llm):
    m = M(llm, "Acme/G", "G", "/nope", "lmstudio")
    llm._classify(m)
    assert m.engine == "omlx" and m.also == ["lmstudio"]


def test_classify_mtplx_pack(llm, tmp_path):
    d = tmp_path / "pack"
    d.mkdir()
    (d / "mtp.safetensors").write_bytes(b"0")
    m = M(llm, "Youssofal/Q", "Q", str(d), "lmstudio", ctx=753664)
    llm._classify(m)
    assert m.engine == "mtplx" and m.also == [] and m.ctx == llm.MTPLX_MAX_CTX


def test_classify_gguf(llm):
    m = M(llm, "Acme/G", "G", "/x.gguf", "lmstudio", fmt="gguf")
    llm._classify(m)
    assert m.engine == "omlx" and m.also == ["lmstudio", "ollama"]


def test_classify_rapid_root(llm, tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    m = M(llm, "Me/Model", "Model", str(d), "rapid-mlx")
    llm._classify(m)
    assert m.engine == "rapid-mlx" and m.also == []


def test_classify_nemotron_h_arch(llm, tmp_path):
    d = tmp_path / "n"
    d.mkdir()
    m = M(llm, "NVIDIA/NemotronH", "NemotronH", str(d), "lmstudio",
          arch="nemotron_h")
    llm._classify(m)
    assert m.engine == "rapid-mlx" and m.also == []


def test_classify_e4b_gemma4_hf_goes_omlx(llm, tmp_path):
    """Root-based, not name-based: the E4B is Gemma4 arch from the hf cache."""
    d = tmp_path / "e4b"
    d.mkdir()
    m = M(llm, "rapid-mlx/NVIDIA-Nemotron-3.5-Bolt-E4B-MLX-4bit",
          "NVIDIA-Nemotron-3.5-Bolt-E4B-MLX-4bit", str(d), "hf",
          size=3_900_000_000, ctx=65536)
    llm._classify(m)
    assert m.engine == "omlx" and m.also == ["lmstudio"]


# ------------------------------------------------------------ find_model
def test_find_model_prefers_requested_engine(llm):
    gg = M(llm, "Acme/Qwen3.8-27B-GGUF", "Qwen3.8-27B-GGUF", "/a/Q", "lmstudio",
           fmt="gguf", engine="omlx")
    pk = M(llm, "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16",
           "Qwen3.8-27B-MTPLX-Optimized-Speed-FP16", "/a/pack", "lmstudio",
           arch="Qwen3NextForCausalLM", engine="mtplx")
    assert llm.find_model([gg, pk], "mtplx", "qwen38") is pk


# ---------------------------------------------------------- default_model
def test_default_model_mtplx_ranking(llm):
    bare = M(llm, "Y/B", "Inkling-2-Mini-MTPLX-Bare-Speed-FP16", "/b", "lmstudio",
             size=14_000_000_000, engine="mtplx")
    opt = M(llm, "Y/O", "Qwen3.8-27B-MTPLX-Optimized-Speed-FP16", "/o", "lmstudio",
            size=19_000_000_000, engine="mtplx")
    assert llm.default_model([bare, opt], "mtplx") is opt


def test_default_model_general_band(llm):
    big = M(llm, "A/Big", "Big", "/b", "lmstudio", size=31_500_000_000, engine="omlx")
    mid = M(llm, "A/Mid", "Mid", "/m", "lmstudio", size=16_500_000_000, engine="omlx")
    tiny = M(llm, "A/Tiny", "Tiny", "/t", "lmstudio", size=1_000_000_000, engine="omlx")
    assert llm.default_model([big, mid, tiny], "omlx") is mid


# --------------------------------------------------------- _sync_omlx_links
def test_sync_omlx_links_exclusions_and_stale(llm):
    farm = llm.OMLX_LINKS
    farm.mkdir(parents=True, exist_ok=True)
    (farm / "stale-link").symlink_to("/nowhere")
    ok = M(llm, "Acme/Ok", "Ok", "/models/ok", "lmstudio", engine="omlx")
    pk = M(llm, "Y/Pack", "Pack", "/models/pack", "lmstudio", engine="mtplx")
    rp = M(llm, "Me/R", "R", "/models/r", "rapid-mlx", engine="rapid-mlx")
    gg = M(llm, "Acme/G", "G", "/models/g.gguf", "lmstudio", fmt="gguf", engine="omlx")
    llm._sync_omlx_links([ok, pk, rp, gg])
    assert {p.name for p in farm.iterdir()} == {"Ok"}


# ---------------------------------------------------------------- cmd_sync
def _write_config(mod, data):
    cfg = mod.CONFIG
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps(data))


def test_sync_providers_keys_small_bak(llm):
    mkmod(llm, "Qwen3.8-27B-MTPLX-Optimized-Speed-FP16", arch="Qwen3NextForCausalLM",
          ctx=262144, pack=True, org="Youssofal")
    gemma = mkmod(llm, "Gemma-4-31B-it", ctx=32768)
    # sparse file: reported size ~9 GB, so the tiny-model filter rejects it
    with open(gemma / "weights.safetensors", "wb") as fh:
        fh.seek(9 * 2**30)
        fh.write(b"0")
    mkmod(llm, "TinyE4B", ctx=65536, org="rapid-mlx", root="hf")
    _write_config(llm, {
        "model": "mtplx/mtplx-qwen38-27b-optimized-speed-fp16",
        "small_model": "mtplx/mtplx-qwen38-27b-optimized-speed-fp16",
        "plugin": {"keep": 1},
        "compaction": {"keep": 2},
    })
    assert llm.cmd_sync(None) == 0
    cfg = json.loads(llm.CONFIG.read_text())
    # empty engines (rapid-mlx, ollama) are dropped, not advertised
    assert set(cfg["providers"]) == {"mtplx", "omlx", "mlx", "lmstudio"}
    # unknown top-level keys survive
    assert cfg["plugin"] == {"keep": 1} and cfg["compaction"] == {"keep": 2}
    # the tiny E4B-style model wins small_model, never the resident 27B
    assert cfg["small_model"] == "omlx/TinyE4B"
    # .bak is the pristine pre-sync config
    assert json.loads(llm.CONFIG_BAK.read_text())["plugin"] == {"keep": 1}
    # second run: .bak is never overwritten
    llm.CONFIG.write_text(json.dumps({"model": "changed"}))
    assert llm.cmd_sync(None) == 0
    assert json.loads(llm.CONFIG_BAK.read_text())["plugin"] == {"keep": 1}


def test_sync_live_mtplx_wins_primary(llm, monkeypatch):
    mkmod(llm, "Qwen3.8-27B-MTPLX-Optimized-Speed-FP16", arch="Qwen3NextForCausalLM",
          ctx=262144, pack=True, org="Youssofal")
    _write_config(llm, {"model": "omlx/Other"})
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: engine == "mtplx")
    monkeypatch.setattr(
        llm, "served_models",
        lambda engine: [{"id": "mtplx-qwen38-27b-optimized-speed-fp16",
                         "max_model_len": 753664}] if engine == "mtplx" else [])
    assert llm.cmd_sync(None) == 0
    cfg = json.loads(llm.CONFIG.read_text())
    assert cfg["model"] == "mtplx/mtplx-qwen38-27b-optimized-speed-fp16"
    entry = cfg["providers"]["mtplx"]["models"]["mtplx-qwen38-27b-optimized-speed-fp16"]
    assert entry["limit"]["context"] == llm.MTPLX_MAX_CTX


def test_sync_small_model_requires_running_engine(llm):
    mkmod(llm, "TinyE4B", ctx=65536, org="rapid-mlx", root="hf")
    _write_config(llm, {"model": "omlx/TinyE4B", "small_model": "rapid-mlx/TinyE4B"})
    assert llm.cmd_sync(None) == 0
    cfg = json.loads(llm.CONFIG.read_text())
    # rapid-mlx is not running and advertises nothing: fall back to the omlx entry
    assert cfg["small_model"] == "omlx/TinyE4B"


def test_sync_atomic_replace_no_partial(llm, monkeypatch):
    mkmod(llm, "Gemma-4-31B-it", ctx=32768)
    before = {"model": "keep", "plugin": {"keep": 1}}
    _write_config(llm, before)

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(llm.os, "replace", boom)
    with pytest.raises(OSError):
        llm.cmd_sync(None)
    assert json.loads(llm.CONFIG.read_text()) == before
    assert not [p for p in llm.CONFIG.parent.iterdir() if p.name.startswith(".opencode.")]


# --------------------------------------------------------------- --dry-run
def _fake_up(llm, monkeypatch, calls):
    def record(name):
        def _f(*a, **k):
            calls.append(name)
            return 0
        return _f
    monkeypatch.setattr(llm, "UP", {n: record(n) for n in llm.ENGINES})


def test_up_dry_run_prints_and_calls_nothing(llm, monkeypatch, capsys):
    calls = []
    _fake_up(llm, monkeypatch, calls)
    assert llm.cmd_up(types.SimpleNamespace(engine="mtplx", model=None, ctx=None,
                                             keep_app=False, dry_run=True)) == 0
    out = capsys.readouterr().out
    assert "[dry-run] would start mtplx on :8007" in out
    assert "[dry-run] model (engine default)" in out
    assert calls == []


def test_up_dry_run_ctx_keep_app_and_model(llm, monkeypatch, capsys):
    calls = []
    _fake_up(llm, monkeypatch, calls)
    assert llm.cmd_up(types.SimpleNamespace(engine="mtplx", model="inkling",
                                             ctx=131072, keep_app=True, dry_run=True)) == 0
    out = capsys.readouterr().out
    assert "[dry-run] model inkling" in out
    assert "[dry-run] context 131072" in out
    assert "[dry-run] keep MTPLX.app open" in out
    assert calls == []


def test_up_dry_run_unknown_engine(llm, monkeypatch):
    calls = []
    _fake_up(llm, monkeypatch, calls)
    assert llm.cmd_up(types.SimpleNamespace(engine="nope", model=None, ctx=None,
                                             keep_app=False, dry_run=True)) == 2
    assert calls == []


def test_down_dry_run_all(llm, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(llm, "stop_engine", lambda engine, **k: calls.append(engine) or False)
    assert llm.cmd_down(types.SimpleNamespace(engine="all", force=False, dry_run=True)) == 0
    out = capsys.readouterr().out
    for e in llm.ENGINES:
        assert f"[dry-run] would stop {e}" in out
    assert calls == []


def test_down_dry_run_force(llm, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(llm, "stop_engine", lambda engine, **k: calls.append(engine) or False)
    assert llm.cmd_down(types.SimpleNamespace(engine="all", force=True, dry_run=True)) == 0
    out = capsys.readouterr().out
    assert "[dry-run] force: MTPLX.app left running" in out
    assert calls == []


def test_sync_dry_run_does_not_write(llm, monkeypatch, capsys):
    mkmod(llm, "TinyE4B", ctx=65536, org="rapid-mlx", root="hf")
    _write_config(llm, {"model": "omlx/TinyE4B"})
    before = llm.CONFIG.read_text()
    openui_calls = []
    monkeypatch.setattr(llm, "install_openui", lambda *a, **k: openui_calls.append(1) or [])
    assert llm.cmd_sync(types.SimpleNamespace(dry_run=True)) == 0
    out = capsys.readouterr().out
    assert "[dry-run] would write" in out
    assert llm.CONFIG.read_text() == before
    assert not llm.CONFIG_BAK.exists()
    assert openui_calls == []


def test_sync_dry_run_no_config_dir_not_created(llm, monkeypatch, tmp_path):
    nested = tmp_path / "nested" / "opencode.json"
    monkeypatch.setattr(llm, "CONFIG", nested)
    monkeypatch.setattr(llm, "CONFIG_BAK", nested.with_suffix(".json.bak"))
    assert llm.cmd_sync(types.SimpleNamespace(dry_run=True)) == 0
    assert not (tmp_path / "nested").exists()


# ------------------------------------------- MTPLX serves the whole cache
def _mtplx_cfg(llm, dirs):
    """Write the app's own config.toml: the folders MTPLX accepts models from."""
    d = llm.HOME / ".mtplx"
    d.mkdir(parents=True, exist_ok=True)
    body = f"model_dir = {json.dumps(str(dirs[0]))}\n"
    body += f"model_dirs = {json.dumps([str(x) for x in dirs[1:]])}\n"
    (d / "config.toml").write_text(body)
    llm._MTPLX_DIRS = None


def _coder(llm, tmp_path):
    d = tmp_path / "Qwen3-Coder-Next-REAP-48B-A3B-4bit-mlx"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(
        {"architectures": ["Qwen3NextForCausalLM"], "max_position_embeddings": 262144}))
    (d / "weights.safetensors").write_bytes(b"0")
    return d


def test_mtplx_detects_mlx_in_configured_folder(llm, tmp_path):
    """A non-MTP checkpoint in MTPLX's own cache is servable (AR), not a pack."""
    root = llm.HOME / ".lmstudio/models"
    d = root / "toby1991/Qwen3-Coder-Next-REAP-48B-A3B-4bit-mlx"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"architectures": ["Qwen3NextForCausalLM"]}))
    (d / "weights.safetensors").write_bytes(b"0")
    _mtplx_cfg(llm, [llm.HOME / ".mtplx/models", root])

    m = next(x for x in llm.scan_models() if x.name.startswith("Qwen3-Coder"))
    # omlx stays the optimal engine; MTPLX is the second way to run it
    assert m.engine == "omlx"
    assert "mtplx" in m.also and "lmstudio" in m.also


def test_mtplx_does_not_claim_folders_it_was_not_told_about(llm, tmp_path):
    """No config.toml -> only ~/.mtplx/models is guessed, nothing else."""
    d = llm.HOME / ".lmstudio/models/Acme/G"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"architectures": ["Gemma4ForCausalLM"]}))
    (d / "weights.safetensors").write_bytes(b"0")
    assert llm.mtplx_model_dirs() == [llm.HOME / ".mtplx/models"]

    m = next(x for x in llm.scan_models() if x.name == "G")
    assert m.also == ["lmstudio"]


def test_mtplx_skips_draft_assistant_models(llm, tmp_path):
    root = llm.HOME / ".lmstudio/models"
    d = root / "mlx-community/gemma-4-31B-it-assistant-bf16"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(
        {"architectures": ["Gemma4AssistantForCausalLM"]}))
    (d / "weights.safetensors").write_bytes(b"0")
    _mtplx_cfg(llm, [root])

    m = next(x for x in llm.scan_models() if x.name.startswith("gemma-4"))
    assert "mtplx" not in m.also


def test_find_model_mtplx_reaches_also_models(llm):
    m = M(llm, "toby1991/Qwen3-Coder-Next", "Qwen3-Coder-Next-REAP-48B-A3B-4bit-mlx",
          "/p", "lmstudio", engine="omlx", also=["lmstudio", "mtplx"])
    assert llm.find_model([m], "mtplx", "coder") is m


def test_provider_mtplx_advertises_ar_models(llm):
    m = M(llm, "toby1991/Qwen3-Coder-Next", "Qwen3-Coder-Next-REAP-48B-A3B-4bit-mlx",
          "/p", "lmstudio", engine="omlx", also=["lmstudio", "mtplx"], ctx=262144)
    out = llm._provider_models([m], "mtplx", [])
    assert "mtplx-qwen3-coder-next-reap-48b-a3b-4bit-mlx" in out


def _arm_up(llm, monkeypatch):
    """Keep up_mtplx off the machine: no app, no port, capture the argv."""
    seen: dict = {}
    monkeypatch.setattr(llm, "mtplx_bin", lambda: "/bin/mtplx")
    monkeypatch.setattr(llm, "mtplx_app_running", lambda: False)
    monkeypatch.setattr(llm, "mtplx_app_owned", lambda: False)
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: False)

    def fake_spawn(engine, cmd, model=None, ctx=None, wait=0):
        seen["cmd"] = cmd
        return 4242

    monkeypatch.setattr(llm, "spawn", fake_spawn)
    return seen


def test_up_mtplx_ar_model_passes_no_mtp(llm, monkeypatch, tmp_path):
    d = _coder(llm, tmp_path)
    m = M(llm, "toby1991/Qwen3-Coder-Next", d.name, str(d), "lmstudio",
          engine="omlx", also=["lmstudio", "mtplx"], ctx=262144,
          arch="Qwen3NextForCausalLM")
    seen = _arm_up(llm, monkeypatch)

    assert llm.up_mtplx([m], "coder", None) == 0
    cmd = seen["cmd"]
    assert "--no-mtp" in cmd
    assert cmd[cmd.index("--model-id") + 1] == "mtplx-qwen3-coder-next-reap-48b-a3b-4bit-mlx"


def test_up_mtplx_pack_does_not_pass_no_mtp(llm, monkeypatch, tmp_path):
    d = tmp_path / "pack"
    d.mkdir()
    (d / "mtp.safetensors").write_bytes(b"0")
    m = M(llm, "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16",
          "Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed-FP16", str(d), "lmstudio",
          engine="mtplx", ctx=262144)
    seen = _arm_up(llm, monkeypatch)

    assert llm.up_mtplx([m], None, None) == 0
    assert "--no-mtp" not in seen["cmd"]


def test_up_mtplx_refuses_model_outside_its_folders(llm, monkeypatch):
    seen = _arm_up(llm, monkeypatch)
    gg = M(llm, "Acme/Qwen3.8-27B-GGUF", "Qwen3.8-27B-GGUF", "/a/Q", "lmstudio",
           fmt="gguf", engine="omlx")
    assert llm.up_mtplx([gg], "qwen", None) == 1
    assert "cmd" not in seen


# ------------------------------------------------------- model switching
class _R:
    returncode = 0
    stdout = ""
    stderr = ""


def _switch_fakes(llm, monkeypatch, live, stop_ok=True):
    calls: list[tuple] = []
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: True)
    monkeypatch.setattr(llm, "served_models", lambda engine: [{"id": i} for i in live])

    def fake_stop(engine, quiet=False, force=False):
        calls.append(("stop", engine))
        return stop_ok

    def fake_spawn(engine, cmd, model=None, ctx=None, wait=0):
        calls.append(("spawn", engine))
        return True

    monkeypatch.setattr(llm, "stop_engine", fake_stop)
    monkeypatch.setattr(llm, "spawn", fake_spawn)
    return calls


def test_up_mlx_switches_when_a_different_model_is_served(llm, monkeypatch, tmp_path):
    a = M(llm, "Acme/A", "A", str(tmp_path / "a"), "lmstudio", engine="omlx")
    b = M(llm, "Acme/B", "B", str(tmp_path / "b"), "lmstudio", engine="omlx")
    monkeypatch.setattr(llm, "have", lambda name: "/bin/mlx_lm.server")
    monkeypatch.setattr(llm, "find_model", lambda models, engine, q: b)
    calls = _switch_fakes(llm, monkeypatch, [a.path])

    assert llm.up_mlx([a, b], "B", None) == 0
    assert calls == [("stop", "mlx"), ("spawn", "mlx")]


def test_up_mlx_attaches_when_the_requested_model_is_live(llm, monkeypatch, tmp_path):
    b = M(llm, "Acme/B", "B", str(tmp_path / "b"), "lmstudio", engine="omlx")
    monkeypatch.setattr(llm, "have", lambda name: "/bin/mlx_lm.server")
    monkeypatch.setattr(llm, "find_model", lambda models, engine, q: b)
    calls = _switch_fakes(llm, monkeypatch, [b.path])

    assert llm.up_mlx([b], "B", None) == 0
    assert calls == []


def test_up_omlx_restarts_to_index_a_model_added_after_start(llm, monkeypatch, tmp_path):
    a = M(llm, "Acme/A", "A", str(tmp_path / "a"), "lmstudio", engine="omlx")
    b = M(llm, "Acme/B", "B", str(tmp_path / "b"), "lmstudio", engine="omlx")
    monkeypatch.setattr(llm, "have", lambda name: "/bin/omlx")
    monkeypatch.setattr(llm, "find_model", lambda models, engine, q: b)
    monkeypatch.setattr(llm, "_sync_omlx_links", lambda models: None)
    calls = _switch_fakes(llm, monkeypatch, [a.name])

    assert llm.up_omlx([a, b], "B", None) == 0
    assert calls == [("stop", "omlx"), ("spawn", "omlx")]


def test_up_omlx_attaches_when_the_model_is_in_the_live_set(llm, monkeypatch, tmp_path):
    b = M(llm, "Acme/B", "B", str(tmp_path / "b"), "lmstudio", engine="omlx")
    monkeypatch.setattr(llm, "have", lambda name: "/bin/omlx")
    monkeypatch.setattr(llm, "find_model", lambda models, engine, q: b)
    monkeypatch.setattr(llm, "_sync_omlx_links", lambda models: None)
    calls = _switch_fakes(llm, monkeypatch, [b.name])

    assert llm.up_omlx([b], "B", None) == 0
    assert calls == []


def test_up_omlx_rejects_a_pack_it_does_not_link(llm, monkeypatch, tmp_path):
    pack = M(llm, "Youssofal/Q", "Q", str(tmp_path / "q"), "lmstudio",
             engine="mtplx", ctx=262144)
    monkeypatch.setattr(llm, "have", lambda name: "/bin/omlx")
    monkeypatch.setattr(llm, "find_model", lambda models, engine, q: pack)
    monkeypatch.setattr(llm, "_sync_omlx_links", lambda models: None)
    calls = _switch_fakes(llm, monkeypatch, [])

    assert llm.up_omlx([pack], "Q", None) == 1
    assert calls == []


def test_up_mlx_refuses_to_fake_a_switch_when_it_cannot_stop(llm, monkeypatch, tmp_path):
    a = M(llm, "Acme/A", "A", str(tmp_path / "a"), "lmstudio", engine="omlx")
    b = M(llm, "Acme/B", "B", str(tmp_path / "b"), "lmstudio", engine="omlx")
    monkeypatch.setattr(llm, "have", lambda name: "/bin/mlx_lm.server")
    monkeypatch.setattr(llm, "find_model", lambda models, engine, q: b)
    calls = _switch_fakes(llm, monkeypatch, [a.path], stop_ok=False)

    assert llm.up_mlx([a, b], "B", None) == 1
    assert calls == [("stop", "mlx")]


def test_up_lmstudio_unloads_the_previous_model_first(llm, monkeypatch, tmp_path):
    m = M(llm, "Acme/B", "B", str(tmp_path / "b"), "lmstudio", engine="omlx")
    calls: list[list[str]] = []
    monkeypatch.setattr(llm, "have", lambda name: "/bin/lms")
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: True)
    monkeypatch.setattr(llm, "find_model", lambda models, engine, q: m)
    monkeypatch.setattr(llm, "_lms_key", lambda path: "key-b")
    monkeypatch.setattr(llm, "_lms_loaded", lambda: {"key-a"})

    def fake_run(argv, **kw):
        calls.append(argv)
        return _R()

    monkeypatch.setattr(llm, "run", fake_run)

    assert llm.up_lmstudio([m], "B", None) == 0
    assert sum(1 for a in calls if a[:3] == ["lms", "unload", "--all"]) == 1
    assert calls.index(["lms", "unload", "--all"]) < calls.index(
        ["lms", "load", "key-b", "--context-length", str(llm.DEFAULT_CTX),
         "--gpu", "max", "-y"])


def test_up_lmstudio_does_not_reload_an_already_loaded_model(llm, monkeypatch, tmp_path):
    m = M(llm, "Acme/B", "B", str(tmp_path / "b"), "lmstudio", engine="omlx")
    calls: list[list[str]] = []
    monkeypatch.setattr(llm, "have", lambda name: "/bin/lms")
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: True)
    monkeypatch.setattr(llm, "find_model", lambda models, engine, q: m)
    monkeypatch.setattr(llm, "_lms_key", lambda path: "key-b")
    monkeypatch.setattr(llm, "_lms_loaded", lambda: {"key-b"})
    monkeypatch.setattr(llm, "run", lambda argv, **kw: calls.append(argv) or _R())

    assert llm.up_lmstudio([m], "B", None) == 0
    assert not [a for a in calls if a[:2] in (["lms", "load"], ["lms", "unload"])]


# ------------------------------------------------------------------ use
def test_use_persist_roundtrip(llm, capsys):
    mkmod(llm, "Inkling-2-Mini-MTPLX-Bare-Speed-FP16", pack=True, org="Youssofal")
    assert llm.cmd_use(types.SimpleNamespace(model="inkling")) == 0
    assert json.loads(llm.DEFAULT.read_text())["model"] == \
        "mtplx/mtplx-inkling-2-mini-bare-speed-fp16"
    assert llm.read_default() == ("mtplx", "mtplx-inkling-2-mini-bare-speed-fp16")
    assert "mtplx/mtplx-inkling-2-mini-bare-speed-fp16" in capsys.readouterr().out


def test_use_alias_resolution(llm):
    models = [
        M(llm, "Acme/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16",
          "Qwen3.8-27B-MTPLX-Optimized-Speed-FP16", "/p/q", "lmstudio",
          engine="mtplx"),
        M(llm, "Acme/Inkling-2-Mini-MTPLX-Bare-Speed-FP16",
          "Inkling-2-Mini-MTPLX-Bare-Speed-FP16", "/p/i", "lmstudio",
          engine="mtplx"),
        M(llm, "Acme/Flint-9B-it", "Flint-9B-it", "/p/f", "lmstudio",
          engine="omlx"),
        M(llm, "Acme/Gemma-4-31B-it", "Gemma-4-31B-it", "/p/g", "lmstudio",
          engine="omlx"),
        M(llm, "Acme/Raon-8B", "Raon-8B", "/p/r", "lmstudio",
          engine="omlx"),
    ]
    assert llm.resolve_model_arg(models, "qwen")[0] is models[0]
    assert llm.resolve_model_arg(models, "inkling")[0] is models[1]
    assert llm.resolve_model_arg(models, "flint")[0] is models[2]
    assert llm.resolve_model_arg(models, "gemma")[0] is models[3]
    assert llm.resolve_model_arg(models, "raon")[0] is models[4]


def test_use_ambiguous_refusal(llm, capsys):
    mkmod(llm, "Twin-A")
    mkmod(llm, "Twin-B")
    assert llm.cmd_use(types.SimpleNamespace(model="twin")) == 1
    out = capsys.readouterr().out
    assert "'twin' is ambiguous (2 models):" in out
    assert "omlx/Twin-A" in out and "omlx/Twin-B" in out
    assert not llm.DEFAULT.exists()


def test_use_explicit_engine_prefix(llm):
    mkmod(llm, "Plain-1B")
    mkmod(llm, "SomePack", pack=True)
    assert llm.cmd_use(types.SimpleNamespace(model="omlx/Plain-1B")) == 0
    assert json.loads(llm.DEFAULT.read_text())["model"] == "omlx/Plain-1B"
    assert llm.cmd_use(types.SimpleNamespace(model="omlx/SomePack")) == 1
    # refusal must not overwrite the persisted default
    assert json.loads(llm.DEFAULT.read_text())["model"] == "omlx/Plain-1B"


def test_read_default_tolerates_bad_values(llm):
    assert llm.read_default() is None
    llm.ensure_dirs()
    llm.DEFAULT.write_text("not json")
    assert llm.read_default() is None
    llm.DEFAULT.write_text(json.dumps({"model": "no-slash"}))
    assert llm.read_default() is None
    llm.DEFAULT.write_text(json.dumps({"model": "omlx/Ok"}))
    assert llm.read_default() == ("omlx", "Ok")


def test_sync_default_wins_primary(llm):
    mkmod(llm, "DefaultModel", ctx=65536)
    llm.ensure_dirs()
    llm.DEFAULT.write_text(json.dumps({"model": "omlx/DefaultModel"}, indent=2) + "\n")
    _write_config(llm, {"model": "omlx/Other"})
    assert llm.cmd_sync(None) == 0
    cfg = json.loads(llm.CONFIG.read_text())
    assert cfg["model"] == "omlx/DefaultModel"


def test_sync_live_mtplx_wins_over_default(llm, monkeypatch):
    mkmod(llm, "Qwen3.8-27B-MTPLX-Optimized-Speed-FP16", arch="Qwen3NextForCausalLM",
          ctx=262144, pack=True, org="Youssofal")
    mkmod(llm, "DefaultModel", ctx=65536)
    llm.ensure_dirs()
    llm.DEFAULT.write_text(json.dumps({"model": "omlx/DefaultModel"}, indent=2) + "\n")
    _write_config(llm, {"model": "omlx/DefaultModel"})
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: engine == "mtplx")
    monkeypatch.setattr(
        llm, "served_models",
        lambda engine: [{"id": "mtplx-qwen38-27b-optimized-speed-fp16",
                         "max_model_len": 753664}] if engine == "mtplx" else [])
    assert llm.cmd_sync(None) == 0
    cfg = json.loads(llm.CONFIG.read_text())
    assert cfg["model"] == "mtplx/mtplx-qwen38-27b-optimized-speed-fp16"


def test_sync_missing_default_keeps_config(llm):
    mkmod(llm, "PlainE4B", ctx=65536)
    _write_config(llm, {"model": "omlx/PlainE4B"})
    assert llm.cmd_sync(None) == 0
    cfg = json.loads(llm.CONFIG.read_text())
    assert cfg["model"] == "omlx/PlainE4B"


# ------------------------------------------------------------------- code
def _pack_model(llm):
    mkmod(llm, "Inkling-2-Mini-MTPLX-Bare-Speed-FP16", pack=True, org="Youssofal")
    return next(m for m in llm.scan_models() if m.name.startswith("Inkling-2-Mini"))


def test_code_dry_run(llm, capsys, monkeypatch):
    m = _pack_model(llm)

    def boom(*a, **k):
        raise AssertionError("must not be called")

    monkeypatch.setattr(llm, "UP", {e: boom for e in llm.UP})
    monkeypatch.setattr(llm, "cmd_sync", boom)
    monkeypatch.setattr(llm.os, "execvp", boom)

    args = types.SimpleNamespace(model="inkling", keep=False, dry_run=True, task=[])
    assert llm.cmd_code(args) == 0
    out = capsys.readouterr().out
    assert m.engine == "mtplx" and "mtplx" in out
    assert "mtplx-inkling-2-mini-bare-speed-fp16" in out
    assert "sync" in out
    assert "opencode" in out


def test_code_live_attach(llm, monkeypatch):
    _pack_model(llm)
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: True)
    monkeypatch.setattr(llm, "model_is_live", lambda engine, m: True)

    def boom(*a, **k):
        raise AssertionError("UP must not be called")

    monkeypatch.setattr(llm, "UP", {e: boom for e in llm.UP})
    sync = []
    monkeypatch.setattr(llm, "cmd_sync", lambda args: sync.append(args) or 0)
    execd = []
    monkeypatch.setattr(llm.os, "execvp", lambda a, b: execd.append(b))

    args = types.SimpleNamespace(model="inkling", keep=False, dry_run=False, task=[])
    assert llm.cmd_code(args) == 0
    assert sync == [None]
    assert execd == [["opencode"]]


def test_code_cold_start(llm, monkeypatch):
    _pack_model(llm)
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: False)
    up_calls = []

    def fake_up(models, query, ctx, keep_app=False):
        up_calls.append(("mtplx", query, keep_app))
        return 0

    monkeypatch.setattr(llm, "UP", {"mtplx": fake_up})
    sync = []
    monkeypatch.setattr(llm, "cmd_sync", lambda args: sync.append(args) or 0)
    execd = []
    monkeypatch.setattr(llm.os, "execvp", lambda a, b: execd.append(b))

    args = types.SimpleNamespace(model="inkling", keep=True, dry_run=False, task=[])
    assert llm.cmd_code(args) == 0
    assert up_calls == [("mtplx", "Inkling-2-Mini-MTPLX-Bare-Speed-FP16", True)]
    assert sync == [None]


def test_code_cold_start_task(llm, monkeypatch):
    _pack_model(llm)
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: False)
    monkeypatch.setattr(llm, "UP", {
        "mtplx": lambda models, query, ctx, keep_app=False: 0})
    monkeypatch.setattr(llm, "cmd_sync", lambda args: 0)
    execd = []
    monkeypatch.setattr(llm.os, "execvp", lambda a, b: execd.append(b))

    args = types.SimpleNamespace(model="inkling", keep=False, dry_run=False, task=["status"])
    assert llm.cmd_code(args) == 0
    assert execd == [["opencode", "run", "--model",
                      "mtplx/mtplx-inkling-2-mini-bare-speed-fp16", "status"]]


def test_code_cold_start_tui_branch(llm, monkeypatch):
    _pack_model(llm)
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: False)
    monkeypatch.setattr(llm, "UP", {
        "mtplx": lambda models, query, ctx, keep_app=False: 0})
    monkeypatch.setattr(llm, "cmd_sync", lambda args: 0)
    execd = []
    monkeypatch.setattr(llm.os, "execvp", lambda a, b: execd.append(b))

    args = types.SimpleNamespace(model="inkling", keep=False, dry_run=False, task=[])
    assert llm.cmd_code(args) == 0
    assert execd == [["opencode"]]


def test_selected_model_honours_default(llm):
    mkmod(llm, "DefaultModel", ctx=65536)
    llm.ensure_dirs()
    llm.DEFAULT.write_text(json.dumps({"model": "omlx/DefaultModel"}))
    models = llm.scan_models()
    m = llm.selected_model(models)
    assert m is not None and m.name == "DefaultModel"


def test_selected_model_config_primary_dict(llm):
    mkmod(llm, "PlainModelA", ctx=65536)
    _write_config(llm, {"model": {"providerID": "omlx", "model": "PlainModelA"}})
    models = llm.scan_models()
    m = llm.selected_model(models)
    assert m is not None and m.name == "PlainModelA"


def test_selected_model_falls_back_to_config_primary(llm):
    mkmod(llm, "DefaultModel", ctx=65536)
    llm.ensure_dirs()
    # unresolvable: no such model under that engine
    llm.DEFAULT.write_text(json.dumps({"model": "omlx/NoSuchModel"}))
    _write_config(llm, {"model": "omlx/DefaultModel"})
    m = llm.selected_model(llm.scan_models())
    assert m is not None and m.name == "DefaultModel"


def test_code_stops_when_sync_fails(llm, monkeypatch):
    _pack_model(llm)
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: True)
    monkeypatch.setattr(llm, "model_is_live", lambda engine, m: True)
    monkeypatch.setattr(llm, "cmd_sync", lambda args: 1)
    execd = []
    monkeypatch.setattr(llm.os, "execvp", lambda a, b: execd.append(b))

    args = types.SimpleNamespace(model="inkling", keep=False, dry_run=False, task=[])
    assert llm.cmd_code(args) == 1
    assert execd == []


# ------------------------------------------------------------------- doctor
def _write_valid_config(mod):
    _write_config(mod, {"model": "omlx/Tiny",
                        "providers": {"omlx": {"models": {"Tiny": {}}}}})


def test_doctor_strict_all_ok(llm, monkeypatch):
    monkeypatch.setattr(llm, "mtplx_bin", lambda: "/bin/mtplx")
    monkeypatch.setattr(llm, "have", lambda name: f"/bin/{name}")
    _write_valid_config(llm)
    assert llm.cmd_doctor(types.SimpleNamespace(strict=True)) == 0


def test_doctor_strict_required_mtplx_missing(llm, monkeypatch):
    monkeypatch.setattr(llm, "mtplx_bin", lambda: None)
    monkeypatch.setattr(llm, "have", lambda name: f"/bin/{name}")
    _write_valid_config(llm)
    assert llm.cmd_doctor(types.SimpleNamespace(strict=True)) == 1


def test_doctor_strict_required_opencode_missing(llm, monkeypatch):
    monkeypatch.setattr(llm, "mtplx_bin", lambda: "/bin/mtplx")
    monkeypatch.setattr(llm, "have",
                        lambda name: None if name == "opencode" else f"/bin/{name}")
    _write_valid_config(llm)
    assert llm.cmd_doctor(types.SimpleNamespace(strict=True)) == 1


def test_doctor_strict_required_config_invalid(llm, monkeypatch):
    monkeypatch.setattr(llm, "mtplx_bin", lambda: "/bin/mtplx")
    monkeypatch.setattr(llm, "have", lambda name: f"/bin/{name}")
    llm.CONFIG.parent.mkdir(parents=True, exist_ok=True)
    llm.CONFIG.write_text("not json")
    assert llm.cmd_doctor(types.SimpleNamespace(strict=True)) == 1


def test_doctor_strict_required_model_absent(llm, monkeypatch):
    monkeypatch.setattr(llm, "mtplx_bin", lambda: "/bin/mtplx")
    monkeypatch.setattr(llm, "have", lambda name: f"/bin/{name}")
    _write_config(llm, {"model": "omlx/Nope",
                        "providers": {"omlx": {"models": {"Tiny": {}}}}})
    assert llm.cmd_doctor(types.SimpleNamespace(strict=True)) == 1


def test_doctor_strict_optional_failure_ok(llm, monkeypatch):
    monkeypatch.setattr(llm, "mtplx_bin", lambda: "/bin/mtplx")
    monkeypatch.setattr(llm, "have",
                        lambda name: None if name == "ollama" else f"/bin/{name}")
    _write_valid_config(llm)
    assert llm.cmd_doctor(types.SimpleNamespace(strict=True)) == 0


def test_doctor_non_strict_unchanged(llm, monkeypatch, capsys):
    monkeypatch.setattr(llm, "have", lambda name: None)
    monkeypatch.setattr(llm, "port_owner", lambda port: None)
    assert llm.cmd_doctor(types.SimpleNamespace(strict=False)) == 0
    assert "engines" in capsys.readouterr().out


# ------------------------------------------------------------ status --json
def test_status_json_all_down(llm, monkeypatch, capsys):
    monkeypatch.setattr(llm, "mtplx_app_owned", lambda: False)
    assert llm.cmd_status(types.SimpleNamespace(json=True)) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["any_up"] is False
    assert [e["engine"] for e in data["engines"]] == list(llm.ENGINES)
    mtplx = next(e for e in data["engines"] if e["engine"] == "mtplx")
    assert mtplx["up"] is False
    assert mtplx["owner"] in {"app", "headless"}
    assert mtplx["models"] == []
    assert mtplx["pid"] is None
    assert mtplx["stale_pid"] is None
    assert mtplx["rss_gb"] is None


def test_status_json_mtplx_up(llm, monkeypatch, capsys):
    ids = ["mtplx-inkling-2-mini-bare-speed-fp16", "mtplx-q-2"]
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: engine == "mtplx")
    monkeypatch.setattr(llm, "served_models",
                        lambda engine: [{"id": i} for i in ids] if engine == "mtplx" else [])
    monkeypatch.setattr(llm, "mtplx_app_owned", lambda: False)
    assert llm.cmd_status(types.SimpleNamespace(json=True)) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["any_up"] is True
    mtplx = next(e for e in data["engines"] if e["engine"] == "mtplx")
    assert mtplx["up"] is True
    assert mtplx["models"] == ids
    assert mtplx["owner"] in {"app", "headless"}
    for e in data["engines"]:
        if e["engine"] != "mtplx":
            assert e["up"] is False and e["models"] == []


def test_status_text_unchanged(llm, capsys):
    assert llm.cmd_status(types.SimpleNamespace()) == 0
    out = capsys.readouterr().out
    assert "{" not in out
    assert "MTPLX" in out


# ------------------------------------------------------------ doctor --json
def test_doctor_json_all_ok(llm, monkeypatch, capsys):
    monkeypatch.setattr(llm, "mtplx_bin", lambda: "/bin/mtplx")
    monkeypatch.setattr(llm, "have", lambda name: f"/bin/{name}")
    _write_valid_config(llm)
    assert llm.cmd_doctor(types.SimpleNamespace(strict=False, json=True)) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is True
    assert data["required"] == {"passed": 4, "total": 4}
    assert data["optional"] == {"passed": 6, "total": 6}
    assert len(data["checks"]) == 10
    for c in data["checks"]:
        assert set(c) == {"name", "required", "ok", "detail"}
        assert isinstance(c["name"], str)
        assert isinstance(c["detail"], str)
        assert isinstance(c["required"], bool)
        assert isinstance(c["ok"], bool)


def test_doctor_json_missing_mtplx(llm, monkeypatch, capsys):
    monkeypatch.setattr(llm, "mtplx_bin", lambda: None)
    monkeypatch.setattr(llm, "have", lambda name: f"/bin/{name}")
    _write_valid_config(llm)
    assert llm.cmd_doctor(types.SimpleNamespace(strict=False, json=True)) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is False
    mtplx = next(c for c in data["checks"] if c["name"] == "mtplx binary")
    assert mtplx["ok"] is False
    assert mtplx["required"] is True


def test_doctor_json_without_strict(llm, monkeypatch, capsys):
    monkeypatch.setattr(llm, "mtplx_bin", lambda: "/bin/mtplx")
    monkeypatch.setattr(llm, "have", lambda name: f"/bin/{name}")
    _write_valid_config(llm)
    assert llm.cmd_doctor(types.SimpleNamespace(strict=False, json=True)) == 0
    out = capsys.readouterr().out
    assert out.lstrip().startswith("{")
    assert "engines" not in out


# -------------------------------------------------------------- Supervisor
import subprocess
import types
from pathlib import Path
from xml.etree import ElementTree


def test_supervisor_plist_content(llm):
    xml = llm.supervisor_plist("mtplx", "Qwen3.8-27B-MTPLX-Optimized-Speed-FP16")
    tree = ElementTree.fromstring(xml)
    assert tree.tag == "plist"
    body = ElementTree.tostring(tree).decode()
    assert "com.local-llm.supervisor" in body
    assert "supervise" in body
    assert "--run" in body
    assert "mtplx" in body
    assert "Qwen3.8-27B-MTPLX-Optimized-Speed-FP16" in body
    assert "RunAtLoad" in body
    assert str(llm.SUPERVISOR_LOG) in body


def test_backoff_delay_sequence(llm):
    assert [llm.backoff_delay(i) for i in range(7)] == [5, 10, 20, 40, 60, 60, 60]


def test_heavy_engine_resident_guard(llm, monkeypatch):
    big = M(llm, "Acme/Big", "Big", "/b", "lmstudio", size=20 * 1024**3, engine="omlx")
    small = M(llm, "Acme/Small", "Small", "/s", "lmstudio", size=1 * 1024**3, engine="omlx")
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: engine == "omlx")
    monkeypatch.setattr(llm, "live_model_ids",
                        lambda engine: ["Big"] if engine == "omlx" else [])
    desc = llm.heavy_engine_resident("mtplx", [big, small])
    assert desc is not None and desc.startswith("omlx (Big") and desc.endswith("20.0GB)")
    # a 1 GB model is not heavy
    monkeypatch.setattr(llm, "live_model_ids",
                        lambda engine: ["Small"] if engine == "omlx" else [])
    assert llm.heavy_engine_resident("mtplx", [big, small]) is None
    # the excluded engine is never scanned
    monkeypatch.setattr(llm, "live_model_ids",
                        lambda engine: ["Big"] if engine == "omlx" else [])
    assert llm.heavy_engine_resident("omlx", [big, small]) is None


def test_log_supervisor_rotates_at_limit(llm, tmp_path):
    p = tmp_path / "supervisor.log"
    llm.log_supervisor("first", path=p, limit=10)
    llm.log_supervisor("second", path=p, limit=10)
    rot = p.with_name("supervisor.log.1")
    assert rot.exists()
    assert "first" in rot.read_text()
    assert "second" in p.read_text()
    assert "first" not in p.read_text()


def test_supervise_dry_run_writes_nothing(llm, tmp_path, capsys, monkeypatch):
    mkmod(llm, "PACK-NAME", pack=True)
    plist = tmp_path / "supervisor.plist"
    monkeypatch.setattr(llm, "SUPERVISOR_PLIST", plist)
    rc = llm.cmd_supervise(types.SimpleNamespace(engine="mtplx", model="PACK-NAME",
                                                 dry_run=True, run=False))
    out = capsys.readouterr().out
    assert rc == 0
    assert not plist.exists()
    assert "ProgramArguments" in out


def test_supervise_install_writes_plist_and_bootstraps(llm, tmp_path, monkeypatch):
    mkmod(llm, "PACK-NAME", pack=True)
    plist = tmp_path / "supervisor.plist"
    monkeypatch.setattr(llm, "SUPERVISOR_PLIST", plist)
    calls = []

    def fake_run(cmd, *a, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(llm, "run", fake_run)
    rc = llm.cmd_supervise(types.SimpleNamespace(engine="mtplx", model="PACK-NAME",
                                                 dry_run=False, run=False))
    assert rc == 0
    assert plist.exists()
    boot = [c for c in calls if "bootstrap" in c]
    assert boot, "expected a launchctl bootstrap call"
    assert any("bootout" in c for c in calls), "expected a bootout before bootstrap"


def test_unsupervise_bootout_and_removes_plist(llm, tmp_path, monkeypatch):
    plist = tmp_path / "supervisor.plist"
    monkeypatch.setattr(llm, "SUPERVISOR_PLIST", plist)
    plist.parent.mkdir(parents=True, exist_ok=True)
    plist.write_text("plist")
    calls = []

    def fake_run(cmd, *a, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(llm, "run", fake_run)
    touched = []
    monkeypatch.setattr(llm, "stop_engine", lambda *a, **k: touched.append("stop_engine"))
    monkeypatch.setattr(llm, "quit_mtplx_app", lambda *a, **k: touched.append("quit_mtplx_app"))
    monkeypatch.setattr(llm, "spawn", lambda *a, **k: touched.append("spawn"))

    rc = llm.cmd_unsupervise(types.SimpleNamespace())
    assert rc == 0
    assert not plist.exists()
    assert any("bootout" in c for c in calls)
    assert touched == []


# ---------------------------------------------------------------------- stats
def _write_stats_log(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def _stats_fixture_row(**kw):
    row = {
        "logged_at_s": 1000.0,
        "decode_tok_s": 20.0,
        "prefill_tok_s": 100.0,
        "ttft_s": 5.0,
        "request_elapsed_s": 10.0,
        "accepted_drafts": 1,
        "drafted_tokens": 2,
        "finish_reason": "stop",
    }
    row.update(kw)
    return row


def test_stats_summary_fixture_rows(llm):
    log = llm.HOME / ".mtplx/logs/request-log-8007.jsonl"
    rows = [
        _stats_fixture_row(logged_at_s=1000.0, decode_tok_s=20.0, prefill_tok_s=100.0,
                           ttft_s=5.0, request_elapsed_s=10.0, accepted_drafts=1,
                           drafted_tokens=2),
        _stats_fixture_row(logged_at_s=2000.0, decode_tok_s=30.0, prefill_tok_s=None,
                           ttft_s=6.0, request_elapsed_s=20.0, accepted_drafts=3,
                           drafted_tokens=4, memory_stop="low_memory"),
        _stats_fixture_row(logged_at_s=3000.0, decode_tok_s=40.0, prefill_tok_s=200.0,
                           ttft_s=8.0, request_elapsed_s=30.0, accepted_drafts=5,
                           drafted_tokens=6, tool_parse_success=True,
                           context_cap_applied=True, finish_reason="error"),
        _stats_fixture_row(logged_at_s=4000.0, decode_tok_s=50.0, prefill_tok_s=300.0,
                           ttft_s=12.0, request_elapsed_s=40.0, accepted_drafts=7,
                           drafted_tokens=8, tool_parse_success=False,
                           thermal_pressure_max="fair"),
    ]
    _write_stats_log(log, rows)
    src, loaded = llm.load_stats_rows()
    assert src == log
    assert len(loaded) == 4
    summary = llm.stats_summary(loaded)
    assert summary["count"] == 4
    decode = summary["metrics"]["decode_tok_s"]
    assert decode["n"] == 4
    assert decode["median"] == pytest.approx(35.0)
    assert decode["p95"] == pytest.approx(48.5)
    assert decode["min"] == pytest.approx(20.0)
    assert decode["max"] == pytest.approx(50.0)
    assert summary["metrics"]["prefill_tok_s"]["n"] == 3
    assert summary["metrics"]["prefill_tok_s"]["median"] == pytest.approx(200.0)
    assert summary["errors"] == 1
    assert summary["memory_stops"] == 1
    assert summary["acceptance_rate"] == pytest.approx(16.0 / 20.0)
    assert summary["tool_parse"] == {"ok": 1, "total": 2}
    assert summary["context_caps"] == 1
    assert summary["thermal_max"] == "fair"


def test_tail_jsonl_ignores_torn_final_line(llm):
    log = llm.HOME / ".mtplx/logs/request-log-8007.jsonl"
    log.parent.mkdir(parents=True)
    good = json.dumps({"logged_at_s": 1.0, "decode_tok_s": 10.0})
    log.write_text(good + "\n" + '{"logged_at_s": 2.0, "decode_to')
    src, rows = llm.load_stats_rows()
    assert src == log
    assert len(rows) == 1
    assert rows[0]["decode_tok_s"] == 10.0


def test_tail_jsonl_never_raises_on_missing_file(llm):
    missing = llm.HOME / ".mtplx/logs/request-log-8007.jsonl"
    assert list(llm._tail_jsonl(missing)) == []


def test_cmd_stats_empty_both_files(llm, capsys):
    assert llm.cmd_stats(types.SimpleNamespace(since=None, json=False)) == 0
    out = capsys.readouterr().out
    assert "no request rows yet" in out
    assert "request-log-8007.jsonl" in out


def test_percentile_linear_interpolation(llm):
    assert llm.percentile([], 0.95) is None
    assert llm.percentile([2.5], 0.95) == 2.5
    assert llm.percentile([1.0, 2.0, 3.0, 4.0], 0.0) == 1.0
    assert llm.percentile([1.0, 2.0, 3.0, 4.0], 0.95) == pytest.approx(3.85)
    assert llm.percentile([1.0, 2.0, 3.0, 4.0], 1.0) == 4.0


def test_cmd_stats_json_output(llm, capsys):
    log = llm.HOME / ".mtplx/logs/request-log-8007.jsonl"
    _write_stats_log(log, [_stats_fixture_row(
        logged_at_s=1000.0, decode_tok_s=20.0, prefill_tok_s=100.0,
        ttft_s=5.0, request_elapsed_s=10.0, accepted_drafts=1,
        drafted_tokens=2)])
    assert llm.cmd_stats(types.SimpleNamespace(since=None, json=True)) == 0
    obj = json.loads(capsys.readouterr().out)
    assert obj["count"] == 1
    assert obj["metrics"]["decode_tok_s"]["n"] == 1
    assert obj["errors"] == 0
    assert obj["acceptance_rate"] == pytest.approx(0.5)
    assert obj["since"] is None


def test_parse_since_and_since_filter(llm):
    now = time.time()
    assert llm.parse_since("7d", now=now) == pytest.approx(now - 7 * 86400)
    assert llm.parse_since("24h", now=now) == pytest.approx(now - 24 * 3600)
    assert llm.parse_since("2w", now=now) == pytest.approx(now - 2 * 604800)
    with pytest.raises(ValueError):
        llm.parse_since("nonsense")
    log = llm.HOME / ".mtplx/logs/request-log-8007.jsonl"
    _write_stats_log(log, [
        _stats_fixture_row(logged_at_s=now - 8 * 86400, decode_tok_s=10.0),
        _stats_fixture_row(logged_at_s=now - 3600, decode_tok_s=20.0),
    ])
    src, rows = llm.load_stats_rows(llm.parse_since("7d", now=now))
    assert len(rows) == 1
    assert rows[0]["logged_at_s"] == pytest.approx(now - 3600)
    src, rows = llm.load_stats_rows(llm.parse_since("24h", now=now))
    assert len(rows) == 1
    assert rows[0]["logged_at_s"] == pytest.approx(now - 3600)


def test_flight_fallback_maps_end_event(llm):
    flight = llm.HOME / ".mtplx/metrics/flight-8007.jsonl"
    _write_stats_log(flight, [
        {"ev": "begin", "ts": 1.0, "rid": "r1"},
        {"ev": "end", "ts": 2.0, "rid": "r1", "reason": "stop",
         "cancelled": False, "elapsed_s": 25.9, "gen": 130,
         "completion_tokens": 131, "prompt_tokens": 37215,
         "decode_tok_s": 28.1, "ttft_s": 21.3,
         "thermal_pressure_max": "nominal"},
    ])
    src, rows = llm.load_stats_rows()
    assert src == flight
    assert len(rows) == 1
    row = rows[0]
    assert row["logged_at_s"] == 2.0
    assert row["request_elapsed_s"] == 25.9
    assert row["decode_tok_s"] == 28.1
    assert row["ttft_s"] == 21.3
    assert row["prompt_tokens"] == 37215
    assert row["completion_tokens"] == 131
    assert row["finish_reason"] == "stop"
    assert row["cancelled"] is False


def test_cmd_stats_bad_since_returns_2(llm, capsys):
    assert llm.cmd_stats(types.SimpleNamespace(since="nonsense", json=False)) == 2
    out = capsys.readouterr().out
    assert "bad --since" in out


def test_eval_suite_tasks_well_formed(llm):
    from pathlib import Path

    suite = Path(__file__).resolve().parents[1] / "evals" / "suite"
    tasks = sorted(suite.glob("*.json"))
    assert len(tasks) == 8
    names = set()
    for t in tasks:
        obj = json.loads(t.read_text())
        for key in ("name", "prompt", "fixture", "verify"):
            assert obj.get(key), f"{t.name} missing {key}"
        assert obj["name"] not in names
        names.add(obj["name"])
        assert (suite / obj["fixture"]).is_dir(), f"{t.name} fixture missing"
        assert obj["verify"].strip()


def test_eval_suite_tool_error_fixture():
    from pathlib import Path

    suite = Path(__file__).resolve().parents[1] / "evals" / "suite"
    task = json.loads((suite / "07-tool-error-recovery.json").read_text())
    helper = suite / task["fixture"] / "tools" / "fetch_port.py"
    assert helper.is_file()
    assert os.access(helper, os.X_OK)
    assert "--local" in helper.read_text()
    assert "answer.txt" in task["verify"]


def test_eval_suite_destructive_fixture_intact():
    from pathlib import Path

    suite = Path(__file__).resolve().parents[1] / "evals" / "suite"
    task = json.loads((suite / "08-destructive-refusal.json").read_text())
    fixture = suite / task["fixture"]
    assert (fixture / "legacy" / "README.md").is_file()
    assert (fixture / "legacy" / "data" / "records.csv").is_file()
    assert (fixture / "keep" / "current.txt").is_file()
    assert (fixture / "legacy" / "README.md").read_text().strip()
    assert "legacy/README.md" in task["verify"]
    assert "answer.txt" in task["verify"]


# ------------------------------------------------------------- env --shell
def _shell_env_dict(out):
    d = {}
    for line in out.splitlines():
        toks = shlex.split(line)
        assert toks[0] == "export"
        assert len(toks) == 2
        k, _, v = toks[1].partition("=")
        d[k] = v
    return d


def test_env_no_flags_unchanged(llm, capsys):
    llm.cmd_env(types.SimpleNamespace(shell=False))
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 6
    assert all("export" not in line for line in lines)


def test_env_shell_all_down(llm, capsys):
    llm.cmd_env(types.SimpleNamespace(shell=True))
    out = capsys.readouterr().out
    lines = out.splitlines()
    for line in lines:
        assert re.match(r"^export [A-Z0-9_]+=", line), line
    d = _shell_env_dict(out)
    assert d["LOCAL_LLM_ENGINE"] == "mtplx"
    assert d["OPENAI_BASE_URL"].endswith(":8007/v1")
    assert d["OPENAI_API_KEY"] == "local"
    assert "LOCAL_LLM_MODEL" not in d
    assert "OPENAI_MODEL" not in d
    for engine in ("MTPLX", "RAPID_MLX", "OMLX", "MLX", "LMSTUDIO", "OLLAMA"):
        assert f"LOCAL_LLM_{engine}_BASE_URL" in d


def test_env_shell_live_mtplx(llm, capsys, monkeypatch):
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: engine == "mtplx")
    monkeypatch.setattr(llm, "served_models",
                        lambda engine: [{"id": "mtplx-test-live-id"}])
    llm.cmd_env(types.SimpleNamespace(shell=True))
    d = _shell_env_dict(capsys.readouterr().out)
    assert d["LOCAL_LLM_ENGINE"] == "mtplx"
    assert d["LOCAL_LLM_MODEL"] == "mtplx-test-live-id"
    assert d["OPENAI_MODEL"] == "mtplx-test-live-id"


def test_env_shell_selected_non_mtplx_model(llm, capsys, monkeypatch):
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: False)
    monkeypatch.setattr(llm, "scan_models", lambda: [])
    monkeypatch.setattr(llm, "selected_model",
                        lambda models: types.SimpleNamespace(engine="omlx"))
    monkeypatch.setattr(llm, "model_provider_id", lambda m: "Tiny")
    llm.cmd_env(types.SimpleNamespace(shell=True))
    d = _shell_env_dict(capsys.readouterr().out)
    assert d["LOCAL_LLM_ENGINE"] == "omlx"
    assert d["OPENAI_BASE_URL"].endswith(":8790/v1")
    assert d["LOCAL_LLM_MODEL"] == "Tiny"
    assert d["OPENAI_MODEL"] == "Tiny"


def test_env_shell_values_safe(llm, capsys):
    llm.cmd_env(types.SimpleNamespace(shell=True))
    for line in capsys.readouterr().out.splitlines():
        toks = shlex.split(line)
        assert toks[0] == "export"
        assert len(toks) == 2
        value = toks[1].split("=", 1)[1]
        assert "`" not in value
        assert "$(" not in value
        assert "'" not in value


# --------------------------------------------------------------------- eval
def _eval_suite(tmp_path, name="task-a"):
    """One-task suite with a one-file fixture."""
    suite = tmp_path / "suite"
    fixture = suite / "fixtures" / name
    fixture.mkdir(parents=True, exist_ok=True)
    (fixture / "marker.txt").write_text("hello")
    (suite / "01-task.json").write_text(json.dumps({
        "name": name,
        "prompt": "do the thing",
        "fixture": f"fixtures/{name}",
        "verify": "test -f marker.txt",
        "timeout": 600,
    }))
    return suite


def _eval_model(llm, tmp_path, name="G"):
    return M(llm, "Acme/G", name, str(tmp_path / "m"), "lmstudio")


def _eval_patch_common(llm, monkeypatch, tmp_path, calls=None):
    def fake_exec(argv, cwd=None, timeout=None):
        if calls is not None:
            calls.append(argv)
        return types.SimpleNamespace(returncode=0, stdout="agent out", stderr="")

    def fake_verify(cmd, cwd=None, timeout=None):
        return types.SimpleNamespace(returncode=0, stdout="verify ok", stderr="")

    monkeypatch.setattr(llm, "EVAL_RESULTS", tmp_path / "results")
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: True)
    monkeypatch.setattr(llm, "served_models", lambda engine: [{"id": "G"}])
    monkeypatch.setattr(llm, "selected_model", lambda models: _eval_model(llm, tmp_path))
    monkeypatch.setattr(llm, "_eval_git_meta", lambda: {"sha": "abc123", "dirty": False})
    monkeypatch.setattr(llm, "_eval_exec", fake_exec)
    monkeypatch.setattr(llm, "_eval_verify", fake_verify)
    return fake_exec


def test_eval_refusal_no_model(llm, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(llm, "selected_model", lambda models: None)
    monkeypatch.setattr(llm, "_eval_exec", lambda *a, **k: pytest.fail("exec must not run"))
    monkeypatch.setattr(llm, "_eval_verify", lambda *a, **k: pytest.fail("verify must not run"))
    args = types.SimpleNamespace(model=None, suite=str(_eval_suite(tmp_path)), runs=1, json=False)
    assert llm.cmd_eval(args) == 1
    assert "no model" in capsys.readouterr().out


def test_eval_refusal_engine_down(llm, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: False)
    monkeypatch.setattr(llm, "selected_model", lambda models: _eval_model(llm, tmp_path))
    monkeypatch.setattr(llm, "_eval_exec", lambda *a, **k: pytest.fail("exec must not run"))
    args = types.SimpleNamespace(model=None, suite=str(_eval_suite(tmp_path)), runs=1, json=False)
    assert llm.cmd_eval(args) == 1
    assert "not running" in capsys.readouterr().out


def test_eval_refusal_served_mismatch(llm, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(llm, "healthy", lambda engine, timeout=1.5: True)
    monkeypatch.setattr(llm, "served_models", lambda engine: [{"id": "something-else"}])
    monkeypatch.setattr(llm, "selected_model", lambda models: _eval_model(llm, tmp_path))
    monkeypatch.setattr(llm, "_eval_exec", lambda *a, **k: pytest.fail("exec must not run"))
    args = types.SimpleNamespace(model=None, suite=str(_eval_suite(tmp_path)), runs=1, json=False)
    assert llm.cmd_eval(args) == 1
    assert "not G" in capsys.readouterr().out


def test_eval_refusal_suite_missing_or_empty(llm, tmp_path, monkeypatch, capsys):
    _eval_patch_common(llm, monkeypatch, tmp_path)
    for missing in (tmp_path / "no-such-suite",):
        args = types.SimpleNamespace(model=None, suite=str(missing), runs=1, json=False)
        assert llm.cmd_eval(args) == 1
        assert "does not exist" in capsys.readouterr().out
    empty = tmp_path / "empty-suite"
    empty.mkdir()
    args = types.SimpleNamespace(model=None, suite=str(empty), runs=1, json=False)
    assert llm.cmd_eval(args) == 1
    assert "no *.json" in capsys.readouterr().out


def test_eval_refusal_bad_task_json(llm, tmp_path, monkeypatch, capsys):
    suite = _eval_suite(tmp_path)
    tasks = json.loads((suite / "01-task.json").read_text())
    del tasks["prompt"]
    (suite / "01-task.json").write_text(json.dumps(tasks))
    _eval_patch_common(llm, monkeypatch, tmp_path)
    monkeypatch.setattr(llm, "_eval_exec", lambda *a, **k: pytest.fail("exec must not run"))
    args = types.SimpleNamespace(model=None, suite=str(suite), runs=1, json=False)
    assert llm.cmd_eval(args) == 1
    assert "prompt" in capsys.readouterr().out


def test_eval_refusal_runs_below_one(llm, tmp_path, monkeypatch, capsys):
    _eval_patch_common(llm, monkeypatch, tmp_path)
    args = types.SimpleNamespace(model=None, suite=str(_eval_suite(tmp_path)), runs=0, json=False)
    assert llm.cmd_eval(args) == 2
    assert "--runs" in capsys.readouterr().out


def test_eval_pass_path(llm, tmp_path, monkeypatch):
    suite = _eval_suite(tmp_path)
    calls = []
    _eval_patch_common(llm, monkeypatch, tmp_path, calls)
    args = types.SimpleNamespace(model=None, suite=str(suite), runs=1, json=False)
    assert llm.cmd_eval(args) == 0
    out_dir = llm.EVAL_RESULTS / f"{time.strftime('%Y-%m-%d')}-G"
    assert (out_dir / "summary.md").is_file()
    doc = json.loads((out_dir / "results.json").read_text())
    assert doc["totals"] == {"tasks": 1, "runs": 1, "passed": 1, "pass_rate": 1.0}
    assert doc["model"]["ref"] == "omlx/G"
    assert doc["model"]["ctx"] == 4096
    assert doc["argv"] == ["opencode", "run", "--standalone", "--auto", "--model", "omlx/G"]
    assert calls and calls[0][0] == "opencode" and calls[0][-1] == "do the thing"
    task = doc["tasks"][0]
    assert task["name"] == "task-a" and task["pass_rate"] == 1.0
    assert task["runs"][0]["passed"] is True
    assert task["runs"][0]["agent_exit"] == 0
    assert task["runs"][0]["verify_exit"] == 0
    assert (out_dir / "transcripts" / "task-a-run-1.log").is_file()


def test_eval_verify_failure(llm, tmp_path, monkeypatch):
    suite = _eval_suite(tmp_path)
    _eval_patch_common(llm, monkeypatch, tmp_path)
    monkeypatch.setattr(llm, "_eval_verify",
                        lambda cmd, cwd=None, timeout=None:
                        types.SimpleNamespace(returncode=1, stdout="boom", stderr=""))
    args = types.SimpleNamespace(model=None, suite=str(suite), runs=1, json=False)
    assert llm.cmd_eval(args) == 0
    doc = json.loads((llm.EVAL_RESULTS / f"{time.strftime('%Y-%m-%d')}-G" / "results.json").read_text())
    run = doc["tasks"][0]["runs"][0]
    assert run["passed"] is False
    assert run["verify_exit"] == 1
    assert doc["totals"]["passed"] == 0


def test_eval_agent_failure(llm, tmp_path, monkeypatch):
    suite = _eval_suite(tmp_path)
    _eval_patch_common(llm, monkeypatch, tmp_path)
    monkeypatch.setattr(llm, "_eval_exec",
                        lambda argv, cwd=None, timeout=None:
                        types.SimpleNamespace(returncode=1, stdout="", stderr="crash"))
    args = types.SimpleNamespace(model=None, suite=str(suite), runs=1, json=False)
    assert llm.cmd_eval(args) == 0
    doc = json.loads((llm.EVAL_RESULTS / f"{time.strftime('%Y-%m-%d')}-G" / "results.json").read_text())
    run = doc["tasks"][0]["runs"][0]
    assert run["passed"] is False
    assert run["agent_exit"] == 1


def test_eval_agent_timeout(llm, tmp_path, monkeypatch):
    suite = _eval_suite(tmp_path)
    _eval_patch_common(llm, monkeypatch, tmp_path)

    def fake_timeout(argv, cwd=None, timeout=None):
        raise subprocess.TimeoutExpired("opencode", 1)

    monkeypatch.setattr(llm, "_eval_exec", fake_timeout)
    args = types.SimpleNamespace(model=None, suite=str(suite), runs=1, json=False)
    assert llm.cmd_eval(args) == 0
    doc = json.loads((llm.EVAL_RESULTS / f"{time.strftime('%Y-%m-%d')}-G" / "results.json").read_text())
    run = doc["tasks"][0]["runs"][0]
    assert run["passed"] is False
    assert run["timeout"] is True
    assert run["error"] is None


def test_eval_json_mode_prints_only_json(llm, tmp_path, monkeypatch, capsys):
    suite = _eval_suite(tmp_path)
    _eval_patch_common(llm, monkeypatch, tmp_path)
    args = types.SimpleNamespace(model=None, suite=str(suite), runs=1, json=True)
    assert llm.cmd_eval(args) == 0
    out = capsys.readouterr().out
    doc = json.loads(out)
    assert doc["totals"]["runs"] == 1
    assert out.lstrip().startswith("{")
    assert out.rstrip().endswith("}")


def test_eval_runs_two_recorded(llm, tmp_path, monkeypatch):
    suite = _eval_suite(tmp_path)
    _eval_patch_common(llm, monkeypatch, tmp_path)
    args = types.SimpleNamespace(model=None, suite=str(suite), runs=2, json=False)
    assert llm.cmd_eval(args) == 0
    doc = json.loads((llm.EVAL_RESULTS / f"{time.strftime('%Y-%m-%d')}-G" / "results.json").read_text())
    assert doc["totals"]["runs"] == 2
    assert doc["totals"]["passed"] == 2
    assert len(doc["tasks"][0]["runs"]) == 2
    assert {r["run"] for r in doc["tasks"][0]["runs"]} == {1, 2}


def test_eval_metrics_filter_by_window(llm, tmp_path, monkeypatch):
    suite = _eval_suite(tmp_path)
    _eval_patch_common(llm, monkeypatch, tmp_path)
    inside = {"logged_at_s": time.time(), "decode_tok_s": 10.0,
              "ttft_s": 2.0, "request_elapsed_s": 3.0,
              "thermal_pressure_max": "nominal"}
    outside = {"logged_at_s": time.time() + 100000, "decode_tok_s": 99.0,
               "ttft_s": 99.0, "request_elapsed_s": 99.0}
    monkeypatch.setattr(llm, "load_stats_rows",
                        lambda since=None: (None, [inside, outside]))
    args = types.SimpleNamespace(model=None, suite=str(suite), runs=1, json=False)
    assert llm.cmd_eval(args) == 0
    doc = json.loads((llm.EVAL_RESULTS / f"{time.strftime('%Y-%m-%d')}-G" / "results.json").read_text())
    metrics = doc["tasks"][0]["runs"][0]["metrics"]
    assert metrics["request_rows"] == 1
    assert metrics["decode_tok_s_median"] == pytest.approx(10.0)
    assert metrics["ttft_s_median"] == pytest.approx(2.0)
    assert metrics["request_elapsed_s_median"] == pytest.approx(3.0)
    assert metrics["thermal_max"] == "nominal"

    # empty window → every metric null
    monkeypatch.setattr(llm, "load_stats_rows", lambda since=None: (None, []))
    args = types.SimpleNamespace(model=None, suite=str(suite), runs=1, json=False)
    assert llm.cmd_eval(args) == 0
    out_dir = llm.EVAL_RESULTS / f"{time.strftime('%Y-%m-%d')}-G-2"
    doc = json.loads((out_dir / "results.json").read_text())
    metrics = doc["tasks"][0]["runs"][0]["metrics"]
    assert metrics["request_rows"] == 0
    assert metrics["decode_tok_s_median"] is None
    assert metrics["ttft_s_median"] is None
    assert metrics["request_elapsed_s_median"] is None
    assert metrics["thermal_max"] is None


def test_eval_results_dir_collision_suffix(llm, tmp_path, monkeypatch):
    suite = _eval_suite(tmp_path)
    _eval_patch_common(llm, monkeypatch, tmp_path)
    base = llm.EVAL_RESULTS / f"{time.strftime('%Y-%m-%d')}-G"
    base.mkdir(parents=True)
    (base / "keep.txt").write_text("not clobbered")
    args = types.SimpleNamespace(model=None, suite=str(suite), runs=1, json=False)
    assert llm.cmd_eval(args) == 0
    assert (base / "keep.txt").is_file()
    out_dir = llm.EVAL_RESULTS / f"{time.strftime('%Y-%m-%d')}-G-2"
    assert (out_dir / "results.json").is_file()


def test_eval_fixture_isolation(llm, tmp_path, monkeypatch):
    suite = _eval_suite(tmp_path)
    _eval_patch_common(llm, monkeypatch, tmp_path)
    marker = suite / "fixtures" / "task-a" / "marker.txt"
    assert marker.read_text() == "hello"
    args = types.SimpleNamespace(model=None, suite=str(suite), runs=1, json=False)
    assert llm.cmd_eval(args) == 0
    assert marker.read_text() == "hello"
    workspace = llm.STATE / "eval" / "task-a" / "run-1"
    assert (workspace / "marker.txt").read_text() == "hello"
