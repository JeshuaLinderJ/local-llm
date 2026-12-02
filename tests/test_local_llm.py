"""Behavioral tests for local-llm. No server, no real HOME: see conftest."""
import json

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
